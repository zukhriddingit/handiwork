import base64
import copy
import io
import json

import pytest
from PIL import Image
from test_service import Daemon, send

from handiwork_core.compiler.skill_compiler import Trace, compile_recording, compile_trace
from handiwork_core.compiler.skill_executor import resolve
from handiwork_core.compiler.skill_schema import Skill
from handiwork_core.contracts import SCHEMAS, CoreError, validator
from handiwork_core.grounding.hybrid_grounder import drag_visible, model_target, move_for, risk_for
from handiwork_core.grounding.prompting import render_request
from handiwork_core.runner import HYBRID, PURE, Run, clean_action

FX = SCHEMAS / "fixtures"
ACTION = dict(action="drag", ax_id=1, to_ax_id=3, step_id="s1", modifiers=["alt"])
SCREEN = dict(frame=dict(x=-500, y=0, w=500, h=400), scale=2, is_main=True)


def test_drag_contract():
    docs = json.loads((FX / "drag_examples.json").read_text())
    assert Skill.model_validate(docs["skill"]).root == docs["skill"]
    validator("run.schema.json#/$defs/run_step").validate(docs["run_step"])
    v = validator("ipc.schema.json#/$defs/execute_step")
    step = dict(plan_id="p", step_id="d", action="drag", x=1, y=2, to_x=-5, to_y=5)
    assert v.is_valid(step)
    for bad in [dict(to_x=None), dict(duration_ms=3001), dict(hold_ms=-1), dict(hold_ms=1001)]:
        assert not v.is_valid(step | bad)


def test_planning_and_visibility(observation):
    target = model_target(ACTION, observation)
    assert drag_visible(target, observation, [SCREEN])
    assert not drag_visible(target, observation, [])
    assert not drag_visible(target, observation, [dict(frame=dict(x=-500, y=0, w=200, h=400))])
    preview = move_for(clean_action(ACTION), target, observation, 1).preview
    assert preview["to_bbox"] == observation["ax_tree_json"]["nodes"][3]["frame"]
    assert preview["modifiers"] == ["alt"]
    assert (preview["duration_ms"], preview["hold_ms"]) == (450, 80)
    pixels = dict(action="drag", x=130, y=92, to_x=510, to_y=290)
    result = model_target(pixels, observation)
    assert (result.x, result.y, result.drop.x, result.drop.y) == (-415, 81, -225, 180)
    assert result.drop.node == target.drop.node
    for bad in [dict(to_y=None), dict(to_x=641), dict(x=-1), dict(duration_ms=99), dict(hold_ms=1001)]:
        with pytest.raises(CoreError):
            model_target(pixels | bad, observation)
    observation["ax_tree_json"]["nodes"][3]["frame"]["x"] = 800
    with pytest.raises(CoreError):
        model_target(ACTION, observation)


@pytest.mark.parametrize("name", ["Trash", "Bin", "Delete clip", "moveToTrash"])
def test_destructive_drop(observation, name):
    observation["ax_tree_json"]["nodes"][3]["title"] = name
    target = model_target(ACTION, observation)
    assert risk_for(ACTION, target.drop.node) == "destructive"
    assert move_for(ACTION, target, observation, 1).preview["risk_level"] == "destructive"


def test_unnumbered_drop_and_cross_window_visibility(observation):
    tree = observation["ax_tree_json"]["nodes"]
    area = dict(x=-360, y=140, w=40, h=50)
    tree.append(dict(role="AXGroup", title="Trash", frame=area, idx=4, parent=0))
    step = dict(action="drag", step_id="s", ax_id=1, to_x=280, to_y=260)
    point = model_target(step, observation)
    assert move_for(step, point, observation, 1).preview["risk_level"] == "destructive"

    # A second, explicitly observed window on the same screen may supply a drop mark.
    tree.append(dict(role="AXWindow", frame=dict(x=-140, y=0, w=140, h=300), idx=5, parent=-1))
    tree[3]["parent"] = 5
    tree[3]["frame"]["x"] = -120
    assert drag_visible(model_target(ACTION, observation), observation, [SCREEN])
    tree[5]["hidden"] = True
    with pytest.raises(CoreError):
        model_target(ACTION, observation)


def test_compile_and_replay(observation):
    target = model_target(ACTION, observation)
    skill, _ = compile_trace("clip", "Move clip", [Trace(ACTION, observation, target)])
    step = skill["steps"][0]
    assert step["to_ax_selector"]["title"] == "Save" and step["to_visual_anchor_phash"]
    assert "to_offset" not in step
    moved = copy.deepcopy(observation)
    moved["ax_tree_json"]["nodes"][3]["frame"]["x"] -= 50
    assert resolve(step, moved, ["ax"]).drop.x == target.drop.x - 50
    assert resolve(step, observation, ["relative_xy"]).drop.y == target.drop.y
    moved["ax_tree_json"]["nodes"].pop()
    assert resolve(step, moved, ["ax"]) is None


def test_recording_grip_offset(observation):
    start = observation["ax_tree_json"]["nodes"][1]
    record = dict(
        action_type="drag",
        seq=1,
        bundle_id="org.example",
        x=-413,
        y=81,
        to_x=-399,
        to_y=81,
        window_frame=observation["window_frame"],
        ax_node=start,
        to_ax_node=start,
        modifiers=["shift"],
        duration_ms=600,
        hold_ms=100,
    )
    skill, _ = compile_recording("trim", [record])
    step = skill["steps"][0]
    assert step["to_offset"] == dict(dx=14, dy=0) and "to_ax_selector" not in step
    track = dict(role="AXSlider", title="Position", identifier="track")
    slider = record | {"ax_selector": track | {"value": "1"}, "to_ax_selector": track | {"value": "2"}}
    assert compile_recording("slide", [slider])[0]["steps"][0]["to_offset"]["dx"] == 14
    assert step["duration_ms"] == 600 and step["modifiers"] == ["shift"]
    start["frame"]["x"] += 20
    found = resolve(step, observation, ["ax"])
    assert (found.x, found.drop.x) == (-393, -379)
    dest = observation["ax_tree_json"]["nodes"][3] | {"title": "Bin"}
    record.update(to_ax_node=dest, to_anchor_crop_b64=observation["crop_b64"], to_x=-225, to_y=180)
    step = compile_recording("drop", [record])[0]["steps"][0]
    assert step["to_visual_anchor_phash"] and step["risk_level"] == "destructive"


class DragDaemon(Daemon):
    def snapshot(self):
        obs = copy.deepcopy(self.obs)
        tree = obs["ax_tree_json"]["nodes"]
        tree[1]["title"] = "Clip"
        tree[3]["title"] = "Track"
        if self.drift:
            tree[3].update(identifier="track2", title="Track two")
            tree[3]["frame"]["x"] -= 35
        if self.stage:
            tree.append(dict(role="AXStaticText", title="Moved", idx=4, parent=0))
        return obs

    def act(self, p):
        assert p["action"] == "drag" and p["plan_id"] in self.approvals
        if self.miss_once:
            self.miss_once = False
        else:
            self.stage = 1
        return True


def test_drag_heal_and_replay(client, observation):
    daemon = DragDaemon(observation)
    opts = dict(task_id="drag_clip", prompt="Move clip to track", selector_signals=["ax"])
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        cold = daemon.run(client, ws, **opts)
        assert cold["ok"] and cold["compiled"]
        assert cold["steps"][0]["to_x"] == -225
        daemon.reset()
        daemon.drift = True
        healed = daemon.run(client, ws, **opts)
        assert healed["ok"] and healed["telemetry"]["heals"] == 1
        assert healed["steps"][0]["source"] == "healed" and healed["steps"][0]["to_x"] == -260
        (saved,) = client.get("/api/skills").json()
        assert saved["steps"][0]["to_ax_selector"]["identifier"] == "track2"
        daemon.stage = 0
        warm = daemon.run(client, ws, **opts)
        assert warm["ok"] and warm["telemetry"]["vlm_calls"] == 0
        daemon.stage = 0
        daemon.miss_once = True
        retry = daemon.run(client, ws, **opts)
        assert retry["ok"] and retry["telemetry"]["heals"] == 1
        assert retry["steps"][0]["error_code"] == "POSTCONDITION_FAILED"


@pytest.mark.parametrize("jitter", [False, True])
def test_board_first_drag_missed_retry_owns_both_anchors(observation, jitter):
    obs = observation | {"bundle_id": "com.google.Chrome", "window_title": "Production board"}
    tree = obs["ax_tree_json"]["nodes"]
    tree[0]["role"] = "AXWebArea"
    tree.append(dict(idx=99, role="AXWindow"))
    tree[1].update(title="Rough cut", identifier="rough-cut")
    tree[2].update(title="Reviewer")
    tree[3].update(title="Review", identifier="review")
    tree.append(tree[3] | dict(idx=4, title="Save board", identifier="save-board"))
    # The first step has no before_hash. Pointer, crop and :hover pixels changed.
    retry = copy.deepcopy(obs)
    image = Image.open(io.BytesIO(base64.b64decode(obs["window_b64"])))
    image.paste("black", (494, 274, 510, 306))
    buf = io.BytesIO()
    image.save(buf, "PNG")
    retry.update(
        cursor=dict(x=-225, y=180), crop_b64=None, window_b64=base64.b64encode(buf.getvalue()).decode()
    )
    retry["ax_tree_json"]["nodes"][1]["focused"] = True
    move = ACTION | dict(modifiers=[])
    first = Trace(move, obs, model_target(move, obs), after=retry, post_hash="a")
    moved = copy.deepcopy(retry)
    moved["ax_tree_json"]["nodes"].pop(1)
    # At 2x, a retry two points right and two down at the grip, two left and two up at the drop.
    shifted = dict(action="drag", x=134, y=96, to_x=506, to_y=286, modifiers=[])
    action = (shifted if jitter else move) | dict(label="Move card")
    second = Trace(action, retry, model_target(action, retry), after=moved)
    actions = [dict(action="click", ax_id=1), dict(action="type", text="Mina"), dict(action="click", ax_id=3)]
    rest = [Trace(a, moved, model_target(a, moved)) for a in actions]
    skill, _ = compile_trace("board", "Move card", [first, second, *rest])
    assert [s["action"] for s in skill["steps"]] == ["drag", "click", "type", "click"]
    expected = compile_trace("board", "Move card", [second, *rest])[0]
    assert skill["steps"] == expected["steps"]
    missed = compile_trace("board", "Move card", [first])[0]["steps"][0]
    assert skill["steps"][0]["to_visual_anchor_phash"] != missed["to_visual_anchor_phash"]


def test_drag_repeat_preserves_progress_and_unknown_outcomes(observation):
    target = model_target(ACTION, observation)
    changed = copy.deepcopy(observation)
    changed["ax_tree_json"]["nodes"][1]["frame"]["x"] += 5
    for after in (None, changed, observation | {"window_b64": observation["crop_b64"]}):
        first = Trace(ACTION, observation, target, after=after)
        second = Trace(ACTION, observation, target, after=observation)
        assert len(compile_trace("x", "x", [first, second])[0]["steps"]) == 2


def test_ignored_correction_replaced_by_longer_drag(observation):
    # The slider moves 84 points, ignores a 12-point correction, then moves the final 12.
    tree = observation["ax_tree_json"]["nodes"]
    frame = dict(x=-470, y=100, w=300, h=50)
    tree[1:] = [dict(idx=1, parent=0, role="AXSlider", title="Amount", value="96", frame=frame)]
    partial = copy.deepcopy(observation)
    partial["ax_tree_json"]["nodes"][1]["value"] = "12"
    finished = copy.deepcopy(partial)
    finished["ax_tree_json"]["nodes"][1]["value"] = "0"

    def drag(grip, drop, before, after):
        action = dict(action="drag", x=grip / 320, y=0.5, to_x=drop / 320, to_y=0.5)
        target = model_target(action, before)
        return Trace(action, before, target, after=after, before_hash="a", post_hash="a")

    initial = drag(256, 160, observation, partial)
    ignored = drag(172, 160, partial, partial)
    adjusted = drag(172, 148, partial, finished)
    run = Run(dict(arm=HYBRID, task_id="adjust"), None, None, None)
    run.trace = [initial, ignored]
    assert run.repeat_reason(adjusted) is None
    skill, _ = compile_trace("adjust", "Set amount", run.trace + [adjusted])
    first, last = skill["steps"]
    assert last["depends_on"] == [first["step_id"]]
    assert resolve(first, observation, ["ax"]).x == -224
    retry = resolve(last, partial, ["ax"])
    assert retry.x == -308 and retry.drop.x == -332


@pytest.mark.parametrize("change", ["slide", "pixels", "grip", "window", "modifier", "hash_only"])
def test_changed_drop_requires_unchanged_grip_and_look(observation, change):
    # An immediate read can be stale. Check the retry's own look too.
    first = Trace(ACTION, observation, model_target(ACTION, observation), after=observation)
    retry = copy.deepcopy(observation)
    action = dict(action="drag", x=130, y=92, to_x=480, to_y=290, modifiers=["alt"])
    if change == "slide":
        tree = retry["ax_tree_json"]["nodes"]
        other = tree[1] | dict(idx=4, identifier="other")
        tree[1]["frame"] = tree[1]["frame"] | dict(x=-300)
        tree.append(other)
    elif change == "pixels":
        retry["window_b64"] = retry["crop_b64"]
    elif change == "grip":
        action["x"] += 20  # Ten points on the same control.
    elif change == "window":
        retry["window_number"] = 42
    elif change == "hash_only":
        first.before_hash = first.post_hash = "a"
        first.after = None
    else:
        action["modifiers"] = []
    second = Trace(action, retry, model_target(action, retry), after=retry)
    assert len(compile_trace("x", "x", [first, second])[0]["steps"]) == 2


@pytest.mark.parametrize("arm", [HYBRID, PURE])
def test_planner_checks_actual_landing_before_moving_on(observation, arm):
    options = dict(arm=arm, task_id="adjust", prompt="Move the handle to the mark")
    system = render_request(options, observation, [], [], "next_action", 1).system
    assert "where the edge or handle actually landed" in system
    assert "scale or target" in system and "remaining difference" in system
    assert "use the suggested correction release" in system
    assert "Copy it directly into to_x,to_y without adding the ignored distance again" in system
    assert "compare how far the handle actually moved with how far you dragged" in system
    assert "moved less or not at all" in system and "ignore the first part of each drag" in system
    assert "remaining difference plus the distance it ignored" in system
    assert "distance dragged minus distance moved" in system


def test_corrective_drag_keeps_new_grip_and_remaining_distance(observation):
    # The same slider and destination, but the first drag only moved the handle partway.
    # A value change alone does not affect the daemon's AX hash.
    tree = observation["ax_tree_json"]["nodes"]
    frame = dict(x=-470, y=100, w=300, h=50)
    tree[1:] = [dict(idx=1, parent=0, role="AXSlider", title="Amount", value="80", frame=frame)]
    partial = copy.deepcopy(observation)
    partial["ax_tree_json"]["nodes"][1]["value"] = "54"
    finished = copy.deepcopy(partial)
    finished["ax_tree_json"]["nodes"][1]["value"] = "50"

    def drag(x, before, after):
        action = dict(action="drag", label="Set amount", x=x, y=0.5, to_x=0.5, to_y=0.5)
        target = model_target(action, before)
        return Trace(action, before, target, after=after, before_hash="a", post_hash="a")

    first = drag(0.8, observation, partial)
    correction = drag(0.54, partial, finished)
    run = Run(dict(arm=HYBRID, task_id="adjust"), None, None, None)
    run.trace = [first]
    assert run.repeat_reason(first) == "unchanged_ax_hash"
    assert run.repeat_reason(correction) is None

    skill, _ = compile_trace("adjust", "Set amount", [first, correction])
    large, small = skill["steps"]
    assert small["depends_on"] == [large["step_id"]]
    initial = resolve(large, observation, ["ax"])
    retry = resolve(small, partial, ["ax"])
    assert initial.drop.x == retry.drop.x == -320
    assert initial.x - initial.drop.x == pytest.approx(96)
    assert retry.x - retry.drop.x == pytest.approx(12.8)


@pytest.mark.parametrize("field", ["ax_id", "to_ax_id"])
def test_no_consent_at_either_drag_point(observation, field):
    tree = observation["ax_tree_json"]["nodes"]
    tree[1].update(title="Accept all cookies")
    tree[3].update(title="Reject all cookies")
    with pytest.raises(CoreError):
        model_target(ACTION | {field: 1, "to_ax_id" if field == "ax_id" else "ax_id": 3}, observation)
    with pytest.raises(CoreError):
        model_target(ACTION | dict(ax_id=3), observation)
    # A relative displacement can reach a grant without naming the button.
    step = dict(action="drag", relative_window_xy=[255 / 320, 145 / 180], to_offset=dict(dx=-190, dy=-99))
    assert resolve(step, observation, ["relative_xy"]) is None


def test_named_drop_offset_moves_with_track_and_rejects_shrink(observation):
    track = observation["ax_tree_json"]["nodes"][3]
    track.update(title="V1", frame=dict(x=-450, y=150, w=280, h=50))
    action = dict(action="drag", ax_id=1, to_x=31 / 320, to_y=135 / 180)
    entry = Trace(action, observation, model_target(action, observation))
    step = compile_trace("playlist", "Place clip", [entry])[0]["steps"][0]
    assert step["drop_offset"] == dict(dx=-139, dy=-5)
    for dx, dy in [(0, 0), (36, 30)]:
        moved = copy.deepcopy(observation)
        for frame in [moved["window_frame"], *(n["frame"] for n in moved["ax_tree_json"]["nodes"])]:
            frame["x"] += dx
            frame["y"] += dy
        for signal in ("ax", "relative_xy"):
            drop = resolve(step, moved, [signal]).drop
            assert (drop.x, drop.y) == (-449 + dx, 170 + dy)
    track["frame"]["w"] = 100
    assert resolve(step, observation, ["ax"]) is None


@pytest.mark.parametrize("change", ["copy", "different_size", "missing", "only_hash"])
def test_web_drag_copy_or_inconclusive_retry_stays(observation, change):
    observation["ax_tree_json"]["nodes"][0]["role"] = "AXWebArea"
    observation["ax_tree_json"]["nodes"].append(dict(idx=99, role="AXWindow"))
    retry = copy.deepcopy(observation)
    if change == "copy":
        image = Image.open(io.BytesIO(base64.b64decode(observation["window_b64"])))
        image.paste("blue", (285, 200, 355, 235))
        buf = io.BytesIO()
        image.save(buf, "PNG")
        retry["window_b64"] = base64.b64encode(buf.getvalue()).decode()
    elif change == "different_size":
        retry["window_b64"] = observation["crop_b64"]
    elif change == "missing":
        retry["window_b64"] = observation["window_b64"] = None
    first = Trace(ACTION, observation, model_target(ACTION, observation), before_hash="a", post_hash="a")
    if change != "only_hash":
        first.after = retry
    second = Trace(ACTION, retry, model_target(ACTION, retry))
    assert len(compile_trace("copy", "Copy twice", [first, second])[0]["steps"]) == 2


def test_drag_boundaries_and_negative_fixtures(observation):
    docs = json.loads((FX / "drag_examples.json").read_text())
    for bad in docs["invalid_steps"]:
        assert not validator("skill.schema.json#/$defs/step").is_valid(bad)
    for bad in docs["invalid_execute"]:
        assert not validator("ipc.schema.json#/$defs/execute_step").is_valid(bad)
    for hold, duration in [(200, 3000), (1000, 2200)]:
        assert model_target(ACTION | dict(hold_ms=hold, duration_ms=duration), observation)
    with pytest.raises(CoreError, match="INVALID_DRAG_TIMING"):
        model_target(ACTION | dict(hold_ms=201, duration_ms=2201), observation)
