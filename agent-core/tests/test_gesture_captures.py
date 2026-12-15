"""Replay the measured window changes from the hover and drag probes, without a VM."""

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw
from test_service import Daemon, send

from handiwork_core.compiler.skill_compiler import Trace, compile_trace, signals
from handiwork_core.compiler.skill_executor import SkillExecutor
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.drag_landing import EDGE_ID, measure_landing
from handiwork_core.grounding.hover_reveal import hover_reveal
from handiwork_core.grounding.hybrid_grounder import Target, center, decode_image
from handiwork_core.runner import COMPILED, HYBRID, PURE, Run, gesture_unchanged
from handiwork_core.vlm.mock import MockProvider

GRIP = Target(459.6, 532, drop=Target(372.7, 531.8))


@pytest.fixture(scope="module")
def captures():
    # Each tile is the lossless (340, 535, 670, 725) crop of payload.window_b64,
    # in this order. Restore its original pixel origin and window-to-screen mapping.
    names = [
        "sq-predrag", "sq-postdrag", "sq-fresh", "sq-hover",
        "st-before", "st-after", "le-before", "le-after",
    ]
    looks = {}
    with Image.open(Path(__file__).parent / "fixtures" / "gesture-captures.webp") as sheet:
        for i, name in enumerate(names):
            image = Image.new("RGB", (1280, 851))
            image.paste(sheet.crop((0, i * 190, 330, (i + 1) * 190)), (340, 535))
            buf = io.BytesIO()
            image.save(buf, "PNG")
            looks[name] = dict(
                window_frame=dict(x=0, y=30, w=1024, h=681),
                window_image_size=dict(w=1280, h=851),
                window_b64=base64.b64encode(buf.getvalue()).decode(),
                window_number={"sq": 2618, "st": 2590, "le": 2603}[name[:2]],
            )
    return looks


def test_offset_grip_and_tooltip_appear_in_different_looks(captures):
    post, fresh, after = captures["sq-postdrag"], captures["sq-fresh"], captures["sq-hover"]
    landing = measure_landing(captures["sq-predrag"], post, GRIP)
    assert landing.edge == pytest.approx((392.4, 531.8), abs=0.5)
    assert landing.shortfall_pt == pytest.approx(12, abs=0.5)
    assert landing.estimated_grip == pytest.approx((385, 532), abs=3)
    assert landing.suggested_release == pytest.approx((361.01, 531.77), abs=0.01)
    assert "release at about (0.35255, 0.73682)" in landing.describe()
    pointer = Target(*landing.mark_point)
    assert hover_reveal(fresh, after, pointer).broad_change
    reveal = hover_reveal(post, after, pointer, previous=fresh)
    assert not reveal.broad_change and list(reveal.boxes) == [-1]
    assert center(reveal.boxes[-1]) == pytest.approx((385.2, 532.5), abs=2)
    # The same tooltip disappearing over the actual edge is not a revealed handle.
    edge = hover_reveal(captures["le-before"], captures["le-after"], Target(*landing.edge))
    assert not edge.boxes


def test_stale_playhead_and_changing_digits_leave_one_handle(captures):
    found = hover_reveal(captures["st-before"], captures["st-after"], Target(462.4, 529.8))
    assert not found.broad_change and list(found.boxes) == [-1]
    assert center(found.boxes[-1]) == pytest.approx((460, 532), abs=2)
    assert found.match((459.6, 532.0), (15.2, 12.0)) == found.boxes[-1]


@pytest.mark.parametrize("arm", [PURE, HYBRID])
def test_live_grip_probe_uses_the_post_drag_baseline(client, observation, monkeypatch, answer, captures, arm):
    class Probe(Daemon):
        def snapshot(self):
            fresh = self.messages[-1]["payload"].get("include") == ["window"]
            image = ["sq-predrag", "sq-fresh" if fresh else "sq-postdrag", "sq-hover", "sq-hover"][self.stage]
            return self.obs | captures[image]

        def act(self, payload):
            assert payload["action"] == ["drag", "hover", "drag"][self.stage]
            self.stage += 1
            return True

    done = dict(done=True, action=None, remaining_steps=[])
    drop = dict(action="drag", to_x=372.7 / 1024, to_y=(531.8 - 30) / 681)
    actions = [
        drop | dict(x=459.6 / 1024, y=(532 - 30) / 681),
        drop | dict(ax_id=EDGE_ID),  # Converted once to a hover at the estimated grip.
        done,  # Held. The model can still grip the control it just revealed.
        drop | dict(ax_id=-1),
        done,
    ]
    prompts = []

    async def complete(self, request, model, usage):
        prompts.append(request.prompt)
        return json.dumps(answer | dict(ax_id=None, label="Adjust") | actions[len(prompts) - 1])

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = Probe(observation)
    screen = dict(frame=dict(x=0, y=0, w=1024, h=768), scale=2, is_main=True)
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]))
        result = daemon.run(client, ws, arm, task_id="probe", prompt="Adjust the amount")
    assert result["ok"] and len(prompts) == 5
    assert "[-9] The dragged handle is most likely near (0.37538, 0.73690)" in prompts[1]
    assert "Landed edge near (0.38319, 0.73692)" in prompts[1]
    for prompt in (prompts[1], prompts[3]):
        assert "estimated grip to release, dx=-0.01142" in prompt and "dx=-0.01923" not in prompt
    assert "[-1]" in prompts[2] and "[-1]" in prompts[3]
    suggestion = (
        "To land it at your intended release, grip the revealed handle "
        "and release at about (0.35255, 0.73682)."
    )
    assert suggestion in prompts[1]
    for prompt in prompts[2:4]:
        assert any(line.startswith("[-1]") and suggestion in line for line in prompt.splitlines())
    assert suggestion not in prompts[4]
    assert "Held your proposal (done)" in prompts[3] and "grip the revealed mark [-1]" in prompts[3]
    assert "[-10]" not in prompts[3]
    assert all("392.4" not in p and "531.8" not in p for p in prompts)
    _, hover, correction = result["steps"]
    assert (hover["x"], hover["y"]) == pytest.approx((385, 532), abs=3)
    assert (correction["x"], correction["y"]) == pytest.approx((385.2, 532.5), abs=2)


def test_replay_needs_both_hover_references(client, observation, monkeypatch, answer, captures):
    class Probe(Daemon):
        fresh = "sq-fresh"

        def snapshot(self):
            fresh = self.messages[-1]["payload"].get("include") == ["window"]
            before = self.fresh if fresh else "sq-postdrag"
            return self.obs | captures["sq-hover" if self.stage else before]

        def act(self, payload):
            self.stage += 1
            return True

    actions = [
        dict(action="hover", x=385 / 1024, y=(531.9 - 30) / 681),
        dict(action="drag", ax_id=-1, to_x=354 / 1024, to_y=(532 - 30) / 681),
        dict(done=True, action=None, remaining_steps=[]),
    ]

    async def complete(self, request, model, usage):
        action = actions[request.context["steps_completed"]]
        return json.dumps(answer | dict(ax_id=None, label="Handle") | action)

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = Probe(observation)
    screen = dict(frame=dict(x=0, y=0, w=1024, h=768), scale=2, is_main=True)
    opts = dict(
        task_id="two-looks", prompt="Drag the handle", allow_heal=False,
        selector_signals=["ax", "phash", "relative_xy"],
    )
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]))
        assert daemon.run(client, ws, **opts)["ok"]
        daemon.reset()
        replay = daemon.run(client, ws, **opts)
        assert replay["ok"] and replay["telemetry"]["vlm_calls"] == 0, replay["error"]
        assert [s["action"] for s in replay["steps"]] == ["hover", "drag"]
        daemon.reset()
        daemon.fresh = "sq-hover"  # Already visible before dispatch. The hover revealed nothing.
        missing = daemon.run(client, ws, **opts)
        assert missing["error"] == "HOVER_REVEAL_MISSING"
        assert [s["action"] for s in missing["steps"]] == ["hover", "hover"]


@pytest.mark.parametrize("action", ["click", "hover", "drag"])
@pytest.mark.parametrize("reference", ["settled", "missing", "window", "frame"])
def test_compile_anchors_from_current_capture(observation, captures, action, reference):
    settled = observation | captures["sq-postdrag"]
    delayed = observation | captures["sq-fresh"]
    previous = {
        "settled": settled,
        "missing": settled | dict(window_b64=None),
        "window": settled | dict(window_number=88),
        "frame": settled | dict(window_frame=settled["window_frame"] | dict(x=36)),
    }[reference]
    first = Trace(dict(action="hotkey", key="return"), delayed, Target(), after=previous)
    start = Target(383, 531.8, signal="vlm")
    if action == "drag":
        start.drop = Target(403, 531.8, reveal_box=dict(x=398, y=527, w=10, h=10))
    entry = Trace(dict(action=action), delayed, start)
    trace = [first, entry]
    if action == "hover":
        trace.append(Trace(dict(action="click"), delayed, Target(383, 531.8)))
    skill, _ = compile_trace("anchors", "Adjust", trace)
    step = skill["steps"][1]
    for point, prefix in [(start, ""), (start.drop, "to_")]:
        if not point:
            continue
        early = signals(Trace(entry.action, settled, point))
        late = signals(Trace(entry.action, delayed, point))
        assert early["visual_anchor_phash"] != late["visual_anchor_phash"]
        for field in ("visual_anchor_phash", "relative_window_xy"):
            assert step[prefix + field] == late[field]
    assert entry.observation is delayed
    entry.observation = delayed | dict(window_b64=None)
    missing = compile_trace("anchors", "Adjust", trace)[0]["steps"][1]
    assert not missing.get("visual_anchor_phash") and not missing.get("to_visual_anchor_phash")


def changed_patch(look, box):
    image = decode_image(look["window_b64"])
    ImageDraw.Draw(image).rectangle(box, fill="white")
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return look | dict(window_b64=base64.b64encode(buf.getvalue()).decode())


def test_measured_grip_checks_only_its_own_displacement(captures):
    post = captures["sq-postdrag"] | dict(ax_tree_json=dict(nodes=[dict(role="AXWindow", idx=0, parent=-1)]))
    source = dict(step_id="s1", action="drag", ok=True)
    run = SimpleNamespace(
        obs=post, result=dict(run_id="r", steps=[source]), options=dict(allow_heal=True),
        session=SimpleNamespace(hello=dict(screens=[dict(frame=post["window_frame"])])),
    )
    executor = SkillExecutor(run, {}, {"drag_corrections": {"s2": "s1"}}, "test")
    landing = measure_landing(captures["sq-predrag"], post, GRIP)
    executor.measured_landing = "s1", post, landing
    step = dict(action="drag", step_id="s2", relative_window_xy=[383 / 1024, (531.8 - 30) / 681])
    allowed = ["phash", "relative_xy"]
    offset = step | dict(to_offset=dict(dx=-28.5, dy=0))
    assert executor.target(offset, allowed).drop.x == pytest.approx(354.5)
    assert executor.target(step | dict(to_relative_window_xy=[0.35, 0.7]), allowed) is None
    assert executor.target(offset | dict(step_id="unrelated"), allowed) is None
    run.result["steps"].append(dict(step_id="scroll", action="scroll", ok=True))
    assert executor.target(offset, allowed) is None


@pytest.mark.parametrize("shift", [(0, 0), (36, 30)])
@pytest.mark.parametrize("change", ["none", "outside_band", "wrong_landing"])
def test_corrective_drag_replay(client, observation, monkeypatch, answer, captures, tmp_path, shift, change):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("HANDIWORK_EVENT_LOG", str(log))
    post, delayed = captures["sq-postdrag"], captures["sq-fresh"]
    corrected = changed_patch(delayed, (469, 626, 486, 645))
    # Both changes break the correction's image anchor. Only one changes the landing itself.
    replay_post = {
        "none": post,
        "outside_band": changed_patch(post, (420, 568, 542, 593)),
        "wrong_landing": changed_patch(post, (476, 626, 489, 643)),
    }[change]

    class Chain(Daemon):
        replay = False

        def snapshot(self):
            fresh = self.messages[-1]["payload"].get("include") == ["window"]
            middle = replay_post if self.replay else (delayed if fresh else post)
            look = [captures["sq-predrag"], middle, corrected][self.stage]
            dx, dy = shift if self.replay else (0, 0)
            frame = look["window_frame"] | dict(x=dx, y=30 + dy)
            return self.obs | look | dict(window_frame=frame)

        def act(self, payload):
            assert payload["action"] == "drag"
            self.stage += 1
            return True

    def drag(start, end):
        y = (531.8 - 30) / 681
        return dict(action="drag", ax_id=None, x=start / 1024, y=y, to_x=end / 1024, to_y=y)

    prompts = []
    actions = [drag(459.8, 371.7), drag(383, 354.5), dict(done=True, action=None, remaining_steps=[])]

    async def complete(self, request, model, usage):
        if request.context["purpose"] == "heal":
            return json.dumps(answer | drag(373.6, 345.1))
        prompts.append(request.prompt)
        return json.dumps(answer | actions[len(prompts) - 1])

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = Chain(observation)
    screen = dict(frame=dict(x=0, y=0, w=1280, h=800), scale=2, is_main=True)
    opts = dict(task_id="chain", prompt="Set amount", selector_signals=["ax", "phash", "relative_xy"])
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]))
        cold = daemon.run(client, ws, COMPILED, **opts)
        assert cold["ok"] and cold["compiled"] and len(prompts) == 3, cold["error"]
        assert "stopped short" in prompts[1]
        assert "short" not in prompts[2] and "corrected edge landed near" in prompts[2]
        assert "released at" in prompts[2] and "Held your proposal" not in prompts[2]
        daemon.reset()
        daemon.replay = True
        warm = daemon.run(client, ws, COMPILED, **opts)
    assert warm["ok"] and daemon.stage == 2, warm["error"]
    first, second = warm["steps"]
    assert first["resolved_by"] == "phash"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    (check,) = [event for event in events if event["event"] == "drag_grip_verification"]
    assert check["step_id"] == second["step_id"] and check["previous_step_id"] == first["step_id"]
    assert check["method"] == "measured_landing" and check["run_id"] == warm["run_id"]
    dx, dy = shift
    assert check["recorded_grip"] == pytest.approx((383 + dx, 531.8 + dy))
    if change == "wrong_landing":
        assert not check["verified"] and check["distance_pt"] > 5
        assert second["source"] == "healed" and warm["telemetry"]["vlm_calls"] == 1
        assert second["x"] == pytest.approx(373.6 + dx)
    else:
        assert check["verified"] and check["distance_pt"] < 5
        assert warm["telemetry"]["vlm_calls"] == 0 and second["source"] == "compiled"
        assert second["resolved_by"] == ("relative_xy" if change == "outside_band" else "phash")
        assert (second["x"], second["y"]) == pytest.approx((383 + dx, 531.8 + dy), abs=0.5)
        assert second["to_x"] == pytest.approx(354.5 + dx, abs=0.5)


@pytest.mark.parametrize("ruled", [False, True])
def test_fade_reveal_correct_export_replays_without_model(
    client, observation, monkeypatch, answer, captures, ruled,
):
    # Replace just the grip patch to simulate its appearance on the first hover.
    ready = captures["sq-predrag"]
    hidden = changed_patch(ready, (567, 620, 581, 634))
    landed = captures["sq-postdrag"]
    adjusted = changed_patch(landed, (451, 620, 485, 645))

    class Fade(Daemon):
        shift = (0, 0)

        def snapshot(self):
            before_hover = self.messages[-1]["payload"].get("include") == ["window"]
            middle = captures["sq-fresh"] if before_hover else landed
            look = [hidden, ready, middle, captures["sq-hover"], adjusted, adjusted][self.stage]
            dx, dy = self.shift
            frame = look["window_frame"] | dict(x=dx, y=30 + dy)
            root = dict(idx=0, parent=-1, role="AXWindow", frame=frame)
            export = dict(idx=1, parent=0, role="AXButton", title="Export",
                          frame=dict(x=100 + dx, y=60 + dy, w=80, h=24))
            nodes = [root, export]
            if ruled:
                for i, x in enumerate((168, 294, 421)):
                    nodes.append(dict(
                        idx=2 + i, parent=0, role="AXStaticText", value=f"00:00:0{4 * i}",
                        frame=dict(x=x + dx, y=508 + dy, w=56, h=16),
                    ))
            tree = self.obs["ax_tree_json"] | dict(nodes=nodes)
            return self.obs | look | dict(window_frame=frame, ax_tree_json=tree)

        def act(self, payload):
            assert payload["action"] == ["hover", "drag", "hover", "drag", "click"][self.stage]
            self.stage += 1
            return True

    prompts = []

    async def complete(self, request, model, usage):
        prompts.append(request.prompt)
        actions = [
            dict(action="hover", x=459.6 / 1024, y=502 / 681),
            dict(action="drag", ax_id=-1, to_x=372.7 / 1024, to_y=501.8 / 681),
            dict(action="hover", ax_id=EDGE_ID),
            dict(action="drag", ax_id=-1, to_x=0.35255, to_y=0.73682),
            dict(action="click", ax_id=1, label="Export"),
            dict(done=True, action=None, remaining_steps=[]),
        ]
        action = actions[request.context["steps_completed"]]
        return json.dumps(answer | dict(ax_id=None, label="Fade") | action)

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = Fade(observation)
    screen = dict(frame=dict(x=0, y=0, w=1280, h=800), scale=2, is_main=True)
    opts = dict(task_id="fade-export", prompt="Adjust fade and export", allow_heal=False, max_steps=8,
                selector_signals=["ax", "phash", "relative_xy"])
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]))
        cold = daemon.run(client, ws, COMPILED, **opts)
        assert cold["compiled"] and daemon.stage == 5, cold["error"]
        assert "stopped short" in prompts[2] and "release at about" in prompts[3]
        assert ("Ruler (time)" in prompts[0]) == ruled
        assert ("x ruler ≈" in prompts[1]) == ruled
        assert ("estimated grip ≈" in prompts[2]) == ruled
        for shift in [(0, 0), (36, 30)]:
            daemon.reset()
            daemon.shift = shift
            result = daemon.run(client, ws, COMPILED, **opts)
            assert result["ok"] and result["telemetry"]["vlm_calls"] == 0, result["error"]
            assert daemon.stage == 5
            for actual, original in zip(result["steps"], cold["steps"], strict=True):
                for key, delta in zip(("x", "y", "to_x", "to_y"), shift * 2, strict=True):
                    if key in original:
                        assert actual[key] == pytest.approx(original[key] + delta, abs=0.5)


def test_resting_shotcut_handle_survives_approval_delay(observation):
    # Lossless crops of rp-post, rp-hover and rp-hover2 from the replay probe.
    # The pointer stayed at (378.44, 530.48) for the last two frames, 0.6 s apart.
    looks = []
    with Image.open(Path(__file__).parent / "fixtures" / "shotcut-resting-hover.webp") as sheet:
        for i in range(3):
            image = Image.new("RGB", (1280, 851))
            image.paste(sheet.crop((0, i * 180, 180, (i + 1) * 180)), (383, 536))
            buf = io.BytesIO()
            image.save(buf, "PNG")
            looks.append(observation | dict(
                window_frame=dict(x=0, y=30, w=1024, h=681),
                window_image_size=dict(w=1280, h=851),
                window_b64=base64.b64encode(buf.getvalue()).decode(),
                window_number=2635,
            ))
    post, hover, resting = looks
    box = hover_reveal(post, hover, Target(378.44, 530.48)).boxes[-1]
    grip = Target(*center(box), reveal_box=box, drop=Target(355, 532))
    assert gesture_unchanged(hover, resting, grip)
    assert not gesture_unchanged(hover, post, grip)
    assert not gesture_unchanged(hover, changed_patch(hover, (462, 620, 480, 634)), grip)


def test_drop_animation_requires_an_independent_check(observation):
    frame = dict(x=0, y=0, w=320, h=180)
    zone = dict(idx=1, parent=0, role="AXGroup", title="Done", frame=dict(x=190, y=90, w=40, h=24))
    tree = dict(nodes=[dict(idx=0, parent=-1, role="AXWindow", frame=frame)])
    blank = observation | dict(window_frame=frame, ax_tree_json=tree)
    before = changed_patch(blank, (385, 185, 415, 215))
    grip = Target(100, 100, drop=Target(200, 100))
    # At 2x a single pixel in the 3pt sample is noise. A new patch needs other evidence.
    noisy = changed_patch(blank, (400, 200, 400, 200))
    assert gesture_unchanged(blank, noisy, grip)
    assert not gesture_unchanged(before, blank, grip)
    assert gesture_unchanged(before, blank, grip, to_offset=dict(dx=100, dy=0))
    assert not gesture_unchanged(before, blank, grip, to_offset=dict(dx=50, dy=0))
    tree["nodes"].append(zone)
    grip.drop = Target(200, 100, zone, "ax")
    assert gesture_unchanged(before, blank, grip)
    replaced = blank | dict(ax_tree_json=dict(nodes=[tree["nodes"][0], zone | dict(title="Other")]))
    assert not gesture_unchanged(before, replaced, grip, to_offset=dict(dx=100, dy=0))


def test_failed_correction_preserves_landing_through_wrong_hover(
    client, observation, monkeypatch, answer, captures, tmp_path
):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("HANDIWORK_EVENT_LOG", str(log))
    post = captures["sq-postdrag"]

    class MissedCorrection(Daemon):
        def snapshot(self):
            # The revealed handle really disappears after approval. No press should be sent.
            look = post if self.stage else captures["sq-predrag"]
            if self.stage == 2 and self.messages[-2]["type"] == "execute_step":
                look = captures["sq-hover"]
            root = dict(idx=0, parent=-1, role="AXWindow", frame=look["window_frame"])
            export = dict(idx=1, parent=0, role="AXButton", title="Export",
                          frame=dict(x=100, y=60, w=80, h=24))
            return self.obs | look | dict(ax_tree_json=self.obs["ax_tree_json"] | dict(nodes=[root, export]))

        def act(self, payload):
            self.stage += 1
            return True

    export = dict(action="click", ax_id=1, label="Export")
    drop = dict(action="drag", to_x=0.35255, to_y=0.73682)
    actions = [
        dict(action="drag", x=459.6 / 1024, y=502 / 681, to_x=372.7 / 1024, to_y=501.8 / 681),
        dict(action="hover", ax_id=EDGE_ID),
        drop | dict(ax_id=-1),
        dict(action="hover", x=0.8, y=0.5),
        export,
        drop | dict(x=385 / 1024, y=502 / 681),
        export,
        dict(done=True, action=None, remaining_steps=[]),
    ]
    prompts = []

    async def complete(self, request, model, usage):
        prompts.append(request.prompt)
        return json.dumps(answer | dict(ax_id=None, label="Fade") | actions[len(prompts) - 1])

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = MissedCorrection(observation)
    screen = dict(frame=dict(x=0, y=0, w=1280, h=800), scale=2, is_main=True)
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]))
        result = daemon.run(client, ws, HYBRID, task_id="miss", prompt="Adjust fade and export", max_steps=8)
    assert "No action ran" in prompts[3] and "stopped short" in prompts[3]
    assert "Held your proposal (click Export)" in prompts[5]
    assert result["ok"] and len(prompts) == len(actions), result["error"]
    assert [s["action"] for s in result["steps"]] == ["drag", "hover", "hover", "drag", "click"]
    events = [json.loads(line) for line in log.read_text().splitlines()]
    (held,) = [e for e in events if e["event"] == "landing_held"]
    assert held["step_id"] == result["steps"][0]["step_id"]
    assert [e["correction"] for e in events if e["event"] == "landing_note"] == [False, True]


@pytest.mark.parametrize("failure", ["DESTRUCTIVE_NOT_CONFIRMED", "USER_ABORT"])
@pytest.mark.parametrize("action", ["drag", "hover"])
async def test_refusal_does_not_consume_landing(observation, answer, captures, failure, action):
    options = dict(arm=HYBRID, task_id="refusal", prompt="Adjust fade")
    run = Run(options, SimpleNamespace(aborted={}), None, None)
    run.observe(observation | captures["sq-predrag"])
    actions = iter([
        dict(action="drag", x=459.6 / 1024, y=502 / 681, to_x=372.7 / 1024, to_y=501.8 / 681),
        dict(action=action, x=385 / 1024, y=502 / 681, to_x=0.35255, to_y=0.73682),
    ])

    async def propose():
        return answer | dict(ax_id=None, label="Fade") | next(actions)

    async def execute(*args, **kwargs):
        if run.trace:
            raise CoreError(failure)
        run.observe(observation | captures["sq-postdrag"])

    run.model, run.execute = propose, execute
    with pytest.raises(CoreError, match=failure):
        await run.model_loop()
    (drag,) = run.trace
    assert drag.landing.offers_mark and run.pending_landing is drag.landing
