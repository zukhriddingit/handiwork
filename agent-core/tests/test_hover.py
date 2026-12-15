import copy
import json

import pytest
from test_drag import SCREEN
from test_service import Daemon, send

from handiwork_core.compiler.skill_compiler import Trace, compile_trace, selection_evidence
from handiwork_core.compiler.skill_schema import Skill
from handiwork_core.contracts import SCHEMAS, CoreError, validator
from handiwork_core.grounding.hybrid_grounder import Target, model_target, move_for
from handiwork_core.runner import clean_action

HOVER = dict(action="hover", ax_id=1, step_id="s1", label="Reveal handle")


def test_hover_contract_and_planner(observation):
    examples = json.loads((SCHEMAS / "fixtures/hover_examples.json").read_text())
    Skill.model_validate(examples["skill"])
    validator("run.schema.json#/$defs/run_step").validate(examples["run_step"])
    check = validator("ipc.schema.json#/$defs/execute_step")
    step = dict(action="hover", plan_id="p", step_id="h", x=-20, y=12)
    assert check.is_valid(step)
    for bad in (dict(x=None), dict(key="a"), dict(modifiers=["cmd"]), dict(duration_ms=2001)):
        assert not check.is_valid(step | bad)
    for duration in (99, 2001, 300.5):
        with pytest.raises(CoreError, match="INVALID_HOVER_DURATION"):
            model_target(HOVER | dict(duration_ms=duration), observation)
    action = clean_action(HOVER | dict(key="a", modifiers=["cmd"], text="hello", label="Delete"))
    preview = move_for(action, model_target(action, observation), observation, 1).preview
    assert preview["duration_ms"] == 300 and preview["risk_level"] == "safe"
    assert not preview["modifiers"] and "key" not in preview and "text" not in preview


def test_only_reveal_hover_survives(observation):
    target = model_target(HOVER, observation)
    hover = Trace(HOVER | dict(duration_ms=550), observation, target)
    click = Trace(dict(action="click"), observation, target)
    far = Trace(HOVER, observation, Target(-200, 195))
    entries = [far, hover, Trace(dict(action="move"), observation, Target()), click, far, click, hover]
    skill, _ = compile_trace("reveal", "Reveal row action", entries)
    assert [s["action"] for s in skill["steps"]] == ["hover", "click", "click"]
    assert skill["steps"][0]["duration_ms"] == 550
    # Mere proximity to a subsequent action doesn't turn a one-shot edge probe into a skill step.
    hover.edge_hover = True
    skill, _ = compile_trace("probe", "Locate handle", [hover, click])
    assert [s["action"] for s in skill["steps"]] == ["click"]


@pytest.mark.parametrize("source", ["selection", "next_target", "explicit"])
def test_hover_does_not_learn_text_from_the_dwell(source):
    # Minimal AX excerpt from rp-post -> rp-hover. The window owns the bubble
    # directly, with neither a tooltip role nor a special subrole.
    frame = dict(x=0, y=30, w=1024, h=681)
    root = dict(idx=0, parent=-1, role="AXWindow", subrole="AXStandardWindow", frame=frame)
    tip = dict(
        idx=113, parent=0, role="AXStaticText", value="clip.mp4<br>00:00:10.000",
        frame=dict(x=392, y=515, w=81, h=32),
    )
    handle = dict(idx=114, parent=0, role="AXButton", title="Handle", frame=dict(x=370, y=526, w=15, h=12))
    before = dict(bundle_id="example.editor", window_frame=frame, ax_tree_json=dict(nodes=[root]))
    after = before | dict(ax_tree_json=dict(nodes=[root, tip, handle]))
    action = dict(action="hover", label="Upper-right fade handle corner of the timeline clip")
    if source == "explicit":
        action["postcondition_ax_contains"] = tip["value"]
    hover = Trace(action, before, Target(378.4, 530.5, signal="vlm"), after)
    assert selection_evidence(hover) is None
    grip = Target(377.6, 534, handle if source == "next_target" else None, drop=Target(350.8, 534))
    drag = Trace(dict(action="drag", label="Adjust"), after, grip)
    skill, _ = compile_trace("handle", "Adjust handle", [hover, drag])
    assert [step["action"] for step in skill["steps"]] == ["hover", "drag"]
    assert "postcondition_ax_contains" not in skill["steps"][0]


@pytest.mark.parametrize("kind", ["role", "ancestor", "hover", "idle", "rich_text", "status"])
def test_pointer_postconditions_exclude_transient_help_but_keep_status(observation, kind):
    before = observation
    after = copy.deepcopy(before)
    tree = after["ax_tree_json"]["nodes"]
    text = "Handle<br>Details" if kind == "rich_text" else "Handle details"
    if kind == "ancestor":
        tree.append(dict(idx=10, parent=0, role="AXHelpTag"))
    tree.append(dict(
        idx=11, parent=10 if kind == "ancestor" else 0, role="AXStaticText", title=text,
        subrole="AXToolTip" if kind == "role" else None, frame=dict(x=-230, y=95, w=64, h=32),
    ))
    point = Target(-240, 109, signal="vlm")
    click = Trace(dict(action="click", label="Handle"), before, point, after)
    entries = [click]
    if kind in {"hover", "idle"}:
        # The help disappears on pointer movement or between settled observations.
        entries.append(Trace(HOVER, after if kind == "hover" else before, point, before))
    skill, _ = compile_trace("adjust", "Adjust handle", entries)
    assert skill["steps"][0].get("postcondition_ax_contains") == (text if kind == "status" else None)


class RevealDaemon(Daemon):
    def snapshot(self):
        obs = copy.deepcopy(self.obs)
        tree = obs["ax_tree_json"]["nodes"]
        tree[1].update(title="Clip", identifier="clip")
        tree[3].update(title="Track", identifier="track")
        if self.stage == 0:
            obs["window_b64"] = obs["crop_b64"]
            obs["window_image_size"] = dict(w=512, h=512)
        elif self.stage == 1:
            obs["cursor"] = dict(x=-415, y=81)
            if self.drift:
                tree[3].update(title="Track 2", identifier="track2")
                tree[3]["frame"]["x"] -= 35
        else:
            tree.append(dict(role="AXStaticText", title="Moved", idx=4, parent=0))
        return obs

    def act(self, p):
        assert p["action"] == ["hover", "drag"][self.stage]
        if self.stage == 0:
            assert p["duration_ms"] == 375
        self.stage += 1
        return True


def test_hover_before_grip_match_and_repair(client, observation):
    daemon = RevealDaemon(observation)
    opts = dict(task_id="reveal_handle", prompt="Reveal the handle and drag it")
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        cold = daemon.run(client, ws, **opts)
        assert cold["ok"] and cold["compiled"]
        assert cold["steps"][0]["duration_ms"] == 375
        looks = [e["payload"]["include"] for e in daemon.messages if e["type"] == "observe_request"]
        assert looks.count(["window"]) == 1
        assert "crop" in looks[-3] and looks[-2] == ["ax_tree", "window"] and "crop" in looks[-1]
        daemon.reset()
        warm = daemon.run(client, ws, selector_signals=["phash"], **opts)
        assert warm["ok"] and warm["telemetry"]["vlm_calls"] == 0
        # Image anchors can still request a window to resolve the target before the preview.
        # Only the drag also needs an immediate post-approval check here.
        for i, message in enumerate(daemon.messages):
            if message["type"] == "execute_step":
                before = daemon.messages[i - 1]
                if message["payload"]["action"] == "drag":
                    assert before["payload"]["include"] == ["ax_tree", "window"]
                else:
                    assert before["type"] != "observe_request"
        assert [s["resolved_by"] for s in warm["steps"]] == ["phash", "phash"]
        plans = [e["payload"]["steps"] for e in daemon.messages if e["type"] == "flight_path_preview"]
        assert [[s["action"] for s in plan] for plan in plans] == [["hover"], ["drag"]]
        daemon.reset()
        daemon.drift = True
        healed = daemon.run(client, ws, selector_signals=["ax"], **opts)
        assert healed["ok"] and healed["telemetry"]["heals"] == 1
        assert not any(
            e["type"] == "observe_request" and e["payload"]["include"] == ["window"]
            for e in daemon.messages
        )
        assert [s["source"] for s in healed["steps"]] == ["compiled", "healed"]
        assert healed["steps"][1]["to_x"] == -260
