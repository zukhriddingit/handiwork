"""hw-weekly-7 s15/s16. Only the window reports focus after clicking Duration."""

import json
from pathlib import Path

import pytest
from test_runner_gate import pure_run
from test_service import Daemon
from test_typed_keys import Recording

from handiwork_core.compiler.skill_compiler import Trace, compile_trace
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.hybrid_grounder import Target, center, move_for, table
from handiwork_core.vlm.mock import MockProvider

DATA = json.loads((Path(__file__).parent / "fixtures" / "weekly-duration.json").read_text())
CLICK = dict(action="click", label=DATA["click_label"], step_id="s15")
TYPE = DATA["typing"] | dict(step_id="s16")
SELECT = TYPE | dict(action="hotkey", text=None, key="a", modifiers=["cmd"], label="Select to replace")


def duration_view(observation, **changes):
    frame = dict(x=0, y=30, w=1024, h=680)
    tree = observation["ax_tree_json"]
    root = tree["nodes"][0] | dict(focused=True, frame=frame)
    field = DATA["field"] | changes
    tree = tree | dict(nodes=[root, field], window_frame=frame)
    return observation | dict(ax_tree_json=tree, window_number=43, window_frame=frame)


def click_trace(obs, step=CLICK):
    node = obs["ax_tree_json"]["nodes"][1]
    return Trace(step, obs, Target(*center(node["frame"]), node, "ax"))


def level(run, step=TYPE):
    move = run.model_move(step, Target(), run.obs, 16, step["risk_level"])
    assert move.preview["risk_level"] == move.step["risk_level"]
    return move.preview["risk_level"]


async def clicked_run(obs, step=CLICK, failed=False):
    class Session(Recording):
        async def ask(self, kind, *args, **kwargs):
            result = await super().ask(kind, *args, **kwargs)
            if failed and kind == "execute_step":
                return result | dict(ok=False, error_code="ACTUATION_FAILED")
            return result

    run = pure_run(Session("space"))
    run.bundle = obs["bundle_id"]
    run.observe(obs)
    run.result = dict(run_id="test", steps=[])
    move = move_for(step, click_trace(run.obs, step).target, run.obs, 15)
    if failed:
        with pytest.raises(CoreError, match="ACTUATION_FAILED"):
            await run.execute(move, "compiled", "ax")
    else:
        await run.execute(move, "compiled", "ax")
    run.observe(obs)
    return run


@pytest.mark.parametrize("action", ["click", "double_click"])
async def test_duration_entry_and_select_all(observation, action):
    view = duration_view(observation)
    click = CLICK | dict(action=action)
    run = await clicked_run(view, click)
    assert level(run) == level(run, SELECT) == "caution"
    for step in (TYPE, SELECT):
        entries = [click_trace(view, click), Trace(step, view, Target())]
        skill, _ = compile_trace("duration", "duration", entries)
        assert skill["steps"][1]["risk_level"] == "caution"
    for step in (
        TYPE | dict(text=TYPE["text"] + "\n"),
        TYPE | dict(text="delete"),
        TYPE | dict(label="Replace and send"),
        TYPE | dict(risk_level="destructive"),
        SELECT | dict(key="tab", modifiers=[]),
    ):
        assert level(run, step) == "destructive"


@pytest.mark.parametrize(
    "changes",
    [
        dict(role="AXButton"),
        dict(enabled=False),
        dict(editable=False),
        dict(title="Replace with"),
        dict(description="Replace with"),
        dict(identifier="replaceWith"),
    ],
)
async def test_ineligible_or_risky_click(observation, changes):
    view = duration_view(observation, **changes)
    run = await clicked_run(view)
    assert level(run) == "destructive"
    skill, _ = compile_trace("duration", "duration", [click_trace(view), Trace(TYPE, view, Target())])
    assert skill["steps"][1]["risk_level"] == "destructive"


async def test_failed_click_and_intervening_attempts(observation):
    view = duration_view(observation)
    assert level(await clicked_run(view, failed=True)) == "destructive"
    run = await clicked_run(view)
    select = run.model_move(SELECT, Target(), run.obs, 16, "safe")
    await run.execute(select, "compiled", None)
    run.observe(view)
    # One successful select-all preserves evidence for typing only.
    assert level(run) == "caution"
    assert level(run, SELECT) == "destructive"
    run = await clicked_run(view)
    run.session.reason = "autopilot"
    refused = SELECT | dict(risk_level="destructive")
    with pytest.raises(CoreError, match="DESTRUCTIVE_NOT_CONFIRMED"):
        await run.execute(move_for(refused, Target(), view, 16), "compiled", None)
    assert level(run) == "destructive"


async def test_reusing_a_move_after_refusal_cannot_reuse_click_evidence(observation):
    view = duration_view(observation)
    run = await clicked_run(view)
    move = run.model_move(TYPE, Target(), run.obs, 16, "safe")
    assert move.preview["risk_level"] == "caution"
    run.session.reason = "autopilot"
    with pytest.raises(CoreError, match="MISSING_TEXT"):
        await run.execute(
            move_for(dict(action="type", step_id="other"), Target(), view, 16), "compiled", None
        )
    with pytest.raises(CoreError, match="DESTRUCTIVE_NOT_CONFIRMED"):
        await run.execute(move, "compiled", None)
    assert move.preview["risk_level"] == "destructive"


def test_compression_cannot_manufacture_adjacency(observation):
    view = duration_view(observation)
    hover = Trace(dict(action="hover"), view, Target(125, 355))
    skill, _ = compile_trace("duration", "duration", [click_trace(view), hover, Trace(TYPE, view, Target())])
    assert [s["action"] for s in skill["steps"]] == ["click", "type"]
    assert skill["steps"][-1]["risk_level"] == "destructive"


async def test_focus_overrides_click_and_window_change_expires_it(observation):
    view = duration_view(observation)
    run = await clicked_run(view)
    focused = dict(idx=93, parent=0, role="AXButton", focused=True)
    run.observe(view | dict(ax_tree_json=dict(nodes=[*view["ax_tree_json"]["nodes"], focused])))
    assert level(run) == "destructive"
    run = await clicked_run(duration_view(observation, title="Replace with"))
    run.observe(duration_view(observation, focused=True))
    assert level(run) == "caution"
    run = await clicked_run(view)
    run.observe(view | dict(window_number=44))
    assert level(run) == "destructive"
    run.observe(view)
    assert level(run) == "destructive"


@pytest.mark.parametrize("entry", [TYPE, SELECT])
def test_autopilot_learning_and_replay_without_focus(client, observation, answer, monkeypatch, entry):
    class Duration(Daemon):
        def snapshot(self):
            view = duration_view(self.obs)
            nodes = view["ax_tree_json"]["nodes"]
            # A second unnamed input, as in the Filters panel.
            nodes.append(nodes[1] | dict(idx=102, frame=dict(x=210, y=343, w=120, h=24)))
            if self.stage == 2 and entry is TYPE:
                nodes[1]["value"] = TYPE["text"]
            return view

        def act(self, payload):
            assert not payload["confirmed"]
            assert payload["action"] == ["click", entry["action"]][self.stage]
            if self.stage:
                assert payload["risk_level"] == "caution"
            self.stage += 1
            return True

    async def complete(self, request, model, usage):
        controls = table(request.context["observation"])
        field = next(i for i, node in controls.items() if node["idx"] == 92)
        steps = [
            dict(action="click", ax_id=field, label=DATA["click_label"]),
            {k: v for k, v in entry.items() if k != "step_id"},
            dict(done=True, action=None, remaining_steps=[]),
        ]
        return json.dumps(answer | dict(ax_id=None) | steps[request.context["steps_completed"]])

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = Duration(observation)
    opts = dict(task_id="duration", prompt="Edit duration", selector_signals=["ax"])
    with client.websocket_connect("/ws") as ws:
        learned = daemon.run(client, ws, **opts)
        assert learned["ok"] and learned["compiled"], learned["error"]
        assert client.get("/api/skills").json()[0]["steps"][1]["risk_level"] == "caution"
        daemon.reset()
        replay = daemon.run(client, ws, allow_heal=False, **opts)
        assert replay["ok"] and daemon.stage == 2, replay["error"]
        assert replay["telemetry"]["vlm_calls"] == 0
