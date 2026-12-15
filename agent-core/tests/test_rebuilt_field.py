"""hw-weekly-8 s41–43. The editor extends behind the scroll bars and tab strip."""

import json
from pathlib import Path

import pytest
from test_service import Daemon
from test_unfocused_entry import SELECT, clicked_run, duration_view

from handiwork_core.grounding.hybrid_grounder import Target, model_target, move_for, table
from handiwork_core.runner import FIELD_IDENTITY
from handiwork_core.vlm.mock import MockProvider

PANEL = json.loads((Path(__file__).parent / "fixtures" / "weekly-title.json").read_text())
TYPE = dict(action="type", text="EMBER", step_id="s43", label="Type title")


def title_view(observation, index=43):
    view = duration_view(observation)
    nodes = view["ax_tree_json"]["nodes"]
    nodes[1:] = [PANEL[0] | dict(idx=index), *PANEL[1:], nodes[1]]
    return view


def test_clipped_editor_and_unrelated_pane(observation):
    view = title_view(observation)
    field = next(i for i, n in table(view).items() if n["idx"] == 43)
    click = dict(action="click", ax_id=field)
    point = model_target(click, view)
    assert (point.x, point.y) == (231, 385)
    # A lone bar doesn't establish a viewport.
    view["ax_tree_json"]["nodes"].pop(3)
    point = model_target(click, view)
    assert (point.x, point.y) == (247.5, 417.5)


@pytest.mark.parametrize(
    "change", ["tab", "window", "focus", "move", "identifier", "disabled", "duplicate", "cut"]
)
async def test_invalid_click_proof_not_sent(observation, change):
    view = title_view(observation)
    run = await clicked_run(view)
    key = SELECT if change != "tab" else SELECT | dict(key="tab", label="Tab", modifiers=[])
    await run.execute(move_for(key, Target(), run.obs, 42), "compiled", None)
    fresh = title_view(observation, 71)
    tree = fresh["ax_tree_json"]
    field = tree["nodes"][1]
    if change == "window":
        fresh["window_number"] += 1
    elif change == "focus":
        tree["nodes"][-1]["focused"] = True
    elif change == "move":
        field["frame"] = field["frame"] | dict(x=79)
    elif change == "identifier":
        field["identifier"] = "other"
    elif change == "disabled":
        field["enabled"] = False
    elif change == "duplicate":
        tree["nodes"].append(field | dict(idx=72))
    elif change == "cut":
        tree["truncated"] = True
    run.observe(fresh)
    run.observe(view)
    await run.execute(move_for(TYPE, Target(), run.obs, 43), "compiled", None)
    payload = run.session.sent[-1][1]
    assert payload["action"] == "type" and "field" not in payload


def test_title_click_select_type_live_and_replay(client, observation, answer, monkeypatch):
    class Editor(Daemon):
        def snapshot(self):
            view = title_view(self.obs, 43 if self.stage < 2 else 71)
            if self.stage == 3:
                view["ax_tree_json"]["nodes"][1]["value"] = "EMBER"
            return view

        def act(self, payload):
            assert payload["action"] == ["click", "hotkey", "type"][self.stage]
            if self.stage == 0:
                assert (payload["x"], payload["y"]) == (231, 385)
            elif self.stage == 1:
                assert payload["key"] == "a" and payload["modifiers"] == ["cmd"]
            else:
                assert payload["field"] == {k: PANEL[0].get(k) for k in FIELD_IDENTITY}
                assert payload["text"] == "EMBER"
            self.stage += 1
            return True

    async def complete(self, request, model, usage):
        controls = table(request.context["observation"])
        field = next(i for i, node in controls.items() if node["idx"] in (43, 71))
        steps = [
            dict(action="click", ax_id=field, label="Title field"),
            dict(action="hotkey", key="a", modifiers=["cmd"], label="Select all"),
            dict(action="type", text="EMBER", label="Type title"),
            dict(done=True, action=None, remaining_steps=[]),
        ]
        return json.dumps(answer | dict(ax_id=None) | steps[request.context["steps_completed"]])

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = Editor(observation)
    opts = dict(task_id="title", prompt="Edit title", selector_signals=["ax"])
    with client.websocket_connect("/ws") as ws:
        learned = daemon.run(client, ws, **opts)
        assert learned["ok"] and learned["compiled"], learned["error"]
        daemon.reset()
        replay = daemon.run(client, ws, allow_heal=False, **opts)
        assert replay["ok"] and daemon.stage == 3, replay["error"]
        assert replay["telemetry"]["vlm_calls"] == 0
