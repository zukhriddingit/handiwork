"""A field-entry label depends on the current recipient and one successful click."""

import json
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import pytest
from test_compile_line_break import text_area, typing
from test_rebuilt_field import title_view
from test_runner_gate import pure_run
from test_service import Daemon
from test_typed_keys import Recording
from test_unfocused_entry import CLICK, SELECT, TYPE, click_trace, clicked_run, duration_view, level

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace, compile_trace, compress, preceding_field
from handiwork_core.grounding.hybrid_grounder import (
    Target,
    field_entry,
    move_for,
    nodes,
    risk_for,
    table,
)
from handiwork_core.vlm.mock import MockProvider


async def test_tab_is_not_a_field_entry(observation):
    view = duration_view(observation)
    run = await clicked_run(view)
    tab = TYPE | dict(text="EMBER\t ")
    assert not field_entry(tab)
    assert level(run, tab) == "destructive"
    assert risk_for(tab, nodes(view)[1]) == "destructive"
    await run.execute(move_for(tab, Target(), run.obs, 2), "compiled", None)
    assert run.caret_field is None


@pytest.mark.parametrize(
    "change",
    [
        "title",
        "description",
        "identifier",
        "duplicate",
        "gone",
        "moved",
        "disabled",
        "readonly",
        "secure",
        "dialog",
        "role",
    ],
)
async def test_judge_the_current_clicked_field(observation, change):
    original = duration_view(observation)
    fresh = deepcopy(original)
    tree = nodes(fresh)
    field = tree[1]
    field["idx"] = 17
    if change in {"title", "description", "identifier"}:
        field[change] = "Replace with"
        assert preceding_field(click_trace(original), fresh) is (None if change == "identifier" else field)
    elif change == "duplicate":
        tree.append(field | dict(idx=18))
    elif change == "gone":
        tree.pop()
    elif change == "moved":
        field["frame"]["x"] += 0.5
    elif change == "disabled":
        field["enabled"] = False
    elif change == "readonly":
        field["editable"] = False
    elif change == "secure":
        field["subrole"] = "AXSecureTextField"
        assert risk_for(TYPE, field) == "destructive"
    elif change == "dialog":
        tree.append(dict(idx=18, parent=0, role="AXGroup", subrole="AXApplicationDialog"))
    elif change == "role":
        field["role"] = "AXTextArea"
    run = await clicked_run(original)
    run.observe(fresh)
    for step in (TYPE, SELECT):
        assert level(run, step) == "destructive"
        skill, _ = compile_trace("field", "Edit", [click_trace(original), Trace(step, fresh, Target())])
        assert skill["steps"][-1]["risk_level"] == "destructive"


@pytest.mark.parametrize("focused", [True, False])
async def test_spin_box_parent_is_judged_even_when_not_focused(observation, focused):
    view = duration_view(observation, parent=45, focused=focused)
    nodes(view).append(dict(idx=45, parent=0, role="AXIncrementor", title="Replace index"))
    run = await clicked_run(view)
    assert level(run) == level(run, SELECT) == "destructive"


@pytest.mark.parametrize("hold", ["invalid", "key", "behind", "repeat", "dialog", "wait"])
async def test_held_proposal_consumes_the_click(observation, answer, monkeypatch, hold):
    view = duration_view(observation)
    run = await clicked_run(view)
    run.options["arm"] = runner.HYBRID
    run.trace.append(run.last_click)
    assert level(run) == "caution"
    proposal = answer | dict(action="click", ax_id=1, done=False, dismiss=False)
    if hold == "invalid":
        proposal.update(action="scroll", dx=0, dy=0)
    elif hold == "key":
        proposal.update(action="hotkey", key="o", modifiers=[])
    elif hold == "behind":
        proposal.update(ax_id=None, x=0.75, y=0.8)
        run.look_was_behind = AsyncMock(return_value=view)
        run.moved_on = Mock(return_value=True)
    elif hold == "repeat":
        run.repeat_reason = Mock(return_value="unchanged")
        run.goal_achieved = AsyncMock(return_value=False)
    elif hold == "dialog":
        visit = Mock(count=10)
        visit.warning.return_value = None
        visit.needs_hold.return_value = True
        monkeypatch.setattr(runner.DialogProgress, "observe", lambda *_: visit)
    else:
        proposal.update(action=None)
        run.hover_samples = (run.last_click, [])
        monkeypatch.setattr(runner.asyncio, "sleep", AsyncMock())
    run.refresh = AsyncMock()
    run.model = AsyncMock(side_effect=[proposal, RuntimeError("next turn")])
    with pytest.raises(RuntimeError, match="next turn"):
        await run.model_loop()
    assert level(run) == "destructive" and run.last_click is None
    assert run.hover_samples is None and run.field_proof is None
    assert len(run.result["steps"]) == 1


@pytest.mark.parametrize("change", ["name", "identifier", "dialog", "none"])
async def test_click_proof_checks_post_click_focus_and_owners(observation, change):
    view = title_view(observation)
    nodes(view)[1]["parent"] = 52
    nodes(view).append(dict(idx=52, role="AXGroup", parent=0, title="Panel", identifier="panelA"))
    nodes(view)[-2]["focused"] = True  # caret in a different widget before clicking
    run = pure_run(Recording("space"))
    run.bundle = view["bundle_id"]
    run.observe(view)
    run.result = dict(run_id="test", steps=[])
    target = click_trace(view).target
    target.x, target.y = 231, 385
    await run.execute(move_for(CLICK, target, view, 1), "compiled", "ax")
    fresh = deepcopy(view)
    nodes(fresh)[-2]["focused"] = False
    run.observe(fresh)
    await run.execute(move_for(SELECT, Target(), run.obs, 2), "compiled", None)
    current = deepcopy(fresh)
    if change == "name":
        nodes(current)[-1]["title"] = "Other"
    elif change == "identifier":
        nodes(current)[-1]["identifier"] = "panelB"
    elif change == "dialog":
        nodes(current).append(dict(idx=72, role="AXSheet", parent=0))
    run.observe(current)
    await run.execute(move_for(TYPE, Target(), run.obs, 3), "compiled", None)
    assert ("field" in run.session.sent[-1][1]) == (change == "none")


def test_joined_parameter_keeps_only_original_adjacency():
    start, mid, end = [text_area(value, False) for value in ("", "EM", "EMBER")]
    first, second = typing(start, mid, "EM"), typing(mid, end, "BER")
    click = click_trace(start)
    prior = {id(first): click}
    kept = compress([click, first, second], {"episode": "EMBER"}, prior=prior)
    assert len(kept) == 2 and kept[1].action["text"] == "EMBER"
    assert prior[id(kept[1])] is click


def test_whole_field_replay_helper_preserves_the_duration_click(client, observation, answer, monkeypatch):
    class Duration(Daemon):
        def snapshot(self):
            return duration_view(self.obs, value=self.typed or "00:00:00.633")

        def act(self, payload):
            assert not payload["confirmed"]
            if payload["action"] == "type":
                assert payload["risk_level"] == "caution"
                self.typed = payload["text"]
            self.stage += 1
            return True

    async def complete(self, request, model, usage):
        field = next(i for i, n in table(request.context["observation"]).items() if n["idx"] == 92)
        steps = [
            dict(action="click", ax_id=field),
            dict(action="type", text=TYPE["text"], label=TYPE["label"]),
            dict(done=True, action=None, remaining_steps=[]),
        ]
        return json.dumps(answer | dict(ax_id=None) | steps[request.context["steps_completed"]])

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = Duration(observation)
    opts = dict(task_id="duration", prompt="Edit duration", selector_signals=["ax"])
    with client.websocket_connect("/ws") as ws:
        learned = daemon.run(client, ws, **opts)
        assert learned["ok"] and learned["compiled"], learned["error"]
        daemon.reset()
        replay = daemon.run(client, ws, allow_heal=False, **opts)
        assert replay["ok"] and replay["telemetry"]["vlm_calls"] == 0, replay["error"]
        assert [s["action"] for s in replay["steps"]] == ["click", "hotkey", "type"]


@pytest.mark.parametrize("change", ["identifier", "owner", "panel", "point", "focus"])
async def test_direct_typing_loses_click_evidence_even_on_intermediate_look(observation, change):
    original = duration_view(observation, identifier="shipping_notes")
    nodes(original)[1]["parent"] = 52
    nodes(original).append(dict(idx=52, parent=0, role="AXGroup", title="Shipping", identifier="shipping"))
    run = await clicked_run(original)
    assert run.last_click
    current = deepcopy(original)
    if change == "identifier":
        nodes(current)[1].pop("identifier")
    elif change == "owner":
        nodes(current)[2]["identifier"] = "billing"
    elif change == "panel":
        nodes(current)[2]["title"] = "Billing"
    elif change == "point":
        run.last_click.target.x = 0
    else:
        nodes(current).append(dict(idx=72, parent=0, role="AXButton", focused=True))
    run.observe(current)
    run.observe(original)
    assert run.last_click is None and level(run) == "destructive"


async def test_plain_select_all_rechecks_focused_field_without_click(observation):
    view = duration_view(observation)
    step = SELECT | dict(label="Select all")
    move = move_for(step, Target(), view, 1)
    assert move.preview["risk_level"] != "destructive"
    run = pure_run(Recording("space"))
    run.bundle = view["bundle_id"]
    run.observe(duration_view(observation, title="Replace All", focused=True))
    run.result = dict(run_id="test", steps=[])
    await run.execute(move, "compiled", None)
    assert move.preview["risk_level"] == "destructive"


async def test_replay_refreshes_plain_select_all_without_click(observation):
    from handiwork_core.compiler.skill_executor import SkillExecutor

    run = pure_run(Recording("space"))
    run.result = dict(run_id="test", steps=[])
    run.options.update(selector_signals=["ax"], allow_heal=False)
    run.observe(duration_view(observation) | dict(bundle_id=run.bundle))
    run.refresh = AsyncMock(side_effect=RuntimeError("fresh look"))
    step = SELECT | dict(label="Select all")
    skill = dict(skill_id="test", steps=[step], stats=dict(runs=0))
    with pytest.raises(RuntimeError, match="fresh look"):
        await SkillExecutor(run, skill, {}, "test").replay()
    run.refresh.assert_awaited_once_with(["ax_tree"])
    assert not run.session.sent
