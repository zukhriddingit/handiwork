"""An observation timeout is never evidence that a control disappeared."""

from unittest.mock import AsyncMock

import pytest
from test_cancelled_detours import look
from test_trim_landing import run_with
from test_weekly_replay import executor

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace, clipped_at, coordinate_node, screen_state
from handiwork_core.compiler.skill_executor import keyboard_dismissal_fits
from handiwork_core.contracts import CoreError
from handiwork_core.dialog_progress import DialogProgress
from handiwork_core.grounding.hybrid_grounder import (
    Target,
    ax_target,
    consent_prompt,
    element_at,
    least_sharing,
    move_for,
    nodes,
    safe_press_point,
)


@pytest.fixture(params=["partial", "empty", "timeout"])
def incomplete(request):
    obs = look("AXSheet")
    button = nodes(obs)[1] | dict(title="Accept all cookies")
    tree = dict(nodes=[nodes(obs)[0], button] if request.param == "partial" else [],
                truncated=request.param != "empty")
    return obs | dict(ax_tree_json=tree)


@pytest.mark.parametrize("step", [dict(action="type", text="draft\n"), dict(action="hotkey", key="return")])
def test_submission_requires_space(incomplete, step):
    assert move_for(step | dict(step_id="s1"), Target(), incomplete, 1).preview["risk_level"] == "destructive"


def test_unseen_controls_cannot_authorize_a_press(incomplete):
    node = nodes(look())[1] | dict(title="Accept all")
    p = Target(node["frame"]["x"], node["frame"]["y"], node)
    click = dict(action="click", ax_id=1)
    assert not safe_press_point(p, incomplete)
    assert consent_prompt(node, incomplete)
    assert ax_target(node, incomplete, "click") is None
    for attempt in (
        lambda: least_sharing(click, incomplete),
        lambda: element_at(incomplete, p.x, p.y),
        lambda: move_for(click, p, incomplete, 1),
    ):
        with pytest.raises(CoreError, match="MISSING_AX_TREE"):
            attempt()
    assert runner.gesture_change(look("AXSheet"), incomplete, p) == "ax_missing"
    assert not coordinate_node(Trace(click, incomplete, Target(p.x, p.y, signal="vlm")))
    assert screen_state(incomplete) is None


@pytest.mark.parametrize("role", ["AXWindow", "AXSheet", "AXMenu", "AXScrollArea"])
def test_coordinate_clipping(role):
    owner = dict(idx=0, parent=-1, role=role, frame=dict(x=10, y=10, w=20, h=20))
    assert clipped_at(dict(parent=0), 31, 20, {0: owner})


async def test_replay_needs_real_dialog_evidence(incomplete, monkeypatch):
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    step = dict(step_id="s1", action="click")
    context = dict(end_dialogs=[], dismiss_if_present={"s1": [["AXSheet", None, "Files"]]})
    replay = executor((dict(steps=[step]), context), incomplete)
    assert not replay.skip_dismissal(step)
    assert not keyboard_dismissal_fits(incomplete, set())
    with pytest.raises(CoreError, match="MISSING_AX_TREE"):
        replay.in_the_way(incomplete, "s1")
    replay.run.refresh = AsyncMock()
    replay.run.settle_tree = AsyncMock()
    replay.run.check_plan = lambda: None
    with pytest.raises(CoreError, match="MISSING_AX_TREE"):
        await replay.verify_end(step, 1)


def test_partial_look_preserves_protected_visit(incomplete):
    progress = DialogProgress()
    obs = look("AXSheet")
    progress.observe(obs)
    progress.executed(obs, dict(action="click"), obs)
    progress.executed(obs, dict(action="type"), incomplete)
    progress.observe(incomplete)
    progress.observe(obs)
    (visit,) = progress.visits.values()
    assert visit.protected and visit.count == 1


@pytest.mark.parametrize("missing", ["dialog_image", "empty", "cut", "empty_and_no_image"])
async def test_multiple_partial_looks_then_sheet(observation, monkeypatch, missing):
    monkeypatch.setattr(runner, "VISUAL_SAMPLE_S", 0.001)
    monkeypatch.setattr(runner, "VISUAL_SETTLE_S", 1)
    ready = observation | dict(ax_tree_json=look("AXSheet")["ax_tree_json"])
    opening = ready.copy()
    if missing in ("empty", "empty_and_no_image", "cut"):
        opening.update(ax_tree_json=dict(nodes=nodes(ready)[:1] if missing == "cut" else [], truncated=True))
    if missing in ("dialog_image", "empty_and_no_image"):
        opening.update(window_b64=None, window_image_size=None)
    observe = AsyncMock(side_effect=[opening, opening, ready, ready])
    run = run_with(ready, observe)
    await run.refresh(["ax_tree", "window"])
    assert run.obs == ready and 3 <= observe.await_count <= 4


async def test_partial_look_loop_is_bounded_even_without_sleep(incomplete, monkeypatch):
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    observe = AsyncMock(return_value=incomplete)
    run = run_with(incomplete, observe)
    await run.refresh(["ax_tree", "window"])
    assert 1 < observe.await_count <= 40
    assert not safe_press_point(Target(1, 1), run.obs)


async def test_return_dismissal_rechecks_the_refreshed_recipient():
    from test_typed_keys import node, player, replaying

    step = dict(step_id="s1", action="hotkey", key="return", modifiers=[], label="Close")
    context = {"dismiss_if_present": {"s1": [["AXSheet", None, "Notice"]]}}
    sheet = node(5, "AXSheet", (-470, 100, 200, 80), 0, title="Notice")
    replay, run = replaying(player("window", extra=[sheet]), [step], context)

    async def refresh(_):
        run.obs = player("window", extra=[sheet | {"title": "Replace?"}])

    run.refresh = refresh
    with pytest.raises(CoreError, match="DIALOG_STILL_PRESENT"):
        await replay.replay()
    run.execute.assert_not_awaited()


@pytest.mark.parametrize(
    "action",
    [
        dict(action="click", label="Save"),
        dict(action="hotkey", key="escape", dismiss=True),
        dict(action="type", text="name"),
    ],
)
def test_incomplete_boundary_cannot_be_compiled(action, incomplete):
    from handiwork_core.compiler.skill_compiler import (
        compile_trace,
        postcondition_look,
        typing_recipient,
        whole_field_selector,
    )

    for before, after in [(look(), incomplete), (incomplete, look())]:
        entry = Trace(action, before, Target(), after=after)
        with pytest.raises(CoreError, match="MISSING_AX_TREE"):
            compile_trace("test", "Save", [entry], context={})
        assert not typing_recipient(entry) and not whole_field_selector(entry)
        assert postcondition_look(entry, {})["ax_tree_json"].get("truncated") == after["ax_tree_json"].get(
            "truncated"
        )
        ex = executor((dict(steps=[]), {}), before)
        assert not ex.late_effect(dict(postcondition_ax_contains="Accept"), before, after)


async def test_missing_end_evidence_is_only_optional_for_legacy():
    ex = executor((dict(steps=[]), {"requires_end_check": True}), look())
    with pytest.raises(CoreError, match="MISSING_AX_TREE"):
        await ex.verify_end({}, 1)
    ex.context.clear()
    await ex.verify_end({}, 1)


def test_menu_alone_cannot_exclude_sheet():
    from handiwork_core.grounding.hybrid_grounder import complete_tree, model_target

    obs = look() | dict(ax_tree_json=dict(nodes=[dict(role="AXMenu")]))
    assert not complete_tree(obs)
    scroll = dict(action="scroll", x=0.5, y=0.5, dy=-2)
    assert model_target(scroll, obs | dict(ax_tree_json=None), pure=True).signal == "vlm"
    with pytest.raises(CoreError, match="MISSING_AX_TREE"):
        model_target(scroll, obs)


def test_same_title_different_dialog_owner_does_not_authorize_dismissal():
    panel = look("AXSheet")
    owner = ["AXSheet", None, "Files"]
    context = {"dialogs": {"s1": [owner]}, "dialog_ids": {"s1": [[*owner, "save-panel"]]}}
    ex = executor((dict(steps=[]), context), panel)
    sheet = nodes(panel)[5]
    sheet["identifier"] = "save-panel"
    assert ex.required_owners_present(panel, "s1")
    sheet["identifier"] = "import-panel"
    assert not ex.required_owners_present(panel, "s1")
    assert not ex.required_owners_present(look(), "s1")


async def test_same_bundle_process_change_during_gate():
    from test_runner_gate import RETURN, Session, pure_run, tree

    session = Session(tree("File name"))
    run = pure_run(session)
    run.obs.update(captured_pid=101, observation_id="a")
    seen = await session.observe()
    session.observe = AsyncMock(return_value=seen | dict(captured_pid=102, observation_id="b"))
    with pytest.raises(CoreError, match="FOCUS_CHANGED"):
        await run.focus_for_gate(RETURN)
    session.observe = AsyncMock(return_value=seen | dict(captured_pid=101, observation_id="c"))
    await run.focus_for_gate(RETURN)
    assert run.obs["observation_id"] == "c"


def test_twin_dialog_counts():
    panel = look("AXSheet")
    sheet = nodes(panel)[5]
    sheet.update(title=None, identifier=None)
    owner = ["AXSheet", None, None, None]
    ex = executor((dict(steps=[]), {"dialog_ids": {"s1": [owner, owner]}}), panel)
    assert not ex.required_owners_present(panel, "s1")
    nodes(panel).append(sheet | dict(idx=200))
    assert ex.required_owners_present(panel, "s1")
    nodes(panel).append(sheet | dict(idx=201))
    assert not ex.required_owners_present(panel, "s1")
