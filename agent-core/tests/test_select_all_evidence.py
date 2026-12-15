"""hw-weekly-9 s48–50. The three identical AX looks are stored once, trimmed
to the original numbered controls through [30], the scrollbars and a sibling field.
"""

import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from test_runner_gate import pure_run
from test_service import Daemon
from test_typed_keys import Recording

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace, compile_trace
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.hybrid_grounder import Target, model_target, nodes, table
from handiwork_core.vlm.mock import MockProvider

DATA = json.loads((Path(__file__).parent / "fixtures" / "weekly-select-all.json").read_text())
CLICK, SELECT, TYPE = DATA["actions"]
VIEW = DATA["view"]


def move(run, step):
    index = 48 + len(run.trace)
    return run.model_move(
        step | dict(step_id=f"s{index}"), model_target(step, run.obs), run.obs, index, step["risk_level"]
    )


async def dispatch(run, step, after):
    proposal = move(run, step)
    entry = Trace(proposal.step, run.obs, proposal.target)
    await run.execute(proposal, "compiled", proposal.target.signal)
    run.trace.append(entry)
    run.observe(after)
    return proposal.preview["risk_level"]


async def clicked(view=VIEW, after=VIEW, reason="autopilot"):
    run = pure_run(Recording(reason))
    run.options["arm"] = runner.HYBRID
    run.bundle = view["bundle_id"]
    run.result = dict(run_id="test", steps=[])
    run.observe(view)
    await dispatch(run, CLICK, after)
    return run


def assert_type_risk(run, expected, step=TYPE):
    proposal = move(run, step)
    assert proposal.preview["risk_level"] == proposal.step["risk_level"] == expected
    # Recompile from the original rating to exercise the compiler independently.
    trace = run.trace + [Trace(step, run.obs, Target())]
    skill, _ = compile_trace("weekly", "Edit title", trace)
    assert skill["steps"][-1]["risk_level"] == expected


@pytest.mark.parametrize("whole_field", [False, True])
def test_title_live_compilation_and_zero_call_replay(client, observation, answer, monkeypatch, whole_field):
    class Editor(Daemon):
        def snapshot(self):
            view = self.obs | deepcopy(VIEW)
            field = table(view)[30]
            if not whole_field:
                # As in the real panel, other unnamed fields can make the
                # recipient ambiguous for whole-field readback.
                nodes(view).append(field | dict(idx=151, frame=dict(x=450, y=200, w=90, h=24)))
            if self.typed:
                field["value"] = self.typed
            return view

        def act(self, payload):
            assert not payload["confirmed"]
            assert payload["action"] == ["click", "hotkey", "type"][self.stage]
            if not self.stage:
                assert (payload["x"], payload["y"]) == (231, 385)
            else:
                assert payload["risk_level"] == "caution"
                if self.stage == 2:
                    assert payload["field"]["frame"] == table(VIEW)[30]["frame"]
                    self.typed = payload["text"]
            self.stage += 1
            return True

    async def complete(self, request, model, usage):
        steps = [CLICK, SELECT, TYPE, dict(done=True, action=None, remaining_steps=[])]
        return json.dumps(answer | dict(ax_id=None) | steps[request.context["steps_completed"]])

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = Editor(observation)
    opts = dict(task_id="weekly-title", prompt="Edit the title", selector_signals=["ax"])
    with client.websocket_connect("/ws") as ws:
        learned = daemon.run(client, ws, **opts)
        assert learned["ok"] and learned["compiled"] and daemon.typed == "EMBER", learned["error"]
        (saved,) = client.get("/api/skills").json()
        assert [s["risk_level"] for s in saved["steps"]] == ["safe", "caution", "caution"]
        assert [s["label"] for s in saved["steps"]] == [s["label"] for s in DATA["actions"]]
        daemon.reset()
        replay = daemon.run(client, ws, allow_heal=False, **opts)
        assert replay["ok"] and daemon.stage == 3 and daemon.typed == "EMBER", replay["error"]
        assert replay["telemetry"]["vlm_calls"] == 0


@pytest.mark.parametrize(
    "other",
    [
        SELECT,
        SELECT | dict(key="c"),
        SELECT | dict(modifiers=["cmd", "shift"]),
        dict(action="scroll", dx=0, dy=3, x=0.25, y=0.55, risk_level="safe"),
    ],
)
async def test_only_one_select_all_can_intervene(other):
    run = await clicked()
    assert await dispatch(run, SELECT, VIEW) == "caution"
    assert_type_risk(run, "caution")
    run.session.reason = "space"
    await dispatch(run, other, VIEW)
    assert run.field_proof is None
    assert_type_risk(run, "destructive")


async def test_another_key_is_not_select_all():
    run = await clicked()
    run.session.reason = "space"
    await dispatch(run, SELECT | dict(key="c"), VIEW)
    assert_type_risk(run, "destructive")


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize(
    "change",
    [
        "title",
        "identifier",
        "description",
        "frame",
        "owner",
        "owner_id",
        "dialog",
        "duplicate",
        "disabled",
        "readonly",
        "wrong_focus",
    ],
)
async def test_select_all_and_typing_require_the_same_live_evidence(when, change):
    start = deepcopy(VIEW)
    nodes(start).append(dict(idx=120, role="AXGroup", parent=0, title="Editor", identifier="firstPanel"))
    table(start)[30]["parent"] = 120
    changed = deepcopy(start)
    field = table(changed)[30]
    if change in ("title", "identifier", "description"):
        field[change] = "Different"
    elif change == "frame":
        field["frame"]["x"] += 0.25
    elif change == "owner":
        nodes(changed)[-1]["title"] = "Other"
    elif change == "owner_id":
        nodes(changed)[-1]["identifier"] = "secondPanel"
    elif change == "dialog":
        nodes(changed).append(dict(idx=122, parent=0, role="AXSheet", title="Save"))
    elif change == "duplicate":
        nodes(changed).append(field | dict(idx=122))
    elif change == "disabled":
        field["enabled"] = False
    elif change == "readonly":
        field["editable"] = False
    elif change == "wrong_focus":
        nodes(changed)[1]["focused"] = True
    run = await clicked(start, changed if when == "before" else start)
    if when == "before":
        run.session.reason = "space"
    await dispatch(run, SELECT, changed if when == "after" else start)
    assert_type_risk(run, "destructive")


@pytest.mark.parametrize("text", ["EMBER\n", "EMBER\t ", "Delete"])
async def test_selection_cannot_exempt_control_keys_or_consequential_text(text):
    run = await clicked()
    await dispatch(run, SELECT, VIEW)
    assert_type_risk(run, "destructive", TYPE | dict(text=text))


async def test_model_destructive_rating_survives_selection():
    run = await clicked()
    await dispatch(run, SELECT, VIEW)
    assert_type_risk(run, "destructive", TYPE | dict(risk_level="destructive"))


@pytest.mark.parametrize("turn", ["invalid", "held", "wait"])
@pytest.mark.parametrize("when", ["before", "after"])
async def test_no_proposal_gap_on_either_side_of_select_all(answer, monkeypatch, turn, when):
    run = await clicked()
    if when == "after":
        await dispatch(run, SELECT, VIEW)
    proposal = answer | dict(done=False, dismiss=False, ax_id=None)
    if turn == "wait":
        proposal.update(action=None)
        monkeypatch.setattr(runner.asyncio, "sleep", AsyncMock())
        run.refresh = AsyncMock()
    elif turn == "invalid":
        proposal.update(action="scroll", dx=0, dy=0)
    else:
        proposal.update(action="hotkey", key="o", modifiers=[])
    run.model = AsyncMock(side_effect=[proposal, RuntimeError("next turn")])
    with pytest.raises(RuntimeError, match="next turn"):
        await run.model_loop()
    if when == "before":
        run.session.reason = "space"
        await dispatch(run, SELECT, VIEW)
    assert move(run, TYPE).preview["risk_level"] == "destructive"


async def test_refused_select_all_cannot_preserve_evidence():
    run = await clicked()
    with pytest.raises(CoreError, match="DESTRUCTIVE_NOT_CONFIRMED"):
        await dispatch(run, SELECT | dict(risk_level="destructive"), VIEW)
    assert move(run, TYPE).preview["risk_level"] == "destructive"


@pytest.mark.parametrize("gap", [1, 2])
async def test_compression_cannot_create_click_evidence(gap):
    run = await clicked()
    await dispatch(run, SELECT, VIEW)
    trace = run.trace + [Trace(TYPE, run.obs, Target())]
    trace.insert(gap, Trace(dict(action="hover"), run.obs, Target(231, 385)))
    skill, _ = compile_trace("weekly", "Edit title", trace)
    assert [step["action"] for step in skill["steps"]] == ["click", "hotkey", "type"]
    assert skill["steps"][-1]["risk_level"] == "destructive"


async def test_renumbering_is_allowed_but_loss_of_raw_field_proof_is_final():
    view = deepcopy(VIEW)
    table(view)[30]["description"] = "Title"
    run = await clicked(view, view)
    rebuilt = deepcopy(view)
    table(rebuilt)[30]["idx"] = 140
    await dispatch(run, SELECT, rebuilt)
    assert_type_risk(run, "caution")
    # Normalization fills in a missing title from description. The raw identity changed.
    changed = deepcopy(rebuilt)
    table(changed)[30]["title"] = "Title"
    run.observe(changed)
    run.observe(rebuilt)
    assert move(run, TYPE).preview["risk_level"] == "destructive"


@pytest.mark.parametrize("attribute", ["title", "description", "identifier"])
async def test_field_own_words_still_count_on_both_steps(attribute):
    view = deepcopy(VIEW)
    table(view)[30][attribute] = "Replace All"
    run = await clicked(view, view, reason="space")
    assert move(run, SELECT).preview["risk_level"] == "destructive"
    await dispatch(run, SELECT, view)
    assert_type_risk(run, "destructive")
