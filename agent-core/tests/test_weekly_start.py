"""hw-weekly-5 s2–3 placement and s10 keyboard focus."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from test_drag_landing import capture
from test_ruled_item import scene
from test_runner_gate import Session, pure_run, risk

from handiwork_core.compiler.skill_compiler import Trace, compile_trace
from handiwork_core.grounding.drag_landing import measure_landing
from handiwork_core.grounding.hybrid_grounder import Target, model_target, move_for, risk_for
from handiwork_core.runner import Run

FIXTURES = Path(__file__).parent / "fixtures"
DATA = json.loads((FIXTURES / "weekly-start.json").read_text())
SELECT = DATA["select"] | dict(step_id="s10")
TYPE = dict(action="type", text="EMBER", label="Replace the text with EMBER", step_id="s11")


def test_select_all_in_focused_spin_box(observation, monkeypatch, tmp_path):
    monkeypatch.setenv("HANDIWORK_EVENT_LOG", str(tmp_path / "events"))
    obs = observation | dict(ax_tree_json=dict(nodes=[*DATA["focus"], dict(role="AXWindow")]))
    target = model_target(SELECT, obs)
    run = SimpleNamespace(result={"run_id": "test"})
    move = Run.model_move(run, SELECT, target, obs, 10, "safe")
    assert move.preview["risk_level"] == move.step["risk_level"] == "caution"
    skill, _ = compile_trace("edit", "edit", [Trace(move.step, obs, target)])
    saved = skill["steps"][0]
    assert saved["risk_level"] == "caution"
    assert move_for(saved, target, obs, 1).preview["risk_level"] == "caution"
    unfocused = observation | dict(ax_tree_json=None)
    assert move_for(saved, target, unfocused, 1).preview["risk_level"] == "destructive"
    for step in (SELECT, TYPE):
        advised = Run.model_move(run, step | dict(risk_level="destructive"), target, obs, 1, "destructive")
        assert advised.step["risk_level"] == advised.preview["risk_level"] == "destructive"


@pytest.mark.parametrize("step", [SELECT, TYPE])
async def test_replacement_label_requires_field_evidence_in_vision_arm(step):
    session = Session(dict(nodes=[*DATA["focus"], dict(role="AXWindow")]))
    run = pure_run(session)
    assert risk(run, step) == "destructive"
    await run.focus_for_gate(step)
    assert session.calls == [["ax_tree"]]
    assert risk(run, step) == "caution"


@pytest.mark.parametrize("role", ["AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"])
def test_replacing_field_contents_is_caution(role):
    field = dict(role=role, focused=True)
    assert risk_for(TYPE, field) == "caution"
    assert risk_for(TYPE, obs=dict(ax_tree_json=dict(nodes=[field]))) == "caution"
    for label in ("Replace", "replaced", "Replacing", "replacement"):
        assert risk_for(SELECT | dict(label=label), field) == "caution"


@pytest.mark.parametrize(
    "step,node",
    [
        (dict(action="click"), dict(role="AXButton", title="Replace")),
        (dict(action="click"), dict(role="AXMenuItem", title="Replace All")),
        (SELECT, None),
        (SELECT, dict(role="AXButton")),
        (SELECT, dict(role="AXTextField", enabled=False)),
        (TYPE, dict(role="AXTextField", editable=False)),
        (TYPE, dict(role="AXTextField", title="Replace with")),
        (TYPE, dict(role="AXTextField", description="Replace")),
        (SELECT, dict(role="AXTextField", identifier="replaceAll")),
    ],
)
def test_no_field_exemption_for_commands_or_ax_words(step, node):
    assert risk_for(step, node) == "destructive"


@pytest.mark.parametrize(
    "step",
    [
        TYPE | dict(text="EMBER\n"),
        TYPE | dict(text="EM\rBER"),
        TYPE | dict(text="EMBER\x03"),
        SELECT | dict(key="return", modifiers=[]),
        SELECT | dict(key="tab", modifiers=[]),
        SELECT | dict(modifiers=["cmd", "shift"]),
        SELECT | dict(label="select all and delete"),
        SELECT | dict(label="Replace and send"),
        TYPE | dict(label="Replace and overwrite"),
        TYPE | dict(label="Replace and remove"),
        TYPE | dict(text="Replace"),
        TYPE | dict(text="delete"),
        TYPE | dict(risk_level="destructive"),
    ],
)
def test_only_label_word_is_exempt(step):
    assert risk_for(step, dict(role="AXTextArea")) == "destructive"


@pytest.mark.parametrize("index", [0, 1])
def test_field_or_spin_box_name_still_counts(index):
    focus = DATA["focus"].copy()
    focus[index] = focus[index] | dict(title="Replace with")
    obs = dict(ax_tree_json=dict(nodes=[*focus, dict(role="AXWindow")]))
    assert risk_for(SELECT, obs=obs) == "destructive"
    assert risk_for(TYPE | dict(label="Enter EMBER"), obs=obs) == "destructive"


@pytest.fixture(scope="module")
def looks():
    # Lossless window crops (164, 564, 612, 748) after steps 1, 2 and 3.
    result = []
    with Image.open(FIXTURES / "weekly-start.webp") as sheet:
        for i in range(3):
            image = Image.new("RGB", (1280, 850))
            image.paste(sheet.crop((0, i * 184, 448, (i + 1) * 184)), (164, 564))
            fields = DATA["fields"][: 4 + i]
            if i == 0:
                fields[2] = fields[2] | dict(value=DATA["prior_duration"])
            result.append(
                capture(image)
                | dict(
                    window_frame=dict(x=0, y=30, w=1024, h=680),
                    ax_tree_json=dict(nodes=[*fields, dict(role="AXWindow")]),
                )
            )
    return result


def test_highlight_inside_origin_is_not_a_gap(looks):
    x, y, tx, ty = DATA["drags"][0]
    drop = measure_landing(looks[0], looks[1], Target(x, y, drop=Target(tx, ty)))
    assert drop.edge[0] == pytest.approx(drop.ruler.origin, abs=1)
    assert "00:00:00.00 at the start of the ruler" in drop.describe()
    assert "Total Duration was 00:00:00.033, now 00:00:08.000" in drop.describe()


def test_stationary_body_despite_tooltip_and_highlight(looks):
    x, y, tx, ty = DATA["drags"][1]
    landing = measure_landing(looks[1], looks[2], Target(x, y, drop=Target(tx, ty)))
    assert "The item did not move" in landing.describe()
    assert "at the start of the ruler" in landing.describe()
    # The clip's tooltip by the pointer is not reported as a changed app value (round 26).
    assert "ember.mp4 · 00:00:08.000" not in landing.describe()
    assert not landing.offers_mark and not landing.needs_correction and not landing.suggested_release
    assert "[-9]" not in landing.describe() and "Hover" not in landing.describe()


def test_gap_next_to_origin_remains_visible():
    grip = Target(-375, 42, drop=Target(-375, 145))
    drop = measure_landing(scene(None, None, guide=20), scene(25, 125, guide=20), grip)
    assert drop.edge[0] == pytest.approx(-375, abs=0.5)
    assert "start of the ruler" not in drop.describe()


def test_no_stationary_body_claim_for_changed_interior_or_edge_grip():
    before = scene(20, 150)
    other = scene(20, 150, color="blue")
    for end, x in ((other, -310), (before, -252)):
        landing = measure_landing(before, end, Target(x, 130, drop=Target(-355, 130)))
        assert not landing or not landing.item
