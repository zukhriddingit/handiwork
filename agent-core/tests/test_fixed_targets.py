import pytest

from handiwork_core.compiler.skill_compiler import compile_recording, replay_bindings
from handiwork_core.memory.episodic_store import Store


@pytest.mark.parametrize(
    ("old", "new"),
    [("7", "8"), ("+", "-"), ("Save", "Send"), ("Left", "Right"), ("1.3", "13"), (".", ",")],
)
def test_similar_request_cannot_replay_a_different_fixed_button(tmp_path, old, new):
    store = Store(tmp_path / "tests.db")
    name = f"Click the {old} button once"
    bundle = "test.app"
    record = dict(
        action_type="click",
        seq=0,
        bundle_id=bundle,
        x=10,
        y=10,
        ax_selector={"role": "AXButton", "title": old},
        ax_node={"role": "AXButton", "title": old},
    )
    skill, defaults = compile_recording(name, [record])
    store.save(skill, name, {"defaults": defaults})
    try:
        assert store.match(bundle, f"Click the {new} button once") is None
        assert store.match(bundle, f"Click the {old} button twice") is None
        assert store.match(bundle, f"Please click the {old} button once.")
        assert store.lookup(bundle, name)
        assert store.lookup(bundle, skill["skill_id"], explicit=True)
    finally:
        store.db.close()


def test_substitution_must_account_for_entire_change():
    trigger = "On track 1 set the name to Report"
    defaults = {"name": "Report"}
    assert replay_bindings(trigger, defaults, "On track 2 set the name to Report") is None
    assert replay_bindings(trigger, defaults, "On track 2 set the name to Budget") is None
    assert replay_bindings(trigger, defaults, "On track 1 set the name to Budget") == {"name": "Budget"}
    assert replay_bindings("Copy A to B", {}, "Copy B to A") is None
    assert replay_bindings("Click on the + button", {}, "Click on the - button") is None
    assert replay_bindings("Move 5 by 5", {"n": "5"}, "Move 9 by 5") is None
    assert replay_bindings(
        "Trim clip to 00:00:04.000", {"position": "00:00:04.000"}, "Trim clip to 00:00:07.000"
    ) == {"position": "00:00:07.000"}
