"""Round 29, G2 (Gemini r28 block 2): a replay label names this run's values and never
misdescribes what the step does."""

from types import SimpleNamespace

import pytest
from test_drag_effect import archive, corner  # noqa: F401

from handiwork_core.compiler import skill_executor
from handiwork_core.compiler.skill_compiler import bind_label, label_bindings
from handiwork_core.compiler.skill_executor import SkillExecutor
from handiwork_core.grounding.hybrid_grounder import Target

WEEKLY = dict(
    defaults=dict(episode="EMBER", output_name="weekly-ember"),
    learned_parameters=dict(clip_path="tmp/weekly/ember.mp4"),
)


def label(text, ctx, values, **step):
    return bind_label(dict(label=text, **step), label_bindings(ctx, values))["label"]


def test_unchanged_hyphenated_parameter_is_kept():
    """Scenario 1: the episode changes, the output name is kept. Round 28 previewed "Type
    weekly-iris" while the step typed weekly-ember."""
    values = dict(episode="IRIS", output_name="weekly-ember")
    assert label("Type weekly-ember in export box", WEEKLY, values) == "Type weekly-ember in export box"
    assert label("Type EMBER, then save weekly-ember.mp4", WEEKLY, values) == (
        "Type IRIS, then save weekly-ember.mp4"
    )


def test_unchanged_parameter_is_an_identity_pair():
    """A shorter rebound value never rewrites inside a longer unchanged one, hyphen or not."""
    ctx = dict(defaults=dict(episode="EMBER", folder="ember mix"))
    values = dict(episode="IRIS", folder="ember mix")
    assert label("Open ember mix and title it EMBER", ctx, values) == "Open ember mix and title it IRIS"


def test_ax_target_name_is_never_rewritten():
    """Scenario 2: a parameter learned as a common word. The step still clicks Save."""
    ctx = dict(defaults=dict(title="Save"))
    step = dict(ax_selector=dict(role="AXButton", title="Save"))
    assert label("Click Save button", ctx, dict(title="Notes"), **step) == "Click Save button"
    assert label("Type Save", ctx, dict(title="Notes")) == "Type Notes"


def test_mixed_case_bound_value_is_verbatim():
    """Scenario 3: round 28 lower-cased "MyClip.mp4" because the learned text was lower case."""
    values = dict(clip_path="tmp/weekly/MyClip.mp4")
    assert label("Drag ember.mp4 clip", WEEKLY, values) == "Drag MyClip.mp4 clip"
    assert label("Title EMBER", WEEKLY, dict(episode="Iris")) == "Title Iris"
    # Case adapts only where the label differs from the learned text and the value has one case.
    # Round 30: the clip is bound too; omitted, it is kept, and its stem "ember" with it.
    iris = dict(episode="IRIS", clip_path="tmp/weekly/iris.mp4")
    assert label("ember and Ember", WEEKLY, iris) == "iris and Iris"
    mckay = dict(episode="McKay", clip_path="tmp/weekly/McKay.mp4")
    assert label("ember and Ember", WEEKLY, mckay) == "McKay and McKay"


@pytest.mark.parametrize("bound", ["", "   ", "\n"])
def test_empty_bound_value_rewrites_nothing(bound):
    """Scenario 4: round 28 previewed "Type  title"."""
    assert label("Type EMBER title", WEEKLY, dict(episode=bound)) == "Type EMBER title"


def test_path_file_name_without_a_slash():
    """Scenario 4: a learned path rebound to a bare file name still renames the file and stem;
    a trailing slash has no file name and renames neither."""
    assert label("Drag ember.mp4 (ember)", WEEKLY, dict(clip_path="iris.mp4")) == "Drag iris.mp4 (iris)"
    assert label("Drag ember.mp4", WEEKLY, dict(clip_path="tmp/weekly/iris/")) == "Drag ember.mp4"


def test_two_bindings_of_one_word_keep_it():
    """Rewritten two ways (the episode changes, the clip passed unchanged), the word stays."""
    values = dict(episode="IRIS", clip_path="tmp/weekly/ember.mp4")
    assert label("Drag ember.mp4 to V1", WEEKLY, values) == "Drag ember.mp4 to V1"
    assert label_bindings(WEEKLY, dict(episode="EMBER")) == []


def test_grounding_reads_the_learned_label(corner, monkeypatch):  # noqa: F811
    """Scenario 2: the displayed label is for the user; a step held to the label at its point
    reads the learned one (round 28 read "Click Notes" where Save is)."""
    before, _, _ = corner
    stored = dict(
        step_id="s1", action="click", label="Click Save", relative_window_xy=[0.5, 0.5],
        visual_anchor_phash="0" * 16,
    )
    run = SimpleNamespace(
        obs=before, options=dict(allow_heal=True),
        session=SimpleNamespace(hello=dict(screens=[dict(frame=dict(x=0, y=0, w=1400, h=900))])),
    )
    executor = SkillExecutor(run, dict(steps=[stored]), dict(read_labels={"s1": True}), "weekly")
    shown = bind_label(stored, [("Save", "Notes")])
    assert shown["label"] == "Click Notes" and executor.learned_label(shown) == "Click Save"
    read = []
    point = Target(500, 400, signal="phash")
    monkeypatch.setattr(skill_executor, "resolve", lambda step, obs, allowed: point)
    monkeypatch.setattr(skill_executor, "reads_label", lambda obs, x, y, text: read.append(text) or True)
    executor.target(shown, ["ax", "phash"])
    assert read == ["Click Save"]


# Round 30, H4 (Gemini r29 should-fix 2).


def test_omitted_learned_parameter_is_kept():
    """Scenario 1: the clip path is a learned parameter (never typed, so no default) and this run
    passes only the episode. Round 29 previewed "Drag iris.mp4 to V1" though the clip was not
    rebound; the omitted path is an identity pair now, its file name with it."""
    assert label("Drag ember.mp4 to V1", WEEKLY, dict(episode="IRIS")) == "Drag ember.mp4 to V1"
    # The episode's own spelling still names this run's episode.
    assert label("Type EMBER title", WEEKLY, dict(episode="IRIS")) == "Type IRIS title"


def test_blank_bound_parameter_is_kept():
    """Scenario 1: a parameter bound to blank leaves its learned text, so a shorter rebound value
    never rewrites inside it (round 29: "Open ember mix" became "Open iris mix")."""
    ctx = dict(defaults=dict(episode="EMBER", folder="ember mix"))
    for blank in ("", "  "):
        values = dict(episode="IRIS", folder=blank)
        assert label("Open ember mix and title it EMBER", ctx, values) == "Open ember mix and title it IRIS"


@pytest.mark.parametrize("order", ["clip_first", "episode_first"])
def test_a_parameters_own_spelling_wins_over_a_path_stem(order):
    """Scenario 2: dict order decided the case. With the clip path first, the stem pair ("ember",
    "iris") hid the episode's ("EMBER", "Iris"), and "Type EMBER title" previewed "Type IRIS title"
    while `bind_text` typed "Iris"."""
    clip, episode = ("clip_path", "tmp/weekly/iris.mp4"), ("episode", "Iris")
    values = dict([clip, episode] if order == "clip_first" else [episode, clip])
    assert label("Type EMBER title", WEEKLY, values) == "Type Iris title"
    assert label("Drag ember.mp4 (ember)", WEEKLY, values) == "Drag iris.mp4 (iris)"


def test_a_binding_never_takes_a_safety_word_away():
    """`risk_for` reads the displayed label: a parameter learned as "Remove" and bound to "Keep"
    would turn a destructive label into a caution one. Such a label keeps what was learned."""
    ctx = dict(defaults=dict(word="Remove"))
    assert label("Type Remove", ctx, dict(word="Keep")) == "Type Remove"
    # A binding that keeps or adds such words is shown as bound.
    drafted = dict(defaults=dict(word="draft"))
    assert label("Type Remove draft", drafted, dict(word="notes")) == "Type Remove notes"


async def test_consent_guard_reads_the_learned_label(monkeypatch):
    """Scenario 3: the consent guard read the displayed label. A parameter learned as "Draft" and
    bound to "Accept" shows "Accept all invites", which reads as consent, so a repair onto an
    "Accept invitation" control passed. The learned label "Draft all invites" does not: refused."""
    from unittest.mock import AsyncMock

    from test_full21_replay import content_executor, heal_answer
    from test_full43_fixes import node, shop

    from handiwork_core.contracts import CoreError
    from handiwork_core.grounding.hybrid_grounder import table

    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    obs = shop()
    tree = obs["ax_tree_json"]["nodes"]
    del tree[3:]
    tree.append(node(7, "AXButton", (600, 650, 150, 30), 1, title="Accept invitation"))
    number = next(i for i, n in table(obs).items() if n.get("title") == "Accept invitation")
    stored = "Draft all invites"
    pairs = label_bindings(dict(defaults=dict(word="Draft")), dict(word="Accept"))
    shown = bind_label(dict(label=stored), pairs)
    assert shown["label"] == "Accept all invites"
    replay, step = content_executor(obs, shown["label"], "click", heal_answer(
        action="click", label="Accept invitation", ax_id=number))
    step["ax_selector"] = {
        "role": "AXButton", "title": "Draft invite", "ancestor_roles": ["AXWebArea", "AXWindow"]
    }
    replay.learned_labels = {"s1": stored}
    with pytest.raises(CoreError, match="HEAL_ACTION_CHANGED"):
        await replay.model_repair(step, 1, may_dismiss=False)
    replay.execute_move.assert_not_awaited()


def test_sized_means_a_change_of_length():
    """Gemini r29 nit 1: a learned move (both ends one way) is no resize."""
    from handiwork_core.compiler.skill_compiler import resized

    assert resized({"item_right": -1}) and resized({"item_left": 1})
    assert resized({"item_left": 1, "item_right": -1})
    assert not resized({"item_left": 1, "item_right": 1}) and not resized({"item_left": -1, "item_right": -1})
    assert not resized({}) and not resized({"AXStaticText|Total Duration|x": -1})
