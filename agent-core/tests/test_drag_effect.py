"""Round 29, G1 (Gemini r28 block 1): what a drag left behind, measured on real Shotcut looks.

Attempt 30's learning look before the second corner drag (views[25], learn s24) holds one clip on
V1, 165.6 to 346.0 window points, and the moved run's s14 heal look holds the same clip in a
window moved to (36, 60), where Qt left the time ruler's label frames at their old place. Edits
are painted on these looks: the clip's band (window rows 492 to 600) cut at one end, shifted
along its track, or moved to another row, over the empty track's own grey.
"""

import gzip
import json
import math
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from test_weekly_11 import encode

from handiwork_core.compiler import skill_executor
from handiwork_core.compiler.skill_executor import SkillExecutor
from handiwork_core.grounding.drag_effect import (
    effect_mismatch,
    effect_reading,
    effect_values,
    effect_verdict,
    item_ends,
    measure_effect,
    measured_point,
)
from handiwork_core.grounding.hybrid_grounder import Target, decode_image, nodes, window

FIXTURES = Path(__file__).parent / "fixtures"
TOTAL = "AXStaticText|Total Duration|QApplication.MainWindow.centralWidget.Player.DockToolBar.QLabel"
EMPTY = (50, 50, 50)
BAND = 492, 600  # the V1 clip's rows, window points
ENDS = 165.6, 346.0


@pytest.fixture(scope="module")
def archive():
    with gzip.open(FIXTURES / "weekly-30.json.gz") as f:
        data = json.load(f)
    for view in data["views"]:
        if isinstance(view["window_b64"], dict):
            view["window_b64"] = data["views"][view["window_b64"]["same_as"]]["window_b64"]
    return data


def point(view, answer):
    frame = window(view)
    return frame["x"] + answer["x"] * frame["w"], frame["y"] + answer["y"] * frame["h"]


@pytest.fixture(scope="module")
def corner(archive):
    """Learn s24 (answer 25): the look before it, the look after it and its grip."""
    before, after = archive["views"][25], archive["views"][26]
    return before, after, point(before, archive["answers"][25])


@pytest.fixture(scope="module")
def moved(archive):
    """The moved run's s14 heal look and the grip of the model's repair there."""
    heal = next(
        h for h in archive["heals"]
        if h["run"].endswith("9d814a15d1") and h["failing_step"]["step_id"] == "s14"
    )
    return heal["view"], point(heal["view"], heal["answer"])


def edited(view, *, cut_left=0, cut_right=0, dx=0, dy=0):
    """The clip's band cut at an end, or moved by (dx, dy) window points."""
    view = deepcopy(view)
    image = decode_image(view["window_b64"]).convert("RGB")
    original = image.copy()
    s = image.width / view["window_frame"]["w"]
    left, right = round((ENDS[0] - 1) * s), round((ENDS[1] + 2) * s)
    top, bottom = round(BAND[0] * s), round(BAND[1] * s)
    band = image.crop((left, top, right, bottom))
    image.paste(Image.new("RGB", band.size, EMPTY), (left, top))
    band = band.crop((round(cut_left * s), 0, band.width - round(cut_right * s), band.height))
    image.paste(band, (left + round((cut_left + dx) * s), top + round(dy * s)))
    # The playhead (at zero, on the clip's left outline) is drawn over every track.
    head = round(164.4 * s), round(168.4 * s)
    image.paste(original.crop((head[0], top, head[1], bottom)), (head[0], top))
    return encode(view, image)


def with_value(view, key, value):
    view = deepcopy(view)
    role, label, identifier = key.split("|")
    for node in nodes(view):
        if node["role"] == role and (node.get("title") or node.get("description") or "") == label and (
            node.get("identifier") or ""
        ) == identifier:
            node["value"] = value
            return view
    raise AssertionError(key)


def learned_at(before, after, grip):
    """What learning keeps for this drag."""
    return measure_effect(before, after, grip)


def test_moved_window_ends_are_reprojected(corner, moved):
    """Block 1.1: on the moved window the stale QML label frames hid the ruler, so the item's
    ends were never measured. With the learned ruler they are, at the same window-relative
    place, and a trim there is a mismatch even though Total Duration did not change."""
    before, after, grip = corner
    learned = learned_at(before, after, grip)
    assert learned["ruler"]["origin"] == pytest.approx(166.4, abs=1)
    look, repair = moved
    assert item_ends(look, repair) is None  # round 28: blind on every moved window
    at = measured_point(look, repair, learned["ruler"])
    assert item_ends(look, repair, learned["ruler"]) is None  # the repair grips the very top outline
    assert item_ends(look, at, learned["ruler"]) == pytest.approx(ENDS, abs=ITEM_PT)
    assert effect_mismatch(learned, look, look, repair) is None
    trimmed = edited(look, cut_right=40)
    found = effect_mismatch(learned, look, trimmed, repair)
    assert found and found["key"] == "item_right" and found["learned"] == "unchanged"


ITEM_PT = 1.5


@pytest.mark.parametrize(
    ("edit", "key"),
    [
        (dict(cut_left=30), "item_left"),  # a left-end trim: the old seed fell in empty track
        (dict(dx=20), "item_left"),  # a move right by more than the 6 pt seed
        (dict(dy=70), "item_left"),  # a move to another row: the item is no longer there
    ],
    ids=["left_trim", "move_right", "other_row"],
)
def test_item_ends_learned_unchanged_must_stay(corner, edit, key):
    """Block 1.2: a left-end trim, a move right past the seed or to another row dropped the item's
    ends silently. Now each is a mismatch of an end learned unchanged."""
    before, after, grip = corner
    learned = learned_at(before, after, grip)
    assert {"item_left", "item_right"} <= set(learned["unchanged"])
    assert effect_mismatch(learned, before, after, grip) is None
    found = effect_mismatch(learned, before, edited(before, **edit), grip)
    assert found and found["key"] == key and found["learned"] == "unchanged"


def test_left_trim_is_measured(corner):
    before, _, grip = corner
    now = measure_effect(before, edited(before, cut_left=30), grip, {})
    assert now["changed"] == {"item_left": 1} and "item_right" in now["unchanged"]
    assert measure_effect(before, edited(before, dy=70), grip, {})["item_lost"]


def test_learned_item_change_must_happen(corner):
    """Block 1.2: a trim learned only from the item's ends (no app value changed with it) that
    did not happen passed. Unless an app value already showed what learning left."""
    before, _, grip = corner
    learned = dict(changed={"item_right": -1}, unchanged=[], after={})
    assert effect_mismatch(learned, before, edited(before, cut_right=40), grip) is None
    found = effect_mismatch(learned, before, before, grip)
    assert found and found["key"] == "item_right"
    total = effect_values(before)[TOTAL]
    reached = dict(changed={TOTAL: -1, "item_right": -1}, unchanged=[], after={TOTAL: total})
    assert effect_mismatch(reached, before, before, grip) is None
    missed = dict(changed={TOTAL: -1, "item_right": -1}, unchanged=[], after={TOTAL: "00:00:05.000"})
    assert effect_mismatch(missed, before, before, grip)["key"] == TOTAL


def test_slider_values_are_read(corner):
    """Block 1.2: an identified slider (Timeline zoom) is an app value, as `setting_values` reads
    it; a drag that moved it while learning left it is a mismatch."""
    before, after, grip = corner
    sliders = [k for k in effect_values(before) if k.startswith("AXSlider|")]
    assert len(sliders) == 1
    learned = learned_at(before, after, grip)
    assert sliders[0] in learned["unchanged"]
    value = effect_values(before)[sliders[0]]
    zoomed = with_value(after, sliders[0], str(float(value) + 1))
    found = effect_mismatch(learned, before, zoomed, grip)
    assert found and found["key"] == sliders[0]


def unnamed_field(view, value, frame):
    view = deepcopy(view)
    node = dict(role="AXTextField", value=value, frame=frame, enabled=True)
    view["ax_tree_json"]["nodes"].insert(1, node)
    return view


def test_unnamed_fields_compared_only_in_place(corner):
    """False stop 1: unnamed fields keyed by order. A search box that appears ahead of the
    Duration field shifts `#1` onto another widget. Compared only when both looks show the same
    unnamed fields where they were."""
    before, after, grip = corner
    learned = learned_at(before, after, grip)
    assert "AXTextField|#1" in learned["unchanged"] and learned["fields"]
    shifted = unnamed_field(after, "search", dict(x=20, y=200, w=120, h=20))
    assert effect_values(shifted)["AXTextField|#1"] == "search"
    assert effect_mismatch(learned, before, shifted, grip) is None
    # In place, a changed Duration field is still a change.
    duration = with_unnamed(after, "00:00:09.000")
    assert effect_mismatch(learned, before, duration, grip)["key"] == "AXTextField|#1"


def with_unnamed(view, value):
    view = deepcopy(view)
    field = next(
        n for n in nodes(view)
        if n["role"] == "AXTextField" and not n.get("title") and not n.get("description")
        and not n.get("identifier")
    )
    field["value"] = value
    return view


def tooltip(view, value):
    view = deepcopy(view)
    frame = dict(x=300, y=520, w=120, h=30)
    view["ax_tree_json"]["nodes"].append(dict(role="AXStaticText", value=value, frame=frame, enabled=True))
    return view


def test_item_duration_only_from_one_clips_tooltip(corner):
    """False stop 2: `item_duration` from a one-line label that contains the separator, or from
    another clip's tooltip, is not compared."""
    before, after, grip = corner
    old = tooltip(before, "ember.mp4\n00:00:06.000")
    assert effect_reading(old).tooltip == "ember.mp4"
    learned = learned_at(old, tooltip(after, "ember.mp4\n00:00:06.000"), grip)
    assert "item_duration" in learned["unchanged"]
    one_line = tooltip(after, "Track 1 · 00:00:05.400")
    assert "item_duration" not in effect_values(one_line)
    assert effect_mismatch(learned, old, one_line, grip) is None
    other = tooltip(after, "other.mp4\n00:00:04.000")
    assert effect_mismatch(learned, old, other, grip) is None
    same = tooltip(after, "ember.mp4\n00:00:04.000")
    assert effect_mismatch(learned, old, same, grip)["key"] == "item_duration"


async def test_dispatch_measures_from_the_press_look(corner, monkeypatch):
    """Block 1.2: the look before dispatch can be a tree-only read (after a dismissal). The
    drag's effect is measured from the capture it was pressed on, which has the image."""
    before, after, grip = corner
    learned = learned_at(before, after, grip)
    tree_only = before | dict(window_b64=None)
    seen = []

    async def refresh(include):
        run.obs = after

    run = SimpleNamespace(obs=tree_only, refresh=refresh, result=dict(run_id="r", steps=[]), press_look=None)
    executor = SkillExecutor(run, dict(steps=[]), dict(drag_effects={"s1": learned}), "weekly")
    step = dict(step_id="s1", action="drag")

    async def send_step(move, source, resolver):
        run.press_look = "s1", before
        run.obs = after

    def mismatch(learned, old, new, point):
        seen.append(old)

    monkeypatch.setattr(executor, "send_step", send_step)
    monkeypatch.setattr(skill_executor, "effect_mismatch", mismatch)
    await executor.dispatch(SimpleNamespace(step=step, target=Target(*grip)), "compiled", "relative_xy")
    assert seen and seen[0]["window_b64"]


def test_real_learning_drags_measure_themselves(corner):
    """The learned pair itself, and the same pair on a moved window, are no mismatch."""
    from test_weekly_26 import moved_view

    before, after, grip = corner
    learned = learned_at(before, after, grip)
    assert effect_mismatch(learned, before, after, grip) is None
    shifted = moved_view(before), moved_view(after)
    frame, old = window(shifted[0]), window(before)
    grip = grip[0] + frame["x"] - old["x"], grip[1] + frame["y"] - old["y"]
    assert effect_mismatch(learned, *shifted, grip) is None
    assert math.isfinite(grip[0])


def attempt_looks(attempt):
    with gzip.open(FIXTURES / f"weekly-{attempt}.json.gz") as f:
        data = json.load(f)
    answers, views = (data[2], data[3]) if isinstance(data, list) else (data["answers"], data["views"])
    for view in views:
        if isinstance(view.get("window_b64"), dict):
            view["window_b64"] = views[view["window_b64"]["same_as"]]["window_b64"]
    return answers, views


def revealed_grip(answers, views, i):
    """Where the drag of answer `i` that names a hover-revealed mark ([-1]) gripped: the mark the
    hover of answer i - 1 revealed, resolved as the learning run resolved it (`hover_reveal` against
    the look before the first of its hovers, `resolve_marks`), or None when no hover precedes it."""
    from handiwork_core.contracts import CoreError
    from handiwork_core.grounding.hover_reveal import hover_reveal, resolve_marks
    from handiwork_core.grounding.hybrid_grounder import model_target

    if i < 1 or answers[i - 1].get("action") != "hover":
        return None
    first = i - 1
    while first > 0 and answers[first - 1].get("action") == "hover":
        first -= 1
    pointer = model_target(answers[i - 1], views[i - 1])
    # The learning run's baseline was its own settled look; the model's looks stand in for it: the
    # one before the first hover, else the one before that (attempt 25's answer 13: the ring of the
    # fade drag just before is still up on the first, so the hover changed nothing there).
    for baseline in (views[first], views[first - 1] if first else None):
        if baseline is None:
            continue
        reveal = hover_reveal(baseline, views[i], pointer, previous=baseline)
        try:
            answer, _ = resolve_marks(answers[i], views[i], reveal)
            target = model_target(answer, views[i])
        except CoreError:
            continue
        return target.x, target.y
    return None


SKIPPED = []  # (attempt, answer, why) of learning drags no test can grip


def learning_pairs(attempt):
    """Every learning drag of an attempt with the looks before and after it and its grip: as the
    answer places it, or for a revealed mark ([-1]) as its hover revealed it (round 30, Gemini r29
    should-fix 3: round 29 skipped every revealed-mark drag, the fade drags among them)."""
    from handiwork_core.contracts import CoreError
    from handiwork_core.grounding.hybrid_grounder import complete_tree, model_target

    answers, views = attempt_looks(attempt)
    for i, answer in enumerate(answers[: len(views) - 1]):
        before, after = views[i], views[i + 1]
        if answer.get("action") != "drag" or not complete_tree(before) or not complete_tree(after):
            continue
        try:
            target = model_target(answer, before)
            grip = target.x, target.y
        except CoreError:
            grip = revealed_grip(answers, views, i)
            if grip is None:
                SKIPPED.append((attempt, i, "a revealed mark with no hover just before it"))
                continue
        yield i, before, after, grip


@pytest.mark.parametrize("attempt", [21, 22, 23, 25, 26, 28, 29, 30, 31])
def test_learning_drags_raise_no_false_stop(attempt):
    """G1: each real learning drag of attempts 21 to 31, judged against its own learned effect on
    its own looks and on the same looks in a moved window, is no EFFECT_CHANGED. Round 30: the
    revealed-mark drags too, gripped where their hover revealed the mark (11 fade drags; 1 skipped,
    attempt 30's answer 13, whose hover was answer 11, a Filters click between them)."""
    from test_weekly_26 import moved_view

    pairs = list(learning_pairs(attempt))
    assert pairs
    for i, before, after, grip in pairs:
        learned = learned_at(before, after, grip)
        assert effect_mismatch(learned, before, after, grip) is None, (attempt, i)
        shifted = moved_view(before), moved_view(after)
        frame, old = window(shifted[0]), window(before)
        moved = grip[0] + frame["x"] - old["x"], grip[1] + frame["y"] - old["y"]
        assert effect_mismatch(learned, *shifted, moved) is None, (attempt, i, "moved")


def test_revealed_drags_are_judged():
    """Round 30: how many revealed-mark drags the sweep above grips, and which it skips (why)."""
    del SKIPPED[:]
    gripped = sum(
        1 for attempt in (21, 22, 23, 25, 26, 28, 29, 30, 31) for i, *_ in learning_pairs(attempt)
        if (attempt_looks(attempt)[0][i].get("ax_id") or 0) < 0
    )
    assert gripped == 11
    assert SKIPPED == [(30, 13, "a revealed mark with no hover just before it")]


# Round 30, H1 (Gemini r29 block 1): fade drags, whose grip sits at the item's top-right corner
# under the pointer's tooltip, measure their item's ends and raise no false item_lost.

FADE_LEARNED = {"25/11": (25, 11), "30/25": (30, 25)}
FADE_JUDGED = {"31/s11": (31, 13), "25/13": (25, 13), "25/15": (25, 15), "22/15": (22, 15)}


def fade_drag(attempt, i):
    """(before, after, grip) of attempt `attempt`'s learning drag at answer `i`."""
    from handiwork_core.contracts import CoreError
    from handiwork_core.grounding.hybrid_grounder import model_target

    answers, views = attempt_looks(attempt)
    try:
        target = model_target(answers[i], views[i])
        grip = target.x, target.y
    except CoreError:
        grip = revealed_grip(answers, views, i)
    return views[i], views[i + 1], grip


def test_weekly_31_s11_measures_its_item_ends():
    """Round 29 measured the clip on s11's look before (165.6 to 345.2) but not after it: the
    tooltip over the corner hid the outline at the grip's height, and `measure_effect` called the
    clip lost. The lower strip measures it there too."""
    before, after, grip = fade_drag(31, 13)
    now = measure_effect(before, after, grip)
    assert {"item_left", "item_right"} <= set(now["unchanged"]) and not now.get("item_lost")
    assert now["changed"] == {}
    assert item_ends(after, grip) == pytest.approx((165.6, 346.0), abs=ITEM_PT)


@pytest.mark.parametrize("learned_at_", sorted(FADE_LEARNED))
@pytest.mark.parametrize("judged", sorted(FADE_JUDGED))
def test_fade_drags_cross_attempt_raise_no_false_stop(learned_at_, judged):
    """A fade drag learned in attempt 25 (answer 11) or 30 (answer 25), whose learned effect keeps
    the clip's ends unchanged, judged on the fade drags of attempts 31 (s11), 25 (answers 13 and
    15) and 22 (answer 15): round 29 stopped each with EFFECT_CHANGED on item_left."""
    learned = learned_at(*fade_drag(*FADE_LEARNED[learned_at_]))
    assert {"item_left", "item_right"} <= set(learned["unchanged"])
    before, after, grip = fade_drag(*FADE_JUDGED[judged])
    assert effect_mismatch(learned, before, after, grip) is None


def without_ruler_labels(view):
    """`view` with its time ruler's labels gone from the tree (a tooltip over the ruler)."""
    from handiwork_core.grounding.ruler import parse_label

    view = deepcopy(view)
    tree = view["ax_tree_json"]
    tree["nodes"] = [
        n for n in tree["nodes"]
        if not (
            n["role"] == "AXStaticText" and abs(n["frame"]["y"] - 508) <= 4
            and (label := parse_label(str(n.get("value") or ""))) and label.unit == "time"
        )
    ]
    return view


def test_occluded_ruler_is_not_measured_never_lost(corner):
    """Gemini r29 block 1.2: with the ruler's labels hidden on the look after, the clip cannot be
    measured; round 29 called it lost and stopped an untouched clip."""
    before, after, grip = corner
    learned = learned_at(before, after, grip)
    assert {"item_left", "item_right"} <= set(learned["unchanged"])
    for look in (without_ruler_labels(before), without_ruler_labels(after)):
        assert item_ends(look, grip) is None
        now = measure_effect(before, look, grip, learned)
        assert not now.get("item_lost")
        assert effect_mismatch(learned, before, look, grip) is None


def test_missing_end_cannot_confirm_a_learned_trim(corner):
    before, _, grip = corner
    learned = learned_at(before, edited(before, cut_right=40), grip)
    mismatch, reading = effect_verdict(learned, before, without_ruler_labels(before), grip)
    assert reading is None and mismatch["key"] == "item_right"
    assert mismatch["after"] == "unmeasured"


def test_only_legacy_trim_can_use_exact_duration_as_settled_evidence(corner):
    before, _, grip = corner
    expected = "00:00:05.000"
    hidden = without_ruler_labels(before)
    learned = dict(changed={TOTAL: -1, "item_right": -1}, unchanged=[], after={TOTAL: expected})
    confirmed = with_value(hidden, TOTAL, expected)
    assert effect_verdict(learned, before, confirmed, grip) == (None, None)
    wrong = with_value(hidden, TOTAL, "00:00:05.500")
    for variant, after in (
        (learned, wrong), (learned, hidden),
        (learned, confirmed | dict(ax_tree_json=confirmed["ax_tree_json"] | dict(truncated=True))),
        (learned, confirmed | dict(window_frame=confirmed["window_frame"] | dict(x=100))),
        (learned | dict(changed={TOTAL: -1, "item_right": 1}), confirmed),
        (learned | dict(ruler=measure_effect(before, before, grip)["ruler"]), confirmed),
        (learned | dict(changed={**learned["changed"], "item_left": -1}), confirmed),
    ):
        assert effect_mismatch(variant, before, after, grip) is not None


async def test_truncated_correction_landing_needs_a_new_check(corner):
    from handiwork_core.contracts import CoreError

    before, after, grip = corner
    partial = after | dict(ax_tree_json=after["ax_tree_json"] | dict(truncated=True))
    learned = learned_at(before, after, grip)
    run = SimpleNamespace(obs=partial, result=dict(run_id="r", steps=[dict(step_id="s1")]))

    async def effect_look(judge):
        run.obs = edited(before, cut_right=40)
        return judge(run.obs)[0], 1, True

    run.effect_look = effect_look
    executor = SkillExecutor(run, dict(steps=[]), dict(drag_effects={"s1": learned}), "weekly")
    executor.measured_landing = "s1", partial, None
    with pytest.raises(CoreError):
        await executor.check_effect(dict(step_id="s1"), before, Target(*grip))
    assert run.result["steps"][0]["error_code"] == "EFFECT_CHANGED"


def test_a_removed_item_still_stops(corner):
    """The clip deleted (its band painted with the empty track) is lost; so is one moved to
    another row (`test_item_ends_learned_unchanged_must_stay`). A tooltip over part of its old
    place leaves the rest to prove it."""
    before, after, grip = corner
    learned = learned_at(before, after, grip)
    gone = edited(before, dy=200)  # off the window's bottom: only the empty track remains
    assert measure_effect(before, gone, grip, learned).get("item_lost")
    found = effect_mismatch(learned, before, gone, grip)
    assert found and found["key"] == "item_left" and found["learned"] == "unchanged"
    covered = tooltip(gone, "ember.mp4\n00:00:06.000")  # over x 300 to 420, the clip's right end
    assert measure_effect(before, covered, grip, learned).get("item_lost")


def test_a_lost_item_whose_move_was_learned_stops(corner):
    """A learned change of the item's ends (a move along its row) with the item gone from its row is
    a mismatch (Gemini r29: such a drag passed whenever both ends went unmeasured)."""
    before, _, grip = corner
    learned = dict(changed={"item_left": 1, "item_right": 1}, unchanged=[], after={})
    assert effect_mismatch(learned, before, edited(before, dx=20), grip) is None
    found = effect_mismatch(learned, before, edited(before, dy=70), grip)
    assert found and found["key"] == "item_left"


def test_named_fields_starting_with_hash(corner):
    """Gemini r29 should-fix 1: a named text field titled "#channel" crashed `comparable` with
    int("channel|"); one titled "#1" was read as the first unnamed field."""
    before, after, grip = corner

    def titled(view, title, value):
        view = deepcopy(view)
        node = dict(role="AXTextField", title=title, value=value, frame=dict(x=20, y=200, w=120, h=20))
        view["ax_tree_json"]["nodes"].insert(1, node)
        return view

    for title in ("#channel", "#1", "#timecode#"):
        old, new = titled(before, title, "a"), titled(after, title, "a")
        learned = measure_effect(old, new, grip)
        key = f"AXTextField|{title}|"
        assert key in learned["unchanged"] and "AXTextField|#1" in learned["unchanged"]
        assert effect_mismatch(learned, old, new, grip) is None
        assert effect_mismatch(learned, old, titled(after, title, "b"), grip)["key"] == key


def test_another_tracks_item_under_the_grip_is_measured(corner):
    """Gemini r29 nit 3: `measured_point` measures the learned row (V1). A repair gripping the same
    x on another track (a copy of the clip 70 pt lower) and trimming that item passed, V1 and Total
    Duration being unchanged. Now the item under the grip is measured too."""
    before, after, grip = corner
    learned = learned_at(before, after, grip)
    lower = copy_below(before, 70)
    trimmed = copy_below(before, 70, cut_right=40)
    repair = grip[0], grip[1] + 70
    assert item_ends(lower, repair) == pytest.approx(ENDS, abs=ITEM_PT)
    assert effect_mismatch(learned, lower, lower, repair) is None
    found = effect_mismatch(learned, lower, trimmed, repair)
    assert found and found["key"] in {"item_left", "item_right"}
    # The learned row itself is still what is measured for a grip on it.
    assert measure_effect(lower, trimmed, grip, learned).get("grip_item_changed") is None


def copy_below(view, dy, *, cut_right=0):
    """`view` with a copy of the V1 clip `dy` points lower, on another track, its right end cut."""
    view = deepcopy(view)
    image = decode_image(view["window_b64"]).convert("RGB")
    s = image.width / view["window_frame"]["w"]
    left, right = round((ENDS[0] - 1) * s), round((ENDS[1] + 2) * s)
    top, bottom = round(BAND[0] * s), round(BAND[1] * s)
    band = image.crop((left, top, right, bottom))
    image.paste(Image.new("RGB", band.size, EMPTY), (left, top + round(dy * s)))
    band = band.crop((0, 0, band.width - round(cut_right * s), band.height))
    image.paste(band, (left, top + round(dy * s)))
    return encode(view, image)
