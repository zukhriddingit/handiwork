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
    item_measure,
    measure_effect,
    measured_point,
    one_clip,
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


# v0.1.7: a playhead line under the item's old place, and a measured edit on another track that
# learning had no item ends for.

HEAD_3S = 256.6  # window x of 3 s on this ruler (the 6 s clip spans 165.6 to 346.0)


def at_playhead(view, x=HEAD_3S, value="00:00:03.000"):
    """`view` with the time position at 3 s: the position field reads it and the playhead's line
    (1.6 pt, light) runs from the ruler down across every track, over the middle of the clip's old
    place, where `item_absent` samples it."""
    view = deepcopy(view)
    field = next(
        n for n in nodes(view) if n["role"] == "AXTextField" and "TimeSpinBox" in (n.get("identifier") or "")
    )
    field["value"] = value
    image = decode_image(view["window_b64"]).convert("RGB")
    s = image.width / view["window_frame"]["w"]
    line = Image.new("RGB", (round(1.6 * s), image.height - round(478 * s)), (225, 225, 225))
    image.paste(line, (round((x - 0.8) * s), round(478 * s)))
    return encode(view, image)


def test_playhead_fixture_is_measured(corner):
    """The fixture's ruler finds the playhead at 3 s over the clip's middle sample, and the clip is
    still measured whole there (the playhead's line inside one clip is no cut)."""
    from handiwork_core.grounding.gesture_structure import item_rulers

    before, _, grip = corner
    look = at_playhead(before)
    (ruler,) = list(item_rulers(look, decode_image(look["window_b64"])))
    assert ruler.playhead.seconds == 3.0
    # The playhead's x is global, ENDS window points: inside the midpoint sample's box.
    assert abs(ruler.playhead.x - window(look)["x"] - (ENDS[0] + ENDS[1]) / 2) <= 3
    assert item_ends(look, grip) == pytest.approx(ENDS, abs=ITEM_PT)


def test_a_deletion_under_the_playhead_stops(corner):
    """The clip deleted with the playhead at 3 s: its line crosses the midpoint sample of the clip's
    old place. v0.1.6 read that line as an item and called the place not empty, so the item was
    neither found nor lost and the drag passed silently. The two other samples prove it gone."""
    before, after, grip = corner
    learned = learned_at(before, after, grip)
    old = at_playhead(before)
    gone = at_playhead(edited(before, dy=200))
    assert measure_effect(old, gone, grip, learned).get("item_lost")
    found = effect_mismatch(learned, old, gone, grip)
    assert found and found["key"] == "item_left" and found["learned"] == "unchanged"


def test_a_deletion_under_the_playhead_stops_on_a_moved_window(corner):
    """The same deletion with the window moved (x 36, y 60): the playhead's global x is taken into
    the window's points before the samples are excused, so the line still excuses the midpoint."""
    from test_weekly_26 import moved_view

    from handiwork_core.grounding.drag_effect import timeline_rulers

    before, after, grip = corner
    learned = learned_at(before, after, grip)
    old, gone = moved_view(at_playhead(before)), moved_view(at_playhead(edited(before, dy=200)))
    frame, first = window(old), window(before)
    assert frame["x"] != first["x"]
    grip = grip[0] + frame["x"] - first["x"], grip[1] + frame["y"] - first["y"]
    (ruler,) = list(timeline_rulers(old, decode_image(old["window_b64"]), learned["ruler"]))
    assert abs(ruler.playhead.x - frame["x"] - HEAD_3S) <= 1.5  # global x, 36 pt right of the window's
    assert measure_effect(old, gone, grip, learned).get("item_lost")
    found = effect_mismatch(learned, old, gone, grip)
    assert found and found["key"] == "item_left" and found["learned"] == "unchanged"


def test_an_intact_clip_under_the_playhead_does_not_stop(corner):
    before, after, grip = corner
    learned = learned_at(before, after, grip)
    old, new = at_playhead(before), at_playhead(after)
    now = measure_effect(old, new, grip, learned)
    assert not now.get("item_lost") and {"item_left", "item_right"} <= set(now["unchanged"])
    assert effect_mismatch(learned, old, new, grip) is None


def test_one_clean_sample_is_not_measured_never_lost(corner):
    """The playhead covers the midpoint sample and a tooltip the left one: one clean sample is not
    enough (LOST_SAMPLES). The item is not measured, never lost, and the reading cannot settle a pass
    early (`effect_look` decides on the settled look)."""
    before, after, grip = corner
    learned = learned_at(before, after, grip)
    old = at_playhead(before)
    gone = at_playhead(edited(before, dy=200))
    tip = dict(x=140, y=550, w=60, h=30)  # over the left sample, x 171.6 (window points)
    gone["ax_tree_json"]["nodes"].append(
        dict(role="AXStaticText", value="ember.mp4\n00:00:06.000", frame=tip, enabled=True)
    )
    assert not measure_effect(old, gone, grip, learned).get("item_lost")
    assert effect_verdict(learned, old, gone, grip) == (None, None)


def stopping_executor(learned, before, after):
    """A `SkillExecutor` whose drag s1 was pressed on `before` and left `after` (as in
    `test_dispatch_measures_from_the_press_look`, with the real effect check)."""
    run = SimpleNamespace(obs=before, result=dict(run_id="r", steps=[dict(step_id="s1")]), press_look=None)

    async def refresh(include):
        run.obs = after

    run.refresh = refresh
    executor = SkillExecutor(run, dict(steps=[]), dict(drag_effects={"s1": learned}), "weekly")

    async def send_step(move, source, resolver):
        run.press_look = "s1", before
        run.obs = after

    executor.send_step = send_step
    return executor, run


async def dispatch_drag(executor, grip):
    step = dict(step_id="s1", action="drag")
    move = SimpleNamespace(step=step, target=Target(*grip))
    return await executor.dispatch(move, "compiled", "relative_xy")


async def test_dispatch_stops_on_a_deletion_under_the_playhead(corner):
    from handiwork_core.contracts import CoreError

    before, after, grip = corner
    learned = learned_at(before, after, grip)
    executor, run = stopping_executor(learned, at_playhead(before), at_playhead(edited(before, dy=200)))
    with pytest.raises(CoreError, match="EFFECT_CHANGED"):
        await dispatch_drag(executor, grip)
    assert run.result["steps"][0]["error_code"] == "EFFECT_CHANGED"


@pytest.mark.parametrize("with_ruler", [True, False])
async def test_unexpected_loss_without_learned_ends_stops(corner, with_ruler):
    """An unreadable result at teaching time is no evidence the clip should leave its row."""
    from handiwork_core.contracts import CoreError

    before, after, grip = corner
    learned = learned_at(before, without_ruler_labels(after), grip)
    if not with_ruler:
        learned.pop("ruler")  # older skills have no row reference
    assert not learned.get("item_lost") and not learned["changed"]
    assert not {"item_left", "item_right"}.intersection(learned["unchanged"])
    gone = edited(before, dy=200)
    assert measure_effect(before, gone, grip, learned).get("item_lost")
    executor, run = stopping_executor(learned, before, gone)
    with pytest.raises(CoreError, match="EFFECT_CHANGED"):
        await dispatch_drag(executor, grip)
    assert run.result["steps"][0]["error_code"] == "EFFECT_CHANGED"


async def test_demonstrated_departure_from_row_is_allowed(corner):
    before, _, grip = corner
    moved = edited(before, dy=70)
    learned = learned_at(before, moved, grip)
    assert learned.get("item_lost") is True
    executor, _ = stopping_executor(learned, before, moved)
    await dispatch_drag(executor, grip)


async def test_missing_ends_do_not_turn_occlusion_or_trim_into_loss(corner):
    before, after, grip = corner
    learned = learned_at(before, without_ruler_labels(after), grip)
    for look in (before, without_ruler_labels(before), edited(before, cut_right=40)):
        assert not measure_effect(before, look, grip, learned).get("item_lost")
        executor, _ = stopping_executor(learned, before, look)
        await dispatch_drag(executor, grip)


def test_another_tracks_edit_stops_without_learned_item_ends(corner):
    """Learning kept the ruler but measured no item ends (the ruler's labels hidden on its look
    after). A repair gripping a copy of the clip 70 pt lower, on another track, trimmed that item:
    `measure_effect` saw it (`grip_item_changed`), but v0.1.6 read it only beside learned item ends."""
    before, after, grip = corner
    learned = learned_at(before, without_ruler_labels(after), grip)
    assert "ruler" in learned
    assert not {"item_left", "item_right"} & (set(learned["changed"]) | set(learned["unchanged"]))
    lower, trimmed = copy_below(before, 70), copy_below(before, 70, cut_right=40)
    repair = grip[0], grip[1] + 70
    assert measure_effect(lower, trimmed, repair, learned).get("grip_item_changed")
    found = effect_mismatch(learned, lower, trimmed, repair)
    assert found and found["key"] == "grip_item"
    # An untouched item under that grip, and any grip on the learned row, raise no stop.
    assert effect_mismatch(learned, lower, lower, repair) is None
    assert measure_effect(lower, trimmed, grip, learned).get("grip_item_changed") is None
    assert effect_mismatch(learned, lower, trimmed, grip) is None


async def test_dispatch_stops_on_another_tracks_edit(corner):
    from handiwork_core.contracts import CoreError

    before, after, grip = corner
    learned = learned_at(before, without_ruler_labels(after), grip)
    executor, run = stopping_executor(learned, copy_below(before, 70), copy_below(before, 70, cut_right=40))
    with pytest.raises(CoreError, match="EFFECT_CHANGED"):
        await dispatch_drag(executor, (grip[0], grip[1] + 70))
    assert run.result["steps"][0]["error_code"] == "EFFECT_CHANGED"


@pytest.mark.parametrize("dy", [10, 30, 45])
def test_a_grip_off_the_row_on_the_same_item_is_not_another_track(corner, dy):
    """A grip more than ITEM_ROW_PT below the learned row but still on the same clip measures the
    same item the learned row does: its trim is the learned row's own `item_right` change, never
    `grip_item_changed` (that would stop a learned trim whose learning measured no ends)."""
    before, after, grip = corner
    learned = learned_at(before, after, grip)
    off = grip[0] - 60, grip[1] + dy
    now = measure_effect(before, edited(before, cut_right=40), off, learned)
    assert now["changed"].get("item_right") == -1 and now.get("grip_item_changed") is None
    found = effect_mismatch(learned, before, edited(before, cut_right=40), off)
    assert found and found["key"] == "item_right"
    # The learned trim without ends (learning's look after hid them), gripped there: it passes.
    hidden = learned_at(before, without_ruler_labels(after), grip)
    assert not {"item_left", "item_right"} & set(hidden["unchanged"])
    trimmed = edited(before, cut_right=40)
    assert measure_effect(before, trimmed, off, hidden).get("grip_item_changed") is None
    assert effect_mismatch(hidden, before, trimmed, off) is None


# v0.1.7, second pass (review: aligned tracks). Two clips with the same ends on two tracks, edited
# alike, read as one tall clip and passed. Only a look showing one continuous clip between the learned
# row and the grip may treat an off-row grip as the learned row's own item.


def tracks(view, clips):
    """`view` with the V1 clip's band replaced by `clips`, painted top to bottom over the empty
    track: each (dy, height, cut_right) a copy of the band `dy` points lower, `height` points tall
    (108 as captured; the band scaled to it), its right end cut."""
    view = deepcopy(view)
    image = decode_image(view["window_b64"]).convert("RGB")
    s = image.width / view["window_frame"]["w"]
    left, right = round((ENDS[0] - 1) * s), round((ENDS[1] + 2) * s)
    top, bottom = round(BAND[0] * s), round(BAND[1] * s)
    band = image.crop((left, top, right, bottom))
    # The playhead at zero runs down every track and every gap between them (as `edited` keeps it).
    original = image.copy()
    image.paste(Image.new("RGB", band.size, EMPTY), (left, top))
    painted = []
    for dy, height, cut_right in clips:
        copy = band.resize((band.width, round(height * s)), Image.Resampling.BILINEAR)
        image.paste(Image.new("RGB", copy.size, EMPTY), (left, top + round(dy * s)))
        copy = copy.crop((0, 0, copy.width - round(cut_right * s), copy.height))
        image.paste(copy, (left, top + round(dy * s)))
        painted.append((top + round(dy * s), top + round(dy * s) + copy.height))
    for row in range(top, min(image.height, max([bottom, *(end for _, end in painted)]))):
        if not any(start <= row < end for start, end in painted):
            line = (round(164.4 * s), row, round(168.4 * s), row + 1)
            image.paste(original.crop(line), line[:2])
    return encode(view, image)


@pytest.fixture(scope="module")
def learned_effects(corner):
    """The two learned effects of a right-end trim at the corner grip: with the item's ends measured
    ("known") and with the ruler only, the ends hidden on learning's look after ("hidden")."""
    before, after, grip = corner
    known = learned_at(before, edited(before, cut_right=40), grip)
    hidden = learned_at(before, without_ruler_labels(after), grip)
    assert known["changed"].get("item_right") == -1
    assert "ruler" in hidden and not {"item_left", "item_right"} & set(hidden["unchanged"])
    return dict(known=known, hidden=hidden)


# (copy offset dy, clip height): the captured 108 pt clip copied 60, 70 or 85 pt lower (overlapping
# the upper clip's waveform, as the review's probe does), and shorter clips on tracks that do not
# overlap: 64 pt copied 68 or 76 pt lower (gaps of 4 and 12 pt), 80 pt copied 84 pt lower. The learned
# row's strip must stay on the upper clip, so no copy starts above 547 pt. (With 64 pt clips 80 pt
# apart this fixture's ruler loses its playhead at zero, so nothing is measured there.)
STACKS = [(60, 108), (70, 108), (85, 108), (68, 64), (76, 64), (84, 80)]


def stacked_case(before, grip, dy, height, upper, lower):
    """(look before, look after, grip on the lower clip) for two tracks of `height`, the lower `dy`
    lower; `upper` and `lower` are each the cut (pt) of that clip on the look after, or None when it
    is gone."""
    first = tracks(before, [(0, height, 0), (dy, height, 0)])
    after = tracks(before, [(0, height, cut) for cut in [upper] if cut is not None]
                   + [(dy, height, cut) for cut in [lower] if cut is not None])
    return first, after, (grip[0], grip[1] + dy)


async def verdict_through_executor(learned, before, after, grip):
    """STOP when the executor's drag dispatch raises EFFECT_CHANGED, else PASS; it must agree with
    `effect_mismatch` on the same looks."""
    from handiwork_core.contracts import CoreError

    executor, run = stopping_executor(learned, before, after)
    try:
        await dispatch_drag(executor, grip)
        outcome = "PASS"
    except CoreError as error:
        assert "EFFECT_CHANGED" in str(error)
        assert run.result["steps"][0]["error_code"] == "EFFECT_CHANGED"
        outcome = "STOP"
    assert outcome == ("PASS" if effect_mismatch(learned, before, after, grip) is None else "STOP")
    return outcome


ALIGNED = [
    # (learned, upper cut, lower cut, expected): None is a removed clip
    ("known", 40, 40, "STOP"),  # both tracks trimmed alike
    ("hidden", 40, 40, "STOP"),
    ("hidden", None, None, "STOP"),  # both tracks removed
    ("known", None, None, "STOP"),
    ("known", 0, 40, "STOP"),  # the lower clip alone trimmed
    ("hidden", 0, 40, "STOP"),
    ("known", 40, 0, "PASS"),  # the requested trim; the lower track untouched
    ("hidden", 0, 0, "PASS"),  # nothing changed on either track
]


@pytest.mark.parametrize(("dy", "height"), STACKS, ids=[f"dy{dy}-h{h}" for dy, h in STACKS])
@pytest.mark.parametrize(
    ("which", "upper", "lower", "expected"), ALIGNED,
    ids=[f"{w}-{u}-{lo}" for w, u, lo, _ in ALIGNED],
)
async def test_aligned_tracks_are_two_items(
    corner, learned_effects, dy, height, which, upper, lower, expected
):
    before, _, grip = corner
    first, after, repair = stacked_case(before, grip, dy, height, upper, lower)
    learned = learned_effects[which]
    # Both rows hold an item with the same ends on the look before: only the gap tells them apart.
    for point in (measured_point(first, repair, learned["ruler"]), repair):
        assert item_ends(first, point, learned["ruler"]) == pytest.approx(ENDS, abs=ITEM_PT)
    assert await verdict_through_executor(learned, first, after, repair) == expected


TALL = [(108, 10), (108, 30), (108, 45), (130, 50), (130, 65), (80, 20)]


@pytest.mark.parametrize(("height", "dy"), TALL, ids=[f"h{h}-dy{dy}" for h, dy in TALL])
@pytest.mark.parametrize("x_offset", [0, -60, -120])
async def test_requested_trim_gripped_lower_on_one_tall_clip_continues(
    corner, learned_effects, height, dy, x_offset
):
    """The learned trim, gripped `dy` below the learned row on the same clip (captured 108 pt tall,
    or synthesized 130 or 80 pt tall), anywhere along it: one clip, so no stop. (The grip's strip,
    33 pt below it, must stay on the clip for the item to be measured there at all.)"""
    before, _, grip = corner
    first = tracks(before, [(0, height, 0)])
    after = tracks(before, [(0, height, 40)])
    lower = grip[0] + x_offset, grip[1] + dy
    assert item_ends(first, lower, learned_effects["known"]["ruler"]) == pytest.approx(ENDS, abs=ITEM_PT)
    assert await verdict_through_executor(learned_effects["known"], first, after, lower) == "PASS"
    # The requested trim at the learned point itself.
    assert await verdict_through_executor(learned_effects["known"], first, after, grip) == "PASS"


def item_tooltip(view, frame):
    """`view` with an item's two-line tooltip node at global `frame` (not painted: its box is no
    evidence either way, `occluders`)."""
    view = deepcopy(view)
    node = dict(role="AXStaticText", value="ember.mp4\n00:00:06.000", frame=frame, enabled=True)
    view["ax_tree_json"]["nodes"].append(node)
    return view


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        (dict(x=150, y=575, w=210, h=14), "STOP"),  # both sides hidden between the rows
        (dict(x=330, y=575, w=30, h=14), "STOP"),  # the right side; the left is under the playhead
        (dict(x=200, y=575, w=100, h=14), "PASS"),  # part of the body: both sides and the rest read
    ],
    ids=["sides", "right-side", "body"],
)
async def test_one_clip_unproved_under_a_tooltip_stops(corner, learned_effects, frame, expected):
    """Where a tooltip hides the clip's outline between the learned row and the grip, the look proves
    no continuous clip: the lower grip's item stays another item, and its change stops the run."""
    before, _, grip = corner
    first = item_tooltip(tracks(before, [(0, 108, 0)]), frame)
    after = item_tooltip(tracks(before, [(0, 108, 40)]), frame)
    lower = grip[0] - 60, grip[1] + 45
    reading = measure_effect(first, after, lower, learned_effects["known"])
    assert reading["changed"].get("item_right") == -1
    assert bool(reading.get("grip_item_changed")) == (expected == "STOP")
    assert await verdict_through_executor(learned_effects["known"], first, after, lower) == expected


def clip_proved(view, ruler, rows):
    """`one_clip` on `view` for the corner item between window heights `rows`."""
    measured = item_measure(view, (339.968, 530.82), ruler)
    head = measured[1].playhead.x - view["window_frame"]["x"]
    return one_clip(view, decode_image(view["window_b64"]), measured[0], rows, measured[2], head)


@pytest.mark.parametrize(("dy", "height"), [(64, 64), (65, 64), (66, 64), (70, 70), (80, 80), (60, 108)])
def test_touching_or_overlapping_tracks_are_no_continuous_clip(corner, learned_effects, dy, height):
    """Two clips stacked with no gap (0 to 2 pt) or overlapping: no unbroken outline from one row's
    strip to the other's. The learned row's strip is 533.8 pt down the window, the lower one `dy` more."""
    before, _, _ = corner
    view = tracks(before, [(0, height, 0), (dy, height, 0)])
    assert not clip_proved(view, learned_effects["known"]["ruler"], (533.8, 533.8 + dy))


ONE_CLIP = TALL + [(64, 10)]


@pytest.mark.parametrize(("height", "dy"), ONE_CLIP, ids=[f"h{h}-dy{d}" for h, d in ONE_CLIP])
def test_one_tall_clip_is_continuous_both_ways(corner, learned_effects, height, dy):
    """One clip, read down from the learned row's strip and up to it: proved, across the thumbnails'
    lower edge inside it (wy 544 to 548 on the captured clip)."""
    before, _, _ = corner
    view = tracks(before, [(0, height, 0)])
    ruler = learned_effects["known"]["ruler"]
    assert clip_proved(view, ruler, (533.8, 533.8 + dy))
    assert clip_proved(view, ruler, (533.8 + dy, 533.8))
