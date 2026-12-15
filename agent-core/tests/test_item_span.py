"""Round 29, G4 (Gemini r28 should-fix 2): a timeline item found by its own outline, on attempt
30's learning look before learn s24 (one clip on V1, 165.6 to 346.0 window points)."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from test_drag_effect import BAND, EMPTY, ENDS, archive, corner  # noqa: F401
from test_weekly_11 import encode

from handiwork_core.compiler import skill_executor
from handiwork_core.compiler.skill_executor import SkillExecutor
from handiwork_core.grounding import gesture_structure
from handiwork_core.grounding.gesture_structure import item_rulers, item_span, locate_item_point
from handiwork_core.grounding.hybrid_grounder import Target, decode_image, window
from handiwork_core.grounding.ruler import Playhead, Ruler


def painted(view, paint):
    view = deepcopy(view)
    image = decode_image(view["window_b64"]).convert("RGB")
    s = image.width / view["window_frame"]["w"]
    paint(image, s)
    return encode(view, image)


def span_at(view, x):
    image = decode_image(view["window_b64"])
    frame = window(view)
    (ruler,) = list(item_rulers(view, image))
    found = item_span(image, frame, ruler, (frame["x"] + x, frame["y"] + 500.8))
    return found and (found[0], found[1], tuple(found[3]))


def touching(image, s):
    """A copy of the clip right after it, touching it: two items, one cut between them."""
    top, bottom = round(BAND[0] * s), round(BAND[1] * s)
    band = image.crop((round(ENDS[0] * s), top, round((ENDS[1] + 1) * s), bottom))
    image.paste(band, (round((ENDS[1] - 0.5) * s), top))


def neighbour(image, s):
    """A flat clip of another colour touching the first one's end: no empty track there."""
    top, bottom = round(BAND[0] * s), round(BAND[1] * s)
    flat = Image.new("RGB", (round(60 * s), bottom - top), (90, 90, 150))
    image.paste(flat, (round((ENDS[1] + 1) * s), top))


def test_one_clip(corner):  # noqa: F811
    before, _, _ = corner
    assert span_at(before, 256) == (pytest.approx(ENDS[0]), pytest.approx(ENDS[1]), EMPTY)


def test_touching_clips_are_not_one(corner):  # noqa: F811
    """Round 28 merged the two into one item from 165.6 to the second clip's end, and a press at
    `along` 0.5 landed on the cut."""
    before, _, _ = corner
    assert span_at(painted(before, touching), 256) is None


def test_neighbour_colour_is_no_empty_track(corner):  # noqa: F811
    """Round 28 took the neighbour's flat colour for empty track and ended the item there."""
    before, _, _ = corner
    assert span_at(painted(before, neighbour), 256) is None


def test_empty_track_holds_no_item(corner):  # noqa: F811
    """A point on empty track between the ruler's zero and a clip is held by no item."""
    before, _, _ = corner

    def gap(image, s):
        top, bottom = round(BAND[0] * s), round(BAND[1] * s)
        image.paste(Image.new("RGB", (round(30 * s), bottom - top), EMPTY), (round(168.4 * s), top))

    look = painted(before, gap)
    assert span_at(look, 180) is None
    assert span_at(look, 256)[:2] == (pytest.approx(198.4, abs=1), pytest.approx(ENDS[1]))


def fake_item(monkeypatch, *, step, left, right, playhead_x=None):
    """`locate_item_point` on a ruler and an item of known geometry (window points)."""
    ruler = Ruler(
        axis="x", cross=508.0, unit="time", origin=166.4, step=step, ticks=(), anchors=3,
        playhead=Playhead(seconds=0, x=playhead_x or 166.4, label_step=step, control=None),
    )
    monkeypatch.setattr(gesture_structure, "item_rulers", lambda obs, image, proof=None: iter([ruler]))
    monkeypatch.setattr(
        gesture_structure, "item_span",
        lambda image, frame, ruler, point: (left, right, np.array([156.0, 74, 78]), np.array([50.0, 50, 50])),
    )


def proof(**changes):
    return dict(
        frame=dict(x=0, y=30, w=1024, h=680), cross=508.0, origin=166.4, scale=31.5, head=0, row=22.8,
        start=0.0, duration=6.0, stroke=[156.0, 74, 78], empty=[50.0, 50, 50], along=0.5,
    ) | changes


def test_time_tolerance_scales_with_zoom(corner, monkeypatch):  # noqa: F811
    """Zoomed out to 10 pt a second, 1 pt of outline jitter is 0.1 s: more than the 0.05 s floor
    round 28 applied at every zoom."""
    before, _, _ = corner
    fake_item(monkeypatch, step=10.0, left=166.4 + 1, right=166.4 + 60)
    assert locate_item_point(before, proof(scale=10.0)) is not None
    fake_item(monkeypatch, step=10.0, left=166.4 + 3, right=166.4 + 62)
    assert locate_item_point(before, proof(scale=10.0)) is None


def test_footage_length_is_no_identity(corner, monkeypatch):  # noqa: F811
    """G4 decision: a press learned on an item whose length the skill did not set (no earlier
    trim) is placed on this week's item whatever its length. One whose length an earlier trim of
    the skill set still refuses another length."""
    before, _, _ = corner
    fake_item(monkeypatch, step=31.5, left=166.4, right=166.4 + 9 * 31.5)
    assert locate_item_point(before, proof(sized=False)) == pytest.approx((166.4 + 4.5 * 31.5, 530.8))
    assert locate_item_point(before, proof(sized=True)) is None
    assert locate_item_point(before, proof()) is None  # an older skill keeps the check


async def test_item_press_fetches_the_window_image(corner):  # noqa: F811
    """Without a picture anchor (phash off or absent), a timeline press still needs the image."""
    before, _, _ = corner
    calls = []

    async def refresh(include):
        calls.append(include)
        run.obs = before

    async def settle_tree(include):
        pass

    run = SimpleNamespace(
        obs=before | dict(window_b64=None), fresh=True, refresh=refresh, settle_tree=settle_tree,
        options=dict(allow_heal=True, selector_signals=["ax", "relative_xy"]),
        session=SimpleNamespace(hello=dict(screens=[dict(frame=dict(x=0, y=0, w=1400, h=900))])),
    )
    step = dict(step_id="s12", action="click", relative_window_xy=[0.25, 0.8])
    executor = SkillExecutor(run, dict(steps=[step]), dict(item_points={"s12": proof()}), "weekly")
    await executor.resolve_live(step, ["ax", "relative_xy"])
    assert ["ax_tree", "window"] in calls


def test_item_drag_ends_must_not_press_a_control(corner, monkeypatch):  # noqa: F811
    """As an edge drag's: a drop on a control refuses the item drag."""
    before, _, _ = corner
    run = SimpleNamespace(
        obs=before, options=dict(allow_heal=True),
        session=SimpleNamespace(hello=dict(screens=[dict(frame=dict(x=0, y=0, w=1400, h=900))])),
    )
    step = dict(
        step_id="s12", action="drag", relative_window_xy=[0.25, 0.8], to_offset=dict(dx=0, dy=-300),
    )
    executor = SkillExecutor(run, dict(steps=[step]), dict(item_points={"s12": proof()}), "weekly")
    monkeypatch.setattr(skill_executor, "locate_item_point", lambda obs, item: (300.0, 552.8))
    control = next(n for n in before["ax_tree_json"]["nodes"] if n["role"] == "AXButton" and n.get("frame"))
    x, y = control["frame"]["x"] + 3, control["frame"]["y"] + 3
    step["to_offset"] = dict(dx=x - 300.0, dy=y - 552.8)
    assert executor.target(step, ["ax", "relative_xy"]) is None
    step["to_offset"] = dict(dx=-40, dy=0)
    assert isinstance(executor.target(step, ["ax", "relative_xy"]), Target)


# Round 30 (Gemini r29 nit 1): a playhead on the cut between two touching clips.
def trim_look():
    """Attempt 31's look before the s5 trim (an original capture): one clip on V1, 165.6 to
    406.8, the playhead inside it at 347.2."""
    from test_drag_effect import attempt_looks

    _, views = attempt_looks(31)
    return views[4]


def span_on(view, x, y=567.88):
    image = decode_image(view["window_b64"])
    frame = window(view)
    (ruler,) = list(item_rulers(view, image))
    found = item_span(image, frame, ruler, (frame["x"] + x, y))
    return found and (found[0], found[1])


def cut_at_head(image, s, head=347.2, left=165.6, right=406.8):
    """Two touching clips cut where the playhead is: the clip's own right end (its outline and
    rounded corners) painted just before the head, its own left end just after, and the playhead's
    line drawn over the cut again."""
    top, bottom = round(480 * s), round(600 * s)
    original = image.copy()
    end = original.crop((round((right - 8) * s), top, round((right + 1) * s), bottom))
    start = original.crop((round((left - 1) * s), top, round((left + 8) * s), bottom))
    image.paste(end, (round((head - 8) * s), top))
    image.paste(start, (round((head - 1) * s), top))
    line = original.crop((round((head - 0.8) * s), top, round((head + 0.8) * s), bottom))
    image.paste(line, (round((head - 0.8) * s), top))


def test_playhead_inside_one_clip_is_excused():
    """The playhead's line across one clip is no cut: the clip is measured whole."""
    look = trim_look()
    assert span_on(look, 256) == (pytest.approx(165.6), pytest.approx(406.8))
    assert gesture_structure.outline_through(
        decode_image(look["window_b64"]), window(look), 347.2, 478.0, 567.88 - 30 + 33
    )


def test_playhead_on_a_cut_does_not_merge_two_clips():
    """Round 29 excused any border within 3 pt of the playhead, so two clips touching under it
    were measured as one (165.6 to 406.8). Their rounded corners bend the upper outline there."""
    look = painted(trim_look(), cut_at_head)
    assert span_on(look, 256) is None
    assert span_on(look, 380) is None
