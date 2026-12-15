"""Round 29, G3 (Gemini r28 should-fix 1): a drag is pruned at compile time only when it left
nothing behind, measured on attempt 30's learn s24 (views[25] to views[26]), which did."""

from copy import deepcopy

import numpy as np
from PIL import Image
from test_drag_effect import archive, corner  # noqa: F401
from test_weekly_11 import encode

from handiwork_core.compiler.skill_compiler import Trace, compress, left_nothing
from handiwork_core.grounding.drag_landing import Landing
from handiwork_core.grounding.hybrid_grounder import Target, decode_image, window


def trace(before, after, grip, release, **fields):
    action = dict(action="drag", x=0.5, y=0.5, to_x=0.4, to_y=0.5, label="Drag the corner")
    target = Target(*grip, signal="xy", drop=Target(*release, signal="xy"))
    return Trace(action, before, target, after, **fields)


def release_of(archive):  # noqa: F811
    view, answer = archive["views"][25], archive["answers"][25]
    frame = window(view)
    return frame["x"] + answer["to_x"] * frame["w"], frame["y"] + answer["to_y"] * frame["h"]


def test_s24_is_still_pruned(corner, archive):  # noqa: F811
    before, after, grip = corner
    assert left_nothing(trace(before, after, grip, release_of(archive)))


def shaded(view, box, by):
    """`view` with a faint shade over `box` (window points): a fade over dark footage."""
    view = deepcopy(view)
    image = decode_image(view["window_b64"]).convert("RGB")
    frame = window(view)
    sx = image.width / frame["w"]
    pixels = np.asarray(image, dtype=np.int16).copy()
    x0, y0, x1, y1 = (round(v * sx) for v in box)
    pixels[y0:y1, x0:x1] = np.clip(pixels[y0:y1, x0:x1] - by, 0, 255)
    return encode(view, Image.fromarray(pixels.astype(np.uint8)))


def test_faint_change_away_from_the_pointer_is_kept(corner, archive):  # noqa: F811
    """A fade shade of 12 levels over dark footage, 20 to 40 pt from the release, is an edit. Round
    28 counted only changes over 24 and pruned it."""
    before, after, grip = corner
    release = release_of(archive)
    frame = window(after)
    x, y = release[0] - frame["x"], release[1] - frame["y"]
    faint = shaded(after, (x + 20, y - 10, x + 40, y + 10), 12)
    assert not left_nothing(trace(before, faint, grip, release))


def test_changes_need_a_ring_under_the_pointer(corner, archive):  # noqa: F811
    """Changed pixels near the release are the pointer's only when a hover ring fits there: the
    same changes with the release 6 pt off (no ring centred within its radius) are kept."""
    before, after, grip = corner
    x, y = release_of(archive)
    assert left_nothing(trace(before, after, grip, (x, y)))
    assert not left_nothing(trace(before, after, grip, (x + 10, y + 6)))


def test_unnamed_toggle_change_is_kept(corner, archive):  # noqa: F811
    """A state no pixel near the drag shows: an unnamed checkbox's value. Round 28 compared element
    identities and named values only."""
    before, after, grip = corner
    after = deepcopy(after)
    box = next(n for n in after["ax_tree_json"]["nodes"] if n["role"] == "AXCheckBox" and n["idx"] == 21)
    box["value"] = "0" if box["value"] == "1" else "1"
    assert not left_nothing(trace(before, after, grip, release_of(archive)))


def test_long_field_is_kept(corner, archive):  # noqa: F811
    """A text value too long to compare whole: no proof that nothing changed."""
    before, after, grip = corner
    before, after = deepcopy(before), deepcopy(after)
    for view in (before, after):
        field = next(n for n in view["ax_tree_json"]["nodes"] if n["role"] == "AXTextField")
        field["value"] = "x" * 120
    assert not left_nothing(trace(before, after, grip, release_of(archive)))


def landing(grip, release, **fields):
    return Landing(dict(x=0, y=30, w=1024, h=680), grip, release, 31.7, **fields)


def test_measured_landing_is_kept(corner, archive):  # noqa: F811
    """A landing that measured a lasting change keeps the drag; s24's own (the pointer's tooltip as
    "(new)", its ring's rim as the edge) does not."""
    before, after, grip = corner
    release = release_of(archive)
    own = landing(grip, release, edge=(295.6, 530.82), app_report="The app reports: 00:00.000 (new)")
    assert left_nothing(trace(before, after, grip, release, landing=own))
    for fields in (
        dict(app_report="The app reports: Total Duration was 00:00:06.500, now 00:00:06.000"),
        dict(readbacks=((("AXStaticText", "Total Duration", ""), "00:00:06.000"),)),
        dict(edge=(250.0, 530.82)),
        dict(item=object()),
    ):
        assert not left_nothing(trace(before, after, grip, release, landing=landing(grip, release, **fields)))


def test_adjacency_skips_hovers(corner, archive):  # noqa: F811
    """[drag, hover, noop drag, hover, drag]: the hovers compile away, so the noop drag sits between
    two drags (a missed try and its retry) and is left to the correction rules. Round 28 looked
    only at the hovers beside it and pruned it, leaving the two drags adjacent."""
    before, after, grip = corner
    release = release_of(archive)
    hover = Trace(dict(action="hover", x=0.1, y=0.1), before, Target(10, 40, signal="xy"), before)
    noop = trace(before, after, grip, release)
    first = trace(before, before, grip, release)
    last = trace(after, after, grip, release)
    kept = compress([first, hover, noop, hover, last])
    assert any(entry is noop for entry in kept)
