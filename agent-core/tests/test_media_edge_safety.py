"""Corner and grip evidence from the weekly-11 replay and weekly-13 live run."""

from pathlib import Path

import pytest
from PIL import Image
from test_weekly_11 import (
    HOVER,
    SIGNALS,
    SKILL,
    capture,
    context,
    correction_view,
    encode,
    executor,
)

from handiwork_core import runner
from handiwork_core.grounding.gesture_structure import (
    fits_ring,
    inside_corner,
    learn_edge,
    matching_edge,
    new_ring,
    top_border,
)
from handiwork_core.grounding.hybrid_grounder import Target, center, decode_image


def test_overlay_on_trim_grip_only():
    before = correction_view(False, "approved")
    grip = Target(357.6, 574, drop=Target(333, 574))
    grip.media_edge = learn_edge(before, (grip.x, grip.y), approach=False)
    assert grip.media_edge["inset"] < -3
    grip.media_edge["correction"] = True
    assert runner.gesture_change(before, before, grip) is None
    changed = decode_image(before["window_b64"])
    changed.paste("white", (440, 677, 449, 683))
    assert runner.gesture_change(before, encode(before, changed), grip) == "grip.grip_changed"


def test_trim_target_and_legacy_height():
    obs = capture("trimmed")
    target = executor((SKILL, context()), obs).target(HOVER, SIGNALS)
    proof = target.media_edge
    assert "top" not in proof and proof["trim_target"] == pytest.approx(347.2)
    image, frame = decode_image(obs["window_b64"]), obs["window_frame"]
    assert not matching_edge(image, frame, (target.x, target.y + 6), proof)
    # The correct track at x=348.4 is too long for this earlier trim target.
    assert not matching_edge(image, frame, (target.x, target.y), proof | dict(trim_target=345))
    image.paste("black", (410, 650, 447, 666))
    assert not matching_edge(image, frame, (target.x, target.y), proof)


def test_top_border_requires_a_real_crop():
    image = Image.new("RGB", (90, 40), "white")
    frame = dict(x=0, y=0, w=90, h=40)
    assert top_border(image, frame, 0, 20, 4) is None
    assert top_border(image, frame, 0, 70, 4) is None
    image.paste("black", (0, 0, 90, 9))
    assert top_border(image, frame, 0, 70, 9) == 9


def test_ring_bounds_use_learned_size():
    assert not fits_ring(dict(w=17, h=17), [10, 10])
    proof = dict(inset=-1, down=1)
    assert inside_corner((340, 532), (340, 532), proof)
    for pt in [(341, 532), (340, 531), (337, 532)]:
        assert not inside_corner(pt, (340, 532), proof)


def test_real_ring_and_pre_dispatch_corner_motion(monkeypatch):
    # Original full-resolution timeline crops of looks 11 and 12, no pasted glyph.
    views = []
    with Image.open(Path(__file__).parent / "fixtures/weekly-13-ring.webp") as tiles:
        for i in range(2):
            image = Image.new("RGB", (1280, 850))
            image.paste(tiles.crop((0, i * 155, 340, (i + 1) * 155)), (185, 578))
            views.append(encode(capture("corner"), image))
    before, visible = views
    proof = learn_edge(before, (340.992, 529.8), approach=True)
    box = new_ring(before, visible, (338.8, 532.4))
    x, y = center(box)
    proof.update(inset=x - proof["edge"], down=y - 30 - proof["top"])
    grip = Target(x, y, reveal_box=box, media_edge=proof, ring_grip=True)
    # The fitted centre is one point above the actual press.
    assert (x, y) == pytest.approx((338.8, 531.4), abs=0.5)
    assert runner.gesture_change(visible, visible, grip) is None
    corners = iter([(x - 2, y), (x + 2, y)])
    monkeypatch.setattr(runner, "matching_edge", lambda *_: next(corners))
    assert runner.gesture_change(visible, visible, grip) == "grip.edge_changed"


def test_stationary_border_with_ring_moving_outside():
    from handiwork_core.grounding.gesture_structure import ring

    with Image.open(Path(__file__).parent / "fixtures/weekly-13-ring.webp") as tiles:
        image = Image.new("RGB", (1280, 850))
        image.paste(tiles.crop((0, 0, 340, 155)), (185, 578))
        revealed = image.copy()
        revealed.paste(tiles.crop((0, 155, 340, 310)), (185, 578))
    before = encode(capture("corner"), image)
    frame = before["window_frame"]
    proof = learn_edge(before, (340.992, 529.8), approach=True)
    point = (338.8, 527.4)
    proof.update(inset=point[0] - proof["edge"], down=1)
    views = []
    for offset in (5, 7):
        view = image.copy()
        view.paste(revealed.crop((410, 610, 438, 642)), (410, 610 - offset))
        assert matching_edge(view, frame, point, proof) == pytest.approx(point)
        box = ring(view, frame, point)
        assert inside_corner(center(box), point, proof) == (offset == 5)
        views.append(encode(before, view))
        if offset == 5:
            grip = Target(*point, reveal_box=box, media_edge=proof, ring_grip=True)
    assert runner.gesture_change(*views, grip) == "grip.ring_changed"


def test_ruler_precision_and_inset_boundary():
    obs = capture("trimmed")
    target = executor((SKILL, context()), obs).target(HOVER, SIGNALS)
    proof = target.media_edge | dict(scale=6)
    point = target.x, target.y
    assert not matching_edge(decode_image(obs["window_b64"]), obs["window_frame"], point, proof)
    for inset in (-14, -13.999, 0):
        assert inside_corner(point, point, dict(inset=inset)) == (inset != 0)
