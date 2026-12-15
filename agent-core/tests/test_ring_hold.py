"""Round 29, G5 (Gemini r28 should-fix 3): a grip on a hover-revealed ring passes when the fresh
look holds another pulse phase of that ring, and only then."""

from copy import deepcopy

import numpy as np
from PIL import Image
from test_weekly_11 import encode
from test_weekly_30 import REFUSED, archive, refused_look  # noqa: F401
from test_weekly_reveal import looks  # noqa: F401

from handiwork_core import runner
from handiwork_core.grounding.gesture_structure import pulse_ring
from handiwork_core.grounding.hover_reveal import hover_reveal
from handiwork_core.grounding.hybrid_grounder import Target, center, decode_image, window


def holds(approved, fresh, grip):
    first, second = decode_image(approved["window_b64"]), decode_image(fresh["window_b64"])
    return runner.revealed_ring_holds(grip, first, second, window(approved))


def s13(archive):  # noqa: F811
    x, y = archive["gesture"]["point"]
    return archive["views"][REFUSED], refused_look(archive), x, y


def test_s13_phases_hold(archive):  # noqa: F811
    """Attempt 30 s13: 12 pt, then 17 pt, centres 0.5 pt apart."""
    approved, fresh, x, y = s13(archive)
    assert holds(approved, fresh, Target(x, y, reveal_box=dict(x=x - 7.5, y=y - 7.5, w=15, h=15)))


def test_reveal_box_must_be_a_rings_diff(archive):  # noqa: F811
    """A reveal 22 x 9 pt (an underline, a thin bar) is no ring's diff box, though round 28 took it:
    it only checked the box's longest side."""
    approved, fresh, x, y = s13(archive)
    grip = Target(x, y, reveal_box=dict(x=x - 11, y=y - 4.5, w=22, h=9))
    assert runner.pulsing_grip(decode_image(approved["window_b64"]), decode_image(fresh["window_b64"]),
                               window(approved), grip)
    assert not holds(approved, fresh, grip)


def recoloured(view, point):
    """`view` with its ring's rim recoloured at the same luminance (grey-pink to cyan)."""
    view = deepcopy(view)
    image = decode_image(view["window_b64"]).convert("RGB")
    frame = window(view)
    box = pulse_ring(image, frame, point)
    sx = image.width / frame["w"]
    cx, cy = ((c - o) * sx for c, o in zip(center(box), (frame["x"], frame["y"]), strict=True))
    pixels = np.asarray(image, dtype=np.float32).copy()
    rows, cols = np.mgrid[0 : image.height, 0 : image.width]
    rim = np.abs(np.hypot(cols - cx, rows - cy) / sx - box["w"] / 2) <= 2
    level = pixels.mean(axis=2)
    bright = rim & (level > np.median(level[rim]))
    pixels[bright] = np.clip(level[bright][:, None] + np.array([-60.0, 30.0, 30.0]), 0, 255)
    return encode(view, Image.fromarray(pixels.round().astype(np.uint8)))


def test_recoloured_ring_refuses(looks):  # noqa: F811
    """hw-weekly-7's 15.2 x 12.8 reveal: its 12 and 17 pt phases hold; the 17 pt phase recoloured at
    the same luminance fits as a ring in place (round 28 passed it) and now refuses."""
    before, small, grown = looks
    box = hover_reveal(before, small, Target(340.7872, 532.384)).boxes[-1]
    grip = Target(*center(box), reveal_box=box)
    assert holds(small, grown, grip)
    other = recoloured(grown, center(box))
    assert runner.pulsing_grip(decode_image(small["window_b64"]), decode_image(other["window_b64"]),
                               window(small), grip)
    assert not holds(small, other, grip)


def test_hover_phase_has_no_ring_shortcut(looks):  # noqa: F811
    """Gemini r28 nit 3: with this hover's phases at hand, the recoloured ring is still refused (the
    pulsing-grip shortcut in `known_hover_phase` passed it without the ring checks)."""
    from handiwork_core.compiler.skill_compiler import Trace

    before, small, grown = looks
    pointer = Target(340.7872, 532.384)
    box = hover_reveal(before, small, pointer).boxes[-1]
    grip = Target(*center(box), reveal_box=box, drop=Target(307.2, 532.3976))
    entry = Trace(dict(step_id="s11", action="hover"), before, pointer)
    assert runner.gesture_change(small, grown, grip, hover_samples=(entry, [small])) is None
    other = recoloured(grown, center(box))
    assert runner.gesture_change(small, other, grip, hover_samples=(entry, [small])) == "grip.pixel_patch"


def test_rings_are_fitted_once(archive, monkeypatch):  # noqa: F811
    """Gemini r29 nit 3: `revealed_ring_holds` fitted each look's ring in `pulsing_grip` and again
    itself (four fits); it takes `pulsing_rings`' two."""
    approved, fresh, x, y = s13(archive)
    fits = []
    real = runner.pulse_ring
    monkeypatch.setattr(runner, "pulse_ring", lambda *a, **k: fits.append(a[2]) or real(*a, **k))
    assert holds(approved, fresh, Target(x, y, reveal_box=dict(x=x - 7.5, y=y - 7.5, w=15, h=15)))
    assert len(fits) == 2
