"""hw-weekly-4 and independent geometries for placement, trim and guide feedback."""

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from test_drag_landing import capture

from handiwork_core.grounding.drag_landing import measure_landing
from handiwork_core.grounding.hybrid_grounder import Target
from handiwork_core.grounding.prompting import render_request
from handiwork_core.runner import HYBRID, landing_advisory

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def run4():
    # Lossless window crops (164, 564, 612, 748), indexed by steps_completed.
    data = json.loads((FIXTURES / "ruled-items.json").read_text())
    looks = {}
    frame = dict(x=0, y=30, w=1024, h=680)
    with Image.open(FIXTURES / "ruled-items.webp") as sheet:
        for i, (k, look) in enumerate(data["looks"].items()):
            image = Image.new("RGB", (1280, 850))
            image.paste(sheet.crop((0, i * 184, 448, (i + 1) * 184)), (164, 564))
            fields = data["fields"][: 3 + look["ticks"]]
            fields[1] = fields[1] | dict(value=look["position"])
            fields[2] = fields[2] | dict(value=look["duration"])
            if look["tooltip"]:
                fields.append(look["tooltip"])
            looks[int(k)] = capture(image) | dict(
                window_frame=frame, ax_tree_json=dict(nodes=[dict(role="AXWindow")] + fields)
            )

    def measure(step, previous=None, **kwargs):
        x, y, end_x, end_y = data["drags"][str(step)]
        target = Target(x, y, drop=Target(end_x, end_y))
        return measure_landing(looks[step - 1], looks[step], target, previous=previous, **kwargs)

    measure.looks = looks
    return measure


def test_cross_panel_drop_measures_item_not_pointer(run4):
    drop = run4(1)
    assert drop.ruler.playhead.seconds == 0
    assert drop.ruler.origin == pytest.approx(166, abs=1)
    assert drop.edge[0] == pytest.approx(206, abs=1)
    assert drop.ruler.value(drop.edge[0]) == pytest.approx(1.333, abs=0.03)
    assert "dropped item's left edge ≈ 00:00:01.34" in drop.describe()
    assert "Total Duration was 00:00:00.033, now 00:00:09.333" in drop.describe()
    assert not drop.needs_correction and not drop.suggested_release and not drop.estimated_grip
    assert run4(1, calibrate=False) is None
    assert drop.shortfall_pt is None


def test_placement_formula_and_advice_use_same_scale(run4, observation):
    moved = run4(2)
    opts = dict(task_id="placement", arm=HYBRID, prompt="Put the item at the start")
    request = render_request(opts, observation | run4.looks[2], [], [], "next_action", 2, landing=moved)
    assert "zero and measured extent fit" in request.prompt
    assert "1 s = 30.17 pt" in request.prompt and "edge ≈ 00:00:00.37" in request.prompt
    assert "hover using ax_id=-9" not in request.system


def test_body_move_preserves_grip_offset_when_correcting_to_zero(run4):
    moved = run4(2)
    assert moved.edge == pytest.approx((176.8, 574))
    assert moved.needs_correction and not moved.offers_mark
    assert moved.shortfall_pt == pytest.approx(12, abs=0.1)
    assert moved.estimated_grip[0] - moved.edge[0] == pytest.approx(moved.grip[0] - moved.item.original)
    assert moved.suggested_release == pytest.approx((274.0864, 574))
    for text in (moved.describe(), landing_advisory(moved, dict(done=True))):
        assert "left edge ≈ 00:00:00.37 (released for 00:00:00.00)" in text
        assert "12.0 pt short" in text and "grip the body again" in text
        assert "(0.26766, 0.80000)" in text and "hover" not in text
        assert "Total Duration was 00:00:09.333, now 00:00:08.367" in text
    assert run4(2, for_verification=True).estimated_grip == moved.estimated_grip


def test_inset_and_snap_despite_stationary_playhead(run4):
    first = run4(6)
    assert first.edge[0] == pytest.approx(361.2)
    assert first.inside_grip == pytest.approx((358.7, 565.84))
    assert first.suggested_release[0] == pytest.approx(first.snap_target.x - 2.5 - first.shortfall_pt)
    assert "Grip just inside" in first.describe()
    for second in (run4(7, first), run4(7, for_verification=True)):
        assert second.snapped and second.edge[0] == pytest.approx(347.6)
        assert second.shortfall_pt == 0 and not second.suggested_release
        assert "snapped to the playhead at 00:00:06.000" in second.describe()
    assert "Total Duration was 00:00:06.500, now 00:00:06.000" in run4(7, first).describe()


def test_expanding_right_edge_still_advises_inside_on_repeated_noop(run4):
    first = run4(38)
    extended = run4(39, first)
    for measured in (first, extended):
        assert measured.inside_grip[0] == pytest.approx(measured.edge[0] - 2.5)
        assert measured.suggested_release[0] == pytest.approx(
            measured.inside_grip[0] + 2 * measured.shortfall_pt
        )
    for step in (40, 41):
        retry = run4(step, extended)
        assert retry.unchanged and retry.inside_grip == extended.inside_grip
        assert "Grip just inside the visible edge at (0.34639, 0.77000)" in retry.describe()
        assert "release at about (0.36950, 0.77000)" in retry.describe()
        assert "no change: Total Duration 00:00:06.367" in retry.describe()


def scene(left, right, *, guide=None, value=None, label="Length", vertical=False, color="orange"):
    image = Image.new("RGB", (640, 360))
    draw = ImageDraw.Draw(image)
    if left is not None:
        draw.rectangle((left * 2, 100, right * 2 - 1, 259), fill=color)
    if guide is not None:
        draw.line((guide * 2, 0, guide * 2, 359), fill="white")
    if vertical:
        image = image.transpose(Image.Transpose.TRANSPOSE)
    frame = dict(x=-400, y=40, w=image.width / 2, h=image.height / 2)
    nodes = []
    for i in range(3):
        x, y = (10, 20 + i * 100) if vertical else (20 + i * 100, 10)
        rect = dict(x=frame["x"] + x, y=frame["y"] + y, w=20, h=12)
        nodes.append(dict(idx=i, role="AXStaticText", value=f"{i * 10} cm", frame=rect))
    if value is not None:
        rect = dict(x=-390, y=190, w=60, h=16)
        nodes.append(dict(idx=4, role="AXTextField", title=label, value=f"{value} cm", frame=rect))
    return capture(image) | dict(window_frame=frame, ax_tree_json=dict(nodes=[dict(role="AXWindow")] + nodes))


def test_vertical_body_move_and_explicit_start_on_negative_display():
    grip = Target(-310, 200, drop=Target(-310, 150))
    before = scene(110, 210, vertical=True, value=9, label="Start")
    after = scene(70, 170, vertical=True, value=5.1, label="Start")
    moved = measure_landing(before, after, grip)
    assert "top edge is at 5.1 cm" in moved.describe()
    assert moved.edge == pytest.approx((-310, 111))
    assert moved.estimated_grip == pytest.approx((-310, 161))
    assert moved.suggested_release == pytest.approx((-310, 139))


def test_move_to_ruler_origin_with_preexisting_guide():
    before, after = scene(70, 170, guide=20), scene(20, 120, guide=20)
    move = measure_landing(before, after, Target(-280, 130, drop=Target(-342, 130)))
    assert "at the start of the ruler" in move.describe()
    assert not move.needs_correction


def test_generic_guide_needs_changed_readout_and_vanished_source():
    start, mid = scene(30, 200, guide=130, value=17), scene(30, 150, guide=130, value=12)
    first = measure_landing(start, mid, Target(-202, 130, drop=Target(-264, 130)))
    retry = Target(-252, 130, drop=Target(-284, 130))
    after = scene(30, 130, guide=130, value=10)
    snap = measure_landing(mid, after, retry, previous=first)
    # Center of a one-pixel stroke at 2x, 10 points per cm.
    assert snap.snapped and "guide at 11.025 cm" in snap.describe()
    unchanged = measure_landing(mid, mid, retry, previous=first)
    assert unchanged.unchanged and not unchanged.snapped
    still = scene(30, 150, guide=130, value=10)
    assert not measure_landing(mid, still, retry, previous=first).snapped


def test_same_width_replacement_is_not_a_body_move():
    before, after = scene(80, 180), scene(50, 150, color="blue")
    report = measure_landing(before, after, Target(-270, 130, drop=Target(-312, 130)))
    assert not report or not report.item
