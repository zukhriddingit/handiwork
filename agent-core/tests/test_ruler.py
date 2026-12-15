"""Calibration from the unmarked window, including a separate native-resolution reference."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_drag_landing import GRIP, capture

from handiwork_core.grounding.drag_landing import measure_landing
from handiwork_core.grounding.hover_reveal import hover_reveal
from handiwork_core.grounding.hybrid_grounder import Target, decode_image
from handiwork_core.grounding.prompting import render_request
from handiwork_core.grounding.ruler import detect_rulers, nearby_rulers, parse_label
from handiwork_core.runner import HYBRID, PURE

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def probe():
    # rp-hover.json, relevant AX excerpt and lossless window_b64 crop at its original origin.
    image = Image.new("RGB", (1280, 851))
    with Image.open(FIXTURES / "ruler-probe.webp") as crop:
        image.paste(crop, (178, 584))
    return capture(image) | json.loads((FIXTURES / "ruler-probe.json").read_text())


def test_real_ticks_against_independent_retina_png(probe):
    (ruler,) = detect_rulers(probe)
    assert ruler.axis == "x" and ruler.unit == "time" and ruler.duration == 10
    assert ruler.anchors == 2
    assert ruler.step == pytest.approx(31.6, abs=0.1)
    # rp-hover.png crop at (316,1016) in screen pixels. Zero is the clip boundary
    # after the dark divider. The other ticks are bright two-pixel lines.
    with Image.open(FIXTURES / "ruler-reference.webp") as png:
        ref = np.asarray(png.convert("L"))
    start = 330 + np.flatnonzero(ref[60, 14:22] > 30)[0]
    assert start == 332
    assert ruler.position(0) == pytest.approx(start / 2, abs=1)
    for seconds, left in [(4, 576), (8, 828)]:
        profile = np.median(ref[:32, left - 316 : left - 300], axis=0)
        line = np.flatnonzero(profile > 210)
        assert len(line) == 2
        assert ruler.position(seconds) == pytest.approx((left + line.mean() + 0.5) / 2, abs=1)


def test_planner_sees_formula_and_task_distances_only_with_evidence(probe):
    opts = dict(arm=HYBRID, task_id="edit", prompt="Keep 6 s, fade the last 1.5 seconds")
    request = render_request(opts, probe, [], [], "next_action", 0)
    assert "Ruler (time)" in request.prompt and "00:00:04 at 0.28477" in request.prompt
    assert "x = 0.161410 + 0.0308472 * t (s)" in request.prompt
    assert "Duration 10 s" in request.prompt
    assert "6 s spans 189.52 pt" in request.prompt and "1.5 s spans 47.38 pt" in request.prompt
    assert "actual grip" in request.system
    for arm, look in [(PURE, probe), (HYBRID, probe | dict(ax_tree_json=None))]:
        request = render_request(opts | dict(arm=arm), look, [], [], "next_action", 0)
        assert "Ruler (" not in request.prompt and "ruler formula" not in request.system


def row(texts, axis="x", *, positions=(20, 100, 180)):
    nodes = []
    for i, (text, p) in enumerate(zip(texts, positions, strict=False)):
        box = dict(x=-300, y=-120, w=42, h=14)
        box[axis] += p
        box["y" if axis == "x" else "x"] += i % 3
        nodes.append(dict(idx=i, role="AXStaticText", value=text, frame=box))
    return dict(
        window_frame=dict(x=-320, y=-140, w=300, h=250),
        ax_tree_json=dict(nodes=[dict(role="AXWindow")] + nodes),
    )


@pytest.mark.parametrize("axis", ["x", "y"])
def test_signed_number_units_and_ticks_on_a_secondary_display(axis):
    obs = row(["+10 dB", "0 dB", "−10 dB"], axis)
    image = Image.new("RGB", (600, 375), "white")
    for p in [38, 118, 198]:
        line = (2 * p, 25, 2 * p, 65) if axis == "x" else (35, 1.5 * p, 130, 1.5 * p)
        ImageDraw.Draw(image).line(line, fill="black")
    (ruler,) = detect_rulers(obs, image=image)
    assert ruler.axis == axis and ruler.anchors == 3 and ruler.unit == "dB"
    assert ruler.step == pytest.approx(-8)
    assert ruler.origin == pytest.approx(obs["window_frame"][axis] + 118, abs=0.5)
    point = (ruler.position(-4), -100) if axis == "x" else (-260, ruler.position(-4))
    assert ruler.reading(point) == "-4 dB"
    assert nearby_rulers([ruler], point, (-300, -120)) == [ruler]
    assert not nearby_rulers([ruler], point, (point[0], -120) if axis == "x" else (-300, point[1]))


def test_two_label_fallback_and_no_inferred_duration_from_position():
    obs = row(["01:02", "00:01:04.500"])
    obs["ax_tree_json"]["nodes"].append(
        dict(idx=3, role="AXTextField", value="00:10:00", frame=dict(x=-220, y=-60, w=60, h=12))
    )
    (ruler,) = detect_rulers(obs)
    assert ruler.position(62) == -280 and ruler.step == 32 and ruler.duration is None
    assert "lower confidence" in ruler.describe(obs["window_frame"], "")


def test_frame_timebase_from_ax_or_project():
    obs = row(["00:01:00:15", "00:01:01:00", "00:01:01:15"])
    for (ruler,) in (detect_rulers(obs, fps=30), detect_rulers(obs | dict(window_title="Edit 30.00fps"))):
        assert ruler.step == 160 and ruler.value(-280) == 60.5
        assert "30 fps" in ruler.timing
    assert parse_label("00:00:12:30", 30) is None
    assert not detect_rulers(obs)  # Mixed frame and second offsets without a known rate.
    for labels, unit in [
        (["00:00:00:00", "00:00:00:05", "00:00:00:10"], "frames"),
        (["00:00:00:05", "00:00:01:05", "00:00:02:05"], "time"),
    ]:
        (ruler,) = detect_rulers(row(labels))
        assert ruler.unit == unit and "Unknown fps" in ruler.timing


@pytest.mark.parametrize(
    "labels",
    [
        ["1"],
        ["1", "2", "4"],
        ["1", "3", "2"],
        ["1", "2", "2"],
        ["0", "caption", "2"],
        ["0", "00:01", "2"],
        ["0 mm", "1 cm", "2 mm"],
        ["00:00", "00:60", "02:00"],
    ],
)
def test_reject_invalid_runs(labels):
    assert not detect_rulers(row(labels))


def test_reject_inconsistent_positions_or_invisible_labels():
    assert not detect_rulers(row(["0", "1", "2"], positions=[20, 100, 200]))
    obs = row(["1", "2"])
    last = obs["ax_tree_json"]["nodes"][-1]
    last["hidden"] = True
    assert not detect_rulers(obs)
    last["hidden"] = False
    last["frame"]["x"] = 0
    assert not detect_rulers(obs)


def test_landing_and_revealed_mark_keep_pixel_advice_and_add_time():
    # At 20 pt/s the requested x=366.6 is 5.33 seconds. A 2x capture shows
    # the leading edge and an inset at the trailing edge.
    labels = row(["00:00", "00:05", "00:10"])
    nodes = labels["ax_tree_json"]["nodes"]
    for i, node in enumerate(nodes[1:]):
        node["frame"].update(x=260 + 100 * i, y=470)
    nodes.append(
        dict(idx=3, role="AXStaticText", value="Title<br>00:00:10.000", frame=dict(x=280, y=590, w=90, h=12))
    )
    image = Image.new("RGB", (640, 360))

    def look():
        return capture(image) | dict(ax_tree_json=dict(nodes=nodes))

    before = look()
    ImageDraw.Draw(image).rectangle((296, 132, 457, 150), fill="white")
    after = look()
    landing = measure_landing(before, after, GRIP)
    assert landing.offers_mark and landing.suggested_release
    note = landing.describe()
    assert "stopped short" in note and "release at about" in note
    assert "release ≈ 00:00:05.33" in note and "landed edge ≈ 00:00:06.41" in note
    assert "estimated grip ≈ 00:00:06.02 (3.98 s before 10 s)" in note
    assert "grip travel this drag ≈ 4.03 s" in note
    ImageDraw.Draw(image).rectangle((270, 130, 289, 149), fill="blue")
    hover = hover_reveal(after, look(), Target(380, 530))
    assert hover.boxes and "x ruler ≈ 00:00:06.00" in hover.describe().splitlines()[-1]
    close = Target(GRIP.x, GRIP.y, drop=Target(378, GRIP.y))
    reached = measure_landing(before, after, close)
    assert reached.within_tolerance and not reached.offers_mark and not reached.suggested_release
    assert "stopped short" not in reached.describe() and "landed edge ≈" in reached.describe()
    assert measure_landing(before, after, close, calibrate=False) is None
    assert measure_landing(before, after, close, for_verification=True).edge == reached.edge


def test_one_visible_tick_and_conflicting_duration(probe):
    # A tooltip can cover the last tick. Its duration need not equal the project duration.
    image = decode_image(probe["window_b64"])
    ImageDraw.Draw(image).rectangle((500, 590, 550, 622), fill="black")
    probe["ax_tree_json"]["nodes"][-1]["value"] = "Item<br>00:00:03.000"
    (ruler,) = detect_rulers(probe, image=image)
    assert ruler.anchors == 1 and ruler.duration is None
    assert ruler.position(0) == pytest.approx(166, abs=1)
    assert "lower confidence" in ruler.describe(probe["window_frame"], "")


def test_plain_numbers_are_independent_of_time_metadata():
    obs = row([0, 50, 100])
    (ruler,) = detect_rulers(obs)
    assert ruler.step == pytest.approx(1.6)
    assert ruler.reading((-240, -100)) == "25"
    assert "Ruler (number)" in ruler.describe(obs["window_frame"], "Set 25")


def playhead_probe(seconds=4.0):
    # Lossless crops from obs-playhead-4.000.json and obs-playhead-2.500.json.
    # Only the position field and its parent changed in this AX excerpt.
    data = json.loads((FIXTURES / "playhead-probe.json").read_text())
    changed = data.pop("second_values")
    top = 0 if seconds == 4 else 220
    if top:
        for node in data["ax_tree_json"]["nodes"]:
            if str(node["idx"]) in changed:
                node["value"] = changed[str(node["idx"])]
    image = Image.new("RGB", (1280, 851))
    with Image.open(FIXTURES / "playhead-probe.webp") as sheet:
        image.paste(sheet.crop((0, top, 300, top + 220)), (180, 580))
    return capture(image) | data


@pytest.mark.parametrize("seconds", [4.0, 2.5])
def test_playhead_beats_rounded_ticks(seconds):
    obs = playhead_probe(seconds)
    (ruler,) = detect_rulers(obs)
    assert ruler.playhead.seconds == seconds
    assert ruler.playhead.label_step == pytest.approx(31.5)
    assert ruler.step == pytest.approx(30, abs=0.3)
    assert ruler.origin == pytest.approx(166.5, abs=1)
    assert ruler.position(6) == pytest.approx(347.5, abs=1.2)
    if seconds == 4:
        # Independent 2x playhead-4.000-vs-tick.png starts at screen x=125.
        # This crop starts at column 300. Only the playhead crosses the whole ruler.
        with Image.open(FIXTURES / "playhead-reference.webp") as png:
            pixels = np.asarray(png, dtype=int)
        columns = np.flatnonzero((pixels[:54, :, 0] - pixels[:54, :, 1] > 55).mean(0) > 0.75)
        assert len(columns) == 2
        reference = 125 + (300 + columns.mean() + 0.5) / 2
    else:
        # No second Retina PNG. Directly measure the red pixels below the clip in the window.
        pixels = np.asarray(decode_image(obs["window_b64"]), dtype=int)
        columns = np.flatnonzero((pixels[750:780, :, 0] - pixels[750:780, :, 1] > 41).mean(0) > 0.9)
        assert len(columns) == 2
        reference = (columns.mean() + 0.5) / 1.25
    assert ruler.position(seconds) == pytest.approx(reference, abs=1)
    opts = dict(arm=HYBRID, task_id="edit", prompt="Trim to 6 s")
    request = render_request(opts, obs, [], [], "next_action", 0)
    assert "ruler labels are approximate" in request.prompt
    assert f"playhead line at {seconds:.3f} s" in request.prompt
    assert f"6 s spans {ruler.step * 6:.2f} pt" in request.prompt
    assert "Type the target time" in request.system


@pytest.mark.parametrize("missing", ["line", "field", "precision", "unique", "canvas", "zero"])
def test_unreliable_playhead_keeps_label_fit(missing):
    obs = playhead_probe()
    nodes = {n["idx"]: n for n in obs["ax_tree_json"]["nodes"]}
    image = decode_image(obs["window_b64"])
    if missing == "line":
        # Retain the marker inside the ruler, but erase the line in the track.
        ImageDraw.Draw(image).rectangle((340, 620, 362, 799), fill="black")
    elif missing == "field":
        nodes[102]["enabled"] = False  # The other editable time is the fade duration.
    elif missing == "precision":
        nodes[102]["value"] = "00:00:04"
    elif missing == "unique":
        ImageDraw.Draw(image).line((375, 585, 375, 790), fill="white")
    elif missing == "canvas":
        obs["ax_tree_json"]["nodes"].append(
            dict(idx=200, role="AXSplitter", frame=dict(x=285, y=490, w=3, h=150))
        )
    else:
        nodes[71]["value"], nodes[72]["value"] = "00:00:01", "00:00:05"
    (ruler,) = detect_rulers(obs, image=image)
    assert ruler.playhead is None and ruler.step == pytest.approx(31.5)


def test_anchored_hover_and_landing_keep_the_pixel_correction():
    obs = playhead_probe()
    image = decode_image(obs["window_b64"])
    grip = Target(346, 535, drop=Target(286.4, 535))
    # Change a patch of the clip but keep the lower part of the playhead intact.
    ImageDraw.Draw(image).rectangle((374, 626, 439, 642), fill="white")
    after = obs | {"window_b64": capture(image)["window_b64"]}
    landing = measure_landing(obs, after, grip)
    assert landing.offers_mark and landing.suggested_release
    assert "release ≈ 00:00:04.00" in landing.describe()
    assert "landed edge ≈ 00:00:04.44" in landing.describe()
    ImageDraw.Draw(image).rectangle((353, 625, 362, 636), fill="white")
    hovered = obs | {"window_b64": capture(image)["window_b64"]}
    reveal = hover_reveal(after, hovered, Target(286.4, 535))
    assert reveal.boxes and "x ruler ≈ 00:00:04.00" in reveal.describe().splitlines()[-1]


def test_unnamed_position_and_dark_playhead_on_moved_window():
    obs = row(["00:00", "00:04", "00:08"])
    field = dict(idx=3, role="AXTextField", value="00:00:03.000", frame=dict(x=-280, y=50, w=100, h=20))
    obs["ax_tree_json"]["nodes"].append(field)
    image = Image.new("RGB", (600, 500), "white")
    draw = ImageDraw.Draw(image)
    for x in [38, 118, 198]:
        draw.rectangle((2 * x, 40, 2 * x + 1, 73), fill="black")
    draw.rectangle((196, 36, 197, 300), fill="black")
    (ruler,) = detect_rulers(obs, image=image)
    assert ruler.playhead.x == pytest.approx(-221.5)
    assert ruler.step == pytest.approx(20)
    assert "approximate" not in ruler.describe(obs["window_frame"], "")
    # A second equally plausible field makes this ambiguous. An explicit name resolves it.
    obs["ax_tree_json"]["nodes"].append(field | dict(idx=4, value="00:00:03.100"))
    assert detect_rulers(obs, image=image)[0].playhead is None
    field["description"] = "Playhead"
    assert detect_rulers(obs, image=image)[0].playhead.seconds == 3
