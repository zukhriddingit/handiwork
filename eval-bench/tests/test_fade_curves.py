"""Shotcut 26.11.15 calibration ratios and the complete weekly-18 gray planes."""

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from harness.vm_macos import best_offset, fade_metrics, fade_out_length, fade_out_ok

FIXTURES = Path(__file__).parent / "fixtures"


def ember():
    lines = (FIXTURES / "fade-curves-ember.txt").read_text().splitlines()
    curves = {}
    for i, line in enumerate(lines):
        if line.startswith("=== frames="):
            _, count, title = line.split()
            samples = lines[i + 1].split()
            assert [int(s.split(":")[0]) for s in samples] == list(range(110, 180))
            curves[int(count.split("=")[1]), title == "title=True"] = [
                float(s.split("=")[1]) for s in samples
            ]
    return curves


@pytest.mark.parametrize("length,title", [(45, False), (45, True), (60, False)])
def test_calibration_tail(length, title):
    # The diagnostic begins at frame 110. Measure only the recorded ratios.
    ratios = ember()[length, title]
    limit = length / 30 + 0.2
    m = fade_metrics(ratios, maximum=limit)
    assert m["frames"] == length and m["onset"] + 110 == 180 - length
    assert m["midpoint_ratio"] == pytest.approx(0.49 if title else 0.38, abs=0.01)
    assert m["black_frames"] == {(45, False): 2, (45, True): 1, (60, False): 3}[length, title]
    # Also exercise the verdict with the recorded ratios on a known picture.
    assert fade_out_ok(measure(ratios, limit), length / 30)


def test_gui_edit():
    folder = FIXTURES / "weekly-18"
    manifest = json.loads(next(folder.glob("*-frames.json")).read_bytes())
    assert manifest["format"] == "gray8" and manifest["fps"] == 30
    size = math.prod(manifest["size"])

    def read(name):
        info = manifest[name]
        data = (folder / info["file"]).read_bytes()
        assert len(data) == info["frames"] * size
        return [data[i : i + size] for i in range(0, len(data), size)]

    export, source, reference = map(read, ("export", "source", "reference"))
    start, _ = best_offset(export[:90], source[: len(source) - len(export) + 90])
    assert start == 0
    m = fade_out_length(export, reference[start:], 6, maximum=1.7)
    assert m["baseline"] == pytest.approx(0.999558, abs=1e-6)
    assert m["steady_spread"] == pytest.approx(0.000297, abs=1e-6)
    assert m["onset"] == 135 and m["frames"] == 45 and fade_out_ok(m, 1.5)


@pytest.fixture(scope="module", params=["toe", "linear"])
def model(request):
    # Fit a piecewise linear curve to normalized phase. At each knot
    # the least-squares level is the mean of all renders of this shape.
    phase = np.linspace(0, 1, 33)
    samples = []
    for (length, title), ratios in ember().items():
        if title == (request.param == "linear"):
            fade = np.array(ratios[-length:]) / ratios[-length]
            samples.append(np.interp(phase, np.linspace(0, 1, length), fade))
    levels = np.mean(samples, axis=0)

    def render(length, n=180):
        values = np.ones(n)
        values[-length:] = np.interp(np.linspace(0, 1, length), phase, levels)
        return values

    return render


def measure(values, limit=1.7):
    # Non-flat reference. Distribute rounding across pixels to keep the
    # brightness resolution well below even a 3 s fade's first step.
    def frame(value):
        total = round(10000 * value)
        contrast = round(40 * value)
        return bytes(total // 100 + (i < total % 100) + (-1) ** i * contrast for i in range(100))

    return fade_out_length(
        [frame(v) for v in values], [frame(1)] * len(values), len(values) / 30, maximum=limit
    )


@pytest.mark.parametrize("seconds,tolerance", [(1.5, 0.2), (2, 0.2), (3, 0.3)])
@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("side", [-1, 1])
def test_fitted_boundaries(model, seconds, tolerance, offset, side):
    length = round(30 * (seconds + side * tolerance)) + side * offset
    m = measure(model(length, 300), seconds + tolerance)
    assert m["frames"] == length
    assert fade_out_ok(m, seconds, tolerance) == (offset <= 0), m


@pytest.mark.parametrize("length", [45, 60, 90])
@pytest.mark.parametrize("outlier", [0.987, 1.012])
def test_noisy_prefix(model, length, outlier):
    values = model(length)
    prefix = len(values) - length + 1
    values[:prefix] += np.where(np.arange(prefix) % 2, -0.006, 0.006)
    values[50] = outlier
    seconds = length / 30
    m = measure(values, seconds + 0.2)
    assert m["frames"] == length and fade_out_ok(m, seconds), m


@pytest.mark.parametrize(
    "edit", ["short", "long", "shoulder", "early_start", "cut", "gray", "early_end", "rise", "gain", "loss"]
)
def test_reject(model, edit):
    values = model({"short": 38, "long": 52, "shoulder": 35, "early_end": 35}.get(edit, 45))
    if edit == "shoulder":
        values[135:145] = 0.984
    elif edit == "early_start":
        values[120:135] = np.linspace(1, 0.986, 15)
    elif edit == "cut":
        values[:-1] = 0.06 + 0.94 * values[:-1]
    elif edit == "gray":
        values = 0.025 + 0.975 * values
    elif edit == "early_end":
        # A 35-frame fade that finishes ten frames before the clip ends: the
        # measured span is 45 frames, but most of its tail is flat black.
        values = np.r_[values[10:], np.zeros(10)]
    elif edit == "rise":
        values[164] += 0.04
    elif edit in {"gain", "loss"}:
        values *= 1.02 if edit == "gain" else 0.98
    assert not fade_out_ok(measure(values), 1.5)


def weekly_curves():
    """Melt renders of all three weekly clips in Shotcut 26.11.15."""
    lines = (FIXTURES / "fade-curves-weekly.txt").read_text().splitlines()
    curves = {}
    for header, samples in zip(lines[::2], lines[1::2], strict=True):
        clip, length, variant = header.removeprefix("=== ").split("-")
        values = samples.split()
        assert [int(v.split(":")[0]) for v in values] == list(range(80, 180))
        curves[clip, int(length), variant] = [float(v.split(":")[1]) for v in values]
    return curves


@pytest.mark.parametrize("key", sorted(weekly_curves()))
def test_weekly_clip_curves(key):
    # Darker clips (undertow, iris) reach black a few frames sooner than ember.
    clip, length, variant = key
    # The dump starts at frame 80. Restore the 180-frame export with a steady
    # prefix, so a 3 s fade still has frames before its longest allowed span.
    ratios = [1.0] * 80 + weekly_curves()[key]
    seconds = length / 30
    tolerance = 0.3 if seconds >= 3 else 0.2
    m = fade_metrics(ratios, maximum=seconds + tolerance)
    assert m["frames"] == length and m["onset"] == 180 - length
    assert 2 <= m["black_frames"] <= 8 and m["black_entry_steps"] <= 0.5
    assert fade_out_ok(measure(ratios, seconds + tolerance), seconds, tolerance), m


def planes(clip, kind):
    # Attempt 19's first 180 reference frames match the melt renders of the three weekly clips in
    # Shotcut 26.11.15 byte for byte.
    # Pair each GUI export with the shortest valid title-first melt render.
    path = FIXTURES / "weekly-19" / f"{clip}-{kind}.gray.gz"
    return np.frombuffer(gzip.decompress(path.read_bytes()), dtype=np.uint8).reshape(180, 96 * 36)


@pytest.fixture(scope="module", params=["ember", "undertow", "iris"])
def reference(request):
    return planes(request.param, "reference")


@pytest.mark.parametrize("clip", ["ember", "undertow", "iris"])
@pytest.mark.parametrize("kind,length", [("linear", 45), ("toe", 39)])
def test_real_planes(clip, kind, length):
    m = fade_out_length(
        list(map(bytes, planes(clip, kind))), list(map(bytes, planes(clip, "reference"))), 6, maximum=1.7
    )
    assert m["frames"] == length and fade_out_ok(m, 1.5), m
    assert m["near_black_frames"] == (2 if kind == "linear" else 5)


def quantized(values, reference):
    frames = np.rint(reference * values[:, None]).clip(0, 255).astype(np.uint8)
    return fade_out_length(list(map(bytes, frames)), list(map(bytes, reference)), 6, maximum=1.7)


@pytest.mark.parametrize("length", [38, 39, 45, 51, 52])
def test_quantized_boundaries(model, reference, length):
    values = model(length)
    m = quantized(values, reference)
    assert m["frames"] == length and fade_out_ok(m, 1.5) == (39 <= length <= 51), m


@pytest.mark.parametrize("length", [39, 45, 51])
def test_noisy_ramp_and_onset(model, reference, length):
    values = model(length) + np.random.default_rng(length).normal(0, 0.0015, 180)
    values[-length - 2 : -length + 1] = [0.9975, 0.9975, 0.995]
    m = quantized(np.maximum(values, 0), reference)
    assert m["frames"] == length and fade_out_ok(m, 1.5), m


@pytest.mark.parametrize("mean", [30, 60])
def test_dim_toe(model, mean):
    reference = np.rint(planes("undertow", "reference") * (mean / 90)).astype(np.uint8)
    m = quantized(model(45), reference)
    assert m["frames"] == 45 and fade_out_ok(m, 1.5), m


@pytest.mark.parametrize("case", ["residual", "faint_last", "one_percent", "shelf", "five", "six", "cliff"])
def test_toe_counterexamples(model, reference, case):
    if case == "shelf":
        values = np.r_[0.09 + 0.91 * model(35, 167), [0.09] * 10, 0.06, 0.03, 0]
    elif case in {"five", "six", "cliff"}:
        length, end, tail = {
            "five": (45, 0.05, [0]),
            "six": (39, 0.06, [0]),
            "cliff": (45, 0.10, [0.05, 0]),
        }[case]
        values = np.r_[end + (1 - end) * model(length - len(tail), 180 - len(tail)), tail]
    else:
        length = 38 if case == "one_percent" else 35
        tail = [0] * 9 + [0.001] if case == "faint_last" else [0.01 if length == 38 else 0.001] * 10
        values = np.r_[model(length, 170), tail]
    # Test the precise residual as well as its gray8 rounding (which can be zero).
    for m in (measure(values), quantized(values, reference)):
        assert not fade_out_ok(m, 1.5), m


@pytest.mark.parametrize("ramp,level,tail", [
    (35, 0.013, [0.013] * 10),
    (35, 0.015, [0.015] * 10),
    (36, 0.015, [0.015] * 9),
    (37, 0.015, [0.015] * 8),
    (38, 0.015, [0.015] * 10),
    (43, 0.055, [0.005] * 3),
    (37, 0.06, [0.002] * 3),
])
def test_low_shelf_or_cut(ramp, level, tail, reference):
    values = np.r_[np.ones(180 - ramp - len(tail)), np.linspace(1, level, ramp), tail]
    for measured in (measure(values), quantized(values, reference)):
        assert not fade_out_ok(measured, 1.5), measured


@pytest.mark.parametrize("model", ["linear"], indirect=True)
@pytest.mark.parametrize("mean", [15, 16, 17, 18, 19, 20])
def test_dim_linear(model, mean):
    ref = np.rint(planes("undertow", "reference") * (mean / 90)).astype(np.uint8)
    values = model(45)
    m = quantized(values, ref)
    assert fade_out_ok(m, 1.5), m
    assert not fade_out_ok(m | dict(black_frames=3, black_entry_steps=1.0), 1.5)


@pytest.mark.parametrize("mean,length", [(15, 45), (15, 51), (22, 51), (23, 51), (24, 51)])
def test_half_gray_step(model, mean, length, reference):
    dim = np.rint(reference * (mean / reference[-1].mean())).astype(np.uint8)
    m = quantized(model(length), dim)
    # A dim first interval can still round to the full reference.
    assert length - 1 <= m["frames"] <= length and fade_out_ok(m, 1.5), m
    assert not fade_out_ok(m | dict(black_frames=3, black_entry_steps=1.0), 1.5)


@pytest.mark.parametrize("level", [0.015, 0.021])
def test_two_frame_toe_shelf(level, reference):
    values = np.r_[np.ones(141), np.linspace(1, level, 37), level, level]
    for measured in (measure(values), quantized(values, reference)):
        assert measured["frames"] == 39 and not fade_out_ok(measured, 1.5), measured

@pytest.mark.parametrize("model", ["linear"], indirect=True)
@pytest.mark.parametrize("level,black", [(0.04, 1), (0.03, 2)])
def test_dim_final_cut(model, reference, level, black):
    dim = np.rint(reference * (16 / reference[-1].mean())).astype(np.uint8)
    ramp = model(45 - black, 180 - black)
    values = np.r_[level + (1 - level) * ramp, np.zeros(black)]
    assert not fade_out_ok(quantized(values, dim), 1.5)
