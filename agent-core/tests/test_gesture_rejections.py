"""hw-weekly-8 s7 and s16. Collect better evidence before approval, never retry after it."""

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image
from test_drag_landing import capture
from test_gesture_captures import changed_patch
from test_trim_landing import run_with
from test_weekly_reveal import looks as reveal_looks  # noqa: F401

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.hover_reveal import hover_reveal
from handiwork_core.grounding.hybrid_grounder import Target, center, decode_image


def trim(index):
    # Calls 7 and 8, crop (390, 644, 480, 708) at 1.25 pixels per point.
    with Image.open(Path(__file__).parent / "fixtures" / f"weekly-trim-{index}.png") as image:
        return capture(image) | dict(
            bundle_id="example",
            window_frame=dict(x=312, y=545.2, w=72, h=51.2),
            ax_tree_json=dict(nodes=[dict(role="AXWindow", idx=0, parent=-1)]),
        )


def drag(obs):
    point = Target(358.69696, 575.632, drop=Target(333.14816, 575.632))
    return Trace(dict(action="drag", step_id="s7", label="omit this"), obs, point)


async def test_delayed_thumbnail_across_stable_pairs(monkeypatch):
    early, painted = trim(7), trim(8)
    assert runner.gesture_change(early, painted, drag(early).target) == "grip.pixel_patch"
    assert runner.DRAG_REDRAW_S > 2.9
    monkeypatch.setattr(runner, "VISUAL_SAMPLE_S", 0.005)
    monkeypatch.setattr(runner, "VISUAL_SETTLE_S", 0.02)
    deadline = runner.time.monotonic() + 0.05

    async def observe(include):
        return early if runner.time.monotonic() < deadline else painted

    run = run_with(early, observe)
    run.redraw_until = deadline
    await run.settle_visual(["window", "ax_tree"])
    assert run.obs["window_b64"] == painted["window_b64"]
    await run.capture_gesture_start(drag(run.obs))


async def test_dump_exact_window_patches_only_on_rejection(monkeypatch, tmp_path):
    early, painted = trim(7), trim(8)
    fresh = painted | dict(crop_b64="omit this", window_title=None)
    run = run_with(early, AsyncMock(return_value=fresh))
    folder = tmp_path / "evidence"
    monkeypatch.delenv("HANDIWORK_OBS_DUMP_DIR", raising=False)
    with pytest.raises(CoreError, match="GESTURE_CHANGED"):
        await run.capture_gesture_start(drag(early))
    assert not folder.exists()
    monkeypatch.setenv("HANDIWORK_OBS_DUMP_DIR", str(folder))
    await run.capture_gesture_start(drag(painted))
    assert not folder.exists()
    with pytest.raises(CoreError, match="GESTURE_CHANGED"):
        await run.capture_gesture_start(drag(early))
    (record,) = folder.glob("*.json")
    assert "omit this" not in record.read_text()
    data = json.loads(record.read_text())
    assert (data["step_id"], data["reason"]) == ("s7", "grip.pixel_patch")
    for name, obs in (("approved", early), ("fresh", painted)):
        part = data[name]
        with Image.open(folder / part["file"]) as image:
            window = decode_image(obs["window_b64"])
            assert image.size < window.size
            assert image.tobytes() == window.crop(part["crop_px"]).tobytes()
            assert part["bounds_px"] == pytest.approx(
                runner.gesture_bounds(drag(obs).target, window, obs["window_frame"])
            )
    # An unwritable destination must not turn a refusal into another outcome.
    monkeypatch.setenv("HANDIWORK_OBS_DUMP_DIR", str(record))
    with pytest.raises(CoreError, match="GESTURE_CHANGED"):
        await run.capture_gesture_start(drag(early))


async def test_matching_pair_does_not_end_hover_sampling_early(request, monkeypatch, tmp_path):
    # The run-8 rejected frame was not saved. Use the two real run-7 phases
    # to simulate repeated small rims followed by a larger one.
    before, small, large = request.getfixturevalue("reveal_looks")
    pointer = Target(340.7872, 532.384)
    hover = Trace(dict(action="hover"), before, pointer)
    box = hover_reveal(before, small, pointer).boxes[-1]
    grip = Target(*center(box), reveal_box=box)
    samples = iter([small, large, small, small, large])
    monkeypatch.setattr(runner, "VISUAL_SAMPLE_S", 0.30)
    monkeypatch.setattr(runner, "VISUAL_SETTLE_S", 2)
    run = run_with(small, AsyncMock(side_effect=lambda include: next(samples)))
    run.hover_samples = hover, runner.deque(maxlen=6)
    await run.settle_visual(["window"])
    assert len(run.hover_samples[1]) == 4
    entry = Trace(dict(action="drag", step_id="s16"), run.obs, grip)
    await run.capture_gesture_start(entry, run.hover_samples)
    monkeypatch.setenv("HANDIWORK_OBS_DUMP_DIR", str(tmp_path))
    run.session.observe = AsyncMock(return_value=changed_patch(large, (415, 620, 433, 636)))
    with pytest.raises(CoreError, match="GESTURE_CHANGED"):
        await run.capture_gesture_start(Trace(entry.action, small, grip), run.hover_samples)
    (record,) = tmp_path.glob("*.json")
    data = json.loads(record.read_text())
    assert data["hover_samples"] == 4 and data["hover_failure"] == "core_changed"


@pytest.mark.parametrize("step", ["s33", "s34"])
def test_weekly_18_pulsing_grip(step):
    folder = Path(__file__).parent / "fixtures/weekly-18"
    records = [json.loads(path.read_text()) for path in folder.glob("gesture-*.json")]
    record = next(item for item in records if item["step_id"] == step)
    part = record["approved"]
    left, top, _, _ = part["crop_px"]

    def view(key):
        # Restore the exact window origin and pixel grid for sub-point ray sampling.
        window = Image.new("RGB", (1280, 850))
        with Image.open(folder / record[key]["file"]) as image:
            window.paste(image, (left, top))
        return capture(window) | dict(
            window_frame=part["frame"], ax_tree_json=dict(nodes=[dict(role="AXWindow", idx=0, parent=-1)])
        )

    approved, fresh = view("approved"), view("fresh")
    x, y = record["point"]
    x0, y0, x1, y1 = part["bounds_px"]
    box = dict(x=x0 * 0.8, y=30 + y0 * 0.8, w=(x1 - x0) * 0.8, h=(y1 - y0) * 0.8)
    grip = Target(x, y, reveal_box=box, drop=Target(x - 15, y))
    hover = Trace(dict(action="hover"), approved, Target(327.6, 532.8))
    phases = hover, [approved]

    def compare(after):
        return runner.gesture_change(
            approved, after, grip, hover_samples=phases, to_offset=dict(dx=-15, dy=0)
        )

    # s33 aimed below the center, on pixels replaced by the contracting rim.
    assert compare(fresh) == ("grip.pixel_patch" if step == "s33" else None)
    assert compare(changed_patch(fresh, (left + 19, top + 19, left + 30, top + 28))) == "grip.pixel_patch"
    assert compare(changed_patch(fresh, (left + 5, top + 5, left + 12, top + 14))) == "grip.pixel_patch"


def test_dwell_ignores_distant_paint_and_local_noise(request):
    before, small, _ = request.getfixturevalue("reveal_looks")
    entry = Trace(dict(action="hover"), before, Target(340.7872, 532.384))
    assert not runner.hover_changed(entry, changed_patch(before, (250, 300, 280, 370)))
    noisy = decode_image(before["window_b64"]).point(lambda value: min(value + 1, 255))
    assert not runner.hover_changed(entry, before | {"window_b64": capture(noisy)["window_b64"]})
    assert runner.hover_changed(entry, small)
