"""hw-weekly-7 s12, the same stationary pointer in the first and retry prompts."""

from pathlib import Path

import pytest
from PIL import Image
from test_drag_landing import capture
from test_gesture_captures import changed_patch
from test_runner_gate import pure_run
from test_typed_keys import Recording

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace
from handiwork_core.grounding.hover_reveal import hover_reveal
from handiwork_core.grounding.hybrid_grounder import Target, center, move_for


@pytest.fixture(scope="module")
def looks():
    # Lossless crops (334, 550, 514, 702) from model calls 11, 12 and 13.
    views = []
    with Image.open(Path(__file__).parent / "fixtures" / "weekly-reveal.webp") as sheet:
        for i in range(3):
            image = Image.new("RGB", (1280, 850))
            image.paste(sheet.crop((0, 152 * i, 180, 152 * (i + 1))), (334, 550))
            views.append(
                capture(image)
                | dict(
                    bundle_id="example",
                    window_frame=dict(x=0, y=30, w=1024, h=680),
                    ax_tree_json=dict(nodes=[dict(role="AXWindow", idx=0, parent=-1)]),
                )
            )
    return views


async def test_pulsing_handle_accepts_only_a_phase_seen_during_this_hover(looks, monkeypatch):
    before, small, grown = looks
    pointer = Target(340.7872, 532.384)
    box = hover_reveal(before, small, pointer).boxes[-1]
    assert (box["w"], box["h"]) == pytest.approx((15.2, 12.8))
    grip = Target(*center(box), reveal_box=box)
    # Round 28 (attempt 30 s13): a ring the hover revealed is checked by fitting it, so another
    # pulse phase of the same ring in place passes even with no sampled phase.
    assert runner.gesture_change(small, grown, grip) is None

    large = hover_reveal(before, grown, pointer).boxes[-1]
    assert (large["w"], large["h"]) == pytest.approx((19.2, 16.8))
    # The recording shows the ring cycling while the cursor stays still.
    # Replay the two captured phases during settling and again at dispatch.
    samples = iter([before, grown, small, small, grown])

    class Session(Recording):
        hello = dict(screens=[dict(frame=before["window_frame"])])

        async def observe(self, include):
            return next(samples)

    monkeypatch.setattr(runner, "VISUAL_SETTLE_S", 1)
    monkeypatch.setattr(runner, "VISUAL_SAMPLE_S", 0)
    run = pure_run(Session())
    run.bundle = before["bundle_id"]
    run.observe(before)
    run.result = dict(run_id="test", steps=[])
    hover = dict(step_id="s11", action="hover")
    entry = Trace(hover, before, pointer)
    await run.execute(move_for(hover, pointer, before, 11), "compiled", None, live_entry=entry)
    await run.refresh(["ax_tree", "window"])
    assert run.obs["window_b64"] == small["window_b64"]
    phases = run.hover_samples
    assert runner.gesture_change(small, grown, grip, hover_samples=(entry, [small])) is None
    assert runner.gesture_change(small, grown, grip, hover_samples=phases) is None
    assert runner.gesture_change(small, before, grip, hover_samples=phases) == "grip.pixel_patch"
    replaced = changed_patch(grown, (415, 620, 433, 636))
    assert runner.gesture_change(small, replaced, grip, hover_samples=phases) == "grip.pixel_patch"
    grip.drop = Target(307.2, 532.3976)
    changed_drop = changed_patch(grown, (380, 623, 389, 633))
    assert runner.gesture_change(small, changed_drop, grip, hover_samples=phases) == "drop.pixel_patch"
    move = move_for(dict(step_id="s12", action="drag"), grip, run.obs, 12)
    await run.execute(move, "compiled", None)
    assert run.hover_samples is None
    sent = [p for kind, p in run.session.sent if kind == "execute_step"]
    assert len(sent) == 2 and (sent[1]["x"], sent[1]["y"]) == center(box)
