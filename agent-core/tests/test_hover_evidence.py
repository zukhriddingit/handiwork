"""Pulsing marks remain local to one continuous hover in one view."""

from collections import deque
from unittest.mock import AsyncMock

import pytest
from test_runner_gate import pure_run
from test_typed_keys import Recording
from test_weekly_reveal import looks as looks

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace
from handiwork_core.compiler.skill_executor import SkillExecutor
from handiwork_core.grounding.hover_reveal import hover_reveal
from handiwork_core.grounding.hybrid_grounder import Target, center

POINTER = Target(340.7872, 532.384)
HOVER = dict(action="hover", step_id="s1")
DIALOG = dict(ax_tree_json=dict(nodes=[dict(role="AXSheet", title="Save")]))


@pytest.mark.parametrize(
    "change",
    [
        dict(window_title="Other"),
        dict(page_origin="https://example.org"),
        dict(window_number=91),
        dict(window_frame=dict(x=1, y=30, w=1024, h=680)),
        dict(window_image_size=dict(w=640, h=425)),
        DIALOG,
    ],
)
def test_a_round_trip_cannot_restore_hover_evidence(looks, change):
    before, small, large = looks
    run = pure_run(Recording())
    run.bundle = before["bundle_id"]
    entry = Trace(HOVER, before, POINTER)
    run.hover_samples = entry, deque([large])
    run.observe(small)
    assert run.hover_samples
    run.observe(small | change)
    run.observe(small)
    assert run.hover_samples is None


@pytest.mark.parametrize("change", [dict(window_title="Other"), dict(page_origin="other"), DIALOG])
def test_phase_matching_rechecks_both_baseline_and_sample(looks, change, monkeypatch):
    before, small, large = looks
    box = hover_reveal(before, small, POINTER).boxes[-1]
    grip = Target(*center(box), reveal_box=box)
    # Round 28: the ring fit alone accepts another phase of the revealed ring in place.
    assert runner.gesture_change(small, large, grip) is None
    # The sampled-phase path is still checked on its own.
    monkeypatch.setattr(runner, "revealed_ring_holds", lambda *a: False)

    def compare(baseline, sample):
        phases = Trace(HOVER, baseline, POINTER), [sample]
        return runner.gesture_change(small, large, grip, hover_samples=phases)

    assert compare(before, large) is None
    assert compare(before | change, large) == "grip.pixel_patch"
    assert compare(before, large | change) == "grip.pixel_patch"


async def test_replay_redwell_collects_its_own_samples(looks, monkeypatch):
    before, small, large = looks
    run = pure_run(Recording())
    run.options["allow_heal"] = False
    run.session.hello = dict(screens=[dict(frame=before["window_frame"])])
    run.session.observe = AsyncMock(side_effect=[before, large, small, small])
    run.bundle = before["bundle_id"]
    run.observe(before)
    run.result = dict(run_id="test", steps=[])
    run.settle_tree = AsyncMock()
    monkeypatch.setattr(runner, "VISUAL_SETTLE_S", 2)
    monkeypatch.setattr(runner, "VISUAL_SAMPLE_S", 0)
    executor = SkillExecutor(run, {}, {}, "test")
    entry = Trace(HOVER, before, POINTER)
    executor.hover_reference = before, entry
    step = dict(action="click", step_id="s2", relative_window_xy=[POINTER.x / 1024, (POINTER.y - 30) / 680])
    grip = await executor.revealed_target(step, {"start": (15.2, 12.8)}, ["relative_xy"], 2)
    assert grip and grip.reveal_box
    hover, samples = run.hover_samples
    assert hover.action["step_id"] == "s1_redwell" and large in samples
    assert runner.gesture_change(small, large, grip, hover_samples=run.hover_samples) is None
