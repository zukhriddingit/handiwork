"""Round 30, H2 (Gemini r29 block 2): `Run.effect_look`, the look a drag's effect check judges,
with the visual clock on (`VISUAL_SETTLE_S > 0`; the client fixture turns it off).

A scripted daemon answers each look by the time it is taken on a virtual clock: the ACK is at
t = 0, each look takes `LATENCY` s, and `asyncio.sleep` advances the clock. What a look shows is
a mark the judge reads: "pass" readings are no mismatch, any other is one."""

import asyncio
from types import SimpleNamespace

import pytest

from handiwork_core import runner
from handiwork_core.runner import HYBRID, Run

LATENCY = 0.12  # attempt 32's looks: about 0.12 s each with their judgement
FRAME = dict(x=0, y=30, w=1024, h=680)


def look(mark, *, complete=True, image=True):
    nodes = [dict(idx=0, role="AXWindow", title="Shotcut", frame=FRAME)]
    return dict(
        bundle_id="org.shotcut.Shotcut", app_name="Shotcut", window_title="Shotcut", window_frame=FRAME,
        window_image_size=dict(w=1024, h=680), window_b64=f"img-{mark}" if image else None,
        ax_tree_json=dict(nodes=nodes, truncated=not complete), mark=mark,
    )


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


class Daemon:
    """Answers a look with `script(t)`, t the time the look is taken."""

    def __init__(self, clock, script):
        self.clock, self.script, self.taken = clock, script, []
        self.hello = dict(daemon_version="1")
        self.aborted = {}
        self.latest_tree = None

    async def observe(self, include):
        self.clock.now += LATENCY
        self.taken.append(round(self.clock.now, 3))
        return self.script(self.clock.now)


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    real_sleep = asyncio.sleep

    async def sleep(seconds, *args, **kwargs):
        clock.now += max(0.0, seconds)
        await real_sleep(0)

    monkeypatch.setattr(runner, "VISUAL_SETTLE_S", 2.5)
    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=clock.monotonic, time=lambda: 0.0))
    monkeypatch.setattr(runner.asyncio, "sleep", sleep)
    return clock


def run_on(clock, script):
    run = Run(dict(arm=HYBRID, task_id="weekly"), Daemon(clock, script), None, None)
    run.redraw_until = runner.DRAG_REDRAW_S  # the ACK at t = 0 set the drag's redraw deadline
    return run


def judge(obs):
    return (None if obs["mark"].startswith("pass") else dict(key=obs["mark"])), obs["mark"]


async def test_never_samples_at_the_ack(clock):
    """The first look waits one sampling interval (round 29 took it at the ACK)."""
    run = run_on(clock, lambda t: look("pass"))
    await run.effect_look(judge)
    assert run.session.taken[0] >= runner.VISUAL_SAMPLE_S + LATENCY - 1e-9


async def test_steady_pass_needs_three_reads_over_the_span(clock):
    """A pass before the redraw deadline: three complete, equal readings spanning 0.8 s. The look
    is left not fresh, so a step that needs the picture still waits for the redraw (the handoff)."""
    run = run_on(clock, lambda t: look("pass"))
    verdict, looks, settled = await run.effect_look(judge)
    assert (verdict, looks, settled) == (None, 3, False)
    taken = run.session.taken
    assert taken[-1] - taken[0] >= runner.EFFECT_STEADY_S
    assert run.fresh is False
    # The added latency per drag: about 1.32 s after the ACK, against 0.51 s for round 29's two
    # looks (the first at the ACK) with the same daemon. v0.1.7: the third look is asked for once
    # the span of screen time is due (the first look's arrival plus EFFECT_STEADY_S), not 1.23 s.
    assert clock.now == pytest.approx(
        runner.VISUAL_SAMPLE_S + LATENCY + runner.EFFECT_STEADY_S + runner.EFFECT_SPAN_SLACK_S + LATENCY
    )
    assert 1.2 < clock.now < 1.35


async def test_stable_reads_after_the_deadline_stay_fresh(clock):
    run = run_on(clock, lambda t: look("pass"))
    run.redraw_until = 0.0
    assert await run.effect_look(judge) == (None, runner.EFFECT_STEADY_READS, True)
    assert run.fresh is True


@pytest.mark.parametrize("deadline", [0.0, 0.75])
async def test_deadline_cannot_skip_a_late_change(clock, deadline):
    run = run_on(clock, lambda t: look("pass" if t < 0.95 else "trimmed"))
    run.redraw_until = deadline
    verdict, looks, settled = await run.effect_look(judge)
    assert verdict == dict(key="trimmed") and settled and looks >= 3


async def test_occluded_ends_do_not_establish_a_pass(clock):
    run = run_on(clock, lambda t: look("hidden" if t < 1.4 else "untrimmed"))

    def measure(obs):
        return (None, None) if obs["mark"] == "hidden" else judge(obs)

    verdict, looks, settled = await run.effect_look(measure)
    assert verdict == dict(key="untrimmed") and settled and looks > 3


@pytest.mark.parametrize("bad", [dict(complete=False), dict(image=False)], ids=["incomplete", "imageless"])
async def test_incomplete_or_imageless_reads_never_count(clock, bad):
    """Round 29 passed on two equal readings of incomplete trees or imageless frames (the item's
    ends dropped, the AX values missing). They are no reading: every early look is one of them, so
    the settled look decides, and there the wrong edit shows."""
    run = run_on(clock, lambda t: look("pass", **bad) if t < runner.DRAG_REDRAW_S else look("trimmed"))
    verdict, looks, settled = await run.effect_look(judge)
    assert verdict == dict(key="trimmed") and settled
    assert looks > runner.EFFECT_READS and run.session.taken[-1] >= runner.DRAG_REDRAW_S


async def test_a_reading_run_restarts_after_an_incomplete_look(clock):
    """Two equal readings around an incomplete look are not three in a row."""
    marks = iter(["pass", None, "pass", "pass", "pass", "pass"])

    def script(t):
        mark = next(marks)
        return look("pass", complete=False) if mark is None else look(mark)

    run = run_on(clock, script)
    verdict, looks, settled = await run.effect_look(judge)
    assert (verdict, settled) == (None, False) and looks == 5


async def test_unmeasurable_settled_look_stops(clock):
    """When even the settled look has no complete tree and image, nothing was measured: no pass."""
    run = run_on(clock, lambda t: look("pass", complete=False))
    verdict, _, settled = await run.effect_look(judge)
    assert verdict and verdict["key"] == "look" and settled


async def test_delayed_mismatch_on_a_drag_learned_without_change(clock):
    """A fade drag learns no change (`learned["changed"] == {}`), so every pre-commit look passes.
    A wrong edit that paints 0.7 s after the ACK passed round 29 (looks at 0.12 and 0.51 s); now
    it is seen before any pass and the settled look stops the run."""
    run = run_on(clock, lambda t: look("pass") if t < 0.7 else look("trimmed"))
    verdict, _, settled = await run.effect_look(judge)
    assert verdict == dict(key="trimmed") and settled


async def test_staggered_update_does_not_pass_early(clock):
    """A drag learned with a change: the changed value paints first (the look passes), the value
    learned unchanged paints 1.0 s after the ACK. Round 29 passed at 0.90 s."""

    def script(t):
        return look("pending") if t < 0.3 else look("pass") if t < 1.0 else look("unchanged-key")

    run = run_on(clock, script)
    verdict, _, settled = await run.effect_look(judge)
    assert verdict == dict(key="unchanged-key") and settled


async def test_unsettled_mismatch_falls_back_to_the_settled_look(clock):
    """A mismatch before the redraw is judged again on the settled look: a late redraw that fixes
    it passes there (no false stop), and one that does not still stops."""
    run = run_on(clock, lambda t: look("blank-thumbnail") if t < 2.0 else look("pass"))
    verdict, looks, settled = await run.effect_look(judge)
    assert verdict is None and settled and looks == runner.EFFECT_STEADY_READS + 1
    assert run.session.taken[-1] >= runner.DRAG_REDRAW_S
    stays = run_on(clock, lambda t: look("trimmed"))
    clock.now = 0.0
    verdict, _, settled = await stays.effect_look(judge)
    assert verdict == dict(key="trimmed") and settled


async def test_sim_daemon_takes_the_settled_look(clock):
    """The in-memory simulation applies updates between captures: one settled look decides."""
    run = run_on(clock, lambda t: look("pass"))
    run.session.hello = dict(daemon_version="sim-1")
    assert await run.effect_look(judge) == (None, 1, True)


class StaggeredDaemon(Daemon):
    """Each look is captured `capture` s after it is asked for and arrives `back` s after it is
    asked for, per look in order, then at the usual latency: what a look shows is the screen at its
    capture time, which the core never learns."""

    def __init__(self, clock, script, latencies):
        super().__init__(clock, script)
        self.latencies, self.captured = list(latencies), []

    async def observe(self, include):
        capture, back = self.latencies.pop(0) if self.latencies else (LATENCY / 2, LATENCY)
        asked = self.clock.now
        self.captured.append(round(asked + capture, 3))
        shown = self.script(asked + capture)
        self.clock.now = asked + back
        self.taken.append(round(self.clock.now, 3))
        return shown


# v0.1.7: read 1 captured late (slow), read 2 fast, read 3 captured at once but arriving late.
# Their arrivals span 0.92 s; the screens they show span 0.45 s.
VARIABLE = [(0.40, 0.42), (0.02, 0.05), (0.01, 0.50)]


async def test_late_arrivals_cannot_stretch_the_steady_span(clock):
    """v0.1.6 measured the span between arrivals and passed at the third read, 0.45 s of screen time
    after the first. Now the three equal readings must span EFFECT_STEADY_S of screen time: from the
    latest the first could have been captured (its arrival) to the earliest the last could (its
    request)."""
    run = run_on(clock, lambda t: look("pass"))
    run.session = StaggeredDaemon(clock, lambda t: look("pass"), VARIABLE)
    verdict, looks, settled = await run.effect_look(judge)
    assert verdict is None and not settled
    captured = run.session.captured
    assert captured[-1] - captured[-looks] >= runner.EFFECT_STEADY_S


async def test_late_arrivals_cannot_hide_a_late_change(clock):
    """The same reads, and the wrong edit paints 1.3 s after the ACK: v0.1.6 passed before it."""
    script = lambda t: look("pass" if t < 1.3 else "trimmed")  # noqa: E731
    run = run_on(clock, script)
    run.session = StaggeredDaemon(clock, script, VARIABLE)
    verdict, _, settled = await run.effect_look(judge)
    assert verdict == dict(key="trimmed") and settled


async def test_typical_latency_still_passes_in_three_reads(clock):
    """At the usual ~120 ms per look, wherever in it the capture falls, three reads still pass."""
    for capture in (0.0, LATENCY / 2, LATENCY):
        clock.now = 0.0
        run = run_on(clock, lambda t: look("pass"))
        run.session = StaggeredDaemon(clock, lambda t: look("pass"), [(capture, LATENCY)] * 3)
        verdict, looks, settled = await run.effect_look(judge)
        assert (verdict, looks, settled) == (None, runner.EFFECT_STEADY_READS, False)
        assert run.session.captured[-1] - run.session.captured[0] >= runner.EFFECT_STEADY_S
        assert clock.now < 1.4
