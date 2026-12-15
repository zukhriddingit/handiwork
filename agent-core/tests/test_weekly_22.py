"""Attempt 22 version 1, all 36 learning answers and model looks, the
rejected step's two dispatch crops, and each replay's only saved look.
Window JPEGs and AX are original. Omit cursor crops and capture IDs.
"""

import gzip
import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image, ImageDraw
from test_weekly_11 import encode
from test_weekly_14 import translate
from test_weekly_21 import Sequence, reconstruction
from test_weekly_replay import SIGNALS, executor

from handiwork_core import runner
from handiwork_core.compiler import skill_executor
from handiwork_core.compiler.skill_compiler import Trace, compress, learn_correction
from handiwork_core.grounding import gesture_structure, hover_reveal
from handiwork_core.grounding.drag_landing import measure_landing
from handiwork_core.grounding.gesture_structure import (
    fits_ring,
    pulse_ring,
    ring,
    ring_at,
    ring_limits,
    verified_regrip,
)
from handiwork_core.grounding.hybrid_grounder import (
    Target,
    center,
    decode_image,
    global_point,
    model_target,
    nodes,
)


@pytest.fixture(scope="module")
def archive():
    with gzip.open(Path(__file__).parent / "fixtures/weekly-22.json.gz") as f:
        return json.load(f)


def phase(view, tile):
    image = decode_image(view["window_b64"])
    image.paste(decode_image(tile), (372, 605))
    return encode(view, image)


def relearn(client, observation, archive, monkeypatch):
    original, context, answers, views, _, _ = archive
    # First look per action. s12 held a click, s14 lost its first preview.
    looks = views[:13] + [views[14]] + views[16:35]
    steps = [original["steps"][0], dict(action="drag", to_offset=dict(dx=-0.8192)), *original["steps"][1:]]
    steps = [s | dict(step_id=f"s{i}") for i, s in enumerate(steps, 1)]
    responses = iter(enumerate(answers))
    events = []

    class Learn(Sequence):
        def respond(self, ws, env):
            if env["type"] == "flight_path_preview" and self.stage == 13:
                self.looks[13] = views[15]
            super().respond(ws, env)

    async def recorded(run):
        i, answer = next(responses)
        if i in (12, 34):
            looks[daemon.stage] = views[i + 1]
        return runner.clean_action(answer)

    daemon = Learn(observation, looks, steps)
    with monkeypatch.context() as patch:
        patch.setattr(runner.Run, "model", recorded)
        patch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
        # These answers reacted to presses at the marks' diff-box centres.
        # Round 24 grips the rim centre instead, which would not have been held.
        patch.setattr(hover_reveal, "rim_centre", lambda obs, box: None)
        result = daemon.play(client, "EMBER")
    assert result["compiled"] and next(responses, None) is None
    assert any(n == "gesture_changed" and e["reason"] == "grip.pixel_patch" for n, e in events)
    skill, ctx, _ = client.portal.call(client.app.state.service.store.lookup, views[0]["bundle_id"], "weekly")
    assert ctx["defaults"] == context["defaults"]
    assert ctx["drag_corrections"] == {"s6": "s5"}
    assert ctx["ring_corrections"]["s13"]["landed_x"] == pytest.approx(326.14, abs=0.1)
    assert ctx["ring_corrections"]["s13"]["duration"] == 6
    assert len(skill["steps"]) == 31
    for old, step in zip(original["steps"], skill["steps"], strict=True):
        for field in ("step_id", "action", "depends_on", "label", "relative_window_xy", "to_offset"):
            assert old.get(field) == step.get(field)
    return skill, ctx


def reconstruct(views, heal, moved):
    # Reuse round 18's post-drop and trim captures. The later learning
    # screens are translated to the actual replay window. Keep the saved
    # final sheet in its own coordinate system.
    with gzip.open(Path(__file__).parent / "fixtures/weekly-21.json.gz") as f:
        post = json.load(f)[-1][int(moved)] | dict(window_number=heal["window_number"])
    looks = reconstruction(views[:10], post, moved)
    live = decode_image(heal["window_b64"])
    for i in [10, 11, 13, 15, *range(16, 35)]:
        view = views[i]
        if i == 15:
            looks.append(heal)
        elif view["window_frame"]["w"] != 1024:
            looks.append(view)
        else:
            obs = translate(view, heal)
            canvas = live.copy()
            canvas.paste(decode_image(view["window_b64"]))
            if i in (10, 11, 13):
                # Preserve the bounding strokes, ruler and stale Qt frames
                # from this episode, substituting the unsaved interior states.
                canvas = live.copy()
                tile = (219, 620, 432, 700)
                canvas.paste(decode_image(view["window_b64"]).crop(tile), tile)
                obs = heal
            looks.append(encode(obs | dict(window_image_size=heal["window_image_size"]), canvas))
    return looks


@pytest.mark.parametrize("index,episode", [(0, "UNDERTOW"), (1, "IRIS"), (2, "IRIS")])
@pytest.mark.parametrize("legacy", [True, False])
def test_full_replay(client, observation, archive, monkeypatch, index, episode, legacy):
    original, context, _, views, heals, _ = archive
    heal = heals[index]
    if legacy:
        skill, ctx = deepcopy((original, context))
        assert ctx["drag_corrections"]["s13"] == "s11"
        client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    else:
        skill, ctx = relearn(client, observation, archive, monkeypatch)
    looks = reconstruct(views, heal, bool(index))
    assert looks[12] is heal
    daemon = Sequence(observation, looks, skill["steps"])
    events = []
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    result = daemon.play(client, episode, skill_id=skill["skill_id"])
    assert result["telemetry"]["vlm_calls"] == result["telemetry"]["heals"] == 0
    assert not any(name == "replay_resolve_failed" for name, _ in events)
    drag = next(
        e["payload"]
        for e in daemon.messages
        if e["type"] == "execute_step" and e["payload"]["step_id"] == "s13"
    )
    assert drag["x"] == pytest.approx(heal["window_frame"]["x"] + 321.536)


@pytest.fixture
def correction(archive):
    _, ctx, answers, views, _, pair = archive
    source = ctx["media_edges"]["s10"]
    grip = Target(337.6, 533.6, drop=Target(307.2, 533.2))
    landing = measure_landing(views[11], views[13], grip, for_verification=True)
    assert landing.estimated_grip is None
    hover = model_target(answers[13], views[13])
    before, fresh = (phase(views[14], pair[k]) for k in ("approved", "fresh"))
    point = 321.536, 531.84
    learned = dict(duration=6, landed_x=326.14, diameter=12)
    args = (source, landing, hover, views[13], before, point, learned)
    proof, box = verified_regrip(*args)
    target = Target(*point, ring_grip=True, reveal_box=box, media_edge=proof, drop=Target(289.792, 531.84))
    return args, target, fresh


def test_saved_phase_change(correction):
    args, target, fresh = correction
    before = args[4]
    assert target.reveal_box["w"] == 17
    assert verified_regrip(*args[:4], fresh, *args[5:])[1]["w"] == 12
    for start, end in ((before, fresh), (fresh, before)):
        assert runner.gesture_change(start, end, target) is None
    # The old diff-box centre is on the pulsing rim. Its press pixels
    # really changed, so it must still be refused.
    mark = dict(x=310.4, y=526.8, w=16, h=15.2)
    assert runner.gesture_change(before, fresh, Target(318.4, 534.4, reveal_box=mark)) == "grip.pixel_patch"


@pytest.mark.parametrize("fault", ["missing", "shift", "duration", "track", "edge", "core", "control"])
def test_regrip_refusal(correction, fault):
    args, target, fresh = correction
    start = args[4]
    image = decode_image(fresh["window_b64"])
    if fault == "duration":
        fresh = deepcopy(fresh)
        nodes(fresh)[65]["value"] = "00:00:05.900"
    elif fault == "control":
        fresh = deepcopy(fresh)
        nodes(fresh).append(
            dict(role="AXButton", title="Apply", idx=9900, frame=dict(x=318, y=528, w=10, h=10))
        )
    else:
        if fault == "missing":
            image.paste("black", (387, 614, 416, 642))
        elif fault == "shift":
            image.paste(image.crop((375, 610, 423, 646)), (369, 610))
        elif fault == "track":
            image.paste("black", (210, 612, 372, 628))
        elif fault == "edge":
            image.paste("black", (420, 645, 450, 725))
        else:
            image.paste("white", (400, 625, 405, 630))
        fresh = encode(fresh, image)
    if fault not in {"control", "core"}:
        assert not verified_regrip(*args[:4], fresh, *args[5:])
    assert runner.gesture_change(start, fresh, target)


@pytest.mark.parametrize("fault", ["missing", "moved"])
def test_landed_edge_required(correction, fault):
    (source, landing, *rest), _, _ = correction
    bad = replace(landing, edge=None if fault == "missing" else (landing.edge[0] + 3, landing.edge[1]))
    assert not verified_regrip(source, bad, *rest)


def test_compiler_refuses_unsatisfiable_link(archive):
    skill, ctx, answers, views, _, _ = archive
    grip = Target(337.6, 533.6, drop=Target(307.2, 533.2))
    prior = Trace(answers[11], views[11], grip, views[13])
    prior.landing = measure_landing(prior.observation, prior.after, grip)
    hover = Trace(answers[13], views[13], model_target(answers[13], views[13]))
    retry = Trace(answers[15], views[15], model_target(answers[15], views[15]), correction=True)
    entries = [None, prior, hover, retry]
    context = dict(media_edges=ctx["media_edges"])

    def check():
        return learn_correction(context, skill["steps"][9:13], entries, 3, ("s11", prior))

    assert not check() and "drag_corrections" not in context
    context["ring_grips"] = ["s11"]
    retry.observation = views[13]
    assert not check() and "ring_corrections" not in context
    retry.observation = views[15]
    assert check() and "s13" in context["ring_corrections"]


def test_origin_and_stationary_nudge(archive):
    _, _, answers, views, _, _ = archive
    entries = []
    for i, action in enumerate(answers[:6]):
        before, after = views[i:i + 2]
        target = model_target(action, before)
        landing = measure_landing(before, after, target) if target.drop else None
        entries.append(Trace(action, before, target, after, landing=landing))
    drop, nudge = entries[:2]
    assert drop.landing.item.leading == nudge.landing.item.leading == 165.6
    assert "left edge ≈ 00:00:00.00 at the start of the ruler" in drop.landing.describe()
    assert compress(entries) == [drop, *entries[2:]]


@pytest.fixture(scope="module")
def moved(archive):
    skill, ctx, _, views, heals, _ = archive
    large, small = heals[1:]
    frame = large["window_frame"]
    # These are different VM runs. Keep both real images and trees, but
    # simulate one approval/dispatch pair in the same window.
    assert small["window_frame"] == frame
    small = small | dict(window_number=large["window_number"])
    looks = reconstruct(views, large, True)
    grip = Target(373.6, 563.6, drop=Target(343.2, 563.2))
    landing = measure_landing(looks[10], looks[11], grip, for_verification=True)
    hover, drag = skill["steps"][11:13]
    entry = Trace(hover, looks[11], Target(*global_point(frame, *hover["relative_window_xy"])))
    point = global_point(frame, *drag["relative_window_xy"])
    assert [ring_at(obs, point)["w"] for obs in (large, small)] == [18, 12]
    return ctx["media_edges"]["s10"], landing, entry, point, large, small


@pytest.mark.parametrize("diameter", [12, 18])
@pytest.mark.parametrize("reverse", [False, True])
def test_moved_pulse(moved, diameter, reverse):
    source, landing, hover, point, large, small = moved
    start, end = (small, large) if reverse else (large, small)
    learned = dict(duration=6, landed_x=326.14, diameter=diameter)
    source = source | dict(ring_size=[diameter, diameter])
    proof, box = verified_regrip(source, landing, hover.target, hover.observation, start, point, learned)
    target = Target(*point, reveal_box=box, drop=Target(point[0] - 31.744, point[1]))
    images = [decode_image(obs["window_b64"]) for obs in (start, end)]
    assert runner.pulsing_grip(*images, start["window_frame"], target)
    assert runner.gesture_change(start, end, target, hover_samples=(hover, [start])) is None
    target.ring_grip = True
    target.media_edge = proof
    assert runner.gesture_change(start, end, target) is None


@pytest.mark.parametrize("fault", ["non_ring", "different_center"])
def test_moved_pulse_refusal(moved, fault):
    source, landing, hover, point, large, small = moved
    start = decode_image(large["window_b64"])
    image = decode_image(small["window_b64"])
    if fault == "non_ring":
        image.paste("white", (391, 615, 414, 639))
    else:
        image.paste(image.crop((382, 611, 422, 646)), (378, 611))
    end = encode(small, image)
    box = ring_at(large, point)
    other = ring_at(end, point)
    if fault == "non_ring":
        assert other is None
    else:
        assert other and abs(center(other)[0] - center(box)[0]) > 2
    target = Target(*point, reveal_box=box, drop=Target(point[0] - 31.744, point[1]))
    assert not runner.pulsing_grip(start, image, large["window_frame"], target)
    assert runner.gesture_change(large, end, target, hover_samples=(hover, [large]))
    learned = dict(duration=6, landed_x=326.14, diameter=18)
    assert not verified_regrip(source, landing, hover.target, hover.observation, end, point, learned)


def test_collapsed_exploratory_hover(archive):
    skill, ctx, answers, views, _, _ = archive
    grip = Target(337.6, 533.6, drop=Target(307.2, 533.2))
    prior = Trace(answers[11], views[11], grip, views[13])
    prior.landing = measure_landing(prior.observation, prior.after, grip)
    approach = Trace(answers[10], views[10], model_target(answers[10], views[10]), views[11])
    first = Trace(answers[13], views[13], Target(325, 533), views[14])
    hover = Trace(answers[13], views[14], model_target(answers[13], views[14]), views[15],
                  hover_baseline=views[13])
    retry = Trace(answers[15], views[15], model_target(answers[15], views[15]), correction=True)
    entries = compress([approach, prior, first, hover, retry])
    assert entries == [approach, prior, hover, retry]
    context = dict(media_edges=ctx["media_edges"], ring_grips=["s11"])
    assert ring_at(hover.observation, (retry.target.x, retry.target.y))
    assert learn_correction(context, skill["steps"][9:13], entries, 3, ("s11", prior))
    assert context["ring_corrections"]["s13"]["landed_x"] == pytest.approx(326.14, abs=0.1)


@pytest.mark.parametrize("change", ["click", "ax", "independent_drop"])
def test_legacy_regrip_requires_coordinate_drag(archive, change):
    skill, ctx, _, views, _, _ = deepcopy(archive)
    drag = skill["steps"][12]
    obs = views[15]
    if change == "click":
        drag["action"] = "click"
    elif change == "ax":
        drag["ax_selector"] = dict(role="AXButton", identifier="fade")
        nodes(obs).append(dict(idx=9900, **drag["ax_selector"], frame=dict(x=318, y=528, w=10, h=10)))
    else:
        drag.pop("to_offset")
        drag["to_relative_window_xy"] = [0.283, 0.738]
    ex = executor((skill, ctx), obs)
    assert "s13" not in ex.regrips and "s13" not in ex.reveals
    if change == "ax":
        assert ex.target(drag, ["ax"]).signal == "ax"


# Also the landing measured against a baseline that already shows the ring.
STRUCTURAL = {"no_last_ring", "no_relative_xy", "depends_on", "landing", "preexisting", "preexisting_landing"}


@pytest.mark.parametrize("case", [
    "late", "never", "disabled", "sample", "redwell_sample", "other_window", "core", "duration", "ax",
    "press_pixel", "conflicting_live", *sorted(STRUCTURAL),
])
async def test_regrip_dwell(archive, correction, case, monkeypatch):
    skill, ctx, _, views, _, _ = deepcopy(archive)
    (source, _, hover, baseline, shown, point, _), _, _ = correction
    hover_step, drag = skill["steps"][11:13]
    if case == "preexisting_landing":
        # As below, but suppose the ring left the measured landing intact.
        # The baseline ring alone must skip the futile redwell.
        landing = correction[0][1]
        monkeypatch.setattr(skill_executor, "measure_landing", lambda *args, **kwargs: landing)
        assert ring_at(shown, point)
        baseline = shown
    if case == "preexisting":
        # The ring was already there before s12's hover. Even with the clean
        # landing, a ring in the baseline is never a newly revealed handle.
        landing, learned = correction[0][1], correction[0][6]
        assert verified_regrip(source, landing, hover, baseline, shown, point, learned)
        assert not verified_regrip(source, landing, hover, shown, shown, point, learned)
        baseline = shown
    entry = Trace(hover_step, baseline, hover)
    ex = executor((skill, ctx), baseline)
    grip = Target(337.6, 533.6, drop=Target(307.2, 533.2), media_edge=source)
    ex.last_ring = "s11", views[11], grip
    ex.hover_reference = baseline, entry
    allowed = SIGNALS
    if case == "no_last_ring":
        ex.last_ring = None
    elif case == "no_relative_xy":
        allowed = ["ax", "phash"]
    elif case == "depends_on":
        drag["depends_on"] = ["s11"]
    elif case == "landing":
        ex.regrips["s13"]["landed_x"] += 3

    # Simulate a frame between fits. Erase only the rim, leaving the
    # dark press pixels, surrounding track and ruler in place.
    image = decode_image(shown["window_b64"])
    ImageDraw.Draw(image).ellipse((389, 615, 415, 641), outline="black", width=7)
    unfit = encode(shown, image)
    assert ring_at(unfit, point) is None
    if case not in {"late", "never", "disabled", "redwell_sample"}:
        ex.run.obs = deepcopy(unfit)
        entry.pulse_samples = [(0.2, shown)]
    if case == "other_window":
        entry.pulse_samples = [(0.2, shown | dict(window_number=9999))]
    elif case == "core":
        image.paste("white", (400, 625, 405, 630))
        ex.run.obs = encode(unfit, image)
    elif case == "duration":
        nodes(ex.run.obs)[65]["value"] = "00:00:05.900"
    elif case == "ax":
        nodes(ex.run.obs).append(
            dict(role="AXButton", title="Apply", idx=9900, frame=dict(x=318, y=528, w=10, h=10))
        )
    elif case == "press_pixel":
        # Inside the 2 pt core of the actual press, 2.4 pt from the ring centre.
        image.putpixel((402, 625), (255, 255, 255))
        ex.run.obs = encode(unfit, image)
    elif case == "conflicting_live":
        # A live ring at another centre, with an older valid sample.
        moved = decode_image(shown["window_b64"])
        moved.paste(moved.crop((382, 611, 422, 646)), (382, 607))
        ex.run.obs = encode(shown, moved)
        assert center(ring_at(ex.run.obs, point))[1] == pytest.approx(point[1] - 3)

    async def dwell(*args, live_entry):
        assert live_entry.action["step_id"] == "s12_redwell"
        if case == "late":
            ex.run.obs = shown
        elif case == "redwell_sample":
            ex.run.obs = unfit
            live_entry.pulse_samples = [(0.2, shown)]

    ex.run.execute = AsyncMock(side_effect=dwell)
    ex.run.refresh = AsyncMock()
    ex.run.settle_tree = AsyncMock()
    target = await ex.revealed_target(drag, ex.reveals["s13"], allowed, 13, redwell=case != "disabled")
    # A second hover cannot repair a structural failure, so it never runs.
    assert ex.run.execute.await_count == (0 if case in {"disabled", "sample", *STRUCTURAL} else 1)
    if case in {"late", "sample", "redwell_sample"}:
        assert target.ring_grip and (target.x, target.y) == pytest.approx(point)
        assert runner.gesture_change(ex.run.obs, shown, target) is None
        assert runner.gesture_change(ex.run.obs, unfit, target) == "grip.ring_changed"
    else:
        assert target is None


def redraw_rim(view, point, diameter):
    """Swap a real 12 pt rim for one that fits `diameter`. Keep the centre, the
    dark press pixels and the surrounding track. A 2 px stroke fits 1 pt small.
    """
    frame = view["window_frame"]
    image = decode_image(view["window_b64"])
    box = ring_at(view, point)
    assert box["w"] == 12
    x, y = center(box)
    x, y = (x - frame["x"]) * 1.25, (y - frame["y"]) * 1.25
    draw = ImageDraw.Draw(image)
    draw.ellipse((round(x) - 10, round(y) - 10, round(x) + 10, round(y) + 10), outline="black", width=5)
    r = (diameter + 1) * 1.25 / 2
    draw.ellipse((x - r, y - r, x + r, y + r), outline=(235, 235, 235), width=2)
    out = encode(view, image)
    assert ring_at(out, point)["w"] == diameter
    return out


@pytest.fixture
def s11_style(archive, moved):
    """The s11 ring grip's size evidence on the real 18 pt rim of heals[1]."""
    skill, ctx, _, _, _, _ = archive
    source, landing, hover, point, large, small = moved
    learned = dict(duration=6, landed_x=326.14, diameter=12)
    proof, box = verified_regrip(source, landing, hover.target, hover.observation, small, point, learned)
    evidence = ctx["media_edges"]["s10"]
    assert evidence["ring_size"] == [15, 15] and evidence["ring_range"] == [12, 17]
    proof = proof | dict(ring_size=evidence["ring_size"], ring_range=evidence["ring_range"])
    drop = Target(point[0] - 31.744, point[1])
    target = Target(*point, ring_grip=True, reveal_box=box, media_edge=proof, drop=drop)
    return skill, ctx, target, small, large


def test_s11_size_evidence_never_narrows(s11_style):
    skill, ctx, target, small, large = s11_style
    rim = ring_at(large, (target.x, target.y))
    assert rim["w"] == 18
    assert runner.gesture_change(small, large, target) is None
    assert runner.gesture_change(large, small, target) is None
    step = skill["steps"][10]
    ex = executor((skill, ctx), large)
    assert ex.match_reveal(step, deepcopy(target), ex.reveals["s11"], None, ring_box=rim)
    for size in (10, 19):
        box = rim | dict(x=rim["x"] + 9 - size / 2, y=rim["y"] + 9 - size / 2, w=size, h=size)
        assert not ex.match_reveal(step, deepcopy(target), ex.reveals["s11"], None, ring_box=box)


@pytest.mark.parametrize("fault", ["non_ring", "different_center", "core", "control", "10pt", "19pt"])
def test_s11_size_evidence_keeps_identity(s11_style, fault):
    _, _, target, small, large = s11_style
    point = target.x, target.y
    image = decode_image(large["window_b64"])
    if fault == "non_ring":
        image.paste("white", (391, 615, 414, 639))
    elif fault == "different_center":
        image.paste(image.crop((382, 611, 422, 646)), (378, 611))
    elif fault == "core":
        image.paste("white", (400, 624, 405, 629))
    end = encode(large, image)
    if fault == "control":
        end = deepcopy(large)
        frame = dict(x=point[0] - 5, y=point[1] - 5, w=10, h=10)
        nodes(end).append(dict(role="AXButton", title="Apply", idx=9900, frame=frame))
    elif fault.endswith("pt"):
        end = redraw_rim(small, point, int(fault[:2]))
    assert runner.gesture_change(small, end, target)


@pytest.mark.parametrize("large_phase", [17, 18])
def test_pulse_spans_physical_band(moved, large_phase):
    # The real 18 pt rim of heals[1], or a 17 pt rim drawn in place of the
    # real 12 pt rim of heals[2], against an 11 pt rim drawn there too.
    _, _, _, point, large, small = moved
    if large_phase == 17:
        large = redraw_rim(small, point, 17)
    frame = large["window_frame"]
    target = Target(*point)
    first = decode_image(large["window_b64"])
    for size, ok in ((11, True), (12, True), (10, False), (19, False)):
        end = redraw_rim(small, point, size) if size != 12 else small
        other = decode_image(end["window_b64"])
        assert runner.pulsing_grip(first, other, frame, target) == ok
        assert runner.pulsing_grip(other, first, frame, target) == ok


def test_smallest_learned_ring_accepts_largest_phase(moved):
    source, landing, hover, point, large, small = moved
    learned = dict(duration=6, landed_x=326.14, diameter=11)
    proof, box = verified_regrip(
        source | dict(ring_size=[11, 11]), landing, hover.target, hover.observation, large, point, learned
    )
    assert box["w"] == 18 and proof["ring_range"] == [11, 18]
    target = Target(*point, ring_grip=True, reveal_box=box, drop=Target(point[0] - 31.744, point[1]))
    target.media_edge = proof | dict(ring_size=[11, 11])
    target.media_edge.pop("ring_range")
    assert runner.gesture_change(small, large, target) is None
    assert runner.gesture_change(small, redraw_rim(small, point, 19), target) == "grip.ring_changed"
    assert fits_ring(dict(w=18, h=18), [11, 11]) and not fits_ring(dict(w=17, h=17), [10, 10])
    for size in (10, 19):
        for learned_size in (11, 12, 13, 15, 18):
            assert not fits_ring(dict(w=size, h=size), [learned_size] * 2, [12, 17])


@pytest.mark.parametrize("diameter", [10, 7, 27])
def test_out_of_band_regrip_limits(moved, diameter):
    # Dispatch widens the size check by the stored limits. Outside the
    # physical band they must be exactly what the regrip itself accepted.
    source, landing, hover, point, large, small = moved
    low, high = limits = list(ring_limits(diameter))
    assert low < high
    for size in range(4, 30):
        box = dict(w=size, h=size)
        assert fits_ring(box, [diameter] * 2, limits) == fits_ring(box, [diameter] * 2)
    learned = dict(duration=6, landed_x=326.14, diameter=diameter)
    source = source | dict(ring_size=[diameter] * 2)
    if diameter != 10:
        # Neither real rim, 12 pt or 18 pt, is within 0.7x to 1.15x of these.
        for shown in (small, large):
            args = source, landing, hover.target, hover.observation, shown, point, learned
            assert not verified_regrip(*args)
        return
    shown = redraw_rim(small, point, 10)
    proof, box = verified_regrip(source, landing, hover.target, hover.observation, shown, point, learned)
    assert box["w"] == 10 and proof["ring_range"] == limits == [7, 11.5]
    drop = Target(point[0] - 31.744, point[1])
    target = Target(*point, ring_grip=True, reveal_box=box, media_edge=proof, drop=drop)
    assert runner.gesture_change(shown, redraw_rim(small, point, 11), target) is None
    # The old limits [11, 15] let dispatch accept a rim the regrip refused.
    assert not fits_ring(dict(w=14, h=14), [10, 10])
    assert runner.gesture_change(shown, redraw_rim(small, point, 14), target) == "grip.ring_changed"


@pytest.mark.parametrize("shift", [None, (3, 0), (-3, 0), (0, 3), (2, 2)])
def test_saved_learning_crops_pulse_in_place(archive, monkeypatch, shift):
    # The 17 pt broad fit has its x on the window's half-point grid, the
    # 12 pt narrow fit on the aim's. Their raw centres are 1.0006 pt apart.
    _, _, _, views, _, pair = archive
    point = 321.536, 531.84
    approved = decode_image(phase(views[14], pair["approved"])["window_b64"])
    fresh = decode_image(views[14]["window_b64"])
    dx, dy = shift or (0, 0)
    fresh.paste(decode_image(pair["fresh"]), (372 + dx, 605 + dy))
    frame = views[14]["window_frame"]
    target = Target(*point, drop=Target(point[0] - 31.744, point[1]))
    if not shift:
        broad, narrow = ring(approved, frame, point, expanded=True), ring(fresh, frame, point)
        assert (broad["w"], narrow["w"]) == (17, 12)
        assert math.dist(*(center(pulse_ring(image, frame, point)) for image in (approved, fresh))) > 1
    else:
        # A rim displaced by 2.5 pt or more fails on its centre alone.
        monkeypatch.setattr(runner, "ring_context_matches", lambda *args: True)
    for start, end in ((approved, fresh), (fresh, approved)):
        assert runner.pulsing_grip(start, end, frame, target) == (shift is None)


@pytest.mark.parametrize("phase", ["small", "large", "10pt", "19pt"])
def test_legacy_diff_box_spans_band(s11_style, phase):
    # hw-weekly-11 stores a legacy ring grip whose only size is the grown
    # phase's 19.2 x 16.8 pt diff box, with no fitted ring size.
    skill, ctx, target, small, large = s11_style
    point = target.x, target.y
    legacy = dict(start=[19.2, 16.8])
    target.media_edge = {k: v for k, v in target.media_edge.items() if k not in ("ring_size", "ring_range")}
    view = small if phase == "small" else large
    rim = ring_at(view, point)
    if phase.endswith("pt"):
        size = int(phase[:2])
        rim = rim | dict(x=rim["x"] + 9 - size / 2, y=rim["y"] + 9 - size / 2, w=size, h=size)
    assert rim["w"] == {"small": 12, "large": 18}.get(phase, rim["w"])
    ex = executor((skill, ctx), view)
    accepted = ex.match_reveal(skill["steps"][10], deepcopy(target), legacy, None, ring_box=rim)
    assert accepted == (phase in ("small", "large"))
    # The diff box itself used to set a 13.4 pt floor on the width.
    assert fits_ring(rim, legacy["start"]) == (phase == "large")


def test_legacy_diff_box_limits():
    band = range(11, 19)
    cases = ([17.6, 15.2], band), ([15.2, 12.8], band), ([19.2, 16.8], band), ([10.4, 11.2], (11, 12))
    for box, sizes in cases:
        accepted = [d for d in range(4, 30) if fits_ring(dict(w=d, h=d), box, legacy=True)]
        assert accepted == list(sizes)
    # A box wider than the band on both sides still caps at 18 pt.
    assert not fits_ring(dict(w=19, h=19), [19.2, 19.2], legacy=True)
    assert fits_ring(dict(w=18, h=18), [19.2, 19.2], legacy=True)


def test_legacy_diff_box_never_leaves_band(monkeypatch):
    # A sampled range is clamped too, so it cannot widen past 11–18 pt.
    for d in range(4, 30):
        box = dict(w=d, h=d)
        assert fits_ring(box, [19.2, 16.8], [8, 22], legacy=True) == (11 <= d <= 18)
    # An elongated box is no ring's diff, whatever its shorter side.
    for elongated in ([60, 15], [15, 60], [100, 12], [24.8, 14]):
        assert not any(fits_ring(dict(w=d, h=d), elongated, legacy=True) for d in range(4, 30))
    assert fits_ring(dict(w=15, h=15), [24, 15], legacy=True)
    # A box whose estimate sits above the band used to match 18 pt through
    # the half-bin margin. Lift the ceiling to reach the inverted bounds.
    monkeypatch.setattr(gesture_structure, "LEGACY_DIFF_MAX", 100)
    assert ring_limits(26.4)[0] > 18
    assert not any(fits_ring(dict(w=d, h=d), [26.4, 26.4], legacy=True) for d in range(4, 30))


def draw_ring(frame, cx, cy, diameter, scale=2, ss=4):
    """A 1 pt bright rim on a dark track, antialiased at sub-pixel centres."""
    size = round(frame["w"] * scale * ss), round(frame["h"] * scale * ss)
    image = Image.new("RGB", size, (30, 30, 30))
    x, y = (cx - frame["x"]) * scale * ss, (cy - frame["y"]) * scale * ss
    r = diameter / 2 * scale * ss
    ImageDraw.Draw(image).ellipse((x - r, y - r, x + r, y + r), outline=(235, 235, 235), width=scale * ss)
    return image.resize((size[0] // ss, size[1] // ss), Image.LANCZOS)


@pytest.mark.parametrize("frame_x", [0, 36.5])
@pytest.mark.parametrize(
    "first,second,ok",
    [
        # 0.707 pt apart. Rounding each centre half to even made it 1.118 pt.
        ((0.25, 0, 12), (0.75, 0.5, 13), True),
        # 1.5 pt apart. Rounding each centre half to even made it 1.0 pt.
        ((-0.25, 0, 12), (1.25, 0, 12), False),
    ],
)
def test_quarter_point_aim_keeps_ring_spacing(frame_x, first, second, ok):
    frame = dict(x=frame_x, y=0, w=200, h=200)
    aim = frame_x + 100.25, 100.0
    target = Target(*aim)
    images = []
    for dx, dy, diameter in (first, second):
        image = draw_ring(frame, frame_x + 100 + dx, 100 + dy, diameter)
        rim = pulse_ring(image, frame, aim)
        # Both are narrow fits on the aim's quarter-point grid.
        assert center(rim) == pytest.approx((frame_x + 100 + dx, 100 + dy))
        images.append(image)
    assert runner.pulsing_grip(*images, frame, target) == ok
    assert runner.pulsing_grip(*reversed(images), frame, target) == ok


def test_ring_grid_sweep(monkeypatch):
    # Feed pulsing_grip the exact centres each fit can return: the narrow fit
    # on the aim's own half-point grid, the broad fit on the window's.
    monkeypatch.setattr(runner, "pulse_ring", lambda box, frame, aim: box)
    monkeypatch.setattr(runner, "ring_context_matches", lambda *args: True)
    steps = [k / 2 for k in range(-4, 5)]
    checked = 0
    for frame_x in (0, 287.1, 287.25, 287.5, 288.8, -1203.65):
        for fraction in [i / 20 for i in range(20)] + [0.37, 0.125, 0.875]:
            frame = dict(x=frame_x, y=40.3, w=1024, h=768)
            aim = Target(frame_x + 300 + fraction, 40.3 + 500.6)
            ax = aim.x - frame_x
            boxes = []
            for kind, x0, w in (("narrow", ax, 12), ("broad", round(ax * 2) / 2, 17)):
                for dx in steps:
                    for dy in steps:
                        cx, cy = frame_x + x0 + dx, aim.y + dy
                        if math.dist((cx, cy), (aim.x, aim.y)) <= 2:
                            boxes.append((kind, dict(x=cx - w / 2, y=cy - w / 2, w=w, h=w)))
            for kind, a in boxes:
                for other, b in boxes:
                    raw = math.dist(center(a), center(b))
                    if kind == other and raw <= 1 + 1e-9:
                        assert runner.pulsing_grip(a, b, frame, aim), (frame_x, fraction, a, b)
                        checked += 1
                    elif raw >= 1.5 - 1e-9:
                        assert not runner.pulsing_grip(a, b, frame, aim), (frame_x, fraction, a, b)
                        checked += 1
    assert checked > 100_000


def test_legacy_regrip_heal_is_persisted(client, observation, archive, monkeypatch):
    """Gemini r24 1.3: the legacy skill's s13 regrip is rebuilt from
    drag_corrections by every new executor. A correct repair of it holds on
    the heal's own look and is persisted, not refused."""
    from test_weekly_25 import Refusing

    from handiwork_core.compiler.skill_executor import SkillExecutor

    original, context, _, views, heals, _ = archive
    heal = heals[1]
    skill, ctx = deepcopy((original, context))
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    looks = reconstruct(views, heal, True)
    state = dict(first=True)
    real = SkillExecutor.retry_ring_target

    def failing(*args, **kw):
        return None if state["first"] else real(*args, **kw)

    async def repair(self, step, index, **kw):
        state["first"] = False
        frame = self.run.obs["window_frame"]
        x, y = frame["x"] + 321.536, frame["y"] + 501.84
        daemon.stage += 1
        target = Target(x, y, drop=Target(x - 31.744, y))
        return Trace(step, self.run.obs, target), "caution", False, None

    events = []
    monkeypatch.setattr(SkillExecutor, "retry_ring_target", failing)
    monkeypatch.setattr(SkillExecutor, "model_repair", repair)
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    daemon = Refusing(observation, looks, skill["steps"])
    daemon.play(client, "IRIS", skill_id=skill["skill_id"])
    failed = [kw["step_id"] for name, kw in events if name == "replay_resolve_failed"]
    assert failed == ["s13"] and not any(name == "heal_not_persisted" for name, _ in events)
    store = client.app.state.service.store
    saved, saved_ctx, _ = client.portal.call(store.lookup, skill["bundle_id"], "weekly")
    assert saved["version"] == skill["version"] + 1 and saved_ctx["drag_corrections"]["s13"] == "s11"
