"""Filed hw-weekly-11 tiles and rejected s6 crops at original image scale.

The failed replay never exposed a ring. For positive redwells only, insert
the learned episode's real ring over the replay corner, aligned to its edge.
"""

import base64
import io
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image
from test_runner_gate import pure_run
from test_service import Daemon, send
from test_typed_keys import Recording
from test_weekly_replay import DATA as WEEKLY
from test_weekly_replay import SIGNALS, executor

from handiwork_core.compiler.skill_compiler import Trace
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.drag_landing import measure_landing
from handiwork_core.grounding.gesture_structure import (
    learn_edge,
    learn_structure,
    locate_edge,
    new_ring,
)
from handiwork_core.grounding.hybrid_grounder import Target, decode_image, global_point, nodes
from handiwork_core.runner import gesture_change

ROOT = Path(__file__).parent / "fixtures" / "weekly-11"
DATA = json.loads((ROOT / "views.json").read_text())
TRIM, CORRECT, HOVER, FADE = DATA["steps"].values()
SKILL = dict(steps=list(DATA["steps"].values()))
SIZES = DATA["sizes"]


def encode(view, image):
    buf = io.BytesIO()
    image.save(buf, "PNG", compress_level=1)
    return view | dict(window_b64=base64.b64encode(buf.getvalue()).decode())


def capture(name, *, phase=None, moved=False, reveal=False):
    image = Image.new("RGB", (1280, 850))
    image.paste(Image.open(ROOT / (name + ".png")), (185, 578))
    tree = deepcopy(DATA["views"][name])
    frame = tree[0]["frame"]
    if moved:
        # Replay the successful trim at the moved origin with stale global labels.
        for n in tree[:3]:
            n["frame"]["x"] += 36
            n["frame"]["y"] += 30
    if phase:
        image.paste(Image.open(ROOT / (phase + ".png")), (430, 662))
    if reveal:
        image.paste(Image.open(ROOT / "ring.png").crop((224, 39, 249, 69)), (412, 618))
    view = dict(
        bundle_id="editor",
        window_title="Edit",
        window_frame=frame,
        window_number=1,
        window_image_size=dict(w=1280, h=850),
        ax_tree_json=dict(nodes=tree, truncated=False),
    )
    return encode(view, image)


def point(view, step):
    return global_point(view["window_frame"], *step["relative_window_xy"])


def context():
    return dict(
        media_edges=deepcopy(DATA["edges"]),
        drag_corrections={"s6": "s5"},
        ring_grips=["s11"],
        hover_reveals={"s11": SIZES},
    )


def correction_view(moved, phase):
    prefix = "moved-" if moved else "plain-"
    view = capture("moved", phase=prefix + phase)
    if not moved:
        for n in nodes(view)[:3]:
            n["frame"]["x"] -= 36
            n["frame"]["y"] -= 30
    return view


@pytest.mark.parametrize("moved", [True, False])
def test_measured_correction_during_thumbnail_repaint(moved):
    start = capture("trim", moved=moved)
    before = correction_view(moved, "approved")
    after = correction_view(moved, "fresh")
    ex = executor((SKILL, context()), start)
    grip = ex.target(TRIM, SIGNALS)
    landing = measure_landing(start, before, grip, for_verification=True)
    assert landing
    ex.run.result = dict(run_id="offline", steps=[dict(step_id="s5", action="drag", ok=True)])
    ex.measured_landing = "s5", before, landing
    ex.run.obs = before
    target = ex.target(CORRECT, SIGNALS)
    assert target and target.media_edge["correction"]
    assert gesture_change(before, after, target, to_offset=CORRECT["to_offset"]) is None
    changed = decode_image(after["window_b64"])
    changed.paste("black", (450, 670, 454, 690))
    assert gesture_change(before, encode(after, changed), target) == "grip.edge_changed"
    target.media_edge = None
    assert gesture_change(before, after, target) == "grip.pixel_patch"


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("moved", [True, False])
async def test_corner_redwell_and_drag(moved, legacy):
    ctx = context()
    if not legacy:
        ctx.pop("media_edges")
        ctx.pop("ring_grips")
        before, visible = capture("corner"), capture("ring")
        hover = Trace(HOVER, before, Target(340.7872, 530.82))
        grip = Target(*point(visible, FADE), drop=Target(304, 533), reveal_box=dict(w=19.2, h=16.8))
        learn_structure(ctx, FADE, Trace(FADE, visible, grip), hover, "s10")
        assert ctx["ring_grips"] == ["s11"]
    baseline = capture("trimmed", moved=moved)
    ex = executor((SKILL, ctx), baseline)
    target = ex.target(HOVER, SIGNALS)
    dx, dy = (36, 30) if moved else (0, 0)
    assert target and target.x - dx == pytest.approx(341, abs=1)
    assert target.y - dy == pytest.approx(532, abs=2)
    assert locate_edge(baseline, (target.x, target.y), target.media_edge) == (target.x, target.y)
    ex.hover_reference = baseline, Trace(HOVER, baseline, target)

    async def refresh(include):
        ex.run.obs = capture("trimmed", moved=moved, reveal=True)

    ex.run.execute = AsyncMock()
    ex.run.refresh = refresh
    ex.run.settle_tree = AsyncMock()
    grip = await ex.revealed_target(FADE, SIZES, SIGNALS, 11)
    ex.run.execute.assert_awaited_once()
    assert grip and grip.ring_grip and abs(grip.x - target.x) < 2
    assert grip.drop.x == pytest.approx(grip.x - 33.472)
    assert gesture_change(ex.run.obs, ex.run.obs, grip, to_offset=FADE["to_offset"]) is None


async def test_trim_strip_is_not_a_ring_and_failed_redwell_can_heal():
    baseline = capture("trimmed")
    ex = executor((SKILL, context()), baseline)
    target = ex.target(HOVER, SIGNALS)
    ex.run.obs = capture("strip")
    assert not new_ring(baseline, ex.run.obs, (345.6, 528.4))
    for code in ("GESTURE_CHANGED", "USER_ABORT"):
        ex.hover_reference = baseline, Trace(HOVER, baseline, target)
        ex.run.execute = AsyncMock(side_effect=CoreError(code))
        if code == "USER_ABORT":
            with pytest.raises(CoreError, match=code):
                await ex.revealed_target(FADE, SIZES, SIGNALS, 11)
        else:
            assert await ex.revealed_target(FADE, SIZES, SIGNALS, 11) is None
        ex.run.execute.assert_awaited_once()
    assert not executor((SKILL, context()), capture("long")).target(HOVER, SIGNALS)


@pytest.mark.parametrize(
    "case", ["empty", "cut", "playhead", "zero_only", "moved_labels", "wrong_row", "no_head"]
)
def test_refuse_unproven_corner(case):
    view = capture("trimmed", moved=True)
    image = decode_image(view["window_b64"])
    if case == "empty":
        image.paste((50, 50, 50), (220, 620, 433, 743))
    elif case == "cut":
        image.paste((12, 45, 98), (439, 620, 540, 743))
    elif case == "playhead":
        image.paste("white", (425, 593, 427, 745))
    elif case == "zero_only":
        image.paste("black", (350, 585, 450, 618))
    elif case == "moved_labels":
        for n in nodes(view)[-2:]:
            n["frame"]["x"] += 12
    elif case == "wrong_row":
        image.paste(image.crop((185, 578, 540, 619)), (140, 540))
    else:
        nodes(view)[2]["value"] = ""
    view = encode(view, image)
    assert executor((SKILL, context()), view).target(HOVER, SIGNALS) is None
    assert not learn_edge(view, point(view, HOVER), approach=True, source=DATA["edges"]["s10"])


async def test_ring_size_and_change(monkeypatch):
    baseline = capture("trimmed")
    view = capture("trimmed", reveal=True)
    ex = executor((SKILL, context()), baseline)
    target = ex.target(HOVER, SIGNALS)
    ex.hover_reference = baseline, Trace(HOVER, baseline, target)
    ex.run.obs = view
    assert not await ex.revealed_target(FADE, {"start": [6, 6]}, SIGNALS, 11, redwell=False)
    # Even if a barely changed feature crosses the detector's threshold.
    from handiwork_core.grounding import gesture_structure

    box = dict(x=333, y=524, w=16, h=16)
    hits = iter([box, None, None, None])
    monkeypatch.setattr(gesture_structure, "ring", lambda *_, **kw: next(hits))
    assert not new_ring(view, view, (341, 532))


async def test_saved_drag_repair_clears_structure_and_supports_ax_drop():
    view = capture("trim")
    ex = executor((SKILL, context()), view)
    ex.run.session.halo = AsyncMock()
    ex.run.options["persist_heal"] = True
    ex.run.store = Mock()
    ex.skill.update(version=1, stats=dict(heals=0))
    ex.run.usage = dict(heals=0)
    step = deepcopy(TRIM)
    ex.context["ring_grips"].append("s5")
    drop = Target(500, 300, dict(role="AXButton", title="Insert", frame=dict(x=490, y=290, w=20, h=20)), "ax")
    trace = Trace(step, view, Target(404, 574, signal="vlm", drop=drop))
    ex.model_repair = AsyncMock(return_value=(trace, "caution", False, None))
    ex.skill["steps"][0] = step
    await ex.heal(step, step, 5, may_dismiss=False)
    ex.run.store.save.assert_called_once_with(ex.skill, "weekly", ex.context)
    assert "s5" not in ex.context["media_edges"] and "s5" not in ex.context["ring_grips"]
    assert "to_offset" not in step and step["to_ax_selector"]["title"] == "Insert"
    # Even a previously saved inconsistent context must fail closed.
    assert executor((SKILL, context()), view).target(step, SIGNALS) is None


@pytest.mark.parametrize("moved", [False, True])
def test_offline_replay_through_redwell(client, observation, moved):
    class Replay(Daemon):
        def snapshot(self):
            if self.stage == 0:
                view = capture("trim", moved=moved)
            elif self.stage == 1:
                # Change the thumbnail only on the last pre-dispatch look.
                running = any(
                    m["type"] == "flight_path_preview" and m["payload"]["steps"][0]["step_id"] == "s6"
                    for m in self.messages
                )
                view = correction_view(moved, "fresh" if running else "approved")
            else:
                view = capture("trimmed", moved=moved, reveal=self.stage >= 4)
            view["bundle_id"] = skill["bundle_id"]
            view["ax_tree_json"].update(bundle_id=view["bundle_id"], window_frame=view["window_frame"])
            return self.obs | view

        def act(self, p):
            assert p["step_id"] == ["s5", "s6", "s10", "s10_redwell", "s11"][self.stage]
            if self.stage >= 2:
                assert p["x"] == pytest.approx(341 + 36 * moved, abs=2)
            self.stage += 1
            return True

    skill = deepcopy(WEEKLY["skill"])
    skill["steps"] = [step | dict(depends_on=[], modifiers=[]) for step in SKILL["steps"]]
    daemon = Replay(observation)
    client.portal.call(client.app.state.service.store.save, skill, "weekly", context())
    with client.websocket_connect("/ws") as ws:
        screen = dict(frame=dict(x=0, y=0, w=1400, h=900), scale=1, is_main=True)
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]))
        result = daemon.run(
            client,
            ws,
            task_id="weekly",
            skill_id=skill["skill_id"],
            prompt="Weekly edit",
            selector_signals=SIGNALS,
        )
    assert result["ok"], (daemon.stage, result["error"])
    assert result["telemetry"]["vlm_calls"] == 0 and daemon.stage == 5


async def test_hover_refusal_is_logged_before_input(monkeypatch):
    from handiwork_core import runner

    baseline = capture("trimmed")
    target = executor((SKILL, context()), baseline).target(HOVER, SIGNALS)
    run = pure_run(Recording())
    run.bundle = baseline["bundle_id"]
    run.session.observe = AsyncMock(return_value=capture("trim"))
    run.result = dict(run_id="test", steps=[])
    events = []
    monkeypatch.setattr(runner, "log_event", lambda event, **kw: events.append((event, kw)))
    with pytest.raises(CoreError, match="GESTURE_CHANGED"):
        await run.capture_gesture_start(Trace(HOVER, baseline, target))
    assert events[-1] == ("gesture_changed", dict(run_id="test", step_id="s10", reason="hover.edge_changed"))
    assert not run.session.sent


async def test_delayed_pulse_survives_dim_final_frame_only_with_same_context(monkeypatch):
    from collections import deque

    import numpy as np
    from test_trim_landing import run_with

    from handiwork_core import runner
    from handiwork_core.grounding.hybrid_grounder import pixels

    baseline = capture("trimmed")
    shown = capture("trimmed", reveal=True)
    replay = executor((SKILL, context()), baseline)
    aim = replay.target(HOVER, SIGNALS)
    entry = Trace(HOVER, baseline, aim)
    observe = AsyncMock(return_value=shown)
    run = run_with(baseline, observe)
    run.hover_samples = entry, deque(maxlen=6)
    monkeypatch.setattr(runner, "VISUAL_SETTLE_S", 2.0)
    monkeypatch.setattr(runner, "VISUAL_SAMPLE_S", 0.13)
    await run.settle_visual(["ax_tree", "window"])
    samples = [t for t, obs in entry.pulse_samples if obs["window_b64"] == shown["window_b64"]]
    assert samples[-1] - samples[0] >= 0.6
    assert observe.await_count <= 62

    image = decode_image(shown["window_b64"])
    x, y = pixels(shown["window_frame"], image.size, aim.x, aim.y)
    data = np.array(image)
    rows, cols = np.ogrid[:image.height, :image.width]
    radius = np.hypot(rows - y, cols - x)
    data[(radius >= 4) & (radius <= 13)] //= 5
    dim = encode(shown, Image.fromarray(data))
    assert not new_ring(baseline, dim, (aim.x, aim.y))
    for changed in (False, True):
        if changed:
            data[(radius > 16) & (radius < 21)] = 255
        replay.run.obs = encode(dim, Image.fromarray(data))
        replay.hover_reference = baseline, entry
        target = await replay.revealed_target(FADE, SIZES, SIGNALS, 11, redwell=False)
        assert bool(target) == (not changed)
