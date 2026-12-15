"""Attempt 19, version 1 before either heal. Retain the five relevant steps,
AX trees and lossless 395x175 timeline tiles from the model observations.
ee = learn, bf = week 2, b6 = moved, 0e = verify, 91 = attempt 18.
No-call states have no saved capture. Reuse the corresponding learn state
or the other replay's rim at the same scale, with the live replay AX tree.
"""

import base64
import gzip
import io
import json
from pathlib import Path
from uuid import uuid4

import pytest
from PIL import Image
from test_service import Daemon, send
from test_weekly_11 import correction_view
from test_weekly_replay import SIGNALS, executor

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace, bind_text, compile_trace
from handiwork_core.compiler.skill_executor import match_ax, resolve
from handiwork_core.grounding import gesture_structure as structure
from handiwork_core.grounding.hybrid_grounder import Target, center, decode_image, global_point

ROOT = Path(__file__).parent / "fixtures/weekly-19"


def encode(obs, image):
    data = io.BytesIO()
    image.save(data, format="PNG", compress_level=1)
    return obs | dict(window_b64=base64.b64encode(data.getvalue()).decode())


def capture(views, name, tree=None):
    obs = views[tree or name]
    size = obs["window_image_size"]
    image = Image.new("RGB", (size["w"], size["h"]))
    with Image.open(ROOT / f"{name}.webp") as tile:
        image.paste(tile, (175, 575))
    return encode(obs, image)


def trace(step, obs, ctx):
    grip = Target(*global_point(obs["window_frame"], *step["relative_window_xy"]))
    if delta := step.get("to_offset"):
        grip.drop = Target(grip.x + delta["dx"], grip.y + delta["dy"])
        if reveal := ctx["hover_reveals"].get(step["step_id"]):
            grip.reveal_box = dict(zip("wh", reveal["start"], strict=True))
    return Trace(step, obs, grip)


@pytest.fixture
def filed():
    return json.loads(gzip.decompress((ROOT / "views.json.gz").read_bytes()))


def rebuild(skill, ctx, views):
    assert list(ctx["media_edges"]) == ["s5"] and "ring_grips" not in ctx
    trim, first, drag, second, correction = skill["steps"]
    before = capture(views, "ee5")
    assert ctx["media_edges"]["s5"] == structure.learn_edge(before, (404.7872, 574), approach=False)
    for hover, step, start, shown in [(first, drag, "ee10", "ee13"), (second, correction, "ee15", "ee18")]:
        previous = trace(hover, capture(views, start), ctx)
        entry = trace(step, capture(views, shown), ctx)
        entry.correction = step is correction
        structure.learn_structure(
            ctx, step, entry, previous, hover["step_id"], prior_drag="s11" if entry.correction else None
        )
    assert ctx["ring_grips"] == ["s11"]
    assert ctx["ring_corrections"]["s13"]["ring_size"] == [14, 14]


class PhaseReplay(Daemon):
    """Change the rim only after the preview, before the daemon receives the press."""

    def __init__(self, observation, views, tree, week):
        super().__init__(observation)
        # Use entire real rim tiles (including the core), holding the
        # surrounding clip fixed. Different clips have different thumbnails.
        with Image.open(ROOT.parent / "weekly-14-57.jpg") as thin:
            self.phases = {"s11": ((408, 612, 438, 642), thin.copy())}
        other = (
            next(gesture_pair(views, "ee18", ROOT, "s15")) if week == "bf"
            else capture(views, "0e1" if week == "b6" else "b62", tree)
        )
        self.phases["s13"] = ((390, 612, 420, 642), decode_image(other["window_b64"]))
        self.dispatch = None
        self.checked = []

    def respond(self, ws, env):
        if env["type"] == "flight_path_preview":
            self.dispatch = env["payload"]["steps"][0]["step_id"]
        if env["type"] == "execute_step":
            self.dispatch = None
        super().respond(ws, env)

    def look(self, obs):
        if self.dispatch in self.phases:
            box, phase = self.phases[self.dispatch]
            image = decode_image(obs["window_b64"])
            image.paste(phase.crop(box), box)
            other = encode(obs, image)
            grip = (338.5 if self.dispatch == "s11" else 323.6, 502)
            aim = tuple(obs["window_frame"][k] + d for k, d in zip("xy", grip, strict=True))
            assert structure.ring_at(obs, aim)["w"] != structure.ring_at(other, aim)["w"]
            self.checked.append(self.dispatch)
            obs = other
        return self.obs | obs | dict(observation_id=str(uuid4()), captured_pid=321)


@pytest.mark.parametrize("week", ["bf", "b6", "0e"])
@pytest.mark.parametrize("legacy", [False, True])
def test_replay(client, observation, filed, week, legacy):
    skill, ctx, views = filed
    if not legacy:
        rebuild(skill, ctx, views)
    tree = {"bf": "bf2", "b6": "b62", "0e": "0e1"}[week]
    trim = "bf1" if week == "bf" else "b61"
    looks = [capture(views, trim)] + [
        capture(views, tile, tree) for tile in ["ee10", "bf2", "ee15", "ee18" if week == "bf" else tree]
    ]
    dx = 0 if week == "bf" else 36
    expected = [("s5", 404.79), ("s10", 339), ("s11", 338.5), ("s12", 323.2), ("s13", 323.6)]

    class Replay(PhaseReplay):
        def snapshot(self):
            return self.look(looks[min(self.stage, 4)])

        def act(self, p):
            key, aim = expected[self.stage]
            assert p["step_id"] == key and p["x"] == pytest.approx(aim + dx, abs=1.5)
            if p["action"] == "drag":
                delta = skill["steps"][self.stage]["to_offset"]
                assert p["to_x"] == pytest.approx(p["x"] + delta["dx"])
            self.stage += 1
            return True

    daemon = Replay(observation, views, tree, week)
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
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
            allow_heal=True,
        )
    assert result["ok"], (daemon.stage, result["error"])
    assert daemon.checked == ["s11", "s13"]
    assert result["telemetry"]["vlm_calls"] == 0 and daemon.stage == 5


@pytest.mark.parametrize("fault", ["edge", "ruler", "duplicate", "second_edge", "resize"])
def test_unverified_trim(filed, fault, monkeypatch):
    skill, ctx, views = filed
    obs = capture(views, "bf1")
    image = decode_image(obs["window_b64"])
    if fault == "edge":
        image.paste("black", (492, 650, 528, 750))
    elif fault == "ruler":
        image.paste("black", (175, 575, 570, 620))
    elif fault == "second_edge":
        image.paste("white", (504, 650, 505, 750))
    elif fault == "resize":
        obs["window_frame"]["h"] += 1
    else:
        rulers = list(structure.replay_rulers(obs, image, ctx["media_edges"]["s5"]))
        monkeypatch.setattr(structure, "replay_rulers", lambda *_: rulers * 2)
    ex = executor((skill, ctx), encode(obs, image))
    assert ex.target(skill["steps"][0], SIGNALS) is None


def gesture_pair(views, base, folder, step):
    records = [json.loads(p.read_text()) for p in folder.glob("gesture-*.json")]
    record = next(r for r in records if r["step_id"] == step)
    for phase in ("approved", "fresh"):
        obs = capture(views, base)
        image = decode_image(obs["window_b64"])
        data = record[phase]
        with Image.open(folder / data["file"]) as tile:
            image.paste(tile, data["crop_px"])
        yield encode(obs, image)


def test_off_center_press_is_still_refused(filed):
    _, _, views = filed
    early, late = gesture_pair(views, "ee18", ROOT, "s15")
    point = (320, 533.6)
    for obs in (early, late):
        box = structure.ring_at(obs, point)
        assert center(box) == pytest.approx((323.5, 532.1))
    target = Target(*point, reveal_box=dict(x=313.6, y=526, w=12.8, h=15.2), drop=Target(286.72, 535.172))
    hover = Trace(dict(action="hover"), capture(views, "ee15"), Target(325.26, 535.16))
    details = {}
    assert (
        runner.gesture_change(early, late, target, hover_samples=(hover, [early]), details=details)
        == "grip.pixel_patch"
    )
    assert details["hover_failure"] == "core_changed"


@pytest.mark.parametrize("reverse", [False, True])
async def test_weekly_18_regrip(filed, reverse):
    skill, ctx, views = filed
    rebuild(skill, ctx, views)
    before = capture(views, "9133")
    small, thick = gesture_pair(views, "9136", ROOT.parent / "weekly-18", "s34")
    start, end = (thick, small) if reverse else (small, thick)
    target = Target(322, 532.4, reveal_box=dict(x=314.4, y=526.8, w=15.2, h=11.2), drop=Target(295, 532.4))
    hover, drag = skill["steps"][-2:]
    hover["relative_window_xy"] = [327.6 / 1024, 502.8 / 680]
    drag["relative_window_xy"] = [322 / 1024, 502.4 / 680]
    entry = trace(hover, before, ctx)
    assert runner.gesture_change(start, end, target, hover_samples=(entry, [start])) is None
    assert not structure.new_ring(start, end, (322, 532.4))
    ctx.pop("ring_corrections")
    structure.learn_structure(
        ctx, drag, Trace(drag, end, target, correction=True), entry, "s12", prior_drag="s11"
    )
    assert ctx["ring_corrections"]["s13"]["ring_size"] == ([12, 12] if reverse else [17, 17])
    ex = executor((skill, ctx), start)
    previous = Target(338, 531.4, drop=Target(308, 532.8), media_edge=ctx["media_edges"]["s10"])
    ex.last_ring = "s11", before, previous
    ex.hover_reference = before, entry
    grip = await ex.revealed_target(drag, ctx["hover_reveals"]["s13"], SIGNALS, 5, redwell=False)
    assert grip and grip.ring_grip
    assert runner.gesture_change(start, end, grip, to_offset=drag["to_offset"]) is None


@pytest.mark.parametrize("shift", [0, 2, 12])
async def test_correction_requires_live_landing(filed, shift):
    skill, ctx, views = filed
    rebuild(skill, ctx, views)
    hover, drag = skill["steps"][-2:]
    before, after = capture(views, "ee15"), capture(views, "ee18")
    image = decode_image(after["window_b64"])
    image.paste(image.crop((385, 620, 418, 650)), (385 - shift, 620))
    ex = executor((skill, ctx), encode(after, image))
    entry = trace(hover, before, ctx)
    ex.hover_reference = before, entry
    expected = ctx["hover_reveals"]["s13"]
    assert not await ex.revealed_target(drag, expected, SIGNALS, 5, redwell=False)
    ex.hover_reference = before, entry
    previous = Target(338, 531.4, drop=Target(310, 533), media_edge=ctx["media_edges"]["s10"])
    ex.last_ring = "s11", before, previous
    target = await ex.revealed_target(drag, expected, SIGNALS, 5, redwell=False)
    if shift == 12:
        assert target is None
    else:
        assert target.x == pytest.approx(323.6 - shift * 0.8, abs=0.6)
        assert target.drop.x == pytest.approx(target.x - 26.64)


@pytest.mark.parametrize("span", [0.5, 1, 2])
def test_jitter(filed, span, monkeypatch):
    _, _, views = filed
    before = capture(views, "ee10")
    hover = Trace(dict(action="hover"), before, Target(338, 531))
    hover.pulse_samples = [(0, before), (0.7, before)]
    sizes = iter([14, 14 + span])

    def fit(*args):
        width = next(sizes)
        return dict(x=338 - width / 2, y=531 - width / 2, w=width, h=width)

    monkeypatch.setattr(structure, "new_ring", fit)
    proof = dict(inset=-8, down=5, ring_size=[14, 14], ring_range=[14, 14])
    structure.pulse_range(hover, before, (338, 531), proof)
    assert proof.get("ring_range") == ([14, 16] if span >= 2 else None)


def recompile(skill, ctx, sequence, views):
    # Recreate all 31 retained trace entries in their original window.
    # Keep the run-level dialog, field and correction evidence. The
    # compiler must rebuild the steps, anchors, edges and ring links.
    entries = []
    ctx.pop("media_edges")
    for i, step in enumerate(skill["steps"], 1):
        tile = {5: "ee5", 10: "ee10", 11: "ee13", 12: "ee15", 13: "ee18"}.get(i)
        if tile:
            obs = capture(views, tile)
        else:
            n = i if i < 10 else i + 5
            obs = sequence[str(n)]
            size = obs["window_image_size"]
            image = Image.new("RGB", (size["w"], size["h"]))
            if pos := obs.get("tile"):
                with Image.open(ROOT / f"ee{n}.webp") as patch:
                    image.paste(patch, pos)
            obs = encode(obs, image)
        action = bind_text(step, ctx["defaults"])
        entry = trace(action, obs, ctx) if step.get("relative_window_xy") else Trace(action, obs, Target())
        if selector := step.get("ax_selector"):
            entry.target.node = match_ax(selector, obs)
            entry.target.signal = "ax"
            assert entry.target.node
        entry.correction = i in (6, 13)
        entries.append(entry)
    rebuilt, defaults = compile_trace("weekly", "Weekly edit", entries, ctx["defaults"], context=ctx)
    assert defaults == ctx["defaults"]
    assert len(rebuilt["steps"]) == 31 and ctx["ring_grips"] == ["s11"]
    assert ctx["ring_corrections"]["s13"] and set(ctx["media_edges"]) == {"s5", "s10"}
    return rebuilt


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("week,episode", [("bf", "UNDERTOW"), ("b6", "IRIS")])
def test_full_sequence(client, observation, filed, week, episode, legacy, monkeypatch):
    # In addition to the heal captures, replay the complete pre-heal DAG.
    # Reproject learn-time AX snapshots for unsaved steps. Include the
    # original pixels only for the playlist, trim, toolbar and preset list.
    skill, ctx, sequence = json.loads(gzip.decompress((ROOT / "sequence.json.gz").read_bytes()))
    views = filed[2]
    if not legacy:
        skill = recompile(skill, ctx, sequence, views)
    events = []
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    trim = capture(views, week + "1")
    frame = trim["window_frame"]
    tree = week + "2"
    looks = {
        5: trim,
        10: capture(views, "ee10", tree),
        11: capture(views, "bf2", tree),
        12: capture(views, "ee15", tree),
        13: capture(views, "ee18" if week == "bf" else tree, tree),
    }
    for num, obs in sequence.items():
        i = int(num)
        box = obs["window_frame"]
        if box["w"] == 1024:
            for node in obs["ax_tree_json"]["nodes"]:
                if rect := node.get("frame"):
                    for k in "xy":
                        rect[k] += frame[k] - box[k]
            obs["window_frame"] = obs["ax_tree_json"]["window_frame"] = frame
            obs["window_number"] = trim["window_number"]
            obs["window_image_size"] = trim["window_image_size"]
        size = obs["window_image_size"]
        image = Image.new("RGB", (size["w"], size["h"]))
        tile = obs.pop("tile", None)
        if i == 6:
            # Weekly-19 saved only the measurement on this no-call step.
            # Weekly-11 retained both real post-trim cross-clip press crops.
            view = correction_view(week == "b6", "approved")
            image.paste(decode_image(view["window_b64"]))
        elif tile:
            with Image.open(ROOT / f"ee{i}.webp") as patch:
                image.paste(patch, tile)
        looks[i if i < 10 else i - 5] = encode(obs, image)

    assert resolve(skill["steps"][5], looks[6], ["phash"]) is None

    class Sequence(PhaseReplay):
        def snapshot(self):
            return self.look(looks[self.stage + 1])

        def act(self, p):
            if p["step_id"].endswith("_select_all"):
                return True
            if p["step_id"] != f"s{self.stage + 1}":
                return False
            self.stage += 1
            if self.stage == 26:
                assert p["text"] == episode
            return True

    daemon = Sequence(observation, views, tree, week)
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    with client.websocket_connect("/ws") as ws:
        screen = dict(frame=dict(x=0, y=0, w=1400, h=900), scale=1, is_main=True)
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]))
        result = daemon.run(
            client,
            ws,
            task_id="weekly",
            skill_id=skill["skill_id"],
            prompt="Weekly edit",
            parameters=dict(episode=episode, output_name="weekly-" + episode.lower()),
            max_steps=40,
            selector_signals=SIGNALS,
            allow_heal=True,
        )
    assert result["ok"], (daemon.stage, result["error"])
    assert daemon.checked == ["s11", "s13"]
    assert result["telemetry"]["vlm_calls"] == 0 and daemon.stage == 31
    assert next(row for row in result["steps"] if row["step_id"] == "s6")["resolved_by"] == "relative_xy"
    assert any(
        name == "drag_grip_verification" and data["step_id"] == "s6"
        and data["method"] == "measured_landing" and data["verified"]
        for name, data in events
    )


async def test_repaired_trim_keeps_verified_edge(filed):
    from unittest.mock import AsyncMock

    skill, ctx, views = filed
    before = capture(views, "bf1")
    ex = executor((skill, ctx), before)
    step = ex.skill["steps"][0]
    repaired = Target(403.968, 574.8, drop=Target(347.2384, 574.8))
    ex.run.session.halo = AsyncMock()
    ex.run.options["persist_heal"] = False
    ex.run.usage = dict(heals=0)
    ex.model_repair = AsyncMock(return_value=(Trace(step, before, repaired), "caution", False, None))
    await ex.heal(step, step, 1, may_dismiss=False)
    ex.run.obs = capture(views, "b61")
    target = ex.target(step, SIGNALS)
    assert target.media_edge and target.x == pytest.approx(439.968)


def shifted(obs, *, shorter=0, down=0):
    image = decode_image(obs["window_b64"])
    image.paste(image.crop((192, 614, 540, 750)), (192, 614 + down))
    image.paste(image.crop((372, 614, 540, 750)), (372 - shorter, 614))
    return encode(obs, image)


@pytest.mark.parametrize("shorter,down", [(6, 3), (3, 0), (1, 0)])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("phase", ["bf2", "ee13"])
async def test_short_trim_is_not_a_corner(filed, shorter, down, compiled, phase):
    skill, ctx, views = filed
    _, hover, drag = skill["steps"][:3]
    if shorter == 3:
        drag["relative_window_xy"] = [0.3305, 0.737]
    if not compiled:
        ctx.pop("media_edges")
    before, after = [
        shifted(capture(views, name, "ee10"), shorter=shorter, down=down) for name in ("ee10", phase)
    ]
    mark = global_point(before["window_frame"], *drag["relative_window_xy"])
    live = structure.learn_edge(before, mark, approach=True, ring_only=True)
    assert live["edge"] == pytest.approx(346 - shorter * 0.8)
    assert structure.ring_at(after, (338.5 - shorter * 0.8, 531.5 + down * 0.8))
    ex = executor((skill, ctx), after)
    ex.hover_reference = before, trace(hover, before, ctx)
    # Even a wider learned diff box must not bypass a failed trim check.
    expected = dict(start=[19.2, 16.8]) if phase == "ee13" else ctx["hover_reveals"]["s11"]
    assert await ex.revealed_target(drag, expected, SIGNALS, 3, redwell=False) is None


@pytest.mark.parametrize("fault", ["scale", "stroke", "empty", "height", "width", "absent", "release"])
async def test_legacy_alignment(filed, fault):
    skill, ctx, views = filed
    trim, hover, drag = skill["steps"][:3]
    edge = ctx["media_edges"]["s5"]
    if fault == "absent":
        ctx.pop("media_edges")
    elif fault == "scale":
        edge["scale"] = 33.5
        edge["head"] = (347.2 - edge["origin"]) / edge["scale"]
    elif fault in ("stroke", "empty"):
        edge[fault] = [240, 240, 240]
    elif fault == "release":
        trim["to_offset"]["dx"] += 3
    else:
        edge["frame"][fault[0]] += 2
    before, after = capture(views, "ee10"), capture(views, "bf2", "ee10")
    ex = executor((skill, ctx), after)
    ex.hover_reference = before, trace(hover, before, ctx)
    assert await ex.revealed_target(drag, ctx["hover_reveals"]["s11"], SIGNALS, 3, redwell=False) is None


async def test_noncorner_can_redwell(filed, monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from handiwork_core.compiler import skill_executor
    from handiwork_core.grounding.hover_reveal import HoverReveal

    skill, ctx, views = filed
    _, hover, drag = skill["steps"][:3]
    before = capture(views, "ee10")
    drag["relative_window_xy"] = [350 / 1024, 502 / 680]
    hover["relative_window_xy"] = drag["relative_window_xy"]
    mark = dict(x=343, y=525, w=14, h=14)
    reveal = HoverReveal(350, 532, {-1: mark}, before["window_frame"])
    detect = Mock(side_effect=[None, reveal])
    monkeypatch.setattr(skill_executor, "hover_reveal", detect)
    ex = executor((skill, ctx), before)
    ex.hover_reference = before, trace(hover, before, ctx)
    ex.run.execute, ex.run.refresh, ex.run.settle_tree = AsyncMock(), AsyncMock(), AsyncMock()
    target = await ex.revealed_target(drag, ctx["hover_reveals"]["s11"], SIGNALS, 3)
    assert detect.call_count == 2 and ex.run.execute.await_count == 1
    assert target and not target.ring_grip and target.x == 350


def test_ambiguous_learning(filed, monkeypatch):
    _, _, views = filed
    before = capture(views, "ee5")
    rulers = list(structure.replay_rulers(before, decode_image(before["window_b64"]), None))
    monkeypatch.setattr(structure, "replay_rulers", lambda *_: rulers * 2)
    assert structure.learn_edge(before, (404.7872, 574), approach=False) is None


@pytest.mark.parametrize("shift", [-2.5, -1.6, 1.6, 2.5])
def test_thick_phase(filed, shift):
    _, _, views = filed
    _, thick = gesture_pair(views, "9136", ROOT.parent / "weekly-18", "s34")
    aim = (321.5, 532.4)
    box = structure.ring_at(thick, (aim[0] + shift, aim[1]))
    assert box["w"] == 17 and center(box) == pytest.approx(aim, abs=0.5)
    image = decode_image(thick["window_b64"])
    changed = image.copy()
    changed.paste("white", (411, 626, 413, 628))
    assert runner.pulsing_grip(image, changed, thick["window_frame"], Target(*aim))
    changed.paste("white", (401, 627, 403, 629))
    assert not runner.pulsing_grip(image, changed, thick["window_frame"], Target(*aim))


@pytest.mark.parametrize("down", [2, 3])
async def test_shifted_track_correction(filed, down):
    skill, ctx, views = filed
    rebuild(skill, ctx, views)
    hover, drag = skill["steps"][-2:]
    before, after = [shifted(capture(views, name), down=down) for name in ("ee15", "ee18")]
    ex = executor((skill, ctx), after)
    ex.hover_reference = before, trace(hover, before, ctx)
    grip = Target(338, 531.4 + down * 0.8, drop=Target(310, 533), media_edge=ctx["media_edges"]["s10"])
    ex.last_ring = "s11", before, grip
    target = await ex.revealed_target(drag, ctx["hover_reveals"]["s13"], SIGNALS, 5, redwell=False)
    assert target and target.ring_grip and target.y == pytest.approx(grip.y, abs=0.6)


@pytest.mark.parametrize("index", [1, 2, 3])
async def test_heal_invalidates_dependent_rings(filed, index):
    from unittest.mock import AsyncMock

    skill, ctx, views = filed
    rebuild(skill, ctx, views)
    before = capture(views, ["ee5", "ee10", "ee13", "ee15"][index])
    ex = executor((skill, ctx), before)
    step = ex.skill["steps"][index]
    ex.run.session.halo = AsyncMock()
    ex.run.options["persist_heal"] = False
    ex.run.usage = dict(heals=0)
    ex.model_repair = AsyncMock(return_value=(trace(step, before, ctx), "caution", False, None))
    await ex.heal(step, step, index + 1, may_dismiss=False)
    assert ("s11" in ex.context["ring_grips"]) == (index == 3)
    assert "s13" not in ex.context["ring_corrections"]


async def test_verify_hover_cannot_repair_drag(filed):
    from unittest.mock import AsyncMock, Mock

    from handiwork_core.contracts import CoreError

    skill, ctx, views = filed
    ex = executor((skill, ctx), capture(views, "0e1"))
    step = ex.skill["steps"][-1]
    assert step["step_id"] == "s13" and step["action"] == "drag"
    run = ex.run
    run.limit = Mock()
    run.model_include = Mock(return_value=["ax_tree", "window"])
    run.refresh, run.settle_tree, run.execute = AsyncMock(), AsyncMock(), AsyncMock()
    run.model = AsyncMock(return_value=dict(action="hover", x=0.3156, y=0.7368, done=False, dismiss=False))
    with pytest.raises(CoreError, match="HEAL_ACTION_CHANGED"):
        await ex.model_repair(step, 5, may_dismiss=False)
    run.execute.assert_not_awaited()
