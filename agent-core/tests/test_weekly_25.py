"""Attempt 25. All three stored skill revisions and contexts, all 36 learning
answers and the model's look for each, both moved heal screens and the s12
dispatch crops. Window JPEGs and AX are original. Omit cursor crops and
capture IDs.

Reconstruction limits: the replays saved only the two moved heal screens.
Every other replay look is a learning look. Week 2 reuses the learning
window. The moved window translates it by (36, 30), pads it to the heals'
851 px height and keeps the stale Qt frames the heals show (`stale`). So the
replayed s11 lands where learning's s13 did, and the clip is EMBER's
thumbnail. Pulse phases are the learning captures, and the hover's pulse
samples are not reproduced.
"""

import gzip
import json
import math
from copy import deepcopy
from pathlib import Path

import pytest
from test_service import send
from test_weekly_11 import encode
from test_weekly_14 import translate
from test_weekly_21 import Sequence

from handiwork_core import runner
from handiwork_core.compiler import skill_executor
from handiwork_core.compiler.skill_compiler import Trace
from handiwork_core.compiler.skill_executor import SkillExecutor
from handiwork_core.contracts import CoreError
from handiwork_core.grounding import gesture_structure as structure
from handiwork_core.grounding import hover_reveal as reveal
from handiwork_core.grounding.hybrid_grounder import Target, center, decode_image, global_point, nodes

FIXTURES = Path(__file__).parent / "fixtures"
MOVED = 36, 30
EPISODES = {False: "UNDERTOW", True: "IRIS"}


@pytest.fixture(scope="module")
def archive():
    with gzip.open(FIXTURES / "weekly-25.json.gz") as f:
        return json.load(f)


def stale(node):
    """Qt kept the timeline's QML frames (track headers, ruler labels, the
    clip tooltip) where they were before the window moved (both heals)."""
    box = node.get("frame") or {}
    return (
        node["role"] in {"AXStaticText", "AXButton", "AXSlider"} and box.get("y", 0) >= 500 and box["x"] < 470
    )


def moved_view(view, heal):
    view = deepcopy(view)
    for node in nodes(view):
        if (
            (box := node.get("frame"))
            and not stale(node)
            and node["role"] not in {"AXMenuBar", "AXMenuBarItem"}
        ):
            box["x"] += MOVED[0]
            box["y"] += MOVED[1]
    frame = heal["window_frame"]
    view["window_frame"] = view["ax_tree_json"]["window_frame"] = frame
    view["window_number"] = heal["window_number"]
    if view["window_image_size"] != heal["window_image_size"]:
        # The replay windows are one point taller. Pad the bottom without
        # stretching the original UI.
        canvas = decode_image(heal["window_b64"])
        canvas.paste(decode_image(view["window_b64"]))
        view = encode(view | dict(window_image_size=heal["window_image_size"]), canvas)
    return view


def replay_looks(archive, moved=False):
    views, heal = archive["views"], archive["heals"][0]
    # The first look per compiled action and the end look. Learning's s10
    # and s11 hovers and the held s12 drag were compressed away.
    looks = views[:10] + views[13:35]
    return [moved_view(v, heal) for v in looks] if moved else looks


def play(client, observation, skill, looks, monkeypatch, episode):
    daemon = Sequence(observation, looks, skill["steps"])
    events = []
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    result = daemon.play(client, episode, skill_id=skill["skill_id"])
    assert result["telemetry"]["vlm_calls"] == result["telemetry"]["heals"] == 0
    assert not any(name in {"replay_resolve_failed", "gesture_changed"} for name, _ in events)
    assert not any(e["payload"]["step_id"].endswith("_redwell") for e in executed(daemon))
    return result, daemon


def executed(daemon):
    return [e for e in daemon.messages if e["type"] == "execute_step"]


def fade(daemon):
    return next(e["payload"] for e in executed(daemon) if e["payload"]["step_id"] == "s13")


def stored(client, revision):
    skill, ctx = deepcopy(revision)
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    return skill, ctx


# The rim each look shows after the replayed s12 hover, window-relative.
RIM = 321.5, 502.4


def dispatch_look(archive, name):
    """The s12 look the runner rechecked before pressing: the model's look
    with the saved dispatch crop in place."""
    view, record = archive["views"][11], archive["gesture"]
    image = decode_image(view["window_b64"])
    image.paste(decode_image(record[name]["png"]), tuple(record[name]["crop_px"][:2]))
    return encode(view, image)


def relearn(client, observation, archive, monkeypatch):
    stored, _ = archive["revisions"][0]
    answers, views = archive["answers"], archive["views"]
    # One look per executed action. The held s12 drag and the s12 hover
    # were answered on the same stage, as were the two closing answers.
    looks = views[:11] + [dispatch_look(archive, "approved")] + views[13:35]
    executed = [a for i, a in enumerate(answers[:34]) if i != 11]
    steps = [dict(step_id=f"s{i}", action=a["action"]) for i, a in enumerate(executed, 1)]
    responses = iter(enumerate(answers))
    events = []

    class Learn(Sequence):
        held = False

        def respond(self, ws, env):
            if env["type"] == "flight_path_preview" and self.stage == 11 and not self.held:
                self.held = True
                self.looks[11] = dispatch_look(archive, "fresh")
            super().respond(ws, env)

        def act(self, p):
            if p["action"] == "type":
                self.typed_values.append(p["text"])
            self.stage += 1
            return True

    async def recorded(run):
        i, answer = next(responses)
        if i == 35:
            looks[daemon.stage] = views[35]
        return runner.clean_action(answer)

    daemon = Learn(observation, looks, steps)
    with monkeypatch.context() as patch:
        # The recorded answers after s12 followed its real refusal. Round 28 accepts that press
        # (another pulse phase of the revealed ring, `revealed_ring_holds`; test_s12_rim_centre),
        # so the replayed learning keeps the refusal it actually met.
        patch.setattr(runner, "revealed_ring_holds", lambda *a: False)
        patch.setattr(runner.Run, "model", recorded)
        patch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
        result = daemon.play(client, "EMBER")
    assert result["compiled"] and next(responses, None) is None
    skill, ctx, _ = client.portal.call(client.app.state.service.store.lookup, views[0]["bundle_id"], "weekly")
    return skill, ctx, events


@pytest.mark.parametrize("moved", [False, True], ids=["week_2", "moved"])
def test_stored_skill_replays(client, observation, archive, monkeypatch, moved):
    skill, ctx = stored(client, archive["revisions"][0])
    assert "ring_corrections" not in ctx and ctx["hover_reveals"]["s13"] == {"start": [16.0, 15.2]}
    looks = replay_looks(archive, moved)
    _, daemon = play(client, observation, skill, looks, monkeypatch, EPISODES[moved])
    frame, press = looks[12]["window_frame"], fade(daemon)
    # Not the stored clipped-box press (318.4, 504.4): the live rim's centre.
    assert (press["x"] - frame["x"], press["y"] - frame["y"]) == pytest.approx(RIM, abs=0.6)
    offset = skill["steps"][12]["to_offset"]
    assert (press["to_x"] - press["x"], press["to_y"] - press["y"]) == pytest.approx(
        (offset["dx"], offset["dy"])
    )


@pytest.fixture(scope="module")
def relearned():
    """One relearn per module, shared by the tests that replay or mutate it."""
    return {}


def relearned_skill(client, observation, archive, monkeypatch, cache):
    if "skill" not in cache:
        cache["skill"], cache["ctx"], cache["events"] = relearn(client, observation, archive, monkeypatch)
    skill, ctx = deepcopy(cache["skill"]), deepcopy(cache["ctx"])
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    return skill, ctx


def test_relearned_evidence(client, observation, archive, monkeypatch, relearned):
    skill, ctx = relearned_skill(client, observation, archive, monkeypatch, relearned)
    # The resolver now grips s12's rim centre (test_s12_rim_centre), but this
    # reconstruction has no hover pulse samples, so the held press and the
    # recorded answers that followed it still replay as they did.
    assert [(n, e["step_id"], e["reason"]) for n, e in relearned["events"] if n == "gesture_changed"] == [
        ("gesture_changed", "s12", "grip.pixel_patch")
    ]
    original = archive["revisions"][0][0]["steps"]
    assert [(s["step_id"], s["action"]) for s in skill["steps"]] == [
        (s["step_id"], s["action"]) for s in original
    ]
    learned = ctx["ring_corrections"]["s13"]
    # The fitted rim's centre in learning, bound to s11's measured landing.
    assert (learned["x"], learned["y"]) == pytest.approx(RIM, abs=0.6)
    assert learned["x"] - learned["landed_x"] == pytest.approx(-3.7, abs=0.6)
    assert learned["source"] == "s11" and learned["duration"] == 6 and learned["diameter"] == 17


@pytest.mark.parametrize("moved", [False, True], ids=["week_2", "moved"])
def test_relearned_skill_replays(client, observation, archive, monkeypatch, relearned, moved):
    skill, _ = relearned_skill(client, observation, archive, monkeypatch, relearned)
    looks = replay_looks(archive, moved)
    _, daemon = play(client, observation, skill, looks, monkeypatch, EPISODES[moved])
    frame, press = looks[12]["window_frame"], fade(daemon)
    assert (press["x"] - frame["x"], press["y"] - frame["y"]) == pytest.approx(RIM, abs=0.6)
    offset = skill["steps"][12]["to_offset"]
    assert (press["to_x"] - press["x"], press["to_y"] - press["y"]) == pytest.approx(
        (offset["dx"], offset["dy"])
    )


class Refusing(Sequence):
    """Accept the redwell hover. Record a heal and stop there."""

    def act(self, p):
        if p["step_id"].endswith("_redwell"):
            return True
        return super().act(p)


def refused(client, observation, skill, looks, monkeypatch):
    healed = []

    async def heal(self, step, original, index, **kw):
        healed.append(step["step_id"])
        raise CoreError("HEAL_DISABLED")

    monkeypatch.setattr(SkillExecutor, "heal", heal)
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: None)
    daemon = Refusing(observation, looks, skill["steps"])
    with client.websocket_connect("/ws") as ws:
        screen = dict(frame=dict(x=0, y=0, w=1400, h=900), scale=1, is_main=True)
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]))
        result = daemon.run(
            client,
            ws,
            task_id="weekly",
            prompt="Weekly edit",
            selector_signals=["ax", "phash", "relative_xy"],
            parameters=dict(episode="IRIS", output_name="weekly-iris"),
            max_steps=40,
            allow_heal=True,
            skill_id=skill["skill_id"],
        )
    assert not result["ok"]
    return healed, daemon


FAULTS = ["missing", "elsewhere", "track", "duration", "diameter"]


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("which", ["stored", "relearned"])
def test_refuses_other_handle(client, observation, archive, monkeypatch, relearned, which, fault):
    if which == "stored":
        skill, ctx = deepcopy(archive["revisions"][0])
        if fault in {"duration", "diameter"}:
            # The stored skill derives these from s5's trim and s10's ring
            # (revealed_correction). Falsify what it derived.
            derive = SkillExecutor.revealed_correction

            def falsified(self, steps, i, edges):
                learned = derive(self, steps, i, edges)
                if learned:
                    learned |= dict(duration=5) if fault == "duration" else dict(diameter=30)
                return learned

            monkeypatch.setattr(SkillExecutor, "revealed_correction", falsified)
    else:
        skill, ctx = deepcopy(relearned_skill(client, observation, archive, monkeypatch, relearned))
    looks = replay_looks(archive, moved=True)
    step, learned = skill["steps"][12], ctx.get("ring_corrections", {}).get("s13")
    if fault == "missing":
        looks[12] = looks[11]  # the hover revealed nothing
    elif fault == "elsewhere":
        # The rim is not where this episode's landing puts it: beyond the
        # learned mark for the stored skill, 4 pt for the relearned one.
        if learned:
            learned["x"] += 4
        else:
            step["relative_window_xy"][0] += 10 / 1024
    elif fault == "track":
        if learned:
            learned["y"] += 30
        else:
            step["relative_window_xy"][1] += 30 / 681
    elif learned and fault == "duration":
        learned["duration"] = 5
    elif learned:
        learned["diameter"] = 30
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    healed, daemon = refused(client, observation, skill, looks, monkeypatch)
    assert healed == ["s13"]
    assert not any(e["payload"]["step_id"] == "s13" for e in executed(daemon))


def test_stale_tooltip_frame_breaks_the_diff(archive):
    """A1: the moved hover's diff is broad only because Qt's clip tooltip
    frame did not move with the window."""
    views, heal = archive["views"], archive["heals"][0]
    hover = Target(*global_point(heal["window_frame"], 0.3163, 0.7354))
    stale_pair = [moved_view(views[i], heal) for i in (14, 15)]
    # The same looks with every frame moved, the tooltip's included.
    fresh = [
        obs | dict(ax_tree_json=translate(views[i], heal)["ax_tree_json"])
        for i, obs in zip((14, 15), stale_pair, strict=True)
    ]
    found = reveal.hover_reveal(fresh[0], fresh[1], hover)
    assert list(found.boxes) == [-1] and not found.broad_change
    assert center(found.boxes[-1]) == pytest.approx((354.4, 564.4), abs=1)
    missed = reveal.hover_reveal(stale_pair[0], stale_pair[1], hover)
    assert not missed.boxes and missed.broad_change


@pytest.mark.parametrize("index", [0, 1])
def test_real_heal_screens(archive, index, relearned, client, observation, monkeypatch):
    """The two moved heal screens show the rim where the landing puts it.
    Their pre-hover looks were not saved: the baseline is the heal screen
    with learning's pre-hover tile in place of the rim."""
    _, ctx = relearned_skill(client, observation, archive, monkeypatch, relearned)
    heal = archive["heals"][index]
    frame = heal["window_frame"]
    image = decode_image(heal["window_b64"])
    before = decode_image(moved_view(archive["views"][14], heal)["window_b64"])
    k = heal["window_image_size"]["w"] / frame["w"]
    tile = tuple(round(v * k) for v in (RIM[0] - 14, RIM[1] - 12, RIM[0] + 14, RIM[1] + 12))
    image.paste(before.crop(tile), tile[:2])
    baseline = encode(heal, image)
    learned = ctx["ring_corrections"]["s13"]
    # The replayed s11 landed where learning's did (window-relative).
    aim = frame["x"] + learned["x"], frame["y"] + learned["y"]
    rim = structure.landed_ring(baseline, heal, aim, learned)
    assert rim and structure.fits_ring(
        rim, [learned["diameter"]] * 2, structure.ring_limits(learned["diameter"])
    )
    x, y = center(rim)
    assert (x - frame["x"], y - frame["y"]) == pytest.approx((321.5, 501.7), abs=0.6)
    # The regrip's edge proof holds on the real screen (verified_regrip).
    source = ctx["media_edges"]["s10"]
    proof = source | dict(
        interior=True, trimmed=learned["duration"], inset=x - frame["x"] - source["edge"],
        down=y - frame["y"] - source["top"],
    )
    corner = structure.locate_edge(heal, (x, y), proof)
    assert corner and math.dist(corner, (x, y)) <= 1 and structure.inside_corner((x, y), corner, proof)
    # The model's healed press, persisted by attempt 25, was 0.8 pt away.
    healed = global_point(frame, *archive["revisions"][1][0]["steps"][12]["relative_window_xy"])
    assert math.dist(healed, (x, y)) < 1.5
    # A tile without the rim reveals nothing.
    assert structure.landed_ring(baseline, baseline, aim, learned) is None


def test_s12_rim_centre(archive):
    """A3: the learner's press was the centre of a diff box clipped by the
    tooltip, on the rim of the small phase. It is still refused. The rim's
    own centre, which the resolver now grips, passes both ways."""
    approved, fresh = (dispatch_look(archive, name) for name in ("approved", "fresh"))
    hover = Trace(dict(action="hover"), archive["views"][10], Target(338.432, 532.52))
    box = dict(x=328.0, y=526.8, w=13.6, h=15.2)

    def change(point, start, end):
        target = Target(*point, reveal_box=box, drop=Target(point[0] - 30.4, point[1] - 1.5))
        details = {}
        reason = runner.gesture_change(start, end, target, hover_samples=(hover, [start]), details=details)
        return reason, details.get("hover_failure")

    press = center(box)
    assert archive["gesture"]["reason"] == "grip.pixel_patch" and archive["gesture"]["point"] == list(press)
    assert change(press, approved, fresh) == ("grip.pixel_patch", "core_changed")
    for start, end in ((approved, fresh), (fresh, approved)):
        point = reveal.rim_centre(start, box)
        assert point == pytest.approx((338.6, 531.4), abs=0.3)
        assert change(point, start, end) == (None, None)
    # Round 28: the rim centre is proven by fitting the ring, even without the hover's samples.
    target = Target(*point, reveal_box=box, drop=Target(point[0] - 30.4, point[1] - 1.5))
    assert runner.gesture_change(approved, fresh, target) is None
    # No rim inside the mark: keep the mark's centre.
    assert reveal.rim_centre(fresh, dict(x=200.0, y=600.0, w=13.6, h=15.2)) is None
    # A mark already centred on the rim is kept as it is.
    assert reveal.rim_centre(fresh, dict(x=point[0] - 7, y=point[1] - 7.5, w=14, h=15)) is None


@pytest.mark.parametrize("frame_y", [-1008, 1546, 40.3])
def test_exact_grid_point_pair(monkeypatch, frame_y):
    """A4: rims exactly one point apart on the grid, far from y = 0."""
    monkeypatch.setattr(runner, "pulse_ring", lambda box, frame, aim: box)
    monkeypatch.setattr(runner, "ring_context_matches", lambda *args: True)
    frame = dict(x=-1203.65, y=frame_y, w=1024, h=681)
    aim = Target(frame["x"] + 321.536, frame_y + 501.84)

    def rim(dy):
        return dict(x=aim.x - 6, y=aim.y + dy - 6, w=12, h=12)

    assert runner.pulsing_grip(rim(0.5), rim(-0.5), frame, aim)
    assert not runner.pulsing_grip(rim(0.75), rim(-0.75), frame, aim)


@pytest.mark.parametrize("model_point", ["rim", "clip"])
def test_heal_persists_only_a_point_that_holds(client, observation, archive, monkeypatch, model_point):
    """The first s13 resolution fails. The heal's press is kept only if the
    next replay's reveal check would accept it on this heal's own look."""
    skill, _ = stored(client, archive["revisions"][0])
    looks = replay_looks(archive, moved=True)
    real = structure.landed_ring
    state = dict(first=True)

    def flaky(*args):
        return None if state["first"] else real(*args)

    async def repair(self, step, index, **kw):
        state["first"] = False
        frame = self.run.obs["window_frame"]
        x, y = (
            global_point(frame, 0.3141, 0.7356)
            if model_point == "rim"
            else global_point(frame, 0.300, 0.7356)
        )
        target = Target(x, y, drop=Target(x - 11.1616, y - 1.2258))
        daemon.stage += 1
        return Trace(step, self.run.obs, target), "caution", False, None

    events = []
    monkeypatch.setattr(skill_executor, "landed_ring", flaky)
    monkeypatch.setattr(SkillExecutor, "model_repair", repair)
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append(name))
    daemon = Refusing(observation, looks, skill["steps"])
    result = daemon.play(client, "IRIS", skill_id=skill["skill_id"])
    assert result["telemetry"]["heals"] == 1
    saved, _, _ = client.portal.call(client.app.state.service.store.lookup, skill["bundle_id"], "weekly")
    if model_point == "rim":
        assert saved["version"] == skill["version"] + 1 and "heal_not_persisted" not in events
        assert saved["steps"][12]["relative_window_xy"] == pytest.approx([0.3141, 0.7356], abs=1e-3)
    else:
        assert saved["version"] == skill["version"] and "heal_not_persisted" in events


def heal_once(client, observation, archive, monkeypatch, points, *, flaky, settled=None):
    """Replay the stored skill in the moved window with the first resolution
    of `flaky` failing until the repair. `points(step_id, obs)` gives each
    repair's target; `settled` replaces the look of the s13 repair."""
    skill, _ = stored(client, archive["revisions"][0])
    looks = replay_looks(archive, moved=True)
    if settled:
        # The look at the failure shows no rim yet; the repair's own look does.
        settled, looks[12] = looks[12], looks[11]
    state = dict(first=True)
    module, name = flaky
    real = getattr(module, name)

    def failing_once(*args):
        return None if state["first"] else real(*args)

    async def repair(self, step, index, **kw):
        state["first"] = False
        daemon.stage += 1
        look = settled if settled and step["step_id"] == "s13" else self.run.obs
        return Trace(step, look, points(step["step_id"], look)), "caution", False, None

    events = []
    monkeypatch.setattr(module, name, failing_once)
    monkeypatch.setattr(SkillExecutor, "model_repair", repair)
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    daemon = Refusing(observation, looks, skill["steps"])
    daemon.play(client, "IRIS", skill_id=skill["skill_id"])
    saved, _, _ = client.portal.call(client.app.state.service.store.lookup, skill["bundle_id"], "weekly")
    refused = [kw["step_id"] for name, kw in events if name == "heal_not_persisted"]
    failed = [kw["step_id"] for name, kw in events if name == "replay_resolve_failed"]
    return skill, saved, refused, failed


def rim_point(frame):
    x, y = global_point(frame, 0.3141, 0.7356)
    return Target(x, y, drop=Target(x - 11.1616, y - 1.2258))


def test_heal_holds_drops_the_ring_grip(client, observation, archive, monkeypatch):
    """Gemini r24 1.1: heal() removes a repaired s11 from ring_grips, so the
    check must too. A press 140 pt from the ring is not persisted."""

    def points(key, obs):
        if key == "s11":
            return Target(200.0, 570.0, drop=Target(170.0, 570.0))
        return rim_point(obs["window_frame"])

    skill, saved, refused, failed = heal_once(
        client, observation, archive, monkeypatch, points, flaky=(skill_executor, "new_ring")
    )
    assert failed[0] == "s11" and "s11" in refused
    assert saved["steps"][10]["relative_window_xy"] == skill["steps"][10]["relative_window_xy"]


def test_heal_holds_strips_drag_signals(client, observation, archive, monkeypatch):
    """Gemini r24 1.2: a repaired drop bound to a named control loses the
    old to_offset, as heal() persists it. The landed-ring proof no longer
    applies, and the next replay could not repeat the heal."""

    def points(key, obs):
        target = rim_point(obs["window_frame"])
        button = next(
            n for n in nodes(obs)
            if n["role"] == "AXButton" and n.get("title") and not stale(n) and n["frame"]["y"] > 300
        )
        target.drop = Target(*center(button["frame"]), node=button, signal="ax")
        return target

    skill, saved, refused, failed = heal_once(
        client, observation, archive, monkeypatch, points, flaky=(skill_executor, "landed_ring")
    )
    assert failed == refused == ["s13"] and saved["version"] == skill["version"]


def test_heal_holds_uses_the_settled_look(client, observation, archive, monkeypatch):
    """Gemini r24 1.4: the check runs on the repair's own settled look, not
    on the earlier look where the rim had not appeared yet."""
    skill, saved, refused, failed = heal_once(
        client, observation, archive, monkeypatch, lambda key, obs: rim_point(obs["window_frame"]),
        flaky=(skill_executor, "landed_ring"), settled=True,
    )
    assert failed == ["s13"] and refused == []
    assert saved["version"] == skill["version"] + 1
    assert saved["steps"][12]["relative_window_xy"] == pytest.approx([0.3141, 0.7356], abs=1e-3)


def synthetic_screen(rings, buttons=()):
    """A 400 x 300 pt window at 2x: rims of radius 6 or 7 pt on dark track."""
    from PIL import Image, ImageDraw

    frame = dict(x=0, y=0, w=400, h=300)
    image = Image.new("RGB", (800, 600), (40, 40, 40))
    draw = ImageDraw.Draw(image)
    for (cx, cy), r, shade, width in rings:
        corners = [(cx - r) * 2, (cy - r) * 2, (cx + r) * 2, (cy + r) * 2]
        draw.ellipse(corners, outline=(shade,) * 3, width=width)
    tree = [dict(idx=0, parent=None, depth=0, role="AXWindow", title="w", frame=dict(frame))]
    for i, (title, box) in enumerate(buttons, start=1):
        button = dict(role="AXButton", title=title, frame=box, actions=["AXPress"])
        tree.append(dict(idx=i, parent=0, depth=1) | button)
    obs = dict(
        window_frame=frame, window_image_size=dict(w=800, h=600),
        ax_tree_json=dict(nodes=tree, window_frame=frame, truncated=False),
    )
    return encode(obs, image)


def test_rim_centre_keeps_off_controls_and_panels(monkeypatch):
    """Gemini r24 2: a 36 x 20 reveal holding a round icon over a button
    is never re-aimed onto that button, nor is any ring under a control."""
    close = ("Close", dict(x=97, y=93, w=14, h=14))
    rim = [((104, 100), 7, 230, 3)]
    plain, covered = synthetic_screen(rim), synthetic_screen(rim, [close])
    ring_box = dict(x=93, y=92.5, w=14, h=15)  # 4 pt off the rim's centre
    assert structure.rim_centre(plain, ring_box) == pytest.approx((104, 100), abs=0.6)
    assert structure.rim_centre(covered, ring_box) is None
    assert structure.rim_centre(plain, dict(x=82, y=90, w=36, h=20)) is None
    assert structure.rim_centre(covered, dict(x=82, y=90, w=36, h=20)) is None
    # The rim's centre on the box's right edge is outside it (holds_point).
    assert structure.rim_centre(plain, dict(x=94, y=92.5, w=10, h=15)) is None
    assert structure.rim_centre(plain, dict(x=94.5, y=92.5, w=10, h=15)) == pytest.approx((104, 100), abs=0.6)
    # A fit that does not hold at its own centre is no rim.
    fits = iter([dict(x=98.0, y=94.0, w=12.0, h=12.0), None])
    monkeypatch.setattr(structure, "pulse_ring", lambda *args: next(fits))
    assert structure.rim_centre(plain, ring_box) is None


def test_landed_ring_drops_a_stale_rim():
    """Gemini r24 3: a rim already there, which a seed off its centre
    mistakes for new, is dropped by the refit. A real new rim beside it is
    then the only one, not an ambiguous pair."""
    learned, aim = dict(box=[20, 20]), (103, 100)
    before = synthetic_screen([((104, 100), 6, 170, 2)])
    brighter = ((103.5, 100), 6, 235, 3)
    assert structure.landed_ring(before, synthetic_screen([brighter]), aim, learned) is None
    shown = synthetic_screen([brighter, ((98, 106), 6, 235, 3)])
    rim = structure.landed_ring(before, shown, aim, learned)
    assert rim and center(rim) == pytest.approx((98, 106), abs=0.6)


def test_revealed_correction_needs_a_ring_diff(archive):
    """Gemini r24 4: an older skill's learned reveal must be the ring's
    own diff box. A hover panel's box is no bound for the rim."""
    from types import SimpleNamespace

    skill, ctx = deepcopy(archive["revisions"][0])
    real = SkillExecutor(SimpleNamespace(), deepcopy(skill), deepcopy(ctx), "weekly").regrips["s13"]
    assert real["box"] == [16.0, 15.2] and real["diameter"] == 16.0
    for box in ([38, 36], [16, 30], [6, 6]):
        ctx["hover_reveals"]["s13"]["start"] = box
        assert "s13" not in SkillExecutor(SimpleNamespace(), deepcopy(skill), deepcopy(ctx), "weekly").regrips


def test_live_rim_off_the_aim_blocks_older_phases(monkeypatch, archive):
    """Gemini r24 nit 1: no rim landed in the live look, but one is there
    3 pt off the aim (where landed_ring also looked). An older pulse sample
    must not stand in for it."""
    from types import SimpleNamespace

    skill, ctx = deepcopy(archive["revisions"][0])
    shown, older = dict(window_b64="live"), dict(window_b64="older")
    aim = (300.0, 500.0)
    run = SimpleNamespace(obs=shown)
    executor = SkillExecutor(run, skill, ctx, "weekly")
    learned = executor.regrips["s13"]
    seen = []
    grip = SimpleNamespace(media_edge={})
    monkeypatch.setattr(executor, "ring_retry_basis", lambda *args: (grip, aim, None))
    monkeypatch.setattr(runner, "same_hover_view", lambda a, b: True)

    def landed(baseline, sample, at, learned):
        seen.append(sample["window_b64"])
        return None if sample is shown else dict(x=294.0, y=494.0, w=12.0, h=12.0)

    monkeypatch.setattr(skill_executor, "landed_ring", landed)
    monkeypatch.setattr(
        skill_executor, "ring_at", lambda obs, point: point == (aim[0] + 3, aim[1] - 3) and dict(w=12)
    )
    monkeypatch.setattr(skill_executor, "verified_regrip", lambda *args: None)
    entry = SimpleNamespace(observation=dict(window_b64="before"), target=None)
    step = skill["steps"][12]
    assert executor.retry_ring_target(step, entry, learned, ["relative_xy"], [(None, older)]) is None
    assert seen == ["live"]
