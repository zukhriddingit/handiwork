"""Attempt 26. The stored skill and context, all 34 learning answers and the
model's look for each. Window JPEGs and AX are original. Omit cursor crops
and capture IDs.

The real week-3 run (moved window) stopped at s12 with USER_ABORT: the core
dispatched the drag, but the daemon's WindowServer release fallback refused
an AXStaticText at the drop. That node was the clip tooltip left by s7's trim
drag, whose Qt frame did not move with the window (round 25, B1). Offline we
replay the core's side: every check up to the dispatch of each step, and the
steps after s12 as the next replay would run them once the release lands.

Reconstruction limits: the replays saved no looks at all. Every replay look
is a learning look. Week 2 reuses the learning window. The moved window
translates it by (36, 30) to the frame the replay's points imply
(36, 60, 1024, 681), pads one pixel row at the bottom (the replay windows are
one point taller) and keeps Qt's stale timeline frames (`stale`), the s7
tooltip's included. The export sheet moves with the window. Pulse phases are
the learning captures, and the hover's pulse samples are not reproduced. The
daemon's release judgement is not part of this test (DragTests covers it).
"""

import gzip
import json
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image
from test_service import send
from test_weekly_11 import encode
from test_weekly_21 import Sequence

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace
from handiwork_core.compiler.skill_executor import SkillExecutor
from handiwork_core.grounding.hybrid_grounder import Target, decode_image, drag_hit, nodes

FIXTURES = Path(__file__).parent / "fixtures"
MOVED = 36, 30
MOVED_FRAME = dict(x=36, y=60, w=1024, h=681)
EPISODES = {False: "UNDERTOW", True: "IRIS"}
# The moved s12 drop, the release the daemon refused (daemon.log line 514).
MOVED_DROP = 360.10592, 564.0470284371328


@pytest.fixture(scope="module")
def archive():
    with gzip.open(FIXTURES / "weekly-26.json.gz") as f:
        return json.load(f)


def stale(node):
    """Qt kept the timeline's QML frames (track headers, ruler labels, the
    clip tooltip) where they were before the window moved (attempt 25's
    moved heal screens)."""
    box = node.get("frame") or {}
    return (
        node["role"] in {"AXStaticText", "AXButton", "AXSlider"} and box.get("y", 0) >= 500 and box["x"] < 470
    )


def moved_view(view):
    view = deepcopy(view)
    for node in nodes(view):
        if (
            (box := node.get("frame"))
            and not stale(node)
            and node["role"] not in {"AXMenuBar", "AXMenuBarItem"}
        ):
            box["x"] += MOVED[0]
            box["y"] += MOVED[1]
    frame = dict(view["window_frame"])
    if frame["w"] != 1024:
        # The export sheet moves with its window and keeps its size.
        frame["x"] += MOVED[0]
        frame["y"] += MOVED[1]
        view["window_frame"] = view["ax_tree_json"]["window_frame"] = frame
        return view
    view["window_frame"] = view["ax_tree_json"]["window_frame"] = dict(MOVED_FRAME)
    image = decode_image(view["window_b64"])
    height = round(image.width * MOVED_FRAME["h"] / MOVED_FRAME["w"])
    canvas = Image.new("RGB", (image.width, height))
    canvas.paste(image)
    # Repeat the last row: the original UI is neither stretched nor shifted.
    canvas.paste(image.crop((0, image.height - 1, image.width, image.height)), (0, image.height))
    return encode(view | dict(window_image_size=dict(w=image.width, h=height)), canvas)


def replay_looks(archive, moved=False):
    views = archive["views"]
    # One look per compiled action and the end look. Views 12 and 13 were
    # both taken after s12 (the model asked to look again); 32 and 33 after s31.
    looks = views[:12] + views[13:33]
    return [moved_view(v) for v in looks] if moved else looks


def play(client, observation, skill, looks, monkeypatch, episode):
    daemon = Sequence(observation, looks, skill["steps"])
    events = []
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    result = daemon.play(client, episode, skill_id=skill["skill_id"])
    assert result["telemetry"]["vlm_calls"] == result["telemetry"]["heals"] == 0
    assert not any(
        name in {"replay_resolve_failed", "gesture_changed", "heal_not_persisted"} for name, _ in events
    )
    assert not any(e["payload"]["step_id"].endswith("_redwell") for e in executed(daemon))
    return result, daemon


def executed(daemon):
    return [e for e in daemon.messages if e["type"] == "execute_step"]


def fade(daemon):
    return next(e["payload"] for e in executed(daemon) if e["payload"]["step_id"] == "s12")


def stored(client, revision):
    skill, ctx = deepcopy(revision)
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    return skill, ctx


def relearn(client, observation, archive, monkeypatch):
    answers, views = archive["answers"], archive["views"]
    # One look per stage. Answers 12 and 13 were given at the same stage, as
    # were 32 and 33; each pair's second look is swapped in for its answer.
    looks = views[:13] + views[14:33]
    original = archive["revisions"][0][0]["steps"]
    steps = [dict(step_id=s["step_id"], action=s["action"]) for s in original]
    responses = iter(enumerate(answers))

    class Learn(Sequence):
        def act(self, p):
            if p["action"] == "type":
                self.typed_values.append(p["text"])
            self.stage += 1
            return True

    async def recorded(run):
        i, answer = next(responses)
        if i in (13, 33):
            looks[daemon.stage] = views[i]
        return runner.clean_action(answer)

    daemon = Learn(observation, looks, steps)
    with monkeypatch.context() as patch:
        patch.setattr(runner.Run, "model", recorded)
        patch.setattr(runner, "log_event", lambda name, **kw: None)
        result = daemon.play(client, "EMBER")
    assert result["compiled"] and next(responses, None) is None
    skill, ctx, _ = client.portal.call(client.app.state.service.store.lookup, views[0]["bundle_id"], "weekly")
    return skill, ctx


@pytest.fixture(scope="module")
def relearned():
    """One relearn per module, shared by the tests that replay it."""
    return {}


def relearned_skill(client, observation, archive, monkeypatch, cache):
    if "skill" not in cache:
        cache["skill"], cache["ctx"] = relearn(client, observation, archive, monkeypatch)
    skill, ctx = deepcopy(cache["skill"]), deepcopy(cache["ctx"])
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    return skill, ctx


def check_fade(skill, looks, daemon):
    frame, press = looks[11]["window_frame"], fade(daemon)
    offset = skill["steps"][11]["to_offset"]
    assert (press["to_x"] - press["x"], press["to_y"] - press["y"]) == pytest.approx(
        (offset["dx"], offset["dy"])
    )
    # The handle at the clip's top-right corner, window-relative.
    assert (press["x"] - frame["x"], press["y"] - frame["y"]) == pytest.approx((338.8, 501.5), abs=1.0)
    return press


@pytest.mark.parametrize("moved", [False, True], ids=["week_2", "moved"])
def test_stored_skill_replays(client, observation, archive, monkeypatch, moved):
    skill, ctx = stored(client, archive["revisions"][0])
    assert ctx["hover_reveals"] == {"s12": {"start": [19.2, 16.8]}} and "ring_corrections" not in ctx
    looks = replay_looks(archive, moved)
    _, daemon = play(client, observation, skill, looks, monkeypatch, EPISODES[moved])
    press = check_fade(skill, looks, daemon)
    if moved:
        # The very release attempt 26 refused (to within the replay's grip).
        assert (press["to_x"], press["to_y"]) == pytest.approx(MOVED_DROP, abs=1.0)


@pytest.mark.parametrize("moved", [False, True], ids=["week_2", "moved"])
def test_relearned_skill_replays(client, observation, archive, monkeypatch, relearned, moved):
    skill, _ = relearned_skill(client, observation, archive, monkeypatch, relearned)
    original = archive["revisions"][0][0]["steps"]
    assert [(s["step_id"], s["action"]) for s in skill["steps"]] == [
        (s["step_id"], s["action"]) for s in original
    ]
    looks = replay_looks(archive, moved)
    _, daemon = play(client, observation, skill, looks, monkeypatch, EPISODES[moved])
    check_fade(skill, looks, daemon)


def test_stale_tooltip_covers_the_moved_drop(archive):
    """B1: the AXStaticText at the moved drop is s7's clip tooltip. Its Qt
    frame stayed where the learning window had it, so after the move it
    covers the drop, 36 pt left of and 30 pt above where it is drawn. Week 2's
    drop is clear of it, as the real week-2 release (AXWindow) showed."""
    look = moved_view(archive["views"][11])
    tips = [
        n
        for n in nodes(look)
        if n["role"] == "AXStaticText" and str(n.get("value", "")).startswith("ember.mp4<br>")
    ]
    assert len(tips) == 1
    tip = tips[0]
    assert tip["frame"] == dict(x=357, y=558, w=84, h=32)
    assert tip.get("actions") == ["AXRaise"] and not tip.get("focused") and tip["parent"] == 0
    assert not any(tip.get(k) for k in ("title", "description", "identifier"))
    x, y = MOVED_DROP
    box = tip["frame"]
    assert box["x"] <= x < box["x"] + box["w"] and box["y"] <= y < box["y"] + box["h"]
    # Where Qt draws it: outside the drop.
    assert not (box["x"] + MOVED[0] <= x < box["x"] + MOVED[0] + box["w"])
    week2 = archive["views"][11]
    held = [
        n
        for n in nodes(week2)
        if (b := n.get("frame"))
        and n["role"] != "AXWindow"
        and b["x"] <= MOVED_DROP[0] - MOVED[0] < b["x"] + b["w"]
        and b["y"] <= MOVED_DROP[1] - MOVED[1] < b["y"] + b["h"]
    ]
    assert held == []
    # The core's own drop check ignores unnamed text, stale or not (B2 audit).
    assert drag_hit(look, *MOVED_DROP) is None


class RefusedRelease(Sequence):
    """Answer the first s12 drag as the daemon does when its release check fails."""

    def __init__(self, observation, looks, steps, code):
        super().__init__(observation, looks, steps)
        self.code = code
        self.refused = False

    def respond(self, ws, env):
        p = env["payload"]
        if env["type"] == "execute_step" and p["step_id"] == "s12" and not self.refused:
            self.refused = True
            self.messages.append(env)
            result = dict(
                plan_id=p["plan_id"], step_id="s12", ok=False, elapsed_ms=1500, error_code=self.code
            )
            send(ws, "execution_result", result, env["id"])
            if self.code == "USER_ABORT":
                # A takeover: the daemon also aborts the plan (DaemonCore.abortPlan).
                send(
                    ws, "user_confirm_plan", dict(plan_id=p["plan_id"], approved=False, reason="mouse_jiggle")
                )
            return
        super().respond(ws, env)


@pytest.mark.parametrize("code", ["DROP_REFUSED", "USER_ABORT"])
def test_refused_release_is_repaired_not_aborted(client, observation, archive, monkeypatch, code):
    """B3: a release the daemon refused is a refusal of s12, repaired like
    other structured refusals. A takeover still ends the run as before."""
    skill, _ = stored(client, archive["revisions"][0])
    looks = replay_looks(archive, moved=True)
    repaired, events = [], []

    async def repair(self, step, index, **kw):
        # The repair presses where the refused drag did (the stub acts for it).
        repaired.append(step["step_id"])
        sent = next(e["payload"] for e in executed(daemon) if e["payload"]["step_id"] == "s12")
        target = Target(sent["x"], sent["y"], drop=Target(sent["to_x"], sent["to_y"]))
        daemon.stage += 1
        return Trace(step, self.run.obs, target), "caution", False, None

    monkeypatch.setattr(SkillExecutor, "model_repair", repair)
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    daemon = RefusedRelease(observation, looks, skill["steps"], code)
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
    if code == "USER_ABORT":
        assert not result["ok"] and result["error"] == "USER_ABORT" and repaired == []
        return
    assert result["ok"], result["error"]
    assert repaired == ["s12"] and result["telemetry"]["heals"] == 1
    failed = [kw for name, kw in events if name == "replay_resolve_failed"]
    assert [(e["step_id"], e["method"], e["reason"]) for e in failed] == [("s12", "release", "DROP_REFUSED")]
    # The steps after the refusal were previewed again, never sent on the ended plan.
    s13 = next(e for e in executed(daemon) if e["payload"]["step_id"] == "s13")
    s12 = next(e for e in executed(daemon) if e["payload"]["step_id"] == "s12")
    assert s13["payload"]["plan_id"] != s12["payload"]["plan_id"]


def test_refused_release_while_learning_looks_again(client, observation, archive):
    """B3, learning: the model is told the drop was cancelled and asked
    again, as for a target that changed before dispatch."""
    answers, views = archive["answers"], archive["views"]
    looks = views[:13] + views[14:33]
    # Marks expire with the answer that used them: the retry names the
    # handle's point, where the refused drag pressed it.
    retry = answers[11] | dict(ax_id=None, x=0.33066, y=0.73691)
    replies = iter([*answers[:12], retry, *answers[12:]])
    notes = []

    class Learn(RefusedRelease):
        def act(self, p):
            if p["action"] == "type":
                self.typed_values.append(p["text"])
            self.stage += 1
            return True

    async def recorded(run):
        notes.append(run.history[-1] if run.history else None)
        return runner.clean_action(next(replies))

    steps = [dict(step_id=s["step_id"], action=s["action"]) for s in archive["revisions"][0][0]["steps"]]
    daemon = Learn(observation, looks, steps, "DROP_REFUSED")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner.Run, "model", recorded)
        patch.setattr(runner, "log_event", lambda name, **kw: None)
        result = daemon.play(client, "EMBER")
    assert result["compiled"] and daemon.refused and next(replies, None) is None
    assert notes[12] == runner.REFUSALS["DROP_REFUSED"]
