"""Attempt 29. All 35 learning answers and the model's look for each (views),
from the run's own capture. AX and window JPEGs are original. Cursor crops and
capture IDs are omitted. The run stored no skill, so there are no revisions.

The learning run hovered the clip's top-right corner (s11), dragged the
revealed fade handle, which stopped short at 4.47 s (s12), then pressed the
handle where s12's landing note said it landed, with no hover first, and
released past the target (s13): the app reported a 1.433 s fade. The
compiler declined the whole skill (`compile_declined s13
unverified_correction`): `learn_correction` only knew the hover-then-press
regrip shape of rounds 19-20 (drag, hover, drag), and s13 directly follows
s12.

Reconstruction limits: the replays saved no looks, so every replay look is a
learning look, the last one taken at each stage. Week 2 reuses the learning
window and the moved window translates it (`test_weekly_26.moved_view`).
Two looks are made here. The look after s12 is the learning look without
the clip tooltip Qt raised over the clip's end while the model was thinking
(view 12, node 113, at zero size as the daemon would drop it; its pixels
from the look after s13, which has no tooltip there). The look after the
replay's own regrip hover, which learning never took, is that look with the
hover-only fade ring the s11 hover revealed (view 11 against view 10) moved
to where s12's landing measured the handle.
"""

import gzip
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_service import send
from test_weekly_11 import encode
from test_weekly_21 import Sequence
from test_weekly_26 import moved_view
from test_weekly_replay import SIGNALS

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace, compile_trace, compress
from handiwork_core.compiler.skill_executor import SkillExecutor
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.hybrid_grounder import Target, decode_image, move_for, pixels

FIXTURES = Path(__file__).parent / "fixtures"
EPISODES = {False: "UNDERTOW", True: "IRIS"}
PARAMETERS = dict(episode="EMBER", output_name="weekly-ember")
# Answers given without an action executed: 21 asked to look again, 33 and 34 were done.
UNACTED = {21, 33, 34}
TOOLTIP = 113  # the AX node of Qt's clip tooltip, shown over the clip's end in view 12
RING = 338.9, 531.4  # the fade ring the s11 hover revealed (view 11)


@pytest.fixture(scope="module")
def archive():
    with gzip.open(FIXTURES / "weekly-29.json.gz") as f:
        return json.load(f)


def stages(answers):
    at, stage = [], 0
    for i in range(len(answers)):
        at.append(stage)
        stage += i not in UNACTED
    return at


class Weekly(Sequence):
    def play(self, client, episode, **options):
        with client.websocket_connect("/ws") as ws:
            screen = dict(frame=dict(x=0, y=0, w=1400, h=900), scale=1, is_main=True)
            send(
                ws,
                "hello",
                dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]),
            )
            return self.run(
                client,
                ws,
                task_id="weekly",
                prompt="Weekly edit",
                selector_signals=SIGNALS,
                parameters=dict(episode=episode, output_name="weekly-" + episode.lower()),
                **dict(allow_heal=True, max_steps=70) | options,
            )


def relearn(client, observation, archive, monkeypatch, events, *, answers=None):
    answers, views = answers or archive["answers"], archive["views"]
    at = stages(answers)
    looks = {}
    for i, stage in enumerate(at):
        looks.setdefault(stage, views[i])
    looks = [looks[stage] for stage in range(len(looks))]
    responses = iter(enumerate(answers))

    class Learn(Weekly):
        def act(self, p):
            if p["action"] == "type":
                self.typed_values.append(p["text"])
            self.stage += 1
            return True

    async def recorded(run):
        i, answer = next(responses)
        looks[daemon.stage] = views[i]
        return runner.clean_action(answer)

    daemon = Learn(observation, looks, None)
    with monkeypatch.context() as patch:
        patch.setattr(runner.Run, "model", recorded)
        patch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
        result = daemon.play(client, "EMBER")
    assert result["ok"], result["error"]
    assert next(responses, None) is None
    return result


@pytest.fixture(scope="module")
def learned():
    return {}


def relearned(client, observation, archive, monkeypatch, cache):
    if "skill" not in cache:
        events = cache["events"] = []
        result = relearn(client, observation, archive, monkeypatch, events)
        assert result["compiled"]
        cache["skill"], cache["ctx"], _ = client.portal.call(
            client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
        )
    skill, ctx = deepcopy(cache["skill"]), deepcopy(cache["ctx"])
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    return skill, ctx


def image_of(view):
    return decode_image(view["window_b64"]).convert("RGB")


def without_tooltip(views):
    """View 12 as a replay that does not wait on the model would see it: no clip tooltip."""
    view = deepcopy(views[12])
    tip = view["ax_tree_json"]["nodes"][TOOLTIP]
    assert tip["value"] == "ember.mp4<br>00:00:06.000"
    box = tip["frame"]
    tip["frame"] = dict(box, w=0, h=0)
    image, clean = image_of(view), image_of(views[13])
    frame, size = view["window_frame"], image.size
    left, top = pixels(frame, size, box["x"] - 2, box["y"] - 2)
    right, bottom = pixels(frame, size, box["x"] + box["w"] + 2, box["y"] + box["h"] + 2)
    image.paste(clean.crop((left, top, right, bottom)), (left, top))
    return encode(view, image)


def with_ring(view, views, at):
    """`view` with the s11 hover's fade ring (its pixels only) centred at `at`."""
    frame = view["window_frame"]
    before, revealed, image = image_of(views[10]), image_of(views[11]), image_of(view)
    scale = image.size[0] / frame["w"]
    cx, cy = pixels(frame, image.size, *RING)
    r = round(9 * scale)
    box = (cx - r, cy - r, cx + r, cy + r)
    old, new = np.asarray(before.crop(box), int), np.asarray(revealed.crop(box), int)
    mask = Image.fromarray(((np.abs(new - old).sum(axis=2) > 60) * 255).astype(np.uint8))
    tx, ty = pixels(frame, image.size, *at)
    image.paste(revealed.crop(box), (box[0] + tx - cx, box[1] + ty - cy), mask)
    return encode(view, image)


def landed(view):
    """Where s12's landing measured the handle, window-relative (learning: x 326.0)."""
    return view["window_frame"]["x"] + 326.0, view["window_frame"]["y"] + 501.4


def replay_looks(archive, *, moved=False, ring=(0, 0), reveal=True):
    """One look per compiled step, the regrip hover's look and the end look.
    `ring` displaces the revealed ring from the measured landing."""
    views = archive["views"]
    last = {}
    for i, stage in enumerate(stages(archive["answers"])):
        last[stage] = views[i]
    looks = [last[stage] for stage in range(len(last))]
    looks[12] = without_tooltip(views)
    x, y = landed(looks[12])
    hovered = with_ring(looks[12], views, (x + ring[0], y + ring[1])) if reveal else looks[12]
    looks.insert(13, hovered)
    return [moved_view(v) for v in looks] if moved else looks


def expected_steps(skill):
    steps = [dict(s) for s in skill["steps"]]
    steps.insert(12, dict(step_id="s13_regrip", action="hover"))
    return steps


def executed(daemon):
    return [e["payload"] for e in daemon.messages if e["type"] == "execute_step"]


def play(client, observation, skill, looks, monkeypatch, episode):
    daemon = Weekly(observation, looks, expected_steps(skill))
    events = []
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    result = daemon.play(client, episode, skill_id=skill["skill_id"])
    assert result["ok"], (daemon.stage, result["error"])
    assert daemon.stage == len(daemon.steps)
    assert daemon.typed_values[-2:] == [episode, "weekly-" + episode.lower()]
    assert result["telemetry"]["vlm_calls"] == result["telemetry"]["heals"] == 0
    assert not any(
        name in {"replay_resolve_failed", "gesture_changed", "heal_not_persisted"} for name, _ in events
    )
    return result, daemon


def test_learning_declined_the_whole_skill_before(archive):
    """What attempt 29 did: no stored skill, and s13 pressed right after s12 with no hover."""
    assert archive["revisions"] == []
    answers = archive["answers"]
    assert answers[10]["action"] == "hover"
    assert [answers[11]["action"], answers[12]["action"]] == ["drag", "drag"]
    assert answers[12]["label"].startswith("Grip the fade handle where it landed")


def test_relearned_skill_compiles_with_verified_regrip(client, observation, archive, monkeypatch, learned):
    skill, ctx = relearned(client, observation, archive, monkeypatch, learned)
    events = learned["events"]
    assert not any(name == "compile_declined" for name, _ in events)
    assert not any(name == "compile_model_step" for name, _ in events)
    assert len(skill["steps"]) == 32 and "model_steps" not in ctx
    assert ctx["ring_grips"] == ["s12"]
    regrip = ctx["ring_corrections"]["s13"]
    # The evidence: s12's measured landing, the ring size s11's hover revealed and the press.
    assert regrip["source"] == "s12" and regrip["direct"] and regrip["duration"] == 6.0
    assert regrip["landed_x"] == pytest.approx(326.0, abs=0.5)
    assert (regrip["x"], regrip["y"]) == pytest.approx((326.0, 502.4), abs=0.5)
    assert regrip["ring_size"] == ctx["media_edges"]["s11"]["ring_size"] == [12.0, 12.0]
    assert ctx["hover_reveals"]["s13"] == {"start": [12.0, 12.0]}
    assert ctx["reveal_hits"]["s13"] == {"start": None, "drop": None}
    # D4: the notes name the fade handle, never "the grip" (the label's leading verb).
    notes = [kw["note"] for name, kw in events if name == "landing_note" and kw["step_id"] in ("s12", "s13")]
    assert "Your drag of the fade handle stopped short." in notes[0]
    assert "the grip" not in " ".join(notes) and "Your drag of the fade handle landed" in notes[1]


@pytest.mark.parametrize("moved", [False, True], ids=["week_2", "moved"])
def test_relearned_skill_replays(client, observation, archive, monkeypatch, learned, moved):
    """Week 2 and the moved window: the regrip reveals the ring at the replay's
    own measured landing, grips the live rim's centre and keeps the learned travel."""
    skill, _ = relearned(client, observation, archive, monkeypatch, learned)
    looks = replay_looks(archive, moved=moved)
    _, daemon = play(client, observation, skill, looks, monkeypatch, EPISODES[moved])
    sent = executed(daemon)
    hover = next(p for p in sent if p["step_id"] == "s13_regrip")
    press = next(p for p in sent if p["step_id"] == "s13")
    frame = looks[13]["window_frame"]
    assert hover["action"] == "hover"
    assert (hover["x"] - frame["x"], hover["y"] - frame["y"]) == pytest.approx((326.0, 502.4), abs=1.0)
    assert (press["x"] - frame["x"], press["y"] - frame["y"]) == pytest.approx((326.1, 501.4), abs=1.0)
    offset = skill["steps"][12]["to_offset"]
    assert (press["to_x"] - press["x"], press["to_y"] - press["y"]) == pytest.approx(
        (offset["dx"], offset["dy"])
    )


@pytest.mark.parametrize("moved", [False, True], ids=["week_2", "moved"])
def test_stored_skill_replays_again(client, observation, archive, monkeypatch, learned, moved):
    skill, _ = relearned(client, observation, archive, monkeypatch, learned)
    looks = replay_looks(archive, moved=moved)
    play(client, observation, skill, looks, monkeypatch, EPISODES[moved])
    again, _, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    play(client, observation, again, replay_looks(archive, moved=not moved), monkeypatch, EPISODES[not moved])


class Refusing(Weekly):
    def act(self, p):
        if (
            p["step_id"].endswith(("_regrip", "_redwell"))
            and p["step_id"] != self.steps[self.stage]["step_id"]
        ):
            return True
        return super().act(p)


def refused(client, observation, skill, looks, monkeypatch):
    healed = []

    async def heal(self, step, original, index, **kw):
        healed.append(step["step_id"])
        raise CoreError("HEAL_DISABLED")

    monkeypatch.setattr(SkillExecutor, "heal", heal)
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: None)
    daemon = Refusing(observation, looks, expected_steps(skill))
    result = daemon.play(client, "IRIS", skill_id=skill["skill_id"])
    assert not result["ok"]
    return healed, daemon


FAULTS = ["no_ring", "moved_ring", "other_track", "changed_duration", "other_size"]


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("moved", [False, True], ids=["week_2", "moved"])
def test_refuses_another_handle(client, observation, archive, monkeypatch, learned, fault, moved):
    """Every identity check holds: s13 is never pressed, it goes to a heal."""
    skill, ctx = relearned(client, observation, archive, monkeypatch, learned)
    regrip = ctx["ring_corrections"]["s13"]
    ring = (9, 0) if fault == "moved_ring" else (0, 0)
    looks = replay_looks(archive, moved=moved, reveal=fault != "no_ring", ring=ring)
    if fault == "other_track":
        regrip["y"] += 30
    elif fault == "changed_duration":
        regrip["duration"] = 5.0
    elif fault == "other_size":
        regrip["diameter"] = 24.0
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    healed, daemon = refused(client, observation, skill, looks, monkeypatch)
    assert healed == ["s13"]
    assert not any(p["step_id"] == "s13" for p in executed(daemon))
    if fault in {"other_track", "changed_duration"}:
        # Gemini r27 should-fix 1: no hover can mend these, so none is sent.
        assert not any(p["step_id"].startswith("s13_regrip") for p in executed(daemon))


def test_regrip_needs_the_verified_ring_drag(client, observation, archive, monkeypatch, learned):
    """Refusal: when s12 was healed (its ring drag no longer verified), no regrip hover is synthesized."""
    skill, ctx = relearned(client, observation, archive, monkeypatch, learned)
    ctx["ring_corrections"]["s13"]["source"] = "s11"
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    healed, daemon = refused(client, observation, skill, replay_looks(archive), monkeypatch)
    assert healed == ["s13"]
    assert not any(p["step_id"] in ("s13", "s13_regrip") for p in executed(daemon))


def test_repaired_direct_regrip_is_not_persisted(client, observation, archive, monkeypatch, learned):
    """A repair of the regrip loses its learned landing offset, so its next
    replay could not reveal the handle: it is counted, not stored."""
    skill, ctx = relearned(client, observation, archive, monkeypatch, learned)
    looks = replay_looks(archive, reveal=False)
    events = []

    async def repair(self, step, index, **kw):
        sent = next(p for p in executed(daemon) if p["step_id"] == "s13_regrip")
        target = Target(sent["x"], sent["y"], drop=Target(sent["x"] - 37.6, sent["y"]))
        daemon.stage += 1
        return Trace(step, self.run.obs, target), "safe", False, None

    monkeypatch.setattr(SkillExecutor, "model_repair", repair)
    daemon = Refusing(observation, looks, expected_steps(skill))  # accepts the second dwell
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    result = daemon.play(client, "IRIS", skill_id=skill["skill_id"])
    assert result["ok"], result["error"]
    assert result["telemetry"]["heals"] == 1
    assert [(kw["step_id"], kw["reason"]) for name, kw in events if name == "heal_not_persisted"] == [
        ("s13", "reveal_unverified")
    ]
    stored, again, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    assert again["ring_corrections"]["s13"] == ctx["ring_corrections"]["s13"]
    assert stored["steps"][12] == skill["steps"][12]


# D3: one truly unverifiable correction keeps the skill and forces that step through the model.


def unverifiable(answers):
    """The same run with s13's press 6 pt off the measured landing: no evidence can tie it to the handle."""
    answers = deepcopy(answers)
    answers[12]["x"] += 6 / 1024
    return answers


def test_unverifiable_correction_keeps_the_skill(client, observation, archive, monkeypatch):
    events = []
    result = relearn(
        client, observation, archive, monkeypatch, events, answers=unverifiable(archive["answers"])
    )
    assert result["compiled"]
    assert not any(name == "compile_declined" for name, _ in events)
    assert [(kw["step_id"], kw["reason"]) for name, kw in events if name == "compile_model_step"] == [
        ("s13", "unverified_correction")
    ]
    skill, ctx, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    assert ctx["model_steps"] == {"s13": "unverified_correction"}
    assert "s13" not in ctx.get("ring_corrections", {}) and "s13" not in ctx.get("hover_reveals", {})
    assert len(skill["steps"]) == 32


def test_unverifiable_correction_changes_nothing_else(client, observation, archive, monkeypatch, learned):
    """Every other step and every other piece of evidence compiles as from the verifiable run."""
    _, ctx = relearned(client, observation, archive, monkeypatch, learned)
    good = deepcopy(learned["skill"])
    trace = []

    def spy(task_id, prompt, entries, *args, **kw):
        trace.append(list(entries))
        return compile_trace(task_id, prompt, entries, *args, **kw)

    monkeypatch.setattr(runner, "compile_trace", spy)
    client.portal.call(lambda: client.app.state.service.store.clear(skills=True))
    relearn(client, observation, archive, monkeypatch, [], answers=unverifiable(archive["answers"]))
    skill, forced, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    assert len(compress(trace[0], PARAMETERS)) == 32
    for old, new in zip(good["steps"], skill["steps"], strict=True):
        if old["step_id"] != "s13":
            assert {k: v for k, v in old.items() if k != "visual_anchor_phash"} == {
                k: v for k, v in new.items() if k != "visual_anchor_phash"
            }
    for name in ("ring_grips", "media_edges", "drag_corrections", "defaults"):
        assert forced.get(name) == ctx.get(name), name
    assert {k: v for k, v in forced["hover_reveals"].items()} == {
        k: v for k, v in ctx["hover_reveals"].items() if k != "s13"
    }


def test_forced_step_goes_through_the_model_every_replay(client, observation, archive, monkeypatch):
    """The forced step is never resolved from the skill: it is repaired on the
    current screen, previewed, and the repair is not stored. Nothing else heals."""
    relearn(client, observation, archive, monkeypatch, [], answers=unverifiable(archive["answers"]))
    skill, ctx, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    # The forced replay never synthesizes a regrip hover: s13 needs no extra look.
    looks = replay_looks(archive)
    del looks[13]
    repaired, events = [], []

    async def repair(self, step, index, **kw):
        repaired.append((step["step_id"], kw.get("retry_resolution", False)))
        assert self.target(step, ["ax", "phash", "relative_xy"], checking_reveal=True) is None
        frame = self.run.obs["window_frame"]
        x, y = frame["x"] + 326.0, frame["y"] + 501.4
        target = Target(x, y, drop=Target(x + step["to_offset"]["dx"], y))
        move = move_for(step, target, self.run.obs, index)
        await self.run.execute(move, "vlm", "vlm")
        return Trace(step, self.run.obs, target), "safe", False, None

    monkeypatch.setattr(SkillExecutor, "model_repair", repair)
    for episode in ("UNDERTOW", "IRIS"):
        daemon = Weekly(observation, looks, skill["steps"])
        monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
        result = daemon.play(client, episode, skill_id=skill["skill_id"])
        assert result["ok"], result["error"]
        assert result["telemetry"]["heals"] == 1
        previews = [m for m in daemon.messages if m["type"] == "flight_path_preview"]
        assert any(s["step_id"] == "s13" for m in previews for s in m["payload"]["steps"])
        again, ctx_again, _ = client.portal.call(
            client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
        )
        assert again["steps"] == skill["steps"] and ctx_again["model_steps"] == ctx["model_steps"]
    assert repaired == [("s13", False)] * 2
    failed = [
        (kw["step_id"], kw["method"], kw["reason"]) for name, kw in events if name == "replay_resolve_failed"
    ]
    assert failed == [("s13", "forced", "unverified_correction")] * 2
    assert [kw["reason"] for name, kw in events if name == "heal_not_persisted"] == ["model_step"] * 2


def test_forced_step_without_heal_stops(client, observation, archive, monkeypatch):
    relearn(client, observation, archive, monkeypatch, [], answers=unverifiable(archive["answers"]))
    skill, _, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    looks = replay_looks(archive)
    del looks[13]
    daemon = Weekly(observation, looks, skill["steps"])
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: None)
    result = daemon.play(client, "IRIS", skill_id=skill["skill_id"], allow_heal=False)
    assert not result["ok"] and result["error"] == "HEAL_DISABLED"
    assert not any(p["step_id"] == "s13" for p in executed(daemon))


# Round 28 (Gemini r27 nit 2 and block 1): the forced step through the real repair, with a mock
# model answering on the current screen, and with a dialog in the way.


def forced_skill(client, observation, archive, monkeypatch):
    relearn(client, observation, archive, monkeypatch, [], answers=unverifiable(archive["answers"]))
    skill, ctx, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    looks = replay_looks(archive)
    del looks[13]
    return skill, ctx, looks


SHEET = dict(x=300, y=200, w=400, h=150)
OK_BUTTON = dict(x=600, y=310, w=80, h=24)


class Blocked(Weekly):
    """A sheet covers the app before s13 until its OK button is clicked."""

    blocked = True

    def snapshot(self):
        snap = super().snapshot()
        if self.blocked and self.steps[self.stage]["step_id"] == "s13":
            snap = deepcopy(snap)
            tree = snap["ax_tree_json"]["nodes"]
            top = max(n["idx"] for n in tree) + 1
            tree.append(dict(role="AXSheet", subrole=None, title="Notice", idx=top, parent=0, depth=1,
                             frame=dict(SHEET), identifier=None, description=None, value=None))
            tree.append(dict(role="AXButton", subrole=None, title="OK", idx=top + 1, parent=top, depth=2,
                             frame=dict(OK_BUTTON), identifier=None, description=None, value=None,
                             enabled=True, actions=["AXPress"]))
        return snap

    def act(self, p):
        if p["step_id"].endswith("_dismiss"):
            assert self.blocked and p["action"] == "click"
            self.blocked = False
            return True
        return super().act(p)


def model_answers(monkeypatch, answers):
    """The mock provider answers with these, through the real Run.model, validation and accounting."""
    from handiwork_core.vlm.mock import MockProvider

    calls = []

    async def complete(self, request, model, usage):
        calls.append(request.context["purpose"])
        usage.input_tokens, usage.output_tokens, usage.usage_known = 1000, 50, True
        return json.dumps(answers[len(calls) - 1])

    monkeypatch.setattr(MockProvider, "complete", complete)
    return calls


def dismiss_answer(answer):
    frame = dict(x=0, y=30, w=1024, h=680)
    x = (OK_BUTTON["x"] + OK_BUTTON["w"] / 2 - frame["x"]) / frame["w"]
    y = (OK_BUTTON["y"] + OK_BUTTON["h"] / 2 - frame["y"]) / frame["h"]
    return answer | dict(dismiss=True, action="click", label="OK button in the Notice sheet", x=x, y=y,
                         to_x=None, to_y=None, duration_ms=None, hold_ms=None, risk_level="safe")


@pytest.mark.parametrize("dialog", [False, True], ids=["plain", "dialog_first"])
def test_forced_step_through_the_real_repair(client, observation, archive, monkeypatch, dialog):
    """The forced s13 goes through model_repair with the model's own answer (one call, one heal,
    nothing saved). With a sheet in the way, the model dismisses it first and s13 still runs:
    before round 28 the heal returned after the dismissal, skipped s13 and the run passed."""
    skill, ctx, looks = forced_skill(client, observation, archive, monkeypatch)
    answer = unverifiable(archive["answers"])[12]  # the learned press, as the model gives it again
    calls = model_answers(monkeypatch, [dismiss_answer(answer), answer] if dialog else [answer])
    events = []
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    daemon = (Blocked if dialog else Weekly)(observation, looks, skill["steps"])
    result = daemon.play(client, "IRIS", skill_id=skill["skill_id"])
    assert result["ok"], result["error"]
    assert daemon.stage == len(skill["steps"])
    assert calls == ["heal"] * result["telemetry"]["vlm_calls"] and len(calls) == (2 if dialog else 1)
    assert result["telemetry"]["heals"] == 1 and result["telemetry"]["heals_saved"] == 0
    sent = [p["step_id"] for p in executed(daemon)]
    assert sent.count("s13") == 1
    if dialog:
        assert sent.index("s13_dismiss") < sent.index("s13")
    assert [kw["reason"] for name, kw in events if name == "heal_not_persisted"] == ["model_step"]
    again, ctx_again, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    assert again["steps"] == skill["steps"] and "recoveries" not in ctx_again
    assert again["version"] == skill["version"]


class BlockedRegrip(Blocked, Refusing):
    pass


def test_direct_regrip_repaired_after_a_dialog_is_not_persisted(
    client, observation, archive, monkeypatch, learned
):
    """Gemini r27 block 1, scenario B: a sheet over s13; the model dismisses it, then repairs the
    direct regrip. The repair loses the learned landing offset, so it is counted and not stored,
    as without the sheet (before round 28 it was saved and the regrip evidence erased)."""
    skill, ctx = relearned(client, observation, archive, monkeypatch, learned)
    looks = replay_looks(archive, reveal=False)
    step = next(s for s in skill["steps"] if s["step_id"] == "s13")
    frame = looks[13]["window_frame"]
    x, y = 326.0, 501.4
    to_x = (x + step["to_offset"]["dx"]) / frame["w"]
    drag = archive["answers"][12] | dict(x=x / frame["w"], y=y / frame["h"], to_x=to_x, to_y=y / frame["h"])
    calls = model_answers(monkeypatch, [dismiss_answer(drag), drag])
    events = []
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    daemon = BlockedRegrip(observation, looks, expected_steps(skill))
    result = daemon.play(client, "IRIS", skill_id=skill["skill_id"])
    assert result["ok"], result["error"]
    assert calls == ["heal", "heal"] and result["telemetry"]["heals_saved"] == 0
    sent = [p["step_id"] for p in executed(daemon)]
    assert sent.index("s13_dismiss") < sent.index("s13")
    assert [(kw["step_id"], kw["reason"]) for name, kw in events if name == "heal_not_persisted"] == [
        ("s13", "reveal_unverified")
    ]
    stored, again, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    assert again["ring_corrections"]["s13"] == ctx["ring_corrections"]["s13"]
    assert stored["steps"] == skill["steps"] and stored["version"] == skill["version"]


def test_repair_never_sends_a_second_regrip_hover(client, observation, archive, monkeypatch, learned):
    """Gemini r27 should-fix 1: when no ring shows after the regrip hover and its second dwell, the
    repair's own retry of the target does not hover there a third time."""
    skill, _ = relearned(client, observation, archive, monkeypatch, learned)
    looks = replay_looks(archive, reveal=False)
    step = next(s for s in skill["steps"] if s["step_id"] == "s13")
    frame = looks[13]["window_frame"]
    x, y = 326.0, 501.4
    to_x = (x + step["to_offset"]["dx"]) / frame["w"]
    drag = archive["answers"][12] | dict(x=x / frame["w"], y=y / frame["h"], to_x=to_x, to_y=y / frame["h"])
    model_answers(monkeypatch, [drag])
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: None)
    settle = runner.Run.settle_tree

    async def refreshed(run, include, *, wait_for_page=False):
        # The repair's look needed a second read of a sparse tree (Gemini's `refreshed` case).
        return await settle(run, include, wait_for_page=wait_for_page) or wait_for_page

    monkeypatch.setattr(runner.Run, "settle_tree", refreshed)
    daemon = Refusing(observation, looks, expected_steps(skill))
    result = daemon.play(client, "IRIS", skill_id=skill["skill_id"])
    assert result["ok"], result["error"]
    sent = [p["step_id"] for p in executed(daemon)]
    assert sent.count("s13_regrip") == 1 and sent.count("s13_regrip_redwell") <= 1


def test_regrip_hover_is_a_helper(client, observation, archive, monkeypatch, learned):
    """Gemini r27 should-fix 1: the synthesized hover is previewed and logged, but a skill replayed
    with max_steps equal to its own step count still finishes."""
    skill, _ = relearned(client, observation, archive, monkeypatch, learned)
    daemon = Weekly(observation, replay_looks(archive), expected_steps(skill))
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: None)
    result = daemon.play(client, "IRIS", skill_id=skill["skill_id"], max_steps=len(skill["steps"]))
    assert result["ok"], result["error"]
    assert any(row["step_id"] == "s13_regrip" for row in result["steps"])


# Round 28: Gemini r27 should-fix 2 and nit 3 (learning a direct regrip).


def direct_proof_args(client, observation, archive, monkeypatch):
    """The arguments the learn run's direct regrip proof is called with."""
    from handiwork_core.compiler import skill_compiler

    seen = []
    real = skill_compiler.verified_direct_regrip

    def spy(*args):
        seen.append(args)
        return real(*args)

    monkeypatch.setattr(skill_compiler, "verified_direct_regrip", spy)
    relearn(client, observation, archive, monkeypatch, [])
    assert len(seen) == 1
    return seen[0]


def test_direct_regrip_cannot_leave_the_track(client, observation, archive, monkeypatch):
    """A press at the landing released 10 pt lower is no regrip of the handle: its replay would
    release off the handle's row (the proof itself does not look at the travel's height)."""
    answers = deepcopy(archive["answers"])
    answers[12]["to_y"] += 10 / 680
    relearn(client, observation, archive, monkeypatch, [], answers=answers)
    _, ctx, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    assert "s13" not in ctx.get("ring_corrections", {})


def test_direct_regrip_rim_must_move_with_the_drag(client, observation, archive, monkeypatch):
    """The proof needs the revealed rim where the drag took the handle: the same rim still at
    the press is refused."""
    from handiwork_core.grounding.gesture_structure import verified_direct_regrip

    source, landing, shown, after, point, learned, effect, offset = direct_proof_args(
        client, observation, archive, monkeypatch
    )
    assert verified_direct_regrip(source, landing, shown, after, point, learned, effect, offset)
    # The look after the drag with its moved rim (centred 295.4, 531.4) put back as before the
    # press, and the same rim shown at the press instead.
    frame = after["window_frame"]
    image, press = image_of(after), image_of(shown)
    left, top = pixels(frame, image.size, 295.4 - 10, 531.4 - 10)
    right, bottom = pixels(frame, image.size, 295.4 + 10, 531.4 + 10)
    image.paste(press.crop((left, top, right, bottom)), (left, top))
    stationary = with_ring(encode(after, image), archive["views"], point)
    assert verified_direct_regrip(source, landing, shown, stationary, point, learned, effect, offset) is None


def test_direct_regrip_rim_is_refitted_at_its_centre(client, observation, archive, monkeypatch):
    """A seed 5 pt off the rim fits it smaller and off-centre; the refit finds the 12 pt rim."""
    from handiwork_core.grounding.gesture_structure import refit_rim, revealed_rim
    from handiwork_core.grounding.hybrid_grounder import center, window

    source, landing, shown, after, point, learned, effect, offset = direct_proof_args(
        client, observation, archive, monkeypatch
    )
    before, image, frame = image_of(shown), image_of(after), window(shown)
    seed = (point[0] + offset["dx"] + 12.0, point[1])
    off = revealed_rim(before, image, frame, seed)
    assert off["w"] == 10 and center(off)[0] == pytest.approx(296.9, abs=0.1)
    rim = refit_rim(before, image, frame, seed)
    assert rim["w"] == 12 and center(rim)[0] == pytest.approx(295.4, abs=0.1)


def test_direct_regrip_proof_measures_its_own_effect(client, observation, archive, monkeypatch):
    """Gemini r27 nit 3: the proof measures the drag's effect for verification itself, so a trace
    entry without its learning-time landing still compiles the regrip."""
    from handiwork_core.compiler import skill_compiler

    real = skill_compiler.compile_trace

    def without_landing(task_id, prompt, entries, *args, **kw):
        for entry in entries:
            if entry.action.get("label") == archive["answers"][12]["label"]:
                entry.landing = None
        return real(task_id, prompt, entries, *args, **kw)

    monkeypatch.setattr(runner, "compile_trace", without_landing)
    relearn(client, observation, archive, monkeypatch, [])
    _, ctx, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    assert ctx["ring_corrections"]["s13"]["direct"]
