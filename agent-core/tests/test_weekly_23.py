"""Attempt 23, the first zero-call VM replay. The stored skill and context
(the only revision in its benchmark database), all 32 learning answers and the
model's look for each. Window JPEGs and AX are original. Omit cursor crops and
capture IDs. The replays made no model calls, so none of their screens were
saved. Week 2 ran in the learning window, so its looks are the learning looks.
The moved weeks ran 36 pt right and 30 pt down: translate the same looks.
The hover's pulse captures were not saved either.
"""

import gzip
import json
from copy import deepcopy
from pathlib import Path

import pytest
from test_weekly_14 import translate
from test_weekly_21 import Sequence

from handiwork_core import runner
from handiwork_core.grounding.gesture_structure import fits_ring, ring_at
from handiwork_core.grounding.hybrid_grounder import global_point

FIXTURES = Path(__file__).parent / "fixtures"
MOVED = 36, 30
# Learned on EMBER. Replay other episodes so the skill's parameters are substituted.
EPISODES = {False: "UNDERTOW", True: "IRIS"}


@pytest.fixture(scope="module")
def archive():
    with gzip.open(FIXTURES / "weekly-23.json.gz") as f:
        return json.load(f)


def replay_looks(views, moved=False):
    # The first look per action. The first proposal for s12 was held after
    # s11 stopped short, so the model was asked twice on the same screen.
    # The look after s29 serves the end check.
    looks = views[:12] + views[13:31]
    if not moved:
        return looks
    shifted = []
    for view in looks:
        frame = view["window_frame"]
        frame = frame | dict(x=frame["x"] + MOVED[0], y=frame["y"] + MOVED[1])
        shifted.append(translate(view, dict(window_frame=frame, window_number=view["window_number"])))
    return shifted


def test_stored_skill(archive):
    skill, ctx, answers, views = archive
    assert len(answers) == len(views) == 32 and skill["version"] == 1
    assert skill["stats"]["runs"] == 3 and skill["stats"]["heals"] == 0
    # No body nudge after the s1 drop survived compilation.
    drags = [s["step_id"] for s in skill["steps"] if s["action"] == "drag"]
    assert drags == ["s1", "s5", "s6", "s11"] and skill["steps"][1]["action"] == "click"
    assert ctx["ring_grips"] == ["s11"] and ctx["drag_corrections"] == {"s6": "s5"}
    assert "ring_corrections" not in ctx
    evidence = ctx["media_edges"]["s10"]
    assert evidence["ring_size"] == [14, 14] and evidence["ring_range"] == [12, 17]


def test_ring_evidence_fits_attempt_22_rims(archive):
    evidence = archive[1]["media_edges"]["s10"]
    with gzip.open(FIXTURES / "weekly-22.json.gz") as f:
        skill, _, _, _, heals, _ = json.load(f)
    drag = skill["steps"][12]
    sizes = []
    for heal in heals[1:]:
        rim = ring_at(heal, global_point(heal["window_frame"], *drag["relative_window_xy"]))
        sizes.append(rim["w"])
        assert fits_ring(rim, evidence["ring_size"], evidence["ring_range"])
        assert fits_ring(rim, evidence["ring_size"])
    assert sizes == [18, 12]


def play(client, observation, skill, looks, monkeypatch, episode):
    daemon = Sequence(observation, looks, skill["steps"])
    events = []
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    result = daemon.play(client, episode, skill_id=skill["skill_id"])
    assert result["telemetry"]["vlm_calls"] == result["telemetry"]["heals"] == 0
    assert not any(name == "replay_resolve_failed" for name, _ in events)
    resolved = {s["step_id"]: s["resolved_by"] for s in result["steps"]}
    assert all(resolved[key] == "relative_xy" for key in ("s5", "s10", "s11"))
    assert resolved["s1"] == resolved["s2"] == resolved["s29"] == "ax"
    frame = looks[10]["window_frame"]
    fade = next(
        e["payload"]
        for e in daemon.messages
        if e["type"] == "execute_step" and e["payload"]["step_id"] == "s11"
    )
    # The VM replays pressed the hovered ring at 501.55 pt into the window,
    # one point above the learned press, and kept the learned travel.
    assert fade["x"] == pytest.approx(frame["x"] + 338.8)
    assert fade["y"] == pytest.approx(frame["y"] + 501.55, abs=0.2)
    assert fade["to_x"] - fade["x"] == pytest.approx(-22.7936)
    return result


@pytest.mark.parametrize("moved", [False, True], ids=["week_2", "moved"])
def test_stored_skill_replays(client, observation, archive, monkeypatch, moved):
    skill, ctx, _, views = deepcopy(archive)
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    play(client, observation, skill, replay_looks(views, moved), monkeypatch, EPISODES[moved])


def relearn(client, observation, archive, monkeypatch):
    stored, _, answers, views = deepcopy(archive)
    replies = iter(answers)

    async def recorded(run):
        return runner.clean_action(next(replies))

    daemon = Sequence(observation, replay_looks(views), stored["steps"])
    with monkeypatch.context() as patch:
        patch.setattr(runner.Run, "model", recorded)
        result = daemon.play(client, "EMBER")
    assert result["compiled"] and next(replies, None) is None
    skill, ctx, _ = client.portal.call(client.app.state.service.store.lookup, views[0]["bundle_id"], "weekly")
    return skill, ctx


@pytest.mark.parametrize("moved", [False, True], ids=["week_2", "moved"])
def test_relearned_skill_replays(client, observation, archive, monkeypatch, moved):
    stored, context, _, views = archive
    skill, ctx = relearn(client, observation, archive, monkeypatch)
    fields = (
        "step_id",
        "action",
        "depends_on",
        "label",
        "relative_window_xy",
        "to_offset",
        "visual_anchor_phash",
        "ax_selector",
        "grip_offset",
        "text",
        "key",
    )
    for old, step in zip(stored["steps"], skill["steps"], strict=True):
        assert {f: old.get(f) for f in fields} == {f: step.get(f) for f in fields}
    # Only the hover's unsaved pulse captures differ: the model's look fits
    # 12 pt, and without the samples there is no sampled range.
    expected = deepcopy(context)
    expected["media_edges"]["s10"] |= dict(ring_size=[12, 12])
    expected["media_edges"]["s10"].pop("ring_range")
    # Round 28 adds what the stored skill could not have: each drag's learned effect (D4) and the
    # timeline-item binding of presses without an edge proof (D3), and the parameters the learning
    # run bound, for replay labels (D5).
    assert set(ctx["drag_effects"]) == {s["step_id"] for s in skill["steps"] if s["action"] == "drag"}
    assert ctx["learned_parameters"] == dict(episode="EMBER", output_name="weekly-ember")
    ctx = {k: v for k, v in ctx.items() if k not in {"drag_effects", "item_points", "learned_parameters"}}
    assert ctx == expected
    play(client, observation, skill, replay_looks(views, moved), monkeypatch, EPISODES[moved])
