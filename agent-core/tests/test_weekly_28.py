"""Attempt 28. The learned skill and context, all 57 learning answers and the
model's look for each. AX is original. The window JPEGs are re-encoded (views
0-35 at quality 85, the Filters and Export views 36-56 at 60) to keep the
fixture under 5 MB; every check here runs on the re-encoded pixels. Cursor
crops and capture IDs are omitted.

The learning run took a detour after the fade drag (answers 14-35). Reading
"landed edge" in the fade-drag hold as the clip's trimmed end, the model
dragged the clip's end: Total Duration 6.000 -> 6.067 (answer 15), eight
drags that changed nothing, a click on the clip body, a playhead move to
6.000 (answers 24-26) and Zoom Timeline In (27), then a drag that snapped the
end back to 6.000 (32) and the playhead back to 0 (33-35). The stored skill
compiled all of it. Week 2 then needed 6 heals, for detour steps whose
visual anchors depended on the 6.067 state, and the moved window failed at
one (HEAL_ACTION_CHANGED at s25).

Reconstruction limits: as in test_weekly_26, the replays saved no looks, so
every replay look is a learning look. Week 2 reuses the learning window; the
moved window translates it by (36, 30) with Qt's stale timeline frames
(`test_weekly_26.moved_view`). The pruned skill's looks are the learning
looks with the detour's taken out, so the zoom click (kept) is shown the
state before the detour, which is where a replay that skips the detour
would click it.
"""

import gzip
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from test_service import send
from test_weekly_21 import Sequence
from test_weekly_26 import moved_view
from test_weekly_replay import SIGNALS

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import compile_trace, compress

FIXTURES = Path(__file__).parent / "fixtures"
EPISODES = {False: "UNDERTOW", True: "IRIS"}


@pytest.fixture(scope="module")
def archive():
    with gzip.open(FIXTURES / "weekly-28.json.gz") as f:
        return json.load(f)


class Weekly(Sequence):
    def play(self, client, episode, **options):
        with client.websocket_connect("/ws") as ws:
            screen = dict(frame=dict(x=0, y=0, w=1400, h=900), scale=1, is_main=True)
            send(
                ws,
                "hello",
                dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]),
            )
            result = self.run(
                client,
                ws,
                task_id="weekly",
                prompt="Weekly edit",
                selector_signals=SIGNALS,
                parameters=dict(episode=episode, output_name="weekly-" + episode.lower()),
                max_steps=70,
                allow_heal=True,
                **options,
            )
        assert result["ok"], (self.stage, result["error"])
        assert self.stage == len(self.steps)
        assert self.typed_values[-2:] == [episode, "weekly-" + episode.lower()]
        return result


# Answers the learning run gave without an action executed: 13 was held by
# the fade drag's landing advisory, 28 and 55 asked to look again, 56 was done.
UNACTED = {13, 28, 55, 56}


def stages(answers):
    """The stage (count of executed actions) at which each answer was given."""
    at, stage = [], 0
    for i in range(len(answers)):
        at.append(stage)
        stage += i not in UNACTED
    return at


def learning_looks(views, at):
    """One look per stage: the look of the stage's first answer. A later answer
    at the same stage swaps its own look in (`relearn`)."""
    looks = {}
    for i, stage in enumerate(at):
        looks.setdefault(stage, views[i])
    return [looks[stage] for stage in range(len(looks))]


def relearn(client, observation, archive, monkeypatch, *, events=None, notes=None):
    """Relearn from the recorded answers. Returns the stored skill and context, the raw trace
    the compiler was given and, per executed step, the index of the answer it came from."""
    answers, views = archive["answers"], archive["views"]
    at = stages(answers)
    looks = learning_looks(views, at)
    responses = iter(enumerate(answers))
    given, executed, traces = [], [], []

    class Learn(Weekly):
        def act(self, p):
            executed.append(given[-1])
            if p["action"] == "type":
                self.typed_values.append(p["text"])
            self.stage += 1
            return True

    async def recorded(run):
        i, answer = next(responses)
        assert daemon.stage == at[i], (i, daemon.stage)
        looks[daemon.stage] = views[i]
        given.append(i)
        if notes is not None:
            notes.append(run.history[-1] if run.history else None)
        return runner.clean_action(answer)

    def compile_spy(task_id, prompt, entries, *args, **kw):
        traces.append(list(entries))
        return compile_trace(task_id, prompt, entries, *args, **kw)

    daemon = Learn(observation, looks, None)
    with monkeypatch.context() as patch:
        patch.setattr(runner.Run, "model", recorded)
        patch.setattr(runner, "compile_trace", compile_spy)
        patch.setattr(
            runner, "log_event", lambda name, **kw: events.append((name, kw)) if events is not None else None
        )
        with client.websocket_connect("/ws") as ws:
            screen = dict(frame=dict(x=0, y=0, w=1400, h=900), scale=1, is_main=True)
            send(
                ws,
                "hello",
                dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]),
            )
            result = daemon.run(
                client,
                ws,
                task_id="weekly",
                prompt="Weekly edit",
                selector_signals=SIGNALS,
                parameters=PARAMETERS,
                max_steps=70,
                allow_heal=True,
            )
    assert result["ok"], result["error"]
    assert result["compiled"] and next(responses, None) is None
    skill, ctx, _ = client.portal.call(client.app.state.service.store.lookup, views[0]["bundle_id"], "weekly")
    return skill, ctx, traces[0], executed


PARAMETERS = dict(episode="EMBER", output_name="weekly-ember")


@pytest.fixture(scope="module")
def learned():
    """One relearn per module, shared by the tests that use it."""
    return {}


def relearned(client, observation, archive, monkeypatch, cache):
    if "skill" not in cache:
        events, notes = [], []
        cache["skill"], cache["ctx"], cache["trace"], cache["executed"] = relearn(
            client, observation, archive, monkeypatch, events=events, notes=notes
        )
        cache["events"], cache["notes"] = events, notes
    skill, ctx = deepcopy(cache["skill"]), deepcopy(cache["ctx"])
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    return skill, ctx


def labels(entries):
    return [e.action.get("label") for e in entries]


def answer_of(cache, archive, skill):
    """The learning answer each compiled step came from, matched in order by label."""
    answers, executed = archive["answers"], cache["executed"]
    found, j = [], 0
    for step in skill["steps"]:
        while answers[executed[j]].get("label") != step.get("label"):
            j += 1
        found.append(executed[j])
        j += 1
    return found


# The detour, by learning answer: from the hover before the 6.000 -> 6.067 drag
# (answer 14) to the Return that put the playhead back at 0 (answer 35).
DETOUR = range(14, 36)
ZOOM = 27


def pruned_looks(archive, cache, skill, moved=False):
    """One look per compiled step and the end look. A step sees the look the
    learning run had right after the previous compiled step (dropped hovers
    left it unchanged), and the first step after the detour its own look. The
    zoom click, kept in place, sees the look from before the detour (answer
    14's): a replay that skips the detour clicks it there."""
    views, looks, previous = archive["views"], [], None
    for i in answer_of(cache, archive, skill):
        if i == ZOOM:
            looks.append(views[DETOUR.start])
        elif previous is None or previous == ZOOM:
            looks.append(views[i])
        else:
            looks.append(views[previous + 1])
        previous = i
    looks.append(views[-1])
    return [moved_view(v) for v in looks] if moved else looks


def play(client, observation, skill, looks, monkeypatch, episode):
    daemon = Weekly(observation, looks, skill["steps"])
    events = []
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    result = daemon.play(client, episode, skill_id=skill["skill_id"])
    assert result["telemetry"]["vlm_calls"] == result["telemetry"]["heals"] == 0
    assert not any(
        name in {"replay_resolve_failed", "gesture_changed", "heal_not_persisted"} for name, _ in events
    )
    return result, daemon


def test_stored_skill_compiled_the_detour(archive):
    """What attempt 28 stored: the detour's 18 steps between the fade drag and Filters."""
    steps = archive["revisions"][0][0]["steps"]
    assert len(steps) == 47
    assert steps[10]["label"].startswith("Drag the top-right fade handle [-1]")
    assert steps[23]["label"] == "Zoom Timeline In button"
    assert steps[29]["label"].startswith("Filters radio button")
    assert "6.067" in " ".join(s["label"] for s in steps[11:29])


def test_relearn_prunes_the_net_zero_detour(client, observation, archive, monkeypatch, learned):
    skill, ctx = relearned(client, observation, archive, monkeypatch, learned)
    trace = learned["trace"]
    unpruned = compress_without_pruning(trace)
    answers = answer_of(learned, archive, skill)
    # Every step of the detour is gone except the zoom click, kept in place.
    assert [i for i in answers if i in DETOUR] == [ZOOM]
    assert [s["label"] for s in skill["steps"]] == [
        label
        for label, i in zip(labels(unpruned), unpruned_answers(learned, archive, unpruned), strict=True)
        if i not in DETOUR or i == ZOOM
    ]
    assert len(unpruned) - len(skill["steps"]) == 17
    # The real two-step trim (8.000 -> 6.533 -> 6.000) and its playhead moves stay.
    assert [s["action"] for s in skill["steps"][:9]] == [
        "drag",
        "click",
        "type",
        "hotkey",
        "drag",
        "drag",
        "click",
        "type",
        "hotkey",
    ]
    assert ctx["drag_corrections"] == {"s6": "s5"}
    # The compile-time checks still bind the fade drag to its hover reveal.
    assert set(ctx["hover_reveals"]) == {"s11"} and ctx["ring_grips"] == ["s11"]
    assert set(ctx["media_edges"]) == {"s5", "s10"}
    # The detour's typed playhead values are no longer parameters.
    assert sorted(ctx["defaults"].values()).count("00:00:06.000") == 1


def compress_without_pruning(trace):
    from handiwork_core.compiler import skill_compiler

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(skill_compiler, "net_zero_detours", lambda entries, parameters=None: entries)
        return compress(trace, PARAMETERS)


def unpruned_answers(cache, archive, entries):
    answers, executed = archive["answers"], cache["executed"]
    found, j = [], 0
    for label in labels(entries):
        while answers[executed[j]].get("label") != label:
            j += 1
        found.append(executed[j])
        j += 1
    return found


@pytest.mark.parametrize("moved", [False, True], ids=["week_2", "moved"])
def test_pruned_skill_replays(client, observation, archive, monkeypatch, learned, moved):
    """The relearned, pruned skill as stored replays week 2 and the moved
    window with no model call and no heal."""
    skill, _ = relearned(client, observation, archive, monkeypatch, learned)
    looks = pruned_looks(archive, learned, skill, moved)
    _, daemon = play(client, observation, skill, looks, monkeypatch, EPISODES[moved])
    sent = [e["payload"]["step_id"] for e in daemon.messages if e["type"] == "execute_step"]
    assert [s for s in sent if not s.endswith("_select_all")] == [s["step_id"] for s in skill["steps"]]


@pytest.mark.parametrize("moved", [False, True], ids=["week_2", "moved"])
def test_stored_pruned_skill_replays_again(client, observation, archive, monkeypatch, learned, moved):
    """Saved and looked up again (the stored revision after its first
    replay), it still replays with no call and no heal."""
    skill, _ = relearned(client, observation, archive, monkeypatch, learned)
    looks = pruned_looks(archive, learned, skill, moved)
    play(client, observation, skill, looks, monkeypatch, EPISODES[moved])
    again, ctx, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    assert [s["step_id"] for s in again["steps"]] == [s["step_id"] for s in skill["steps"]]
    play(client, observation, again, looks, monkeypatch, EPISODES[not moved])


def detour_kept(entries):
    kept = labels(compress(entries, PARAMETERS))
    return "Drag the trimmed end edge" in " ".join(str(label) for label in kept)


def test_detour_that_does_not_return_is_kept(client, observation, archive, monkeypatch, learned):
    """Refusal: the learning stopped before the end snapped back (answer 32)."""
    relearned(client, observation, archive, monkeypatch, learned)
    trace, executed = learned["trace"], learned["executed"]
    cut = executed.index(32)
    assert detour_kept(trace[:cut])
    assert not detour_kept(trace)


def test_detour_a_later_step_depends_on_is_kept(client, observation, archive, monkeypatch, learned):
    """Refusal: the values come back, but a step in the span acts on the
    detour's state (a split at the detour's playhead, in the zoom click's place)."""
    relearned(client, observation, archive, monkeypatch, learned)
    trace, executed = list(learned["trace"]), learned["executed"]
    k = executed.index(ZOOM)
    zoom = trace[k]
    node = dict(zoom.target.node, title="Split At Playhead", description="Split At Playhead")
    trace[k] = replace(
        zoom,
        action=zoom.action | dict(label="Split clip at playhead"),
        target=replace(zoom.target, node=node),
    )
    assert detour_kept(trace)


def test_detour_typing_a_supplied_value_is_kept(client, observation, archive, monkeypatch, learned):
    """Refusal: a value the caller supplied is never dropped as a detour."""
    relearned(client, observation, archive, monkeypatch, learned)
    trace = learned["trace"]
    kept = labels(compress(trace, PARAMETERS | dict(position="00:00:06.000")))
    assert "Commit 00:00:06.000 in player timecode field" in kept


def test_real_two_step_trim_is_kept(client, observation, archive, monkeypatch, learned):
    """The trim 8.000 -> 6.533 -> 6.000 never comes back to 8.000: both drags stay."""
    relearned(client, observation, archive, monkeypatch, learned)
    kept = labels(compress(learned["trace"], PARAMETERS))
    answers = archive["answers"]
    assert answers[4]["label"] in kept and answers[5]["label"] in kept


def test_fade_drag_notes_name_the_handle(client, observation, archive, monkeypatch, learned):
    """C2(a) on the recorded run: the fade drag's landing note and hold name
    the fade handle, never an edge, and the clip tooltip is no app value."""
    relearned(client, observation, archive, monkeypatch, learned)
    notes = [kw["note"] for name, kw in learned["events"] if name == "landing_note"]
    fade = notes[next(i for i, n in enumerate(notes) if "fade handle" in n)]
    assert "Your drag of the fade handle stopped short." in fade
    assert "edge" not in fade and "ember.mp4" not in fade and "(new)" not in fade
    hold = learned["notes"][14]
    assert hold.startswith("Not done yet. Held your proposal (click Filters radio button")
    assert "Your drag of the fade handle stopped short" in hold and "edge" not in hold
    # The trim drags after it are real edge drags and keep their wording.
    assert "Landed edge near" in notes[notes.index(fade) + 1]
