"""Attempt 31. All 36 learning answers and the model's look for each (views), the skill the
benchmark stored (version 1, 29 steps, never healed) and its run rows. The replays (week 2
UNDERTOW, the moved IRIS window, and its verify run) made no model calls, so nothing of their
own looks was saved.

Looks: AX trees are original. The window JPEGs of the drags' looks before and after, of the
hovers that revealed the fade handle and of the Filters click after them (views 0, 1, 4 to 6 and
9 to 16) are original; every other window image is re-encoded at JPEG quality 45 to keep the
fixture small (`reencoded` on the view). A capture byte-identical to an earlier one is stored once
(`same_as`). Cursor crops are omitted.

What this cannot prove: the replays here run on learning looks (the ember footage, the learning
window or that window translated, `test_weekly_26.moved_view`), not on the week's own footage or
the real moved window; the effect checks see the learning run's after-looks, not a replay's own
redraw timing; and nothing here exercises the daemon (DropTextProof, the kill-switch) or a model.
"""

import gzip
import json
from copy import deepcopy
from pathlib import Path

import pytest
from test_weekly_26 import moved_view
from test_weekly_30 import Weekly, learned_look, replay

from handiwork_core import runner
from handiwork_core.grounding.drag_effect import effect_mismatch, measure_effect
from handiwork_core.grounding.hybrid_grounder import window

FIXTURES = Path(__file__).parent / "fixtures"
EPISODES = {False: "UNDERTOW", True: "IRIS"}
# Answers given without an action executed: 15 was held (the landing hold after the fade drag),
# 34 asked to look again and 35 was done.
UNACTED = {15, 34, 35}
DRAGS = {"s1": 0, "s5": 4, "s6": 5, "s11": 13}  # compiled drag: its learning answer


@pytest.fixture(scope="module")
def archive():
    with gzip.open(FIXTURES / "weekly-31.json.gz") as f:
        data = json.load(f)
    data["reencoded"] = [i for i, view in enumerate(data["views"]) if view.pop("reencoded", None)]
    for view in data["views"]:
        if isinstance(view["window_b64"], dict):
            view["window_b64"] = data["views"][view["window_b64"]["same_as"]]["window_b64"]
    return data


def relearn(client, observation, archive, monkeypatch, events):
    """The learning run from its recorded answers, each answered on its own look."""
    answers, views = archive["answers"], archive["views"]
    looks, stage = {}, 0
    for i in range(len(answers)):
        looks.setdefault(stage, views[i])
        stage += i not in UNACTED
    looks = [looks[k] for k in range(len(looks))]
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
        cache["events"] = []
        cache["result"] = relearn(client, observation, archive, monkeypatch, cache["events"])
        cache["skill"], cache["ctx"], _ = client.portal.call(
            client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
        )
    skill, ctx = deepcopy(cache["skill"]), deepcopy(cache["ctx"])
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    return skill, ctx


def shape(skill):
    return [(s["step_id"], s["action"], s["label"]) for s in skill["steps"]]


def test_learn_run_compiles_to_the_stored_skill(client, observation, archive, monkeypatch, learned):
    """The learning run compiles to the stored skill's steps (ids, actions, labels), with each
    drag's learned effect, the hover's reveal and the learned parameters it stored."""
    skill, ctx = relearned(client, observation, archive, monkeypatch, learned)
    stored, stored_ctx = archive["skill"], archive["context"]
    assert learned["result"]["compiled"]
    assert shape(skill) == shape(stored) and len(skill["steps"]) == 29
    assert sorted(ctx["drag_effects"]) == sorted(stored_ctx["drag_effects"]) == sorted(DRAGS)
    for key, effect in stored_ctx["drag_effects"].items():
        assert ctx["drag_effects"][key]["changed"] == effect["changed"], key
    assert sorted(ctx["hover_reveals"]) == sorted(stored_ctx["hover_reveals"])
    # The benchmark also passed the clip's path; this run passes the episode and output name.
    assert ctx["learned_parameters"].items() <= stored_ctx["learned_parameters"].items()
    offsets = [(s["step_id"], s.get("to_offset")) for s in skill["steps"] if s["action"] == "drag"]
    assert offsets == [(s["step_id"], s.get("to_offset")) for s in stored["steps"] if s["action"] == "drag"]


def replay_looks(archive, skill, moved):
    """The look before each compiled step and the end look, in the learning window or that
    window moved: the learning look right after the step before it (for s10, the look before
    learning's first hover; the hovers it compiled away left their rings in the later looks)."""
    views, answers = archive["views"], archive["answers"]
    at, found = 0, []
    for step in skill["steps"]:
        while answers[at]["label"] != step["label"] or answers[at]["action"] != step["action"]:
            at += 1
        found.append(at)
        at += 1
    frame = window(moved_view(views[0])) if moved else window(views[0])
    return [learned_look(views[i], frame) for i in [0, *(i + 1 for i in found)]]


@pytest.mark.parametrize("moved", [False, True], ids=["undertow", "iris_moved"])
@pytest.mark.parametrize("which", ["relearned", "stored"])
def test_replays_need_no_model(client, observation, archive, monkeypatch, learned, moved, which):
    """The week-2 and moved replays, of the relearned skill and of the skill attempt 31 stored:
    every step runs from the skill, with no model call, no heal and no effect stop, and every label
    names the week's clip, title and file."""
    skill, ctx = relearned(client, observation, archive, monkeypatch, learned)
    if which == "stored":
        skill, ctx = deepcopy(archive["skill"]), deepcopy(archive["context"])
        skill["skill_id"] = "weekly"
        client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    calls = []

    async def model(run, *args, **kwargs):
        calls.append(run)
        raise AssertionError("no model call in a compiled replay")

    monkeypatch.setattr(runner.Run, "model", model)
    events = []
    looks = replay_looks(archive, skill, moved)
    result, _ = replay(client, observation, skill, looks, monkeypatch, EPISODES[moved], events)
    assert not calls and result["telemetry"]["vlm_calls"] == result["telemetry"]["heals"] == 0
    stops = {"effect_changed", "replay_resolve_failed", "heal_not_persisted"}
    assert not [name for name, _ in events if name in stops]
    assert {row["source"] for row in result["steps"]} == {"compiled"}
    # Every step ran, and its two select-alls before typing (s3, s8: the timecode field).
    assert [row["step_id"] for row in result["steps"] if "_" not in row["step_id"]] == [
        s["step_id"] for s in skill["steps"]
    ]
    labels = [row["label"] for row in result["steps"]]
    assert not [label for label in labels if "ember" in label.lower()]
    # The event log keeps each step's core time (round 29, G8).
    steps = [kw for name, kw in events if name == "step"]
    assert steps and all(isinstance(kw.get("core_ms"), float) and kw["core_ms"] >= 0 for kw in steps)


def test_learning_drags_raise_no_effect_stop(archive):
    """Each of the four drags, judged against its stored learned effect on the learning run's own
    looks before and after it (and on the same looks in a moved window), is no EFFECT_CHANGED."""
    views, effects = archive["views"], archive["context"]["drag_effects"]
    steps = {s["step_id"]: s for s in archive["skill"]["steps"]}
    for key, i in DRAGS.items():
        before, after = views[i], views[i + 1]
        # Where the skill grips (s11's answer named a revealed mark, which only its hover knew).
        frame = window(before)
        rx, ry = steps[key]["relative_window_xy"]
        grip = frame["x"] + rx * frame["w"], frame["y"] + ry * frame["h"]
        assert effect_mismatch(effects[key], before, after, grip) is None, key
        now = measure_effect(before, after, grip)
        assert now["changed"] == effects[key]["changed"], key
        if key == "s11":
            # Round 30 (Gemini r29 block 1): the fade drag's clip is measured on both looks, under
            # the tooltip at its corner, never lost; round 29 learned s11 blind to its ends.
            assert {"item_left", "item_right"} <= set(now["unchanged"]) and not now.get("item_lost")
            relearned = now | dict(after={})
            assert effect_mismatch(relearned, before, after, grip) is None
        shifted = moved_view(before), moved_view(after)
        frame, old = window(shifted[0]), window(before)
        moved = grip[0] + frame["x"] - old["x"], grip[1] + frame["y"] - old["y"]
        assert effect_mismatch(effects[key], *shifted, moved) is None, key


def test_benchmark_rows(archive):
    """What the VM run recorded: the learn run's 36 calls, then three replays with none."""
    rows = archive["runs"]
    assert [(r["vlm_calls"], r["heals"], r["drag_count"], r["success"]) for r in rows] == [
        (36, 0, 4, True), (0, 0, 4, True), (0, 0, 4, True), (0, 0, 4, True)
    ]
