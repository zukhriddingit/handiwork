"""Attempt 30. All 45 learning answers and the model's look for each (views), the
four replay heal looks with the model's own heal answers, the three stored skill
revisions, the refused s13 gesture's fresh crop and the history the model got
right after that refusal. AX and window JPEGs are original; a capture that is
byte-identical to an earlier one is stored once (`same_as`). Cursor crops and
capture IDs are omitted.

The learning run hovered the clip's top-right corner (s10), dragged the
revealed fade handle, which stopped short (s11), hovered where it landed and
saw the ring (s12), then pressed exactly there and was refused before
dispatch: `grip.pixel_patch`, another pulse phase of the same ring (s13). Told
only to "locate it again", it hovered eight times at the clip's original
corner, clicked the clip body (s21), opened Filters (s23), dragged again from
the corner (s24), which changed nothing, and typed the fade's duration
(s25-s27). The compiled skill kept the corner drag. In week 2 and the moved
window the body click and the corner drag failed their picture anchors (the
footage differs every week), and the moved run's repair of the corner drag
trimmed the clip to 4.9 s while the run reported success.

Reconstruction limits: the replays saved only their heal looks. Those are
used for the step they were taken before (the body click and the step after
Filters, on the week's own footage and window); every other replay look is a
learning look, the last one at each stage, and the moved window translates it
(`test_weekly_26.moved_view`). The look after the moved run's repaired drag
was not saved: it is the heal look with the app's reported Total Duration set
to the 4.9 s the export showed (`trimmed`; the clip's tooltip and its outline
are left as they were).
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
from test_weekly_26 import moved_view
from test_weekly_replay import SIGNALS

from handiwork_core import runner
from handiwork_core.grounding.hybrid_grounder import Target, decode_image, nodes

FIXTURES = Path(__file__).parent / "fixtures"
EPISODES = {False: "UNDERTOW", True: "IRIS"}
# Answers given without an action executed: 12 was held (a landing hold), 13 was refused before
# dispatch (the s13 drag), 43 asked to look again and 44 was done.
UNACTED = {12, 13, 43, 44}
REFUSED = 13


@pytest.fixture(scope="module")
def archive():
    with gzip.open(FIXTURES / "weekly-30.json.gz") as f:
        data = json.load(f)
    for view in data["views"]:
        if isinstance(view["window_b64"], dict):
            view["window_b64"] = data["views"][view["window_b64"]["same_as"]]["window_b64"]
    return data


def stages(answers):
    at, stage = [], 0
    for i in range(len(answers)):
        at.append(stage)
        stage += i not in UNACTED
    return at


def refused_look(archive):
    """The fresh capture the s13 dispatch check took: its approved look with the saved crop."""
    gesture = archive["gesture"]
    view = deepcopy(archive["views"][REFUSED])
    image = decode_image(view["window_b64"]).convert("RGB")
    with Image.open(FIXTURES / "weekly-30-s13-fresh.png") as fresh:
        image.paste(fresh.convert("RGB"), tuple(gesture["fresh"]["crop_px"][:2]))
    return encode(view, image)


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
                # As the benchmark task binds them (dense_shotcut_weekly*.yaml): an omitted learned
                # parameter is one the run leaves as learned (round 30, `label_bindings`).
                parameters=dict(
                    episode=episode, output_name="weekly-" + episode.lower(),
                    clip_path=f"tmp/weekly/{episode.lower()}.mp4",
                ),
                max_steps=70,
                **dict(allow_heal=True) | options,
            )


def relearn(client, observation, archive, monkeypatch, events, *, histories=None, keep_ring_refusal=True):
    """The learning run from its recorded answers. With `keep_ring_refusal` the s13 press meets
    the refusal it really met (round 28 accepts it: `test_s13_ring_grip_is_accepted`)."""
    answers, views = archive["answers"], archive["views"]
    at = stages(answers)
    looks = {}
    for i, stage in enumerate(at):
        looks.setdefault(stage, views[i])
    looks = [looks[stage] for stage in range(len(looks))]
    responses = iter(enumerate(answers))

    class Learn(Weekly):
        swapped = False

        def respond(self, ws, env):
            if env["type"] == "flight_path_preview" and current[0] == REFUSED and not self.swapped:
                self.swapped = True
                self.looks[self.stage] = refused_look(archive)
            super().respond(ws, env)

        def act(self, p):
            if p["action"] == "type":
                self.typed_values.append(p["text"])
            self.stage += 1
            return True

    current = [None]

    async def recorded(run):
        i, answer = next(responses)
        current[0] = i
        looks[daemon.stage] = views[i]
        if histories is not None:
            histories.append(list(run.history))
        return runner.clean_action(answer)

    daemon = Learn(observation, looks, None)
    with monkeypatch.context() as patch:
        if keep_ring_refusal:
            patch.setattr(runner, "revealed_ring_holds", lambda *a: False)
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
        events, histories = cache["events"], cache["histories"] = [], []
        result = relearn(client, observation, archive, monkeypatch, events, histories=histories)
        assert result["compiled"]
        cache["skill"], cache["ctx"], _ = client.portal.call(
            client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
        )
    skill, ctx = deepcopy(cache["skill"]), deepcopy(cache["ctx"])
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    return skill, ctx


def learned_look(view, frame):
    """A learning look in this replay's window: nodes move with it, and a taller window repeats
    the last image row (the UI is neither stretched nor shifted)."""
    view = deepcopy(view)
    old = view["window_frame"]
    dx, dy = frame["x"] - old["x"], frame["y"] - old["y"]
    if old["w"] != 1024:
        return moved_view(view) if dx or dy else view  # the export sheet keeps its own frame
    for node in nodes(view):
        if (box := node.get("frame")) and node["role"] not in {"AXMenuBar", "AXMenuBarItem"}:
            box["x"] += dx
            box["y"] += dy
    view["window_frame"] = view["ax_tree_json"]["window_frame"] = dict(frame)
    image = decode_image(view["window_b64"]).convert("RGB")
    height = round(image.width * frame["h"] / frame["w"])
    canvas = Image.new("RGB", (image.width, height))
    canvas.paste(image)
    canvas.paste(image.crop((0, image.height - 1, image.width, image.height)), (0, image.height))
    return encode(view | dict(window_image_size=dict(w=image.width, h=height)), canvas)


def step_answers(archive, skill):
    """The learning answer each compiled step came from, in order (labels are the model's own)."""
    answers, at, found = archive["answers"], 0, []
    for step in skill["steps"]:
        while answers[at]["label"] != step["label"] or answers[at]["action"] != step["action"]:
            at += 1
        found.append(at)
        at += 1
    return found


def heal_views(archive, moved):
    run = "run-20261214-9d814a15d1" if moved else "run-20261214-7f10a40392"
    return {h["failing_step"]["step_id"]: h["view"] for h in archive["heals"] if h["run"] == run}


def replay_looks(archive, skill, moved, *, body=None):
    """The look before each compiled step and the end look. The week's own heal looks stand
    where they were taken: before the body click and before the step after Filters."""
    views, healed = archive["views"], heal_views(archive, moved)
    frame = healed["s12"]["window_frame"]
    at = step_answers(archive, skill)
    looks = [learned_look(views[i], frame) for i in [*at, 43]]
    filters = next(k for k, s in enumerate(skill["steps"]) if s["label"].startswith("Filters radio"))
    looks[filters - 1] = body or healed["s12"]
    looks[filters + 1] = healed["s14"]
    return looks


class Replay(Weekly):
    def __init__(self, observation, looks, steps, after=None):
        super().__init__(observation, looks, steps)
        self.after = after or {}

    def act(self, p):
        if (look := self.after.get(p["step_id"])) is not None:
            # A repaired drag: its travel is the model's, and the next look is what it did.
            self.looks[self.stage + 1] = look
            assert (p["step_id"], p["action"]) == (self.steps[self.stage]["step_id"], "drag")
            self.stage += 1
            return True
        return super().act(p)


def replay(client, observation, skill, looks, monkeypatch, episode, events, **options):
    daemon = Replay(observation, looks, skill["steps"], options.pop("after", None))
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    return daemon.play(client, episode, skill_id=skill["skill_id"], **options), daemon


def executed(daemon):
    return [e["payload"] for e in daemon.messages if e["type"] == "execute_step"]


def test_learn_run_compiles_without_the_lasting_noop_drag(client, observation, archive, monkeypatch, learned):
    """D4: learn s24 (the second corner drag) changed nothing that lasted, so it is no step."""
    skill, ctx = relearned(client, observation, archive, monkeypatch, learned)
    stored = archive["revisions"][0][0]["steps"]
    assert [s["label"] for s in stored if s["step_id"] == "s14"] == [archive["answers"][25]["label"]]
    assert len(skill["steps"]) == len(stored) - 1 == 30
    assert archive["answers"][25]["label"] not in [s["label"] for s in skill["steps"]]
    # D3: the body click is bound to its item; D4: every drag's learned effect is kept.
    assert ctx["item_points"]["s12"]["along"] == pytest.approx(0.5, abs=0.01)
    assert sorted(ctx["drag_effects"]) == ["s1", "s11", "s5", "s6"]
    total = "AXStaticText|Total Duration|QApplication.MainWindow.centralWidget.Player.DockToolBar.QLabel"
    assert ctx["drag_effects"]["s5"]["changed"] == {total: -1, "item_right": -1}
    assert "item_left" in ctx["drag_effects"]["s5"]["unchanged"]
    assert ctx["drag_effects"]["s11"]["changed"] == {} and total in ctx["drag_effects"]["s11"]["unchanged"]


def test_s24_left_only_the_pointer_ring_and_a_tooltip(archive):
    """What learn s24 changed: pixels only within 14 pt of its release (the hover-only ring under
    the pointer), and two unnamed tooltips: a new "00:00.000" at the pointer and the ruler's
    hover time gone. Every app value,
    the fade's Duration field (00:00:01.100, set by the s11 drag) and Total Duration (6.000) the
    same."""
    from handiwork_core.grounding.drag_effect import effect_values, lasting_noop_drag

    before, after = archive["views"][25], archive["views"][26]
    answer, frame = archive["answers"][25], before["window_frame"]

    def point(x, y):
        return frame["x"] + x * frame["w"], frame["y"] + y * frame["h"]

    grip, release = point(answer["x"], answer["y"]), point(answer["to_x"], answer["to_y"])
    assert effect_values(before) == effect_values(after)
    assert effect_values(after)["AXTextField|#1"] == "00:00:01.100"
    def unnamed(view):
        return {
            (n.get("value"), n["frame"]["x"], n["frame"]["y"]) for n in nodes(view)
            if n["role"] == "AXStaticText" and not n.get("title") and not n.get("description")
        }

    # The "(new)" readout: a tooltip the press raised at the pointer; the ruler's hover tooltip left.
    assert unnamed(after) - unnamed(before) == {("00:00.000", 332, 515)}
    assert unnamed(before) - unnamed(after) == {("00:00:03.400", 293, 502)}
    import math

    assert lasting_noop_drag(before, after, release, math.dist(grip, release))
    # Not when the release is elsewhere: the ring is then a change the pointer does not explain.
    assert not lasting_noop_drag(before, after, (release[0] - 40, release[1]), 60)


def test_s13_ring_grip_is_accepted(archive, monkeypatch):
    """D1: the s13 press on the ring revealed where s11 landed was refused as a changed pixel
    patch. It was the same ring in another pulse phase (12 pt, then 17 pt, centres 0.5 pt apart).
    It is fitted as a ring now. Without that fit (as before), the same look is refused."""
    gesture = archive["gesture"]
    assert gesture["reason"] == "grip.pixel_patch" and gesture["hover_samples"] == 0
    approved, fresh = archive["views"][REFUSED], refused_look(archive)
    x, y = gesture["point"]
    box = dict(x=x - 7.5, y=y - 7.5, w=15, h=15)
    grip = Target(x, y, signal="relative_xy", reveal_box=box)
    grip.drop = Target(x - 31.7, y, signal="relative_xy")
    offset = dict(dx=-31.7, dy=0)
    assert runner.gesture_change(approved, fresh, grip, to_offset=offset) is None
    monkeypatch.setattr(runner, "revealed_ring_holds", lambda *a: False)
    assert runner.gesture_change(approved, fresh, grip, to_offset=offset) == "grip.pixel_patch"


def test_refused_drag_note_says_nothing_changed(client, observation, archive, monkeypatch, learned):
    """D2: before, the model read "Locate it again" and hovered the clip's original corner eight
    times. Now it reads that nothing was pressed or changed, and where the handle landed."""
    relearned(client, observation, archive, monkeypatch, learned)
    assert archive["refused_history"][-1].endswith("Locate it again.")
    note = learned["histories"][REFUSED + 1][-1]
    assert "No action ran: nothing was pressed and nothing changed." in note
    assert "The fade handle is still where it landed, near (0.30364, 0.73968)" in note
    assert "Hover there again, then grip the revealed mark." in note
    assert "corner" not in note


@pytest.mark.parametrize("moved", [False, True], ids=["week_2", "moved"])
def test_replays_need_no_model(client, observation, archive, monkeypatch, learned, moved):
    """D3: the body click is found on the week's own item and window; its footage is never
    compared. Week 2 (undertow) and the moved window (iris) replay with no model call."""
    skill, _ = relearned(client, observation, archive, monkeypatch, learned)
    looks = replay_looks(archive, skill, moved)
    events = []
    result, daemon = replay(client, observation, skill, looks, monkeypatch, EPISODES[moved], events)
    assert result["ok"], (daemon.stage, result["error"])
    assert daemon.stage == len(skill["steps"])
    assert result["telemetry"]["vlm_calls"] == result["telemetry"]["heals"] == 0
    assert daemon.typed_values[-2:] == [EPISODES[moved], "weekly-" + EPISODES[moved].lower()]
    assert not any(name in {"replay_resolve_failed", "effect_changed"} for name, _ in events)
    # D5: the preview, the overlay (it draws the preview's labels) and the step rows name this
    # week's clip, title and file, never the learned "ember".
    previews = [e["payload"] for e in daemon.messages if e["type"] == "flight_path_preview"]
    labels = [s["label"] for preview in previews for s in preview["steps"]]
    labels += [row["label"] for row in result["steps"]]
    assert labels and not [label for label in labels if "ember" in label.lower()]
    assert any(EPISODES[moved].lower() + ".mp4" in label for label in labels)
    body = next(p for p in executed(daemon) if p["step_id"] == "s12")
    frame = looks[11]["window_frame"]
    assert (body["x"] - frame["x"], body["y"] - frame["y"]) == pytest.approx((256.0, 544.0), abs=1)


def displaced(view, dx=0, dy=0, width=None):
    """The body-click look with the item's band shifted (another start or track) or cut short."""
    view = deepcopy(view)
    image = decode_image(view["window_b64"]).convert("RGB")
    frame = view["window_frame"]
    sx = image.width / frame["w"]
    left, right = round(166 * sx), round(352 * sx)
    top, bottom = round(522 * sx), round(620 * sx)
    band = image.crop((left, top, right, bottom))
    empty = Image.new("RGB", band.size, (50, 50, 50))
    image.paste(empty, (left, top))
    if width:
        band = band.crop((0, 0, round(width * sx), band.height))
    image.paste(band, (left + round(dx * sx), top + round(dy * sx)))
    return encode(view, image)


@pytest.mark.parametrize("fault", ["other_track", "other_start", "other_duration"])
def test_body_click_refuses_another_item(client, observation, archive, monkeypatch, learned, fault):
    """D3: no item at the learned place, on another track or of another length is no target."""
    from handiwork_core.grounding.gesture_structure import locate_item_point

    skill, ctx = relearned(client, observation, archive, monkeypatch, learned)
    item = ctx["item_points"]["s12"]
    look = heal_views(archive, True)["s12"]
    assert locate_item_point(look, item) is not None
    fault_look = {
        "other_track": lambda v: displaced(v, dy=-60),
        "other_start": lambda v: displaced(v, dx=40),
        "other_duration": lambda v: displaced(v, width=150),
    }[fault](look)
    assert locate_item_point(fault_look, item) is None


def without_pruning(client, observation, archive, monkeypatch):
    """Attempt 30's own skill shape: the no-op corner drag kept (as s14), bound to nothing but its
    relative point, as the stored skill was. Its learned effect: nothing changed."""
    from handiwork_core.compiler import skill_compiler

    with monkeypatch.context() as patch:
        patch.setattr(skill_compiler, "left_nothing", lambda *entry: False)
        relearn(client, observation, archive, monkeypatch, [])
    skill, ctx, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    assert skill["steps"][13]["label"] == archive["answers"][25]["label"]
    ctx["item_points"].pop("s14", None)
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
    return skill, ctx


def trimmed(view):
    """The look after the moved run's repaired drag, which trimmed the clip (export: 4.9 s). Only
    Total Duration is edited: the tooltip and the clip's outline keep the heal look's 6 s."""
    view = deepcopy(view)
    for node in nodes(view):
        if node.get("title") == "Total Duration":
            node["value"] = "00:00:04.900"
    return view


@pytest.mark.parametrize("checked", [True, False], ids=["checked", "before_round_28"])
def test_moved_trim_repair_stops_with_effect_changed(client, observation, archive, monkeypatch, checked):
    """D4: the moved run repaired the corner drag with a press at the clip's corner, which trimmed
    the clip and reported success (reproduced without the check). The repair's effect is not the
    learned one: EFFECT_CHANGED, ok false, and the skill is not patched."""
    from handiwork_core.compiler import skill_executor

    if not checked:
        monkeypatch.setattr(skill_executor, "effect_mismatch", lambda *a: None)
        monkeypatch.setattr(skill_executor, "effect_verdict", lambda *a: (None, ""))
    skill, ctx = without_pruning(client, observation, archive, monkeypatch)
    assert ctx["drag_effects"]["s14"]["changed"] == {}
    healed = heal_views(archive, True)
    looks = replay_looks(archive, skill, True)
    # The drag is the step after Filters: its look is the heal look, and phash over footage fails.
    assert looks[13] is healed["s14"]
    answer = next(h["answer"] for h in archive["heals"] if h["run"].endswith("9d814a15d1")
                  and h["failing_step"]["step_id"] == "s14")
    calls = []

    async def model(run, *args, **kwargs):
        calls.append(run)
        return runner.clean_action(answer)

    monkeypatch.setattr(runner.Run, "model", model)
    events = []
    result, daemon = replay(
        client, observation, skill, looks, monkeypatch, "IRIS", events, after={"s14": trimmed(healed["s14"])}
    )
    assert len(calls) == 1
    if not checked:
        assert result["ok"] and result["telemetry"]["heals_saved"] == 1  # the silent wrong edit
        return
    assert not result["ok"] and result["error"] == "EFFECT_CHANGED" and daemon.stage == 14
    row = result["steps"][-1]
    assert (row["step_id"], row["source"], row["ok"]) == ("s14", "healed", False)
    assert row["error_code"] == "EFFECT_CHANGED"
    assert result["telemetry"]["heals_saved"] == 0
    drag = executed(daemon)[-1]
    assert drag["step_id"] == "s14" and drag["action"] == "drag"
    evidence = next(kw for name, kw in events if name == "effect_changed")
    assert evidence["learned"] == "unchanged" and "Total Duration" in evidence["key"]
    assert (evidence["before"], evidence["after"]) == ("00:00:06.000", "00:00:04.900")
    assert not any(name == "skill_patched" for name, _ in events)
    stored, _, _ = client.portal.call(
        client.app.state.service.store.lookup, archive["views"][0]["bundle_id"], "weekly"
    )
    assert stored["version"] == skill["version"] and stored["steps"] == skill["steps"]


def stored_skills(archive):
    """Attempt 27's and attempt 30's skills as the benchmark stored them (labels learned on
    ember; no learned parameters in their context)."""
    with open(FIXTURES / "weekly-27-skill.json") as f:
        weekly_27 = json.load(f)
    yield "attempt_27", weekly_27["skill"], weekly_27["context"]
    for doc, ctx in archive["revisions"]:
        yield f"attempt_30_v{doc['version']}", doc, ctx


@pytest.mark.parametrize("episode", ["UNDERTOW", "IRIS"])
def test_labels_name_the_bound_values(archive, episode):
    """D5: every replay label of attempts 27's and 30's skills names the bound clip, title and file."""
    from handiwork_core.compiler.skill_compiler import bind_label, bind_text, label_bindings

    lower = episode.lower()
    values = dict(episode=episode, output_name=f"weekly-{lower}", clip_path=f"tmp/weekly/{lower}.mp4")
    for name, skill, ctx in stored_skills(archive):
        learned = [s["label"] for s in skill["steps"]]
        assert any("ember" in label.lower() for label in learned), name
        bound = ctx["defaults"] | values
        steps = [bind_label(bind_text(s, bound), label_bindings(ctx, bound)) for s in skill["steps"]]
        labels = [s["label"] for s in steps]
        assert not [label for label in labels if "ember" in label.lower()], name
        assert f"{lower}.mp4" in labels[0], name
        assert [s["text"] for s in steps if s["action"] == "type"][-2:] == [episode, f"weekly-{lower}"], name
        # Only labels change: the stored steps keep what was learned.
        assert [s["label"] for s in skill["steps"]] == learned


def test_label_binding_keeps_other_words():
    from handiwork_core.compiler.skill_compiler import bind_label, label_bindings

    ctx = dict(defaults=dict(episode="EMBER"), learned_parameters=dict(clip_path="tmp/weekly/ember.mp4"))
    pairs = label_bindings(ctx, dict(episode="Iris", clip_path="tmp/weekly/iris.mp4"))
    step = dict(label="Drag ember.mp4 (Ember, EMBER) past embers and remember")
    # Round 29 (Gemini r28, block 2): a mixed-case bound value is shown as bound; only a one-case
    # value takes the label's case.
    assert bind_label(step, pairs)["label"] == "Drag iris.mp4 (Iris, Iris) past embers and remember"
    pairs = label_bindings(ctx, dict(episode="IRIS", clip_path="tmp/weekly/iris.mp4"))
    assert bind_label(step, pairs)["label"] == "Drag iris.mp4 (Iris, IRIS) past embers and remember"
    assert bind_label(step, []) is step
