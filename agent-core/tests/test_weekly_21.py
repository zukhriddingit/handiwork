"""Attempt 21. Original database skill/context, 31 answers, AX and window JPEGs
at each action boundary (last look for repeated calls), and both heal screens.
No later replay frames were captured. Reproject the learn screens as in week 19.
"""

import gzip
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from test_service import Daemon, send
from test_weekly_11 import correction_view, encode
from test_weekly_14 import translate
from test_weekly_19 import ROOT, capture
from test_weekly_replay import SIGNALS, executor

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace, compile_trace, compress, missed_drag
from handiwork_core.compiler.skill_executor import match_anchor
from handiwork_core.grounding.drag_landing import drag_readbacks, measure_landing
from handiwork_core.grounding.gesture_structure import matching_edge
from handiwork_core.grounding.hybrid_grounder import decode_image, global_point, model_target, nodes


@pytest.fixture(scope="module")
def filed():
    with gzip.open(Path(__file__).parent / "fixtures/weekly-21.json.gz") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def first_six(filed):
    _, _, answers, views, _ = filed
    entries = []
    for i, action in enumerate(answers[:6]):
        before, after = views[i : i + 2]
        grip = model_target(action, before)
        landing = measure_landing(before, after, grip) if grip.drop else None
        entries.append(Trace(action, before, grip, after, landing=landing))
    return entries


def test_drop_and_nudge(first_six):
    drop, nudge, click = first_six[:3]
    note = drop.landing.describe()
    assert drop.landing.item.leading == nudge.landing.item.leading == 165.6
    assert "left edge ≈ 00:00:00.00 at the start of the ruler" in note
    assert "Total Duration was 00:00:00.033, now 00:00:08.000" in note
    assert "00:00:00.267" not in note and not drop.landing.offers_mark
    assert nudge.landing.length_pt == pytest.approx(1.024)
    assert not missed_drag(nudge, click)
    assert compress(first_six) == [drop, *first_six[2:]]


@pytest.mark.parametrize(
    "fault",
    [
        "selection",
        "modifier",
        "destructive",
        "value",
        "edge",
        "long",
        "other_row",
        "missing",
        "shortcut",
    ],
)
def test_preserve_unproven_or_needed_drag(first_six, fault):
    entries = deepcopy(first_six)
    nudge = entries[1]
    if fault == "selection":
        entries[2].target.node = dict(role="AXButton", title="Apply")
    elif fault in {"modifier", "destructive"}:
        nudge.action.update(
            dict(modifiers=["alt"]) if fault == "modifier" else dict(risk_level="destructive")
        )
    elif fault == "value":
        nodes(nudge.after)[65]["value"] = "00:00:07.967"
    elif fault == "edge":
        nudge.landing = replace(nudge.landing, item=replace(nudge.landing.item, stationary_end=None))
    elif fault == "long":
        nudge.target.drop.x -= 4
        nudge.landing = replace(nudge.landing, release=(nudge.target.drop.x, 574), length_pt=5.024)
    elif fault == "other_row":
        entries[-1].target.y += 50
    elif fault == "missing":
        entries.pop()
    else:
        entries[4].action.update(key="delete")
    assert nudge in compress(entries)


class Sequence(Daemon):
    def __init__(self, observation, looks, steps):
        super().__init__(observation)
        self.looks = looks
        self.steps = steps
        self.typed_values = []

    def snapshot(self):
        return self.obs | self.looks[self.stage] | dict(observation_id=str(uuid4()), captured_pid=321)

    def act(self, p):
        if p["step_id"].endswith("_select_all"):
            return True
        expected = self.steps[self.stage]
        assert (p["step_id"], p["action"]) == (expected["step_id"], expected["action"])
        if p["action"] == "type":
            self.typed_values.append(p["text"])
        if p["action"] == "drag":
            delta = expected["to_offset"]
            assert p["to_x"] - p["x"] == pytest.approx(delta["dx"])
        self.stage += 1
        return True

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
                max_steps=40,
                allow_heal=True,
                **options,
            )
        assert result["ok"], (self.stage, result["error"])
        assert self.stage == len(self.steps)
        assert self.typed_values[-2:] == [episode, "weekly-" + episode.lower()]
        return result


def recompile(client, observation, filed, monkeypatch):
    original, context, answers, views, _ = filed
    replies = iter(answers)

    async def recorded(run):
        return runner.clean_action(next(replies))

    daemon = Sequence(observation, views, original["steps"])
    with monkeypatch.context() as patch:
        patch.setattr(runner.Run, "model", recorded)
        result = daemon.play(client, "EMBER")
    assert result["compiled"] and next(replies, None) is None
    skill, ctx, _ = client.portal.call(client.app.state.service.store.lookup, views[0]["bundle_id"], "weekly")
    assert ctx["defaults"] == context["defaults"]
    assert ctx["drag_corrections"] == {"s6": "s5"}
    assert ctx["media_edges"]["s5"] == context["media_edges"]["s6"]
    assert len(skill["steps"]) == 27
    for i, step in enumerate(skill["steps"], 1):
        old = original["steps"][0 if i == 1 else i]
        assert step["step_id"] == f"s{i}"
        assert step.get("depends_on", []) == ([f"s{i - 1}"] if i > 1 else [])
        assert step["label"] == old["label"]
    return skill, ctx


def reconstruction(views, heal, moved):
    # The saved failure screen is the first post-drop observation, before
    # selection. Use it verbatim for the very next action, now a field click.
    looks = []
    live = decode_image(heal["window_b64"])
    for i, view in enumerate(views):
        if i == 1:
            continue
        if i == 2:
            looks.append(heal)
            continue
        if view["window_frame"]["w"] != 1024:
            looks.append(view)
            continue
        obs = translate(view, heal)
        image = decode_image(obs["window_b64"])
        # The replay windows are one point taller. Pad the bottom without
        # stretching the original UI or changing the timeline's pixel scale.
        canvas = live.copy()
        canvas.paste(image)
        if i == 5:
            # Same 6 s playhead on the original 8 s clip. Preserve the
            # real cross-clip pixels and AX labels, including stale globals.
            with gzip.open(ROOT / "views.json.gz") as f:
                trim = capture(json.load(f)[2], "b61" if moved else "bf1")
            looks.append(trim | dict(window_number=heal["window_number"]))
            continue
        elif i == 6:
            # Real cross-clip post-trim grip, as in the round-17 reconstruction.
            other = decode_image(correction_view(moved, "approved")["window_b64"])
            canvas.paste(other.crop((185, 578, 555, 750)), (185, 578))
        elif i == 9:
            # The patch ends at x=429, five pixels inside the learned
            # stroke at x=434. The top and trailing borders remain Ember's.
            if moved:
                # Keep Qt's stale global ruler frames as in the saved heal.
                for node, old in zip(nodes(obs), nodes(view), strict=True):
                    if node["role"] == "AXStaticText" and old.get("frame", {}).get("y") == 508:
                        node["frame"] = old["frame"].copy()
            canvas.paste(live.crop((395, 621, 504, 682)), (320, 621))
        obs["window_image_size"] = heal["window_image_size"]
        looks.append(encode(obs, canvas))
    return looks


@pytest.mark.parametrize("index,episode,distance", [(0, "UNDERTOW", 20), (1, "IRIS", 10)])
def test_full_replay(client, observation, filed, monkeypatch, index, episode, distance):
    original, _, _, views, heals = filed
    heal = heals[index]
    nudge = original["steps"][1]
    point = global_point(heal["window_frame"], *nudge["relative_window_xy"])
    diagnostic = {}
    assert match_anchor(nudge, heal, point, diagnostic) is None
    assert diagnostic["distance"] == distance
    skill, ctx = recompile(client, observation, filed, monkeypatch)
    looks = reconstruction(views, heal, bool(index))
    daemon = Sequence(observation, looks, skill["steps"])
    events = []
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    result = daemon.play(client, episode, skill_id=skill["skill_id"])
    assert any(name == "drag_grip_verification" and data["verified"] for name, data in events)
    assert result["telemetry"]["vlm_calls"] == result["telemetry"]["heals"] == 0
    resolved = {s["step_id"]: s["resolved_by"] for s in result["steps"]}
    assert resolved["s2"] == "ax"
    assert all(resolved[key] == "relative_xy" for key in ("s5", "s6", "s9"))

    # The new thumbnail really does defeat the archived fade hash. Require
    # measured trim, duration and top border, even on the moved window.
    fade = skill["steps"][8]
    view = looks[8]
    if index:
        assert any(n.get("value") == "00:00:04" and n["frame"]["x"] == 294 for n in nodes(view))
    aim = global_point(view["window_frame"], *fade["relative_window_xy"])
    assert match_anchor(fade, view, aim) is None
    ex = executor((skill, ctx), view)
    target = ex.target(fade, SIGNALS)
    assert target.media_edge["trimmed"] == 6 and target.media_edge["trim_target"] == pytest.approx(347.2)
    assert (target.x, target.y) == pytest.approx(aim, abs=1)
    image = decode_image(view["window_b64"])
    image.paste("black", (192, 598, 449, 635))
    broken = encode(view, image)
    assert runner.gesture_change(view, broken, target) == "grip.edge_changed"
    ex.run.obs = broken
    assert ex.target(fade, SIGNALS) is None
    ex.run.obs = deepcopy(view)
    nodes(ex.run.obs)[65]["value"] = "00:00:05.900"
    assert ex.target(fade, SIGNALS) is None
    ex.run.obs = view
    ex.context["media_edges"].pop("s5")
    assert ex.target(fade, SIGNALS) is None


@pytest.mark.parametrize("fault", ["selection_border", "guide", "playhead", "same_strip"])
def test_nudge_selection(first_six, fault):
    entries = deepcopy(first_six)
    body, trim = entries[1], entries[-1]
    if fault == "selection_border":
        image = decode_image(body.after["window_b64"])
        # Recolour the existing border only, keeping the item in place.
        image.paste("cyan", (508, 655, 509, 705))
        body.after = encode(body.after, image)
        body.landing = measure_landing(body.observation, body.after, body.target)
        assert body.landing.item.leading == 165.6 and body.landing.item.stationary_end is None
    elif fault == "guide":
        trim.landing = replace(trim.landing, guide=True)
    elif fault == "playhead":
        scale = trim.landing.ruler
        scale = replace(scale, playhead=replace(scale.playhead, x=trim.target.x + 1))
        trim.landing = replace(trim.landing, ruler=scale)
    else:
        trim.target.y -= 14
        trim.target.drop.y -= 14
        trim.landing = measure_landing(trim.observation, trim.after, trim.target)
    assert (body not in compress(entries)) == (fault == "same_strip")


# Track V1 heights of the recorded window (y = 30): the actual drop, the
# middle of the thumbnail strip, which crosses its first seam, and below it.
V1_HEIGHTS = [519.6, 533.6, 554.6, 564.6, 574.6]


@pytest.fixture(scope="module")
def s1_drops(filed):
    """The real s1 pairs: Ember from attempts 21 and 22, and the first saved
    post-drop screens of the Undertow and moved Iris replays of attempt 21.
    The replay screens follow the learned pre-drop look, as in `reconstruction`.
    """
    _, _, answers, views, heals = filed
    with gzip.open(Path(__file__).parent / "fixtures/weekly-22.json.gz") as f:
        later = json.load(f)
    drops = dict(ember=(answers[0], views[0], views[1]), ember_22=(later[2][0], later[3][0], later[3][1]))
    for episode, heal in zip(("undertow", "iris"), heals, strict=True):
        before = translate(views[0], heal)
        canvas = decode_image(heal["window_b64"])
        canvas.paste(decode_image(before["window_b64"]))
        before["window_image_size"] = heal["window_image_size"]
        after = deepcopy(heal)
        if episode == "iris":
            # Qt kept the timeline labels' frames from before the window
            # moved. Move only the ruler labels with their real pixels.
            for node in nodes(after):
                if node["role"] == "AXStaticText" and node.get("value", "").startswith("00:"):
                    node["frame"] = node["frame"] | dict(x=node["frame"]["x"] + 36, y=node["frame"]["y"] + 30)
        drops[episode] = answers[0], encode(before, canvas), after
    return drops


@pytest.mark.parametrize("height", V1_HEIGHTS)
@pytest.mark.parametrize("episode", ["ember", "ember_22", "undertow", "iris"])
def test_origin_drop_anywhere_on_track(s1_drops, episode, height):
    answer, before, after = s1_drops[episode]
    grip = model_target(answer, before)
    shift = before["window_frame"]["x"], before["window_frame"]["y"] - 30
    grip.drop.y = height + shift[1]
    landing = measure_landing(before, after, grip)
    assert landing.item.leading == pytest.approx(165.6 + shift[0], abs=1)
    assert "left edge ≈ 00:00:00.00 at the start of the ruler" in landing.describe()


def solid_origin_item(drop, color, unrelated):
    before = decode_image(drop.observation["window_b64"])
    after = decode_image(drop.after["window_b64"])
    after.paste(color, (208, 620, 508, 725))
    if unrelated:
        # An existing item later on the same track, unchanged by the drop.
        for image in (before, after):
            image.paste("#c0c0c0", (800, 620, 1000, 725))
            image.paste("#4070a0", (803, 623, 997, 722))
    return encode(drop.observation, before), encode(drop.after, after)


@pytest.mark.parametrize("unrelated", [False, True], ids=["alone", "later_item"])
@pytest.mark.parametrize("color", ["#806040", "#101010"])
@pytest.mark.parametrize("height", V1_HEIGHTS)
def test_solid_origin_item(first_six, color, unrelated, height):
    drop = first_six[0]
    grip = deepcopy(drop.target)
    grip.drop.y = height
    landing = measure_landing(*solid_origin_item(drop, color, unrelated), grip)
    assert landing.item.leading == pytest.approx(landing.ruler.origin, abs=1)


@pytest.mark.parametrize("height", V1_HEIGHTS)
@pytest.mark.parametrize("gap", ["highlight", "two_tone", "occluded", "plain", "off_edge"])
def test_gap_is_not_an_item(first_six, gap, height):
    drop = deepcopy(first_six[0])
    drop.target.drop.y = height
    obs = deepcopy(drop.after)
    image = decode_image(obs["window_b64"])
    if gap == "off_edge":
        # A long item runs off the strip with no trailing border: its leading
        # thumbnail, then its plain body repeated to the window's edge.
        image.paste(image.crop((207, 620, 470, 725)), (257, 620))
        image.paste(image.crop((469, 620, 470, 725)).resize((image.width - 520, 105)), (520, 620))
    else:
        image.paste(image.crop((207, 620, 510, 725)), (257, 620))
    image.paste("#323232" if gap == "plain" else "#606060", (208, 620, 257, 725))
    if gap == "two_tone":
        image.paste("#909090", (208, 665, 257, 725))
    if gap == "occluded":
        image.paste("white", (215, 640, 238, 692))
        nodes(obs).append(
            dict(idx=9000, role="AXStaticText", value="item", frame=dict(x=166, y=526, w=39, h=84))
        )
    landing = measure_landing(drop.observation, encode(obs, image), drop.target)
    assert not landing or not landing.item or landing.item.leading > 195


@pytest.mark.parametrize("prior", [None, "--:--:--", "99"])
def test_anonymous_inspector(first_six, prior):
    drop = first_six[0]
    old, new = deepcopy((drop.observation, drop.after))
    label = dict(idx=9000, role="AXStaticText", value="100", frame=dict(x=811, y=360, w=30, h=16))
    if prior:
        nodes(old).append(
            label | dict(value=prior, frame=label["frame"] | dict(x=821 if prior == "99" else 811))
        )
    nodes(new).append(label)
    message, _ = drag_readbacks(old, new, drop.target, placement=drop.landing.ruler)
    assert "100" in message and "00:00:00.267" not in message and "00:00:04" not in message


@pytest.mark.parametrize("miss", [-14, 5])
def test_compensated_trim_and_clean_corner(filed, miss):
    _, _, answers, views, _ = filed
    trace = []
    for i in [5, 6, 9]:
        obs, after = views[i : i + 2]
        action = answers[i]
        target = model_target(action, obs)
        landing = measure_landing(obs, after, target)
        if i == 5:
            target.drop.x += miss
        if i == 9:
            landing = replace(landing, edge=landing.release)
        trace.append(Trace(action, obs, target, after, landing=landing, correction=i == 6))
    ctx = {"drag_corrections": {"s2": "s1"}}
    skill, _ = compile_trace("test", "test", trace, context=ctx)
    proof = ctx["media_edges"]["s3"]
    fade = skill["steps"][-1]
    ex = executor((skill, ctx), views[9])
    assert ex.target(fade, SIGNALS).media_edge["trim_target"] == pytest.approx(347.2)
    ex.context["media_edges"]["s1"]["head"] = 5
    assert ex.target(fade, SIGNALS) is None
    image = decode_image(views[9]["window_b64"])
    point = trace[-1].landing.grip
    r, g, b = proof["stroke"]
    assert matching_edge(image, proof["frame"], point, proof | dict(stroke=[r - 56, g, b]))
    assert not matching_edge(image, proof["frame"], point, proof | dict(stroke=[r - 56, g - 56, b]))


@pytest.mark.parametrize("missing", ["s1", "s2"])
def test_inferred_trim_link_selects_original_ruler(filed, monkeypatch, missing):
    from handiwork_core.compiler import skill_compiler

    _, _, answers, views, _ = filed
    trace = []
    for i in (5, 6, 9):
        obs, after = views[i:i + 2]
        grip = model_target(answers[i], obs)
        trace.append(Trace(answers[i], obs, grip, after, landing=measure_landing(obs, after, grip)))

    # Both real trims have usable rulers. Hide one to expose which was
    # selected when the correction is inferred solely from the landing.
    learn = skill_compiler.learn_structure

    def omit_one_ruler(context, *args, **kwargs):
        learn(context, *args, **kwargs)
        context.get("media_edges", {}).pop(missing, None)

    monkeypatch.setattr(skill_compiler, "learn_structure", omit_one_ruler)
    ctx = {}
    skill, _ = compile_trace("test", "test", trace, context=ctx)
    assert ctx["drag_corrections"] == {"s2": "s1"}
    assert ("s3" in ctx["media_edges"]) == (missing == "s2")
    if missing == "s2":
        ex = executor((skill, ctx), views[9])
        target = ex.target(skill["steps"][2], SIGNALS)
        assert target.media_edge["trim_target"] == pytest.approx(347.2)
