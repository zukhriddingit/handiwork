import base64
import io
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_drag import SCREEN
from test_service import Daemon, send

from handiwork_core.contracts import CoreError
from handiwork_core.grounding.drag_landing import EDGE_ID
from handiwork_core.grounding.hover_reveal import HoverReveal, hover_reveal, resolve_marks
from handiwork_core.grounding.hybrid_grounder import Target, center, decode_image
from handiwork_core.grounding.prompting import render_request
from handiwork_core.runner import COMPILED, HYBRID, PURE
from handiwork_core.vlm.mock import MockProvider

POINTER = Target(-240, 109)
HOVER = dict(action="hover", ax_id=None, x=240 / 320, y=74 / 180)
GRIP = dict(action="drag", ax_id=-1, to_x=130 / 320, to_y=72 / 180)
DROP = dict(action="drag", ax_id=None, x=130 / 320, y=72 / 180, to_ax_id=-1)
CLICK = dict(action="click", ax_id=-1)


def scene(obs, change="", scale=2, shift=0, *, guide=None, badge=False):
    image = Image.new("RGB", (320 * scale, 180 * scale), "#222426")
    draw = ImageDraw.Draw(image)

    def box(x, y, w, h):
        return x * scale, y * scale, (x + w) * scale - 1, (y + h) * scale - 1

    draw.rectangle(box(50, 68, 195, 77), fill="#315c81")
    if change in ("bar", "bar_circle"):
        draw.rectangle(box(240, 68, 5, 77), fill="black")
    if change in ("circle", "both", "bar_circle"):
        draw.ellipse(box(231 + shift, 65, 14, 14), fill="#bbcddd")
    if change in ("tooltip", "both"):
        draw.rectangle(box(90, 29, 93, 28), fill="white")
    if change == "panel":
        draw.rectangle(box(80, 10, 230, 150), fill="white")
    if guide == "vertical":
        draw.rectangle(box(245, 0, 2, 180), fill="white")
    if guide == "horizontal":
        draw.rectangle(box(0, 79, 320, 2), fill="white")
    if guide == "old":
        draw.rectangle(box(110, 0, 2, 180), fill="white")
    if badge:
        draw.rectangle(box(208, 86, 8, 8), fill="white")
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=82)
    return obs | dict(
        window_b64=base64.b64encode(buf.getvalue()).decode(),
        image_media_type="image/jpeg",
        window_image_size=dict(w=image.width, h=image.height),
    )


def test_replay_matches_nearest_box_within_size_and_center_limits():
    def box(dx, w, h):
        return dict(x=dx - w / 2, y=-h / 2, w=w, h=h)

    boxes = {-1: box(5, 20, 8), -2: box(2, 28, 12), -3: box(0, 29, 8), -4: box(1, 20, 13)}
    found = HoverReveal(0, 0, boxes, {})
    assert found.match((0, 0), (20, 8)) is boxes[-2]
    del boxes[-2]
    assert found.match((0, 0), (20, 8)) is boxes[-1]
    boxes[-1] = box(5.1, 20, 8)
    assert found.match((0, 0), (20, 8)) is None


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("change", ["circle", "both"])
def test_circle_center_in_points(observation, scale, change):
    before = scene(observation, scale=scale)
    after = scene(observation, change, scale)
    found = hover_reveal(before, after, POINTER)
    assert list(found.boxes) == [-1]
    box = found.boxes[-1]
    assert center(box) == pytest.approx((-242, 107), abs=1.5)
    assert (box["w"], box["h"]) == pytest.approx((14, 14), abs=2)


def test_repeated_empty_hovers_change_advice_without_inventing_a_mark(observation):
    view = scene(observation)
    args = dict(arm=HYBRID, task_id="x", prompt="Adjust the handle")
    previous = None
    for i, dx in enumerate((0, 17, 14, 18), 1):
        miss = hover_reveal(view, view, Target(POINTER.x + dx, POINTER.y))
        miss.continue_search(previous)
        request = render_request(args, view, [], [], "next_action", i, hover=miss)
        assert ("hover closer" in request.system) == (i < 3)
        assert ("Stop repeating this hover" in request.prompt) == (i >= 3)
        assert miss.empty_count == i and not miss.boxes
        previous = miss
    # A slow sweep, new window, revealed handle or changing panel begins a new search.
    for changed in (
        HoverReveal(POINTER.x + 32, POINTER.y, {}, miss.frame),
        HoverReveal(POINTER.x, POINTER.y, {}, miss.frame | dict(x=0)),
        hover_reveal(view, scene(observation, "circle"), POINTER),
        hover_reveal(view, scene(observation, "panel"), POINTER),
    ):
        changed.continue_search(previous)
        assert not changed.repeated_miss and changed.empty_count == 1


@pytest.mark.parametrize("arm", [PURE, HYBRID])
def test_no_reveal_and_skip_incompatible_images(observation, arm):
    before = scene(observation)
    for change in ("", "tooltip"):
        after = scene(observation, change)
        found = hover_reveal(before, after, POINTER)
        assert not found.boxes
        opts = dict(arm=arm, task_id="x", prompt="Adjust the handle")
        request = render_request(opts, after, [], [], "next_action", 1, hover=found)
        assert "nothing new appeared near the pointer" in request.prompt
        assert "Hover at (0.75000, 0.41111)" in request.prompt
        assert "-240" not in request.prompt and "109.0" not in request.prompt
        assert "hover closer" in request.system
    panel = hover_reveal(before, scene(observation, "panel"), POINTER)
    assert not panel.boxes and panel.broad_change
    assert "Some hidden controls show only when the pointer is over them." in panel.describe()
    assert "Hover at (0.75000, 0.41111)" in panel.describe()
    assert "-240" not in panel.describe() and "109.0" not in panel.describe()
    moved = scene(observation, "circle")
    moved["window_frame"] = moved["window_frame"] | dict(x=-479)
    assert hover_reveal(before, moved, POINTER) is None
    assert hover_reveal(before, scene(observation, "circle", 1), POINTER) is None


def test_unknown_or_expired_mark_never_falls_back_to_guessed_point(observation):
    found = hover_reveal(scene(observation), scene(observation, "circle"), POINTER)
    for action, marks in [
        (GRIP, None), (CLICK | dict(ax_id=-2), found), (DROP, None), (HOVER | dict(ax_id=EDGE_ID), found)
    ]:
        with pytest.raises(CoreError, match="UNKNOWN_AX_ID"):
            resolve_marks(action | dict(x=0.5, y=0.5), observation, marks)


def test_incompatible_baseline_falls_back_to_the_fresh_pair(observation):
    fresh, after = scene(observation), scene(observation, "circle")
    for baseline in (
        after | dict(window_frame=after["window_frame"] | dict(x=-479)),
        scene(observation, "circle", scale=1),
        after | dict(window_number=99),
        after | dict(window_b64=None),
    ):
        found = hover_reveal(baseline, after, POINTER, previous=fresh)
        assert list(found.boxes) == [-1]
        assert center(found.boxes[-1]) == pytest.approx((-242, 107), abs=1.5)
    # A fresh pair from different windows is never comparable, even with a valid baseline.
    assert hover_reveal(fresh, after, POINTER, previous=fresh | dict(window_number=99)) is None


def test_persistent_highlight_can_be_separated_from_a_new_handle(observation):
    clean, bar = scene(observation), scene(observation, "bar")
    both = scene(observation, "bar_circle")
    assert not hover_reveal(clean, both, POINTER).boxes
    found = hover_reveal(clean, both, POINTER, previous=bar)
    assert list(found.boxes) == [-1]
    assert center(found.boxes[-1]) == pytest.approx((-242, 107), abs=1.5)
    assert not hover_reveal(clean, scene(observation, "panel"), POINTER, previous=bar).boxes


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("guide", ["vertical", "horizontal"])
def test_guide_touching_handle_and_stale_hover_baseline(observation, scale, guide):
    stale = scene(observation, scale=scale, guide="old")
    fresh = scene(observation, scale=scale, guide=guide, badge=True)
    after = scene(observation, "circle", scale, guide=guide, badge=True)
    # A line moving during dispatch must also be harmless on the first hover.
    line = hover_reveal(stale, scene(observation, scale=scale, guide=guide), POINTER)
    assert not line.boxes and not line.broad_change
    first = hover_reveal(stale, scene(observation, "circle", scale, guide=guide), POINTER)
    # A second small highlight already visible before dispatch must not become a mark.
    later = hover_reveal(stale, after, POINTER, previous=fresh)
    for found in (first, later):
        assert not found.broad_change and list(found.boxes) == [-1]
        assert center(found.boxes[-1]) == pytest.approx((-242, 107), abs=1.5)


@pytest.mark.parametrize("middle", ["near", "click", "far", "return", "replay", "miss", "wait"])
def test_hover_sequence_baseline(client, observation, monkeypatch, answer, middle):
    # A disappearing strip touches the handle. Comparing only adjacent looks merges them.
    bar, circle = scene(observation, "bar"), scene(observation, "circle")
    assert not hover_reveal(bar, circle, POINTER).boxes
    requests = []
    middle_step = {
        "near": HOVER | dict(x=242 / 320),
        "miss": HOVER | dict(x=242 / 320),
        "wait": HOVER | dict(x=242 / 320),
        "replay": HOVER | dict(x=242 / 320),
        "click": dict(action="click", ax_id=1),
        "far": HOVER | dict(x=100 / 320),
        "return": HOVER | dict(x=100 / 320),
    }[middle]
    actions = [
        HOVER | dict(x=244 / 320), middle_step, HOVER | dict(x=238 / 320),
        dict(done=True, action=None, remaining_steps=[]),
    ]
    if middle == "replay":
        actions.insert(3, CLICK)
    elif middle == "wait":
        actions.insert(1, dict(action=None, done=False))

    class SequenceDaemon(Daemon):
        replaying = False

        def snapshot(self):
            # A distant hover doesn't replace the baseline. The fresh look still
            # rules out a circle that was already there when the pointer returned.
            clean = scene(self.obs)
            if middle in ("miss", "wait"):
                return clean
            if self.replaying:
                return [clean, circle, clean][self.stage].copy()
            second = bar if middle in ("near", "return", "replay") else circle
            return [clean, bar, second, circle, clean][self.stage].copy()

        def act(self, p):
            expected = actions[2:] if self.replaying else [a for a in actions if a["action"]]
            assert p["action"] == expected[self.stage]["action"]
            self.stage += 1
            return True

    async def complete(self, request, model, usage):
        requests.append(request)
        return json.dumps(answer | dict(ax_id=None, label="Locate handle") | actions[len(requests) - 1])

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = SequenceDaemon(observation)
    options = dict(task_id="sequence", prompt="Locate handle", selector_signals=["phash"])
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        result = daemon.run(client, ws, COMPILED if middle == "replay" else HYBRID, **options)
        if middle == "replay":
            assert result["ok"] and result["compiled"]
            daemon.reset()
            daemon.replaying = True
            warm = daemon.run(client, ws, COMPILED, **options)
            assert warm["ok"] and warm["telemetry"]["vlm_calls"] == 0, warm["error"]
            assert [row["action"] for row in warm["steps"]] == ["hover", "click"]
            return
    assert result["ok"] and len(requests) == len(actions)
    looks = [m["payload"]["include"] for m in daemon.messages if m["type"] == "observe_request"]
    assert looks.count(["window"]) == (2 if middle == "click" else 3)
    assert sum("crop" in look for look in looks) == len(actions)
    prompt = requests[-1].prompt
    assert ("Stop repeating this hover" in prompt) == (middle in ("miss", "wait"))
    if middle in ("near", "return"):
        assert "[-1]" in prompt and "[-2]" not in prompt
        assert "centered at (0.74375, 0.40000)" in prompt
    else:
        assert "nothing new appeared" in prompt and "[-1]" not in prompt


class HandleDaemon(Daemon):
    reveal = True
    shift = 0

    def snapshot(self):
        return scene(self.obs, "circle" if self.stage == 1 and self.reveal else "", shift=self.shift)

    def act(self, p):
        if not self.stage:
            assert p["action"] == "hover"
            assert (p["x"], p["y"]) == pytest.approx((POINTER.x, POINTER.y), abs=0.5)
        self.stage += 1
        return True


def script(monkeypatch, answer, choice):
    requests = []
    actions = [HOVER, choice, dict(done=True, action=None, remaining_steps=[])]

    async def complete(self, request, model, usage):
        requests.append(request)
        action = actions[request.context["steps_completed"]]
        return json.dumps(answer | dict(label="Adjust handle") | action)

    monkeypatch.setattr(MockProvider, "complete", complete)
    return requests


@pytest.mark.parametrize("arm", [PURE, HYBRID, COMPILED])
@pytest.mark.parametrize("choice", [GRIP, DROP, CLICK])
def test_mark_lifetime_and_replay(client, observation, monkeypatch, answer, arm, choice):
    requests = script(monkeypatch, answer, choice)
    daemon = HandleDaemon(observation)
    opts = dict(task_id="handle", prompt="Adjust the handle")
    prefix = "to_" if choice is DROP else ""
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        result = daemon.run(client, ws, arm, **opts)
        assert result["ok"], result["error"]
        # The grip disappears in place, so the farthest change is short of the drop.
        # The first done is held once. The mock repeats it at the same progress count.
        if choice is GRIP:
            initial, marked, final, repeated = requests
            assert "stopped short" in final.prompt and "Held your proposal (done)" in repeated.prompt
            assert "Last drag released" not in repeated.prompt
            assert final.context["steps_completed"] == repeated.context["steps_completed"] == 2
        else:
            initial, marked, final = requests
        assert all("[-1]" not in r.prompt for r in requests if r is not marked)
        assert "[-1]" in marked.prompt and "negative number" in marked.system
        assert "Hover at (0.75000, 0.41111)" in marked.prompt
        assert "centered at (0.74375, 0.40000)" in marked.prompt
        assert all(raw not in marked.prompt for raw in ("-240", "-242", "107.0", "109.0", "screen points"))
        assert len(marked.images) == (1 if arm == PURE else 2)
        if arm == PURE:
            assert "Export" not in marked.prompt
        image = decode_image(marked.images[0][1])
        patch = np.asarray(image.crop((456, 125, 498, 164)))
        assert ((patch[:, :, 1:].min(axis=2) > 180) & (patch[:, :, 0] < 100)).any()
        step = result["steps"][1]
        assert (step[prefix + "x"], step[prefix + "y"]) == pytest.approx((-242, 107), abs=1.5)
        if arm != COMPILED:
            return
        (skill,) = client.get("/api/skills").json()
        assert "Not done yet" not in json.dumps(skill) and "Last drag released" not in json.dumps(skill)
        hover, press = skill["steps"]
        assert hover["action"] == "hover" and press["depends_on"] == [hover["step_id"]]
        assert press[prefix + "relative_window_xy"] == pytest.approx((238 / 320, 72 / 180), abs=0.01)
        assert press[prefix + "visual_anchor_phash"] and not press.get(prefix + "ax_selector")
        daemon.reset()
        replay = daemon.run(client, ws, **opts)
        assert replay["ok"] and replay["telemetry"]["vlm_calls"] == 0, replay["error"]
        assert replay["steps"][1][prefix + "x"] == pytest.approx(-242, abs=1.5)
        daemon.reset()
        daemon.shift = -2
        shifted = daemon.run(client, ws, selector_signals=["relative_xy"], **opts)
        assert shifted["ok"] and shifted["telemetry"]["vlm_calls"] == 0
        assert shifted["steps"][1][prefix + "x"] == pytest.approx(-244, abs=0.75)
        daemon.reset()
        daemon.reveal = False
        missing = daemon.run(client, ws, selector_signals=["relative_xy"], allow_heal=False, **opts)
        assert missing["error"] == "HOVER_REVEAL_MISSING" and daemon.stage == 2
        assert [s["action"] for s in missing["steps"]] == ["hover", "hover"]
        assert missing["telemetry"]["vlm_calls"] == 0


@pytest.mark.parametrize("repair", ["none", "local", "far"])
def test_legacy_hover_condition_is_ignored_and_repairs_stay_local(
    client, observation, monkeypatch, answer, repair
):
    daemon = HandleDaemon(observation)
    opts = dict(task_id="legacy-hover", prompt="Adjust the handle")
    script(monkeypatch, answer, GRIP)
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        cold = daemon.run(client, ws, **opts)
        assert cold["ok"] and cold["compiled"]

        def legacy():
            store = client.app.state.service.store
            skill, context, task = store.lookup(observation["bundle_id"], opts["task_id"])
            hover = skill["steps"][0]
            hover["postcondition_ax_contains"] = "Unreliable tooltip"
            if repair != "none":
                hover.pop("visual_anchor_phash", None)
            store.save(skill, task, context)

        client.portal.call(legacy)
        daemon.reset()

        async def heal(self, request, model, usage):
            assert request.context["purpose"] == "heal"
            assert "Unreliable tooltip" not in request.prompt
            point = HOVER if repair == "local" else HOVER | dict(x=0.2, y=0.8)
            return json.dumps(answer | point)

        monkeypatch.setattr(MockProvider, "complete", heal)
        replay = daemon.run(client, ws, selector_signals=["phash"], **opts)
        assert replay["telemetry"]["vlm_calls"] == (0 if repair == "none" else 1)
        if repair == "far":
            assert replay["error"] == "HEAL_HOVER_OUT_OF_RANGE"
            assert daemon.stage == 0 and not replay["steps"]
            assert all(m["type"] != "execute_step" for m in daemon.messages)
        else:
            assert replay["ok"], replay["error"]
            assert [s["action"] for s in replay["steps"]] == ["hover", "drag"]
            assert replay["steps"][0]["source"] == ("compiled" if repair == "none" else "healed")
            (saved,) = client.get("/api/skills").json()
            assert "postcondition_ax_contains" not in saved["steps"][0]


@pytest.mark.parametrize("late", [True, False])
def test_replay_redwells_once_then_heals_a_persistent_miss(client, observation, monkeypatch, answer, late):
    class SlowHandle(HandleDaemon):
        show_at = 1

        def snapshot(self):
            return scene(self.obs, "circle" if self.stage == self.show_at else "")

    daemon = SlowHandle(observation)
    opts = dict(task_id="late", prompt="Adjust the handle")
    script(monkeypatch, answer, GRIP)
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        assert daemon.run(client, ws, **opts)["ok"]
        daemon.reset()
        daemon.show_at = 2 if late else -1

        async def repair(self, request, model, usage):
            assert request.context["purpose"] == "heal"
            return json.dumps(answer | dict(done=True, action=None, remaining_steps=[]))

        monkeypatch.setattr(MockProvider, "complete", repair)
        result = daemon.run(client, ws, **opts)
        first, second, *rest = result["steps"]
        assert first["action"] == second["action"] == "hover"
        assert (first["x"], first["y"]) == (second["x"], second["y"])
        assert result["telemetry"]["vlm_calls"] == (0 if late else 1)
        if late:
            assert result["ok"] and [s["action"] for s in rest] == ["drag"]
        else:
            assert result["error"] == "HEAL_TARGET_MISSING" and not rest


def test_hover_event_matches_planner_mark(client, observation, monkeypatch, answer, tmp_path):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("HANDIWORK_EVENT_LOG", str(log))
    requests = script(monkeypatch, answer, CLICK)
    daemon = HandleDaemon(observation)
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        result = daemon.run(client, ws, HYBRID, task_id="handle", prompt="Adjust the handle")
    assert result["ok"]
    events = [json.loads(line) for line in log.read_text().splitlines()]
    (event,) = [e for e in events if e["event"] == "hover_reveal"]
    assert event["run_id"] == result["run_id"] and event["step_id"] == result["steps"][0]["step_id"]
    assert event["note"] in requests[1].prompt and event["note"] not in requests[2].prompt
    assert center(event["marks"]["-1"]) == pytest.approx((-242, 107), abs=1.5)
    assert not event["broad_change"]


@pytest.mark.parametrize("arm", [HYBRID, PURE])
@pytest.mark.parametrize("choice", [CLICK, GRIP, DROP])
def test_mark_still_requires_space_for_delete(client, observation, monkeypatch, answer, choice, arm):
    observation["ax_tree_json"]["nodes"][1].update(
        title="Delete", frame=dict(x=-255, y=95, w=25, h=25)
    )
    script(monkeypatch, answer, choice)
    daemon = HandleDaemon(observation)
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        result = daemon.run(client, ws, arm, task_id="delete", prompt="Adjust handle")
    assert result["error"] == "DESTRUCTIVE_NOT_CONFIRMED"
    assert daemon.stage == 1


@pytest.mark.parametrize("change", ["vanished", "replacement", "drop", "origin"])
def test_gesture_replans_after_approval(client, observation, monkeypatch, answer, change):
    class Stale(HandleDaemon):
        def snapshot(self):
            obs = super().snapshot()
            if self.stage == 1 and self.messages[-1]["payload"].get("include") == ["ax_tree", "window"]:
                if change == "vanished":
                    return scene(self.obs)
                if change == "origin":
                    return obs | dict(page_origin="https://changed.example")
                x = -242 if change == "replacement" else -350
                replacement = dict(idx=9, parent=0, role="AXButton", title="Other",
                                   frame=dict(x=x - 4, y=103, w=8, h=8))
                obs["ax_tree_json"]["nodes"].append(replacement)
            return obs

    daemon = Stale(observation)
    calls = []

    async def complete(self, request, model, usage):
        calls.append(request)
        actions = [HOVER, GRIP, HOVER, dict(done=True, action=None, remaining_steps=[])]
        return json.dumps(answer | dict(label="Locate handle") | actions[len(calls) - 1])

    monkeypatch.setattr(MockProvider, "complete", complete)
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        result = daemon.run(client, ws, HYBRID, task_id="fresh", prompt="Locate handle")
    assert result["ok"] and len(calls) == 4, result["error"]
    executed = [e["payload"]["action"] for e in daemon.messages if e["type"] == "execute_step"]
    assert executed == ["hover", "hover"]
    assert [s["action"] for s in result["steps"]] == executed


@pytest.mark.parametrize("choice,location,title", [
    (CLICK, -242, "Accept all cookies"), (CLICK, -242, "Different"),
    (GRIP, -350, "Accept all cookies"), (DROP, -242, "Accept all cookies"),
])
def test_final_reveal_hit_must_still_be_authorized(
    client, observation, monkeypatch, answer, choice, location, title
):
    class Redirect(HandleDaemon):
        replace = False

        def snapshot(self):
            obs = super().snapshot()
            if self.replace and self.stage == 1:
                tree = obs["ax_tree_json"]
                control = dict(idx=7, parent=0, role="AXButton", title=title,
                               frame=dict(x=location - 4, y=103, w=8, h=8))
                return obs | dict(ax_tree_json=tree | dict(nodes=[*tree["nodes"], control]))
            return obs

    script(monkeypatch, answer, choice)
    daemon = Redirect(observation)
    opts = dict(task_id="redirect", prompt="Adjust", selector_signals=["relative_xy"], allow_heal=False)
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        assert daemon.run(client, ws, **opts)["compiled"]
        daemon.reset()
        daemon.replace = True
        result = daemon.run(client, ws, **opts)
    assert not result["ok"]
    assert all(s["action"] == "hover" for s in result["steps"])
