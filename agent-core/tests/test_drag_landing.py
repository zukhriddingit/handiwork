import base64
import io
import json

import pytest
from PIL import Image, ImageDraw
from test_drag import SCREEN
from test_service import Daemon, send

from handiwork_core.contracts import CoreError
from handiwork_core.grounding.drag_landing import (
    EDGE_ID,
    HELD_EDGE_ID,
    Landing,
    landing_note,
    measure_landing,
)
from handiwork_core.grounding.hover_reveal import HoverReveal, resolve_marks
from handiwork_core.grounding.hybrid_grounder import Target, model_target
from handiwork_core.grounding.prompting import render_request
from handiwork_core.runner import COMPILED, HYBRID, PURE
from handiwork_core.vlm.mock import MockProvider


def capture(image):
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return dict(
        window_frame=dict(x=240, y=460, w=320, h=180),
        window_image_size=dict(w=image.width, h=image.height),
        window_b64=base64.b64encode(buf.getvalue()).decode(),
    )


GRIP = Target(460.8, 530.5, drop=Target(366.6, 530.5))


def test_short_triangle_and_unrelated_changes():
    image = Image.new("RGB", (640, 360))
    before = capture(image)
    draw = ImageDraw.Draw(image)
    # At 2x the tip at column 296 is at x=388 points. The release is at column 253.
    draw.polygon([(296, 141), (442, 141), (442, 181)], fill="white")
    draw.rectangle((235, 230, 280, 300), fill="red")
    landing = measure_landing(before, capture(image), GRIP)
    assert landing.shortfall_pt == pytest.approx(21.4, abs=1)
    assert landing.edge == pytest.approx((388, 530.5), abs=1)
    assert "(0.39563, 0.39167)" in landing.describe()


@pytest.mark.parametrize("trailing", ["missing", "detached", "unbounded"])
def test_unreliable_trailing_end_falls_back_to_edge(trailing):
    image = Image.new("RGB", (640, 360))
    before = capture(image)
    draw = ImageDraw.Draw(image)
    draw.rectangle((296, 132, 420, 150), fill="white")
    if trailing == "detached":
        draw.rectangle((456, 132, 466, 150), fill="white")
    if trailing == "unbounded":
        draw.rectangle((420, 132, 530, 150), fill="white")
    landing = measure_landing(before, capture(image), GRIP)
    assert landing.estimated_grip is None
    assert landing.suggested_release is None
    assert landing.mark_point == landing.edge == pytest.approx((388, 530.5), abs=1)
    assert "[-9] landed edge near" in landing.describe()


def test_suggested_release_compensates_both_axes_only_for_a_nearby_reveal():
    frame = dict(x=-500, y=30, w=400, h=200)
    landing = Landing(frame, (-180, 60), (-260, 120), 100, (-244, 108), 10, (-252, 114))
    assert landing.suggested_release == (-268, 126)
    assert "release at about (0.58000, 0.48000)" in landing.describe()
    boxes = {-1: dict(x=-200, y=100, w=12, h=12), -2: dict(x=-260, y=108, w=12, h=12)}
    hover = HoverReveal(-252, 114, boxes, frame)
    hover.suggest_correction(landing)
    first, second = hover.describe().splitlines()[-2:]
    assert "release at" not in first and "release at about (0.58000, 0.48000)" in second
    outside = Landing(frame, (-180, 60), (-498, 60), 318, (-480, 60), 10, (-488, 60))
    assert outside.suggested_release is None


def test_vertical_grip_inset_follows_drag_direction():
    image = Image.new("RGB", (640, 360))
    before = capture(image)
    ImageDraw.Draw(image).rectangle((306, 64, 330, 219), fill="white")
    grip = Target(400, 500, drop=Target(400, 590))
    landing = measure_landing(before, capture(image), grip)
    assert landing.edge == pytest.approx((400, 570), abs=1)
    assert landing.estimated_grip == pytest.approx((400, 578), abs=1)
    assert landing.shortfall_pt == pytest.approx(12, abs=1)
    # Edge still 12 pt away, but the grip is within tolerance.
    grip.drop.y = 582
    assert measure_landing(before, capture(image), grip) is None


def test_card_snaps_across_release():
    before = Image.new("RGB", (640, 360))
    ImageDraw.Draw(before).rectangle((420, 125, 480, 180), fill="white")
    after = Image.new("RGB", before.size)
    ImageDraw.Draw(after).rectangle((200, 125, 280, 180), fill="white")
    assert landing_note(capture(before), capture(after), GRIP) is None


@pytest.mark.parametrize("vertical", [True, False])
@pytest.mark.parametrize("width", [1, 3])
def test_guide_crossing_landing_band_is_ignored(vertical, width):
    image = Image.new("RGB", (640, 360))
    before = capture(image)
    draw = ImageDraw.Draw(image)
    if vertical:
        draw.rectangle((240, 0, 240 + 2 * width - 1, 359), fill="white")
        grip, fill = GRIP, (296, 141, 442, 181)
    else:
        draw.rectangle((0, 60, 639, 60 + 2 * width - 1), fill="white")
        grip, fill = Target(400, 595, drop=Target(400, 500)), (300, 122, 340, 270)
    assert measure_landing(before, capture(image), grip).edge is None
    draw.rectangle(fill, fill="white")
    assert measure_landing(before, capture(image), grip).shortfall_pt == pytest.approx(21, abs=1)


@pytest.mark.parametrize("noise", [False, True])
def test_no_change_within_band(noise):
    image = Image.new("RGB", (640, 360))
    before = capture(image)
    if noise:
        ImageDraw.Draw(image).rectangle((230, 210, 420, 270), fill="white")
    note = landing_note(before, capture(image), GRIP)
    assert "Nothing visible changed along the drag" in note and "(0.39563, 0.39167)" in note
    assert all(raw not in note for raw in ("366.6", "530.5", "460.8", "landed edge"))


def test_diagonal_nonuniform_scale_and_negative_origin():
    image = Image.new("RGB", (640, 180))
    frame = dict(x=-320, y=-180, w=320, h=180)
    before = capture(image) | dict(window_frame=frame)
    draw = ImageDraw.Draw(image)
    draw.line((40, 20, 136, 84), fill="white")  # 48 right, 64 down = 80 of 100 points.
    draw.rectangle((150, 20, 160, 30), fill="white")  # Inside bounding box, outside band.
    target = Target(-300, -160, drop=Target(-240, -80))
    after = capture(image) | dict(window_frame=frame)
    assert measure_landing(before, after, target).shortfall_pt == pytest.approx(20, abs=1)
    draw.line((136, 84, 154, 96), fill="white")  # Five points short is within tolerance.
    assert landing_note(before, capture(image) | dict(window_frame=frame), target) is None


def test_skip_incomparable_captures():
    obs = capture(Image.new("RGB", (640, 360)))
    for update in (
        dict(window_frame=obs["window_frame"] | dict(x=241)),
        dict(window_number=73),
        dict(window_image_size=dict(w=320, h=180)),
        dict(window_b64=capture(Image.new("RGB", (320, 180)))["window_b64"]),
        dict(window_b64=None),
        dict(window_b64="invalid"),
    ):
        assert landing_note(obs, obs | update, GRIP) is None
    assert landing_note(obs, obs, Target(400, 500, drop=Target(215, 500))) is None
    assert landing_note(obs, obs, Target(400, 500, drop=Target(400, 500))) is None


@pytest.mark.parametrize("arm", [PURE, HYBRID, COMPILED])
def test_landed_edge_mark_uses_the_window_frame_not_image_pixels(arm):
    # A 1280x851 capture of a 1024x681 point window below the menu bar.
    image = Image.new("RGB", (1280, 851))
    frame = dict(x=0, y=30, w=1024, h=681)
    before = capture(image) | dict(window_frame=frame)
    ImageDraw.Draw(image).rectangle((507, 620, 575, 640), fill="white")
    after = capture(image) | dict(window_frame=frame)
    grip = Target(459.8, 531.8, drop=Target(386, 531.8))
    landing = measure_landing(before, after, grip)
    options = dict(arm=arm, task_id="mark", prompt="Adjust the amount")
    request = render_request(options, after, [], [], "next_action", 1, landing=landing)
    assert f"[{EDGE_ID}] landed edge near (0.39648, 0.73686)" in request.prompt
    assert "released at (0.37695, 0.73686)" in request.prompt
    assert "dx=-0.01953" in request.prompt
    assert all(raw not in request.prompt for raw in ("406.0", "386.0", "531.8", "459.8", "screen points"))
    assert f"ax_id={EDGE_ID}" in request.system
    assert "Hover here to reveal a hidden handle" in request.prompt
    assert "grip the revealed mark instead of the edge" in request.prompt
    assert "start a drag there" not in request.system
    assert request.images[0][1] != after["window_b64"]
    for action in ("hover", "drag"):
        answer = dict(action=action, ax_id=EDGE_ID, x=0.317, y=0.626, to_x=0.357, to_y=0.737)
        if action == "drag":
            with pytest.raises(CoreError, match="UNKNOWN_AX_ID"):
                resolve_marks(answer, after, None, landing)
            continue
        resolved, selected = resolve_marks(answer, after, None, landing)
        assert not selected  # The edge wasn't revealed by a hover.
        target = model_target(resolved, after, pure=arm == PURE)
        assert (target.x, target.y) == pytest.approx((406, 531.8))


def test_explain_and_heal_render_only_window_fractions(observation):
    options = dict(arm=COMPILED, task_id="mark", prompt="Adjust the amount")
    obs = observation | dict(cursor=dict(x=-240, y=125))
    explain = render_request(options, obs, [], [], "explain", 0)
    assert "(0.75000, 0.50000)" in explain.prompt
    assert "-240" not in explain.prompt and "-480" not in explain.prompt
    step = dict(action="drag", grip_offset=dict(dx=-32, dy=18), to_offset=dict(dx=-160, dy=45))
    heal = render_request(options, obs, [], [], "heal", 0, failing=step)
    assert '"grip_offset_window_fractions": {"dx": -0.1, "dy": 0.1}' in heal.prompt
    assert '"to_offset_window_fractions": {"dx": -0.5, "dy": 0.25}' in heal.prompt
    assert "-32" not in heal.prompt and "-160" not in heal.prompt
    assert step["to_offset"]["dx"] == -160


class LandingDaemon(Daemon):
    edges = [240, 240, 160, 160, 140, 140]
    expected = ["hover", "drag", "drag", "drag", "hover"]

    def snapshot(self):
        image = Image.new("RGB", (640, 360))
        edge = self.edges[self.stage]
        ImageDraw.Draw(image).rectangle((edge * 2, 180, 480, 210), fill="white")
        return self.obs | dict(window_b64=capture(image)["window_b64"])

    def act(self, p):
        assert p["action"] == self.expected[self.stage]
        self.stage += 1
        return True


@pytest.mark.parametrize("arm", [PURE, HYBRID])
def test_each_drag_informs_only_its_next_planner_turn(client, observation, monkeypatch, answer, arm):
    requests = []
    actions = [
        dict(action="hover", x=240 / 320),
        dict(action="drag", x=240 / 320, to_x=140 / 320, to_y=0.5),
        dict(action="drag", x=160 / 320, to_x=140 / 320, to_y=0.5),
        dict(action="drag", x=160 / 320, to_x=128 / 320, to_y=0.5),
        dict(action="hover", x=140 / 320),
        dict(done=True, action=None, remaining_steps=[]),
    ]

    async def complete(self, request, model, usage):
        requests.append(request)
        action = actions[request.context["steps_completed"]]
        return json.dumps(answer | dict(ax_id=None, y=0.5, label="Adjust handle") | action)

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = LandingDaemon(observation)
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        result = daemon.run(client, ws, arm, task_id="adjust", prompt="Adjust the handle")
    # The ignored first correction and the compensated retry are both part of the chain.
    assert result["ok"] and result["telemetry"]["vlm_calls"] == len(requests) == len(actions)
    assert not any("Held your proposal" in r.prompt for r in requests)
    looks = [m["payload"]["include"] for m in daemon.messages if m["type"] == "observe_request"]
    assert len(looks) == 2 * len(actions) - 1
    assert looks[1::2] == [
        ["ax_tree", "window"] if step["action"] == "drag" else ["window"] for step in actions[:-1]
    ]
    assert all("ax_tree" in look for look in looks[::2])
    for index, request in enumerate(requests):
        assert ("full-resolution crop centered on the pointer" in request.system) == (arm == HYBRID)
        assert ("crosshair" in request.system) == (arm == HYBRID)
        assert ("In observation, state where" in request.prompt) == (index == 2)
        assert request.prompt.count("Last drag released") == int(index in (2, 3, 4))
    assert "dx=-0.06328" in requests[2].prompt
    assert "Nothing visible changed along the drag" in requests[3].prompt
    assert "released at (0.40000, 0.50000)" in requests[4].prompt
    assert "corrected edge landed near (0.43828, 0.50000)" in requests[4].prompt
    assert "short" not in requests[4].prompt and "[-9]" not in requests[4].prompt


DRAG = dict(action="drag", x=240 / 320, y=0.5, to_x=140 / 320, to_y=0.5)
NEXT = dict(action="click", ax_id=1, label="Next")
DONE = dict(done=True, action=None, remaining_steps=[])


@pytest.fixture
def landing_run(client, observation, monkeypatch, answer, tmp_path):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("HANDIWORK_EVENT_LOG", str(log))
    daemon = LandingDaemon(observation)

    def run(edge, proposals, expected, budget=2, arm=HYBRID):
        requests = []
        daemon.edges = [240] + [edge] * len(expected)
        daemon.expected = expected

        async def complete(self, request, model, usage):
            requests.append(request)
            return json.dumps(answer | dict(ax_id=None) | proposals[len(requests) - 1])

        monkeypatch.setattr(MockProvider, "complete", complete)
        with client.websocket_connect("/ws") as ws:
            hello = dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN])
            send(ws, "hello", hello)
            result = daemon.run(client, ws, arm, task_id="gate", prompt="Set amount", max_steps=budget)
        events = [json.loads(line) for line in log.read_text().splitlines()]
        assert [s["action"] for s in result["steps"]] == expected
        assert result["telemetry"]["vlm_calls"] == len(requests) == len(proposals)
        return result, requests, events

    return run


def test_short_landing_holds_click_once_and_logs_measurement(landing_run):
    result, requests, events = landing_run(160, [DRAG, NEXT, NEXT, DONE], ["drag", "click"])
    assert result["ok"]
    assert [r.context["steps_completed"] for r in requests] == [0, 1, 1, 2]
    (note,) = [e for e in events if e["event"] == "landing_note"]
    (held,) = [e for e in events if e["event"] == "landing_held"]
    assert note["run_id"] == held["run_id"] == result["run_id"]
    assert note["step_id"] == held["step_id"] == result["steps"][0]["step_id"]
    assert note["shortfall_pt"] == pytest.approx(20.25)
    assert note["edge"] == [-319.75, 125] and note["release"] == [-340, 125]
    assert note["note"] in requests[1].prompt and "Not done yet" not in requests[1].prompt
    retry = requests[2].prompt
    assert held["note"] in retry
    assert note["note"] not in retry and "Held your proposal (click Next)" in retry
    assert "stopped short" in retry and "hover the handle" in retry
    assert "distance the control ignored" in retry
    assert "Not done yet" not in requests[3].prompt and note["note"] not in requests[3].prompt


@pytest.mark.parametrize("arm", [PURE, HYBRID, COMPILED])
@pytest.mark.parametrize("held", [False, True])
def test_edge_hover_on_the_initial_or_held_turn(landing_run, arm, held):
    mark = HELD_EDGE_ID if held else EDGE_ID
    proposals = [DRAG, *([DONE] if held else []), dict(action="hover", ax_id=mark), DONE]
    if not held:
        proposals.append(DONE)
    result, requests, _ = landing_run(160, proposals, ["drag", "hover"], arm=arm)
    assert result["ok"]
    for index, request in enumerate(requests[1:2 + int(held)]):
        prompt = request.prompt
        active = HELD_EDGE_ID if index else EDGE_ID
        assert f"[{active}] landed edge near (0.50078, 0.50000)" in prompt
        assert "(0.43750, 0.50000)" in prompt
        assert all(raw not in prompt for raw in ("-319", "-340", "125.0", "screen points"))
        assert f"ax_id={active}" in request.system
    assert (result["steps"][1]["x"], result["steps"][1]["y"]) == pytest.approx((-319.75, 125))
    assert "landed edge" not in requests[2 + int(held)].prompt


def test_hovers_preserve_one_hold_for_export_and_attribute_it_to_the_drag(landing_run):
    export = NEXT | dict(label="Export")
    actions = [
        DRAG, dict(action="hover", ax_id=EDGE_ID), dict(action="hover", x=0.75, y=0.5),
        export, export, DONE,
    ]
    result, requests, events = landing_run(160, actions, ["drag", "hover", "hover", "click"], budget=4)
    assert result["ok"]
    assert [r.context["steps_completed"] for r in requests] == [0, 1, 2, 3, 3, 4]
    assert [i for i, r in enumerate(requests) if "Held your proposal (click Export)" in r.prompt] == [4]
    (hold,) = [event for event in events if event["event"] == "landing_held"]
    assert hold["step_id"] == result["steps"][0]["step_id"]
    assert hold["shortfall_pt"] == pytest.approx(20.25)


def test_new_drag_clears_the_old_hold_even_if_it_changes_nothing(landing_run):
    correction = DRAG | dict(x=160 / 320, to_x=120 / 320)
    actions = [DRAG, dict(action="hover", ax_id=EDGE_ID), correction, DONE]
    result, requests, events = landing_run(160, actions, ["drag", "hover", "drag"], budget=3)
    assert result["ok"] and "Nothing visible changed" in requests[-1].prompt
    assert not any(e["event"] == "landing_held" for e in events)


def test_held_answer_does_not_bypass_step_limit(landing_run):
    result, _, _ = landing_run(160, [DRAG, NEXT, NEXT], ["drag"], budget=1)
    assert result["error"] == "MAX_STEPS"


@pytest.mark.parametrize("arm", [PURE, HYBRID, COMPILED])
@pytest.mark.parametrize("held", [False, True])
def test_edge_grip_becomes_one_hover_before_the_actual_correction(
    client, observation, monkeypatch, answer, tmp_path, arm, held
):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("HANDIWORK_EVENT_LOG", str(log))
    attempted = DRAG | dict(
        ax_id=HELD_EDGE_ID if held else EDGE_ID, duration_ms=2300, modifiers=["alt"], to_x=0.25
    )
    actions = [DRAG, *([DONE] if held else []), attempted, DRAG | dict(ax_id=-1), DONE]
    requests = []

    async def complete(self, request, model, usage):
        requests.append(request)
        return json.dumps(answer | dict(ax_id=None, label="Adjust") | actions[len(requests) - 1])

    monkeypatch.setattr(MockProvider, "complete", complete)

    class CorrectionDaemon(Daemon):
        def snapshot(self):
            # During the model turn a badge appears beyond the eventual landing, then another
            # beside the handle. Only the pre-dispatch captures have both correct baselines.
            fresh = self.messages[-1]["payload"].get("include") in (["window"], ["ax_tree", "window"]) and (
                self.messages[-2]["type"] != "execute_step"
            )
            image = Image.new("RGB", (640, 360))
            draw = ImageDraw.Draw(image)
            edge = [240, 160, 160, 140][self.stage]
            draw.rectangle((2 * edge, 180, 480, 210), fill="white")
            if self.stage or fresh:
                draw.rectangle((260, 180, 276, 196), fill="white")
            if self.stage >= 2 or (self.stage == 1 and fresh):
                draw.rectangle((300, 145, 315, 160), fill="white")
            if self.stage == 2:
                draw.ellipse((320, 166, 347, 193), fill="gray")
            return self.obs | dict(window_b64=capture(image)["window_b64"])

        def act(self, p):
            assert p["action"] == ["drag", "hover", "drag"][self.stage]
            if self.stage == 1:
                assert p["x"] == pytest.approx(-319.75)
                assert p["duration_ms"] == 300 and not p.get("modifiers") and p.get("to_x") is None
            if self.stage == 2:
                assert (p["x"], p["y"], p["to_x"]) == pytest.approx((-313, 125, -340))
            self.stage += 1
            return True

    daemon = CorrectionDaemon(observation)
    opts = dict(task_id="correct", prompt="Adjust the amount", selector_signals=["relative_xy"])
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        result = daemon.run(client, ws, arm, **opts)
        assert result["ok"] and len(requests) == len(actions)
        assert [s["action"] for s in result["steps"]] == ["drag", "hover", "drag"]
        assert "[-1]" in requests[-2].prompt and "[-2]" not in requests[-2].prompt
        note = "Hovered the landed edge first"
        assert note in requests[-2].prompt and note not in requests[-1].prompt
        events = [json.loads(line) for line in log.read_text().splitlines()]
        captures = [e for e in events if e["event"] == "gesture_capture"]
        assert [e["action"] for e in captures] == ["drag", "hover", "drag"]
        assert all(e["elapsed_ms"] >= 0 for e in captures)
        for i, message in enumerate(daemon.messages):
            if message["type"] == "execute_step":
                assert daemon.messages[i - 1]["type"] == "observe_request"
                expected = ["window"] if message["payload"]["action"] == "hover" else ["ax_tree", "window"]
                assert daemon.messages[i - 1]["payload"]["include"] == expected
        if arm == COMPILED:
            (skill,) = client.get("/api/skills").json()
            assert note not in json.dumps(skill) and "edge_hover" not in json.dumps(skill)
            assert [s["action"] for s in skill["steps"]] == ["drag", "hover", "drag"]
            daemon.reset()
            replay = daemon.run(client, ws, arm, **opts)
            assert replay["ok"] and replay["telemetry"]["vlm_calls"] == 0, replay["error"]
            assert sum(
                e["type"] == "observe_request" and e["payload"]["include"] == ["window"]
                for e in daemon.messages
            ) == 1


def test_done_is_held_even_with_dismiss_then_correction_can_run(landing_run):
    correction = DRAG | dict(x=160 / 320, to_x=120 / 320)
    proposals = [DRAG, DONE | dict(dismiss=True), correction, DONE]
    result, requests, _ = landing_run(160, proposals, ["drag", "drag"])
    assert result["ok"] and "Held your proposal (done)" in requests[2].prompt
    assert "Nothing visible changed" in requests[3].prompt and "Not done yet" not in requests[3].prompt


@pytest.mark.parametrize("edge,dismiss", [(140, False), (240, False), (160, True)])
def test_no_hold_without_shortfall_or_for_dismissal(landing_run, edge, dismiss):
    proposals = [DRAG, NEXT | dict(dismiss=dismiss), DONE]
    result, requests, events = landing_run(edge, proposals, ["drag", "click"])
    assert result["ok"] and all("Not done yet" not in r.prompt for r in requests)
    assert not any(e["event"] == "landing_held" for e in events)
    notes = [e for e in events if e["event"] == "landing_note"]
    if edge == 140:
        assert not notes
    elif edge == 240:
        assert notes[0]["shortfall_pt"] is None and "Nothing visible changed" in notes[0]["note"]
    else:
        assert notes[0]["shortfall_pt"] > 6


def test_unrelated_hover_cannot_authorize_held_edge(landing_run, monkeypatch):
    def unrelated(before, after, pointer, **kwargs):
        return HoverReveal(pointer.x, pointer.y, {-1: dict(x=-305, y=100, w=8, h=8)}, after["window_frame"])

    monkeypatch.setattr("handiwork_core.runner.hover_reveal", unrelated)
    actions = [DRAG, dict(action="hover", x=0.56, y=0.5), DONE, DRAG | dict(ax_id=HELD_EDGE_ID), DONE]
    result, requests, _ = landing_run(160, actions, ["drag", "hover", "hover"], budget=3)
    assert result["ok"] and "[-10]" in requests[3].prompt and "[-1]" in requests[3].prompt
    assert result["steps"][-1]["x"] == pytest.approx(-319.75)


def test_edge_only_correction_cannot_replay_on_background(client, observation, monkeypatch, answer):
    daemon = LandingDaemon(observation)
    daemon.edges = [240, 160, 140]
    daemon.expected = ["drag", "drag"]
    actions = [DRAG, DRAG | dict(x=160 / 320, to_x=120 / 320), DONE]

    async def complete(self, request, model, usage):
        return json.dumps(answer | dict(ax_id=None) | actions[request.context["steps_completed"]])

    monkeypatch.setattr(MockProvider, "complete", complete)
    opts = dict(task_id="edge-only", prompt="Set amount", selector_signals=["relative_xy"], allow_heal=False)
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        assert daemon.run(client, ws, **opts)["compiled"]
        daemon.reset()
        result = daemon.run(client, ws, **opts)
    assert not result["ok"] and result["error"] == "HEAL_DISABLED"
    assert daemon.stage == 1 and len(result["steps"]) == 1


def board_capture(obs, moved):
    # Chrome hides the draggable button and inserts static text below the drop
    # button, in the same column. Only the vacated card intersects the drag band.
    frame = dict(x=0, y=0, w=1024, h=680)
    image = Image.new("RGB", (1024, 680))
    draw = ImageDraw.Draw(image)
    tree = [dict(role="AXWindow", idx=0, parent=-1, frame=frame)]
    if not moved:
        tree.append(dict(idx=7, parent=0, role="AXButton", description="Rough cut", identifier="card",
                         frame=dict(x=75, y=265, w=309, h=60)))
        draw.rectangle((75, 265, 383, 324), fill="white")
    tree.extend([
        dict(idx=8, parent=0, role="AXGroup", description="Review", frame=dict(x=455, y=220, w=395, h=260)),
        dict(idx=9, parent=8, role="AXButton", description="Review", identifier="queue",
             frame=dict(x=497, y=265, w=309, h=74)),
    ])
    if moved:
        tree.append(dict(idx=14, parent=8, role="AXStaticText", value="Rough cut in Review",
                         frame=dict(x=503, y=365, w=265, h=22)))
        draw.rectangle((503, 365, 767, 386), fill="white")
    tree.append(dict(idx=15, parent=0, role="AXTextField", title="Reviewer",
                     frame=dict(x=75, y=550, w=300, h=40)))
    ax = obs["ax_tree_json"] | dict(nodes=tree)
    return obs | capture(image) | dict(window_frame=frame, ax_tree_json=ax)


def test_board_landing_does_not_hold_reviewer_or_compile_a_retry(
    client, observation, monkeypatch, answer, tmp_path
):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("HANDIWORK_EVENT_LOG", str(log))
    before, after = (board_capture(observation, moved) for moved in (False, True))
    drag = dict(action="drag", ax_id=1, to_ax_id=2, label="Move card")
    grip = model_target(drag, before)
    assert (grip.x, grip.y, grip.drop.x, grip.drop.y) == (229.5, 295, 651.5, 302)
    pixels = measure_landing(before, after | dict(ax_tree_json=None), grip)
    assert pixels.shortfall_pt == pytest.approx(266.8, abs=2)

    class Board(Daemon):
        def snapshot(self):
            return (after if self.stage else before).copy()

        def act(self, payload):
            self.stage += 1
            return True

    prompts = []

    async def complete(self, request, model, usage):
        prompts.append(request.prompt)
        choices = [drag, dict(action="click", ax_id=2, label="Reviewer"), DONE]
        return json.dumps(answer | choices[request.context["steps_completed"]])

    monkeypatch.setattr(MockProvider, "complete", complete)
    board = Board(observation)
    screen = dict(frame=before["window_frame"], scale=1, is_main=True)
    opts = dict(task_id="board", prompt="Move card then click Reviewer", selector_signals=["ax"])
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]))
        cold = board.run(client, ws, COMPILED, **opts)
        assert cold["ok"] and cold["compiled"], cold["error"]
        (skill,) = client.get("/api/skills").json()
        assert [s["action"] for s in skill["steps"]] == ["drag", "click"]
        board.reset()
        warm = board.run(client, ws, COMPILED, **opts)
    assert warm["ok"] and warm["telemetry"]["vlm_calls"] == 0
    assert [s["action"] for s in warm["steps"]] == ["drag", "click"]
    events = {json.loads(line)["event"] for line in log.read_text().splitlines()}
    assert not events.intersection({"landing_note", "landing_held"})
    assert len(prompts) == 3 and all("stopped short" not in p for p in prompts)
    assert measure_landing(before, after, grip, for_verification=True) is None


@pytest.mark.parametrize("evidence", ["identifier", "name", "subtree", "target_name"])
def test_rebuilt_or_snapped_item_at_destination(observation, evidence):
    before, after = (board_capture(observation, moved) for moved in (False, True))
    grip = Target(229.5, 295, drop=Target(651.5, 302))
    _, _, zone, item, _ = after["ax_tree_json"]["nodes"]
    if evidence in {"identifier", "name"}:
        item.update(role="AXButton", value=None, title="Rough cut" if evidence == "name" else "Moved",
                    identifier="card" if evidence == "identifier" else None, parent=0)
    else:
        # A playlist item can stay in place when a new copy snaps to the track start.
        after["ax_tree_json"]["nodes"].append(before["ax_tree_json"]["nodes"][1])
        item.update(parent=9, value="Rough cut", frame=dict(x=220, y=480, w=60, h=20))
        if evidence == "target_name":
            item["value"] = "Track"
            zone["description"] = "Review: Rough cut"
            zone.pop("identifier")
        else:
            zone["frame"]["h"] += 210
    assert measure_landing(before, after, grip) is None
    assert measure_landing(before, after, grip, for_verification=True) is None


@pytest.mark.parametrize("evidence", ["missing", "unrelated", "stale", "partial_name"])
def test_inconclusive_ax_keeps_pixel_measurement(observation, evidence):
    before, after = (board_capture(observation, moved) for moved in (False, True))
    item = after["ax_tree_json"]["nodes"][3]
    if evidence == "missing":
        item["hidden"] = True
    elif evidence == "unrelated":
        item.update(parent=0, frame=dict(x=10, y=590, w=150, h=15))
    elif evidence == "stale":
        before["ax_tree_json"]["nodes"].append(item.copy())
    else:
        item["value"] = "Rough cutting in Review"
    grip = Target(229.5, 295, drop=Target(651.5, 302))
    assert measure_landing(before, after, grip).shortfall_pt == pytest.approx(266.8, abs=2)


@pytest.mark.parametrize("verification", [False, True])
def test_slider_thumb_uses_ax_motion_and_preserves_grip_inset(verification):
    def slider(x):
        # The pixels run right up to the release, but the thumb stopped 14 pt short.
        image = Image.new("RGB", (640, 360))
        if x > 280:
            ImageDraw.Draw(image).rectangle((80, 130, 290, 150), fill="white")
        thumb = dict(idx=1, role="AXValueIndicator", title="Level", frame=dict(x=x, y=520, w=20, h=20))
        track = dict(idx=0, role="AXSlider", title="Volume", frame=dict(x=245, y=510, w=300, h=40))
        tick = dict(idx=2, role="AXButton", title="50%", frame=dict(x=382, y=520, w=6, h=20))
        return capture(image) | dict(ax_tree_json=dict(nodes=[track, thumb, tick, dict(role="AXWindow")]))

    grip = Target(285, 530, drop=Target(385, 530))
    landing = measure_landing(slider(280), slider(366), grip, for_verification=verification)
    assert landing.shortfall_pt == pytest.approx(14)
    assert landing.estimated_grip == (371, 530)
    assert "stopped short" in landing.describe()
    reached = measure_landing(slider(280), slider(380), grip, for_verification=verification)
    if verification:
        assert reached.estimated_grip == (385, 530)
    else:
        assert reached is None


def test_edge_only_link_requires_measured_edge_and_matching_anchor(observation):
    from types import SimpleNamespace

    from handiwork_core.compiler.skill_compiler import Trace, drag_signals, learn_correction
    from handiwork_core.compiler.skill_executor import SkillExecutor

    daemon = LandingDaemon(observation)
    daemon.edges = [240, 160, 140]
    before = daemon.snapshot()
    daemon.stage = 1
    after = daemon.snapshot()
    retry = DRAG | dict(x=160 / 320, to_x=120 / 320)
    prior = Trace(DRAG, before, model_target(DRAG, before), after)
    prior.landing = measure_landing(before, after, prior.target)
    correction = Trace(retry, after, model_target(retry, after), correction=True)
    step = dict(action="drag", step_id="s2") | drag_signals(correction)
    source = dict(action="drag", step_id="s1", ok=True)
    context = {}
    steps = [source, step]
    assert learn_correction(context, steps, [prior, correction], 1, ("s1", prior))
    assert context == {"edge_corrections": {"s2": "s1"}}
    run = SimpleNamespace(
        obs=after, result=dict(run_id="edge", steps=[source]), options=dict(allow_heal=False),
        session=SimpleNamespace(hello=dict(screens=[SCREEN])),
    )
    executor = SkillExecutor(run, dict(steps=steps), context, "edge")
    executor.measured_landing = "s1", after, prior.landing
    assert executor.target(step, ["phash", "relative_xy"]).signal == "phash"
    assert executor.target(step, ["relative_xy"]) is None
    daemon.stage = 2
    run.obs = daemon.snapshot()
    assert executor.target(step, ["phash", "relative_xy"]) is None
