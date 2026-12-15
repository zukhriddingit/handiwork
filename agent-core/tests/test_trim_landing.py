"""The trim fixtures retain the relevant window pixels and numeric AX readouts only."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image, ImageDraw
from test_drag_landing import capture
from test_gesture_captures import changed_patch
from test_service import Daemon, send

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.drag_landing import drag_readbacks, measure_landing
from handiwork_core.grounding.hybrid_grounder import Target
from handiwork_core.vlm.mock import MockProvider

FIXTURES = Path(__file__).parent / "fixtures"
TRIM = Target(406, 574, drop=Target(354.6, 574))
SNAP = Target(367, 574, drop=Target(336, 574))


@pytest.fixture
def trims(observation):
    # Lossless (170,570,630,740) crops from a-placed, b-trim1, c-playhead and d-snap.
    frame = dict(x=0, y=30, w=1024, h=681)
    root = dict(idx=0, role="AXWindow", parent=-1, frame=frame)
    looks = []
    with Image.open(FIXTURES / "trim-captures.webp") as sheet:
        for i, nodes in enumerate(json.loads((FIXTURES / "trim-readouts.json").read_text())):
            image = Image.new("RGB", (1280, 851))
            image.paste(sheet.crop((0, i * 170, 460, (i + 1) * 170)), (170, 570))
            tree = observation["ax_tree_json"] | dict(nodes=[root, *nodes])
            looks.append(observation | capture(image) | dict(window_frame=frame, ax_tree_json=tree))
    return looks


def test_real_trim_tracks_edge_across_relaid_thumbnail_and_tooltip(trims):
    placed, trimmed, ready, snapped = trims
    for verify in (False, True):
        first = measure_landing(placed, trimmed, TRIM, for_verification=verify)
        assert first.edge[0] == pytest.approx(368.5, abs=3)
        assert first.visible_edge and first.needs_correction and not first.offers_mark
        assert first.shortfall_pt == pytest.approx(13.5, abs=2)
        second = measure_landing(ready, snapped, SNAP, for_verification=verify)
        assert second.edge[0] == pytest.approx(347.5, abs=3)
        assert second.snapped and not second.offers_mark and second.suggested_release is None
        assert second.shortfall_pt == 0
        assert "snapped to the playhead at 00:00:06.000" in second.describe()
        assert "stopped short" not in second.describe()
        if not verify:
            assert "Total Duration was 00:00:08.000, now 00:00:06.700" in first.describe()
            # The clip tooltip that came up by the pointer is no app value (round 26).
            assert "ember.mp4" not in first.describe()
            assert "was 00:00:06.700, now 00:00:06.000" in second.describe()


def test_reach_cutoff_is_never_an_edge_even_without_a_ruler(trims):
    placed, trimmed, *_ = trims
    blank = capture(Image.new("RGB", (1280, 851)))["window_b64"]
    before = placed | dict(window_b64=blank)
    report = measure_landing(before, trimmed, TRIM)
    assert not report.edge and not report.offers_mark
    assert "Could not locate" in report.describe() and "06.700" in report.describe()
    assert measure_landing(before, trimmed, TRIM, for_verification=True) is None
    assert measure_landing(before, trimmed, TRIM, calibrate=False) is None
    assert (
        "06.700"
        in measure_landing(placed, trimmed | dict(window_b64=None, window_image_size=None), TRIM).describe()
    )


def test_vertical_boundary_and_new_occluder():
    def look(edge):
        img = Image.new("RGB", (640, 360))
        draw = ImageDraw.Draw(img)
        draw.rectangle((100, edge, 500, 359), fill="orange")
        after = edge != 80
        if after:
            draw.rectangle((260, 100, 380, 128), fill="pink")
            draw.rectangle((260, 220, 380, 320), fill="purple")
        text = dict(idx=1, role="AXStaticText", value="Sizing", frame=dict(x=370, y=510, w=60, h=15))
        return capture(img) | dict(
            ax_tree_json=dict(nodes=[dict(role="AXWindow")] + ([text] if after else []))
        )

    grip = Target(400, 501, drop=Target(400, 565))
    landing = measure_landing(look(80), look(180), grip)
    assert landing.edge == pytest.approx((400, 550), abs=1)
    assert landing.estimated_grip == pytest.approx((400, 551), abs=1)
    assert landing.inside_grip == pytest.approx((400, 552.5))
    assert landing.suggested_release == pytest.approx((400, 580.5))
    assert "Grip just inside the visible edge" in landing.describe() and not landing.offers_mark


def test_generic_changed_fields_and_new_labels_are_bounded_and_private():
    def field(i, value, label="", **kw):
        return (
            dict(idx=i, role="AXTextField", value=value, title=label, frame=dict(x=i * 20, y=100, w=18, h=10))
            | kw
        )

    before = [field(1, "4.3", "Amount"), field(2, "12", "Fixed")]
    after = [
        field(10, "4.5", "Amount"),
        field(2, "12", "Fixed"),
        field(3, "updated", "Name"),
        field(4, "1234", "Hidden", hidden=True),
        field(5, "6789", "Secret", subrole="AXSecureTextField"),
        *[field(i, str(i), role="AXStaticText") for i in range(6, 14)],
    ]
    report, _ = drag_readbacks(
        dict(ax_tree_json=dict(nodes=[dict(role="AXWindow"), *before])),
        dict(ax_tree_json=dict(nodes=[dict(role="AXWindow"), *after])),
        Target(110, 105, drop=Target(120, 105)),
    )
    assert report.startswith("The app reports: Amount was 4.3, now 4.5")
    assert report.count("(new)") == 3 and "6 (new)" in report
    assert all(word not in report for word in ("Secret", "6789", "Hidden", "Name", "Fixed"))


def test_settled_trim_live_and_replay(client, trims, monkeypatch, answer):
    ready, snapped = trims[2:]
    transient = changed_patch(ready, (450, 670, 470, 694))
    monkeypatch.setattr(runner, "VISUAL_SETTLE_S", 1.5)
    monkeypatch.setattr(runner, "VISUAL_SAMPLE_S", 0.01)
    monkeypatch.setattr(runner, "DRAG_REDRAW_S", 0.05)
    prompts = []

    class Trim(Daemon):
        def reset(self):
            super().reset()
            self.samples = [0, 0, 0]

        def snapshot(self):
            if "window" in self.messages[-1]["payload"]["include"]:
                self.samples[self.stage] += 1
            if not self.stage:
                return (transient if self.samples[0] <= 1 else ready).copy()
            return (ready if self.stage == 1 and self.samples[1] <= 1 else snapped).copy()

        def act(self, p):
            assert p["action"] == ["drag", "click"][self.stage]
            self.stage += 1
            return True

    async def complete(self, request, model, usage):
        prompts.append(request.prompt)
        actions = [
            dict(action="drag", x=367 / 1024, y=544 / 681, to_x=336 / 1024, to_y=544 / 681),
            dict(action="click", x=0.85, y=0.15),
            dict(done=True, action=None, remaining_steps=[]),
        ]
        return json.dumps(
            answer | dict(ax_id=None, label="Edit") | actions[request.context["steps_completed"]]
        )

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = Trim(ready)
    screen = dict(frame=dict(x=0, y=0, w=1024, h=768), scale=2, is_main=True)
    opts = dict(task_id="trim", prompt="Trim the end to the playhead", selector_signals=["relative_xy"])
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]))
        learned = daemon.run(client, ws, **opts)
        assert learned["ok"] and learned["compiled"] and len(prompts) == 3, learned["error"]
        assert "snapped to the playhead" in prompts[1] and "The app reports" in prompts[1]
        assert not any("Not done yet" in p for p in prompts)
        assert daemon.samples[0] >= 4
        daemon.reset()
        replay = daemon.run(client, ws, **opts)
        assert replay["ok"] and replay["telemetry"]["vlm_calls"] == 0, replay["error"]
        assert daemon.samples[0] >= 4


def run_with(obs, observe):
    run = runner.Run(
        dict(task_id="measure", arm=runner.HYBRID), SimpleNamespace(observe=observe, aborted={}), None, None
    )
    run.observe(obs)
    return run


async def test_stable_screen_fast_path_and_animation_deadline(observation, monkeypatch):
    monkeypatch.setattr(runner, "VISUAL_SAMPLE_S", 0.005)
    monkeypatch.setattr(runner, "VISUAL_SETTLE_S", 0.15)
    observe = AsyncMock(return_value=observation.copy())
    run = run_with(observation, observe)
    await run.settle_visual(["window"])
    assert observe.await_count == 1
    run.redraw_until = runner.time.monotonic() + 0.035
    await run.settle_visual(["window"])
    assert observe.await_count > 2
    noisy = changed_patch(observation, (30, 30, 100, 100))
    count = 0

    async def animation(include):
        nonlocal count
        count += 1
        return noisy if count % 2 else observation

    run = run_with(observation, animation)
    await asyncio.wait_for(run.settle_visual(["window"]), timeout=1)
    assert count > 1 and run.obs["window_b64"] == (noisy if count % 2 else observation)["window_b64"]


@pytest.mark.parametrize("reason", ["window_number", "grip.pixel_patch", "drop.pixel_patch"])
async def test_gesture_change_event_names_rejected_check(observation, monkeypatch, tmp_path, reason):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("HANDIWORK_EVENT_LOG", str(log))
    observation = observation | dict(window_b64=capture(Image.new("RGB", (640, 360)))["window_b64"])
    target = Target(-300, 145, drop=Target(-230, 145))
    fresh = observation | dict(window_number=99)
    if reason.endswith("pixel_patch"):
        x = 360 if reason.startswith("grip") else 500
        fresh = changed_patch(observation, (x - 10, 210, x + 10, 230))
    run = run_with(observation, AsyncMock(return_value=fresh))
    entry = Trace(dict(action="drag", step_id="s2"), run.obs, target)
    with pytest.raises(CoreError, match="GESTURE_CHANGED"):
        await run.capture_gesture_start(entry)
    event = json.loads(log.read_text().splitlines()[-1])
    assert (event["event"], event["step_id"], event["reason"]) == ("gesture_changed", "s2", reason)


def test_recheck_distinguishes_ax_failures_without_logging_field_contents(observation):
    root, button, field, other = observation["ax_tree_json"]["nodes"]
    grip = Target(-430, 75, button, drop=Target(-300, 145))

    def reason(*nodes):
        fresh = observation | dict(ax_tree_json=dict(nodes=list(nodes)))
        return runner.gesture_change(observation, fresh, grip)

    assert runner.gesture_change(observation, observation, grip) is None
    assert reason(root, button, field, other, dict(role="AXSheet")) == "dialogs"
    assert reason(root, button | dict(title="Other"), field, other) == "grip.ax_hit"
    changed = button | dict(frame=button["frame"] | dict(w=92))
    assert reason(root, changed, field, other) == "grip.ax_frame"
    assert reason(root | dict(identifier="panel"), button, field, other) == "grip.ax_ancestors"
    assert reason(root, button, field) == "grip.owner_state"


async def test_incomplete_capture_does_not_hide_changed_frontmost_app(observation, monkeypatch):
    monkeypatch.setattr(runner, "VISUAL_SAMPLE_S", 0)
    changed = observation | dict(bundle_id="other", window_b64=None, window_image_size=None)
    run = run_with(observation, AsyncMock(return_value=changed))
    with pytest.raises(CoreError, match="FRONTMOST_APP_CHANGED"):
        await run.settle_visual(["window"])
