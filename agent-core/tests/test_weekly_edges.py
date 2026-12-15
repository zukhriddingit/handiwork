"""Window crops and relevant AX fields from hw-weekly-3, indexed by steps completed."""

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from test_drag_landing import capture
from test_service import Daemon, send

from handiwork_core.grounding.drag_landing import measure_landing, tracked_boundary
from handiwork_core.grounding.hover_reveal import hover_reveal
from handiwork_core.grounding.hybrid_grounder import Target, center
from handiwork_core.runner import landing_advisory
from handiwork_core.vlm.mock import MockProvider

FIXTURES = Path(__file__).parent / "fixtures"
TRIM = Target(406.528, 574, drop=Target(347.19744, 574))
RETRY = Target(356.7616, 574, drop=Target(347.2384, 574))


@pytest.fixture
def weekly(observation):
    # Restore the lossless (176,540,600,740) tiles at their original pixel origins.
    frame = dict(x=0, y=30, w=1024, h=680)
    root = dict(idx=0, role="AXWindow", parent=-1, frame=frame)
    data = json.loads((FIXTURES / "weekly-edges.json").read_text())
    result = {}
    with Image.open(FIXTURES / "weekly-edges.webp") as sheet:
        for i, (step, view) in enumerate(data["looks"].items()):
            image = Image.new("RGB", (1280, 850))
            image.paste(sheet.crop((0, i * 200, 424, (i + 1) * 200)), (176, 540))
            fields = [n | {"value": view["duration"]} if n["idx"] == 65 else n for n in data["fields"]]
            nodes = [root, *fields]
            if view["tooltip"]:
                nodes.append(view["tooltip"])
            tree = observation["ax_tree_json"] | dict(nodes=nodes)
            result[int(step)] = observation | capture(image) | dict(window_frame=frame, ax_tree_json=tree)
    return result


def test_trim_directs_grip_and_compensates_past_the_line(weekly):
    trim = measure_landing(weekly[4], weekly[5], TRIM)
    assert trim.visible_edge and trim.needs_correction and not trim.offers_mark
    assert trim.edge == pytest.approx((359.6, 574))
    assert trim.shortfall_pt == pytest.approx(12.13, abs=0.01)
    assert trim.snap_target.x == pytest.approx(347.5, abs=0.5)
    assert trim.inside_grip == pytest.approx((trim.edge[0] - 2.5, 574))
    assert trim.suggested_release == pytest.approx((trim.snap_target.x - trim.shortfall_pt - 2.5, 574))
    for note in (trim.describe(), landing_advisory(trim, dict(done=True))):
        assert "Grip just inside the visible edge at (0.34873, 0.80000)" in note
        assert "release at about (0.32517, 0.80000)" in note and "past the playhead" in note
        assert all(word not in note.lower() for word in ("hover", "reveal", "[-9]", "[-10]"))
    assert "Total Duration was 00:00:08.000, now 00:00:06.433" in trim.describe()
    snap = Target(358.4, 574, drop=Target(334.848, 574))
    final = measure_landing(weekly[10], weekly[11], snap, previous=trim)
    assert final.snapped and "was 00:00:06.433, now 00:00:06.000" in final.describe()


def test_retry_uses_same_readout_and_ignores_static_guide_and_glow(weekly):
    trim = measure_landing(weekly[4], weekly[5], TRIM)
    for verify in (False, True):
        alone = measure_landing(weekly[6], weekly[7], RETRY, for_verification=verify)
        assert alone.edge is None and alone.estimated_grip is None
    retry = measure_landing(weekly[6], weekly[7], RETRY, previous=trim)
    assert retry.edge == trim.edge and not retry.snapped and not retry.offers_mark
    assert "The edge did not move." in retry.describe()
    assert "The app reports no change: Total Duration 00:00:06.433" in retry.describe()
    assert "0.32517" in retry.describe() and "landed edge ≈" not in retry.describe()
    for unrelated in (Target(356, 574, drop=Target(356, 530)), Target(356, 545, drop=Target(320, 545))):
        other = measure_landing(weekly[6], weekly[7], unrelated, previous=trim)
        assert not other or not other.unchanged


def test_readout_outranks_even_a_matching_border_but_must_be_unique(weekly):
    def panel(i, end):
        image = Image.new("RGB", (1280, 850))
        ImageDraw.Draw(image).rectangle((210, 610, end, 735), fill="orange")
        return weekly[i] | {"window_b64": capture(image)["window_b64"]}

    trim = measure_landing(weekly[4], weekly[5], TRIM)
    before, after = panel(6, 447), panel(7, 434)
    assert measure_landing(before, after, RETRY, previous=trim).unchanged
    fields = after["ax_tree_json"]["nodes"]
    fields.append(next(n for n in fields if n["idx"] == 65) | {"idx": 200})
    measured = measure_landing(before, after, RETRY, previous=trim)
    assert measured.visible_edge and not measured.unchanged
    assert measured.edge[0] == pytest.approx(348, abs=1)


def test_stationary_boundary_cannot_match_when_its_flank_changes():
    # A static white divider gains the gray flank of the vanished source divider.
    before = Image.new("RGB", (320, 180))
    draw = ImageDraw.Draw(before)
    draw.rectangle((234, 0, 239, 179), fill="#444444")
    for x in (170, 240):
        draw.line((x, 0, x, 179), fill="white")
    after = Image.new("RGB", before.size)
    draw = ImageDraw.Draw(after)
    draw.rectangle((164, 0, 169, 179), fill="#444444")
    draw.line((170, 0, 170, 179), fill="white")
    frame = dict(x=0, y=0, w=320, h=180)
    assert tracked_boundary(before, after, frame, Target(240, 90), -1, 0, 85, []) is None


def test_tooltip_disappears_over_new_circle_despite_stale_ax(weekly):
    found = hover_reveal(weekly[13], weekly[14], Target(321.19808, 532.3976))
    assert not found.broad_change and list(found.boxes) == [-1]
    assert center(found.boxes[-1]) == pytest.approx((315.6, 533), abs=2)
    assert "revealed these possible controls" in found.describe()


@pytest.mark.parametrize("baseline,step,x,y", [(13, 17, 342.016, 527.08), (39, 40, 337.6128, 530.004)])
def test_tooltip_and_edge_glow_alone_do_not_create_marks(weekly, baseline, step, x, y):
    found = hover_reveal(weekly[baseline], weekly[step], Target(x, y), previous=weekly[step - 1])
    assert not found.boxes and not found.broad_change
    assert "nothing new appeared" in found.describe()


def test_new_static_text_touching_handle_does_not_swallow_it():
    image = Image.new("RGB", (640, 360))
    before = capture(image)
    draw = ImageDraw.Draw(image)
    draw.ellipse((300, 150, 329, 179), fill="white")
    draw.rectangle((330, 150, 509, 207), fill="blue")
    text = dict(idx=1, role="AXStaticText", value="Size", frame=dict(x=409, y=539, w=82, h=21))
    after = capture(image) | dict(ax_tree_json=dict(nodes=[dict(role="AXWindow"), text]))
    pointer = Target(397, 542)
    assert hover_reveal(before, after, pointer, calibrate=False).broad_change
    found = hover_reveal(before, after, pointer)
    assert not found.broad_change and list(found.boxes) == [-1]
    assert center(found.boxes[-1]) == pytest.approx((397.5, 542.5))


def test_visible_edge_hold_and_readback_survive_hover(client, weekly, monkeypatch, answer):
    prompts = []
    actions = [
        dict(action="drag", x=0.397, y=0.8, to_x=0.33906, to_y=0.8),
        dict(done=True, action=None, remaining_steps=[]),
        dict(action="hover", x=0.35091, y=0.8),
        dict(action="drag", x=0.3484, y=0.8, to_x=0.3391, to_y=0.8),
        dict(done=True, action=None, remaining_steps=[]),
    ]

    class Trim(Daemon):
        def snapshot(self):
            return weekly[4 + self.stage].copy()

        def act(self, payload):
            assert payload["action"] == ("drag", "hover", "drag")[self.stage]
            self.stage += 1
            return True

    async def complete(self, request, model, usage):
        prompts.append(request.prompt)
        return json.dumps(answer | dict(ax_id=None, label="Edit") | actions[len(prompts) - 1])

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = Trim(weekly[4])
    screen = dict(frame=dict(x=0, y=0, w=1024, h=768), scale=2, is_main=True)
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]))
        result = daemon.run(
            client, ws, task_id="edge", prompt="Adjust the edge", selector_signals=["relative_xy"]
        )
    assert result["ok"] and daemon.stage == 3, result["error"]
    assert "Grip just inside the visible edge" in prompts[1]
    assert "Not done yet" in prompts[2] and "past the playhead" in prompts[2]
    assert "The app reports no change: Total Duration 00:00:06.433" in prompts[4]
