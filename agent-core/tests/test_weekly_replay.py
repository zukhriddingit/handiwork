"""hw-weekly-10. Filed skill with the two healed drags restored from the original
answers. AX subsets and lossless tiles keep global frames and the original 1.25 px/pt.
"""

import base64
import io
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image
from test_service import Daemon, send

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace, bind_text, compile_trace, coordinate_node
from handiwork_core.compiler.skill_executor import SkillExecutor, match_ax, resolve
from handiwork_core.grounding.hybrid_grounder import Target, center, global_point, nodes
from handiwork_core.runner import gesture_change

ROOT = Path(__file__).parent / "fixtures" / "weekly-replay"
DATA = json.loads((ROOT / "skill.json").read_text())
AX = json.loads((ROOT / "views.json").read_text())
SIGNALS = ["ax", "phash", "relative_xy"]


def capture(i, week=1, *, phase=None, erase=False):
    name = f"{week}-{i}"
    if name not in AX["views"]:
        name = f"1-{i}"
    tree = deepcopy([AX["nodes"][j] for j in AX["views"][name]])
    if week == 3 and name.startswith("1-"):
        for node in tree:
            if b := node.get("frame"):
                b["x"] += 36
                b["y"] += 30
    frame = tree[0]["frame"]
    bundle = DATA["skill"]["bundle_id"]
    size = (1280, 850) if i not in (28, 29) else (563, 323)
    image = Image.new("RGB", size)
    if name in DATA["tiles"] and not erase:
        image.paste(Image.open(ROOT / (name + ".png")), DATA["tiles"][name])
    if phase:
        image.paste(Image.open(ROOT / (phase + ".png")), (398, 604))
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=1)
    return dict(
        bundle_id=bundle,
        app_name="Shotcut",
        window_title=tree[0]["title"],
        window_frame=frame,
        window_number=44 if i not in (28, 29) else 45,
        window_image_size=dict(w=size[0], h=size[1]),
        window_b64=base64.b64encode(out.getvalue()).decode(),
        ax_tree_json=dict(nodes=tree, truncated=False, bundle_id=bundle, window_frame=frame),
    )


@pytest.fixture(scope="module")
def compiled():
    skill, context = deepcopy(DATA["skill"]), deepcopy(DATA["context"])
    trace = []
    for i, step in enumerate(skill["steps"], 1):
        obs = capture(i)
        action = bind_text(step, context["defaults"])
        node = match_ax(step.get("ax_selector"), obs)
        at = Target()
        if relative := step.get("relative_window_xy"):
            x, y = global_point(obs["window_frame"], *relative)
            at = Target(x, y, node, "ax" if node else "vlm")
            if offset := step.get("to_offset"):
                at.drop = Target(x + offset["dx"], y + offset["dy"])
        if i == 11:
            at.reveal_box = dict(x=331.2, y=526.8, w=10.4, h=11.2)
        trace.append(Trace(action, obs, at, correction=i == 6))
    # The historical trace kept just one post-hover frame. Reconstruct a
    # full learning dwell with the two additional filed phases at that corner.
    trace[9].pulse_samples = [(0, capture(11, phase="approved")), (0.65, capture(11, phase="fresh"))]
    rebuilt, _ = compile_trace("weekly", "Weekly edit", trace, context=context)
    assert len(rebuilt["steps"]) == len(skill["steps"]) == 29
    # Preserve the actual parameter bindings, correction links and other signals.
    for i in (5, 10, 11, 16, 19, 20):
        skill["steps"][i - 1] = rebuilt["steps"][i - 1]
    assert set(context["media_edges"]) == {"s5", "s10"}
    assert context["ring_grips"] == ["s11"]
    assert context["media_edges"]["s10"]["ring_range"] == [11, 17]
    return skill, context


def executor(compiled, obs):
    skill, context = deepcopy(compiled)
    run = SimpleNamespace(
        obs=obs,
        session=SimpleNamespace(hello=dict(screens=[dict(frame=obs["window_frame"])])),
        options=dict(allow_heal=True),
    )
    return SkillExecutor(run, skill, context, "weekly")


@pytest.mark.parametrize("week", [1, 2, 3])
def test_trim_edge(compiled, week):
    step = compiled[0]["steps"][4]
    view = capture(5, week)
    assert bool(resolve(step, view, ["phash"])) == (week == 1)
    target = executor(compiled, view).target(step, SIGNALS)
    assert target.x == pytest.approx(403.968 + (36 if week == 3 else 0))
    assert target.drop.x == pytest.approx(347.2384 + (36 if week == 3 else 0))
    assert executor(compiled, capture(5, week, erase=True)).target(step, SIGNALS) is None


@pytest.mark.parametrize("week", [1, 2, 3])
@pytest.mark.parametrize("case", ["ready", "late", "missing", "control", "focus", "incomplete"])
async def test_trim_recheck_needs_a_verified_edge_in_the_same_window(compiled, week, case):
    step = compiled[0]["steps"][4]
    ex = executor(compiled, capture(5, week, erase=case != "ready"))
    run = ex.run
    run.fresh = True
    run.approved = {"s5": "earlier preview"}
    run.result = {"run_id": "test-trim"}
    run.check_plan = lambda: None
    run.settle_tree = AsyncMock()
    later = capture(5, week, erase=case == "missing")
    if case == "focus":
        later["window_number"] += 1
    if case == "incomplete":
        later["ax_tree_json"]["truncated"] = True
    if case == "control":
        x = 390 + (36 if week == 3 else 0)
        y = 570 + (30 if week == 3 else 0)
        nodes(later).append(dict(role="AXButton", title="Delete", frame=dict(x=x, y=y, w=30, h=20)))

    run.refresh = AsyncMock(side_effect=lambda _: setattr(run, "obs", later))
    if case == "focus":
        with pytest.raises(runner.CoreError, match="FOCUS_CHANGED"):
            await ex.live_target(step, SIGNALS)
    else:
        target = await ex.live_target(step, SIGNALS)
        assert bool(target) == (case in {"ready", "late"})
        if case == "late":
            assert "s5" not in run.approved
    if case == "ready":
        run.refresh.assert_not_awaited()
    else:
        run.refresh.assert_awaited_once_with(["ax_tree", "window"])


@pytest.mark.parametrize("week", [1, 2, 3])
async def test_fade_pulse(compiled, week):
    hover, drag = compiled[0]["steps"][9:11]
    baseline = capture(10, week)
    ex = executor(compiled, baseline)
    point = ex.target(hover, SIGNALS)
    assert point
    ref = baseline, Trace(hover, baseline, point)
    ex.hover_reference = ref
    ex.run.obs = capture(11, week, phase="approved" if week == 2 else None)
    expected = ex.context["hover_reveals"]["s11"]
    grip = await ex.revealed_target(drag, expected, SIGNALS, 11, redwell=False)
    assert grip and grip.ring_grip and abs(grip.x - point.x) < 3
    assert grip.drop.x == pytest.approx(grip.x - 29.2)
    if week == 2:
        assert (
            gesture_change(ex.run.obs, capture(11, 2, phase="fresh"), grip, to_offset=drag["to_offset"])
            is None
        )
    assert gesture_change(ex.run.obs, baseline, grip, to_offset=drag["to_offset"])
    ex.hover_reference = ref
    ex.run.obs = baseline
    assert await ex.revealed_target(drag, expected, SIGNALS, 11, redwell=False) is None


def test_toolbar(compiled):
    step = compiled[0]["steps"][15]
    view = capture(16, 3)
    assert center(match_ax(step["ax_selector"], view)["frame"]) == (122, 353)
    target = executor(compiled, view).target(step, SIGNALS)
    assert (target.x, target.y) == (58, 353)
    assert executor(compiled, capture(16, 3, erase=True)).target(step, SIGNALS) is None
    nodes(view).remove(target.node)
    assert executor(compiled, view).target(step, SIGNALS) is None


def test_dropdown_and_row(compiled):
    row, menu = compiled[0]["steps"][18:20]
    assert row["ax_selector"]["value"] == "Text: Simple"
    assert menu["ax_selector"]["role"] == "AXMenuButton"
    assert menu["postcondition_ax_contains"] == "Lower Third"
    view = capture(20, 2)
    assert resolve(DATA["skill"]["steps"][19], view, ["phash"])
    target = executor(compiled, view).target(menu, SIGNALS)
    assert target.node["role"] == "AXMenuButton"
    target.node["role"] = "AXButton"
    assert executor(compiled, view).target(menu, SIGNALS) is None


@pytest.mark.parametrize("week,episode", [(2, "UNDERTOW"), (3, "IRIS")])
@pytest.mark.parametrize("legacy", [True, False])
def test_filed_replay(client, observation, compiled, week, episode, legacy):
    class Weekly(Daemon):
        def snapshot(self):
            i = self.stage + 1
            return self.obs | capture(i, week)

        def act(self, p):
            if p["step_id"].endswith("_select_all"):
                return True
            assert not p["confirmed"]
            self.stage += 1
            assert p["step_id"] == f"s{self.stage}"
            if self.stage == 16:
                assert (p["x"], p["y"]) == ((58, 353) if week == 3 else (22, 323))
            if self.stage == 24:
                assert p["text"] == episode
            return True

    skill, context = deepcopy(compiled)
    if legacy:
        del context["media_edges"]["s10"]["ring_range"]
    daemon = Weekly(observation)
    client.portal.call(client.app.state.service.store.save, skill, "weekly", context)
    with client.websocket_connect("/ws") as ws:
        screen = dict(frame=dict(x=0, y=0, w=1400, h=900), scale=1, is_main=True)
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[screen]))
        result = daemon.run(
            client,
            ws,
            task_id="weekly",
            skill_id=skill["skill_id"],
            prompt="Weekly edit",
            max_steps=40,
            parameters=dict(episode=episode, output_name="weekly-" + episode.lower() + ".mp4"),
            selector_signals=SIGNALS,
        )
    assert result["ok"], (daemon.stage, result["error"])
    assert result["telemetry"]["vlm_calls"] == 0
    assert daemon.stage == 29


@pytest.mark.parametrize("case", ["edge", "icon", "phash"])
async def test_one_diagnostic_before_heal(compiled, monkeypatch, case):
    i = 16 if case == "icon" else 5
    step = compiled[0]["steps"][i - 1]
    view = capture(i, 3, erase=case == "edge")
    ex = executor(compiled, view)
    if case == "phash":
        ex.context.pop("media_edges")
    if case == "icon":
        # A different toolbar glyph at exactly the expected frame.
        from handiwork_core.grounding.hybrid_grounder import decode_image

        img = decode_image(view["window_b64"])
        img.paste(img.crop((93, 351, 123, 381)), (13, 351))
        data = io.BytesIO()
        img.save(data, format="PNG")
        view["window_b64"] = base64.b64encode(data.getvalue()).decode()
    ex.run.options["selector_signals"] = SIGNALS
    ex.run.session.halo = AsyncMock()
    ex.model_repair = AsyncMock(return_value=None)
    events = []
    monkeypatch.setattr(runner, "log_event", lambda event, **kw: events.append((event, kw)))
    assert ex.target(step, SIGNALS) is None
    await ex.heal(step, step, i, may_dismiss=False, retry_resolution=True)
    ((event, details),) = events
    assert event == "replay_resolve_failed" and details["step_id"] == step["step_id"]
    assert details["method"] == {"edge": "media_edge", "icon": "local_icon", "phash": "phash"}[case]
    assert details["reason"] and details["point"]
    assert not ({"window_b64", "key", "text", "label"} & details.keys())
    if case == "phash":
        assert details["distance"] > details["threshold"] == 6
        assert ex.failures[step["step_id"]] == dict(method="ax", reason="no_match")
    if case == "icon":
        assert details["candidate_frames"] and details["reason"] == "icon_changed"


def test_missing_legacy_icon_and_ambiguous_hits_refuse(compiled):
    step = compiled[0]["steps"][15]
    view = capture(16, 3)
    ex = executor(compiled, view)
    ex.context.pop("pointer_frames")
    assert ex.target(step, SIGNALS) is None
    target = executor(compiled, view).target(step, SIGNALS)
    nodes(view).append(target.node | dict(idx=990))
    assert executor(compiled, view).target(step, SIGNALS) is None


def test_trim_wrong_playhead_and_interposed_control_refuse(compiled):
    step = compiled[0]["steps"][4]
    view = capture(5, 2)
    position = next(n for n in nodes(view) if n.get("value") == "00:00:06.000" and n["role"] == "AXTextField")
    position["value"] = "00:00:01.000"
    assert executor(compiled, view).target(step, SIGNALS) is None
    view = capture(5, 2)
    nodes(view).append(dict(role="AXButton", title="Delete", frame=dict(x=390, y=570, w=30, h=20)))
    assert executor(compiled, view).target(step, SIGNALS) is None


def test_inserting_identical_dropdown_breaks_index_even_with_legacy_icon(compiled):
    step = compiled[0]["steps"][19]
    view = capture(20, 2)
    ex = executor(compiled, view)
    node = ex.target(step, SIGNALS).node
    guard = ex.context["pointer_frames"]["s20"]
    assert guard["icon"] is None
    guard["icon"] = "fafafafafafafafa"
    tree = nodes(view)
    tree.insert(tree.index(node), node | dict(idx=801, frame=node["frame"] | dict(y=40)))
    assert match_ax(step["ax_selector"], view) is not node
    assert ex.target(step, SIGNALS) is None


@pytest.mark.parametrize("saved,current", [("1", "1"), ("7", "3f")])
def test_sparse_toolbar_icon_cannot_override_index(compiled, monkeypatch, saved, current):
    from handiwork_core.compiler import skill_executor

    ex = executor(compiled, capture(16, 3))
    ex.context["pointer_frames"]["s16"]["icon"] = saved
    monkeypatch.setattr(skill_executor, "local_icon", lambda *_: current)
    assert not ex.target(compiled[0]["steps"][15], SIGNALS)


@pytest.mark.parametrize(
    "case", ["AXSwitch", "AXSlider", "AXIncrementor", "AXSearchField", "AXSecureTextField",
             "AXScrollArea", "AXWebArea", "broken"]
)
def test_native_upgrade_and_frame_require_one_visible_control(compiled, case):
    view = capture(20, 2)
    ex = executor(compiled, view)
    step = compiled[0]["steps"][19]
    target = ex.target(step, SIGNALS)
    trace = Trace(step, view, Target(target.x, target.y, signal="vlm"))
    assert coordinate_node(trace) is target.node
    if case in {"AXScrollArea", "AXWebArea", "broken"}:
        target.node["parent"] = 800
        if case != "broken":
            nodes(view).append(dict(idx=800, parent=0, role=case, frame=dict(x=0,y=30,w=10,h=10)))
    else:
        nodes(view).append(dict(idx=800, parent=0, role=case, frame=target.node["frame"]))
    assert coordinate_node(trace) is None
    assert ex.target(step, SIGNALS) is None


def test_deep_control_caption_is_not_a_list_row(compiled):
    view = capture(19)
    step = compiled[0]["steps"][18]
    target = executor(compiled, view).target(step, SIGNALS)
    trace = Trace(step, view, Target(target.x, target.y, signal="vlm"))
    assert coordinate_node(trace) is target.node
    target.node["parent"] = 800
    nodes(view).extend(dict(idx=i, parent=i+1, role="AXGroup") for i in range(800,807))
    nodes(view).append(dict(idx=807, parent=0, role="AXSwitch"))
    assert not coordinate_node(trace)


async def test_diagnostic_survives_zero_window_and_does_not_mutate_failure(compiled, monkeypatch):
    view = capture(5)
    view["window_frame"]["w"] = 0
    ex = executor(compiled, view)
    ex.run.session.halo = AsyncMock()
    ex.model_repair = AsyncMock(return_value=None)
    ex.failures["s5"] = dict(method="ax", reason="no_match")
    step = compiled[0]["steps"][4]
    events = []
    monkeypatch.setattr(runner, "log_event", lambda event, **kw: events.append(kw))
    await ex.heal(step,step,5,may_dismiss=False)
    assert "point" not in events[0]
    assert ex.failures["s5"] == dict(method="ax", reason="no_match")
    ex.model_repair.assert_awaited_once()
