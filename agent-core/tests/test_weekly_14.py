"""hw-weekly-14 skill and model-call AX snapshots, numbered in capture order.

The no-call plain hover has no saved screenshot. Use the original large phase,
and translate the original pre-hover baseline to the moved window for week 3.
The list snapshots deliberately have no JPEG to ground a scroll against.
"""

import base64
import gzip
import json
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import pytest
from test_service import Daemon, send
from test_weekly_replay import SIGNALS

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace, compile_trace
from handiwork_core.grounding.gesture_structure import fits_ring, learn_structure, new_ring
from handiwork_core.grounding.hybrid_grounder import Target, global_point, nodes

FIXTURES = Path(__file__).parent / "fixtures"


def captures():
    with gzip.open(FIXTURES / "weekly-14.json.gz") as f:
        skill, ctx, views = json.load(f)
    for k in ("10", "11", "57"):
        views[k]["window_b64"] = base64.b64encode((FIXTURES / f"weekly-14-{k}.jpg").read_bytes()).decode()
    return skill, ctx, views


def translate(obs, reference):
    obs = deepcopy(obs)
    frame = reference["window_frame"]
    dx, dy = (frame[k] - obs["window_frame"][k] for k in "xy")
    for node in nodes(obs):
        if box := node.get("frame"):
            box["x"] += dx
            box["y"] += dy
    obs["window_frame"] = obs["ax_tree_json"]["window_frame"] = frame
    obs["window_number"] = reference["window_number"]
    return obs


@pytest.mark.parametrize("week,delay", [(1, 0), (2, 0), (3, 0), (1, 2)])
def test_filed_groups(client, observation, week, delay, monkeypatch):
    skill, ctx, views = captures()
    events = []
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append(name))
    monkeypatch.setattr(runner, "VISUAL_SETTLE_S", 1.6 if week == 3 else 0)
    ring = views["57" if week == 3 else "11"]
    baseline = translate(views["10"], ring)
    goal = views[{1: "19", 2: "46", 3: "58"}[week]]
    # Keep the actual trim in the reduced DAG. Legacy corners must be
    # verified against the intended release even on the moved window.
    with gzip.open(FIXTURES / "weekly-14-6.json.gz") as f:
        trim = translate(json.load(f), ring)
    steps = skill["steps"]
    skill["steps"] = [s | {"depends_on": []} for s in steps[4:5] + steps[8:10] + steps[16:27]]
    expected = ["s5", "s9", "s10"] + ["s17", "s18"][:delay] + ["s27"]

    class Weekly(Daemon):
        looks = []

        def snapshot(self):
            if self.stage < 3:
                view = (trim, baseline, ring)[self.stage]
            elif self.stage < 3 + delay:
                view = deepcopy(views[str(19 + 2 * (self.stage - 3))])
                tree = nodes(view)
                tree[:] = [n for n in tree if n.get("title") != "search"]
            else:
                view = goal
            identity = str(uuid4())
            self.looks.append(identity)
            return self.obs | view | dict(observation_id=identity, captured_pid=321)

        def act(self, p):
            assert p["step_id"] == expected[self.stage]
            # A click is sent on the look it was approved on: the daemon refuses the look after the
            # approval, which has no window image.
            assert p["observation_id"] == self.looks[-2 if p["action"] == "click" else -1]
            self.stage += 1
            return True

    daemon = Weekly(observation)
    client.portal.call(client.app.state.service.store.save, skill, "weekly", ctx)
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
            selector_signals=SIGNALS,
            allow_heal=False,
        )
    assert result["ok"], (daemon.stage, result["error"], events[-5:])
    assert result["telemetry"]["vlm_calls"] == 0
    assert daemon.stage == len(expected) and "scroll_group_skipped" in events


def test_learn_range_and_skip_partial_samples():
    skill, _, views = captures()
    hover, drag = skill["steps"][8:10]
    before, large = views["10"], views["11"]
    small = translate(views["57"], large)
    aim = global_point(before["window_frame"], *drag["relative_window_xy"])
    boxes = [new_ring(before, obs, aim) for obs in (small, large)]
    assert [b["w"] for b in boxes] == [12, 15]
    assert all(fits_ring(box, [17.6, 15.2]) for box in boxes)
    grip = Target(*aim, reveal_box=boxes[1], drop=Target(300, 533))
    entry = Trace(hover, before, Target(*aim))
    entry.pulse_samples = [(0, large), (0.61, small)]
    proof = {}
    learn_structure(proof, drag, Trace(drag, large, grip), entry, "s9")
    assert proof["media_edges"]["s9"]["ring_range"] == [12, 15]
    partial = small | {"ax_tree_json": small["ax_tree_json"] | {"truncated": True}}
    for when, last in [(0.61, partial), (0.59, small), (0.8, large)]:
        entry.pulse_samples = [(0, large), (when, last)]
        learn_structure(proof, drag, Trace(drag, large, grip), entry, "s9")
        edge = proof["media_edges"]["s9"]
        assert "ring_range" not in edge
        assert fits_ring(boxes[0], edge["ring_size"])
    assert not new_ring(before, large, (300, 532))


def test_compile_list():
    skill, _, views = captures()
    trace = []
    for i, step in enumerate(skill["steps"][16:19]):
        view = views[str(19 + i)]
        trace.append(
            Trace(step, view, Target(*global_point(view["window_frame"], *step["relative_window_xy"])))
        )
    view = views["22"]
    trace.append(
        Trace(
            dict(action="click"),
            view,
            Target(175, 182, next(n for n in nodes(view) if n.get("title") == "search")),
        )
    )
    ctx = {}
    document, _ = compile_trace("list", "Find", trace, context=ctx)
    group = ctx["scroll_groups"]["s1"]
    assert group["rows"] and group["count"] == 3 and group["goal"] == "s4"
    assert all(not s.get("visual_anchor_phash") for s in document["steps"][:-1])


@pytest.mark.parametrize("stuck", [True, False])
async def test_navigation_has_a_bound_and_never_skips_for_bare_coordinates(stuck):
    from unittest.mock import AsyncMock, Mock

    from test_weekly_replay import executor

    skill, ctx, views = captures()
    view = views["19"]
    replay = executor((skill, ctx), view)
    run = replay.run
    run.fresh = True
    run.result = dict(run_id="offline")
    run.limit = run.check_plan = Mock()
    run.settle_tree = AsyncMock()
    run.execute = AsyncMock()
    run.refresh = AsyncMock(
        side_effect=lambda _: setattr(
            run, "obs", views["19" if stuck or run.execute.await_count % 2 == 0 else "21"]
        )
    )
    scroll, goal = skill["steps"][16], skill["steps"][26]
    replay.target = Mock(return_value=Target(175, 182, signal="relative_xy"))
    assert not await replay.navigate([scroll, goal], 0, 1, SIGNALS)
    assert run.execute.await_count == (1 if stuck else 3)


@pytest.mark.parametrize("learned", [12, 12.5, 13, 13.5])
def test_legacy_small_pulse(learned):
    for diameter in (8, 9, 10, 12, 17):
        box = dict(w=diameter, h=diameter)
        assert fits_ring(box, [learned] * 2) == (diameter >= 12)
        # A sampled range only adds evidence. It must not refuse the
        # opposite 17 pt phase that the physical band already allows.
        assert fits_ring(box, [learned] * 2, [12, 15]) == (diameter >= 12)


@pytest.mark.parametrize("twin", [False, True], ids=["Hot Corners…", "Archive"])
async def test_scroll_never_skips_to_clipped_or_toolbar_button(twin):
    from unittest.mock import AsyncMock, Mock

    from test_weekly_replay import executor

    from handiwork_core.compiler.skill_compiler import selector_for
    from handiwork_core.compiler.skill_executor import resolve_point

    def node(i, parent, role, title, y, h):
        return dict(idx=i, role=role, parent=parent, title=title, frame=dict(x=500, y=y, w=120, h=h))

    tree = [
        node(0, -1, "AXWindow", "Settings", 0, 600),
        node(1, 0, "AXScrollArea", "Items", 100, 350),
        node(2, 1, "AXOutline", None, 100, 350),
        node(3, 2, "AXRow", None, 200, 30),
        node(4, 0, "AXToolbar", "Main Toolbar", 10, 50),
        node(5, 3, "AXButton", "Archive" if twin else "Hot Corners…", 200, 30),
    ]
    obs = dict(window_frame=tree[0]["frame"], window_title="Settings", ax_tree_json=dict(nodes=tree))
    scroll = dict(action="scroll", step_id="s1", dy=-3, ax_selector=selector_for(tree[1], obs))
    goal = dict(action="click", step_id="s2", ax_selector=selector_for(tree[5], obs))
    ex = executor((dict(steps=[scroll, goal]), {}), obs)
    run = ex.run
    run.fresh = True
    run.result = dict(run_id="offline")
    run.limit = run.check_plan = Mock()
    run.settle_tree = AsyncMock()
    run.execute = AsyncMock()
    run.refresh = AsyncMock()
    if twin:
        tree[5].update(parent=4)
        tree[5]["frame"]["y"] = 15
    else:
        tree[5]["frame"]["y"] = 520
        assert resolve_point(goal, obs, ["ax"]) is None
    assert not await ex.navigate([scroll, goal], 0, 1, SIGNALS)
    run.execute.assert_awaited_once()


def test_list_jitter_keeps_document_and_role():
    from test_weekly_replay import executor

    from handiwork_core.compiler.skill_compiler import row_region

    skill, ctx, views = captures()
    obs = views["19"]
    replay = executor((skill, ctx), obs)
    step = skill["steps"][16]
    frame = obs["window_frame"]
    rows = row_region(obs, *global_point(frame, *step["relative_window_xy"]))
    group = dict(
        title="• " + obs["window_title"],
        size=[frame["w"] + 0.5, frame["h"] - 0.5],
        rows=[rows[0], *(v + 0.5 for v in rows[1:])],
    )
    assert replay.scroll_target(step, SIGNALS, group)
    assert not replay.scroll_target(step, SIGNALS, group | dict(title="Other document"))
    group["rows"][0] = "AXButton"
    assert not replay.scroll_target(step, SIGNALS, group)
