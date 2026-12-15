"""A field's raw AX rectangle need not be clickable throughout."""

import json

import pytest
from test_full35_replay import node
from test_rebuilt_field import title_view
from test_service import Daemon
from test_vm_replay import executor

from handiwork_core.compiler.skill_compiler import selector_for
from handiwork_core.compiler.skill_executor import resolve_point
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.hybrid_grounder import ax_target, fractions, model_target, nodes, table
from handiwork_core.vlm.mock import MockProvider


def editor(obs):
    return nodes(obs)[1]


def step(obs):
    return dict(step_id="s1", action="click", ax_selector=selector_for(editor(obs), obs))


@pytest.mark.parametrize("kind", ["AXScrollArea", "AXSheet", "AXWindow"])
def test_deep_clipping_and_no_fallback_outside_container(observation, kind):
    view = title_view(observation)
    field = editor(view)
    field["parent"] = 10
    tree = nodes(view)
    tree[2:] = [node(i, "AXGroup", (0, 30, 400, 500), i + 1) for i in range(10, 17)]
    tree.append(node(17, kind, (0, 330, 400, 68), 0))
    click = step(view) | dict(relative_window_xy=[0.25, 0.5])
    assert resolve_point(click, view, ["ax"]).y == 385
    tree[-1]["frame"]["y"] = 250
    assert resolve_point(click, view, ["ax", "relative_xy"]) is None


@pytest.mark.parametrize(
    "rect, expected",
    [
        ((75, 260, 300, 95), (225, 345)),
        ((-250, 350, 300, 24), (25, 362)),
        ((0, 340, 800, 24), (400, 352)),  # narrow, taller foreign pane
        ((0, 335, 500, 300), (250, 485)),  # smaller foreign pair inside a large document
    ],
)
def test_scrollbars_require_overlap_and_span(observation, rect, expected):
    view = title_view(observation)
    field = editor(view)
    # Remove the unrelated duration control for the left-scroll case.
    nodes(view).pop()
    field["frame"] = node(1, "AXTextField", rect)["frame"]
    target = ax_target(field, view, "click")
    assert (target.x, target.y) == expected


@pytest.mark.parametrize("role", ["AXTextField", "AXButton", "AXSlider", "AXMenuButton", "AXSwitch"])
def test_shifted_point_must_not_hit_another_control(observation, role):
    view = title_view(observation)
    nodes(view).append(node(77, role, (210, 379, 42, 12), 0, title="Delete"))
    mark = next(i for i, n in table(view).items() if n is editor(view))
    with pytest.raises(CoreError, match="INVALID_MODEL_POINT"):
        model_target(dict(action="click", ax_id=mark), view)
    assert resolve_point(step(view), view, ["ax"]) is None


def test_explicit_word_point_cannot_bypass_viewport(observation):
    view = title_view(observation)
    editor(view)["role"] = "AXTextArea"
    mark = next(i for i, n in table(view).items() if n is editor(view))
    for y in (380, 420):
        xfrac, yfrac = fractions(view["window_frame"], 125, y)
        answer = dict(action="double_click", ax_id=mark, x=xfrac, y=yfrac)
        click = step(view) | dict(action="double_click", relative_window_xy=[xfrac, yfrac])
        replay = executor(view, {"text_area_points": {"s1": True}})
        if y == 380:
            assert model_target(answer, view).y == pytest.approx(y)
            assert replay.target(click, ["ax"]).y == pytest.approx(y)
        else:
            with pytest.raises(CoreError, match="INVALID_MODEL_POINT"):
                model_target(answer, view)
            assert replay.target(click, ["ax"]) is None


def test_clipped_caret_replays_with_changed_text_and_height(client, observation, answer, monkeypatch):
    class Editor(Daemon):
        moved = False

        def snapshot(self):
            view = title_view(self.obs)
            editor(view).update(role="AXTextArea", value="changed" if self.moved else "initial")
            if self.moved:
                bars = nodes(view)
                bars[2] = bars[2] | dict(frame=bars[2]["frame"] | dict(y=390))
                bars[3] = bars[3] | dict(frame=bars[3]["frame"] | dict(h=55))
            return view

        def act(self, payload):
            assert (payload["x"], payload["y"]) == (231, 381 if self.moved else 385)
            self.stage += 1
            return True

    async def complete(self, request, model, usage):
        if request.context["steps_completed"]:
            return json.dumps(answer | dict(done=True, action=None, remaining_steps=[]))
        mark = next(i for i, n in table(request.context["observation"]).items() if n["idx"] == 43)
        return json.dumps(answer | dict(action="click", ax_id=mark, label="Place caret", x=None, y=None))

    monkeypatch.setattr(MockProvider, "complete", complete)
    daemon = Editor(observation)
    opts = dict(task_id="caret", prompt="Place caret in editor", selector_signals=["ax"])
    with client.websocket_connect("/ws") as ws:
        learned = daemon.run(client, ws, **opts)
        assert learned["ok"] and learned["compiled"], learned["error"]
        daemon.reset()
        daemon.moved = True
        replay = daemon.run(client, ws, allow_heal=False, **opts)
        assert replay["ok"] and daemon.stage == 1, replay["error"]
        assert replay["telemetry"]["vlm_calls"] == 0
