"""Offline replay with a dialog above the workspace or on a drag endpoint."""

import json

import pytest
from test_drag import SCREEN, DragDaemon
from test_service import Daemon, send

from handiwork_core.compiler import skill_executor
from handiwork_core.grounding.hybrid_grounder import table
from handiwork_core.vlm.mock import MockProvider


class OverlayDaemon(DragDaemon):
    overlay = None
    reads = 0
    web = False
    button = "Close notice"
    in_page = False

    def snapshot(self):
        obs = super().snapshot()
        tree = obs["ax_tree_json"]["nodes"]
        if self.web:
            for item in tree[1:4]:
                item["parent"] = 7
            tree.append(dict(idx=7, parent=0, role="AXWebArea", frame=obs["window_frame"]))
        if not self.overlay:
            return obs
        self.reads += 1
        if self.overlay == "transient" and self.reads >= 3:
            self.overlay = None
            return obs
        frame = dict(x=-470, y=38, w=120, h=20)
        if self.overlay in {"grip", "drop"}:
            frame = tree[1 if self.overlay == "grip" else 3]["frame"]
        role = {"sheet": "AXSheet", "alert": "AXAlert"}.get(self.overlay, "AXDialog")
        tree.append(dict(idx=5, parent=7 if self.in_page else 0, role=role, title="Notice", frame=frame))
        tree.append(dict(idx=6, parent=5, role="AXButton", title=self.button, frame=frame))
        return obs

    def act(self, step):
        if step["action"] == "click":
            assert self.overlay and step["step_id"].endswith("_dismiss")
            self.overlay = None
            return True
        assert not self.overlay
        return super().act(step)


@pytest.mark.parametrize(
    "case",
    ["transient", "grip", "drop", "sheet", "alert", "persistent", "gone", "drift", "replacement", "still",
     "gone_explicit", "outside"],
)
def test_replay_wait_and_heal_recheck(client, observation, monkeypatch, tmp_path, answer, case):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("HANDIWORK_EVENT_LOG", str(log))
    monkeypatch.setattr(skill_executor, "TRANSIENT_BLOCKER_WAIT_S", 1 if case == "transient" else 0.02)
    monkeypatch.setattr(skill_executor, "BLOCKER_POLL_S", 0.01)
    daemon = OverlayDaemon(observation)
    opts = dict(task_id="drag_clip", prompt="Move clip to track", selector_signals=["ax"])
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        assert daemon.run(client, ws, **opts)["compiled"]
        daemon.reset()
        daemon.overlay = case
        daemon.drift = case == "drift"

        async def repair(self, request, model, usage):
            assert request.context["purpose"] == "heal"
            if case in {"gone", "drift", "replacement", "still"}:
                daemon.overlay = {"replacement": "sheet", "still": "still"}.get(case)
                # Only the drift case needs the model's relocated endpoint.
                return json.dumps(answer | dict(action="drag", ax_id=1, to_ax_id=3, dismiss=False))
            mark = next(i for i, n in table(daemon.snapshot()).items() if n.get("title") == "Close notice")
            if case == "gone_explicit":
                daemon.overlay = None
            if case == "outside":
                mark = 1
            return json.dumps(answer | dict(action="click", ax_id=mark, dismiss=True))

        monkeypatch.setattr(MockProvider, "complete", repair)
        result = daemon.run(client, ws, **opts)
    events = [json.loads(line) for line in log.read_text().splitlines()]
    events = [e for e in events if e.get("run_id") == result["run_id"]]
    waits = [e["outcome"] for e in events if e["event"] == "transient_blocker_wait"]
    checks = [e["outcome"] for e in events if e["event"] == "blocker_recheck"]
    assert result["telemetry"]["vlm_calls"] == int(case != "transient")
    steps = result["steps"]
    if case == "outside":
        assert checks == ["blocked"] and not steps and result["error"] == "HEAL_ACTION_CHANGED"
        return
    if case in {"replacement", "still"}:
        assert checks == ["blocked"] and result["error"] == "DIALOG_REQUIRES_DISMISSAL"
        assert not steps
        return
    assert result["ok"], result["error"]
    assert steps[-1]["action"] == "drag"
    if case == "transient":
        assert waits == ["cleared"] and not checks and len(steps) == 1
        assert steps[0]["source"] == "compiled"
    elif case in {"gone", "drift", "gone_explicit"}:
        assert waits == ["timeout"] and checks == ["cleared"] and len(steps) == 1
        assert steps[0]["source"] == ("healed" if case == "drift" else "compiled")
        assert steps[0]["to_x"] == (-260 if case == "drift" else -225)
    else:
        assert waits == (["timeout"] if case == "persistent" else [])
        assert [s["action"] for s in steps] == ["click", "drag"]


@pytest.mark.parametrize(
    "control",
    [
        dict(role="AXButton", title="OK"),
        dict(role="AXButton", title="Allow"),
        dict(role="AXTextField"),
        dict(role="AXGroup", actions=["AXPress"]),
    ],
)
def test_a_nested_control_alongside_close_makes_the_dialog_interactive(control):
    tree = [
        dict(idx=0, role="AXDialog"),
        dict(idx=1, parent=0, role="AXButton", title="Close"),
        dict(idx=2, parent=0, role="AXGroup"),
        dict(idx=3, parent=2, **control),
    ]
    assert not skill_executor.passive_notice(tree[0], tree, dict(enumerate(tree)))


@pytest.mark.parametrize("button", ["Continue", "Close notice"])
def test_page_dialog_then_saved_dismissal(client, observation, monkeypatch, tmp_path, answer, button):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("HANDIWORK_EVENT_LOG", str(log))
    monkeypatch.setattr(skill_executor, "TRANSIENT_BLOCKER_WAIT_S", 0.02)
    daemon = OverlayDaemon(observation)
    daemon.web = daemon.in_page = True
    daemon.button = button
    opts = dict(task_id="drag_clip", prompt="Move clip to track", selector_signals=["ax"])

    async def dismiss(self, request, model, usage):
        assert request.context["purpose"] == "heal"
        mark = next(i for i, n in table(daemon.snapshot()).items() if n.get("title") == button)
        return json.dumps(answer | dict(action="click", ax_id=mark, dismiss=True))

    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        assert daemon.run(client, ws, **opts)["compiled"]
        monkeypatch.setattr(MockProvider, "complete", dismiss)
        for expected_calls in (1, 0):
            daemon.reset()
            daemon.overlay = "persistent"
            result = daemon.run(client, ws, **opts)
            assert result["ok"], result["error"]
            assert result["telemetry"]["vlm_calls"] == expected_calls
            assert [s["action"] for s in result["steps"]] == ["click", "drag"]
            events = [json.loads(line) for line in log.read_text().splitlines()]
            waits = [
                e["outcome"] for e in events
                if e.get("run_id") == result["run_id"] and e["event"] == "transient_blocker_wait"
            ]
            # Even a passive blocker skips the wait once its dismissal is verified.
            assert waits == (["timeout"] if expected_calls and button == "Close notice" else [])


@pytest.mark.parametrize("button", ["Close notice", "Details"])
def test_notice_outside_target_page_can_clear(client, observation, monkeypatch, button):
    monkeypatch.setattr(skill_executor, "BLOCKER_POLL_S", 0.01)
    daemon = OverlayDaemon(observation)
    daemon.web = True
    daemon.button = button
    opts = dict(task_id="drag_clip", prompt="Move clip to track", selector_signals=["ax"])
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        assert daemon.run(client, ws, **opts)["compiled"]
        daemon.reset()
        daemon.overlay = "transient"
        result = daemon.run(client, ws, **opts, allow_heal=False)
    assert result["ok"] and not result["telemetry"]["vlm_calls"]
    assert daemon.reads == 3 and [s["action"] for s in result["steps"]] == ["drag"]


@pytest.mark.parametrize("over_click", [False, True])
def test_a_resolved_click_also_waits_or_stops_before_pressing(client, observation, monkeypatch, over_click):
    class Covered(Daemon):
        notice = False
        reads = 0

        def snapshot(self):
            obs = super().snapshot()
            if self.notice:
                self.reads += 1
                if not over_click and self.reads == 2:
                    self.notice = False
                    return obs
                tree = obs["ax_tree_json"]["nodes"]
                box = tree[1]["frame"] if over_click else dict(x=-470, y=38, w=120, h=20)
                tree.append(dict(idx=7, parent=0, role="AXGroup", subrole="AXApplicationDialog", frame=box))
            return obs

        def act(self, step):
            assert not self.notice
            return super().act(step)

    monkeypatch.setattr(skill_executor, "BLOCKER_POLL_S", 0.01)
    daemon = Covered(observation)
    with client.websocket_connect("/ws") as ws:
        send(ws, "hello", dict(daemon_version="1", ax_trusted=True, screen_capture_ok=True, screens=[SCREEN]))
        assert daemon.run(client, ws)["compiled"]
        daemon.reset()
        daemon.notice = True
        result = daemon.run(client, ws, selector_signals=["ax"], allow_heal=False)
    assert result["telemetry"]["vlm_calls"] == 0
    if over_click:
        assert daemon.reads == 1 and not result["steps"] and result["error"] == "HEAL_DISABLED"
    else:
        assert daemon.reads == 2 and result["ok"] and result["steps"][0]["resolved_by"] == "ax"
