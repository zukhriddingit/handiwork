"""Live planner detours use real runner turns and an offline file chooser."""

import copy
import json

import pytest
from test_cancelled_detours import look
from test_service import Daemon

from handiwork_core.dialog_progress import DIALOG_ACTION_LIMIT, DialogProgress
from handiwork_core.grounding.hybrid_grounder import Target, center, element_at, nodes, table
from handiwork_core.vlm.mock import MockProvider


class Chooser(Daemon):
    def snapshot(self):
        obs = copy.deepcopy(self.obs)
        tree = nodes(obs)
        del tree[1:]
        if self.stage == 1:
            tree.append(dict(idx=1, role="AXSheet", title="Open", frame=obs["window_frame"], parent=0))
            names = [f"{i} folder" for i in range(2 * DIALOG_ACTION_LIMIT)] + ["Cancel"]
        else:
            names = ["Open File", "Append"]
        for i, name in enumerate(names):
            frame = dict(x=-470 + i % 3 * 100, y=40 + i // 3 * 32, w=86, h=24)
            tree.append(
                dict(idx=len(tree), role="AXButton", title=name, parent=int(self.stage == 1), frame=frame)
            )
        return obs

    def act(self, step):
        name = element_at(self.snapshot(), step["x"], step["y"])["title"]
        self.stage = {"Open File": 1, "Cancel": 0, "Append": 2}.get(name, self.stage)
        return True


@pytest.mark.parametrize("ignore_hold", [False, True])
def test_dialog_warning_hold_and_compiled_detour(
    client, observation, answer, tmp_path, monkeypatch, ignore_hold
):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("HANDIWORK_EVENT_LOG", str(log))
    chooser = Chooser(observation)
    n = DIALOG_ACTION_LIMIT
    proposals = ["Open File", *(f"{i} folder" for i in range(2 * n)), "0 folder"]
    if ignore_hold:
        proposals.append("1 folder")  # a false claim of dismissal on the constrained reply
    proposals.extend(["Cancel", "Append", None])
    prompts = []

    async def complete(self, request, model, usage):
        assert request.context["purpose"] == "next_action"
        name = proposals[len(prompts)]
        prompts.append(request.prompt)
        if name is None:
            return json.dumps(answer | dict(action=None, done=True, ax_id=None))
        mark = next(i for i, node in table(chooser.snapshot()).items() if node["title"] == name)
        return json.dumps(
            answer | dict(label=name, ax_id=mark, dismiss=len(prompts) > 2 * n + 1 and name != "Append")
        )

    monkeypatch.setattr(MockProvider, "complete", complete)
    with client.websocket_connect("/ws") as ws:
        result = chooser.run(client, ws, task_id="choose", prompt="Append", max_steps=2 * n + 3)
    assert result["ok"] and result["compiled"], result["error"]
    assert chooser.stage == 2 and len(result["steps"]) == 2 * n + 3
    assert len(prompts) == len(proposals)
    events = [json.loads(line) for line in log.read_text().splitlines()]
    advisory, held = [e for e in events if e["event"] in {"dialog_progress_note", "dialog_held"}]
    for event, count, turn in [(advisory, n, n + 1), (held, 2 * n, 2 * n + 2)]:
        assert event["count"] == count and event["run_id"] == result["run_id"]
        assert [i for i, prompt in enumerate(prompts) if event["note"] in prompt] == [turn]
    assert "Open dialog" in advisory["note"] and "wrong assumption" in advisory["note"]
    assert "Cancel" in held["note"] and "fresh look" in held["note"]
    assert sum(e["event"] == "dialog_fresh_look" for e in events) == int(ignore_hold)
    (skill,) = client.get("/api/skills").json()
    assert [s["label"] for s in skill["steps"]] == ["Append"]


def visit_after(obs, steps):
    progress = DialogProgress()
    progress.observe(obs)
    for _ in range(steps):
        progress.executed(obs, {"action": "click"}, obs)
    return progress


@pytest.mark.parametrize("case", ["typed", "redacted", "paste", "existing", "destructive"])
def test_no_cancel_steering_in_protected_sheets(case):
    obs = look("AXSheet")
    tree = nodes(obs)
    tree[5]["title"] = "Save As"
    field = dict(idx=len(tree), parent=5, role="AXTextField", title="Filename", value="")
    tree.append(field)
    if case == "destructive":
        tree.append(dict(idx=len(tree), parent=5, role="AXStaticText", value="Overwrite the existing file?"))
    if case == "existing":
        field["value"] = "My draft"
    progress = visit_after(obs, DIALOG_ACTION_LIMIT - 1)
    if case in {"typed", "redacted", "paste"}:
        after = copy.deepcopy(obs)
        if case == "typed":
            nodes(after)[-1]["value"] = "Report"
        step = (
            dict(action="hotkey", modifiers=["cmd"], key="v")
            if case == "paste"
            else dict(action="type", text="Report")
        )
        progress.executed(obs, step, after)
        obs = after
    for _ in range(2 * DIALOG_ACTION_LIMIT):
        progress.executed(obs, dict(action="click"), obs)
        assert progress.observe(obs) is None
    progress.executed(obs, dict(action="click", label="Save"), look())
    assert progress.observe(look()) is None


def test_only_dialog_owned_safe_cancel_or_unmodified_escape_or_fresh_look():
    obs = look("AXSheet")
    tree = nodes(obs)
    tree[1]["title"] = "Cancel"  # same name in the underlying window
    visit = visit_after(obs, 2 * DIALOG_ACTION_LIMIT).observe(obs)
    click = dict(action="click", dismiss=True, label="Cancel")
    for mark, node in table(obs).items():
        assert visit.safe_exit(click | dict(ax_id=mark), obs) == (node["idx"] == 8)
    escape = dict(action="hotkey", key="escape")
    assert visit.safe_exit(escape, obs) and visit.safe_exit(dict(done=False, action=None), obs)
    assert not visit.safe_exit(escape | dict(modifiers=["cmd"]), obs)
    assert not visit.safe_exit(dict(done=True), obs)


def test_clicks_outside_a_persistent_notice_do_not_count():
    obs = look("AXDialog")
    progress = visit_after(obs, DIALOG_ACTION_LIMIT - 1)
    outside = nodes(obs)[1]
    for node in (outside, None):
        target = Target(*center(outside["frame"]), node)
        progress.executed(obs, {"action": "click"}, obs, target=target)
        assert progress.observe(obs) is None
    row = nodes(obs)[6]
    progress.executed(obs, {"action": "click"}, obs, target=Target(*center(row["frame"]), row))
    assert progress.observe(obs).warning()


@pytest.mark.parametrize("change", ["title", "replacement", "closed"])
def test_count_resets_on_changed_title_or_owner_or_reopened_dialog(change):
    obs = look("AXSheet")
    progress = visit_after(obs, DIALOG_ACTION_LIMIT - 1)
    if change == "closed":
        progress.observe(look())
    elif change == "title":
        obs["window_title"] = "New project"
    else:
        nodes(obs)[5]["identifier"] = "another"
    progress.observe(obs)
    progress.executed(obs, {"action": "click"}, obs)
    assert progress.observe(obs) is None
