"""Round 26, block 3 (Gemini's round-25 review): no caller of `execute_move` may
take a refused drag (DROP_REFUSED) or a target that changed before dispatch
(GESTURE_CHANGED) for a step that ran.

`execute_move` returns False for a refusal only to a caller that asks for it
(`recover_refusal=True`) and handles it with one repair; every other caller
gets the CoreError. The heal's after-dismissal retry repairs once, and a
refusal of that repair still ends the run."""

import ast
import asyncio
import inspect
from types import SimpleNamespace

import pytest

from handiwork_core.compiler import skill_executor
from handiwork_core.compiler.skill_executor import SkillExecutor
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.hybrid_grounder import Target

DRAG = dict(step_id="s12", action="drag", label="Drag the fade handle")
OBS = dict(ax_tree_json=dict(nodes=[], truncated=False))


def executor(allow_heal=True):
    run = SimpleNamespace(
        obs=OBS,
        options=dict(allow_heal=allow_heal, selector_signals=["ax", "phash", "relative_xy"]),
        result=dict(run_id="r26", steps=[]),
        usage=dict(heals=0, healed_automatically=False),
    )
    return SkillExecutor(run, dict(steps=[DRAG]), {}, "weekly")


def move():
    target = Target(10, 20, drop=Target(5, 20))
    return SimpleNamespace(step=DRAG, target=target, preview=dict(index=12))


def refuse(code):
    async def dispatch(self, move, source, resolver):
        raise CoreError(code)

    return dispatch


@pytest.mark.parametrize("code", ["DROP_REFUSED", "GESTURE_CHANGED"])
def test_refusal_raises_unless_the_caller_recovers(monkeypatch, code):
    monkeypatch.setattr(SkillExecutor, "dispatch", refuse(code))
    ex = executor()
    # Callers that do not handle False (the scroll repair, the old dismissal paths) get the error.
    with pytest.raises(CoreError, match=code):
        asyncio.run(ex.execute_move(move(), "compiled", "ax"))
    with pytest.raises(CoreError, match=code):
        asyncio.run(ex.execute_move(move(), "compiled", "ax", retry_target=True))
    assert "s12" not in ex.failures
    # The replay loop and the pointer retry handle it: False, and the evidence for the repair.
    assert asyncio.run(ex.execute_move(move(), "compiled", "ax", recover_refusal=True)) is False
    method = "pre_dispatch" if code == "GESTURE_CHANGED" else "release"
    assert ex.failures["s12"] == dict(method=method, reason=code)
    # A repair refused again is not "compiled": it ends the run with that code.
    with pytest.raises(CoreError, match=code):
        asyncio.run(ex.execute_move(move(), "healed", "vlm", recover_refusal=True))
    # Without healing there is nothing to recover with.
    with pytest.raises(CoreError, match=code):
        asyncio.run(executor(allow_heal=False).execute_move(move(), "compiled", "ax", recover_refusal=True))


class Repaired(Exception):
    pass


def test_refusal_after_a_dismissal_gets_one_repair(monkeypatch):
    """heal(): the dialog was dismissed and the stored drag resolved again, but
    the daemon refused its release. Before round 26 the False was dropped and
    the heal went on to patch and save the skill as if the drag had landed."""
    calls = []

    async def model_repair(self, step, index, **kw):
        calls.append(kw)
        if len(calls) == 1:
            trace = SimpleNamespace(action=DRAG, observation=OBS, target=Target(10, 20))
            return trace, "caution", True, {("AXWindow", "AXDialog", "Alert")}
        raise Repaired

    async def verify_dismissal(self, step, index, unexpected, recovery, error):
        return recovery

    async def live_target(self, step, allowed):
        return Target(10, 20, drop=Target(5, 20), signal="phash")

    async def halo(state):
        return None

    monkeypatch.setattr(SkillExecutor, "model_repair", model_repair)
    monkeypatch.setattr(SkillExecutor, "verify_dismissal", verify_dismissal)
    monkeypatch.setattr(SkillExecutor, "live_target", live_target)
    monkeypatch.setattr(SkillExecutor, "recovery", staticmethod(lambda trace, risk, blockers: None))
    monkeypatch.setattr(SkillExecutor, "in_the_way", lambda self, obs, key: set())
    monkeypatch.setattr(SkillExecutor, "dispatch", refuse("DROP_REFUSED"))
    monkeypatch.setattr(skill_executor, "move_for", lambda step, target, obs, index, **kw: move())
    monkeypatch.setattr(skill_executor, "preceding_field", lambda *a, **kw: None)
    from handiwork_core import runner

    monkeypatch.setattr(runner, "log_event", lambda name, **kw: None)
    ex = executor()
    ex.run.session = SimpleNamespace(halo=halo)
    ex.run.limit = lambda: None
    with pytest.raises(Repaired):
        asyncio.run(ex.heal(DRAG, dict(DRAG), 12, may_dismiss=True))
    # The one repair cannot dismiss again; its own refusal would raise (source "healed").
    assert calls[1] == dict(may_dismiss=False)
    assert ex.failures["s12"] == dict(method="release", reason="DROP_REFUSED")


def calls_of_execute_move():
    tree = ast.parse(inspect.getsource(skill_executor))
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "execute_move"
        ):
            await_node = parents[node]
            yield node, parents[await_node]


def test_every_caller_handles_or_raises():
    """The audit as a check: a caller that asks for False must use the result;
    a caller that ignores the result must not ask for it."""
    seen = 0
    for call, holder in calls_of_execute_move():
        seen += 1
        keywords = {k.arg: k.value for k in call.keywords}
        recovers = (
            isinstance(keywords.get("recover_refusal"), ast.Constant) and keywords["recover_refusal"].value
        )
        retries = "retry_target" in keywords
        ignored = isinstance(holder, ast.Expr)
        if recovers or retries:
            assert not ignored, f"line {call.lineno}: False dropped"
        if ignored:
            assert not recovers and not retries, f"line {call.lineno}"
    assert seen >= 6
