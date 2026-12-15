"""Round 29, G7 (Gemini r28 nit 2): a repaired revealed drag whose reveal never ran is counted,
not stored."""

from test_weekly_25 import Refusing, archive, replay_looks, stored  # noqa: F401

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace
from handiwork_core.compiler.skill_executor import SkillExecutor
from handiwork_core.grounding.hybrid_grounder import Target, global_point


def test_repair_without_reveal_evidence_is_not_persisted(client, observation, archive, monkeypatch):  # noqa: F811
    """hw-weekly-25's s13 (a non-direct revealed drag) where replay never revealed the handle (a
    dialog up before the drag skips `revealed_target`, so no evidence is stashed). The heal
    dismisses the dialog, the target is still not found, and the model repairs the drag. It runs
    at the rim point that `test_heal_persists_only_a_point_that_holds` stores when the reveal ran;
    here nothing can verify it. Round 28 stored it."""
    skill, ctx = stored(client, archive["revisions"][0])
    direct = (ctx.get("ring_corrections", {}).get("s13") or {}).get("direct")
    assert "s13" in ctx["hover_reveals"] and not direct

    real = SkillExecutor.revealed_target

    async def no_reveal(self, step, expected, allowed, index, **kw):
        if step["step_id"] == "s13":
            return None
        return await real(self, step, expected, allowed, index, **kw)

    async def repair(self, step, index, may_dismiss=True, **kw):
        if may_dismiss:
            # The dialog over the drag is dismissed first (its click is not the daemon's here).
            close = dict(step_id=step["step_id"], action="click", label="Close")
            return Trace(close, self.run.obs, Target()), "safe", True, {"dialog"}
        x, y = global_point(self.run.obs["window_frame"], 0.3141, 0.7356)
        daemon.stage += 1
        target = Target(x, y, drop=Target(x - 11.1616, y - 1.2258))
        return Trace(step, self.run.obs, target), "caution", False, None

    async def dismissed(self, step, index, blockers, recovery, error, **kw):
        return recovery

    live = SkillExecutor.live_target

    async def still_missing(self, step, allowed):
        return None if step["step_id"] == "s13" else await live(self, step, allowed)

    events = []
    monkeypatch.setattr(SkillExecutor, "verify_dismissal", dismissed)
    monkeypatch.setattr(SkillExecutor, "live_target", still_missing)
    monkeypatch.setattr(SkillExecutor, "revealed_target", no_reveal)
    monkeypatch.setattr(SkillExecutor, "model_repair", repair)
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    daemon = Refusing(observation, replay_looks(archive, moved=True), skill["steps"])
    result = daemon.play(client, "IRIS", skill_id=skill["skill_id"])
    assert result["telemetry"]["heals"] == 1
    assert [(kw["step_id"], kw["reason"]) for name, kw in events if name == "heal_not_persisted"] == [
        ("s13", "reveal_unverified")
    ]
    saved, _, _ = client.portal.call(client.app.state.service.store.lookup, skill["bundle_id"], "weekly")
    assert saved["version"] == skill["version"] and saved["steps"] == skill["steps"]


def test_dialog_that_clears_before_the_repair_is_still_unverified(client, observation, archive, monkeypatch):  # noqa: F811
    """Gemini r29 nit 2: a dialog up before s13 kept replay from revealing the handle, then cleared
    by itself before the repair's own look, so nothing was dismissed. Round 29 keyed the guard on
    the dismissal and stored that unverified repair; the skipped reveal is tracked now."""
    skill, ctx = stored(client, archive["revisions"][0])
    assert "s13" in ctx["hover_reveals"]
    dialog = ("AXWindow", "AXDialog", "Export")
    up = {"s13": True}
    shown = SkillExecutor.dialogs_shown

    def dialogs_shown(self, obs):
        found = shown(self, obs)
        return found | {dialog} if up["s13"] and self.run.result["steps"][-1:] and any(
            row["step_id"] == "s12" for row in self.run.result["steps"]
        ) else found

    async def wait(self, step):
        return False

    async def repair(self, step, index, may_dismiss=True, **kw):
        up["s13"] = False  # gone before the repair looked: no dismissal
        x, y = global_point(self.run.obs["window_frame"], 0.3141, 0.7356)
        daemon.stage += 1
        target = Target(x, y, drop=Target(x - 11.1616, y - 1.2258))
        return Trace(step, self.run.obs, target), "caution", False, None

    events = []
    revealed = []
    real = SkillExecutor.revealed_target

    async def counted(self, step, *args, **kw):
        revealed.append(step["step_id"])
        return await real(self, step, *args, **kw)

    monkeypatch.setattr(SkillExecutor, "dialogs_shown", dialogs_shown)
    monkeypatch.setattr(SkillExecutor, "wait_for_transient", wait)
    monkeypatch.setattr(SkillExecutor, "revealed_target", counted)
    monkeypatch.setattr(SkillExecutor, "model_repair", repair)
    monkeypatch.setattr(runner, "log_event", lambda name, **kw: events.append((name, kw)))
    daemon = Refusing(observation, replay_looks(archive, moved=True), skill["steps"])
    result = daemon.play(client, "IRIS", skill_id=skill["skill_id"])
    assert "s13" not in revealed  # replay skipped the reveal
    assert result["telemetry"]["heals"] == 1
    assert [(kw["step_id"], kw["reason"]) for name, kw in events if name == "heal_not_persisted"] == [
        ("s13", "reveal_unverified")
    ]
    saved, _, _ = client.portal.call(client.app.state.service.store.lookup, skill["bundle_id"], "weekly")
    assert saved["version"] == skill["version"] and saved["steps"] == skill["steps"]
