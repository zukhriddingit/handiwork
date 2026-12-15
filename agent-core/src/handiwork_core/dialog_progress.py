"""One advisory and one reconsideration for a live planner stuck in a dialog."""

from dataclasses import dataclass

from handiwork_core.compiler.skill_executor import dialog_owner, dialog_owners, keyboard_dismissal_fits
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.hybrid_grounder import (
    KEY_FIELDS,
    complete_tree,
    element_at,
    holds_point,
    label_text,
    model_target,
    nodes,
    parent_chain,
    return_in_destructive_dialog,
    risk_for,
)

DIALOG_ACTION_LIMIT = 6


@dataclass
class Visit:
    owner: tuple
    count: int = 0
    protected: bool = False
    warned: bool = False
    held: bool = False

    def warning(self):
        if self.warned or self.count < DIALOG_ACTION_LIMIT:
            return None
        self.warned = True
        role, subrole, title = self.owner[:3]
        name = " ".join((title or subrole or role).split())[:80]
        return (
            f"You have taken {self.count} actions inside the {name} dialog without leaving it. "
            "Your plan may rest on a wrong assumption about the app's state. Cancel this dialog "
            "(its Cancel button or Escape) and look at the app again before continuing."
        )

    def needs_hold(self, answer, obs):
        if self.held or self.count < 2 * DIALOG_ACTION_LIMIT:
            return False
        self.held = True
        return not self.safe_exit(answer, obs)

    def safe_exit(self, answer, obs):
        """A dismissal claim or a button behind the dialog cannot authorize the click."""
        if answer.get("done"):
            return False
        action = answer.get("action")
        if not action:
            return True  # The ordinary wait path takes a fresh look.
        if answer.get("modifiers") or risk_for(answer) == "destructive":
            return False
        if action == "hotkey":
            return (answer.get("key") or "").casefold() in {"esc", "escape"}
        if action != "click":
            return False
        try:
            target = model_target(answer, obs)
        except CoreError:
            return False
        button = element_at(obs, target.x, target.y)
        if not button or button is not target.node or button["role"] != "AXButton":
            return False
        parents = {n.get("idx"): n for n in nodes(obs)}
        return (
            (label_text(button).casefold() in {"cancel", "close"} or button.get("subrole") == "AXCloseButton")
            and risk_for(answer, button) != "destructive"
            and any(dialog_owner(p) == self.owner for p in parent_chain(button, parents))
        )


class DialogProgress:
    def __init__(self):
        self.visits = {}
        self.title = None

    def observe(self, obs):
        """Forget closed owners even on a wait or a new look without an action."""
        if not complete_tree(obs):
            return None
        owners = dialog_owners(obs)
        self.visits = {owner: self.visits.get(owner) or Visit(owner) for owner in owners}
        if self.title != obs.get("window_title"):
            self.title = obs.get("window_title")
            for visit in self.visits.values():
                visit.count = 0
        if len(owners) != 1:
            return None  # Do not suggest Escape for a stack of dialogs.
        visit = next(iter(self.visits.values()))
        if visit.protected or visit.count < DIALOG_ACTION_LIMIT:
            return None
        if not keyboard_dismissal_fits(obs, {visit.owner[:3]}):
            return None
        if return_in_destructive_dialog(None, obs):
            return None
        parents = {n.get("idx"): n for n in nodes(obs)}
        if any(
            n["role"] in KEY_FIELDS
            and (n.get("value") or n["role"] == "AXSecureTextField")
            and any(dialog_owner(p) == visit.owner for p in parent_chain(n, parents))
            for n in nodes(obs)
        ):
            return None
        return visit

    def executed(self, before, step, after, *, target=None, typed_key=False):
        """Count only dispatched actions in a continuing visit, never the opener."""
        # An edit during a partial read still protects the dialog.
        staying = self.visits.keys() & (dialog_owners(after) if complete_tree(after) else self.visits.keys())
        if not staying:
            return
        if target and target.x is not None:
            # A notice can remain open while the planner works elsewhere. An AX
            # owner is stronger evidence than geometry, especially in a sheet.
            parents = {n.get("idx"): n for n in nodes(before)}
            if target.node:
                chain = [target.node, *parent_chain(target.node, parents)]
                staying &= {dialog_owner(n) for n in chain}
            else:
                staying = {
                    owner for owner in staying if owner[4] and holds_point(dict(owner[4]), target.x, target.y)
                }
        paste = (step.get("key") or "").casefold() == "v" and any(
            m.casefold() in {"cmd", "command"} for m in step.get("modifiers") or []
        )
        for owner in staying:
            visit = self.visits[owner]
            # Successful text entry protects even fields whose AX value is redacted or late.
            if step["action"] == "type" or typed_key or paste:
                visit.protected = True
            elif before.get("window_title") == after.get("window_title") and len(self.visits) == 1:
                visit.count += 1
