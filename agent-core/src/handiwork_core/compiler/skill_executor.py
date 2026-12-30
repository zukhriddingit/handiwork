"""Deterministic target resolution. A missing target is distinct from a targetless key action."""

import asyncio
import math
import os
import re
import time
import uuid
from collections import Counter
from copy import copy, deepcopy
from itertools import pairwise

import imagehash
import numpy as np
from PIL import ImageChops

from handiwork_core.compiler.skill_compiler import (
    DRAG_SIGNALS,
    LOOK_KEYS,
    REPLAY_GRIP_TOLERANCE_PT,
    SCROLL_CONTAINERS,
    SINGLE_LINE_INPUTS,
    TEXT_INPUTS,
    TOGGLES,
    SelectedField,
    Trace,
    ancestor_ids,
    beside_toggle,
    bind_label,
    bind_text,
    clipped_at,
    contains,
    coordinate_control,
    drag_signals,
    edge_anchor_matches,
    field_ancestry,
    field_boundary,
    field_owner_names,
    generic_arrow,
    hover_signals,
    in_web_area,
    inside,
    label_bindings,
    label_boundary,
    label_words,
    learn_frame,
    learn_row,
    local_icon,
    named_owners,
    offset_point,
    preceding_field,
    prior_drag,
    relative_frame,
    row_region,
    same_look,
    screen_state,
    scroll_groups,
    selector_for,
    signals,
    text_area_word,
    text_offset,
    toggle_name,
    toggle_state,
    weak_selector,
    window_scope,
    word_evidence,
)
from handiwork_core.compiler.skill_schema import ordered_steps
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.drag_effect import effect_mismatch, effect_verdict
from handiwork_core.grounding.drag_landing import measure_landing
from handiwork_core.grounding.gesture_structure import (
    fits_ring,
    inside_corner,
    landed_ring,
    landed_ring_aim,
    landed_ring_seeds,
    learn_edge,
    locate_edge,
    locate_item_point,
    matching_edge,
    new_ring,
    regrip_landing,
    ring_at,
    ring_context_matches,
    snapped_target,
    verified_regrip,
)
from handiwork_core.grounding.hover_reveal import hover_reveal
from handiwork_core.grounding.hybrid_grounder import (
    CONSENT_ACCEPT,
    DELETE_KEYS,
    DIALOG_CONTROLS,
    INTERACTIVE,
    POINTER,
    Target,
    accepts,
    ancestors,
    anchor,
    ax_target,
    center,
    collapsed_row,
    complete_tree,
    consent_prompt,
    decode_image,
    descendants,
    dialogs,
    drag_hit,
    drag_visible,
    element_at,
    field_replacement,
    fractions,
    global_point,
    holds_point,
    label_of,
    model_target,
    move_for,
    nodes,
    option_focus,
    owned_spin_box_field,
    padded_flat,
    parent_chain,
    pixels,
    presses_return,
    require_tree,
    risk_for,
    safe_press_point,
    selector_candidates,
    selects_all,
    spin_box_owner_matches,
    stable_identifier,
    table,
    visible_nodes,
    visible_point,
    window,
)
from handiwork_core.grounding.list_rows import another_row, in_row, named_rows, without_copies
from handiwork_core.memory.episodic_store import stamp
from handiwork_core.observation import WEB_APPS, normalized


def match_ax(selector, obs):
    if not complete_tree(obs):
        return None
    group = selector_candidates(selector, obs)
    if not group:
        return None
    if len(group) > 1 and selector.get("index") is None:
        return None
    index = selector.get("index") or 0
    return group[index] if index < len(group) else None


def named_field(selector, ancestry, obs):
    """The live field that a learned stable identifier names, or None.

    It is the only element in a whole tree (not a cut one, which may leave out a twin) with that
    identifier, counted before any narrowing by name (`selector_candidates` once left one of
    two). It has the learned role, subrole, title and description, each exactly as learned, none
    included: a Billing address field that reused the Shipping address field's identifier is
    another field. It sits inside the learned ancestors, under the learned stable ancestor
    identifiers (`ancestry`): an editor reused for Shipping and Billing differs only there.
    (Codex, fifth to eighth rounds.)"""
    stored = stable_identifier(selector.get("identifier"))
    if not stored or (obs.get("ax_tree_json") or {}).get("truncated"):
        return None
    # Every carrier of the identifier is counted, added or walked, before the flag is checked
    # (Codex, round 26: filtering first hid a walked and an added Name that shared it).
    same = [n for n in nodes(obs) if n.get("identifier") == stored]
    if len(same) != 1 or bool(same[0].get("focus_added")) != bool(selector.get("focus_added")) or any(
        (same[0].get(key) or None) != selector.get(key) for key in ("role", "subrole", "title", "description")
    ):
        return None
    chain = ancestors(same[0], obs)
    for key, part in (("ancestor_roles", "role"), ("ancestor_titles", "title")):
        stored = selector.get(key)
        if stored is not None and [p.get(part) for p in chain][: len(stored)] != stored:
            return None
    return same[0] if ancestor_ids(same[0], obs) == ancestry else None


def search_field(selector, ancestry, obs):
    """The live search field a learned one with no stable identifier is (`search_fields`), or
    None: the selector's only match in a whole tree (Fable review: with no name, a twin is told
    apart only by its index), still with no stable identifier, with the learned role, subrole,
    title and description each exactly as learned, inside the learned ancestors and under the
    learned stable ancestor identifiers, as for a named field."""
    if (obs.get("ax_tree_json") or {}).get("truncated"):
        return None
    group = selector_candidates(selector, obs)
    field = group[0] if len(group) == 1 else None
    if field is None or stable_identifier(field.get("identifier")) or any(
        (field.get(key) or None) != selector.get(key) for key in ("role", "subrole", "title", "description")
    ):
        return None
    chain = ancestors(field, obs)
    for key, part in (("ancestor_roles", "role"), ("ancestor_titles", "title")):
        stored = selector.get(key)
        if stored is not None and [p.get(part) for p in chain][: len(stored)] != stored:
            return None
    return field if ancestor_ids(field, obs) == ancestry else None


ELEMENT_KEYS = ("identifier", "role", "subrole", "title", "description")


def same_element(node, other):
    """The same element by what AX says it is, wherever it is now."""
    return node is not None and other is not None and all(node.get(k) == other.get(k) for k in ELEMENT_KEYS)


def final_press_matches(point, obs, expected, hit):
    """Authorize the effective hit, including a newly revealed or displaced endpoint."""
    if not safe_press_point(point, obs):
        return False
    if point.node and not same_element(point.node, hit):
        return False
    return (expected is None and hit is None) or same_element(expected, hit)


def structural_target(context, step, allowed):
    """A press found on the window image by the item or edge it belongs to (round 28, D3)."""
    key = step.get("step_id")
    return bool(
        "relative_xy" in allowed and not step.get("ax_selector")
        and (key in context.get("item_points", {}) or key in context.get("media_edges", {}))
    )


def rebind_after_dialog(answer, before, now):
    """Removing a dialog can renumber AX marks. Never reinterpret a stale mark as a different button."""
    if not same_look(before, now) or before.get("page_origin") != now.get("page_origin"):
        raise CoreError("FOCUS_CHANGED")
    for field in ("ax_id", "to_ax_id"):
        if answer.get(field) is None:
            continue
        old = table(before).get(answer[field])
        matches = [
            mark for mark, node in table(now).items()
            if same_element(old, node) and old.get("frame") == node.get("frame")
        ]
        if len(matches) != 1:
            raise CoreError("HEAL_TARGET_MISSING")
        answer = answer | {field: matches[0]}
    return answer


def folded_field_openers(selector, ancestry, obs):
    """The buttons a narrower layout may have folded a learned named field into.

    chrome-focus-42c, Chrome Settings in the moved (760 pt wide) window: the search box the step
    was learned on was gone, and in its place, in the same toolbar, was a button named "Search
    settings" that opens it. Such a button is numbered for the model, carries exactly the field's
    learned name, and sits where the field was: its stable ancestor identifiers are the field's
    own (`ancestry`), or those without the nearest one, the field's own wrapper. A same-named
    button elsewhere in the toolbar is not taken for it (Codex, tenth round). Only while
    the field itself, by its identifier, is nowhere in a whole tree: a field that is there but has
    no focus is never clicked (Codex's reviews of full-haiku-42's fix)."""
    stored = stable_identifier(selector.get("identifier"))
    name = (selector.get("title") or selector.get("description") or "").strip().casefold()
    if not stored or not name or (obs.get("ax_tree_json") or {}).get("truncated"):
        return []
    if any(n.get("identifier") == stored for n in nodes(obs)):
        return []
    found = []
    for n in table(obs, reveal=True).values():
        ids = ancestor_ids(n, obs)
        if (
            n["role"] == "AXButton"
            and not n.get("hidden")
            and (accessible_name(n) or "").strip().casefold() == name
            and ids
            and ids in (ancestry, ancestry[1:])
        ):
            found.append(n)
    return found


def flat_anchor(step):
    """The stored picture anchor is a flat patch (one color), which every other flat patch matches.

    full-haiku-38, canvas, moved: the anchor was the inside of the blue rectangle, hash
    "8000000000000000", and it "matched" blank canvas, where the replay clicked.
    """
    try:
        reference = imagehash.hex_to_hash(step.get("visual_anchor_phash") or "")
    except (TypeError, ValueError):
        return False
    return reference.hash.size == 64 and int(reference.hash.sum()) < MIN_ANCHOR_BITS


def match_anchor(step, obs, expected, diagnostic=None):
    image = decode_image(obs.get("window_b64"))
    if image is None:
        return None
    if flat_anchor(step):
        return None
    try:
        reference = imagehash.hex_to_hash(step["visual_anchor_phash"])
    except (TypeError, ValueError):
        return None
    frame = window(obs)
    px, py = pixels(frame, image.size, *expected)
    positions = {(px, py)}
    for n in table(obs).values():
        point = pixels(frame, image.size, *center(n["frame"]))
        if max(abs(point[0] - px), abs(point[1] - py)) <= 256:
            positions.add(point)
    for dx in (-32, -16, 0, 16, 32):
        for dy in (-32, -16, 0, 16, 32):
            positions.add((px + dx, py + dy))
    best = None
    # A sparse anchor (a single edge or rule sets 3 to 5 bits) is a few bits from a flat patch, so
    # it must match closely; and a flat patch is never a match (Codex, second review).
    limit = 2 if int(reference.hash.sum()) < SPARSE_ANCHOR_BITS else 6
    if diagnostic is not None:
        diagnostic.update(method="phash", reason="anchor_not_matched", threshold=limit)
    for x, y in sorted(positions, key=lambda p: ((p[0] - px) ** 2 + (p[1] - py) ** 2, p)):
        if not (0 <= x < image.width and 0 <= y < image.height):
            continue
        if reference.hash.size != 64:
            return None
        candidate = imagehash.hex_to_hash(anchor(image, x, y))
        if int(candidate.hash.sum()) < MIN_ANCHOR_BITS or padded_flat(image, x, y):
            continue
        distance = reference - candidate
        if diagnostic is not None and distance < diagnostic.get("distance", 65):
            diagnostic["distance"] = int(distance)
        if distance <= limit and (best is None or distance < best[0]):
            best = (distance, x, y)
            if distance == 0:
                break
    if best:
        return Target(*global_point(frame, best[1] / image.width, best[2] / image.height), signal="phash")
    return None


PIXEL_NOISE = 24  # gray levels: JPEG noise below this is not a change
HOVER_HEAL_RADIUS_PT = 16


def pixels_changed(before, after):
    """Whether two window images differ, or cannot be compared (then assume they do)."""
    start, end = before.get("window_b64"), after.get("window_b64")
    first = decode_image(start)
    if first is None:
        return True
    if start == end:
        return False  # The identical bytes are known to decode successfully.
    second = decode_image(end)
    if second is None or first.size != second.size:
        return True
    # decode_image returns RGB. Reduce over all three channels at once so an
    # equal-brightness color change still counts, without splitting the image.
    return bool(np.asarray(ImageChops.difference(first, second)).max() > PIXEL_NOISE)


def resolve(step, obs, signals):
    start = resolve_point(step, obs, signals)
    if not start or step["action"] != "drag":
        return start
    if start.signal == "ax" and (grip := step.get("grip_offset")):
        start.x += grip["dx"]
        start.y += grip["dy"]
        if not inside(start.bbox, start.x, start.y):
            return None
    if offset := step.get("to_offset"):
        x, y = start.x + offset["dx"], start.y + offset["dy"]
        start.drop = Target(x, y, drag_hit(obs, x, y), start.signal)
    else:
        end = {k.removeprefix("to_"): v for k, v in step.items() if k.startswith("to_")}
        start.drop = resolve_point(end | {"action": "drag"}, obs, signals)
        if start.drop and start.drop.signal == "ax" and (offset := step.get("drop_offset")):
            start.drop.x += offset["dx"]
            start.drop.y += offset["dy"]
            if not inside(start.drop.bbox, start.drop.x, start.drop.y):
                return None
    return start if drag_visible(start, obs) else None


def resolve_point(step, obs, signals):
    if step["action"] not in POINTER:
        return Target()
    relative = step.get("relative_window_xy")
    if "ax" in signals and (node := match_ax(step.get("ax_selector"), obs)):
        if (
            step["action"] in {"click", "double_click", "right_click"}
            and node["role"] in BUTTONS and weak_selector(step["ax_selector"])
        ):
            if relative and obs.get("window_frame"):
                if not inside(node["frame"], *global_point(window(obs), *relative)):
                    return None
            elif len(selector_candidates(step["ax_selector"], obs)) != 1:
                return None
        if step["action"] == "scroll" and relative is not None and obs.get("window_frame"):
            # A scroll's selector is the list it scrolls; scroll where the learning run did when
            # that point is still inside the list.
            point = global_point(window(obs), *relative)
            if inside(node["frame"], *point):
                return ax_target(node, obs, "scroll", point)
        return ax_target(node, obs, step["action"])
    if relative is not None and obs.get("window_frame"):
        point = global_point(window(obs), *relative)
        if "phash" in signals and step.get("visual_anchor_phash"):
            if target := match_anchor(step, obs, point):
                return target
        if "relative_xy" in signals:
            return Target(*point, signal="relative_xy")
    return None


def keyboard_dismissal_fits(obs, blockers, expected=None):
    """A saved key dismisses exactly these blockers: no other dialog joined them, none replaced
    them, and no two shown dialogs look alike (the key would reach one of them; Codex)."""
    if not complete_tree(obs):
        return False

    def blocking(n):
        kind = f"{n.get('role') or ''}{n.get('subrole') or ''}".lower()
        return any(k in kind for k in ("sheet", "dialog", "alert"))

    shown = [(n["role"], n.get("subrole"), n.get("title")) for n in nodes(obs) if blocking(n)]
    return len(shown) == len(set(shown)) and set(shown) - (expected or set()) == blockers


def dialog_owner(node):
    kind = (node["role"] + (node.get("subrole") or "")).lower()
    if any(word in kind for word in ("sheet", "dialog", "alert")):
        return (
            node["role"], node.get("subrole"), node.get("title"), node.get("identifier"),
            tuple(sorted((node.get("frame") or {}).items())),
        )
    return None


def dialog_owners(obs):
    """The sheets, dialogs and alerts on screen, told apart by identifier and frame as well:
    two untitled sheets (Export Options, Import Options) share role and title."""
    return {owner for n in nodes(obs) if (owner := dialog_owner(n))}


BUTTONS = {"AXButton", "AXPopUpButton", "AXMenuButton"}


def passive_notice(dialog, tree, parents):
    """A message may offer a way to close it, but no choice or input."""
    for node in descendants(dialog, tree, parents):
        if node.get("enabled") is False or node.get("hidden"):
            continue
        role = node["role"]
        if role == "AXButton" and risk_for({"action": "click"}, node) == "safe":
            if node.get("subrole") == "AXCloseButton" or re.fullmatch(
                r"(close|dismiss)( (notice|notification|alert|banner|dialog))?", label_of(node).strip(), re.I
            ):
                continue
        if role in DIALOG_CONTROLS or node.get("actions"):
            return False
    return True


def selector_page(selector):
    if "page" in selector:
        return selector["page"]
    roles = selector.get("ancestor_roles") or []
    if "AXWebArea" in roles:
        return True
    if any(role in {"AXWindow", "AXApplication", "AXMenuBar"} for role in roles):
        return False  # The stored chain reaches the root without entering a page.
    return None


def control_kinds(role):
    for kinds in (TEXT_INPUTS, BUTTONS, TOGGLES):
        if role in kinds:
            return kinds
    return {role}


def compatible_target(selector, hit, obs):
    if not hit:
        return False
    role = selector["role"]
    kinds = control_kinds(role)
    if hit["role"] not in kinds:
        return False
    side = selector_page(selector)
    if side is None:
        return True
    parents = {n["idx"]: n for n in nodes(obs) if "idx" in n}
    return in_web_area(hit, parents) == side


def accessible_name(node):
    return (node.get("title") or node.get("description") or "").strip()


def same_name(selector, node):
    """The two carry one accessible name, case, spacing and a trailing colon or asterisk aside."""
    def norm(text):
        return " ".join(text.casefold().rstrip(":* ").split())

    return norm(accessible_name(selector)) == norm(accessible_name(node))


def name_contains(left, right, role):
    if role in TOGGLES:
        left, right = toggle_name(left), toggle_name(right)
    else:
        left, right = (re.findall(r"\w+", text.casefold()) for text in (left, right))
        if role in TEXT_INPUTS:
            for words in (left, right):
                if len(words) > 1 and words[-1] == "field":
                    words.pop()
    if not left or not right:
        return False
    if left == right:
        return True
    short, long = sorted((left, right), key=len)
    return len(" ".join(short)) >= 3 and any(
        long[i : i + len(short)] == short for i in range(len(long) - len(short) + 1)
    )


def field_identity(selector, hit):
    if selector["role"] not in TEXT_INPUTS:
        return True
    expected, actual = accessible_name(selector), accessible_name(hit)
    if not expected and stable_identifier(selector.get("identifier")):
        # With no stored name the identifier is the field's identity: a named field with another
        # identifier is another field (Codex, third review: Description for Project Name). A
        # generated Qt Quick identifier is no identity: a nameless field there has none.
        return selector["identifier"] == hit.get("identifier")
    if not actual:
        return False
    return not expected or name_contains(actual, expected, selector["role"])


def button_identity(selector, hit):
    """A look-alike button with another name is another command: VS Code's empty editor rotates
    its shortcuts in one place. A rename that keeps the stored words, like Save changes to Save,
    still passes."""
    if selector["role"] not in BUTTONS:
        return True
    expected, actual = accessible_name(selector), accessible_name(hit)
    return not expected or not actual or name_contains(actual, expected, hit["role"])


# A learned click on page text, a canvas or a text area hit no control, so it has no selector.
CONTROL_ROLES = (
    INTERACTIVE | TEXT_INPUTS | TOGGLES | BUTTONS
    | {"AXLink", "AXTab", "AXSlider", "AXComboBox", "AXDockItem", "AXIncrementor"}
) - {"AXTextArea"}
CONTENT_ROLES = {"AXImage", "AXStaticText"}
# A repair may answer double_click where the skill clicks (or the reverse); the stored action runs.
CLICK_KINDS = {"click", "double_click"}


def static_text(node):
    value = node.get("value")
    return (node.get("title") or node.get("description") or (value if isinstance(value, str) else "")).strip()


ROW_HEIGHT = 40  # points: one list row, not the list
SELECTOR_WAIT_S = 1.0  # seconds a replay rereads the tree for a missing selector
DIALOG_WAIT_S = 3.0  # the same, while a dialog the step was learned in is not in the tree yet
TRANSIENT_BLOCKER_WAIT_S = 6.0
BLOCKER_POLL_S = 0.25  # Run.settle_tree cadence
FOCUS_WAIT_S = 3.0  # seconds a replay waits for a named field to take focus by itself
# After a typing step, the next step's target can be what the typing brought up: Chrome listed the
# setting its search box was given 1.7 to 2.0 s after the keys (chrome-focus-42f).
TYPED_RESULT_WAIT_S = 4.0
MIN_ANCHOR_BITS = 2  # a flat patch sets 1 of its 64 hash bits; a single edge or rule sets 3 to 5
SPARSE_ANCHOR_BITS = 8  # below this an anchor matches only within 2 bits (a patch with texture sets ~32)


# Apps whose page retitles its window while it loads: a wait there is not held to the title.
RETITLED = WEB_APPS | {"com.apple.Safari"}


def scope_keys(obs):
    """A wait is held to the app, the window frame and, outside apps whose page retitles its window,
    the title (Codex, round 27: two documents with one frame and different titles)."""
    # The daemon's window number tells two windows apart wherever titles and frames agree (Codex,
    # round 28: two maximized Chrome windows, "Issue A" and "Issue B").
    if obs.get("bundle_id") in RETITLED:
        return ("bundle_id", "window_frame", "window_number")
    return ("bundle_id", "window_title", "window_frame", "window_number")


def owners_kept(selector, field, obs, learned=None, ancestry=None):
    """The live field sits under the named owners the step was learned under (Codex, round 28: with
    only Billing's Name on screen, a step learned in Shipping selected all in it and typed). Unnamed
    wrappers may come and go; a step learned under none is held to none. `learned` is the whole
    chain recorded at compile time (`field_owner_names`), the section beyond five wrappers included
    (Codex, round 29); without it, the selector's five ancestors. `ancestry`, the owners' stable
    identifiers recorded with it (`field_ancestry`), must match too: unnamed groups identified as
    shipping-address and billing-address (Codex, round 30)."""
    if ancestry is not None and field_ancestry(field, obs) != ancestry:
        return False
    if learned is not None:
        return field_owner_names(field, obs) == learned
    stored = named_owners(selector.get("ancestor_roles") or [], selector.get("ancestor_titles") or [])
    if not stored:
        return True
    chain = ancestors(field, obs)
    return named_owners([p["role"] for p in chain], [p.get("title") for p in chain]) == stored


def covering(obs, x, y):
    """The visible nodes the point is on, where their own scroll areas show it."""
    by_index = {n.get("idx"): n for n in nodes(obs)}
    return [n for n in visible_nodes(obs) if inside(n["frame"], x, y) and not clipped_at(n, x, y, by_index)]


def reads_label(obs, x, y, label):
    """The point is on the one visible text that reads exactly the stored label (or on that
    text's row), or on the one row whose own texts do (`label_texts`), and the screen shows it
    there (`shows_at`).

    A VS Code palette row is a pressable group with no name, so the learning run's click on
    "Sort Lines Ascending" has no control to bind. Its text is the evidence that remains. A link
    or button whose own text reads the label is a control, not that text (Fable review: "Sign in"
    inside the link "Sign in with Google").
    """
    texts = label_texts(obs, x, y, label)
    return bool(texts) and shows_at(texts, obs, x, y)


def shows_at(texts, obs, x, y):
    """At the point the screen shows these texts' own row:
    - the point is inside every scroll area around them (Codex: a matching row scrolled wholly out
      of its list's view);
    - no control holds the texts (a link or button whose own text it is);
    - no control or pressable element is drawn above them at the point (Codex: an accessory group
      or image on the row). What is above is a later branch of the tree than the text fragment at
      the point, or than the row's first fragment when the point is on the row's padding (Codex,
      round 27). fix47-check-3, VS Code sort lines, moved: the editor's tab bar, earlier in the
      tree, lies under the command palette's row; its groups take AXPress and its tabs are
      controls."""
    by_index = {n.get("idx"): n for n in nodes(obs)}
    chain = set()
    for text in texts:
        if clipped_at(text, x, y, by_index):
            return False
        chain.add(id(text))
        chain.update(id(p) for p in parent_chain(text, by_index))
    at = [t.get("idx", -1) for t in texts if inside(t["frame"], x, y)]
    base = max(at) if at else min(t.get("idx", -1) for t in texts)
    for n in covering(obs, x, y):
        if id(n) in chain:
            if n["role"] in CONTROL_ROLES:
                return False  # the text is that control's own
            continue
        if n.get("idx", -1) > base and (n["role"] in CONTROL_ROLES or "AXPress" in (n.get("actions") or [])):
            return False
    return True


def label_texts(obs, x, y, label):
    """The one visible text that reads the stored label, when the point is on it or on its row (a
    row-height ancestor holding the point); else the parts of the one row whose own texts do, when
    the point is on that row (`on_parts_row`); else []. Whatever else is under the point."""
    want = (label or "").strip().casefold()
    if not want:
        return []
    exact = [
        n for n in visible_nodes(obs) if n["role"] == "AXStaticText" and static_text(n).casefold() == want
    ]
    if not exact:
        return on_parts_row(obs, x, y, want) or []
    if len(exact) != 1:
        return []
    text = exact[0]
    if inside(text["frame"], x, y):
        return [text]
    # full-haiku-32, sort lines, moved: the answer was on the row's highlight, 2.6 points above
    # its 15-point text. Accept the text's own row, never the list around several rows.
    for row in ancestors(text, obs):
        frame = row.get("frame")
        if not frame or frame["h"] > ROW_HEIGHT:
            return []
        if inside(frame, x, y):
            return [text]
    return []


def label_shown(obs, label):
    """Some visible text reads the stored label exactly, or one row's own texts do, anywhere."""
    want = (label or "").strip().casefold()
    if not want:
        return False
    if any(n["role"] == "AXStaticText" and static_text(n).casefold() == want for n in visible_nodes(obs)):
        return True
    return on_parts_row(obs, None, None, want) is not None


def on_parts_row(obs, x, y, want):
    """The parts of the one row whose own texts, in order and one space apart, read exactly the
    stored label, when the point is on that row; else None (the caller has checked there is no
    control under the point, and checks what the point shows, `shows_at`).

    full-haiku-45, VS Code quick open, moved: the learning run clicked the result row by its point
    ("target_module.py src/app/core"), so the step had no control. The row is one text of a row's
    height ("target_module.pysrc/app/corefile results") over nested groups holding its icon, its
    two parts, "file results" and an "Open to the Side" button. The innermost groups of a row's
    height whose texts with words are exactly those two parts are that row. Only those parts: a
    row for "core_legacy" is another file (Fable review). Every group read so must hold the same
    texts, or the rows are not told apart."""
    shown = visible_nodes(obs)
    visible = {id(n) for n in shown}
    kids = {}
    for n in nodes(obs):  # every node: a hidden wrapper must not cut a row's texts short (Fable)
        kids.setdefault(n.get("parent"), []).append(n)

    def worded(node, seen):
        out = []
        for child in kids.get(node.get("idx"), []):
            if child.get("idx") in seen:
                continue
            seen.add(child.get("idx"))
            if child["role"] == "AXStaticText" and re.search(r"\w", static_text(child)):
                out.append(child)
            out.extend(worded(child, seen))
        return out

    groups = {}
    for row in shown:
        if "idx" not in row or row["frame"]["h"] > ROW_HEIGHT:
            continue
        parts = worded(row, {row["idx"]})
        if any(id(p) not in visible for p in parts):
            continue  # a text the screen may not show: what the row reads is not known
        if " ".join(static_text(p) for p in parts).casefold() == want:
            groups.setdefault(tuple(p["idx"] for p in parts), []).append(row)
    if len(groups) != 1:
        return None
    ((ids, rows),) = groups.items()
    if x is not None and not any(inside(row["frame"], x, y) for row in rows):
        return None  # with no point (`label_shown`), the row anywhere
    by_index = {n.get("idx"): n for n in nodes(obs)}
    return [by_index[i] for i in ids]


def content_repair(selector, target, obs, stored_label, model_label, action, *, on_label=None):
    """Accept a repair of a click that hit no control only onto content of the same kind.

    The learning run clicked text in a page, a canvas or an editor, so there is no control
    identity to compare. The new point must also be on content (no control or link under it),
    on the same side of the page boundary, and the model must name what the step named.
    A pressable row is accepted only when the one text that reads the stored label is under it.
    `on_label` is what learning recorded (`read_labels`): True, a click on the label's own text,
    which must be at the new point; False, a click elsewhere; None, an older skill.
    """
    side = selector_page(selector)
    if selector.get("role") or side is None or not label_words(stored_label) & label_words(model_label):
        return False
    parents = {n["idx"]: n for n in nodes(obs) if "idx" in n}
    if target.signal == "ax":
        # A mark is a control's center: only a plain click into a text area places the caret. Not
        # for a step whose label the screen shows as text: that was a click on the text, a palette
        # command, not on the editor (Codex, round 29: the text-area mark for "Sort Lines Ascending").
        node = target.node
        if not (
            node and node["role"] == "AXTextArea" and action == "click" and in_web_area(node, parents) == side
        ):
            return False
        if on_label:
            return False  # learned on the label's text: never the area (Codex, round 30)
        labeled = {"title": stored_label}
        if not same_name(labeled, node) and any(
            n is not node and n["role"] == "AXTextArea" and same_name(labeled, n) for n in visible_nodes(obs)
        ):
            # Another text area bears the step's label as its own name: this one, named otherwise,
            # is another editor (Codex, round 31: Internal notes for Description).
            return False
        # Without that record, a label the screen shows as text is no area's, unless the area bears
        # that name itself (a "Description" box under its caption: Codex, round 30).
        return (
            on_label is False
            or not label_shown(obs, stored_label)
            or same_name({"title": stored_label}, node)
        )
    under = covering(obs, target.x, target.y)
    if reads_label(obs, target.x, target.y, stored_label):
        return any(n["role"] == "AXWebArea" for n in under) == side
    if on_label:
        return False  # the step's label is not at the new point (Codex, round 30)
    if label_texts(obs, target.x, target.y, stored_label):
        # The stored label's own text is at the point, but the row rule found something else in the
        # way there: a definite no, not a click on content (Codex, round 26: an image that takes
        # AXPress over the row passed this fallback).
        return False
    # fixes-haiku-34, VS Code edit JSON, moved: in screen-reader mode the editor's text area and
    # the groups around it accept AXPress. A click into a text area is still a click on content.
    area = min(
        (n for n in under if n["role"] == "AXTextArea"),
        key=lambda n: n["frame"]["w"] * n["frame"]["h"],
        default=None,
    )
    wrapping = set()
    while area is not None and area.get("idx") not in wrapping:
        wrapping.add(area.get("idx"))
        area = parents.get(area.get("parent"))
    if any(
        n.get("idx") not in wrapping
        and (
            n["role"] in CONTROL_ROLES
            or ("AXPress" in (n.get("actions") or []) and n["role"] not in CONTENT_ROLES)
        )
        for n in under
    ):
        return False
    return any(n["role"] == "AXWebArea" for n in under) == side


def labeled_control(selector, target, obs, stored_label):
    """fixes-haiku-33, Settings Dark, moved: the learned click on "Dark" had no selector (the tree
    still showed the previous pane), so the repair onto the Dark button was refused although
    that button is the one control named exactly what the step was named."""
    want = (stored_label or "").strip().casefold()
    side = selector_page(selector)
    if selector.get("role") or side is None or not want:
        return None
    node = target.node if target.signal == "ax" else element_at(obs, target.x, target.y)
    if not node or node["role"] not in CONTROL_ROLES or accessible_name(node).casefold() != want:
        return None
    same = [
        n for n in visible_nodes(obs) if n["role"] in CONTROL_ROLES and accessible_name(n).casefold() == want
    ]
    parents = {n["idx"]: n for n in nodes(obs) if "idx" in n}
    return node if same == [node] and in_web_area(node, parents) == side else None


def repair_identity(selector, hit, obs, model_label):
    if (
        not selector.get("role")
        or selector_page(selector) is None
        or not compatible_target(selector, hit, obs)
    ):
        return False
    role = selector["role"]
    # A text has no name but what it reads (a System Settings sidebar row).
    name = static_text if role == "AXStaticText" else accessible_name
    expected, actual = name(selector), name(hit)
    stored_id = stable_identifier(selector.get("identifier"))
    if role in TEXT_INPUTS and (not actual or (not expected and stored_id)):
        # A nameless stored field is its identifier, in a repair too (Codex, fourth review).
        return field_identity(selector, hit)
    if not expected or name_contains(actual, expected, role):
        return True
    if not name_contains(actual, model_label or "", role):
        return False
    # The model can name a renamed control, but cannot redirect the click to a
    # neighbor when the original is still visible on the same side.
    return not any(
        other is not hit
        and (
            (stored_id and stored_id == other.get("identifier"))
            or name_contains(name(other), expected, role)
        )
        and compatible_target(selector, other, obs)
        for other in visible_nodes(obs)
    )


def brief_node(node):
    if not node:
        return None
    return {"role": node.get("role"), "subrole": node.get("subrole"), "name": accessible_name(node),
            "identifier": node.get("identifier"), "page": node.get("page")}


RISK_ORDER = ("safe", "caution", "destructive")


def acted_risk(move):
    """The risk a dispatched move ended with: the higher of its preview's and its step's, which the
    run raises when the daemon refused it without Space (Codex: a saved repair kept "caution" for a
    Return that had needed Space)."""
    levels = [move.preview.get("risk_level"), move.step.get("risk_level")]
    return max((v for v in levels if v in RISK_ORDER), key=RISK_ORDER.index, default="caution")


def heal_rejected(run, step, answer, check, selector=None, hit=None, *, error="HEAL_ACTION_CHANGED"):
    """Record why a repair answer was refused before aborting it."""
    from handiwork_core.runner import log_event

    log_event(
        "heal_rejected",
        run_id=(getattr(run, "result", None) or {}).get("run_id"),
        step_id=step.get("step_id"),
        stored_action=step.get("action"),
        stored_label=step.get("label"),
        check=check,
        answer={k: answer.get(k) for k in ("action", "label", "ax_id", "x", "y", "dismiss")},
        selector=selector and {k: selector.get(k) for k in ("role", "subrole", "title", "description",
                                                            "identifier", "page", "ancestor_roles")},
        hit=brief_node(hit),
    )
    raise CoreError(error)


def repair_hit(target, obs, selector=None, *, allow_label=False, model_label=None):
    # A numbered answer identifies one exact node. Never reinterpret a wrong mark as
    # another control at its coordinates. A coordinate answer can hit a button's child.
    if target.signal == "ax" or (target.node and target.node["role"] in INTERACTIVE | TEXT_INPUTS | TOGGLES):
        return target.node
    hits = (n for n in visible_nodes(obs) if inside(n["frame"], target.x, target.y))
    if selector:
        hits = (n for n in hits if selector.get("role") and compatible_target(selector, n, obs))
    direct = min(hits, key=lambda n: n["frame"]["w"] * n["frame"]["h"], default=None)
    if direct or not allow_label or not selector or not selector.get("role"):
        return direct
    role = selector["role"]
    kinds = control_kinds(role)
    label_hit = coordinate_control(target, obs, kinds)
    if label_hit or role not in TOGGLES or not model_label:
        return label_hit
    # The checkbox indicator can lie just outside the accessible name's frame, with
    # no separate AXStaticText under the point. Require independent name/ID evidence.
    if any(
        n["role"] in {"AXStaticText", "AXGroup"}
        and n["frame"]["h"] <= 40
        and inside(n["frame"], target.x, target.y)
        and any(n.get(k) for k in ("title", "description", "value"))
        for n in visible_nodes(obs)
    ):
        return None  # An actual label at the point already failed the unique association above.
    matches = [
        node
        for node in visible_nodes(obs)
        if beside_toggle(target, node) and repair_identity(selector, node, obs, model_label)
    ]
    return matches[0] if len(matches) == 1 else None


MAX_REPAIR_SCROLLS = 2


MISS_SETTLE_S = 1.0  # a repair click's late effect gets this long before it counts as a miss
FRAME_SETTLE_S = 1.2  # how long a revealed control may take to stop moving (a sliding drawer)
FRAME_SETTLE_STEP_S = 0.15


def revealed_targets(obs, text, exact):
    """The controls named exactly `text` (the revealed step's target), or with `exact` False,
    those whose name or value contains it."""
    want = text.strip().casefold()

    def shown(n):
        return [str(v).strip().casefold() for v in (accessible_name(n), n.get("value")) if v]

    if exact:
        return [n for n in nodes(obs) if want in shown(n)]
    return [n for n in nodes(obs) if any(want in v for v in shown(n))]


def revealing_owners(obs, text):
    """The dialogs (by owner) around the one control named exactly `text`; none if it is not one
    control (Codex, ninth review: a permission sheet mentioning "Downloads" is not the drawer)."""
    want = text.strip().casefold()
    exact = [
        n for n in nodes(obs)
        if want in [str(v).strip().casefold() for v in (accessible_name(n), n.get("value")) if v]
    ]
    if len(exact) != 1:
        return set()
    by_idx = {n["idx"]: n for n in nodes(obs) if "idx" in n}
    owners = set()
    parent = by_idx.get(exact[0].get("parent"))
    while parent is not None:
        if any(k in (parent.get("role", "") + (parent.get("subrole") or "")).lower()
               for k in ("sheet", "dialog", "alert")):
            owners |= dialog_owners({"ax_tree_json": {"nodes": [parent]}})
        parent = by_idx.get(parent.get("parent"))
    return owners


def frames_showing(obs, text, exact):
    """The frames of the revealed step's target controls, in tree order."""
    return [n.get("frame") for n in revealed_targets(obs, text, exact)]


def unchanged(before, after):
    """The same window, tree (focus aside) and dialogs: a click left no trace in the tree. The same
    window by its number too: a second document can show the same title, tree and frame (Codex,
    round 31: a missed click retried in the other window)."""
    state = screen_state(after)
    return (
        state is not None
        and state == screen_state(before)
        and after.get("window_number") == before.get("window_number")
        and dialog_owners(after) == dialog_owners(before)  # a replacement sheet differs by owner
    )


def missed_click(target, obs):
    """What the heal prompt says about a repair click that changed nothing (full-haiku-39)."""
    x, y = fractions(window(obs), target.x, target.y)
    return (
        f"A click at x={x:.3f}, y={y:.3f} of the window (fractions from the top left) was tried "
        "for this step and changed nothing on screen: the target is not there. Find its exact "
        "position again."
    )


class MissingPostcondition(CoreError):
    """Dispatch was acknowledged, but the subsequent AX reads never showed the learned text."""


def reveal_control(node):
    if not node or node.get("hidden") or node.get("subrole") in TOGGLES | TEXT_INPUTS | {"AXLink"}:
        return False
    if node["role"] == "AXButton":
        # Chrome exposes both Main menu and Search settings as buttons with AXShowMenu.
        # Require disclosure evidence from the control itself, independent of the model's label.
        name = " ".join(filter(None, (accessible_name(node), node.get("identifier"))))
        name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name).replace("_", " ")
        return bool(re.search(r"\b(menu|sidebar|drawer|expand|disclosure|navigation|more)\b", name, re.I))
    return node["role"] in {"AXPopUpButton", "AXMenuButton", "AXMenuBarItem", "AXDisclosureTriangle"} or (
        collapsed_row(node)
    )


class ToggleStateMismatch(CoreError):
    """The clicked control did not reach its learned state."""


class FieldValueMismatch(CoreError):
    """The type was delivered, but did not produce the learned whole-field value."""


SEARCHES = re.compile(r"search|find|filter|look ?up|quer(y|ies)", re.IGNORECASE)
FIRST = re.compile(r"\b(first|top)\b(?! (search|bar|menu|left|right|nav))", re.IGNORECASE)
OPEN_FIRST = re.compile(r"\b(open|click|select|choose|pick|play|view) (the )?" + FIRST.pattern, re.IGNORECASE)


class SkillExecutor:
    """Replay a stored DAG using the run's confirmation and acknowledgment channel."""

    def __init__(self, run, skill, context, task_key):
        self.run = run
        self.skill = skill
        self.context = context
        self.edge_corrections = context.get("edge_corrections", {})
        self.corrections = context.get("drag_corrections", {}) | self.edge_corrections
        self.reveals = dict(context.get("hover_reveals", {}))
        self.regrips = {
            k: v for k, v in context.get("ring_corrections", {}).items() if "landed_x" in v
        }
        # Older compilers linked coordinate retries to a ring drag that
        # cannot supply an estimated grip. Recover the expected edge only
        # from an intervening hover and an independently anchored trim.
        steps = skill.get("steps", [])
        edges = context.get("media_edges", {})
        for i, step in enumerate(steps):
            key = step["step_id"]
            source = self.corrections.get(key)
            if i < 3 or source not in context.get("ring_grips", ()) or key in self.reveals:
                continue
            if step["action"] != "drag" or step.get("ax_selector") or not step.get("to_offset"):
                # A healed AX grip no longer depends on the old ring's
                # (unavailable) estimated grip. Resolve its own selector.
                if step.get("ax_selector"):
                    self.corrections.pop(key)
                continue
            approach, drag, hover = steps[i - 3:i]
            if drag["step_id"] != source or hover["action"] != "hover" or not hover.get("relative_window_xy"):
                continue
            proof = edges.get(approach["step_id"])
            prior = self.prior_drag(approach)
            trim = prior and edges.get(prior["step_id"])
            if (
                not proof or not proof.get("ring_size") or not trim
                or not snapped_target(proof | dict(trimmed=trim.get("head")), trim)
            ):
                continue
            self.regrips[key] = dict(
                source=source, duration=trim["head"],
                landed_x=hover["relative_window_xy"][0] * proof["frame"]["w"],
            )
            self.reveals[key] = dict(start=proof["ring_size"])
        for i, step in enumerate(steps):
            if learned := self.revealed_correction(steps, i, edges):
                self.regrips[step["step_id"]] = learned
        self.failures = {}
        self.measured_landing = None
        self.last_ring = None
        self.exposing_id = None
        self.hover_reference = None
        self.reveal_stash = {}  # step_id: the reveal evidence a heal must also satisfy
        self.reveal_skipped = set()  # step_ids whose reveal replay skipped (a dialog was up)
        # The labels as learned. Replay labels name this run's values (bind_label); reading a label
        # on screen to ground a step uses the learned one (round 29, Gemini r28 block 2).
        self.learned_labels = {s["step_id"]: s.get("label") for s in skill.get("steps", [])}
        self.task_key = task_key
        self.checkpoint_saved = False
        self.last_field = None
        self.unbound_field_clicks = set()
        self.legacy_retry_selectors = {}
        self.needs_refocus = False
        # The dialog that holds a target this replay revealed (Chrome's Settings drawer), by owner.
        self.revealed_owners = set()
        self.waited_blocker = None
        # Typing steps whose focus came by focus_named_field: after select-all, their field must
        # still be the named one reporting focus.
        self.named_focus = set()
        self.named_scope = {}  # step_id: the app and window a revealed field was opened in
        self.after_typing = False  # the step before the one being resolved typed text

    def learned_label(self, step):
        return self.learned_labels.get(step.get("step_id"), step.get("label"))

    def revealed_correction(self, steps, i, edges):
        """hw-weekly-25: an older skill whose correction gripped the mark
        revealed after a verified ring drag kept only a diff-box reveal. Qt
        leaves the clip tooltip's AX frame behind when the window moves, so
        the vanishing tooltip merged with the ring in that diff and the
        moved replays healed. Locate the handle from this episode's measured
        landing instead, within the learned box, with the regrip proof.
        """
        step = steps[i]
        key = step["step_id"]
        expected = self.reveals.get(key, {})
        if (
            i < 3 or key in self.regrips or key in self.corrections or "start" not in expected
            or "drop" in expected or key in self.context.get("ring_corrections", {})
            or step["action"] != "drag" or step.get("ax_selector") or not step.get("to_offset")
            or not step.get("relative_window_xy")
        ):
            return None
        approach, drag, hover = steps[i - 3:i]
        if (
            drag["step_id"] not in self.context.get("ring_grips", ()) or drag["action"] != "drag"
            or hover["action"] != "hover" or not hover.get("relative_window_xy")
            or step.get("depends_on") != [hover["step_id"]] or hover.get("depends_on") != [drag["step_id"]]
        ):
            return None
        proof = edges.get(approach["step_id"])
        prior = self.prior_drag(approach)
        trim = prior and edges.get(prior["step_id"])
        if (
            not proof or not proof.get("ring_size") or proof.get("top") is None or not trim
            or not snapped_target(proof | dict(trimmed=trim.get("head")), trim)
            # The learned box must be this ring's own diff, not a panel the
            # hover opened: it bounds where the rim may be (Gemini r24).
            or not fits_ring(
                dict(w=proof["ring_size"][0], h=proof["ring_size"][1]), expected["start"], legacy=True
            )
        ):
            return None
        frame = proof["frame"]
        x, y = step["relative_window_xy"]
        # The learner hovered the measured landed edge, as advised.
        return dict(
            source=drag["step_id"], duration=trim["head"], diameter=proof["ring_size"][0],
            landed_x=hover["relative_window_xy"][0] * frame["w"],
            x=x * frame["w"], y=y * frame["h"], box=list(expected["start"]),
        )

    def learned_dialogs(self, step_id):
        """The dialogs a step had when it was learned."""
        return self.context.get("dialogs", {}).get(step_id, [])

    def required_owners_present(self, obs, key):
        learned = self.learned_dialogs(key) or self.context.get("dismiss_if_present", {}).get(key, [])
        if not complete_tree(obs) or not {tuple(d) for d in learned} <= dialogs(obs):
            return False
        expected = self.context.get("dialog_ids", {}).get(key)
        if expected:
            current = [owner[:4] for node in nodes(obs) if (owner := dialog_owner(node))]
            counts = Counter(current)
            return all(counts[identity] == count for identity, count in Counter(map(tuple, expected)).items())
        return True

    def dialogs_shown(self, obs):
        """The dialogs on screen, leaving out the very one this replay's reveal opened around its
        target (fix39-check-1: a repair asked to dismiss the drawer the reveal had just opened). It
        is left out by owner, so another dialog with the same role and title still shows (Codex)."""
        return {owner[:3] for owner in dialog_owners(obs) if owner not in self.revealed_owners}

    def in_the_way(self, obs, step_id):
        """The dialogs on screen that the step was not learned with and the replay did not open."""
        require_tree(obs)
        return self.dialogs_shown(obs) - {tuple(d) for d in self.learned_dialogs(step_id)}

    def can_wait_for_blockers(self, step, blockers):
        """Positions are only evidence for waiting. Resolution still runs after the wait."""
        obs = self.run.obs
        if step["action"] not in POINTER or (obs.get("ax_tree_json") or {}).get("truncated"):
            return False
        target = resolve(step, obs, [*self.run.options["selector_signals"], "relative_xy"])
        if not target:
            return False
        points = [target, target.drop] if target.drop else [target]
        tree = nodes(obs)
        parents = {n.get("idx"): n for n in tree}
        page_target = True
        for point in points:
            hit = point.node or element_at(obs, point.x, point.y)
            page_target = page_target and in_web_area(hit, parents) is True
            if hit and any(
                (n["role"], n.get("subrole"), n.get("title")) in blockers for n in parent_chain(hit, parents)
            ):
                return False
        for node in tree:
            if (node["role"], node.get("subrole"), node.get("title")) not in blockers:
                continue
            kind = (node["role"] + (node.get("subrole") or "")).casefold()
            box = node.get("frame")
            if (
                not box or box["w"] <= 0 or box["h"] <= 0 or node.get("focused")
                or node["role"] == "AXWindow" or any(s in kind for s in ("sheet", "alert", "systemdialog"))
                or any(holds_point(box, p.x, p.y) for p in points)
            ):
                return False
            # Only positively identified browser chrome is outside the page. Unknown
            # ancestry, including a coordinate-only grip, requires a passive notice.
            outside_page = page_target and in_web_area(node, parents) is False
            if not outside_page and not passive_notice(node, tree, parents):
                return False
        return True

    async def wait_for_transient(self, step):
        """Wait once for off-target dialogs. A timeout never grants permission to act."""
        from handiwork_core.runner import log_event

        run, key = self.run, step["step_id"]
        blockers = self.in_the_way(run.obs, key)
        if not blockers or key == self.waited_blocker or not self.can_wait_for_blockers(step, blockers):
            return False
        self.waited_blocker = key
        initial = run.obs
        start = time.monotonic()
        deadline = start + TRANSIENT_BLOCKER_WAIT_S
        outcome = "timeout"
        for _ in range(2 + math.ceil(TRANSIENT_BLOCKER_WAIT_S / max(0.01, BLOCKER_POLL_S))):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(remaining, BLOCKER_POLL_S))
            run.check_plan()
            await run.refresh(["ax_tree"])
            run.check_plan()
            if not same_look(initial, run.obs):
                raise CoreError("FOCUS_CHANGED")
            if not complete_tree(run.obs):
                continue  # An incomplete tree cannot prove the blocker disappeared.
            blockers = self.in_the_way(run.obs, key)
            if not blockers:
                outcome = "cleared"
                break
            if not self.can_wait_for_blockers(step, blockers):
                outcome = "blocking"
                break
        log_event(
            "transient_blocker_wait", run_id=run.result["run_id"], step_id=key,
            outcome=outcome, elapsed_ms=(time.monotonic() - start) * 1000,
        )
        if not complete_tree(run.obs):
            raise CoreError("MISSING_AX_TREE")
        return True

    def on_dialog_button(self, target, blockers):
        # The relative-only ablation may land directly on the popup's own button.
        # Never extend that exception to the underlying page or an ambiguous stack.
        obs = self.run.obs
        hit = element_at(obs, target.x, target.y)
        if len(blockers) != 1 or not hit or hit["role"] not in BUTTONS:
            return False
        owners = [n for n in nodes(obs) if (n["role"], n.get("subrole"), n.get("title")) in blockers]
        return len(owners) == 1 and not owners[0].get("frame") and owners[0] in ancestors(hit, obs)

    async def refocus(self, typing_step, index):
        run = self.run
        if self.last_field is None:
            return await self.focus_named_field(typing_step, index)
        field, index = self.last_field
        await run.refresh(["ax_tree"])
        if self.in_the_way(run.obs, field["step_id"]):
            raise CoreError("DIALOG_STILL_PRESENT")
        target = await self.live_target(field, run.options["selector_signals"])
        if target is None:
            if not run.options["allow_heal"]:
                raise CoreError("FOCUS_CHANGED")
            await self.model_repair(field, index, may_dismiss=False)
        else:
            await run.execute(move_for(field, target, run.obs, index), "compiled", target.signal)
        if await self.live_target(typing_step, run.options["selector_signals"]) is None:
            raise CoreError("DIALOG_STILL_PRESENT")
        self.needs_refocus = False

    async def focus_named_field(self, step, index):
        """Where a replay used to stop: the typing step's field lacks focus, and no field was
        clicked before it in this replay.

        full-haiku-42, Chrome download prompt: the learning run typed into Settings' search box,
        which Chrome focuses by itself once the page has loaded, so no click came before the
        typing step. Both replays looked right after the click that opened Settings, before that
        focus, and stopped with FOCUS_CHANGED. Now the replay waits up to FOCUS_WAIT_S for that
        field to report focus.

        Only for a field named by a stable identifier that no other element had when the step was
        learned (`named_fields`), or a search field with no identifier (`search_fields`), and only
        on the evidence of that very field reporting focus. Nothing is clicked for it: Codex's
        reviews of versions that clicked the field found clicks that could land elsewhere (a field
        scrolled out of view, an overlay the tree does not number, a larger control in front) where
        the tree cannot rule it out.
        """
        run = self.run
        key = step["step_id"]
        selector = self.context.get("whole_fields", {}).get(key)
        named = key in self.context.get("named_fields", {})
        if (
            not selector
            or not (named or key in self.context.get("search_fields", {}))
            or "ax" not in run.options["selector_signals"]  # an ablation without the tree
        ):
            raise CoreError("FOCUS_CHANGED")
        # A search field is known by its place, not a name of its own: it must take the focus in
        # the app and window where the focus was missed, the look before the wait (Codex: a window
        # raised meanwhile was taken for that one on the first read).
        # Its frame too: two documents may share a title (Codex, round 25); a named field's wait as
        # well (round 26). Not the title where a page still loading changes it (chrome-focus-42).
        scope = window_scope(run.obs, scope_keys(run.obs))
        # A fresh look first: the daemon may have just refused the typing (Codex). Every look of
        # the wait is held to the scope (named_field_focused).
        await run.refresh(["ax_tree"])
        try:
            await self.named_field_focused(key, selector, wait=True, scope=scope)
        except CoreError as exc:
            if (
                str(exc) != "FOCUS_CHANGED"
                or not named
                # Only in the window the wait began in (Codex, round 27: another window's opener).
                or window_scope(run.obs, scope) != scope
                or not await self.reveal_named_field(step, selector, index)
            ):
                raise
        # The select-all check before the typing keeps it, with a reveal's own (its title) kept.
        self.named_scope[key] = {**scope, **self.named_scope.get(key, {})}
        # A fresh approval for the typing: the daemon then expects this very field, not one that
        # had the focus when the step was first approved (Codex: it could take the text back).
        run.approved.pop(key, None)
        self.named_focus.add(key)
        self.needs_refocus = False

    def learned_field(self, key, selector, obs):
        """The live field a typing step waits for: the named one, or the search field."""
        if key in self.context.get("named_fields", {}):
            return named_field(selector, self.context["named_fields"][key], obs)
        return search_field(selector, self.context["search_fields"][key], obs)

    async def named_field_focused(self, key, selector, *, wait, scope=None):
        """The named field once it reports focus itself, reading the tree for up to FOCUS_WAIT_S
        when `wait`. Every look is checked for a dialog the step was not learned with. Nothing is
        sent meanwhile."""
        run = self.run
        named = key in self.context.get("named_fields", {})
        deadline = time.monotonic() + (FOCUS_WAIT_S if wait else 0)
        for _ in range(2 + math.ceil(FOCUS_WAIT_S / 0.2)):
            if not complete_tree(run.obs):
                raise CoreError("FOCUS_CHANGED")
            if self.in_the_way(run.obs, key):
                raise CoreError("DIALOG_STILL_PRESENT")
            hit = self.learned_field(key, selector, run.obs)
            if scope and window_scope(run.obs, scope) != scope:
                hit = None  # another app or window
            if hit is not None and not self.held_to_owners(selector, hit, key):
                hit = None  # Billing's editor in Shipping's place, before or after a select-all (Codex, 31)
            # The field reports the focus, and no other element does (Codex). Beside a search
            # field, no other text input does: Notes' folder list and its selected row report focus
            # while its search field has the keys (full-haiku-45).
            others = [
                n for n in nodes(run.obs) if n.get("focused") and n is not hit and n["role"] != "AXWindow"
            ]
            if hit is not None and hit.get("focused") and not any(
                named or n["role"] in TEXT_INPUTS for n in others
            ):
                return hit
            if time.monotonic() >= deadline:
                raise CoreError("FOCUS_CHANGED")
            await asyncio.sleep(0.2)
            await run.refresh(["ax_tree"])
        raise CoreError("FOCUS_CHANGED")

    async def reveal_named_field(self, step, selector, index):
        """After the focus wait: open the named field from the one button it was folded into
        (`folded_field_openers`), then wait for the field's own focus again. False when there is
        no such button, or no saved one and no repair allowed.

        chrome-focus-42c, the moved run: the replay waited the whole 3 s for a search box that
        was folded away. The first time, the model chooses the button, and its choice must be that
        one button; the click is then saved, and later replays click it without a model call. Only
        the field's own focus lets the text go, as without the button.
        """
        from handiwork_core.runner import log_event

        run, key = self.run, step["step_id"]
        ancestry = self.context["named_fields"][key]
        openers = folded_field_openers(selector, ancestry, run.obs)
        if len(openers) != 1:
            return False
        # The app and window the reveal is for, from this look on: the model's look, the rebind,
        # the click, the focus wait and the typing (Codex, eleventh to thirteenth rounds).
        scope = window_scope(run.obs, ("bundle_id", "window_title", "window_frame", "window_number"))
        saved = self.context.get("field_reveals", {}).get(key)
        learned = not (
            saved
            # Only that very button, where it was, in the same window (Codex, tenth round). A record
            # without them is learned again (Codex, eleventh round).
            and same_element(openers[0], saved.get("element"))
            and ancestor_ids(openers[0], run.obs) == saved.get("ancestor_ids")
            and run.obs.get("window_title") == saved.get("window_title")
            and match_ax(saved.get("ax_selector"), run.obs) == openers[0]
        )
        if learned and not run.options["allow_heal"]:
            return False
        run.limit(2)  # the click and then the typing (Codex: the click took the last step)
        if learned:
            include = run.model_include()
            await run.refresh(include)  # the model sees the window and its numbered controls
            if self.in_the_way(run.obs, key):
                raise CoreError("DIALOG_STILL_PRESENT")
            before = run.obs
            openers_now = folded_field_openers(selector, ancestry, before)
            if len(openers_now) != 1 or window_scope(before, scope) != scope:
                return False
            await run.session.halo("healing")
            name = selector.get("title") or selector.get("description")
            answer = await run.model("reveal", {"step_id": key, "action": "type", "label": step.get("label"),
                                                "reveal_field": name})
            node = table(before, reveal=True).get(answer.get("ax_id"))
            if (
                answer.get("done") or answer.get("dismiss") or answer.get("action") != "click"
                or [node] != folded_field_openers(selector, ancestry, before)
                or risk_for(answer, node) != "safe"
            ):
                heal_rejected(run, step, answer, "field_reveal", hit=node, error="FOCUS_CHANGED")
            action = {"action": "click", "step_id": key + "_reveal", "label": accessible_name(node)}
            recovery = action | signals(Trace(action, before, Target(*center(node["frame"]), node, "ax")))
            recovery |= {
                "element": {k: node.get(k) for k in ELEMENT_KEYS},
                "ancestor_ids": ancestor_ids(node, before),
                "window_title": before.get("window_title"),
            }
            # Rebind after the model's latency: the very button the model chose, wherever it has
            # moved, in the same window, with the same dialogs (Codex, tenth round: a replacement
            # with another identifier and parent, in another window, was clicked).
            await run.refresh(["ax_tree"])
            live = folded_field_openers(selector, ancestry, run.obs)
            if (
                len(live) != 1
                or not same_element(live[0], node)
                or ancestor_ids(live[0], run.obs) != recovery["ancestor_ids"]
                or window_scope(run.obs, scope) != scope
                or dialog_owners(run.obs) != dialog_owners(before)
            ):
                heal_rejected(run, step, answer, "field_reveal_context", hit=node, error="FOCUS_CHANGED")
            node = live[0]
        else:
            recovery, node = saved, openers[0]
        reveal = move_for(recovery, Target(*center(node["frame"]), node, "ax"), run.obs, index)
        worked = False
        try:
            await run.execute(reveal, "healed" if learned else "compiled", "ax")
            await self.named_field_focused(key, selector, wait=True, scope=scope)
            worked = True
        finally:
            log_event("field_reveal", run_id=run.result["run_id"], step_id=key, label=recovery["label"],
                      selector=recovery["ax_selector"], learned=learned, worked=worked)
        if learned:
            self.context.setdefault("field_reveals", {})[key] = recovery
            self.save_heal()
        self.named_scope[key] = scope  # the select-all check before the typing keeps it (Codex)
        return True

    def own_field_focused(self, step):
        """True when the field this typing step was learned on has focus right now.

        auto-3 and auto-4, Automator: a click on a library row (its name is a text field) became
        the last field, "Don't Add" on the alert that followed asked for a refocus, and at the
        Save sheet the replay tried to click that row behind the sheet (DIALOG_STILL_PRESENT).
        The sheet's own name field already had focus, as it had when the step was learned.
        """
        key = step["step_id"]
        selector = self.context.get("whole_fields", {}).get(key)
        selector = selector or self.context.get("typing_fields", {}).get(key)
        if not selector:
            return False
        try:
            self.focused_field(selector, key)
        except CoreError:
            return False
        return True

    def just_clicked(self, obs):
        """The field the replay's own last click went into (`last_field`), in this look, or None.
        An editor swapped in after that click is another element."""
        if not self.last_field:
            return None
        return match_ax(self.last_field[0].get("ax_selector") or {}, obs)

    def held_to_owners(self, selector, field, key):
        """`field` sits where the typing step `key` was learned: under its named owners and their
        identifiers (`owners_kept`), in its nearest page, sheet, dialog or window (`field_boundary`;
        Codex, round 31: with the dialog gone, the page's Name passed for the dialog's). A record
        from before round 30 (names, no identifiers) may name a document above its page (VS Code's
        "ports.txt"), so it falls back to the selector's own ancestors (Codex, round 31)."""
        obs = self.run.obs
        ancestry = self.context.get("field_ancestry", {}).get(key)
        learned = self.context.get("field_owners", {}).get(key) if ancestry is not None else None
        boundary = self.context.get("field_boundary", {}).get(key)
        if boundary is not None and field_boundary(field, obs) != boundary:
            return False
        return owners_kept(selector, field, obs, learned, ancestry)

    def focused_field(self, selector, key=None):
        obs = self.run.obs
        if not complete_tree(obs):
            raise CoreError("FOCUS_CHANGED")
        field = match_ax(selector, obs)
        clicked = self.just_clicked(obs)
        if field is None:
            field = next(
                (
                    n
                    for n in nodes(obs)
                    if n.get("focused")
                    and n["role"] in SINGLE_LINE_INPUTS
                    # An added field stands only for a field learned as one (Codex, round 25).
                    and bool(n.get("focus_added")) == bool(selector.get("focus_added"))
                    and compatible_target(selector, n, obs)
                    # Its name, or the replay's own click put the caret in it: a field relabeled
                    # with a new identifier ("Document title" to "Title", full-haiku-49).
                    and (field_identity(selector, n) or n is clicked)
                ),
                None,
            )
        if (
            field
            and (
                field.get("focused")
                or option_focus(field, obs)
                or owned_spin_box_field(selector, obs) is field
                or self.clicked_into(field, obs)
            )
            and field["role"] in SINGLE_LINE_INPUTS
            and compatible_target(selector, field, obs)
            and spin_box_owner_matches(selector, field, obs)
            # The learned field by its whole name too, however it was found (Codex, rounds 29 to 31:
            # an inline editor reused one identifier for Email and Recovery email; another took
            # its place with the focus). A field relabeled in place keeps its identifier and
            # changes its name ("File name" to "Output file name"): the field the replay's own last
            # click put the caret in passes (full-haiku-49: every renamed sandbox replay failed).
            and (not accessible_name(selector) or same_name(selector, field) or field is clicked)
            and self.held_to_owners(selector, field, key)
        ):
            return field
        raise CoreError("FOCUS_CHANGED")

    def saved_recovery_usable(self, guard):
        """A saved dismissal may be replayed before its step: not a key a field would take as text,
        and a key only for exactly the saved dialogs (it reaches whichever has focus; Codex)."""
        recovery = guard["step"]
        if self.types_into_field(recovery):
            return False
        if recovery.get("action") == "hotkey":
            return keyboard_dismissal_fits(self.run.obs, {tuple(d) for d in guard["dialogs"]})
        return True

    def types_into_field(self, action):
        """A saved keyboard step (a dismissal) whose bare key a focused field would take as text: it
        is not replayed there (Codex)."""
        from handiwork_core.runner import key_into_field

        run = self.run
        return action.get("action") == "hotkey" and bool(
            key_into_field(action, run.obs, getattr(run, "caret_field", None))
        )

    def clicked_into(self, field, obs):
        """Qt Quick fields (Shotcut's filter search box and Duration field) take the caret on a
        click, but nothing in the app reports focus: shotcut-abc-2's replays clicked Duration and
        stopped with FOCUS_CHANGED before typing. When no element other than a window reports
        focus, the field this replay last clicked stands in for the focused one; the daemon
        checks that the caret is still there before it sends a key (UnreportedFieldFocus)."""
        if self.last_field is None or any(n.get("focused") and n["role"] != "AXWindow" for n in nodes(obs)):
            return False
        return match_ax(self.last_field[0]["ax_selector"], obs) is field

    def pointer_selector(self, step):
        key = step["step_id"]
        guard = self.context.get("pointer_targets", {}).get(key, {})
        saved = step.get("ax_selector") or self.legacy_retry_selectors.get(key) or {}
        if not saved.get("role") and guard.get("page") is None:
            return {}
        # Repairs may update the identifier or title, but cannot change the learned kind or side.
        selector = guard | saved
        for key in ("role", "page"):
            if key in guard:
                selector[key] = guard[key]
        return selector

    def toggle_satisfied(self, step, hit):
        states = self.context.get("toggle_states", {})
        if not hit or hit["role"] not in TOGGLES or step["step_id"] not in states:
            return False
        condition = step.get("postcondition_ax_contains")
        return (
            toggle_state(hit) == states[step["step_id"]]
            and not self.in_the_way(self.run.obs, step["step_id"])
            and (not condition or contains(self.run.obs, condition))
        )

    async def dispatch_toggle(self, move, source, resolver, expected):
        run, step = self.run, move.step
        selector = self.pointer_selector(step)
        hit = repair_hit(move.target, run.obs, selector)
        placed = self.found_row(step, run.obs)
        if not compatible_target(selector, hit, run.obs) or (
            source == "compiled"
            and (placed is None or hit != match_ax(self.pointer_selector(placed), run.obs))
        ):
            raise ToggleStateMismatch("POSTCONDITION_FAILED")
        if self.toggle_satisfied(step, hit):
            return
        live = selector_for(hit, run.obs)
        before, title = dialogs(run.obs), run.obs.get("window_title")
        try:
            await run.execute(move, source, resolver, verify_toggle=(live, expected))
        except ToggleStateMismatch:
            hit = match_ax(live, run.obs)
            if source == "compiled" and step["step_id"] in self.context.get("list_rows", {}):
                # The switch may have moved its own row: another row's switch is not to be pressed.
                placed = self.found_row(step, run.obs)
                hit = placed and match_ax(self.pointer_selector(placed), run.obs)
                if self.toggle_satisfied(step, hit):
                    return
            if (
                toggle_state(hit) is None
                or run.obs.get("window_title") != title
                or dialogs(run.obs) != before
                or not compatible_target(live, hit, run.obs)
            ):
                raise
            # The state still differs after two reads. Retry at the current center with new consent.
            retry = move_for(step, Target(*center(hit["frame"]), hit, "ax"), run.obs, move.preview["index"])
            await run.execute(retry, source, "ax", verify_toggle=(live, expected))

    async def dispatch(self, move, source, resolver):
        """Send one resolved step. A drag, replayed or repaired, must leave the effect learning
        saw (round 28, D4), else the run stops here and nothing of it is stored. Its effect is
        measured from the capture it was pressed on, which always has the window image (round
        29: the look before dispatch could be a tree-only read after a dismissal)."""
        run = self.run
        before = run.obs
        result = await self.send_step(move, source, resolver)
        if move.step["action"] == "drag":
            pressed = getattr(run, "press_look", None)
            if pressed and pressed[0] == move.step["step_id"] and pressed[1].get("window_b64"):
                before = pressed[1]
            await self.check_effect(move.step, before, move.target)
        return result

    async def check_effect(self, step, before, grip):
        learned = self.context.get("drag_effects", {}).get(step["step_id"])
        if not learned or grip.x is None:
            return
        from handiwork_core.runner import log_event

        run = self.run
        point = grip.x, grip.y
        started = time.monotonic()
        landing = self.measured_landing
        if (
            landing and landing[0] == step["step_id"] and landing[1] is run.obs
            and complete_tree(run.obs) and run.obs.get("window_b64")
        ):
            # A correction already took the settled look after its drag (send_step): judge that
            # one rather than taking a second (round 29, G8).
            mismatch, looks, settled = await asyncio.to_thread(
                effect_mismatch, learned, before, run.obs, point
            ), 0, True
        elif hasattr(run, "effect_look"):
            mismatch, looks, settled = await run.effect_look(
                lambda after: effect_verdict(learned, before, after, point)
            )
        else:
            await run.refresh(["ax_tree", "window"])
            mismatch, looks, settled = effect_mismatch(learned, before, run.obs, point), 1, True
        log_event(
            "effect_check", run_id=(getattr(run, "result", None) or {}).get("run_id"),
            step_id=step["step_id"], elapsed_ms=round((time.monotonic() - started) * 1000, 1),
            looks=looks, settled=settled, ok=mismatch is None,
        )
        if mismatch:
            log_event(
                "effect_changed", run_id=(getattr(run, "result", None) or {}).get("run_id"),
                step_id=step["step_id"], **mismatch,
            )
            # The drag ran and its row says so; the row also says it did not do what was learned.
            rows = (getattr(run, "result", None) or {}).get("steps") or []
            if rows and rows[-1]["step_id"] == step["step_id"]:
                rows[-1].update(ok=False, error_code="EFFECT_CHANGED")
            raise CoreError("EFFECT_CHANGED")

    async def send_step(self, move, source, resolver):
        run = self.run
        step = move.step
        states = self.context.get("toggle_states", {})
        if step["action"] == "click" and step["step_id"] in states:
            return await self.dispatch_toggle(move, source, resolver, states[step["step_id"]])
        key = step["step_id"]
        if step["action"] == "hover" and key == self.exposing_id:
            # Keep the settled look and use the live pre-dispatch capture hook after
            # approval. Only hovers that must expose a learned control need both.
            baseline = run.obs
            entry = Trace(step, baseline, move.target)
            result = await run.execute(move, source, resolver, live_entry=entry)
            self.hover_reference = baseline, entry
            return result
        if step["action"] != "hover":
            self.measured_landing = None
            self.last_ring = None
        if step["action"] == "drag" and move.target.ring_grip:
            entry = Trace(step, run.obs, move.target)
            result = await run.execute(move, source, resolver, live_entry=entry)
            self.last_ring = key, entry.observation, move.target
            return result
        if step["action"] == "drag" and key in self.corrections.values():
            # Reuse the image used to locate this grip. Capture the result immediately,
            # even if the next step would normally need only the AX tree.
            before = run.obs
            if not before.get("window_b64"):
                # Waiting for a late AX selector may have replaced the image with a tree-only look.
                before = normalized(await run.verify_only(["ax_tree", "window"]))
                run.check_plan()
                if not same_look(before, run.obs):
                    raise CoreError("FOCUS_CHANGED")
            entry = Trace(step, before, move.target)
            ack = await run.execute(move, source, resolver, live_entry=entry)
            before = entry.observation
            await run.refresh(["ax_tree", "window"])
            landing = await asyncio.to_thread(
                measure_landing, before, run.obs, move.target, for_verification=True
            )
            self.measured_landing = key, run.obs, landing
            return ack
        selector = self.context.get("whole_fields", {}).get(key)
        recipient = self.context.get("typing_fields", {}).get(key)
        if step["action"] == "type" and not selector and recipient:
            # Learning could not tell the field that took the keys (`typing_recipient`): only the one
            # that had the focus then, and no select-all (Codex, round 30).
            field = self.focused_field(recipient, key)
            return await run.execute(
                move, source, resolver, verify_field=selector_for(field, run.obs), whole_field=False
            )
        if step["action"] != "type" or not selector:
            return await run.execute(move, source, resolver)
        field = self.focused_field(selector, key)
        named, learned = key in self.named_focus, selector
        selector = selector_for(field, run.obs)
        scope = {k: run.obs.get(k) for k in LOOK_KEYS}
        # An explicit select-all on this very field already did the helper's job.
        evidence = getattr(run, "last_click", None)
        selected = isinstance(evidence, SelectedField) and preceding_field(evidence, run.obs, step) is field
        if field.get("value") and not selected:
            select = {
                "step_id": step["step_id"] + "_select_all",
                "action": "hotkey",
                "key": "a",
                "modifiers": ["cmd"],
                "label": "Select all text in field",
            }
            select["helper"] = True  # not one of the task's steps (Run.taken)
            await run.execute(move_for(select, Target(), run.obs, move.preview["index"]), "compiled", None)
            if await self.live_target(step, run.options["selector_signals"]) is None:
                raise CoreError("DIALOG_STILL_PRESENT")
            if named:
                await self.named_field_focused(key, learned, wait=False, scope=self.named_scope.get(key))
            else:
                # The step's own owners and window still, not just the live selector's five
                # ancestors (Codex, round 30: Billing's Name took the focus during the select-all).
                if any(run.obs.get(k) != v for k, v in scope.items()):
                    raise CoreError("FOCUS_CHANGED")
                self.focused_field(selector, key)
        return await run.execute(move, source, resolver, verify_field=selector)

    async def execute_move(self, move, source, resolver, *, retry_target=False, recover_refusal=False):
        """Dispatch a resolved step. True when it ran (or a blocker it raised was handled).

        False only for a caller that handles it (`retry_target`, `recover_refusal`): the step did
        not run and may be repaired once. Every other caller gets the CoreError, so a refused drag
        is never taken for one that landed (Gemini, round-25 review, block 3)."""
        run = self.run
        step = move.step
        typing = step["action"] == "type"
        self.after_typing = typing
        if typing and self.needs_refocus and self.last_field:
            if self.own_field_focused(step):
                self.needs_refocus = False
            else:
                await self.refocus(step, move.preview["index"])
        if step["action"] in {"click", "double_click"}:
            node = move.target.node
            selector = step.get("ax_selector")
            if node and node["role"] in TEXT_INPUTS:
                selector = selector_for(node, run.obs)
            if selector and selector["role"] in TEXT_INPUTS:
                self.last_field = step | {"ax_selector": selector}, move.preview["index"]
                self.needs_refocus = False
        prior = run.obs
        before = dialogs(prior)
        try:
            for left in (2, 1, 0):
                try:
                    await self.dispatch(move, source, resolver)
                    break
                except CoreError as exc:
                    clicked = step["action"] in {"click", "double_click", "right_click"}
                    if str(exc) != "GESTURE_CHANGED" or not clicked or source != "compiled" or not left:
                        raise
                    if not recover_refusal or not retry_target:
                        raise
                    if (again := await self.find_again(move)) is None:
                        raise
                    move = again  # previewed and approved again
        except ToggleStateMismatch:
            if (blockers := dialogs(run.obs) - before) and move.target.node:
                # full-haiku-35, settings sandbox, combined: the repaired checkbox click raised the
                # "Session expiring" dialog, which hid the page (and the checkbox) from the tree.
                toggled = selector_for(move.target.node, prior)
                await self.dismiss_after(
                    move,
                    blockers,
                    toggled=(toggled, prior.get("window_title"), dialog_owners(prior), source),
                    expected=before,
                )
                return True
            if retry_target and run.options["allow_heal"]:
                return False
            raise
        except FieldValueMismatch:
            raise  # Repeating delivered text could duplicate it again.
        except CoreError as exc:
            reason = str(exc)
            refusal = reason in {"GESTURE_CHANGED", "DROP_REFUSED"}
            if refusal and recover_refusal and source == "compiled" and run.options["allow_heal"]:
                # DROP_REFUSED (hw-weekly-26): the daemon cancelled the drag at its release. A
                # refusal of this step for the repair, never the user's abort. A repair refused
                # again is not "compiled" and ends the run with that code.
                method = "pre_dispatch" if reason == "GESTURE_CHANGED" else "release"
                self.failures[step["step_id"]] = dict(method=method, reason=reason)
                return False
            if typing and reason == "FOCUS_CHANGED":
                await self.refocus(step, move.preview["index"])
                # The daemon refused the first dispatch. Do not send text after a second refusal.
                await self.dispatch(move, source, resolver)
                return True
            if reason == "POSTCONDITION_FAILED" and (blockers := dialogs(run.obs) - before):
                await self.dismiss_after(move, blockers, expected=before)
                return True
            if (
                isinstance(exc, MissingPostcondition)
                and step["action"] != "drag"
                and source == "compiled"
                and run.options["allow_heal"]
                and step["step_id"] not in self.legacy_retry_selectors
            ):
                # Only a step that changed the screen can have folded its next target away; an
                # unchanged screen is a missed target, for the ordinary repair. (Every app's menu bar
                # offers an opener, so the presence of one is no evidence.)
                if (
                    nodes(prior) != nodes(run.obs)
                    or prior.get("window_title") != run.obs.get("window_title")
                ) and await self.reveal_after(move, before):
                    return True
            if retry_target and reason in {"POSTCONDITION_FAILED", "ACTUATION_FAILED"}:
                self.failures[step["step_id"]] = dict(method="dispatch", reason=reason)
                return False
            raise
        return True

    async def verify_dismissal(self, step, index, blockers, recovery, error, *, expected=None):
        """Settle after dismissal. Replace a missed click only for the same blocker."""
        run = self.run
        await run.refresh(["ax_tree"])
        await run.settle_tree(["ax_tree"])
        require_tree(run.obs)
        current = self.dialogs_shown(run.obs)
        if not current & blockers:
            return recovery
        if expected is None:
            expected = {tuple(d) for d in self.learned_dialogs(step["step_id"])}
        if (
            not recovery
            or recovery["step"]["action"] != "click"
            or not run.options["allow_heal"]
            or current - expected - blockers
            or not blockers <= current
        ):
            raise CoreError(error)
        attempt = await self.model_repair(
            step, index, may_dismiss=True, dismiss_only=blockers, look_again=False, dialog_baseline=expected
        )
        if attempt:
            trace, risk, _, _ = attempt
            recovery = self.recovery(trace, risk, blockers)
        else:
            recovery = None  # The modal disappeared between observations.
        await run.refresh(["ax_tree"])
        await run.settle_tree(["ax_tree"])
        if not complete_tree(run.obs) or dialogs(run.obs) & blockers:
            raise CoreError(error)
        return recovery

    async def dismiss_blockers(self, step, index, blockers, saved, *, expected=None):
        run = self.run
        trace = None
        recovery = saved and saved["step"]
        if recovery and recovery.get("action") == "hotkey":
            await run.refresh(["ax_tree"])  # where its key would land now
            require_tree(run.obs)
            if not dialogs(run.obs) & blockers:
                # The blocker went away meanwhile: its key would reach the window behind (Codex).
                return await self.verify_dismissal(
                    step, index, blockers, None, "POSTCONDITION_FAILED", expected=expected
                )
            if not keyboard_dismissal_fits(run.obs, blockers, expected):
                saved = None  # another dialog joined or replaced it: its key may reach that one (Codex)
        usable = not (recovery and self.types_into_field(recovery))  # not typed into a field (Codex)
        if saved and usable and {tuple(d) for d in saved["dialogs"]} == blockers:
            # A key must use the exact look just checked above. Another settle
            # could replace its dialog with a different recipient.
            signals = run.options["selector_signals"]
            if recovery["action"] == "hotkey":
                target = self.target(recovery, signals)
            else:
                target = await self.live_target(recovery, signals)
        else:
            target = None
        if target:
            await run.execute(move_for(recovery, target, run.obs, index), "compiled", target.signal)
            self.needs_refocus = True
        else:
            if not run.options["allow_heal"]:
                raise CoreError("POSTCONDITION_FAILED")
            await run.session.halo("healing")
            result = await self.model_repair(
                step, index, may_dismiss=True, dismiss_only=blockers, dialog_baseline=expected
            )
            if result:
                trace, risk, _, _ = result
        attempted = self.recovery(trace, risk, blockers) if trace else (saved if target else None)
        return await self.verify_dismissal(
            step, index, blockers, attempted, "POSTCONDITION_FAILED", expected=expected
        )

    async def dismiss_after(self, move, blockers, toggled=None, expected=None):
        """Dismiss the dialogs a step raised, then make sure the step itself took effect.

        `toggled` is (selector, window title, dialogs, source) of the checkbox or switch the step
        clicked, as they were before the click: a dialog can open before or after the click lands,
        so its state is checked again once the dialog is gone, on the same screen only.
        """
        run = self.run
        step, index = move.step, move.preview["index"]
        saved = self.context.get("after_recoveries", {}).get(step["step_id"])
        # The dialogs there before the step are no blockers of it (Codex: an Options sheet under
        # the new Notice counted as an extra one).
        verified = await self.dismiss_blockers(step, index, blockers, saved, expected=expected)
        if toggled is not None:
            selector, title, earlier, source = toggled
            expected = self.context.get("toggle_states", {}).get(step["step_id"])
            live = match_ax(selector, run.obs)
            if (
                expected is None
                # Another sheet took its place, or the checkbox's own sheet closed with it: a
                # same-named checkbox on that screen is not ours.
                or dialog_owners(run.obs) != earlier
                or live is None
                or toggle_state(live) is None
                or run.obs.get("window_title") != title
            ):
                raise CoreError("POSTCONDITION_FAILED")
            if toggle_state(live) != expected:
                # The dialog took the click. Click the same control again, with a fresh approval.
                retry = move_for(step, Target(*center(live["frame"]), live, "ax"), run.obs, index)
                await run.execute(retry, source, "ax", verify_toggle=(selector, expected))
            condition = step.get("postcondition_ax_contains")
            if condition and not contains(run.obs, condition):
                raise CoreError("POSTCONDITION_FAILED")
        elif not contains(run.obs, step["postcondition_ax_contains"]):
            if step["action"] != "click" or self.in_the_way(run.obs, step["step_id"]):
                raise CoreError("POSTCONDITION_FAILED")
            target = await self.live_target(step, run.options["selector_signals"])
            # Both paths execute once with a fresh approval and the original postcondition.
            if target is not None:
                await self.dispatch(move_for(step, target, run.obs, index), "compiled", target.signal)
                if (target.node or {}).get("role") in TEXT_INPUTS:
                    self.needs_refocus = False
            elif run.options["allow_heal"]:
                await self.model_repair(step, index, may_dismiss=False, retry_popup=False)
            else:
                raise CoreError("POSTCONDITION_FAILED")
        if verified and verified != saved:
            self.context.setdefault("after_recoveries", {})[step["step_id"]] = verified
            self.save_heal()

    async def reveal_after(self, move, previous_dialogs):
        """After a replayed step whose learned text is missing, click one control that reveals it.

        True when the step is settled (revealed, or the text or a dialog turned up meanwhile). False
        when the model's answer is not a reveal, so the ordinary repair of the step decides.
        """
        from handiwork_core.runner import log_event

        run, step = self.run, move.step
        require_tree(run.obs)
        key, condition = step["step_id"], step["postcondition_ax_contains"]
        # The window by its tree's frame and number: these looks mix reads with and without a
        # picture, whose frames differ by the capture's border (Codex, round 31).
        scope = window_scope(run.obs, LOOK_KEYS)
        saved = self.context.get("reveals", {}).get(key)
        run.limit()
        node = None
        if (
            saved and saved["window_title"] == scope["window_title"]
            and "ax" in run.options["selector_signals"]
        ):
            node = match_ax(saved["ax_selector"], run.obs)
            if (
                node not in table(run.obs, reveal=True).values()
                or not reveal_control(node)
                or risk_for(saved, node) != "safe"
            ):
                node = None
        learned = node is None
        if learned:
            include = run.model_include()
            await run.refresh(include)
            await run.settle_tree(include, wait_for_page=True)
            if window_scope(run.obs, LOOK_KEYS) != scope:
                raise CoreError("POSTCONDITION_FAILED")
            require_tree(run.obs)
            if blockers := dialogs(run.obs) - previous_dialogs:
                await self.dismiss_after(move, blockers, expected=previous_dialogs)
                return True
            if contains(run.obs, condition):
                return True
            before = run.obs
            await run.session.halo("healing")
            answer = await run.model("reveal", step)
            node = table(before, reveal=True).get(answer.get("ax_id"))
            if (
                answer.get("done") or answer.get("dismiss") or answer.get("action") != "click"
                or not reveal_control(node) or risk_for(answer, node) != "safe"
            ):
                try:
                    heal_rejected(run, step, answer, "reveal_control", hit=node, error="POSTCONDITION_FAILED")
                except CoreError:
                    return False  # Not a reveal: the ordinary repair of the step decides.
            action = {
                "action": "click", "step_id": key + "_reveal", "label": accessible_name(node) or node["role"]
            }
            target = Target(*center(node["frame"]), node, "ax")
            recovery = action | signals(Trace(action, before, target))
            recovery["window_title"] = scope["window_title"]

            # Rebind after model latency. Mark numbers belong to the model's observation only.
            await run.refresh(["ax_tree"])
            live = match_ax(recovery["ax_selector"], run.obs)
            if (
                window_scope(run.obs, LOOK_KEYS) != scope
                or dialogs(run.obs) != dialogs(before)
                or live not in table(run.obs, reveal=True).values()
                or not reveal_control(live)
                or accessible_name(live) != accessible_name(node)
                or risk_for(action, live) != "safe"
            ):
                heal_rejected(run, step, answer, "reveal_context", hit=live, error="POSTCONDITION_FAILED")
            if contains(run.obs, condition):
                return True
            node = live
        else:
            recovery = saved
        target = Target(*center(node["frame"]), node, "ax")
        reveal = move_for(recovery, target, run.obs, move.preview["index"])
        owners_before = dialog_owners(run.obs)
        worked = False
        try:
            await run.execute(reveal, "healed" if learned else "compiled", "ax")
            await run.refresh(["ax_tree"])
            await run.settle_tree(["ax_tree"], wait_for_page=True)
            present = contains(run.obs, condition) or await run.wait_for_text(condition)
            # fix39-check-1, Chrome Settings, moved: the drawer's Downloads was in the tree while
            # the drawer still slid in, and the next step clicked it mid-slide (x 0.5). Wait for it
            # to stop; a target that vanishes, keeps moving or is outside the window is not
            # revealed (Codex, eighth and ninth reviews), and the log says so.
            worked = (
                present
                and await self.settle_frames(condition)
                and window_scope(run.obs, LOOK_KEYS) == scope
            )
        finally:
            log_event("reveal", run_id=run.result["run_id"], step_id=key, label=recovery["label"],
                      selector=recovery["ax_selector"], worked=worked)
        if not worked:
            raise CoreError("POSTCONDITION_FAILED")
        self.revealed_owners |= revealing_owners(run.obs, condition) - owners_before
        if learned:
            self.context.setdefault("reveals", {})[key] = recovery
            self.save_heal()
        return True

    async def settle_frames(self, text):
        """Read the tree until the controls showing `text` keep their frames between two reads.
        False when they are gone or still moving at the deadline."""
        run = self.run
        deadline = time.monotonic() + FRAME_SETTLE_S
        # The same kind of target throughout: a control named exactly `text` if one is there now,
        # so other text that merely contains it cannot stand in once it vanishes (Codex).
        require_tree(run.obs)
        exact = bool(revealed_targets(run.obs, text, True))
        last = frames_showing(run.obs, text, exact)
        for _ in range(2 + math.ceil(FRAME_SETTLE_S / max(0.01, FRAME_SETTLE_STEP_S))):
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(FRAME_SETTLE_STEP_S)
            await run.refresh(["ax_tree"])
            require_tree(run.obs)
            now = frames_showing(run.obs, text, exact)
            if (
                now
                and now == last
                and run.obs.get("window_frame")
                and all(f and f.get("w") and f.get("h") and inside(window(run.obs), *center(f)) for f in now)
            ):
                return True
            last = now
        return False

    async def retry_pointer(self, step, index):
        """Resolve on the settled repair look, including the original reveal evidence if still pending."""
        allowed = self.run.options["selector_signals"]
        expected = self.reveals.get(step["step_id"])
        if not expected:
            return self.target(step, allowed)
        return await self.revealed_target(step, expected, allowed, index, redwell=False)

    async def model_repair(
        self,
        step,
        index,
        *,
        may_dismiss,
        dismiss_only=None,
        retry_popup=True,
        look_again=True,
        dialog_baseline=None,
        retry_resolution=False,
        scrolls=0,
        missed=None,
        click_retried=False,
    ):
        run = self.run
        failing = step | {"missed_click": missed["note"]} if missed else step
        blocked = self.in_the_way(run.obs, step["step_id"]) if retry_resolution else set()
        for attempt in range(2):
            if not missed:
                run.limit()
            include = run.model_include()
            await run.refresh(include)
            refreshed = await run.settle_tree(include, wait_for_page=True)
            if retry_resolution and await self.wait_for_transient(step):
                # A blocker can first appear on the heal look. Restore the model's
                # images after polling just the tree, even if the wait expired.
                await run.refresh(include)
                await run.settle_tree(include, wait_for_page=True)
                refreshed = True
            before = run.obs
            require_tree(before)
            if not self.required_owners_present(before, step.get("step_id")):
                raise CoreError("DIALOG_STILL_PRESENT")
            if missed:
                # The second click is decided on this very look (Codex, eighth review): the first
                # click's effect now, or anything else that changed, and there is no second click.
                if self.late_effect(missed["first"][0].action, missed["before"], before):
                    return missed["first"]
                if not unchanged(missed["before"], before) or pixels_changed(missed["before"], before):
                    raise CoreError("POSTCONDITION_FAILED")
                run.limit()
            expected = dialog_baseline
            if expected is None:
                expected = {tuple(d) for d in self.learned_dialogs(step["step_id"])}
            unexpected = self.dialogs_shown(before) - expected
            if dismiss_only is not None:
                if (dialog_baseline is not None or not look_again) and unexpected - dismiss_only:
                    raise CoreError("DIALOG_STILL_PRESENT")
                unexpected = dialogs(before) & dismiss_only
                if not unexpected:
                    return None
            if unexpected and not may_dismiss:
                raise CoreError("DIALOG_STILL_PRESENT")
            if (
                not attempt
                and (refreshed or blocked)
                and retry_resolution
                and not unexpected
                and step["action"] in POINTER
            ):
                resolved = await self.retry_pointer(step, index)
                if resolved and resolved.signal == "ax" and self.toggle_satisfied(step, resolved.node):
                    return None
                if resolved and await self.execute_move(
                    move_for(step, resolved, before, index), "compiled", resolved.signal, retry_target=True,
                    recover_refusal=True,
                ):
                    return None  # The control finished loading. No repair or skill update is needed.
                if resolved:
                    retry_resolution = False
                    continue  # Reobserve after a failed dispatch before requesting the repair.
            answer = await run.model("heal", failing, unexpected)
            # A wait answer also goes through a fresh observation at the top of the loop.
            if answer["done"] or answer["action"] or answer["dismiss"] or attempt or not look_again:
                break
            await asyncio.sleep(0.7)
        if unexpected:
            from handiwork_core.runner import log_event

            # The model may have spent seconds looking at a transient dialog. Recheck
            # before inferring a dismissal or sending any action from that old look.
            await run.refresh(include)
            await run.settle_tree(include, wait_for_page=True)
            current = self.dialogs_shown(run.obs) - expected
            complete = complete_tree(run.obs)
            outcome = "incomplete" if not complete else "blocked" if current else "cleared"
            log_event(
                "blocker_recheck", run_id=(getattr(run, "result", None) or {}).get("run_id"),
                step_id=step["step_id"], outcome=outcome, remaining=len(current),
            )
            if current and dialog_owners(before) != dialog_owners(run.obs):
                raise CoreError("DIALOG_REQUIRES_DISMISSAL")
            if not complete or current - unexpected:
                raise CoreError("DIALOG_REQUIRES_DISMISSAL")
            if not current:
                if dismiss_only is not None:
                    return None  # Only the dismissal was requested. The original step already ran.
                if before.get("page_origin") != run.obs.get("page_origin"):
                    raise CoreError("FOCUS_CHANGED")
                if step["action"] in POINTER and not missed and (retry_resolution or answer["dismiss"]):
                    resolved = await self.retry_pointer(step, index)
                    if resolved:
                        if resolved.signal == "ax" and self.toggle_satisfied(step, resolved.node):
                            return None
                        move = move_for(step, resolved, run.obs, index)
                        if await self.execute_move(move, "compiled", resolved.signal, recover_refusal=True):
                            return None
                        # The daemon refused it (DROP_REFUSED, GESTURE_CHANGED): nothing ran. One
                        # repair on a fresh look and preview, which cannot dismiss again; a refusal
                        # of that repair ends the run (round 26, block 3).
                        return await self.model_repair(
                            step, index, may_dismiss=False, retry_popup=retry_popup,
                            look_again=False, scrolls=scrolls, click_retried=click_retried,
                        )
                if answer["dismiss"]:
                    # The dismissal is obsolete. Ask for the original step only if it
                    # still cannot be resolved on the unobstructed screen.
                    return await self.model_repair(
                        step, index, may_dismiss=False, retry_popup=retry_popup, missed=missed,
                        look_again=False, scrolls=scrolls, click_retried=click_retried,
                    )
            if current and answer["action"] == "click" and answer.get("ax_id") is None:
                original = repair_hit(model_target(answer, before), before)
                live = repair_hit(model_target(answer, run.obs), run.obs)
                if not same_element(original, live) or original.get("frame") != live.get("frame"):
                    raise CoreError("HEAL_TARGET_MISSING")
            answer = rebind_after_dialog(answer, before, run.obs)
            before, unexpected = run.obs, current
        if unexpected and not answer["dismiss"] and answer["action"] == "click":
            # A click on a button inside the blocking dialog dismisses it, whatever the flag says
            # (full-haiku-24: "click Replace" on TextEdit's replace sheet, dismiss false).
            # Its risk still comes from the button, so Replace still waits for Space.
            try:
                pressed = repair_hit(model_target(answer, before), before)
            except CoreError:
                pressed = None
            if pressed and pressed["role"] in BUTTONS and any(
                (n["role"], n.get("subrole"), n.get("title")) in unexpected
                for n in ancestors(pressed, before)
            ):
                from handiwork_core.runner import log_event

                answer = answer | {"dismiss": True}
                log_event(
                    "dismiss_inferred",
                    run_id=(getattr(run, "result", None) or {}).get("run_id"),
                    step_id=step.get("step_id"),
                    label=accessible_name(pressed),
                )
        if unexpected:
            answer = run.consent_guard(answer, before)
        if answer["done"] or not answer["action"]:
            raise CoreError("HEAL_TARGET_MISSING")
        dismiss = answer["dismiss"]
        if dismiss and not unexpected:
            heal_rejected(run, step, answer, "dismiss_without_dialog")
        if dismiss and not may_dismiss:
            raise CoreError("REPEATED_DISMISSAL")
        if dismiss and answer["action"] not in {"click", "hotkey"}:
            heal_rejected(run, step, answer, "dismiss_action")
        if dismiss and answer["action"] == "hotkey":
            from handiwork_core.runner import leaves_app

            if not keyboard_dismissal_fits(before, unexpected, expected):
                raise CoreError("DIALOG_REQUIRES_DISMISSAL")
            if leaves_app(answer):
                heal_rejected(run, step, answer, "leaves_app")  # Cmd+H to clear an alert (Codex)
        if unexpected and not dismiss:
            raise CoreError("DIALOG_REQUIRES_DISMISSAL")
        same_kind = answer["action"] == step["action"] or {answer["action"], step["action"]} <= CLICK_KINDS
        if missed and not same_kind:
            # The one extra try is a click: a scroll could hide the first click's late effect
            # from the checks above (Codex, ninth review).
            raise CoreError("POSTCONDITION_FAILED")
        if (
            not dismiss
            and answer["action"] == "scroll"
            and step["action"] in POINTER - {"scroll", "hover"}
            and scrolls < MAX_REPAIR_SCROLLS
        ):
            # The stored target can be out of view (Desktop & Dock below the visible part of the
            # Settings sidebar). Scroll as asked, then resolve the stored step again.
            # The scroll never replaces the step. A scroll with no point goes to the scroll area
            # that held the target when the skill was learned (the Settings sidebar, not the pane).
            near = None
            if step.get("relative_window_xy") and before.get("window_frame"):
                near = global_point(window(before), *step["relative_window_xy"])
            target = model_target(answer, before, near=near)
            if not inside(window(before), target.x, target.y):
                heal_rejected(run, step, answer, "scroll_outside_window")
            scroll = answer | {"step_id": f"{step['step_id']}_scroll{scrolls + 1}"}
            scroll_move = run.model_move(scroll, target, before, index, answer["risk_level"])
            await run.execute(scroll_move, "healed", "vlm")
            await asyncio.sleep(0.3)
            await run.refresh(run.model_include())
            found = await self.live_target(step, run.options["selector_signals"])
            if found is None:
                return await self.model_repair(
                    step,
                    index,
                    may_dismiss=may_dismiss,
                    dismiss_only=dismiss_only,
                    retry_popup=retry_popup,
                    look_again=look_again,
                    dialog_baseline=dialog_baseline,
                    scrolls=scrolls + 1,
                    click_retried=click_retried,  # a scroll does not earn another click (Codex)
                )
            seen = run.obs
            move = move_for(step, found, seen, index)
            if retry_popup:
                # This scroll already is the step's repair: a refusal now raises and ends the run
                # (round 26, block 3), never a step taken as done.
                await self.execute_move(move, "compiled", found.signal)
            else:
                await self.dispatch(move, "compiled", found.signal)
            return Trace(step, seen, found), acted_risk(move), False, set()
        if not dismiss and answer["action"] != step["action"]:
            if {answer["action"], step["action"]} <= CLICK_KINDS:
                # A repair locates the stored step; the stored action runs (the model proposed a
                # double-click on the word the skill clicks). The identity checks below still apply.
                from handiwork_core.runner import log_event

                log_event(
                    "heal_action_kept",
                    run_id=(getattr(run, "result", None) or {}).get("run_id"),
                    step_id=step.get("step_id"),
                    stored_action=step["action"],
                    answer_action=answer["action"],
                )
            else:
                heal_rejected(run, step, answer, "action_changed")
        action = answer | {"step_id": step["step_id"] + "_dismiss"} if dismiss else step
        if action["action"] == "hotkey":
            from handiwork_core.runner import key_into_field

            # The key that will be sent (a repair of a stored key sends the stored one; Codex), with
            # the field the last click landed on: a bare letter would be typed into the focused
            # field (of the blocker, or of the app), not reach the shortcut the repair meant.
            if key_into_field(action, before, getattr(run, "caret_field", None)):
                heal_rejected(run, step, answer, "key_into_field")
        target = model_target(answer, before)
        content = None
        if dismiss and action["action"] == "click":
            parents = {n["idx"]: n for n in nodes(before) if "idx" in n}
            page_blocker = any(
                (n["role"], n.get("subrole"), n.get("title")) in unexpected and in_web_area(n, parents)
                for n in nodes(before)
            )
            if page_blocker and not in_web_area(repair_hit(target, before), parents):
                heal_rejected(run, step, answer, "dismiss_outside_page", hit=repair_hit(target, before))
            hit = repair_hit(target, before)
            owner = next(
                (n for n in parent_chain(hit, parents) if dialog_owner(n)), None
            ) if hit else None
            if not owner or (owner["role"], owner.get("subrole"), owner.get("title")) not in unexpected:
                heal_rejected(run, step, answer, "dismiss_outside_dialog", hit=hit)
        if not dismiss and step["action"] == "drag":
            # A repair relocates both ends. Never redirect a still-visible named control
            # or accept a control on the wrong side of the browser boundary.
            for point, field in ((target, "ax_selector"), (target.drop, "to_ax_selector")):
                selector = step.get(field)
                if not selector:
                    continue
                live = match_ax(selector, before)
                if not live and not point.node and point.signal == "vlm" and not table(before):
                    continue
                if not compatible_target(selector, point.node, before) or (
                    live and not same_element(live, point.node)
                ):
                    heal_rejected(run, step, answer, "drag_identity", selector, point.node)
        elif not dismiss and step["action"] == "hover":
            if self.in_the_way(before, step["step_id"]):
                heal_rejected(run, step, answer, "hover_blocked")
            # A reveal repair may refine the point locally, including in a moved
            # window. Neither an AX mark nor a model coordinate may move it elsewhere.
            relative = step.get("relative_window_xy")
            frame = before.get("window_frame")
            if relative or step["step_id"] == self.exposing_id:
                if (
                    not relative or not frame or not holds_point(frame, target.x, target.y)
                    or math.dist(global_point(frame, *relative), (target.x, target.y)) > HOVER_HEAL_RADIUS_PT
                ):
                    heal_rejected(run, step, answer, "hover_out_of_range", error="HEAL_HOVER_OUT_OF_RANGE")
        elif not dismiss and step["action"] in POINTER:
            selector = self.pointer_selector(step)
            hit = repair_hit(
                target,
                before,
                selector,
                allow_label=step["action"] == "click",
                model_label=answer.get("label"),
            )
            if hit is None and target.signal == "vlm" and selector.get("role"):
                # A partially populated page can pass the page-wide settling test.
                # Re-read AX for this point, provided neither the window nor its blockers changed.
                await asyncio.sleep(0.2)
                await run.refresh(["ax_tree"])
                if same_look(before, run.obs) and dialogs(before) == dialogs(run.obs):
                    before = run.obs
                    target = model_target(answer, before)
                    hit = repair_hit(
                        target,
                        before,
                        selector,
                        allow_label=step["action"] == "click",
                        model_label=answer.get("label"),
                    )
            content = content_repair(
                selector,
                target,
                before,
                self.learned_label(step),
                answer.get("label"),
                step["action"],
                on_label=self.context.get("read_labels", {}).get(step["step_id"]),
            )
            named = None if content else labeled_control(selector, target, before, self.learned_label(step))
            if named:
                hit = named
            elif not content and not repair_identity(selector, hit, before, answer.get("label")):
                check = (
                    "no_stored_role" if not selector.get("role")
                    else "page_side_unknown" if selector_page(selector) is None
                    else "no_hit" if hit is None
                    else "kind_or_side" if not compatible_target(selector, hit, before)
                    else "name"
                )
                heal_rejected(run, step, answer, check, selector, hit)
            if content:
                # Content has no identity to adopt; keep the model's point. Only a mark on a text
                # area names its area; a node found under a point may lie under the content (Codex,
                # round 28: the editor's tab under VS Code's palette row was saved as the target,
                # and the next replay clicked the tab).
                hit = target.node if target.signal == "ax" else None
                stored_label = self.learned_label(step)
                if target.signal != "ax" and reads_label(before, target.x, target.y, stored_label):
                    # Later replays hold to the label at the point too (`target`).
                    self.context.setdefault("read_labels", {})[step["step_id"]] = True
            elif (
                selector.get("role") == "AXTextArea"
                and target.signal == "ax"
                and self.context.get("text_area_points", {}).get(
                    step["step_id"], step["action"] == "double_click"
                )
                and step.get("relative_window_xy")
                and (target.x, target.y) == center(target.node["frame"])
            ):
                # A mark identifies the container but cannot locate a word in it. A mark with a
                # point on the word inside it does (model_target keeps that point; Codex).
                raise CoreError("HEAL_TARGET_MISSING")
            if hit and not inside(hit["frame"], target.x, target.y):
                target.x, target.y = center(hit["frame"])
            target.node = hit
            retry = self.legacy_retry_selectors.get(step["step_id"])
            condition = step.get("postcondition_ax_contains")
            if (
                retry
                and condition
                and condition.casefold() == accessible_name(retry).casefold()
                and not contains(before, condition)
                and accessible_name(hit)
            ):
                # The compiler learned the appearance of this very retry target.
                # Verify its new AX name after dispatch, then save it with the repair.
                action = step | {"postcondition_ax_contains": accessible_name(hit)}
        advice = answer["risk_level"]
        if (
            dismiss
            and unexpected
            and presses_return(action)
        ):
            # Return may activate Replace without naming it. Use the choices in this sheet.
            for node in visible_nodes(before):
                if node["role"] in BUTTONS and risk_for({"action": "click"}, node) == "destructive":
                    if any(
                        (n["role"], n.get("subrole"), n.get("title")) in unexpected
                        for n in ancestors(node, before)
                    ):
                        advice = "destructive"
                        break
        landed = target.node or element_at(before, target.x, target.y)
        if not dismiss and (
            consent_prompt(landed, before)
            # The step's learned label: a bound one can name a parameter that reads as consent
            # ("Draft all" bound to "Accept all"; round 30, Gemini r29).
            or (accepts(landed) and not CONSENT_ACCEPT.search(self.learned_label(step) or ""))
        ):
            # A repair never takes a consent grant for a step's control, nor accepts anything (an
            # invitation) for a step that did not accept, on whatever look it finally resolved
            # (Codex: a reread brought "Accept all cookies" in; "Accept invite" was repaired onto
            # it; "Accept invitation" stood in for Continue). Refusing fails safe.
            heal_rejected(run, step, answer, "consent_choice")
        move = run.model_move(action, target, before, index, advice, stored=not dismiss)
        if dismiss:
            await run.execute(move, "healed", "vlm")
            self.needs_refocus = True
        elif retry_popup:
            try:
                await self.execute_move(move, "healed", "vlm")
            except MissingPostcondition:
                # full-haiku-39, canvas, moved: the repair's click landed 3 points left of the
                # moved rectangle (the model said 0.7, 0.7) and nothing changed. Such a click is
                # asked about once more, with the missed point. Only a click on page content (a
                # shape, a word) is: selecting the same thing twice is harmless, while a control's
                # click may have acted unseen (Codex). A click that changed anything never is.
                if (
                    click_retried
                    or not content
                    or step["action"] not in CLICK_KINDS
                    or not before.get("window_frame")
                    or not unchanged(before, run.obs)
                ):
                    raise
                # It may have worked late (Codex): look again after 1 s, with the picture. The
                # learned text now, in the same window with the same dialogs, is success; any
                # change in the tree or the pixels means the click is not repeated.
                await asyncio.sleep(MISS_SETTLE_S)
                await run.refresh(run.model_include())
                require_tree(run.obs)
                first = Trace(move.step, before, target), acted_risk(move), dismiss, unexpected
                if self.late_effect(move.step, before, run.obs):
                    return first
                if not unchanged(before, run.obs) or pixels_changed(before, run.obs):
                    raise
                from handiwork_core.runner import log_event

                note = missed_click(target, before)
                log_event(
                    "heal_missed",
                    run_id=(getattr(run, "result", None) or {}).get("run_id"),
                    step_id=step.get("step_id"),
                    x=target.x,
                    y=target.y,
                )
                return await self.model_repair(
                    step,
                    index,
                    may_dismiss=may_dismiss,
                    dismiss_only=dismiss_only,
                    retry_popup=retry_popup,
                    look_again=False,
                    dialog_baseline=dialog_baseline,
                    scrolls=scrolls,
                    missed={"note": note, "first": first, "before": before},
                    click_retried=True,
                )
        else:
            await self.dispatch(move, "healed", "vlm")
        return Trace(move.step, before, target), acted_risk(move), dismiss, unexpected

    def late_effect(self, step, before, now):
        """The step's learned text now shows, in the same window with the same dialogs: the click
        that was reported failed had worked (its step row is corrected)."""
        condition = step.get("postcondition_ax_contains")
        if not (
            condition
            and complete_tree(before) and complete_tree(now)
            and contains(now, condition)
            and same_look(before, now)
            and dialog_owners(before) == dialog_owners(now)  # not a replacement sheet (Codex)
        ):
            return False
        if late := getattr(self.run, "late_success", None):
            late(step["step_id"])
        return True

    @staticmethod
    def recovery(trace, risk, blockers):
        action = {
            k: trace.action[k]
            for k in ("action", "step_id", "label", "key", "modifiers", "text", "dx", "dy")
            if trace.action.get(k) is not None
        }
        return {"dialogs": list(blockers), "step": action | signals(trace) | {"risk_level": risk}}

    async def heal(self, step, original, index, *, may_dismiss, retry_resolution=False):
        run = self.run
        if not run.options["allow_heal"]:
            raise CoreError("HEAL_DISABLED")
        from handiwork_core.runner import log_event

        obs, key = run.obs, step["step_id"]
        evidence = self.failures.get(key, dict(method="ax", reason="blocked")).copy()
        if self.in_the_way(obs, key):
            evidence = dict(method="dialog", reason="unexpected_dialog")
        elif key in self.context.get("hover_reveals", {}) and retry_resolution:
            evidence = dict(method="hover_reveal", reason="missing_or_displaced")
        points = {}
        frame = obs.get("window_frame")
        if frame and frame["w"] > 0 and frame["h"] > 0 and step.get("relative_window_xy"):
            x, y = global_point(window(obs), *step["relative_window_xy"])
            points["point"] = [x, y]
            if offset := step.get("to_offset"):
                points["drop"] = [x + offset["dx"], y + offset["dy"]]
            elif step.get("to_relative_window_xy"):
                points["drop"] = global_point(window(obs), *step["to_relative_window_xy"])
        if selector := step.get("ax_selector"):
            group = selector_candidates(selector, obs)
            if "point" in points:
                group.sort(key=lambda n: math.dist(center(n["frame"]), points["point"]))
            points["candidate_frames"] = [n["frame"] for n in group[:8]]
        if (
            evidence["reason"] == "no_match" and "point" in points and step.get("visual_anchor_phash")
            and "phash" in run.options.get("selector_signals", ())
        ):
            evidence.update(method="phash", reason="flat_or_missing_image")
            if match_anchor(step, obs, points["point"], evidence):
                evidence.update(reason="unverified_hit")
        log_event(
            "replay_resolve_failed", run_id=getattr(run, "result", {}).get("run_id"),
            step_id=key, **evidence, **points,
        )
        await run.session.halo("healing")
        result = await self.model_repair(
            step, index, may_dismiss=may_dismiss, retry_resolution=retry_resolution
        )
        if result is None:
            return
        trace, risk, dismissed, unexpected = result
        recovery = None
        repaired = not dismissed  # the step itself ran from the model's answer
        if dismissed:
            # Gemini r27 block 1: only the blocker was dismissed. Verify that and run the step
            # itself before anything decides whether this repair may be stored, so a forced model
            # step is never skipped and a regrip repaired after a dialog is never persisted.
            recovery = self.recovery(trace, risk, unexpected)
            run.limit()
            recovery = await self.verify_dismissal(step, index, unexpected, recovery, "DIALOG_STILL_PRESENT")
            target = await self.live_target(step, run.options["selector_signals"])
            if target is None:
                trace, risk, _, _ = await self.model_repair(step, index, may_dismiss=False)
                repaired = True
            else:
                trace = Trace(step, run.obs, target)
                clicked = preceding_field(getattr(run, "last_click", None), run.obs, step)
                move = move_for(step, target, run.obs, index, clicked=clicked)
                if await self.execute_move(move, "compiled", target.signal, recover_refusal=True):
                    risk = acted_risk(move)
                else:
                    # Refused after the dismissal (DROP_REFUSED, GESTURE_CHANGED): nothing ran. One
                    # repair, as for a target the dismissal left unresolved (round 26, block 3).
                    trace, risk, _, _ = await self.model_repair(step, index, may_dismiss=False)
                    repaired = True
        stash = self.reveal_stash.pop(key, None)
        skipped = key in self.reveal_skipped
        self.reveal_skipped.discard(key)
        direct = (self.context.get("ring_corrections", {}).get(key) or {}).get("direct")
        reason = None
        if key in self.context.get("model_steps", {}):
            # Round 27 (D3): its next replay asks the model again, whatever this repair found.
            reason = "model_step"
        elif direct and key in self.reveals and step["action"] == "drag" and repaired:
            # A repaired direct regrip loses the learned landing offset that is the only way its
            # next replay can reveal the handle (forget_repaired), so that replay would heal again.
            reason = "reveal_unverified"
        elif (
            (dismissed or skipped) and repaired and stash is None and key in self.reveals
            and step["action"] == "drag"
        ):
            # Round 29 (Gemini r28): a dialog already up before the drag kept replay from
            # revealing it (`revealed_target` never ran), so no reveal evidence exists to check
            # the repair against (`heal_holds`). Count the repair; keep the skill. Round 30 (Gemini
            # r29): also when that dialog cleared before the repair's own look (not `dismissed`).
            reason = "reveal_unverified"
        elif (
            repaired and stash and key in self.reveals and step["action"] == "drag"
            and not await self.heal_holds(step, trace, stash, obs, index)
        ):
            # hw-weekly-25: the heal stored a new point, but the reveal itself
            # failed, so the verify run failed the same check at that point.
            reason = "reveal_unverified"
        if reason:
            # Count this repair. Keep the skill as it was.
            log_event(
                "heal_not_persisted", run_id=getattr(run, "result", {}).get("run_id"),
                step_id=key, reason=reason,
            )
            run.usage["heals"] += 1
            run.usage["healed_automatically"] = True
            return
        if dismissed and unexpected and recovery:
            self.context.setdefault("recoveries", {})[step["step_id"]] = recovery
        if step["action"] == "drag":
            patch = drag_signals(trace)
            for field in DRAG_SIGNALS:
                original.pop(field, None)
        elif step["action"] == "hover":
            patch = hover_signals(trace)
        else:
            patch = signals(trace)
        if condition := trace.action.get("postcondition_ax_contains"):
            patch["postcondition_ax_contains"] = condition
        if (
            trace.target.signal == "ax"
            and not trace.observation.get("window_b64")
            and patch["relative_window_xy"]
        ):
            # A verified AX target after dismissal has no new pixels to fingerprint.
            patch.pop("visual_anchor_phash")
        node = trace.target.node
        if node and node.get("role") == "AXTextArea" and node.get("frame"):
            # A recording has no flag: an off-center repair point is a word, and is kept (Codex).
            points = self.context.setdefault("text_area_points", {})
            flag = points.get(step["step_id"])
            word = text_area_word(trace)
            if flag or (flag is None and word):
                points[step["step_id"]] = True
                offsets = self.context.setdefault("text_area_offsets", {})
                offsets[step["step_id"]] = text_offset(trace.target, node)
        # A repair never lowers what the step was learned as (Codex: use the higher risk).
        levels = [v for v in (original.get("risk_level"), risk) if v in RISK_ORDER]
        original.update(patch, risk_level=max(levels, key=RISK_ORDER.index, default=risk))
        invalid = self.forget_repaired(self.context, self.skill["steps"], key, original, trace)
        if self.last_ring and self.last_ring[0] in invalid:
            self.last_ring = None
        learn_frame(self.context, original, trace)
        learn_row(self.context, original, trace)
        self.save_heal()

    @staticmethod
    def forget_repaired(context, steps, key, repaired, trace):
        """Drop (or rebind) the learned evidence of a repaired step and of
        what depended on it, in `context`. heal() persists this; heal_holds
        runs it on a copy. Returns the invalidated step ids.
        """
        old_edge = context.get("media_edges", {}).get(key)
        for name in ("pointer_frames", "media_edges", "ring_corrections", "item_points"):
            context.get(name, {}).pop(key, None)
        if old_edge and not old_edge["approach"] and repaired.get("to_offset"):
            # A successful trim repair can still be a structural trim. Only
            # rebind it if this observation independently proves the same edge.
            point = trace.target.x, trace.target.y
            located = locate_edge(trace.observation, point, old_edge)
            if located and math.dist(located, point) <= 1:
                proof = learn_edge(trace.observation, point, approach=False, source=old_edge)
                if proof:
                    context["media_edges"][key] = proof
        # A ring depends on its exposing hover, and a correction on
        # both its own hover and the preceding verified ring drag.
        grips = context.get("ring_grips", [])
        corrections = context.get("ring_corrections", {})
        invalid = {key}
        for action in steps:
            child = action["step_id"]
            if invalid.intersection(action.get("depends_on", ())) and (
                action["action"] == "hover" or child in grips or child in corrections
            ):
                invalid.add(child)
            if child in invalid:
                if child in grips:
                    grips.remove(child)
                corrections.pop(child, None)
        return invalid

    async def heal_holds(self, step, trace, stash, shown, index):
        """Would the next replay's reveal check accept the repaired step on
        this episode's own looks? Judge it with exactly what that replay
        would load (Gemini r24): the step and context heal() persists, with
        the regrips, reveals and corrections a new executor rebuilds from
        them (legacy coordinate-retry regrips included), on the heal's own
        settled look.
        """
        key = step["step_id"]
        reference, last_ring = stash
        patch = drag_signals(trace)
        trial = {k: v for k, v in step.items() if k not in DRAG_SIGNALS} | patch
        skill = deepcopy(self.skill)
        stored = next(s for s in skill["steps"] if s["step_id"] == key)
        for field in DRAG_SIGNALS:
            stored.pop(field, None)
        stored.update(patch)
        context = deepcopy(self.context)
        invalid = self.forget_repaired(context, skill["steps"], key, stored, trace)
        replay = SkillExecutor(self.run, skill, context, self.task_key)
        # This episode's runtime state (its measured landing, its verified
        # ring drag) carries over; mutable parts are copied.
        learned_state = {"skill", "context", "regrips", "reveals", "corrections", "edge_corrections"}
        for name, value in vars(self).items():
            if name not in learned_state:
                setattr(replay, name, copy(value) if isinstance(value, dict | list | set) else value)
        replay.failures, replay.reveal_stash = {}, {}
        replay.hover_reference = reference
        replay.last_ring = None if last_ring and last_ring[0] in invalid else last_ring
        if key not in replay.reveals:
            return False
        run = self.run
        kept = run.obs
        run.obs = trace.observation if trace.observation.get("window_b64") else shown
        try:
            target = await replay.revealed_target(
                trial, replay.reveals[key], run.options["selector_signals"], index, redwell=False
            )
        finally:
            run.obs = kept
        return target is not None

    def save_heal(self):
        run = self.run
        if run.options["persist_heal"]:
            self.checkpoint_before_patch()
            self.skill["version"] += 1
            self.skill["stats"]["heals"] += 1
            self.skill["updated_ts"] = stamp()
            run.store.save(self.skill, self.task_key, self.context)
            run.usage["heals_saved"] = run.usage.get("heals_saved", 0) + 1
        run.usage["heals"] += 1
        run.usage["healed_automatically"] = True

    def checkpoint_before_patch(self):
        """Keep the starting revision addressable by skill_id for external benchmark grading."""
        if (
            self.checkpoint_saved
            or os.getenv("HANDIWORK_BENCHMARK_DB") != "1"
            or not self.run.options.get("skill_id")
        ):
            return
        store = self.run.store
        document, context, _ = store.lookup(self.skill["bundle_id"], self.skill["skill_id"], explicit=True)
        key = "benchmark_before_" + uuid.uuid5(uuid.NAMESPACE_URL, self.run.result["run_id"]).hex
        if store.lookup(document["bundle_id"], key, explicit=True) or store.lookup(
            document["bundle_id"], key
        ):
            raise CoreError("CHECKPOINT_ALREADY_EXISTS")
        # Copy the persisted pre-run context too: it contains defaults and guarded dialog recoveries.
        store.save(document | {"skill_id": key}, key, context)
        self.checkpoint_saved = True

    def verify_corrective_grip(self, step, source_id):
        """Compare with the recorded position mapped to this replay's window, never the release."""
        from handiwork_core.runner import log_event

        obs = self.run.obs
        relative = step.get("relative_window_xy")
        point = global_point(window(obs), *relative) if relative and obs.get("window_frame") else None
        estimate = None
        anchored = step["step_id"] in self.edge_corrections
        if self.measured_landing:
            previous, after, landing = self.measured_landing
            # A repair scroll or a dismissal can invalidate the grip even in the same window.
            last = next((s for s in reversed(self.run.result["steps"]) if s["action"] != "hover"), None)
            if (
                previous == source_id and landing and same_look(after, obs)
                and last and last["ok"] and last["step_id"] == source_id
            ):
                if anchored:
                    if edge_anchor_matches(step, obs, point, landing):
                        estimate = landing.edge
                else:
                    estimate = landing.estimated_grip
        distance = math.dist(estimate, point) if estimate and point else None
        verified = distance is not None and distance <= REPLAY_GRIP_TOLERANCE_PT
        log_event(
            "drag_grip_verification", run_id=self.run.result["run_id"], step_id=step["step_id"],
            method="edge_anchor" if anchored else "measured_landing",
            previous_step_id=source_id, recorded_grip=point,
            estimated_grip=estimate, distance_pt=distance, verified=verified,
        )
        return estimate if verified else None

    def framed_target(self, step, guard, diagnostic):
        """An ordinal can suggest a candidate. Only a unique hit in the learned frame can win."""
        obs, selector = self.run.obs, step["ax_selector"]
        diagnostic.update(method="ax_frame", reason="missing_point")
        if not obs.get("window_frame") or not step.get("relative_window_xy"):
            return None
        if (obs.get("ax_tree_json") or {}).get("truncated"):
            diagnostic.update(reason="incomplete_tree")
            return None
        point = global_point(window(obs), *step["relative_window_xy"])
        candidates = selector_candidates(selector, obs)
        hits = [n for n in candidates if not n.get("hidden") and inside(n.get("frame"), *point)]
        diagnostic.update(reason="ambiguous_or_missing_control", count=len(candidates))
        if len(hits) != 1 or self.in_the_way(obs, step["step_id"]):
            return None
        node = hits[0]
        diagnostic.update(reason="identity_changed", actual=relative_frame(obs, node))
        if not same_element(selector, node) or not compatible_target(self.pointer_selector(step), node, obs):
            return None
        parents = {n["idx"]: n for n in nodes(obs) if "idx" in n}
        if in_web_area(node, parents) is not False or clipped_at(node, *point, parents):
            return None
        owners = parent_chain(node, parents)
        if node["role"] == "AXStaticText" and any(
            owner["role"] in DIALOG_CONTROLS | {"AXRow", "AXCell"} for owner in owners
        ):
            return None
        if any(
            other is not node and other["role"] in DIALOG_CONTROLS and not other.get("hidden")
            and inside(other.get("frame"), *point) and other not in owners
            for other in visible_nodes(obs)
        ):
            return None
        if guard:
            expected = guard["frame"]
            tolerance = min(2, min(expected[2:]) / 5)
            diagnostic.update(reason="frame_changed", expected=expected, tolerance_pt=tolerance)
            if any(abs(a - b) > tolerance for a, b in zip(expected, relative_frame(obs, node), strict=True)):
                return None
            if "owners" in guard and ancestor_ids(node, obs) != guard["owners"]:
                diagnostic.update(reason="owner_changed")
                return None
        icon = guard and not generic_arrow(node) and guard.get("icon")
        if icon:
            diagnostic.update(method="local_icon", reason="icon_missing")
            current = local_icon(obs, node)
            if not current:
                return None
            bits = min(int(value, 16).bit_count() for value in (current, icon))
            limit = 2 if bits < SPARSE_ANCHOR_BITS else 6
            distance = (int(current, 16) ^ int(icon, 16)).bit_count()
            if bits < MIN_ANCHOR_BITS or distance > limit:
                diagnostic.update(reason="icon_changed", distance=distance, threshold=limit)
                return None
        elif node is not match_ax(selector, obs):
            diagnostic.update(reason="index_mismatch_without_icon")
            return None
        # Preserve the learned hit. Editors still need their current viewport and word checks.
        target = ax_target(node, obs, step["action"], None if node["role"] in TEXT_INPUTS else point)
        return target if target and safe_press_point(target, obs) else None

    def prior_drag(self, step):
        return prior_drag(self.skill["steps"], step, self.corrections)

    def with_trim_target(self, step, proof):
        """Recover a snapped target from the nearest earlier measured trim
        on this ruler. A label-only ruler at zero cannot supply this scale.
        """
        prior = self.prior_drag(step)
        if not prior or not prior.get("to_offset") or not prior.get("relative_window_xy"):
            return proof
        trim = self.context.get("media_edges", {}).get(prior["step_id"])
        if "trimmed" in proof:
            return snapped_target(proof, trim) or proof
        if not trim and proof.get("ring_only"):
            # Only an independently compiled corner can use a prior
            # horizontal release without a saved trim ruler.
            frame = proof["frame"]
            x, y = prior["relative_window_xy"]
            delta = prior["to_offset"]
            release = x * frame["w"] + delta["dx"]
            if (
                abs(delta["dy"]) <= 1 and 0 < y * frame["h"] - proof["top"] < 85
                and abs(proof["edge"] - release) <= min(1.5, abs(proof["scale"]) * 0.07)
            ):
                return proof | {"trim_target": release}
        if not trim or trim["approach"] or not trim.get("head"):
            return proof
        aim = trim["origin"] + trim["head"] * trim["scale"]
        release = prior["relative_window_xy"][0] * trim["frame"]["w"] + prior["to_offset"]["dx"]
        if (
            abs(aim - release) <= 1 and abs(proof["edge"] - aim) <= 2
            and abs(proof["origin"] - trim["origin"]) <= 1
            and abs(proof["cross"] - proof["frame"]["y"] - (trim["cross"] - trim["frame"]["y"])) <= 2
        ):
            return proof | {"trim_target": aim}
        return proof

    def found_row(self, step, obs):
        """The step, with a control that several rows have pointed at the learned row. None when no
        row, or more than one, says what that row said, or the control is gone: the first "Open",
        or whatever is now where the row was, is then no answer."""
        learned = self.context.get("list_rows", {}).get(step.get("step_id"))
        selector = step.get("ax_selector")
        if not selector or step["action"] not in {"click", "double_click", "right_click"}:
            return step
        group = selector_candidates(selector, obs)
        near = without_copies(group, obs)
        values = self.context.get("defaults", {}) | self.run.options.get("parameters", {})
        label, prompt = step.get("label") or "", self.run.options.get("prompt") or ""

        def named(word, *said):
            """The row's word in what this click is about; in the whole task only one that names a thing
            ("INV-1042", "Rome guide"): it may say "billing" for another step."""
            tell = [prompt] if " " in word or re.search(r"\d", word) else []
            boundary = label_boundary(word)
            return any(re.search(boundary, t, re.IGNORECASE) for t in (label, *said, *tell))

        def at(node):
            index = next(i for i, n in enumerate(group) if n is node)
            return step | {"ax_selector": selector | {"index": index}}

        if not learned:
            # Learned before rows were kept: the task's own words may name one, "Open invoice INV-1042".
            mine = named_rows(near, obs, named) if len(near) > 1 else []
            return at(mine[0]) if len(mine) == 1 else step
        words, changed = learned["words"], []
        if pairs := label_bindings(self.context, values):
            # Another value this time: its row says that value, and nothing else of the learned row.
            bound = [bind_label({"label": w}, pairs)["label"] for w in words]
            if changed := [new for new, old in zip(bound, words, strict=True) if new != old]:
                words = changed
        if len(near) == 1 and not learned["twins"] and not another_row(near[0], words, obs, changed):
            return step  # its own name tells it apart
        mine = in_row(group, words, obs)
        if not mine and (typed := self.searched_anew(step, values)):
            # Another search has other rows: the only one, the one the task names, or the first when
            # the task says so. Otherwise which one is a question, not a guess.
            mine = near if len(near) == 1 else named_rows(near, obs, lambda word: named(word, *typed))
            if not mine and not selector.get("index") and (FIRST.search(label) or OPEN_FIRST.search(prompt)):
                mine = near[:1]
        return at(mine[0]) if len(mine) == 1 else None

    def searched_anew(self, step, values):
        """What was typed right before the step (and Return), when it went into a search field and is
        not the learned value; else []."""
        steps = ordered_steps(self.skill["steps"])
        ids = [s["step_id"] for s in steps]
        before = steps[: ids.index(step["step_id"])] if step["step_id"] in ids else []
        while before and before[-1]["action"] == "hotkey" and presses_return(before[-1]):
            before.pop()
        if not before or before[-1]["action"] != "type":
            return []
        field = before[-1].get("ax_selector") or {}
        names = [before[-1].get("label"), *(v for v in field.values() if isinstance(v, str))]
        if len(before) > 1 and before[-2]["action"] == "click":  # it put the caret there
            field = before[-2].get("ax_selector") or {}
            names += [before[-2].get("label"), *(v for v in field.values() if isinstance(v, str))]
        if not SEARCHES.search(" ".join(filter(None, names))):
            return []
        learned = self.context.get("learned_parameters", {}) | self.context.get("defaults", {})
        typed = re.findall(r"\{\{([^{}]+)\}\}", before[-1].get("text") or "")
        if all(values.get(name) == learned.get(name) for name in typed):
            return []
        return [values[name] for name in typed if isinstance(values.get(name), str)]

    def shown(self, step, obs):
        """The step's control is in the look, in its own row."""
        placed = self.found_row(step, obs)
        return placed is not None and bool(match_ax(placed["ax_selector"], obs))

    async def find_again(self, move):
        """The step's own control on a new look, after a click that was not sent because the
        screen changed under it. Without a model call, and only by what the control is."""
        run, step = self.run, move.step
        await run.refresh(["ax_tree"])
        target = await self.live_target(step, run.options["selector_signals"])
        if self.in_the_way(run.obs, step["step_id"]):
            return None  # a dialog came up: the usual handling, not a click behind it
        if target is None or target.signal != "ax" or target.node is None:
            return None
        return move_for(step, target, run.obs, move.preview["index"])

    def target(self, step, allowed, *, checking_reveal=False):
        obs = self.run.obs
        key = step.get("step_id")
        diagnostic = self.failures[key] = dict(method="ax", reason="no_match")
        if forced := self.context.get("model_steps", {}).get(key):
            # Round 27 (D3): nothing learned for this step was verified. Only a repair on the
            # current screen may act it.
            diagnostic.update(method="forced", reason=forced)
            return None
        revealed = self.reveals.get(key, {})
        if revealed and not checking_reveal:
            # A preview, dismissal or healing retry must not bypass the image check.
            return None
        if not complete_tree(obs):
            return None
        if not self.required_owners_present(obs, key):
            return None
        if step["action"] == "scroll":
            return self.scroll_target(step, allowed, None)
        if step["action"] == "type" and self.in_the_way(obs, step["step_id"]):
            return None
        guard = self.context.get("pointer_frames", {}).get(key)
        framed = (
            "ax" in allowed and step["action"] in {"click", "double_click", "right_click"}
            and not revealed and (guard or weak_selector(step.get("ax_selector")))
        )
        estimate = None
        if step["action"] == "drag" and key not in self.regrips and (source := self.corrections.get(key)):
            if key in self.edge_corrections:
                diagnostic.update(method="edge_anchor", reason="grip_not_verified")
                if "phash" not in allowed:
                    return None
                allowed = ["phash"]
            else:
                diagnostic.update(method="measured_landing", reason="grip_not_verified")
            estimate = self.verify_corrective_grip(step, source)
            if estimate is None:
                return None
        proof = self.context.get("media_edges", {}).get(step.get("step_id"))
        if proof and not estimate:
            diagnostic.update(method="media_edge", reason="edge_or_ruler_not_verified")
            if not obs.get("window_frame") or "relative_xy" not in allowed:
                return None
            if not step.get("relative_window_xy") or (step["action"] == "drag" and not step.get("to_offset")):
                return None
            expected = global_point(window(obs), *step["relative_window_xy"])
            if proof["approach"] and "top" not in proof:
                # Older skills stored the last hover inset, sometimes on the
                # trim strip. Recover the actual revealed grip's inset instead.
                for hover, drag in pairwise(self.skill["steps"]):
                    if hover["step_id"] == key and drag["step_id"] in self.context.get("ring_grips", ()):
                        if not drag.get("relative_window_xy"):
                            return None
                        x, _ = global_point(proof["frame"], *drag["relative_window_xy"])
                        # The legacy hover could be on the trim strip. Compare
                        # the recovered grip height to the learned drag height.
                        expected = global_point(window(obs), *drag["relative_window_xy"])
                        inset = x - proof["frame"]["x"] - proof["edge"]
                        if not -14 <= inset < 0:
                            return None
                        proof = proof | {"inset": inset}
                        break
            if proof["approach"]:
                proof = self.with_trim_target(step, proof)
                if "trimmed" in proof and "trim_target" not in proof:
                    return None
            point = locate_edge(obs, expected, proof)
            if not point or drag_hit(obs, *point):
                return None
            target = Target(*point, signal="relative_xy", media_edge=proof)
            if step["action"] == "drag":
                offset = step["to_offset"]
                x, y = point[0] + offset["dx"], point[1] + offset["dy"]
                target.drop = Target(x, y, drag_hit(obs, x, y), "relative_xy")
                if not final_press_matches(target, obs, None, None) or not final_press_matches(
                    target.drop, obs, None, target.drop.node
                ):
                    return None
        elif (
            (item := self.context.get("item_points", {}).get(key)) and not estimate and not revealed
            and step["action"] in {"click", "double_click", "right_click", "drag"}
            and not step.get("ax_selector") and "relative_xy" in allowed and obs.get("window_frame")
        ):
            # Round 28 (D3): a press on a timeline item is placed on this episode's item, found on
            # its track by the ruler and its own ends. Its footage, which changes every week, is
            # never compared. No item there, another track or another duration: a repair.
            diagnostic.update(method="timeline_item", reason="item_not_verified")
            located = locate_item_point(obs, item)
            if not located or drag_hit(obs, *located) or self.in_the_way(obs, key):
                return None
            target = Target(*located, signal="relative_xy")
            if step["action"] != "drag":
                return target
            if not step.get("to_offset"):
                return None
            x, y = located[0] + step["to_offset"]["dx"], located[1] + step["to_offset"]["dy"]
            target.drop = Target(x, y, drag_hit(obs, x, y), "relative_xy")
            # As for an edge drag: neither end may land on a control (Gemini r28).
            if not final_press_matches(target, obs, None, None) or not final_press_matches(
                target.drop, obs, None, target.drop.node
            ):
                return None
            proof = item
        elif framed:
            target = self.framed_target(step, guard, diagnostic)
        else:
            placed = self.found_row(step, obs) if "ax" in allowed else step
            if placed is None:
                diagnostic.update(reason="row_not_found")
                return None  # a picture or a place cannot tell the rows apart either
            target = resolve(placed, obs, allowed)
            if target and target.signal == "phash":
                diagnostic.update(method="phash", reason="unverified_hit", matched_point=[target.x, target.y])
        if step["action"] == "drag":
            if estimate and target:
                # A nearby similar patch can win the hash search. The measurement verifies
                # only the learned grip, never a distant visual or AX match.
                if math.dist((target.x, target.y), estimate) > REPLAY_GRIP_TOLERANCE_PT:
                    if target.signal != "phash" or "relative_xy" not in allowed:
                        return None
                    target = resolve(step | {"visual_anchor_phash": None}, obs, allowed)
                if target and target.signal == "relative_xy":
                    target.node = drag_hit(obs, target.x, target.y)
                    prior = self.context.get("media_edges", {}).get(source)
                    if prior and not target.node and step.get("to_offset") and not revealed:
                        # Bind the measured correction to this episode's new edge.
                        target.media_edge = learn_edge(
                            obs, (target.x, target.y), approach=False, source=prior
                        )
                        if target.media_edge:
                            target.media_edge["correction"] = True
            if not drag_visible(target, obs, self.run.session.hello.get("screens", [])):
                return None
            if self.in_the_way(obs, step["step_id"]):
                return None
            grip_checked = "start" in revealed or estimate is not None or bool(proof)
            drop_checked = "drop" in revealed or (grip_checked and step.get("to_offset"))
            for point, key, checked in (
                (target, "ax_selector", grip_checked), (target.drop, "to_ax_selector", drop_checked)
            ):
                if (
                    point.signal == "relative_xy" and self.run.options["allow_heal"]
                    and len(allowed) > 1 and not checked
                ):
                    return None
                if selector := step.get(key):
                    hit = point.node or drag_hit(obs, point.x, point.y)
                    visual = point.signal == "phash" or (estimate and point.signal == "relative_xy")
                    if visual and hit is None and not table(obs):
                        continue  # The image is the only available signal on a custom canvas.
                    if (visual or point.signal != "relative_xy") and (
                        not compatible_target(selector, hit, obs)
                        or (visual and not button_identity(selector, hit))
                    ):
                        return None
            return target
        if step["action"] == "hover":
            return None if self.in_the_way(obs, step["step_id"]) else target
        selector = self.pointer_selector(step)
        # A refused flat anchor leaves its position. Check that position as a picture match would
        # have been checked (review of the full-haiku-38 fixes: with repairs off, a blank "Project
        # Name" anchor fell through to the position, which is now the Description field). The
        # relative-only ablation still never verifies.
        visual = target is not None and (
            target.signal == "phash"
            or (target.signal == "relative_xy" and "phash" in allowed and flat_anchor(step))
        )
        if (
            visual
            and selector.get("role") in INTERACTIVE | TEXT_INPUTS | BUTTONS | TOGGLES
        ):
            # A blank text field can fingerprint like empty canvas or the browser address bar.
            # If AX can see controls, a visual hit must land in a compatible control and context.
            # A plain position fallback is not checked: rule 7 of agent-core/CLAUDE.md (relative_xy
            # clicks "with no verification"); with repairs on, a mixed-signal replay never clicks
            # one (below), and with repairs off that blind guess is what the ablation measures.
            hit = repair_hit(target, obs, selector)
            roles = selector.get("ancestor_roles") or []
            if (
                not compatible_target(selector, hit, obs)
                or not field_identity(selector, hit)
                or not button_identity(selector, hit)
                or (roles and [n["role"] for n in ancestors(hit, obs)][: len(roles)] != roles)
            ):
                if selector["role"] in TEXT_INPUTS:
                    return None
                target = resolve(step, obs, ["relative_xy"]) if "relative_xy" in allowed else None
            else:
                target.node = hit
        if target and visual and not selector.get("role"):
            # A step learned on a label's own text must find that text at the point: a picture match
            # holds the start of "Sort Lines Ascending" for "Sort Lines Descending" too (Codex, round
            # 29). Else the step is repaired.
            if (
                self.context.get("read_labels", {}).get(step["step_id"])
                and "ax" in allowed
                and not reads_label(obs, target.x, target.y, self.learned_label(step))
            ):
                return None
            if "page" in selector:
                hit = repair_hit(target, obs)
                parents = {n["idx"]: n for n in nodes(obs) if "idx" in n}
                if not hit or in_web_area(hit, parents) != selector["page"]:
                    return None
            # An ungrounded cold click has no field identity to compare against.
            if step["step_id"] in self.unbound_field_clicks or any(
                n["role"] in TEXT_INPUTS and inside(n.get("frame"), target.x, target.y) for n in nodes(obs)
            ):
                return None
        if target and selector.get("role") == "AXTextArea" and "ax" in allowed:
            point = step.get("relative_window_xy")
            positions = self.context.get("text_area_points", {})
            if point and positions.get(step["step_id"], True):
                if target.signal != "ax":
                    return None
                # full-haiku-39, VS Code edit JSON, moved: the window shrank and the line stayed,
                # so the word's window fraction fell 12 points above it. The same text keeps the
                # word at the same place in its text area.
                evidence = self.context.get("text_area_offsets", {}).get(step["step_id"])
                if word_evidence(evidence):
                    # The word's text was recorded: other text or another size is a repair, never
                    # a guess by window fraction, which could land on another word (Codex).
                    word = offset_point(evidence, target.node)
                    if not word:
                        return None
                    x, y = word
                elif not obs.get("window_frame"):
                    return None
                else:
                    x, y = global_point(window(obs), *point)
                # Inside the line and inside the window (a clipped text area; Codex).
                if not obs.get("window_frame") or not inside(window(obs), x, y):
                    return None
                if not inside(target.node["frame"], x, y):
                    return None
                target = ax_target(target.node, obs, step["action"], (x, y))
        if target and target.signal == "ax" and not compatible_target(selector, target.node, obs):
            return None
        if (
            target and target.signal == "relative_xy" and self.run.options["allow_heal"]
            and len(allowed) != 1 and not revealed
        ):
            return None
        # A coordinate fallback can hit the sheet covering an absent control.
        # The relative-only ablation intentionally never verifies the target.
        if (
            target
            and target.signal in {"phash", "relative_xy"}
            and "ax" in allowed
            and step.get("ax_selector")
        ):
            if self.in_the_way(obs, step["step_id"]):
                return None
        return target

    def after_typing_step(self, step):
        """The skill's own step right after a typing step: not a saved recovery (Codex, thirteenth
        round: a saved dismissal's own sheet counted as a dialog in its way)."""
        own = {s["step_id"] for s in self.skill.get("steps", [])}
        return self.after_typing and step.get("step_id") in own

    async def live_target(self, step, allowed):
        target = await self.resolve_live(step, allowed)
        if target is None and step["action"] == "drag":
            key = step["step_id"]
            proof = self.context.get("media_edges", {}).get(key)
            if (
                proof and not proof["approach"] and "relative_xy" in allowed
                and self.failures.get(key, {}).get("reason") == "edge_or_ruler_not_verified"
                and self.required_owners_present(self.run.obs, key) and not self.in_the_way(self.run.obs, key)
            ):
                target = await self.recheck_trim(step, allowed)
        if step["action"] == "hotkey":
            # A dismissal has its own exact dialog set, even in older skills
            # without a separate baseline. Recheck after any focus refresh.
            guard = self.context.get("dismiss_if_present", {}).get(step["step_id"])
            if guard:
                if not keyboard_dismissal_fits(self.run.obs, {tuple(d) for d in guard}):
                    raise CoreError("DIALOG_STILL_PRESENT")
                return target
        if target is None or step["action"] == "type" or (
            not self.after_typing_step(step) and target.signal != "phash"
        ):
            return target
        # Codex, twelfth to fifteenth rounds: a dialog that came up after the typing held a
        # same-named button, covered an image-grounded target, or would take a key such as Tab.
        # With a dialog the step was not learned with in the look the target came from, no
        # target: the repair decides.
        if self.in_the_way(self.run.obs, step["step_id"]):
            return None
        return target

    async def recheck_trim(self, step, allowed):
        """Give a late timeline redraw one more settled look before requesting model repair."""
        from handiwork_core.runner import log_event

        run, key = self.run, step["step_id"]
        before = run.obs
        run.check_plan()
        await run.refresh(["ax_tree", "window"])
        run.check_plan()
        if not same_look(before, run.obs) or before.get("page_origin") != run.obs.get("page_origin"):
            raise CoreError("FOCUS_CHANGED")
        target = None
        if run.obs.get("window_b64") and self.required_owners_present(run.obs, key) and not self.in_the_way(
            run.obs, key
        ):
            # No action has been sent. Verify the full edge, ruler, playhead and both
            # endpoints again. Any newly resolved drag needs its own preview.
            target = self.target(step, allowed)
            if target is not None:
                run.approved.pop(key, None)
        log_event("trim_recheck", run_id=run.result["run_id"], step_id=key, resolved=target is not None)
        return target

    async def resolve_live(self, step, allowed):
        run = self.run
        if step["action"] in {"type", "hotkey"}:
            if not run.fresh or run.obs.get("ax_tree_json") is None:
                await run.refresh(["ax_tree"])
            await run.settle_tree(["ax_tree"])
            require_tree(run.obs)
        if step["action"] in POINTER:
            after_typing = self.after_typing_step(step)
            visual = "phash" in allowed and step.get("visual_anchor_phash") and step.get("relative_window_xy")
            can_match_ax = "ax" in allowed and step.get("ax_selector")
            if not run.fresh:
                if (visual or structural_target(self.context, step, allowed)) and not can_match_ax:
                    await run.refresh(["ax_tree", "window"])
                    await run.settle_tree(["ax_tree", "window"])
                    return self.target(step, allowed)
                await run.refresh(["ax_tree"])
            await run.settle_tree(["ax_tree"])
            learned = {tuple(d) for d in self.learned_dialogs(step.get("step_id"))}
            missing = learned and not learned <= dialogs(run.obs)
            # A match while the step's learned dialog is missing is the window's own control of
            # that name, not the step's (Codex, fourteenth round): wait for the dialog first.
            if can_match_ax and (missing or not self.shown(step, run.obs)):
                # full-haiku-30 and -32, Dock: System Settings publishes a pane's tree a moment
                # after the click that opened it. Read again before pixels or a repair.
                # full-haiku-41, Hot Corners: its sheet reached the tree 2 to 3 s after the click,
                # and the picture, taken mid-animation, put the pop-up 18 points low. A dialog
                # the step was learned in and the tree does not show yet gets the longer wait.
                wait = DIALOG_WAIT_S if missing else SELECTOR_WAIT_S
                if after_typing:
                    # chrome-focus-42e: the toggle step looked for its target 1 s after the search
                    # box was given its name, before Chrome listed it, and the replay failed.
                    wait = max(wait, TYPED_RESULT_WAIT_S)
                deadline = time.monotonic() + wait
                for _ in range(math.ceil(wait / 0.2)):
                    if time.monotonic() >= deadline:
                        break
                    await asyncio.sleep(0.2)
                    await run.refresh(["ax_tree"])
                    if after_typing:
                        run.check_plan()  # an Esc during the longer wait stops it (Codex)
                    # While that dialog is missing, a match elsewhere (a window's own OK, shown
                    # first) does not end the wait: the dialog's control is the step's (Codex).
                    if self.shown(step, run.obs) and (
                        not missing or learned <= dialogs(run.obs)
                    ):
                        break
            need_image = bool(visual and not (can_match_ax and self.shown(step, run.obs)))
            # A press placed on a timeline item or a media edge is found on the window image,
            # with or without a picture anchor (Gemini r28: phash off left it without one).
            need_image |= structural_target(self.context, step, allowed)
            if step["action"] == "drag" and "phash" in allowed and step.get("to_visual_anchor_phash"):
                need_image |= not ("ax" in allowed and match_ax(step.get("to_ax_selector"), run.obs))
            icon = self.context.get("pointer_frames", {}).get(step["step_id"], {}).get("icon")
            if can_match_ax and icon and not run.obs.get("window_b64"):
                await run.refresh(["ax_tree", "window"])
                await run.settle_tree(["ax_tree", "window"])
            elif need_image and not run.obs.get("window_b64"):
                previous = run.obs
                await run.refresh(["ax_tree", "window"])
                if not same_look(previous, run.obs):
                    await run.refresh(["ax_tree", "window"])
                await run.settle_tree(["ax_tree", "window"])
        return self.target(step, allowed)

    def skip_dismissal(self, step):
        guard = self.context.get("dismiss_if_present", {}).get(step["step_id"])
        if not guard or not complete_tree(self.run.obs):
            return False
        return not (dialogs(self.run.obs) & {tuple(d) for d in guard})

    async def verify_end(self, step, index):
        if "end_dialogs" not in self.context:
            if self.context.get("requires_end_check"):
                raise CoreError("MISSING_AX_TREE")
            return  # Recordings and older skills have no observed end baseline.
        run = self.run
        await asyncio.sleep(0.2)  # Save can acknowledge before the replacement sheet appears.
        await run.refresh(["ax_tree"])
        await run.settle_tree(["ax_tree"])
        run.check_plan()
        require_tree(run.obs)
        expected = {tuple(d) for d in self.context["end_dialogs"]}
        blockers = dialogs(run.obs) - expected
        if not blockers:
            return
        saved = self.context.get("end_recovery")
        verified = await self.dismiss_blockers(step, index, blockers, saved, expected=expected)
        if not complete_tree(run.obs) or dialogs(run.obs) - expected:
            raise CoreError("POSTCONDITION_FAILED")
        if verified and verified != saved:
            self.context["end_recovery"] = verified
            self.save_heal()

    def interior_grip(self, step, entry, learned):
        """A correction follows a successful ring drag and a new hover.
        Anchor to that same track, but require a fresh ring at the learned
        landing. Never assume the release point is where the handle landed.
        """
        key, before, grip = self.last_ring
        proof = grip.media_edge
        if (
            not proof or not same_look(before, self.run.obs)
            or entry.action.get("depends_on") != [key]
            or step.get("depends_on") != [entry.action["step_id"]]
            or not step.get("to_offset") or not step.get("relative_window_xy")
            or not grip.drop or grip.drop.x >= grip.x or step["to_offset"]["dx"] >= 0
        ):
            return None
        frame = window(self.run.obs)
        x, y = global_point(frame, *step["relative_window_xy"])
        if learned:
            x, y = frame["x"] + learned["x"], frame["y"] + learned["y"]
        inset = x - frame["x"] - proof["edge"]
        if not (
            -48 <= inset < -14 and grip.drop.x < x < grip.x
            and abs(y - grip.y) <= 4
            and math.dist((x, y), (entry.target.x, entry.target.y)) <= (
                learned["ring_size"][0] / 2 + 0.5 if learned else 5
            )
        ):
            return None
        # matching_edge adds the live top, including any vertical shift.
        result = proof | dict(interior=True, inset=inset, down=proof.get("down", 6))
        if learned:
            result["ring_size"] = learned["ring_size"]
        else:
            result["ring_size"] = [grip.reveal_box["w"], grip.reveal_box["h"]]
        return result, (x, grip.y)

    def ring_retry_basis(self, step, entry, learned, allowed):
        """Everything a regrip needs that another hover cannot supply: the
        verified prior ring drag, its dependencies and its measured landing.
        """
        if not self.last_ring or "relative_xy" not in allowed or not step.get("relative_window_xy"):
            return None
        key, before, grip = self.last_ring
        shown = self.run.obs
        # A direct regrip (attempt 29) pressed right after the ring drag: its reveal hover is the
        # one regrip_reveal synthesized, and the step itself depends on the ring drag.
        exposed_by = key if learned.get("direct") else entry.action["step_id"]
        if (
            key != learned["source"] or not grip.media_edge or not same_look(before, shown)
            or entry.action.get("depends_on") != [key] or step.get("depends_on") != [exposed_by]
            or not step.get("to_offset") or step.get("ax_selector")
        ):
            return None
        frame = window(shown)
        point = global_point(frame, *step["relative_window_xy"])
        landing = measure_landing(before, entry.observation, grip, for_verification=True)
        source = grip.media_edge
        if "x" in learned:
            # A handle gripped by its revealed mark: aim from this episode's
            # landing, never from the learned absolute press.
            if not landing or not landing.edge:
                return None
            point = landed_ring_aim(landing, frame, learned)
        if not regrip_landing(source, landing, entry.target, entry.observation, frame, point, learned):
            return None
        # A ring already in the pre-hover baseline is never newly revealed,
        # so no later hover can verify it.
        if ring_at(entry.observation, point):
            return None
        return grip, point, landing

    def retry_ring_target(self, step, entry, learned, allowed, samples=None):
        from handiwork_core.runner import same_hover_view

        basis = self.ring_retry_basis(step, entry, learned, allowed)
        if not basis:
            return None
        grip, aim, landing = basis
        shown = self.run.obs
        for sample in [shown, *(obs for _, obs in reversed(samples or ()))]:
            if not same_hover_view(sample, shown):
                continue
            point = aim
            if "x" in learned:
                # Grip the live rim's centre, found near the landing's aim.
                rim = landed_ring(entry.observation, sample, aim, learned)
                if not rim:
                    # A live rim anywhere landed_ring looked (two rims, or one
                    # already there) is never replaced by an older phase
                    # (Gemini r24: the aim alone missed rims 4.5 to 7 pt off).
                    if sample is shown and samples and any(
                        ring_at(shown, seed) for seed in landed_ring_seeds(aim, learned)
                    ):
                        return None
                    continue
                point = center(rim)
            check = verified_regrip(
                grip.media_edge, landing, entry.target, entry.observation, sample, point, learned
            )
            if not check:
                # Never replace a conflicting live fit with an older phase.
                if sample is shown and samples and ring_at(shown, point):
                    return None
                continue
            proof, box = check
            if sample is not shown:
                # Only borrow the rim. The current episode's edge, duration,
                # press pixels and surrounding track must still agree.
                corner = locate_edge(shown, point, proof)
                prior = locate_edge(sample, point, proof)
                if (
                    not corner or math.dist(corner, point) > 1
                    or not prior or math.dist(prior, corner) > 1
                    or not inside_corner(center(box), corner, proof)
                    or not ring_context_matches(
                        decode_image(sample.get("window_b64")), decode_image(shown.get("window_b64")),
                        window(shown), point,
                    )
                ):
                    continue
            break
        else:
            return None
        target = self.target(step, ["relative_xy"], checking_reveal=True)
        if target and "x" in learned:
            # Keep the learned travel from the live grip.
            offset = step["to_offset"]
            target.x, target.y = point
            target.drop = Target(point[0] + offset["dx"], point[1] + offset["dy"], None, "relative_xy")
            target.drop.node = drag_hit(shown, target.drop.x, target.drop.y)
        if not target or drag_hit(shown, *point) or target.drop.node:
            return None
        target.ring_grip = True
        target.media_edge = proof
        if self.match_reveal(step, target, self.reveals[step["step_id"]], None, ring_box=box):
            return target
        return None

    def regrip_hover(self, step, learned, allowed):
        """The hover a direct regrip needs (attempt 29 s13): at the hover-only handle where this
        episode's ring drag measured it landed, with the learned offset from that edge. Only after
        the verified ring drag it corrects, on the same look, with nothing shown there yet.
        """
        run = self.run
        if not self.last_ring or "relative_xy" not in allowed or not step.get("relative_window_xy"):
            return None
        key, before, grip = self.last_ring
        shown = run.obs
        if (
            key != learned["source"] or step.get("depends_on") != [key] or not grip.media_edge
            or not step.get("to_offset") or step.get("ax_selector") or not same_look(before, shown)
        ):
            return None
        landing = measure_landing(before, shown, grip, for_verification=True)
        if not landing or not landing.edge:
            return None
        frame = window(shown)
        aim = landed_ring_aim(landing, frame, learned)
        if ring_at(shown, aim) or drag_hit(shown, *aim):
            return None  # A ring already shown there is never newly revealed by the hover.
        if (
            not holds_point(frame, *aim)
            or not regrip_landing(grip.media_edge, landing, Target(*aim), shown, frame, aim, learned)
            or (landing.ruler and landing.ruler.duration != learned["duration"])
        ):
            # Gemini r27 should-fix 1: no hover can mend another track, place or duration, so
            # none is sent there (the regrip itself would refuse right after it).
            return None
        steps = self.skill.get("steps", [])
        i = next((j for j, s in enumerate(steps) if s["step_id"] == key), 0)
        exposing = steps[i - 1] if i and steps[i - 1]["action"] == "hover" else {}
        hover = dict(
            step_id=step["step_id"] + "_regrip", action="hover",
            label=f"Reveal {learned.get('dragged') or 'the handle'} where the last drag left it",
            relative_window_xy=list(fractions(frame, *aim)), ax_selector=None,
            duration_ms=exposing.get("duration_ms", 300), depends_on=[key], risk_level="safe",
            helper=True,  # previewed and logged, but not one of the task's steps (max_steps)
        )
        return hover, Target(*aim, None, "relative_xy")

    async def regrip_reveal(self, step, learned, allowed, index):
        """Dwell where the handle landed, previewed and consented like any step, and return the
        same (baseline, live hover) reference a learned hover leaves for revealed_target."""
        run = self.run
        made = await asyncio.to_thread(self.regrip_hover, step, learned, allowed)
        if not made:
            return None
        hover, target = made
        baseline = run.obs
        entry = Trace(hover, baseline, target)
        try:
            move = move_for(hover, target, baseline, index)
            await run.execute(move, "compiled", "relative_xy", live_entry=entry)
        except CoreError as exc:
            if str(exc) != "GESTURE_CHANGED":
                raise
            return None
        await run.refresh(["ax_tree", "window"])
        await run.settle_tree(["ax_tree", "window"])
        return baseline, entry

    async def revealed_target(self, step, expected, allowed, index, *, redwell=True):
        """Give a late control one more dwell, retaining both original references."""
        run = self.run
        reference, self.hover_reference = self.hover_reference, None
        learned = self.regrips.get(step["step_id"])
        if not reference and learned and learned.get("direct") and redwell:
            # Only replay's own resolution reveals; a repair's retry (redwell False) never sends
            # another regrip hover (Gemini r27 should-fix 1).
            reference = await self.regrip_reveal(step, learned, allowed, index)
        if not reference:
            return None
        self.reveal_stash[step["step_id"]] = reference, self.last_ring
        baseline, entry = reference
        sample_entry = entry
        for attempt in range(2 if redwell else 1):
            if attempt:
                # A second hover can only repaint the rim. It cannot supply a
                # missing prior ring drag, dependency or verified landing.
                if learned and not await asyncio.to_thread(
                    self.ring_retry_basis, step, entry, learned, allowed
                ):
                    return None
                retry = entry.action | {"step_id": entry.action["step_id"] + "_redwell"}
                move = move_for(retry, entry.target, run.obs, index)
                sample_entry = Trace(retry, run.obs, entry.target)
                try:
                    await run.execute(move, "compiled", entry.target.signal, live_entry=sample_entry)
                except CoreError as exc:
                    if str(exc) != "GESTURE_CHANGED":
                        raise
                    return None
                await run.refresh(["ax_tree", "window"])
                await run.settle_tree(["ax_tree", "window"])
            if self.in_the_way(run.obs, step["step_id"]) or not same_look(entry.observation, run.obs):
                return None
            if learned:
                target = await asyncio.to_thread(
                    self.retry_ring_target, step, entry, learned, allowed, sample_entry.pulse_samples
                )
                if target:
                    return target
                continue
            proof = entry.target.media_edge
            point = entry.target.x, entry.target.y
            known = proof and step["step_id"] in self.context.get("ring_grips", ())
            correction = self.context.get("ring_corrections", {}).get(step["step_id"])
            if not known and self.last_ring and "start" in expected:
                if interior := self.interior_grip(step, entry, correction):
                    proof, point = interior
                    known = True
            if correction and not known:
                return None
            unverified_corner = False
            if not known and step.get("to_offset") and step.get("relative_window_xy") and "start" in expected:
                frame = window(baseline)
                mark = global_point(frame, *step["relative_window_xy"])
                prior = self.prior_drag(entry.action)
                trim = prior and self.context.get("media_edges", {}).get(prior["step_id"])
                proof = None
                if trim and not trim["approach"]:
                    proof = learn_edge(baseline, mark, approach=True, ring_only=True, alignment=trim)
                if proof:
                    proof = self.with_trim_target(entry.action, proof)
                    proof["down"] = mark[1] - frame["y"] - proof["top"]
                    if (
                        "trim_target" not in proof
                        or abs(proof["edge"] - proof["trim_target"]) > min(1.5, abs(proof["scale"]) * 0.07)
                        or not inside_corner(mark, mark, proof)
                    ):
                        proof = None
                if not proof:
                    # A generic diff can also fit the very same failed ring.
                    # Classify it only for exclusion, never for authorization.
                    unverified_corner = bool(
                        trim or learn_edge(baseline, mark, approach=True, ring_only=True)
                    )
                if proof:
                    # A clipped diff can bias both coordinates. When the
                    # learned hover lies inside that box, use the horizontal
                    # midpoint and the legacy 6 pt inset from the verified top.
                    # Neither coordinate comes from the current pulse.
                    if (
                        math.dist(mark, point) <= min(expected["start"]) / 2
                        and abs(proof["down"] - 6) <= 3
                    ):
                        point = ((point[0] + mark[0]) / 2, frame["y"] + proof["top"] + 6)
                        proof.update(inset=point[0] - frame["x"] - proof["edge"], down=6)
                    else:
                        point = mark
            if known or (proof and proof.get("ring_only")):
                # Compare only this episode's before/after pair. A redwell
                # must not substitute an already pulsing frame as the baseline.
                image = decode_image(run.obs.get("window_b64"))
                if proof.get("interior"):
                    corner = locate_edge(run.obs, point, proof)
                else:
                    corner = matching_edge(image, window(run.obs), point, proof)
                if corner and math.dist(corner, point) <= 1 and not ring_at(entry.observation, point):
                    from handiwork_core.runner import same_hover_view

                    samples = sample_entry.pulse_samples or []
                    for sample in [run.obs, *(obs for _, obs in reversed(samples))]:
                        if not same_hover_view(sample, run.obs):
                            continue
                        box = new_ring(baseline, sample, point)
                        if (
                            not box or math.dist(center(box), point) > 2.5
                            or not inside_corner(center(box), corner, proof)
                        ):
                            continue
                        if sample is not run.obs:
                            prior = decode_image(sample.get("window_b64"))
                            edge = matching_edge(prior, window(sample), point, proof)
                            if (
                                not edge or math.dist(edge, corner) > 1
                                or not inside_corner(center(box), edge, proof)
                                or not ring_context_matches(prior, image, window(sample), center(box))
                            ):
                                continue
                        target = self.target(step, ["relative_xy"], checking_reveal=True)
                        if "relative_xy" in allowed and target:
                            target.ring_grip = True
                            target.media_edge = proof | {"aim": point}
                            if self.match_reveal(step, target, expected, None, ring_box=box):
                                return target
            else:
                found = await asyncio.to_thread(
                    hover_reveal, baseline, run.obs, entry.target, previous=entry.observation
                )
                if found and found.boxes:
                    target = self.target(step, allowed, checking_reveal=True)
                    if target and self.match_reveal(step, target, expected, found):
                        if not unverified_corner or not ring_at(run.obs, (target.x, target.y)):
                            return target
        return None

    def match_reveal(self, step, target, expected, found, *, ring_box=None):
        obs = self.run.obs
        for name, size in expected.items():
            point = target if name == "start" else target.drop
            if ring_box and name == "start":
                proof = (point.media_edge or {}) if point else {}
                legacy = "ring_size" not in proof
                if not point or not fits_ring(
                    ring_box, proof.get("ring_size", size), proof.get("ring_range"), legacy=legacy
                ):
                    return False
                box = ring_box
            else:
                box = point and found and found.match(point, size)
            if not point or not box:
                return False
            point.reveal_box = box
            if step["step_id"] not in self.regrips:
                point.x, point.y = center(box)
            point.node = drag_hit(obs, point.x, point.y)
        if "drop" not in expected and (offset := step.get("to_offset")):
            drop = target.drop
            drop.x, drop.y = target.x + offset["dx"], target.y + offset["dy"]
            drop.node = drag_hit(obs, drop.x, drop.y)
        # Geometry is a proposal. Check the actual controls after *all* adjustments,
        # including a displacement recomputed from the matched grip.
        learned = self.context.get("reveal_hits", {}).get(step["step_id"], {})
        for name, point in (("start", target), ("drop", target.drop)):
            if not point:
                continue
            hit = drag_hit(obs, point.x, point.y)
            # A legacy reveal has no identity for a newly covered control.
            if name not in learned and point.reveal_box and hit and hit["role"] in CONTROL_ROLES:
                return False
            if not final_press_matches(point, obs, learned.get(name, point.node), hit):
                return False
        return not target.drop or drag_visible(target, obs, self.run.session.hello.get("screens", []))

    @staticmethod
    def scroll_title(title):
        # Whitespace and the macOS modified-document marker are presentation.
        return " ".join((title or "").strip().removeprefix("• ").split())

    def scroll_goal(self, goal, candidate, scroll):
        obs = self.run.obs
        if not candidate:
            return False
        for prefix, target in (("", candidate), ("to_", candidate.drop)):
            if not target:
                continue
            point = target.x, target.y
            if target.signal not in {"ax", "phash"} or not visible_point(target.node, obs, point):
                return False
            selector = goal.get(prefix + "ax_selector") or {}
            node = target.node
            if selector:
                if not node and target.signal == "phash":
                    node = match_ax(selector, obs)
                    if not node or not holds_point(node["frame"], *point):
                        return False
                    if not visible_point(node, obs, point):
                        return False
                if not node or node["role"] != selector["role"]:
                    return False
                if selector.get("subrole") and node.get("subrole") != selector["subrole"]:
                    return False
                chain = ancestors(node, obs)
                for key, field in (("ancestor_roles", "role"), ("ancestor_titles", "title")):
                    expected = selector.get(key, [])
                    if len(chain) < len(expected):
                        return False
                    for parent, value in zip(chain, expected, strict=False):
                        actual = parent.get(field)
                        if field == "title" and parent["role"] == "AXWindow":
                            if self.scroll_title(actual) != self.scroll_title(value):
                                return False
                        elif actual != value:
                            return False
            container = scroll.get("ax_selector") or {}
            if not prefix and container.get("role") in SCROLL_CONTAINERS | {"AXWebArea"}:
                owner = match_ax(container, obs)
                if not owner or not holds_point(owner["frame"], *point):
                    return False
                if node and selector.get("ancestor_roles") and owner["role"] in selector["ancestor_roles"]:
                    parents = {n["idx"]: n for n in nodes(obs) if "idx" in n}
                    if owner not in parent_chain(node, parents):
                        return False
        return True

    def scroll_target(self, step, allowed, group):
        obs = self.run.obs
        if not self.required_owners_present(obs, step["step_id"]) or self.in_the_way(obs, step["step_id"]):
            return None
        if "ax" not in allowed:
            return None
        if (step.get("ax_selector") or {}).get("role") in SCROLL_CONTAINERS | {"AXWebArea"}:
            return resolve_point(step, obs, ["ax"])
        frame = obs.get("window_frame")
        if not frame or not step.get("relative_window_xy"):
            return None
        title = group["title"] if group else self.skill.get("window_context")
        if self.scroll_title(title) != self.scroll_title(obs.get("window_title")):
            return None
        if group and any(abs(frame[k] - saved) >= 1 for k, saved in zip("wh", group["size"], strict=True)):
            return None
        x, y = global_point(frame, *step["relative_window_xy"])
        region = row_region(obs, x, y)
        if not region or (group and (
            not group["rows"] or group["rows"][0] != region[0]
            or any(abs(a - b) >= 1 for a, b in zip(group["rows"][1:], region[1:], strict=True))
        )):
            return None
        return Target(x, y, signal="ax")

    async def navigate(self, actions, start, end, allowed):
        """Probe the goal without dispatch. A failed search leaves normal goal repair in charge."""
        from handiwork_core.runner import log_event

        run = self.run
        goal = actions[end]
        first = actions[start]["step_id"]
        group = self.context.get("scroll_groups", {}).get(first)
        if group and (group["goal"] != goal["step_id"] or group["count"] != end - start):
            raise CoreError("POSTCONDITION_FAILED")
        previous = None
        count = end - start
        for n in range(count + 3):
            if not run.fresh or not run.obs.get("window_b64"):
                await run.refresh(["ax_tree", "window"])
            await run.settle_tree(["ax_tree", "window"])
            run.check_plan()
            obs = run.obs
            require_tree(obs)
            if previous and not same_look(previous, obs):
                raise CoreError("FOCUS_CHANGED")
            if not self.in_the_way(obs, goal["step_id"]):
                candidate = self.target(goal, allowed)
                if self.scroll_goal(goal, candidate, actions[start]):
                    if n < count:
                        log_event("scroll_group_skipped", run_id=run.result["run_id"], step_id=first,
                                  goal=goal["step_id"], skipped=count - n)
                    return True
            if n == count + 2 or (previous and unchanged(previous, obs) and (
                not obs.get("window_b64") or not pixels_changed(previous, obs)
            )):
                break
            if n == count and goal["action"] not in POINTER:
                return True
            step = actions[min(start + n, end - 1)]
            target = self.scroll_target(step, allowed, group)
            if not target:
                break
            # Postconditions inferred from transient row labels are not the goal.
            step = {k: v for k, v in step.items() if k != "postcondition_ax_contains"}
            if n >= count:
                step["step_id"] += f"_extra{n - count + 1}"
            previous = obs
            run.limit()
            await run.execute(move_for(step, target, obs, start + n + 1), "compiled", target.signal)
            await run.refresh(["ax_tree", "window"])
        log_event("scroll_group_stopped", run_id=run.result["run_id"], step_id=first, goal=goal["step_id"])

    async def replay(self):
        run, skill, context = self.run, self.skill, self.context
        run.result["skill_id"] = skill["skill_id"]
        steps = ordered_steps(skill["steps"])
        # Older skills learned tooltip text on hovers. Strip it before binding so
        # preview, re-dwell, model repair and any saved repair all use the same step.
        for step in steps:
            if step["action"] == "hover":
                step.pop("postcondition_ax_contains", None)
        values = context.get("defaults", {}) | run.options.get("parameters", {})
        # Round 28 (D5): labels name this run's values (clip, title, filename), never the learned ones.
        pairs = label_bindings(context, values)
        actions = [bind_label(bind_text(s, values), pairs) for s in steps]
        allowed = run.options["selector_signals"]
        self.unbound_field_clicks = {
            click["step_id"]
            for click, following in pairwise(steps)
            if click["action"] == "click"
            and not click.get("ax_selector")
            and following["action"] == "type"
            and "field" in (click.get("label") or "").casefold().split()
        }
        if skill["stats"]["runs"]:
            run.compiled_estimate = skill["stats"]["avg_ms"]
        await run.session.halo("compiled_ready")
        # A legacy coordinate miss can be followed by a confirmed, same-label AX retry.
        # Its selector supplies independent evidence for the identity of the intended control.
        pointer_targets = context.get("pointer_targets", {})
        for first, retry in pairwise(steps):
            if (
                first["action"] == retry["action"] == "click"
                and not first.get("ax_selector")
                and first.get("label")
                and first["label"] == retry.get("label")
                and retry.get("ax_selector")
            ):
                retry_selector = retry["ax_selector"] | pointer_targets.get(retry["step_id"], {})
                side = pointer_targets.get(first["step_id"], {}).get("page")
                if side is None or selector_page(retry_selector) in (None, side):
                    self.legacy_retry_selectors[first["step_id"]] = retry_selector
        known_retries = context.get("redundant_if_satisfied", {})
        reveals = self.reveals
        groups = dict(scroll_groups(actions))
        scroll_goals = {end: actions[start] for start, end in groups.items()}
        completed = skip_until = 0
        for i, (original, step) in enumerate(zip(steps, actions, strict=True)):
            if i < skip_until:
                continue
            if i in groups:
                skip_until = groups[i]
                await self.navigate(actions, i, skip_until, allowed)
                continue
            guarded = step["step_id"] in context.get("recoveries", {}) or step["step_id"] in context.get(
                "dismiss_if_present", {}
            )
            if guarded:
                if not run.fresh:
                    await run.refresh(["ax_tree"])
                await run.settle_tree(["ax_tree"])
                require_tree(run.obs)
            if self.skip_dismissal(step):
                continue
            learned_dialogs = context.get("dismiss_if_present", {}).get(step["step_id"])
            if learned_dialogs and step["action"] == "hotkey":
                if not keyboard_dismissal_fits(run.obs, {tuple(d) for d in learned_dialogs}):
                    # Its key reaches whichever dialog has focus, and another one is shown: stop
                    # rather than press it there (Codex).
                    raise CoreError("DIALOG_STILL_PRESENT")
            run.progress = completed
            if step["step_id"] not in context.get("dismiss_if_present", {}):
                completed += 1
            run.limit()
            recovered = False
            guard = context.get("recoveries", {}).get(step["step_id"])
            if guard and dialogs(run.obs) & {tuple(d) for d in guard["dialogs"]}:
                recovery = guard["step"]
                usable = self.saved_recovery_usable(guard)
                if usable and (target := await self.live_target(recovery, allowed)):
                    await run.execute(move_for(recovery, target, run.obs, i + 1), "compiled", target.signal)
                    recovered = True
                    self.needs_refocus = True
                    verified = await self.verify_dismissal(
                        step, i + 1, {tuple(d) for d in guard["dialogs"]}, guard, "DIALOG_STILL_PRESENT"
                    )
                    if verified and verified != guard:
                        context["recoveries"][step["step_id"]] = verified
                        self.save_heal()
                if not recovered:
                    # The blocker is still shown and its saved dismissal could not be used: the step
                    # would act behind it (Codex: a click landed on the upper sheet's OK). A repair
                    # dismisses it first, or the run stops.
                    if not run.options["allow_heal"]:
                        raise CoreError("DIALOG_STILL_PRESENT")
                    await self.heal(step, original, i + 1, may_dismiss=True, retry_resolution=True)
                    continue
            if presses_return(step) or selects_all(step) or (
                step["action"] == "hotkey" and (step.get("key") or "").casefold() in DELETE_KEYS
            ):
                # The preceding action or a user confirmation can change focus; Return and the
                # Delete keys are judged by it (Codex, tenth review: a Delete was judged stale).
                await run.refresh(["ax_tree"])
                await run.settle_tree(["ax_tree"])
            # Capture the actual replay hover, even when the selected signals would
            # normally need only the tree. A relative point alone never proves a reveal.
            exposing = (
                step["action"] == "hover" and i + 1 < len(actions) and actions[i + 1]["step_id"] in reveals
            )
            expected = reveals.get(step["step_id"])
            if exposing or expected or step["action"] == "drag":
                if not run.fresh or not run.obs.get("window_b64"):
                    await run.refresh(["ax_tree", "window"])
                await run.settle_tree(["ax_tree", "window"])
                if await self.wait_for_transient(step):
                    await run.refresh(["ax_tree", "window"])
                    await run.settle_tree(["ax_tree", "window"])
            # A visual match can snap to a similar corner. Reproduce the original
            # hover fraction when enabled, then require the local change it exposed.
            signals = ["relative_xy"] if exposing and "relative_xy" in allowed else allowed
            self.exposing_id = step["step_id"] if exposing else None
            if forced := context.get("model_steps", {}).get(step["step_id"]):
                # Round 27 (D3): an unverifiable correction kept the skill; this one step always
                # goes through the model, on the current screen, previewed and consented.
                if not run.options["allow_heal"]:
                    raise CoreError("HEAL_DISABLED")
                self.failures[step["step_id"]] = dict(method="forced", reason=forced)
                await self.heal(step, original, i + 1, may_dismiss=not recovered)
                continue
            if expected and self.in_the_way(run.obs, step["step_id"]):
                target = None  # Keep the hover references for verification if the dialog clears.
                # No reveal ran, so no evidence will check a repair (round 30, Gemini r29 nit).
                self.reveal_skipped.add(step["step_id"])
            elif expected:
                target = await self.revealed_target(step, expected, allowed, i + 1)
            else:
                target = await self.live_target(step, signals)
                if (
                    step["action"] == "hotkey" and not learned_dialogs
                    and self.in_the_way(run.obs, step["step_id"])
                ):
                    target = None
                if step["action"] in POINTER and self.in_the_way(run.obs, step["step_id"]):
                    if await self.wait_for_transient(step):
                        target = await self.live_target(step, signals)
                    blockers = self.in_the_way(run.obs, step["step_id"])
                    if blockers and not (
                        target and step["action"] == "click" and allowed == ["relative_xy"]
                        and self.on_dialog_button(target, blockers)
                    ):
                        target = None
            if i in scroll_goals and step["action"] in POINTER and not self.scroll_goal(
                step, target, scroll_goals[i]
            ):
                target = None
            if (exposing or expected) and target is None:
                if not run.options["allow_heal"]:
                    raise CoreError("HOVER_REVEAL_MISSING")
                await self.heal(step, original, i + 1, may_dismiss=not recovered, retry_resolution=True)
                continue
            if target and target.signal == "ax" and self.toggle_satisfied(step, target.node):
                continue
            if (
                target is None
                and (
                    (
                        i > 0
                        and steps[i - 1]["step_id"] in self.legacy_retry_selectors
                        and (step.get("ax_selector") or {}).get("role") == "AXButton"
                        and step.get("postcondition_ax_contains")
                    )
                    or step["step_id"] in known_retries
                )
                and complete_tree(run.obs) and not dialogs(run.obs)
                and contains(run.obs, step["postcondition_ax_contains"])
                and run.result["steps"]
                and run.result["steps"][-1]["ok"]
                and (
                    run.result["steps"][-1]["source"] == "healed"
                    or known_retries.get(step["step_id"]) == steps[i - 1]["step_id"]
                )
                and run.result["steps"][-1]["step_id"] == steps[i - 1]["step_id"]
            ):
                context.setdefault("redundant_if_satisfied", {})[step["step_id"]] = steps[i - 1]["step_id"]
                continue
            if target is not None:
                clicked = preceding_field(getattr(run, "last_click", None), run.obs, step)
                move = move_for(step, target, run.obs, i + 1, clicked=clicked)
                if run.approved.get(step["step_id"]) != move.preview:
                    # Preview the longest currently grounded prefix. Later UI may not exist yet.
                    moves = [move]
                    for j in range(
                        i + 1, min(len(steps), i + run.options["max_steps"] - run.taken())
                    ):
                        # The grip's picture was learned after the dwell. Never resolve
                        # or approve it against the pre-hover image.
                        if (
                            not run.fresh or moves[-1].step["action"] == "hover"
                            or actions[j]["action"] == "scroll"
                            or actions[j]["step_id"] in self.corrections
                            # Rate field entry only once the preceding steps have set focus.
                            or field_replacement(actions[j])
                        ):
                            break
                        if self.skip_dismissal(actions[j]):
                            continue
                        future = self.target(actions[j], allowed)
                        if future is None:
                            break
                        moves.append(move_for(actions[j], future, run.obs, j + 1, future=True))
                    await run.preview(moves, "compiled_skill")
                done = await self.execute_move(
                    move, "compiled", target.signal, retry_target=not expected, recover_refusal=True
                )
                if move.step.get("risk_level") == "destructive" != original.get("risk_level"):
                    # The daemon needed Space for this step (its own judgement, or a refusal): the
                    # skill keeps that, saved with the run's stats below (Codex).
                    original["risk_level"] = "destructive"
                if done:
                    if step["step_id"] in context.get("dismiss_if_present", {}):
                        self.needs_refocus = True
                    continue
            await self.heal(step, original, i + 1, may_dismiss=not recovered, retry_resolution=target is None)
            if step["step_id"] in context.get("dismiss_if_present", {}):
                self.needs_refocus = True
        if actions:
            await self.verify_end(actions[-1], len(actions))
        if not run.options["persist_heal"]:
            return
        stats = skill["stats"]
        elapsed = (time.monotonic() - run.start) * 1000
        stats["avg_ms"] = (stats["avg_ms"] * stats["runs"] + elapsed) / (stats["runs"] + 1)
        stats["runs"] += 1
        stats["last_run_ts"] = stamp()
        self.run.store.save(skill, self.task_key, self.context)
