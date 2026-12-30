import hashlib
import math
import re
import time
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from itertools import pairwise

import imagehash
from PIL import ImageChops

from handiwork_core.compiler.skill_schema import Skill
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.drag_effect import lasting_noop_drag, measure_effect, pointer_ring
from handiwork_core.grounding.drag_landing import Landing, measure_landing, readouts, same_capture_geometry
from handiwork_core.grounding.gesture_structure import (
    landed_ring,
    landed_ring_aim,
    learn_item_point,
    learn_structure,
    locate_edge,
    regrip_landing,
    snapped_target,
    verified_direct_regrip,
    verified_regrip,
)
from handiwork_core.grounding.hybrid_grounder import (
    CLIPPING,
    CONSENT_ACCEPT,
    DESTRUCTIVE,
    DIALOG_CONTROLS,
    DIALOG_SUBROLES,
    FIELD_REPLACE,
    INTERACTIVE,
    POINTER,
    Target,
    ancestors,
    anchor,
    ax_target,
    center,
    complete_tree,
    control_risk,
    decode_image,
    deletes_text,
    dialogs,
    drag_timing,
    editable_input,
    enclosing_control,
    fractions,
    global_point,
    held_by_control,
    holds_point,
    hover_duration,
    nodes,
    padded_flat,
    parent_chain,
    pixels,
    risk_for,
    selector_candidates,
    selects_all,
    spin_box_field,
    spin_box_owner_matches,
    stable_identifier,
    table,
    visible_nodes,
    window,
)
from handiwork_core.grounding.list_rows import named_alone, row_words, without_copies
from handiwork_core.grounding.ruler import detect_rulers, parse_label
from handiwork_core.observation import named, native_window


@dataclass
class Trace:
    action: dict
    observation: dict
    target: Target
    after: dict | None = None
    recorded: dict | None = None
    before_hash: str | None = None
    post_hash: str | None = None
    goal_achieved: bool = False
    hover_baseline: dict | None = None
    pulse_samples: list | None = None
    edge_hover: bool = False
    landing: Landing | None = None
    correction: bool = False

    @property
    def unchanged(self):
        if self.before_hash and self.post_hash:
            return self.before_hash == self.post_hash
        return None

    def observed_noop(self):
        if not complete_tree(self.observation) or not complete_tree(self.after):
            return False
        if self.action["action"] == "drag":
            return drag_noop(self)
        if self.unchanged is not None:
            return self.unchanged
        return self.after is not None and self.observation == self.after

    def signature(self):
        a, obs = self.action, self.observation
        node = self.target.node
        if node is None and a["action"] not in POINTER:
            node = next((n for n in nodes(obs) if n.get("focused") and n["role"] != "AXWindow"), None)
        identity = (self.target.x, self.target.y)
        if node:
            # AX mark numbers and element values can change between observations.
            selector = {"role": node["role"]}
            for key in ("identifier", "title", "description"):
                if node.get(key):
                    selector[key] = node[key]
                    break
            ties = selector_candidates(selector, obs)
            identity = (selector, ties.index(node) if node in ties else node.get("idx"))
            # A correction can grip the same control at a new point and aim at the same drop.
            if a["action"] == "drag" or (node["role"] == "AXTextArea" and a["action"] in POINTER):
                identity += (self.target.x, self.target.y)
        return (
            obs.get("bundle_id"),
            obs.get("window_title"),
            identity,
            a["action"],
            a.get("text"),
            a.get("key"),
            sorted(a.get("modifiers") or []),
            a.get("dx"),
            a.get("dy"),
            (self.target.drop.x, self.target.drop.y) if self.target.drop else None,
        )


def selector_for(node, obs):
    selector = {k: node[k] for k in ("role", "identifier", "subrole", "title", "description") if node.get(k)}
    if node.get("focus_added"):
        selector["focus_added"] = True  # matched only among added nodes (selector_candidates)
    chain = ancestors(node, obs)
    if chain:
        selector.update(
            ancestor_roles=[p["role"] for p in chain], ancestor_titles=[p.get("title") for p in chain]
        )
    ties = selector_candidates(selector, obs)
    selector["index"] = ties.index(node) if node in ties else 0
    return selector


def signals(entry):
    obs, target, record = entry.observation, entry.target, entry.recorded or {}
    selector = record.get("ax_selector")
    if not selector and target.node and not target.reveal_box:
        selector = selector_for(target.node, obs)
    relative = phash = None
    if target.x is not None and target.y is not None and obs.get("window_frame"):
        frame = window(obs)
        nx, ny = fractions(frame, target.x, target.y)
        # AX may include the menu bar outside the captured window.
        if 0 <= nx <= 1 and 0 <= ny <= 1:
            relative = [nx, ny]
            image = decode_image(obs.get("window_b64"))
            point = pixels(frame, image.size, target.x, target.y) if image is not None else None
            # A flat patch at the image's edge would store the crop's black padding as an "edge".
            if point and not padded_flat(image, *point):
                phash = anchor(image, *point)
    crop = decode_image(record.get("anchor_crop_b64"))
    if crop is not None:
        phash = str(imagehash.phash(crop))
    if entry.action["action"] == "scroll":
        phash = None
        if (selector or {}).get("role") not in SCROLL_CONTAINERS | {"AXWebArea"}:
            selector = None
    return dict(ax_selector=selector, relative_window_xy=relative, visual_anchor_phash=phash)


DRAG_SIGNALS = (
    "to_ax_selector", "to_visual_anchor_phash", "to_relative_window_xy",
    "to_offset", "grip_offset", "drop_offset",
)


def drag_signals(entry):
    """Bind a distinct drop control independently. A handle travels with its grip."""
    start, record = entry.target, entry.recorded or {}
    drop = start.drop
    if not drop or None in (start.x, start.y, drop.x, drop.y):
        raise CoreError("MISSING_RECORDED_TARGET")
    if (start.x, start.y) == (drop.x, drop.y):
        raise CoreError("INVALID_MODEL_POINT")
    result = signals(entry)
    selector = result["ax_selector"]
    if not selector and not result["relative_window_xy"]:
        raise CoreError("MISSING_RECORDED_TARGET")
    # A recorded Qt canvas can be a role-only group. Matching that role alone
    # could center the grip on an unrelated control after a layout change.
    if selector and not any(selector.get(k) for k in ("identifier", "title", "description")):
        if result["relative_window_xy"]:
            result["ax_selector"] = selector = None
    if selector and start.bbox:
        cx, cy = center(start.bbox)
        if (cx, cy) != (start.x, start.y):
            result["grip_offset"] = dict(dx=start.x - cx, dy=start.y - cy)
    end_record = {k: record.get("to_" + k) for k in ("ax_selector", "anchor_crop_b64")}
    end = signals(replace(entry, target=drop, recorded=end_record))
    dest = end["ax_selector"]
    if drop.reveal_box:
        result["to_relative_window_xy"] = end["relative_window_xy"]
        result["to_visual_anchor_phash"] = end["visual_anchor_phash"]
    # A slider may change its value during the gesture while keeping the same identity.
    same_control = selector and dest and all(
        selector.get(k) == dest.get(k)
        for k in ("role", "identifier", "title", "description", "ancestor_roles", "ancestor_titles", "index")
    )
    if (
        dest and not same_control and not (start.reveal_box and start.node == drop.node)
        and dest["role"] not in {"AXWindow", "AXApplication", "AXWebArea"}
        and any(dest.get(k) for k in ("identifier", "title", "description"))
    ):
        result.update({"to_" + k: v for k, v in end.items() if v is not None})
        if drop.bbox:
            cx, cy = center(drop.bbox)
            if (cx, cy) != (drop.x, drop.y):
                result["drop_offset"] = dict(dx=drop.x - cx, dy=drop.y - cy)
    else:
        result["to_offset"] = dict(dx=drop.x - start.x, dy=drop.y - start.y)
    return result


SINGLE_LINE_INPUTS = {"AXTextField", "AXComboBox", "AXSearchField"}
TEXT_INPUTS = SINGLE_LINE_INPUTS | {"AXTextArea"}
TOGGLES = {"AXCheckBox", "AXRadioButton", "AXSwitch"}
POINTER_CONTROLS = INTERACTIVE | TOGGLES | TEXT_INPUTS


def toggle_state(node):
    if not node or node["role"] in TEXT_INPUTS:
        return None
    role = node["role"]
    if role in TOGGLES | INTERACTIVE:
        value = str(node.get("value")).strip().casefold()
        if value in {"1", "on", "true", "checked", "yes"}:
            return True
        if value in {"0", "off", "false", "unchecked", "no"}:
            return False
        if value in {"2", "mixed"}:
            return "mixed"
    if isinstance(node.get("selected"), bool):
        return node["selected"]
    return None


def coordinate_control(target, obs, label_roles=TOGGLES):
    """Resolve an unmarked control or its uniquely associated label on the same row."""
    if target.signal != "vlm" or (target.node and target.node["role"] not in {"AXStaticText", "AXGroup"}):
        return target.node
    visible = visible_nodes(obs)
    covering = [n for n in visible if inside(n["frame"], target.x, target.y)]
    direct = [n for n in covering if n["role"] in TOGGLES | TEXT_INPUTS or toggle_state(n) is not None]
    if direct:
        return direct[0] if len(direct) == 1 else None
    matches = []
    for control in visible:
        if control["role"] not in label_roles:
            continue
        name = (control.get("title") or control.get("description") or "").strip().casefold()
        if not name:
            continue
        frame = control["frame"]
        for label in covering:
            if label["role"] not in {"AXStaticText", "AXGroup"}:
                continue
            names = {str(label.get(k) or "").strip().casefold() for k in ("title", "description", "value")}
            if name not in names:
                continue
            # Label and control must share a row (or the named group must contain the control).
            box = label["frame"]
            gap = max(box["x"] - frame["x"] - frame["w"], frame["x"] - box["x"] - box["w"], 0)
            row_radius = max(frame["h"] / 2, min(box["h"] / 2, 14))
            same_row = abs(target.y - center(frame)[1]) <= row_radius and box["h"] <= max(40, 2 * frame["h"])
            container = control.get("parent")
            related = container is not None and (
                label.get("parent") == container
                or label in ancestors(control, obs)
                or any(n.get("idx") == container for n in ancestors(label, obs))
            )
            if related and same_row and gap <= max(24, frame["h"] * 2):
                matches.append(control)
                break
    return matches[0] if len(matches) == 1 else None


def in_web_area(node, parents):
    """Selectors keep five ancestors, but the page can be arbitrarily deep."""
    seen = set()
    while node:
        if node["role"] == "AXWebArea":
            return True
        parent = node.get("parent")
        if parent in seen or (parent not in (None, -1) and parent not in parents):
            return None  # A broken parent chain cannot establish either side.
        seen.add(parent)
        node = parents.get(parent)
    return False


def toggle_name(label):
    words = re.findall(r"\w+", (label or "").casefold())
    if words[-1:] in (["checkbox"], ["switch"]):
        words.pop()
    # A common rename is a change of number in the final noun.
    if words and len(words[-1]) > 3 and words[-1].endswith("s") and not words[-1].endswith("ss"):
        words[-1] = words[-1][:-1]
    return words


def row_caption(node, obs):
    """The text on a control's row, left of it: System Settings names its switches this way."""
    frame = node.get("frame")
    if not frame:
        return None
    middle = frame["y"] + frame["h"] / 2
    captions = [
        n
        for n in nodes(obs)
        if n["role"] == "AXStaticText"
        and n.get("parent") == node.get("parent")
        and n.get("frame")
        and n["frame"]["y"] <= middle <= n["frame"]["y"] + n["frame"]["h"]
        and n["frame"]["x"] + n["frame"]["w"] <= frame["x"]
    ]
    nearest = max(captions, key=lambda n: n["frame"]["x"] + n["frame"]["w"], default=None)
    return nearest and str(nearest.get("value") or nearest.get("title") or "").strip()


def of_the_clicked_window(entry, node):
    """`node`, found in the look after a click, belongs to the clicked window: their window numbers,
    where both are known, agree, or the node sits in a sheet or dialog of the look, which may carry
    a number of its own (fix-1's hot-corner sheet). Codex, round 31: a control at the point in the
    app's next window was learned for the click."""
    before, after = entry.observation.get("window_number"), entry.after.get("window_number")
    if before is None or after is None or before == after:
        return True
    chain = ancestor_chain(node, entry.after)
    return any(p["role"] == "AXSheet" or p.get("subrole") in DIALOG_SUBROLES for p in chain)


def observed_toggle_after(entry):
    """A partial or stale tree may first expose the clicked checkbox after dispatch."""
    if not entry.after or not all(
        entry.observation.get(k) == entry.after.get(k) for k in ("bundle_id", "window_frame", "window_title")
    ):
        return None
    target = entry.target
    later = coordinate_control(Target(target.x, target.y, None, target.signal), entry.after)
    if later and later["role"] in TOGGLES and of_the_clicked_window(entry, later):
        name = toggle_name(later.get("title") or later.get("description") or row_caption(later, entry.after))
        if name and name == toggle_name(entry.action.get("label")):
            return later
    return None


def observed_control_after(entry):
    """A click answered from the screenshot while the tree still showed the window behind a new
    sheet takes the control the next read finds at its point, when the click's label reads that
    control's name and no other control there.

    fix-1, hot corner: the read after "Hot Corners…" still held the Desktop & Dock pane, so the
    model clicked "Bottom-right hot corner dropdown" by its place. The step compiled with no
    control, replayed by its picture, and missed in Dark mode. The next read showed the sheet,
    with the pop-up "Bottom Right Hot Corner" (and its open menu's current item) at that point.
    """
    a, t = entry.action, entry.target
    if (
        a["action"] != "click"
        or t.signal != "vlm"
        or not entry.after
        or not a.get("label")
        or entry.observation.get("bundle_id") != entry.after.get("bundle_id")
    ):
        return None
    if any(
        n["role"] in CONTENT_TARGETS | {"AXStaticText"}
        and inside(n.get("frame"), t.x, t.y)
        and text_reads_label(a["label"], text_of(n))
        for n in visible_nodes(entry.observation)
    ):
        # The tree was current: it showed the text the click landed on, so a control at the point
        # afterwards is the click's result, not its target. full-haiku-35, VS Code: the Quick Open
        # row "target_module.py" opened the file, whose editor tab then sat under the point.
        # Only text, rows, cells and icons count: a window or group named "Export" around the point
        # says nothing about what was under it.
        return None
    named = [
        n
        for n in visible_nodes(entry.after)
        if n["role"] in POINTER_CONTROLS
        and inside(n.get("frame"), t.x, t.y)
        and (name := n.get("title") or n.get("description"))
        and reads(a["label"], name)
    ]
    return named[0] if len(named) == 1 and of_the_clicked_window(entry, named[0]) else None


CLICK_ACTIONS = {"click", "double_click"}


def text_reads_label(label, text):
    """The text at a click point reads its label: word for word, or with every separator gone.
    fix38-check-3, VS Code: the Quick Open row is one run-together text
    ("target_module.pysrc/app/corefile results") for the label "target_module.py src/app/core"."""
    if reads(label, text):
        return True
    if len(re.findall(r"\w+", label or "")) < 2:
        return False  # one word ("Export") still needs a whole word: "Exported yesterday" is not it
    short = re.sub(r"[\W_]+", "", (label or "").casefold())
    return len(short) >= 6 and short in re.sub(r"[\W_]+", "", (text or "").casefold())


def reads(label, name):
    """One text contains the other, word for word."""
    left, right = (re.findall(r"\w+", (text or "").casefold()) for text in (label, name))
    short, long = sorted((left, right), key=len)
    return bool(short) and any(long[i : i + len(short)] == short for i in range(len(long) - len(short) + 1))


def label_names(label, node):
    """The model's label reads this control's name. A text input passes: a click into it is
    labeled by the text it lands on."""
    name = node.get("title") or node.get("description")
    if node["role"] in TEXT_INPUTS or not name or not label:
        return True
    return reads(label, name)


def retargeted_miss(first, retry):
    """full-haiku-32, VS Code edit JSON: the learning run double-clicked "west" above the editor,
    on the breadcrumb bar, and hit no control. Its next click, "west in survey.json text area",
    landed in the editor and the run went on from there. The miss compiled to a step with no
    selector, which a moved replay could not repair."""
    if not (
        first.action["action"] in CLICK_ACTIONS
        and retry.action["action"] in CLICK_ACTIONS
        and first.target.signal == "vlm"
        and first.target.node is None
        and retry.target.node is not None
        and not first.action.get("postcondition_ax_contains")
        and reads(first.action.get("label"), retry.action.get("label"))
        # A same-label retry keeps the miss and lends it the retry's selector (the legacy pairing):
        # the first click may have hit a control that its sparse tree did not show yet.
        and (first.action.get("label") or "").casefold() != (retry.action.get("label") or "").casefold()
        and same_look(first.observation, retry.observation)
    ):
        return False
    return not inside(retry.target.node.get("frame"), first.target.x, first.target.y)


def wrong_mark_click(first, retry):
    """fixes-haiku-31, exporter: the model answered "Save" with the number of the File name field
    beside it. Nothing changed, and its next answer clicked the Save button by its own number."""
    label = first.action.get("label")
    node, again = first.target.node, retry.target.node
    return bool(
        first.action["action"] == retry.action["action"] == "click"
        and first.target.signal == retry.target.signal == "ax"
        and node
        and again
        and label
        and retry.action.get("label") == label
        and not first.action.get("postcondition_ax_contains")
        and not reads(label, node.get("title") or node.get("description"))
        and reads(label, again.get("title") or again.get("description"))
        and same_look(first.observation, retry.observation)
        and first.observed_noop()
    )


def beside_toggle(target, node):
    box = node["frame"]
    gap = max(box["x"] - target.x, target.x - box["x"] - box["w"], 0)
    return box["y"] <= target.y < box["y"] + box["h"] and 0 < gap <= min(32, box["h"])


def pointer_side(node, obs, target):
    if node:
        return in_web_area(node, {n["idx"]: n for n in nodes(obs) if "idx" in n})
    if any(n["role"] == "AXWebArea" and inside(n.get("frame"), target.x, target.y) for n in nodes(obs)):
        return True
    if native_window(obs):
        # fixes-haiku-27, Finder rename: a learned click that missed the icon had no side, so the
        # dark replay's repair onto the icon was refused although Finder shows no page at all.
        return False
    return None


LABEL_STOP_WORDS = {
    "the", "and", "for", "with", "into", "from", "this", "that", "first", "second", "third", "word", "click",
    "select",
}


def label_words(label):
    """The words that say what a step is about, for comparing two labels."""
    return {w for w in re.findall(r"\w+", (label or "").casefold()) if len(w) >= 3} - LABEL_STOP_WORDS


def selection_evidence(entry):
    """New text that names what a click on content selected ("Selected shape-blue").

    A click that hit no control replays by its picture, and the picture fingerprint ignores
    color: the canvas replay selected the orange rectangle for the blue one and reported success.
    """
    if entry.action["action"] == "hover" or not entry.after or entry.target.node is not None:
        return None
    words = label_words(entry.action.get("label"))
    found = {
        text
        for n in nodes(entry.after)
        if n["role"] == "AXStaticText"
        for text in (n.get("title"), n.get("value"))
        if isinstance(text, str)
        and text.strip()
        and len(text) <= 80
        and words & label_words(text)
        and not contains(entry.observation, text)
    }
    return found.pop() if len(found) == 1 else None


# Things a click selects that are not controls: Finder's file icons, table cells and rows.
CONTENT_TARGETS = {"AXImage", "AXCell", "AXRow"}
CONTENT_KINDS = {"icon", "file", "folder", "item", "row", "cell"}


def named_pointer_candidates(target, label, obs):
    for node in visible_nodes(obs):
        role = node["role"]
        name = node.get("title") or node.get("description") or ""
        at_point = inside(node["frame"], target.x, target.y)
        if role in TOGGLES:
            if toggle_name(name) == toggle_name(label) and (at_point or beside_toggle(target, node)):
                yield node
        elif role in INTERACTIVE | TEXT_INPUTS and at_point and name.casefold() == label.casefold():
            yield node


def named_content(entry):
    """The one named icon, cell or row under a coordinate click whose name is the step's label.

    A coordinate answer binds only to marked controls, so a click on a Finder icon (an AXImage
    named "draft.txt") compiled with no selector: its replay relied on the image fingerprint,
    which a dark appearance defeats, and a repair had nothing to check its answer against.
    """
    target, label = entry.target, (entry.action.get("label") or "").strip().casefold()
    if target.node is not None or target.x is None or not label:
        return None
    # The model often names the kind too: "draft.txt icon" for the icon named "draft.txt".
    words = label.rsplit(" ", 1)
    names = {label, words[0]} if len(words) == 2 and words[1] in CONTENT_KINDS else {label}
    matches = [
        n
        for n in visible_nodes(entry.observation)
        if n["role"] in CONTENT_TARGETS
        and inside(n.get("frame"), target.x, target.y)
        and (n.get("title") or n.get("description") or "").strip().casefold() in names
    ]
    return matches[0] if len(matches) == 1 else None


def text_of(node):
    value = node.get("value")
    return (node.get("title") or node.get("description") or (value if isinstance(value, str) else "")).strip()


def clipped_at(node, x, y, by_index):
    """A scroll area around the node does not show the point: what is there is not this node, even
    where its reported frame covers it (Codex, rounds 25 and 26)."""
    return any(
        p["role"] in CLIPPING and (frame := p.get("frame"))
        and frame["w"] > 0 and frame["h"] > 0 and not inside(frame, x, y)
        for p in parent_chain(node, by_index)
    )


def coordinate_node(entry):
    """A unique native click target omitted from the numbered marks.

    A disabled text field inside a menu button is its display. An enabled
    editor or a second overlapping control makes the target ambiguous.
    """
    t, obs = entry.target, entry.observation
    if not complete_tree(obs):
        return None
    if t.signal != "vlm" or t.node or t.reveal_box or entry.action["action"] != "click":
        return None
    covered = [n for n in visible_nodes(obs) if not n.get("hidden") and inside(n["frame"], t.x, t.y)]
    candidates = [n for n in covered if n["role"] in DIALOG_CONTROLS | {"AXStaticText"}]
    if len(candidates) != 1:
        return None
    node = candidates[0]
    parents = {n["idx"]: n for n in nodes(obs) if "idx" in n}
    if in_web_area(node, parents) is not False or clipped_at(node, t.x, t.y, parents):
        return None
    label = entry.action.get("label")
    if node["role"] == "AXMenuButton" and label_names(label, node):
        return node
    # A native list row can expose its entire name only in AXValue.
    value = node.get("value")
    if (
        node["role"] == "AXStaticText" and isinstance(value, str) and value.strip()
        and not node.get("identifier") and reads(label, value)
        and not (node.get("title") or node.get("description"))
        # Do not promote a caption inside a separate row, cell or editor.
        and not any(p["role"] in DIALOG_CONTROLS | {"AXRow", "AXCell"} for p in parent_chain(node, parents))
    ):
        return node
    return None


def weak_selector(selector):
    return selector and not any(selector.get(k) for k in ("identifier", "title", "description", "value"))


def generic_arrow(node):
    box = node["frame"]
    return node["role"] in {"AXMenuButton", "AXPopUpButton"} and box["w"] > 2 * box["h"]


def local_icon(obs, node):
    """Only a distinctive button glyph can corroborate a changed ordinal."""
    frame, box = obs.get("window_frame"), node["frame"]
    if node["role"] not in {"AXMenuButton", "AXButton", "AXPopUpButton"} or not frame:
        return None
    image = decode_image(obs.get("window_b64"))
    if not image:
        return None
    x, y = center(box)
    if generic_arrow(node):
        return None
    radius = min(box["h"], box["w"]) * 0.4
    cx, cy = pixels(frame, image.size, x, y)
    rx, ry = round(radius * image.width / frame["w"]), round(radius * image.height / frame["h"])
    left, top, right, bottom = cx - rx, cy - ry, cx + rx, cy + ry
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        return None
    icon = image.crop((left, top, right, bottom)).convert("L")
    lo, hi = icon.getextrema()
    if min(icon.size) >= 8 and hi - lo >= 40:
        return str(imagehash.phash(icon))
    return None


def relative_frame(obs, node):
    box, frame = node["frame"], window(obs)
    return [box["x"] - frame["x"], box["y"] - frame["y"], box["w"], box["h"]]


def learn_row(context, step, entry):
    """Keep what tells a clicked control's row from the others of its list. "Open" is in every
    row of an invoice list, and its index is another invoice once the list is sorted."""
    rows = context.setdefault("list_rows", {})
    rows.pop(step["step_id"], None)
    selector = step.get("ax_selector")
    if step["action"] in {"click", "double_click", "right_click"} and selector:
        node = match_ax_node(entry, selector)
        if words := row_words(node, entry.observation):
            same = without_copies(selector_candidates(selector, entry.observation), entry.observation)
            twins = len(same) > 1 or not named_alone(node, entry.observation)
            rows[step["step_id"]] = dict(words=words, twins=twins)
    if not rows:
        del context["list_rows"]


def match_ax_node(entry, selector):
    """The element a learned selector names in its own lesson."""
    group = selector_candidates(selector, entry.observation)
    index = selector.get("index") or 0
    return group[index] if index < len(group) else None


def learn_frame(context, step, entry):
    selector, obs = step.get("ax_selector"), entry.observation
    if not selector or not step.get("relative_window_xy"):
        return
    if step["action"] not in CLICK_ACTIONS | {"right_click"}:
        return
    if not weak_selector(selector) and not (selector["role"] == "AXStaticText" and selector.get("value")):
        return
    node = entry.target.node or coordinate_node(entry)
    if not node or node["role"] != selector["role"]:
        return
    if not inside(node.get("frame"), entry.target.x, entry.target.y):
        return
    guard = dict(frame=relative_frame(obs, node), icon=local_icon(obs, node))
    if nodes(obs):
        guard["owners"] = ancestor_ids(node, obs)
    context.setdefault("pointer_frames", {})[step["step_id"]] = guard


def identified_text(entry):
    """The one native text with an identifier under a coordinate click that reads the step's label.

    A System Settings sidebar row is an unnamed AXRow; only its AXStaticText reads "Desktop &
    Dock", and it carries the pane's identifier (com.apple.Desktop-Settings.extension). Without
    it the click compiled with no selector: a dark appearance defeated its image fingerprint,
    and the repair had no stored kind to check the model's answer against.
    """
    target, label = entry.target, (entry.action.get("label") or "").strip().casefold()
    if entry.action["action"] != "click" or target.node is not None or target.x is None or not label:
        return None
    obs = entry.observation
    parents = {n["idx"]: n for n in nodes(obs) if "idx" in n}
    matches = [
        n
        for n in visible_nodes(obs)
        if n["role"] == "AXStaticText"
        and n.get("identifier")
        and inside(n.get("frame"), target.x, target.y)
        and text_of(n).casefold() == label
        and not in_web_area(n, parents)
    ]
    return matches[0] if len(matches) == 1 else None


def learned_pointer(entry, selector, following=None):
    """Recover pointer identity from the learning run, including a confirmed AX retry."""
    obs, target = entry.observation, entry.target
    side = pointer_side(target.node, obs, target)
    if side is None and selector and len(found := selector_candidates(selector, obs)) == 1:
        # A coordinate click bound to a node after the fact (a sidebar text) takes that node's
        # side. Five stored ancestors rarely reach the window, so the selector cannot tell.
        side = pointer_side(found[0], obs, target)
    label = entry.action.get("label")
    if not selector and entry.action["action"] == "click" and label:
        # Prefer direct evidence at the recorded point. A control may first appear
        # in AX immediately after dispatch.
        for snapshot in (obs, entry.after):
            if not snapshot or not same_look(obs, snapshot):
                break
            matches = list(named_pointer_candidates(target, label, snapshot))
            if matches:
                if len(matches) == 1:
                    node = matches[0]
                    observed_side = pointer_side(node, snapshot, target)
                    if side is None or observed_side == side:
                        selector, side = node, observed_side
                break
        if (
            not selector
            and following
            and following.action["action"] == "click"
            and following.action.get("label") == label
            and following.target.signal == "ax"
            and following.target.node
            and same_look(obs, following.observation)
        ):
            node = following.target.node
            retry_side = pointer_side(node, following.observation, following.target)
            if side is None or retry_side == side:
                selector, side = node, retry_side
    guard = {
        k: selector[k] for k in ("role", "identifier", "title", "description") if (selector or {}).get(k)
    }
    if side is not None:
        guard["page"] = side
    elif "AXWebArea" in ((selector or {}).get("ancestor_roles") or []):
        guard["page"] = True
    return guard


# A typed line break is a Return press (the daemon sends the key), which a single-line field does
# not keep: "00:00:04.000\n" commits the value 00:00:04.000.
LINE_BREAKS = "\r\n\x03"


def single_line_holds(value, text):
    """A single-line field's value is the typed text, or the text without the line breaks at its end
    (runner.field_holds, as the replay checks it)."""
    if not isinstance(text, str):
        return False
    return value == text or (text.rstrip(LINE_BREAKS) != text and value == text.rstrip(LINE_BREAKS))


REPEATED_CONTAINERS = {"AXRow", "AXCell", "AXTable", "AXOutline", "AXList", "AXGrid"}
IDENTITY_KEYS = ("identifier", "role", "subrole", "title", "description")


WINDOW_KEYS = ("bundle_id", "window_title", "window_frame", "window_number")


def tree_frame(obs):
    """The window's frame as its tree gives it (the AX frame), when it has a size; else the look's
    own. A look with a screenshot reports the captured frame, a point off the tree's (Codex, round
    27); a toolkit may report a zero-size AX frame (round 28)."""
    frame = (obs.get("ax_tree_json") or {}).get("window_frame")
    if frame and frame.get("w", 0) > 0 and frame.get("h", 0) > 0:
        return frame
    return obs.get("window_frame")


def window_scope(obs, keys):
    """The app and window `obs` shows, for `keys`, its frame from the tree (`tree_frame`)."""
    return {k: tree_frame(obs) if k == "window_frame" else obs.get(k) for k in keys}


WINDOW_ROLES = {"AXWindow", "AXWebArea", "AXSheet", "AXApplication"}  # their titles track documents


def named_owners(roles, titles):
    """The titles of the named ancestors below the nearest page, sheet or window, nearest first."""
    names = []
    for role, title in zip(roles, titles, strict=False):
        if role in WINDOW_ROLES:
            break
        if title:
            names.append(title)
    return names


def owner_chain(node, obs):
    """The node's ancestors below the nearest page, sheet, dialog or window. Above it, groups are
    named for the document (VS Code's "ports.txt" around its web area: Codex, round 30)."""
    chain = []
    for p in ancestor_chain(node, obs):
        if p["role"] in WINDOW_ROLES or p.get("subrole") in DIALOG_SUBROLES:
            break
        chain.append(p)
    return chain


def field_owner_names(field, obs):
    """The named owners of the field (`owner_chain`), nearest first."""
    return [t for p in owner_chain(field, obs) if (t := p.get("title"))]


def field_boundary(field, obs):
    """The field's nearest page, sheet, dialog or window: its role and subrole, and a sheet's or
    dialog's own name (a page's or window's names its document). With the dialog gone, a page's
    field of the same name sits under another (Codex, round 31: "Edit shipping")."""
    for p in ancestor_chain(field, obs):
        if p["role"] in WINDOW_ROLES or p.get("subrole") in DIALOG_SUBROLES:
            dialog = p["role"] == "AXSheet" or p.get("subrole") in DIALOG_SUBROLES
            return [p["role"], p.get("subrole"), (p.get("title") or p.get("description")) if dialog else None]
    return None


def field_ancestry(field, obs):
    """The stable identifiers of the field's owners (`owner_chain`): an unnamed group identified as
    shipping-address tells its Name from billing-address's (Codex, round 30)."""
    return [i for p in owner_chain(field, obs) if (i := stable_identifier(p.get("identifier")))]


# One window by its raw look: app, title, frame as captured, and number. For two looks read the
# same way (a picture and its tree, a look and the next); `same_window` compares the tree's frame.
LOOK_KEYS = ("bundle_id", "window_title", "window_frame", "window_number")


def same_look(a, b):
    """The two looks are of one window (LOOK_KEYS): another window with the same app, title and
    frame differs by its number (Codex, round 30: window A's tree on window B's picture)."""
    return all(a.get(k) == b.get(k) for k in LOOK_KEYS)


def same_window(a, b):
    """The two looks show one window: the same app, title, frame (the tree's: `tree_frame`) and
    window number. One canonical comparison for learning, waits and readback (Codex, round 29: a
    capture's border made learning refuse what the replay accepts)."""
    return window_scope(a, WINDOW_KEYS) == window_scope(b, WINDOW_KEYS)


@dataclass(frozen=True)
class SelectedField:
    """A successful select-all can carry a click to typing only, never to another select-all."""

    click: Trace


def preceding_field(previous, obs, step=None, *, strict=False, arming=False):
    """Resolve the live field. Crossing select-all requires the original identity
    and ownership on both sides, even when AX renumbers the tree.
    """
    if isinstance(previous, SelectedField):
        if step is not None and step["action"] != "type":
            return None
        previous, strict = previous.click, True
    if not previous or previous.action["action"] not in {"click", "double_click"}:
        return None
    node = previous.target.node
    if previous.action.get("modifiers") or not editable_input(node):
        return None
    before = previous.observation
    if (
        not node.get("frame") or not same_window(before, obs)
        or before.get("page_origin") != obs.get("page_origin") or dialogs(before) != dialogs(obs)
        or not complete_tree(before) or not complete_tree(obs)
    ):
        return None
    # AX can renumber nodes or rename an editor in place. Judge the current
    # field's name and identifier, never the pre-click snapshot.
    matches = [
        n for n in nodes(obs) if n.get("role") == node["role"] and n.get("frame") == node["frame"]
    ]
    if len(matches) != 1 or not editable_input(matches[0]) or matches[0].get("enabled") is not True:
        return None
    field = matches[0]
    # Only the pre-click tree can still name the control we are leaving.
    if (
        not inside(field["frame"], previous.target.x, previous.target.y)
        or node.get("identifier") != field.get("identifier")
        or node.get("subrole") != field.get("subrole")
        or ((strict or (step and selects_all(step))) and not same_identity(node, field))
        or (not arming and any(n.get("focused") and n.get("role") != "AXWindow" for n in nodes(obs)))
        or ancestor_ids(node, before) != ancestor_ids(field, obs)
        or chain_names(node, before) != chain_names(field, obs)
    ):
        return None
    return field


def chain_names(node, obs):
    """The roles and names of every ancestor, nearest first: unnamed groups titled Shipping and
    Billing tell two Name fields apart where no identifier does (Codex, round 27)."""
    return [(p["role"], p.get("title") or p.get("description")) for p in ancestor_chain(node, obs)]


def only_match(node, obs):
    """`node` is the one element its selector finds in `obs`, its index aside (Codex, round 27: a
    prefilled copy that appeared after the typing was learned as index 1)."""
    bare = {k: v for k, v in selector_for(node, obs).items() if k != "index"}
    return selector_candidates(bare, obs) == [node]


def kept_field(before_node, before, after_node, after):
    """The field after the typing is the one before it, whose value the typing changed: the same
    element (`same_identity`), the only one of its kind after the typing (the callers found it the
    only one before), under the same ancestors (by stable identifier, role and name), in the same
    window, with a value read before (an unread value is no evidence of a change: Codex, round
    27)."""
    return (
        same_identity(before_node, after_node)
        and before_node.get("value") is not None
        and before_node.get("value") != after_node.get("value")
        and only_match(after_node, after)
        and ancestor_ids(before_node, before) == ancestor_ids(after_node, after)
        and chain_names(before_node, before) == chain_names(after_node, after)
        and same_window(before, after)
    )


def same_identity(a, b):
    """The same element by what AX says it is (`skill_executor.same_element`), absent equal to empty.

    Codex: before the typing the focus was an AXTextField "Query" with identifier articleFind;
    after it, an AXSearchField "Query" with no identifier held the text. A unique title stops the
    candidates narrowing before subrole and identifier, so learning took the replacement for the
    field that was typed into."""
    if a is None or b is None:
        return False
    return all((a.get(k) or None) == (b.get(k) or None) for k in IDENTITY_KEYS)


def ancestor_chain(node, obs):
    """Every ancestor of the node, nearest first. (A stored selector keeps only five.)"""
    by_index = {n.get("idx"): n for n in nodes(obs)}
    chain = []
    while (node := by_index.get(node.get("parent", -1))) is not None and len(chain) < 64:
        chain.append(node)
    return chain


def ancestor_ids(node, obs):
    """The stable identifiers of the node's ancestors, nearest first."""
    return [i for p in ancestor_chain(node, obs) if (i := stable_identifier(p.get("identifier")))]


def named_by_identifier(selector, before, after):
    """The learned field's context when a stable identifier named it alone, or None. Only such a
    field's late focus may be taken by a replay (SkillExecutor.focus_named_field).

    Exactly one element carried the identifier before the typing and after it, in whole trees,
    and before it that element had the focus: it took the keys (Codex: a copy that showed the
    typed value is another field). It sits in no repeated container: rows share identifiers, even
    when one row is shown (Codex). The context is the stable identifiers of its ancestors, the
    same before and after: an editor reused for Shipping and Billing differs only there (Codex)."""
    stored = stable_identifier(selector.get("identifier"))
    if not stored or not before or not after:
        return None
    if not all(map(complete_tree, (before, after))):
        return None  # a cut tree may leave out the field's twin (Codex)
    if not same_window(before, after):
        return None  # the look after is of another window (Codex, fourteenth round)
    took = [n for n in nodes(before) if n.get("identifier") == stored]
    shown = [n for n in nodes(after) if n.get("identifier") == stored]
    if len(took) != 1 or len(shown) != 1 or not took[0].get("focused"):
        return None
    if any(p["role"] in REPEATED_CONTAINERS for p in ancestor_chain(took[0], before)):
        return None
    context = ancestor_ids(took[0], before)
    return context if ancestor_ids(shown[0], after) == context else None


def search_field_context(selector, before, after):
    """The learned field's context when it is a search field with no stable identifier that took
    the keys, or None. Besides a named field (`named_by_identifier`), only such a field's late
    focus may be waited for (SkillExecutor.focus_named_field).

    full-haiku-45, Notes search: the learning run clicked Search and typed into the search field
    that opened, which has no identifier. A replay looked right after the click, before the field
    had the focus, and stopped with FOCUS_CHANGED (full-haiku-42's replay had looked a moment
    later). The field is the selector's only match, before the typing (where it had the focus) and
    after it, in whole trees of one window, in no repeated container, under the same stable
    ancestor identifiers."""
    if selector.get("subrole") != "AXSearchField" or stable_identifier(selector.get("identifier")):
        return None  # a field with an identifier is named by it, or by nothing (`named_by_identifier`)
    if not before or not after:
        return None
    if not all(map(complete_tree, (before, after))):
        return None
    if not same_window(before, after):
        return None

    def field(obs):
        # The only field the selector finds: with no name or identifier, an index would tell
        # apart only twins, and one twin could stand in for the other at replay (Fable review).
        group = selector_candidates(selector, obs)
        return group[0] if len(group) == 1 else None

    took, shown = field(before), field(after)
    if took is None or shown is None or not took.get("focused"):
        return None
    if not same_identity(took, shown) or took.get("subrole") != "AXSearchField":
        return None  # the field that had the keys is not the one showing them (same_identity)
    if any(p["role"] in REPEATED_CONTAINERS for p in ancestor_chain(took, before)):
        return None
    context = ancestor_ids(took, before)
    return context if ancestor_ids(shown, after) == context else None


def whole_field_selector(entry):
    """Recognize a full-field edit only when its AX result supplies the evidence."""
    if entry.action["action"] != "type" or not all(map(complete_tree, (entry.observation, entry.after))):
        return None
    text = entry.action.get("text")
    if not isinstance(text, str) or not text.rstrip(LINE_BREAKS):
        return None  # only a Return: no value was written (Codex: an empty field passed for one)
    if not any(n.get("role") in {"AXWindow", "AXSheet"} for n in nodes(entry.observation)):
        return None  # no window read before typing: nothing says which field took the text (Codex)
    prior = next((n for n in nodes(entry.observation) if n.get("focused") and n["role"] in TEXT_INPUTS), None)
    # A Qt spin box reports the focus itself; its one text field takes the keys (Shotcut's player
    # position; Codex: the replay then skipped select-all and typed after the old value).
    prior = prior or spin_box_field(entry.observation)
    if prior is None and any(
        n.get("focused") and n.get("role") == "AXIncrementor" for n in nodes(entry.observation)
    ):
        return None  # a focused spin box whose field cannot be told: no evidence which one (Codex)
    if prior:
        if prior["role"] not in SINGLE_LINE_INPUTS:
            return None
        selector = selector_for(prior, entry.observation)
        matches = selector_candidates(selector, entry.after)
        index = selector["index"]
        field = matches[index] if index < len(matches) else None
        if field is not None and not spin_box_owner_matches(selector, field, entry.after):
            return None  # another spin box's field took its place (Codex: Duration for Current position)
        if field is not None and not same_identity(field, prior):
            return None  # another element holds the text (same_identity)
        if field is not None and (
            field_owner_names(prior, entry.observation) != field_owner_names(field, entry.after)
            or ancestor_ids(prior, entry.observation) != ancestor_ids(field, entry.after)
        ):
            return None  # Billing's Name shows the text Shipping's took (Codex, round 29)
    else:
        field = next((n for n in nodes(entry.after) if n.get("focused") and n["role"] in TEXT_INPUTS), None)
        if field is not None:
            # With no focus read before the typing, the field must be found there, the same
            # element under the same owners in the same window, and its value must have changed;
            # else nothing says it is the one that took the keys (Codex, rounds 25 and 26: a field
            # that already held the text, and Billing's Name for Shipping's).
            earlier = selector_candidates(selector_for(field, entry.after), entry.observation)
            if len(earlier) != 1 or not kept_field(earlier[0], entry.observation, field, entry.after):
                return None
        if field is None:
            # Some trees omit the focus flag. Require one identifiable field whose value
            # actually changed to the typed text, so unrelated equal values do not count.
            changed = []
            for node in nodes(entry.after):
                if node["role"] not in SINGLE_LINE_INPUTS or not single_line_holds(
                    node.get("value"), entry.action["text"]
                ):
                    continue
                candidates = selector_candidates(selector_for(node, entry.after), entry.observation)
                if (
                    len(candidates) == 1
                    and candidates[0].get("value") not in (None, node["value"])
                    and kept_field(candidates[0], entry.observation, node, entry.after)  # Codex, 25 and 26
                ):
                    changed.append(node)
            if len(changed) == 1:
                field = changed[0]
    if field and field["role"] in SINGLE_LINE_INPUTS and single_line_holds(field.get("value"), text):
        return selector_for(field, entry.after)
    return None


def typing_recipient(entry):
    """The selector of the single-line field that had the focus before a typing step, when another
    field shows the typed text afterwards: whole-field learning rejects it (`whole_field_selector`),
    yet the keys went where the focus was. Its replay types only into that field, with no select-all
    (Codex, round 30: with no field learned, Billing's Name took the keys when it had the focus).
    None when nothing shows the text (an unreadable value, a box cleared on Return): the typing is
    then replayed as learned, into the focus."""
    if entry.action["action"] != "type" or not all(map(complete_tree, (entry.observation, entry.after))):
        return None
    text = entry.action.get("text")
    if not isinstance(text, str) or not text.rstrip(LINE_BREAKS):
        return None
    prior = next((n for n in nodes(entry.observation) if n.get("focused") and n["role"] in TEXT_INPUTS), None)
    prior = prior or spin_box_field(entry.observation)
    if prior is None or prior["role"] not in SINGLE_LINE_INPUTS:
        return None
    if not any(
        n["role"] in SINGLE_LINE_INPUTS and single_line_holds(n.get("value"), text)
        for n in nodes(entry.after)
    ):
        return None
    return selector_for(prior, entry.observation)


def inside(frame, x, y):
    return (
        frame
        and x is not None
        and y is not None
        and frame["x"] <= x < frame["x"] + frame["w"]
        and frame["y"] <= y < frame["y"] + frame["h"]
    )


TEXT_SIZE_TOLERANCE = 1.0  # points: a text area this close to its learned size shows the same text


TEXT_DIGEST_CAP = 200  # the daemon sends at most this many characters of a value (runner.VALUE_CAP)


def text_digest(node):
    """A short digest of a text area's whole text, or None when the tree gave none or may have cut it."""
    value = (node or {}).get("value")
    if not isinstance(value, str) or not value or len(value) >= TEXT_DIGEST_CAP:
        return None
    return hashlib.sha1(value.encode()).hexdigest()[:16]


def text_area_word(entry):
    """A clipped caret click should re-center as the viewport changes."""
    target = entry.target
    aim = ax_target(target.node, entry.observation, entry.action["action"])
    return aim is None or (target.x, target.y) != (aim.x, aim.y)


def text_offset(target, node):
    """Where a word was clicked inside its text area: the offset from the area's top-left corner,
    with the area's size and a digest of its text then (the word's evidence)."""
    frame = node["frame"]
    return {
        "dx": round(target.x - frame["x"], 1),
        "dy": round(target.y - frame["y"], 1),
        "w": frame["w"],
        "h": frame["h"],
        "text": text_digest(node),
    }


def word_evidence(offset):
    """A stored word offset with its text's digest, as a dict; None without a digest. The first
    stored format was a list [dx, dy, w, h, digest] (Codex, eighth review)."""
    if isinstance(offset, list) and len(offset) == 5:
        offset = dict(zip(("dx", "dy", "w", "h", "text"), offset, strict=True))
    return offset if isinstance(offset, dict) and offset.get("text") else None


def offset_point(offset, node):
    """The learned word position in the live text area, or None unless it shows the same text at
    the same size (Codex, sixth review: a same-size area with other text put another word there)."""
    frame = (node or {}).get("frame")
    offset = word_evidence(offset)
    if not offset or not frame:
        return None
    if text_digest(node) != offset["text"]:
        return None
    if max(abs(frame["w"] - offset["w"]), abs(frame["h"] - offset["h"])) > TEXT_SIZE_TOLERANCE:
        return None
    return frame["x"] + offset["dx"], frame["y"] + offset["dy"]


def same_label(left, right):
    """Two labels for one control: the model writes "Clock Options..." for "Clock Options…"."""
    def norm(text):
        return " ".join((text or "").replace("...", "…").split()).casefold()

    return bool(norm(left)) and norm(left) == norm(right)


def missed_content_click(first, retry):
    """A click by its point that hit no control and changed nothing on screen, redone at another
    point with the same label by a click that selected what the label names.

    full-haiku-43, canvas duplicate shape, arm C: the learning run clicked "Blue rectangle" off
    the shape (still "Nothing selected") and again on it ("Selected shape-blue"). The skill kept
    both clicks. The moved replay's repair of the first one selected the shape, so the repair of
    the second proposed Duplicate and was refused (HEAL_ACTION_CHANGED).
    """
    if not (
        first.action["action"] in CLICK_ACTIONS
        and retry.action["action"] == first.action["action"]
        and first.target.node is None
        and not first.action.get("postcondition_ax_contains")
        and same_label(first.action.get("label"), retry.action.get("label"))
        and same_look(first.observation, retry.observation)
    ):
        return False
    points = (first.target.x, first.target.y, retry.target.x, retry.target.y)
    if None in points:
        return False  # a recorded step known by its selector alone (Codex)
    # Another point, not a second press on the first one (two clicks may be meant: a
    # double-click by hand).
    if max(abs(points[0] - points[2]), abs(points[1] - points[3])) < 4:
        return False
    if first.unchanged is False or first.after is None:
        return False  # its tree hash says it changed something, or nothing was seen after it
    # The miss left the screen exactly as it was, right after it and up to the retry: tree and
    # every pixel (a two-point drawing tool's first click may show only faintly; Codex). The
    # retry, a click on no control, then put up text saying it selected what the label names.
    looks = (first.observation, first.after, retry.observation)
    state = screen_state(first.observation)
    evidence = selection_evidence(retry)
    return (
        state is not None
        and all(screen_state(look) == state for look in looks[1:])
        and all(marked(look) == marked(first.observation) for look in looks[1:])
        and all(same_pixels(first.observation, look) for look in looks[1:])
        and affirms_selection(evidence)
        # The words it shares with the label say which thing, not only what kind ("Selected red
        # rectangle" for "Blue rectangle" shares only "rectangle"; Codex).
        and bool((label_words(evidence) & label_words(retry.action.get("label"))) - KIND_WORDS)
    )


KIND_WORDS = {
    "shape", "rectangle", "circle", "square", "ellipse", "oval", "triangle", "line", "item", "object",
    "element", "box", "row", "cell", "file", "folder", "icon", "image", "text", "layer",
}


def marked(obs):
    """What each node can do and has, beyond its text and place: focused, enabled, its actions. A
    click can change these and nothing else in the tree or the picture (Codex: Duplicate became
    enabled)."""
    return {
        (n.get("role"), n.get("title"), n.get("description"), n.get("identifier"), bool(n.get("focused")),
         n.get("enabled", True), tuple(n.get("actions") or ()))
        for n in nodes(obs)
    }


NOT_SELECTED = re.compile(r"\b(no|not|nothing|none|unavailable|cannot|can't|failed|error|unable)\b", re.I)


def affirms_selection(text):
    """Text that reports a selection ("Selected shape-blue"), not one that asks for it ("… must be
    selected first") or says it failed (Codex)."""
    return bool(text) and re.match(r"\s*selected\b", text, re.I) is not None and not NOT_SELECTED.search(text)


def missed_button_click(first, retry):
    """A coordinate miss followed by a named AX retry of the same visible button.

    demo-rec-3, Settings clock: the tree read right after clicking "Menu Bar" still held the
    General pane, with no title, so the model clicked "Clock Options..." by its place in the
    screenshot, 13 points above the button. Nothing happened; its next answer clicked the
    button by number. The miss compiled to a step with no control, which Dark mode could not
    repair. A miss in a tree with no title counts as the same window.
    """
    if not (
        first.action["action"] == retry.action["action"] == "click"
        and first.target.signal == "vlm"
        and first.target.node is None
        and retry.target.signal == "ax"
        and retry.target.node
        and retry.target.node["role"] == "AXButton"
        and same_label(first.action.get("label"), retry.action.get("label"))
        and not first.action.get("postcondition_ax_contains")
        and all(first.observation.get(k) == retry.observation.get(k) for k in ("bundle_id", "window_frame"))
        and first.observation.get("window_title") in (None, "", retry.observation.get("window_title"))
    ):
        return False
    frame = retry.target.node["frame"]
    # An AX retry of the same button in a stable window can correct a miss beside it.
    # Never erase a click that hit another control or the button itself.
    already_visible = any(
        n["role"] == "AXButton"
        and n.get("frame") == frame
        and same_label(n.get("title") or n.get("description"), first.action["label"])
        for n in nodes(first.observation)
    )
    # The tree after the miss shows no control at its point: it hit nothing that could act.
    hit_nothing = not any(
        n["role"] in POINTER_CONTROLS and inside(n.get("frame"), first.target.x, first.target.y)
        for n in visible_nodes(retry.observation)
    )
    return (already_visible or first.observed_noop() or hit_nothing) and not inside(
        frame, first.target.x, first.target.y
    )


TEXT_CONTENT = {"AXStaticText", "AXTextArea"}
# AXMenu: a long pop-up menu scrolls too (Keyboard Shortcuts' Application menu, fix-1).
SCROLL_CONTAINERS = {"AXOutline", "AXTable", "AXList", "AXBrowser", "AXScrollArea", "AXMenu"}


def smallest_under(obs, x, y, roles):
    boxes = [n for n in visible_nodes(obs) if n["role"] in roles and inside(n.get("frame"), x, y)]
    if not boxes:
        return None
    return min(
        boxes,
        key=lambda n: (n["frame"]["w"] * n["frame"]["h"], not (n.get("title") or n.get("description"))),
    )


def scroll_groups(steps):
    """Associate a consecutive run with its immediate successor, including legacy skills."""
    start = None
    for i, step in enumerate(steps):
        if step["action"] == "scroll":
            if start is None:
                start = i
        elif start is not None:
            yield start, i
            start = None


def row_region(obs, x, y):
    """Flattened lists may expose only a column of adjacent, equal-height rows."""
    rows = [n for n in visible_nodes(obs) if n["role"] in {"AXRow", "AXCell", "AXStaticText", "AXListItem"}]
    for n in rows:
        box = n["frame"]
        if not inside(box, x, y):
            continue
        siblings = sorted({
            other["frame"]["y"] for other in rows
            if other["role"] == n["role"] and other.get("parent") == n.get("parent")
            and all(abs(other["frame"][k] - box[k]) <= 1 for k in ("x", "w", "h"))
        })
        if sum(abs(top - box["y"]) <= 2 * box["h"] + 1 for top in siblings) >= 3:
            return [n["role"], box["x"] - window(obs)["x"], box["w"], box["h"]]
    return None


def scroll_container(entry):
    """The list a learned scroll moved: the smallest scrollable container under its point.

    A scroll stored only by its picture fails once the list has moved (the rows under the
    pointer are what scrolling changes), so a Settings replay healed its sidebar scroll.
    """
    t = entry.target
    if entry.action["action"] != "scroll" or t.x is None or t.y is None:
        return None
    return smallest_under(entry.observation, t.x, t.y, SCROLL_CONTAINERS)


def superseded_selection(first, second):
    """Two word selections in a row in the same text: the second replaces the first.

    A learning run double-clicked beside "shipped", then on it. Replayed, the first step
    selected "shipped" and the second could no longer find what it had selected.
    """
    a, b = first.action, second.action
    if not (a["action"] == b["action"] == "double_click") or a.get("modifiers") or b.get("modifiers"):
        return False
    if any(t.node is not None and t.node["role"] != "AXTextArea" for t in (first.target, second.target)):
        return False
    if any(t.x is None or t.y is None for t in (first.target, second.target)):
        return False
    if any(first.observation.get(k) != second.observation.get(k) for k in ("bundle_id", "window_frame")):
        return False
    one = smallest_under(first.observation, first.target.x, first.target.y, TEXT_CONTENT)
    two = smallest_under(second.observation, second.target.x, second.target.y, TEXT_CONTENT)
    return bool(one and two and (one["role"], one["frame"]) == (two["role"], two["frame"]))


DRAG_RETRY_TOLERANCE_PT = 3


def near_drag_point(a, b):
    return (
        a is not None and b is not None and None not in (a.x, a.y, b.x, b.y)
        and math.hypot(a.x - b.x, a.y - b.y) <= DRAG_RETRY_TOLERANCE_PT
    )


def same_pixels(before, after, point=None):
    """Require comparable images. Ignore only a small hover patch at a known pointer."""
    first, second = decode_image(before.get("window_b64")), decode_image(after.get("window_b64"))
    frame = before.get("window_frame")
    if first is None or second is None or first.size != second.size or (point and not frame):
        return False
    delta = ImageChops.difference(first.convert("RGB"), second.convert("RGB"))
    if point:
        x, y = pixels(frame, first.size, point.x, point.y)
        dx, dy = round(8 * first.width / frame["w"]), round(8 * first.height / frame["h"])
        delta.paste((0, 0, 0), (x - dx, y - dy, x + dx, y + dy))
    return delta.getbbox() is None


def drag_noop(entry, after=None, *, same_drop=True):
    """Never infer a missed drag from unchanged accessibility state alone."""
    before = entry.observation
    if after is None:
        after = entry.after
    if entry.unchanged is False or not after or not restored_window(before, after):
        return False
    end = entry.target.drop
    # A modifier can create a copy right under the pointer. Require even those pixels.
    if same_drop and end and not entry.action.get("modifiers"):
        parents = {n["idx"]: n for n in nodes(before) if "idx" in n}
        if entry.target.node != end.node and all(
            t.node and t.node["role"] == "AXButton" and text_of(t.node) and in_web_area(t.node, parents)
            for t in (entry.target, end)
        ):
            return same_pixels(before, after, end)
    return same_pixels(before, after)


def missed_drag(first, retry):
    """Allow a longer correction from an unmoved grip. Only compilation tolerates aim jitter."""
    start, again = first.target, retry.target
    if (
        first.action["action"] != "drag" or retry.action["action"] != "drag"
        or not near_drag_point(start, again)
        or not start.drop or not again.drop
        or sorted(first.action.get("modifiers") or []) != sorted(retry.action.get("modifiers") or [])
        or ((start.node or again.node) and not same_identity(start.node, again.node))
        or owner_state(first.observation, start.node) != owner_state(retry.observation, again.node)
    ):
        return False
    same_drop = near_drag_point(start.drop, again.drop)
    # A matching hash alone can miss a moving handle. A later look can also show a new
    # item at the old grip even if the immediate post-drag observation was stale.
    return drag_noop(first, same_drop=same_drop) and (
        first.after is retry.observation or drag_noop(first, retry.observation, same_drop=same_drop)
    )


def same_body_state(before, after):
    """Ignore focus and one anonymous readout that moved with the pointer."""
    if not same_look(before, after) or before.get("page_origin") != after.get("page_origin"):
        return False
    old, new = nodes(before), nodes(after)
    if len(old) != len(new):
        return False

    def offset(obs, node):
        box, cursor = node.get("frame"), obs.get("cursor")
        if not box or not cursor or node.get("role") != "AXStaticText":
            return None
        if any(node.get(k) for k in ("title", "description", "identifier", "subrole")):
            return None
        dx = box["x"] - cursor["x"]
        dy = box["y"] + box["h"] / 2 - cursor["y"]
        return (dx, dy) if 0 < dx <= 32 and abs(dy) <= 10 else None

    moved = False
    for a, b in zip(old, new, strict=True):
        if a | {"focused": False} == b | {"focused": False}:
            continue
        # A fixed value change, addition or removal is never tooltip evidence.
        u, v = offset(before, a), offset(after, b)
        if moved or not u or not v or math.dist(u, v) > 10 or a["frame"] == b["frame"]:
            return False
        if a | {"frame": b["frame"], "value": b.get("value")} != b:
            return False
        moved = True
    return True


def redundant_body_drag(entry, following):
    """A stationary press can still select. Keep it unless another measured
    grip takes the same item before anything could use the selection.
    """
    action, grip, landing = entry.action, entry.target, entry.landing
    if (
        action["action"] != "drag" or entry.recorded or entry.correction or entry.goal_achieved
        or action.get("modifiers") or action.get("postcondition_ax_contains") or action.get("wait_ms")
        or not landing or not landing.item or landing.item.stationary_end is None
        or landing.item.original != landing.item.leading or landing.item.target is not None
        or not grip.drop or grip.node or grip.drop.node or grip.reveal_box or grip.drop.reveal_box
        or landing.grip != (grip.x, grip.y) or landing.release != (grip.drop.x, grip.drop.y)
        or not 0 < math.dist(landing.grip, landing.release) <= 2
        or not complete_tree(entry.after) or not same_body_state(entry.observation, entry.after)
        or risk_for(action, obs=entry.observation) == "destructive"
    ):
        return False

    ruler = landing.item.ruler
    head = ruler.playhead
    field = head and table(entry.after).get(head.control)
    # Only a verified edit of the independent ruler position may intervene.
    # An arbitrary toolbar click or shortcut could consume the selection.
    editing = False
    for step in following:
        a, obs = step.action, step.observation
        if a.get("modifiers") or not same_look(entry.after, obs):
            return False
        if a["action"] == "drag":
            point = step.target
            along, across = ("x", "y") if ruler.axis == "x" else ("y", "x")
            # A guide may already have moved away by the post-drag look.
            for scale in detect_rulers(obs):
                if (
                    scale.axis == ruler.axis and abs(scale.cross - ruler.cross) <= 2
                    and scale.playhead and abs(getattr(point, along) - scale.playhead.x) <= 4
                ):
                    return False
            strip = landing.item.stationary_strip
            return bool(
                step.landing and not step.landing.guide and step.landing.visible_edge
                and not step.landing.unchanged
                and step.landing.estimated_grip and step.landing.ruler
                and step.landing.ruler.axis == ruler.axis
                and abs(step.landing.ruler.origin - ruler.origin) <= 2
                and abs(step.landing.ruler.cross - ruler.cross) <= 2
                and strip and strip[0] <= getattr(point, across) <= strip[1]
                and not (
                    step.landing.ruler.playhead
                    and abs(getattr(point, along) - step.landing.ruler.playhead.x) <= 4
                )
                and abs(getattr(point, along) - landing.item.stationary_end) <= 4
                and math.dist(step.landing.grip, step.landing.estimated_grip) > 2
            )
        if not field or not field.get("identifier"):
            return False
        if a["action"] == "click" and same_identity(field, step.target.node):
            editing = True
            continue
        if not editing or not same_identity(field, spin_box_field(obs)):
            return False
        if a["action"] == "type":
            value = parse_label(a.get("text") or "")
            if not value or value.unit != ruler.unit:
                return False
        elif a["action"] != "hotkey" or a.get("key") != "return":
            return False
    return False


def hover_signals(entry):
    # A sequence of exploratory hovers collapses to one dwell on its initial screen.
    # This reference is only for approaching a hover, never for a press.
    result = signals(replace(entry, observation=entry.hover_baseline) if entry.hover_baseline else entry)
    # A point inside a canvas is not the center of the enclosing AX control.
    if entry.target.signal == "vlm" and result["relative_window_xy"]:
        result["ax_selector"] = None
    return result


def reveal_hover(hover, following):
    if not following or following.action["action"] not in POINTER - {"hover", "scroll"}:
        return False
    a, b = hover.target, following.target
    if b.reveal_box or (b.drop and b.drop.reveal_box):
        return True  # A revealed drop can be far from the grip.
    if hover.edge_hover:
        return False  # A live probe is useful in replay only when a mark depended on it.
    if None in (a.x, a.y, b.x, b.y) or not same_look(hover.observation, following.observation):
        return False
    # A nearby grip/click can use an anchor containing the revealed control. A row
    # toolbar can appear farther away and supply a newly visible AX target.
    if max(abs(a.x - b.x), abs(a.y - b.y)) <= 64:
        return True
    if not b.node:
        return False
    return not selector_candidates(selector_for(b.node, following.observation), hover.observation)


TRANSIENT_ROLES = DIALOG_SUBROLES | {
    "AXSheet", "AXPopover", "AXMenu", "AXAlert", "AXOpenPanel", "AXSavePanel",
}
WRITE_COMMAND = re.compile(
    r"\b(save|apply|create|new|add|move|rename|duplicate|toggle|enable|disable|install|export|upload|copy|paste)\b",
    re.I,
)


def transient_ui(obs):
    """Require an observed transient surface. A different document is not a dialog."""
    return any(
        n["role"] in TRANSIENT_ROLES or n.get("subrole") in TRANSIENT_ROLES
        for n in nodes(obs)
    )


def detour_action(entry):
    """Allow only opening, navigating, and explicitly abandoning a transient surface."""
    action, target = entry.action, entry.target
    kind = action["action"]
    if entry.goal_achieved or action.get("text") or risk_for(action, target.node) == "destructive":
        return None
    if kind == "hotkey":
        key = (action.get("key") or "").casefold()
        if key == "o" and action.get("modifiers") == ["cmd"]:
            return "open"
        if key in {"esc", "escape"} and not action.get("modifiers"):
            return "close"
        return None
    if kind not in {"click", "double_click", "right_click"} or action.get("modifiers"):
        return None
    node = coordinate_control(target, entry.observation) or target.node or {}
    role = node.get("role")
    if role in TOGGLES | TEXT_INPUTS | {"AXSlider", "AXIncrementor"} or (
        role in INTERACTIVE and toggle_state(node) is not None
    ):
        return None
    name = (text_of(node) or action.get("label") or "").casefold().strip().rstrip(".…")
    if WRITE_COMMAND.search(name) or WRITE_COMMAND.search(action.get("label") or ""):
        return None
    if kind == "click" and name == "cancel" and role == "AXButton":
        return "close"
    if kind == "click" and re.fullmatch(r"open( file)?", name):
        return "open"
    if role in {"AXRow", "AXCell", "AXOutlineRow", "AXStaticText", "AXGroup", "AXButton", "AXImage"} and (
        re.fullmatch(r"(desktop|downloads|documents|home)( \(sidebar\))?|.+ (folder|directory)", name)
    ):
        return "navigate"
    return None


def restored_window(before, after):
    # The daemon hash alone omits control values and selection. Require observable
    # state equality even if a setting changed without changing the layout.
    if before.get("page_origin") != after.get("page_origin"):
        return False
    if not same_look(before, after) or not before.get("bundle_id") or not before.get("window_frame"):
        return False
    if not all(map(complete_tree, (before, after))):
        return False
    state = screen_state(before)
    if state is None or state != screen_state(after):
        return False
    return all(
        a.get(field) == b.get(field)
        for a, b in zip(in_view(before), in_view(after), strict=True)
        for field in ("identifier", "selected", "enabled")
    )


def setting_values(obs):
    """A row or label can toggle a setting even when the click misses its AX checkbox."""
    return [
        (n["role"], n.get("identifier"), text_of(n), n.get("value"), n.get("selected"))
        for n in nodes(obs)
        if n["role"] in TOGGLES | {"AXSlider", "AXIncrementor"}
    ]


def app_values(obs):
    """The values the app reports in named or identified fields (`readouts`), by field. An
    unnamed label (a pointer tooltip) is no app-reported value."""
    return {key: value for key, value, _ in readouts(obs) if key[1] or key[2]}


COMMIT_KEYS = {"return", "enter"}  # Tab moves focus: never a commit (Gemini r26)
# Buttons that change only how the app shows its content, by their own name. One inside a net-zero
# detour is kept in place (attempt 28: Zoom Timeline In), since a later step may rely on the view it
# left. "Fit to Canvas" or "Auto-Fit" edit content and are not view controls (Gemini r26).
VIEW_CONTROL = re.compile(
    r"\bzoom\s*(?:in|out|timeline(?:\s*(?:in|out))?|reset|to\s*fit)\b"
    r"|\bfit\s*(?:to\s*)?(?:window|view|timeline)\b",
    re.I,
)
LONG_VALUE = 100  # readouts keep only this much of a value; a longer one is never proved unchanged


def lasting_state(obs, shown_by=frozenset()):
    """What a step could leave behind in this window: every named value the app reports (a
    multiset, so two fields with one name both count), every unnamed text input's value (Shotcut's
    QML Duration field), settings, sliders and toggles (but those in `shown_by`: the zoom a kept view
    control set), and the controls with their enabled and selected states. None when a text value
    is too long to compare whole."""
    shown = visible_nodes(obs)
    inputs = [n for n in shown if n["role"] in TEXT_INPUTS]
    if any(len(str(n.get("value") or "")) >= LONG_VALUE for n in inputs) or any(
        # Gemini r27: readouts keep only LONG_VALUE characters of a named value.
        n["role"] == "AXStaticText" and (n.get("title") or n.get("description") or n.get("identifier"))
        and len(str(n.get("value") or "")) >= LONG_VALUE
        for n in shown
    ):
        return None
    named = sorted((key, value) for key, value, _ in readouts(obs) if key[1] or key[2])
    # Every text input whole, by its raw name and identifier: a generated QML identifier is no
    # stable name (`stable_identifier`), so such a field is in no other part (Gemini r27).
    unnamed = sorted(
        (n["role"], n.get("title") or "", n.get("description") or "", n.get("identifier") or "",
         str(n.get("value") or ""))
        for n in inputs
    )
    controls = sorted(
        (n["role"], n.get("title") or "", n.get("description") or "", n.get("identifier") or "",
         bool(n.get("enabled", True)), bool(n.get("selected")))
        for n in table(obs).values()
    )
    settings = sorted(tuple(map(str, s)) for s in setting_values(obs) if s[:3] not in shown_by)
    return named, unnamed, settings, controls, controls_state(obs)


def changed_region(entry):
    """The part of the window a step redrew, in points; None when the looks cannot tell."""
    first = decode_image(entry.observation.get("window_b64"))
    second = decode_image(entry.after.get("window_b64"))
    frame = entry.observation.get("window_frame")
    if first is None or second is None or first.size != second.size or not frame:
        return None
    box = ImageChops.difference(first.convert("RGB"), second.convert("RGB")).getbbox()
    if not box:
        return dict(x=frame["x"], y=frame["y"], w=0, h=0)
    sx, sy = frame["w"] / first.width, frame["h"] / first.height
    return dict(
        x=frame["x"] + box[0] * sx, y=frame["y"] + box[1] * sy,
        w=(box[2] - box[0]) * sx, h=(box[3] - box[1]) * sy,
    )


def focused_field(obs):
    return next(
        (
            (n["role"], n.get("title"), n.get("description"), n.get("identifier"), str(n.get("frame")))
            for n in nodes(obs) if n.get("focused")
        ),
        None,
    )


def same_field(click, typing):
    """The click focused the field the typing went into."""
    node = click.target.node
    if not node or node["role"] not in TEXT_INPUTS:
        return False
    into = typing.target.node or next((n for n in nodes(typing.observation) if n.get("focused")), None)
    keys = ("role", "title", "description", "identifier", "frame")
    return bool(into) and all(node.get(k) == into.get(k) for k in keys)


def net_zero_detours(entries, parameters=None):
    """hw-weekly-28: the learner dragged the clip's trimmed end from 6.000 to 6.067, tried eight
    drags that changed nothing, moved the playhead to 6.000 and zoomed in, then snapped the end
    back to 6.000 and the playhead back to 0. Replayed, every step of that detour needed the 6.067
    state its anchors were learned on (week 2: 6 heals). Drop such a span, conservatively:

    - it starts with a step that changes an app-reported value (`app_values`), and at its end the
      window shows exactly what it showed before the span (`lasting_state`: every value, setting
      and control state), with complete trees at both ends; the first such end closes it, with any
      Return or Enter that directly follows it;
    - every step in it has no effect but the values that came back: a hover whose mark goes too, a
      canvas drag (no AX control at either end, no revealed mark, no modifiers) that changed a
      value or moved nothing, a click that focuses a text field (the one right before the span
      too), typing (never a supplied parameter or file name) or a commit key, or a canvas click
      the app shows no sign of (same tree, same pixels);
    - a click on a view control (`VIEW_CONTROL`) that changes no value is kept where it is, unless
      a later canvas step in the window may depend on the view it left. Any other step (a button,
      a toggle, a revealed mark's drag, a destructive or recorded step) keeps the span whole;
    - focus is where it was before the span when typing or a key follows it, the hover a kept
      step's mark needs is kept, and no two drags become adjacent: a retained drag right after it
      is never a correction of a dropped one, nor newly paired with a kept one (Gemini r26).

    A trim that does not come back (8.000 -> 6.533 -> 6.000) is never a candidate.
    """
    supplied = {v.rstrip(LINE_BREAKS) for v in (parameters or {}).values() if isinstance(v, str)}
    if any(not complete_tree(e.observation) or not complete_tree(e.after) for e in entries):
        return entries
    values = [(app_values(e.observation), app_values(e.after)) for e in entries]
    states = {}

    def state(obs, shown_by):
        if (id(obs), shown_by) not in states:
            states[id(obs), shown_by] = lasting_state(obs, shown_by)
        return states[id(obs), shown_by]

    def same_state(a, b, shown_by=frozenset()):
        first, second = state(a, shown_by), state(b, shown_by)
        return first is not None and first == second

    def view_control(entry):
        """A click on a button the app names a view control. Its AX name only, never the model's
        label (Gemini r27: "Click Apply to fit timeline")."""
        a, node = entry.action, entry.target.node
        name = " ".join(str(node.get(k) or "") for k in ("title", "description")) if node else ""
        return a["action"] == "click" and node and node["role"] == "AXButton" and VIEW_CONTROL.search(name)

    def setting_changes(entry):
        old, new = set(setting_values(entry.observation)), set(setting_values(entry.after))
        return frozenset(s[:3] for s in old ^ new)

    def view_settings(entry):
        """The settings a view control's click changed (Zoom Timeline In: the zoom slider)."""
        return setting_changes(entry) if view_control(entry) else frozenset()

    shown = [view_settings(e) for e in entries]

    def canvas_later(origin, end, kept):
        """A later step placed by coordinates where a kept view control redrew the window (Zoom
        Timeline In centres on the playhead the detour moved): it depends on the pruned state."""
        regions = [changed_region(entries[i]) for i in kept]
        placed = {"drag", "click", "double_click", "right_click", "hover"}
        return any(
            e.action["action"] in placed and not e.target.node
            and same_window(origin, e.observation)
            and any(region is None or inside(region, e.target.x, e.target.y) for region in regions)
            for e in entries[end + 1:]
        )

    def kind(index):
        entry = entries[index]
        a, target = entry.action, entry.target
        before, after = values[index]
        if (
            entry.recorded or entry.goal_achieved or a.get("dismiss") or a.get("confirmed")
            or not same_window(entries[index].observation, entry.after)
            or risk_for(a, target.node, obs=entry.observation) == "destructive"
        ):
            return None
        action = a["action"]
        if action == "hover":
            return "drop"
        if action == "drag":
            canvas = not target.node and not (target.drop and target.drop.node)
            revealed = target.reveal_box or (target.drop and target.drop.reveal_box)
            if not canvas or revealed or a.get("modifiers") or not target.drop:
                return None
            # A drag that changed no reported value must have moved nothing (attempt 28's eight
            # missed drags); a real fade or clip drag can leave every value as it was.
            landing = entry.landing
            still = (
                landing is not None and not landing.item and not landing.app_report
                and (landing.edge is None or landing.unchanged)
            )
            return "drop" if before != after or still or same_pixels(entry.observation, entry.after) else None
        if action == "type":
            text = (a.get("text") or "").rstrip(LINE_BREAKS)
            if not text or a.get("modifiers") or text in supplied or filename_parameter(text, parameters):
                return None
            return "drop"
        if action == "hotkey":
            key = (a.get("key") or "").lower()
            return "drop" if key in COMMIT_KEYS and not a.get("modifiers") and before == after else None
        if action != "click" or a.get("modifiers") or before != after:
            return None
        node = target.node
        if node and node["role"] in TEXT_INPUTS:
            return "drop"
        if view_control(entry):
            return "keep"
        if not node and same_state(entry.observation, entry.after) and same_pixels(
            entry.observation, entry.after, target
        ):
            return "drop"
        return None

    dropped = set()
    for start, entry in enumerate(entries):
        before, after = values[start]
        if before == after or start in dropped:
            continue
        origin = entry.observation
        end, masked = None, frozenset()
        for i in range(start, len(entries)):
            masked |= shown[i]
            if same_state(origin, entries[i].after, masked):
                end = i
                break
        if end is None:
            continue
        while (
            end + 1 < len(entries) and entries[end + 1].action["action"] == "hotkey"
            and (entries[end + 1].action.get("key") or "").lower() in COMMIT_KEYS
            and same_state(origin, entries[end + 1].after, masked)
        ):
            end += 1
        first = start

        def hovers_before(first):
            while first > 0 and entries[first - 1].action["action"] == "hover" and first - 1 not in dropped:
                first -= 1
            return first

        first = hovers_before(first)
        if (
            first == start and first > 0 and first - 1 not in dropped and entry.action["action"] == "type"
            and entries[first - 1].action["action"] == "click" and same_field(entries[first - 1], entry)
        ):
            # The click that focused the field the span typed into goes with it (Gemini r26).
            first = hovers_before(first - 1)
            origin = entries[first].observation
        kinds = {i: kind(i) for i in range(first, end + 1)}
        following = entries[end + 1] if end + 1 < len(entries) else None
        for i, k in kinds.items():
            # A hover goes only with the step whose mark it reveals.
            nxt = entries[i + 1] if i + 1 < len(entries) else None
            if k == "drop" and entries[i].action["action"] == "hover" and reveal_hover(entries[i], nxt):
                if kinds.get(i + 1) != "drop":
                    kinds[i] = "keep"
        kept_steps = [i for i, k in kinds.items() if k == "keep" and entries[i].action["action"] != "hover"]
        acting = [j for j, e in enumerate(entries) if e.action["action"] != "hover" and j not in dropped]
        before_span = next((j for j in reversed(acting) if j < first), None)
        after_span = next((j for j in acting if j > end), None)
        if (
            None in kinds.values()
            or not all(same_window(origin, entries[i].observation) for i in kinds)
            or (following and following.action["action"] == "drag" and following.correction)
            or (
                not kept_steps and before_span is not None and after_span is not None
                and entries[before_span].action["action"] == entries[after_span].action["action"] == "drag"
            )
            or (
                following and following.action["action"] in {"type", "hotkey"}
                and focused_field(origin) != focused_field(entries[end].after)
            )
            or (kept_steps and canvas_later(origin, end, kept_steps))
            # A leading field click moved `origin`: the state before it must come back too.
            or not same_state(origin, entries[end].after, masked)
            # A masked setting is the kept view control's alone; a dropped step must not change it.
            or any(k == "drop" and setting_changes(entries[i]) & masked for i, k in kinds.items())
        ):
            continue
        dropped.update(i for i, k in kinds.items() if k == "drop")
    return [e for i, e in enumerate(entries) if i not in dropped]


def drop_cancelled_detours(entries):
    """Inspect raw spans before repeat/undo compression can hide a write or toggle."""
    kept = []
    start = None
    entries = list(entries)
    for index, entry in enumerate(entries):
        before, after = entry.observation, entry.after
        if after is None and index + 1 < len(entries):
            after = entries[index + 1].observation
        kept.append(entry)
        if not after or before.get("bundle_id") != after.get("bundle_id"):
            start = None
            continue
        if not transient_ui(before):
            start = len(kept) - 1 if transient_ui(after) and detour_action(entry) == "open" else None
        elif start is not None and before.get("bundle_id") == kept[start].observation.get("bundle_id"):
            action = detour_action(entry)
            if not transient_ui(after):
                original = kept[start].observation
                images = original.get("window_b64") or after.get("window_b64")
                if action == "close" and restored_window(original, after) and (
                    not images or same_pixels(original, after)
                ):
                    del kept[start:]
                start = None
            elif action != "navigate" or setting_values(before) != setting_values(after):
                start = None
        else:
            start = None
    return kept


def filename_parameter(text, parameters):
    """A filename stem may be typed with a literal extension in a save dialog."""
    matches = [
        (key, stem)
        for key, stem in (parameters or {}).items()
        if (key in {"filename", "file_name", "output_name", "stem"} or key.endswith("_stem"))
        and isinstance(stem, str)
        and stem
        and text.startswith(stem)
        and re.fullmatch(r"\.[a-zA-Z0-9]{1,10}", text[len(stem):])
    ]
    return matches[0] if len(matches) == 1 else None


def typed_field(entry, prefix, value):
    """Require one readable edit, including when a QML text area omits focus."""
    def fields(obs):
        if not obs or not complete_tree(obs):
            return []
        inputs = [n for n in nodes(obs) if n["role"] in TEXT_INPUTS]
        return [n for n in inputs if n.get("focused")] or inputs

    pairs = [
        (a, b)
        for a in fields(entry.observation)
        if (not prefix or a.get("value") == prefix) and only_match(a, entry.observation)
        for b in fields(entry.after)
        if b.get("value") == value and kept_field(a, entry.observation, b, entry.after)
    ]
    return pairs[0][0] if len(pairs) == 1 else None


def join_parameter_typing(entries, parameters, positions, prior=None):
    """Join only contiguous fragments of a declared input, witnessed in the same field."""
    def fragment(entry):
        a = entry.action
        text = a.get("text")
        if (
            a["action"] == "type"
            and isinstance(text, str)
            and text.isprintable()
            and not entry.recorded
            and not a.get("modifiers")
            and not a.get("confirmed")
            and risk_for(a, entry.target.node) != "destructive"
        ):
            return text
        return None

    result = []
    i = 0
    while i < len(entries):
        first = entries[i]
        i += 1
        result.append(first)
        text = fragment(first)
        if not text or text in parameters.values() or first.goal_achieved or i == len(entries):
            continue
        prior_field = typed_field(first, "", text)
        if prior_field is None:
            continue
        for j in range(i, len(entries)):
            last = entries[j]
            part = fragment(last)
            if not part or positions[id(last)] != positions[id(entries[j - 1])] + 1:
                break
            field = typed_field(last, text, text + part)
            if not field or not kept_field(prior_field, first.observation, field, last.observation):
                break
            text += part
            if text in parameters.values() or filename_parameter(text, parameters):
                result[-1] = replace(
                    first, action=first.action | {"text": text}, after=last.after,
                    post_hash=last.post_hash, goal_achieved=last.goal_achieved,
                )
                if prior is not None and id(first) in prior:
                    prior[id(result[-1])] = prior[id(first)]
                i = j + 1
                break
            if last.goal_achieved:
                break
    return result


def lasting_report(report):
    """A landing report naming a value the app changed in place ("Total Duration was 8, now 6"), not
    only a readout that came up with the pointer ("00:00.000 (new)", attempt 30 s24's tooltip)."""
    lines = report.removeprefix("The app reports: ").split("; ") if report else []
    return any(not line.endswith(" (new)") for line in lines)


def left_nothing(entry, previous=None, following=None):
    """A drag with no lasting effect is never compiled (round 28, D4; attempt 30 s24: pressed at the
    clip's old corner, it changed nothing, and replayed it was repaired into a trim). Only a lone
    canvas drag: one on a control or a revealed mark, a correction, or one next to another drag
    (a missed try and its retry; `previous` and `following` are the nearest steps that are not
    hovers, which compile away) is left to the repeat and correction rules. Round 29 (Gemini r28):
    the window's whole lasting state (`lasting_state`) and its dialogs are the same, and the
    landing measured no item, no value the app changed and no edge that moved (but the hover
    ring's rim under the pointer)."""
    action, grip, landing = entry.action, entry.target, entry.landing
    if (
        action["action"] != "drag" or entry.recorded or entry.goal_achieved or action.get("modifiers")
        or not grip.drop or None in (grip.x, grip.y, grip.drop.x, grip.drop.y) or entry.after is None
        or grip.node or grip.drop.node or grip.reveal_box or grip.drop.reveal_box or entry.correction
        or any(e is not None and e.action["action"] == "drag" for e in (previous, following))
    ):
        return False
    if landing is not None and (landing.item or landing.readbacks or lasting_report(landing.app_report)):
        return False
    release = grip.drop.x, grip.drop.y
    if landing is not None and landing.edge is not None and not landing.unchanged:
        # A measured edge that moved, but the rim of the hover ring under the pointer (s24's
        # "edge" at 295.6 is that ring's left side, 1.1 pt outside its fitted box).
        ring = pointer_ring(entry.after, release)
        if not ring or not holds_point(
            dict(x=ring["x"] - 2, y=ring["y"] - 2, w=ring["w"] + 4, h=ring["h"] + 4), *landing.edge
        ):
            return False
    state = lasting_state(entry.observation)
    if (
        state is None or state != lasting_state(entry.after)
        or dialogs(entry.observation) != dialogs(entry.after)
    ):
        return False
    return lasting_noop_drag(
        entry.observation, entry.after, release, math.dist((grip.x, grip.y), release), (grip.x, grip.y)
    )


def compress(entries, parameters=None, *, prior=None):
    entries = list(entries)
    if any(not e.recorded and (not complete_tree(e.observation) or (
        e.after is not None and not complete_tree(e.after)
    )) for e in entries):
        return entries
    if parameters:
        positions = {id(entry): i for i, entry in enumerate(entries)}
    kept = []
    previous = None
    entries = [
        item
        for item in drop_cancelled_detours(entries)
        if item.action["action"] not in {"move", "mouse_move", "cursor_move"}
        and not item.action.get("dead_click")
    ]
    for i, item in enumerate(entries):
        a = item.action
        if a["action"] == "hover":
            if i + 1 == len(entries) or not reveal_hover(item, entries[i + 1]):
                continue
        if a["action"] == "drag":
            # The nearest steps that stay: hovers compile away (Gemini r28: two drags made
            # adjacent across a pruned drag and its hovers read as a missed try and its retry).
            following = next((e for e in entries[i + 1:] if e.action["action"] != "hover"), None)
            nearest = next((e for e in reversed(kept) if e.action["action"] != "hover"), None)
            if left_nothing(item, nearest, following):
                continue
        if a["action"] == "undo" or (
            a["action"] == "hotkey" and (a.get("key") or "").lower() == "z" and a.get("modifiers") == ["cmd"]
        ):
            if kept and kept[-1].action["action"] == "type":
                kept.pop()
                previous = kept[-1] if kept else None
                continue
            if a["action"] == "undo":
                continue
        if previous and kept and kept[-1] is previous and (
            missed_button_click(previous, item)
            or wrong_mark_click(previous, item)
            or retargeted_miss(previous, item)
            or missed_content_click(previous, item)
            or superseded_selection(previous, item)
            or missed_drag(previous, item)
        ):
            kept.pop()
            previous = kept[-1] if kept else None
        # The same action among other controls of its page is not a repeat (the next wizard
        # page's own "Next", taken after a look again showed the page had changed); a countdown
        # ticking, or another tab's title, does not make it another page (Codex).
        repeat = (
            previous
            and a["action"] not in {"drag", "scroll"}
            and item.signature() == previous.signature()
            and owner_state(item.observation, item.target.node)
            == owner_state(previous.observation, previous.target.node)
        )
        if not (repeat and (previous.observed_noop() or item.observed_noop())):
            kept.append(item)
        previous = item
        if item.goal_achieved:
            break
    # Apply Undo and other removals to the original keystrokes before joining any fragments.
    kept = drop_retried_attempts(kept)
    kept = [
        e for i, e in enumerate(kept)
        if not e.landing or not redundant_body_drag(e, kept[i + 1:])
    ]
    kept = net_zero_detours(kept, parameters)
    return join_parameter_typing(kept, parameters, positions, prior) if parameters else kept


def controls_state(obs):
    """The window and the controls a step could act on, by what they are; not text that changes
    by itself (a countdown) or focus."""
    shown = frozenset(
        (n["role"], n.get("subrole"), n.get("title"), n.get("description"), n.get("identifier"))
        for n in table(obs).values()
    )
    return obs.get("bundle_id"), obs.get("window_title"), shown


OWNER_ROLES = {"AXWebArea", "AXSheet"}


def owner_state(obs, node):
    """The controls of the page, sheet or dialog that holds `node`, by what they are; the whole
    window's (`controls_state`) when there is none or no node. A browser tab's title changing
    outside the page is not the page advancing (Codex)."""
    by_index = {n["idx"]: n for n in nodes(obs) if "idx" in n}
    owner = node and next(
        (
            p
            for p in parent_chain(node, by_index)
            if p["role"] in OWNER_ROLES or "dialog" in str(p.get("subrole") or "").lower()
        ),
        None,
    )
    if not owner:
        return controls_state(obs)
    shown = frozenset(
        (n["role"], n.get("subrole"), n.get("title"), n.get("description"), n.get("identifier"))
        for n in table(obs).values()
        if any(p is owner for p in parent_chain(n, by_index))
    )
    # The owner's own identity too: two dialogs one after the other, "Approve report A" and
    # "Approve report B", each with its Approve, are two approvals (Codex).
    who = tuple(owner.get(k) for k in ("role", "subrole", "title", "description", "identifier"))
    return obs.get("bundle_id"), who, shown


def in_view(obs):
    """The nodes a screen shows: all but those lying wholly outside a scroll area around them.

    full-haiku-45, Finder rename, learning: the sidebar's icons scrolled below its bottom edge
    changed size from one read to the next (11, 15 or 17 points high), so ten Returns that only
    took the file name in and out of editing never showed the same screen twice, and the cycle
    rule never told the model. Only a scroll area clips here, and only what it shows none of: a
    document taller than its scroll area, or a sheet hanging past its window, still counts
    (Fable review)."""
    by_index = {n["idx"]: n for n in nodes(obs) if "idx" in n}

    def clipped(node):
        frame = node.get("frame")
        return bool(frame) and any(
            p["role"] == "AXScrollArea" and (clip := p.get("frame")) and clip["w"] > 0 and clip["h"] > 0
            and not overlaps(frame, clip)
            for p in parent_chain(node, by_index)
        )

    return [n for n in nodes(obs) if not clipped(n)]


def overlaps(a, b):
    """Two frames share some area."""
    return (
        a["x"] < b["x"] + b["w"] and b["x"] < a["x"] + a["w"]
        and a["y"] < b["y"] + b["h"] and b["y"] < a["y"] + a["h"]
    )


def screen_state(obs):
    """What a screen shows, without keyboard focus (a closed palette hands focus elsewhere)."""
    if not complete_tree(obs):
        return None
    shown = tuple(
        (
            n.get("role"),
            n.get("subrole"),
            n.get("title"),
            n.get("description"),
            str(n.get("value")),
            tuple(sorted((n.get("frame") or {}).items())),
        )
        for n in in_view(obs)
    )
    # Not the observation's window_frame: that is the frame of the captured image, which for one
    # alert is its window-list bounds (1 point of border) and, while it fades in, its AX frame
    # (full-haiku-40, Preview resize: the same alert alternated, so the loop OK, Return was never
    # one cycle). The tree's own window node carries the window's position.
    framed = any(
        n.get("parent", -1) == -1 and n.get("role") in ("AXWindow", "AXSheet") and n.get("frame")
        for n in nodes(obs)
    )
    if shown and not framed:
        # A tree with no framed window (only the menu bar) says nothing of where the window is:
        # then the captured frame does, within 2 points on every edge (its 1-point border aside;
        # Codex, tenth and eleventh reviews: rounding to a grid split frames on a grid line).
        shown += (NearFrame.of(obs.get("window_frame")),)
    return (obs.get("bundle_id"), obs.get("window_title"), shown) if shown else None


class NearFrame:
    """A captured window frame, equal to another within FRAME_TOLERANCE points on every edge."""

    def __init__(self, edges):
        self.edges = edges

    @classmethod
    def of(cls, frame):
        frame = frame or {}
        return cls(tuple(float(frame.get(k) or 0) for k in ("x", "y", "w", "h")))

    def __eq__(self, other):
        return isinstance(other, NearFrame) and all(
            abs(a - b) <= FRAME_TOLERANCE for a, b in zip(self.edges, other.edges, strict=True)
        )

    def __hash__(self):
        return 0  # equal frames must hash alike; near frames are not ordered or bucketed

    def __repr__(self):
        return f"NearFrame{self.edges}"


FRAME_TOLERANCE = 2.0


def attempt_key(entry):
    a = entry.action
    return (
        a["action"],
        (a.get("label") or "").strip().casefold(),
        a.get("text"),
        a.get("key"),
        tuple(sorted(a.get("modifiers") or [])),
    )


def drop_retried_attempts(entries):
    """Drop a first attempt that missed, ended on the screen it began on, and was redone step for step.

    full-haiku-35, VS Code quick open: the learning run opened Quick Open, typed the file name and
    clicked below the result, which closed the palette with no file open. The screen was the
    starting one again (only focus differed), and the model did the same three steps once more,
    this time on the row. The skill kept both attempts: its replay redid the miss by its picture.
    """
    entries = list(entries)
    states = [screen_state(e.observation) for e in entries]
    if not any(states):
        return entries  # Watch-Once recordings carry no trees: nothing to compare.
    keys = [attempt_key(e) for e in entries]
    start = 0
    while start < len(entries):
        if size := retried_size(entries, states, keys, start):
            # The retry now starts here; check it again.
            del entries[start : start + size], states[start : start + size], keys[start : start + size]
        else:
            start += 1
    return entries


def landed_on_label(entry):
    """True when a click landed on text or a control that reads its label. False only when it
    landed on nothing that does while something reading the label was on screen elsewhere (the
    click missed it). None when it cannot tell: not a pointer click, an unnamed control, or
    nothing on screen that reads the label."""
    a, t = entry.action, entry.target
    if a["action"] not in POINTER - {"scroll"} or t.x is None or t.y is None or not a.get("label"):
        return None
    label = a["label"]
    if t.node is not None:
        name = text_of(t.node)
        if not name:
            return None  # e.g. a button known only by its identifier: maybe exactly the target
        if reads(label, name):
            return True
    shown = [
        n for n in visible_nodes(entry.observation) if n["role"] != "AXWindow" and reads(label, text_of(n))
    ]
    if any(inside(n.get("frame"), t.x, t.y) for n in shown):
        return True
    return False if shown else None


def retried_size(entries, states, keys, start):
    """The length of the attempt at `start` that the next steps redo from the same screen, or 0.

    Only attempts of two or more steps (a single repeated action stays with compress's own rule),
    and only with evidence of the miss: one of the attempt's clicks landed on nothing that reads
    its label, and the retry's matching click did. Every other step of the attempt must have
    changed the screen, so that its return to the first screen shows those effects were undone:
    a step with no visible effect (a canvas, the clipboard, a save) may have done real work.
    """
    first = states[start]
    if first is None:
        return 0
    for size in range(2, (len(entries) - start) // 2 + 1):
        later = start + size
        if states[later] != first or keys[start:later] != keys[later : later + size]:
            continue
        if any(e.action["action"] == "drag" for e in entries[start:later]):
            continue  # Only missed_drag can establish that a gesture had no effect.
        a, b = entries[start].before_hash, entries[later].before_hash
        if a and b and a != b:
            continue  # The daemon's hashes (role, title, identifier, frame) disagree.
        pairs = zip(entries[start:later], entries[later : later + size], strict=True)
        misses = {
            i
            for i, (miss, retry) in enumerate(pairs)
            if landed_on_label(miss) is False and landed_on_label(retry)
        }
        if misses and all(
            None not in (states[start + i], states[start + i + 1])  # a missing read shows nothing
            and states[start + i + 1] != states[start + i]
            for i in range(size)
            if i not in misses
        ):
            return size
    return 0


HELP_ROLES = {"axtooltip", "axhelptag", "axhelpbubble"}
BUBBLE_DISTANCE_PT = 32


def resting_text(entries):
    """Static text that comes or goes without a press, including discarded exploratory hovers."""
    def labels(obs):
        return {
            value.casefold()
            for node in nodes(obs) if node["role"] == "AXStaticText"
            for value in (node.get("title"), node.get("value"), node.get("description"))
            if isinstance(value, str) and value.strip()
        }

    seen = {}
    previous = None
    for entry in entries:
        pairs = [(previous, entry.observation)]
        if entry.action["action"] == "hover":
            pairs.append((entry.observation, entry.after))
        for before, after in pairs:
            if before is after or not before or not after or not same_look(before, after):
                continue
            if complete_tree(before) and complete_tree(after):
                key = (after.get("bundle_id"), after.get("window_number"), after.get("window_title"))
                seen.setdefault(key, set()).update(labels(before) ^ labels(after))
        previous = entry.after
    return seen


def postcondition_look(entry, resting):
    """Exclude pointer feedback from all three text heuristics, leaving the actual AX tree intact."""
    obs = entry.after
    key = (obs.get("bundle_id"), obs.get("window_number"), obs.get("window_title"))
    transient = resting.get(key, set())
    by_index = {n["idx"]: n for n in nodes(obs) if "idx" in n}
    help_nodes = [
        n for n in nodes(obs)
        if any(str(n.get(k) or "").casefold() in HELP_ROLES for k in ("role", "subrole"))
    ]
    point = entry.target.drop or entry.target

    def feedback(node):
        if help_nodes and (node in help_nodes or any(p in help_nodes for p in parent_chain(node, by_index))):
            return True
        if node["role"] != "AXStaticText":
            return False
        values = [str(node.get(k) or "").casefold() for k in ("title", "value", "description")]
        if transient.intersection(values):
            return True
        # Some toolkits expose a floating rich-text bubble as plain window text,
        # even after the pointer leaves. Limit this fallback to the resting point.
        box = node.get("frame")
        if (
            box and point.x is not None and point.y is not None
            and any(re.search(r"<br\s*/?>", v) for v in values)
        ):
            dx = max(box["x"] - point.x, point.x - box["x"] - box["w"], 0)
            dy = max(box["y"] - point.y, point.y - box["y"] - box["h"], 0)
            return math.hypot(dx, dy) <= BUBBLE_DISTANCE_PT
        return False

    return obs | {
        "ax_tree_json": (obs.get("ax_tree_json") or {})
        | {"nodes": [n for n in nodes(obs) if not feedback(n)]}
    }


REPLAY_GRIP_TOLERANCE_PT = 5


def edge_anchor_matches(step, obs, point, landing):
    """An edge alone is not a grip. For a direct press exactly on that
    edge, also require the original non-flat visual anchor in place.
    """
    saved = step.get("visual_anchor_phash")
    if (
        not landing or not landing.edge or landing.estimated_grip or not point
        or math.dist(landing.edge, point) > 1 or not saved or int(saved, 16).bit_count() < 2
    ):
        return False
    image = decode_image(obs.get("window_b64"))
    if not image:
        return False
    pos = pixels(obs["window_frame"], image.size, *point)
    return not padded_flat(image, *pos) and anchor(image, *pos) == saved


def learn_correction(context, steps, entries, index, preceding):
    """Only link a corrective press if the replay verifier can prove it
    from the retained learning observations, without any model advice.
    """
    source_id, prior = preceding
    entry, step = entries[index], steps[index]
    after, shown = prior.after, entry.observation
    if not (entry.correction or (
        prior.landing and not prior.landing.within_tolerance
        and prior.landing.near_landing(entry.target) and same_capture_geometry(after, shown)
    )):
        return True
    if not step.get("relative_window_xy") or not same_look(after, shown):
        return False
    key = step["step_id"]
    point = global_point(shown["window_frame"], *step["relative_window_xy"])
    if source_id in context.get("ring_grips", ()):
        if entries[index - 1] is prior:
            return learn_direct_regrip(context, steps, entries, index, preceding, point)
        # A coordinate retry can lose the mark ID even though it still
        # presses the handle revealed by the immediately preceding hover.
        if (
            index < 3 or steps[index - 2]["step_id"] != source_id
            or steps[index - 1]["action"] != "hover" or not step.get("to_offset")
            or step.get("ax_selector") or entry.target.node or entry.target.drop.node
            or not prior.landing or not prior.landing.edge or not prior.landing.ruler
        ):
            return False
        hover = entries[index - 1]
        source = context.get("media_edges", {}).get(steps[index - 3]["step_id"])
        if not source:
            return False
        learned = dict(
            source=source_id, duration=prior.landing.ruler.duration,
            landed_x=prior.landing.edge[0] - shown["window_frame"]["x"],
        )
        baseline = hover.hover_baseline or hover.observation
        landing = measure_landing(prior.observation, baseline, prior.target, for_verification=True)
        check = verified_regrip(source, landing, hover.target, baseline, shown, point, learned)
        if not check:
            return False
        _, box = check
        context.setdefault("ring_corrections", {})[key] = learned | dict(diameter=box["w"])
        context.setdefault("hover_reveals", {})[key] = dict(start=[box["w"], box["h"]])
        context.setdefault("reveal_hits", {})[key] = dict(start=None, drop=None)
        return True
    landing = measure_landing(prior.observation, after, prior.target, for_verification=True)
    if entries[index - 1] is prior and edge_anchor_matches(step, shown, point, landing):
        context.setdefault("edge_corrections", {})[key] = source_id
        return True
    if (
        not landing or not landing.estimated_grip
        or math.dist(landing.estimated_grip, point) > REPLAY_GRIP_TOLERANCE_PT
    ):
        return False
    context.setdefault("drag_corrections", {})[key] = source_id
    return True


def learn_direct_regrip(context, steps, entries, index, preceding, point):
    """hw-weekly-29 s13: right after a stopped-short ring drag (s12), the learner pressed where its
    landing note said the hover-only handle landed, with no hover first, and the fade landed. The
    evidence is that drag's measured landing, the ring size its own hover revealed (s11), the
    press-time capture and the drag's effect (`verified_direct_regrip`). It is stored as the same
    landed-ring regrip a hover-revealed correction is (`ring_corrections` with `landed_x`), marked
    `direct`: replay dwells at its own measured landing first (`SkillExecutor.regrip_reveal`).
    """
    source_id, prior = preceding
    entry, step = entries[index], steps[index]
    target = entry.target
    if (
        index < 2 or steps[index - 2]["action"] != "hover" or not step.get("to_offset")
        or step.get("ax_selector") or step.get("to_ax_selector") or entry.action.get("modifiers")
        or target.node or (target.drop and target.drop.node)
        or not prior.landing or not prior.landing.edge or not prior.landing.ruler
    ):
        return False
    source = context.get("media_edges", {}).get(steps[index - 2]["step_id"])
    if not source or not source.get("ring_size"):
        return False
    shown = entry.observation  # the press-time capture (Run.capture_gesture_start)
    landing = measure_landing(prior.observation, shown, prior.target, for_verification=True)
    if not landing or not landing.edge or not landing.ruler or not landing.ruler.duration:
        return False
    frame = window(shown)
    size = list(source["ring_size"])
    learned = dict(
        source=source_id, duration=landing.ruler.duration, diameter=size[0], ring_size=size,
        landed_x=landing.edge[0] - frame["x"], x=point[0] - frame["x"], y=point[1] - frame["y"],
        # The learner's press was inside the handle: the live rim's centre must hold it.
        box=[size[0], size[0]], direct=True, dragged=prior.landing.dragged,
    )
    offset = step["to_offset"]
    if abs(offset["dy"]) > 0.1 * abs(offset["dx"]) and abs(offset["dy"]) > 2:
        return False  # it cannot leave the track (as learn_structure; Gemini r27 should-fix 2)
    # Both sides of the proof are verification measurements (Gemini r27 nit 3); a trace entry
    # need not carry its learning-time landing.
    effect = measure_landing(shown, entry.after, target, for_verification=True) if entry.after else None
    if not verified_direct_regrip(source, landing, shown, entry.after, point, learned, effect, offset):
        return False
    key = step["step_id"]
    context.setdefault("ring_corrections", {})[key] = learned
    context.setdefault("hover_reveals", {})[key] = dict(start=size)
    context.setdefault("reveal_hits", {})[key] = dict(start=None, drop=None)
    return True


def learn_revealed_correction(context, steps, entries, index, preceding):
    """hw-weekly-25: a correction that gripped the mark revealed after a
    verified ring drag. Bind the handle to the prior drag's measured landing
    so replay aims from its own landing, not a window position. Keep it only
    if the replay verifier accepts the learning looks. Otherwise the plain
    hover reveal remains.
    """
    key = steps[index]["step_id"]
    learned = context.get("ring_corrections", {}).get(key)
    if learned and "landed_x" not in learned and not bind_revealed_correction(
        context, steps, entries, index, preceding
    ):
        offset = steps[index]["to_offset"]
        if abs(offset["dy"]) > 0.1 * abs(offset["dx"]):
            # learn_structure admitted this drift only for the landing proof.
            context["ring_corrections"].pop(key)


def bind_revealed_correction(context, steps, entries, index, preceding):
    key = steps[index]["step_id"]
    learned = context.get("ring_corrections", {}).get(key)
    source_id, prior = preceding
    if (
        not learned or "landed_x" in learned or index < 3 or source_id not in context.get("ring_grips", ())
        or steps[index - 2]["step_id"] != source_id or steps[index - 1]["action"] != "hover"
    ):
        return
    source = context.get("media_edges", {}).get(steps[index - 3]["step_id"])
    hover, entry = entries[index - 1], entries[index]
    baseline, shown = hover.hover_baseline or hover.observation, entry.observation
    if not source or not same_look(baseline, shown):
        return
    landing = measure_landing(prior.observation, baseline, prior.target, for_verification=True)
    if not landing or not landing.edge or not landing.ruler or not landing.ruler.duration:
        return
    frame = window(shown)
    evidence = learned | dict(
        source=source_id, duration=landing.ruler.duration, diameter=learned["ring_size"][0],
        landed_x=landing.edge[0] - frame["x"],
    )
    aim = landed_ring_aim(landing, frame, evidence)
    if not regrip_landing(source, landing, hover.target, baseline, frame, aim, evidence):
        return
    rim = landed_ring(baseline, shown, aim, evidence)
    if not rim or not verified_regrip(source, landing, hover.target, baseline, shown, center(rim), evidence):
        return False
    context["ring_corrections"][key] = evidence
    return True


def require_model(context, step_id, reason):
    """Round 27 (D3): a step whose replay evidence cannot be verified is kept, and always goes
    through the model at replay: a previewed repair of the step's intent on the current screen
    (`SkillExecutor.heal`). The rest of the skill still replays without the model."""
    context.setdefault("model_steps", {})[step_id] = reason


def prior_drag(steps, step, corrections):
    prior = None
    for action in steps:
        if action["step_id"] == step["step_id"]:
            break
        if action["action"] == "drag" and action["step_id"] not in corrections:
            prior = action
    return prior


def learn_drag_links(context, steps, entries):
    # Only retained gestures can supply evidence. Partial historical traces
    # without post-action looks keep their existing correction links.
    preceding = None
    for i, (step, entry) in enumerate(zip(steps, entries, strict=True)):
        if step["action"] == "drag":
            if preceding and preceding[1].after is not None and not entry.target.reveal_box:
                if not learn_correction(context, steps, entries, i, preceding):
                    # One unverifiable correction no longer discards the skill (attempt 29).
                    require_model(context, step["step_id"], "unverified_correction")
            elif preceding and preceding[1].after is not None:
                learn_revealed_correction(context, steps, entries, i, preceding)
            preceding = step["step_id"], entry
        elif step["action"] != "hover":
            preceding = None

    # A correction can be inferred from the landing even when the trace
    # flag is unset. Resolve the prior trim only after those links exist.
    edges = context.get("media_edges", {})
    corrections = context.get("drag_corrections", {}) | context.get("edge_corrections", {})
    for step, entry in zip(steps, entries, strict=True):
        key = step["step_id"]
        proof = edges.get(key, {})
        if "trimmed" not in proof:
            continue
        prior = prior_drag(steps, step, corrections)
        trim = prior and prior.get("to_offset") and prior.get("relative_window_xy") and edges.get(
            prior["step_id"]
        )
        bound = snapped_target(proof, trim)
        grip = entry.target.x, entry.target.y
        if not bound or not locate_edge(entry.observation, grip, bound):
            del edges[key]


def compile_trace(task_id, prompt, entries, parameters=None, source="vlm_trace", *, context=None):
    entries = list(entries)
    if source != "watch_once":
        for entry in entries:
            if not complete_tree(entry.observation) or (
                entry.after is not None and not complete_tree(entry.after)
            ):
                raise CoreError("MISSING_AX_TREE")
    resting = resting_text(entries)
    # Dropping an exploratory hover must never make a click newly adjacent to typing.
    prior = {id(current): previous for previous, current in pairwise(entries)}
    entries = compress(entries, parameters, prior=prior)
    if not entries:
        raise CoreError("EMPTY_TRACE")
    obs = entries[0].observation
    defaults = {}
    steps = []
    field_evidence = None
    last_drag = None
    for i, entry in enumerate(entries, 1):
        if entry.observation["bundle_id"] != obs["bundle_id"]:
            raise CoreError("CROSS_APP_SKILL")
        a = entry.action
        step = {
            k: a[k]
            for k in (
                "action",
                "label",
                "key",
                "modifiers",
                "dx",
                "dy",
                "postcondition_ax_contains",
                "wait_ms",
            )
            if a.get(k) is not None
        }
        # A Delete key that edited text where it was learned is rated as it was then (Codex).
        risk = risk_for(a | {"key": None}, entry.target.node) if deletes_text(a, entry.observation) else None
        # A scroll is never rated by the item under the pointer, as at replay (move_for).
        node = None if a["action"] == "scroll" else entry.target.node
        if i > 1 and prior.get(id(entry)) is not entries[i - 2]:
            field_evidence = None
        clicked = preceding_field(field_evidence, entry.observation, a)
        level = risk or risk_for(a, node, obs=entry.observation, clicked=clicked)
        field_evidence = SelectedField(field_evidence) if clicked and selects_all(a) else entry
        step.update(step_id=f"s{i}", risk_level=level)
        if i > 1:
            step["depends_on"] = [f"s{i - 1}"]
        if a["action"] == "drag":
            step.update(drag_signals(entry))
            step.update(drag_timing(a))
            drop = entry.target.drop.node
            endpoints = [drop, step.get("ax_selector"), step.get("to_ax_selector")]
            if any(risk_for(a, node) == "destructive" for node in endpoints):
                step["risk_level"] = "destructive"
        elif a["action"] == "hover":
            step.update(hover_signals(entry), duration_ms=hover_duration(a))
            if i < len(entries):
                following = entries[i].target
                if following.reveal_box or (following.drop and following.drop.reveal_box):
                    step["ax_selector"] = None  # Keep the point that exposed the control.
            # Hover selects nothing. The dependent step verifies its visual reveal.
            step.pop("postcondition_ax_contains", None)
            steps.append(step)
            continue
        elif entry.target.reveal_box:
            # The AX hit can be the whole canvas. Do not learn its center for a visual click.
            step.update(signals(entry))
        elif a["action"] in POINTER:
            step.update(signals(entry))
            if (
                entry.target.signal == "vlm"
                and entry.target.node
                and not (entry.recorded or {}).get("ax_selector")
                and not label_names(a.get("label"), entry.target.node)
            ):
                # full-haiku-30, Dock: the tree still showed the General pane when the model
                # clicked the auto-hide switch by position, so the step compiled to Storage.
                step["ax_selector"] = None
            area = (step["ax_selector"] or {}).get("role") in SCROLL_CONTAINERS | {"AXWebArea"}
            placed = step.get("relative_window_xy") or scroll_container(entry)
            if a["action"] == "scroll" and not area and placed:
                # A scroll's selector is the area it moves, not the button or row that was under
                # the pointer: replayed, that row may be gone or elsewhere (third Gemini review).
                step["ax_selector"] = None
            if not step["ax_selector"] and (box := scroll_container(entry)):
                step["ax_selector"] = selector_for(box, entry.observation)
            if (
                a["action"] == "click"
                and not step["ax_selector"]
                and (toggle := observed_toggle_after(entry))
            ):
                step["ax_selector"] = selector_for(toggle, entry.after)
            later = None if step["ax_selector"] else observed_control_after(entry)
            if later:
                step["ax_selector"] = selector_for(later, entry.after)
            if (
                a["action"] == "click"
                and not step["ax_selector"]
                and entry.after
                and i < len(entries)
                and entries[i].action["action"] == "type"
            ):
                # Chrome may publish the field after the click without publishing its focus flag.
                same_window = same_look(entry.observation, entry.after)
                label = (a.get("label") or "").casefold().removesuffix(" field").strip()
                web = any(n["role"] == "AXWebArea" for n in nodes(entry.after))
                fields = [
                    n
                    for n in visible_nodes(entry.after)
                    if n["role"] in TEXT_INPUTS
                    and (
                        n.get("focused")
                        or (label and label == (n.get("title") or n.get("description") or "").casefold())
                    )
                    and inside(n.get("frame"), entry.target.x, entry.target.y)
                    and (not web or any(p["role"] == "AXWebArea" for p in ancestors(n, entry.after)))
                ]
                if same_window and len(fields) == 1:
                    step["ax_selector"] = selector_for(fields[0], entry.after)
            if not step["ax_selector"] and (content := named_content(entry)):
                step["ax_selector"] = selector_for(content, entry.observation)
            if not step["ax_selector"] and (text := identified_text(entry)):
                step["ax_selector"] = selector_for(text, entry.observation) | {"value": text_of(text)}
            if not step["ax_selector"] and (control := coordinate_node(entry)):
                step["ax_selector"] = selector_for(control, entry.observation)
                if control["role"] == "AXStaticText":
                    selector = step["ax_selector"]
                    selector["value"] = control["value"]
                    selector["index"] = selector_candidates(selector, entry.observation).index(control)
                if risk_for(a, control) == "destructive":
                    step["risk_level"] = "destructive"
            if not any(step.get(k) is not None for k in ("relative_window_xy", "ax_selector")):
                raise CoreError("MISSING_RECORDED_TARGET")
        if context is not None:
            if a["action"] == "drag" and not entry.recorded and entry.after is not None:
                grip = entry.target.x, entry.target.y
                context.setdefault("drag_effects", {})[step["step_id"]] = measure_effect(
                    entry.observation, entry.after, grip
                )
            if a["action"] == "drag" and not entry.recorded:
                previous = entries[i - 2] if i > 1 else None
                learn_structure(
                    context, step, entry, previous, steps[-1]["step_id"] if previous else None,
                    prior_drag=steps[-2]["step_id"] if len(steps) >= 2 else None,
                    last_drag=last_drag,
                )
                last_drag = entry
            if (
                a["action"] in {"click", "double_click", "right_click", "drag"} and not entry.recorded
                and not step.get("ax_selector") and not entry.target.node and not entry.target.reveal_box
                and not (entry.target.drop and entry.target.drop.reveal_box)
                and step["step_id"] not in context.get("media_edges", {})
                and (proof := learn_item_point(entry.observation, (entry.target.x, entry.target.y)))
            ):
                # Round 28 (D3): a press on a timeline item (the edge proofs bind edge drags).
                # Round 29 (G4): its length identifies it only when an earlier drag of the skill
                # set an item's length (a trim); else it is the week's footage's own length.
                # Round 30 (Gemini r29 nit): a change of length, not a move (both ends one way).
                proof["sized"] = any(
                    resized(effect.get("changed", {}))
                    for key, effect in context.get("drag_effects", {}).items() if key != step["step_id"]
                )
                context.setdefault("item_points", {})[step["step_id"]] = proof
            learn_frame(context, step, entry)
            learn_row(context, step, entry)
        if a["action"] == "type":
            value = a.get("text")
            if value is None:
                raise CoreError("MISSING_TEXT")
            # The value is the parameter; a line break after it is the Return that commits it, kept
            # in the step (Codex: "00:00:04.000\n" made a parameter "text" that an explicit
            # position never reached, and a value bound from the prompt lost the Return).
            core = value.rstrip(LINE_BREAKS)
            tail = value[len(core) :] if core else ""
            # An exact match first. Only a step that ends in a Return matches a supplied value with
            # or without its own line break; the break stays in the step either way (Codex:
            # rebinding dropped the commit, and a stripped match added a Return never recorded).
            name = next((k for k, v in (parameters or {}).items() if v == value), None)
            if name is None and tail:
                strings = {k: v for k, v in (parameters or {}).items() if isinstance(v, str)}
                name = next((k for k, v in strings.items() if v.rstrip(LINE_BREAKS) == core), None)
            if name is None and (match := filename_parameter(core, parameters)):
                name, core = match
                tail = value[len(core):]
            if not core:
                step["text"] = value  # only line breaks: a key press, nothing to parameterize
            else:
                if name is None:
                    name = "text"
                    suffix = 1
                    while name in defaults or name in (parameters or {}):
                        suffix += 1
                        name = f"text_{suffix}"
                defaults[name] = core
                step["text"] = "{{" + name + "}}" + tail
        if a["action"] in POINTER and entry.after:
            evidence = postcondition_look(entry, resting)
            condition = step.get("postcondition_ax_contains")
            if condition and contains(entry.after, condition) and not contains(evidence, condition):
                step.pop("postcondition_ax_contains")
            entry = replace(entry, after=evidence)
        # A newly revealed *next target* is an observable postcondition of this click.
        if i < len(entries) and entry.after and not step.get("postcondition_ax_contains"):
            label = (entries[i].target.node or {}).get("title")
            if label and not contains(entry.observation, label) and contains(entry.after, label):
                step["postcondition_ax_contains"] = label
        if (
            a["action"] in POINTER
            and not step.get("ax_selector")
            and not step.get("postcondition_ax_contains")
            and (evidence := selection_evidence(entry))
        ):
            step["postcondition_ax_contains"] = evidence
        if i == len(entries) and entry.after and not step.get("postcondition_ax_contains"):
            new_status = [
                n["title"]
                for n in nodes(entry.after)
                if n["role"] == "AXStaticText"
                and n.get("title")
                and not contains(entry.observation, n["title"])
            ]
            if len(new_status) == 1 and not any(
                value and value in new_status[0] for value in defaults.values()
            ):
                step["postcondition_ax_contains"] = new_status[0]
        if a["action"] == "scroll":
            step["visual_anchor_phash"] = None
            step.pop("postcondition_ax_contains", None)
            if (step.get("ax_selector") or {}).get("role") not in SCROLL_CONTAINERS | {"AXWebArea"}:
                step["ax_selector"] = None
        steps.append(step)
    if context is not None:
        if source != "watch_once":
            learn_drag_links(context, steps, entries)
        for start, end in scroll_groups(steps):
            entry = entries[start]
            frame = entry.observation.get("window_frame") or {}
            target = entry.target
            context.setdefault("scroll_groups", {})[steps[start]["step_id"]] = dict(
                goal=steps[end]["step_id"],
                count=end - start,
                title=entry.observation.get("window_title"),
                size=[frame.get("w"), frame.get("h")],
                rows=row_region(entry.observation, target.x, target.y)
                if frame and target.x is not None
                else None,
            )
    now = int(time.time() * 1000)
    skill_id = re.sub("[^a-z0-9_]+", "_", task_id.lower()).strip("_") or "recording"
    document = dict(
        skill_id=skill_id,
        version=1,
        name=prompt,
        bundle_id=obs["bundle_id"],
        window_context=obs.get("window_title"),
        source=source,
        intent_triggers=[prompt],
        parameters=list(defaults),
        steps=steps,
        stats=dict(runs=0, heals=0, avg_ms=0),
        created_ts=now,
        updated_ts=now,
    )
    if origin := obs.get("page_origin"):
        document["page_origin"] = origin
    return Skill.model_validate(document).root, defaults


def contains(obs, label):
    return any(
        label.casefold() in str(n.get(k) or "").casefold()
        for n in (obs.get("ax_tree_json") or {}).get("nodes", [])
        for k in ("title", "description", "value")
    )


RECORDED_LABEL_MAX = 80
# Roles whose words are in their value, not their title (AXSelectorBuilder.valueIsLabelRoles).
WORDS_IN_VALUE = {"AXStaticText", "AXHeading"}
def recorded_control(selector):
    """The control a recorded part sits in (enclosing_control), from its selector's ancestors: the
    daemon keeps a part whose words its control's name does not cover."""
    roles = selector.get("ancestor_roles") or []
    titles = selector.get("ancestor_titles") or []
    return enclosing_control((role, titles[i] if i < len(titles) else None) for i, role in enumerate(roles))


def compile_recording(name, records, *, context=None):
    # The daemon records the control a click used, not the text or group that macOS hit-testing
    # returned in its place (RecordedTarget in the daemon).
    entries = []
    for item in sorted(records, key=lambda r: r["seq"]):
        node = named(item.get("ax_node"))
        if selector := item.get("ax_selector"):
            selector = named(selector)
            if node and not selector.get("title") and node.get("title"):
                selector = selector | {"title": node["title"]}
            item = item | {"ax_selector": selector}
        x, y = item.get("x"), item.get("y")
        if (x is None or y is None) and node and node.get("frame"):
            x, y = center(node["frame"])
        label = (node or {}).get("title") or (item.get("ax_selector") or {}).get("title")
        said = []
        clicked = item["action_type"] in CLICK_ACTIONS | {"right_click"}
        if item["action_type"] == "scroll":
            # A scroll moves its area, not the item under the pointer: never named by it (move_for).
            label = None
        elif clicked and (node or {}).get("role") in WORDS_IN_VALUE:
            # The words clicked (a System Settings sidebar item): the plan names the step by them,
            # and a click on "Delete account" waits for Space. Only clicks, and only text: a
            # field's value, or what was typed, can be private.
            value = node.get("value") or (item.get("ax_selector") or {}).get("value")
            words = " ".join(str(value or "").split())
            label = label or words[:RECORDED_LABEL_MAX] or None
            said.append(words)
        held = clicked and held_by_control(node)
        control = recorded_control(item.get("ax_selector") or {}) if held else None
        action = item | {"action": item["action_type"], "label": label or item["action_type"]}
        if (any(said) and risk_for({"action": "click", "label": " ".join(said)}) == "destructive") or (
            control_risk(control) == "destructive"
        ):
            # Judged on all of the words, not the shortened label, and on the control they sit in
            # by its own name and role ("Toggle Replace" keeps its exemption).
            action["risk_level"] = "destructive"
        target = Target(x, y, node)
        if action["action"] == "drag":
            dest = named(item.get("to_ax_node"))
            if item.get("to_ax_selector"):
                item = item | {"to_ax_selector": named(item["to_ax_selector"])}
            target.drop = Target(item.get("to_x"), item.get("to_y"), dest)
            name_at_drop = (dest or item.get("to_ax_selector") or {}).get("title")
            if name_at_drop:
                action["label"] += " to " + name_at_drop
        entries.append(Trace(action, item, target, recorded=item))
    return compile_trace(name, name, entries, source="watch_once", context=context)


def bind_text(step, values):
    if step["action"] != "type":
        return step

    template = step.get("text") or ""

    def substitute(match):
        if match[1] not in values:
            raise CoreError(f"MISSING_PARAMETER {match[1]}")
        value = values[match[1]]
        if isinstance(value, str) and template[match.end() : match.end() + 1] in tuple(LINE_BREAKS):
            # The step keeps the Return that commits the value: a value given with its own line
            # break does not press it twice.
            value = value.rstrip(LINE_BREAKS)
        return value

    return step | {"text": re.sub(r"\{\{([^{}]+)\}\}", substitute, template)}


def resized(changed):
    """Whether a drag's learned change (`measure_effect`) changed an item's length: one end
    moved, or both moved different ways. Both ends moved the same way is a move."""
    ends = [changed.get("item_left"), changed.get("item_right")]
    return any(e is not None for e in ends) and ends[0] != ends[1]


def label_bindings(context, values):
    """(learned, bound) text pairs for labels (round 28, D5): each string parameter, and for a path
    its file name and stem too ("ember.mp4", "ember"), whatever the bound value looks like (round
    29: "iris.mp4" alone still names the file). The learned value is the learning run's parameter
    (`learned_parameters`) or, for an older skill, its typed default. Every learned parameter this
    run leaves as learned, omits or binds to blank is an identity pair (round 30, Gemini r29: an
    omitted clip path renamed "ember.mp4" after the episode), so a shorter rebound value never
    rewrites inside a longer unchanged one ("weekly-ember" kept while "EMBER" becomes "IRIS").
    Several pairs can share one text in different case or meaning: a parameter's own pair comes
    before one derived from a path, and `bind_label` decides between them by the label's spelling.
    Longest first; none at all when nothing changes."""
    learned = context.get("learned_parameters", {}) | context.get("defaults", {})
    found = {}  # casefolded learned text -> {"direct": [(old, bound)], "derived": [...]}

    def add(old, bound, kind):
        if len(old) < 3 or not old.strip() or not bound.strip():
            return
        found.setdefault(old.casefold(), dict(direct=[], derived=[]))[kind].append((old, bound))

    for name, old in learned.items():
        if not isinstance(old, str):
            continue
        bound = values.get(name)
        old = old.rstrip(LINE_BREAKS)
        if not isinstance(bound, str) or not bound.strip():
            bound = old  # omitted or blank: this run leaves the learned value, so labels do too
        bound = bound.rstrip(LINE_BREAKS)
        if not old.strip():
            continue
        add(old, bound, "direct")
        if "/" in old:
            old, bound = old.rsplit("/", 1)[1], bound.rsplit("/", 1)[-1]
            add(old, bound, "derived")
            add(old.rsplit(".", 1)[0], bound.rsplit(".", 1)[0], "derived")
    pairs = []
    for entry in found.values():
        for pair in entry["direct"] + entry["derived"]:
            if not any(pair[0] == old and pair[1].casefold() == bound.casefold() for old, bound in pairs):
                pairs.append(pair)
    # Stable: a parameter's own pair stays ahead of a derived one of the same length.
    pairs.sort(key=lambda pair: -len(pair[0]))
    return pairs if any(a != b for a, b in pairs) else []


def label_boundary(text):
    """`text` as a whole word: a hyphen joins words ("weekly-ember" is one), a dot does not."""
    return rf"(?<![\w-])({re.escape(text)})(?![\w-])"


def label_risks(label):
    """The words of a label that a safety check reads: destructive words (`risk_for`), the
    field-replacement word and a consent acceptance."""
    words = [m[0].casefold() for pattern in (DESTRUCTIVE, FIELD_REPLACE) for m in pattern.finditer(label)]
    return sorted(words) + (["consent"] if CONSENT_ACCEPT.search(label) else [])


def bind_label(step, pairs):
    """The step's label with each learned value replaced by the bound one, as whole words
    (`label_boundary`). The bound value is kept verbatim where the label shows a learned value
    as it was learned ("MyClip.mp4" stays mixed case); another occurrence takes its case only
    when the bound value has one case ("EMBER" -> "UNDERTOW", "ember" -> "undertow"). A word that
    is the step's own target's AX name is never rewritten: the step still acts on that control
    ("Save" stays "Save" when a parameter learned as "Save" is bound to "Notes"; Gemini r28).
    Several pairs for one text (`label_bindings`) are one alternative: those spelled exactly as
    the label shows it decide, else all of them, and when they bind it two ways it stays as learned
    ("EMBER" is the episode's own spelling and "ember" the clip stem's: with the episode rebound
    and the clip kept, "Type EMBER" becomes "Type IRIS" and "ember" stays; round 30). A label
    whose safety words a binding would take away (a destructive word, the field-replacement word,
    a consent acceptance; `risk_for` reads the displayed label) keeps the learned label (round 30,
    Gemini r29)."""
    label = step.get("label")
    if not label or not pairs:
        return step
    names = [
        str(selector.get(k) or "")
        for selector in (step.get("ax_selector"), step.get("to_ax_selector")) if selector
        for k in ("title", "description")
    ]
    groups = {}
    for old, bound in pairs:
        groups.setdefault(old.casefold(), []).append((old, bound))
    keys = list(groups)
    pattern = re.compile("|".join(label_boundary(groups[k][0][0]) for k in keys), re.IGNORECASE)

    def substitute(match):
        group = groups[keys[match.lastindex - 1]]
        found = match[0]
        # The pairs spelled as the label is, else all of them; told two ways, the text stays.
        pool = [pair for pair in group if pair[0] == found] or group
        if len({bound.casefold() for _, bound in pool}) > 1:
            return found
        old, bound = pool[0]
        if old == bound or any(re.search(label_boundary(found), name, re.IGNORECASE) for name in names):
            return found
        if found == old or not (bound.isupper() or bound.islower()):
            return bound
        if found.isupper():
            return bound.upper()
        if found.islower():
            return bound.lower()
        if found[:1].isupper() and found[1:].islower():
            return bound[:1].upper() + bound[1:].lower()
        return bound

    bound = pattern.sub(substitute, label)
    if bound == label or not set(label_risks(label)) <= set(label_risks(bound)):
        return step
    return step | {"label": bound}


PUNCT = ".,;:!?"


def _tokens(text):
    raw = re.findall(r"\S+", text or "")
    return raw, [t.strip(PUNCT + "\"'").casefold() for t in raw]


def replay_bindings(trigger, defaults, prompt):
    """Prove the request keeps the fixed parts of this particular trigger.

    Similarity is useful for finding candidates. It cannot authorize a changed
    button, shortcut, track, destination, or order of operations. Reconstruct
    the request with only the substitutions the executor can actually make.
    """
    values = bind_parameters({"intent_triggers": [trigger]}, defaults, prompt)
    if values is None:
        return None

    def words(text):
        # Preserve symbols and decimal points, including standalone calculator keys.
        text = re.sub(r"(?<=\w)[.!?]$", "", text.strip().casefold())
        return text.removeprefix("please ").split()

    expected = words(trigger)
    if values != defaults:
        _, original = _tokens(trigger)
        edits = []
        for key, old in defaults.items():
            if values[key] == old:
                continue
            _, part = _tokens(str(old))
            spans = [i for i in range(len(original)) if part and original[i:i + len(part)] == part]
            if len(spans) != 1:
                return None
            edits.append((spans[0], spans[0] + len(part), str(values[key])))
        tokens, _ = _tokens(trigger)
        boundary = len(tokens)
        for start, end, value in sorted(edits, reverse=True):
            if end > boundary:
                return None
            tokens[start:end] = [value]
            boundary = start
        expected = words(" ".join(tokens))

    actual = words(prompt)
    # Permit an article after a toggle verb without dropping terms in control names.
    for tokens in (expected, actual):
        if tokens[:3] in (["turn", "on", "the"], ["turn", "off", "the"]):
            del tokens[2]
    return values if expected == actual else None


def bind_parameters(skill, defaults, prompt):
    """Parameter values for a new request, read by lining it up with the wording the skill was
    learned from. "named handiwork_reports" in the trigger and "named qp_folder" in the request
    bind folder=qp_folder. Returns None when a value cannot be placed, so the caller does the
    task with the model instead of replaying a wrong value."""
    if not defaults:
        return {}
    p_raw, p_norm = _tokens(prompt)
    for trigger in skill.get("intent_triggers") or []:
        t_raw, t_norm = _tokens(trigger)
        blocks = SequenceMatcher(None, t_norm, p_norm, autojunk=False).get_opcodes()
        values = {}
        for name, default in defaults.items():
            _, v_norm = _tokens(str(default))
            span = next(
                (
                    i
                    for i in range(len(t_norm) - len(v_norm) + 1)
                    if v_norm and t_norm[i : i + len(v_norm)] == v_norm
                ),
                None,
            )
            if span is None:
                # The value was never in the wording, so the request cannot change it.
                values[name] = default
                continue
            end = span + len(v_norm)
            pieces, ok = [], True
            for tag, i1, i2, j1, j2 in blocks:
                if tag == "insert" and i1 in (span, end):
                    ok = False  # a word added right at the value's edge may belong to it
                    break
                if i2 <= span:
                    continue
                if i1 >= end:
                    break
                if tag == "equal":
                    lo, hi = max(i1, span), min(i2, end)
                    pieces.append((j1 + lo - i1, j1 + hi - i1, True))
                elif span <= i1 and i2 <= end and (tag != "insert" or span < i1 < end):
                    pieces.append((j1, j2, False))
                elif tag == "insert":
                    continue  # a word added just outside the value is not part of it
                else:
                    ok = False  # a change straddles the value's edge: cannot place it
                    break
            if not ok or not pieces:
                break
            j_start, j_end = pieces[0][0], pieces[-1][1]
            if all(same for _, _, same in pieces) and p_raw[j_start:j_end] == t_raw[span:end]:
                values[name] = default
                continue
            if j_end <= j_start:
                break
            new_value = " ".join(p_raw[j_start:j_end])
            if str(default)[-1:] not in PUNCT:
                new_value = new_value.rstrip(PUNCT)
            values[name] = new_value.strip("\"'")
        else:
            return values
    return None
