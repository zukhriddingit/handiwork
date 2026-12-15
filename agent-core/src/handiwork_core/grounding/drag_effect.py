"""What a drag left behind (round 28, D4: no silent wrong edits).

Attempt 30's moved replay repaired a fade-handle drag with a press at the clip's corner. The
repair had the learned action type, so every heal check passed, but it trimmed the clip
(Total Duration 6.000 -> 4.900) and the run reported success. A drag's lasting effect is learned
from what the app reports and from the timeline item's measured ends, and every replayed or
repaired drag must repeat it: nothing learned as unchanged may change, and a learned change must
happen, in the learned direction.
"""

import json
import math
from dataclasses import dataclass

import numpy as np

from handiwork_core.grounding.drag_landing import first_line, multiline, readouts
from handiwork_core.grounding.gesture_structure import (
    ITEM_LOWER_PT,
    RING_BAND,
    center,
    covered_by,
    item_rulers,
    item_span,
    item_span_at,
    occluders,
    pulse_ring,
    replay_rulers,
)
from handiwork_core.grounding.hybrid_grounder import (
    complete_tree,
    decode_image,
    nodes,
    stable_identifier,
    visible_nodes,
    window,
)
from handiwork_core.grounding.ruled_item import borders
from handiwork_core.grounding.ruler import parse_label

TEXT_FIELDS = {"AXTextField", "AXTextArea", "AXComboBox"}
SLIDERS = {"AXSlider", "AXValueIndicator"}  # `setting_values` reads them too (Gemini r28)
ITEM_ENDS = ("item_left", "item_right")  # measured ends; item_duration is the tooltip's value
ITEM_TOLERANCE_PT = 1.5  # an item end this close is the same end (stroke jitter)
FIELD_FRAME_PT = 2  # an unnamed field this close to where it was is the same field
RULER_PT = 2  # a ruler this close (window-relative) to the learned one is the same ruler
ITEM_SEED_PT = 6  # the item is sought again this far inside each of its old ends
ITEM_ROW_PT = 8  # a grip this far off the learned row may hold another track's item
LOST_DEPTH_PT = 33  # where an item's old place is sampled below the grip (`item_span`'s strip)
LOST_SAMPLES = 2  # an item is lost only where at least this many uncovered samples show empty track
PLAYHEAD_PT = 1.5  # half the playhead's line (1 to 2 pt) plus its measured place's jitter
CLIP_STEP_PT = 2  # an item's sides are read this often between two rows (`one_clip`)
CLIP_INSET_PT = 8  # its body is read this far inside its ends, past the outline and rounded corners
CLIP_BODY_PT = 6  # and this often along it
CLIP_GAP = 24  # a body pixel this close to the empty track, or dark and grey, may be a gap between tracks
SEPARATOR = " · "  # readouts' rendering of a line break
NOOP_POINTER_PT = 14  # the hover-only fade ring (up to 18 pt across) and its halo around the pointer
NOOP_FAINT = 8  # a change this faint still counts: a fade's shade over dark footage (Gemini r28)
NOOP_STRONG = 24


@dataclass(frozen=True)
class Reading:
    """What one look reports that a drag can change (`effect_reading`)."""

    values: dict
    fields: tuple  # each unnamed text field's window-relative frame (x, y, w, h), in order
    tooltip: str | None  # the first line (the clip name) of the tooltip `item_duration` came from


def relative(box, frame):
    return box["x"] - frame["x"], box["y"] - frame["y"], box["w"], box["h"]


def effect_reading(obs):
    """The values the app reports that a drag can change, by a key that does not depend on the
    episode: each named or identified readout and field; each named or identified slider or value
    indicator (as `setting_values` reads them); each unnamed text field, by its order (Shotcut's
    Filters Duration field), with its window-relative frame; and the duration an item's multi-line
    tooltip shows ("ember.mp4 · 00:00:06.000"; its name changes every week), with that name. A
    one-line label that merely contains the separator (the pointer's ruler tooltip, "Track 1 ·
    00:00:05.400") is no app value (Gemini r28). A key that occurs twice is ambiguous and left
    out."""
    frame = obs.get("window_frame") or dict(x=0, y=0)
    lines = multiline(obs)
    values, seen, fields, names = {}, set(), [], {}

    def add(key, value):
        if key in seen:
            values.pop(key, None)
            return
        seen.add(key)
        values[key] = value

    for (role, label, identifier), value, box in readouts(obs):
        if label or identifier:
            add(f"{role}|{label}|{identifier or ''}", value)
        elif role in TEXT_FIELDS:
            fields.append(relative(box, frame))
            add(f"{role}|#{len(fields)}", value)
        elif role == "AXStaticText" and SEPARATOR in value and box in lines:
            tail = value.rsplit(SEPARATOR, 1)[1]
            parsed = parse_label(tail)
            if parsed and parsed.unit == "time":
                names["item_duration"] = first_line(value)
                add("item_duration", tail)
    for node in visible_nodes(obs):
        if node["role"] not in SLIDERS or node.get("value") is None or node.get("hidden"):
            continue
        label = str(node.get("title") or node.get("description") or "")[:100]
        identifier = stable_identifier(node.get("identifier"))
        if label or identifier:
            add(f"{node['role']}|{label}|{identifier or ''}", str(node["value"])[:100])
    return Reading(values, tuple(fields), names.get("item_duration") if "item_duration" in values else None)


def effect_values(obs):
    return effect_reading(obs).values


def same_fields(first, second):
    return len(first) == len(second) and all(
        max(abs(a - b) for a, b in zip(f, s, strict=True)) <= FIELD_FRAME_PT
        for f, s in zip(first, second, strict=True)
    )


def field_index(key):
    """The order of an unnamed text field's key ("AXTextField|#2" -> 2), or None. A named or
    identified field's key always holds two separators ("AXTextField|#channel|"), so a label that
    starts with "#" is never read as an order (Gemini r29: `int("channel|")` raised)."""
    role, _, rest = key.partition("|")
    if role in TEXT_FIELDS and "|" not in rest and rest.startswith("#") and rest[1:].isdigit():
        return int(rest[1:])
    return None


def comparable(old, new, learned_fields=None):
    """The keys both looks report that may be compared (Gemini r28: positional keys and a
    tooltip can name another widget or clip). An unnamed field by its order only when both looks
    show the same unnamed fields where they were, and where learning saw that one; the tooltip's
    duration only when both looks show the same clip's tooltip."""
    keys = old.values.keys() & new.values.keys()
    if not same_fields(old.fields, new.fields):
        keep = set()
    elif learned_fields is None:
        keep = set(range(1, len(new.fields) + 1))
    else:
        keep = {
            k for k, box in enumerate(learned_fields, 1)
            if k <= len(new.fields) and same_fields([tuple(box)], [new.fields[k - 1]])
        }
    for key in list(keys):
        if (index := field_index(key)) is not None and index not in keep:
            keys.discard(key)
    if old.tooltip is None or old.tooltip != new.tooltip:
        keys.discard("item_duration")
    return keys


def ruler_reference(frame, ruler, grip):
    """The learned time ruler an item's ends were measured on, window-relative where it moves
    with the window: what `replay_rulers` needs to reproject stale QML label frames on a moved
    window (round 29: `item_ends` never found the item there). Also the learned track row below
    it: a repair's grip can sit on the item's very top outline (attempt 30's moved s14 repair, 1.6 pt
    above the learned grip), where no item can be measured."""
    return dict(
        frame=dict(frame), cross=ruler.cross, origin=ruler.origin - frame["x"], scale=ruler.step,
        row=grip[1] - ruler.cross,
    )


def window_of(obs):
    frame = obs.get("window_frame")
    return frame if frame and frame["w"] and frame["h"] else None


def measured_point(obs, grip, reference):
    """Where the item is measured: at the grip, on the learned row when there is one (the row
    stays window-relative, as `locate_item_point` keeps it)."""
    if not reference or "row" not in reference:
        return grip
    frame = window(obs)
    return grip[0], frame["y"] + reference["cross"] - reference["frame"]["y"] + reference["row"]


def timeline_rulers(obs, image, reference=None):
    """The time rulers an item can be measured on: as detected, or with a learned reference,
    the one at the learned place, reprojected when the window moved and Qt left the labels'
    frames behind."""
    if not reference:
        yield from item_rulers(obs, image)
        return
    frame, old = window(obs), reference["frame"]
    for ruler in replay_rulers(obs, image, reference):
        if (
            ruler.axis == "x" and ruler.unit == "time" and ruler.playhead
            and abs(ruler.cross - frame["y"] - (reference["cross"] - old["y"])) <= RULER_PT
            and abs(ruler.origin - frame["x"] - reference["origin"]) <= RULER_PT
        ):
            yield ruler


def item_measure(obs, point, reference=None, *, image=None):
    """((left, right), ruler, empty) of the timeline item on the track row of `point` that holds
    it, ends in window points, `empty` the track colour beside it, or None when no single item does
    (`item_span`, sought again on the lower strip where the pointer's tooltip hides a corner)."""
    if not complete_tree(obs) or point is None:
        return None
    if image is None:
        image = decode_image(obs.get("window_b64"))
    if image is None:
        return None
    frame = window(obs)
    covered = occluders(obs, frame)
    found = []
    for ruler in timeline_rulers(obs, image, reference):
        if 12 <= point[1] - ruler.cross <= 140 and (span := item_span(image, frame, ruler, point, covered)):
            found.append((span[:2], ruler, span[3]))
    return found[0] if len(found) == 1 else None


def item_ends(obs, point, reference=None):
    """The left and right end, in window points, of the timeline item on the track row of
    `point` that holds it, or None when no single item does (`item_span`)."""
    measured = item_measure(obs, point, reference)
    return measured[0] if measured else None


def direction(old, new):
    first, second = parse_label(str(old)), parse_label(str(new))
    if first and second and first.unit == second.unit and first.frames is None and second.frames is None:
        return (second.value > first.value) - (second.value < first.value)
    try:
        a, b = float(old), float(new)  # a slider's bare number
    except (TypeError, ValueError):
        return 0  # changed, direction unknown
    return (b > a) - (b < a)


def same_ruler(first, second):
    return abs(first.cross - second.cross) <= RULER_PT and abs(first.origin - second.origin) <= RULER_PT


def item_absent(after, ends, at, ruler, reference, empty, image):
    """Whether the look after a drag proves the item measured at `ends` (window points) is no
    longer on the row of `at` (round 30, Gemini r29 block 1): one time ruler at the place of the
    one it was measured on, and the track at its old place, sampled below the grip as `item_span`
    samples, reads as the empty track beside it did, wherever no tooltip covers it (at least
    `LOST_SAMPLES` places, all of them empty). A hidden ruler or a covered corner is not measured,
    never lost; a darkened fade triangle over the item is no empty track. The playhead's line runs
    across every track: a sample it crosses is no evidence either way, like a covered one (v0.1.7:
    with the playhead at 3 s its line crossed the middle sample, read as an item there, and a
    deleted clip passed silently)."""
    frame = window(after)
    matching = [r for r in timeline_rulers(after, image, reference) if same_ruler(r, ruler)]
    if len(matching) != 1:
        return False
    head = matching[0].playhead.x - frame["x"] if matching[0].playhead else None
    sx, sy = image.width / frame["w"], image.height / frame["h"]
    covered = occluders(after, frame)
    depth = at[1] - frame["y"] + LOST_DEPTH_PT
    seen = 0
    for x in (ends[0] + ITEM_SEED_PT, (ends[0] + ends[1]) / 2, ends[1] - ITEM_SEED_PT):
        box = (x - 3, depth - 10, x + 3, depth + 10)
        if covered_by(covered, *box):
            continue
        if head is not None and box[0] - PLAYHEAD_PT < head < box[2] + PLAYHEAD_PT:
            continue
        px = [round(box[0] * sx), round(box[1] * sy), round(box[2] * sx), round(box[3] * sy)]
        if px[0] < 0 or px[1] < 0 or px[2] > image.width or px[3] > image.height or px[2] <= px[0]:
            continue
        patch = np.asarray(image.crop(px), dtype=np.int16)
        if (np.abs(patch - empty).max(axis=2) > 16).mean() > 0.05:
            return False
        seen += 1
    return seen >= LOST_SAMPLES


def item_after(before, after, measured, at, reference):
    """What became of the item `measured` on the look before (`item_measure`) on the look after,
    in the same window: ("moved", (left, right)) when one of the two seeds a little inside its old
    ends finds it again, ("lost", None) when the look proves its old place empty (`item_absent`),
    else None: not measured."""
    ends, ruler, empty = measured
    frame = window(before)
    if window(after) != frame or not complete_tree(after):
        return None
    # Both seeds and the empty-track test inspect the same RGB image. Keep it local to this look.
    image = decode_image(after.get("window_b64"))
    if image is None:
        return None
    for x in (ends[0] + ITEM_SEED_PT, ends[1] - ITEM_SEED_PT):
        if moved := item_measure(after, (frame["x"] + x, at[1]), reference, image=image):
            return "moved", moved[0]
    if item_absent(after, ends, at, ruler, reference, empty, image):
        return "lost", None
    return None


def one_clip(obs, image, ends, rows, empty, head):
    """Whether the look proves one continuous item between window heights `rows`, its ends at window
    x `ends` (v0.1.7, second pass: two clips with the same ends on two tracks read as one tall clip).
    Every `CLIP_STEP_PT` from one row to the other, each side the playhead and tooltips leave in view
    shows the item's outline there, and at least one side is in view; on every pixel row between them
    no more than half of the body, sampled `CLIP_BODY_PT` apart where the playhead and tooltips leave it
    in view (at least three places), reads as a gap between tracks: the empty track's colour, or a
    dark grey. Unreadable or ambiguous is no proof: two items."""
    frame = window(obs)
    sx, sy = image.width / frame["w"], image.height / frame["h"]
    top, bottom = sorted(rows)
    if top - 2 < 0 or (bottom + 2) * sy > image.height:
        return False
    pixels = np.asarray(image, dtype=np.int16)
    covered = occluders(obs, frame)
    clear = head is None
    sides = [p for p in ends if clear or abs(p - head) > 3]
    body = [
        x for x in np.arange(ends[0] + CLIP_INSET_PT, ends[1] - CLIP_INSET_PT, CLIP_BODY_PT)
        if clear or abs(x - head) > 3
    ]
    for y in np.arange(top, bottom + CLIP_STEP_PT / 2, CLIP_STEP_PT):
        found = borders(pixels[round((y - 1.5) * sy) : round((y + 1.5) * sy)]) / sx
        seen = [p for p in sides if not covered_by(covered, p - 2, y - 1.5, p + 2, y + 1.5)]
        if not seen or any(not any(abs(c - p) <= 2 for c in found) for p in seen):
            return False
    for row in range(round(top * sy), round(bottom * sy) + 1):
        y = row / sy
        columns = [round(x * sx) for x in body if not covered_by(covered, x - 1, y - 1, x + 1, y + 1)]
        if len(columns) < 3:
            return False
        values = pixels[row, columns]
        gap = (np.abs(values - empty).max(axis=1) <= CLIP_GAP) | (
            (np.ptp(values, axis=1) <= 10) & (values.max(axis=1) <= max(empty) + CLIP_GAP)
        )
        if gap.mean() > 0.5:
            return False
    return True


def one_item(first, second):
    """Whether two items measured on the look before (`item_measure`), each with what became of it on
    the look after (`item_after`), are one item as far as both looks show: the same ends before, and
    found again with the same ends, or both proved gone."""
    (ends, _, _), found = first
    (other, _, _), other_found = second
    if any(abs(a - b) > ITEM_TOLERANCE_PT for a, b in zip(ends, other, strict=True)):
        return False
    if not found or not other_found or found[0] != other_found[0]:
        return False
    return found[0] == "lost" or all(
        abs(a - b) <= ITEM_TOLERANCE_PT for a, b in zip(found[1], other_found[1], strict=True)
    )


def same_clip(before, row, grip):
    """Whether the item under an off-row grip is the learned row's own item, whose change that row
    already reports. `row` and `grip` are each (`item_measure` on the look before, `item_after`, the
    point). Both measured on one ruler, one item by both looks (`one_item`), and one continuous clip
    on the look before between the heights its two measures sampled (`one_clip`; 33 pt below each
    point, or the lower strip under a tooltip), never merely two items with the same ends on two
    tracks."""
    (measured, found, point), (other, outcome, gripped) = row, grip
    if not measured or not same_ruler(measured[1], other[1]):
        return False
    if not one_item((measured, found), (other, outcome)):
        return False
    image = decode_image(before.get("window_b64"))
    if image is None:
        return False
    frame = window(before)

    def sampled(ruler, at):
        upper = item_span_at(image, frame, ruler, at, 33, None)
        return at[1] - frame["y"] + (33 if upper else ITEM_LOWER_PT)

    head = measured[1].playhead.x - frame["x"] if measured[1].playhead else None
    rows = sampled(measured[1], point), sampled(other[1], gripped)
    return one_clip(before, image, measured[0], rows, measured[2], head)


def measure_effect(before, after, grip, learned=None):
    """What changed between the looks before and after a drag gripped at `grip` (global points):
    {"changed": {key: +1 | -1 | 0}, "unchanged": [key, ...], "after": {key: value}}. The item's ends
    are measured where the grip was, on both looks: sought again a little inside each old end, so
    a trim of either end, or a move, still finds it. An item measured before whose old place the
    look after proves empty is `item_lost` (moved off its row or removed); one neither found nor
    proved gone (a tooltip over its corner, a hidden ruler) is not measured (round 30). Learning
    (`learned` is None) also keeps the ruler the ends were measured on and the unnamed fields'
    frames; a replay passes what was learned, so a moved window is reprojected and fields are
    matched by place. A replay's grip off the learned row (`ITEM_ROW_PT`) may hold another track's
    item: that item is measured too, and any change of it is `grip_item_changed`, unless the look
    before proves it the learned row's own item, one continuous clip gripped lower down, and both
    looks agree (`same_clip`, v0.1.7): then the learned row already reports its change."""
    old, new = effect_reading(before), effect_reading(after)
    keys = comparable(old, new, learned.get("fields") if learned else None)
    changed, unchanged = {}, []
    for key in sorted(keys):
        if old.values[key] == new.values[key]:
            unchanged.append(key)
        else:
            changed[key] = direction(old.values[key], new.values[key])
    result = dict(changed=changed, unchanged=unchanged, after={k: new.values[k] for k in changed})
    reference = learned.get("ruler") if learned else None
    at = measured_point(before, grip, reference) if window_of(before) else grip
    measured = item_measure(before, at, reference)
    found = None
    if measured:
        ends, ruler, _ = measured
        if learned is None:
            result["ruler"] = ruler_reference(window(before), ruler, grip)
        found = item_after(before, after, measured, at, reference)
        if found and found[0] == "moved":
            moved = found[1]
            if learned is not None:
                result["item_after"] = list(moved)  # part of a replay's reading only
            for name, a, b in (("item_left", ends[0], moved[0]), ("item_right", ends[1], moved[1])):
                if abs(a - b) <= ITEM_TOLERANCE_PT:
                    unchanged.append(name)
                else:
                    changed[name] = (b > a) - (b < a)
        elif found:
            result["item_lost"] = True
    if reference and window_of(before) and abs(at[1] - grip[1]) > ITEM_ROW_PT:
        # Gemini r29 nit: the learned row alone would miss an edit of the item the grip holds.
        other = item_measure(before, grip, reference)
        if other:
            outcome = item_after(before, after, other, grip, reference)
            if outcome and (outcome[0] == "lost" or any(
                abs(a - b) > ITEM_TOLERANCE_PT for a, b in zip(other[0], outcome[1], strict=True)
            )) and not same_clip(before, (measured, found, at), (other, outcome, grip)):
                result["grip_item_changed"] = True
    if learned is None and same_fields(old.fields, new.fields) and old.fields:
        result["fields"] = [list(box) for box in old.fields]
    return result


def effect_mismatch(learned, before, after, grip):
    """Why this drag's effect is not the learned one, or None:
    - a value learned as unchanged that changed, or an item proved gone from its row
      (`item_lost`) when no such departure was observed during learning;
    - a learned change in the other direction;
    - a learned app-reported change that did not happen, unless the value already showed what
      learning left (a trim already at the playhead);
    - a learned change of the item's ends that did not happen, both looks having measured them,
      unless an app-reported learned change was already reached that way (round 29: a missed trim
      passed whenever no app value changed with it);
    - an item on another track, under a grip off the learned row, that changed or left
      (`grip_item_changed`), whatever learning measured of the item's ends (v0.1.7).
    A learned trim or move also requires a measurable end, with one legacy exception below.
    Occlusion is distinct from deletion."""
    return effect_verdict(learned, before, after, grip)[0]


def legacy_trim_report(learned, now):
    """Skills saved before ruler references cannot reproject stale labels in a moved window.
    For a one-ended trim only, accept independent evidence on the settled look: a unique,
    named duration readout must have changed to the exact time stored by learning."""
    changes = learned["changed"]
    if "ruler" in learned or sum(key in changes for key in ITEM_ENDS) != 1:
        return False
    reports = [
        key for key in changes
        if key.startswith("AXStaticText|") and key.split("|")[1].casefold() in {"duration", "total duration"}
    ]
    if len(reports) != 1:
        return False
    key = reports[0]
    expected = learned.get("after", {}).get(key)
    parsed = parse_label(expected) if isinstance(expected, str) else None
    delta = changes["item_right"] if "item_right" in changes else -changes["item_left"]
    return bool(
        parsed and parsed.unit == "time" and changes[key] == delta and delta in (-1, 1)
        and now["changed"].get(key) == changes[key] and now["after"].get(key) == expected
    )


def effect_verdict(learned, before, after, grip):
    """(`effect_mismatch`, reading): the reading is what this look measured, equal for two looks
    that measured the same effect (the check's own settling, `Run.effect_look`). A missing
    reading cannot establish early stability, even for an unchanged clip behind a tooltip."""
    now = measure_effect(before, after, grip, learned)
    reading = json.dumps(now, sort_keys=True)
    old = effect_values(before)
    for key in learned.get("unchanged", ()):
        if key in now["changed"]:
            found = dict(key=key, learned="unchanged", before=old.get(key), after=now["after"].get(key))
            return found, reading
        if key in ITEM_ENDS and (now.get("item_lost") or now.get("grip_item_changed")):
            return dict(key=key, learned="unchanged", before=old.get(key), after=None), reading
    done = learned.get("after", {})
    reached = any(
        key not in ITEM_ENDS and done.get(key) is not None and old.get(key) == done[key]
        for key in learned.get("changed", {})
    )
    missing_end = False
    for key, sign in learned.get("changed", {}).items():
        if key in ITEM_ENDS and (now.get("item_lost") or now.get("grip_item_changed")):
            # A change of the item's ends along its row was learned; it left the row (Gemini r29).
            return dict(key=key, learned=sign, before=None, after=None), reading
        if key in now["changed"]:
            if sign and now["changed"][key] and sign != now["changed"][key]:
                return dict(key=key, learned=sign, before=old.get(key), after=now["after"].get(key)), reading
        elif key in now["unchanged"]:
            if key in ITEM_ENDS:
                if not reached:
                    return dict(key=key, learned=sign, before=None, after=None), reading
            elif done.get(key) is None or old.get(key) != done[key]:
                return dict(key=key, learned=sign, before=old.get(key), after=old.get(key)), reading
        elif key in ITEM_ENDS:
            if not (
                complete_tree(before) and complete_tree(after)
                and window_of(before) and window_of(before) == window_of(after)
                and legacy_trim_report(learned, now)
            ):
                return dict(key=key, learned=sign, before=None, after="unmeasured"), None
            missing_end = True
    if now.get("grip_item_changed"):
        # Another track's item changed under the grip: no learned effect allows that (v0.1.7: with no
        # item ends learned, it passed).
        return dict(key="grip_item", learned="unchanged", before=None, after=None), reading
    # An obscured ruler during learning can leave both end lists empty. Only an
    # observed departure permits one on replay. A trim or occlusion alone never
    # sets item_lost, which requires positive evidence of empty track.
    if now.get("item_lost") and learned.get("item_lost") is not True:
        return dict(key="item_lost", learned=False, before=False, after=True), reading
    if missing_end or any(
        key in learned.get("unchanged", ()) and key not in now["unchanged"] for key in ITEM_ENDS
    ):
        return None, None
    return None, reading


def elements(obs):
    """Every element by its identity and state, but unnamed static text (a pointer's tooltip)."""
    return sorted(
        (n["role"], str(n.get("subrole") or ""), str(n.get("title") or ""), str(n.get("description") or ""),
         str(n.get("identifier") or ""), bool(n.get("enabled", True)), bool(n.get("selected")))
        for n in nodes(obs)
        if n["role"] != "AXStaticText" or n.get("title") or n.get("description") or n.get("identifier")
    )


def pointer_ring(obs, release):
    """The hover ring fitted under the pointer at `release` (a fade handle's, `RING_BAND` across,
    centred within its own radius of the release), or None."""
    image = decode_image(obs.get("window_b64"))
    ring = pulse_ring(image, window(obs), release) if image else None
    if not ring or not RING_BAND[0] - 0.5 <= ring["w"] <= RING_BAND[1] + 0.5:
        return None
    return ring if math.dist(center(ring), release) <= ring["w"] / 2 else None


def lasting_noop_drag(before, after, release, travel, grip=None):
    """A drag that left nothing behind (attempt 30 s24: a press at the clip's old corner, where the
    fade handle no longer was; the only change was the hover-only ring under the pointer at the
    release, and a transient tooltip). Every element, app value and field is the same, and every
    pixel is, but where the pointer rests: within `NOOP_POINTER_PT` of the release and of a hover
    ring fitted there (round 29, Gemini r28: changed pixels near the release are excused only
    when a ring explains them), counting changes down to `NOOP_FAINT` (a fade's shade over dark
    footage). The timeline item under the grip and under the release has the same ends in both
    looks. The grip must lie outside the pointer's region, so whatever it pressed is compared."""
    if travel <= NOOP_POINTER_PT or not complete_tree(before) or not complete_tree(after):
        return False
    if window(before) != window(after) or elements(before) != elements(after):
        return False
    # An item's tooltip comes and goes with the pointer: it is no lasting value.
    old, new = effect_values(before), effect_values(after)
    old.pop("item_duration", None)
    new.pop("item_duration", None)
    if old != new:
        return False
    first, second = decode_image(before.get("window_b64")), decode_image(after.get("window_b64"))
    if first is None or second is None or first.size != second.size:
        return False
    frame = window(before)
    a, b = (np.asarray(image.convert("RGB"), dtype=np.int16) for image in (first, second))
    difference = np.abs(a - b).max(axis=2)
    sx, sy = first.width / frame["w"], first.height / frame["h"]
    rows, cols = np.nonzero(difference > NOOP_FAINT)
    if len(rows):
        ring = pointer_ring(after, release)
        if not ring:
            return False
        middle = center(ring)
        x, y = cols / sx + frame["x"], rows / sy + frame["y"]
        strong = difference[rows, cols] > NOOP_STRONG
        # Every change around the ring; the clear ones under the pointer too (attempt 30 s24:
        # changes over 8 reach 12.1 pt from the ring's centre, those over 24 13.1 pt from the
        # release).
        if not (np.hypot(x - middle[0], y - middle[1]) <= NOOP_POINTER_PT).all() or not (
            np.hypot(x[strong] - release[0], y[strong] - release[1]) <= NOOP_POINTER_PT
        ).all():
            return False
    points = [release] + ([grip] if grip else [])
    return all(item_ends(before, point) == item_ends(after, point) for point in points)
