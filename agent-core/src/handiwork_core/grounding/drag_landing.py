"""Evidence from the two unmarked window captures around a successful drag."""

import math
import re
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
from PIL import ImageChops

from handiwork_core.grounding.hybrid_grounder import (
    complete_tree,
    decode_image,
    drag_hit,
    fractions,
    holds_point,
    label_text,
    nodes,
    parent_chain,
    stable_identifier,
    visible_nodes,
)
from handiwork_core.grounding.ruled_item import Placement, border_centers, borders, measure_item, read_value
from handiwork_core.grounding.ruler import Ruler, detect_rulers, nearby_rulers

BAND_HALF_WIDTH_PT = 24
DROP_ZONE_GAP_PT = 48  # Allow a gutter between a drop zone and the first item below it.
PAST_DROP_PT = 24
SHORTFALL_TOLERANCE_PT = 6
CORRECTION_RADIUS_PT = 10
MIN_CHANNEL_CHANGE = 24  # Ignore small differences from JPEG compression.
MAX_LINE_WIDTH_PT = 3
LINE_LENGTH_PT = 2 * BAND_HALF_WIDTH_PT
# Hover candidates occupy -1 through -8. A held proposal gets a fresh one-turn ID.
EDGE_ID = -9
HELD_EDGE_ID = -10


def image_xy(frame, point):
    """The same full-window fractions the planner supplies for x and y."""
    x, y = fractions(frame, *point)
    return f"({x:.5f}, {y:.5f})"


def long_runs(mask, limit):
    """Retain horizontal runs strictly longer than limit, including runs touching either border."""
    rows, edges = np.nonzero(np.diff(mask, axis=1, prepend=False, append=False))
    starts, ends = edges[::2], edges[1::2]
    keep = ends - starts > limit
    result = np.zeros_like(mask)
    for row, start, end in zip(rows[::2][keep], starts[keep], ends[keep], strict=True):
        result[row, start:end] = True
    return result


def change_mask(before, after, sx, sy):
    """Suppress straight guides in either direction before grouping or projecting changes."""
    delta = ImageChops.difference(before, after)
    mask = np.any(np.asarray(delta) >= MIN_CHANNEL_CHANGE, axis=2)
    clean = mask.copy()
    for source, dest, along, across in ((mask, clean, sx, sy), (mask.T, clean.T, sy, sx)):
        length = LINE_LENGTH_PT * along
        runs = long_runs(source, length)
        if not runs.any():
            continue
        # Measure thickness among long runs only. A small handle touching a guide
        # doesn't thicken it. Recheck length to preserve the tip of a tapered fill.
        thin = runs & ~long_runs(runs.T, MAX_LINE_WIDTH_PT * across).T
        dest[long_runs(thin, length)] = False
        # Hover glow can widen a fixed rule. Suppress a wider stripe only
        # beside persistent transitions on both sides of a thin line.
        stripes = runs & ~long_runs(runs.T, 2 * MAX_LINE_WIDTH_PT * across).T
        stripes = long_runs(stripes, length)
        if (stripes & ~thin).any():
            remove_highlights(dest, stripes, before, after, 0 if source is mask else 1, length, across)
    return clean


def remove_highlights(mask, stripes, before, after, axis, length, scale):
    def transitions(image):
        pixels = np.asarray(image, dtype=np.int16)
        edge = np.abs(np.diff(pixels, axis=axis)).max(axis=2) >= MIN_CHANNEL_CHANGE
        return edge.sum(axis=1 - axis) >= length

    fixed = np.flatnonzero(transitions(before) & transitions(after))
    pad = math.ceil(2 * MAX_LINE_WIDTH_PT * scale)
    for i, j in pairwise(fixed):
        if j - i <= MAX_LINE_WIDTH_PT * scale:
            nearby = slice(max(0, i - pad), j + pad + 1)
            # Include a one-pixel compression fringe along the stripe.
            block = stripes[nearby]
            region = mask[nearby]
            region &= ~block
            region[1:] &= ~block[:-1]
            region[:-1] &= ~block[1:]


def grip_inset(along, across, sx, sy):
    """How far the grip was inside the trailing boundary, measured along the drag axis."""
    # Only trust a continuous change extending back from the grip. A distant patch
    # behind the press, a subpixel fringe or a fill spanning the search limit isn't an end.
    behind = -along[(along <= 0) & (np.abs(across) <= BAND_HALF_WIDTH_PT / 2)]
    width = max(1.0, 1 / sx, 1 / sy)
    bins = math.ceil(BAND_HALF_WIDTH_PT / width)
    support = np.bincount((behind / width).astype(int), minlength=bins)
    gaps = np.flatnonzero(support[:bins] < 2)
    if not gaps.size or gaps[0] < 2:
        return None
    return float(behind[behind < gaps[0] * width].max())


def uncovered(box, frame, sx, sy, occluders):
    """Pixels of the search crop still visible outside newly drawn static text."""
    left, top, right, bottom = box
    valid = np.ones((bottom - top, right - left), dtype=bool)
    for rect in occluders:
        x = (rect["x"] - frame["x"]) * sx - left
        y = (rect["y"] - frame["y"]) * sy - top
        x1, y1 = math.ceil(x + rect["w"] * sx), math.ceil(y + rect["h"] * sy)
        if x1 > 0 and y1 > 0:
            valid[max(0, int(y)):y1, max(0, int(x)):x1] = False
    return valid


def change_extents(before, after, frame, grip, ux, uy, length, occluders=()):
    """Return (edge distance, inset) in points, or None for a clipped projection."""
    sx, sy = before.width / frame["w"], before.height / frame["h"]
    x, y = grip.x - frame["x"], grip.y - frame["y"]
    reach = length + PAST_DROP_PT
    end_x, end_y = x + reach * ux, y + reach * uy
    # Look beyond the band to recognize lines crossing it, then project only pixels inside.
    pad = LINE_LENGTH_PT + BAND_HALF_WIDTH_PT
    left = max(0, math.floor((min(x, end_x) - pad) * sx))
    top = max(0, math.floor((min(y, end_y) - pad) * sy))
    right = min(before.width, math.ceil((max(x, end_x) + pad) * sx))
    bottom = min(before.height, math.ceil((max(y, end_y) + pad) * sy))
    box = left, top, right, bottom
    mask = change_mask(before.crop(box), after.crop(box), sx, sy)
    rows, cols = np.nonzero(mask & uncovered(box, frame, sx, sy, occluders))
    dx, dy = (cols + left + 0.5) / sx - x, (rows + top + 0.5) / sy - y
    along = dx * ux + dy * uy
    across = dy * ux - dx * uy
    inside = (along >= 0) & (along <= reach) & (np.abs(across) <= BAND_HALF_WIDTH_PT)
    if not inside.any():
        return None, None
    distance = float(along[inside].max())
    # A projection truncated within one pixel of the search bound has no observed end.
    if reach - distance <= abs(ux) / sx + abs(uy) / sy:
        return None
    return distance, grip_inset(along, across, sx, sy)


def content_side(pixels, origin, radius, press):
    """Prefer the textured flank over a uniform gutter. Break ties with the original grip."""
    def texture(strip):
        return float(strip.std(axis=0).mean())

    left = texture(pixels[:, origin - radius:origin - radius // 2])
    right = texture(pixels[:, origin + radius // 2:origin + radius])
    if abs(left - right) > 3:
        return -1 if left > right else 1
    return 1 if press > origin else -1


def tracked_boundary(start, end, frame, grip, ux, uy, length, occluders, *, snap=None):
    """Match an axis-aligned resize edge, including both flanks of its border.

    A long straight edge must straddle the grip. Small handles, diagonals and
    textured interiors instead use the change projection. Work in image pixels
    until projecting the matching boundary back into window points.
    """
    if min(abs(ux), abs(uy)) > 0.1:
        return None
    vertical = abs(uy) > abs(ux)
    axis, cross, size, height = ("y", "x", "h", "w") if vertical else ("x", "y", "w", "h")
    width_px, height_px = start.size[::-1] if vertical else start.size
    sx, sy = width_px / frame[size], height_px / frame[height]
    x = (getattr(grip, axis) - frame[axis]) * sx
    y = (getattr(grip, cross) - frame[cross]) * sy
    direction = uy if vertical else ux
    reach = length + PAST_DROP_PT
    limit = x + direction * reach * sx
    half, radius = round(20 * sy), max(3, round(6 * sx))
    pad = radius + math.ceil(4 * sx)
    left, right = max(0, int(min(x, limit)) - pad), min(width_px, math.ceil(max(x, limit)) + pad)
    top, bottom = round(y) - half, round(y) + half
    if half < 4 or top < 0 or bottom > height_px:
        return None
    box = (top, left, bottom, right) if vertical else (left, top, right, bottom)

    def strip(image):
        pixels = np.asarray(image.crop(box), dtype=np.int16)
        return pixels.swapaxes(0, 1) if vertical else pixels

    old, new = strip(start), strip(end)
    if vertical:
        valid = uncovered(box, frame, sy, sx, occluders).T
    else:
        valid = uncovered(box, frame, sx, sy, occluders)

    # A changed flank can improve the template score beside a stationary guide.
    # Require both a disappearing and a new transition unless the app
    # independently corroborates a snap onto an existing line.
    original, current = borders(old), borders(new)
    candidates = np.setdiff1d(current, original)
    if snap is not None:
        # A guide may completely cover a new border. Verify the old edge
        # vanished and the guide itself is present on both sides of the drag.
        expected = (snap - frame[axis]) * sx - left
        common = np.intersect1d(original, current)
        guides = [p for p in border_centers(common, sx) if abs(p - expected) <= 3 * sx]
        source = [p for p in border_centers(original, sx) if abs(p + left - x) <= 4 * sx]
        if len(source) == len(guides) == 1 and not np.any(abs(current - source[0]) <= 2 * sx):
            line = guides[0]
            travel = (line - source[0]) / (sx * direction)
            # A tooltip may cover most of the old edge. Verify its
            # disappearance on the exposed rows, not on the tooltip itself.
            exposed = valid[:, round(source[0])]
            if (
                2 < travel < reach and valid[:, round(line)].mean() >= 0.6
                and exposed.sum() >= max(4, round(4 * sy))
                and not np.any(abs(borders(new[exposed]) - source[0]) <= 2 * sx)
            ):
                return (line + left - x) / (sx * direction), travel, 0
    best = None
    for origin in np.setdiff1d(original, current):
        if abs(origin + left - x) > 4 * sx or not radius <= origin <= old.shape[1] - radius:
            continue
        template = old[:, origin - radius:origin + radius]
        if np.abs(template - new[:, origin - radius:origin + radius]).mean() <= 3:
            continue  # The original boundary is still there.
        for col in candidates:
            distance = float((col - origin) / (sx * direction))
            edge = float((col + left - x) / (sx * direction))
            if not (2 < distance and 0 < edge < reach - 1 / sx and radius <= col <= new.shape[1] - radius):
                continue
            span = slice(col - radius, col + radius)
            rows = valid[:, span].all(axis=1)
            if rows.mean() < 0.6:
                continue
            match = new[rows, span]
            error = np.abs(match - template[rows]).mean()
            prior = np.abs(old[rows, span] - template[rows]).mean()
            if error <= 18 and prior > error + 3 and (best is None or error < best[0]):
                best = error, origin, col
    if not best:
        return None
    _, origin, col = best

    def stroke(columns, matched):
        centers = border_centers(columns, sx)
        closest = min(centers, key=lambda p: abs(p - matched), default=matched)
        return float(closest if abs(closest - matched) <= 2 * sx else matched)

    old_edge, new_edge = stroke(original, origin), stroke(current, col)
    side = content_side(old, origin, radius, x - left)
    return (new_edge + left - x) / (sx * direction), (new_edge - old_edge) / (sx * direction), side


def same_capture_geometry(before, after):
    return all(
        before.get(key) == after.get(key)
        for key in ("bundle_id", "window_number", "window_frame", "window_image_size")
    )


def comparable_images(before, after, *points):
    """Only compare unmarked captures of the same window, with all endpoints inside it."""
    frame, size = before.get("window_frame"), before.get("window_image_size")
    if not frame or not size or not same_capture_geometry(before, after):
        return None
    # A cross-window drop may be valid, but these images cannot show its landing.
    for point in points:
        if point is None or point.x is None or point.y is None:
            return None
        if not (0 <= point.x - frame["x"] < frame["w"] and 0 <= point.y - frame["y"] < frame["h"]):
            return None
    start, end = decode_image(before.get("window_b64")), decode_image(after.get("window_b64"))
    if start is None or end is None or start.size != end.size or start.size != (size["w"], size["h"]):
        return None
    return start, end, frame


@dataclass(frozen=True)
class Landing:
    frame: dict
    grip: tuple[float, float]
    release: tuple[float, float]
    length_pt: float
    edge: tuple[float, float] | None = None
    shortfall_pt: float | None = None
    estimated_grip: tuple[float, float] | None = None
    held: bool = False
    correction: bool = False
    ruler: Ruler | None = None
    app_report: str = ""
    visible_edge: bool = False
    readbacks: tuple = ()
    unchanged: bool = False
    retry_advice: str = ""
    item: Placement | None = None
    inside_grip: tuple[float, float] | None = None
    guide: bool = False
    # What the learner dragged when it gripped a hover-revealed mark, in its own words ("the fade
    # handle", `dragged_subject`). The notes then name it and never say "edge": attempt 28's
    # learner read "landed edge" after a fade-handle drag as the clip's trimmed end and re-trimmed.
    dragged: str = ""

    @property
    def named(self):
        """Notes name the dragged mark (not an edge): a hidden handle gripped from a hover."""
        return bool(self.dragged) and not self.visible_edge and not self.item

    @property
    def moved(self):
        """The sentence subject for what moved: the named mark, else the edge (Gemini r26)."""
        return f"{self.dragged[0].upper()}{self.dragged[1:]}" if self.named else "The edge"

    @property
    def landed_label(self):
        return f"where {self.dragged} landed" if self.named else "landed edge"

    @property
    def snapped(self):
        head = self.ruler and self.ruler.playhead
        # A tracked border can be on the outer flank of a two-point line.
        tolerance = 3 if self.visible_edge else 2
        return self.guide or bool(
            head and self.edge and not self.unchanged and not self.item
            and abs(self.edge[0] - head.x) <= tolerance
        )

    @property
    def snap_target(self):
        head = self.ruler and self.ruler.playhead
        return head if self.visible_edge and head and abs(self.release[0] - head.x) <= 4 else None

    @property
    def within_tolerance(self):
        if self.item and self.item.target is None:
            return True  # Cross-panel drop or a stationary body already at the start.
        return self.shortfall_pt is not None and self.shortfall_pt <= SHORTFALL_TOLERANCE_PT

    def ruler_note(self):
        if not self.ruler or self.unchanged or self.item:
            return ""
        points = (
            ("release", self.release),
            (self.landed_label, self.edge),
            ("estimated grip", self.estimated_grip),
        )
        if self.snapped:
            points = points[:1]  # The exact position field already gives the landing.
        readings = [f"{label} ≈ {self.ruler.reading(point)}" for label, point in points if point]
        note = f"On the {self.ruler.axis} ruler, " + ", ".join(readings) + "."
        if self.estimated_grip and self.ruler.unit == "time" and not self.snapped:
            # A grip may sit inside the object, offset from its declared end time.
            i = 0 if self.ruler.axis == "x" else 1
            span = abs((self.estimated_grip[i] - self.grip[i]) / self.ruler.step)
            note += f" Estimated grip travel this drag ≈ {span:.2f} s."
        return note

    def near_grip(self, target):
        return self.estimated_grip is not None and (
            math.dist(self.estimated_grip, (target.x, target.y)) <= CORRECTION_RADIUS_PT
        )

    def near_landing(self, target):
        return self.near_grip(target) or (
            self.edge is not None and math.dist(self.edge, (target.x, target.y)) <= CORRECTION_RADIUS_PT
        )

    @property
    def needs_correction(self):
        return self.edge is not None and not self.correction and not self.within_tolerance

    @property
    def offers_mark(self):
        return self.needs_correction and not self.visible_edge and not self.item

    @property
    def edge_id(self):
        return HELD_EDGE_ID if self.held else EDGE_ID

    @property
    def mark_point(self):
        return self.estimated_grip or self.edge

    @property
    def suggested_release(self):
        """Aim one more observed loss beyond the original release, along both axes."""
        if self.unchanged or self.within_tolerance or not self.estimated_grip:
            return None
        if self.inside_grip and not holds_point(self.frame, *self.inside_grip):
            return None
        if self.correction and not self.visible_edge and not self.item:
            return None
        x, y = self.release
        gx, gy = self.estimated_grip
        # Re-grip at the advised point, then travel the remaining distance
        # plus the signed motion ignored on the preceding drag.
        hx, hy = self.inside_grip or self.estimated_grip
        dx, dy = x - gx, y - gy
        remaining_x, remaining_y = dx, dy
        if self.snap_target:
            remaining_x = self.snap_target.x - self.edge[0]
        if self.item:
            remaining = self.item.target - self.item.leading
            remaining_x, remaining_y = (remaining, 0) if self.ruler.axis == "x" else (0, remaining)
        point = hx + remaining_x + dx, hy + remaining_y + dy
        if all(0 <= v < 1 for v in fractions(self.frame, *point)):
            return point
        return None  # Clamping would promise a correction the pointer cannot make.

    def release_advice(self):
        if point := self.suggested_release:
            if self.item:
                return (
                    f"To put it at {self.item.reading(self.item.target)}, "
                    f"grip the body again at {image_xy(self.frame, self.estimated_grip)} "
                    f"and release at about {image_xy(self.frame, point)}."
                )
            if self.visible_edge:
                advice = (
                    f"Grip just inside the visible edge at {image_xy(self.frame, self.inside_grip)} "
                    f"and release at about {image_xy(self.frame, point)}"
                )
                if head := self.snap_target:
                    advice += f", past the playhead at {head.seconds:.3f} s to allow for ignored motion"
                return advice + "."
            return (
                "To land it at your intended release, grip the revealed handle and release at about "
                f"{image_xy(self.frame, point)}."
            )
        return ""

    def edge_description(self):
        if self.visible_edge:
            return f"Visible edge near {image_xy(self.frame, self.edge)}"
        if self.named:
            if self.estimated_grip:
                return (
                    f"It landed near {image_xy(self.frame, self.edge)}. "
                    f"[{self.edge_id}] {self.dragged[0].upper()}{self.dragged[1:]} is most likely near "
                    f"{image_xy(self.frame, self.estimated_grip)}. Hover here to reveal it, "
                    "then grip the revealed mark"
                )
            return (
                f"[{self.edge_id}] {self.dragged[0].upper()}{self.dragged[1:]} landed near "
                f"{image_xy(self.frame, self.edge)}. Hover here to reveal it again, "
                "then grip the revealed mark"
            )
        if self.estimated_grip:
            return (
                f"Landed edge near {image_xy(self.frame, self.edge)}. "
                f"[{self.edge_id}] The dragged handle is most likely near "
                f"{image_xy(self.frame, self.estimated_grip)}. Hover here to reveal it, "
                "then grip the revealed mark"
            )
        return (
            f"[{self.edge_id}] landed edge near {image_xy(self.frame, self.edge)}. "
            "Hover here to reveal a hidden handle, then grip the revealed mark instead of the edge"
        )

    def describe(self):
        note = f"{self.position_note()} {self.ruler_note()}".rstrip()
        if self.app_report and self.ruler and not self.snapped and not self.unchanged:
            note += " Prefer an explicit app value over the ruler estimate for the same quantity."
        return f"{note}\n{self.app_report}" if self.app_report else note

    def position_note(self):
        release = (
            f"Last drag released at {image_xy(self.frame, self.release)} "
            f"from {image_xy(self.frame, self.grip)} (full-window x,y fractions)."
        )
        if self.item:
            note = f"{release} {self.item.describe()}"
            if not self.within_tolerance:
                note += f" It fell {self.shortfall_pt:.1f} pt short. {self.release_advice()}"
            return note.rstrip()
        if self.unchanged:
            retry = self.retry_advice or f"{self.edge_description()}."
            if self.named:
                return f"{release} Your drag of {self.dragged} did not move it. {retry}"
            return f"{release} The edge did not move. {retry}"
        if self.edge is None:
            if self.app_report:
                return f"{release} Could not locate {self.dragged if self.named else 'the edge'}."
            return f"{release} Nothing visible changed along the drag."
        if self.snapped:
            head = self.ruler.playhead
            if not head or abs(self.edge[0] - head.x) > 3:
                return f"{release} {self.moved} snapped to the guide at {self.ruler.reading(self.edge)}."
            minutes, ms = divmod(round(head.seconds * 1000), 60000)
            hours, minutes = divmod(minutes, 60)
            at = f"{hours:02}:{minutes:02}:{ms / 1000:06.3f}"
            return f"{release} {self.moved} snapped to the playhead at {at}."
        if self.within_tolerance:
            if self.named:
                where = image_xy(self.frame, self.edge)
                return f"{release} Your drag of {self.dragged} landed near {where}."
            return f"{release} The edge landed near {image_xy(self.frame, self.edge)}."
        if self.visible_edge:
            note = f"{release} The drag stopped short. {self.edge_description()}."
            return f"{note} {self.release_advice()}".rstrip()
        if self.correction:
            if self.named:
                where = image_xy(self.frame, self.edge)
                return f"{release} Your corrected drag of {self.dragged} landed near {where}."
            return f"{release} The corrected edge landed near {image_xy(self.frame, self.edge)}."
        stopped = f"Your drag of {self.dragged} stopped short." if self.named else "The drag stopped short."
        note = f"{release} {stopped} {self.edge_description()}. {self.ignored_motion()}"
        return f"{note} {self.release_advice()}".rstrip()

    def ignored_motion(self):
        reference = "estimated grip" if self.estimated_grip else (self.landed_label if self.named else "edge")
        dx = (self.release[0] - self.mark_point[0]) / self.frame["w"]
        dy = (self.release[1] - self.mark_point[1]) / self.frame["h"]
        return f"Estimated motion ignored from {reference} to release, dx={dx:.5f}, dy={dy:.5f}."


# What a learner's drag label names as the dragged thing. Its leading verbs ("Grip", "Drag",
# "Press and hold") and articles are skipped, and the phrase ends where the label goes on to say
# whose it is, where it is or where it goes ("of the clip", "to the playhead", "and drag it").
DRAG_VERBS = (
    r"press\s+and\s+hold|click\s+and\s+drag|re-?drag|re-?grip|drag|grip|grab|move|pull|press|hold|nudge"
    r"|slide|push|shift|trim|correct|take|reposition|drop|bring"
)
LEADING_VERBS = re.compile(rf"^(?:(?:{DRAG_VERBS})\b[\s,]*(?:(?:and|then)\s+)?)+", re.I)
ARTICLES = re.compile(r"^(?:(?:the|a|an|this|that|its|their)\s+)+", re.I)
SUBJECT_END = re.compile(
    r"[(\[,;:—–]|\s-\s|(?<![\w-])(?:of|on|in|at|from|to|toward|towards|into|onto|past|near|until|by|with"
    r"|where|which|that|using|inside|within|along|across|over|under|and|so|for|then|back|about|just|via"
    # Places and directions (Gemini r27): "off the right edge", "behind the playhead", "leftward".
    r"|off|above|below|beside|between|beyond|behind|before|after|around|through|away|out"
    r"|leftward|rightward|upward|downward)(?![\w-])",
    re.I,
)
DRAGGED_NOUNS = {
    "handle", "ring", "marker", "knob", "grip", "thumb", "node", "edge", "end", "clip", "thumbnail",
    "slider", "keyframe", "point", "playhead", "bar", "item",
}
# Words that say which one, kept before the noun ("fade handle", "right trim edge"). Colours,
# corners and "revealed" are not.
DRAGGED_QUALIFIERS = {
    "fade", "fade-in", "fade-out", "trim", "volume", "gain", "opacity", "keyframe", "crop", "resize",
    "right", "left", "top", "bottom", "start", "end", "leading", "trailing", "trimmed", "in-point",
    "out-point",
}
DRAGGED_FALLBACK = "the handle you dragged"


def dragged_subject(label):
    """What a drag of a hover-revealed mark moved, in the learner's own words: the noun phrase its
    label drags ("the fade handle", "the right trim edge", "the clip"), else "the handle you
    dragged". Never a verb (attempt 29: "Grip the revealed ... fade handle" read "the grip"), never
    the destination ("... to the playhead marker", Gemini r26), never the mark's number: negative
    marks expire with the answer that used them, and the next hover numbers its own from [-1]."""
    text = re.sub(r"\bfade[\s-]+(in|out)\b", r"fade-\1", " ".join((label or "").split()), flags=re.I)
    text = ARTICLES.sub("", LEADING_VERBS.sub("", text.strip()))
    end = SUBJECT_END.search(text)
    words = [w.strip(".!?\"'").casefold() for w in (text[: end.start()] if end else text).split()]
    # "left 1 point" is a distance, not the dragged point (Gemini r27).
    heads = [
        i for i, w in enumerate(words)
        if w in DRAGGED_NOUNS and not (w == "point" and i and re.fullmatch(r"[\d.,]+", words[i - 1]))
    ]
    if not heads:
        return DRAGGED_FALLBACK
    i = heads[-1]
    phrase = [words[i]]
    while i > 0 and len(phrase) < 3 and words[i - 1] in DRAGGED_QUALIFIERS:
        i -= 1
        phrase.insert(0, words[i])
    if phrase == ["grip"]:
        return DRAGGED_FALLBACK  # a bare "grip" is the verb's noun, not which handle
    return "the " + " ".join(phrase)


def matching_element(source, before, after):
    """Match a unique control across rebuilt trees, never by AX index or screen order."""
    identifier = stable_identifier(source.get("identifier"))
    name = label_text(source).casefold()
    for key, read in (
        (identifier, lambda n: n.get("identifier")),
        (name, lambda n: label_text(n).casefold()),
    ):
        if not key:
            continue
        old, new = (
            [n for n in tree if n["role"] == source["role"] and read(n) == key]
            for tree in (before, after)
        )
        if len(old) == len(new) == 1:
            return new[0]
    return None


def near_zone(frame, zone):
    """A snapped item can sit just outside the target, e.g. in the next row."""
    def gap(axis, size):
        return max(0, zone[axis] - frame[axis] - frame[size], frame[axis] - zone[axis] - zone[size])

    return math.hypot(gap("x", "w"), gap("y", "h")) <= DROP_ZONE_GAP_PT


def destination_mentions(obs, zone, source_name, visible):
    """A copy may leave the source intact. Look for its name in the destination
    or in a nearby status label naming both the item and its destination."""
    by_index = {n["idx"]: n for n in nodes(obs) if "idx" in n}
    zone_name = label_text(zone).casefold()
    item = re.compile(r"(?<!\w)" + re.escape(source_name) + r"(?!\w)")
    destination = re.compile(r"(?<!\w)" + re.escape(zone_name) + r"(?!\w)") if zone_name else None
    for node in visible:
        text = label_text(node).casefold()
        if not item.search(text):
            continue
        if node is zone or zone in parent_chain(node, by_index):
            return True
        if destination and destination.search(text) and near_zone(node["frame"], zone["frame"]):
            return True
    return False


def ax_landing(before, after, grip, ux, uy):
    """Return (delivered or off-axis, measured grip). With neither, use the image band."""
    if not complete_tree(before) or not complete_tree(after):
        return False, None
    source = drag_hit(before, grip.x, grip.y)
    drop = grip.drop
    if not source or source.get("hidden") or holds_point(source["frame"], drop.x, drop.y):
        return False, None  # A surrounding canvas is not the dragged handle.
    old, new = ([n for n in visible_nodes(obs) if not n.get("hidden")] for obs in (before, after))
    match = matching_element(source, old, new)
    # A tick mark beside a thumb is not a drop container. Its proximity must
    # never override the thumb's measured position on the track.
    thumb = source["role"] in {"AXSlider", "AXValueIndicator", "AXThumb"}
    zone = None if thumb else drag_hit(before, drop.x, drop.y)
    if zone and not holds_point(zone["frame"], grip.x, grip.y):
        if (
            match and not holds_point(match["frame"], grip.x, grip.y)
            and near_zone(match["frame"], zone["frame"])
        ):
            return True, None
        name = label_text(source).casefold()
        if name and not destination_mentions(before, zone, name, old):
            # A new child can resize the zone. When its name changes too, require
            # the original role and bounds at the approved point.
            current = matching_element(zone, old, new)
            if not current:
                same_box = [n for n in new if n["role"] == zone["role"] and n["frame"] == zone["frame"]]
                current = same_box[0] if len(same_box) == 1 else None
            if current and destination_mentions(after, current, name, new):
                return True, None

    if not match:
        return False, None
    start, end = source["frame"], match["frame"]
    dx, dy = end["x"] - start["x"], end["y"] - start["y"]
    if not (dx or dy) or (start["w"], start["h"]) != (end["w"], end["h"]):
        return False, None
    # Only a translation along the gesture can locate a corrective grip. Preserve
    # the original press offset even when the thumb was grabbed off-center.
    if abs(dx * uy - dy * ux) > BAND_HALF_WIDTH_PT or dx * ux + dy * uy <= 0:
        return True, None
    moved = grip.x + dx, grip.y + dy
    if not holds_point(after["window_frame"], *moved):
        return True, None
    return False, moved


def readouts(obs):
    """Visible field identities and their current displayed values."""
    def text(value):
        # Both line breaks pair as one separator (`multiline`; Gemini r27).
        return " ".join(LINE_BREAK.sub(" · ", str(value)).split())[:100]

    by_index = {n["idx"]: n for n in nodes(obs) if "idx" in n}
    for node in visible_nodes(obs):
        role = node["role"]
        if role not in {"AXStaticText", "AXTextField", "AXTextArea", "AXComboBox"}:
            continue
        if node.get("hidden") or "secure" in str(node.get("subrole")).lower():
            continue
        label = text(node.get("title") or node.get("description") or "")
        value = text(node["value"]) if node.get("value") is not None else label
        if label == value:
            label = ""
        if not label and role != "AXStaticText":
            parent = by_index.get(node.get("parent"), {})
            if parent.get("role") in {"AXIncrementor", "AXGroup"}:
                label = text(label_text(parent))
        yield (role, label, stable_identifier(node.get("identifier"))), value, node["frame"]


LINE_BREAK = re.compile(r"<br\s*/?>|\n", re.I)


def multiline(obs):
    """The frames of unnamed static text that really is on several lines (`<br>` or a newline),
    not a one-line label that happens to contain " · " (Gemini r26)."""
    return [
        n["frame"] for n in visible_nodes(obs)
        if n["role"] == "AXStaticText" and n.get("value") is not None and LINE_BREAK.search(str(n["value"]))
    ]


def first_line(value):
    return value.split(" · ")[0]


def drag_readbacks(before, after, grip, *, changed_fields=None, placement=None):
    """Pair visible numeric readouts without relying on the tree's traversal order."""
    if not complete_tree(before) or not complete_tree(after):
        return "", []
    old = list(readouts(before))
    current = list(readouts(after))
    lines_before, lines_after = multiline(before), multiline(after)
    items, occluders = [], []
    for key, value, rect in current:
        role, label, identifier = key
        matches = [(v, box) for k, v, box in old if k == key]
        if role == "AXStaticText" and not any(box == rect for _, box in matches):
            occluders.append(rect)
        if not re.search(r"\d", value) or any(v == value for v, _ in matches):
            continue
        # Unnamed static labels (including ticks) share a role. Pair only at
        # the same origin, or via an unambiguous name/identifier.
        prior = [v for v, box in matches if (box["x"], box["y"]) == (rect["x"], rect["y"])]
        if len(matches) == 1 and (label or identifier):
            prior = [matches[0][0]]
        split = role == "AXStaticText" and not (label or identifier) and rect in lines_after
        if split and not prior:
            # A multi-line readout that moved with the pointer or a resized item ("ember.mp4<br>
            # 00:00:06.000" to "...05.400" further left) is the same readout when exactly one
            # multi-line label before it began with the same line (Gemini r26).
            same = [v for v, box in matches if box in lines_before and first_line(v) == first_line(value)]
            if len(same) == 1:
                prior = same
        changed = len(prior) == 1 and re.search(r"\d", prior[0])
        # Only carry unambiguous fields that actually changed, never a new tooltip.
        if changed and changed_fields is not None and (label or identifier) and len(matches) == 1:
            if sum(k == key for k, _, _ in current) == 1:
                changed_fields.append((key, value))
        change = f"was {prior[0]}, now {value}" if changed else f"{value} (new)"
        distance = min(
            math.hypot(max(rect["x"] - p.x, p.x - rect["x"] - rect["w"], 0),
                       max(rect["y"] - p.y, p.y - rect["y"] - rect["h"], 0))
            for p in (grip, grip.drop)
        )
        tooltip = split and distance <= 80
        if role == "AXStaticText" and not (label or identifier or changed) and tooltip:
            # A multi-line unnamed label that just came up by the pointer is its tooltip ("ember.mp4
            # · 00:00:06.000"), not a value the app changed (attempt 28: reported as "(new)" after a
            # fade drag, it read as the clip's duration). A tooltip whose text changed in place
            # still reports "was ..., now ...".
            continue
        if placement and role == "AXStaticText" and not (label or identifier or changed):
            # Suppress pointer tooltips and ruler ticks only in their own zones.
            cross = "y" if placement.axis == "x" else "x"
            if distance <= 40 or abs(rect[cross] - placement.cross) <= 2:
                continue
        items.append((not label, distance > 80, bool(prior), distance, f"{label} {change}".strip()))
    lines = list(dict.fromkeys(item[-1] for item in sorted(items)))[:4]
    return ("The app reports: " + "; ".join(lines) if lines else ""), occluders


def unchanged_readbacks(previous, before, after, grip, ux, uy):
    """Trust a previous measurement only on a repeat along the same edge in the same view."""
    if not complete_tree(before) or not complete_tree(after):
        return ""
    if not previous or not previous.visible_edge or not previous.readbacks or not previous.near_landing(grip):
        return ""
    dx, dy = (r - g for r, g in zip(previous.release, previous.grip, strict=True))
    if previous.frame != before["window_frame"] or abs(ux * dx + uy * dy) < 0.98 * previous.length_pt:
        return ""
    for obs in (before, after):
        fields = list(readouts(obs))
        for key, value in previous.readbacks:
            if [v for k, v, _ in fields if k == key] != [value]:
                return ""
    values = [f"{label} {v}".strip() for (_, label, _), v in previous.readbacks]
    return "The app reports no change: " + "; ".join(values[:4])


def snap_position(previous, ruler, changed, grip):
    """Only test a static line with independent evidence for this drag's destination."""
    if not ruler or not changed:
        return None
    head = ruler.playhead
    end = read_value(changed, {"total duration", "end", "end time", "item end"}, ruler)
    # Also works when verifying a recorded drag without a prior live note.
    if head and end == head.seconds and (grip.x - head.x) * (grip.drop.x - head.x) <= 0:
        if abs(grip.drop.x - head.x) <= PAST_DROP_PT:
            return head.x
    if not previous or not previous.visible_edge or not previous.near_landing(grip):
        return None
    if not (previous.ruler and previous.ruler.axis == ruler.axis and previous.estimated_grip):
        return None
    if not (dict(previous.readbacks).keys() & dict(changed).keys()):
        return None
    i = 0 if ruler.axis == "x" else 1
    loss = previous.release[i] - previous.estimated_grip[i]
    expected = getattr(grip.drop, ruler.axis) - loss + previous.edge[i] - getattr(grip, ruler.axis)
    if end is not None and abs(ruler.position(end) - expected) > 4:
        return None
    return expected


def measure_landing(before, after, grip, *, for_verification=False, calibrate=True, previous=None):
    """Prefer a demonstrated drop or measured control motion over the vacated source pixels."""
    drop = grip.drop
    frame = before.get("window_frame")
    if not frame or not drop or any(
        before.get(k) != after.get(k) for k in ("bundle_id", "window_number", "window_frame")
    ):
        return None
    if any(p.x is None or p.y is None or not holds_point(frame, p.x, p.y) for p in (grip, drop)):
        return None
    dx, dy = drop.x - grip.x, drop.y - grip.y
    length = math.hypot(dx, dy)
    if not length:
        return None
    ux, uy = dx / length, dy / length
    release = (drop.x, drop.y)
    changed = []
    report, occluders = drag_readbacks(before, after, grip, changed_fields=changed) if calibrate else ("", [])
    if for_verification:
        report = ""
    skip, moved = ax_landing(before, after, grip, ux, uy)
    if calibrate and not for_verification and not skip and not moved:
        if unchanged := unchanged_readbacks(previous, before, after, grip, ux, uy):
            return Landing(
                frame, (grip.x, grip.y), release, length, previous.edge,
                estimated_grip=previous.estimated_grip, visible_edge=True, unchanged=True,
                correction=True, app_report=unchanged, retry_advice=previous.release_advice(),
                inside_grip=previous.inside_grip,
            )
    captures = None if skip else comparable_images(before, after, grip, drop)
    if not captures:
        return Landing(frame, (grip.x, grip.y), release, length, app_report=report) if report else None
    start, end, frame = captures
    ruler = None
    if calibrate:
        scales = detect_rulers(after, image=end)
        nearby = nearby_rulers(scales, release, (grip.x, grip.y))
        ruler = nearby[0] if nearby else None
        if not moved:
            for scale in nearby or nearby_rulers(scales, release):
                item = measure_item(start, end, frame, grip, scale, changed, occluders)
                if not item:
                    continue
                if item.original is None and report:
                    report, _ = drag_readbacks(before, after, grip, placement=scale)
                horizontal = scale.axis == "x"
                edge = (item.leading, drop.y) if horizontal else (drop.x, item.leading)
                estimate, loss = None, None
                if item.target is not None:
                    shift = item.leading - item.original
                    estimate = (grip.x + shift, drop.y) if horizontal else (drop.x, grip.y + shift)
                    loss = (drop.x - estimate[0]) * ux + (drop.y - estimate[1]) * uy
                    if abs(item.leading - scale.origin) <= 3 and item.target <= scale.origin:
                        loss = 0.0  # A compensated move can release beyond the start.
                return Landing(
                    frame, (grip.x, grip.y), release, length, edge, loss, estimate,
                    ruler=item.ruler, app_report=report, item=item,
                )

    def result(edge=None, short=None, estimated=None, *, visible=False, inside=None, guide=False):
        landing = Landing(
            frame, (grip.x, grip.y), release, length, edge, short, estimated, ruler=ruler,
            app_report=report, visible_edge=visible, readbacks=tuple(changed),
            inside_grip=inside, guide=guide,
        )
        if landing.snapped:
            return replace(landing, shortfall_pt=0.0)
        # An accurate release still merits a reading on a ruled axis. It cannot arm the gate.
        if landing.within_tolerance and not for_verification and not ruler and not report:
            return None
        return landing

    if moved:
        short = (drop.x - moved[0]) * ux + (drop.y - moved[1]) * uy
        return result(moved, short, moved)

    snap = snap_position(previous, ruler, changed, grip)
    boundary = tracked_boundary(start, end, frame, grip, ux, uy, length, occluders, snap=snap)
    if boundary:
        edge, travel, side = boundary
        point = grip.x + edge * ux, grip.y + edge * uy
        inset = 2.5 * side
        inside = (point[0] + inset, point[1]) if abs(ux) > abs(uy) else (point[0], point[1] + inset)
        return result(
            point, length - travel, (grip.x + travel * ux, grip.y + travel * uy),
            visible=True, inside=inside if side else None, guide=not side,
        )
    extent = change_extents(start, end, frame, grip, ux, uy, length, occluders)
    if extent is None:
        return result() if report else None
    distance, inset = extent
    if distance is None:
        return result()
    edge = (grip.x + distance * ux, grip.y + distance * uy)
    estimated = None
    if inset is not None:
        # Translate the original grip-to-boundary offset to the new leading edge.
        point = (edge[0] + inset * ux, edge[1] + inset * uy)
        if all(0 <= value < 1 for value in fractions(frame, *point)):
            estimated = point
    # The release is the pointer's destination. Discount the original grip offset
    # before applying the gate, including when the grip reached or crossed the drop.
    short = length - distance - (inset if estimated else 0)
    return result(edge, short, estimated)


def landing_note(before, after, grip):
    """Text-only interface for capture probes."""
    landing = measure_landing(before, after, grip)
    return landing.describe() if landing else None
