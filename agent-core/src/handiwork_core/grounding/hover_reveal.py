"""Short-lived visual targets from a hover. Never add them to the accessibility tree."""

import math
from dataclasses import dataclass

import numpy as np

from handiwork_core.contracts import CoreError
from handiwork_core.grounding.drag_landing import (
    CORRECTION_RADIUS_PT,
    change_mask,
    comparable_images,
    image_xy,
    readouts,
    same_capture_geometry,
    uncovered,
)
from handiwork_core.grounding.gesture_structure import rim_centre
from handiwork_core.grounding.hybrid_grounder import (
    center,
    complete_tree,
    decode_image,
    fractions,
    holds_point,
    window,
)
from handiwork_core.grounding.ruler import Ruler, detect_rulers, nearby_rulers

HOVER_RADIUS_PT = 48
MIN_SIDE_PT = 4
MAX_SIDE_PT = 40
MIN_AREA_PT2 = 12
MAX_MARKS = 8
REPLAY_CENTER_PT = 5
REPLAY_SIZE_PT = 4
REPLAY_SIZE_FRACTION = 0.4


@dataclass
class HoverReveal:
    x: float
    y: float
    boxes: dict[int, dict]
    frame: dict
    broad_change: bool = False
    correction_mark: int | None = None
    correction_advice: str = ""
    rulers: tuple[Ruler, ...] = ()
    empty_count: int = 1
    search_origin: tuple[float, float] | None = None

    def continue_search(self, previous):
        """Count local misses from a fixed origin. Small moves must not hide a loop or
        accumulate into a warning on an entirely different part of the window."""
        if (
            not previous or self.boxes or self.broad_change or previous.boxes or previous.broad_change
            or self.frame != previous.frame
        ):
            return
        origin = previous.search_origin or (previous.x, previous.y)
        if math.dist(origin, (self.x, self.y)) <= HOVER_RADIUS_PT / 2:
            self.search_origin = origin
            self.empty_count = previous.empty_count + 1

    @property
    def repeated_miss(self):
        return self.empty_count >= 3 and not self.boxes and not self.broad_change

    def suggest_correction(self, landing):
        """Only the control near the measured grip should carry the original release advice."""
        if not landing.offers_mark or not landing.suggested_release:
            return
        if not self.boxes or self.frame != landing.frame:
            return
        grip = landing.estimated_grip
        mark = min(self.boxes, key=lambda i: math.dist(center(self.boxes[i]), grip))
        if math.dist(center(self.boxes[mark]), grip) <= CORRECTION_RADIUS_PT:
            self.correction_mark = mark
            self.correction_advice = landing.release_advice()

    def match(self, point, size):
        """Pick the nearest plausible control, allowing for noisy diff boundaries."""
        xy = point if isinstance(point, tuple) else (point.x, point.y)
        best, distance = None, REPLAY_CENTER_PT
        for box in self.boxes.values():
            if any(
                abs(box[axis] - expected) > max(REPLAY_SIZE_PT, REPLAY_SIZE_FRACTION * expected)
                for axis, expected in zip(("w", "h"), size, strict=True)
            ):
                continue
            delta = math.dist(center(box), xy)
            if delta <= distance:
                best, distance = box, delta
        return best

    def describe(self, rulers=None):
        def reading(point):
            scales = nearby_rulers(self.rulers if rulers is None else rulers, point)
            return "".join(f" ({r.axis} ruler ≈ {r.reading(point)})" for r in scales)

        where = f"Hover at {image_xy(self.frame, (self.x, self.y))} (full-window x,y fractions)"
        where += reading((self.x, self.y))
        if not self.boxes:
            if self.broad_change:
                return (
                    f"{where} changed a large area. No distinct hover control was identified. "
                    "Some hidden controls show only when the pointer is over them."
                )
            if self.repeated_miss:
                return (
                    f"{where} — nothing new appeared near the pointer in {self.empty_count} nearby hovers. "
                    "Stop repeating this hover. A drag can move a handle away from its old position. "
                    "Inspect the result in a visible panel or readout before attempting another edit."
                )
            return (
                f"{where} — nothing new appeared near the pointer. "
                "Some hidden controls show only when the pointer is over them."
            )
        lines = [f"{where} revealed these possible controls"]
        for mark, box in self.boxes.items():
            w, h = box["w"] / self.frame["w"], box["h"] / self.frame["h"]
            lines.append(f"[{mark}] {w:.5f}x{h:.5f} centered at {image_xy(self.frame, center(box))}")
            lines[-1] += reading(center(box))
            if mark == self.correction_mark:
                lines[-1] += f". {self.correction_advice}"
        return "\n".join(lines)


def components(mask):
    """Eight-connected boxes and changed pixel counts in the small search patch."""
    height, width = mask.shape
    for row, col in zip(*np.nonzero(mask), strict=True):
        if not mask[row, col]:
            continue
        left = right = int(col)
        top = bottom = int(row)
        stack = [(left, top)]
        mask[row, col] = False
        area = 0
        while stack:
            x, y = stack.pop()
            area += 1
            left, right = min(left, x), max(right, x)
            top, bottom = min(top, y), max(bottom, y)
            for j in range(max(0, y - 1), min(height, y + 2)):
                for i in range(max(0, x - 1), min(width, x + 2)):
                    if mask[j, i]:
                        mask[j, i] = False
                        stack.append((i, j))
        yield left, top, right + 1, bottom + 1, area


def hover_occluders(before, after, bounds, frame, sx, sy, mask):
    """Ignore tooltip panels on either side of a hover, including stale AX frames."""
    def labels(obs):
        return {
            tuple(rect[k] for k in ("x", "y", "w", "h"))
            for (role, _, _), _, rect in readouts(obs) if role == "AXStaticText"
        }

    old, new = labels(before), labels(after)
    for x, y, w, h in old | new:
        if (x, y, w, h) in old and (x, y, w, h) in new:
            left, top, right, bottom = bounds
            px, py = (x - frame["x"]) * sx, (y - frame["y"]) * sy
            if px >= right or py >= bottom or px + w * sx <= left or py + h * sy <= top:
                continue
            rect = dict(x=x, y=y, w=w, h=h)
            # AX may retain the text after its panel disappears. Require most
            # of the visible text area to change, not just a nearby control.
            inside = ~uncovered(bounds, frame, sx, sy, [rect])
            if not inside.any() or mask[inside].mean() < 0.5:
                continue
        # AX reports the glyph bounds, excluding the panel margin.
        yield dict(x=x - 4, y=y - 4, w=w + 8, h=h + 8)


def hover_reveal(before, after, pointer, *, previous=None, calibrate=True):
    """Use the fresh look immediately before the hover, plus the last settled non-hover look."""
    fresh = previous if previous is not None else before
    if any(o.get("ax_tree_json") and not complete_tree(o) for o in (before, fresh, after)):
        return None
    pair = comparable_images(fresh, after, pointer)
    if pair is None:
        return None
    start, end, frame = pair
    sx, sy = start.width / frame["w"], start.height / frame["h"]
    px, py = pointer.x - frame["x"], pointer.y - frame["y"]
    # Group before testing radius. Clipping a panel to the circle can leave a tiny
    # crescent that looks like a control, or cut the edge off a genuine button.
    pad = HOVER_RADIUS_PT + MAX_SIDE_PT / 2
    left, top = max(0, math.floor((px - pad) * sx)), max(0, math.floor((py - pad) * sy))
    bounds = (
        left, top, min(start.width, math.ceil((px + pad) * sx)), min(start.height, math.ceil((py + pad) * sy))
    )
    latest = end.crop(bounds)

    mask = change_mask(start.crop(bounds), latest, sx, sy)
    if calibrate:
        panels = hover_occluders(fresh, after, bounds, frame, sx, sy, mask)
        mask &= uncovered(bounds, frame, sx, sy, panels)
    if same_capture_geometry(before, after) and before.get("window_b64") != fresh.get("window_b64"):
        baseline = decode_image(before.get("window_b64"))
        if baseline is not None and baseline.size == end.size:
            # A tooltip that appeared during planning and vanished on hover is absent in both.
            mask &= change_mask(baseline.crop(bounds), latest, sx, sy)
    boxes, broad = candidate_boxes(mask, frame, pointer, left, top, sx, sy)
    boxes.sort(key=lambda box: math.dist(center(box), (pointer.x, pointer.y)))
    # A moving guide can also change nearby digits. When the pointer directly hits
    # a control, discard small, distant fragments but keep adjacent or comparable controls.
    hit = next((box for box in boxes if holds_point(box, pointer.x, pointer.y)), None)
    if hit:
        boxes = [
            box for box in boxes
            if box["w"] * box["h"] > hit["w"] * hit["h"] / 4
            or math.dist(center(box), center(hit)) <= max(hit["w"], hit["h"])
        ]
    marks = {-i: box for i, box in enumerate(boxes[:MAX_MARKS], 1)}
    scales = tuple(detect_rulers(after, image=end)) if calibrate else ()
    return HoverReveal(pointer.x, pointer.y, marks, frame, broad, rulers=scales)


def candidate_boxes(mask, frame, pointer, left, top, sx, sy):
    if mask.mean() > 0.5:
        return [], True
    found = []
    broad = False
    for x, y, right, bottom, area in components(mask):
        w, h = (right - x) / sx, (bottom - y) / sy
        if min(w, h) < MIN_SIDE_PT or area < MIN_AREA_PT2 * sx * sy:
            continue
        box = dict(x=frame["x"] + (left + x) / sx, y=frame["y"] + (top + y) / sy, w=w, h=h)
        distance = math.dist(center(box), (pointer.x, pointer.y))
        if distance > HOVER_RADIUS_PT:
            continue
        if max(w, h) > MAX_SIDE_PT:
            broad = True
            continue
        found.append(box)
    return found, broad


def resolve_marks(answer, obs, reveal, landing=None):
    """Translate before the consent and risk checks. Negative IDs expire with this answer."""
    selected = {}
    for prefix in ("", "to_"):
        key = prefix + "ax_id"
        mark = answer.get(key)
        if mark is None or mark >= 0:
            continue
        if landing and landing.offers_mark and mark == landing.edge_id:
            # A projected edge is a position, not a control revealed by a preceding hover.
            if prefix or answer["action"] != "hover" or landing.frame != window(obs):
                raise CoreError("UNKNOWN_AX_ID")
            point = landing.mark_point
        elif (
            reveal and mark in reveal.boxes
            and answer["action"] in {"click", "double_click", "right_click", "drag"}
            and (not prefix or answer["action"] == "drag")
        ):
            selected[prefix] = reveal.boxes[mark]
            point = center(selected[prefix])
            if answer["action"] == "drag" and not prefix:
                point = rim_centre(obs, selected[prefix]) or point
        else:
            raise CoreError("UNKNOWN_AX_ID")
        x, y = fractions(window(obs), *point)
        answer = answer | {key: None, prefix + "x": x, prefix + "y": y}
    return answer, selected
