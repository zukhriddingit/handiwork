"""Measure placement by the two ends of a rigid item on a ruled canvas."""

from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np

from handiwork_core.grounding.ruler import Ruler, parse_label, timecode

ALIGN_PT = 3


def borders(pixels):
    """Channel transitions sustained through most of a strip perpendicular to the axis."""
    contrast = np.abs(np.diff(pixels, axis=1)).max(axis=2)
    return np.flatnonzero((contrast >= 24).mean(axis=0) >= 0.7) + 1


def border_centers(columns, scale):
    """Treat a painted border as part of the item, measuring at the stroke center."""
    if not len(columns):
        return []
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > max(1, scale * 1.6)) + 1)
    return [float(g[0] + g[-1]) / 2 for g in groups if g[-1] - g[0] <= 5 * scale]


def read_value(fields, names, ruler):
    """Only trust a single changed field with matching units and a specific label."""
    values = set()
    for (_, label, _), value in fields:
        if label.casefold().rstrip(":") in names:
            parsed = parse_label(value)
            if parsed and parsed.unit == ruler.unit and parsed.frames is None:
                values.add(parsed.value)
    return values.pop() if len(values) == 1 else None


@dataclass(frozen=True)
class Placement:
    ruler: Ruler
    leading: float
    original: float | None
    target: float | None
    readback: float | None
    # A stationary estimate tolerates stroke jitter. Compilation requires
    # both measured borders to have stayed on exactly the same pixels.
    stationary_end: float | None = None
    stationary_strip: tuple[float, float] | None = None

    def reading(self, position):
        if abs(position - self.ruler.origin) <= ALIGN_PT:
            value = 0
        elif (head := self.ruler.playhead) and abs(position - head.x) <= ALIGN_PT:
            value = head.seconds
        else:
            value = self.ruler.value(position)
        if self.ruler.unit == "time":
            return timecode(value)
        return f"{value:.5g} {self.ruler.unit}".strip()

    def describe(self):
        side = "left" if self.ruler.axis == "x" else "top"
        kind = "dropped" if self.original is None else "moved"
        text = f"The {kind} item's {side} edge"
        if self.original == self.leading:
            text = f"The item did not move. Its {side} edge"
        if self.readback is not None:
            if self.ruler.unit == "time":
                text += f" is at {timecode(self.readback)}"
            else:
                text += f" is at {self.readback:g} {self.ruler.unit}".rstrip()
        else:
            text += f" ≈ {self.reading(self.leading)}"
        if abs(self.leading - self.ruler.origin) <= ALIGN_PT:
            text += " at the start of the ruler"
        elif (head := self.ruler.playhead) and abs(self.leading - head.x) <= ALIGN_PT:
            text += " at the playhead"
        if self.target is not None:
            text += f" (released for {self.reading(self.target)})"
        return text + "."


def measure_item(start, end, frame, grip, ruler, fields, occluders=()):
    """A drop adds a span. A body move translates two ends together, preserving width."""
    axis = ruler.axis
    cross = "y" if axis == "x" else "x"
    scale = start.width / frame["w"], start.height / frame["h"]
    sx, sy = scale if axis == "x" else scale[::-1]
    press, release = getattr(grip, axis), getattr(grip.drop, axis)
    row = getattr(grip.drop, cross)
    offset = getattr(grip, cross) - row
    dropped = abs(offset) > 120 or (row - ruler.cross) * (row + offset - ruler.cross) < 0
    if not dropped and abs(offset) > 12:
        return None

    # At a drop just below a ruler the pointer may be at the very top of
    # the new item. Sample into the track rather than across the labels.
    direction = 1 if row >= ruler.cross else -1
    depth = 38 if dropped and abs(row - ruler.cross) < 25 else 19
    mid = ruler.cross + direction * max(depth + 19, abs(row - ruler.cross))
    y = round((mid - frame[cross]) * sy)
    half = round(depth * sy)
    if half < 4 or y < half:
        return None

    def strip(image):
        lo, hi = y - half, y + half
        if axis == "x":
            return np.asarray(image.crop((0, lo, image.width, hi)), dtype=np.int16)
        return np.asarray(image.crop((lo, 0, hi, image.height)), dtype=np.int16).swapaxes(0, 1)

    old, new = strip(start), strip(end)
    former, current = borders(old), borders(new)

    changed = np.abs(old - new).max(axis=2) >= 24
    if dropped:
        # A floating label is not evidence of a newly occupied track.
        for rect in occluders:
            top = (rect[cross] - frame[cross]) * sy - y + half
            bottom = top + rect["h" if cross == "y" else "w"] * sy
            left = (rect[axis] - frame[axis]) * sx
            right = left + rect["w" if axis == "x" else "h"] * sx
            changed[max(0, int(top)):max(0, round(bottom)), max(0, int(left)):max(0, round(right))] = False
    origin = (ruler.origin - frame[axis]) * sx

    def painted_up_to(columns, share):
        # New paint can match the old background on a single antialiased
        # column, such as the step from an item's border into its thumbnail.
        # A real gap is wider than one point.
        run = 0
        for value in columns.mean(axis=0):
            run = run + 1 if value < 0.5 else 0
            if run > max(1, round(sx)):
                return False
        return columns.size and columns.mean() >= share

    def centers(cols):
        # A narrow selection stripe can give the origin a second, inner edge
        # (hw-weekly-5 s2). Merge only if the intervening strip was painted.
        edges = border_centers(cols, sx)
        for i, (a, b) in enumerate(pairwise(edges)):
            if abs(a - origin) <= ALIGN_PT * sx and b - a <= 6 * sx:
                if painted_up_to(changed[:, int(a) + 1 : int(b)], 0.5):
                    return edges[: i + 1] + edges[i + 2 :], a
        return edges, None

    before, _ = centers(former)
    after, painted = centers(current)

    def newly_filled_origin(x):
        # The leading stroke can merge with an existing origin line. A
        # release inside the item is not its edge. Require new paint right
        # up to that line, not a gap followed by a separate item.
        if not dropped or abs(x - origin) > ALIGN_PT * sx or not 0 <= release - ruler.origin <= 24:
            return False
        return painted_up_to(changed[:, round(x) + 1:round(x + 8 * sx)], 0.7)

    def spans(bounds, other, point, margin):
        # An end may merge with the ruler origin or a playhead. Allow that
        # fixed boundary only when the other end demonstrably changed.
        anchors = [ruler.origin]
        if ruler.playhead:
            anchors.append(ruler.playhead.x)
        edges = [
            x
            for x in bounds
            if not np.any(np.abs(other - x) <= 2 * sx)
            or (dropped and x == painted)
            or newly_filled_origin(x)
            or any(
                abs(frame[axis] + x / sx - a) <= ALIGN_PT and (not dropped or abs(a - release) <= ALIGN_PT)
                for a in anchors
            )
        ]
        for a, b in pairwise(edges):
            left, right = frame[axis] + a / sx, frame[axis] + b / sx
            if np.any(abs(other - a) <= 2 * sx) and np.any(abs(other - b) <= 2 * sx):
                continue
            if right - left >= 16 and left + margin <= point <= right - margin:
                yield left, right

    def painted_after(b):
        # Unchanged borders to the right (a scrollbar, splitter or an
        # existing item) are not a newly placed item beyond a gap. A long
        # item can run off the strip with no trailing border, so its far
        # end is the strip's own edge.
        later = [round(x) for x in after if round(x) >= b] + [changed.shape[1]]
        return any(v - u >= 16 * sx and changed[:, u:v].mean() >= 0.5 for u, v in pairwise(later))

    def flat(a, b):
        # A highlighted gap is uniform along each row, even with several
        # horizontal bands. Media content varies across a row, so a
        # thumbnail seam inside a real item is not a gap.
        inner = slice(a + round(3 * sx), b - round(3 * sx))
        spread = [
            np.ptp(np.percentile(row[mask], [10, 90], axis=0), axis=0).max()
            for row, mask in zip(new[:, inner], changed[:, inner], strict=True)
            if mask.sum() >= 4
        ]
        return not spread or np.percentile(spread, 90) < 24

    candidates = []
    for left, right in spans(after, former, release, -24):
        if dropped:
            # Require substantial new content near the release, not two unrelated guides.
            a, b = (round((p - frame[axis]) * sx) for p in (left, right))
            # New paint beyond b may mean b is the item's start, after a
            # highlighted gap at the origin. Only then require real content.
            if abs(left - ruler.origin) <= ALIGN_PT and painted_after(b) and flat(a, b):
                continue
            if changed[:, a:b].mean() >= 0.5:
                candidates.append((left, right, None))
            continue
        for first, last in spans(before, current, press, 5):
            travel = left - first
            if abs(travel - (right - last)) > 2 or travel * (release - press) <= 0:
                continue
            if abs(travel - (release - press)) > 24:
                continue
            # Two independent guides moving together are insufficient. Check
            # that at least half of the translated interior still matches.
            a, b = (round((p - frame[axis]) * sx) for p in (first, left))
            width = round(min(last - first, right - left) * sx)
            delta = np.abs(old[:, a : a + width] - new[:, b : b + width])
            if (delta.max(axis=2) < 24).mean() >= 0.5:
                candidates.append((left, right, first))
    if not candidates and not dropped and not fields and release < press:
        # A body dragged past zero can already be at the limit. Require both
        # ends around a deep grip to persist, plus an unchanged visible interior.
        # New tooltip text can have a padded panel (hw-weekly-5 s3).
        x = (press - frame[axis]) * sx
        for a, b in pairwise(after):
            if abs(a - origin) > ALIGN_PT * sx or not a + 12 * sx < x < b - 12 * sx:
                continue
            if not any(abs(a - u) <= 2 * sx and abs(b - v) <= 2 * sx for u, v in pairwise(before)):
                continue
            columns = np.arange(changed.shape[1])
            visible = (columns > a + 6 * sx) & (columns < b - 6 * sx)
            for rect in occluders:
                top = (rect[cross] - frame[cross]) * sy
                bottom = top + rect["h" if cross == "y" else "w"] * sy
                if top < y + half and bottom > y - half:
                    left = (rect[axis] - frame[axis]) * sx
                    right = left + rect["w" if axis == "x" else "h"] * sx
                    visible &= (columns < left - 6 * sx) | (columns > right + 6 * sx)
            if visible.sum() >= (b - a) / 2 and changed[:, visible].mean() < 0.01:
                edge = frame[axis] + a / sx
                # A selection highlight can unlock handles without moving
                # either border or changing the accessibility tree.
                fixed = (a, b) in pairwise(before) and not any(
                    changed[:, abs(columns - side) <= 6 * sx].any() for side in (a, b)
                )
                return Placement(
                    ruler, edge, edge, None, None, frame[axis] + b / sx if fixed else None,
                    (mid - depth, mid + depth) if fixed else None,
                )
    if len(candidates) != 1:
        return None
    left, right, original = candidates[0]
    # Zero fixes the origin but cannot determine slope. Use the measured far
    # end and a corroborating extent, never subtract two durations to infer a start.
    if ruler.playhead and ruler.playhead.seconds == 0:
        extent = read_value(fields, {"total duration", "project duration", "end time"}, ruler)
        if extent and right - ruler.origin >= 48:
            step = (right - ruler.origin) / extent
            if abs(step / ruler.step - 1) <= 0.12:
                ruler = replace(ruler, step=step)
    names = {"start", "start time", "item start", "left" if axis == "x" else "top"}
    value = read_value(fields, names, ruler)
    if value is not None and abs(ruler.position(value) - left) <= 6:
        left = ruler.position(value)
    else:
        value = None
    target = None if dropped else original + release - press
    if target is not None:
        if abs(target - ruler.origin) <= ALIGN_PT:
            target = ruler.origin
        elif (head := ruler.playhead) and abs(target - head.x) <= ALIGN_PT:
            target = head.x
    return Placement(ruler, left, original, target, value)
