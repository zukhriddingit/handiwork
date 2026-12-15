"""Observation-local linear scales. Positions are global logical points until prompt rendering."""

import math
import re
from dataclasses import dataclass, replace
from statistics import median

import numpy as np

from handiwork_core.grounding.hybrid_grounder import (
    complete_tree,
    decode_image,
    label_text,
    nodes,
    out_of_view,
    parent_chain,
    table,
)

TIME = re.compile(r"(?:(\d+):)?(\d+):(\d{2})(?:\.(\d{1,3})|:(\d{2,3}))?")
NUMBER = re.compile(r"([+−-]?(?:\d+(?:\.\d+)?|\.\d+))\s*([a-zA-Z%°µμ″′]{0,10}(?:/[a-zA-Z]+)?)")
FPS = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*fps\b|\bframe rate\s*[:=]?\s*(\d+(?:\.\d+)?)", re.I)
DURATION = re.compile(r"(?:(?:total |clip |project )?duration\s*:?\s*|.+?<br\s*/?>\s*)([\d:.]+)", re.I)
AMOUNT = re.compile(r"(?<![\d.:])(\d+(?:\.\d+)?)\s*-?\s*(ms|seconds?|secs?|s|minutes?|mins?)\b", re.I)
ALIGN_PT = 2
MAX_RESIDUAL_PT = 1.5
TICK_SEARCH_PT = 6


@dataclass(frozen=True)
class Label:
    text: str
    value: float
    unit: str
    frames: int | None = None


def parse_label(text, fps=None):
    """Unresolved frames stay separate. Never assume a project's frame rate."""
    text = text.strip()
    if len(text) > 48:
        return None
    if match := TIME.fullmatch(text):
        h, m, s, ms, ff = match.groups()
        if int(s) >= 60 or (h and (len(m) != 2 or int(m) >= 60)) or (ff and not h):
            return None
        value = int(h or 0) * 3600 + int(m) * 60 + int(s) + float("0." + (ms or "0"))
        if ff and not fps:
            return Label(text, value, "time", int(ff))
        if ff:
            if int(ff) >= math.ceil(fps):
                return None
            value += int(ff) / fps
        return Label(text, value, "time")
    if match := NUMBER.fullmatch(text):
        value, unit = match.groups()
        return Label(text, float(value.replace("−", "-")), unit)
    return None


def timecode(seconds):
    minutes, hundredths = divmod(round(abs(seconds) * 100), 6000)
    hours, minutes = divmod(minutes, 60)
    sign = "-" if seconds < 0 else ""
    return f"{sign}{hours:02d}:{minutes:02d}:{hundredths / 100:05.2f}"


def time_metadata(obs, visible, fps):
    texts = [str(obs.get("window_title") or "")]
    for node in visible:
        name, value = label_text(node), str(node.get("value") or "")
        texts.append(f"{name} {value}" if value and value != name else name)
    if fps is None:
        rates = {float(a or b) for text in texts for a, b in FPS.findall(text)}
        if len(rates) == 1:
            fps = rates.pop()
    if not fps or not 0 < fps <= 1000:
        fps = None
    durations = set()
    for text in texts:
        if match := DURATION.fullmatch(text.strip()):
            label = parse_label(match[1], fps)
            if label and label.unit == "time" and label.frames is None and label.value > 0:
                durations.add(label.value)
    return fps, durations.pop() if len(durations) == 1 else None


def tick_position(image, frame, box, axis):
    """Find a narrow light or dark ridge, supported along the height of the text."""
    scale = image.width / frame["w"], image.height / frame["h"]
    i = 0 if axis == "x" else 1
    start = [(box[k] - frame[k]) * s for k, s in zip("xy", scale, strict=True)]
    end = [p + box[k] * s for p, k, s in zip(start, "wh", scale, strict=True)]
    edge, s = start[i], scale[i]
    side = max(2, round(2 * s))
    start[i] = max(0, math.floor(edge - TICK_SEARCH_PT * s) - side)
    end[i] = math.ceil(edge) + side
    patch = image.crop((*start, *end)).convert("L")
    if min(patch.size) < 2:
        return None
    # A median along the tick rejects isolated glyphs, JPEG speckle and horizontal rules.
    profile = np.median(np.asarray(patch), axis=i)
    if len(profile) <= 2 * side:
        return None
    core = profile[side:-side]
    left, right = core - profile[: -2 * side], core - profile[2 * side :]
    strength = np.where(left * right > 0, np.minimum(abs(left), abs(right)), 0)
    peak = int(strength.argmax())
    if strength[peak] < 40:
        return None
    lo = hi = peak
    while lo and strength[lo - 1] >= strength[peak] / 2:
        lo -= 1
    while hi + 1 < len(core) and strength[hi + 1] >= strength[peak] / 2:
        hi += 1
    position = start[i] + side + (lo + hi + 1) / 2
    if 0 <= edge - position <= TICK_SEARCH_PT * s:
        return frame[axis] + position / s
    return None


@dataclass(frozen=True)
class Playhead:
    seconds: float
    x: float
    label_step: float
    control: int | None


@dataclass(frozen=True)
class Ruler:
    axis: str
    cross: float
    unit: str
    origin: float
    step: float
    ticks: tuple[tuple[str, float], ...]
    anchors: int
    duration: float | None = None
    timing: str = ""
    playhead: Playhead | None = None

    def position(self, value):
        return self.origin + self.step * value

    def value(self, position):
        return (position - self.origin) / self.step

    def reading(self, point):
        value = self.value(point[0 if self.axis == "x" else 1])
        if self.unit != "time":
            return f"{value:.5g} {self.unit}".strip()
        text = timecode(value)
        if self.duration is not None and 0 <= value <= self.duration:
            text += f" ({self.duration - value:.2f} s before {self.duration:g} s)"
        return text

    def describe(self, frame, goal):
        axis = self.axis
        size = frame["w" if axis == "x" else "h"]
        other = "y" if axis == "x" else "x"
        cross = (self.cross - frame[other]) / frame["h" if axis == "x" else "w"]

        def fraction(point):
            return (point - frame[axis]) / size

        sample = self.ticks if len(self.ticks) <= 5 else (*self.ticks[:2], *self.ticks[-2:])
        labels = ", ".join(f"{text} at {fraction(p):.5f}" for text, p in sample)
        timed = self.unit == "time"
        unit, variable = ("s", "t") if timed else (self.unit or "unit", "v")
        quality = "tick fit" if self.anchors >= 2 else "lower confidence, label edges"
        if len(self.ticks) == 2:
            quality += ", only two labels"
        if head := self.playhead:
            field = f" [{head.control}]" if head.control is not None else ""
            if head.seconds:
                quality = "zero and playhead fit"
            else:
                quality = (
                    "zero and measured extent fit"
                    if head.label_step != self.step else quality + ", zero aligned to position control"
                )
            if abs(head.label_step / self.step - 1) > 0.01:
                quality += ", ruler labels are approximate here"
            quality += (
                f". Position field{field} and playhead line at {head.seconds:.3f} s, "
                f"x={fraction(head.x):.6f}"
            )
        note = (
            f"Ruler ({self.unit or 'number'}) near {other}={cross:.4f}, full-window fractions, {quality}. "
            f"{axis} ticks {labels}. {axis} = {fraction(self.origin):.6f} "
            f"{'+' if self.step > 0 else '-'} {abs(self.step) / size:.7f} * {variable} ({unit}). "
            f"1 {unit} = {abs(self.step):.4g} pt."
        )
        if self.timing:
            note += f" {self.timing}."
        if self.duration is not None:
            note += (
                f" Duration {self.duration:g} s. If the object starts at zero, "
                f"{axis}={fraction(self.origin):.5f} to {fraction(self.position(self.duration)):.5f}."
            )
        if timed:
            for amount, suffix in AMOUNT.findall(goal.lower())[:3]:
                factor = 0.001 if suffix == "ms" else 60 if suffix.startswith("m") else 1
                seconds = float(amount) * factor
                distance = abs(self.step) * seconds
                if 0 < distance < size:
                    note += f" {seconds:g} s spans {distance:.2f} pt (Δ{axis}={distance / size:.6f})."
        return note


def fit_row(row, axis, frame, image, fps, duration):
    labels = [label for _, label in row]
    if None in labels or len({label.unit for label in labels}) != 1:
        return None
    unit = labels[0].unit
    values = [label.value for label in labels]
    timing = ""
    if any(label.frames is not None for label in labels):
        frames = [label.frames or 0 for label in labels]
        if len(set(values)) == 1:
            unit, values = "frames", frames
            timing = f"Unknown fps, frame offsets within {timecode(labels[0].value)}"
        elif len(set(frames)) == 1:
            timing = f"Unknown fps, add {frames[0]} frames to each whole-second reading"
        else:
            return None  # Different seconds and frame offsets cannot share a known timebase.
        duration = None
    elif fps and any(label.text.count(":") == 3 for label in labels):
        timing = f"{fps:g} fps"

    positions = [box[axis] for box, _ in row]
    sizes = [box["w" if axis == "x" else "h"] for box, _ in row]
    if any(b - a < width - 1 for a, b, width in zip(positions, positions[1:], sizes, strict=False)):
        return None
    deltas = np.diff(values)
    if not (np.all(deltas > 0) or np.all(deltas < 0)):
        return None

    anchors = 0
    if image is not None:
        lines = [tick_position(image, frame, box, axis) for box, _ in row]
        offsets = [p - q for p, q in zip(positions, lines, strict=True) if q is not None]
        anchors = len(offsets)
        if anchors:
            # A zero tick can be hidden under the boundary of the canvas.
            pad = median(offsets) if max(offsets) - min(offsets) <= ALIGN_PT else 0
            positions = [q if q is not None else p - pad for p, q in zip(positions, lines, strict=True)]

    # Center the fit so a scrolled ruler with a large first value retains precision.
    v, p = np.asarray(values, dtype=float), np.asarray(positions)
    centered = v - v.mean()
    step = float(centered @ (p - p.mean()) / (centered @ centered))
    residual = np.max(np.abs(p - (p.mean() + centered * step)))
    if not step or residual > min(MAX_RESIDUAL_PT, 0.08 * min(np.diff(p))):
        return None
    cross = "y" if axis == "x" else "x"
    ticks = tuple((label.text, pos) for label, pos in zip(labels, positions, strict=True))
    return Ruler(
        axis,
        median(box[cross] for box, _ in row),
        unit,
        float(p.mean() - step * v.mean()),
        step,
        ticks,
        anchors,
        duration if unit == "time" else None,
        timing,
    )


def position_fields(visible, index, fps):
    """Prefer a named position field or spin box. Ignore durations and read-only values."""
    named, unnamed = [], []
    for node in visible:
        if node["role"] != "AXTextField" or not node.get("enabled", True) or node.get("readonly"):
            continue
        value = str(node.get("value") or "").strip()
        parsed = parse_label(value, fps)
        if not parsed or parsed.unit != "time" or parsed.frames is not None:
            continue
        match = TIME.fullmatch(value)
        if not match or not (match[4] or match[5]):
            continue
        name = label_text(node)
        parent = index.get(node.get("parent"))
        if parent and parent["role"] == "AXIncrementor":
            name += " " + label_text(parent)
        if not name:
            # A form can put the caption beside the field instead of naming it in AX.
            box = node["frame"]
            middle = box["y"] + box["h"] / 2
            for other in visible:
                label = other["frame"]
                if (
                    other["role"] == "AXStaticText"
                    and other.get("parent") == node.get("parent")
                    and label["y"] <= middle <= label["y"] + label["h"]
                    and 0 <= box["x"] - label["x"] - label["w"] <= 12
                ):
                    name = label_text(other)
                    break
        if re.search(r"\b(duration|length|in point|out point)\b", name, re.I):
            continue
        group = named if re.search(r"\b(position|playhead|current time)\b", name, re.I) else unnamed
        group.append((node, parsed.value))
    return named or unnamed


def playhead_lines(band, height, sx, sy):
    """Thin light, dark or colored ridges present across both labels and track."""
    side = max(2, round(3 * sx))
    if band.shape[1] <= 2 * side:
        return
    center = band[:, side:-side]
    left, right = center - band[:, : -2 * side], center - band[:, 2 * side :]
    strength = np.where(left * right > 0, np.minimum(abs(left), abs(right)), 0)
    strong = strength.max(axis=2) >= 35
    # Some rows disappear into thumbnail detail. Require support in the ruler,
    # across the track, and again at depth so short ticks cannot qualify.
    tail = max(1, round(16 * sy))
    mask = (
        (strong[:height].mean(0) >= 0.6) & (strong[height:].mean(0) >= 0.6) & (strong[-tail:].mean(0) >= 0.6)
    )
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    for start, end in edges.reshape(-1, 2):
        # Fractional capture scales can spread a two-point line over three pixels.
        if end - start <= max(2, math.ceil(2 * sx)):
            yield float((side + (start + end) / 2) / sx)


def track_zero(track, zero, sx):
    """If a thin dark divider covers the zero tick, use its track-facing edge."""
    x = round(zero * sx)
    radius = max(1, round(1.5 * sx))
    if x < 2 * radius or x + 2 * radius >= track.shape[1]:
        return None
    strip = track[:, x - 2 * radius : x + 2 * radius + 1]
    profile = np.median(strip.mean(axis=2), axis=0)
    trough = radius + int(profile[radius:-radius].argmin())
    if min(profile[trough - radius], profile[trough + radius]) - profile[trough] >= 12:
        return (x - 2 * radius + trough + 1) / sx
    return None


def anchor_playhead(ruler, row, obs, image, fields):
    """Pair a visible time zero with one unambiguous, independently measured position."""
    if ruler.step <= 0 or row[0][1].value != 0 or row[0][1].frames is not None:
        return ruler
    frame = obs["window_frame"]
    sx, sy = image.width / frame["w"], image.height / frame["h"]
    top = round((ruler.cross - frame["y"]) * sy)
    height = max(1, round(median(box["h"] for box, _ in row) * sy))
    bottom = min(image.height, top + height + round(80 * sy))
    if bottom - top - height < 48 * sy:
        return ruler
    band = np.asarray(image.crop((0, top, image.width, bottom)).convert("RGB"), dtype=np.float32)
    zero = ruler.ticks[0][1]
    divider = track_zero(band[height:], zero - frame["x"], sx)
    if divider is not None and tick_position(image, frame, row[0][0], "x") is None:
        zero = divider + frame["x"]
    # At zero a playhead can merge with the track divider. The position
    # fixes the origin only; retain the tick slope until a second anchor exists.
    if divider is not None and len(fields) == 1 and fields[0][1] == 0:
        control = next((i for i, candidate in table(obs).items() if candidate is fields[0][0]), None)
        x = divider + frame["x"]
        return replace(ruler, origin=x, playhead=Playhead(0, x, ruler.step, control))
    matches = []
    for offset in playhead_lines(band, height, sx, sy):
        x = frame["x"] + offset
        if x - zero < 24:
            continue  # Too little separation to constrain scale to useful precision.
        if any(
            box
            and box["w"] <= 6
            and box["x"] - 1 <= x <= box["x"] + box["w"] + 1
            and box["y"] <= ruler.cross + height / sy
            and box["y"] + box["h"] >= ruler.cross + 48
            for box in (n.get("frame") for n in nodes(obs) if not n.get("hidden"))
        ):
            continue  # AX-backed separators/controls are not the canvas playhead.
        for node, seconds in fields:
            if seconds > 0 and abs((x - zero) / seconds / ruler.step - 1) <= 0.12:
                matches.append((x, node, seconds))
    if len(matches) != 1:
        return ruler
    x, node, seconds = matches[0]
    control = next((i for i, candidate in table(obs).items() if candidate is node), None)
    head = Playhead(seconds, x, ruler.step, control)
    return replace(ruler, origin=zero, step=(x - zero) / seconds, playhead=head)


def detect_rulers(obs, *, fps=None, image=None):
    """Fit complete visible rows and columns. Never rescue a bad row by picking two of its labels."""
    if not complete_tree(obs):
        return []
    frame = obs.get("window_frame")
    if not frame or not frame["w"] or not frame["h"]:
        return []
    index = {node["idx"]: node for node in nodes(obs) if "idx" in node}
    visible = []
    for node in nodes(obs):
        box = node.get("frame")
        if not box or node.get("hidden") or box["w"] <= 0 or box["h"] <= 0:
            continue
        if node["role"] not in {"AXStaticText", "AXLabel", "AXTextField", "AXWindow", "AXPopUpButton"}:
            continue
        if any(
            box[k] < frame[k] or box[k] + box[d] > frame[k] + frame[d] for k, d in (("x", "w"), ("y", "h"))
        ):
            continue
        if out_of_view(node, index) or any(p.get("hidden") for p in parent_chain(node, index)):
            continue
        visible.append(node)
    fps, duration = time_metadata(obs, visible, fps)
    texts = []
    for node in visible:
        if node["role"] not in {"AXStaticText", "AXLabel"}:
            continue
        text = label_text(node)
        if not text and node.get("value") is not None:
            text = str(node["value"])
        if text:
            texts.append((node["frame"], parse_label(text, fps)))
    if sum(label is not None for _, label in texts) < 2:
        return []
    if image is None:
        image = decode_image(obs.get("window_b64"))
    size = obs.get("window_image_size")
    if image and size and image.size != (size["w"], size["h"]):
        image = None
    fields = position_fields(visible, index, fps) if image else []
    rulers = []
    for axis, cross in (("x", "y"), ("y", "x")):
        pending = sorted(texts, key=lambda item: item[0][cross], reverse=True)
        while pending:
            row = [pending.pop()]
            while pending and pending[-1][0][cross] - row[0][0][cross] <= ALIGN_PT:
                row.append(pending.pop())
            row.sort(key=lambda item: item[0][axis])
            # Captions outside the run are common. Interleaved text invalidates it.
            numeric = [i for i, (_, label) in enumerate(row) if label]
            if len(numeric) >= 2:
                run = row[numeric[0] : numeric[-1] + 1]
                if ruler := fit_row(run, axis, frame, image, fps, duration):
                    if axis == "x" and ruler.unit == "time" and fields:
                        ruler = anchor_playhead(ruler, run, obs, image, fields)
                    rulers.append(ruler)
    return sorted(
        rulers,
        key=lambda r: (r.playhead is not None, len(r.ticks) >= 3, r.anchors, len(r.ticks)),
        reverse=True,
    )


def nearby_rulers(rulers, point, start=None):
    """Use a nearby scale only along the drag direction. A hover can have both axes."""
    found = {}
    for ruler in rulers:
        i = 0 if ruler.axis == "x" else 1
        if start and abs(point[i] - start[i]) < 2 * abs(point[1 - i] - start[1 - i]):
            continue
        first, last = ruler.ticks[0][1], ruler.ticks[-1][1]
        interval = (last - first) / (len(ruler.ticks) - 1)
        distance = abs(point[1 - i] - ruler.cross)
        if distance > 120 or not first - interval <= point[i] <= last + interval:
            continue
        if ruler.axis not in found or distance < found[ruler.axis][0]:
            found[ruler.axis] = (distance, ruler)
    return [ruler for _, ruler in found.values()]
