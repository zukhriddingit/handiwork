"""Private replay evidence for ruled media. All distances are logical window points."""

import math

import numpy as np

from handiwork_core.grounding.hybrid_grounder import (
    Target,
    center,
    complete_tree,
    decode_image,
    drag_hit,
    holds_point,
    nodes,
    pixels,
    window,
)
from handiwork_core.grounding.ruled_item import border_centers, borders
from handiwork_core.grounding.ruler import detect_rulers, playhead_lines, tick_position


def ring(image, frame, point, *, expanded=False):
    """Fit a bright rim enclosing a dark center. Sample rays so the top of a
    pulsing handle can be clipped by its track. Never correlate the thumbnail.
    """
    sx, sy = image.width / frame["w"], image.height / frame["h"]
    x, y = point[0] - frame["x"], point[1] - frame["y"]
    if min(x, y, frame["w"] - x, frame["h"] - y) < 17:
        return None
    # Sub-point centers within four points of the learned mark.
    offsets = np.arange(-4, 4.1, 0.5)
    dx, dy = np.meshgrid(offsets, offsets)
    # Allow two and a half points of motion plus half a fit bin.
    # Keep the broad fit on a stable horizontal grid as the aim moves.
    if expanded:
        x = round(x * 2) / 2
    valid = dx**2 + dy**2 <= (2.75**2 if expanded else 16)
    cx, cy = x + dx[valid], y + dy[valid]
    angles = np.arange(24) * (math.pi / 12)
    radii = np.arange(2, 12.5, 0.5)[:, None]
    cols = ((cx[:, None, None] + radii * np.cos(angles)) * sx).astype(int)
    rows = ((cy[:, None, None] + radii * np.sin(angles)) * sy).astype(int)
    gray = np.asarray(image.convert("L"))
    profiles = gray[rows, cols].astype(np.int16)
    # A sharp local peak against both the interior and the exterior, over
    # most of a circle. A solid disk, stripe or two crossing lines fail.
    # Sample contrast 2 pt away, or 3.5 pt for the thick phase (11–17 pt diameter).
    flank = 7 if expanded else 4
    rim = profiles[:, flank:-flank]
    contrast = np.minimum(rim - profiles[:, : -2 * flank], rim - profiles[:, 2 * flank :])
    strength = np.clip(contrast, 0, 100).mean(axis=2)
    strength[(profiles[:, 0] < 70).mean(axis=1) < 0.9] = 0
    if expanded:
        # Wider flanks can straddle a thick rim off-axis and hallucinate
        # a smaller circle. Use them only for the broad phase.
        strength[:, radii[flank:-flank, 0] < 7.5] = 0
    i, j = np.unravel_index(strength.argmax(), strength.shape)
    if strength[i, j] < 50 or (contrast[i, j] > 40).mean() < 0.54:
        return None
    radius = float(radii[j + flank, 0])
    return dict(
        x=float(cx[i]) + frame["x"] - radius, y=float(cy[i]) + frame["y"] - radius, w=radius * 2, h=radius * 2
    )


def pulse_ring(image, frame, point):
    narrow = ring(image, frame, point)
    broad = ring(image, frame, point, expanded=True)
    if narrow and broad and broad["w"] > narrow["w"] and math.dist(center(narrow), center(broad)) > 1:
        return min((narrow, broad), key=lambda box: math.dist(center(box), point))
    return narrow or broad


def rim_centre(obs, box):
    """hw-weekly-25 s12: a tooltip occluder clipped the hover diff, so the
    mark's centre sat 4.3 pt off the handle, on the rim of its small phase.
    The pulse then changed the pixels under that press and the dispatch
    check refused it. Grip the fitted centre of the one rim inside the
    mark instead, before consent. Within 2 pt the mark's own centre already
    passes the pulse check and is kept.
    """
    image = decode_image(obs.get("window_b64"))
    frame = obs.get("window_frame")
    mark = center(box)
    # Only a ring's own diff box (at most 19.2 pt on real screens) over no
    # control. A larger reveal is a panel or icon, never re-aimed (Gemini r24).
    if not image or not frame or max(box["w"], box["h"]) > LEGACY_DIFF_MAX or drag_hit(obs, *mark):
        return None
    found = pulse_ring(image, frame, mark)
    for _ in range(3):
        # A seed off the rim biases the fit. Refit at the found centre.
        if not found:
            return None
        again = pulse_ring(image, frame, center(found))
        if not again:
            return None  # A fit that does not hold at its own centre is no rim.
        if math.dist(center(again), center(found)) < 0.25:
            break
        found = again
    x, y = center(found)
    if (
        not holds_point(box, x, y) or not RING_BAND[0] - 0.5 <= found["w"] <= RING_BAND[1] + 0.5
        # The mark must already be on this handle, not merely near it.
        or not 2 < math.dist(mark, (x, y)) <= found["w"] / 2
        or drag_hit(obs, x, y)
    ):
        return None
    return x, y


def ring_at(obs, point):
    image = decode_image(obs.get("window_b64"))
    return pulse_ring(image, window(obs), point) if image else None


RING_BAND = (11, 18)
# The longest side of any real legacy ring diff box is 19.2 pt (hw-weekly-11
# and 22): the 18 pt phase plus its antialiased halo. Allow a margin.
LEGACY_DIFF_MAX = 24


def ring_limits(size):
    """Shotcut pulses the handle between scale 1 and 1.5, so real fits span
    11 to 18 pt. Any capture in that band can be at either extreme.
    """
    if RING_BAND[0] <= size <= RING_BAND[1]:
        return RING_BAND
    return 0.7 * size, 1.15 * size


def fits_ring(box, learned, sizes=None, *, legacy=False):
    # Allow half a fit bin for rounding. A sampled range is more evidence,
    # so it may only widen the envelope, never narrow it.
    if legacy:
        # A legacy diff box spans the pulse, not the rim: 17.6 x 15.2 pt for
        # a fitted 15 pt rim (hw-weekly-14), and 15.2 x 12.8 or 19.2 x 16.8 pt
        # for one handle's 12 and 17 pt phases (hw-weekly-7). The shorter side
        # tracks the rim. It never proves a fit outside the band, and an
        # elongated box is not a ring's diff at all.
        if max(learned) > LEGACY_DIFF_MAX:
            return False
        learned = [min(learned)] * 2
    for axis, size in zip("wh", learned, strict=True):
        low, high = ring_limits(size)
        if sizes:
            low, high = min(low, sizes[0]), max(high, sizes[1])
        if legacy:
            # Clamp last, so a sampled range cannot widen past the band.
            low, high = max(low, RING_BAND[0]), min(high, RING_BAND[1])
        if low > high or not low - 0.5 <= box[axis] <= high + 0.5:
            return False
    return True


def pulse_range(hover, baseline, point, proof):
    samples = []
    for when, obs in hover.pulse_samples or ():
        if not complete_tree(obs):
            continue
        box = new_ring(baseline, obs, point)
        if box and inside_corner(center(box), point, proof):
            samples.append((when, box["w"]))
    # A single phase, even repeated, says nothing about the opposite extreme.
    proof.pop("ring_range", None)
    sizes = {size for _, size in samples}
    if sizes and max(sizes) - min(sizes) >= 2 and samples[-1][0] - samples[0][0] >= 0.6:
        sizes.update(proof["ring_size"])
        proof["ring_range"] = [min(sizes), max(sizes)]


RIM_CHROMA = 24  # attempt 30 s13 and hw-weekly-7's phases differ by at most 5 in rim chroma


def rim_chroma(image, frame, box):
    """The colour of a fitted ring's rim, without its brightness: the mean of the brighter 40% of
    the pixels within 1.5 pt of the fitted radius, less that mean's own grey level. Two pulse
    phases of one handle keep it; a ring recoloured at the same luminance does not (Gemini r28)."""
    sx, sy = image.width / frame["w"], image.height / frame["h"]
    cx, cy = center(box)
    radius = box["w"] / 2
    x, y = (cx - frame["x"]) * sx, (cy - frame["y"]) * sy
    reach = round((radius + 3) * max(sx, sy))
    bounds = (round(x) - reach, round(y) - reach, round(x) + reach + 1, round(y) + reach + 1)
    if bounds[0] < 0 or bounds[1] < 0 or bounds[2] > image.width or bounds[3] > image.height:
        return None
    patch = np.asarray(image.convert("RGB").crop(bounds), dtype=np.float32)
    rows, cols = np.mgrid[bounds[1] : bounds[3], bounds[0] : bounds[2]]
    rim = np.abs(np.hypot((cols - x) / sx, (rows - y) / sy) - radius) <= 1.5
    pixels = patch[rim]
    if len(pixels) < 8:
        return None
    level = pixels.mean(axis=1)
    bright = pixels[level >= np.percentile(level, 60)].mean(axis=0)
    return bright - bright.mean()


def ring_context_matches(sample, final, frame, aim):
    """Only the pulsing rim may change, never the grip core or adjacent track."""
    if not sample or not final or sample.size != final.size:
        return False
    x, y = pixels(frame, sample.size, *aim)
    sx, sy = sample.width / frame["w"], sample.height / frame["h"]
    dx, dy = round(18 * sx), round(18 * sy)
    bounds = x - dx, y - dy, x + dx, y + dy
    a, b = (np.asarray(view.crop(bounds), dtype=np.int16) for view in (sample, final))
    rows, cols = np.ogrid[-dy:dy, -dx:dx]
    radius = np.hypot(cols / sx, rows / sy)
    changed = np.abs(a - b).max(axis=2) > 24
    return not changed[radius <= 2].any() and changed[radius >= 12].mean() <= 0.01


def new_ring(baseline, obs, point):
    image = decode_image(obs.get("window_b64"))
    before = decode_image(baseline.get("window_b64"))
    frame = window(obs)
    if not image or not before or before.size != image.size or frame != baseline.get("window_frame"):
        return None
    return revealed_rim(before, image, frame, point)


def revealed_rim(before, image, frame, point):
    """new_ring on decoded images: a rim near `point` in `image` only."""
    box = pulse_ring(image, frame, point)
    if not box or pulse_ring(before, frame, point):
        return None
    if math.dist(center(box), point) > 1 and ring(before, frame, center(box), expanded=True):
        return None
    bounds = (
        *pixels(frame, image.size, box["x"], box["y"]),
        *pixels(frame, image.size, box["x"] + box["w"], box["y"] + box["h"]),
    )
    a, b = (np.asarray(view.crop(bounds), dtype=np.int16) for view in (before, image))
    # A one-level change across the fitting threshold cannot create a handle.
    return box if (np.abs(a - b).max(axis=2) > 24).mean() >= 0.15 else None


def edge(image, frame, point, approach):
    """A filled item ending in empty track. Sample down the side, below
    thumbnail seams that look like a second cut near the rounded corner.
    """
    sx, sy = image.width / frame["w"], image.height / frame["h"]
    x, y = point[0] - frame["x"], point[1] - frame["y"]
    depth = y + (50 if approach else 33)
    top, bottom = round((depth - 13) * sy), round((depth + 13) * sy)
    if top < 0 or bottom > image.height or not 24 < x < frame["w"] - 24:
        return None
    strip = np.asarray(image.crop((0, top, image.width, bottom)), dtype=np.int16)
    positions = [p / sx for p in border_centers(borders(strip), sx)]
    candidates = [p for p in positions if abs(p - x) <= (14 if approach else 4)]
    if len(candidates) != 1:
        return None
    p = candidates[0]
    # The same outline must continue up to the grip. A lower track's
    # unrelated edge is no evidence of an item at the approved height.
    start = y + 10 if approach else y - 6
    # Require a continuous edge from the near body to the sampling strip.
    # A compact empty row must not borrow the edge of the next track.
    rows = range(round(start * sy), top, max(1, round(9 * sy))) if approach else [round(start * sy)]
    for row in rows:
        side = np.asarray(image.crop((0, row, image.width, row + round(12 * sy))), dtype=np.int16)
        if not any(abs(column / sx - p) <= 2 for column in borders(side)):
            return None
    inside = strip[:, round((p - 10) * sx) : round((p - 4) * sx)]
    outside = strip[:, round((p + 4) * sx) : round((p + 12) * sx)]
    empty = np.median(outside, axis=(0, 1))
    if (np.abs(outside - empty).max(axis=2) > 16).mean() > 0.05:
        return None
    if (np.abs(inside - empty).max(axis=2) >= 24).mean() < 0.7:
        return None
    stroke = strip[:, round((p - 2) * sx) : round((p + 2) * sx)]
    return p, positions, np.median(stroke, axis=0).max(axis=0), empty


def top_border(image, frame, zero, right, y):
    """The upper outline spans the item, including the region left of the thumbnail."""
    sx, sy = image.width / frame["w"], image.height / frame["h"]
    start, end = max(0, round((y - 15) * sy)), min(image.height, round((y + 4) * sy))
    left, stop = max(0, round((zero + 8) * sx)), min(image.width, round((right - 12) * sx))
    if stop <= left or end - start < 2:
        return None
    strip = image.crop((left, start, stop, end))
    lines = borders(np.asarray(strip, dtype=np.int16).transpose(1, 0, 2))
    rows = border_centers(lines, sy)
    return (start + rows[0]) / sy if len(rows) == 1 else None


def outside_matches(image, frame, right, cross, empty):
    # A second flat item at a cut can be just as uniform as empty track.
    # Compare the outside flank to the exposed canvas beside the ruler.
    sx, sy = image.width / frame["w"], image.height / frame["h"]
    sample = image.crop(
        (round((right + 4) * sx), round((cross + 4) * sy), round((right + 12) * sx), round((cross + 14) * sy))
    )
    if np.abs(np.median(np.asarray(sample), axis=(0, 1)) - empty).max() > 16:
        return False
    # A flat adjacent clip can match the ruler. Also require the same empty
    # canvas farther along the track, beyond the immediate flank.
    if right + 26 > frame["w"] or cross + 50 > frame["h"]:
        return False
    track = image.crop((
        round((right + 18) * sx), round((cross + 38) * sy),
        round((right + 26) * sx), round((cross + 50) * sy),
    ))
    return np.abs(np.median(np.asarray(track), axis=(0, 1)) - empty).max() <= 8


def guide_at_edge(image, frame, cross, x, approach, *, coincident=False):
    # A guide independent of the AX position can merge with the outline.
    sx, sy = image.width / frame["w"], image.height / frame["h"]
    row = round(cross * sy)
    band = image.crop((0, row, image.width, row + round(96 * sy)))
    lines = playhead_lines(np.asarray(band, dtype=np.float32), round(16 * sy), sx, sy)
    return any(
        abs(line - x) <= (14 if approach else 4) and not (coincident and abs(line - x) <= 1)
        for line in lines
    )


def learn_edge(obs, point, *, approach, source=None, ring_only=False, alignment=None, trimmed=None):
    image = decode_image(obs.get("window_b64"))
    if not image:
        return None
    frame = window(obs)
    result = edge(image, frame, point, approach)
    if not result:
        return None
    x, positions, color, empty = result
    if not approach and point[0] - frame["x"] > x:
        return None
    reference = source or alignment
    if alignment:
        old = alignment["frame"]
        if (
            frame["w"] != old["w"] or abs(frame["h"] - old["h"]) > 1
            # A shifted subpixel outline can strengthen one channel
            # (weekly-14 red 143 -> 199). Bound the RMS over all three.
            or not alignment.get("stroke") or np.mean((color - alignment["stroke"]) ** 2) > 35**2
            or "empty" not in alignment or np.abs(empty - alignment["empty"]).max() > 16
        ):
            return None
    match = None
    for ruler in replay_rulers(obs, image, reference):
        if ruler.axis != "x" or ruler.unit != "time" or not 12 <= point[1] - ruler.cross <= 140:
            continue
        zero = ruler.origin - frame["x"]
        if x - zero < 24 or not any(abs(p - zero) <= 3 for p in positions):
            continue
        head = ruler.playhead
        if not head or abs(head.x - frame["x"] - x) <= (14 if approach else 4):
            continue
        # A snapped edit can leave a guide exactly on the outline. Require
        # an independent ring or a measured trim with matching duration.
        if trimmed is not None and (ruler.duration != trimmed or head.seconds != 0):
            continue
        if guide_at_edge(
            image, frame, ruler.cross - frame["y"], x, approach, coincident=ring_only or trimmed is not None
        ):
            continue
        # A prior trim can reproject stale AX labels after the playhead
        # returns to zero. It cannot supply the new playhead or scale.
        if alignment and (
            # At zero a hidden tick can change the fitted pitch by 4.5%.
            not alignment.get("scale") or abs(ruler.step / alignment["scale"] - 1) > 0.05
            or abs(zero - alignment["origin"]) > 2
            or abs(ruler.cross - frame["y"] - (alignment["cross"] - alignment["frame"]["y"])) > 2
        ):
            continue
        if source and not ruler_matches(ruler, frame, source):
            continue
        if not outside_matches(image, frame, x, ruler.cross - frame["y"], empty):
            continue
        y = point[1] - frame["y"]
        top = top_border(image, frame, zero, x, y) if approach else None
        if approach and top is None:
            continue
        if match is not None:
            return None
        match = dict(
            # Keep the original AX reference for the pre-dispatch recheck
            # when this measured correction also needed reprojection.
            frame=reference["frame"] if reference else frame,
            cross=reference["cross"] if reference else ruler.cross,
            origin=zero,
            scale=ruler.step,
            head=head.seconds,
            approach=approach,
            ring_only=ring_only,
            edge=x,
            inset=point[0] - frame["x"] - x,
            top=top,
            stroke=color.tolist(),
            empty=empty.tolist(),
        )
    return match


def matching_edge(image, frame, point, proof):
    """A tooltip may cover ruler labels during a dwell. The item must stay put."""
    old = proof["frame"]
    # Qt can round the bottom of the window by one point. The ruler,
    # stroke, origin and empty flank must still match in logical points.
    if not image or proof.get("head") is None or frame["w"] != old["w"] or abs(frame["h"] - old["h"]) > 1:
        return None
    right = frame["x"] + proof["edge"]
    approach = proof["approach"]
    if guide_at_edge(
        image, frame, proof["cross"] - old["y"], proof["edge"], approach,
        coincident=proof.get("ring_only", False) or "trimmed" in proof,
    ):
        return None
    result = edge(image, frame, (right, point[1]), approach)
    if not result:
        return None
    x, positions, color, empty = result
    # Use the independently anchored trim target when available. Even a
    # few points of drift can represent several frames on a zoomed-out axis.
    reference = proof.get("trim_target", proof["edge"]) if approach else proof["edge"]
    # Bound alignment by time even on a zoomed-out timeline. No one-point floor.
    precision = 0.07
    tolerance = min(1.5 if "trim_target" in proof else 2.5, abs(proof["scale"]) * precision)
    if abs(x - reference) > (tolerance if approach else 3) or np.mean((color - proof["stroke"]) ** 2) > 35**2:
        return None
    if not outside_matches(image, frame, x, proof["cross"] - old["y"], empty):
        return None
    if "empty" in proof and np.abs(empty - proof["empty"]).max() > 16:
        return None
    if not any(abs(p - proof["origin"]) <= 3 for p in positions):
        return None
    y = point[1]
    if approach:
        top = top_border(image, frame, proof["origin"], x, y - frame["y"])
        expected_top = proof.get("top", y - frame["y"] - 6)
        if top is None or expected_top is None or abs(top - expected_top) > 3:
            return None
        y = frame["y"] + top + proof.get("down", 6)
    return frame["x"] + x + proof["inset"], y


def inside_corner(point, corner, proof):
    """The resolved corner includes the learned horizontal and vertical inset."""
    # Only a re-grip of an already verified handle can be inside the item.
    # Its expected inset is fixed before fitting, just like the corner's.
    limit = 48 if proof.get("interior") else 14
    return (
        corner[0] - proof["inset"] > point[0] >= corner[0] - proof["inset"] - limit
        and corner[1] - proof.get("down", 6) < point[1] <= corner[1] - proof.get("down", 6) + 15
        and math.dist(point, corner) <= 2.5
    )


def ruler_matches(ruler, frame, proof):
    return (
        ruler.unit == "time"
        and ruler.axis == "x"
        and abs(ruler.cross - frame["y"] - (proof["cross"] - proof["frame"]["y"])) <= 2
        and abs(ruler.origin - frame["x"] - proof["origin"]) <= 2
        and abs(ruler.step / proof["scale"] - 1) <= 0.01
        and ruler.playhead
        and ruler.playhead.seconds == proof["head"]
        and ("trimmed" not in proof or ruler.duration == proof["trimmed"])
    )


def locate_edge(obs, point, proof):
    """Keep the original grip inset. A missing ruler, snap guide or edge is a miss."""
    image = decode_image(obs.get("window_b64"))
    frame = window(obs)
    located = matching_edge(image, frame, point, proof)
    if not located:
        return None
    matches = [r for r in replay_rulers(obs, image, proof) if ruler_matches(r, frame, proof)]
    if len(matches) != 1:
        return None
    right = located[0] - proof["inset"]
    return located if abs(matches[0].playhead.x - right) > (14 if proof["approach"] else 4) else None


def visual_ticks(view, ruler, image):
    """Count independent tick positions. A divider can hide the zero tick,
    but only with visible text there and another real tick away from zero.
    """
    frame = window(view)
    confirmed = set()
    for node in nodes(view):
        box = node.get("frame")
        if not box or node.get("hidden") or node["role"] not in {"AXStaticText", "AXLabel"}:
            continue
        if abs(box["y"] - ruler.cross) > 2:
            continue
        line = tick_position(image, frame, box, "x")
        for _, x in ruler.ticks:
            if not 0 <= box["x"] - x <= 6:
                continue
            if line is not None and abs(line - x) <= 1:
                confirmed.add(x)
            elif abs(x - ruler.origin) <= 2 and ruler.playhead:
                left, top = pixels(frame, image.size, box["x"], box["y"])
                right, bottom = pixels(frame, image.size, box["x"] + box["w"], box["y"] + box["h"])
                gray = np.asarray(image.crop((left, top, right, bottom)).convert("L"))
                if gray.size and (np.ptp(gray, axis=0) > 40).mean() > 0.4:
                    confirmed.add(x)
    return len(confirmed) >= max(2, len(ruler.ticks) // 2)


def replay_rulers(obs, image, proof):
    if not complete_tree(obs):
        return
    live = detect_rulers(obs, image=image)
    for ruler in live:
        if ruler.playhead and ruler.playhead.seconds == 0 and not visual_ticks(obs, ruler, image):
            continue
        yield ruler
    if not proof or not obs.get("ax_tree_json"):
        return
    frame, old = window(obs), proof["frame"]
    dx, dy = frame["x"] - old["x"], frame["y"] - old["y"]
    if not (dx or dy):
        return
    for ruler in live:
        if ruler.unit != "time" or ruler.axis != "x":
            continue
        if (
            ruler.anchors
            or ruler.playhead
            or abs(ruler.cross - proof["cross"]) > 2
            or abs(ruler.origin - old["x"] - proof["origin"]) > 2
        ):
            return
    shifted = []
    for node in nodes(obs):
        box = node.get("frame")
        if box and node["role"] in {"AXStaticText", "AXLabel"} and abs(box["y"] - proof["cross"]) <= 2:
            node = node | {"frame": box | dict(x=box["x"] + dx, y=box["y"] + dy)}
        shifted.append(node)
    view = obs | {"ax_tree_json": obs["ax_tree_json"] | {"nodes": shifted}}
    for ruler in detect_rulers(view, image=image):
        if (ruler.axis == "x" and ruler.unit == "time" and ruler.playhead
                and ruler.anchors and visual_ticks(view, ruler, image)):
            yield ruler


def snapped_target(proof, trim):
    """The demonstrated snap, not an attempted release, fixes the duration."""
    if not trim or trim["approach"] or not trim.get("head") or trim["head"] != proof.get("trimmed"):
        return None
    aim = trim["origin"] + trim["head"] * trim["scale"]
    if (
        abs(proof["edge"] - aim) <= min(1.5, abs(proof["scale"]) * 0.07)
        and abs(proof["origin"] - trim["origin"]) <= 1
        and abs(proof["cross"] - proof["frame"]["y"] - (trim["cross"] - trim["frame"]["y"])) <= 2
    ):
        return proof | {"trim_target": aim}
    return None


def regrip_landing(source, landing, hover, baseline, frame, point, learned):
    """The parts of a regrip proof that no later hover can change."""
    x, y = point
    return not (
        not landing or not landing.edge or landing.visible_edge or landing.item
        or landing.frame != frame or not source.get("ring_only")
        or source.get("top") is None or not source.get("ring_size")
        or not learned.get("duration") or not complete_tree(baseline)
        or abs(landing.edge[0] - frame["x"] - learned["landed_x"]) > 2
        or math.dist(landing.edge, (hover.x, hover.y)) > 4
        or not landing.release[0] < x < landing.grip[0]
        or not -48 <= x - frame["x"] - source["edge"] < -14
        or abs(landing.grip[1] - y) > 4
    )


def landed_ring_aim(landing, frame, learned):
    """hw-weekly-25: where a handle gripped by its revealed mark should be,
    from this episode's measured landing and the learned ring offset from
    the landed edge. The height stays window-relative: the track does not
    move with a stopped-short drag.
    """
    return landing.edge[0] + learned["x"] - learned["landed_x"], frame["y"] + learned["y"]


def landed_ring_seeds(aim, learned):
    """Where landed_ring fits: around the aim, and across a learned box."""
    spread = (-3, 0, 3) if learned.get("box") else (0,)
    return [(aim[0] + sx, aim[1] + sy) for sx in spread for sy in spread]


def landed_ring(baseline, shown, aim, learned):
    """The one rim newly revealed near `aim`. A mark learned from a clipped
    diff box (an older skill) may be off the rim's centre, so the centre
    need only lie inside that learned box. Otherwise it must be within
    2.5 pt. Two different rims are ambiguous and refused.
    """
    frame = window(shown)
    image = decode_image(shown.get("window_b64"))
    before = decode_image(baseline.get("window_b64"))
    if not image or not before or before.size != image.size or frame != baseline.get("window_frame"):
        return None
    box = learned.get("box")

    def near(found):
        dx, dy = (a - b for a, b in zip(center(found), aim, strict=True))
        if box:
            return abs(dx) <= box[0] / 2 and abs(dy) <= box[1] / 2
        return math.hypot(dx, dy) <= 2.5

    rims = []
    for seed in landed_ring_seeds(aim, learned):
        found = revealed_rim(before, image, frame, seed)
        # Refit once at the found centre: a seed off the rim biases the fit.
        for _ in range(2):
            if not found:
                break
            again = revealed_rim(before, image, frame, center(found))
            if not again:
                # At its own centre the rim was already there (or is not
                # one): never a candidate, so it cannot make a real new
                # rim ambiguous (Gemini r24).
                found = None
                break
            if math.dist(center(again), center(found)) < 0.25:
                break
            found = again
        # Fits of one rim from different seeds can differ by a bin or
        # two. Distinct handles are at least a ring's width apart.
        if found and near(found) and not any(math.dist(center(found), center(r)) <= 3 for r in rims):
            rims.append(found)
    return rims[0] if len(rims) == 1 else None


def verified_regrip(source, landing, hover, baseline, shown, point, learned):
    """Run the same proof on the learning pair and each live hover pair.
    A hidden handle has a measured edge but no predicted grip. Verify both
    that edge and a newly visible rim enclosing the actual recorded press.
    """
    frame = window(shown)
    x, y = point
    along = x - frame["x"]
    if not regrip_landing(source, landing, hover, baseline, frame, point, learned):
        return None
    box = new_ring(baseline, shown, point)
    if not box or math.dist(center(box), point) > 2:
        return None
    size = learned.get("diameter", box["w"])
    # Opposite pulse phases can span the full 1.5x range. Also
    # require the size to agree with the previously verified handle.
    # Store the same limits so dispatch never widens past this check.
    limits = list(ring_limits(size))
    if not fits_ring(box, source["ring_size"]) or not fits_ring(box, [size, size], limits):
        return None
    proof = source | dict(
        interior=True, trimmed=learned["duration"], inset=along - source["edge"],
        down=y - frame["y"] - source["top"], aim=point, ring_range=limits,
    )
    corner = locate_edge(shown, point, proof)
    if not corner or math.dist(corner, point) > 1 or not inside_corner(center(box), corner, proof):
        return None
    return proof, box


def verified_direct_regrip(source, landing, shown, after, point, learned, effect, offset):
    """hw-weekly-29 s13: the learner pressed a hover-only handle where the stopped-short ring drag
    measured it had landed, with no hover first, so no learning look shows the ring there. Accept
    the press as a regrip of that handle only if:

    - the press is the measured landing (`regrip_landing`: this episode's edge and duration, inside
      the trimmed item, on the ring drag's track) and nothing there is a control;
    - the press-time capture shows no ring there yet (hover-only: a replay must reveal it), and it
      or the look after the drag shows the same item end, ruler, playhead and duration the ring
      drag left at the learned inset (`locate_edge`);
    - the drag moved that handle: its own landing kept the duration and moved along the drag, and
      the look after it shows one newly revealed rim of the learned ring size on the track
      between its release and the press.

    Replay then reveals the ring at its own measured landing and grips the live rim's centre
    (`retry_ring_target`), with the learned ring size and every identity check.
    """
    frame = window(shown)
    x, y = point
    # The press stands in for the hover the hover-revealed regrip compares the landing with.
    if not regrip_landing(source, landing, Target(*point), shown, frame, point, learned):
        return None
    if ring_at(shown, point) or drag_hit(shown, x, y) or drag_hit(shown, x + offset["dx"], y + offset["dy"]):
        return None
    size = learned["diameter"]
    limits = list(ring_limits(size))
    proof = source | dict(
        interior=True, trimmed=learned["duration"], inset=x - frame["x"] - source["edge"],
        down=y - frame["y"] - source["top"], aim=point, ring_range=limits,
    )
    if not after or window(after) != frame:
        return None
    # The pointer left on the clip can raise its tooltip over the item's end in the press-time
    # capture (attempt 29). The look after the drag then shows the same end, ruler, playhead and
    # duration at the press: the drag kept them.
    for look in (shown, after):
        corner = locate_edge(look, point, proof)
        if corner and math.dist(corner, point) <= 1 and inside_corner(point, corner, proof):
            break
    else:
        return None
    if (
        not effect or not effect.edge or effect.item or effect.visible_edge or not effect.ruler
        or effect.ruler.duration != learned["duration"]
        or (effect.edge[0] - landing.edge[0]) * offset["dx"] <= 0
    ):
        return None
    before, image = decode_image(shown.get("window_b64")), decode_image(after.get("window_b64"))
    if not before or not image or before.size != image.size:
        return None
    release = x + offset["dx"]
    rims = []
    for seed in np.arange(min(release, x), max(release, x) + 0.1, 2.0):
        found = refit_rim(before, image, frame, (float(seed), y))
        if found and not any(math.dist(center(found), center(r)) <= 3 for r in rims):
            rims.append(found)
    if len(rims) != 1:
        return None
    rim = rims[0]
    cx, cy = center(rim)
    if (
        not fits_ring(rim, source["ring_size"]) or not fits_ring(rim, [size, size], limits)
        or abs(cy - y) > 4 or not min(release, x) - rim["w"] / 2 <= cx <= max(release, x)
        # The handle moved with the drag, by more than its radius: a rim still at the press (even
        # a pixel along) is not its landing (Gemini r27).
        or (cx - x) * math.copysign(1, offset["dx"]) < rim["w"] / 2
    ):
        return None
    return proof, rim


def refit_rim(before, image, frame, seed):
    """`revealed_rim` refitted at its own centre (as `landed_ring` does): a seed off the rim fits
    it off-centre and smaller (attempt 29: a seed 5 pt off gave 10 pt at +1.5 pt, the refit 12 pt
    centred). A rim that at its own centre was already there is none (Gemini r27)."""
    found = revealed_rim(before, image, frame, seed)
    for _ in range(2):
        if not found:
            return None
        again = revealed_rim(before, image, frame, center(found))
        if not again:
            return None
        if math.dist(center(again), center(found)) < 0.25:
            break
        found = again
    return found


def direct_corner(entry, trim):
    """A demonstrated press without a hover. Learn its actual offsets only
    when the previous drag snapped the edge and this drag changed the
    interior without changing the duration.
    """
    landed, effect = trim.landing, entry.landing
    if (
        not landed or not landed.visible_edge or not landed.snapped or not landed.ruler
        or not landed.ruler.playhead or not landed.ruler.duration
        or landed.ruler.playhead.seconds != landed.ruler.duration
        or not effect or not effect.ruler or effect.ruler.duration != landed.ruler.duration
        or not effect.edge or effect.visible_edge or effect.item or effect.estimated_grip
        or entry.action.get("modifiers")
        or trim.observation.get("window_number") != entry.observation.get("window_number")
        or landed.frame != effect.frame
    ):
        return None
    x, y = effect.grip
    if not (effect.release[0] < x and effect.edge[0] < x):
        return None
    proof = learn_edge(entry.observation, (x, y), approach=True, trimmed=landed.ruler.duration)
    if not proof:
        return None
    frame = proof["frame"]
    proof.update(down=y - frame["y"] - proof["top"], trimmed=landed.ruler.duration)
    if (
        frame["x"] + proof["origin"] >= effect.edge[0]
        or abs(frame["x"] + proof["edge"] - landed.edge[0]) > min(1.5, abs(proof["scale"]) * 0.07)
        or abs(proof["cross"] - landed.ruler.cross) > 2
        or abs(frame["x"] + proof["origin"] - landed.ruler.origin) > 2
        or not inside_corner((x, y), (x, y), proof)
    ):
        return None
    return proof


def learn_structure(context, step, entry, previous, prior_id, *, prior_drag=None, last_drag=None):
    """Save alongside hover_reveals and drag_corrections in private skill context."""
    if step["action"] != "drag" or not step.get("to_offset") or step.get("ax_selector"):
        return
    grip = entry.target
    if grip.node or grip.drop.reveal_box or (entry.correction and not grip.reveal_box):
        return
    dx, dy = step["to_offset"]["dx"], step["to_offset"]["dy"]
    # A short correction of a revealed handle can drift a point or two
    # vertically (hw-weekly-25 s15: 1.2 pt over 11.2 pt). It cannot leave the track.
    if abs(dy) > 0.1 * abs(dx) and not (grip.reveal_box and entry.correction and abs(dy) <= 2):
        return
    point = grip.x, grip.y
    key = step["step_id"]
    if grip.reveal_box:
        if not previous or previous.action["action"] != "hover":
            return
        hover = previous.target
        baseline = previous.hover_baseline or previous.observation
        # A clipped diff can put the mark five points from the hover even
        # though both are on the same rim. Compare each to the fitted center.
        box = new_ring(baseline, entry.observation, point)
        if not box:
            return
        distance = math.dist(center(box), (hover.x, hover.y))
        if entry.correction:
            # The ring has moved into the item. Its pre-hover edge may be
            # hidden by a tooltip. Replay must bind it to the previous drag.
            if prior_drag not in context.get("ring_grips", ()):
                return
            if distance > box["w"] / 2 + 0.5:
                return
            frame = window(entry.observation)
            x, y = center(box)
            context.setdefault("ring_corrections", {})[key] = dict(
                x=x - frame["x"], y=y - frame["y"], ring_size=[box["w"], box["h"]]
            )
            return
        if distance > 5:
            return
        if proof := learn_edge(baseline, (hover.x, hover.y), approach=True, ring_only=True):
            # The last exploratory hover may sit on the trim strip. Aim at the
            # revealed center relative to both borders, even after a small snap.
            x, y = center(box)
            # Compare like with like on replay. The diff box can cover
            # only a portion of the rim while it is pulsing.
            proof["ring_size"] = [box["w"], box["h"]]
            proof["inset"] = x - proof["frame"]["x"] - proof["edge"]
            proof["down"] = y - proof["frame"]["y"] - proof["top"]
            if not -14 <= proof["inset"] < 0 or not 0 < proof["down"] <= 15:
                return
            pulse_range(previous, baseline, (x, y), proof)
            context.setdefault("ring_grips", []).append(key)
            context.setdefault("media_edges", {})[prior_id] = proof
    elif proof := learn_edge(entry.observation, point, approach=False):
        context.setdefault("media_edges", {})[key] = proof
    elif last_drag and (proof := direct_corner(entry, last_drag)):
        context.setdefault("media_edges", {})[key] = proof


# Round 28 (D3): a press on a timeline item placed by the item itself, never by its footage.
ITEM_TIME_TOLERANCE_S = 0.05  # less than two frames at 30 fps
ITEM_EDGE_ZONE_PT = 14  # a press this close to the item's right end is an end or corner grip
ITEM_JITTER_PT = 1.5  # an outline this close is the same outline


def empty_track(image, frame, right, cross, depth, empty):
    """The track beyond an item's right end is the canvas's own, not a touching clip's colour
    (Gemini r28): the band just under the ruler, above every item, shows the same colour as the
    strip beyond the end, and the strip stays that colour farther along. `outside_matches` samples
    the band only at the end itself; here a tooltip there (the moved run's s12 heal look: the
    pointer's "iris.mp4 · 00:00:06.000" over that corner) leaves samples farther along to decide."""
    sx, sy = image.width / frame["w"], image.height / frame["h"]

    def median(x0, y0, x1, y1):
        box = (round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy))
        if box[0] < 0 or box[2] > image.width or box[1] < 0 or box[3] > image.height or box[2] <= box[0]:
            return None
        return np.median(np.asarray(image.crop(box)), axis=(0, 1))

    farther = median(right + 18, depth - 6, right + 26, depth + 6)
    if farther is None or np.abs(farther - empty).max() > 8:
        return False
    for offset in (4, 40, 80, 120, 160):
        canvas = median(right + offset, cross + 4, right + offset + 8, cross + 14)
        if canvas is not None and np.abs(canvas - empty).max() <= 16:
            return True
    return False


ITEM_LOWER_PT = 50  # a corner grip's lower strip: below the thumbnails and the pointer's tooltip
OCCLUDER_PAD_PT = 6  # a tooltip's rounded box and shadow reach this far past its AX frame
SIDE_STEP_PT = 9  # the outline is sought this often down the item's side (as `edge` approaches)
CUT_PROBE_PT = (1.6, 2.4)  # where two touching items' rounded corners bend their upper outline
CUT_DROP = 20  # an upper outline this much darker there turns into a corner


def covered_by(boxes, x0, y0, x1, y1):
    """Whether any window-relative box (x, y, w, h) overlaps the window-relative region."""
    return any(x0 < b[0] + b[2] and b[0] < x1 and y0 < b[1] + b[3] and b[1] < y1 for b in boxes)


def occluders(obs, frame):
    """The window-relative boxes a pointer's tooltip covers (an item's multi-line tooltip, "ember.mp4
    · 00:00:06.000"), padded by its painted box and shadow: no evidence of the item beneath."""
    pad = OCCLUDER_PAD_PT
    return [
        (n["frame"]["x"] - frame["x"] - pad, n["frame"]["y"] - frame["y"] - pad,
         n["frame"]["w"] + 2 * pad, n["frame"]["h"] + 2 * pad)
        for n in nodes(obs)
        if n.get("role") == "AXStaticText" and n.get("frame") and not n.get("hidden")
        and ("\n" in str(n.get("value") or "") or "<br" in str(n.get("value") or "").casefold())
    ]


def lower_edge(image, frame, p, y, covered):
    """The right end at window x `p` of an item gripped at window height `y` near its top
    (round 30, Gemini r29 block 1): `edge` requires the outline at `y - 6`, where the pointer's
    tooltip over a fade handle's corner hides it (attempts 22, 25 and 31: the outline is clean from
    the tooltip's bottom down). Here the strip is the lower one, below the thumbnails and the
    tooltip, and the outline must still run from `y - 6` down to it: every `SIDE_STEP_PT` where no
    tooltip covers it (a covered stretch is not seen, never taken as seen), at least once. Returns
    (`edge`'s tuple..., depth) or None."""
    sx, sy = image.width / frame["w"], image.height / frame["h"]
    depth = y + ITEM_LOWER_PT
    top, bottom = round((depth - 13) * sy), round((depth + 13) * sy)
    if top < 0 or bottom > image.height or not 24 < p < frame["w"] - 24:
        return None
    strip = np.asarray(image.crop((0, top, image.width, bottom)), dtype=np.int16)
    positions = [q / sx for q in border_centers(borders(strip), sx)]
    candidates = [q for q in positions if abs(q - p) <= 4]
    if len(candidates) != 1:
        return None
    p = candidates[0]
    seen = 0
    for start in np.arange(y - 6, depth - 13, SIDE_STEP_PT):
        if covered_by(covered, p - 2, start, p + 2, start + 12):
            continue
        row = round(start * sy)
        side = np.asarray(image.crop((0, row, image.width, row + round(12 * sy))), dtype=np.int16)
        if not any(abs(column / sx - p) <= 2 for column in borders(side)):
            return None
        seen += 1
    if not seen or covered_by(covered, p - 12, depth - 13, p + 12, depth + 13):
        return None
    inside = strip[:, round((p - 10) * sx) : round((p - 4) * sx)]
    outside = strip[:, round((p + 4) * sx) : round((p + 12) * sx)]
    empty = np.median(outside, axis=(0, 1))
    if (np.abs(outside - empty).max(axis=2) > 16).mean() > 0.05:
        return None
    if (np.abs(inside - empty).max(axis=2) >= 24).mean() < 0.7:
        return None
    stroke = strip[:, round((p - 2) * sx) : round((p + 2) * sx)]
    return p, positions, np.median(stroke, axis=0).max(axis=0), empty, depth


def outline_through(image, frame, x, cross, depth):
    """Whether the item's upper outline runs straight through window x, as it does under a
    playhead line over one item, rather than bending down into the rounded corners of two items
    that touch there (Gemini r29 nit: a playhead on the cut merged two clips). The outline's row is
    the first below the ruler where the track turns bright and even on both sides of x (4 to 8 pt
    away; the ruler's digits are not even); at `CUT_PROBE_PT` beside x that row must be as bright
    on both sides. Unreadable is no proof."""
    sx, sy = image.width / frame["w"], image.height / frame["h"]
    light = np.asarray(image.convert("RGB"), dtype=np.int16).mean(axis=2)
    first, last = round((cross + 2) * sy), min(light.shape[0], round((depth - 13) * sy))
    lift = max(1, round(1.6 * sy))
    sides = [(round((x + a) * sx), round((x + b) * sx)) for a, b in ((-8, -4), (4, 8))]
    if sides[0][0] < 0 or sides[1][1] > light.shape[1] or last - first < 2:
        return False
    row = None
    for r in range(max(first, lift), last):
        segments = [light[r, a:b] for a, b in sides]
        above = [light[r - lift, a:b] for a, b in sides]
        pairs = zip(segments, above, strict=True)
        if all(np.ptp(seg) <= 24 and seg.mean() - up.mean() >= 40 for seg, up in pairs):
            row = r
            break
    if row is None:
        return False
    reference = min(light[row, a:b].mean() for a, b in sides)
    for offset in CUT_PROBE_PT:
        for side in (-1, 1):
            c = round((x + side * offset) * sx)
            if not 0 <= c < light.shape[1] or light[row, c] < reference - CUT_DROP:
                return False
    return True


def item_span(image, frame, ruler, point, covered=None):
    """The timeline item on the track row of `point` (global points) that holds it: its left and
    right outline in window points, the stroke and the empty track beside it. Sampled below the
    thumbnails as `edge` samples, so the footage is never compared. The right end must meet empty
    track (`edge`) that is the canvas's own (`empty_track`: a touching clip's colour is no empty
    track); the left end is the ruler's zero or a border with that same
    empty track before it. No border may cut the item between its ends but the playhead's (two
    touching clips are two items), and the point must lie on the item, not on empty track between
    two (Gemini r28). None when no single item holds the point on that row.

    With `covered` (window-relative tooltip boxes, `occluders`), an item whose right end `edge`
    cannot see at the grip's height is sought again on the lower strip (`lower_edge`; round 30,
    Gemini r29 block 1): a fade drag grips the item's top-right corner, under the tooltip. A
    playhead line on an interior border is excused only where the upper outline runs straight
    through it (`outline_through`): on a cut the line hides, two items stay two."""
    span = item_span_at(image, frame, ruler, point, 33, None)
    if span is None and covered is not None:
        span = item_span_at(image, frame, ruler, point, ITEM_LOWER_PT, covered)
    return span


def item_span_at(image, frame, ruler, point, below, covered):
    sx, sy = image.width / frame["w"], image.height / frame["h"]
    x, y = point[0] - frame["x"], point[1] - frame["y"]
    depth = y + below
    top, bottom = round((depth - 13) * sy), round((depth + 13) * sy)
    if top < 0 or bottom > image.height or not 0 < x < frame["w"]:
        return None
    strip = np.asarray(image.crop((0, top, image.width, bottom)), dtype=np.int16)
    positions = [p / sx for p in border_centers(borders(strip), sx)]
    cross = ruler.cross - frame["y"]
    right = None
    for p in sorted(p for p in positions if p > x):
        if covered is None:
            found = edge(image, frame, (frame["x"] + p, point[1]), False)
        else:
            found = lower_edge(image, frame, p, y, covered)
        if found and abs(found[0] - p) <= 1 and empty_track(image, frame, found[0], cross, depth, found[3]):
            right = found[:4]
            break
    if right is None:
        return None
    end, _, stroke, empty = right
    zero = ruler.origin - frame["x"]
    left = None
    for p in sorted((p for p in positions if p <= x), reverse=True):
        if abs(p - zero) <= 3:
            left = p
            break
        if p - 12 < 0:
            break
        before = strip[:, round((p - 12) * sx) : round((p - 4) * sx)]
        if before.size and (np.abs(before - empty).max(axis=2) > 16).mean() <= 0.05:
            left = p
            break
    if left is None or end - left < 24:
        return None
    head = ruler.playhead.x - frame["x"] if ruler.playhead else None
    interior = [p for p in positions if left + 4 < p < end - 4]
    if any(head is None or abs(p - head) > 3 for p in interior):
        return None
    if interior and not outline_through(image, frame, head, cross, depth):
        return None  # the playhead may hide a cut there
    column = strip[:, max(0, round((x - 2) * sx)) : round((x + 2) * sx) + 1]
    if not column.size or (np.abs(column - empty).max(axis=2) > 16).mean() < 0.5:
        return None  # empty track at the point itself
    return left, end, stroke, empty


def item_rulers(obs, image, proof=None):
    frame = window(obs)
    for ruler in replay_rulers(obs, image, proof) if proof else detect_rulers(obs, image=image):
        if ruler.axis != "x" or ruler.unit != "time" or not ruler.playhead:
            continue
        if proof and not ruler_matches(ruler, frame, proof):
            continue
        yield ruler


def learn_item_point(obs, point):
    """Where a press sat on a timeline item, relative to the item (D3): its track row below the
    ruler, the item's start and duration on the ruler, and the press's place along it (a fraction
    of the item, or an offset from its right end for an end or corner grip). Learned only on a
    complete tree, with one time ruler over the row and one item holding the press there."""
    image = decode_image(obs.get("window_b64"))
    if not image or not complete_tree(obs):
        return None
    frame = window(obs)
    found = []
    for ruler in item_rulers(obs, image):
        if not 12 <= point[1] - ruler.cross <= 140:
            continue
        span = item_span(image, frame, ruler, point)
        if span:
            found.append((ruler, span))
    if len(found) != 1:
        return None
    ruler, (left, right, stroke, empty) = found[0]
    zero = ruler.origin - frame["x"]
    if abs(ruler.playhead.x - frame["x"] - right) <= 4:
        return None  # a guide on the item's end is no proof of the end
    x = point[0] - frame["x"]
    proof = dict(
        frame=frame, cross=ruler.cross, origin=zero, scale=ruler.step, head=ruler.playhead.seconds,
        row=point[1] - ruler.cross, start=(left - zero) / ruler.step, duration=(right - left) / ruler.step,
        stroke=stroke.tolist(), empty=empty.tolist(),
    )
    if right - x <= ITEM_EDGE_ZONE_PT:
        proof["from_end"] = x - right
    else:
        proof["along"] = (x - left) / (right - left)
    return proof


def locate_item_point(obs, proof):
    """The learned press on this episode's item (D3), or None: no single matching ruler, no item
    on the learned row (another track), or an item that starts elsewhere or lasts another time."""
    image = decode_image(obs.get("window_b64"))
    if not image or not complete_tree(obs):
        return None
    frame = window(obs)
    rulers = list(item_rulers(obs, image, proof))
    if len(rulers) != 1:
        return None
    ruler = rulers[0]
    # The row stays window-relative: the track moves with the window, not with stale labels.
    y = frame["y"] + (proof["cross"] - proof["frame"]["y"]) + proof["row"]
    zero = ruler.origin - frame["x"]
    # Seek the item at its learned start, a little inside it.
    seed = frame["x"] + zero + proof["start"] * ruler.step + 6
    span = item_span(image, frame, ruler, (seed, y))
    if not span:
        return None
    left, right, stroke, empty = span
    start, duration = (left - zero) / ruler.step, (right - left) / ruler.step
    # 1.5 pt of outline jitter in time: zoomed out, a point is more than the two-frame floor.
    tolerance = max(ITEM_TIME_TOLERANCE_S, ITEM_JITTER_PT / abs(ruler.step))
    if (
        abs(start - proof["start"]) > tolerance
        # The length only where the skill itself set it (`sized`): the footage's own length
        # changes every week and is no identity of the item (round 29, G4).
        or (proof.get("sized", True) and abs(duration - proof["duration"]) > tolerance)
        or np.mean((stroke - proof["stroke"]) ** 2) > 35**2
        or np.abs(empty - proof["empty"]).max() > 16
        or abs(ruler.playhead.x - frame["x"] - right) <= 4
    ):
        return None
    if "from_end" in proof:
        x = right + proof["from_end"]
    else:
        x = left + proof["along"] * (right - left)
    return frame["x"] + x, y
