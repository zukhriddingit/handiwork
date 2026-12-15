"""Input selection and offline video checks for the opt-in Shotcut Playlist task."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

from harness import paths

ROOT = "tmp/weekly"
# The qualified projects are source-only and differ solely in the relative resource basename.
# Pin the MLT files so a different input directory cannot supply a pre-edited timeline or URL.
PROJECTS = {
    "ember.mp4": "a33f4f4f86229f3aee0aa63b27f19df360b4f04350e75c24a7799aec14737be2",
    "undertow.mp4": "25ceafb24c9d346a5622f4a89b39b9ac8d39efd379a1e00bfafe14db3bdc7d06",
    "iris.mp4": "b9ab416331b5aec66fc0e77ff4571976ac7e92165e9077d3060dc2e55ddf4b0f",
}


def validate_setup(spec):
    if not isinstance(spec, dict) or set(spec) != {"learn", "repeat", "drift"}:
        raise ValueError("weekly_playlist needs learn, repeat and drift inputs")
    for slot, filename in zip(("learn", "repeat", "drift"), PROJECTS, strict=True):
        values = spec[slot]
        if not isinstance(values, dict) or set(values) != {"clip_path", "episode", "output_name"}:
            raise ValueError("weekly requires clip_path, episode and output_name")
        if values["clip_path"] != f"{ROOT}/{filename}":
            raise ValueError(f"unexpected weekly source for {slot}")
        paths.inside_tmp(values["clip_path"])
        if not re.fullmatch(r"[A-Z]{4,12}", values["episode"]):
            raise ValueError("weekly title must be short uppercase text")
        if not re.fullmatch(r"weekly-[a-z]{4,12}", values["output_name"]):
            raise ValueError("expected a weekly export stem")
    if any(len({v[k] for v in spec.values()}) != 3 for k in spec["learn"]):
        raise ValueError("change all three weekly inputs")


def expected(values):
    return dict(
        type="weekly_video",
        source=values["clip_path"],
        episode=values["episode"],
        path=f"{ROOT}/{values['output_name']}.mp4",
        duration={"min": 5.93, "max": 6.07},
        fade_out={"seconds": 1.5, "tolerance": 0.2},
    )


def validate_task(raw):
    spec = raw["setup"][2]["weekly_playlist"]
    validate_setup(spec)
    if (
        raw["category"] != "dense"
        or raw["app"] != "Shotcut"
        or raw["bundle_id"] != "com.Meltytech.Shotcut"
        or raw["safety"] != "creates_in_tmp"
        or raw["parameters"] != spec["learn"]
        or raw["check"] != expected(spec["learn"])
        or raw["setup"] != [{"quit_vm_app": "Shotcut"}, {"reset_tmp_dir": ROOT}, {"weekly_playlist": spec}]
        or raw["undo"]["steps"]
        != [{"quit_vm_app": "Shotcut"}, {"restore_shotcut_settings": "Shotcut"}, {"remove_tmp_dir": ROOT}]
        or raw.get("prepare")
        or raw.get("capture")
        or raw["drift"]["type"] not in {"moved", "layout"}
        or not all("{" + k + "}" in raw["prompt"] for k in ("episode", "output_name"))
    ):
        raise ValueError("weekly setup, prompt, check and cleanup must agree")


def week(spec, run_index):
    return spec["learn" if run_index == 1 else "repeat" if run_index == 2 else "drift"]


def bind_week(cell):
    """Leave the plan and lookup id alone. Retrying a bound cell keeps its inputs."""
    task = cell.task
    if task.check["type"] != "weekly_video":
        return cell
    values = week(task.setup[2]["weekly_playlist"], cell.run_index)
    prompt = task.prompt.replace("{episode}", values["episode"]).replace(
        "{output_name}", values["output_name"]
    )
    return replace(cell, task=replace(task, prompt=prompt, parameters=dict(values), check=expected(values)))


def fixture_path(relative):
    path = paths.inside_tmp(relative)
    if Path(relative).is_absolute() or path != paths.EVAL_ROOT / relative:
        raise ValueError("weekly fixture path redirected")
    return path


def prepare(mac, spec, ctx):
    from harness.vm_macos import file_digest

    validate_setup(spec)
    values = week(spec, ctx["run_index"])
    source = fixture_path(values["clip_path"])
    project = source.with_name("weekly.mlt")
    folder = paths.EVAL_ROOT / "weekly-inputs" / str(list(PROJECTS).index(source.name) + 1)
    if folder.resolve() != folder or any(
        p.is_symlink() or not p.is_file() for p in (folder / source.name, folder / project.name)
    ):
        raise RuntimeError("missing or redirected weekly inputs")
    if file_digest(folder / project.name) != PROJECTS[source.name]:
        raise ValueError("weekly starter is not the qualified source-only project")
    if any(source.parent.iterdir()):
        raise ValueError("weekly fixture directory must be fresh")
    for dest in (source, project):
        shutil.copyfile(folder / dest.name, dest)
    # Tie the postcondition to this launch. A mismatched week must fail even if a
    # previous run of the same guest left its source digest available.
    mac.weekly_check = expected(values)
    mac.__dict__.setdefault("fixture_digests", {})[str(source)] = file_digest(source)
    profile = None
    if ctx["drift"] == "layout":
        profile = Path.home() / "handiwork/weekly-layouts/Effects.plist"
        if profile.resolve() != profile or not profile.is_file():
            raise RuntimeError("missing vetted Shotcut Effects profile on the disposable guest")
    mac._open_in_shotcut(project, source.parent, ctx, layout=profile)


def decode(path, vf, limit, ffmpeg):
    # Count decoded frames directly. Resampling with fps=30 would hide missing frames.
    return subprocess.check_output(
        [
            str(ffmpeg),
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            vf,
            "-frames:v",
            str(limit),
            "-fps_mode",
            "passthrough",
            "-an",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ],
        timeout=30,
    )


def thumbs(path, ffmpeg):
    raw = decode(path, "crop=iw:ih*2/3:0:0,scale=96:36", 241, ffmpeg)
    size = 96 * 36
    return [raw[i : i + size] for i in range(0, len(raw), size)]


def title_sample(path, ffmpeg):
    return decode(path, "select=eq(n\\,45),crop=960:180:0:520", 1, ffmpeg)


def glyph_count(before, after):
    """Count separated tall strokes in a single white, widely spaced uppercase line."""
    if len(before) != 960 * 180 or len(after) != len(before):
        return 0
    columns = [0] * 960
    rows = [0] * 180
    for i, (a, b) in enumerate(zip(before, after, strict=True)):
        if b > 190 and b - a > 100:
            columns[i % 960] += 1
            rows[i // 960] += 1
    if not 20 <= sum(r >= 4 for r in rows) <= 125:
        return 0
    return len(re.findall("1{3,}", "".join("1" if v >= 3 else "0" for v in columns)))


@dataclass
class VideoSamples:
    """Transport the exact scored bytes through the runner's existing trace hook."""
    title: bytes | None
    export: list[bytes]
    source: list[bytes]
    reference: list[bytes]
    size: tuple[int, int] = (32, 18)


def inspect_edit(source, output, check, ffmpeg, ffprobe, *, project=None):
    from harness.vm_macos import best_offset, fade_out_length, fade_out_ok

    probe = subprocess.check_output(
        [
            str(ffprobe),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,duration,avg_frame_rate",
            "-of",
            "json",
            str(output),
        ],
        timeout=10,
    )
    video = next(iter(json.loads(probe).get("streams", [])), {})
    duration = float(video.get("duration", 0))
    evidence = dict(video=video, filename=output.name, expected_title=check["episode"])
    valid_export = not (
        output.name != Path(check["path"]).name
        or video.get("codec_name") != "h264"
        or (video.get("width"), video.get("height")) != (1280, 720)
        or video.get("avg_frame_rate") != "30/1"
        or not check["duration"]["min"] <= duration <= check["duration"]["max"]
    )
    original, result = thumbs(source, ffmpeg), thumbs(output, ffmpeg)
    evidence["frames"] = len(result)
    from harness import fade_reference

    # Standalone decoded-pixel comparisons (no Shotcut conversion) take
    # the supplied untouched video as reference. Guest checks always pass the project.
    reference = original
    if project is not None:
        try:
            reference = fade_reference.verified(
                source, Path(ffmpeg).parent, lambda path: thumbs(path, ffmpeg), original, project=project
            )
        except (
            ET.ParseError, ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError
        ) as exc:
            evidence["reference_error"] = type(exc).__name__
            reference = []
    evidence["_title_pixels"] = VideoSamples(None, result, original, reference, size=(96, 36))
    if not valid_export or len(original) != 240 or abs(len(result) - 180) > 2:
        return False, evidence
    # Score only the bright prefix, across every feasible starting offset for the full edit.
    start, score = best_offset(result[:90], original[: len(original) - len(result) + 90])
    target = check["fade_out"]
    fade = fade_out_length(
        result, reference[start:], duration, maximum=target["seconds"] + target["tolerance"]
    )
    sample = title_sample(output, ffmpeg)
    title = glyph_count(title_sample(source, ffmpeg), sample)
    evidence.update(
        start_offset_frames=start, start_difference=score, fade_out=fade, glyphs=title,
        _title_pixels=VideoSamples(sample, result, original, reference, size=(96, 36)),
    )
    return (
        start <= 1
        and title == len(check["episode"])
        and fade_out_ok(fade, target["seconds"], target["tolerance"])
    ), evidence


def check_export(mac, check):
    from harness.vm_macos import SHOTCUT_BIN, file_digest

    if check != getattr(mac, "weekly_check", None):
        raise ValueError("weekly check does not match the prepared inputs")
    folder = fixture_path(ROOT)
    source, output = fixture_path(check["source"]), fixture_path(check["path"])
    finished, waited = mac._wait_for_export(output)
    digest = getattr(mac, "fixture_digests", {}).get(str(source))
    names = {p.name for p in folder.iterdir() if not p.is_symlink() and p.is_file()}
    intact = source.name in names and digest is not None and file_digest(source) == digest
    status = dict(
        export_finished=finished, waited_s=waited, source_unchanged=intact, exists=output.name in names
    )
    if not finished or not intact or not status["exists"]:
        return False, status
    project = paths.EVAL_ROOT / "weekly-inputs" / str(list(PROJECTS).index(source.name) + 1) / "weekly.mlt"
    ok, evidence = inspect_edit(
        source, output, check, f"{SHOTCUT_BIN}/ffmpeg", f"{SHOTCUT_BIN}/ffprobe", project=project
    )
    return ok, status | evidence


def save_title(pixels, trace_dir, run_id):
    """Preserve the very frame scored, including on a failed spelling proxy."""
    from PIL import Image

    trace_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(pixels, VideoSamples):
        # Raw L planes, in display order. Weekly uses the top 2/3 at 96x36,
        # the full-clip tasks use 32x18. The manifest travels with the trace.
        manifest = {"size": pixels.size, "fps": 30, "format": "gray8", "version": 2}
        for role in ("export", "source", "reference"):
            frames = getattr(pixels, role)
            name = f"{run_id}-{role}.gray"
            (trace_dir / name).write_bytes(b"".join(frames))
            manifest[role] = {"file": name, "frames": len(frames)}
        (trace_dir / f"{run_id}-frames.json").write_text(json.dumps(manifest))
        if not pixels.title:
            return f"{run_id}-frames.json"
        pixels = pixels.title
    name = f"{run_id}-title.png"
    Image.frombytes("L", (960, 180), pixels).save(trace_dir / name)
    return name
