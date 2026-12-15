"""Guest validation: from eval-bench run python3 -m harness.fade_reference weekly-inputs.

Shotcut v26.11.15 src/docks/encodedock.cpp, resetOptions (1741-1788),
onProfileChanged and collectProperties (690-1254). Native8Cpu, no hardware
encoder. Default range is limited, with no HDR transfer override. Let MLT
inherit matrix, frame rate, dimensions and aspect from the XML profile.
Serial offline rendering makes the reference independent of guest CPU count.
"""

import argparse
import hashlib
import json
import shutil
import statistics
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from harness import weekly

DEFAULT = (
    "f=mp4",
    "movflags=+faststart",
    "vcodec=libx264",
    "preset=fast",
    "crf=23",
    "g=150",
    "bf=3",
    "threads=0",
    "progressive=1",
    "rescale=bilinear",
    "deinterlacer=bwdif",
    "acodec=aac",
    "ar=48000",
    "channels=2",
    "ab=384k",
    "real_time=-1",
)


def pinned_project(project, source):
    data = project.read_bytes()
    if hashlib.sha256(data).hexdigest() != weekly.PROJECTS.get(source.name):
        raise ValueError("unqualified weekly reference")
    root = ET.fromstring(data)
    if root.findtext("chain/property[@name='resource']") != source.name:
        raise ValueError("wrong weekly source")
    return root


def playlist(project, source):
    root = pinned_project(project, source)
    # The last producer in the starter is a one-frame black, empty V1 tractor.
    # Export From Playlist by terminating the graph at the original main_bin.
    for node in list(root):
        if node.tag not in {"profile", "chain"} and node.get("id") != "main_bin":
            root.remove(node)
    if root[-1].get("id") != "main_bin":
        raise ValueError("missing source playlist")
    return ET.tostring(root)


def render(source, binary, decode, *, project=None, expected_frames, edit=None):
    binary = Path(binary)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        clip = folder / source.name
        shutil.copyfile(source, clip)
        output = folder / "untouched.mp4"
        if project:
            timeline = folder / "playlist.mlt"
            timeline.write_bytes(edit(project, clip) if edit else playlist(project, clip))
            inputs = [str(timeline)]
        else:
            # The two 10 s tasks start directly from the generated 720p30 clip.
            inputs = ["-profile", "atsc_720p_30", str(clip)]
        subprocess.run(
            [str(binary / "melt"), *inputs, "-consumer", f"avformat:{output}", *DEFAULT],
            check=True,
            timeout=90,
            capture_output=True,
            cwd=folder,
        )
        probe = subprocess.check_output(
            [
                str(binary / "ffprobe"),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,avg_frame_rate,nb_frames",
                "-of",
                "json",
                str(output),
            ],
            timeout=10,
        )
        (video,) = json.loads(probe)["streams"]
        if (
            video["codec_name"],
            video["width"],
            video["height"],
            video["avg_frame_rate"],
            int(video["nb_frames"]),
        ) != ("h264", 1280, 720, "30/1", expected_frames):
            raise ValueError("wrong reference format or frame count")
        frames = decode(output)
        if len(frames) != expected_frames or not frames or (not edit and not all(map(sum, frames))):
            raise ValueError("incomplete or black reference")
        return frames


def verified(source, binary, decode, original, *, project=None):
    from harness.vm_macos import FRAME_MATCH_LIMIT, frame_difference

    if not original or not all(map(sum, original)):
        raise ValueError("unreadable source")
    frames = render(source, binary, decode, project=project, expected_frames=len(original))
    if any(
        len(a) != len(b) or frame_difference(a, b) > FRAME_MATCH_LIMIT
        for a, b in zip(original, frames, strict=True)
    ):
        raise ValueError("reference picture mismatch")
    return frames


def main():
    from harness.vm_macos import SHOTCUT_BIN

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="?", default=Path("weekly-inputs"))
    args = parser.parse_args()
    failures = 0

    def decode(path):
        return weekly.thumbs(path, Path(SHOTCUT_BIN) / "ffmpeg")

    for i, name in enumerate(weekly.PROJECTS, 1):
        source = args.inputs / str(i) / name
        try:
            original = decode(source)
            if len(original) != 240:
                raise ValueError("expected 240 source frames")
            ref = verified(source, SHOTCUT_BIN, decode, original, project=source.with_name("weekly.mlt"))
            gains = [sum(r) / sum(s) for r, s in zip(ref, original, strict=True)]
            gain = statistics.median(gains)
            print(f"{name} gain={gain:.6f} normalized spread={(max(gains) - min(gains)) / gain:.6f}")
        except (ET.ParseError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            failures += 1
            print(f"{name} FAILED {error}")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
