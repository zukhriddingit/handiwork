"""Run in the guest from eval-bench with python -m harness.fade_calibrate weekly-inputs.

Shotcut v26.11.15, 8-bit CPU, V1
https://github.com/mltframework/shotcut/blob/v26.11.15/src/models/multitrackmodel.cpp#L2321-L2388
https://github.com/mltframework/shotcut/blob/v26.11.15/src/models/attachedfiltersmodel.cpp#L39-L54
https://github.com/mltframework/shotcut/blob/v26.11.15/src/models/attachedfiltersmodel.cpp#L727-L746
https://github.com/mltframework/shotcut/blob/v26.11.15/src/models/attachedfiltersmodel.cpp#L964-L977
https://github.com/mltframework/shotcut/blob/v26.11.15/src/qml/filters/fadeout_brightness/ui.qml#L26-L31
https://github.com/mltframework/shotcut/blob/v26.11.15/src/shotcut_mlt_properties.h#L34-L57
https://github.com/mltframework/shotcut/blob/v26.11.15/src/qml/filters/dynamictext/ui.qml#L43-L77
https://github.com/mltframework/shotcut/blob/v26.11.15/src/qml/modules/Shotcut/Controls/TextFilterUi.qml#L24-L28
"""

import argparse
import plistlib
import subprocess
import xml.etree.ElementTree as ET
from copy import deepcopy
from functools import partial
from pathlib import Path

from harness import fade_reference, weekly
from harness.vm_macos import SHOTCUT_BIN, fade_out_length, fade_out_ok

# Per clip and order, expect FAIL, PASS, PASS, PASS, FAIL (27 passes of 45).
CASES = [
    (frames, order)
    for order in ("plain", "title-first", "fade-first")
    for frames in (38, 39, 45, 51, 52)
]


def project_xml(project, source, *, frames, title, fade_first=False):
    root = fade_reference.pinned_project(project, source)
    # Keep main_bin untouched. The timeline instance owns both clip filters.
    clip = deepcopy(root.find("chain"))
    clip.set("id", "v1clip")
    track = root.find("playlist[@id='playlist0']")
    root.insert(list(root).index(track), clip)
    span = {"in": "0", "out": "179"}
    ET.SubElement(track, "entry", producer="v1clip", **span)
    root.find("playlist[@id='background']/entry").set("out", "179")
    root.find("tractor").set("out", "179")

    def attach(service, name, properties):
        effect = ET.SubElement(clip, "filter", **span)
        for key, value in {"mlt_service": service, "shotcut:filter": name, **properties}.items():
            ET.SubElement(effect, "property", name=key).text = str(value)

    # Same-class video filters retain insertion order on the cut's producer.
    # In weekly-18, s10 trimmed instead of fading. Text was added at s23,
    # then the first actual fade at s31. Fade-first gives the other (linear)
    # calibration curve and leaves the title outside the brightness effect.
    if title:
        attach(
            "dynamictext",
            "dynamicText",
            {
                "argument": source.stem.upper(),
                "geometry": "0%/76%:100%x14%",
                "halign": "center",
                "valign": "bottom",
                "family": "Helvetica",
                "fgcolour": "#ffffffff",
                "bgcolour": "#00000000",
                "olcolour": "#aa000000",
                "opacity": 1,
                "outline": 3,
                "weight": 400,
                "style": "normal",
                "shotcut:usePointSize": 0,
                "size": 720,
            },
        )
    # MultitrackModel::fadeOut attaches brightness to the producer for the
    # entire cut. On the bottom video track alpha=1 selects the level key.
    attach(
        "brightness",
        "fadeOutBrightness",
        {
            "alpha": 1,
            "level": f"{180 - max(frames, 2)}=1;179=0",
            "shotcut:animOut": frames,
        },
    )
    if title and fade_first:
        text = clip.find("filter")
        clip.remove(text)
        clip.append(text)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def calibrate(source, binary):
    project = source.with_name("weekly.mlt")
    ffmpeg = binary / "ffmpeg"

    def decode(path):
        return weekly.thumbs(path, ffmpeg)

    original = decode(source)
    if len(original) != 240:
        raise ValueError("expected 240 source frames")
    reference = fade_reference.verified(source, binary, decode, original, project=project)
    failures = 0
    for frames, order in CASES:
        title = order != "plain"

        def read_export(path, check_title=title):
            if check_title:
                glyphs = weekly.glyph_count(
                    weekly.title_sample(source, ffmpeg), weekly.title_sample(path, ffmpeg)
                )
                if glyphs != len(source.stem):
                    raise ValueError(f"unexpected Lower Third glyph count {glyphs}")
            return decode(path)

        export = fade_reference.render(
            source,
            binary,
            read_export,
            project=project,
            expected_frames=180,
            edit=partial(project_xml, frames=frames, title=title, fade_first=order == "fade-first"),
        )
        measured = fade_out_length(export, reference, 6, maximum=1.7)
        if measured.get("min_drop") is None:
            print(f"{source.stem} {frames} order={order} no measurable ramp FAIL unexpected", flush=True)
            failures += 1
            continue
        passed = fade_out_ok(measured, 1.5, 0.2)
        expected = 39 <= frames <= 51
        unexpected = passed != expected or measured["frames"] != frames
        failures += unexpected
        print(
            f"{source.stem:10} {frames:6} {order:11} "
            f"{measured['onset']:5} {measured['frames']:6} {measured['seconds']:6.3f} "
            f"{measured['steady_spread']:8.6f} {measured['drift']:8.6f} "
            f"{measured['noise']:6.4f} {measured['midpoint_ratio']:6.4f} "
            f"{measured['largest_rise']:6.4f} {measured['min_drop']:7.5f} "
            f"{measured['peak_step_multiple']:6.3f} {measured['last_ratio']:6.4f} "
            f"{measured['black_frames']:5} {measured['black_entry_steps']:6.3f} "
            f"{measured['near_black_frames']:4} {measured['terminal_step_multiple']:6.3f} "
            f"{measured['toe_drop']:7.5f} {measured['end_mean']:7.2f} "
            f"{'PASS' if passed else 'FAIL'}{' unexpected' if unexpected else ''}",
            flush=True,
        )
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    binary = Path(SHOTCUT_BIN)
    with (binary.parent / "Info.plist").open("rb") as info:
        if plistlib.load(info)["CFBundleShortVersionString"] != "26.11.15":
            raise SystemExit("Calibration requires Shotcut 26.11.15")
    failures = 0
    print(
        "source     frames order       onset length    sec   spread    drift  noise    mid   rise "
        "minDrop  peakX   last black entryX near tailX toeDrop endMean verdict"
    )
    for i, name in enumerate(weekly.PROJECTS, 1):
        try:
            failures += calibrate(args.inputs / str(i) / name, binary)
        except (ET.ParseError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            failures += 1
            print(f"{name} calibration failed {exc}")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
