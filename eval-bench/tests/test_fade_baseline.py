"""Shotcut may shift the level of an otherwise untouched source."""

import pytest

from harness.vm_macos import fade_out_length, fade_out_ok


def measure(gain, *, length=45, cut=False, dip=None, drift=False, conversion=1):
    source = [bytes([60, 100, 140, 200] * 8)] * 180
    export = []
    for i, frame in enumerate(source):
        level = conversion * gain * min(1, (179 - i) / (length - 1))
        if cut and i >= 180 - length:
            level = 0
        if i == dip:
            level *= 0.87
        if drift:
            level *= 1 - 0.025 * i / 180
        export.append(bytes(round(v * level) for v in frame))
    reference = [bytes(round(v * conversion) for v in frame) for frame in source]
    return fade_out_length(export, reference, 6.0, maximum=1.7)


@pytest.mark.parametrize("gain", [0.92, 0.924, 1.0, 1.04])
def test_conversion_gain(gain):
    result = measure(1, conversion=gain)
    assert result["baseline"] == pytest.approx(1, abs=0.004)
    assert result["seconds"] == pytest.approx(1.5, abs=0.05)
    assert fade_out_ok(result, 1.5)


@pytest.mark.parametrize(
    "change",
    [dict(length=180), dict(cut=True), dict(dip=73), dict(dip=112), dict(drift=True)],
)
def test_unsteady_or_wrong_shape(change):
    assert not fade_out_ok(measure(1.0, **change), 1.5)


@pytest.mark.parametrize("gain", [0.8, 0.89, 0.92, 1.04, 1.10, 1.12])
def test_global_level_edit(gain):
    assert not fade_out_ok(measure(gain), 1.5)


@pytest.mark.parametrize("target,tolerance", [(1.5, 0.2), (2, 0.2), (3, 0.3), (6, 0.2)])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("extra", [-1, 0, 1])
def test_frame_boundaries(target, tolerance, side, extra):
    m = round(30 * (target + side * tolerance)) + side * extra
    ref = [bytes([50, 150, 100, 200])] * 300
    export = [bytes(round(b * min(1, (299 - i) / (m - 1))) for b in f) for i, f in enumerate(ref)]
    result = fade_out_length(export, ref, 10, maximum=target + tolerance)
    assert result["frames"] == m
    assert fade_out_ok(result, target, tolerance) == (extra <= 0)


def test_partial_then_cut():
    ref = [bytes([50, 150, 100, 200])] * 180
    export = [bytes(round(b * min(1, 0.18 + 0.82 * (179 - i) / 45)) for b in f) for i, f in enumerate(ref)]
    export[-1] = bytes(4)
    assert not fade_out_ok(fade_out_length(export, ref, 6), 1.5)


def test_save_all_planes(tmp_path):
    from harness.weekly import VideoSamples, save_title

    save_title(VideoSamples(None, [b"a"], [b"b"], [b"c"]), tmp_path, "test")
    for role, value in zip(("export", "source", "reference"), (b"a", b"b", b"c"), strict=True):
        assert (tmp_path / f"test-{role}.gray").read_bytes() == value


def test_reference_integrity(tmp_path, monkeypatch):
    from pathlib import Path

    from harness import fade_reference

    project = tmp_path / "weekly.mlt"
    source = tmp_path / "ember.mp4"
    source.touch()
    data = (Path(__file__).parent / "fixtures/weekly.mlt").read_bytes()
    project.write_bytes(data + b" ")
    with pytest.raises(ValueError, match="unqualified"):
        fade_reference.playlist(project, source)
    project.write_bytes(data)
    calls = []
    monkeypatch.setattr(fade_reference.subprocess, "run", lambda args, **kw: calls.append(args))
    monkeypatch.setattr(
        fade_reference.subprocess,
        "check_output",
        lambda *a, **k: (
            b'{"streams":[{"codec_name":"h264","width":1280,"height":720,"avg_frame_rate":"30/1","nb_frames":1}]}'
        ),
    )
    assert b"black" not in fade_reference.playlist(project, source)
    for invalid in ([], [bytes(4)], [b"\x00\x00\xff\xff"]):
        with pytest.raises(ValueError):
            fade_reference.verified(
                source, tmp_path, lambda path, frames=invalid: frames, [bytes([99] * 4)], project=project
            )
    assert calls and all("vcodec=libx264" in cmd and "crf=23" in cmd for cmd in calls)
    assert not fade_out_ok(fade_out_length([bytes(4)], [], 6), 1.5)


def weekly_curve(length=45, *, gain=1, end=0, early=0, shoulder=False, gradual=False, noise=False):
    # Shotcut's two inclusive level keyframes, on a thumbnail of mean 100.
    levels = [min(1, end + (1 - end) * max(0, 179 - early - i) / (length - 1)) for i in range(180)]
    if shoulder:
        levels[135:145] = [0.984] * 10
    if gradual:
        levels[120:135] = [1 - 0.001 * i for i in range(15)]
    if end == 0.06:
        levels[-1] = 0

    def frame(x):
        # A non-flat picture keeps the picture-matching test meaningful.
        value = round(100 * x) * 10 if gain != 1 else round(x * 1000)
        contrast = round(40 * x)
        return bytes(value // 10 + (j < value % 10) + (-1) ** j * contrast for j in range(10))

    if noise:
        levels[:129] = [1 + 0.006 * (-1) ** i for i in range(129)]
    export = [frame(v) for v in levels]
    return fade_out_length(export, [bytes([140, 60] * 5)] * 180, 6, maximum=1.7)


@pytest.mark.parametrize("frames", [38, 39, 45, 51, 52])
@pytest.mark.parametrize("gain", [0.991, 1, 1.009])
def test_shotcut_keyframes(frames, gain):
    measured = weekly_curve(frames, gain=gain)
    assert measured["frames"] == frames
    assert fade_out_ok(measured, 1.5) == (39 <= frames <= 51)


@pytest.mark.parametrize(
    "edit",
    [dict(length=35, shoulder=True), dict(gradual=True), dict(end=0.06), dict(end=0.039), dict(early=2)],
)
def test_false_passes(edit):
    assert not fade_out_ok(weekly_curve(**edit), 1.5)


def test_noise_and_extra_frames():
    assert fade_out_ok(weekly_curve(noise=True), 1.5)
    reference = [bytes([150])] * 300
    frames = [bytes([round(150 * min(1, (301 - i) / 59))]) for i in range(302)]
    measured = fade_out_length(frames, reference, 302 / 30)
    assert measured["frames"] == 60 and fade_out_ok(measured, 2)
    assert not fade_out_ok(fade_out_length(frames[:-2] + [b"\x00"] * 4, reference, 10), 2)


def test_calibration_projects(tmp_path):
    import xml.etree.ElementTree as ET
    from pathlib import Path

    from harness import fade_calibrate

    project = Path(__file__).parent / "fixtures/weekly.mlt"
    for frames, order in fade_calibrate.CASES:
        title = order != "plain"
        data = fade_calibrate.project_xml(
            project, tmp_path / "ember.mp4", frames=frames, title=title, fade_first=order == "fade-first"
        )
        root = ET.fromstring(data)
        assert root.find("tractor").get("out") == "179"
        assert root.find("playlist[@id='playlist0']/entry").get("out") == "179"
        assert root.find("chain[@id='source']/filter") is None
        effects = root.findall("chain[@id='v1clip']/filter")
        assert len(effects) == 1 + title
        if order == "fade-first":
            effects.reverse()
        assert effects[-1].findtext("property[@name='mlt_service']") == "brightness"
        assert effects[-1].findtext("property[@name='shotcut:animOut']") == str(frames)
        assert effects[-1].attrib == {"in": "0", "out": "179"}
        assert effects[-1].findtext("property[@name='level']") == f"{180 - frames}=1;179=0"
        assert effects[-1].findtext("property[@name='alpha']") == "1"
        if title:
            assert effects[0].findtext("property[@name='mlt_service']") == "dynamictext"
            assert effects[0].findtext("property[@name='argument']") == "EMBER"
    bad = tmp_path / "weekly.mlt"
    bad.write_bytes(project.read_bytes() + b" ")
    with pytest.raises(ValueError, match="unqualified"):
        fade_calibrate.project_xml(bad, tmp_path / "ember.mp4", frames=45, title=False)


def test_filed_shotcut_pixels_with_known_fade():
    # hw-weekly-13/levels/out-ember.mp4.raw contains 90 real GUI frames.
    # Use those as an identity reference and apply the exact level animation
    # to a second copy. The guest script checks two independent encodes.
    import gzip
    from pathlib import Path

    raw = gzip.decompress((Path(__file__).parent / "fixtures/weekly-13-ember.gray.gz").read_bytes())
    size = 96 * 36
    ref = [raw[i:i + size] for i in range(0, len(raw), size)] * 2
    assert len(ref) == 180
    export = [bytes(round(b * min(1, (179 - i) / 44)) for b in frame) for i, frame in enumerate(ref)]
    result = fade_out_length(export, ref, 6, maximum=1.7)
    assert result["version"] == 4 and result["frames"] == 45 and fade_out_ok(result, 1.5)


def test_one_frame_offset(tmp_path):
    import shutil

    from test_weekly import FFMPEG, TASK, export, source_video

    from harness import weekly

    if not FFMPEG or not shutil.which("ffprobe"):
        pytest.skip("requires ffmpeg and ffprobe")
    source, output = tmp_path / "ember.mp4", tmp_path / "weekly-ember.mp4"
    source_video(source)
    export(source, output, start=1)
    ok, info = weekly.inspect_edit(source, output, TASK.check, FFMPEG, shutil.which("ffprobe"))
    assert ok and info["start_offset_frames"] == 1


def test_calibration_reports_unexpected_verdict(tmp_path, monkeypatch, capsys):
    from harness import fade_calibrate, fade_reference, weekly

    base = [bytes([50, 150])] * 240
    monkeypatch.setattr(weekly, "thumbs", lambda *_: base)
    monkeypatch.setattr(fade_reference, "verified", lambda *a, **kw: base)

    def render(*args, edit, **kwargs):
        length = edit.keywords["frames"]
        steps = (39 if length == 38 else length) - 1
        return [bytes(round(b * min(1, (179 - i) / steps)) for b in f) for i, f in enumerate(base[:180])]

    monkeypatch.setattr(fade_reference, "render", render)
    assert fade_calibrate.calibrate(tmp_path / "ember.mp4", tmp_path) == 3
    output = capsys.readouterr().out.splitlines()
    assert len(output) == 15
    assert [i for i, line in enumerate(output) if "unexpected" in line] == [0, 5, 10]
    assert output[-1].endswith("FAIL")
