"""Offline qualification of the opt-in task. No installed Shotcut or VM required."""

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
import yaml
from PIL import Image
from test_vm_tasks import guest as guest

import runner
from harness import paths, vm_macos, weekly
from harness.tasks import load_tasks, select_tasks, validate_raw
from vm.run_in_vm import stage_repo

TASK = next(t for t in load_tasks() if t.id == "dense_shotcut_weekly_moved")
SPEC = TASK.setup[2]["weekly_playlist"]
FFMPEG = shutil.which("ffmpeg")
media = pytest.mark.skipif(not FFMPEG or not shutil.which("ffprobe"), reason="requires ffmpeg and ffprobe")


def test_explicit_guest_only():
    for mode, vm, named in [("real", False, True), ("sim", True, True), ("real", True, False)]:
        assert not select_tasks([TASK], mode, vm=vm, ids=[TASK.id] if named else None)[0]
    assert select_tasks([TASK], "real", vm=True, ids=[TASK.id])[0] == [TASK]
    trim = "pressing Return, and trim the end of the clip to the playhead, then put the playhead back"
    assert trim in TASK.prompt
    assert "Lower Third preset" in TASK.prompt and "00:00:01.500" in TASK.prompt
    assert "In the Filters panel add the Text: Simple video filter" in TASK.prompt
    assert "Total Duration reads 00:00:06.000" in TASK.prompt
    assert TASK.request_timeout_s == 1200
    assert runner.parse_args([]).run_timeout_s == 180
    for invalid in (0, -1, 1.5, None, True, 1801):
        raw = yaml.safe_load(TASK.path.read_text())
        assert validate_raw(raw | {"request_timeout_s": invalid}, TASK.id)
    for path in ("tmp/elsewhere.mp4", "tmp/weekly/../ember.mp4", "/outside.mp4"):
        raw = yaml.safe_load(TASK.path.read_text())
        raw["setup"][2]["weekly_playlist"]["repeat"]["clip_path"] = path
        assert validate_raw(raw, TASK.id)
    raw = yaml.safe_load(TASK.path.read_text())
    raw["check"]["path"] = "tmp/weekly/weekly-EMBER.mp4"
    assert validate_raw(raw, TASK.id)


def test_immutable_binding():
    for i, slot in enumerate(("learn", "repeat", "drift", "drift"), 1):
        cell = runner.Cell(TASK, runner.ARM_C, i, "none" if i < 3 else "moved", 0, "L1")
        bound = weekly.bind_week(cell)
        assert weekly.bind_week(bound) == bound
        assert bound.lineage == cell.lineage and bound.task.id == TASK.id
        assert bound.task.parameters == SPEC[slot]
        assert bound.task.check == weekly.expected(SPEC[slot])
        assert all(SPEC[slot][k] in bound.task.prompt for k in ("episode", "output_name"))
    assert TASK.parameters == SPEC["learn"] and "{episode}" in TASK.prompt


def plates(root):
    project = (Path(__file__).parent / "fixtures/weekly.mlt").read_bytes()
    for i, name in enumerate(weekly.PROJECTS, 1):
        folder = root / str(i)
        folder.mkdir(parents=True)
        (folder / "weekly.mlt").write_bytes(project.replace(b"ember.mp4", name.encode()))
        (folder / name).write_bytes(b"stub")
        assert vm_macos.file_digest(folder / "weekly.mlt") == weekly.PROJECTS[name]


def test_selective_staging(tmp_path, monkeypatch):
    root = tmp_path / "inputs"
    monkeypatch.setenv("HANDIWORK_WEEKLY_DIR", str(root))
    stage_repo(tmp_path / "default")
    assert not (tmp_path / "default/eval-bench/weekly-inputs").exists()
    plates(root)
    (root / "1/private.txt").touch()
    stage_repo(tmp_path / "named", tasks=f"other,{TASK.id}")
    staged = tmp_path / "named/eval-bench/weekly-inputs"
    assert len(list(staged.glob("*/*"))) == 6
    assert not (staged / "1/private.txt").exists()
    clip = root / "1/ember.mp4"
    clip.unlink()
    clip.symlink_to(root / "1/private.txt")
    with pytest.raises(ValueError, match="linked"):
        stage_repo(tmp_path / "bad", tasks=TASK.id, weekly_dir=root)


def test_fail_closed_setup(guest, tmp_path, monkeypatch):
    root = tmp_path / "weekly-inputs"
    plates(root)
    mac = guest.macos
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(RuntimeError, match="Effects"):
        mac.do_steps(TASK.setup, dict(run_index=3, drift="layout"))
    (root / "1/weekly.mlt").write_text("unexpected")
    with pytest.raises(ValueError, match="qualified"):
        mac.do_steps(TASK.setup, dict(run_index=1, drift="none"))
    folder = paths.inside_tmp(weekly.ROOT)
    folder.rmdir()
    other = folder.parent / "other"
    other.mkdir()
    folder.symlink_to(other)
    with pytest.raises(ValueError, match="redirected"):
        mac.do_step("reset_tmp_dir", weekly.ROOT, {})
    assert other.exists()


@pytest.mark.skipif(not (paths.AGENT_CORE_DIR / ".venv").exists(), reason="requires in-process core")
@pytest.mark.parametrize("suffix", ["", ".mp4"])
async def test_weekly_compile_and_replay(tmp_path, monkeypatch, suffix):
    # The sim models editable controls and moved drift, not a native timeline or encoder.
    from harness import in_process

    spec = runner.load_spec("modal_form")
    spec.update(
        task_id=TASK.id,
        parameters=TASK.parameters,
        expected_state={"name": "{episode}", "email": "{output_name}" + suffix},
    )
    spec["steps"] = [
        spec["steps"][0],
        {"action": "click", "target": "input-name", "label": "Title"},
        {"action": "type", "text": "{episode}", "label": "Type title"},
        spec["steps"][1],
        {"action": "type", "text": "{output_name}" + suffix, "label": "Type output stem"},
        spec["steps"][-1],
    ]
    if suffix:
        spec["steps"][2:3] = [
            {"action": "type", "text": part, "label": "Type title"} for part in ("EM", "BER")
        ]
    original = in_process.write_mock_script
    monkeypatch.setattr(
        in_process, "write_mock_script", lambda path, **kw: original(path, specs={"modal_form": spec}, **kw)
    )
    monkeypatch.setattr(runner, "load_spec", lambda _: spec)
    args = runner.parse_args(
        [
            "--mode",
            "sim",
            "--in-process",
            "--arms",
            "c",
            "--drift-types",
            "moved",
            "--results-dir",
            str(tmp_path),
            "--mock-latency-ms",
            "0",
        ]
    )
    run = runner.Runner(args, [replace(TASK, sandbox="modal_form", bundle_id=None)])
    try:
        await run.setup()
        cold = run.cells[0]
        execute = run.execute
        seen = []

        async def observe(cell):
            slot = ("learn", "repeat", "drift", "drift")[cell.run_index - 1]
            spec["parameters"] = SPEC[slot]
            out = await execute(cell)
            assert out["success"] and out["result"]["ok"]
            assert run._request_task_id(cell) == run._request_task_id(cold)
            seen.append(cell.run_index)
            if cell is cold:
                steps = run.documents[cold.lineage]["steps"]
                assert [s["text"] for s in steps if s["action"] == "type"] == [
                    "{{episode}}",
                    "{{output_name}}" + suffix,
                ]
            else:
                assert out["result"]["telemetry"]["vlm_calls"] == 0
            return out

        monkeypatch.setattr(run, "execute", observe)
        await run.run()
        assert seen == [1, 2, 3, 4]
        assert not (tmp_path / "heal_checks.jsonl").exists()
    finally:
        await run.teardown()


def encode(args, output):
    subprocess.run(
        [
            FFMPEG,
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            *args,
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "ultrafast",
            "-crf",
            "15",
            str(output),
        ],
        check=True,
        timeout=30,
    )


def source_video(path):
    encode(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=30:duration=8",
            "-vf",
            "drawbox=x=0:y=500:w=iw:h=220:color=black:t=fill",
        ],
        path,
    )


def export(source, output, *, count=5, start=0, frames=180, fade=1.5):
    # Separated white marks stand in for the title. This deliberately cannot prove spelling.
    filters = [f"trim=start_frame={start}:end_frame={start + frames}", "setpts=PTS-STARTPTS"]
    filters.extend(f"drawbox=x={40 + i * 55}:y=560:w=30:h=60:color=white:t=fill" for i in range(count))
    filters.append(f"fade=t=out:st={6 - fade}:d={fade}")
    encode(["-i", str(source), "-vf", ",".join(filters)], output)


@media
def test_decoded_edit_and_rejections(tmp_path):
    source, output = tmp_path / "ember.mp4", tmp_path / "weekly-ember.mp4"
    source_video(source)

    def inspect(**kwargs):
        export(source, output, **kwargs)
        return weekly.inspect_edit(source, output, TASK.check, FFMPEG, shutil.which("ffprobe"))

    ok, info = inspect()
    assert ok and info["frames"] == 180 and info["start_offset_frames"] == 0
    assert info["fade_out"]["seconds"] == pytest.approx(1.5, abs=0.1)
    ok, late = inspect(start=12)
    assert not ok and late["start_offset_frames"] == 12
    assert not inspect(frames=173)[0]
    assert not inspect(fade=0.7)[0]
    assert not inspect(count=4)[0]


@media
async def test_guest_setup_request_export_and_cleanup(guest, tmp_path, monkeypatch):
    root = tmp_path / "weekly-inputs"
    plates(root)
    source_video(root / "2/undertow.mp4")
    monkeypatch.setattr(vm_macos, "SHOTCUT_BIN", str(Path(FFMPEG).parent))
    cell = runner.Cell(TASK, runner.ARM_B, 2, "none", 0)
    folder = paths.inside_tmp(weekly.ROOT)
    source, output = folder / "undertow.mp4", folder / "weekly-undertow.mp4"

    def handle(req):
        if req.url.path == "/health":
            return httpx.Response(
                200, json=dict(daemon_version="1", provider="anthropic", model="test", memory_enabled=False)
            )
        assert req.url.path == "/api/run"
        assert req.extensions["timeout"]["read"] == 1200
        body = json.loads(req.content)
        assert body["parameters"] == SPEC["repeat"] and body["max_steps"] == 70
        assert "UNDERTOW" in body["prompt"] and "weekly-undertow" in body["prompt"]
        assert any(cmd[-2:] == ["--args", str(folder / "weekly.mlt")] for cmd in guest.macos.run.commands)
        assert (folder / "weekly.mlt").read_bytes() == (root / "2/weekly.mlt").read_bytes()
        export(source, output, count=8)
        return httpx.Response(
            200,
            json=dict(
                run_id=body["run_id"],
                arm=body["arm"],
                task_id=body["task_id"],
                ok=True,
                steps=[],
                telemetry=dict(total_latency_ms=1, input_tokens=0, output_tokens=0, vlm_calls=0, cost_usd=0),
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as guest.http:
        out = await guest.execute(cell)
    assert out["success"] and not folder.exists()
    run_id = out["row"]["run_id"]
    info = json.loads((guest.trace_dir / f"{run_id}.json").read_text())["evidence"]
    assert info["glyphs"] == 8 and info["source_unchanged"] and not info["extra_files"]
    with Image.open(guest.trace_dir / info["title_sample"]) as image:
        assert image.size == (960, 180)


def test_reject_wrong_case_changed_source_and_links(guest, tmp_path):
    plates(tmp_path / "weekly-inputs")
    ctx = dict(run_index=1, drift="none")
    mac = guest.macos
    mac.do_steps(TASK.setup, ctx)
    with pytest.raises(ValueError, match="prepared inputs"):
        mac.check(replace(TASK, check=weekly.expected(SPEC["repeat"])), "", "")
    output = paths.inside_tmp(TASK.check["path"])
    wrong = output.with_name("Weekly-Ember.mp4")
    wrong.touch()
    assert not mac.check(TASK, "", "")[0]
    wrong.unlink()
    with pytest.raises(ValueError, match="redirected"):
        weekly.fixture_path(output)
    output.symlink_to(output.parent / "weekly.mlt")
    with pytest.raises(ValueError, match="redirected"):
        mac.check(TASK, "", "")
    output.unlink()
    output.touch()
    paths.inside_tmp(TASK.check["source"]).write_bytes(b"changed")
    ok, info = mac.check(TASK, "", "")
    assert not ok and not info["source_unchanged"]
