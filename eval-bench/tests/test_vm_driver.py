"""Exercise the host driver against an executable fake Tart; no VM or sockets."""

import hashlib
import json
import os
import subprocess
import sys

import pytest

from harness.weekly import PROJECTS
from vm import run_in_vm as driver


def test_weekly_run_stages_qualified_inputs_from_the_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv("HANDIWORK_WEEKLY_DIR", raising=False)
    driver.stage_repo(tmp_path, tasks="dense_shotcut_weekly_moved")
    root = tmp_path / "eval-bench/weekly-inputs"
    for week, (clip, digest) in enumerate(PROJECTS.items(), 1):
        folder = root / str(week)
        assert {file.name for file in folder.iterdir()} == {clip, "weekly.mlt"}
        assert hashlib.sha256((folder / "weekly.mlt").read_bytes()).hexdigest() == digest
        assert (folder / clip).read_bytes()[4:8] == b"ftyp"


# The fake uses its own directory for state so it needs no environment variables.
FAKE = """#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
state = Path(__file__).parent
args = sys.argv[1:]
with (state / "commands").open("a") as f:
    f.write(json.dumps(args) + "\\n")
if args[:2] == ["exec", "-i"]:
    with (state / "stdin").open("a") as f:
        f.write(json.dumps([args[6], sys.stdin.read()]) + "\\n")
assert not any("API_KEY" in k for k in os.environ)
op = args[0]
if op == "clone" and (state / "exists").exists():
    sys.exit(1)
if op == "run":
    share = Path(next(a.split(":", 1)[1][:-3] for a in args if a.startswith("--dir=handiwork:")))
    assert (share / "eval-bench/runner.py").is_file()
    assert (share / "agent-core/src/handiwork_core/vlm/pricing.toml").is_file()
    assert (share / "shared/schemas/run.schema.json").is_file()
    assert not list(share.rglob(".env*"))
    (state / "mounted").write_text(next(a.split(":",1)[1] for a in args if a.startswith("--dir=results:")))
    while not (state / "stopped").exists():
        time.sleep(0.02)
elif op == "stop":
    (state / "stopped").touch()
elif op == "exec" and args[2] == "true":
    sys.exit(0 if (state / "mounted").exists() else 1)
elif op == "exec" and any("grep -Fxq" in a and "benchmark build" in a for a in args):
    sys.exit(1 if (state / "missing_marker").exists() else 0)
elif op == "exec" and "runner.py" in args:
    sys.exit(1 if (state / "fail").exists() else 0)
elif op == "exec" and args[-1].endswith("My Shared Files/results/"):
    if (state / "export_fail").exists():
        sys.exit(23)  # rsync: partial transfer (a full host disk)
    out = Path((state / "mounted").read_text())
    (out / "runs.jsonl").write_text('{"run_id":"partial-or-complete"}\\n')
    if (state / "movie").exists():
        (out / "screen.mov").write_bytes(b"movie")
"""


TOKEN = "never-print-this-api-token"


@pytest.mark.parametrize("installed", [True, False])
def test_prepare_chrome_uses_only_guest_user_agents_and_processes(installed, capsys):
    calls = []
    paths = [
        "/Users/admin/Library/LaunchAgents/com.google.GoogleUpdater.wake.plist",
        "/Library/LaunchAgents/com.google.keystone.agent.plist",
    ]

    def guest(*args, **options):
        assert options == dict(timeout=5, check=False, capture_output=True)
        calls.append(args)
        out = ""
        if args[0] == "id":
            out = "501"
        elif args[0] == "sh":
            assert '"$HOME/Library/LaunchAgents" /Library/LaunchAgents' in args[2]
            assert "com.google.GoogleUpdater.*.plist" in args[2] and "com.google.keystone.*.plist" in args[2]
            out = "\n".join(paths) if installed else ""
        elif args[0] == "ps":
            assert args[1:] == ("-U", "501", "-o", "pid=,comm=")
            out = "900 /Applications/Google Chrome.app/Contents/MacOS/Google Chrome\n901 GoogleUpdaterHelper"
            if installed:
                out += "\n 123 /Library/Application Support/Google/GoogleUpdater"
                out += "\n456 GoogleSoftwareUpdateAgent"
        elif args[0] == "/usr/libexec/PlistBuddy":
            assert args[2:] == (
                "Print :CFBundleShortVersionString", "/Applications/Google Chrome.app/Contents/Info.plist",
            )
            out = "141.0.1234.56"
        return subprocess.CompletedProcess(args, 0, stdout=out.encode())

    assert driver.prepare_guest_chrome(guest) == "141.0.1234.56"
    changes = [cmd for cmd in calls if cmd[0] in ("launchctl", "kill")]
    expected = [("launchctl", "bootout", "gui/501", path) for path in paths]
    expected.extend([("kill", "-TERM", "123"), ("kill", "-TERM", "456")])
    assert changes == (expected if installed else [])
    if installed:
        output = capsys.readouterr().out
        assert "Guest unloaded com.google.keystone.agent.plist" in output and "pid 123" in output


def test_guest_updater_timeout_and_missing_chrome_are_nonfatal():
    def guest(*args, **options):
        if args[0] == "id":
            raise subprocess.TimeoutExpired(args, options["timeout"])
        assert args[0] == "/usr/libexec/PlistBuddy"
        return subprocess.CompletedProcess(args, 1)

    assert driver.prepare_guest_chrome(guest) is None


@pytest.mark.parametrize("case", ["success", "runner_failure", "clone_collision"])
def test_fake_tart_lifecycle(tmp_path, monkeypatch, case, capsys):
    repo = tmp_path / "repo with spaces"
    driver.stage_repo(repo)
    (repo / ".env.fixture").write_text("never-share-this-test-value")
    (repo / "eval-bench/.env.fixture").write_text("never-share-this-test-value")
    monkeypatch.setattr(driver, "REPO", repo)
    monkeypatch.setattr(driver, "core_model", lambda: driver.BENCHMARK_MODEL)
    fake = tmp_path / "tart"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "never-share-this-test-value")
    monkeypatch.setenv("OPENAI_API_KEY", "never-share-this-test-value")
    monkeypatch.setenv("HANDIWORK_API_TOKEN", TOKEN)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_in_vm.py",
            "prepared",
            "--run-name",
            "trial1",
            "--tasks",
            "dense_safari_export_csv",
            "--arms",
            "b",
        ],
    )
    if case == "success":
        driver.main()
    else:
        (tmp_path / ("fail" if case == "runner_failure" else "exists")).touch()
        with pytest.raises(subprocess.CalledProcessError):
            driver.main()
    raw = (tmp_path / "commands").read_text()
    printed = capsys.readouterr().out
    assert "never-share-this-test-value" not in raw + printed
    assert TOKEN not in raw + printed  # the token goes to the guest on stdin only
    commands = [json.loads(line) for line in raw.splitlines()]
    assert commands[0] == ["clone", "prepared", "trial1"]
    if case == "clone_collision":
        assert len(commands) == 1
        return
    assert commands[-2:] == [["stop", "trial1"], ["delete", "trial1"]]
    assert ["exec", "trial1", "true"] in commands
    assert ["exec", "trial1", "rsync", "-a", driver.SHARE + "/", driver.GUEST + "/"] in commands
    benchmark = next(c for c in commands if "runner.py" in c)
    assert commands.index(["exec", "trial1", "id", "-u"]) < commands.index(benchmark)
    assert benchmark[:4] == ["exec", "-i", "trial1", "/bin/sh"] and benchmark[6] == "runner"
    assert 'export HANDIWORK_API_TOKEN; exec "$@"' in benchmark[5]
    stdin = dict(json.loads(line) for line in (tmp_path / "stdin").read_text().splitlines())
    assert stdin == {"daemon": TOKEN + "\n", "runner": TOKEN + "\n"}
    benchmark = benchmark[5:]
    assert benchmark[2:8] == [
        "env",
        "HANDIWORK_VM_RUN_NAME=trial1",
        "/opt/homebrew/bin/uv",
        "run",
        "--frozen",
        "--directory",
    ]
    assert benchmark[8] == driver.GUEST + "/eval-bench"
    assert benchmark[benchmark.index("--mode") : benchmark.index("--vlm")] == [
        "--mode",
        "real",
        "--vm",
        "--core-url",
        "http://192.168.64.1:18420",
    ]
    assert benchmark[-2:] == ["--tasks", "dense_safari_export_csv"]
    daemon = next(c for c in commands if "/Users/admin/handiwork/bin/HandiworkDaemon" in " ".join(c))
    assert "HANDIWORK_BENCHMARK_AUTOPILOT=1 " in daemon[5]
    assert daemon[-1] == "ws://192.168.64.1:18420/ws"
    assert 'HANDIWORK_API_TOKEN="$secret" HANDIWORK_WS_URL="$1"' in daemon[5]
    assert commands[-3][-1] == driver.EXPORT + "/"
    assert (repo / "eval-bench/results/vm/trial1/runs.jsonl").is_file()


def _drive(tmp_path, monkeypatch, *extra):
    repo = tmp_path / "repo with spaces"
    driver.stage_repo(repo)
    monkeypatch.setattr(driver, "REPO", repo)
    monkeypatch.setattr(driver, "core_model", lambda: driver.BENCHMARK_MODEL)
    monkeypatch.setattr(driver, "start_recording", lambda guest, results: None)
    fake = tmp_path / "tart"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("HANDIWORK_API_TOKEN", TOKEN)
    monkeypatch.setattr(sys, "argv", ["run_in_vm.py", "prepared", "--run-name", "trial1", *extra])
    return repo


@pytest.mark.parametrize("enabled", [True, False])
def test_login_banners_are_opt_in_and_cleared_before_the_runner(tmp_path, monkeypatch, enabled):
    _drive(tmp_path, monkeypatch, *(["--clear-notifications"] if enabled else []))
    driver.main()
    commands = [json.loads(line) for line in (tmp_path / "commands").read_text().splitlines()]
    clear = ["exec", "trial1", "osascript", f"{driver.SHARE}/{driver.CLEAR_NOTES}"]
    assert commands.count(clear) == int(enabled)
    if enabled:
        assert commands.index(clear) < next(i for i, cmd in enumerate(commands) if "runner.py" in cmd)


def test_guest_requires_benchmark_build(tmp_path, monkeypatch):
    _drive(tmp_path, monkeypatch)
    (tmp_path / "missing_marker").touch()
    with pytest.raises(RuntimeError, match="DHANDIWORK_BENCHMARK"):
        driver.main()
    commands = [json.loads(line) for line in (tmp_path / "commands").read_text().splitlines()]
    assert not any("runner.py" in args for args in commands)
    assert commands[-2:] == [["stop", "trial1"], ["delete", "trial1"]]


@pytest.mark.parametrize(
    "case", ["export_failure", "missing_recording", "runner_failure_no_movie", "recorded"]
)
def test_clone_is_kept_when_results_or_recording_are_missing(tmp_path, monkeypatch, capsys, case):
    """Finding 4 and 8: the clone holds the only copy of what did not reach the host."""
    record = [] if case == "export_failure" else ["--record"]
    _drive(tmp_path, monkeypatch, *record)
    (tmp_path / {"export_failure": "export_fail", "recorded": "movie"}.get(case, "unused")).touch()
    if case == "runner_failure_no_movie":
        (tmp_path / "fail").touch()
    if case == "recorded":
        driver.main()
    else:
        with pytest.raises((subprocess.CalledProcessError, RuntimeError)):
            driver.main()
    commands = [json.loads(line) for line in (tmp_path / "commands").read_text().splitlines()]
    printed = capsys.readouterr().out
    assert ["stop", "trial1"] in commands
    if case == "recorded":
        assert commands[-1] == ["delete", "trial1"] and "KEPT" not in printed
        return
    assert ["delete", "trial1"] not in commands
    reason = "the requested screen recording is missing"
    if case == "export_failure":
        reason = "copying the results"
    assert f"KEPT clone trial1: {reason}" in printed
    copy = "tart exec trial1 rsync -a --omit-dir-times --no-perms /Users/admin/handiwork/results/trial1/"
    assert copy in printed
    assert "tart stop trial1 && tart delete trial1" in printed
    assert TOKEN not in printed


def test_driver_needs_the_core_token(tmp_path, monkeypatch, capsys):
    _drive(tmp_path, monkeypatch)
    monkeypatch.delenv("HANDIWORK_API_TOKEN")
    with pytest.raises(SystemExit):
        driver.main()
    assert "HANDIWORK_API_TOKEN" in capsys.readouterr().err
    assert not (tmp_path / "commands").exists()  # no clone was made


@pytest.mark.parametrize("model", ["claude-opus-5-5", None])
def test_refuses_a_core_on_another_model(tmp_path, monkeypatch, model):
    """preview-rerun-1, -2 and sheetfix-1 ran on the core's default model (Opus) by mistake."""
    _drive(tmp_path, monkeypatch)
    monkeypatch.setattr(driver, "core_model", lambda: model)
    monkeypatch.setattr(driver, "CORE_WAIT_S", 0)
    with pytest.raises(RuntimeError) as err:
        driver.main()
    expected = "claude-opus-5-5, not claude-haiku-5-5" if model else "no core answered"
    assert expected in str(err.value)
    commands = [json.loads(line) for line in (tmp_path / "commands").read_text().splitlines()]
    assert not any("runner.py" in c for c in commands)  # nothing ran on the wrong model
    assert commands[-1] == ["delete", "trial1"]


def test_the_model_is_checked_after_the_clone_boots(tmp_path, monkeypatch):
    """A core started beside the driver binds only once the clone's bridge exists."""
    _drive(tmp_path, monkeypatch)
    seen = []

    def model():
        seen.append((tmp_path / "mounted").exists())
        return driver.BENCHMARK_MODEL

    monkeypatch.setattr(driver, "core_model", model)
    driver.main()
    assert seen == [True]


def test_expect_model_any_skips_the_check(tmp_path, monkeypatch):
    _drive(tmp_path, monkeypatch, "--expect-model", "any")
    monkeypatch.setattr(driver, "core_model", lambda: "claude-opus-5-5")
    driver.main()
    commands = [json.loads(line) for line in (tmp_path / "commands").read_text().splitlines()]
    assert any("runner.py" in c for c in commands)
