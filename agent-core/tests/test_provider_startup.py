"""Model SDK imports are a large part of core startup on a fresh interpreter."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# The regular suite imports both SDKs for fixture tests. Probe a fresh process so
# test order cannot mask an accidental import. No network or client is needed.
PROBE = """
import json
import socket
import sys


def forbidden(*args, **kwargs):
    raise AssertionError("The offline startup check attempted to use the network")


socket.socket.connect = socket.socket.bind = forbidden

from fastapi.testclient import TestClient
from handiwork_core.main import app

with TestClient(app, base_url="http://127.0.0.1:18420") as client:
    router = app.state.service.router
    loaded = sorted({"anthropic", "openai"}.intersection(sys.modules))
    assert not router.providers
    res = client.get("/health")
    assert res.status_code == 200
    assert loaded == sorted({"anthropic", "openai"}.intersection(sys.modules))
    print(json.dumps([res.json()["provider"], loaded]))
"""


@pytest.mark.parametrize(
    "mode, settings, expected",
    [
        ("none", {"OPENAI_API_KEY": "fixture", "ANTHROPIC_API_KEY": "fixture"}, []),
        ("mock", {}, []),
        ("auto", {}, []),
        ("auto", {"LOCAL_VLM_URL": "http://127.0.0.1:8080/v1"}, ["openai"]),
        ("auto", {"ANTHROPIC_API_KEY": "fixture"}, ["anthropic", "openai"]),
        ("auto", {"OPENAI_API_KEY": "fixture"}, ["openai"]),
        ("local", {}, ["openai"]),
        ("anthropic", {}, ["anthropic"]),
        ("openai", {}, ["openai"]),
    ],
)
def test_only_configured_sdks_load_at_startup(tmp_path, mode, settings, expected):
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "PYTHON_DOTENV_DISABLED": "1",
        "HANDIWORK_VLM": mode,
        **settings,
    }
    result = subprocess.run(
        [sys.executable, "-c", PROBE], env=env, cwd=tmp_path, text=True, capture_output=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [mode, expected]
