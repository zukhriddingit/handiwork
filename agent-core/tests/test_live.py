import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from handiwork_core.contracts import SCHEMAS
from handiwork_core.vlm.provider import Reply


@pytest.fixture
def example():
    return json.loads((SCHEMAS / "fixtures" / "live_examples.json").read_text())["live_frame"]


@pytest.fixture
def local(client, monkeypatch):
    monkeypatch.delenv("LOCAL_VLM_URL", raising=False)
    router = client.app.state.service.router
    router.mode = "local"
    backend = SimpleNamespace(model="test", call=AsyncMock(return_value=Reply({"answer": "Dark gray."})))
    backend.close = AsyncMock()
    router.providers["local"] = backend
    return backend


def test_frame_only_reads_and_answers(client, local, example):
    assert client.get("/api/live").json() == {"provider": "local", "model": "test"}
    reply = client.post("/api/live", json=example)
    assert reply.status_code == 200 and reply.json() == {"answer": "Dark gray."}
    frame = local.call.await_args.args[0]
    assert frame.images == [("image/jpeg", example["jpeg"])]
    assert list(frame.schema["properties"]) == ["answer"]
    assert not client.app.state.service.active_id
    assert client.get("/api/skills").json() == []


@pytest.mark.parametrize("mode", ["auto", "none", "mock"])
def test_live_never_chooses_a_different_provider(client, local, example, mode):
    client.app.state.service.router.mode = mode
    assert client.get("/api/live").json() == {}
    assert client.post("/api/live", json=example).status_code == 409
    local.call.assert_not_called()


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1@elsewhere", "http://localhost.other/v1", "https://remote/v1"]
)
def test_live_refuses_remote_local_endpoints(client, local, example, monkeypatch, url):
    monkeypatch.setenv("LOCAL_VLM_URL", url)
    assert client.get("/api/live").json() == {}
    assert client.post("/api/live", json=example).status_code == 409
    local.call.assert_not_called()


@pytest.mark.parametrize("bad", [{"jpeg": "secret!"}, {"act": "delete"}, {"question": "secret!" * 150}])
def test_live_rejects_and_redacts_bad_input(client, local, example, bad):
    response = client.post("/api/live", json=example | bad)
    assert response.status_code == 422 and "secret!" not in response.text
    local.call.assert_not_called()


def test_locked_and_mismatched_calls_do_not_reach_model(client, local, example):
    assert client.post("/api/live", json=example | {"model": "other"}).status_code == 409
    assert client.post("/api/live", json=example | {"provider": "anthropic"}).status_code == 409
    for lock in (client.app.state.service.busy, client.app.state.service.live_lock):
        client.portal.call(lock.acquire)
        try:
            assert client.post("/api/live", json=example).status_code == 409
        finally:
            client.portal.call(lock.release)
    local.call.assert_not_called()


def test_no_token_or_untrusted_origin(client, local, example):
    path = "/api/live"
    assert client.post(path, json=example, headers={"origin": "https://remote"}).status_code == 403
    assert client.post(path, json=example, headers={"x-handiwork-token": "wrong"}).status_code == 401
    assert client.get(path, headers={"x-handiwork-token": "wrong"}).status_code == 401
    local.call.assert_not_called()


def test_bad_output_has_no_authority(client, local, example):
    local.call.return_value = Reply(None, error="INVALID_MODEL_OUTPUT")
    assert client.post("/api/live", json=example).status_code == 502
    assert not client.app.state.service.active_id
    local.call.return_value = Reply({"answer": "  "})
    assert client.post("/api/live", json=example).status_code == 502


def test_limit_before_decode(client, local):
    reply = client.post("/api/live", content=b"z" * 1_550_001)
    assert reply.status_code == 413
    local.call.assert_not_called()
