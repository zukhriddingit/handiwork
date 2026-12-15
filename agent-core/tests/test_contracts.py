import json
from unittest.mock import ANY, patch

import pytest
from pydantic import ValidationError

from handiwork_core.__main__ import main
from handiwork_core.compiler.skill_schema import Skill
from handiwork_core.contracts import (
    SCHEMAS,
    Envelope,
    EvalRow,
    Health,
    MockScript,
    RunQuery,
    RunRequest,
    RunResult,
    SkillsQuery,
    SkillSummary,
    ipc_validator,
    validator,
)

FX = SCHEMAS / "fixtures"


@pytest.mark.parametrize(
    "name,model",
    [
        ("run_query", RunQuery),
        ("skills_query", SkillsQuery),
        ("skill_summary", SkillSummary),
        ("run_request", RunRequest),
        ("run_result", RunResult),
        ("effect_changed_result", RunResult),
        ("eval_row", EvalRow),
        ("health", Health),
        ("skill_example", Skill),
        ("mock_script_example", MockScript),
    ],
)
def test_shared_documents(name, model):
    if name.endswith("example"):
        value = json.loads((FX / f"{name}.json").read_text())
    else:
        value = json.loads((FX / "run_examples.json").read_text())[name]
    assert json.loads(model.model_validate(value).model_dump_json()) == value


@pytest.mark.parametrize(
    "example", json.loads((FX / "ipc_examples.json").read_text()), ids=lambda e: e["envelope"]["type"]
)
def test_shared_envelopes(example):
    value = example["envelope"]
    assert ipc_validator().is_valid(value)
    assert Envelope.model_validate_json(json.dumps(value)).model_dump() == value
    # Check both the envelope and its discriminated payload, including extra
    # keys and missing required fields, against the independent Python validator.
    payload = value["payload"]
    mutations = [
        value | {"ts": True},
        value | {"type": "unknown"},
        value | {"payload": payload | {"extra": True}},
        *(value | {"payload": {k: v for k, v in payload.items() if k != key}} for key in payload),
    ]
    for candidate in mutations:
        assert ipc_validator().is_valid(candidate) == validator(Envelope.reference).is_valid(candidate)


def test_invalid_hash_flag_reports_only_schema_location():
    value = next(
        e["envelope"] for e in json.loads((FX / "ipc_examples.json").read_text())
        if "include_post_ax_hash" in e["envelope"]["payload"]
    )
    value["payload"]["include_post_ax_hash"] = "private text"
    with pytest.raises(ValidationError) as error:
        Envelope.model_validate(value)
    message = error.value.errors(include_input=False)[0]["msg"]
    assert "violates ipc.schema.json" in message and "private text" not in message


def test_dependencies():
    skill = json.loads((FX / "skill_example.json").read_text())
    skill["steps"][0]["depends_on"] = ["s4"]
    with pytest.raises(ValidationError, match="Cyclic"):
        Skill.model_validate(skill)


def test_entrypoint(monkeypatch):
    monkeypatch.setenv("HANDIWORK_PORT", "18333")
    with patch("handiwork_core.__main__.uvicorn.run") as run:
        main()
    run.assert_called_once_with("handiwork_core.main:app", host="127.0.0.1", port=18333, log_config=ANY)
    # The token-redacting filter is on every uvicorn handler.
    config = run.call_args.kwargs["log_config"]
    assert all("redact_tokens" in handler["filters"] for handler in config["handlers"].values())


@pytest.mark.parametrize("kind", ["flight_path_preview", "execute_step"])
async def test_native_daemon_requires_capture_echo(kind):
    from handiwork_core.contracts import CoreError
    from handiwork_core.ipc import Session

    session = Session(None)
    session.hello = json.loads((FX / "ipc_examples.json").read_text())[0]["envelope"]["payload"]
    with pytest.raises(CoreError, match="MISSING_OBSERVATION_ID"):
        await session.send(kind, {})


def preview_example():
    return next(
        e["envelope"] for e in json.loads((FX / "ipc_examples.json").read_text())
        if e["envelope"]["type"] == "flight_path_preview"
    )


def test_discarded_request_bounds():
    preview = preview_example()
    examples = json.loads((FX / "discarded_request_ids.json").read_text())
    for ids in examples["valid"]:
        preview["payload"]["discarded_request_ids"] = ids
        Envelope.model_validate(preview)
    for ids in examples["invalid"]:
        preview["payload"]["discarded_request_ids"] = ids
        with pytest.raises(ValidationError):
            Envelope.model_validate(preview)


async def test_concurrent_discard_survives_send():
    from handiwork_core.ipc import Session

    batches = []

    class Socket:
        async def send_json(self, envelope):
            batches.append(envelope["payload"]["discarded_request_ids"])
            if len(batches) == 1:
                session.discarded.append("during")

    session = Session(Socket())
    session.discarded.extend(["before", "before"])
    for _ in range(2):
        await session.send("flight_path_preview", preview_example()["payload"])
    assert batches == [["before"], ["during"]]
    assert not session.discarded
