import json
from unittest.mock import AsyncMock

import pytest

from handiwork_core.grounding.action_schema import ACTION
from handiwork_core.vlm.local import BUTTON, LocalProvider, single_button
from handiwork_core.vlm.openai import OpenAIProvider
from handiwork_core.vlm.provider import Request


def click(obs, intent="Click the Export button once", **context):
    ctx = dict(
        purpose="next_action", arm="arm_b_hybrid_ax_vlm", steps_completed=0, intent=intent, observation=obs
    )
    return Request(
        "normal rules",
        "rendered controls",
        [("image/png", "window"), ("image/png", "crop")],
        ACTION,
        ctx | context,
    )


def test_compact_click_requires_one_named_button(observation):
    assert single_button(click(observation)) == (1, "Export")
    assert single_button(click(observation, "click save button.")) == (3, "Save")
    for intent in ("Click File name button", "Click Export button and confirm", "Click missing button"):
        assert single_button(click(observation, intent)) is None
    assert single_button(click(observation, arm="arm_a_pure_vlm")) is None
    assert single_button(click(observation, purpose="heal")) is None
    observation["ax_tree_json"]["nodes"][-1]["title"] = "Export"
    assert single_button(click(observation)) is None


def response(**fields):
    return json.dumps(
        dict(observation="Export visible", done=False, ax_id=1, risk_level="caution", confidence=0.91)
        | fields
    )


async def test_compact_click_preserves_risk_and_uses_only_window(monkeypatch, observation):
    call = AsyncMock(return_value=response(risk_level="destructive"))
    monkeypatch.setattr(OpenAIProvider, "complete", call)
    original = click(observation)
    result = await LocalProvider().call(original)
    assert result.error is None
    assert result.data["action"] == "click" and result.data["ax_id"] == 1
    assert result.data["risk_level"] == "destructive" and result.data["modifiers"] == []
    compact = call.await_args.args[0]
    assert compact.schema is BUTTON and compact.images == original.images[:1]
    assert original.schema is ACTION and len(original.images) == 2


@pytest.mark.parametrize("bad", [dict(ax_id=3), dict(done=True), dict(ax_id=None), dict(key="return")])
async def test_no_retargeting_or_early_success(monkeypatch, observation, bad):
    monkeypatch.setattr(OpenAIProvider, "complete", AsyncMock(return_value=response(**bad)))
    result = await LocalProvider().call(click(observation))
    assert result.error and result.data is None


async def test_verification_cannot_repeat_click(monkeypatch, observation):
    call = AsyncMock(return_value=response())
    monkeypatch.setattr(OpenAIProvider, "complete", call)
    request = click(observation, steps_completed=1)
    assert (await LocalProvider().call(request)).error == "BUTTON_NOT_CONFIRMED"
    call.return_value = response(done=True, ax_id=None)
    result = await LocalProvider().call(request)
    assert result.data["done"] and result.data["action"] is None
