"""Compatibility checks for the JSON read path used by Store.unpack."""

import json
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from handiwork_core.compiler.skill_schema import Skill
from handiwork_core.contracts import SCHEMAS, skill_validator, validator
from handiwork_core.memory.episodic_store import Store

FX = SCHEMAS / "fixtures"


def example():
    return json.loads((FX / "skill_example.json").read_text())


@pytest.mark.parametrize("document", ["skill_example", "drag_examples", "hover_examples"])
def test_native_skill_schema_agrees_with_reference(document):
    source = json.loads((FX / f"{document}.json").read_text())
    skill = source.get("skill", source)
    reference = validator(Skill.reference)
    compiled = skill_validator()
    assert compiled.is_valid(skill)
    assert Skill.model_validate_json(json.dumps(skill)).root == skill
    candidates = [skill | {"version": True}, skill | {"extra": "invalid"}]
    candidates.extend({k: v for k, v in skill.items() if k != key} for key in skill)
    for step in skill["steps"]:
        variants = [step | {"risk_level": "unknown"}, step | {"ax_selector": {"role": 7}}]
        variants.extend({k: v for k, v in step.items() if k != key} for key in step)
        candidates.extend(skill | {"steps": [variant]} for variant in variants)
    drag = json.loads((FX / "drag_examples.json").read_text())
    candidates.extend(skill | {"steps": [bad]} for bad in drag["invalid_steps"])
    for item in candidates:
        assert compiled.is_valid(item) == reference.is_valid(item)


def test_saved_skills_use_compiled_checks_and_still_require_valid_dependencies():
    skill = example()
    row = {"document": json.dumps(skill), "context": "{}", "task_id": "test"}
    with patch("handiwork_core.contracts.validator", side_effect=AssertionError):
        assert Store.unpack(row) == (skill, {}, "test")
        skill["steps"][0]["depends_on"] = ["s4"]
        with pytest.raises(ValidationError, match="Cyclic"):
            Store.unpack(row | {"document": json.dumps(skill)})


def test_python_input_and_page_origin_keep_python_schema_semantics():
    # The native validator maps Python tuples to arrays and interprets \s
    # differently for control characters in a browser site.
    skill = example()
    with pytest.raises(ValidationError, match="parameters violates"):
        Skill.model_validate(skill | {"parameters": ("filename",)})
    with patch("handiwork_core.contracts.skill_validator", side_effect=AssertionError):
        for site in ("https://example.org", "https://example.org\x1c"):
            value = skill | {"page_origin": site}
            if site.endswith("\x1c"):
                with pytest.raises(ValidationError, match="page_origin violates"):
                    Skill.model_validate_json(json.dumps(value))
            else:
                assert Skill.model_validate_json(json.dumps(value)).root == value


@pytest.mark.parametrize("error", [None, TypeError, ValueError, OverflowError])
def test_invalid_json_skill_errors_stay_redacted(error):
    skill = example()
    skill["steps"][0]["risk_level"] = "private text"
    with patch("handiwork_core.contracts.skill_validator", side_effect=error, wraps=skill_validator):
        with pytest.raises(ValidationError) as caught:
            Skill.model_validate_json(json.dumps(skill))
    message = caught.value.errors(include_input=False)[0]["msg"]
    assert "steps.0.risk_level violates skill.schema.json" in message
    assert "private text" not in message
