"""Declared parameters survive fragmented AX edits and literal file suffixes."""

import pytest
from test_compile_line_break import bind_text, compile_trace, player, text_area, typing


def compiled(entries, **parameters):
    skill, defaults = compile_trace("edit", "Edit the title", entries, parameters=parameters)
    return skill["steps"], defaults


@pytest.mark.parametrize("focused", [True, False])
def test_fragments_in_one_text_area(focused):
    start, partial, done = [text_area(value, focused) for value in ("", "EM", "EMBER")]
    steps, defaults = compiled(
        [typing(start, partial, "EM"), typing(partial, done, "BER")], episode="EMBER"
    )
    assert defaults == {"episode": "EMBER"}
    assert len(steps) == 1 and steps[0]["text"] == "{{episode}}"
    assert bind_text(steps[0], {"episode": "UNDERTOW"})["text"] == "UNDERTOW"


def test_split_typing_requires_evidence_in_one_field():
    first = typing(text_area(""), text_area("EM"), "EM")
    other = [text_area(value) for value in ("EM", "EMBER")]
    for obs in other:
        obs["ax_tree_json"]["nodes"][1]["identifier"] = "different"
    for second in [
        typing(*other, "BER"),
        typing(text_area("EM"), text_area("BER"), "BER"),
        typing(text_area("EM"), None, "BER"),
    ]:
        steps, _ = compiled([first, second], episode="EMBER")
        assert len(steps) == 2


def test_file_extension_and_return_are_literal_and_exact_takes_priority():
    entry = typing(player("field", ""), player("field", "weekly-ember.mp4"), "weekly-ember.mp4\n")
    steps, defaults = compiled([entry], output_name="weekly-ember")
    assert defaults == {"output_name": "weekly-ember"}
    assert steps[0]["text"] == "{{output_name}}.mp4\n"
    assert bind_text(steps[0], {"output_name": "weekly-undertow"})["text"] == "weekly-undertow.mp4\n"
    steps, _ = compiled([entry], output_name="weekly-ember", full="weekly-ember.mp4")
    assert steps[0]["text"] == "{{full}}\n"
    steps, _ = compiled([entry], episode="weekly-ember")
    assert steps[0]["text"] == "{{text}}\n"


def test_undo_removes_only_the_last_fragment_and_consent_is_never_merged():
    start, partial, done = [text_area(value) for value in ("", "EM", "EMBER")]
    first, second = typing(start, partial, "EM"), typing(partial, done, "BER")
    undo = typing(done, partial, "")
    undo.action = {"action": "undo"}
    steps, defaults = compiled([first, second, undo], episode="EMBER")
    assert len(steps) == 1 and defaults == {"text": "EM"}
    second.action["risk_level"] = "destructive"
    steps, _ = compiled([first, second], episode="EMBER")
    assert len(steps) == 2 and steps[1]["risk_level"] == "destructive"
