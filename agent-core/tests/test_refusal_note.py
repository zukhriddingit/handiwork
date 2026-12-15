"""Round 29, G6 (Gemini r28 should-fix 4): what the model is told after a refused drag."""

import test_weekly_30 as weekly
from test_weekly_30 import REFUSED, archive  # noqa: F401

from handiwork_core import runner
from handiwork_core.grounding.drag_landing import Landing
from handiwork_core.grounding.hybrid_grounder import Target

FRAME = dict(x=0, y=30, w=1024, h=680)
GRIP = Target(310.9, 533.0, drop=Target(279.2, 533.0))


def note(**fields):
    landing = Landing(FRAME, (340.0, 533.0), (308.0, 533.0), 32.0, edge=(311.0, 533.0), **fields)
    return runner.refusal_note("GESTURE_CHANGED", dict(action="drag"), GRIP, landing)


def test_hover_revealed_mark_is_hovered_again():
    text = note(dragged="the fade handle")
    assert "The fade handle is still where it landed" in text
    assert text.endswith("Hover there again, then grip the revealed mark.")


def test_visible_edge_is_gripped_where_it_is():
    """A trimmed clip end shows without a hover: hovering for it first is no advice."""
    text = note(visible_edge=True, dragged="the clip's right edge")
    assert "The edge you dragged is still where it landed" in text
    assert "Hover" not in text and text.endswith("Grip it there; it shows without a hover.")


def test_clip_body_is_gripped_where_it_is():
    text = note(item=object())
    assert "The clip you dragged is still where it landed" in text and "Hover" not in text


def test_no_landing_says_locate_it_again():
    text = runner.refusal_note("GESTURE_CHANGED", dict(action="drag"), GRIP)
    assert text.endswith("Locate it again.") and "nothing was pressed" in text


def test_landing_only_in_its_own_view(client, observation, archive, monkeypatch):  # noqa: F811
    """Attempt 30 s13 with the look after the refusal showing another window title (another
    project): where the fade handle landed in the old view is not named. Round 28 wrote the note
    from the landing before looking again."""
    real = weekly.refused_look

    def other_view(data):
        view = real(data)
        view["window_title"] = "Other project - Shotcut"
        return view

    monkeypatch.setattr(weekly, "refused_look", other_view)
    histories = []
    weekly.relearn(client, observation, archive, monkeypatch, [], histories=histories)
    text = histories[REFUSED + 1][-1]
    assert "nothing was pressed" in text and text.endswith("Locate it again.")
    assert "still where it landed" not in text
