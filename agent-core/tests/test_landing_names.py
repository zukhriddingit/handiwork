"""Round 26, C2(a): notes after a drag of a hover-revealed mark name what was
dragged, and a pointer tooltip is not reported as an app value."""

from dataclasses import replace

import pytest

from handiwork_core.grounding.drag_landing import Landing, drag_readbacks, dragged_subject
from handiwork_core.grounding.hybrid_grounder import Target

FRAME = dict(x=0, y=30, w=1024, h=681)


def look(*labels):
    nodes = [dict(idx=0, parent=None, depth=0, role="AXWindow", title="Shotcut", frame=FRAME)]
    for i, (value, box, title) in enumerate(labels, 1):
        node = dict(idx=i, parent=0, depth=1, role="AXStaticText", value=value, frame=box)
        if title:
            node["title"] = title
        nodes.append(node)
    return dict(
        bundle_id="org.shotcut.Shotcut",
        window_title="Shotcut",
        window_frame=FRAME,
        ax_tree_json=dict(nodes=nodes, window_frame=FRAME),
    )


GRIP = Target(338.5, 531.4, drop=Target(286.7, 535.1))
TIP = dict(x=300, y=545, w=84, h=32)
DURATION = dict(x=900, y=690, w=80, h=16)


@pytest.mark.parametrize(
    ("label", "subject"),
    [
        ("Drag the top-right fade handle [-1] on the ember.mp4 clip leftward", "the fade handle"),
        ("Drag the fade-out handle to 1.5 s", "the fade-out handle"),
        ("Drag the volume knob down", "the volume knob"),
        # Round 27 (D4): no clear noun falls back to "the handle you dragged", never a verb.
        ("Drag the revealed mark [-2] left", "the handle you dragged"),
    ],
)
def test_dragged_subject(label, subject):
    assert dragged_subject(label) == subject


def test_new_tooltip_by_the_pointer_is_not_an_app_value():
    before = look(("00:00:06.000", DURATION, "Total Duration"))
    after = look(("00:00:06.000", DURATION, "Total Duration"), ("ember.mp4<br>00:00:06.000", TIP, None))
    assert drag_readbacks(before, after, GRIP)[0] == ""


def test_tooltip_that_changed_in_place_is_still_reported():
    before = look(("ember.mp4<br>00:00:06.000", TIP, None))
    after = look(("ember.mp4<br>00:00:05.400", TIP, None))
    note, _ = drag_readbacks(before, after, GRIP)
    assert note == "The app reports: was ember.mp4 · 00:00:06.000, now ember.mp4 · 00:00:05.400"


def test_far_multiline_label_and_named_values_are_still_reported():
    far = dict(x=700, y=100, w=84, h=32)
    before = look(("00:00:06.000", DURATION, "Total Duration"))
    after = look(("00:00:05.400", DURATION, "Total Duration"), ("Track 1<br>00:00:05.400", far, None))
    note, _ = drag_readbacks(before, after, GRIP)
    assert "Total Duration was 00:00:06.000, now 00:00:05.400" in note
    assert "Track 1 · 00:00:05.400 (new)" in note


def landing(**kw):
    base = Landing(
        frame=FRAME,
        grip=(338.5, 531.4),
        release=(286.7, 535.1),
        length_pt=52.0,
        edge=(305.9, 534.0),
        shortfall_pt=19.2,
    )
    return replace(base, **kw)


def test_revealed_mark_drag_is_named_not_an_edge():
    note = landing(dragged="the fade handle").describe()
    assert "Your drag of the fade handle stopped short." in note
    assert "The fade handle landed near" in note and "Hover here to reveal it again" in note
    assert "edge" not in note
    # Without a revealed grip the wording is unchanged.
    assert "landed edge near" in landing().describe()


def test_a_visible_edge_keeps_the_edge_wording():
    note = landing(dragged="the trim handle", visible_edge=True).describe()
    assert "Your drag of" not in note


# Round 27 (D4): every drag label the learner gave in attempts 19-29 names what it dragged. Attempt
# 29's s12 label begins with the verb "Grip" and read "Your drag of the grip stopped short".
LEARNER_LABELS = {
    "the fade handle": [
        "Grip the revealed top-right fade handle of the ember.mp4 clip on V1 and drag it left into the clip",
        "Grip the fade handle where it landed (0.31836, 0.73882) and release past the 0.30 target",
        "Drag top-right fade handle circle of iris.mp4 clip on V1 leftward into the clip to add a video fade",
        "Drag the top-right fade handle (dark circle at clip's top-right corner) of ember.mp4 on V1",
        "Drag top-right fade handle (cyan [-1]) of ember.mp4 clip on V1 leftward into the clip",
        "Drag cyan fade handle [-1] at top-right of ember.mp4 clip on V1 leftward into the clip",
        "Drag fade handle [-1] at top-right of ember.mp4 clip on V1 leftward into the clip body",
        "Grab the top-right fade handle of the iris.mp4 clip in V1 and drag it left into the clip",
        "Drag revealed fade handle [-1] at top right of V1 clip leftward into the clip",
        "Drag the cyan fade handle at the top-right of the ember.mp4 clip leftward into the clip",
        "Drag the top-right fade handle of ember.mp4 on V1 left about 1.5 s to add a fade out",
    ],
    "the right trim edge": [
        "Drag the right trim edge of the ember.mp4 clip on V1 (at about 8 s) to the playhead at 00:00:06.000",
        "Right trim edge of ember.mp4 clip on V1 (grip just inside edge near 6.5 s) to release past",
        "Correct right trim edge of ember.mp4 on V1 from about 6.45 s back toward the 6.000 s playhead",
        "Grip the V1 clip's right trim edge just inside the visible edge and release past the 6.000 s",
        "Drag the clip's right trim edge from its visible end (about 6.38 s) back to the playhead",
    ],
    "the right trim grip": [
        "Re-drag the right trim grip of the ember.mp4 clip in V1 to the 00:00:06.000 playhead line"
    ],
    "the right edge": [
        "Drag right edge of V1 clip (iris.mp4) at about 8 s back to playhead at 00:00:06.000",
        "Grab right edge of ember.mp4 clip on V1 near 6.5 s and release past playhead at 6.000 s",
        "Trim the right edge of the ember.mp4 clip in V1 (grip just inside its right end) to the playhead",
        "Drag the clip's right edge (grip just inside the visible end, about 0.35146) to a release",
    ],
    "the right end edge": [
        "Grab the right end edge of ember.mp4 clip on V1 and release past the 6.000 s playhead",
        "Drag the trimmed right end edge of the V1 clip (grip just inside the visible end near x=43",
        "Drag the ember.mp4 clip right end edge on V1 from just inside the visible end (about 6.067",
    ],
    "the right end": ["Drag the ember.mp4 clip right end on V1 (just inside the visible end near 6.067 s)"],
    "the trimmed end edge": [
        "Drag the trimmed end edge of the ember.mp4 clip on V1 (just inside the visible right end)"
    ],
    "the trailing edge": [
        "Drag the trailing edge of the V1 clip (just inside the visible right end near 0.337,0.80)"
    ],
    "the clip": [
        "Drag ember.mp4 clip in the Playlist panel to the start of the V1 track in the timeline",
        "Grab the ember.mp4 clip body on V1 and nudge it left about one point so it snaps to 00:00:00",
        "Nudge the ember.mp4 clip on V1 left by one frame so it starts at 00:00:00.000",
        "Drag ember.mp4 playlist clip onto the start of the V1 track in the timeline",
    ],
    "the thumbnail": ["Drag ember.mp4 thumbnail in the Playlist to the start of V1 on the timeline"],
}
# Leading verbs and articles, a destination, and no noun at all (Gemini r26, Should-fix 2.2).
EDGE_LABELS = {
    "Pull the trim handle to the playhead": "the trim handle",
    "Move the fade handle left": "the fade handle",
    "Press and hold the fade in handle then drag left": "the fade-in handle",
    "Hold the volume knob and drag it down": "the volume knob",
    "Drag [-1] to the 6s playhead marker": "the handle you dragged",
    "Drag [-1] toward the left node": "the handle you dragged",
    "Grip it and drag left": "the handle you dragged",
    "Grip": "the handle you dragged",
    "": "the handle you dragged",
}


@pytest.mark.parametrize(
    ("label", "subject"),
    [(label, subject) for subject, labels in LEARNER_LABELS.items() for label in labels]
    + list(EDGE_LABELS.items()),
)
def test_learner_labels_name_what_was_dragged(label, subject):
    assert dragged_subject(label) == subject


def test_every_recorded_label_names_a_noun():
    from handiwork_core.grounding.drag_landing import DRAG_VERBS

    verbs = set(DRAG_VERBS.replace("\\s+", " ").replace("-?", "").split("|"))
    for labels in LEARNER_LABELS.values():
        for label in labels:
            # "the grip" (attempt 29) is a verb read as a noun; "the right trim grip" names one.
            words = dragged_subject(label).split()
            assert len(words) > 2 or words[-1] not in verbs


def test_moving_multiline_readout_reports_its_change():
    """Should-fix 2.1: a multi-line readout that moved with the item still reports was/now."""
    before = look(("ember.mp4<br>00:00:06.000", dict(x=340, y=545, w=84, h=32), None))
    after = look(("ember.mp4<br>00:00:05.400", dict(x=290, y=545, w=84, h=32), None))
    note, _ = drag_readbacks(before, after, GRIP)
    assert note == "The app reports: was ember.mp4 · 00:00:06.000, now ember.mp4 · 00:00:05.400"


def test_one_line_label_with_a_dot_is_no_tooltip():
    """Should-fix 2.1: only a real line break marks a pointer tooltip."""
    before = look(("00:00:06.000", DURATION, "Total Duration"))
    after = look(("00:00:06.000", DURATION, "Total Duration"), ("Track 1 · 00:00:05.400", TIP, None))
    assert "Track 1 · 00:00:05.400 (new)" in drag_readbacks(before, after, GRIP)[0]


def test_named_notes_never_say_edge():
    """Should-fix 2.3: a named mark that snapped or could not be found is named."""
    lost = landing(dragged="the fade handle", edge=None, shortfall_pt=None, app_report="x").position_note()
    assert "Could not locate the fade handle." in lost
    assert (
        "Could not locate the edge." in landing(edge=None, shortfall_pt=None, app_report="x").position_note()
    )


# Round 28: Gemini r27 should-fix 4.


@pytest.mark.parametrize(
    ("label", "subject"),
    [
        ("Drag the fade handle off the right edge", "the fade handle"),
        ("Drag the fade handle behind the playhead", "the fade handle"),
        ("Drag the clip below the playhead", "the clip"),
        ("Drag the fade handle beyond the end marker", "the fade handle"),
        ("Drag the fade handle leftward past the end", "the fade handle"),
        ("Drag the fade handle left 1 point", "the fade handle"),
        ("Drag the fade handle — grip again", "the fade handle"),
        ("Drag the fade handle – grip again", "the fade handle"),
        ("Drag the fade handle left - grip further inside", "the fade handle"),
        ("Grip again", "the handle you dragged"),
        ("Drag the grip", "the handle you dragged"),
        ("Drag the right trim grip", "the right trim grip"),
        # Hyphenated compounds stay words: "fade-out", "out-point".
        ("Drag the out-point marker out to 6 s", "the out-point marker"),
    ],
)
def test_dragged_subject_stops_at_places_and_dashes(label, subject):
    assert dragged_subject(label) == subject


def test_newline_readout_pairs_like_br():
    """A moving readout whose lines are split by a newline reports its change as `<br>` does."""
    before = look(("ember.mp4\n00:00:06.000", dict(x=340, y=545, w=84, h=32), None))
    after = look(("ember.mp4\n00:00:05.400", dict(x=290, y=545, w=84, h=32), None))
    note, _ = drag_readbacks(before, after, GRIP)
    assert note == "The app reports: was ember.mp4 · 00:00:06.000, now ember.mp4 · 00:00:05.400"
