"""Round 27 (Gemini r26, Block 1 and Should-fix 3): a span whose app values come back is dropped
only if none of its steps can have a lasting effect. Each case here was pruned before this round."""

from dataclasses import replace

from handiwork_core.compiler.skill_compiler import Trace, net_zero_detours
from handiwork_core.grounding.drag_landing import Landing
from handiwork_core.grounding.hybrid_grounder import Target

FRAME = dict(x=0, y=30, w=1024, h=681)
POSITION = dict(x=600, y=60, w=90, h=20)
DURATION = dict(x=700, y=300, w=90, h=20)
NAME = dict(x=700, y=340, w=200, h=20)
FIELD_B = dict(x=700, y=380, w=200, h=20)


def look(position="00:00:00.000", *, duration=None, name="a", focus="position", buttons=(), extra=()):
    nodes = [dict(idx=0, parent=None, depth=0, role="AXWindow", title="Shotcut", frame=FRAME)]

    def add(**node):
        nodes.append(dict(idx=len(nodes), parent=0, depth=1, **node))

    add(
        role="AXTextField",
        title="Current position",
        value=position,
        frame=POSITION,
        focused=focus == "position",
    )
    if duration is not None:
        # An unnamed QML field (the Filters panel's Duration), not in the named app values.
        add(role="AXTextField", value=duration, frame=DURATION, focused=focus == "duration")
    add(role="AXTextField", title="Name", value=name, frame=NAME, focused=focus == "name")
    add(role="AXTextField", title="Field B", value="", frame=FIELD_B, focused=focus == "b")
    for i, title in enumerate(buttons):
        add(role="AXButton", title=title, frame=dict(x=20 + 120 * i, y=420, w=100, h=24))
    for node in extra:
        add(**node)
    return dict(
        bundle_id="org.shotcut.Shotcut",
        window_title="Shotcut",
        window_frame=FRAME,
        window_number=7,
        ax_tree_json=dict(nodes=nodes, window_frame=FRAME),
    )


def field(obs, title):
    return next(n for n in obs["ax_tree_json"]["nodes"] if n.get("title") == title)


def typed(before, after, text, title="Current position"):
    node = field(before, title)
    return Trace(
        dict(action="type", text=text, label=f"Type {text}"), before, Target(*center(node), node), after
    )


def center(node):
    box = node["frame"]
    return box["x"] + box["w"] / 2, box["y"] + box["h"] / 2


def canvas_drag(before, after, *, moved=True, label="Drag the fade handle left", **kw):
    grip, release = (338.0, 531.0), (300.0, 531.0)
    landing = Landing(
        frame=FRAME,
        grip=grip,
        release=release,
        length_pt=38.0,
        edge=(310.0, 531.0) if moved else None,
        shortfall_pt=10.0 if moved else None,
    )
    target = Target(*grip, None, "vlm", drop=Target(*release))
    return Trace(dict(action="drag", label=label), before, target, after, landing=landing, **kw)


def clicked(before, after, node, label=None):
    return Trace(
        dict(action="click", label=label or node.get("title")), before, Target(*center(node), node), after
    )


def key(before, after, name):
    return Trace(dict(action="hotkey", key=name, label=f"Press {name}"), before, Target(), after)


def hover(before, after):
    return Trace(dict(action="hover", label="Hover the clip's corner"), before, Target(338.0, 531.0), after)


def kept(entries, parameters=None):
    return [e.action["label"] for e in net_zero_detours(entries, parameters)]


def labels(entries):
    return [e.action["label"] for e in entries]


ZERO, SIX = look(), look("00:00:06.000")


def test_attempt_28_shape_still_prunes():
    """Control: the playhead moved away and back with nothing lasting in between."""
    entries = [
        typed(ZERO, SIX, "00:00:06.000"),
        canvas_drag(SIX, SIX, moved=False),
        typed(SIX, ZERO, "00:00:00.000"),
    ]
    assert kept(entries) == []


def test_canvas_drag_that_moved_something_is_kept():
    """1.1: a real fade drag between a playhead move and its return."""
    entries = [typed(ZERO, SIX, "00:00:06.000"), canvas_drag(SIX, SIX), typed(SIX, ZERO, "00:00:00.000")]
    assert kept(entries) == labels(entries)


def test_unnamed_field_edit_is_kept():
    """1.2: an edit to an unnamed field (Shotcut's QML Duration) is a lasting change."""
    a, b = look(duration="00:00:01.433"), look("00:00:06.000", duration="00:00:01.433")
    c = look("00:00:06.000", duration="00:00:01.500", focus="duration")
    d = look(duration="00:00:01.500")
    node = next(
        n for n in b["ax_tree_json"]["nodes"] if n.get("value") == "00:00:01.433" and not n.get("title")
    )
    entries = [
        typed(a, b, "00:00:06.000"),
        Trace(
            dict(action="type", text="00:00:01.500", label="Type duration"), b, Target(*center(node), node), c
        ),
        typed(c, d, "00:00:00.000"),
    ]
    assert kept(entries) == labels(entries)


def test_slider_change_is_kept():
    slider = dict(role="AXSlider", title="Gain", value=0, frame=dict(x=20, y=500, w=200, h=20))
    a, b = look(extra=[slider]), look("00:00:06.000", extra=[slider])
    moved = dict(slider, value=6)
    c, d = look("00:00:06.000", extra=[moved]), look(extra=[moved])
    entries = [typed(a, b, "00:00:06.000"), canvas_drag(b, c, moved=False), typed(c, d, "00:00:00.000")]
    assert kept(entries) == labels(entries)


def test_tab_that_moves_focus_is_kept():
    """1.3: Tab after the value came back moves focus to the field the next step types into."""
    a, b, c = look(name="a", focus="name"), look(name="x", focus="name"), look(name="a", focus="name")
    d = look(name="a", focus="b")
    e = look(name="a", focus="b")
    entries = [
        typed(a, b, "x", "Name"),
        typed(b, c, "a", "Name"),
        key(c, d, "tab"),
        Trace(
            dict(action="type", text="EMBER", label="Type episode"),
            d,
            Target(*center(field(d, "Field B"))),
            e,
        ),
    ]
    assert "Press tab" in kept(entries, dict(episode="EMBER"))


def test_reveal_hover_is_kept_with_its_mark():
    """1.4: the hover that reveals the next step's mark is never dropped (MISSING_REVEAL_HOVER)."""
    entries = [typed(ZERO, SIX, "00:00:06.000"), hover(SIX, ZERO)]
    mark = canvas_drag(ZERO, ZERO, label="Drag the revealed fade handle")
    mark = replace(mark, target=replace(mark.target, reveal_box=dict(x=332, y=525, w=12, h=12)))
    entries.append(mark)
    assert "Hover the clip's corner" in kept(entries)


def test_pruning_never_makes_two_drags_adjacent():
    """1.4: a kept imperfect drag and a later drag near its landing must not become a correction pair."""
    entries = [
        canvas_drag(ZERO, ZERO, label="Drag the trim edge"),
        typed(ZERO, SIX, "00:00:06.000"),
        typed(SIX, ZERO, "00:00:00.000"),
        canvas_drag(ZERO, ZERO, label="Drag the trim edge again"),
    ]
    assert kept(entries) == labels(entries)


def test_supplied_filename_is_never_a_detour():
    """1.2: a typed name that is the supplied stem with an extension is a parameter."""
    a, b = look(name="a"), look(name="weekly-ember.mp4")
    entries = [typed(a, b, "weekly-ember.mp4", "Name"), typed(b, a, "a", "Name")]
    assert kept(entries, dict(output_name="weekly-ember")) == labels(entries)


def test_content_fit_button_keeps_the_span():
    """Should-fix 3.1: "Fit to Canvas" edits content; it is no view control."""
    a, b = look(buttons=["Fit to Canvas"]), look("00:00:06.000", buttons=["Fit to Canvas"])
    button = field(b, "Fit to Canvas")
    entries = [typed(a, b, "00:00:06.000"), clicked(b, b, button), typed(b, a, "00:00:00.000")]
    assert kept(entries) == labels(entries)


def test_zoom_before_a_later_canvas_drag_keeps_the_span():
    """Should-fix 3.1: Zoom Timeline In centres on the playhead the detour moved; a later canvas
    drag in the window depends on that view."""
    a, b = look(buttons=["Zoom Timeline In"]), look("00:00:06.000", buttons=["Zoom Timeline In"])
    zoom = field(b, "Zoom Timeline In")
    entries = [typed(a, b, "00:00:06.000"), clicked(b, b, zoom), typed(b, a, "00:00:00.000")]
    assert kept(entries) == ["Zoom Timeline In"]  # control: no later drag
    later = [*entries, clicked(a, a, field(a, "Name")), canvas_drag(a, a, label="Drag the clip")]
    assert kept(later) == labels(later)


def test_leading_field_click_goes_with_its_typing():
    """Should-fix 3.2: the click that focused the typed field is part of the detour."""
    click = clicked(ZERO, ZERO, field(ZERO, "Current position"), "Click the position field")
    entries = [click, typed(ZERO, SIX, "00:00:06.000"), typed(SIX, ZERO, "00:00:00.000")]
    assert kept(entries) == []


# Round 28: Gemini r27 block 2. Each case was pruned before.


def test_qml_identified_field_edit_is_kept():
    """2.1: an untitled field whose identifier is a generated QML one (`stable_identifier` drops it)
    is compared too."""
    qml = dict(role="AXTextField", identifier="TextField_QMLTYPE_42", frame=DURATION)
    a = look(extra=[dict(qml, value="00:00:01.433")])
    b = look("00:00:06.000", extra=[dict(qml, value="00:00:01.433")])
    c = look("00:00:06.000", extra=[dict(qml, value="00:00:02.000")], focus="none")
    d = look(extra=[dict(qml, value="00:00:02.000")])
    node = next(n for n in b["ax_tree_json"]["nodes"] if n.get("identifier") == qml["identifier"])
    action = dict(action="type", text="00:00:02.000", label="Type duration")
    edit = Trace(action, b, Target(*center(node), node), c)
    entries = [typed(a, b, "00:00:06.000"), edit, typed(c, d, "00:00:00.000")]
    assert kept(entries) == labels(entries)


def test_long_named_readout_is_never_proved_unchanged():
    """2.1: a named readout longer than readouts keep may differ past its kept prefix."""
    long = dict(role="AXStaticText", title="Notes", frame=dict(x=20, y=560, w=400, h=20))
    a = look(extra=[dict(long, value="n" * 120 + "a")])
    b = look("00:00:06.000", extra=[dict(long, value="n" * 120 + "a")])
    c = look("00:00:06.000", extra=[dict(long, value="n" * 120 + "b")])
    d = look(extra=[dict(long, value="n" * 120 + "b")])
    entries = [typed(a, b, "00:00:06.000"), canvas_drag(b, c, moved=False), typed(c, d, "00:00:00.000")]
    assert kept(entries) == labels(entries)


def test_leading_field_click_that_changed_state_keeps_the_span():
    """2.2: the focusing click joins the span only if the state before it also comes back."""
    apply = dict(role="AXButton", title="Apply", frame=dict(x=20, y=420, w=100, h=24))
    before = look(extra=[dict(apply, enabled=False)])
    a = look(extra=[dict(apply, enabled=True)])
    b = look("00:00:06.000", extra=[dict(apply, enabled=True)])
    click = clicked(before, a, field(before, "Current position"), "Click the position field")
    entries = [click, typed(a, b, "00:00:06.000"), typed(b, a, "00:00:00.000")]
    assert "Click the position field" in kept(entries)


def test_view_control_is_named_by_the_app_not_the_model():
    """2.3: "Apply" is no view control because the model's label says "fit timeline"."""
    gain = dict(role="AXSlider", title="Gain", value=0, frame=dict(x=20, y=500, w=200, h=20))
    a = look(buttons=["Apply"], extra=[gain])
    b = look("00:00:06.000", buttons=["Apply"], extra=[gain])
    c = look("00:00:06.000", buttons=["Apply"], extra=[dict(gain, value=5)])
    d = look(buttons=["Apply"], extra=[dict(gain, value=5)])
    button = field(b, "Apply")
    entries = [typed(a, b, "00:00:06.000"), clicked(b, c, button, "Click Apply to fit timeline"),
               typed(c, d, "00:00:00.000")]
    assert kept(entries) == labels(entries)


def test_view_setting_changed_by_a_dropped_step_keeps_the_span():
    """2.3: the zoom a kept view control set is masked, but not a zoom change a dropped step made."""
    zoom = dict(role="AXSlider", title="Zoom", value=1, frame=dict(x=20, y=500, w=200, h=20))
    a = look(buttons=["Zoom Timeline In"], extra=[zoom])
    b = look("00:00:06.000", buttons=["Zoom Timeline In"], extra=[dict(zoom, value=3)])
    c = look("00:00:06.000", buttons=["Zoom Timeline In"], extra=[dict(zoom, value=4)])
    d = look(buttons=["Zoom Timeline In"], extra=[dict(zoom, value=4)])
    entries = [typed(a, b, "00:00:06.000"), clicked(b, c, field(b, "Zoom Timeline In")),
               typed(c, d, "00:00:00.000")]
    # The first step moved the playhead and the zoom (1 -> 3): only the click's own change is the view's.
    assert kept(entries) == labels(entries)


def test_hover_after_a_kept_zoom_depends_on_its_view():
    """2.3: a later hover placed by coordinates where the zoom redrew depends on that view too."""
    a, b = look(buttons=["Zoom Timeline In"]), look("00:00:06.000", buttons=["Zoom Timeline In"])
    zoom = field(b, "Zoom Timeline In")
    entries = [typed(a, b, "00:00:06.000"), clicked(b, b, zoom), typed(b, a, "00:00:00.000"), hover(a, a)]
    assert kept(entries) == labels(entries)


def test_drag_whose_landing_reports_a_change_is_not_still():
    """2.3: a drag whose landing note reports an app change is no missed drag."""
    drag = canvas_drag(SIX, SIX, moved=False)
    drag = replace(drag, landing=replace(drag.landing, app_report="The app reports: was 1, now 2"))
    entries = [typed(ZERO, SIX, "00:00:06.000"), drag, typed(SIX, ZERO, "00:00:00.000")]
    assert kept(entries) == labels(entries)
