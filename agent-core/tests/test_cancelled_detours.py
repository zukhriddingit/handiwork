"""Compile only transient navigation whose cancellation restored the starting window."""

import pytest

from handiwork_core.compiler.skill_compiler import Trace, compile_trace, compress
from handiwork_core.grounding.hybrid_grounder import Target, center, nodes


def look(surface=None, *, selected=False, number=1):
    frame = dict(x=0, y=20, w=600, h=400)
    tree = [dict(idx=0, parent=-1, role="AXWindow", title="Project", frame=frame)]

    def add(role, title, parent=0, **fields):
        idx = len(tree)
        box = dict(x=100, y=30 + idx * 30, w=100, h=20)
        tree.append(dict(idx=idx, parent=parent, role=role, title=title, frame=box, **fields))

    add("AXButton", "Open File")
    add("AXButton", "Append")
    add("AXCheckBox", "Preview", selected=selected)
    add("AXButton", "Save As…")
    if surface:
        add(surface, "Files")
        add("AXRow", "Desktop", 5)
        add("AXStaticText", "Desktop (sidebar)", 5)
        add("AXButton", "Cancel", 5)
        add("AXButton", "Save", 5)
        add("AXCheckBox", "Remember folder", 5)
        add("AXButton", "New Folder", 5)
    return dict(
        bundle_id="example.editor",
        window_title="Project",
        window_number=number,
        window_frame=frame,
        ax_tree_json=dict(nodes=tree),
    )


def press(before, label, after, action="click"):
    node = next(n for n in nodes(before) if n["title"] == label)
    return Trace(dict(action=action, label=label), before, Target(*center(node["frame"]), node, "ax"), after)


@pytest.mark.parametrize("surface", ["AXSheet", "AXDialog", "AXPopover", "AXMenu"])
def test_two_cancelled_file_chooser_visits_before_append(surface):
    main, panel = look(), look(surface)
    append = press(main, "Append", look(selected=True))
    entries = [
        press(main, "Open File", panel),
        press(panel, "Desktop", panel),
        press(panel, "Desktop", panel, "double_click"),
        press(panel, "Desktop (sidebar)", panel),
        press(panel, "Cancel", main),
        press(main, "Open File", panel),
        press(panel, "Desktop", panel),
        press(panel, "Cancel", main),
        append,
    ]
    assert compress(entries) == [append]
    skill, _ = compile_trace("append", "Append", entries)
    assert [(s["step_id"], s["label"]) for s in skill["steps"]] == [("s1", "Append")]


def test_navigation_row_that_also_changed_a_setting_is_kept():
    main, panel, changed = look(), look("AXSheet"), look("AXSheet")
    next(n for n in nodes(changed) if n.get("title") == "Remember folder")["value"] = True
    entries = [
        press(main, "Open File", panel),
        press(panel, "Desktop", changed),
        press(changed, "Cancel", main),
    ]
    assert compress(entries) == entries


@pytest.mark.parametrize(
    "change", ["toggle", "typed", "save", "new_folder", "different_window", "selected", "no_tree"]
)
def test_potential_side_effect_or_uncertain_return_is_kept(change):
    main, panel = look(), look("AXSheet")
    last = look(selected=change == "selected", number=2 if change == "different_window" else 1)
    if change == "no_tree":
        last.pop("ax_tree_json")
    opening, closing = ("Save As…", "Save") if change == "save" else ("Open File", "Cancel")
    entries = [press(main, opening, panel)]
    if change == "toggle":
        entries.append(press(panel, "Remember folder", panel))
    if change == "new_folder":
        entries.append(press(panel, "New Folder", panel))
    if change == "typed":
        entries.append(Trace(dict(action="type", text="abc"), panel, Target(), panel))
    entries.append(press(panel, closing, last))
    entries[0].before_hash = entries[-1].post_hash = "same-layout"
    assert compress(entries) == entries


@pytest.mark.parametrize("close", ["Close", "Cancel"])
def test_palette_selection_is_not_navigation(close):
    main, panel = look(), look("AXSheet")
    for n in nodes(panel):
        if n["title"] == "Desktop":
            n["title"] = "Blue"
        elif n["title"] == "Cancel":
            n["title"] = close
    entries = [press(main, "Open File", panel), press(panel, "Blue", panel), press(panel, close, main)]
    assert compress(entries) == entries


def test_cancel_with_changed_canvas_stays(observation):
    main, panel = look(), look("AXSheet")
    main["window_b64"] = observation["window_b64"]
    changed = main | dict(window_b64=observation["crop_b64"])
    entries = [press(main, "Open File", panel), press(panel, "Cancel", changed)]
    assert compress(entries) == entries
