"""An approved click goes only to the item that was approved, also when a list re-sorts meanwhile.

An invoice page: INV-1042 and INV-10420, each row with a link that names it and an "Open" button
that every row has. The rows can change order before the run or right after a plan is approved."""

import asyncio
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_service import Daemon

from handiwork_core.compiler.skill_executor import SkillExecutor, ToggleStateMismatch, match_ax, same_element
from handiwork_core.grounding.hybrid_grounder import Target, center
from handiwork_core.grounding.list_rows import (
    Rows,
    in_row,
    named_alone,
    named_rows,
    row_words,
    still_held,
    without_copies,
)
from handiwork_core.runner import HYBRID
from handiwork_core.vlm.mock import MockProvider

INVOICES = ["INV-1042", "INV-2042", "INV-10420"]


class Invoices(Daemon):
    def __init__(self, obs, control="link"):
        super().__init__(obs)
        self.control = control
        self.restart()

    def restart(self, order=INVOICES, change=None, times=1):
        """`change` edits the rows right after a plan is approved, for the first `times` plans."""
        self.reset()
        self.refuse, self.refusal = 0, "GESTURE_CHANGED"
        self.order, self.change, self.opened, self.plans = list(order), change, [], 0
        self.times = times
        self.busy = self.cut = 0  # how many looks right after an approval are cut short

    def snapshot(self):
        obs = copy.deepcopy(self.obs)
        frame = obs["window_frame"]
        x, y = frame["x"], frame["y"]
        title = obs["window_title"]
        tree = [dict(idx=0, role="AXWindow", title=title, depth=0, parent=-1, frame=dict(frame))]

        def add(role, parent, box, **names):
            node = dict(idx=len(tree), role=role, parent=parent, depth=tree[parent]["depth"] + 1, frame=box)
            tree.append(node | names)
            return node["idx"]

        web = add("AXWebArea", 0, dict(frame), title="Invoices")
        if self.opened:
            add("AXHeading", web, dict(x=x + 20, y=y + 20, w=200, h=20), title=f"Opened {self.opened[-1]}")
        else:
            table = add("AXTable", web, dict(x=x + 10, y=y + 40, w=300, h=90))
            for i, name in enumerate(self.order):
                top = y + 40 + 30 * i
                row = add("AXRow", table, dict(x=x + 10, y=top, w=300, h=30))
                cell = add("AXCell", row, dict(x=x + 10, y=top, w=150, h=30))
                if self.control == "link":
                    add("AXLink", cell, dict(x=x + 20, y=top + 5, w=80, h=20), title=name)
                else:
                    add("AXStaticText", cell, dict(x=x + 20, y=top + 5, w=80, h=20), value=name)
                    other = add("AXCell", row, dict(x=x + 160, y=top, w=150, h=30))
                    add("AXButton", other, dict(x=x + 170, y=top + 5, w=60, h=20), title="Open")
        obs["ax_tree_json"] = obs["ax_tree_json"] | dict(nodes=tree, truncated=False)
        if self.cut:
            self.cut -= 1
            tree = [n for n in tree if n["role"] not in {"AXStaticText", "AXLink"}]
            obs["ax_tree_json"] |= dict(nodes=tree, truncated=True)
        return obs

    def act(self, p):
        if self.refuse:  # the Mac's own check at the press: sorted while the pointer moved
            self.refuse -= 1
            self.order.reverse()
            return False
        row = int((p["y"] - self.obs["window_frame"]["y"] - 40) // 30)
        self.opened.append(self.order[row] if row < len(self.order) else None)
        return True

    def respond(self, ws, env):
        super().respond(ws, env)
        if env["type"] == "flight_path_preview":
            self.plans += 1
            self.cut = self.busy
            if self.change and self.plans <= self.times:
                self.change(self.order)


@pytest.fixture
def aims_at_1042(monkeypatch, answer):
    monkeypatch.setenv("HANDIWORK_MEMORY", "off")
    calls = []

    async def complete(self, request, model, usage):
        obs = page.snapshot()
        calls.append(request.context["purpose"])
        if page.opened:
            return json.dumps(answer | {"action": None, "done": True, "ax_id": None})
        row = page.order.index("INV-1042") if "INV-1042" in page.order else 0
        controls = [n for n in obs["ax_tree_json"]["nodes"] if n["role"] in {"AXLink", "AXButton"}]
        f, w = controls[row]["frame"], obs["window_frame"]
        label = "INV-1042" if page.control == "link" else "Open"
        x = (f["x"] + f["w"] / 2 - w["x"]) / w["w"]
        y = (f["y"] + f["h"] / 2 - w["y"]) / w["h"]
        return json.dumps(answer | {"action": "click", "label": label, "ax_id": None, "x": x, "y": y})

    page = None

    def use(p):
        nonlocal page
        page = p
        return calls

    monkeypatch.setattr(MockProvider, "complete", complete)
    return use


BOTH = pytest.mark.parametrize("control", ["link", "button"])


def replay(client, page, calls, *restart, **options):
    """Teach the click on INV-1042, then replay it. Returns the result and the replay's model calls."""
    with client.websocket_connect("/ws") as ws:
        page.restart()
        lesson = page.run(client, ws)
        assert page.opened == ["INV-1042"] and lesson["compiled"], lesson
        page.restart(*restart)
        calls.clear()
        return page.run(client, ws, **options)


@BOTH
def test_a_lesson_looks_again_after_approval(client, observation, aims_at_1042, control):
    page = Invoices(observation, control)
    aims_at_1042(page)
    with client.websocket_connect("/ws") as ws:
        page.restart(INVOICES, list.reverse)
        result = page.run(client, ws, HYBRID)
        assert page.opened == ["INV-1042"] and result["ok"]
        assert page.plans == 2  # what is clicked in the end was approved where it is


@BOTH
@pytest.mark.parametrize("order", [INVOICES, INVOICES[::-1], ["INV-9", *INVOICES]])
def test_a_replay_finds_the_row_whatever_the_order(client, observation, aims_at_1042, control, order):
    page = Invoices(observation, control)
    calls = aims_at_1042(page)
    assert replay(client, page, calls, order)["ok"]
    assert page.opened == ["INV-1042"] and not calls and page.plans == 1


@BOTH
@pytest.mark.parametrize("times", [1, 2])
def test_a_replay_finds_a_moved_row_again_without_a_model(client, observation, aims_at_1042, control, times):
    page = Invoices(observation, control)
    calls = aims_at_1042(page)
    assert replay(client, page, calls, INVOICES, list.reverse, times)["ok"]
    assert page.opened == ["INV-1042"] and not calls
    assert page.plans == times + 1  # approved again each time


@BOTH
@pytest.mark.parametrize("when", ["before", "after approval"])
def test_a_row_that_is_gone_is_never_replaced(client, observation, aims_at_1042, control, when):
    page = Invoices(observation, control)
    calls = aims_at_1042(page)
    gone = INVOICES[1:]
    restart = (gone,) if when == "before" else (INVOICES, lambda rows: rows.remove("INV-1042"))
    result = replay(client, page, calls, *restart, allow_heal=False)
    assert not result["ok"] and page.opened == []


def test_the_only_row_is_not_replaced_by_another_only_row(client, observation, aims_at_1042):
    page = Invoices(observation, "button")
    calls = aims_at_1042(page)
    with client.websocket_connect("/ws") as ws:
        page.restart(["INV-1042"])
        assert page.run(client, ws)["compiled"]
        page.restart(["INV-10420"])
        calls.clear()
        result = page.run(client, ws, allow_heal=False)
    assert not result["ok"] and page.opened == [] and not calls


@BOTH
def test_a_list_that_never_holds_still_ends_the_run(client, observation, aims_at_1042, control):
    page = Invoices(observation, control)
    calls = aims_at_1042(page)
    result = replay(client, page, calls, INVOICES, list.reverse, 99, allow_heal=False)
    assert page.plans == 3 and not calls  # two more tries of its own
    assert not result["ok"] and result["error"] == "GESTURE_CHANGED" and page.opened == []


@BOTH
def test_a_row_that_moved_under_the_pointer_is_found_again(client, observation, aims_at_1042, control):
    page = Invoices(observation, control)
    calls = aims_at_1042(page)
    assert replay(client, page, calls)["ok"] and page.plans == 1
    with client.websocket_connect("/ws") as ws:
        page.restart()
        page.refuse = 1
        assert page.run(client, ws)["ok"]
    assert page.opened == ["INV-1042"] and not calls and page.plans == 2


@pytest.mark.parametrize(("control", "cut"), [("button", 1), ("button", 2), ("link", 1)])
@pytest.mark.parametrize("change", [None, list.reverse])
def test_a_look_that_was_cut_short_is_taken_again(client, observation, aims_at_1042, control, cut, change):
    """A busy Mac: the look after approval ends before the rows' texts, or before the link itself."""
    page = Invoices(observation, control)
    calls = aims_at_1042(page)
    assert replay(client, page, calls)["ok"]
    with client.websocket_connect("/ws") as ws:
        page.restart(INVOICES, change)
        page.busy = cut
        result = page.run(client, ws, allow_heal=False)
    if cut == 1:
        assert result["ok"] and page.opened == ["INV-1042"] and page.plans == (2 if change else 1)
    else:  # it never says which row this is
        assert not result["ok"] and page.opened == []
    assert not calls


def test_two_rows_that_both_match_are_not_guessed(client, observation, aims_at_1042):
    page = Invoices(observation, "button")
    calls = aims_at_1042(page)
    result = replay(client, page, calls, ["INV-1042", *INVOICES], allow_heal=False)
    assert not result["ok"] and page.opened == []


def look(*rows, control="Open", role="AXButton", table="AXTable"):
    """A list whose rows say the given words and each hold one control."""
    tree = [dict(idx=0, role="AXWindow", title="W", parent=-1), dict(idx=1, role=table, parent=0)]
    for i, words in enumerate(rows):
        row = len(tree)
        tree.append(dict(idx=row, role="AXRow" if table == "AXTable" else "AXGroup", parent=1))
        for w in words:
            tree.append(dict(idx=len(tree), role="AXStaticText", parent=row, value=w))
        frame = dict(x=0, y=30 * i, w=60, h=20)
        tree.append(dict(idx=len(tree), role=role, title=control, parent=row, frame=frame))
    return {"ax_tree_json": {"nodes": tree}}


def held(before, after, index=0, **options):
    node = [n for n in before["ax_tree_json"]["nodes"] if n.get("title") == "Open"][index]
    x, y = node["frame"]["x"] + 5, node["frame"]["y"] + 5
    return still_held(node, before, after, x, y, same_element, **options)


@pytest.mark.parametrize("table", ["AXTable", "AXList"])
def test_the_row_is_told_by_what_only_it_says(table):
    before = look(["A.zip", "45%"], ["B.zip", "10%"], table=table)
    assert held(before, before)
    assert held(before, look(["A.zip", "46%"], ["B.zip", "10%"], table=table))  # progress is no other row
    assert not held(before, look(["B.zip", "10%"], ["A.zip", "45%"], table=table))
    assert not held(before, look(["B.zip", "10%"], table=table))


def test_a_step_that_needs_space_wants_the_row_unchanged():
    before = look(["INV-1042", "$400"], ["INV-7", "$9"])
    now = look(["INV-1042", "$4000"], ["INV-7", "$9"])
    assert not held(before, now, exact=True)
    assert held(look(["A.zip", "45%"], ["B"]), look(["A.zip", "46%"], ["B"]), exact=True)


def test_a_look_that_cannot_tell_changes_nothing():
    before = look(["A"], ["B"])
    cut = look(["B"], ["A"])
    cut["ax_tree_json"]["truncated"] = True
    assert not held(before, cut)  # what a cut tree does show still counts
    del cut["ax_tree_json"]["nodes"][2:]
    assert held(before, cut)
    # It was in the first look, however short: a whole second one without it says it is gone.
    first, gone = look(["A"], ["B"]), look(["A"], ["B"])
    first["ax_tree_json"]["truncated"] = True
    del gone["ax_tree_json"]["nodes"][2:]
    assert not held(first, gone)
    assert still_held(None, before, look(["B"], ["A"]), 5, 5, same_element)
    assert held(look([], []), look([], []))  # rows that say nothing cannot be told apart
    assert row_words(None, before) == []


def test_a_word_another_row_took_over_does_not_make_it_the_row():
    before = look(["Ann", "Invoice", "10:42", "Unread"], ["Bob", "Lunch", "09:10"])
    assert held(before, look(["Ann", "Invoice", "10:42", "Read"], ["Bob", "Lunch", "09:10", "Unread"]))
    assert not held(before, look(["Cy", "Hi", "10:50", "Unread"], ["Ann", "Invoice", "10:42"]))
    # Two of its three words, and another row says as many: which one was it?
    before = look(["Ann", "Invoice", "Unread"], ["Bob", "Lunch"])
    assert not held(before, look(["Ann", "Unread", "Hi"], ["Ann", "Invoice", "Hello"]))
    # Two mails that differ only in their time: a third one is still another row.
    mails = [["Ann", "Invoice", "10:42"], ["Ann", "Invoice", "09:10"], ["Bob", "Lunch"]]
    assert held(look(*mails), look(*mails)) and not held(look(*mails), look(*mails[::-1]))
    assert not held(look(["INV-1042", "$9"], ["B", "$7"]), look(["INV-9999", "$9"], ["B", "$7"]))


@pytest.mark.parametrize("passing", [
    "3 min ago", "45%", "4 KB", "Today at 10:42", "10:42 AM", "Off", "Dec 28, 2026 at 10:42 AM",
])
def test_only_lasting_words_are_learned(passing):
    before = look(["Wi-Fi", passing], ["Bluetooth", "Idle"])
    node = next(n for n in before["ax_tree_json"]["nodes"] if n.get("title") == "Open")
    assert row_words(node, before) == ["Wi-Fi"]


def test_what_a_button_does_and_weak_words_name_no_row():
    before = look(["report.pdf", "Dec 28", "$9"], ["notes.txt", "Dec 27", "$8"])
    node = next(n for n in before["ax_tree_json"]["nodes"] if n.get("title") == "Open")
    node["title"] = "Pay now"  # only this row has one
    assert row_words(node, before) == ["report.pdf"] and not named_alone(node, before)
    node["role"], node["title"] = "AXLink", "Read"
    assert named_alone(node, before)
    dates = look(["Dec 28"], ["Dec 27"])  # nothing better to tell them by
    node = next(n for n in dates["ax_tree_json"]["nodes"] if n.get("title") == "Open")
    assert row_words(node, dates) == ["Dec 28"]


RETURN = dict(step_id="s1b", action="hotkey", key="return")
TYPED = [dict(step_id="s1", action="type", label="Search files", text="{{file}}"), RETURN]


def executor(words, twins=True, before=(), **options):
    """Just enough of a replay to ask it for a row."""
    ex = SkillExecutor.__new__(SkillExecutor)
    ex.context = dict(list_rows=dict(s2=dict(words=words, twins=twins)), defaults=dict(file="draft"))
    ex.run = SimpleNamespace(options=dict(parameters=options))
    steps = [*before, dict(step_id="s2", action="click")]
    ex.skill = dict(steps=[s | dict(index=i) for i, s in enumerate(steps)])
    return ex


STEP = dict(step_id="s2", action="click", ax_selector=dict(role="AXButton", title="Open", index=0))


def test_a_row_is_found_by_this_runs_value():
    rows = look(["draft.txt"], ["plan.txt", "Bo"])
    found = executor(["draft.txt", "Ann"], file="plan").found_row(STEP, rows)
    assert found["ax_selector"]["index"] == 1 and STEP["ax_selector"]["index"] == 0
    assert executor(["draft.txt"], file="plan").found_row(STEP, look(["draft.txt"], ["other.txt"])) is None


@pytest.mark.parametrize("typed", [TYPED, TYPED[:1]])
def test_another_search_has_other_rows(typed):
    """Its row is the only one, the one the task names, or the first when the task says so."""
    results = look(["Rain in Rome"], ["Rome guide"])
    words = ["Snow in Oslo"]

    def place(step=STEP, rows=results, **options):
        found = executor(words, before=typed, **options).found_row(step, rows)
        return found and found["ax_selector"]["index"]

    assert place(file="rome") is None  # which one is not for a replay to guess
    assert place(file="Rome guide") == 1
    assert place(STEP | dict(label="Open Rome guide"), file="rome") == 1
    assert place(STEP | dict(label="Open the first result"), file="rome") == 0
    assert place(rows=look(["Rome guide"]), file="rome") == 0
    assert place() is None  # the same search, and its row is gone
    # A row that is still there is the one, whatever was typed before.
    found = executor(["Rome guide"], before=typed, file="note").found_row(STEP, results)
    assert found["ax_selector"]["index"] == 1


def test_a_task_from_before_rows_were_kept_goes_by_its_own_words():
    old = executor([])
    del old.context["list_rows"]
    old.run.options["prompt"] = "Open invoice INV-1042"
    rows = look(["INV-10420", "Paper Peak"], ["INV-1042", "North Loop"])
    assert old.found_row(STEP, rows)["ax_selector"]["index"] == 1
    old.run.options["prompt"] = "Open the invoice"
    assert old.found_row(STEP, rows) is STEP  # it names none: its place, as before
    old.run.options["prompt"] = "Open INV-1042, not INV-10420"
    assert old.found_row(STEP, rows) is STEP


def test_a_control_whose_place_in_the_list_is_gone_is_shown():
    step = STEP | dict(ax_selector=STEP["ax_selector"] | dict(index=3))
    assert executor(["draft.txt"]).shown(step, look(["draft.txt"]))
    assert not executor(["draft.txt"]).shown(step, look(["other.txt"]))


@pytest.mark.parametrize("moved", [False, True])
def test_a_switch_in_a_row_that_moved_is_switched(monkeypatch, moved):
    rows = [["Dark Reader"], ["Password Vault"]]
    obs = look(*(rows[::-1] if moved else rows), control="Enable", role="AXCheckBox")
    for n in obs["ax_tree_json"]["nodes"]:
        if n["role"] == "AXCheckBox":
            n["value"] = "0"
    ex, sent = executor(["Dark Reader"]), []
    step = STEP | dict(ax_selector=dict(role="AXCheckBox", title="Enable", index=0))

    async def execute(move, *args, **kw):
        sent.append(move.target.node)

    ex.run.obs, ex.run.execute, ex.legacy_retry_selectors = obs, execute, {}
    monkeypatch.setattr(SkillExecutor, "toggle_satisfied", lambda *a: False)
    node = match_ax(ex.found_row(step, obs)["ax_selector"], obs)
    target = Target(*center(node["frame"]), node, "ax")
    move = SimpleNamespace(step=step, target=target, preview=dict(index=1))
    asyncio.run(ex.dispatch_toggle(move, "compiled", "ax", "1"))
    assert sent == [node] and node["frame"]["y"] == (30 if moved else 0)


def test_a_switch_that_moves_its_row_is_switched_once(monkeypatch):
    """Turned on, it sorts below the others: the first switch is now another one, still off."""

    def shown(*rows):
        obs = look(*([name] for name, _ in rows), control="Enable", role="AXCheckBox")
        boxes = [n for n in obs["ax_tree_json"]["nodes"] if n["role"] == "AXCheckBox"]
        for box, (_, value) in zip(boxes, rows, strict=True):
            box["value"] = value
        return obs

    ex, sent = executor(["Dark Reader"]), []
    ex.context["toggle_states"] = dict(s2=True)
    ex.legacy_retry_selectors = {}
    monkeypatch.setattr(SkillExecutor, "in_the_way", lambda *a: set())
    ex.run.obs = shown(("Dark Reader", "0"), ("Password Vault", "0"))
    step = STEP | dict(ax_selector=dict(role="AXCheckBox", title="Enable", index=0))

    async def execute(move, *args, **kw):
        sent.append(move.target.node)
        ex.run.obs = shown(("Password Vault", "0"), ("Dark Reader", "1"))
        raise ToggleStateMismatch("POSTCONDITION_FAILED")  # what the first switch reads now

    ex.run.execute = execute
    node = match_ax(step["ax_selector"], ex.run.obs)
    target = Target(*center(node["frame"]), node, "ax")
    move = SimpleNamespace(step=step, target=target, preview=dict(index=1))
    asyncio.run(ex.dispatch_toggle(move, "compiled", "ax", "1"))
    assert len(sent) == 1


def test_rows_with_a_group_around_each_are_told_apart():
    obs = look(["A"], ["B"])
    tree = obs["ax_tree_json"]["nodes"]
    for row in [n for n in tree if n["role"] == "AXRow"]:
        tree.append(dict(idx=len(tree), role="AXGroup", parent=1))
        row["parent"] = len(tree) - 1
    node = next(n for n in tree if n.get("title") == "Open")
    assert row_words(node, obs) == ["A"]


def test_a_tables_columns_do_not_hide_what_its_rows_say():
    before = look(["INV-1042"], ["INV-10420"])
    tree = before["ax_tree_json"]["nodes"]
    column = len(tree)
    tree.append(dict(idx=column, role="AXColumn", parent=1))
    for w in ("INV-1042", "INV-10420"):
        tree.append(dict(idx=len(tree), role="AXStaticText", parent=column, value=w))
    node = next(n for n in tree if n.get("title") == "Open")
    assert row_words(node, before) == ["INV-1042"]


def chrome(sort=False):
    """The table as Chrome 158 gave it in the VM: header cells are plain cells, cells have no name,
    and every cell is listed a second time under its column. `sort` swaps the first and last row."""
    fixture = Path(__file__).parent / "fixtures/chrome-invoice-table.json"
    tree = json.loads(fixture.read_text())["nodes"]
    swap = {"INV-1042": "INV-10420", "North Loop": "Paper Peak", "$23.80": "$8.00"}
    if sort:
        texts = [n for n in tree if n["role"] == "AXStaticText"]
        first = {n["frame"]["y"] for n in texts if n.get("value") == "INV-1042"}
        last = {n["frame"]["y"] for n in texts if n.get("value") == "INV-10420"}
        back = {v: k for k, v in swap.items()}
        for n in texts:
            y = n["frame"]["y"]
            n["value"] = (swap if y in first else back if y in last else {}).get(n["value"], n["value"])
    window = dict(idx=-2, role="AXWindow", parent=-1, frame=dict(x=0, y=30, w=1024, h=678))
    return dict(ax_tree_json=dict(nodes=[window, *tree], truncated=False))


def test_the_real_chrome_table_tells_its_open_buttons_apart():
    before = chrome()
    buttons = [n for n in before["ax_tree_json"]["nodes"] if n["role"] == "AXButton"]
    rows = Rows(before)
    first = [n for n in buttons if n["frame"]["y"] == buttons[0]["frame"]["y"]]
    assert len(buttons) == 8 and len(first) == 2 and sum(rows.in_column(n) for n in buttons) == 4
    assert len(without_copies(buttons, before)) == 4
    for button in first:  # the one in the row and its copy under the column
        assert row_words(button, before) == ["INV-1042"]
        x, y = center(button["frame"])
        assert still_held(button, before, chrome(), x, y, same_element)
        assert not still_held(button, before, chrome(sort=True), x, y, same_element)
    (mine,) = in_row(buttons, ["$23.80", "INV-1042"], chrome())
    assert mine is first[0]
    after = chrome(sort=True)
    moved = [n for n in after["ax_tree_json"]["nodes"] if n["role"] == "AXButton"]
    (mine,) = in_row(moved, ["$23.80", "INV-1042"], after)
    assert mine["frame"]["y"] > first[0]["frame"]["y"]


BOXES = json.loads((Path(__file__).parent / "fixtures/browser-box-lists.json").read_text())


def boxes(name, order=(0, 1, 2, 3)):
    """A list of plain boxes as Chrome 158 and Safari 26 gave it: no rows, only texts and buttons."""
    nodes = copy.deepcopy(BOXES[name])
    texts = [n for n in nodes if n["role"] == "AXStaticText"]
    values = [[t["value"] for t in texts[i : i + 3]] for i in range(0, 12, 3)]
    for t, v in zip(texts, [v for i in order for v in values[i]], strict=False):
        t["value"] = v
    window = dict(idx=-2, role="AXWindow", parent=-1, frame=dict(x=0, y=30, w=1024, h=678))
    return dict(ax_tree_json=dict(nodes=[window, *nodes], truncated=False))


@pytest.mark.parametrize("name", list(BOXES))
def test_rows_of_plain_boxes_are_told_apart(name):
    before, after = boxes(name), boxes(name, (3, 2, 1, 0))
    buttons = [n for n in before["ax_tree_json"]["nodes"] if n["role"] == "AXButton"]
    assert [row_words(b, before) for b in buttons] == [
        ["INV-1042"], ["INV-0142"], ["Beacon Press", "INV-2042"], ["INV-10420", "Paper Peak"]
    ]
    x, y = center(buttons[0]["frame"])
    assert still_held(buttons[0], before, boxes(name), x, y, same_element, exact=True)
    assert not still_held(buttons[0], before, after, x, y, same_element)
    moved = [n for n in after["ax_tree_json"]["nodes"] if n["role"] == "AXButton"]
    assert in_row(moved, ["INV-1042"], after) == [moved[3]]


def flat(*parts, container=None, truncated=False):
    """A page of plain boxes: (role, name, x, y) one after another, as a browser lists them."""
    nodes = [dict(idx=0, role="AXWindow", parent=-1, frame=dict(x=0, y=0, w=900, h=900)),
             dict(idx=1, role="AXWebArea", parent=0, frame=dict(x=0, y=0, w=900, h=900))]
    if container:
        nodes.append(dict(idx=2, role=container, parent=1, frame=dict(x=0, y=0, w=900, h=900)))
    holder = len(nodes) - 1
    for role, name, x, y in parts:
        named = dict(value=name) if role in {"AXStaticText", "AXTextField"} else dict(title=name)
        frame = dict(x=x, y=y, w=60, h=20)
        nodes.append(named | dict(idx=len(nodes), role=role, parent=holder, frame=frame))
    return dict(ax_tree_json=dict(nodes=nodes, truncated=truncated))


def said(obs, control="Open"):
    return [row_words(n, obs) for n in obs["ax_tree_json"]["nodes"] if n.get("title") == control]


def text(value, x, y):
    return ("AXStaticText", value, x, y)


def button(name, x, y):
    return ("AXButton", name, x, y)


def test_a_footer_or_a_second_button_gives_no_control_the_next_rows_texts():
    """Fourth Gemini review: counting made "Edit" of INV-1042 the one of INV-0142."""
    ids = ["INV-1042", "INV-0142", "INV-2042"]
    footer = [text(t, 0, 400) for t in ("Showing 1-3 of 3", "Terms", "Privacy")]
    beside = [part for i, name in enumerate(ids) for part in (
        text(name, 0, i * 40), text("Loop", 100, i * 40), text("$5.00", 200, i * 40),
        button("Edit", 300, i * 40), button("Delete", 400, i * 40))]
    under = [part for i, name in enumerate(ids) for part in (
        text(name, 0, i * 120), text("Loop", 0, i * 120 + 22), text("$5.00", 0, i * 120 + 44),
        button("Edit", 0, i * 120 + 70), button("Delete", 100, i * 120 + 70))]
    for page in (beside, under, beside + footer, under + footer):
        assert said(flat(*page), "Edit") == said(flat(*page), "Delete") == [[name] for name in ids]


def test_rows_of_unequal_length():
    page = flat(text("INV-1042", 0, 0), text("$23.80", 100, 0), button("Open", 300, 0),
                text("INV-10420", 0, 40), text("Overdue", 100, 40), text("$8.00", 200, 40),
                button("Open", 300, 40),
                text("Total: 2", 0, 90), text("Terms", 100, 90), text("Privacy", 200, 90))
    assert said(page) == [["INV-1042"], ["INV-10420", "Overdue"]]


def test_cards_whose_button_stands_far_below_get_no_neighbours_texts():
    """The space inside a card is wider than between two: where a part ends cannot be told."""
    page = flat(*[part for i, name in enumerate(["INV-1042", "INV-0142", "INV-2042"]) for part in (
        text(name, 0, i * 130), text("Loop", 0, i * 130 + 22), button("Open", 0, i * 130 + 100))])
    assert said(page) == [[], [], []]


def test_where_a_card_ends_is_not_guessed_wrong():
    """Fifth Gemini review: two buttons far below their texts, and a price in the card's corner."""
    ids = ["INV-1042", "INV-0142", "INV-2042"]
    far = flat(*[part for i, name in enumerate(ids) for part in (
        text(name, 0, i * 130), text("Loop", 0, i * 130 + 22),
        button("Edit", 0, i * 130 + 100), button("Delete", 100, i * 130 + 100))])
    assert said(far, "Edit") == said(far, "Delete") == [[], [], []]
    corner = [part for i, name in enumerate(ids) for part in (
        text(name, 0, i * 120), text("Loop", 0, i * 120 + 25), text(f"${i}.00", 200, i * 120),
        button("Open", 0, i * 120 + 55), text("Due", 0, i * 120 + 80))]
    footer = [text("Terms", 0, 420), text("Privacy", 0, 440)]
    assert said(flat(*corner)) == said(flat(*corner, *footer)) == [[name] for name in ids]


def wrapped(*ids, role="AXLink", between=None, boxed=True):
    """Rows whose "Edit" and "Delete" sit in a box of their own, in the row's box or beside its text."""
    nodes = [dict(idx=0, role="AXWindow", parent=-1, frame=dict(x=0, y=0, w=900, h=900)),
             dict(idx=1, role="AXWebArea", parent=0, frame=dict(x=0, y=0, w=900, h=900))]

    def add(role, parent, x, y, w=60, **named):
        nodes.append(named | dict(idx=len(nodes), role=role, parent=parent, frame=dict(x=x, y=y, w=w, h=20)))
        return nodes[-1]["idx"]

    for i, name in enumerate(ids):
        row = add("AXGroup", 1, 0, i * 40, w=600) if boxed else 1
        add("AXStaticText", row, 0, i * 40, value=name)
        actions = add("AXGroup", row, 300, i * 40, w=200)
        add(role, actions, 300, i * 40, title="Edit")
        if between:
            add("AXStaticText", actions, 370, i * 40, w=5, value=between)
        add(role, actions, 400, i * 40, title="Delete")
    return dict(ax_tree_json=dict(nodes=nodes, truncated=False))


@pytest.mark.parametrize("role", ["AXLink", "AXButton"])
@pytest.mark.parametrize("between", [None, "|"])
@pytest.mark.parametrize("boxed", [True, False])
def test_buttons_in_a_box_of_their_own_belong_to_the_row_around_it(role, between, boxed):
    def page(*ids):
        return wrapped(*ids, role=role, between=between, boxed=boxed)

    def delete(obs):
        return [n for n in obs["ax_tree_json"]["nodes"] if n.get("title") == "Delete"]

    two, one = page("INV-1042", "INV-10420"), page("INV-10420")
    assert said(two, "Delete") == [["INV-1042"], ["INV-10420"]]
    assert in_row(delete(one), ["INV-10420"], one) == delete(one)
    assert in_row(delete(one), ["INV-1042"], one) == []
    for before, after in ((two, page("INV-10420", "INV-1042")), (page("INV-1042"), one)):
        assert still_held(delete(before)[0], before, before, 410, 10, same_element, exact=True)
        assert not still_held(delete(before)[0], before, after, 410, 10, same_element, exact=True)


def aside(*ids, menu=12, link=False, height=900):
    """A page with a menu as high as itself beside a list of one row or more."""
    nodes = [dict(idx=0, role="AXWindow", parent=-1, frame=dict(x=0, y=0, w=1200, h=900)),
             dict(idx=1, role="AXWebArea", parent=0, frame=dict(x=0, y=0, w=1200, h=900))]

    def add(role, parent, x, y, w, h, **named):
        nodes.append(named | dict(idx=len(nodes), role=role, parent=parent, frame=dict(x=x, y=y, w=w, h=h)))
        return nodes[-1]["idx"]

    side, main = add("AXGroup", 1, 0, 0, 240, height), add("AXGroup", 1, 240, 0, 960, 900)
    for i in range(menu):
        add("AXStaticText", side, 0, i * 30, 200, 20, value=f"Menu {i}")
        add("AXStaticText", main, 300, 600 + i * 20, 200, 20, value=f"Terms {i}")
    for i, name in enumerate(ids):
        row = add("AXGroup", main, 240, 100 + i * 50, 960, 40)
        title = dict(role="AXLink", title=name) if link else dict(role="AXStaticText", value=name)
        add(title.pop("role"), row, 250, 110 + i * 50, 80, 20, **title)
        add("AXButton", row, 800, 105 + i * 50, 60, 30, title="Delete")
    return dict(ax_tree_json=dict(nodes=nodes, truncated=False))


@pytest.mark.parametrize("link", [False, True])
def test_a_menu_beside_the_list_is_in_no_row(link):
    """Sixth Gemini review: one row left of a list, in a page with a sidebar or a long footer."""
    def delete(obs):
        return [n for n in obs["ax_tree_json"]["nodes"] if n.get("title") == "Delete"]

    two, one = aside("INV-1042", "INV-10420", link=link), aside("INV-10420", link=link)
    assert said(two, "Delete") == [["INV-1042"], ["INV-10420"]]
    assert in_row(delete(one), ["INV-10420"], one) == delete(one)
    assert in_row(delete(one), ["INV-1042"], one) == []
    before = aside("INV-1042", link=link)
    assert still_held(delete(before)[0], before, before, 830, 120, same_element, exact=True)
    assert not still_held(delete(before)[0], before, one, 830, 120, same_element, exact=True)
    assert still_held(delete(two)[1], two, aside("INV-10420", link=link), 830, 170, same_element) is False
    assert still_held(delete(two)[0], two, before, 830, 120, same_element)


def test_a_card_with_fewer_lines_does_not_shift_the_others():
    """Sixth Gemini review: cards of one height, the buttons at their foot, the first with one line."""
    cards = [("INV-1042", None, 0), ("INV-0142", "Loop", 130), ("INV-2042", "Beacon", 260)]
    page = flat(*[part for name, who, y in cards for part in (
        text(name, 0, y), *([text(who, 0, y + 25)] if who else []),
        button("Edit", 0, y + 90), button("Delete", 100, y + 90))])
    assert said(page, "Edit") == [[], [], []]


def test_the_middle_button_of_three_is_not_given_the_next_cards_texts():
    """Seventh Gemini review: the buttons far below the texts, the cards close to each other."""
    def cards(step, foot):
        names = [("INV-1042", "Loop"), ("INV-0142", "Beacon"), ("INV-2042", "Peak")]
        return flat(*[part for i, (name, who) in enumerate(names) for part in (
            text(name, 0, i * step), text(who, 0, i * step + 25),
            *(button(b, 80 * k, i * step + foot) for k, b in enumerate(("View", "Edit", "Delete"))))])

    for name in ("View", "Edit", "Delete"):
        assert said(cards(130, 90), name) == [[], [], []]
        assert said(cards(130, 50), name)[1] == ["Beacon", "INV-0142"]


def card(*ids, status="Unpaid"):
    """Cards with a box of their own: the title on top, a status beside the button."""
    nodes = [dict(idx=0, role="AXWindow", parent=-1, frame=dict(x=0, y=0, w=1200, h=900)),
             dict(idx=1, role="AXWebArea", parent=0, frame=dict(x=0, y=0, w=1200, h=900)),
             dict(idx=2, role="AXGroup", parent=1, frame=dict(x=0, y=0, w=1200, h=900))]
    for i, name in enumerate(ids):
        at, y = len(nodes), 100 + 120 * i

        def line(dy, x=0, w=90, h=20, y=y):
            return dict(x=x, y=y + dy, w=w, h=h)

        nodes += [dict(idx=at, role="AXGroup", parent=2, frame=line(0, w=600, h=100)),
                  dict(idx=at + 1, role="AXStaticText", parent=at, value=name, frame=line(10)),
                  dict(idx=at + 2, role="AXStaticText", parent=at, value=status, frame=line(60)),
                  dict(idx=at + 3, role="AXButton", parent=at, title="Open", frame=line(60, 400))]
    return dict(ax_tree_json=dict(nodes=nodes, truncated=False))


def test_the_only_card_left_is_told_by_its_title():
    two, one, other = card("INV-1042", "INV-10420"), card("INV-1042"), card("INV-10420")
    opens = [n for n in one["ax_tree_json"]["nodes"] if n.get("title") == "Open"]
    assert said(two) == [["INV-1042"], ["INV-10420"]]
    assert in_row(opens, ["INV-1042"], one) == opens and in_row(opens, ["INV-10420"], one) == []
    assert still_held(opens[0], two, one, 430, 170, same_element)
    assert still_held(opens[0], one, one, 430, 170, same_element, exact=True)
    assert not still_held(opens[0], one, other, 430, 170, same_element, exact=True)


def test_a_link_with_its_own_name_stays_when_its_status_changes():
    def links(*rows):
        return look(*rows, control="Quarterly Report", role="AXLink")

    step = STEP | {"ax_selector": {"role": "AXLink", "title": "Quarterly Report"}}
    ex = executor(["Alice", "Draft", "Quarterly Report"], twins=False)
    assert ex.found_row(step, links(["Published", "Alice"])) is step
    assert ex.found_row(step, links(["Published", "Bob"])) is None


def test_a_status_beside_the_only_button_may_change():
    before, after = (flat(text(t, 0, 100), button("Submit", 200, 100)) for t in ("Checking...", "Ready"))
    node = before["ax_tree_json"]["nodes"][-1]
    assert still_held(node, before, after, 210, 110, same_element)
    assert not still_held(node, before, after, 210, 110, same_element, exact=True)


def test_neighbours_that_trade_places():
    def page(*ids):
        return flat(*[part for i, name in enumerate(ids) for part in (
            text(name, 0, i * 40), button("Open", 300, i * 40))])

    before, after = page("INV-1042", "INV-10420"), page("INV-10420", "INV-1042")
    first = next(n for n in before["ax_tree_json"]["nodes"] if n.get("title") == "Open")
    for exact in (False, True):
        assert still_held(first, before, page("INV-1042", "INV-10420"), 310, 10, same_element, exact=exact)
        assert not still_held(first, before, after, 310, 10, same_element, exact=exact)


def test_the_only_row_of_a_list_without_rows():
    """Its "Delete" was approved with Space for INV-1042. Then another invoice came in above it, or
    took its place."""
    def page(*ids, more=()):
        return flat(*[part for i, name in enumerate(ids) for part in (
            text(name, 0, i * 40), button("Delete", 300, i * 40))], *more, container="AXGroup")

    before = page("INV-1042")
    node = next(n for n in before["ax_tree_json"]["nodes"] if n.get("title") == "Delete")
    assert still_held(node, before, page("INV-1042"), 310, 10, same_element, exact=True)
    assert not still_held(node, before, page("INV-10420"), 310, 10, same_element, exact=True)
    for exact in (False, True):
        assert not still_held(node, before, page("INV-10420", "INV-1042"), 310, 10, same_element, exact=exact)
    # What is typed in the search field is not what a row says; a long page around it is no matter.
    field = [("AXTextField", "INV-1042", 0, 200)]
    only = page("INV-10420", more=field)
    buttons = [n for n in only["ax_tree_json"]["nodes"] if n.get("title") == "Delete"]
    assert in_row(buttons, ["INV-1042"], only) == [] and in_row(buttons, ["INV-10420"], only) == buttons
    long = page("INV-10420", more=[text(f"Note {i}", 0, 300 + 30 * i) for i in range(20)])
    buttons = [n for n in long["ax_tree_json"]["nodes"] if n.get("title") == "Delete"]
    assert in_row(buttons, ["INV-10420"], long) == buttons


def test_a_forms_values_do_not_tell_its_parts():
    parts = flat(text("Profile", 0, 0), ("AXTextField", "a@old.example", 0, 22), button("Save", 0, 44),
                 text("Billing", 0, 120), ("AXTextField", "4242", 0, 142), button("Save", 0, 164))
    assert said(parts, "Save") == [["Profile"], ["Billing"]]


def test_an_older_task_is_not_led_by_a_word_for_another_step():
    old = executor([])
    del old.context["list_rows"]
    old.run.options["prompt"] = "Update my profile email and check billing"
    rows = look(["Profile"], ["Billing"])
    step = STEP | dict(label="Click Open")
    assert old.found_row(step, rows) is step
    assert old.found_row(STEP | dict(label="Open Billing"), rows)["ax_selector"]["index"] == 1


def test_typing_that_is_no_search_leaves_no_row_to_guess():
    memo = [dict(step_id="s1", action="type", label="Type the memo", text="{{file}}")]
    ex = executor(["INV-1042"], before=memo, file="Q4")
    assert ex.found_row(STEP, look(["INV-10420"])) is None
    ex = executor(["INV-1042"], before=TYPED, file="Q4")
    ex.run.options["prompt"] = "In the top search bar, find Q4 and open the invoice"
    assert ex.found_row(STEP, look(["INV-1"], ["INV-2"])) is None
    ex.run.options["prompt"] = "Click the top search bar, find Q4 and open the invoice"
    assert ex.found_row(STEP, look(["INV-1"], ["INV-2"])) is None
    ex.run.options["prompt"] = "Find Q4 and open the top result"
    assert ex.found_row(STEP, look(["INV-1"], ["INV-2"]))["ax_selector"]["index"] == 0


def test_a_link_that_says_what_it_does_is_held_to_its_row():
    step = dict(step_id="s2", action="click", ax_selector=dict(role="AXLink", title="Pay now", index=0))
    now = look(["INV-10420", "Paper Peak"], control="Pay now", role="AXLink")
    assert executor(["INV-1042", "North Loop", "Pay now"], twins=False).found_row(step, now) is None
    assert executor(["INV-10420", "Paper Peak", "Pay now"], twins=False).found_row(step, now) is step
    # The same customer's other invoice, and another value of this run.
    assert executor(["INV-1042", "Paper Peak", "Pay now"], twins=False).found_row(step, now) is None
    now = look(["INV-1042", "draft"], control="Pay now", role="AXLink")
    assert executor(["INV-1042", "draft", "Pay now"], twins=False, file="plan").found_row(step, now) is None


def test_a_long_list_of_boxes_is_read_in_one_go():
    """Every button's row was worked out again for each of the others: 11 s for 200 rows."""
    page = boxes("chrome-flat")["ax_tree_json"]["nodes"][:2]
    for r in range(500):
        for value in (f"INV-{r}", "North Loop", "$5.00", None):
            named = dict(role="AXStaticText", value=value) if value else dict(role="AXButton", title="Open")
            place = dict(parent=page[1]["idx"], frame=dict(x=0, y=r * 30, w=50, h=20))
            page.append(named | place | dict(idx=len(page) + 100))
    obs = dict(ax_tree_json=dict(nodes=page, truncated=False))
    buttons = [n for n in page if n["role"] == "AXButton"]
    started = time.perf_counter()
    assert named_rows(buttons, obs, lambda word: word == "INV-321") == [buttons[321]]
    assert time.perf_counter() - started < 2


def test_untidy_names_and_places_in_a_list_as_real_pages_have_them():
    """As in Python's release list and arXiv's listing: names with spaces around them, boxes named after
    all they hold, "[2]" in front, and a tree cut short."""
    page = [dict(idx=0, role="AXWindow", parent=-1, frame=dict(x=0, y=0, w=900, h=900))]

    def add(parent, role, y, **named):
        place = dict(parent=parent, role=role, frame=dict(x=0, y=y, w=90, h=20))
        page.append(named | place | dict(idx=len(page)))
        return page[-1]["idx"]

    area = add(0, "AXWebArea", 0)
    for i in range(1, 4):
        box = add(area, "AXGroup", i * 40, title=f"[{i}] Paper {i}00{i} [ pdf ]")
        add(box, "AXStaticText", i * 40, value=f"[{i}]")
        paper = f"Paper {i}00{i} "
        add(add(box, "AXLink", i * 40, title=paper), "AXStaticText", i * 40, value=paper)
        add(add(box, "AXLink", i * 40, title=" pdf"), "AXStaticText", i * 40, value=" pdf")
        add(box, "AXStaticText", i * 40, value=f"{i}7 comments")
    obs = dict(ax_tree_json=dict(nodes=page, truncated=True))
    links = [n for n in page if n.get("title") == " pdf"]
    assert [row_words(n, obs) for n in links] == [["Paper 1001"], ["Paper 2002"], ["Paper 3003"]]
    assert in_row(links, ["Paper 2002"], obs) == [links[1]]
    assert named_rows(links, obs, lambda word: word == "Paper 2002") == [links[1]]

