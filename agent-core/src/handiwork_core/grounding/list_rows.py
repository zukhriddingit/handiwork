"""Which row of a list or table a control belongs to, by what the row says.

Every row of an invoice list can have the same "Open" button. Its place says which row it is only
until the list is sorted, filtered or gets a new row.

A page can also draw its rows with plain boxes. Chrome and Safari leave those out of the tree: what is
left is a flat run of texts and buttons, and a row is worked out from their places (`box`)."""

import itertools
import math
import re
from collections import Counter

from handiwork_core.grounding.hybrid_grounder import complete_tree, holds_point, nodes

LISTS = {"AXList", "AXTable", "AXOutline", "AXGrid"}
TEXTS = {"AXStaticText", "AXHeading", "AXTextField"}
# Chrome lists a table's cells a second time under its columns.
NOT_ROWS = {"AXColumn", "AXColumnHeader", "AXScrollBar"}
# "3 min ago", "Today at 10:42", "45%" and "4 KB" say when the row was read, not which row it is.
PASSING = re.compile(
    r"\bago$|^just now$|^(today|yesterday)\b|^\d{1,2}:\d{2}(:\d{2})?(\s?[ap]\.?m\.?)?$"
    r"|^\d+([.,]\d+)?\s?(%|bytes|[kmgt]b)$",
    re.IGNORECASE,
)
# A date, an amount, a place in the list ("2.", "[2]") or a count ("196 comments") says which row it is
# only when nothing better does: "Dec 28" becomes "Today".
WEAK = re.compile(
    r"^(\w{3,9}\.? \d{1,2}(, \d{4})?|\d{1,2} \w{3,9}\.?( \d{4})?|\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4})"
    r"(,? (at )?\d{1,2}:\d{2}(:\d{2})?(\s?[AaPp]\.?[Mm]\.?)?)?$"
    r"|^[-+]?[$€£¥]\s?[\d.,]+$"
    r"|^[\[(#]?\d{1,3}[\]).:]?$|^\d[\d.,]*[kKmM]? [a-z]+$"
)
BUTTONS = {"AXButton", "AXMenuButton", "AXPopUpButton", "AXCheckBox", "AXSwitch", "AXRadioButton"}
# What a click may change in the row itself: a state, not a name.
STATES = {
    "on", "off", "connected", "not connected", "enabled", "disabled", "read", "unread", "new", "active",
    "inactive", "paused", "running", "stopped",
}


def plain(text):
    """A name or text without the spaces that pages leave around and in it (" Download")."""
    return " ".join(text.split()) if isinstance(text, str) else ""


def text_of(node):
    """What a text element says. A browser gives a heading's level as its value."""
    text = plain(node.get("value")) if node["role"] in TEXTS else ""
    return "" if node["role"] == "AXHeading" and re.fullmatch("[1-6]", text) else text


def apart(a, b):
    """The free height between two elements, whichever is higher; endless without places."""
    if not (f := a.get("frame")) or not (g := b.get("frame")):
        return math.inf
    return max(0, g["y"] - f["y"] - f["h"], f["y"] - g["y"] - g["h"])


def spaces(run):
    """The free height above each element of a run but the first: endless where a new column starts."""
    found, bottom, right, last = [], None, None, None
    for k, n in enumerate(run):
        if (f := n.get("frame")) is None:
            found.append(0)
            continue
        # Above the one before, to the right of all so far, and nothing after it is back on the left:
        # a price in a card's corner is no new column.
        column = last is not None and f["x"] >= right and f["y"] + f["h"] <= last["y"] and all(
            m["frame"]["x"] >= f["x"] for m in run[k:] if m.get("frame"))
        found.append(0 if bottom is None else math.inf if column else max(0, f["y"] - bottom))
        edges, last = (f["y"] + f["h"], f["x"] + f["w"]), f
        bottom, right = edges if column or bottom is None else (max(bottom, edges[0]), max(right, edges[1]))
    return found[1:]


class Rows:
    def __init__(self, obs):
        self.nodes = nodes(obs)
        self.by_index = {n.get("idx"): n for n in self.nodes}
        self.children = {}
        for n in self.nodes:
            self.children.setdefault(n.get("parent", -1), []).append(n)
        self.ruled = {n.get("idx") for n in self.nodes if n["role"] in LISTS and any(
            c["role"] == "AXRow" for c in self.children.get(n.get("idx"), []))}
        self.kin = {}  # the controls of one kind and name, every row's "Open"
        for n in self.nodes:
            if (key := self.kind(n)) and not self.in_column(n):
                self.kin.setdefault(key, []).append(n)
        self.held, self.parts, self.boxes, self.said, self.shares = {}, {}, {}, {}, {}  # worked out once
        self.listed, self.tops = None, {}

    def above(self, node):
        """`node` and what holds it, nearest first."""
        seen = set()
        while node is not None and node.get("idx") not in seen:
            seen.add(node.get("idx"))
            yield node
            node = self.by_index.get(node.get("parent", -1))

    def of(self, node, alone=False):
        """The nearest row around `node`, `node` itself included, or None. Without a list around it,
        its part of a page that repeats the control (`box`). `alone`: also when it is the only one."""
        node = self.by_index.get(node.get("idx"), node)
        shared = self.shared(node)
        for n in self.above(node):
            if self.is_row(n):
                # A whole page laid out as one table row says nothing about a control in it.
                return self.box(node) or n if shared(n) else n
            if n["role"] == "AXColumn":  # the second copy of a cell: its twin is in the row
                twins = [t for t in self.nodes if t["role"] == node["role"] and t.get("frame")
                         and t["frame"] == node.get("frame") and not self.in_column(t)]
                return next((r for t in twins if (r := self.of(t)) is not None), None)
        return self.box(node) if self.others(node) or alone else None

    def kind(self, node):
        name = plain(node.get("title")) or plain(node.get("description"))
        return (node["role"], name) if name and node["role"] not in TEXTS else None

    def others(self, node):
        return [n for n in self.kin.get(self.kind(node), []) if n is not node]

    def holders(self, key):
        """How many controls of this kind and name each element is or holds."""
        if key not in self.held:
            self.held[key] = Counter(id(a) for n in self.kin.get(key, []) for a in self.above(n))
        return self.held[key]

    def shared(self, node):
        """Whether an element is or holds another control of the same kind and name as `node`."""
        held = self.holders(self.kind(node))
        one = any(n is node for n in self.kin.get(self.kind(node), []))
        mine = {id(a) for a in self.above(node)} if one else set()
        return lambda n: held[id(n)] > (id(n) in mine)

    def box(self, node):
        """The part of a page that belongs to `node` and to no other control of its kind and name, as
        a row of `members`: the element around it alone, else what is on its line, else its share of a
        run of stacked parts. For the only such control: what is on its line, else the nearest element
        around it that has a text. None when it says nothing or too much to be a row."""
        if id(node) in self.boxes:
            return self.boxes[id(node)]
        if self.others(node):
            top = self.top(node)
            parent = top.get("parent", -1)
            members = [top] if self.own_top(node) else []
            if beside := [] if members else self.on_line(parent, top, node):
                members = [top, *beside]
            elif part := [] if members else self.stacked(parent, self.kind(node)).get(id(top)):
                members = [top, *part]
            elif not members and self.says(top, node):
                members = [top]  # two rows that say the same
        else:
            members, around, top = [], None, node
            while (up := self.by_index.get(top.get("parent", -1))) is not None:
                members += self.on_line(up.get("idx"), top, node)
                told = any(self.says(n, node, links=False) for n in members)
                page = up["role"] in {"AXWebArea", "AXWindow"}
                if told and not page and self.small(up, node):
                    members = [up]  # a card's title stands above the "Unpaid" beside its button
                if told or page:
                    break
                if around is None and self.says(up, node, links=False):
                    around = up
                top = up
            # A link on its line may be the row's title, or only its "Edit": what is around says more,
            # unless that is most of the page.
            if around is not None and not told and (not members or len(self.inside(around)) <= 12):
                members = [*members, around]
        row = dict(role="box", members=[node, *members], kind=self.kind(node))
        self.boxes[id(node)] = row if members and len(self.words(row)) <= 12 else None
        return self.boxes[id(node)]

    def small(self, element, node):
        """Whether an element around a control can be one card or row, by its height and its words."""
        frame, own = element.get("frame"), node.get("frame")
        low = frame and own and frame["h"] <= max(8 * own["h"], 240)
        return bool(low) and len(self.inside(element)) <= 12

    def top(self, node):
        """The largest element around a control that holds no other of its kind and name."""
        shared = self.shared(node)
        while (up := self.by_index.get(node.get("parent", -1))) is not None and not shared(up):
            node = up
        return node

    def own_top(self, node):
        """Whether that element says something that none of the others' do. A box with only
        "Edit | Delete" in it is in every row, and the row is around it."""
        key = self.kind(node)
        if key not in self.tops:
            said = {id(n): self.inside(self.top(n)) for n in self.kin[key]}
            self.tops[key] = said, Counter(w for words in said.values() for w in words)
        said, times = self.tops[key]
        return any(times[w] == 1 and any(c.isalnum() for c in w) for w in said.get(id(node), ()))

    def inside(self, element):
        return self.words(dict(role="box", members=[element]))

    def says(self, element, node, links=True):
        """Whether an element has a text that is not only the name of a control that repeats, as the
        "Edit" and "Delete" of every row are. A "|" between them is no text."""
        todo = [element]
        while todo:
            n = todo.pop()
            if n is node or n["role"] == "AXTextField" or n["role"] in BUTTONS:
                continue
            if n["role"] == "AXLink" and (kind := self.kind(n)):
                if links and len(self.kin.get(kind, [])) < 2:
                    return True
                continue
            if any(c.isalnum() for c in text_of(n) or (plain(n.get("title")) if n["role"] in TEXTS else "")):
                return True
            todo += self.children.get(n.get("idx"), [])
        return False

    def on_line(self, parent, top, node):
        """What stands beside `top` on the line of `node`; nothing when another such control does too.
        A sidebar as high as the page is on every line, and beside no row."""
        if not (frame := node.get("frame")):
            return []
        y, shared = frame["y"] + frame["h"] / 2, self.shared(node)
        line = [n for n in self.children.get(parent, [])
                if n is not top and (f := n.get("frame")) and f["y"] <= y <= f["y"] + f["h"]]
        if any(shared(n) for n in line):
            return []
        lines = [f["y"] + f["h"] / 2 for n in self.kin.get(self.kind(node), []) if (f := n.get("frame"))]
        line = [n for n in line if (f := n["frame"])["h"] <= max(4 * frame["h"], 120)
                or len(lines) > 1 and sum(f["y"] <= at <= f["y"] + f["h"] for at in lines) == 1]
        return line if any(self.says(n, node) for n in line) else []

    def stacked(self, parent, key):
        """For each part of a run that is or holds one of these controls, the elements that go with it:
        between two of them the run is split where the space is widest. Never by counting alone: a
        footer or a second button would give every control the next one's texts."""
        if (parent, key) in self.parts:
            return self.parts[parent, key]
        found = self.parts[parent, key] = {}
        held = self.holders(key)
        run = [n for n in self.children.get(parent, []) if held[id(n)] or self.inside(n)]
        marks = [i for i, n in enumerate(run) if held[id(n)]]
        splits = {}  # the widest space, and where the later one's part starts, by the earlier's place
        for a, b in itertools.pairwise(marks):
            wide = sorted(((gap, a + 1 + k) for k, gap in enumerate(spaces(run[a : b + 1]))), reverse=True)
            if len(wide) > 1 and wide[0][0] > wide[1][0] + 1:
                splits[a] = wide[0]
        if not splits:
            return found
        widest = min(gap for gap, _ in splits.values())
        ahead = max(b - splits[a][1] for a, b in itertools.pairwise(marks) if a in splits)
        behind = max(split - a - 1 for a, (_, split) in splits.items())
        # The end ones show whether the split is right: a control below its texts has them in the first
        # part too, and one that starts its part has nothing above it as near as another part would be.
        # Else the space inside a part is wider than the one between two. The same goes for the last.
        near = max((gap for gap, _ in splits.values() if gap < math.inf), default=0) + 2
        above = spaces(run[max(0, marks[0] - ahead) : marks[0] + 1])
        below = spaces(run[marks[-1] : marks[-1] + behind + 1])
        over, under = run[max(0, marks[0] - 1)], run[min(marks[-1] + 1, len(run) - 1)]
        first = next((i for i, gap in enumerate(reversed(above)) if gap >= widest), len(above))
        last = next((i for i, gap in enumerate(below) if gap >= widest), len(below))
        if not (first if ahead else over is run[marks[0]] or apart(over, run[marks[0]]) >= near):
            return found
        if not (last if behind else under is run[marks[-1]] or apart(run[marks[-1]], under) >= near):
            return found
        # Where the others have a text above or below, the first and the last must have one too: the
        # buttons beside them are none.
        def told(start, end):
            return any(self.says(n, run[marks[0]]) for n in run[start:end])

        above = any(told(splits[a][1], b) for a, b in itertools.pairwise(marks) if a in splits)
        below = any(told(a + 1, split) for a, (_, split) in splits.items())
        if above and not told(marks[0] - first, marks[0]):
            return found
        if below and not told(marks[-1] + 1, marks[-1] + 1 + last):
            return found
        for i, m in enumerate(marks):
            before = marks[i - 1] if i else None
            after = m if i < len(marks) - 1 else None
            if any(at is not None and at not in splits for at in (before, after)):
                continue
            start = m - (first if ahead else 0) if before is None else splits[before][1]
            end = m + 1 + (last if behind else 0) if after is None else splits[after][1]
            found[id(run[m])] = [n for n in run[start:end] if n is not run[m]]
        return found

    def in_column(self, node):
        return any(n["role"] == "AXColumn" for n in self.above(node))

    def is_row(self, node):
        """An AXRow, or an item of a list that has none (Chrome adds a table's header as a group)."""
        parent = self.by_index.get(node.get("parent", -1))
        return node["role"] == "AXRow" or (
            parent is not None and parent["role"] in LISTS and node["role"] not in NOT_ROWS
            and parent.get("idx") not in self.ruled
        )

    def beside(self, row):
        """The other rows of the same list, also when each has a group of its own around it."""
        if row["role"] == "box":
            boxes = [self.box(t) for t in self.kin.get(row["kind"], [])]
            return [box for box in boxes if box is not None and box is not row]

        def list_of(n):
            return next((a.get("idx") for a in self.above(n) if a is not n and a["role"] in LISTS), None)

        if self.listed is None:
            self.listed = {}
            for n in self.nodes:
                if self.is_row(n):
                    self.listed.setdefault(list_of(n), []).append(n)
        mine = {id(n) for n in self.above(row)}
        return [n for n in self.listed.get(list_of(row), []) if id(n) not in mine]

    def words(self, row):
        """Every name and text in the row. A control's state (a tick, a slider) is no name."""
        if id(row) in self.said:
            return self.said[id(row)][1]
        said, todo = set(), list(row.get("members") or [row])
        while todo:
            n = todo.pop()
            if row["role"] == "box" and n["role"] == "AXTextField":
                continue  # what is typed in a form says nothing about which part of a page it is
            said.update(n.get(k) for k in ("title", "description"))
            said.add(text_of(n))
            todo += self.children.get(n.get("idx"), [])
        said = {plain(w) for w in said} - {""}
        self.said[id(row)] = row, said  # kept with the row, so that its id stays its own
        return said

    def own_words(self, row):
        """The words that no other row of the same list says, less those that pass by."""
        if row["role"] == "box":
            if row["kind"] not in self.shares:
                self.shares[row["kind"]] = Counter(w for n in [row, *self.beside(row)] for w in self.words(n))
            own = {w for w in self.words(row) if self.shares[row["kind"]][w] == 1}
        else:
            own = self.words(row) - {w for n in self.beside(row) for w in self.words(n)}
        return {w for w in own if not PASSING.search(w)}


def row_words(node, obs):
    """What tells the row of `node` from the others of its list, sorted; [] when nothing does. In a
    tree that was cut short another row may say the same: a replay that then finds two picks none."""
    if node is None:
        return []
    rows = Rows(obs)
    row = rows.of(node)
    own = rows.own_words(row) if row is not None else set()
    said = rows.words(row) if row is not None else set()
    strong = {w for w in own if w.casefold() not in STATES and not WEAK.search(w)}
    # A browser names a box after all it holds, "[2] arXiv:2612.44945 [ pdf ]": its parts say it better.
    strong = {w for w in strong if sum(o != w and len(o) > 1 and o in w for o in said) < 2} or strong
    # A button's name says what it does. It tells the row only when nothing else does.
    if node["role"] in BUTTONS:
        strong = strong - names_of(node) or strong
    return sorted(strong or own)


def names_of(node):
    return {plain(node.get("title")), plain(node.get("description"))}


def named_alone(node, obs):
    """The control's own name tells its row from others that are there to be told from: the link
    "INV-1042" does. The "Open" of a list with one row does not, nor does a button that only one
    row happens to have ("Pay now")."""
    rows = Rows(obs)
    row = rows.of(node) if node is not None else None
    return row is None or bool(
        node["role"] not in BUTTONS and rows.beside(row) and plain(node.get("title")) in rows.own_words(row)
    )


def another_row(node, words, obs, new=()):
    """The control is alone by its name, but that name says what it does, and its row is not the
    learned one: "Pay now" is on another invoice now. A number the learned row said ("INV-1042") is
    gone, or all it said is, or one of the words that are `new` this time. "Draft" may be "Published"."""
    names = names_of(node)
    if names & set(new) or any(re.search(r"\d", name) for name in names):
        return False
    rows = Rows(obs)
    if (row := rows.of(node)) is None:
        return False
    now, rest = rows.words(row), set(words) - names
    return bool(rest) and (not rest & now or any(
        w not in now and (w in new or re.search(r"\d", w) and not WEAK.search(w)) for w in rest))


def without_copies(candidates, obs):
    """The candidates less the second copies that Chrome lists under a table's columns."""
    rows = Rows(obs)
    return [n for n in candidates if not rows.in_column(n)] or list(candidates)


def in_row(candidates, words, obs):
    """The candidates whose row says all of `words`."""
    rows = Rows(obs)
    return [
        n for n in without_copies(candidates, obs)
        if (row := rows.of(n, alone=True)) is not None and set(words) <= rows.words(row)
    ]


def named_rows(candidates, obs, names):
    """The candidates whose row is the only one to say something that `names(word)` finds in the task."""
    rows, found = Rows(obs), []
    for n in without_copies(candidates, obs):
        row = rows.of(n)
        own = rows.own_words(row) - names_of(n) if row is not None else set()
        if any(len(w) > 2 and w.casefold() not in STATES and names(w) for w in own):
            found.append(n)
    return found


def still_held(node, before, after, x, y, same, exact=False):
    """The element chosen on `before` still holds the point on `after`, in the same row. True as
    well when there is nothing to tell by: no element, or a cut tree that shows none of its kind
    at the point.

    `same(a, b)` says whether two nodes are the same element, wherever they are. The row is the
    same when it still says more than half of the words only it said, and no other row now says as
    many: a mail may no longer be "Unread" meanwhile, and another be. `exact`, for a step the
    person approved with Space, wants everything the row said but the time and the progress."""
    if node is None:
        return True
    old, new = Rows(before), Rows(after)
    # The only "Delete" may be another invoice's by now: what is around it says so.
    row = old.of(node, alone=exact or len(new.kin.get(new.kind(node), [])) > 1)
    said = {w for w in old.words(row) if not PASSING.search(w)} if row is not None else set()
    own = old.own_words(row) if row is not None else set()
    if node["role"] in BUTTONS:
        own = own - names_of(node)
    another = False
    for n in new.nodes:
        if n["role"] != node["role"] or not n.get("frame") or not holds_point(n["frame"], x, y):
            continue
        another = True
        if not same(node, n):
            continue
        if n["role"] in {"AXStaticText", "AXHeading"} and n.get("value") != node.get("value"):
            continue
        if row is None:
            return True
        there = new.of(n, alone=True)
        if there is None:
            continue
        now = new.words(there)
        if exact:
            if said <= now:
                return True
        elif (not own and 2 * len(said & now) >= len(said)) or (
            own and 2 * len(own & now) > len(own)
            and all(len(own & new.words(n)) < len(own & now) for n in new.beside(there))
        ):
            return True
    # It was there before, so only a look that was cut short can miss it.
    return not exact and not another and not complete_tree(after)
