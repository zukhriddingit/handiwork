import ApplicationServices
import CoreGraphics
import Foundation
@testable import HandiworkKit
import Synchronization
import Testing

/// An accessibility tree for the inert-text proof, with any read made to fail or answer absent.
final class FakeDropTree: DropTextTree, @unchecked Sendable {
    enum Read: String, CaseIterable, Sendable { case role, layout, actions, focused, linked, settable, parent, children }

    struct Item {
        var role: String
        var subrole: String?
        var frame: CGRect?
        var hidden = false
        var actions: [String] = []
        var focused: Bool? = false
        var url = false
        var settable = false
        var parent: Int?
        var children: [Int] = []
    }

    var nodes: [Int: Item] = [:]
    var failing: Set<String> = []  // "id.read"
    private(set) var log: [String] = []
    /// Runs before each read with the count so far.
    var onRead: ((Int) -> Void)?

    func add(_ id: Int, _ node: Item) {
        nodes[id] = node
        if let parent = node.parent, !(nodes[parent]?.children.contains(id) ?? true) {
            nodes[parent]?.children.append(id)
        }
    }

    func fail(_ id: Int, _ read: Read) { failing.insert("\(id).\(read.rawValue)") }

    private func answer<V>(_ id: Int, _ read: Read, _ value: () -> ProofRead<V>) -> ProofRead<V> {
        onRead?(log.count)
        log.append("\(id).\(read.rawValue)")
        if failing.contains("\(id).\(read.rawValue)") { return .failed("ax-25204") }
        return value()
    }

    func same(_ a: Int, _ b: Int) -> Bool { a == b }

    func role(_ node: Int) -> ProofRead<String> {
        answer(node, .role) { nodes[node].map { ProofRead.value($0.role) } ?? .failed("gone") }
    }

    func layout(_ node: Int) -> ProofRead<ProofLayout> {
        answer(node, .layout) {
            guard let n = nodes[node] else { return .failed("gone") }
            return .value(ProofLayout(role: n.role, subrole: n.subrole, frame: n.frame, hidden: n.hidden))
        }
    }

    func actions(_ node: Int) -> ProofRead<[String]> { answer(node, .actions) { .value(nodes[node]?.actions ?? []) } }
    func focused(_ node: Int) -> ProofRead<Bool> {
        answer(node, .focused) { nodes[node]?.focused.map(ProofRead.value) ?? .absent }
    }
    func linked(_ node: Int) -> ProofRead<Bool> { answer(node, .linked) { .value(nodes[node]?.url ?? false) } }
    func settable(_ node: Int) -> ProofRead<Bool> { answer(node, .settable) { .value(nodes[node]?.settable ?? false) } }
    func parent(_ node: Int) -> ProofRead<Int> {
        answer(node, .parent) { nodes[node]?.parent.map(ProofRead.value) ?? .absent }
    }
    func children(_ node: Int) -> ProofRead<[Int]> { answer(node, .children) { .value(nodes[node]?.children ?? []) } }

    func reads(of id: Int) -> [String] { log.filter { $0.hasPrefix("\(id).") } }
}

/// Round 26 (Gemini r25 blocks 1-2, should-fix 1): the inert-text proof fails closed.
@Suite("Drop text proof")
struct DropTextProofTests {
    // Attempt 26's moved s12 drop and window (DropReleaseTests).
    static let end = CGPoint(x: 360.10592, y: 564.0470284371328)
    static let window = CGRect(x: 36, y: 60, width: 1024, height: 681)
    static let windowID = 0
    static let textID = 1

    /// Shotcut's window as the real tooltip release saw it (hw-weekly-28 daemon.log lines 148, 619:
    /// ancestors=[AXWindow] beneath=[]): the clip tooltip, a direct child of the AXWindow, actions
    /// [AXRaise], at its stale frame, and 95 other window children none of whose frames hold the
    /// drop, plus zero-size and frameless passive wrappers.
    static func shotcut() -> FakeDropTree {
        let tree = FakeDropTree()
        tree.add(windowID, .init(role: "AXWindow", subrole: "AXStandardWindow", frame: window, actions: ["AXRaise"]))
        tree.add(textID, .init(role: "AXStaticText", frame: CGRect(x: 357, y: 558, width: 84, height: 32),
                               actions: ["AXRaise"], parent: windowID))
        let roles = ["AXButton", "AXCheckBox", "AXStaticText", "AXGroup", "AXMenuButton"]
        for i in 0..<95 {
            // A grid over the top of the window, clear of the drop at y 564.
            let frame = CGRect(x: 40 + Double(i % 19) * 52, y: 70 + Double(i / 19) * 60, width: 48, height: 40)
            tree.add(100 + i, .init(role: roles[i % roles.count], frame: frame, actions: ["AXPress"], parent: windowID))
        }
        // A zero-size wrapper whose child is elsewhere, and a frameless passive one with no children.
        tree.add(200, .init(role: "AXGroup", frame: CGRect(x: 0, y: 0, width: 0, height: 0), parent: windowID))
        tree.add(201, .init(role: "AXButton", frame: CGRect(x: 900, y: 650, width: 30, height: 20),
                            actions: ["AXPress"], parent: 200))
        tree.add(210, .init(role: "AXGroup", frame: nil, actions: ["AXRaise"], parent: windowID))
        return tree
    }

    static func prove(_ tree: FakeDropTree, own: Int? = windowID, screens: [CGRect] = [.infinite],
                      stop: @escaping () -> String? = { nil }) -> DropText {
        DropTextProof(tree: tree, point: end, screens: screens, stop: stop).run(text: textID, ownWindow: own)
    }

    /// The VM's one display, as `AXInspector.screenFrames` reports it.
    static let screen = [CGRect(x: 0, y: 0, width: 1400, height: 900)]

    static func inert(_ facts: DropText) -> Bool {
        var hit = DropReleaseTests.tooltip()
        hit.text = facts
        return Drag.inertText(hit, at: end, window: window)
    }

    @Test func realTooltipIsProvenInert() throws {
        let tree = Self.shotcut()
        let facts = Self.prove(tree)
        #expect(facts.gap == nil)
        #expect(facts.ancestors == ["AXWindow"] && facts.beneath == [])
        #expect(facts.actions == ["AXRaise"] && facts.focused == false && facts.settable == false && !facts.linked)
        #expect(Self.inert(facts))
        // Text: 5 reads, its parent, the window's role and layout, two children reads, every window
        // child's role and layout, the frameless wrapper's actions and settable, the zero-size
        // wrapper's children and its child's role and layout: well inside the read cap and the budget.
        let reads = try #require(facts.reads)
        #expect(reads < 240 && reads == tree.log.count)
        // Nothing but the role and layout is read of a button whose frame misses the point.
        #expect(tree.reads(of: 100) == ["100.role", "100.layout"])
    }

    /// Adds a passive ancestor between the text and its window, and a passive container that holds
    /// the point beside it: still inert, but every read now has a node to fail on.
    static func nested() -> FakeDropTree {
        let tree = shotcut()
        tree.nodes[windowID]?.children.removeAll { $0 == textID }
        tree.add(400, .init(role: "AXGroup", frame: CGRect(x: 300, y: 500, width: 200, height: 100),
                            parent: windowID))
        tree.nodes[textID]?.parent = 400
        tree.nodes[400]?.children = [textID]
        tree.add(300, .init(role: "AXScrollArea", frame: CGRect(x: 200, y: 450, width: 400, height: 200),
                            parent: windowID))
        tree.add(301, .init(role: "AXGroup", frame: nil, parent: 300))
        return tree
    }

    @Test func nestedPassiveIsInert() {
        let facts = Self.prove(Self.nested())
        #expect(facts.gap == nil && facts.ancestors == ["AXGroup", "AXWindow"] && facts.beneath == ["AXScrollArea"])
        #expect(Self.inert(facts))
    }

    static let failures: [String] = [
        "1.layout", "1.actions", "1.focused", "1.linked", "1.settable", "1.parent", "1.children",
        "400.role", "400.layout", "400.actions", "400.settable", "400.parent",
        "0.role", "0.layout", "0.children",
        "100.role", "100.layout", "200.children", "201.role", "201.layout", "210.layout", "210.actions",
        "210.settable", "300.role", "300.layout", "300.actions", "300.settable", "300.children", "301.role",
        "301.layout", "301.actions",
    ]

    /// Any failed read (an AX error other than unsupported or no value, a timeout, a wrong type)
    /// leaves the facts incomplete, and the drop is refused. The old walk read `[]`, nil or false
    /// for each of these (AXRead.elements, AXRead.value, quickFrame skipping) and released.
    @Test(arguments: failures)
    func failedReadRefuses(_ spec: String) {
        let tree = Self.nested()
        let parts = spec.split(separator: ".")
        tree.fail(Int(parts[0])!, FakeDropTree.Read(rawValue: String(parts[1]))!)
        let facts = Self.prove(tree)
        #expect(facts.gap != nil, "\(spec)")
        #expect(!Self.inert(facts), "\(spec)")
    }

    @Test func absentFocusIsNotInert() {
        let tree = Self.shotcut()
        tree.nodes[Self.textID]?.focused = nil
        #expect(!Self.inert(Self.prove(tree)))
    }

    @Test func hiddenSubtreesAreSkippedUnread() {
        let tree = Self.shotcut()
        // A node marked hidden over the drop: neither it nor its children are read beyond its
        // role and layout. (Shotcut's crashing docks are not marked hidden; they sit at stale off-screen
        // frames: `offScreenDocksAreSkippedUnread`.)
        tree.add(500, .init(role: "AXButton", frame: CGRect(x: 300, y: 500, width: 200, height: 100), hidden: true,
                            actions: ["AXPress"], parent: Self.windowID))
        tree.add(501, .init(role: "AXCell", frame: CGRect(x: 350, y: 550, width: 50, height: 50), parent: 500))
        let facts = Self.prove(tree)
        #expect(Self.inert(facts))
        #expect(tree.reads(of: 500) == ["500.role", "500.layout"] && tree.reads(of: 501).isEmpty)
    }

    /// Gemini r26 block 2: Qt's hidden docks are AXTables and AXLists at stale frames above the
    /// screen, not marked hidden, some laid out at zero size. Reading any attribute but the role of
    /// their AXCells crashes Shotcut (`shotcut-crash/FINDINGS.md`). The walk skips them with the
    /// observation walker's predicate and real screens, before reading a cell. The old walk
    /// descended a zero-size table to its cells' layouts (the batch reads AXSize).
    @Test(arguments: ["zeroSizeTable", "zeroSizeUnderFrameless", "sizedTable", "zeroSizeRows"])
    func offScreenDocksAreSkippedUnread(_ scenario: String) {
        let tree = Self.shotcut()
        var cells: [Int] = []
        func dock(_ id: Int, parent: Int, frame: CGRect, rowFrame: CGRect) {
            tree.add(id, .init(role: "AXTable", frame: frame, parent: parent))
            for r in 0..<6 {
                tree.add(id + 1 + r * 3, .init(role: "AXRow", frame: rowFrame, parent: id))
                for c in 1...2 {
                    let cell = id + 1 + r * 3 + c
                    tree.add(cell, .init(role: "AXCell", frame: CGRect(x: -773, y: -259 + Double(r) * 20, width: 80, height: 20),
                                         actions: ["AXPress"], parent: id + 1 + r * 3))
                    cells.append(cell)
                }
            }
        }
        let zero = CGRect(x: -773, y: -259, width: 0, height: 0)
        switch scenario {
        case "zeroSizeTable":
            dock(800, parent: Self.windowID, frame: zero, rowFrame: CGRect(x: -773, y: -259, width: 160, height: 20))
        case "zeroSizeUnderFrameless":
            tree.add(790, .init(role: "AXGroup", frame: nil, parent: Self.windowID))
            dock(800, parent: 790, frame: zero, rowFrame: CGRect(x: -773, y: -259, width: 160, height: 20))
        case "sizedTable":
            dock(800, parent: Self.windowID, frame: CGRect(x: -773, y: -259, width: 160, height: 120),
                 rowFrame: CGRect(x: -773, y: -259, width: 160, height: 20))
        default:  // the rows zero-size off screen too
            dock(800, parent: Self.windowID, frame: zero, rowFrame: zero)
        }
        let facts = Self.prove(tree, screens: Self.screen)
        #expect(facts.gap == nil && Self.inert(facts), "\(scenario)")
        #expect(cells.allSatisfy { tree.reads(of: $0).isEmpty }, "\(scenario)")
        // The table itself: its role (behind a frameless wrapper) and layout, never its children.
        #expect(tree.reads(of: 800).allSatisfy { ["800.layout", "800.role"].contains($0) }, "\(scenario)")
        // On the walk's default screens (every point on screen) the zero-size table would still be
        // descended, as the observation walker would; with the real screens it is not.
        if scenario == "zeroSizeTable" {
            let open = Self.shotcut()
            open.nodes = tree.nodes
            _ = Self.prove(open)
            #expect(open.reads(of: 800).contains("800.children"))
        }
    }

    /// A cell reached only through a frameless or zero-size wrapper has no on-screen container to
    /// vouch for it: only its role is read, and the drop is refused.
    @Test(arguments: ["frameless", "zeroSize"])
    func unprovenCellIsNeverLaidOut(_ wrapper: String) {
        let tree = Self.shotcut()
        tree.add(790, .init(role: "AXGroup", frame: wrapper == "frameless" ? nil : CGRect(x: 360, y: 564, width: 0, height: 0),
                            parent: Self.windowID))
        tree.add(791, .init(role: "AXCell", frame: CGRect(x: 350, y: 550, width: 40, height: 20), parent: 790))
        let facts = Self.prove(tree, screens: Self.screen)
        #expect(facts.gap == "unproven_cell" && !Self.inert(facts))
        #expect(tree.reads(of: 791) == ["791.role"])
        // Under an on-screen frame too: `cellUnderShownContainerIsNeverLaidOut`.
    }

    /// Gemini r27 should-fix 3a: text inside a cell (a Playlist label) whose dock may have been
    /// tabbed away since the hit test. Only the cell's role is read, never its layout (AXSize), and
    /// the proof ends as before: the cell names a non-passive ancestor, so the drop is refused.
    @Test(arguments: ["direct", "throughGroup"])
    func cellAncestorIsNeverLaidOut(_ scenario: String) {
        let tree = Self.shotcut()
        tree.nodes[Self.windowID]?.children.removeAll { $0 == Self.textID }
        tree.add(450, .init(role: "AXCell", frame: CGRect(x: 300, y: 500, width: 200, height: 100), parent: Self.windowID))
        if scenario == "direct" {
            tree.nodes[Self.textID]?.parent = 450
            tree.nodes[450]?.children = [Self.textID]
        } else {
            tree.add(451, .init(role: "AXGroup", frame: CGRect(x: 320, y: 520, width: 160, height: 60), parent: 450))
            tree.nodes[Self.textID]?.parent = 451
            tree.nodes[451]?.children = [Self.textID]
        }
        let facts = Self.prove(tree, screens: Self.screen)
        #expect(tree.reads(of: 450) == ["450.role"], "\(scenario): \(tree.reads(of: 450))")
        #expect(facts.gap == nil, "\(scenario)")
        #expect(facts.ancestors == (scenario == "direct" ? ["AXCell"] : ["AXGroup", "AXCell"]), "\(scenario)")
        #expect(!Self.inert(facts), "\(scenario)")
    }

    /// Gemini r27 should-fix 3b: a cell met in the window walk is never laid out, even under a
    /// container with an on-screen frame (the window itself, or a passive group holding the point).
    /// Its frame is then unread, so it may be at the point: the drop is refused, as a cell at the
    /// point already was. A cell elsewhere was skipped before; it is now refused unread.
    @Test(arguments: ["shownGroup", "window", "windowElsewhere", "textChild"])
    func cellUnderShownContainerIsNeverLaidOut(_ scenario: String) {
        let tree = Self.shotcut()
        let cellFrame = CGRect(x: 350, y: 550, width: 40, height: 20)
        switch scenario {
        case "shownGroup":
            tree.add(792, .init(role: "AXGroup", frame: CGRect(x: 300, y: 500, width: 200, height: 100), parent: Self.windowID))
            tree.add(793, .init(role: "AXCell", frame: cellFrame, parent: 792))
        case "window":
            tree.add(793, .init(role: "AXCell", frame: cellFrame, parent: Self.windowID))
        case "windowElsewhere":
            tree.add(793, .init(role: "AXCell", frame: CGRect(x: 900, y: 650, width: 40, height: 20), parent: Self.windowID))
        default:
            tree.add(793, .init(role: "AXCell", frame: cellFrame, parent: Self.textID))
        }
        let facts = Self.prove(tree, screens: Self.screen)
        #expect(tree.reads(of: 793) == ["793.role"], "\(scenario): \(tree.reads(of: 793))")
        #expect(facts.gap == "unproven_cell" && !Self.inert(facts), "\(scenario)")
    }

    /// Gemini r26 should-fix 1: a NaN or infinite frame, a text that is no longer static text, and a
    /// hidden ancestor all fail closed.
    @Test(arguments: ["nan", "infinite", "role", "hiddenAncestor"])
    func malformedFactsRefuse(_ fault: String) {
        let tree = Self.nested()
        switch fault {
        case "nan": tree.add(600, .init(role: "AXGroup", frame: CGRect(x: CGFloat.nan, y: 550, width: 30, height: 30),
                                        parent: Self.windowID))
        case "infinite": tree.add(600, .init(role: "AXGroup", frame: CGRect(x: 350, y: 550, width: CGFloat.infinity, height: 30),
                                             parent: Self.windowID))
        case "role": tree.nodes[Self.textID]?.role = "AXButton"
        default: tree.nodes[400]?.hidden = true
        }
        let facts = Self.prove(tree)
        #expect(facts.gap != nil && !Self.inert(facts), "\(fault)")
        var p = CGPoint(x: CGFloat.nan, y: 558), size = CGSize(width: 84, height: 32)
        let values = [kAXStaticTextRole as CFString, Self.axError(.noValue), AXValueCreate(.cgPoint, &p)!,
                      AXValueCreate(.cgSize, &size)!, Self.axError(.attributeUnsupported)] as [CFTypeRef]
        #expect(Self.isFailed(LiveDropTextTree.layout(.success, values as CFArray)))
    }

    @Test(arguments: ["button", "pressGroup", "underFrameless", "depth", "zeroSizeHolder"])
    func framelessAndZeroSize(_ scenario: String) {
        let tree = Self.shotcut()
        switch scenario {
        case "button":  // a frameless control may be anywhere, the point included
            tree.add(600, .init(role: "AXButton", frame: nil, actions: ["AXPress"], parent: Self.windowID))
        case "pressGroup":
            tree.add(600, .init(role: "AXGroup", frame: nil, actions: ["AXPress"], parent: Self.windowID))
        case "underFrameless":
            tree.add(600, .init(role: "AXGroup", frame: nil, parent: Self.windowID))
            tree.add(601, .init(role: "AXButton", frame: CGRect(x: 350, y: 550, width: 30, height: 30),
                                actions: ["AXPress"], parent: 600))
        case "depth":  // four frameless levels with a child left: not walked to the end
            for (id, parent) in [(600, Self.windowID), (601, 600), (602, 601), (603, 602)] {
                tree.add(id, .init(role: "AXGroup", frame: nil, parent: parent))
            }
            tree.add(604, .init(role: "AXGroup", frame: CGRect(x: 0, y: 0, width: 5, height: 5), parent: 603))
        default:  // a zero-size wrapper cannot be hit, but its child at the point can
            tree.add(600, .init(role: "AXButton", frame: CGRect(x: 360, y: 564, width: 0, height: 0),
                                actions: ["AXPress"], parent: Self.windowID))
            tree.add(601, .init(role: "AXTextField", frame: CGRect(x: 350, y: 550, width: 30, height: 30),
                                settable: true, parent: 600))
        }
        let facts = Self.prove(tree)
        #expect(!Self.inert(facts), "\(scenario)")
        if scenario == "depth" { #expect(facts.gap == "frameless_depth") }
    }

    @Test func threeFramelessLevelsAreWalked() {
        let tree = Self.shotcut()
        for (id, parent) in [(600, Self.windowID), (601, 600), (602, 601)] {
            tree.add(id, .init(role: "AXGroup", frame: nil, parent: parent))
        }
        #expect(Self.inert(Self.prove(tree)))
    }

    @Test(arguments: ["link", "text", "elsewhere"])
    func textChildren(_ scenario: String) {
        let tree = Self.shotcut()
        let frame = scenario == "elsewhere" ? CGRect(x: 420, y: 560, width: 10, height: 10)
            : CGRect(x: 355, y: 560, width: 20, height: 10)
        tree.add(700, .init(role: scenario == "link" ? "AXLink" : "AXStaticText", frame: frame,
                            actions: ["AXPress"], url: scenario == "link", parent: Self.textID))
        let facts = Self.prove(tree)
        #expect(tree.reads(of: Self.textID).contains("1.children"))
        #expect(Self.inert(facts) == (scenario == "elsewhere"), "\(scenario)")
    }

    @Test func windowMustBeTheHitTestsWindow() {
        let tree = Self.shotcut()
        tree.add(9, .init(role: "AXWindow", frame: Self.window))
        #expect(Self.prove(tree, own: 9).gap == "window_mismatch")
        #expect(Self.prove(tree, own: nil).gap == "no_own_window")
        #expect(!Self.inert(Self.prove(tree, own: 9)))
    }

    static let actionable: [String] = ["AXPress", "AXConfirm", "AXShowMenu", "settable", "AXDialog",
                                       "AXApplicationAlertDialog"]

    /// A clickable card or a drop target is often an AXGroup or AXUnknown with an action, around
    /// or under a label with none (Gemini r25 block 2).
    @Test(arguments: ["AXGroup", "AXUnknown"], actionable)
    func actionableContainersRefuse(_ role: String, _ kind: String) {
        for place in ["ancestor", "beneath"] {
            let tree = Self.nested()
            let id = place == "ancestor" ? 400 : 300
            tree.nodes[id]?.role = role
            switch kind {
            case "settable": tree.nodes[id]?.settable = true
            case "AXDialog", "AXApplicationAlertDialog": tree.nodes[id]?.subrole = kind
            default: tree.nodes[id]?.actions = ["AXRaise", kind]
            }
            let facts = Self.prove(tree)
            #expect(facts.gap == nil, "\(role) \(kind) \(place)")
            #expect(!Self.inert(facts), "\(role) \(kind) \(place)")
            let list = (place == "ancestor" ? facts.ancestors : facts.beneath) ?? []
            #expect(list.contains { $0.hasPrefix("\(role)[") }, "\(role) \(kind) \(place): \(list)")
        }
    }

    @Test func budgetAndReadCapRefuse() {
        let tree = Self.shotcut()
        let facts = Self.prove(tree, stop: { tree.log.count >= 30 ? "budget" : nil })
        #expect(facts.gap == "budget" && !Self.inert(facts))
        let wide = Self.shotcut()
        for i in 0..<700 {
            wide.add(1000 + i, .init(role: "AXGroup", frame: CGRect(x: 40, y: 70, width: 5, height: 5), parent: Self.windowID))
        }
        let capped = Self.prove(wide)
        #expect(capped.gap == "read_limit" && !Self.inert(capped))
    }

    @Test func takeoverDuringTheWalkStopsIt() {
        let tree = Self.shotcut()
        let latch = TakeoverLatch(available: true)
        latch.arm()
        tree.onRead = { n in if n == 40 { latch.move(dx: 19, dy: 0) } }
        let facts = Self.prove(tree, stop: { latch.abort != nil ? "takeover" : nil })
        #expect(facts.gap == "takeover" && !Self.inert(facts))
        #expect(tree.log.count == 41)
    }

    // MARK: - Live decoding: every AX error kind and wrong CF type on every read

    static let failing: [AXError] = [.cannotComplete, .failure, .invalidUIElement, .illegalArgument, .notImplemented,
                                     .apiDisabled, .invalidUIElementObserver]

    static func isFailed<V>(_ read: ProofRead<V>) -> Bool { if case .failed = read { return true }; return false }
    static func isAbsent<V>(_ read: ProofRead<V>) -> Bool { if case .absent = read { return true }; return false }

    static func axError(_ error: AXError) -> CFTypeRef {
        var e = error
        return AXValueCreate(.axError, &e)!
    }

    static func layoutValues(role: CFTypeRef = "AXStaticText" as CFString, subrole: CFTypeRef? = nil,
                             position: CFTypeRef? = nil, size: CFTypeRef? = nil, hidden: CFTypeRef? = nil) -> CFArray {
        var p = CGPoint(x: 357, y: 558), s = CGSize(width: 84, height: 32)
        let values: [CFTypeRef] = [role, subrole ?? axError(.noValue), position ?? AXValueCreate(.cgPoint, &p)!,
                                   size ?? AXValueCreate(.cgSize, &s)!, hidden ?? axError(.attributeUnsupported)]
        return values as CFArray
    }

    @Test func liveDecodersFailClosed() {
        let element = AXUIElementCreateApplication(getpid())
        typealias L = LiveDropTextTree
        for error in Self.failing {
            #expect(Self.isFailed(L.layout(error, Self.layoutValues())), "\(error.rawValue)")
            #expect(Self.isFailed(L.actions(error, ["AXRaise"] as CFArray)))
            #expect(Self.isFailed(L.bool(error, kCFBooleanFalse)))
            #expect(Self.isFailed(L.linked(error, nil)))
            #expect(Self.isFailed(L.settable(error, false)))
            #expect(Self.isFailed(L.element(error, element)))
            #expect(Self.isFailed(L.elements(error, [element] as CFArray)))
            // One attribute of the batched read failing: role, subrole, position, size or hidden.
            #expect(Self.isFailed(L.layout(.success, Self.layoutValues(role: Self.axError(error)))))
            #expect(Self.isFailed(L.layout(.success, Self.layoutValues(subrole: Self.axError(error)))))
            #expect(Self.isFailed(L.layout(.success, Self.layoutValues(position: Self.axError(error)))))
            #expect(Self.isFailed(L.layout(.success, Self.layoutValues(size: Self.axError(error)))))
            #expect(Self.isFailed(L.layout(.success, Self.layoutValues(hidden: Self.axError(error)))))
        }
        for absent in [AXError.attributeUnsupported, .noValue] {
            #expect(Self.isAbsent(L.actions(absent, nil)) && Self.isAbsent(L.bool(absent, nil)))
            #expect(Self.isAbsent(L.linked(absent, nil)) && Self.isAbsent(L.settable(absent, false)))
            #expect(Self.isAbsent(L.element(absent, nil)) && Self.isAbsent(L.elements(absent, nil)))
            // A batched read as a whole is never "unsupported".
            #expect(Self.isFailed(L.layout(absent, Self.layoutValues())))
            // A missing position or size: frameless, not failed.
            if case .value(let layout) = L.layout(.success, Self.layoutValues(position: Self.axError(absent))) {
                #expect(layout.frame == nil && layout.role == "AXStaticText" && !layout.hidden)
            } else {
                Issue.record("frameless read failed")
            }
        }
        // Wrong CF types.
        let number = 7 as CFNumber
        #expect(Self.isFailed(L.actions(.success, ["AXRaise", number] as CFArray)))
        #expect(Self.isFailed(L.bool(.success, "yes" as CFString)))
        #expect(Self.isFailed(L.element(.success, "parent" as CFString)))
        #expect(Self.isFailed(L.elements(.success, "children" as CFString)))
        #expect(Self.isFailed(L.elements(.success, [element, "child" as CFString] as CFArray)))
        #expect(Self.isFailed(L.layout(.success, Self.layoutValues(role: number))))
        #expect(Self.isFailed(L.layout(.success, Self.layoutValues(role: "" as CFString))))
        #expect(Self.isFailed(L.layout(.success, Self.layoutValues(role: Self.axError(.noValue)))))
        #expect(Self.isFailed(L.layout(.success, Self.layoutValues(subrole: number))))
        #expect(Self.isFailed(L.layout(.success, Self.layoutValues(position: "here" as CFString))))
        #expect(Self.isFailed(L.layout(.success, Self.layoutValues(size: number))))
        #expect(Self.isFailed(L.layout(.success, Self.layoutValues(hidden: "no" as CFString))))
        #expect(Self.isFailed(L.layout(.success, ["AXStaticText" as CFString] as CFArray)))
        #expect(Self.isFailed(L.layout(.success, nil)))
        // What the real tooltip answers decodes as before.
        if case .value(let layout) = L.layout(.success, Self.layoutValues()) {
            #expect(layout == ProofLayout(role: "AXStaticText", frame: CGRect(x: 357, y: 558, width: 84, height: 32)))
        } else {
            Issue.record("tooltip layout failed")
        }
        if case .value(let actions) = L.actions(.success, ["AXRaise"] as CFArray) { #expect(actions == ["AXRaise"]) }
        if case .value(let hidden) = L.layout(.success, Self.layoutValues(hidden: kCFBooleanTrue)) { #expect(hidden.hidden) }
        if case .value(let linked) = L.linked(.success, "https://example.com" as CFString) { #expect(linked) }
    }

    // MARK: - The actuator's use of the proof

    let grip = CGPoint(x: 374.784, y: 561.5458284371327)
    var step: ExecuteStepPayload {
        ExecuteStepPayload(planID: "p", stepID: "s12", action: .drag, x: grip.x, y: grip.y,
                           toX: Self.end.x, toY: Self.end.y, durationMs: 100, holdMs: 0)
    }

    /// The moved s12 drag with the AX release check stalled, the drop's text facts left to the
    /// probe's proof (`onDropText`).
    func stalledRelease(approved: Bool = false, actBy: TimeInterval? = nil, editable: Bool = false,
                        proof: @escaping @Sendable (Duration) -> DropText?) async -> (ActuationOutcome, [Duration]) {
        let probe = FakeProbe(cursor: grip)
        let poster = RecordingPoster(probe: probe)
        var zone = DropReleaseTests.tooltip()
        zone.text = nil
        zone.editable = editable
        let hit = zone
        probe.simulatedFocus = nil
        probe.onPointRead = { $0 <= 2 ? hit : nil }
        let limits = Mutex<[Duration]>([])
        probe.onDropText = { _, _, limit in
            limits.withLock { $0.append(limit) }
            return proof(limit)
        }
        var press = PressJudgement(judged: hit, approved: approved, pid: hit.pid)
        press.drop = hit
        if let actBy {
            let timing = StepTiming(SystemClock())
            press.timing = timing
            press.actBy = timing.received + actBy
        }
        let target = DragWindow(id: 88, pid: 1, owner: "Shotcut", layer: 0, bounds: Self.window, alpha: 1)
        var config = InputActuator.Config()
        config.glideDuration = 0.008
        config.windowList = { _, _ in [target] }
        config.dropFrame = { _ in Self.window }
        config.frontPID = { 1 }
        let outcome = await InputActuator(poster: poster, probe: probe, config: config).perform(step, press: press)
        return (outcome, limits.withLock { $0 })
    }

    static let provenTooltip = DropReleaseTests.tooltip().text!

    @Test func proofGetsItsOwnBudgetAndIsReleased() async {
        let (outcome, limits) = await stalledRelease { _ in Self.provenTooltip }
        #expect(outcome == .completed(cursor: Self.end))
        #expect(limits == [.milliseconds(Drag.textProofMs)])
        // Capped by what the drag can spare before its deadline.
        let spare = 0.2 + Double(Drag.requiredMs(hold: 0, duration: 100)) / 1000
        let (capped, cappedLimits) = await stalledRelease(actBy: spare) { _ in Self.provenTooltip }
        #expect(capped == .completed(cursor: Self.end))
        #expect(cappedLimits.count == 1 && cappedLimits[0] <= .milliseconds(200) && cappedLimits[0] > .milliseconds(150))
    }

    @Test func incompleteProofIsRefused() async {
        var incomplete = Self.provenTooltip
        incomplete.gap = "children:ax-25204"
        let facts = incomplete
        let (outcome, _) = await stalledRelease { _ in facts }
        #expect(outcome == .aborted(.dropRefused))
    }

    /// Nit 1: no proof when it cannot change the verdict.
    @Test func proofSkippedWhenItCannotMatter() async {
        let (approved, approvedLimits) = await stalledRelease(approved: true) { _ in Self.provenTooltip }
        #expect(approved == .completed(cursor: Self.end) && approvedLimits.isEmpty)
        let (editable, editableLimits) = await stalledRelease(editable: true) { _ in Self.provenTooltip }
        #expect(editable == .aborted(.dropRefused) && editableLimits.isEmpty)
        // No time to spare before the drag's deadline: unread, so refused at the fallback.
        let tight = 0.015 + Double(Drag.requiredMs(hold: 0, duration: 100)) / 1000
        let (rushed, rushedLimits) = await stalledRelease(actBy: tight) { _ in Self.provenTooltip }
        #expect(rushedLimits.isEmpty)
        // Refused at the fallback, or cancelled before the press if the glide used up the margin.
        #expect(rushed == .aborted(.dropRefused) || rushed == .aborted(.cancelled))
    }

    /// Gemini r26 should-fix 1: a takeover during the proof stops the drag before its drop frame
    /// and window list are read.
    @Test func takeoverDuringTheProofStopsBeforeMoreReads() async {
        let probe = FakeProbe(cursor: grip)
        let poster = RecordingPoster(probe: probe)
        var zone = DropReleaseTests.tooltip()
        zone.text = nil
        let hit = zone
        probe.simulatedFocus = nil
        probe.onPointRead = { $0 <= 2 ? hit : nil }
        probe.onDropText = { _, _, _ in
            probe.latch.arm()
            probe.latch.move(dx: 19, dy: 0)
            return Self.provenTooltip
        }
        var press = PressJudgement(judged: hit, approved: false, pid: hit.pid)
        press.drop = hit
        let reads = Mutex(0)
        var config = InputActuator.Config()
        config.glideDuration = 0.008
        config.windowList = { _, _ in reads.withLock { $0 += 1 }; return [] }
        config.dropFrame = { _ in reads.withLock { $0 += 1 }; return Self.window }
        config.frontPID = { 1 }
        let outcome = await InputActuator(poster: poster, probe: probe, config: config).perform(step, press: press)
        #expect(outcome != .completed(cursor: Self.end))
        #expect(reads.withLock { $0 } == 0)
        #expect(!poster.events.contains { if case .mouseDown = $0 { return true }; return false })
    }

    /// The proof's budget keeps a margin for the reads after it (Gemini r26 should-fix 1).
    @Test func proofBudgetKeepsAMargin() async {
        let spare = 0.2 + Double(Drag.requiredMs(hold: 0, duration: 100)) / 1000
        let (_, limits) = await stalledRelease(actBy: spare) { _ in Self.provenTooltip }
        #expect(limits.count == 1 && limits[0] <= .milliseconds(200 - Drag.textProofMarginMs))
    }

    @Test func summaryReportsTheProof() {
        var facts = Self.prove(Self.shotcut())
        facts.elapsedMs = 12.34
        let line = facts.summary
        #expect(line.contains("proof_ms=12.3") && line.contains("reads=\(facts.reads!)") && line.contains("gap=nil"))
        #expect(line.contains("settable=false"))
    }
}
