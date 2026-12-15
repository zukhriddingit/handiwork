import ApplicationServices
import Foundation

/// One read for the inert-text proof (`DropTextProof`): a value, known to be absent (the
/// attribute is unsupported or has no value), or failed. A failure makes the facts incomplete,
/// and the drop is then refused (round 26, Gemini r25 block 1).
public enum ProofRead<Value> {
    case value(Value)
    case absent
    case failed(String)
}

/// What one batched read says about a node: its role and subrole, its frame (nil when it has
/// none), and whether it is hidden.
public struct ProofLayout: Sendable, Equatable {
    public var role: String
    public var subrole: String?
    public var frame: CGRect?
    public var hidden: Bool

    public init(role: String, subrole: String? = nil, frame: CGRect?, hidden: Bool = false) {
        self.role = role
        self.subrole = subrole
        self.frame = frame
        self.hidden = hidden
    }
}

/// The accessibility reads the inert-text proof makes, so the walk can be judged without AX.
protocol DropTextTree {
    associatedtype Node
    func same(_ a: Node, _ b: Node) -> Bool
    /// The role alone: the one attribute Qt's hidden-dock cells answer without crashing.
    func role(_ node: Node) -> ProofRead<String>
    func layout(_ node: Node) -> ProofRead<ProofLayout>
    func actions(_ node: Node) -> ProofRead<[String]>
    func focused(_ node: Node) -> ProofRead<Bool>
    /// The node carries an AXURL.
    func linked(_ node: Node) -> ProofRead<Bool>
    /// Its AXValue is settable.
    func settable(_ node: Node) -> ProofRead<Bool>
    func parent(_ node: Node) -> ProofRead<Node>
    func children(_ node: Node) -> ProofRead<[Node]>
}

/// The facts `Drag.inertText` judges static text at a drop by, read so that anything unread is
/// refused. Every read either succeeds, is known absent, or ends the walk with `gap` set. The
/// walk checks, besides the text itself:
/// - every ancestor up to its AXWindow, which must be the window the hit test named;
/// - everything in that window under the point, the text's own children included;
/// - frameless nodes (their role and actions), and zero-size wrappers' children, three levels at
///   most; hidden subtrees are skipped unread.
/// A passive container is inert only with no action but AXRaise, no settable value and no dialog
/// subrole. The first node that is not inert ends the walk with a marker naming it.
///
/// Qt (Shotcut 26.11, Qt 6.8.3) crashes when any attribute but the role of a hidden dock's AXCell
/// is read (`shotcut-crash/FINDINGS.md`). Those docks sit at stale frames above the screen and are
/// not always AXHidden. The walk honours the observation walker's off-screen skip
/// (`AXNodeConversion.skipsSubtree`, with the real screen frames) before reading a node's children
/// or anything but its layout (Gemini r26 block 2). Every ancestor and every node in the window
/// walk has its role read alone first (Gemini r27 should-fix 3): an AXCell ancestor ends the walk
/// as a non-passive ancestor, and an AXCell anywhere in the walk ends it unread (`unproven_cell`),
/// whatever container holds it.
final class DropTextProof<Tree: DropTextTree> {
    static var maxReads: Int { 600 }
    static var maxLevels: Int { 40 }
    static var framelessDepth: Int { 3 }
    static var maxAncestors: Int { 12 }
    /// The actions a passive node may carry.
    static var inertActions: Set<String> { ["AXRaise"] }
    /// Roles whose layout is never read: only their role (Qt's hidden-dock cells).
    static var unprovenRoles: Set<String> { ["AXCell"] }

    private struct Gap: Error {
        let reason: String
    }

    let tree: Tree
    let point: CGPoint
    /// The online displays' frames (`AXInspector.screenFrames`), as the observation walker skips by.
    let screens: [CGRect]
    /// Why the walk must stop before the next read ("takeover", "budget"), or nil.
    let stop: () -> String?
    private(set) var reads = 0

    init(tree: Tree, point: CGPoint, screens: [CGRect] = [.infinite], stop: @escaping () -> String?) {
        self.tree = tree
        self.point = point
        self.screens = screens
        self.stop = stop
    }

    func run(text: Tree.Node, ownWindow: Tree.Node?) -> DropText {
        var facts = DropText()
        do {
            try walk(text, ownWindow: ownWindow, into: &facts)
        } catch let gap as Gap {
            facts.gap = gap.reason
        } catch {
            facts.gap = "error"
        }
        facts.reads = reads
        return facts
    }

    private func read<V>(_ what: String, _ body: () -> ProofRead<V>) throws -> V? {
        if let why = stop() { throw Gap(reason: why) }
        guard reads < Self.maxReads else { throw Gap(reason: "read_limit") }
        reads += 1
        switch body() {
        case .value(let value): return value
        case .absent: return nil
        case .failed(let why): throw Gap(reason: "\(what):\(why)")
        }
    }

    private func layout(_ node: Tree.Node) throws -> ProofLayout {
        guard let layout = try read("layout", { tree.layout(node) }) else { throw Gap(reason: "layout:absent") }
        if let frame = layout.frame, ![frame.minX, frame.minY, frame.width, frame.height].allSatisfy(\.isFinite) {
            throw Gap(reason: "layout:type")  // a NaN or infinite frame is no frame (Gemini r26)
        }
        return layout
    }

    static func dialogLike(_ subrole: String?) -> Bool {
        let kind = (subrole ?? "").lowercased()
        return ["dialog", "alert", "sheet"].contains { kind.contains($0) }
    }

    /// Nil when the node is inert, else what names it in the facts ("AXGroup[AXPress]").
    private func marker(_ node: Tree.Node, _ layout: ProofLayout) throws -> String? {
        let role = layout.role
        guard Drag.passiveRoles.contains(role) else { return role }
        if Self.dialogLike(layout.subrole) { return "\(role)[\(layout.subrole ?? "")]" }
        let actions = try read("actions", { tree.actions(node) }) ?? []
        let acting = actions.filter { !Self.inertActions.contains($0) }
        if !acting.isEmpty { return "\(role)[\(acting.joined(separator: ","))]" }
        if try read("settable", { tree.settable(node) }) == true { return "\(role)[settable]" }
        return nil
    }

    private func walk(_ text: Tree.Node, ownWindow: Tree.Node?, into facts: inout DropText) throws {
        guard let ownWindow else { throw Gap(reason: "no_own_window") }
        let own = try layout(text)
        if own.hidden { throw Gap(reason: "text_hidden") }
        // The hit test's static text, still static text now (Gemini r26 should-fix 1).
        guard own.role == "AXStaticText" else { throw Gap(reason: "text_role") }
        facts.subrole = own.subrole
        facts.frame = own.frame
        facts.actions = try read("actions", { tree.actions(text) }) ?? []
        facts.focused = try read("focused", { tree.focused(text) })
        facts.linked = try read("url", { tree.linked(text) }) ?? false
        facts.settable = try read("settable", { tree.settable(text) }) ?? false
        // Already not inert: nothing more to read.
        guard (facts.subrole ?? "").isEmpty, !facts.linked, facts.focused == false, facts.settable == false,
              Set(facts.actions ?? []).isSubset(of: Self.inertActions) else { return }

        var chain: [String] = []
        var lineage: [Tree.Node] = []
        var window: Tree.Node?
        var node = try read("parent", { tree.parent(text) })
        while let current = node {
            guard chain.count < Self.maxAncestors else { throw Gap(reason: "no_window") }
            // The role alone first: a cell may be a dock's tabbed away since the hit test (Gemini
            // r27 should-fix 3). A cell is never passive, so it ends the walk as its layout would.
            if let role = try read("role", { tree.role(current) }), Self.unprovenRoles.contains(role) {
                facts.ancestors = chain + [role]
                return
            }
            let above = try layout(current)
            // Text under a hidden ancestor is not what is shown at the point.
            if above.hidden { throw Gap(reason: "ancestor_hidden") }
            lineage.append(current)
            if above.role == "AXWindow" {
                chain.append(above.role)
                window = current
                break
            }
            if let mark = try marker(current, above) {
                facts.ancestors = chain + [mark]
                return
            }
            chain.append(above.role)
            node = try read("parent", { tree.parent(current) })
        }
        guard let window else { throw Gap(reason: "no_window") }
        // The window the hit test named (the release baseline's window), not another one.
        guard tree.same(window, ownWindow) else { throw Gap(reason: "window_mismatch") }
        facts.ancestors = chain

        var beneath: [String] = []
        // The text's own subtree is walked from the text, whether or not its frame holds the point.
        var level: [(node: Tree.Node, frameless: Int)] = [(window, 0), (text, 0)]
        var levels = 0
        while !level.isEmpty {
            guard levels < Self.maxLevels else { throw Gap(reason: "level_limit") }
            levels += 1
            var next: [(node: Tree.Node, frameless: Int)] = []
            func descend(_ child: Tree.Node, _ depth: Int) throws {
                if depth <= Self.framelessDepth {
                    next.append((child, depth))
                } else if !(try read("children", { tree.children(child) }) ?? []).isEmpty {
                    throw Gap(reason: "frameless_depth")
                }
            }
            for (element, frameless) in level {
                for child in try read("children", { tree.children(element) }) ?? [] {
                    if tree.same(child, text) { continue }
                    // The role alone before anything else, under any container (Gemini r27
                    // should-fix 3): a cell here may be a hidden dock's. Its frame stays unread, so it
                    // may be at the point, and the drop is refused.
                    if let role = try read("role", { tree.role(child) }), Self.unprovenRoles.contains(role) {
                        throw Gap(reason: "unproven_cell")
                    }
                    let box = try layout(child)
                    // Nothing in a hidden or wholly off-screen subtree is shown at the point: neither
                    // its children nor any other attribute are read (the observation walker's skip).
                    if AXNodeConversion.skipsSubtree(frame: box.frame, hidden: box.hidden, screens: screens) { continue }
                    let known = lineage.contains { tree.same($0, child) }
                    guard let frame = box.frame else {
                        // No frame: it may be anywhere, the point included.
                        if !known, let mark = try marker(child, box) {
                            facts.beneath = beneath + [mark]
                            return
                        }
                        try descend(child, frameless + 1)
                        continue
                    }
                    if frame.width <= 0 || frame.height <= 0 {
                        // Cannot be hit itself; its children can.
                        try descend(child, frameless + 1)
                        continue
                    }
                    guard frame.contains(point) else { continue }
                    if !known {
                        if let mark = try marker(child, box) {
                            facts.beneath = beneath + [mark]
                            return
                        }
                        beneath.append(box.role)
                    }
                    next.append((child, 0))
                }
            }
            level = next
        }
        facts.beneath = beneath
    }
}

/// The proof's reads on live accessibility elements, each with a messaging timeout inside the
/// proof's own deadline.
struct LiveDropTextTree: DropTextTree {
    let deadline: ContinuousClock.Instant

    func same(_ a: AXUIElement, _ b: AXUIElement) -> Bool { CFEqual(a, b) }

    func role(_ node: AXUIElement) -> ProofRead<String> {
        guard prepare(node) else { return .failed("budget") }
        var value: CFTypeRef?
        let status = AXUIElementCopyAttributeValue(node, kAXRoleAttribute as CFString, &value)
        return Self.string(status, value)
    }

    private func prepare(_ element: AXUIElement) -> Bool {
        let remaining = (deadline - .now).components
        let seconds = Float(remaining.seconds) + Float(remaining.attoseconds) / 1e18
        guard seconds > 0 else { return false }
        AXUIElementSetMessagingTimeout(element, min(seconds, 0.15))
        return true
    }

    static let layoutAttributes = [kAXRoleAttribute, kAXSubroleAttribute, kAXPositionAttribute, kAXSizeAttribute,
                                   kAXHiddenAttribute]

    func layout(_ node: AXUIElement) -> ProofRead<ProofLayout> {
        guard prepare(node) else { return .failed("budget") }
        var raw: CFArray?
        let status = AXUIElementCopyMultipleAttributeValues(node, Self.layoutAttributes as CFArray, [], &raw)
        return Self.layout(status, raw)
    }

    func actions(_ node: AXUIElement) -> ProofRead<[String]> {
        guard prepare(node) else { return .failed("budget") }
        var names: CFArray?
        let status = AXUIElementCopyActionNames(node, &names)
        return Self.actions(status, names)
    }

    func focused(_ node: AXUIElement) -> ProofRead<Bool> {
        guard prepare(node) else { return .failed("budget") }
        var value: CFTypeRef?
        let status = AXUIElementCopyAttributeValue(node, kAXFocusedAttribute as CFString, &value)
        return Self.bool(status, value)
    }

    func linked(_ node: AXUIElement) -> ProofRead<Bool> {
        guard prepare(node) else { return .failed("budget") }
        var value: CFTypeRef?
        let status = AXUIElementCopyAttributeValue(node, kAXURLAttribute as CFString, &value)
        return Self.linked(status, value)
    }

    func settable(_ node: AXUIElement) -> ProofRead<Bool> {
        guard prepare(node) else { return .failed("budget") }
        var settable: DarwinBoolean = false
        let status = AXUIElementIsAttributeSettable(node, kAXValueAttribute as CFString, &settable)
        return Self.settable(status, settable.boolValue)
    }

    func parent(_ node: AXUIElement) -> ProofRead<AXUIElement> {
        guard prepare(node) else { return .failed("budget") }
        var value: CFTypeRef?
        let status = AXUIElementCopyAttributeValue(node, kAXParentAttribute as CFString, &value)
        return Self.element(status, value)
    }

    func children(_ node: AXUIElement) -> ProofRead<[AXUIElement]> {
        guard prepare(node) else { return .failed("budget") }
        var value: CFTypeRef?
        let status = AXUIElementCopyAttributeValue(node, kAXChildrenAttribute as CFString, &value)
        return Self.elements(status, value)
    }

    // MARK: - Decoding (pure, so every error kind and CF type can be tested)

    /// Success decodes; unsupported or no value is absent; any other error fails.
    static func known<V>(_ status: AXError, _ decode: () -> ProofRead<V>) -> ProofRead<V> {
        switch status {
        case .success: return decode()
        case .attributeUnsupported, .noValue: return .absent
        default: return .failed("ax\(status.rawValue)")
        }
    }

    /// One value of a batched read: an AXValue of type axError stands for that attribute's error.
    static func entry(_ value: CFTypeRef) -> (status: AXError, value: CFTypeRef?) {
        if CFGetTypeID(value) == AXValueGetTypeID(), AXValueGetType(value as! AXValue) == .axError {
            var error = AXError.failure
            guard AXValueGetValue(value as! AXValue, .axError, &error) else { return (.failure, nil) }
            return (error, nil)
        }
        return (.success, value)
    }

    static func layout(_ status: AXError, _ raw: CFArray?) -> ProofRead<ProofLayout> {
        guard status == .success else { return .failed("ax\(status.rawValue)") }
        guard let raw else { return .failed("type") }
        let values = raw as [CFTypeRef]
        guard values.count == layoutAttributes.count else { return .failed("type") }
        let entries = values.map(entry)
        func string(_ i: Int) -> ProofRead<String> {
            known(entries[i].status) {
                guard let value = entries[i].value else { return .absent }
                return AXValueText.string(value).map(ProofRead.value) ?? .failed("type")
            }
        }
        guard case .value(let role) = string(0), !role.isEmpty else {
            if case .failed(let why) = string(0) { return .failed(why) }
            return .failed("role")
        }
        let subrole: String?
        switch string(1) {
        case .value(let value): subrole = value.isEmpty ? nil : value
        case .absent: subrole = nil
        case .failed(let why): return .failed(why)
        }
        let origin = known(entries[2].status) { () -> ProofRead<CGPoint> in
            guard let value = entries[2].value else { return .absent }
            return AXValueText.point(value).map(ProofRead.value) ?? .failed("type")
        }
        let size = known(entries[3].status) { () -> ProofRead<CGSize> in
            guard let value = entries[3].value else { return .absent }
            return AXValueText.size(value).map(ProofRead.value) ?? .failed("type")
        }
        let hidden = known(entries[4].status) { () -> ProofRead<Bool> in
            guard let value = entries[4].value else { return .absent }
            return AXValueText.bool(value).map(ProofRead.value) ?? .failed("type")
        }
        var frame: CGRect?
        switch (origin, size) {
        case (.failed(let why), _), (_, .failed(let why)): return .failed(why)
        case let (.value(p), .value(s)):
            // A NaN or infinite coordinate fails closed rather than missing the point (Gemini r26).
            guard [p.x, p.y, s.width, s.height].allSatisfy(\.isFinite) else { return .failed("type") }
            frame = CGRect(origin: p, size: s)
        default: frame = nil  // frameless
        }
        switch hidden {
        case .failed(let why): return .failed(why)
        case .value(let flag): return .value(ProofLayout(role: role, subrole: subrole, frame: frame, hidden: flag))
        case .absent: return .value(ProofLayout(role: role, subrole: subrole, frame: frame, hidden: false))
        }
    }

    static func actions(_ status: AXError, _ names: CFArray?) -> ProofRead<[String]> {
        known(status) {
            guard let names else { return .value([]) }
            var out: [String] = []
            for name in names as [CFTypeRef] {
                guard CFGetTypeID(name) == CFStringGetTypeID() else { return .failed("type") }
                out.append((name as! CFString) as String)
            }
            return .value(out)
        }
    }

    static func string(_ status: AXError, _ value: CFTypeRef?) -> ProofRead<String> {
        known(status) {
            guard let value else { return .absent }
            return AXValueText.string(value).map(ProofRead.value) ?? .failed("type")
        }
    }

    static func bool(_ status: AXError, _ value: CFTypeRef?) -> ProofRead<Bool> {
        known(status) {
            guard let value else { return .absent }
            return AXValueText.bool(value).map(ProofRead.value) ?? .failed("type")
        }
    }

    static func linked(_ status: AXError, _ value: CFTypeRef?) -> ProofRead<Bool> {
        known(status) { .value(value != nil) }
    }

    static func settable(_ status: AXError, _ settable: Bool) -> ProofRead<Bool> {
        known(status) { .value(settable) }
    }

    static func element(_ status: AXError, _ value: CFTypeRef?) -> ProofRead<AXUIElement> {
        known(status) {
            guard let value else { return .absent }
            guard CFGetTypeID(value) == AXUIElementGetTypeID() else { return .failed("type") }
            return .value(value as! AXUIElement)
        }
    }

    static func elements(_ status: AXError, _ value: CFTypeRef?) -> ProofRead<[AXUIElement]> {
        known(status) {
            guard let value else { return .value([]) }
            guard CFGetTypeID(value) == CFArrayGetTypeID(), let list = value as? [CFTypeRef] else { return .failed("type") }
            var out: [AXUIElement] = []
            for item in list {
                guard CFGetTypeID(item) == AXUIElementGetTypeID() else { return .failed("type") }
                out.append(item as! AXUIElement)
            }
            return .value(out)
        }
    }
}
