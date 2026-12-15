import ApplicationServices
import Foundation

/// WindowServer returns front to back. Never collect window titles.
struct DragWindow: Sendable, Equatable, CustomStringConvertible {
    let id: UInt32
    let pid: pid_t
    let owner: String
    let layer: Int
    let bounds: CGRect
    let alpha: Double
    var server = false

    var description: String {
        "(id=\(id),owner=\(owner.debugDescription),pid=\(pid),layer=\(layer),bounds=\(bounds),alpha=\(alpha))"
    }

    var visible: Bool {
        pid != ProcessInfo.processInfo.processIdentifier && alpha > 0 && bounds.size.width > 1 && bounds.size.height > 1
            && !pointer
    }

    /// The system mouse pointer: WindowServer's own window at the cursor level. It sits at the
    /// drop point during every drag and is never a drop target (attempt 16).
    var pointer: Bool { server && layer == Self.cursor }

    static let dragging = Int(CGWindowLevelForKey(.draggingWindow))
    static let cursor = Int(CGWindowLevelForKey(.cursorWindow))

    static func snapshot(at point: CGPoint, dropPID: pid_t) -> [Self] {
        guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements],
                                                    kCGNullWindowID) as? [[String: Any]] else { return [] }
        return parse(list, at: point, dropPID: dropPID)
    }

    static func parse(_ list: [[String: Any]], at point: CGPoint, dropPID: pid_t) -> [Self] {
        var windows: [Self] = []
        for item in list {
            let alpha = item[kCGWindowAlpha as String] as? Double ?? 1
            let ownerPID = item[kCGWindowOwnerPID as String] as? pid_t
            if alpha <= 0 || ownerPID == ProcessInfo.processInfo.processIdentifier { continue }
            guard let dict = item[kCGWindowBounds as String] as? [String: Any],
                  let bounds = CGRect(dictionaryRepresentation: dict as CFDictionary),
                  bounds.minX.isFinite, bounds.minY.isFinite, bounds.maxX.isFinite, bounds.maxY.isFinite
            else { return [] } // Unknown extent could cover the drop.
            if bounds.width <= 1 || bounds.height <= 1 { continue }
            guard let id = item[kCGWindowNumber as String] as? UInt32, let pid = ownerPID,
                  let layer = item[kCGWindowLayer as String] as? Int else {
                if ownerPID == nil || ownerPID == dropPID || bounds.contains(point) { return [] }
                continue
            }
            // An owner display name alone can be spoofed. Resolve the system
            // process by executable path, independent of localized owner names.
            var server = false
            if layer == dragging || layer == cursor {
                var path = [CChar](repeating: 0, count: 4096)
                let length = proc_pidpath(pid, &path, UInt32(path.count))
                if length > 0 {
                    let executable = String(decoding: path.prefix(Int(length)).map { UInt8(bitPattern: $0) }, as: UTF8.self)
                    server = executable == "/System/Library/PrivateFrameworks/SkyLight.framework/Versions/A/Resources/WindowServer"
                        || executable == "/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer"
                }
            }
            windows.append(Self(id: id, pid: pid, owner: item[kCGWindowOwnerName as String] as? String ?? "",
                                layer: layer, bounds: bounds, alpha: alpha, server: server))
        }
        return windows
    }
}

/// What the release fallback judges static text at a drop by (`Drag.inertText`), read before the
/// press while AX still answers (`PhysicalInputProbe.dropText`, `DropTextProof`). Each fact is nil
/// when unread; `gap` says why the walk could not finish, and then nothing here is trusted.
public struct DropText: Sendable, Equatable {
    public var actions: [String]?
    public var focused: Bool?
    public var subrole: String?
    /// It carries an AXURL: the text of a link.
    public var linked = false
    /// Its AXValue is settable (editable text). Nil when unread.
    public var settable: Bool?
    /// The roles above it, nearest first, up to and including its window. Nil when the walk did not
    /// reach a window. A container that could act is listed with what makes it so ("AXGroup[AXPress]").
    public var ancestors: [String]?
    /// The roles of everything else in its window whose frame holds the point (what a release there
    /// may reach through the text), its own children included. Nil when that walk did not finish.
    public var beneath: [String]?
    /// Its own frame, as AX reports it.
    public var frame: CGRect?
    /// Why the facts are incomplete (a read failed, the budget ran out, a takeover), or nil.
    public var gap: String?
    /// How long the walk took and how many reads it made (for the release log line).
    public var elapsedMs: Double?
    public var reads: Int?

    public init(actions: [String]? = nil, focused: Bool? = nil, subrole: String? = nil, linked: Bool = false,
                settable: Bool? = nil, ancestors: [String]? = nil, beneath: [String]? = nil, frame: CGRect? = nil,
                gap: String? = nil) {
        self.actions = actions
        self.focused = focused
        self.subrole = subrole
        self.linked = linked
        self.settable = settable
        self.ancestors = ancestors
        self.beneath = beneath
        self.frame = frame
        self.gap = gap
    }

    var summary: String {
        func list(_ roles: [String]?) -> String { roles.map { "[\($0.joined(separator: ","))]" } ?? "nil" }
        let box = frame.map { "(\(Int($0.minX)),\(Int($0.minY)),\(Int($0.width)),\(Int($0.height)))" } ?? "nil"
        let ms = elapsedMs.map { String(format: "%.1f", $0) } ?? "nil"
        return "text(actions=\(list(actions)) focused=\(focused.map(String.init) ?? "nil") subrole=\(subrole ?? "nil") "
            + "linked=\(linked) settable=\(settable.map(String.init) ?? "nil") ancestors=\(list(ancestors)) "
            + "beneath=\(list(beneath)) frame=\(box) proof_ms=\(ms) reads=\(reads.map(String.init) ?? "nil") "
            + "gap=\(gap ?? "nil"))"
    }
}

extension InputFocus {
    var dragRoles: String {
        "drop_role=\(role) judged_role=\(judgedRole ?? "nil")" + (text.map { " \($0.summary)" } ?? "")
    }
}

struct DragBaseline: Sendable {
    let before: [DragWindow]
    let expected: DragWindow?
    let ownIDs: Set<UInt32>
    /// Windows already above the expected window at the drop point when the button went down,
    /// such as the Dock's transparent full-screen window (attempt 17). The pre-press AX hit test
    /// resolved to the expected window, so none of them was covering the point then. Each must be
    /// unchanged at release.
    let overlays: [DragWindow]

    init(drop: InputFocus, point: CGPoint, frame: CGRect?, windows: [DragWindow]) {
        before = windows
        let visible = windows.filter(\.visible)
        let own = visible.filter { $0.pid == drop.pid }
        ownIDs = Set(own.map(\.id))
        guard let frame else { expected = nil; overlays = []; return }
        let matches = own.filter { win in
            let b = win.bounds
            return abs(b.minX - frame.minX) <= 2 && abs(b.minY - frame.minY) <= 2
                && abs(b.maxX - frame.maxX) <= 2 && abs(b.maxY - frame.maxY) <= 2
        }
        let covering = visible.filter { $0.bounds.contains(point) }
        guard matches.count == 1, let match = matches.first,
              let index = covering.firstIndex(of: match) else { expected = nil; overlays = []; return }
        // Another window of the drop app above it at the point is ambiguous: no fallback.
        let above = Array(covering[..<index])
        guard !above.contains(where: { $0.pid == drop.pid }) else { expected = nil; overlays = []; return }
        expected = match
        overlays = above
    }

    static func delta(_ before: [DragWindow], _ after: [DragWindow])
        -> (removed: [DragWindow], added: [DragWindow], reordered: Bool) {
        let old = Dictionary(before.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        let new = Dictionary(after.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        let common = Set(old.keys).intersection(new.keys)
        return (before.filter { new[$0.id] != $0 }, after.filter { old[$0.id] != $0 },
                before.map(\.id).filter(common.contains) != after.map(\.id).filter(common.contains))
    }

    /// A window that came since the press, as the release check below judges one: a new window of
    /// the drop app ("new_panel") or another process's window newly at the point ("new_cover"),
    /// including one that was already open elsewhere and moved or was raised over it (Gemini r26).
    /// The drag image (new at the dragging level, the drop app's or WindowServer's) is neither.
    func freshChange(_ after: [DragWindow], at point: CGPoint, pid: pid_t) -> String? {
        for win in after where win.visible {
            let own = win.pid == pid
            let fresh = own ? !ownIDs.contains(win.id) : !before.contains {
                $0.visible && $0.id == win.id && $0.pid == win.pid && $0.bounds.contains(point) == win.bounds.contains(point)
            }
            guard fresh else { continue }
            if (own || win.server) && win.layer == DragWindow.dragging { continue }
            if own { return "new_panel" }
            if win.bounds.contains(point) { return "new_cover" }
        }
        return nil
    }

    /// Why the release may not land, or nil. What could not be verified, with nothing changed at the
    /// drop, is `.dropRefused` (a refusal of the step); another app in front, or a window that came,
    /// went or changed at the drop, is `.focusChanged`, as before (hw-weekly-26).
    func refusal(_ after: [DragWindow], at point: CGPoint, drop: InputFocus, approved: Bool, front: pid_t?) -> AbortReason? {
        #if HANDIWORK_BENCHMARK
        let delta = Self.delta(before, after)
        HandiworkLog.info("drag window delta removed=\(delta.removed) added=\(delta.added) reordered=\(delta.reordered)")
        #endif
        func refuse(_ reason: String, _ abort: AbortReason = .focusChanged) -> AbortReason {
            HandiworkLog.info("drag release verdict=ws_refused(reason=\(reason)) \(drop.dragRoles)")
            return abort
        }
        // Another app in front is a change, whatever could be verified (Gemini r25 should-fix 2): it
        // is judged before what the baseline or the window list cannot vouch for.
        if let front, front != drop.pid { return refuse("app_changed") }
        guard let expected else {
            // No unique window to verify against, but a window that came at the drop is still a
            // change, never a recoverable refusal.
            if !before.isEmpty, !after.isEmpty, let change = freshChange(after, at: point, pid: drop.pid) {
                return refuse(change)
            }
            return refuse("no_unique_baseline", .dropRefused)
        }
        guard !after.isEmpty else { return refuse("window_list_unavailable", .dropRefused) }
        guard front == drop.pid else { return refuse("app_changed") }
        let passive = Drag.passiveRoles
        let inert = Drag.inertText(drop, at: point, window: expected.bounds)
        let verifiable = approved || (!drop.inWebArea
            && (passive.contains(drop.role)
                && [drop.judgedRole, drop.controlRole].compactMap({ $0 }).allSatisfy(passive.contains) || inert)
            && Drag.dropRefusal(drop, expected: nil, approved: false) == nil)

        var ignored: [DragWindow] = []
        var top: DragWindow?
        var passed: [DragWindow] = []
        for win in after where win.visible {
            let own = win.pid == expected.pid
            let fresh = own ? !ownIDs.contains(win.id) : !before.contains { $0.visible && $0.id == win.id && $0.pid == win.pid }
            if fresh && own && win.layer != DragWindow.dragging { return refuse("new_panel") }
            // The drag image: new during the drag and exactly at the dragging level, owned by the
            // drop app or by WindowServer. Qt draws it as a full-screen window (attempt 17), so
            // its size says nothing. No other layer gets this exception.
            if fresh && (own || win.server) && win.layer == DragWindow.dragging {
                ignored.append(win)
                continue
            }
            guard win.bounds.contains(point) else { continue }
            // A new window at the point is refused even below the target.
            if fresh { return refuse("new_cover") }
            if top != nil { continue }
            if win.id == expected.id && win.pid == expected.pid { top = win; continue }
            passed.append(win)
        }
        guard let top, top.bounds == expected.bounds, top.layer == expected.layer else {
            return refuse("window_changed")
        }
        // Everything above the target now was above it, unchanged, when the button went down.
        guard passed == overlays else { return refuse("overlay_changed") }
        // Judged after the windows: a window that came or changed at the drop is reported as such.
        guard verifiable else { return refuse("dynamic_risk", .dropRefused) }
        let kind = inert && !passive.contains(drop.role) ? ",inert_text" : ""
        HandiworkLog.info("drag release verdict=ws_fallback_safe(win=\(expected.id)\(kind),ignored=\(ignored)) \(drop.dragRoles)")
        return nil
    }
}
