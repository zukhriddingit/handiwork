import CoreGraphics
import ApplicationServices
import Foundation
import Synchronization

/// A synthetic input event, described independently of CGEvent so the actuator's logic can be tested
/// without posting anything.
public enum SyntheticEvent: Sendable, Equatable {
    public enum Button: Sendable, Equatable { case left, right }

    case mouseMove(CGPoint)
    case leftDragged(CGPoint, flags: CGEventFlags)
    /// `flags` are the modifiers held for this click (a recorded Shift-click); empty for a plain one.
    case mouseDown(Button, CGPoint, clickState: Int, flags: CGEventFlags = [])
    case mouseUp(Button, CGPoint, clickState: Int, flags: CGEventFlags = [])
    /// A key press. `unicode` replaces the key's text (used for typing arbitrary text).
    case key(code: CGKeyCode, down: Bool, flags: CGEventFlags, unicode: String?)
    /// Pixel scroll. Positive `dy` scrolls the content down (towards the end of the document).
    case scroll(dx: Int32, dy: Int32, at: CGPoint)

    public static func == (a: SyntheticEvent, b: SyntheticEvent) -> Bool {
        switch (a, b) {
        case (.leftDragged(let p, let f), .leftDragged(let q, let g)): return p == q && f == g
        case (.mouseMove(let p), .mouseMove(let q)): return p == q
        case (.mouseDown(let b1, let p, let c1, let f1), .mouseDown(let b2, let q, let c2, let f2)),
             (.mouseUp(let b1, let p, let c1, let f1), .mouseUp(let b2, let q, let c2, let f2)):
            return b1 == b2 && p == q && c1 == c2 && f1.rawValue == f2.rawValue
        case (.key(let c1, let d1, let f1, let u1), .key(let c2, let d2, let f2, let u2)):
            return c1 == c2 && d1 == d2 && f1.rawValue == f2.rawValue && u1 == u2
        case (.scroll(let x1, let y1, let p), .scroll(let x2, let y2, let q)): return x1 == x2 && y1 == y2 && p == q
        default: return false
        }
    }
}

/// Posts synthetic events. The real implementation is `CGEventPoster`.
public protocol EventPosting: Sendable {
    /// Returns false when the event could not be created or posted.
    func post(_ event: SyntheticEvent) -> Bool
}

public enum ReleaseCheck: Sendable {
    case safe, refused(AbortReason), unknown
}

/// Reads the physical state the kill switch watches.
public protocol PhysicalInputProbe: Sendable {
    var latch: TakeoverLatch { get }
    func focus(at point: CGPoint?) -> InputFocus?
    /// The same, with the walk to what is at a point in a web page cut short at `limit` (a plan's
    /// preview judges every step's point; each is judged again in full before its press).
    func focus(at point: CGPoint?, within limit: Duration) -> InputFocus?
    /// A foreign process at release must remain distinguishable from a stalled hit test.
    func releaseCheck(at point: CGPoint, expected: InputFocus, approved: Bool) -> ReleaseCheck
    /// For static text hit at a drop point, what the release fallback judges it by
    /// (`Drag.inertText`), read before the press while AX still answers, within `limit`. Nil when
    /// unread.
    func dropText(_ drop: InputFocus, at point: CGPoint, within limit: Duration) -> DropText?
    /// The focus with what Return would press there filled in (the default button of its sheet or
    /// window), read only for Return decisions: the walk up the tree costs AX calls.
    func returnTarget(_ focus: InputFocus?) -> InputFocus?
    /// Current cursor position, CoreGraphics global points.
    func cursorLocation() -> CGPoint
    /// True while the hardware Esc key is held.
    func isEscapeDown() -> Bool
    /// Opens the menu-bar title at `point` through accessibility when its title matches the
    /// approved step's label. False for anything else (the caller clicks).
    func pressMenuItem(at point: CGPoint, label: String) -> Bool
    /// The row the element was in still exists (a page may have drawn its list anew).
    func rowStillShown(_ focus: InputFocus) -> Bool
}

extension PhysicalInputProbe {
    public func focus(at point: CGPoint?, within limit: Duration) -> InputFocus? { focus(at: point) }
    public func releaseCheck(at point: CGPoint, expected: InputFocus, approved: Bool) -> ReleaseCheck {
        guard let hit = focus(at: point, within: .milliseconds(Drag.probeMs)) else { return .unknown }
        return Drag.dropRefusal(hit, expected: expected, approved: approved).map(ReleaseCheck.refused) ?? .safe
    }
}

extension PhysicalInputProbe {
    public func dropText(_ drop: InputFocus, at point: CGPoint, within limit: Duration) -> DropText? { nil }
    public func pressMenuItem(at point: CGPoint, label: String) -> Bool { false }
    public func returnTarget(_ focus: InputFocus?) -> InputFocus? { focus }
    public func rowStillShown(_ focus: InputFocus) -> Bool { true }

    /// `focus(at:)` for a click: once more, with more time, when a page was too slow to be read whole.
    /// Without it nothing tells one row from another (a busy Mac: 61 ms, and the wrong invoice opened).
    func wholeFocus(at point: CGPoint) -> InputFocus? {
        let quick = focus(at: point)
        guard quick?.unfinished == true, latch.abort == nil else { return quick }
        return focus(at: point, within: .milliseconds(150)) ?? quick
    }
}

/// Does a menu item's title name the step the user approved? ("New Folder" for "New Folder",
/// "click New Folder", "File > New Folder"), never a different item.
public enum MenuMatch {
    public static func matches(title: String, label: String) -> Bool {
        func words(_ s: String) -> [String] {
            s.lowercased().replacingOccurrences(of: "\u{2026}", with: "...")
                .components(separatedBy: CharacterSet.alphanumerics.inverted).filter { !$0.isEmpty }
        }
        let t = words(title), l = words(label)
        guard !t.isEmpty, t.count <= l.count else { return false }
        if t == l { return true }
        // The title must be the label's last words (the item named after any verb or menu path).
        return Array(l.suffix(t.count)) == t
    }
}

public enum AbortReason: Sendable, Equatable {
    case mouseDrift(CGFloat)
    case escape
    case cancelled
    case focusChanged
    /// What came under a click's point needs Space and the plan has none (`PressJudgement`): reported
    /// as the dispatch check reports it, DESTRUCTIVE_NOT_CONFIRMED, not as the user's abort.
    case consequential
    /// The drag's release could not be proven safe, with nothing changed at the drop and no hand on
    /// the mouse (the WindowServer fallback could not verify the element or window there). The drag
    /// was cancelled. Reported as DROP_REFUSED, a refusal of this step, never as the user's abort
    /// (hw-weekly-26).
    case dropRefused
    /// Another row of a list, or another item of a page, came under a click's point on the way: the
    /// list was sorted. Nothing was pressed. Reported as GESTURE_CHANGED, a refusal of this step: the
    /// core looks for the row again and asks for approval again.
    case targetMoved
}

/// What was judged under a click's point before the glide (`DaemonCore`), judged again just before
/// the press: the glide may wait up to `arrivalWait` for the cursor, and a sheet can come up at the
/// point meanwhile (Codex, round 31: a Replace button).
public struct PressJudgement: Sendable {
    /// The element under the point then; nil when it could not be read.
    public var judged: InputFocus?
    var timing: StepTiming?
    var fastGlide = false
    var drop: InputFocus?
    var actBy: TimeInterval?
    /// The person pressed Space for this plan: a consequential element may be pressed.
    public var approved: Bool
    /// The app the click was grounded in; nil when the click named none.
    public var pid: pid_t?

    public init(judged: InputFocus?, approved: Bool, pid: pid_t?) {
        self.judged = judged
        self.approved = approved
        self.pid = pid
    }

    public static let consequentialRefusal = "a consequential element came under the target"
    public static let movedRefusal = "another row or item came under the target"

    /// Why the element under the point now may not be pressed, or nil.
    public func refusal(_ now: InputFocus?) -> String? {
        if let pid, now?.pid != pid { return "another app is under the target" }
        guard let now else { return nil }
        // The words under the point count too: in a web page the text, not the button, is hit (third
        // Gemini review: a "Delete account" that came under the target during the glide).
        if !approved, DestructiveGate.consequential(label: now.said, text: nil, key: nil)
            || DestructiveGate.replacesSomething(now) {
            return Self.consequentialRefusal
        }
        guard let judged else { return nil }
        if let a = now.ownWindow, let b = judged.ownWindow, !CFEqual(a, b) {
            return "another window came under the target"
        }
        // A page's hit test answers at another depth from one moment to the next (fix49-check-1,
        // Chrome: the "Downloads" item, then a blank group at the same point; 33 clicks refused).
        // There, what came up is held to the app, the window, Space, its row (`movedRow`), and to
        // its words when both answers came from the same depth: a list sorted during the glide put
        // the link INV-10420 under a click approved for INV-1042. The very same element may count
        // down or change its label.
        if judged.inWebArea || now.inWebArea {
            let sameDepth = now.role == judged.role && now.judgedRole == judged.judgedRole
            if sameDepth, !CFEqual(now.field, judged.field), !judged.said.isEmpty, !now.said.isEmpty, judged.said != now.said {
                return Self.movedRefusal
            }
            // From another depth (the page, then the link itself), or in an element the page used
            // again, the same kind of control must share its words: a link's name holds its text's.
            let same = CFEqual(now.field, judged.field)
            let (a, b) = (Self.named(judged.said, counting: same), Self.named(now.said, counting: same))
            let sameKind = (now.judgedRole ?? now.role) == (judged.judgedRole ?? judged.role)
            return sameKind && !a.isEmpty && !b.isEmpty && !a.isSubset(of: b) && !b.isSubset(of: a) ? Self.movedRefusal : nil
        }
        if now.role != judged.role || (!now.name.isEmpty && !judged.name.isEmpty && now.name != judged.name) {
            return "another element came under the target"
        }
        return nil
    }

    /// The words of a name. One element may count (`counting`): a "4" after a "5" is no other name.
    static func named(_ said: String, counting: Bool) -> Set<Substring> {
        Set(said.split(whereSeparator: \.isWhitespace).filter { word in
            !counting || word.contains(where: \.isLetter) || word.filter(\.isNumber).count > 2
        })
    }

    /// Another row of a table or list is under the point now: every row can have the same "Open".
    /// `stillShown` says whether the judged row still exists: when it does, another one is another
    /// row. A page may also draw its list anew, or put new words into the same rows, so then the
    /// words decide. An amount may change in a row that has a name, unless the person approved the
    /// row with Space.
    public func movedRow(_ now: InputFocus?, stillShown: (InputFocus) -> Bool) -> Bool {
        guard let judged, let now else { return false }
        // The page was still too slow to tell: Space approved a row, not a place.
        if approved, judged.unfinished || now.unfinished { return true }
        guard let a = judged.row else { return false }
        // Something that lies over the row now is not what Space approved.
        guard let b = now.row else { return approved && !now.said.isEmpty }
        let same = CFEqual(a, b)
        if !same, stillShown(judged) { return true }
        guard !judged.rowWords.isEmpty, !now.rowWords.isEmpty else {
            // The words cannot tell. What Space approved is then only the very same row.
            return approved && (!same || !judged.rowWords.isEmpty)
        }
        // Under the pointer a mail's date makes room for its buttons.
        let lasting = judged.rowWords.filter {
            let word = RowText.unmarked($0)
            return !Self.passing(word) && !(same && Self.date(word))
        }
        let named = lasting.filter { !Self.amount(RowText.unmarked($0)) && !judged.said.contains(RowText.unmarked($0)) }
        return !(approved || named.isEmpty ? lasting : named).isSubset(of: now.rowWords)
    }

    static func date(_ word: String) -> Bool {
        word.range(of: #"^(\w{3,9}\.? \d{1,2}(, \d{4})?|\d{1,2} \w{3,9}\.?( \d{4})?|\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4})(,? (at )?\d{1,2}:\d{2}(:\d{2})?(\s?[AaPp]\.?[Mm]\.?)?)?$"#,
                   options: .regularExpression) != nil
    }

    /// "$23.80", "190.14", "+0.3%": a price goes up and down in the same row. "#1042" does not.
    static func amount(_ word: String) -> Bool {
        word.range(of: #"^[-+]?([$€£¥]\s?[\d.,]+|[\d,]+\.\d+)\s?%?$"#, options: .regularExpression) != nil
    }

    /// "3 min ago", "10:42" and "45%" say when a row was read, not which row it is (the core's `PASSING`).
    static func passing(_ word: String) -> Bool {
        word.range(of: #"\bago$|^just now$|^(today|yesterday)\b|^\d{1,2}:\d{2}(:\d{2})?(\s?[ap]\.?m\.?)?$|^\d+([.,]\d+)?\s?(%|bytes|[kmgt]b)$"#,
                   options: [.regularExpression, .caseInsensitive]) != nil
    }
}

public enum ActuationOutcome: Sendable, Equatable {
    /// Done; the cursor was left at `cursor`.
    case completed(cursor: CGPoint)
    case aborted(AbortReason)
    case failed(String)
}

/// Cubic-bezier eased glide samples.
public enum GlidePath {
    public static let duration: TimeInterval = 0.120
    public static let tick: TimeInterval = 0.008

    /// CSS `ease-in-out` (0.42, 0, 0.58, 1): progress for time fraction `t`.
    public static func ease(_ t: Double) -> Double {
        if t <= 0 { return 0 }
        if t >= 1 { return 1 }
        // Solve x(s) = t for s by bisection on the bezier's x, then return y(s).
        let p1x = 0.42, p2x = 0.58
        func bx(_ s: Double) -> Double { 3 * (1 - s) * (1 - s) * s * p1x + 3 * (1 - s) * s * s * p2x + s * s * s }
        func by(_ s: Double) -> Double { 3 * (1 - s) * s * s + s * s * s }  // p1y = 0, p2y = 1
        var lo = 0.0, hi = 1.0
        for _ in 0..<30 {
            let mid = (lo + hi) / 2
            if bx(mid) < t { lo = mid } else { hi = mid }
        }
        return by((lo + hi) / 2)
    }

    /// Positions to post, one per tick, ending exactly at `to`. Does not include `from`.
    public static func samples(from: CGPoint, to: CGPoint, duration: TimeInterval = duration, tick: TimeInterval = tick) -> [CGPoint] {
        let n = max(1, Int((duration / tick).rounded(.up)))
        return (1...n).map { i in
            if i == n { return to }
            let k = ease(Double(i) / Double(n))
            return CGPoint(x: from.x + (to.x - from.x) * k, y: from.y + (to.y - from.y) * k)
        }
    }
}

enum Hover {
    static let durationMs = 300
    static func valid(_ duration: Int?) -> Bool { (100...2000).contains(duration ?? durationMs) }
}

enum Drag {
    static let durationMs = 450
    static let holdMs = 80
    static let preRollPoints: CGFloat = 12
    static let preRollMs = 50

    static let settleMs = 60
    static let probeMs = 150
    static let windowListMs = 96
    /// The inert-text proof's own budget (`DropTextProof`), read before the press. Shotcut's AX
    /// reads took 85 to 318 ms per look around the pulsing ring (hw-weekly-26), so the 40 ms walk
    /// limit was too tight for a proof that must finish; it is still capped by the drag budget.
    static let textProofMs = 250
    /// Below this much spare time the proof is not started (its facts stay unread: refused).
    static let textProofFloorMs = 20
    /// Kept back from the spare time for the drop frame and window list read after the proof, so a
    /// proof that uses all it is given still ends in a release verdict, not a timeout (Gemini r26).
    static let textProofMarginMs = 25

    /// What a drag needs between the press and the step's deadline (`hasDragBudget`).
    static func requiredMs(hold: Int, duration: Int) -> Int {
        hold + duration + settleMs + probeMs + windowListMs + 30
    }

    /// Whether the inert-text proof can change the release verdict: not when Space already approved
    /// the drop, nor when the text is editable, in a web page, in a control or judged as something
    /// else, all of which the rule refuses anyway.
    static func textMayMatter(_ drop: InputFocus, approved: Bool) -> Bool {
        drop.role == "AXStaticText" && !approved && !drop.editable && !drop.inWebArea && drop.controlRole == nil
            && drop.control.isEmpty && (drop.judgedRole == nil || drop.judgedRole == "AXStaticText")
    }

    static func maxTravel(hold: Int) -> Int { hold > 200 ? 2200 : 3000 }

    static func valid(duration: Int?, hold: Int?) -> Bool {
        let dwell = hold ?? holdMs
        return (100...maxTravel(hold: dwell)).contains(duration ?? durationMs) && (0...1000).contains(dwell)
    }

    // Hover and drag-over can rebuild a web drop zone, including its role and name.
    // Bind the point to its process and window, and judge its current consequences.
    static func dropRefusal(_ now: InputFocus, expected: InputFocus?, approved: Bool) -> AbortReason? {
        if let expected, now.pid != expected.pid ||
            !CFEqual(now.ownWindow ?? now.window, expected.ownWindow ?? expected.window) {
            return .focusChanged
        }
        if !approved, DestructiveGate.destructiveDrop(now.said) || DestructiveGate.replacesSomething(now) {
            return .consequential
        }
        return nil
    }

    /// Roles the WindowServer fallback accepts at a drop: nothing a release there can act on.
    static let passiveRoles: Set<String> = ["AXWindow", "AXGroup", "AXScrollArea", "AXSplitGroup", "AXSplitter", "AXUnknown"]

    /// Static text a release cannot act on (hw-weekly-26: Qt's clip tooltip, its frame left behind
    /// by a window move, over the timeline). All of: plain static text, not in a web page, not
    /// editable or focused, no link, no action but AXRaise, judged as itself in no control or text
    /// editor, every ancestor up to its window passive, and nothing but passive containers under it
    /// at the point anywhere in its window, all read before the press. Its frame must hold the point
    /// and lie inside the drop window: a hit test that disagrees with the node's own frame is not
    /// trusted. Under it at the point is then only what the passive roles already accept.
    static func inertText(_ drop: InputFocus, at point: CGPoint, window: CGRect) -> Bool {
        guard drop.role == "AXStaticText", let text = drop.text, !drop.inWebArea, !drop.editable,
              drop.judgedRole == nil || drop.judgedRole == "AXStaticText", drop.controlRole == nil,
              drop.control.isEmpty, text.gap == nil, text.settable == false,
              (text.subrole ?? "").isEmpty, !text.linked, text.focused == false,
              let actions = text.actions, Set(actions).isSubset(of: ["AXRaise"]),
              let ancestors = text.ancestors, ancestors.last == "AXWindow", ancestors.allSatisfy(passiveRoles.contains),
              let beneath = text.beneath, beneath.allSatisfy(passiveRoles.contains),
              let frame = text.frame, frame.contains(point), window.insetBy(dx: -1, dy: -1).contains(frame)
        else { return false }
        return true
    }

    /// Some controls measure from the first event past their drag threshold. Give them
    /// a fixed first event and time to process it before the eased motion starts.
    static func travel(from start: CGPoint, to end: CGPoint, durationMs: Int) -> [(point: CGPoint, offset: Duration)] {
        let distance = KillSwitch.distance(start, end)
        guard distance > preRollPoints else { return [(end, .zero)] }
        let fraction = preRollPoints / distance
        let first = CGPoint(x: start.x + (end.x - start.x) * fraction,
                            y: start.y + (end.y - start.y) * fraction)
        let remaining = durationMs - preRollMs
        let path = GlidePath.samples(from: first, to: end, duration: Double(remaining) / 1000)
        return [(first, .zero)] + path.enumerated().map { i, point in
            let elapsed = remaining * 1000 * (i + 1) / path.count
            return (point, .milliseconds(preRollMs) + .microseconds(elapsed))
        }
    }

    /// Called only after a successful press. Cancel the native session before falling back to
    /// a drop at the original point. Cleanup events must not be interrupted by the kill switch.
    static func release(start: CGPoint, end: CGPoint, flags: CGEventFlags, cancelled: Bool) -> [SyntheticEvent] {
        if !cancelled { return [.mouseUp(.left, end, clickState: 1, flags: flags)] }
        return [.key(code: KeyCodes.escape, down: true, flags: [], unicode: nil),
                .key(code: KeyCodes.escape, down: false, flags: [], unicode: nil),
                .mouseUp(.left, start, clickState: 1)]
    }
}

/// Executes `execute_step` actions with the kill switch checked before and during every tick.
///
/// Runs on its own serial queue so a busy main thread can never delay the abort decision.
public actor InputActuator {
    public struct Config: Sendable {
        var windowList: @Sendable (CGPoint, pid_t) -> [DragWindow] = DragWindow.snapshot
        // Read the same monotonic clock on the actuator and the WindowServer worker.
        var windowListNow: @Sendable () -> ContinuousClock.Instant = { .now }
        // Keep the press deadline and its wait on one timeline in tests. The
        // normal path still uses the continuous clock and the actuator's tick.
        var pressNow: @Sendable () -> ContinuousClock.Instant = { .now }
        var pressTick: (@Sendable (TimeInterval) -> Void)?
        var frontPID: @Sendable () -> pid_t? = { SystemInputProbe.fallbackPID }
        var dropFrame: @Sendable (InputFocus) -> CGRect? = { drop in
            let window = drop.ownWindow ?? drop.window
            guard CFGetTypeID(window) == AXUIElementGetTypeID() else { return nil }
            return SystemInputProbe.frame(of: window as! AXUIElement)
        }
        public var glideDuration: TimeInterval = GlidePath.duration
        public var tick: TimeInterval = GlidePath.tick
        public var threshold: CGFloat = KillSwitch.thresholdPoints
        /// After the last move of a glide, how long the cursor may take to reach the target while it
        /// stays on the path (the window server can apply posted moves late; seen in a VM). A busy VM
        /// took longer than the 0.15 s this once was: the strict check before the click then read the
        /// cursor still on its way, 69 to 141 points back, as a hand on the mouse (full-haiku-43,
        /// -47 and -48, with no foreign move at the takeover tap).
        public var arrivalWait: TimeInterval = 1.5
        /// At a target in a web page, how long after arriving the element under the point is read
        /// for the last time before the press. Chrome showed a change in its accessibility tree 20 to
        /// 60 ms after it happened (measured in the guest), so a dialog that a page opened as the
        /// pointer came near was pressed when read at once (fifth Gemini review, live).
        public var webSettle: TimeInterval = 0.08
        /// The same after the person's Space, and on a busy Mac. A page that hung for 300 ms sorted
        /// its list and took the click in one go (stress-13, twice), while Chrome kept answering
        /// from its older copy of the page: only time shows that. A longer hang still gets through.
        public var webSettleLong: TimeInterval = 0.5
        public var busy: @Sendable () -> Bool = { false }
        /// A read of a web target that takes longer than this says the page is behind: what the
        /// pointer's arrival set off may not have happened yet (a busy Mac: 785 ms, and a list sorted
        /// under an approved Delete). It is read again after a pause, until a read is quick or began
        /// `webLag` times its own length after the arrival (a page that is just long to read), and
        /// no read begins later than `webWait` after the arrival.
        public var webSlow: TimeInterval = 0.1
        public var webLag = 4
        public var webWait: TimeInterval = 2
        /// Max UTF-16 units per synthetic key event when typing text.
        public var typeChunk: Int = 16
        public var scrollChunk: Int32 = 40
        /// Bottom edge (global y) of the menu bar on the display containing a point, or nil when
        /// unknown. When set, a glide that starts in the menu bar first drops straight down out of
        /// it: a diagonal path would cross other menu titles and macOS would switch the open menu.
        public var menuBarBottom: (@Sendable (CGPoint) -> CGFloat?)?
        public init() {}

        /// More than three programs waiting per processor core, over the last minute.
        public static let systemBusy: @Sendable () -> Bool = {
            var load = 0.0
            return getloadavg(&load, 1) == 1 && load > 3 * Double(ProcessInfo.processInfo.activeProcessorCount)
        }

        /// The real displays' menu bars; 38 points covers the taller bar on notched screens.
        public static let systemMenuBarBottom: @Sendable (CGPoint) -> CGFloat? = { point in
            var display: CGDirectDisplayID = 0
            var count: UInt32 = 0
            guard CGGetDisplaysWithPoint(point, 1, &display, &count) == .success, count == 1 else { return nil }
            return CGDisplayBounds(display).minY + 38
        }
    }

    /// Where a glide should turn so it leaves the menu bar vertically, or nil for a direct glide.
    static func menuExit(from start: CGPoint, to target: CGPoint, barBottom: CGFloat?) -> CGPoint? {
        guard let barBottom, start.y < barBottom, target.y >= barBottom, abs(target.x - start.x) >= 1 else { return nil }
        return CGPoint(x: start.x, y: min(target.y, barBottom + 6))
    }

    private let queue = DispatchSerialQueue(label: "handiwork.actuator", qos: .userInteractive)
    public nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

    private let poster: any EventPosting
    private let probe: any PhysicalInputProbe
    private let config: Config

    public init(poster: any EventPosting, probe: any PhysicalInputProbe, config: Config = Config()) {
        self.poster = poster
        self.probe = probe
        self.config = config
    }

    public func perform(_ step: ExecuteStepPayload, focus: InputFocus? = nil, press: PressJudgement? = nil) async -> ActuationOutcome {
        let start = probe.cursorLocation()
        switch step.action {
        case .click, .doubleClick, .rightClick, .drag, .hover, .scroll:
            if step.action == .hover, let problem = StepValidator.problem(with: step) { return .failed(problem) }
            guard let target = step.point?.cgPoint else { return .failed("missing x/y") }
            var legs = [target]
            if let corner = Self.menuExit(from: start, to: target, barBottom: config.menuBarBottom?(start)) {
                legs.insert(corner, at: 0)
            }
            var from = start
            for leg in legs {
                switch await glide(from: from, to: leg, press: press) {
                case .aborted(let reason): return .aborted(reason)
                case .failed(let why): return .failed(why)
                case .completed: break
                }
                from = leg
            }
            if let reason = check(expected: target) { return .aborted(reason) }
            let ok: Bool
            switch step.action {
            case .hover:
                // A stationary pointer may need a move event to reveal a newly drawn control.
                if KillSwitch.distance(start, target) < 1, !poster.post(.mouseMove(target)) {
                    return .failed("could not post mouse move")
                }
                let until = ContinuousClock.now + .milliseconds(step.durationMs ?? Hover.durationMs)
                repeat {
                    await sleepTick()
                    if let reason = check(expected: target) { return .aborted(reason) }
                } while ContinuousClock.now < until
                return .completed(cursor: target)
            case .click, .doubleClick, .rightClick, .drag:
                let button: SyntheticEvent.Button = step.action == .rightClick ? .right : .left
                let count = step.action == .doubleClick ? 2 : 1
                // A recorded Shift- or Cmd-click extends a selection: hold its modifier keys around
                // the presses and mark the presses with them, then release the keys on every path.
                let modifiers = Modifier.ordered(Set(step.modifiers).subtracting([.fn]))
                let flags = KeyCodes.flags(for: modifiers)
                var held: [Modifier] = []
                func releaseModifiers() -> Bool {
                    var ok = true
                    while let m = held.popLast() {
                        ok = poster.post(.key(code: KeyCodes.modifierKey(m), down: false, flags: KeyCodes.flags(for: held), unicode: nil)) && ok
                    }
                    return ok
                }
                let reserve = step.action == .drag
                    ? Duration.milliseconds(Drag.requiredMs(hold: step.holdMs ?? Drag.holdMs, duration: step.durationMs ?? Drag.durationMs))
                    : .zero
                // Judged before the modifier keys go down: the reads may take a moment, and no key is
                // held meanwhile (fourth Gemini review). The kill switch is checked again below.
                if let press, let refused = await pressRefusal(press, at: target, reserve: reserve) {
                    HandiworkLog.info("click refused at the press: \(refused)")
                    return .aborted(refused.hasPrefix(PressJudgement.consequentialRefusal) ? .consequential
                                    : refused.hasPrefix(PressJudgement.movedRefusal) ? .targetMoved : .focusChanged)
                }
                var judgedDrop: (InputFocus, DragBaseline)?
                if step.action == .drag {
                    guard StepValidator.problem(with: step) == nil, let x = step.toX, let y = step.toY else {
                        return .failed("invalid drag")
                    }
                    // Re-read the drop after the glide, before any key or button is held.
                    let end = CGPoint(x: x, y: y)
                    guard var drop = probe.focus(at: end) else { return .aborted(.focusChanged) }
                    if let pid = press?.pid, drop.pid != pid { return .aborted(.focusChanged) }
                    if let reason = Drag.dropRefusal(drop, expected: press?.drop, approved: press?.approved == true) {
                        return .aborted(reason)
                    }
                    if drop.text == nil, Drag.textMayMatter(drop, approved: press?.approved == true),
                       let limit = textProofBudget(press, duration: step.durationMs ?? Drag.durationMs,
                                                   hold: step.holdMs ?? Drag.holdMs) {
                        drop.text = probe.dropText(drop, at: end, within: limit)
                        // A takeover or cancel during the proof stops here, before more IPC (Gemini r26).
                        if let reason = check(expected: target) { return .aborted(reason) }
                    }
                    let frame = config.dropFrame(drop)
                    let baseline = DragBaseline(drop: drop, point: end, frame: frame,
                                                windows: config.windowList(end, drop.pid))
                    guard hasDragBudget(press, duration: step.durationMs ?? Drag.durationMs,
                                        hold: step.holdMs ?? Drag.holdMs) else { return .aborted(.cancelled) }
                    judgedDrop = (drop, baseline)
                }
                // A hand on the mouse while the press was judged stops it before any key goes down
                // (fifth Gemini review).
                if let reason = check(expected: target) { return .aborted(reason) }
                for m in modifiers {
                    held.append(m)
                    guard poster.post(.key(code: KeyCodes.modifierKey(m), down: true, flags: KeyCodes.flags(for: held), unicode: nil)) else {
                        _ = releaseModifiers()
                        return .failed("modifier down")
                    }
                }
                if step.action == .drag, let x = step.toX, let y = step.toY, let (drop, baseline) = judgedDrop {
                    let result = await drag(from: target, to: CGPoint(x: x, y: y), flags: flags,
                                            duration: step.durationMs ?? Drag.durationMs, hold: step.holdMs ?? Drag.holdMs,
                                            drop: drop, baseline: baseline, press: press)
                    let released = releaseModifiers()
                    if !released, case .completed = result { return .failed("modifier up") }
                    return result
                }
                for index in 1...count {
                    if let reason = check(expected: target) {
                        _ = releaseModifiers()
                        return .aborted(reason)
                    }
                    guard poster.post(.mouseDown(button, target, clickState: index, flags: flags)) else {
                        _ = releaseModifiers()
                        return .failed("mouse down")
                    }
                    if index == 1 { press?.timing?.mark(.pressed) }
                    // Always release a down already posted, including after a takeover.
                    let reason = check(expected: target)
                    guard poster.post(.mouseUp(button, target, clickState: index, flags: flags)) else {
                        _ = releaseModifiers()
                        return .failed("mouse up")
                    }
                    if let reason {
                        _ = releaseModifiers()
                        return .aborted(reason)
                    }
                }
                guard releaseModifiers() else { return .failed("modifier up") }
                ok = true
            default:
                let r = await scroll(dx: step.dx ?? 0, dy: step.dy ?? 0, at: target)
                if case .aborted(let reason)? = r { return .aborted(reason) }
                ok = r == nil
            }
            return ok ? .completed(cursor: target) : .failed("could not post mouse event")
        case .type:
            return await typeText(step.text ?? "", rest: start, focus: focus, confirmed: step.confirmed, field: step.field)
        case .hotkey:
            // A character with no key of its own is posted as that character, never a control
            // character other than those that stand for a key (KeyCodes.controlKeys): AppKit would
            // run the command bound to it, unjudged.
            guard let keyName = step.key,
                  let code = KeyCodes.virtualKey(for: keyName)
                    ?? (keyName.count == 1 && !keyName.utf16.contains(where: KeyCodes.isUntypable) ? 0 : nil) else {
                return .failed("unknown key")
            }
            // An Esc the step itself sends must not trip the Esc kill switch, so check first.
            if let reason = check(expected: start) { return .aborted(reason) }
            let flags = KeyCodes.flags(for: step.modifiers)
            let unicode: String? = KeyCodes.virtualKey(for: keyName) == nil ? keyName : nil
            // Press each modifier key, then the key, then release the modifiers in reverse. A key
            // event that only carries modifier flags leaves the session believing the modifier is
            // still held, and the next click arrives as Cmd+click (in Finder, Cmd+C then a
            // double-click on a folder opened the copied file in TextEdit as well).
            var held: [Modifier] = []
            func releaseModifiers() -> Bool {
                var ok = true
                while let m = held.popLast() {
                    ok = poster.post(.key(code: KeyCodes.modifierKey(m), down: false, flags: KeyCodes.flags(for: held), unicode: nil)) && ok
                }
                return ok
            }
            for m in step.modifiers {
                held.append(m)
                guard poster.post(.key(code: KeyCodes.modifierKey(m), down: true, flags: KeyCodes.flags(for: held), unicode: nil)) else {
                    _ = releaseModifiers()
                    return .failed("modifier down")
                }
            }
            // The kill switch again, right before the key itself goes down (Codex: a takeover while
            // Control went down was followed by the M of Ctrl+M), and for a Return judged on a
            // clicked field, no physical input since (a Tab may have moved the caret).
            if let reason = check(expected: start) {
                _ = releaseModifiers()
                return .aborted(reason)
            }
            if let caret = focus?.caret, probe.latch.inputs != caret.inputs {
                _ = releaseModifiers()
                return .aborted(.focusChanged)
            }
            if let judged = focus?.inputsAtJudgement, probe.latch.inputs != judged {
                _ = releaseModifiers()
                return .aborted(.focusChanged)
            }
            guard poster.post(.key(code: code, down: true, flags: flags, unicode: unicode)) else {
                _ = releaseModifiers()
                return .failed("key down")
            }
            // While our own Esc is down, the system key state reports Esc as pressed. Skip that one
            // signal for this check; a physical Esc still reaches the takeover latch, which ignores
            // only events carrying Handiwork's marker.
            let reason = check(expected: start, ignoringEscapeKey: code == KeyCodes.escape)
            let ok = poster.post(.key(code: code, down: false, flags: flags, unicode: nil))
            if code == KeyCodes.escape {
                // The system key state can still show this Escape for a moment (fix40-check-2):
                // the next step's checks skip the polled state until then; a physical Esc still
                // reaches the takeover latch, checked first.
                ownEscapeUntil = ContinuousClock.now + .milliseconds(500)
            }
            let released = releaseModifiers()
            if let reason { return .aborted(reason) }
            return ok && released ? .completed(cursor: start) : .failed("could not post key event")
        }
    }

    private func hasDragBudget(_ press: PressJudgement?, duration: Int, hold: Int) -> Bool {
        guard let deadline = press?.actBy, let timing = press?.timing else { return true }
        // actBy already excludes the daemon's post-action settle and reply margin.
        return deadline - timing.clock.now() >= Double(Drag.requiredMs(hold: hold, duration: duration)) / 1000
    }

    /// The inert-text proof's budget: `Drag.textProofMs`, or what the drag can spare before its
    /// deadline if less; nil when that is under `Drag.textProofFloorMs` (the proof is skipped).
    func textProofBudget(_ press: PressJudgement?, duration: Int, hold: Int) -> Duration? {
        guard let deadline = press?.actBy, let timing = press?.timing else { return .milliseconds(Drag.textProofMs) }
        let spare = (deadline - timing.clock.now()) * 1000 - Double(Drag.requiredMs(hold: hold, duration: duration))
            - Double(Drag.textProofMarginMs)
        guard spare >= Double(Drag.textProofFloorMs) else { return nil }
        return .milliseconds(min(Drag.textProofMs, Int(spare)))
    }

    private func drag(from start: CGPoint, to end: CGPoint, flags: CGEventFlags, duration: Int, hold: Int,
                      drop: InputFocus, baseline: DragBaseline, press: PressJudgement?) async -> ActuationOutcome {
        let timing = press?.timing
        guard hasDragBudget(press, duration: duration, hold: hold) else { return .aborted(.cancelled) }
        if let reason = check(expected: start) { return .aborted(reason) }
        guard poster.post(.mouseDown(.left, start, clickState: 1, flags: flags)) else { return .failed("mouse down") }
        timing?.mark(.pressed)
        var released = false
        var judged = false
        defer {
            if !released {
                for event in Drag.release(start: start, end: end, flags: flags, cancelled: true) {
                    if !poster.post(event) { _ = poster.post(event) }
                }
                ownEscapeUntil = ContinuousClock.now + .milliseconds(500)
                if !judged { HandiworkLog.info("drag release verdict=cancelled_before_verdict \(drop.dragRoles)") }
            }
        }

        // Absolute deadlines keep scheduling jitter from accumulating across up to 375 ticks.
        let clock = ContinuousClock()
        func wait(until deadline: ContinuousClock.Instant, through lastPosted: CGPoint) async -> AbortReason? {
            while true {
                if Task.isCancelled { return .cancelled }
                if let reason = probe.latch.abort { return reason }
                let now = clock.now
                if now < deadline {
                    try? await clock.sleep(until: min(deadline, now + .milliseconds(8)), tolerance: .milliseconds(1))
                }
                // WindowServer may trail several drag events, even during the final settle.
                // Only the posted segment is valid. During the hold it is just the grip.
                if let reason = check(segmentFrom: start, to: lastPosted) { return reason }
                if clock.now >= deadline { return nil }
            }
        }
        let held = clock.now + .milliseconds(hold)
        let path = Drag.travel(from: start, to: end, durationMs: duration)
        if let reason = await wait(until: held, through: start) { return .aborted(reason) }
        // Anchor the dwell to the first post even if the grip hold woke up late.
        var last = path[0].point
        guard poster.post(.leftDragged(last, flags: flags)) else { return .failed("mouse drag") }
        let begin = clock.now
        for (point, offset) in path.dropFirst() {
            if let reason = await wait(until: begin + offset, through: last) { return .aborted(reason) }
            guard poster.post(.leftDragged(point, flags: flags)) else { return .failed("mouse drag") }
            last = point
        }
        // Short drags reach the drop on the first event. Keep holding without reposting it.
        if path.count == 1, let reason = await wait(until: begin + .milliseconds(duration), through: end) {
            return .aborted(reason)
        }
        if let reason = await wait(until: clock.now + .milliseconds(Drag.settleMs), through: end) { return .aborted(reason) }

        // An AX server can stall while tracking a drag. Never join it on the takeover path.
        let limit = clock.now + .milliseconds(Drag.probeMs)
        let result = Mutex<ReleaseCheck?>(nil)
        DispatchQueue.global(qos: .userInitiated).async { [probe] in
            let verdict = probe.releaseCheck(at: end, expected: drop, approved: press?.approved == true)
            result.withLock { $0 = clock.now < limit ? verdict : .unknown }
        }
        while result.withLock({ $0 == nil }), clock.now < limit {
            if let reason = await wait(until: min(limit, clock.now + .milliseconds(8)), through: end) {
                return .aborted(reason)
            }
        }
        switch result.withLock({ $0 ?? .unknown }) {
        case .refused(let reason):
            judged = true
            HandiworkLog.info("drag release verdict=ax_refused(\(reason)) \(drop.dragRoles)")
            return .aborted(reason)
        case .unknown:
            // WindowServer is another process too. Stay on the 8 ms takeover
            // cadence even if listing its windows stalls. Use the reserved margin.
            let deadline = config.windowListNow() + .milliseconds(Drag.windowListMs)
            let windows = Mutex<[DragWindow]?>(nil)
            DispatchQueue.global(qos: .userInitiated).async { [config] in
                let list = config.windowList(end, drop.pid)
                windows.withLock { $0 = config.windowListNow() <= deadline ? list : [] }
            }
            while windows.withLock({ $0 == nil }) {
                let remaining = deadline - config.windowListNow()
                guard remaining > .zero else { break }
                if let reason = await wait(until: clock.now + min(remaining, .milliseconds(8)), through: end) {
                    return .aborted(reason)
                }
            }
            judged = true
            if let refused = baseline.refusal(windows.withLock({ $0 ?? [] }), at: end, drop: drop,
                                              approved: press?.approved == true, front: config.frontPID()) {
                // A hand on the mouse or Esc meanwhile is the user's, whatever the verdict.
                if let reason = check(segmentFrom: start, to: end) { return .aborted(reason) }
                return .aborted(refused)
            }
        case .safe:
            judged = true
            HandiworkLog.info("drag release verdict=ax_safe \(drop.dragRoles)")
        }
        if let reason = check(segmentFrom: start, to: end) { return .aborted(reason) }
        for event in Drag.release(start: start, end: end, flags: flags, cancelled: false) {
            guard poster.post(event) else { return .failed("mouse up") }
        }
        released = true
        return .completed(cursor: end)
    }

    /// The element under the target judged again just before the press (`PressJudgement`). An
    /// unreadable hit test is read again for a moment, as before the glide.
    /// `reserve` is what the gesture itself still needs before the step's deadline.
    private func pressRefusal(_ press: PressJudgement, at target: CGPoint, reserve: Duration = .zero) async -> String? {
        let nowAtPress = config.pressNow
        let arrived = nowAtPress()
        func waitForTick() async {
            if let advance = config.pressTick { advance(config.tick) }
            else { await sleepTick() }
        }
        // Nil after a takeover: the caller's kill-switch check stops the press.
        func read() async -> InputFocus? {
            var now = probe.wholeFocus(at: target)
            let until = nowAtPress() + .milliseconds(200)
            while now == nil, press.pid != nil || press.judged != nil, nowAtPress() < until, check(expected: target) == nil {
                await waitForTick()
                // A takeover during the tick: no further read (seventh Gemini review).
                if check(expected: target) != nil { break }
                now = probe.wholeFocus(at: target)
            }
            return now
        }
        typealias Reading = (now: InputFocus?, began: ContinuousClock.Instant, took: Duration)
        func timedRead() async -> Reading {
            let began = nowAtPress()
            let now = await read()
            return (now, began, nowAtPress() - began)
        }
        func verdict(_ now: InputFocus?) -> String? {
            press.refusal(now) ?? (press.movedRow(now, stillShown: probe.rowStillShown) ? PressJudgement.movedRefusal : nil)
        }
        let slow = Duration.seconds(config.webSlow), settle = Duration.seconds(config.webSettle)
        /// This read may still show the page as it was before the pointer arrived.
        func behind(_ r: Reading) -> Bool { r.took > slow && r.began - arrived < r.took * config.webLag }
        func pause(_ r: Reading) -> Duration { min(max(settle, r.took), .milliseconds(500)) }
        var last = await timedRead()
        // A takeover during a slow first read: no second read (sixth Gemini review).
        if check(expected: target) != nil { return nil }
        let web = last.now?.inWebArea == true || press.judged?.inWebArea == true
        /// Refused for good. A reading cut short only says that this one was too slow.
        func settled(_ now: InputFocus?) -> Bool {
            press.refusal(now) != nil || (verdict(now) != nil && (now?.unfinished != true || press.judged?.unfinished == true))
        }
        var hurried = false
        if web, config.webSettle > 0, !settled(last.now) {
            // Wait out the page's accessibility lag at the target, under the kill switch, and read
            // again: what the pointer's arrival set off is in the tree by then. A page that answered
            // slowly gets as long again. No read begins that the step's own deadline has no room for.
            var deadline: ContinuousClock.Instant?
            if let actBy = press.actBy, let clock = press.timing?.clock {
                deadline = nowAtPress() + .seconds(actBy - clock.now() - 0.2) - reserve
            }
            let long = press.approved || config.busy()
            var next = arrived + (long ? max(settle, .seconds(config.webSettleLong)) : settle)
            if last.took > slow { next = max(next, nowAtPress() + pause(last)) }
            repeat {
                if let deadline, next + last.took > deadline {
                    hurried = true
                    next = deadline - last.took
                    if next < nowAtPress() { break }
                }
                while nowAtPress() < next {
                    if check(expected: target) != nil { return nil }
                    await waitForTick()
                }
                if check(expected: target) != nil { return nil }
                last = await timedRead()
                if check(expected: target) != nil { return nil }
                next = nowAtPress() + pause(last)
            } while !hurried && behind(last) && !settled(last.now) && next <= arrived + .seconds(config.webWait)
        }
        let now = last.now
        // A takeover meanwhile is reported as the person's, not as what could not be read.
        if check(expected: target) != nil { return nil }
        var refusal = verdict(now)
        // Space approved this very item, and a page still behind, or a wait cut
        // short by the deadline, cannot say that it is there.
        if refusal == nil, web, press.approved, hurried || behind(last) { refusal = PressJudgement.movedRefusal }
        return refusal.map { "\($0) [\(now?.summary ?? "unreadable")], judged [\(press.judged?.summary ?? "unreadable")]" }
    }

    /// Until then the polled Esc state may still be Handiwork's own Escape step.
    private var ownEscapeUntil: ContinuousClock.Instant?

    private func escapeHeld() -> Bool {
        if let until = ownEscapeUntil, ContinuousClock.now < until { return false }
        return probe.isEscapeDown()
    }

    /// Kill-switch check against a resting expectation.
    private func check(expected: CGPoint, ignoringEscapeKey: Bool = false) -> AbortReason? {
        if Task.isCancelled { return .cancelled }
        if let reason = probe.latch.abort { return reason }
        if !ignoringEscapeKey, escapeHeld() { return .escape }
        let actual = probe.cursorLocation()
        if KillSwitch.shouldAbort(expected: expected, actual: actual, threshold: config.threshold) {
            return .mouseDrift(KillSwitch.distance(expected, actual))
        }
        return nil
    }

    private func check(segmentFrom a: CGPoint, to b: CGPoint) -> AbortReason? {
        if Task.isCancelled { return .cancelled }
        if let reason = probe.latch.abort { return reason }
        if escapeHeld() { return .escape }
        let actual = probe.cursorLocation()
        if KillSwitch.shouldAbort(actual: actual, segmentFrom: a, to: b, threshold: config.threshold) {
            return .mouseDrift(KillSwitch.distance(from: actual, toSegment: a, b))
        }
        return nil
    }

    private func sleepTick() async {
        try? await Task.sleep(for: .milliseconds(Int(config.tick * 1000)), tolerance: .milliseconds(1))
    }

    /// Glides the cursor, checking the kill switch before every tick and once after the last one.
    private func glide(from start: CGPoint, to target: CGPoint, press: PressJudgement?) async -> ActuationOutcome {
        if KillSwitch.distance(start, target) < 1 {
            if let reason = check(expected: start) { return .aborted(reason) }
            return .completed(cursor: start)
        }
        // A glide is a straight line, so the real cursor is expected somewhere between the start
        // and the newest posted point: the window server can apply posted moves several ticks late
        // (in a VM the reading once stayed at the start while the posts were 40 pt ahead). A hand on
        // the mouse lands off that line, and moves the takeover latch at once (hardware events).
        let duration = press?.fastGlide == true ? min(0.048, config.glideDuration) : config.glideDuration
        let path = GlidePath.samples(from: start, to: target, duration: duration, tick: config.tick)
        let clock = ContinuousClock()
        let began = clock.now
        var last = start
        for (i, p) in path.enumerated() {
            if let r = check(segmentFrom: start, to: last) { return .aborted(r) }
            guard poster.post(.mouseMove(p)) else { return .failed("could not post mouse move") }
            last = p
            // Schedule against one origin. A slow cursor read, post or timer wake
            // consumes this tick's budget instead of extending every later tick.
            let due = began + .seconds(duration * Double(i + 1) / Double(path.count))
            if clock.now < due {
                try? await clock.sleep(until: due, tolerance: .milliseconds(1))
            }
        }
        press?.timing?.mark(.movesPosted)
        let deadline = clock.now + .milliseconds(Int(config.arrivalWait * 1000))
        while true {
            if let r = check(segmentFrom: start, to: target) { return .aborted(r) }
            if KillSwitch.distance(probe.cursorLocation(), target) < 1 { break }
            // Still on the path but not there: no hand moved it (that would leave the path or reach
            // the takeover tap), yet nothing is clicked where the cursor is not.
            if clock.now >= deadline { return .failed("the cursor did not reach the target") }
            await sleepTick()
        }
        press?.timing?.mark(.arrived)
        return .completed(cursor: target)
    }

    /// `confirmed`: the person pressed Space for this plan (the daemon sets it; a core's claim is
    /// not enough). `field`: the element the core verified (`execute_step.field`); with it, every
    /// chunk goes only into that element (`FieldIdentity.stillReached`), not into any field of the
    /// same kind at the same place.
    private func typeText(_ text: String, rest: CGPoint, focus: InputFocus?, confirmed: Bool = false,
                          field: FieldIdentity? = nil) async -> ActuationOutcome {
        let units = Array(text.utf16)
        if units.contains(where: KeyCodes.isUntypable) { return .failed("control character in typed text") }
        let layout = await (poster as? any TypingLayoutProviding)?.typingLayout() ?? TypingLayout()
        // Keep a composed character together at a chunk boundary whenever it fits.
        let utf16 = text.utf16
        var startIndex = utf16.startIndex
        var i = 0
        var afterNavigation = false
        func navigation(_ unit: UInt16) -> Bool { unit == 0x09 || KeyCodes.isLineBreak(unit) }
        while i < units.count {
            if let r = check(expected: rest) { return .aborted(r) }
            // A line break is typed as the Return key, not as a character: Qt ignores a "\n"
            // character (shotcut-trim-sonnet-6: a typed position never moved the playhead), and the
            // Return it stands for was judged before dispatch like any other (DestructiveGate).
            let lineBreak = KeyCodes.isLineBreak(units[i])
            var end = min(units.count, i + max(1, config.typeChunk))
            // Tab can be literal text or move the caret. Preserve Unicode delivery,
            // but never send another stroke in the same checked chunk.
            if navigation(units[i]) {
                end = i + 1
                if units[i] == 0x0D, end < units.count, units[end] == 0x0A { end += 1 }  // "\r\n" is one Return
            } else if let next = units[i..<end].firstIndex(where: navigation) {
                end = next
            }
            // Never split a surrogate pair.
            if !lineBreak, end < units.count, UTF16.isLeadSurrogate(units[end - 1]) {
                end += end == i + 1 ? 1 : -1
            }
            var nextIndex = utf16.index(startIndex, offsetBy: end - i)
            if !lineBreak, end < units.count, nextIndex.samePosition(in: text) == nil {
                // A single oversized grapheme still uses the surrogate-safe Unicode chunks.
                var boundary = nextIndex
                while boundary > startIndex, boundary.samePosition(in: text) == nil {
                    utf16.formIndex(before: &boundary)
                }
                if boundary > startIndex {
                    end -= utf16.distance(from: boundary, to: nextIndex)
                    nextIndex = boundary
                }
            }
            let chunk = String(decoding: units[i..<end], as: UTF16.self)
            // One live reading of the focus for this chunk: its identity, its field and, before a
            // Return, its risk all come from it (Codex: two reads let a replacement pass between them).
            // Physical input is counted from before these reads.
            let inputsBeforeReads = probe.latch.inputs
            let now = probe.focus(at: nil)
            guard let focus, let now,
                  field.map({ $0.stillReached(now, accepted: focus) }) ?? (now.sameField(as: focus) && now.sameSpinBoxChild(as: focus)) else {
                HandiworkLog.info("typing stopped: focus moved from [\(focus?.summary ?? "none")] to [\(now?.summary ?? "none")]")
                return .aborted(.focusChanged)
            }
            if afterNavigation, focus.caret != nil || now != focus {
                // Tab or Return may have left the field or opened another one in its place (Codex: a
                // same-sized "Message" field after "first\n"). What follows goes only into the very
                // element that was judged before dispatch; a stand-in (the same kind of field at the
                // same place, or a clicked field the app never reports as focused) is not evidence.
                HandiworkLog.info("typing stopped after Tab or Return: focus [\(now.summary)] is not the field that was judged")
                return .aborted(.focusChanged)
            }
            // The app never reports this field's focus: check that the field is still there, and
            // judge a Return against the field as it is now (Codex: renamed in place after preview).
            let caretHit = focus.caret.map { probe.focus(at: $0.point) } ?? nil
            if let caret = focus.caret, probe.latch.inputs != caret.inputs || !caret.holds(caretHit, verified: field) {
                HandiworkLog.info("typing stopped: the clicked field [\(caret.field.summary)] is no longer under its point")
                return .aborted(.focusChanged)
            }
            if lineBreak, !confirmed,
               DestructiveGate.returnNeedsConfirmation(probe.returnTarget(now), caret: caretHit.flatMap { probe.returnTarget($0) }) {
                // Each Return is judged where it lands, just before it is pressed: the text before it
                // may have changed what Return does there.
                HandiworkLog.info("typing stopped before a Return that needs Space: focus [\(now.summary)]")
                return .aborted(.focusChanged)
            }
            let strokes = lineBreak
                ? [TypingLayout.Stroke(code: KeyCodes.returnKey, modifiers: [], text: nil)]
                : layout.strokes(in: chunk)
            for stroke in strokes {
                if let stop = typeStroke(stroke, rest: rest, inputs: focus.caret?.inputs ?? inputsBeforeReads) {
                    return stop
                }
            }
            // AX focus can trail Tab/Return by several event loops. Keep polling
            // takeover during the settle, within the existing actuation deadline.
            if navigation(units[i]) {
                afterNavigation = true
                if end < units.count {
                    let until = ContinuousClock.now + .milliseconds(72)
                    while ContinuousClock.now < until {
                        if let reason = check(expected: rest) { return .aborted(reason) }
                        await sleepTick()
                    }
                }
            }
            startIndex = nextIndex
            i = end
            await sleepTick()
        }
        return .completed(cursor: rest)
    }

    /// As with hotkeys, flags alone can leave the session thinking Shift or Option is held.
    /// No suspension or AX calls between modifier down and cleanup.
    private func typeStroke(_ stroke: TypingLayout.Stroke, rest: CGPoint, inputs: Int) -> ActuationOutcome? {
        var held: [Modifier] = []
        func release() -> Bool {
            var ok = true
            while let m = held.popLast() {
                ok = poster.post(.key(code: KeyCodes.modifierKey(m), down: false,
                                      flags: KeyCodes.flags(for: held), unicode: nil)) && ok
            }
            return ok
        }
        func interrupted() -> ActuationOutcome? {
            if let reason = check(expected: rest) { return .aborted(reason) }
            if probe.latch.inputs != inputs { return .aborted(.focusChanged) }
            return nil
        }
        for m in stroke.modifiers {
            if let stop = interrupted() { _ = release(); return stop }
            held.append(m)
            guard poster.post(.key(code: KeyCodes.modifierKey(m), down: true,
                                   flags: KeyCodes.flags(for: held), unicode: nil)) else {
                _ = release()
                return .failed("modifier down")
            }
        }
        // Includes takeover during the focus/Return judgement or a modifier press.
        if let stop = interrupted() { _ = release(); return stop }
        let flags = KeyCodes.flags(for: held)
        guard poster.post(.key(code: stroke.code, down: true, flags: flags, unicode: stroke.text)) else {
            _ = release()
            return .failed("key down")
        }
        let stop = interrupted()
        let up = poster.post(.key(code: stroke.code, down: false, flags: flags, unicode: nil))
        let released = release()
        if let stop { return stop }
        return up && released ? nil : .failed("could not post key event")
    }

    private func scroll(dx: Double, dy: Double, at p: CGPoint) async -> ActuationOutcome? {
        var remX = Int32(clamping: Int(dx.rounded()))
        var remY = Int32(clamping: Int(dy.rounded()))
        let c = config.scrollChunk
        while remX != 0 || remY != 0 {
            if let r = check(expected: p) { return .aborted(r) }
            let sx = max(-c, min(c, remX))
            let sy = max(-c, min(c, remY))
            guard poster.post(.scroll(dx: sx, dy: sy, at: p)) else { return .failed("could not post scroll event") }
            remX -= sx
            remY -= sy
            await sleepTick()
        }
        return nil
    }
}

/// Marker stored in `eventSourceUserData` of every event Handiwork posts, so its own taps ignore them.
public let handiworkSyntheticEventMarker: Int64 = 0x5048_414E_544F_4D  // ASCII "PHANTOM", the course project's name; any fixed value works

/// Posts real CGEvents to the HID event tap. Needs Accessibility permission.
public struct CGEventPoster: EventPosting {
    public init() {}

    public func post(_ event: SyntheticEvent) -> Bool {
        guard let ev = Self.makeEvent(event) else { return false }
        ev.post(tap: .cghidEventTap)
        return true
    }

    static func makeEvent(_ event: SyntheticEvent) -> CGEvent? {
        let source = CGEventSource(stateID: .combinedSessionState)
        let ev: CGEvent?
        switch event {
        case .leftDragged(let p, _):
            ev = CGEvent(mouseEventSource: source, mouseType: .leftMouseDragged, mouseCursorPosition: p, mouseButton: .left)
        case .mouseMove(let p):
            ev = CGEvent(mouseEventSource: source, mouseType: .mouseMoved, mouseCursorPosition: p, mouseButton: .left)
        case .mouseDown(let b, let p, let clicks, _):
            ev = CGEvent(mouseEventSource: source, mouseType: b == .left ? .leftMouseDown : .rightMouseDown,
                         mouseCursorPosition: p, mouseButton: b == .left ? .left : .right)
            ev?.setIntegerValueField(.mouseEventClickState, value: Int64(clicks))
        case .mouseUp(let b, let p, let clicks, _):
            ev = CGEvent(mouseEventSource: source, mouseType: b == .left ? .leftMouseUp : .rightMouseUp,
                         mouseCursorPosition: p, mouseButton: b == .left ? .left : .right)
            ev?.setIntegerValueField(.mouseEventClickState, value: Int64(clicks))
        case .key(let code, let down, let flags, let unicode):
            ev = CGEvent(keyboardEventSource: source, virtualKey: code, keyDown: down)
            ev?.flags = flags
            if let unicode {
                let u = Array(unicode.utf16)
                ev?.keyboardSetUnicodeString(stringLength: u.count, unicodeString: u)
            }
        case .scroll(let dx, let dy, let p):
            // CG wheel deltas are positive towards the top of the document, so negate.
            ev = CGEvent(scrollWheelEvent2Source: source, units: .pixel, wheelCount: 2, wheel1: -dy, wheel2: -dx, wheel3: 0)
            ev?.location = p
        }
        guard let ev else { return nil }
        switch event {
        case .key:
            break
        case .leftDragged(_, let flags), .mouseDown(_, _, _, let flags), .mouseUp(_, _, _, let flags):
            // A pointer event takes the session's modifier state unless told otherwise; a click
            // carries exactly the modifiers its step asked for (none for a plain click).
            ev.flags = flags
        case .mouseMove, .scroll:
            // Handiwork never means a modified move or scroll.
            ev.flags = []
        }
        ev.setIntegerValueField(.eventSourceUserData, value: handiworkSyntheticEventMarker)
        return ev
    }
}

/// Reads the real cursor (CoreGraphics space, thread-safe) and the hardware Esc key state.
///
/// The spec mentions `NSEvent.mouseLocation`; that is AppKit space and main-thread bound, so this
/// uses `CGEvent(source: nil).location`, the same position already in CoreGraphics points.
public struct SystemInputProbe: PhysicalInputProbe {
    public let latch = TakeoverLatch()
    public init() {}

    public func cursorLocation() -> CGPoint {
        CGEvent(source: nil)?.location ?? .zero
    }

    public func isEscapeDown() -> Bool {
        CGEventSource.keyState(.hidSystemState, key: KeyCodes.escape)
    }
}
