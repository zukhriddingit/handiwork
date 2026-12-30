import CoreGraphics
import Foundation
@testable import HandiworkKit
import Testing
import Synchronization

/// Round 25 (hw-weekly-26): the moved window's s12 release, refused by the WindowServer fallback
/// onto Qt's clip tooltip, whose AX frame stayed where the window had been.
@Suite("Drop release")
struct DropReleaseTests {
    // Attempt 26's moved s12 drag (daemon.log line 513-514) in a window at (36, 60, 1024, 681).
    let grip = CGPoint(x: 374.784, y: 561.5458284371327)
    let end = CGPoint(x: 360.10592, y: 564.0470284371328)
    let window = CGRect(x: 36, y: 60, width: 1024, height: 681)
    var step: ExecuteStepPayload {
        ExecuteStepPayload(planID: "p", stepID: "s12", action: .drag, x: grip.x, y: grip.y,
                           toX: end.x, toY: end.y, durationMs: 100, holdMs: 0)
    }

    /// The node the hit test found at the drop (B1): the clip tooltip left by s7's trim, as attempt
    /// 25's moved heal screens and attempt 26's learning looks list it. AXStaticText with value
    /// "ember.mp4<br>00:00:06.000", no title, description or identifier, actions [AXRaise], enabled,
    /// not focused, a direct child of the AXWindow, at its stale frame (357, 558, 84, 32).
    static func tooltip() -> InputFocus {
        var hit = InputFocus(pid: 1, window: "window" as CFString, field: "tooltip" as CFString, recordable: true)
        hit.role = "AXStaticText"
        hit.words = "ember.mp4<br>00:00:06.000"
        hit.editable = false
        hit.ownWindow = "window" as CFString
        hit.frame = CGRect(x: 357, y: 558, width: 84, height: 32)
        hit.text = DropText(actions: ["AXRaise"], focused: false, subrole: nil, linked: false, settable: false,
                            ancestors: ["AXWindow"], beneath: [], frame: CGRect(x: 357, y: 558, width: 84, height: 32))
        return hit
    }

    static let refusals = ["editable", "press", "showMenu", "web", "focused", "link", "subrole", "inButton",
                           "judgedButton", "editor", "buttonAncestor", "listAncestor", "dynamicBeneath",
                           "textBeneath", "staleMiss", "outsideWindow", "noFacts", "noActions", "noAncestors",
                           "beneathUnfinished", "settable", "settableUnread", "gap", "trash"]
    // Swift 6.0 crashes when expanding a trailing closure inside @Test(arguments:).
    static let nonTrashRefusals = refusals.filter { $0 != "trash" }

    static func variant(_ name: String) -> InputFocus {
        var hit = tooltip()
        switch name {
        case "editable": hit.editable = true
        case "press": hit.text?.actions = ["AXRaise", "AXPress"]
        case "showMenu": hit.text?.actions = ["AXShowMenu"]
        case "web": hit.inWebArea = true
        case "focused": hit.text?.focused = true
        case "link": hit.text?.linked = true
        case "subrole": hit.text?.subrole = "AXTextAttachment"
        case "inButton":
            hit.control = "Mute"
            hit.controlRole = "AXButton"
        case "judgedButton": hit.judgedRole = "AXButton"
        case "editor": hit.judgedRole = "AXTextArea"
        case "buttonAncestor": hit.text?.ancestors = ["AXButton", "AXWindow"]
        case "listAncestor": hit.text?.ancestors = ["AXRow", "AXTable", "AXScrollArea", "AXWindow"]
        // A truly dynamic element under the stale frame: a track header button (AXPress) that is
        // really at the point while the tooltip's frame, left behind, still covers it.
        case "dynamicBeneath": hit.text?.beneath = ["AXGroup", "AXButton"]
        case "textBeneath": hit.text?.beneath = ["AXStaticText"]
        // The hit test answered with a node whose own frame does not hold the point.
        case "staleMiss": hit.text?.frame = CGRect(x: 368, y: 588, width: 84, height: 32)
        // A frame partly outside its window, as Qt's track header 'Output' at x = 8 in the moved one.
        case "outsideWindow": hit.text?.frame = CGRect(x: 8, y: 540, width: 400, height: 32)
        case "noFacts": hit.text = nil
        case "noActions": hit.text?.actions = nil
        case "noAncestors": hit.text?.ancestors = nil
        case "beneathUnfinished": hit.text?.beneath = nil
        // Round 26: editable text, an unread settable, or any read that failed.
        case "settable": hit.text?.settable = true
        case "settableUnread": hit.text?.settable = nil
        case "gap": hit.text?.gap = "children:ax-25204"
        case "trash": hit.words = "Move to Trash"
        default: break
        }
        return hit
    }

    @Test func realTooltipIsInert() {
        #expect(Drag.inertText(Self.tooltip(), at: end, window: window))
        // Week 2's drop, clear of the tooltip, hit the AXWindow itself.
        #expect(!Drag.inertText(Self.tooltip(), at: CGPoint(x: 324.1, y: 534.0), window: window))
    }

    // A destructive word is refused by `Drag.dropRefusal`, before the press, not by this rule.
    @Test(arguments: nonTrashRefusals)
    func notInert(_ name: String) {
        #expect(!Drag.inertText(Self.variant(name), at: end, window: window), "\(name)")
    }

    /// Runs the moved s12 drag with the AX release check stalled (as in Shotcut), so the WindowServer
    /// fallback decides. `windowsAfter` replaces the unchanged window list at release.
    func stalledRelease(_ hit: InputFocus, approved: Bool = false, front: pid_t = 1, frame: CGRect? = nil,
                        windowsAfter: [DragWindow]? = nil, onRelease: (@Sendable (FakeProbe) -> Void)? = nil)
        async -> (ActuationOutcome, RecordingPoster) {
        let probe = FakeProbe(cursor: grip)
        let poster = RecordingPoster(probe: probe)
        let zone = hit
        probe.simulatedFocus = nil
        probe.onPointRead = { $0 <= (zone.inWebArea ? 3 : 2) ? zone : nil }
        var press = PressJudgement(judged: zone, approved: approved, pid: zone.pid)
        press.drop = zone
        let target = DragWindow(id: 88, pid: 1, owner: "Shotcut", layer: 0, bounds: window, alpha: 1)
        let image = DragWindow(id: 98, pid: 1, owner: "Shotcut", layer: DragWindow.dragging,
                               bounds: CGRect(x: 0, y: 0, width: 1024, height: 768), alpha: 1)
        var config = InputActuator.Config()
        let first = Mutex(true)
        config.windowList = { _, _ in
            let initial = first.withLock { value in
                defer { value = false }
                return value
            }
            if initial { return [target] }
            onRelease?(probe)
            return windowsAfter ?? [image, target]
        }
        config.dropFrame = { _ in frame ?? self.window }
        config.frontPID = { front }
        let outcome = await InputActuator(poster: poster, probe: probe, config: config).perform(step, press: press)
        return (outcome, poster)
    }

    private func releasedAt(_ poster: RecordingPoster) -> [CGPoint] {
        poster.events.compactMap {
            if case .mouseUp(_, let point, _, _) = $0 { return point }
            return nil
        }
    }

    @Test func movedTooltipDropIsReleased() async {
        let (outcome, poster) = await stalledRelease(Self.tooltip())
        #expect(outcome == .completed(cursor: end))
        #expect(releasedAt(poster) == [end])
    }

    /// Every refusal cancels the drag and releases the button at the grip, reported as DROP_REFUSED.
    @Test(arguments: refusals)
    func refusedDropIsCancelled(_ name: String) async {
        let hit = Self.variant(name)
        let (outcome, poster) = await stalledRelease(hit)
        if name == "trash" {
            // A destructive drop target is refused before the press, as before.
            #expect(outcome == .aborted(.consequential))
            #expect(poster.events.isEmpty)
            return
        }
        #expect(outcome == .aborted(.dropRefused), "\(name)")
        #expect(Array(poster.events.suffix(3)) == Drag.release(start: grip, end: end, flags: [], cancelled: true))
        #expect(releasedAt(poster) == [grip])
    }

    @Test func approvalStillOverridesTheRoleRule() async {
        let (outcome, _) = await stalledRelease(Self.variant("press"), approved: true)
        #expect(outcome == .completed(cursor: end))
    }

    /// A real takeover still stops the run exactly as before, even at a drop that would be refused.
    @Test(arguments: ["tooltip", "press"])
    func takeoverWinsOverTheVerdict(_ name: String) async {
        let (drift, driftPoster) = await stalledRelease(Self.variant(name)) { probe in
            probe.latch.move(dx: 19, dy: 0)
            Thread.sleep(forTimeInterval: 0.12)
        }
        #expect(drift == .aborted(.mouseDrift(19)))
        #expect(releasedAt(driftPoster) == [grip])
        // Another app in front: focus changed, never a recoverable refusal.
        let (front, frontPoster) = await stalledRelease(Self.variant(name), front: 2)
        #expect(front == .aborted(.focusChanged))
        #expect(releasedAt(frontPoster) == [grip])
        // A new window of another process over the drop.
        let cover = DragWindow(id: 120, pid: 7, owner: "Other", layer: 0,
                               bounds: CGRect(x: 300, y: 500, width: 200, height: 200), alpha: 1)
        let target = DragWindow(id: 88, pid: 1, owner: "Shotcut", layer: 0, bounds: window, alpha: 1)
        let (covered, _) = await stalledRelease(Self.variant(name), windowsAfter: [cover, target])
        #expect(covered == .aborted(.focusChanged))
    }

    @Test func unverifiableWindowIsARefusal() async {
        let (outcome, poster) = await stalledRelease(Self.tooltip(), frame: CGRect(x: 0, y: 30, width: 1024, height: 680))
        #expect(outcome == .aborted(.dropRefused))
        #expect(releasedAt(poster) == [grip])
    }

    // MARK: - IPC

    @Test func refusedReleaseFixtureDecodes() throws {
        let url = Repo.root.appendingPathComponent("shared/schemas/fixtures/drag_examples.json")
        let examples = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        let example = examples["refused_release"] as! [String: Any]
        let data = try JSONSerialization.data(withJSONObject: example["payload"]!)
        let payload = try JSONDecoder().decode(ExecutionResultPayload.self, from: data)
        #expect(payload.errorCode == .dropRefused && !payload.ok)
        let encoded = try JSONSerialization.jsonObject(with: JSONEncoder().encode(payload)) as! [String: Any]
        #expect(encoded["error_code"] as? String == "DROP_REFUSED")
        #expect(Set(encoded.keys).isSubset(of: Set((example["payload"] as! [String: Any]).keys)))
    }

    @MainActor @Test(arguments: [(AbortReason.dropRefused, ExecutionErrorCode.dropRefused), (.targetMoved, .gestureChanged)])
    func dropRefusalIsNotAUserAbort(_ refused: AbortReason, _ code: ExecutionErrorCode) async {
        let h = Harness()
        h.deliver(previewJSON(plan: "d1", autoConfirm: true, risks: [.safe]))
        #expect(await h.waitUntil { h.sink.confirms.last?.reason == .autopilot })
        h.actuator.outcome = .aborted(refused)
        h.deliver(stepJSON(plan: "d1", step: "s1"))
        #expect(await h.waitUntil { h.sink.results.count == 1 })
        #expect(h.sink.results[0].errorCode == code)
        // No takeover is reported for the plan.
        #expect(!h.sink.confirms.contains { !$0.approved })
    }

    /// Round 26 (Gemini r25 should-fix 3): a takeover during the drag's cancel, after the
    /// actuator's last check, is still the user's: USER_ABORT and the plan aborted.
    @MainActor @Test func takeoverDuringTheCancelIsAUserAbort() async {
        // The session watch polls rarely here, so the step's own outcome handling sees the takeover first.
        let h = Harness { $0.pollInterval = 0.5 }
        h.deliver(previewJSON(plan: "d3", autoConfirm: true, risks: [.safe]))
        #expect(await h.waitUntil { h.sink.confirms.last?.reason == .autopilot })
        h.actuator.outcome = .aborted(.dropRefused)
        h.actuator.onPerform = { _ in h.probe.latch.move(dx: 19, dy: 0) }
        h.deliver(stepJSON(plan: "d3", step: "s1"))
        #expect(await h.waitUntil { h.sink.results.count == 1 && h.sink.confirms.contains { !$0.approved } })
        #expect(h.sink.results[0].errorCode == .userAbort)
        #expect(h.sink.confirms.last { !$0.approved }?.reason == AbortReason.mouseDrift(19).confirmReason)
    }

    static func dragPreview(_ plan: String) -> String {
        let step = #"{"step_id":"s1","index":1,"x":374,"y":561,"bbox":null,"to_x":360,"to_y":564,"to_bbox":null,"action":"drag","label":"fade handle","risk_level":"safe"}"#
        return #"{"id":"prev-\#(plan)","ts":1,"type":"flight_path_preview","payload":{"plan_id":"\#(plan)","source":"compiled_skill","estimated_ms":600,"auto_confirm":true,"steps":[\#(step)]}}"#
    }

    /// Nit 2: the Escape the actuator posted to cancel a refused drag can still show in the polled
    /// key state when the core's retry plan starts; the grace outlives the ended session.
    @MainActor @Test func cancelEscapeGraceOutlivesTheRefusedPlan() async {
        let h = Harness()
        let drag = #","x":374,"y":561,"to_x":360,"to_y":564"#
        h.deliver(Self.dragPreview("g1"))
        #expect(await h.waitUntil { h.sink.confirms.last?.reason == .autopilot })
        h.actuator.outcome = .aborted(.dropRefused)
        h.deliver(stepJSON(id: "e1", plan: "g1", step: "s1", action: "drag", extra: drag))
        #expect(await h.waitUntil { h.sink.results.count == 1 })
        #expect(h.sink.results[0].errorCode == .dropRefused)
        // The retry, previewed as a new plan while the polled Esc state still shows our Escape.
        h.probe.escape = true
        h.actuator.outcome = .completed(cursor: CGPoint(x: 360, y: 564))
        h.deliver(Self.dragPreview("g2"))
        #expect(await h.waitUntil { h.sink.confirms.contains { $0.planID == "g2" && $0.reason == .autopilot } })
        try? await Task.sleep(for: .milliseconds(40))
        #expect(!h.sink.confirms.contains { $0.planID == "g2" && !$0.approved })
        h.probe.escape = false
    }

    // MARK: - Should-fix 2: an app change is never DROP_REFUSED

    static let target = DragWindow(id: 88, pid: 1, owner: "Shotcut", layer: 0,
                                   bounds: CGRect(x: 36, y: 60, width: 1024, height: 681), alpha: 1)

    func baseline(frame: CGRect?, before: [DragWindow] = [target]) -> DragBaseline {
        DragBaseline(drop: Self.tooltip(), point: end, frame: frame, windows: before)
    }

    @Test func appChangeIsJudgedBeforeTheBaseline() {
        let hit = Self.tooltip()
        // No unique baseline (the drop window's frame unreadable), another app in front.
        #expect(baseline(frame: nil).refusal([Self.target], at: end, drop: hit, approved: false, front: 2) == .focusChanged)
        // The window list timed out at release, another app in front.
        #expect(baseline(frame: window).refusal([], at: end, drop: hit, approved: false, front: 2) == .focusChanged)
        // Unverifiable with the drop app still in front stays a refusal of the step.
        #expect(baseline(frame: nil).refusal([Self.target], at: end, drop: hit, approved: false, front: 1) == .dropRefused)
        #expect(baseline(frame: window).refusal([], at: end, drop: hit, approved: false, front: 1) == .dropRefused)
        #expect(baseline(frame: nil).refusal([Self.target], at: end, drop: hit, approved: false, front: nil) == .dropRefused)
    }

    @Test func freshWindowWithoutABaselineIsAChange() {
        let hit = Self.tooltip()
        let cover = DragWindow(id: 120, pid: 7, owner: "Other", layer: 0,
                               bounds: CGRect(x: 300, y: 500, width: 200, height: 200), alpha: 1)
        let panel = DragWindow(id: 121, pid: 1, owner: "Shotcut", layer: 3,
                               bounds: CGRect(x: 600, y: 100, width: 100, height: 100), alpha: 1)
        let image = DragWindow(id: 98, pid: 1, owner: "Shotcut", layer: DragWindow.dragging,
                               bounds: CGRect(x: 0, y: 0, width: 1024, height: 768), alpha: 1)
        let away = DragWindow(id: 122, pid: 7, owner: "Other", layer: 0,
                              bounds: CGRect(x: 900, y: 100, width: 50, height: 50), alpha: 1)
        let none = baseline(frame: nil)
        #expect(none.refusal([cover, Self.target], at: end, drop: hit, approved: false, front: 1) == .focusChanged)
        #expect(none.refusal([panel, Self.target], at: end, drop: hit, approved: false, front: 1) == .focusChanged)
        // The drag image, or a new window away from the drop, changes nothing at it.
        #expect(none.refusal([image, Self.target], at: end, drop: hit, approved: false, front: 1) == .dropRefused)
        #expect(none.refusal([away, Self.target], at: end, drop: hit, approved: false, front: 1) == .dropRefused)
        // With no window list at the press, nothing is known to be new.
        #expect(baseline(frame: nil, before: []).refusal([cover, Self.target], at: end, drop: hit,
                                                         approved: false, front: 1) == .dropRefused)
    }

    /// Gemini r26 nit 1: another app's window that was already open away from the drop and moved
    /// (or was raised) over it is a change, not a recoverable refusal. One that already covered
    /// the drop, or moved elsewhere, changes nothing at it.
    @Test func foreignWindowMovedOverTheDropIsAChange() {
        let hit = Self.tooltip()
        func other(_ bounds: CGRect) -> DragWindow {
            DragWindow(id: 130, pid: 7, owner: "Other", layer: 0, bounds: bounds, alpha: 1)
        }
        let away = other(CGRect(x: 900, y: 100, width: 50, height: 50))
        let moved = other(CGRect(x: 300, y: 500, width: 200, height: 200))
        let none = baseline(frame: nil, before: [away, Self.target])
        #expect(none.refusal([moved, Self.target], at: end, drop: hit, approved: false, front: 1) == .focusChanged)
        let shifted = other(CGRect(x: 800, y: 100, width: 50, height: 50))
        #expect(none.refusal([shifted, Self.target], at: end, drop: hit, approved: false, front: 1) == .dropRefused)
        let covering = baseline(frame: nil, before: [moved, Self.target])
        let nudged = other(CGRect(x: 302, y: 500, width: 200, height: 200))
        #expect(covering.refusal([nudged, Self.target], at: end, drop: hit, approved: false, front: 1) == .dropRefused)
    }

    @MainActor @Test(arguments: [AbortReason.focusChanged, .mouseDrift(19), .escape])
    func takeoverIsStillAUserAbort(_ reason: AbortReason) async {
        let h = Harness()
        h.deliver(previewJSON(plan: "d2", autoConfirm: true, risks: [.safe]))
        #expect(await h.waitUntil { h.sink.confirms.last?.reason == .autopilot })
        h.actuator.outcome = .aborted(reason)
        h.deliver(stepJSON(plan: "d2", step: "s1"))
        #expect(await h.waitUntil { h.sink.results.count == 1 && h.sink.confirms.contains { !$0.approved } })
        #expect(h.sink.results[0].errorCode == .userAbort)
        #expect(h.sink.confirms.last { !$0.approved }?.reason == reason.confirmReason)
    }
}
