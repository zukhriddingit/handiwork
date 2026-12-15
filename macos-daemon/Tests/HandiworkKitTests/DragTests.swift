import CoreGraphics
import Foundation
@testable import HandiworkKit
import Testing
import Synchronization

@Suite("Drag")
struct DragTests {
    let start = CGPoint(x: -100, y: 10)
    let end = CGPoint(x: 150, y: 40)
    var step: ExecuteStepPayload {
        ExecuteStepPayload(planID: "p", stepID: "s", action: .drag, x: -100, y: 10,
                           modifiers: [.alt], toX: 150, toY: 40, durationMs: 100, holdMs: 0)
    }

    private func expectRelease(_ poster: RecordingPoster, at point: CGPoint, flags: CGEventFlags = []) {
        let ups = poster.events.filter {
            if case .mouseUp = $0 { return true }
            return false
        }
        #expect(ups == [.mouseUp(.left, point, clickState: 1, flags: flags)])
        #expect(poster.events.last == .key(code: KeyCodes.modifierKey(.alt), down: false, flags: [], unicode: nil))
    }

    @Test(arguments: [1, 3])
    func delayedCursorDuringDragAndSettle(lag: Int) async {
        let probe = FakeProbe(cursor: start)
        let poster = RecordingPoster(probe: probe)
        let drop = CGPoint(x: 1900, y: 110)
        var drag = step
        drag.toX = drop.x
        drag.toY = drop.y
        drag.holdMs = 16
        let path = Drag.travel(from: start, to: drop, durationMs: 100).map(\.point)
        // Tie lag to posted events, independent of how often the actuator polls during a tick.
        probe.onRead = { [weak poster] _ in
            guard case .leftDragged(let point, _) = poster?.events.last,
                  let i = path.firstIndex(of: point) else { return nil }
            return i < lag ? start : path[i - lag]
        }
        let result = await InputActuator(poster: poster, probe: probe).perform(drag)
        #expect(result == .completed(cursor: drop))
        #expect(KillSwitch.distance(probe.cursor, drop) > 18)
        expectRelease(poster, at: drop, flags: .maskAlternate)
    }

    enum Phase: CaseIterable, Sendable { case hold, preRoll, motion, settle }

    @Test(arguments: Phase.allCases)
    func offPathCursorAbortsAndReleases(phase: Phase) async {
        let probe = FakeProbe(cursor: start)
        let poster = RecordingPoster(probe: probe)
        var drag = step
        drag.toY = start.y
        drag.holdMs = 16
        let drop = CGPoint(x: end.x, y: start.y)
        probe.onRead = { [weak poster] _ in
            switch poster?.events.last {
            case .mouseDown where phase == .hold:
                // Even movement toward the destination is outside the path before the first post.
                return CGPoint(x: start.x + 19, y: start.y)
            case .leftDragged(let point, _) where phase == .preRoll && point.x == start.x + 12:
                // Even on the planned line, 19 points beyond the posted segment is takeover.
                return CGPoint(x: point.x + 19, y: point.y)
            case .leftDragged(let point, _) where point.x > start.x + 12 && phase == (point == drop ? .settle : .motion):
                return CGPoint(x: point.x, y: point.y + 19)
            default:
                return nil
            }
        }
        let result = await InputActuator(poster: poster, probe: probe).perform(drag)
        #expect(result == .aborted(.mouseDrift(19)))
        expectRelease(poster, at: start)
    }

    @Test func failedDragPostReleasesAtGrip() async {
        struct FailingPoster: EventPosting {
            let recorder: RecordingPoster
            func post(_ event: SyntheticEvent) -> Bool {
                if case .leftDragged = event { return false }
                return recorder.post(event)
            }
        }
        let probe = FakeProbe(cursor: start)
        let poster = RecordingPoster(probe: probe)
        let result = await InputActuator(poster: FailingPoster(recorder: poster), probe: probe).perform(step)
        #expect(result == .failed("mouse drag"))
        expectRelease(poster, at: start)
    }

    @Test func pathAndRelease() async {
        let probe = FakeProbe(cursor: start)
        let poster = RecordingPoster(probe: probe)
        let result = await InputActuator(poster: poster, probe: probe).perform(step)
        #expect(result == .completed(cursor: end))
        let events = poster.events
        #expect(events[1] == .mouseDown(.left, start, clickState: 1, flags: .maskAlternate))
        guard case .leftDragged(let first, .maskAlternate) = events[2] else {
            Issue.record("missing initial drag with Option held")
            return
        }
        #expect(abs(KillSwitch.distance(start, first) - 12) < 0.000001)
        #expect(KillSwitch.distance(from: first, toSegment: start, end) < 0.000001)
        let path = GlidePath.samples(from: first, to: end, duration: 0.05)
        #expect(path.count == 7 && path.last == end)
        #expect(Array(events.dropFirst(3).dropLast(2)) == path.map { .leftDragged($0, flags: .maskAlternate) })
        expectRelease(poster, at: end, flags: .maskAlternate)
    }

    @Test(arguments: [100, 450, 3000])
    func dwellIsPartOfTravelDuration(ms: Int) {
        let drop = CGPoint(x: start.x - 94.2, y: start.y)
        let path = Drag.travel(from: start, to: drop, durationMs: ms)
        #expect(path.first?.point == CGPoint(x: start.x - 12, y: start.y))
        #expect(path.first?.offset == .zero)
        #expect(path[1].offset > .milliseconds(50) && path[1].offset <= .milliseconds(58))
        #expect(path.last?.point == drop && path.last?.offset == .milliseconds(ms))
        for (a, b) in zip(path.dropFirst(), path.dropFirst(2)) {
            #expect(b.offset > a.offset && b.offset - a.offset <= .milliseconds(8))
            #expect(b.point.x <= a.point.x && b.point.x >= drop.x)
        }
    }

    @Test func zeroDistanceIsNotAPress() async {
        let probe = FakeProbe(cursor: start)
        let poster = RecordingPoster(probe: probe)
        var drag = step
        drag.toX = start.x
        drag.toY = start.y
        #expect(StepValidator.problem(with: drag) != nil)
        _ = await InputActuator(poster: poster, probe: probe).perform(drag)
        #expect(poster.events.isEmpty)
    }

    @Test(arguments: ["Trash", "Replace", "Blocked"])
    func recheckBeforeRelease(change: String) async {
        let probe = FakeProbe(cursor: start)
        let poster = RecordingPoster(probe: probe)
        let initial = probe.simulatedFocus
        probe.simulatedFocus = nil
        probe.onPointRead = { count in
            if count == 1 { return initial }
            if change == "Blocked" {
                probe.latch.move(dx: 19, dy: 0)
                Thread.sleep(forTimeInterval: 0.25)
            }
            var hit = initial
            hit?.role = "AXButton"
            hit?.name = change
            return hit
        }
        let result = await InputActuator(poster: poster, probe: probe).perform(step)
        let reason: AbortReason = change == "Blocked" ? .mouseDrift(19) : .consequential
        #expect(result == .aborted(reason))
        #expect(Array(poster.events.suffix(4).prefix(3)) == Drag.release(start: start, end: end, flags: [], cancelled: true))
        expectRelease(poster, at: start)
    }

    @Test(arguments: [false, true], ["rebuilt", "highlight", "window", "app", "missing", "timeout", "lateTrash", "Trash", "Replace"])
    func boardDrop(afterPress: Bool, change: String) async throws {
        let probe = FakeProbe(cursor: start)
        let poster = RecordingPoster(probe: probe)
        var initial = try #require(probe.simulatedFocus)
        initial.role = "AXGroup"
        initial.name = "Done"
        initial.ownWindow = "board" as CFString
        var press = PressJudgement(judged: initial, approved: false, pid: initial.pid)
        press.drop = initial
        // One grip read, then the drop after glide, then the drop during native tracking.
        let zone = initial
        probe.simulatedFocus = nil
        probe.onPointRead = { n in
            guard n >= (afterPress ? 3 : 2) else { return zone }
            var hit = InputFocus(pid: change == "app" ? 2 : zone.pid, window: zone.window,
                                 field: "new node" as CFString, recordable: true)
            hit.ownWindow = change == "window" ? "other" as CFString : zone.ownWindow
            hit.role = zone.role
            hit.name = zone.name
            switch change {
            case "missing": return nil
            case "lateTrash":
                if afterPress { Thread.sleep(forTimeInterval: 0.17) }
                hit.role = "AXButton"
                hit.name = "Trash"
            case "timeout":
                if afterPress { Thread.sleep(forTimeInterval: 0.25) }
                return nil
            case "highlight":
                hit.role = "AXStaticText"
                hit.name = "Drop here"
            case "Trash", "Replace":
                hit.role = "AXButton"
                hit.name = change
            default: break
            }
            return hit
        }
        // The board app is in front and no window baseline can vouch for the drop (the test's own
        // process is not pid 1, and its real window list says nothing about the board).
        var config = InputActuator.Config()
        config.frontPID = { 1 }
        config.windowList = { _, _ in [] }
        let result = await InputActuator(poster: poster, probe: probe, config: config).perform(step, press: press)
        if change == "rebuilt" || change == "highlight" {
            #expect(result == .completed(cursor: end))
            expectRelease(poster, at: end, flags: .maskAlternate)
        } else {
            var reason: AbortReason = (["Trash", "Replace"].contains(change) || (change == "lateTrash" && !afterPress)) ? .consequential : .focusChanged
            // At release AX gave no answer in time and no window baseline can vouch for the drop:
            // unverified with nothing seen to change, a refusal of the step (round 25).
            if afterPress, ["missing", "timeout", "lateTrash"].contains(change) { reason = .dropRefused }
            #expect(result == .aborted(reason))
            if afterPress {
                expectRelease(poster, at: start)
            } else {
                #expect(poster.events.isEmpty)
            }
        }
    }

    // Exercise both sides of the 96 ms deadline independently of VM scheduling.
    @Test(.serialized, arguments: ["image", "server", "menu", "sheet", "panel", "foreign", "behind", "button",
                      "web", "approvedChange", "approvedWeb", "missing", "ambiguous", "large", "switch",
                      "pointer", "fakePointer", "dock", "dockChanged", "ownAbove",
                      "popup", "mainMenu", "status", "slow", "late", "timeout", "takeover", "judgedButton"])
    func stalledRelease(_ scenario: String) async throws {
        let probe = FakeProbe(cursor: start)
        let poster = RecordingPoster(probe: probe)
        var hit = try #require(probe.simulatedFocus)
        hit.role = scenario == "button" ? "AXButton" : "AXGroup"
        if scenario == "large" { hit.role = "AXWindow" }
        if scenario == "judgedButton" { hit.judgedRole = "AXButton" }
        hit.name = "Timeline"
        hit.inWebArea = ["web", "approvedWeb"].contains(scenario)
        let zone = hit
        probe.simulatedFocus = nil
        probe.onPointRead = { $0 <= (zone.inWebArea ? 3 : 2) ? zone : nil }
        var press = PressJudgement(judged: zone, approved: scenario.hasPrefix("approved"), pid: zone.pid)
        press.drop = zone
        let frame = CGRect(x: -200, y: 0, width: 800, height: 600)
        let target = DragWindow(id: 4, pid: 1, owner: "Editor", layer: 0, bounds: frame, alpha: 1)
        let overlay = DragWindow(id: 5, pid: ProcessInfo.processInfo.processIdentifier, owner: "HUD",
                                 layer: 1000, bounds: frame, alpha: 1)
        let extra = DragWindow(id: 6, pid: 1, owner: "Panel", layer: 0, bounds: frame, alpha: 1)
        // The system pointer sits at the drop point. Only WindowServer's own window at the
        // cursor level is the pointer; the same layer from another process still counts.
        let pointer = DragWindow(id: 3, pid: 181, owner: "Window Server", layer: DragWindow.cursor,
                                 bounds: CGRect(x: 138, y: 28, width: 32, height: 32), alpha: 1,
                                 server: scenario == "pointer")
        let moved = DragWindow(id: 3, pid: 181, owner: "Window Server", layer: DragWindow.cursor,
                               bounds: CGRect(x: 136, y: 28, width: 32, height: 32), alpha: 1,
                               server: scenario == "pointer")
        let cursors = ["pointer", "fakePointer"].contains(scenario)
        let docks = ["dock", "dockChanged"].contains(scenario)
        let screen = CGRect(x: -200, y: 0, width: 1024, height: 768)
        // The Dock keeps a transparent full-screen window above every app (attempt 17). The
        // pre-press AX hit test saw through it; it must be unchanged at release.
        let dock = DragWindow(id: 9, pid: 354, owner: "Dock", layer: 20, bounds: screen, alpha: 1)
        let ownPanel = DragWindow(id: 7, pid: 1, owner: "Editor", layer: 3,
                                  bounds: CGRect(x: 130, y: 12, width: 50, height: 50), alpha: 1)
        let before = (cursors ? [pointer] : []) + (scenario == "ownAbove" ? [ownPanel] : [])
            + [overlay] + (docks ? [dock] : []) + [target] + (scenario == "ambiguous" ? [extra] : [])
        let layer = ["menu": 101, "sheet": 0, "panel": 3, "approvedChange": 8,
                     "popup": 101, "mainMenu": 24, "status": 25][scenario] ?? DragWindow.dragging
        let foreign = ["server", "foreign", "behind"].contains(scenario)
        let bounds = CGRect(x: ["panel", "popup", "mainMenu", "status"].contains(scenario) ? 300 : 130, y: 12, width: 50, height: 50)
        let new = DragWindow(id: 8, pid: foreign ? 99 : 1, owner: "Window Server", layer: layer,
                             bounds: scenario == "large" ? screen : bounds, alpha: 1, server: scenario == "server")
        let dockAfter = scenario == "dockChanged"
            ? DragWindow(id: 9, pid: 354, owner: "Dock", layer: 20, bounds: bounds, alpha: 1) : dock
        let after = scenario == "behind" ? [target, new]
            : cursors ? [moved, overlay, target]
            : docks ? [new, overlay, dockAfter, target]
            : scenario == "ownAbove" ? [ownPanel, overlay, target]
            : [overlay, new, target]
        var config = InputActuator.Config()
        let first = Mutex(true)
        let epoch = ContinuousClock.now
        let elapsed = Mutex(Duration.zero)
        if scenario == "slow" || scenario == "late" {
            config.windowListNow = {
                // Bound the fake even if the worker never starts.
                if ContinuousClock.now - epoch > .seconds(3) { return .now }
                return epoch + elapsed.withLock { $0 }
            }
        }
        config.windowList = { _, pid in
            #expect(pid == 1)
            let initial = first.withLock { value in
                defer { value = false }
                return value
            }
            if initial {
                #expect(poster.events.isEmpty)
                return before
            }
            if scenario == "takeover" {
                probe.latch.move(dx: 19, dy: 0)
                Thread.sleep(forTimeInterval: 0.15)
            }
            if scenario == "slow" { elapsed.withLock { $0 = .milliseconds(40) } }
            if scenario == "late" { elapsed.withLock { $0 = .milliseconds(97) } }
            // Also exercise an actual blocked worker and a takeover while it is blocked.
            if scenario == "timeout" { Thread.sleep(forTimeInterval: 0.15) }
            return after
        }
        config.dropFrame = { _ in
            #expect(poster.events.isEmpty)
            return scenario == "missing" ? nil : frame
        }
        config.frontPID = { scenario == "switch" ? 2 : 1 }
        let outcome = await InputActuator(poster: poster, probe: probe, config: config).perform(step, press: press)
        // "large": Qt draws its drag image as a full-screen window at the dragging level (attempt 17).
        if scenario == "takeover" {
            #expect(outcome == .aborted(.mouseDrift(19)))
            expectRelease(poster, at: start)
        } else if ["image", "server", "approvedWeb", "pointer", "large", "dock", "slow"].contains(scenario) {
            #expect(outcome == .completed(cursor: end))
            expectRelease(poster, at: end, flags: .maskAlternate)
        } else if ["missing", "ambiguous", "ownAbove", "button", "web", "judgedButton", "timeout", "late"].contains(scenario) {
            // Nothing changed at the drop and no hand on the mouse, but the release could not be
            // proven safe: a refusal of the step (round 25), the drag cancelled at the grip.
            #expect(outcome == .aborted(.dropRefused), "\(scenario)")
            expectRelease(poster, at: start)
        } else {
            #expect(outcome == .aborted(.focusChanged), "\(scenario)")
            expectRelease(poster, at: start)
        }
    }

    @Test func parseDesktopAndDiffByID() throws {
        let row: [String: Any] = [
            kCGWindowNumber as String: UInt32(4), kCGWindowOwnerPID as String: pid_t(1),
            kCGWindowLayer as String: 0,
            kCGWindowBounds as String: CGRect(x: 120, y: 0, width: 80, height: 90).dictionaryRepresentation,
        ]
        var other = row
        other[kCGWindowNumber as String] = nil
        #expect(DragWindow.parse([other, row], at: end, dropPID: 1).isEmpty)
        let target = try #require(DragWindow.parse([other, row], at: start, dropPID: 2).first)
        #expect(DragWindow.parse([other, row], at: start, dropPID: 1).isEmpty)
        other = row
        other[kCGWindowLayer as String] = nil
        #expect(DragWindow.parse([other, row], at: start, dropPID: 1).isEmpty)
        other = row
        other[kCGWindowOwnerPID as String] = nil
        #expect(DragWindow.parse([other, row], at: start, dropPID: 1).isEmpty)
        #expect(target.alpha == 1)
        #expect(DragWindow.parse([[:], row], at: end, dropPID: 1).isEmpty)
        #expect(DragWindow.parse([[kCGWindowAlpha as String: 0.0], row], at: end, dropPID: 1) == [target])
        let image = DragWindow(id: 6, pid: 1, owner: "", layer: 500, bounds: target.bounds, alpha: 1)
        let delta = DragBaseline.delta([target], [image, target])
        #expect(delta.removed.isEmpty && delta.added == [image] && !delta.reordered)
        #expect(DragBaseline.delta([target, image], [image, target]).reordered)
    }

    @Test func spaceOnlyOverridesRisk() throws {
        let zone = try #require(FakeProbe(cursor: start).simulatedFocus)
        var hit = zone
        hit.name = "Trash"
        #expect(Drag.dropRefusal(hit, expected: zone, approved: true) == nil)
        hit.ownWindow = "other" as CFString
        #expect(Drag.dropRefusal(hit, expected: zone, approved: true) == .focusChanged)
    }

    @MainActor @Test func invalidGestureFixtures() async throws {
        let url = Repo.root.appendingPathComponent("shared/schemas/fixtures/drag_examples.json")
        let examples = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        for payload in examples["invalid_execute"] as! [[String: Any]] {
            let h = Harness()
            let data = try JSONSerialization.data(withJSONObject: payload)
            h.deliver(#"{"id":"e","ts":2,"type":"execute_step","payload":\#(String(decoding: data, as: UTF8.self))}"#)
            #expect(await h.waitUntil { h.sink.results.count == 1 })
            #expect(h.sink.results.first?.errorCode == .badRequest)
            #expect(h.actuator.performed.isEmpty)
        }
    }

    @Test(arguments: [5.5, 12.0])
    func shortDragPostsOnlyTheDrop(distance: Double) async {
        let probe = FakeProbe(cursor: start)
        let poster = RecordingPoster(probe: probe)
        var drag = step
        let drop = CGPoint(x: start.x, y: start.y - distance)
        drag.toX = drop.x
        drag.toY = drop.y
        let began = ContinuousClock.now
        let result = await InputActuator(poster: poster, probe: probe).perform(drag)
        #expect(ContinuousClock.now - began >= .milliseconds(160))
        #expect(result == .completed(cursor: drop))
        #expect(Array(poster.events.dropFirst(2).dropLast(2)) == [.leftDragged(drop, flags: .maskAlternate)])
        expectRelease(poster, at: drop, flags: .maskAlternate)
    }

    @Test(arguments: [false, true])
    func takeoverDuringPreRoll(escape: Bool) async {
        let probe = FakeProbe(cursor: start)
        let poster = RecordingPoster(probe: probe)
        poster.afterPost = { event in
            guard case .leftDragged = event else { return }
            if escape { probe.escape = true } else { probe.latch.move(dx: 19, dy: 0) }
        }
        let result = await InputActuator(poster: poster, probe: probe).perform(step)
        #expect(result == .aborted(escape ? .escape : .mouseDrift(19)))
        #expect(poster.events.count == 7) // modifier, press, one drag, cancellation and modifier up
        let release = Drag.release(start: start, end: end, flags: .maskAlternate, cancelled: true)
        #expect(release == [.key(code: KeyCodes.escape, down: true, flags: [], unicode: nil),
                            .key(code: KeyCodes.escape, down: false, flags: [], unicode: nil),
                            .mouseUp(.left, start, clickState: 1)])
        #expect(Array(poster.events.suffix(4).prefix(3)) == release)
        expectRelease(poster, at: start)
    }

    @Test func taskCancellationReleasesAtGrip() async {
        let probe = FakeProbe(cursor: start)
        let poster = RecordingPoster(probe: probe)
        poster.afterPost = { event in
            if case .mouseDown = event { withUnsafeCurrentTask { $0?.cancel() } }
        }
        let act = InputActuator(poster: poster, probe: probe)
        let outcome = await Task { await act.perform(step) }.value
        #expect(outcome == .aborted(.cancelled))
        expectRelease(poster, at: start)
    }

    @MainActor @Test func destructivePreviewAndMalformedStep() async {
        let h = Harness()
        h.deliver(#"{"id":"d","ts":1,"type":"flight_path_preview","payload":{"plan_id":"p","source":"compiled_skill","auto_confirm":true,"steps":[{"step_id":"s","index":1,"action":"drag","label":"Move to Bin","risk_level":"safe","x":10,"y":10,"to_x":120,"to_y":140}]}}"#)
        #expect(h.hotkeys.registered == [.space, .escape])
        h.pressSpace()
        #expect(h.sink.confirms.first?.heldFor == .destructive)
        h.deliver(#"{"id":"e","ts":2,"type":"execute_step","payload":{"plan_id":"p","step_id":"s","action":"drag","x":10,"y":10,"to_x":120,"to_y":140,"duration_ms":3001}}"#)
        #expect(await h.waitUntil { h.sink.results.count == 1 })
        #expect(h.sink.results.first?.errorCode == .badRequest)
        #expect(h.actuator.performed.isEmpty)
    }

    @MainActor @Test func capturesBothEnds() async {
        let h = Harness()
        h.core.toggleRecordingFromUser()
        h.core.noteTapEvent(TapEvent(id: 1, kind: .leftDown, location: start, timestamp: 1))
        h.core.noteTapEvent(TapEvent(id: 2, kind: .leftDragged, location: end, timestamp: 1.08))
        h.core.noteTapEvent(TapEvent(id: 3, kind: .leftUp, location: end, timestamp: 1.53))
        h.core.toggleRecordingFromUser()
        #expect(await h.waitUntil { h.sink.messages("recorded_action").count == 1 })
        guard case .recordedAction(let action) = h.sink.messages("recorded_action").first?.message else {
            Issue.record("missing drag")
            return
        }
        #expect(action.actionType == .drag && action.x == start.x && action.toX == end.x)
        #expect(action.axSelector != nil && action.toAXSelector != nil && action.toAXNode != nil)
    }

    @Test func timingAndApproval() {
        var s = step
        for ms in [99, 100, 450, 3000, 3001] {
            s.durationMs = ms
            #expect((StepValidator.problem(with: s) == nil) == (100...3000).contains(ms))
        }
        s.durationMs = 450
        s.holdMs = 1001
        #expect(StepValidator.problem(with: s) != nil)
        s.holdMs = 1000
        s.riskLevel = .destructive
        s.confirmed = true
        #expect(DestructiveGate.refusal(for: s, spaceApprovedPlans: []) == .destructiveNotConfirmed)
        #expect(DestructiveGate.refusal(for: s, spaceApprovedPlans: ["p"]) == nil)
        #expect(DestructiveGate.destructiveDrop("Recycle Bin"))
        var plan = PlanStep(stepID: "s", index: 1, x: -100, y: 10, toX: 150, toY: 40, durationMs: 450,
                            holdMs: 1000, action: .drag, label: "Clip", riskLevel: .destructive)
        plan.modifiers = [.alt]
        #expect(StepOrder.admit(s, remaining: [plan]) == 0)
        s.toX = 151
        #expect(StepOrder.admit(s, remaining: [plan]) == nil)
    }

    @Test(arguments: [false, true])
    func discardUnfinishedPress(escape: Bool) {
        var r = RecorderCore()
        r.start()
        _ = r.handle(TapEvent(id: 1, kind: .leftDown, location: start, timestamp: 1))
        _ = r.handle(TapEvent(id: 2, kind: .leftDragged, location: end, timestamp: 2))
        if escape {
            let cancel = r.handle(TapEvent(id: 3, kind: .keyDown, location: end, keyCode: KeyCodes.escape, timestamp: 3))
            #expect(cancel.finalized.isEmpty && cancel.discardedPressID == 1)
            #expect(r.handle(TapEvent(id: 4, kind: .leftUp, location: end, timestamp: 4)).finalized.isEmpty)
        }
        #expect(r.stop().isEmpty)
    }

    @Test func longRecordingAndLateDispatch() async {
        var r = RecorderCore()
        r.start()
        _ = r.handle(TapEvent(id: 1, kind: .leftDown, location: start, timestamp: 1))
        _ = r.handle(TapEvent(id: 2, kind: .leftDragged, location: end, timestamp: 2))
        let up = r.handle(TapEvent(id: 3, kind: .leftUp, location: end, timestamp: 5))
        #expect(up.finalized.first?.durationMs == 2200 && up.finalized.first?.holdMs == 1000)
        #expect(!Drag.valid(duration: 2201, hold: 201))
        #expect(Drag.valid(duration: 3000, hold: 200))
        let probe = FakeProbe(cursor: start)
        let poster = RecordingPoster(probe: probe)
        var press = PressJudgement(judged: nil, approved: false, pid: 1)
        let timing = StepTiming(SystemClock())
        press.timing = timing
        press.actBy = timing.received + 0.15
        let result = await InputActuator(poster: poster, probe: probe).perform(step, press: press)
        #expect(result == .aborted(.cancelled))
        #expect(!poster.events.contains { if case .key = $0 { return true }; return false })
        #expect(!poster.events.contains { if case .mouseDown = $0 { return true }; return false })
    }

    @Test func watchOnce() {
        for delta in [6.0, 6.1] {
            var r = RecorderCore()
            r.start()
            _ = r.handle(TapEvent(id: 1, kind: .leftDown, location: start, modifiers: [.shift], timestamp: 1))
            #expect(r.flushDue(now: 2).isEmpty)
            _ = r.handle(TapEvent(id: 2, kind: .leftDragged, location: end, isSynthetic: true, timestamp: 2))
            let stop = CGPoint(x: start.x + delta, y: start.y)
            let up = r.handle(TapEvent(id: 3, kind: .leftUp, location: stop, timestamp: 2.5))
            let events = up.finalized + r.stop()
            #expect(events.count == 1 && events.first?.actionType == (delta > 6 ? .drag : .click))
            #expect(events.first?.modifiers == [.shift])
            if delta > 6 {
                #expect(up.capture == .pointer(stop))
                #expect(events.first?.toX == stop.x && events.first?.dropEventID == 3)
            }
        }
    }
}
