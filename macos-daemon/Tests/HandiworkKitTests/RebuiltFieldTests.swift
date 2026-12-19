import CoreGraphics
import Foundation
import Testing
@testable import HandiworkKit

@MainActor
@Suite struct RebuiltFieldTests {
    @Test func selectAllCarriesTheMarkerExcludedByTheTakeoverTap() throws {
        // Construct the real CGEvents without posting any input.
        for code in [KeyCodes.modifierKey(.cmd), CGKeyCode(0)] {
            for down in [true, false] {
                let key = SyntheticEvent.key(code: code, down: down, flags: .maskCommand, unicode: nil)
                let event = try #require(CGEventPoster.makeEvent(key))
                #expect(event.getIntegerValueField(.eventSourceUserData) == handiworkSyntheticEventMarker)
            }
        }
    }

    @Test func verifiedNamedFieldMustAlsoBeTheClickedOne() throws {
        let clicked = FieldIdentityTests.field("first", identifier: "shipping", description: "Address")
        let hit = FieldIdentityTests.field("second", identifier: "billing", description: "Address")
        let verified = FieldIdentity(try #require(hit.node))
        #expect(!UnreportedFieldFocus.sameField(hit, as: clicked))
        #expect(!UnreportedFieldFocus.matches(hit, clicked: clicked, verified: verified))
    }

    @Test func rebuiltCaretSurvivesThreeRealChunks() async throws {
        var original = FieldIdentityTests.field("old", identifier: nil, description: nil)
        original.enabled = true
        var rebuilt = FieldIdentityTests.field("new", identifier: nil, description: nil)
        rebuilt.enabled = true
        let window = UnreportedFocusTests.window
        let caret = ClickedCaret(point: CGPoint(x: 920, y: 110), field: original, inputs: 0)
        let verified = FieldIdentity(try #require(original.node))
        let result = await FieldIdentityTests().typeInChunks(from: window, then: window, field: verified,
                                                             caret: caret, pointThen: rebuilt)
        #expect(result.0 == .completed(cursor: .zero) && result.1 == 3)
    }

    @Test(arguments: [true, false])
    func typedTabRequiresTheOriginalFocusBeforeMoreText(moves: Bool) async {
        let probe = FakeProbe()
        let field = FieldIdentityTests.field("first")
        probe.simulatedFocus = field
        let poster = RecordingPoster(probe: probe)
        poster.afterPost = { [probe] event in
            if moves, case .key(_, true, _, "\t") = event {
                // Deliver the AX change independently of the test suite's busy main actor.
                let change = DispatchSemaphore(value: 0)
                DispatchQueue.global().asyncAfter(deadline: .now() + .milliseconds(32)) { change.signal() }
                probe.onFocusRead = { [weak probe] _ in
                    if change.wait(timeout: .now()) == .success {
                        probe?.simulatedFocus = FieldIdentityTests.field("other")
                    }
                }
            }
        }
        let step = ExecuteStepPayload(planID: "p", stepID: "s", action: .type, text: "EMBER\t ")
        let result = await InputActuator(poster: poster, probe: probe).perform(step, focus: field)
        let typed = poster.events.compactMap { event -> String? in
            if case .key(_, true, _, let text) = event { return text }
            return nil
        }
        #expect(typed == (moves ? ["EMBER", "\t"] : ["EMBER", "\t", " "]))
        #expect(result == (moves ? .aborted(.focusChanged) : .completed(cursor: .zero)))
    }

    enum Change: CaseIterable { case rebuilt, moved, resized, otherField, role, disabled, physical, beforeSelect, tab, typedTab, window, noProof }

    @Test(arguments: Change.allCases)
    func clickSelectAllAndType(_ change: Change) async {
        let h = Harness { $0.editableWait = 0.05 }
        let rect = CGRect(x: 78, y: 372, width: 339, height: 91)
        let identity = FieldIdentity(role: "AXTextField", frame: IPCRect(rect))
        func box(_ ref: String, _ frame: CGRect, role: String = "AXTextField", enabled: Bool = true) -> InputFocus {
            InputFocus(pid: 1, window: "window" as CFString, field: ref as CFString, recordable: true,
                       role: role, editable: true, frame: frame, ownWindow: "window" as CFString, enabled: enabled,
                       node: AXNode(role: role, frame: IPCRect(frame)))
        }
        h.probe.simulatedFocus = UnreportedFocusTests.window
        h.probe.simulatedPointFocus = box("original", rect)
        func run(_ plan: String, _ step: String) async -> Bool {
            let confirms = h.sink.confirms.count, results = h.sink.results.count
            h.deliver(plan)
            #expect(await h.waitUntil { h.sink.confirms.count > confirms })
            h.deliver(step)
            #expect(await h.waitUntil { h.sink.results.count == results + 1 })
            return h.sink.results.last?.ok == true
        }
        func perform(_ id: String, _ action: String, _ extra: String) async -> Bool {
            let step = #"{"step_id":"s1","index":1,"bbox":null,"action":"\#(action)","label":"edit","risk_level":"safe"\#(extra)}"#
            let plan = #"{"id":"prev-\#(id)","ts":1,"type":"flight_path_preview","payload":{"plan_id":"\#(id)","source":"compiled_skill","estimated_ms":300,"auto_confirm":true,"steps":[\#(step)]}}"#
            return await run(plan, stepJSON(plan: id, step: "s1", action: action, confirmed: false, extra: extra))
        }
        #expect(await perform("c", "click", #","x":231,"y":385"#))
        let key = change == .tab ? #","key":"tab","modifiers":[]"# : #","key":"a","modifiers":["cmd"]"#
        if change == .beforeSelect {
            h.probe.latch.input()
            let count = h.actuator.performed.count
            #expect(await perform("k", "hotkey", key) == false)
            #expect(h.actuator.performed.count == count)
            return
        }
        #expect(await perform("k", "hotkey", key))
        let rebuilt = box("rebuilt", rect)
        let other = box("other", CGRect(x: 210, y: 375, width: 90, height: 25))
        h.probe.simulatedPointFocus = rebuilt
        switch change {
        case .moved: h.probe.simulatedPointFocus = box("rebuilt", rect.offsetBy(dx: 0.5, dy: 0))
        case .resized: h.probe.simulatedPointFocus = box("rebuilt", rect.insetBy(dx: 0.25, dy: 0))
        case .otherField: h.probe.simulatedPointFocus = other
        case .role: h.probe.simulatedPointFocus = box("rebuilt", rect, role: "AXTextArea")
        case .disabled: h.probe.simulatedPointFocus = box("rebuilt", rect, enabled: false)
        case .physical: h.probe.latch.input()
        case .typedTab:
            h.probe.simulatedPointFocus = box("original", rect)
            #expect(await perform("tab", "type", #","text":"\t""#))
        case .window:
            h.probe.simulatedFocus = InputFocus(pid: 1, window: "other" as CFString, field: "other" as CFString,
                                                 recordable: true, role: "AXWindow", editable: false)
        default: break
        }
        let count = h.actuator.performed.count
        let ok = await run(FieldIdentityTests.typePlan, FieldIdentityTests.typeStep(change == .noProof ? nil : identity))
        #expect(ok == (change == .rebuilt))
        #expect(h.actuator.performed.count == count + (change == .rebuilt ? 1 : 0))
        if change == .rebuilt {
            let caret = h.actuator.focuses.last??.caret
            #expect(caret?.holds(rebuilt, verified: identity) == true)
            #expect(caret?.holds(other, verified: identity) == false)
            #expect(caret?.holds(rebuilt) == false)
        }
    }
}
