import ApplicationServices
import Foundation
import Testing
@testable import HandiworkKit

@Suite struct ObservationBudgetTests {
    private final class Element: PageTreeElement {
        let role: String
        let childrenList: [Element]
        let delay: TimeInterval
        var reads = 0
        var searches = 0

        init(_ role: String, children: [Element] = [], delay: TimeInterval = 0) {
            self.role = role
            childrenList = children
            self.delay = delay
        }

        func snapshot() -> AXElementSnapshot {
            reads += 1
            if role == "stale" {
                _ = AXWalkBudget.checked(.invalidUIElement)
                return AXElementSnapshot(role: nil, hidden: true)
            }
            if delay > 0 { Thread.sleep(forTimeInterval: delay) }
            return AXElementSnapshot(role: role, frame: CGRect(x: 0, y: 0, width: 300, height: 100),
                                     focused: role == "AXTextField")
        }

        func children() -> [Element] {
            if role == "AXGroup" { AXWalkBudget.structural(AXWalkBudget.checked(.cannotComplete)) }
            return childrenList
        }
        func children(limit: Int) -> [Element] { Array(childrenList.prefix(limit)) }
        func webURL() -> String? { "https://example.org" }
        func originSnapshot() -> AXElementSnapshot {
            searches += 1
            return snapshot()
        }
    }

    @Test func walkKeepsCompletedSiblingsAndStopsBeforeOriginFallback() {
        let button = Element("AXButton")
        let slow = Element("AXGroup", delay: 0.08)
        let tail = Element("AXWebArea")
        let root = Element("AXWindow", children: [button, slow, tail])
        let snapshot = root.snapshot()
        let start = ContinuousClock.now
        let result = AXWalkBudget.$current.withValue(AXWalkBudget(until: start + .milliseconds(40))) {
            WindowPage.read(root, windowSnapshot: snapshot, maxDepth: 40, maxNodes: 600, originOnly: false)
        }
        #expect(result.tree.truncated)
        #expect(result.tree.nodes.map(\.role) == ["AXWindow", "AXButton"])
        #expect(result.tree.nodes.last?.parent == 0)
        #expect(result.origin == nil && root.searches == 0 && tail.reads == 0)
        #expect(ContinuousClock.now - start < .seconds(1))
    }

    @Test func originOnlySearchHasTheSameDeadline() {
        let tail = Element("AXWebArea")
        let root = Element("AXWindow", children: [Element("AXGroup", delay: 0.08), tail])
        let result = AXWalkBudget.$current.withValue(AXWalkBudget(until: .now + .milliseconds(40))) {
            WindowPage.read(root, windowSnapshot: root.snapshot(), maxDepth: 40, maxNodes: 600, originOnly: true)
        }
        #expect(result.tree.truncated && result.origin == nil && tail.searches == 0)
    }

    @Test func failedRemoteReadStopsOnlyItsOwnWalk() {
        AXWalkBudget.$current.withValue(AXWalkBudget(until: .now + .seconds(2))) {
            _ = AXWalkBudget.checked(.attributeUnsupported)
            #expect(!AXWalkBudget.exhausted)
            _ = AXWalkBudget.checked(.cannotComplete)
            #expect(!AXWalkBudget.exhausted)
            _ = AXWalkBudget.checked(.invalidUIElement)
            _ = AXWalkBudget.checked(.cannotComplete)
            _ = AXWalkBudget.checked(.cannotComplete)
            #expect(!AXWalkBudget.exhausted) // the windows-list fallback can still run
            _ = AXWalkBudget.checked(.success)
            for _ in 0..<3 { _ = AXWalkBudget.checked(.cannotComplete) }
            let node = Element("AXWindow")
            let part = AXTreeBuilder.build(roots: [(node, .window)], maxDepth: 40, maxNodes: 600)
            #expect(part.truncated && node.reads == 0)
        }
        #expect(!AXWalkBudget.exhausted)
    }

    @Test func staleChildDoesNotHideLaterSiblings() {
        let root = Element("AXWindow", children: [Element("stale"), Element("AXButton")])
        AXWalkBudget.$current.withValue(AXWalkBudget(until: .now + ObservationLimit.walk)) {
            let part = AXTreeBuilder.build(roots: [(root, .window)], maxDepth: 40, maxNodes: 600)
            #expect(!part.truncated && part.nodes.map(\.role) == ["AXWindow", "AXButton"])
            func stalled() -> AXError {
                Thread.sleep(forTimeInterval: 0.12)
                return .cannotComplete
            }
            _ = AXWalkBudget.checked(stalled())
            #expect(AXWalkBudget.exhausted)
        }
    }

    @Test func largeResponsiveWindowHasItsOwnBudget() {
        // Preserve 599 × 3.5 ms of simulated AX work. Hundreds of short system sleeps can
        // round up past the walk deadline on a loaded CI VM. Pay the same delay in batches.
        let buttons = (1..<600).map { index in
            let batch = index % 30 == 0 ? 30 : (index == 599 ? 29 : 0)
            return Element("AXButton", delay: Double(batch) * 0.0035)
        }
        let root = Element("AXWindow", children: buttons)
        AXWalkBudget.$current.withValue(AXWalkBudget(until: .now + ObservationLimit.walk)) {
            let part = AXTreeBuilder.build(roots: [(root, .window)], maxDepth: 40, maxNodes: 600)
            #expect(!part.truncated && part.nodes.count == 600)
        }
        #expect(LiveAXElement.passive.contains("AXScrollArea"))
        #expect(!LiveAXElement.passive.contains("AXButton"))
    }

    @Test func structuralFailureIsStickyWithoutLosingSiblings() {
        AXWalkBudget.$current.withValue(AXWalkBudget(until: .now + .seconds(1))) {
            AXWalkBudget.structural(.attributeUnsupported)
            AXWalkBudget.structural(.invalidUIElement, required: true)
            #expect(!AXWalkBudget.incomplete)
            let root = Element("AXWindow", children: [Element("AXGroup"), Element("AXButton")])
            let part = AXTreeBuilder.build(roots: [(root, .window)], maxDepth: 40, maxNodes: 600)
            #expect(part.truncated && !AXWalkBudget.exhausted && part.nodes.last?.role == "AXButton")
        }
        for error in [AXError.cannotComplete, .failure, .noValue] {
            AXWalkBudget.$current.withValue(AXWalkBudget(until: .now + .seconds(1))) {
                AXWalkBudget.structural(error, required: true)
                let menu = AXTreeBuilder.build(roots: [(Element("AXMenuBar"), .menuBar)], maxDepth: 40, maxNodes: 600)
                #expect(menu.truncated && !menu.nodes.isEmpty)
            }
        }
    }

    @Test func optionalMetadataFailuresKeepIndependentlyIdentifiedControls() {
        func read(_ role: String, _ field: String, _ error: AXError, _ name: String,
                  _ value: String, incomplete: Bool) {
            AXWalkBudget.$current.withValue(AXWalkBudget(until: .now + .seconds(1))) {
                var status = error
                let failed = AXValueCreate(.axError, &status)!
                let values = LiveAXElement.decode([kAXRoleAttribute, field, name], raw: [
                    role as CFString, failed, value as CFString,
                ])
                #expect(values?.count == 3)
                #expect(values?[1] == nil)
                #expect(AXValueText.string(values?[2]) == value)
                #expect(AXWalkBudget.incomplete == incomplete)
            }
        }
        read("AXButton", kAXSubroleAttribute, .failure, kAXDescriptionAttribute, "Mode", incomplete: false)
        read("AXTextArea", kAXDescriptionAttribute, .failure, kAXIdentifierAttribute, "First Text View", incomplete: false)
        read("AXButton", kAXSubroleAttribute, .failure, kAXDescriptionAttribute, " ", incomplete: true)
        read("AXTextArea", kAXDescriptionAttribute, .failure, kAXIdentifierAttribute, "", incomplete: true)
        read("AXButton", kAXSubroleAttribute, .cannotComplete, kAXDescriptionAttribute, "Mode", incomplete: true)
        read("AXButton", kAXEnabledAttribute, .failure, kAXDescriptionAttribute, "Mode", incomplete: true)
        read("AXButton", kAXDescriptionAttribute, .failure, kAXIdentifierAttribute, "id", incomplete: true)
        for role in ["AXWindow", "AXSheet", "AXTextArea", "AXTextField", "AXSecureTextField"] {
            read(role, kAXSubroleAttribute, .failure, kAXDescriptionAttribute, "Control", incomplete: true)
        }
    }

    @Test func malformedAttributeBatchesStillFailClosed() {
        AXWalkBudget.$current.withValue(AXWalkBudget(until: .now + .seconds(1))) {
            _ = LiveAXElement.decode(LiveAXElement.attributes, raw: ["AXButton" as CFString])
            #expect(AXWalkBudget.incomplete)
        }
        AXWalkBudget.$current.withValue(AXWalkBudget(until: .now + .seconds(1))) {
            var error = AXError.failure
            _ = LiveAXElement.decode([kAXRoleAttribute], raw: [AXValueCreate(.axError, &error)!])
            #expect(AXWalkBudget.incomplete)
        }
    }

    @Test func combinedWindowAndMenusFit() {
        let root = Element("AXWindow", children: (1..<599).map { _ in Element("AXButton") } + [Element("AXTextField")])
        let menu = Element("AXMenuBar", children: [Element("AXMenuBarItem")])
        let limit = ObserveRequestPayload.defaultMaxNodes
        let win = AXTreeBuilder.build(roots: [(root, .window)], maxDepth: 40, maxNodes: limit)
        let bar = AXTreeBuilder.build(roots: [(menu, .menuBar)], maxDepth: 40, maxNodes: limit / 2)
        let part = AXInspector.combine(window: win, menu: bar, maxNodes: limit)
        let limited = AXInspector.combine(window: win, menu: bar, maxNodes: 601)
        #expect(limited.truncated && limited.nodes.count == 601 && limited.nodes.last?.role == "AXMenuBarItem")
        #expect(!part.truncated && part.nodes.count == 602 && part.nodes[599].focused == true)
    }

    @Test func identifierMustNotDisappear() {
        let named = FieldIdentityTests.field("old")
        let anonymous = FieldIdentityTests.field("new", identifier: nil)
        #expect(!UnreportedFieldFocus.sameField(anonymous, as: named))
        #expect(!UnreportedFieldFocus.sameField(named, as: anonymous))
    }

    @MainActor
    @Test func worseRetryPreservesFirstPanel() async {
        let app = SystemObservationService.FrontApp(pid: 7, bundleID: "editor", name: nil)
        let first = Self.panel("AXSheet", ready: false)
        var ready = Self.panel("AXSheet", ready: true)
        ready.truncated = true
        #expect(!SystemObservationService.needsSettle(ready))
        var calls = 0
        let result = await SystemObservationService.settledTree(app: app, includeTree: true, until: .now + .seconds(1)) {
            calls += 1
            var empty = first
            empty.nodes = [AXNode(idx: 0, parent: -1, depth: 0, role: "AXWindow")]
            empty.truncated = true
            return calls == 1 ? first : empty
        }
        #expect(calls == 2 && result?.nodes == first.nodes && result?.truncated == true)
    }

    private static let request = #"{"id":"old","ts":1,"type":"observe_request","payload":{"include":["ax_tree"]}}"#

    @MainActor
    @Test(arguments: [InvokeMode.explain, .guide, .recordStart, .recordStop, .act])
    func invokeDuringPreviewDoesNotSupersedeCapture(mode: InvokeMode) async throws {
        let h = Harness()
        h.deliver(Self.request)
        try #require(await h.waitUntil { h.latestID != nil })
        let id = try #require(h.latestID)
        h.deliver(previewJSON(), observationID: id)
        await h.core.invoke(mode: mode, prompt: "test")
        h.deliver(previewJSON(plan: "next"), observationID: id)
        h.pressSpace()
        #expect(h.sink.confirms.last?.planID == "next")
        #expect(h.sink.confirms.last?.approved == true)
    }

    @MainActor
    @Test func overlappingIdleActsReserveOneCapture() async throws {
        let h = Harness()
        h.observer.beforeObservation = {
            h.observer.beforeObservation = nil
            await h.core.invoke(mode: .act, prompt: "second")
        }
        await h.core.invoke(mode: .act, prompt: "first")
        let acts = h.sink.sent.compactMap { envelope -> UserInvokePayload? in
            if case .userInvoke(let payload) = envelope.message { return payload }
            return nil
        }
        #expect(acts.map(\.prompt) == ["second", "first"])
        #expect(acts.first?.observation == nil)
        let id = try #require(acts.last?.observation?.observationID)
        h.deliver(previewJSON(), observationID: id)
        h.pressSpace()
        #expect(h.sink.confirms.last?.approved == true)
    }

    @MainActor
    @Test func cancelledActReleasesReservation() async throws {
        let h = Harness()
        h.deliver(Self.request)
        try #require(await h.waitUntil { h.latestID != nil })
        let id = try #require(h.latestID)
        h.observer.beforeObservation = { withUnsafeCurrentTask { $0?.cancel() } }
        await Task { await h.core.invoke(mode: .act, prompt: "test") }.value
        #expect(h.sink.messages("user_invoke").isEmpty)
        h.deliver(previewJSON(), observationID: id)
        h.pressSpace()
        #expect(h.sink.confirms.last?.approved == true)
    }

    @MainActor
    @Test func lateObservationCannotChangeTheNewerApp() async throws {
        let h = Harness()
        var resume: CheckedContinuation<Void, Never>?
        h.observer.observedPID = 2
        h.observer.beforeObservation = {
            await withCheckedContinuation { resume = $0 }
        }
        h.deliver(Self.request)
        try #require(await h.waitUntil { resume != nil })
        h.observer.beforeObservation = nil
        h.observer.observedPID = 1
        h.deliver(Self.request.replacingOccurrences(of: "old", with: "new"))
        try #require(await h.waitUntil { h.sink.messages("observation").count == 1 })
        guard case .observation(let look) = h.sink.sent.last?.message else { Issue.record("missing observation"); return }
        let consumedID = try #require(look.observationID)
        resume?.resume()
        try #require(await h.waitUntil { h.sink.messages("observation").count == 2 })
        h.deliver(previewJSON(), observationID: consumedID)
        h.pressSpace()
        h.deliver(stepJSON(), observationID: consumedID)
        try #require(await h.waitUntil { !h.sink.results.isEmpty })
        #expect(h.sink.results.first?.ok == true)
    }

    @MainActor
    @Test(arguments: [true, false])
    func pendingSampleBeforeFirstPreview(discard: Bool) async throws {
        let h = Harness()
        h.deliver(Self.request)
        try #require(await h.waitUntil { h.latestID != nil })
        let consumed = try #require(h.latestID)
        var resume: CheckedContinuation<Void, Never>?
        h.observer.beforeObservation = {
            await withCheckedContinuation { resume = $0 }
        }
        h.deliver(Self.request.replacingOccurrences(of: "old", with: "pending"))
        try #require(await h.waitUntil { resume != nil })
        let preview = discard ? previewJSON().replacingOccurrences(
            of: #""steps":"#, with: #""discarded_request_ids":["pending"],"steps":"#
        ) : previewJSON()
        h.deliver(preview, observationID: consumed)
        resume?.resume()
        try #require(await h.waitUntil { h.sink.messages("observation").count == 2 })
        if discard { h.pressSpace() }
        #expect(h.sink.confirms.last?.approved == discard)
        if discard {
            // Late completion cannot resurrect the discarded handle.
            h.deliver(previewJSON(plan: "late"), observationID: h.latestID)
            #expect(h.sink.confirms.last?.planID == "late")
            #expect(h.sink.confirms.last?.reason == .cleared)
        }
    }

    @MainActor
    @Test func abandonedLatestCaptureDoesNotRebind() async throws {
        let h = Harness()
        h.deliver(Self.request)
        try #require(await h.waitUntil { h.sink.messages("observation").count == 1 })
        guard case .observation(let look) = h.sink.sent.last?.message else { Issue.record("missing look"); return }
        let consumedID = try #require(look.observationID)
        h.observer.observedPID = 2
        h.deliver(Self.request.replacingOccurrences(of: "old", with: "late"))
        try #require(await h.waitUntil { h.sink.messages("observation").count == 2 })
        h.deliver(previewJSON(), observationID: consumedID)
        h.pressSpace()
        h.deliver(stepJSON(), observationID: consumedID)
        try #require(await h.waitUntil { !h.sink.results.isEmpty })
        #expect(h.sink.results.first?.ok == true)
    }

    @MainActor
    @Test(arguments: ["type", "hotkey"], ["capture", "app", "window", "missing", "stale", "newer"])
    func keyboardBinding(action: String, change: String) async throws {
        let h = Harness()
        if change == "capture" { h.observer.observedPID = 2 }
        func look(_ number: Int) async throws -> String {
            h.deliver(Self.request.replacingOccurrences(of: "ax_tree", with: "window"))
            try #require(await h.waitUntil { h.sink.messages("observation").count == number })
            return try #require(h.latestID)
        }
        let old = try await look(1)
        let id = try await look(2)
        let extra = action == "type" ? #","text":"hello""# : #","key":"a","modifiers":["cmd"]"#
        let plan = previewJSON(risks: [.safe])
            .replacingOccurrences(of: #""x":428,"y":318"#, with: #""x":null,"y":null"#)
            .replacingOccurrences(of: #""action":"click""#, with: #""action":"\#(action)"\#(extra)"#)
        h.deliver(plan, observationID: id)
        if change == "capture" {
            #expect(h.sink.confirms.last?.approved == false)
            return
        }
        h.pressSpace()
        try #require(h.sink.confirms.last?.approved == true)
        if change == "app" {
            h.probe.simulatedFocus = InputFocus(pid: 2, window: "window" as CFString,
                                                field: "field" as CFString, recordable: true)
        }
        if change == "window" {
            h.probe.simulatedFocus = InputFocus(pid: 1, window: "sheet" as CFString,
                                                field: "field" as CFString, recordable: true)
        }
        var echoed: String? = id
        if change == "stale" { echoed = old }
        if change == "missing" { echoed = nil }
        if change == "newer" { echoed = try await look(3) }
        h.deliver(stepJSON(action: action, extra: extra), observationID: echoed)
        try #require(await h.waitUntil { !h.sink.results.isEmpty })
        #expect(h.sink.results.first?.ok == false && h.actuator.performed.isEmpty)
    }

    @MainActor
    @Test(arguments: ["latest", "timeout", "stale", "wrongDiscard", "retired"])
    func hoverSamplingThenDrag(_ scenario: String) async throws {
        let h = Harness()
        func look(_ n: Int) async throws -> String {
            let include = n == 2 ? #""window""# : #""ax_tree","window","crop""#
            h.deliver(#"{"id":"r\#(n)","ts":1,"type":"observe_request","payload":{"include":[\#(include)]}}"#)
            try #require(await h.waitUntil { h.sink.messages("observation").count == n })
            return try #require(h.latestID)
        }
        let initial = try await look(1)
        let hover = #"{"id":"hover","ts":1,"type":"flight_path_preview","payload":{"plan_id":"p1","source":"hybrid_vlm","steps":[{"step_id":"s11","index":11,"x":339.2,"y":532.384,"action":"hover","duration_ms":300,"label":"Reveal","risk_level":"safe"}]}}"#
        h.deliver(hover, observationID: initial)
        h.pressSpace()
        let fresh = try await look(2)
        h.deliver(stepJSON(step: "s11", action: "hover", extra: #","x":339.2,"y":532.384,"duration_ms":300"#),
                  observationID: fresh)
        try #require(await h.waitUntil { h.sink.results.first?.ok == true })
        for n in 3...7 { _ = try await look(n) }
        let consumed = try await look(8)
        let final = try await look(9)
        let discard = switch scenario {
        case "timeout", "retired": #"["r9"]"#
        case "wrongDiscard": #"["r7"]"#
        default: "[]"
        }
        let drag = #"{"id":"drag","ts":2,"type":"flight_path_preview","payload":{"plan_id":"p2","source":"hybrid_vlm","discarded_request_ids":\#(discard),"steps":[{"step_id":"s12","index":12,"x":334.8,"y":534,"bbox":{"x":328,"y":526.8,"w":13.6,"h":14.4},"action":"drag","to_x":286.72,"to_y":533.2,"duration_ms":450,"hold_ms":80,"label":"Drag","risk_level":"caution"}]}}"#
        h.deliver(drag, observationID: ["latest", "retired"].contains(scenario) ? final : consumed)
        let valid = ["latest", "timeout"].contains(scenario)
        if valid { h.pressSpace() }
        #expect(h.sink.confirms.last?.planID == "p2")
        #expect(h.sink.confirms.last?.approved == valid)
    }

    @MainActor
    @Test(arguments: ["menu", "risk", "completed", "waiting", "stale", "latest"])
    func replacementPreview(_ scenario: String) async throws {
        let h = Harness()
        h.deliver(Self.request)
        try #require(await h.waitUntil { h.latestID != nil })
        let id = try #require(h.latestID)
        h.deliver(previewJSON(), observationID: id)
        if scenario != "waiting" { h.pressSpace() }
        if scenario == "completed" {
            h.deliver(stepJSON(), observationID: id)
            try #require(await h.waitUntil { h.sink.results.first?.ok == true })
        }
        let risks: [RiskLevel] = scenario == "risk" ? [.destructive] : [.safe, .safe]
        var replacement = previewJSON(plan: "replacement", risks: risks)
        if scenario == "menu" {
            replacement = replacement.replacingOccurrences(
                of: #""index":1,"x":428,"y":318,"bbox":null,"action":"click""#,
                with: #""index":1,"x":null,"y":null,"bbox":null,"action":"hotkey","key":"escape""#)
        }
        if scenario == "stale" || scenario == "latest" {
            h.deliver(Self.request)
            try #require(await h.waitUntil { h.latestID != id })
        }
        h.deliver(replacement, observationID: scenario == "latest" ? h.latestID : id)
        #expect(h.core.spaceApprovedPlans.isEmpty)
        let valid = scenario != "completed" && scenario != "stale"
        if valid { h.pressSpace() }
        #expect(h.sink.confirms.last?.planID == "replacement")
        #expect(h.sink.confirms.last?.approved == valid)
    }

    @MainActor
    @Test(arguments: ["fresh", "transient", "foreign"])
    func clickThenType(_ scenario: String) async throws {
        let h = Harness()
        h.deliver(Self.request)
        try #require(await h.waitUntil { h.latestID != nil })
        let first = try #require(h.latestID)
        let plan = previewJSON().replacingOccurrences(
            of: #""index":2,"x":428,"y":318,"bbox":null,"action":"click""#,
            with: #""index":2,"x":null,"y":null,"bbox":null,"action":"type","text":"abc""#)
        h.deliver(plan, observationID: first)
        h.pressSpace()
        let probe = h.probe
        let original = probe.simulatedFocus
        probe.simulatedFocus = nil
        probe.unreadablePointReads = 1
        probe.onPointRead = { _ in probe.simulatedFocus = original; return nil }
        h.deliver(stepJSON(), observationID: first)
        try #require(await h.waitUntil { h.sink.results.first?.ok == true })
        if scenario == "transient" {
            probe.simulatedFocus = nil
            probe.onFocusRead = { n in if n >= 3 { probe.simulatedFocus = original } }
        } else {
            probe.simulatedFocus = InputFocus(pid: scenario == "foreign" ? 2 : 1,
                                              window: "Untitled" as CFString, field: "new" as CFString, recordable: true)
            if scenario == "fresh" {
                h.deliver(Self.request)
                try #require(await h.waitUntil { h.latestID != first })
            }
        }
        h.deliver(stepJSON(id: "e2", step: "s2", action: "type", extra: #","text":"abc""#), observationID: h.latestID)
        try #require(await h.waitUntil { h.sink.results.count == 2 })
        #expect(h.sink.results.last?.ok == (scenario != "foreign"))
        probe.onPointRead = nil
        probe.onFocusRead = nil
    }

    @MainActor
    @Test func nativeRequiresCaptureBeforeFirstPreview() {
        let h = Harness()
        #if DEBUG
        h.core.simulateWithoutSensor = false
        #endif
        h.deliver(previewJSON())
        #expect(h.sink.confirms.last?.approved == false)
    }

    @MainActor
    @Test(arguments: ["before", "after", "differentWindow"])
    func gestureCaptureSequence(_ when: String) async throws {
        let h = Harness()
        h.deliver(Self.request)
        try #require(await h.waitUntil { h.latestID != nil })
        let id = try #require(h.latestID)
        let hover = previewJSON(risks: [.safe]).replacingOccurrences(of: "click", with: "hover")
        h.deliver(hover, observationID: id)
        if when != "before" { h.pressSpace() }
        if when == "differentWindow" {
            h.probe.simulatedFocus = InputFocus(pid: 1, window: "sheet" as CFString,
                                                field: "field" as CFString, recordable: true)
        }
        h.deliver(Self.request.replacingOccurrences(of: "ax_tree", with: "window"))
        try #require(await h.waitUntil { h.latestID != id })
        if when == "before" { h.pressSpace() }
        try #require(h.sink.confirms.last?.approved == true)
        h.deliver(stepJSON(action: "hover"), observationID: h.latestID)
        try #require(await h.waitUntil { !h.sink.results.isEmpty })
        #expect(h.sink.results.first?.ok == (when == "after"))
        #expect(h.actuator.performed.count == (when == "after" ? 1 : 0))
    }

    @MainActor
    @Test(arguments: ["missing", "cleared", "older", "otherWindow"])
    func invalidPreview(_ scenario: String) async throws {
        let h = Harness()
        h.deliver(Self.request)
        try #require(await h.waitUntil { h.latestID != nil })
        let old = try #require(h.latestID)
        if scenario == "older" {
            h.deliver(Self.request)
            try #require(await h.waitUntil { h.latestID != old })
            h.deliver(previewJSON(plan: "new"), observationID: h.latestID)
            h.pressSpace()
            try #require(h.sink.confirms.last?.approved == true)
        }
        if scenario == "cleared" {
            h.deliver(#"{"id":"clr","ts":1,"type":"clear_overlay","payload":{"what":"flight_path"}}"#)
        }
        if scenario == "otherWindow" {
            h.probe.simulatedFocus = InputFocus(pid: 1, window: "other" as CFString,
                                                field: "field" as CFString, recordable: true)
        }
        h.deliver(previewJSON(), observationID: scenario == "missing" ? nil : old)
        #expect(h.sink.confirms.last?.approved == false && h.actuator.performed.isEmpty)
    }

    @MainActor
    @Test func blockedFocusDoesNotBlockNextRead() async throws {
        let h = Harness()
        let release = DispatchSemaphore(value: 0)
        defer { release.signal() }
        let calls = CallCount()
        h.probe.onFocusRead = { n in
            calls.record()
            if n == 1 { _ = release.wait(timeout: .now() + 3) }
        }
        h.observer.beforeObservation = { #expect(calls.value == 0) }
        h.deliver(Self.request)
        try #require(await h.waitUntil { h.sink.messages("observation").count == 1 })
        h.observer.beforeObservation = nil
        h.deliver(Self.request.replacingOccurrences(of: "old", with: "new"))
        try #require(await h.waitUntil { h.sink.messages("observation").count == 2 })
        #expect(calls.value == 2)
    }

    @MainActor
    @Test func activationChangesReachSameProbeQueue() async {
        let tracker = FrontmostTracker()
        let queue = StepProbe()
        let probe = FakeProbe()
        for pid: pid_t in [42, 66] {
            tracker.update(pid)
            let received = await queue.read(probe) { _ in tracker.pid } ?? nil
            #expect(received == pid)
        }
    }

    @MainActor
    @Test func observationStagesShareOneDeadline() async {
        let deadline = ContinuousClock.now + .milliseconds(30)
        let late = await ObservationLimit.run(until: deadline) {
            try? await Task.sleep(for: .seconds(2))
            return 1
        }
        let skipped = await ObservationLimit.run(until: deadline) { 2 }
        #expect(late == nil && skipped == nil)
        #expect(ContinuousClock.now < deadline + .seconds(1))
        #expect(ObservationLimit.work <= .seconds(9))
    }

    private static func panel(_ role: String, ready: Bool) -> AXTree {
        let frame = IPCRect(x: 287, y: 136, w: 450, h: 258)
        var nodes = [AXNode(idx: 0, parent: -1, depth: 0, role: role,
                            subrole: role == "AXWindow" ? "AXDialog" : nil, frame: frame)]
        if ready {
            nodes += [AXNode(idx: 1, parent: 0, depth: 1, role: "AXGroup"),
                      AXNode(idx: 2, parent: 1, depth: 2, role: "AXTextField", frame: frame)]
        }
        nodes.append(AXNode(idx: nodes.count, parent: -1, depth: 0, role: "AXMenuBar"))
        return AXTree(bundleID: "editor", appName: nil, pid: 7, windowTitle: nil,
                      windowFrame: frame, nodes: nodes, truncated: false)
    }

    @MainActor
    @Test(arguments: ["AXSheet", "AXWindow"])
    func appearingSheetGetsOneSettledRead(_ role: String) async {
        let app = SystemObservationService.FrontApp(pid: 7, bundleID: "editor", name: nil)
        var calls = 0
        let tree = await SystemObservationService.settledTree(app: app, includeTree: true, until: .now + .seconds(2)) {
            calls += 1
            return Self.panel(role, ready: calls == 2)
        }
        #expect(calls == 2 && tree == Self.panel(role, ready: true))
        #expect(!SystemObservationService.needsSettle(Self.panel(role, ready: true)))
    }

    @MainActor
    @Test func noPermissionIsDistinctFromAnUnresponsiveService() async {
        let app = SystemObservationService.FrontApp(pid: 7, bundleID: "editor", name: nil)
        let denied = await SystemObservationService.settledTree(app: app, includeTree: true, until: .now + .seconds(1)) { nil }
        #expect(denied == nil)
        let start = ContinuousClock.now
        let late = await SystemObservationService.settledTree(app: app, includeTree: true, until: start + .milliseconds(20)) {
            // Deliberately ignore cancellation, like an AX read already in the remote service.
            await withCheckedContinuation { continuation in
                DispatchQueue.global().asyncAfter(deadline: .now() + 2) { continuation.resume() }
            }
            return Self.panel("AXWindow", ready: true)
        }
        #expect(ContinuousClock.now - start < .seconds(1))
        #expect(late?.truncated == true && late?.nodes.isEmpty == true && late?.bundleID == "editor")
    }

    @MainActor
    @Test func observationTimingLine() {
        struct Clock: DaemonClock {
            func now() -> TimeInterval { 0 }
            func sleep(_ seconds: TimeInterval) async {}
        }
        let timing = ObservationTiming(Clock())
        timing.focus = 7
        timing.ax = 42
        timing.capture = 30
        timing.retries = 1
        timing.settle = 150
        var tree = Self.panel("AXWindow", ready: true)
        tree.truncated = true
        let line = timing.line("req-1", tree: tree, encode: 3)
        #expect(line == "observation req-1 ms durations focus=7 ax=42 nodes=4 depth=2 truncated=true settle=150 retries=1 capture=30 encode=3 total=0 focusTimeout=false")
    }
}
