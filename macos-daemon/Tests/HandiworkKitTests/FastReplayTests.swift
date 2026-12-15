import CoreGraphics
import Foundation
@testable import HandiworkKit
import Testing

/// v0.1.7: Fast Replay's 48 ms pointer approach follows the same continuation rule as its 100 ms
/// preview (`DaemonCore.showPreview`): only a follow-up automatic plan of a compiled replay, after an
/// automatic compiled plan in the same app whose every step returned ok, gets either.
@MainActor
@Suite("Fast Replay: glide follows the short-preview rule", .serialized)
struct FastReplayTests {
    static let full: TimeInterval = 0.4

    static func harness() -> Harness {
        Harness {
            $0.fastReplay = true
            $0.autoConfirmDelay = full
        }
    }

    struct Ran {
        let policy: ConfirmationPolicy?
        /// Each step's press took the 48 ms approach (`glide`: the first step's).
        let glides: [Bool]
        /// Every step it ran returned ok.
        let ok: Bool
        var glide: Bool { glides.first ?? false }
    }

    /// Delivers `plan` (one click step per risk), approves it as the daemon would (Autopilot after its
    /// preview, or the person's Space when it is held), and runs its steps in order: all of them, so
    /// the plan completes, or only `steps` of them, `from` the given one (index), stopping at the
    /// first failed step; the step at index `failAt` fails in the actuator. Returns its preview
    /// policy and each press.
    static func run(_ h: Harness, _ plan: String, source: String = "compiled_skill", autoConfirm: Bool = true,
                    risks: [RiskLevel] = [.safe, .safe], observationID: String? = nil,
                    from: Int = 0, steps: Int? = nil, failAt: Int? = nil) async throws -> Ran {
        let preview = previewJSON(plan: plan, autoConfirm: autoConfirm, risks: risks)
            .replacingOccurrences(of: #""source":"compiled_skill""#, with: #""source":"\#(source)""#)
        h.deliver(preview, observationID: observationID)
        let policy = h.core.preview?.policy
        let held = policy?.heldFor != nil
        let confirms = h.sink.confirms.count
        if held { h.pressSpace() } else { h.core.resolvePreview(approved: true, reason: .autopilot) }
        try #require(h.sink.confirms.count == confirms + 1 && h.sink.confirms.last?.approved == true)
        var glides = [Bool](), ok = true
        for index in Array(risks.indices).dropFirst(from).prefix(steps ?? risks.count) {
            let results = h.sink.results.count, presses = h.actuator.presses.count
            let outcome = h.actuator.outcome
            if index == failAt { h.actuator.outcome = .failed("nothing to click") }
            defer { h.actuator.outcome = outcome }
            h.deliver(stepJSON(id: "e-\(plan)-\(index + 1)", plan: plan, step: "s\(index + 1)", risk: risks[index],
                               confirmed: held), observationID: observationID)
            try #require(await h.waitUntil { h.sink.results.count == results + 1 })
            if h.actuator.presses.count > presses, let press = h.actuator.presses.last ?? nil {
                glides.append(press.fastGlide)
            }
            ok = h.sink.results.last?.ok == true
            if !ok { break }
        }
        return Ran(policy: policy, glides: glides, ok: ok)
    }

    @Test("the first plan approaches at 120 ms; a continuing automatic plan gets 100 ms and 48 ms")
    func firstAndContinuing() async throws {
        let h = Self.harness()
        let first = try await Self.run(h, "p1")
        #expect(first.policy == .autoConfirm(delay: Self.full) && !first.glide && first.ok)
        let second = try await Self.run(h, "p2")
        #expect(second.policy == .autoConfirm(delay: 0.1) && second.glides == [true, true] && second.ok)
        let third = try await Self.run(h, "p3")
        #expect(third.policy == .autoConfirm(delay: 0.1) && third.glide)
        h.core.connectionDidClose()
    }

    @Test("off by default: no plan gets the short preview or the fast approach")
    func offByDefault() async throws {
        let h = Harness { $0.autoConfirmDelay = Self.full }
        for plan in ["p1", "p2", "p3"] {
            let ran = try await Self.run(h, plan)
            #expect(ran.policy == .autoConfirm(delay: Self.full) && !ran.glide)
        }
        h.core.connectionDidClose()
    }

    enum Reset: String, CaseIterable, Sendable {
        case escBetweenSteps, jiggleBetweenSteps, escDuringPreview, clearOverlay
        case takeover, spaceApproval, destructive, repaired
    }

    /// After two plans (the second continuing), `reset`; the next automatic compiled plan gets the
    /// full preview and the 120 ms approach again. A reset that is itself a plan gets neither.
    @Test("each reset restores the full preview and the 120 ms approach on the next plan", arguments: Reset.allCases)
    func resets(_ reset: Reset) async throws {
        let h = Self.harness()
        _ = try await Self.run(h, "p1")
        let continuing = try await Self.run(h, "p2")
        #expect(continuing.glide)
        switch reset {
        case .escBetweenSteps:
            h.probe.escape = true
            #expect(await h.waitUntil { h.core.abortedPlans.contains("p2") })
            h.probe.escape = false
        case .jiggleBetweenSteps:
            h.probe.cursor = CGPoint(x: 428, y: 400)  // the fake actuator left it at (428, 318)
            #expect(await h.waitUntil { h.core.abortedPlans.contains("p2") })
        case .escDuringPreview:
            h.deliver(previewJSON(plan: "cancelled", autoConfirm: true))
            #expect(h.core.preview?.policy == .autoConfirm(delay: 0.1))
            h.core.hotkeyPressed(.escape)
            #expect(h.sink.confirms.last == UserConfirmPlanPayload(planID: "cancelled", approved: false, reason: .esc))
        case .clearOverlay:
            h.deliver(#"{"id":"c","ts":1,"type":"clear_overlay","payload":{"what":"flight_path"}}"#)
        case .takeover:
            // The person takes the mouse during the fast approach: the step aborts and so does the plan.
            h.actuator.outcome = .aborted(.mouseDrift(40))
            let taken = try await Self.run(h, "taken")
            #expect(taken.glide && !taken.ok)
            #expect(h.sink.results.last?.errorCode == .userAbort && h.core.abortedPlans.contains("taken"))
            h.actuator.outcome = .completed(cursor: CGPoint(x: 428, y: 318))
        case .spaceApproval:
            let manual = try await Self.run(h, "manual", autoConfirm: false)
            #expect(manual.policy?.heldFor != nil && !manual.glide && manual.ok)
        case .destructive:
            let held = try await Self.run(h, "held", risks: [.destructive, .safe])
            #expect(held.policy == .awaitUser(.destructive) && !held.glide && held.ok)
        case .repaired:
            // A heal's repair is previewed by the core as a model plan (runner: "hybrid_vlm").
            let repair = try await Self.run(h, "repair", source: "hybrid_vlm")
            #expect(repair.policy == .autoConfirm(delay: Self.full) && !repair.glide && repair.ok)
        }
        let next = try await Self.run(h, "after")
        #expect(next.policy == .autoConfirm(delay: Self.full) && !next.glide && next.ok)
        // And the plan after that continues again.
        let again = try await Self.run(h, "after-2")
        #expect(again.policy == .autoConfirm(delay: 0.1) && again.glide)
        h.core.connectionDidClose()
    }

    @Test("a switch of apps restores the full preview and the 120 ms approach")
    func otherApp() async throws {
        let h = Self.harness()
        var looks = 0
        func look() async throws -> String {
            looks += 1
            h.deliver(#"{"id":"obs-\#(looks)","ts":1,"type":"observe_request","payload":{"include":["ax_tree"],"max_depth":3,"max_nodes":50}}"#)
            try #require(await h.waitUntil { h.sink.messages("observation").count == looks })
            return try #require(h.latestID)
        }
        let first = try await Self.run(h, "p1", observationID: try await look())
        #expect(!first.glide && first.ok)
        let second = try await Self.run(h, "p2", observationID: try await look())
        #expect(second.policy == .autoConfirm(delay: 0.1) && second.glide && second.ok)
        h.probe.simulatedFocus = InputFocus(pid: 2, window: "other" as CFString, field: "field" as CFString, recordable: true)
        h.observer.observedPID = 2
        let switched = try await Self.run(h, "p3", observationID: try await look())
        #expect(switched.policy == .autoConfirm(delay: Self.full) && !switched.glide)
        h.core.connectionDidClose()
    }

    @Test("a physical mouse move during the 48 ms approach still aborts before the click")
    func fastGlideDrift() async {
        let probe = FakeProbe(cursor: .zero)
        let poster = RecordingPoster(probe: probe)
        var press = PressJudgement(judged: nil, approved: false, pid: nil)
        press.fastGlide = true
        probe.onRead = { n in n == 3 ? CGPoint(x: 0, y: 400) : nil }
        let result = await InputActuator(poster: poster, probe: probe).perform(
            ExecuteStepPayload(planID: "p", stepID: "s", action: .click, x: 600, y: 0), press: press)
        guard case .aborted(.mouseDrift) = result else {
            Issue.record("expected a drift abort, got \(result)")
            return
        }
        #expect(!poster.events.contains { if case .mouseDown = $0 { true } else { false } })
    }

    @Test("the menu setting reaches only a daemon with an overlay; the runtime tuning never turns it on")
    func menuSettingTruthTable() {
        #expect(FastReplaySetting.enabled(stored: true, headless: false))
        #expect(!FastReplaySetting.enabled(stored: true, headless: true))
        #expect(!FastReplaySetting.enabled(stored: false, headless: false))
        #expect(!FastReplaySetting.enabled(stored: false, headless: true))
        #expect(RuntimeTuning(environment: [:], insideAppBundle: false).coreConfig.fastReplay == false)
        #expect(RuntimeTuning(environment: [:], insideAppBundle: true).coreConfig.fastReplay == false)
        #expect(RuntimeTuning.standard.coreConfig.fastReplay == false)
    }

    @Test("a headless daemon configured for Fast Replay still gives every plan 400 ms and 120 ms")
    func headlessCoreIgnoresTheConfiguration() async throws {
        let h = Harness(headless: true) {
            $0.fastReplay = true
            $0.autoConfirmDelay = Self.full
        }
        for plan in ["p1", "p2", "p3"] {
            let ran = try await Self.run(h, plan)
            #expect(ran.policy == .autoConfirm(delay: Self.full) && ran.glides == [false, false] && ran.ok)
        }
        h.core.connectionDidClose()
    }

    // v0.1.7, second pass (review): "completed" is every step of the prior plan's preview returning
    // ok, never merely one of them.

    @Test("a plan replaced after only some of its steps gives the next plan 400 ms and 120 ms")
    func partialThenReplacement() async throws {
        let h = Self.harness()
        let partial = try await Self.run(h, "p1", steps: 1)
        #expect(partial.ok && partial.glides == [false])
        let replacement = try await Self.run(h, "p2")
        #expect(replacement.policy == .autoConfirm(delay: Self.full) && replacement.glides == [false, false])
        // A continuing plan cut short the same way: the plan after it starts over too.
        let continuing = try await Self.run(h, "p3", steps: 1)
        #expect(continuing.policy == .autoConfirm(delay: 0.1) && continuing.glides == [true])
        let after = try await Self.run(h, "p4")
        #expect(after.policy == .autoConfirm(delay: Self.full) && after.glides == [false, false] && after.ok)
        h.core.connectionDidClose()
    }

    @Test("a fully completed two-step plan gives the next plan 100 ms and 48 ms on every step")
    func completedTwoStepPlan() async throws {
        let h = Self.harness()
        let first = try await Self.run(h, "p1")
        #expect(first.ok && first.glides == [false, false])
        let next = try await Self.run(h, "p2", risks: [.safe, .safe, .safe])
        #expect(next.policy == .autoConfirm(delay: 0.1) && next.glides == [true, true, true] && next.ok)
        h.core.connectionDidClose()
    }

    @Test("a failed step in the prior plan gives the next plan no continuation")
    func failedStep() async throws {
        let h = Self.harness()
        _ = try await Self.run(h, "p1")
        let failed = try await Self.run(h, "p2", failAt: 0)
        #expect(failed.policy == .autoConfirm(delay: 0.1) && !failed.ok && failed.glides == [true])
        let next = try await Self.run(h, "p3")
        #expect(next.policy == .autoConfirm(delay: Self.full) && next.glides == [false, false] && next.ok)
        // A failure on the last step, after the first returned ok, is no completed plan either.
        let failedLast = try await Self.run(h, "p4", failAt: 1)
        #expect(failedLast.policy == .autoConfirm(delay: 0.1) && failedLast.glides == [true, true] && !failedLast.ok)
        let afterLast = try await Self.run(h, "p5")
        #expect(afterLast.policy == .autoConfirm(delay: Self.full) && afterLast.glides == [false, false])
        h.core.connectionDidClose()
    }

    @Test("a plan whose first step the core skipped is no completed plan")
    func skippedStep() async throws {
        let h = Self.harness()
        _ = try await Self.run(h, "p1")
        // The core may skip a step that is already done (`StepOrder.admit`): s1 never returns ok.
        let skipping = try await Self.run(h, "p2", from: 1)
        #expect(skipping.policy == .autoConfirm(delay: 0.1) && skipping.ok && skipping.glides == [true])
        let next = try await Self.run(h, "p3")
        #expect(next.policy == .autoConfirm(delay: Self.full) && next.glides == [false, false])
        h.core.connectionDidClose()
    }

    /// A plan's last step whose result waits on the post-step window hash (the daemon's default when
    /// a step does not turn it off), with a fresh look for each plan.
    static func pendingHash(_ h: Harness, hashFor seconds: Double) async throws -> (Ran, ExecutionResultPayload) {
        var looks = 0
        func look() async throws -> String {
            looks += 1
            h.deliver(#"{"id":"look-\#(looks)","ts":1,"type":"observe_request","payload":{"include":["ax_tree"],"max_depth":3,"max_nodes":50}}"#)
            try #require(await h.waitUntil { h.sink.messages("observation").count == looks })
            return try #require(h.latestID)
        }
        let first = try await look()
        h.deliver(previewJSON(plan: "last", autoConfirm: true, risks: [.safe]), observationID: first)
        try #require(h.core.preview?.policy == .autoConfirm(delay: Self.full))
        h.core.resolvePreview(approved: true, reason: .autopilot)
        var hashing = false
        h.observer.beforeHash = {
            hashing = true
            try? await Task.sleep(for: .milliseconds(Int(seconds * 1000)))
        }
        h.deliver(stepJSON(id: "e-last", plan: "last", confirmed: false), observationID: first)
        try #require(await h.waitUntil { hashing })
        if seconds < 0.2 { try #require(await h.waitUntil { !h.sink.results.isEmpty }) }
        h.observer.beforeHash = nil
        let fresh = try await look()
        h.deliver(previewJSON(plan: "next", autoConfirm: true, risks: [.safe]), observationID: fresh)
        let policy = h.core.preview?.policy
        // A pending result is answered when the replacement supersedes it; then the next plan runs.
        try #require(await h.waitUntil { h.sink.results.count == 1 })
        let previous = try #require(h.sink.results.first)
        h.core.resolvePreview(approved: true, reason: .autopilot)
        h.deliver(stepJSON(id: "e-next", plan: "next", confirmed: false), observationID: fresh)
        try #require(await h.waitUntil { h.sink.results.count == 2 })
        let press: PressJudgement? = h.actuator.presses.last ?? nil
        let next = Ran(policy: policy, glides: [try #require(press).fastGlide], ok: h.sink.results.last?.ok == true)
        return (next, previous)
    }

    @Test("a replacement while the last step's hash is still pending gets 400 ms and 120 ms")
    func pendingFinalHash() async throws {
        let h = Harness {
            $0.fastReplay = true
            $0.autoConfirmDelay = Self.full
            $0.hashBudget = 0.8
        }
        let (next, previous) = try await Self.pendingHash(h, hashFor: 0.5)
        // The superseded step never returned ok, so its plan never completed.
        #expect(!previous.ok && previous.errorCode == .userAbort)
        #expect(next.policy == .autoConfirm(delay: Self.full) && next.glides == [false] && next.ok)
        h.core.connectionDidClose()
    }

    @Test("a last step whose hash came back and whose result was ok continues the replay")
    func completedFinalHash() async throws {
        let h = Harness {
            $0.fastReplay = true
            $0.autoConfirmDelay = Self.full
            $0.hashBudget = 0.8
        }
        let (next, previous) = try await Self.pendingHash(h, hashFor: 0.05)
        #expect(previous.ok && previous.postAXHash != nil)
        #expect(next.policy == .autoConfirm(delay: 0.1) && next.glides == [true] && next.ok)
        h.core.connectionDidClose()
    }

    @Test("a plan held for Space, or demoted to wait for it, keeps the 120 ms approach")
    func heldPreviewIsNoContinuation() async throws {
        let h = Self.harness()
        _ = try await Self.run(h, "p1")
        h.deliver(previewJSON(plan: "held", autoConfirm: false))
        #expect(h.core.preview?.policy.heldFor != nil && h.core.preview?.continuingReplay == false)
        h.core.hotkeyPressed(.escape)
        // An automatic continuing preview demoted before its 100 ms ran out (a sensitive app came to
        // the front): it waits for Space and no longer continues the replay.
        _ = try await Self.run(h, "p2")
        let frontmost = h.observer.frontmostApp
        h.deliver(previewJSON(plan: "demoted", autoConfirm: true))
        #expect(h.core.preview?.policy == .autoConfirm(delay: 0.1) && h.core.preview?.continuingReplay == true)
        h.observer.frontmostApp = ("com.apple.Passwords", "Passwords")
        #expect(await h.waitUntil { h.core.preview?.policy == .awaitUser(.changed) })
        #expect(h.core.preview?.continuingReplay == false)
        h.pressSpace()
        h.observer.frontmostApp = frontmost
        let results = h.sink.results.count
        h.deliver(stepJSON(id: "e-demoted", plan: "demoted", confirmed: true))
        #expect(await h.waitUntil { h.sink.results.count == results + 1 && h.sink.results.last?.ok == true })
        let press: PressJudgement? = h.actuator.presses.last ?? nil
        #expect(try #require(press).fastGlide == false)
        h.core.connectionDidClose()
    }
}
