import CoreGraphics
@testable import HandiworkKit
import Testing

@Suite struct HoverTests {
    let step = ExecuteStepPayload(planID: "p", stepID: "h", action: .hover, x: 60, y: 80)

    @Test func movesAndDwellsWithoutPressing() async {
        let probe = FakeProbe(cursor: .zero)
        let poster = RecordingPoster(probe: probe)
        let start = ContinuousClock.now
        let outcome = await InputActuator(poster: poster, probe: probe).perform(step)
        #expect(outcome == .completed(cursor: CGPoint(x: 60, y: 80)))
        #expect(ContinuousClock.now - start >= .milliseconds(300))
        #expect(!poster.events.isEmpty)
        #expect(poster.events.allSatisfy { if case .mouseMove = $0 { true } else { false } })
    }

    @Test(arguments: [true, false])
    func takeoverDuringDwell(escape: Bool) async {
        let probe = FakeProbe(cursor: CGPoint(x: 60, y: 80))
        let poster = RecordingPoster(probe: probe)
        poster.afterPost = { _ in
            if escape { probe.escape = true } else { probe.latch.move(dx: 19, dy: 0) }
        }
        let result = await InputActuator(poster: poster, probe: probe).perform(step)
        #expect(result == .aborted(escape ? .escape : .mouseDrift(19)))
    }

    @MainActor @Test func safeHoverOverDeleteAutoconfirmsAndBindsDwell() async throws {
        let h = Harness()
        h.deliver(#"{"id":"pr","ts":1,"type":"flight_path_preview","payload":{"plan_id":"p1","source":"hybrid_vlm","auto_confirm":true,"steps":[{"step_id":"s1","index":1,"x":60,"y":80,"action":"hover","duration_ms":300,"label":"Delete","risk_level":"safe"}]}}"#)
        try #require(await h.waitUntil { h.sink.confirms.last?.reason == .autopilot })
        h.deliver(stepJSON(action: "hover", confirmed: false, extra: #","x":60,"y":80,"duration_ms":400"#))
        try #require(await h.waitUntil { !h.sink.results.isEmpty })
        #expect(h.sink.results.first?.errorCode == .badRequest && h.actuator.performed.isEmpty)
    }

    @Test func invalidHover() {
        for duration in [99, 2001] {
            var bad = step
            bad.durationMs = duration
            #expect(StepValidator.problem(with: bad) != nil)
        }
        var bad = step
        bad.key = "return"
        #expect(StepValidator.problem(with: bad) != nil)
    }
}
