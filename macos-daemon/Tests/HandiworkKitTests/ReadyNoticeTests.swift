@testable import HandiworkKit
import Testing

@Suite("Recording confirmation")
@MainActor
struct ReadyNoticeTests {
    private func message(_ state: HaloState) -> InboundEnvelope {
        .init(id: "status", ts: 1, replyTo: nil, message: .cursorHaloState(.init(state: state)))
    }

    @Test("a save notice fades without blocking the next prompt")
    func readyExpires() {
        let clock = TestClock()
        let h = Harness(clock: clock)
        h.core.handle(message(.compiledReady))
        #expect(h.core.shownHalo == .compiledReady)
        #expect(h.core.coreHalo == .idle)
        clock.advance(1.5)
        h.core.refreshLocalState()
        #expect(h.core.shownHalo == .compiledReady)
        clock.advance(0.5)
        h.core.refreshLocalState()
        #expect(h.core.shownHalo == .idle)
    }

    @Test("a preview or a disconnect clears the save notice immediately")
    func previewClearsReady() {
        let h = Harness()
        h.core.handle(message(.compiledReady))
        h.deliver(previewJSON())
        #expect(h.core.isPreviewing)
        #expect(h.core.shownHalo == .idle)
        h.core.handle(message(.compiledReady))
        h.core.connectionDidClose()
        #expect(h.core.shownHalo == .idle)
    }

    @Test("the old deadline cannot hide the next activity")
    func newStateTakesPriority() {
        let clock = TestClock()
        let h = Harness(clock: clock)
        h.core.handle(message(.compiledReady))
        h.core.handle(message(.thinking))
        clock.advance(4)
        h.core.refreshLocalState()
        #expect(h.core.shownHalo == .thinking)
    }
}
