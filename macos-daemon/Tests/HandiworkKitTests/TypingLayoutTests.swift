import CoreGraphics
import Testing
@testable import HandiworkKit

struct TypingLayoutTests {
    private struct Poster: TypingLayoutProviding {
        let recorder: RecordingPoster
        func post(_ event: SyntheticEvent) -> Bool { recorder.post(event) }

        func typingLayout() -> TypingLayout {
            TypingLayout { code, held in
                switch (code, held) {
                case (29, []): "0"
                case (22, []): "6"
                case (41, [.shift]): ":"
                case (47, []): "."
                case (14, []): "e"
                case (14, [.alt]): nil  // dead acute
                case (2, [.alt]): "∂"
                default: nil
                }
            }
        }
    }

    @Test func spinBoxGetsEachPhysicalKeyAndOneJudgedReturn() async {
        let probe = FakeProbe()
        let recorder = RecordingPoster(probe: probe)
        let act = InputActuator(poster: Poster(recorder: recorder), probe: probe)
        let text = "00:00:06.000"
        let step = ExecuteStepPayload(planID: "p", stepID: "s", action: .type, text: text + "\r\n")
        #expect(await act.perform(step, focus: probe.simulatedFocus) == .completed(cursor: .zero))
        var expected: [SyntheticEvent] = []
        let codes: [CGKeyCode] = [29, 29, 41, 29, 29, 41, 29, 22, 47, 29, 29, 29]
        for (ch, code) in zip(text, codes) {
            let flags: CGEventFlags = ch == ":" ? .maskShift : []
            if ch == ":" { expected.append(.key(code: 56, down: true, flags: .maskShift, unicode: nil)) }
            expected.append(.key(code: code, down: true, flags: flags, unicode: String(ch)))
            expected.append(.key(code: code, down: false, flags: flags, unicode: nil))
            if ch == ":" { expected.append(.key(code: 56, down: false, flags: [], unicode: nil)) }
        }
        expected.append(.key(code: 36, down: true, flags: [], unicode: nil))
        expected.append(.key(code: 36, down: false, flags: [], unicode: nil))
        #expect(recorder.events == expected)
    }

    @Test func layoutChoosesTheMainKeyBeforeAKeypadDuplicate() {
        let layout = TypingLayout { code, mods in
            switch (code, mods) {
            case (18, [.shift]), (82, []): "0"
            case (12, []): "é"
            case (36, []): "x"  // a Return can never be a printable mapping
            default: nil
            }
        }
        #expect(layout.strokes(in: "0éx") == [
            .init(code: 18, modifiers: [.shift], text: "0"),
            .init(code: 12, modifiers: [], text: "é"),
            .init(code: 0, modifiers: [], text: "x"),
        ])
    }

    @Test @MainActor func unmappedAccentsAndEmojiStayTogetherBetweenMappedKeys() {
        let layout = Poster(recorder: RecordingPoster(probe: FakeProbe())).typingLayout()
        #expect(layout.strokes(in: "eée\u{301}😀∂") == [
            .init(code: 14, modifiers: [], text: "e"),
            .init(code: 0, modifiers: [], text: "ée\u{301}😀"),
            .init(code: 2, modifiers: [.alt], text: "∂"),
        ])
    }

    @Test func aChunkBoundaryDoesNotTurnAnAccentIntoAMappedBaseKey() async {
        let probe = FakeProbe()
        let recorder = RecordingPoster(probe: probe)
        var config = InputActuator.Config()
        config.typeChunk = 2
        let act = InputActuator(poster: Poster(recorder: recorder), probe: probe, config: config)
        let step = ExecuteStepPayload(planID: "p", stepID: "s", action: .type, text: "6e\u{301}😀")
        #expect(await act.perform(step, focus: probe.simulatedFocus) == .completed(cursor: .zero))
        #expect(recorder.events[2] == .key(code: 0, down: true, flags: [], unicode: "e\u{301}"))
        #expect(recorder.events[4] == .key(code: 0, down: true, flags: [], unicode: "😀"))
    }

    @Test(arguments: [56, 41] as [CGKeyCode])
    func takeoverReleasesShiftEvenMidStroke(code: CGKeyCode) async {
        let probe = FakeProbe()
        let recorder = RecordingPoster(probe: probe)
        recorder.afterPost = { event in
            if case .key(code, true, _, _) = event { probe.latch.escape() }
        }
        let act = InputActuator(poster: Poster(recorder: recorder), probe: probe)
        let step = ExecuteStepPayload(planID: "p", stepID: "s", action: .type, text: ":0")
        #expect(await act.perform(step, focus: probe.simulatedFocus) == .aborted(.escape))
        #expect(recorder.events.count == (code == 56 ? 2 : 4))
        #expect(recorder.events.last == .key(code: 56, down: false, flags: [], unicode: nil))
        if code == 41 {
            #expect(recorder.events[2] == .key(code: 41, down: false, flags: .maskShift, unicode: nil))
        }
    }

    @Test func longTextKeepsTheChunkBudgetAndFocusChecks() async {
        let probe = FakeProbe()
        let recorder = RecordingPoster(probe: probe)
        let act = InputActuator(poster: Poster(recorder: recorder), probe: probe)
        probe.onFocusRead = { n in
            if n == 65 { probe.simulatedFocus = nil }
        }
        let step = ExecuteStepPayload(planID: "p", stepID: "s", action: .type, text: String(repeating: "6", count: 1040))
        let start = ContinuousClock.now
        #expect(await act.perform(step, focus: probe.simulatedFocus) == .aborted(.focusChanged))
        #expect(recorder.events.count == 1024 * 2)
        #expect(ContinuousClock.now - start < .seconds(4))
    }
}
