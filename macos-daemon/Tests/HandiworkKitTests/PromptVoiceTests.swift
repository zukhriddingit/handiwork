import Foundation
import Testing
@testable import HandiworkKit

@MainActor
private final class TestMic: PromptMicrophone {
    var continuation: CheckedContinuation<String, Error>?
    var stopped = false
    var partial: (@MainActor (String) -> Void)?

    func start(partial: @escaping @MainActor (String) -> Void) async throws -> String {
        self.partial = partial
        partial("Export")
        return try await withCheckedThrowingContinuation { continuation = $0 }
    }

    func stop() { stopped = true }
}

@Suite("Explicit on-device speech")
@MainActor
struct PromptVoiceTests {
    @Test func partialAndFinalAreSeparate() async throws {
        let h = Harness()
        let model = HUDModel()
        let mic = TestMic()
        model.voice.start(mic) { model.promptText = $0 }
        try #require(await h.waitUntil { mic.continuation != nil })
        #expect(model.voice.busy && model.voice.partial == "Export")
        #expect(model.promptText.isEmpty)
        model.voice.finish()
        #expect(mic.stopped && model.voice.state == .finishing)
        mic.continuation?.resume(returning: "  Export my edit.  ")
        try #require(await h.waitUntil { model.voice.needsReview })
        #expect(model.promptText == "Export my edit.")
        #expect(model.voice.partial.isEmpty)
        model.selectedMode = .guide
        #expect(model.promptText.isEmpty && model.voice.state == .idle)
    }

    @Test(arguments: ["reset", "timeout", "switch"])
    func discardedAudioCannotFillANewPrompt(reason: String) async throws {
        let model = HUDModel()
        let mic = TestMic()
        let h = Harness()
        model.voice.start(mic) { model.promptText = $0 }
        try #require(await h.waitUntil { mic.continuation != nil })
        switch reason {
        case "timeout": model.voice.expire(after: .zero)
        case "switch": model.selectedMode = nil
        default: model.voice.reset()
        }
        try #require(await h.waitUntil { mic.stopped })
        model.promptText = "Other request"
        mic.partial?("late")
        mic.continuation?.resume(returning: "Old request")
        try await Task.sleep(for: .milliseconds(12))
        #expect(model.promptText == "Other request")
        #expect(!model.voice.needsReview && !model.voice.busy && model.voice.partial.isEmpty)
    }

    @Test func emptyResultCannotSubmit() async throws {
        let model = HUDModel()
        let mic = TestMic()
        let h = Harness()
        model.voice.start(mic) { _ in Issue.record("Unexpected transcript") }
        try #require(await h.waitUntil { mic.continuation != nil })
        mic.continuation?.resume(returning: "   ")
        try #require(await h.waitUntil { mic.stopped })
        guard case .failed = model.voice.state else { Issue.record("Expected empty speech failure"); return }
    }

    @Test(arguments: [InvokeMode.act, .guide, .explain])
    func voiceIsManualEvenWhenAutopilotIsEnabled(_ mode: InvokeMode) async throws {
        let h = Harness()
        h.core.autopilotAllowed = true
        h.observer.frontmostApp = ("com.example.app", "Example")
        await h.core.invoke(mode: mode, prompt: "Apply discount.", reviewedVoiceFor: ("com.example.app", 1))
        let outgoing = try #require(h.sink.messages("user_invoke").first)
        guard case .userInvoke(let request) = outgoing.message else { Issue.record("Expected request"); return }
        #expect(!request.autopilot && request.mode == mode && request.observation?.capturedPID == 1)
        #expect(h.core.autopilotAllowed)
    }

    @Test(arguments: ["before", "during", "wrong pid", "wrong bundle"])
    func voiceMustStayInTheSameApp(_ change: String) async {
        let h = Harness()
        var target = "com.example.app"
        if change == "wrong bundle" { target = "com.example.editor" }
        if change != "before" { h.observer.frontmostApp = (target, nil) }
        if change == "wrong pid" { h.observer.observedPID = 2 }
        if change == "during" { h.observer.beforeObservation = { [weak observer = h.observer] in
            observer?.frontmostApp = ("another", nil)
        } }
        await h.core.invoke(mode: .act, prompt: "Apply discount.", reviewedVoiceFor: (target, 1))
        #expect(h.sink.messages("user_invoke").isEmpty)
        if change == "before" { #expect(h.observer.observeCalls.isEmpty) }
    }
}
