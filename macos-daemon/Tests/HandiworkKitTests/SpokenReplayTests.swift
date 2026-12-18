#if compiler(>=6.2)
import AVFoundation
import Foundation
import Testing
@testable import HandiworkKit

/// Optional on-device integration check. Feed only a generated test file through
/// the production converter and recognizer. Never access a microphone in tests.
@available(macOS 26, *)
@MainActor
private final class GeneratedSpeech: PromptMicrophone {
    let url: URL
    var audio: CommandAudio?
    init(url: URL) { self.url = url }

    func start(partial: @escaping @MainActor (String) -> Void) async throws -> String {
        let file = try AVAudioFile(forReading: url)
        let command = try await CommandAudio(format: file.processingFormat)
        audio = command
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 1024))
        async let result = command.recognize(partial: partial)
        while file.framePosition < file.length {
            try Task.checkCancellation()
            try file.read(into: buffer, frameCount: 1024)
            command.append(buffer)
            try await Task.sleep(for: .seconds(Double(buffer.frameLength) / file.processingFormat.sampleRate))
        }
        command.finish()
        return try await result
    }

    func stop() { audio?.finish() }
}

@Suite("Generated speech to local replay")
@MainActor
struct SpokenReplayTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["HANDIWORK_TEST_LOCAL_SPEECH"] == "1"))
    func dictatedTitle() async throws {
        guard #available(macOS 26, *) else { return }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".aiff")
        defer { try? FileManager.default.removeItem(at: file) }
        // Keep synthesis off the main actor. The daemon's observation and
        // cancellation deadlines still apply while the test fixture is made.
        let status = try await Task.detached {
            let say = Process()
            say.executableURL = URL(fileURLWithPath: "/usr/bin/say")
            say.arguments = ["-v", "Samantha", "-o", file.path, "Style the title"]
            try say.run()
            say.waitUntilExit()
            return say.terminationStatus
        }.value
        try #require(status == 0)
        let model = HUDModel()
        model.selectedMode = nil
        let item = SavedReplay(skillID: "style_the_title", bundleID: "com.apple.TextEdit",
                               version: 1, name: "Style the title", pageOrigin: nil,
                               stepCount: 2, parameterCount: 0)
        model.search = ReplaySearch([item], bundleID: item.bundleID)
        let h = Harness()
        model.voice.start(GeneratedSpeech(url: file)) { model.promptText = $0 }
        defer { model.voice.reset() }
        try #require(await h.waitUntil(timeout: 12) { !model.voice.busy })
        #expect(model.voice.state == .review)
        #expect(model.search?.results(model.promptText).exact == item)
    }
}
#endif
