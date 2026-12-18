import Foundation
import Observation

/// A transcript can only fill the editor. No speech callback may invoke a task.
@Observable @MainActor
final class PromptVoice {
    enum State: Equatable {
        case idle, starting, listening, finishing, review, failed(String)
    }

    private(set) var state = State.idle
    private(set) var partial = ""
    @ObservationIgnored private var generation = UUID()
    @ObservationIgnored private var microphone: (any PromptMicrophone)?
    @ObservationIgnored private var capture: Task<Void, Never>?
    @ObservationIgnored private var timeout: Task<Void, Never>?

    var busy: Bool { state == .starting || state == .listening || state == .finishing }
    var needsReview: Bool { state == .review }

    func start(_ input: any PromptMicrophone, receive: @escaping @MainActor (String) -> Void) {
        guard !busy else { return }
        reset()
        state = .starting
        microphone = input
        let ticket = generation
        expire(after: .seconds(30))
        capture = Task { [weak self] in
            do {
                try Task.checkCancellation()
                let text = try await input.start { [weak self] words in
                    guard let self, self.generation == ticket,
                          self.state == .starting || self.state == .listening else { return }
                    self.state = .listening
                    self.partial = words
                }.trimmingCharacters(in: .whitespacesAndNewlines)
                guard let self, self.generation == ticket else { return }
                guard !text.isEmpty else { throw VoiceError("No speech heard. Try again or type.") }
                self.reset()
                self.state = .review
                receive(text)
            } catch {
                guard let self, self.generation == ticket else { return }
                self.reset()
                self.state = .failed((error as? VoiceError)?.message ?? "Speech unavailable. Type instead.")
            }
        }
    }

    func finish() {
        guard state == .listening else { return }
        state = .finishing
        microphone?.stop()
        expire(after: .seconds(5))
    }

    func reset() {
        generation = UUID()
        timeout?.cancel()
        timeout = nil
        capture?.cancel()
        capture = nil
        microphone?.stop()
        microphone = nil
        partial = ""
        state = .idle
    }

    func expire(after interval: Duration) {
        timeout?.cancel()
        let ticket = generation
        timeout = Task { [weak self] in
            do { try await Task.sleep(for: interval) }
            catch { return }
            guard let self, self.generation == ticket, !Task.isCancelled else { return }
            self.reset()
            self.state = .failed("Timed out. Try a shorter command.")
        }
    }
}
