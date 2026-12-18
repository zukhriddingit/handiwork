// Adapted from Skyfall by Owain Lewis (MIT), Sources/Skyfall/LiveSpeech.swift.
// See THIRD_PARTY_NOTICES.md. Handiwork bounds buffering and owns the mic lifetime.
import AVFoundation
import Speech

struct VoiceError: Error {
    let message: String
    init(_ message: String) { self.message = message }
}

@MainActor
protocol PromptMicrophone: AnyObject {
    func start(partial: @escaping @MainActor (String) -> Void) async throws -> String
    func stop()
}

@MainActor
enum LocalSpeech {
    static var supported: Bool {
        #if compiler(>=6.2)
        if #available(macOS 26, *) {
            return Bundle.main.object(forInfoDictionaryKey: "NSMicrophoneUsageDescription") != nil
                && SpeechTranscriber.isAvailable
        }
        #endif
        return false
    }

    static func make() -> (any PromptMicrophone)? {
        #if compiler(>=6.2)
        if #available(macOS 26, *), supported { return PromptRecorder() }
        #endif
        return nil
    }
}

#if compiler(>=6.2)
    /// Feed the analyzer the same way for live audio and for the recorded-command check.
    @available(macOS 26, *)
    // Only the serial audio tap uses the converter. The Sendable continuation
    // transfers owned buffers to the analyzer and can also be finished on cancel.
    final class CommandAudio: @unchecked Sendable {
        private let converter: AVAudioConverter
        private let input: AsyncThrowingStream<AnalyzerInput, Error>.Continuation
        private let stream: AsyncThrowingStream<AnalyzerInput, Error>
        private let transcriber: SpeechTranscriber
        private let analyzer: SpeechAnalyzer

        init(format: AVAudioFormat) async throws {
            let locale = Locale(identifier: "en_US")
            guard await SpeechTranscriber.installedLocales.contains(locale) else {
                throw VoiceError("Install US English Dictation or type instead.")
            }
            let module = SpeechTranscriber(
                locale: locale, transcriptionOptions: [],
                reportingOptions: [.volatileResults, .fastResults], attributeOptions: [])
            guard let output = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [module]),
                let converter = AVAudioConverter(from: format, to: output)
            else {
                throw VoiceError("Unsupported microphone format.")
            }
            self.converter = converter
            converter.primeMethod = .none
            (stream, input) = AsyncThrowingStream.makeStream(
                of: AnalyzerInput.self, bufferingPolicy: .bufferingOldest(128))
            transcriber = module
            analyzer = SpeechAnalyzer(modules: [module])
        }

        // AVAudioConverter can request data repeatedly in one synchronous conversion.
        // Only one callback can take the tap buffer, which never outlives append.
        private final class OneBuffer: @unchecked Sendable {
            private let lock = NSLock()
            private var source: AVAudioPCMBuffer?
            init(_ source: AVAudioPCMBuffer) { self.source = source }
            func take() -> AVAudioPCMBuffer? {
                lock.withLock {
                    defer { source = nil }
                    return source
                }
            }
        }

        // The tap's buffer belongs to the audio engine. Only enqueue owned PCM.
        func append(_ source: AVAudioPCMBuffer) {
            let output = converter.outputFormat
            let count = ceil(Double(source.frameLength) * output.sampleRate / source.format.sampleRate)
            guard let buffer = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: AVAudioFrameCount(count))
            else {
                input.finish(throwing: VoiceError("Unable to allocate microphone audio."))
                return
            }
            let inputBuffer = OneBuffer(source)
            let status = converter.convert(to: buffer, error: nil) { _, result in
                let pcm = inputBuffer.take()
                result.pointee = pcm == nil ? .noDataNow : .haveData
                return pcm
            }
            if status == .error {
                input.finish(throwing: VoiceError("Microphone conversion failed."))
            } else if buffer.frameLength > 0 {
                if case .dropped = input.yield(AnalyzerInput(buffer: buffer)) {
                    input.finish(throwing: VoiceError("Audio fell behind. Try a shorter command."))
                }
            }
        }

        func finish() { input.finish() }

        func recognize(partial: @escaping @MainActor (String) -> Void) async throws -> String {
            try await withTaskCancellationHandler {
                async let words = collect(partial)
                if let end = try await analyzer.analyzeSequence(stream) {
                    try await analyzer.finalizeAndFinish(through: end)
                } else {
                    await analyzer.cancelAndFinishNow()
                }
                return try await words
            } onCancel: {
                self.finish()
                Task { await self.analyzer.cancelAndFinishNow() }
            }
        }

        private func collect(_ partial: @escaping @MainActor (String) -> Void) async throws -> String {
            var final = ""
            for try await segment in transcriber.results {
                let text = String(segment.text.characters)
                await partial(final + text)
                if segment.isFinal { final += text }
            }
            let command = final.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !command.isEmpty else { throw VoiceError("No speech heard. Try again or type.") }
            return command
        }
    }


    @available(macOS 26, *)
    @MainActor
    private final class PromptRecorder: PromptMicrophone {
        private let engine = AVAudioEngine()
        private var audio: CommandAudio?

        func start(partial: @escaping @MainActor (String) -> Void) async throws -> String {
            guard await SpeechTranscriber.installedLocales.contains(Locale(identifier: "en_US")) else {
                throw VoiceError("Install US English Dictation or type instead.")
            }
            try Task.checkCancellation()
            let access = AVCaptureDevice.authorizationStatus(for: .audio)
            if access == .notDetermined {
                let granted = await AVCaptureDevice.requestAccess(for: .audio)
                // Permission sheets may change focus. Never resume recording in the background.
                if granted { throw VoiceError("Microphone enabled. Press Talk again.") }
            }
            guard access == .authorized else {
                throw VoiceError("Allow Microphone in Settings or type instead.")
            }
            let node = engine.inputNode
            let format = node.outputFormat(forBus: 0)
            guard format.channelCount > 0, format.sampleRate > 0 else {
                throw VoiceError("No microphone available.")
            }
            let audio = try await CommandAudio(format: format)
            try Task.checkCancellation()
            #if compiler(>=6.4)
            if #available(macOS 27, *) {
                try node.installAudioTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
                    audio.append(AVAudioPCMBuffer(copying: buffer))
                }
            } else {
                installLegacyTap(node, format, audio)
            }
            #else
            installLegacyTap(node, format, audio)
            #endif
            self.audio = audio
            defer { stop() }
            try engine.start()
            partial("")
            return try await audio.recognize(partial: partial)
        }

        @available(macOS, introduced: 26, deprecated: 27)
        private func installLegacyTap(_ node: AVAudioInputNode, _ format: AVAudioFormat, _ audio: CommandAudio) {
            node.installTap(onBus: 0, bufferSize: 1024, format: format) { @Sendable buffer, _ in
                audio.append(buffer)
            }
        }

        func stop() {
            guard let audio else { return }
            self.audio = nil
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
            audio.finish()
        }
    }
#endif
