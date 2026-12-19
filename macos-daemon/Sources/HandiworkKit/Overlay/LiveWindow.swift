import AppKit
import Observation

struct LiveDestination: Codable, Equatable, Sendable {
    enum Provider: String, Codable { case local, anthropic, openai }
    let provider: Provider
    let model: String
    var limit: Int { provider == .local ? 30 : 6 }
    var name: String {
        switch provider {
        case .local: "Local"
        case .anthropic: "Anthropic"
        case .openai: "OpenAI"
        }
    }
}

struct LiveFrame: Encodable, Sendable {
    let provider: LiveDestination.Provider
    let model: String
    let jpeg: String
    let question: String
    let previous: String
}

/// One request running, one pending snapshot. A new question invalidates the
/// previous answer in flight, even if the user asks the same question again.
struct LiveFeed {
    let destination: LiveDestination
    private(set) var count = 0
    private(set) var question = ""
    private(set) var answer = ""
    private(set) var busy = false
    private var superseded = false
    private var sent: String?
    private var latest: String?
    private var sentPixels: WindowPixels?
    private var latestPixels: WindowPixels?

    init(_ destination: LiveDestination) { self.destination = destination }

    mutating func ask(_ text: String) {
        question = text
        superseded = busy
        sent = nil
        sentPixels = nil
        latestPixels = nil
        latest = nil  // require a fresh capture
    }

    mutating func observe(_ image: String, pixels: WindowPixels? = nil) {
        latest = image
        latestPixels = pixels
    }

    mutating func next() -> LiveFrame? {
        guard !busy, count < destination.limit, let latest, latest != sent else { return nil }
        if let sentPixels, let latestPixels, latestPixels.looksSame(as: sentPixels) { return nil }
        sent = latest
        sentPixels = latestPixels
        busy = true
        count += 1
        return LiveFrame(provider: destination.provider, model: destination.model, jpeg: latest,
                         question: question, previous: answer)
    }

    mutating func complete(_ text: String) {
        if !superseded { answer = text }
        superseded = false
        busy = false
    }
}

@MainActor @Observable
final class LiveWindow {
    private(set) var destination: LiveDestination?
    private(set) var appName = ""
    private(set) var message = ""
    private(set) var feed: LiveFeed?
    var running: Bool { feed != nil }

    @ObservationIgnored private var app: NSRunningApplication?
    @ObservationIgnored private var windowID: UInt32?
    @ObservationIgnored private var allowed: @MainActor () -> Bool = { false }
    @ObservationIgnored private let client = ReplayLibrary(timeout: 17)
    @ObservationIgnored private var poll: Task<Void, Never>?
    @ObservationIgnored private var request: Task<Void, Never>?
    @ObservationIgnored private var timeout: Task<Void, Never>?
    @ObservationIgnored private var generation = UUID()

    static func matches(_ window: WindowListEntry?, pid: pid_t, id: UInt32) -> Bool {
        guard let window else { return false }
        return window.pid == Int(pid) && window.windowID == id && !window.byRegion && !window.frame.isEmpty
    }

    private var current: WindowListEntry? {
        guard let app, app.isActive, let bundle = app.bundleIdentifier,
              !ConfirmationPolicy.isSensitive(bundle), allowed(), let windowID else { return nil }
        let window = WindowList.frontWindow(of: Int(app.processIdentifier))
        return Self.matches(window, pid: app.processIdentifier, id: windowID) ? window : nil
    }

    var reviewedWindow: UInt32? { running ? current?.windowID : nil }

    /// The preflight only fetches configuration. No image or question leaves the
    /// window before the separate Start gesture.
    func configure(_ target: NSRunningApplication?, allowed: @escaping @MainActor () -> Bool) {
        stop()
        self.allowed = allowed
        app = target
        appName = target?.localizedName ?? "Window"
        guard let target, let bundle = target.bundleIdentifier, !ConfirmationPolicy.isSensitive(bundle) else {
            message = "Live is unavailable in sensitive apps."
            return
        }
        windowID = WindowList.frontWindow(of: Int(target.processIdentifier))?.windowID
        guard current != nil else { message = "Open Live in a visible window while Handiwork is idle."; return }
        message = "Checking model…"
        let token = generation
        request = Task { [weak self, client] in
            let result = try? await client.liveDestination()
            guard let self, token == generation else { return }
            destination = result
            if result == nil {
                message = "Choose a local or hosted vision model with handiwork model, then reopen Live."
            }
        }
    }

    func start(_ text: String) {
        guard let destination, !running, text.unicodeScalars.count <= 1000 else { return }
        guard let app, current != nil else { stop("Window changed. Reopen Live."); return }
        feed = LiveFeed(destination)
        feed?.ask(text)
        message = ""
        let token = generation
        timeout = Task { [weak self] in
            try? await Task.sleep(for: .seconds(90))
            guard let self, token == generation else { return }
            stop("90 seconds elapsed.")
        }
        poll = Task { [weak self] in
            let cropper = ScreenCropper()
            while !Task.isCancelled {
                guard let self, token == generation else { return }
                guard let window = current else { stop("Window changed or Handiwork is busy."); return }
                let scale = min(1, 768 / max(window.frame.width, window.frame.height))
                let image = await cropper.captureWindow(windowID: window.windowID, frame: window.frame,
                                                        scale: scale, expectedPID: app.processIdentifier)
                guard token == generation else { return }
                guard let image, current != nil else { stop("Check the window and Screen Recording permission."); return }
                feed?.observe(image.base64, pixels: image.livePixels)
                sendIfNeeded()
                try? await Task.sleep(for: .milliseconds(500))
            }
        }
    }

    func ask(_ text: String) {
        guard running, text.unicodeScalars.count <= 1000, feed?.count != destination?.limit else { return }
        feed?.ask(text)
    }

    private func sendIfNeeded() {
        guard let frame = feed?.next() else { return }
        let token = generation
        request = Task { [weak self, client] in
            guard self?.generation == token else { return }
            guard self?.current != nil else { self?.stop("Window changed."); return }
            let result = try? await client.analyze(frame)
            guard let self, generation == token else { return }
            guard let result, current != nil else { stop("Window or model unavailable. Reopen Live to retry."); return }
            feed?.complete(result)
            if feed?.count == destination?.limit { stop("Frame limit reached."); return }
            sendIfNeeded()
        }
    }

    func stop(_ reason: String = "") {
        generation = UUID()
        poll?.cancel()
        request?.cancel()
        timeout?.cancel()
        poll = nil
        request = nil
        timeout = nil
        message = reason.isEmpty ? "" : "Stopped. \(reason)\n\(feed?.answer ?? "")"
        feed = nil
        windowID = nil
        app = nil
        destination = nil
        allowed = { false }
    }
}
