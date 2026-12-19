import AppKit
import HandiworkKit

/// Forwards outbound envelopes to the WebSocket in order (one consumer loop, so recorded actions
/// and their record_stop never reorder).
@MainActor
final class SocketSink: MessageSink {
    private let continuation: AsyncStream<(UUID, Data)>.Continuation
    private let client: IPCClient
    var generation: UUID?
    var onFailure: (() -> Void)?
    private let pump: Task<Void, Never>

    init(client: IPCClient) {
        self.client = client
        let (stream, cont) = AsyncStream.makeStream(of: (UUID, Data).self, bufferingPolicy: .bufferingOldest(256))
        continuation = cont
        pump = Task.detached {
            for await (ticket, data) in stream { await client.send(data, generation: ticket) }
        }
    }

    func deadlineSender() -> (@Sendable (OutboundEnvelope) -> Void)? {
        guard let generation else { return nil }
        return { [continuation, client] envelope in
            if let data = try? IPCCodec.encode(envelope),
               case .enqueued = continuation.yield((generation, data)) { return }
            Task { await client.failConnection(generation) }
        }
    }

    func send(_ envelope: OutboundEnvelope) {
        guard let generation else { return }
        do {
            if case .enqueued = continuation.yield((generation, try IPCCodec.encode(envelope))) { return }
            if case .cursorContextTick = envelope.message { return }
            fail(generation)
        } catch {
            fail(generation)
            HandiworkLog.error("encode \(envelope.message.type): \(error)")
        }
    }
    private func fail(_ ticket: UUID) {
        generation = nil
        onFailure?()
        Task { await client.failConnection(ticket) }
    }
}

/// Menu-bar status item: live mode + connection state, and a few controls.
@MainActor
final class StatusItemController: NSObject, NSMenuDelegate {
    private let button: NSButton
    private let menu: NSMenu
    private weak var core: DaemonCore?
    var onQuickPrompt: (() -> Void)?

    private let shortcuts: HotkeySettings
    private let library = ReplayLibrary()
    private var loadingReplays = false

    init(core: DaemonCore, shortcuts: HotkeySettings, button: NSButton, menu: NSMenu) {
        self.button = button
        self.menu = menu
        self.core = core
        self.shortcuts = shortcuts
        super.init()
        menu.delegate = self
        refresh()
    }

    func refresh() {
        guard let core else { return }
        let symbol: String
        let mode: String
        if !core.isConnected {
            symbol = "circle.dashed"
            mode = "core offline"
        } else if core.isRecording {
            symbol = "record.circle.fill"
            mode = "recording"
        } else if core.isPreviewing {
            symbol = "scope"
            mode = "plan preview"
        } else if core.executingPlanID != nil {
            symbol = "bolt.circle.fill"
            mode = "executing"
        } else if core.shownHalo == .frustrated {
            symbol = "exclamationmark.circle"
            mode = "idle (frustration)"
        } else {
            symbol = "circle.circle"
            mode = "idle"
        }
        button.image = NSImage(systemSymbolName: symbol, accessibilityDescription: "Handiwork \(mode)")
        button.title = core.isRecording ? " REC" : ""
        button.imagePosition = .imageLeading
        button.image?.isTemplate = true
        button.setAccessibilityLabel("Handiwork — \(mode)")
        button.toolTip = "Handiwork — \(mode)"
        rebuildMenu(mode: mode)
    }

    func menuWillOpen(_ menu: NSMenu) {
        refresh()
    }

    private func rebuildMenu(mode: String) {
        guard let core else { return }
        menu.removeAllItems()
        func info(_ s: String) {
            let i = NSMenuItem(title: s, action: nil, keyEquivalent: "")
            i.isEnabled = false
            menu.addItem(i)
        }
        info("Handiwork \(DaemonInfo.version) — \(mode)")
        info("Core: \(core.isConnected ? "connected" : "disconnected")")
        info("Accessibility: \(core.accessibilityGranted ? "granted" : "missing")")
        info("Screen Recording: \(core.screenRecordingGranted ? "granted" : "missing")")
        if let refusal = core.recordingRefusal { info("Recording not started: \(refusal)") }
        menu.addItem(.separator())
        let auto = NSMenuItem(title: "Autopilot: run safe steps without Space", action: #selector(toggleAutopilot), keyEquivalent: "")
        auto.state = core.autopilotAllowed ? .on : .off
        auto.target = self
        menu.addItem(auto)
        let fast = NSMenuItem(title: "Fast Replay: shorter previews and pointer moves, less time to stop", action: #selector(toggleFastReplay), keyEquivalent: "")
        fast.state = core.config.fastReplay ? .on : .off
        fast.target = self
        menu.addItem(fast)
        let recordTitle = core.isRecording ? "Stop Recording" : "Start Recording"
        let rec = NSMenuItem(title: recordTitle + (shortcuts.record.map { " (\($0.label))" } ?? ""), action: #selector(toggleRecording), keyEquivalent: "")
        rec.target = self
        menu.addItem(rec)
        if readyForReplay && !loadingReplays {
            let replay = NSMenuItem(title: "Replay in This App…", action: #selector(chooseReplay), keyEquivalent: "")
            replay.target = self
            menu.addItem(replay)
        }
        let prompt = NSMenuItem(title: "Quick Prompt" + (shortcuts.prompt.map { " (\($0.label))" } ?? ""), action: #selector(quickPrompt), keyEquivalent: "")
        prompt.target = self
        menu.addItem(prompt)
        menu.addItem(.separator())
        let ax = NSMenuItem(title: "Open Accessibility Settings…", action: #selector(openAccessibility), keyEquivalent: "")
        ax.target = self
        menu.addItem(ax)
        let screen = NSMenuItem(title: "Open Screen Recording Settings…", action: #selector(openScreenRecording), keyEquivalent: "")
        screen.target = self
        menu.addItem(screen)
        if core.needsScreenRecordingRelaunch {
            let relaunch = NSMenuItem(title: "Relaunch Handiwork to finish setup", action: #selector(relaunch), keyEquivalent: "")
            relaunch.target = self
            menu.addItem(relaunch)
        }
        let quit = NSMenuItem(title: "Quit Handiwork", action: #selector(quit), keyEquivalent: "q")
        quit.target = self
        menu.addItem(quit)
    }

    @objc private func toggleAutopilot() {
        core?.autopilotAllowed.toggle()
    }

    @objc private func toggleFastReplay() {
        guard let core else { return }
        core.config.fastReplay.toggle()
        UserDefaults.standard.set(core.config.fastReplay, forKey: "fastReplay")
        refresh()
    }

    @objc private func toggleRecording() {
        core?.toggleRecordingFromUser()
    }

    private var readyForReplay: Bool {
        guard let core else { return false }
        return core.isConnected && core.accessibilityGranted && core.screenRecordingGranted
            && !core.isRecording && !core.isPreviewing && core.executingPlanID == nil
    }

    private func current(_ app: NSRunningApplication) -> Bool {
        readyForReplay && !app.isTerminated && app.isActive
            && NSWorkspace.shared.frontmostApplication?.processIdentifier == app.processIdentifier
    }

    private func replayMenu(_ message: String, app: NSRunningApplication? = nil, choices: [SavedReplay] = []) {
        guard button.window != nil else { return }
        let popup = NSMenu()
        popup.autoenablesItems = false
        popup.addItem(withTitle: message, action: nil, keyEquivalent: "").isEnabled = false
        if !choices.isEmpty { popup.addItem(.separator()) }
        for choice in choices {
            let item = popup.addItem(withTitle: choice.title, action: #selector(selectReplay(_:)), keyEquivalent: "")
            item.target = self
            if let app { item.representedObject = (choice, app) }
            item.isEnabled = choice.canReplay
            if !choice.canReplay { item.toolTip = "Choose a recording with 1–50 steps." }
        }
        popup.addItem(.separator())
        popup.addItem(withTitle: "Cancel", action: #selector(dismissReplay), keyEquivalent: "").target = self
        popup.popUp(positioning: nil, at: NSPoint(x: 0, y: button.bounds.maxY), in: button)
    }

    @objc private func dismissReplay() {}

    @objc private func chooseReplay() {
        guard !loadingReplays, readyForReplay,
              let app = NSWorkspace.shared.frontmostApplication,
              let bundle = app.bundleIdentifier else { return }
        loadingReplays = true
        Task { @MainActor in
            defer { loadingReplays = false }
            do {
                let choices = try await library.list(for: bundle)
                guard current(app) else { return }
                let name = app.localizedName ?? bundle
                replayMenu(choices.isEmpty
                    ? "No tasks for \(name). Use Start Recording to teach one."
                    : "\(name) · Choose a task to preview", app: app, choices: choices)
            } catch {
                if current(app) { replayMenu("Could not load tasks. Check the Handiwork core.") }
            }
        }
    }

    @objc private func selectReplay(_ item: NSMenuItem) {
        guard let (choice, app) = item.representedObject as? (SavedReplay, NSRunningApplication) else { return }
        previewReplay(choice, in: app)
    }

    func promptChoices(in app: NSRunningApplication) async throws -> [SavedReplay] {
        guard current(app), let bundle = app.bundleIdentifier else { throw ReplayLibrary.Failure.unavailable }
        let choices = try await library.list(for: bundle)
        guard current(app) else { throw ReplayLibrary.Failure.changed }
        return choices
    }

    func previewReplay(_ choice: SavedReplay, in app: NSRunningApplication) {
        guard choice.bundleID == app.bundleIdentifier, current(app) else { return }
        Task { @MainActor in
            do {
                try await library.start(choice) { self.current(app) }
            } catch ReplayLibrary.Failure.changed {
                if current(app) { replayMenu("The task changed. Choose it again.") }
            } catch ReplayLibrary.Failure.busy {
                if current(app) { replayMenu("Finish the current task before starting another.") }
            } catch {
                if current(app) { replayMenu("Could not confirm the replay. Check Handiwork status.") }
            }
        }
    }

    @objc private func quickPrompt() {
        onQuickPrompt?()
    }

    @objc private func openAccessibility() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func openScreenRecording() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func relaunch() {
        let bundleURL = Bundle.main.bundleURL
        Task {
            do {
                try await Self.openNewInstance(at: bundleURL)
                NSApp.terminate(nil)
            } catch {
                HandiworkLog.error("Could not relaunch Handiwork")
            }
        }
    }

    /// Starts another copy of the app at `url`, in the background. Off the main actor because the
    /// `NSRunningApplication` it gets back is not Sendable, and Swift 6.0 refuses to bring it onto
    /// the main actor even unused.
    private nonisolated static func openNewInstance(at url: URL) async throws {
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.createsNewApplicationInstance = true
        configuration.activates = false
        _ = try await NSWorkspace.shared.openApplication(at: url, configuration: configuration)
    }

    @objc private func quit() {
        NSApp.terminate(nil)
    }
}

/// Bootstraps the menu-bar agent (or the headless agent with `--no-overlay`).
@MainActor
final class DaemonApp: NSObject, NSApplicationDelegate {
    private let headless: Bool
    private var client: IPCClient?
    private var core: DaemonCore?
    private var overlay: OverlayWindowController?
    private var statusItem: NSStatusItem?
    private var statusController: StatusItemController?
    private let hotkeys = GlobalHotkeys()
    private let tap = PassiveEventTap()
    private var stateMonitor: Task<Void, Never>?
    private var eventLoop: Task<Void, Never>?
    private var workspaceObserver: NSObjectProtocol?

    init(headless: Bool) {
        self.headless = headless
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)

        let url = IPCClient.urlFromEnvironment()
        let client = IPCClient(url: url)
        self.client = client

        let overlayPresenter: any OverlayPresenting
        if headless {
            overlayPresenter = NullOverlay()
        } else {
            let o = OverlayWindowController()
            overlay = o
            overlayPresenter = o
        }

        let probe = SystemInputProbe()
        let tuning = RuntimeTuning(environment: ProcessInfo.processInfo.environment)
        HandiworkLog.info("timing: \(tuning.summary)")
        #if HANDIWORK_BENCHMARK
        HandiworkLog.info("benchmark build")
        if ProcessInfo.processInfo.environment["HANDIWORK_BENCHMARK_AUTOPILOT"] == "1" && !tuning.benchmarkAutopilot {
            HandiworkLog.info("HANDIWORK_BENCHMARK_AUTOPILOT is ignored inside Handiwork.app")
        }
        #endif
        var shortcuts = hotkeys.settings
        if !hotkeys.register(.recordToggle) { shortcuts.record = nil }
        if headless || !hotkeys.register(.quickPrompt) { shortcuts.prompt = nil }
        let sink = SocketSink(client: client)
        let core = DaemonCore(dependencies: .init(
            sink: sink,
            observer: SystemObservationService(probe: probe),
            actuator: SystemActuator(actuator: InputActuator(poster: CGEventPoster(), probe: probe, config: tuning.actuatorConfig)),
            overlay: overlayPresenter,
            hotkeys: hotkeys,
            permissions: SystemPermissions(),
            screens: SystemScreens(),
            probe: probe
        ), config: tuning.coreConfig, shortcuts: shortcuts)
        let storedFastReplay = UserDefaults.standard.bool(forKey: "fastReplay")
        core.config.fastReplay = FastReplaySetting.enabled(stored: storedFastReplay, headless: headless)
        if core.config.fastReplay { HandiworkLog.info("Fast Replay enabled") }
        else if storedFastReplay { HandiworkLog.info("Fast Replay menu setting ignored: headless") }
        self.core = core

        if !headless {
            let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
            statusItem = item
            if let button = item.button {
                let menu = NSMenu()
                item.menu = menu
                let controller = StatusItemController(core: core, shortcuts: shortcuts, button: button, menu: menu)
                controller.onQuickPrompt = { [weak self] in self?.overlay?.openPrompt() }
                overlay?.onReplaySearch = { [weak controller] app in
                    guard let controller else { throw ReplayLibrary.Failure.unavailable }
                    return try await controller.promptChoices(in: app)
                }
                overlay?.onReplayChoice = { [weak controller] app, choice in
                    controller?.previewReplay(choice, in: app)
                }
                statusController = controller
                core.onStatusChange = { [weak controller] in controller?.refresh() }
            }
        }
        overlay?.onPromptSubmit = { [weak core] mode, text in
            Task { await core?.invoke(mode: mode, prompt: text) }
        }
        overlay?.canWatchWindow = { [weak core] in core?.canWatchWindow == true }
        overlay?.onReviewedSubmit = { [weak core] mode, text, app, window in
            Task {
                guard let bundleID = app.bundleIdentifier, app.isActive else { return }
                await core?.invoke(mode: mode, prompt: text, reviewedVoiceFor: (bundleID, app.processIdentifier),
                                   expectedWindow: window)
            }
        }
        if shortcuts.doubleTapOption && !headless {
            core.onQuickPromptRequested = { [weak self] in self?.overlay?.openPrompt() }
        }

        hotkeys.onHotkey = { [weak self, weak core] key in
            switch key {
            case .recordToggle: core?.toggleRecordingFromUser()
            case .quickPrompt: self?.overlay?.openPrompt()
            case .planSpace: core?.hotkeyPressed(.space)
            case .planEscape: core?.hotkeyPressed(.escape)
            }
        }

        sink.onFailure = { [weak core] in core?.connectionDidClose() }
        tap.mayReadCharacters = { [weak core] in core?.canReadRecordingCharacters() == true }
        tap.onEvent = { [weak core] e in core?.noteTapEvent(e) }
        let takeover = TakeoverTap(probe.latch)
        core.startInputTaps = { [tap] in
            takeover.start()
            tap.start()
        }
        core.stopInputTaps = { [tap] in
            takeover.stop()
            tap.stop()
        }
        // Permission onboarding: ask once at launch, never in a loop.
        if !AXIsProcessTrusted() { SystemPermissions.requestAccessibilityOnce() }
        if !CGPreflightScreenCaptureAccess() { _ = CGRequestScreenCaptureAccess() }

        core.refreshLocalState()
        stateMonitor = Task { [weak core] in
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(1)) } catch { return }
                core?.refreshLocalState()
            }
        }

        workspaceObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: .main
        ) { [weak core, weak overlay] note in
            let bundleID = (note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication)?.bundleIdentifier ?? ""
            MainActor.assumeIsolated {
                overlay?.dismissPromptOnAppChange()
                core?.noteAppActivated(bundleID: bundleID)
            }
        }

        eventLoop = Task { [weak core] in
            await client.start { event in
                guard let core else { return }
                switch event {
                case .connected(let ticket):
                    sink.generation = ticket
                    core.connectionDidOpen()
                case .disconnected(let reason):
                    HandiworkLog.info("disconnected from core: \(reason)")
                    sink.generation = nil
                    core.connectionDidClose()
                case .message(let data): core.receive(data)
                }
            }
        }
        core.start()
        HandiworkLog.info("Handiwork \(DaemonInfo.version) running (\(headless ? "headless" : "menu bar")), core at \(IPCClient.redacted(url))")
    }

    func applicationWillTerminate(_ notification: Notification) {
        stateMonitor?.cancel()
        tap.stop()
        hotkeys.setPlanHotkeys([])
    }
}
