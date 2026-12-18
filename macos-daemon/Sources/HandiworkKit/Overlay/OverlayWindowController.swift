import AppKit
import SwiftUI

/// Owns the overlay windows: one FlightPathPanel per screen (each drawing in its own local
/// coordinates) and the CursorHUDPanel. Panels are ordered out whenever there is nothing to draw.
@MainActor
public final class OverlayWindowController: OverlayPresenting {
    public let model: OverlayModel
    public let hudModel = HUDModel()
    private var panels: [FlightPathPanel] = []
    private let hud = CursorHUDPanel()
    private var hudHosting: NSHostingView<CursorHUDView>?
    private var cursorTracker: Task<Void, Never>?
    private var screenObserver: NSObjectProtocol?
    private var focusObserver: NSObjectProtocol?
    /// A click ripple starts when the pointer arrives: the glide time after the step is activated.
    private let pulseDelay: TimeInterval = RuntimeTuning(environment: ProcessInfo.processInfo.environment).glide + 0.02

    /// Called when the user submits the quick prompt.
    public var onPromptSubmit: (@MainActor (InvokeMode, String) -> Void)?
    public var onReviewedSubmit: (@MainActor (InvokeMode, String, NSRunningApplication, UInt32?) -> Void)?
    public var canWatchWindow: @MainActor () -> Bool = { false }
    public var onReplaySearch: (@MainActor (NSRunningApplication) async throws -> [SavedReplay])?
    public var onReplayChoice: (@MainActor (NSRunningApplication, SavedReplay) -> Void)?
    private var promptApp: NSRunningApplication?
    private var lookup: Task<Void, Never>?
    private var promptAnchor: CGPoint = .zero

    public init() {
        model = OverlayModel(mapper: CoordinateMapper(screens: SystemScreens.current()))
        rebuildPanels()
        let hosting = NSHostingView(rootView: CursorHUDView(
            model: hudModel,
            onSubmit: { [weak self] mode, text in self?.submitPrompt(mode: mode, text: text) },
            onReplay: { [weak self] choice in self?.selectReplay(choice) },
            onModeChange: { [weak self] in self?.promptModeChanged() },
            onTalk: { [weak self] in self?.talk() },
            onCancel: { [weak self] in self?.closePrompt() }
        ))
        hudHosting = hosting
        hud.contentView = hosting
        focusObserver = NotificationCenter.default.addObserver(
            forName: NSWindow.didResignKeyNotification, object: hud, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                if self?.hudModel.voice.busy == true { self?.closePrompt() }
            }
        }
        screenObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.rebuildPanels() }
        }
    }

    /// One panel per connected screen, rebuilt when the display layout changes.
    private func rebuildPanels() {
        for p in panels { p.orderOut(nil) }
        let screens = SystemScreens.current()
        model.mapper = CoordinateMapper(screens: screens)
        panels = screens.enumerated().map { i, s in
            let panel = FlightPathPanel(appKitFrame: s.appKitFrame)
            let view = NSHostingView(rootView: ScreenOverlayView(model: model, screenIndex: i))
            view.frame = NSRect(origin: .zero, size: s.appKitFrame.size)
            panel.contentView = view
            panel.setFrame(s.appKitFrame, display: false)
            return panel
        }
        refreshVisibility()
    }

    private func refreshVisibility() {
        let show = model.hasContent
        for p in panels {
            if show {
                if !p.isVisible { p.orderFrontRegardless() }
            } else if p.isVisible {
                p.orderOut(nil)
            }
        }
        if show {
            startCursorTracking()
        } else {
            cursorTracker?.cancel()
            cursorTracker = nil
        }
    }

    private func startCursorTracking() {
        guard cursorTracker == nil else { return }
        let start = model.mapper.cgPoint(fromAppKit: NSEvent.mouseLocation)
        model.cursor = start
        model.tagPoint = start
        cursorTracker = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let p = self.model.mapper.cgPoint(fromAppKit: NSEvent.mouseLocation)
                self.model.cursor = p
                // The tag eases toward the pointer (about 50 ms behind), so it trails a glide.
                let tag = self.model.tagPoint
                self.model.tagPoint = CGPoint(x: tag.x + (p.x - tag.x) * 0.28, y: tag.y + (p.y - tag.y) * 0.28)
                try? await Task.sleep(for: .milliseconds(16))
            }
        }
    }

    // MARK: OverlayPresenting

    public func setRecordingDisplay(_ display: RecordingDisplay) {
        model.recordingDisplay = display
        refreshVisibility()
    }

    public func showFlightPath(_ preview: FlightPathPreviewPayload, confirmBar: ConfirmBar?) {
        if hudModel.content == .prompt && (hudModel.liveMode || hudModel.replayOnly || hudModel.voice.busy || hudModel.voice.needsReview) {
            closePrompt()
        }
        if model.preview?.planID != preview.planID { model.previewSince = Date() }
        model.lastSource = preview.source
        model.preview = preview
        model.confirmBar = confirmBar
        if confirmBar != nil { model.activeStepID = nil }
        refreshVisibility()
    }

    public func setActiveStep(_ stepID: String?) {
        let now = Date()
        model.pulses.removeAll { now.timeIntervalSince($0.start) > ClickPulse.duration + 0.5 }
        guard stepID != model.activeStepID else { return }
        model.activeStepID = stepID
        model.activeSince = now
        guard let stepID, let preview = model.preview,
              let step = preview.steps.first(where: { $0.stepID == stepID }),
              [.click, .doubleClick, .rightClick].contains(step.action),
              let target = step.targetPoint?.cgPoint else { return }
        model.pulses.append(ClickPulse(point: target, start: now.addingTimeInterval(pulseDelay),
                                       replay: preview.source == .compiledSkill, destructive: step.riskLevel == .destructive))
    }

    public func clearFlightPath() {
        model.preview = nil
        model.confirmBar = nil
        model.activeStepID = nil
        refreshVisibility()
    }

    public func showGhostGuide(_ step: GhostGuideStepPayload) {
        model.ghost = step
        refreshVisibility()
    }

    public func clearGhostGuide() {
        model.ghost = nil
        refreshVisibility()
    }

    public func showTooltip(_ tooltip: HUDTooltipPayload) {
        if hudModel.content == .prompt { return }  // never interrupt the user's typing
        hudModel.content = .tooltip(tooltip)
        place(anchor: CGPoint(x: tooltip.x, y: tooltip.y))
        hud.setAcceptsInput(false)
        hud.orderFrontRegardless()
    }

    public func clearTooltip() {
        guard case .tooltip = hudModel.content else { return }
        hudModel.content = .hidden
        hud.orderOut(nil)
    }

    public func setHalo(_ state: HaloState) {
        if state != model.halo { model.haloSince = Date() }
        model.halo = state
        refreshVisibility()
    }

    // MARK: Quick prompt

    /// Opens the quick-prompt input at the cursor. The HUD becomes key without activating Handiwork, so
    /// the user's app stays frontmost.
    public func openPrompt() {
        hudModel.live.stop()
        hudModel.liveMode = false
        hudModel.voice.reset()
        promptApp = NSWorkspace.shared.frontmostApplication
        promptAnchor = model.mapper.cgPoint(fromAppKit: NSEvent.mouseLocation)
        hudModel.promptText = ""
        hudModel.content = .prompt
        promptModeChanged()
        place(anchor: promptAnchor)
        hud.setAcceptsInput(true)
        hud.orderFrontRegardless()
        hud.makeKey()
        // SwiftUI focus can lag one layout pass behind; put the caret in the field directly too.
        DispatchQueue.main.async { [weak self] in
            guard let self, self.hudModel.content == .prompt, let hosting = self.hudHosting,
                  let field = Self.firstTextField(in: hosting) else { return }
            self.hud.makeFirstResponder(field)
        }
    }

    public func dismissPromptOnAppChange() {
        if hudModel.content == .prompt && promptApp?.isActive != true {
            closePrompt()
        }
    }

    private func talk() {
        guard hudModel.content == .prompt, hudModel.promptText.isEmpty, hud.isKeyWindow,
              promptApp?.isActive == true, let input = LocalSpeech.make() else { return }
        hudModel.voice.start(input) { [weak self] text in
            guard let self, self.hudModel.content == .prompt, self.hud.isKeyWindow,
                  self.promptApp?.isActive == true else { return }
            self.hudModel.promptText = text
        }
    }

    private func promptModeChanged() {
        lookup?.cancel()
        hudModel.search = nil
        guard hudModel.content == .prompt else { return }
        DispatchQueue.main.async { [weak self] in
            guard let self, self.hudModel.content == .prompt else { return }
            self.place(anchor: self.promptAnchor)
        }
        if hudModel.liveMode {
            hudModel.live.configure(promptApp, allowed: canWatchWindow)
            return
        }
        guard hudModel.replayOnly else { return }
        hudModel.searchHint = "Reopen Quick Prompt in the target app."
        guard let app = promptApp, app.isActive, let bundle = app.bundleIdentifier,
              let load = onReplaySearch else { return }
        hudModel.searchHint = "Looking for saved tasks…"
        lookup = Task { [weak self] in
            do {
                let tasks = try await load(app)
                guard let self, !Task.isCancelled, app.isActive else { return }
                self.hudModel.search = ReplaySearch(tasks, bundleID: bundle)
                self.hudModel.searchHint = "\(app.localizedName ?? bundle) · Local replay · No model"
            } catch {
                guard !Task.isCancelled else { return }
                self?.hudModel.searchHint = "Replay unavailable. Check Handiwork status."
            }
        }
    }

    private func selectReplay(_ choice: SavedReplay) {
        guard hudModel.content == .prompt, hudModel.replayOnly, !hudModel.voice.busy,
              let app = promptApp, app.isActive, app.bundleIdentifier == choice.bundleID,
              hudModel.search?.results(hudModel.promptText).matches.prefix(3).contains(choice) == true
        else { return }
        closePrompt()
        onReplayChoice?(app, choice)
    }

    private static func firstTextField(in view: NSView) -> NSTextField? {
        if let field = view as? NSTextField, field.isEditable { return field }
        for sub in view.subviews {
            if let found = firstTextField(in: sub) { return found }
        }
        return nil
    }

    public func closePrompt() {
        hudModel.live.stop()
        hudModel.liveMode = false
        hudModel.voice.reset()
        lookup?.cancel()
        lookup = nil
        promptApp = nil
        hudModel.search = nil
        hudModel.promptText = ""
        hudModel.content = .hidden
        hud.setAcceptsInput(false)
        hud.orderOut(nil)
    }

    private func submitPrompt(mode: InvokeMode, text: String) {
        guard hudModel.content == .prompt, hudModel.liveMode || !hudModel.replayOnly, !hudModel.voice.busy else { return }
        let reviewed = hudModel.voice.needsReview || hudModel.liveMode
        let window = hudModel.live.reviewedWindow
        if hudModel.liveMode && (window == nil || mode != .act) { NSSound.beep(); return }
        let app = promptApp
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        closePrompt()
        if reviewed {
            guard !trimmed.isEmpty, let app, app.isActive else { return }
            onReviewedSubmit?(mode, trimmed, app, window)
            return
        }
        guard !trimmed.isEmpty || mode == .explain else { return }
        onPromptSubmit?(mode, trimmed)
    }

    private func place(anchor: CGPoint) {
        guard let hosting = hudHosting else { return }
        hosting.layoutSubtreeIfNeeded()
        var size = hosting.fittingSize
        if size.width < 10 || size.height < 10 { size = CGSize(width: 360, height: 80) }
        let cgFrame = HUDPlacement.frame(anchor: anchor, size: size, screens: model.mapper.cgScreenFrames)
        hud.setFrame(model.mapper.appKitRect(fromCG: cgFrame), display: true)
    }
}
