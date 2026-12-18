import Observation
import SwiftUI

@MainActor
@Observable
public final class HUDModel {
    public enum Content: Equatable {
        case hidden
        case tooltip(HUDTooltipPayload)
        case prompt
    }

    public var content: Content = .hidden
    public var promptText = ""
    public var promptMode: InvokeMode = .act
    let voice = PromptVoice()
    let live = LiveWindow()
    var liveMode = false
    var replayOnly = false
    var search: ReplaySearch?
    var searchHint = ""
    var selectedMode: InvokeMode? {
        get { replayOnly ? nil : promptMode }
        set {
            if selectedMode == newValue { return }
            if replayOnly != (newValue == nil) || voice.needsReview { promptText = "" }
            voice.reset()
            replayOnly = newValue == nil
            if let newValue { promptMode = newValue }
        }
    }

    public init() {}
}

/// Glassmorphic pill: Hover-Ask tooltip, or the quick-prompt input.
struct CursorHUDView: View {
    let model: HUDModel
    let onSubmit: (InvokeMode, String) -> Void
    let onReplay: (SavedReplay) -> Void
    let onModeChange: () -> Void
    let onTalk: () -> Void
    let onCancel: () -> Void
    /// The quick prompt is opened by a hotkey; typing must land in it without a click.
    @FocusState private var promptFocused: Bool

    var body: some View {
        Group {
            switch model.content {
            case .hidden:
                EmptyView()
            case .tooltip(let t):
                tooltip(t)
            case .prompt:
                prompt
            }
        }
        .padding(14)
        .frame(width: 360, alignment: .leading)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(Color.white.opacity(0.18), lineWidth: 1))
        .fixedSize(horizontal: false, vertical: true)
    }

    private func markdown(_ s: String) -> AttributedString {
        (try? AttributedString(markdown: s, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(s)
    }

    @ViewBuilder
    private func tooltip(_ t: HUDTooltipPayload) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text(t.title).font(.system(size: 14, weight: .semibold, design: .rounded))
                Spacer(minLength: 4)
                if let c = t.confidence, c.isFinite {
                    Text("\(Int((c * 100).rounded()))%")
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
            }
            Text(markdown(t.markdownBody)).font(.system(size: 12.5)).fixedSize(horizontal: false, vertical: true)
            if let hint = t.memoryHint, !hint.isEmpty {
                Label(hint, systemImage: "clock.arrow.circlepath")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
        }
    }

    @ViewBuilder
    private var prompt: some View {
        @Bindable var m = model
        VStack(alignment: .leading, spacing: 8) {
            if model.liveMode {
                liveHeader
            } else {
                HStack {
                    Picker("", selection: $m.selectedMode) {
                        Text("Act").tag(InvokeMode?.some(.act))
                        Text("Guide").tag(InvokeMode?.some(.guide))
                        Text("Explain").tag(InvokeMode?.some(.explain))
                        Text("Replay").tag(InvokeMode?.none)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .onChange(of: model.replayOnly) { _, _ in
                        onModeChange()
                        promptFocused = true
                    }
                    Button("Live") { switchLive(true) }.disabled(model.voice.busy)
                }
            }
            TextField(model.liveMode ? "Ask about this window…" : (model.replayOnly ? "Find a saved task…" : "Ask Handiwork…"), text: $m.promptText)
                .textFieldStyle(.plain)
                .font(.system(size: 15))
                .focused($promptFocused)
                .disabled(model.voice.busy)
                .onSubmit {
                    guard !model.voice.busy else { return }
                    if model.liveMode {
                        if model.live.running && canAsk { askLive() }
                    } else if model.replayOnly {
                        if let task = model.search?.results(model.promptText).exact { onReplay(task) }
                        else { NSSound.beep() }
                    } else {
                        onSubmit(model.promptMode, model.promptText)
                    }
                }
            if LocalSpeech.supported {
                voiceRow
            } else {
                Label("Talk unavailable here. Type or use macOS Dictation.", systemImage: "mic.slash")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if model.liveMode { liveButtons.disabled(model.voice.busy) }
            else if model.replayOnly { replayResults.disabled(model.voice.busy) }
        }
        .onAppear { promptFocused = true }
        .onExitCommand { onCancel() }
        .onChange(of: model.voice.busy) { _, busy in if !busy { promptFocused = true } }
    }

    private func switchLive(_ enabled: Bool) {
        model.voice.reset()
        model.live.stop()
        model.promptText = ""
        model.liveMode = enabled
        onModeChange()
        promptFocused = true
    }

    private var liveHeader: some View {
        let live = model.live
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Button("Back", systemImage: "chevron.left") { switchLive(false) }.controlSize(.small)
                Circle().fill(live.running ? Color.red : Color.secondary).frame(width: 7, height: 7)
                Text(live.appName).fontWeight(.medium).lineLimit(1)
                Spacer(minLength: 0)
                if let feed = live.feed {
                    Text("\(feed.destination.name) · \(feed.count)/\(feed.destination.limit)").monospacedDigit()
                    Button("Stop") { onCancel() }.tint(.red)
                }
            }
            .frame(height: 24)
            Group {
                if let feed = live.feed {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(feed.busy ? "Reading window…" : "Live · Watching for changes").foregroundStyle(.secondary)
                        ScrollView {
                            Text(verbatim: feed.answer.isEmpty ? "Ask a question or change the window." : feed.answer)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                } else if let target = live.destination {
                    VStack(alignment: .leading, spacing: 5) {
                        Text("\(target.name) · \(target.model)").lineLimit(1).fontWeight(.medium)
                        Text("Shares snapshots of this window, your question and the last answer for up to 90 seconds. Avoid private content.")
                        Text(target.provider == .local ? "Up to 30 requests to your local server." : "Up to 6 paid requests to \(target.name).")
                            .foregroundStyle(.secondary)
                    }
                } else {
                    ScrollView { Text(verbatim: live.message).frame(maxWidth: .infinity, alignment: .leading) }
                }
            }
            .frame(height: 100, alignment: .topLeading)
            Divider()
        }
    }

    private var canAsk: Bool {
        model.promptText.unicodeScalars.count <= 1000 && model.live.feed?.count != model.live.destination?.limit
    }

    private func askLive() {
        model.live.ask(model.promptText)
        model.promptText = ""
        model.voice.reset()
        promptFocused = true
    }

    private var liveButtons: some View {
        let live = model.live
        return HStack {
            if live.running {
                Button("Ask") { askLive() }.disabled(!canAsk || model.promptText.isEmpty)
                Spacer()
                Button("Plan task…") { onSubmit(.act, model.promptText) }
                    .disabled(!canAsk || model.promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    .help("End Live. Use the normal Act context and model to plan your command. Review before running.")
            } else if let target = live.destination {
                Button(target.provider == .local ? "Start Live" : "Share with \(target.name)") {
                    live.start(model.promptText)
                    model.promptText = ""
                    model.voice.reset()
                    promptFocused = true
                }.buttonStyle(.borderedProminent).disabled(!canAsk)
            } else {
                Button("Close") { onCancel() }
            }
        }
        .frame(height: 26)
    }

    private var voiceRow: some View {
        let voice = model.voice
        return HStack(spacing: 8) {
            if voice.state == .listening {
                Button("Finish", systemImage: "stop.fill") { voice.finish() }.tint(.red)
            } else if !voice.busy {
                Button("Talk", systemImage: "mic") { onTalk() }
                    .disabled(!model.promptText.isEmpty)
                    .help("Clear the field to speak in US English. Review the text before sending.")
            }
            Group {
                switch voice.state {
                case .idle: Text(model.promptText.isEmpty ? "On-device speech · English (US)" : "Clear text to use Talk")
                case .starting: Text("Preparing microphone…")
                case .listening: Text(voice.partial.isEmpty ? "Listening…" : voice.partial)
                case .finishing: Text("Finishing…")
                case .review: Text(model.liveMode ? "Review before sharing or planning." : (model.replayOnly ? "Check the name before preview." : "Return may send text and app context to your model."))
                case .failed(let reason): Text(reason)
                }
            }.font(.caption).foregroundStyle(.secondary).lineLimit(2).truncationMode(.head)
            Spacer(minLength: 0)
            if voice.busy { Button("Cancel") { voice.reset() }.keyboardShortcut(.cancelAction) }
        }
        .controlSize(.small)
        .frame(height: 36, alignment: .leading)
    }

    private var replayResults: some View {
        let hits = model.search?.results(model.promptText)
        return VStack(alignment: .leading, spacing: 7) {
            Divider()
            Text(model.searchHint).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            if let hits {
                if hits.matches.isEmpty { Text("No matching tasks in this app.").font(.callout) }
                ForEach(Array(hits.matches.prefix(3).enumerated()), id: \.offset) { _, task in
                    Button { onReplay(task) } label: {
                        HStack {
                            Image(systemName: "play.circle")
                            Text(task.title).lineLimit(1).truncationMode(.middle)
                            Spacer(minLength: 0)
                            if task == hits.exact { Image(systemName: "return") }
                        }.contentShape(Rectangle())
                    }.buttonStyle(.plain).help(task.title)
                }
                Spacer(minLength: 0)
                Text(hits.matches.count > 3 ? "Showing 3 of \(hits.matches.count). Keep typing to narrow." :
                        "Choose to preview · Space approves · Esc cancels")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }.frame(height: 132, alignment: .topLeading)
    }
}
