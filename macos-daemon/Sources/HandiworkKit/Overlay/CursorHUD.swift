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
    var replayOnly = false
    var search: ReplaySearch?
    var searchHint = ""
    var selectedMode: InvokeMode? {
        get { replayOnly ? nil : promptMode }
        set {
            if replayOnly != (newValue == nil) { promptText = "" }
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
            TextField(model.replayOnly ? "Type or dictate a saved task…" : "Ask Handiwork…", text: $m.promptText)
                .textFieldStyle(.plain)
                .font(.system(size: 15))
                .focused($promptFocused)
                .onSubmit {
                    if model.replayOnly {
                        if let task = model.search?.results(model.promptText).exact { onReplay(task) }
                        else { NSSound.beep() }
                    } else {
                        onSubmit(model.promptMode, model.promptText)
                    }
                }
                .onExitCommand { onCancel() }
            if model.replayOnly { replayResults }
        }
        .onAppear { promptFocused = true }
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
