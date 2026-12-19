import Foundation

/// Only task names and identifiers participate. Never interpret partial speech as an action.
struct ReplaySearch {
    private let items: [(task: SavedReplay, key: String)]

    init(_ tasks: [SavedReplay], bundleID: String) {
        items = tasks.compactMap { task in
            guard task.bundleID == bundleID, task.canReplay else { return nil }
            let name = Self.key(task.name ?? "")
            return (task, name.isEmpty ? Self.key(task.skillID) : name)
        }
    }

    private static func key(_ text: String) -> String {
        // Dictation often adds a trailing period. Preserve internal punctuation, digits and negations.
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let phrase = trimmed.hasSuffix(".") ? String(trimmed.dropLast()) : trimmed
        return phrase.lowercased().split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    struct Results {
        let matches: [SavedReplay]
        let exact: SavedReplay?
    }

    func results(_ text: String) -> Results {
        let query = Self.key(text)
        let exact = items.filter { !query.isEmpty && $0.key == query }
        let other = items.filter { query.isEmpty || ($0.key != query && $0.key.contains(query)) }
        return Results(matches: (exact + other).map(\.task), exact: exact.count == 1 ? exact[0].task : nil)
    }
}
