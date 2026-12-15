/// Fast Replay is a local opt-in from the menu bar, stored in the user's defaults. A headless
/// daemon (`--no-overlay`, benchmark runs) has no menu to show or change it, so the stored value
/// never applies there. Nothing over IPC or the environment turns it on.
public enum FastReplaySetting {
    public static func enabled(stored: Bool, headless: Bool) -> Bool {
        stored && !headless
    }
}
