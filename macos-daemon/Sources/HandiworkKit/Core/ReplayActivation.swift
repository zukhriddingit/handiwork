import AppKit

/// A launcher can share its bundle ID and executable with the child that owns
/// the editor. Opening by ID again can focus the windowless launcher instead.
public enum ReplayActivation {
    public enum Result: Equatable, Sendable {
        case standard
        case ready
        case ambiguous
    }

    struct Candidate: Sendable {
        let pid: pid_t
        let parent: pid_t?
        let executable: URL?
        let hasWindow: Bool
    }

    /// Only handle the specific launcher/child case. Never pick by enumeration
    /// order or choose between independent instances of the same application.
    static func editor(in apps: [Candidate]) -> pid_t? {
        guard apps.count == 2, let child = apps.first(where: { $0.hasWindow }),
              let parent = apps.first(where: { !$0.hasWindow }),
              let executable = child.executable, parent.executable == executable,
              child.pid != parent.pid, child.parent == parent.pid else { return nil }
        return child.pid
    }

    private static func parent(of pid: pid_t) -> pid_t? {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size,
              pid_t(exactly: info.pbi_pid) == pid else { return nil }
        return pid_t(exactly: info.pbi_ppid)
    }

    @MainActor
    public static func prepare(bundleID: String) async -> Result {
        let apps = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
            .filter { !$0.isTerminated && $0.activationPolicy == .regular }
        guard apps.count > 1 else { return .standard }
        guard apps.count == 2, apps.allSatisfy({ $0.isFinishedLaunching }),
              let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements],
                                                       kCGNullWindowID) as? [[String: Any]] else {
            return .ambiguous
        }
        let candidates = apps.map { app in
            let pid = app.processIdentifier
            return Candidate(pid: pid, parent: parent(of: pid), executable: app.executableURL,
                             hasWindow: WindowList.frontWindow(of: Int(pid), in: windows) != nil)
        }
        guard let pid = editor(in: candidates),
              let app = apps.first(where: { $0.processIdentifier == pid }),
              !app.isHidden, !app.isTerminated, app.isActive || app.activate(options: []) else {
            return .ambiguous
        }
        for _ in 0..<20 {
            if Task.isCancelled || app.isTerminated { return .ambiguous }
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid,
               WindowList.frontWindow(of: Int(pid)) != nil { return .ready }
            try? await Task.sleep(for: .milliseconds(50))
        }
        return .ambiguous
    }
}
