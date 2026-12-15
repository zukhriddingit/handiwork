import Foundation
@testable import HandiworkKit
import Testing

@Suite("Replay app activation")
struct ReplayActivationTests {
    typealias Candidate = ReplayActivation.Candidate

    private func candidate(_ pid: pid_t, parent: pid_t? = 1, window: Bool = false,
                           path: String? = "/Applications/Editor.app/Contents/MacOS/Editor") -> Candidate {
        Candidate(pid: pid, parent: parent, executable: path.map { URL(fileURLWithPath: $0) }, hasWindow: window)
    }

    @Test("an editor and its windowless launcher can share one executable")
    func childWindow() {
        let parent = candidate(80)
        let child = candidate(81, parent: 80, window: true)
        #expect(ReplayActivation.editor(in: [parent, child]) == 81)
        #expect(ReplayActivation.editor(in: [child, parent]) == 81)
    }

    @Test("never guess from PID order, bundle alone or incomplete ownership evidence")
    func ambiguous() {
        let launcher = candidate(80)
        let child = candidate(81, parent: 80, window: true)
        let cases: [[Candidate]] = [
            [], [child], [launcher, child, candidate(82)],
            [launcher, candidate(81, window: true)],
            [launcher, candidate(81, parent: nil, window: true)],
            [launcher, candidate(81, parent: 80, window: true, path: nil)],
            [launcher, candidate(81, parent: 80, window: true, path: "/other/Editor")],
            [launcher, candidate(81, parent: 80)],
            [candidate(80, window: true), child],
            [candidate(80, window: true), candidate(81, parent: 80)],
        ]
        for apps in cases {
            #expect(ReplayActivation.editor(in: apps) == nil)
        }
    }

    @Test("the activation helper takes exactly one ID and no other modes")
    func arguments() {
        let command = ["d", "--prepare-replay-app"]
        #expect(DaemonArguments.parse(command + ["org.example.App"]) == .prepareReplayApp("org.example.App"))
        for args in [command, command + [""], command + ["a b"], command + ["--selftest"],
                     command + ["org.example.App", "--dump-observation"], ["d", "--selftest"] + command.dropFirst()] {
            guard case .invalid = DaemonArguments.parse(args) else {
                Issue.record("Accepted unexpected activation arguments")
                continue
            }
        }
    }
}
