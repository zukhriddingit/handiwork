import Foundation

/// Only phase offsets cross the actuator, main and watchdog queues. Never retain the action payload.
final class StepTiming: @unchecked Sendable {
    enum Phase: String, CaseIterable {
        case unreadableTargetWait, editableWait, checksDone, movesPosted, arrived, pressed, actuated, settled, focusDone, hashDone
    }

    let received: TimeInterval
    let clock: any DaemonClock
    let reply = OnceFlag()
    private let lock = NSLock()
    private var times: [Phase: Int] = [:]

    init(_ clock: any DaemonClock) {
        self.clock = clock
        received = clock.now()
    }

    func mark(_ phase: Phase) {
        let ms = Int((clock.now() - received) * 1000)
        lock.withLock { times[phase] = ms }
    }

    func log(_ id: String) {
        let ms = Int((clock.now() - received) * 1000)
        let snapshot = lock.withLock { times }
        let phases = Phase.allCases.map { "\($0.rawValue)=\(snapshot[$0].map(String.init) ?? "-")" }
        HandiworkLog.info("step \(id) ms received=0 \(phases.joined(separator: " ")) replied=\(ms)")
    }
}

/// Keep synchronous AX calls off both the main actor and Swift's cooperative pool.
actor StepProbe {
    private let queue: DispatchSerialQueue

    init(label: String = "handiwork.step-probe") {
        queue = DispatchSerialQueue(label: label, qos: .userInitiated)
    }
    nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

    func read<T: Sendable>(_ probe: any PhysicalInputProbe, _ body: @Sendable (any PhysicalInputProbe) -> T) -> T? {
        guard !Task.isCancelled else { return nil }
        return body(probe)
    }
}
