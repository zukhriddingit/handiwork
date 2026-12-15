import Foundation

/// Observation work must never use the step watchdog or its cancellation slot.
enum ObservationLimit {
    static let focus: Duration = .milliseconds(500)
    // 600 nodes at three 2 ms calls each, plus a separate short sheet retry.
    // Includes queueing, AX, panel settle, JPEG/base64 and focus. Leave a
    // full second of the 10 s IPC allowance for encoding and delivery.
    static let work: Duration = .seconds(9)
    static let walk: Duration = .milliseconds(3800)
    static let retry: Duration = .milliseconds(800)
    static let grace: Duration = .milliseconds(200)
    static let settle: Duration = .milliseconds(150)

    /// A synchronous AX call may ignore cancellation. Stop waiting without
    /// joining it. Its eventual result has no path back to a later request.
    @MainActor
    static func run<T: Sendable>(until deadline: ContinuousClock.Instant,
                                 _ work: @escaping @MainActor @Sendable () async -> T) async -> T? {
        guard !Task.isCancelled, .now < deadline else { return nil }
        let (stream, reply) = AsyncStream.makeStream(of: T.self, bufferingPolicy: .bufferingOldest(1))
        let worker = Task {
            let result = await work()
            if !Task.isCancelled, .now < deadline { reply.yield(result) }
            reply.finish()
        }
        let timer = Task.detached {
            try await Task.sleep(until: deadline, clock: .continuous)
            reply.finish()
        }
        defer { worker.cancel(); timer.cancel() }
        var iterator = stream.makeAsyncIterator()
        return await iterator.next()
    }
}

/// Per-request elapsed milliseconds. No window titles, control names or image data.
@MainActor
final class ObservationTiming {
    @TaskLocal static var current: ObservationTiming?
    let deadline = ContinuousClock.now + ObservationLimit.work
    let clock: any DaemonClock
    private let received: TimeInterval
    var focus = 0
    var ax = 0
    var settle = 0
    var capture = 0
    var retries = 0
    var focusTimedOut = false

    init(_ clock: any DaemonClock) {
        self.clock = clock
        received = clock.now()
    }

    var elapsed: Int { Int(((clock.now() - received) * 1000).rounded()) }

    func line(_ id: String, tree: AXTree?, encode: Int) -> String {
        let depth = tree?.nodes.compactMap(\.depth).max() ?? 0
        return "observation \(id) ms durations focus=\(focus) ax=\(ax) nodes=\(tree?.nodes.count ?? 0) depth=\(depth)"
            + " truncated=\(tree?.truncated == true) settle=\(settle) retries=\(retries) capture=\(capture)"
            + " encode=\(encode) total=\(elapsed) focusTimeout=\(focusTimedOut)"
    }
}
