import ApplicationServices
import Foundation
import Synchronization

/// One absolute deadline across menu, window, origin fallback and web wake reads.
/// An independent instance bounds structural reads during a drag release.
final class AXWalkBudget: Sendable {
    @TaskLocal static var current: AXWalkBudget?

    let deadline: ContinuousClock.Instant
    private let missing = Mutex(false)
    static var incomplete: Bool { exhausted || current?.missing.withLock { $0 } == true }

    static func structural(_ status: AXError, required: Bool = false) {
        switch status {
        case .success, .invalidUIElement: return
        case .attributeUnsupported, .noValue:
            if !required { return }
        default: break
        }
        current?.missing.withLock { $0 = true }
    }

    private let failures = Mutex(0)
    // Leave room for focused window -> main window -> windows list.
    private static let consecutiveLimit = 3

    init(until deadline: ContinuousClock.Instant) {
        self.deadline = deadline
    }

    static var exhausted: Bool {
        if Task.isCancelled { return true }
        guard let budget = current else { return false }
        return .now >= budget.deadline || budget.failures.withLock { $0 >= consecutiveLimit }
    }

    /// The application element's timeout is not a walk limit. In particular
    /// a panel can hand back children served by another process.
    static func prepare(_ element: AXUIElement) -> Bool {
        guard let budget = current else { return true }
        guard !exhausted else { return false }
        let remaining = (budget.deadline - .now).components
        let seconds = Float(remaining.seconds) + Float(remaining.attoseconds) / 1e18
        guard seconds > 0 else { return false }
        AXUIElementSetMessagingTimeout(element, min(seconds, 0.15))
        return true
    }

    /// A stale child is local to that element. A single fast error is also
    /// common on optional attributes. Stop on a stall or a sustained failure.
    static func checked(_ read: @autoclosure () -> AXError) -> AXError {
        guard let budget = current else { return read() }
        let start = ContinuousClock.now
        let status = read()
        let stalled = ContinuousClock.now - start >= .milliseconds(100)
        budget.failures.withLock { count in
            guard count < consecutiveLimit else { return }
            count = status != .cannotComplete ? 0 : (stalled ? consecutiveLimit : count + 1)
        }
        return status
    }
}
