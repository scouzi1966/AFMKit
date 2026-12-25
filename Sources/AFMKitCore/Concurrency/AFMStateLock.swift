#if canImport(os)
import os
typealias AFMStateLock<State> = OSAllocatedUnfairLock<State>
#else
import Foundation

/// Reference semantics keep copies of a download descriptor on the same lock.
final class AFMStateLock<State: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var state: State

    init(initialState: State) { state = initialState }

    func withLock<Result>(_ body: (inout State) throws -> Result) rethrows -> Result {
        try lock.withLock { try body(&state) }
    }
}
#endif
