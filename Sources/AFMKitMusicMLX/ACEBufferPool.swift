import Foundation
import MLX
import os

extension NativeACEMusic {
    /// Change weight residency only. Precision, musical context and solver settings are unchanged.
    public enum MemoryPolicy: Sendable, Equatable {
        case resident, staged

        public static func recommended(physicalMemory: UInt64) -> Self {
            physicalMemory <= 24 << 30 ? .staged : .resident
        }
    }
}

/// MLX's buffer pool is process-wide. Overlapping staged engines share one cap.
/// Never increase a tighter setting or restore over an outside change.
enum ACEBufferPool {
    private struct State {
        var users = 0
        var previous: Int?
    }

    static let limit = 256 << 20
    private static let state = OSAllocatedUnfairLock(initialState: State())
    private static let tracing = ProcessInfo.processInfo.environment["AFMKIT_MUSIC_TRACE"] == "1"

    static func trace(_ stage: @autoclosure () -> String) {
        guard tracing else { return }
        let stats = Memory.snapshot()
        let line = "ACE Music \(stage()) active=\(stats.activeMemory) cache=\(stats.cacheMemory) peak=\(stats.peakMemory)\n"
        FileHandle.standardError.write(Data(line.utf8))
    }

    static func begin() {
        state.withLock { state in
            if state.users == 0 {
                let previous = Memory.cacheLimit
                if previous > limit {
                    state.previous = previous
                    Memory.cacheLimit = limit
                }
                Memory.clearCache()
            }
            state.users += 1
        }
    }

    static func end() {
        state.withLock { state in
            state.users -= 1
            if state.users == 0 {
                Memory.clearCache()
                if let previous = state.previous, Memory.cacheLimit == limit {
                    Memory.cacheLimit = previous
                }
                state.previous = nil
            }
        }
    }
}
