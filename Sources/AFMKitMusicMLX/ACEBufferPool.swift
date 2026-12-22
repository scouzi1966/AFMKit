import Foundation
import MLX

extension NativeACEMusic {
    /// Change weight residency only. Precision, musical context and solver settings are unchanged.
    public enum MemoryPolicy: Sendable, Equatable {
        case resident, staged

        public static func recommended(physicalMemory: UInt64) -> Self {
            physicalMemory <= 24 << 30 ? .staged : .resident
        }
    }
}

/// Release unused buffers at stage boundaries. The host owns the process-wide
/// MLX cache policy and may change it at any time, including during a render.
enum ACEBufferPool {
    private static let tracing = ProcessInfo.processInfo.environment["AFMKIT_MUSIC_TRACE"] == "1"

    static func trace(_ stage: @autoclosure () -> String) {
        guard tracing else { return }
        let stats = Memory.snapshot()
        let line = "ACE Music \(stage()) active=\(stats.activeMemory) cache=\(stats.cacheMemory) peak=\(stats.peakMemory)\n"
        FileHandle.standardError.write(Data(line.utf8))
    }

    static func begin() { Memory.clearCache() }
    static func end() { Memory.clearCache() }
}
