import XCTest
@testable import AFMKitMLX

final class AFMMLXRuntimeMemoryControllerTests: XCTestCase {
    func testBufferPoolCanOnlyLowerTheDeviceDefault() {
        let unit = AFMMLXRuntimeMemoryController.bytesPerMB
        func limit(_ setting: String?, defaultMB: Int = 8192) -> Int {
            AFMMLXRuntimeMemoryController.bufferPoolBytes(
                defaultBytes: defaultMB * unit,
                environment: setting.map { ["AFM_MLX_BUFFER_POOL_MB": $0] } ?? [:])
        }
        XCTAssertEqual(limit("4096"), 4096 * unit)
        XCTAssertEqual(limit("3072"), 3072 * unit)
        XCTAssertEqual(limit("4096", defaultMB: 512), 512 * unit)
        XCTAssertEqual(limit(nil), 8192 * unit)
        for value in ["", "0", "-1", "4GB", "8193", String(Int.max)] {
            XCTAssertEqual(limit(value), 8192 * unit)
        }
    }

    func testGPUCacheLimitScalesWithUnifiedMemory() {
        let gib = UInt64(AFMMLXRuntimeMemoryController.bytesPerGB)

        XCTAssertEqual(
            AFMMLXRuntimeMemoryController.optimalGPUCacheLimitMB(
                physicalMemoryBytes: 8 * gib),
            128)
        XCTAssertEqual(
            AFMMLXRuntimeMemoryController.optimalGPUCacheLimitMB(
                physicalMemoryBytes: 16 * gib),
            256)
        XCTAssertEqual(
            AFMMLXRuntimeMemoryController.optimalGPUCacheLimitMB(
                physicalMemoryBytes: 32 * gib),
            512)
        XCTAssertEqual(
            AFMMLXRuntimeMemoryController.optimalGPUCacheLimitMB(
                physicalMemoryBytes: 64 * gib),
            1_024)
        XCTAssertEqual(
            AFMMLXRuntimeMemoryController.optimalGPUCacheLimitMB(
                physicalMemoryBytes: 128 * gib),
            2_048)
        XCTAssertEqual(
            AFMMLXRuntimeMemoryController.optimalGPUCacheLimitMB(
                physicalMemoryBytes: 256 * gib),
            4_096)
        XCTAssertEqual(
            AFMMLXRuntimeMemoryController.optimalGPUCacheLimitMB(
                physicalMemoryBytes: 512 * gib),
            8_192)
    }
}
