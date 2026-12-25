import AFMKitCore
import Foundation
import XCTest
@testable import AFMKitXe

final class ConfigurationTests: XCTestCase {
    func testDeviceAndModelAreHostOwned() throws {
        let file = URL(fileURLWithPath: "/models/test.gguf")
        let config = try XeConfiguration(modelID: "test", file: file, pciAddress: "0000:6C:00.0")
        XCTAssertEqual(config.pciAddress, "0000:6c:00.0")
        XCTAssertEqual(config.descriptor.privacyBoundary, .device)
        XCTAssertEqual(config.descriptor.requiresNetwork, false)
        XCTAssertEqual(config.descriptor.capabilities, [.text, .streaming])
        XCTAssertEqual(config.backend, .vulkan)
        let other = try XeConfiguration(modelID: "test", file: file, pciAddress: config.pciAddress, backend: .sycl)
        XCTAssertEqual(other.descriptor.metadata["backend"], .string("sycl"))
        XCTAssertNotEqual(config, other)
        XCTAssertThrowsError(try XeConfiguration(modelID: "test", file: file, pciAddress: "auto"))
        XCTAssertThrowsError(try XeConfiguration(modelID: "test", file: file, pciAddress: config.pciAddress, contextSize: -1))
        XCTAssertThrowsError(try XeConfiguration(modelID: "test", file: XCTUnwrap(URL(string: "https://example.org")),
                                                 pciAddress: config.pciAddress))
    }
}
