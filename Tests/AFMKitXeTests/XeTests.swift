import AFMKitCore
import AFMKitInference
import AFMOpenAICompat
import Foundation
import XCTest
@testable import AFMKitXe

final class XeTests: XCTestCase {
    func testSplitUTF8AndStop() {
        var stream = XeOutput(stops: ["STOP", "END"])
        let bytes = Array("🎹".utf8)
        XCTAssertEqual(stream.append(Array(bytes.prefix(2))), "")
        XCTAssertEqual(stream.append(Array(bytes.suffix(2)) + Array("ST".utf8)), "🎹")
        XCTAssertEqual(stream.append(Array("OPafter".utf8)), "")
        XCTAssertTrue(stream.stopped)
        XCTAssertEqual(stream.finish(), "")
    }

    func testMismatchedStopAndIncompleteSuffix() {
        var stream = XeOutput(stops: ["stop"])
        XCTAssertEqual(stream.append(Array("first".utf8)), "fir")
        XCTAssertEqual(stream.append(Array(" step s".utf8)), "st step ")
        XCTAssertEqual(stream.finish(), "s")
    }

    #if Xe
    func testCatalogRejectsOverridesAndUnsupportedRequests() async throws {
        let config = try XeConfiguration(modelID: "test", file: URL(fileURLWithPath: "/missing.gguf"),
                                         pciAddress: "0000:00:00.0")
        XCTAssertThrowsError(try XeProvider(models: [config, config]))
        let provider = try XeProvider(models: [config])
        XCTAssertThrowsError(try provider.makeModel(id: "unknown", configuration: .init()))
        XCTAssertThrowsError(try provider.makeModel(id: "test", configuration: .init(values: ["file": .string("/path")])))
        let model = XeLanguageModel(configuration: config)
        for options in [AFMGenerationOptions(temperature: .nan), .init(maximumResponseTokens: 0),
                        .init(topP: 2), .init(seed: -1), .init(responseConstraint: .jsonObject)] {
            do {
                _ = try await model.respond(to: AFMRequest(messages: [], options: options))
                XCTFail("Expected rejection before GPU access")
            } catch AFMError.invalidRequest {} catch AFMError.unsupportedCapability {}
        }
    }
    #endif
}
