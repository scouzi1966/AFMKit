import XCTest
@testable import AFMKitMLX

final class AFMInferenceProfileTests: XCTestCase {
    typealias Profile = AFMInferenceProfile
    let ultra = Profile.Hardware(device: "Apple M3 Ultra", workingSet: 336 << 30)
    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    func testQualifiedDeepSeek() throws {
        let speed = Profile(base: .speed)
        let plan = try speed.resolve(modelID: "ds", family: .deepseek1214, hardware: ultra)
        XCTAssertTrue(plan.approximate)
        XCTAssertEqual(plan.environment["AFM_V41_DSPARK"], "5")
        XCTAssertEqual(plan.environment["AFM_V41_BATCH"], "1")
        XCTAssertEqual(plan.environment["AFM_V41_WIDE_PREFILL"], "1")
        XCTAssertEqual(plan.prefillStepSize, 8192)
        XCTAssertEqual(plan.concurrent, 8)
        XCTAssertFalse(plan.prefixCaching)
        XCTAssertFalse(plan.notes.isEmpty)
        for base in [AFMInferencePreset.quality, .balanced] {
            let safe = try Profile(base: base).resolve(modelID: "ds", family: .deepseek1214, hardware: ultra)
            XCTAssertEqual(safe.prefillStepSize, 512)
            XCTAssertTrue(safe.environment.isEmpty)
            XCTAssertFalse(safe.approximate)
        }
    }

    func testHardwareFallbackAndOtherModels() throws {
        for hw in [Profile.Hardware(device: "Apple M3 Ultra", workingSet: 335 << 30),
                   .init(device: "Apple M4 Pro", workingSet: 400 << 30)] {
            let plan = try Profile(base: .speed).resolve(modelID: "ds", family: .deepseek1214, hardware: hw)
            XCTAssertFalse(plan.approximate)
            XCTAssertFalse(plan.notes.isEmpty)
        }
        for family in [Profile.Family.other, .qwen4, .muse] {
            let plan = try Profile(base: .speed).resolve(modelID: "DeepSeek-V4.1-Flash-1214", family: family, hardware: ultra)
            XCTAssertTrue(plan.environment.isEmpty)
            XCTAssertFalse(plan.mtp)
        }
    }

    func testMuseAssistanceIsOptInAndLocal() throws {
        let path = try temporaryDirectory()
        var input = Profile(base: .balanced)
        input.assistant = path.path
        XCTAssertThrowsError(try input.resolve(modelID: "m", family: .muse, hardware: ultra))
        try Data(#"{"architectures":["DFlash2DraftModel"]}"#.utf8).write(to: path.appendingPathComponent("config.json"))
        let balanced = try input.resolve(modelID: "m", family: .muse, hardware: ultra)
        XCTAssertTrue(balanced.mtp)
        XCTAssertEqual(balanced.mtpDepth, 3)
        input.base = .speed
        XCTAssertEqual(try input.resolve(modelID: "m", family: .muse, hardware: ultra).mtpDepth, 7)
        input.mtpDepth = 2
        XCTAssertEqual(try input.resolve(modelID: "m", family: .muse, hardware: ultra).mtpDepth, 2)
    }

    func testCustomProfileStorageAndModelBinding() throws {
        let store = AFMInferenceProfileStore(directory: try temporaryDirectory())
        var input = Profile()
        input.model = "org/model"
        input.prefillStepSize = 1024
        input.prefixCaching = false
        input.concurrent = 4
        try store.saveCopy(input, named: "my-chat")
        XCTAssertEqual(try store.load("my-chat"), input)
        XCTAssertThrowsError(try store.saveCopy(.init(), named: "my-chat"))
        XCTAssertEqual(try store.load("my-chat"), input)
        XCTAssertEqual(try store.names(), ["quality", "balanced", "speed", "my-chat"])
        XCTAssertThrowsError(try input.resolve(modelID: "another", family: .other, hardware: ultra))
        for name in ["quality", "pick", "a/b", "../foo", ".bad", "--help", "a\n"] {
            XCTAssertThrowsError(try store.saveCopy(input, named: name))
        }
    }

    func testInvalidOrUnsupportedOverrides() throws {
        let store = AFMInferenceProfileStore(directory: try temporaryDirectory())
        for json in [#"{"base":"speed","version":2}"#, #"{"base":"quality","version":1,"shell":"foo"}"#,
                     #"{"base":"balanced","version":1,"kvBits":3}"#] {
            try Data(json.utf8).write(to: store.file(for: "custom"))
            XCTAssertThrowsError(try store.load("custom"))
        }
        var profile = Profile()
        profile.concurrent = 4
        XCTAssertThrowsError(try profile.resolve(modelID: "x", family: .deepseek1214, hardware: ultra))
        profile.base = .speed
        profile.concurrent = 9
        XCTAssertThrowsError(try profile.resolve(modelID: "x", family: .deepseek1214, hardware: ultra))
    }
}

extension AFMInferenceProfileTests {
    func testProfileLeavesReasoningAndSamplingAlone() throws {
        var custom = Profile()
        custom.concurrent = 4
        custom.prefixCaching = false
        custom.prefillStepSize = 1024
        let config = AFMMLXRuntimeConfiguration(forceVLM: true, forceDisableThinking: true)
        let plan = try custom.resolve(modelID: "q", family: .qwen4, hardware: ultra)
        let applied = try config.applying(plan)
        XCTAssertEqual(applied.maxConcurrent, 4)
        XCTAssertEqual(applied.prefillStepSize, 1024)
        XCTAssertFalse(applied.enablePrefixCaching)
        XCTAssertTrue(applied.forceVLM)
        XCTAssertTrue(applied.forceDisableThinking)
    }

    func testRejectConflictingProcessEnvironment() throws {
        let fast = try Profile(base: .speed).resolve(modelID: "ds", family: .deepseek1214, hardware: ultra)
        XCTAssertThrowsError(try fast.validateEnvironment([:]))
        try fast.validateEnvironment(fast.environment)
        let full = try Profile().resolve(modelID: "ds", family: .deepseek1214, hardware: ultra)
        XCTAssertThrowsError(try full.validateEnvironment(fast.environment))
        try full.validateEnvironment(["AFM_V41_STATS": "1"])
    }
}
