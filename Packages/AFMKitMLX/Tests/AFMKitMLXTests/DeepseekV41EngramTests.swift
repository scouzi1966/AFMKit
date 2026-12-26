import Foundation
import MLX
import XCTest
@testable import AFMKitMLX

final class DeepseekV41EngramTests: XCTestCase {
    func testByteLevelKeysPreservePartialTokensAndNormalizeAccents() {
        let key = V41EngramVocabulary.normalizedKey
        XCTAssertEqual(key("ĠThe"), key("THE"))
        XCTAssertEqual(key("ĠcafÃ©"), "cafe")
        XCTAssertEqual(key("ĠĊĠ"), " ")
        XCTAssertEqual(key("à¦¾à¦°"), "র") // Bengali spacing mark followed by a letter
        XCTAssertEqual(key("®à¯į"), "®à¯į") // partial UTF-8 followed by a combining mark
        XCTAssertNotEqual(key("®à¯į"), key("®à¦¼"))
    }

    func testSecondTableLookbackAcrossPrefillAndDecode() throws {
        let config: [String: Any] = [
            "num_hidden_layers": 15,
            "compress_ratios": Array(repeating: 0, count: 15),
            "kv_source_layer_ids": [Int](),
            "index_source_layer_ids": [Int](),
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384_006_168, 384_016_682],
            "engram_max_ngram_size": 4,
            "engram_n_heads": 8,
            "engram_vocab_size": 16_000_000
        ]
        let layout = try JSONDecoder().decode(
            AFMDeepseekV41Layout.self, from: JSONSerialization.data(withJSONObject: config))
        let table = try XCTUnwrap(layout.layers[14].engram)
        // Official 1214 tokenizer and NumPy hash oracle for "The moon is bright."
        let tokens = [671, 17_408, 344, 11_533, 16]
        var lookup = [Int64](repeating: 0, count: 17_409)
        lookup[2] = 2
        for (token, compressed) in zip(tokens, [Int64(237), 12_888, 242, 9_387, 16]) {
            lookup[token] = compressed
        }
        func hash(_ ids: [Int], history: [Int] = []) throws -> [Int] {
            try V41Engram.rowIndices(table: table, layer: 14, tokenMap: lookup, tokens: ids, history: history)
        }
        let full = try hash(tokens)
        let decoded = try hash([16], history: Array(tokens.dropLast()))
        XCTAssertEqual(Array(full.suffix(24)), decoded)
        XCTAssertEqual(decoded, [
            10_687_624, 18_567_707, 47_723_063, 51_461_692, 77_422_435, 95_530_662,
            100_321_392, 120_553_312, 137_504_512, 155_085_718, 175_224_346, 178_791_172,
            207_749_142, 209_489_762, 225_762_898, 253_273_012, 256_611_041, 273_753_406,
            302_370_475, 319_490_844, 330_388_573, 344_439_241, 356_067_103, 382_488_905
        ])
        XCTAssertThrowsError(try hash([-1]))
        XCTAssertThrowsError(try hash([16], history: [lookup.count]))
    }

    func testSelectedRowsRetainOrderAndDuplicatesAndRejectInvalidRanges() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: file) }
        let a = Data(repeating: 0x38, count: 256)
        let b = Data(repeating: 0xb8, count: 256)
        let first = Data(repeating: 127, count: 8)
        let second = Data(repeating: 126, count: 8)
        try (Data([0, 1]) + a + b + first + second).write(to: file)
        let storage = try V41EngramStorage(values: (file, 2, 512), scales: (file, 514, 16), rowCount: 2)
        let expected = (b + second) + (a + first) + (b + second)
        XCTAssertEqual(try storage.gather([1, 0, 1]), expected)
        let cached = try V41EngramStorage(values: (file, 2, 512), scales: (file, 514, 16),
                                          rowCount: 2, cacheRows: 1)
        XCTAssertEqual(try cached.gather([1, 0, 1]), expected)
        XCTAssertEqual(try cached.gather([1, 0, 1]), expected)
        XCTAssertEqual(try cached.gather([0, 1, 0]), try storage.gather([0, 1, 0]))
        let repeated = (0..<1536).map { ($0 / 3) % 2 }
        XCTAssertEqual(try cached.gather(repeated), try storage.gather(repeated))
        let good = V41Engram.Read(cached, rows: [1, 0, 1])
        let invalid = V41Engram.Read(cached, rows: [2])
        XCTAssertThrowsError(try invalid.get())
        XCTAssertEqual(try good.get(), expected)
        XCTAssertThrowsError(try cached.gather([2]))
        XCTAssertThrowsError(try storage.gather([-1]))
        XCTAssertThrowsError(try storage.gather([2]))
        XCTAssertThrowsError(try V41EngramStorage(
            values: (file, 2, 512), scales: (file, 515, 16), rowCount: 2))
        try Data().write(to: file)
        XCTAssertThrowsError(try storage.gather([1]))
    }

    func testFP8EmbeddingUsesPerBlockExponents() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let raw = Data(repeating: 0x38, count: 256) + Data([127, 128, 126, 129, 125, 130, 124, 131])
        let result = V41EngramStorage.dequantize(raw)
        XCTAssertEqual(result.dtype, .bfloat16)
        XCTAssertEqual(result.shape, [1, 256])
        let expected: [Float] = [1, 2, 0.5, 4, 0.25, 8, 0.125, 16]
        XCTAssertEqual(result.asType(.float32).asArray(Float.self), expected.flatMap { Array(repeating: $0, count: 32) })
    }

    func testSignedGateNormalizesEachCopyAndHandlesZeroDotProduct() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let h = MLXArray.ones([1, 3, 2], dtype: .float32)
        let kv = MLXArray([Float(1), 1, -1, -1, 0, 0, 3, 3], [1, 8])
        let w = MLXArray.ones([3, 2], dtype: .float32)
        let result = V41Engram.gatedResidual(h, kv: kv, qWeight: w, kWeight: w)
        let actual = result.asArray(Float.self)
        let expected: [Float] = [3.2997978, 3.2997978, 1.7002023, 1.7002023, 2.50075, 2.50075]
        XCTAssertEqual(result.shape, h.shape)
        for (a, b) in zip(actual, expected) { XCTAssertEqual(a, b, accuracy: 1e-5) }
    }
}
