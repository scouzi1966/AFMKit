@testable import MLXLMCommon
@testable import MLXLLM
import MLX
import MLXNN
@testable import AFMKitMLX
import XCTest

final class Qwen4ExpQSADecodePolicyTests: XCTestCase {
    func testPackedPrefillReservationHintsCanGrowAndPreserveOriginalFallbacks() {
        for limit in [nil, -1, 0, 1, 128, 256, 513, 1024, 5000, Int.max] as [Int?] {
            let bank = Qwen4ExpAttentionCache(indexerCompressRatio: 4)
            bank.planInitialPrompt(tokens: 4096, continuation: limit)
            let extra = limit.flatMap { (1...1024).contains($0) ? $0 : nil } ?? 1024
            let cap = bank.nextCapacity(current: 0, needed: 1024)
            XCTAssertEqual(cap, 4096 + ((extra + 255) / 256) * 256)
            XCTAssertGreaterThan(bank.nextCapacity(current: cap, needed: cap + 1), cap)
        }
    }

    func testPlannedCapacityKeepsContinuationAndCompressedBanksBounded() {
        let bank = Qwen4ExpAttentionCache(indexerCompressRatio: 4)
        XCTAssertEqual(bank.nextCapacity(current: 131072, needed: 131073), 262144)
        for shortOrInvalid in [0, 2047, 262145, Int.max] {
            bank.planInitialPrompt(tokens: shortOrInvalid)
            XCTAssertEqual(bank.nextCapacity(current: 0, needed: 512), 512)
        }
        bank.planInitialPrompt(tokens: 131069)
        XCTAssertEqual(bank.nextCapacity(current: 0, needed: 512), 132096)
        XCTAssertEqual(bank.nextCapacity(current: 0, needed: 128, pooled: true), 33024)
        XCTAssertEqual(bank.nextCapacity(current: 132096, needed: 132097), 140288)
        XCTAssertEqual(bank.nextCapacity(current: 33024, needed: 33025, pooled: true), 35072)
        XCTAssertEqual(bank.nextCapacity(current: 132096, needed: 150001), 150016)
    }

    func testPlannedBankPreservesLogicalRowsAcrossGrowthAndTrim() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let bank = Qwen4ExpAttentionCache(indexerCompressRatio: 4)
        bank.planInitialPrompt(tokens: 2048)
        XCTAssertFalse(bank.canDecodeSingleRow)
        let prefix = MLXArray.zeros([1, 2, 2048, 8])
        _ = bank.update(keys: prefix, values: prefix)
        XCTAssertTrue(bank.canDecodeSingleRow)
        XCTAssertEqual(bank.state.map { $0.dim(2) }, [2048, 2048])
        let suffix = MLXArray.ones([1, 2, 1025, 8])
        let (keys, values) = bank.update(keys: suffix, values: suffix)
        let expected = concatenated([prefix, suffix], axis: 2)
        XCTAssertTrue(arrayEqual(keys, expected).item(Bool.self))
        XCTAssertTrue(arrayEqual(values, expected).item(Bool.self))
        XCTAssertEqual(bank.trim(1025), 1025)
        XCTAssertTrue(arrayEqual(bank.state[0], prefix).item(Bool.self))
        let dense = Qwen4ExpAttentionCache(indexerCompressRatio: 4)
        let pair = MLXArray.zeros([2, 2, 32, 8])
        _ = dense.update(keys: pair, values: pair)
        XCTAssertFalse(dense.canDecodeSingleRow)
    }

    func testTiledGreedySelectionPreservesMLXWinner() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let size = 248320
        let index = MLXArray(0..<size).asType(.float32)
        for dtype: DType in [.bfloat16, .float32] {
            func compare(_ values: MLXArray) {
                let logits = values.asType(dtype).reshaped(1, size)
                let expected = argMax(logits, axis: -1)
                let actual = ArgMaxSampler.tileWinner(logits)
                XCTAssertEqual(actual.shape, expected.shape)
                XCTAssertEqual(actual.dtype, expected.dtype)
                XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self))
                XCTAssertTrue(arrayEqual(ArgMaxSampler().sample(logits: logits), expected).item(Bool.self))
            }
            compare(index)
            compare(-index)
            compare(sin(index * 0.197))
            compare(MLXArray.full([size], values: MLXArray(-Float.infinity)))
            for value: Float in [1, .infinity, .nan] {
                var tied = [Float](repeating: -1, count: size)
                tied[512] = value
                tied[size - 1] = value
                compare(MLXArray(tied))
                tied[511] = value
                compare(MLXArray(tied))
            }
        }
        let batched = sin(MLXArray(0..<1024).asType(.float32)).reshaped(2, 512)
        XCTAssertTrue(arrayEqual(ArgMaxSampler().sample(logits: batched),
                                 argMax(batched, axis: -1)).item(Bool.self))
    }

    func testCommunitySingletonProjectionMatchesMLX() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        try checkSingletonProjection(bits: 4)
        try checkSingletonProjection(bits: 8)
    }

    private func checkSingletonProjection(bits: Int) throws {
        for (n, k) in [(512, 2048), (4096, 2048), (8192, 2048), (2048, 4096)] {
            let indices = MLXArray(0..<(n * k)).asType(.float32)
            let weight = (sin(indices * 0.017) / Float(32)).asType(.bfloat16)
            let q = QuantizedLinear(weight: weight.reshaped(n, k), bias: nil, groupSize: 64, bits: bits)
            let column = MLXArray(0..<k).asType(.float32)
            for seed: Float in [0.003, 0.128, 0.679, 1.66] {
                let x = cos(column * seed).asType(.bfloat16).reshaped(1, 1, k)
                let result = try XCTUnwrap(Qwen4SingletonProjection.call(q, x))
                XCTAssertTrue(arrayEqual(result, q(x)).item(Bool.self), "Projection \(n)x\(k)")
            }
            XCTAssertNil(Qwen4SingletonProjection.call(q, MLXArray.zeros([1, 2, k], dtype: .bfloat16)))
        }
    }

    func testGatedOutputProjectionMatchesSeparateGateAndQMV() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let indices = MLXArray(0..<(2048 * 4096)).asType(.float32)
        let weight = (sin(indices * 0.027) / Float(32)).asType(.bfloat16).reshaped(2048, 4096)
        let q = QuantizedLinear(weight: weight, bias: nil, groupSize: 64, bits: 4)
        let column = MLXArray(0..<4096).asType(.float32)
        let norm = cos(column[..<128] * 0.31).asType(.bfloat16)
        for seed: Float in [0.003, 0.128, 0.679, 1.66] {
            let x = cos(column * seed).asType(.bfloat16).reshaped(1, 1, 32, 128)
            let gate = (sin(column * seed) * 2).asType(.bfloat16).reshaped(x.shape)
            for sigmoid in [true, false] {
                let gated = try XCTUnwrap(Qwen4ExpGatedNormFusion.call(
                    values: x, gate: gate, weight: norm, epsilon: 1e-6, sigmoidGate: sigmoid))
                let actual = try XCTUnwrap(Qwen4SingletonProjection.gatedProjection(
                    q, values: x, gate: gate, weight: norm, epsilon: 1e-6,
                    sigmoidGate: sigmoid, enabledForTesting: true))
                XCTAssertTrue(arrayEqual(actual, q(gated.reshaped(1, 1, 4096))).item(Bool.self))
            }
            XCTAssertNil(Qwen4SingletonProjection.gatedProjection(
                q, values: x, gate: gate.reshaped(1, 1, 4096), weight: norm, epsilon: 1e-6,
                sigmoidGate: true, enabledForTesting: true))
        }
    }

    func testPerHeadLookupMatchesIndividualEmbeddings() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let rows = (0..<16).map { Int64(13 + 2 * $0) }
        let multipliers: [Int64] = [141972633, 31775391, 61814311]
        let tables: [Embedding] = rows.enumerated().map { index, count in
            let range = MLXArray(0..<(Int(count) * 128)).asType(.float32)
            let values = sin(range * Float(0.013) + Float(index)).asType(.bfloat16)
            return QuantizedEmbedding(weight: values.reshaped(Int(count), 128), groupSize: 64, bits: 4)
        }
        let eos = 248046
        for history: [Int64] in [[248046, 248046, 4], [4, 248046, 11], [47, 7, 11], [7, 11, 248046]] {
            let reference = qwen4MappedNGramRowIDs(
                previous: Array(history.prefix(2)), input: [history[2]], batchSize: 1, inputLength: 1,
                contextLength: 2, ngramSize: 3, headsPerNgram: 8, eosTokenID: Int64(eos),
                headSizes: rows, headOffsets: Array(repeating: 0, count: 16), multipliers: multipliers)
            let x = MLXArray(history).reshaped(1, 3)
            let actual = try XCTUnwrap(Qwen4HeadLookup.call(
                history: x, multipliers: MLXArray(multipliers), eos: eos,
                rows: rows, shards: tables))
            let expected = concatenated(zip(tables, reference.rowIDs).map { table, index in
                table(MLXArray([Int32(index)]).reshaped(1, 1))
            }, axis: -1)
            XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self))
        }
        XCTAssertNil(Qwen4HeadLookup.call(
            history: MLXArray.zeros([1, 3], dtype: .int64), multipliers: MLXArray(multipliers),
            eos: eos, rows: Array(rows.reversed()), shards: tables))
        XCTAssertNil(Qwen4HeadLookup.call(
            history: MLXArray.zeros([1, 3], dtype: .int64), multipliers: MLXArray(multipliers),
            eos: eos, rows: rows, shards: Array(tables.dropLast())))
    }

    func testShardedHeadLookupMatchesQuantizedEmbeddings() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let stride = 11
        let rows = (0..<16).map { Int64(8 * stride + ($0.isMultiple(of: 2) ? -1 : 1)) }
        let offsets = rows.indices.map { rows.prefix($0).reduce(Int64(0), +) }
        let eos = 248046
        let multipliers: [Int64] = [Int64.max, 31775391, 61814311]
        for bits in [4, 6] {
            let tables: [Embedding] = (0..<128).map { index in
                let range = MLXArray(0..<(stride * 128)).asType(.float32)
                let values = sin(range * Float(0.013) + Float(index)).asType(.bfloat16)
                return QuantizedEmbedding(
                    weight: values.reshaped(stride, 128), groupSize: 32, bits: bits)
            }
            func gather(_ history: [Int64], _ counts: [Int64], _ shards: [Embedding]) -> MLXArray? {
                Qwen4ShardedHeadLookup.call(
                    history: MLXArray(history).reshaped(1, 3), multipliers: MLXArray(multipliers),
                    eos: eos, rows: counts, stride: stride, shards: shards)
            }
            // The first two cases touch both edges of the nine-shard windows.
            for history: [Int64] in [[0, 0, 0], [0, 0, 2], [47, 7, 11], [4, 248046, 11]] {
                let reference = qwen4MappedNGramRowIDs(
                    previous: Array(history.prefix(2)), input: [history[2]], batchSize: 1, inputLength: 1,
                    contextLength: 2, ngramSize: 3, headsPerNgram: 8, eosTokenID: Int64(eos),
                    headSizes: rows, headOffsets: offsets, multipliers: multipliers)
                let actual = try XCTUnwrap(gather(history, rows, tables))
                let expected = concatenated(reference.rowIDs.map { id in
                    let index = Int(id)
                    return tables[index / stride](MLXArray([Int32(index % stride)]).reshaped(1, 1))
                }, axis: -1)
                XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self), "\(bits) bits, \(history)")
            }
            XCTAssertNil(gather([1, 2, 3], rows, Array(tables.dropLast())))
            var wide = rows
            wide[0] = Int64(9 * stride + 1)
            XCTAssertNil(gather([1, 2, 3], wide, tables))
            var mixed = tables
            mixed[3] = QuantizedEmbedding(
                weight: MLXArray.zeros([stride, 128], dtype: .bfloat16),
                groupSize: 32, bits: bits == 4 ? 6 : 4)
            XCTAssertNil(gather([1, 2, 3], rows, mixed))
        }
    }

    func testCommunityExpertVectorsMatchBothDecodeStages() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        // Only the eight accessed experts are needed for the two kernel comparisons.
        func bank(_ n: Int, _ k: Int, _ seed: Float) -> [MLXArray] {
            let index = MLXArray(0..<(8 * n * k)).asType(.float32)
            let weight = (sin(index * seed) / Float(32)).asType(.bfloat16).reshaped(8, n, k)
            let q = MLX.quantized(weight, groupSize: 64, bits: 4)
            return [q.0, q.1, q.2!]
        }
        let gate = bank(512, 2048, 0.0321)
        let up = bank(512, 2048, 0.0147)
        let down = bank(2048, 512, 0.0079)
        let indexShared = MLXArray(0..<(2048 * 512)).asType(.float32)
        let weightShared = (cos(indexShared * 0.0391) / Float(16)).asType(.bfloat16)
        let sharedDown = QuantizedLinear(weight: weightShared.reshaped(2048, 512),
                                         bias: nil, groupSize: 64, bits: 4)
        let ids = MLXArray([UInt32(5), 7, 1, 4, 0, 6, 3, 2])
        let scores = MLXArray([Float(0.3), 0.2, 0.15, 0.1, 0.1, 0.05, 0.05, 0.05]).asType(.bfloat16)
        let index = MLXArray(0..<2048).asType(.float32)
        for f: Float in [0.0147, 0.0321, 0.073, 0.34, 0.77, 1.97] {
            let x = cos(index * f).asType(.bfloat16)
            let inputs = [x] + gate + up + [ids, QwenAffineMoEKernels.sigmoidTableBF16]
            let reference = QwenAffineMoEKernels.gateUpKernel(
                inputs, template: [("T", x.dtype), ("INPUT", 2048), ("OUTPUT", 512),
                                   ("GROUP_SIZE", 64), ("BITS", 4)],
                grid: (32, 512, 8), threadGroup: (32, 8, 1),
                outputShapes: [[8, 512]], outputDTypes: [x.dtype])[0]
            let actual = QwenAffineMoEKernels.communityGateUp(inputs)
            XCTAssertTrue(arrayEqual(reference, actual).item(Bool.self))
            let reduction = [reference] + down + [ids, scores]
            let expected = QwenAffineMoEKernels.downReduceKernel(
                reduction, template: [("T", x.dtype), ("INPUT", 512), ("OUTPUT", 2048),
                                      ("GROUP_SIZE", 64), ("BITS", 4), ("TOP_K", 8), ("ROWS", 4)],
                grid: (512 * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1, 1, 2048]], outputDTypes: [x.dtype])[0]
            XCTAssertTrue(arrayEqual(expected, QwenAffineMoEKernels.communityDown(reduction)).item(Bool.self))
            let sharedX = sin(index[..<512] * (f + 1)).asType(.bfloat16)
            let factor = MLXArray([Float(0.4375)]).asType(.bfloat16)
            let shared = Qwen4SharedDown(activation: concatenated([sharedX, factor]), projection: sharedDown)
            let fused = QwenAffineMoEKernels.communityDown(reduction, shared: shared)
            let composed = expected + factor * sharedDown(sharedX.reshaped(1, 1, 512))
            XCTAssertTrue(arrayEqual(fused, composed).item(Bool.self), "combined down at frequency \(f)")
        }
        // Deliberately route the same experts in a different order for each request.
        let x = MLXRandom.normal([8, 2048]).asType(.bfloat16)
        let routes = MLXArray((0..<64).map { UInt32(($0 + $0 / 8) % 8) })
        let rowScores = MLXRandom.uniform(0..<1, [64]).asType(.bfloat16)
        let extra = MLXRandom.normal([8, 513]).asType(.bfloat16)
        func experts(_ range: Range<Int>) -> MLXArray {
            let slots = (range.lowerBound * 8)..<(range.upperBound * 8)
            let inputs = [x[range].reshaped(-1)] + gate + up
                + [routes[slots], QwenAffineMoEKernels.sigmoidTableBF16]
            let active = QwenAffineMoEKernels.communityGateUp(inputs, count: range.count)
            let shared = Qwen4SharedDown(activation: extra[range].reshaped(-1), projection: sharedDown)
            return QwenAffineMoEKernels.communityDown(
                [active] + down + [routes[slots], rowScores[slots]], shared: shared, count: range.count)
        }
        let isolated = (0..<8).map { experts($0..<($0 + 1)) }
        for count in 2...8 {
            let reference = concatenated(Array(isolated.prefix(count)), axis: 1)
            XCTAssertTrue(arrayEqual(experts(0..<count), reference).item(Bool.self))
        }
    }

    func testCommunitySharedExpertMatchesComposedMLX() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        try checkSharedExpert(bits: 4)
        try checkSharedExpert(bits: 8)
    }

    private func checkSharedExpert(bits: Int) throws {
        func projection(_ n: Int, _ k: Int, _ seed: Float) -> QuantizedLinear {
            let indices = MLXArray(0..<(n * k)).asType(.float32)
            let weight = (sin(indices * seed) / Float(32)).asType(.bfloat16)
            return QuantizedLinear(weight: weight.reshaped(n, k), bias: nil,
                groupSize: bits == 8 && n > 1 ? 128 : 64, bits: bits)
        }
        let gate = projection(512, 2048, 0.0123)
        let up = projection(512, 2048, 0.0311)
        let down = projection(2048, 512, 0.0017)
        let score = projection(1, 2048, 0.0153)
        let index = MLXArray(0..<2048).asType(.float32)
        for f: Float in [0.0123, 0.02, 0.077, 0.17, 0.31, 0.63, 1.13] {
            let x = cos(index * f).asType(.bfloat16).reshaped(1, 1, 2048)
            let shared = sigmoid(score(x)) * down(silu(gate(x)) * up(x))
            for routed in [MLXArray.zeros(x.shape, dtype: .bfloat16), x] {
                let result = try XCTUnwrap(Qwen4SharedDecode.call(
                    x, routed: routed, gate: gate, up: up, down: down, score: score,
                    parallelForTesting: true))
                let serial = try XCTUnwrap(Qwen4SharedDecode.call(
                    x, routed: routed, gate: gate, up: up, down: down, score: score,
                    parallelForTesting: false))
                XCTAssertTrue(arrayEqual(result, serial).item(Bool.self))
                XCTAssertEqual(result.shape, x.shape)
                XCTAssertTrue(arrayEqual(result, routed + shared).item(Bool.self))
            }
        }
        let wrongScore = QuantizedLinear(weight: MLXArray.ones([1, 2048], dtype: .bfloat16),
            bias: nil, groupSize: 128, bits: bits)
        let input = MLXArray.zeros([1, 1, 2048], dtype: .bfloat16)
        XCTAssertNil(Qwen4SharedDecode.prepare(
            input, gate: gate, up: up, down: down, score: wrongScore))
        let batch = MLXArray.zeros([1, 2, 2048], dtype: .bfloat16)
        XCTAssertNil(Qwen4SharedDecode.call(
            batch, routed: batch, gate: gate, up: up, down: down, score: score))
    }

    func testCommunityRouterProjectionMatchesLinear() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let index = MLXArray(0..<(256 * 2048)).asType(.float32)
        let weight = (sin(index * 0.0031) / Float(32)).asType(.bfloat16).reshaped(256, 2048)
        let gate = Linear(weight: weight)
        for frequency: Float in [0.01, 0.13, 0.29, 0.79, 1.03, 1.79] {
            let x = cos(index[..<2048] * frequency).asType(.bfloat16).reshaped(1, 1, 2048)
            for vector in [false, true] {
                let actual = try XCTUnwrap(Qwen4RouterProjection.call(x, gate, vectorForTesting: vector))
                XCTAssertTrue(arrayEqual(actual, gate(x)).item(Bool.self))
            }
        }
        XCTAssertNil(Qwen4RouterProjection.call(
            MLXArray.zeros([1, 2, 2048], dtype: .bfloat16), gate))
    }

    func testCommunityRegisterRouterMatchesOriginal() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for seed in 0..<64 {
            var values = (0..<256).map { Float(($0 * seed) % 41 - 20) / 8 }
            if seed == 1 { values = (0..<256).map { $0 % 2 == 0 ? -0.0 : 0.0 } }
            if seed > 31 { values = (0..<256).map { sin(Float($0 * seed) * 0.017) } }
            let logits = MLXArray(values).asType(.bfloat16).reshaped(1, 1, 256)
            let expected = try XCTUnwrap(qwenFusedSoftmaxTopK(logits: logits, topK: 8))
            let actual = try XCTUnwrap(Qwen4RegisterRouter.call(logits: logits, topK: 8))
            XCTAssertTrue(arrayEqual(actual.indices, expected.indices).item(Bool.self), "seed \(seed)")
            XCTAssertTrue(arrayEqual(actual.scores, expected.scores).item(Bool.self), "seed \(seed)")
        }
    }

    func testGroupedDeltaProjectionsPreserveEverySingletonValue() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for (n, k) in [(32, 2048), (512, 2048), (640, 2048), (8192, 2048), (4096, 2048), (2048, 4096)] {
            let layer = QuantizedLinear(weight: MLXRandom.normal([n, k]).asType(.bfloat16),
                                        bias: nil, groupSize: 64, bits: 4)
            let inputs = (0..<8).map { _ in MLXRandom.normal([1, 1, k]).asType(.bfloat16) }
            let isolated = inputs.map { layer($0) }
            eval(isolated)
            for count in 2...8 {
                let x = concatenated(Array(inputs.prefix(count)), axis: 1)
                let actual = try XCTUnwrap(Qwen4ExpModel.projectColumns(x, layer: layer, columns: n))
                let expected = concatenated(Array(isolated.prefix(count)), axis: 1)
                XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self), "width \(count), shape \(n)x\(k)")
            }
            XCTAssertNil(Qwen4ExpModel.projectColumns(inputs[0], layer: layer, columns: n))
            let pair = concatenated(Array(inputs.prefix(2)), axis: 1)
            XCTAssertNil(Qwen4ExpModel.projectColumns(pair, layer: layer, columns: n + 1))
            XCTAssertNil(Qwen4ExpModel.projectColumns(pair.asType(.float32), layer: layer, columns: n))
        }
    }

    func testGroupedResidualAndExpertRowsMatchSeparateDispatches() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        func projection(_ n: Int, _ k: Int) -> QuantizedLinear {
            QuantizedLinear(weight: (MLXRandom.normal([n, k]) / Float(64)).asType(.bfloat16),
                            bias: nil, groupSize: 64, bits: 4)
        }
        let down = projection(256, 8192), up = projection(8192, 256), inject = projection(4, 8192)
        let norm = MLXRandom.normal([8192]).asType(.bfloat16)
        let input = MLXRandom.normal([1, 8, 8192]).asType(.bfloat16)
        let output = MLXRandom.normal([1, 8, 2048]).asType(.bfloat16)
        let weights = MLXRandom.normal([1, 8, 4]).asType(.bfloat16)
        let router = Linear(weight: MLXRandom.normal([256, 2048]).asType(.bfloat16))
        let g = projection(512, 2048), u = projection(512, 2048)
        let d = projection(2048, 512), score = projection(1, 2048)
        func run(_ range: Range<Int>) throws -> [MLXArray] {
            let count = range.count
            let result = try XCTUnwrap(Qwen4ExpHyperConnectionFusion.mixPendingDecode(
                input: input[0..., range], normWeight: norm, output: output[0..., range],
                weights: weights[0..., range], epsilon: 1e-6, compiled: false, down: down, up: up,
                inject: inject, enabledForTesting: true, rows: count))
            let logits = try XCTUnwrap(Qwen4RouterProjection.call(result.mixed, router, rows: count))
            let route = try XCTUnwrap(Qwen4RegisterRouter.call(logits: logits, topK: 8, rows: count))
            let shared = try XCTUnwrap(Qwen4SharedDecode.prepare(
                result.mixed, gate: g, up: u, down: d, score: score, rows: count))
            return [result.mixed, result.injection, result.stream, logits, route.indices,
                    route.scores, shared.activation.reshaped(1, count, 513)]
        }
        let isolated = try (0..<8).map { try run($0..<($0 + 1)) }
        for count in 2...8 {
            let actual = try run(0..<count)
            for stage in actual.indices {
                let expected = concatenated(isolated.prefix(count).map { $0[stage] }, axis: 1)
                XCTAssertTrue(arrayEqual(actual[stage], expected).item(Bool.self),
                              "stage \(stage), width \(count)")
            }
        }
    }

    func testSharedHeadMatchesIndividualQuantizedProjections() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let head = QuantizedLinear(
            weight: MLXRandom.normal([248320, 2048]).asType(.bfloat16),
            bias: nil, groupSize: 64, bits: 4)
        let inputs = (0..<9).map { _ in MLXRandom.normal([1, 1, 2048]).asType(.bfloat16) }
        let expected = inputs.map { head($0)[0, -1, 0...] }
        eval(expected)
        for count in 2...8 {
            let rows = try XCTUnwrap(Qwen4ExpModel.projectRows(Array(inputs.prefix(count)), head: head))
            XCTAssertEqual(rows.count, count)
            for (i, row) in rows.enumerated() {
                XCTAssertTrue(arrayEqual(row, expected[i]).item(Bool.self), "width \(count), row \(i)")
            }
        }
        XCTAssertNil(Qwen4ExpModel.projectRows([inputs[0]], head: head))
        XCTAssertNil(Qwen4ExpModel.projectRows(inputs, head: head))
        XCTAssertNil(Qwen4ExpModel.projectRows([inputs[0], inputs[1].asType(.float32)], head: head))
    }

    func testTailProjectionPreservesQuantizedMatrixReduction() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        // 32768 columns keep both calls above the split-K threshold.
        let weights = MLXRandom.normal([32768, 2048]).asType(.bfloat16)
        let head = QuantizedLinear(weight: weights, bias: nil, groupSize: 64, bits: 4)
        for rows in [128, 131, 1023, 1024] {
            let input = MLXRandom.normal([1, rows, 2048]).asType(.bfloat16)
            let start = Qwen4ExpModel.prefillHeadStart(rows: rows)
            XCTAssertTrue(start.isMultiple(of: 32))
            XCTAssertTrue((32...63).contains(rows - start))
            let expected = head(input)[0..., -1, 0...]
            let actual = head(input[0..., start..., 0...])[0..., -1, 0...]
            XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self), "rows \(rows)")
        }
    }

    func testDirectPrefillMatchesSharedTileWithStridedCacheAndPartialBlocks() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for length in [8192, 8195, 16385] {
            let rows = 17
            let q = MLXRandom.normal([1, rows, 16, 256]).asType(.bfloat16).transposed(0, 2, 1, 3)
            func bank() -> MLXArray {
                MLXRandom.normal([1, 2, length + 17, 256]).asType(.bfloat16)[0..., 0..., ..<length, 0...]
            }
            let k = bank(), v = bank()
            v[0..., 0..., 0, 0...] = MLXArray(Float.nan).asType(.bfloat16)
            let indices = (0..<(rows * 512)).map { index -> Int32 in
                let column = (index % 512) * 3
                return Int32(1 + column + index / 512)
            }
            let ids = MLXArray(indices).reshaped(1, rows, 512)
            func run(_ direct: Bool) throws -> MLXArray {
                try XCTUnwrap(Qwen4ExpQSAGather.call(
                    queries: q, keys: k, values: v, scale: 1.0 / 16,
                    selectedBlocks: ids, compressionRatio: 4, direct: direct))
            }
            let actual = try run(true), expected = try run(false)
            XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self), "tokens \(length)")
        }
    }

    func testCommunityCompactSelectionMatchesBiasedRadix() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for count in [513, 1024, 1025, 1113, 2048, 2049, 2212, 3073, 4096,
                      4097, 4128, 6144, 8192, 8193, 12340, 16384] {
            let offsets = MLX.arange(count, dtype: .int32).asType(.float32) * Float(1e-7)
            var mixed = (0..<count).map { Float(($0 * 17) % 73 - 16) }
            mixed[0] = .nan
            mixed[1] = -.infinity
            mixed[2] = -0.0
            mixed[count - 1] = .infinity
            // The full high bucket fits exactly in the first case. In the
            // second, equal keys straddle the cutoff through the final byte.
            let exact = (0..<count).map { Float($0 < 512 ? 4 : -4) }
            let tied = (0..<count).map { Float($0 < 513 ? 4 : -4) }
            for values in [MLXArray(mixed), offsets, offsets * Float(1.0000001),
                           MLXArray(exact) + offsets, MLXArray(tied) + offsets] {
                let scores = values.reshaped(1, count)
                let expected = try XCTUnwrap(Qwen4ExpQSAVerifyRadixSelection.call(
                    scores: (scores - offsets).reshaped(1, 1, count),
                    visibleBlockCounts: [count], topK: 512, decodeByteDigits: count <= 2048))
                let actual = try XCTUnwrap(Qwen4CompactSelection.call(scores, wide: true))
                XCTAssertEqual(actual.shape, expected.shape)
                XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self), "blocks \(count)")
            }
        }
        XCTAssertNil(Qwen4CompactSelection.call(MLXArray.zeros([1, 16385], dtype: .float32), wide: true))
        for shape in [[1, 512], [1, 4097], [2, 1113]] {
            XCTAssertNil(Qwen4CompactSelection.call(MLXArray.zeros(shape, dtype: .float32), wide: false))
        }
    }

    func testExpertPrefillMatchesUntiledProjectionWithNonuniformWeights() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        // One extra route forces the generic, unaligned Metal dispatch.
        // Compare every column of the common rows, including short expert
        // runs and a final one-row expert. Exercise all eight packed nibbles.
        let count = 1032
        var ids = (0..<(count - 1)).map { UInt32($0 / 17) }
        ids += [255, 255]
        let experts = MLXArray(ids)
        for (k, n) in [(512, 2048), (2048, 512)] {
            let codes = MLXArray((0..<(n * k / 8)).map { UInt32($0) &* 0x9e3779b9 })
                .reshaped(1, n, k / 8)
            let banks = MLXArray((0..<256).map { UInt32($0) &* 0x01010101 }).reshaped(256, 1, 1)
            let weights = codes + banks
            let g = MLXArray(0..<(n * k / 64)).asType(.float32).reshaped(1, n, k / 64)
            let offset = MLXArray(0..<256).asType(.float32).reshaped(256, 1, 1)
            let scales = ((sin(g * 0.03 + offset) + 2) / 128).asType(.bfloat16)
            let biases = (cos(g * 0.07 - offset) / 16).asType(.bfloat16)
            let x = sin(MLXArray(0..<((count + 1) * k)).asType(.float32) * 0.007)
                .asType(.bfloat16).reshaped(count + 1, 1, k)
            func project(_ rows: Int) -> MLXArray {
                gatherQuantizedMM(
                    x[..<rows], weights, scales: scales, biases: biases,
                    rhsIndices: experts[..<rows], groupSize: 64, bits: 4, sortedIndices: true)
            }
            let reference = project(count + 1)
            for rows in [1024, count] {
                XCTAssertTrue(arrayEqual(project(rows), reference[..<rows]).item(Bool.self),
                              "Projection \(k) to \(n) with \(rows) rows")
            }
        }
    }

    func testSortedExpertTilesPreserveRowsAcrossExpertBoundaries() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        // Each expert has a distinct constant weight. Vary the input by row
        // so a shifted store within a single expert cannot pass unnoticed.
        for (k, n) in [(512, 2048), (2048, 512)] {
            let weights = MLXArray.zeros([256, n, k / 8], dtype: .uint32)
            let scales = MLXArray.ones([256, n, k / 64], dtype: .bfloat16)
            let values = MLXArray((1...256).map { Float($0) }).asType(.bfloat16)
            let biases = values.reshaped(256, 1, 1) * scales
            for count in [1024, 1032] {
                var ids = [UInt32](repeating: 0, count: 513)
                for id in 1...27 {
                    ids += [UInt32](repeating: UInt32(id), count: id)
                }
                ids += [UInt32](repeating: 254, count: count - ids.count - 1)
                ids.append(255)
                let experts = MLXArray(ids)
                let rows = MLXArray((0..<count).map { Float(1 << ($0 % 5)) })
                    .asType(.bfloat16).reshaped(count, 1, 1)
                let input = rows * MLXArray.ones([1, 1, k], dtype: .bfloat16)
                let result = gatherQuantizedMM(
                    input, weights, scales: scales, biases: biases, rhsIndices: experts,
                    groupSize: 64, bits: 4, sortedIndices: true)
                let expected = values[experts].reshaped(count, 1, 1) * rows * Float(k)
                XCTAssertEqual(result.shape, [count, 1, n])
                XCTAssertTrue((result .== expected).all().item(Bool.self))
            }
        }
    }

    func testPackedPrefillIndirectAffineTiles() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for tokens in [128, 197] {
            let ids = ((arange(tokens * 8) * 57) % 131).asType(.uint32).reshaped(1, tokens, 8)
            let (order, expert, _) = Qwen4PrefillReduction.permutation(ids)
            for down in [false, true] {
                let k = down ? 128 : 512, n = down ? 512 : 128
                let bank = arange(256 * k * n / 8).asType(.uint32).reshaped(256, n, k / 8)
                let weight = bank * MLXArray(UInt32(1597334677))
                let g = arange(256 * k * n / 64).asType(.float32).reshaped(256, n, k / 64)
                let scales = ((sin(g) + 2) / 113).asType(.bfloat16)
                let biases = (cos(g) / 16).asType(.bfloat16)
                let x = sin(arange((down ? ids.size : tokens) * k).asType(.float32) / 29)
                    .asType(.bfloat16).reshaped(-1, 1, k)
                let ref = gatherQuantizedMM(
                    down ? x : x[order.floorDivide(8)], weight, scales: scales, biases: biases,
                    rhsIndices: expert, groupSize: 64, bits: 4, sortedIndices: true)
                let tiles = Qwen4RouteTiles(sorted: expert, order: order)
                let actual = tiles.project(x, weight: weight, scales: scales, biases: biases, down: down)
                XCTAssertTrue(arrayEqual(ref, actual).item(Bool.self))
            }
        }
    }

    func testPackedPrefillMatchesGatherAndWeightedUnsort() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        // The last threadgroup is partial and different tokens share experts.
        let rows = 37
        let ids = (0..<(rows * 8)).map { UInt32(($0 * 7) % 31) }
        let indices = MLXArray(ids).reshaped(1, rows, 8)
        let input = MLXArray((0..<(rows * 2048)).map { Float($0 % 251) })
            .asType(.bfloat16).reshaped(1, rows, 2048)
        let (packed, experts, inverse) = Qwen4PrefillReduction.pack(input, indices: indices)
        let reference = gatherSort(x: input.reshaped(rows, 1, 2048), indices: indices)
        for (actual, expected) in [(packed, reference.0), (experts, reference.1), (inverse, reference.2)] {
            XCTAssertEqual(actual.shape, expected.shape)
            XCTAssertTrue((actual .== expected).all().item(Bool.self))
        }

        let scores = MLXArray(ids.map { Float($0 + 1) / 133 }).asType(.bfloat16)
            .reshaped(1, rows, 8)
        let down = (packed - 124) * (experts.asType(.bfloat16).reshaped(-1, 1, 1) + 1)
        let actual = Qwen4PrefillReduction.combine(down, inverse: inverse, scores: scores)
        let restored = scatterUnsort(x: down, invOrder: reference.2, shape: indices.shape)
        let expected = (restored.squeezed(axis: -2) * scores[.ellipsis, .newAxis]).sum(axis: -2)
        XCTAssertEqual(actual.shape, expected.shape)
        XCTAssertEqual(actual.dtype, expected.dtype)
        XCTAssertTrue((actual .== expected).all().item(Bool.self))
    }

    func testPrefillSubmissionsStaySeparateFromDecodeAndVerification() {
        for width in [128, 352, 1024] {
            XCTAssertEqual(qwen4ExpPrefillDispatchStride(
                shape: [1, width, 8192], layerCount: 40, policy: nil, enabled: true), 4)
        }
        for shape in [[], [1, 128], [1, 1, 8192], [1, 127, 8192], [2, 128, 8192], [1, 128, 4096]] {
            XCTAssertEqual(qwen4ExpPrefillDispatchStride(
                shape: shape, layerCount: 40, policy: nil, enabled: true), 0)
        }
        let prompt = [1, 1024, 8192]
        XCTAssertEqual(qwen4ExpPrefillDispatchStride(
            shape: prompt, layerCount: 40, policy: .batched, enabled: true), 0)
        XCTAssertEqual(qwen4ExpPrefillDispatchStride(
            shape: prompt, layerCount: 40, policy: nil, enabled: false), 0)
        XCTAssertEqual(qwen4ExpPrefillDispatchStride(
            shape: prompt, layerCount: 48, policy: nil, enabled: true), 0)
    }

    func testPackedPrefillRowRanks() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for n in [37, 128, 1024] {
            let x = MLXArray(0..<(n * 2048)).asType(.bfloat16).reshaped(1, n, 2048)
            for modulus in [1, 67, 256] {
                let ids = (0..<(n * 8)).map { UInt32(($0 * 17) % modulus) }
                let indices = MLXArray(ids).reshaped(1, n, 8)
                let a = Qwen4PrefillReduction.pack(x, indices: indices, useCounts: false)
                let b = Qwen4PrefillReduction.pack(x, indices: indices, useCounts: true)
                for (left, right) in [(a.0, b.0), (a.1, b.1), (a.2, b.2)] {
                    XCTAssertTrue((left .== right).all().item(Bool.self))
                }
            }
        }
    }

    func testCommunityByteSelectionPreservesBlockOrderAndTies() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        for count in [513, 1112, 1113, 2048] {
            var values = (0..<count).map { Float(($0 * 17) % 73 - 16) }
            values[0] = .nan
            values[1] = -.infinity
            values[2] = -0.0
            let scores = MLXArray(values).reshaped(1, 1, count)
            func select(_ byte: Bool) throws -> [Int32] {
                let ids = try XCTUnwrap(Qwen4ExpQSAVerifyRadixSelection.call(
                    scores: scores, visibleBlockCounts: [count], topK: 512, decodeByteDigits: byte))
                return ids.asArray(Int32.self)
            }
            XCTAssertEqual(try select(true), try select(false))
        }
    }

    func testCommunitySplitAttentionMatchesUnsplitAcrossTails() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let query = sin(MLXArray(0..<(16 * 256)).asType(.float32) * 0.17)
            .asType(.bfloat16).reshaped(1, 16, 1, 256)
        // Slice a larger allocation so the second KV head has a capacity stride.
        let index = MLXArray(0..<(2 * 4608 * 256)).asType(.float32)
        let keys = sin(index * 0.031).asType(.bfloat16).reshaped(1, 2, 4608, 256)
        let values = cos(index * 0.013).asType(.bfloat16).reshaped(keys.shape)
        for length in [2052, 4448, 4449, 4450, 4451] {
            let ids = (0..<512).map { Int32($0 * (length / 4 - 1) / 511) }
            let blocks = MLXArray(ids).reshaped(1, 1, 512)
            func run(_ split: Bool) throws -> MLXArray {
                try XCTUnwrap(Qwen4ExpQSADecodeAttention.call(
                    queries: query, keys: keys[0..., 0..., ..<length, 0...],
                    values: values[0..., 0..., ..<length, 0...], scale: 0.0625,
                    selectedBlocks: blocks, compressionRatio: 4, splitForTesting: split))
            }
            let expected = try run(false)
            let actual = try run(true)
            XCTAssertEqual(actual.shape, query.shape)
            XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self), "KV length \(length)")
        }
    }

    func testSplitAttentionStagesInterleavedKVHeads() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let query = cos(MLXArray(0..<(16 * 256)).asType(.float32) * 0.019)
            .asType(.bfloat16).reshaped(1, 16, 1, 256)
        // Time steps in K span both heads. V uses a separate capacity stride.
        let index = MLXArray(0..<(2 * 4096 * 256)).asType(.float32)
        let keys = sin(index * 0.0163).asType(.bfloat16)
            .reshaped(1, 4096, 2, 256).transposed(0, 2, 1, 3)
        let values = cos(index * 0.0121).asType(.bfloat16).reshaped(1, 2, 4096, 256)
        let ids = (0..<512).map { Int32(($0 * 719) % 1023) }.sorted()
        let blocks = MLXArray(ids).reshaped(1, 1, 512)
        func run(_ split: Bool) throws -> MLXArray {
            try XCTUnwrap(Qwen4ExpQSADecodeAttention.call(
                queries: query, keys: keys[0..., 0..., ..<4095, 0...],
                values: values[0..., 0..., ..<4095, 0...], scale: 0.0625,
                selectedBlocks: blocks, compressionRatio: 4, splitForTesting: split))
        }
        let expected = try run(false)
        let actual = try run(true)
        XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self))
    }

    func testCommunitySharedExpertGateMatchesNativeQMV() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        let index = MLXArray(0..<2048).asType(.float32)
        let weight = (sin(index * 0.17) / Float(32)).asType(.bfloat16).reshaped(1, 2048)
        let gate = QuantizedLinear(weight: weight, bias: nil, groupSize: 64, bits: 4)
        for frequency: Float in [0.01, 0.13, 0.29, 0.79, 1.03, 1.79] {
            let x = cos(index * frequency).asType(.bfloat16).reshaped(1, 1, 2048)
            let actual = try XCTUnwrap(Qwen4ExpSharedExpertGate.call(x, gate))
            XCTAssertEqual(actual.shape, [1, 1, 1])
            XCTAssertTrue(arrayEqual(actual, gate(x)).item(Bool.self))
        }
        XCTAssertNil(Qwen4ExpSharedExpertGate.call(
            MLXArray.zeros([1, 2, 2048], dtype: .bfloat16), gate))
        XCTAssertNil(Qwen4ExpSharedExpertGate.call(
            index.reshaped(1, 1, 2048), gate))
    }

    func testIndexerCoversBoundaryTailThenSelectsBlocksInUniformBatch() throws {
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        guard Qwen4ExpQSADecodeAttention.shouldSelectBlocks(
            batch: 1, keyLength: 2_049, dtype: .bfloat16)
        else { throw XCTSkip("Requires enabled GPU QSA decode attention") }
        for batch in [1, 2] {
            let indexer = Qwen4ExpQSAIndexer(try Self.smallConfiguration())
            let cache = Qwen4ExpAttentionCache(indexerCompressRatio: 4)
            _ = cache.updateIndexKeys(
                MLXArray.zeros([batch, 2_048, 8]), positionIDs: nil)
            let prefix = MLXArray.zeros([batch, 1, 2_048, 8])
            _ = cache.update(keys: prefix, values: prefix)
            for visibleTokens in 2_049...2_052 {
                let selection = indexer(
                    MLXArray.zeros([batch, 1, 16], dtype: .bfloat16),
                    positionIDs: nil, cache: cache)
                if visibleTokens < 2_052 {
                    guard case .some(.mask(let mask)) = selection else {
                        return XCTFail("Expected complete visible mask at \(visibleTokens)")
                    }
                    XCTAssertEqual(mask.shape, [1, 1, 1, visibleTokens])
                    XCTAssertTrue(mask.all().item(Bool.self))
                } else {
                    guard case .some(.blocks(let blocks)) = selection else {
                        return XCTFail("Expected optimized blocks at \(visibleTokens)")
                    }
                    XCTAssertEqual(blocks.shape, [batch, 1, 512])
                    let ids = blocks.asArray(Int32.self)
                    for row in 0..<batch {
                        let selected = Array(ids[(row * 512)..<((row + 1) * 512)])
                        XCTAssertEqual(Set(selected).count, 512)
                        XCTAssertTrue(selected.allSatisfy { $0 >= 0 && $0 < 513 })
                    }
                }
                let row = MLXArray.zeros([batch, 1, 1, 8])
                _ = cache.update(keys: row, values: row)
            }
        }
    }

    private static func smallConfiguration() throws -> Qwen4ExpTextConfiguration {
        let config: [String: Any] = [
            "hidden_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 1, "num_key_value_heads": 1,
            "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16,
            "num_experts_per_tok": 1, "num_experts": 1,
            "layer_types": ["full_attention"], "vocab_size": 32,
            "indexer_n_heads": 1, "indexer_kv_heads": 1, "indexer_head_dim": 8,
            "indexer_budget": 2_048, "indexer_compress_ratio": 4,
        ]
        return try JSONDecoder().decode(
            Qwen4ExpTextConfiguration.self,
            from: JSONSerialization.data(withJSONObject: config))
    }

    func testIncompleteTailAtBudgetDoesNotRequireBlockSelection() {
        for ratio in [4, 8, 16] {
            let budget = 2_048
            let blockTopK = budget / ratio
            for visibleTokens in (budget - 1)..<(budget + ratio) {
                XCTAssertFalse(Qwen4ExpQSAIndexer.needsDecodeBlockSelection(
                    previousOffset: visibleTokens - 1,
                    compressionRatio: ratio,
                    blockTopK: blockTopK),
                    "visibleTokens=\(visibleTokens), ratio=\(ratio)")
            }
        }
    }

    func testFirstExcessCompleteBlockKeepsOptimizedSelectionEligible() {
        for ratio in [4, 8, 16] {
            for visibleTokens in [2_048 + ratio, 4_096, 8_192] {
                XCTAssertTrue(Qwen4ExpQSAIndexer.needsDecodeBlockSelection(
                    previousOffset: visibleTokens - 1,
                    compressionRatio: ratio,
                    blockTopK: 2_048 / ratio))
            }
        }
    }

    func testSelectionUsesConfiguredBudgetAndCurrentQueryVisibility() {
        // A wider allocated key bank must not make a short visible prefix
        // eligible. The decision deliberately accepts only the query offset.
        for budget in [64, 1_024, 2_048] {
            XCTAssertFalse(Qwen4ExpQSAIndexer.needsDecodeBlockSelection(
                previousOffset: budget,
                compressionRatio: 4,
                blockTopK: budget / 4))
            XCTAssertTrue(Qwen4ExpQSAIndexer.needsDecodeBlockSelection(
                previousOffset: budget + 3,
                compressionRatio: 4,
                blockTopK: budget / 4))
        }
    }
}
