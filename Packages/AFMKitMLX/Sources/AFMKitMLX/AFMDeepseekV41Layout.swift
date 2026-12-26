import Foundation

/// Resolves the CED producers each V4.1 backbone layer consumes. Window KV
/// remains private to each layer. Draft blocks are outside this layout.
struct AFMDeepseekV41Layout: Decodable {
    struct Layer: Equatable {
        let compressionRatio: Int
        let compressedKVSource: Int?
        let indexSource: Int?
        let candidateSource: Int?
        let engram: EngramTable?

        var engramRows: Int? { engram?.rows }
    }

    struct EngramTable: Equatable {
        let rows: Int
        /// Bucket sizes are grouped by n-gram length, then by head. Summing
        /// preceding bucket sizes gives the row offset of each bucket.
        let buckets: [Int]
        let heads: Int

        enum HashError: Error { case invalidInput }

        /// Hashes one position from compressed token IDs, most recent first.
        /// An image position is nil and, like the start of a sequence, ends
        /// lookback. Earlier positions then contribute the compressed pad ID.
        func hashRows(recentTokens: [Int64?], padding: Int64, multipliers: [Int64]) throws -> [Int] {
            guard padding >= 0, multipliers.count == buckets.count / heads + 1 else {
                throw HashError.invalidInput
            }
            var blocked = false
            var rolling: Int64 = 0
            var offset = 0
            var result = [Int]()
            result.reserveCapacity(buckets.count)
            for (lookback, multiplier) in multipliers.enumerated() {
                let observed = lookback < recentTokens.count ? recentTokens[lookback] : nil
                blocked = blocked || observed == nil
                let token = blocked ? padding : observed ?? padding
                guard token >= 0, multiplier > 0 else { throw HashError.invalidInput }
                let (product, overflow) = token.multipliedReportingOverflow(by: multiplier)
                guard !overflow else { throw HashError.invalidInput }
                rolling ^= product
                if lookback > 0 {
                    let firstBucket = (lookback - 1) * heads
                    for size in buckets[firstBucket..<(firstBucket + heads)] {
                        result.append(offset + Int(rolling % Int64(size)))
                        offset += size
                    }
                }
            }
            return result
        }
    }

    let layers: [Layer]

    private enum CodingKeys: String, CodingKey {
        case layerCount = "num_hidden_layers"
        case draftCount = "num_nextn_predict_layers"
        case ratios = "compress_ratios"
        case kvSources = "kv_source_layer_ids"
        case indexSources = "index_source_layer_ids"
        case candidateSource = "candidate_source_layer_id"
        case candidateBlocks = "candidate_topk_blocks"
        case candidateBlockSize = "candidate_block_size"
        case engramLayers = "engram_layer_ids"
        case engramRows = "engram_num_embeddings"
        case engramMaxNgram = "engram_max_ngram_size"
        case engramHeads = "engram_n_heads"
        case engramVocabulary = "engram_vocab_size"
    }

    init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let count = try values.decode(Int.self, forKey: .layerCount)
        let drafts = try values.decodeIfPresent(Int.self, forKey: .draftCount) ?? 0
        let ratios = try values.decode([Int].self, forKey: .ratios)
        guard count > 0, count <= ratios.count, drafts == ratios.count - count,
              ratios.allSatisfy({ $0 >= 0 }) else {
            throw Self.invalid(.ratios, in: values, "Expected one nonnegative ratio per backbone and draft layer")
        }

        let kvSources = try Self.sourceIDs(.kvSources, in: values, layerCount: count)
        let indexSources = try Self.sourceIDs(.indexSources, in: values, layerCount: count)
        let candidateSource = try values.decodeIfPresent(Int.self, forKey: .candidateSource) ?? -1
        if candidateSource >= 0 {
            guard indexSources.contains(candidateSource),
                  try values.decode(Int.self, forKey: .candidateBlocks) > 0,
                  try values.decode(Int.self, forKey: .candidateBlockSize) > 0 else {
                throw Self.invalid(.candidateSource, in: values, "Expected an index producer and a positive candidate block layout")
            }
        }

        let engramLayers = try values.decodeIfPresent([Int].self, forKey: .engramLayers) ?? []
        let engramRows = try values.decodeIfPresent([Int].self, forKey: .engramRows) ?? []
        guard engramLayers.count == engramRows.count,
              Set(engramLayers).count == engramLayers.count,
              engramLayers.allSatisfy({ (0..<count).contains($0) }),
              engramRows.allSatisfy({ $0 > 0 }) else {
            throw Self.invalid(.engramRows, in: values, "Expected one positive row count per distinct backbone Engram layer")
        }
        let engram = try Self.engramTables(layers: engramLayers, rows: engramRows, in: values)

        var kv: Int?
        var index: Int?
        var resolved = [Layer]()
        resolved.reserveCapacity(count)
        for layer in 0..<count {
            let ratio = ratios[layer]
            if ratio == 0 {
                guard !kvSources.contains(layer), !indexSources.contains(layer) else {
                    throw Self.invalid(.ratios, in: values, "Sliding-window-only layer \(layer) cannot publish compressed KV or an index")
                }
                resolved.append(Layer(compressionRatio: ratio, compressedKVSource: nil, indexSource: nil,
                                      candidateSource: nil, engram: engram[layer]))
                continue
            }

            if kvSources.contains(layer) {
                kv = layer
                index = nil
            }
            if indexSources.contains(layer) {
                index = layer
            }
            guard let kv, ratios[kv] == ratio, let index else {
                throw Self.invalid(.kvSources, in: values, "Compressed layer \(layer) needs compatible KV and index producers")
            }
            let candidate = (0..<index).contains(candidateSource) ? candidateSource : nil
            if let candidate, ratios[candidate] != ratio {
                throw Self.invalid(.candidateSource, in: values, "Candidate source and consumer must use the same compression ratio")
            }
            resolved.append(Layer(compressionRatio: ratio, compressedKVSource: kv, indexSource: index,
                                  candidateSource: candidate, engram: engram[layer]))
        }
        layers = resolved
    }

    private static func sourceIDs(_ key: CodingKeys, in values: KeyedDecodingContainer<CodingKeys>,
                                  layerCount: Int) throws -> Set<Int> {
        let ids = try values.decode([Int].self, forKey: key)
        let unique = Set(ids)
        guard unique.count == ids.count, ids.allSatisfy({ (0..<layerCount).contains($0) }) else {
            throw invalid(key, in: values, "Producer IDs must be distinct backbone layers")
        }
        return unique
    }

    private static func engramTables(layers: [Int], rows: [Int], in values: KeyedDecodingContainer<CodingKeys>)
        throws -> [Int: EngramTable]
    {
        guard !layers.isEmpty else { return [:] }
        let maxLength = try values.decode(Int.self, forKey: .engramMaxNgram)
        let heads = try values.decode(Int.self, forKey: .engramHeads)
        let vocabulary = try values.decode(Int.self, forKey: .engramVocabulary)
        guard maxLength >= 2, heads > 0, vocabulary >= 2,
              let smallestTable = rows.min(), smallestTable <= Int(Int32.max),
              maxLength - 1 <= smallestTable / vocabulary / heads,
              rows.allSatisfy({ $0 <= Int(Int32.max) }) else {
            throw invalid(.engramRows, in: values, "Engram buckets must fit the declared 32-bit table row indices")
        }

        var reserved = Set<Int>()
        var tables: [Int: EngramTable] = [:]
        for (layer, rowCount) in zip(layers, rows) {
            var buckets = [Int]()
            var assignedRows = 0
            for _ in 2...maxLength {
                var size = vocabulary - 1
                for _ in 0..<heads {
                    repeat { size += 1 } while size <= rowCount - assignedRows
                        && (reserved.contains(size) || !isPrime(size))
                    guard size <= rowCount - assignedRows else {
                        throw invalid(.engramRows, in: values, "Engram layer \(layer) has insufficient rows for its prime buckets")
                    }
                    reserved.insert(size)
                    buckets.append(size)
                    assignedRows += size
                }
            }
            guard assignedRows == rowCount else {
                throw invalid(.engramRows, in: values, "Engram layer \(layer) table size differs from its derived bucket layout")
            }
            tables[layer] = EngramTable(rows: rowCount, buckets: buckets, heads: heads)
        }
        return tables
    }

    private static func isPrime(_ value: Int) -> Bool {
        if value < 2 { return false }
        if value.isMultiple(of: 2) { return value == 2 }
        var divisor = 3
        while divisor <= value / divisor {
            if value.isMultiple(of: divisor) { return false }
            divisor += 2
        }
        return true
    }

    private static func invalid(_ key: CodingKeys, in values: KeyedDecodingContainer<CodingKeys>,
                                _ detail: String) -> DecodingError {
        .dataCorruptedError(forKey: key, in: values, debugDescription: detail)
    }
}

extension AFMDeepseekV41Layout {
    /// Shared by profile qualification and the loader. Full prefill can still
    /// load an otherwise compatible checkpoint without DSpark metadata.
    static func supportsDSpark(_ config: [String: Any]) -> Bool {
        guard let text = config["text_config"] as? [String: Any] else { return false }
        return text["num_nextn_predict_layers"] as? Int == 3 &&
            text["dspark_block_size"] as? Int == 5 &&
            text["dspark_noise_token_id"] as? Int == 128799 &&
            text["dspark_target_layer_ids"] as? [Int] == [37, 38, 39] &&
            text["dspark_markov_rank"] as? Int == 256 &&
            text["dspark_n_routed_experts"] as? Int == 128 &&
            text["dspark_num_experts_per_tok"] as? Int == 3
    }

    /// This path consumes the official tile scales and packed FP4 experts.
    /// A converted model can have the same architecture name but different storage.
    static func flashConfiguration(_ config: [String: Any]) throws -> Self {
        guard let text = config["text_config"] as? [String: Any],
              let quant = config["quantization_config"] as? [String: Any],
              quant["quant_method"] as? String == "fp8",
              quant["expert_dtype"] as? String == "fp4",
              quant["scale_fmt"] as? String == "ue8m0",
              quant["weight_block_size"] as? [Int] == [32, 32],
              config["quantization"] == nil else {
            throw MLXServiceError.loadFailed("DeepSeek V4.1 Flash requires the official FP8/FP4 checkpoint.")
        }
        let expected = [
            "hidden_size": 5120, "vocab_size": 129280, "num_hidden_layers": 40,
            "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
            "qk_rope_head_dim": 64, "q_lora_rank": 1280, "o_lora_rank": 1024,
            "o_groups": 8, "index_n_heads": 32, "index_head_dim": 128,
            "index_topk": 512, "sliding_window": 128, "hc_mult": 4, "hc_sinkhorn_iters": 20,
            "moe_intermediate_size": 2304, "n_routed_experts": 384, "n_shared_experts": 1,
            "num_experts_per_tok": 6, "engram_compressed_vocab_size": 99092,
            "engram_head_dim": 256, "engram_max_ngram_size": 4, "engram_n_heads": 8,
            "engram_pad_token_id": 2, "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 2048, "candidate_block_size": 8,
            "rope_theta": 10000, "compress_rope_theta": 160000,
        ]
        for (name, value) in expected where text[name] as? Int != value {
            throw MLXServiceError.loadFailed("Unsupported DeepSeek V4.1 Flash setting \(name), expected \(value).")
        }
        let layout = try JSONDecoder().decode(Self.self, from: JSONSerialization.data(withJSONObject: text))
        guard text["engram_layer_ids"] as? [Int] == [1, 14],
              text["kv_source_layer_ids"] as? [Int] == [2, 8, 14, 20],
              text["index_source_layer_ids"] as? [Int] == [2, 8, 14, 20, 24, 28, 32, 36],
              layout.layers.enumerated().allSatisfy({ i, layer in
                  layer.compressionRatio == (i < 2 ? 0 : i < 20 ? 2 : 1)
              }) else {
            throw MLXServiceError.loadFailed("Unsupported DeepSeek V4.1 Flash layer schedule.")
        }
        return layout
    }
}
