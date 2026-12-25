import Foundation

private struct MLXTokenizer: Decodable {
    struct Extra: Decodable {
        let id: Int
        let content: String
        let special: Bool
    }

    struct BPE: Decodable {
        let type: String
        let vocab: [String: Int]
        let merges: [String]

        private enum CodingKeys: CodingKey { case type, vocab, merges }

        init(from decoder: Decoder) throws {
            let values = try decoder.container(keyedBy: CodingKeys.self)
            type = try values.decode(String.self, forKey: .type)
            vocab = try values.decode([String: Int].self, forKey: .vocab)
            if let strings = try? values.decode([String].self, forKey: .merges) {
                merges = strings
            } else {
                merges = try values.decode([[String]].self, forKey: .merges).map { pair in
                    guard pair.count == 2 else { throw ImportFailure("Invalid BPE merge.") }
                    return pair.joined(separator: " ")
                }
            }
        }
    }

    let model: BPE
    let added_tokens: [Extra]
}

private struct TokenizerConfig: Decodable {
    let bos_token, pad_token: String?
    let eos_token: String
    let chat_template: String?
    let add_bos_token: Bool?
}

extension GGUFHeader {
    mutating func addTokenizer(from directory: URL, vocabularySize: Int, modelType: String) throws {
        let decoder = JSONDecoder()
        let tokenizer = try decoder.decode(MLXTokenizer.self, from: Data(
            contentsOf: directory.appendingPathComponent("tokenizer.json")))
        let config = try decoder.decode(TokenizerConfig.self, from: Data(
            contentsOf: directory.appendingPathComponent("tokenizer_config.json")))
        let model = tokenizer.model
        let qwen = modelType == "qwen3"
        let bosToken = qwen ? "<|endoftext|>" : "<|begin_of_text|>"
        let header = qwen ? "<|im_start|>" : "<|start_header_id|>"
        let expectedEOS = qwen ? ["<|im_end|>"] : ["<|eot_id|>", "<|end_of_text|>"]
        let count = model.vocab.count + tokenizer.added_tokens.count
        guard model.type == "BPE", !model.merges.isEmpty, expectedEOS.contains(config.eos_token),
              config.bos_token == bosToken || (qwen && config.bos_token == nil),
              count <= vocabularySize, count == vocabularySize || qwen else {
            throw ImportFailure("Unsupported \(modelType) byte-level BPE vocabulary.")
        }
        var tokens = [String](repeating: "", count: vocabularySize)
        var types = [Int32](repeating: 1, count: vocabularySize)
        func add(_ value: String, id: Int) throws {
            guard tokens.indices.contains(id), tokens[id].isEmpty, !value.isEmpty, !value.utf8.contains(0) else {
                throw ImportFailure("Invalid or duplicate BPE token ID: \(id)")
            }
            tokens[id] = value
        }
        for (value, id) in model.vocab { try add(value, id: id) }
        for token in tokenizer.added_tokens {
            try add(token.content, id: token.id)
            let control = token.content.hasPrefix("<|") && token.content.hasSuffix("|>")
            types[token.id] = token.special || control ? 3 : 4
        }
        // Qwen3's embedding table may include unused trailing rows.
        guard !tokens.prefix(count).contains("") else { throw ImportFailure("Gap in BPE token IDs.") }
        for id in count..<vocabularySize {
            tokens[id] = "[PAD\(id)]"
            types[id] = 5
        }
        let template: String
        if let embedded = config.chat_template {
            template = embedded
        } else {
            template = try String(contentsOf: directory.appendingPathComponent("chat_template.jinja"), encoding: .utf8)
        }
        guard let bos = tokens.firstIndex(of: bosToken), types[bos] == 3,
              let eos = tokens.firstIndex(of: config.eos_token), types[eos] == 3,
              template.contains(header), tokens.contains(header), !template.utf8.contains(0),
              qwen || (tokens.contains("<|end_header_id|>") && tokens.contains("<|eot_id|>")),
              model.merges.allSatisfy({ !$0.utf8.contains(0) && $0.split(separator: " ").count == 2 }) else {
            throw ImportFailure("Unsupported \(modelType) tokenizer or chat template.")
        }
        set("tokenizer.ggml.model", "gpt2")
        set("tokenizer.ggml.pre", qwen ? "qwen2" : "llama-bpe")
        set("tokenizer.ggml.tokens", tokens)
        set("tokenizer.ggml.token_type", types)
        set("tokenizer.ggml.merges", model.merges)
        set("tokenizer.ggml.bos_token_id", bos)
        set("tokenizer.ggml.eos_token_id", eos)
        if let pad = config.pad_token, let id = tokens.firstIndex(of: pad) {
            set("tokenizer.ggml.padding_token_id", id)
        }
        set("tokenizer.ggml.add_bos_token", config.add_bos_token ?? !qwen)
        set("tokenizer.ggml.add_sep_token", false)
        set("tokenizer.chat_template", template)
    }
}
