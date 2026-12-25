#if Xe
import AFMKitCore
import CAFMKitLlama
import Foundation

extension XeRuntime {
    func prompt(_ messages: [AFMMessage]) throws -> [Int32] {
        guard !messages.isEmpty else { throw AFMError.invalidRequest("Missing messages.") }
        guard let template = llama_model_chat_template(model, nil) else {
            throw AFMError.unsupportedCapability("GGUF has no chat template.")
        }
        var allocations = [UnsafeMutablePointer<CChar>]()
        defer { for p in allocations { free(p) } }
        func copy(_ string: String) throws -> UnsafePointer<CChar> {
            guard !string.utf8.contains(0), let p = strdup(string) else {
                throw AFMError.invalidRequest("Invalid chat text.")
            }
            allocations.append(p)
            return UnsafePointer(p)
        }
        let chat = try messages.map { message -> llama_chat_message in
            guard message.role != .tool, message.toolCalls.isEmpty, message.toolCallID == nil,
                  message.name == nil else { throw AFMError.unsupportedCapability("Tools or named messages") }
            let content = try message.content.map { part in
                guard case .text(let text) = part else { throw AFMError.unsupportedCapability("Non-text input") }
                return text
            }.joined()
            return try llama_chat_message(role: copy(message.role.rawValue), content: copy(content))
        }
        let size = llama_chat_apply_template(template, chat, chat.count, true, nil, 0)
        guard size > 0 else { throw AFMError.unsupportedCapability("Unknown llama.cpp chat template") }
        var buffer = [CChar](repeating: 0, count: Int(size) + 1)
        guard llama_chat_apply_template(template, chat, chat.count, true, &buffer, size) == size else {
            throw AFMError.generationFailed("Chat formatting failed.")
        }
        var formatted = buffer.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
        // llama.cpp's built-in ChatML formatter omits Qwen3's non-thinking prefix.
        if String(cString: template).contains("enable_thinking"),
           formatted.hasSuffix("<|im_start|>assistant\n") {
            formatted += "<think>\n\n</think>\n\n"
        }
        return try tokens(formatted, template: true)
    }

    func piece(_ token: Int32) throws -> [UInt8] {
        var bytes = [CChar](repeating: 0, count: 128)
        var n = llama_token_to_piece(vocabulary, token, &bytes, 128, 0, false)
        if n < 0 && n != Int32.min {
            bytes = [CChar](repeating: 0, count: Int(-n))
            n = llama_token_to_piece(vocabulary, token, &bytes, -n, 0, false)
        }
        guard n >= 0 else { throw AFMError.generationFailed("Invalid generated token.") }
        return bytes.prefix(Int(n)).map(UInt8.init(bitPattern:))
    }
}

extension AFMRequest {
    func validateXe() throws {
        let o = options
        guard tools.isEmpty, o.responseConstraint == nil, o.reasoningEnabled != true,
              o.logprobs != true, o.topLogprobs == nil, !o.ignoreEndOfSequence else {
            throw AFMError.unsupportedCapability("Xe supports plain text generation only.")
        }
        guard (o.maximumResponseTokens ?? 1) > 0, (0...Int(Int32.max)).contains(o.topK ?? 0),
              (0...1).contains(o.topP ?? 1), (0...1).contains(o.minP ?? 0),
              (0...Float.greatestFiniteMagnitude).contains(Float(o.temperature ?? 0)),
              Float(o.repetitionPenalty ?? 1).isFinite, Float(o.repetitionPenalty ?? 1) > 0,
              Float(o.presencePenalty ?? 0).isFinite,
              (0..<Int(UInt32.max)).contains(o.seed ?? 0) else {
            throw AFMError.invalidRequest("Invalid sampling options or output limit.")
        }
    }
}

func xeSampler(_ options: AFMGenerationOptions, prompt: [Int32]) throws -> UnsafeMutablePointer<llama_sampler> {
    guard let chain = llama_sampler_chain_init(llama_sampler_chain_default_params()) else {
        throw AFMError.generationFailed("Failed to create sampler.")
    }
    if options.repetitionPenalty != nil || options.presencePenalty != nil {
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(
            64, Float(options.repetitionPenalty ?? 1), 0, Float(options.presencePenalty ?? 0)))
        for token in prompt.suffix(64) { llama_sampler_accept(chain, token) }
    }
    if let k = options.topK, k > 0 { llama_sampler_chain_add(chain, llama_sampler_init_top_k(Int32(k))) }
    if let p = options.topP { llama_sampler_chain_add(chain, llama_sampler_init_top_p(Float(p), 1)) }
    if let p = options.minP { llama_sampler_chain_add(chain, llama_sampler_init_min_p(Float(p), 1)) }
    if let temperature = options.temperature, temperature > 0 {
        llama_sampler_chain_add(chain, llama_sampler_init_temp(Float(temperature)))
        llama_sampler_chain_add(chain, llama_sampler_init_dist(options.seed.map(UInt32.init) ?? UInt32.max))
    } else {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy())
    }
    return chain
}
#endif
