// Swift full-song inference adapted from ACE-Music/ACE-Music-V1-Flash (Apache-2.0),
// acemusic/backend/mlx/dit.py, acemusic/lm/conditions.py and acemusic/solver.py.

import Foundation
import Hub
import MLX
import MLXNN
import NaturalLanguage
import Tokenizers

/// Flash's full-context, unit-guidance path. Output is 25 Hz, 128-channel audio latents.
final class ACEDiT {
    private struct Settings: Decodable {
        let patch_size: Int
        let tower: ACEDiTTower.Config
        let text_tower: ACEDiTTower.Config
        struct Sampler: Decodable {
            let shift: Float
            let cfg_scale: Float
        }
        let sampler: Sampler
    }

    private struct TextEncoders {
        let tokenizer: any Tokenizer
        let prompt: ACEDiTTower
        let lyrics: ACEDiTTower
    }
    private let staged: Bool
    private var encoders: TextEncoders?
    private let backbone: ACEDiTTower
    private var weights: [String: MLXArray]
    private let shift: Float

    private let steps = 15

    init(directory: URL, staged: Bool = false, adapter: ACEDiTAdapter? = nil) throws {
        self.staged = staged
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let settings = try JSONDecoder().decode(Settings.self, from: data)
        guard settings.patch_size == 1, settings.tower.hidden_size == 2048,
              settings.tower.num_hidden_layers == 24, settings.text_tower.hidden_size == 1024,
              settings.sampler.cfg_scale == 1, settings.sampler.shift > 0 else {
            throw ACEDiTError("expected an ACE Music V1 Flash checkpoint")
        }
        shift = settings.sampler.shift
        let folder = directory.appendingPathComponent("tokenizer", isDirectory: true)
        func localJSON(_ name: String) throws -> Config {
            let data = try Data(contentsOf: folder.appendingPathComponent(name), options: .mappedIfSafe)
            guard let object = try JSONSerialization.jsonObject(with: data) as? [NSString: Any] else {
                throw ACEDiTError("invalid tokenizer file \(name)")
            }
            return Config(object)
        }
        let tokenizer = try AutoTokenizer.from(tokenizerConfig: localJSON("tokenizer_config.json"),
                                           tokenizerData: localJSON("tokenizer.json"), strict: false)
        var all = try MLX.loadArrays(url: directory.appendingPathComponent("weights.safetensors"))
        try adapter?.merge(into: &all)
        let promptEncoder = try ACEDiTTower(settings.text_tower, weights: all, prefix: "prompt_encoder",
                                        norm: "prompt_encoder.norm.weight", bidirectional: false)
        let lyricEncoder = try ACEDiTTower(settings.text_tower, weights: all, prefix: "lyrics_encoder",
                                       norm: "lyrics_encoder.norm.weight", bidirectional: false)
        encoders = TextEncoders(tokenizer: tokenizer, prompt: promptEncoder, lyrics: lyricEncoder)
        backbone = try ACEDiTTower(settings.tower, weights: all, prefix: "model",
                                  norm: "model.final_norm.weight", bidirectional: true)
        var w = [String: MLXArray]()
        func load(_ name: String, _ shape: [Int], _ dtype: DType = .bfloat16) throws {
            guard let value = all[name], value.shape == shape, value.dtype == dtype else {
                throw ACEDiTError("missing or incompatible \(name), expected \(shape)")
            }
            w[name] = value
        }
        try load("silence_latents", [1, 10000, 128], .float32)
        try load("prompt_encoder.embed_tokens.weight", [248320, 1024])
        try load("lyrics_encoder.embed_tokens.weight", [248320, 1024])
        try load("model.vocal_ref_encoder.null_token", [1, 1, 2048])
        try load("model.embeddings.mask_embed.weight", [2, 2048])
        try load("model.embeddings.time_embed.weight", [4096, 2048])
        try load("model.embeddings.ace_music_token_embed.weight", [32768, 512])
        try load("model.embeddings.ace_music_token_proj.weight", [2048, 512])
        try load("model.proj_in.weight", [2048, 8192, 1])
        try load("model.proj_out.weight", [2048, 2048, 1])
        try load("model.proj_in.bias", [2048])
        try load("model.proj_out.bias", [2048])
        for (name, input, output) in [
            ("target_proj", 128, 2048), ("src_proj", 128, 2048), ("flow_head", 2048, 128),
            ("t_embed.mlp.0", 256, 2048), ("t_embed.mlp.2", 2048, 2048),
            ("prompt_proj", 1024, 2048), ("lyric_proj", 1024, 2048),
        ] {
            try load("model.\(name).weight", [output, input])
            try load("model.\(name).bias", [output])
        }
        weights = w
        // The safetensors loader is lazy. In a staged render defer the audio
        // backbone until after the two large text towers have been released.
        if !staged { try checkedEval(Array(all.values)) }
    }

    private func linear(_ x: MLXArray, _ name: String) -> MLXArray {
        addMM(weights["model.\(name).bias"]!, x, weights["model.\(name).weight"]!.T)
    }

    private func textCondition(caption: String, lyrics: String, seconds: Int, bpm: Int?,
                               key: String?, meter: Int?) throws -> MLXArray {
        guard let encoders else { throw ACEDiTError("text encoders already released") }
        let words = lyrics.replacingOccurrences(of: #"\[[^\]]*\]"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let detected = words.isEmpty ? "zxx" : (NLLanguageRecognizer.dominantLanguage(for: words)?.rawValue ?? "en")
        let language = detected.hasPrefix("zh-") ? "zh" : detected
        let prompt = """
        # Instruction
        Generate audio semantic tokens based on the given conditions:

        # Caption
        \(caption)

        # Metas
        - bpm: \(bpm.map(String.init) ?? "N/A")
        - timesignature: \(meter.map(String.init) ?? "N/A")
        - keyscale: \(key ?? "N/A")
        - duration: \(seconds) seconds
        <|endoftext|>

        """
        let lyric = "# Languages\n\(language)\n\n# Lyric\n\(lyrics)<|endoftext|>\n"
        func encode(_ text: String, _ limit: Int, _ name: String, _ tower: ACEDiTTower) throws -> MLXArray {
            let table = weights["\(name)_encoder.embed_tokens.weight"]!
            let ids = encoders.tokenizer.encode(text: text).prefix(limit)
            guard !ids.isEmpty, ids.allSatisfy({ (0..<table.dim(0)).contains($0) }) else {
                throw ACEDiTError("invalid \(name) token IDs")
            }
            let embeddings = table.take(MLXArray(ids.map(Int32.init)), axis: 0)
            let result = try tower(embeddings)
            try checkedEval(result)
            return result
        }
        let p = try encode(prompt, 512, "prompt", encoders.prompt)
        let l = try encode(lyric, 2048, "lyrics", encoders.lyrics)
        let vocal = weights["model.vocal_ref_encoder.null_token"]!.reshaped(1, -1)
        return concatenated([linear(p, "prompt_proj"), linear(l, "lyric_proj"), vocal], axis: 0)
    }

    func generate(codes: [Int], caption: String, lyrics: String, bpm: Int?, key: String?,
                  meter: Int?, seed: UInt64, reference: MLXArray? = nil, songSeconds: Int? = nil,
                  progress: NativeACEMusic.ProgressHandler? = nil) throws -> MLXArray {
        progress?(.synthesizing(0, steps))
        try Task.checkCancellation()
        let frames = codes.count
        // The time embedding table has 4095 nonzero marks, one for every five audio frames.
        guard (1...20474).contains(frames), codes.allSatisfy({ (0..<32768).contains($0) }) else {
            throw ACEDiTError("invalid music sequence")
        }
        let locked = reference?.dim(0) ?? 0
        guard locked < frames, locked <= 256, reference == nil || reference?.shape == [locked, 128] else {
            throw ACEDiTError("invalid continuation context")
        }
        let text = try textCondition(caption: caption, lyrics: lyrics, seconds: songSeconds ?? ((frames + 24) / 25),
                                     bpm: bpm, key: key, meter: meter)
        if staged {
            try checkedEval(text)
            releaseTextEncoders()
        }
        ACEBufferPool.trace("text encoded")
        let features = makeFeatures(codes: codes)
        var noise = MLXRandom.normal([frames, 128], key: MLXRandom.key(seed))
        if !frames.isMultiple(of: 2) {
            noise = concatenated([noise, features.source[frames..., 0...]], axis: 0)
        }
        try checkedEval(text, features.context, features.music, features.valid, noise, features.frequencies)
        let state = try solve(noise, progress: progress) { latent, time in
            // ACE Flash MLX streaming recipe. At every evaluation (including the
            // midpoint) show the solver the committed sound at this noise level.
            let conditioned: MLXArray
            if let reference {
                let known = reference * (1 - time) + noise[..<locked, 0...] * time
                conditioned = concatenated([known, latent[locked..., 0...]], axis: 0)
            } else {
                conditioned = latent
            }
            let hidden = try audioHidden(conditioned, time: time, features: features, text: text)
            return project(hidden) * features.valid
        }
        if let reference {
            return concatenated([reference, state[locked..<frames, 0...]], axis: 0)
        }
        return state[..<frames, 0...]
    }

    func trainingText(_ example: ACEDiTTrainingExample) throws -> MLXArray {
        let text = try textCondition(caption: example.caption, lyrics: example.lyrics,
                                     seconds: (example.frameCount + 24) / 25, bpm: example.bpm,
                                     key: example.key, meter: example.meter)
        try checkedEval(text)
        return text
    }

    func releaseTextEncoders() {
        encoders = nil
        weights.removeValue(forKey: "prompt_encoder.embed_tokens.weight")
        weights.removeValue(forKey: "lyrics_encoder.embed_tokens.weight")
        Memory.clearCache()
    }

    private struct Features {
        let source, context, music, valid, frequencies: MLXArray
    }

    private func makeFeatures(codes: [Int]) -> Features {
        let frames = codes.count
        // A final odd frame gets a silence partner. It participates in attention but never moves.
        let count = frames + frames % 2
        let positions = 0..<count
        let mask = MLXArray(positions.map { Int32($0 < frames ? 1 : 0) })
        let valid = mask.asType(.float32).reshaped(count, 1)
        let marks = MLXArray(positions.map { Int32($0 % 5 == 0 ? $0 / 5 + 1 : 0) })
        let silence = weights["silence_latents"]![0]
        let source = silence.take(MLXArray(positions.map { Int32($0 % silence.dim(0)) }), axis: 0)
        let context = concatenated([
            linear(source.asType(.bfloat16), "src_proj"),
            weights["model.embeddings.mask_embed.weight"]!.take(mask, axis: 0),
            weights["model.embeddings.time_embed.weight"]!.take(marks, axis: 0),
        ], axis: 1)
        let ids = MLXArray(positions.map { Int32(codes[min($0, frames - 1)]) })
        let embedding = weights["model.embeddings.ace_music_token_embed.weight"]!.take(ids, axis: 0)
        let music = matmul(embedding, weights["model.embeddings.ace_music_token_proj.weight"]!.T)
        let logBase = -Foundation.log(Float(10000))
        let frequencies = MLXArray((0..<128).map { Foundation.exp(logBase * Float($0) / 128) })
        return Features(source: source, context: context, music: music, valid: valid, frequencies: frequencies)
    }

    private func audioHidden(_ conditioned: MLXArray, time: Float, features: Features, text: MLXArray,
                             beforeLastMLP: Bool = false) throws -> MLXArray {
        let input = weights["model.proj_in.weight"]!.reshaped(2048, 8192)
        let (context, music, frequencies) = (features.context, features.music, features.frequencies)
        let target = linear(conditioned.asType(.bfloat16), "target_proj")
        let patches = concatenated([target, context], axis: 1)
        let audio = addMM(weights["model.proj_in.bias"]!, patches, input.T) + music
        let theta = frequencies * time
        let t = concatenated([cos(theta), sin(theta)], axis: 0).reshaped(1, 256).asType(.bfloat16)
        let timeRow = linear(silu(linear(t, "t_embed.mlp.0")), "t_embed.mlp.2")
        let sequence = concatenated([text, timeRow, audio], axis: 0)
        let start = text.dim(0) + 1
        let hidden = try backbone(sequence, audioStart: start, staged: staged, beforeLastMLP: beforeLastMLP)
        return hidden[start..., 0...]
    }

    private func project(_ hidden: MLXArray) -> MLXArray {
        let output = weights["model.proj_out.weight"]!.reshaped(2048, 2048)
        let expanded = addMM(weights["model.proj_out.bias"]!, hidden, output)
        return linear(expanded, "flow_head").asType(.float32)
    }

    /// Stop the graph at the last attention residual. The custom recurrent
    /// Metal kernels are inference-only and never participate in autodiff.
    func trainingResidual(_ noisy: MLXArray, time: Float, codes: [Int], text: MLXArray) throws -> MLXArray {
        let x = try audioHidden(noisy, time: time, features: makeFeatures(codes: codes),
                                text: text, beforeLastMLP: true)
        try checkedEval(x)
        return x
    }

    func trainingVelocity(_ residual: MLXArray, factors: [MLXArray]) -> MLXArray {
        project(backbone.adaptedTail(residual, factors: factors))
    }

    // The default AB3 recipe uses 15 intervals and 16 model evaluations, including midpoint startup.
    private func solve(_ noise: MLXArray, progress: NativeACEMusic.ProgressHandler?, velocity: (MLXArray, Float) throws -> MLXArray) throws -> MLXArray {
        let grid: [Double] = (0...steps).map { index in
            let t = Float(steps - index) / Float(steps)
            return Double(shift * t / (1 + (shift - 1) * t))
        }
        var state = noise
        var history = [(time: Double, flow: MLXArray)]()
        for index in 0..<steps {
            try Task.checkCancellation()
            let start = grid[index], end = grid[index + 1]
            let h = start - end, middle = (start + end) / 2
            var value = try velocity(state, Float(start))
            if history.count == 3 { history.removeLast() }
            history.insert((start, value), at: 0)
            if index == 0 {
                let midpoint = state - value * Float(h / 2)
                try checkedEval(midpoint)
                value = try velocity(midpoint, Float(middle))
            } else {
                // Integrate the linear or quadratic velocity interpolant by Gaussian quadrature.
                let offset = h / (2 * Double(3).squareRoot())
                func basis(_ i: Int, at point: Double) -> Double {
                    var result = 1.0
                    for j in history.indices where i != j {
                        result *= (point - history[j].time) / (history[i].time - history[j].time)
                    }
                    return result
                }
                var sum = MLXArray.zeros(like: state)
                for i in history.indices {
                    let weight = (basis(i, at: middle - offset) + basis(i, at: middle + offset)) / 2
                    sum = sum + history[i].flow * Float(weight)
                }
                value = sum
            }
            state = state - value * Float(h)
            try checkedEval(state)
            ACEBufferPool.trace("solver step \(index + 1)")
            progress?(.synthesizing(index + 1, steps))
        }
        return state
    }
}
