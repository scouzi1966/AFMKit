// Swift adaptation of the ACE Music V1 Flash language model contract and sampling rules.
// Upstream ACE-Music/ACE-Music-V1-Flash, Apache-2.0.
import Foundation
import Hub
import MLX
import Tokenizers

struct ACEMusicPlan: Sendable {
    var codes: [Int]
    var musicPrefix = ""
    var window = 0...0
    var stop: NativeACEMusic.StopReason = .tokenLimit
    let caption: String
    let lyrics: String
    let bpm: Int?
    let key: String?
    let meter: Int?
}

enum ACETokenError: LocalizedError {
    case tokenizer, input, context, planning, logits, noMusic

    var errorDescription: String? {
        switch self {
        case .tokenizer: "ACE Music requires the local Flash tokenizer and its 32,768 contiguous music tokens."
        case .input: "Check the music prompt, duration and optional ABC score."
        case .context: "The music request exceeds the Flash language model context."
        case .planning: "The Flash model did not complete its musical plan."
        case .logits: "Invalid Flash language model output."
        case .noMusic: "The Flash model stopped before producing a complete music token pair."
        }
    }
}

/// Owned by one inference worker. The planner and audio stage each start with a fresh cache.
final class ACETokenGenerator {
    private let tokenizer: any Tokenizer
    private let model: ACELanguageModel
    private let first: Int
    private let stops: Set<Int>
    private let planEnd: Int
    private let rows: [Int]
    private static let vocab = 32_768
    private static let context = 24_576

    private let settings: ACEGenerationSettings

    init(directory: URL, settings: ACEGenerationSettings = .init()) throws {
        self.settings = settings
        try Task.checkCancellation()
        let (text, base) = try Self.loadVocabulary(directory)
        guard let end = text.convertTokenToId("<|im_end|>"),
              let boundary = text.convertTokenToId("</think>"),
              text.encode(text: "</think>", addSpecialTokens: false) == [boundary]
        else { throw ACETokenError.tokenizer }
        let stopIDs = Set([end, text.eosTokenId ?? end])
        guard (0..<base).contains(boundary),
              stopIDs.allSatisfy({ (0..<base).contains($0) }) else { throw ACETokenError.tokenizer }
        self.tokenizer = text
        self.first = base
        self.stops = stopIDs
        self.planEnd = boundary
        self.rows = Array(base..<(base + Self.vocab)) + stopIDs.sorted()
        self.model = try ACELanguageModel(directory: directory)
    }

    private static func loadVocabulary(_ directory: URL) throws -> (any Tokenizer, Int) {
        func json(_ name: String) throws -> [NSString: Any] {
            let data = try Data(contentsOf: directory.appendingPathComponent(name), options: .mappedIfSafe)
            guard let object = try JSONSerialization.jsonObject(with: data) as? [NSString: Any] else {
                throw ACETokenError.tokenizer
            }
            return object
        }
        let config = try json("tokenizer_config.json")
        var data = try json("tokenizer.json")
        // swift-transformers 1.3.3 assumes a BPE merges array and indexes each
        // pair unconditionally. Reject partial checkpoint files before loading.
        guard let bpe = data["model"] as? [NSString: Any], bpe["type"] as? String == "BPE",
              let merges = bpe["merges"] as? [Any], !merges.isEmpty,
              merges.allSatisfy({ element in
                  if let pair = element as? [String] { return pair.count == 2 }
                  if let pair = element as? String { return pair.split(separator: " ").count == 2 }
                  return false
              }) else { throw ACETokenError.tokenizer }
        // Music IDs are never tokenized as input text. Keep them out of the regular
        // expression built by swift-transformers for matching special text tokens.
        var music = [String: Int]()
        if let added = data["added_tokens"] as? [[String: Any]] {
            data["added_tokens"] = added.filter { entry in
                guard let text = entry["content"] as? String, let id = entry["id"] as? Int,
                      text.utf8.count == 9, text.hasPrefix("<|"), text.hasSuffix("|>"),
                      Int(text.dropFirst(2).dropLast(2)) != nil else { return true }
                music[text] = id
                return false
            }
        }
        let text = try AutoTokenizer.from(tokenizerConfig: Config(config), tokenizerData: Config(data))
        func id(_ token: String) -> Int? { music[token] ?? text.convertTokenToId(token) }
        guard let base = id("<|00000|>"), base == 248_077 else { throw ACETokenError.tokenizer }
        for index in 0..<vocab {
            guard id(String(format: "<|%05d|>", index)) == base + index else { throw ACETokenError.tokenizer }
        }
        return (text, base)
    }

    static func codeLimit(duration: Double, scored: Bool) -> Int {
        // Scored sections must reach the final beat even when the tempo does
        // not divide the 25 Hz token grid. The decoder trims excess frames.
        if scored { return ((Int((duration * 48_000).rounded()) + 3839) / 3840) * 2 }
        return Int((duration * 25).rounded(.down)) & ~1
    }

    /// Use the requested length as a planning cue, never as an end-token gate.
    /// Rebuild the recurrent state once before the closing phrase.
    /// This keeps the exact accepted prefix and sampler history. No re-roll,
    /// second audio render, or minimum duration is introduced.
    static func refreshPoint(duration: Double, scored: Bool, vocal: Bool, settings: ACEGenerationSettings) -> Int? {
        guard settings.refreshSongContext == true, !scored, !settings.exactTiming,
              settings.followSongForm != true, let minimum = settings.songMinimum,
              let maximum = settings.songMaximum, (1...600).contains(minimum),
              (minimum...600).contains(maximum), (Double(minimum)...Double(maximum)).contains(duration),
              let bpm = settings.bpm, (20...300).contains(bpm),
              let meter = settings.meter, (1...16).contains(meter) else { return nil }
        // Allow about four seconds per line of a four-line refrain. Move
        // the same refresh one phrase earlier at fast tempos, only when
        // there is still at least half a song before the closing section.
        let phrase = 8 * Double(meter) * 60 / Double(bpm)
        let bars = vocal && phrase < 16 && duration >= 4 * phrase ? 2 * phrase : phrase
        let position = duration - bars
        guard position >= max(16, bars) else { return nil }
        return Int((position * 12.5).rounded()) * 2
    }

    func generate(prompt: String, lyrics: String, score: String?, duration: Double, seed: UInt64,
                  progress: NativeACEMusic.ProgressHandler? = nil, window: ClosedRange<Int>) throws -> ACEMusicPlan {
        try Task.checkCancellation()
        var planning = settings
        if let ceiling = planning.songMaximum { planning.songMaximum = min(ceiling, window.upperBound / 25) }
        let request = try ACETokenPrompt(prompt: prompt, lyrics: lyrics, score: score, duration: duration, settings: planning)
        defer { model.reset() }
        let fixed = (score != nil) || settings.exactTiming
        var stop: NativeACEMusic.StopReason = fixed ? .fixedLength : .tokenLimit
        let refresh = Self.refreshPoint(duration: duration, scored: score != nil,
                                        vocal: !request.lyrics.isEmpty, settings: settings)
        var result = try Self.generate(request: request, plan: { try plan(request, seed: seed) }) { prefix in
            try sample(prefix: prefix, window: window, seed: seed, progress: progress, stop: &stop, refresh: refresh)
        }
        result.stop = stop
        result.window = window
        return result
    }

    /// Rebuild the recurrent cache from the identical plan and committed music
    /// codes. Only the continuation gets a fresh random stream.
    func retake(_ original: ACEMusicPlan, keeping count: Int, seed: UInt64,
                progress: NativeACEMusic.ProgressHandler?) throws -> ACEMusicPlan {
        guard original.stop != .fixedLength, count > 0, count.isMultiple(of: 2),
              count < original.codes.count, count + 2 < original.window.upperBound else {
            throw ACETokenError.input
        }
        defer { model.reset() }
        let window = max(original.window.lowerBound, count + 2)...original.window.upperBound
        var result = original
        var stop = NativeACEMusic.StopReason.tokenLimit
        result.codes = try sample(prefix: original.musicPrefix, window: window, seed: seed,
                                  progress: progress, stop: &stop, keeping: Array(original.codes.prefix(count)))
        result.stop = stop
        return result
    }

    static func generate(request: ACETokenPrompt, plan: () throws -> (String, [String: String]),
                         sample: (String) throws -> [Int]) throws -> ACEMusicPlan {
        let (text, fields) = try request.scoredPlan ?? plan()
        let prefix = request.musicPrefix(plan: text)
        let codes = try sample(prefix)
        return ACEMusicPlan(codes: codes, musicPrefix: prefix, caption: fields["caption"] ?? request.caption,
                            lyrics: request.lyrics, bpm: fields["bpm"].flatMap(Int.init),
                            key: fields["keyscale"], meter: fields["timesignature"].flatMap(Int.init))
    }

    static func codeWindow(duration: Double, fixed: Bool, settings: ACEGenerationSettings, maximum: Int = 600) throws -> ClosedRange<Int> {
        guard (0.08...Double(maximum)).contains(duration) else { throw ACETokenError.input }
        let exact = fixed || settings.exactTiming
        let target = codeLimit(duration: duration, scored: exact)
        guard let low = settings.songMinimum, let high = settings.songMaximum else {
            return exact ? target...target : 0...target
        }
        guard (1...600).contains(low), (low...600).contains(high),
              Double(low) <= duration, duration <= Double(high) else { throw ACETokenError.input }
        if exact { return target...target }
        let first = codeLimit(duration: Double(low), scored: true)
        let last = codeLimit(duration: Double(min(high, maximum)), scored: false)
        guard first <= last else { throw ACETokenError.input }
        return first...last
    }

    private func sample(prefix: String, window: ClosedRange<Int>, seed: UInt64,
                        progress: NativeACEMusic.ProgressHandler?, stop: inout NativeACEMusic.StopReason,
                        keeping: [Int] = [], refresh: Int? = nil) throws -> [Int] {
        let limit = window.upperBound
        let input = try encode(prefix)
        guard input.count + limit <= Self.context else { throw ACETokenError.context }
        model.reset()
        var sampler = ACETokenSampler(seed: seed &+ 1)
        guard keeping.count < limit, keeping.allSatisfy((0..<Self.vocab).contains) else {
            throw ACETokenError.input
        }
        var codes = keeping
        codes.reserveCapacity(limit)
        var tokens = input + keeping.map { rows[$0] }
        progress?(.composing(codes.count, limit))
        for _ in codes.count..<limit {
            try Task.checkCancellation()
            if codes.count == refresh {
                // logits pre-fills in bounded chunks, checking cancellation between them.
                model.reset()
                tokens = input + codes.map { rows[$0] }
            }
            let scores = try model.logits(tokens, rows: rows).asType(.float32).asArray(Float.self)
            guard scores.count == rows.count else { throw ACETokenError.logits }
            // A supplied score belongs to a continuous set. Hold its time grid even
            // if the language model prefers a cadence before the shared last bars.
            let count = codes.count >= window.lowerBound ? rows.count : Self.vocab
            let index = try sampler.sample(scores, count: count, history: codes, music: true)
            if index >= Self.vocab { stop = .endToken; break }
            codes.append(index)
            if codes.count.isMultiple(of: 8) || codes.count == limit {
                progress?(.composing(codes.count, limit))
            }
            tokens = [rows[index]]
        }
        if !codes.count.isMultiple(of: 2) { codes.removeLast() }
        guard !codes.isEmpty else { throw ACETokenError.noMusic }
        return codes
    }

    private func encode(_ text: String) throws -> [Int] {
        let ids = tokenizer.encode(text: text, addSpecialTokens: false)
        guard !ids.isEmpty, ids.allSatisfy({ (0..<first).contains($0) }) else { throw ACETokenError.input }
        return ids
    }

    private func plan(_ request: ACETokenPrompt, seed: UInt64) throws -> (String, [String: String]) {
        for attempt in 0..<5 {
            var prefix = request.planPrefix
            // The supplied duration, key and metre may each change the continuation.
            // Bound both the number of rewrites and the total length of each attempt.
            rewrite: for _ in 0..<4 {
                model.reset()
                var tokens = try encode(request.chat + prefix)
                let budget = 1024 - (try encode(prefix)).count
                guard budget > 0 else { break }
                guard tokens.count + budget <= Self.context else { throw ACETokenError.context }
                var generated = [Int]()
                var sampler = ACETokenSampler(seed: seed &+ UInt64(attempt) * 1_000_003)
                for _ in 0..<budget {
                    try Task.checkCancellation()
                    let logits = try model.logits(tokens).asType(.float32).asArray(Float.self)
                    guard logits.count >= first else { throw ACETokenError.logits }
                    let id = try sampler.sample(logits, count: first, history: [], music: false)
                    if id == planEnd {
                        let text = prefix + tokenizer.decode(tokens: generated, skipSpecialTokens: false)
                        if let next = request.continuation(from: text) {
                            prefix = next
                            continue rewrite
                        }
                        if let fields = request.metadata(from: text) { return (text, fields) }
                        break
                    }
                    if stops.contains(id) { break }
                    generated.append(id)
                    tokens = [id]
                }
                break
            }
        }
        throw ACETokenError.planning
    }
}

/// Both stages default to temperature 1. Top-p applies to the *renormalized* top-k.
/// Stable ID ordering matters because many BF16 logits tie at the cutoff.
struct ACETokenSampler {
    private var state: UInt64
    init(seed: UInt64) { state = seed }

    mutating func sample(_ logits: [Float], count: Int, history: [Int], music: Bool) throws -> Int {
        guard count > 0, count <= logits.count else { throw ACETokenError.logits }
        let k = min(count, music ? 100 : 30)
        var scores = logits
        if music {
            for id in history.suffix(50) {
                guard id >= 0, id < count else { throw ACETokenError.logits }
                scores[id] = scores[id] < 0 ? scores[id] * 1.2 : scores[id] / 1.2
            }
        }
        var top = [Int]()
        top.reserveCapacity(k + 1)
        for i in 0..<count {
            let value = scores[i]
            if value == -.infinity { continue }
            guard value.isFinite else { throw ACETokenError.logits }
            if top.count == k, value <= scores[top[k - 1]] { continue }
            var low = 0
            var high = top.count
            while low < high {
                let mid = (low + high) / 2
                if scores[top[mid]] >= value { low = mid + 1 } else { high = mid }
            }
            top.insert(i, at: low)
            if top.count > k { top.removeLast() }
        }
        guard let best = top.first else { throw ACETokenError.logits }
        let weights = top.map { exp(Double(scores[$0] - scores[best])) }
        let cutoff = weights.reduce(0, +) * (music ? 0.95 : 0.9)
        var mass = 0.0
        var end = 0
        while mass < cutoff && end < weights.count {
            mass += weights[end]
            end += 1
        }
        // Independent SplitMix64 streams keep seeded sampling local to this request.
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        var draw = Double((z ^ (z >> 31)) >> 11) * 0x1.0p-53 * mass
        for i in 0..<end {
            draw -= weights[i]
            if draw <= 0 { return top[i] }
        }
        return top[end - 1]
    }
}
