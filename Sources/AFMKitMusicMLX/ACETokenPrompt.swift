// Swift adaptation of ACE-Music/ACE-Music-V1-Flash acemusic/lm/contract.py,
// acemusic/lm/stages.py and acemusic/options.py (Apache-2.0).
import Foundation

/// The Flash checkpoint uses its own whitespace-sensitive chat template.
struct ACETokenPrompt {
    let caption: String
    let lyrics: String
    let score: String?
    let chat: String
    private let given: [String: String]
    private let timing: (target: Double, minimum: Double, ceiling: Double)?
    private static let order = ["bpm", "caption", "duration", "keyscale", "language", "timesignature"]

    init(prompt: String, lyrics: String, score: String?, duration: Double, settings: ACEGenerationSettings = .init()) throws {
        let caption = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let abc = score?.trimmingCharacters(in: .whitespacesAndNewlines)
        guard (abc?.utf8.count ?? 0) <= 32_768 else { throw ACETokenError.input }
        var words = lyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        // parseScore trims everything after the last complete bar, including trailing lyric fields.
        if words.isEmpty, let abc {
            words = abc.split(whereSeparator: \.isNewline).compactMap { line -> String? in
                let field = line.trimmingCharacters(in: .whitespaces)
                guard field.hasPrefix("w:") || field.hasPrefix("W:") else { return nil }
                return field.dropFirst(2).trimmingCharacters(in: .whitespaces)
            }.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard !caption.isEmpty, caption.unicodeScalars.count + words.unicodeScalars.count <= 4096,
              (0.08...600).contains(duration) else {
            throw ACETokenError.input
        }
        for value in [caption, words, abc ?? ""] {
            guard !["<|", "<think>", "</think>", "<abc>", "</abc>"].contains(where: { value.contains($0) })
            else { throw ACETokenError.input }
        }
        self.caption = caption
        self.lyrics = words
        var given = ["duration": String(format: "%.15g", locale: Locale(identifier: "en_US_POSIX"), duration)]
        let minimum = Double(settings.songMinimum ?? 0)
        let ceiling = settings.songMaximum.map(Double.init) ?? duration
        if settings.followSongForm == true, !settings.exactTiming, abc == nil,
           minimum <= duration, duration <= ceiling {
            timing = (duration, minimum, ceiling)
            given.removeValue(forKey: "duration")
        } else {
            timing = nil
        }
        if let bpm = settings.bpm { given["bpm"] = String(bpm) }
        if let meter = settings.meter { given["timesignature"] = String(meter) }
        if let key = settings.key { given["keyscale"] = key }
        if let abc {
            self.score = try Self.parseScore(abc, fields: &given)
        } else {
            self.score = nil
        }
        self.given = given

        let lines = words.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
        let instrumental = lines.allSatisfy {
            $0.isEmpty || $0.range(of: #"^(?:\[[^\]]+\]\s*)+$"#, options: .regularExpression) != nil
        }
        let lyric = instrumental ? "[Instrumental]" : lines.joined(separator: "\n")
        var description = caption
        if let timing {
            let cue = ". About \(Int(timing.target.rounded())) seconds. Complete the last phrase, then let the ending resolve."
            // Optional guidance must never displace even one lyric character.
            if caption.unicodeScalars.count + cue.unicodeScalars.count + lyric.unicodeScalars.count + 24 <= 4096 {
                description += cue
            }
        }
        let user = "# Caption\n\(description)\n\n# Lyric\n\(lyric)\n".unicodeScalars.prefix(4096)
        self.chat = "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n"
            + "<|im_start|>user\n\(String(user))\n\n# Reference\nnone\nuse_abc: \(abc != nil)<|im_end|>\n"
            + "<|im_start|>assistant\n"
    }

    /// A complete instrumental score already fixes all the musical metadata.
    /// Keep the requested sound and section role instead of sampling a second
    /// description that can introduce an ending in the middle of a set.
    var scoredPlan: (String, [String: String])? {
        guard score != nil, lyrics.isEmpty,
              given["bpm"] != nil, given["keyscale"] != nil, given["timesignature"] != nil
        else { return nil }
        var fields = given
        fields["language"] = "unknown"
        fields["caption"] = caption
        // Quote the caption as one scalar, even when the prompt contains a
        // newline, quotation mark or a string that looks like a metadata key.
        guard let data = try? JSONEncoder().encode(caption),
              let quoted = String(data: data, encoding: .utf8) else { return nil }
        var text = "<think>\n"
        for key in Self.order {
            guard let value = fields[key] else { return nil }
            text += "\(key): \(key == "caption" ? quoted : value)\n"
        }
        return (text, fields)
    }

    var planPrefix: String {
        "<think>\n" + (given["bpm"].map { "bpm: \($0)\n" } ?? "")
    }

    /// Preserve the model's original line wrapping and quoting when continuing a plan.
    /// Insert a supplied field at its training position and let subsequent fields follow it.
    func continuation(from text: String) -> String? {
        let lines = text.components(separatedBy: "\n")
        var given = self.given
        if let timing {
            // Use ACE's own duration when musically plausible. Keep headroom
            // for a late release. This check never suppresses the end token.
            let prediction = lines.first { $0.hasPrefix("duration:") }
                .flatMap { Double($0.dropFirst(9).trimmingCharacters(in: .whitespaces)) }
            let latest = timing.target + (timing.ceiling - timing.target) / 2
            if prediction.map({ (max(timing.minimum, timing.target * 0.8)...latest).contains($0) }) != true {
                given["duration"] = String(format: "%.15g", locale: Locale(identifier: "en_US_POSIX"), timing.target)
            }
        }
        for (index, key) in Self.order.enumerated() {
            guard let expected = given[key] else { continue }
            let prefix = key + ":"
            let cut: Int
            if let position = lines.firstIndex(where: { $0.hasPrefix(prefix) }) {
                let value = lines[position].dropFirst(prefix.count).trimmingCharacters(in: .whitespaces)
                if value == expected { continue }
                cut = position
            } else {
                let later = Self.order.dropFirst(index + 1)
                cut = lines.firstIndex { line in later.contains { line.hasPrefix($0 + ":") } } ?? lines.endIndex
            }
            let start = lines.prefix(cut).joined(separator: "\n").trimmingCharacters(in: .newlines)
            return "\(start)\n\(key): \(expected)\n"
        }
        return nil
    }

    /// Read only the model's six scalar fields. A caption may wrap onto indented lines.
    /// No arbitrary YAML objects, references or tags are evaluated.
    func metadata(from text: String) -> [String: String]? {
        guard text.hasPrefix("<think>\n"), !text.contains("<|"), !text.contains("<abc>") else { return nil }
        var fields = [String: String]()
        var previous: String?
        for line in text.split(separator: "\n").dropFirst() {
            if line.first?.isWhitespace == true, previous == "caption" {
                fields["caption", default: ""] += " " + line.trimmingCharacters(in: .whitespaces)
                continue
            }
            guard let split = line.firstIndex(of: ":") else { return nil }
            let key = String(line[..<split])
            guard Self.order.contains(key), fields[key] == nil else { return nil }
            fields[key] = line[line.index(after: split)...].trimmingCharacters(in: .whitespaces)
            previous = key
        }
        guard given.allSatisfy({ fields[$0.key] == $0.value }) else { return nil }
        for (key, raw) in fields {
            var value = raw
            if raw.count >= 2, raw.hasPrefix("'"), raw.hasSuffix("'") {
                value = String(raw.dropFirst().dropLast()).replacingOccurrences(of: "''", with: "'")
            } else if raw.hasPrefix("\""), let decoded = try? JSONDecoder().decode(String.self, from: Data(raw.utf8)) {
                value = decoded
            } else if key == "caption", let first = raw.first, first == "|" || first == ">" {
                value = String(raw.drop(while: { "|>+- ".contains($0) }))
            }
            fields[key] = ["", "n/a", "none", "null"].contains(value.lowercased()) ? nil : value
        }
        return fields
    }

    func musicPrefix(plan: String) -> String {
        chat + plan + "</think>" + (score.map { "\n<abc>\n\($0)\n</abc>" } ?? "") + "\n\n"
    }

    private static func parseScore(_ text: String, fields: inout [String: String]) throws -> String {
        let lines = text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).map(String.init)
        guard let keyLine = lines.firstIndex(where: { $0.hasPrefix("K:") }) else { throw ACETokenError.input }
        for line in lines[...keyLine] {
            if let key = line.wholeMatch(of: #/K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*/#) {
                let mode = ["m", "min", "minor"].contains(String(key.3 ?? "")) ? "minor" : "major"
                let accidental = key.2 == "b" ? "♭" : String(key.2)
                fields["keyscale"] = "\(key.1)\(accidental) \(mode)"
            } else if let meter = line.wholeMatch(of: #/M:\s*([0-9]+)/[0-9]+\s*/#) {
                fields["timesignature"] = String(meter.1)
            } else if let tempo = line.wholeMatch(of: #/Q:\s*([0-9]+)/([0-9]+)\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*/#),
                      let numerator = Double(tempo.1), let denominator = Double(tempo.2), let speed = Double(tempo.3) {
                let bpm = speed * 4 * numerator / denominator
                guard (0.08...300).contains(bpm) else { throw ACETokenError.input }
                fields["bpm"] = String(format: "%.15g", locale: Locale(identifier: "en_US_POSIX"), (bpm * 10).rounded() / 10)
            }
        }
        // Drop any unfinished last measure. Do not count separators in chords or comments.
        var pitched = false
        var complete: (line: Int, end: String.Index)?
        for index in lines.indices where index > keyLine {
            let line = lines[index]
            if line.range(of: #"^\s*[A-Za-z]:"#, options: .regularExpression) != nil { continue }
            var quoted = false
            for position in line.indices {
                let char = line[position]
                if char == "\"" { quoted.toggle(); continue }
                if quoted { continue }
                if char == "%" { break }
                if "ABCDEFGabcdefgzZ".contains(char) { pitched = true }
                if char == "|", pitched {
                    var end = line.index(after: position)
                    if end < line.endIndex, ":]".contains(line[end]) { end = line.index(after: end) }
                    complete = (index, end)
                }
            }
        }
        guard let complete else { throw ACETokenError.input }
        return lines.prefix(complete.line).joined(separator: "\n") + "\n" + String(lines[complete.line][..<complete.end])
    }
}
