// Swift adaptation of ACE-Music/ACE-Music-V1-Flash v0.4.4 (bfce863),
// acemusic/options.py with_tempo and cover/transpose.py instrumental, Apache-2.0.
import Foundation

/// Explicit transforms for a copy of an ABC score. An unchanged score continues
/// to take precedence over hints in the caption.
public enum ACEFlashScore {
    public static let upstreamVersion = "0.4.4"

    /// Remove words and give named vocal parts instrumental identities. Preserve
    /// melody notes, inline voice switches, section names and other instruments.
    public static func instrumental(_ score: String) -> String {
        var continuingWords = false
        let lines = score.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
            .filter {
                // Use the same whitespace set as the ACE lyric fallback.
                let field = $0.trimmingCharacters(in: .whitespaces)
                if field.hasPrefix("+:") { return !continuingWords }
                continuingWords = field.hasPrefix("w:") || field.hasPrefix("W:")
                return !continuingWords
            }
        let voice = #/(^\s*V:\s*|\[V:\s*)([^\s\]]+)([^\]]*)(?=\]|$)/#
        var used = Set<String>()
        var order = [String]()
        var labels = [String: String]()
        for line in lines {
            let music = line.prefix { $0 != "%" }
            for match in music.matches(of: voice) {
                let id = String(match.2)
                if used.insert(id).inserted { order.append(id) }
                if let label = match.3.firstMatch(of: #/\b(?:name|nm)="([^"]+)"/#)?.1 {
                    labels[id] = String(label)
                }
            }
        }
        // Resolve each part once. An inline [V:Lead] cannot override a
        // declared "Lead Guitar" label, even when it precedes the declaration.
        let vocal = order.filter { id in
            let role = labels[id] ?? id
            return (id + " " + role).contains(#/(?i)vocal|voice/#)
                || role.wholeMatch(of: #/(?i)(?:soprano|alto|tenor|baritone|mezzo|lead|choir)(?:\s*\d+)?/#) != nil
        }
        var names = [String: String]()
        var next = 2
        for id in vocal {
            while used.contains("Ins\(next)") { next += 1 }
            names[id] = "Ins\(next)"
            next += 1
        }
        return lines.map { line -> String in
            if let directive = line.prefixMatch(of: #/^\s*%%(?:score|staves)\s+/#) {
                let body = line[directive.range.upperBound...].prefix { $0 != "%" }
                let mapped = body.replacing(#/[\w-]+/#) { names[String($0.0)] ?? String($0.0) }
                return String(directive.0) + mapped + String(line[body.endIndex...])
            }
            let music = line.prefix { $0 != "%" }
            let result = music.replacing(voice) { match in
                guard let name = names[String(match.2)] else { return String(match.0) }
                let attributes = match.3.replacing(#/\b(name|nm)="[^"]*"/#) { "\($0.1)=\"\(name) Melody\"" }
                    .replacing(#/\b(snm|sname|subname)="[^"]*"/#) { "\($0.1)=\"\(name).\"" }
                return String(match.1) + name + attributes
            }
            return result + String(line[music.endIndex...])
        }.joined(separator: "\n")
    }

    /// Bare numeric Q fields count ABC unit lengths. Without L, the meter
    /// chooses the default unit (ABC 2.1, unit note length and deprecated tempo forms).
    private static func unit(_ header: ArraySlice<String>) -> Double? {
        if let length = header.last(where: { $0.hasPrefix("L:") }) {
            guard let field = length.prefix(while: { $0 != "%" }).wholeMatch(of: #/L:\s*(\d+)/(\d+)\s*/#),
                  let n = Double(field.1), let d = Double(field.2), n > 0, d > 0 else { return nil }
            return n / d
        }
        if let meter = header.last(where: { $0.hasPrefix("M:") })?.prefixMatch(of: #/M:\s*(\d+)/(\d+)/#),
           let n = Double(meter.1), let d = Double(meter.2), d > 0, n / d < 0.75 { return 1.0 / 16 }
        return 1.0 / 8
    }

    /// Scale numeric changes in proportion to the first tempo. The engine
    /// reads a numeric header without a comment. Keep any comment on its own line.
    public static func withTempo(_ bpm: Int, in score: String) -> String? {
        guard (30...300).contains(bpm) else { return nil }
        var lines = score.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).map(String.init)
        guard let key = lines.firstIndex(where: { $0.hasPrefix("K:") }) else { return nil }
        let headers = lines[..<key].indices.filter { lines[$0].hasPrefix("Q:") }
        guard headers.count <= 1 else { return nil }
        let cue = #/(^Q:|\[Q:)\s*(?:(\d+)/(\d+)\s*=\s*)?(\d+(?:\.\d+)?)(?=\s*(?:\]|$))/#
        var ratio: Double?
        for i in lines.indices where lines[i].contains("Q:") {
            let music = lines[i].prefix { $0 != "%" }
            if music.contains(#/^\s*(?:[wW]|\+):/#) { continue }
            if i == headers.first && music.firstMatch(of: cue)?.1 != "Q:" { return nil }
            var invalid = false
            let revised = music.replacing(cue) { match -> String in
                guard let number = Double(match.4), number > 0 else { invalid = true; return "" }
                let beat: Double
                if let n = match.2.flatMap({ Double($0) }), let d = match.3.flatMap({ Double($0) }) {
                    beat = n / d
                } else if let length = unit(lines[..<key]) {
                    beat = length
                } else { invalid = true; return "" }
                let initial = number * beat * 4
                guard initial.isFinite, initial > 0 else { invalid = true; return "" }
                let factor = ratio ?? (Double(bpm) / initial)
                ratio = factor
                let tenths = number * factor * 10
                guard tenths.isFinite, tenths >= 0.5 else { invalid = true; return "" }
                // Avoid rounding the requested tempo in compound meters.
                if i == headers.first && (match.2 == nil || abs(tenths.rounded() - tenths) > 1e-7) {
                    return "Q:1/4=\(bpm)"
                }
                let prefix: String
                if let n = match.2, let d = match.3 { prefix = "\(n)/\(d)=" }
                else { prefix = "" }
                let value = String(format: "%.15g", locale: Locale(identifier: "en_US_POSIX"), tenths.rounded() / 10)
                return String(match.1) + prefix + value
            }
            if invalid { return nil }
            let comment = String(lines[i][music.endIndex...])
            lines[i] = revised + (i == headers.first && !comment.isEmpty ? "\n" : "") + comment
        }
        if headers.isEmpty { lines.insert("Q:1/4=\(bpm)", at: key) }
        return lines.joined(separator: "\n")
    }
}
