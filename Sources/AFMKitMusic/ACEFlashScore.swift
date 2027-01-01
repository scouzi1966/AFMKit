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
        let lines = score.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
            .filter {
                // Use the same whitespace set as the ACE lyric fallback.
                let field = $0.trimmingCharacters(in: .whitespaces)
                return !field.hasPrefix("w:") && !field.hasPrefix("W:")
            }
        let voice = #/(^\s*V:\s*|\[V:\s*)([^\s\]]+)([^\]]*)(?=\]|$)/#
        var used = Set<String>()
        var vocal = [String]()
        for line in lines {
            let music = line.prefix { $0 != "%" }
            for match in music.matches(of: voice) {
                let id = String(match.2)
                used.insert(id)
                if (id + String(match.3)).contains(#/(?i)vocal|voice/#), !vocal.contains(id) {
                    vocal.append(id)
                }
            }
        }
        var names = [String: String]()
        var next = 2
        for id in vocal {
            while used.contains("Ins\(next)") { next += 1 }
            names[id] = "Ins\(next)"
            next += 1
        }
        return lines.map { line -> String in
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

    /// Scale subsequent tempo changes in proportion to the first tempo.
    /// Leave unsupported or ambiguous headers to the caller for manual review.
    public static func withTempo(_ bpm: Int, in score: String) -> String? {
        guard (30...300).contains(bpm) else { return nil }
        var lines = score.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).map(String.init)
        guard let key = lines.firstIndex(where: { $0.hasPrefix("K:") }) else { return nil }
        let headers = lines[..<key].indices.filter { lines[$0].hasPrefix("Q:") }
        if headers.isEmpty {
            lines.insert("Q:1/4=\(bpm)", at: key)
            return lines.joined(separator: "\n")
        }
        guard headers.count == 1,
              let tempo = lines[headers[0]].wholeMatch(of: #/Q:\s*(?:([0-9]+)/([0-9]+)\s*=\s*)?([0-9]+(?:\.[0-9]+)?)\s*/#),
              let numerator = Double(tempo.1 ?? "1"), let denominator = Double(tempo.2 ?? "4"),
              let speed = Double(tempo.3), numerator > 0, denominator > 0 else { return nil }
        let original = speed * 4 * numerator / denominator
        guard original.isFinite, original > 0 else { return nil }
        let ratio = Double(bpm) / original
        let cue = #/(^Q:|\[Q:)([ \t]*(?:[0-9]+/[0-9]+[ \t]*=[ \t]*)?)([0-9]+(?:\.[0-9]+)?)(?=[ \t]*(?:\]|$))/#
        for i in lines.indices {
            // Use a quarter-note header when one decimal of the original beat
            // cannot express the requested BPM exactly (e.g. dotted quarters).
            if i == headers[0] {
                let tenths = Double(bpm) * denominator * 10 / (4 * numerator)
                if tenths.rounded() != tenths {
                    lines[i] = "Q:1/4=\(bpm)"
                    continue
                }
            }
            guard lines[i].contains("Q:"), !lines[i].contains(#/^[wW]:/#) else { continue }
            let music = lines[i].prefix { $0 != "%" }
            let revised = music.replacing(cue) { match -> String in
                guard let number = Double(match.3), (number * ratio).isFinite else { return String(match.0) }
                let prefix = match.2.contains("=") ? String(match.2) : "1/4="
                let rate = (number * ratio * 10).rounded() / 10
                return String(match.1) + prefix + String(format: "%.15g", locale: Locale(identifier: "en_US_POSIX"), rate)
            }
            lines[i] = revised + String(lines[i][music.endIndex...])
        }
        return lines.joined(separator: "\n")
    }
}
