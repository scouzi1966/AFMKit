import Foundation

/// Timing and optional musical metadata for a native ACE performance.
public struct ACEGenerationSettings: Codable, Equatable, Sendable {
    /// Lock to the requested length instead of sampling an end token.
    public var fixedDuration = false
    /// Hard performance bounds, independent of the requested plan duration.
    public var songMinimum: Int?
    public var songMaximum: Int?
    /// Let ACE propose timing from the lyrics and structure. Nil keeps the
    /// original pinned plan for existing recipes, radio and scored work.
    public var followSongForm: Bool?
    /// For new flexible song recordings only. Re-read the accepted codes once
    /// before the closing bars. Missing in old recipes, fixed work and Radio.
    public var refreshSongContext: Bool?
    public var bpm: Int?
    public var meter: Int?
    public var key: String?

    public init() {}

    // A single permitted duration needs the exact PCM path, including odd
    // seconds that would otherwise fall between paired music tokens.
    var exactTiming: Bool { fixedDuration || (songMinimum != nil && songMinimum == songMaximum) }

    public func validate() throws {
        if songMinimum != nil || songMaximum != nil {
            guard let songMinimum, let songMaximum, (1...600).contains(songMinimum),
                  (songMinimum...600).contains(songMaximum), !fixedDuration else {
                throw NativeACEMusic.Failure.invalid
            }
        }
        guard (20...300).contains(bpm ?? 120),
              (1...16).contains(meter ?? 4),
              (key ?? "C major").wholeMatch(of: #/[A-G][#b♭]? (major|minor)/#) != nil else {
            throw NativeACEMusic.Failure.invalid
        }
    }
}
