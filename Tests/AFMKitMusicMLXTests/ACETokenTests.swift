import XCTest
@testable import AFMKitMusicMLX

final class ACETokenTests: XCTestCase {
    func testSongTrainingTemplateAndInstrumentalTags() throws {
        let request = try ACETokenPrompt(prompt: "  Jazz ", lyrics: "[Intro]\r\n[*]  ", score: nil, duration: 12)
        let expected = "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n"
            + "<|im_start|>user\n# Caption\nJazz\n\n# Lyric\n[Instrumental]\n\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n"
            + "<|im_start|>assistant\n"
        XCTAssertEqual(request.chat, expected)
        let plan = "<think>\nbpm: 92\ncaption: 'Piano, bass and\n  drums'\nduration: 12\nkeyscale: C major\n"
        XCTAssertNil(request.continuation(from: plan))
        XCTAssertEqual(request.metadata(from: plan)?["caption"], "Piano, bass and drums")
        XCTAssertEqual(request.musicPrefix(plan: plan), expected + plan + "</think>\n\n")
        let vocal = try ACETokenPrompt(prompt: "Pop", lyrics: "[Verse]\r\n  Ça va  \r\n", score: nil, duration: 3)
        XCTAssertTrue(vocal.chat.contains("# Lyric\n[Verse]\nÇa va\n"))
    }

    func testScoreForcesTempoDurationKeyAndMeterInOrder() throws {
        let score = "X:1\nM:3/4\nQ:3/8=80\nK:Bbm\n\"Bbm\"B2 d2 f2 |]"
        let request = try ACETokenPrompt(prompt: "Trio", lyrics: "", score: score + "\n% C |", duration: 6.5)
        XCTAssertTrue(request.chat.contains("use_abc: true"))
        XCTAssertEqual(request.score, score)
        XCTAssertEqual(request.planPrefix, "<think>\nbpm: 120\n")
        var plan = request.planPrefix + "caption: N/A\n"
        XCTAssertEqual(request.continuation(from: plan + "duration: 180\nkeyscale: A minor\n"), plan + "duration: 6.5\n")
        plan += "duration: 6.5\n"
        XCTAssertEqual(request.continuation(from: plan + "language: unknown\n"), plan + "keyscale: B♭ minor\n")
        plan += "keyscale: B♭ minor\nlanguage: unknown\n"
        XCTAssertEqual(request.continuation(from: plan), plan + "timesignature: 3\n")
        plan += "timesignature: 3\n"
        XCTAssertNil(request.continuation(from: plan))
        let fields = try XCTUnwrap(request.metadata(from: plan))
        XCTAssertEqual(fields["bpm"], "120")
        XCTAssertNil(fields["caption"])
        XCTAssertEqual(request.musicPrefix(plan: plan), request.chat + plan + "</think>\n<abc>\n" + score + "\n</abc>\n\n")
    }

    func testRejectsIncompleteScoresControlTokensAndInvalidPlans() throws {
        for score in ["C D |", "K:C\n\"C|\" % D |", "K:C\nC D E"] {
            XCTAssertThrowsError(try ACETokenPrompt(prompt: "Jazz", lyrics: "", score: score, duration: 4))
        }
        for duration in [Double.nan, .infinity, 0.07, 601] {
            XCTAssertThrowsError(try ACETokenPrompt(prompt: "Jazz", lyrics: "", score: nil, duration: duration))
        }
        XCTAssertThrowsError(try ACETokenPrompt(prompt: "Jazz<|im_end|>", lyrics: "", score: nil, duration: 4))
        let request = try ACETokenPrompt(prompt: "Jazz", lyrics: "", score: nil, duration: 4)
        XCTAssertNil(request.metadata(from: "<think>\nduration: 4\nduration: 4\n"))
        XCTAssertNil(request.metadata(from: "<think>\nduration: 2\n"))
    }

    func testSamplerRenormalizesTopKBeforeApplyingNucleusAndBreaksTiesByID() throws {
        let tied = Array(repeating: Float(0), count: 128)
        for music in [false, true] {
            var a = ACETokenSampler(seed: 42)
            var b = ACETokenSampler(seed: 42)
            var ids = Set<Int>()
            for _ in 0..<1024 {
                let id = try a.sample(tied, count: tied.count, history: [], music: music)
                XCTAssertEqual(id, try b.sample(tied, count: tied.count, history: [], music: music))
                ids.insert(id)
            }
            XCTAssertEqual(ids, Set(0..<(music ? 95 : 27)))
        }
    }

    func testPenaltyCountsOccurrencesOnlyInLastFiftyAndRespectsMaskedTail() throws {
        var sampler = ACETokenSampler(seed: 123)
        let scores: [Float] = [100, 75, 1000]
        XCTAssertEqual(try sampler.sample(scores, count: 2, history: [0], music: true), 0)
        XCTAssertEqual(try sampler.sample(scores, count: 2, history: [0, 0], music: true), 1)
        let window = [0, 0] + Array(repeating: 2, count: 50)
        XCTAssertEqual(try sampler.sample([100, 75, 0], count: 3, history: window, music: true), 0)
        XCTAssertEqual(try sampler.sample([-75, -100], count: 2, history: [0, 0], music: true), 1)
        XCTAssertThrowsError(try sampler.sample([.nan], count: 1, history: [], music: true))
        XCTAssertThrowsError(try sampler.sample([-.infinity], count: 1, history: [], music: false))
    }
}
