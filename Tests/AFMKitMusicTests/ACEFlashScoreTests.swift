import XCTest
import AFMKitMusic

final class ACEFlashScoreTests: XCTestCase {
    func testInstrumentalRenamesOnlyVocalIdentifiersAndKeepsTheMelody() {
        let score = """
        X:1
        M:4/4
        Q:1/4=110
        K:C
        V:Ins2 name="Guitar"
        V:Vocal name="Lead Voice" snm="V."
        [V:Vocal]CDEF| [V:Ins2]GABc| % [V:Vocal] sample
        w: Keep this line out
        W: and this one
        """
        let copy = ACEFlashScore.instrumental(score)
        XCTAssertTrue(copy.contains("V:Ins3 name=\"Ins3 Melody\" snm=\"Ins3.\""))
        XCTAssertTrue(copy.contains("[V:Ins3]CDEF| [V:Ins2]GABc| % [V:Vocal] sample"))
        XCTAssertTrue(copy.contains("V:Ins2 name=\"Guitar\""))
        XCTAssertFalse(copy.contains("this line"))
        XCTAssertFalse(copy.contains("and this one"))
        XCTAssertEqual(ACEFlashScore.instrumental(copy), copy)
        XCTAssertEqual(ACEFlashScore.instrumental("K:C\nCDEF|\nw: hello"), "K:C\nCDEF|")
    }

    func testPastedSpacingAndCompoundBeats() throws {
        let score = "Q:3/8=76\nK:C\n\u{00a0}V:Voice\n[V:Voice]AB[Q:1/4=80]CD|\n\u{00a0}w: old\n\u{202f}W: words"
        let instrumental = ACEFlashScore.instrumental(score)
        XCTAssertFalse(instrumental.contains("old"))
        XCTAssertFalse(instrumental.contains("words"))
        XCTAssertFalse(instrumental.contains("Voice"))
        let revised = try XCTUnwrap(ACEFlashScore.withTempo(124, in: instrumental))
        XCTAssertTrue(revised.hasPrefix("Q:1/4=124\n"))
        XCTAssertTrue(revised.contains("[Q:1/4=87]"))
        XCTAssertEqual(ACEFlashScore.withTempo(124, in: revised), revised)
    }

    func testExplicitInstrumentNameWinsOverInlineRole() {
        for (id, label) in [("Lead", "Lead Guitar"), ("Alto", "Alto Sax"), ("Tenor", "Tenor Sax")] {
            let score = "V:\(id) name=\"\(label)\"\nK:C\n[V:\(id)]CDEF|"
            XCTAssertEqual(ACEFlashScore.instrumental(score), score)
        }
    }

    func testDirectivesAndLyricContinuationsFollowTheVoice() {
        let abc = """
        %%score (Soprano Alto) Ins2 % Soprano
        %%staves (Soprano Alto) Ins2
        T: Name
        +: Extended
        K:C
        V:Soprano
        V:Alto
        V:Ins2 name="Alto Sax"
        [V:Soprano]AB| [V:Alto]CD|
        w: Here
        +: are
        +: lyrics
        """
        let score = ACEFlashScore.instrumental(abc)
        XCTAssertTrue(score.contains("%%score (Ins3 Ins4) Ins2 % Soprano"))
        XCTAssertTrue(score.contains("%%staves (Ins3 Ins4) Ins2"))
        XCTAssertTrue(score.contains("[V:Ins3]AB| [V:Ins4]CD|"))
        XCTAssertTrue(score.contains("Ins2 name=\"Alto Sax\""))
        XCTAssertTrue(score.contains("+: Extended"))
        XCTAssertFalse(score.contains("+: lyrics"))
    }

    func testNumericTempoWithUnitsCommentsAndInlineOnly() {
        let copy = ACEFlashScore.withTempo(120, in: "L:1/8\nQ:200 % baseline\nK:C\nC[Q:160]D|")
        XCTAssertEqual(copy, "L:1/8\nQ:1/4=120 \n% baseline\nK:C\nC[Q:192]D|")
        XCTAssertEqual(ACEFlashScore.withTempo(120, in: "K:C\n[Q:1/4=80]C[Q:1/4=60]D|"),
                       "Q:1/4=120\nK:C\n[Q:1/4=120]C[Q:1/4=90]D|")
        XCTAssertEqual(ACEFlashScore.withTempo(120, in: "Q:\u{a0}1/4=100\nK:C\nA[Q:1/4=\u{202f}80]B|"),
                       "Q:1/4=120\nK:C\nA[Q:1/4=96]B|")
        XCTAssertEqual(ACEFlashScore.withTempo(120, in: "M:2/4\nQ:400\nK:C\nA[Q:1/4=80]B|"),
                       "M:2/4\nQ:1/4=120\nK:C\nA[Q:1/4=96]B|")
    }

    func testDescriptionTempoScalesScoreAndPreservesComments() {
        let abc = "M:4/4\nQ:1/8=200\nK:C\nAB[Q:1/4=80]CD| % [Q:50]\nw: Keep words"
        XCTAssertEqual(ACEFlashScore.withTempo(125, in: abc),
                       "M:4/4\nQ:1/8=250\nK:C\nAB[Q:1/4=100]CD| % [Q:50]\nw: Keep words")
        XCTAssertEqual(ACEFlashScore.withTempo(90, in: "K:C\nCDEF|"), "Q:1/4=90\nK:C\nCDEF|")
        XCTAssertNil(ACEFlashScore.withTempo(95, in: "Q:1/0=90\nK:C\nCD|"))
        XCTAssertNil(ACEFlashScore.withTempo(124, in: "Q:1/4=90\nQ:1/4=120\nK:C\nCD|"))
        XCTAssertNil(ACEFlashScore.withTempo(400, in: abc))
    }
}
