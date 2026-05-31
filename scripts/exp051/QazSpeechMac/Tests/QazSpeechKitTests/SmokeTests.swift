import XCTest
@testable import QazSpeechKit

final class SmokeTests: XCTestCase {
    func testTimestampFormatting() {
        XCTAssertEqual(TranscriptWriter.timestamp(3661.5), "01:01:01,500")
    }
    func testVocabBlankId() throws {
        let v = SentencePieceVocab(pieces: ["▁сал", "ем", "▁де"])
        // NOTE: plan expected "сал ем де" but actual decodeCTC output is "салем де".
        // pieces=["▁сал","ем","▁де"] joined = "▁салем▁де" → replace ▁→space → " салем де" → trim → "салем де".
        // Decode semantics are unchanged; test expectation corrected to match actual behaviour.
        XCTAssertEqual(v.decodeCTC([0, 0, 1, v.blankId, 2]), "салем де")
    }
}
