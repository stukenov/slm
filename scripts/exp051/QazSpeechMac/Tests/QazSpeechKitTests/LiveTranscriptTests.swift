import XCTest
@testable import QazSpeechKit

final class LiveTranscriptTests: XCTestCase {
    func testSealMovesInterimToSettled() {
        var t = LiveTranscript()
        t.setInterim("асхат сметаны", startSec: 10, endSec: 13, voice: "A")
        XCTAssertEqual(t.settled.count, 0)
        t.sealInterim()
        XCTAssertEqual(t.settled.count, 1)
        XCTAssertEqual(t.settled[0].text, "асхат сметаны")
        XCTAssertEqual(t.interim, "")
    }

    func testSealIgnoresEmptyInterim() {
        var t = LiveTranscript()
        t.sealInterim()
        XCTAssertEqual(t.settled.count, 0)
    }

    func testVoiceChangeMarksDivider() {
        var t = LiveTranscript()
        t.setInterim("a", startSec: 0, endSec: 1, voice: "A"); t.sealInterim()
        t.setInterim("b", startSec: 1, endSec: 2, voice: "B"); t.sealInterim()
        XCTAssertTrue(t.settled[1].voiceChanged)
        XCTAssertFalse(t.settled[0].voiceChanged)
    }

    func testRelabelVoicesCollapsesDividerForSameFinal() {
        var t = LiveTranscript()
        t.setInterim("a", startSec: 0, endSec: 1, voice: "A"); t.sealInterim()
        t.setInterim("b", startSec: 1, endSec: 2, voice: "B"); t.sealInterim()
        t.setInterim("c", startSec: 2, endSec: 3, voice: "C"); t.sealInterim()
        // A and B are the same person → SPEAKER_01; C → SPEAKER_02
        t.relabelVoices(["A": "SPEAKER_01", "B": "SPEAKER_01", "C": "SPEAKER_02"])
        XCTAssertEqual(t.settled.map(\.voice), ["SPEAKER_01", "SPEAKER_01", "SPEAKER_02"])
        XCTAssertFalse(t.settled[0].voiceChanged)   // first line never "changed"
        XCTAssertFalse(t.settled[1].voiceChanged)   // same final as prev → divider collapsed
        XCTAssertTrue(t.settled[2].voiceChanged)    // distinct final → divider kept
    }

    func testPlainTextRender() {
        var t = LiveTranscript()
        t.setInterim("сәлем", startSec: 0, endSec: 1, voice: "A"); t.sealInterim()
        XCTAssertEqual(t.plainText(), "[00:00:00,000] A: сәлем\n")
    }
}
