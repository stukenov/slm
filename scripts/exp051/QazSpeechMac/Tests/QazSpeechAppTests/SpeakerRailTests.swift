import XCTest
@testable import QazSpeech
@testable import QazSpeechKit

// MARK: - Speaker rail / voice-name overlay tests
//
// The speaker rail operates on the real session: it derives the distinct voice tags from
// the transcript and lets the user assign display names. Names are a *display overlay*
// (`speakerNames`) — the underlying transcript tags are never mutated. No mic / codex is
// touched here; every path drives a plain `transcriptText`.

@MainActor
final class SpeakerRailTests: XCTestCase {

    /// Renaming a tag changes its display name; other tags fall back to the raw tag.
    func testRenamePropagatesToDisplayName() {
        let s = MeetingSession()
        s.transcriptText = "[00:00:00,000] SPEAKER_00: привет\n[00:00:01,000] SPEAKER_01: сәлем"

        XCTAssertEqual(s.voices, ["SPEAKER_00", "SPEAKER_01"])

        s.rename("SPEAKER_00", to: "Динара")

        XCTAssertEqual(s.displayName(for: "SPEAKER_00"), "Динара")
        XCTAssertEqual(s.displayName(for: "SPEAKER_01"), "SPEAKER_01",
                       "untouched tags display the raw tag")
    }

    /// Renaming to a blank/whitespace string removes the mapping → fall back to the tag.
    func testRenameEmptyRemovesMapping() {
        let s = MeetingSession()
        s.transcriptText = "[00:00:00,000] SPEAKER_00: привет"

        s.rename("SPEAKER_00", to: "Динара")
        XCTAssertEqual(s.displayName(for: "SPEAKER_00"), "Динара")

        s.rename("SPEAKER_00", to: "  ")
        XCTAssertEqual(s.displayName(for: "SPEAKER_00"), "SPEAKER_00",
                       "a blank name clears the mapping")
        XCTAssertNil(s.speakerNames["SPEAKER_00"], "mapping is removed, not stored empty")
    }

    /// Voices are distinct and in first-appearance order, regardless of repeats.
    func testVoicesDistinctInOrder() {
        let s = MeetingSession()
        s.transcriptText = """
        [00:00:00,000] SPEAKER_01: бір
        [00:00:01,000] SPEAKER_00: два
        [00:00:02,000] SPEAKER_01: үш
        """

        XCTAssertEqual(s.voices, ["SPEAKER_01", "SPEAKER_00"])
    }

    /// An empty transcript yields no voices (rail shows its empty state).
    func testEmptyVoices() {
        let s = MeetingSession()
        XCTAssertTrue(s.voices.isEmpty)
    }
}
