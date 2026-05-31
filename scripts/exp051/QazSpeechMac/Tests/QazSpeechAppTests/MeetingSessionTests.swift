import XCTest
@testable import QazSpeech
@testable import QazSpeechKit

// MARK: - MeetingSession state/guard tests
//
// MeetingSession owns the live engine + the real documents the UI renders. Its file/
// codex/mic methods aren't unit-testable in SwiftPM (NSOpenPanel, mic permission, the
// codex CLI), so these tests cover the *pure* state and the empty-transcript guards —
// the parts that decide whether the default UI shows real (empty) content vs. ever runs
// codex. No codex is ever spawned because every path here keeps the transcript empty.

@MainActor
final class MeetingSessionTests: XCTestCase {

    /// A fresh session starts empty, and generateProtocol() is a guarded no-op on an
    /// empty transcript: the protocol stays empty and protocolBusy never flips true.
    func testImportThenGenerateGuardsEmpty() async {
        let s = MeetingSession()
        XCTAssertTrue(s.proto.isEmpty, "fresh session has an empty protocol")
        XCTAssertEqual(s.transcriptText, "", "fresh session has no transcript")
        XCTAssertFalse(s.protocolBusy)
        XCTAssertNil(s.recorder, "no recorder before recording starts")

        await s.generateProtocol()   // must return early on the empty-transcript guard

        XCTAssertTrue(s.proto.isEmpty, "empty-transcript guard leaves the protocol empty")
        XCTAssertFalse(s.protocolBusy, "guard prevents work: protocolBusy stays false")
    }

    /// Feeding a transcript directly makes it non-empty (the guard would now allow
    /// generation). We do NOT call generateProtocol() here — that would shell out to codex.
    func testSetTranscriptEnablesProtocol() {
        let s = MeetingSession()
        XCTAssertTrue(s.transcriptText.isEmpty, "precondition: empty")
        s.transcriptText = "[00:00:00,000] SPEAKER_00: тест"
        XCTAssertFalse(s.transcriptText.isEmpty, "transcript is now non-empty")
        XCTAssertTrue(s.proto.isEmpty, "setting a transcript does not by itself produce a protocol")
    }

    /// summarize() guards out on an empty transcript: no codex, busy stays false, and the
    /// status explains a transcript is needed.
    func testSummarizeGuardsEmptyTranscript() async {
        let s = MeetingSession()
        XCTAssertTrue(s.transcriptText.isEmpty)
        XCTAssertFalse(s.summaryBusy)

        await s.summarize()

        XCTAssertFalse(s.summaryBusy, "empty-transcript guard prevents work: summaryBusy stays false")
        XCTAssertTrue(s.summaryText.isEmpty, "no summary is produced")
        XCTAssertEqual(s.status, "Сначала нужен транскрипт (запись или импорт файла).",
                       "the guard surfaces the 'need a transcript' status")
    }

    /// The view's transcript accessor returns nil (⇒ render finalized/empty text) when
    /// there is no live recorder.
    func testLiveTranscriptOrFinalNilWithoutRecorder() {
        let s = MeetingSession()
        XCTAssertNil(s.liveTranscriptOrFinal, "no live transcript without a recording recorder")
    }

    /// meetingType mirrors the protocol's detected type (nil until extraction runs).
    func testMeetingTypeMirrorsProtocol() {
        let s = MeetingSession()
        XCTAssertNil(s.meetingType, "no meeting type before extraction")
        s.proto = ProtocolDoc(meetingType: "Встреча")
        XCTAssertEqual(s.meetingType, "Встреча", "meetingType reflects the protocol")
    }
}
