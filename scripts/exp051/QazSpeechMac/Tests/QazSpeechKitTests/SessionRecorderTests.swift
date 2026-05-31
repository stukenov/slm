import XCTest
@testable import QazSpeechKit

@MainActor
final class SessionRecorderTests: XCTestCase {
    func testTickProducesInterimThenSeal() async {
        let rec = SessionRecorder(asr: StubASR(), useLiveMic: false)
        rec.buffer.append([Float](repeating: 0.3, count: 16000 * 3))
        await rec.debugTick(trailingSilence: false)
        XCTAssertFalse(rec.transcript.interim.isEmpty)
        rec.buffer.append([Float](repeating: 0.0, count: 16000))   // silence tail
        await rec.debugTick(trailingSilence: true)
        XCTAssertEqual(rec.transcript.settled.count, 1)
    }

    func testFinalizeRelabelsWithDiarizer() async {
        let rec = SessionRecorder(asr: StubASR(), diarizer: FixedDiarizer(), useLiveMic: false)
        rec.buffer.append([Float](repeating: 0.3, count: 16000 * 2))
        await rec.debugTick(trailingSilence: true)
        await rec.finalize()
        XCTAssertTrue(rec.transcript.settled.allSatisfy { $0.voice.hasPrefix("SPEAKER_") })
        XCTAssertEqual(rec.phase, .finalized)
    }
}

/// Diarizer stub: one speaker spanning everything.
struct FixedDiarizer: Diarizer {
    func diarize(samples: [Float], sampleRate: Int) async throws -> [Turn] {
        [Turn(start: 0, end: Double(samples.count)/Double(sampleRate), speaker: "SPEAKER_00")]
    }
}
