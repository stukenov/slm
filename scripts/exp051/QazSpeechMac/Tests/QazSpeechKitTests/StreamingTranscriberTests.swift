import XCTest
@testable import QazSpeechKit

/// Deterministic stub: returns text proportional to sample count so we can assert
/// chunk windows without a CoreML model.
final class StubASR: ASREngine {
    func transcribe(_ samples: [Float]) async throws -> String {
        return samples.isEmpty ? "" : "w\(samples.count / 16000)"   // "wN" = N seconds
    }
}

final class StreamingTranscriberTests: XCTestCase {
    func testInterimUpdatesWithoutSealingUnderThresholds() async {
        let st = StreamingTranscriber(asr: StubASR(), sampleRate: 16000, maxChunkSec: 20, silenceSealSec: 0.8)
        let buf = AudioRingBuffer(capacity: 16000 * 60)
        buf.append([Float](repeating: 0.3, count: 16000 * 5))      // 5s of voice
        var tr = LiveTranscript()
        tr = await st.tick(buffer: buf, transcript: tr, hasTrailingSilence: false)
        XCTAssertEqual(tr.interim, "w5")        // decoded 5s
        XCTAssertEqual(tr.settled.count, 0)     // not sealed yet
    }

    func testSealsOnSilence() async {
        let st = StreamingTranscriber(asr: StubASR(), sampleRate: 16000, maxChunkSec: 20, silenceSealSec: 0.8)
        let buf = AudioRingBuffer(capacity: 16000 * 60)
        buf.append([Float](repeating: 0.3, count: 16000 * 4))
        var tr = LiveTranscript()
        tr = await st.tick(buffer: buf, transcript: tr, hasTrailingSilence: true)   // silence → seal
        XCTAssertEqual(tr.settled.count, 1)
        XCTAssertEqual(tr.settled[0].text, "w4")
        XCTAssertEqual(tr.interim, "")
    }

    func testSealsOnMaxChunk() async {
        let st = StreamingTranscriber(asr: StubASR(), sampleRate: 16000, maxChunkSec: 20, silenceSealSec: 0.8)
        let buf = AudioRingBuffer(capacity: 16000 * 60)
        buf.append([Float](repeating: 0.3, count: 16000 * 21))    // 21s > 20s max
        var tr = LiveTranscript()
        tr = await st.tick(buffer: buf, transcript: tr, hasTrailingSilence: false)
        XCTAssertEqual(tr.settled.count, 1)                        // sealed by length
    }
}
