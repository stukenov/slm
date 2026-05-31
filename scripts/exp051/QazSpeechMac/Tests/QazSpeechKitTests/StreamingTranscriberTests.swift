import XCTest
@testable import QazSpeechKit

/// Deterministic stub: returns text proportional to sample count so we can assert
/// chunk windows without a CoreML model.
final class StubASR: ASREngine {
    func transcribe(_ samples: [Float]) async throws -> String {
        return samples.isEmpty ? "" : "w\(samples.count / 16000)"   // "wN" = N seconds
    }
}

/// Always returns "" — models an empty/whitespace decode (e.g. a near-silent chunk).
final class EmptyASR: ASREngine {
    func transcribe(_ samples: [Float]) async throws -> String { "" }
}

/// Returns "" for windows >= `silentAboveSec` (models a long near-silent stretch that
/// never decodes), and `wN` (window seconds) for shorter windows. Lets a test observe
/// whether the chunk start advanced: a bounded window means the forced flush moved it.
final class SilentAboveASR: ASREngine {
    let silentAboveSec: Int
    init(silentAboveSec: Int) { self.silentAboveSec = silentAboveSec }
    func transcribe(_ samples: [Float]) async throws -> String {
        let sec = samples.count / 16000
        if samples.isEmpty || sec >= silentAboveSec { return "" }
        return "w\(sec)"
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

    func testSubThresholdChunkIsNoOp() async {
        let st = StreamingTranscriber(asr: StubASR(), sampleRate: 16000, maxChunkSec: 20, silenceSealSec: 0.8)
        let buf = AudioRingBuffer(capacity: 16000 * 60)
        buf.append([Float](repeating: 0.3, count: 1600))   // 0.1s < 0.2s guard
        var tr = LiveTranscript()
        tr = await st.tick(buffer: buf, transcript: tr, hasTrailingSilence: false)
        XCTAssertEqual(tr.interim, "")
        XCTAssertTrue(tr.settled.isEmpty)
    }

    /// Max-chunk starvation guard: when the decode is empty but the chunk hit the cap,
    /// the chunk must still advance so a long near-silent stretch can't grow forever.
    /// Observed indirectly: after the forced flush, a fresh short segment decodes to a
    /// bounded window ("w3") rather than the whole un-advanced span ("w24").
    func testMaxChunkForceFlushAdvancesOnEmptyDecode() async {
        let st = StreamingTranscriber(asr: SilentAboveASR(silentAboveSec: 21),
                                      sampleRate: 16000, maxChunkSec: 20, silenceSealSec: 0.8)
        let buf = AudioRingBuffer(capacity: 16000 * 60)
        buf.append([Float](repeating: 0.3, count: 16000 * 21))     // 21s > 20s cap, decodes ""
        var tr = LiveTranscript()
        tr = await st.tick(buffer: buf, transcript: tr, hasTrailingSilence: false)
        XCTAssertTrue(tr.settled.isEmpty)                           // empty decode => nothing sealed
        XCTAssertEqual(tr.interim, "")

        buf.append([Float](repeating: 0.3, count: 16000 * 3))      // +3s fresh segment (now 24s total)
        tr = await st.tick(buffer: buf, transcript: tr, hasTrailingSilence: false)
        XCTAssertEqual(tr.interim, "w3")                            // window is 3s => chunk start advanced to 21s
    }
}
