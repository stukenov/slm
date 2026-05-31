import XCTest
import AVFoundation
@testable import QazSpeechKit

@MainActor
final class EngineIntegrationTests: XCTestCase {
    func testRealModelStreamingOnClip() async throws {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("QazSpeech/models")
        let model = base.appendingPathComponent("stt_kk_ru_fastconformer_ctc_e2e.mlpackage")
        let vocab = base.appendingPathComponent("vocab.txt")
        let clip = URL(fileURLWithPath: "/tmp/exp050_clip.wav")
        guard FileManager.default.fileExists(atPath: model.path),
              FileManager.default.fileExists(atPath: vocab.path),
              FileManager.default.fileExists(atPath: clip.path) else {
            throw XCTSkip("real model or clip not present")
        }
        let asr = try CoreMLFastConformerCTC(modelURL: model, vocabURL: vocab)
        let rec = SessionRecorder(asr: asr, useLiveMic: false)
        // feed the first ~60s of the clip in 4s increments, ticking like the live loop
        let samples = try AudioLoader.loadMono16k(url: clip)
        let sr = 16000, step = 4 * 16000, cap = min(samples.count, 60 * sr)
        var i = 0
        while i < cap {
            let end = min(i + step, cap)
            rec.buffer.append(Array(samples[i..<end]))
            await rec.debugTick(trailingSilence: false)
            i = end
        }
        await rec.finalize()
        let text = rec.transcript.plainText()
        // Expect real KK-RU transcription: non-trivial length + Cyrillic + final SPEAKER_ labels
        XCTAssertGreaterThan(text.count, 200, "expected substantial transcript, got: \(text)")
        XCTAssertTrue(text.contains(where: { ("а"..."я").contains($0) || ("А"..."Я").contains($0) }),
                      "expected Cyrillic content")
        XCTAssertTrue(rec.transcript.settled.allSatisfy { $0.voice.hasPrefix("SPEAKER_") })
        print("INTEGRATION TRANSCRIPT (first 400):\n", String(text.prefix(400)))
    }
}
