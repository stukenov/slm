import Foundation

/// Drives the fixed-window CoreML CTC model as a streaming recognizer via a
/// chunk-commit policy. Stateless across ticks except for `chunkStartGlobal`.
public actor StreamingTranscriber {
    private let asr: ASREngine
    private let sr: Int
    private let maxChunkSec: Double
    private let silenceSealSec: Double
    private var chunkStartGlobal = -1
    private var voiceCounter = 0
    private var currentVoice = "A"

    public init(asr: ASREngine, sampleRate: Int = 16000,
                maxChunkSec: Double = 20, silenceSealSec: Double = 0.8) {
        self.asr = asr; self.sr = sampleRate
        self.maxChunkSec = maxChunkSec; self.silenceSealSec = silenceSealSec
    }

    /// One streaming step. Re-decodes the current chunk into the returned transcript's
    /// `interim`; seals it when length or trailing silence crosses thresholds.
    /// `hasTrailingSilence` is supplied by the caller from the RMS meter.
    public func tick(buffer: AudioRingBuffer, transcript: LiveTranscript,
                     hasTrailingSilence: Bool) async -> LiveTranscript {
        var transcript = transcript
        let now = buffer.totalAppended
        // On the very first tick start the chunk at the beginning of the recording
        // (global index 0), not `now - 1` — otherwise the first chunk would be a
        // single sample and never decode.
        if chunkStartGlobal < 0 { chunkStartGlobal = 0 }
        let chunkLenSec = Double(now - chunkStartGlobal) / Double(sr)
        guard chunkLenSec > 0.2 else { return transcript }

        // window is the chunk, capped to the model's 30s field of view
        let windowStart = max(chunkStartGlobal, now - 30 * sr)
        let samples = buffer.samples(from: windowStart, to: now)
        let text = (try? await asr.transcribe(samples)) ?? ""

        let startSec = Double(chunkStartGlobal) / Double(sr)
        let endSec = Double(now) / Double(sr)
        transcript.setInterim(text, startSec: startSec, endSec: endSec, voice: currentVoice)

        if hasTrailingSilence || chunkLenSec >= maxChunkSec {
            if transcript.sealInterim() {
                chunkStartGlobal = now
                if hasTrailingSilence {     // a pause is a turn boundary candidate
                    voiceCounter += 1
                    currentVoice = String(UnicodeScalar(65 + voiceCounter % 26)!)
                }
            }
        }
        return transcript
    }

    public func reset() { chunkStartGlobal = -1; voiceCounter = 0; currentVoice = "A" }
}
