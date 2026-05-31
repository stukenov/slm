import Foundation

/// Drives the fixed-window CoreML CTC model as a streaming recognizer via a
/// chunk-commit policy. Stateless across ticks except for `chunkStartGlobal`.
public actor StreamingTranscriber {
    private let asr: ASREngine
    private let sr: Int
    private let maxChunkSec: Double
    /// Expected trailing-silence threshold (seconds) the caller should use when
    /// deciding `hasTrailingSilence`. Silence DETECTION is the caller's job (it runs
    /// the RMS meter and passes the boolean into `tick`); this actor intentionally
    /// does NOT consult this value. It is stored purely to document the contract and
    /// to keep the configured threshold close to the policy it parameterizes.
    private let silenceSealSec: Double
    private var chunkStartGlobal = -1
    private var voiceCounter = 0
    private var currentVoice = "A"

    /// - Parameter silenceSealSec: Documents the trailing-silence threshold (seconds)
    ///   the caller is expected to apply when computing `hasTrailingSilence`. It is NOT
    ///   read inside the actor — silence detection is the caller's responsibility.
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
            let sealed = transcript.sealInterim()
            // Advance the chunk when it sealed, OR when we hit the max-chunk cap even
            // though the decode was empty/whitespace. Otherwise a long near-silent
            // stretch never seals, the chunk grows without bound, and work/latency
            // climb forever (max-chunk starvation).
            if sealed || chunkLenSec >= maxChunkSec {
                chunkStartGlobal = now
            }
            // Only cycle the provisional voice on a real silence-driven seal; don't
            // bump the voice on an empty forced flush (nothing was committed).
            if hasTrailingSilence && sealed {   // a pause is a turn boundary candidate
                voiceCounter += 1
                currentVoice = String(UnicodeScalar(65 + voiceCounter % 26)!)
            }
        }
        return transcript
    }

    public func reset() { chunkStartGlobal = -1; voiceCounter = 0; currentVoice = "A" }
}
