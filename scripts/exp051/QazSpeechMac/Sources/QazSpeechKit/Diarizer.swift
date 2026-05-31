import Foundation
import Accelerate

public protocol Diarizer: Sendable {
    func diarize(samples: [Float], sampleRate: Int) async throws -> [Turn]
}

/// Pure-native baseline diarizer: energy VAD splits speech into segments, then a
/// cheap per-segment feature vector (RMS / ZCR statistics) is greedily clustered
/// into speakers by cosine distance. No third-party deps, no model download.
///
/// This is a BASELINE — it finds turn boundaries well but speaker attribution is
/// coarse. The accuracy path is a CoreML-exported pyannote segmentation+embedding
/// model (see convert_pyannote_to_coreml.py); swap it behind this same protocol.
public struct EnergyVADDiarizer: Diarizer {
    public var frame = 320          // 20 ms @ 16 kHz
    public var hop = 160            // 10 ms
    public var energyK: Float = 1.6 // speech threshold = energyK * median frame RMS
    public var minTurn = 0.40       // drop turns shorter than this (s)
    public var mergeGap = 0.30      // merge same-speech gaps under this (s)
    public var newSpeakerDist: Float = 0.35  // cosine distance above which a segment starts a new speaker

    public init() {}

    public func diarize(samples: [Float], sampleRate: Int) async throws -> [Turn] {
        let sr = Float(sampleRate)
        // 1) per-frame RMS + ZCR
        var rms: [Float] = [], zcr: [Float] = []
        var i = 0
        while i + frame <= samples.count {
            let win = Array(samples[i..<i+frame])
            var ms: Float = 0
            vDSP_measqv(win, 1, &ms, vDSP_Length(frame))
            rms.append(sqrt(ms))
            var z = 0
            for k in 1..<win.count where (win[k] >= 0) != (win[k-1] >= 0) { z += 1 }
            zcr.append(Float(z) / Float(frame))
            i += hop
        }
        guard !rms.isEmpty else { return [] }

        // 2) VAD threshold from median RMS
        let med = rms.sorted()[rms.count / 2]
        let thr = max(1e-4, energyK * med)
        let speech = rms.map { $0 > thr }

        // 3) contiguous speech -> segments (frame indices)
        var segs: [(Int, Int)] = []
        var s = -1
        for (idx, v) in speech.enumerated() {
            if v && s < 0 { s = idx }
            if !v && s >= 0 { segs.append((s, idx)); s = -1 }
        }
        if s >= 0 { segs.append((s, speech.count)) }

        func tSec(_ frameIdx: Int) -> Double { Double(frameIdx) * Double(hop) / Double(sr) }

        // 4) merge tiny gaps, drop tiny turns
        var merged: [(Int, Int)] = []
        for seg in segs {
            if let last = merged.last, tSec(seg.0) - tSec(last.1) < mergeGap {
                merged[merged.count - 1].1 = seg.1
            } else {
                merged.append(seg)
            }
        }
        merged = merged.filter { tSec($0.1) - tSec($0.0) >= minTurn }

        // 5) cheap speaker clustering on [meanRMS, meanZCR, stdRMS]
        func feat(_ seg: (Int, Int)) -> [Float] {
            let r = Array(rms[seg.0..<seg.1]), z = Array(zcr[seg.0..<seg.1])
            let mr = r.reduce(0, +) / Float(r.count)
            let mz = z.reduce(0, +) / Float(z.count)
            let sd = sqrt(r.map { ($0 - mr) * ($0 - mr) }.reduce(0, +) / Float(r.count))
            return normalize([mr, mz, sd])
        }
        func normalize(_ v: [Float]) -> [Float] {
            let n = sqrt(v.map { $0 * $0 }.reduce(0, +)); return n > 0 ? v.map { $0 / n } : v
        }
        func cosDist(_ a: [Float], _ b: [Float]) -> Float {
            1 - zip(a, b).map(*).reduce(0, +)
        }

        var centroids: [[Float]] = []
        var turns: [Turn] = []
        for seg in merged {
            let f = feat(seg)
            var best = -1; var bestD = Float.greatestFiniteMagnitude
            for (idx, c) in centroids.enumerated() {
                let d = cosDist(f, c); if d < bestD { bestD = d; best = idx }
            }
            let spk: Int
            if best < 0 || bestD > newSpeakerDist {
                centroids.append(f); spk = centroids.count - 1
            } else {
                spk = best
                centroids[best] = normalize(zip(centroids[best], f).map { ($0 + $1) / 2 })
            }
            turns.append(Turn(start: tSec(seg.0), end: tSec(seg.1),
                              speaker: String(format: "SPEAKER_%02d", spk)))
        }
        return turns
    }
}
