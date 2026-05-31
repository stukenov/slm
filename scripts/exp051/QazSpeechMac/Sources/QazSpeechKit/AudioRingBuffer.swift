import Foundation
import Accelerate

/// Thread-safe mono Float audio buffer. Keeps the last `capacity` samples; exposes
/// tail windows (for the rolling ASR window + meter) and global-index slices
/// (so the transcriber can address audio by absolute position). A serial queue
/// guards all access — the AVAudioEngine tap thread writes, the UI/ASR read.
public final class AudioRingBuffer {
    private var storage: [Float]
    private let capacity: Int
    private var head = 0                 // next write position (mod capacity)
    private var filled = false
    public private(set) var totalAppended = 0
    private let q = DispatchQueue(label: "qaz.ringbuffer")

    public init(capacity: Int) {
        self.capacity = capacity
        self.storage = [Float](repeating: 0, count: capacity)
    }

    public func append(_ samples: [Float]) {
        q.sync {
            for s in samples {
                storage[head] = s
                head = (head + 1) % capacity
                if head == 0 { filled = true }
            }
            totalAppended += samples.count
        }
    }

    /// Absolute global index of the oldest sample still in the buffer.
    private var oldestGlobalIndex: Int { filled ? totalAppended - capacity : 0 }

    /// Samples in global-index range [from, to) (clamped to what's retained).
    public func samples(from: Int, to: Int) -> [Float] {
        q.sync {
            let lo = max(from, oldestGlobalIndex), hi = min(to, totalAppended)
            guard hi > lo else { return [] }
            var out = [Float](); out.reserveCapacity(hi - lo)
            for g in lo..<hi {
                let pos = (head - (totalAppended - g) + capacity * 2) % capacity
                out.append(storage[pos])
            }
            return out
        }
    }

    public func lastSamples(seconds: Double, sampleRate: Int) -> [Float] {
        let n = Int(seconds * Double(sampleRate))
        return samples(from: max(0, totalAppended - n), to: totalAppended)
    }

    public func rms(lastSamples n: Int) -> Float {
        let s = samples(from: max(0, totalAppended - n), to: totalAppended)
        guard !s.isEmpty else { return 0 }
        var ms: Float = 0
        vDSP_measqv(s, 1, &ms, vDSP_Length(s.count))
        return sqrt(ms)
    }
}
