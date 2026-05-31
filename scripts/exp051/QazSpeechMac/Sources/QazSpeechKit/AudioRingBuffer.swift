import Foundation
import Accelerate

/// Thread-safe mono Float audio buffer. Keeps the last `capacity` samples; exposes
/// tail windows (for the rolling ASR window + meter) and global-index slices
/// (so the transcriber can address audio by absolute position). A serial queue
/// guards all access — the AVAudioEngine tap thread writes, the UI/ASR read.
///
/// `@unchecked Sendable`: all mutable state (`storage`, `head`, `filled`,
/// `_totalAppended`) is accessed exclusively inside the serial dispatch queue
/// `q`, so the type is safe to share across concurrency domains even though the
/// compiler cannot verify the queue-based synchronization on its own.
public final class AudioRingBuffer: @unchecked Sendable {
    private var storage: [Float]
    private let capacity: Int
    private var head = 0                 // next write position (mod capacity)
    private var filled = false
    private var _totalAppended = 0
    private let q = DispatchQueue(label: "qaz.ringbuffer")

    /// Total samples ever appended. Synchronized read — guarded by the serial queue.
    public var totalAppended: Int { q.sync { _totalAppended } }

    public init(capacity: Int) {
        precondition(capacity > 0, "AudioRingBuffer capacity must be > 0")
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
            _totalAppended += samples.count
        }
    }

    /// Absolute global index of the oldest sample still in the buffer.
    /// Must be called from within `q.sync`.
    private var oldestGlobalIndex: Int { filled ? _totalAppended - capacity : 0 }

    /// Samples in global-index range [from, to) (clamped to what's retained).
    public func samples(from: Int, to: Int) -> [Float] {
        q.sync {
            let lo = max(from, oldestGlobalIndex), hi = min(to, _totalAppended)
            guard hi > lo else { return [] }
            var out = [Float](); out.reserveCapacity(hi - lo)
            for g in lo..<hi {
                // + capacity * 2 keeps the operand non-negative before %, avoiding
                // Swift's truncated-toward-zero modulo on a negative dividend.
                let pos = (head - (_totalAppended - g) + capacity * 2) % capacity
                out.append(storage[pos])
            }
            return out
        }
    }

    public func lastSamples(seconds: Double, sampleRate: Int) -> [Float] {
        let n = Int(seconds * Double(sampleRate))
        let total = totalAppended   // synchronized snapshot; samples() re-clamps inside its own q.sync
        return samples(from: max(0, total - n), to: total)
    }

    public func rms(lastSamples n: Int) -> Float {
        let total = totalAppended   // synchronized snapshot; samples() re-clamps inside its own q.sync
        let s = samples(from: max(0, total - n), to: total)
        guard !s.isEmpty else { return 0 }
        var ms: Float = 0
        vDSP_measqv(s, 1, &ms, vDSP_Length(s.count))
        return sqrt(ms)
    }
}
