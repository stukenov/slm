import Foundation
import AVFoundation

public enum MicPermission { case granted, denied, undetermined }

/// Captures the default input device via AVAudioEngine, converts every tap buffer
/// to 16 kHz mono Float, and appends into the supplied AudioRingBuffer.
public final class LiveRecorder {
    private let engine = AVAudioEngine()
    private var converter: AVAudioConverter?
    private let out = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                    sampleRate: 16000, channels: 1, interleaved: false)!
    public let buffer: AudioRingBuffer

    public init(bufferSeconds: Int = 4 * 60 * 60) {           // up to 4h
        buffer = AudioRingBuffer(capacity: 16000 * bufferSeconds)
    }

    public static func permission() -> MicPermission {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: return .granted
        case .denied, .restricted: return .denied
        default: return .undetermined
        }
    }
    public static func requestPermission() async -> Bool {
        await AVCaptureDevice.requestAccess(for: .audio)
    }

    static func downmixToMono(_ interleaved: [Float], channels: Int) -> [Float] {
        guard channels > 1 else { return interleaved }
        var mono = [Float](repeating: 0, count: interleaved.count / channels)
        for i in mono.indices {
            var sum: Float = 0
            for c in 0..<channels { sum += interleaved[i * channels + c] }
            mono[i] = sum / Float(channels)
        }
        return mono
    }

    public func start() throws {
        let input = engine.inputNode
        let inFormat = input.outputFormat(forBus: 0)
        converter = AVAudioConverter(from: inFormat, to: out)
        input.installTap(onBus: 0, bufferSize: 4096, format: inFormat) { [weak self] buf, _ in
            self?.ingest(buf)
        }
        try engine.start()
    }

    public func stop() { engine.inputNode.removeTap(onBus: 0); engine.stop() }

    private func ingest(_ inBuf: AVAudioPCMBuffer) {
        guard let converter else { return }
        let ratio = 16000.0 / inBuf.format.sampleRate
        let cap = AVAudioFrameCount(Double(inBuf.frameLength) * ratio) + 256
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: out, frameCapacity: cap) else { return }
        var err: NSError?
        var fed = false
        converter.convert(to: outBuf, error: &err) { _, status in
            if fed { status.pointee = .noDataNow; return nil }
            fed = true; status.pointee = .haveData; return inBuf
        }
        let n = Int(outBuf.frameLength)
        guard n > 0, let ch = outBuf.floatChannelData?[0] else { return }
        buffer.append(Array(UnsafeBufferPointer(start: ch, count: n)))
    }
}
