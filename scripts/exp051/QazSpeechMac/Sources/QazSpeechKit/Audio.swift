import Foundation
import AVFoundation

public enum AudioError: Error { case decodeFailed }

/// Decodes any audio file to 16 kHz mono Float32 — the input format every stage expects.
public enum AudioLoader {
    public static func loadMono16k(url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let src = file.processingFormat
        guard let out = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                      sampleRate: 16000, channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: src, to: out) else { throw AudioError.decodeFailed }

        guard let inBuf = AVAudioPCMBuffer(pcmFormat: src, frameCapacity: AVAudioFrameCount(file.length)) else {
            throw AudioError.decodeFailed
        }
        try file.read(into: inBuf)

        let cap = AVAudioFrameCount(Double(inBuf.frameLength) * 16000.0 / src.sampleRate) + 2048
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: out, frameCapacity: cap) else { throw AudioError.decodeFailed }

        var consumed = false
        var convErr: NSError?
        converter.convert(to: outBuf, error: &convErr) { _, status in
            if consumed { status.pointee = .noDataNow; return nil }
            consumed = true
            status.pointee = .haveData
            return inBuf
        }
        if let convErr { throw convErr }

        let n = Int(outBuf.frameLength)
        guard let ch = outBuf.floatChannelData?[0] else { throw AudioError.decodeFailed }
        return Array(UnsafeBufferPointer(start: ch, count: n))
    }
}
