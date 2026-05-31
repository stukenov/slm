import Foundation
import Observation

public enum RecorderPhase: Sendable, Equatable { case idle, recording, paused, finalizing, finalized, error }

@MainActor @Observable
public final class SessionRecorder {
    public private(set) var transcript = LiveTranscript()
    public private(set) var phase: RecorderPhase = .idle
    public private(set) var elapsedSec: Double = 0
    public private(set) var meterRMS: Float = 0
    public let buffer: AudioRingBuffer

    private let asr: ASREngine
    private let diarizer: Diarizer
    private let streamer: StreamingTranscriber
    private let recorder: LiveRecorder?
    private var tickTask: Task<Void, Never>?
    private var silenceRun = 0.0
    private let tickInterval = 4.0
    private let sessionDir: URL

    public init(asr: ASREngine,
                diarizer: Diarizer = EnergyVADDiarizer(),
                useLiveMic: Bool = true) {
        self.asr = asr
        self.diarizer = diarizer
        self.streamer = StreamingTranscriber(asr: asr)
        self.recorder = useLiveMic ? LiveRecorder() : nil
        self.buffer = recorder?.buffer ?? AudioRingBuffer(capacity: 16000 * 4 * 3600)
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        self.sessionDir = base.appendingPathComponent("QazSpeech/LiveSessions/\(Int(Date().timeIntervalSince1970))")
        try? FileManager.default.createDirectory(at: sessionDir, withIntermediateDirectories: true)
    }

    public func start() throws {
        try recorder?.start()
        phase = .recording
        tickTask = Task { [weak self] in
            while let self, !Task.isCancelled, await self.phase == .recording {
                try? await Task.sleep(for: .seconds(self.tickInterval))
                await self.liveTick()
            }
        }
    }

    public func pause() { phase = .paused; recorder?.stop() }
    public func resume() throws { try recorder?.start(); phase = .recording }

    private func liveTick() async {
        let rms = buffer.rms(lastSamples: 16000)          // last 1s
        meterRMS = rms
        let silent = rms < 0.01
        silenceRun = silent ? silenceRun + tickInterval : 0
        await debugTick(trailingSilence: silenceRun >= 0.8)
        elapsedSec = Double(buffer.totalAppended) / 16000.0
        try? transcript.plainText().write(to: sessionDir.appendingPathComponent("transcript.txt"),
                                          atomically: true, encoding: .utf8)
    }

    /// Test seam: one streaming step without the timer/mic.
    public func debugTick(trailingSilence: Bool) async {
        transcript = await streamer.tick(buffer: buffer, transcript: transcript,
                                         hasTrailingSilence: trailingSilence)
    }

    public func finalize() async {
        phase = .finalizing
        tickTask?.cancel(); recorder?.stop()
        transcript.sealInterim()
        let all = buffer.samples(from: 0, to: buffer.totalAppended)
        if let turns = try? await diarizer.diarize(samples: all, sampleRate: 16000), !turns.isEmpty {
            var map: [String: String] = [:]
            for line in transcript.settled {
                let mid = (line.startSec + line.endSec) / 2
                if let turn = turns.first(where: { mid >= $0.start && mid <= $0.end }) ?? turns.last {
                    map[line.voice] = turn.speaker
                }
            }
            transcript.relabelVoices(map)
        }
        phase = .finalized
    }
}
