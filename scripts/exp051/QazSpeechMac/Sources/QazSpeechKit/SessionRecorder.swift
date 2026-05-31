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
    private let tickInterval: Double
    private let silenceRMS: Float = 0.01
    private let sessionDir: URL

    public init(asr: ASREngine,
                diarizer: Diarizer = EnergyVADDiarizer(),
                useLiveMic: Bool = true,
                tickInterval: Double = 4.0) {
        self.asr = asr
        self.diarizer = diarizer
        self.streamer = StreamingTranscriber(asr: asr)
        self.recorder = useLiveMic ? LiveRecorder() : nil
        self.buffer = recorder?.buffer ?? AudioRingBuffer(capacity: 16000 * 4 * 3600)
        self.tickInterval = tickInterval
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let stamp = "\(Int(Date().timeIntervalSince1970))-\(UUID().uuidString.prefix(8))"
        self.sessionDir = base.appendingPathComponent("QazSpeech/LiveSessions/\(stamp)")
        try? FileManager.default.createDirectory(at: sessionDir, withIntermediateDirectories: true)
    }

    public func start() throws {
        try recorder?.start()
        phase = .recording
        startTicking()
    }

    /// (Re)spawn the periodic tick loop. Cancels any existing loop first so a
    /// resume after pause always gets a fresh, running task.
    private func startTicking() {
        tickTask?.cancel()
        tickTask = Task { [weak self] in
            while let self, !Task.isCancelled, await self.phase == .recording {
                try? await Task.sleep(for: .seconds(self.tickInterval))
                await self.liveTick()
            }
        }
    }

    public func pause() {
        phase = .paused
        tickTask?.cancel(); tickTask = nil
        recorder?.stop()
    }

    public func resume() throws {
        try recorder?.start()
        phase = .recording
        startTicking()
    }

    private func liveTick() async {
        let rms = buffer.rms(lastSamples: 16000)          // last 1s
        meterRMS = rms
        let silent = rms < silenceRMS
        silenceRun = silent ? silenceRun + tickInterval : 0
        await debugTick(trailingSilence: silenceRun >= 0.8)
        elapsedSec = Double(buffer.totalAppended) / 16000.0
        // Autosave off the MainActor: snapshot Sendable values, write detached.
        let text = transcript.plainText()
        let url = sessionDir.appendingPathComponent("transcript.txt")
        Task.detached { try? text.write(to: url, atomically: true, encoding: .utf8) }
    }

    /// Test seam: one streaming step without the timer/mic.
    public func debugTick(trailingSilence: Bool) async {
        transcript = await streamer.tick(buffer: buffer, transcript: transcript,
                                         hasTrailingSilence: trailingSilence)
    }

    public func finalize() async {
        phase = .finalizing
        // Await any in-flight tick before sealing so a late liveTick can't clobber
        // the final transcript.
        tickTask?.cancel(); await tickTask?.value; tickTask = nil
        recorder?.stop()
        transcript.sealInterim()
        // Pull the full-buffer slice + diarization off the MainActor.
        let buffer = self.buffer
        let all = await Task.detached { [buffer] in
            buffer.samples(from: 0, to: buffer.totalAppended)
        }.value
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
