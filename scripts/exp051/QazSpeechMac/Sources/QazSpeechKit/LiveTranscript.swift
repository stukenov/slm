import Foundation

public struct SettledLine: Identifiable, Sendable {
    public let id = UUID()
    public var startSec: Double
    public var endSec: Double
    public var voice: String        // provisional ("A") or final ("SPEAKER_01")
    public var text: String
    public var voiceChanged: Bool   // true if voice differs from the previous line
}

/// The live transcript: a list of sealed `settled` lines plus the current `interim`
/// chunk text being re-decoded each tick. Sealing promotes interim → settled.
public struct LiveTranscript: Sendable {
    public private(set) var settled: [SettledLine] = []
    public private(set) var interim: String = ""
    private var interimStart = 0.0, interimEnd = 0.0

    /// The voice tag of the current in-progress `interim` chunk (empty until the first
    /// interim is set). Read-only; lets the UI highlight who is speaking right now.
    public private(set) var interimVoice = ""

    public init() {}

    public mutating func setInterim(_ text: String, startSec: Double, endSec: Double, voice: String) {
        interim = text; interimStart = startSec; interimEnd = endSec; interimVoice = voice
    }

    @discardableResult
    public mutating func sealInterim() -> Bool {
        let t = interim.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { interim = ""; return false }
        // First sealed line is never "changed": settled.last is nil, so guard on non-nil.
        let changed = settled.last != nil && settled.last?.voice != interimVoice
        settled.append(SettledLine(startSec: interimStart, endSec: interimEnd,
                                   voice: interimVoice, text: t, voiceChanged: changed))
        interim = ""
        return true
    }

    public func plainText() -> String {
        settled.map { "[\(TranscriptWriter.timestamp($0.startSec))] \($0.voice): \($0.text)" }
            .joined(separator: "\n") + "\n"
    }

    /// Replace all settled-line voices (used at Stop when final SPEAKER_XX arrive).
    public mutating func relabelVoices(_ map: [String: String]) {
        for i in settled.indices { if let f = map[settled[i].voice] { settled[i].voice = f } }
        // Second pass is separate on purpose: a divider depends on the *already-relabeled*
        // previous line, so every voice substitution must finish before recomputing dividers.
        // Fusing the loops would compare against a stale (pre-relabel) previous voice.
        for i in settled.indices {
            settled[i].voiceChanged = i > 0 && settled[i].voice != settled[i-1].voice
        }
    }
}
