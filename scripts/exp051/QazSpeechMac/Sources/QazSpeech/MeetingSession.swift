import Foundation
import AppKit
import QazSpeechKit

/// Single source of truth for ONE meeting.
///
/// Owns the live engine (`SessionRecorder`) plus the structured documents the UI
/// renders — the finalized/imported transcript, the operational `ProtocolDoc`, and
/// the prose summary. The default app drives `MeetingDetailView` from one of these;
/// there is no demo data on this path. File import + live recording both feed the
/// same `transcriptText`, and `generateProtocol()` / `summarize()` act on it.
@MainActor
@Observable
final class MeetingSession {
    /// Live engine. `nil` (or `.idle`) ⇒ the record bar shows the idle entry point.
    /// Non-nil + recording/paused ⇒ the bar + transcript render real engine state.
    var recorder: SessionRecorder?

    /// Finalized (post-Stop) or imported transcript text. The live `recorder.transcript`
    /// supersedes this only while recording/paused.
    var transcriptText = ""

    /// Operational living протокол extracted from the transcript by `ProtocolEngine`.
    var proto = ProtocolDoc.empty

    /// Editorial prose summary produced by the codex CLI.
    var summaryText = ""

    var protocolBusy = false
    var summaryBusy = false
    var status = ""
    var title = "Новая сессия"

    // MARK: - Persistence binding

    /// Owning store + the row this session persists into. Both `nil` for a free-standing
    /// session (the default `init()`, used by previews/tests that don't persist).
    private weak var store: Store?
    private(set) var sessionID: UUID?

    /// Formal-document state that survives relaunch. `formalFinalized` mirrors
    /// `SessionData.formalFinalized`; `formalMeta` holds the editable bureaucratic
    /// requisites the official-protocol view binds its TextFields to.
    var formalFinalized = false
    var formalMeta = FormalMeta()

    /// Default, non-persisting session (previews / unit tests).
    init() {}

    /// Restore a session from its durable record and bind it to `store` so future changes
    /// persist. Audio/recorder state is never restored — only text artifacts.
    init(data: SessionData, store: Store) {
        self.store = store
        self.sessionID = data.id
        self.title = data.title
        self.transcriptText = data.transcriptText
        self.proto = data.proto
        self.summaryText = data.summaryText
        self.speakerNames = data.speakerNames
        self.formalFinalized = data.formalFinalized
        self.formalMeta = data.formalMeta
    }

    /// Build a `SessionData` snapshot of the current text artifacts. Preserves the bound
    /// session's id/createdAt/projectID; falls back to a fresh record when unbound.
    func snapshot() -> SessionData {
        let existing = sessionID.flatMap { store?.session($0) }
        return SessionData(
            id: sessionID ?? existing?.id ?? UUID(),
            title: title,
            createdAt: existing?.createdAt ?? Date(),
            projectID: existing?.projectID,
            transcriptText: transcriptText,
            proto: proto,
            summaryText: summaryText,
            speakerNames: speakerNames,
            formalFinalized: formalFinalized,
            formalMeta: formalMeta)
    }

    /// Persist the current snapshot through the bound store (no-op when unbound).
    func persist() {
        guard store != nil else { return }
        store?.update(snapshot())
    }

    /// Auto-detected meeting type from the protocol (nil until extraction runs).
    var meetingType: String? { proto.meetingType }

    /// The transcript the view should render: the live engine's output while
    /// recording/paused, else the finalized/imported text.
    var liveTranscriptOrFinal: LiveTranscript? {
        guard let recorder, recorder.phase == .recording || recorder.phase == .paused else { return nil }
        return recorder.transcript
    }

    // MARK: - Speakers (display overlay)

    /// Maps a voice tag (provisional "A" / final "SPEAKER_00") → human name.
    /// A *display overlay only*: the underlying transcript tags are never mutated, so the
    /// codex protocol still sees raw tags. `@Observable` re-renders when this changes.
    var speakerNames: [String: String] = [:]

    /// Distinct voice tags currently in the transcript, in first-appearance order.
    /// Live: the recorder's settled lines (+ the active interim voice, if any). Finalized:
    /// parsed from `transcriptText` lines (`[ts] TAG: text`).
    var voices: [String] {
        var seen = Set<String>()
        var order: [String] = []
        func add(_ tag: String) {
            let t = tag.trimmingCharacters(in: .whitespaces)
            guard !t.isEmpty, !seen.contains(t) else { return }
            seen.insert(t); order.append(t)
        }
        if let recorder {
            for line in recorder.transcript.settled { add(line.voice) }
            if !recorder.transcript.interim.isEmpty { add(recorder.transcript.interimVoice) }
        } else {
            for line in transcriptText.split(whereSeparator: \.isNewline) {
                if let tag = Self.voiceTag(in: String(line)) { add(tag) }
            }
        }
        return order
    }

    /// The human name for a tag, or the raw tag when none is assigned.
    func displayName(for tag: String) -> String { speakerNames[tag] ?? tag }

    /// Assign (or clear) a human name for a voice tag. A trimmed-empty name removes the
    /// mapping → `displayName` falls back to the tag. Display overlay only — the underlying
    /// transcript tags are not touched.
    func rename(_ tag: String, to name: String) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { speakerNames[tag] = nil } else { speakerNames[tag] = trimmed }
        persist()
    }

    /// The voice of the current interim (in-progress) turn while recording, else nil.
    /// Drives the "Сейчас говорит" pulse in the speaker rail.
    var activeVoice: String? {
        guard let recorder, recorder.phase == .recording, !recorder.transcript.interim.isEmpty else { return nil }
        let v = recorder.transcript.interimVoice.trimmingCharacters(in: .whitespaces)
        return v.isEmpty ? nil : v
    }

    /// Parse the voice tag out of a transcript line `[hh:mm:ss,ms] TAG: text` — the token
    /// after the closing `]` and before the first `:`.
    private static func voiceTag(in line: String) -> String? {
        guard let close = line.firstIndex(of: "]") else { return nil }
        let after = line[line.index(after: close)...]
        guard let colon = after.firstIndex(of: ":") else { return nil }
        let tag = after[after.startIndex..<colon].trimmingCharacters(in: .whitespaces)
        return tag.isEmpty ? nil : tag
    }

    // MARK: - Model dir

    /// Application Support/QazSpeech/models — where the CoreML model + vocab live.
    private var modelsDir: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("QazSpeech/models", isDirectory: true)
    }

    /// Build the real CoreML ASR from the support dir; fall back to NullASR
    /// (diarization-only, empty text) when the model isn't installed.
    private func makeASR() -> ASREngine {
        let model = modelsDir.appendingPathComponent("stt_kk_ru_fastconformer_ctc_e2e.mlpackage")
        let vocab = modelsDir.appendingPathComponent("vocab.txt")
        if FileManager.default.fileExists(atPath: model.path),
           FileManager.default.fileExists(atPath: vocab.path),
           let asr = try? CoreMLFastConformerCTC(modelURL: model, vocabURL: vocab) {
            return asr
        }
        return NullASR()
    }

    /// A timestamped work dir under Application Support/QazSpeech/<sub>.
    private func workDir(_ sub: String) -> URL {
        let stamp = "\(Int(Date().timeIntervalSince1970))-\(UUID().uuidString.prefix(8))"
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("QazSpeech/\(sub)/\(stamp)", isDirectory: true)
    }

    // MARK: - Recording

    /// Build ASR from the support-dir model (fallback NullASR), spin up a SessionRecorder,
    /// request mic permission if undetermined, then start the live session.
    func startRecording() {
        let asr = makeASR()
        let rec = SessionRecorder(asr: asr)
        recorder = rec
        status = "Идёт запись · протокол обновляется автоматически"
        Task {
            if LiveRecorder.permission() == .undetermined { _ = await LiveRecorder.requestPermission() }
            if LiveRecorder.permission() == .denied {
                status = "Нет доступа к микрофону"
                recorder = nil
                return
            }
            try? rec.start()
        }
    }

    /// Toggle the live recorder between paused and recording.
    func pauseResume() {
        guard let rec = recorder else { return }
        switch rec.phase {
        case .recording: rec.pause(); status = "Пауза"
        case .paused: try? rec.resume(); status = "Идёт запись · протокол обновляется автоматически"
        default: break
        }
    }

    /// Stop + finalize: seal the live transcript into `transcriptText`, then auto-extract
    /// the protocol from it.
    func stop() async {
        guard let rec = recorder else { return }
        status = "Завершаю · определяю говорящих…"
        await rec.finalize()
        transcriptText = rec.transcript.plainText()
        status = "Запись завершена"
        persist()
        await generateProtocol()
    }

    // MARK: - File import

    /// Open an NSOpenPanel for an audio file, transcribe it through the file pipeline
    /// (decode → diarize → per-turn ASR), publish the plain-text transcript, then
    /// auto-extract the protocol.
    func importFile() {
        guard !protocolBusy else { return }
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio, .wav, .mp3, .mpeg4Audio]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        guard panel.runModal() == .OK, let url = panel.url else { return }

        let asr = makeASR()
        status = asr is NullASR
            ? "CoreML-модель не найдена — только диаризация (текст будет пустым)."
            : "Декодирование \(url.lastPathComponent)…"
        let pipeline = Pipeline(asr: asr, diarizer: EnergyVADDiarizer())
        Task {
            do {
                let lines = try await pipeline.run(audioURL: url) { msg in
                    Task { @MainActor in self.status = msg }
                }
                self.transcriptText = TranscriptWriter.plainText(lines)
                self.status = "Готово: \(lines.count) реплик."
                self.persist()
                await self.generateProtocol()
            } catch {
                self.status = "Ошибка: \(error.localizedDescription)"
            }
        }
    }

    // MARK: - Protocol + summary

    /// Extract the operational protocol from the current transcript via `ProtocolEngine`,
    /// merging over the previous version when one exists. No-op on an empty transcript.
    func generateProtocol() async {
        guard !transcriptText.isEmpty else { return }
        protocolBusy = true
        status = "Протокол через codex…"
        let txt = transcriptText
        let previous = proto.isEmpty ? nil : proto
        let work = workDir("protocols")
        do {
            proto = try await ProtocolEngine().extract(transcript: txt, previous: previous, workDir: work)
            status = "Протокол обновлён."
            persist()
        } catch {
            status = "codex ошибка: \(error.localizedDescription)"   // keep last proto
        }
        protocolBusy = false
    }

    /// Summarize the current transcript into editorial prose via the codex CLI.
    /// No-op on an empty transcript.
    func summarize() async {
        guard !transcriptText.isEmpty else {
            status = "Сначала нужен транскрипт (запись или импорт файла)."
            return
        }
        summaryBusy = true
        status = "Саммари через codex…"
        let txt = transcriptText
        let work = workDir("summaries")
        do {
            summaryText = try await CodexSummarizer().summarize(transcript: txt, workDir: work)
            status = "Саммари готово."
            persist()
        } catch {
            status = "codex ошибка: \(error.localizedDescription)"
        }
        summaryBusy = false
    }
}
