import Foundation
import AppKit
import UniformTypeIdentifiers
import QazSpeechKit

/// Per-session document state the action buttons operate on.
///
/// This is the bridge between the SwiftUI buttons in `MeetingDetailView` and the
/// reusable `QazSpeechKit` engine pieces (`AudioLoader`, `Pipeline`, `TranscriptWriter`,
/// `CodexSummarizer`). It holds the transcript/summary text so that file-import and
/// the live recorder both feed the same document, and Саммари/Экспорт act on whichever
/// produced the current transcript.
@MainActor @Observable
final class SessionViewModel {
    var transcriptText = ""
    var summaryText = ""
    var status = ""
    var busy = false
    var pickedFileName: String?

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

    /// Open an NSOpenPanel for an audio file, then transcribe it through the file
    /// pipeline (decode → diarize → per-turn ASR) and publish the plain-text transcript.
    func pickAndTranscribeFile() {
        guard !busy else { return }
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio, .wav, .mp3, .mpeg4Audio]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        guard panel.runModal() == .OK, let url = panel.url else { return }

        pickedFileName = url.lastPathComponent
        busy = true
        summaryText = ""
        status = "Декодирование \(url.lastPathComponent)…"

        let asr = makeASR()
        if asr is NullASR {
            status = "CoreML-модель не найдена — только диаризация (текст будет пустым)."
        }
        let pipeline = Pipeline(asr: asr, diarizer: EnergyVADDiarizer())

        Task {
            do {
                let lines = try await pipeline.run(audioURL: url) { msg in
                    Task { @MainActor in self.status = msg }
                }
                self.transcriptText = TranscriptWriter.plainText(lines)
                self.status = "Готово: \(lines.count) реплик. Можно сделать саммари."
                self.busy = false
            } catch {
                self.status = "Ошибка: \(error.localizedDescription)"
                self.busy = false
            }
        }
    }

    /// Summarize the current transcript via the codex CLI into a timestamped work dir.
    func summarize() {
        guard !busy else { return }
        guard !transcriptText.isEmpty else {
            status = "Сначала нужен транскрипт (запись или импорт файла)."
            return
        }
        busy = true
        status = "Саммари через codex…"
        let txt = transcriptText
        let stamp = "\(Int(Date().timeIntervalSince1970))-\(UUID().uuidString.prefix(8))"
        let work = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("QazSpeech/summaries/\(stamp)", isDirectory: true)
        Task {
            do {
                let s = try await CodexSummarizer().summarize(transcript: txt, workDir: work)
                self.summaryText = s
                self.status = "Саммари готово."
                self.busy = false
            } catch {
                self.status = "codex ошибка: \(error.localizedDescription)"
                self.busy = false
            }
        }
    }

    /// Feed a finalized transcript (e.g. from the live recorder) into the document so
    /// Саммари/Экспорт operate on the real recorded text.
    func setTranscript(_ text: String) {
        transcriptText = text
    }
}
