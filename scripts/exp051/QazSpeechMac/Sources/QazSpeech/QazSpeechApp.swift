import SwiftUI
import AppKit
import UniformTypeIdentifiers
import QazSpeechKit

// A SwiftPM executable launches as an accessory by default — force a regular,
// foregrounded GUI app so the window actually shows and comes to front.
final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ note: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ s: NSApplication) -> Bool { true }
}

@main
struct QazSpeechApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate

    var body: some Scene {
        Window("QazSpeech — KK·RU транскрипция (M1)", id: "main") {
            ShellView()   // production-ready design prototype (projects → sessions → meeting)
        }
        .windowResizability(.contentMinSize)
    }
}

@MainActor
final class AppModel: ObservableObject {
    @Published var status = "Выберите аудиофайл (KK/RU подкаст)."
    @Published var transcript = ""
    @Published var summary = ""
    @Published var running = false
    @Published var audioURL: URL?

    /// CoreML model + vocab live in Application Support; absent -> NullASR (diarization-only).
    private var supportDir: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("QazSpeech/models", isDirectory: true)
    }

    private func makeASR() -> ASREngine {
        let model = supportDir.appendingPathComponent("stt_kk_ru_fastconformer_ctc_e2e.mlpackage")
        let vocab = supportDir.appendingPathComponent("vocab.txt")
        if FileManager.default.fileExists(atPath: model.path),
           FileManager.default.fileExists(atPath: vocab.path),
           let asr = try? CoreMLFastConformerCTC(modelURL: model, vocabURL: vocab) {
            return asr
        }
        return NullASR()
    }

    func pickFile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio, .mpeg4Audio, .wav, .mp3]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            audioURL = url
            status = "Готово к запуску: \(url.lastPathComponent)"
        }
    }

    func transcribe() {
        guard let url = audioURL, !running else { return }
        running = true; transcript = ""; summary = ""
        let asr = makeASR()
        if asr is NullASR {
            status = "⚠️ CoreML-модель не найдена в \(supportDir.path) — только диаризация (текст пустой)."
        }
        let pipeline = Pipeline(asr: asr, diarizer: EnergyVADDiarizer())
        Task {
            do {
                let lines = try await pipeline.run(audioURL: url) { msg in
                    Task { @MainActor in self.status = msg }
                }
                let txt = TranscriptWriter.plainText(lines)
                await MainActor.run {
                    self.transcript = txt
                    self.status = "Готово: \(lines.count) реплик. Можно сделать саммари."
                    self.running = false
                }
            } catch {
                await MainActor.run {
                    self.status = "Ошибка: \(error.localizedDescription)"
                    self.running = false
                }
            }
        }
    }

    func summarize() {
        guard !transcript.isEmpty, !running else { return }
        running = true; status = "Саммари через codex…"
        let txt = transcript
        let work = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("codex_summary_exp051")
        Task {
            do {
                let s = try await CodexSummarizer().summarize(transcript: txt, workDir: work)
                await MainActor.run { self.summary = s; self.status = "Саммари готово."; self.running = false }
            } catch {
                await MainActor.run {
                    self.status = "codex ошибка: \(error.localizedDescription)"; self.running = false
                }
            }
        }
    }
}

struct ContentView: View {
    @StateObject private var m = AppModel()

    var body: some View {
        ZStack {
            // colored backdrop so the Liquid Glass has something to refract
            LinearGradient(colors: [Color(nsColor: .windowBackgroundColor),
                                    Color.accentColor.opacity(0.22),
                                    Color.teal.opacity(0.16)],
                           startPoint: .topLeading, endPoint: .bottomTrailing)
                .ignoresSafeArea()

            VStack(alignment: .leading, spacing: 16) {
                header
                toolbar
                Text(m.status)
                    .font(.callout).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                HStack(spacing: 16) {
                    pane("Транскрипт", m.transcript)
                    pane("Саммари", m.summary)
                }
            }
            .padding(20)
        }
    }

    private var header: some View {
        HStack(spacing: 10) {
            Image(systemName: "waveform").font(.title2).foregroundStyle(.tint)
            VStack(alignment: .leading, spacing: 0) {
                Text("QazSpeech").font(.title2.weight(.semibold))
                Text("KK · RU транскрипция · Apple M1")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    // Liquid Glass toolbar: glass buttons grouped in a GlassEffectContainer.
    private var toolbar: some View {
        GlassEffectContainer(spacing: 12) {
            HStack(spacing: 12) {
                Button { m.pickFile() } label: { Label("Аудио", systemImage: "folder") }
                    .disabled(m.running)
                    .accessibilityIdentifier("btn.contentPickFile")
                Button { m.transcribe() } label: { Label("Транскрибировать", systemImage: "text.viewfinder") }
                    .disabled(m.audioURL == nil || m.running)
                    .accessibilityIdentifier("btn.contentTranscribe")
                Button { m.summarize() } label: { Label("Саммари", systemImage: "sparkles") }
                    .disabled(m.transcript.isEmpty || m.running)
                    .accessibilityIdentifier("btn.contentSummary")
                if m.running { ProgressView().controlSize(.small).padding(.leading, 4) }
            }
            .buttonStyle(.glass)
            .padding(8)
        }
    }

    private func pane(_ title: String, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.headline)
            ScrollView {
                Text(text.isEmpty ? "—" : text)
                    .font(.system(.body, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
            }
            .frame(maxHeight: .infinity)
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .glassEffect(.regular, in: .rect(cornerRadius: 18))   // native Liquid Glass card
    }
}
