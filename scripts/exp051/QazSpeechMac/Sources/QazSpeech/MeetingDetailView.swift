import SwiftUI
import AppKit
import QazSpeechKit

struct MeetingDetailView: View {
    @Binding var scene: DemoScene
    @Namespace private var glassNS

    /// Live engine. `nil` ⇒ the view shows the static `Demo` gallery data (design scenes).
    /// Non-nil ⇒ the record bar + transcript pane render real `recorder` state.
    @State private var recorder: SessionRecorder?

    /// Per-session document state the action buttons (file import, Саммари, Экспорт) act on.
    @State private var vm = SessionViewModel()

    /// The transcript Саммари/Экспорт should use: prefer the live recorder's output,
    /// else the file-import / fed-in document text.
    private var currentTranscript: String {
        recorder?.transcript.plainText() ?? vm.transcriptText
    }

    /// Build the real ASR from the support-dir CoreML model, falling back to NullASR
    /// (diarization-only) when the model isn't installed. Then start a live session.
    private func startLive() {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("QazSpeech/models")
        let model = base.appendingPathComponent("stt_kk_ru_fastconformer_ctc_e2e.mlpackage")
        let vocab = base.appendingPathComponent("vocab.txt")
        let asr: ASREngine = (try? CoreMLFastConformerCTC(modelURL: model, vocabURL: vocab)) ?? NullASR()
        let rec = SessionRecorder(asr: asr)
        recorder = rec
        scene.live = .recording
        Task {
            if LiveRecorder.permission() == .undetermined { _ = await LiveRecorder.requestPermission() }
            if LiveRecorder.permission() == .denied { scene.live = .micDenied; recorder = nil; return }
            try? rec.start()
        }
    }

    private func stopLive() {
        scene.live = .finalizing
        Task {
            await recorder?.finalize()
            // Feed the finalized live transcript into the document so Саммари/Экспорт work.
            vm.setTranscript(recorder?.transcript.plainText() ?? "")
            scene.live = .finalized
        }
    }

    private func hhmmss(_ sec: Double) -> String {
        let s = Int(max(0, sec))
        return String(format: "%02d:%02d:%02d", s / 3600, (s % 3600) / 60, s % 60)
    }

    var body: some View {
        ZStack {
            Theme.background.ignoresSafeArea()
            VStack(alignment: .leading, spacing: Theme.s6) {
                header
                recordBar
                HStack(spacing: Theme.s7) {
                    transcriptPane
                        .overlay(alignment: .trailing) {
                            if scene.rail { SpeakerRail(show: $scene.rail).transition(railTransition) }
                        }
                    rightPane
                }
                actionsRow
                Text(statusText).font(.callout).foregroundStyle(.secondary)
            }
            .padding(Theme.s8)
        }
        .animation(scene.reduceMotion ? .easeInOut(duration: 0.18) : Theme.springGentle, value: scene.rail)
        .animation(Theme.easeSlow, value: scene.live)
    }

    private var railTransition: AnyTransition {
        scene.reduceMotion ? .opacity : .move(edge: .trailing).combined(with: .opacity)
    }

    // MARK: header
    private var header: some View {
        HStack(spacing: Theme.s4) {
            VStack(alignment: .leading, spacing: 0) {
                Text("Проектный комитет").font(.headline)
                Text("Сессия · 31 мая 2026").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if scene.live == .fileIdle {
                Picker("", selection: .constant(1)) { Text("Файл").tag(0); Text("Запись").tag(1) }
                    .pickerStyle(.segmented).fixedSize().labelsHidden()
                    .accessibilityIdentifier("picker.inputMode")
            }
        }
    }

    // MARK: record bar (morphs per LiveDemo)
    @ViewBuilder private var recordBar: some View {
        switch scene.live {
        case .recording, .paused: liveBar
        case .finalizing: progressBar("Завершаю · определяю говорящих…")
        case .finalized: finishedBar
        case .fileIdle: fileIdleBar
        case .micDenied: micDeniedCard
        }
    }

    private var liveBar: some View {
        let paused = scene.live == .paused
        // Live engine present ⇒ show the real elapsed clock; gallery scenes keep the static label.
        let clock = recorder.map { paused ? "ПАУЗА" : hhmmss($0.elapsedSec) } ?? (paused ? "ПАУЗА" : "00:14:32")
        return GlassEffectContainer(spacing: Theme.s5) {
            HStack(spacing: Theme.s7) {
                RecIndicator(paused: paused, reduceMotion: scene.reduceMotion)
                Text(clock)
                    .font(.system(.title3, design: .monospaced).weight(.medium)).monospacedDigit()
                    .foregroundStyle(paused ? AnyShapeStyle(.secondary) : AnyShapeStyle(.primary))
                LevelMeter(active: !paused, reduceMotion: scene.reduceMotion)
                Spacer()
                Button {
                    if let rec = recorder {
                        if paused { try? rec.resume(); scene.live = .recording }
                        else { rec.pause(); scene.live = .paused }
                    } else { scene.live = paused ? .recording : .paused }
                } label: {
                    Image(systemName: paused ? "play.fill" : "pause.fill")
                }.buttonStyle(.glass).accessibilityIdentifier("btn.pauseResume")
                Button {
                    if recorder != nil { stopLive() } else { scene.live = .finalized }
                } label: { Label("Стоп", systemImage: "stop.fill") }
                    .buttonStyle(.glass).tint(.red).accessibilityIdentifier("btn.stop")
                Button { withAnimation { scene.rail.toggle() } } label: {
                    Image(systemName: scene.rail ? "person.2.fill" : "person.2")
                }.buttonStyle(.glass).accessibilityIdentifier("btn.toggleSpeakers")
                typeBadge
            }
            .padding(Theme.s5)
        }
    }

    private func progressBar(_ text: String) -> some View {
        HStack(spacing: Theme.s4) {
            ProgressView().controlSize(.small)
            Text(text).foregroundStyle(.secondary)
            Spacer()
        }
        .padding(Theme.s5).frame(maxWidth: .infinity, minHeight: 56)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.rBar))
    }

    private var finishedBar: some View {
        HStack(spacing: Theme.s4) {
            Image(systemName: "checkmark.circle").foregroundStyle(.secondary)
            Text("Запись завершена · 00:23:41").foregroundStyle(.secondary)
            Spacer()
            Button {
                if recorder != nil { recorder = nil }   // drop the finalized live session
                startLive()
            } label: { Label("Новая запись", systemImage: "record.circle") }
                .buttonStyle(.glass)
                .accessibilityIdentifier("btn.newRecordingAfterFinish")
            typeBadge
        }
        .padding(Theme.s5).frame(maxWidth: .infinity, minHeight: 56)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.rBar))
    }

    private var fileIdleBar: some View {
        HStack(spacing: Theme.s4) {
            Image(systemName: "doc.badge.plus").foregroundStyle(.tint)
            Text("Перетащите аудио или выберите файл").foregroundStyle(.secondary)
            Spacer()
            // Real live-recording entry point: builds the CoreML ASR + SessionRecorder.
            Button { startLive() } label: { Label("Запись", systemImage: "record.circle") }
                .buttonStyle(.glass).tint(.red).accessibilityIdentifier("btn.record")
            Button { vm.pickAndTranscribeFile() } label: { Label("Выбрать файл", systemImage: "folder") }
                .buttonStyle(.glassProminent).accessibilityIdentifier("btn.pickFile")
        }
        .padding(Theme.s5).frame(maxWidth: .infinity, minHeight: 56)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.rBar))
    }

    private var micDeniedCard: some View {
        HStack(alignment: .top, spacing: Theme.s4) {
            Image(systemName: "mic.slash").foregroundStyle(.orange)
            VStack(alignment: .leading, spacing: Theme.s1) {
                Text("Нет доступа к микрофону").font(.callout.weight(.semibold)).foregroundStyle(.orange)
                Text("Аудио не покидает устройство. Откройте Системные настройки → Конфиденциальность.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Button {
                NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!)
            } label: { Text("Открыть настройки") }
                .buttonStyle(.glass).accessibilityIdentifier("btn.openSettings")
        }
        .padding(Theme.s5).glassEffect(.regular, in: .rect(cornerRadius: Theme.rCard))
    }

    private var typeBadge: some View {
        HStack(spacing: Theme.s2) {
            Image(systemName: MeetingType.business.symbol).font(.caption2)
            Text(MeetingType.business.rawValue).font(.caption.weight(.medium))
        }
        .padding(.horizontal, Theme.s4).padding(.vertical, Theme.s2)
        .glassEffect(.regular, in: .capsule)
    }

    // MARK: transcript
    private var transcriptPane: some View {
        VStack(alignment: .leading, spacing: Theme.s3) {
            Text("Транскрипт").font(.headline)
            ScrollView {
                VStack(alignment: .leading, spacing: Theme.s3) {
                    if let rec = recorder {
                        liveTranscriptBody(rec.transcript)   // real engine output
                    } else {
                        ForEach(Demo.transcript) { ln in     // static gallery design data
                            if ln.divider { dividerRow }
                            transcriptLine(ln)
                        }
                    }
                }
                .font(.system(.body, design: .monospaced))
                .padding(Theme.s5)
            }
            .overlay(alignment: .bottomTrailing) {
                Text("↓ К концу").font(.caption2)
                    .padding(.horizontal, Theme.s4).padding(.vertical, 5)
                    .glassEffect(.regular.interactive(), in: .capsule).padding(Theme.s4)
            }
            .frame(maxHeight: .infinity)
        }
        .padding(Theme.s5).frame(maxWidth: .infinity, maxHeight: .infinity)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.rPane))
    }

    private func transcriptLine(_ ln: Demo.Line) -> some View {
        (Text("[\(ln.t)] ").foregroundStyle(.tertiary)
         + Text("\(ln.speaker): ").foregroundStyle(.tint)
         + Text(ln.text).foregroundStyle(ln.settled ? AnyShapeStyle(.primary) : AnyShapeStyle(.secondary)))
            .frame(maxWidth: .infinity, alignment: .leading)
            .id(ln.id)
    }

    /// Render the live engine's transcript: sealed `settled` lines (primary) + the
    /// in-progress `interim` chunk (secondary), with a divider where the voice changed.
    @ViewBuilder private func liveTranscriptBody(_ t: LiveTranscript) -> some View {
        ForEach(t.settled) { line in
            if line.voiceChanged { dividerRow }
            (Text("[\(short(line.startSec))] ").foregroundStyle(.tertiary)
             + Text("\(line.voice): ").foregroundStyle(.tint)
             + Text(line.text).foregroundStyle(.primary))
                .frame(maxWidth: .infinity, alignment: .leading)
                .id(line.id)
        }
        if !t.interim.isEmpty {
            (Text("… ").foregroundStyle(.tertiary) + Text(t.interim).foregroundStyle(.secondary))
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func short(_ sec: Double) -> String {
        let s = Int(max(0, sec)); return String(format: "%02d:%02d", (s % 3600) / 60, s % 60)
    }

    private var dividerRow: some View {
        HStack { Rectangle().fill(.quaternary).frame(height: 1)
            Text("голос сменился").font(.caption2).foregroundStyle(.tertiary).fixedSize()
            Rectangle().fill(.quaternary).frame(height: 1) }
    }

    // MARK: right pane — 3 segments
    private var rightPane: some View {
        VStack(alignment: .leading, spacing: Theme.s4) {
            Picker("", selection: $scene.segment) {
                ForEach(Segment.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }.pickerStyle(.segmented).labelsHidden()
                .accessibilityIdentifier("picker.rightPaneSegment")
            ScrollView {
                Group {
                    switch scene.segment {
                    case .proto: ProtocolBody(updating: scene.proto == .updating)
                    case .summary: summaryBody
                    case .official: OfficialProtocolView()
                    }
                }
                .transition(scene.reduceMotion ? .opacity : .opacity.combined(with: .move(edge: .trailing)))
            }
            .frame(maxHeight: .infinity)
            .animation(Theme.easeSlow, value: scene.segment)
        }
        .padding(Theme.s5).frame(maxWidth: .infinity, maxHeight: .infinity)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.rPane))
    }

    @ViewBuilder private var summaryBody: some View {
        if !vm.summaryText.isEmpty {
            Text(vm.summaryText)
                .font(.callout)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        } else {
            VStack(alignment: .leading, spacing: Theme.s4) {
                Text("Саммари появится по кнопке ниже — редакторский текст встречи на русском.")
                    .foregroundStyle(.secondary)
                Text("Протокол ведётся вживую; Саммари — финальная проза.")
                    .font(.callout).foregroundStyle(.tertiary)
            }.frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    // MARK: actions
    private var actionsRow: some View {
        HStack(spacing: Theme.s5) {
            Spacer()
            GlassEffectContainer(spacing: Theme.s5) {
                HStack(spacing: Theme.s5) {
                    Button { vm.summarize() } label: { Label("Саммари", systemImage: "sparkles") }
                        .buttonStyle(.glassProminent).accessibilityIdentifier("btn.summary")
                    Button {
                        PDFExport.export(
                            ProtocolPDFDocument(transcript: currentTranscript, summary: vm.summaryText),
                            suggestedName: "Протокол — Проектный комитет.pdf")
                    } label: { Label(scene.segment == .official ? "Экспорт черновика" : "Экспорт PDF",
                                     systemImage: "arrow.down.doc") }
                        .buttonStyle(.glass).accessibilityIdentifier("btn.exportPDF")
                }
            }
        }
    }

    private var statusText: String {
        switch scene.live {
        case .recording: scene.proto == .updating ? "Идёт запись · протокол обновляется…" : "Идёт запись · протокол обновляется автоматически"
        case .paused: "Пауза"
        case .finalizing: "Завершаю…"
        case .finalized: "Запись завершена · можно сделать саммари или официальный протокол"
        case .fileIdle: "Готово к записи"
        case .micDenied: "Нет доступа к микрофону"
        }
    }
}

// MARK: - animated subcomponents

struct RecIndicator: View {
    let paused: Bool; let reduceMotion: Bool
    @State private var pulse = false
    var body: some View {
        HStack(spacing: Theme.s3) {
            ZStack {
                if paused == false && reduceMotion == false {
                    Circle().stroke(.red, lineWidth: 2).frame(width: 11, height: 11)
                        .scaleEffect(pulse ? 1.7 : 1).opacity(pulse ? 0 : 0.5)
                }
                Circle().fill(.red).frame(width: 11, height: 11).opacity(paused ? 0.5 : 1)
            }
            Text(paused ? "ПАУЗА" : "REC").font(.caption.weight(.bold))
                .foregroundStyle(paused ? AnyShapeStyle(.secondary) : AnyShapeStyle(.red))
        }
        .onAppear { if !paused && !reduceMotion {
            withAnimation(.easeOut(duration: 1.1).repeatForever(autoreverses: false)) { pulse = true } } }
    }
}

struct LevelMeter: View {
    let active: Bool; let reduceMotion: Bool
    var body: some View {
        TimelineView(.animation(minimumInterval: reduceMotion ? 0.08 : 0.033)) { ctx in
            let t = ctx.date.timeIntervalSinceReferenceDate
            HStack(alignment: .center, spacing: 2) {
                ForEach(0..<10, id: \.self) { i in
                    Capsule().fill(active ? AnyShapeStyle(.tint.opacity(0.85)) : AnyShapeStyle(.quaternary))
                        .frame(width: 3, height: barHeight(i, t))
                }
            }.frame(height: 30)
        }
    }
    private func barHeight(_ i: Int, _ t: Double) -> CGFloat {
        guard active else { return 6 }
        let v = (sin(t * 6 + Double(i) * 0.7) + 1) / 2 * ((sin(t * 2.3 + Double(i)) * 0.5) + 0.5)
        return 6 + CGFloat(v) * 22
    }
}
