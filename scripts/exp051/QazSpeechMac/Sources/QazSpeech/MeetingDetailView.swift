import SwiftUI
import AppKit
import QazSpeechKit

/// The real, session-driven meeting detail. Everything renders from a `MeetingSession`:
/// the record bar keys off `session.recorder?.phase`, the transcript pane shows the live
/// engine output (while recording/paused) or the finalized/imported text, and the right
/// pane renders the real `ProtocolDoc` / summary. There is NO demo data on this path.
struct MeetingDetailView: View {
    @Bindable var session: MeetingSession

    @State private var segment: Segment = .proto
    @State private var showRail = false
    @Namespace private var glassNS

    var body: some View {
        ZStack {
            Theme.background.ignoresSafeArea()
            VStack(alignment: .leading, spacing: Theme.s6) {
                header
                recordBar
                HStack(spacing: Theme.s7) {
                    transcriptPane
                        .overlay(alignment: .trailing) {
                            // Real speaker rail: lists the session's voices and lets the
                            // user name them. Shows an empty state until voices appear.
                            if showRail {
                                SpeakerRail(session: session, show: $showRail)
                                    .transition(.move(edge: .trailing).combined(with: .opacity))
                            }
                        }
                    rightPane
                }
                actionsRow
                if !session.status.isEmpty {
                    Text(session.status).font(.callout).foregroundStyle(.secondary)
                }
            }
            .padding(Theme.s8)
        }
        .animation(Theme.springGentle, value: showRail)
        .animation(Theme.easeSlow, value: session.recorder?.phase)
    }

    private var phase: RecorderPhase { session.recorder?.phase ?? .idle }

    /// Export the active segment's document: the formal KZ protocol when the Официальный
    /// segment is active, else the transcript-only draft.
    private func exportPDF() {
        if segment == .official {
            let meta = session.formalMeta
            let sections = FormalMapping.sections(from: session.proto)
            let org = meta.organization.trimmingCharacters(in: .whitespaces)
            let f = DateFormatter(); f.dateFormat = "yyyy-MM-dd"
            let name = "Протокол — \(org.isEmpty ? "без названия" : org) — \(f.string(from: meta.date)).pdf"
            PDFExport.export(
                FormalProtocolDocument(meta: meta, sections: sections, lang: meta.lang),
                suggestedName: name)
        } else {
            PDFExport.export(
                ProtocolPDFDocument(transcript: session.transcriptText, summary: session.summaryText),
                suggestedName: "Протокол — \(session.title).pdf")
        }
    }

    private func hhmmss(_ sec: Double) -> String {
        let s = Int(max(0, sec))
        return String(format: "%02d:%02d:%02d", s / 3600, (s % 3600) / 60, s % 60)
    }

    private func short(_ sec: Double) -> String {
        let s = Int(max(0, sec)); return String(format: "%02d:%02d", (s % 3600) / 60, s % 60)
    }

    // MARK: header
    private var header: some View {
        HStack(spacing: Theme.s4) {
            VStack(alignment: .leading, spacing: 0) {
                Text(session.title).font(.headline)
                Text("Сессия").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            typeBadge
        }
    }

    // MARK: record bar (morphs per recorder phase)
    @ViewBuilder private var recordBar: some View {
        switch phase {
        case .idle, .error: idleBar
        case .recording, .paused: liveBar
        case .finalizing: progressBar("Завершаю · определяю говорящих…")
        case .finalized: finishedBar
        }
    }

    private var idleBar: some View {
        HStack(spacing: Theme.s4) {
            Image(systemName: "doc.badge.plus").foregroundStyle(.tint)
            Text("Запишите встречу или выберите аудиофайл").foregroundStyle(.secondary)
            Spacer()
            Button { session.startRecording() } label: { Label("Запись", systemImage: "record.circle") }
                .buttonStyle(.glass).tint(.red).accessibilityIdentifier("btn.record")
            Button { session.importFile() } label: { Label("Выбрать файл", systemImage: "folder") }
                .buttonStyle(.glassProminent).accessibilityIdentifier("btn.pickFile")
        }
        .padding(Theme.s5).frame(maxWidth: .infinity, minHeight: 56)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.rBar))
    }

    private var liveBar: some View {
        let paused = phase == .paused
        let clock = paused ? "ПАУЗА" : hhmmss(session.recorder?.elapsedSec ?? 0)
        return GlassEffectContainer(spacing: Theme.s5) {
            HStack(spacing: Theme.s7) {
                RecIndicator(paused: paused, reduceMotion: false)
                Text(clock)
                    .font(.system(.title3, design: .monospaced).weight(.medium)).monospacedDigit()
                    .foregroundStyle(paused ? AnyShapeStyle(.secondary) : AnyShapeStyle(.primary))
                LevelMeter(active: !paused, reduceMotion: false, rms: session.recorder?.meterRMS ?? 0)
                Spacer()
                Button {
                    session.pauseResume()
                } label: {
                    Image(systemName: paused ? "play.fill" : "pause.fill")
                }.buttonStyle(.glass).accessibilityIdentifier("btn.pauseResume")
                Button {
                    Task { await session.stop() }
                } label: { Label("Стоп", systemImage: "stop.fill") }
                    .buttonStyle(.glass).tint(.red).accessibilityIdentifier("btn.stop")
                Button { withAnimation { showRail.toggle() } } label: {
                    Image(systemName: showRail ? "person.2.fill" : "person.2")
                }.buttonStyle(.glass).accessibilityIdentifier("btn.toggleSpeakers")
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
            Text("Запись завершена").foregroundStyle(.secondary)
            Spacer()
            Button {
                session.recorder = nil
                session.startRecording()
            } label: { Label("Новая запись", systemImage: "record.circle") }
                .buttonStyle(.glass)
                .accessibilityIdentifier("btn.newRecordingAfterFinish")
        }
        .padding(Theme.s5).frame(maxWidth: .infinity, minHeight: 56)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.rBar))
    }

    private var typeBadge: some View {
        let type = MeetingType(rawValue: session.meetingType ?? "") ?? .detecting
        return HStack(spacing: Theme.s2) {
            Image(systemName: type.symbol).font(.caption2)
            Text(session.meetingType ?? "определяется…").font(.caption.weight(.medium))
        }
        .padding(.horizontal, Theme.s4).padding(.vertical, Theme.s2)
        .glassEffect(.regular, in: .capsule)
        .accessibilityIdentifier("badge.meetingType")
    }

    // MARK: transcript
    private var transcriptPane: some View {
        VStack(alignment: .leading, spacing: Theme.s3) {
            Text("Транскрипт").font(.headline)
            ScrollView {
                VStack(alignment: .leading, spacing: Theme.s3) {
                    if let live = session.liveTranscriptOrFinal {
                        liveTranscriptBody(live)          // real engine output
                    } else if !session.transcriptText.isEmpty {
                        finalTranscriptBody(session.transcriptText)
                    } else {
                        emptyTranscriptState
                    }
                }
                .font(.system(.body, design: .monospaced))
                .padding(Theme.s5)
            }
            .frame(maxHeight: .infinity)
        }
        .padding(Theme.s5).frame(maxWidth: .infinity, maxHeight: .infinity)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.rPane))
    }

    private var emptyTranscriptState: some View {
        VStack(spacing: Theme.s4) {
            Image(systemName: "text.bubble").font(.largeTitle).foregroundStyle(.tertiary)
            Text("Здесь появится расшифровка").foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(.vertical, Theme.s9)
        .accessibilityIdentifier("transcript.empty")
    }

    /// Render the live engine's transcript: sealed `settled` lines (primary) + the
    /// in-progress `interim` chunk (secondary), with a divider where the voice changed.
    @ViewBuilder private func liveTranscriptBody(_ t: LiveTranscript) -> some View {
        ForEach(t.settled) { line in
            if line.voiceChanged { dividerRow }
            (Text("[\(short(line.startSec))] ").foregroundStyle(.tertiary)
             + Text("\(session.displayName(for: line.voice)): ").foregroundStyle(.tint)
             + Text(line.text).foregroundStyle(.primary))
                .frame(maxWidth: .infinity, alignment: .leading)
                .id(line.id)
        }
        if !t.interim.isEmpty {
            (Text("… ").foregroundStyle(.tertiary) + Text(t.interim).foregroundStyle(.secondary))
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    /// Render the finalized/imported transcript text, one line per `\n`, substituting the
    /// display name for the raw voice tag (`[ts] TAG: text` → `[ts] Name: text`).
    @ViewBuilder private func finalTranscriptBody(_ text: String) -> some View {
        let lines = text.split(whereSeparator: \.isNewline).map(String.init)
        ForEach(Array(lines.enumerated()), id: \.offset) { _, line in
            Text(withDisplayName(line))
                .foregroundStyle(.primary)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    /// Replace the voice tag in a `[ts] TAG: text` line with its display name, leaving the
    /// timestamp + text untouched. Lines without the expected shape pass through verbatim.
    private func withDisplayName(_ line: String) -> String {
        guard let close = line.firstIndex(of: "]") else { return line }
        let afterClose = line.index(after: close)
        let rest = line[afterClose...]
        guard let colon = rest.firstIndex(of: ":") else { return line }
        let rawTag = rest[rest.startIndex..<colon].trimmingCharacters(in: .whitespaces)
        guard !rawTag.isEmpty else { return line }
        let name = session.displayName(for: rawTag)
        guard name != rawTag else { return line }
        let prefix = line[line.startIndex...close]        // "[ts]"
        let tail = rest[colon...]                          // ": text"
        return "\(prefix) \(name)\(tail)"
    }

    private var dividerRow: some View {
        HStack { Rectangle().fill(.quaternary).frame(height: 1)
            Text("голос сменился").font(.caption2).foregroundStyle(.tertiary).fixedSize()
            Rectangle().fill(.quaternary).frame(height: 1) }
    }

    // MARK: right pane — 3 segments
    private var rightPane: some View {
        VStack(alignment: .leading, spacing: Theme.s4) {
            Picker("", selection: $segment) {
                ForEach(Segment.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }.pickerStyle(.segmented).labelsHidden()
                .accessibilityIdentifier("picker.rightPaneSegment")
            ScrollView {
                Group {
                    switch segment {
                    case .proto: ProtocolBody(doc: session.proto, busy: session.protocolBusy)
                    case .summary: summaryBody
                    case .official: OfficialProtocolView(session: session)
                    }
                }
                .transition(.opacity.combined(with: .move(edge: .trailing)))
            }
            .frame(maxHeight: .infinity)
            .animation(Theme.easeSlow, value: segment)
        }
        .padding(Theme.s5).frame(maxWidth: .infinity, maxHeight: .infinity)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.rPane))
    }

    @ViewBuilder private var summaryBody: some View {
        if session.summaryBusy {
            HStack(spacing: Theme.s2) {
                ProgressView().controlSize(.small)
                Text("Саммари через codex…").font(.callout).foregroundStyle(.secondary)
            }.frame(maxWidth: .infinity, alignment: .leading)
        } else if !session.summaryText.isEmpty {
            Text(session.summaryText)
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
                .accessibilityIdentifier("summary.empty")
        }
    }

    // MARK: actions
    private var actionsRow: some View {
        HStack(spacing: Theme.s5) {
            Spacer()
            GlassEffectContainer(spacing: Theme.s5) {
                HStack(spacing: Theme.s5) {
                    Button { Task { await session.summarize() } } label: { Label("Саммари", systemImage: "sparkles") }
                        .buttonStyle(.glassProminent).accessibilityIdentifier("btn.summary")
                    Button { exportPDF() } label: {
                        Label(segment == .official ? "Экспорт официального" : "Экспорт PDF",
                              systemImage: "arrow.down.doc")
                    }
                        .buttonStyle(.glass).accessibilityIdentifier("btn.exportPDF")
                }
            }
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
    /// Real mic amplitude (0…~1) from `SessionRecorder.meterRMS`; 0 ⇒ purely synthetic motion.
    var rms: Float = 0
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
        // Scale the synthetic wave by the real mic amplitude so the meter responds to
        // actual loudness; clamp so a hot/quiet signal still reads. rms == 0 keeps the
        // lively idle animation (e.g. NullASR / no signal yet).
        let amp = rms > 0 ? Double(min(1, rms * 12)) : 1
        let v = (sin(t * 6 + Double(i) * 0.7) + 1) / 2 * ((sin(t * 2.3 + Double(i)) * 0.5) + 0.5)
        return 6 + CGFloat(v * amp) * 22
    }
}
