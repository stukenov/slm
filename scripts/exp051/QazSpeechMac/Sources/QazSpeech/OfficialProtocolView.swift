import SwiftUI

// MARK: - Formal document state (in-memory)

enum FormalStatus { case draft, finalSigned }

@MainActor
@Observable
final class FormalDoc {
    var status: FormalStatus = .draft
    var generated = false
    var rebuildCount = 0
    var versions: [String] = []
    var showVersions = false

    /// "Сформировать официальный" — mark the document generated.
    func generate() {
        generated = true
        appendVersion("Сформировано")
    }

    /// "Пересобрать" — re-mark generated and bump a subtle counter.
    func rebuild() {
        generated = true
        rebuildCount += 1
        appendVersion("Пересобрано")
    }

    /// "Финализировать" / "Снять финализацию" — flip status and record a version.
    func finalize() {
        status = .finalSigned
        appendVersion("Финализирован")
    }

    func unfinalize() {
        status = .draft
        appendVersion("Финализация снята")
    }

    private func appendVersion(_ label: String) {
        let f = DateFormatter()
        f.locale = Locale(identifier: "ru_RU")
        f.dateFormat = "d MMM HH:mm:ss"
        versions.insert("\(label) — \(f.string(from: Date()))", at: 0)
    }
}

// KZ legally-significant Официальный протокол — editable rendering (prototype, static).
struct OfficialProtocolView: View {
    @State private var lang = "Рус"
    @State private var showReq = true
    @State private var doc = FormalDoc()
    @State private var confirmFinalize = false

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s5) {
            statusRow
            requisitesForm
            Divider()
            skeleton
            Divider()
            actions
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var statusRow: some View {
        HStack {
            switch doc.status {
            case .draft:
                pill("Черновик", "doc.badge.ellipsis", .orange)
            case .finalSigned:
                pill("Подписан", "checkmark.seal.fill", .accentColor)
            }
            if doc.rebuildCount > 0 {
                Text("· пересобран ×\(doc.rebuildCount)")
                    .font(.caption2).foregroundStyle(.tertiary)
            }
            Spacer()
            Picker("", selection: $lang) { Text("Рус").tag("Рус"); Text("Қаз").tag("Қаз"); Text("Оба").tag("Оба") }
                .pickerStyle(.segmented).fixedSize().labelsHidden()
                .accessibilityIdentifier("picker.formalLang")
        }
    }

    private var requisitesForm: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            Button { withAnimation { showReq.toggle() } } label: {
                Label("Реквизиты", systemImage: showReq ? "chevron.down" : "chevron.right")
                    .font(.subheadline.weight(.semibold))
            }.buttonStyle(.plain)
                .accessibilityIdentifier("btn.formalToggleRequisites")
            if showReq {
                grid("Организация", "АО «КазТрансСтрой»")
                HStack { grid("№", "14"); grid("Дата", "31.05.2026"); grid("Место", "Алматы") }
                grid("Вид заседания", "Заседание проектного комитета")
                HStack { grid("Председатель", "Динара Қ."); grid("Секретарь", "Асхат Н.") }
                HStack { grid("Присутствовали", "4 чел."); grid("Язык", "Русский") }
            }
        }
        .padding(Theme.s4).glassEffect(.regular, in: .rect(cornerRadius: Theme.rCard))
    }

    private var skeleton: some View {
        VStack(alignment: .leading, spacing: Theme.s4) {
            VStack(spacing: 2) {
                Text("ПРОТОКОЛ").font(.headline.weight(.bold))
                Text("Алматы · «31» мая 2026 г. · № 14").font(.caption).foregroundStyle(.secondary)
                Text("Заседание проектного комитета").font(.callout)
            }.frame(maxWidth: .infinity)

            kv("Председатель", "Динара Қ.")
            kv("Секретарь", "Асхат Н.")
            (Text("Присутствовали: ").foregroundStyle(.secondary)
             + Text("4 чел. — Динара Қ. (рук. отдела), Асхат Н., …") + lockPip)
                .font(.callout).frame(maxWidth: .infinity, alignment: .leading)

            heading("ПОВЕСТКА ДНЯ")
            agenda("1.", "О переносе релиза.", "Докладчик — Динара Қ., рук. отдела.")
            agenda("2.", "О смете подрядчика.", "Докладчик — Асхат Н.")

            question1
            signatures
        }
    }

    private var question1: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            Text("── По вопросу 1 ──").font(.caption).foregroundStyle(.tertiary)
            label("СЛУШАЛИ:", "Динара Қ. — о необходимости переноса релиза на Q3…", codex: true)
            label("ВЫСТУПИЛИ:", "Асхат Н. — о рисках для бюджета.", codex: false)
            Text("ПОСТАНОВИЛИ:").font(.callout.weight(.semibold))
            (Text("   1.1. Перенести релиз на Q3. Ответственный — Динара Қ., срок — 06.06. ") + lockPip)
                .font(.callout).frame(maxWidth: .infinity, alignment: .leading)
            HStack(spacing: Theme.s2) {
                Text("   1.2. Утвердить бюджет после оценки сметы.").font(.callout)
                Text("↻ codex предлагает…").font(.caption2).foregroundStyle(.tint)
            }
            Text("Голосование: «за» — 4, «против» — 0, «воздержались» — 0.")
                .font(.callout).foregroundStyle(.secondary)
        }
    }

    private var signatures: some View {
        VStack(alignment: .leading, spacing: Theme.s4) {
            sig("Председатель", "Д. Қ.")
            sig("Секретарь", "А. Н.")
        }.padding(.top, Theme.s4)
    }

    private var actions: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            HStack(spacing: Theme.s3) {
                Button { withAnimation(Theme.easeStandard) { doc.generate() } } label: {
                    Text("Сформировать официальный")
                }
                .buttonStyle(.glass).controlSize(.small)
                .accessibilityIdentifier("btn.formalGenerate")

                Button { withAnimation(Theme.easeStandard) { doc.rebuild() } } label: {
                    Text("Пересобрать")
                }
                .buttonStyle(.glass).controlSize(.small)
                .accessibilityIdentifier("btn.formalRebuild")

                finalizeButton

                Button { doc.showVersions = true } label: { Text("Версии") }
                    .buttonStyle(.glass).controlSize(.small)
                    .accessibilityIdentifier("btn.formalVersions")
            }
            if doc.generated {
                Text("✓ сформировано").font(.caption2).foregroundStyle(.secondary)
            }
            Text("🔒 — отредактировано вручную (codex не перезапишет) · ✎ codex — сгенерировано, можно править")
                .font(.caption2).foregroundStyle(.tertiary)
        }
        .confirmationDialog("Финализировать протокол?", isPresented: $confirmFinalize, titleVisibility: .visible) {
            Button("Финализировать") { withAnimation(Theme.easeStandard) { doc.finalize() } }
                .accessibilityIdentifier("btn.formalFinalizeConfirm")
            Button("Отмена", role: .cancel) { }
                .accessibilityIdentifier("btn.formalFinalizeCancel")
        } message: {
            Text("После финализации документ помечается как подписанный.")
        }
        .sheet(isPresented: $doc.showVersions) { versionsSheet }
    }

    @ViewBuilder private var finalizeButton: some View {
        switch doc.status {
        case .draft:
            Button { confirmFinalize = true } label: {
                Label("Финализировать", systemImage: "checkmark.seal")
            }
            .buttonStyle(.glass).controlSize(.small)
            .accessibilityIdentifier("btn.formalFinalize")
        case .finalSigned:
            Button { withAnimation(Theme.easeStandard) { doc.unfinalize() } } label: {
                Label("Снять финализацию", systemImage: "seal.slash")
            }
            .buttonStyle(.glass).controlSize(.small)
            .accessibilityIdentifier("btn.formalFinalize")
        }
    }

    private var versionsSheet: some View {
        VStack(alignment: .leading, spacing: Theme.s4) {
            HStack {
                Text("Версии").font(.headline)
                Spacer()
                Button("Готово") { doc.showVersions = false }.buttonStyle(.glass).controlSize(.small)
                    .accessibilityIdentifier("btn.formalVersionsDone")
            }
            if doc.versions.isEmpty {
                Text("пока нет версий").foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                List(Array(doc.versions.enumerated()), id: \.offset) { _, v in
                    Text(v).font(.callout)
                }
            }
        }
        .padding(Theme.s7)
        .frame(minWidth: 360, minHeight: 280)
    }

    // helpers
    private var lockPip: Text { Text("🔒").font(.caption2) }
    private func heading(_ s: String) -> some View {
        Text(s).font(.callout.weight(.bold)).frame(maxWidth: .infinity)
    }
    private func kv(_ k: String, _ v: String) -> some View {
        (Text("\(k) — ").foregroundStyle(.secondary) + Text(v)).font(.callout)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
    private func agenda(_ n: String, _ title: String, _ sub: String) -> some View {
        (Text("\(n) ").foregroundStyle(.tint) + Text(title) + Text("  \(sub)").foregroundStyle(.secondary))
            .font(.callout).frame(maxWidth: .infinity, alignment: .leading)
    }
    private func label(_ k: String, _ v: String, codex: Bool) -> some View {
        HStack(alignment: .top, spacing: Theme.s2) {
            Text(k).font(.callout.weight(.semibold))
            Text(v).font(.callout)
            if codex { Text("✎ codex").font(.caption2).foregroundStyle(.tint) }
            Spacer()
        }
    }
    private func sig(_ role: String, _ name: String) -> some View {
        HStack(spacing: Theme.s3) {
            Text(role).font(.callout)
            Rectangle().fill(.quaternary).frame(width: 160, height: 1).padding(.bottom, -3)
            Text(name).font(.callout).foregroundStyle(.secondary)
            Spacer()
        }
    }
    private func grid(_ k: String, _ v: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(k).font(.caption2).foregroundStyle(.secondary)
            Text(v).font(.caption)
        }.frame(maxWidth: .infinity, alignment: .leading)
    }
    private func pill(_ t: String, _ s: String, _ c: Color) -> some View {
        HStack(spacing: Theme.s1) { Image(systemName: s).font(.caption2); Text(t).font(.caption.weight(.medium)) }
            .padding(.horizontal, Theme.s3).padding(.vertical, Theme.s1)
            .foregroundStyle(c).glassEffect(.regular, in: .capsule)
    }
}
