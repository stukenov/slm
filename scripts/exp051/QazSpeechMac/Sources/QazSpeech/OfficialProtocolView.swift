import SwiftUI

// KZ legally-significant Официальный протокол — editable rendering (prototype, static).
struct OfficialProtocolView: View {
    @State private var lang = "Рус"
    @State private var showReq = true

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
            pill("Черновик", "doc.badge.ellipsis", .orange)
            Spacer()
            Picker("", selection: $lang) { Text("Рус").tag("Рус"); Text("Қаз").tag("Қаз"); Text("Оба").tag("Оба") }
                .pickerStyle(.segmented).fixedSize().labelsHidden()
        }
    }

    private var requisitesForm: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            Button { withAnimation { showReq.toggle() } } label: {
                Label("Реквизиты", systemImage: showReq ? "chevron.down" : "chevron.right")
                    .font(.subheadline.weight(.semibold))
            }.buttonStyle(.plain)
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
                Button { } label: { Text("Сформировать официальный") }.buttonStyle(.glass).controlSize(.small)
                Button { } label: { Text("Пересобрать") }.buttonStyle(.glass).controlSize(.small)
                Button { } label: { Label("Финализировать", systemImage: "checkmark.seal") }
                    .buttonStyle(.glass).controlSize(.small)
                Button { } label: { Text("Версии") }.buttonStyle(.glass).controlSize(.small)
            }
            Text("🔒 — отредактировано вручную (codex не перезапишет) · ✎ codex — сгенерировано, можно править")
                .font(.caption2).foregroundStyle(.tertiary)
        }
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
