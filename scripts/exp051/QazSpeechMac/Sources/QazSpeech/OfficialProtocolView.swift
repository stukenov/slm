import SwiftUI
import QazSpeechKit

// MARK: - Formal document state (in-memory)
//
// `FormalDoc` keeps the version log + the live "generated" flag. Финализация now lives on
// the session (`session.formalFinalized`) so it survives relaunch; this object syncs its
// status from there on each render.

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

// KZ legally-significant Официальный протокол — now rendered from the REAL `ProtocolDoc`
// via `FormalMapping`, with editable requisites bound to `session.formalMeta`.
struct OfficialProtocolView: View {
    @Bindable var session: MeetingSession

    @State private var showReq = true
    @State private var doc: FormalDoc
    @State private var confirmFinalize = false

    /// Default init — owns a fresh `FormalDoc` (`@State`).
    init(session: MeetingSession) {
        self.session = session
        _doc = State(initialValue: FormalDoc())
    }

    /// Test seam: inject a `FormalDoc` the caller holds a reference to, so view-level tests
    /// can tap the formal action buttons and observe the resulting state. `FormalDoc` is a
    /// reference type, so the injected instance IS the one the buttons mutate.
    init(session: MeetingSession, injectedDoc: FormalDoc) {
        self.session = session
        _doc = State(initialValue: injectedDoc)
    }

    /// The deterministic formal sections derived from the live protocol.
    private var sections: FormalSections { FormalMapping.sections(from: session.proto) }
    private var lang: FormalLang { session.formalMeta.lang }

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
        .onAppear { syncStatus() }
        .onChange(of: session.formalFinalized) { _, _ in syncStatus() }
    }

    /// Keep `FormalDoc.status` in sync with the persisted finalized flag.
    private func syncStatus() {
        doc.status = session.formalFinalized ? .finalSigned : .draft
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
            Picker("", selection: langBinding) {
                Text("Рус").tag("Рус"); Text("Қаз").tag("Қаз"); Text("Оба").tag("Оба")
            }
                .pickerStyle(.segmented).fixedSize().labelsHidden()
                .accessibilityIdentifier("picker.formalLang")
        }
    }

    /// Picker binding that writes through to the persisted `formalMeta`.
    private var langBinding: Binding<String> {
        Binding(
            get: { session.formalMeta.language },
            set: { session.formalMeta.language = $0; session.persist() }
        )
    }

    // MARK: requisites — editable, persisted

    private var requisitesForm: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            Button { withAnimation { showReq.toggle() } } label: {
                Label("Реквизиты", systemImage: showReq ? "chevron.down" : "chevron.right")
                    .font(.subheadline.weight(.semibold))
            }.buttonStyle(.plain)
                .accessibilityIdentifier("btn.formalToggleRequisites")
            if showReq {
                field("Организация", text: bind(\.organization), id: "field.formalOrg")
                HStack(spacing: Theme.s3) {
                    field("№", text: bind(\.number), id: "field.formalNumber")
                    dateField
                    field("Место", text: bind(\.place), id: "field.formalPlace")
                }
                field("Вид заседания", text: bind(\.bodyName), id: "field.formalBody")
                HStack(spacing: Theme.s3) {
                    field("Председатель", text: bind(\.chair), id: "field.formalChair")
                    field("Секретарь", text: bind(\.secretary), id: "field.formalSecretary")
                }
            }
        }
        .padding(Theme.s4).glassEffect(.regular, in: .rect(cornerRadius: Theme.rCard))
    }

    private var dateField: some View {
        VStack(alignment: .leading, spacing: 1) {
            Text("Дата").font(.caption2).foregroundStyle(.secondary)
            DatePicker("", selection: dateBinding, displayedComponents: .date)
                .labelsHidden().datePickerStyle(.field)
                .accessibilityIdentifier("field.formalDate")
        }.frame(maxWidth: .infinity, alignment: .leading)
    }

    private var dateBinding: Binding<Date> {
        Binding(
            get: { session.formalMeta.date },
            set: { session.formalMeta.date = $0; session.persist() }
        )
    }

    /// A persisted TextField bound to a `FormalMeta` field.
    private func field(_ title: String, text: Binding<String>, id: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(title).font(.caption2).foregroundStyle(.secondary)
            TextField(title, text: text)
                .textFieldStyle(.roundedBorder).font(.caption)
                .accessibilityIdentifier(id)
        }.frame(maxWidth: .infinity, alignment: .leading)
    }

    /// A binding into `session.formalMeta` that persists on every edit.
    private func bind(_ keyPath: WritableKeyPath<FormalMeta, String>) -> Binding<String> {
        Binding(
            get: { session.formalMeta[keyPath: keyPath] },
            set: { session.formalMeta[keyPath: keyPath] = $0; session.persist() }
        )
    }

    // MARK: skeleton — renders REAL data via FormalMapping + formalMeta

    @ViewBuilder private var skeleton: some View {
        if sections.isEmpty {
            emptyHint
        } else {
            VStack(alignment: .leading, spacing: Theme.s4) {
                VStack(spacing: 2) {
                    if !session.formalMeta.organization.isEmpty {
                        Text(session.formalMeta.organization).font(.caption).foregroundStyle(.secondary)
                    }
                    Text(heading(.protokol, lang)).font(.headline.weight(.bold))
                    Text(headerLine).font(.caption).foregroundStyle(.secondary)
                    if !session.formalMeta.bodyName.isEmpty {
                        Text(session.formalMeta.bodyName).font(.callout)
                    }
                }.frame(maxWidth: .infinity)

                if !session.formalMeta.chair.isEmpty {
                    kv(heading(.chair, lang), session.formalMeta.chair)
                }
                if !session.formalMeta.secretary.isEmpty {
                    kv(heading(.secretary, lang), session.formalMeta.secretary)
                }
                if !sections.present.isEmpty {
                    (Text("\(heading(.present, lang)): ").foregroundStyle(.secondary)
                     + Text("\(sections.present.count) — \(sections.present.joined(separator: ", "))"))
                        .font(.callout).frame(maxWidth: .infinity, alignment: .leading)
                }

                if !sections.agenda.isEmpty {
                    headingRow(heading(.agenda, lang))
                    ForEach(Array(sections.agenda.enumerated()), id: \.offset) { i, item in
                        agendaRow("\(i + 1).", item)
                    }
                }

                if !sections.slushali.isEmpty {
                    Text(heading(.slushali, lang) + ":").font(.callout.weight(.semibold))
                    ForEach(Array(sections.slushali.enumerated()), id: \.offset) { _, line in
                        Text("• " + line).font(.callout)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }

                if !sections.postanovili.isEmpty {
                    Text(heading(.postanovili, lang) + ":").font(.callout.weight(.semibold))
                    ForEach(Array(sections.postanovili.enumerated()), id: \.offset) { _, line in
                        Text(line).font(.callout)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }

                signatures
            }
            .accessibilityIdentifier("formal.skeleton")
        }
    }

    private var emptyHint: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            Text(heading(.protokol, lang)).font(.headline.weight(.bold))
                .frame(maxWidth: .infinity)
            Text("Сформируйте протокол из записи — официальный документ соберётся из решений и поручений встречи.")
                .font(.callout).foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(maxWidth: .infinity)
        .accessibilityIdentifier("formal.emptyHint")
    }

    /// «Место · date · № N» — drops empty parts.
    private var headerLine: String {
        var parts: [String] = []
        if !session.formalMeta.place.isEmpty { parts.append(session.formalMeta.place) }
        parts.append(dateString)
        if !session.formalMeta.number.isEmpty { parts.append("№ \(session.formalMeta.number)") }
        return parts.joined(separator: " · ")
    }

    private var dateString: String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "ru_RU")
        f.dateFormat = "«d» MMMM yyyy 'г.'"
        return f.string(from: session.formalMeta.date)
    }

    private var signatures: some View {
        VStack(alignment: .leading, spacing: Theme.s4) {
            sig(heading(.chair, lang), session.formalMeta.chair)
            sig(heading(.secretary, lang), session.formalMeta.secretary)
        }.padding(.top, Theme.s4)
    }

    // MARK: actions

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

                Button {
                    PDFExport.export(
                        FormalProtocolDocument(meta: session.formalMeta, sections: sections, lang: lang),
                        suggestedName: formalPDFName)
                } label: { Label("Экспорт PDF", systemImage: "arrow.down.doc") }
                    .buttonStyle(.glass).controlSize(.small)
                    .accessibilityIdentifier("btn.formalExportPDF")

                Button { doc.showVersions = true } label: { Text("Версии") }
                    .buttonStyle(.glass).controlSize(.small)
                    .accessibilityIdentifier("btn.formalVersions")
            }
            if doc.generated {
                Text("✓ сформировано").font(.caption2).foregroundStyle(.secondary)
            }
            Text("Документ собирается из решений и поручений встречи. Реквизиты можно править вручную.")
                .font(.caption2).foregroundStyle(.tertiary)
        }
        .confirmationDialog("Финализировать протокол?", isPresented: $confirmFinalize, titleVisibility: .visible) {
            Button("Финализировать") {
                withAnimation(Theme.easeStandard) {
                    doc.finalize()
                    session.formalFinalized = true
                    session.persist()
                }
            }
                .accessibilityIdentifier("btn.formalFinalizeConfirm")
            Button("Отмена", role: .cancel) { }
                .accessibilityIdentifier("btn.formalFinalizeCancel")
        } message: {
            Text("После финализации документ помечается как подписанный.")
        }
        .sheet(isPresented: $doc.showVersions) { versionsSheet }
    }

    /// Suggested filename — «Протокол — <org or 'без названия'> — <yyyy-MM-dd>.pdf».
    private var formalPDFName: String {
        let org = session.formalMeta.organization.trimmingCharacters(in: .whitespaces)
        let name = org.isEmpty ? "без названия" : org
        let f = DateFormatter(); f.dateFormat = "yyyy-MM-dd"
        return "Протокол — \(name) — \(f.string(from: session.formalMeta.date)).pdf"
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
            Button {
                withAnimation(Theme.easeStandard) {
                    doc.unfinalize()
                    session.formalFinalized = false
                    session.persist()
                }
            } label: {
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

    // MARK: helpers

    private func headingRow(_ s: String) -> some View {
        Text(s).font(.callout.weight(.bold)).frame(maxWidth: .infinity)
    }
    private func kv(_ k: String, _ v: String) -> some View {
        (Text("\(k) — ").foregroundStyle(.secondary) + Text(v)).font(.callout)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
    private func agendaRow(_ n: String, _ title: String) -> some View {
        (Text("\(n) ").foregroundStyle(.tint) + Text(title))
            .font(.callout).frame(maxWidth: .infinity, alignment: .leading)
    }
    private func sig(_ role: String, _ name: String) -> some View {
        HStack(spacing: Theme.s3) {
            Text(role).font(.callout)
            Rectangle().fill(.quaternary).frame(width: 160, height: 1).padding(.bottom, -3)
            Text(name).font(.callout).foregroundStyle(.secondary)
            Spacer()
        }
    }
    private func pill(_ t: String, _ s: String, _ c: Color) -> some View {
        HStack(spacing: Theme.s1) { Image(systemName: s).font(.caption2); Text(t).font(.caption.weight(.medium)) }
            .padding(.horizontal, Theme.s3).padding(.vertical, Theme.s1)
            .foregroundStyle(c).glassEffect(.regular, in: .capsule)
    }
}
