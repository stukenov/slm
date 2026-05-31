import SwiftUI

/// A4 KZ official-protocol PDF layout. Renders the bureaucratic «ПРОТОКОЛ» from the
/// editable `FormalMeta` requisites + the deterministic `FormalSections`. Headings honour
/// the chosen `FormalLang`. Designed for `PDFExport.export(...)` (black on white A4).
struct FormalProtocolDocument: View {
    let meta: FormalMeta
    let sections: FormalSections
    let lang: FormalLang

    private var dateString: String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "ru_RU")
        f.dateFormat = "«d» MMMM yyyy 'г.'"
        return f.string(from: meta.date)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            requisites
            if !sections.present.isEmpty { presentBlock }
            if !sections.agenda.isEmpty { agendaBlock }
            questionsBlock
            Spacer(minLength: 0)
            signatures
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color.white)
        .foregroundStyle(Color.black)
    }

    // MARK: header

    private var header: some View {
        VStack(spacing: 3) {
            if !meta.organization.isEmpty {
                Text(meta.organization)
                    .font(.system(size: 12, weight: .semibold))
                    .frame(maxWidth: .infinity)
            }
            Text(heading(.protokol, lang))
                .font(.system(size: 18, weight: .bold))
                .frame(maxWidth: .infinity)
            Text(headerLine)
                .font(.system(size: 11))
                .frame(maxWidth: .infinity)
            if !meta.bodyName.isEmpty {
                Text(meta.bodyName)
                    .font(.system(size: 12))
                    .frame(maxWidth: .infinity)
            }
        }
    }

    /// «Место · date · № N» — drops empty parts gracefully.
    private var headerLine: String {
        var parts: [String] = []
        if !meta.place.isEmpty { parts.append(meta.place) }
        parts.append(dateString)
        if !meta.number.isEmpty { parts.append("№ \(meta.number)") }
        return parts.joined(separator: " · ")
    }

    // MARK: requisites (chair / secretary)

    @ViewBuilder private var requisites: some View {
        VStack(alignment: .leading, spacing: 4) {
            if !meta.chair.isEmpty {
                kv(heading(.chair, lang), meta.chair)
            }
            if !meta.secretary.isEmpty {
                kv(heading(.secretary, lang), meta.secretary)
            }
        }
    }

    private var presentBlock: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("\(heading(.present, lang)) (\(sections.present.count)):")
                .font(.system(size: 11, weight: .semibold))
            Text(sections.present.joined(separator: ", "))
                .font(.system(size: 11))
        }
    }

    // MARK: agenda

    private var agendaBlock: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(heading(.agenda, lang))
                .font(.system(size: 12, weight: .bold))
                .frame(maxWidth: .infinity)
            ForEach(Array(sections.agenda.enumerated()), id: \.offset) { i, item in
                Text("\(i + 1). \(item)")
                    .font(.system(size: 11))
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    // MARK: per-question СЛУШАЛИ / ПОСТАНОВИЛИ

    private var questionsBlock: some View {
        VStack(alignment: .leading, spacing: 6) {
            if !sections.slushali.isEmpty {
                Text(heading(.slushali, lang) + ":")
                    .font(.system(size: 11, weight: .semibold))
                ForEach(Array(sections.slushali.enumerated()), id: \.offset) { _, line in
                    Text("• " + line)
                        .font(.system(size: 11))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            if !sections.postanovili.isEmpty {
                Text(heading(.postanovili, lang) + ":")
                    .font(.system(size: 11, weight: .semibold))
                ForEach(Array(sections.postanovili.enumerated()), id: \.offset) { _, line in
                    Text(line)
                        .font(.system(size: 11))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
    }

    // MARK: signatures

    private var signatures: some View {
        VStack(alignment: .leading, spacing: 18) {
            sigLine(heading(.chair, lang), meta.chair)
            sigLine(heading(.secretary, lang), meta.secretary)
        }
    }

    private func sigLine(_ role: String, _ name: String) -> some View {
        HStack(spacing: 10) {
            Text(role).font(.system(size: 11))
            Rectangle().fill(Color.black.opacity(0.5))
                .frame(width: 180, height: 0.7)
                .padding(.bottom, -2)
            Text(name).font(.system(size: 11))
            Spacer(minLength: 0)
        }
    }

    private func kv(_ k: String, _ v: String) -> some View {
        (Text("\(k): ").font(.system(size: 11, weight: .semibold)) + Text(v).font(.system(size: 11)))
            .frame(maxWidth: .infinity, alignment: .leading)
    }
}
