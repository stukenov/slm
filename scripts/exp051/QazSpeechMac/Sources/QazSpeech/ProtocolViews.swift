import SwiftUI

// Operational living протокол (right pane · Протокол tab)
struct ProtocolBody: View {
    let updating: Bool
    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s6) {
            section("О чём") {
                Text("Квартальный обзор: сдвиг релиза, маркетинг-бюджет и подрядчик.")
                    .foregroundStyle(.secondary)
            }
            section("Решения") {
                ForEach(Demo.decisions, id: \.self) { bullet($0) }
            }
            section("Поручения") {
                ForEach(Demo.actions) { actionRow($0) }
            }
            section("Открытые вопросы") {
                ForEach(Demo.openQuestions, id: \.self) { bullet($0) }
            }
            if updating {
                HStack(spacing: Theme.s2) {
                    ProgressView().controlSize(.small)
                    Text("обновляется…").font(.callout).foregroundStyle(.secondary)
                }.padding(.top, Theme.s1).transition(.opacity)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .animation(Theme.easeStandard, value: updating)
    }

    private func section<C: View>(_ title: String, @ViewBuilder _ content: () -> C) -> some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            Text(title).font(.subheadline.weight(.semibold)).foregroundStyle(.secondary)
            content()
        }.frame(maxWidth: .infinity, alignment: .leading)
    }

    private func bullet(_ s: String) -> some View {
        HStack(alignment: .top, spacing: Theme.s3) {
            Image(systemName: "circle.fill").font(.system(size: 5)).padding(.top, Theme.s2).foregroundStyle(.tint)
            Text(s).frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func actionRow(_ a: Demo.Action) -> some View {
        HStack(alignment: .top, spacing: Theme.s3) {
            Image(systemName: "arrowtriangle.right.fill").font(.system(size: 8)).padding(.top, 5).foregroundStyle(.tint)
            VStack(alignment: .leading, spacing: Theme.s1) {
                Text(a.task).frame(maxWidth: .infinity, alignment: .leading)
                HStack(spacing: Theme.s2) {
                    chip(a.who, "person.fill", tint: false)
                    chip(a.due ?? "срок не указан", "calendar", tint: a.due != nil)
                }
            }
        }
        .frame(minHeight: 44).contentShape(Rectangle())
    }

    private func chip(_ text: String, _ symbol: String, tint: Bool) -> some View {
        HStack(spacing: Theme.s1) { Image(systemName: symbol).font(.system(size: 9)); Text(text).font(.caption) }
            .padding(.horizontal, Theme.s3).padding(.vertical, 3)
            .glassEffect(tint ? .regular.tint(.accentColor.opacity(0.5)) : .regular, in: .capsule)
            .foregroundStyle(tint ? AnyShapeStyle(.primary) : AnyShapeStyle(.secondary))
    }
}

// Live speaker → name rail (slides over the transcript)
struct SpeakerRail: View {
    @Binding var show: Bool
    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s4) {
            HStack {
                Text("Говорящие").font(.headline)
                Spacer()
                Button { show = false } label: { Image(systemName: "xmark") }.buttonStyle(.glass).controlSize(.small)
                    .accessibilityIdentifier("btn.speakerRailClose")
            }
            ForEach(Demo.voices) { voiceRow($0) }
            Divider()
            Text("Из проекта:").font(.caption).foregroundStyle(.secondary)
            ForEach(Demo.roster, id: \.0) { r in
                HStack(spacing: Theme.s2) {
                    Image(systemName: "plus.circle").foregroundStyle(.tint)
                    Text("\(r.0) ").font(.callout) + Text("(\(r.1))").font(.caption).foregroundStyle(.secondary)
                    Spacer()
                }
            }
            Spacer()
            Text("Предварительно · уточнится после остановки записи")
                .font(.caption2).foregroundStyle(.tertiary)
        }
        .padding(Theme.s5)
        .frame(width: 300, alignment: .leading)
        .frame(maxHeight: .infinity, alignment: .top)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.rPane))
        .padding(Theme.s2)
    }

    private func voiceRow(_ v: Demo.Voice) -> some View {
        VStack(alignment: .leading, spacing: Theme.s1) {
            HStack(spacing: Theme.s2) {
                SpeakingDot(speaking: v.speaking)
                Text(v.tag).font(.callout.weight(.medium))
                Spacer()
                Text(v.named ? v.name : (v.speaking ? "Сейчас говорит" : v.name))
                    .font(.callout).foregroundStyle(v.named ? AnyShapeStyle(.primary) : AnyShapeStyle(.secondary))
            }
            if v.named {
                Text(v.role).font(.caption).foregroundStyle(.secondary).padding(.leading, 18)
            } else {
                HStack {
                    Text("[ Назначить… ]").font(.caption).foregroundStyle(.tint)
                    Spacer()
                }.padding(.leading, 18)
            }
        }
    }
}

struct SpeakingDot: View {
    let speaking: Bool
    @State private var pulse = false
    var body: some View {
        Circle().fill(speaking ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
            .frame(width: 8, height: 8)
            .scaleEffect(speaking && pulse ? 1.4 : 1.0)
            .onAppear { if speaking {
                withAnimation(.easeInOut(duration: 1.1).repeatForever(autoreverses: true)) { pulse = true } } }
    }
}
