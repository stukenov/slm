import SwiftUI

struct ShellView: View {
    @State private var scene: DemoScene = Demo.scenes[0]
    @State private var store = ProjectStore()

    var body: some View {
        NavigationSplitView {
            sidebar.navigationSplitViewColumnWidth(min: 190, ideal: 210)
        } content: {
            sessions.navigationSplitViewColumnWidth(min: 240, ideal: 270)
        } detail: {
            MeetingDetailView(scene: $scene)
                .overlay(alignment: .bottomLeading) { galleryPicker }
                .navigationSplitViewColumnWidth(min: 620, ideal: 820)
        }
        .frame(minWidth: 1100, minHeight: 680)
    }

    // MARK: sidebar — Проекты
    private var sidebar: some View {
        List(selection: $store.selectedProjectID) {
            Section {
                ForEach(Demo.smartLists, id: \.0) { item in
                    Label(item.0, systemImage: item.1).foregroundStyle(.secondary)
                }
            }
            Section("Проекты") {
                ForEach(store.projects) { p in
                    Label {
                        VStack(alignment: .leading, spacing: 0) {
                            Text(p.name).lineLimit(1)
                            Text("\(p.sessions) сессий").font(.caption).foregroundStyle(.secondary)
                        }
                    } icon: { Image(systemName: p.icon) }
                    .tag(p.id)
                }
            }
        }
        .navigationTitle("Проекты")
        .safeAreaInset(edge: .bottom) {
            Button { store.addProject() } label: { Label("Новый проект", systemImage: "plus") }
                .buttonStyle(.glass).padding(Theme.s3)
                .accessibilityIdentifier("btn.newProject")
        }
    }

    // MARK: content — Сессии
    private var sessions: some View {
        List(selection: $store.selectedSessionID) {
            ForEach(store.sessions) { s in
                HStack(spacing: Theme.s3) {
                    Image(systemName: s.symbol).foregroundStyle(tintFor(s.tint)).frame(width: 18)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(s.title)
                        Text(s.meta).font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                }
                .frame(minHeight: 44).tag(s.id)
            }
        }
        .navigationTitle("АО «КазТрансСтрой»")
        .safeAreaInset(edge: .top) {
            HStack(spacing: Theme.s3) {
                Button { store.addSession(source: .live) } label: { Label("Новая запись", systemImage: "mic") }
                    .buttonStyle(.glassProminent)
                    .accessibilityIdentifier("btn.newRecording")
                Button { store.addSession(source: .file) } label: { Label("Импорт", systemImage: "doc.badge.plus") }
                    .buttonStyle(.glass)
                    .accessibilityIdentifier("btn.importFile")
                Spacer()
            }.padding(Theme.s3)
        }
    }

    private func tintFor(_ t: Demo.SessionTint) -> Color {
        switch t { case .live: .red; case .draft: .orange; case .final: .accentColor; case .neutral: .secondary }
    }

    // MARK: debug gallery picker
    private var galleryPicker: some View {
        HStack(spacing: Theme.s3) {
            Image(systemName: "rectangle.3.group").foregroundStyle(.secondary)
            Menu(scene.title) {
                ForEach(Demo.scenes) { s in
                    Button(s.title) { withAnimation(Theme.easeSlow) { scene = s.withMotion(scene.reduceMotion) } }
                        .accessibilityIdentifier("btn.galleryScene.\(s.id)")
                }
            }.fixedSize()
                .accessibilityIdentifier("menu.galleryScene")
            Divider().frame(height: 16)
            Toggle("Reduce Motion", isOn: Binding(
                get: { scene.reduceMotion },
                set: { scene.reduceMotion = $0 })).toggleStyle(.switch).controlSize(.mini)
                .accessibilityIdentifier("toggle.reduceMotion")
        }
        .font(.caption)
        .padding(.horizontal, Theme.s4).padding(.vertical, Theme.s2)
        .glassEffect(.regular, in: .capsule)
        .padding(Theme.s4)
    }
}

extension DemoScene {
    func withMotion(_ rm: Bool) -> DemoScene { var c = self; c.reduceMotion = rm; return c }
}
