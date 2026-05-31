import SwiftUI

struct ShellView: View {
    @State private var store = ProjectStore()
    /// One shared, real meeting session drives the detail pane. Per-session wiring
    /// (a session per selected list row) arrives with persistence later.
    @State private var session = MeetingSession()

    var body: some View {
        NavigationSplitView {
            sidebar.navigationSplitViewColumnWidth(min: 190, ideal: 210)
        } content: {
            sessions.navigationSplitViewColumnWidth(min: 240, ideal: 270)
        } detail: {
            MeetingDetailView(session: session)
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
}
