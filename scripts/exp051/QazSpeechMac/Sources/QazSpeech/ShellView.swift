import SwiftUI

struct ShellView: View {
    @State private var store = Store()
    /// The detail pane is driven by ONE MeetingSession at a time — the session whose row
    /// is selected in the list. Selecting another row rebuilds `current` from its durable
    /// `SessionData` (`.onChange` below), so the detail always shows THAT session's content.
    @State private var current = MeetingSession()

    var body: some View {
        NavigationSplitView {
            sidebar.navigationSplitViewColumnWidth(min: 190, ideal: 210)
        } content: {
            sessions.navigationSplitViewColumnWidth(min: 240, ideal: 270)
        } detail: {
            MeetingDetailView(session: current)
                .id(current.sessionID)   // force a clean detail when the session swaps
                .navigationSplitViewColumnWidth(min: 620, ideal: 820)
        }
        .frame(minWidth: 1100, minHeight: 680)
        .onAppear { syncCurrent() }
        .onChange(of: store.selectedSessionID) { _, _ in syncCurrent() }
    }

    /// Rebuild `current` from the selected session's durable record so the detail shows
    /// its restored transcript/protocol/summary. No selection ⇒ keep an empty session.
    private func syncCurrent() {
        guard let id = store.selectedSessionID, let data = store.session(id) else { return }
        if current.sessionID != id {
            current = MeetingSession(data: data, store: store)
        }
    }

    // MARK: - new session helpers
    private func newRecording() {
        let data = store.addSession(source: .live, into: store.selectedProjectID)
        current = MeetingSession(data: data, store: store)
    }

    private func importSession() {
        let data = store.addSession(source: .file, into: store.selectedProjectID)
        let session = MeetingSession(data: data, store: store)
        current = session
        session.importFile()   // open the file picker straight into the fresh session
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
                            Text("\(sessionCount(p.id)) сессий").font(.caption).foregroundStyle(.secondary)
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

    /// Live count of sessions owned by a project.
    private func sessionCount(_ projectID: UUID) -> Int {
        store.sessions.filter { $0.projectID == projectID }.count
    }

    /// Sessions for the selected project; with nothing selected, show everything.
    private var visibleSessions: [SessionData] {
        guard let pid = store.selectedProjectID else { return store.sessions }
        return store.sessions.filter { $0.projectID == pid }
    }

    // MARK: content — Сессии
    private var sessions: some View {
        List(selection: $store.selectedSessionID) {
            ForEach(visibleSessions) { s in
                HStack(spacing: Theme.s3) {
                    Image(systemName: symbol(for: s)).foregroundStyle(tint(for: s)).frame(width: 18)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(s.title)
                        Text(meta(for: s)).font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                }
                .frame(minHeight: 44).tag(s.id)
            }
        }
        .navigationTitle("Сессии")
        .safeAreaInset(edge: .top) {
            HStack(spacing: Theme.s3) {
                Button { newRecording() } label: { Label("Новая запись", systemImage: "mic") }
                    .buttonStyle(.glassProminent)
                    .accessibilityIdentifier("btn.newRecording")
                Button { importSession() } label: { Label("Импорт", systemImage: "doc.badge.plus") }
                    .buttonStyle(.glass)
                    .accessibilityIdentifier("btn.importFile")
                Spacer()
            }.padding(Theme.s3)
        }
    }

    // MARK: - row rendering
    private func symbol(for s: SessionData) -> String {
        if !s.summaryText.isEmpty { return "text.alignleft" }
        if !s.proto.isEmpty { return "doc.badge.ellipsis" }
        if !s.transcriptText.isEmpty { return "text.alignleft" }
        return "record.circle"
    }

    private func tint(for s: SessionData) -> Color {
        s.formalFinalized ? .accentColor : (s.transcriptText.isEmpty ? .red : .secondary)
    }

    private func meta(for s: SessionData) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "ru_RU")
        f.dateFormat = "d MMM · HH:mm"
        let when = f.string(from: s.createdAt)
        let state = s.transcriptText.isEmpty ? "новая" : (s.summaryText.isEmpty ? "расшифровано" : "саммари")
        return "\(when) · \(state)"
    }
}
