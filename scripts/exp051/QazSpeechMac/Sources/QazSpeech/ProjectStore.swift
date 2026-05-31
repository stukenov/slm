import SwiftUI

// MARK: - Mutable model structs
//
// `Demo.Project` / `Demo.Session` use `let` fields (and `let id = UUID()`), which
// blocks the in-place mutation the wired-up buttons need (e.g. bumping a project's
// session count, or letting selection drive newest-first insertion). So we mirror
// them with light mutable structs here and seed from the existing Demo arrays — the
// sidebar / sessions rows keep rendering exactly the same fields.

struct ProjectItem: Identifiable, Hashable {
    let id: UUID
    var name: String
    var icon: String
    var sessions: Int

    init(id: UUID = UUID(), name: String, icon: String, sessions: Int) {
        self.id = id
        self.name = name
        self.icon = icon
        self.sessions = sessions
    }

    init(_ p: Demo.Project) {
        self.id = p.id
        self.name = p.name
        self.icon = p.icon
        self.sessions = p.sessions
    }
}

struct SessionItem: Identifiable, Hashable {
    let id: UUID
    var title: String
    var meta: String
    var status: String
    var symbol: String
    var tint: Demo.SessionTint
    var projectID: UUID?

    init(id: UUID = UUID(), title: String, meta: String, status: String,
         symbol: String, tint: Demo.SessionTint, projectID: UUID? = nil) {
        self.id = id
        self.title = title
        self.meta = meta
        self.status = status
        self.symbol = symbol
        self.tint = tint
        self.projectID = projectID
    }

    init(_ s: Demo.Session, projectID: UUID? = nil) {
        self.id = s.id
        self.title = s.title
        self.meta = s.meta
        self.status = s.status
        self.symbol = s.symbol
        self.tint = s.tint
        self.projectID = projectID
    }
}

enum SessionSource { case live, file }

// MARK: - Store

@MainActor
@Observable
final class ProjectStore {
    var projects: [ProjectItem]
    var sessions: [SessionItem]
    var selectedProjectID: ProjectItem.ID?
    var selectedSessionID: SessionItem.ID?

    private var newProjectCount = 0
    private var liveCount = 0
    private var importCount = 0

    init() {
        // Seed from the existing Demo data so the UI looks the same initially.
        let seededProjects = Demo.projects.map(ProjectItem.init)
        projects = seededProjects
        // Sessions in the prototype are a flat list; attach them to the first
        // project so the count stays consistent if more are added.
        let firstProjectID = seededProjects.first?.id
        sessions = Demo.sessions.map { SessionItem($0, projectID: firstProjectID) }
        selectedProjectID = seededProjects.first?.id
        selectedSessionID = sessions.first?.id
    }

    /// Appends a new project ("Новый проект N") and selects it.
    func addProject() {
        newProjectCount += 1
        let project = ProjectItem(name: "Новый проект \(newProjectCount)",
                                  icon: "folder", sessions: 0)
        projects.append(project)
        selectedProjectID = project.id
    }

    /// Appends a new session to the selected project (or an always-present
    /// "Без проекта" bucket), newest first, and selects it.
    func addSession(source: SessionSource) {
        let title: String
        let symbol: String
        let tint: Demo.SessionTint
        let status: String
        switch source {
        case .live:
            liveCount += 1
            title = "Новая запись \(liveCount)"
            symbol = "record.circle"
            tint = .live
            status = "идёт запись"
        case .file:
            importCount += 1
            title = "Импорт \(importCount)"
            symbol = "doc.badge.plus"
            tint = .neutral
            status = "импортировано"
        }

        let targetProjectID = resolvedTargetProjectID()
        let session = SessionItem(title: title,
                                  meta: Self.timestampMeta(),
                                  status: status,
                                  symbol: symbol,
                                  tint: tint,
                                  projectID: targetProjectID)
        sessions.insert(session, at: 0) // newest first
        selectedSessionID = session.id
        bumpSessionCount(for: targetProjectID)
    }

    // MARK: - Helpers

    /// Returns the selected project's ID, falling back to an always-present
    /// "Без проекта" bucket project (created on demand) when nothing is selected.
    private func resolvedTargetProjectID() -> UUID {
        if let id = selectedProjectID, projects.contains(where: { $0.id == id }) {
            return id
        }
        if let bucket = projects.first(where: { $0.name == "Без проекта" }) {
            return bucket.id
        }
        let bucket = ProjectItem(name: "Без проекта", icon: "tray", sessions: 0)
        projects.append(bucket)
        selectedProjectID = bucket.id
        return bucket.id
    }

    private func bumpSessionCount(for projectID: UUID) {
        guard let idx = projects.firstIndex(where: { $0.id == projectID }) else { return }
        projects[idx].sessions += 1
    }

    private static func timestampMeta() -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "ru_RU")
        f.dateFormat = "d MMM · HH:mm"
        return "\(f.string(from: Date())) · новая"
    }
}
