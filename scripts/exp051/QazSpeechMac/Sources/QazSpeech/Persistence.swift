import Foundation
import QazSpeechKit

// MARK: - Persisted models
//
// Only TEXT artifacts persist — never audio. A session's durable state is its
// transcript, the operational `ProtocolDoc`, the prose summary, the speaker-name
// overlay, and a single formal-finalized flag. The live engine (`SessionRecorder`),
// mic permission, and codex work dirs are all rebuilt at runtime and never saved.

/// Where a session came from — drives the default title only.
enum SessionSource { case live, file }

/// Durable per-session record. `Codable` so the whole `Store` can round-trip through
/// one JSON file. Defaults make a fresh session empty.
struct SessionData: Codable, Identifiable, Hashable {
    var id: UUID
    var title: String
    var createdAt: Date
    var projectID: UUID?
    var transcriptText: String
    var proto: ProtocolDoc
    var summaryText: String
    var speakerNames: [String: String]
    var formalFinalized: Bool
    /// Editable bureaucratic requisites for the official protocol. Optional on disk so old
    /// store.json files (written before formal requisites existed) still decode.
    var formalMeta: FormalMeta

    init(id: UUID = UUID(),
         title: String = "Новая запись",
         createdAt: Date = Date(),
         projectID: UUID? = nil,
         transcriptText: String = "",
         proto: ProtocolDoc = .empty,
         summaryText: String = "",
         speakerNames: [String: String] = [:],
         formalFinalized: Bool = false,
         formalMeta: FormalMeta = FormalMeta()) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.projectID = projectID
        self.transcriptText = transcriptText
        self.proto = proto
        self.summaryText = summaryText
        self.speakerNames = speakerNames
        self.formalFinalized = formalFinalized
        self.formalMeta = formalMeta
    }

    private enum CodingKeys: String, CodingKey {
        case id, title, createdAt, projectID, transcriptText, proto, summaryText
        case speakerNames, formalFinalized, formalMeta
    }

    /// Tolerant decode: `formalMeta` (and `formalFinalized`) default when absent so files
    /// written before formal requisites existed still load.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        title = try c.decode(String.self, forKey: .title)
        createdAt = try c.decode(Date.self, forKey: .createdAt)
        projectID = try c.decodeIfPresent(UUID.self, forKey: .projectID)
        transcriptText = try c.decodeIfPresent(String.self, forKey: .transcriptText) ?? ""
        proto = try c.decodeIfPresent(ProtocolDoc.self, forKey: .proto) ?? .empty
        summaryText = try c.decodeIfPresent(String.self, forKey: .summaryText) ?? ""
        speakerNames = try c.decodeIfPresent([String: String].self, forKey: .speakerNames) ?? [:]
        formalFinalized = try c.decodeIfPresent(Bool.self, forKey: .formalFinalized) ?? false
        formalMeta = try c.decodeIfPresent(FormalMeta.self, forKey: .formalMeta) ?? FormalMeta()
    }
}

/// Durable project record (sidebar row).
struct ProjectData: Codable, Identifiable, Hashable {
    var id: UUID
    var name: String
    var icon: String

    init(id: UUID = UUID(), name: String = "Без проекта", icon: String = "tray") {
        self.id = id
        self.name = name
        self.icon = icon
    }
}

// MARK: - Store

/// Single source of truth for the sidebar (projects) + sessions list, backed by one
/// JSON file. Replaces the in-memory, Demo-seeded `ProjectStore`. Every mutation saves.
@MainActor
@Observable
final class Store {
    var projects: [ProjectData]
    var sessions: [SessionData]
    var selectedProjectID: UUID?
    var selectedSessionID: UUID?

    /// Directory holding `store.json`. Defaults to Application Support/QazSpeech; tests
    /// pass a temp dir for isolation.
    private let directory: URL
    private var fileURL: URL { directory.appendingPathComponent("store.json") }

    private var liveCount = 0
    private var importCount = 0
    private var newProjectCount = 0

    /// JSON envelope persisted to disk.
    private struct Envelope: Codable {
        var projects: [ProjectData]
        var sessions: [SessionData]
    }

    init(directory: URL = Store.defaultDirectory) {
        self.directory = directory
        self.projects = []
        self.sessions = []
        load()
    }

    /// Application Support/QazSpeech — created on demand. `nonisolated` so it can serve as
    /// the default argument to `init(directory:)`.
    nonisolated static var defaultDirectory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("QazSpeech", isDirectory: true)
    }

    // MARK: - Persistence

    /// Load `{projects, sessions}` from disk. If the file is absent (or unreadable),
    /// seed a single "Без проекта" project and zero sessions — NOT the old Demo content.
    func load() {
        guard let data = try? Data(contentsOf: fileURL),
              let env = try? JSONDecoder().decode(Envelope.self, from: data) else {
            seedDefault()
            return
        }
        projects = env.projects
        sessions = env.sessions
        if projects.isEmpty { projects = [ProjectData()] }   // never leave the sidebar empty
        selectedProjectID = projects.first?.id
        selectedSessionID = sessions.first?.id
    }

    private func seedDefault() {
        let bucket = ProjectData()                 // "Без проекта"
        projects = [bucket]
        sessions = []
        selectedProjectID = bucket.id
        selectedSessionID = nil
        save()
    }

    /// Atomic write of the current state to `store.json`.
    func save() {
        let env = Envelope(projects: projects, sessions: sessions)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try enc.encode(env)
            try data.write(to: fileURL, options: .atomic)
        } catch {
            // Persistence is best-effort; a failed write must not crash the UI.
        }
    }

    // MARK: - Mutations

    /// Append a new project, select it, save.
    @discardableResult
    func addProject(name: String? = nil) -> ProjectData {
        newProjectCount += 1
        let project = ProjectData(name: name ?? "Новый проект \(newProjectCount)", icon: "folder")
        projects.append(project)
        selectedProjectID = project.id
        save()
        return project
    }

    /// Create an empty session (newest-first), select it, save, return it.
    @discardableResult
    func addSession(source: SessionSource, into projectID: UUID?) -> SessionData {
        let title: String
        switch source {
        case .live:  liveCount += 1;   title = "Новая запись \(liveCount)"
        case .file:  importCount += 1; title = "Импорт \(importCount)"
        }
        let data = SessionData(title: title, projectID: projectID)
        sessions.insert(data, at: 0)   // newest first
        selectedSessionID = data.id
        save()
        return data
    }

    /// Replace the matching session by id, then save. Used to persist a MeetingSession snapshot.
    func update(_ data: SessionData) {
        if let idx = sessions.firstIndex(where: { $0.id == data.id }) {
            sessions[idx] = data
        } else {
            sessions.insert(data, at: 0)
        }
        save()
    }

    /// Look up a session by id.
    func session(_ id: UUID) -> SessionData? {
        sessions.first(where: { $0.id == id })
    }
}
