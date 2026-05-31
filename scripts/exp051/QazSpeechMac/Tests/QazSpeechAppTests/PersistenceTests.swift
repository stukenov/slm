import XCTest
@testable import QazSpeech
@testable import QazSpeechKit

// MARK: - Store + MeetingSession persistence round-trips
//
// Every test points a Store at a unique TEMP directory (Store(directory:)) so the real
// Application Support file is never touched, and a second Store on the SAME directory
// proves data survives an "app relaunch". No mic / NSOpenPanel / codex is involved —
// only the durable text artifacts.

@MainActor
final class PersistenceTests: XCTestCase {

    private var dirs: [URL] = []

    private func tempDir() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("QazSpeechPersistTests-\(UUID().uuidString)", isDirectory: true)
        dirs.append(dir)
        return dir
    }

    override func tearDown() {
        for d in dirs { try? FileManager.default.removeItem(at: d) }
        dirs.removeAll()
        super.tearDown()
    }

    /// Project + session + a session's transcript/proto all survive a fresh Store on the
    /// same directory (i.e. relaunch).
    func testRoundTripSavesAndLoads() {
        let dir = tempDir()

        // First "launch": create a project, a session, then persist edited content.
        let s1 = Store(directory: dir)
        let project = s1.addProject(name: "Тендерная комиссия")
        let session = s1.addSession(source: .live, into: project.id)
        var data = session
        data.transcriptText = "[00:00:00,000] SPEAKER_00: проверка персистентности"
        data.proto = ProtocolDoc(topic: "Бюджет", decisions: ["Утвердить смету"])
        data.summaryText = "Короткое саммари."
        data.speakerNames = ["SPEAKER_00": "Динара"]
        s1.update(data)

        // A file was actually written.
        let file = dir.appendingPathComponent("store.json")
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path), "store.json should exist on disk")

        // Second "launch": a brand-new Store on the same directory.
        let s2 = Store(directory: dir)
        XCTAssertTrue(s2.projects.contains { $0.name == "Тендерная комиссия" }, "project survived")
        guard let restored = s2.session(data.id) else { return XCTFail("session did not survive") }
        XCTAssertEqual(restored.transcriptText, data.transcriptText, "transcript survived")
        XCTAssertEqual(restored.proto.topic, "Бюджет", "protocol survived")
        XCTAssertEqual(restored.proto.decisions, ["Утвердить смету"])
        XCTAssertEqual(restored.summaryText, "Короткое саммари.", "summary survived")
        XCTAssertEqual(restored.speakerNames["SPEAKER_00"], "Динара", "speaker overlay survived")
        XCTAssertEqual(restored.projectID, project.id, "ownership survived")
    }

    /// addSession increments sessions.count and a fresh Store sees it.
    func testAddSessionPersists() {
        let dir = tempDir()
        let s1 = Store(directory: dir)
        let before = s1.sessions.count
        s1.addSession(source: .live, into: s1.selectedProjectID)
        XCTAssertEqual(s1.sessions.count, before + 1, "session count grows in-memory")

        let s2 = Store(directory: dir)
        XCTAssertEqual(s2.sessions.count, before + 1, "a fresh Store sees the new session")
    }

    /// MeetingSession(data:store:) restores fields and snapshot() returns matching fields.
    func testSnapshotRoundTrip() {
        let dir = tempDir()
        let store = Store(directory: dir)
        let created = store.addSession(source: .live, into: store.selectedProjectID)

        var seed = created
        seed.title = "Планёрка"
        seed.transcriptText = "[00:00:01,000] SPEAKER_01: привет"
        seed.summaryText = "summary"
        seed.speakerNames = ["SPEAKER_01": "Асхат"]
        seed.formalFinalized = true
        store.update(seed)

        // Restore into a live MeetingSession, then snapshot back out.
        let ms = MeetingSession(data: store.session(seed.id)!, store: store)
        XCTAssertEqual(ms.title, "Планёрка")
        XCTAssertEqual(ms.transcriptText, "[00:00:01,000] SPEAKER_01: привет")
        XCTAssertEqual(ms.summaryText, "summary")
        XCTAssertEqual(ms.speakerNames["SPEAKER_01"], "Асхат")
        XCTAssertTrue(ms.formalFinalized)

        let snap = ms.snapshot()
        XCTAssertEqual(snap.id, seed.id, "snapshot keeps the bound session id")
        XCTAssertEqual(snap.title, "Планёрка")
        XCTAssertEqual(snap.transcriptText, "[00:00:01,000] SPEAKER_01: привет")
        XCTAssertEqual(snap.summaryText, "summary")
        XCTAssertEqual(snap.speakerNames["SPEAKER_01"], "Асхат")
        XCTAssertTrue(snap.formalFinalized)
        XCTAssertEqual(snap.projectID, seed.projectID, "snapshot preserves ownership")

        // persist() writes the snapshot; a fresh Store sees it.
        ms.transcriptText += " — добавлено"
        ms.persist()
        let s2 = Store(directory: dir)
        XCTAssertEqual(s2.session(seed.id)?.transcriptText, "[00:00:01,000] SPEAKER_01: привет — добавлено")
    }

    /// An empty temp dir yields one "Без проекта" project and zero sessions.
    func testFreshStoreSeedsDefaultProject() {
        let dir = tempDir()
        let store = Store(directory: dir)
        XCTAssertEqual(store.projects.count, 1, "exactly one seeded project")
        XCTAssertEqual(store.projects.first?.name, "Без проекта")
        XCTAssertTrue(store.sessions.isEmpty, "no sessions seeded")
        XCTAssertEqual(store.selectedProjectID, store.projects.first?.id, "the seed project is selected")
    }
}
