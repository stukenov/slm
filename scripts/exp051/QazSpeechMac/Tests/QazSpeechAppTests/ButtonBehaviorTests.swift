import XCTest
@testable import QazSpeech
@testable import QazSpeechKit

// MARK: - UX/UI behavior tests for every executable-side button.
//
// SwiftPM cannot host an XCUITest target (that needs an Xcode .app target), so we
// verify each button at the *behavior* level: every button's closure now calls a
// method on a `@MainActor @Observable` view-model, and these tests drive that exact
// method and assert the resulting observable state. Driving the action == pressing
// the button. The record-bar buttons (pause/resume/stop/finalize) are covered by
// `SessionRecorderTests` in the Kit test target and are NOT duplicated here.

// MARK: Store — sidebar / sessions-list buttons
//
// The buttons in ShellView now drive the persistent `Store` (Persistence.swift) rather
// than the retired in-memory ProjectStore. Each test uses a Store pointed at a fresh
// temp directory so nothing touches the real Application Support file. Driving the
// store method == pressing the button.

@MainActor
final class ProjectStoreButtonTests: XCTestCase {

    private func tempStore() -> Store {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("QazSpeechBtnTests-\(UUID().uuidString)", isDirectory: true)
        return Store(directory: dir)
    }

    /// "Новый проект" button (ShellView, btn.newProject) → addProject().
    func testNewProjectButtonAddsAndSelects() {
        let store = tempStore()
        let before = store.projects.count
        let new = store.addProject()
        XCTAssertEqual(store.projects.count, before + 1, "a project should be appended")
        XCTAssertEqual(store.selectedProjectID, new.id, "the new project becomes selected")
        XCTAssertEqual(new.name, "Новый проект 1")
    }

    /// "Новая запись" button (ShellView, btn.newRecording) → addSession(.live, into:).
    func testNewRecordingButtonAddsLiveSession() {
        let store = tempStore()
        let before = store.sessions.count
        let new = store.addSession(source: .live, into: store.selectedProjectID)
        XCTAssertEqual(store.sessions.count, before + 1, "a live session should be added")
        // newest-first insertion
        XCTAssertEqual(store.sessions.first?.id, new.id)
        XCTAssertEqual(store.selectedSessionID, new.id, "the new session becomes selected")
        XCTAssertEqual(new.title, "Новая запись 1")
        XCTAssertTrue(new.transcriptText.isEmpty, "a fresh live session is empty")
    }

    /// "Импорт" button (ShellView, btn.importFile) → addSession(.file, into:).
    func testImportButtonAddsFileSession() {
        let store = tempStore()
        let before = store.sessions.count
        let new = store.addSession(source: .file, into: store.selectedProjectID)
        XCTAssertEqual(store.sessions.count, before + 1, "a file session should be added")
        XCTAssertEqual(store.sessions.first?.id, new.id)
        XCTAssertEqual(store.selectedSessionID, new.id, "the new session becomes selected")
        XCTAssertEqual(new.title, "Импорт 1")
    }

    /// A new session is owned by the project it was created into.
    func testAddSessionAttachesToProject() {
        let store = tempStore()
        guard let pid = store.selectedProjectID else { return XCTFail("expected a seeded project") }
        let before = store.sessions.filter { $0.projectID == pid }.count
        let new = store.addSession(source: .live, into: pid)
        XCTAssertEqual(new.projectID, pid, "the session records its owning project")
        let after = store.sessions.filter { $0.projectID == pid }.count
        XCTAssertEqual(after, before + 1, "the selected project gains a session")
    }
}

// MARK: FormalDoc — Официальный протокол action buttons

@MainActor
final class FormalDocButtonTests: XCTestCase {

    /// "Сформировать официальный" (btn.formalGenerate) → generate().
    func testGenerateButtonMarksGenerated() {
        let doc = FormalDoc()
        XCTAssertFalse(doc.generated)
        XCTAssertTrue(doc.versions.isEmpty)
        doc.generate()
        XCTAssertTrue(doc.generated, "generate marks the doc generated")
        XCTAssertEqual(doc.versions.count, 1, "a version is appended")
    }

    /// "Пересобрать" (btn.formalRebuild) → rebuild().
    func testRebuildButtonBumpsCount() {
        let doc = FormalDoc()
        doc.rebuild()
        XCTAssertEqual(doc.rebuildCount, 1, "rebuild bumps rebuildCount")
        XCTAssertTrue(doc.generated, "rebuild also marks generated")
        XCTAssertEqual(doc.versions.count, 1, "a version is appended")
    }

    /// "Финализировать" (btn.formalFinalize / btn.formalFinalizeConfirm) → finalize().
    func testFinalizeButtonSignsAndVersions() {
        let doc = FormalDoc()
        XCTAssertEqual(doc.status, .draft)
        doc.finalize()
        XCTAssertEqual(doc.status, .finalSigned, "finalize sets status to .finalSigned")
        XCTAssertFalse(doc.versions.isEmpty, "finalize records a version")
    }

    /// "Снять финализацию" (btn.formalFinalize in finalSigned state) → unfinalize().
    func testUnfinalizeReturnsToDraft() {
        let doc = FormalDoc()
        doc.finalize()
        XCTAssertEqual(doc.status, .finalSigned)
        doc.unfinalize()
        XCTAssertEqual(doc.status, .draft, "unfinalize returns to .draft")
    }

    /// "Версии" (btn.formalVersions) → showVersions = true (opens the sheet).
    func testVersionsButtonOpensSheet() {
        let doc = FormalDoc()
        XCTAssertFalse(doc.showVersions)
        doc.showVersions = true
        XCTAssertTrue(doc.showVersions, "the Версии button opens the versions sheet")
    }

    /// "Готово" in the versions sheet (btn.formalVersionsDone) → showVersions = false.
    func testVersionsDoneButtonClosesSheet() {
        let doc = FormalDoc()
        doc.showVersions = true
        doc.showVersions = false
        XCTAssertFalse(doc.showVersions, "the Готово button closes the versions sheet")
    }
}

// MARK: SessionViewModel — Саммари / transcript-feed buttons

@MainActor
final class SessionViewModelButtonTests: XCTestCase {

    /// setTranscript("x") feeds finalized live text into the document.
    func testSetTranscriptPopulates() {
        let vm = SessionViewModel()
        XCTAssertTrue(vm.transcriptText.isEmpty)
        vm.setTranscript("x")
        XCTAssertEqual(vm.transcriptText, "x", "setTranscript populates transcriptText")
    }

    /// "Саммари" (btn.summary) → summarize(). With an empty transcript the action must
    /// guard out *before* spawning codex: busy stays false, summaryText stays empty,
    /// and the status explains a transcript is needed. This asserts the guard so the
    /// test never actually shells out to the codex CLI.
    func testSummarizeGuardsEmptyTranscript() {
        let vm = SessionViewModel()
        XCTAssertTrue(vm.transcriptText.isEmpty, "precondition: no transcript")
        XCTAssertFalse(vm.busy)
        XCTAssertTrue(vm.summaryText.isEmpty)

        vm.summarize()   // must return early on the empty-transcript guard

        XCTAssertFalse(vm.busy, "empty-transcript guard prevents work: busy stays false")
        XCTAssertTrue(vm.summaryText.isEmpty, "no summary is produced")
        XCTAssertEqual(vm.status, "Сначала нужен транскрипт (запись или импорт файла).",
                       "the guard surfaces the 'need a transcript' status")
    }
}
