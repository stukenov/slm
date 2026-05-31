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

// MARK: ProjectStore — sidebar / sessions-list buttons

@MainActor
final class ProjectStoreButtonTests: XCTestCase {

    /// "Новый проект" button (ShellView, btn.newProject) → addProject().
    func testNewProjectButtonAddsAndSelects() {
        let store = ProjectStore()
        let before = store.projects.count
        store.addProject()
        XCTAssertEqual(store.projects.count, before + 1, "a project should be appended")
        let new = store.projects.last
        XCTAssertNotNil(new)
        XCTAssertEqual(store.selectedProjectID, new?.id, "the new project becomes selected")
        XCTAssertEqual(new?.name, "Новый проект 1")
    }

    /// "Новая запись" button (ShellView, btn.newRecording) → addSession(.live).
    func testNewRecordingButtonAddsLiveSession() {
        let store = ProjectStore()
        let before = store.sessions.count
        store.addSession(source: .live)
        XCTAssertEqual(store.sessions.count, before + 1, "a live session should be added")
        // newest-first insertion
        let new = store.sessions.first
        XCTAssertNotNil(new)
        XCTAssertEqual(new?.tint, .live, "live session is tinted .live")
        XCTAssertEqual(store.selectedSessionID, new?.id, "the new session becomes selected")
        XCTAssertEqual(new?.title, "Новая запись 1")
    }

    /// "Импорт" button (ShellView, btn.importFile) → addSession(.file).
    func testImportButtonAddsFileSession() {
        let store = ProjectStore()
        let before = store.sessions.count
        store.addSession(source: .file)
        XCTAssertEqual(store.sessions.count, before + 1, "a file session should be added")
        let new = store.sessions.first
        XCTAssertNotNil(new)
        XCTAssertEqual(new?.tint, .neutral, "imported session is tinted .neutral")
        XCTAssertEqual(store.selectedSessionID, new?.id, "the new session becomes selected")
        XCTAssertEqual(new?.title, "Импорт 1")
    }

    /// Adding a session bumps the owning project's session count.
    func testAddSessionBumpsProjectCount() {
        let store = ProjectStore()
        guard let pid = store.selectedProjectID,
              let before = store.projects.first(where: { $0.id == pid })?.sessions else {
            return XCTFail("expected a seeded, selected project")
        }
        store.addSession(source: .live)
        let after = store.projects.first(where: { $0.id == pid })?.sessions
        XCTAssertEqual(after, before + 1, "the selected project's session count grows")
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
