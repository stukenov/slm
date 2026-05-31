import XCTest
import SwiftUI
import ViewInspector
@testable import QazSpeech
@testable import QazSpeechKit

// MARK: - View-level button tests (ViewInspector)
//
// These complement the behavior-level `ButtonBehaviorTests` by inspecting the ACTUAL
// SwiftUI view tree: we find a control by its `.accessibilityIdentifier(...)`, drive it
// (tap / setInput / select), and assert the bound state changed. This proves the button
// is wired to the action *in the view*, not just that the action method works.
//
// ViewInspector reaches controls whose state lives in an external reference type the test
// holds (`@Observable MeetingSession`, an injected `FormalDoc`) or whose content is pure
// data (`ProtocolBody`). Controls backed only by a view's private `@State` and async /
// AppKit-panel actions are NOT view-inspectable here and stay covered by the behavior
// tests — see `docs/ButtonAudit.md`.

@MainActor
final class ViewButtonTests: XCTestCase {

    // MARK: ProtocolBody — renders a real ProtocolDoc (find by text)

    /// A non-empty ProtocolDoc renders its topic, decision, and action text.
    func testProtocolBodyShowsDecisionAndAction() throws {
        let doc = ProtocolDoc(
            topic: "Перенос релиза",
            decisions: ["перенести релиз на следующий спринт"],
            actions: [ActionItem(id: "a1", task: "подготовить смету", assignee: "Асхат", due: "пятница")],
            open: ["когда финальное демо"])
        let view = ProtocolBody(doc: doc, busy: false)

        // The decision, action task, assignee/due chips, topic, and open question all render.
        XCTAssertNoThrow(try view.inspect().find(text: "перенести релиз на следующий спринт"),
                         "decision text is shown")
        XCTAssertNoThrow(try view.inspect().find(text: "подготовить смету"),
                         "action task text is shown")
        XCTAssertNoThrow(try view.inspect().find(text: "Асхат"),
                         "action assignee chip is shown")
        XCTAssertNoThrow(try view.inspect().find(text: "Перенос релиза"),
                         "topic text is shown")
        XCTAssertNoThrow(try view.inspect().find(text: "когда финальное демо"),
                         "open question is shown")
    }

    /// An empty ProtocolDoc (not busy) renders the empty-state hint, not content.
    func testProtocolBodyEmptyStateShown() throws {
        let view = ProtocolBody(doc: .empty, busy: false)
        XCTAssertNoThrow(try view.inspect().find(viewWithAccessibilityIdentifier: "protocol.empty"),
                         "empty protocol shows its empty-state placeholder")
    }

    // MARK: SpeakerRail — speakerField.<TAG> edit → session.displayName

    /// Typing a name into speakerField.SPEAKER_00 and submitting updates the session's
    /// display name overlay (the bound `@Observable` session the test holds).
    func testSpeakerRailFieldRenamesVoice() throws {
        let session = MeetingSession()
        session.transcriptText = "[00:00:00,000] SPEAKER_00: привет\n[00:00:01,000] SPEAKER_01: сәлем"
        XCTAssertEqual(session.voices, ["SPEAKER_00", "SPEAKER_01"])

        var show = true
        let rail = SpeakerRail(session: session, show: Binding(get: { show }, set: { show = $0 }))

        let field = try rail.inspect().find(viewWithAccessibilityIdentifier: "speakerField.SPEAKER_00")
            .textField()
        try field.setInput("Динара")          // routes through nameBinding.set → session.rename
        XCTAssertEqual(session.displayName(for: "SPEAKER_00"), "Динара",
                       "editing the field updates the session display name")

        // Submitting is a no-op re-apply (rename is idempotent) — exercise the path too.
        try field.callOnSubmit()
        XCTAssertEqual(session.displayName(for: "SPEAKER_00"), "Динара")
        XCTAssertEqual(session.displayName(for: "SPEAKER_01"), "SPEAKER_01",
                       "the other voice is untouched")
    }

    /// The rail's close button (btn.speakerRailClose) flips the bound `show` to false.
    func testSpeakerRailCloseButton() throws {
        let session = MeetingSession()
        var show = true
        let rail = SpeakerRail(session: session, show: Binding(get: { show }, set: { show = $0 }))

        try rail.inspect().find(viewWithAccessibilityIdentifier: "btn.speakerRailClose")
            .button().tap()
        XCTAssertFalse(show, "the close button sets show = false")
    }

    // MARK: OfficialProtocolView — formal action buttons + lang picker

    /// btn.formalGenerate taps through to the injected FormalDoc: generated flips true and
    /// a version is recorded.
    func testFormalGenerateButtonMarksGenerated() throws {
        let session = sessionWithProto()
        let doc = FormalDoc()
        let view = OfficialProtocolView(session: session, injectedDoc: doc)

        XCTAssertFalse(doc.generated)
        try view.inspect().find(viewWithAccessibilityIdentifier: "btn.formalGenerate")
            .button().tap()
        XCTAssertTrue(doc.generated, "tapping Сформировать marks the doc generated")
        XCTAssertEqual(doc.versions.count, 1, "a version entry is recorded")
    }

    /// btn.formalRebuild bumps the rebuild counter and records a version.
    func testFormalRebuildButtonBumpsCount() throws {
        let session = sessionWithProto()
        let doc = FormalDoc()
        let view = OfficialProtocolView(session: session, injectedDoc: doc)

        try view.inspect().find(viewWithAccessibilityIdentifier: "btn.formalRebuild")
            .button().tap()
        XCTAssertEqual(doc.rebuildCount, 1, "tapping Пересобрать bumps rebuildCount")
        XCTAssertTrue(doc.generated)
        XCTAssertEqual(doc.versions.count, 1)
    }

    /// btn.formalVersions opens the versions sheet (showVersions = true on the injected doc).
    func testFormalVersionsButtonOpensSheet() throws {
        let session = sessionWithProto()
        let doc = FormalDoc()
        let view = OfficialProtocolView(session: session, injectedDoc: doc)

        XCTAssertFalse(doc.showVersions)
        try view.inspect().find(viewWithAccessibilityIdentifier: "btn.formalVersions")
            .button().tap()
        XCTAssertTrue(doc.showVersions, "tapping Версии opens the versions sheet")
    }

    /// btn.formalFinalize (draft state) is present and tappable — it opens the
    /// confirmation dialog by flipping internal `@State confirmFinalize`. The dialog's
    /// confirm button (btn.formalFinalizeConfirm) lives inside SwiftUI's
    /// `confirmationDialog`, which ViewInspector cannot present/reach on macOS, so the
    /// actual finalize mutation stays covered by the behavior test
    /// (FormalDocButtonTests.testFinalizeButtonSignsAndVersions). Here we prove the
    /// draft-state finalize button exists in the view and taps without error.
    func testFormalFinalizeButtonPresentInDraft() throws {
        let session = sessionWithProto()
        let doc = FormalDoc()                      // status == .draft
        let view = OfficialProtocolView(session: session, injectedDoc: doc)

        let btn = try view.inspect().find(viewWithAccessibilityIdentifier: "btn.formalFinalize").button()
        XCTAssertNoThrow(try btn.tap(), "draft-state finalize button taps (opens the confirm dialog)")
    }

    /// In the finalSigned state, btn.formalFinalize becomes «Снять финализацию» and its
    /// action writes straight through to the persisted session (no dialog) — fully
    /// view-inspectable. Tapping it clears session.formalFinalized and returns the doc to
    /// draft.
    func testFormalUnfinalizeButtonClearsSession() throws {
        let session = sessionWithProto()
        session.formalFinalized = true
        let doc = FormalDoc()
        doc.status = .finalSigned                  // render the «Снять финализацию» branch
        let view = OfficialProtocolView(session: session, injectedDoc: doc)

        try view.inspect().find(viewWithAccessibilityIdentifier: "btn.formalFinalize")
            .button().tap()

        XCTAssertEqual(doc.status, .draft, "unfinalize returns the doc to draft")
        XCTAssertFalse(session.formalFinalized, "session.formalFinalized is cleared")
    }

    /// picker.formalLang writes the selected language tag through to session.formalMeta.
    func testFormalLangPickerWritesToSession() throws {
        let session = sessionWithProto()
        let doc = FormalDoc()
        let view = OfficialProtocolView(session: session, injectedDoc: doc)

        XCTAssertEqual(session.formalMeta.language, "Рус", "default language")
        try view.inspect().find(viewWithAccessibilityIdentifier: "picker.formalLang")
            .picker().select(value: "Қаз")
        XCTAssertEqual(session.formalMeta.language, "Қаз",
                       "selecting Қаз writes the tag to formalMeta")
        XCTAssertEqual(session.formalMeta.lang, .kk)
    }

    // MARK: helpers

    /// A session whose protocol is non-empty so the formal skeleton renders (and the
    /// formal action buttons are present in the tree).
    private func sessionWithProto() -> MeetingSession {
        let s = MeetingSession()
        s.proto = ProtocolDoc(
            topic: "Тема встречи",
            decisions: ["решение 1"],
            actions: [ActionItem(id: "a1", task: "задача", assignee: "Асхат", due: "пт")],
            participants: ["Асхат", "Динара"])
        return s
    }
}
