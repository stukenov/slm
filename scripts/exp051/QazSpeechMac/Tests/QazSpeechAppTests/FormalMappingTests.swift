import XCTest
@testable import QazSpeech
@testable import QazSpeechKit

// MARK: - FormalMapping: deterministic ProtocolDoc → formal sections
//
// No codex / mic / NSOpenPanel — the mapping is a pure transform, so these tests assert
// the exact bureaucratic lines the official protocol renders.

final class FormalMappingTests: XCTestCase {

    /// ПОСТАНОВИЛИ holds a line for the decision AND a rendered action line with the
    /// responsible person + due date.
    func testMappingPostanovili() {
        let proto = ProtocolDoc(
            decisions: ["перенести релиз"],
            actions: [ActionItem(id: "a1", task: "смета", assignee: "Асхат", due: "пт")])
        let sections = FormalMapping.sections(from: proto)

        XCTAssertTrue(sections.postanovili.contains { $0.contains("перенести релиз") },
                      "decision line present")
        XCTAssertTrue(sections.postanovili.contains { $0.contains("смета. Ответственный — Асхат, срок — пт") },
                      "action rendered with assignee + due")
    }

    /// An action with nil assignee/due falls back to «не назначен» / «не указан».
    func testMappingUnknownAssignee() {
        let proto = ProtocolDoc(
            actions: [ActionItem(id: "a1", task: "подготовить отчёт", assignee: nil, due: nil)])
        let sections = FormalMapping.sections(from: proto)

        XCTAssertTrue(sections.postanovili.contains {
            $0.contains("Ответственный — не назначен, срок — не указан")
        }, "missing assignee/due use safe fallbacks")
    }

    /// Присутствовали is taken verbatim from participants.
    func testMappingPresentFromParticipants() {
        let proto = ProtocolDoc(participants: ["Динара", "Асхат", "Мария"])
        let sections = FormalMapping.sections(from: proto)
        XCTAssertEqual(sections.present, ["Динара", "Асхат", "Мария"])
    }

    /// Headings render per language; "Оба" yields "KK / RU".
    func testHeadingsLanguage() {
        XCTAssertEqual(heading(.protokol, .kk), "ХАТТАМА")
        XCTAssertEqual(heading(.protokol, .ru), "ПРОТОКОЛ")
        XCTAssertEqual(heading(.protokol, .both), "ХАТТАМА / ПРОТОКОЛ")
    }

    /// An empty proto yields empty agenda/slushali/postanovili (and no crash).
    func testEmptyProtoEmptySections() {
        let sections = FormalMapping.sections(from: .empty)
        XCTAssertTrue(sections.agenda.isEmpty, "no agenda for empty proto")
        XCTAssertTrue(sections.slushali.isEmpty, "no СЛУШАЛИ for empty proto")
        XCTAssertTrue(sections.postanovili.isEmpty, "no ПОСТАНОВИЛИ for empty proto")
        XCTAssertTrue(sections.isEmpty, "sections reports empty")
    }
}
