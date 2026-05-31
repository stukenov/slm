import XCTest
@testable import QazSpeechKit

final class ProtocolDocTests: XCTestCase {
    func testParseFullJSON() throws {
        let json = """
        {"meetingType":"Бизнес-обзор","topic":"перенос релиза",
         "decisions":["перенести релиз на Q3"],
         "actions":[{"id":"a1","task":"подготовить смету","assignee":"Асхат","due":"до пятницы","t":"00:31"}],
         "open":["кто утверждает бюджет"],"discussed":["бюджет"],"participants":["Динара","Асхат"]}
        """.data(using: .utf8)!
        let doc = try ProtocolDoc.parse(json)
        XCTAssertEqual(doc.meetingType, "Бизнес-обзор")
        XCTAssertEqual(doc.actions.count, 1)
        XCTAssertEqual(doc.actions[0].assignee, "Асхат")
        XCTAssertEqual(doc.decisions, ["перенести релиз на Q3"])
    }
    func testParseNullAssigneeAndDue() throws {
        let json = #"{"actions":[{"id":"a1","task":"уточнить смету","assignee":null,"due":null}]}"#.data(using:.utf8)!
        let doc = try ProtocolDoc.parse(json)
        XCTAssertNil(doc.actions[0].assignee)
        XCTAssertNil(doc.actions[0].due)
    }
    func testMergeByIdUpdatesAndAppends() {
        let prev = ProtocolDoc(actions: [ActionItem(id:"a1", task:"смета", assignee:nil)])
        let new = ProtocolDoc(meetingType:"1:1",
                              actions:[ActionItem(id:"a1", task:"смета", assignee:"Асхат", due:"пт"),
                                       ActionItem(id:"a2", task:"созвон")])
        let m = prev.merged(with: new)
        XCTAssertEqual(m.actions.count, 2)               // a1 updated, a2 appended
        XCTAssertEqual(m.actions.first(where:{$0.id=="a1"})?.assignee, "Асхат")
        XCTAssertEqual(m.meetingType, "1:1")
    }
    func testMergeKeepsStickyMeetingType() {
        let prev = ProtocolDoc(meetingType:"Встреча")
        let new = ProtocolDoc(meetingType: nil)
        XCTAssertEqual(prev.merged(with: new).meetingType, "Встреча")
    }
    func testEmptyDoc() { XCTAssertTrue(ProtocolDoc.empty.isEmpty) }
}
