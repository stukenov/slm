import Foundation

/// One поручение (action item) extracted from the meeting transcript.
public struct ActionItem: Codable, Identifiable, Sendable, Hashable {
    public var id: String          // stable id from codex (for merge-by-id)
    public var task: String
    public var assignee: String?   // nil → "исполнитель не назван" (never fabricate)
    public var due: String?        // nil → "срок не указан"
    public var t: String?          // transcript timestamp anchor, optional
    public init(id: String, task: String, assignee: String? = nil, due: String? = nil, t: String? = nil) {
        self.id = id; self.task = task; self.assignee = assignee; self.due = due; self.t = t
    }
}

/// The structured operational meeting record produced from a KK-RU transcript.
public struct ProtocolDoc: Codable, Sendable, Equatable, Hashable {
    public var meetingType: String?     // auto-detected: "Бизнес-обзор","1:1","Стендап","Собеседование","Подкаст","Лекция","Встреча"
    public var topic: String?           // "О чём"
    public var decisions: [String]
    public var actions: [ActionItem]
    public var open: [String]           // открытые вопросы
    public var discussed: [String]
    public var participants: [String]
    public init(meetingType: String? = nil, topic: String? = nil, decisions: [String] = [],
                actions: [ActionItem] = [], open: [String] = [], discussed: [String] = [],
                participants: [String] = []) {
        self.meetingType = meetingType; self.topic = topic; self.decisions = decisions
        self.actions = actions; self.open = open; self.discussed = discussed; self.participants = participants
    }
    public static var empty: ProtocolDoc { ProtocolDoc() }
    public var isEmpty: Bool {
        topic == nil && decisions.isEmpty && actions.isEmpty && open.isEmpty && discussed.isEmpty
    }

    private enum CodingKeys: String, CodingKey {
        case meetingType, topic, decisions, actions, open, discussed, participants
    }

    /// Tolerant decode: missing arrays default to empty, unknown keys ignored.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        meetingType = try c.decodeIfPresent(String.self, forKey: .meetingType)
        topic = try c.decodeIfPresent(String.self, forKey: .topic)
        decisions = try c.decodeIfPresent([String].self, forKey: .decisions) ?? []
        actions = try c.decodeIfPresent([ActionItem].self, forKey: .actions) ?? []
        open = try c.decodeIfPresent([String].self, forKey: .open) ?? []
        discussed = try c.decodeIfPresent([String].self, forKey: .discussed) ?? []
        participants = try c.decodeIfPresent([String].self, forKey: .participants) ?? []
    }

    /// Decode codex JSON (tolerant: ignores unknown keys, accepts missing arrays).
    public static func parse(_ data: Data) throws -> ProtocolDoc {
        let dec = JSONDecoder()
        return try dec.decode(ProtocolDoc.self, from: data)
    }

    /// Merge a newly-extracted doc over a previous one, keying actions by id so existing
    /// rows update in place and new ones append (preserves user-locked rows is a later concern).
    public func merged(with new: ProtocolDoc) -> ProtocolDoc {
        var out = new
        var byId: [String: ActionItem] = [:]
        var order: [String] = []
        for a in self.actions { if byId[a.id] == nil { order.append(a.id) }; byId[a.id] = a }
        for a in new.actions { if byId[a.id] == nil { order.append(a.id) }; byId[a.id] = a }
        out.actions = order.compactMap { byId[$0] }
        out.meetingType = new.meetingType ?? self.meetingType   // sticky once detected
        return out
    }
}
