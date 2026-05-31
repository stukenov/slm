import SwiftUI

// MARK: - App enums

/// Right-pane segment selector. Used by the real, session-driven detail view.
enum Segment: String, CaseIterable { case proto = "Протокол", summary = "Саммари", official = "Официальный" }

// MARK: - Navigation chrome seed data
//
// `Demo` now holds ONLY the sidebar/sessions-list seed data (projects, sessions). It no
// longer feeds the transcript / Протокол / Саммари panes or the speaker rail — those render
// real `MeetingSession` content. Persistence will replace this seed entirely.
enum Demo {
    // Sidebar
    struct Project: Identifiable, Hashable { let id = UUID(); let name: String; let icon: String; let sessions: Int }
    static let smartLists = [("Все сессии", "tray.full"), ("Недавние", "clock"), ("Без проекта", "tray")]
    static let projects = [
        Project(name: "АО «КазТрансСтрой»", icon: "building.2", sessions: 3),
        Project(name: "Тендерная комиссия", icon: "building.2", sessions: 5),
        Project(name: "1:1 с CTO", icon: "folder", sessions: 8),
    ]

    // Sessions column
    struct Session: Identifiable, Hashable { let id = UUID(); let title, meta: String; let status: String; let symbol: String; let tint: SessionTint }
    enum SessionTint { case live, neutral, draft, final }
    static let sessions = [
        Session(title: "Проектный комитет", meta: "31 мая · 23 мин · 4 уч.", status: "идёт запись", symbol: "record.circle", tint: .live),
        Session(title: "Планёрка отдела", meta: "30 мая · 12 мин · 6 уч.", status: "подписан", symbol: "checkmark.seal.fill", tint: .final),
        Session(title: "Бюджет Q3", meta: "28 мая · 41 мин · 2 уч.", status: "черновик", symbol: "doc.badge.ellipsis", tint: .draft),
        Session(title: "Синк по релизу", meta: "27 мая · 18 мин · 3 уч.", status: "расшифровано", symbol: "text.alignleft", tint: .neutral),
    ]
}
