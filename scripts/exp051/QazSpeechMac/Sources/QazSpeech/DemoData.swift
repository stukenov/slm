import SwiftUI

// MARK: - App enums

/// Right-pane segment selector. Used by the real, session-driven detail view.
enum Segment: String, CaseIterable { case proto = "Протокол", summary = "Саммари", official = "Официальный" }

// MARK: - Navigation chrome
//
// Projects + sessions are now persisted via `Store` (see Persistence.swift); the old
// in-memory Demo projects/sessions seed is gone. `Demo` keeps only the static "smart
// lists" row that decorates the top of the sidebar.
enum Demo {
    static let smartLists = [("Все сессии", "tray.full"), ("Недавние", "clock"), ("Без проекта", "tray")]
}
