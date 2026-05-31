import SwiftUI

// Design tokens — single source of truth, from docs/MeetingMode-DesignSpec.md §0/§3.
enum Theme {
    // Spacing (4-pt grid)
    static let s1: CGFloat = 4, s2: CGFloat = 6, s3: CGFloat = 8, s4: CGFloat = 10
    static let s5: CGFloat = 12, s6: CGFloat = 14, s7: CGFloat = 16, s8: CGFloat = 20, s9: CGFloat = 24

    // Corner radii
    static let rPane: CGFloat = 18, rBar: CGFloat = 16, rCard: CGFloat = 12

    // Animations
    static let springSnappy = Animation.spring(response: 0.30, dampingFraction: 0.82)
    static let springGentle = Animation.spring(response: 0.45, dampingFraction: 0.90)
    static let springBouncy = Animation.spring(response: 0.38, dampingFraction: 0.68)
    static let easeStandard = Animation.easeInOut(duration: 0.22)
    static let easeQuick = Animation.easeOut(duration: 0.15)
    static let easeSlow = Animation.easeInOut(duration: 0.30)

    // Background gradient (detail column)
    static var background: LinearGradient {
        LinearGradient(colors: [Color(nsColor: .windowBackgroundColor),
                                Color.accentColor.opacity(0.22), Color.teal.opacity(0.16)],
                       startPoint: .topLeading, endPoint: .bottomTrailing)
    }
}

// Meeting-type → SF Symbol + label
enum MeetingType: String, CaseIterable {
    case business = "Бизнес-обзор", oneOnOne = "1:1", standup = "Стендап"
    case interview = "Собеседование", podcast = "Подкаст", lecture = "Лекция", meeting = "Встреча"
    case detecting = "определяется…"
    var symbol: String {
        switch self {
        case .business: "chart.bar.doc.horizontal"; case .oneOnOne: "person.2"
        case .standup: "figure.stand"; case .interview: "person.crop.rectangle.stack"
        case .podcast: "mic"; case .lecture: "studentdesk"; case .meeting: "person.3"
        case .detecting: "ellipsis"
        }
    }
}
