import SwiftUI

// MARK: - Prototype state axes (mirror the spec enums, trimmed to what's visible)

enum LiveDemo: String { case fileIdle, recording, paused, finalizing, finalized, micDenied }
enum Segment: String, CaseIterable { case proto = "Протокол", summary = "Саммари", official = "Официальный" }
enum ProtoDemo { case updating, ready }

// A gallery scene = a named snapshot a reviewer can flip to.
struct DemoScene: Identifiable, Hashable {
    let id: String
    let title: String
    var live: LiveDemo
    var segment: Segment
    var proto: ProtoDemo
    var rail: Bool
    var reduceMotion: Bool = false
}

enum Demo {
    static let scenes: [DemoScene] = [
        .init(id: "rec", title: "Запись + Протокол", live: .recording, segment: .proto, proto: .ready, rail: false),
        .init(id: "rail", title: "Запись + панель спикеров", live: .recording, segment: .proto, proto: .updating, rail: true),
        .init(id: "upd", title: "Протокол обновляется", live: .recording, segment: .proto, proto: .updating, rail: false),
        .init(id: "summary", title: "Вкладка Саммари", live: .recording, segment: .summary, proto: .ready, rail: false),
        .init(id: "official", title: "Официальный протокол (черновик)", live: .finalized, segment: .official, proto: .ready, rail: false),
        .init(id: "paused", title: "Пауза", live: .paused, segment: .proto, proto: .ready, rail: false),
        .init(id: "finalized", title: "Запись завершена", live: .finalized, segment: .proto, proto: .ready, rail: false),
        .init(id: "fileIdle", title: "Файл · пусто", live: .fileIdle, segment: .proto, proto: .ready, rail: false),
        .init(id: "micDenied", title: "Нет доступа к микрофону", live: .micDenied, segment: .proto, proto: .ready, rail: false),
    ]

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

    // Transcript (settled + one interim), KK-RU code-switch
    struct Line: Identifiable { let id = UUID(); let t, speaker, text: String; let settled: Bool; let divider: Bool }
    static let transcript: [Line] = [
        .init(t: "00:11", speaker: "Динара Қ.", text: "бүгінгі күн тәртібінде релиз даталары и маркетинг бюджет", settled: true, divider: false),
        .init(t: "00:23", speaker: "Динара Қ.", text: "нам нужно перенести релиз потому что команда не успевает", settled: true, divider: true),
        .init(t: "00:31", speaker: "Голос B", text: "асхат сметаны жума күніне дейін дайындау керек деп ойлаймын", settled: true, divider: false),
        .init(t: "00:44", speaker: "Голос C", text: "подрядчик деген сұрақ бойынша менің ойымша керек", settled: false, divider: false),
    ]

    // Operational protocol
    static let decisions = ["Перенести релиз на Q3 — команда не успевает",
                            "Маркетинг-бюджет утвердить после оценки сметы"]
    struct Action: Identifiable { let id = UUID(); let task, who: String; let due: String? }
    static let actions = [
        Action(task: "Подготовить смету по подрядчику", who: "Асхат", due: "до пятницы"),
        Action(task: "Согласовать новую дату релиза с командой", who: "Динара", due: nil),
    ]
    static let openQuestions = ["Кто финально утверждает бюджет?"]

    // Speaker rail
    struct Voice: Identifiable { let id = UUID(); let tag, name, role: String; let speaking: Bool; let named: Bool }
    static let voices = [
        Voice(tag: "Голос A", name: "Динара Қ.", role: "рук. отдела", speaking: false, named: true),
        Voice(tag: "Голос B", name: "⟨ не назван ⟩", role: "", speaking: false, named: false),
        Voice(tag: "Голос C", name: "Сейчас говорит", role: "", speaking: true, named: false),
    ]
    static let roster = [("Асхат Н.", "рук. проекта"), ("Гульнара С.", "юрист")]
}
