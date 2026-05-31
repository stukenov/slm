import Foundation
import QazSpeechKit

// MARK: - Formal (Официальный) protocol model
//
// A DETERMINISTIC bridge from the operational `ProtocolDoc` (codex-extracted) to the
// bureaucratic KZ «ПРОТОКОЛ» layout. The mapping never calls codex — it is a pure
// transform so the official document is reproducible and testable.

/// Bureaucratic requisites of an official protocol. Editable by the user, persisted on
/// the session. All-empty default so a fresh session starts blank.
struct FormalMeta: Codable, Hashable {
    var organization: String
    var number: String
    var date: Date
    var place: String
    var bodyName: String      // вид заседания / коллегиальный орган
    var chair: String         // председатель
    var secretary: String     // секретарь
    var language: String      // "Рус" / "Қаз" / "Оба"

    init(organization: String = "",
         number: String = "",
         date: Date = Date(),
         place: String = "",
         bodyName: String = "",
         chair: String = "",
         secretary: String = "",
         language: String = "Рус") {
        self.organization = organization
        self.number = number
        self.date = date
        self.place = place
        self.bodyName = bodyName
        self.chair = chair
        self.secretary = secretary
        self.language = language
    }

    /// The picker tag string ("Рус"/"Қаз"/"Оба") resolved to a `FormalLang`.
    var lang: FormalLang { FormalLang(tag: language) }
}

/// Rendering language for headings.
enum FormalLang {
    case ru, kk, both

    init(tag: String) {
        switch tag {
        case "Қаз": self = .kk
        case "Оба": self = .both
        default:    self = .ru
        }
    }
}

/// The bureaucratic headings that must render per language.
enum HeadingKey {
    case protokol        // ПРОТОКОЛ
    case agenda          // ПОВЕСТКА ДНЯ
    case slushali        // СЛУШАЛИ
    case vystupili       // ВЫСТУПИЛИ
    case postanovili     // ПОСТАНОВИЛИ
    case present         // Присутствовали
    case chair           // Председатель
    case secretary       // Секретарь
    case vote            // Голосование
    case reporter        // Докладчик
    case responsible     // Ответственный
    case due             // срок
}

/// Per-language heading lookup. "Оба" renders "KK / RU".
func heading(_ key: HeadingKey, _ lang: FormalLang) -> String {
    func ru(_ k: HeadingKey) -> String {
        switch k {
        case .protokol:    return "ПРОТОКОЛ"
        case .agenda:      return "ПОВЕСТКА ДНЯ"
        case .slushali:    return "СЛУШАЛИ"
        case .vystupili:   return "ВЫСТУПИЛИ"
        case .postanovili: return "ПОСТАНОВИЛИ"
        case .present:     return "Присутствовали"
        case .chair:       return "Председатель"
        case .secretary:   return "Секретарь"
        case .vote:        return "Голосование"
        case .reporter:    return "Докладчик"
        case .responsible: return "Ответственный"
        case .due:         return "срок"
        }
    }
    func kk(_ k: HeadingKey) -> String {
        switch k {
        case .protokol:    return "ХАТТАМА"
        case .agenda:      return "КҮН ТӘРТІБІ"
        case .slushali:    return "ТЫҢДАЛДЫ"
        case .vystupili:   return "СӨЗ СӨЙЛЕДІ"
        case .postanovili: return "ҚАУЛЫ ЕТТІ"
        case .present:     return "Қатысқандар"
        case .chair:       return "Төраға"
        case .secretary:   return "Хатшы"
        case .vote:        return "Дауыс беру"
        case .reporter:    return "Баяндамашы"
        case .responsible: return "Жауапты"
        case .due:         return "мерзімі"
        }
    }
    switch lang {
    case .ru:   return ru(key)
    case .kk:   return kk(key)
    case .both: return "\(kk(key)) / \(ru(key))"
    }
}

/// The rendered body sections derived from a `ProtocolDoc`.
struct FormalSections: Hashable {
    var agenda: [String]
    var slushali: [String]
    var postanovili: [String]
    var present: [String]

    var isEmpty: Bool {
        agenda.isEmpty && slushali.isEmpty && postanovili.isEmpty && present.isEmpty
    }
}

/// Deterministic transform from the operational protocol to formal sections. No codex.
enum FormalMapping {
    static func sections(from proto: ProtocolDoc) -> FormalSections {
        let agenda = agendaItems(from: proto)
        let slushali = proto.discussed
        let postanovili = postanoviliItems(from: proto)
        let present = proto.participants
        return FormalSections(agenda: agenda,
                              slushali: slushali,
                              postanovili: postanovili,
                              present: present)
    }

    /// One agenda item from the topic. Empty proto (no topic, nothing discussed/decided,
    /// no actions) yields an empty agenda; otherwise fall back to a generic wording.
    private static func agendaItems(from proto: ProtocolDoc) -> [String] {
        if let topic = proto.topic, !topic.trimmingCharacters(in: .whitespaces).isEmpty {
            return [topic]
        }
        let hasContent = !proto.discussed.isEmpty || !proto.decisions.isEmpty || !proto.actions.isEmpty
        return hasContent ? ["Вопросы встречи"] : []
    }

    /// Numbered «1.1, 1.2 …» lines: decisions first, then actions rendered with
    /// responsible + due, falling back to «не назначен» / «не указан».
    private static func postanoviliItems(from proto: ProtocolDoc) -> [String] {
        var out: [String] = []
        for d in proto.decisions { out.append(d) }
        for a in proto.actions {
            let who = a.assignee?.trimmingCharacters(in: .whitespaces)
            let when = a.due?.trimmingCharacters(in: .whitespaces)
            let assignee = (who?.isEmpty == false) ? who! : "не назначен"
            let due = (when?.isEmpty == false) ? when! : "не указан"
            out.append("\(a.task). Ответственный — \(assignee), срок — \(due)")
        }
        return out.enumerated().map { idx, body in "1.\(idx + 1). \(body)" }
    }
}
