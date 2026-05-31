import Foundation

/// Turns a raw KK-RU transcript into a structured `ProtocolDoc` by running the
/// codex CLI and parsing the JSON it writes. The live codex call is a thin
/// wrapper over `Process` (manually verified); the parse/merge logic lives in
/// `ProtocolDoc` and is unit-tested separately with canned JSON.
public actor ProtocolEngine {
    public let codexPath: String

    public init(codexPath: String = "/opt/homebrew/bin/codex") {
        self.codexPath = codexPath
    }

    /// Writes `transcript.txt`, `prompt.md`, and (if `previous != nil`)
    /// `protocol_prev.json` into `workDir`, runs `codex exec`, then reads back and
    /// parses `protocol.json`. Returns `previous?.merged(with: parsed) ?? parsed`.
    /// Throws a descriptive error if codex produces no `protocol.json`.
    public func extract(transcript: String,
                        previous: ProtocolDoc? = nil,
                        workDir: URL) async throws -> ProtocolDoc {
        let fm = FileManager.default
        try fm.createDirectory(at: workDir, withIntermediateDirectories: true)

        try transcript.write(to: workDir.appendingPathComponent("transcript.txt"),
                             atomically: true, encoding: .utf8)
        try Self.prompt.write(to: workDir.appendingPathComponent("prompt.md"),
                             atomically: true, encoding: .utf8)
        if let previous {
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            let prevData = try enc.encode(previous)
            try prevData.write(to: workDir.appendingPathComponent("protocol_prev.json"))
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: codexPath)
        proc.arguments = ["exec", "-C", workDir.path, "-s", "workspace-write",
                          "--skip-git-repo-check",
                          "Выполни инструкции из файла prompt.md в этой папке. "
                          + "Прочитай transcript.txt"
                          + (previous != nil ? " и protocol_prev.json" : "")
                          + " и запиши результат СТРОГО в файл protocol.json."]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        try proc.run()
        proc.waitUntilExit()

        let outURL = workDir.appendingPathComponent("protocol.json")
        guard let data = try? Data(contentsOf: outURL) else {
            let log = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            throw NSError(domain: "QazSpeech.ProtocolEngine", code: 3,
                          userInfo: [NSLocalizedDescriptionKey:
                            "codex produced no protocol.json at \(outURL.path).\n\(log)"])
        }
        let parsed = try ProtocolDoc.parse(data)
        return previous?.merged(with: parsed) ?? parsed
    }

    public static let prompt = """
    Ты — ассистент для делового пользователя (руководитель / сотрудник), которому нужен
    короткий рабочий протокол встречи. Твоя задача — извлечь из транскрипта структуру и
    записать её СТРОГО в файл `protocol.json`.

    Прочитай файл `transcript.txt` в этой папке.
    - формат строки: `[чч:мм:сс,мс] SPEAKER_XX: текст`
    - речь смешанная: казахский + русский + code-switching внутри фраз
    - текст СЫРОЙ из ASR: без пунктуации, строчными буквами, возможны ошибки распознавания
    - строки отсортированы по времени; реплики разных спикеров могут перекрываться

    Если в папке есть файл `protocol_prev.json` — это предыдущая версия протокола этой же
    встречи. Используй её как контекст: сохраняй уже найденные пункты, обновляй и дополняй их,
    а не переписывай с нуля. Для поручений сохраняй те же `id`, что и в предыдущей версии,
    если речь идёт о том же поручении.

    АВТОМАТИЧЕСКИ определи тип встречи (`meetingType`) — одно из значений:
    "Бизнес-обзор", "1:1", "Стендап", "Собеседование", "Подкаст", "Лекция", "Встреча".
    Если не уверен — выбери "Встреча".

    Запиши результат СТРОГО в виде ОДНОГО JSON-объекта в файл `protocol.json`.
    JSON должен ТОЧНО соответствовать этим ключам (никаких других ключей):

    {
      "meetingType": "строка — тип встречи (см. список выше)",
      "topic": "строка — о чём встреча, кратко",
      "decisions": ["список принятых решений"],
      "actions": [
        {
          "id": "короткий стабильный идентификатор, например a1, a2",
          "task": "что нужно сделать (задача)",
          "assignee": "исполнитель — кто отвечает, или null",
          "due": "срок выполнения, или null",
          "t": "таймкод из транскрипта (чч:мм:сс или мм:сс), или null"
        }
      ],
      "open": ["открытые вопросы, на которые нет ответа"],
      "discussed": ["что обсуждалось, кратко по пунктам"],
      "participants": ["участники, если их имена/роли понятны из транскрипта"]
    }

    Правила:
    - Извлекай поручения как элементы `actions`: исполнитель → `assignee`, задача → `task`,
      срок → `due`. Каждому поручению дай короткий стабильный `id` (a1, a2, …).
    - Если исполнитель или срок НЕ названы явно — ставь `null`.
      НИКОГДА не выдумывай имена людей или сроки, которых нет в транскрипте.
    - Не переписывай весь транскрипт — только структуру.
    - Учитывай возможные ошибки ASR и смешение казахского и русского; восстанавливай смысл
      по контексту, но не добавляй фактов, которых в транскрипте нет.
    - Все строки протокола пиши на русском языке.
    - В файл `protocol.json` запиши ТОЛЬКО JSON-объект, без markdown, без пояснений,
      без обрамляющих ``` блоков.
    """
}
