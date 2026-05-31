import Foundation

// MARK: - Data models

/// One diarized speaker turn (seconds), produced by the Diarizer.
public struct Turn: Sendable {
    public var start: Double
    public var end: Double
    public var speaker: String   // e.g. "SPEAKER_00"

    public init(start: Double, end: Double, speaker: String) {
        self.start = start
        self.end = end
        self.speaker = speaker
    }
}

/// One transcript line: a turn plus its recognized text.
public struct TranscriptLine: Sendable {
    public var start: Double
    public var end: Double
    public var speaker: String
    public var text: String

    public init(start: Double, end: Double, speaker: String, text: String) {
        self.start = start
        self.end = end
        self.speaker = speaker
        self.text = text
    }
}

// MARK: - Transcript writers (no normalization — raw ASR, matches the Python pipeline)

public enum TranscriptWriter {
    public static func timestamp(_ sec: Double) -> String {
        let s = max(0, sec)
        let h = Int(s) / 3600, m = (Int(s) % 3600) / 60, sec2 = Int(s) % 60
        let ms = Int((s - s.rounded(.down)) * 1000)
        return String(format: "%02d:%02d:%02d,%03d", h, m, sec2, ms)
    }

    /// Plain TXT: `[hh:mm:ss,ms] SPEAKER_XX: text` — best format for the LLM summary.
    public static func plainText(_ lines: [TranscriptLine]) -> String {
        lines.map { "[\(timestamp($0.start))] \($0.speaker): \($0.text)" }.joined(separator: "\n") + "\n"
    }

    /// SRT subtitles (for video).
    public static func srt(_ lines: [TranscriptLine]) -> String {
        var out = ""
        for (i, l) in lines.enumerated() {
            out += "\(i + 1)\n\(timestamp(l.start)) --> \(timestamp(l.end))\n[\(l.speaker)] \(l.text)\n\n"
        }
        return out
    }
}

// MARK: - Summary stage (native: shells out to the codex CLI — no in-app LLM, 0 extra RAM)

public struct CodexSummarizer {
    public var codexPath: String = "/opt/homebrew/bin/codex"

    public init(codexPath: String = "/opt/homebrew/bin/codex") {
        self.codexPath = codexPath
    }

    /// Writes the transcript + prompt into `workDir` and runs `codex exec` -> summary.md.
    public func summarize(transcript: String, workDir: URL) async throws -> String {
        try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
        try transcript.write(to: workDir.appendingPathComponent("transcript.txt"), atomically: true, encoding: .utf8)
        try Self.prompt.write(to: workDir.appendingPathComponent("PROMPT.md"), atomically: true, encoding: .utf8)

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: codexPath)
        proc.arguments = ["exec", "-C", workDir.path, "-s", "workspace-write",
                          "--skip-git-repo-check",
                          "Выполни инструкции из файла PROMPT.md в этой папке."]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        try proc.run()
        proc.waitUntilExit()

        let summaryURL = workDir.appendingPathComponent("summary.md")
        if let s = try? String(contentsOf: summaryURL, encoding: .utf8) { return s }
        let log = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        throw NSError(domain: "QazSpeech", code: 2,
                      userInfo: [NSLocalizedDescriptionKey: "codex produced no summary.md.\n\(log)"])
    }

    public static let prompt = """
    Прочитай файл `transcript.txt` в этой папке.

    Это диаризованный транскрипт казахско-русского подкаста:
    - формат строки: `[чч:мм:сс,мс] SPEAKER_XX: текст`
    - спикеров несколько (групповой подкаст)
    - речь смешанная: казахский + русский + code-switching внутри фраз
    - текст СЫРОЙ из ASR (без пунктуации, строчными буквами, возможны ошибки распознавания)
    - строки отсортированы по времени; реплики разных спикеров могут перекрываться

    Сделай саммари на **русском** языке:
    1. **О чём выпуск** — 4-6 предложений.
    2. **Ключевые тезисы** — список.
    3. **Участники** — что можно сказать по ролям спикеров (SPEAKER_XX).
    4. **Заметки по качеству** — где ASR/диаризация явно ошиблись.

    Не переписывай весь транскрипт. Только саммари. Сохрани результат в файл `summary.md`.
    """
}

// MARK: - Orchestrator: audio -> diarize -> per-turn ASR -> transcript -> (optional) summary

public struct Pipeline {
    public var asr: ASREngine
    public var diarizer: Diarizer

    public init(asr: ASREngine, diarizer: Diarizer) {
        self.asr = asr
        self.diarizer = diarizer
    }

    /// Progress callback fires per stage so the UI can update.
    public func run(audioURL: URL, progress: @escaping @Sendable (String) -> Void) async throws -> [TranscriptLine] {
        progress("Декодирование аудио → 16 kHz mono…")
        let samples = try AudioLoader.loadMono16k(url: audioURL)

        progress("Диаризация (определение спикеров)…")
        let turns = try await diarizer.diarize(samples: samples, sampleRate: 16000)

        progress("Распознавание по репликам (\(turns.count))…")
        var lines: [TranscriptLine] = []
        for (i, t) in turns.enumerated() {
            let a = Int(t.start * 16000), b = min(samples.count, Int(t.end * 16000))
            guard b > a else { continue }
            let text = try await asr.transcribe(Array(samples[a..<b]))
            if !text.isEmpty {
                lines.append(TranscriptLine(start: t.start, end: t.end, speaker: t.speaker, text: text))
            }
            progress("Распознавание \(i + 1)/\(turns.count)…")
        }
        return lines
    }
}
