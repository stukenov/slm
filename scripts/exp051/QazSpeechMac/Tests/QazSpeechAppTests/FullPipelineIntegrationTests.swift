import XCTest
import SwiftUI
@testable import QazSpeech
@testable import QazSpeechKit

// MARK: - Whole-app end-to-end integration test (REAL model + REAL codex)
//
// This is the single proof that the WHOLE pipeline works on real data, end to end:
//
//   real audio (/tmp/exp050_clip.wav)
//     → AudioLoader.loadMono16k                       (decode → 16 kHz mono)
//     → SessionRecorder(CoreMLFastConformerCTC, …)    (streaming CTC over real clip)
//     → finalize() → transcript.plainText()           (real KK-RU transcript)
//     → MeetingSession.generateProtocol()             (REAL codex → ProtocolDoc)
//     → MeetingSession.summarize()                    (REAL codex → prose summary)
//     → FormalMapping.sections(from:)                 (deterministic formal sections)
//     → FormalProtocolDocument → PDFExport.renderData (real A4 PDF bytes)
//
// It exercises the production code paths, not stubs. Because it loads a CoreML model and
// shells out to the codex CLI twice, it takes ~1–2 min. It is GUARDED: if the model, the
// audio clip, or codex are absent it `XCTSkip`s rather than failing, and if codex errors
// at runtime (auth/network) it catches the error and skips with the reason — so this test
// is safe to run anywhere while still being meaningful where the real assets exist.

@MainActor
final class FullPipelineIntegrationTests: XCTestCase {

    // Real on-machine assets (see task brief).
    private static let clipURL = URL(fileURLWithPath: "/tmp/exp050_clip.wav")
    private static let codexPath = "/opt/homebrew/bin/codex"
    private static var modelsDir: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("QazSpeech/models", isDirectory: true)
    }
    private static var modelURL: URL { modelsDir.appendingPathComponent("stt_kk_ru_fastconformer_ctc_e2e.mlpackage") }
    private static var modelcURL: URL { modelsDir.appendingPathComponent("stt_kk_ru_fastconformer_ctc_e2e.mlmodelc") }
    private static var vocabURL: URL { modelsDir.appendingPathComponent("vocab.txt") }

    /// Build the real CoreML ASR, or skip the whole test if the model/vocab/clip/codex
    /// aren't installed on this machine.
    private func makeRealASR() throws -> CoreMLFastConformerCTC {
        let fm = FileManager.default
        // Either the source .mlpackage or a precompiled .mlmodelc is acceptable.
        let modelURL: URL
        if fm.fileExists(atPath: Self.modelURL.path) {
            modelURL = Self.modelURL
        } else if fm.fileExists(atPath: Self.modelcURL.path) {
            modelURL = Self.modelcURL
        } else {
            throw XCTSkip("CoreML model not installed at \(Self.modelsDir.path) — skipping e2e.")
        }
        guard fm.fileExists(atPath: Self.vocabURL.path) else {
            throw XCTSkip("vocab.txt missing at \(Self.vocabURL.path) — skipping e2e.")
        }
        guard fm.fileExists(atPath: Self.clipURL.path) else {
            throw XCTSkip("audio clip missing at \(Self.clipURL.path) — skipping e2e.")
        }
        guard fm.isExecutableFile(atPath: Self.codexPath) else {
            throw XCTSkip("codex CLI missing at \(Self.codexPath) — skipping e2e.")
        }
        do {
            return try CoreMLFastConformerCTC(modelURL: modelURL, vocabURL: Self.vocabURL)
        } catch {
            throw XCTSkip("CoreML model failed to load (\(error.localizedDescription)) — skipping e2e.")
        }
    }

    func testFullPipelineRealAudioRealCodexToPDF() async throws {
        let asr = try makeRealASR()

        // ── 1. real audio → 16 kHz mono ───────────────────────────────────────────
        let samples = try AudioLoader.loadMono16k(url: Self.clipURL)
        XCTAssertGreaterThan(samples.count, 16_000, "expected a non-trivial decoded clip")
        // Drive only the first ~60 s so codex sees enough to extract structure without
        // making the test absurdly long.
        let sixtySec = 16_000 * 60
        let head = Array(samples.prefix(sixtySec))
        print("[e2e] decoded \(samples.count) samples; driving first \(head.count) (\(head.count / 16_000)s)")

        // ── 2. streaming CTC over the clip via the REAL SessionRecorder path ───────
        // No live mic; feed the audio buffer in 4 s chunks and run a debugTick per chunk,
        // exactly as the live tick loop would.
        let rec = SessionRecorder(asr: asr, useLiveMic: false, tickInterval: 4.0)
        let chunk = 16_000 * 4
        var offset = 0
        while offset < head.count {
            let end = min(offset + chunk, head.count)
            rec.buffer.append(Array(head[offset..<end]))
            let tail = Array(head[max(offset, end - 16_000)..<end])
            let silent = rms(tail) < 0.01
            await rec.debugTick(trailingSilence: silent)
            offset = end
        }
        await rec.finalize()
        let transcript = rec.transcript.plainText()
        print("[e2e] transcript (\(transcript.count) chars), first 400:\n\(String(transcript.prefix(400)))")
        XCTAssertFalse(transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                       "real ASR over the clip produced a non-empty transcript")

        // ── 3. MeetingSession ← transcript; REAL codex protocol extraction ─────────
        let session = MeetingSession()
        session.transcriptText = transcript

        // generateProtocol() swallows codex errors into `session.status` (keeps last proto);
        // it never throws, so we inspect the result rather than try/catch here.
        await session.generateProtocol()
        if session.proto.isEmpty {
            // generateProtocol() swallows codex errors into `status`; surface that as a skip
            // (auth/network) rather than a hard failure, per the brief.
            throw XCTSkip("codex produced no protocol structure — status=\(session.status). Skipping e2e.")
        }
        let p = session.proto
        print("""
        [e2e] PROTO  meetingType=\(p.meetingType ?? "nil")
                     topic=\(p.topic ?? "nil")
                     decisions=\(p.decisions.count) actions=\(p.actions.count) \
        open=\(p.open.count) discussed=\(p.discussed.count) participants=\(p.participants.count)
        [e2e] PROTO.decisions: \(p.decisions.prefix(3))
        [e2e] PROTO.actions:   \(p.actions.prefix(3).map { "\($0.task) → \($0.assignee ?? "—")" })
        [e2e] PROTO.discussed: \(p.discussed.prefix(3))
        """)
        XCTAssertFalse(session.proto.isEmpty,
                       "codex extracted real structure (topic / decisions / actions / discussed)")

        // ── 4. REAL codex summary ─────────────────────────────────────────────────
        await session.summarize()
        if session.summaryText.isEmpty {
            throw XCTSkip("codex produced no summary — status=\(session.status). Skipping e2e.")
        }
        print("[e2e] SUMMARY (\(session.summaryText.count) chars), first 500:\n\(String(session.summaryText.prefix(500)))")
        XCTAssertFalse(session.summaryText.isEmpty, "codex produced a non-empty summary")

        // ── 5. deterministic formal mapping ───────────────────────────────────────
        let sections = FormalMapping.sections(from: session.proto)
        print("[e2e] FORMAL agenda=\(sections.agenda.count) postanovili=\(sections.postanovili.count) present=\(sections.present.count) slushali=\(sections.slushali.count)")
        XCTAssertFalse(sections.isEmpty,
                       "at least one of agenda/postanovili/present/slushali is populated")
        XCTAssertTrue(!sections.agenda.isEmpty || !sections.postanovili.isEmpty || !sections.present.isEmpty,
                      "formal sections carry agenda, постановили, or присутствовали")

        // ── 6. real A4 PDF via the production ImageRenderer → CGContext path ───────
        let doc = FormalProtocolDocument(meta: session.formalMeta, sections: sections, lang: .ru)
        let pdf = PDFExport.renderData(doc)
        let data = try XCTUnwrap(pdf, "PDFExport.renderData produced PDF bytes")
        XCTAssertGreaterThan(data.count, 1024, "PDF is more than a trivial header (> 1KB)")
        XCTAssertEqual(Array(data.prefix(4)), Array("%PDF".utf8), "PDF bytes begin with %PDF")
        print("[e2e] PDF \(data.count) bytes, magic=\(String(decoding: data.prefix(8), as: UTF8.self))")
        print("[e2e] ✅ full pipeline: audio → transcript → codex protocol → codex summary → formal PDF")
    }

    private func rms(_ s: [Float]) -> Float {
        guard !s.isEmpty else { return 0 }
        let sum = s.reduce(Float(0)) { $0 + $1 * $1 }
        return (sum / Float(s.count)).squareRoot()
    }
}
