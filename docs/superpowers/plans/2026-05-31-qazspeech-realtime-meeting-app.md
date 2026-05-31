# QazSpeech Real-time Meeting App — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the validated CoreML KK-RU ASR + the design prototype into a working native macOS app that records a meeting live, shows a streaming transcript, builds a live codex "Протокол" with action items, names speakers on the fly, and exports a Kazakhstan legally-significant Официальный протокол as PDF.

**Architecture:** A SwiftPM package split into a testable `QazSpeechKit` library (engines + models, no SwiftUI) and a thin `QazSpeech` executable (SwiftUI views from the prototype, bound to the library via `@Observable` view models). Live audio: `AVAudioEngine` tap → ring buffer → a **chunk-commit streaming transcriber** over the fixed-30s `CoreMLFastConformerCTC` (settled = sealed chunks, interim = the in-progress chunk re-decoded each tick; chunk seals on VAD silence or ≥20s). Meeting-intelligence: a debounced, single-flight `Process(codex)` engine returning JSON merged by id. Persistence: `Codable` documents under Application Support. PDF: SwiftUI `ImageRenderer` at A4.

**Tech Stack:** Swift 6.2 / macOS 26, SwiftUI + Liquid Glass, AVFoundation, CoreML (Float16 fixed-window CTC, already validated at 0.77% CER), Accelerate (vDSP RMS), Foundation `Process` (codex CLI), XCTest.

---

## Scope check & milestone roadmap

This spec spans several independent subsystems. Per the writing-plans scope rule, it is delivered as **five sequential plans**, each shipping working, testable software on its own. **This document fully details Plan A (M1–M3)** — the live transcription engine — because it is the foundation and rests on already-validated tech. Plans B–E are scoped here (file plan + interfaces + acceptance) and will be expanded to full task-by-task plans when reached.

| Plan | Milestones | Ships (working software) |
|------|-----------|--------------------------|
| **A — Live Transcription Engine** (detailed below) | M1 recorder+meter · M2 streaming ASR · M3 stop→diarize→finalize | Record a meeting → live settled/interim transcript → Stop → diarized `SPEAKER_XX` transcript, autosaved. |
| **B — Meeting Intelligence** | M4 codex протокол engine | Live "Протокол" (О чём/Решения/Поручения/Открытые) + Саммари, single-flight codex, JSON merge-by-id. |
| **C — Speaker Naming** | M5 rail + reconciliation | Name provisional voices live; names propagate to transcript+протокол; reconcile to final speakers at Stop. |
| **D — Projects & Persistence** | M6 documents shell | NavigationSplitView wired to real Project/Session store; create/open/persist. |
| **E — Formal Protocol & Export** | M7 KZ Официальный + M8 PDF/polish | Editable bilingual KZ протокол with bureaucratic form, draft/final lock, versions, ImageRenderer→PDF export. |

**Design source of truth:** `scripts/exp051/QazSpeechMac/docs/MeetingMode-DesignSpec.md`, `docs/Projects-Speakers-FormalProtocol-DesignSpec.md`, `DESIGN_realtime_meeting.md`.

**Working directory for all paths below:** `scripts/exp051/QazSpeechMac/`.

---

## File structure (Plan A)

**Restructure to a testable library + executable:**
- `Package.swift` — add `QazSpeechKit` library target, `QazSpeech` executable depends on it, `QazSpeechKitTests` test target.
- `Sources/QazSpeechKit/` — NEW. Engine + models, **no SwiftUI** (pure logic, unit-testable):
  - `ASR.swift`, `Audio.swift`, `Diarizer.swift`, `Pipeline.swift` — **moved** from `Sources/QazSpeech/` (existing CoreML/VAD/transcript code).
  - `AudioRingBuffer.swift` — thread-safe Float ring buffer + RMS readout.
  - `LiveRecorder.swift` — AVAudioEngine capture → ring buffer; mic permission.
  - `StreamingTranscriber.swift` — chunk-commit streaming over `CoreMLFastConformerCTC`.
  - `LiveTranscript.swift` — settled lines + interim model + turn boundaries.
  - `SessionRecorder.swift` — `@Observable` orchestrator (recorder + transcriber + autosave + finalize); the UI's single source of truth.
- `Sources/QazSpeech/` — SwiftUI only: `QazSpeechApp.swift`, `ShellView.swift`, `MeetingDetailView.swift`, `ProtocolViews.swift`, `OfficialProtocolView.swift`, `Theme.swift`, `DemoData.swift` (gallery stays for design review). These `import QazSpeechKit`.
- `Tests/QazSpeechKitTests/` — NEW: `AudioRingBufferTests.swift`, `StreamingTranscriberTests.swift`, `LiveTranscriptTests.swift`, `SessionRecorderTests.swift`.

---

## Task 0: Restructure into a testable library + executable

**Files:**
- Modify: `Package.swift`
- Move: `Sources/QazSpeech/{ASR,Audio,Diarizer,Pipeline}.swift` → `Sources/QazSpeechKit/`
- Create: `Tests/QazSpeechKitTests/SmokeTests.swift`

- [ ] **Step 1: Rewrite `Package.swift` with library + exe + test targets**

```swift
// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "QazSpeech",
    platforms: [.macOS("26.0")],
    targets: [
        .target(
            name: "QazSpeechKit",
            path: "Sources/QazSpeechKit",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "QazSpeech",
            dependencies: ["QazSpeechKit"],
            path: "Sources/QazSpeech",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "QazSpeechKitTests",
            dependencies: ["QazSpeechKit"],
            path: "Tests/QazSpeechKitTests",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
```

- [ ] **Step 2: Move the four engine files into the Kit and mark public API**

Run: `mkdir -p Sources/QazSpeechKit Tests/QazSpeechKitTests && git mv Sources/QazSpeech/ASR.swift Sources/QazSpeech/Audio.swift Sources/QazSpeech/Diarizer.swift Sources/QazSpeech/Pipeline.swift Sources/QazSpeechKit/`

Then add `public` to the types/methods the executable uses. In `ASR.swift`: `public protocol ASREngine`, `public func transcribe`, `public final class CoreMLFastConformerCTC` + `public init`, `public struct NullASR` + `public init() {}`. In `Audio.swift`: `public enum AudioLoader` + `public static func loadMono16k`. In `Diarizer.swift`: `public protocol Diarizer`, `public struct EnergyVADDiarizer` + `public init()` + `public func diarize`, `public struct Turn` + public members. In `Pipeline.swift`: `public` on `Turn`, `TranscriptLine`, `TranscriptWriter`, `CodexSummarizer`, `Pipeline` and their members the app calls.

- [ ] **Step 3: Write a smoke test that imports the Kit**

```swift
import XCTest
@testable import QazSpeechKit

final class SmokeTests: XCTestCase {
    func testTimestampFormatting() {
        XCTAssertEqual(TranscriptWriter.timestamp(3661.5), "01:01:01,500")
    }
    func testVocabBlankId() throws {
        // SentencePieceVocab decode collapses repeats and drops blanks
        let v = SentencePieceVocab(pieces: ["▁сал", "ем", "▁де"])
        XCTAssertEqual(v.decodeCTC([0, 0, 1, v.blankId, 2]), "сал ем де")
    }
}
```

Note: this requires `SentencePieceVocab` to gain a `public init(pieces: [String])` and `public func decodeCTC`. Add them in `ASR.swift`.

- [ ] **Step 4: Build and run tests**

Run: `swift build && swift test`
Expected: PASS (2 tests). Fix any missing `public` until the executable target and tests both compile.

- [ ] **Step 5: Verify the app still launches**

Run: `swift run QazSpeech` (then quit). Expected: window opens, gallery still works (no behavior change yet).

- [ ] **Step 6: Commit**

```bash
git add -A scripts/exp051/QazSpeechMac
git commit -m "refactor(exp051): split QazSpeechKit library from executable for testability"
```

---

## Task 1: AudioRingBuffer (thread-safe Float buffer + RMS)

**Files:**
- Create: `Sources/QazSpeechKit/AudioRingBuffer.swift`
- Test: `Tests/QazSpeechKitTests/AudioRingBufferTests.swift`

- [ ] **Step 1: Write failing tests**

```swift
import XCTest
import Accelerate
@testable import QazSpeechKit

final class AudioRingBufferTests: XCTestCase {
    func testAppendAndTotalCount() {
        let b = AudioRingBuffer(capacity: 16000 * 60)
        b.append([Float](repeating: 0.5, count: 1000))
        XCTAssertEqual(b.totalAppended, 1000)
    }

    func testLastSecondsReturnsTail() {
        let b = AudioRingBuffer(capacity: 16000 * 60)
        b.append((0..<16000).map { Float($0) })   // 1s of ramp
        let last = b.lastSamples(seconds: 0.5, sampleRate: 16000)
        XCTAssertEqual(last.count, 8000)
        XCTAssertEqual(last.first, 8000)           // tail starts halfway
    }

    func testRangeByGlobalIndex() {
        let b = AudioRingBuffer(capacity: 16000 * 60)
        b.append((0..<1000).map { Float($0) })
        let seg = b.samples(from: 100, to: 200)    // global indices
        XCTAssertEqual(seg.count, 100)
        XCTAssertEqual(seg.first, 100)
    }

    func testRMSOfLastWindow() {
        let b = AudioRingBuffer(capacity: 16000)
        b.append([Float](repeating: 1.0, count: 320))
        XCTAssertEqual(b.rms(lastSamples: 320), 1.0, accuracy: 1e-4)
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `swift test --filter AudioRingBufferTests`
Expected: FAIL — `AudioRingBuffer` not found.

- [ ] **Step 3: Implement `AudioRingBuffer`**

```swift
import Foundation
import Accelerate

/// Thread-safe mono Float audio buffer. Keeps the last `capacity` samples; exposes
/// tail windows (for the rolling ASR window + meter) and global-index slices
/// (so the transcriber can address audio by absolute position). A serial queue
/// guards all access — the AVAudioEngine tap thread writes, the UI/ASR read.
public final class AudioRingBuffer {
    private var storage: [Float]
    private let capacity: Int
    private var head = 0                 // next write position (mod capacity)
    private var filled = false
    public private(set) var totalAppended = 0
    private let q = DispatchQueue(label: "qaz.ringbuffer")

    public init(capacity: Int) {
        self.capacity = capacity
        self.storage = [Float](repeating: 0, count: capacity)
    }

    public func append(_ samples: [Float]) {
        q.sync {
            for s in samples {
                storage[head] = s
                head = (head + 1) % capacity
                if head == 0 { filled = true }
            }
            totalAppended += samples.count
        }
    }

    /// Absolute global index of the oldest sample still in the buffer.
    private var oldestGlobalIndex: Int { filled ? totalAppended - capacity : 0 }

    /// Samples in global-index range [from, to) (clamped to what's retained).
    public func samples(from: Int, to: Int) -> [Float] {
        q.sync {
            let lo = max(from, oldestGlobalIndex), hi = min(to, totalAppended)
            guard hi > lo else { return [] }
            var out = [Float](); out.reserveCapacity(hi - lo)
            for g in lo..<hi {
                let pos = (head - (totalAppended - g) + capacity * 2) % capacity
                out.append(storage[pos])
            }
            return out
        }
    }

    public func lastSamples(seconds: Double, sampleRate: Int) -> [Float] {
        let n = Int(seconds * Double(sampleRate))
        return samples(from: max(0, totalAppended - n), to: totalAppended)
    }

    public func rms(lastSamples n: Int) -> Float {
        let s = samples(from: max(0, totalAppended - n), to: totalAppended)
        guard !s.isEmpty else { return 0 }
        var ms: Float = 0
        vDSP_measqv(s, 1, &ms, vDSP_Length(s.count))
        return sqrt(ms)
    }
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `swift test --filter AudioRingBufferTests`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add Sources/QazSpeechKit/AudioRingBuffer.swift Tests/QazSpeechKitTests/AudioRingBufferTests.swift
git commit -m "feat(exp051): AudioRingBuffer with global-index slices and RMS"
```

---

## Task 2: LiveTranscript model (settled lines + interim + turns)

**Files:**
- Create: `Sources/QazSpeechKit/LiveTranscript.swift`
- Test: `Tests/QazSpeechKitTests/LiveTranscriptTests.swift`

- [ ] **Step 1: Write failing tests**

```swift
import XCTest
@testable import QazSpeechKit

final class LiveTranscriptTests: XCTestCase {
    func testSealMovesInterimToSettled() {
        var t = LiveTranscript()
        t.setInterim("асхат сметаны", startSec: 10, endSec: 13, voice: "A")
        XCTAssertEqual(t.settled.count, 0)
        t.sealInterim()
        XCTAssertEqual(t.settled.count, 1)
        XCTAssertEqual(t.settled[0].text, "асхат сметаны")
        XCTAssertEqual(t.interim, "")
    }

    func testSealIgnoresEmptyInterim() {
        var t = LiveTranscript()
        t.sealInterim()
        XCTAssertEqual(t.settled.count, 0)
    }

    func testVoiceChangeMarksDivider() {
        var t = LiveTranscript()
        t.setInterim("a", startSec: 0, endSec: 1, voice: "A"); t.sealInterim()
        t.setInterim("b", startSec: 1, endSec: 2, voice: "B"); t.sealInterim()
        XCTAssertTrue(t.settled[1].voiceChanged)
        XCTAssertFalse(t.settled[0].voiceChanged)
    }

    func testPlainTextRender() {
        var t = LiveTranscript()
        t.setInterim("сәлем", startSec: 0, endSec: 1, voice: "A"); t.sealInterim()
        XCTAssertEqual(t.plainText(), "[00:00:00,000] A: сәлем\n")
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `swift test --filter LiveTranscriptTests`
Expected: FAIL — `LiveTranscript` not found.

- [ ] **Step 3: Implement `LiveTranscript`**

```swift
import Foundation

public struct SettledLine: Identifiable, Sendable {
    public let id = UUID()
    public var startSec: Double
    public var endSec: Double
    public var voice: String        // provisional ("A") or final ("SPEAKER_01")
    public var text: String
    public var voiceChanged: Bool   // true if voice differs from the previous line
}

/// The live transcript: a list of sealed `settled` lines plus the current `interim`
/// chunk text being re-decoded each tick. Sealing promotes interim → settled.
public struct LiveTranscript: Sendable {
    public private(set) var settled: [SettledLine] = []
    public private(set) var interim: String = ""
    private var interimStart = 0.0, interimEnd = 0.0, interimVoice = ""

    public init() {}

    public mutating func setInterim(_ text: String, startSec: Double, endSec: Double, voice: String) {
        interim = text; interimStart = startSec; interimEnd = endSec; interimVoice = voice
    }

    @discardableResult
    public mutating func sealInterim() -> Bool {
        let t = interim.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { interim = ""; return false }
        let changed = settled.last?.voice != interimVoice
        settled.append(SettledLine(startSec: interimStart, endSec: interimEnd,
                                   voice: interimVoice, text: t, voiceChanged: changed))
        interim = ""
        return true
    }

    public func plainText() -> String {
        settled.map { "[\(TranscriptWriter.timestamp($0.startSec))] \($0.voice): \($0.text)" }
            .joined(separator: "\n") + "\n"
    }

    /// Replace all settled-line voices (used at Stop when final SPEAKER_XX arrive).
    public mutating func relabelVoices(_ map: [String: String]) {
        for i in settled.indices { if let f = map[settled[i].voice] { settled[i].voice = f } }
        for i in settled.indices {
            settled[i].voiceChanged = i > 0 && settled[i].voice != settled[i-1].voice
        }
    }
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `swift test --filter LiveTranscriptTests`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add Sources/QazSpeechKit/LiveTranscript.swift Tests/QazSpeechKitTests/LiveTranscriptTests.swift
git commit -m "feat(exp051): LiveTranscript settled/interim model with voice dividers"
```

---

## Task 3: StreamingTranscriber (chunk-commit policy over the 30s CoreML model)

**The policy (decided):** maintain `chunkStartSec`. Each tick, transcribe audio `[chunkStartSec, now]` (clamped to ≤30s — the model's fixed window) → that string is the **interim**. Seal the chunk (interim→settled, advance `chunkStartSec = now`) when **either** the chunk length ≥ `maxChunkSec` (20s) **or** a trailing silence gap ≥ `silenceSealSec` (0.8s) is detected from RMS. This needs no word-level alignment and reuses the validated fixed-window model.

**Files:**
- Create: `Sources/QazSpeechKit/StreamingTranscriber.swift`
- Test: `Tests/QazSpeechKitTests/StreamingTranscriberTests.swift`

- [ ] **Step 1: Write failing tests (with a stub ASR so no model/audio needed)**

```swift
import XCTest
@testable import QazSpeechKit

/// Deterministic stub: returns text proportional to sample count so we can assert
/// chunk windows without a CoreML model.
final class StubASR: ASREngine {
    var lastCount = 0
    func transcribe(_ samples: [Float]) async throws -> String {
        lastCount = samples.count
        return samples.isEmpty ? "" : "w\(samples.count / 16000)"   // "wN" = N seconds
    }
}

final class StreamingTranscriberTests: XCTestCase {
    func testInterimUpdatesWithoutSealingUnderThresholds() async throws {
        let asr = StubASR()
        let st = StreamingTranscriber(asr: asr, sampleRate: 16000, maxChunkSec: 20, silenceSealSec: 0.8)
        let buf = AudioRingBuffer(capacity: 16000 * 60)
        buf.append([Float](repeating: 0.3, count: 16000 * 5))      // 5s of voice
        var tr = LiveTranscript()
        await st.tick(buffer: buf, transcript: &tr, hasTrailingSilence: false)
        XCTAssertEqual(tr.interim, "w5")        // decoded 5s
        XCTAssertEqual(tr.settled.count, 0)     // not sealed yet
    }

    func testSealsOnSilence() async throws {
        let st = StreamingTranscriber(asr: StubASR(), sampleRate: 16000, maxChunkSec: 20, silenceSealSec: 0.8)
        let buf = AudioRingBuffer(capacity: 16000 * 60)
        buf.append([Float](repeating: 0.3, count: 16000 * 4))
        var tr = LiveTranscript()
        await st.tick(buffer: buf, transcript: &tr, hasTrailingSilence: true)   // silence → seal
        XCTAssertEqual(tr.settled.count, 1)
        XCTAssertEqual(tr.settled[0].text, "w4")
        XCTAssertEqual(tr.interim, "")
    }

    func testSealsOnMaxChunk() async throws {
        let st = StreamingTranscriber(asr: StubASR(), sampleRate: 16000, maxChunkSec: 20, silenceSealSec: 0.8)
        let buf = AudioRingBuffer(capacity: 16000 * 60)
        buf.append([Float](repeating: 0.3, count: 16000 * 21))    // 21s > 20s max
        var tr = LiveTranscript()
        await st.tick(buffer: buf, transcript: &tr, hasTrailingSilence: false)
        XCTAssertEqual(tr.settled.count, 1)                        // sealed by length
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `swift test --filter StreamingTranscriberTests`
Expected: FAIL — `StreamingTranscriber` not found.

- [ ] **Step 3: Implement `StreamingTranscriber`**

```swift
import Foundation

/// Drives the fixed-window CoreML CTC model as a streaming recognizer via a
/// chunk-commit policy. Stateless across ticks except for `chunkStartGlobal`.
public actor StreamingTranscriber {
    private let asr: ASREngine
    private let sr: Int
    private let maxChunkSec: Double
    private let silenceSealSec: Double
    private var chunkStartGlobal = 0
    private var voiceCounter = 0
    private var currentVoice = "A"

    public init(asr: ASREngine, sampleRate: Int = 16000,
                maxChunkSec: Double = 20, silenceSealSec: Double = 0.8) {
        self.asr = asr; self.sr = sampleRate
        self.maxChunkSec = maxChunkSec; self.silenceSealSec = silenceSealSec
    }

    /// One streaming step. Re-decodes the current chunk into `transcript.interim`;
    /// seals it when length or trailing silence crosses thresholds. `hasTrailingSilence`
    /// is supplied by the caller from the RMS meter (RMS below floor for silenceSealSec).
    public func tick(buffer: AudioRingBuffer, transcript: inout LiveTranscript,
                     hasTrailingSilence: Bool) async {
        if chunkStartGlobal == 0 { chunkStartGlobal = max(0, buffer.totalAppended - 1) }
        let now = buffer.totalAppended
        let chunkLenSec = Double(now - chunkStartGlobal) / Double(sr)
        guard chunkLenSec > 0.2 else { return }

        // window is the chunk, capped to the model's 30s field of view
        let windowStart = max(chunkStartGlobal, now - 30 * sr)
        let samples = buffer.samples(from: windowStart, to: now)
        let text = (try? await asr.transcribe(samples)) ?? ""

        let startSec = Double(chunkStartGlobal) / Double(sr)
        let endSec = Double(now) / Double(sr)
        transcript.setInterim(text, startSec: startSec, endSec: endSec, voice: currentVoice)

        if hasTrailingSilence || chunkLenSec >= maxChunkSec {
            if transcript.sealInterim() {
                chunkStartGlobal = now
                if hasTrailingSilence {     // a pause is a turn boundary candidate
                    voiceCounter += 1
                    currentVoice = String(UnicodeScalar(65 + voiceCounter % 26)!)
                }
            }
        }
    }

    public func reset() { chunkStartGlobal = 0; voiceCounter = 0; currentVoice = "A" }
}
```

> Note: provisional voice labeling here is a placeholder cycling A/B/C on pauses; Plan C (M5) replaces it with the VAD-similarity voice tracker. Keeping it simple now lets M1–M3 ship.

- [ ] **Step 4: Run tests to verify they pass**

Run: `swift test --filter StreamingTranscriberTests`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add Sources/QazSpeechKit/StreamingTranscriber.swift Tests/QazSpeechKitTests/StreamingTranscriberTests.swift
git commit -m "feat(exp051): chunk-commit StreamingTranscriber over fixed-window CTC"
```

---

## Task 4: LiveRecorder (AVAudioEngine capture + mic permission)

**Files:**
- Create: `Sources/QazSpeechKit/LiveRecorder.swift`
- Test: `Tests/QazSpeechKitTests/LiveRecorderTests.swift` (format-conversion logic only; engine I/O is verified manually in Task 6)

- [ ] **Step 1: Write a failing test for the downmix/resample helper**

```swift
import XCTest
import AVFoundation
@testable import QazSpeechKit

final class LiveRecorderTests: XCTestCase {
    func testDownmixStereoToMono() {
        let interleavedStereo: [Float] = [0.0, 1.0, 0.2, 0.4]   // L,R,L,R
        let mono = LiveRecorder.downmixToMono(interleavedStereo, channels: 2)
        XCTAssertEqual(mono, [0.5, 0.3], accuracy: 1e-5)
    }
}
```

Add an `XCTAssertEqual([Float], [Float], accuracy:)` helper at file scope:

```swift
func XCTAssertEqual(_ a: [Float], _ b: [Float], accuracy: Float, file: StaticString = #file, line: UInt = #line) {
    XCTAssertEqual(a.count, b.count, file: file, line: line)
    for (x, y) in zip(a, b) { XCTAssertEqual(x, y, accuracy: accuracy, file: file, line: line) }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `swift test --filter LiveRecorderTests`
Expected: FAIL — `LiveRecorder` not found.

- [ ] **Step 3: Implement `LiveRecorder`**

```swift
import Foundation
import AVFoundation

public enum MicPermission { case granted, denied, undetermined }

/// Captures the default input device via AVAudioEngine, converts every tap buffer
/// to 16 kHz mono Float, and appends into the supplied AudioRingBuffer.
public final class LiveRecorder {
    private let engine = AVAudioEngine()
    private var converter: AVAudioConverter?
    private let out = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                    sampleRate: 16000, channels: 1, interleaved: false)!
    public let buffer: AudioRingBuffer

    public init(bufferSeconds: Int = 4 * 60 * 60) {           // up to 4h
        buffer = AudioRingBuffer(capacity: 16000 * bufferSeconds)
    }

    public static func permission() -> MicPermission {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: .granted; case .denied, .restricted: .denied; default: .undetermined
        }
    }
    public static func requestPermission() async -> Bool {
        await AVCaptureDevice.requestAccess(for: .audio)
    }

    static func downmixToMono(_ interleaved: [Float], channels: Int) -> [Float] {
        guard channels > 1 else { return interleaved }
        var mono = [Float](repeating: 0, count: interleaved.count / channels)
        for i in mono.indices {
            var sum: Float = 0
            for c in 0..<channels { sum += interleaved[i * channels + c] }
            mono[i] = sum / Float(channels)
        }
        return mono
    }

    public func start() throws {
        let input = engine.inputNode
        let inFormat = input.outputFormat(forBus: 0)
        converter = AVAudioConverter(from: inFormat, to: out)
        input.installTap(onBus: 0, bufferSize: 4096, format: inFormat) { [weak self] buf, _ in
            self?.ingest(buf)
        }
        try engine.start()
    }

    public func stop() { engine.inputNode.removeTap(onBus: 0); engine.stop() }

    private func ingest(_ inBuf: AVAudioPCMBuffer) {
        guard let converter else { return }
        let ratio = 16000.0 / inBuf.format.sampleRate
        let cap = AVAudioFrameCount(Double(inBuf.frameLength) * ratio) + 256
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: out, frameCapacity: cap) else { return }
        var err: NSError?
        var fed = false
        converter.convert(to: outBuf, error: &err) { _, status in
            if fed { status.pointee = .noDataNow; return nil }
            fed = true; status.pointee = .haveData; return inBuf
        }
        let n = Int(outBuf.frameLength)
        guard n > 0, let ch = outBuf.floatChannelData?[0] else { return }
        buffer.append(Array(UnsafeBufferPointer(start: ch, count: n)))
    }
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `swift test --filter LiveRecorderTests`
Expected: PASS (1 test).

- [ ] **Step 5: Add the mic-usage entitlement note (build config)**

Create `Sources/QazSpeech/Info.plist.note.md` documenting that the eventual Xcode `.app` target must set `NSMicrophoneUsageDescription = "QazSpeech распознаёт речь на устройстве. Аудио не покидает ваш Mac."`. (SwiftPM exec has no Info.plist; this is recorded for the packaging task in Plan E/M8.)

- [ ] **Step 6: Commit**

```bash
git add Sources/QazSpeechKit/LiveRecorder.swift Tests/QazSpeechKitTests/LiveRecorderTests.swift Sources/QazSpeech/Info.plist.note.md
git commit -m "feat(exp051): LiveRecorder AVAudioEngine capture to 16k mono ring buffer"
```

---

## Task 5: SessionRecorder (observable orchestrator + autosave)

**Files:**
- Create: `Sources/QazSpeechKit/SessionRecorder.swift`
- Test: `Tests/QazSpeechKitTests/SessionRecorderTests.swift`

- [ ] **Step 1: Write failing tests (drive with StubASR + manual buffer, no real mic)**

```swift
import XCTest
@testable import QazSpeechKit

@MainActor
final class SessionRecorderTests: XCTestCase {
    func testTickProducesInterimThenSeal() async {
        let rec = SessionRecorder(asr: StubASR(), useLiveMic: false)
        rec.buffer.append([Float](repeating: 0.3, count: 16000 * 3))
        await rec.debugTick(trailingSilence: false)
        XCTAssertFalse(rec.transcript.interim.isEmpty)
        rec.buffer.append([Float](repeating: 0.0, count: 16000))   // silence tail
        await rec.debugTick(trailingSilence: true)
        XCTAssertEqual(rec.transcript.settled.count, 1)
    }

    func testFinalizeRelabelsWithDiarizer() async {
        let rec = SessionRecorder(asr: StubASR(), diarizer: FixedDiarizer(), useLiveMic: false)
        rec.buffer.append([Float](repeating: 0.3, count: 16000 * 2))
        await rec.debugTick(trailingSilence: true)
        await rec.finalize()
        XCTAssertTrue(rec.transcript.settled.allSatisfy { $0.voice.hasPrefix("SPEAKER_") })
        XCTAssertEqual(rec.phase, .finalized)
    }
}

/// Diarizer stub: one speaker spanning everything.
struct FixedDiarizer: Diarizer {
    func diarize(samples: [Float], sampleRate: Int) async throws -> [Turn] {
        [Turn(start: 0, end: Double(samples.count)/Double(sampleRate), speaker: "SPEAKER_00")]
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `swift test --filter SessionRecorderTests`
Expected: FAIL — `SessionRecorder` not found.

- [ ] **Step 3: Implement `SessionRecorder`**

```swift
import Foundation
import Observation

public enum RecorderPhase: Sendable { case idle, recording, paused, finalizing, finalized, error }

@MainActor @Observable
public final class SessionRecorder {
    public private(set) var transcript = LiveTranscript()
    public private(set) var phase: RecorderPhase = .idle
    public private(set) var elapsedSec: Double = 0
    public private(set) var meterRMS: Float = 0
    public let buffer: AudioRingBuffer

    private let asr: ASREngine
    private let diarizer: Diarizer
    private let streamer: StreamingTranscriber
    private let recorder: LiveRecorder?
    private var tickTask: Task<Void, Never>?
    private var silenceRun = 0.0
    private let tickInterval = 4.0
    private let sessionDir: URL

    public init(asr: ASREngine,
                diarizer: Diarizer = EnergyVADDiarizer(),
                useLiveMic: Bool = true) {
        self.asr = asr
        self.diarizer = diarizer
        self.streamer = StreamingTranscriber(asr: asr)
        self.recorder = useLiveMic ? LiveRecorder() : nil
        self.buffer = recorder?.buffer ?? AudioRingBuffer(capacity: 16000 * 4 * 3600)
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        self.sessionDir = base.appendingPathComponent("QazSpeech/LiveSessions/\(Int(Date().timeIntervalSince1970))")
        try? FileManager.default.createDirectory(at: sessionDir, withIntermediateDirectories: true)
    }

    public func start() throws {
        try recorder?.start()
        phase = .recording
        tickTask = Task { [weak self] in
            while let self, !Task.isCancelled, self.phase == .recording {
                try? await Task.sleep(for: .seconds(self.tickInterval))
                await self.liveTick()
            }
        }
    }

    public func pause() { phase = .paused; recorder?.stop() }
    public func resume() throws { try recorder?.start(); phase = .recording }

    private func liveTick() async {
        let rms = buffer.rms(lastSamples: 16000)          // last 1s
        meterRMS = rms
        let silent = rms < 0.01
        silenceRun = silent ? silenceRun + tickInterval : 0
        await debugTick(trailingSilence: silenceRun >= 0.8)
        elapsedSec = Double(buffer.totalAppended) / 16000.0
        try? transcript.plainText().write(to: sessionDir.appendingPathComponent("transcript.txt"),
                                          atomically: true, encoding: .utf8)
    }

    /// Test seam: one streaming step without the timer/mic.
    public func debugTick(trailingSilence: Bool) async {
        var t = transcript
        await streamer.tick(buffer: buffer, transcript: &t, hasTrailingSilence: trailingSilence)
        transcript = t
    }

    public func finalize() async {
        phase = .finalizing
        tickTask?.cancel(); recorder?.stop()
        transcript.sealInterim()
        let all = buffer.samples(from: 0, to: buffer.totalAppended)
        if let turns = try? await diarizer.diarize(samples: all, sampleRate: 16000), !turns.isEmpty {
            // map each settled line's mid-time to the overlapping diarization turn
            var map: [String: String] = [:]
            for line in transcript.settled {
                let mid = (line.startSec + line.endSec) / 2
                if let turn = turns.first(where: { mid >= $0.start && mid <= $0.end }) ?? turns.last {
                    map[line.voice] = turn.speaker
                }
            }
            transcript.relabelVoices(map)
        }
        phase = .finalized
    }
}
```

> The `relabelVoices` mapping keyed by provisional voice is coarse for now (per-line overlap); Plan C replaces it with proper voice↔final reconciliation by turn-time overlap. Good enough to ship a finalized diarized transcript.

- [ ] **Step 4: Run tests to verify they pass**

Run: `swift test --filter SessionRecorderTests`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add Sources/QazSpeechKit/SessionRecorder.swift Tests/QazSpeechKitTests/SessionRecorderTests.swift
git commit -m "feat(exp051): SessionRecorder observable orchestrator with finalize+autosave"
```

---

## Task 6: Wire the live engine into MeetingDetailView (manual verification)

**Files:**
- Modify: `Sources/QazSpeech/MeetingDetailView.swift`
- Modify: `Sources/QazSpeech/ShellView.swift`

- [ ] **Step 1: Add a recorder to the detail view, keep the gallery for non-live scenes**

In `MeetingDetailView`, add `@State private var recorder: SessionRecorder?`. When `scene.live == .recording` and `recorder == nil`, construct it with the real CoreML model and start:

```swift
private func startLive() {
    guard recorder == nil else { return }
    let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("QazSpeech/models")
    let model = support.appendingPathComponent("stt_kk_ru_fastconformer_ctc_e2e.mlpackage")
    let vocab = support.appendingPathComponent("vocab.txt")
    let asr: ASREngine = (try? CoreMLFastConformerCTC(modelURL: model, vocabURL: vocab)) ?? NullASR()
    let r = SessionRecorder(asr: asr)
    recorder = r
    Task { @MainActor in
        if LiveRecorder.permission() == .undetermined { _ = await LiveRecorder.requestPermission() }
        try? r.start()
    }
}
```

Replace the static timer/meter/transcript in `liveBar`/`transcriptPane` with `recorder` values when present: `recorder?.elapsedSec` (format `HH:mm:ss`), `LevelMeter` reads `recorder?.meterRMS`, transcript renders `recorder?.transcript.settled` + `.interim`. Keep the `DemoData` fallback when `recorder == nil` (gallery/design scenes).

- [ ] **Step 2: Add a real Стоп → finalize**

Stop button action: `Task { await recorder?.finalize(); scene.live = .finalized }`.

- [ ] **Step 3: Build**

Run: `swift build`
Expected: Build complete.

- [ ] **Step 4: Manual verification (the real test for live audio)**

Run: `swift run QazSpeech`. In the app: select the "Запись + Протокол" scene is NOT needed — press the real record path (wire the gallery `recording` scene's `startLive()` on appear, or add a temporary "● Запись" button). Speak Russian+Kazakh for ~30s. Verify: timer counts, meter moves with your voice, interim text appears within ~4s and seals into settled lines on pauses. Press Стоп → transcript relabels to `SPEAKER_XX`. Confirm `~/Library/Application Support/QazSpeech/LiveSessions/<ts>/transcript.txt` exists and contains your speech.

Expected: a coherent live KK-RU transcript matching what you said (recognition quality = the validated 0.77% CER model).

- [ ] **Step 5: Commit**

```bash
git add Sources/QazSpeech/MeetingDetailView.swift Sources/QazSpeech/ShellView.swift
git commit -m "feat(exp051): wire live SessionRecorder into MeetingDetailView"
```

---

## Plan A acceptance

Record → live settled/interim KK-RU transcript → Stop → diarized `SPEAKER_XX` transcript, autosaved to `LiveSessions/`. All Kit logic unit-tested (`swift test` green); live audio verified manually. **This is shippable working software** even before Plans B–E.

---

## Plan B — Meeting Intelligence (M4) — scope

**Goal:** a live operational "Протокол" + Саммари from codex, single-flight, JSON merge-by-id.

**Files:** `Sources/QazSpeechKit/ProtocolDoc.swift` (Codable structs: `ProtocolDoc{meetingType, topic, decisions[], actions[Action{id,task,assignee?,due?,t}], open[], discussed[], participants[]}`), `ProtocolEngine.swift` (debounced ≥60s & ≥400 new chars, 45s cooldown, **single-flight** `Process(codex)`, writes `protocol_prev.json`+`delta.txt`+`head.txt`+`speakers.json`, reads `protocol.json`, merges by id respecting per-field locks), `PROMPT_LIVE.md` + `PROMPT_FINAL.md` (the Russian prompts from the meeting-intelligence design memory). Wire `ProtocolBody`/`summaryBody` to the parsed doc. **Tests:** cadence gate, JSON decode, merge-by-id, lock-respecting merge, delta computation. **Acceptance:** during a live recording the Протокол grows with real decisions/поручения; Саммари button runs the final pass.

## Plan C — Speaker Naming (M5) — scope

**Files:** `VoiceTracker.swift` (provisional voices from the VAD speaker-change feature + cheap cosine re-use, replacing Task 3's A/B/C cycling), `SpeakerMap.swift` (`SpeakerMap`/`VoiceBinding`/`SpeakerMapPhase` per the design), reconciliation at Stop (final `SPEAKER_XX` ↔ provisional by turn-overlap, honoring user merges). Wire the real `SpeakerRail` to live voices; commit name → propagate into `LiveTranscript.relabelVoices` live + `speakers.json` for codex. **Tests:** voice re-use, name propagation, merge honored by reconciliation, unlabeled stays literal. **Acceptance:** name a voice mid-meeting → transcript+протокол show the name; Stop carries names across the renumber.

## Plan D — Projects & Persistence (M6) — scope

**Files:** `Project.swift`/`Session.swift`/`Participant.swift` (Codable), `Store.swift` (load/save under Application Support, `@Observable`), wire `ShellView`'s NavigationSplitView to the store (real sidebar/sessions, create project/session, «Без проекта» fallback, auto-collapse on record). **Tests:** store round-trip, session status transitions, roster persistence. **Acceptance:** create a project, record a session inside it, quit, relaunch → it's still there.

## Plan E — Formal Protocol & Export (M7+M8) — scope

**Files:** `FormalProtocol.swift` (model + `FormalStatus` + versions), `FormalMapping.swift` (deterministic `ProtocolDoc`→KZ skeleton transform + bilingual heading lookup table RU/KK), wire `OfficialProtocolView` to a real editable model (inline edit, per-field lock set, draft/final lock + confirm, versions list), `FormalProtocolDocumentView.swift` (A4) + `PDFExporter.swift` (`ImageRenderer`→PDF), export sheet (язык, draft/official, приложение). Package a signed `.app` Xcode target with `NSMicrophoneUsageDescription`; gate the states gallery behind `#if DEBUG`. **Tests:** ProtocolDoc→formal mapping, heading lookup, version snapshot/restore, PDF non-empty render. **Acceptance:** generate Официальный from a session, edit fields (codex doesn't overwrite locked), finalize, export a clean A4 PDF; re-open later, edit, re-export.

---

## Self-review

- **Spec coverage:** Live transcript settled/interim (Task 2,3,6 ✓), deferred diarization at Stop (Task 5 ✓), record/pause/stop (Task 5 ✓), level meter from RMS (Task 1,5,6 ✓), autosave (Task 5 ✓), codex протокол (Plan B ✓), speaker rail+reconciliation (Plan C ✓), projects+bureaucratic data (Plan D ✓), KZ formal protocol+bilingual+editing+versions+PDF (Plan E ✓). All design sections map to a plan.
- **Placeholder scan:** Plan A steps contain complete code + exact commands; Plans B–E are explicitly scoped (not detailed) and flagged as separate plans to be expanded — not placeholders within a task.
- **Type consistency:** `ASREngine.transcribe(_:)`, `Diarizer.diarize(samples:sampleRate:)`, `Turn{start,end,speaker}`, `TranscriptWriter.timestamp`, `SentencePieceVocab.decodeCTC/blankId` match the existing `Sources/QazSpeech/{ASR,Diarizer,Pipeline}.swift` being moved into the Kit. `LiveTranscript`/`StreamingTranscriber`/`SessionRecorder` signatures are consistent across Tasks 2–6 (`tick(buffer:transcript:hasTrailingSilence:)`, `debugTick(trailingSilence:)`, `relabelVoices(_:)`).
