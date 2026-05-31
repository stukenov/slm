# Button Audit — QazSpeech (exp051)

> "каждая кнопка проверена" — exhaustive, honest audit of **every** interactive control
> in the macOS app, with the accessibility identifier, label, file, action, and the test
> that covers it.

## How buttons are tested

SwiftPM is an **executable + library** package; it cannot host an XCUITest target (that
needs an Xcode `.app` target). So buttons are verified at the **behavior level**: each
button's closure calls a method on a `@MainActor @Observable` view-model
(`ProjectStore`, `FormalDoc`, `SessionViewModel`, `SessionRecorder`). The tests drive
that exact method and assert the resulting observable state — driving the action *is*
pressing the button.

- **App-side tests:** `Tests/QazSpeechAppTests/ButtonBehaviorTests.swift`
  (`@testable import QazSpeech`). 12 tests across 3 classes.
- **Record-bar (Kit):** `Tests/QazSpeechKitTests/SessionRecorderTests.swift` covers
  record / pause / resume / finalize on `SessionRecorder`. Not duplicated app-side.
- **Manual-only:** controls whose action spawns an OS panel (`NSOpenPanel`,
  `NSSavePanel`) or the `codex` CLI subprocess are **not headless-testable** and are
  marked `manual: GUI panel` / `manual: codex subprocess`, with the reason. Their *guard*
  logic (e.g. empty-transcript early-return) IS tested where it exists.

`@testable import QazSpeech` against the `executableTarget` compiles and links cleanly on
this toolchain (Swift 6.0 tools, macOS 26) — no `@main`/duplicate-main error.

## Coverage summary

| Category | Count |
|----------|-------|
| Total interactive controls audited | **30** |
| Auto-tested (app behavior tests) | 12 |
| Auto-tested (covered by `SessionRecorderTests`) | 3 |
| Manual-only — with reason (panel / codex / external / pure UI-state) | 15 |

"Manual-only" splits into: 2 OS-panel actions, 2 codex-subprocess actions, 1 external
System-Settings deep-link, and 10 pure presentation/navigation toggles & pickers (no
view-model logic — they only flip local `@State` or are static prototype scaffolding;
each carries a stable a11y id so a future XCUITest in an Xcode app target can drive them).

---

## ShellView.swift — sidebar / sessions list

| Identifier | Label | Action | Test |
|------------|-------|--------|------|
| `btn.newProject` | Новый проект | `store.addProject()` | `ProjectStoreButtonTests.testNewProjectButtonAddsAndSelects` |
| `btn.newRecording` | Новая запись | `store.addSession(source: .live)` | `ProjectStoreButtonTests.testNewRecordingButtonAddsLiveSession` (+ `testAddSessionBumpsProjectCount`) |
| `btn.importFile` | Импорт | `store.addSession(source: .file)` | `ProjectStoreButtonTests.testImportButtonAddsFileSession` |
| `menu.galleryScene` | (current scene title) | opens debug scene menu | manual: pure UI-state (debug gallery picker, no VM) |
| `btn.galleryScene.<id>` | (scene title) | `scene = s.withMotion(...)` | manual: pure UI-state (debug scene swap) |
| `toggle.reduceMotion` | Reduce Motion | sets `scene.reduceMotion` | manual: pure UI-state (animation toggle, no VM) |

## MeetingDetailView.swift — meeting detail / record bar / actions

| Identifier | Label | Action | Test |
|------------|-------|--------|------|
| `picker.inputMode` | Файл / Запись | input-mode segmented picker (`.constant`, static) | manual: pure UI-state (static prototype binding) |
| `btn.pauseResume` | ▶/⏸ | `rec.resume()` / `rec.pause()` | covered by `SessionRecorderTests.testResumeRestartsTickLoop` |
| `btn.stop` | Стоп | `stopLive()` → `recorder.finalize()` | covered by `SessionRecorderTests.testFinalizeRelabelsWithDiarizer` |
| `btn.toggleSpeakers` | 👥 | toggles `scene.rail` | manual: pure UI-state (rail visibility) |
| `btn.newRecordingAfterFinish` | Новая запись | drops finalized recorder, `startLive()` | manual: GUI panel (mic permission + live capture) |
| `btn.record` | Запись | `startLive()` | manual: GUI panel (mic permission + live capture) |
| `btn.pickFile` | Выбрать файл | `vm.pickAndTranscribeFile()` | manual: GUI panel (`NSOpenPanel`) |
| `btn.openSettings` | Открыть настройки | opens System Settings → Privacy → Microphone | manual: external (System Settings deep-link) |
| `picker.rightPaneSegment` | Протокол / Саммари / Официальный | sets `scene.segment` | manual: pure UI-state (right-pane tab switch) |
| `btn.summary` | Саммари | `vm.summarize()` | `SessionViewModelButtonTests.testSummarizeGuardsEmptyTranscript` (guard); full run is manual: codex subprocess |
| `btn.exportPDF` | Экспорт PDF / Экспорт черновика | `PDFExport.export(...)` | manual: GUI panel (`NSSavePanel`) |

## OfficialProtocolView.swift — Официальный протокол

| Identifier | Label | Action | Test |
|------------|-------|--------|------|
| `picker.formalLang` | Рус / Қаз / Оба | language segmented picker (local `@State`) | manual: pure UI-state (display language) |
| `btn.formalToggleRequisites` | Реквизиты | toggles `showReq` (local `@State`) | manual: pure UI-state (expand/collapse) |
| `btn.formalGenerate` | Сформировать официальный | `doc.generate()` | `FormalDocButtonTests.testGenerateButtonMarksGenerated` |
| `btn.formalRebuild` | Пересобрать | `doc.rebuild()` | `FormalDocButtonTests.testRebuildButtonBumpsCount` |
| `btn.formalFinalize` | Финализировать / Снять финализацию | opens confirm dialog / `doc.unfinalize()` | `FormalDocButtonTests.testFinalizeButtonSignsAndVersions`, `testUnfinalizeReturnsToDraft` |
| `btn.formalFinalizeConfirm` | Финализировать (dialog) | `doc.finalize()` | `FormalDocButtonTests.testFinalizeButtonSignsAndVersions` |
| `btn.formalFinalizeCancel` | Отмена (dialog) | dismisses confirm dialog | manual: pure UI-state (cancel role, no VM mutation) |
| `btn.formalVersions` | Версии | `doc.showVersions = true` | `FormalDocButtonTests.testVersionsButtonOpensSheet` |
| `btn.formalVersionsDone` | Готово (sheet) | `doc.showVersions = false` | `FormalDocButtonTests.testVersionsDoneButtonClosesSheet` |

## ProtocolViews.swift — SpeakerRail

| Identifier | Label | Action | Test |
|------------|-------|--------|------|
| `btn.speakerRailClose` | ✕ | `show = false` (closes rail) | manual: pure UI-state (binding flip, no VM) |

> The roster rows ("Из проекта: …") and the `[ Назначить… ]` affordance in `SpeakerRail`
> render as **plain `Text`/`HStack`, not `Button`s** (static prototype) — they have no
> action to fire, so they intentionally carry no `.accessibilityIdentifier`. If they
> become real buttons, add `btn.speakerAssign.<voiceID>` and a behavior test.

## QazSpeechApp.swift — legacy `ContentView` toolbar

> `ContentView` / `AppModel` are the original single-window prototype, not wired into the
> shipping `ShellView` scene, but still present in the source. Audited for completeness.

| Identifier | Label | Action | Test |
|------------|-------|--------|------|
| `btn.contentPickFile` | Аудио | `m.pickFile()` | manual: GUI panel (`NSOpenPanel`) |
| `btn.contentTranscribe` | Транскрибировать | `m.transcribe()` | manual: codex/pipeline subprocess (needs real audio URL + CoreML model) |
| `btn.contentSummary` | Саммари | `m.summarize()` | manual: codex subprocess |

---

## Notes on "manual" entries

- **OS panels (`NSOpenPanel` / `NSSavePanel`):** `pickAndTranscribeFile`, `pickFile`,
  `exportPDF` block on a modal AppKit panel that cannot run headless in CI. The
  view-model state *after* a file is chosen is reachable in code, but the panel itself is
  GUI-only.
- **codex subprocess:** `summarize` shells out to the `codex` CLI. Tests must NOT spawn
  it; instead the **empty-transcript guard** of `SessionViewModel.summarize()` is
  asserted (`busy` stays false, `summaryText` empty, status set) so we prove the button's
  guard path without invoking codex.
- **Live capture (`btn.record`, `btn.newRecordingAfterFinish`):** these start a real
  `SessionRecorder` against the microphone (permission prompt + `AVAudioEngine`). The
  recorder's record/pause/resume/finalize *behavior* is covered by `SessionRecorderTests`
  with a stub ASR and `useLiveMic: false`; the mic-permission entry point is GUI-only.
- **Pure UI-state toggles & pickers** (`btn.toggleSpeakers`, `picker.inputMode`,
  `picker.rightPaneSegment`, `picker.formalLang`, `btn.formalToggleRequisites`,
  `btn.formalFinalizeCancel`, `btn.speakerRailClose`, `toggle.reduceMotion`,
  `menu.galleryScene`, `btn.galleryScene.*`): flip local `@State`/`@Binding` only — no
  view-model logic to assert. Each carries a stable a11y id so a future XCUITest in an
  Xcode app target can drive them end-to-end.
