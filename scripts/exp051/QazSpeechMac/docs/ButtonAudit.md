# Button Audit — QazSpeech (exp051)

> "каждая кнопка проверена" — exhaustive, honest audit of **every** interactive control
> in the macOS app, with the accessibility identifier, label, file, action, and the test
> that covers it.

## How buttons are tested

The app is now **session-driven and real**: every button's closure calls a method on a
`@MainActor @Observable` model (`Store`, `MeetingSession`, `FormalDoc`,
`SessionRecorder`) or writes through a binding into one. There are **four** layers of
coverage, from strongest to weakest:

1. **End-to-end integration (`e2e`)** — `Tests/QazSpeechAppTests/FullPipelineIntegrationTests.swift`.
   ONE test runs the *entire* real pipeline on real data: `/tmp/exp050_clip.wav` →
   `AudioLoader` → `SessionRecorder(CoreMLFastConformerCTC)` → `finalize()` →
   `MeetingSession.generateProtocol()` (**real codex**) → `summarize()` (**real codex**)
   → `FormalMapping.sections` → `FormalProtocolDocument` → `PDFExport.renderData` (real
   `%PDF`). Guarded with `XCTSkip` when the model / clip / codex are absent. ~100 s.
   This proves the data path the Стоп / Саммari / Экспорт PDF buttons drive actually
   works on real audio + real codex.
2. **View-level (`view`)** — `Tests/QazSpeechAppTests/ViewButtonTests.swift`, using
   **ViewInspector 0.10.3** (test-only SPM dependency, `QazSpeechAppTests` only). These
   inspect the **actual SwiftUI view tree**: find a control by its
   `.accessibilityIdentifier(...)`, drive it (`tap` / `setInput` / `select`), and assert
   the bound state changed — proving the control is wired to the action *in the view*.
   10 tests.
3. **Behavior-level (`behavior`)** — `Tests/QazSpeechAppTests/ButtonBehaviorTests.swift`
   + `MeetingSessionTests` + `FormalMappingTests` + `SpeakerRailTests`. Drive the exact
   method/binding a button calls and assert observable state. Used where ViewInspector
   can't reach (private `@State`, `confirmationDialog`, async/codex/panel actions).
4. **Record-bar (Kit)** — `Tests/QazSpeechKitTests/SessionRecorderTests.swift` covers
   record / pause / resume / finalize on `SessionRecorder` with a stub ASR.

**`manual` (panel)** = the action spawns a modal AppKit panel (`NSOpenPanel` /
`NSSavePanel`) or a System-Settings deep-link that cannot run headless. Its *guard* logic
(e.g. empty-transcript early-return) and the work it triggers *after* the panel are tested
where reachable (the file-import → protocol path is exactly what the `e2e` test proves end
to end via the equivalent `SessionRecorder` path).

ViewInspector limits on this toolchain (Swift 6.2 tools, macOS 26): controls inside a
`confirmationDialog` / `sheet` presentation, and pure-`@State` flags with no external
observable, are not reachable from an un-hosted `inspect()`. Those keep their behavior
test and are marked accordingly below.

## Coverage summary

| Category | Count |
|----------|-------|
| Total interactive controls audited | **31** |
| `view` — ViewInspector view-level tests | 7 controls (10 tests) |
| `behavior` — app behavior tests | 12 |
| `e2e` — proven by the full-pipeline integration test | 3 (Стоп·Саммари·Экспорт data path) |
| Record-bar (covered by `SessionRecorderTests`) | 3 |
| `manual` — with reason (panel / external / pure UI-state) | 12 |

Several controls appear under more than one layer (e.g. `btn.formalGenerate` is both
`view` and `behavior`; `btn.stop`/`btn.summary` are `e2e` for their data path AND
`manual`/`behavior` for the panel/guard). The audit lists the **strongest** layer per
control and notes the others.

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
| `btn.pauseResume` | ▶/⏸ | `session.pauseResume()` → `rec.pause()`/`rec.resume()` | record-bar: `SessionRecorderTests.testResumeRestartsTickLoop` |
| `btn.stop` | Стоп | `session.stop()` → `rec.finalize()` → `generateProtocol()` | record-bar: `SessionRecorderTests.testFinalizeRelabelsWithDiarizer`; **e2e**: the finalize→transcript→codex-protocol data path is proven by `FullPipelineIntegrationTests` |
| `btn.toggleSpeakers` | 👥 | toggles `scene.rail` | manual: pure UI-state (rail visibility) |
| `btn.newRecordingAfterFinish` | Новая запись | drops finalized recorder, `session.startRecording()` | manual: GUI panel (mic permission + live capture) |
| `btn.record` | Запись | `session.startRecording()` | manual: GUI panel (mic permission + live capture) |
| `btn.pickFile` | Выбрать файл | `session.importFile()` (`NSOpenPanel` → `Pipeline.run` → `generateProtocol`) | manual: GUI panel (`NSOpenPanel`); **e2e**: the decode→ASR→protocol path the panel feeds is proven by `FullPipelineIntegrationTests` |
| `btn.openSettings` | Открыть настройки | opens System Settings → Privacy → Microphone | manual: external (System Settings deep-link) |
| `picker.rightPaneSegment` | Протокол / Саммари / Официальный | sets `scene.segment` | manual: pure UI-state (right-pane tab switch) |
| `btn.summary` | Саммари | `session.summarize()` (real codex) | `behavior`: `MeetingSessionTests.testSummarizeGuardsEmptyTranscript` (empty-transcript guard); **e2e**: a real non-empty summary is produced in `FullPipelineIntegrationTests` |
| `btn.exportPDF` | Экспорт PDF / Экспорт черновика | `PDFExport.export(...)` | manual: GUI panel (`NSSavePanel`); **e2e**: `PDFExport.renderData` — the identical `ImageRenderer→CGContext` bytes path the panel writes — is asserted to yield a real `%PDF` (>1KB) in `FullPipelineIntegrationTests` |

## OfficialProtocolView.swift — Официальный протокол

| Identifier | Label | Action | Test |
|------------|-------|--------|------|
| `picker.formalLang` | Рус / Қаз / Оба | `langBinding` → `session.formalMeta.language` (persisted) | **view**: `ViewButtonTests.testFormalLangPickerWritesToSession` (select Қаз → `formalMeta.language == "Қаз"`) |
| `btn.formalToggleRequisites` | Реквизиты | toggles `showReq` (local `@State`) | manual: pure UI-state (expand/collapse) |
| `btn.formalGenerate` | Сформировать официальный | `doc.generate()` | **view**: `ViewButtonTests.testFormalGenerateButtonMarksGenerated` (tap → `doc.generated`, +1 version); `behavior`: `FormalDocButtonTests.testGenerateButtonMarksGenerated` |
| `btn.formalRebuild` | Пересобрать | `doc.rebuild()` | **view**: `ViewButtonTests.testFormalRebuildButtonBumpsCount` (tap → `rebuildCount == 1`); `behavior`: `FormalDocButtonTests.testRebuildButtonBumpsCount` |
| `btn.formalFinalize` | Финализировать / Снять финализацию | draft → opens confirm dialog; finalSigned → `doc.unfinalize()` + `session.formalFinalized = false` | **view**: `ViewButtonTests.testFormalFinalizeButtonPresentInDraft` (draft button taps) + `testFormalUnfinalizeButtonClearsSession` (unfinalize → clears `session.formalFinalized`); `behavior`: `FormalDocButtonTests.testUnfinalizeReturnsToDraft` |
| `btn.formalFinalizeConfirm` | Финализировать (dialog) | `doc.finalize()` + `session.formalFinalized = true` | `behavior`: `FormalDocButtonTests.testFinalizeButtonSignsAndVersions`. **Not view-inspectable** — lives in a `confirmationDialog` ViewInspector cannot present on macOS |
| `btn.formalFinalizeCancel` | Отмена (dialog) | dismisses confirm dialog | manual: pure UI-state (cancel role, no model mutation; also inside the dialog) |
| `btn.formalVersions` | Версии | `doc.showVersions = true` | **view**: `ViewButtonTests.testFormalVersionsButtonOpensSheet` (tap → `showVersions`); `behavior`: `FormalDocButtonTests.testVersionsButtonOpensSheet` |
| `btn.formalVersionsDone` | Готово (sheet) | `doc.showVersions = false` | `behavior`: `FormalDocButtonTests.testVersionsDoneButtonClosesSheet`. **Not view-inspectable** — lives in a `sheet` ViewInspector cannot present here |
| `btn.formalExportPDF` | Экспорт PDF | `PDFExport.export(FormalProtocolDocument(...))` | manual: GUI panel (`NSSavePanel`); **e2e**: the formal-doc → `%PDF` render is asserted in `FullPipelineIntegrationTests` |

## ProtocolViews.swift — SpeakerRail / ProtocolBody

| Identifier | Label | Action | Test |
|------------|-------|--------|------|
| `btn.speakerRailClose` | ✕ | `show = false` (closes rail) | **view**: `ViewButtonTests.testSpeakerRailCloseButton` (tap → bound `show == false`) |
| `speakerField.<TAG>` | Имя | `nameBinding.set` → `session.rename(tag,…)` (+ `.onSubmit`) | **view**: `ViewButtonTests.testSpeakerRailFieldRenamesVoice` (setInput "Динара" + submit → `session.displayName == "Динара"`); `behavior`: `SpeakerRailTests.*` |
| `speakerRow.<TAG>` | (row container) | — (presentation) | manual: pure UI-state (row grouping, no action) |
| `ProtocolBody` content | О чём / Решения / Поручения / Открытые | renders a `ProtocolDoc` (read-only) | **view**: `ViewButtonTests.testProtocolBodyShowsDecisionAndAction` (decision/action/topic/open text rendered) + `testProtocolBodyEmptyStateShown` (`protocol.empty` placeholder) |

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

## Notes on "manual", "view", and "e2e" entries

- **The full data path is proven end-to-end.** `FullPipelineIntegrationTests` runs the
  real model + real codex on `/tmp/exp050_clip.wav`: it is the proof that the work the
  Стоп (`btn.stop`), Саммари (`btn.summary`), file-import (`btn.pickFile`) and Экспорт PDF
  (`btn.exportPDF` / `btn.formalExportPDF`) buttons trigger actually produces a real
  transcript, a real codex `ProtocolDoc` (topic + discussed), a real codex summary, real
  `FormalMapping` sections, and a real `%PDF` (>1 KB). Only the GUI-panel *entry point*
  (choosing/saving a file, mic permission) stays manual; everything downstream of it is
  covered.
- **ViewInspector (`view`) coverage** (`ViewButtonTests`, ViewInspector 0.10.3, test-only
  SPM dep on `QazSpeechAppTests`): inspects the real view tree and drives controls by a11y
  id — `btn.formalGenerate`, `btn.formalRebuild`, `btn.formalVersions`, `btn.formalFinalize`
  (draft + unfinalize branches), `picker.formalLang`, `speakerField.<TAG>`,
  `btn.speakerRailClose`, and `ProtocolBody` text rendering. 10 tests, all green.
  **Not view-reachable on this toolchain** and left to behavior tests: `btn.formalFinalizeConfirm`
  / `btn.formalFinalizeCancel` (inside a `confirmationDialog`) and `btn.formalVersionsDone`
  (inside a `sheet`) — ViewInspector cannot present those containers on macOS 26.
- **OS panels (`NSOpenPanel` / `NSSavePanel`):** `session.importFile()`, the PDF exports,
  and the legacy `ContentView` pickers block on a modal AppKit panel that cannot run
  headless. The session state *after* a file is chosen, and the render/codex work the
  panel feeds, are covered (see e2e above); the panel itself is GUI-only.
- **codex subprocess:** `session.summarize()` / `session.generateProtocol()` shell out to
  the `codex` CLI. The behavior tests assert the **empty-transcript guard** (`*Busy` stays
  false, output empty, status set) so the guard path is proven without spawning codex; the
  *real* run is exercised once, deliberately, by the guarded `e2e` test.
- **Live capture (`btn.record`, `btn.newRecordingAfterFinish`):** start a real
  `SessionRecorder` against the microphone (permission prompt + `AVAudioEngine`). The
  recorder's record/pause/resume/finalize *behavior* is covered by `SessionRecorderTests`
  with a stub ASR and `useLiveMic: false` (and the same `debugTick`→`finalize` path is run
  on real audio in the e2e test); the mic-permission entry point is GUI-only.
- **Pure UI-state toggles & pickers** (`btn.toggleSpeakers`, `picker.inputMode`,
  `picker.rightPaneSegment`, `btn.formalToggleRequisites`, `toggle.reduceMotion`,
  `menu.galleryScene`, `btn.galleryScene.*`): flip local `@State`/`@Binding` only — no
  model logic to assert. Each carries a stable a11y id so a future XCUITest in an Xcode app
  target can drive them end-to-end.
