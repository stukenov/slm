# QazSpeech — Meeting Mode Visual & Motion Specification

**Status:** Final / implementation-grade. Build 1:1 in SwiftUI.
**Target:** macOS 26, Apple Silicon (M1, 8 GB). SwiftUI + Liquid Glass. Russian UI.
**Scope:** Real-time Meeting mode — `Файл | Запись` source switch, live record bar, Транскрипт pane (settled/interim), `Протокол | Саммари` pane, actions row, export.

This spec is the single source of truth for every state, every animation (duration + curve/spring + Reduce Motion fallback), and every visual token. It builds on two prior decisions docs (live-transcription state spine; meeting-intelligence протокол subsystem) — those are settled and not re-litigated here.

---

## 0. Design constants (read once, referenced everywhere)

### 0.1 Spacing scale (4-pt grid)
| Token | pt | Use |
|---|---|---|
| `s1` | 4 | icon↔label gap, chip vertical padding |
| `s2` | 6 | intra-chip gap, bullet→text |
| `s3` | 8 | transcript line spacing, chip H-padding |
| `s4` | 10 | record-bar inter-cluster, pane tab→body |
| `s5` | 12 | pane inner padding, record-bar inner padding, actions-row gap |
| `s6` | 14 | section→section, root VStack spacing |
| `s7` | 16 | pane↔pane gap |
| `s8` | 20 | root padding |
| `s9` | 24 | section group breathing (protocol) |

Never use a value off this scale. If a gap "feels" like 9 or 11, round to a token.

### 0.2 Corner radii
| Token | radius | Surface |
|---|---|---|
| `r-pane` | 18 | Транскрипт / Протокол glass cards |
| `r-bar` | 16 | record bar container |
| `r-card` | 12 | inline error / silence / recovery cards |
| `r-capsule` | `.capsule` | badge, chip, "↓ К концу" pill, REC indicator pill |
| `r-control` | system | glass buttons (system default) |

### 0.3 Glass style per surface
| Surface | Glass | Notes |
|---|---|---|
| Транскрипт pane | `.regular` in `.rect(cornerRadius: 18)` | non-interactive container |
| Протокол/Саммари pane | `.regular` in `.rect(cornerRadius: 18)` | non-interactive container |
| Record bar | wrapped in `GlassEffectContainer(spacing: 12)`; bar itself `.regular` in `.rect(cornerRadius: 16)` | container enables button↔button fluid merge |
| Record/Stop/Pause buttons | `.buttonStyle(.glass)`; Stop adds `.tint(.red)` | live, interactive |
| Саммари button | `.buttonStyle(.glassProminent)` | primary affordance |
| Экспорт / Копировать | `.buttonStyle(.glass)` | secondary |
| Type badge | `.regular` in `.capsule` | reflects content, not interactive |
| "↓ К концу" pill | `.regular.interactive()` in `.capsule` | tappable → scroll |
| Срок (due) capsule | `.regular.tint(accent 0.5)` in `.capsule` when known; `.regular` plain when unknown | tint = semantic |
| Person chip | `.regular` in `.capsule` | neutral |
| Error/silence/recovery card | `.regular` in `.rect(cornerRadius: 12)` | inline, never modal |

**Rule:** wrap a row of related glass controls in a single `GlassEffectContainer` so they morph/merge as one fluid material. The record bar's `[pause][Стоп][badge]` cluster and the actions row's `[Саммари][Экспорт]` cluster each get one container.

### 0.4 Typography table
| Role | Font | Size/Weight | Design | Color |
|---|---|---|---|---|
| App title "QazSpeech" | `.title2` | semibold | default | `.primary` |
| App subtitle | `.caption` | regular | default | `.secondary` |
| Pane title "Транскрипт"/tab text | `.headline` | semibold | default | `.primary` |
| Timer | `.title3` | medium | **monospaced** | `.primary` (`.red` opt., see §3) |
| REC label | `.caption` | bold | default | `REC-red` |
| Transcript body | `.body` | regular | **monospaced** | settled `.primary`, interim `.secondary` |
| Transcript `[t]` stamp | `.body` | regular | monospaced | `.tertiary` |
| Transcript `SPEAKER_xx:` | `.body` | regular | monospaced | `.tint` |
| "голос сменился" | `.caption2` | regular | default | `.tertiary` |
| Section heading (О чём…) | `.subheadline` | semibold | default | `.secondary` |
| Protocol body / bullets | `.body` | regular | default | `.primary` |
| Action task text | `.body` | regular | default | `.primary` |
| Chip text | `.caption` | regular | default | `.primary` / `.secondary` if unknown |
| Badge text | `.caption` | medium | default | `.primary` |
| "обновляется…" / status line | `.callout` | regular | default | `.secondary` |
| Inline card title | `.callout` | semibold | default | role color (see card) |
| Inline card body | `.caption` | regular | default | `.secondary` |
| "↓ К концу" | `.caption2` | regular | default | `.primary` |

All text honors **Dynamic Type**. Transcript and protocol bodies scale freely. The record bar uses `.lineLimit(1)` + `.minimumScaleFactor(0.85)` on the timer only (it must never wrap); everything else wraps or truncates per §4.

### 0.5 Color roles
| Role | Value | Use |
|---|---|---|
| `REC-red` | `Color.red` (system) | REC dot, REC label, Stop tint, recording timer accent |
| Accent / tint | `Color.accentColor` (app teal-blue) | speaker labels, bullets, meter bars, прогресс, due capsule tint |
| `.primary` | system | settled transcript, task text |
| `.secondary` | system | interim transcript, section headings, status, unknown-value chips |
| `.tertiary` | system | timestamps, "голос сменился", hint prose |
| `.quaternary` | system | divider rule, idle meter bars |
| Background | `LinearGradient([windowBackgroundColor, accent 0.22, teal 0.16], topLeading→bottomTrailing)` | root, unchanged from prototype |
| Error tint | `.orange` (soft, non-alarming) | inline error/failure card icon + title |
| Silence tint | `.secondary` | silence card (advisory, not error) |

**REC-red is reserved.** It appears ONLY on recording-state indicators and the Stop action. Never use red for protocol content, never for ASR/code-switch text. This keeps red meaning exactly one thing: "you are live / this stops it."

### 0.6 SF Symbol registry
| Element | Symbol | Weight | Point size |
|---|---|---|---|
| App mark | `waveform` | regular | `.title2` |
| Record (idle) | `record.circle` | regular | 22 |
| Recording (live) | `stop.fill` | semibold | 18 (inside red Stop) |
| Paused | `play.fill` | semibold | 18 |
| Pause action | `pause.fill` | medium | 15 |
| Stop action | `stop.fill` | semibold | 15 |
| REC dot | `circle.fill` | — | 11 |
| Silence warn | `mic.slash` | regular | 15 |
| Error | `exclamationmark.triangle` | regular | 15 |
| Recovery | `arrow.uturn.backward.circle` | regular | 15 |
| Badge: Бизнес-обзор | `chart.bar.doc.horizontal` | regular | `.caption2` |
| Badge: 1:1 | `person.2` | regular | `.caption2` |
| Badge: Стендап | `figure.stand` | regular | `.caption2` |
| Badge: Собеседование | `person.crop.rectangle.stack` | regular | `.caption2` |
| Badge: Подкаст | `mic` | regular | `.caption2` |
| Badge: Лекция | `studentdesk` | regular | `.caption2` |
| Badge: Встреча | `person.3` | regular | `.caption2` |
| Badge: определяется… | `ellipsis` | regular | `.caption2` |
| Bullet | `circle.fill` | — | 5 |
| Action item marker | `arrowtriangle.right.fill` | — | 8 |
| Person chip | `person.fill` | — | 9 |
| Due chip | `calendar` | — | 9 |
| "↓ К концу" | (text "↓", no symbol) | — | — |
| Саммари | `sparkles` | regular | system |
| Экспорт PDF | `arrow.down.doc` | regular | system |
| Open file (Файл) | `doc.badge.plus` | regular | system |
| Render progress | (ProgressView) | — | `.small` |

### 0.7 Capsule / chip / badge metrics
| Element | H-pad | V-pad | Gap | Min height |
|---|---|---|---|---|
| Type badge | 10 | 6 | 5 | — |
| Person/Due chip | 8 | 3 | 4 | — |
| "↓ К концу" pill | 10 | 5 | — | — |
| REC indicator | (group) | — | 8 | — |
| Inline card | 12 | 10 | 10 | — |

### 0.8 Layout dimensions
| Dimension | Value |
|---|---|
| Window min | 980 × 640 |
| Window ideal (first launch) | 1180 × 760 |
| Транскрипт pane min width | 420 |
| Протокол pane min width | 380 |
| Pane gap | 16 |
| Action item tap target | ≥ 44 × 44 (row gets `.contentShape(Rectangle())` + min height 44) |
| Record bar min height | 56 |
| Meter | 10 bars × 3 pt wide, 2 pt gap, container height 30 |

---

## 1. State inventory — visual treatment per state

Three parallel axes drive the screen. They are **not** folded together:
- `Mode { file, live }` — the source segmented switch.
- `LiveState { idle, requestingMicAccess, micDenied, recording, paused, finalizing, finalized, error }` — only meaningful when `Mode == .live`.
- `ProtocolState { none, updating, ready, staleDirty, finalRefining, failed }` — runs concurrently with the above.
- `ExportState { idle, sheet, rendering, done }` — orthogonal.

The dominant affordance column below is the single thing the eye should land on first (Squint Test).

### 1.1 Source = Файл

| State | Record bar region | Транскрипт pane | Протокол pane | Enabled / disabled | Copy | Dominant affordance |
|---|---|---|---|---|---|---|
| **idle** | Replaced by a centered drop zone inside the bar: `doc.badge.plus` + "Перетащите аудио или выберите файл" + glassProminent **«Выбрать файл»** | Empty state: centered `waveform` (24, `.tertiary`) + "Здесь появится расшифровка" | Empty state: "Протокол появится после расшифровки" (`.secondary`) | Саммари/Экспорт **disabled** (0.4 opacity, no hover) | "Выбрать файл" | «Выбрать файл» (prominent) |
| **file-picked** | File name + `doc` icon + duration, glassProminent **«Транскрибировать»** | Same empty state, but hint changes to "Готово к расшифровке" | unchanged | Транскрибировать **enabled**; Саммари/Экспорт disabled | filename · "00:42:10" | «Транскрибировать» |
| **transcribing** | Indeterminate bar progress + "Расшифровка… 12 из 38 окон" + Cancel (`.glass`) | Settled lines append as windows complete (same append animation as live, §2.5). No interim block. | "Протокол появится после расшифровки" | only Cancel enabled | "Расшифровка…" | progress |
| **done** | Collapses to a quiet summary: `checkmark.circle` (`.secondary`) + "Расшифровка готова · 00:42:10" + small «Новый файл» | Full transcript, scrollable, diarized | Протокол present (was generated in one pass post-transcribe) **or** "Создать протокол" prompt if deferred | Саммари/Экспорт **enabled** | "Расшифровка готова" | Саммари (prominent) |

> File mode reuses the live transcript append animation but never shows an interim (grey) block — file decode is non-streaming-to-screen; each completed window appends as settled.

### 1.2 Source = Запись (LiveState)

| LiveState | Record bar | Транскрипт pane | Протокол pane | Enabled / disabled | Copy | Dominant affordance |
|---|---|---|---|---|---|---|
| **idle** (ready) | Centered: `record.circle` (22) glass button + "Готово к записи" | Empty: `waveform` (24,`.tertiary`) + "Нажмите запись, чтобы начать" | "Протокол начнёт собираться во время записи" | Pause/Stop **hidden**; Саммари/Экспорт disabled | "Готово к записи" | Record button |
| **requestingMicAccess** | Record button → spinner; "Запрос доступа к микрофону…" | unchanged empty | unchanged | all disabled | — | spinner (transient) |
| **micDenied** | Inline card (orange-soft): `mic.slash` + **"Нет доступа к микрофону"** + "Аудио не покидает устройство. Откройте Системные настройки → Конфиденциальность." + glass **«Открыть настройки»** | empty | unchanged | only «Открыть настройки» | denial card | «Открыть настройки» |
| **recording** | REC indicator (pulsing dot) + REC label + **timer** + level meter + Spacer + `pause.fill` (glass) + **Стоп** (glass, red) + type badge | Settled region (append-only, `.primary`) + one interim block (`.secondary`) at bottom; "голос сменился" dividers; "↓ К концу" pill when scrolled up | Live протокол (ProtocolState drives content, §1.3) | Pause/Stop enabled; Саммари **enabled** (forces final pass early); Экспорт enabled once протокол `ready` | timer counts up | Стоп (red) is the consequential anchor; record/meter is the live signal |
| **paused** | REC dot static (no pulse, dimmed to 0.5) + label "ПАУЗА" (`.secondary`) + timer (frozen) + meter idle + `play.fill` (glass) + **Стоп** (glass, red) + badge | unchanged, frozen at last line; interim block remains but static | протокол fires one immediate pass then sits `ready` | Resume(play)/Stop enabled | "ПАУЗА" | play.fill (resume) |
| **finalizing** | Bar → progress strip: indeterminate + "Завершаю · определяю говорящих…" | Transcript stays; speaker labels renumber to real `SPEAKER_xx` with a brief tint-flash (§2.11) | протокол enters `finalRefining` (§1.3) | all action buttons disabled during finalize | "Завершаю…" | progress |
| **finalized** | Quiet summary: `checkmark.circle` + "Запись завершена · 00:23:41" + «Новая запись» (glass) | Full diarized transcript | Протокол `ready`, refined with real speakers | Саммари/Экспорт **enabled**; Record hidden until «Новая запись» | "Запись завершена" | Саммари (prominent) |
| **error** | Inline card (orange-soft): `exclamationmark.triangle` + **"Запись прервалась"** + reason + «Возобновить» (if recoverable) / «Закрыть» | last good transcript preserved | last good протокол preserved | recovery buttons only | error card | «Возобновить» |

**Disabled treatment (uniform):** opacity 0.4, no hover highlight, no pointer cursor change, VoiceOver trait `.notEnabled`. Disabled is never hidden if the control is part of the persistent layout (Саммари/Экспорт) — hiding would shift layout; greying preserves spatial memory.

### 1.3 ProtocolState (parallel to everything above)

| ProtocolState | Pane content | Indicator | Notes |
|---|---|---|---|
| **none** | Empty hint (per mode, §1.1/1.2) | none | before first codex pass |
| **updating** | Last good протокол **stays fully visible**; rows do not clear | bottom: small `ProgressView` (`.small`) + "обновляется…" (`.callout`, `.secondary`); 250ms fade-in (§2.13) | single-flight; never blanks the pane |
| **ready** | Full протокол, sectioned (О чём / Решения / Поручения / Открытые вопросы), empty sections omitted | none | steady state |
| **staleDirty** | Last good протокол + subtle hint at bottom: "новые реплики ещё не в протоколе" (`.tertiary`, `.caption2`) | faint, no spinner | new settled text exists but cadence/cooldown not yet met |
| **finalRefining** | протокол stays; on completion, changed rows tint-flash with real speakers | bottom: `ProgressView` + "уточняю по говорящим…" | only during `finalizing` |
| **failed** | **Last good протокол preserved** (never blanks) | bottom card: "Не удалось обновить — показываю прошлую версию, повторю" (`.tertiary`); auto-retries next cadence | silent, non-alarming; no red, no modal |

### 1.4 Export

| ExportState | Treatment |
|---|---|
| **idle** | «Экспорт PDF» button (`.glass`, `arrow.down.doc`), enabled iff протокол `ready`/`finalized` |
| **sheet** | Sheet presents (§2.16): title "Экспорт протокола", file-name preview, toggle **«Включить расшифровку целиком»** (off default), [Отмена] [Сохранить (prominent)] |
| **rendering** | Save button → inline `ProgressView` + "Готовлю PDF…"; sheet stays, controls disabled |
| **done** | Sheet dismisses; brief non-modal confirmation toast at window bottom: `checkmark.circle` + "Сохранено: Протокол — Бизнес-обзор — 2026-05-31 14-22.pdf" + «Показать в Finder» (auto-dismiss 4s) |

### 1.5 Empty / silence / recovery cards

| Card | When | Look |
|---|---|---|
| **No transcript** | idle / ready-to-record | Centered in pane: `waveform` (24, `.tertiary`), title (`.body`,`.secondary`), one-line hint (`.caption`,`.tertiary`). Vertically centered, generous whitespace. |
| **No протокол** | none state | Centered hint text only, no icon (protocol is derived, not captured — lighter empty state). |
| **Silence detected** | RMS below floor > 3s while recording | Inline card slides into transcript pane bottom: `mic.slash` (`.secondary`) + "Тихо — проверьте микрофон" (`.callout`,`.secondary`). Advisory, NOT red, NOT an error. Auto-dismisses when level returns. |
| **Crash recovery** | unfinished `LiveSessions/<ts>/` found at launch | The ONE justified modal: sheet "Восстановить незавершённую запись?" + when/duration + [Удалить] [Восстановить (prominent)]. |
| **Live error** | engine drop, disk full, etc. | Inline card in record bar (§1.2 error). Never a system alert. |

---

## 2. Motion spec — every animation, concrete numbers

Global animation tokens (define once, reuse):

```
springSnappy   = .spring(response: 0.30, dampingFraction: 0.82)   // control morphs, taps
springGentle   = .spring(response: 0.45, dampingFraction: 0.90)   // row insert/layout
springBouncy   = .spring(response: 0.38, dampingFraction: 0.68)   // record→stop morph only
easeStandard   = .easeInOut(duration: 0.22)                       // crossfades
easeQuick      = .easeOut(duration: 0.15)                         // interim crossfade
easeSlow       = .easeInOut(duration: 0.30)                       // pane/section transitions
```

**Reduce Motion global rule:** when `accessibilityReduceMotion == true`, every spring/slide/scale below is replaced by either an instant change or a ≤180ms `.easeInOut` opacity crossfade — specified per-row in the "Reduce Motion" column. No element relies on motion to convey state; motion only adds polish.

### 2.1 Record button morph (`record.circle` → `stop.fill` → `play.fill`)
- **Trigger:** LiveState transition idle→recording, recording↔paused.
- **Mechanism:** single button, `.glassEffectID("record", in: namespace)` inside `GlassEffectContainer` so the glass material morphs rather than swaps.
- **Symbol swap:** SF Symbol content transition `.symbolEffect(.replace.downUp)` (the symbol itself flips); glass shape morphs with `springBouncy` (response 0.38, damp 0.68 — the one place a little bounce is earned: starting a recording is a moment).
- **Tint:** idle untinted → recording the morph target is the red **Стоп** button; the standalone record button is replaced by the record-bar cluster. Color animates over 0.30s easeInOut.
- **Reduce Motion:** `.symbolEffect(.replace)` (no directional bounce), glass morph becomes a 120ms opacity crossfade, no scale.

### 2.2 Pulsing ring while recording
- **Trigger:** LiveState == recording.
- **Property:** a `Circle().stroke` ring around the REC dot; scale 1.0→1.6 and opacity 0.45→0.0.
- **Timing:** `.easeOut(duration: 1.1)`, `.repeatForever(autoreverses: false)`. One ping per 1.1s — calm heartbeat, not a strobe.
- **Paused:** ring removed; dot dims to 0.5 opacity, static.
- **Reduce Motion:** **no ring at all** — REC dot becomes a solid static red `circle.fill` plus the static "REC" label. State is fully conveyed by presence of the label + non-zero timer.

### 2.3 Level meter (10 bars, RMS-driven)
- **Source:** real RMS from the `vDSP_measqv` ring buffer in the VAD/diarizer path. NOT a fake animation.
- **Per-bar value:** map RMS (dBFS) → normalized 0…1 with floor at −50 dBFS, ceiling −6 dBFS. Bars sample a short window each at slightly staggered offsets so the meter reads like a spectrum sweep, not 10 identical bars.
- **Attack / decay smoothing:** asymmetric one-pole filter. Attack coefficient `0.5` (rises fast), decay `0.12` per frame (falls slow) → musical, never jittery. `level = level + (target - level) * (target > level ? attack : decay)`.
- **Frame cadence:** drive from a `TimelineView(.animation)` at ~30 fps (cap 30 to spare the M1; 60 is wasteful for a meter). Heights animate implicitly via the filter, not via SwiftUI `.animation`.
- **Bar height:** `6 + level * 22` pt (range 6…28), 3 pt wide capsules, 2 pt gaps.
- **Idle / silence look:** when recording but below noise floor, all bars settle to the minimum 6 pt at `.quaternary`. When paused, bars freeze at 6 pt `.quaternary`. When not recording, the meter is absent.
- **Color:** `.tint.opacity(0.85)` active; `.quaternary` idle.
- **Reduce Motion:** meter still moves (it's information, not decoration — it answers "is my mic working?"), but cap to 12 fps and disable the staggered-offset sweep so it reads as a calm aggregate level rather than animated bars.

### 2.4 Interim transcript block crossfade
- **Trigger:** each ASR burst (every 3–6s) rewrites the single interim block.
- **Property:** opacity crossfade of old interim → new interim text.
- **Timing:** `easeQuick` (0.15s easeOut). Short, because it happens often; anything slower feels laggy.
- **No layout slide** — the interim block holds its position; only text content crossfades. This prevents the whole transcript from jiggling every few seconds.
- **Reduce Motion:** text replaces instantly (no crossfade). Acceptable because the interim block is explicitly the "not-yet-final" region; an instant swap reinforces its provisional nature.

### 2.5 Settled-text append
- **Trigger:** a burst promotes interim → settled (text stops changing for that window).
- **Animation:** the newly settled line **fades + rises 6 pt** into place: `.transition(.move(edge: .bottom).combined(with: .opacity))` driven by `springGentle` (response 0.45, damp 0.90 — no overshoot; settled text must feel placed, not bouncy).
- The previously-interim text "graduates": its color animates `.secondary` → `.primary` over 0.22s easeStandard as it settles. This is the one subtle signal that text became permanent.
- **Reduce Motion:** new line simply appears (no move/scale); color still cross-fades `.secondary`→`.primary` over 150ms (a color change is not "motion" and carries the settled meaning).

### 2.6 Autoscroll engage / brake + "↓ К концу" pill
- **Default (engaged):** on each append, scroll to bottom with `withAnimation(easeStandard)` `scrollTo(bottomID, anchor: .bottom)`.
- **Brake:** if the user scrolls up (detected via scroll offset delta > threshold away from bottom), set `autoscroll = false`. New text still appends but the viewport stays put.
- **"↓ К концу" pill:** appears bottom-trailing of the transcript pane when `autoscroll == false` AND there is unseen text below. Entry: fade + scale 0.9→1.0, `springSnappy`. Exit (user reaches bottom or taps it): fade + scale to 0.9, 0.18s easeOut.
- **Tap pill:** animates scroll to bottom (`easeStandard`), re-engages autoscroll, pill exits.
- **Reduce Motion:** pill appears/disappears with a 150ms opacity fade, no scale. Scroll-to-bottom is instant (no animated scroll) to avoid motion-sickness from auto-scrolling.

### 2.7 "голос сменился" divider insertion
- **Trigger:** VAD speaker-change feature flips between two settled lines.
- **Animation:** divider inserts with `.transition(.opacity.combined(with: .scale(scale: 1.0, anchor: .center)))` — actually a pure **opacity fade-in** over 0.22s easeStandard; the rule lines draw width 0→full via a `.frame` animation in the same window. Keep it understated — it's a hint, not an event.
- **Reduce Motion:** divider appears instantly (opacity 1, no width draw).

### 2.8 Protocol new-row insert
- **Trigger:** codex pass returns a протокол with a new item `id` not previously present (merge-by-id).
- **Animation:** row inserts via `.transition(.asymmetric(insertion: .move(edge: .trailing).combined(with: .opacity), removal: .opacity))`, `springGentle` (0.45 / 0.90). Slides in 8 pt from trailing + fades. Removal (rare — item retracted) is a plain 0.2s opacity fade, no slide (removals shouldn't draw the eye).
- **Section that gains its first row:** the section heading fades in with the row (sections are omitted while empty).
- **Reduce Motion:** new row fades in over 180ms, no slide. Removal identical (fade).

### 2.9 Protocol changed-row tint-flash
- **Trigger:** an existing `id`'s content changes (e.g., a due date gets filled, a task reworded).
- **Animation:** the row's background briefly tints `accent.opacity(0.18)` then fades to clear: 0→0.18 over 0.12s easeOut, hold 0.20s, →0 over 0.45s easeInOut. Total ~0.77s. Just enough to say "this updated" without distracting from the transcript.
- **Reduce Motion:** a single 250ms tint fade-in→out at lower intensity (`accent.opacity(0.10)`), no hold ramp — gentler, still perceptible.

### 2.10 "обновляется…" indicator
- **Trigger:** ProtocolState == updating / finalRefining.
- **Animation:** the `[ProgressView + label]` row fades in (250ms easeStandard) at the pane bottom; fades out (200ms) when the pass completes. The `ProgressView` is the system spinner (already animated). Never blocks or dims the rows above.
- **Reduce Motion:** ProgressView still spins (system indeterminate; it's a status, not decoration). Label fade reduced to 120ms.

### 2.11 Speaker renumber tint-flash (finalizing)
- **Trigger:** finalizing assigns real `SPEAKER_xx`, replacing live placeholders.
- **Animation:** each affected `SPEAKER_xx:` token tint-flashes (same curve as §2.9 but scoped to the label run): accent flash 0→0.22→0 over ~0.6s, staggered top-to-bottom by 30ms per line so it reads as a wave settling the transcript. Caps at 20 lines of stagger then applies simultaneously to the rest.
- **Reduce Motion:** all labels update simultaneously with a single 250ms tint fade, no stagger wave.

### 2.12 Tab switch Протокол ↔ Саммари
- **Trigger:** segmented tab change inside the right glass card.
- **Animation:** content crossfade + 6 pt horizontal slide in the direction of travel: `.transition(.asymmetric(insertion: .move(edge: travelEdge).combined(with: .opacity), removal: .opacity))`, `easeSlow` (0.30s). The glass card itself does not move; only its inner content transitions. The segmented control's selection indicator uses the system segmented animation.
- **Reduce Motion:** pure 180ms opacity crossfade, no slide.

### 2.13 Source segmented switch Файл ↔ Запись
- **Trigger:** top-level source picker change.
- **Animation:** the **record bar region** crossfades between its two configurations (file controls ↔ record controls) over `easeSlow` (0.30s); panes keep their frames (no resize) and only swap empty-state copy with a 0.22s crossfade. Because the two modes share the same pane geometry, the switch reads as "same room, different tool," not "new screen."
- **Reduce Motion:** 180ms opacity crossfade on the record bar; pane copy swaps instantly.

### 2.14 Type badge: "определяется…" → locked type
- **Trigger:** codex locks meeting type (sticky after).
- **Animation:** badge content morphs — the `ellipsis` symbol `.symbolEffect(.replace)` to the type's symbol, and the text crossfades (`easeStandard` 0.22s). The badge capsule width animates to fit new text with `springGentle`. A one-time `accent.opacity(0.16)` tint-flash (per §2.9 curve) confirms the lock.
- **Reduce Motion:** symbol `.replace` (no direction), text instant swap, width change instant, single 200ms tint fade for the lock confirmation.

### 2.15 Glass-specific transitions (GlassEffectContainer / glassEffectID)
- **Record-bar cluster:** `pause`/`play`, `Стоп`, badge share one `GlassEffectContainer(spacing: 12)`. The record→stop morph and pause↔play swap animate as **fluid glass merges** via matched `.glassEffectID`. When Stop is pressed and the bar collapses to the "finalized summary," the glass shapes merge into the single quiet summary capsule (`glassEffectID` morph, `springSnappy`).
- **Actions row cluster:** `[Саммари][Экспорт]` share one container so they read as one material; on hover each lifts independently (system glass hover).
- **Empty→populated pane:** the empty-state glyph and the first content share the pane's glass; the glyph fades out (0.25s) as content fades in (0.25s), no glass reflow.
- **Reduce Motion:** glass still renders (it's material, not motion), but morphs degrade to crossfades; no scale/merge animation.

### 2.16 Export sheet present / dismiss + render progress
- **Present:** system sheet (`.sheet`) — standard macOS sheet slide-down from the title bar, system-timed. Do not override.
- **Render progress:** on Save, the button label swaps to `ProgressView() + "Готовлю PDF…"` (200ms crossfade); the ImageRenderer runs off a fresh `ProtocolDocumentView` so the live pane is untouched. For multi-page protocols, switch to a determinate bar if page count > 3 (progress = pagesRendered / total).
- **Dismiss:** system sheet dismiss; then the confirmation toast (§1.4 done) slides up from window bottom (`springGentle`, move+opacity) and auto-dismisses after 4s (fade out 0.3s). Toast is non-modal, dismissible by click.
- **Reduce Motion:** sheet present/dismiss already system-handled; toast appears/disappears via 180ms opacity fade, no slide.

### 2.17 General state entry/exit (recording → finalizing, etc.)
- Record bar configuration changes are **crossfade + minimal layout spring**: content `.transition(.opacity)` 0.22s, container height changes with `springGentle`. Never hard-cut a layout height change — always spring the frame so the panes below don't jump.
- finalizing → finalized: progress strip crossfades to the quiet summary (0.25s), glass merges (§2.15).
- error entry: inline card slides down into the bar (`.move(edge: .top)` + opacity, `springGentle`); exit reverses.
- **Reduce Motion:** all the above become 180ms opacity crossfades; height changes apply without spring (instant), accepting a small jump in exchange for no motion.

---

## 3. Visual tokens — production values (consolidated)

This section is the lookup table for implementation. Everything is on the 4-pt grid.

### 3.1 Root layout
```
ZStack {
  LinearGradient([windowBackgroundColor, accentColor.opacity(0.22), teal.opacity(0.16)],
                 topLeading → bottomTrailing).ignoresSafeArea()
  VStack(alignment: .leading, spacing: 14 /*s6*/) {
    header
    recordBar
    HStack(spacing: 16 /*s7*/) { transcriptPane; rightPane }
    actionsRow
    statusLine
  }.padding(20 /*s8*/)
}.frame(minWidth: 980, minHeight: 640)
```

### 3.2 Record bar (recording state)
- Container: `GlassEffectContainer(spacing: 12)`, inner `HStack(spacing: 16)`, `.padding(12)`, `.glassEffect(.regular, in: .rect(cornerRadius: 16))`, min height 56.
- REC indicator group: `circle.fill` 11 pt red + pulsing ring (§2.2) + "REC" `.caption.bold` red, group spacing 8.
- Timer: `.system(.title3, design: .monospaced).weight(.medium)`, `.monospacedDigit()`, format `HH:mm:ss` (drop hours if 0 → `mm:ss`; once ≥1h show `H:mm:ss`). Color `.primary`; optionally the colon glyphs at `.secondary` for a subtle tick read. Do NOT blink the colons (distracting).
- Meter: §2.3 / §3 dims.
- `Spacer()`.
- `pause.fill` 15 pt — `.buttonStyle(.glass)`.
- "Стоп" — `Label("Стоп", systemImage: "stop.fill")`, `.buttonStyle(.glass).tint(.red)`.
- Type badge: §3.4.

### 3.3 Transcript pane
- `VStack(alignment: .leading, spacing: 8)` → title `.headline` "Транскрипт"; `ScrollView` of lines.
- Line: `[t]` `.tertiary` + `SPEAKER_xx:` `.tint` + text (`.primary` settled / `.secondary` interim), `.system(.body, design: .monospaced)`, line spacing 8, inner `.padding(12)`.
- Divider: two `Rectangle().fill(.quaternary).frame(height: 1)` flanking "голос сменился" `.caption2` `.tertiary`.
- "↓ К концу" pill: overlay `.bottomTrailing`, `.caption2`, padding (H10/V5), `.glassEffect(.regular.interactive(), in: .capsule)`, `.padding(10)`.
- Pane: `.padding(12)`, `.frame(maxWidth: .infinity, maxHeight: .infinity)`, min width 420, `.glassEffect(.regular, in: .rect(cornerRadius: 18))`.

### 3.4 Type badge
- `HStack(spacing: 5)` → symbol `.caption2` + text `.caption.weight(.medium)`.
- `.padding(.horizontal, 10).padding(.vertical, 6)`, `.glassEffect(.regular, in: .capsule)`.
- Symbol per type per §0.6. "определяется…" uses `ellipsis`.

### 3.5 Protocol pane
- `VStack(alignment: .leading, spacing: 10)` → segmented `Протокол|Саммари` (`.labelsHidden()`) → `ScrollView` of body.
- Section: heading `.subheadline.weight(.semibold)` `.secondary`, content spacing 6, section→section spacing 14 (s6); group breathing 24 (s9) between major blocks if needed.
- Bullet: `circle.fill` 5 pt `.tint`, top padding 6 → text `.body`.
- Action row: `arrowtriangle.right.fill` 8 pt `.tint`, top padding 5 → `VStack(spacing: 4)` { task `.body`; `HStack(spacing: 6)` { person chip; due chip } }. Row min height 44, `.contentShape(Rectangle())`, tap → jump to transcript `t`.
- Chip: `HStack(spacing: 4)` symbol 9 pt + text `.caption`; padding H8/V3; glass `.regular` (person) or `.regular.tint(accent 0.5)` (due known); unknown → text `.secondary`, plain glass.
- "обновляется…": `HStack(spacing: 6)` { `ProgressView().controlSize(.small)`; `Text("обновляется…").font(.callout).foregroundStyle(.secondary)` }, top padding 2.
- Pane: `.padding(12)`, min width 380, `.glassEffect(.regular, in: .rect(cornerRadius: 18))`.

### 3.6 Actions row
- `HStack(spacing: 12)` → `Spacer()` → `GlassEffectContainer(spacing: 12)` { "Саммари" `sparkles` `.glassProminent`; "Экспорт PDF" `arrow.down.doc` `.glass` }.
- Disabled when no протокол: opacity 0.4, `.disabled(true)`.

### 3.7 Inline cards (error / silence / recovery)
- `HStack(alignment: .top, spacing: 10)` → icon (role tint, 15 pt) → `VStack(spacing: 2)` { title `.callout.semibold` (role color); body `.caption.secondary` } → optional trailing glass button.
- `.padding(12)`, `.glassEffect(.regular, in: .rect(cornerRadius: 12))`.
- Error/failure icon tint `.orange` (soft); silence icon `.secondary` (advisory). **Never red** — red is reserved for live/Stop.

---

## 4. Per-element polish notes

**Record / Stop / Pause buttons**
- Hover: system glass hover lift (do not customize). Pressed: 0.96 scale, 80ms (system `.glass` pressed). Focus ring: system, visible on keyboard focus.
- Stop is destructive-adjacent but reversible (recording is autosaved) → red tint but NOT a `.destructive` role; no confirm dialog (modality is expensive; data is safe).
- Keyboard: **Space** = record/pause toggle when in live mode (matches QuickTime mental model); **⌘.** = Stop; **R** = start recording from idle.
- VoiceOver: record button label "Начать запись" / "Идёт запись, двойной тап — остановить"; timer announces as "Длительность записи, 14 минут 32 секунды" (not digit-by-digit). Stop labeled "Остановить запись", trait `.startsMediaSession` removed once stopped.

**Timer**
- `.monospacedDigit()` so width never jitters. Hours hidden below 1h. Never blink. Announce via VoiceOver on a 30s cadence only (avoid chatter) using `.accessibilityValue`.

**Level meter**
- Decorative for sighted "is mic live" feedback; for VoiceOver it's redundant with the REC state, so mark `.accessibilityHidden(true)` and rely on the REC label + "Идёт запись" announcement. The silence card carries the actionable signal for non-sighted users.

**Transcript**
- Long lines wrap (monospaced body); never truncate transcript content. Selection enabled (`.textSelection(.enabled)`) so users can copy quotes. Interim block: `.italic()`? No — keep upright; color (`.secondary`) carries provisional meaning, italic + monospaced reads poorly in Cyrillic.
- Empty state vertically centered with `Spacer()` top/bottom.
- VoiceOver: each settled line is one element labeled "[время], говорящий N, текст". The interim block is `.accessibilityLabel("Распознаётся: …")` and is `.accessibilityAddTraits(.updatesFrequently)`.
- Dynamic Type: body scales; at accessibility sizes the timer in the record bar uses `.minimumScaleFactor(0.85)` and the meter shrinks gracefully (it can drop to 6 bars below a width threshold via `ViewThatFits`).

**"↓ К концу" pill**
- Min tap 44×44 (pad the hit area beyond the visual capsule with `.contentShape`). Label "К концу расшифровки". Only present when there's unseen content (Remove Test: if at bottom, it's gone).

**Protocol rows**
- Action row tap target ≥44; whole row is the target, not just the marker. Long task text wraps to 2–3 lines then truncates with `…` and full text on hover tooltip + VoiceOver full label.
- Unknown values are explicit text ("исполнитель не назван" / "срок не указан"), `.secondary`, never blank — honesty over emptiness (anti-fabrication).
- Empty sections omitted entirely (no "Решений нет" noise). The pane never shows an empty heading.
- VoiceOver action row: single element "Поручение. Исполнитель Асхат. Задача …. Срок до пятницы. Двойной тап — открыть в расшифровке." with `.isButton` trait.
- Changed-row tint-flash is `.accessibilityHidden` as motion; the change is announced via `.accessibilityValue` update on the row instead.

**Type badge**
- Tooltip on hover: "Тип встречи определён автоматически". While "определяется…", VoiceOver says "Определяется тип встречи". Locked: "Тип встречи: Бизнес-обзор".

**Buttons (Саммари / Экспорт)**
- Disabled: opacity 0.4, tooltip explains why ("Доступно после первого протокола" / "Сначала завершите расшифровку").
- Keyboard: Саммари = **⌘⇧S**, Экспорт = **⌘E** (also in File menu and share menu).
- Саммари while recording: confirm-free, it triggers an early final pass; label could read "Саммари сейчас" via tooltip to set expectation.

**Inline cards**
- Always dismissible where non-blocking (silence auto-dismisses; error stays until resolved/closed). Never steal focus. Announced via `.accessibilityAddTraits(.isStaticText)` + VoiceOver `.announce` on appearance for errors only (silence is advisory, no announcement to avoid interrupting).

**Toast (export done)**
- Non-modal, bottom-centered, auto-dismiss 4s, click-to-dismiss, "Показать в Finder" button. VoiceOver announces once on appear.

**General**
- Reduce Transparency: when set, glass surfaces fall back to system opaque material automatically (`.glassEffect` honors it) — verify contrast of `.tint`/`.secondary` text against the opaque fallback; no extra work but test it.
- Increase Contrast: ensure `.tertiary` timestamps and "голос сменился" remain ≥ 4.5:1 against the opaque glass fallback; if not, bump to `.secondary` under `accessibilityDifferentiateWithoutColor`/high-contrast.
- Differentiate Without Color: REC state must not rely on red alone — the "REC"/"ПАУЗА" text label + pulsing/static ring already provide a non-color signal. Due-capsule tint is backed by the `calendar` icon + text, so colorblind users still parse it.

---

## 5. States gallery (reviewer flip-through) — recommendation

**Recommendation: a compile-time debug state-picker overlay, gated behind `#if DEBUG`, driven by an injected `previewState` rather than the live engine.** This keeps the production UI completely clean (the picker literally does not exist in release builds) while letting a reviewer flip through every state.

Design:
- A single `enum GalleryState: CaseIterable` enumerating every screen in §1 (e.g., `.fileIdle`, `.filePicked`, `.transcribing`, `.recording`, `.paused`, `.finalizing`, `.finalized`, `.micDenied`, `.silence`, `.protoUpdating`, `.protoFailed`, `.exportSheet`, …). Each case maps to a fixed snapshot of `(Mode, LiveState, ProtocolState, ExportState)` + canned KK-RU dummy data.
- The picker is a small `Menu` (or a `←/→` stepper) pinned to the **bottom-leading** corner in a `.regular` glass capsule, only inside `#if DEBUG`. It reads `⌥1…9` / `[`/`]` keyboard shortcuts to step states for fast review.
- The main view takes an optional `gallery: GalleryState?` parameter; when non-nil it renders from the snapshot instead of `AppModel`. Production passes `nil`. This is the clean seam: the view is already state-driven, so the gallery just supplies a frozen state instead of the live one — no duplicated layout, no "demo mode" branching inside element code.
- Bonus: pair it with **Xcode Previews** — one `#Preview` per `GalleryState` so every state is also a static preview thumbnail in the canvas. This is the lowest-friction "flip through everything" for the implementer, and the in-app picker is for reviewing on a real window with real glass/motion.
- Reduce Motion review: add an `⌥M` toggle in the debug picker that overrides `accessibilityReduceMotion` for the view, so a reviewer can A/B the motion vs. reduced-motion fallback of any state without changing System Settings.

This satisfies the requirement (a reviewer can see every state) while passing the Remove Test for production (zero footprint in release).

---

## 6. Implementation order (suggested, non-binding)
1. Tokens file (§0/§3) as Swift constants + a `Theme` enum — single source.
2. State enums + the `gallery:` seam (§5) so you can build each state in isolation via Previews.
3. Static layout per §3 (already 90% in `MeetingPrototypeView`).
4. Motion layer (§2), each animation behind its token; wire Reduce Motion last and verify each fallback.
5. Wire to live engine (AVAudioEngine + CoreML + codex single-flight) — the view shouldn't change, only its state source flips from gallery snapshot to `AppModel`.
