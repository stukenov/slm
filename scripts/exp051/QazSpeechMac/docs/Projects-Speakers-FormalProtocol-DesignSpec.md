# QazSpeech — Projects, Speaker Mapping & Kazakhstan Formal Протокол

**Status:** Design-grade. Builds on three settled docs — do not re-litigate them:
- live-transcription state spine (Mode / LiveState, settled-vs-interim transcript, deferred diarization)
- meeting-intelligence субсистема (ProtocolState, codex-via-Process JSON, операционный Протокол, ImageRenderer→PDF)
- `docs/MeetingMode-DesignSpec.md` (tokens, motion, per-state visual treatment)

**Target:** macOS 26, Apple Silicon (M1, 8 GB). SwiftUI + Liquid Glass. Russian UI, KK/RU code-switch content. Everything here is buildable with `NavigationSplitView`, editable `Form`/`TextField`, `ImageRenderer`→PDF, and the existing `Process(codex)` single-flight.

This document adds a layer **above** the single-window meeting screen: a documents-app shell (**Проекты → Сессии**), a **live speaker→name mapping panel**, and a **legally-significant Kazakhstan formal протокол** that is editable and re-exportable. The meeting screen you already designed becomes the *detail* of one session — unchanged inside, re-framed outside.

---

## 0. The one big decision: this is now a documents app

The single window `Файл | Запись` you designed is no longer the whole app. It is the **session editor** — the innermost surface. Around it we wrap a library.

```
Проект  (организация, реквизиты, типовые участники, шаблон протокола)
  └─ Сессия  (одна запись / один файл → один протокол)
        ├─ Транскрипт        (live: settled+interim; deferred diarization)
        ├─ Протокол          ← operational, living, codex-driven  (existing)
        ├─ Саммари           ← editorial prose                    (existing)
        └─ Официальный протокол  ← KZ formal document, editable, exportable  (NEW)
```

**Why a documents app and not more tabs:** the user re-uses bureaucratic data (организация, реквизиты, председатель/секретарь, recurring участники, шаблон) across many meetings. That data has a natural home one level *above* the meeting — the project. Forcing it into each session would violate the Remove Test (re-entered every time = pure waste) and the Consistency Audit (it's the same data; it should live in one place). A documents shell also gives the user the mental model they already have from Pages/Numbers/Keynote: a library of documents, each opened into an editor. Per HIG, when content has a clear container hierarchy, `NavigationSplitView` is the canonical macOS pattern — sidebar for navigation, content for the list, detail for the document.

**The `Файл | Запись` switch does not disappear.** It moves *inside* a session. A session is born from one of two sources; the switch picks which. See §2.3.

---

## 1. Information architecture

### 1.1 Three-column NavigationSplitView

```
┌──────────────┬───────────────────────┬─────────────────────────────────┐
│  SIDEBAR     │  CONTENT              │  DETAIL                          │
│  Проекты     │  Сессии (in project)  │  Session editor (the meeting UI) │
│  (list)      │  (list)               │  Транскрипт | Протокол | …       │
└──────────────┴───────────────────────┴─────────────────────────────────┘
```

- **Column 1 — Проекты (sidebar).** A list of projects. Optional system groups at top (`Все сессии`, `Недавние`, `Без проекта`) above the user's projects, like Reminders' smart lists above custom lists. Bottom-pinned `＋ Новый проект`.
- **Column 2 — Сессии.** The selected project's sessions, newest first, each a glass row: title, date, duration, a status dot (черновик протокола / официальный готов / подписан), участников count. Top of this column carries the project's **identity header** (организация name + a small `Реквизиты` affordance) and a prominent `＋ Новая запись` / `＋ Импорт файла`.
- **Column 3 — Detail.** The session editor — exactly the screen from `MeetingMode-DesignSpec.md`, now with a fourth destination (`Официальный протокол`). When nothing is selected, a calm empty state (waveform glyph + "Выберите или создайте сессию").

**Collapse behavior.** During an active recording the user wants width for the transcript+протокол. The detail column is the priority; sidebar and content collapse to a single chevron. We auto-collapse the first two columns to `.detailOnly` when `LiveState == .recording` (with a one-time, non-modal hint "Колонки свёрнуты для записи · ⌃⌘S вернёт"), and restore them at Stop. This is the Deference principle: while live, content is paramount; navigation steps back.

**Why three columns, not two.** Two columns (projects+sessions merged, or sessions+detail merged) would either bury the project's reusable bureaucratic data or force a disclosure-triangle tree that fights the Squint Test. Three columns map exactly to the three nouns (Проект / Сессия / Документ). Each column answers one question: *which org? which meeting? what am I editing?*

### 1.2 Where the four session destinations live

Inside the detail column, the existing two-tab right pane (`Протокол | Саммари`) becomes a **three-segment** control:

```
Протокол  |  Саммари  |  Официальный
```

- `Протокол` (operational, living) — unchanged.
- `Саммари` (editorial prose) — unchanged.
- `Официальный` (NEW) — the KZ formal document editor (§4).

The left **Транскрипт** pane stays always-visible across all three (it is the evidence — same rule as before). The speaker-mapping panel (§3) is a **third rail** that slides over the transcript, not a fourth tab.

**Why a segment, not a fourth top-level tab or a separate window.** The official протокол is *derived from the same session* as the operational one — same speakers, same decisions, same evidence. Putting it beside Протокол/Саммари keeps all three views of one meeting under one roof (Consistency Audit). A separate window would sever the live link to the transcript the user needs while editing. The segment grows from 2 to 3 — the established pattern simply extends.

### 1.3 New nouns (data model sketch, design-level)

```
Project
  id, title
  org: Organization            // полное/краткое наименование, БИН, адрес, тел.
  defaultBody: CollegialBody?   // наименование коллегиального органа (совет, комиссия…)
  template: ProtocolTemplate    // язык по умолч., нумерация, город, типовой заголовок
  roster: [Participant]         // типовые участники: ФИО + должность (+ обычная роль)
  sessions: [Session]
  createdAt, updatedAt

Session
  id, title, date, source(.live/.file), durationSec
  transcriptRef, protocolDocRef      // existing operational ProtocolDoc
  speakerMap: SpeakerMap             // §3
  formalProtocol: FormalProtocol?    // §4, created lazily
  status: SessionStatus              // see §1.4

Participant            // lives on Project.roster AND is referenced by SpeakerMap
  id, fio, position, defaultRole(.chair/.secretary/.member/.invitee/.none)
```

### 1.4 Session status (drives the content-column dots and sidebar badges)

```
enum SessionStatus {
  case recording          // live
  case transcribed        // operational протокол exists, no formal yet
  case formalDraft        // Официальный протокол создан, не подписан
  case formalFinal        // подписан/финализирован (locked)
}
```

One glass status dot per session row, with a tooltip. Color is **not** the only signal (Differentiate Without Color) — each has a distinct SF Symbol: `recording`→`record.circle` (red, only live), `transcribed`→`text.alignleft` (secondary), `formalDraft`→`doc.badge.ellipsis` (orange-soft), `formalFinal`→`checkmark.seal.fill` (accent). The seal is the one "this is official" signal; it is earned, not default.

---

## 2. Navigation, creation, and how the old single-window mode fits

### 2.1 Новый проект

`＋ Новый проект` (sidebar bottom) opens a **sheet** — the one justified modal here, because creating a project is a self-contained, committed act with required fields. The sheet is the bureaucratic-metadata form (§4.3) at **project scope**: организация, реквизиты, типовой коллегиальный орган, язык по умолчанию, город составления, и стартовый roster. None of it is required to *start* — only `Название проекта` is mandatory; everything else is "заполните сейчас или позже" and pre-fills future protocols. This is Progressive Disclosure: the heavy form is optional depth, not a gate.

Microcopy on the empty roster: *"Добавьте типовых участников — их можно будет быстро назначать говорящим в записях."*

### 2.2 Новая запись / Импорт файла (creates a Session)

Top of the **Сессии** column:
```
＋ Новая запись      (glassProminent, mic)      → creates Session(source:.live), opens detail in live idle
＋ Импорт файла      (glass, doc.badge.plus)    → creates Session(source:.file), opens detail in file idle
```
Both create a `Session` *inside the currently selected project*, then select it → detail column shows the meeting editor pre-seeded with the project's roster/реквизиты. If no project is selected, they create the session under **«Без проекта»** (a real, always-present project) — the user is never blocked from just hitting record. This preserves the original app's "open and record" immediacy.

### 2.3 The `Файл | Запись` switch, relocated

In the old design the switch was a top-of-window source picker. Now the **source is decided at session creation** (which `＋` you pressed). Inside the session, the switch:

- **Still exists**, but only as long as the session has produced no content yet (idle). It sits where it always did — top-right of the detail header — letting a user who pressed the wrong `＋` flip the source before recording/importing. The moment content exists, the switch is replaced by the session title + status (a session is one source; mixing is out of scope). This satisfies Reversibility (fix the mistake) without leaving a vestigial control (Remove Test).

**Why not keep the switch always-on:** a session is a single artifact with a single audio source. A persistent switch would imply you can swap a recorded session into a file session — you can't. Binding source at creation and hiding the switch post-content makes the model honest.

### 2.4 Открыть существующую сессию

Selecting any session row opens it in detail in its last state. A `transcribed`/`formalDraft`/`formalFinal` session opens read-to-edit (transcript scrollable, protocol present). This is the "re-open + edit + re-export later" path (§5).

---

## 3. Live speaker → name mapping panel

This is the hardest integration, because it must compose with **deferred diarization**: real `SPEAKER_XX` only settle at Stop. The design splits naming into a **live provisional layer** and a **final binding layer**, and makes the panel the same surface for both.

### 3.1 Reconciling with deferred diarization — the core idea

Recall the settled decision: pyannote/`EnergyVADDiarizer` cluster by **global cosine over the whole recording**; partial-recording speaker IDs would lie and then renumber at Stop. So we **cannot** claim a stable `SPEAKER_XX` mid-meeting.

What we *do* have live is the VAD **speaker-change feature** (already computed — it draws the "голос сменился" divider). That gives us **turn boundaries**, not stable identities. We exploit exactly that:

- **Live = provisional voices, not final speakers.** Between two "голос сменился" dividers is one *turn*. We let the user label a **provisional voice** — call it `Голос A`, `Голос B`… — assigned **greedily in order of appearance**, with a lightweight live similarity check (cosine of the running turn embedding against already-seen provisional voices, cheap, already in the VAD path) to *re-use* a provisional letter when a voice plausibly returns. These provisional voices are explicitly **best-effort**; the UI says so.
- **The user names a provisional voice → that name shows live** in the transcript and in the operational протокол attribution. e.g. `Голос B → "Асхат Нурланов, рук. проекта"`. From that moment, every turn currently attributed to `Голос B` renders "Асхат Нурланов".
- **At Stop, real diarization runs** and produces canonical `SPEAKER_01…` by global clustering. We then **reconcile**: map each final `SPEAKER_XX` to the provisional voice it overlaps most (by turn-time overlap), and carry the human name across. The transcript renumber tint-flash (§2.11 of the motion spec) now *also* swaps in the human name where one was given. Unreconciled finals (a voice that live-merging split or missed) surface in the panel as **новые/непривязанные** for a quick post-Stop pass.

**This is the honest contract, surfaced in microcopy:** live names are provisional and *may shift slightly when the recording finalizes*; we never pretend the live IDs are final. A one-line panel footnote: *"Имена сейчас — предварительные; после остановки QazSpeech уточнит, кто есть кто, и перенесёт ваши подписи."*

### 3.2 Placement: a right-edge slide-in rail (the «Говорящие» rail)

**Decision: a slide-in right rail over the transcript pane, toggled from a speaker chip and from the toolbar.** Not a permanent fourth column (kills transcript width, fails Squint Test during recording). Not a popover per chip (you label "по ходу дела" continuously — a popover you must re-summon each time is friction). Not the right pane (that's Протокол/Саммари/Официальный — different altitude).

```
                          ┌───────────────────────────┐
  Transcript (dimmed 6%)  │  Говорящие        ✕       │  ← rail, ~300pt, glass
  …                       │  ───────────────────────  │
  Голос B: асхат сметаны… │  ● Голос A   Динара Қ.    │
                          │     рук. отдела  ▸         │
                          │  ● Голос B   ⟨ не назван ⟩ │  ← active turn pulses
                          │     [Назначить…]           │
                          │  ○ Голос C   Сейчас говорит│
                          │     [Назначить…]           │
                          │  ───────────────────────  │
                          │  Из проекта:               │
                          │  + Асхат Н. (рук. проекта) │  ← roster quick-pick
                          │  + Гульнара С. (юрист)     │
                          │  ───────────────────────  │
                          │  Предварительно · уточнится│
                          │  после остановки           │
                          └───────────────────────────┘
```

- **Toggle:** a `person.2` glass button in the record-bar cluster, and tapping any `SPEAKER`/`Голос` token in the transcript opens the rail scrolled to that voice with its name field focused. So the two ways in are: deliberate (button) and contextual (tap the voice you just heard).
- **Slide:** rail moves in from trailing (`.move(edge:.trailing)+opacity`, `springGentle`); transcript stays put, dims 6% under a glass scrim. Reduce Motion → 180ms fade, no slide.
- **Width:** ~300 pt, fixed; transcript keeps its min 420 and compresses gracefully; on a narrow window the rail overlays (sheet-like) instead of pushing.

### 3.3 The naming interaction (label "по ходу дела")

The reviewer is **listening live**. Flow per voice:

1. A new voice produces its first turn → a new row appears in the rail (`Голос C`, `slide+fade`, `springGentle`) with `[Назначить…]`. The **currently-speaking** voice's row has a soft pulsing dot (same 1.1s heartbeat as the REC ring; Reduce Motion → static filled dot) so the reviewer can match "the voice I'm hearing now" to a row.
2. The reviewer taps `[Назначить…]` → an inline field (not a sheet — inline is faster for repeated use) with:
   - a **ФИО** text field,
   - a **должность** text field,
   - and a **roster quick-pick** below: tappable chips of the project's `roster` participants. Tapping a chip fills both fields at once. Typing filters the chips (auto-suggest).
3. Commit (Return or tap away) → the name **propagates live**: every transcript line currently attributed to that voice re-renders the human name with a brief accent tint-flash (§2.9 curve), and the operational протокол re-attributes on its next codex pass (the codex payload now carries the voice→name map so attribution is correct without waiting for Stop — see §3.6).

Microcopy: field placeholders `ФИО` / `Должность (необязательно)`. Commit button is implicit (Return); a `Готово` appears only while the field is focused.

### 3.4 The four hard states

| State | Trigger | Treatment |
|---|---|---|
| **Новый говорящий mid-meeting** | a turn whose live-embedding matches no existing provisional voice | new rail row inserts (slide+fade); if the rail is closed, the `person.2` toggle shows a small accent badge with the count of unnamed voices (`person.2.badge.plus`), a quiet nudge, never a modal |
| **Без имени (unlabeled)** | voice exists, no name committed | transcript shows the neutral `Голос B` token (`.tint`, but in an *italic-free secondary* weight to read as provisional); протокол attribution shows `Голос B` verbatim — **never fabricates a name** (anti-fabrication, consistent with the protocol subsystem). Panel row reads `⟨ не назван ⟩`. |
| **Слияние двух ID (same person)** | live similarity split one person into two voices, or user spots it | each rail row has a `⋯` → `Объединить с…` → pick another voice; the two rows merge into one, all turns re-attribute, single undo toast `Объединено · Отменить`. At Stop, reconciliation respects user merges (a user merge is a hard constraint the clustering must honor — user intent wins over cosine). |
| **Разделить (rare, post-Stop)** | final diarization split a voice the user had named as one | only offered **after Stop**, in the post-finalize panel pass: a final `SPEAKER_XX` that didn't reconcile shows as `Новый — кто это?` with the option to attach to an existing name or create new. |

**Unlabeled is a first-class, comfortable state.** Most meetings will end with some voices unnamed; that is fine. The protocol and exports render `Голос B` honestly. We never block Stop or export on naming (no "назовите всех говорящих, чтобы продолжить" gate — that would be a mode, and modes are expensive).

### 3.5 Per-project participant memory (recurring participants auto-suggested)

- The project's `roster` is the suggestion source in the rail's quick-pick and in the auto-suggest while typing. A weekly standup with the same 5 people: you tap a chip per voice, done.
- When the user types a *new* ФИО not in the roster and commits, offer a **silent, non-modal** "＋ Добавить в проект" affordance on that rail row (a small `person.badge.plus`). Tapping adds them to `roster` for next time. Not automatic — adding to the org's permanent roster is a deliberate act (you might mislabel; you don't want garbage in the roster). One tap, reversible.
- **Voiceprint hint (optional, later):** if a participant has been named in prior sessions of this project, we *may* store a coarse voice embedding centroid per participant and **suggest** ("Похоже на: Асхат Н.") on a matching live voice — suggestion only, never auto-applied, always confirmable. Marked future; not required for v1. Privacy note in project settings; embeddings stay on-device (consistent with the app's on-device promise).

### 3.6 How live naming reaches the operational протокол without waiting for Stop

The codex live payload (PROMPT_LIVE.md) already gets `protocol_prev.json` + `delta.txt` + `head.txt`. We add one file: **`speakers.json`** — the current `voice → {fio, position}` map plus the run of turn-id→voice. The prompt instruction: *attribute replicas using `speakers.json`; for voices without a name use the literal voice tag; никогда не выдумывай имя.* So the operational протокол shows real names the instant they're committed, and falls back to `Голос B` honestly otherwise. At Stop, PROMPT_FINAL.md gets the **reconciled** map (final `SPEAKER_XX` ↔ name) and rewrites attribution canonically.

This keeps the single-flight, delta-only, anti-fabrication discipline intact — we only added one small JSON to the payload.

### 3.7 SpeakerMap state model

```
struct SpeakerMap {
  voices: [VoiceID: VoiceBinding]      // live provisional voices A,B,C…
  finals: [SpeakerID: VoiceID]?        // filled at Stop (reconciliation)
}
struct VoiceBinding {
  participant: Participant?            // nil = unlabeled
  manualMerges: [VoiceID]              // user-forced merges (honored by final clustering)
  firstSeen, lastSeen: TimeInterval
}
enum SpeakerMapPhase { case live, reconciling, final }
```

`SpeakerMapPhase` runs **parallel** to LiveState (it's `.live` during recording, `.reconciling` during `finalizing`, `.final` after). It does not fold into LiveState — it's an orthogonal axis like ProtocolState.

---

## 4. Kazakhstan legally-significant Официальный протокол

A real KZ/post-Soviet official протокол has a fixed skeleton. The `Официальный` segment is an **editable rendering of that skeleton**, pre-filled from the project + the operational протокол, finalized by the user.

### 4.1 The document template (exact headings)

Rendered top-to-bottom; empty optional blocks omitted in export but shown as faint "добавить" affordances while editing:

```
            АО «<Полное наименование организации>»
                       (логотип/бланк опционально)

                          ПРОТОКОЛ
   <город>                                   «__» ________ 20__ г.
   № _____

   <Вид заседания> <наименование коллегиального органа>
   напр.: Заседание проектного комитета

   Председатель — <И.О. Фамилия>
   Секретарь    — <И.О. Фамилия>

   Присутствовали:  <N человек>
     1. <Фамилия И.О.> — <должность>
     2. …
   Приглашённые:
     1. <Фамилия И.О.> — <должность / организация>

                       ПОВЕСТКА ДНЯ:
   1. О <…>. Докладчик — <Фамилия И.О.>, <должность>.
   2. О <…>. Докладчик — …

   ── По вопросу 1 ─────────────────────────────────────
   СЛУШАЛИ:   <Фамилия И.О.> — <изложение доклада…>
   ВЫСТУПИЛИ: <Фамилия И.О.> — <…>;  <Фамилия И.О.> — <…>
   ПОСТАНОВИЛИ (РЕШИЛИ):
     1.1. <решение>. Ответственный — <Фамилия И.О.>, срок — <дата>.
     1.2. …
   Голосование: «за» — N, «против» — N, «воздержались» — N.

   ── По вопросу 2 ─────────────────────────────────────
   …

   Председатель  ____________________  <И.О. Фамилия>
   Секретарь     ____________________  <И.О. Фамилия>
```

**Exact Russian section headings (locked vocabulary):** `ПРОТОКОЛ`, `ПОВЕСТКА ДНЯ`, `СЛУШАЛИ`, `ВЫСТУПИЛИ`, `ПОСТАНОВИЛИ` (with `РЕШИЛИ` as the alternate the user can switch per the body's convention), `Присутствовали`, `Приглашённые`, `Председатель`, `Секретарь`, `Голосование`. These are typographically fixed (uppercase, the spaced-out tracking traditional for these documents is optional and off by default). Per-question blocks are numbered; решения use the `<вопрос>.<пункт>` numbering (1.1, 1.2, 2.1…) that KZ deloproizvodstvo expects.

### 4.2 codex → official-protocol field mapping

The operational `ProtocolDoc` (already structured JSON) maps mechanically into the formal skeleton. **This mapping is a deterministic transform, not a second LLM pass** — we already have the structured data; we re-shape it. codex is invoked only to *phrase* the formal `СЛУШАЛИ`/`ПОСТАНОВИЛИ` prose from the operational bullets when the user asks (a `Сформировать официальный` action), so we don't burn RAM continuously on the formal doc.

| Operational `ProtocolDoc` field | Formal section |
|---|---|
| `topic` / per-topic clusters | `ПОВЕСТКА ДНЯ` items (1., 2., …) |
| topic's main speaker (from speakerMap) | `Докладчик — Фамилия И.О., должность` |
| `discussed` (per topic) | `СЛУШАЛИ` body for that question |
| named contributions in transcript per topic | `ВЫСТУПИЛИ` list |
| `decisions` | `ПОСТАНОВИЛИ` пункты (numbered) |
| `actions` (исполнитель · задача · срок) | `ПОСТАНОВИЛИ` пункт with `Ответственный — …, срок — …` |
| `participants` + speakerMap names/positions | `Присутствовали` list |
| project chair/secretary defaults | `Председатель` / `Секретарь` |
| (manual) | `Голосование`, `Приглашённые`, `№`, дата, место |

**Codex-owned vs user-owned (the ownership rule, §5.2 expands):** the *generated* prose (`СЛУШАЛИ`/`ВЫСТУПИЛИ`/`ПОСТАНОВИЛИ` text) is codex-owned **until the user edits a field** — then that field is locked to the user (a small `lock.fill` pip appears) and codex never overwrites it on regeneration. Bureaucratic metadata (org, №, дата, председатель, голосование) is **always user-owned** — codex never touches it.

### 4.3 The bureaucratic metadata form

A `Form` (editable) at the top of the `Официальный` view, collapsed by default into a summary line (`АО «…» · Протокол № __ · 31.05.2026 · Алматы · ▸ Реквизиты`) and expandable. Fields:

```
Организация (полное наименование)    [pre-filled from Project.org]
Вид документа                        ПРОТОКОЛ (fixed)
№                                    [______]            (user)
Дата заседания                       [DatePicker]        (defaults to session.date)
Место составления (город)            [pre-filled from template]
Вид заседания                        [______]            (e.g. «Заседание проектного комитета»)
Коллегиальный орган                  [pre-filled from Project.defaultBody]
Председатель                         [roster picker]     (pre-fill from project default)
Секретарь                            [roster picker]
Присутствовали                       [multi-pick from roster + speakerMap, editable list]
Приглашённые                         [add rows]
Язык документа                       [ Русский | Қазақша | Оба ]   (§4.4)
Нумерация решений                    [ 1.1, 1.2 | сквозная ]
ПОСТАНОВИЛИ / РЕШИЛИ                  [ ПОСТАНОВИЛИ | РЕШИЛИ ]
```

**Pre-fill is the whole point:** opening `Официальный` on a fresh session inherits организация, реквизиты, председатель/секретарь defaults, город, орган, and the roster from the project — the user fills only № and date specifics. This is why the data lives on the Project (§0).

### 4.4 KK/RU bilingual handling

`Язык документа` offers `Русский | Қазақша | Оба`.

- **Русский / Қазақша:** the fixed headings render in that language (`ПРОТОКОЛ`/`ХАТТАМА`, `ПОВЕСТКА ДНЯ`/`КҮН ТӘРТІБІ`, `СЛУШАЛИ`/`ТЫҢДАЛДЫ`, `ВЫСТУПИЛИ`/`СӨЗ СӨЙЛЕДІ`, `ПОСТАНОВИЛИ`/`ҚАУЛЫ ЕТТІ`, `Председатель`/`Төраға`, `Секретарь`/`Хатшы`, `Присутствовали`/`Қатысқандар`). The body text stays in whatever language it was spoken/edited — we do not machine-translate decisions (that would risk legal mistranslation; out of scope and dangerous to fabricate).
- **Оба (bilingual):** the canonical KZ state-document layout — **two columns** (Қазақша left, Русский right) for headings and a parallel structure, OR stacked heading pairs (`ҚАУЛЫ ЕТТІ / ПОСТАНОВИЛИ`). Default to stacked pairs for headings + single-column body (simpler, prints cleanly on A4); offer two-column as an export template option. The heading vocabulary is a fixed lookup table (no LLM). Body content is authored once; only the structural scaffolding is bilingual.

A small `KK/RU` glass capsule in the `Официальный` header reflects current language; tapping cycles or opens the form field. Per HIG, state-language support is not a nice-to-have in KZ government context — it's expected — so we make it a first-class toggle, not buried in settings.

### 4.5 Draft vs Final (подписанный) status

```
enum FormalStatus { case draft, finalSigned }
```

- **draft:** fully editable; every field shows its edit affordances; codex may (re)generate non-locked prose; status pill `Черновик` (orange-soft, `doc.badge.ellipsis`). Exportable now as a *draft* (watermark optional, off by default — many users want a clean draft).
- **finalSigned:** the document **locks**. A `Финализировать` action (with a single confirm sheet — justified, because it's a deliberate legal commitment and flips editability) freezes content, stamps `checkmark.seal.fill` `Подписан`, sets `Session.status = .formalFinal`, and records a version (§5.3). Re-editing requires an explicit `Снять финализацию` (creates a new version, audit-friendly). Signature lines render as ruled blanks for wet signature, or — future — an e-sign hook (out of scope).

**Why a lock and not just "done":** a legally-significant document's value is partly that it stopped changing. The lock + version snapshot is the integrity guarantee. But it's reversible (Reversibility) via an explicit, logged un-finalize — we never trap the user, but we make changing a signed doc a conscious, recorded act.

### 4.6 Where the formal protocol sits — final answer

**A third segment `Официальный` in the right pane, backed by its own editable document model — NOT a mere export template, NOT a mode of the operational протокол.** Reasons:
- It has its own persistent, user-owned content (metadata, signatures, finalization, versions) that the operational протокол does not and should not carry.
- It must be re-openable and re-exportable independent of the live session (the operational протокол is ephemeral-living; the formal one is an archived artifact).
- It is *seeded* from the operational протокол (the codex→formal mapping) but then **diverges under user edits** — two documents, one source of truth for the raw decisions, two presentations.

So: one session, three right-pane views — `Протокол` (live truth), `Саммари` (prose), `Официальный` (legal artifact). The transcript underlies all three.

---

## 5. Editing, versioning, export lifecycle

### 5.1 What's editable, and how

Everything in `Официальный` (and corrections to the operational протокол and transcript) is **inline-editable**:

- **Transcript:** tap a line → editable `TextField` to fix ASR errors; tap a speaker token → opens the speaker rail (§3). Edits are tracked; a corrected line shows no badge (corrections are the norm, not an event).
- **Operational протокол rows:** tap a bullet/action → inline edit task/исполнитель/срок. Editing a codex-owned field **locks that row** (a `lock.fill` pip) so the next live codex pass won't overwrite the user's fix.
- **Официальный fields:** metadata via the `Form` (§4.3); СЛУШАЛИ/ВЫСТУПИЛИ/ПОСТАНОВИЛИ via inline multiline `TextEditor` per block; повестка items add/reorder/delete; решения пункты add/number/assign.

Edit affordance language: fields are visibly editable on hover (subtle glass field outline), commit on Return/blur, Esc cancels. No "режим редактирования" toggle — the document is always editable until finalized (avoid modes).

### 5.2 codex-vs-user conflict (the lock rule)

The live engine keeps updating the operational протокол during recording. Conflict: codex wants to rewrite a field the user just edited.

**Rule: user edits always win and lock the field.** Concretely:
- Each ProtocolDoc item carries `userEdited: Bool` and `lockedFields: Set`. Once a field is user-edited, the merge-by-id step **skips** that field on subsequent codex passes (the JSON merge already keys by id; we extend it to respect per-field locks).
- codex may still *add new* rows and update *unlocked* fields. So a user fixing one решение doesn't freeze the whole doc.
- If codex's new content for a locked field differs materially, we **do not** silently discard it — a tiny, non-intrusive `↻ codex предлагает правку` affordance appears on that row (a one-tap "показать предложение" diff), so the user can opt in. Default is: user's version stands, no nag. This honors both anti-fabrication (don't lose the model's signal) and user authority (don't override the human).
- For the `Официальный` doc: it is **not** continuously updated by codex (formal prose is generated on demand, §4.2), so conflicts are rarer. A regenerate (`Пересобрать из протокола`) explicitly warns it will refresh **unlocked** sections only.

### 5.3 Versioning

```
struct FormalVersion { id, createdAt, label(.draftExport/.finalized/.unfinalized/.manualSnapshot), snapshotData }
```

- A version snapshot is recorded automatically on: **each export**, **finalize**, **un-finalize**. Plus a manual `Сохранить версию`.
- A simple `Версии` list (sheet or a right-edge popover) shows timestamped snapshots with their label; tap to **view** (read-only) or **восстановить** (creates a new version from the old). Lightweight — JSON snapshots, not a full VCS. This gives the "re-open + edit + re-export later" path an audit trail, important for a legal document.

### 5.4 Two export moments

Both use the existing `ImageRenderer`→PDF pipeline, rendering a fresh `FormalProtocolDocumentView` (A4 page geometry, KZ margins, the §4.1 layout) so export never disturbs the editor.

| Moment | Trigger | Output |
|---|---|---|
| **Быстрый черновик (сейчас)** | `Экспорт черновика` while `draft` | PDF of current state; filename `Протокол (черновик) — <Орг> — <YYYY-MM-DD> — №__.pdf`; optional faint `ЧЕРНОВИК` watermark (off by default); records a `.draftExport` version |
| **Финальный официальный (позже)** | `Экспорт официального` (enabled when `finalSigned`, or warns if still draft) | clean PDF, no watermark, signature ruled-lines, filename `Протокол — <Орг> — №__ — <YYYY-MM-DD>.pdf`; records nothing new beyond the finalize version |

Export sheet (one modal, justified — self-contained) extends the existing one: `Язык (Рус/Қаз/Оба)`, `Включить расшифровку приложением` (off default; appends the full transcript as «Приложение»), `Черновик/Официальный`, filename preview, `[Отмена] [Сохранить]`. Confirmation toast as before (`Сохранено … · Показать в Finder`).

**Re-export later** is just: re-open the session → `Официальный` → edit → `Экспорт`. Because the document model persists per session, nothing is lost between the quick draft and the final. The PDF is always an *export*, never the only copy (consistent with the existing rule).

---

## 6. State model deltas (on top of existing enums)

Existing (unchanged): `Mode {file, live}`, `LiveState {…}`, `ProtocolState {…}`, `ExportState {…}`.

**New orthogonal axes (do not fold into the above):**
```
enum NavScope { case allSessions, recents, unfiled, project(Project.ID) }   // sidebar selection
enum SessionStatus { case recording, transcribed, formalDraft, formalFinal }
enum SpeakerMapPhase { case live, reconciling, final }                       // parallel to LiveState
enum SpeakerRailState { case hidden, open(focus: VoiceID?) }
enum FormalStatus { case draft, finalSigned }
enum FormalEditTarget { case none, metadata, agendaItem(id), question(id) }  // what's being inline-edited
enum VersionSheet { case closed, list, viewing(FormalVersion.ID) }
```

**Coupling rules (the only cross-axis dependencies):**
- `LiveState == .recording` ⇒ split view auto-collapses to `.detailOnly`; `SpeakerMapPhase == .live`.
- `LiveState == .finalizing` ⇒ `SpeakerMapPhase = .reconciling`; the §2.11 renumber wave also applies human names.
- `LiveState == .finalized` ⇒ `SpeakerMapPhase = .final`; `SessionStatus` becomes `.transcribed`.
- First time the user opens `Официальный` and saves ⇒ `SessionStatus = .formalDraft`.
- `Финализировать` ⇒ `FormalStatus = .finalSigned` ⇒ `SessionStatus = .formalFinal`; document locks.
- User edit on any codex-owned field ⇒ that field's lock set; codex merge skips it.

`SpeakerMapPhase`, `FormalStatus`, and `SessionStatus` are persisted per session; `NavScope`, `SpeakerRailState`, `FormalEditTarget`, `VersionSheet`, `ExportState` are UI-ephemeral.

---

## 7. Layout deltas

- **Shell:** wrap the existing root in `NavigationSplitView(sidebar:content:detail:)`. The current `ZStack { gradient; VStack{…} }` becomes the **detail** view verbatim. The gradient now lives in the detail column only; sidebar/content use the system sidebar material (`.regular` glass list rows over the standard sidebar background) for native macOS feel — don't paint the gradient behind the lists (it would fight list legibility; Deference).
- **Sidebar rows:** project row = `HStack{ icon(building.2 / folder) ; VStack{ name .body ; "N сессий" .caption .secondary } }`, glass selection highlight (system). System smart-lists at top use `list.bullet`/`clock`/`tray`.
- **Content (Сессии) rows:** `HStack{ statusDot ; VStack{ title .body ; "31 мая · 23 мин · 4 уч." .caption .secondary } ; Spacer ; chevron }`, min height 44, `.contentShape`.
- **Detail header:** when idle → session title + `Файл|Запись` switch (§2.3) + `Реквизиты` shortcut; when recording → record bar (existing). The right-pane segment grows to 3 (`Протокол|Саммари|Официальный`).
- **Speaker rail:** trailing overlay on the transcript pane, ~300pt, `.glassEffect(.regular, in: .rect(cornerRadius:18))`, with its own `✕`. Pushes transcript on wide windows, overlays on narrow (`ViewThatFits`).
- **Официальный view:** a vertically scrolling `Form`-topped document — collapsed реквизиты summary, then the rendered skeleton with inline-editable blocks, then signature lines. A right-edge `Версии` / status pill cluster.
- All spacing/radii/glass per the existing tokens table; no new tokens needed except rail width (300) and A4 export page geometry (595×842 pt at 72dpi for the renderer).

---

## 8. Microcopy (Russian) — new elements

**Navigation / creation**
- `Новый проект`, `Новая запись`, `Импорт файла`
- Empty detail: «Выберите сессию слева или создайте новую запись»
- Empty sessions list: «В этом проекте пока нет записей. Начните новую запись или импортируйте файл.»
- «Без проекта» (system project), «Все сессии», «Недавние»
- Project roster empty: «Добавьте типовых участников — их можно будет быстро назначать говорящим.»
- Collapse hint: «Колонки свёрнуты для записи · ⌃⌘S вернёт»

**Speaker rail**
- Title: «Говорящие»
- Row unnamed: «⟨ не назван ⟩», button «Назначить…»
- Now speaking: «Сейчас говорит»
- Fields: «ФИО», «Должность (необязательно)»
- Roster pick header: «Из проекта:»
- Add to project: «＋ Добавить в проект»
- Merge: «Объединить с…», toast «Объединено · Отменить»
- Footnote: «Имена сейчас — предварительные; после остановки QazSpeech уточнит, кто есть кто, и перенесёт ваши подписи.»
- Post-Stop new: «Новый — кто это?»

**Официальный протокол**
- Segment: «Официальный»
- Status pills: «Черновик», «Подписан»
- Actions: «Сформировать официальный», «Пересобрать из протокола», «Финализировать», «Снять финализацию», «Сохранить версию», «Версии»
- Regenerate warning: «Обновятся только незаблокированные разделы. Ваши правки сохранятся.»
- Finalize confirm: «Финализировать протокол? После этого документ блокируется. Изменить можно будет, сняв финализацию.»
- Language toggle: «Русский», «Қазақша», «Оба»
- Реквизиты summary affordance: «Реквизиты»
- Locked-field hint: «Отредактировано вручную — авто-обновление не затронет»
- codex suggestion: «codex предлагает правку · показать»

**Export**
- «Экспорт черновика», «Экспорт официального»
- Sheet toggles: «Включить расшифровку приложением», «Язык документа», «Черновик / Официальный»
- Toast: «Сохранено: Протокол — АО «…» — №__ — 2026-05-31.pdf · Показать в Finder»

**Section headings (fixed, RU):** `ПРОТОКОЛ`, `ПОВЕСТКА ДНЯ`, `СЛУШАЛИ`, `ВЫСТУПИЛИ`, `ПОСТАНОВИЛИ` / `РЕШИЛИ`, `Присутствовали`, `Приглашённые`, `Председатель`, `Секретарь`, `Голосование`, `Докладчик`, `Ответственный`, `срок`.
**Section headings (fixed, KK):** `ХАТТАМА`, `КҮН ТӘРТІБІ`, `ТЫҢДАЛДЫ`, `СӨЗ СӨЙЛЕДІ`, `ҚАУЛЫ ЕТТІ`, `Қатысқандар`, `Шақырылғандар`, `Төраға`, `Хатшы`, `Дауыс беру`, `Баяндамашы`, `Жауапты`, `мерзімі`.

---

## 9. ASCII mockups

### 9.1 Project sidebar + sessions + detail (idle session)

```
┌─────────────┬──────────────────────────┬───────────────────────────────────────────┐
│ ПРОЕКТЫ      │ АО «КазТрансСтрой»        │  Сессия · 31 мая 2026          [Файл|Запись]│
│             │ Реквизиты ▸               │                                             │
│ ⌖ Все сессии│ ────────────────────────  │  ┌─Транскрипт────────┐ ┌─Протокол|Сам|Офиц┐│
│ ◷ Недавние  │ ＋ Новая запись   ＋ Импорт│  │ Здесь появится     │ │ Протокол появится││
│ ▤ Без проек.│ ────────────────────────  │  │ расшифровка        │ │ после расшифровки││
│ ─────────── │ ● Проектный комитет       │  │       〜waveform     │ │                  ││
│ 🏢 КазТранс… │   31 мая · 23 мин · 4 уч. │  │                    │ │                  ││
│ 🏢 Тендерная│ ✓ Планёрка отдела  ◔подпис│  │                    │ │                  ││
│   комиссия  │   30 мая · 12 мин · 6 уч. │  └────────────────────┘ └──────────────────┘│
│ 📁 1:1 с CTO│ ◐ Бюджет Q3       черновик│  [Саммари]  [Экспорт PDF]                    │
│ ─────────── │   28 мая · 41 мин · 2 уч. │  Готово к записи                            │
│ ＋ Новый про…│                          │                                             │
└─────────────┴──────────────────────────┴───────────────────────────────────────────┘
```

### 9.2 Live speaker-naming rail in action (recording, sidebar auto-collapsed)

```
┌◀┐──────────────────────────────────────────────────────────────────────────────────┐
│ │ ● REC  00:14:32  ▮▮▯▮▯▮▮▯▮▯   [⏸] [■ Стоп] [👥²]   «Бизнес-обзор»                  │
│ │ ┌─Транскрипт──────────────────────────────┐ ┌─Говорящие ───────────────── ✕ ─────┐│
│ │ │[00:11] Динара Қ.: бүгінгі күн тәртібінде │ │ ● Голос A   Динара Қ.              ││
│ │ │        релиз даталары и маркетинг бюджет │ │    рук. отдела            ⋯        ││
│ │ │·············· голос сменился ············ │ │ ● Голос B   ⟨ не назван ⟩         ││
│ │ │[00:31] Голос B: асхат сметаны жума күніне │ │    [ ФИО ________________ ]        ││
│ │ │        дейін дайындау керек деп ойлаймын  │ │    [ Должность __________ ]  Готово││
│ │ │[00:44] Голос C: …подрядчик деген сұрақ    │ │ ○ Голос C   Сейчас говорит        ││
│ │ │        бойынша менің ойымша…  (interim)   │ │    [Назначить…]                   ││
│ │ │                              [↓ К концу]  │ │ ──────────────────────────────────││
│ │ └─────────────────────────────────────────┘ │ Из проекта:                       ││
│ │ [Саммари]  [Экспорт PDF]                     │ + Асхат Н. (рук. проекта)         ││
│ │ Идёт запись · протокол обновляется           │ + Гульнара С. (юрист)             ││
│ │                                              │ ─ Предварительно · уточнится после ││
│ │                                              │   остановки записи                ││
│ └──────────────────────────────────────────── └────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────────────────────┘
   👥² = две непривязанные реплики (badge on the toggle)
```

### 9.3 Editable Официальный протокол with bureaucratic form

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│  Протокол | Саммари | [Официальный]                    «Черновик»  [KK/RU: Рус ▾]      │
│  ┌────────────────────────────────────────────────────────────────────────────────┐  │
│  │ ▾ Реквизиты                                                                      │  │
│  │   Организация  АО «КазТрансСтрой»            № [ 14 ]   Дата [ 31.05.2026 ▾ ]    │  │
│  │   Место [ Алматы ]   Вид заседания [ Заседание проектного комитета ]            │  │
│  │   Председатель [ Динара Қ. ▾ ]   Секретарь [ Асхат Н. ▾ ]                       │  │
│  │   Присутствовали [ 4 · изменить ]   Приглашённые [ + добавить ]                  │  │
│  ├────────────────────────────────────────────────────────────────────────────────┤  │
│  │                              ПРОТОКОЛ                                            │  │
│  │   Алматы                                          «31» мая 2026 г.   № 14        │  │
│  │   Заседание проектного комитета                                                 │  │
│  │   Председатель — Динара Қ.        Секретарь — Асхат Н.                           │  │
│  │   Присутствовали: 4 чел.  1. Динара Қ. — рук. отдела  2. … 🔒                    │  │
│  │                                                                                  │  │
│  │                          ПОВЕСТКА ДНЯ:                                           │  │
│  │   1. О переносе релиза. Докладчик — Динара Қ., рук. отдела.        [edit]        │  │
│  │   2. О смете подрядчика. Докладчик — Асхат Н.                      [edit]        │  │
│  │                                                                                  │  │
│  │   ── По вопросу 1 ───────────────────────────────────────────────               │  │
│  │   СЛУШАЛИ:   Динара Қ. — о необходимости переноса релиза на Q3…  [✎ codex]      │  │
│  │   ВЫСТУПИЛИ: Асхат Н. — о рисках для бюджета.                                    │  │
│  │   ПОСТАНОВИЛИ:                                                                    │  │
│  │     1.1. Перенести релиз на Q3. Ответственный — Динара Қ., срок — 06.06. 🔒      │  │
│  │     1.2. Утвердить бюджет после оценки сметы.            ↻ codex предлагает…     │  │
│  │   Голосование: «за» — 4, «против» — 0, «воздержались» — 0.        [+ голосов.]   │  │
│  │                                                                                  │  │
│  │   Председатель  ______________________  Д. Қ.                                   │  │
│  │   Секретарь     ______________________  А. Н.                                   │  │
│  └────────────────────────────────────────────────────────────────────────────────┘  │
│  [Сформировать официальный]  [Пересобрать из протокола]  [Финализировать]  [Версии]    │
│  [Экспорт черновика]                                                                   │
└────────────────────────────────────────────────────────────────────────────────────────┘
   🔒 = отредактировано вручную (codex не перезапишет)   ✎ codex = сгенерировано, можно править
```

---

## 10. HIG rationale digest (why each major decision)

- **Documents-app shell (NavigationSplitView):** matches the user's existing mental model (Pages/Numbers); puts reusable bureaucratic data in its natural container; three columns = three nouns, each answering one question (Squint Test). Detail-only collapse while recording = Deference.
- **Source decided at creation, switch hidden after content:** a session is one audio source; a persistent switch would lie. Reversible before content, removed after (Remove Test + Reversibility).
- **Speaker rail (slide-in, not popover/column):** naming is continuous «по ходу дела»; a re-summoned popover is friction, a permanent column steals transcript width. The rail is summonable two ways (button + tap-the-voice) and dismissible. Provisional «Голос A/B» honors the deferred-diarization truth instead of faking stable IDs.
- **Provisional→final reconciliation:** never claim a `SPEAKER_XX` is final mid-meeting; carry the human name across the Stop renumber. Honesty surfaced in microcopy (Mom Test: the user understands names may shift).
- **Unlabeled is first-class:** never gate Stop/export on naming (modes are expensive); render `Голос B` honestly (anti-fabrication).
- **Formal протокол as its own document, not a template:** it has user-owned content, finalization, versions, independent re-export — too much identity to be a render pass.
- **Pre-fill from project:** the reason the Project layer exists; fills only what's meeting-specific (Remove Test on re-entry).
- **User-edit-wins lock:** the human is the authority on a legal document; codex adds and updates unlocked fields only, surfaces (never forces) suggestions on locked ones.
- **Draft↔Final lock with reversible un-finalize + versions:** a legal document's integrity is partly that it stopped changing; the lock + snapshot guarantees it, the explicit logged un-finalize keeps the user un-trapped.
- **One ImageRenderer pipeline, A4 geometry, two export moments:** one source of truth for screen+print; quick draft now, clean official later, PDF always an export not the only copy.
- **KK/RU as a first-class toggle:** state-language support is expected in KZ government context, not a buried setting; headings are a fixed lookup (no risky machine translation of legal text).

---

## 11. Build order (suggested, non-binding)

1. **Shell:** `NavigationSplitView`; move the current screen into `detail`; `Project`/`Session` models + persistence (Application Support, beside the existing `LiveSessions/`).
2. **Creation flows:** Новый проект sheet (= project-scope metadata form), Новая запись / Импорт файла, «Без проекта» fallback.
3. **Speaker rail:** provisional voices off the existing VAD speaker-change feature; rail UI; live name propagation into transcript + `speakers.json` into the codex live payload; merge/unlabeled/new states.
4. **Stop reconciliation:** map final `SPEAKER_XX` ↔ provisional voices, carry names, post-Stop «новые» pass; honor user merges as clustering constraints.
5. **Официальный document model + view:** codex→formal deterministic mapping; the §4.1 skeleton with inline-editable blocks; bureaucratic `Form`; per-field lock set.
6. **Bilingual heading table; draft/final lock; versions.**
7. **Export:** `FormalProtocolDocumentView` (A4) → `ImageRenderer` PDF; extend the existing export sheet (язык, draft/official, приложение).
8. Wire `SessionStatus` dots, sidebar badges, collapse-on-record, and the debug state-gallery cases for the new states.
```
