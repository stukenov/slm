# exp061b — Code-mix language strategy (KZ-enterprise moat)

**Status:** PLAN ONLY. Feeds the `code` config of `Til-corpus` (exp061) and the code/struct slice
of the v2 tokenizer corpus (exp062). License constraint from CORPUS_GROW_TASK: **permissive only**.

## Thesis (moat)

Til's code differentiator is **NOT Python** (loses to global models) — it's **1С + Bitrix +
Russian-commented code + SAP/ABAP**. That covers real KZ-enterprise that global code models can't do.
Mainstream langs are table-stakes (cover them, don't compete on them).

## Tier 1 — mass + KZ-relevant (bulk volume)

- **Python** — ML / backend / gov digitalization
- **JavaScript/TypeScript** — front (React/Vue), Node
- **Java** — banks (Kaspi, Halyk), enterprise, Android
- **C#/.NET** — enterprise, gov, Windows shops
- **PHP** — web, legacy, outsourcing
- **SQL** (PostgreSQL / MS SQL / Oracle) — every enterprise
- **HTML/CSS**

## Tier 2 — KZ/CIS differentiators (high value, globally under-covered) ⭐

- **1С:Предприятие 8** — huge in CIS (accounting/ERP), own language on **Russian syntax**. Global
  models barely know it → **killer feature**.
- **1C-Bitrix** (PHP CMS) — dominates CIS web/ecommerce.
- **Code with RUSSIAN comments/identifiers** — reality of KZ dev; global code models trained on
  English comments → large gap.
- **SAP/ABAP** — oil&gas (KMG, нефтянка) runs SAP.

## Tier 3 — mobile / modern

- **Kotlin** (Android banking), **Swift** (iOS — Kaspi/Halyk)
- **Go** — fintech / microservices (Kaspi)
- **Dart/Flutter** — startups, cross-platform

## Plus infra

- Bash / PowerShell, Docker / YAML, Git, configs
- eGov stack, SmartBridge integrations (gov)

## Proposed code-mix proportions

```
Python 22 / JS-TS 18 / Java 12 / C# 10 / PHP(+Bitrix) 10 /
SQL 8 / 1С 8 / HTML-CSS 5 / Go 3 / Kotlin-Swift 2 / SAP-ABAP 1 / other 1
```
- **~30% of all code carries Russian comments** (KZ realism) — enforce as a cross-cutting target.

## Where to get it

| group | source | notes |
|-------|--------|-------|
| mainstream (Py/JS/Java/C#/PHP/Go/Kotlin/SQL/HTML) | **github-code-clean** (already collecting) — has `language` field → rebalance to proportions; The Stack v2 / StarCoder if accepted (gated) | permissive ✅ |
| **Russian-commented code** | filter github-code-clean docs containing Cyrillic in comments → **oversample**; + targeted GitHub repos | permissive ✅, detectable |
| **1С / Bitrix / SAP-ABAP** | scarce in The Stack → **targeted collect**: Infostart (1С), Bitrix marketplace, GitHub `language:1C` / `bsl`, Habr code, gov repos | ⚠️ **license risk** (much 1С/Bitrix proprietary) |

## Execution notes (data agent)

1. **Rebalance mainstream from github-code-clean** — it exposes `language` (already captured as
   `plang` in `collect_code.py`). Post-collect, sample per-language to hit the proportions instead
   of taking the raw distribution. Cheap, permissive, covers Tier 1 + Tier 3 mostly.
2. **Russian-commented oversample** — add a pass that keeps github-code-clean docs whose `code`
   contains Cyrillic (regex `[а-яё]` in comment lines) and oversamples them toward the ~30% target.
   Free differentiator from data we already pull.
3. **1С/Bitrix/SAP — separate scarce-collect** (like the kk extras): probe permissive availability
   first (most is proprietary → **license blocker**). Options if no permissive corpus:
   (a) permissive-only subset (GitHub repos with MIT/Apache + `.bsl`/`.epf` exports);
   (b) **synthetic** 1С/Bitrix code via a strong model (exp060-style) — likely the realistic path
   for the moat, since clean permissive 1С corpus barely exists.
4. **License guard stays** — exclude non-permissive; flag 1С/Bitrix items lacking a clear permissive
   license. The moat may have to come mostly from synthetic + the small permissive slice.

## Tokenizer implications (→ exp062)

- The code/struct tokenizer slice must include **1С keywords (Russian-syntax)** + **Russian-comment
  code** so v2 learns those units (else 1С/ru-comments fragment badly). Add to §4 corpus.
- 1С on Russian syntax means **Cyrillic identifiers in code** — the digit/byte-fallback + Cyrillic
  coverage already help; ensure code slice isn't English-only.

## Risk / decision

- **Biggest moat (1С/Bitrix/SAP) is the hardest to source permissively.** Likely synthetic-led.
  Decide: how much to invest in scarce-collect vs synthetic generation for the KZ-enterprise moat.
- Mainstream + ru-commented code are easy + permissive (github-code-clean) → do those now in exp061;
  treat 1С/Bitrix/SAP as a separate targeted/synthetic workstream.
