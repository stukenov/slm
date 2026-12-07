# exp062 — Til tokenizer v2 (MorphoBPE-96K → v2: math/code/json-aware)

**Status:** PLAN ONLY (no execution). Supersedes `Til-vocab-morphbpe-96k-kkrumix-v1` (exp056).

## 0. Critical constraint (read first)

A retrained tokenizer = **new vocab** → it changes token ids and the tokenization of
existing text. Consequences:

- `Til-Mix-1b1-base` (v1, embeddings tied to the 96K v1 vocab) **cannot be fine-tuned**
  onto v2 — requires **pretrain from scratch**.
- All pre-tokenized `.npy` (kk 9.6B, mix 12B) are **stale** → must be **re-tokenized**
  with v2 on H100.
- The **clean-text** corpus (`Til-corpus` configs) is tokenizer-agnostic → reused as-is.

**Therefore:** fold exp062 into the exp061 v2 retrain. Order: build v2 tokenizer → re-tokenize
`Til-corpus` on H100 → pretrain `Til-Mix-1b1-base-v2` from scratch on the new tokens.
Do **not** ship v2 tokenizer against the v1 model.

## 1. Problems in v1 (from inference audit)

Good already: code indentation (4sp/8sp/tab = 1 tok), operators (`==`,`!=`,`->`,`=>`,`**`,`<=`,`>=`,`::`,`&&`) = 1 tok.

Broken / missing:
1. **Numbers** — non-deterministic multi-digit merges (`12345→[123,45]`, `2024→[20,24]`,
   `3.14159→[3,.,14,159]`) → model can't align place value → arithmetic ~impossible. **#1 fix.**
2. **Chat/instruct special tokens — absent.** Only `<pad><s></s><unk>`. `<|im_start|>`,
   `<|im_end|>`, `<|endoftext|>` shatter into ~7 tokens. No role tokens.
3. **FIM tokens — absent.** No `<fim_prefix/suffix/middle>` → no code-completion training.
4. **LaTeX/math units fragment.** `\frac{1}{2}→7 tok`, `x^2→3 tok`. No `\frac \sqrt \sum`, `^ _` units.
5. **byte_fallback unclear** — `<unk>` present → may UNK rare unicode/emoji. Must guarantee no-UNK.
6. **No reserved slots** for adding specials later without embedding resize.
7. **NEW REQ — structural / agent output must be extra-cheap** (see §1b).

## 1b. The "agent tax" — structure costs ~1.6–2.5× prose (the real target)

Agent/tool models spend most of each turn on **structure**, not prose — and structure is the
worst-tokenized part today. Chars/token (higher = better; prose ≈ 4–5):

| pattern | chars/tok | note |
|---------|-----------|------|
| diff hunk `@@ -1,3 +1,4 @@` | 1.94 | **worst** |
| md table `| x | 1 |` | 2.30 | bad |
| JSON nested | 2.40 | bad |
| URL | 2.40 | |
| code fence ` ```python ` | 2.50 | |
| file paths | 2.70 | |
| reasoning `<thinking>` | 2.70 | |
| JSON tool-args | 2.88 | |
| markdown head+list | 3.00 | |
| tool-call XML | 3.25 | |
| code keywords (`async`/`await`) | 4.10 | ok |

Example: `{"name": "get_weather", "arguments":` → `['{"','name','":',' "','get','_','weather','",'…]`
— JSON punctuation shatters.

**Insight:** what gets emitted *every turn* is the highest-ROI thing to cheapen. Priority order
(frequency × current inefficiency):
1. **Tool-call / function-call blocks** — control tokens for call start/end + arg separators
   (à la Llama-3.1 `<|python_tag|>`) instead of spelled-out JSON/XML; frequent keys as 1 token.
2. **JSON atoms** — `{"`, `":`, `": "`, `", "`, `"}`, `[{`, `}]`, `: [`, `true false null` (some exist, finish).
3. **Markdown atoms** — `###`, ` ``` `, ` ```python `, `**`, `- `, `\|`, table separator.
4. **Diff/patch atoms** (file-editing agents) — `@@`, `+++`, `---`, line prefixes `+`/`-` (worst, 1.94).
5. **Single-digit numbers** — ids / args / math (currently `20,24` merges).
6. **Turn/role/reasoning special tokens** — `<|im_start|>` system/user/assistant/tool_result,
   `<thinking>` — for multi-turn agent loops (currently 0 special tokens).
7. **Paths / URLs** — `/src/`, `.py`, `./`, `https://`.

Cheapening these saves tokens on **every turn** → cheaper, faster, more fits in context.

## 2. Vocab budget — target **131_072 (128K)** (round 2^17)

96K → 128K: room for code symbols + multilingual + agentic + specials without squeezing kk/ru.
NOT 256K (old sozkz-256k) — for a small model the embedding dominates params and wastes capacity.
For 1–3B, **128K is the sweet spot**: embedding 128K×2048 tied ≈ 268M params (~25% of a 1.08B model)
— acceptable, and tying keeps it single-counted.

| block | size | purpose |
|-------|------|---------|
| core specials | ~8 | `<pad>=0 <s>=1 </s>=2 <unk>=3` + `<|endoftext|>` `<mask>` |
| chat/turn/reasoning control | ~16 | `<|im_start|> <|im_end|>` + system/user/assistant/tool_result roles + `<thinking></thinking>` |
| tool-call control | ~8 | call start/end + arg separator (Llama-3.1 `<|python_tag|>`-style), `<tool_call></tool_call>` `<tool_response></tool_response>` |
| FIM | ~6 | `<|fim_prefix|> <|fim_suffix|> <|fim_middle|> <|fim_pad|> <|file_sep|> <|repo_name|>` |
| JSON atoms | ~60 | §5.2 |
| tool-call keys | ~40 | §5.1 |
| markdown atoms | ~30 | §5.3 |
| diff/patch atoms | ~16 | §5.4 |
| path/URL atoms | ~30 | §5.5 |
| LaTeX protected | ~150 | `\frac \sqrt \sum \int \alpha … ^ _ \begin{…}` |
| **reserved** | **384** | `<|reserved_0..383|>` (256–512 band) for future, no resize |
| **BPE merges** | ~130_300 | learned over the balanced corpus |

Total hard-reserved ≈ 640 + 384 reserved. The extra 128K−96K headroom goes to BPE merges → lifts
code/math/multilingual fertility (more units before the tail).

**Design principle (avoid over-reserving):** hard-reserve only (a) all **control/special** tokens
(chat/FIM/tool/reasoning — must never split) and (b) the **highest-frequency** multi-char atoms.
For the long tail of JSON/md/diff/path fragments, rely on **corpus coverage** (boost code/json/md/
diff/agent-trace data in §4) so BPE learns them organically — hard-reserving hundreds of strings
wastes vocab and can hurt rare-domain fertility.

## 3. Pre-tokenizer — the #1 fix (digits) + byte-fallback

- **Digits → single-digit split.** Add `pre_tokenizers.Digits(individual_digits=True)` BEFORE
  BPE so `12345 → 1 2 3 4 5`, `2024 → 2 0 2 4`, `3.14159 → 3 . 1 4 1 5 9`. Exclude digit-digit
  merges during BPE training (digits never merge). Rationale: single-digit (Llama2/Falcon/PaLM)
  = best place-value alignment for a small model; accept higher number-fertility for arithmetic.
- **byte_fallback = True** (or keep pure GPT-2 **ByteLevel** which already cannot UNK). Guarantee:
  every byte representable → **never `<unk>`** (emoji, rare unicode safe). Verify on emoji/CJK probe.
- Keep ByteLevel for whitespace/code (indent already good). Order: ByteLevel(add_prefix_space) →
  Digits(individual) → BPE.

## 4. Tokenizer-training data mix (the recipe — note ≠ model-training corpus mix)

**Tokenizer train-mix** (what BPE is fit on, ~5–10 GB chars sample):

| domain | **share** | why |
|--------|-----------|-----|
| **kk** | **22%** | agglutinative → needs more merges; moat; keep fertility low (NOT 35 — en dominates by frequency anyway) |
| **en** | **28%** | frequent, gets many merges regardless; 28% enough |
| **ru** | **18%** | ≈ |
| **code** | **20%** | incl **1С (Russian-syntax)** + **Bitrix** + **Russian-commented code** (exp061b moat) — else they fragment |
| **math** | **7%** | symbols matter, volume not (the digit rule matters more than math share) |
| **agentic** | **5%** | JSON / markdown / tool-call / diff samples (§5) |

Logic: upweight kk (morphology+moat), give code enough (else fertility spikes); en already dominates
by frequency so 28% suffices; math low because single-digit rule (§3) does the heavy lifting, not volume.

> **Distinct from the MODEL-training corpus mix** (train-time domain ratios for the actual pretrain):
> **kk 15 / en 35 / ru 18 / code 20 / math 12** — achieved by up/down-sampling unique tokens at train
> time (kk upsampled from ~9.6B unique; en is the most-sampled → ensure enough en unique in exp061).
> The two mixes serve different goals: tokenizer mix tunes *fertility*; corpus mix tunes *what the
> model sees*.

## 5. Structural / agent-tax atoms (cut the per-turn tax)

Two mechanisms together: **(A)** hard-reserve control tokens + highest-frequency atoms (1 token,
never split); **(B)** boost code/json/md/diff/agent data in the tokenizer corpus (§4) so BPE learns
the long tail. Curated atom lists below (~180 hard-reserved total; the rest via corpus coverage).

**5.1 Tool-call keys (~40)** — `"name"` `"arguments"` `"parameters"` `"type"` `"function"`
`"role"` `"content"` `"id"` `"tool_calls"` `"tool_call_id"` `"properties"` `"required"`
`"description"` `"enum"` `"items"` `"$ref"` `"default"` `"format"` + `<tool_call></tool_call>`
`<tool_response></tool_response>` `<tools></tools>` + a tool-call **control** token + arg
**separator** control token (Llama-3.1 `<|python_tag|>`-style) so a call needn't spell out JSON/XML.

**5.2 JSON atoms (~60)** — `{"` `":` `": "` `","` `", "` `"}` `"},{"` `":[` `":{` `]}` `}]` `[{`
`",\n` `null` `true` `false` `": null` `": true` `": false` `": [` `": {` `"]` `0,` `1,` (and
common scalar wrappers). Goal: JSON punctuation stops shattering.

**5.3 Markdown atoms (~30)** — `###` `##` `####` ` ``` ` ` ```python ` ` ```json ` `**` `- ` `* `
`1. ` `\| ` ` |\n` table separator `|---` `> ` `[` `](` `![`.

**5.4 Diff/patch atoms (~16, worst pattern 1.94)** — `@@` `@@ -` `+++ ` `--- ` `+++ b/` `--- a/`
`diff --git ` + line-prefix `+`/`-` handling (so added/removed code lines don't re-pay the prefix).

**5.5 Path / URL atoms (~30)** — `/src/` `/lib/` `/tests/` `./` `../` `.py` `.js` `.ts` `.md`
`.json` `.txt` `https://` `http://` `www.` `github.com/` `://`.

**5.6 Agent/ReAct (~10)** — `Thought:` `Action:` `Action Input:` `Observation:` `Final Answer:`
(+ `<thinking></thinking>` already in chat-control §2).

Target: tool-call line `{"name": "get_weather", "arguments": {"city": "Astana"}}` drops ~30 → ~10–12
tokens; a diff hunk and md table roughly halve; JSON tool-args 2.88 → ≥4.0 chars/tok.

## 6. LaTeX / math symbolic units

- Protected list ~150: `\frac \sqrt \sum \int \prod \lim \infty \alpha \beta \gamma \theta \pi
  \cdot \times \leq \geq \neq \approx \rightarrow \begin{ \end{ \left \right \mathbb \mathcal`,
  plus `^` `_` as standalone usable units.
- Rest learned from math corpus (OpenWebMath/FineMath are LaTeX-dense).
- Note: digits inside math still single-digit (good for arithmetic); LaTeX commands cheap.

## 7. Fertility targets — chars/token (higher = better; goal: equalize kk≈ru≈en, lift code/math)

Current v1 baseline → v2 target:

| domain | v1 chars/tok | **v2 target** | note |
|--------|--------------|---------------|------|
| kk | 6.07 | ~5–6 (keep high) | upweight (§4) holds it; moat |
| ru | 5.45 | ~5–6 | |
| en | 4.78 | ~5–6 | en@28% lifts it toward kk/ru |
| code | 2.80 | **~3.5–4** | more merges (128K) + symbol/atom tokens |
| math | 2.27 | **~3.5–4** | LaTeX units + symbol tokens (numbers single-digit, intentional low) |
| json/agent | (see below) | **extra-cheap** | §1b structural targets |

Goal phrased by the recipe: roughly **equal** fertility across kk/ru/en (~5–6 char/tok), and pull
code/math up to ~3.5–4 via single-digit + symbol/atom tokens + the bigger 128K merge budget.

Structural chars/tok targets (higher = better; from §1b baselines):

| pattern | v1 | **v2 target** |
|---------|----|---------------|
| diff hunk | 1.94 | **≥ 3.5** |
| md table | 2.30 | ≥ 3.5 |
| JSON nested / tool-args | 2.40 / 2.88 | **≥ 4.0** |
| URL / paths | 2.40 / 2.70 | ≥ 3.5 |
| code fence | 2.50 | ≥ 4.0 |
| tool-call XML | 3.25 | ≥ 4.5 |

## 8. Validation probe (must pass)

```
'12345'      → ['1','2','3','4','5']
'2024'       → ['2','0','2','4']
'3.14159'    → ['3','.','1','4','1','5','9']
'\frac{1}{2}'→ ≤4 tokens
'x^2'        → ['x','^','2']
'<|im_start|>' '<|im_end|>' '<|endoftext|>'  → 1 token each
'<fim_prefix>' …                              → 1 token each
'{"name": "f", "arguments":'                  → ≤6 tokens
'@@ -1,3 +1,4 @@'                              → ≤4 tokens (diff)
'| x | 1 |'                                    → ≤4 tokens (md table)
'```python\n'                                  → ≤2 tokens
'/src/main.py'                                 → ≤3 tokens (path)
'https://github.com/'                          → ≤2 tokens (URL)
'<|python_tag|>' / tool-call control           → 1 token each
'🇰🇿' / rare CJK                               → no <unk> (byte-fallback)
```

## 9. Build steps (when approved — NOT now)

1. Assemble balanced tokenizer corpus from `Til-corpus` configs (§4 shares) → `tok_train.txt`.
2. Define special/protected token lists (§2,§5,§6) in a config.
3. Train HF `tokenizers` byte-level BPE, **vocab 131_072 (128K)**, with Digits(individual)+byte_fallback,
   inject special+protected as added/initial-alphabet tokens (so they're never split).
4. Run §8 probes + per-domain fertility on held-out sample. Iterate shares if a gate fails.
5. Publish → `TilQazyna/Til-vocab-morphbpe-v2-128k` (or fold into `Til-corpus` `tokenizer.json`).
6. Hand to corpus/H100: re-tokenize `Til-corpus` → `tokenized/*` v2 → pretrain `Til-Mix-1b1-base-v2`.

## 10. Risks / decisions

- **Single-digit vs groups-of-3:** single-digit chosen (best arithmetic for small model). If
  number-heavy fertility is a problem, fallback = right-to-left groups ≤3.
- **Vocab 128K** (was considering 98.3K): 128K chosen per recipe — headroom for code/multilingual/
  agentic + specials without squeezing kk/ru. NOT 256K (embedding would dominate a 1–3B model).
  Embedding 128K×2048 tied ≈ 268M params (~25% of 1.08B) — the accepted ceiling for this size.
- **Protected-token over-reservation:** too many curated units waste vocab + may hurt rare-domain
  fertility. Cap JSON/agent+LaTeX at ~550 total; rely on corpus coverage for the rest.
- **Must be decided WITH exp061:** v2 tokenizer ⇒ v2 model from scratch ⇒ retokenize on H100.
  Align timelines (one retrain, not two).
