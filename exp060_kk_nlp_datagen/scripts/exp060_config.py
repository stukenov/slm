#!/usr/bin/env python3
"""exp060 Phase-0 config: task registry, schemas, seeds, kk prompts, judge, ablation grid.

Single source of truth for the multi-task Kazakh data-generation pipeline.
Generators (scripts/gen/*) and the judge (verify_judge.py) import from here.
"""

# ---------------- teachers & judges (generator != judge) ----------------
TEACHERS = {
    "q31": "google/gemma-4-31B-it",        # quality
    "e4b": "google/gemma-4-E4B-it",        # scale (4B active)
    "kaz": "issai/LLama-3.1-KazLLM-1.0-8B",# kk-native + MT
    "sea": "aisingapore/Qwen-SEA-LION-v4-32B-IT",
}
# judges must differ in FAMILY from the generator of a given sample
JUDGES = ["issai/LLama-3.1-KazLLM-1.0-8B", "aisingapore/Qwen-SEA-LION-v4-32B-IT"]
JUDGE_MIN_KAPPA = 0.6   # trust a judge only if judge<->human Cohen kappa >= this

# ---------------- ablation grid (probe 500/config, pick winner) ----------------
ABLATION = {
    "teacher":  ["q31", "e4b", "kaz"],
    "temp":     [0.3, 0.7, 1.0],
    "top_p":    [0.9, 0.95],
    "few_shot": [0, 3, 8],
    "instr_lang": ["kk", "ru"],
}
PROBE_N = 500

# ---------------- quality dimensions (judge scores 1-5 each) ----------------
DIMENSIONS = ["format", "language_kk", "faithfulness", "instruction",
              "correctness", "fluency", "diversity", "safety"]
ACCEPT = {"judge_median_min": 4, "dim_floor": 3}   # accept rule

# ---------------- extraction JSON schemas ----------------
SCHEMAS = {
    "ner": {"persons": [], "orgs": [], "locations": [], "dates": [],
            "phones": [], "iin_bin": [], "doc_ids": [], "money": [], "geo": []},
    "pii": {"iin": [], "phones": [], "cards": [], "addresses": [],
            "names": [], "emails": []},
    "doc_fields": {"parties": [], "obligations": [], "deadlines": [],
                   "amounts": [], "risks": [], "requisites": []},
}

# ---------------- task registry (16 families) ----------------
# method: grounded|schema|selfinstruct|evol|backtrans|rag|rulellm
TASKS = [
    {"id": "classify",  "fam": 1,  "method": "grounded",     "teacher": "e4b",
     "sources": ["AishaSailau/kazakh-news-overview", "kz-transformers/multidomain-kazakh-dataset"],
     "target": 20000, "repo": "TilQazyna/til-kk-classify-v1"},
    {"id": "morph",     "fam": 2,  "method": "rulellm",       "teacher": "kaz",
     "sources": ["kaznlp-tables", "til-gec-corpus"], "target": 25000,
     "repo": "TilQazyna/til-kk-morph-v1"},
    {"id": "ner",       "fam": 3,  "method": "schema",        "teacher": "q31",
     "sources": ["KazNERD", "kz-transformers/multidomain-kazakh-dataset"],
     "schema": "ner", "target": 20000, "repo": "TilQazyna/til-kk-ner-v1"},
    {"id": "qa",        "fam": 4,  "method": "grounded",      "teacher": "q31",
     "sources": ["kz-transformers/arena-offline-qa", "AishaSailau/kazakh-news-insights"],
     "target": 25000, "repo": "TilQazyna/til-kk-qa-v1"},
    {"id": "summ",      "fam": 5,  "method": "grounded",      "teacher": "e4b",
     "sources": ["AishaSailau/kazakh-news-summary"], "target": 20000,
     "repo": "TilQazyna/til-kk-summ-v1"},
    {"id": "gen",       "fam": 6,  "method": "selfinstruct",  "teacher": "q31",
     "sources": ["seeds"], "target": 20000, "repo": "TilQazyna/til-kk-gen-v1"},
    {"id": "mt",        "fam": 7,  "method": "backtrans",     "teacher": "kaz",
     "sources": ["kz-transformers/multidomain-kazakh-dataset"], "target": 25000,
     "repo": "TilQazyna/til-kk-mt-v1"},
    {"id": "normalize", "fam": 8,  "method": "rulellm",       "teacher": "e4b",
     "sources": ["corrupt-real"], "target": 15000, "repo": "TilQazyna/til-kk-normalize-v1"},
    {"id": "dialog",    "fam": 9,  "method": "selfinstruct",  "teacher": "q31",
     "sources": ["seeds-personas"], "target": 15000, "repo": "TilQazyna/til-kk-dialog-v1"},
    {"id": "docs",      "fam": 10, "method": "schema",        "teacher": "q31",
     "sources": ["synth-docs", "kz-transformers/law-mc-codex"], "schema": "doc_fields",
     "target": 12000, "repo": "TilQazyna/til-kk-docs-v1"},
    {"id": "legal",     "fam": 11, "method": "grounded",      "teacher": "q31",
     "sources": ["kz-transformers/law-mc-codex", "kz-transformers/kazakh-constitution-mc"],
     "target": 12000, "repo": "TilQazyna/til-kk-legal-v1"},
    {"id": "edu",       "fam": 12, "method": "grounded",      "teacher": "e4b",
     "sources": ["kz-transformers/kazakh-unified-national-testing-mc", "kz-transformers/kazakh-dastur-mc"],
     "target": 12000, "repo": "TilQazyna/til-kk-edu-v1"},
    {"id": "rag",       "fam": 13, "method": "rag",           "teacher": "q31",
     "sources": ["kz-transformers/multidomain-kazakh-dataset"], "target": 15000,
     "repo": "TilQazyna/til-kk-rag-v1"},
    {"id": "safety",    "fam": 14, "method": "schema",        "teacher": "q31",
     "sources": ["synth", "pii-templates"], "schema": "pii", "target": 12000,
     "repo": "TilQazyna/til-kk-safety-v1"},
    {"id": "kkspec",    "fam": 15, "method": "rulellm",       "teacher": "kaz",
     "sources": ["kaznlp-tables", "kz-transformers/multidomain-kazakh-dataset"],
     "target": 12000, "repo": "TilQazyna/til-kk-kkspec-v1"},
]

# ---------------- kk system prompts (per method) ----------------
SYS = {
"grounded": "Сен қазақ тілді NLP-маман. Берілген мәтінге сүйеніп, тапсырманы орында. "
            "Тек қазақ тілінде, нақты және мәтінге сай жауап бер.",
"schema":   "Сен ақпарат шығарушы. Мәтіннен сұралған мәндерді тауып, ТЕК жарамды JSON қайтар. "
            "Мәтінде жоқ мәнді ойлап таппа (бос тізім қалдыр).",
"selfinstruct": "Сен пайдалы қазақ тілді ассистент. Тақырып бойынша нақты тапсырма мен сапалы жауап жаз. "
                "Формат: ТАПСЫРМА: ...\nЖАУАП: ...",
"backtrans": "Сен кәсіби аудармашы. Терминологияны сақтап, табиғи аударма жаса (сөзбе-сөз емес).",
"rag":      "Тек берілген үзінділерге сүйеніп жауап бер. Дереккөзді сілте. "
            "Егер үзінділерде жауап жоқ болса — «Дереккөзде ақпарат жоқ» деп жаз.",
"rulellm":  "Сен қазақ тілінің морфология маманы. Сұралған талдауды дәл әрі қысқа орында.",
}

# ---------------- few-shot seeds (compact; expand in Phase 1) ----------------
SEEDS = {
"gen": ["Ресми іссапар туралы өтініш жаз.", "Жаңалық мәтінін қысқа стильде жаз.",
        "Мерекеге шақыру хатын жаз.", "Тауардың сипаттамасын жаз."],
"dialog": ["Қолданушы мемлекеттік қызмет туралы сұрайды — оператор рөлінде жауап бер.",
           "Толық емес сұранысты нақтылау сұрағын қой."],
"intent": ["сұрақ", "шағым", "қызмет сұрау", "ақпарат іздеу", "команда"],
}
