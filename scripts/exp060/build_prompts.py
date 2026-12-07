#!/usr/bin/env python3
"""exp060 — build prompt sets per track → prompts.jsonl for gen_vllm.py.

Modes:
  cosmopedia : combinatorial KZ taxonomy × style × audience → educational/article prompts (kk)
  grounded   : seed real kk docs (exp053) → QA/summary/explain/dialogue prompts (low hallucination)
  mt         : seed en/ru docs → "translate to kk" prompts (volume lever)

  python3 build_prompts.py --mode cosmopedia --n 2000000 --out prompts_cosmo.jsonl
  python3 build_prompts.py --mode grounded --seeds /root/til/exp055_clean_kk_v1 --n 1500000 --out prompts_grounded.jsonl
  python3 build_prompts.py --mode mt --seeds /root/til/exp055_clean_mix/en --n 4000000 --out prompts_mt.jsonl
"""
import argparse, glob, gzip, json, itertools
from pathlib import Path

# --- KZ taxonomy seeds (extend freely; combinatorial → millions of prompts) ---
DOMAINS = [
    "математика", "физика", "химия", "биология", "география", "тарих (история Казахстана)",
    "әдебиет (казахская литература)", "тіл білімі (лингвистика)", "информатика және бағдарламалау",
    "экономика", "құқық", "медицина", "инженерия", "астрономия", "экология", "психология",
    "философия", "өнер", "музыка", "спорт", "ауыл шаруашылығы", "бизнес", "қаржы",
    "Қазақстан мәдениеті", "дәстүрлер мен әдет-ғұрып", "технология", "интернет", "киберқауіпсіздік",
]
SUBTOPICS = ["негіздері", "тарихы", "маңызды ұғымдары", "практикалық қолданылуы", "мысалдары",
             "Қазақстандағы дамуы", "болашағы", "жиі қойылатын сұрақтар", "терминдері", "әдістері"]
STYLES = ["оқулық тарауы", "лекция", "ғылыми-көпшілік мақала", "балаға арналған түсіндірме",
          "сұрақ-жауап (FAQ)", "энциклопедиялық мақала", "практикалық нұсқаулық", "эссе"]
AUDIENCE = ["мектеп оқушысы", "студент", "маман", "жалпы оқырман"]

GROUNDED_TASKS = [
    ("qa", "Берілген мәтін негізінде 3-5 сұрақ және толық жауап құрастыр (қазақша):\n\n{doc}"),
    ("summary", "Мына мәтіннің мазмұнын қазақша қысқаша баянда:\n\n{doc}"),
    ("explain", "Мына мәтіндегі негізгі идеяны қарапайым тілмен қазақша түсіндір:\n\n{doc}"),
    ("dialogue", "Мына тақырып бойынша екі адамның қазақша диалогын жаз:\n\n{doc}"),
    ("expand", "Мына мәтінді кеңейтіп, қосымша мысалдармен қазақша жаз:\n\n{doc}"),
]


def cosmopedia(n):
    combos = itertools.product(DOMAINS, SUBTOPICS, STYLES, AUDIENCE)
    for i, (d, s, st, au) in enumerate(itertools.islice(itertools.cycle(combos), n)):
        prompt = (f"{au} үшін «{d}: {s}» тақырыбында толық, нақты және қызықты {st} жаз. "
                  f"Тек қазақ тілінде, сапалы әдеби тілмен, кемінде 600 сөз.")
        yield {"id": f"cosmo_{i:08d}", "prompt": prompt,
               "meta": {"track": "cosmopedia", "domain": d, "style": st}}


def iter_docs(seeds, field_pref=("text_clean", "text")):
    for shard in sorted(glob.glob(seeds + "/**/*.jsonl.gz", recursive=True)):
        if "_state" in shard:
            continue
        try:
            with gzip.open(shard, "rt", encoding="utf-8") as r:
                for line in r:
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    for f in field_pref:
                        if isinstance(d.get(f), str) and len(d[f]) > 200:
                            yield d[f]
                            break
        except Exception:
            continue


def grounded(seeds, n):
    it = iter_docs(seeds)
    i = 0
    for doc in it:
        task, tmpl = GROUNDED_TASKS[i % len(GROUNDED_TASKS)]
        yield {"id": f"grnd_{i:08d}", "prompt": tmpl.format(doc=doc[:4000]),
               "meta": {"track": "grounded", "task": task}}
        i += 1
        if i >= n:
            return


def mt(seeds, n):
    it = iter_docs(seeds, field_pref=("text_clean", "text"))
    i = 0
    for doc in it:
        yield {"id": f"mt_{i:08d}",
               "prompt": f"Мына мәтінді қазақ тіліне сапалы аудар (тек аударманы бер):\n\n{doc[:4000]}",
               "meta": {"track": "mt_translate"}}
        i += 1
        if i >= n:
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["cosmopedia", "grounded", "mt"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--seeds", default=None, help="dir of jsonl.gz (grounded/mt)")
    a = ap.parse_args()

    if a.mode == "cosmopedia":
        gen = cosmopedia(a.n)
    elif a.mode == "grounded":
        gen = grounded(a.seeds, a.n)
    else:
        gen = mt(a.seeds, a.n)

    n = 0
    with open(a.out, "w", encoding="utf-8") as w:
        for obj in gen:
            w.write(json.dumps(obj, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n:,} prompts → {a.out}")


if __name__ == "__main__":
    main()
