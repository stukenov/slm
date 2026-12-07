#!/usr/bin/env python3
"""Self-instruct native-Kazakh SFT data from a strong teacher (gemma-3-27b-it).

No translation, no eval-set contamination. Teacher emits {instruction, response}
pairs in Kazakh across diverse topics/task-types. vLLM batched offline gen.
Output: data/sft_kk/raw.jsonl  ({messages:[{user},{assistant}]}).
"""
import json, os, re, random
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

TEACHER = "google/gemma-3-27b-it"
OUT = "/data/slm/til_core_1b/data/sft_kk/raw.jsonl"
N_PER_TOPIC = 90   # ~ topics*N_PER_TOPIC pairs

TOPICS = [
    "Қазақстан тарихы", "қазақ әдебиеті", "ғылым және технология", "денсаулық және медицина",
    "білім беру", "табиғат және экология", "ас үй және тағам", "спорт", "өнер және музыка",
    "география", "математика", "физика", "химия", "биология", "информатика",
    "күнделікті өмір кеңестері", "қаржы сауаттылығы", "психология", "философия", "құқық",
    "ауыл шаруашылығы", "көлік және саяхат", "қазақ мәдениеті мен салт-дәстүрі", "тіл білімі",
    "экономика", "бизнес", "әлеуметтік мәселелер", "балалар тәрбиесі", "этика", "астрономия",
]
TASK_TYPES = [
    "нақты сұраққа жауап", "бір нәрсені түсіндіру", "тізім құрастыру", "мәтінді қысқаша мазмұндау",
    "кеңес беру", "салыстыру", "қадамдық нұсқаулық", "анықтама беру", "себеп-салдарды талдау",
]

SYS = ("Сен пайдалы қазақ тілді ассистентсің. Берілген тақырып пен тапсырма түріне сай "
       "БІР нақты пайдалы тапсырманы (нұсқауды) және оған толық, сапалы жауапты ТЕК қазақ тілінде жаз. "
       "Қатаң формат:\nТАПСЫРМА: <бір сөйлемдік нұсқау>\nЖАУАП: <толық жауап>")

def build_prompts(tok):
    rng = random.Random(42)
    prompts, metas = [], []
    for topic in TOPICS:
        for _ in range(N_PER_TOPIC):
            tt = rng.choice(TASK_TYPES)
            user = f"Тақырып: {topic}\nТапсырма түрі: {tt}\nОсы тақырып бойынша тапсырма мен жауап жаз."
            msg = [{"role": "user", "content": SYS + "\n\n" + user}]
            t = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            if t.startswith("<bos>"): t = t[5:]
            prompts.append(t); metas.append((topic, tt))
    return prompts, metas

def parse(txt):
    m = re.search(r"ТАПСЫРМА:\s*(.+?)\s*ЖАУАП:\s*(.+)", txt, re.S)
    if not m: return None
    ins, resp = m.group(1).strip(), m.group(2).strip()
    if len(ins) < 8 or len(resp) < 20: return None
    return ins, resp

def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TEACHER)
    prompts, metas = build_prompts(tok)
    print(f"self-instruct prompts={len(prompts)}", flush=True)
    llm = LLM(model=TEACHER, dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=0.92, tensor_parallel_size=1, enforce_eager=True)
    sp = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=700, seed=7)
    outs = llm.generate(prompts, sp, use_tqdm=True)
    n = 0
    with open(OUT, "w") as f:
        for o, (topic, tt) in zip(outs, metas):
            pr = parse(o.outputs[0].text)
            if not pr: continue
            ins, resp = pr
            rec = {"messages": [{"role": "user", "content": ins},
                                {"role": "assistant", "content": resp}],
                   "topic": topic, "task": tt}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1
    print(f"SFT_GEN_DONE pairs={n} -> {OUT}", flush=True)

if __name__ == "__main__":
    main()
