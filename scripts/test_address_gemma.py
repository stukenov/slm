#!/usr/bin/env python3
"""Test address normalization — Gemma only."""

import time
import json
import os
import sys
import urllib.request

sys.stdout.reconfigure(line_buffering=True)

OPENROUTER_KEY = os.environ.get("OPENROUTER_KEY", "")

TEST_ADDRESSES = [
    "100008, КАРАГАНДИНСКАЯ ОБЛ., Г.КАРАГАНДА, УЛ. БУХАР-ЖЫРАУ, 51, 3 ЭТАЖ",
    "160012 ЮКО г.Шымкент ул.Тауке хана д.4",
    "070000,ВКО,ГОРОД УСТЬ-КАМЕНОГОРСК,ПР.АБАЯ,Д.1/1",
    "110000, Костанайская обл, Костанай г, ул Баймагамбетова, д 186, кв 1",
    "150000, ОБЛАСТЬ СЕВЕРО-КАЗАХСТАНСКАЯ, ГОРОД ПЕТРОПАВЛОВСК, УЛ. КОНСТИТУЦИИ КАЗАХСТАНА, Д.38, ОФИС 301",
    "060011 Атырауская обл., г.Атырау, ул.Азаттык, д.92А, офис 209",
    "120000 МАНГИСТАУСКАЯ ОБЛАСТЬ г. АКТАУ 14 МИКРОРАЙОН ДОМ 55 КВАРТИРА 12",
    "040000, г. ТАРАЗ, Жамбылская обл., ул. Толе би, 48",
    "030000 АКТОБИНСКАЯ ОБЛ Г АКТОБЕ УЛ АЛТЫНСАРИНА Д 4А",
    "140000, ПАВЛОДАРСКАЯ ОБЛАСТЬ, Г. ПАВЛОДАР, УЛ. АКАДЕМИКА САТПАЕВА, 72/1, ОФИС 12",
    "090000 з.к.о, г.Уральск, пр. Достык-Дружба, дом №36",
    "020000, АКМОЛИНСКАЯ ОБЛАСТЬ, Г. КОКШЕТАУ, УЛ. АУЭЗОВА, ДОМ 120, КВ.5",
    "080000, ЖАМБЫЛСКАЯ ОБЛАСТЬ, КОРДАЙСКИЙ РАЙОН, С.КОРДАЙ, УЛ.ТОЛЕ БИ, Д.7",
    "130000, Актау, 3Б мкр., д.60, кв.38",
    "050060,АЛМАТЫ,БОСТАНДЫКСКИЙ Р-Н,МКР.ОРБИТА-2,Д.24,ОФИС 201",
    "010010, НУР-СУЛТАН, РАЙОН АЛМАТЫ, ПРОСПЕКТ ТАУЕЛСИЗДИК, 56, БЛОК А, КВ 78",
    "170021, ТУРКЕСТАНСКАЯ ОБЛАСТЬ, Г.ТУРКЕСТАН, УЛ.Ж.ТАРАЗИ, ДОМ 5",
]

SYSTEM_PROMPT = """Ты — помощник по нормализации адресов Республики Казахстан.

Правила:
1. Нижний регистр, кроме первой буквы собственных имён (города, улицы, области)
2. Порядок: индекс, область, город/район, улица/мкр., дом, кв./оф.
3. Сокращения: обл., г., р-н, ул., мкр., д., кв., оф., пр.
4. Убрать лишние пробелы, дублирующие запятые
5. Областной центр — область можно опустить
6. Старые названия → актуальные (Нур-Султан → Астана, ЮКО → Туркестанская обл.)
7. Формат: "индекс, область, город, улица/мкр., дом, кв./оф."

Примеры:

Вход: 021501, ОБЛАСТЬ АКМОЛИНСКАЯ, ГОРОД СТЕПНОГОРСК, МКР. 4, д. 1
Выход: 021501, Акмолинская обл., г. Степногорск, мкр. 4, д. 1

Вход: 050000,Г.АЛМАТЫ,АЛМАЛИНСКИЙ РАЙОН,УЛ.ФУРМАНОВА,Д.103,КВ.25
Выход: 050000, г. Алматы, Алмалинский р-н, ул. Фурманова, д. 103, кв. 25

Вход: 010000 г. Астана (Нур-Султан), р-н Есиль, ул. Кунаева, дом 12/1, оф. 405
Выход: 010000, г. Астана, Есильский р-н, ул. Кунаева, д. 12/1, оф. 405

Вход: 160000, ГОРОД ШЫМКЕНТ, АБАЙСКИЙ РАЙОН, ПРОСПЕКТ ТАУКЕ ХАНА, ДОМ 10, ОФИС 2
Выход: 160000, г. Шымкент, Абайский р-н, пр. Тауке хана, д. 10, оф. 2

Вход: 030000, АКТЮБИНСКАЯ ОБЛ., ГОРОД АКТОБЕ, УЛИЦА АБИЛКАЙЫР ХАНА, Д.68, КВ.14
Выход: 030000, Актюбинская обл., г. Актобе, ул. Абилкайыр хана, д. 68, кв. 14

Верни ТОЛЬКО нормализованный адрес одной строкой, без объяснений и комментариев."""

USER_TEMPLATE = "Нормализуй адрес: {address}"


def call_openrouter(address, model_id):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(address=address)},
    ]
    body = json.dumps({
        "model": model_id,
        "messages": messages,
        "max_tokens": 512,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {OPENROUTER_KEY}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode())
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    if "</think>" in content:
        content = content.split("</think>")[-1].strip()
    if not content.strip():
        content = "[empty response]"
    return content.strip()


def test_openrouter():
    models = [
        "google/gemma-3-4b-it",
        "google/gemma-4-26b-a4b-it:free",
        "google/gemma-4-31b-it:free",
    ]
    results = {}
    for model_id in models:
        print(f"\n{'='*60}")
        print(f"[OpenRouter] {model_id}")
        results[model_id] = []
        t_total = 0
        for i, addr in enumerate(TEST_ADDRESSES):
            t0 = time.time()
            try:
                out = call_openrouter(addr, model_id)
            except Exception as e:
                out = f"ERROR: {e}"
            dt = time.time() - t0
            t_total += dt
            results[model_id].append({"input": addr, "output": out, "time_s": round(dt, 2)})
            print(f"  [{i+1:2d}] ({dt:.1f}s) → {out[:110]}")
            time.sleep(0.2)
        avg = t_total / len(TEST_ADDRESSES)
        print(f"  Avg: {avg:.2f}s")
    return results


def test_local():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    model_id = "google/gemma-3-1b-it"
    print(f"\n{'='*60}")
    print(f"[Local] {model_id}")

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda:0",
    )
    model.eval()
    dt = time.time() - t0
    mem = torch.cuda.memory_allocated(0) / 1024**3
    print(f"  Loaded in {dt:.1f}s, VRAM: {mem:.2f} GB")

    results = []
    t_total = 0
    for i, addr in enumerate(TEST_ADDRESSES):
        messages = [
            {"role": "user", "content": SYSTEM_PROMPT + "\n\n" + USER_TEMPLATE.format(address=addr)},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        t0 = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=256,
                do_sample=False, temperature=None, top_p=None,
            )
        dt = time.time() - t0
        t_total += dt

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        result = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        results.append({"input": addr, "output": result, "time_s": round(dt, 2)})
        print(f"  [{i+1:2d}] ({dt:.1f}s) → {result[:110]}")

    avg = t_total / len(TEST_ADDRESSES)
    print(f"  Avg: {avg:.2f}s")

    del model
    torch.cuda.empty_cache()
    return {model_id: results}


def main():
    all_results = {}

    print("=" * 80)
    print("PHASE 1: OpenRouter Gemma models")
    print("=" * 80)
    if OPENROUTER_KEY:
        or_results = test_openrouter()
        all_results.update(or_results)
    else:
        print("No OPENROUTER_KEY")

    print("\n" + "=" * 80)
    print("PHASE 2: Local gemma-3-1b-it")
    print("=" * 80)
    local_results = test_local()
    all_results.update(local_results)

    out_path = "/root/address_gemma_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_path}")

    print("\n\n" + "=" * 80)
    print("COMPARISON")
    print("=" * 80)
    model_keys = list(all_results.keys())
    for i, addr in enumerate(TEST_ADDRESSES):
        print(f"\n[{i+1}] {addr}")
        for mk in model_keys:
            r = all_results[mk][i]
            short = mk.replace("google/", "")[:30]
            out = r["output"][:110].replace("\n", " ")
            print(f"    {short:32s} ({r['time_s']:5.1f}s) {out}")

    print("\n\nSPEED:")
    for mk in model_keys:
        times = [r["time_s"] for r in all_results[mk]]
        avg = sum(times) / len(times)
        short = mk.replace("google/", "")[:30]
        print(f"  {short:32s} avg={avg:.2f}s")

    print("\nDONE")


if __name__ == "__main__":
    main()
