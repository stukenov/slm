#!/usr/bin/env python3
"""Test address normalization with small Qwen models on GPU."""

import time
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

TEST_ADDRESSES = [
    "021501, ОБЛАСТЬ АКМОЛИНСКАЯ, ГОРОД СТЕПНОГОРСК, МКР. 4, д. 1",
    "050000,Г.АЛМАТЫ,АЛМАЛИНСКИЙ РАЙОН,УЛ.ФУРМАНОВА,Д.103,КВ.25",
    "010000 г. Астана (Нур-Султан), р-н Есиль, ул. Кунаева, дом 12/1, оф. 405",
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

Правила нормализации:
1. Весь текст в нижнем регистре, кроме первой буквы собственных имён (названия городов, улиц, областей)
2. Стандартный порядок: индекс, область, город/район, улица/микрорайон, дом, квартира/офис
3. Стандартные сокращения: обл., г., р-н, ул., мкр., д., кв., оф., пр.
4. Убрать лишние пробелы, запятые
5. Если город — областной центр, область можно опустить если она очевидна
6. Старые названия привести к актуальным (Нур-Султан → Астана)
7. Формат: "индекс, область, город, улица/мкр., дом, кв./оф."

Верни ТОЛЬКО нормализованный адрес, без объяснений."""

USER_TEMPLATE = "Нормализуй адрес: {address}"

MODELS = [
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen3-0.6B",
]


def load_model(model_id, device="cuda:0"):
    print(f"\n{'='*60}")
    print(f"Loading {model_id}...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    dt = time.time() - t0
    mem = torch.cuda.memory_allocated(0) / 1024**3
    print(f"  Loaded in {dt:.1f}s, VRAM: {mem:.2f} GB")
    return model, tokenizer


def normalize_address(model, tokenizer, address, model_id):
    is_qwen3 = "qwen3" in model_id.lower() and "2.5" not in model_id.lower()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(address=address)},
    ]

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=is_qwen3,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    result = tokenizer.decode(new_tokens, skip_special_tokens=False)

    if is_qwen3 and "</think>" in result:
        result = result.split("</think>")[-1]

    result = result.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    return result


def main():
    results = {}
    for model_id in MODELS:
        model, tokenizer = load_model(model_id)
        results[model_id] = []

        print(f"\n--- Testing {model_id} ---")
        t_total = 0
        for i, addr in enumerate(TEST_ADDRESSES):
            t0 = time.time()
            normalized = normalize_address(model, tokenizer, addr, model_id)
            dt = time.time() - t0
            t_total += dt

            results[model_id].append({
                "input": addr,
                "output": normalized,
                "time_s": round(dt, 2),
            })
            print(f"  [{i+1:2d}] ({dt:.1f}s) {addr[:50]}...")
            print(f"       → {normalized[:80]}")

        avg_t = t_total / len(TEST_ADDRESSES)
        print(f"\n  Average: {avg_t:.2f}s per address")

        del model
        torch.cuda.empty_cache()

    out_path = "/root/address_norm_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {out_path}")

    print("\n\n" + "=" * 80)
    print("COMPARISON TABLE")
    print("=" * 80)
    for i, addr in enumerate(TEST_ADDRESSES[:5]):
        print(f"\nInput: {addr}")
        for model_id in MODELS:
            short = model_id.split("/")[1]
            out = results[model_id][i]["output"]
            t = results[model_id][i]["time_s"]
            print(f"  {short:30s} ({t:.1f}s): {out[:90]}")


if __name__ == "__main__":
    main()
