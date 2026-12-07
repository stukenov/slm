#!/usr/bin/env python3
"""Discover fresh open multilingual instruct LLMs (<=200B) from HF Hub.

Scours: trending text-generation, per-org recent (createdAt), and search
slices. Uses safetensors param counts for exact size. Filters to instruct/chat
models <=200B, created within ~2 years. Writes registry.json (id, params_b),
merged with a curated seed list. Run on the server (HF token + egress).
"""
import os, json, re, urllib.request, urllib.parse, time

H = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
def api(path, params):
    url = "https://huggingface.co/api/" + path + "?" + urllib.parse.urlencode(params, doseq=True)
    for _ in range(3):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=40).read())
        except Exception as e:
            time.sleep(1); last = e
    print("  api err", str(last)[:60]); return []

ORGS = ["Qwen","meta-llama","mistralai","google","microsoft","CohereForAI","CohereLabs",
        "01-ai","THUDM","zai-org","internlm","deepseek-ai","HuggingFaceTB","allenai",
        "nvidia","ibm-granite","utter-project","BSC-LT","bigscience","inceptionai","issai",
        "tiiuae","upstage","sarvamai","openGPT-X","occiglot","LumiOpen",
        "arcee-ai","NousResearch","MiniMaxAI","moonshotai","LGAI-EXAONE","kakaobrain",
        "elyza","tokyotech-llm","kz-transformers","SeaLLMs","sail","aisingapore","MBZUAI",
        "baichuan-inc","Skywork","OpenGVLab","Salesforce","HPLT","ai-forever","speakleash",
        "ContactDoctor","sambanovasystems","Unbabel","facebook","bigcode","stabilityai",
        "google-bert","openchat","teknium"," partai","silma-ai","FreedomIntelligence"]
ORGS = [o.strip() for o in ORGS]
ORGSET = set(ORGS)

INSTRUCT = re.compile(r"(instruct|-it\b|-it$|chat|-sft|-rl|reasoning|thinking|expanse|sherkala|command|aya|exaone|granite-3|granite-4)", re.I)
BAD = re.compile(r"(gguf|gptq|awq|-int4|-int8|-fp8|-w8|-w4|bnb|mlx|onnx|tflite|exl2|quant|base$|-pt$|-pt-|-base|"
                 r"embedding|reranker|guard|vision|vlm|-vl-|audio|tts|asr|whisper|sd-|diffus|vae|tokenizer|"
                 r"-draft|longspec|sft-only|pre-dpo|curriculum|exaonepath|-path|deepscale|-rm$|reward|"
                 r"distill-draft|speculat|-moe-draft|smolvlm|-ocr|coder-|math-|-rl-zero|preview-draft|assistant)", re.I)

def params_b(m):
    st = (m.get("safetensors") or {})
    tot = st.get("total") or sum((st.get("parameters") or {}).values()) if st else 0
    if tot: return tot / 1e9
    # fall back: parse from id
    s = m["id"]
    mo = re.findall(r"(\d+)x(\d+(?:\.\d+)?)[bB]", s)  # 8x22B
    if mo: return float(mo[0][0]) * float(mo[0][1])
    mo = re.findall(r"(\d+(?:\.\d+)?)\s*[bB]\b", s)
    if mo: return max(float(x) for x in mo)
    return 0

def keep(m):
    i = m["id"]
    if i.split("/")[0] not in ORGSET: return False         # reputable orgs only -> no junk
    if BAD.search(i): return False
    if not INSTRUCT.search(i): return False
    tags = m.get("tags") or []
    if any("adapter" in str(t).lower() or "lora" in str(t).lower() or "peft" in str(t).lower() for t in tags):
        return False
    st = m.get("safetensors") or {}
    has_st = bool(st.get("total") or st.get("parameters"))
    pb = params_b(m)
    if not has_st and pb < 0.3: return False               # unknown size, skip
    if has_st and pb < 0.05: return False                  # adapter-sized -> skip
    if pb <= 0 or pb > 200: return False
    ca = m.get("createdAt", "") or ""
    if ca and ca < "2024-01-01": return False
    return True

def main():
    found = {}
    slices = []
    slices.append(("models", {"sort":"trendingScore","direction":-1,"limit":200,"filter":"text-generation",
                              "expand[]":["safetensors","createdAt","pipeline_tag","downloads"]}))
    slices.append(("models", {"search":"instruct","sort":"createdAt","direction":-1,"limit":200,
                              "expand[]":["safetensors","createdAt","pipeline_tag"]}))
    slices.append(("models", {"search":"multilingual","sort":"createdAt","direction":-1,"limit":150,
                              "expand[]":["safetensors","createdAt","pipeline_tag"]}))
    for org in ORGS:
        slices.append(("models", {"author":org,"sort":"createdAt","direction":-1,"limit":60,
                                  "expand[]":["safetensors","createdAt","pipeline_tag"]}))
    for path, params in slices:
        r = api(path, params)
        for m in (r if isinstance(r, list) else []):
            if m["id"] in found: continue
            if keep(m):
                found[m["id"]] = round(params_b(m), 1)
    # merge curated seed (in case API missed)
    SEED = {"Qwen/Qwen2.5-7B-Instruct":7,"meta-llama/Llama-3.1-8B-Instruct":8,
            "inceptionai/Llama-3.1-Sherkala-8B-Chat":8,"issai/LLama-3.1-KazLLM-1.0-8B":8,
            "CohereForAI/aya-expanse-8b":8,"google/gemma-3-27b-it":27}
    for k,v in SEED.items(): found.setdefault(k, v)
    reg = sorted([{"id":k,"params_b":v} for k,v in found.items()], key=lambda x:x["params_b"])
    json.dump(reg, open("registry.json","w"), indent=1)
    print(f"DISCOVERED {len(reg)} models <=200B")
    from collections import Counter
    print("size buckets:", dict(Counter("<=4B" if r["params_b"]<=4 else "<=14B" if r["params_b"]<=14 else
          "<=40B" if r["params_b"]<=40 else "<=90B" if r["params_b"]<=90 else "<=200B" for r in reg)))
    print("sample fresh:", [r["id"] for r in reg[:30]])

if __name__ == "__main__":
    main()
