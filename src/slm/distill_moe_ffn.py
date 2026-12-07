"""exp044: Layer-wise FFN distillation from GPT-OSS-20B MoE.

All prior merge approaches failed because FFN expert specialization is lost.
LoRA cant target GptOssExperts (3D tensors, not nn.Linear).

Solution: directly optimize the merged models FFN parameters via gradient descent
to minimize layer-wise MLP output reconstruction error vs the full MoE.

For each layer, unfreeze gate_up_proj and down_proj, then minimize
||MLP_merged(x) - MLP_moe(x)||^2 on calibration data.

Usage:
    python -m slm.distill_moe_ffn \
        --teacher /path/to/gpt-oss-20b \
        --student /path/to/exp040_dense \
        --output-dir ./outputs/exp044_ffn_distill
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

log = logging.getLogger("distill_moe_ffn")

CALIBRATION_TEXTS = [
    "The theory of relativity was developed by Albert Einstein in the early 20th century. It fundamentally changed our understanding of space, time, and gravity. The special theory of relativity introduced the famous equation E equals mc squared, showing the equivalence of mass and energy. The general theory described gravity as a curvature of spacetime.",
    "Machine learning enables computers to learn from data without being explicitly programmed. Supervised learning uses labeled data for predictions. Deep learning uses neural networks with many layers. Transformers revolutionized natural language processing with attention mechanisms.",
    "Climate change poses major challenges for humanity. Global temperatures have risen by about 1.1 degrees since pre-industrial times. Fossil fuel burning is the primary cause. Sea level rise threatens coastal communities. Renewable energy transition is essential.",
    "The human genome project mapped all genes in human DNA by 2003, identifying about 20,500 genes and 3 billion base pairs. This enabled personalized medicine and gene therapy. CRISPR technology allows precise DNA editing.",
    "Quantum computing uses qubits in superposition rather than classical bits. Entanglement enables correlated qubit states. These properties allow exponentially faster solutions for certain problems like cryptography and optimization.",
    "The Renaissance began in 14th century Italy as a cultural rebirth. Interest in classical Greek and Roman culture revived. Artists like Leonardo da Vinci and Michelangelo created iconic masterpieces. The printing press spread knowledge rapidly.",
    "Blockchain provides decentralized transaction recording without central authority. Cryptographic hashing creates immutable chains. Smart contracts enable automated programmable agreements. Applications extend beyond cryptocurrency to supply chains.",
    "Neural networks model computation like biological brains with interconnected nodes in layers. Backpropagation adjusts connection weights during training. Modern architectures include convolutional networks for vision and transformers for language.",
    "The Industrial Revolution transformed Britain from agricultural to industrial economy in the late 18th century. Steam power mechanized textile production. Railways connected cities. Working conditions drove labor reform movements.",
    "Modern medicine advances include antibiotics for bacterial infections, vaccines that eradicated smallpox, gene therapy for genetic disorders, and immunotherapy for cancer. Artificial intelligence aids diagnostics and drug discovery.",
    "Qazaqstan Ortalyq Aziyadaghy eng ulken memleket, aumaqy 2,7 million sharshy kilometr. Tabighaty aluan turli: Kaspiy tengizi, Altay taulary, Tyan-Shan zhotasy. Astana 1997 zhyldan beri elorda. Munay, gaz, uran qorlary mol.",
    "Abay Qunanbayuly qazaq khalqynyng uly aqyny, oyshyly. 1845 zhyly Semeyge tuyldy. Qazaq adebiyetining irgetasyn qalady. Qara sozderi filosofiyalyq oilar. Orys zhane eyropa madeniyetin qazaq dalasyna alyp keldi.",
    "Zhasandy intellekt barlyq salalarda qoldanyluda. Mashinalyq oqytu derekterden zandylyqtar tabady. Teren oqytu neyronddyq zhelilerdi qoldanady. Kompyuterlik koru suretterdi tanidy. Tabighi tildi ondey matinder audaryady.",
    "Qazaq tili turki tilderdeng biri, 18 millionnan astam adam soyleydi. Grammatikasy agglyutinativti. Alfavit birneshe ret ozgerdi: arab, latyn, kirillitsa. 2017 zhyly latyn grafkasyna koshu sheshimi qabylany.",
    "Bayqongyr garysh aylagy alemdegi eng iri. 1957 zhyly alghashqy serigi ushyryldy. 1961 zhyly Gagarin garyshqa ushty. Qazir khalyqaralyq garysh stantsiyasyna kemeler ushyrylady.",
    "Almaty Qazaqstannyng madeni zhane ekonomikalyq ortalygy. Ile Alatauy taulary qorshaidy. Kopttegen universitetler, murazhaiylar, teatrlar bar. 1929-1997 zhyldar aralygynda elorda boldy.",
    "Qazaqstan ekonomikasy Ortalyq Aziyada eng iri. Munay, gaz, uran qorlary mol. Tengiz, Qashaghan, Qarashyghanyq ken oryndary negizi. Ekonomikany artaraptyandyru zhurgizilude.",
    "Kazahstan krupneyshaya strana Tsentralnoy Azii s bogatoy istoriey. Kochevye plemena zhili tysyacheletiyami. Shelkovyy put prohodil cherez stepi. Nezavisimost obretena v 1991 godu.",
    "Iskusstvennyy intellekt razvivaetsya bystro. Glubokoe obuchenie sozdaet modeli raspoznavaniya. Bolshie yazykovye modeli ponimayut tekst. Primenenie v meditsine i promyshlennosti rasshiryaetsya.",
    "Kosmicheskaya programma SSSR dostigla vydayushchihsya rezultatov. Pervyy sputnik 1957. Gagarin v kosmose 1961. Tereshkova 1963. Leonov v otkrytom kosmose 1965. Stantsiya Mir kak prototip MKS.",
    "Russkaya literatura XIX veka velichayshaya v mire. Pushkin sozdal sovremennyy literaturnyy yazyk. Dostoevskiy issledoval psihologiyu. Tolstoy napisal Voynu i mir. Chehov sozdal novuyu dramaturgsiyu.",
    "Matematika fundamentalnaya nauka. Lineynaya algebra opisyvaet sistemy uravneniy. Analiz izuchaet predely i integraly. Veroyatnost i statistika dlya sluchaynyh protsessov. Diskretnaya matematika dlya informatiki.",
    "Ekologiya vse aktualnee. Zagryaznenie ugrozhaet zdorovyu i bioraznobraziyu. Klimat menyaetsya, ledniki tayut, uroven okeana rastet. Vozobnovlyaemaya energiya klyuchevoe reshenie.",
    "Istoriya Rossii bolee tysyachi let. Drevnerusskoe gosudarstvo v IX veke. Mongolskoe nashestvie XIII veka. Moskovskoe knyazhestvo obedinilo zemli. Petr I sozdal imperiyu. Revolyutsiya 1917.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)",
    "class LinkedList:\n    def __init__(self):\n        self.head = None\n    def append(self, v):\n        if not self.head:\n            self.head = Node(v)\n            return\n        curr = self.head\n        while curr.next:\n            curr = curr.next\n        curr.next = Node(v)",
    "import torch\nimport torch.nn as nn\n\nclass MLP(nn.Module):\n    def __init__(self, d_in, d_h, d_out):\n        super().__init__()\n        self.fc1 = nn.Linear(d_in, d_h)\n        self.fc2 = nn.Linear(d_h, d_out)\n        self.act = nn.GELU()\n    def forward(self, x):\n        return self.fc2(self.act(self.fc1(x)))",
    "SELECT u.name, COUNT(o.id) as orders, SUM(o.amount) as total\nFROM users u\nJOIN orders o ON u.id = o.user_id\nWHERE o.created_at >= '2024-01-01'\nGROUP BY u.id\nHAVING COUNT(o.id) > 5\nORDER BY total DESC;",
    "func fibonacci(n int) int {\n    if n <= 1 {\n        return n\n    }\n    a, b := 0, 1\n    for i := 2; i <= n; i++ {\n        a, b = b, a+b\n    }\n    return b\n}",
    "async function fetchJSON(url) {\n    const res = await fetch(url);\n    if (!res.ok) throw new Error(res.statusText);\n    return res.json();\n}\nclass Cache {\n    constructor() { this.data = new Map(); }\n    async get(key, fn) {\n        if (!this.data.has(key)) this.data.set(key, await fn());\n        return this.data.get(key);\n    }\n}",
]


def collect_mlp_io(model, tokenizer, texts, max_length=256):
    num_layers = model.config.num_hidden_layers
    layer_data = {i: {"inputs": [], "outputs": []} for i in range(num_layers)}
    hooks = []

    def make_hook(idx):
        def hook_fn(module, args, output):
            inp = args[0] if isinstance(args, tuple) else args
            out = output[0] if isinstance(output, tuple) else output
            if isinstance(inp, torch.Tensor):
                layer_data[idx]["inputs"].append(inp.detach().cpu())
            if isinstance(out, torch.Tensor):
                layer_data[idx]["outputs"].append(out.detach().cpu())
        return hook_fn

    for i in range(num_layers):
        h = model.model.layers[i].mlp.register_forward_hook(make_hook(i))
        hooks.append(h)

    model.eval()
    device = next(model.parameters()).device
    total_tokens = 0

    with torch.no_grad():
        for j, text in enumerate(texts):
            enc = tokenizer(text, return_tensors="pt", truncation=True,
                            max_length=max_length).to(device)
            total_tokens += enc.input_ids.shape[1]
            model(**enc)
            if (j + 1) % 10 == 0:
                log.info("  %d/%d texts (%d tokens)", j + 1, len(texts), total_tokens)

    for h in hooks:
        h.remove()

    log.info("Total: %d texts, %d tokens", len(texts), total_tokens)

    for i in range(num_layers):
        layer_data[i]["inputs"] = torch.cat(layer_data[i]["inputs"], dim=1).squeeze(0)
        layer_data[i]["outputs"] = torch.cat(layer_data[i]["outputs"], dim=1).squeeze(0)

    return layer_data


def optimize_ffn_layer(student_mlp, target_inputs, target_outputs,
                       lr=1e-3, steps=500, device="cuda:1"):
    X = target_inputs.to(device).to(torch.bfloat16)
    Y = target_outputs.to(device).to(torch.bfloat16)

    params = []
    for name, p in student_mlp.named_parameters():
        if "gate_up_proj" in name or "down_proj" in name:
            p.requires_grad = True
            params.append(p)
            log.info("    Optimizing: %s %s", name, list(p.shape))

    if not params:
        log.warning("    No FFN parameters found!")
        return float("inf")

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    best_loss = float("inf")
    for step in range(steps):
        optimizer.zero_grad()

        student_out = student_mlp(X.unsqueeze(0) if X.dim() == 2 else X)
        if isinstance(student_out, tuple):
            student_out = student_out[0]
        student_out = student_out.squeeze(0) if student_out.dim() == 3 else student_out

        loss = F.mse_loss(student_out.float(), Y.float())
        loss.backward()

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()

        if loss.item() < best_loss:
            best_loss = loss.item()

        if (step + 1) % 100 == 0 or step == 0:
            log.info("    Step %d/%d: MSE=%.6f (best=%.6f)",
                     step + 1, steps, loss.item(), best_loss)

    for p in params:
        p.requires_grad = False

    return best_loss


def test_generation(model_dir):
    log.info("=== GENERATION TEST ===")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)

    prompts = [
        ("EN", "The capital of Kazakhstan is"),
        ("EN", "Machine learning is a branch of"),
        ("KZ", "Qazaqstan Ortalyq Aziyadaghy eng ulken memleket."),
        ("KZ", "Zhasandy intellekt bolashagy"),
        ("RU", "Kazahstan yavlyaetsya krupneishey stranoy"),
        ("RU", "Iskusstvennyy intellekt"),
        ("CODE", "def fibonacci(n):\n"),
        ("CODE", "class DataProcessor:\n    def __init__(self"),
    ]

    for lang, prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        log.info("[%s] %s", lang, text.strip())
        log.info("-" * 40)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Layer-wise FFN distillation")
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--push-to-hub", default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s [%(levelname)s] %(message)s")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    teacher_path = Path(args.teacher)
    student_path = Path(args.student)

    tokenizer = AutoTokenizer.from_pretrained(
        str(teacher_path), trust_remote_code=True, local_files_only=args.local)

    log.info("=== Phase 1: Collecting MLP I/O from teacher MoE ===")
    teacher = AutoModelForCausalLM.from_pretrained(
        str(teacher_path), device_map={"": "cuda:0"},
        trust_remote_code=True, local_files_only=args.local)
    teacher.requires_grad_(False)
    log.info("Teacher loaded on cuda:0")

    mlp_data = collect_mlp_io(teacher, tokenizer, CALIBRATION_TEXTS,
                              max_length=args.max_length)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    log.info("Teacher unloaded")

    log.info("=== Phase 2: Layer-wise FFN optimization ===")
    student = AutoModelForCausalLM.from_pretrained(
        str(student_path), dtype=torch.bfloat16,
        device_map={"": "cuda:1"},
        trust_remote_code=True, local_files_only=args.local)
    student.requires_grad_(False)
    log.info("Student loaded on cuda:1")

    num_layers = student.config.num_hidden_layers
    layer_losses = {}

    for layer_idx in range(num_layers):
        log.info("=== Layer %d/%d ===", layer_idx, num_layers - 1)
        X = mlp_data[layer_idx]["inputs"].float()
        Y = mlp_data[layer_idx]["outputs"].float()
        log.info("  Target: X %s -> Y %s", list(X.shape), list(Y.shape))

        mlp = student.model.layers[layer_idx].mlp
        best = optimize_ffn_layer(mlp, X, Y, lr=args.lr, steps=args.steps,
                                  device="cuda:1")
        layer_losses[layer_idx] = best
        log.info("  Layer %d best MSE: %.6f", layer_idx, best)

        del X, Y
        gc.collect()
        torch.cuda.empty_cache()

    log.info("=== Saving model ===")
    student.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    stats = {str(k): v for k, v in layer_losses.items()}
    with open(args.output_dir / "ffn_distill_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    total = sum(p.numel() for p in student.parameters())
    log.info("Saved: %.2fB params", total / 1e9)

    del student
    gc.collect()
    torch.cuda.empty_cache()

    if args.test:
        test_generation(args.output_dir)

    if args.push_to_hub:
        log.info("Pushing to %s ...", args.push_to_hub)
        api = HfApi()
        api.create_repo(args.push_to_hub, exist_ok=True, private=True)
        api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.push_to_hub,
            commit_message="exp044: Layer-wise FFN distillation from MoE",
        )
        log.info("Published: https://huggingface.co/%s", args.push_to_hub)

    log.info("=== Summary ===")
    for i in sorted(layer_losses):
        log.info("  Layer %2d: MSE=%.6f", i, layer_losses[i])
    avg = sum(layer_losses.values()) / len(layer_losses)
    log.info("  Avg MSE: %.6f", avg)


if __name__ == "__main__":
    main()
