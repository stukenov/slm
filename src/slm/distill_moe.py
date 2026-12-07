"""exp043: Knowledge distillation from GPT-OSS-20B MoE to dense merge.

Load the full MoE (teacher) and uniform-merged dense model (student),
then train the student with LoRA to match the teacher's output distribution.

Loss = alpha * KL(teacher_logits, student_logits) + (1-alpha) * CE(student, labels)

Both models fit on 2xA10:
  - Teacher (MoE, MXFP4): ~16GB on GPU 0
  - Student (dense, bf16): ~5GB on GPU 1
  - LoRA adapters + optimizer: ~2GB

Usage:
    python -m slm.distill_moe \
        --teacher /path/to/gpt-oss-20b \
        --student /path/to/exp040_dense \
        --output-dir ./outputs/exp043_distill \
        --push-to-hub stukenov/sozkz-core-gptoss-2b-mul-dense-ft-v1
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

log = logging.getLogger("distill_moe")

DISTILL_TEXTS = [
    # English -- diverse topics
    "The theory of relativity was developed by Albert Einstein in the early 20th century. It fundamentally changed our understanding of space, time, and gravity. The special theory of relativity, published in 1905, introduced the famous equation E=mc2, showing the equivalence of mass and energy. The general theory of relativity, published in 1915, described gravity not as a force but as a curvature of spacetime caused by mass and energy. These theories have been confirmed by numerous experiments, including the observation of gravitational waves by LIGO in 2015.",
    "Machine learning is a subset of artificial intelligence that enables computers to learn from data without being explicitly programmed. Supervised learning uses labeled training data to make predictions, while unsupervised learning finds hidden patterns in unlabeled data. Deep learning, a subfield of machine learning, uses neural networks with many layers to model complex patterns. Convolutional neural networks excel at image recognition, while transformers are powerful for natural language processing tasks including translation and text generation.",
    "Climate change poses one of the greatest challenges facing humanity in the 21st century. Global temperatures have risen by approximately 1.1 degrees Celsius since the pre-industrial era, primarily due to the burning of fossil fuels. The Intergovernmental Panel on Climate Change warns that limiting warming to 1.5 degrees requires cutting greenhouse gas emissions by 45 percent by 2030. Rising sea levels threaten coastal communities worldwide.",
    "The human genome project was an international scientific research project that successfully mapped all genes in human DNA by 2003. The project identified approximately 20,500 human genes and determined the sequence of 3 billion base pairs that make up human DNA. This achievement has had profound implications for medicine and genetic research.",
    "Quantum computing represents a paradigm shift in computational power. Unlike classical computers that use bits representing 0 or 1, quantum computers use qubits that can exist in superposition of both states simultaneously. Quantum entanglement allows qubits to be correlated in ways impossible for classical bits. These properties enable quantum computers to solve certain problems exponentially faster.",
    "The Renaissance was a period of cultural rebirth that began in Italy during the 14th century and spread across Europe. It was characterized by a renewed interest in classical Greek and Roman culture, art, philosophy, and science. Great artists like Leonardo da Vinci, Michelangelo, and Raphael created masterpieces that continue to inspire generations of artists and scholars worldwide.",
    "Blockchain technology provides a decentralized and transparent way to record transactions without the need for a central authority. Each block contains a cryptographic hash of the previous block, creating an immutable chain of records. Smart contracts on platforms like Ethereum enable programmable agreements that execute automatically when conditions are met.",
    "The Industrial Revolution began in Britain in the late 18th century and transformed agricultural economies into industrial ones. Steam power, mechanized textile production, and iron manufacturing drove unprecedented economic growth. The development of railways connected cities and enabled mass transportation of goods. Working conditions in early factories were harsh, leading to labor movements and workplace reforms.",
    "The Solar System consists of the Sun and the celestial objects gravitationally bound to it. Eight planets orbit the Sun: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune. The asteroid belt lies between Mars and Jupiter, while the Kuiper Belt extends beyond Neptune. Recent discoveries include thousands of exoplanets orbiting other stars in our galaxy.",
    "Modern medicine has made remarkable advances in treating diseases that were once fatal. Antibiotics revolutionized the treatment of bacterial infections. Vaccines have eradicated smallpox and nearly eliminated polio. Gene therapy offers hope for genetic disorders, while immunotherapy has transformed cancer treatment. Artificial intelligence is increasingly used in diagnostics and drug discovery.",
    # Kazakh -- diverse topics
    "Qazaqstan -- Ortalyq Aziyadaghy eng ulken memleket, onyng aumaqy 2,7 million sharshy kilometrdi quraydy. Bul alemdegi toghyznshy iri el bolyp tabilady. Qazaqstannyng tabighaty ote aluan turli: batysinda Kaspiy tengizining zhagalayy, shyghysinda Altay taularynyng shyndary, ontustuginde Tyan-Shan tau zhotalary ornalasqan. Elding astanasy -- Astana qalasy 1997 zhyly elordagha aynaldy. Qazaqstan bay tabighi resurstarqa iye.",
    "Abay Qunanbayuly -- qazaq khalqynyng uly aqyny, oyshyly zhane qogham qayratqeri. Ol 1845 zhyly Semey oblysinda duniyege kelgen. Abaydyng shygarmashylygy qazaq adebiyetining irgetasyn qalady. Onyng qara sozderi -- filosofiyalyq oylar men khalyqty bilimge, ghylymga shaqyru. Abay orys zhane eyropa madeniyetin qazaq dalasyna alyp keldi.",
    "Zhasandy intellekt tekhnologiyalary qazirgi zamanda barlyq salalarda keninnen qoldanylyda. Mashinalyq oqyty derekterden zandylyqtardy anyqtaufa mumkindik beredi. Teren oqytu neyronddyq zhelilerdi paydlanyp, kurdeli tapsyrmalardy sheshedi. Kompyuterlik koru suretterdi tany men taldauda qoldanylady. Tabighi tildi ondey matinderdi avtomatty turde audaru zhane generatsiyalau ushin qoldanylady.",
    "Qazaq tili -- turki tilder tobyna zhatatyn til, ony 18 millionnan astam adam soyleidi. Qazaq tilining grammatikasy agglyutinativti tipke zhatady, yaghni sozder zhurnaqtar arqyly zhasalady. Qazaq alfaviti birneshe ret ozgerdi: arab zhazysynan latyn zhazyyna, odan kirillitsagha koshti. 2017 zhyly Qazaqstan latyn grafikasyna koshu turaly sheshim qabylday.",
    "Bayqongyr garysh aylagy Qyzylorda oblysinda ornalasqan, ol alemdegi eng iri zhane eng birinshi garysh aylagy. 1957 zhyly osy zherden alghashqy zhasandy zher serigi ushyryldy. 1961 zhyly Yuriy Gagarin dal osy garysh aylagynandan garyshqa alghash ret ushty.",
    "Almaty -- Qazaqstannyng ontustik-shyghysinda ornalasqan iri qala. Bul elding madeni, ekonomikalyq zhane bilim beru ortalygy. Almatydy Ile Alatauy taularynyng keremet korinisi qorshaghan. Qalada kopttegen universitetler, murazhaiylar, teatrlar zhane sayabaqtar bar.",
    "Qazaqstannyng ekonomikasy Ortalyq Aziya aimaqgynda eng iri bolyp tabilady. El munay, gaz, uran zhane basqa paydaly qazbalar qory zhagynnan alemdegi aldyinghy oryndardy. Kaspiy tengizi zhagalaundaghy Tengiz, Qashaghan zhane Qarashyghanyq ken oryndardy elding munay ondirisinig negizi.",
    # Russian -- diverse topics
    "Kazahstan yavlyaetsya krupneishey stranoy Centralnoy Azii s bogatoy istoriey i kulturoy, uhodyashchey kornyami v glubokuyu drevnost. Territoriya sovremennogo Kazahstana byla domom dlya kochevyh plemen na protyazhenii tysyacheletiy. Velikiy Shelkovyy put prohodil cherez kazahskie stepi, soedinyaya Vostok i Zapad. V 1991 godu Kazahstan obrel nezavisimost.",
    "Iskusstvennyy intellekt stremitelno razvivaetsya i nahodit primenenie vo mnogih otraslyah sovremennoy zhizni. Glubokoe obuchenie pozvolilo sozdat modeli, sposobnye raspoznavat izobrazheniya, perevodit teksty i generirovat kod. Bolshie yazykovye modeli demonstriruyut vpechatlyayushchie sposobnosti v ponimanii i generacii teksta.",
    "Kosmicheskaya programma Sovetskogo Soyuza dostigla vydayushchihsya rezultatov v osvoenii kosmosa. 4 oktyabrya 1957 goda byl zapushchen pervyy iskusstvennyy sputnik Zemli. 12 aprelya 1961 goda Yuriy Gagarin sovershil pervyy v istorii polet cheloveka v kosmos.",
    "Russkaya literatura XIX veka schitaetsya odnoy iz velichayshih v mirovoy kulture. Aleksandr Pushkin sozdal sovremennyy russkiy literaturnyy yazyk. Fedor Dostoevskiy v svoih romanah issledoval glubiny chelovecheskoy psihologii. Lev Tolstoy sozdal masshtabnye polotna russkoy zhizni.",
    "Matematika yavlyaetsya fundamentalnoy naukoy, lezhashchey v osnove vseh tochnyh nauk i tehnologiy. Lineynaya algebra opisyvaet sistemy lineynyh uravneniy i prostranstva vektorov. Matematicheskiy analiz izuchaet predely, proizvodnye i integraly.",
    "Ekologiya i ohrana okruzhayushchey sredy stanovyatsya vsyo bolee aktualnymi problemami sovremennosti. Zagryaznenie vozduha, vody i pochvy ugrozhaet zdorovyu lyudey i bioraznoobraziyu planety. Izmenenie klimata privodit k tayaniyu lednikov i povysheniyu urovnya mirovogo okeana.",
    "Istoriya Rossii naschityvaet bolee tysyachi let. Drevnerusskoe gosudarstvo vozniklo v IX veke so stolicey v Kieve. Mongolskoe nashestvie XIII veka izmenilo hod razvitiya. Moskovskoe knyazhestvo postepeno obedinilo russkie zemli.",
    # Code -- diverse examples
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\ndef binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1",
    "import torch\nimport torch.nn as nn\n\nclass TransformerBlock(nn.Module):\n    def __init__(self, d_model, nhead, d_ff, dropout=0.1):\n        super().__init__()\n        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)\n        self.ff = nn.Sequential(\n            nn.Linear(d_model, d_ff),\n            nn.GELU(),\n            nn.Linear(d_ff, d_model),\n        )\n        self.norm1 = nn.LayerNorm(d_model)\n        self.norm2 = nn.LayerNorm(d_model)\n\n    def forward(self, x):\n        x = self.norm1(x + self.attn(x, x, x)[0])\n        x = self.norm2(x + self.ff(x))\n        return x",
    "import React, { useState, useEffect } from 'react';\n\nfunction DataTable({ apiUrl }) {\n  const [data, setData] = useState([]);\n  const [loading, setLoading] = useState(true);\n\n  useEffect(() => {\n    fetch(apiUrl)\n      .then(res => res.json())\n      .then(data => {\n        setData(data);\n        setLoading(false);\n      })\n      .catch(err => setLoading(false));\n  }, [apiUrl]);\n\n  if (loading) return <div>Loading...</div>;\n  return (\n    <table>\n      <thead><tr>{Object.keys(data[0] || {}).map(k => <th key={k}>{k}</th>)}</tr></thead>\n      <tbody>{data.map((row, i) => <tr key={i}>{Object.values(row).map((v, j) => <td key={j}>{v}</td>)}</tr>)}</tbody>\n    </table>\n  );\n}",
    "SELECT u.name, u.email, COUNT(o.id) as order_count,\n       SUM(o.total_amount) as total_spent,\n       AVG(o.total_amount) as avg_order_value\nFROM users u\nLEFT JOIN orders o ON u.id = o.user_id\nWHERE u.created_at >= '2024-01-01'\nGROUP BY u.id, u.name, u.email\nHAVING COUNT(o.id) > 0\nORDER BY total_spent DESC\nLIMIT 100;\n\nWITH monthly_sales AS (\n    SELECT DATE_TRUNC('month', created_at) as month,\n           SUM(quantity * price) as revenue\n    FROM order_items oi\n    JOIN orders o ON oi.order_id = o.id\n    GROUP BY DATE_TRUNC('month', created_at)\n)\nSELECT month, revenue,\n       LAG(revenue) OVER (ORDER BY month) as prev_month\nFROM monthly_sales;",
    "package main\n\nimport (\n\t\"fmt\"\n\t\"net/http\"\n\t\"encoding/json\"\n\t\"log\"\n)\n\ntype User struct {\n\tID   int    `json:\"id\"`\n\tName string `json:\"name\"`\n}\n\nvar users = []User{\n\t{ID: 1, Name: \"Alice\"},\n\t{ID: 2, Name: \"Bob\"},\n}\n\nfunc getUsers(w http.ResponseWriter, r *http.Request) {\n\tw.Header().Set(\"Content-Type\", \"application/json\")\n\tjson.NewEncoder(w).Encode(users)\n}\n\nfunc main() {\n\thttp.HandleFunc(\"/users\", getUsers)\n\tlog.Println(\"Server starting on :8080\")\n\tlog.Fatal(http.ListenAndServe(\":8080\", nil))\n}",
    "#include <iostream>\n#include <vector>\n#include <queue>\nusing namespace std;\n\nclass Graph {\nprivate:\n    int V;\n    vector<vector<int>> adj;\npublic:\n    Graph(int v) : V(v), adj(v) {}\n    void addEdge(int u, int v) {\n        adj[u].push_back(v);\n        adj[v].push_back(u);\n    }\n    void bfs(int start) {\n        vector<bool> visited(V, false);\n        queue<int> q;\n        visited[start] = true;\n        q.push(start);\n        while (!q.empty()) {\n            int node = q.front(); q.pop();\n            cout << node << \" \";\n            for (int neighbor : adj[node]) {\n                if (!visited[neighbor]) {\n                    visited[neighbor] = true;\n                    q.push(neighbor);\n                }\n            }\n        }\n    }\n};",
]


class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=256):
        self.encodings = []
        for text in texts:
            enc = tokenizer(text, truncation=True, max_length=max_length,
                            return_tensors="pt", padding="max_length")
            self.encodings.append({
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
            })

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return self.encodings[idx]


def distill_loss(student_logits, teacher_logits, labels, attention_mask,
                 temperature=2.0, alpha=0.7):
    """KL divergence on softened logits + CE on hard labels."""
    shift_student = student_logits[:, :-1, :].contiguous()
    shift_teacher = teacher_logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_mask = attention_mask[:, 1:].contiguous()

    student_log_probs = F.log_softmax(shift_student / temperature, dim=-1)
    teacher_probs = F.softmax(shift_teacher / temperature, dim=-1)
    kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
    kl = (kl * shift_mask).sum() / shift_mask.sum()
    kl = kl * (temperature ** 2)

    ce = F.cross_entropy(
        shift_student.view(-1, shift_student.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    )
    ce_mask = shift_mask.view(-1)
    ce = (ce * ce_mask).sum() / ce_mask.sum()

    return alpha * kl + (1 - alpha) * ce, kl.item(), ce.item()


def setup_lora(model, r=64, alpha=128, target_modules=None):
    """Apply LoRA to model using peft library."""
    from peft import LoraConfig, get_peft_model, TaskType

    if target_modules is None:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_up_proj", "down_proj"]

    existing = set()
    for name, _ in model.named_modules():
        for target in target_modules:
            if target in name:
                existing.add(target)

    target_modules = list(existing) if existing else target_modules
    log.info("LoRA target modules: %s", target_modules)

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def main():
    parser = argparse.ArgumentParser(description="MoE to Dense Knowledge Distillation")
    parser.add_argument("--teacher", required=True, help="Path to full MoE model")
    parser.add_argument("--student", required=True, help="Path to dense merged model")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--push-to-hub", default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    teacher_path = Path(args.teacher)
    student_path = Path(args.student)

    log.info("Loading tokenizer from %s", teacher_path)
    tokenizer = AutoTokenizer.from_pretrained(
        str(teacher_path), trust_remote_code=True, local_files_only=args.local)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log.info("Loading teacher (MoE) on cuda:0...")
    teacher = AutoModelForCausalLM.from_pretrained(
        str(teacher_path),
        device_map={"": "cuda:0"},
        trust_remote_code=True,
        local_files_only=args.local,
    )
    teacher.requires_grad_(False)
    t_params = sum(p.numel() for p in teacher.parameters())
    log.info("Teacher loaded: %.2fB params on cuda:0", t_params / 1e9)

    log.info("Loading student (dense) on cuda:1...")
    student = AutoModelForCausalLM.from_pretrained(
        str(student_path),
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:1"},
        trust_remote_code=True,
        local_files_only=args.local,
    )
    s_params = sum(p.numel() for p in student.parameters())
    log.info("Student loaded: %.2fB params on cuda:1", s_params / 1e9)

    log.info("Applying LoRA (r=%d, alpha=%d)...", args.lora_r, args.lora_alpha)
    student = setup_lora(student, r=args.lora_r, alpha=args.lora_alpha)

    log.info("Preparing dataset (%d texts, max_length=%d)...",
             len(DISTILL_TEXTS), args.max_length)
    dataset = TextDataset(DISTILL_TEXTS, tokenizer, max_length=args.max_length)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    total_steps = args.epochs * len(dataloader)
    warmup_steps = min(200, total_steps // 5)
    log.info("Training: %d epochs, %d steps/epoch, %d total steps, warmup=%d",
             args.epochs, len(dataloader), total_steps, warmup_steps)

    student.train()
    global_step = 0
    best_loss = float("inf")

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        epoch_kl = 0.0
        epoch_ce = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100

            with torch.no_grad():
                teacher_out = teacher(
                    input_ids=input_ids.to("cuda:0"),
                    attention_mask=attention_mask.to("cuda:0"),
                )
                teacher_logits = teacher_out.logits.detach().to("cuda:1")

            student_out = student(
                input_ids=input_ids.to("cuda:1"),
                attention_mask=attention_mask.to("cuda:1"),
            )
            student_logits = student_out.logits

            loss, kl_val, ce_val = distill_loss(
                student_logits, teacher_logits,
                labels.to("cuda:1"), attention_mask.to("cuda:1"),
                temperature=args.temperature, alpha=args.alpha,
            )
            loss = loss / args.grad_accum
            loss.backward()

            epoch_loss += loss.item() * args.grad_accum
            epoch_kl += kl_val
            epoch_ce += ce_val
            num_batches += 1

            if (batch_idx + 1) % args.grad_accum == 0 or (batch_idx + 1) == len(dataloader):
                if global_step < warmup_steps:
                    lr_scale = (global_step + 1) / warmup_steps
                    for pg in optimizer.param_groups:
                        pg["lr"] = args.lr * lr_scale

                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

            del teacher_logits, student_logits, teacher_out, student_out
            gc.collect()
            torch.cuda.empty_cache()

        avg_loss = epoch_loss / num_batches
        avg_kl = epoch_kl / num_batches
        avg_ce = epoch_ce / num_batches
        log.info("Epoch %d/%d: loss=%.4f kl=%.4f ce=%.4f (step %d)",
                 epoch + 1, args.epochs, avg_loss, avg_kl, avg_ce, global_step)

        if avg_loss < best_loss:
            best_loss = avg_loss
            log.info("  New best loss, saving checkpoint...")
            student.save_pretrained(str(args.output_dir / "best_lora"))

    log.info("Merging LoRA weights into base model...")
    merged = student.merge_and_unload()

    log.info("Saving merged model to %s", args.output_dir)
    merged.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    total = sum(p.numel() for p in merged.parameters())
    log.info("Saved: %.2fB params", total / 1e9)

    del teacher, student, merged
    gc.collect()
    torch.cuda.empty_cache()

    if args.test:
        log.info("=== GENERATION TEST ===")
        test_model = AutoModelForCausalLM.from_pretrained(
            str(args.output_dir),
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        test_tok = AutoTokenizer.from_pretrained(str(args.output_dir), trust_remote_code=True)

        prompts = [
            ("EN", "The capital of Kazakhstan is"),
            ("EN", "Machine learning is a branch of"),
            ("KZ", "Qazaqstan -- Ortalyq Aziyadaghy eng ulken memleket."),
            ("KZ", "Zhasandy intellekt bolashagy"),
            ("RU", "Kazahstan yavlyaetsya krupneishey stranoy"),
            ("RU", "Iskusstvennyy intellekt v budushchem"),
            ("CODE", "def fibonacci(n):\n"),
            ("CODE", "class DataProcessor:\n    def __init__(self"),
        ]

        for lang, prompt in prompts:
            inputs = test_tok(prompt, return_tensors="pt").to(test_model.device)
            with torch.no_grad():
                out = test_model.generate(
                    **inputs, max_new_tokens=80,
                    temperature=0.7, do_sample=True, top_p=0.9,
                )
            text = test_tok.decode(out[0], skip_special_tokens=True)
            log.info("[%s] PROMPT: %s", lang, prompt.strip())
            log.info("[%s] OUTPUT: %s", lang, text.strip())
            log.info("-" * 40)

        del test_model
        gc.collect()
        torch.cuda.empty_cache()

    if args.push_to_hub:
        log.info("Pushing to %s ...", args.push_to_hub)
        api = HfApi()
        api.create_repo(args.push_to_hub, exist_ok=True, private=True)
        api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.push_to_hub,
            commit_message="exp043: LoRA fine-tune + MoE distillation",
            ignore_patterns=["best_lora/**"],
        )
        log.info("Published: https://huggingface.co/%s", args.push_to_hub)


if __name__ == "__main__":
    main()
