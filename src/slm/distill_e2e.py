"""End-to-end knowledge distillation from GPT-OSS-20B MoE.

exp040-046 tried weight surgery (avg, least-sq, gradient FFN distill,
expert selection). All failed -- single FFN cant approximate 4-expert
MoE routing. This uses standard KD: train on teacher logit distribution.

exp047: 5K steps, FFN-only, T=4.0 -- loss declined but generation collapsed
  (33 recycled EN/RU/code texts caused overfitting, T too high)
exp048: 20K steps, T=2.0, Wikipedia EN/RU streaming for real data diversity
"""
from __future__ import annotations

import argparse
import gc
import logging
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

log = logging.getLogger("distill_e2e")


BUILTIN_EN = [
    "The theory of relativity was developed by Albert Einstein in the early 20th century. It fundamentally changed our understanding of space, time, and gravity. The special theory introduced the equation E equals mc squared, connecting mass and energy.",
    "Machine learning enables computers to learn from data without explicit programming. Supervised learning uses labeled examples, unsupervised learning discovers hidden patterns, and reinforcement learning optimizes through trial and error. Deep neural networks have revolutionized the field.",
    "Climate change poses major challenges for humanity. Global temperatures have risen by about 1.1 degrees Celsius since pre-industrial times. The primary causes are fossil fuel combustion, deforestation, and industrial agriculture. Urgent action is needed.",
    "Quantum computing uses qubits in superposition rather than classical bits. Entanglement enables correlated qubit states across distances. These properties allow exponentially faster solutions for certain problems like cryptography and molecular simulation.",
    "The Renaissance began in 14th century Italy as a cultural and intellectual rebirth. Interest in classical Greek and Roman culture revived across Europe. Artists like Leonardo da Vinci and Michelangelo created masterpieces that defined Western art.",
    "The Industrial Revolution transformed society from agricultural to industrial economies. Steam power mechanized production and railways connected distant cities. Mass production lowered costs while urbanization reshaped demographics and social structures.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen. Chlorophyll in plant cells absorbs light energy to drive this process. This fundamental reaction sustains virtually all life on Earth through the food chain.",
    "The human brain contains approximately 86 billion neurons connected by trillions of synapses. Neural plasticity allows the brain to reorganize throughout life. Memory formation involves strengthening connections between frequently co-activated neurons.",
    "Democracy originated in ancient Athens where citizens directly voted on legislation. Modern representative democracy emerged from Enlightenment philosophy. Separation of powers, free elections, and rule of law are its foundational principles.",
    "The Internet evolved from ARPANET, a military research network created in 1969. Tim Berners-Lee invented the World Wide Web in 1989. Today over five billion people use the Internet for communication, commerce, and information access.",
    "DNA carries the genetic instructions for all living organisms. The double helix structure was discovered by Watson and Crick in 1953. Genes encode proteins that perform most cellular functions. Mutations drive evolution through natural selection.",
    "Artificial intelligence encompasses systems that perform tasks requiring human-like intelligence. Natural language processing enables machines to understand text. Computer vision allows recognition of images and objects. These technologies are transforming industries.",
    "The solar system formed 4.6 billion years ago from a collapsing molecular cloud. Eight planets orbit the Sun with vastly different characteristics. Jupiter's mass exceeds all other planets combined. The Kuiper Belt extends beyond Neptune.",
    "Economics studies how societies allocate scarce resources. Supply and demand determine market prices. Monetary policy controls money supply through interest rates. Fiscal policy involves government spending and taxation decisions.",
    "World War II was the deadliest conflict in human history, lasting from 1939 to 1945. It involved most of the world's nations organized into Allied and Axis powers. The war resulted in an estimated 70-85 million casualties.",
]

BUILTIN_RU = [
    "Kazahstan krupneyshaya strana Tsentralnoy Azii s bogatoy istoriey i kulturoy. Kochevye plemena zhili na etoy territorii tysyacheletiyami. Shelkovyy put prohodil cherez kazahskie stepi, svyazyvaya Vostok i Zapad.",
    "Iskusstvennyy intellekt razvivaetsya bystro i menyaet vse sfery zhizni. Glubokoe obuchenie sozdaet modeli dlya raspoznavaniya obrazov i rechi. Bolshie yazykovye modeli ponimayut i generiruyut tekst na raznyh yazykah.",
    "Russkaya literatura XIX veka schitaetsya odney iz velichayshih v mire. Pushkin sozdal sovremennyy literaturnyy yazyk. Dostoevskiy issledoval glubiny chelovecheskoy psihologii. Tolstoy opisal masshtabnye istoricheskie sobytiya.",
    "Matematika fundamentalnaya nauka lezhashchaya v osnove vseh estestvennyh nauk. Lineynaya algebra opisyvaet sistemy uravneniy i preobrazovaniya prostranstv. Matematicheskiy analiz izuchaet predely, proizvodnye i integraly.",
    "Kosmicheskaya programma SSSR dostigla vydayushchihsya rezultatov v issledovanii kosmosa. Pervyy iskusstvennyy sputnik byl zapushchen v 1957 godu. Yuriy Gagarin stal pervym chelovekom v kosmose v 1961 godu.",
    "Programmirovanie eto protsess sozdaniya kompyuternyh programm s pomoshchyu yazykov programmirovaniya. Python populyaren blagodarya svoey prostote i universalnosti. JavaScript ispolzuetsya dlya veb-razrabotki na storone klienta i servera.",
    "Fizika izuchaet fundamentalnye zakony prirody i svoystva materii. Kvantovaya mehanika opisyvaet povedenie chastits na subatomnom urovne. Obshchaya teoriya otnositelnosti obyasnyaet gravitatsiyu kak iskrivlenie prostranstva-vremeni.",
    "Biologiya nauka o zhivyh organizmah i ih vzaimodeystvii s okruzhayushchey sredoy. Evolyutsiya cherez estestvennyy otbor obyasnyaet raznoobrazie zhizni. Genetika izuchaet nasledstvennost i izmenchivost organizmov.",
    "Ekonomika Kazahstana demonstriruet stabilnyy rost blagodarya prirodnym resursam. Neftyanaya promyshlennost yavlyaetsya klyuchevym sektorom eksporta. Pravitelstvo realizuet programmy diversifikatsii ekonomiki i razvitiya tehnologiy.",
    "Meditsina postoyanno razvivaetsya blagodarya nauchnym otkrytiyam i tehnologiyam. Vaktsiny spasli milliony zhizney ot infektsionnyh bolezney. Sovremennaya hirurgiya ispolzuet robotizirovannye sistemy dlya povysheniya tochnosti operatsiy.",
]

BUILTIN_CODE = [
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)",
    "import torch\nimport torch.nn as nn\n\nclass MLP(nn.Module):\n    def __init__(self, d_in, d_hidden, d_out):\n        super().__init__()\n        self.fc1 = nn.Linear(d_in, d_hidden)\n        self.relu = nn.ReLU()\n        self.fc2 = nn.Linear(d_hidden, d_out)\n\n    def forward(self, x):\n        return self.fc2(self.relu(self.fc1(x)))",
    "SELECT u.name, COUNT(o.id) as total_orders, SUM(o.amount) as total_spent\nFROM users u\nJOIN orders o ON u.id = o.user_id\nWHERE o.created_at >= '2024-01-01'\nGROUP BY u.id, u.name\nHAVING COUNT(o.id) > 5\nORDER BY total_spent DESC\nLIMIT 100;",
    "func fibonacci(n int) int {\n    if n <= 1 {\n        return n\n    }\n    a, b := 0, 1\n    for i := 2; i <= n; i++ {\n        a, b = b, a+b\n    }\n    return b\n}",
    "class BinarySearchTree:\n    def __init__(self, value):\n        self.value = value\n        self.left = None\n        self.right = None\n\n    def insert(self, val):\n        if val < self.value:\n            if self.left is None:\n                self.left = BinarySearchTree(val)\n            else:\n                self.left.insert(val)\n        else:\n            if self.right is None:\n                self.right = BinarySearchTree(val)\n            else:\n                self.right.insert(val)",
    "import numpy as np\nfrom sklearn.ensemble import RandomForestClassifier\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.metrics import accuracy_score\n\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\nclf = RandomForestClassifier(n_estimators=100, max_depth=10)\nclf.fit(X_train, y_train)\npredictions = clf.predict(X_test)\nprint(f'Accuracy: {accuracy_score(y_test, predictions):.4f}')",
    "async function fetchData(url) {\n    try {\n        const response = await fetch(url);\n        if (!response.ok) {\n            throw new Error(`HTTP error: ${response.status}`);\n        }\n        const data = await response.json();\n        return data;\n    } catch (error) {\n        console.error('Fetch failed:', error);\n        throw error;\n    }\n}",
    "use std::collections::HashMap;\n\nfn word_count(text: &str) -> HashMap<&str, usize> {\n    let mut counts = HashMap::new();\n    for word in text.split_whitespace() {\n        *counts.entry(word).or_insert(0) += 1;\n    }\n    counts\n}",
]


def _try_wiki_stream(lang_code, seed):
    """Try loading Wikipedia stream. Returns iterator or None."""
    from datasets import load_dataset
    try:
        ds = load_dataset(
            "wikimedia/wikipedia", f"20231101.{lang_code}",
            split="train", streaming=True,
        )
        it = iter(ds.shuffle(seed=seed, buffer_size=5000))
        log.info("Wiki %s stream ready", lang_code)
        return it
    except Exception as e:
        log.warning("Wiki %s stream failed: %s", lang_code, e)
        return None


def make_data_iter(tokenizer, max_length, seed=42):
    """Yield (input_ids_1d, lang) from KZ corpus + Wiki EN/RU + builtin code."""
    import random
    from datasets import load_dataset

    rng = random.Random(seed)

    # KZ: stream from local cache
    kz_iter = None
    try:
        kz = load_dataset(
            "stukenov/sozkz-corpus-clean-v3", split="train", streaming=True
        )
        kz_iter = iter(kz.shuffle(seed=seed, buffer_size=2000))
        log.info("KZ stream ready: sozkz-corpus-clean-v3")
    except Exception as e:
        log.warning("KZ stream failed: %s", e)

    # Wikipedia EN/RU streaming (real diverse data, not recycled builtin)
    wiki_en_iter = _try_wiki_stream("en", seed)
    wiki_ru_iter = _try_wiki_stream("ru", seed)

    # Builtin as fallback only
    builtin_en = [("en", t) for t in BUILTIN_EN]
    builtin_ru = [("ru", t) for t in BUILTIN_RU]
    builtin_code = [("code", t) for t in BUILTIN_CODE]
    log.info(
        "Data sources: KZ=%s, Wiki_EN=%s, Wiki_RU=%s, builtin=%d",
        kz_iter is not None, wiki_en_iter is not None,
        wiki_ru_iter is not None, len(BUILTIN_EN) + len(BUILTIN_RU) + len(BUILTIN_CODE),
    )

    step = 0
    while True:
        step += 1
        # Distribution: 50% KZ, 15% EN, 15% RU, 20% code
        r = step % 20
        if r < 10:
            # KZ corpus
            if kz_iter is not None:
                try:
                    text = next(kz_iter).get("text", "")
                    lang = "kz"
                except StopIteration:
                    log.info("KZ stream exhausted, restarting")
                    try:
                        kz = load_dataset(
                            "stukenov/sozkz-corpus-clean-v3", split="train", streaming=True
                        )
                        kz_iter = iter(kz.shuffle(seed=seed + step, buffer_size=2000))
                        text = next(kz_iter).get("text", "")
                        lang = "kz"
                    except Exception:
                        kz_iter = None
                        continue
            else:
                continue
        elif r < 13:
            # English: prefer Wikipedia, fallback to builtin
            if wiki_en_iter is not None:
                try:
                    text = next(wiki_en_iter).get("text", "")
                    lang = "en"
                except StopIteration:
                    wiki_en_iter = _try_wiki_stream("en", seed + step)
                    continue
            else:
                lang, text = rng.choice(builtin_en)
        elif r < 16:
            # Russian: prefer Wikipedia, fallback to builtin
            if wiki_ru_iter is not None:
                try:
                    text = next(wiki_ru_iter).get("text", "")
                    lang = "ru"
                except StopIteration:
                    wiki_ru_iter = _try_wiki_stream("ru", seed + step)
                    continue
            else:
                lang, text = rng.choice(builtin_ru)
        else:
            # Code: builtin (still limited but 20% not 30%)
            lang, text = rng.choice(builtin_code)

        if len(text) < 30:
            continue

        enc = tokenizer(
            text, return_tensors="pt", truncation=True,
            max_length=max_length, padding=False,
        )
        if enc.input_ids.shape[1] < 16:
            continue

        yield enc.input_ids.squeeze(0), lang


def train(args):
    # --- Teacher ---
    log.info("Loading teacher on cuda:0 ...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.teacher, trust_remote_code=True, local_files_only=args.local)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, device_map={"": "cuda:0"},
        trust_remote_code=True, local_files_only=args.local)
    teacher.requires_grad_(False)
    t_params = sum(p.numel() for p in teacher.parameters()) / 1e6
    log.info("Teacher: %.0fM params on cuda:0", t_params)

    # --- Student ---
    log.info("Loading student ...")
    student = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=torch.bfloat16,
        trust_remote_code=True, local_files_only=args.local)
    student = student.to("cuda:1")

    if not args.train_all:
        for name, p in student.named_parameters():
            if "mlp" not in name:
                p.requires_grad_(False)

    student.train()
    total_p = sum(p.numel() for p in student.parameters()) / 1e6
    train_p = sum(p.numel() for p in student.parameters() if p.requires_grad) / 1e6
    log.info("Student: %.0fM total, %.0fM trainable on cuda:1", total_p, train_p)

    # --- Optimizer + Scheduler ---
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    if args.train_all:
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(
                trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
            log.info("Using 8-bit AdamW (train-all mode)")
        except ImportError:
            log.warning("bitsandbytes not found, falling back to fp32 AdamW")
            optimizer = torch.optim.AdamW(
                trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    else:
        optimizer = torch.optim.AdamW(
            trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    warmup = args.warmup
    total_steps = args.max_steps

    def lr_fn(step):
        if step < warmup:
            return step / max(1, warmup)
        t = (step - warmup) / max(1, total_steps - warmup)
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * t)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)

    # --- Data ---
    data_iter = make_data_iter(tokenizer, args.max_length)

    T = args.temperature
    alpha = args.alpha
    accum = args.grad_accum

    # --- Sanity check ---
    log.info("Sanity check: 1 forward+backward ...")
    test_ids, _ = next(data_iter)
    ids_s = test_ids.unsqueeze(0).to("cuda:1")
    ids_t = test_ids.unsqueeze(0).to("cuda:0")

    with torch.no_grad():
        t_out = teacher(ids_t).logits[:, :-1, :].to("cuda:1").float()
    s_out = student(ids_s).logits[:, :-1, :].float()

    sanity_loss = F.kl_div(
        F.log_softmax(s_out / T, dim=-1),
        F.softmax(t_out / T, dim=-1),
        reduction="batchmean",
    ) * (T * T)
    sanity_loss.backward()

    has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in trainable_params
    )
    log.info("Sanity OK: loss=%.4f, has_grads=%s", sanity_loss.item(), has_grad)
    if not has_grad:
        raise RuntimeError("No gradients flowing to trainable params")
    optimizer.zero_grad()
    del ids_s, ids_t, t_out, s_out, sanity_loss, test_ids

    # --- Training loop ---
    optimizer.zero_grad()
    sum_loss = 0.0
    sum_kd = 0.0
    sum_ce = 0.0
    lang_counts: dict[str, int] = {}
    tokens_seen = 0

    log.info(
        "=== Training: %d steps, T=%.1f, alpha=%.2f, accum=%d, lr=%.1e ===",
        total_steps, T, alpha, accum, args.lr,
    )

    for micro in range(1, total_steps * accum + 1):
        input_ids, lang = next(data_iter)
        lang_counts[lang] = lang_counts.get(lang, 0) + 1
        tokens_seen += input_ids.shape[0]

        ids_t = input_ids.unsqueeze(0).to("cuda:0")
        ids_s = input_ids.unsqueeze(0).to("cuda:1")

        # Teacher: no grad, logits to student device
        with torch.no_grad():
            t_logits = teacher(ids_t).logits[:, :-1, :].to("cuda:1").float()

        # Student: forward + loss
        s_logits = student(ids_s).logits[:, :-1, :].float()
        labels = ids_s[:, 1:].contiguous()

        kd_loss = F.kl_div(
            F.log_softmax(s_logits / T, dim=-1),
            F.softmax(t_logits / T, dim=-1),
            reduction="batchmean",
        ) * (T * T)

        ce_loss = F.cross_entropy(
            s_logits.reshape(-1, s_logits.size(-1)),
            labels.reshape(-1),
        )

        loss = (alpha * kd_loss + (1.0 - alpha) * ce_loss) / accum
        loss.backward()

        sum_kd += kd_loss.item()
        sum_ce += ce_loss.item()
        sum_loss += loss.item()

        del t_logits, s_logits

        # Optimizer step every `accum` micro-steps
        if micro % accum == 0:
            step = micro // accum
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            if step % args.log_every == 0:
                n = args.log_every * accum
                log.info(
                    "step %d/%d | loss %.4f | kd %.4f | ce %.4f "
                    "| lr %.2e | %dk tok | %s",
                    step, total_steps,
                    sum_loss / args.log_every,
                    sum_kd / n,
                    sum_ce / n,
                    scheduler.get_last_lr()[0],
                    tokens_seen // 1000,
                    lang_counts,
                )
                sum_loss = sum_kd = sum_ce = 0.0

            if step % args.save_every == 0:
                ckpt = args.output_dir / f"checkpoint-{step}"
                student.save_pretrained(str(ckpt))
                tokenizer.save_pretrained(str(ckpt))
                log.info("Checkpoint: %s", ckpt)

    # Final save
    student.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    log.info("Final model saved: %s (%.0fk tokens)", args.output_dir, tokens_seen / 1e3)


def test_generation(model_dir):
    log.info("=== GENERATION TEST ===")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )

    prompts = [
        ("EN", "The capital of Kazakhstan is"),
        ("EN", "Machine learning is a branch of"),
        ("KZ", "Qazaqstan Ortalyq Aziyadaghy eng ulken memleket."),
        ("KZ", "Abay Qunanbayuly qazaq khalqynyng"),
        ("RU", "Kazahstan yavlyaetsya krupneishey stranoy"),
        ("RU", "Iskusstvennyy intellekt"),
        ("CODE", "def fibonacci(n):\n"),
        ("CODE", "class DataProcessor:\n"),
    ]

    for lang, prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=150, do_sample=True,
                temperature=0.7, top_p=0.9, repetition_penalty=1.2,
            )
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        log.info("[%s] %s", lang, text.strip())
        log.info("-" * 60)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end KD from MoE teacher to dense student")
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--push-to-hub", default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--train-all", action="store_true",
                        help="Train all params (default: FFN only)")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    train(args)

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
            commit_message="exp047: E2E knowledge distillation from GPT-OSS-20B",
        )
        log.info("Published: https://huggingface.co/%s", args.push_to_hub)


if __name__ == "__main__":
    main()
