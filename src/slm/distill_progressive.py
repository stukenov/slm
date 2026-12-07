"""exp045: Progressive layer-wise FFN distillation from GPT-OSS-20B MoE.

exp044 optimizes each layer independently using teacher MLP I/O.
Problem: deep layers accumulate error -- layer N input at inference comes
from student (imperfect) layer N-1, not teacher. Also 500 steps
insufficient for deep layers where initial MSE is 50-15000x.

Solution: progressive approach -- for each layer, run calibration data
through the STUDENT up to layer N to get true student inputs, but use
TEACHER MLP outputs as targets. This handles error propagation correctly.

Additionally: adaptive steps with early stopping, and more calibration data.

Usage:
    python -m slm.distill_progressive \\
        --teacher /path/to/gpt-oss-20b \\
        --student /path/to/exp040_dense \\
        --output-dir ./outputs/exp045_progressive
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

log = logging.getLogger("distill_progressive")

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
    "The Solar System consists of the Sun and eight planets orbiting it. Mercury, Venus, Earth, Mars are rocky inner planets. Jupiter, Saturn, Uranus, Neptune are gas and ice giants. The asteroid belt lies between Mars and Jupiter.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen in plants. Chlorophyll absorbs light energy. Light reactions occur in thylakoids, Calvin cycle in stroma. This process sustains virtually all life on Earth.",
    "The Internet began as ARPANET in the late 1960s, connecting university computers. Tim Berners-Lee invented the World Wide Web in 1989. HTTP, HTML, and URLs became the foundation. Today over five billion people use the Internet daily.",
    "Democracy originated in ancient Athens around 500 BCE. Citizens participated directly in legislative decisions. Modern democracies are representative, with elected officials. Key principles include separation of powers, rule of law, and protection of individual rights.",
    "DNA is a double helix molecule carrying genetic instructions for all known organisms. It consists of four nucleotide bases: adenine, thymine, guanine, and cytosine. Base pairing rules: A-T and G-C. DNA replication enables cell division.",
    "Qazaqstan Ortalyq Aziyadaghy eng ulken memleket, aumaqy 2,7 million sharshy kilometr. Tabighaty aluan turli: Kaspiy tengizi, Altay taulary, Tyan-Shan zhotasy. Astana 1997 zhyldan beri elorda. Munay, gaz, uran qorlary mol.",
    "Abay Qunanbayuly qazaq khalqynyng uly aqyny, oyshyly. 1845 zhyly Semeyge tuyldy. Qazaq adebiyetining irgetasyn qalady. Qara sozderi filosofiyalyq oilar. Orys zhane eyropa madeniyetin qazaq dalasyna alyp keldi.",
    "Zhasandy intellekt barlyq salalarda qoldanyluda. Mashinalyq oqytu derekterden zandylyqtar tabady. Teren oqytu neyronddyq zhelilerdi qoldanady. Kompyuterlik koru suretterdi tanidy. Tabighi tildi ondey matinder audaryady.",
    "Qazaq tili turki tilderdeng biri, 18 millionnan astam adam soyleydi. Grammatikasy agglyutinativti. Alfavit birneshe ret ozgerdi: arab, latyn, kirillitsa. 2017 zhyly latyn grafkasyna koshu sheshimi qabylany.",
    "Bayqongyr garysh aylagy alemdegi eng iri. 1957 zhyly alghashqy serigi ushyryldy. 1961 zhyly Gagarin garyshqa ushty. Qazir khalyqaralyq garysh stantsiyasyna kemeler ushyrylady.",
    "Almaty Qazaqstannyng madeni zhane ekonomikalyq ortalygy. Ile Alatauy taulary qorshaidy. Kopttegen universitetler, murazhaiylar, teatrlar bar. 1929-1997 zhyldar aralygynda elorda boldy.",
    "Qazaqstan ekonomikasy Ortalyq Aziyada eng iri. Munay, gaz, uran qorlary mol. Tengiz, Qashaghan, Qarashyghanyq ken oryndary negizi. Ekonomikany artaraptyandyru zhurgizilude.",
    "Qazaq khalqynyng dastarleri bay. Nauryz meiram -- zhangha zhyl mereigesi, koktemirnge arnalghan. Beshbarmaq -- ulttyk tagham. Dombyra -- ulttyk muzyka asbaby. Kiniz ui -- koshelilerdeng turaghy.",
    "Turki Kengesi Ortalyq Aziya eldeini biriktiretyn ugym. Qazaqstan, Ozbekstan, Qyrghyzstan, Turkmenstan, Turkiye, Azerbaidzhan. Ortaq til, mdeniet, tarih. Ekonomikalyq zhane sayasi yntymaqtastyq zhurgizilede.",
    "Kazahstan krupneyshaya strana Tsentralnoy Azii s bogatoy istoriey. Kochevye plemena zhili tysyacheletiyami. Shelkovyy put prohodil cherez stepi. Nezavisimost obretena v 1991 godu.",
    "Iskusstvennyy intellekt razvivaetsya bystro. Glubokoe obuchenie sozdaet modeli raspoznavaniya. Bolshie yazykovye modeli ponimayut tekst. Primenenie v meditsine i promyshlennosti rasshiryaetsya.",
    "Kosmicheskaya programma SSSR dostigla vydayushchihsya rezultatov. Pervyy sputnik 1957. Gagarin v kosmose 1961. Tereshkova 1963. Leonov v otkrytom kosmose 1965. Stantsiya Mir kak prototip MKS.",
    "Russkaya literatura XIX veka velichayshaya v mire. Pushkin sozdal sovremennyy literaturnyy yazyk. Dostoevskiy issledoval psihologiyu. Tolstoy napisal Voynu i mir. Chehov sozdal novuyu dramaturgsiyu.",
    "Matematika fundamentalnaya nauka. Lineynaya algebra opisyvaet sistemy uravneniy. Analiz izuchaet predely i integraly. Veroyatnost i statistika dlya sluchaynyh protsessov. Diskretnaya matematika dlya informatiki.",
    "Ekologiya vse aktualnee. Zagryaznenie ugrozhaet zdorovyu i bioraznobraziyu. Klimat menyaetsya, ledniki tayut, uroven okeana rastet. Vozobnovlyaemaya energiya klyuchevoe reshenie.",
    "Istoriya Rossii bolee tysyachi let. Drevnerusskoe gosudarstvo v IX veke. Mongolskoe nashestvie XIII veka. Moskovskoe knyazhestvo obedinilo zemli. Petr I sozdal imperiyu. Revolyutsiya 1917.",
    "Fizika izuchaet fundamentalnye zakony prirody. Mekhanika Nyutona opisyvaet dvizhenie tel. Termodinamika izuchaet teplovye protsessy. Elektrodinamika Maksvella obedinila elektrichestvo i magnetizm. Kvantovaya mehanika opisyvaet mikromir.",
    "Biologiya nauka o zhizni. Kletka osnovnaya edinica zhizni. Evolyutsiya Darvina obyyasnyaet raznobrazie vidov. Genetika Mendelya opisyvaet nasledstvennost. Ekologiya izuchaet vzaimodeystvie organizmov i sredy.",
    "Himiya izuchaet veshchestva i ih prevrashcheniya. Periodicheskaya tablitsa Mendeleeva sistematizirovala elementy. Organicheskaya himiya izuchaet soedineniya ugleroda. Biohimiya issleduet himicheskie protsessy v zhivyh organizmah.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)",
    "class LinkedList:\n    def __init__(self):\n        self.head = None\n    def append(self, v):\n        if not self.head:\n            self.head = Node(v)\n            return\n        curr = self.head\n        while curr.next:\n            curr = curr.next\n        curr.next = Node(v)",
    "import torch\nimport torch.nn as nn\n\nclass MLP(nn.Module):\n    def __init__(self, d_in, d_h, d_out):\n        super().__init__()\n        self.fc1 = nn.Linear(d_in, d_h)\n        self.fc2 = nn.Linear(d_h, d_out)\n        self.act = nn.GELU()\n    def forward(self, x):\n        return self.fc2(self.act(self.fc1(x)))",
    "SELECT u.name, COUNT(o.id) as orders, SUM(o.amount) as total\nFROM users u\nJOIN orders o ON u.id = o.user_id\nWHERE o.created_at >= '2024-01-01'\nGROUP BY u.id\nHAVING COUNT(o.id) > 5\nORDER BY total DESC;",
    "func fibonacci(n int) int {\n    if n <= 1 {\n        return n\n    }\n    a, b := 0, 1\n    for i := 2; i <= n; i++ {\n        a, b = b, a+b\n    }\n    return b\n}",
    "async function fetchJSON(url) {\n    const res = await fetch(url);\n    if (!res.ok) throw new Error(res.statusText);\n    return res.json();\n}\nclass Cache {\n    constructor() { this.data = new Map(); }\n    async get(key, fn) {\n        if (!this.data.has(key)) this.data.set(key, await fn());\n        return this.data.get(key);\n    }\n}",
    "import numpy as np\nfrom sklearn.ensemble import RandomForestClassifier\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.metrics import classification_report\n\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\nclf = RandomForestClassifier(n_estimators=100)\nclf.fit(X_train, y_train)\nprint(classification_report(y_test, clf.predict(X_test)))",
    "package main\n\nimport (\n\t\"fmt\"\n\t\"sync\"\n)\n\nfunc producer(ch chan<- int, wg *sync.WaitGroup) {\n\tdefer wg.Done()\n\tfor i := 0; i < 10; i++ {\n\t\tch <- i\n\t}\n}\n\nfunc consumer(ch <-chan int, wg *sync.WaitGroup) {\n\tdefer wg.Done()\n\tfor v := range ch {\n\t\tfmt.Println(v)\n\t}\n}\n\nfunc main() {\n\tch := make(chan int, 5)\n\tvar wg sync.WaitGroup\n\twg.Add(2)\n\tgo producer(ch, &wg)\n\tgo consumer(ch, &wg)\n\twg.Wait()\n}",
]


def collect_teacher_mlp_outputs(model, tokenizer, texts, max_length=256):
    """Collect MLP outputs from teacher for each layer."""
    num_layers = model.config.num_hidden_layers
    layer_outputs = {i: [] for i in range(num_layers)}
    hooks = []

    def make_hook(idx):
        def hook_fn(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            if isinstance(out, torch.Tensor):
                layer_outputs[idx].append(out.detach().cpu())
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
        layer_outputs[i] = torch.cat(layer_outputs[i], dim=1).squeeze(0)

    return layer_outputs


def get_student_mlp_input(student, tokenizer, texts, layer_idx, max_length=256):
    """Run calibration through student up to layer_idx, return MLP input."""
    inputs_collected = []

    def hook_fn(module, args, output):
        inp = args[0] if isinstance(args, tuple) else args
        if isinstance(inp, torch.Tensor):
            inputs_collected.append(inp.detach().cpu())

    h = student.model.layers[layer_idx].mlp.register_forward_hook(hook_fn)

    student.eval()
    device = next(student.parameters()).device

    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True,
                            max_length=max_length).to(device)
            student(**enc)

    h.remove()
    return torch.cat(inputs_collected, dim=1).squeeze(0)


def optimize_ffn_layer(student_mlp, target_inputs, target_outputs,
                       lr=5e-4, max_steps=2000, patience=200, device="cuda:1"):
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
        return float("inf"), 0

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)

    best_loss = float("inf")
    steps_no_improve = 0
    actual_steps = 0

    for step in range(max_steps):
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

        actual_steps = step + 1
        current_loss = loss.item()

        if current_loss < best_loss * 0.999:
            best_loss = current_loss
            steps_no_improve = 0
        else:
            steps_no_improve += 1

        if (step + 1) % 200 == 0 or step == 0:
            log.info("    Step %d/%d: MSE=%.6f (best=%.6f, patience=%d/%d)",
                     step + 1, max_steps, current_loss, best_loss,
                     steps_no_improve, patience)

        if steps_no_improve >= patience and step >= 500:
            log.info("    Early stop at step %d (no improvement for %d steps)",
                     step + 1, patience)
            break

    for p in params:
        p.requires_grad = False

    return best_loss, actual_steps


def test_generation(model_dir):
    log.info("=== GENERATION TEST ===")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)

    prompts = [
        ("EN", "The capital of Kazakhstan is"),
        ("EN", "Machine learning is a branch of"),
        ("EN", "The president of the United States"),
        ("KZ", "Qazaqstan Ortalyq Aziyadaghy eng ulken memleket."),
        ("KZ", "Zhasandy intellekt bolashagy"),
        ("KZ", "Abay Qunanbayuly qazaq khalqynyng"),
        ("RU", "Kazahstan yavlyaetsya krupneishey stranoy"),
        ("RU", "Iskusstvennyy intellekt"),
        ("RU", "Moskva stolitsa Rossii"),
        ("CODE", "def fibonacci(n):\n"),
        ("CODE", "class DataProcessor:\n    def __init__(self"),
        ("CODE", "import torch\nimport torch.nn as nn\n\nclass Transformer"),
    ]

    for lang, prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        log.info("[%s] %s", lang, text.strip())
        log.info("-" * 60)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Progressive layer-wise FFN distillation")
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--push-to-hub", default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=200)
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

    # Phase 1: Collect teacher MLP outputs (Y targets)
    log.info("=== Phase 1: Collecting teacher MLP outputs ===")
    teacher = AutoModelForCausalLM.from_pretrained(
        str(teacher_path), device_map={"": "cuda:0"},
        trust_remote_code=True, local_files_only=args.local)
    teacher.requires_grad_(False)
    log.info("Teacher loaded on cuda:0")

    teacher_Y = collect_teacher_mlp_outputs(
        teacher, tokenizer, CALIBRATION_TEXTS, max_length=args.max_length)

    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    log.info("Teacher unloaded, GPU0 freed")

    # Phase 2: Progressive layer-wise optimization
    log.info("=== Phase 2: Progressive layer-wise FFN optimization ===")
    student = AutoModelForCausalLM.from_pretrained(
        str(student_path), dtype=torch.bfloat16,
        device_map={"": "cuda:1"},
        trust_remote_code=True, local_files_only=args.local)
    student.requires_grad_(False)
    log.info("Student loaded on cuda:1")

    num_layers = student.config.num_hidden_layers
    layer_stats = {}

    for layer_idx in range(num_layers):
        log.info("=== Layer %d/%d ===", layer_idx, num_layers - 1)

        # Get MLP input from STUDENT (not teacher) -- handles error propagation
        log.info("  Collecting student MLP input for layer %d...", layer_idx)
        X = get_student_mlp_input(
            student, tokenizer, CALIBRATION_TEXTS, layer_idx,
            max_length=args.max_length)
        Y = teacher_Y[layer_idx]

        log.info("  X %s -> Y %s", list(X.shape), list(Y.shape))

        mlp = student.model.layers[layer_idx].mlp
        best_mse, steps_used = optimize_ffn_layer(
            mlp, X, Y, lr=args.lr, max_steps=args.max_steps,
            patience=args.patience, device="cuda:1")

        layer_stats[layer_idx] = {"mse": best_mse, "steps": steps_used}
        log.info("  Layer %d: MSE=%.6f in %d steps", layer_idx, best_mse, steps_used)

        del X
        gc.collect()
        torch.cuda.empty_cache()

    # Phase 3: Save
    log.info("=== Phase 3: Saving model ===")
    student.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    stats = {str(k): v for k, v in layer_stats.items()}
    with open(args.output_dir / "progressive_distill_stats.json", "w") as f:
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
            commit_message="exp045: Progressive layer-wise FFN distillation",
        )
        log.info("Published: https://huggingface.co/%s", args.push_to_hub)

    # Summary
    log.info("=== Summary ===")
    total_mse = 0
    for i in sorted(layer_stats):
        s = layer_stats[i]
        log.info("  Layer %2d: MSE=%.6f (%d steps)", i, s["mse"], s["steps"])
        total_mse += s["mse"]
    log.info("  Avg MSE: %.6f", total_mse / len(layer_stats))
    log.info("  Total steps: %d", sum(s["steps"] for s in layer_stats.values()))


if __name__ == "__main__":
    main()
