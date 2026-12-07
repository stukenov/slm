"""exp042: Least-squares MoE-to-dense merge for GPT-OSS-20B.

Based on MergeMoE (arXiv:2510.14436): for each MoE MLP layer, collect
(input, output) pairs from full MoE inference on calibration data,
then solve for dense weights that minimize ||X_dense @ W - Y_moe||^2.

Strategy:
  - gate_up_proj: uniform average of dequantized experts (same as exp040)
  - Run calibration data through merged gate_up to get SwiGLU intermediates Z
  - down_proj: solve W_down = argmin ||Z @ W - Y||^2 via Cholesky/lstsq

Usage:
    python -m slm.moe_merge_leastsq \
        --model openai/gpt-oss-20b \
        --output-dir ./outputs/exp042_leastsq \
        --push-to-hub stukenov/sozkz-core-gptoss-2b-mul-lsq-merge-v1 \
        --test
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import re
import shutil
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

log = logging.getLogger("moe_merge_leastsq")

FP4_E2M1_LUT = torch.tensor([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=torch.float32)

CALIBRATION_PROMPTS = [
    # English — long paragraphs (~100-200 tokens each)
    "The theory of relativity was developed by Albert Einstein in the early 20th century. It fundamentally changed our understanding of space, time, and gravity. The special theory of relativity, published in 1905, introduced the famous equation E=mc², showing the equivalence of mass and energy. The general theory of relativity, published in 1915, described gravity not as a force but as a curvature of spacetime caused by mass and energy. These theories have been confirmed by numerous experiments, including the observation of gravitational waves by LIGO in 2015.",
    "Machine learning is a subset of artificial intelligence that enables computers to learn from data without being explicitly programmed. Supervised learning uses labeled training data to make predictions, while unsupervised learning finds hidden patterns in unlabeled data. Deep learning, a subfield of machine learning, uses neural networks with many layers to model complex patterns. Convolutional neural networks excel at image recognition, while recurrent neural networks and transformers are powerful for natural language processing. The transformer architecture, introduced in the landmark 'Attention Is All You Need' paper, revolutionized the field by enabling parallel processing of sequences.",
    "Climate change poses one of the greatest challenges facing humanity in the 21st century. Global temperatures have risen by approximately 1.1 degrees Celsius since the pre-industrial era, primarily due to the burning of fossil fuels. The Intergovernmental Panel on Climate Change warns that limiting warming to 1.5 degrees requires cutting greenhouse gas emissions by 45 percent by 2030. Rising sea levels threaten coastal communities, while extreme weather events become more frequent and severe. The transition to renewable energy sources, including solar, wind, and nuclear power, is essential for mitigating climate change.",
    "The human genome project was an international scientific research project that successfully mapped all genes in human DNA by 2003. The project identified approximately 20,500 human genes and determined the sequence of 3 billion base pairs that make up human DNA. This achievement has had profound implications for medicine, enabling personalized treatments based on individual genetic profiles. Gene therapy, once a theoretical concept, has become a clinical reality for treating certain genetic disorders. CRISPR-Cas9 gene editing technology has further revolutionized the field by allowing precise modifications to DNA sequences.",
    "Quantum computing represents a paradigm shift in computational power. Unlike classical computers that use bits representing 0 or 1, quantum computers use qubits that can exist in superposition of both states simultaneously. Quantum entanglement allows qubits to be correlated in ways impossible for classical bits. These properties enable quantum computers to solve certain problems exponentially faster than classical computers. Applications include cryptography, drug discovery, optimization problems, and machine learning. Companies like Google, IBM, and Microsoft are racing to build practical quantum computers.",
    "The Renaissance was a period of cultural rebirth that began in Italy during the 14th century and spread across Europe over the next three centuries. It was characterized by a renewed interest in classical Greek and Roman culture, art, philosophy, and science. Great artists like Leonardo da Vinci, Michelangelo, and Raphael created masterpieces that continue to inspire. The invention of the printing press by Johannes Gutenberg around 1440 dramatically increased the spread of knowledge. The Renaissance laid the groundwork for the Scientific Revolution and the Enlightenment.",
    "Neural networks are computational models inspired by the biological structure of the human brain. They consist of interconnected nodes organized in layers: an input layer, one or more hidden layers, and an output layer. Each connection has a weight that is adjusted during training through backpropagation. Modern deep learning architectures include convolutional neural networks for computer vision, recurrent neural networks for sequential data, and transformer models for natural language processing. Large language models with billions of parameters have demonstrated remarkable capabilities in text generation, translation, and reasoning.",
    "Blockchain technology provides a decentralized and transparent way to record transactions without the need for a central authority. Each block contains a cryptographic hash of the previous block, creating an immutable chain. Bitcoin, the first cryptocurrency, demonstrated the viability of blockchain for financial transactions. Smart contracts on platforms like Ethereum enable programmable agreements that execute automatically. Beyond finance, blockchain applications include supply chain management, digital identity verification, and decentralized autonomous organizations.",
    # Kazakh — long paragraphs
    "Қазақстан — Орталық Азиядағы ең үлкен мемлекет, оның аумағы 2,7 миллион шаршы километрді құрайды. Бұл әлемдегі тоғызыншы ірі ел болып табылады. Қазақстанның табиғаты өте алуан түрлі: батысында Каспий теңізінің жағалауы, шығысында Алтай тауларының шыңдары, оңтүстігінде Тянь-Шань тау жоталары орналасқан. Елдің астанасы — Астана қаласы 1997 жылы елордаға айналды. Қазақстан бай табиғи ресурстарға ие — мұнай, газ, уран, хром және басқа пайдалы қазбалар қоры жағынан әлемде алдыңғы орындарда. Елдің экономикасы тез дамып келеді.",
    "Абай Құнанбайұлы — қазақ халқының ұлы ақыны, ойшылы және қоғам қайраткері. Ол 1845 жылы Семей облысында дүниеге келген. Абайдың шығармашылығы қазақ әдебиетінің іргетасын қалады. Оның қара сөздері — философиялық ойлар мен халықты білімге, ғылымға шақыру. Абай орыс және еуропа мәдениетін қазақ даласына алып келді. Ол Пушкин мен Лермонтовтың шығармаларын қазақ тіліне аударды. Абайдың 'Қалың елім, қазағым, қайран жұртым' өлеңі халық арасында кеңінен тараған.",
    "Жасанды интеллект технологиялары қазіргі заманда барлық салаларда кеңінен қолданылуда. Машиналық оқыту деректерден заңдылықтарды анықтауға мүмкіндік береді. Терең оқыту нейрондық желілерді пайдаланып, күрделі тапсырмаларды шешеді. Компьютерлік көру суреттерді тану мен талдауда қолданылады. Табиғи тілді өңдеу мәтіндерді автоматты түрде аудару, жіктеу және генерациялау үшін қолданылады. Қазақстанда жасанды интеллектті медицина, білім беру, ауыл шаруашылығы және банк секторында қолдану жоспарлануда.",
    "Қазақ тілі — түркі тілдер тобына жататын тіл, оны 18 миллионнан астам адам сөйлейді. Қазақ тілінің грамматикасы агглютинативті типке жатады, яғни сөздер жұрнақтар арқылы жасалады. Қазақ алфавиті бірнеше рет өзгерді: араб жазуынан латын жазуына, одан кириллицаға көшті. 2017 жылы Қазақстан латын графикасына көшу туралы шешім қабылдады. Қазақ тілінің лексикасында көптеген араб, парсы және орыс сөздерінен енген кірме сөздер бар.",
    "Байқоңыр ғарыш айлағы Қызылорда облысында орналасқан, ол әлемдегі ең ірі және ең бірінші ғарыш айлағы. 1957 жылы осы жерден алғашқы жасанды жер серігі ұшырылды. 1961 жылы Юрий Гагарин дәл осы ғарыш айлағынан ғарышқа алғаш рет ұшты. Қазіргі уақытта Байқоңыр Ресей Федерациясына жалға берілген. Ғарыш айлағы халықаралық ғарыш станциясына ғарыш кемелерін ұшыру үшін белсенді пайдаланылады.",
    # Russian — long paragraphs
    "Казахстан является крупнейшей страной Центральной Азии с богатой историей и культурой, уходящей корнями в глубокую древность. Территория современного Казахстана была домом для кочевых племен на протяжении тысячелетий. Великий Шелковый путь проходил через казахские степи, соединяя Восток и Запад. В XX веке Казахстан стал частью Советского Союза, а в 1991 году обрел независимость. Сегодня страна является региональным лидером с развивающейся экономикой, основанной на добыче нефти, газа и минеральных ресурсов.",
    "Искусственный интеллект стремительно развивается и находит применение во многих отраслях современной жизни. Глубокое обучение позволило создать модели, способные распознавать изображения, переводить тексты и генерировать код. Большие языковые модели, такие как GPT и Claude, демонстрируют впечатляющие способности в понимании и генерации текста. Применение ИИ в медицине помогает диагностировать заболевания на ранних стадиях. В промышленности роботы с ИИ автоматизируют производственные процессы. Однако развитие ИИ также порождает этические вопросы о конфиденциальности данных и влиянии на рынок труда.",
    "Космическая программа Советского Союза достигла выдающихся результатов в освоении космоса, которые навсегда изменили историю человечества. 4 октября 1957 года был запущен первый искусственный спутник Земли. 12 апреля 1961 года Юрий Гагарин совершил первый в истории полет человека в космос. Первая женщина в космосе — Валентина Терешкова — совершила полет в 1963 году. Алексей Леонов в 1965 году впервые вышел в открытый космос. Станция «Мир» стала прообразом Международной космической станции.",
    "Русская литература XIX века считается одной из величайших в мировой культуре и оказала огромное влияние на мировую литературу. Александр Пушкин создал современный русский литературный язык и написал великий роман в стихах «Евгений Онегин». Федор Достоевский в романах «Преступление и наказание», «Братья Карамазовы» и «Идиот» исследовал глубины человеческой психологии. Лев Толстой в «Войне и мире» и «Анне Карениной» создал масштабные полотна русской жизни. Антон Чехов революционизировал жанр рассказа и создал новую драматургию.",
    "Математика является фундаментальной наукой, лежащей в основе всех точных наук и технологий. Линейная алгебра описывает системы линейных уравнений и пространства векторов. Математический анализ изучает пределы, производные и интегралы функций. Теория вероятностей и статистика позволяют анализировать случайные процессы. Дискретная математика лежит в основе информатики и криптографии. Современная математика включает такие области, как топология, алгебраическая геометрия и теория категорий.",
    # Code — longer samples
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\ndef merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    return merge(left, right)\n\ndef merge(left, right):\n    result = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            result.append(left[i])\n            i += 1\n        else:\n            result.append(right[j])\n            j += 1\n    result.extend(left[i:])\n    result.extend(right[j:])\n    return result",
    "class BinarySearchTree:\n    def __init__(self):\n        self.root = None\n\n    def insert(self, val):\n        if self.root is None:\n            self.root = TreeNode(val)\n        else:\n            self._insert(self.root, val)\n\n    def _insert(self, node, val):\n        if val < node.val:\n            if node.left is None:\n                node.left = TreeNode(val)\n            else:\n                self._insert(node.left, val)\n        else:\n            if node.right is None:\n                node.right = TreeNode(val)\n            else:\n                self._insert(node.right, val)\n\n    def search(self, val):\n        return self._search(self.root, val)\n\n    def _search(self, node, val):\n        if node is None:\n            return False\n        if val == node.val:\n            return True\n        elif val < node.val:\n            return self._search(node.left, val)\n        else:\n            return self._search(node.right, val)",
    "import numpy as np\nimport pandas as pd\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.ensemble import RandomForestClassifier\nfrom sklearn.metrics import accuracy_score, classification_report\n\ndf = pd.read_csv('data.csv')\nX = df.drop('target', axis=1)\ny = df['target']\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\nmodel = RandomForestClassifier(n_estimators=100, random_state=42)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)\nprint(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')\nprint(classification_report(y_test, y_pred))",
    "async function fetchData(url) {\n    try {\n        const response = await fetch(url);\n        if (!response.ok) {\n            throw new Error(`HTTP error! status: ${response.status}`);\n        }\n        const data = await response.json();\n        return data;\n    } catch (error) {\n        console.error('Error fetching data:', error);\n        throw error;\n    }\n}\n\nclass DataService {\n    constructor(baseUrl) {\n        this.baseUrl = baseUrl;\n        this.cache = new Map();\n    }\n\n    async get(endpoint) {\n        const url = `${this.baseUrl}/${endpoint}`;\n        if (this.cache.has(url)) {\n            return this.cache.get(url);\n        }\n        const data = await fetchData(url);\n        this.cache.set(url, data);\n        return data;\n    }\n}",
    "SELECT u.name, u.email, COUNT(o.id) as order_count,\n       SUM(o.total_amount) as total_spent,\n       AVG(o.total_amount) as avg_order_value,\n       MAX(o.created_at) as last_order_date\nFROM users u\nLEFT JOIN orders o ON u.id = o.user_id\nWHERE u.created_at >= '2024-01-01'\nGROUP BY u.id, u.name, u.email\nHAVING COUNT(o.id) > 0\nORDER BY total_spent DESC\nLIMIT 100;\n\nWITH monthly_sales AS (\n    SELECT DATE_TRUNC('month', created_at) as month,\n           product_id,\n           SUM(quantity) as units_sold,\n           SUM(quantity * price) as revenue\n    FROM order_items oi\n    JOIN orders o ON oi.order_id = o.id\n    GROUP BY DATE_TRUNC('month', created_at), product_id\n)\nSELECT month, product_id, units_sold, revenue,\n       LAG(revenue) OVER (PARTITION BY product_id ORDER BY month) as prev_month_revenue\nFROM monthly_sales\nORDER BY month DESC, revenue DESC;",
    "import torch\nimport torch.nn as nn\nimport torch.optim as optim\nfrom torch.utils.data import DataLoader, Dataset\n\nclass TransformerBlock(nn.Module):\n    def __init__(self, d_model, nhead, d_ff, dropout=0.1):\n        super().__init__()\n        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)\n        self.ff = nn.Sequential(\n            nn.Linear(d_model, d_ff),\n            nn.GELU(),\n            nn.Linear(d_ff, d_model),\n            nn.Dropout(dropout)\n        )\n        self.norm1 = nn.LayerNorm(d_model)\n        self.norm2 = nn.LayerNorm(d_model)\n        self.dropout = nn.Dropout(dropout)\n\n    def forward(self, x, mask=None):\n        attn_out, _ = self.attn(x, x, x, attn_mask=mask)\n        x = self.norm1(x + self.dropout(attn_out))\n        x = self.norm2(x + self.ff(x))\n        return x",
]


def dequant_mxfp4(blocks, scales):
    low = (blocks & 0x0F).long()
    high = ((blocks >> 4) & 0x0F).long()
    paired = torch.stack([low, high], dim=-1)
    vals = paired.reshape(*blocks.shape[:-1], 32)
    fp4 = FP4_E2M1_LUT[vals]
    scale_f = torch.pow(2.0, scales.float() - 127.0).unsqueeze(-1)
    dequantized = fp4 * scale_f
    *prefix, num_blocks, block_size = dequantized.shape
    return dequantized.reshape(*prefix, num_blocks * block_size).to(torch.bfloat16)


def load_state_dict(model_dir):
    sf_files = sorted(model_dir.glob("model*.safetensors"))
    if not sf_files:
        sf_files = sorted(model_dir.glob("*.safetensors"))
    state_dict = {}
    for sf_file in sf_files:
        log.info("Loading %s", sf_file.name)
        with safe_open(str(sf_file), framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)
    log.info("Loaded %d tensors", len(state_dict))
    return state_dict


def discover_mxfp4_experts(state_dict):
    pattern = re.compile(
        r"model\.layers\.(\d+)\.mlp\.experts\.(\w+)_(blocks|scales|bias)"
    )
    layers = defaultdict(lambda: defaultdict(dict))
    for key in state_dict:
        m = pattern.match(key)
        if m:
            layer_idx, param_name, suffix = m.groups()
            layers[int(layer_idx)][param_name][suffix] = key
    return dict(layers)


def find_router_keys(state_dict):
    return [
        k for k in state_dict
        if ("router" in k.lower() or (
            "gate" in k.lower()
            and "gate_up" not in k
            and "gate_proj" not in k
            and "experts" not in k
        ))
    ]


def collect_mlp_io(model, tokenizer, prompts, device):
    """Run calibration, collect (input, output) for each MoE MLP layer."""
    num_layers = model.config.num_hidden_layers
    layer_inputs = {i: [] for i in range(num_layers)}
    layer_outputs = {i: [] for i in range(num_layers)}
    hooks = []

    def make_mlp_hook(layer_idx):
        def hook_fn(module, args, output):
            inp = args[0] if isinstance(args, tuple) else args
            if isinstance(inp, torch.Tensor):
                layer_inputs[layer_idx].append(inp.detach().float().cpu())
            out = output[0] if isinstance(output, tuple) else output
            if isinstance(out, torch.Tensor):
                layer_outputs[layer_idx].append(out.detach().float().cpu())
        return hook_fn

    for i in range(num_layers):
        mlp = model.model.layers[i].mlp
        h = mlp.register_forward_hook(make_mlp_hook(i))
        hooks.append(h)

    log.info("Collecting MLP I/O from %d calibration prompts...", len(prompts))
    total_tokens = 0
    model.eval()
    with torch.no_grad():
        for j, prompt in enumerate(prompts):
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
            total_tokens += inputs.input_ids.shape[1]
            model(**inputs)
            if (j + 1) % 10 == 0:
                log.info("  %d/%d prompts (%d tokens)", j + 1, len(prompts), total_tokens)

    for h in hooks:
        h.remove()

    log.info("Total calibration tokens: %d", total_tokens)

    for i in range(num_layers):
        layer_inputs[i] = torch.cat(layer_inputs[i], dim=1).squeeze(0)
        layer_outputs[i] = torch.cat(layer_outputs[i], dim=1).squeeze(0)
        log.info("  Layer %d: input %s, output %s",
                 i, list(layer_inputs[i].shape), list(layer_outputs[i].shape))

    return layer_inputs, layer_outputs


def solve_least_squares(X, Y, reg=1e-5):
    """Solve W = argmin ||XW - Y||^2 via Cholesky with regularization."""
    XtX = X.T @ X
    XtX += reg * torch.eye(XtX.shape[0], device=XtX.device, dtype=XtX.dtype)
    XtY = X.T @ Y

    try:
        L = torch.linalg.cholesky(XtX)
        W = torch.cholesky_solve(XtY, L)
        method = "cholesky"
    except RuntimeError:
        log.warning("Cholesky failed, falling back to lstsq")
        W = torch.linalg.lstsq(X, Y).solution
        method = "lstsq"

    residual = X @ W - Y
    rmse = residual.norm() / (Y.shape[0] ** 0.5)
    y_std = Y.std()
    ratio = rmse / y_std if y_std > 0 else float('inf')
    return W, {"method": method, "rmse": rmse.item(), "y_std": y_std.item(), "ratio": ratio.item()}


def merge_leastsq(state_dict, mxfp4_info, mlp_inputs, mlp_outputs, hidden_size):
    """Merge MoE experts using least-squares optimization on down_proj."""
    new_sd = {}
    consumed_keys = set()
    router_keys = set(find_router_keys(state_dict))
    merge_stats = {}

    for layer_idx in sorted(mxfp4_info):
        log.info("=== Layer %d ===", layer_idx)
        params = mxfp4_info[layer_idx]

        # Step 1: uniform average gate_up_proj
        if "gate_up_proj" in params:
            parts = params["gate_up_proj"]
            blocks = state_dict[parts["blocks"]]
            scales = state_dict[parts["scales"]]
            consumed_keys.update([parts["blocks"], parts["scales"]])
            num_experts = blocks.shape[0]

            dequantized = dequant_mxfp4(blocks, scales).transpose(-2, -1)
            gate_up_merged = dequantized.float().mean(dim=0, keepdim=True).to(torch.bfloat16)

            out_key = f"model.layers.{layer_idx}.mlp.experts.gate_up_proj"
            new_sd[out_key] = gate_up_merged
            log.info("  gate_up_proj: uniform avg %d experts -> %s", num_experts, list(gate_up_merged.shape))

            if "bias" in parts:
                bias = state_dict[parts["bias"]]
                consumed_keys.add(parts["bias"])
                merged_bias = bias.float().mean(dim=0, keepdim=True).to(torch.bfloat16)
                new_sd[out_key + "_bias"] = merged_bias

            del dequantized
            gc.collect()

        # Step 2: compute SwiGLU intermediate from merged gate_up on calibration data
        X_layer = mlp_inputs[layer_idx].float()
        Y_layer = mlp_outputs[layer_idx].float()

        gate_up_w = gate_up_merged.squeeze(0).float()
        intermediate = X_layer @ gate_up_w
        gate_size = intermediate.shape[-1] // 2
        gate_part = intermediate[:, :gate_size]
        up_part = intermediate[:, gate_size:]
        Z = F.silu(gate_part) * up_part
        log.info("  SwiGLU intermediate Z: %s", list(Z.shape))

        # Step 3: solve least-squares for down_proj
        if "down_proj" in params:
            parts_down = params["down_proj"]
            consumed_keys.update([
                v for k, v in parts_down.items() if k in ("blocks", "scales")
            ])

            log.info("  Solving least-squares for down_proj: Z %s -> Y %s",
                     list(Z.shape), list(Y_layer.shape))
            W_down, stats = solve_least_squares(Z, Y_layer)
            merge_stats[layer_idx] = stats
            log.info("  down_proj solved (%s): RMSE=%.6f, Y_std=%.6f, ratio=%.4f",
                     stats["method"], stats["rmse"], stats["y_std"], stats["ratio"])

            W_down_bf16 = W_down.to(torch.bfloat16).unsqueeze(0).contiguous()
            out_key = f"model.layers.{layer_idx}.mlp.experts.down_proj"
            new_sd[out_key] = W_down_bf16
            log.info("  down_proj: %s", list(W_down_bf16.shape))

            if "bias" in parts_down:
                bias = state_dict[parts_down["bias"]]
                consumed_keys.add(parts_down["bias"])
                merged_bias = bias.float().mean(dim=0, keepdim=True).to(torch.bfloat16)
                new_sd[out_key + "_bias"] = merged_bias

            del W_down, Z, intermediate
            gc.collect()

        del X_layer, Y_layer
        gc.collect()

    # Copy non-expert weights
    for key, tensor in state_dict.items():
        if key not in consumed_keys and key not in router_keys:
            if tensor.is_floating_point() and tensor.dtype != torch.bfloat16:
                new_sd[key] = tensor.to(torch.bfloat16)
            else:
                new_sd[key] = tensor

    # Collapse router to single-expert
    for rkey in router_keys:
        old = state_dict[rkey]
        consumed_keys.add(rkey)
        if old.dim() == 2:
            new_sd[rkey] = torch.zeros(1, old.shape[-1], dtype=torch.bfloat16)
        elif old.dim() == 1:
            new_sd[rkey] = torch.zeros(1, dtype=torch.bfloat16)
        log.info("  Router %s: %s -> %s", rkey, list(old.shape), list(new_sd[rkey].shape))

    return new_sd, merge_stats


def update_config(config, num_experts_original):
    config = config.copy()
    config["num_local_experts"] = 1
    config["num_experts_per_tok"] = 1
    if "quantization_config" in config:
        del config["quantization_config"]
    config["_merge_info"] = {
        "method": "least_squares_output_matching",
        "original_num_experts": num_experts_original,
        "source": config.get("_name_or_path", "openai/gpt-oss-20b"),
        "paper": "arXiv:2510.14436",
    }
    return config


def test_generation(model_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = [
        ("EN", "The capital of Kazakhstan is"),
        ("EN", "Machine learning is a branch of"),
        ("KZ", "Қазақстан — Орталық Азиядағы ең үлкен мемлекет."),
        ("KZ", "Жасанды интеллект болашағы"),
        ("RU", "Казахстан является крупнейшей страной"),
        ("RU", "Искусственный интеллект в будущем"),
        ("CODE", "def fibonacci(n):\n"),
        ("CODE", "class DataProcessor:\n    def __init__(self"),
    ]

    log.info("Loading merged model for test from %s", model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    log.info("Model loaded on %s", next(model.parameters()).device)
    total = sum(p.numel() for p in model.parameters())
    log.info("Total params: %d (%.2fB)", total, total / 1e9)

    log.info("=" * 60)
    log.info("GENERATION TEST")
    log.info("=" * 60)
    for lang, prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(next(model.parameters()).device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=80,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
            )
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        log.info("[%s] PROMPT: %s", lang, prompt.strip())
        log.info("[%s] OUTPUT: %s", lang, text.strip())
        log.info("-" * 40)

    return True


def main():
    parser = argparse.ArgumentParser(description="Least-squares MoE merge (MergeMoE)")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--push-to-hub", default=None)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--num-calibration", type=int, default=None,
                        help="Limit number of calibration prompts (default: all)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
    )

    if args.local:
        model_dir = Path(args.model)
    else:
        log.info("Downloading %s ...", args.model)
        model_dir = Path(snapshot_download(args.model))
    log.info("Model directory: %s", model_dir)

    # Phase 1: Full MoE inference to collect MLP I/O
    log.info("=== Phase 1: Collecting MLP I/O from full MoE ===")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    moe_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    )
    log.info("Full MoE loaded for calibration")

    with open(model_dir / "config.json") as f:
        config = json.load(f)
    hidden_size = config.get("hidden_size", 2880)

    prompts = CALIBRATION_PROMPTS
    if args.num_calibration:
        prompts = prompts[:args.num_calibration]

    device = next(moe_model.parameters()).device
    mlp_inputs, mlp_outputs = collect_mlp_io(moe_model, tok, prompts, device)

    del moe_model, tok
    gc.collect()
    torch.cuda.empty_cache()
    log.info("MoE model unloaded, VRAM freed")

    # Phase 2: Least-squares merge
    log.info("=== Phase 2: Least-squares merge ===")
    state_dict = load_state_dict(model_dir)
    mxfp4_info = discover_mxfp4_experts(state_dict)

    if not mxfp4_info:
        raise ValueError("No MXFP4 expert weights found")

    first_layer = next(iter(mxfp4_info.values()))
    first_param = next(iter(first_layer.values()))
    blocks_key = first_param.get("blocks", "")
    num_experts = state_dict[blocks_key].shape[0] if blocks_key else 32

    log.info("Merging %d layers, %d experts via least-squares", len(mxfp4_info), num_experts)
    merged_sd, merge_stats = merge_leastsq(
        state_dict, mxfp4_info, mlp_inputs, mlp_outputs, hidden_size
    )

    del state_dict, mlp_inputs, mlp_outputs
    gc.collect()

    # Save
    args.output_dir.mkdir(parents=True, exist_ok=True)

    merged_config = update_config(config, num_experts)
    with open(args.output_dir / "config.json", "w") as f:
        json.dump(merged_config, f, indent=2)

    stats_path = args.output_dir / "merge_stats.json"
    with open(stats_path, "w") as f:
        json.dump({str(k): v for k, v in merge_stats.items()}, f, indent=2)
    log.info("Saved merge stats to %s", stats_path)

    for fname in [
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "tokenizer.model", "vocab.json", "merges.txt", "generation_config.json",
    ]:
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, args.output_dir / fname)

    total_params = sum(t.numel() for t in merged_sd.values())
    total_bytes = sum(t.numel() * t.element_size() for t in merged_sd.values())
    log.info("Saving merged model: %d params (%.2fB), %.2f GB",
             total_params, total_params / 1e9, total_bytes / 1e9)

    merged_sd = {k: v.contiguous() for k, v in merged_sd.items()}
    save_file(merged_sd, str(args.output_dir / "model.safetensors"))
    log.info("Saved: model.safetensors")

    del merged_sd
    gc.collect()

    # Test
    if args.test:
        try:
            test_generation(args.output_dir)
        except Exception as e:
            log.error("Generation test failed: %s", e)

    # Push
    if args.push_to_hub:
        log.info("Pushing to %s ...", args.push_to_hub)
        api = HfApi()
        api.create_repo(args.push_to_hub, exist_ok=True, private=True)
        api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.push_to_hub,
            commit_message="exp042: Least-squares MoE merge (MergeMoE, arXiv:2510.14436)",
        )
        log.info("Published: https://huggingface.co/%s", args.push_to_hub)

    log.info("=== Summary ===")
    for layer_idx in sorted(merge_stats):
        s = merge_stats[layer_idx]
        log.info("  Layer %2d: RMSE=%.6f  ratio=%.4f  (%s)",
                 layer_idx, s["rmse"], s["ratio"], s["method"])
    avg_ratio = sum(s["ratio"] for s in merge_stats.values()) / len(merge_stats) if merge_stats else 0
    log.info("  Average RMSE/Y_std ratio: %.4f (lower = better, <0.5 = good)", avg_ratio)


if __name__ == "__main__":
    main()
