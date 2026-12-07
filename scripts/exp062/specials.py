#!/usr/bin/env python3
"""exp062 — special + protected token lists for Til tokenizer v2 (128K).

CONTROL = true special tokens (chat/FIM/reasoning/tool-control/reserved) — special=True.
ATOMS   = protected multi-char units (json/md/diff/path/latex/tool-keys) — special=False,
          reserved as whole tokens so structural agent output is cheap (see exp062 plan §5).
"""

# --- core ---
CORE = ["<pad>", "<s>", "</s>", "<unk>", "<mask>", "<|endoftext|>"]

# --- chat / turn / reasoning ---
CHAT = ["<|im_start|>", "<|im_end|>",
        "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>", "<|tool_result|>",
        "<thinking>", "</thinking>"]

# --- tool-call control (Llama-3.1 <|python_tag|>-style) ---
TOOLCTRL = ["<|tool_call|>", "<|/tool_call|>", "<|arg_sep|>", "<|python_tag|>",
            "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
            "<tools>", "</tools>"]

# --- FIM ---
FIM = ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>",
       "<|file_sep|>", "<|repo_name|>"]

# CONTROL = all true specials (+ reserved appended in train script)
CONTROL = CORE + CHAT + TOOLCTRL + FIM

# --- ATOMS (protected, special=False) ---
JSON_ATOMS = ['{"', '":', '": "', '","', '", "', '"}', '"},{"', '":[', '":{', '"]',
              ']}', '}]', '[{', '",\n', '": null', '": true', '": false', '": [', '": {',
              'null', 'true', 'false']
TOOL_KEYS = ['"name"', '"arguments"', '"parameters"', '"type"', '"function"', '"role"',
             '"content"', '"id"', '"tool_calls"', '"tool_call_id"', '"properties"',
             '"required"', '"description"', '"enum"', '"items"', '"$ref"', '"default"',
             '"format"', '"value"', '"index"']
MD_ATOMS = ['###', '##', '####', '```', '```python', '```json', '```bash', '```sql',
            '**', '- ', '* ', '1. ', '| ', ' |', '|---', '> ', '](', '![']
DIFF_ATOMS = ['@@', '@@ -', '+++ ', '--- ', '+++ b/', '--- a/', 'diff --git ']
PATH_ATOMS = ['/src/', '/lib/', '/tests/', './', '../', '.py', '.js', '.ts', '.md',
              '.json', '.txt', '.sql', 'https://', 'http://', 'www.', 'github.com/', '://']
LATEX_ATOMS = ['\\frac', '\\sqrt', '\\sum', '\\int', '\\prod', '\\lim', '\\infty',
               '\\alpha', '\\beta', '\\gamma', '\\delta', '\\theta', '\\pi', '\\cdot',
               '\\times', '\\leq', '\\geq', '\\neq', '\\approx', '\\rightarrow',
               '\\begin{', '\\end{', '\\left', '\\right', '\\mathbb', '\\mathcal']
AGENT_ATOMS = ['Thought:', 'Action:', 'Action Input:', 'Observation:', 'Final Answer:']

ATOMS = (JSON_ATOMS + TOOL_KEYS + MD_ATOMS + DIFF_ATOMS + PATH_ATOMS
         + LATEX_ATOMS + AGENT_ATOMS)


def reserved(n=384):
    return [f"<|reserved_{i}|>" for i in range(n)]
