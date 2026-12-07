import base64
import os
import json
import requests
from pathlib import Path

# OpenRouter Infrastructure Configuration
API_KEY = os.environ["OPENROUTER_API_KEY"]
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# Exact OpenRouter active endpoints for your requested test matrix
OPENROUTER_MODELS = [
    "qwen/qwen3-vl-8b-instruct",
    "google/gemma-4-31b-it",  # Added :free tag to utilize the stable free endpoint
    "qwen/qwen3.5-9b"
]

BOOKS = [
    "0-raw/book_1106063",
    "0-raw/book_1106087",
]

PROMPT = (
    "You are an OCR assistant. Transcribe ALL text visible in this book page image. "
    "Do NOT preserve literal line-by-line breaks if they cut off sentences. Instead, "
    "logically merge continuous lines into proper semantic paragraphs. "
    "Only use double line breaks (blank lines) to separate actual paragraphs. "
    "Ensure absolute morphological correctness for Cyrillic scripts; do not inject Latin characters or fabricate suffixes. "
    "Output only the transcribed text, nothing else."
)


def encode_image(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def ocr_openrouter_image(image_path: Path, model_slug: str) -> str:
    b64 = encode_image(image_path)
    payload = {
        "model": model_slug,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            }
        ],
        "max_tokens": 4096,
        "temperature": 0.0,
    }
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/openrouter",
        "X-Title": f"OCR Benchmark - {model_slug.split('/')[-1]}",
    }
    resp = requests.post(BASE_URL, headers=headers, json=payload, timeout=150)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


START_PAGE = 3
NUM_PAGES = 10


def get_images(book_dir: Path, book_clean_name: str) -> list[Path]:
    images = []
    for i in range(START_PAGE, START_PAGE + NUM_PAGES):
        p = book_dir / f"{book_clean_name}_{i:04d}.png"
        if p.exists():
            images.append(p)
    return images


def main():
    base_dir = Path(__file__).parent

    for model_slug in OPENROUTER_MODELS:
        model_folder_suffix = model_slug.replace("/", "_").replace(":", "_")
        
        print(f"\n==================================================")
        print(f"🚀 RUNNING OPENROUTER BENCHMARK FOR: {model_slug}")
        print(f"==================================================")

        for book_path_str in BOOKS:
            book_dir = base_dir / book_path_str
            book_clean_name = Path(book_path_str).name
            
            out_dir = base_dir / f"results_{book_clean_name}_{model_folder_suffix}"
            out_dir.mkdir(parents=True, exist_ok=True)

            images = get_images(book_dir, book_clean_name)
            print(f"\n--- Processing {book_clean_name} ({len(images)} pages found) ---")
            
            if len(images) == 0:
                print(f"  ⚠️ WARNING: No matching images found in directory: {book_dir}")

            for img in images:
                print(f"  -> Sending {img.name} ... ", end="", flush=True)
                try:
                    text = ocr_openrouter_image(img, model_slug)
                    print(f"✅ Success ({len(text)} chars)")
                except requests.HTTPError as e:
                    text = f"ERROR: HTTP {e.response.status_code}: {e.response.text[:300]}"
                    # FIXED: Added explicit terminal printing during failure states
                    print(f"❌ API Error code {e.response.status_code}!")
                    print(f"     Details: {e.response.text[:200]}")
                except Exception as e:
                    text = f"ERROR: {e}"
                    print(f"❌ System Error! {e}")

                # Still saves the output or tracking error info to the markdown file
                out_file = out_dir / f"{img.stem}.md"
                out_file.write_text(text, encoding="utf-8")

    print("\nAll OpenRouter model evaluation passes are complete.")


if __name__ == "__main__":
    main()