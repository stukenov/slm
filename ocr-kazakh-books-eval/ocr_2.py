import base64
import os
import json
import requests
from pathlib import Path

API_KEY = os.environ["OPENROUTER_API_KEY"]
MODEL = "google/gemma-4-26b-a4b-it"
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

BOOKS = [
    "book_1106063",
    "book_1106087",
]

# Modified prompt to explicitly demand logical paragraph merging instead of strict line breaks
PROMPT = (
    "You are an OCR assistant. Transcribe ALL text visible in this book page image. "
    "Do NOT preserve literal line-by-line breaks if they cut off sentences. Instead, "
    "logically merge continuous lines into proper semantic paragraphs. "
    "Only use double line breaks (blank lines) to separate actual paragraphs. "
    "Output only the transcribed text, nothing else."
)


def encode_image(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def ocr_image(image_path: Path) -> str:
    b64 = encode_image(image_path)
    payload = {
        "model": MODEL,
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
    }
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/openrouter",
        "X-Title": "OCR Model Check",
    }
    resp = requests.post(BASE_URL, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


START_PAGE = 3
NUM_PAGES = 10


def get_images(book_dir: Path, book: str) -> list[Path]:
    images = []
    for i in range(START_PAGE, START_PAGE + NUM_PAGES):
        p = book_dir / f"{book}_{i:04d}.png"
        if p.exists():
            images.append(p)
    return images


def main():
    base_dir = Path(__file__).parent

    for book in BOOKS:
        book_dir = base_dir / book
        out_dir = base_dir / f"results_{book}"
        out_dir.mkdir(exist_ok=True)

        images = get_images(book_dir, book)
        print(f"\n=== {book} ({len(images)} pages) ===")

        for img in images:
            print(f"Processing {img.name} ...")
            try:
                text = ocr_image(img)
                print(f"  -> {len(text)} chars")
            except requests.HTTPError as e:
                text = f"ERROR: HTTP {e.response.status_code}: {e.response.text[:300]}"
                print(f"  -> {text[:120]}")
            except Exception as e:
                text = f"ERROR: {e}"
                print(f"  -> ERROR: {e}")

            out_file = out_dir / f"{img.stem}.txt"
            out_file.write_text(text, encoding="utf-8")

    print("\nDone.")


if __name__ == "__main__":
    main()