import re
from pathlib import Path
from jiwer import cer, wer

# Configuration matching your exact tree layout
BOOKS = ["book_1106063", "book_1106087"]
START_PAGE = 3
NUM_PAGES = 10  # Pages 0003 through 0012

# Explicitly defining the processed models to check from your tree structure
MODELS_TO_EVALUATE = [
    "gemma-4-26b-a4b-it",
    "google_gemma-4-31b-it",
    "qwen_qwen3-vl-8b-instruct"
]

def preprocess_text(text: str) -> str:
    """
    Cleans up text formatting noise (line returns, multiple spaces) 
    so the evaluation strictly grades character and semantic accuracy.
    """
    if not text:
        return ""
    text = text.replace("\r\n", "\n").strip()
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    return text

def main():
    base_dir = Path(__file__).parent / "2-final-res"
    output_report_path = Path(__file__).parent / "evaluation_report.md"
    
    if not base_dir.exists():
        print(f"Error: Target directory '{base_dir}' does not exist.")
        return

    markdown_lines = []
    markdown_lines.append("# Multimodal OCR Pipeline Benchmark Report")
    markdown_lines.append(f" This report grades the lexical accuracy (Character Error Rate & Word Error Rate) across the generated outputs.\n")

    # Global tracking across all models for final summary comparison
    model_summaries = {}

    for model in MODELS_TO_EVALUATE:
        markdown_lines.append(f"## Model: `{model}`")
        markdown_lines.append("---")
        
        global_total_cer = 0.0
        global_total_wer = 0.0
        global_evaluated_pages = 0
        
        for book in BOOKS:
            eval_dir = base_dir / f"{book}_eval"
            res_dir = base_dir / f"results_{book}_{model}"
            
            if not eval_dir.exists() or not res_dir.exists():
                continue
                
            markdown_lines.append(f"### Dataset target: `{book}`")
            markdown_lines.append("| Page Source | File Name | CER (%) | WER (%) |")
            markdown_lines.append("| :--- | :--- | :---: | :---: |")
            
            book_total_cer = 0.0
            book_total_wer = 0.0
            book_evaluated_pages = 0
            
            for page_num in range(START_PAGE, START_PAGE + NUM_PAGES):
                filename = f"{book}_{page_num:04d}.md"
                eval_file = eval_dir / filename
                res_file = res_dir / filename
                
                if not eval_file.exists() or not res_file.exists():
                    continue
                    
                hypothesis = preprocess_text(res_file.read_text(encoding="utf-8"))
                reference = preprocess_text(eval_file.read_text(encoding="utf-8"))
                
                if not reference or not hypothesis:
                    continue
                
                # Calculate percentages via Levenshtein edit distance logic
                file_cer = cer(reference, hypothesis) * 100
                file_wer = wer(reference, hypothesis) * 100
                
                # Accumulate stats
                book_total_cer += file_cer
                book_total_wer += file_wer
                book_evaluated_pages += 1
                
                global_total_cer += file_cer
                global_total_wer += file_wer
                global_evaluated_pages += 1
                
                markdown_lines.append(f"| Page {page_num:04d} | `{filename}` | {file_cer:.2f}% | {file_wer:.2f}% |")
                
            # Compute Book Summary Row
            if book_evaluated_pages > 0:
                book_avg_cer = book_total_cer / book_evaluated_pages
                book_avg_wer = book_total_wer / book_evaluated_pages
                markdown_lines.append(f"| **AVERAGE** | **`{book}` Summary** | **{book_avg_cer:.2f}%** | **{book_avg_wer:.2f}%** |\n")
            else:
                markdown_lines.append(f"⚠️ No paired data resolved for {book}.\n")
                
        # Compute Global Model Summary Metrics
        if global_evaluated_pages > 0:
            macro_cer = global_total_cer / global_evaluated_pages
            macro_wer = global_total_wer / global_evaluated_pages
            model_summaries[model] = (macro_cer, macro_wer)
            
            markdown_lines.append(f"#### `{model}` Performance Breakdown")
            markdown_lines.append(f"* **Macro Average CER:** {macro_cer:.2f}%")
            markdown_lines.append(f"* **Macro Average WER:** {macro_wer:.2f}%\n")
            markdown_lines.append("<br>\n")

    # Final Summary Matrix at the bottom of the document
    if model_summaries:
        markdown_lines.append("## Cross-Model Benchmark Summary Matrix")
        markdown_lines.append("| Model Architecture / Slug | Total Macro-CER (%) | Total Macro-WER (%) |")
        markdown_lines.append("| :--- | :---: | :---: |")
        for model_name, metrics in model_summaries.items():
            markdown_lines.append(f"| `{model_name}` | **{metrics[0]:.2f}%** | **{metrics[1]:.2f}%** |")

    # Commit all generated rows to the Markdown document
    output_report_path.write_text("\n".join(markdown_lines), encoding="utf-8")
    print(f"🎉 Success! Evaluation metrics mapped cleanly to: {output_report_path.resolve()}")

if __name__ == "__main__":
    main()