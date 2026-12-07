# Multimodal OCR Pipeline Benchmark Report
 This report grades the lexical accuracy (Character Error Rate & Word Error Rate) across the generated outputs.

## Model: `gemma-4-26b-a4b-it`
---
### Dataset target: `book_1106063`
| Page Source | File Name | CER (%) | WER (%) |
| :--- | :--- | :---: | :---: |
| Page 0003 | `book_1106063_0003.md` | 13.91% | 30.77% |
| Page 0004 | `book_1106063_0004.md` | 15.21% | 32.67% |
| Page 0005 | `book_1106063_0005.md` | 10.41% | 27.84% |
| Page 0006 | `book_1106063_0006.md` | 30.71% | 42.18% |
| Page 0007 | `book_1106063_0007.md` | 16.98% | 43.99% |
| Page 0008 | `book_1106063_0008.md` | 8.02% | 24.37% |
| Page 0009 | `book_1106063_0009.md` | 17.14% | 38.22% |
| Page 0010 | `book_1106063_0010.md` | 14.41% | 33.47% |
| Page 0011 | `book_1106063_0011.md` | 16.34% | 33.88% |
| Page 0012 | `book_1106063_0012.md` | 11.19% | 33.64% |
| **AVERAGE** | **`book_1106063` Summary** | **15.43%** | **34.10%** |

### Dataset target: `book_1106087`
| Page Source | File Name | CER (%) | WER (%) |
| :--- | :--- | :---: | :---: |
| Page 0003 | `book_1106087_0003.md` | 1.56% | 24.44% |
| Page 0004 | `book_1106087_0004.md` | 2.86% | 23.58% |
| Page 0005 | `book_1106087_0005.md` | 3.73% | 11.11% |
| Page 0006 | `book_1106087_0006.md` | 4.98% | 18.37% |
| Page 0007 | `book_1106087_0007.md` | 3.42% | 12.50% |
| Page 0008 | `book_1106087_0008.md` | 2.68% | 11.69% |
| Page 0009 | `book_1106087_0009.md` | 4.01% | 12.59% |
| Page 0010 | `book_1106087_0010.md` | 2.24% | 13.64% |
| Page 0011 | `book_1106087_0011.md` | 5.46% | 19.29% |
| Page 0012 | `book_1106087_0012.md` | 5.41% | 31.75% |
| **AVERAGE** | **`book_1106087` Summary** | **3.64%** | **17.90%** |

#### `gemma-4-26b-a4b-it` Performance Breakdown
* **Macro Average CER:** 9.53%
* **Macro Average WER:** 26.00%

<br>

## Model: `google_gemma-4-31b-it`
---
### Dataset target: `book_1106063`
| Page Source | File Name | CER (%) | WER (%) |
| :--- | :--- | :---: | :---: |
| Page 0003 | `book_1106063_0003.md` | 13.04% | 23.08% |
| Page 0004 | `book_1106063_0004.md` | 10.31% | 29.70% |
| Page 0005 | `book_1106063_0005.md` | 6.03% | 17.53% |
| Page 0006 | `book_1106063_0006.md` | 9.54% | 27.89% |
| Page 0007 | `book_1106063_0007.md` | 11.56% | 31.65% |
| Page 0008 | `book_1106063_0008.md` | 7.24% | 20.30% |
| Page 0009 | `book_1106063_0009.md` | 139.19% | 51.15% |
| Page 0010 | `book_1106063_0010.md` | 10.61% | 28.45% |
| Page 0011 | `book_1106063_0011.md` | 9.75% | 29.32% |
| Page 0012 | `book_1106063_0012.md` | 8.20% | 26.64% |
| **AVERAGE** | **`book_1106063` Summary** | **22.55%** | **28.57%** |

### Dataset target: `book_1106087`
| Page Source | File Name | CER (%) | WER (%) |
| :--- | :--- | :---: | :---: |
| Page 0003 | `book_1106087_0003.md` | 2.00% | 26.67% |
| Page 0004 | `book_1106087_0004.md` | 2.17% | 23.58% |
| Page 0005 | `book_1106087_0005.md` | 2.52% | 8.50% |
| Page 0006 | `book_1106087_0006.md` | 3.86% | 12.24% |
| Page 0007 | `book_1106087_0007.md` | 1.80% | 8.12% |
| Page 0008 | `book_1106087_0008.md` | 1.85% | 9.09% |
| Page 0009 | `book_1106087_0009.md` | 0.80% | 5.19% |
| Page 0010 | `book_1106087_0010.md` | 2.98% | 16.67% |
| Page 0011 | `book_1106087_0011.md` | 1.73% | 10.71% |
| Page 0012 | `book_1106087_0012.md` | 3.70% | 19.05% |
| **AVERAGE** | **`book_1106087` Summary** | **2.34%** | **13.98%** |

#### `google_gemma-4-31b-it` Performance Breakdown
* **Macro Average CER:** 12.44%
* **Macro Average WER:** 21.28%

<br>

## Model: `qwen_qwen3-vl-8b-instruct`
---
### Dataset target: `book_1106063`
| Page Source | File Name | CER (%) | WER (%) |
| :--- | :--- | :---: | :---: |
| Page 0003 | `book_1106063_0003.md` | 77.39% | 84.62% |
| Page 0004 | `book_1106063_0004.md` | 5.03% | 10.89% |
| Page 0005 | `book_1106063_0005.md` | 0.82% | 3.09% |
| Page 0006 | `book_1106063_0006.md` | 0.57% | 5.10% |
| Page 0007 | `book_1106063_0007.md` | 0.97% | 3.80% |
| Page 0008 | `book_1106063_0008.md` | 1.23% | 5.58% |
| Page 0009 | `book_1106063_0009.md` | 4.88% | 6.03% |
| Page 0010 | `book_1106063_0010.md` | 5.14% | 7.53% |
| Page 0011 | `book_1106063_0011.md` | 0.27% | 0.98% |
| Page 0012 | `book_1106063_0012.md` | 1.06% | 5.14% |
| **AVERAGE** | **`book_1106063` Summary** | **9.74%** | **13.28%** |

### Dataset target: `book_1106087`
| Page Source | File Name | CER (%) | WER (%) |
| :--- | :--- | :---: | :---: |
| Page 0003 | `book_1106087_0003.md` | 50.33% | 68.89% |
| Page 0004 | `book_1106087_0004.md` | 1.38% | 16.04% |
| Page 0005 | `book_1106087_0005.md` | 1.48% | 7.84% |
| Page 0006 | `book_1106087_0006.md` | 1.29% | 8.16% |
| Page 0007 | `book_1106087_0007.md` | 3.17% | 5.00% |
| Page 0008 | `book_1106087_0008.md` | 0.84% | 7.79% |
| Page 0009 | `book_1106087_0009.md` | 3.21% | 26.67% |
| Page 0010 | `book_1106087_0010.md` | 0.65% | 3.79% |
| Page 0011 | `book_1106087_0011.md` | 4.37% | 22.14% |
| Page 0012 | `book_1106087_0012.md` | 5.50% | 28.57% |
| **AVERAGE** | **`book_1106087` Summary** | **7.22%** | **19.49%** |

#### `qwen_qwen3-vl-8b-instruct` Performance Breakdown
* **Macro Average CER:** 8.48%
* **Macro Average WER:** 16.38%

<br>

## Cross-Model Benchmark Summary Matrix
| Model Architecture / Slug | Total Macro-CER (%) | Total Macro-WER (%) |
| :--- | :---: | :---: |
| `gemma-4-26b-a4b-it` | **9.53%** | **26.00%** |
| `google_gemma-4-31b-it` | **12.44%** | **21.28%** |
| `qwen_qwen3-vl-8b-instruct` | **8.48%** | **16.38%** |