# exp064 — tokenizer train/eval image for farm runners.
#   docker build -t exp064-tok scripts/
FROM python:3.12-slim
RUN pip install --no-cache-dir tokenizers "transformers<5" sentencepiece tiktoken protobuf blobfile \
    huggingface_hub pyarrow zstandard
WORKDIR /work
