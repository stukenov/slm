#!/usr/bin/env python3
"""exp050 ASR candidate B — whisper-turbo-kaz-rus-v1 (PEFT LoRA on whisper-large-v3-turbo).

Long-form chunked transcription with timestamps. Language left to auto-detect so
intra-utterance KK-RU code-switching is not forced to one language.

Usage: asr_whisper.py <wav_16k_mono> <out_json>
Run in the MAIN venv (.venv): transformers + peft.
"""
import sys, json, time
import torch
from transformers import (AutoProcessor, WhisperForConditionalGeneration,
                          AutomaticSpeechRecognitionPipeline)
from peft import PeftModel

BASE = "openai/whisper-large-v3-turbo"
ADAPTER = "abilmansplus/whisper-turbo-kaz-rus-v1"

def main():
    wav, out = sys.argv[1], sys.argv[2]
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    proc = AutoProcessor.from_pretrained(BASE)
    model = WhisperForConditionalGeneration.from_pretrained(BASE, torch_dtype=dtype)
    model = PeftModel.from_pretrained(model, ADAPTER)
    model = model.merge_and_unload()  # fold LoRA for faster inference
    model.to(dev)

    pipe = AutomaticSpeechRecognitionPipeline(
        model=model, tokenizer=proc.tokenizer, feature_extractor=proc.feature_extractor,
        torch_dtype=dtype, device=dev,
    )
    t0 = time.time()
    res = pipe(wav, chunk_length_s=30, stride_length_s=5, batch_size=8,
               return_timestamps=True, generate_kwargs={"task": "transcribe"})
    dt = time.time() - t0

    segments = [{"start": c["timestamp"][0], "end": c["timestamp"][1], "text": c["text"]}
                for c in res.get("chunks", [])]
    json.dump({"model": ADAPTER, "rtf_seconds": dt, "text": res["text"], "segments": segments},
              open(out, "w"), ensure_ascii=False, indent=2)
    print(f"[whisper] {len(segments)} segments, {dt:.1f}s -> {out}")
    print(res["text"][:500])

if __name__ == "__main__":
    main()
