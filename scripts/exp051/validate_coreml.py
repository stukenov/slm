#!/usr/bin/env python3
"""exp051 — validate the CoreML CTC export against NeMo on the exp050 podcast.

Reference  = NeMo EncDecHybridRNNTCTCBPEModel (CTC strategy), the same model exp050 used.
Hypothesis = the exported CoreML model, fed mel from NeMo's own preprocessor.
Identical (low CER) hypotheses => the export is numerically faithful and the Swift
app's CoreML ASR path is sound. Runs chunked (30 s) to stay inside 8 GB RAM.

Usage: validate_coreml.py <clip_16k.wav> [--model_dir models] [--chunk 30]
Run in .venv_export.
"""
import os, sys, json, time, argparse, tempfile
import numpy as np
import soundfile as sf
import torch
import editdistance
import coremltools as ct
import nemo.collections.asr as nemo_asr

HERE = os.path.dirname(__file__)
M = "nvidia/stt_kk_ru_fastconformer_hybrid_large"
SR = 16000


def greedy_ctc(logp, vocab, blank):
    ids = logp.argmax(-1).reshape(-1).tolist()
    out, prev = [], -1
    for i in ids:
        if i == prev:
            continue
        prev = i
        if i == blank or i >= len(vocab):
            continue
        out.append(vocab[i])
    return "".join(out).replace("▁", " ").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--model_dir", default=os.path.join(HERE, "models"))
    ap.add_argument("--chunk", type=float, default=30.0)
    ap.add_argument("--mlpackage", default=None, help="defaults to the mel-input model")
    ap.add_argument("--raw", action="store_true", help="model takes raw audio (e2e), not mel")
    args = ap.parse_args()

    vocab = open(os.path.join(args.model_dir, "vocab.txt"), encoding="utf-8").read().split("\n")
    blank = len(vocab)

    print("[val] loading NeMo (reference)")
    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.from_pretrained(M, map_location="cpu")
    model.eval(); model.change_decoding_strategy(decoder_type="ctc")

    print("[val] loading CoreML")
    mlpath = args.mlpackage or os.path.join(args.model_dir, "stt_kk_ru_fastconformer_ctc.mlpackage")
    try:
        mlm = ct.models.MLModel(mlpath, compute_units=ct.ComputeUnit.ALL)
        cu = "ALL(ANE/GPU/CPU)"
    except Exception:
        mlm = ct.models.MLModel(mlpath, compute_units=ct.ComputeUnit.CPU_ONLY)
        cu = "CPU_ONLY"
    out_name = mlm.get_spec().description.output[0].name
    meta = json.load(open(os.path.join(args.model_dir, "coreml_meta.json")))
    args.chunk = meta.get("chunk_s", args.chunk)   # fixed window the export was built for
    print(f"[val] CoreML compute_units={cu}, fixed window={args.chunk}s, mel_T={meta.get('mel_T')}")

    audio, sr = sf.read(args.clip)
    if audio.ndim > 1:
        audio = audio.mean(1)
    assert sr == SR, f"need 16k, got {sr}"
    step = int(args.chunk * SR)
    chunks = [audio[i:i + step].astype(np.float32) for i in range(0, len(audio), step)]
    chunks = [c for c in chunks if len(c) > SR // 2]
    print(f"[val] {len(chunks)} chunks of ~{args.chunk}s")

    # NeMo reference (batched over temp wavs)
    tmp = tempfile.mkdtemp(prefix="val_")
    paths = []
    for i, c in enumerate(chunks):
        p = os.path.join(tmp, f"c{i:03d}.wav"); sf.write(p, c, SR, subtype="PCM_16"); paths.append(p)
    t0 = time.time()
    ref = model.transcribe(paths, batch_size=4)
    ref = [r.text if hasattr(r, "text") else (r[0] if isinstance(r, (list, tuple)) else str(r)) for r in ref]
    t_nemo = time.time() - t0

    # CoreML hypotheses (NeMo preprocessor -> CoreML)
    t_coreml = 0.0
    hyp = []
    for c in chunks:
        cc = np.zeros(step, dtype=np.float32)      # pad to the fixed export window
        cc[:min(len(c), step)] = c[:step]
        if args.raw:                               # e2e model: feed raw audio directly
            feats = {"audio_signal": cc[None, :].astype(np.float32),
                     "length": np.array([step], dtype=np.int32)}
        else:                                      # mel model: NeMo preprocessor -> mel
            with torch.no_grad():
                mel, _ = model.preprocessor(input_signal=torch.tensor(cc).unsqueeze(0),
                                            length=torch.tensor([step]))
            feats = {"audio_signal": mel.numpy().astype(np.float32),
                     "length": np.array([int(mel.shape[-1])], dtype=np.int32)}
        t0 = time.time()
        logp = mlm.predict(feats)[out_name]
        t_coreml += time.time() - t0
        hyp.append(greedy_ctc(np.asarray(logp), vocab, blank))

    # report
    tot_ref_chars = sum(len(r) for r in ref) or 1
    tot_edit = sum(editdistance.eval(h, r) for h, r in zip(hyp, ref))
    print("\n===== per-chunk (REF=NeMo | HYP=CoreML) =====")
    for i, (r, h) in enumerate(zip(ref, hyp)):
        cer = editdistance.eval(h, r) / (len(r) or 1)
        print(f"[{i:02d}] CER={cer:5.1%}  REF: {r[:90]}")
        print(f"               HYP: {h[:90]}")
    print("\n===== summary =====")
    print(f"chunks            : {len(chunks)}")
    print(f"overall CER (vs NeMo): {tot_edit / tot_ref_chars:.2%}")
    print(f"NeMo   time        : {t_nemo:.1f}s")
    print(f"CoreML time        : {t_coreml:.1f}s  (encoder+ctc only, excl. mel)")
    audio_s = len(audio) / SR
    print(f"audio              : {audio_s:.0f}s  -> CoreML RTF {t_coreml/audio_s:.3f}")
    json.dump({"chunks": len(chunks), "overall_cer_vs_nemo": tot_edit / tot_ref_chars,
               "nemo_s": t_nemo, "coreml_s": t_coreml, "audio_s": audio_s,
               "ref": ref, "hyp": hyp},
              open(os.path.join(args.model_dir, "validation_exp050_clip.json"), "w"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
