#!/usr/bin/env python3
"""exp051 — export the NVIDIA KK-RU FastConformer CTC head to CoreML (.mlpackage).

The hybrid model has an RNNT branch (autoregressive -> awkward for a single CoreML
graph) and a CTC branch (one forward pass). We export the CTC branch: encoder +
ctc_decoder, mel features -> log-probs. Greedy CTC decode happens in the caller
(Python validation here; Swift CoreMLFastConformerCTC in the app).

Input  : audio_signal [1, 80, T] (log-mel, from NeMo's own preprocessor), length [1]
Output : logprobs [1, T', V+1]  (V vocab + blank)

Run in .venv_export.  Writes models/stt_kk_ru_fastconformer_ctc.mlpackage + vocab.txt.
"""
import os, sys, json
import numpy as np
import torch
import coremltools as ct
import nemo.collections.asr as nemo_asr

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "models")
M = "nvidia/stt_kk_ru_fastconformer_hybrid_large"
N_MELS = 80
SR = 16000


class CTCWrap(torch.nn.Module):
    """mel features -> encoder -> ctc_decoder log-probs."""
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.ctc_decoder = model.ctc_decoder

    def forward(self, audio_signal, length):
        enc, enc_len = self.encoder(audio_signal=audio_signal, length=length)
        logp = self.ctc_decoder(encoder_output=enc)   # [B, T', V+1], log_softmax
        return logp


class E2EWrap(torch.nn.Module):
    """raw 16 kHz audio -> preprocessor(mel) -> encoder -> ctc log-probs.
    End-to-end: lets the Swift app feed raw samples (frontend lives in the graph)."""
    def __init__(self, model):
        super().__init__()
        self.preprocessor = model.preprocessor
        self.encoder = model.encoder
        self.ctc_decoder = model.ctc_decoder

    def forward(self, input_signal, length):
        mel, mel_len = self.preprocessor(input_signal=input_signal, length=length)
        enc, enc_len = self.encoder(audio_signal=mel, length=mel_len)
        return self.ctc_decoder(encoder_output=enc)


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"[export] loading {M} (cpu)")
    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.from_pretrained(M, map_location="cpu")
    model.eval()
    model.change_decoding_strategy(decoder_type="ctc")

    vocab = list(model.ctc_decoder.vocabulary)
    with open(os.path.join(OUT, "vocab.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(vocab))
    print(f"[export] vocab {len(vocab)} pieces (blank id = {len(vocab)})")

    # FIXED input shape: CoreML can't run a CTC whose output time-dim is data-dependent
    # (RangeDim -> "data-dependent shapes were disabled" crash). Pin to a CHUNK_S window;
    # callers pad/chunk audio to this size.
    RAW = os.environ.get("EXP051_RAW") == "1"   # raw-audio e2e vs mel-input
    CHUNK_S = 30.0
    n_samp = int(CHUNK_S * SR)

    if RAW:
        wrap = E2EWrap(model).eval()
        ex_audio = torch.randn(1, n_samp) * 0.01
        ex_len = torch.tensor([n_samp], dtype=torch.int64)
        with torch.no_grad():
            traced = torch.jit.trace(wrap, (ex_audio, ex_len), check_trace=False)
        inputs = [ct.TensorType(name="audio_signal", shape=(1, n_samp), dtype=np.float32),
                  ct.TensorType(name="length", shape=(1,), dtype=np.int32)]
        out_path = os.path.join(OUT, "stt_kk_ru_fastconformer_ctc_e2e.mlpackage")
        meta_input = f"raw_audio [1,{n_samp}] ({CHUNK_S}s @ {SR}Hz)"
        T = None
    else:
        wrap = CTCWrap(model).eval()
        with torch.no_grad():
            mel0, _ = model.preprocessor(input_signal=torch.zeros(1, n_samp),
                                         length=torch.tensor([n_samp]))
        T = int(mel0.shape[-1])
        print(f"[export] fixed window {CHUNK_S}s -> mel T={T}")
        ex_mel = torch.randn(1, N_MELS, T)
        ex_len = torch.tensor([T], dtype=torch.int64)
        with torch.no_grad():
            traced = torch.jit.trace(wrap, (ex_mel, ex_len), check_trace=False)
        inputs = [ct.TensorType(name="audio_signal", shape=(1, N_MELS, T), dtype=np.float32),
                  ct.TensorType(name="length", shape=(1,), dtype=np.int32)]
        out_path = os.path.join(OUT, "stt_kk_ru_fastconformer_ctc.mlpackage")
        meta_input = f"log_mel [1,80,{T}] (pad/chunk to {CHUNK_S}s)"

    mlmodel = ct.convert(
        traced, inputs=inputs,
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.ALL,
    )
    mlmodel.save(out_path)
    json.dump({"model": M, "n_mels": N_MELS, "vocab_size": len(vocab), "blank_id": len(vocab),
               "decoder": "ctc", "chunk_s": CHUNK_S, "mel_T": T, "sr": SR,
               "n_samp": n_samp, "raw_audio": RAW, "input": meta_input},
              open(os.path.join(OUT, "coreml_meta.json"), "w"), indent=2)
    print(f"[export] saved {out_path}  (raw={RAW})")


if __name__ == "__main__":
    main()
