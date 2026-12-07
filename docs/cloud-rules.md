# Cloud Training Rules

## Critical Safety Rules

**NEVER destroy, delete, or stop vast.ai/RunPod instances without EXPLICIT user confirmation for EACH instance by ID.** Always list running instances first, show what each one is doing, and ask which specific ones to destroy. Killing a training instance mid-run means lost hours of GPU time and money. There is NO undo.

**NEVER destroy cloud instances before downloading/verifying checkpoints.** Always keep the instance alive until you have confirmed the model works end-to-end from HF Hub. Pod disk is ephemeral — once destroyed, checkpoints are gone forever.

**NEVER launch cloud training without ACTUALLY running each stage on the remote instance first.** "Verify" means SSH into the instance and execute real commands — not read code locally and report it looks fine. Checklist before launching training on any cloud instance:
1. SSH into instance, run `python -c "import omniaudio"` — verify package installed
2. Run model creation + checkpoint loading + forward pass ON THE INSTANCE GPU
3. Run `huggingface-cli whoami` or HF API call — verify HF auth works
4. Run a 10-step micro-train with the actual config — verify data loads, loss computes, checkpoint saves
5. Only after all 4 pass → launch full training in screen
Each step must produce visible output confirming success. If any step fails, fix it before proceeding. Never assume setup scripts succeeded — verify their output.

## Architecture Safety (exp028 Incident)

**NEVER add custom architecture modifications (QK-Norm, embedding scaling, custom layers) to training scripts that will be uploaded to HuggingFace Hub WITHOUT first verifying the full round-trip: train → save checkpoint → convert to HF format → load from HF → run inference → verify output quality.**

Incident exp028 (2026-03-26): Added QK-Norm and embedding scaling (x * sqrt(2048)) to 1.08B model. Training cost $205 over 9.5h. HF LlamaForCausalLM does not support QK-Norm (weights silently dropped with strict=False) and does not apply embedding scaling (code-only, not in weights). Result: model on HF produced garbage. Checkpoint lost because pod was destroyed after upload. ALWAYS do a smoke test of the full save→load→inference pipeline BEFORE launching expensive training runs.

## RunPod Rules

- **ALWAYS use `runpodctl` CLI** for RunPod operations (create, list, delete, ssh). Never use the Python `runpod` SDK or direct GraphQL/REST API calls.
- **ALWAYS use native RunPod templates** (`runpodctl template search`) for container images. Never use custom Docker images like `pytorch/pytorch:*` — they often fail to start. Use `--template-id runpod-torch-v240` or similar.
- SSH via: `runpodctl ssh info <pod-id>` to get connection details.

## TPU VM Rules (ARCHIVED — Google TRC Grant expired)

> These rules are kept for reference in case a future TPU grant is obtained.

- **NEVER run `sudo reboot` on TPU VMs.** After reboot, SSH keys are permanently lost — the VM becomes unreachable. Instead, delete the queued resource and re-create it.
- **NEVER install torch/torch_xla via bare `pip install torch`** — it installs the CUDA version which mismatches torch_xla. Always pin matching versions: `pip install 'torch==2.9.0' 'torch_xla[tpu]==2.9.0'`.
- **ALWAYS uninstall tensorflow on TPU VMs before running torch_xla.** Pre-installed tensorflow conflicts with torch_xla runtime. Run `pip uninstall -y tensorflow tensorflow-tpu` before training.
- **ALWAYS set these env vars for TPU training:**
  ```bash
  export PJRT_DEVICE=TPU
  export TPU_RUNTIME_METRICS_PORTS=""
  export TPU_STDERR_LOG_LEVEL=0
  ```
- **After any crash on TPU VM, the device (`/dev/vfio/*`) stays locked.** Must delete queued resource and recreate.
- **NEVER `pkill -f python3` on TPU VM** — kills SSH daemon. Use `screen -S name -X quit`.
- **XLA requires FIXED tensor shapes.** Variable-length inputs cause recompilation → OOM. Always pad to fixed max length.
- **Spot TPUs get preempted frequently.** Use queued resources API. Checkpoint frequently and upload to HF.
