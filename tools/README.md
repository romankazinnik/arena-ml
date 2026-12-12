# Optional experimental GPU helpers (Linux / NVIDIA)

The normal Arena installation does **not** need these tools. The default exclusive-GPU protection is retained. These helpers are the separately delivered opt-in patches for 1.6.0/1.6.1, included here for reproducibility. Use them only on an authorized machine where you accept resource contention. They are not a GPU scheduler and cannot reserve VRAM against another process.

From the extracted source root, after normal setup for Codex:

```bash
python3 tools/arena_shared_gpu_patch.py
ARENA_GPU_SHARE=1 ./arena kickoff ntl --backend codex
```

The patch changes the source launcher and manager and the existing deployed Codex manager (if present); it creates backups. Only Qwen3-0.6B-Base is admitted in sharing mode, with a fresh trial and at least 4.5 GiB free VRAM at admission. A live job can consume that memory afterward; CUDA OOM and interference remain possible. Start with two jobs, monitor memory and do not assume that three can fit. Do not use on a shared machine without authorization. Do not apply to a live run expecting its accepted specification to change.

If an existing `llmcf` run was prepared as CPU-only, preserve it and create a new local run name instead:

```bash
python3 tools/arena_llmcf_fresh_gpu.py
ARENA_GPU_SHARE=1 ./arena kickoff llmcf_gpu --backend codex
```

This helper requires the previous patch and a deployed Codex manager; it refuses to overwrite existing state. It generates a new runbook that requests the validated small model. It does not guarantee the physical GPU has capacity. Add `--submit` only if you want new unattended Kaggle submission approval, within your account's limits.

These tools intentionally modify the local checkout, so its original release checksum will no longer match. Do not commit generated runbooks, patch backups or your runtime into the public repository. Keep a clean checkout for publishing. The latest packaging checks exercise source patching and fresh-name creation against a temporary simulated deployment; actual concurrent GPU training is unverified.
