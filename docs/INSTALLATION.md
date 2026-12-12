# Installation and recovery

## Normal installation

Open the extracted source folder. Run `./arena setup`, `./arena doctor`, `./arena kickoff demo`. If archive extraction removes executable permissions, use `bash arena setup`, `bash arena doctor`, and `bash arena kickoff demo` (or `chmod +x arena`). No additional infrastructure is necessary for the offline demo. It is intentionally much shorter than the inherited full scientific selftest.

`setup` reports discovered interpreters, validates imports and a real small XGBoost fit, then atomically stages the versioned Arena backend. It creates a local `hardware_profile.json`; it contains machine metadata and is not part of the public source. `doctor` is a fresh probe. Setup can be run twice without rewriting the installed code or changing the selected interpreter. If existing worker locks are held, metadata refresh is deferred.

Use `./arena setup --reuse` if you want to prohibit all dependency installs. Specify `--python /path/to/working/python` if discovery misses your existing interpreter. It must pass the checks; no pip/Conda repairs are attempted. The saved Python from prior versioned Codex installations is one of the discovery candidates. Mac and Linux Conda/venv paths are discovered only in common directories. Existing model cache is `~/arena_models`.

Use `./arena setup --fresh` on a clean machine when you prefer a new venv. The installer installs requirements into `~/.arena-ml/v1.6.1/env` only. A fresh NVIDIA environment installs the optional GPU requirements and checks actual CUDA availability; PyTorch wheel/driver compatibility is not guaranteed for every combination. The installer never installs system NVIDIA drivers or a CUDA toolkit. For a CPU-only Mac do not install CUDA. Apple MPS is detected, but neural rungs remain CUDA-only until MPS has a separately tested implementation.

## If setup stops

| Symptom | Action |
| --- | --- |
| No Python 3.10+ | Install a supported Python distribution; rerun setup. Python 3.11/3.12 are sensible choices for new environments. |
| Existing Python missing packages | `./arena setup` creates a separate environment, or `./arena setup --reuse --python /path/to/another/python` before initial configuration. |
| Failed dependency download | Check network/index availability; rerun `./arena setup --fresh` if setup has not completed. An incomplete dedicated venv is reused. |
| XGBoost on Mac cannot load OpenMP | Check the core doctor's error. If it explicitly reports missing libomp and you use Homebrew, `brew install libomp` is a possible system-level fix; run it only yourself. |
| Optional parquet library missing | CSV tasks and demo can still work. Parquet notebook task requires PyArrow in a compatible environment. Never modify a working reused environment automatically. |
| Provider CLI not found | Install/authenticate that provider separately using its current official instructions, then rerun setup. No provider account is necessary for demo. |
| Existing v1.6.1 runtime has different interpreter | Keep it. Use a separate parent directory and `ARENA161_HOME=/path/to/separate/v1.6.1` rather than replacing a live runtime. |

The setup target is 5–10 minutes of active operator time on a prepared computer; download and model trial machine time is separate. Do not run legacy installers to fix a 1.6.1 problem.
