"""What this machine has: library versions and the GPU. Asked in a separate process, so the
executor itself never loads PyTorch and never holds GPU memory."""
import json
import os
import subprocess
import sys
from importlib import metadata

LIBRARIES = ("numpy", "pandas", "scikit-learn", "xgboost", "pyyaml", "joblib", "pyarrow",
             "torch", "transformers", "tokenizers", "sentencepiece")
_GPU = None
PROBE = """
import json
out = {"cuda": False}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = bool(torch.cuda.is_available())
    if out["cuda"]:
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        out.update(name=p.name, memory_gb=round(total / 2**30, 1), free_gb=round(free / 2**30, 1),
                   cuda_version=torch.version.cuda, bf16=bool(torch.cuda.is_bf16_supported()))
except Exception as e:
    out["error"] = f"{type(e).__name__}: {e}"[:300]
print("ARENA_GPU " + json.dumps(out))
"""


def versions() -> dict:
    """Installed version of every library the kit can use (absent ones are left out). Imports nothing heavy."""
    out = {"python": ".".join(str(v) for v in sys.version_info[:3])}
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def gpu(refresh=False) -> dict:
    """{'cuda': bool, 'name', 'memory_gb', 'free_gb', ...}. ARENA_FAKE_GPU=1 pretends there is one and
    ARENA_FAKE_GPU=0 that there is none (self-test)."""
    global _GPU
    if _GPU is not None and not refresh:
        return _GPU
    if os.environ.get("ARENA_FAKE_GPU") == "1":
        _GPU = {"cuda": True, "name": "pretend GPU (self-test)", "memory_gb": 0.0, "free_gb": 0.0, "pretend": True}
        return _GPU
    if os.environ.get("ARENA_FAKE_GPU") == "0":
        _GPU = {"cuda": False, "pretend": True}
        return _GPU
    try:
        r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=180,
                           stdin=subprocess.DEVNULL)
        line = next((ln for ln in r.stdout.splitlines() if ln.startswith("ARENA_GPU ")), None)
        _GPU = json.loads(line[10:]) if line else {"cuda": False, "error": (r.stderr or r.stdout).strip()[-300:]}
    except (subprocess.TimeoutExpired, OSError) as e:
        _GPU = {"cuda": False, "error": f"{type(e).__name__}: {e}"[:300]}
    return _GPU


def versions_line() -> str:
    v = versions()
    g = _GPU or {}
    text = "; ".join(f"{k} {val}" for k, val in v.items())
    if g.get("cuda") and not g.get("pretend"):
        text += f"; GPU {g.get('name')} ({g.get('memory_gb')} GB, CUDA {g.get('cuda_version')})"
    return text
