"""The doctor: checks this machine before a run and, for every problem, says what failed and how to fix it.

  bash arena.sh doctor                 everything that does not depend on a competition
  bash arena.sh doctor <competition>   also that competition's files, spec and approved models
  options: --quick (skip the trial training of each model), --no-model-check (do not call Claude Code),
           --chat (a chat workspace: check Python and the CPU libraries only)

The kit installs nothing. Each line is PASS, WARN (the kit runs, with the stated limit), or FAIL
(fix it first). Every WARN and FAIL is followed by 'What failed' and 'Fix'.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

from . import config, llm, machine

# library (name on pip) -> oldest version the kit was written for
CORE = {"numpy": "1.24", "pandas": "2.0", "scikit-learn": "1.3", "xgboost": "2.0", "pyyaml": "5.4", "joblib": "1.2"}
GPU = {"torch": "2.2", "transformers": "4.51"}
TRIAL_ROWS, TRIAL_WORDS, TRIAL_STEPS = 48, 250, 6


def _num(version):
    out = []
    for part in str(version).split("+")[0].split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


class Report:
    def __init__(self):
        self.fails, self.warns = [], []

    def ok(self, text):
        print(f"PASS  {text}")

    def fail(self, what, why, fix):
        self.fails.append(what)
        print(f"FAIL  {what}\n      What failed: {why}\n      Fix: {fix}")

    def warn(self, what, why, fix):
        self.warns.append(what)
        print(f"WARN  {what}\n      What failed: {why}\n      Fix: {fix}")


def _libraries(r, wanted, level, fix_file):
    """Returns True when every library is present and new enough."""
    good = True
    for name, oldest in wanted.items():
        try:
            got = metadata.version(name)
        except metadata.PackageNotFoundError:
            good = False
            getattr(r, level)(f"{name} is not installed", f"the Python environment at {sys.executable} has no {name}",
                              f"{sys.executable} -m pip install \"{name}>={oldest}\"   (or all at once: -r {fix_file})")
            continue
        if _num(got) < _num(oldest):
            good = False
            getattr(r, level)(f"{name} {got} is older than {oldest}", f"the kit was written for {name} {oldest} or newer",
                              f"{sys.executable} -m pip install --upgrade \"{name}>={oldest}\"")
        else:
            r.ok(f"{name} {got}")
    return good


def _first_line(text, width=200):
    lines = [ln for ln in str(text).strip().splitlines() if ln.strip()]
    return lines[-1][:width] if lines else ""


def _python(r):
    v = sys.version_info
    where = f"Python {v.major}.{v.minor}.{v.micro} at {sys.executable} ({platform.system()} {platform.machine()})"
    if v >= (3, 10):
        r.ok(where)
    else:
        r.fail(f"Python {v.major}.{v.minor} is too old", f"{where}; the kit needs 3.10 or newer",
               "create an environment with Python 3.10 or newer, install the libraries into it, activate it, run the doctor again")


def _xgboost(r):
    try:
        import numpy as np
        from xgboost import XGBClassifier
        X = np.random.default_rng(0).normal(size=(400, 4))
        XGBClassifier(n_estimators=5, max_depth=2, verbosity=0).fit(X, (X[:, 0] > 0).astype(int))
        r.ok("XGBoost trains a small model")
    except Exception as e:
        mac = platform.system() == "Darwin"
        r.fail("XGBoost cannot train", _first_line(e),
               "brew install libomp   (XGBoost needs it on a Mac), then run the doctor again" if mac else
               f"{sys.executable} -m pip install --force-reinstall xgboost")


def _parquet(r):
    try:
        import pandas as pd
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "t.parquet"
            pd.DataFrame({"id": ["a", "b"], "label": ["x", "y"]}).to_parquet(f, index=False)
            assert list(pd.read_parquet(f)["label"]) == ["x", "y"]
        r.ok(f"pyarrow {metadata.version('pyarrow')}: a .parquet file can be written and read")
    except Exception as e:
        r.warn("a .parquet file cannot be written", _first_line(e) or "pyarrow is not installed",
               f"{sys.executable} -m pip install \"pyarrow>=12\"   (needed only when a competition wants a .parquet submission)")


def _disk_and_tools(r):
    free = shutil.disk_usage(config.ROOT).free / 1e9
    if free >= 20:
        r.ok(f"{free:.0f} GB of free disk space")
    else:
        r.warn(f"only {free:.1f} GB of free disk space", "split files, saved models and pretrained models need room",
               "free some space: 5 GB is enough for a tabular task, 20 GB or more for a text task with fine-tuned models")
    if shutil.which("git"):
        r.ok("git found")
    else:
        r.warn("git not found", "the executor keeps a local history of the run with git",
               "sudo apt install git   (Ubuntu)   or   xcode-select --install   (Mac); the run works without it")
    if platform.system() == "Linux":
        if shutil.which("tmux") or shutil.which("screen"):
            r.ok("tmux or screen found (keeps the executor running after the terminal closes)")
        else:
            r.warn("neither tmux nor screen found", "an executor started in a plain terminal stops when the terminal closes",
                   "sudo apt install tmux   then start the executor inside:  tmux new -s arena")


def _shared(r):
    shared = config.shared_root()
    if not shared.is_dir():
        r.fail("the shared folder is not linked", f"{shared} does not exist; the chats and the executor exchange files through it",
               "bash arena.sh link <path of the synced Drive folder arena_shared>")
        return
    try:
        probe = shared / f".arena_doctor_{os.getpid()}"
        probe.write_text("round trip")
        back = probe.read_text()
        probe.unlink()
        if back != "round trip":
            raise OSError("the file read back differs from the file written")
        r.ok(f"shared folder: a file can be written, read back and deleted ({shared} -> {shared.resolve()})")
    except OSError as e:
        r.fail("the shared folder is not usable", f"{shared}: {e}",
               "check that the Drive folder is mounted and writable (on Ubuntu: that the rclone or other sync program is running), "
               "then:  bash arena.sh link <path of the folder>")


def _claude(r, model_check):
    exe = llm.find()
    if not exe:
        r.fail("the Claude CLI was not found", "no program called 'claude' on the PATH; the executor uses it to repair small "
               "failures and to summarize job outputs",
               "install it:  npm install -g @anthropic-ai/claude-code   then run 'claude' once and sign in. "
               "(Without it the executor still runs:  bash arena.sh run <name> --no-model )")
        return
    try:
        v = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
        version = _first_line(v.stdout or v.stderr)
        if v.returncode != 0:
            raise OSError(version or f"exit code {v.returncode}")
    except (OSError, subprocess.TimeoutExpired) as e:
        r.fail("the Claude CLI does not start", f"'{exe} --version' failed: {e}",
               "reinstall it:  npm install -g @anthropic-ai/claude-code   and check that Node.js 18 or newer is installed (node --version)")
        return
    if not model_check:
        r.ok(f"Claude CLI found: {version} at {exe} (not asked for an answer: --no-model-check)")
        return
    with tempfile.TemporaryDirectory() as d:
        try:
            a = subprocess.run([exe, "-p", "Reply with the single word READY and nothing else."], cwd=d,
                               capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            r.fail("the Claude CLI did not answer within 3 minutes", f"'{exe} -p ...' was started without a terminal and gave no answer",
                   "run 'claude' once by hand in a terminal, sign in, answer its first-run questions, then run the doctor again")
            return
    if a.returncode == 0 and "READY" in a.stdout.upper():
        r.ok(f"Claude CLI {version}: installed, signed in, and answers without a terminal (repairs and summaries will work)")
    else:
        r.fail("the Claude CLI is installed but did not answer", f"exit code {a.returncode}: {_first_line(a.stdout + a.stderr) or 'no output'}",
               "run 'claude' once by hand in a terminal and sign in (or set ANTHROPIC_API_KEY), then run the doctor again")


def _gpu(r):
    """Returns True when the GPU rungs can run here."""
    if not all(_present(n) for n in GPU):
        missing = [n for n in GPU if not _present(n)]
        r.warn("no GPU text models on this machine", f"not installed: {', '.join(missing)}. Tabular tasks and the text rung 'counts' "
               "work here; the rungs 'encoder' and 'small_llm' are refused",
               "only on the machine with the NVIDIA GPU: install PyTorch for your CUDA version (https://pytorch.org/get-started/locally/), "
               f"then  {sys.executable} -m pip install -r requirements-gpu.txt")
        return False
    if not _libraries(r, GPU, "fail", "requirements-gpu.txt"):
        return False
    gpu = machine.gpu(refresh=True)
    if not gpu.get("cuda"):
        why = gpu.get("error") or f"PyTorch {gpu.get('torch')} reports no CUDA device"
        fix = ("the kit uses NVIDIA GPUs only; a Mac runs tabular tasks and the text rung 'counts'" if platform.system() == "Darwin" else
               "run  nvidia-smi : if it fails, install the NVIDIA driver (sudo ubuntu-drivers autoinstall, then reboot); if it works, "
               "PyTorch was installed without CUDA: reinstall it with the command from https://pytorch.org/get-started/locally/")
        r.warn("no NVIDIA GPU that PyTorch can use", f"{why}. The rungs 'encoder' and 'small_llm' are refused on this machine", fix)
        return False
    r.ok(f"GPU: {gpu['name']}, {gpu['memory_gb']} GB ({gpu['free_gb']} GB free now), CUDA {gpu.get('cuda_version')}, "
         f"half precision (bfloat16) {'supported' if gpu.get('bf16') else 'NOT supported'}")
    if gpu["free_gb"] < 0.8 * gpu["memory_gb"]:
        r.warn(f"only {gpu['free_gb']} of {gpu['memory_gb']} GB of GPU memory is free",
               "another program is using the GPU; training may run out of memory",
               "run  nvidia-smi  to see which program holds the memory, and close it before a run")
    step = ("import torch\nd=torch.device('cuda')\nm=torch.nn.Linear(64,8).to(d)\nx=torch.randn(32,64,device=d)\n"
            "with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):\n    y=m(x)\n"
            "loss=torch.nn.functional.cross_entropy(y.float(),torch.zeros(32,dtype=torch.long,device=d))\n"
            "loss.backward()\ntorch.optim.AdamW(m.parameters()).step()\nprint('STEP_OK')\n")
    try:
        s = subprocess.run([sys.executable, "-c", step], capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        if "STEP_OK" not in s.stdout:
            raise OSError(_first_line(s.stderr) or "no output")
        r.ok("PyTorch runs a training step on the GPU")
    except (OSError, subprocess.TimeoutExpired) as e:
        r.fail("PyTorch cannot run a training step on the GPU", str(e),
               "the PyTorch build and the NVIDIA driver do not match: reinstall PyTorch with the command from "
               "https://pytorch.org/get-started/locally/ for the CUDA version that  nvidia-smi  shows")
        return False
    return True


def _present(name):
    try:
        metadata.version(name)
        return True
    except metadata.PackageNotFoundError:
        return False


def _trial_data(folder):
    """A small made-up text file with long passages, so that the trial meets the model's full input length."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(0)
    words = ("the of and to in is that for it as with was on are by this be at from or an have not they which one "
             "system energy model result because between through history language number process during without "
             "important example different question another possible").split()
    rows = [{"id": f"t{i:03d}", "text": " ".join(rng.choice(words, TRIAL_WORDS)), "label": f"class{i % 6}"} for i in range(TRIAL_ROWS)]
    df = pd.DataFrame(rows)
    df.to_csv(folder / "train.csv", index=False)
    df.drop(columns=["label"]).head(16).to_csv(folder / "input.csv", index=False)


def model_kind(folder):
    """'small_llm' for a language model, 'encoder' otherwise, read from the model's config.json."""
    try:
        cfg = json.loads((Path(folder) / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return "small_llm" if any("CausalLM" in a for a in cfg.get("architectures") or []) else "encoder"


def trial(name, kind, timeout=900, half_precision=True):
    """Trains the kit's own template for a few steps on the real model, then predicts. Returns (ok, lines of detail)."""
    template = config.ROOT / "core" / "templates" / ("text_small_llm" if kind == "small_llm" else "text_encoder")
    with tempfile.TemporaryDirectory(prefix="arena_doctor_") as d:
        d = Path(d)
        code = d / "code"
        shutil.copytree(template, code)
        sub = code / "SUBMISSION.md"
        sub.write_text(sub.read_text().replace("base_model: CHANGE_ME", f"base_model: {name}"))
        _trial_data(d)
        env = dict(os.environ, ARENA_ID_COLUMN="id", ARENA_TARGET_COLUMN="label", ARENA_SCORE_COLUMN="label",
                   ARENA_TEXT_COLUMN="text", ARENA_TASK="multiclass", ARENA_MODELS_DIR=str(config.models_root()),
                   ARENA_MAX_STEPS=str(TRIAL_STEPS), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1", TQDM_DISABLE="1",
                   ARENA_HALF_PRECISION=os.environ.get("ARENA_HALF_PRECISION", "1") if half_precision else "0")
        t0, out = time.time(), ""
        for cmd in (["train.py", "--train", str(d / "train.csv"), "--model-dir", str(d / "model")],
                    ["predict.py", "--model-dir", str(d / "model"), "--input", str(d / "input.csv"), "--output", str(d / "pred.csv")]):
            try:
                p = subprocess.run([sys.executable] + cmd, cwd=code, env=env, capture_output=True, text=True,
                                   timeout=timeout, stdin=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                return False, [f"{cmd[0]} did not finish within {timeout // 60} minutes"]
            out += p.stdout
            if p.returncode != 0:
                tail = [ln for ln in (p.stdout + p.stderr).strip().splitlines() if ln.strip()][-6:]
                return False, [f"{cmd[0]} failed:"] + tail
        memory = next((ln for ln in out.splitlines() if ln.startswith("GPU memory")), "")
        rows = sum(1 for _ in open(d / "pred.csv")) - 1
        return rows == 16, [f"{TRIAL_STEPS} training steps and 16 predictions in {time.time() - t0:.0f}s"
                            + (f"; {memory}" if memory else "")]


def _trial_fix(detail):
    text = " ".join(detail).lower()
    if "out of memory" in text:
        return ("the model does not fit this GPU at the template's batch size. Close other programs that use the GPU "
                "(nvidia-smi); if it still fails, the model is too large for this GPU: take it off the approved list")
    if "sentencepiece" in text or "protobuf" in text or "tiktoken" in text:
        return f"{sys.executable} -m pip install sentencepiece protobuf tiktoken   (this model's tokenizer needs them)"
    if "keyerror" in text or "does not recognize this architecture" in text or "unrecognized" in text:
        return f"the installed transformers is too old for this model:  {sys.executable} -m pip install --upgrade transformers"
    if "torch.load" in text or "v2.6" in text or "weights_only" in text:
        return (f"this model's weights are in the older .bin form, which needs PyTorch 2.6 or newer:  {sys.executable} -m pip "
                "install --upgrade torch   (with the command from https://pytorch.org/get-started/locally/), or download a "
                "copy of the model that has a model.safetensors file")
    if "fast tokenizer" in text:
        return "this model cannot be used by the kit's templates: take it off the approved list"
    if "safetensors" in text or "no file named" in text or "config.json" in text:
        return "the model folder is incomplete: download the whole model again (config, tokenizer files and weights) into the same folder"
    return "read the lines above; they are the last lines the trial printed. Send them to the orchestrator chat if the cause is not clear"


def _models(r, gpu_ok, quick, wanted=None):
    root = config.models_root()
    if not root.is_dir():
        level = r.fail if wanted else r.warn
        level("the models folder does not exist", f"{root} is where pretrained models are read from; nothing is downloaded during a run",
              f"mkdir -p {root}   then download each approved model into its own folder there (docs/SETUP.md, step 5), "
              "or point ARENA_MODELS_DIR at the folder that holds them")
        return
    have = sorted(p.name for p in root.iterdir() if (p / "config.json").exists())
    r.ok(f"models folder {root}: {', '.join(have) if have else 'empty'}")
    for name in wanted or []:
        if name not in have:
            r.fail(f"the approved model '{name}' is not in the models folder", f"{root / name} has no config.json",
                   f"download the model into exactly that folder, for example:  hf download <its Hugging Face name> --local-dir {root / name}")
    if not gpu_ok or quick:
        if have and quick:
            print("      (trial training of each model skipped: --quick)")
        return
    kinds = wanted or {}
    for name in have:
        kind = kinds.get(name) if isinstance(kinds, dict) and kinds.get(name) else model_kind(root / name)
        ok, detail = trial(name, kind)
        label = f"model '{name}' ({'small language model with adapters' if kind == 'small_llm' else 'encoder'})"
        if ok:
            r.ok(f"{label}: loads offline, trains and predicts on the GPU ({detail[0]})")
            continue
        if "out of memory" not in " ".join(detail).lower() and os.environ.get("ARENA_HALF_PRECISION", "1") != "0":
            ok2, detail2 = trial(name, kind, half_precision=False)      # some models misbehave in half precision
            if ok2:
                r.warn(f"{label} trains only in full precision ({detail2[0]})", " | ".join(detail),
                       "run this in the terminal before you start the executor, and before the doctor:  "
                       "export ARENA_HALF_PRECISION=0   (models then need about twice the GPU memory)")
                continue
        r.fail(f"{label} does not train on this machine", " | ".join(detail), _trial_fix(detail))


def _competition(r, name):
    """Returns {model name: rung} for the approved models of the competition's spec, or {}."""
    comp = config.competition_dir(name)
    if not comp.is_dir():
        r.fail(f"competition '{name}' does not exist", f"no folder {comp}",
               f"bash arena.sh new {name} --train <train file> --test <test file>")
        return {}
    P = config.paths(comp)
    for key in ("raw_train", "raw_test"):
        if P[key].exists():
            r.ok(f"{P[key].name}: {P[key].resolve()} ({P[key].stat().st_size / 1e6:.1f} MB)")
        else:
            r.fail(f"{P[key].name} of '{name}' is missing", f"{P[key]} does not exist (a link whose target was moved looks the same)",
                   f"bash arena.sh new {name} --train <train file> --test <test file>")
    wanted = {}
    if (comp / config.SPEC_FILE).exists():
        try:
            cfg = config.load(comp)
            r.ok(f"spec accepted: {cfg['task_type']} task, metric {cfg['metric']['primary']}"
                 + (f", text column '{cfg['text_column']}'" if cfg.get("text_column") else ""))
            for rung in config.GPU_RUNGS:
                for m in (cfg["text"]["rungs"].get(rung) or {}).get("models", []):
                    wanted[m] = rung
        except config.SpecError as e:
            r.fail("the accepted spec cannot be read", _first_line(e), "send this line to the orchestrator chat")
    else:
        print("      (no spec yet: the orchestrator chat writes it during setup)")
    return wanted


def run(name=None, model_check=True, quick=False, chat=False):
    r = Report()
    print(f"arena doctor, kit {config.ROOT}\n")
    _python(r)
    core_ok = _libraries(r, CORE, "fail", "requirements.txt")
    if core_ok:
        _xgboost(r)
        _parquet(r)
    if chat:                                           # a chat workspace: no shared folder, no Claude CLI, no GPU
        print("\n(--chat: only what a chat workspace needs was checked)")
        print("\nFAIL  fix the lines above" if r.fails else "\nPASS  ready for the orchestrator and the roles")
        return 1 if r.fails else 0
    _disk_and_tools(r)
    _shared(r)
    if model_check:
        _claude(r, True)
    else:
        r.ok("optional Claude CLI checks disabled (--no-model-check); run executor with --no-model")
    print()
    wanted = _competition(r, name) if name else {}
    gpu_ok = _gpu(r)
    if wanted and not gpu_ok:
        r.fail(f"'{name}' approves GPU models but this machine cannot run them", f"approved: {sorted(wanted)}",
               "run this competition's executor on the machine with the NVIDIA GPU, or fix the GPU lines above")
    _models(r, gpu_ok, quick, wanted or None)
    print("\nWhat this machine can run: tabular tasks " + ("yes" if core_ok else "NO") + "; text rung 'counts' "
          + ("yes" if core_ok else "NO") + "; text rungs 'encoder' and 'small_llm' " + ("yes" if gpu_ok else "no"))
    if r.fails:
        print(f"\nFAIL  {len(r.fails)} problem(s) to fix before a run" + (f", {len(r.warns)} warning(s)" if r.warns else "") + ".")
        return 1
    print("\nPASS  ready" + (f" ({len(r.warns)} warning(s) above: the kit runs, with the limits they state)" if r.warns else ""))
    return 0
