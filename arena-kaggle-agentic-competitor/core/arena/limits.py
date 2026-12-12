"""Mechanical checks of a submission's code against the limits in the spec.

What can be checked without trust is checked here: code size and which
libraries are imported. Whether a model is secretly an ensemble cannot be
proven from imports; that is one of the adversarial auditor's jobs.
"""
import ast
import re
from pathlib import Path

from . import config

# Libraries and sklearn modules that hold models.
MODEL_MODULES = {
    "xgboost", "lightgbm", "catboost", "torch", "tensorflow", "keras", "jax", "flaml", "autogluon", "h2o",
    "transformers", "peft", "sentence_transformers", "bitsandbytes", "accelerate", "unsloth", "trl", "vllm",
    "sklearn.ensemble", "sklearn.linear_model", "sklearn.neural_network", "sklearn.svm", "sklearn.tree",
    "sklearn.neighbors", "sklearn.naive_bayes", "sklearn.gaussian_process", "sklearn.discriminant_analysis",
    "sklearn.kernel_ridge", "sklearn.semi_supervised", "sklearn.multiclass", "sklearn.multioutput",
}
ALLOWED = {"xgboost": {"xgboost"}, "logistic": {"sklearn.linear_model"}, "any": MODEL_MODULES}
# Text tasks: what each rung may import. Word and character counts come from sklearn.feature_extraction,
# which holds no model and is always allowed.
RUNG_ALLOWED = {"counts": {"xgboost", "sklearn.linear_model"}, "encoder": {"torch", "transformers"},
                "small_llm": {"torch", "transformers"}}
# A submission computes; it does not start programs or talk to the network.
NEVER = {"subprocess", "socket", "requests", "urllib", "http", "ftplib", "smtplib", "httpx", "aiohttp"}


def _files(code_dir: Path):
    for f in sorted(Path(code_dir).rglob("*.py")):
        rel = f.relative_to(code_dir).parts
        if "tests" in rel or any(p.startswith(".") or p == "__pycache__" for p in rel):
            continue
        yield f


def code_lines(code_dir) -> int:
    """Lines that are neither blank nor a comment, over all Python files except tests."""
    n = 0
    for f in _files(code_dir):
        for line in f.read_text(errors="ignore").splitlines():
            t = line.strip()
            if t and not t.startswith("#"):
                n += 1
    return n


def imports(code_dir):
    """Returns (set of imported module names, list of files that cannot be parsed)."""
    found, broken = set(), []
    for f in _files(code_dir):
        try:
            tree = ast.parse(f.read_text(errors="ignore"))
        except SyntaxError as e:
            broken.append(f"{f.name}: line {e.lineno}: {e.msg}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                found.add(node.module)
                found.update(f"{node.module}.{a.name}" for a in node.names)
    return found, broken


def _hits(found, modules):
    return sorted({m for m in modules for name in found if name == m or name.startswith(m + ".")})


def declared(code_dir) -> dict:
    """What SUBMISSION.md declares: {'rung': ..., 'base_model': ...} (text tasks). Missing lines give None."""
    f = Path(code_dir) / "SUBMISSION.md"
    text = f.read_text(errors="ignore") if f.exists() else ""
    out = {}
    for key in ("rung", "base_model"):
        m = re.search(rf"^\s*{key}\s*[:=]\s*`?([A-Za-z0-9._\-]+)`?\s*$", text, re.M)
        out[key] = m.group(1) if m else None
    return out


def minutes(cfg, code_dir=None) -> float:
    """Time limit of train.py and of predict.py: the declared rung's own limit on a text task, else limits.train_minutes."""
    if cfg.get("text_column") and code_dir is not None:
        rung = cfg["text"]["rungs"].get(declared(code_dir)["rung"] or "")
        if rung and rung.get("train_minutes"):
            return float(rung["train_minutes"])
    return float(cfg["limits"]["train_minutes"])


def rung_violations(code_dir, cfg, found, rnd, family) -> list:
    """Text tasks: the declared rung must be open in this round, its imports and its base model allowed."""
    d, rungs = declared(code_dir), cfg["text"]["rungs"]
    rung = d["rung"]
    if rung is None:
        return ["SUBMISSION.md has no line 'rung: <name>' (a text task needs it); one of: " + ", ".join(rungs)]
    if rung not in rungs:
        return [f"SUBMISSION.md declares rung '{rung}'; the rungs are: {', '.join(rungs)}"]
    out = []
    if family == "logistic" and rung != "counts":
        out.append("the reference model must use the rung 'counts'")
    if rnd is not None and rung not in config.open_rungs(cfg, rnd):
        r = rungs[rung]
        out.append(f"rung '{rung}' is not open in round {rnd}: " + (
            "its list of approved models is empty" if rung in config.GPU_RUNGS and not r["models"]
            else f"it opens in round {r['from_round']}"))
    allowed = {"sklearn.linear_model"} if family == "logistic" else RUNG_ALLOWED[rung]
    bad = _hits(found, MODEL_MODULES - allowed)
    if bad:
        out.append(f"rung '{rung}' allows only {sorted(allowed)}: these imports are not allowed: {bad}")
    if rung in config.GPU_RUNGS:
        if d["base_model"] is None:
            out.append("SUBMISSION.md has no line 'base_model: <name>' (this rung needs it)")
        elif d["base_model"] not in rungs[rung]["models"]:
            out.append(f"base_model '{d['base_model']}' is not approved for rung '{rung}'; approved: {rungs[rung]['models']}")
    return out


def violations(code_dir, cfg, family=None, rnd=None) -> list:
    lim = cfg["limits"]
    out = []
    n = code_lines(code_dir)
    if n > int(lim["code_lines"]):
        out.append(f"code has {n} lines; the limit is {int(lim['code_lines'])}")
    found, broken = imports(code_dir)
    out += [f"cannot be parsed: {b}" for b in broken]
    if cfg.get("text_column"):
        out += rung_violations(code_dir, cfg, found, rnd, family)
    else:
        family = family or lim["model_family"]
        bad = _hits(found, MODEL_MODULES - ALLOWED[family])
        if bad:
            out.append(f"model family is '{family}': these imports are not allowed: {bad}")
    never = _hits(found, NEVER)
    if never:
        out.append(f"a submission may not start programs or use the network: {never}")
    return out
