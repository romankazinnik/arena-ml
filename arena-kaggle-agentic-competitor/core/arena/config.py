"""The competition spec (competition.yaml) and the folder layout.

The spec is written by the setup Q&A. This module fills defaults, checks
everything it can check without the data, and returns one flat dictionary
that the rest of the package reads.
"""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SPEC_FILE = "competition.yaml"

DEFAULTS = {
    "data": {"train": "train.csv", "test": "test.csv", "id_column": None, "target_column": None,
             "train_only_columns": [], "time_column": None, "group_column": None},
    "task": {"type": "binary", "positive_class": 1},
    "metric": {"primary": "roc_auc", "params": {}, "also_report": ["pr_auc"], "slices": []},
    # value: probability | score (binary); label | probabilities (multiclass). Empty = probability for a binary task;
    # for a multiclass task one probability per class when a metric needs it (log loss, map_at_k), else the class.
    "submission": {"columns": None, "value": None, "also_write_scored_test_file": True},
    "holdout": {"method": "random_stratified", "fraction": 0.2, "public_share": 0.5, "seed": 42,
                "last_days": 14, "first_days": 28, "every": 2},
    "sample_for_chats": {"rows": 30000, "keep_all_positives_up_to": 5000, "test_rows": 10000,
                         "drop_columns": []},
    "limits": {"model_family": "xgboost", "reference_model": "logistic", "code_lines": 400,
               "train_minutes": 20, "tuning_trials": 30, "ensembles": False, "external_data": False,
               "max_rounds": 6, "scored_per_round": 1, "cores": 8,
               # row_by_row: a row's score depends on that row and on what was saved at training.
               # input_file_statistics: label-free statistics of the file being scored are also allowed.
               "inputs": "row_by_row"},
    # What the referee does when predictions change after the input rows are shuffled and the
    # ids are exchanged between rows: report (print the difference), reject, or off.
    # rerun: every scored model is trained and run twice. exact = the two runs must give the same predictions;
    # report = the share of rows that changed is reported (for GPU training, which is not exactly repeatable);
    # off = one run only.
    "checks": {"id_and_order_invariance": "report", "rerun": "exact"},
    # Text tasks only. column = the one free-text input column (empty = a tabular task; nothing below applies).
    # A rung is a kind of model; it opens at from_round. encoder and small_llm stay closed while their list of
    # approved models is empty. The models are folders of that name in the executor's models folder.
    "text": {"column": None, "rungs": {}},
    "access": {"web": False},
    "adversarial_auditor": {"auditor_jobs": True, "fraudster_jobs": False, "stress_fpr": 0.01},
    "final_stage": {"report": True, "explain_document": True},
    "significance": {"resamples": 1000, "win_share": 0.9},
    "operator_notes": "",
}
HOLDOUT_METHODS = ["random_stratified", "last_days", "day_blocks", "group"]
TASK_TYPES = ["binary", "multiclass"]
RUNGS = {"counts": {"from_round": 1},                     # word and character counts + a linear model or XGBoost (CPU)
         "encoder": {"from_round": 3, "models": [], "train_minutes": 60},     # a fine-tuned encoder (GPU)
         "small_llm": {"from_round": 5, "models": [], "train_minutes": 120}}  # a small LLM with LoRA adapters (GPU)
GPU_RUNGS = ("encoder", "small_llm")
MODEL_FAMILIES = ["xgboost", "logistic", "any"]


class SpecError(Exception):
    """The spec is wrong. The message lists every problem found."""


def competition_dir(name_or_path) -> Path:
    p = Path(str(name_or_path)).expanduser()
    if p.is_absolute() and p.is_dir():
        return p.resolve()
    return competitions_root() / str(name_or_path)


def competitions_root() -> Path:
    """Where competition folders live. ARENA_COMPETITIONS overrides (used by the self-test)."""
    return Path(os.environ.get("ARENA_COMPETITIONS") or ROOT / "competitions").expanduser()


def shared_root() -> Path:
    """The folder that the chats and the executor both see (a synced Drive
    folder in practice). ARENA_SHARED overrides the default <root>/shared."""
    return Path(os.environ.get("ARENA_SHARED") or ROOT / "shared").expanduser()


def shared_dir(comp: Path) -> Path:
    return shared_root() / comp.name


def models_root() -> Path:
    """Where the approved pretrained models live on this machine, one folder per model.
    ARENA_MODELS_DIR overrides the default ~/arena_models."""
    return Path(os.environ.get("ARENA_MODELS_DIR") or Path.home() / "arena_models").expanduser()


def parse_metric(text, params=None):
    """'recall_at_fpr@0.01' -> ('recall_at_fpr', 0.01). A parameter may also
    come from the params dictionary of the spec (fpr or block_rate)."""
    text = str(text).strip()
    name, _, par = text.partition("@")
    value = None
    if par:
        try:
            value = float(par)
        except ValueError:
            raise SpecError(f"metric '{text}': the part after @ must be a number")
    elif params:
        for key in ("fpr", "block_rate", "value"):
            if key in params:
                value = float(params[key])
                break
    return name, value


def _merge(raw):
    cfg = {}
    for k, v in DEFAULTS.items():
        if isinstance(v, dict):
            given = raw.get(k) or {}
            if not isinstance(given, dict):
                raise SpecError(f"'{k}' must be a block of settings, found: {given!r}")
            cfg[k] = {**v, **given}
        else:
            cfg[k] = raw.get(k, v)
    return cfg


def normalise(raw: dict) -> dict:
    """Fills defaults and validates. Raises SpecError listing all problems."""
    from . import metrics                      # late import: metrics imports nothing from here
    if not isinstance(raw, dict):
        raise SpecError("the spec must be a YAML mapping")
    problems = []
    unknown = [k for k in raw if k not in DEFAULTS and k != "name"]
    if unknown:
        problems.append(f"unknown top-level keys: {unknown}")
    cfg = _merge(raw)
    for block, defaults in DEFAULTS.items():
        if isinstance(defaults, dict):
            extra = [k for k in cfg[block] if k not in defaults]
            if extra:
                problems.append(f"unknown keys in '{block}': {extra}")
    cfg["name"] = str(raw.get("name") or "")
    if not cfg["name"] or not all(c.isalnum() or c in "-_" for c in cfg["name"]):
        problems.append("'name' is required: letters, digits, '-' and '_' only")
    d = cfg["data"]
    for key in ("id_column", "target_column"):
        if not d.get(key):
            problems.append(f"data.{key} is required")
    d["train_only_columns"] = [str(c) for c in (d.get("train_only_columns") or [])]
    task = cfg["task"]["type"]
    if task not in TASK_TYPES:
        problems.append(f"task.type must be one of {TASK_TYPES}")
        task = "binary"
    m = cfg["metric"]
    if task == "multiclass" and "metric" not in raw:
        problems.append("a multiclass task needs a metric block: metric.primary is one of "
                        f"{metrics.available('multiclass')}")
    if task == "multiclass" and "also_report" not in (raw.get("metric") or {}):
        m["also_report"] = []
    try:
        m["primary_name"], m["primary_param"] = parse_metric(m["primary"], m.get("params") or {})
        problems += metrics.check_metric(m["primary_name"], m["primary_param"], "metric.primary", task)
        m["report"] = []
        for item in (m.get("also_report") or []):
            name, par = parse_metric(item)
            problems += metrics.check_metric(name, par, f"metric.also_report '{item}'", task)
            m["report"].append((name, par))
    except SpecError as e:
        problems.append(str(e))
    m["slices"] = [str(c) for c in (m.get("slices") or [])]
    s = cfg["submission"]
    if s.get("columns") is None and d.get("id_column") and d.get("target_column"):
        s["columns"] = [d["id_column"], d["target_column"]]
    if not (isinstance(s.get("columns"), list) and len(s["columns"]) == 2):
        problems.append("submission.columns must list exactly two columns: the id and the score")
    elif d.get("id_column") and s["columns"][0] != d["id_column"]:
        problems.append("submission.columns must start with the id column")
    wants_proba = task == "multiclass" and [n for n in [m.get("primary_name")] + [n for n, _ in m.get("report") or []]
                                             if n in metrics.NEEDS_PROBABILITIES]
    if s.get("value") is None:
        s["value"] = ("probabilities" if wants_proba else "label") if task == "multiclass" else "probability"
    if task == "multiclass" and s["value"] not in ("label", "probabilities"):
        problems.append("submission.value must be 'label' (one predicted class per row) or 'probabilities' "
                        "(one probability per class) for a multiclass task")
    if wants_proba and s["value"] == "label":
        problems.append(f"the metric {wants_proba[0]} needs one probability per class: set submission.value to "
                        "'probabilities', or leave it out")
    if task == "binary" and s["value"] not in ("probability", "score"):
        problems.append("submission.value must be 'probability' or 'score' for a binary task")
    if task == "binary" and m.get("primary_name") == "neg_log_loss" and s.get("value") != "probability":
        problems.append("neg_log_loss needs submission.value: probability")
    h = cfg["holdout"]
    if h["method"] == "auto":
        problems.append("holdout.method is still 'auto': the orchestrator must choose a method "
                        f"({', '.join(HOLDOUT_METHODS)}) before the spec is confirmed")
    elif h["method"] not in HOLDOUT_METHODS:
        problems.append(f"holdout.method must be one of {HOLDOUT_METHODS}")
    if h["method"] in ("last_days", "day_blocks") and not d.get("time_column"):
        problems.append(f"holdout.method '{h['method']}' needs data.time_column")
    if h["method"] == "group" and not d.get("group_column"):
        problems.append("holdout.method 'group' needs data.group_column")
    for key, lo, hi in (("fraction", 0.0, 1.0), ("public_share", 0.0, 1.0)):
        try:
            if not lo < float(h[key]) < hi:
                problems.append(f"holdout.{key} must be between {lo} and {hi}")
        except (TypeError, ValueError):
            problems.append(f"holdout.{key} must be a number")
    lim = cfg["limits"]
    if lim["model_family"] not in MODEL_FAMILIES:
        problems.append(f"limits.model_family must be one of {MODEL_FAMILIES}")
    for key in ("code_lines", "train_minutes", "tuning_trials", "max_rounds", "scored_per_round", "cores"):
        try:
            if float(lim[key]) <= 0:
                problems.append(f"limits.{key} must be positive")
        except (TypeError, ValueError):
            problems.append(f"limits.{key} must be a number")
    if lim.get("inputs") not in ("row_by_row", "input_file_statistics"):
        problems.append("limits.inputs must be 'row_by_row' or 'input_file_statistics'")
    if cfg["checks"].get("id_and_order_invariance") not in ("report", "reject", "off"):
        problems.append("checks.id_and_order_invariance must be 'report', 'reject' or 'off'")
    if cfg["checks"].get("rerun") not in ("exact", "report", "off"):
        problems.append("checks.rerun must be 'exact', 'report' or 'off'")
    problems += _text_block(cfg, d)
    try:
        if not 0 < float(cfg["adversarial_auditor"]["stress_fpr"]) < 1:
            problems.append("adversarial_auditor.stress_fpr must be between 0 and 1")
    except (TypeError, ValueError):
        problems.append("adversarial_auditor.stress_fpr must be a number")
    cfg["sample_for_chats"]["drop_columns"] = [str(c) for c in (cfg["sample_for_chats"].get("drop_columns") or [])]
    if problems:
        raise SpecError("the spec has problems:\n  - " + "\n  - ".join(problems))
    # Flat names used across the package.
    cfg["id_column"], cfg["target_column"] = d["id_column"], d["target_column"]
    cfg["train_only_columns"] = d["train_only_columns"]
    cfg["time_column"], cfg["group_column"] = d.get("time_column"), d.get("group_column")
    cfg["score_column"] = s["columns"][1]
    cfg["positive_class"] = cfg["task"]["positive_class"]
    cfg["task_type"], cfg["text_column"] = task, cfg["text"]["column"]
    cfg["probabilities"] = task == "multiclass" and s.get("value") == "probabilities"
    return cfg


def _text_block(cfg, d):
    """Checks the text block and fills each rung's defaults. Returns a list of problems."""
    problems, tx = [], cfg["text"]
    col = tx.get("column")
    if col is not None and not isinstance(col, str):
        problems.append("text.column must be one column name, or empty")
    given = tx.get("rungs") or {}
    if not isinstance(given, dict):
        return problems + ["text.rungs must be a block of settings"]
    if not col:
        if given:
            problems.append("text.rungs is set but text.column is empty: name the text column or remove the rungs")
        tx["rungs"] = {}
        return problems
    if col in (d.get("id_column"), d.get("target_column")) or col in (d.get("train_only_columns") or []):
        problems.append("text.column must be an input column, not the id, the target or a train-only column")
    extra = [k for k in given if k not in RUNGS]
    if extra:
        problems.append(f"unknown rungs in text.rungs: {extra}; known: {list(RUNGS)}")
    rungs = {}
    for name, defaults in RUNGS.items():
        g = given.get(name) or {}
        if not isinstance(g, dict):
            problems.append(f"text.rungs.{name} must be a block of settings")
            continue
        bad = [k for k in g if k not in ("from_round", "models", "train_minutes")]
        if bad:
            problems.append(f"unknown keys in text.rungs.{name}: {bad}")
        r = {**defaults, **g}
        try:
            r["from_round"] = int(r["from_round"])
            if r["from_round"] < 1:
                raise ValueError
        except (TypeError, ValueError):
            problems.append(f"text.rungs.{name}.from_round must be a whole number, 1 or more")
        if name in GPU_RUNGS:
            models = r.get("models") or []
            if not isinstance(models, list) or not all(
                    isinstance(x, str) and x and all(c.isalnum() or c in "._-" for c in x) for x in models):
                problems.append(f"text.rungs.{name}.models must be a list of folder names (letters, digits, . _ -)")
                models = []
            r["models"] = models
            try:
                if float(r["train_minutes"]) <= 0:
                    raise ValueError
            except (TypeError, ValueError):
                problems.append(f"text.rungs.{name}.train_minutes must be a positive number")
        rungs[name] = r
    tx["rungs"] = rungs
    return problems


def open_rungs(cfg, rnd):
    """Names of the text rungs a model of round `rnd` may use."""
    return [n for n, r in cfg["text"]["rungs"].items()
            if int(rnd) >= r["from_round"] and (n not in GPU_RUNGS or r["models"])]


def rung_opens(cfg):
    """{round: [rungs that open in that round]} for the rungs that can open at all."""
    out = {}
    for n, r in cfg["text"]["rungs"].items():
        if n not in GPU_RUNGS or r["models"]:
            out.setdefault(r["from_round"], []).append(n)
    return out


def load(comp: Path) -> dict:
    f = Path(comp) / SPEC_FILE
    if not f.exists():
        raise SpecError(f"spec file not found: {f}")
    try:
        raw = yaml.safe_load(f.read_text()) or {}
    except yaml.YAMLError as e:
        raise SpecError(f"{f} is not valid YAML: {e}")
    return normalise(raw)


def paths(comp: Path, cfg: dict = None) -> dict:
    comp = Path(comp)
    train = (cfg or {}).get("data", {}).get("train", "train.csv")
    test = (cfg or {}).get("data", {}).get("test", "test.csv")
    return {
        "raw_dir": comp / "data" / "raw",
        "raw_train": comp / "data" / "raw" / train,
        "raw_test": comp / "data" / "raw" / test,
        "split_dir": comp / "data" / "split",
        "dev": comp / "data" / "split" / "dev.csv",
        "dev_small": comp / "data" / "split" / "dev_small.csv",
        "holdout_small": comp / "data" / "split" / "holdout_small.csv",
        "holdout_features": comp / "data" / "split" / "holdout_features.csv",
        "split_info": comp / "data" / "split" / "split_info.json",
        "profile_dir": comp / "profile",
        "private_dir": comp / "referee_private",
        "holdout_full": comp / "referee_private" / "holdout_full.csv",
        "private_scores": comp / "referee_private" / "scores",
        "runs": comp / "runs",
        "leaderboard_dir": comp / "leaderboard",
        "jobs_work": comp / "jobs_work",
        "stress_dir": comp / "stress",
        "final_dir": comp / "final",
        "test_predictions_dir": comp / "test_predictions",
        "state": comp / "executor_state.json",
        "shared": shared_dir(comp),
    }


def binary_target(values, cfg):
    """The target as 0/1: 1 where the value equals task.positive_class.
    Numbers are compared as numbers (1 equals 1.0), everything else as text."""
    import numpy as np
    import pandas as pd
    s = pd.Series(values)
    pos = cfg["positive_class"]
    try:
        return (pd.to_numeric(s, errors="raise").astype(float) == float(pos)).to_numpy().astype(int)
    except (TypeError, ValueError):
        return (s.astype(str).str.strip() == str(pos).strip()).to_numpy().astype(int)


def target_values(values, cfg):
    """The target in the form the metrics take: 0/1 for a binary task, the class names as text for multiclass."""
    import numpy as np
    import pandas as pd
    if cfg["task_type"] == "binary":
        return binary_target(values, cfg)
    return pd.Series(values).astype(str).str.strip().to_numpy(dtype=object)


def strata(y):
    """Integer codes of the target values, for stratified sampling."""
    import numpy as np
    return np.unique(np.asarray(y).astype(str), return_inverse=True)[1]


def exact_text(path, column):
    """One column of a CSV file exactly as written, spaces around each value removed. Nothing is read as
    'missing': a value 'NA' stays the text 'NA' and an empty cell is the empty text."""
    import pandas as pd
    raw = pd.read_csv(path, usecols=[column], dtype=str, keep_default_na=False, na_filter=False)[column]
    return raw.str.strip().to_numpy(dtype=object)


def read_labeled(path, cfg, **kw):
    """Reads a labeled file. For a multiclass task the target is the exact text in the file
    (a class called 'NA' or '1.0' stays that)."""
    import pandas as pd
    kw.setdefault("low_memory", False)
    df = pd.read_csv(path, **kw)
    if cfg["task_type"] == "multiclass" and cfg["target_column"] in df.columns:
        df[cfg["target_column"]] = exact_text(path, cfg["target_column"])
    return df


def read_saved_predictions(path, cfg):
    """Reads a predictions file that the referee wrote earlier."""
    import pandas as pd
    if cfg["task_type"] == "multiclass" and not cfg["probabilities"]:
        return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    return pd.read_csv(path, dtype={cfg["id_column"]: str})
