"""Shared by train.py and predict.py of a text model: reads a file, names the classes, writes predictions.

Everything about the task comes from the environment the referee sets; nothing here knows the task.
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ID = os.environ["ARENA_ID_COLUMN"]
TARGET = os.environ["ARENA_TARGET_COLUMN"]
SCORE = os.environ["ARENA_SCORE_COLUMN"]
TEXT = os.environ["ARENA_TEXT_COLUMN"]
TASK = os.environ.get("ARENA_TASK", "multiclass")
VALUE = os.environ.get("ARENA_VALUE", "")
POSITIVE = os.environ.get("ARENA_POSITIVE_CLASS", "1")
CORES = int(os.environ.get("ARENA_CORES", "4"))
MODELS_DIR = Path(os.environ.get("ARENA_MODELS_DIR", "."))


def read(path):
    """The file with the id as text, the text never missing, and a multiclass target as the exact text in the file."""
    df = pd.read_csv(path, dtype={ID: str}, low_memory=False)
    if TASK == "multiclass" and TARGET in df.columns:     # class names exactly as written: 'NA' is a name, not a gap
        df[TARGET] = pd.read_csv(path, usecols=[TARGET], dtype=str, keep_default_na=False,
                                 na_filter=False)[TARGET].str.strip().to_numpy(dtype=object)
    df[TEXT] = df[TEXT].fillna("").astype(str)
    return df


def labels(df):
    """(class names, class number of every row). Binary task: the names are ['0', '1'] and 1 is the positive class."""
    if TASK == "binary":
        col = df[TARGET]
        try:
            y = pd.to_numeric(col).astype(float) == float(POSITIVE)
        except (TypeError, ValueError):
            y = col.astype(str).str.strip() == POSITIVE.strip()
        return ["0", "1"], y.astype(int).to_numpy()
    names = sorted(set(df[TARGET]))
    return names, df[TARGET].map({c: i for i, c in enumerate(names)}).to_numpy()


def write(path, ids, proba, names):
    """Writes the predictions file from proba (rows x classes). Binary task: the positive class's probability.
    Multiclass task: the most probable class, or one column per class when the task is scored on probabilities."""
    proba = np.asarray(proba)
    if TASK == "multiclass" and VALUE == "probabilities":
        out = pd.DataFrame(proba, columns=list(names))
        out.insert(0, ID, list(ids))
    else:
        value = [names[i] for i in proba.argmax(axis=1)] if TASK == "multiclass" else proba[:, 1]
        out = pd.DataFrame({ID: list(ids), SCORE: value})
    out.to_csv(path, index=False)


def base_model():
    """Folder of the pretrained model named on the 'base_model:' line of SUBMISSION.md (one place to change it)."""
    text = (Path(__file__).parent / "SUBMISSION.md").read_text()
    m = re.search(r"^\s*base_model\s*[:=]\s*`?([A-Za-z0-9._\-]+)`?\s*$", text, re.M)
    if not m:
        raise SystemExit("SUBMISSION.md has no line 'base_model: <name>'")
    folder = MODELS_DIR / m.group(1)
    if not (folder / "config.json").exists():
        raise SystemExit(f"the model folder {folder} does not exist or has no config.json")
    return m.group(1), folder
