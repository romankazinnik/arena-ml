"""Shared by train.py and predict.py: reads a file and turns columns into numbers.

Generic on purpose: it knows nothing about the task. Text columns become
integer codes ordered by how often a value occurs in training (unseen and
missing values get -1). Columns that look like dates or like ids are left out.
"""
import os

import numpy as np
import pandas as pd

ID = os.environ["ARENA_ID_COLUMN"]
TARGET = os.environ["ARENA_TARGET_COLUMN"]
POSITIVE = os.environ["ARENA_POSITIVE_CLASS"]
SCORE = os.environ["ARENA_SCORE_COLUMN"]
TRAIN_ONLY = [c for c in os.environ.get("ARENA_TRAIN_ONLY_COLUMNS", "").split(",") if c]
CORES = int(os.environ.get("ARENA_CORES", "4"))
TASK = os.environ.get("ARENA_TASK", "binary")
VALUE = os.environ.get("ARENA_VALUE", "")


def read(path):
    df = pd.read_csv(path, dtype={ID: str}, low_memory=False)
    if TASK == "multiclass" and TARGET in df.columns:     # class names exactly as written: 'NA' is a name, not a gap
        df[TARGET] = pd.read_csv(path, usecols=[TARGET], dtype=str, keep_default_na=False,
                                 na_filter=False)[TARGET].str.strip().to_numpy(dtype=object)
    return df


def classes(df):
    """Multiclass: the class names, sorted. Binary: None."""
    return sorted(set(df[TARGET])) if TASK == "multiclass" else None


def labels(df, names):
    """What the model is trained on: the class number (multiclass) or 0/1 (binary)."""
    if names is None:
        return target(df)
    return df[TARGET].map({c: i for i, c in enumerate(names)}).to_numpy()


def write(path, ids, proba, names):
    """Writes the predictions file from proba (rows x classes). Binary task: the positive class's probability.
    Multiclass task: the most probable class, or one column per class when the task is scored on probabilities."""
    proba = np.asarray(proba)
    if names is None:
        out = pd.DataFrame({ID: list(ids), SCORE: proba[:, 1]})
    elif VALUE == "probabilities":
        out = pd.DataFrame(proba, columns=list(names))
        out.insert(0, ID, list(ids))
    else:
        out = pd.DataFrame({ID: list(ids), SCORE: [names[i] for i in proba.argmax(axis=1)]})
    out.to_csv(path, index=False)


def target(df):
    col = df[TARGET]
    try:
        return (pd.to_numeric(col).astype(float) == float(POSITIVE)).astype(int).to_numpy()
    except (TypeError, ValueError):
        return (col.astype(str).str.strip() == POSITIVE.strip()).astype(int).to_numpy()


def _is_date(s):
    v = s.dropna().astype(str).head(500)
    if len(v) == 0 or v.str.len().median() < 8:
        return False
    return pd.to_datetime(v, errors="coerce", utc=True, format="mixed").notna().mean() > 0.95


def fit_plan(df):
    """Decides, from the training file only, what to do with each column."""
    plan = {}
    for c in df.columns:
        if c in (ID, TARGET) or c in TRAIN_ONLY:
            continue
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            plan[c] = {"kind": "number"}
        elif _is_date(s) or s.nunique() > 0.5 * len(s):
            continue                                   # dates and id-like text are not inputs
        else:
            order = s.astype(str).value_counts().index.tolist()
            plan[c] = {"kind": "code", "codes": {v: i for i, v in enumerate(order)}}
    return plan


def transform(df, plan):
    out = {}
    for c, p in plan.items():
        if c not in df.columns:
            out[c] = np.full(len(df), np.nan)
        elif p["kind"] == "number":
            out[c] = pd.to_numeric(df[c], errors="coerce").astype(float).to_numpy()
        else:
            codes = df[c].astype(str).map(p["codes"])
            out[c] = codes.where(df[c].notna(), -1).fillna(-1).astype(float).to_numpy()
    return pd.DataFrame(out, columns=list(plan))
