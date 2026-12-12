"""The adapter: one small script per competition that turns its raw files into the kit's shape.

The kit's shape is one CSV file with an id column, input columns and, in the training file, one target
column that holds the class of the row. A competition whose files look different (several 0/1 target
columns, a parquet file, a column to rename) gets a script with one function:

    def adapt(df):        # one raw file as a pandas DataFrame
        ...
        return df         # the same rows in the same order

Rules, checked when the competition is created:
  - one row out for every row in, in the same order;
  - a row's output depends on that row only: nothing is fitted, counted, sorted or looked up across rows;
  - only pandas, numpy and the standard library; no other file is read.
The same script then runs on the training file, on the test file and inside a Kaggle notebook, so the
competition's own files never need editing by hand. The kit itself holds no competition's adapter.
"""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

FILE, NOTE = "adapter.py", "adapter.json"


class AdapterError(Exception):
    pass


def load(path):
    """The adapt function of an adapter script."""
    path = Path(path)
    try:
        spec = importlib.util.spec_from_file_location(f"arena_adapter_{abs(hash(str(path)))}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as e:
        raise AdapterError(f"{path} cannot be loaded: {type(e).__name__}: {e}")
    fn = getattr(module, "adapt", None)
    if not callable(fn):
        raise AdapterError(f"{path} has no function  adapt(df)")
    return fn


def read_raw(path):
    """A raw file as a DataFrame: .csv, .tsv or .parquet."""
    path = Path(path)
    kind = path.suffix.lower()
    if kind == ".parquet":
        return pd.read_parquet(path)
    if kind in (".csv", ".tsv", ".txt"):
        return pd.read_csv(path, sep="\t" if kind == ".tsv" else ",", low_memory=False)
    raise AdapterError(f"{path.name}: the kit reads .csv, .tsv and .parquet files, not '{kind}'")


def run(fn, df, what):
    """adapt() of a copy of df, with the checks that hold for any input."""
    try:
        out = fn(df.copy())
    except Exception as e:
        raise AdapterError(f"adapt() failed on {what}: {type(e).__name__}: {e}")
    if not isinstance(out, pd.DataFrame):
        raise AdapterError(f"adapt() returned a {type(out).__name__} for {what}; it must return a DataFrame")
    if len(out) != len(df):
        raise AdapterError(f"adapt() returned {len(out):,} rows for the {len(df):,} rows of {what}; it must keep every row")
    names = [str(c) for c in out.columns]
    if len(set(names)) != len(names):
        raise AdapterError(f"adapt() returned columns with the same name for {what}: {sorted(n for n in set(names) if names.count(n) > 1)}")
    return out.reset_index(drop=True)


def _same(a, b):
    """Are two adapted frames the same rows? Numbers are compared as numbers, everything else as text."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.allclose(x.to_numpy(dtype=float), y.to_numpy(dtype=float), equal_nan=True, rtol=0, atol=1e-12):
                return False
        elif (x.isna() != y.isna()).any() or (x[x.notna()].astype(str).to_numpy() != y[y.notna()].astype(str).to_numpy()).any():
            return False
    return True


def check(fn, train, test):
    """Runs the adapter on both files and checks the rules. Returns (adapted train, adapted test).
    Raises AdapterError with what is wrong."""
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    out_train, out_test = run(fn, train, "the training file"), run(fn, test, "the test file")
    for name, raw, out in (("training", train, out_train), ("test", test, out_test)):
        n = len(raw)
        if n == 0:
            raise AdapterError(f"the {name} file has no rows")
        parts = {"its first rows": list(range(min(n, 200))), "its last rows": list(range(max(0, n - 200), n)),
                 "three single rows": sorted({0, n // 2, n - 1})}
        for label, rows in parts.items():
            alone = run(fn, raw.iloc[rows], f"{label} of the {name} file")
            if not _same(alone, out.iloc[rows].reset_index(drop=True)):
                raise AdapterError(
                    f"adapt() gives other values for {label} of the {name} file when it gets them alone than when it gets "
                    "the whole file. A row's output must depend on that row only and the order must stay: remove anything "
                    "that sorts, shuffles, counts, averages or fits across rows")
        first = raw.iloc[:200]
        if not _same(run(fn, first, f"the {name} file"), run(fn, first, f"the {name} file")):
            raise AdapterError(f"adapt() gives different results for the same rows of the {name} file: remove anything random")
    extra = [c for c in out_test.columns if c not in out_train.columns]
    if extra:
        raise AdapterError(f"the adapted test file has columns the adapted training file lacks: {extra}")
    if not [c for c in out_train.columns if c not in out_test.columns]:
        raise AdapterError("the adapted training file has no column that the adapted test file lacks: the target column is missing")
    return out_train, out_test


def install(comp, script, train_path, test_path):
    """Checks the adapter and writes the adapted files as the competition's two files.
    Returns a summary for printing. The originals stay where they are; links to them are kept beside."""
    comp, script = Path(comp), Path(script)
    fn = load(script)
    train_path, test_path = Path(train_path), Path(test_path)
    train, test = read_raw(train_path), read_raw(test_path)
    out_train, out_test = check(fn, train, test)
    raw, original = comp / "data" / "raw", comp / "data" / "original"
    raw.mkdir(parents=True, exist_ok=True)
    if original.exists():
        shutil.rmtree(original)
    original.mkdir(parents=True)
    for label, src, out in (("train.csv", train_path, out_train), ("test.csv", test_path, out_test)):
        (original / src.name).symlink_to(src)
        dst = raw / label
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        out.to_csv(dst, index=False)
    if script.resolve() != (comp / FILE).resolve():
        shutil.copyfile(script, comp / FILE)
    (comp / NOTE).write_text(json.dumps({"train": train_path.name, "test": test_path.name}, indent=1))
    return {"train_rows": len(train), "test_rows": len(test),
            "train_before": [str(c) for c in train.columns], "train_after": [str(c) for c in out_train.columns],
            "test_before": [str(c) for c in test.columns], "test_after": [str(c) for c in out_test.columns]}


def note(comp):
    """{'train': original file name, 'test': original file name} when the competition has an adapter, else None."""
    f = Path(comp) / NOTE
    return json.loads(f.read_text()) if f.exists() and (Path(comp) / FILE).exists() else None
