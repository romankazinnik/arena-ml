"""Reads the two files and proposes Part A of the setup Q&A.

Writes profile/profile.json and profile/profile.md: sizes, columns, the
proposed id and target, candidates for a time or group column, the target
rate by column, and how the test file differs from the training file.
Nothing here needs the spec; it runs before the spec exists.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

GROUP_HINTS = ("customer", "user", "account", "merchant", "card", "device", "client", "member", "ip")
TIME_HINTS = ("date", "time", "timestamp", "_dt", "_ts")
MAX_LEVELS = 30


def _kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    return "text"


def _looks_like_time(s: pd.Series) -> bool:
    vals = s.dropna()
    if len(vals) == 0 or _kind(s) != "text":
        return False
    sample = vals.sample(min(2000, len(vals)), random_state=0).astype(str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", utc=True)
    return bool(parsed.notna().mean() >= 0.95 and sample.str.len().median() >= 8)


def _column_profile(name, tr, te):
    out = {"name": name, "kind": _kind(tr), "missing_train": float(tr.isna().mean()),
           "unique_train": int(tr.nunique(dropna=True))}
    if te is not None:
        out.update(missing_test=float(te.isna().mean()), unique_test=int(te.nunique(dropna=True)))
    if out["kind"] == "numeric":
        q = tr.astype(float).quantile([0, .01, .5, .99, 1]).tolist()
        out["quantiles"] = {"min": q[0], "p1": q[1], "median": q[2], "p99": q[3], "max": q[4]}
    out["top_values"] = []
    if out["unique_train"] <= 0.5 * max(len(tr), 1):          # no top values for id-like columns
        top = tr.astype("string").value_counts(dropna=True).head(5)
        out["top_values"] = [{"value": str(k)[:40], "share": float(v / max(len(tr), 1))} for k, v in top.items()]
    return out


def _shift(name, tr, te, rng):
    """One number per column for 'how different is test': the Kolmogorov-Smirnov
    distance for numbers, the total variation distance of level shares for text."""
    if _kind(tr) == "numeric" and tr.nunique() > MAX_LEVELS:
        a, b = tr.dropna().astype(float).to_numpy(), te.dropna().astype(float).to_numpy()
        if len(a) == 0 or len(b) == 0:
            return {"column": name, "distance": None}
        a = rng.choice(a, min(len(a), 50000), replace=False)
        b = rng.choice(b, min(len(b), 50000), replace=False)
        grid = np.sort(np.concatenate([a, b]))
        d = np.abs(np.searchsorted(np.sort(a), grid, side="right") / len(a)
                   - np.searchsorted(np.sort(b), grid, side="right") / len(b)).max()
        return {"column": name, "distance": float(d), "measure": "ks"}
    pa = tr.astype("string").fillna("(missing)").value_counts(normalize=True)
    pb = te.astype("string").fillna("(missing)").value_counts(normalize=True)
    keys = pa.index.union(pb.index)
    d = 0.5 * float((pa.reindex(keys, fill_value=0) - pb.reindex(keys, fill_value=0)).abs().sum())
    unseen = float((~te.astype("string").fillna("(missing)").isin(pa.index)).mean())
    return {"column": name, "distance": d, "measure": "tv", "test_rows_with_unseen_level": unseen}


def _train_vs_test_auc(train, test, columns, rng):
    """Can a model tell a test row from a training row? 0.5 means no."""
    try:
        from sklearn.model_selection import cross_val_predict
        from sklearn.metrics import roc_auc_score
        from xgboost import XGBClassifier
    except Exception as e:                                   # pragma: no cover
        return {"auc": None, "note": f"not computed: {e}"}
    a = train[columns].sample(min(len(train), 100000), random_state=0)
    b = test[columns].sample(min(len(test), 100000), random_state=0)
    both = pd.concat([a, b], ignore_index=True)
    X = pd.DataFrame({c: (both[c].astype(float) if _kind(both[c]) != "text"
                          else both[c].astype("category").cat.codes.astype(float)) for c in columns})
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    model = XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.1, subsample=0.8,
                          colsample_bytree=0.8, n_jobs=4, random_state=0, verbosity=0)
    p = cross_val_predict(model, X, y, cv=3, method="predict_proba")[:, 1]
    model.fit(X, y)
    imp = sorted(zip(columns, model.feature_importances_.tolist()), key=lambda t: -t[1])[:8]
    return {"auc": float(roc_auc_score(y, p)), "rows_each": [len(a), len(b)],
            "most_telling_columns": [{"column": c, "importance": round(v, 4)} for c, v in imp]}


def _single_column_auc(train, y, columns, clock, rng):
    """AUC of each column alone against the target, the row number and the id
    included. An id or a row order that predicts the target is a property of
    how the file was built; the operator must rule on it before round 0."""
    from sklearn.metrics import roc_auc_score
    rows = []

    def add(name, values, how):
        v = pd.to_numeric(pd.Series(np.asarray(values)), errors="coerce").astype(float)
        ok = v.notna().to_numpy()
        if ok.sum() < 100 or y[ok].min() == y[ok].max() or v[ok].nunique() < 2:
            return
        a = float(roc_auc_score(y[ok], v[ok].to_numpy()))
        rows.append({"column": name, "auc": round(max(a, 1 - a), 4), "how": how,
                     "direction": "higher, more positives" if a >= 0.5 else "higher, fewer positives"})

    add("(row number in the file)", np.arange(len(train)), "position of the row")
    half = rng.permutation(len(train)) % 2
    for c in columns:
        s = train[c]
        if c in clock:
            t = pd.to_datetime(s, errors="coerce", utc=True)
            add(c, np.where(t.notna(), t.astype("int64"), np.nan), "the time")
        elif _kind(s) in ("numeric", "boolean"):
            add(c, s.astype(float), "the value")
        elif s.nunique(dropna=True) <= 0.5 * len(s):
            # text levels: positive rate of the level, computed on the other half of the rows
            lev = s.astype("string").fillna("(missing)").to_numpy()
            enc = np.full(len(s), np.nan)
            for h in (0, 1):
                rate = pd.Series(y[half != h]).groupby(lev[half != h]).mean()
                enc[half == h] = pd.Series(lev[half == h]).map(rate).fillna(float(y[half != h].mean())).to_numpy()
            add(c, enc, "positive rate of the level (other half of the rows)")
        else:
            add(c, s.astype(str).str.extract(r"(\d+)")[0], "the number inside the text")
    return sorted(rows, key=lambda r: -r["auc"])


def inspect(train_path, test_path, out_dir=None):
    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)
    rng = np.random.default_rng(0)
    notes = []
    common = [c for c in train.columns if c in test.columns]
    train_only = [c for c in train.columns if c not in test.columns]
    for c in train_only:                               # a target class called 'NA' or 'null' is a name, not a gap
        if train[c].isna().any() and _kind(train[c]) == "text":
            raw = pd.read_csv(train_path, usecols=[c], dtype=str, keep_default_na=False, na_filter=False)[c].str.strip()
            if not (raw == "").any():
                train[c] = raw.to_numpy(dtype=object)
                notes.append(f"column '{c}' holds values that look like 'missing' but are text (for example "
                             f"{sorted(set(raw[raw.isin(['NA', 'N/A', 'null', 'None', 'nan', 'NaN', 'NULL'])]))[:3]}); they are kept as values")
    test_only = [c for c in test.columns if c not in train.columns]
    if test_only:
        notes.append(f"columns in test but not in train: {test_only}")

    def id_like(col):                       # whole numbers or short text; a measurement or free text is not an id
        if _kind(train[col]) == "text":
            return bool(train[col].astype(str).str.len().median() < 60)
        return not pd.api.types.is_float_dtype(train[col]) or bool((train[col] % 1 == 0).all())

    ids = [c for c in common if train[c].notna().all() and test[c].notna().all()
           and train[c].is_unique and test[c].is_unique and id_like(c)]
    ids.sort(key=lambda c: (0 if "id" in c.lower() else 1, list(train.columns).index(c)))
    id_column = ids[0] if ids else None
    if not ids:
        notes.append("no column is unique in both files: the id column must be given by the operator")
    elif len(ids) > 1:
        notes.append(f"several columns are unique in both files {ids}; proposed id: {id_column}")

    target, task, positive = None, None, None
    if len(train_only) == 1:
        target = train_only[0]
    elif len(train_only) > 1:
        two = [c for c in train_only if train[c].nunique(dropna=True) == 2]
        few = [c for c in train_only if 2 <= train[c].nunique(dropna=True) <= 50]
        target = two[0] if len(two) == 1 else few[0] if len(few) == 1 else None
        notes.append(f"several columns exist only in train {train_only}; "
                     + (f"proposed target: {target}" if target else "the operator must name the target"))
    else:
        notes.append("no column exists only in train: the operator must name the target")
    target_info = None
    if target:
        vc = train[target].value_counts(dropna=False)
        if train[target].isna().any():
            notes.append(f"the target '{target}' has {int(train[target].isna().sum())} missing values")
        k = train[target].nunique(dropna=True)
        task = "binary" if k == 2 else "multiclass" if 2 < k <= 50 else "not a classification target"
        if task == "binary":
            positive = vc.dropna().index[-1] if vc.index.notna().all() else vc[vc.index.notna()].index[-1]
            positive = positive.item() if hasattr(positive, "item") else positive
        target_info = {"distinct_values": int(k),
                       "values": [{"value": str(v), "rows": int(n), "share": float(n / len(train))}
                                  for v, n in vc.head(60).items()]}

    feature_cols = [c for c in common if c != id_column]
    time_candidates = []
    for c in feature_cols:
        if _looks_like_time(train[c]):
            t = pd.to_datetime(train[c], errors="coerce", utc=True)
            tt = pd.to_datetime(test[c], errors="coerce", utc=True)
            time_candidates.append({"column": c, "train_first": str(t.min()), "train_last": str(t.max()),
                                    "test_first": str(tt.min()), "test_last": str(tt.max())})
        elif (_kind(train[c]) == "numeric" and any(h in c.lower() for h in TIME_HINTS)
              and "age" not in c.lower() and train[c].nunique() > 1000):
            time_candidates.append({"column": c, "note": "numeric column with a time-like name",
                                    "train_min": float(train[c].min()), "train_max": float(train[c].max()),
                                    "test_min": float(test[c].min()), "test_max": float(test[c].max())})
    group_candidates = []
    for c in feature_cols:
        nu = train[c].nunique(dropna=True)
        if 50 <= nu <= 0.5 * len(train) and any(h in c.lower() for h in GROUP_HINTS):
            seen = float(test[c].isin(train[c].dropna().unique()).mean())
            group_candidates.append({"column": c, "groups": int(nu), "rows_per_group": round(len(train) / nu, 1),
                                     "test_rows_in_groups_seen_in_train": seen})
    for c in train_only:                               # a train-only column that repeats: the test rows belong to other groups
        nu = train[c].nunique(dropna=True)
        if c != target and 2 <= nu <= 0.5 * len(train) and _kind(train[c]) == "text":
            group_candidates.append({"column": c, "groups": int(nu), "rows_per_group": round(len(train) / nu, 1),
                                     "test_rows_in_groups_seen_in_train": None, "train_only": True})
    text_candidates = []
    for c in feature_cols:
        if _kind(train[c]) == "text":
            v = train[c].dropna().astype(str)
            if len(v) and v.str.len().median() >= 60:
                words = v.str.split().str.len()
                text_candidates.append({"column": c, "median_characters": int(v.str.len().median()),
                                        "median_words": int(words.median()), "longest_words": int(words.max()),
                                        "missing_or_empty_train": float((train[c].isna() | (train[c].astype(str).str.strip() == "")).mean())})
    if text_candidates:
        notes.append("free-text column(s) found: " + ", ".join(f"`{d['column']}`" for d in text_candidates)
                     + ". This is a text task: name the text column in the spec (text.column).")

    columns = [_column_profile(c, train[c], test[c] if c in test.columns else None) for c in train.columns]
    rate_by = []
    if target and task == "binary":
        y = (train[target] == positive).astype(int)
        for c in feature_cols:
            if train[c].nunique(dropna=True) <= MAX_LEVELS:
                g = y.groupby(train[c].astype("string").fillna("(missing)")).agg(["size", "mean"])
                g = g[g["size"] >= 50].sort_values("size", ascending=False)
                rate_by.append({"column": c, "levels": [{"value": str(k)[:40], "rows": int(r["size"]),
                                                          "positive_rate": float(r["mean"])} for k, r in g.iterrows()]})
        for tc in time_candidates:
            if "train_first" in tc:
                t = pd.to_datetime(train[tc["column"]], errors="coerce", utc=True)
                bins = pd.cut(t.astype("int64"), 10, labels=False)
                g = y.groupby(bins).agg(["size", "mean"])
                tc["positive_rate_in_ten_equal_periods"] = [round(float(v), 5) for v in g["mean"]]
    solo = []
    if target and task == "binary":
        yy = (train[target] == positive).astype(int).to_numpy()
        if yy.min() != yy.max():
            try:
                solo = _single_column_auc(train, yy, [c for c in train.columns if c not in train_only],
                                          {t["column"] for t in time_candidates if "train_first" in t}, rng)
            except Exception as e:                     # the profile must never fail on one odd column
                notes.append(f"single-column AUC could not be computed: {type(e).__name__}: {e}")
        for r in solo:
            if r["column"] in (id_column, "(row number in the file)") and r["auc"] >= 0.55:
                notes.append(f"WARNING: {r['column']} alone predicts the target (AUC {r['auc']:.3f}). The id and the "
                             "row order are not things a deployed model has; rule on this before round 0.")
            elif r["how"] == "the time" and r["auc"] >= 0.55:
                notes.append(f"NOTE: the time column {r['column']} alone predicts the target (AUC {r['auc']:.3f}): "
                             "the positive rate changes over time. Check why before trusting a random hold-out.")

    # Date-time text columns are left out of the comparison: every value is new
    # in a later file, which says nothing about the other columns.
    clock = {t["column"] for t in time_candidates if "train_first" in t} | {d["column"] for d in text_candidates}
    compare = [c for c in feature_cols if c not in clock]
    shift = sorted((_shift(c, train[c], test[c], rng) for c in compare),
                   key=lambda d: -(d["distance"] or 0))
    if len(test) < 200:
        tvt = {"auc": None}
        notes.append(f"the test file has only {len(test)} rows: train and test cannot be compared from the files "
                     "(a competition that scores hidden rows gives only a few example rows)")
    else:
        try:
            tvt = _train_vs_test_auc(train, test, compare, rng) if compare else {"auc": None}
        except Exception as e:                         # the profile must never fail on this comparison
            tvt = {"auc": None}
            notes.append(f"the train-against-test model could not be computed: {type(e).__name__}: {e}")
    tvt["columns_left_out"] = sorted(clock)

    profile = {
        "files": {"train": {"rows": int(len(train)), "columns": int(train.shape[1])},
                  "test": {"rows": int(len(test)), "columns": int(test.shape[1])}},
        "proposed": {"id_column": id_column, "id_candidates": ids, "target_column": target,
                     "train_only_columns": [c for c in train_only if c != target],
                     "task_type": task, "positive_class": positive,
                     "submission_columns": [id_column, target] if id_column and target else None},
        "target": target_info, "time_candidates": time_candidates, "group_candidates": group_candidates,
        "text_candidates": text_candidates,
        "duplicates": {"fully_duplicated_train_rows": int(train.duplicated().sum()),
                       "ids_in_both_files": int(test[id_column].isin(train[id_column]).sum()) if id_column else None},
        "columns": columns, "positive_rate_by_column": rate_by, "single_column_auc": solo,
        "train_vs_test": {"model_auc": tvt, "per_column": shift}, "notes": notes,
    }
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "profile.json").write_text(json.dumps(profile, indent=1, default=str))
        (out_dir / "profile.md").write_text(to_markdown(profile))
    return profile


def to_markdown(p) -> str:
    pr, L = p["proposed"], []
    L += ["# Data profile", "",
          f"Train: {p['files']['train']['rows']:,} rows, {p['files']['train']['columns']} columns. "
          f"Test: {p['files']['test']['rows']:,} rows, {p['files']['test']['columns']} columns.", "",
          "## Proposed answers (Part A of the setup Q&A)", "",
          f"- Id column: `{pr['id_column']}`", f"- Target column: `{pr['target_column']}`",
          f"- Other train-only columns: {pr['train_only_columns'] or 'none'}",
          f"- Task: {pr['task_type']}" + (f"; positive class: `{pr['positive_class']}`" if pr["task_type"] == "binary"
                                           else f"; {(p.get('target') or {}).get('distinct_values', '?')} classes"),
          f"- Predictions file columns: {pr['submission_columns']}", ""]
    if p["target"]:
        L += ["Target values: " + "; ".join(f"`{v['value']}` {v['share']:.2%}" for v in p["target"]["values"]), ""]
    if p["notes"]:
        L += ["## Notes", ""] + [f"- {n}" for n in p["notes"]] + [""]
    L += ["## Time, group and text candidates", ""]
    L += [f"- time: `{t['column']}` " + json.dumps({k: v for k, v in t.items() if k != 'column'}) for t in p["time_candidates"]] or ["- time: none found"]
    L += [f"- group: `{g['column']}`: {g['groups']:,} groups, {g['rows_per_group']} rows each, "
          + ("the column is not in the test file, so every test row belongs to a group the training file does not have "
             "(hold out whole groups)" if g.get("train_only") else
             f"{g['test_rows_in_groups_seen_in_train']:.0%} of test rows in groups seen in train")
          for g in p["group_candidates"]] or ["- group: none found"]
    L += [f"- text: `{d['column']}`: median {d['median_words']} words ({d['median_characters']} characters), longest "
          f"{d['longest_words']} words, {d['missing_or_empty_train']:.1%} missing or empty" for d in p.get("text_candidates") or []]
    L += ["", "## Columns", "", "| column | kind | missing train | unique train | unique test | top values (share) |", "|---|---|---|---|---|---|"]
    for c in p["columns"]:
        top = ", ".join(f"{t['value']} ({t['share']:.1%})" for t in c["top_values"][:3])
        L.append(f"| {c['name']} | {c['kind']} | {c['missing_train']:.1%} | {c['unique_train']:,} | "
                 f"{c.get('unique_test', '')} | {top} |")
    tv = p["train_vs_test"]
    L += ["", "## Train against test", ""]
    if tv["model_auc"].get("auc") is not None:
        L += [f"A model separates test rows from training rows with AUC {tv['model_auc']['auc']:.3f} (0.5 = identical). "
              "Most telling columns: " + ", ".join(f"{d['column']} ({d['importance']})" for d in tv["model_auc"]["most_telling_columns"][:5]) + ".", ""]
    L += ["| column | distance | measure | test rows with unseen level |", "|---|---|---|---|"]
    for d in tv["per_column"][:15]:
        dist = "" if d["distance"] is None else f"{d['distance']:.3f}"
        unseen = d.get("test_rows_with_unseen_level")
        L.append(f"| {d['column']} | {dist} | {d.get('measure', '')} | {'' if unseen is None else f'{unseen:.1%}'} |")
    if p.get("single_column_auc"):
        L += ["", "## What each column alone is worth (AUC against the target)", "",
              "The row number and the id are included on purpose. 0.5 is no information.", "",
              "| column | AUC | direction | computed from |", "|---|---|---|---|"]
        L += [f"| {r['column']} | {r['auc']:.3f} | {r['direction']} | {r['how']} |" for r in p["single_column_auc"][:25]]
    if p["positive_rate_by_column"]:
        L += ["", "## Positive rate by column (levels with at least 50 rows)", ""]
        for r in p["positive_rate_by_column"]:
            L.append(f"- `{r['column']}`: " + "; ".join(f"{l['value']} {l['positive_rate']:.2%} (n={l['rows']:,})" for l in r["levels"][:8]))
    return "\n".join(L) + "\n"
