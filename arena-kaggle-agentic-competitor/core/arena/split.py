"""Makes the one data split of a competition, and the sample for the chats.

  data/split/dev.csv                labeled, for model building
  data/split/holdout_features.csv   no labels
  data/split/dev_small.csv          a few hundred rows of dev.csv, for quick trial runs
  data/split/holdout_small.csv      the first rows of holdout_features.csv, for quick trial runs
  referee_private/holdout_full.csv  labels + public/private half, referee only

The split is made once and frozen. The sample for the chats is cut from
dev.csv only, so no hold-out row and no hold-out label ever leaves the executor.
"""
import json
import zipfile

import numpy as np
import pandas as pd

from . import config


class SplitError(Exception):
    pass


def _holdout_mask(df, cfg, y, rng, info):
    h, method = cfg["holdout"], cfg["holdout"]["method"]
    if method in ("last_days", "day_blocks"):
        t = pd.to_datetime(df[cfg["time_column"]], errors="coerce", utc=True)
        if t.isna().any():
            raise SplitError(f"{int(t.isna().sum())} values of '{cfg['time_column']}' are not dates")
        info.update(first=str(t.min()), last=str(t.max()))
        if method == "last_days":
            cutoff = t.max().normalize() + pd.Timedelta(days=1) - pd.Timedelta(days=int(h["last_days"]))
            info["cutoff"] = str(cutoff)
            return (t >= cutoff).to_numpy()
        # Whole days from the first N days, every k-th day. For data whose
        # recent labels are incomplete: the hold-out comes from the oldest period.
        day = (t - t.min().normalize()).dt.days
        first, every = int(h["first_days"]), int(h["every"])
        if every < 2:
            raise SplitError("holdout.every must be 2 or more")
        info.update(first_days=first, every=every)
        return ((day < first) & (day % every == every - 1)).to_numpy()
    if method == "group":
        groups = df[cfg["group_column"]].astype(str)
        uniq = np.array(sorted(groups.unique()))
        rng.shuffle(uniq)
        held = set(uniq[: max(1, int(round(len(uniq) * float(h["fraction"]))))])
        info.update(holdout_group_count=len(held), group_count=len(uniq))
        return groups.isin(held).to_numpy()
    mask = np.zeros(len(df), dtype=bool)                      # random_stratified
    for v in np.unique(y):
        idx = np.flatnonzero(y == v)
        rng.shuffle(idx)
        mask[idx[: int(round(len(idx) * float(h["fraction"])))]] = True
    return mask


def check_columns(df, test_columns, cfg):
    """Problems that only the data can show. Returns a list of messages."""
    idc, tgt, problems = cfg["id_column"], cfg["target_column"], []
    for c in [idc, tgt] + cfg["train_only_columns"] + [x for x in (cfg["time_column"], cfg["group_column"]) if x]:
        if c not in df.columns:
            problems.append(f"column '{c}' named in the spec is not in the training file")
    if problems:
        return problems
    if idc not in test_columns:
        problems.append(f"id column '{idc}' is not in the test file")
    if tgt in test_columns:
        problems.append(f"target column '{tgt}' is also in the test file")
    if df[idc].duplicated().any():
        problems.append(f"id column '{idc}' has duplicate values in the training file")
    if df[tgt].isna().any() or (df[tgt].astype(str).str.strip() == "").any():
        problems.append(f"target column '{tgt}' has missing values")
    if cfg["task_type"] == "multiclass":
        counts = df[tgt].astype(str).str.strip().value_counts()
        if len(counts) < 2:
            problems.append(f"the target '{tgt}' has only one value: {list(counts.index)}")
        elif len(counts) > 1000:
            problems.append(f"the target '{tgt}' has {len(counts)} distinct values: not a classification target")
        elif counts.min() < 2:
            problems.append(f"these classes have a single row and cannot be split: {list(counts[counts < 2].index)[:10]}")
    else:
        y = config.binary_target(df[tgt], cfg)
        if y.min() == y.max():
            problems.append(f"no row (or every row) has target equal to positive_class={cfg['positive_class']!r}; "
                            f"values found: {sorted(map(str, pd.unique(df[tgt])))[:10]}")
    tx = cfg.get("text_column")
    if tx and tx not in df.columns:
        problems.append(f"text column '{tx}' named in the spec is not in the training file")
    elif tx and tx not in test_columns:
        problems.append(f"text column '{tx}' is not in the test file")
    hidden = [c for c in df.columns if c not in test_columns and c != tgt and c not in cfg["train_only_columns"]]
    if hidden:
        problems.append(f"columns exist only in train but are not listed in data.train_only_columns: {hidden}")
    return problems


def make_split(comp, force=False):
    cfg = config.load(comp)
    P = config.paths(comp, cfg)
    if P["dev"].exists() and not force:
        raise SplitError("a split already exists and is frozen (use --force only to restart the competition)")
    for key in ("raw_train", "raw_test"):
        if not P[key].exists():
            raise SplitError(f"data file not found: {P[key]}")
    df = config.read_labeled(P["raw_train"], cfg)
    test_columns = list(pd.read_csv(P["raw_test"], nrows=0).columns)
    problems = check_columns(df, test_columns, cfg)
    if problems:
        raise SplitError("the data does not match the spec:\n  - " + "\n  - ".join(problems))
    idc, tgt = cfg["id_column"], cfg["target_column"]
    multi = cfg["task_type"] == "multiclass"
    y = config.strata(config.target_values(df[tgt], cfg)) if multi else config.binary_target(df[tgt], cfg)
    rng = np.random.default_rng(int(cfg["holdout"]["seed"]))
    info = {"method": cfg["holdout"]["method"], "task": cfg["task_type"]}
    is_hold = _holdout_mask(df, cfg, y, rng, info)
    dev, hold, yh, yd = df[~is_hold].copy(), df[is_hold].copy(), y[is_hold], y[~is_hold]
    if len(dev) == 0 or len(hold) == 0:
        raise SplitError("the split left the development set or the hold-out empty")
    if multi:
        missing = sorted(set(df[tgt].astype(str).str.strip()) - set(dev[tgt].astype(str).str.strip()))
        if missing:
            raise SplitError(f"these classes have no row left in the development set: {missing[:10]}")
        if len(hold) < 50:
            raise SplitError(f"the hold-out has only {len(hold)} rows; it needs at least 50")
    else:
        for name, yy in (("development set", yd), ("hold-out", yh)):
            if yy.min() == yy.max():
                raise SplitError(f"the {name} contains only one class")
        if yh.sum() < 20:
            raise SplitError(f"the hold-out has only {int(yh.sum())} positive rows; it needs at least 20")

    half = np.array(["public"] * len(hold), dtype=object)     # public / private
    share_private = 1.0 - float(cfg["holdout"]["public_share"])
    if cfg["holdout"]["method"] == "group":                    # whole groups, so the halves share no group
        g = hold[cfg["group_column"]].astype(str).to_numpy()
        uniq = np.array(sorted(set(g)))
        rng.shuffle(uniq)
        private = set(uniq[: max(1, int(round(len(uniq) * share_private)))])
        half[np.isin(g, list(private))] = "private"
        info.update(public_groups=len(uniq) - len(private), private_groups=len(private))
    else:                                                      # stratified by the target
        for v in np.unique(yh):
            idx = np.flatnonzero(yh == v)
            rng.shuffle(idx)
            half[idx[: int(round(len(idx) * share_private))]] = "private"
    if (half == "public").sum() == 0 or (half == "private").sum() == 0:
        raise SplitError("one half of the hold-out is empty; use a larger holdout.fraction")
    hold["_half"] = half

    P["split_dir"].mkdir(parents=True, exist_ok=True)
    P["private_dir"].mkdir(parents=True, exist_ok=True)
    hidden = [tgt] + [c for c in cfg["train_only_columns"] if c in hold.columns]
    hold.to_csv(P["holdout_full"], index=False)
    features = hold.drop(columns=hidden + ["_half"])
    features.to_csv(P["holdout_features"], index=False)
    features.head(SMALL_ROWS).to_csv(P["holdout_small"], index=False)
    _small(dev, yd, rng).to_csv(P["dev_small"], index=False)
    (P["private_dir"] / "README.txt").write_text("Referee only. No agent may read this folder.\n")
    dev.to_csv(P["dev"], index=False)                         # written last: its presence means "split done"
    info.update(dev_rows=int(len(dev)), holdout_rows=int(len(hold)),
                public_rows=int((half == "public").sum()), private_rows=int((half == "private").sum()),
                id_column=idc, hidden_columns=hidden)
    if multi:
        names = lambda frame: frame[tgt].astype(str).str.strip()
        classes = sorted(set(names(df)))
        pub, prv = names(hold[half == "public"]), names(hold[half == "private"])
        info.update(classes=classes, class_count=len(classes),
                    smallest_class_rows_dev=int(names(dev).value_counts().min()),
                    classes_missing_in_public_half=sorted(set(classes) - set(pub)),
                    classes_missing_in_private_half=sorted(set(classes) - set(prv)))
    else:
        info.update(dev_positives=int(yd.sum()), dev_positive_rate=float(yd.mean()),
                    holdout_positives=int(yh.sum()), holdout_positive_rate=float(yh.mean()),
                    public_positives=int(((half == "public") & (yh == 1)).sum()),
                    private_positives=int(((half == "private") & (yh == 1)).sum()))
    P["split_info"].write_text(json.dumps(info, indent=2))
    return info


SMALL_ROWS = 300


def _small(dev, y, rng):
    """A few hundred development rows with every class present, for quick trial runs."""
    if len(dev) <= SMALL_ROWS:
        return dev
    keep = []
    for v in np.unique(y):
        idx = np.flatnonzero(y == v)
        keep.append(rng.choice(idx, min(len(idx), max(2, int(round(SMALL_ROWS * len(idx) / len(dev))))), replace=False))
    return dev.iloc[np.sort(np.concatenate(keep))]


def ensure_small(comp):
    """Makes the two small files for a split that was made by an older version."""
    cfg = config.load(comp)
    P = config.paths(comp, cfg)
    if P["dev"].exists() and not (P["dev_small"].exists() and P["holdout_small"].exists()):
        dev = config.read_labeled(P["dev"], cfg)
        y = config.strata(config.target_values(dev[cfg["target_column"]], cfg))
        _small(dev, y, np.random.default_rng(int(cfg["holdout"]["seed"]) + 11)).to_csv(P["dev_small"], index=False)
        pd.read_csv(P["holdout_features"], low_memory=False, nrows=SMALL_ROWS).to_csv(P["holdout_small"], index=False)


def make_sample(comp, out_dir):
    """Writes sample.zip into out_dir: a stratified sample of the development
    rows (dev_sample.csv), a sample of unlabeled test rows (test_sample.csv)
    and a note on how it was cut. Returns a summary."""
    cfg = config.load(comp)
    P = config.paths(comp, cfg)
    if not P["dev"].exists():
        raise SplitError("no split yet: the sample is cut from the development rows")
    sc = cfg["sample_for_chats"]
    rng = np.random.default_rng(int(cfg["holdout"]["seed"]) + 7)
    dev = config.read_labeled(P["dev"], cfg)
    if cfg["task_type"] == "multiclass":
        return _sample_multiclass(dev, cfg, P, sc, rng, out_dir)
    y = config.binary_target(dev[cfg["target_column"]], cfg)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rows = int(sc["rows"])
    if len(dev) <= rows:                                       # the whole development set fits
        n_pos, n_neg = len(pos), len(neg)
    else:
        # Rare positives: keep them all (up to a cap). Common positives: keep their natural share.
        natural = int(round(rows * len(pos) / len(dev)))
        n_pos = min(len(pos), max(natural, min(int(sc["keep_all_positives_up_to"]), rows // 2)), max(1, rows - 1))
        n_neg = min(len(neg), max(1, rows - n_pos))
    keep = np.sort(np.r_[rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)])
    drop = [c for c in sc["drop_columns"] if c in dev.columns and c not in (cfg["id_column"], cfg["target_column"])]
    sample = dev.iloc[keep].drop(columns=drop)
    test = pd.read_csv(P["raw_test"], low_memory=False)
    test_sample = test.sample(min(len(test), int(sc["test_rows"])), random_state=0).drop(
        columns=[c for c in drop if c in test.columns])
    note = {
        "dev_rows_total": int(len(dev)), "dev_positives_total": int(len(pos)),
        "sample_rows": int(len(sample)), "sample_positives": int(n_pos), "sample_negatives": int(n_neg),
        "weight_of_a_sampled_positive": float(len(pos) / n_pos), "weight_of_a_sampled_negative": float(len(neg) / max(n_neg, 1)),
        "true_positive_rate_in_dev": float(y.mean()), "positive_rate_in_sample": float(n_pos / len(sample)),
        "test_rows_total": int(len(test)), "test_sample_rows": int(len(test_sample)), "dropped_columns": drop,
    }
    rate_true, rate_sample = note["true_positive_rate_in_dev"], note["positive_rate_in_sample"]
    if len(sample) == len(dev):
        note["warning"] = "The sample is the whole development set. Only the executor's numbers count for scoring."
    elif abs(rate_sample - rate_true) <= 0.02 * max(rate_true, 1e-9) + 1e-4:
        note["warning"] = ("The sample keeps the natural share of positives. Counts per key are smaller than in the "
                           "full data. Numbers from it are hints; only the executor's numbers count.")
    else:
        note["warning"] = (f"The sample {'over' if rate_sample > rate_true else 'under'}-represents positives "
                           f"({rate_sample:.3f} in the sample, {rate_true:.3f} in the development rows); use the two "
                           "weights above to correct rates. Counts per key are smaller than in the full data. "
                           "Numbers from it are hints; only the executor's numbers count.")
    return _write_sample(out_dir, sample, test_sample, note)


def _write_sample(out_dir, sample, test_sample, note):
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "sample.zip.part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("dev_sample.csv", sample.to_csv(index=False))
        z.writestr("test_sample.csv", test_sample.to_csv(index=False))
        z.writestr("sample_note.json", json.dumps(note, indent=2))
    tmp.replace(out_dir / "sample.zip")
    return note


def _sample_multiclass(dev, cfg, P, sc, rng, out_dir):
    """The whole development set when it fits; otherwise the same share of every class (at least 20 rows each)."""
    rows, names = int(sc["rows"]), dev[cfg["target_column"]].astype(str).str.strip()
    if len(dev) <= rows:
        keep = np.arange(len(dev))
    else:
        keep = np.sort(np.concatenate([
            rng.choice(idx, min(len(idx), max(20, int(round(rows * len(idx) / len(dev))))), replace=False)
            for idx in (np.flatnonzero((names == v).to_numpy()) for v in sorted(set(names)))]))
    drop = [c for c in sc["drop_columns"] if c in dev.columns and c not in (cfg["id_column"], cfg["target_column"])]
    sample = dev.iloc[keep].drop(columns=drop)
    test = pd.read_csv(P["raw_test"], low_memory=False)
    test_sample = test.sample(min(len(test), int(sc["test_rows"])), random_state=0).drop(
        columns=[c for c in drop if c in test.columns])
    note = {"dev_rows_total": int(len(dev)), "sample_rows": int(len(sample)),
            "rows_per_class_in_dev": {str(k): int(v) for k, v in names.value_counts().sort_index().items()},
            "test_rows_total": int(len(test)), "test_sample_rows": int(len(test_sample)), "dropped_columns": drop,
            "warning": ("The sample is the whole development set." if len(sample) == len(dev) else
                        "The sample keeps about the same share of every class; small classes keep at least 20 rows.")
                       + " Only the executor's numbers count for scoring."}
    return _write_sample(out_dir, sample, test_sample, note)
