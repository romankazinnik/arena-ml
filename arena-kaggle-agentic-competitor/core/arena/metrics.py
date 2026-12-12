"""Metrics. Every metric is 'higher is better'.

A metric is a function (y, s, param) -> float. Binary task: y is 0/1, s is the
score, param is the metric's one number (a false-positive rate, a block rate)
or None. Multiclass task: y is the true class of each row and s the predicted
class (names, or integer codes over one shared class list). When the task is
scored on probabilities, s is a rows x classes matrix and y the class numbers
(columns of s); the class metrics then use the most probable class.
To add a metric, write the function and add it to METRICS and TASKS.
"""
import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def threshold_at_fpr(y, s, fpr):
    """Threshold such that rows with score > threshold have a false-positive
    rate of at most fpr. Ties at the threshold are never flagged."""
    neg = np.sort(np.asarray(s, dtype=float)[np.asarray(y) == 0])[::-1]
    if len(neg) == 0:
        raise ValueError("no negative rows: false-positive rate is undefined")
    k = int(np.floor(fpr * len(neg)))
    return -np.inf if k >= len(neg) else float(neg[k])


def threshold_at_block_rate(s, rate):
    """Threshold such that at most a share `rate` of all rows has score > threshold."""
    srt = np.sort(np.asarray(s, dtype=float))[::-1]
    k = int(np.floor(rate * len(srt)))
    return -np.inf if k >= len(srt) else float(srt[k])


def _need_both(y):
    y = np.asarray(y)
    if y.min() == y.max():
        raise ValueError("only one class present: the metric is undefined")


def roc_auc(y, s, param=None):
    s = np.asarray(s, dtype=float)
    if s.ndim == 2:                                            # multiclass: each class against the rest, then the mean
        from scipy.stats import rankdata
        y, vals = np.asarray(y, dtype=int), []
        for k in range(s.shape[1]):
            pos = y == k
            n_pos = int(pos.sum())
            if 0 < n_pos < len(y):                             # a class absent from these rows has no AUC
                ranks = rankdata(s[:, k])
                vals.append((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(y) - n_pos)))
        return float(np.mean(vals)) if vals else float("nan")
    _need_both(y)
    return float(roc_auc_score(y, s))


def pr_auc(y, s, param=None):
    _need_both(y)
    return float(average_precision_score(y, s))


def recall_at_fpr(y, s, param):
    _need_both(y)
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    return float((s[y == 1] > threshold_at_fpr(y, s, param)).mean())


def precision_at_block_rate(y, s, param):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    flagged = s > threshold_at_block_rate(s, param)
    return float(y[flagged].mean()) if flagged.any() else 0.0


def recall_at_block_rate(y, s, param):
    _need_both(y)
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    return float((s[y == 1] > threshold_at_block_rate(s, param)).mean())


def neg_log_loss(y, s, param=None):
    s = np.asarray(s, dtype=float)
    if s.ndim == 2:                                            # multiclass: minus the mean log of the true class's probability
        p = np.clip(s[np.arange(len(s)), np.asarray(y, dtype=int)], 1e-15, 1.0)
        return float(np.mean(np.log(p)))
    _need_both(y)
    return -float(log_loss(y, np.clip(s, 1e-7, 1 - 1e-7), labels=[0, 1]))


def map_at_k(y, s, k):
    """Mean over rows of 1 / (place of the true class among the k most probable classes), 0 when it is not among them."""
    s = np.asarray(s, dtype=float)
    top = np.argsort(-s, axis=1, kind="stable")[:, :int(k)]
    hit = top == np.asarray(y, dtype=int)[:, None]
    return float((hit / np.arange(1, top.shape[1] + 1)).sum(axis=1).mean())


def hard(s):
    """Class numbers from a probabilities matrix (the most probable class); anything else unchanged."""
    s = np.asarray(s)
    return s.argmax(axis=1) if s.ndim == 2 else s


def codes(y, s):
    """Two arrays of class names -> integer codes over one shared class list, and that list.
    Arrays that are already integer codes are returned unchanged (class list None)."""
    y, s = np.asarray(y), np.asarray(s)
    if y.dtype.kind in "iu" and s.dtype.kind in "iu":
        return y, s, None
    classes, inv = np.unique(np.concatenate([y.astype(str), s.astype(str)]), return_inverse=True)
    return inv[:len(y)], inv[len(y):], classes


def confusion(y, s):
    """Rows = true class, columns = predicted class (integer codes)."""
    k = int(max(y.max(), s.max())) + 1
    return np.bincount(y * k + s, minlength=k * k).reshape(k, k)


def balanced_accuracy(y, s, param=None):
    """Mean over the true classes of the share of each class's rows predicted correctly."""
    y, s, _ = codes(y, hard(s))
    c = confusion(y, s)
    support = c.sum(axis=1)
    return float((np.diag(c)[support > 0] / support[support > 0]).mean())


def accuracy(y, s, param=None):
    y, s, _ = codes(y, hard(s))
    return float((y == s).mean())


def macro_f1(y, s, param=None):
    """Mean F1 over every class that is true or predicted at least once."""
    y, s, _ = codes(y, hard(s))
    c = confusion(y, s)
    tp = np.diag(c).astype(float)
    denom = c.sum(axis=0) + c.sum(axis=1)                      # 2*tp + fp + fn
    return float((2 * tp[denom > 0] / denom[denom > 0]).mean())


# name -> (function, needs a parameter)
METRICS = {
    "balanced_accuracy": (balanced_accuracy, False),
    "accuracy": (accuracy, False),
    "macro_f1": (macro_f1, False),
    "roc_auc": (roc_auc, False),
    "pr_auc": (pr_auc, False),
    "recall_at_fpr": (recall_at_fpr, True),
    "precision_at_block_rate": (precision_at_block_rate, True),
    "recall_at_block_rate": (recall_at_block_rate, True),
    "neg_log_loss": (neg_log_loss, False),
    "map_at_k": (map_at_k, True),
}

# which task types a metric exists for
TASKS = {name: ("multiclass",) for name in ("balanced_accuracy", "accuracy", "macro_f1", "map_at_k")}
TASKS.update({name: ("binary",) for name in METRICS if name not in TASKS})
TASKS["neg_log_loss"] = TASKS["roc_auc"] = ("binary", "multiclass")
# multiclass metrics that need one probability per class instead of one predicted class
NEEDS_PROBABILITIES = ("neg_log_loss", "map_at_k", "roc_auc")


def available(task):
    return sorted(k for k, v in TASKS.items() if task in v)


def check_metric(name, param, where, task="binary"):
    if name not in METRICS:
        return [f"{where}: unknown metric '{name}'. Available for a {task} task: {available(task)}"]
    if task not in TASKS[name]:
        return [f"{where}: '{name}' is a {TASKS[name][0]} metric and the task is {task}. Available: {available(task)}"]
    needs = METRICS[name][1]
    if name == "map_at_k":
        if param is None or float(param) != int(param) or not 1 <= int(param) <= 10:
            return [f"{where}: 'map_at_k' needs a whole number from 1 to 10, for example map_at_k@3"]
        return []
    if needs and param is None:
        return [f"{where}: '{name}' needs a number, for example {name}@0.01"]
    if needs and not 0 < float(param) < 1:
        return [f"{where}: the number for '{name}' must be between 0 and 1"]
    return []


def label(name, param):
    return name if param is None or not METRICS[name][1] else f"{name}@{param:g}"


def compute(name, param, y, s):
    return METRICS[name][0](y, s, param)


def primary(y, s, cfg):
    m = cfg["metric"]
    return compute(m["primary_name"], m["primary_param"], y, s)


def _multi(cfg):
    return cfg.get("task_type") == "multiclass"


def _usable(y, cfg):
    """Can the primary metric be computed on these rows? Binary metrics need both classes."""
    return len(y) > 0 and (_multi(cfg) or y.min() != y.max())


def group_parts(groups):
    """Integer group codes -> the row numbers of each group (None when there are no groups)."""
    if groups is None:
        return None
    groups = np.asarray(groups)
    order = np.argsort(groups, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(groups[order])) + 1)


def resample(n, parts, rng):
    """Row numbers of one bootstrap resample. With groups, whole groups are drawn: rows of one
    group are not independent, and drawing rows one by one would understate the noise."""
    if parts is None:
        return rng.integers(0, n, n)
    return np.concatenate([parts[i] for i in rng.integers(0, len(parts), len(parts))])


def group_codes(values):
    """Integer codes of a group column, or None when there is no group column."""
    if values is None:
        return None
    return np.unique(np.asarray(values).astype(str), return_inverse=True)[1]


def all_metrics_multiclass(y, s, cfg, names=None):
    """names: the class of each column when s is a probabilities matrix (y then holds class numbers)."""
    proba = np.ndim(s) == 2
    if proba:
        yc, sc, full, classes = np.asarray(y, dtype=int), hard(s), np.asarray(s, dtype=float), names
    else:
        yc, sc, classes = codes(y, s)
        full = sc
    m = cfg["metric"]
    out = {"primary_name": label(m["primary_name"], m["primary_param"]),
           "primary": compute(m["primary_name"], m["primary_param"], yc, full), "reported": {}}
    wanted = list(m["report"])
    for extra in (("balanced_accuracy", None), ("accuracy", None), ("macro_f1", None)) + (
            (("neg_log_loss", None), ("roc_auc", None)) if proba else ()):
        if extra not in wanted and extra[0] != m["primary_name"]:
            wanted.append(extra)
    for name, par in wanted:
        out["reported"][label(name, par)] = compute(name, par, yc, full)
    k = max(int(yc.max()), int(sc.max())) + 1 if classes is None else len(classes)
    c = np.bincount(yc * k + sc, minlength=k * k).reshape(k, k)
    names = [str(v) for v in classes] if classes is not None else [str(i) for i in range(len(c))]
    support, predicted = c.sum(axis=1), c.sum(axis=0)
    out["per_class"] = {names[i]: {"rows": int(support[i]), "predicted": int(predicted[i]),
                                   "recall": float(c[i, i] / support[i]) if support[i] else None}
                        for i in range(len(c)) if support[i] or predicted[i]}
    off = c.copy()
    np.fill_diagonal(off, 0)
    top = np.argsort(-off, axis=None)[:10]
    out["most_confused"] = [{"true": names[i], "predicted": names[j], "rows": int(off[i, j])}
                            for i, j in zip(*np.unravel_index(top, off.shape)) if off[i, j] > 0]
    out.update(rows=int(len(yc)), classes=int((support > 0).sum()), positives=None, base_rate=None)
    return out


def all_metrics(y, s, cfg, names=None):
    if _multi(cfg):
        return all_metrics_multiclass(y, s, cfg, names)
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    m = cfg["metric"]
    out = {"primary_name": label(m["primary_name"], m["primary_param"]),
           "primary": primary(y, s, cfg), "reported": {}}
    wanted = list(m["report"])
    for extra in (("roc_auc", None), ("pr_auc", None)):
        if extra not in wanted and extra[0] != m["primary_name"]:
            wanted.append(extra)
    for name, par in wanted:
        try:
            out["reported"][label(name, par)] = compute(name, par, y, s)
        except ValueError as e:
            out["reported"][label(name, par)] = None
            out.setdefault("notes", []).append(f"{label(name, par)}: {e}")
    out.update(rows=int(len(y)), positives=int(y.sum()), base_rate=float(y.mean()))
    return out


def slice_table(y, s, values, cfg):
    """Per value of one column: rows, positives and the primary metric where
    it can be computed (both classes present, at least 20 positives). When the
    primary metric is a recall at a false-positive rate, also the share of the
    value's positive and negative rows above the one threshold of all rows."""
    if _multi(cfg):
        if np.ndim(s) != 2:
            y, s, _ = codes(y, s)
        vals = np.asarray(["(missing)" if v != v or v is None else str(v) for v in values])
        uniq, counts = np.unique(vals, return_counts=True)
        return {str(v): {"rows": int((vals == v).sum()), "positives": None,
                         "primary": primary(y[vals == v], s[vals == v], cfg) if (vals == v).sum() >= 30 else None}
                for v in uniq[np.argsort(-counts)][:30]}
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    thr = None
    if cfg["metric"]["primary_name"] == "recall_at_fpr" and y.min() != y.max():
        thr = threshold_at_fpr(y, s, cfg["metric"]["primary_param"])
    vals = np.asarray(["(missing)" if v != v or v is None else str(v) for v in values])
    out = {}
    uniq, counts = np.unique(vals, return_counts=True)
    for v in uniq[np.argsort(-counts)][:30]:
        mask = vals == v
        row = {"rows": int(mask.sum()), "positives": int(y[mask].sum()), "primary": None}
        if row["positives"] >= 20 and row["positives"] < row["rows"]:
            try:
                row["primary"] = primary(y[mask], s[mask], cfg)
            except ValueError:
                pass
        if thr is not None:
            pos, neg = mask & (y == 1), mask & (y == 0)
            row["recall_at_overall_threshold"] = float((s[pos] > thr).mean()) if pos.any() else None
            row["fpr_at_overall_threshold"] = float((s[neg] > thr).mean()) if neg.any() else None
        out[str(v)] = row
    return out


def _arrays(y, cfg, *scores):
    """The target and one or more prediction arrays in the form the metric functions take."""
    if not _multi(cfg):
        return (np.asarray(y),) + tuple(np.asarray(s, dtype=float) for s in scores)
    if any(np.ndim(s) == 2 for s in scores):                   # probabilities: y already holds class numbers
        return (np.asarray(y, dtype=int),) + tuple(np.asarray(s, dtype=float) for s in scores)
    joined, inv = np.unique(np.concatenate([np.asarray(a).astype(str) for a in (y,) + scores]), return_inverse=True)
    n = len(np.asarray(y))
    return tuple(inv[i * n:(i + 1) * n] for i in range(len(scores) + 1))


def win_share(y, s_new, s_old, cfg, groups=None):
    """Share of bootstrap resamples in which the new predictions beat the old ones
    on the primary metric (ties count half). groups: integer codes of the group column, or None."""
    y, s_new, s_old = _arrays(y, cfg, s_new, s_old)
    rng = np.random.default_rng(int(cfg["holdout"]["seed"]))
    wins, done, parts = 0.0, 0, group_parts(groups)
    for _ in range(int(cfg["significance"]["resamples"])):
        idx = resample(len(y), parts, rng)
        yy = y[idx]
        if not _usable(yy, cfg):
            continue
        a, b = primary(yy, s_new[idx], cfg), primary(yy, s_old[idx], cfg)
        wins += 1.0 if a > b else 0.5 if a == b else 0.0
        done += 1
    return wins / done if done else None


def interval(y, s, cfg, level=0.9, groups=None):
    """Bootstrap interval of the primary metric over rows, or over whole groups (model fixed)."""
    y, s = _arrays(y, cfg, s)
    rng = np.random.default_rng(int(cfg["holdout"]["seed"]) + 1)
    vals, parts = [], group_parts(groups)
    for _ in range(min(500, int(cfg["significance"]["resamples"]))):
        idx = resample(len(y), parts, rng)
        if _usable(y[idx], cfg):
            vals.append(primary(y[idx], s[idx], cfg))
    if not vals:
        return None
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return [float(lo), float(hi)]


def ties_at_threshold(y, s, fpr):
    """How many rows share the threshold score. A row is flagged only when its
    score is strictly greater than the threshold, so a large tie at the
    threshold means that a whole block of equal scores is flagged or not as one."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    thr = threshold_at_fpr(y, s, fpr)
    tied = int((s == thr).sum()) if np.isfinite(thr) else 0
    return {"threshold": float(thr) if np.isfinite(thr) else None, "rows_tied_at_threshold": tied,
            "share_of_rows_tied": float(tied / max(len(s), 1))}


def band_table(y, s, values, cfg, bands=5):
    """The primary metric inside equal-sized bands of a numeric or time value
    (lowest band first). A pooled score can hide bands without any ranking."""
    multi = _multi(cfg)
    y, s = _arrays(y, cfg, s)
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    if ok.sum() < 200 or len(np.unique(v[ok])) < bands:
        return []
    edges = np.quantile(v[ok], np.linspace(0, 1, bands + 1))
    which = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, bands - 1)
    out = []
    for b in range(bands):
        mask = ok & (which == b)
        row = {"band": b + 1, "from": float(edges[b]), "to": float(edges[b + 1]), "rows": int(mask.sum()),
               "positives": None if multi else int(y[mask].sum()),
               "positive_rate": None if multi or not mask.any() else float(y[mask].mean()), "primary": None}
        if (multi and row["rows"] >= 30) or (not multi and 20 <= row["positives"] < row["rows"]):
            try:
                row["primary"] = primary(y[mask], s[mask], cfg)
            except ValueError:
                pass
        out.append(row)
    return out
