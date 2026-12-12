"""Stress tests: how a scored submission behaves when the data shifts.

A test is a small YAML file written by the adversarial auditor / fraudster
and approved by the orchestrator. Five kinds:

  slice          score a subset of the hold-out as it is
  perturb        alter chosen holdout rows, score them with the same model
  attack         for each fraud row, search for the few allowed changes that
                 lower its score the most
  train_exclude  remove rows from training, retrain, score the matching
                 holdout rows (something the model has never seen)
  reweight       reweight the holdout so its mix matches the real test file

Approved tests live in <competition>/stress/. "Recall" here is the share of
positive rows scored above the threshold that flags stress_fpr of the negatives.

Tie rule: a row is flagged only when its score is strictly greater than the
threshold. A block of equal scores that holds the threshold is therefore not
flagged at all, so every result also carries rank measures that do not depend
on the threshold: the AUC of the changed rows against the negative rows as
they are, and their median percentile among those rows.
"""
import json
import re
import time
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import config, metrics, referee, limits

KINDS = ("slice", "perturb", "attack", "train_exclude", "reweight")
OPS = {"gte": lambda v, x: v >= x, "lte": lambda v, x: v <= x, "gt": lambda v, x: v > x,
       "lt": lambda v, x: v < x, "ne": lambda v, x: v != x}


def _validate(spec):
    if not isinstance(spec, dict):
        raise ValueError("the file is not a YAML mapping")
    for k in ("name", "kind", "why"):
        if not isinstance(spec.get(k), str) or not spec[k].strip():
            raise ValueError(f"missing or invalid '{k}'")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", spec["name"]):
        raise ValueError("name must be a safe identifier")
    if spec["kind"] not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    need = {"slice": ["where"], "perturb": ["where", "set"], "attack": ["options"],
            "train_exclude": ["where"], "reweight": ["match_test_on"]}[spec["kind"]]
    allowed = {"name", "kind", "why", *need} | ({"where", "budget"} if spec["kind"] == "attack" else set())
    if set(spec)-allowed:
        raise ValueError("unknown stress specification keys")
    for k in need:
        if k not in spec or (k != "where" and not spec[k]):
            raise ValueError(f"kind '{spec['kind']}' needs '{k}'")
    if "where" in spec and not isinstance(spec["where"], dict):
        raise ValueError("where must be a mapping")
    if spec["kind"] == "train_exclude" and not spec["where"]:
        raise ValueError("train_exclude must name a nonempty selection")
    for key in ("set", "options"):
        if key in spec and (not isinstance(spec[key], dict) or not all(isinstance(c,str) for c in spec[key])):
            raise ValueError(f"{key} must map column names to values")
    if "options" in spec and not all(isinstance(v,list) and 0<len(v)<=20 for v in spec["options"].values()):
        raise ValueError("each options column must have 1..20 candidate values")
    if "budget" in spec and (type(spec["budget"]) is not int or not 1<=spec["budget"]<=3):
        raise ValueError("budget must be 1..3")
    if "match_test_on" in spec and (not isinstance(spec["match_test_on"],list) or not all(isinstance(c,str) for c in spec["match_test_on"])):
        raise ValueError("match_test_on must be a list of column names")
    return spec


def check_columns(spec, feats, cfg):
    forbidden = {cfg['id_column'], cfg['target_column'], '_half', '_positive', *cfg['train_only_columns']}
    for col in set(spec.get('set',{})) | set(spec.get('options',{})) | set(spec.get('match_test_on',[])):
        if col in forbidden or col not in feats:
            raise ValueError(f"protected or unknown input column '{col}'")
    if '_half' in spec.get('where',{}):
        raise ValueError('hold-out membership is not an allowed selector')
    from .stress_generic import TEXT_OPS, text_change
    for col, rules in list(spec.get('set',{}).items()) + [(c,v) for c,vs in spec.get('options',{}).items() for v in vs]:
        if isinstance(rules,dict):
            if 'text_op' in rules:
                if col != cfg.get('text_column') or rules['text_op'] not in TEXT_OPS:
                    raise ValueError('text_op requires the configured text column and a supported transformation')
                if set(rules)-{'text_op','chars','every'}: raise ValueError('unknown text rule keys')
                text_change(pd.Series(['example text']),rules)
            elif not rules or set(rules)-{'value','min','max','scale'}:
                raise ValueError('unknown perturbation rule')
            elif any(not isinstance(v,(int,float,str,bool,type(None))) for v in rules.values()):
                raise ValueError('perturbation values must be scalars')
        elif not isinstance(rules,(str,int,float,bool,type(None))):
            raise ValueError('perturbation must be a scalar or rule mapping')
        if spec['kind']=='attack' and cfg['task_type']=='binary' and not cfg.get('text_column') and isinstance(rules,dict):
            raise ValueError('legacy binary tabular attack options must be scalar')


def load_specs(comp: Path):
    dirs = [Path(comp) / "stress"]
    specs, errors = {}, {}
    for d in dirs:
        if d.is_dir():
            for f in sorted(list(d.glob("*.yaml")) + list(d.glob("*.yml"))):
                try:
                    s = _validate(yaml.safe_load(f.read_text()))
                    if s["name"] in specs:
                        raise ValueError("duplicate stress name")
                    if len(specs) >= 20:
                        raise ValueError("at most 20 approved stress tests per competition")
                    specs[str(s["name"])] = s
                except Exception as e:
                    errors[f.name] = str(e)
    return specs, errors


def _mask(df, where):
    m = np.ones(len(df), dtype=bool)
    for col, cond in (where or {}).items():
        if col not in df.columns:
            raise ValueError(f"unknown column '{col}'")
        v = df[col]
        operands = list(cond.values()) if isinstance(cond, dict) else cond if isinstance(cond, list) else [cond]
        if not pd.api.types.is_numeric_dtype(v) and operands and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) for x in operands):
            v = pd.to_numeric(v, errors="coerce")           # a number compared with a text column (an id read as text)
        if isinstance(cond, dict):
            for op, x in cond.items():
                if op not in OPS:
                    raise ValueError(f"unknown operator '{op}' (use {sorted(OPS)})")
                m &= np.asarray(OPS[op](v, x), dtype=bool)
        elif isinstance(cond, list):
            m &= v.isin(cond).to_numpy()
        else:
            m &= np.asarray(v == cond, dtype=bool)
    return m


def _apply_set(feats, setting):
    out = feats.copy()
    for col, rule in setting.items():
        if col not in out.columns:
            raise ValueError(f"unknown column '{col}' in 'set'")
        if isinstance(rule, dict):
            if "value" in rule:
                out[col] = rule["value"]
            if "max" in rule:
                out[col] = out[col].clip(upper=rule["max"])
            if "min" in rule:
                out[col] = out[col].clip(lower=rule["min"])
            if "scale" in rule:
                out[col] = out[col] * rule["scale"]
        else:
            out[col] = rule
    return out


class Runner:
    """Runs one submission's train.py and predict.py on altered data."""

    def __init__(self, code: Path, work: Path, cfg, P):
        self.code, self.work, self.cfg, self.P = code, work, cfg, P
        self.log = work / "stress.log"
        self.timeout = int(limits.minutes(cfg, code) * 60)
        self.deadline = time.monotonic() + max(1, self.timeout) * 4
        self.classes = referee.classes_of(P)
        self.n = 0

    def remaining(self):
        left = int(self.deadline - time.monotonic())
        if left <= 0:
            raise ValueError("stress job runtime budget exhausted")
        return min(self.timeout, left)

    def train(self, train_csv: Path, tag: str) -> Path:
        model = self.work / f"model_{tag}"
        model.mkdir(parents=True, exist_ok=True)
        referee.run_step([sys.executable, "train.py", "--train", str(train_csv), "--model-dir", str(model)],
                     self.code, referee.env_for(self.cfg), self.remaining(), self.log, "train.py")
        return model

    def predict(self, model: Path, feats: pd.DataFrame) -> np.ndarray:
        """Scores rows in the given order. Ids are replaced by neutral ones."""
        idc, sc = self.cfg["id_column"], self.cfg["score_column"]
        self.n += 1
        inp, out = self.work / f"in_{self.n}.csv", self.work / f"out_{self.n}.csv"
        df = feats.copy()
        df[idc] = [f"x{i:08d}" for i in range(len(df))]
        df.to_csv(inp, index=False)
        referee.run_step([sys.executable, "predict.py", "--model-dir", str(model),
                      "--input", str(inp), "--output", str(out)],
                     self.code, referee.env_for(self.cfg), self.remaining(), self.log, "predict.py")
        pred = referee.read_predictions(out, self.cfg, list(df[idc]), self.classes, allow_constant=True)
        return referee.values(pred, df[idc], self.cfg, self.classes)


def _rate(flags):
    return float(np.mean(flags)) if len(flags) else None


def _rank(after, before, reference):
    """Threshold-free measures for changed rows. reference: scores of the
    negative rows as they are (same model). Returns the AUC of the changed rows
    against them, the median percentile, and the share of rows scored lower."""
    after, reference = np.asarray(after, dtype=float), np.sort(np.asarray(reference, dtype=float))
    if len(after) == 0 or len(reference) == 0:
        return {}
    pct = (np.searchsorted(reference, after, side="left") + np.searchsorted(reference, after, side="right")) \
        / (2.0 * len(reference))
    out = {"auc_against_negatives_after": float(pct.mean()), "median_percentile_after": float(np.median(pct)),
           "distinct_scores_after": int(len(np.unique(after)))}
    if before is not None:
        before = np.asarray(before, dtype=float)
        pb = (np.searchsorted(reference, before, side="left") + np.searchsorted(reference, before, side="right")) \
            / (2.0 * len(reference))
        out.update(auc_against_negatives_before=float(pb.mean()), share_scored_lower=float((after < before).mean()),
                   share_scored_higher=float((after > before).mean()))
    return out


def _weighted_recall_at_fpr(y, s, w, fpr):
    neg = y == 0
    order = np.argsort(-s[neg])
    sn, wn = s[neg][order], w[neg][order]
    total = wn.sum()
    if total <= 0 or w[y == 1].sum() <= 0:
        return None
    cum = np.cumsum(wn) / total
    k = int(np.searchsorted(cum, fpr, side="right"))
    thr = sn[k] if k < len(sn) else -np.inf
    pos = y == 1
    return float((w[pos] * (s[pos] > thr)).sum() / w[pos].sum())


def run_for_submission(comp: Path, sub_id: str):
    cfg = config.load(comp)
    P = config.paths(comp, cfg)
    specs, spec_errors = load_specs(comp)
    if cfg["task_type"] != "binary" or cfg.get("text_column"):
        from . import stress_generic
        return stress_generic.run_for_submission(comp, sub_id, cfg, P, specs, spec_errors)
    run_dir = P["runs"] / sub_id
    code = run_dir / "code"
    if not (run_dir / "predictions.csv").exists():
        raise referee.Refused(f"{sub_id} has no saved predictions (not a scored submission)")
    idc, tgt, sc = cfg["id_column"], cfg["target_column"], cfg["score_column"]
    fpr = float(cfg["adversarial_auditor"]["stress_fpr"])
    work = run_dir / "stress_work"
    work.mkdir(parents=True, exist_ok=True)
    full = pd.read_csv(P["holdout_full"], dtype={idc: str})
    full = full.loc[full["_half"] == "public"].reset_index(drop=True)
    feats = pd.read_csv(P["holdout_features"], dtype={idc: str}).set_index(idc).loc[full[idc]].reset_index()
    pred = pd.read_csv(run_dir / "predictions.csv", dtype={idc: str}).set_index(idc)[sc]
    s = pred.reindex(full[idc]).to_numpy(dtype=float)
    y = config.binary_target(full[tgt], cfg)
    full["_positive"] = y
    halves = {h: (full["_half"] == h).to_numpy() for h in ("public",)}
    thr = {h: metrics.threshold_at_fpr(y[m], s[m], fpr) for h, m in halves.items()}
    ties = {h: metrics.ties_at_threshold(y[m], s[m], fpr) for h, m in halves.items()}
    runner = Runner(code, work, cfg, P)
    base_model = None
    results = []

    def base():
        nonlocal base_model
        if base_model is None:
            base_model = runner.train(P["dev"], "base")
        return base_model

    for name, spec in specs.items():
        res = {"name": name, "kind": spec["kind"], "why": str(spec["why"])}
        try:
            kind = spec["kind"]
            check_columns(spec, feats, cfg)
            if kind == "slice":
                m = _mask(full, spec["where"])
                for h, hm in halves.items():
                    sel = m & hm
                    res[h] = {"rows": int(sel.sum()), "positives": int((sel & (y == 1)).sum()),
                              "fpr": _rate(s[sel & (y == 0)] > thr[h]),
                              "recall": _rate(s[sel & (y == 1)] > thr[h])}
            elif kind == "perturb":
                m = _mask(full, spec["where"])
                s_alt = s.copy()
                if m.any():
                    s_alt[m] = runner.predict(base(), _apply_set(feats[m], spec["set"]))
                for h, hm in halves.items():
                    pos, neg = m & hm & (y == 1), m & hm & (y == 0)
                    res[h] = {"rows_changed": int((m & hm).sum()), "positives": int(pos.sum()),
                              "recall_before": _rate(s[pos] > thr[h]),
                              "recall_after": _rate(s_alt[pos] > thr[h]),
                              "fpr_before": _rate(s[neg] > thr[h]),
                              "fpr_after": _rate(s_alt[neg] > thr[h])}
                    ref = s[hm & (y == 0)]
                    res[h].update({f"positives_{k}": v for k, v in _rank(s_alt[pos], s[pos], ref).items()})
                    res[h].update({f"negatives_{k}": v for k, v in _rank(s_alt[neg], s[neg], ref).items()})
            elif kind == "attack":
                m = _mask(full, spec.get("where") or {"_positive": 1})
                idx = np.flatnonzero(m)
                if len(idx) * sum(map(len, spec["options"].values())) * spec.get("budget", 2) > 100000:
                    raise ValueError("candidate limit exceeded")
                cur = feats.iloc[idx].reset_index(drop=True)
                cur_s = s[idx].copy()
                used = [set() for _ in idx]
                counts = {}
                for _ in range(int(spec.get("budget", 2))):
                    variants, owner, change = [], [], []
                    for col, values in spec["options"].items():
                        if col not in cur.columns:
                            raise ValueError(f"unknown column '{col}' in 'options'")
                        for val in values:
                            rows = [i for i in range(len(cur)) if col not in used[i]
                                    and not (cur.at[i, col] == val)]
                            if rows:
                                v = cur.iloc[rows].copy()
                                v[col] = val
                                variants.append(v)
                                owner += rows
                                change += [(col, val)] * len(rows)
                    if not variants:
                        break
                    vs = runner.predict(base(), pd.concat(variants, ignore_index=True))
                    allv = pd.concat(variants, ignore_index=True)
                    best = {}
                    for j, (i, sc_j) in enumerate(zip(owner, vs)):
                        if sc_j < cur_s[i] and (i not in best or sc_j < vs[best[i]]):
                            best[i] = j
                    for i, j in best.items():
                        col, val = change[j]
                        cur.at[i, col] = allv.at[j, col]
                        cur_s[i] = vs[j]
                        used[i].add(col)
                        counts[f"{col}={val}"] = counts.get(f"{col}={val}", 0) + 1
                s_att = s.copy()
                s_att[idx] = cur_s
                top = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:8])
                for h, hm in halves.items():
                    pos = m & hm & (y == 1)
                    res[h] = {"positives": int(pos.sum()),
                              "recall_before": _rate(s[pos] > thr[h]),
                              "recall_after": _rate(s_att[pos] > thr[h])}
                    res[h].update({f"positives_{k}": v for k, v in _rank(s_att[pos], s[pos], s[hm & (y == 0)]).items()})
                res["most_used_changes"] = top
            elif kind == "train_exclude":
                dev = pd.read_csv(P["dev"])
                dm = _mask(dev, spec["where"])
                if dm.all() or dev.loc[~dm, tgt].nunique() < 2:
                    raise ValueError("the exclusion leaves no usable training data")
                ex = work / f"dev_{name}.csv"
                dev[~dm].to_csv(ex, index=False)
                s2 = runner.predict(runner.train(ex, f"ex_{len(results)}"), feats)
                m = _mask(full, spec["where"])
                for h, hm in halves.items():
                    thr2 = metrics.threshold_at_fpr(y[hm], s2[hm], fpr)
                    pos, neg = m & hm & (y == 1), m & hm & (y == 0)
                    res[h] = {"training_rows_removed": int(dm.sum()), "rows": int((m & hm).sum()),
                              "positives": int(pos.sum()),
                              "recall_seen": _rate(s[pos] > thr[h]),
                              "recall_unseen": _rate(s2[pos] > thr2),
                              "fpr_seen": _rate(s[neg] > thr[h]),
                              "fpr_unseen": _rate(s2[neg] > thr2)}
                    # The same, against the threshold of the rows outside the group, and without any threshold.
                    out_h = hm & ~m
                    grp = m & hm
                    if out_h.any() and (y[out_h] == 0).any() and grp.any():
                        thr_out = metrics.threshold_at_fpr(y[out_h], s2[out_h], fpr)
                        res[h].update(recall_unseen_at_outside_threshold=_rate(s2[pos] > thr_out),
                                      fpr_unseen_at_outside_threshold=_rate(s2[neg] > thr_out))
                        rk = _rank(s2[grp], None, s2[out_h & (y == 0)])
                        res[h].update(group_median_percentile_among_outside_negatives=rk.get("median_percentile_after"),
                                      group_distinct_scores=rk.get("distinct_scores_after"))
                    res[h]["rows_tied_at_own_threshold"] = int((s2[hm] == thr2).sum())
                    if pos.any() and neg.any():
                        from sklearn.metrics import roc_auc_score
                        res[h]["auc_inside_group_unseen"] = float(roc_auc_score(y[grp], s2[grp]))
            elif kind == "reweight":
                cols = list(spec["match_test_on"])
                test = pd.read_csv(P["raw_test"])
                for c in cols:
                    if c not in test.columns or c not in full.columns:
                        raise ValueError(f"unknown column '{c}' in 'match_test_on'")
                key = lambda d: d[cols].astype(str).agg("|".join, axis=1)
                p_test = key(test).value_counts(normalize=True)
                k_full = key(full)
                for h, hm in halves.items():
                    p_h = k_full[hm].value_counts(normalize=True)
                    w = (k_full[hm].map(p_test).fillna(0) / k_full[hm].map(p_h)).to_numpy(dtype=float)
                    res[h] = {"recall_at_fpr_unweighted": metrics.recall_at_fpr(y[hm], s[hm], fpr),
                              "recall_at_fpr_test_mix": _weighted_recall_at_fpr(y[hm], s[hm], w, fpr),
                              "largest_weight": float(np.max(w))}
        except Exception as e:
            res["error"] = f"{type(e).__name__}: {e}"
        results.append(res)

    shutil.rmtree(work, ignore_errors=True)
    public = {"submission": sub_id, "tests": [
        {k: v for k, v in r.items() if k != "private"} for r in results],
        "spec_errors": spec_errors, "stress_fpr": fpr, "threshold_public": ties["public"]}
    (run_dir / "stress_public.json").write_text(json.dumps(public, indent=2))
    _publish(comp, P, public)
    return public


def _fmt(v):
    return "" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def headline(test):
    """(label, before, after) for one test's public result."""
    p = test.get("public") or {}
    k = test["kind"]
    if "error" in test:
        return ("error", None, None)
    if "before" in p or "after" in p:
        return ("primary metric (higher is better)", (p.get("before") or {}).get("primary"), (p.get("after") or {}).get("primary"))
    if k == "slice":
        return ("false-positive rate in the slice", None, p.get("fpr"))
    if k in ("perturb", "attack"):
        if not p.get("positives") and p.get("fpr_after") is not None:
            return ("false-positive rate on the changed negative rows", p.get("fpr_before"), p.get("fpr_after"))
        return ("recall on the changed positive rows", p.get("recall_before"), p.get("recall_after"))
    if k == "train_exclude":
        return ("recall on rows of a kind never seen in training, at the other rows' threshold",
                p.get("recall_seen"), p.get("recall_unseen_at_outside_threshold", p.get("recall_unseen")))
    return ("recall at the target false-positive rate, test-file mix",
            p.get("recall_at_fpr_unweighted"), p.get("recall_at_fpr_test_mix"))


def _publish(comp, P, public):
    """Writes the readable result next to the scores, and one board across submissions."""
    sub = public["submission"]
    tp = public.get("threshold_public") or {}
    lines = [f"# Stress tests: {sub}", "", "Public half of the hold-out.", "",
             f"Threshold: the score that flags {public.get('stress_fpr', 0):.1%} of the negative rows. A row is flagged "
             f"only when its score is strictly greater. Rows tied at the threshold score: {tp.get('rows_tied_at_threshold', 0)} "
             f"({tp.get('share_of_rows_tied', 0):.2%} of the rows); a large tie means that a block of equal scores is "
             "flagged or not as one, so read the rank column as well.", "",
             "Rank after: AUC of the changed rows against the negative rows as they are (0.5 = in the middle, "
             "near 0 = scored below almost every negative row, near 1 = above almost every one).", "",
             "| Test | Kind | Measures | Before | After | Rank after |", "|---|---|---|---|---|---|"]
    generic = public.get("evaluation") == "public_only"
    if generic:
        lines = [f"# Stress tests: {sub}", "", "Public hold-out only. Private labels are not evaluated by stress jobs.", "",
                 f"Primary metric: {public['primary_metric']} (higher is better). Empty/unsupported slices are not evidence of robustness.", "",
                 "| Test | Kind | Measures | Before | After |", "|---|---|---|---|---|"]
    for t in public["tests"]:
        label, b, a = headline(t)
        p = t.get("public") or {}
        rank = p.get("positives_auc_against_negatives_after")
        if rank is None:
            rank = p.get("negatives_auc_against_negatives_after", p.get("group_median_percentile_among_outside_negatives"))
        row = f"| {t['name']} | {t['kind']} | {label} | {_fmt(b)} | {_fmt(a)} |"
        lines.append(row if generic else row + f" {_fmt(rank)} |")
    for t in public["tests"]:
        lines += ["", f"## {t['name']}", "", f"Why: {t['why']}", ""]
        if "error" in t:
            lines.append(f"Error: {t['error']}")
            continue
        values = t.get("public") or {}
        if generic:
            before, after = values.get("before") or {}, values.get("after") or {}
            keys = sorted((set(before) | set(after)) - {"per_class"})
            lines += ["| Metric | Before | After |", "|---|---|---|"]
            lines += [f"| {k} | {_fmt(before.get(k))} | {_fmt(after.get(k))} |" for k in keys]
            bc, ac = before.get("per_class", {}), after.get("per_class", {})
            if bc or ac:
                lines += ["", "| Class | Before support | Before recall | After support | After recall |", "|---|---|---|---|---|"]
                for c in sorted(set(bc) | set(ac)):
                    b, a = bc.get(c, {}), ac.get(c, {})
                    label = c.replace("|", "\\|").replace("\n", " ").replace("\r", " ")
                    lines.append(f"| {label} | {_fmt(b.get('support'))} | {_fmt(b.get('recall'))} | {_fmt(a.get('support'))} | {_fmt(a.get('recall'))} |")
            lines.append("")
        for k, v in values.items():
            if not generic or k not in ("before", "after"):
                lines.append(f"- {k}: {_fmt(v)}")
        if t.get("most_used_changes"):
            lines.append("- most used changes: " + ", ".join(
                f"{k} ({v})" for k, v in t["most_used_changes"].items()))
    for f, e in (public.get("spec_errors") or {}).items():
        lines += ["", f"Test file {f} was skipped: {e}"]
    (P["runs"] / sub / "stress_public.md").write_text("\n".join(lines) + "\n")
    rows, names = [], []
    for d in referee.ok_runs(P):
        f = P["runs"] / d["submission"] / "stress_public.json"
        if f.exists():
            tests = {t["name"]: headline(t)[2] for t in json.loads(f.read_text())["tests"]}
            names += [n for n in tests if n not in names]
            rows.append((d, tests))
    if rows:
        b = ["# Stress board", "", "The 'after' value of each test, public half. "
             "See each submission's stress file for what the value measures.", "",
             "| Submission | Primary | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        for d, tests in sorted(rows, key=lambda r: -r[0]["public"]["primary"]):
            b.append(f"| {d['submission']} | {d['public']['primary']:.4f} | "
                     + " | ".join(_fmt(tests.get(n)) for n in names) + " |")
        P["leaderboard_dir"].mkdir(parents=True, exist_ok=True)
        (P["leaderboard_dir"] / "stress_board.md").write_text("\n".join(b) + "\n")


def run_all(comp: Path, only=None):
    cfg = config.load(comp)
    P = config.paths(comp, cfg)
    done = []
    for d in referee.ok_runs(P):
        if only and d["submission"] != only:
            continue
        done.append(run_for_submission(comp, d["submission"]))
    return done
