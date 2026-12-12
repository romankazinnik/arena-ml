"""The referee: reruns a submission from a clean copy and scores it.

A submission is a folder that supports exactly:
  python train.py   --train <labeled.csv> --model-dir <dir>
  python predict.py --model-dir <dir> --input <unlabeled.csv> --output <predictions.csv>
and holds SUBMISSION.md with a line 'predicted_primary: <number>'.
"""
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, limits, machine, metrics, proc

IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".venv", ".pytest_cache", ".DS_Store", ".claude",
                                "*.csv", "*.joblib", "*.pkl", "model", "models", "outputs")


class Rejected(Exception):
    """The submission broke the contract or a limit. It does not use up a scored slot."""


class Refused(Exception):
    """The referee will not run this request (round limits, missing split, ...)."""


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def predicted(code_dir: Path):
    f = Path(code_dir) / "SUBMISSION.md"
    if not f.exists():
        return None
    m = re.search(r"predicted_primary\s*[:=]\s*(-?[0-9]*\.?[0-9]+)", f.read_text(errors="ignore"))
    return float(m.group(1)) if m else None


def env_for(cfg):
    env = {k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ("TOKEN", "API_KEY", "PASSWORD", "SECRET", "KAGGLE_KEY", "KAGGLE_USERNAME", "AWS_ACCESS_KEY", "AWS_SESSION_KEY"))}
    cores = str(int(cfg["limits"]["cores"]))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
        env[k] = cores
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["ARENA_ID_COLUMN"] = cfg["id_column"]
    env["ARENA_TARGET_COLUMN"] = cfg["target_column"]
    env["ARENA_POSITIVE_CLASS"] = str(cfg["positive_class"])
    env["ARENA_TRAIN_ONLY_COLUMNS"] = ",".join(cfg["train_only_columns"])
    env["ARENA_SCORE_COLUMN"] = cfg["score_column"]
    env["ARENA_CORES"] = cores
    env["ARENA_INPUTS"] = str(cfg["limits"].get("inputs", "row_by_row"))
    env["ARENA_TASK"] = cfg["task_type"]
    env["ARENA_VALUE"] = str(cfg["submission"]["value"])
    env["ARENA_TEXT_COLUMN"] = cfg.get("text_column") or ""
    env["ARENA_GROUP_COLUMN"] = cfg.get("group_column") or ""
    env["ARENA_MODELS_DIR"] = str(config.models_root())
    # Pretrained models are read from the models folder only; nothing is ever downloaded during a run.
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8", TQDM_DISABLE="1")
    return env


def run_step(cmd, cwd, env, timeout, log: Path, what):
    """Runs one command, appending its output to the log. Raises Rejected on
    a non-zero exit or when the time limit is reached."""
    with open(log, "a") as fh:
        fh.write(f"\n$ {' '.join(str(c) for c in cmd)}\n")
        fh.flush()
        code, _ = proc.run(cmd, cwd, env, timeout, fh)
    if code is None:
        raise Rejected(f"{what} exceeded the time limit of {timeout / 60:g} minutes")
    if code != 0:
        raise Rejected(f"{what} failed with exit code {code}")


def pipeline(code_dir, work, tag, cfg, train_csv, input_csv, log):
    model_dir, out = work / f"model_{tag}", work / f"pred_{tag}.csv"
    model_dir.mkdir(parents=True, exist_ok=True)
    timeout = int(limits.minutes(cfg, code_dir) * 60)
    env = env_for(cfg)
    for script in ("train.py", "predict.py"):
        if not (code_dir / script).exists():
            raise Rejected(f"{script} is missing from the submission folder")
    t0 = time.time()
    run_step([sys.executable, "train.py", "--train", str(train_csv), "--model-dir", str(model_dir)],
             code_dir, env, timeout, log, "train.py")
    train_s = time.time() - t0
    run_step([sys.executable, "predict.py", "--model-dir", str(model_dir),
              "--input", str(input_csv), "--output", str(out)], code_dir, env, timeout, log, "predict.py")
    if not out.exists():
        raise Rejected("predict.py finished but wrote no output file")
    return out, train_s, model_dir


def classes_of(P):
    """The class names of a multiclass task (saved when the split was made), or None."""
    try:
        return json.loads(P["split_info"].read_text()).get("classes")
    except (OSError, json.JSONDecodeError):
        return None


def read_predictions(path, cfg, expected_ids, classes=None, *, allow_constant=False):
    idc, sc = cfg["id_column"], cfg["score_column"]
    proba = cfg["probabilities"]
    multi = cfg["task_type"] == "multiclass" and not proba
    try:
        pred = pd.read_csv(path, dtype=str if multi else {idc: str}, keep_default_na=not multi, na_filter=not multi)
    except Exception as e:
        raise Rejected(f"predictions file cannot be read as CSV: {e}")
    if proba:
        return _read_probabilities(pred, cfg, expected_ids, classes)
    if list(pred.columns) != [idc, sc]:
        raise Rejected(f"predictions must have exactly the columns [{idc}, {sc}], found {list(pred.columns)}")
    if len(pred) != len(expected_ids):
        raise Rejected(f"predictions have {len(pred)} rows, expected {len(expected_ids)}")
    if pred[idc].duplicated().any():
        raise Rejected("predictions contain duplicate ids")
    if set(pred[idc]) != set(expected_ids):
        raise Rejected("prediction ids do not match the input ids")
    if multi:
        pred[sc] = pred[sc].astype(str).str.strip()
        if (pred[sc] == "").any():
            raise Rejected(f"{int((pred[sc] == '').sum())} rows have an empty predicted class")
        if classes is not None:
            unknown = sorted(set(pred[sc]) - set(classes))
            if unknown:
                raise Rejected(f"predicted classes that do not exist in the training file: {unknown[:5]}"
                               f"{' ...' if len(unknown) > 5 else ''}; the classes are: {classes}")
        if not allow_constant and len(pred) >= 50 and pred[sc].nunique() < 2:
            raise Rejected("every row has the same predicted class")
        return pred
    s = pd.to_numeric(pred[sc], errors="coerce")
    if s.isna().any() or not np.isfinite(s.to_numpy()).all():
        raise Rejected("scores contain missing, non-numeric or infinite values")
    if cfg["submission"]["value"] == "probability" and (s.min() < 0 or s.max() > 1):
        raise Rejected(f"scores must be probabilities between 0 and 1; found {s.min():.4g} to {s.max():.4g}")
    if not allow_constant and len(pred) >= 50 and s.nunique() < 2:
        raise Rejected("every row has the same score")
    pred[sc] = s.astype(float)
    return pred


def _read_probabilities(pred, cfg, expected_ids, classes):
    """A multiclass task scored on probabilities: the id and one column per class, named as the class."""
    idc = cfg["id_column"]
    classes = list(classes or [])
    got = list(pred.columns)
    if not got or got[0] != idc or sorted(got[1:]) != sorted(classes) or len(got) != len(classes) + 1:
        missing, extra = sorted(set(classes) - set(got[1:])), sorted(set(got[1:]) - set(classes))
        raise Rejected(f"predictions must have the column {idc} and then one column per class, named as the class "
                       f"({len(classes)} classes). Missing: {missing[:5]}; not a class: {extra[:5]}")
    if len(pred) != len(expected_ids):
        raise Rejected(f"predictions have {len(pred)} rows, expected {len(expected_ids)}")
    if pred[idc].duplicated().any():
        raise Rejected("predictions contain duplicate ids")
    if set(pred[idc]) != set(expected_ids):
        raise Rejected("prediction ids do not match the input ids")
    p = pred[classes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(p).all():
        raise Rejected("probabilities contain missing, non-numeric or infinite values")
    if p.min() < 0 or p.max() > 1:
        raise Rejected(f"probabilities must be between 0 and 1; found {p.min():.4g} to {p.max():.4g}")
    off = np.abs(p.sum(axis=1) - 1.0)
    if off.max() > 1e-3:
        raise Rejected(f"the probabilities of a row must add up to 1; {int((off > 1e-3).sum()):,} rows do not "
                       f"(largest difference {off.max():.3g})")
    out = pd.DataFrame(p / p.sum(axis=1, keepdims=True), columns=classes)
    out.insert(0, idc, pred[idc].to_numpy())
    return out


def value_columns(cfg, classes=None):
    """The columns of a predictions file that hold the prediction: the score column, or one column per class."""
    return list(classes) if cfg["probabilities"] else [cfg["score_column"]]


def values(pred, ids, cfg, classes=None):
    """The predictions of the rows `ids`, in that order, in the form the metrics take: scores (binary), class
    names (multiclass) or a rows x classes matrix in the order of `classes` (probabilities). A row without a
    prediction comes back as missing."""
    part = pred.set_index(cfg["id_column"]).reindex(list(ids))
    if cfg["probabilities"]:
        return part[list(classes)].to_numpy(dtype=float)
    col = part[cfg["score_column"]]
    return col.to_numpy(dtype=object) if cfg["task_type"] == "multiclass" else col.to_numpy(dtype=float)


def complete(v):
    """True when no row of values() is missing."""
    return not pd.isna(v).any()


def _changed(a, b, cfg):
    """Per row: how much two predictions of it differ (0/1 for classes, the largest absolute difference otherwise)."""
    if cfg["task_type"] == "multiclass" and not cfg["probabilities"]:
        return (np.asarray(a).astype(str) != np.asarray(b).astype(str)).astype(float)
    d = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    return d.max(axis=1) if d.ndim == 2 else d


def invariance_check(code_dir, work, cfg, model_dir, input_csv, pred, log, classes=None):
    """Scores the same rows again after shuffling them and exchanging their ids
    between rows. A model that reads neither the id nor the order of the rows
    gives every row the same score as before. Every value is read and written
    as text, so no number changes by rewriting the file."""
    idc, sc = cfg["id_column"], cfg["score_column"]
    try:
        df = pd.read_csv(input_csv, dtype=str, keep_default_na=False, na_filter=False)
        rng = np.random.default_rng(int(cfg["holdout"]["seed"]) + 3)
        moved = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
        was = moved[idc].to_numpy()
        now_id = was[rng.permutation(len(moved))]              # the same ids, on other rows
        moved[idc] = now_id
        inp, out = work / "invariance_in.csv", work / "invariance_out.csv"
        moved.to_csv(inp, index=False)
        run_step([sys.executable, "predict.py", "--model-dir", str(model_dir), "--input", str(inp),
                  "--output", str(out)], code_dir, env_for(cfg), int(limits.minutes(cfg, code_dir) * 60),
                 log, "predict.py (shuffled rows, exchanged ids)")
        again = read_predictions(out, cfg, list(now_id), classes)
        diff = _changed(values(again, now_id, cfg, classes), values(pred, was, cfg, classes), cfg)
        return {"max_difference": float(diff.max()), "rows_changed": int((diff > 1e-6).sum()), "rows": int(len(diff))}
    except Exception as e:                                     # the check must never break a scored run
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def _bands(part, y, s, cfg):
    """The primary metric inside five equal-sized bands of the time column and of the id (when it is a number)."""
    out = {}
    tc, idc = cfg.get("time_column"), cfg["id_column"]
    if tc and tc in part.columns:
        t = pd.to_datetime(part[tc], errors="coerce", utc=True)
        rows = metrics.band_table(y, s, np.where(t.notna(), t.astype("int64"), np.nan), cfg)
        for r in rows:
            r["from"], r["to"] = (str(pd.Timestamp(int(r[k]), tz="UTC").date()) for k in ("from", "to"))
        if rows:
            out[tc] = rows
    num = pd.to_numeric(part[idc], errors="coerce")
    if num.notna().mean() > 0.99:
        rows = metrics.band_table(y, s, num.to_numpy(dtype=float), cfg)
        if rows:
            out[idc] = rows
    return out


def same_predictions(p1, p2, cfg):
    """Largest difference between two runs' predictions of a row (for classes: 1.0 when any row changed)."""
    return compare_runs(p1, p2, cfg)["max_difference"]


def compare_runs(p1, p2, cfg):
    ids = p1[cfg["id_column"]].tolist()
    classes = [c for c in p1.columns if c != cfg["id_column"]] if cfg["probabilities"] else None
    diff = _changed(values(p1, ids, cfg, classes), values(p2, ids, cfg, classes), cfg)
    return {"max_difference": float(diff.max()), "rows_changed": int((diff > 1e-6).sum()), "rows": int(len(diff))}


def twice(run_once, cfg, what):
    """Runs a train-and-predict function once or twice, as checks.rerun says. Returns (first predictions,
    comparison or None). Raises Rejected when the runs must be equal and are not."""
    first = run_once("1")
    mode = cfg["checks"]["rerun"]
    if mode == "off":
        return first, None
    cmp_ = compare_runs(first[0], run_once("2")[0], cfg)
    if mode == "exact" and cmp_["max_difference"] > 1e-6:
        raise Rejected(f"two runs of the same code {what} gave different predictions ({cmp_['rows_changed']:,} of "
                       f"{cmp_['rows']:,} rows changed, largest difference {cmp_['max_difference']:.3g}); fix the "
                       "random seeds, or set checks.rerun to 'report' in the spec when training cannot be exactly repeatable")
    return first, cmp_


def truth(column, cfg, classes=None):
    """The target in the form the metrics take; class numbers (columns of the matrix) when scored on probabilities."""
    y = config.target_values(column, cfg)
    if cfg["probabilities"]:
        number = {c: i for i, c in enumerate(classes)}
        return np.array([number[v] for v in y], dtype=int)
    return y


def score_predictions(pred, cfg, P, prior_best=None):
    """Returns {'public': {...}, 'private': {...}}. The score column may have
    the same name as the target column, so scores are merged under a private name."""
    idc, tgt = cfg["id_column"], cfg["target_column"]
    m = config.read_labeled(P["holdout_full"], cfg, dtype={idc: str})
    classes = classes_of(P)
    y_all, s_all = truth(m[tgt], cfg, classes), values(pred, m[idc], cfg, classes)
    if not complete(s_all):
        raise Rejected("some hold-out rows have no prediction")
    old_all = None if prior_best is None else values(prior_best, m[idc], cfg, classes)
    g_all = metrics.group_codes(m[cfg["group_column"]]) if cfg.get("group_column") in m.columns else None
    out = {}
    for half in ("public", "private", "all"):                  # "all" (both halves) stays private until the reveal
        mask = np.ones(len(m), dtype=bool) if half == "all" else (m["_half"] == half).to_numpy()
        part, y, s = m[mask], y_all[mask], s_all[mask]
        g = None if g_all is None else g_all[mask]
        res = metrics.all_metrics(y, s, cfg, classes if cfg["probabilities"] else None)
        res["interval_90"] = metrics.interval(y, s, cfg, groups=g)
        if g is not None:
            res["groups"] = int(len(np.unique(g)))
        res["slices"] = {c: metrics.slice_table(y, s, part[c].tolist(), cfg)
                         for c in cfg["metric"]["slices"] if c in part.columns}
        try:
            res["bands"] = _bands(part, y, s, cfg)
        except Exception as e:                                 # extra information only
            res["bands"] = {}
            res.setdefault("notes", []).append(f"bands could not be computed: {type(e).__name__}: {e}")
        if old_all is not None and complete(old_all[mask]):
            res["win_share_vs_previous_best"] = metrics.win_share(y, s, old_all[mask], cfg, groups=g)
        out[half] = res
    return out


def ok_runs(P, counted_only=False):
    runs = []
    if P["runs"].exists():
        for f in P["runs"].glob("*/score_public.json"):
            try:
                d = json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
            if d.get("status") == "ok" and not d.get("dry_run") and (d.get("counts") or not counted_only):
                runs.append(d)
    return sorted(runs, key=lambda d: (d["scored_at"], d["submission"]))


def best_run(runs):
    return max(runs, key=lambda d: (d["public"]["primary"], d["scored_at"])) if runs else None


def build_leaderboard(comp):
    cfg = config.load(comp)
    P = config.paths(comp, cfg)
    every = sorted(ok_runs(P), key=lambda d: (-d["public"]["primary"], d["scored_at"]))
    runs = [d for d in every if d.get("kind") != "side_run"]
    side = [d for d in every if d.get("kind") == "side_run"]
    lines = [f"# Leaderboard: {cfg['name']}", "", f"Public half of the hold-out. Updated {now()}.", ""]
    if runs:
        name = runs[0]["public"]["primary_name"]
        extra = sorted({k for d in runs for k in d["public"]["reported"]})
        cols = ["rank", "submission", "round", "kind", name, "interval_90"] + extra + \
               ["predicted", "beats_previous_best", "train_seconds", "code_lines"]
        lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for i, d in enumerate(runs, 1):
            p = d["public"]
            iv = p.get("interval_90")
            row = [i, d["submission"], d["round"], d.get("kind", ""), f"{p['primary']:.4f}",
                   "" if not iv else f"{iv[0]:.3f} to {iv[1]:.3f}"]
            row += ["" if p["reported"].get(k) is None else f"{p['reported'][k]:.4f}" for k in extra]
            ws = p.get("win_share_vs_previous_best")
            row += ["" if d.get("predicted_primary") is None else f"{d['predicted_primary']:.4f}",
                    "" if ws is None else f"{ws:.0%} of resamples", f"{d.get('train_seconds', 0):.0f}", d.get("code_lines")]
            lines.append("| " + " | ".join(str(v) for v in row) + " |")
    else:
        lines.append("No scored submissions yet.")
    if side:
        lines += ["", "## Side runs (never candidates: they use an input the run forbids, or answer a side question)", "",
                  "| submission | round | " + side[0]["public"]["primary_name"] + " | interval_90 |", "|---|---|---|---|"]
        for d in side:
            iv = d["public"].get("interval_90")
            lines.append(f"| {d['submission']} | {d['round']} | {d['public']['primary']:.4f} | "
                         + ("" if not iv else f"{iv[0]:.3f} to {iv[1]:.3f}") + " |")
    P["leaderboard_dir"].mkdir(parents=True, exist_ok=True)
    (P["leaderboard_dir"] / "leaderboard.md").write_text("\n".join(lines) + "\n")
    return runs


def referee(comp, rnd, submission, dry_run=False, kind="team", family=None, job=None):
    """Scores one submission folder. kind: 'team' (counts against the round's
    limit, needs a predicted score), 'reference' or 'baseline' (made by the
    system in round 0). Returns the public record."""
    comp = Path(comp)
    cfg = config.load(comp)
    P = config.paths(comp, cfg)
    if not P["dev"].exists() or not P["holdout_full"].exists():
        raise Refused("no data split found; the setup has not finished")
    src = Path(submission).expanduser().resolve()
    if not src.is_dir():
        raise Refused(f"submission folder not found: {src}")
    lim, counts = cfg["limits"], kind == "team"
    prior = ok_runs(P)
    if counts and not dry_run:
        if rnd > int(lim["max_rounds"]):
            raise Refused(f"round {rnd} is beyond max_rounds = {lim['max_rounds']}")
        used = sum(1 for d in prior if d.get("counts") and d["round"] == rnd)
        if used >= int(lim["scored_per_round"]):
            raise Refused(f"round {rnd} already has its {lim['scored_per_round']} scored model(s)")
    P["runs"].mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = f"{'dry_' if dry_run else ''}r{int(rnd):02d}_{kind}_{stamp}"
    sub_id, n = base, 1
    while (P["runs"] / sub_id).exists():
        n += 1
        sub_id = f"{base}_{n}"
    run_dir = P["runs"] / sub_id
    code_dir, work, log = run_dir / "code", run_dir / "work", run_dir / "run.log"
    shutil.copytree(src, code_dir, ignore=IGNORE)
    work.mkdir(parents=True)
    record = {"submission": sub_id, "round": int(rnd), "kind": kind, "counts": counts, "dry_run": dry_run,
              "scored_at": now(), "job": job, "code_lines": limits.code_lines(code_dir),
              "predicted_primary": predicted(code_dir), "primary_metric": metrics.label(
                  cfg["metric"]["primary_name"], cfg["metric"]["primary_param"])}

    def finish(status, **more):
        record.update(status=status, **more)
        (run_dir / "score_public.json").write_text(json.dumps(record, indent=2))
        shutil.rmtree(work, ignore_errors=True)
        return record

    try:
        broken = limits.violations(code_dir, cfg, family or ("logistic" if kind == "reference" else None),
                                   None if kind in ("reference", "baseline") else int(rnd))
        if broken:
            raise Rejected("limits broken: " + "; ".join(broken))
        if cfg.get("text_column"):
            record.update({k: v for k, v in limits.declared(code_dir).items() if v})
            if record.get("rung") in config.GPU_RUNGS:
                gpu = machine.gpu()
                if not gpu.get("cuda"):
                    raise Refused(f"rung '{record['rung']}' needs an NVIDIA GPU and this executor has none"
                                  + (f" ({gpu['error']})" if gpu.get("error") else "")
                                  + ". Run  bash arena.sh doctor  on the executor to see why.")
                base = config.models_root() / record["base_model"]
                if not (base / "config.json").exists():
                    raise Refused(f"the approved model '{record['base_model']}' is not in the models folder "
                                  f"({base} has no config.json). Download it there, then run  bash arena.sh doctor")
        if counts and record["predicted_primary"] is None:
            raise Rejected("SUBMISSION.md has no line 'predicted_primary: <number>' "
                           "(every scored model needs a predicted score)")
        hold_ids = pd.read_csv(P["holdout_features"], dtype={cfg["id_column"]: str},
                               usecols=[cfg["id_column"]])[cfg["id_column"]].tolist()
        classes = classes_of(P)

        def run_once(tag):
            out, secs, _ = pipeline(code_dir, work, tag, cfg, P["dev"], P["holdout_features"], log)
            return read_predictions(out, cfg, hold_ids, classes), secs

        (pred1, train_s), rerun = twice(run_once, cfg, "")
        if rerun is not None:
            record["rerun"] = rerun
        mode = cfg["checks"]["id_and_order_invariance"]
        if mode != "off":
            inv = invariance_check(code_dir, work, cfg, work / "model_1", P["holdout_features"], pred1, log, classes)
            record["id_and_order_invariance"] = inv
            if mode == "reject" and (inv.get("error") or inv.get("max_difference", 0) > 1e-6):
                raise Rejected("predictions change when the input rows are shuffled and the ids are exchanged "
                               f"between rows ({inv}); the spec forbids the id and the row order as inputs")
    except Rejected as e:
        tail = log.read_text(errors="ignore")[-4000:] if log.exists() else ""
        return finish("rejected", reason=str(e), log_tail=tail)
    except Refused:
        shutil.rmtree(run_dir, ignore_errors=True)             # nothing ran: leave no trace of a run
        raise
    record["train_seconds"] = round(train_s, 1)
    if dry_run:                     # a contract check never reveals a score
        return finish("ok", contract_only=True)
    # The model to beat is the best counted (team) model; before any exists, the best reference or baseline.
    best = best_run([d for d in prior if d.get("counts")] or [d for d in prior if d.get("kind") != "side_run"])
    best_pred = None
    if best is not None:
        f = P["runs"] / best["submission"] / "predictions.csv"
        if f.exists():
            best_pred = config.read_saved_predictions(f, cfg)
            record["previous_best"] = best["submission"]
    scores = score_predictions(pred1, cfg, P, best_pred)
    pred1.to_csv(run_dir / "predictions.csv", index=False)
    if kind not in ("reference", "baseline"):                  # how the new model stands against the round-0 models
        try:
            versus = paired(pred1, [d for d in prior if d.get("kind") in ("reference", "baseline")], cfg, P, ("public",))
            scores["public"]["win_share_vs_round0"] = {k: v["public"] for k, v in versus.items()}
        except Exception as e:                                 # extra information only
            scores["public"].setdefault("notes", []).append(f"comparison with round 0 failed: {type(e).__name__}: {e}")
    P["private_scores"].mkdir(parents=True, exist_ok=True)
    (P["private_scores"] / f"{sub_id}.json").write_text(json.dumps(
        {"submission": sub_id, "private": scores["private"], "all": scores["all"]}, indent=2))
    finish("ok", public=scores["public"])
    build_leaderboard(comp)
    return record


def paired(pred, others, cfg, P, halves):
    """Share of bootstrap resamples in which `pred` beats each of `others` (score records) on the
    primary metric, per half ("public", "private", "all"). Returns {other submission: {half: share}}."""
    idc, tgt = cfg["id_column"], cfg["target_column"]
    full = config.read_labeled(P["holdout_full"], cfg, dtype={idc: str})
    classes = classes_of(P)
    y_all, new = truth(full[tgt], cfg, classes), values(pred, full[idc], cfg, classes)
    gc = cfg.get("group_column")
    g_all = metrics.group_codes(full[gc]) if gc and gc in full.columns else None
    out = {}
    for d in others:
        f = P["runs"] / d["submission"] / "predictions.csv"
        if not f.exists():
            continue
        old = values(config.read_saved_predictions(f, cfg), full[idc], cfg, classes)
        res = {}
        for half in halves:
            mask = np.ones(len(full), dtype=bool) if half == "all" else (full["_half"] == half).to_numpy()
            if complete(new[mask]) and complete(old[mask]):
                res[half] = metrics.win_share(y_all[mask], new[mask], old[mask], cfg,
                                              groups=None if g_all is None else g_all[mask])
        out[d["submission"]] = res
    return out


def reveal_paired(comp):
    """Final stage only: every model against every other, on the private half and the whole hold-out.
    {row model: {column model: {"private": share, "all": share}}} = share of resamples the row model wins."""
    cfg = config.load(comp)
    P = config.paths(comp, cfg)
    runs = [d for d in ok_runs(P) if d.get("kind") != "side_run"]
    table = {}
    for d in runs:
        f = P["runs"] / d["submission"] / "predictions.csv"
        if not f.exists():
            continue
        pred = config.read_saved_predictions(f, cfg)
        table[d["submission"]] = paired(pred, [o for o in runs if o["submission"] != d["submission"]], cfg, P,
                                        ("private", "all"))
    return table


def reveal_private(comp):
    """Final stage only: public and private scores of every scored model."""
    cfg = config.load(comp)
    P = config.paths(comp, cfg)
    rows = []
    for d in ok_runs(P):
        f = P["private_scores"] / f"{d['submission']}.json"
        saved = json.loads(f.read_text()) if f.exists() else {}
        priv, both = saved.get("private"), saved.get("all")
        rows.append({"submission": d["submission"], "round": d["round"], "kind": d.get("kind"),
                     "public": d["public"]["primary"], "private": None if priv is None else priv["primary"],
                     "private_interval_90": None if priv is None else priv.get("interval_90"),
                     "private_reported": None if priv is None else priv["reported"],
                     "all": None if both is None else both["primary"],
                     "all_interval_90": None if both is None else both.get("interval_90"),
                     "all_reported": None if both is None else both.get("reported"),
                     "all_slices": None if both is None else both.get("slices"),
                     "all_rows": None if both is None else both.get("rows"),
                     "all_per_class": None if both is None else both.get("per_class"),
                     "all_positives": None if both is None else both.get("positives")})
    return rows
