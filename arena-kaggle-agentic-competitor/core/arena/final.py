"""Final stage: train a scored submission's exact code on every labeled row
and score the real test file."""
import json
import shutil
from pathlib import Path

import pandas as pd

from . import config, limits, referee


def final(comp: Path, sub_id: str, where: str = "final_dir"):
    """where: "final_dir" (final stage) or "test_predictions_dir" (predictions of a scored model on the test
    file during the run; nothing about the private half of the hold-out is touched)."""
    comp = Path(comp)
    cfg = config.load(comp)
    P = config.paths(comp, cfg)
    code = P["runs"] / sub_id / "code"
    if not code.is_dir() or not (P["runs"] / sub_id / "predictions.csv").exists():
        raise referee.Refused(f"{sub_id} is not a scored submission")
    idc, sc = cfg["id_column"], cfg["score_column"]
    out = P[where] / sub_id
    work = out / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    log = out / "final.log"
    test = pd.read_csv(P["raw_test"], dtype={idc: str}, low_memory=False)
    classes = referee.classes_of(P)

    def run_once(tag):
        pred, _, _ = referee.pipeline(code, work, tag, cfg, P["raw_train"], P["raw_test"], log)
        return (referee.read_predictions(pred, cfg, test[idc].tolist(), classes),)

    (first,), rerun = referee.twice(run_once, cfg, "on the full training file")
    final_pred = first.set_index(idc).loc[test[idc]].reset_index()
    final_pred.to_csv(out / "predictions.csv", index=False)
    cols = referee.value_columns(cfg, classes)
    if cfg["submission"]["also_write_scored_test_file"]:
        scored = test.copy()
        for c in cols:                                     # probabilities: one column per class, "<target>=<class>"
            scored[f"{cfg['target_column']}={c}" if cfg["probabilities"] else c] = final_pred[c].to_numpy()
        scored.to_csv(out / "test_scored.csv", index=False)
    if (out / "model").exists():
        shutil.rmtree(out / "model")
    shutil.copytree(work / "model_1", out / "model")
    shutil.rmtree(work, ignore_errors=True)
    s = final_pred[cols].idxmax(axis=1) if cfg["probabilities"] else final_pred[sc]
    n_train = int(len(pd.read_csv(P["raw_train"], usecols=[idc], low_memory=False)))
    summary = {"submission": sub_id, "training_rows": n_train, "test_rows": int(len(final_pred)),
               "columns": list(final_pred.columns), "predictions_file": str(out / "predictions.csv"),
               "model_folder": str(out / "model")}
    if cfg["task_type"] == "multiclass":
        summary["rows_per_predicted_class"] = {str(k): int(v) for k, v in s.value_counts().items()}
    else:
        summary.update(score_min=float(s.min()), score_median=float(s.median()),
                       score_p99=float(s.quantile(0.99)), score_max=float(s.max()))
    if rerun is not None:
        summary["rerun"] = rerun
    summary.update({k: v for k, v in limits.declared(code).items() if v})
    (out / "final_summary.json").write_text(json.dumps(summary, indent=2))
    return out, summary
