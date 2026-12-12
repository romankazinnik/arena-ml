"""Code competitions: builds the inference notebook and its bundle from a model the core has finished,
proves them on this machine, and leaves the upload to the operator (HOW_TO_UPLOAD.md says which clicks).

  notebook NAME [--submission ID] --output-file submission.parquet [--columns id,model] [--check-rows 20]
      a task scored on probabilities: [--columns id] [--class-prefix Status_]  or  --columns id,label --top-k 3
  notebook-test NAME          runs the notebook's code again on this machine against the last bundle
  record NAME --model ID --public-score X     the score of a notebook you submitted by hand
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE_CODE = Path(__file__).resolve().parent
ROOT = HERE_CODE.parent
sys.path.insert(0, str(ROOT / "core"))

GPU_AGREEMENT, GPU_TOLERANCE = 0.9, 0.02      # a GPU model on another GPU: a few borderline rows may differ


def _finished(comp, wanted=None):
    """The folder of a finished model: final/<id> first, then test_predictions/<id>; the newest when no id is given."""
    hits = []
    for folder in ("final", "test_predictions"):
        base = comp / folder
        for d in sorted(base.glob("*")) if base.is_dir() else []:
            if (d / "READY").exists() and (d / "model").is_dir() and (d / "predictions.csv").exists():
                hits.append(d)
    if wanted:
        hits = [d for d in hits if d.name == wanted]
    else:
        hits.sort(key=lambda d: (d.parent.name != "final", -d.stat().st_mtime))
    return hits[0] if hits else None


def build(tool, a):
    from arena import adapter, config, limits, machine, referee
    import pandas as pd
    comp = tool.COMPETITIONS / a.name
    if not (comp / config.SPEC_FILE).exists():
        tool._fail(f"competition '{a.name}' has no accepted spec at {comp}.\n      Fix: run the competition first; "
                   "the notebook is built from a model the core has finished")
    st = tool._load(a.name)
    cfg, P = config.load(comp), config.paths(comp)
    src = _finished(comp, a.submission)
    if src is None:
        tool._fail(f"no finished model{' called ' + a.submission if a.submission else ''} under {comp}/final or "
                   f"{comp}/test_predictions.\n      Fix: the orchestrator sends a test_predictions or final job; "
                   "wait for its report, then run this command again")
    sub, code = src.name, P["runs"] / src.name / "code"
    declared = limits.declared(code)
    gpu_model = declared.get("rung") in config.GPU_RUNGS
    columns = [c.strip() for c in a.columns.split(",")] if a.columns else cfg["submission"]["columns"]
    proba = cfg["probabilities"]
    classes = referee.classes_of(P) or []
    if proba and not a.top_k:                              # the id, then one column per class (with the prefix)
        columns = [columns[0]] + [a.class_prefix + c for c in classes]
    elif len(columns) != 2:
        tool._fail("--columns must name two columns: the id and the prediction, for example  --columns id,model")
    out = tool.HERE / "outbox" / f"{a.name}_notebook_{sub}"
    if out.exists():
        shutil.rmtree(out)
    bundle = out / "bundle"
    bundle.mkdir(parents=True)
    shutil.copytree(code, bundle / "code", ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    shutil.copytree(src / "model", bundle / "model")
    adapted = adapter.note(comp)                           # the competition's own script that shapes the raw files
    if adapted:
        shutil.copyfile(comp / adapter.FILE, bundle / "adapter.py")
    rows = pd.read_csv(P["holdout_small"] if P["holdout_small"].exists() else P["holdout_features"],
                       dtype=str, keep_default_na=False, na_filter=False).head(a.check_rows)
    rows.to_csv(bundle / "check_input.csv", index=False)
    env = referee.env_for(cfg)
    r = subprocess.run([sys.executable, "predict.py", "--model-dir", str(bundle / "model"), "--input",
                        str(bundle / "check_input.csv"), "--output", str(bundle / "check_expected.csv")],
                       cwd=bundle / "code", env=env, capture_output=True, text=True)
    if r.returncode != 0 or not (bundle / "check_expected.csv").exists():
        tool._fail("the finished model could not predict the check rows on this machine:\n      "
                   + "\n      ".join((r.stdout + r.stderr).strip().splitlines()[-8:])
                   + "\n      Fix: run this command on the machine that trained the model (it needs the same libraries, "
                     "and the base model for an adapter model)")
    needs_base = gpu_model and not any((bundle / "model").rglob("model.safetensors")) and bool(declared.get("base_model"))
    keep = ("ARENA_ID_COLUMN", "ARENA_TARGET_COLUMN", "ARENA_POSITIVE_CLASS", "ARENA_TRAIN_ONLY_COLUMNS",
            "ARENA_SCORE_COLUMN", "ARENA_INPUTS", "ARENA_TASK", "ARENA_VALUE", "ARENA_TEXT_COLUMN", "ARENA_GROUP_COLUMN")
    info = {"kit_version": tool.kit_version(), "competition": a.name, "slug": st["slug"], "submission": sub,
            "rung": declared.get("rung"), "base_model": declared.get("base_model"), "needs_base_model": needs_base,
            "id_column": cfg["id_column"], "score_column": cfg["score_column"], "value": cfg["submission"]["value"],
            "test_file": adapted["test"] if adapted else cfg["data"]["test"], "adapter": bool(adapted),
            "output_file": a.output_file, "output_columns": columns,
            "classes": classes if proba else None, "top_k": a.top_k if proba else None,
            "min_agreement": GPU_AGREEMENT if gpu_model else 1.0,
            "tolerance": GPU_TOLERANCE if gpu_model else (1e-4 if proba else 1e-6),
            "env": {k: env[k] for k in keep}, "versions": machine.versions(), "check_rows": int(len(rows))}
    (bundle / "bundle.json").write_text(json.dumps(info, indent=1))
    (bundle / "ARENA_BUNDLE").write_text("arena bundle\n")
    source = (HERE_CODE / "notebook_main.py").read_text()
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": source.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (out / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
    size = sum(f.stat().st_size for f in bundle.rglob("*") if f.is_file()) / 1e6
    (out / "HOW_TO_UPLOAD.md").write_text(_how_to(info, out, size, gpu_model))
    print(f"PASS  bundle and notebook written: {out}  (bundle {size:,.0f} MB)")
    ok = test(tool, a.name, out)
    print(f"\nNext: {out / 'HOW_TO_UPLOAD.md'}" if ok else "\nFAIL  do not upload: the notebook did not pass on this machine.")
    return 0 if ok else 1


def test(tool, name, out=None):
    """Runs the notebook's code on this machine, with folders laid out as on Kaggle. True when it passes."""
    from arena import config
    import pandas as pd
    if out is None:
        made = sorted((tool.HERE / "outbox").glob(f"{name}_notebook_*"), key=lambda d: d.stat().st_mtime)
        if not made:
            tool._fail(f"no notebook has been built for '{name}'.\n      Fix: bash kaggle_part/kaggle.sh notebook {name} --output-file <file>")
        out = made[-1]
    info = json.loads((out / "bundle" / "bundle.json").read_text())
    comp = tool.COMPETITIONS / name
    P = config.paths(comp, config.load(comp))
    with tempfile.TemporaryDirectory(prefix="arena_nb_") as d:
        d = Path(d)
        inp, work = d / "input", d / "working"
        (inp / "competitions" / info["slug"]).mkdir(parents=True)
        work.mkdir()
        os.symlink(out / "bundle", inp / "my-bundle", target_is_directory=True)
        source = (comp / "data" / "original" / info["test_file"]).resolve() if info.get("adapter") else P["raw_test"]
        shutil.copyfile(source, inp / "competitions" / info["slug"] / info["test_file"])
        if info["needs_base_model"]:
            os.symlink(config.models_root() / info["base_model"], inp / info["base_model"], target_is_directory=True)
        cells = json.loads((out / "notebook.ipynb").read_text())["cells"]
        script = d / "notebook_as_script.py"
        script.write_text("".join("".join(c["source"]) for c in cells if c["cell_type"] == "code"))
        env = dict(os.environ, ARENA_NB_INPUT=str(inp), ARENA_NB_WORKING=str(work))
        r = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
        print("      " + "\n      ".join((r.stdout + r.stderr).strip().splitlines()[-14:]))
        f = work / info["output_file"]
        if r.returncode != 0 or not f.exists():
            print("FAIL  the notebook's code did not finish on this machine (its last lines are above)")
            return False
        got = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f, dtype=str, keep_default_na=False)
        ids = pd.read_csv(P["raw_test"], usecols=[info["id_column"]], dtype=str)[info["id_column"]].tolist()
        left = sorted(p.name for p in work.iterdir())
        if list(got.columns) != info["output_columns"] or got[info["output_columns"][0]].astype(str).tolist() != ids:
            print(f"FAIL  {f.name} has the columns {list(got.columns)} and {len(got)} rows; expected {info['output_columns']} "
                  f"and the {len(ids)} ids of the test file in its order")
            return False
        if left != [info["output_file"]]:
            print(f"FAIL  the notebook left other files in its working folder: {left}")
            return False
    print(f"PASS  the notebook's code ran on this machine: self-check passed, {f.name} holds {len(got)} rows, "
          f"columns {list(got.columns)}")
    return True


def _how_to(info, out, size, gpu_model):
    base = (f"   - the base model `{info['base_model']}`: search it under Add Input > Models, or upload the folder "
            f"`{info['base_model']}` from your models folder as a second private dataset. If its folder on Kaggle has "
            "another name, the notebook's first run prints the folders it sees: copy the right one into `BASE_MODEL_DIR` "
            "at the top of the notebook.\n") if info["needs_base_model"] else ""
    return f"""# Upload by hand: model `{info['submission']}` for `{info['slug']}`

Everything was run on this machine first: the notebook's code reproduced its stored predictions and wrote
`{info['output_file']}`. What is left is clicking. About 10 minutes.

1. **Upload the bundle as a private dataset.** kaggle.com > Datasets > New Dataset > drag the folder
   `{out / 'bundle'}` ({size:,.0f} MB) into the window > keep it Private > Create.
   For a later model of the same competition: open that dataset > New Version > drag the new bundle folder.
2. **Create the notebook.** Open the competition `{info['slug']}` > Code > New Notebook > File > Import Notebook >
   choose `{out / 'notebook.ipynb'}`.
3. **Set the right-hand panel.**
   - Add Input: the competition's data (usually attached already) and your bundle dataset.
{base}   - Settings > Accelerator: {'GPU (T4 x2 or the largest offered)' if gpu_model else 'None is enough (this model runs on the CPU)'}.
   - Settings > Internet: Off.
4. **Run once in the editor** (Run All). The last line must start with `PASS  wrote`. Every line that starts with
   `FAIL` says what failed and how to fix it.
5. **Save Version** > Save & Run All (Commit). When the run has finished: open the version > Output > Submit to
   Competition (or the competition's Submit Prediction button, choosing this notebook version).
6. **Tell the kit the score** when Kaggle shows it:
   `bash kaggle_part/kaggle.sh record {info['competition']} --model {info['submission']} --public-score <the score>`

The notebook checks itself on every run: before it predicts, it reproduces {info['check_rows']} stored predictions
({'at least ' + format(info['min_agreement'], '.0%') + ' must agree: another GPU can change a borderline row' if info['value'] == 'label' and gpu_model else 'all must agree'}).
If that check fails in the hidden re-run, Kaggle reports a notebook error and no score: a wrong model is never scored silently.
"""


def record(tool, a):
    st = tool._load(a.name)
    existing = next((x for x in st["submissions"] if x.get("model") == a.model and x.get("source_sha256") == "model:" + a.model), None)
    if existing:
        n = existing["n"]
        existing.update(sent=True, public_score=str(a.public_score), private_score=None if a.private_score is None else str(a.private_score), status="scored (typed in by the operator)")
    else:
        n = len(st["submissions"]) + 1
        st["submissions"].append({"n": n, "sent": True, "time": tool._now(), "kind": "notebook", "model": a.model,
                                  "file": None, "source": "notebook submitted by hand", "source_sha256": "model:" + a.model, "rows": None,
                                  "message": f"arena {a.name} #{n} notebook {a.model}", "public_score": str(a.public_score),
                                  "private_score": None if a.private_score is None else str(a.private_score),
                                  "status": "scored (typed in by the operator)"})
    tool._save(a.name, st)
    try:
        tool._leaderboard(a.name, st)
    except Exception:
        pass
    tool._publish(a.name, st)
    print(f"PASS  recorded: {a.model} public score {a.public_score} (submission {n} of '{a.name}')")
