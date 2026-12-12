"""Self-test of the Kaggle part with a stand-in kaggle command (no network, no account).
Run:  bash kaggle_part/kaggle.sh selftest"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
results = []


def ok(cond, what, detail=""):
    results.append(bool(cond))
    print(("PASS  " if cond else "FAIL  ") + what + ("" if cond else f"\n      {str(detail)[-600:]}"))


def main():
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="arena_kaggle_selftest_")).resolve()
    env = dict(os.environ, ARENA_KAGGLE_HOME=str(tmp / "kaggle_home"), ARENA_COMPETITIONS=str(tmp / "competitions"),
               ARENA_SHARED=str(tmp / "shared"), ARENA_KAGGLE_EXE=f"{sys.executable} {HERE / '_stub_kaggle.py'}",
               STUB_STATE=str(tmp / "stub.json"), ARENA_KAGGLE_WAIT="0")
    env.pop("STUB_FAIL", None)

    def call(*args, stdin="", **more):
        r = subprocess.run([sys.executable, str(HERE / "kaggle_tool.py"), *args], input=stdin, capture_output=True,
                           text=True, env=dict(env, **more), timeout=300)
        return r.returncode, r.stdout + r.stderr

    def state():
        return json.loads((tmp / "kaggle_home" / "state" / "t1.json").read_text())

    def stub():
        f = tmp / "stub.json"
        return json.loads(f.read_text())["submissions"] if f.exists() else []

    def predictions(folder, sub, ids, ready=True, header=("row_id", "p"), shift=0):
        d = tmp / "competitions" / "t1" / folder / sub
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "predictions.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows([i, f"{0.1 + ((int(i) + shift) % 9) / 10:.3f}"] for i in ids)
        if ready:
            (d / "READY").write_text("x")
        time.sleep(0.02)
        return d

    code, out = call("check")
    ok(code == 0 and "signed in" in out, "check passes when the command works and is signed in", out)
    code, out = call("check", STUB_FAIL="auth")
    ok(code != 0 and "access_token" in out, "check explains how to sign in when it is not", out)
    code, out = call("list")
    ok(code == 0 and out.startswith("stub-comp"), "list shows the short names of open competitions", out)
    code, out = call("prepare", "stub-comp", "--name", "t1", STUB_FAIL="403")
    ok(code != 0 and "accept its rules" in out, "a refused download says to accept the competition's rules", out)
    code, out = call("prepare", "stub-comp", "--name", "t1")
    raw = tmp / "competitions" / "t1" / "data" / "raw"
    ok(code == 0 and (raw / "train.csv").exists() and (raw / "test.csv").exists() and state()["submission_header"] == ["id", "target"],
       "prepare downloads the files, creates the competition for the core and keeps Kaggle's header", out)
    ok((tmp / "shared" / "t1" / "kaggle" / "kaggle_brief.md").exists(), "prepare leaves a brief for the orchestrator in the shared folder")
    ids = [str(1000 + i) for i in range(40)]
    predictions("test_predictions", "r01_team_a", list(reversed(ids)))
    code, out = call("watch", "t1", "--once")
    ok(code == 0 and "no standing approval" in out and not stub(), "without a standing approval the watcher submits nothing", out)
    code, out = call("approve", "t1", stdin="no\n")
    ok("Not approved" in out and not state()["standing"].get("approved"), "the standing approval needs a typed yes", out)
    code, out = call("approve", "t1", "--max", "3", "--per-day", "2", stdin="yes\n")
    ok(code == 0 and state()["standing"].get("approved") is True, "a typed yes records the standing approval", out)
    predictions("test_predictions", "r02_team_unfinished", ids, ready=False)
    code, out = call("watch", "t1", "--once")
    s = stub()
    ok(code == 0 and len(s) == 1 and s[0]["header"] == ["id", "target"] and s[0]["first_ids"] == ids[:3] and s[0]["rows"] == 40,
       "the watcher submits a finished file with Kaggle's header and row order, and skips an unfinished one", out + str(s))
    st = state()["submissions"][0]
    ok(st["status"] == "scored" and st["public_score"] == "0.81000" and st["leaderboard"]["place"] == 91
       and st["leaderboard"]["teams"] == 100, "the score and the leaderboard place are recorded", st)
    md = (tmp / "shared" / "t1" / "kaggle" / "kaggle_submissions.md").read_text()
    ok("r01_team_a" in md and "0.81000" in md and "hidden from the grandmaster" in md,
       "the shared folder gets the table for the orchestrator, marked as hidden from the roles", md)
    code, out = call("watch", "t1", "--once")
    ok(len(stub()) == 1, "a file is never submitted twice", out)
    predictions("test_predictions", "r02_team_bad", ids[:-1] + ["77"])
    for _ in range(4):
        code, out = call("watch", "t1", "--once")
    bad = [x for x in state()["submissions"] if x["model"] == "r02_team_bad"]
    ok(len(stub()) == 1 and len(bad) == 3 and all(x["status"] == "failed" for x in bad) and "do not match" in bad[0]["error"],
       "predictions whose ids do not match Kaggle's sample are refused, three tries at most, and never sent", out)
    predictions("test_predictions", "r02_team_same", list(reversed(ids)))
    code, out = call("watch", "t1", "--once")
    same = [x for x in state()["submissions"] if x["model"] == "r02_team_same"]
    ok(len(stub()) == 1 and len(same) == 1 and same[0]["public_score"] == "0.81000" and "not submitted again" in out,
       "a model with exactly the same predictions is not sent again and takes the first one's score", out)
    predictions("test_predictions", "r02_team_b", ids, shift=1)
    code, out = call("watch", "t1", "--once")
    ok(len(stub()) == 2, "the next round's file is submitted", out)
    predictions("test_predictions", "r03_team_c", ids, shift=2)
    code, out = call("watch", "t1", "--once")
    ok(len(stub()) == 2 and "waits until tomorrow" in out, "the daily cap holds the next file back", out)
    code, out = call("approve", "t1", "--max", "2", "--per-day", "9", stdin="yes\n")
    code, out = call("watch", "t1", "--once")
    ok(len(stub()) == 2 and "cap of 2" in out, "the total cap stops further submissions", out)
    code, out = call("approve", "t1", "--max", "8", "--per-day", "9", stdin="yes\n")
    code, out = call("revoke", "t1")
    code, out = call("watch", "t1", "--once")
    ok(len(stub()) == 2 and "no standing approval" in out, "after revoke nothing more is submitted", out)
    predictions("final", "r03_team_c", ids, shift=3)
    code, out = call("submit", "t1", stdin="no\n")
    ok("Not submitted" in out and len(stub()) == 2, "a submission by hand needs a typed yes", out)
    code, out = call("submit", "t1", stdin="yes\n")
    ok(code == 0 and len(stub()) == 3 and "arena final model r03_team_c" in stub()[-1]["description"],
       "a submission by hand sends the final model's file", out)
    code, out = call("watch", "t1", "--once", STUB_FAIL="submit")
    code, out = call("status", "t1")
    ok(code == 0 and "place" in out and out.count("scored") >= 3, "status lists every submission with score and place", out)
    code, out = call("adopt", "some-comp", "--name", "t1")
    ok(code == 0 and state()["slug"] == "some-comp" and len(state()["submissions"]) >= 3,
       "adopt links an existing competition folder and keeps the history", out)
    code, out = call("status", "nothing")
    ok(code != 0 and "prepare" in out, "an unknown competition gets a clear message", out)
    notebook_part(tmp, env, call)
    upload_part(tmp, env, call)
    probabilities_part(tmp, env, call)
    adapter_part(tmp, env, call)
    n_bad = results.count(False)
    print()
    print(("PASS  all" if not n_bad else f"FAIL  {n_bad} of") + f" {len(results)} checks" + (" passed" if not n_bad else " failed")
          + f" ({time.time() - t0:.0f}s)")
    sys.exit(1 if n_bad else 0)


def notebook_part(tmp, env, call):
    """A code competition from end to end: the core finishes a text model, the Kaggle part builds the notebook
    and its bundle and runs the notebook's code with folders laid out as on Kaggle."""
    print("\nNotebook for a code competition")
    os.environ.update({k: env[k] for k in ("ARENA_COMPETITIONS", "ARENA_SHARED")}, ARENA_MODELS_DIR=str(tmp / "models"),
                      ARENA_CLAUDE=str(tmp / "no_claude"), ARENA_FAKE_GPU="1")
    env["ARENA_MODELS_DIR"] = str(tmp / "models")           # the commands below run with the same models folder
    sys.path.insert(0, str(ROOT / "core"))
    from arena import config, selftest, synthetic
    (tmp / "shared").mkdir(exist_ok=True)
    train, test, _ = synthetic.make_text()
    a = selftest.Arena(tmp, "t2", train, test, [])
    a.ex.use_llm = False
    templates = config.ROOT / "core" / "templates"
    a.step(1)
    a.accept({"name": "t2", "data": {"id_column": "id", "target_column": "model", "train_only_columns": ["prompt_id"],
                                     "group_column": "prompt_id"},
              "task": {"type": "multiclass"}, "metric": {"primary": "balanced_accuracy"},
              "holdout": {"method": "group", "fraction": 0.25}, "checks": {"rerun": "report"},
              "limits": {"train_minutes": 3, "cores": 2},
              "text": {"column": "text", "rungs": {"small_llm": {"from_round": 2, "models": ["tiny-llm"], "train_minutes": 5}}}})
    code, out = call("notebook", "t2", "--output-file", "submission.parquet", "--columns", "id,model")
    ok(code != 0 and ("adopt" in out or "not known" in out), "a notebook for a competition the Kaggle part does not know is refused", out)
    call("adopt", "some-code-comp", "--name", "t2")
    code, out = call("notebook", "t2", "--output-file", "submission.parquet", "--columns", "id,model")
    ok(code != 0 and "no finished model" in out and "Fix:" in out, "without a finished model the command says what to do", out)
    team = a.code("counts", templates / "text_counts_logistic", {"SUBMISSION.md": "rung: counts\npredicted_primary: 0.9\n"})
    a.send("scored", 1, "counts model", team)
    r = a.send("test_predictions", 1, "test predictions")
    ok("status: **ok**" in r, "the core finishes a text model for the notebook", r[:400])
    code, out = call("notebook", "t2", "--output-file", "submission.parquet", "--columns", "id,model")
    made = sorted((tmp / "kaggle_home" / "outbox").glob("t2_notebook_*"))
    ok(code == 0 and "PASS  the notebook's code ran" in out and "20 of 20 stored predictions reproduced" in out and len(made) == 1,
       "the notebook and its bundle are built and proven on this machine", out)
    if made:
        nb = json.loads((made[0] / "notebook.ipynb").read_text())
        info = json.loads((made[0] / "bundle" / "bundle.json").read_text())
        how = (made[0] / "HOW_TO_UPLOAD.md").read_text()
        ok(nb["nbformat"] == 4 and len(nb["cells"]) == 1 and info["output_columns"] == ["id", "model"]
           and info["min_agreement"] == 1.0 and not info["needs_base_model"] and str(tmp) not in json.dumps(info["env"])
           and "record t2 --model" in how, "the bundle holds no local path and the upload steps are written", str(info)[:400])
        (made[0] / "bundle" / "check_expected.csv").write_text(
            (made[0] / "bundle" / "check_expected.csv").read_text().replace("writer-", "wrong-"))
        code, out = call("notebook-test", "t2")
        ok(code != 0 and "self-check" in out and "Fix:" in out, "a model that does not reproduce its stored predictions stops the notebook", out)
    try:
        import torch, transformers  # noqa: F401
        synthetic.tiny_models(tmp / "models")
    except Exception as e:
        print(f"      (the adapter model is not tested here: {type(e).__name__}; it needs PyTorch and transformers)")
    else:
        llm = a.code("llm", templates / "text_small_llm",
                     {"SUBMISSION.md": "rung: small_llm\nbase_model: tiny-llm\npredicted_primary: 0.5\n"},
                     edits=[("train.py", "LR, HEAD_LR, WEIGHT_DECAY = 1e-4, 1e-3, 0.01", "LR, HEAD_LR, WEIGHT_DECAY = 3e-3, 3e-3, 0.01")])
        r = a.send("scored", 2, "adapter model", llm)
        sub = sorted(p.name for p in (a.comp / "runs").glob("r02_team_*"))
        a.send("test_predictions", 2, "test predictions", submission_id=sub[-1] if sub else "none")
        code, out = call("notebook", "t2", "--submission", sub[-1] if sub else "none", "--output-file", "submission.csv")
        made = sorted((tmp / "kaggle_home" / "outbox").glob("t2_notebook_r02_*"))
        info = json.loads((made[0] / "bundle" / "bundle.json").read_text()) if made and (made[0] / "bundle" / "bundle.json").exists() else {}
        ok(code == 0 and "PASS  base model" in out and info.get("needs_base_model") is True and info.get("min_agreement") == 0.9
           and "Add Input > Models" in (made[0] / "HOW_TO_UPLOAD.md").read_text() and "status: **ok**" in r,
           "an adapter model's notebook finds its base model and writes a .csv submission", out)
    code, out = call("record", "t2", "--model", "r01_team_x", "--public-score", "0.4321")
    pub = tmp / "shared" / "t2" / "kaggle" / "kaggle_submissions.md"
    ok(code == 0 and pub.exists() and "0.4321" in pub.read_text() and "notebook" in pub.read_text(),
       "a score typed in for a notebook submission reaches the orchestrator's file", out)


def upload_part(tmp, env, call):
    """A code competition without clicking: the watcher builds, uploads, pushes, waits and submits, one step per pass."""
    print("\nNotebook uploaded and submitted by the watcher")
    import shutil
    comp, home = tmp / "competitions" / "t2", tmp / "kaggle_home"

    def stub():
        return json.loads((tmp / "stub.json").read_text())

    def entries(model):
        return [s for s in json.loads((home / "state" / "t2.json").read_text())["submissions"] if s.get("model") == model]

    def passes(n, **more):
        text = ""
        for _ in range(n):
            text += call("watch", "t2", "--once", **more)[1]
        return text

    def copy_model(new):                                   # another finished model: the same files under a new id
        shutil.copytree(comp / "runs" / first, comp / "runs" / new)
        shutil.copytree(comp / "test_predictions" / first, comp / "test_predictions" / new)

    first = sorted(p.name for p in (comp / "test_predictions").glob("r01_*"))[0]
    code, out = call("adopt", "some-code-comp", "--name", "t2", "--notebook-output", "submission.parquet",
                     "--notebook-columns", "id,model")
    ok(code == 0 and "stubuser" in out, "adopt marks a code competition and finds the Kaggle user name", out)
    before = len(stub()["submissions"])
    out = passes(2)
    ok("no standing approval" in out and not stub().get("datasets"), "without a standing approval nothing is uploaded", out)
    code, out = call("approve", "t2", "--max", "8", "--per-day", "9", stdin="yes\n")
    ok(code == 0 and "private dataset" in out, "the standing approval says what is uploaded for a code competition", out)
    out = passes(7)
    s = stub()
    ds = [k for k in s.get("datasets", {}) if first.replace("_", "-") in k]
    kernel = (s.get("kernels", {}).get("stubuser/arena-t2") or [{}])[-1]
    meta = kernel.get("meta", {})
    ok(len(ds) == 1 and "ARENA_BUNDLE" in s["datasets"][ds[0]][0]["files"] and "-t" in s["datasets"][ds[0]][0]["args"],
       "the bundle is uploaded once, as a dataset named after the model", out)
    ok(meta.get("is_private") is True and meta.get("enable_internet") is False and meta.get("dataset_sources") == ds
       and meta.get("competition_sources") == ["some-code-comp"] and f'EXPECT_MODEL = \\"{first}\\"' in kernel.get("source", ""),
       "the notebook is pushed private, without internet, with the bundle and the competition attached, and names its model", meta)
    sent = s["submissions"][before:]
    e = entries(first)
    ok(len(sent) == 1 and sent[0]["kernel"] == "stubuser/arena-t2" and sent[0]["version"] == "1" and sent[0]["file"] == "submission.parquet"
       and len(e) == 1 and e[0]["status"] == "scored" and e[0]["public_score"],
       "the notebook version is submitted once and its score is recorded", out + str(e))
    md = (tmp / "shared" / "t2" / "kaggle" / "kaggle_submissions.md").read_text()
    ok(first in md and str(e[0]["public_score"]) in md, "the score reaches the orchestrator's file", md)
    passes(2)
    ok(len(stub()["submissions"]) == before + 1 and len(stub()["datasets"]) == 1, "a model is never uploaded or submitted twice")
    copy_model("r01_team_refused")
    out = passes(8, STUB_FAIL="submit_code")
    e = entries("r01_team_refused")
    ok(len(e) == 1 and e[0]["status"].startswith("needs one click") and "version 2" in e[0]["status"]
       and len(stub()["submissions"]) == before + 1 and len(stub()["kernels"]["stubuser/arena-t2"]) == 2,
       "when Kaggle refuses the submission command, the entry says which one click is left", out + str(e))
    copy_model("r01_team_broken")
    out = passes(6, STUB_FAIL="kernel_error")
    e = entries("r01_team_broken")
    n = len(stub()["kernels"]["stubuser/arena-t2"])
    passes(2)
    ok(len(e) == 1 and e[0]["status"] == "failed" and "kaggle.com/code/stubuser/arena-t2" in e[0]["error"]
       and len(stub()["kernels"]["stubuser/arena-t2"]) == n, "a notebook that fails on Kaggle is reported with its address and not retried", out + str(e))
    made = home / "outbox" / f"t2_notebook_{first}"
    zipped = home / "outbox" / "t2_notebook_zipped"
    shutil.copytree(made, zipped, ignore=shutil.ignore_patterns("kernel"))
    for name in ("code", "model"):                         # as an upload from the command line can leave the folders
        shutil.make_archive(str(zipped / "bundle" / name), "zip", zipped / "bundle" / name)
        shutil.rmtree(zipped / "bundle" / name)
    os.utime(zipped)                                       # notebook-test takes the newest notebook folder
    nb = zipped / "notebook.ipynb"
    plain = nb.read_text()
    nb.write_text(plain.replace('EXPECT_MODEL = \\"\\"', f'EXPECT_MODEL = \\"{first}\\"'))      # as the watcher pushes it
    code, out = call("notebook-test", "t2")
    ok(code == 0 and "PASS  the notebook's code ran" in out and nb.read_text() != plain,
       "the pushed notebook runs with its model named, also when the bundle's folders arrive as .zip files", out)
    nb.write_text(plain.replace('EXPECT_MODEL = \\"\\"', 'EXPECT_MODEL = \\"another_model\\"'))
    code, out = call("notebook-test", "t2")
    ok(code != 0 and "no attached bundle holds the model another_model" in out, "a notebook never runs with another model's bundle", out)
    shutil.rmtree(zipped)


def probabilities_part(tmp, env, call):
    """A multiclass task scored on probabilities: Kaggle's class columns, the top-k form, and the notebook."""
    print("\nOne probability per class")
    import csv
    os.environ["ARENA_KAGGLE_HOME"] = env["ARENA_KAGGLE_HOME"]
    import kaggle_tool as kt
    from arena import config, selftest, synthetic
    train, test, _ = synthetic.make_multiclass(n_train=1500, n_test=300)
    a = selftest.Arena(tmp, "t3", train, test, [])
    a.ex.use_llm = False
    a.step(1)
    a.accept({"name": "t3", "data": {"id_column": "row_id", "target_column": "label"}, "task": {"type": "multiclass"},
              "metric": {"primary": "neg_log_loss", "also_report": ["map_at_k@2"]},
              "holdout": {"method": "random_stratified"}, "limits": {"train_minutes": 3, "cores": 2}})
    team = a.code("team", config.ROOT / "core" / "templates" / "baseline_xgboost", {"SUBMISSION.md": "predicted_primary: -0.9\n"})
    a.send("scored", 1, "team model", team)
    r = a.send("test_predictions", 1, "test predictions")
    made = sorted((a.comp / "test_predictions").glob("*/predictions.csv"))
    ok("status: **ok**" in r and len(made) == 1, "the core finishes a model scored on probabilities", r[:400])
    if not made:
        return
    with open(made[0], newline="") as fh:
        core = list(csv.reader(fh))
    classes = core[0][1:]
    wanted = ["row_id"] + ["label_" + c for c in reversed(classes)]            # Kaggle's own order and a prefix
    sample = tmp / "t3_sample.csv"
    with open(sample, "w", newline="") as fh:
        csv.writer(fh).writerows([wanted] + [[r[0]] + ["0.25"] * len(classes) for r in reversed(core[1:])])
    call("adopt", "some-proba-comp", "--name", "t3", "--sample-submission", sample)
    out, n, head = kt._build("t3", kt._load("t3"), made[0], 1)
    with open(out, newline="") as fh:
        sent = list(csv.reader(fh))
    first = {r[0]: r for r in core[1:]}[sent[1][0]]
    ok(sent[0] == wanted and n == len(core) - 1 and sent[1][1:] == list(reversed(first[1:])) and sent[1][0] == core[-1][0],
       "class columns are written under Kaggle's names, in Kaggle's column and row order", str(sent[:2]))
    two = tmp / "t3_sample_top.csv"
    with open(two, "w", newline="") as fh:
        csv.writer(fh).writerows([["row_id", "label"]] + [[r[0], "x y"] for r in core[1:]])
    call("adopt", "some-proba-comp", "--name", "t3", "--sample-submission", two)
    try:
        kt._build("t3", kt._load("t3"), made[0], 2)
        refused = ""
    except kt.KaggleError as e:
        refused = str(e)
    ok("--top-k" in refused and "Fix:" in refused, "probabilities for a one-column submission are refused with the fix", refused)
    call("adopt", "some-proba-comp", "--name", "t3", "--sample-submission", two, "--top-k", "2")
    out, n, head = kt._build("t3", kt._load("t3"), made[0], 3)
    with open(out, newline="") as fh:
        sent = list(csv.reader(fh))
    row = core[1]
    best = [c for _, c in sorted(zip([-float(v) for v in row[1:]], range(len(classes))))][:2]
    ok(sent[0] == ["row_id", "label"] and sent[1] == [row[0], " ".join(classes[i] for i in best)],
       "the k most probable classes are written into one cell, best first", str(sent[:2]))
    code, text = call("notebook", "t3", "--output-file", "submission.csv", "--columns", "row_id", "--class-prefix", "label_")
    info = sorted((tmp / "kaggle_home" / "outbox").glob("t3_notebook_*/bundle/bundle.json"))
    cols = json.loads(info[0].read_text())["output_columns"] if info else []
    ok(code == 0 and "PASS  the notebook's code ran" in text and cols == ["row_id"] + ["label_" + c for c in classes],
       "the notebook of a task scored on probabilities writes one column per class", text)
    code, text = call("notebook", "t3", "--output-file", "submission.csv", "--columns", "row_id,label", "--top-k", "3")
    ok(code == 0 and "PASS  the notebook's code ran" in text and "columns ['row_id', 'label']" in text,
       "the notebook can write the k most probable classes instead", text)


def adapter_part(tmp, env, call):
    """Raw files in another shape: the notebook runs the competition's adapter on the raw test file before it predicts."""
    print("\nAdapter inside the notebook")
    from arena import config, selftest
    train_file, test_file, script = selftest.raw_one_hot(tmp / "raw_files", 1500, 300)
    res = subprocess.run([sys.executable, str(ROOT / "core" / "run.py"), "new", "t4", "--train", str(train_file), "--test",
                          str(test_file), "--adapter", str(script)], capture_output=True, text=True, env=dict(os.environ, **env))
    ok(res.returncode == 0, "a competition is created from raw files with an adapter", res.stdout + res.stderr)
    a = selftest.Arena(tmp, "t4", None, None, [])
    a.ex.use_llm = False
    a.step(1)
    a.accept({"name": "t4", "data": {"id_column": "id", "target_column": "label"}, "task": {"type": "multiclass"},
              "metric": {"primary": "accuracy"}, "holdout": {"method": "random_stratified"}, "limits": {"train_minutes": 3, "cores": 2}})
    team = a.code("team", config.ROOT / "core" / "templates" / "baseline_xgboost", {"SUBMISSION.md": "predicted_primary: 0.5\n"})
    a.send("scored", 1, "team model", team)
    r = a.send("test_predictions", 1, "test predictions")
    call("adopt", "some-adapted-comp", "--name", "t4")
    code, out = call("notebook", "t4", "--output-file", "submission.csv", "--columns", "row_id,label")
    made = sorted((tmp / "kaggle_home" / "outbox").glob("t4_notebook_*"))
    info = json.loads((made[0] / "bundle" / "bundle.json").read_text()) if made else {}
    ok("status: **ok**" in r and code == 0 and "PASS  adapter: 300 test rows shaped" in out and "PASS  the notebook's code ran" in out
       and info.get("test_file") == "raw_test_file.csv" and info.get("adapter") is True and (made[0] / "bundle" / "adapter.py").exists(),
       "the notebook shapes the raw test file with the adapter, then predicts and writes the submission", out)


if __name__ == "__main__":
    main()
