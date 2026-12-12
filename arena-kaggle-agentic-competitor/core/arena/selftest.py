"""Self-test: the whole system on a small synthetic competition, in a
temporary folder, including the failures the executor must survive.

It plays the orchestrator's part by dropping job files into the shared
folder, and it replaces Claude Code by a small stand-in script, so the test
needs no model and no network.
"""
import json
import os
import shutil
import stat
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import yaml

FAKE_CLAUDE = r'''#!/usr/bin/env python3
"""Stand-in for the claude command in the self-test."""
import pathlib, re, subprocess, sys
prompt = sys.argv[-1]
here = pathlib.Path.cwd()
if prompt.startswith("Summarize"):
    files = sorted(p.name for p in (here / "out").glob("*") if p.is_file())
    (here / "SUMMARY.md").write_text("Stand-in summary. Output files: " + ", ".join(files) + "\n")
    sys.exit(0)
if "cannot be repaired" in "".join(p.read_text() for p in (here / "code").glob("*.py")):
    (here / "NEEDS_GRANDMASTER.md").write_text("Not a mechanical failure.\n")
    sys.exit(0)
changed = []
for f in (here / "code").glob("*.py"):
    text = f.read_text()
    if "import module_that_does_not_exist" in text:
        f.write_text(text.replace("import module_that_does_not_exist\n", ""))
        changed.append(f.name)
m = re.search(r"^\s+(bash .+)$", prompt, re.M)
if m:
    subprocess.run(m.group(1).split(), check=False)
(here / "FIXES.md").write_text("Removed an import of a module that does not exist: " + ", ".join(changed) + "\n")
'''

EXPERIMENT = '''import argparse, json, pandas as pd
p = argparse.ArgumentParser(); p.add_argument("--train"); p.add_argument("--out"); a = p.parse_args()
df = pd.read_csv(a.train)
json.dump({"rows": int(len(df)), "columns": int(df.shape[1])}, open(a.out, "w"))
print("experiment done", len(df))
'''


class Checks:
    def __init__(self, verbose):
        self.failed, self.n, self.verbose = [], 0, verbose

    def ok(self, cond, what, detail=""):
        self.n += 1
        if cond:
            if self.verbose:
                print(f"  pass  {what}")
        else:
            self.failed.append(what)
            print(f"  FAIL  {what}  {detail}")


def run(verbose=False):
    tmp = Path(tempfile.mkdtemp(prefix="arena_selftest_"))
    saved = {k: os.environ.get(k) for k in ("ARENA_COMPETITIONS", "ARENA_SHARED", "ARENA_CLAUDE", "ARENA_MODELS_DIR",
                                             "ARENA_FAKE_GPU")}
    t_start, c, lines = time.time(), Checks(verbose), []
    try:
        os.environ["ARENA_COMPETITIONS"] = str(tmp / "competitions")
        os.environ["ARENA_SHARED"] = str(tmp / "shared")
        os.environ["ARENA_MODELS_DIR"] = str(tmp / "models")
        fake = tmp / "fake_claude"
        fake.write_text(FAKE_CLAUDE)
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        os.environ["ARENA_CLAUDE"] = str(fake)
        parts = (os.environ.get("ARENA_SELFTEST_PARTS") or "binary,multiclass,text").split(",")   # for the kit's developer
        (tmp / "shared").mkdir()
        for name, part in (("binary", _run), ("multiclass", _run_multiclass), ("multiclass", _run_probabilities),
                           ("multiclass", _run_adapter), ("text", _run_text)):
            if name in parts:
                part(tmp, c, lines)
        took = time.time() - t_start
        if c.failed:
            print(f"\nFAIL  {len(c.failed)} of {c.n} checks failed ({took:.0f}s). Last executor lines:")
            for line in lines[-15:]:
                print("   ", line)
            return 1
        print(f"\nPASS  all {c.n} checks passed ({took:.0f}s)")
        return 0
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmp, ignore_errors=True)


def _run(tmp, c, lines):
    from . import bundle, config, synthetic
    from .executor import Executor
    comp = tmp / "competitions" / "selftest"
    raw = comp / "data" / "raw"
    raw.mkdir(parents=True)
    train, test, _ = synthetic.make(text_target=True)
    train.to_csv(raw / "train.csv", index=False)
    test.to_csv(raw / "test.csv", index=False)
    shared = tmp / "shared" / "selftest"
    ex = Executor(comp, say=lines.append, poll=0)
    templates = config.ROOT / "core" / "templates"

    def step(n=3, executor=None):
        for _ in range(n):
            (executor or ex).run(once=True)

    def report(jid):
        f = shared / "reports" / f"{jid}_report.md"
        return f.read_text() if f.exists() else ""

    def send(job, code=None, stress=None, executor=None, n=3):
        bundle.make_job(shared / "jobs", job, code, stress)
        step(n, executor)
        return report(job["id"])

    def code_dir(name, files, base=None):
        d = tmp / "code" / name
        if d.exists():
            shutil.rmtree(d)
        if base:
            shutil.copytree(base, d)
        else:
            d.mkdir(parents=True)
        for fname, text in files.items():
            (d / fname).write_text(text)
        return d

    print("1. setup")
    step(1)
    c.ok((shared / "reports" / "setup_profile.md").exists(), "profile is published")
    prof = json.loads((shared / "reports" / "setup_profile.json").read_text())["proposed"]
    c.ok(prof["id_column"] == "row_id" and prof["target_column"] == "label" and prof["positive_class"] == "fraud",
         "id, target and positive class are worked out from the files", str(prof))
    spec = {"name": "selftest", "data": {"id_column": "row_id", "target_column": "label", "time_column": "event_time"},
            "task": {"positive_class": "fraud"}, "metric": {"primary": "roc_auc", "also_report": ["pr_auc"]},
            "holdout": {"method": "auto"},
            "limits": {"train_minutes": 2, "cores": 2}, "adversarial_auditor": {"fraudster_jobs": True}}
    (shared / "control" / "competition.yaml").write_text(yaml.safe_dump(spec))
    step(1)
    problems = shared / "reports" / "setup_spec_problems.md"
    c.ok(problems.exists() and "auto" in problems.read_text(), "a spec with an unresolved hold-out method is refused")
    spec["holdout"] = {"method": "random_stratified"}
    spec["data"]["target_column"] = "no_such_column"
    (shared / "control" / "competition.yaml").write_text(yaml.safe_dump(spec))
    step(1)
    c.ok(problems.exists() and "no_such_column" in problems.read_text() and not (comp / "data" / "split" / "dev.csv").exists(),
         "a spec that does not fit the data is refused")
    spec["data"]["target_column"] = "label"
    (shared / "control" / "competition.yaml").write_text(yaml.safe_dump(spec))
    step(1)
    c.ok((shared / "reports" / "setup_done.md").exists() and (shared / "reports" / "sample.zip").exists()
         and not problems.exists(), "a correct spec leads to a split and a sample")
    with zipfile.ZipFile(shared / "reports" / "sample.zip") as z:
        names = set(z.namelist())
    c.ok(names == {"dev_sample.csv", "test_sample.csv", "sample_note.json"}, "the sample holds three files", str(names))
    hold_ids = set(open(comp / "referee_private" / "holdout_full.csv").read().split("\n")[1:][0].split(",")[:1])
    with zipfile.ZipFile(shared / "reports" / "sample.zip") as z:
        c.ok(not any(i and i in z.read("dev_sample.csv").decode() for i in hold_ids), "no hold-out row is in the sample")
    full_prof = json.loads((shared / "reports" / "setup_profile.json").read_text())
    solo = {r["column"] for r in full_prof.get("single_column_auc", [])}
    c.ok({"(row number in the file)", "row_id", "payment_attempts"} <= solo,
         "the profile says what each column alone is worth, id and row number included", str(sorted(solo)))
    done_text = (shared / "reports" / "setup_done.md").read_text()
    c.ok("How much noise to expect" in done_text and "Standard error" in done_text, "the setup report says how much noise to expect")
    with zipfile.ZipFile(shared / "reports" / "sample.zip") as z:
        note = json.loads(z.read("sample_note.json"))
    c.ok("whole development set" in note["warning"] or "represents positives" in note["warning"]
         or "natural share" in note["warning"], "the sample note says truthfully how the sample was cut", note["warning"])

    print("2. round 0: reference and baseline")
    r = send({"id": "j0001", "round": 0, "kind": "reference", "title": "reference model"})
    c.ok("status: **ok**" in r and "roc_auc (public half)" in r, "reference model is scored", r[:300])
    r = send({"id": "j0002", "round": 0, "kind": "baseline", "title": "default XGBoost"})
    c.ok("status: **ok**" in r and "better than the previous best" in r, "baseline is scored and compared", r[:300])

    print("3. experiments")
    good = code_dir("exp_ok", {"probe.py": EXPERIMENT})
    job = {"id": "j0003", "round": 1, "kind": "experiment", "title": "count rows", "steps": [
        {"name": "count", "run": ["python", "probe.py", "--train", "{dev}", "--out", "{out}/count.json"], "timeout_minutes": 1}]}
    r = send(job, good)
    c.ok("status: **ok**" in r and "Stand-in summary" in r and "count.json" in r, "an experiment runs and is summarized", r[:300])
    with zipfile.ZipFile(shared / "reports" / "j0003_outputs.zip") as z:
        c.ok("count.json" in z.namelist() and json.loads(z.read("count.json"))["rows"] > 1000, "its outputs come back")
    broken = code_dir("exp_broken", {"probe.py": "import module_that_does_not_exist\n" + EXPERIMENT})
    job = {**job, "id": "j0004", "title": "broken import"}
    r = send(job, broken)
    c.ok("status: **ok**" in r and "-import module_that_does_not_exist" in r and "FIXES.md" in r,
         "a mechanical failure is repaired and the change is shown as a diff", r[:400])
    hard = code_dir("exp_hard", {"probe.py": "# cannot be repaired\nraise ValueError('modelling problem')\n"})
    r = send({**job, "id": "j0005", "title": "not mechanical"}, hard)
    c.ok("status: **failed**" in r and "NEEDS_GRANDMASTER.md" in r and "modelling problem" in r,
         "a failure that is not mechanical is reported, not patched", r[:400])
    slow = code_dir("exp_slow", {"probe.py": "import time\ntime.sleep(60)\n"})
    t0 = time.time()
    r = send({"id": "j0006", "round": 1, "kind": "experiment", "title": "too slow", "summarize": False, "steps": [
        {"name": "sleep", "run": ["python", "probe.py"], "timeout_minutes": 0.05}]}, slow)
    c.ok("time limit" in r and time.time() - t0 < 30, "a step that runs too long is stopped", r[:300])
    no_model = Executor(comp, use_llm=False, say=lines.append, poll=0)
    r = send({**job, "id": "j0007", "title": "broken, no model"}, broken, executor=no_model)
    c.ok("status: **failed**" in r and "switched off" in r and "ModuleNotFoundError" in r,
         "without the model a failure is still reported with its log", r[:400])

    print("4. job files that are wrong")
    r = send({"id": "j9999", "round": 1, "kind": "experiment", "title": "wrong id", "steps": job["steps"]}, good, n=1)
    wrong = shared / "jobs" / "j9999_job.zip"
    wrong.rename(shared / "jobs" / "j0008_job.zip")
    step()
    c.ok("status: **invalid**" in report("j0008") and "file name says" in report("j0008"), "a job whose id does not match is refused")
    spy = code_dir("exp_spy", {"probe.py": "open('../../referee_private/holdout_full.csv')\n"})
    r = send({**job, "id": "j0009", "title": "reads the referee's files"}, spy)
    c.ok("status: **invalid**" in r and "referee_private" in r, "code that reaches for the referee's files is refused")
    net = code_dir("exp_net", {"probe.py": "import subprocess\n"})
    r = send({**job, "id": "j0010", "title": "starts programs"}, net)
    c.ok("status: **invalid**" in r and "subprocess" in r, "code that starts programs is refused")
    whole = bundle.make_job(tmp / "staging", {**job, "id": "j0011", "title": "arrives in two parts"}, good)
    data = whole.read_bytes()
    part = shared / "jobs" / whole.name
    part.write_bytes(data[: len(data) // 2])
    step()
    c.ok(report("j0011") == "", "a half-arrived job file is left alone")
    part.write_bytes(data)
    step()
    c.ok("status: **ok**" in report("j0011"), "and runs once it is complete")

    print("5. scored models")
    team = code_dir("team1", {"SUBMISSION.md": "# Team\n\npredicted_primary: 0.85\n"}, base=templates / "baseline_xgboost")
    r = send({"id": "j0012", "round": 1, "kind": "contract", "title": "contract check"}, team)
    c.ok("Contract check passed" in r and "public half" not in r, "a contract check shows no score", r[:300])
    r = send({"id": "j0013", "round": 1, "kind": "scored", "title": "first scored model"}, team)
    c.ok("status: **ok**" in r and "predicted: 0.85" in r, "a team model is scored", r[:300])
    c.ok("largest\nchange" in r.replace(" change", "\nchange") and "0 of" in r and "reads the id" not in r,
         "a model that ignores id and row order passes the shuffle check", r[:600])
    c.ok("bands of `event_time`" in r, "the score report shows the metric inside bands of the time column", r[-600:])
    c.ok(str(tmp) not in r, "reports carry no local folder names")
    r = send({"id": "j0014", "round": 1, "kind": "scored", "title": "second in the same round"}, team)
    c.ok("status: **refused**" in r and "already has" in r, "a second scored model in the same round is refused", r[:300])
    nopred = code_dir("team2", {"SUBMISSION.md": "# Team\n"}, base=templates / "baseline_xgboost")
    r = send({"id": "j0015", "round": 2, "kind": "scored", "title": "no predicted score"}, nopred)
    c.ok("status: **rejected**" in r and "predicted_primary" in r, "a model without a predicted score is rejected", r[:300])
    stack = code_dir("team3", {"SUBMISSION.md": "predicted_primary: 0.9\n", "extra.py": "from sklearn.ensemble import RandomForestClassifier\n"},
                     base=templates / "baseline_xgboost")
    r = send({"id": "j0016", "round": 2, "kind": "scored", "title": "second model family"}, stack)
    c.ok("status: **rejected**" in r and "sklearn.ensemble" in r, "a second model family is rejected", r[:300])
    crash = code_dir("team4", {"SUBMISSION.md": "predicted_primary: 0.9\n"}, base=templates / "baseline_xgboost")
    (crash / "train.py").write_text("import module_that_does_not_exist\n" + (crash / "train.py").read_text())
    r = send({"id": "j0017", "round": 2, "kind": "scored", "title": "crashes, repaired"}, crash)
    c.ok("status: **ok**" in r and "-import module_that_does_not_exist" in r, "a crashing scored model is repaired and then scored", r[:400])
    runs_before = len(list((comp / "runs").glob("r02_team_*")))
    st = json.loads((comp / "executor_state.json").read_text())
    st["jobs"]["j0017"] = {"status": "running"}
    (comp / "executor_state.json").write_text(json.dumps(st))
    (shared / "reports" / "j0017_report.md").unlink()
    again = Executor(comp, say=lines.append, poll=0)
    step(3, again)
    c.ok("already been scored" in report("j0017") and len(list((comp / "runs").glob("r02_team_*"))) == runs_before,
         "after a restart a scored job is reported, not scored twice")

    order = code_dir("side1", {"SUBMISSION.md": "side run\n"}, base=templates / "baseline_xgboost")
    (order / "predict.py").write_text((order / "predict.py").read_text().replace(
        "common.write(", "import numpy as np\nproba[:, 1] = np.clip(proba[:, 1] + 0.2 * np.arange(len(proba)) / len(proba), 0, 1)\n"
        "common.write("))
    assert "np.clip(proba" in (order / "predict.py").read_text(), "the baseline template's predict.py changed"
    r = send({"id": "j0021", "round": 2, "kind": "side_run", "title": "reads the row order"}, order)
    c.ok("status: **ok**" in r and "SIDE RUN" in r and "reads the id or the row order" in r,
         "a side run is scored, labeled, and its use of the row order is reported", r[:700])
    board = (comp / "leaderboard" / "leaderboard.md").read_text()
    c.ok("## Side runs" in board and board.index("## Side runs") < board.index("r02_side_run"),
         "a side run is shown apart on the leaderboard", board[-400:])
    after = code_dir("team5", {"SUBMISSION.md": "predicted_primary: 0.85\n"}, base=templates / "baseline_xgboost")
    r = send({"id": "j0022", "round": 3, "kind": "scored", "title": "scored after a side run"}, after)
    c.ok("status: **ok**" in r and "previous best (r0" in r and "previous best (r02_side_run" not in r,
         "a side run never becomes the model to beat", r[:500])
    big = code_dir("exp_big", {"probe.py": (
        "import argparse, os\np = argparse.ArgumentParser(); p.add_argument('--out'); a = p.parse_args()\n"
        "os.makedirs(a.out + '/_tmp', exist_ok=True)\nopen(a.out + '/_tmp/copy.csv', 'w').write('x\\n1\\n')\n"
        "open(a.out + '/big.csv', 'w').write('x\\n' + '1234567890\\n' * 60000)\nopen(a.out + '/small.csv', 'w').write('x\\n1\\n')\n")})
    r = send({"id": "j0023", "round": 3, "kind": "experiment", "title": "writes large files", "summarize": False, "steps": [
        {"name": "write", "run": ["python", "probe.py", "--out", "{out}"], "timeout_minutes": 1}]}, big)
    with zipfile.ZipFile(shared / "reports" / "j0023_outputs.zip") as z:
        packed = set(z.namelist())
    c.ok("small.csv" in packed and "big.csv" not in packed and "_tmp/copy.csv" not in packed and "left on the executor" in r,
         "large CSV files and temporary folders stay on the executor", str(packed))

    print("6. stress tests, final stage")
    sdir = tmp / "stress_specs"
    sdir.mkdir()
    (sdir / "few_attempts.yaml").write_text(yaml.safe_dump({
        "name": "few_attempts", "kind": "perturb", "why": "a fraudster limits payment attempts",
        "where": {"label": "fraud"}, "set": {"payment_attempts": {"max": 2}}}))
    r = send({"id": "j0018", "round": 2, "kind": "stress", "title": "first stress test"}, None, sdir)
    c.ok("status: **ok**" in r and "few_attempts" in r and "recall on the changed" in r, "a stress test runs", r[:500])
    (sdir / "legit_night.yaml").write_text(yaml.safe_dump({
        "name": "legit_night", "kind": "perturb", "why": "cost side: legitimate rows at night",
        "where": {"label": {"ne": "fraud"}}, "set": {"is_night": {"value": 1}}}))
    (sdir / "no_pos.yaml").write_text(yaml.safe_dump({
        "name": "no_pos", "kind": "train_exclude", "why": "a device never seen in training", "where": {"device_type": "pos"}}))
    (sdir / "big_amounts.yaml").write_text(yaml.safe_dump({
        "name": "big_amounts", "kind": "slice", "why": "two operators on one column", "where": {"amount": {"gte": 20, "lt": 200}}}))
    r = send({"id": "j0024", "round": 3, "kind": "stress", "title": "more stress tests"}, None, sdir)
    c.ok("status: **ok**" in r and "Rank after" in r and "Rows tied at the threshold score" in r
         and "false-positive rate on the changed negative rows" in r and "recall_unseen_at_outside_threshold" in r
         and "positives_auc_against_negatives_after" in r,
         "stress reports carry the tie rule, rank measures and the cost on negative rows", r[:900])
    import pandas as pd
    from . import stress as stress_mod
    probe = pd.DataFrame({"id": ["5", "50", "500", "x"], "v": [1, 2, 3, 4]})
    c.ok(list(stress_mod._mask(probe, {"id": {"gte": 40, "lt": 600}})) == [False, True, True, False],
         "a number range works on an id that is read as text")
    r = send({"id": "j0025", "round": 2, "kind": "test_predictions", "title": "test predictions of the best model"})
    tp = [d for d in (comp / "test_predictions").glob("*") if (d / "predictions.csv").exists() and (d / "READY").exists()]
    c.ok("status: **ok**" in r and len(tp) == 1 and "Private half" not in r and "No hold-out score was computed" in r
         and not (comp / "final").exists(),
         "test predictions of a scored model are made during the run without revealing anything", r[:400])
    r = send({"id": "j0019", "round": 2, "kind": "final", "title": "final"})
    best = [d for d in (comp / "final").glob("*") if (d / "predictions.csv").exists()]
    c.ok("status: **ok**" in r and "Private half" in r and len(best) == 1, "the final stage writes predictions and reveals the private half", r[:300])
    c.ok("whole hold-out" in r and "on the whole hold-out (" in r, "the reveal also gives the score on the whole hold-out", r[-700:])
    c.ok("Paired comparisons (final stage)" in r and "beats the column model" in r,
         "the reveal compares every model with every other on the private half and the whole hold-out", r[-900:])
    if best:
        head = (best[0] / "predictions.csv").read_text().split("\n")[0]
        rows = sum(1 for _ in open(best[0] / "predictions.csv")) - 1
        c.ok(head == "row_id,label" and rows == len(test), "predictions have the exact header and one row per test row", f"{head} {rows}")
        c.ok((best[0] / "test_scored.csv").exists(), "the scored test file is written too")

    print("7. controls, spec changes, record")
    (shared / "control" / "command.txt").write_text("pause\n")
    bundle.make_job(shared / "jobs", {**job, "id": "j0020", "title": "while paused"}, good)
    step()
    c.ok(report("j0020") == "", "nothing runs while paused")
    (shared / "control" / "command.txt").write_text("resume\n")
    step()
    c.ok("status: **ok**" in report("j0020"), "work continues after resume")
    spec["metric"]["also_report"] = ["pr_auc", "recall_at_fpr@0.01"]
    (shared / "control" / "competition.yaml").write_text(yaml.safe_dump(spec))
    step(1)
    c.ok("recall_at_fpr@0.01" in (comp / "competition.yaml").read_text(), "a change of reported metrics is accepted")
    spec["holdout"]["fraction"] = 0.5
    (shared / "control" / "competition.yaml").write_text(yaml.safe_dump(spec))
    step(1)
    c.ok((shared / "reports" / "setup_spec_change_ignored.md").exists()
         and "0.5" not in (comp / "competition.yaml").read_text(), "a change that would move the split is ignored")
    hb = json.loads((shared / "control" / "executor_heartbeat.json").read_text())
    c.ok("j0019" in hb["jobs_done"], "the heartbeat lists finished jobs")
    if shutil.which("git"):
        import subprocess
        log = subprocess.run(["git", "log", "--oneline"], cwd=comp / "record", capture_output=True, text=True).stdout
        tracked = subprocess.run(["git", "ls-files"], cwd=comp / "record", capture_output=True, text=True).stdout
        c.ok(len(log.splitlines()) >= 10 and ".csv" not in tracked and "j0013_report.md" in tracked,
             "the run record has one commit per job and no data files", log[:200])
    (shared / "control" / "command.txt").write_text("stop\n")
    c.ok(ex.run(once=False) == 0, "stop ends the executor")

    print("8. orchestrator helper")
    import subprocess
    orch = [sys.executable, str(config.ROOT / "orchestrator" / "orch.py")]
    # The work folder is reached through a link on purpose: on macOS every temporary folder is (/var is a
    # link to /private/var), and a helper that mixes the two forms of a path fails there.
    (tmp / "orch_real").mkdir()
    work = tmp / "orch_work"
    try:
        work.symlink_to(tmp / "orch_real", target_is_directory=True)
    except OSError:
        work = tmp / "orch_real"

    def call(*args):
        res = subprocess.run(orch + [str(a) for a in args], capture_output=True, text=True)
        return res.returncode, res.stdout + res.stderr

    code, out = call("init", work, "selftest", "--unattended", "--test-predictions-each-round",
                     "--outside-scores", "kaggle/kaggle_submissions.md")
    st_now = json.loads((work / "state.json").read_text()) if (work / "state.json").exists() else {}
    c.ok(code == 0 and (work / "audit" / "inbox").is_dir() and st_now.get("options", {}).get("unattended") is True
         and (work / "record" / "decisions.md").exists(), "the work folder is created with the options of the run", out)
    code, out = call("decide", work, "hold-out by whole days | blocks", "the positive rate falls at the end")
    c.ok(code == 0 and "hold-out by whole days / blocks" in (work / "record" / "decisions.md").read_text(),
         "a decision made for the operator is recorded", out)
    spec_file = comp / "competition.yaml"
    code, out = call("make-brief", work, "--spec", spec_file, "--profile", shared / "reports" / "setup_profile.json")
    brief = (work / "team" / "BRIEF.md").read_text() if (work / "team" / "BRIEF.md").exists() else ""
    c.ok(code == 0 and "row by row" in brief and "Binding notices" in brief, "the brief is written and states the allowed inputs", out)
    made = {}
    for role, extra in (("grandmaster", ["--round", 1, "--turn", 1, "--left", 3]), ("auditor", ["--round", 0]),
                        ("auditor", ["--round", 2, "--left", 2]), ("writer", []), ("reviewer", [])):
        code, out = call("make-prompt", work, role, "--spec", spec_file, *extra)
        made[(role, tuple(extra))] = code == 0 and Path(out.strip().splitlines()[-1]).exists()
    c.ok(all(made.values()), "every role prompt is filled without a leftover placeholder", str(made))
    msg = work / "message.txt"
    msg.write_text("  Summary line.\n  ==== FILE: audit/r01/FINDINGS.md ====\n  # Findings\n  1. note: nothing.\n"
                   "  ==== END FILE ====\n  ==== FILE: record/REPORT.md ====\n  # Report\n  text\n  ==== END FILE ====\n")
    code, out = call("file-text", work, msg, "--also-findings", 1)
    c.ok(code == 0 and (work / "audit" / "r01" / "FINDINGS.md").read_text().startswith("# Findings")
         and (work / "record" / "r01_auditor_findings.md").exists() and (work / "audit" / "findings" / "r01_findings.md").exists()
         and (work / "record" / "REPORT.md").read_text() == "# Report\ntext\n",
         "documents returned as text are split into files, findings filed for the record and for the auditor", out)
    for prompt_name, needle in (("auditor_r02.md", "audit/r02/findings_text.txt"), ("writer.md", "record/final/report_text.txt"),
                                ("reviewer.md", "record/final/review_text.txt")):
        text = (work / "record" / "prompts" / prompt_name).read_text()
        c.ok(needle in text and "plain text file" in text, f"the prompt {prompt_name} asks for its document as a plain text file")
    c.ok("Returning documents" not in (work / "record" / "prompts" / "grandmaster_r01_t1.md").read_text(),
         "the grandmaster's prompt carries no document section")
    (work / "audit" / "r02").mkdir(parents=True, exist_ok=True)
    (work / "audit" / "r02" / "findings_text.txt").write_text("# Findings r2\n1. note.\n")
    (work / "record" / "final" / "report_text.txt").write_text("# Report v2\n")
    (work / "record" / "final" / "review_text.txt").write_text("# Review\n")
    code, out = call("file-docs", work)
    c.ok(code == 0 and (work / "audit" / "r02" / "FINDINGS.md").read_text().startswith("# Findings r2")
         and (work / "audit" / "findings" / "r02_findings.md").exists() and (work / "record" / "r02_auditor_findings.md").exists()
         and (work / "record" / "REPORT.md").read_text() == "# Report v2\n"
         and (work / "record" / "final" / "REPORT_v1.md").read_text() == "# Report\ntext\n"
         and (work / "record" / "REVIEW.md").exists() and not (work / "record" / "final" / "report_text.txt").exists(),
         "documents written as plain text files are filed under their final names, earlier versions kept", out)
    exp = work / "exp_code"
    exp.mkdir()
    (exp / "probe.py").write_text("print(1)\n")
    (exp / "steps.yaml").write_text("- name: probe\n  run: [python, probe.py]\n  timeout_minutes: 1\n")
    code, out = call("make-job", work, "--kind", "experiment", "--round", 1, "--title", "steps from the folder", "--code", exp)
    c.ok(code == 0 and '"job": "j0001"' in out, "an experiment job takes steps.yaml from its code folder", out)
    msg.write_text("==== FILE: ../outside.md ====\nx\n==== END FILE ====\n")
    code, out = call("file-text", work, msg)
    c.ok(code != 0 and not (tmp / "outside.md").exists(), "a path outside the work folder is refused", out)
    code, out = call("file-report", work, shared / "reports" / "j0024_report.md", "--outputs",
                     shared / "reports" / "j0024_outputs.zip", "--name", "j0024_report.md", "--to", "audit")
    c.ok(code == 0 and (work / "audit" / "inbox" / "j0024_report.md").exists()
         and (work / "audit" / "inbox" / "j0024_outputs" / "stress_public.json").exists()
         and not (work / "inbox" / "j0024_report.md").exists(), "an audit report goes to the auditor's inbox only", out)
    code, out = call("final-choice", work, "--submission", "r01_team_x", "--by", "rule", "--reason", "highest public score")
    code2, out2 = call("final-choice", work, "--submission", "r02_team_y", "--by", "operator", "--reason", "changed my mind")
    c.ok(code == 0 and code2 != 0 and "r01_team_x" in (work / "record" / "final_choice.md").read_text(),
         "the choice of the final model is recorded once and cannot be overwritten", out + out2)



class Arena:
    """One competition with its executor, driven the way the orchestrator drives it."""

    def __init__(self, tmp, name, train, test, lines):
        from .executor import Executor
        self.tmp, self.name = tmp, name
        self.comp = tmp / "competitions" / name
        if train is not None:                                 # None: the competition was created by 'arena.sh new'
            raw = self.comp / "data" / "raw"
            raw.mkdir(parents=True)
            train.to_csv(raw / "train.csv", index=False)
            test.to_csv(raw / "test.csv", index=False)
        self.shared = tmp / "shared" / name
        self.ex = Executor(self.comp, say=lines.append, poll=0)
        self.n = 0

    def step(self, n=3):
        for _ in range(n):
            self.ex.run(once=True)

    def read(self, name):
        f = self.shared / "reports" / name
        return f.read_text() if f.exists() else ""

    def accept(self, spec):
        (self.shared / "control" / "competition.yaml").write_text(yaml.safe_dump(spec))
        self.step(1)

    def send(self, kind, rnd, title, code=None, stress=None, **more):
        from . import bundle
        self.n += 1
        job = {"id": f"j{self.n:04d}", "round": rnd, "kind": kind, "title": title, **more}
        bundle.make_job(self.shared / "jobs", job, code, stress)
        self.step()
        return self.read(f"{job['id']}_report.md")

    def code(self, name, base, files=None, edits=()):
        d = self.tmp / "code" / self.name / name
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(base, d)
        for fname, text in (files or {}).items():
            (d / fname).write_text(text)
        for fname, old, new in edits:
            text = (d / fname).read_text()
            assert old in text, f"{fname} of {base.name} no longer contains: {old}"
            (d / fname).write_text(text.replace(old, new))
        return d


def _run_multiclass(tmp, c, lines):
    """A tabular task with four classes, one of them called 'NA'."""
    from . import config, synthetic
    print("9. multiclass task")
    train, test, _ = synthetic.make_multiclass()
    a = Arena(tmp, "selftest_mc", train, test, lines)
    templates = config.ROOT / "core" / "templates"
    a.step(1)
    prof = json.loads(a.read("setup_profile.json") or "{}").get("proposed", {})
    c.ok(prof.get("target_column") == "label" and prof.get("task_type") == "multiclass",
         "a multiclass target is worked out from the files", str(prof))
    spec = {"name": "selftest_mc", "data": {"id_column": "row_id", "target_column": "label"},
            "task": {"type": "multiclass"}, "metric": {"primary": "pr_auc"},
            "holdout": {"method": "random_stratified"}, "limits": {"train_minutes": 3, "cores": 2}}
    a.accept(spec)
    c.ok("binary metric" in a.read("setup_spec_problems.md"), "a binary metric for a multiclass task is refused",
         a.read("setup_spec_problems.md")[:300])
    spec["metric"] = {"primary": "balanced_accuracy", "also_report": ["macro_f1"]}
    spec["adversarial_auditor"] = {"fraudster_jobs": True}
    a.accept(spec)
    info = json.loads((a.comp / "data" / "split" / "split_info.json").read_text()) if (a.comp / "data" / "split" / "split_info.json").exists() else {}
    c.ok(info.get("classes") == sorted(synthetic.CLASSES) and "NA" in info.get("classes", []),
         "the split keeps every class name as text, also a class called NA", str(info.get("classes")))
    done = a.read("setup_done.md")
    c.ok("rows per class" in done and "This executor" in done and "libraries:" in done,
         "the setup report gives the noise for a multiclass task and the executor's libraries", done[-600:])
    r = a.send("reference", 0, "reference")
    c.ok("status: **ok**" in r and "balanced_accuracy (public half)" in r and "| NA |" in r and "macro_f1" in r,
         "the reference model is scored with a table by class", r[:500])
    r = a.send("baseline", 0, "baseline")
    c.ok("status: **ok**" in r and "better than the previous best" in r and "Most frequent mistakes" in r,
         "the baseline is scored and compared", r[:500])
    c.ok("- libraries: python" in r and "xgboost" in r, "every report records the library versions", r[:400])
    team = a.code("team", templates / "baseline_xgboost", {"SUBMISSION.md": "predicted_primary: 0.5\n"})
    r = a.send("scored", 1, "team model", team)
    c.ok("status: **ok**" in r and "0 of" in r and "trained and run twice" in r, "a team model is scored; two runs agree", r[:600])
    bad = a.code("bad", templates / "baseline_xgboost", {"SUBMISSION.md": "predicted_primary: 0.5\n"},
                 edits=[("predict.py", 'saved.get("names"))', '["no-such-class"] * 4)')])
    r = a.send("scored", 2, "unknown class", bad)
    c.ok("status: **rejected**" in r and "do not exist in the training file" in r, "a predicted class that does not exist is rejected", r[:400])
    sd = tmp / "mc_stress"; sd.mkdir()
    (sd / "slice.yaml").write_text(yaml.safe_dump({"name":"class_slice", "kind":"slice", "why":"class support", "where":{"label":"NA"}}))
    r = a.send("stress", 2, "stress", stress=sd)
    c.ok("status: **ok**" in r and "class_slice" in r and "balanced_accuracy" in r, "a multiclass stress job is executed", r[:500])
    r = a.send("final", 9, "final")
    out = list((a.comp / "final").glob("*/predictions.csv"))
    c.ok("status: **ok**" in r and "rows_per_predicted_class" in r and "recall by class" in r and len(out) == 1,
         "the final job trains on all rows, predicts classes and reveals the private half", r[:500])
    if out:
        import pandas as pd
        pred = pd.read_csv(out[0], dtype=str, keep_default_na=False)
        c.ok(list(pred.columns) == ["row_id", "label"] and len(pred) == len(test) and set(pred["label"]) <= set(synthetic.CLASSES)
             and "NA" in set(pred["label"]), "the final predictions file holds one class name per test row", str(pred.head(3)))


def _run_probabilities(tmp, c, lines):
    """The same multiclass task, scored on one probability per class (log loss)."""
    from . import config, synthetic
    import pandas as pd
    print("9b. multiclass task scored on probabilities")
    train, test, _ = synthetic.make_multiclass()
    a = Arena(tmp, "selftest_proba", train, test, lines)
    templates = config.ROOT / "core" / "templates"
    a.step(1)
    spec = {"name": "selftest_proba", "data": {"id_column": "row_id", "target_column": "label"},
            "task": {"type": "multiclass"}, "metric": {"primary": "neg_log_loss", "also_report": ["map_at_k@3"]},
            "submission": {"value": "label"}, "holdout": {"method": "random_stratified"}, "limits": {"train_minutes": 3, "cores": 2}}
    a.accept(spec)
    c.ok("needs one probability per class" in a.read("setup_spec_problems.md"),
         "log loss with one predicted class per row is refused in the spec", a.read("setup_spec_problems.md")[:300])
    del spec["submission"]
    a.accept(spec)
    cfg = config.load(a.comp) if (a.comp / "competition.yaml").exists() else {}
    c.ok(cfg.get("probabilities") is True, "a metric that needs probabilities switches the predictions to one column per class")
    import subprocess
    work = tmp / "orch_proba"
    orch = [sys.executable, str(config.ROOT / "orchestrator" / "orch.py")]
    subprocess.run(orch + ["init", str(work), "selftest_proba"], capture_output=True)
    res = subprocess.run(orch + ["make-brief", str(work), "--spec", str(a.comp / "competition.yaml"), "--profile",
                                 str(a.shared / "reports" / "setup_profile.json")], capture_output=True, text=True)
    brief = (work / "team" / "BRIEF.md").read_text() if (work / "team" / "BRIEF.md").exists() else ""
    c.ok(res.returncode == 0 and "one probability per class" in brief and "one column per class" in brief
         and "ARENA_VALUE=probabilities" in brief, "the brief tells the grandmaster the probabilities file", res.stdout + res.stderr)
    r = a.send("reference", 0, "reference")
    c.ok("status: **ok**" in r and "neg_log_loss (public half)" in r and "map_at_k@3" in r and "accuracy" in r and "| NA |" in r,
         "a model is scored on log loss, with MAP@3, accuracy and the table by class beside it", r[:600])
    r = a.send("baseline", 0, "baseline")
    c.ok("status: **ok**" in r and "better than the previous best" in r and "0 of" in r, "two models are compared on log loss; two runs agree", r[:600])
    team = a.code("team", templates / "baseline_xgboost", {"SUBMISSION.md": "predicted_primary: -0.9\n"})
    r = a.send("scored", 1, "team model", team)
    c.ok("status: **ok**" in r, "a team model is scored on probabilities", r[:400])
    unsummed = a.code("unsummed", templates / "baseline_xgboost", {"SUBMISSION.md": "predicted_primary: -0.9\n"},
                      edits=[("predict.py", "common.write(a.output, df[common.ID], proba,", "common.write(a.output, df[common.ID], proba * 0.5,")])
    r = a.send("scored", 2, "rows that do not add up to 1", unsummed)
    c.ok("status: **rejected**" in r and "add up to 1" in r, "probabilities that do not add up to 1 are rejected", r[:300])
    short = a.code("short", templates / "baseline_xgboost", {"SUBMISSION.md": "predicted_primary: -0.9\n"},
                   edits=[("common.py", "out = pd.DataFrame(proba, columns=list(names))",
                           "out = pd.DataFrame(proba, columns=list(names)).iloc[:, :-1]")])
    r = a.send("scored", 3, "a class column is missing", short)
    c.ok("status: **rejected**" in r and "one column per class" in r and "Missing" in r, "a missing class column is rejected", r[:300])
    r = a.send("final", 9, "final")
    out = list((a.comp / "final").glob("*/predictions.csv"))
    ok = "status: **ok**" in r and len(out) == 1
    if ok:
        pred = pd.read_csv(out[0], dtype={"row_id": str})
        scored = pd.read_csv(out[0].parent / "test_scored.csv", nrows=3)
        ok = (list(pred.columns) == ["row_id"] + sorted(synthetic.CLASSES) and len(pred) == len(test)
              and abs(pred[sorted(synthetic.CLASSES)].sum(axis=1) - 1).max() < 1e-9 and "label=NA" in scored.columns)
    c.ok(ok, "the final predictions file holds one probability per class for every test row", r[:400])


ADAPTER = """import pandas as pd


def adapt(df):
    cols = [c for c in df.columns if c.startswith("won_")]
    if cols:
        df["label"] = df[cols].idxmax(axis=1).str[4:]
        df = df.drop(columns=cols)
    return df.rename(columns={"row_id": "id"})
"""


def raw_one_hot(folder, n_train=1500, n_test=300):
    """A competition whose raw files are not in the kit's shape: one 0/1 column per class and another id name.
    Returns (train file, test file, adapter script)."""
    from . import synthetic
    train, test, _ = synthetic.make_multiclass(n_train, n_test)
    for cls in synthetic.CLASSES:
        train[f"won_{cls}"] = (train["label"] == cls).astype(int)
    folder.mkdir(parents=True, exist_ok=True)
    train.drop(columns=["label"]).to_csv(folder / "raw_train_file.csv", index=False)
    test.to_csv(folder / "raw_test_file.csv", index=False)
    (folder / "adapter.py").write_text(ADAPTER)
    return folder / "raw_train_file.csv", folder / "raw_test_file.csv", folder / "adapter.py"


def _run_adapter(tmp, c, lines):
    """Raw files in another shape, turned into the kit's shape by the competition's own adapter script."""
    from . import config, synthetic
    import subprocess
    print("9c. adapter script")
    train_file, test_file, script = raw_one_hot(tmp / "raw_files")
    run_py = [sys.executable, str(config.ROOT / "core" / "run.py")]

    def new(name, *more):
        res = subprocess.run(run_py + ["new", name, "--train", str(train_file), "--test", str(test_file)] + [str(m) for m in more],
                             capture_output=True, text=True)
        return res.returncode, res.stdout + res.stderr

    bad = tmp / "raw_files" / "bad_adapter.py"
    bad.write_text("def adapt(df):\n    return df.sort_values(df.columns[1])\n")
    code, out = new("selftest_bad", "--adapter", bad)
    c.ok(code != 0 and "What failed" in out and "Fix:" in out and "depend on that row only" in out
         and not (tmp / "competitions" / "selftest_bad" / "data" / "raw" / "train.csv").exists(),
         "an adapter that reorders rows is refused with what failed and how to fix it", out)
    other = tmp / "raw_files" / "train.tsv"
    other.write_text("a\tb\n1\t2\n")
    res = subprocess.run(run_py + ["new", "selftest_tsv", "--train", str(other), "--test", str(test_file)], capture_output=True, text=True)
    c.ok(res.returncode != 0 and "--adapter" in res.stdout + res.stderr, "a file that is not a .csv asks for an adapter", res.stdout + res.stderr)
    code, out = new("selftest_adapted", "--adapter", script)
    comp = tmp / "competitions" / "selftest_adapted"
    c.ok(code == 0 and "Columns added: ['id', 'label']" in out and (comp / "data" / "original" / "raw_test_file.csv").is_symlink()
         and (comp / "adapter.py").exists(), "a competition is created from raw files and its adapter", out)
    a = Arena(tmp, "selftest_adapted", None, None, lines)
    a.step(1)
    prof = json.loads(a.read("setup_profile.json") or "{}").get("proposed", {})
    c.ok(prof.get("target_column") == "label" and prof.get("id_column") == "id" and "## Adapter" in a.read("setup_profile.md")
         and "def adapt(df)" in a.read("setup_profile.md"),
         "the profile describes the adapted files and shows the adapter for the auditor", str(prof))
    a.accept({"name": "selftest_adapted", "data": {"id_column": "id", "target_column": "label"}, "task": {"type": "multiclass"},
              "metric": {"primary": "roc_auc"}, "holdout": {"method": "random_stratified"}, "limits": {"train_minutes": 3, "cores": 2}})
    r = a.send("reference", 0, "reference")
    c.ok("status: **ok**" in r and "roc_auc (public half)" in r and "neg_log_loss" in r,
         "a multiclass model is scored on ROC AUC (each class against the rest)", r[:500])
    code, out = new("selftest_adapted")
    c.ok(code != 0 and "already been split" in out, "the files of a competition that has been split cannot be changed", out)


def _run_text(tmp, c, lines):
    """A text task: rungs, groups, a test file of three rows; the GPU rungs with tiny models when PyTorch is installed."""
    from . import config, doctor, machine, synthetic
    print("10. text task")
    train, test, _ = synthetic.make_text()
    a = Arena(tmp, "selftest_text", train, test, lines)
    templates = config.ROOT / "core" / "templates"
    a.step(1)
    prof = json.loads(a.read("setup_profile.json") or "{}")
    c.ok(prof.get("proposed", {}).get("target_column") == "model" and prof.get("proposed", {}).get("id_column") == "id"
         and [d["column"] for d in prof.get("text_candidates", [])] == ["text"]
         and any(g["column"] == "prompt_id" and g.get("train_only") for g in prof.get("group_candidates", [])),
         "the profile finds the text column, the train-only group column, the id and the target of a 3-row test file",
         str(prof.get("proposed")) + str(prof.get("notes")))
    spec = {"name": "selftest_text",
            "data": {"id_column": "id", "target_column": "model", "train_only_columns": ["prompt_id"], "group_column": "prompt_id"},
            "task": {"type": "multiclass"}, "metric": {"primary": "balanced_accuracy", "also_report": ["accuracy"]},
            "holdout": {"method": "group", "fraction": 0.25}, "checks": {"rerun": "report"},
            "limits": {"train_minutes": 3, "cores": 2},
            "text": {"column": "text", "rungs": {"encoder": {"from_round": 2, "models": ["tiny-encoder"], "train_minutes": 5},
                                                 "small_llm": {"from_round": 3, "models": ["tiny-llm"], "train_minutes": 5},
                                                 "big": {}}}}
    a.accept(spec)
    c.ok("unknown rungs" in a.read("setup_spec_problems.md"), "an unknown rung in the spec is refused", a.read("setup_spec_problems.md")[:300])
    del spec["text"]["rungs"]["big"]
    spec["adversarial_auditor"] = {"fraudster_jobs": True}
    a.accept(spec)
    import pandas as pd
    P = config.paths(a.comp)
    ok = P["dev"].exists() and P["dev_small"].exists() and P["holdout_small"].exists()
    if ok:
        dev, full = pd.read_csv(P["dev"]), pd.read_csv(P["holdout_full"])
        halves = full.groupby("prompt_id")["_half"].nunique()
        ok = (not set(dev["prompt_id"]) & set(full["prompt_id"]) and halves.max() == 1 and full["_half"].nunique() == 2
              and "prompt_id" not in pd.read_csv(P["holdout_features"]).columns)
    c.ok(ok, "whole groups are held out, each half holds whole groups, and the group column is hidden with the labels")
    done = a.read("setup_done.md")
    c.ok("`encoder`: round 2" in done and "NOT in the models folder" in done and "draw whole groups" in done,
         "the setup report lists the rungs and says which approved models are missing on this executor", done[-900:])
    r = a.send("reference", 0, "reference")
    c.ok("status: **ok**" in r and "rung: counts" in r and "groups" in r, "round 0 uses the word-count templates on a text task", r[:500])
    r = a.send("baseline", 0, "baseline")
    c.ok("status: **ok**" in r and "predictions differ between the two runs" in r, "the baseline is scored; the rerun is reported", r[:500])
    counts = a.code("counts", templates / "text_counts_logistic", {"SUBMISSION.md": "rung: counts\npredicted_primary: 0.9\n"})
    r = a.send("scored", 1, "counts model", counts)
    c.ok("status: **ok**" in r and "better than the round-0 model" in r, "a word-count team model is scored in round 1", r[:500])
    sd = tmp / "text_stress"; sd.mkdir()
    (sd / "format.yaml").write_text(yaml.safe_dump({"name":"format_test", "kind":"perturb", "why":"format sensitivity", "where":{}, "set":{"text":{"text_op":"normalize_whitespace"}}}))
    r = a.send("stress", 1, "text robustness", stress=sd)
    c.ok("status: **ok**" in r and "format_test" in r and "replay_max_difference" in r, "text stress job executes on the counts template", r[:500])

    none = a.code("norung", templates / "text_counts_logistic", {"SUBMISSION.md": "predicted_primary: 0.9\n"})
    r = a.send("scored", 2, "no rung declared", none)
    c.ok("status: **rejected**" in r and "rung: <name>" in r, "a text model that declares no rung is rejected", r[:300])
    torchy = a.code("torchy", templates / "text_counts_logistic", {"SUBMISSION.md": "rung: counts\npredicted_primary: 0.9\n",
                                                                   "extra.py": "import torch\n"})
    r = a.send("scored", 2, "torch in the counts rung", torchy)
    c.ok("status: **rejected**" in r and "allows only" in r, "PyTorch inside the word-count rung is rejected", r[:300])

    import subprocess
    orch = [sys.executable, str(config.ROOT / "orchestrator" / "orch.py")]

    def call(*args):
        res = subprocess.run(orch + [str(x) for x in args], capture_output=True, text=True)
        return res.returncode, res.stdout + res.stderr

    work, spec_file = tmp / "orch_text", a.comp / "competition.yaml"
    call("init", work, "selftest_text", "--unattended")
    code, out = call("check-spec", spec_file)
    c.ok(code == 0 and "multiclass task" in out and "text column text" in out, "the orchestrator's spec check names the task type and the rungs", out)
    code, out = call("make-brief", work, "--spec", spec_file, "--profile", a.shared / "reports" / "setup_profile.json")
    brief = (work / "team" / "BRIEF.md").read_text() if (work / "team" / "BRIEF.md").exists() else ""
    c.ok(code == 0 and "Multiclass classification: 6 classes" in brief and "`writer-c.5-mini`" in brief and "model ladder" in brief
         and "| `encoder` | 2 |" in brief and "GroupKFold" in brief and "only 3 example rows" in brief and "rung: <name>" in brief,
         "the brief of a multiclass text task states the classes, the ladder, the groups and the tiny test file", out + brief[:300])
    code, out = call("make-prompt", work, "grandmaster", "--spec", spec_file, "--round", 1, "--turn", 1)
    prompt = (work / "record" / "prompts" / "grandmaster_r01_t1.md").read_text() if code == 0 else ""
    c.ok("Rungs open in this round: `counts`." in prompt and "`encoder` opens in round 2" in prompt
         and "never run in this workspace" in prompt, "the grandmaster's prompt says which rungs are open and where GPU code runs", out)
    call("set", work, "no_gain_streak=2")
    code, out = call("ladder", "--spec", spec_file, "--round", 2, "--workdir", work)
    state = json.loads((work / "state.json").read_text())
    c.ok(code == 0 and '"encoder"' in out and '"may_stop_for_no_gain": false' in out and state["no_gain_streak"] == 0,
         "a rung that opens resets the count of rounds without a gain, and the run may not stop while a rung is to open", out)
    code, out = call("ladder", "--spec", spec_file, "--round", 3)
    c.ok(code == 0 and '"may_stop_for_no_gain": true' in out and '"opens_this_round": [\n  "small_llm"' in out.replace("   ", "  "),
         "after the last rung has opened the usual stop rule applies", out)

    env = dict(os.environ, ARENA_ID_COLUMN="id", ARENA_TARGET_COLUMN="model", ARENA_SCORE_COLUMN="model", ARENA_TEXT_COLUMN="text",
               ARENA_TASK="multiclass", ARENA_VALUE="probabilities", PYTHONDONTWRITEBYTECODE="1")
    direct = tmp / "text_direct"
    direct.mkdir()
    steps = [["train.py", "--train", str(P["dev_small"]), "--model-dir", str(direct / "model")],
             ["predict.py", "--model-dir", str(direct / "model"), "--input", str(P["holdout_small"]), "--output", str(direct / "pred.csv")]]
    done = all(subprocess.run([sys.executable] + s, cwd=templates / "text_counts_logistic", env=env, capture_output=True).returncode == 0
               for s in steps)
    got = pd.read_csv(direct / "pred.csv") if done and (direct / "pred.csv").exists() else pd.DataFrame()
    c.ok(done and list(got.columns) == ["id"] + sorted(synthetic.TEXT_CLASSES) and abs(got.iloc[:, 1:].sum(axis=1) - 1).max() < 1e-6,
         "a text template writes one probability per class when the task is scored on probabilities", str(list(got.columns)))

    def gpu_code(name, template, base, sub_rung, constants):
        return a.code(name, templates / template,
                      {"SUBMISSION.md": f"rung: {sub_rung}\nbase_model: {base}\npredicted_primary: 0.5\n"}, edits=constants)

    fast_enc = [("train.py", "384, 4, 16, 2e-5, 0.01, 0", "384, 6, 16, 3e-3, 0.01, 0")]
    fast_llm = [("train.py", "LR, HEAD_LR, WEIGHT_DECAY = 1e-4, 1e-3, 0.01", "LR, HEAD_LR, WEIGHT_DECAY = 3e-3, 3e-3, 0.01")]
    os.environ["ARENA_FAKE_GPU"] = "1"
    machine.gpu(refresh=True)
    r = a.send("scored", 2, "rung not open yet", gpu_code("early", "text_small_llm", "tiny-llm", "small_llm", fast_llm))
    c.ok("status: **rejected**" in r and "opens in round 3" in r, "a rung that is not open yet is rejected", r[:300])
    r = a.send("scored", 2, "model not approved", gpu_code("other", "text_encoder", "some-other-model", "encoder", fast_enc))
    c.ok("status: **rejected**" in r and "not approved" in r, "a base model that is not on the approved list is rejected", r[:300])
    before = len(list((a.comp / "runs").iterdir()))
    r = a.send("scored", 2, "model folder missing", gpu_code("enc", "text_encoder", "tiny-encoder", "encoder", fast_enc))
    c.ok("status: **refused**" in r and "not in the models folder" in r and len(list((a.comp / "runs").iterdir())) == before,
         "an approved model that is missing on the executor is refused and leaves no run behind", r[:300])
    os.environ["ARENA_FAKE_GPU"] = "0"
    machine.gpu(refresh=True)
    (tmp / "models" / "tiny-encoder").mkdir(parents=True)
    (tmp / "models" / "tiny-encoder" / "config.json").write_text("{}")
    r = a.send("scored", 2, "no GPU here", gpu_code("enc", "text_encoder", "tiny-encoder", "encoder", fast_enc))
    c.ok("status: **refused**" in r and "needs an NVIDIA GPU" in r, "a GPU rung is refused on an executor without a GPU", r[:300])
    shutil.rmtree(tmp / "models")
    os.environ["ARENA_FAKE_GPU"] = "1"
    machine.gpu(refresh=True)
    try:
        import torch, transformers  # noqa: F401
        synthetic.tiny_models(tmp / "models")
    except Exception as e:
        print(f"  (the GPU rungs are not tested here: {type(e).__name__}: {str(e)[:100]}. Nothing is wrong; they need "
              "PyTorch and transformers, which only the GPU machine has.)")
        return
    print("11. text task: encoder and small language model (tiny untrained models, on the CPU)")
    trial = a.code("trial", templates / "text_encoder", {
        "SUBMISSION.md": "rung: encoder\nbase_model: tiny-encoder\n",
        "steps.yaml": "x\n"}, edits=fast_enc)
    steps = [{"name": "train", "run": ["python", "train.py", "--train", "{dev_small}", "--model-dir", "{out}/_tmp/model"], "timeout_minutes": 3},
             {"name": "predict", "run": ["python", "predict.py", "--model-dir", "{out}/_tmp/model", "--input", "{holdout_small}",
                                         "--output", "{out}/_tmp/pred.csv"], "timeout_minutes": 3}]
    r = a.send("experiment", 2, "trial run on the small files", trial, steps=steps, summarize=False)
    c.ok("status: **ok**" in r and "| predict | ok |" in r, "a trial run on the small files trains and predicts", r[:500])
    r = a.send("scored", 2, "encoder", gpu_code("enc", "text_encoder", "tiny-encoder", "encoder", fast_enc))
    c.ok("status: **ok**" in r and "rung: encoder; base model: tiny-encoder" in r, "a fine-tuned encoder is scored", r[:700])
    sub_llm = gpu_code("llm", "text_small_llm", "tiny-llm", "small_llm", fast_llm)
    r = a.send("scored", 3, "small language model", sub_llm)
    c.ok("status: **ok**" in r and "rung: small_llm; base model: tiny-llm" in r, "a small language model with adapters is scored", r[:700])
    llm_run = sorted(p.name for p in (a.comp / "runs").glob("r03_team_*"))
    r = a.send("test_predictions", 3, "test predictions", submission_id=llm_run[-1] if llm_run else "none")
    kept = list((a.comp / "test_predictions").glob("r03_*/model/adapters.pt"))
    c.ok("status: **ok**" in r and len(kept) == 1 and (kept[0].parents[1] / "READY").exists()
         and not list(kept[0].parent.glob("**/model.safetensors")) and kept[0].stat().st_size < 5_000_000,
         "test predictions keep the adapters and the head, not a copy of the base model",
         str(sorted(str(f.relative_to(a.comp)) for f in (a.comp / "test_predictions").rglob("*") if f.is_file())))
    for name, kind in (("tiny-encoder", "encoder"), ("tiny-llm", "small_llm")):
        ok_, detail = doctor.trial(name, kind, timeout=300)
        c.ok(ok_, f"the doctor's trial training passes for {name}", " | ".join(detail))
    ok_, detail = doctor.trial("no-such-model", "encoder", timeout=120)
    c.ok(not ok_ and "config.json" in " ".join(detail) and "download" in doctor._trial_fix(detail),
         "the doctor's trial says what failed and how to fix it when a model folder is missing", " | ".join(detail))
