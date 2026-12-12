"""The executor: one long-running command that does everything on the machine
that holds the data.

  1. Profiles the two files and publishes the profile.
  2. Waits for the confirmed spec, makes the hold-out split and the sample.
  3. Runs jobs as they arrive, one at a time, and publishes one report per job.

It talks to the orchestrator only through files in the shared folder:
  control/   competition.yaml (in), command.txt (in), executor_heartbeat.json (out)
  jobs/      jNNNN_*.zip (in)
  reports/   setup_*.md, sample.zip, jNNNN_report.md, jNNNN_outputs.zip (out)

It can be stopped and started at any time. A job that was interrupted is run
again from the start; a job whose report exists is never run twice.
"""
import hashlib
import json
import os
import shutil
import threading
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import config, final, inspect_data, jobs, limits, llm, machine, record, referee, split, stress

VERSION = "1.6.1"
OUTPUT_TYPES = {".txt", ".md", ".json", ".csv", ".png", ".log", ".yaml", ".yml", ".html"}
MAX_OUTPUT_FILE = 5_000_000
MAX_OUTPUT_CSV = 500_000                 # a results table is small; a larger CSV is likely a copy of data
SKIP_OUTPUT_DIRS = {"_tmp", "tmp", "__pycache__", "model", "models"}
MAX_OUTPUT_TOTAL = 30_000_000


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def atomic_write(path: Path, data):
    """Writes through a temporary file so that a reader (or a sync program)
    never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    if isinstance(data, bytes):
        tmp.write_bytes(data)
    else:
        tmp.write_text(data)
    os.replace(tmp, path)


class Executor:
    def __init__(self, comp, use_llm=True, poll=10, llm_minutes=10, max_fix=2, say=print):
        self.comp = Path(comp)
        self.P = config.paths(self.comp)
        self.shared = self.P["shared"]
        self.use_llm, self.poll, self.llm_minutes, self.max_fix = use_llm, poll, llm_minutes, max_fix
        self._say = say
        self.seen = {}                     # job file -> (size, mtime, first seen)
        self.state = self._load_state()
        self.current, self.last_beat, self.last_note = None, 0.0, None
        self._beat_phase, self._beat_stop, self._beat_lock = "starting", threading.Event(), threading.Lock()

    # ---------- small helpers
    def say(self, text):
        self._say(f"{time.strftime('%H:%M:%S')}  {text}")

    def note(self, text):
        if text != self.last_note:
            self.say(text)
            self.last_note = text

    def _load_state(self):
        f = self.P["state"]
        if f.exists():
            try:
                return json.loads(f.read_text())
            except json.JSONDecodeError:
                shutil.copyfile(f, f.with_suffix(".json.broken"))
        return {"jobs": {}, "llm_calls": 0, "spec_sha": None, "spec_rejected_sha": None}

    def _save_state(self):
        atomic_write(self.P["state"], json.dumps(self.state, indent=1))

    def beat(self, phase, force=False):
        self._beat_phase = phase
        if not force and time.time() - self.last_beat < 60:
            return
        self._write_beat(phase)

    def _beat_forever(self):
        """Keeps the heartbeat fresh while a long job runs (the main loop is busy then)."""
        while not self._beat_stop.wait(30):
            try:
                if time.time() - self.last_beat >= 60:
                    self._write_beat(self._beat_phase)
            except Exception:                              # a heartbeat must never stop the executor
                pass

    def _write_beat(self, phase):
        with self._beat_lock:
            self.last_beat = time.time()
            try:
                done = sorted(k for k, v in list(self.state["jobs"].items()) if v.get("status") == "done")
                atomic_write(self.shared / "control" / "executor_heartbeat.json", json.dumps({
                    "time": _now(), "phase": phase, "current_job": self.current, "version": VERSION,
                    "jobs_done": done, "spec_sha": self.state.get("spec_sha"), "llm": "on" if self.use_llm and llm.find() else "off",
                    "gpu": (machine.gpu().get("name") if machine.gpu().get("cuda") else None),
                    "llm_calls": self.state["llm_calls"]}, indent=1))
            except OSError as e:
                self.note(f"cannot write the heartbeat: {e}")

    def command(self):
        f = self.shared / "control" / "command.txt"
        try:
            word = f.read_text().strip().lower().split()[0] if f.exists() and f.read_text().strip() else "resume"
        except OSError:
            word = "resume"
        return word if word in ("pause", "resume", "stop") else "resume"

    # ---------- setup
    def check_layout(self):
        problems = []
        if not config.shared_root().is_dir():
            problems.append(f"the shared folder {config.shared_root()} does not exist. "
                            "Link it first:  bash arena.sh link <path of the synced folder>")
        for key in ("raw_train", "raw_test"):
            if not self.P[key].exists():
                problems.append(f"data file missing: {self.P[key]}. Create the competition first:  "
                                "bash arena.sh new <name> --train <file> --test <file>")
        if problems:
            return problems
        for d in ("control", "jobs", "reports"):
            (self.shared / d).mkdir(parents=True, exist_ok=True)
        return []

    def do_profile(self):
        out = self.P["profile_dir"]
        if not (out / "profile.json").exists():
            self.say("profiling the two files ...")
            inspect_data.inspect(self.P["raw_train"], self.P["raw_test"], out)
            script = self.comp / "adapter.py"
            if script.exists():                                # the profile describes the adapted files: say how they were made
                with open(out / "profile.md", "a") as fh:
                    fh.write("\n## Adapter\n\nThe two files were made from the competition's raw files by this script, row by row "
                             "(the kit checked that it keeps every row and their order). It also runs on the real test file.\n\n"
                             "```python\n" + script.read_text().rstrip() + "\n```\n")
        for name in ("profile.md", "profile.json"):
            dst = self.shared / "reports" / f"setup_{name}"
            if not dst.exists():
                atomic_write(dst, (out / name).read_bytes())
        return True

    def _problems(self, sha, title, text):
        atomic_write(self.shared / "reports" / "setup_spec_problems.md",
                     f"# {title}\n\nSpec version: {sha}\nTime: {_now()}\n\n{text}\n\n"
                     "Correct control/competition.yaml; the executor checks it again as soon as it changes.\n")
        self.state["spec_rejected_sha"] = sha
        self._save_state()
        self.say(f"{title}. Waiting for a corrected spec.")

    def do_spec(self):
        """Returns True once the split and the sample exist."""
        src = self.shared / "control" / config.SPEC_FILE
        mine = self.comp / config.SPEC_FILE
        done = self.P["dev"].exists() and mine.exists() and (self.shared / "reports" / "setup_done.md").exists()
        if not src.exists():
            if done:
                return True
            self.note("waiting for the confirmed spec (control/competition.yaml)")
            return False
        try:
            sha = _sha(src)
            raw = yaml.safe_load(src.read_text()) or {}
        except (OSError, yaml.YAMLError) as e:
            self.note(f"the spec cannot be read yet: {e}")
            return done
        if sha == self.state.get("spec_sha"):
            if done:
                return True
        elif sha == self.state.get("spec_rejected_sha"):
            return done
        try:
            new = config.normalise(raw)
            if new["name"] != self.comp.name:
                raise config.SpecError(f"the spec's name is '{new['name']}' but this competition is '{self.comp.name}'")
        except config.SpecError as e:
            if not done:
                self._problems(sha, "The spec has problems", str(e))
            return done
        if self.P["dev"].exists() and mine.exists():
            old = config.load(self.comp)
            if any(old[k] != new[k] for k in ("data", "task", "holdout")):
                if sha != self.state.get("spec_ignored_sha"):
                    atomic_write(self.shared / "reports" / "setup_spec_change_ignored.md",
                                 f"# Spec change ignored\n\nTime: {_now()}\n\nThe hold-out split is frozen. "
                                 "A change to the data, task or holdout blocks would need a new competition. "
                                 "The executor keeps using the spec it split with.\n")
                    self.state["spec_ignored_sha"] = sha
                    self._save_state()
                    self.say("the spec changed in a way that would change the split: ignored")
                return (self.shared / "reports" / "setup_done.md").exists() or self._publish_setup(old)
            if sha != self.state.get("spec_sha"):
                shutil.copyfile(src, mine)
                self.state["spec_sha"] = sha
                self._save_state()
                self.say("spec updated (metric, limits or other settings; the split is unchanged)")
            return (self.shared / "reports" / "setup_done.md").exists() or self._publish_setup(new)
        shutil.copyfile(src, mine)
        try:
            self.say("spec accepted; making the hold-out split ...")
            info = split.make_split(self.comp, force=True)
        except (split.SplitError, config.SpecError) as e:
            mine.unlink(missing_ok=True)
            self._problems(sha, "The spec does not fit the data", str(e))
            return False
        self.state["spec_sha"] = sha
        self._save_state()
        self.say(f"split done: {info['dev_rows']:,} development rows, {info['holdout_rows']:,} hold-out rows")
        return self._publish_setup(new)

    def _publish_setup(self, cfg):
        note = split.make_sample(self.comp, self.shared / "reports")
        info = json.loads(self.P["split_info"].read_text())
        text = ["# Setup done", "", f"Time: {_now()}", "", "## Hold-out split", "", "```json",
                json.dumps(info, indent=1), "```", "", "## Sample for the chats (reports/sample.zip)", "",
                "```json", json.dumps(note, indent=1), "```", "",
                f"Primary metric: {cfg['metric']['primary']}. The executor is ready for jobs.", "",
                "## How much noise to expect", ""] + self._noise_note(cfg, info) + [""] + self._machine_note(cfg)
        atomic_write(self.shared / "reports" / "setup_done.md", "\n".join(text))
        (self.shared / "reports" / "setup_spec_problems.md").unlink(missing_ok=True)
        self.say("setup done; sample published; waiting for jobs")
        self.say(record.commit(self.comp, "setup: spec accepted, split made"))
        return True

    @staticmethod
    def _machine_note(cfg):
        """What this executor can run: its libraries, its GPU and, for a text task, the approved models it holds."""
        gpu = machine.gpu()
        L = ["## This executor", "", f"- libraries: {machine.versions_line()}",
             "- GPU: " + (f"{gpu.get('name')}, {gpu.get('memory_gb')} GB ({gpu.get('free_gb')} GB free now)"
                          if gpu.get("cuda") else "none found (models that need a GPU are refused here)")]
        if cfg.get("text_column"):
            L.append(f"- text column: `{cfg['text_column']}`. Rungs and the round each opens in:")
            for name, r in cfg["text"]["rungs"].items():
                if name in config.GPU_RUNGS:
                    have = [m for m in r["models"] if (config.models_root() / m / "config.json").exists()]
                    miss = [m for m in r["models"] if m not in have]
                    L.append(f"  - `{name}`: round {r['from_round']}; time limit {r['train_minutes']:g} min; approved models: "
                             + (", ".join(f"`{m}`" for m in r["models"]) or "none (the rung stays closed)")
                             + (f"; NOT in the models folder: {miss}" if miss else ""))
                else:
                    L.append(f"  - `{name}`: round {r['from_round']}; no GPU needed")
        return L + [""]

    @staticmethod
    def _noise_note(cfg, info):
        """Rough size of the chance variation of the primary metric on the public half, before any model exists."""
        if cfg["task_type"] == "multiclass":
            n, k = max(int(info["public_rows"]), 2), max(int(info.get("class_count", 2)), 2)
            L = [f"- The public half has {n:,} rows of {k} classes, about {n / k:.0f} rows per class.",
                 f"- Standard error of an accuracy near 0.5 on {n:,} independent rows: about {0.5 / n ** 0.5:.3f}."]
            if info.get("public_groups"):
                L.append(f"- The rows come in {info['public_groups']} groups (`{cfg['group_column']}`). Rows of one group are "
                         "not independent, so the real noise is larger; the bootstrap intervals in every score report "
                         "draw whole groups and show it.")
            if info.get("classes_missing_in_public_half"):
                L.append(f"- Classes with no row in the public half: {info['classes_missing_in_public_half']}.")
            return L + ["- A difference smaller than about two standard errors is noise. Every score report gives a "
                        "bootstrap interval and the share of resamples in which a model beats the previous best."]
        n_pos, n = max(int(info["public_positives"]), 1), max(int(info["public_rows"]), 2)
        n_neg = max(n - n_pos, 1)
        name = cfg["metric"]["primary_name"]
        if name in ("recall_at_fpr", "recall_at_block_rate"):
            return [f"- The public half has {n_pos:,} positive rows. One positive row is {1 / n_pos:.4f} of recall.",
                    f"- Standard error of a recall near 0.5: about {0.5 / n_pos ** 0.5:.3f}; near 0.8: about {0.4 / n_pos ** 0.5:.3f}.",
                    "- A difference smaller than about two standard errors is noise. Every score report gives a "
                    "bootstrap interval and the share of resamples in which a model beats the previous best."]
        if name == "roc_auc":
            se = ((0.75 * 0.25 + (n_pos - 1) * (0.75 / 1.25 - 0.5625) + (n_neg - 1) * (2 * 0.5625 / 1.75 - 0.5625))
                  / (n_pos * n_neg)) ** 0.5                     # Hanley-McNeil at AUC 0.75
            return [f"- The public half has {n_pos:,} positive and {n_neg:,} negative rows.",
                    f"- Standard error of an AUC near 0.75: about {se:.4f} (near 0.5 it is a little larger).",
                    "- A difference smaller than about two standard errors is noise. Every score report gives a "
                    "bootstrap interval and the share of resamples in which a model beats the previous best."]
        return [f"- The public half has {n_pos:,} positive rows of {n:,}. Every score report gives a bootstrap "
                "interval and the share of resamples in which a model beats the previous best; use them."]

    # ---------- jobs
    def pending(self):
        d, out = self.shared / "jobs", []
        if not d.is_dir():
            return out
        for f in sorted(d.iterdir()):
            jid = jobs.job_id(f)
            if not jid or self.state["jobs"].get(jid, {}).get("status") == "done":
                continue
            if (self.shared / "reports" / f"{jid}_report.md").exists():
                self.state["jobs"][jid] = {"status": "done", "note": "report found"}
                continue
            out.append((jid, f))
        return out

    def ready(self, jid, f):
        """A job file is ready when it has stopped changing and is a whole zip."""
        try:
            st = f.stat()
        except OSError:
            return False
        key = (st.st_size, st.st_mtime)
        prev = self.seen.get(f.name)
        if prev is None or prev[:2] != key:
            self.seen[f.name] = (*key, prev[2] if prev else time.time())
            return False
        if jobs.is_complete(f):
            return True
        if time.time() - prev[2] > 600:
            self.write_report(jid, {"id": jid, "kind": "?", "round": "?", "title": f.name}, "invalid",
                              [f"{f.name} is still not a readable zip file after 10 minutes"], time.time())
        return False

    def run_job(self, jid, zpath):
        t0 = time.time()
        work = self.P["jobs_work"] / jid
        self.current = jid
        self.state["jobs"][jid] = {"status": "running", "started": _now()}
        self._save_state()
        self.beat("job", force=True)
        job = {"id": jid, "kind": "?", "round": "?", "title": zpath.name}
        ctx = {"steps": [], "sections": [], "fix": None, "summary": None, "notes": []}
        try:
            if work.exists():
                shutil.rmtree(work)
            (work / "out").mkdir(parents=True)
            jobs.unpack(zpath, work / "bundle")
            job = jobs.load(work / "bundle", jid)
            code = work / "code"
            jobs.copy_code(work / "bundle" / "code", code)
            jobs.copy_code(work / "bundle" / "code", work / "code_orig")
            shutil.copyfile(work / "bundle" / "job.yaml", work / "job.yaml")
            bad = jobs.code_guard(code)
            if bad:
                raise jobs.JobError("the job's code is not allowed: " + "; ".join(bad))
            self.say(f"{jid}: {job['kind']} (round {job['round']}): {job['title']}")
            status = getattr(self, f"kind_{job['kind']}")(job, work, ctx)
        except jobs.JobError as e:
            status, ctx["notes"] = "invalid", ctx["notes"] + [str(e)]
        except referee.Refused as e:
            status, ctx["notes"] = "refused", ctx["notes"] + [str(e)]
        except Exception as e:
            status = "executor_error"
            ctx["notes"].append(f"the executor itself failed: {type(e).__name__}: {e}")
            ctx["sections"].append(("Executor traceback", "```\n" + traceback.format_exc()[-3000:] + "\n```"))
        if work.is_dir() and (work / "code_orig").is_dir():
            d = jobs.diff(work / "code_orig", work / "code")
            if d:
                ctx["fix"] = d
        self.write_report(jid, job, status, ctx["notes"], t0, ctx, work)
        self.current = None
        self.say(f"{jid}: {status} in {time.time() - t0:.0f}s")
        self.say(record.commit(self.comp, f"{jid} {job['kind']} round {job['round']}: {status}"))
        self.beat("jobs", force=True)

    # ---------- the model
    def ask_model(self, work, prompt, ctx, what):
        if not self.use_llm:
            ctx["notes"].append(f"{what}: the executor's model is switched off")
            return False
        llm.prepare(work, self.comp)
        res = llm.call(prompt, work, self.llm_minutes, work / "out" / "logs" / "executor_model.log")
        if res.get("ran"):
            self.state["llm_calls"] += 1
            self._save_state()
        if not res.get("ran") or not res.get("ok"):
            ctx["notes"].append(f"{what}: the executor's model did not help ({res.get('why')})")
            return False
        bad = jobs.code_guard(work / "code")
        if bad:                                   # a repair may not add anything job code may not do
            jobs.copy_code(work / "code_orig", work / "code")
            ctx["notes"].append(f"{what}: the model's change was undone because it broke a rule: {'; '.join(bad)}")
            return False
        return True

    def repair(self, job, work, ctx, test_cmd, what, log_tail):
        """Asks the model to fix a mechanical failure. True if it may have changed something."""
        for name in ("FIXES.md", "NEEDS_GRANDMASTER.md"):
            (work / name).unlink(missing_ok=True)
        prompt = (f"{what} of job {job['id']} failed. Read CLAUDE.md in this folder first: it holds your rules.\n"
                  f"The code is in code/. The log is in out/logs/. Last lines of the log:\n\n{log_tail[-3000:]}\n\n"
                  f"If the cause is mechanical, repair it in code/ with the smallest change and test with exactly:\n"
                  f"  {test_cmd}\nThen write FIXES.md. If it is not mechanical, write NEEDS_GRANDMASTER.md and stop.")
        ok = self.ask_model(work, prompt, ctx, "repair")
        for name in ("FIXES.md", "NEEDS_GRANDMASTER.md"):
            if (work / name).exists():
                ctx["sections"].append((f"Executor's model: {name}", (work / name).read_text(errors="ignore")[:3000]))
        return ok and not (work / "NEEDS_GRANDMASTER.md").exists()

    def summarize(self, job, work, ctx):
        (work / "SUMMARY.md").unlink(missing_ok=True)
        prompt = (f"Summarize job {job['id']} ('{job['title']}') for the grandmaster. Read CLAUDE.md first.\n"
                  "Read the files in out/ (results) and out/logs/ (logs). Write SUMMARY.md, at most 60 lines:\n"
                  "1. what ran and whether each step finished; 2. the key numbers, each with the file it comes from, "
                  "copied exactly; 3. anything odd in the logs (warnings, suspicious values); "
                  "4. for a failure, the root cause in one or two sentences.\n"
                  "Do not give modelling advice. Do not copy rows of data.")
        if self.ask_model(work, prompt, ctx, "summary") and (work / "SUMMARY.md").exists():
            ctx["summary"] = (work / "SUMMARY.md").read_text(errors="ignore")[:6000]

    # ---------- job kinds
    def kind_experiment(self, job, work, ctx):
        cfg = config.load(self.comp)
        split.ensure_small(self.comp)
        places = jobs.places(self.P, cfg, work)
        env, status = referee.env_for(cfg), "ok"
        root = config.ROOT
        for st in job["steps"]:
            res = jobs.run_step(st, work / "code", work / "out", places, env)
            attempts = 0
            while res["exit"] not in (0, None) and attempts < self.max_fix:
                attempts += 1
                test = f"bash {root}/arena.sh job-step {self.comp.name} {job['id']} {st['name']}"
                if not self.repair(job, work, ctx, test, f"Step '{st['name']}'", jobs.tail(res["log"])):
                    break
                res = jobs.run_step(st, work / "code", work / "out", places, env)
            res["repair_attempts"] = attempts
            ctx["steps"].append(res)
            if res["exit"] != 0:
                status = "failed"
                ctx["sections"].append((f"Log of failed step '{st['name']}' (last lines)",
                                        "```\n" + jobs.tail(res["log"]) + "\n```"))
                break
        if job.get("summarize"):
            self.summarize(job, work, ctx)
        return status

    def _score(self, job, work, ctx, kind, dry_run=False):
        src = work / "code"
        if kind in ("reference", "baseline") and not (src / "train.py").exists():   # side_run always brings its own code
            text = bool(config.load(self.comp).get("text_column"))
            template = config.ROOT / "core" / "templates" / (
                ("text_counts_logistic" if text else "reference_logistic") if kind == "reference"
                else ("text_counts_xgboost" if text else "baseline_xgboost"))
            jobs.copy_code(template, src)
            jobs.copy_code(template, work / "code_orig")
        root, attempts = config.ROOT, 0
        earlier = [d for d in referee.ok_runs(self.P) if d.get("job") == job["id"]]
        while True:
            if earlier and not dry_run:        # the executor was stopped after scoring, before reporting
                rec = earlier[0]
                ctx["notes"].append("this job had already been scored before a restart; the saved score is reported")
                break
            rec = referee.referee(self.comp, job["round"], src, dry_run=dry_run, kind=kind, job=job["id"])
            reason = rec.get("reason", "")
            mechanical = rec["status"] == "rejected" and ("failed with exit code" in reason or "wrote no output" in reason
                                                           or "cannot be read as CSV" in reason)
            if not mechanical or attempts >= self.max_fix:
                break
            attempts += 1
            (work / "out" / "logs").mkdir(parents=True, exist_ok=True)
            (work / "out" / "logs" / f"referee_attempt_{attempts}.log").write_text(rec.get("log_tail", ""))
            test = f"bash {root}/arena.sh job-contract {self.comp.name} {job['id']}"
            if not self.repair(job, work, ctx, test, "The referee's run", rec.get("log_tail", "")):
                break
        ctx["record"] = rec
        ctx["repair_attempts"] = attempts
        (work / "out" / "score_public.json").write_text(json.dumps(rec, indent=1))
        if rec["status"] != "ok":
            ctx["notes"].append(f"rejected: {rec.get('reason')}")
            if rec.get("log_tail"):
                ctx["sections"].append(("Referee log (last lines)", "```\n" + rec["log_tail"][-3000:] + "\n```"))
            return "rejected"
        ctx["sections"].append(("Result", self._score_text(rec)))
        return "ok"

    @staticmethod
    def _score_text(rec):
        if rec.get("contract_only"):
            return (f"Contract check passed: the code trains, predicts, is deterministic and within the limits "
                    f"({rec['code_lines']} lines, {rec['train_seconds']}s). No score is shown for a contract check.")
        p = rec["public"]
        iv = p.get("interval_90")
        L = [f"Submission: `{rec['submission']}`", "",
             f"- **{p['primary_name']} (public half): {p['primary']:.5f}**"
             + (f" (90% interval {iv[0]:.4f} to {iv[1]:.4f})" if iv else "")]
        L += [f"- {k}: {v:.5f}" for k, v in p["reported"].items() if v is not None]
        if rec.get("predicted_primary") is not None:
            L.append(f"- predicted: {rec['predicted_primary']:.5f} (gap {rec['predicted_primary'] - p['primary']:+.5f})")
        if p.get("win_share_vs_previous_best") is not None:
            L.append(f"- better than the previous best ({rec.get('previous_best')}) in "
                     f"{p['win_share_vs_previous_best']:.0%} of bootstrap resamples")
        for other, share in (p.get("win_share_vs_round0") or {}).items():
            if share is not None:
                L.append(f"- better than the round-0 model `{other}` in {share:.0%} of bootstrap resamples")
        L.append(f"- rows {p['rows']:,}, " + (f"classes {p.get('classes')}" if p.get("positives") is None else
                                               f"positives {p['positives']:,}")
                 + (f", groups {p['groups']:,} (the interval and the resamples draw whole groups)" if p.get("groups") else "")
                 + f"; training {rec['train_seconds']}s; {rec['code_lines']} lines of code")
        if rec.get("rung"):
            L.append(f"- rung: {rec['rung']}" + (f"; base model: {rec['base_model']}" if rec.get("base_model") else ""))
        rr = rec.get("rerun")
        if rr:
            L.append(f"- trained and run twice: {rr['rows_changed']:,} of {rr['rows']:,} predictions differ between the two runs"
                     + ("" if rr["rows_changed"] == 0 else f" ({rr['rows_changed'] / max(rr['rows'], 1):.1%}); a difference "
                        "between two models that is no larger than this is training noise"))
        inv = rec.get("id_and_order_invariance")
        if inv:
            if inv.get("error"):
                L.append(f"- id and row order: the check could not run ({inv['error']})")
            else:
                L.append(f"- id and row order: after shuffling the input rows and exchanging their ids, the largest "
                         f"change of a prediction is {inv['max_difference']:.3g} ({inv['rows_changed']:,} of {inv['rows']:,} rows changed)"
                         + ("" if inv["max_difference"] <= 1e-6 else "  **<- the model reads the id or the row order**"))
        f4 = lambda v: "" if v is None else format(v, ".4f")
        if p.get("per_class"):
            L += ["", "By class (rows = true rows of the class; predicted = rows given this class; recall = share of the "
                  "class's rows predicted correctly):", "", "| class | rows | predicted | recall |", "|---|---|---|---|"]
            L += [f"| {c} | {r['rows']:,} | {r['predicted']:,} | {f4(r['recall'])} |" for c, r in p["per_class"].items()]
            if p.get("most_confused"):
                L += ["", "Most frequent mistakes (true class -> predicted class: rows): "
                      + "; ".join(f"{m['true']} -> {m['predicted']}: {m['rows']}" for m in p["most_confused"])]
        binary = p.get("positives") is not None
        for col, table in (p.get("slices") or {}).items():
            if not binary:
                L += ["", f"By `{col}` (primary = the metric inside the value; shown from 30 rows):", "",
                      "| value | rows | primary |", "|---|---|---|"]
                L += [f"| {v} | {r['rows']:,} | {f4(r['primary'])} |" for v, r in table.items()]
                continue
            L += ["", f"By `{col}` (primary = the metric inside the value, with its own threshold; the last two columns "
                  "use the one threshold of all rows):", "",
                  "| value | rows | positives | primary | positives above the overall threshold | negatives above it |",
                  "|---|---|---|---|---|---|"]
            L += [f"| {v} | {r['rows']:,} | {r['positives']:,} | {f4(r['primary'])} | "
                  f"{f4(r.get('recall_at_overall_threshold'))} | {f4(r.get('fpr_at_overall_threshold'))} |"
                  for v, r in table.items()]
        for col, rows in (p.get("bands") or {}).items():
            L += ["", f"Inside five equal-sized bands of `{col}` (lowest first; a pooled score can hide bands without ranking):", "",
                  "| band | from | to | rows | positives | positive rate | primary |", "|---|---|---|---|---|---|---|"]
            L += [f"| {r['band']} | {r['from']} | {r['to']} | {r['rows']:,} | "
                  f"{'' if r['positives'] is None else format(r['positives'], ',')} | "
                  f"{'' if r['positive_rate'] is None else format(r['positive_rate'], '.4f')} | "
                  f"{'' if r['primary'] is None else format(r['primary'], '.4f')} |" for r in rows]
        return "\n".join(L)

    def kind_scored(self, job, work, ctx):
        return self._score(job, work, ctx, "team")

    def kind_contract(self, job, work, ctx):
        return self._score(job, work, ctx, "team", dry_run=True)

    def kind_reference(self, job, work, ctx):
        return self._score(job, work, ctx, "reference")

    def kind_baseline(self, job, work, ctx):
        return self._score(job, work, ctx, "baseline")

    def kind_side_run(self, job, work, ctx):
        """A scored run that is never a candidate (for example: a forbidden input alone, to measure what it is worth)."""
        ctx["notes"].append("SIDE RUN: never a candidate, never the model to beat, shown apart on the leaderboard")
        return self._score(job, work, ctx, "side_run")

    def _submission(self, job):
        sub = job.get("submission_id")
        runs = referee.ok_runs(self.P)
        if sub:
            if not any(d["submission"] == sub for d in runs):
                raise referee.Refused(f"'{sub}' is not a scored submission")
            return str(sub)
        best = referee.best_run([d for d in runs if d.get("counts")] or runs)
        if not best:
            raise referee.Refused("there is no scored submission yet")
        return best["submission"]

    def kind_stress(self, job, work, ctx):
        cfg = config.load(self.comp)
        if not cfg["adversarial_auditor"].get("fraudster_jobs"):
            raise referee.Refused("stress jobs disabled in the approved spec; enable fraudster_jobs before dispatch")
        src = work / "bundle" / "stress"
        added = []
        if src.is_dir():
            self.P["stress_dir"].mkdir(parents=True, exist_ok=True)
            for f in sorted(list(src.glob("*.yaml")) + list(src.glob("*.yml"))):
                shutil.copyfile(f, self.P["stress_dir"] / f.name)
                added.append(f.name)
        sub = self._submission(job)
        public = stress.run_for_submission(self.comp, sub)
        md = self.P["runs"] / sub / "stress_public.md"
        shutil.copyfile(md, work / "out" / "stress_public.md")
        (work / "out" / "stress_public.json").write_text(json.dumps(public, indent=1))
        ctx["notes"].append(f"stress tests added by this job: {added or 'none'}")
        ctx["sections"].append(("Stress tests", md.read_text()))
        return "ok" if public["tests"] and not any("error" in t for t in public["tests"]) and not public.get("spec_errors") else "failed"

    def kind_reveal(self, job, work, ctx):
        rows = referee.reveal_private(self.comp)
        (work / "out" / "private_scores.json").write_text(json.dumps(rows, indent=1))
        L = ["| submission | round | kind | public | private | private 90% interval | whole hold-out | whole 90% interval |",
             "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            iv, ia = r["private_interval_90"], r.get("all_interval_90")
            L.append(f"| {r['submission']} | {r['round']} | {r['kind']} | {r['public']:.5f} | "
                     f"{'' if r['private'] is None else format(r['private'], '.5f')} | "
                     f"{'' if not iv else f'{iv[0]:.4f} to {iv[1]:.4f}'} | "
                     f"{'' if r.get('all') is None else format(r['all'], '.5f')} | "
                     f"{'' if not ia else f'{ia[0]:.4f} to {ia[1]:.4f}'} |")
        for r in rows:                                  # other metrics and slices on the whole hold-out
            if r.get("all_reported"):
                L += ["", f"`{r['submission']}` on the whole hold-out ({r.get('all_rows'):,} rows"
                      + ("" if r.get("all_positives") is None else f", {r['all_positives']:,} positives") + "): "
                      + "; ".join(f"{k} {v:.5f}" for k, v in r["all_reported"].items() if v is not None)]
            if r.get("all_per_class"):
                L += ["", "  recall by class: " + "; ".join(
                    f"{c} {'n/a' if v['recall'] is None else format(v['recall'], '.3f')} (n={v['rows']})"
                    for c, v in r["all_per_class"].items())]
            for col, table in (r.get("all_slices") or {}).items():
                if r.get("all_positives") is None:
                    L += ["", f"  by `{col}` (rows; metric inside the value): " + "; ".join(
                        f"{v}: {t['rows']}" + ("" if t["primary"] is None else f", {t['primary']:.4f}") for v, t in table.items())]
                    continue
                L += ["", f"  by `{col}` (positives / rows; positives above the overall threshold; negatives above it):"]
                L += [f"  - {v}: {t['positives']}/{t['rows']}; "
                      f"{'n/a' if t.get('recall_at_overall_threshold') is None else format(t['recall_at_overall_threshold'], '.4f')}; "
                      f"{'n/a' if t.get('fpr_at_overall_threshold') is None else format(t['fpr_at_overall_threshold'], '.4f')}"
                      + ("" if t["primary"] is None else f"; metric inside the value {t['primary']:.4f}")
                      for v, t in table.items()]
        ctx["sections"].append(("Private half of the hold-out (final stage)", "\n".join(L)))
        try:                                            # paired comparisons: extra information, never fatal
            table = referee.reveal_paired(self.comp)
            (work / "out" / "paired_comparisons.json").write_text(json.dumps(table, indent=1))
            names = list(table)
            T = ["Share of bootstrap resamples in which the row model beats the column model "
                 "(private half / whole hold-out). A gain counts at "
                 f"{float(config.load(self.comp)['significance']['win_share']):.0%}.", "",
                 "| | " + " | ".join(f"`{n}`" for n in names) + " |", "|---|" + "---|" * len(names)]
            for a_ in names:
                cells = []
                for b_ in names:
                    v = table[a_].get(b_, {})
                    cells.append("" if a_ == b_ else "/".join("n/a" if v.get(h) is None else f"{v[h]:.0%}" for h in ("private", "all")))
                T.append(f"| `{a_}` | " + " | ".join(cells) + " |")
            ctx["sections"].append(("Paired comparisons (final stage)", "\n".join(T)))
        except Exception as e:
            ctx["notes"].append(f"paired comparisons could not be computed: {type(e).__name__}: {e}")
        return "ok"

    def kind_test_predictions(self, job, work, ctx):
        """Train a scored model's exact code on every labeled row and predict the test file.
        Used during the run (for example to score a round's model outside this kit). It reveals
        nothing about the private half of the hold-out and changes no score."""
        sub = self._submission(job)
        try:
            out, summary = final.final(self.comp, sub, where="test_predictions_dir")
        except referee.Rejected as e:
            ctx["notes"].append(f"training on all labeled rows failed: {e}")
            ctx["sections"].append(("Log (last lines)", "```\n" + jobs.tail(self.P["test_predictions_dir"] / sub / "final.log") + "\n```"))
            return "failed"
        atomic_write(self.P["test_predictions_dir"] / sub / "READY", _now())      # written last: the file is complete
        (work / "out" / "test_predictions_summary.json").write_text(json.dumps(summary, indent=1))
        ctx["sections"].append(("Test predictions of a scored model", "```json\n" + json.dumps(summary, indent=1) + "\n```\n\n"
                                f"The predictions file stays on the executor: `{summary['predictions_file']}`. "
                                "No hold-out score was computed or revealed by this job."))
        return "ok"

    def kind_final(self, job, work, ctx):
        sub = self._submission(job)
        try:
            out, summary = final.final(self.comp, sub)
        except referee.Rejected as e:
            ctx["notes"].append(f"final training failed: {e}")
            ctx["sections"].append(("Final log (last lines)", "```\n" + jobs.tail(self.P["final_dir"] / sub / "final.log") + "\n```"))
            return "failed"
        atomic_write(self.P["final_dir"] / sub / "READY", _now())
        (work / "out" / "final_summary.json").write_text(json.dumps(summary, indent=1))
        ctx["sections"].append(("Final model", "```json\n" + json.dumps(summary, indent=1) + "\n```\n\n"
                                f"The predictions file stays on the executor: `{summary['predictions_file']}`."))
        return self.kind_reveal(job, work, ctx)

    # ---------- reports
    def write_report(self, jid, job, status, notes, t0, ctx=None, work=None):
        ctx = ctx or {"steps": [], "sections": [], "fix": None, "summary": None}
        L = [f"# Report {jid}: {job.get('title', '')}", "", f"- status: **{status}**",
             f"- kind: {job.get('kind')}; round: {job.get('round')}",
             f"- finished: {_now()}; duration: {time.time() - t0:.0f}s", f"- executor version: {VERSION}",
             f"- libraries: {machine.versions_line()}"]
        L += [f"- note: {n}" for n in notes]
        if ctx["steps"]:
            L += ["", "## Steps", "", "| step | result | seconds | repair attempts |", "|---|---|---|---|"]
            for s in ctx["steps"]:
                result = "ok" if s["exit"] == 0 else (f"time limit of {s['timeout_minutes']:g} min reached"
                                                      if s["exit"] is None else f"failed (exit {s['exit']})")
                L.append(f"| {s['name']} | {result} | {s['seconds']} | {s.get('repair_attempts', 0)} |")
        if ctx.get("summary"):
            L += ["", "## Executor's summary", "", ctx["summary"]]
        for title, text in ctx["sections"]:
            L += ["", f"## {title}", "", text]
        if ctx.get("fix"):
            L += ["", "## Changes the executor made to the job's code", "",
                  "Computed by the executor from the files, not reported by the model.", "", "```diff", ctx["fix"], "```"]
        files = self._pack_outputs(jid, work) if work else []
        if files:
            L += ["", f"## Output files (in {jid}_outputs.zip)", ""] + [f"- {n} ({sz:,} bytes)" for n, sz in files]
        atomic_write(self.shared / "reports" / f"{jid}_report.md", self._public_text("\n".join(L) + "\n"))
        self.state["jobs"][jid] = {"status": "done", "result": status, "finished": _now()}
        self._save_state()

    def _public_text(self, text):
        """Reports go to a shared folder and later into a record: local folder names are replaced."""
        for path, name in ((str(self.comp), "<competition>"), (str(config.ROOT), "<kit>"),
                           (str(Path.home()), "~")):
            if len(path) > 3:
                text = text.replace(path, name)
        return text

    def _pack_outputs(self, jid, work):
        out, files, total = work / "out", [], 0
        if not out.is_dir():
            return files
        tmp = self.shared / "reports" / f"{jid}_outputs.zip.part"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob("*")):
                if not f.is_file():
                    continue
                size, rel = f.stat().st_size, str(f.relative_to(out))
                parts = set(f.relative_to(out).parts[:-1])
                if (f.suffix.lower() not in OUTPUT_TYPES or size > MAX_OUTPUT_FILE or total + size > MAX_OUTPUT_TOTAL
                        or parts & SKIP_OUTPUT_DIRS or (f.suffix.lower() == ".csv" and size > MAX_OUTPUT_CSV)):
                    files.append((rel + "  [left on the executor: type, size or temporary folder]", size))
                    continue
                z.write(f, rel)
                files.append((rel, size))
                total += size
        os.replace(tmp, self.shared / "reports" / f"{jid}_outputs.zip")
        return files

    # ---------- main loop
    def run(self, once=False):
        problems = self.check_layout()
        if problems:
            for p in problems:
                self.say("FAIL  " + p)
            return 1
        self.say(f"executor {VERSION} for '{self.comp.name}'. Shared folder: {self.shared}. Ctrl+C stops it.")
        self.say("model for repairs and summaries: " + ("on" if self.use_llm and llm.find() else "off"))
        gpu = machine.gpu()
        self.say("GPU: " + (f"{gpu.get('name')} ({gpu.get('memory_gb')} GB)" if gpu.get("cuda") else "none found"))
        self.say(f"models folder: {config.models_root()}")
        threading.Thread(target=self._beat_forever, daemon=True).start()
        self.beat("started", force=True)
        while True:
            try:
                cmd = self.command()
                if cmd == "stop":
                    self.beat("stopped", force=True)
                    self.say("stop requested (control/command.txt). The executor exits.")
                    return 0
                if cmd == "pause":
                    self.note("paused (control/command.txt says pause)")
                    self.beat("paused")
                elif not (self.do_profile() and self.do_spec()):   # do_spec also picks up later spec updates
                    self.beat("setup")
                else:
                    todo = self.pending()
                    self.beat("jobs")
                    for jid, f in todo:
                        if self.ready(jid, f):
                            from .local_lock import lock
                            with lock("ARENA_JOB_LOCK"):
                                self.run_job(jid, f)
                            break
                    else:
                        self.note("waiting for jobs" if not todo else f"{len(todo)} job file(s) still arriving")
            except KeyboardInterrupt:
                self.beat("stopped", force=True)
                self.say("stopped by the operator")
                return 0
            except Exception as e:                        # the loop itself must survive anything
                self.note(f"loop error (will retry): {type(e).__name__}: {e}")
            if once:
                return 0
            time.sleep(self.poll)
