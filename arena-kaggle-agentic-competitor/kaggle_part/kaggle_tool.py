"""The Kaggle part: prepares a competition's two files for the core, and sends the
core's test predictions to Kaggle. The core never imports this file.

Commands (through kaggle.sh):
  check                              is the kaggle command installed and signed in?
  list [--search TEXT]               competitions open now
  prepare SLUG --name NAME           download the files and create the competition for the core
  adopt SLUG --name NAME             register a competition that was created from local files
  approve NAME [--max N] [--per-day N]   the operator's standing yes for the watcher
  revoke NAME                        take the standing yes back
  watch NAME                         submit each new predictions file by itself (needs approve)
  submit NAME [--file F]             one submission by hand, after a typed yes
  status NAME                        submissions, scores and leaderboard position
Code competitions (the submission is a notebook; see notebook.py):
  notebook NAME --output-file F      build the inference notebook and its bundle, and prove them on this machine
  adopt SLUG --name NAME --notebook-output F   the watcher then uploads, runs and submits the notebook by itself (upload.py)
  notebook-test NAME                 run the last built notebook's code on this machine again
  record NAME --model ID --public-score X    the score of a notebook that was submitted by hand
"""
import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(os.environ.get("ARENA_KAGGLE_HOME") or Path(__file__).resolve().parent)   # state, outbox, downloads
STATE = HERE / "state"
COMPETITIONS = Path(os.environ.get("ARENA_COMPETITIONS") or ROOT / "competitions").expanduser()
DEFAULT_CAP = 8            # submissions per competition under a standing yes
DEFAULT_PER_DAY = 3        # per UTC day (Kaggle's own daily limit is usually 5)
TOKEN_HELP = ("\n      Fix: sign in once with   bash kaggle_part/kaggle.sh login   (opens a browser),"
              "\n      or create a token at https://www.kaggle.com/settings/api and save it as ~/.kaggle/access_token"
              "\n      (an older kaggle.json in ~/.kaggle/ also works).")


class KaggleError(Exception):
    pass


def _exe():
    if os.environ.get("ARENA_KAGGLE_EXE_PATH"):
        return [os.environ["ARENA_KAGGLE_EXE_PATH"]]
    forced = os.environ.get("ARENA_KAGGLE_EXE")            # tests replace the kaggle command
    if forced:
        return forced.split()
    exe = Path(sys.executable).parent / "kaggle"
    if exe.exists():
        return [str(exe)]
    return [shutil.which("kaggle")] if shutil.which("kaggle") else [sys.executable, "-m", "kaggle"]


def kit_version():
    try:
        return next(ln.split('"')[1] for ln in (ROOT / "core" / "arena" / "executor.py").read_text().splitlines()
                    if ln.startswith("VERSION"))
    except (OSError, StopIteration):
        return "?"


def kaggle(*args, check=True, timeout=1800):
    # Operator revocation is visible immediately even during a long watcher step.
    marker = os.environ.get("ARENA_REVOKE_MARKER")
    if os.environ.get("ARENA_WATCHER") == "1" and marker and Path(marker).exists() and tuple(args[:2]) in {
        ("competitions", "submit"), ("datasets", "create"), ("datasets", "version"), ("kernels", "push")
    }:
        raise KaggleError("standing approval revoked; no new remote write")
    try:
        r = subprocess.run(_exe() + list(args), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        if check:
            raise KaggleError(f"kaggle {' '.join(args[:2])} did not answer within {timeout}s")
        return subprocess.CompletedProcess(args, 1, "", "timeout")
    if check and r.returncode != 0:
        msg = (r.stdout + r.stderr).strip()[-700:]
        low, hint = msg.lower(), ""
        if "no module named" in low:
            hint = f"\n      Fix: {sys.executable} -m pip install kaggle six"
        elif "authentication required" in low or "401" in msg or "unauthorized" in low or "credentials" in low:
            hint = TOKEN_HELP
        elif "403" in msg or "forbidden" in low:
            hint = ("\n      Fix: open the competition page in a browser and accept its rules "
                    "(Join Competition, or Late Submission for a finished one).")
        elif "404" in msg or "not found" in low:
            hint = "\n      Fix: check the competition's short name (the last part of its page address)."
        elif "429" in msg or "too many" in low or "limit" in low:
            hint = "\n      Kaggle's submission limit for today may be used up; it resets at midnight UTC."
        raise KaggleError(f"kaggle {' '.join(args[:3])} failed:\n      {msg}{hint}")
    return r


def _fail(text):
    sys.exit("FAIL  " + str(text))


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------- state
def _state_file(name):
    return STATE / f"{name}.json"


def _load(name):
    f = _state_file(name)
    if not f.exists():
        _fail(f"'{name}' is not known to the Kaggle part. Run one of:\n"
              f"      bash kaggle_part/kaggle.sh prepare <kaggle-short-name> --name {name}\n"
              f"      bash kaggle_part/kaggle.sh adopt <kaggle-short-name> --name {name}")
    st = json.loads(f.read_text())
    st.setdefault("submissions", [])
    st.setdefault("standing", {"approved": False})
    st.setdefault("max_submissions", DEFAULT_CAP)
    st.setdefault("per_day", DEFAULT_PER_DAY)
    return st


def _save(name, st):
    STATE.mkdir(exist_ok=True)
    tmp = _state_file(name).with_suffix(".json.part")
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, _state_file(name))


def _shared(name):
    root = Path(os.environ.get("ARENA_SHARED") or ROOT / "shared").expanduser()
    return root / name / "kaggle"


def _atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text)
    os.replace(tmp, path)


def _find(folder: Path, wanted):
    wanted = [w.lower() for w in ([wanted] if isinstance(wanted, str) else wanted)]
    hits = sorted((f for f in folder.rglob("*.csv") if f.name.lower() in wanted), key=lambda f: len(f.parts))
    return hits[0] if hits else None


def _header(path):
    with open(path, newline="") as fh:
        return next(csv.reader(fh))


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- commands: check, login, list
def cmd_check(a):
    try:
        import six  # noqa: F401
    except ImportError:
        _fail("the Python module 'six' is missing\n      What failed: the kaggle command needs it but does not always install it"
              f"\n      Fix: {sys.executable} -m pip install six")
    try:
        r = subprocess.run(_exe() + ["--version"], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise OSError((r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "no output")
    except (OSError, subprocess.TimeoutExpired) as e:
        _fail(f"the kaggle command does not run\n      What failed: {e}"
              f"\n      Fix: {sys.executable} -m pip install kaggle six")
    print(f"PASS  {r.stdout.strip()}")
    # Use the common CLI syntax supported by both legacy and modern Kaggle clients.
    r = kaggle("competitions", "list", check=False, timeout=120)
    if r.returncode != 0:
        why = (r.stderr.strip() or r.stdout.strip() or "no diagnostic output")[-700:]
        low = why.lower()
        auth = any(x in low for x in ("authentication required", "unauthorized", "401 client error",
                                      "401 unauthorized", "could not find kaggle.json", "missing credentials",
                                      "not authenticated", "no api token"))
        if auth:
            _fail(f"Kaggle authentication failed\n      Executable: {_exe()[0]}\n      What failed: {why}" + TOKEN_HELP)
        _fail(f"Kaggle competition-list check failed (exit {r.returncode}); authentication not established."
              f"\n      Executable: {_exe()[0]}\n      What failed: {why}"
              "\n      Fix: run the same executable with 'competitions list' to diagnose. No reinstall required for this check.")
    print("PASS  signed in to Kaggle")


def cmd_login(a):
    sys.exit(subprocess.call(_exe() + ["auth", "login"]))


def cmd_list(a):
    args = ["competitions", "list", "--csv"]
    if a.search:
        args += ["-s", a.search]
    try:
        out = kaggle(*args, timeout=180).stdout
    except KaggleError as e:
        _fail(e)
    rows = list(csv.DictReader(io.StringIO(out)))
    if not rows:
        print("no competitions found")
        return
    for r in rows:
        ref = (r.get("ref") or "").rstrip("/").split("/")[-1]
        print(f"{ref:45s} deadline {str(r.get('deadline', ''))[:10]}  {r.get('category', '')}  teams {r.get('teamCount', '')}")
    print("\nThe first word of a line is the short name to use with: prepare <short-name> --name <name>")


# ---------------------------------------------------------------- commands: prepare, adopt
def cmd_prepare(a):
    dl = HERE / "downloads" / a.slug
    dl.mkdir(parents=True, exist_ok=True)
    if not any(dl.rglob("*.csv")):
        print(f"downloading the files of {a.slug} ...")
        try:
            kaggle("competitions", "download", a.slug, "-p", str(dl))
        except KaggleError as e:
            _fail(e)
        for z in dl.glob("*.zip"):
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dl)
    train, test = _find(dl, "train.csv"), _find(dl, "test.csv")
    sample = _find(dl, ["sample_submission.csv", "samplesubmission.csv", "sample_submissions.csv"])
    if not train or not test:
        names = sorted(f.name for f in dl.rglob("*") if f.is_file())
        _fail(f"train.csv and test.csv were not both found in {dl}. Files there: {names}\n"
              "      This competition's layout is not the two-file layout the core expects.")
    r = subprocess.run(["bash", str(ROOT / "arena.sh"), "new", a.name, "--train", str(train), "--test", str(test)],
                       capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0 and "already exists" not in (r.stdout + r.stderr):
        _fail(f"could not create the competition: {(r.stdout + r.stderr).strip()[-500:]}")
    old = json.loads(_state_file(a.name).read_text()) if _state_file(a.name).exists() else {}
    st = {"slug": a.slug, "name": a.name, "max_submissions": a.max_submissions, "per_day": DEFAULT_PER_DAY,
          "sample_submission": str(sample) if sample else None,
          "submission_header": _header(sample) if sample else None, "top_k": a.top_k,
          "standing": old.get("standing", {"approved": False}), "submissions": old.get("submissions", [])}
    _save(a.name, st)
    _write_brief(a.name, st, train, test, sample)
    print(f"PASS  prepared '{a.name}' from the Kaggle competition '{a.slug}'")
    print(f"      Kaggle wants a predictions file with the header {st['submission_header']}")
    print(f"      A note for the orchestrator was written to {_shared(a.name) / 'kaggle_brief.md'}")
    print(f"Next:  bash arena.sh run {a.name}")


def _write_brief(name, st, train=None, test=None, sample=None):
    L = [f"# Kaggle brief for '{name}' (written by the Kaggle part, for the orchestrator only)", "",
         f"- Kaggle competition: `{st['slug']}` (https://www.kaggle.com/competitions/{st['slug']})",
         f"- Predictions file header that Kaggle wants: `{st.get('submission_header')}`"]
    if sample:
        with open(sample, newline="") as fh:
            rows = [r for _, r in zip(range(4), csv.reader(fh))]
        L.append(f"- First lines of Kaggle's sample submission: `{rows}`")
        L.append("  (whole numbers in the second column usually mean class labels are expected; "
                 "decimals mean probabilities)")
    if train and test:
        L.append(f"- Files: train {Path(train).name} ({Path(train).stat().st_size / 1e6:.1f} MB), "
                 f"test {Path(test).name} ({Path(test).stat().st_size / 1e6:.1f} MB)")
    L += ["- The metric and the rules are on the competition page (Overview > Evaluation). The operator pastes them "
          "at kick-off; this tool cannot read them.",
          "- Web access for the roles: no (a public competition: solutions of others are on the web)."]
    try:
        _atomic(_shared(name) / "kaggle_brief.md", "\n".join(L) + "\n")
    except OSError as e:
        print(f"note: could not write the brief into the shared folder ({e})")


def cmd_adopt(a):
    comp = COMPETITIONS / a.name
    if not comp.is_dir():
        _fail(f"there is no competition folder {comp}. Create it first with arena.sh new, or use prepare.")
    sample = Path(a.sample_submission).expanduser() if a.sample_submission else None
    if sample and not sample.exists():
        _fail(f"sample submission not found: {sample}")
    old = json.loads(_state_file(a.name).read_text()) if _state_file(a.name).exists() else {}
    st = {"slug": a.slug, "name": a.name, "max_submissions": a.max_submissions, "per_day": DEFAULT_PER_DAY,
          "sample_submission": str(sample) if sample else None,
          "submission_header": _header(sample) if sample else None, "top_k": a.top_k,
          "standing": old.get("standing", {"approved": False}), "submissions": old.get("submissions", []),
          "base_datasets": old.get("base_datasets", {}), "notebook": old.get("notebook")}
    if a.notebook_output:                                  # a code competition: the watcher uploads and submits the notebook
        st["notebook"] = {"output_file": a.notebook_output, "columns": a.notebook_columns, "class_prefix": a.class_prefix,
                          "user": a.kaggle_user}
        import upload
        try:
            who = upload.user(sys.modules[__name__], st)
        except KaggleError as e:
            _fail(e)
        st["notebook"]["user"] = who
    _save(a.name, st)
    _write_brief(a.name, st, sample=sample)
    _publish(a.name, st)
    print(f"PASS  '{a.name}' is now linked to the Kaggle competition '{a.slug}'"
          + (f" (a code competition: the watcher uploads and submits the notebook as the Kaggle user '{who}')" if a.notebook_output
             else "" if sample else " (no sample submission given: files are sent as the core wrote them)"))


# ---------------------------------------------------------------- the standing yes
def cmd_approve(a):
    st = _load(a.name)
    st["max_submissions"], st["per_day"] = int(a.max), int(a.per_day)
    sent = sum(1 for s in st["submissions"] if s.get("sent") or s.get("submit_attempted"))
    print(f"Standing approval for '{a.name}' (Kaggle competition {st['slug']}):")
    print("  - the watcher submits, without asking again, the test predictions of each round's scored model")
    print("    and of the final model, as the core writes them;")
    if st.get("notebook"):
        print("  - this is a code competition: for each of those models it uploads the model as a private dataset to")
        print(f"    your Kaggle account ('{st['notebook'].get('user')}'), pushes a private notebook (internet off) and submits it;")
    print(f"  - at most {st['max_submissions']} submissions in all ({sent} already sent), at most {st['per_day']} per UTC day;")
    print("  - every submission is listed in kaggle_part/state and in the shared folder;")
    print(f"  - take it back any time with:  bash kaggle_part/kaggle.sh revoke {a.name}")
    if input("Type yes to give this standing approval: ").strip().lower() != "yes":
        print("Not approved.")
        return
    st["standing"] = {"approved": True, "at": _now(), "by": "the operator, typed yes at the laptop"}
    _save(a.name, st)
    marker = os.environ.get("ARENA_REVOKE_MARKER")
    if marker:
        Path(marker).unlink(missing_ok=True)
    _publish(a.name, st)
    print("PASS  standing approval recorded. Start the watcher:  bash kaggle_part/kaggle.sh watch " + a.name)


def cmd_revoke(a):
    st = _load(a.name)
    st["standing"] = {"approved": False, "revoked_at": _now()}
    _save(a.name, st)
    _publish(a.name, st)
    print("PASS  standing approval taken back; the watcher will submit nothing more.")


# ---------------------------------------------------------------- building and sending one file
def _candidates(name):
    """Prediction files the core has finished, oldest first: [(kind, submission id, path)]."""
    comp, out = COMPETITIONS / name, []
    for kind, folder in (("round", "test_predictions"), ("final", "final")):
        for d in sorted((comp / folder).glob("*")) if (comp / folder).is_dir() else []:
            f = d / "predictions.csv"
            if f.exists() and (d / "READY").exists():
                out.append((kind, d.name, f))
    return sorted(out, key=lambda t: t[2].stat().st_mtime)


def _build(name, st, src, n):
    """Writes the file for Kaggle from the core's predictions: Kaggle's header and row order."""
    with open(src, newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        raise KaggleError(f"{src} has no rows")
    head, body = rows[0], rows[1:]
    want = st.get("submission_header") or head
    if any(len(r) != len(head) for r in body):
        raise KaggleError(f"{src} has rows of unequal length")
    if len(head) > 2:                                          # one probability per class
        body = _class_columns(head, body, want, st.get("top_k"))
    elif len(head) != len(want):
        raise KaggleError(f"the predictions have the columns {head}, Kaggle wants {want}")
    if any(v.strip() == "" or v.strip().lower() in ("nan", "inf", "-inf") for r in body for v in r[1:]):
        raise KaggleError(f"{src} holds empty or non-finite predictions")
    if st.get("sample_submission") and Path(st["sample_submission"]).exists():
        with open(st["sample_submission"], newline="") as fh:
            ids = [r[0] for r in list(csv.reader(fh))[1:]]
        mine = {r[0]: r for r in body}
        if len(mine) != len(body):
            raise KaggleError("the predictions repeat an id")
        if len(ids) != len(body) or set(ids) != set(mine):
            raise KaggleError(f"the ids do not match Kaggle's sample submission ({len(body):,} rows against {len(ids):,})")
        body = [mine[i] for i in ids]
    out = HERE / "outbox" / f"{name}_submission_{n}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(want)
        w.writerows(body)
    return out, len(body), want


def _class_columns(head, body, want, top_k):
    """Predictions with one probability per class -> rows in the form Kaggle wants: its class columns in its
    order (a column may carry a prefix, as in Status_C for the class C), or the top_k most probable classes in one cell."""
    classes = head[1:]
    if len(want) == 2:
        if not top_k:
            raise KaggleError(f"the predictions hold one probability per class ({len(classes)} classes) and Kaggle wants the two "
                              f"columns {want}.\n      Fix: if the competition wants the most probable classes in one cell, link it "
                              "again with the number, for example:  adopt <short-name> --name <name> --sample-submission <file> --top-k 3")
        out = []
        for r in body:
            order = sorted(range(len(classes)), key=lambda i: -float(r[1 + i]))      # stable: ties keep the file's order
            out.append([r[0], " ".join(classes[i] for i in order[:int(top_k)])])
        return out
    place = []
    for col in want[1:]:
        hits = ([i for i, c in enumerate(classes) if col == c] or [i for i, c in enumerate(classes) if col.endswith("_" + c)]
                or [i for i, c in enumerate(classes) if col.endswith(c)])
        if len(hits) != 1:
            raise KaggleError(f"Kaggle's column '{col}' matches {len(hits)} of the classes {classes}; Kaggle wants {want}")
        place.append(hits[0])
    if len(want) != len(head) or len(set(place)) != len(place):
        raise KaggleError(f"the classes {classes} do not match Kaggle's columns {want[1:]} one to one")
    return [[r[0]] + [r[1 + i] for i in place] for r in body]


def _today_count(st):
    day = _now()[:10]
    return sum(1 for s in st["submissions"] if (s.get("sent") or s.get("submit_attempted")) and str(s.get("time", ""))[:10] == day)


def _send(name, st, src, message, kind, sub_id):
    n = len(st["submissions"]) + 1
    entry = {"n": n, "sent": False, "time": _now(), "kind": kind, "model": sub_id, "file": None, "source": str(src),
             "source_sha256": _sha(src), "rows": None, "message": message, "public_score": None, "private_score": None,
             "status": "sending"}
    st["submissions"].append(entry)
    _save(name, st)                                        # recorded before the call: never sent twice
    try:
        out, rows, head = _build(name, st, src, n)
    except KaggleError as e:
        entry.update(status="failed", error=str(e)[-500:])
        _save(name, st)
        raise
    entry.update(file=str(out), rows=rows, submit_attempted=True)
    _save(name, st)
    try:
        kaggle("competitions", "submit", st["slug"], "-f", str(out), "-m", message)
    except KaggleError as e:
        entry.update(status="submission uncertain: check Kaggle before manual retry", error=str(e)[-500:])
        _save(name, st)
        raise
    entry.update(sent=True, status="sent, waiting for the score")
    _save(name, st)
    return entry


def _refresh(name, st):
    """Fills in scores of sent submissions and the leaderboard position. Never raises."""
    waiting = [s for s in st["submissions"] if s.get("sent") or s.get("submit_attempted")]
    if not waiting:
        return
    try:
        r = kaggle("competitions", "submissions", st["slug"], "--csv", check=False, timeout=180)
        if r.returncode == 0 and r.stdout.strip():
            rows = list(csv.DictReader(io.StringIO(r.stdout)))
            for s in waiting:
                hit = next((x for x in rows if (x.get("description") or "").strip() == s["message"].strip()), None)
                if hit:
                    s["sent"] = True
                    if s.get("status", "").startswith(("needs one click", "submission uncertain", "sending")):
                        s["status"] = "sent, waiting for the score"
                    status = (hit.get("status") or "").lower()
                    if "complete" in status:
                        s["public_score"], s["private_score"] = hit.get("publicScore") or None, hit.get("privateScore") or None
                        s["status"] = "scored"
                    elif "error" in status or "fail" in status:
                        s["status"] = "kaggle reports an error: " + (hit.get("errorDescription") or status)
        _leaderboard(name, st)
        for d in st["submissions"]:
            if d.get("duplicate_of"):
                first = next((x for x in st["submissions"] if x.get("n") == d["duplicate_of"]), None)
                if first:
                    d["public_score"], d["private_score"] = first.get("public_score"), first.get("private_score")
                    d["leaderboard"] = first.get("leaderboard")
    except Exception as e:                                 # extra information only
        st["last_refresh_error"] = f"{type(e).__name__}: {e}"[:300]
    _save(name, st)


def _leaderboard(name, st):
    scored = [s for s in st["submissions"] if s.get("public_score") not in (None, "")]
    if not scored:
        return
    tmp = HERE / "downloads" / f"_leaderboard_{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    r = kaggle("competitions", "leaderboard", st["slug"], "--download", "-p", str(tmp), check=False, timeout=300)
    if r.returncode != 0:
        return
    for z in tmp.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(tmp)
    files = list(tmp.rglob("*.csv"))
    if not files:
        return
    with open(files[0], newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    col = next((c for c in (rows[0] if rows else {}) if c.lower() == "score"), None)
    vals = []
    for x in rows:
        try:
            vals.append(float(x[col]))
        except (TypeError, ValueError, KeyError):
            pass
    if len(vals) < 2:
        return
    higher_better = vals[0] >= vals[-1]                   # the file is sorted best first
    for s in scored:
        try:
            v = float(s["public_score"])
        except ValueError:
            continue
        better = sum(1 for t in vals if (t > v if higher_better else t < v))
        s["leaderboard"] = {"teams": len(vals), "place": better + 1, "top_percent": round(100 * (better + 1) / len(vals), 1),
                            "best_score": vals[0], "higher_is_better": higher_better, "at": _now()}
    shutil.rmtree(tmp, ignore_errors=True)


def _publish(name, st):
    """A copy for the orchestrator in the shared folder. The roles (grandmaster, auditor) never see it."""
    L = [f"# Kaggle submissions of '{name}' (for the orchestrator and the operator only)", "",
         f"Competition `{st['slug']}`. Updated {_now()}. Standing approval: "
         f"{'yes' if st['standing'].get('approved') else 'no'}; cap {st['max_submissions']}, {st['per_day']} per day.", "",
         "**These scores are hidden from the grandmaster and the auditor.** They never go into a brief, a prompt, "
         "a findings file or any file in `team/` or `audit/`.", "",
         "| # | time (UTC) | kind | model | status | public score | private score | place | of teams | top % |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s in st["submissions"]:
        lb = s.get("leaderboard") or {}
        L.append(f"| {s.get('n', '')} | {s.get('time', '')} | {s.get('kind', '')} | `{s.get('model', '')}` | {s.get('status', '')} | "
                 f"{s.get('public_score') or ''} | {s.get('private_score') or ''} | {lb.get('place', '')} | "
                 f"{lb.get('teams', '')} | {lb.get('top_percent', '')} |")
    if not st["submissions"]:
        L.append("| | | | | no submissions yet | | | | | |")
    if st.get("last_refresh_error"):
        L += ["", f"Last refresh problem: {st['last_refresh_error']}"]
    try:
        _atomic(_shared(name) / "kaggle_submissions.md", "\n".join(L) + "\n")
        _atomic(_shared(name) / "kaggle_submissions.json", json.dumps(
            {"updated": _now(), "slug": st["slug"], "standing": st["standing"], "max_submissions": st["max_submissions"],
             "per_day": st["per_day"], "submissions": st["submissions"]}, indent=1))
    except OSError as e:
        print(f"{time.strftime('%H:%M:%S')}  note: cannot write into the shared folder ({e})")


# ---------------------------------------------------------------- commands: submit, watch, status
def cmd_submit(a):
    st = _load(a.name)
    sent = [s for s in st["submissions"] if s.get("sent") or s.get("submit_attempted")]
    if len(sent) >= int(st["max_submissions"]):
        _fail(f"the cap of {st['max_submissions']} submissions for '{a.name}' is used up "
              f"(raise it with: approve {a.name} --max N).")
    if st.get("notebook"):
        _fail("code competition: use notebook, not a CSV submission")
    if _today_count(st) >= int(st["per_day"]):
        _fail("daily submission cap used up")
    if a.file:
        kind, sub_id, src = "by hand", Path(a.file).resolve().parent.name, Path(a.file).expanduser()
    else:
        cands = [c for c in _candidates(a.name) if c[0] == "final"] or _candidates(a.name)
        if not cands:
            _fail(f"no finished predictions for '{a.name}' yet (the core writes them in its final stage).")
        kind, sub_id, src = cands[-1]
    if not src.exists():
        _fail(f"file not found: {src}")
    if any(x.get("source_sha256") == _sha(src) and x.get("status") != "failed" for x in st["submissions"]):
        _fail("identical predictions already sent or attempted; reconcile Kaggle before retry")
    message = a.message or f"{os.environ.get('ARENA_REMOTE_PREFIX', 'arena')} {kind} model {sub_id}"
    try:
        out, rows, head = _build(a.name, st, src, len(st["submissions"]) + 1)
    except KaggleError as e:
        _fail(e)
    print(f"Competition: {st['slug']}\nFile:        {out}  ({rows:,} rows, header {head})\nFrom:        {src}")
    print(f"Submission:  {len(sent) + 1} of at most {st['max_submissions']}\nMessage:     {message}")
    if input("Type yes to submit to Kaggle: ").strip().lower() != "yes":
        print("Not submitted.")
        return
    try:
        entry = _send(a.name, st, src, message, kind, sub_id)
    except KaggleError as e:
        _publish(a.name, st)
        _fail(e)
    print("PASS  submitted. Waiting for the score ...")
    for _ in range(18):
        time.sleep(float(os.environ.get("ARENA_KAGGLE_WAIT", "10")))
        _refresh(a.name, st)
        if entry.get("status") != "sent, waiting for the score":
            break
    _publish(a.name, st)
    print(f"      status: {entry['status']}; public {entry.get('public_score')}, private {entry.get('private_score')}"
          + (f"; place {entry['leaderboard']['place']} of {entry['leaderboard']['teams']}" if entry.get("leaderboard") else ""))


def _watch_once(name, say):
    st = _load(name)
    marker = os.environ.get("ARENA_REVOKE_MARKER")
    if marker and Path(marker).exists() and st["standing"].get("approved"):
        st["standing"] = {"approved": False, "revoked_at": _now()}
        _save(name, st)
    code = bool(st.get("notebook"))                       # a code competition: the notebook is uploaded and submitted
    if code:
        import upload
    busy = next((s for s in st["submissions"] if str(s.get("status", "")).startswith("notebook: ")), None) if code else None
    if busy and st["standing"].get("approved"):
        # An uncertain attempted submission reserves its quota; do not advance another at the cap.
        reserved = sum(1 for x in st["submissions"] if x.get("sent") or x.get("submit_attempted"))
        if busy.get("stage") == "ran" and not busy.get("submit_attempted") and (reserved >= int(st["max_submissions"]) or _today_count(st) >= int(st["per_day"])):
            say("notebook ready; waiting for submission quota")
        else:
            upload.advance(sys.modules[__name__], name, st, busy, say)      # one step per pass; the next model waits
    done = {s.get("source_sha256") for s in st["submissions"] if s.get("status") != "failed"}
    failed = {}
    for s in st["submissions"]:
        if s.get("status") == "failed":
            failed[s.get("source_sha256")] = failed.get(s.get("source_sha256"), 0) + 1
    sent = sum(1 for s in st["submissions"] if s.get("sent") or s.get("submit_attempted"))
    known = {(x.get("kind"), x.get("model")) for x in st["submissions"]}
    for kind, sub_id, src in ([] if busy else _candidates(name)):
        # A code competition's test file holds a few example rows, so equal predictions do not mean an equal model:
        # there a model is known by its id.
        sha = "model:" + sub_id if code else _sha(src)
        if failed.get(sha, 0) >= (1 if code else 3):      # the steps of a notebook are retried inside its one entry
            continue
        if sha in done:
            if (kind, sub_id) not in known:              # another model with exactly the same predictions
                first = next(x for x in st["submissions"] if x.get("source_sha256") == sha and x.get("status") != "failed")
                st["submissions"].append({
                    "n": len(st["submissions"]) + 1, "sent": False, "time": _now(), "kind": kind, "model": sub_id,
                    "source": str(src), "source_sha256": sha, "message": first.get("message"), "duplicate_of": first.get("n"),
                    "status": f"same predictions as submission {first.get('n')} ({first.get('model')}); not sent again",
                    "public_score": first.get("public_score"), "private_score": first.get("private_score"),
                    "leaderboard": first.get("leaderboard"), "announced": True})
                known.add((kind, sub_id))
                _save(name, st)
                say(f"{sub_id}: same predictions as {first.get('model')}; not submitted again")
            continue
        if not st["standing"].get("approved"):
            say(f"{sub_id}: predictions are ready, but there is no standing approval "
                f"(give it with: bash kaggle_part/kaggle.sh approve {name})")
            break
        if sent >= int(st["max_submissions"]):
            say(f"{sub_id}: not submitted, the cap of {st['max_submissions']} submissions is used up")
            break
        if _today_count(st) >= int(st["per_day"]):
            say(f"{sub_id}: waits until tomorrow (UTC), {st['per_day']} submissions were sent today")
            break
        message = f"{os.environ.get('ARENA_REMOTE_PREFIX', 'arena')} {kind} model {sub_id}"
        if code:
            upload.start(st, kind, sub_id, src, sha, _now())
            _save(name, st)
            say(f"{sub_id}: taken up ({kind}); the notebook is built, uploaded, run and submitted over the next passes")
            break
        try:
            _send(name, st, src, message, kind, sub_id)
            say(f"{sub_id}: submitted ({kind}); waiting for the score")
        except KaggleError as e:
            say(f"{sub_id}: submission failed (try {failed.get(sha, 0) + 1} of 3): {str(e).splitlines()[0]}")
        break                                              # one file per pass
    if any(s.get("status") == "sent, waiting for the score" or (s.get("submit_attempted") and not s.get("sent")) for s in st["submissions"]) or \
            time.time() - _watch_once.last_board > 1800:
        _refresh(name, st)
        _watch_once.last_board = time.time()
        for s in st["submissions"]:
            if s.get("status") == "scored" and not s.get("announced"):
                lb = s.get("leaderboard") or {}
                say(f"{s['model']}: Kaggle public score {s['public_score']}"
                    + (f", place {lb['place']} of {lb['teams']} (top {lb['top_percent']}%)" if lb else ""))
                s["announced"] = True
        _save(name, st)
    _publish(name, st)


_watch_once.last_board = 0.0


def cmd_watch(a):
    st = _load(a.name)
    last = [None]

    def say(text):
        if text != last[0]:
            print(f"{time.strftime('%H:%M:%S')}  {text}", flush=True)
            last[0] = text

    os.environ["ARENA_WATCHER"] = "1"
    print(f"Kaggle watcher for '{a.name}' (competition {st['slug']}). Standing approval: "
          f"{'yes' if st['standing'].get('approved') else 'NO (it will only wait)'}; cap {st['max_submissions']}, "
          f"{st['per_day']} per day. Ctrl+C stops it.", flush=True)
    while True:
        stop = os.environ.get("ARENA_WATCH_STOP")
        if stop and Path(stop).exists():
            print("watcher stopped by the operator", flush=True)
            return
        try:
            from arena.local_lock import lock
            with lock("ARENA_SUBMIT_LOCK"):
                _watch_once(a.name, say)
            _atomic(_shared(a.name) / "kaggle_watch_heartbeat.json", json.dumps({"time": _now(), "watching": a.name}))
        except KeyboardInterrupt:
            print("stopped by the operator")
            return
        except SystemExit:
            raise
        except Exception as e:                             # the watcher must survive anything
            say(f"watcher problem (will retry): {type(e).__name__}: {e}")
        if a.once:
            return
        try:
            time.sleep(a.poll)
        except KeyboardInterrupt:
            print("stopped by the operator")
            return


def cmd_status(a):
    st = _load(a.name)
    _refresh(a.name, st)
    _publish(a.name, st)
    print(f"{st['name']}: Kaggle competition {st['slug']}; standing approval "
          f"{'yes' if st['standing'].get('approved') else 'no'}; cap {st['max_submissions']}, {st['per_day']} per day")
    for s in st["submissions"]:
        lb = s.get("leaderboard") or {}
        print(f"  {s.get('n')}. {s.get('time')}  {s.get('kind')}  {s.get('model')}  {s.get('status')}  "
              f"public {s.get('public_score')}  private {s.get('private_score')}"
              + (f"  place {lb['place']} of {lb['teams']} (top {lb['top_percent']}%)" if lb else ""))
    if not st["submissions"]:
        print("  no submissions yet")


def main():
    ap = argparse.ArgumentParser(prog="kaggle.sh")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    sub.add_parser("login").set_defaults(fn=cmd_login)
    p = sub.add_parser("list"); p.add_argument("--search"); p.set_defaults(fn=cmd_list)
    p = sub.add_parser("prepare"); p.add_argument("slug"); p.add_argument("--name", required=True)
    p.add_argument("--top-k", type=int, help="the competition wants the k most probable classes in one cell (MAP@k)")
    p.add_argument("--max-submissions", type=int, default=DEFAULT_CAP); p.set_defaults(fn=cmd_prepare)
    p = sub.add_parser("adopt"); p.add_argument("slug"); p.add_argument("--name", required=True)
    p.add_argument("--sample-submission"); p.add_argument("--max-submissions", type=int, default=DEFAULT_CAP)
    p.add_argument("--top-k", type=int, help="the competition wants the k most probable classes in one cell (MAP@k)")
    p.add_argument("--notebook-output", help="a code competition: the file the notebook must write (for example submission.csv); "
                                             "the watcher then uploads, runs and submits the notebook by itself")
    p.add_argument("--notebook-columns", help="with --notebook-output: the column names Kaggle wants, as for the notebook command")
    p.add_argument("--class-prefix", default="", help="with --notebook-output, probabilities: text before each class name")
    p.add_argument("--kaggle-user", help="with --notebook-output: your Kaggle user name (found by itself when the token file names it)")
    p.set_defaults(fn=cmd_adopt)
    p = sub.add_parser("approve"); p.add_argument("name"); p.add_argument("--max", type=int, default=DEFAULT_CAP)
    p.add_argument("--per-day", type=int, default=DEFAULT_PER_DAY)
    p.set_defaults(fn=cmd_approve)
    p = sub.add_parser("revoke"); p.add_argument("name"); p.set_defaults(fn=cmd_revoke)
    p = sub.add_parser("watch"); p.add_argument("name"); p.add_argument("--poll", type=float, default=30)
    p.add_argument("--once", action="store_true"); p.set_defaults(fn=cmd_watch)
    p = sub.add_parser("submit"); p.add_argument("name"); p.add_argument("--file"); p.add_argument("--message")
    p.set_defaults(fn=cmd_submit)
    p = sub.add_parser("status"); p.add_argument("name"); p.set_defaults(fn=cmd_status)
    import notebook
    me = sys.modules[__name__]
    p = sub.add_parser("notebook"); p.add_argument("name"); p.add_argument("--submission")
    p.add_argument("--class-prefix", default="", help="probabilities: text put before each class name in the column names")
    p.add_argument("--top-k", type=int, help="probabilities: write the k most probable classes into one cell instead")
    p.add_argument("--output-file", required=True, help="the file the competition wants, for example submission.parquet")
    p.add_argument("--columns", help="the two column names the competition wants, for example id,model")
    p.add_argument("--check-rows", type=int, default=20)
    p.set_defaults(fn=lambda a: sys.exit(notebook.build(me, a)))
    p = sub.add_parser("notebook-test"); p.add_argument("name")
    p.set_defaults(fn=lambda a: sys.exit(0 if notebook.test(me, a.name) else 1))
    p = sub.add_parser("record"); p.add_argument("name"); p.add_argument("--model", required=True)
    p.add_argument("--public-score", required=True, type=float); p.add_argument("--private-score", type=float)
    p.set_defaults(fn=lambda a: notebook.record(me, a))
    a = ap.parse_args()
    if a.cmd in ("approve", "revoke", "record", "submit", "adopt"):
        from arena.local_lock import lock
        with lock("ARENA_SUBMIT_LOCK"):
            a.fn(a)
    else:
        a.fn(a)


if __name__ == "__main__":
    main()
