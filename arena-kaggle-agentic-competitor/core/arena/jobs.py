"""Jobs: what the orchestrator sends to the executor.

A job is one zip file named jNNNN_<anything>.zip holding job.yaml and,
usually, a code/ folder. job.yaml:

  id: j0003                 # must equal the file name's first five characters
  round: 1
  kind: experiment          # experiment | scored | contract | reference | baseline | side_run | stress |
                            # test_predictions | final | reveal
  title: Cross-validation of candidate A
  summarize: true           # ask the executor's model for a summary (default true for experiments)
  steps:                    # kind experiment only
    - name: cv
      run: [python, cv.py, --train, "{dev}", --out, "{out}/cv.json"]
      timeout_minutes: 20
  submission_id: r01_team_... # kinds stress, test_predictions and final: which scored model

Step commands are lists. The first word must be 'python' and the second a
.py file inside code/. Placeholders: {dev} {holdout_features} {test} {out}
{code} {cores}, and for quick trial runs {dev_small} {holdout_small} (a few
hundred rows each). Nothing is run through a shell.
"""
import difflib
import re
import shutil
import sys
import zipfile
from pathlib import Path

import yaml

from . import limits, proc, referee

KINDS = ("experiment", "scored", "contract", "reference", "baseline", "side_run", "stress",
         "test_predictions", "final", "reveal")
NAME = re.compile(r"^(j\d{4})[A-Za-z0-9_.\-]*\.zip$")
FORBIDDEN_TEXT = ("referee_private", "holdout_full", "data/raw", "data\\raw")
MAX_UNPACKED = 200_000_000


class JobError(Exception):
    """The job file itself is wrong. Reported back as status 'invalid'."""


def job_id(path: Path):
    m = NAME.match(Path(path).name)
    return m.group(1) if m else None


def is_complete(path: Path) -> bool:
    """True when the file is a whole, readable zip (a half-synced file is not)."""
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except (zipfile.BadZipFile, OSError, EOFError):
        return False


def unpack(zpath: Path, dest: Path):
    with zipfile.ZipFile(zpath) as z:
        total = 0
        for info in z.infolist():
            name = info.filename
            if name.startswith(("/", "\\")) or ".." in Path(name).parts or ":" in name:
                raise JobError(f"unsafe path in the job file: {name}")
            total += info.file_size
        if total > MAX_UNPACKED:
            raise JobError(f"the job unpacks to {total / 1e6:.0f} MB; the limit is {MAX_UNPACKED / 1e6:.0f} MB")
        z.extractall(dest)


def load(bundle: Path, expected_id: str) -> dict:
    f = bundle / "job.yaml"
    if not f.exists():
        raise JobError("job.yaml is missing from the job file")
    try:
        job = yaml.safe_load(f.read_text()) or {}
    except yaml.YAMLError as e:
        raise JobError(f"job.yaml is not valid YAML: {e}")
    if not isinstance(job, dict):
        raise JobError("job.yaml must be a mapping")
    if str(job.get("id")) != expected_id:
        raise JobError(f"job.yaml says id '{job.get('id')}', the file name says '{expected_id}'")
    if job.get("kind") not in KINDS:
        raise JobError(f"kind must be one of {KINDS}, found '{job.get('kind')}'")
    try:
        job["round"] = int(job.get("round", 0))
    except (TypeError, ValueError):
        raise JobError("round must be a whole number")
    job.setdefault("title", job["kind"])
    job.setdefault("summarize", job["kind"] == "experiment")
    if job["kind"] == "experiment":
        steps = job.get("steps")
        if not isinstance(steps, list) or not steps:
            raise JobError("an experiment needs a non-empty list of steps")
        seen = set()
        for st in steps:
            if not isinstance(st, dict) or not st.get("name") or not isinstance(st.get("run"), list):
                raise JobError("every step needs a name and a 'run' list")
            if not re.fullmatch(r"[A-Za-z0-9_\-]{1,40}", str(st["name"])) or st["name"] in seen:
                raise JobError(f"step names must be unique and made of letters, digits, _ and -: '{st['name']}'")
            seen.add(st["name"])
            run = [str(x) for x in st["run"]]
            if len(run) < 2 or run[0] != "python" or not run[1].endswith(".py"):
                raise JobError(f"step '{st['name']}': the command must start with: python <file.py>")
            script = Path(run[1])
            if script.is_absolute() or ".." in script.parts or not (bundle / "code" / script).is_file():
                raise JobError(f"step '{st['name']}': {run[1]} is not a file inside code/")
            st["run"] = run
            try:
                st["timeout_minutes"] = float(st.get("timeout_minutes", 20))
            except (TypeError, ValueError):
                raise JobError(f"step '{st['name']}': timeout_minutes must be a number")
            if not 0 < st["timeout_minutes"] <= 180:
                raise JobError(f"step '{st['name']}': timeout_minutes must be between 0 and 180")
    if job["kind"] in ("stress", "final", "test_predictions") and job.get("submission_id") is not None \
            and not re.fullmatch(r"[A-Za-z0-9_]+", str(job["submission_id"])):
        raise JobError("submission_id has unexpected characters")
    return job


def code_guard(code_dir: Path) -> list:
    """Things job code may never do, whatever the job: reach for the referee's
    files or the raw data, start programs, use the network."""
    out = []
    if not code_dir.is_dir():
        return out
    found, broken = limits.imports(code_dir)
    out += [f"cannot be parsed: {b}" for b in broken]
    never = limits._hits(found, limits.NEVER)
    if never:
        out.append(f"job code may not start programs or use the network: {never}")
    for f in code_dir.rglob("*"):
        if f.is_file() and f.suffix in (".py", ".yaml", ".yml", ".json", ".txt", ".md", ".sh"):
            text = f.read_text(errors="ignore")
            for word in FORBIDDEN_TEXT:
                if word in text:
                    out.append(f"{f.relative_to(code_dir)} mentions '{word}'")
    return out


def places(P, cfg, work) -> dict:
    """What the placeholders of a step command stand for."""
    return {"dev": str(P["dev"]), "holdout_features": str(P["holdout_features"]), "test": str(P["raw_test"]),
            "dev_small": str(P["dev_small"]), "holdout_small": str(P["holdout_small"]),
            "out": str(Path(work) / "out"), "code": str(Path(work) / "code"), "cores": str(int(cfg["limits"]["cores"]))}


def run_step(step, code_dir: Path, out_dir: Path, places: dict, env) -> dict:
    """Runs one step. Returns {'name', 'exit' (None = time limit), 'seconds', 'log'}."""
    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{step['name']}.log"
    cmd = [sys.executable] + [a.format(**places) for a in step["run"][1:]]
    with open(log, "w") as fh:
        fh.write("$ python " + " ".join(cmd[1:]) + "\n")
        fh.flush()
        code, secs = proc.run(cmd, code_dir, env, int(step["timeout_minutes"] * 60), fh)
    return {"name": step["name"], "exit": code, "seconds": round(secs, 1), "log": log,
            "timeout_minutes": step["timeout_minutes"]}


def tail(path: Path, lines=60, width=400) -> str:
    if not Path(path).exists():
        return ""
    rows = Path(path).read_text(errors="ignore").splitlines()[-lines:]
    return "\n".join(r[:width] for r in rows)


def diff(orig: Path, new: Path, max_lines=300) -> str:
    """Unified diff of every text file that differs between two code folders."""
    out = []
    names = sorted({str(f.relative_to(d)) for d in (orig, new) if d.is_dir() for f in d.rglob("*")
                    if f.is_file() and "__pycache__" not in f.parts and not f.name.startswith(".")})
    for name in names:
        a, b = orig / name, new / name
        try:
            ta = a.read_text().splitlines() if a.exists() else []
            tb = b.read_text().splitlines() if b.exists() else []
        except UnicodeDecodeError:
            continue
        if ta != tb:
            out += list(difflib.unified_diff(ta, tb, f"a/{name}", f"b/{name}", lineterm=""))
    if len(out) > max_lines:
        out = out[:max_lines] + [f"... ({len(out) - max_lines} more lines)"]
    return "\n".join(out)


def copy_code(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    else:
        dst.mkdir(parents=True)
