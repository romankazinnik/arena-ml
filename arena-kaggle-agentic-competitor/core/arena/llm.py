"""The executor's model: Claude Code, called without a terminal for one task
at a time (repair a failed step, or summarize a job's outputs).

Every call is optional. If the 'claude' command is missing, fails or runs out
of time, the executor carries on without it and says so in the report.
"""
import json
import os
import shutil
import time
from pathlib import Path

from . import config, proc

RULES = """# Executor agent: rules

You are the executor's agent for one job in this folder. You are not the
grandmaster: you do not build or improve the model.

You may:
- Read the files in this folder: `code/` (the job's code), `out/` (outputs and `out/logs/`).
- Repair **mechanical** failures in `code/`: a wrong import, a wrong path, a data type error,
  a missing column check, memory use, a typo. Keep the change as small as possible.
- Test a repair with the one command given in your task.
- Write `FIXES.md` (what you changed, why, one line per change) or `SUMMARY.md` when asked.

You must not:
- Change a modelling decision: which features are built, model parameters, the split,
  the metric, sample weights, thresholds. If the failure cannot be fixed without that,
  write `NEEDS_GRANDMASTER.md` explaining what is wrong and stop.
- Read anything under `referee_private` or `data/raw`, or search the web.
- Print or copy rows of data into any file you write. Counts and statistics are fine.
- Run any command other than the one given in your task.
"""


def find():
    """Path of the claude command, or None. ARENA_CLAUDE overrides (used by the self-test)."""
    exe = os.environ.get("ARENA_CLAUDE")
    if exe:
        return exe if Path(exe).exists() else None
    exe = shutil.which("claude")
    if exe:
        return exe
    p = Path.home() / ".local" / "bin" / "claude"
    return str(p) if p.exists() else None


def prepare(work: Path, comp: Path):
    """Writes the agent's rules and permissions into the job folder."""
    root, P = config.ROOT, config.paths(comp)
    (work / ".claude").mkdir(parents=True, exist_ok=True)
    (work / "CLAUDE.md").write_text(RULES)
    settings = {"permissions": {
        "defaultMode": "acceptEdits",
        "additionalDirectories": [str(P["split_dir"])],
        "allow": [f"Bash(bash {root}/arena.sh job-step *)", f"Bash(bash {root}/arena.sh job-contract *)"],
        "deny": [f"Read(/{comp}/referee_private/**)", f"Read(/{comp}/data/raw/**)",
                 "Bash(*referee_private*)", "Bash(*data/raw*)", "WebSearch", "WebFetch"],
    }}
    (work / ".claude" / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


def call(prompt: str, work: Path, minutes: float, log: Path) -> dict:
    exe = find()
    if not exe:
        return {"ran": False, "why": "the 'claude' command was not found"}
    t0 = time.time()
    try:
        with open(log, "a") as fh:
            fh.write(f"\n===== {time.strftime('%H:%M:%S')} task =====\n{prompt}\n===== output =====\n")
            fh.flush()
            code, secs = proc.run([exe, "-p", prompt], work, os.environ.copy(), int(minutes * 60), fh)
    except Exception as e:                      # the model is a convenience; never let it stop a job
        return {"ran": False, "why": f"could not start claude: {e}"}
    if code is None:
        return {"ran": True, "ok": False, "why": f"stopped after {minutes:g} minutes", "seconds": round(secs)}
    return {"ran": True, "ok": code == 0, "why": "" if code == 0 else f"claude exited with code {code}",
            "seconds": round(time.time() - t0)}
