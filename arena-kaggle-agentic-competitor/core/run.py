"""Command line of the arena core. Run through arena.sh."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arena import config  # noqa: E402


def _comp(name):
    comp = config.competition_dir(name)
    if not comp.is_dir():
        sys.exit(f"FAIL  competition '{name}' not found at {comp}.\n      Fix: bash arena.sh new {name} --train <train file> --test <test file>")
    return comp


def cmd_link(a):
    target = Path(a.folder).expanduser().resolve()
    if not target.is_dir():
        sys.exit(f"FAIL  {target} is not a folder")
    link = config.ROOT / "shared"
    if link.is_symlink() or link.exists():
        if link.is_symlink():
            link.unlink()
        else:
            sys.exit(f"FAIL  {link} exists and is not a link; move it away first")
    link.symlink_to(target)
    probe = link / ".arena_write_test"
    probe.write_text("ok")
    probe.unlink()
    print(f"PASS  shared folder linked: {link} -> {target}")


def cmd_new(a):
    if not all(c.isalnum() or c in "-_" for c in a.name):
        sys.exit("FAIL  the name may hold letters, digits, '-' and '_' only")
    comp = config.competitions_root() / a.name
    raw = comp / "data" / "raw"
    sources = [Path(s).expanduser().resolve() for s in (a.train, a.test)]
    for src in sources:
        if not src.is_file():
            sys.exit(f"FAIL  file not found: {src}")
    if a.adapter or (comp / "adapter.json").exists():
        return _new_adapted(a, comp, sources)
    other = [s.name for s in sources if s.suffix.lower() != ".csv"]
    if other:
        sys.exit(f"FAIL  {other} is not a .csv file.\n      Fix: give the competition an adapter (--adapter <script>); for a file "
                 "that only needs converting, the script is two lines: see docs/ADAPTER_TEMPLATE.py")
    raw.mkdir(parents=True, exist_ok=True)
    for label, src in (("train.csv", sources[0]), ("test.csv", sources[1])):
        dst = raw / label
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        if a.copy:
            shutil.copyfile(src, dst)
        else:
            dst.symlink_to(src)
        print(f"PASS  {label}: {src} ({src.stat().st_size / 1e6:.1f} MB)")
    print(f"PASS  competition folder: {comp}")
    print(f"Next:  bash arena.sh run {a.name}")


def _new_adapted(a, comp, sources):
    """A competition whose raw files are turned into the kit's shape by its own adapter script."""
    from arena import adapter
    if (comp / "data" / "split" / "dev.csv").exists():
        sys.exit(f"FAIL  the competition '{a.name}' has already been split; its files can no longer change.\n"
                 "      Fix: create it again under a new name")
    script = Path(a.adapter).expanduser().resolve() if a.adapter else comp / adapter.FILE
    if not script.is_file():
        sys.exit(f"FAIL  adapter script not found: {script}")
    try:
        s = adapter.install(comp, script, sources[0], sources[1])
    except adapter.AdapterError as e:
        sys.exit(f"FAIL  the adapter does not follow the rules\n      What failed: {e}\n"
                 f"      Fix: correct {script} (the rules and examples are in docs/ADAPTER_TEMPLATE.py) and run this command again")
    for label, key in (("train", "train"), ("test", "test")):
        before, after = s[f"{key}_before"], s[f"{key}_after"]
        print(f"PASS  {label}: {s[f'{key}_rows']:,} rows adapted. Columns added: {[c for c in after if c not in before] or 'none'}; "
              f"removed: {[c for c in before if c not in after] or 'none'}")
    print("PASS  the adapter keeps every row, their order, and works row by row")
    print(f"PASS  competition folder: {comp} (adapted files in data/raw, links to your files in data/original)")
    print(f"Next:  bash arena.sh run {a.name}")


def cmd_run(a):
    from arena.executor import Executor
    sys.exit(Executor(_comp(a.name), use_llm=not a.no_model, poll=a.poll).run(once=a.once))


def cmd_command(a):
    comp = _comp(a.name)
    f = config.shared_dir(comp) / "control" / "command.txt"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(a.cmd + "\n")
    print(f"PASS  wrote '{a.cmd}' to {f}")


def cmd_status(a):
    comp = _comp(a.name)
    P = config.paths(comp)
    print(f"competition: {comp}")
    print(f"shared folder: {P['shared']} ({'found' if P['shared'].is_dir() else 'MISSING'})")
    print(f"profile: {'done' if (P['profile_dir'] / 'profile.json').exists() else 'not yet'}")
    print(f"spec: {'accepted' if (comp / config.SPEC_FILE).exists() else 'not yet'}")
    print(f"split: {'done' if P['dev'].exists() else 'not yet'}")
    if P["state"].exists():
        st = json.loads(P["state"].read_text())
        for jid, v in sorted(st.get("jobs", {}).items()):
            print(f"  {jid}: {v.get('status')} {v.get('result', '')}")
        print(f"model calls so far: {st.get('llm_calls', 0)}")
    lb = P["leaderboard_dir"] / "leaderboard.md"
    if lb.exists():
        print()
        print(lb.read_text())


def _job(a):
    from arena import jobs
    comp = _comp(a.name)
    work = config.paths(comp)["jobs_work"] / a.job
    if not (work / "job.yaml").exists():
        sys.exit(f"FAIL  job folder not found: {work}")
    import yaml
    return comp, work, yaml.safe_load((work / "job.yaml").read_text()), jobs


def cmd_job_step(a):
    """Reruns one step of an experiment job exactly as the executor does (used by the repair agent)."""
    from arena import referee
    comp, work, job, jobs = _job(a)
    cfg, P = config.load(comp), config.paths(comp)
    step = next((s for s in job.get("steps") or [] if s["name"] == a.step), None)
    if step is None:
        sys.exit(f"FAIL  job {a.job} has no step '{a.step}'")
    step["run"] = [str(x) for x in step["run"]]
    step["timeout_minutes"] = float(step.get("timeout_minutes", 20))
    bad = jobs.code_guard(work / "code")
    if bad:
        sys.exit("FAIL  the code is not allowed: " + "; ".join(bad))
    res = jobs.run_step(step, work / "code", work / "out", jobs.places(P, cfg, work), referee.env_for(cfg))
    print(jobs.tail(res["log"], 40))
    print("RESULT:", "ok" if res["exit"] == 0 else "time limit reached" if res["exit"] is None else f"failed (exit {res['exit']})")
    sys.exit(0 if res["exit"] == 0 else 1)


def cmd_job_contract(a):
    """Contract check of a scored job's code: trains and predicts, shows no score."""
    from arena import referee
    comp, work, job, jobs = _job(a)
    bad = jobs.code_guard(work / "code")
    if bad:
        sys.exit("FAIL  the code is not allowed: " + "; ".join(bad))
    rec = referee.referee(comp, int(job.get("round", 0)), work / "code", dry_run=True,
                          kind="team" if job.get("kind") in ("scored", "contract") else job.get("kind"))
    if rec["status"] == "ok":
        print("RESULT: ok (contract check passed; no score is shown)")
        sys.exit(0)
    print(rec.get("log_tail", "")[-2500:])
    print("RESULT: rejected:", rec.get("reason"))
    sys.exit(1)


def cmd_doctor(a):
    from arena import doctor
    sys.exit(doctor.run(a.name, model_check=not a.no_model_check, quick=a.quick, chat=a.chat))


def cmd_selftest(a):
    from arena import selftest
    sys.exit(selftest.run(verbose=a.verbose))


def main():
    ap = argparse.ArgumentParser(prog="arena.sh")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for word in ("doctor", "preflight"):                    # preflight: the older name of the same check
        p = sub.add_parser(word, help="check this machine; every problem comes with what failed and how to fix it")
        p.add_argument("name", nargs="?")
        p.add_argument("--no-model-check", action="store_true", help="do not ask Claude Code for an answer")
        p.add_argument("--quick", action="store_true", help="skip the trial training of each pretrained model")
        p.add_argument("--chat", action="store_true", help="a chat workspace: check Python and the CPU libraries only")
        p.set_defaults(fn=cmd_doctor)
    p = sub.add_parser("selftest", help="run the whole system on synthetic data")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(fn=cmd_selftest)
    p = sub.add_parser("link", help="point the shared folder at a synced folder")
    p.add_argument("folder")
    p.set_defaults(fn=cmd_link)
    p = sub.add_parser("new", help="create a competition from two files")
    p.add_argument("name")
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--copy", action="store_true", help="copy the files instead of linking to them")
    p.add_argument("--adapter", help="a script with adapt(df) that turns the raw files into the kit's shape (docs/ADAPTER_TEMPLATE.py)")
    p.set_defaults(fn=cmd_new)
    p = sub.add_parser("run", help="start the executor for a competition")
    p.add_argument("name")
    p.add_argument("--once", action="store_true")
    p.add_argument("--no-model", action="store_true", help="never call Claude Code for repairs or summaries")
    p.add_argument("--poll", type=int, default=10)
    p.set_defaults(fn=cmd_run)
    for word in ("pause", "resume", "stop"):
        p = sub.add_parser(word, help=f"{word} the executor")
        p.add_argument("name")
        p.set_defaults(fn=cmd_command, cmd=word)
    p = sub.add_parser("status")
    p.add_argument("name")
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("job-step")
    p.add_argument("name")
    p.add_argument("job")
    p.add_argument("step")
    p.set_defaults(fn=cmd_job_step)
    p = sub.add_parser("job-contract")
    p.add_argument("name")
    p.add_argument("job")
    p.set_defaults(fn=cmd_job_contract)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
