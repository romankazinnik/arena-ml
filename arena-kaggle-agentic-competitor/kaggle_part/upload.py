"""Code competitions without clicking: the watcher takes a finished model through five steps, one step per pass,
and writes each step into the submission's entry, so a watcher that is stopped and started carries on where it was.

  new -> built      the notebook and its bundle are built and proven on this machine (the `notebook` command)
  built -> dataset  the bundle is uploaded as a private dataset (and the base model, once, when the model needs one)
  dataset -> pushed the datasets are ready on Kaggle; a private notebook version is pushed (internet off) and runs
  pushed -> ran     that run has finished on Kaggle
  ran -> submitted  the notebook version is submitted to the competition; the score arrives like any other

A step that fails is tried again on the next pass, three times; then the entry says what failed and what is left to
do by hand. Nothing here asks a question: it runs only under the operator's standing approval.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

TRIES = 3
READY_MINUTES = 60          # a dataset that Kaggle is still processing after this long counts as a failed step
RUN_HOURS = 3               # the notebook's first run on Kaggle (on the visible test rows) takes minutes, not hours
BUSY = "notebook: "         # an entry whose status starts with this is on its way


def slug(text, limit=50):
    """A name Kaggle accepts for a dataset or a notebook: lower-case letters, digits and dashes."""
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    if len(s) > limit:
        s = s[:limit - 7].rstrip("-") + "-" + hashlib.sha1(str(text).encode()).hexdigest()[:6]
    return s.ljust(6, "0")


def user(tool, st):
    """The Kaggle user name that owns the datasets and the notebook."""
    name = (st.get("notebook") or {}).get("user") or os.environ.get("KAGGLE_USERNAME")
    if not name:
        try:
            name = json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text()).get("username")
        except (OSError, ValueError):
            name = None
    if not name:
        r = tool.kaggle("config", "view", check=False, timeout=120)
        m = re.search(r"username\s*[:=]\s*([A-Za-z0-9_.\-]+)", r.stdout + r.stderr)
        name = m.group(1) if m and m.group(1).lower() != "none" else None
    if not name:
        raise tool.KaggleError("the Kaggle user name is not known\n      Fix: link the competition again with  --kaggle-user <your user name>")
    return name


def start(st, kind, sub_id, src, key, now):
    """The entry of a model that is about to be built and uploaded. Recorded before anything is sent."""
    entry = {"n": len(st["submissions"]) + 1, "sent": False, "time": now, "kind": kind, "model": sub_id, "file": None,
             "source": str(src), "source_sha256": key, "rows": None, "message": f"{os.environ.get('ARENA_REMOTE_PREFIX', 'arena')} {kind} model {sub_id}",
             "public_score": None, "private_score": None, "status": BUSY + "waiting to be built", "stage": "new", "tries": 0}
    st["submissions"].append(entry)
    return entry


def advance(tool, name, st, e, say):
    """One step for one entry. Never raises: a problem is written into the entry."""
    stage = e.get("stage", "new")
    try:
        {"new": _build, "built": _dataset, "dataset": _push, "pushed": _run, "ran": _submit}[stage](tool, name, st, e, say)
        if e.get("stage") != stage:
            e["tries"] = 0
    except _Stop as err:                                   # trying again cannot help
        _give_up(e, stage, str(err), say)
    except (tool.KaggleError, OSError, ValueError, subprocess.SubprocessError) as err:
        e["tries"] = e.get("tries", 0) + 1
        e["error"] = str(err)[-600:]
        if e["tries"] >= TRIES:
            _give_up(e, stage, str(err), say)
        else:
            say(f"{e['model']}: step '{stage}' failed (try {e['tries']} of {TRIES}): {str(err).splitlines()[0][:200]}")
    tool._save(name, st)


class _Stop(Exception):
    pass


def _give_up(e, stage, why, say):
    e["error"] = why[-600:]
    if stage == "ran":                                     # everything is on Kaggle; only the last click is missing
        e["status"] = (f"needs one click: Kaggle refused the submission through its command. Check existing Kaggle submissions FIRST; if absent, open {_url(e)} > version "
                       f"{e.get('kernel_version') or 'latest'} > Output > Submit to Competition, then record the score")
    else:
        e["status"] = "failed"
    say(f"{e['model']}: {e['status'] if stage == 'ran' else 'stopped at step ' + repr(stage)}: {why.splitlines()[0][:200]}")


def _url(e):
    return f"https://www.kaggle.com/code/{e.get('kernel', '')}"


def _out(tool, name, e):
    return tool.HERE / "outbox" / f"{name}_notebook_{e['model']}"


def _build(tool, name, st, e, say):
    nb = st["notebook"]
    args = [sys.executable, str(Path(__file__).resolve().parent / "kaggle_tool.py"), "notebook", name, "--submission", e["model"],
            "--output-file", nb["output_file"]]
    args += ["--columns", nb["columns"]] if nb.get("columns") else []
    args += ["--class-prefix", nb["class_prefix"]] if nb.get("class_prefix") else []
    args += ["--top-k", str(st["top_k"])] if st.get("top_k") else []
    from arena.local_lock import lock
    with lock("ARENA_JOB_LOCK"):
        r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise tool.KaggleError("the notebook was not built or did not pass on this machine: "
                               + " | ".join((r.stdout + r.stderr).strip().splitlines()[-4:]))
    e.update(stage="built", status=BUSY + "built and proven on this machine", file=str(_out(tool, name, e)))
    say(f"{e['model']}: notebook built and proven on this machine")


def _create(tool, folder, ident, note, timeout):
    """Uploads a folder as a private dataset; a dataset that exists already gets a new version."""
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": ident.split("/")[1], "id": ident, "licenses": [{"name": "other"}]}, indent=1))
    r = tool.kaggle("datasets", "create", "-p", str(folder), "-r", "zip", "-t", "-q", check=False, timeout=timeout)
    text = (r.stdout + r.stderr).lower()
    if r.returncode != 0 or "error" in text:
        if "already" in text or "exists" in text or "taken" in text or "409" in text:
            tool.kaggle("datasets", "version", "-p", str(folder), "-m", note, "-r", "zip", "-t", "-q", timeout=timeout)
        else:
            raise tool.KaggleError("kaggle datasets create failed: " + (r.stdout + r.stderr).strip()[-400:])


def _dataset(tool, name, st, e, say):
    from arena import config
    out, me = _out(tool, name, e), user(tool, st)
    info = json.loads((out / "bundle" / "bundle.json").read_text())
    sources = []
    if info.get("needs_base_model"):                       # uploaded once per base model, then reused
        base, known = info["base_model"], st.setdefault("base_datasets", {})
        if base not in known:
            src = config.models_root() / base
            if not (src / "config.json").exists():
                raise _Stop(f"the base model folder {src} is not on this machine")
            say(f"{e['model']}: uploading the base model {base} as a private dataset (once; this can take a while)")
            tmp = tool.HERE / "outbox" / "_base_upload"
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(src, tmp, ignore=shutil.ignore_patterns(".cache", ".git*", "dataset-metadata.json"))
            try:
                _create(tool, tmp, f"{me}/{slug(os.environ.get('ARENA_REMOTE_PREFIX', 'arena') + '-base-' + base)}", "arena base model", 4 * 3600)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            known[base] = f"{me}/{slug(os.environ.get('ARENA_REMOTE_PREFIX', 'arena') + '-base-' + base)}"
        sources.append(known[base])
    ident = me + "/" + slug(os.environ.get("ARENA_REMOTE_PREFIX", "arena") + "-" + name + "-" + e["model"])
    _create(tool, out / "bundle", ident, e["message"], 2 * 3600)
    e.update(stage="dataset", status=BUSY + "bundle uploaded, Kaggle is processing it", dataset=ident,
             datasets=[ident] + sources, uploaded_at=time.time(), gpu=info.get("rung") in config.GPU_RUNGS,
             output_file=info["output_file"])
    say(f"{e['model']}: bundle uploaded as the private dataset {ident}")


def _push(tool, name, st, e, say):
    for ident in e["datasets"]:
        r = tool.kaggle("datasets", "status", ident, check=False, timeout=180)
        if r.returncode != 0 or "ready" not in (r.stdout + r.stderr).lower():
            if time.time() - e["uploaded_at"] > READY_MINUTES * 60:
                raise _Stop(f"the dataset {ident} is still not ready on Kaggle after {READY_MINUTES} minutes: "
                            + (r.stdout + r.stderr).strip()[-200:])
            say(f"{e['model']}: waiting for Kaggle to process the dataset {ident}")
            return
    out, me = _out(tool, name, e), user(tool, st)
    kslug = slug(os.environ.get("ARENA_REMOTE_PREFIX", "arena") + "-" + name)
    folder = out / "kernel"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    nb = json.loads((out / "notebook.ipynb").read_text())
    for cell in nb["cells"]:                               # the notebook takes this model's bundle and no other
        cell["source"] = [f'EXPECT_MODEL = "{e["model"]}"\n' if ln.startswith("EXPECT_MODEL = ") else ln for ln in cell["source"]]
    (folder / f"{kslug}.ipynb").write_text(json.dumps(nb, indent=1))
    (folder / "kernel-metadata.json").write_text(json.dumps(
        {"id": f"{me}/{kslug}", "title": kslug, "code_file": f"{kslug}.ipynb", "language": "python", "kernel_type": "notebook",
         "is_private": True, "enable_gpu": bool(e.get("gpu")), "enable_internet": False, "dataset_sources": e["datasets"],
         "competition_sources": [st["slug"]], "kernel_sources": [], "model_sources": []}, indent=1))
    r = tool.kaggle("kernels", "push", "-p", str(folder), timeout=1800)
    text = r.stdout + r.stderr
    if "error" in text.lower() and "success" not in text.lower():
        raise tool.KaggleError("kaggle kernels push failed: " + text.strip()[-400:])
    m = re.search(r"version\s+(\d+)", text, re.I)
    e.update(stage="pushed", status=BUSY + "notebook pushed, running on Kaggle", kernel=f"{me}/{kslug}",
             kernel_version=int(m.group(1)) if m else None, pushed_at=time.time())
    say(f"{e['model']}: notebook pushed to Kaggle ({_url(e)}, version {e['kernel_version'] or 'latest'}); it is running there")


def _run(tool, name, st, e, say):
    ref = e["kernel"] + (f"/{e['kernel_version']}" if e.get("kernel_version") else "")
    r = tool.kaggle("kernels", "status", ref, check=False, timeout=180)
    low = (r.stdout + r.stderr).lower()
    if r.returncode == 0 and "complete" in low:
        e.update(stage="ran", status=BUSY + "the notebook ran on Kaggle, submitting it")
        say(f"{e['model']}: the notebook finished on Kaggle")
    elif r.returncode == 0 and any(w in low for w in ("error", "cancel", "fail")):
        raise _Stop(f"the notebook failed on Kaggle; its log is at {_url(e)} (its first FAIL line says what and how to fix)")
    elif time.time() - e["pushed_at"] > RUN_HOURS * 3600:
        raise _Stop(f"the notebook is still running on Kaggle after {RUN_HOURS} hours: {_url(e)}")
    else:
        say(f"{e['model']}: the notebook is running on Kaggle")


def _submit(tool, name, st, e, say):
    args = ["competitions", "submit", st["slug"], "-f", e["output_file"], "-k", e["kernel"], "-m", e["message"]]
    args += ["-v", str(e["kernel_version"])] if e.get("kernel_version") else []
    # Persist intent before the remote action. A lost response or crash is ambiguous; never blindly resend.
    if e.get("submit_attempted"):
        raise _Stop("submission already attempted; reconcile Kaggle submissions before any manual action")
    e["submit_attempted"] = True
    tool._save(name, st)
    try:
        tool.kaggle(*args)
    except tool.KaggleError as err:
        raise _Stop("submission result uncertain or refused; check Kaggle submissions before clicking: " + str(err)) from err
    e.update(stage="submitted", sent=True, time=tool._now(), status="sent, waiting for the score")
    say(f"{e['model']}: notebook submitted to the competition; Kaggle now runs it on the hidden test set")
