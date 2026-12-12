"""Helper for the orchestrator chat. Keeps the state file, builds job files,
checks them before they are sent, and reads reports.

  python orch.py init <workdir> <competition>
  python orch.py show <workdir>
  python orch.py set <workdir> key=value [key=value ...]        (dotted keys; values are JSON or text)
  python orch.py log <workdir> "what happened"
  python orch.py check-spec <competition.yaml>
  python orch.py make-job <workdir> --kind K --round N --title T [--code DIR] [--steps FILE] [--stress DIR]
                          [--submission-id ID] [--no-summary]
  python orch.py make-brief <workdir> --spec competition.yaml --profile setup_profile.json
  python orch.py read-report <report.md>
  python orch.py file-report <workdir> <downloaded report> [--outputs <downloaded zip>] --name jNNNN_report.md
                             --to team|audit|both|record
  python orch.py file-text <workdir> <message.txt> [--also-findings ROUND]
  python orch.py make-prompt <workdir> <role> --spec competition.yaml [--round N] [--turn N] [--newest TEXT]
                             [--left N] [--used TEXT] [--findings TEXT] [--notes FILE] [--python PATH]
  python orch.py final-choice <workdir> --submission ID --by rule|operator|auditor --reason TEXT

The state file is the orchestrator's only memory. Every tick starts by
reading it and ends by writing it.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
import sys
import tempfile
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from arena import bundle, config, jobs, limits  # noqa: E402


def _state_file(work):
    return Path(work) / "state.json"


def load(work):
    return json.loads(_state_file(work).read_text())


def save(work, st):
    st["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = _state_file(work).with_suffix(".part")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(_state_file(work))


def cmd_init(a):
    work = Path(a.workdir)
    for d in ("team", "audit", "audit/inbox", "audit/findings", "record", "record/prompts", "record/final",
              "outbox", "inbox", "data"):
        (work / d).mkdir(parents=True, exist_ok=True)
    if _state_file(work).exists():
        sys.exit("state.json already exists; not overwritten")
    options = {"unattended": bool(a.unattended), "test_predictions_each_round": bool(a.test_predictions_each_round),
               "outside_scores": a.outside_scores or None}
    save(work, {"competition": a.competition, "phase": "setup", "step": "wait_profile", "round": 0,
                "next_job": 1, "waiting_for": None, "drive": {}, "rounds": {}, "best": None,
                "no_gain_streak": 0, "jobs": {}, "findings_open": [], "options": options, "log": []})
    (work / "record" / "decisions.md").write_text(
        "# Decisions made by the orchestrator for the operator\n\n| time (UTC) | decision | why |\n|---|---|---|\n")
    print(f"state created: {_state_file(work)}; options {options}")


def cmd_show(a):
    st = load(a.workdir)
    brief = {k: st.get(k) for k in ("competition", "phase", "step", "round", "next_job", "waiting_for", "best",
                                    "no_gain_streak", "findings_open", "drive", "options")}
    print(json.dumps(brief, indent=1))
    print("last log lines:")
    for line in st["log"][-8:]:
        print("  ", line)


def cmd_set(a):
    st = load(a.workdir)
    for item in a.pairs:
        key, _, raw = item.partition("=")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = st
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    save(a.workdir, st)
    print("ok")


def cmd_log(a):
    st = load(a.workdir)
    st["log"].append(f"{time.strftime('%m-%d %H:%M', time.gmtime())} {a.text}")
    save(a.workdir, st)
    print("ok")


def cmd_decide(a):
    """Appends one decision to record/decisions.md (used when the run is unattended)."""
    work = Path(a.workdir).resolve()
    f = work / "record" / "decisions.md"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        f.write_text("# Decisions made by the orchestrator for the operator\n\n| time (UTC) | decision | why |\n|---|---|---|\n")
    clean = lambda t: " ".join(str(t).split()).replace("|", "/")
    with open(f, "a") as fh:
        fh.write(f"| {time.strftime('%m-%d %H:%M', time.gmtime())} | {clean(a.decision)} | {clean(a.why)} |\n")
    print("ok")


def cmd_check_spec(a):
    try:
        cfg = config.normalise(yaml.safe_load(Path(a.file).read_text()) or {})
    except (config.SpecError, yaml.YAMLError) as e:
        sys.exit(f"FAIL  {e}")
    print(f"PASS  spec is valid: {cfg['name']}, {cfg['task_type']} task, metric {cfg['metric']['primary']}, "
          f"hold-out {cfg['holdout']['method']}"
          + (f", text column {cfg['text_column']}, rungs open from round "
             + ", ".join(f"{r}: {'+'.join(n)}" for r, n in sorted(config.rung_opens(cfg).items())) if cfg.get("text_column") else ""))


def cmd_ladder(a):
    """Text tasks, at the start of a round: which rungs are open, and what that means for the stop rule.
    A rung that opens in this round sets the no-gain count back to zero (the new kind of model has not had its
    chance yet), and the run may not stop for 'no gain' while a rung is still to open."""
    cfg = config.normalise(yaml.safe_load(Path(a.spec).read_text()))
    rnd = int(a.round)
    if not cfg.get("text_column"):
        print(json.dumps({"text_task": False, "may_stop_for_no_gain": True}))
        return
    opens = config.rung_opens(cfg)
    out = {"text_task": True, "round": rnd, "open": config.open_rungs(cfg, rnd), "opens_this_round": opens.get(rnd, []) if rnd > 1 else [],
           "opens_later": {str(r): n for r, n in sorted(opens.items()) if r > rnd},
           "may_stop_for_no_gain": not any(r > rnd for r in opens)}
    last = max(opens) if opens else 1
    if last > int(cfg["limits"]["max_rounds"]):
        out["warning"] = f"a rung opens in round {last} but limits.max_rounds is {cfg['limits']['max_rounds']}: it will never be used"
    if out["opens_this_round"] and a.workdir:
        st = load(a.workdir)
        st["no_gain_streak"] = 0
        st["log"].append(f"{time.strftime('%m-%d %H:%M', time.gmtime())} round {rnd}: rung(s) {out['opens_this_round']} open; "
                         "no-gain count set back to 0")
        save(a.workdir, st)
        out["no_gain_streak_reset"] = True
    print(json.dumps(out, indent=1))


def cmd_make_job(a):
    work = Path(a.workdir)
    st = load(work)
    jid = f"j{int(st['next_job']):04d}"
    job = {"id": jid, "round": a.round, "kind": a.kind, "title": a.title}
    if a.no_summary:
        job["summarize"] = False
    if a.submission_id:
        job["submission_id"] = a.submission_id
    steps = a.steps
    if not steps and a.kind == "experiment" and a.code and (Path(a.code) / "steps.yaml").exists():
        steps = str(Path(a.code) / "steps.yaml")
    if steps:
        loaded = yaml.safe_load(Path(steps).read_text())
        job["steps"] = loaded.get("steps") if isinstance(loaded, dict) else loaded
    problems = []
    if a.code:
        code = Path(a.code)
        if not code.is_dir():
            sys.exit(f"FAIL  code folder not found: {code}")
        problems += jobs.code_guard(code)
        if a.kind in ("scored", "contract") and a.spec:
            cfg = config.normalise(yaml.safe_load(Path(a.spec).read_text()))
            problems += limits.violations(code, cfg)
            for f in ("train.py", "predict.py", "SUBMISSION.md"):
                if not (code / f).exists():
                    problems.append(f"{f} is missing")
    if problems:
        sys.exit("FAIL  the job would be refused:\n  - " + "\n  - ".join(problems))
    with tempfile.TemporaryDirectory() as d:          # build, then read back exactly as the executor will
        z = bundle.make_job(d, job, a.code, a.stress, slug=a.kind)
        jobs.unpack(z, Path(d) / "check")
        try:
            jobs.load(Path(d) / "check", jid)
        except jobs.JobError as e:
            sys.exit(f"FAIL  {e}")
        final = work / "outbox" / z.name
        shutil.copyfile(z, final)
    st["next_job"] = int(st["next_job"]) + 1
    st["jobs"][jid] = {"kind": a.kind, "round": a.round, "title": a.title, "file": final.name, "status": "built"}
    save(work, st)
    sha = hashlib.sha256(final.read_bytes()).hexdigest()
    print(json.dumps({"job": jid, "file": str(final), "sha256": sha,
                      "drive_reference": f"sha256:{sha}:{final}"}))


def cmd_make_brief(a):
    """Writes BRIEF.md for the grandmaster and the auditor from the confirmed spec and the profile."""
    work = Path(a.workdir)
    cfg = config.normalise(yaml.safe_load(Path(a.spec).read_text()))
    prof = json.loads(Path(a.profile).read_text())
    lim, m = cfg["limits"], cfg["metric"]
    cols = ["| column | kind | missing | distinct values |", "|---|---|---|---|"]
    for c in prof["columns"]:
        cols.append(f"| {c['name']} | {c['kind']} | {c['missing_train']:.1%} | {c['unique_train']:,} |")
    h = cfg["holdout"]
    hold_text = {
        "random_stratified": f"a random {float(h['fraction']):.0%} of the training file, stratified by the target",
        "last_days": f"the last {h['last_days']} days of the training file (by `{cfg['time_column']}`)",
        "day_blocks": f"whole days: every {h['every']}th day among the first {h['first_days']} days of the training "
                      f"file (by `{cfg['time_column']}`; day 1 is the first date in the file, so with every = 2 "
                      "these are days 2, 4, 6, ...)",
        "group": f"whole groups of `{cfg['group_column']}`: a random {float(h['fraction']):.0%} of the groups",
    }[h["method"]]
    inputs_text = ("row by row: the score of a row may depend only on that row and on what was saved at training. "
                   "It may not depend on the other rows of the file being scored."
                   if lim["inputs"] == "row_by_row" else
                   "label-free statistics of the file being scored (for example counts over its rows) are allowed, "
                   "next to the row itself and what was saved at training. Say in SUBMISSION.md which you use.")
    multi, textcol = cfg["task_type"] == "multiclass", cfg.get("text_column")
    values = [v["value"] for v in (prof.get("target") or {}).get("values", [])]
    if multi:
        task_text = (f"Multiclass classification: {(prof.get('target') or {}).get('distinct_values', len(values))} classes. "
                     + ("Predict one probability per class for every row of the test file." if cfg["probabilities"] else
                        f"Predict one class for every row of the test file: a value of `{cfg['target_column']}` exactly as it is "
                        "written in the training file.")
                     + f"\nClasses: {', '.join(f'`{v}`' for v in values)}.")
    else:
        task_text = ("Binary classification. Predict a score for every row of the test file; higher means more\n"
                     f"likely `{cfg['target_column']}` = `{cfg['positive_class']}`.")
    test_rows = prof["files"]["test"]["rows"]
    if test_rows < 200:
        task_text += (f"\nThe test file here has only {test_rows} example rows: the real test rows are hidden and are scored "
                      "elsewhere. Nothing can be learned from the test file.")
    group_text = ""
    if h["method"] == "group":
        group_text = (f"\nRows of one `{cfg['group_column']}` are not independent, and the test rows belong to groups the training "
                      f"file does not have. Validate by whole groups (for example GroupKFold on `{cfg['group_column']}`); a split "
                      "by rows gives scores that are too high. The referee's intervals and resamples draw whole groups.")
    rerun_text = {"exact": "Two trainings from the same code must give identical predictions (fix every seed).",
                  "report": "Every scored model is trained and run twice; the share of predictions that differ between the two "
                            "runs is printed in the score report. Fix every seed all the same: a difference between two models "
                            "that is no larger than that share is training noise.",
                  "off": "Every scored model is trained once. Fix every seed."}[cfg["checks"]["rerun"]]
    if textcol:
        rows = ["| rung | opens in round | what it is | may import | approved models | time limit | start from |", "|---|---|---|---|---|---|---|"]
        what = {"counts": ("word and character counts with one linear model or one XGBoost; CPU", "sklearn.linear_model or xgboost",
                           "core/templates/text_counts_logistic or text_counts_xgboost"),
                "encoder": ("one fine-tuned encoder with a classification head; GPU", "torch, transformers", "core/templates/text_encoder"),
                "small_llm": ("one small language model, frozen, with LoRA adapters and a classification head; GPU",
                              "torch, transformers", "core/templates/text_small_llm")}
        for name, r in cfg["text"]["rungs"].items():
            gpu = name in config.GPU_RUNGS
            rows.append(f"| `{name}` | {r['from_round'] if not gpu or r['models'] else 'closed'} | {what[name][0]} | {what[name][1]} | "
                        f"{', '.join(f'`{x}`' for x in r['models']) if gpu else 'none needed'} | "
                        f"{r['train_minutes'] if gpu else lim['train_minutes']:g} min | `{what[name][2]}` |")
        ladder_text = f"""
## Text input and the model ladder
The input is the free text in `{textcol}`. Which kind of model may be submitted depends on the round:

{chr(10).join(rows)}

- `SUBMISSION.md` must contain a line `rung: <name>` and, for `encoder` and `small_llm`, a line `base_model: <one approved name>`.
- Start from the kit's tested template of the rung (last column; the folder is inside the kit, next to `orchestrator/`).
  Copy it and change it. Its `common.py` reads the files and writes the predictions correctly: keep it.
- Code that imports PyTorch or loads a pretrained model runs only on the executor. Your own workspace has no GPU and
  none of the approved models: do not try to run such code there. Check it on the executor with a trial experiment
  first (your `train.py` and `predict.py` on `{{dev_small}}` and `{{holdout_small}}`, a few hundred rows each, with a
  short time limit), and only then send the scored model.
- A GPU model is used as a classifier. It generates no text and is not prompted. One model per submission.
- Nothing can be downloaded on the executor. Only the approved models exist there, under `ARENA_MODELS_DIR`.
- The executor's GPU, its memory and its library versions are in `setup_done.md` under "This executor".
"""
        family_line = "- model: one model of a rung that is open in the round (table above); no stacking, blending or averaging over seeds"
    else:
        ladder_text = ""
        family_line = f"- model family: {lim['model_family']} only; no stacking, blending or averaging over seeds"
    if cfg["probabilities"]:
        pred_line = (f"The predictions file has the column `{cfg['id_column']}` and then one column per class, named exactly as the "
                     "class; one row per input row; every value between 0 and 1 and every row adding up to 1. `common.write` "
                     "of the kit's templates writes it from a rows x classes matrix: keep that function.")
    elif multi:
        pred_line = (f"The predictions file has exactly the columns `{cfg['id_column']},{cfg['score_column']}`, one row per input row; "
                     "the second column holds the predicted class, written exactly as in the training file.")
    else:
        pred_line = (f"The predictions file has exactly the columns `{cfg['id_column']},{cfg['score_column']}`, one row per input row"
                     + (", scores between 0 and 1" if cfg["submission"]["value"] == "probability" else "") + ".")
    text = f"""# Brief: {cfg['name']}

## Task
{task_text}
Train: {prof['files']['train']['rows']:,} rows. Test: {prof['files']['test']['rows']:,} rows.

## Metric
Deciding metric: **{m['primary']}**{' with ' + json.dumps(m['params']) if m.get('params') else ''}. Higher is better.
Also reported: {', '.join(m.get('also_report') or []) or 'none'}.

## Columns
- id: `{cfg['id_column']}` (never a model input; nor is anything derived from it or from the order of the rows)
- target: `{cfg['target_column']}`{'' if multi else f", positive class `{cfg['positive_class']}`"}
- columns that exist only in train (never model inputs): {cfg['train_only_columns'] or 'none'}
- time column: {cfg['time_column'] or 'none'}; group column: {cfg['group_column'] or 'none'}

{chr(10).join(cols)}

## Hold-out
Method: {hold_text}. It is kept by the referee.
You never see its labels. A share of {float(h['public_share']):.0%} of it is "public" (you see the score); the rest is
"private" (revealed at the end, after the final model is chosen).{group_text}
{ladder_text}
## Limits (the referee refuses a model that breaks them)
{family_line}
- code: at most {lim['code_lines']} lines over all Python files of a submission (blank lines and comments not counted)
- training: at most {lim['train_minutes']} minutes on the executor, using {lim['cores']} cores{' (GPU rungs: the time limit in the table above)' if textcol else ''}
- tuning: at most {lim['tuning_trials']} parameter settings tried in total per round
- no external data; web search about this task: {'allowed' if cfg['access']['web'] else 'not allowed'}
- inputs: {inputs_text}
- checked on every scored model: predictions after the input rows are shuffled and their ids exchanged
  ({cfg['checks']['id_and_order_invariance']}: {'a change is printed in the score report' if cfg['checks']['id_and_order_invariance'] == 'report' else 'a change voids the model' if cfg['checks']['id_and_order_invariance'] == 'reject' else 'switched off'})
- {lim['max_rounds']} rounds at most, {lim['scored_per_round']} scored model per round

## Contract of a submission
```
python train.py   --train <labeled.csv> --model-dir <dir>
python predict.py --model-dir <dir> --input <unlabeled.csv> --output <predictions.csv>
```
- {pred_line}
- {rerun_text}
- `SUBMISSION.md` must contain a line `predicted_primary: <number>`: your prediction of the public score.
- The executor sets these environment variables; read them instead of hard-coding names:
  `ARENA_ID_COLUMN={cfg['id_column']}`, `ARENA_TARGET_COLUMN={cfg['target_column']}`,
  `ARENA_POSITIVE_CLASS={cfg['positive_class']}`, `ARENA_SCORE_COLUMN={cfg['score_column']}`,
  `ARENA_TRAIN_ONLY_COLUMNS={','.join(cfg['train_only_columns'])}`, `ARENA_CORES={lim['cores']}`,
  `ARENA_TASK={cfg['task_type']}`, `ARENA_VALUE={cfg['submission']['value']}`, `ARENA_TEXT_COLUMN={textcol or ''}`, `ARENA_GROUP_COLUMN={cfg['group_column'] or ''}`,
  `ARENA_MODELS_DIR=<the executor's models folder>`.
- Libraries on the executor: numpy, scipy, pandas, scikit-learn, xgboost, joblib{', and for the GPU rungs torch and transformers' if textcol else ''}.
  Nothing else. The exact versions are in `setup_done.md` under "This executor" and at the top of every report; they
  can differ a little from the versions in your own workspace, so use nothing that is new or about to be removed.

## Experiments
`steps.yaml` is a list of steps, each `{{name, run: [python, <file.py>, args...], timeout_minutes}}`.
Placeholders: `{{dev}}` labeled development rows (the full file, not the sample), `{{holdout_features}}`
unlabeled hold-out rows, `{{test}}` the test file, `{{out}}` folder for results, `{{cores}}`; for a quick trial run
`{{dev_small}}` and `{{holdout_small}}` (a few hundred rows of the first two).
Write results as small text or JSON files into `{{out}}`; they come back with the report.

Large files and CSV files above 500 KB stay on the executor; delete temporary copies of data before a script ends.
Job code may not start programs (no `subprocess`, no `os.system`) or use the network; use imports or `runpy`.

## What the operator said about the task and the test set
{cfg.get('operator_notes') or 'Nothing beyond the files.'}

## Binding notices from the orchestrator
(none yet)
"""
    for role in ("team", "audit"):
        (work / role).mkdir(parents=True, exist_ok=True)
        (work / role / "BRIEF.md").write_text(text)
    print(f"brief written to {work}/team/BRIEF.md and {work}/audit/BRIEF.md")


def _safe_rel(work, rel):
    rel = str(rel).strip().strip("`")
    work = Path(work).resolve()
    target = (work / rel).resolve()
    if Path(rel).is_absolute() or ".." in Path(rel).parts or work not in target.parents:
        sys.exit(f"FAIL  '{rel}' is not a path inside the work folder")
    return target


MARK = re.compile(r"^[ \t]*={3,} FILE: (.+?) ={3,}[ \t]*$", re.M)
END = re.compile(r"^[ \t]*={3,} END FILE ={3,}[ \t]*$", re.M)


def cmd_file_text(a):
    """Splits a sub-session's final message into the files it returned as text."""
    work = Path(a.workdir).resolve()            # one form of the path everywhere (on macOS /var is a link to /private/var)
    text = Path(a.message).read_text()
    # the harness may indent every line of a hand-back by the same amount: remove a common indent
    lines = text.splitlines()
    pad = min((len(l) - len(l.lstrip(" ")) for l in lines if l.strip()), default=0)
    text = "\n".join(l[pad:] for l in lines) + "\n"
    marks = list(MARK.finditer(text))
    if not marks:
        sys.exit("FAIL  no '==== FILE: <path> ====' marker found in the message")
    written = []
    for i, m in enumerate(marks):
        body = text[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(text)]
        end = END.search(body)
        body = (body[: end.start()] if end else body).strip("\n") + "\n"
        if body.lstrip().startswith("```") and body.rstrip().endswith("```"):      # a file wrapped in a code fence
            body = "\n".join(body.strip().splitlines()[1:-1]) + "\n"
        target = _safe_rel(work, m.group(1))
        if target.suffix.lower() not in (".md", ".txt", ".yaml", ".yml", ".json"):
            sys.exit(f"FAIL  '{m.group(1)}': only text documents are filed this way")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body)
        written.append(str(target.relative_to(work)))
        if a.also_findings is not None and target.name == "FINDINGS.md":
            n = int(a.also_findings)
            for copy in (work / "record" / f"r{n:02d}_auditor_findings.md", work / "audit" / "findings" / f"r{n:02d}_findings.md"):
                copy.parent.mkdir(parents=True, exist_ok=True)
                copy.write_text(f"<!-- filed by the orchestrator from the auditor's final message, round {n} -->\n" + body)
                written.append(str(copy.relative_to(work)))
    print(json.dumps({"written": written}))


DOCS = {"report_text.txt": "record/REPORT.md", "howto_text.txt": "record/HOW_TO_EXPLAIN_IT.md",
        "review_text.txt": "record/REVIEW.md"}


def cmd_file_docs(a):
    """Files documents that a role wrote as plain text files (see "Returning documents" in the prompts):
    audit/rNN/findings_text.txt -> audit/rNN/FINDINGS.md (+ record and audit/findings copies);
    record/final/report_text.txt, howto_text.txt, review_text.txt -> record/REPORT.md, HOW_TO_EXPLAIN_IT.md, REVIEW.md."""
    work = Path(a.workdir).resolve()
    written = []
    for f in sorted(work.glob("audit/r[0-9][0-9]/findings_text.txt")):
        n = int(f.parent.name[1:])
        body = f.read_text()
        if not body.strip():
            continue
        (f.parent / "FINDINGS.md").write_text(body)
        written.append(str((f.parent / "FINDINGS.md").relative_to(work)))
        for copy in (work / "record" / f"r{n:02d}_auditor_findings.md", work / "audit" / "findings" / f"r{n:02d}_findings.md"):
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_text(f"<!-- filed by the orchestrator from the auditor's text file, round {n} -->\n" + body)
            written.append(str(copy.relative_to(work)))
        f.rename(f.with_name("findings_text.filed.txt"))
    for name, rel in DOCS.items():
        f = work / "record" / "final" / name
        if f.exists() and f.read_text().strip():
            target = work / rel
            if target.exists():                               # keep the earlier version
                k = 1
                while (work / "record" / "final" / f"{target.stem}_v{k}{target.suffix}").exists():
                    k += 1
                shutil.copyfile(target, work / "record" / "final" / f"{target.stem}_v{k}{target.suffix}")
            shutil.copyfile(f, target)
            written.append(rel)
            f.rename(f.with_name(name.replace(".txt", ".filed.txt")))
    if not written:
        sys.exit("FAIL  no document text file found (findings_text.txt, report_text.txt, howto_text.txt, review_text.txt)")
    print(json.dumps({"written": written}))


def cmd_make_pdf(a):
    """Markdown -> PDF with pandoc and wkhtmltopdf (both must be installed). Prints the page count."""
    src, out = Path(a.markdown).resolve(), Path(a.out).resolve()
    for tool in ("pandoc", "wkhtmltopdf"):
        if not shutil.which(tool):
            sys.exit(f"FAIL  '{tool}' is not installed here; deliver the Markdown file instead")
    css = ("body{font-family:'DejaVu Sans',Arial,sans-serif;font-size:10pt;line-height:1.32;color:#111}"
           "html body{max-width:100% !important;padding:0 !important;margin:0 !important}header{display:none}"
           "h1{font-size:15pt;margin:0 0 6pt}h2{font-size:11.5pt;margin:10pt 0 3pt;border-bottom:1px solid #999}"
           "h3{font-size:10pt;margin:7pt 0 2pt}p{margin:3pt 0}ul,ol{margin:2pt 0 3pt 15pt;padding:0}"
           "table{border-collapse:collapse;margin:4pt 0;font-size:9pt;width:100%}"
           "th,td{border:1px solid #888;padding:1.5pt 4pt;text-align:left;vertical-align:top}th{background:#eee}"
           "code{font-family:'DejaVu Sans Mono',monospace;font-size:8.4pt}tr{page-break-inside:avoid}h2,h3{page-break-after:avoid}")
    with tempfile.TemporaryDirectory() as d:
        head, html = Path(d) / "head.html", Path(d) / "doc.html"
        head.write_text(f"<style>{css}</style>")
        r = subprocess.run(["pandoc", "-f", "gfm", "-t", "html5", "-s", "--metadata", f"title={src.stem}", "-H", str(head),
                            str(src), "-o", str(html)], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"FAIL  pandoc: {r.stderr.strip()[-300:]}")
        r = subprocess.run(["wkhtmltopdf", "-q", "--page-size", a.page_size, "-T", "15mm", "-B", "15mm", "-L", "16mm", "-R", "16mm",
                            "--footer-center", "[page] / [topage]", "--footer-font-size", "7", str(html), str(out)],
                           capture_output=True, text=True)
        if not out.exists() or out.stat().st_size == 0:
            sys.exit(f"FAIL  wkhtmltopdf: {r.stderr.strip()[-300:]}")
    pages = len(re.findall(rb"/Type\s*/Page[^s]", out.read_bytes()))
    print(json.dumps({"pdf": str(out), "pages": pages}))


def cmd_file_report(a):
    """Puts a downloaded report (and its outputs zip) where the right role reads it."""
    work = Path(a.workdir).resolve()
    name = a.name if a.name.endswith(".md") else a.name + ".md"
    jid = name.split("_")[0]
    places = {"team": [work / "inbox"], "audit": [work / "audit" / "inbox"],
              "both": [work / "inbox", work / "audit" / "inbox"], "record": [work / "record" / "final"]}[a.to]
    done = []
    for d in places:
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.report, d / name)
        done.append(str(d / name))
        if a.outputs:
            out = d / f"{jid}_outputs"
            out.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(a.outputs) as z:
                for info in z.infolist():
                    rel = Path(info.filename)
                    if rel.is_absolute() or ".." in rel.parts:
                        sys.exit(f"FAIL  the outputs zip holds an unsafe path: {info.filename}")
                z.extractall(out)
            done.append(str(out))
    print(json.dumps({"filed": done}))


def cmd_make_prompt(a):
    """Fills a role prompt and writes it to record/prompts/. Prints the path."""
    work = Path(a.workdir).resolve()
    here = Path(__file__).resolve().parent / "prompts"
    cfg = config.normalise(yaml.safe_load(Path(a.spec).read_text()))
    lim = cfg["limits"]
    web = "allowed for general methods; not for this task's data or solutions" if cfg["access"]["web"] else "not allowed"
    kw = {"WORK": str(work), "PYTHON": a.python or sys.executable, "WEB": web,
          "WEB_LINE": "" if cfg["access"]["web"] else ", and one line stating that you did not search the web",
          "STRESS_FPR": f"{float(cfg['adversarial_auditor']['stress_fpr']):.1%}"}
    role = a.role
    if role in ("grandmaster", "auditor") and a.round is None:
        sys.exit("FAIL  --round is required for this role")
    if role == "grandmaster":
        if a.turn is None:
            sys.exit("FAIL  --turn is required for the grandmaster")
        rr = f"{int(a.round):02d}"
        fam = {"xgboost": "XGBoost only", "logistic": "logistic regression only", "any": "any model family"}[lim["model_family"]]
        ladder = ""
        if cfg.get("text_column"):
            now = config.open_rungs(cfg, int(a.round))
            later = {n: r["from_round"] for n, r in cfg["text"]["rungs"].items()
                     if n not in now and (n not in config.GPU_RUNGS or r["models"])}
            fam = "one model of a rung that is open in this round: " + ", ".join(
                f"`{n}`" + (f" (approved models: {', '.join(cfg['text']['rungs'][n]['models'])})" if n in config.GPU_RUNGS else "")
                for n in now)
            ladder = ("\n## Text task: the model ladder\n"
                      f"- Rungs open in this round: {', '.join(f'`{n}`' for n in now)}."
                      + (" Later: " + ", ".join(f"`{n}` opens in round {r}" for n, r in later.items()) + "." if later else "") + "\n"
                      "- BRIEF.md, section \"Text input and the model ladder\", has the rules. The three that matter most:\n"
                      "  1. `SUBMISSION.md` declares `rung:` and, for a GPU rung, `base_model:`.\n"
                      f"  2. Start from the kit's tested template: `{Path(__file__).resolve().parents[1] / 'core' / 'templates'}`.\n"
                      "  3. Code that imports PyTorch or loads a pretrained model is never run in this workspace (no GPU, no models "
                      "here). Send a trial experiment on `{dev_small}` and `{holdout_small}` first; it uses one of your experiments.\n")
        kw.update(ROUND=rr, TURN=str(a.turn), NEWEST_REPORT=a.newest or "none yet", EXPERIMENTS_LEFT=str(a.left if a.left is not None else 3),
                  OPEN_FINDINGS=("5. " + a.findings) if a.findings else "", LADDER=ladder,
                  SAME_RUNS={"exact": "two trainings must give identical predictions",
                             "report": "the referee trains twice and reports how many predictions differ",
                             "off": "the referee trains once"}[cfg["checks"]["rerun"]],
                  LIMITS=(f"{fam}; at most {lim['code_lines']} lines of code; at most {lim['train_minutes']} minutes of training; "
                          f"at most {lim['tuning_trials']} parameter settings tried per round ({a.used if a.used and str(a.used).strip() not in ('0', '') else 'none used so far'})"),
                  INPUTS=("row by row only: a row's score may not depend on the other rows of the file being scored."
                          if lim["inputs"] == "row_by_row" else
                          "label-free statistics of the file being scored are allowed; say in SUBMISSION.md if you use them."),
                  )
        docs = None
        name, out_dir = f"grandmaster_r{rr}_t{a.turn}.md", work / "team" / f"r{rr}" / f"t{a.turn}"
    elif role == "auditor":
        rr = f"{int(a.round):02d}"
        on = cfg["adversarial_auditor"]["fraudster_jobs"]
        kw.update(ROUND=rr, JOBS_LEFT=str(a.left if a.left is not None else 2),
                  FRAUDSTER="switched on: independent offline robustness experiments approved" if on else
                  "switched off for this task: do not dispatch stress jobs; use approved scientific audit experiments instead")
        docs = ([f"- `{work}/audit/r{rr}/findings_text.txt` (your findings; they become `audit/r{rr}/FINDINGS.md`)"],
                "at most ten lines: which stress files you wrote, whether you left an experiment folder, and anything "
                "the orchestrator must rule on.")
        name, out_dir = f"auditor_r{rr}.md", work / "audit" / f"r{rr}"
        if int(a.round) == 0:
            role = "auditor_round0"
    elif role == "writer":
        kw.update(PAGES=str(a.pages), WORDS=str(int(a.pages) * 450))
        docs = ([f"- `{work}/record/final/report_text.txt` (becomes `record/REPORT.md`)",
                 f"- `{work}/record/final/howto_text.txt` (becomes `record/HOW_TO_EXPLAIN_IT.md`)"],
                "the two word counts and at most five lines on anything the orchestrator must know "
                "(for example two files of the record that disagree).")
        name, out_dir = "writer.md", work / "record" / "final"
    elif role == "reviewer":
        docs = ([f"- `{work}/record/final/review_text.txt` (becomes `record/REVIEW.md`)"],
                "how many confirmed problems, and the three most serious in one line each.")
        name, out_dir = "reviewer.md", work / "record" / "final"
    else:
        sys.exit(f"FAIL  unknown role '{a.role}'")
    text = (here / f"{role}.md").read_text()
    if docs:
        kw.update(DOC_FILES="\n".join(docs[0]), FINAL_MESSAGE=docs[1])
        text += (here / "_returning_documents.md").read_text()
    text += (here / "_common_tail.md").read_text()
    for k, v in kw.items():
        text = text.replace("{" + k + "}", v)
    if a.notes:
        text += "\n## Notes from the orchestrator for this turn\n" + Path(a.notes).read_text().rstrip() + "\n"
    left = sorted(set(re.findall(r"\{[A-Z_]+\}", text)))
    if left:
        sys.exit(f"FAIL  placeholders not filled: {left}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (work / "record" / "prompts").mkdir(parents=True, exist_ok=True)
    out = work / "record" / "prompts" / name
    out.write_text(text)
    print(out)


def cmd_final_choice(a):
    """Records the choice of the final model. Must run before the final job; never overwritten."""
    work = Path(a.workdir).resolve()
    f = work / "record" / "final_choice.md"
    if f.exists():
        sys.exit(f"FAIL  {f} already exists: the choice was recorded before and is not changed")
    f.parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    f.write_text(f"# Choice of the final model\n\nRecorded {stamp}, before the final job and so before any private-half "
                 f"score was seen by anyone.\n\n**Final model: `{a.submission}`**\n\nChosen by: {a.by}.\n\n{a.reason}\n")
    st = load(work)
    st["final_model"] = a.submission
    save(work, st)
    print(f"recorded: {f}")


def cmd_read_report(a):
    text = Path(a.file).read_text()
    out = {"status": None, "notes": [], "primary": None}
    for line in text.splitlines():
        if line.startswith("- status: **"):
            out["status"] = line.split("**")[1]
        elif line.startswith("- note: "):
            out["notes"].append(line[8:])
        elif "(public half): " in line and out["primary"] is None:
            out["primary"] = float(line.split("(public half): ")[1].split("**")[0])
        elif line.startswith("Submission: `"):
            out["submission"] = line.split("`")[1]
        elif line.startswith("- better than the previous best"):
            out["beats_previous_best"] = line[2:]
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("workdir"); p.add_argument("competition")
    p.add_argument("--unattended", action="store_true", help="the operator approved every question in advance")
    p.add_argument("--test-predictions-each-round", action="store_true",
                   help="after each scored model, also produce its predictions on the test file")
    p.add_argument("--outside-scores", help="where outside scores of those predictions appear in the shared folder, "
                                            "for example kaggle/kaggle_submissions.md")
    p.set_defaults(fn=cmd_init)
    p = sub.add_parser("decide"); p.add_argument("workdir"); p.add_argument("decision"); p.add_argument("why")
    p.set_defaults(fn=cmd_decide)
    p = sub.add_parser("file-docs"); p.add_argument("workdir"); p.set_defaults(fn=cmd_file_docs)
    p = sub.add_parser("make-pdf"); p.add_argument("markdown"); p.add_argument("out")
    p.add_argument("--page-size", default="Letter"); p.set_defaults(fn=cmd_make_pdf)
    p = sub.add_parser("show"); p.add_argument("workdir"); p.set_defaults(fn=cmd_show)
    p = sub.add_parser("set"); p.add_argument("workdir"); p.add_argument("pairs", nargs="+"); p.set_defaults(fn=cmd_set)
    p = sub.add_parser("log"); p.add_argument("workdir"); p.add_argument("text"); p.set_defaults(fn=cmd_log)
    p = sub.add_parser("check-spec"); p.add_argument("file"); p.set_defaults(fn=cmd_check_spec)
    p = sub.add_parser("ladder"); p.add_argument("--spec", required=True); p.add_argument("--round", required=True, type=int)
    p.add_argument("--workdir"); p.set_defaults(fn=cmd_ladder)
    p = sub.add_parser("make-job"); p.add_argument("workdir")
    p.add_argument("--kind", required=True, choices=jobs.KINDS); p.add_argument("--round", type=int, required=True)
    p.add_argument("--title", required=True); p.add_argument("--code"); p.add_argument("--steps"); p.add_argument("--stress")
    p.add_argument("--submission-id"); p.add_argument("--spec"); p.add_argument("--no-summary", action="store_true")
    p.set_defaults(fn=cmd_make_job)
    p = sub.add_parser("make-brief"); p.add_argument("workdir"); p.add_argument("--spec", required=True)
    p.add_argument("--profile", required=True); p.set_defaults(fn=cmd_make_brief)
    p = sub.add_parser("read-report"); p.add_argument("file"); p.set_defaults(fn=cmd_read_report)
    p = sub.add_parser("file-text"); p.add_argument("workdir"); p.add_argument("message")
    p.add_argument("--also-findings", type=int, default=None); p.set_defaults(fn=cmd_file_text)
    p = sub.add_parser("file-report"); p.add_argument("workdir"); p.add_argument("report"); p.add_argument("--outputs")
    p.add_argument("--name", required=True); p.add_argument("--to", required=True, choices=["team", "audit", "both", "record"])
    p.set_defaults(fn=cmd_file_report)
    p = sub.add_parser("make-prompt"); p.add_argument("workdir")
    p.add_argument("role", choices=["grandmaster", "auditor", "writer", "reviewer"]); p.add_argument("--spec", required=True)
    p.add_argument("--round", type=int); p.add_argument("--turn", type=int); p.add_argument("--newest"); p.add_argument("--left", type=int)
    p.add_argument("--used"); p.add_argument("--findings"); p.add_argument("--notes"); p.add_argument("--python")
    p.add_argument("--pages", type=int, default=4); p.set_defaults(fn=cmd_make_prompt)
    p = sub.add_parser("final-choice"); p.add_argument("workdir"); p.add_argument("--submission", required=True)
    p.add_argument("--by", required=True, choices=["rule", "operator", "auditor"]); p.add_argument("--reason", required=True)
    p.set_defaults(fn=cmd_final_choice)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
