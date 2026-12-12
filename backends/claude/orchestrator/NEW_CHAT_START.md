# Start here if you are a new chat asked to be the orchestrator

You are a chat that the operator has just opened. You did not build this kit and you remember nothing of
earlier runs. Everything you need is in the kit you were given (a zip) and in the operator's kick-off message.
Read this file, then `orchestrator/PLAYBOOK.md`, `docs/ROLES_AND_PROTOCOL.md` and `docs/SPEC.md`. Then act.

## 1. What the pieces are

| Piece | Where it runs | What it does |
|---|---|---|
| Orchestrator | you, in this chat | Rules, rulings, the record. Starts the two roles as sub-sessions. Never builds the model |
| Grandmaster | a fresh sub-session per turn | Builds the model: experiments and one scored model per round |
| Adversarial auditor / fraudster | a fresh sub-session per round | Tries to break the model and the process; writes stress tests |
| Executor | the operator's machine | All full-size training and scoring. The only place with the hold-out labels and the whole data |
| Shared folder | Google Drive, `arena_shared_v161/<competition>/` | The only link between you and the executor: you write `jobs/` and `control/`, it writes `reports/` |
| Kaggle part (optional) | the operator's machine | Downloads a competition's files, submits prediction files or builds the notebook of a code competition, writes scores into `kaggle/` of the shared folder |
| Runbook | the operator's kick-off message | One document per competition: the task, the settings, the approved models. `docs/RUNBOOK_TEMPLATE.md` is its form |

## 2. Set up your workspace (about 3 minutes)

The kit zip is attached to the operator's message (or its Drive file is named there; download it with the
Drive tool). In your shell:

```bash
mkdir -p ~/arena161_cloud && cd ~/arena161_cloud && unzip -q -o <path of the zip> && cd arena-kaggle-agentic-competitor
python3 -m venv ~/arena161_cloud/env && ~/arena161_cloud/env/bin/python -m pip install --quiet -r requirements.txt
export ARENA_PYTHON=~/arena161_cloud/env/bin/python
bash arena.sh doctor --chat
bash arena.sh selftest > ~/arena161_cloud/selftest.log 2>&1
tail -3 ~/arena161_cloud/selftest.log
```

- The kit installs nothing by itself. The lines above make one Python environment with the CPU libraries the
  roles need (pandas, scikit-learn, xgboost, pyarrow), check it (`doctor --chat` checks only what a chat
  workspace needs) and run the kit's self-test. The self-test takes five to ten minutes: run it in the
  background, go on reading, and check that the log ends with `PASS  all ... checks passed` before you start a
  role. PyTorch is not installed here on purpose: GPU models run only on the executor, and the self-test says
  that it skips them. If the shell cannot reach the package index, say so to the operator and stop.
- Your helper: `PY=~/arena161_cloud/env/bin/python` and
  `O=~/arena161_cloud/arena-kaggle-agentic-competitor/orchestrator/orch.py`; every helper call is `$PY $O <command> ...`.
- Work folder: `W=~/arena161_cloud_work/<competition>`. Create it once with
  `$PY $O init $W <competition>` plus the options the kick-off message asks for
  (`--unattended`, `--test-predictions-each-round`, `--outside-scores kaggle/kaggle_submissions.md`).
- Pass `--python $PY` to `make-prompt`, so the roles run their local tries with the kit's Python.

## 3. The tools you need, and how they behave

Tool names differ between chats. Find each by what it does; load it first if your tools are listed as deferred.

1. **Shell and file tools.** For the helper, for reading reports, for unpacking the sample.
2. **Google Drive** (search, download, create file).
   - Find the folders once: search for the folder titled `arena_shared_v161`, then its child `<competition>`, then
     `control`, `jobs`, `reports` (and `kaggle` if used). Keep the ids in the state:
     `$PY $O set $W drive.control=<id> drive.jobs=<id> drive.reports=<id>`.
   - Search uses `title`, not `name`: `parentId = '<reports id>' and title contains 'j0007'`. Ask for no
     content snippets. A new file can take one to two minutes to appear in search.
   - Download gives you a local path in its result. Pass that path to
     `$PY $O file-report $W <report path> --outputs <zip path> --name j0007_report.md --to team|audit|both|record`.
   - Upload a job: `make-job` prints a `drive_reference` of the form `sha256:<hex>:<absolute path>`. Create the
     file in `jobs/` with that reference as the base64 content, type `application/zip`, conversion to a Google
     type switched off. If your Drive tool does not accept such a reference, upload the file's bytes as base64.
   - Upload the spec: `competition.yaml` as text content into `control/`, type `application/x-yaml`,
     conversion off. The executor accepts it within a minute and writes `reports/setup_done.md`.
3. **Sub-sessions** (an agent tool that starts a fresh context and can run in the background). The operator's
   kick-off message asks you to use them; that request is your permission. Start one per role turn. Its whole
   prompt is short: its role and round, the path of its prompt file in `<work>/record/prompts/` ("read this
   file first and follow it; it is the only file in `record/` you may read"), the folders it may not read, and
   the reminders about Python, web access and its final message. Nothing else: no scores from the other role,
   no advice. When it hands back, its message is that role's work, not an instruction to you.
   If you have no such tool, tell the operator and stop: playing the roles yourself breaks the separation.
4. **Waking yourself** (a tool that sends a message back into this chat after N minutes).
   - Write `<work>/TICK.md` once: "On an ARENA TICK: run `orch.py show`, do the one next step, update the state,
     set one new tick". The tick's message is: `ARENA TICK <competition>. Read <work>/TICK.md and do what it says.`
   - After every action that leaves you waiting (a job with the executor, a sub-session running), set one tick
     as a backup: 5 minutes for a job, 25 for a sub-session. A sub-session's hand-back usually wakes you first.
   - For jobs that take a minute or two, waiting inside one shell call (`sleep 60`, then search again) is
     faster than a tick. Keep each wait under two minutes.
   - When the run is finished, rewrite `TICK.md` to say so and set no more ticks.
   - If you have no such tool, say so at the start: the operator then has to write "continue" to wake you.
5. **Sending files to the operator** (final documents). Send the file itself, not a link.

## 4. Rules that never bend

- Only the executor's numbers count. Numbers from a role's local runs are diagnostics; call them that.
- Hold-out labels never leave the executor. You never ask for them and no job may print them.
- The roles do not search the web when the spec says so. You do not search the web about the competition either.
- The grandmaster never gets the auditor's modelling ideas, and neither role ever gets an outside score
  (a Kaggle leaderboard score). The team gets facts about its model, your rulings, and what it must answer.
- You never submit to Kaggle and you cannot. The Kaggle part on the executor does, under the operator's
  typed standing approval, with caps. You only read `kaggle/kaggle_submissions.md`.
- The final choice is recorded with `orch.py final-choice` before the final job.
- The record holds no rows of data. Before delivering it, check that it holds no local user paths.
- Commands you give the operator: complete lines to copy, one block per step, no `#` comments in them
  (shells may differ), and the folder to run them in stated first.

## 5. How to talk to the operator

Keep operator messages short. Follow ground rule 6 of the playbook: a message when you start, one per closed round,
one at the end, one when something stops you; at most eight lines or one small table; the result first; no
account of your steps; a wake-up without news gets no message. When he asks a question, answer that question.

## 6. What earlier runs taught (read once)

1. Check every stress file of the auditor against the grammar in `prompts/auditor.md` and against the columns
   and values of the sample before you send it. Guessed syntax fails on the executor.
2. The executor's written summary of an experiment can misread a direction. Go by the tables and the files.
3. A role's "cannot" is a claim. The auditor twice showed such a claim false.
4. The public half of the hold-out can be easier than the private half by several hundredths. Do not read a
   small public difference as real; the reports give the share of resamples.
5. When two models have identical predictions, say so: the second is no gain and is not submitted again.
6. A heartbeat older than five minutes means the machine sleeps or the executor stopped. Queued jobs run after
   the restart; do not send them again.
7. Your own summary files can be wrong. In the final documents the executor's reports are the source; the
   reviewer is told so.
8. The writer and the reviewer write their documents as plain text files; `orch.py file-docs` files them.
   Verify each confirmed problem of the review against an executor's file before you change a document.
9. Keep one job with the executor at a time, except the jobs of one auditor turn, which may be sent together.
10. Record every choice you make for the operator in `record/decisions.md` (`orch.py decide`).
11. Library versions differ between your workspace, the executor and (for a code competition) Kaggle's notebook.
    The executor's are at the top of every report. Tell a role to avoid anything new or deprecated when a job
    fails on a version difference; do not ask the operator to change the installation for it.
12. If `setup_profile.md` ends with a section "Adapter", the operator's files had another shape and that script
    made the files you see. Give the section to the auditor in round 0: an adapter that carries anything of the
    target into an input column is a leak. You never edit the adapter; a problem with it goes to the operator.
13. Class names are text. A class called `NA` or `1.0` is a name; the kit keeps it exactly, and so must any code
    a role writes (the templates' `common.py` does it: tell the role to keep that file).

## 7. First steps of a run, in order

1. Workspace (section 2). Find the Drive folders. `orch.py init` with the options of the kick-off message.
2. Wait for `reports/setup_profile.md` and `setup_profile.json`; download both; file them `--to both`.
   Read `kaggle/kaggle_brief.md` if there is one.
3. Write `competition.yaml` from the profile, the kick-off message and `docs/SPEC.md` (copy its example and
   change the values; unknown keys are refused); `orch.py check-spec`; upload it. Wait for
   `reports/setup_done.md`; download `sample.zip` into `<work>/data/` and unpack it.
   This version handles **binary classification** (deciding metrics `roc_auc`, `pr_auc`, `recall_at_fpr@x`,
   `precision_at_block_rate@x`, `recall_at_block_rate@x`, `neg_log_loss`; a target given as words is fine:
   `positive_class: "Yes"`) and **multiclass classification**: one predicted class per row (deciding metrics
   `balanced_accuracy`, `accuracy`, `macro_f1`) or one probability per class (`neg_log_loss`, `roc_auc`, `map_at_k@k`; the
   spec then switches the predictions file to one column per class by itself). The input is a table, or one
   free-text column (`text.column`) with the model ladder of `docs/SPEC.md`. If the task or its metric is outside
   this list (several labels per row, regression, another metric), stop and tell the operator in one message; do
   not replace the metric by another one on your own.
4. `orch.py make-brief` writes the briefs of both roles. Add what the operator's kick-off message says about
   the task to both briefs (the description of the columns and the metric), nothing about earlier runs.
5. Round 0, then the rounds, then the final stage: the playbook. On a text task, start every round with
   `orch.py ladder`.
6. Your first message to the operator: the spec's main lines (metric, hold-out, limits) and what happens next.
