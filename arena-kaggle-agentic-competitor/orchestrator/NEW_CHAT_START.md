# Start here if you are a new chat asked to be the orchestrator

You are a Codex session in the installed public project. Use the kit, local protocol, operator kickoff and durable state.
Read this file, then `orchestrator/PLAYBOOK.md`, `docs/ROLES_AND_PROTOCOL.md` and `docs/SPEC.md`. Then act.

## 1. What the pieces are

| Piece | Where it runs | What it does |
|---|---|---|
| Orchestrator | you, in this chat | Rules, rulings, the record. Starts the two roles as sub-sessions. Never builds the model |
| Grandmaster | a fresh sub-session per turn | Builds the model: experiments and one scored model per round |
| Adversarial auditor / fraudster | a fresh sub-session per round | Tries to break the model and the process; writes stress tests |
| Executor | the operator's machine | All full-size training and scoring. The only place with the hold-out labels and the whole data |
| Shared folder | Local project, `arena_shared_codex/<competition>/` | The only link between you and the executor: you write `jobs/` and `control/`, it writes `reports/` |
| Kaggle part (optional) | the operator's machine | Downloads a competition's files, submits prediction files or builds the notebook of a code competition, writes scores into `kaggle/` of the shared folder |
| Runbook | the operator's kick-off message | One document per competition: the task, the settings, the approved models. `docs/RUNBOOK_TEMPLATE.md` is its form |

## 2. Local Codex workspace

Read `CODEX_RUN_PROTOCOL.md` in the kit root and the operator kickoff. The installer creates two kit copies, one public and one private. Run Codex from the public `arena_shared_codex` project. No Drive, no uploads, no additional environment. Set `PY=$PWD/arena-kaggle-agentic-competitor/.venv/bin/python`, `O=$PWD/arena-kaggle-agentic-competitor/orchestrator/orch.py`, and `W=$PWD/arena_work/<competition>` (replace the name). Use the existing local Python chosen at installation. Run `bash arena.sh doctor --chat` in the public kit; inspect the competition readiness evidence. Do not run installation or GPU checks from the Codex sandbox. Init once with the kickoff options; if state exists use `show` and resume. Pass `--python "$PY"` to make-prompt.

## 3. Required capabilities

1. Local shell/files: atomic publish and direct reads; use `local_exchange.py` and `orch.py file-report`.
2. Fresh real Codex role sessions with no inherited conversation (`fork_turns:none` / `fork_turns:false` or the actual equivalent exposed by the runtime; verify it). If unavailable, stop; never simulate the roles. Each receives only its designated prompt and allowed paths, with self-reported file access. Logical isolation only.
3. Active polling, bounded waits, durable checkpoints and manual resume. No scheduler or background self-wake claims. See the protocol for heartbeat and retry limits.
4. Final PDF helper and local delivery paths.

## 4. Rules that never bend

- Only the executor's numbers count. Numbers from a role's local runs are diagnostics; call them that.
- Hold-out labels never leave the executor. You never ask for them and no job may print them.
- The roles do not search the web when the spec says so. You do not search the web about the competition either.
- The grandmaster never gets the auditor's modelling ideas, and neither role ever gets an outside score
  (a Kaggle leaderboard score). The team gets facts about its model, your rulings, and what it must answer.
- You never submit to Kaggle and you cannot. The Kaggle part on the executor does, under the operator's
  typed standing approval, with caps, for file and code competitions. Code submissions are automatic only under typed approval; manual fallback remains. You only read `kaggle/kaggle_submissions.md`.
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
12. Class names are text. A class called `NA` or `1.0` is a name; the kit keeps it exactly, and so must any code
    a role writes (the templates' `common.py` does it: tell the role to keep that file).

## 7. First steps of a run, in order

1. Workspace (section 2). Locate the local competition folder. `orch.py init` with the options of the kick-off message.
2. Wait for `reports/setup_profile.md` and `setup_profile.json`; read both; file them `--to both`.
   Read `kaggle/kaggle_brief.md` if there is one.
3. Write `competition.yaml` from the profile, the kick-off message and `docs/SPEC.md` (copy its example and
   change the values; unknown keys are refused); `orch.py check-spec`; publish it atomically. Wait for
   `reports/setup_done.md`; copy `sample.zip` into `<work>/data/` and unpack it.
   This version handles binary and single-label multiclass classification, including per-class probabilities, multiclass ROC AUC, negative log loss and MAP@K. Follow docs/SPEC.md; never substitute a metric. For text rungs, only include models with passing competition-specific GPU_READINESS.json evidence before publishing. The profile need not contain model inventory: setup_done.md follows publication. Reconcile its inventory before dispatch.
4. `orch.py make-brief` writes the briefs of both roles. Add what the operator's kick-off message says about
   the task to both briefs (the description of the columns and the metric), nothing about earlier runs.
5. Round 0, then the rounds, then the final stage: the playbook. On a text task, start every round with
   `orch.py ladder`.
6. Your first message to the operator: the spec's main lines (metric, hold-out, limits) and what happens next.
