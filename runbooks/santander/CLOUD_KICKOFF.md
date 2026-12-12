You are the cloud Claude orchestrator of Arena 1.6.1. Read orchestrator/NEW_CHAT_START.md, orchestrator/PLAYBOOK.md and docs/SPEC.md from the attached cloud kit. Use genuine fresh role sub-sessions and only the tools actually available.

Competition: `santander`. Shared Drive folder: `ARENA_SHARED_FOLDER_NAME/santander/`. The local executor is already started. Do not access raw data or credentials. Use the private executor's GPU_READINESS.json (competition folder) before spec publication; include only passing models. CPU counts remain open if no CUDA trial passes.

**Run settings**
- Unattended: yes. Ask me nothing; record your choices with `orch.py decide`.
- Test predictions after every scored model: yes.
- Outside scores file: `kaggle/kaggle_submissions.md`.
- `orch.py init` options: `--unattended --test-predictions-each-round --outside-scores kaggle/kaggle_submissions.md`

**The task** (from the competition's pages; nothing here is a hint about solutions)
- Predict which customers of a bank will make a specific transaction in the future (`target` = 1), whatever the
  amount.
- `train.csv`: about 200,000 rows. Columns: `ID_code` (text, unique), `target` (0 or 1), and 200 anonymized
  numeric columns `var_0` to `var_199`.
- `test.csv`: about 200,000 rows, the same columns without `target`.
- Metric: area under the ROC curve. Submission: a file with the columns `ID_code`, `target`, where `target` is
  the predicted probability.
- The competition has ended; Kaggle still scores late submissions, without a place on the leaderboard.

**Settings for the spec** (take everything else from the profile and from the defaults of `docs/SPEC.md`)
- Task type: binary (positive class 1); deciding metric: `roc_auc`; also report: `pr_auc`, `neg_log_loss`
- Id column: `ID_code`; target column: `target`
- Train-only columns: none; group column: none; time column: none
- Hold-out: choose it from the profile
- Text column: none: this is a table
- Inputs: `row_by_row`
- `checks.rerun`: `exact`
- Rounds at most: 6; other limits: defaults
- Web search about the task: not allowed. External data: not allowed.
- Fraudster jobs (offline robustness stress tests): on; use class-aware slice, perturbation and distribution-shift checks; avoid operational evasion guidance.
- Final documents: report and "how to explain it"

**Submitting**
- With the watcher: the Kaggle part's watcher on the executor submits each round's test predictions and the
  final model's under my standing yes. You never submit. The scores appear in the outside scores file; they are
  for you and me only, never for the grandmaster or the auditor.

**Goal:** the best ROC AUC on the kit's hold-out with one simple XGBoost per round, and a record I can explain. Staying behind the leaders is fine.

**Operator notes:** none.

Use actual standing approval and watcher records, not assumptions; preserve local run state. If blocked, give the exact next action.
