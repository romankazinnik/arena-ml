# Changes

## 1.5.1 (a code competition's notebook is uploaded and submitted by the watcher)

- **Automatic notebook upload.** Link a code competition with
  `adopt <short-name> --name <name> --notebook-output <file> [--notebook-columns ...] [--class-prefix ...]`, give the
  standing approval once, and `watch <name>` does the rest for each round's model and the final one: builds the
  notebook and proves it on your machine, uploads the bundle as a private dataset (and a base model once, when the
  model needs one), pushes a private notebook with internet off, waits for its run, submits that version, and
  records the score. One step per pass, each step written down, so a stopped watcher carries on where it was.
- A failed step is tried three times. If Kaggle refuses only the last command (the submission), the entry says
  which one click is left. A notebook that fails on Kaggle is reported with its address.
- The notebook takes the bundle of its own model when several are attached, finds a base model that Kaggle stored
  under a lower-case name, and unpacks bundle folders that arrive as .zip files.
- The upload by hand (`notebook`, `HOW_TO_UPLOAD.md`, `record`) is unchanged. Nothing else changes.
- Tested with the stand-in for the kaggle command only: no notebook has been uploaded to Kaggle by the kit yet.
  The first real run is the test; the manual steps remain as the fallback.
- Self-tests: 120 checks in the core as before, 52 in the Kaggle part (51 without PyTorch).

## 1.5 (the adapter; the features are frozen here)

- **Adapter script.** A competition whose files are not in the kit's shape gets one small script with
  `adapt(df)`, kept with its runbook: `bash arena.sh new <name> --train ... --test ... --adapter <script>`.
  The kit checks that it keeps every row and their order and works row by row, then runs on the adapted files.
  The profile shows the script to the auditor. In a code competition the notebook runs it on Kaggle's raw test
  file. `docs/ADAPTER_TEMPLATE.py` has ready functions for 0/1 class columns and for several text columns. Raw
  files may be .csv, .tsv or .parquet when an adapter is given.
- **Multiclass ROC AUC** (`roc_auc` on a multiclass task: each class against the rest, then the mean; equal to
  scikit-learn's macro one-vs-rest).
- **Scope written down.** `docs/SPEC.md` starts with what the kit covers and what it does not, and a table of
  which settings fit which kind of competition. A competition outside the list is skipped, not built for.
- Self-tests: 120 checks in the core (113 where PyTorch is not installed), 40 in the Kaggle part (39 without PyTorch).

## 1.4.1 (multiclass tasks scored on probabilities)

- A multiclass task can be scored on one probability per class: metrics `neg_log_loss` (multiclass log loss) and
  `map_at_k@k`. Naming one of them in the spec switches the predictions file to the id plus one column per class;
  `submission.value: probabilities` says it outright. The referee checks the class columns, the range and that
  every row adds up to 1. Class metrics are reported beside it from the most probable class.
- Every template writes that file through the same `common.write` (tabular and text, all rungs).
- Kaggle part: class columns are written under Kaggle's names and order (a prefix such as `Status_` is matched);
  `--top-k` writes the k most probable classes into one cell for MAP@k competitions; the notebook does both.
- Nothing changes for binary tasks or for multiclass tasks scored on the predicted class.
- Self-tests: 114 checks in the core (107 where PyTorch is not installed), 38 in the Kaggle part (37 without PyTorch).

## 1.4 (multiclass, text tasks, code competitions, no installer; there is no 1.3)

**No installer**
- `install.sh` and the pinned package list are gone. You prepare one Python environment per machine
  (`requirements.txt`, and `requirements-gpu.txt` on the GPU machine); `docs/SETUP.md` is the one page of steps.
- `bash arena.sh doctor [name]` replaces `preflight`: Python, each library against the oldest version the kit was
  written for, an XGBoost training, a .parquet round trip, disk, the shared folder (write, read back, delete), the
  Claude CLI (found, starts, answers without a terminal), the GPU (a training step on it), and each pretrained
  model of the models folder (loads offline, trains a few steps with the kit's own template, peak GPU memory).
  Every WARN and FAIL prints what failed and how to fix it. `--chat` is the short form for a chat workspace.
- Every report and the setup report record the executor's exact library versions and its GPU.
- Runs on a Mac and on a supported machine, with library versions from 2023 to today (the self-test passes on pandas 2.2 and
  3.1, scikit-learn 1.5 and 1.9, xgboost 2.1 and 3.4).

**Multiclass**
- `task.type: multiclass`: one predicted class per row; metrics `balanced_accuracy`, `accuracy`, `macro_f1`
  (equal to scikit-learn's). Class names are kept as the exact text of the file. Score reports add a table by
  class and the most frequent mistakes. The round-0 templates handle both task types.

**Groups**
- With a group column and `holdout.method: group`, the two halves of the hold-out hold whole groups, and every
  interval and every comparison of two models draws whole groups. A train-only group column is hidden from models.

**Text tasks**
- `text.column` and a ladder of rungs that open round by round: `counts` (CPU), `encoder` and `small_llm`
  (NVIDIA GPU, approved models only, read from a local folder, nothing downloaded). The referee checks the round,
  the imports and the base model of every submission and refuses a GPU model where there is no GPU.
- One tested template per rung in `core/templates/`, written as plain PyTorch loops; LoRA is written out in a few
  lines, so the GPU rungs need PyTorch and transformers and nothing else.
- `checks.rerun: exact | report | off` for training that cannot be exactly repeatable.
- Two small files for trial runs (`{dev_small}`, `{holdout_small}`): GPU code is tried on the executor in minutes.
- The orchestrator's `ladder` command: a rung that opens resets the count of rounds without a gain.

**Code competitions (the submission is a notebook)**
- `bash kaggle_part/kaggle.sh notebook <name> --output-file <file>`: builds an inference-only notebook and its
  bundle (code, trained model, stored predictions), runs the notebook's code on your machine with folders laid out
  as on Kaggle, and writes the upload steps. The notebook first reproduces its stored predictions and stops if it
  cannot. `record` takes the score of a notebook you submitted by hand.
- The Kaggle part now runs in the kit's one Python environment (it needs `kaggle` and `six` there).

**Self-tests**: 104 checks in the core (97 where PyTorch is not installed), 32 in the Kaggle part (31 without PyTorch).
The GPU rungs are tested on a CPU with tiny untrained models; no part of the kit has run on a real GPU yet.

## 1.2 (after the second full run, a take-home task, and the first real Kaggle submission)

**For a run started in a new chat**
- `orchestrator/NEW_CHAT_START.md`: everything a chat that did not build the kit needs: the workspace set-up,
  how the Drive, sub-session and wake-up tools behave, the rules that never bend, how to talk to the operator.
- Unattended runs: `orch.py init --unattended`; the orchestrator asks nothing and records every choice with
  `orch.py decide` in `record/decisions.md`. Short messages to the operator are now a ground rule.
- Documents of the roles are written as plain text files and filed with `orch.py file-docs` (no retyping of
  hand-backs); the marker form stays as a fallback. `orch.py make-pdf` builds PDFs and prints the page count.
- `orch.py make-job --kind experiment` takes `steps.yaml` from the code folder.

**Core**
- New job kind `test_predictions`: trains a scored model on every labeled row and predicts the test file
  during the run. Nothing about the hold-out is computed or revealed. With `orch.py init
  --test-predictions-each-round` the orchestrator sends one after each scored model.
- The heartbeat is renewed every minute also while a job runs, and says when the executor starts and stops. A
  machine that sleeps or restarts no longer looks like a job that hangs.
- Score reports compare each model with the round-0 reference and baseline as well as with the previous best.
- The final job compares every model with every other on the private half and on the whole hold-out.
- New rule for the final choice. The old tie rule (inside the noise = equal, then fewest findings, then the
  latest) chose the weaker model in the take-home run. Now: the best public score and the models it does not
  beat at 90% are tied; the tie goes to the best outside score if every tied model has one, otherwise to
  strictly fewer open serious findings, then to the higher public score.

**Kaggle part**
- Works with the kaggle command 2.2.5: installs the module that package forgets (`six`), passes the competition
  as that version documents it, explains the new sign-in, and no longer treats "not signed in" as "not installed".
- `check`, `login`, `list`, `adopt` (for a competition started from local files), `status` with the place on
  the leaderboard.
- Standing approval: `approve <name>` asks the operator to type yes once, with a cap in all and a cap per day;
  `watch <name>` then submits the test predictions of each round's model and of the final model by itself, never
  the same file twice, and writes scores and leaderboard places into `kaggle/` of the shared folder for the
  orchestrator. `revoke <name>` takes the approval back. These scores are hidden from the roles.
- Its own self-test with a stand-in for the kaggle command: `bash kaggle_part/kaggle.sh selftest`.

## 1.1.1
- Fix: `orch.py file-text` failed when the work folder was reached through a link, which is always the case for
  temporary folders on macOS (`/var` is a link to `/private/var`). Found by the self-test on the operator's Mac.
  Only the orchestrator's helper was affected, not the executor. The helper now uses one form of every path,
  and the self-test reaches the helper's work folder through a link on every system.

## 1.1 (after the first full run, "Robust Fraud Detection")

Found in a three-round run with a final stage and no failed job. Numbers in brackets are the items of the
run's fix list.

**Setup**
- The data profile says what each column alone is worth against the target, the id and the row number
  included, and warns when the id, the row order or the time predicts the target. [4]
- `setup_done.md` says how much noise to expect in the deciding metric on the public half. [6]
- The sample for the chats keeps the natural share of a common positive class, takes the whole development
  set when it fits, and its note says truthfully how it was cut. [1]
- New setup question and spec key `limits.inputs`: `row_by_row` (default) or `input_file_statistics`. The
  brief states it, so the team does not drop or adopt such inputs by its own rule. [27]

**Referee**
- Every scored model is scored once more after the input rows are shuffled and their ids exchanged; the
  report prints the largest change of a prediction. Spec key `checks.id_and_order_invariance`:
  `report` (default), `reject` or `off`. [5]
- Every score report gives the metric inside five bands of the time column and of the id, and, for a recall at
  a false-positive rate, the recall and false-positive rate of every slice at the one overall threshold. [20]
- The final job reveals the score on the whole hold-out next to the private half.
- New job kind `side_run`: scored, labeled "never a candidate", shown apart on the leaderboard, never the model
  to beat. The model to beat is now the best counted model, not the best of all scored runs. [24]

**Stress tests**
- Every result carries rank measures that do not depend on the threshold (AUC of the changed rows against the
  negative rows, median percentile, share scored lower). [13]
- The report states the tie rule and the number of rows tied at the threshold. `train_exclude` also reports
  against the threshold of the rows outside the excluded group, the group's median percentile, the number of
  distinct scores in the group and the AUC inside it. [14]
- A `perturb` on negative rows has the false-positive rate as its headline. [15]
- A number range in `where` works on an id that is read as text. [19]

**Executor**
- Outputs: folders named `_tmp`, `tmp`, `model`, `models` and CSV files above 500 KB stay on the executor, so
  a job cannot ship copies of the data to the shared folder. [17]
- Reports replace local folder names by `<competition>`, `<kit>` and `~`. [26]

**Orchestrator**
- Role prompts rewritten: documents come back as text between file markers (a sub-session cannot write report
  files); full stress-test grammar; no `subprocess` in job code; the auditor has its own inbox and finds its
  earlier findings; the writer and reviewer rules learned from the first review. [3, 10, 11, 12, 16, 18, 23]
- `orch.py`: `make-prompt` (all roles), `file-text` (splits a returned message into files and files the
  auditor's findings), `file-report` (puts a report into the right inbox), `final-choice` (records the choice
  of the final model once, before the private half is revealed). [22, 23]
- Playbook: ruling on an id that predicts the target; who may read which report; how to read stress results;
  a tie rule for the final choice; a page-limit check after the review. [12, 21, 25]

**Not changed in this version**
- The executor's model (Claude Code) still treats each job folder as a new workspace and ignores the allow
  rules in it. Summaries work; a repair cannot run its test command. [8]
- Optional stratification of the hold-out by id band. [7]
- Notes only: the executor's clock may lag the shared folder's by some seconds [2]; the executor's model
  falls back to a smaller model when the larger one is not available [9].

The self-test covers the new behaviour: 58 checks.

## 1.0
First version: executor, referee, stress tests, orchestrator helper, Kaggle part.
