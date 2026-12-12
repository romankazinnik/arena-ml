> **Codex 1.6.1 Ubuntu port:** The installed machine and Python environment are reused. For deployment, kickoff, local exchange, and recovery use the package `START_HERE.md`, `CODEX_RUN_PROTOCOL.md`, and the local launcher. Do not follow upstream installation, Claude CLI or Drive steps below.

# The Kaggle part

Separate from the core on purpose. The core works from two files and a spec and knows nothing about Kaggle;
this small tool prepares those files from a Kaggle competition and sends the core's predictions to Kaggle.

## Once

```bash
bash kaggle_part/kaggle.sh check
```

It says whether the `kaggle` command is installed in the kit's Python environment (`python -m pip install kaggle six`
puts it there) and whether you are signed in. If not: `bash kaggle_part/kaggle.sh login` (opens a browser), or
create a token at Kaggle > Settings > API and save it as `~/.kaggle/access_token`. Join the competition in a
browser first (accept its rules). `bash arena.sh doctor` runs this check too.

## A competition, start to end

```bash
bash kaggle_part/kaggle.sh list
bash kaggle_part/kaggle.sh prepare playground-series-s6e12 --name s6e12
bash kaggle_part/kaggle.sh approve s6e12
bash arena.sh run s6e12
bash kaggle_part/kaggle.sh watch s6e12
bash kaggle_part/kaggle.sh status s6e12
```

| Command | What it does |
|---|---|
| `list [--search TEXT]` | Competitions open now; the first word of a line is the short name |
| `prepare SHORT-NAME --name NAME` | Downloads the files, creates the competition for the core, keeps Kaggle's sample submission, writes a brief for the orchestrator into the shared folder |
| `adopt SHORT-NAME --name NAME [--sample-submission FILE]` | Links a competition that was created from local files |
| `approve NAME [--max 8] [--per-day 3]` | Your standing yes for the watcher. You type `yes` once. It covers the test predictions of each round's model and of the final model, up to the caps |
| `revoke NAME` | Takes the standing yes back |
| `watch NAME` | Runs beside the executor (a second terminal window). Submits each finished predictions file once, waits for the score, looks up the place on the leaderboard, writes all of it to `shared/<NAME>/kaggle/` |
| `submit NAME [--file F]` | One submission by hand; shows what will be sent and waits for a typed `yes` |
| `status NAME` | Every submission with score and place |

- **What gets submitted.** Files the core has finished: `competitions/<NAME>/test_predictions/<model>/predictions.csv`
  (written by a `test_predictions` job during the run) and `competitions/<NAME>/final/<model>/predictions.csv`.
  Each is rewritten with Kaggle's header and row order and checked against the sample submission's ids first.
- **One probability per class.** The core's file then has one column per class. It is written under Kaggle's
  column names and order; a prefix in Kaggle's names is fine (`Status_C` for the class `C`). If the competition
  wants the k most probable classes in one cell (MAP@k), say so once: `prepare ... --top-k 3` or
  `adopt ... --top-k 3`; for a notebook `notebook ... --columns id,label --top-k 3`, or `--class-prefix` for
  class columns.
- **Never twice.** A file is recorded before it is sent. A model with exactly the same predictions as an
  earlier one is not sent again and takes that one's score.
- **Who sees the scores.** You, and the orchestrator chat through the shared folder. The grandmaster and the
  auditor never do: the run is steered by the hold-out, not by the leaderboard.
- **A code competition, by itself.** Link it with
  `bash kaggle_part/kaggle.sh adopt SHORT-NAME --name NAME --notebook-output submission.csv` (add `--notebook-columns`,
  `--class-prefix` or `--top-k` as for the `notebook` command, and `--kaggle-user` if your user name is not found),
  `approve NAME`, and leave `watch NAME` running. For each round's model and the final one the watcher builds and
  proves the notebook here, uploads the bundle as a private dataset (a base model once), pushes a private notebook
  with internet off, waits for its run on Kaggle, submits that version and records the score. One step per pass; a
  failed step is tried three times, then the table in the shared folder says what is left to do. If Kaggle refuses
  only the submission command, one click is left and the entry names it; then `record` the score.
- **A code competition, by hand** (you submit a notebook, Kaggle runs it on hidden rows). Download the
  files yourself, `bash arena.sh new NAME --train ... --test ...`, `bash kaggle_part/kaggle.sh adopt SHORT-NAME --name NAME`,
  run the competition, and when a model is finished:
  `bash kaggle_part/kaggle.sh notebook NAME --output-file submission.parquet --columns id,model`.
  It builds the notebook and its bundle in `kaggle_part/outbox/`, runs the notebook's code on your machine, and
  writes `HOW_TO_UPLOAD.md` (about ten minutes of clicking). If the competition has an adapter script, the notebook
  carries it and runs it on Kaggle's raw test file first. The notebook trains nothing: it loads the model
  trained on your machine, first reproduces a few stored predictions, then predicts. After Kaggle has scored it:
  `bash kaggle_part/kaggle.sh record NAME --model <model> --public-score <score>`.
- **A competition that is not on Kaggle** needs none of this: `bash arena.sh new <name> --train ... --test ...`.
- **Self-test** (no account, no network): `bash kaggle_part/kaggle.sh selftest`.
