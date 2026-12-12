You are the cloud Claude orchestrator of Arena 1.6.1. Read orchestrator/NEW_CHAT_START.md, orchestrator/PLAYBOOK.md and docs/SPEC.md from the attached cloud kit. Use genuine fresh role sub-sessions and only the tools actually available.

Competition: `llmcf`. Shared Drive folder: `ARENA_SHARED_FOLDER_NAME/llmcf/`. The local executor is already started. Do not access raw data or credentials. Use the private executor's GPU_READINESS.json (competition folder) before spec publication; include only passing models. CPU counts remain open if no CUDA trial passes.

**Run settings**
- Unattended: yes. Ask me nothing; record your choices with `orch.py decide`.
- Test predictions after every scored model: yes.
- Outside scores file: `kaggle/kaggle_submissions.md`.
- `orch.py init` options: `--unattended --test-predictions-each-round --outside-scores kaggle/kaggle_submissions.md`

**The task** (from the competition's pages; nothing here is a hint about solutions)
- Each row is one head-to-head comparison from a chatbot arena: a user wrote one or more prompts, two language
  models answered, and the user chose the better answer or called it a tie. Predict the user's choice.
- `train.csv`: about 57,000 rows. Raw columns: `id` (whole number, unique), `model_a`, `model_b` (the names of the
  two models; training file only), `prompt`, `response_a`, `response_b` (each a conversation, stored as a JSON
  list of turns), and three 0/1 columns `winner_model_a`, `winner_model_b`, `winner_tie`, exactly one of them 1.
- `test.csv`: columns `id`, `prompt`, `response_a`, `response_b`. The file on the executor holds only a few
  example rows. The real test set (about 25,000 rows) is hidden.
- Metric: multiclass log loss on the three predicted probabilities.
- This is a Kaggle code competition: a notebook is re-run by Kaggle on the hidden test set (CPU or GPU notebook,
  at most 9 hours, no internet) and must write `submission.csv` with the columns `id`, `winner_model_a`,
  `winner_model_b`, `winner_tie`.
- The competition's adapter script (shown in the profile) changed both files, row by row: the three 0/1 columns
  became one column `winner` whose value is the name of the column that was 1, and one column `text` was added:
  the three conversations decoded to plain text and joined, each under its own heading. The original text columns
  are still there. The notebook runs the same script on the hidden test file.

**Settings for the spec** (take everything else from the profile and from the defaults of `docs/SPEC.md`)
- Task type: multiclass (classes `winner_model_a`, `winner_model_b`, `winner_tie`); deciding metric:
  `neg_log_loss` (one probability per class); also report: `accuracy`, `macro_f1`
- Id column: `id`; target column: `winner`
- Train-only columns: `model_a`, `model_b`; group column: none; time column: none
- Hold-out: choose it from the profile
- Text column: `text`
- Text rungs:
  - `counts`: from round 1
  - `encoder`: from round 3, approved models: `deberta-v3-base`, time limit 180 minutes
  - `small_llm`: from round 5, approved models: `Qwen3-0.6B-Base`, `Qwen3-1.7B-Base`, time limit 300 minutes
- `checks.rerun`: `report`
- Rounds at most: 6; other limits: defaults
- Web search about the task: not allowed. External data: not allowed.
- Fraudster jobs (offline robustness stress tests): on; use class-aware slice, perturbation and distribution-shift checks; avoid operational evasion guidance.
- Final documents: report and "how to explain it"

Before spec publication, use the competition-specific GPU_READINESS.json. Include only passing approved models; omit failed or missing models and record why. Do not wait for setup_done.md before publication; reconcile its inventory afterward.

**Submitting**
- With the watcher: this is a code competition, and the Kaggle part's watcher on the executor builds, uploads and
  submits the notebook of each round's `test_predictions` job and of the final model under my standing yes. You
  never submit. The scores appear in the outside scores file; they are for you and me only, never for the
  grandmaster or the auditor.
- If a line of the outside scores file starts with `needs one click` or `failed`, give me that line word for word
  in your next message and go on with the run.

**Goal:** the best log loss on the kit's hold-out with one simple model per round, and a record I can explain. Staying behind the leaders is fine.

**Operator notes:** the executor has one NVIDIA GPU with 10 GB. The training file is about twenty times larger than the
test file the executor sees, and the texts are long: the time limits of the GPU rungs are 180 and 300 minutes for
that reason. On Kaggle the finished model must predict about 25,000 hidden rows inside the notebook's 9 hours.

GPU models: the local launcher validates only the requested models; use passing entries in this competition’s GPU_READINESS.json. If none pass, close GPU rungs and use CPU counts; do not invent readiness. Do not download or trial models in Codex.

Use actual standing approval and watcher records, not assumptions; preserve local run state. If blocked, give the exact next action.
