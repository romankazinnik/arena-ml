You are the cloud Claude orchestrator of Arena 1.6.1. Read orchestrator/NEW_CHAT_START.md, orchestrator/PLAYBOOK.md and docs/SPEC.md from the attached cloud kit. Use genuine fresh role sub-sessions and only the tools actually available.

Competition: `watson`. Shared Drive folder: `ARENA_SHARED_FOLDER_NAME/watson/`. The local executor is already started. Do not access raw data or credentials. Use the private executor's GPU_READINESS.json (competition folder) before spec publication; include only passing models. CPU counts remain open if no CUDA trial passes.

**Run settings**
- Unattended: yes. Ask me nothing; record your choices with `orch.py decide`.
- Test predictions after every scored model: yes.
- Outside scores file: `kaggle/kaggle_submissions.md`.
- `orch.py init` options: `--unattended --test-predictions-each-round --outside-scores kaggle/kaggle_submissions.md`

**The task** (from the competition's pages; nothing here is a hint about solutions)
- Each row holds two sentences, a premise and a hypothesis. Predict how they relate: the hypothesis follows from
  the premise (`label` 0, entailment), is unrelated to it (1, neutral), or contradicts it (2, contradiction).
- The sentence pairs are in fifteen languages.
- `train.csv`: about 12,120 rows. Columns: `id` (text, unique), `premise`, `hypothesis`, `lang_abv` (language
  code), `language` (language name), `label` (0, 1 or 2).
- `test.csv`: about 5,195 rows, the same columns without `label`.
- Metric: accuracy. Submission: a file with the columns `id`, `prediction`, where `prediction` is 0, 1 or 2.
- The competition's adapter script (shown in the profile) added one column to both files: `text`, the premise
  and the hypothesis joined, each under its own heading. The original columns are still there.

**Settings for the spec** (take everything else from the profile and from the defaults of `docs/SPEC.md`)
- Task type: multiclass (classes `0`, `1`, `2`); deciding metric: `accuracy`; also report: `balanced_accuracy`, `macro_f1`
- Id column: `id`; target column: `label`
- Train-only columns: none; group column: none; time column: none
- Hold-out: choose it from the profile
- Text column: `text`
- Text rungs:
  - `counts`: from round 1
  - `encoder`: from round 3, approved models: `mdeberta-v3-base`, `xlm-roberta-large`, time limit 60 minutes
  - `small_llm`: from round 5, approved models: `Qwen3-0.6B-Base`, `Qwen3-1.7B-Base`, time limit 120 minutes
- `checks.rerun`: `report`
- Rounds at most: 6; other limits: defaults
- Web search about the task: not allowed. External data: not allowed.
- Fraudster jobs (offline robustness stress tests): on; use class-aware slice, perturbation and distribution-shift checks; avoid operational evasion guidance.
- Final documents: report and "how to explain it"

Before spec publication, use the competition-specific GPU_READINESS.json. Include only passing approved models; omit failed or missing models and record why. Do not wait for setup_done.md before publication; reconcile its inventory afterward.

**Submitting**
- With the watcher: the Kaggle part's watcher on the executor submits each round's test predictions and the
  final model's under my standing yes. You never submit. The scores appear in the outside scores file; they are
  for you and me only, never for the grandmaster or the auditor.

**Goal:** the best accuracy on the kit's hold-out with one simple model per round, and a record I can explain. Staying behind the leaders is fine.

**Operator notes:** the text is in fifteen languages, and the kit's templates were written with English-like text in mind.
The approved encoders are multilingual for that reason. The Kaggle file wants the column name `prediction`; the
Kaggle part renames the kit's `label` column by itself.

GPU models: the local launcher validates only the requested models; use passing entries in this competition’s GPU_READINESS.json. If none pass, close GPU rungs and use CPU counts; do not invent readiness. Do not download or trial models in Codex.

Use actual standing approval and watcher records, not assumptions; preserve local run state. If blocked, give the exact next action.
