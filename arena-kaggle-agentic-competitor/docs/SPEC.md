# Competition spec

Every competition, Kaggle or offline, starts with a setup Q&A. Nothing runs until
the resulting spec is confirmed by the operator. The confirmed spec is saved in
the run record. The core reads only this file and the two data files, and nothing
in it mentions Kaggle.

## What the kit covers, and what it does not

The features are frozen at this list. A competition that fits needs a runbook, and an adapter script when its
files have another shape. A competition that does not fit is skipped; the kit is not changed for it.

| Area | Covered | Not covered |
|---|---|---|
| Task | Binary and multiclass classification, one true class per row | Several labels per row, regression, ranking, forecasting |
| Predictions | A score or probability (binary); a class, or one probability per class (multiclass) | Anything else |
| Metric | `roc_auc` (binary, and multiclass as each class against the rest), `pr_auc`, `neg_log_loss`, `accuracy`, `balanced_accuracy`, `macro_f1`, `map_at_k@k`, `recall_at_fpr@x`, `precision_at_block_rate@x`, `recall_at_block_rate@x` | Custom metrics |
| Inputs | Table columns (numbers, categories), or free text | Table and text mixed in one model, images, audio, several linked files |
| Models | One XGBoost for a table; for text one model of the ladder (word counts, encoder, small LLM) in PyTorch | Keras or TensorFlow, 4-bit loading, ensembles |
| Submission | A file sent by the Kaggle part, or a notebook built by the kit and uploaded and submitted by its watcher (or by hand) | Notebooks that train on Kaggle |

Which settings fit which competition:

| The competition scores | `task.type` | `metric.primary` | The predictions file holds |
|---|---|---|---|
| a probability of the positive class, by AUC or log loss | `binary` | `roc_auc` or `neg_log_loss` | id, probability |
| a 0/1 (or yes/no) answer, by accuracy | `multiclass` (with two classes) | `accuracy` | id, class as written in the training file |
| one class of several, by accuracy or F1 | `multiclass` | `accuracy`, `balanced_accuracy`, `macro_f1` | id, class |
| a probability for every class, by log loss or AUC | `multiclass` | `neg_log_loss` or `roc_auc` | id, one column per class |
| the k most probable classes | `multiclass` | `map_at_k@k` | id, one column per class (the Kaggle part writes the top k) |

## The adapter: files in another shape

The kit works on one shape: a CSV file with an id column, input columns and, in the training file, one target
column that holds the class of each row. A competition whose files look different (one 0/1 column per class,
several text columns to be read together, a parquet file, another id name) gets one small script, kept with its
runbook: `docs/ADAPTER_TEMPLATE.py` is the form, with ready functions for the common cases.

```bash
bash arena.sh new <name> --train <raw train file> --test <raw test file> --adapter <script>
```

- The script has one function, `adapt(df)`, that returns the same rows in the same order. A row's output may
  depend on that row only: nothing is fitted, counted or sorted across rows. The kit checks this when the
  competition is created and says what is wrong.
- The kit then works on the adapted files. The profile shows the script, so the adversarial auditor can check
  that it puts nothing of the target into an input column.
- In a code competition the notebook carries the script and runs it on Kaggle's raw test file before it
  predicts. Nothing is bridged by hand.

## Setup Q&A

### Part A: worked out from the two files, shown for confirmation

The system reads `train.csv` and `test.csv` and proposes these. The operator
confirms or corrects; a question is asked only where the files are ambiguous.

| Item | How it is worked out | When a question is asked |
|---|---|---|
| Id column | Unique in both files, same name in both | No unique column, or more than one |
| Target column | The column that is in train and not in test | More than one such column |
| Other train-only columns | In train, not in test; never model inputs | Never; listed for information |
| Task type and positive class | Distinct values of the target: two = binary, up to 50 = multiclass; for a binary task the rarer value is the positive class | Many distinct values, or the positive class is not the rarer one |
| Text column | A column of free text (median length 60 characters or more) is listed as a text candidate | The operator confirms that it is the input |
| Group column | A column with a group-like name, or a train-only column that repeats | Always confirmed (Part B, question 3) |
| Predictions file | The id column plus one column named after the target: a score (binary) or the predicted class (multiclass); a copy of the whole test file with it appended is written beside it | The competition requires another header |
| Train against test differences | Measured by the adversarial auditor in round 0 | Never; reported as a finding |

### Part B: asked explicitly, every time

1. Where are the two files?
2. Which metric decides the result, and with which parameter (for example precision at a 2% block rate)? Which other metrics should be reported beside it?
3. Is there a time column or a group column (customer, merchant, device)? The system lists candidates.
4. May agents search the web about this task? Default: no for a public competition, yes for an offline take-home.
5. Are independent offline robustness stress tests approved? Yes switches `fraudster_jobs` on for binary/multiclass tabular or text tasks; the scientific auditor is independent of this setting.
6. Keep the default limits or change them? This includes one question that is always asked: may a row's score
   depend only on that row (`inputs: row_by_row`, the default, what a real-time system can do), or also on
   label-free statistics of the file being scored, such as counts over its rows (`inputs: input_file_statistics`,
   common in competitions)?
7. Report and "how to explain it" document at the end? Default: both.
8. Optional: anything you know about the test set that the files cannot show (a later period, late labels, a new segment)?

## Default limits

| Limit | Default |
|---|---|
| Model that may be submitted, tabular task | XGBoost only |
| Model that may be submitted, text task | One model of a rung that is open in the round (see "Text tasks") |
| Reference model, trained once, never submitted | One logistic regression (on a text task: on word and character counts) |
| Code size (features, training, prediction) | 400 lines |
| Training time on the executor, full data | 20 minutes |
| Tuning attempts | 30 |
| Stacking, blending, averaging over seeds | Not allowed |
| External data | Not allowed |
| Rounds | 6 at most, one scored model per round |

## The file the Q&A writes: `competition.yaml`

```yaml
name: robust-fraud

data:
  train: train.csv
  test: test.csv
  id_column: transaction_id        # Part A
  target_column: is_fraud          # Part A
  train_only_columns: []           # Part A
  time_column: null                # Part B, question 3
  group_column: null

task:
  type: binary                     # Part A. binary | multiclass
  positive_class: 1                # binary only

metric:
  primary: roc_auc                 # Part B, question 2. One metric ranks the models.
  params: {}                       # e.g. {block_rate: 0.02} for precision_at_block_rate
  also_report: [pr_auc, precision_at_block_rate@0.01]
  slices: []                       # columns (train-only ones too) by which every score report is split

submission:
  columns: [transaction_id, is_fraud]   # Part A
  value: probability               # probability | score (binary); label | probabilities (multiclass).
                                   # Empty = probability (binary); for multiclass, probabilities when a metric
                                   # needs them (neg_log_loss, map_at_k), else label
  also_write_scored_test_file: true

holdout:
  method: auto                     # the orchestrator proposes a method in round 0 and records why
  fraction: 0.2
  public_share: 0.5
  seed: 42

sample_for_chats:
  rows: 30000
  keep_all_positives_up_to: 5000
  drop_columns: []                 # columns never copied to the chats; empty by default

limits:
  model_family: xgboost
  reference_model: logistic
  code_lines: 400
  train_minutes: 20
  tuning_trials: 30
  ensembles: false
  external_data: false
  max_rounds: 6
  scored_per_round: 1
  inputs: row_by_row               # or input_file_statistics. Part B, question 6

checks:
  id_and_order_invariance: report  # report | reject | off. Every scored model is scored again after the input
                                   # rows are shuffled and their ids exchanged; a change means it reads them.
  rerun: exact                     # exact | report | off. Every scored model is trained and run twice.
                                   # exact: the two runs must agree. report: the share of predictions that differ
                                   # is reported (use it when a GPU trains the model). off: one run.

text:                              # text tasks only; leave the block out for a table
  column: null                     # the one free-text input column
  rungs:                           # which kind of model may be submitted from which round
    counts:    {from_round: 1}
    encoder:   {from_round: 3, models: [], train_minutes: 60}     # closed while models is empty
    small_llm: {from_round: 5, models: [], train_minutes: 120}

access:
  web: false                       # Part B, question 4

adversarial_auditor:
  auditor_jobs: true               # leaks, cross-validation against hold-out, stability
  fraudster_jobs: true             # Part B, question 5

final_stage:
  report: true                     # Part B, question 7
  explain_document: true

operator_notes: ""                 # Part B, question 8
```

Metrics available. Binary task: `roc_auc`, `pr_auc`, `recall_at_fpr@x`, `precision_at_block_rate@x`,
`recall_at_block_rate@x`, `neg_log_loss`. Multiclass task, one predicted class per row: `balanced_accuracy`,
`accuracy`, `macro_f1`, computed as scikit-learn computes them. Multiclass task, one probability per class:
`neg_log_loss` (minus the multiclass log loss, as scikit-learn computes it) and `map_at_k@k` (mean of 1 / place
of the true class among the k most probable). A new metric is one small function added to the referee.

## Multiclass tasks

`task.type: multiclass`. The predictions file holds one class per row, written exactly as in the training file:
class names are text and are never reinterpreted (a class called `NA` or `1.0` stays that). A predicted class
that does not exist in the training file is rejected. Every score report adds a table by class (rows, rows
predicted, recall) and the most frequent mistakes. Stress tests (`fraudster_jobs`) support binary/multiclass tabular and text tasks; see `docs/STRESS_TESTS.md`.

**Scored on probabilities.** When the deciding metric (or a reported one) is `neg_log_loss` or `map_at_k@k`,
`submission.value` becomes `probabilities`: the predictions file holds the id and then one column per class,
named as the class. The referee rejects a file with a missing or extra class column, a value outside 0 to 1, or
a row that does not add up to 1 (within 0.001; it then rescales each row to exactly 1). The class metrics
(`accuracy`, `balanced_accuracy`, `macro_f1`) are reported beside it from the most probable class. The templates
write this file from the same code as before: `common.write`.

## Groups

`data.group_column` names the column whose rows belong together (a customer, a prompt). With
`holdout.method: group`, whole groups are held out, the public and the private half hold whole groups, and every
interval and every "beats the previous best in N% of resamples" draws whole groups instead of rows. If the column
exists only in the training file, list it in `data.train_only_columns` too: it is then hidden from the models.

## Text tasks

`text.column` names the one free-text input. The kinds of model form a ladder; a rung opens at its `from_round`:

| Rung | What may be submitted | Runs on | Template the grandmaster starts from |
|---|---|---|---|
| `counts` | word and character counts with one logistic regression or one XGBoost | CPU | `core/templates/text_counts_logistic`, `text_counts_xgboost` |
| `encoder` | one approved encoder, fine-tuned with a classification head | NVIDIA GPU | `core/templates/text_encoder` |
| `small_llm` | one approved small language model, frozen, with LoRA adapters and a classification head (no text is generated) | NVIDIA GPU | `core/templates/text_small_llm` |

- `models` lists the approved pretrained models of a rung: folder names under the executor's models folder
  (`~/arena_models`, or `ARENA_MODELS_DIR`). The operator downloads them before the run; nothing is downloaded
  during it. A rung with an empty list stays closed.
- A submission declares `rung: <name>` and, for the GPU rungs, `base_model: <name>` in `SUBMISSION.md`. The referee
  checks the round, the imports and the model's name, and refuses a GPU model on an executor without a GPU.
- The round-0 reference and baseline are word-count models. When a rung opens, the orchestrator's count of rounds
  without a gain starts again, and the run does not stop for "no gain" while a rung is still to open.
- The templates run on any current version of PyTorch and transformers and need no other library. GPU training is
  not exactly repeatable: set `checks.rerun: report`.
- Job code that imports PyTorch or loads a pretrained model runs only on the executor. A trial run on the small
  files (`{dev_small}`, `{holdout_small}`) is an ordinary experiment job with a short time limit.

Hold-out methods: `random_stratified` (a random share), `last_days` (the last N days), `day_blocks` (every k-th
day among the first N days: for data whose recent labels are incomplete), `group` (whole groups).

What every score report contains beside the metric: a bootstrap interval, the share of resamples in which the
model beats the previous best, the result of the shuffle check and of the second run, the metric by slice, the
metric inside five bands of the time column and of the id, and the executor's library versions. The private half
and the whole hold-out are revealed only by the final job.

## Not in this file

- Anything about Kaggle (competition address, token, submission cap). The Kaggle part keeps its own small file.
- Findings from the data. The orchestrator and the adversarial auditor record these as notices during the run.
