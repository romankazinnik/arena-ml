> **Codex 1.6.1 Ubuntu port:** The installed machine and Python environment are reused. For deployment, kickoff, local exchange, and recovery use the package `START_HERE.md`, `CODEX_RUN_PROTOCOL.md`, and the local launcher. Do not follow upstream installation, Claude CLI or Drive steps below.

# Runbook template: one competition

A runbook is one document per competition. It has two parts: the commands you run on the executor, and the
message you paste into a new chat. Copy this file, replace every `<...>`, delete the lines that do not apply.
The kit itself never changes for a competition.

To have a chat draft it: give it this file and the competition's Overview, Data and Rules text, and ask it to
fill the template and to list what it could not find.

## First: does the competition fit?

The first section of `docs/SPEC.md` lists what the kit covers. If the competition asks for something in the
"not covered" column (for example several labels per row, images, or a rule that names another library), skip
it. If only the files have another shape (one 0/1 column per class, several text columns, a parquet file), it
fits: write an adapter from `docs/ADAPTER_TEMPLATE.py` and keep it next to this runbook.

## What you decide before you write it

| # | Question | Where the answer goes |
|---|---|---|
| 1 | A short name for the competition (letters, digits, `-`, `_`) | `<name>` everywhere |
| 2 | Where are the train and test files? | Part 1, step 2 |
| 3 | Task: binary or multiclass? Which metric decides (the competition's own)? | Part 2, settings |
| 4 | Is the input a table or one column of free text? | Part 2, settings |
| 5 | Do rows belong to groups, and are the test rows from other groups? | Part 2, settings |
| 6 | Text task: which pretrained models do you approve, per rung, and from which round? | Part 2, settings; download them first |
| 7 | May the agents search the web about the task? Use external data? (default: no, no) | Part 2, settings |
| 8 | Unattended, or do you want to be asked? | Part 2, settings |
| 9 | Kaggle: file submission or code competition (a notebook)? Both can run under the watcher. How many submissions at most? | Part 1, steps 3 and 6 |
| 10 | Anything you know about the test set that the files cannot show | Part 2, operator notes |

## Part 1: on the executor

Once per machine: `docs/SETUP.md`. Then, in the kit folder, with your Python environment active:

1. Check the machine.
```bash
bash arena.sh doctor
```
2. Create the competition. With an adapter, add `--adapter <path of the adapter script>` to the line.
```bash
bash arena.sh new <name> --train <path of the train file> --test <path of the test file>
```
3. Kaggle only. File competition: `prepare` downloads the files and replaces step 2; `approve` is your standing yes.
```bash
bash kaggle_part/kaggle.sh prepare <kaggle-short-name> --name <name>
bash kaggle_part/kaggle.sh approve <name> --max <N> --per-day <N>
```
   Code competition (you downloaded the files yourself and ran step 2). With `--notebook-output` the watcher
   uploads and submits the notebook by itself; without it you upload by hand (step 7):
```bash
bash kaggle_part/kaggle.sh adopt <kaggle-short-name> --name <name> --notebook-output <file the competition wants>
bash kaggle_part/kaggle.sh approve <name> --max <N> --per-day <N>
```
4. Check the competition (files, and after the run has started: spec and approved models).
```bash
bash arena.sh doctor <name>
```
5. Start the executor and leave it running. Mac:
```bash
caffeinate -i bash arena.sh run <name>
```
   Ubuntu (inside `tmux new -s arena`):
```bash
bash arena.sh run <name>
```
6. Kaggle, with a standing approval (file competition, or code competition linked with `--notebook-output`), in a second terminal:
```bash
caffeinate -i bash kaggle_part/kaggle.sh watch <name>
```
7. Kaggle code competition by hand only, whenever the chat reports a finished model you want to submit:
```bash
bash kaggle_part/kaggle.sh notebook <name> --output-file <file the competition wants> --columns <id column>,<prediction column>
```
   It prints where `HOW_TO_UPLOAD.md` is. After Kaggle has scored the notebook:
```bash
bash kaggle_part/kaggle.sh record <name> --model <model id> --public-score <score>
```

## Part 2: the message for a new chat

Open a new chat, attach the kit zip, paste everything between the two lines.

---
You are the orchestrator of one run of the attached kit (arena-kit, a zip). Unpack it and read
`orchestrator/NEW_CHAT_START.md` first; it tells you what to read next and how to set up your workspace.

Use sub-agents for the roles (grandmaster, adversarial auditor, writer, reviewer) and wake yourself with
scheduled messages, as that file describes: I ask for both explicitly. Keep your messages to me short.

**Competition:** `<name>`. The executor is running on my machine and the shared Drive folder is
`arena_shared/<name>/`.

**Run settings**
- Unattended: <yes: ask me nothing and record your choices | no: ask me the setup questions>
- Test predictions after every scored model: <yes | no>
- Outside scores file: <`kaggle/kaggle_submissions.md` | none>
- `orch.py init` options that follow from the three lines above: <--unattended --test-predictions-each-round --outside-scores kaggle/kaggle_submissions.md>

**The task** (what the competition's pages say; nothing here is a hint about solutions)
<paste the competition's description of the data, the columns, the metric and the submission format>

**Settings for the spec** (take everything else from the profile and from the defaults of `docs/SPEC.md`)
- Task type: <binary | multiclass>; deciding metric: <metric>; also report: <metrics>
  (multiclass: `balanced_accuracy`, `accuracy`, `macro_f1` for one predicted class per row; `neg_log_loss` or
  `map_at_k@3` when the competition scores one probability per class)
- Id column: <column>; target column: <column>
- Train-only columns: <columns | none>; group column: <column | none>; time column: <column | none>
- Hold-out: <choose it from the profile | group, fraction 0.2 | ...>
- Text column: <column | none: this is a table>
- Text rungs (text tasks only):
  - `counts`: from round 1
  - `encoder`: from round <N>, approved models: <folder names>, time limit <minutes>
  - `small_llm`: from round <N>, approved models: <folder names>, time limit <minutes>
- `checks.rerun`: <exact for CPU models | report when a GPU trains a model>
- Rounds at most: <6>; other limits: defaults
- Web search about the task: <not allowed>; external data: <not allowed>
- Fraudster jobs (stress tests): <on for offline robustness stress tests (binary/multiclass, tabular/text) | off>
- Final documents: <report and "how to explain it" | none>

**Submitting** <delete what does not apply>
- With the watcher (a file competition, or a code competition linked with `--notebook-output`): the Kaggle
  part's watcher submits each round's model under my standing yes. You never submit. Scores are hidden from the
  grandmaster and the auditor.
- Code competition by hand: nothing is submitted by itself. When a model is finished, give me its model id in your
  round message; I build and upload the notebook by hand and record the score.

**Goal:** <what counts as success>

**Operator notes** <anything about the test set that the files cannot show | none>
---

## After the run

- Final predictions and the final model: `competitions/<name>/final/<model id>/` on the executor.
- The record, the report and the "how to explain it" document come from the chat.
