> **Codex 1.6.1 Ubuntu port:** The installed machine and Python environment are reused. For deployment, kickoff, local exchange, and recovery use the package `START_HERE.md`, `CODEX_RUN_PROTOCOL.md`, and the local launcher. Do not follow upstream installation, Claude CLI or Drive steps below.

# Arena: a multi-agent competitor for prediction tasks

Give it a labeled `train.csv`, an unlabeled `test.csv` and one spec file. A small team
of AI agents builds a simple model, an adversarial agent tries to break it, a script
referees, and you get a predictions file, a record of every step and a report.

It is built for Kaggle-style competitions and for offline take-home tasks: binary or multiclass
classification, from a table or from one column of free text. It aims at a solution a person can read
and defend, not at the last decimal: one model, at most 400 lines, no ensembles. For a table that model
is one XGBoost. For text it is one model of a short ladder that opens round by round: word counts with a
linear model or XGBoost, then a fine-tuned encoder, then a small language model with LoRA adapters.

## The parts

| Part | Where it runs | What it does |
|---|---|---|
| Orchestrator | One browser chat that wakes itself on a timer | Runs the process: setup questions, rounds, rulings. Never builds the model |
| Grandmaster | A sub-session of the orchestrator | Builds the model: analysis on a sample, code, decisions |
| Adversarial auditor / fraudster | A sub-session of the orchestrator | Looks for leaks, overfitting and instability; where the domain has an adversary, plays it and writes stress tests |
| Executor | Your machine (Claude Code plus scripts) | Holds the full data. Runs jobs, repairs small failures, summarizes |
| Referee | A script on the executor | Holds the hold-out labels, scores, enforces the limits |

The core knows nothing about Kaggle. `kaggle_part/` is a separate small tool that downloads
a competition's files, submits prediction files after you approve, and for a code competition builds
the inference notebook, proves it on your machine, and uploads and submits it under the same approval.

The kit installs nothing. You prepare one Python environment per machine, and `bash arena.sh doctor`
checks it: every problem comes with what failed and how to fix it. It runs on a Mac and on a supported machine; the
GPU models of the text ladder need an NVIDIA GPU.

## Start

- Operator: `docs/SETUP.md` (one page: prepare the machine, check it, start a competition).
- A new competition: write its runbook from `docs/RUNBOOK_TEMPLATE.md`, open a new chat, paste it. If its
  files are not in the kit's shape, add an adapter script from `docs/ADAPTER_TEMPLATE.py`.
- Orchestrator chat: `orchestrator/PLAYBOOK.md`.
- The spec and the setup questions: `docs/SPEC.md`.
- Who may do what, and the round protocol: `docs/ROLES_AND_PROTOCOL.md`.

## What keeps it honest

- The hold-out labels never leave the executor; agents see only a sample of the development rows.
- A number counts only if the executor produced it on the full data.
- Every scored model comes with a predicted score written beforehand.
- One scored model per round; the private half of the hold-out is revealed only after the final model is chosen.
- Limits are checked by the referee, not by trust: model family, code size, training time.
- The executor reports every repair it makes as a diff computed from the files.
- Web search about the task is a setup question; it is off by default for public competitions.

## Layout

```
arena.sh                    launcher (doctor, selftest, link, new, run, ...)
requirements*.txt           the libraries you install yourself, with the oldest versions the kit was written for
core/arena/                 the core: spec, data profile, split, metrics, limits, referee, executor, doctor, stress tests
core/templates/             round-0 models and the tested starting point of every text rung
orchestrator/               playbook, helper script and role prompts for the chats
kaggle_part/                the only place that knows about Kaggle
docs/                       setup, spec, runbook template, adapter template, roles and protocol
competitions/               your competitions (not in the repository)
```

## Limits of this version

- Classification only: binary (a score per row) or multiclass (one class per row, or one probability per class
  for log loss, AUC and MAP@k). No several labels per row, no regression. The full list of what is covered and
  what is not: `docs/SPEC.md`.
- Text: one text column, English-like text, models used as classifiers. No prompting, no generated text, no
  4-bit loading: a model must fit the GPU in half precision.
- What was tested where. Everything runs in the self-test on a CPU, the GPU rungs with tiny untrained models.
  No version of the kit has run on a real GPU yet: the doctor's trial training of each approved model is the
  first such run on your machine, and it is there for that reason.
- The notebook of a code competition is proven on your machine with folders laid out as on Kaggle. Its automatic
  upload (1.5.1) is tested with a stand-in for the kaggle command only; the upload by hand remains as the fallback.
- The role sub-sessions follow a no-web rule; only the executor's rule is enforced technically.
- The Kaggle part was used for one real file submission (kaggle command 2.2.5) and is otherwise tested with a
  stand-in for the kaggle command (`bash kaggle_part/kaggle.sh selftest`). Downloading a competition and the
  watcher have not yet run against Kaggle itself.

## How this was built

The framework, the documents and the first runs were written by Claude models (Anthropic)
MIT license; see LICENSE for attribution.

Version 1.5. What changed since 1.0: `CHANGES.md`. The features are frozen at 1.5: what the kit covers and what it
does not is the first section of `docs/SPEC.md`; later versions fix what real runs find. A new chat that is asked to run a competition starts with
`orchestrator/NEW_CHAT_START.md`.
