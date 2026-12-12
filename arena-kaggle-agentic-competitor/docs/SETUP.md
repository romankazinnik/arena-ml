> **Codex 1.6.1 Ubuntu port:** The installed machine and Python environment are reused. For deployment, kickoff, local exchange, and recovery use the package `START_HERE.md`, `CODEX_RUN_PROTOCOL.md`, and the local launcher. Do not follow upstream installation, Claude CLI or Drive steps below.

# Operator setup: one page

The kit installs nothing. You prepare each machine once; `bash arena.sh doctor` then checks it and, for every
problem, prints **what failed** and **how to fix it**. Works on a Mac and on a supported machine 22.04.

| Machine | Can run |
|---|---|
| Mac (or any machine without an NVIDIA GPU) | tabular tasks; text tasks with the rung `counts` |
| Ubuntu with an NVIDIA GPU | everything, including the text rungs `encoder` and `small_llm` |

One executor per competition. Never start two executors for the same competition.

## Once per machine

1. **One Python environment** (3.10 or newer) with the libraries of `requirements.txt`:
   ```bash
   python3 -m venv ~/arena-env
   source ~/arena-env/bin/activate
   python -m pip install -r requirements.txt
   ```
   A conda environment works the same way. Activate it in every terminal before you use the kit, or set
   `ARENA_PYTHON` to its python. On a Mac, XGBoost also needs `brew install libomp`.
2. **GPU machine only:** install PyTorch with the command from https://pytorch.org/get-started/locally/ for your
   CUDA version, then `python -m pip install -r requirements-gpu.txt`.
3. **Claude CLI:** `npm install -g @anthropic-ai/claude-code`, then run `claude` once and sign in.
4. **The shared folder.** The chats and the executor exchange files through the Drive folder `arena_shared`.
   - Mac: Google Drive for desktop; the folder is under `~/Library/CloudStorage/GoogleDrive-<you>/My Drive/arena_shared`.
   - Ubuntu: Google has no Linux program. Mount the folder with rclone (configure the remote once with
     `rclone config`), for example
     `rclone mount gdrive:arena_shared ~/arena_shared --vfs-cache-mode writes --poll-interval 15s --dir-cache-time 15s --daemon`.
   Then, in the kit folder: `bash arena.sh link <path of the folder>`.
5. **Text tasks with GPU models only: the models folder.** Download each model you approve into its own folder
   under `~/arena_models` (or set `ARENA_MODELS_DIR`). The folder name is the name you write into the runbook:
   ```bash
   hf download Qwen/Qwen3-1.7B-Base --local-dir ~/arena_models/Qwen3-1.7B-Base
   ```
   (`huggingface-cli download ...` on older installs.) Nothing is downloaded during a run.
6. **Kaggle competitions only:** sign in once with `bash kaggle_part/kaggle.sh login`.
7. **Check everything:**
   ```bash
   bash arena.sh doctor
   bash arena.sh selftest
   ```
   The doctor ends with `PASS  ready`. With a GPU it also trains each model of the models folder for a few steps
   and prints its peak GPU memory (`--quick` skips that). The self-test ends with `PASS  all ... checks passed`.

## Once per competition

1. Join the competition and download its files yourself (browser, or `kaggle competitions download`).
2. `bash arena.sh new <name> --train <train file> --test <test file>`
   If the files are not in the kit's shape (see `docs/SPEC.md`, "The adapter"), add `--adapter <script>`.
3. `bash arena.sh doctor <name>`
4. Start the executor and leave it running:
   - Mac: `caffeinate -i bash arena.sh run <name>`
   - Ubuntu: `tmux new -s arena`, then `bash arena.sh run <name>` (detach with Ctrl+B, then D)
5. Open a new chat, attach the kit zip, paste the kick-off message of the competition's runbook
   (`docs/RUNBOOK_TEMPLATE.md` is the form of a runbook).

## Controls

| You want | Command |
|---|---|
| Pause after the current job | `bash arena.sh pause <name>` |
| Continue | `bash arena.sh resume <name>` |
| Stop the executor | `bash arena.sh stop <name>` or Ctrl+C |
| See where things stand | `bash arena.sh status <name>` |
| Run without the Claude CLI on this machine | `bash arena.sh run <name> --no-model` |

The executor can be stopped and started at any time. A job that was interrupted runs again from the start; a job
that has a report never runs twice.

## Where things are

```
competitions/<name>/
  data/raw/            links to your two files
  data/split/          development rows, unlabeled hold-out rows, and two small files for trial runs
  referee_private/     hold-out labels (no agent reads this)
  runs/                every scored model: code, log, public score
  test_predictions/    predictions and the trained model of a scored model, trained on every labeled row
  final/               the final predictions file and the final model
shared/<name>/         control/, jobs/, reports/ (the synced folder)
~/arena_models/        the approved pretrained models, one folder each
```

## If something looks wrong

| What you see | What it means | What to do |
|---|---|---|
| A line starting with `FAIL` | It names what failed; the line `Fix:` under it says what to do | Do that, run the command again |
| `waiting for the confirmed spec` | Normal until the chat has written the spec | Nothing |
| `N job file(s) still arriving` for more than 10 minutes | The shared folder is not syncing | Mac: is Google Drive for desktop running? Ubuntu: is the rclone mount alive (`ls` the folder)? |
| A report with status `refused` and "needs an NVIDIA GPU" or "not in the models folder" | This machine lacks what the spec approves | `bash arena.sh doctor <name>` |
| A report with status `executor_error` | A bug in the executor | Tell the orchestrator chat; the report holds the traceback |
