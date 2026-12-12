# Arena 1.6.1 — start here

This is the portable release candidate with generalized Auditor stress jobs. Existing 1.6.0 runs remain pinned to 1.6.0. No live upgrade or state migration is attempted. Your previous Arena installations are untouched. No system driver, CUDA toolkit or existing Python environment will be modified by setup. On a fresh machine, setup may install packages in a new dedicated virtual environment only.

## First: your Mac with Claude Code

Download the ZIP, then in Terminal:

```bash
cd ~/Downloads
unzip -q Arena_1.6.1.zip
cd Arena_1.6.1
./arena setup --reuse
./arena doctor
./arena kickoff demo
```

On a previously prepared computer, `--reuse` ensures zero dependency installations. On a genuinely new machine, use `./arena setup` instead. Type `yes` when the demo plan asks for approval. Expect `PASS export` and a final JSON with `status: PASS` and `independent_replay: true`. The demo requires no AI account, no Kaggle, no GPU, and uses synthetic data. If executable permissions were lost during extraction, use `bash arena` instead of `./arena`.

After the demo, use your authenticated Claude Code to try the local agent workflow:

```bash
./arena kickoff synthetic-fraud --backend claude-local
```

This is a real AI-assisted run, not the offline smoke test. The CLI must support the independent role sessions required by Arena. For actual Claude cloud orchestration, see docs/BACKENDS.md; that backend uses a new synced Drive folder and requires a cloud-chat handoff.

## Second: your Ubuntu workstation

Extract the same ZIP into a new folder; from it run:

```bash
./arena setup --reuse --backend codex
./arena doctor
./arena kickoff demo
```

`--reuse` forbids new dependency installation. It looks for an existing compatible environment, including the interpreter recorded by prior Arena installations. If discovery fails, `./arena setup --reuse --backend codex --python /path/to/your/existing/python` selects it explicitly. Do not run old installers or reinstall CUDA to fix Arena 1.6.1. A warning about missing optional parquet support does not prevent the CPU demo; do not install packages into a protected environment merely to eliminate that warning.

## Real competitions

```bash
./arena list
./arena kickoff s5e8 --backend codex --submit
./arena status s5e8 --backend codex
```

For the Mac replace `codex` with `claude-local`. `--submit` enables automatic Kaggle submissions after your explicit plan approval; omit it to keep submission disabled. Join/accept competition rules and authenticate only if required. Add `--data /path/to/dataset-folder` to reuse a downloaded dataset. Add `--download-models` only to authorize missing approved model downloads. GPU text tasks require actual successful CUDA trials; on the Mac the CPU path is available but neural MPS is not yet supported.

All new machine state is in `~/.arena-ml/v1.6.1/`. Keep the extracted source separate from your existing versions and do not copy your personal runtime into a public Git repository. The included README, VALIDATION.md and docs/ describe operations, recovery, cloud handoff, tests and the public release gate.

Target: 5–10 minutes of active operator time on an already prepared computer. The actual Mac/Claude, RTX/Codex, real Kaggle and online clean-install checks remain acceptance tests, not guaranteed results.

## Claude cloud (existing Mac setup)

From the new extracted directory:

```bash
./arena setup --reuse --backend claude
./arena kickoff llmcf --backend claude
```

The setup reads your existing 1.6.0 interpreter and, when available, the previously configured Drive root. If it cannot locate Drive, use the same `--drive-root` as before. Open a **new** Claude cloud chat and attach `arena-1.6.1-cloud-kit.zip` and paste `llmcf/CLOUD_KICKOFF.md` from the new `arena_shared_v161` folder. Select your preferred model with independent role capabilities. Do not overwrite the files or restart the chat for the running 1.6.0 competition. Default Kaggle submission approval is off; use `--submit` only after checking shared account limits.

For the new stress-job features and YAML examples, see `arena-kaggle-agentic-competitor/docs/STRESS_TESTS.md`. The seven included examples are unchanged in scope; live research examples now enable offline robustness jobs.
