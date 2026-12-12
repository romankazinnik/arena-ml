# Arena 1.6.1

**New:** the independent Auditor can execute stress jobs on binary and multiclass tabular and text classification. See [stress-job guide](arena-kaggle-agentic-competitor/docs/STRESS_TESTS.md).

**A small AI data-science team, with an independent verifier and an adversarial research role.**

Arena is an experimental research framework for binary and single-label multiclass classification. It coordinates independent researcher and RED TEAM contexts, executes training locally, and uses deterministic scoring and hidden hold-out data. It is not a production fraud system or a hardened security sandbox. The public prototype is provided as-is; forks and experiments are welcome, with no promise of ongoing maintenance.

## Start here: three commands

Unzip the release into a new folder, open a terminal in `Arena_1.6.1`, and run:

```sh
./arena setup
./arena doctor
./arena kickoff demo
```

Type `yes` at the smoke-test plan. This **offline deterministic demo** trains real models, evaluates them, generates test predictions, and independently retrains/replays the exported solution. It uses no AI account, Kaggle account, internet, or GPU. It is not evidence that live agents have run. A successful demo ends with `PASS export` and a `status: PASS` JSON result.

The setup looks for a compatible Python 3.10+ environment and verifies that it can train a small XGBoost model. It reuses a working environment without installing anything into it. If none is found, it creates an isolated venv and installs dependencies **only in that venv**. A fresh environment may require network access, a Python distribution, or an OS prerequisite such as libomp on macOS. No sudo, system driver changes, Conda changes, or legacy Arena modifications are attempted.

All new runtime state lives under `~/.arena-ml/v1.6.1/`. The original source tree remains portable. The optional `ARENA161_HOME` override must point to a dedicated directory named `v1.6.1` and cannot be a legacy Arena path. Existing Arena 1.4, 1.5, 1.5.1 and 1.6.0 directories are never upgraded in place. Existing CPUs/RAM/storage and Kaggle account-wide limits are shared; do not assume independent physical resources.

### Choose a backend

| Backend | What it does | Command |
| --- | --- | --- |
| Claude Code (local) | Local CLI and exchange, on Mac or Ubuntu | `./arena kickoff synthetic-fraud --backend claude-local` |
| Codex (local) | Local CLI and exchange, on Mac or Ubuntu | `./arena kickoff synthetic-fraud --backend codex` |
| Claude (cloud) | Cloud orchestration with local executor and a synced Drive exchange | `./arena kickoff synthetic-fraud --backend claude` |

On macOS, setup prefers an existing Claude Code installation; otherwise it chooses an available local CLI. The offline demo works regardless of provider. For the cloud backend, a synced Google Drive root and a Claude environment with genuine isolated sub-agents, shell and Drive capabilities are required. Set it up with `./arena setup --backend claude`; if discovery is ambiguous, use `--drive-root "/path/to/My Drive"`. The launcher creates a **new** `arena_shared_v161` folder and gives you the kit and kickoff to attach to a cloud session. It cannot create or authenticate a cloud chat by itself. See [backends](docs/BACKENDS.md). Do not move existing Drive folders.

Live agents need their own authenticated CLI or cloud session and the required role-spawning capabilities. The installer cannot bypass provider authentication or approval prompts. The system stops rather than pretending a missing independent agent exists. Codex and local Claude can be interrupted and resumed; cloud automatic wake-up is possible only if the host actually exposes a supported mechanism.

### Run a real problem

```sh
./arena list
./arena kickoff s5e8 --backend claude-local --submit
./arena status s5e8 --backend claude-local
```

`--submit` is explicit opt-in to unattended Kaggle writes. The one execution plan asks for approval once and lists the local submission caps. Without this flag, the watcher never receives a new standing approval. Join the competition and accept its rules in your Kaggle account; authenticate Kaggle if needed. Late submissions may be scored without an official leaderboard rank. Live competition eligibility, CLI authentication and the account's remaining limits are not guaranteed by Arena.

Use `--data /path/to/folder` for already downloaded `train.csv`/`test.csv` and official sample submission where needed. Missing permitted competition files may be downloaded by the Kaggle CLI. Use `--download-models` to authorize downloading missing approved models; without it Arena uses already present and validated models, or the CPU text-count rung. It does not download every model during setup.

### Create a new runbook

```sh
./arena create-runbook --name my-task \
  --train /path/to/train.csv --test /path/to/test.csv \
  --description /path/to/task.md --metric pr_auc --id row_id --target label
./arena kickoff my-task
```

The generator validates the actual CSV schema, proposes a spec and produces local/cloud kickoff files. `--time` or `--group` selects temporal or grouped validation; `--join-text premise hypothesis` and `--onehot class_a class_b class_c` generate and validate row-local adapters. For Kaggle use `--kaggle official-slug` and provide its authoritative metric, format and downloaded data. Complex/custom adapters and ambiguous target semantics require a review. `create-runbook --help` lists options. Generated runbooks live outside this repository and may contain private data descriptions, so do not commit them without review.

## Six main commands

| Command | Purpose |
| --- | --- |
| `./arena setup` | Discover or create a reusable machine environment |
| `./arena doctor` | Validate machine and core |
| `./arena list` | List seven examples and local definitions |
| `./arena create-runbook ...` | Generate validated task definition and adapter |
| `./arena kickoff NAME` | One plan, then unattended local workers and orchestration handoff |
| `./arena status NAME` | Workers, experiment progress, scores, export evidence |

Advanced operations: `resume`, `start`, `pause`, `continue`, `stop`, `approve`, `revoke`, `stop-watcher`, `submit`, `notebook`, `notebook-test`, `record`, `gpu-check`, `export`. Use `--backend` consistently for a run. See [operations](docs/OPERATIONS.md).

## Architecture

```mermaid
flowchart TD
  R[Runbook + optional row-local adapter] --> L[Team Leader]
  L --> G[Independent Grandmaster]
  L --> A[Independent RED TEAM]
  G --> Q[Experiment proposals]
  A --> Q
  Q --> E[Local Executor]
  E --> V[Deterministic Verifier]
  V --> L
  L --> F[Final choice before private reveal]
  F --> X[Predictions + reviewed reports + independent replay]
```

The same scientific core supports both local and cloud exchange. The default research protocol limits one scored model per round, six rounds, 400 solution-code lines, and no ensembles or solution searches. The RED TEAM formulates independent hypotheses and executor experiments; blocking evidence of leakage or invalid methodology voids a candidate. Domain robustness is configured in the runbook and is restricted to authorized offline tests. Isolation is **protocol-based**, not OS security isolation. Run trusted agents, adapters and models only.

## Examples

| Name | Task | Demonstrates |
| --- | --- | --- |
| `demo` | Tiny synthetic binary classification | Credential-free smoke test; use `--agent` for real agent handoff |
| `synthetic-fraud` | Synthetic binary classification | Time validation, offline RED TEAM, local export |
| `santander` | Binary tabular | ROC AUC |
| `s5e8` | Binary mixed tabular | Numeric/categorical features |
| `watson` | Multilingual text multiclass | Text adapter, CPU counts or validated CUDA encoder |
| `llmcf` | Preference classification | One-hot/text adapter, per-class probabilities and notebook |
| `ntl` | Model identification | Prompt-grouped split and parquet notebook |

Datasets and pretrained weights are not included. Each competition's terms apply. No confidential problem or solution is distributed.

## Hardware and support

- **Ubuntu/Linux:** CPU and compatible NVIDIA CUDA. Existing working GPU environments are preferred. GPU rungs require real offline readiness trials; no driver or CUDA toolkit is automatically installed. Existing jobs are conservatively protected; GPU training may be deferred to CPU counts on a new text run.
- **macOS (Intel / Apple Silicon):** CPU support targeted. Apple MPS is detected but the inherited neural execution path is CUDA-specific; this candidate uses CPU counts on Macs rather than claiming MPS training works. Real Mac acceptance remains required.
- Windows is out of scope. Fresh installs are network-dependent; the supplied offline test harness cannot certify wheel downloads on real Macs or NVIDIA systems.

## Release status

This is the **1.6.1 release candidate**. See [VALIDATION.md](VALIDATION.md) for measured tests and outstanding acceptance checks. Do not call it a cross-platform certified release until the actual Mac/Claude and Ubuntu/Codex acceptance tests pass. The 5–10 minute active-user setup target is a design goal, not a measured guarantee. In particular, the cloud handoff, live providers, real Kaggle submission and RTX GPU training must be validated in their actual environments.

## Source and license

One inherited scientific core under `arena-kaggle-agentic-competitor/`; backend-specific documentation and transport under `backends/`; portable bootstrap/management at the root. The original MIT license and copyright attribution are retained. No prior development conversation, personal recovery archive, private dataset, account token, machine log, or Git history is part of this release. The original public article is the conceptual reference; the diagrams here are reconstructed from its architecture, not copied from a private source file.

Read [architecture](docs/ARCHITECTURE.md), [installation](docs/INSTALLATION.md), [operations](docs/OPERATIONS.md), [privacy and release gate](docs/PUBLICATION.md), and [validation](VALIDATION.md).
