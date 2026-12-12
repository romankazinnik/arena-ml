# Arena 1.6.1

**An AI data science team with independent researchers, adversarial testing and deterministic verification.**

Arena is an open-source research framework for binary and single-label multiclass classification on tabular and text data. It supports Claude Cloud, Claude Code and Codex, with local training on macOS or Ubuntu. It is a research prototype, not a production ML platform or a security sandbox.

## Quick start — six commands

Download and extract the source ZIP (or clone this repository). Open a terminal in the repository root. Python 3.10+ and Bash are required.

```bash
./arena setup
./arena doctor
./arena kickoff demo
./arena list
./arena kickoff synthetic-fraud
./arena status synthetic-fraud
```

Approve the execution plan when prompted. The first three commands install and test Arena; the demo trains real CPU models on synthetic data and independently reproduces 300 predictions, without Kaggle or an AI account. Look for `status: PASS` and `independent_replay: true` in the final JSON output. Setup may need internet access for missing dependencies. The last two commands launch and monitor a real AI-assisted research run using the configured backend; an authenticated compatible agent CLI or cloud session is required.

On an existing machine, use `./arena setup --reuse` to prohibit dependency installations. Fresh setup creates a dedicated environment only if needed. Runtime files are isolated under `~/.arena-ml/v1.6.1/`; existing Arena versions and Python environments are not modified. If executable permissions are lost when unzipping, run `bash arena` instead of `./arena`.

## Choose an AI backend

| Backend | Setup | Launch example |
| --- | --- | --- |
| Claude Code (local) | `./arena setup --backend claude-local` | `./arena kickoff synthetic-fraud --backend claude-local` |
| Codex (local) | `./arena setup --backend codex` | `./arena kickoff synthetic-fraud --backend codex` |
| Claude Cloud | `./arena setup --backend claude` | `./arena kickoff synthetic-fraud --backend claude` |

Use `--reuse` with setup on a prepared machine. Cloud mode requires a synced Google Drive root (if necessary, specify `--drive-root "/path/to/My Drive"`). Open a new cloud chat, attach the generated cloud kit and paste `CLOUD_KICKOFF.md` from the new `arena_shared_v161` folder. Select a model/session that supports genuine independent role contexts. See [backend setup](docs/BACKENDS.md). Use the same `--backend` for status and other operations.

## Run Kaggle or your own problem

For Kaggle, join the competition, accept its rules and authenticate the Kaggle CLI first. Example on Ubuntu:

```bash
./arena kickoff santander --backend codex --submit
./arena status santander --backend codex
```

Omit `--submit` to avoid granting new unattended submission approval. With `--submit`, the approved execution plan authorizes bounded automatic submissions; account-wide limits still apply. Use `--data /path/to/data` to reuse a dataset, and `--download-models` to authorize missing approved model downloads.

| Included example | Focus |
| --- | --- |
| `demo` | Deterministic smoke test and independent replay |
| `synthetic-fraud` | Local fraud research and RED TEAM |
| `santander` | Binary numerical classification |
| `s5e8` | Binary mixed tabular classification |
| `watson` | Multilingual NLP, multiclass and adapter |
| `llmcf` | Multiclass probabilities and notebook submission |
| `ntl` | Grouped text classification and parquet notebook |

Create a new runbook and optional adapter using your own data:

```bash
./arena create-runbook --name my-task \
  --train /path/to/train.csv --test /path/to/test.csv \
  --description /path/to/task.md --metric pr_auc --id row_id --target label
./arena kickoff my-task
```

Use `./arena create-runbook --help` for time/group splits, text joining and one-hot target adapters. Review generated task definitions before execution.

## Architecture

```mermaid
flowchart TD
    L[Team Leader] --> G[Independent Grandmaster]
    L --> A[Independent RED TEAM]
    G --> E[Local Executor]
    A --> E
    E --> V[Deterministic Verifier]
    V --> L
    L --> F[Final model choice]
    F --> X[Predictions, code, reports and independent replay]
```

The Grandmaster and RED TEAM have distinct role contexts and objectives. The Auditor can propose independent slice, perturbation, bounded attack, train-exclusion and reweighting tests for tabular and text classification. Adaptive experiments use the public hold-out; the private hold-out is reserved for final evaluation. Role isolation is protocol-based, not an OS sandbox. Only use trusted code and authorized offline data.

## Hardware, validation and limitations

- macOS: CPU training; MPS neural training is not implemented. Ubuntu: CPU and compatible NVIDIA CUDA after model-readiness checks. Windows is out of scope.
- Existing environments and model caches are reused; no system driver or CUDA toolkit installation. GPU admission is conservative by default. [Optional experimental GPU sharing](tools/README.md) is available with explicit opt-in.
- The original 1.6.1 release passed 143 offline automated checks plus independent demo replay. The project author subsequently reported successful use on MacBook and Ubuntu. This is not certification of every backend, GPU, competition or notebook submission. See [validation](VALIDATION.md) and [publication checks](PUBLIC_RELEASE_CHECKS.md).
- Live Kaggle notebook submission, online fresh installs, physical GPU combinations and live provider role capabilities are not comprehensively validated. Results depend on models, data and provider access. There is no ongoing maintenance or support guarantee.

## Documentation

[Installation](docs/INSTALLATION.md) · [Operations](docs/OPERATIONS.md) · [Backends](docs/BACKENDS.md) · [Stress tests](arena-kaggle-agentic-competitor/docs/STRESS_TESTS.md) · [Full reference](REFERENCE.md) · [Source privacy](docs/PUBLICATION.md) · [Changelog](CHANGELOG.md)

Read the original article: [I Built an AI Data Science Team and Sent It to Compete on Kaggle](https://roman-kazinnik.medium.com/i-built-an-ai-data-science-team-and-sent-it-to-compete-on-kaggle-864543c052c1).

Arena is distributed under the [MIT license](LICENSE). Forks and research extensions are welcome. Datasets, model weights, private solutions, runtime files and credentials are not distributed.
