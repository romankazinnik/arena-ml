# Arena 1.6.1 — validation report

## Release decision

**Release candidate for operator acceptance testing.** This is the independent-Auditor extension of the supplied 1.6.0 source, including the separately issued legacy Kaggle CLI preflight correction. No user computer, account, live competition, earlier Arena installation or repository was modified. Setup uses separate versioned runtime and Drive folders and can reuse an existing interpreter without installing packages (`--reuse`). No new Python dependencies for the stress extension.

## New stress-job coverage

All five existing job kinds (`slice`, `perturb`, `attack`, `train_exclude`, `reweight`) were executed using real local training and prediction subprocesses on generated data in each of the following combinations. The text cases additionally exercised deterministic whitespace normalization, truncation and a bounded search over text changes. These are small synthetic CPU tests, not real competition performance tests.

| Task | Prediction format | Result |
|---|---|---|
| Binary tabular | Binary score | PASS |
| Binary text / mixed features | Binary score | PASS |
| Multiclass tabular | Hard labels | PASS |
| Multiclass tabular | Class probabilities | PASS |
| Multiclass text / mixed features | Hard labels | PASS |
| Multiclass text / mixed features | Class probabilities | PASS |
| Stress grammar and deterministic text operations | Input contract | PASS |

`tests/test_stress.py`: **7/7 passed, 98.405 seconds.** Includes synthetic class names such as `NA`, actual subprocesses, public-only result checks, protected-column checks, and valid subgroup reweighting. All five registered text operations were checked. The tested text search uses synthetic inputs only. A real built-in word-count text-model stress job was additionally exercised by the inherited text integration suite.

`tests/test_stress_contract.py`: **4/4 passed.** Checks weighted/unweighted primary-metric agreement with unit weights for every supported metric and applicable output contract; class-aware scoring; empty and unsupported cohort handling; protected and malformed input rejection; mixed-feature transformations without mutating the original data.

## Regression and integration tests rerun for 1.6.1

| Suite | Result | Evidence / scope |
|---|---|---|
| Inherited binary scientific regression (sections 1–8) | 67/67 PASS | 268 s; setup, reference and baseline, experiments, rejection, scored models, stress jobs, final predictions, private reveal, pause/resume and orchestrator helpers |
| Multiclass and adapter regression (sections 9–9c) | 27/27 PASS | 113 s; includes actual multiclass stress dispatch, class and probability contracts, adapters and ROC AUC |
| Text regression (section 10) | 20/20 PASS | 66 s; counts models, grouped holdout, actual text stress dispatch, rung gates and missing GPU/model handling; neural GPU execution skipped |
| Codex command self-test | 15/15 PASS | Atomic exchange, job/checkpoint reconciliation, spec validation and GPU evidence gate; no live agent |
| Portable release integration | 3/3 PASS | 135.528 s; reuse, idempotence, protected roots, offline fresh-install failure/recovery, generator, workers, simulated Drive staging |
| End-to-end deterministic demo | PASS | 3 jobs; 300 test predictions; standalone export with exact independent replay; no live AI |
| Source privacy scan, syntax and packaging | PASS | Pattern scan and exclusion of private artifacts; Python syntax, shell syntax, SHA-256 manifest and ZIP CRC checks performed at packaging |

The inherited binary tabular stress report format is retained, but adaptive stress tests now evaluate the public half only. The independent private reveal remains in the final scientific workflow. The generic evaluator uses the existing train/predict contract and validates outputs; its typed transformations and metric calculations do not run arbitrary YAML code. Role isolation remains protocol-based, not a hardened OS sandbox.

## Generality and limitations

The general-purpose stress evaluator supports the current Arena single-label classification interface, numerical and categorical CSV features, configured text columns and mixed features. It is not a native image, audio, video, regression, multi-label or arbitrary tensor training framework. Extending to those formats requires further data/model adapters, prediction contracts, metrics and validated transforms. The six tested task/output combinations are the concrete scope of this release. Text changes can alter semantic ground truth; interpret them as sensitivity tests unless label preservation is justified. Reweighting cannot establish performance on unsupported strata. Runtime/candidate bounds reduce but do not eliminate compute risk. GPU stress jobs may require expensive model retraining; not every test will fit the approved time budget. Empty or failed tests are not robustness passes.

The tests were run in a Linux CPU container. Real GPU encoder/small-LLM training, authenticated Claude and Codex independent agents, actual Mac execution, online fresh dependency installation, live Google Drive synchronization, and real Kaggle submissions remain unverified. PyArrow and Transformers were unavailable in this container. The previous 1.6.0 simulated Kaggle CSV regression passed 24/24, but the previous parquet notebook test was blocked by missing parquet support; the complete Kaggle regression was not rerun for 1.6.1. The legacy Kaggle CLI preflight fix is included; live compatibility still needs confirmation. Apple MPS neural training is not implemented in the inherited templates; CPU fallback is available.

## Repeatable tests

From the extracted source, using a compatible Python interpreter:

```sh
python tests/audit_public.py
python tests/test_stress.py
python tests/test_stress_contract.py
python tests/test_release.py
python arena-kaggle-agentic-competitor/orchestrator/selftest_codex.py
python arena-kaggle-agentic-competitor/core/run.py selftest --verbose
```

The included CI workflow runs the offline stress and release tests on Ubuntu and macOS Python 3.11/3.12 once configured on GitHub. Those hosted jobs have not been run here. Before publication, do an independent secret/license review and real-machine acceptance testing. The source scan does not guarantee absence of all possible secrets. Do not upload your personal runtime or Drive folders.

## Subsequent operator feedback and public packaging

The project author subsequently reported that 1.6.1 works on both MacBook and Ubuntu. No machine logs or exhaustive live acceptance matrix were supplied for this packaging step, so the original automated evidence and remaining limitations above are retained. See `PUBLIC_RELEASE_CHECKS.md` for the fresh packaging checks. Optional shared-GPU helpers are distributed separately from the default execution path; actual concurrent GPU training is not certified.
