# Independent stress jobs — Arena 1.6.1

The scientific auditor is always part of a conforming live research run. The separate, optional stress-job capability is enabled by the approved specification:

```yaml
adversarial_auditor:
  auditor_jobs: true
  fraudster_jobs: true  # historical key; also enables non-adversarial robustness tests
  stress_fpr: 0.01      # binary classification only
```

This works with binary and single-label multiclass classification, including text inputs. Multiclass models can produce hard labels or probability vectors. The verifier, not an AI role, executes the stress jobs. The shipped research examples enable stress jobs; the deterministic `demo` remains a small no-agent smoke test. When generating a new runbook, `--domain-adversary` enables the same capability. No new dependencies are required.

## Five existing job kinds

| Kind | Meaning | Result |
|---|---|---|
| `slice` | Select a subgroup without changing input | Primary metric and class support/recall, or binary threshold metrics |
| `perturb` | Apply approved deterministic input changes | Before/after metrics on the same public rows |
| `attack` | Bounded offline search over declared input variants | Worst selected true-class confidence/correctness (legacy binary tabular: lower positive score); aggregate results only |
| `train_exclude` | Remove a group from development data and retrain | Compare seen/unseen subgroup performance; retain all training classes |
| `reweight` | Reweight observed validation strata toward the observed test-file mix | Weighted metrics; multiclass/text also report overlap, effective sample size, largest weight |

The auditor specifies a falsifiable hypothesis, expected direction, controls and an acceptance criterion in its notebook before the test. The Team Leader checks the YAML against the actual columns and dispatches a `stress` job for the **explicit scored submission ID**. The executor validates the YAML and runs approved tests. The public reports and the audit inbox contain aggregate evidence. Previous tests remain in the competition's private executor directory and should be replayed on each later scored model; use a new test name when changing its meaning.

## Examples: synthetic or authorized data only

Each YAML file contains one mapping, with unique `name`, `kind`, and `why`. The existing `where` grammar supports exact values, a list of values, or comparison operators (`gte`, `lte`, `gt`, `lt`, `ne`). `where: {}` selects all public rows for `slice` and `perturb`. The generic `attack` evaluator also uses all public rows when no selection is supplied; legacy binary-tabular `attack` defaults to positive rows.

```yaml
name: segment_check
kind: slice
why: evaluate a previously specified subgroup
where: {segment: example_group}
```

```yaml
name: text_format_check
kind: perturb
why: assess sensitivity to spacing in the model's text input
where: {}
set: {text: {text_op: normalize_whitespace}}
```

Replace `text` with the configured `text.column`. Supported text transformations:

- `normalize_whitespace`: collapse whitespace and strip surrounding spaces.
- `lowercase`, `uppercase`: deterministic case changes.
- `truncate_chars` with `chars: 256`: retain the first N characters.
- `mask_every_nth_word` with `every: 10`: replace every Nth whitespace-delimited word with `[MASK]`.

Other modeled columns support the existing scalar or `value`, `min`, `max`, `scale` rules. Generic `attack.options` supports lists of such rules and text transformations. Legacy binary tabular `attack.options` retains its scalar-value contract.

A transformed string may change the correct label. For authorship, entailment, sentiment, or preference comparisons, even apparently simple text changes may matter. Report such experiments as **sensitivity**, not demonstrated adversarial success, unless label preservation is independently justified. On adapted data, stress jobs act on the **adapted model input**, not original raw files. Avoid modifying one redundant text copy while leaving another inconsistent, or disclose exactly which copy is tested.

## Scientific controls

- The private hold-out is not evaluated during stress research. The original private final-selection reveal remains unchanged. The verifier uses public labels internally for class selection and scoring; they are not passed to prediction scripts.
- For the new generic evaluator, altered inputs and unaltered controls use the same retrained baseline on the same public cohort. The report also records the previously saved baseline metric and the largest replay difference; interpret differences carefully for nondeterministic GPU training or models using input-file statistics.
- The legacy binary tabular evaluator retains its established threshold/rank report (strict greater-than at the FPR threshold), now on the public half only.
- Binary text reports ROC AUC, PR-AUC where both classes exist, and recall/FPR at the unaltered public threshold for paired tests. Multiclass reports primary metric, accuracy, balanced accuracy, macro F1 and per-class recall/support. Probability models also report negative log loss and changes in true-class score. All primary scores follow the existing higher-is-better convention, including negative log loss.
- A slice without support or a metric requiring absent classes is inconclusive, not a passed robustness test. Reweighting only estimates performance on observed support. If the test file is a tiny visible example of a hidden Kaggle test, it is not a representative sample unless evidence supports that claim.
- IDs, targets, train-only columns and internal hold-out flags cannot be modified as modeled features. Prediction files are checked for exact IDs, finite values, known classes, and valid class-probability sums. Constant predictions are allowed **in stress results only** so collapse is measured rather than hidden by rejection.
- No arbitrary Python from stress YAML is executed. All model-code execution remains under the existing Arena protocol and its limits; role isolation is not a hardened OS security boundary.
- A stress job has a shared train/predict subprocess time budget of four times the model's declared training limit, at most 20 approved tests, at most three greedy search steps and 100,000 candidate rows per search. The generic search also rejects a candidate memory estimate above 256 MiB. These are conservative limits, not a complete resource sandbox.

## Scope

This is an extension of the current CSV-based classification interface, not native image, audio, video, regression or arbitrary tensor support. Such modalities need a separate input adapter, prediction contract, metrics and controlled transformation registry. No model weights, datasets, live credentials or online services are required for the offline tests.

Run the focused synthetic tests from the distribution root with the existing compatible Python:

```bash
python tests/test_stress.py
```

The complementary numerical contract test is `python tests/test_stress_contract.py`.
