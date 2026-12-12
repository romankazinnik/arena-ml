# Changes

## 1.6.1 release candidate — generalized Auditor

- Extend the existing stress-job contract to binary text and hard-label/probability multiclass tabular and text tasks. Keep binary tabular reporting.
- Add deterministic text transformations, paired public-cohort replay, class-aware metrics and weighted distribution-shift coverage.
- Validate stress schemas and prediction contracts, protect identity/label columns, bound candidate searches and time, and keep private hold-out labels out of adaptive stress evaluation.
- Update both orchestration playbooks, prompts, examples and runbook generator.
- Include the previously delivered Kaggle legacy CLI preflight fix. Reuse prior 1.6.0 environment, Drive root and eligible source datasets read-only; use a separate 1.6.1 runtime and exchange.
- New offline stress regression suite. No dependency changes. See `VALIDATION.md` for measured results and limits.

## 1.6.0 release candidate

- One shared 1.5.1-derived scientific core, retaining the corrected automatic notebook submission and manual fallback pipeline.
- Portable, reuse-first Mac/Linux bootstrap; new isolated venv only when required. Versioned private runtime and public exchange separate from legacy deployments.
- Unified CLI, local Claude Code/Codex handoffs and original-style Claude cloud handoff.
- Replaced tmux-dependent launch with locked background workers, durable logs and conservative GPU resource checks.
- Seven examples, including an offline deterministic smoke test and a generic synthetic local fraud research task.
- Schema-based runbook/adapter generator, including text joining and one-hot labels.
- Independent RED TEAM research instructions and reviewed final-delivery marker with replay export.
- Source-only privacy gate, automated regression tests and candidate release checks. See VALIDATION.md for actual test evidence and limitations.

### Public source packaging
- Simplified quick-start README and retained detailed reference.
- Included the two separately delivered opt-in GPU helpers in `tools/`, without changing the default GPU policy or the tested scientific core.
- Extended ignore rules and reran source/package checks. See `PUBLIC_RELEASE_CHECKS.md` for scope.
