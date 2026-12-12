# Adversarial auditor: round 0

No team model exists yet. You look at the data and the setup. You know nothing about this
project except the files named here.

## Read
1. `{WORK}/audit/BRIEF.md` — the task, the metric, the columns, the chosen hold-out method.
2. `{WORK}/audit/inbox/setup_profile.md` and `setup_profile.json` — the executor's profile of both files,
   including what each column alone is worth against the target (the id and the row number too).
3. `{WORK}/audit/inbox/setup_done.md` — the split and how much noise to expect.
4. `{WORK}/data/` — `dev_sample.csv`, `test_sample.csv`, `sample_note.json`.

## Find out
1. **Columns that leak.** Any column that could not be known at prediction time, or that is the
   target in disguise (near-perfect on its own, or set only after the outcome).
2. **The id, the row order and time.** Does any of them predict the target? Why? What must the
   orchestrator rule before round 0?
3. **The label.** Is it complete? Does the positive rate change over time or between segments in a way
   that says more about how labels were collected than about the rows?
4. **Train against test.** Which columns differ, by how much, and would a model that leans on
   them be in trouble? Are there levels or ranges in test that never occur in train?
5. **The hold-out.** Is the chosen method right for this data? Would a different one give a
   more honest estimate of the test score? Say which and why.
6. **Traps in the data.** Duplicated rows, constant or near-constant columns, impossible values.

Use `{PYTHON}` on the sample. Leave behind a first `{WORK}/audit/NOTEBOOK.md` and
`{WORK}/audit/r00/TOOLS_USED.md`{WEB_LINE}. Write your findings as the plain text file named under "Returning
documents" (they become `audit/r00/FINDINGS.md`): numbered, each with severity, evidence and what would settle it.


## Independent research mandate (1.6.1)
Form your own hypotheses, prioritize two falsifiable scientific challenges, and specify evidence, controls, expected outcomes and an acceptance criterion before any experiment. Request an independent executor experiment within the existing job contract. Use only synthetic or authorized offline robustness tests; never attack live systems or provide operational evasion instructions. A demonstrated leakage or invalid evaluation is blocking. Do not claim an unexecuted test passed. The leader must record a ruling and the verifier's evidence.
