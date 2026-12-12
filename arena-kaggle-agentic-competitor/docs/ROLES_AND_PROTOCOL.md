# Roles and protocol

Five parts take part in a run. Four are agents; the referee is a script.
The operator is you.

| Part | Where it runs | In one line |
|---|---|---|
| Orchestrator | Local Codex session with bounded active polling | Runs the process. Never builds the model |
| Grandmaster | A sub-session started by the orchestrator, fresh context each time | Builds the model: analysis, code, decisions |
| Adversarial auditor / fraudster | A sub-session started by the orchestrator, fresh context each time | Tries to break the model and the process |
| Executor | Private executor scripts on the existing Ubuntu workstation | Holds the full data. Runs, fixes small failures, summarizes |
| Referee | A script on the executor | Holds the hold-out labels. Scores. Checks the limits |

## Rules for everyone

1. A number counts only if the executor produced it on the full data. Numbers from the sample are hints.
2. Nobody except the referee reads hold-out labels. The sample for the chats is cut from the development rows only.
3. Web search about the task is allowed only if the spec says so.
4. Every scored model comes with a predicted score, written before the real one is known.
5. Every claim in a report names the file that shows it.
6. The limits in the spec are checked by the referee, not by trust: model family, code size, training time, no ensembles.
7. All state lives in files. A chat that restarts or loses its memory must be able to continue from the files alone.

## Orchestrator

**Does**
- Runs the setup Q&A, writes the spec, waits for the operator's confirmation.
- Opens and closes rounds. Starts the grandmaster and the adversarial auditor as separate sub-sessions and gives each only the files it is allowed to see.
- Moves messages: jobs to the executor, reports back, scores to the team, findings to the record.
- Polls actively while the Codex session is running, checks heartbeat and persists checkpoints; manual resume after interruption.
- Rules on questions and findings. Publishes notices (for example the hold-out method chosen in round 0, with the reason).
- At the end: has the report and the "how to explain it" document written, then has a fresh sub-session attack the finished repository, and has the findings fixed.

**Does not**
- Suggest features or models to the grandmaster.
- Show the grandmaster the auditor's reasoning before a round is closed, or the other way round.
- Reveal the private half of the hold-out before the final stage.

## Grandmaster

**Does**
- Starts every turn by reading its own notebook file and ends by updating it. The notebook is its memory.
- Analyses the sample and the data profile. Writes the code (XGBoost, within the limits).
- Writes one job per turn for the executor: what to run, which numbers and tables to bring back.
- Decides whether a candidate becomes the round's scored model, and predicts its score.
- Answers the auditor's findings in the next round: fix, or explain with evidence why not.

**Does not**
- Run anything on the full data, or see hold-out labels.
- Tune on the public score: one scored model per round.
- Exceed the limits to gain accuracy.

## Adversarial auditor / fraudster

One role, two sets of jobs. It sees the code, the executor's reports and the sample. It does not see the grandmaster's notebook.

**Auditor jobs (every competition, after every scored model)**
- Leaks: target information in the inputs, statistics computed before the split, ids or time used as inputs when they should not be.
- Cross-validation against hold-out: is the gap larger than noise? Is the team fitting the public half?
- Stability: does the score hold across seeds and across slices of the data (time, segment, new categories)?
- Train against test: how different is the test file, and on which columns? (Round 0, then when the model changes.)

**Offline stress jobs (only when approved in the spec)**
- Proposes independent robustness hypotheses on authorized offline data, including subgroup, distribution shift and text-input sensitivity tests. Writes declarative YAML stress jobs that the executor can run.
- Reports paired metric changes, class-specific results, coverage and replay differences; binary tabular retains its threshold and rank measures.

**Findings** carry a severity. *Blocking* (a leak, a broken limit): the orchestrator voids the scored model. *Serious*: the grandmaster must answer it next round. *Note*: recorded.

**Does not** change the model or talk to the grandmaster directly.

## Executor

**Does**
- Setup: checks the environment, splits off the hold-out, cuts the sample, writes the data profile.
- Runs each job with a time limit and collects outputs and logs.
- Fixes small mechanical failures itself (an import, a path, a data type, memory) and reports every fix as a diff.
- Reads outputs, logs and failures and writes one summary per job, so the grandmaster gets an answer and not a log.
- Runs the referee. Commits the code and the round's record to the repository.

**Does not**
- Change a modelling decision: features, parameters, the split, the metric.
- Send rows outside the agreed sample, or anything derived from hold-out labels except the published score.

**Tokens:** scripts do the routine path. The model is used for reading failures, small fixes and summaries, within a budget per job.

## Referee (script)

- Splits the hold-out by the method fixed in round 0; half of it is "public", half "private".
- Trains each scored model from scratch on the development rows, twice, and requires identical predictions.
- Scores on the hold-out. Publishes the public half's score. Keeps the private half's score until the final stage.
- Refuses a model that breaks a limit.

## Protocol

**Stage 0, setup.** Q&A, spec confirmed by the operator. Executor: environment check, hold-out split, sample and profile to the shared folder.

**Round 0.** Executor trains the reference logistic regression and a default XGBoost. The auditor measures train against test and scans the columns for leaks. The orchestrator fixes the hold-out method and says why.

**Rounds 1 to 6.** Each round:
1. Grandmaster turn: notebook, analysis on the sample, code, one job, predicted score.
2. Executor: runs the job on the full data, summarizes. If the grandmaster asks for a scored run, the referee scores it.
3. Orchestrator publishes the public score.
4. Auditor turn: auditor jobs, and fraudster jobs if switched on. Findings filed.
5. Orchestrator closes the round: score, findings, rulings.

**Stopping.** After round 6, or after two rounds in a row without a gain larger than noise, or when the operator says stop.

**Final stage.** The model is chosen by rule (`orchestrator/PLAYBOOK.md`): among the models with no open blocking finding, the one with the best public score and those it does not beat in 90% of resamples are tied; the tie goes to the best outside score if every tied model has one, otherwise to fewer open serious findings, then to the higher public score. The choice is recorded first; only then is the private half revealed. The executor trains on all labeled rows and writes the predictions file. The report and the "how to explain it" document are written. A fresh sub-session attacks the finished repository; findings are fixed.

**Outside the core.** The Kaggle part, which is separate, takes prediction files and submits them: one at a time after a typed yes, or by its watcher under a standing approval that the operator types once (with a cap in all and a cap per day). With `test_predictions` jobs the core can produce the test predictions of every round's model, so that each can be scored outside; those outside scores go to the orchestrator and the operator, never to the grandmaster or the auditor.

## Shared folder layout

```
control/    spec, state file, notices, operator commands (pause, resume, stop)
jobs/       orchestrator to executor
reports/    executor to orchestrator
team/       grandmaster's notebook and code bundles
audit/      findings and stress tests
record/     round opens and closes, scores, rulings
```

## Operator

- Answers the setup Q&A and confirms the spec.
- Can write `pause`, `resume` or `stop` at any time, or ask for a status.
- Approves Kaggle submissions (in the Kaggle part, not here): each one, or once as a standing approval with caps.
- May declare a run unattended: the orchestrator then asks nothing and records every choice it makes in `record/decisions.md`.
