# Operations

Use the same `--backend` for all commands belonging to a run. A new backend means separate run state and approval. Run local CLI commands from the extracted source tree; no manual changes to legacy versions are needed.

| Goal | Command |
| --- | --- |
| Start a competition | `./arena kickoff s5e8 --backend codex --submit` |
| See live state and logs | `./arena status s5e8 --backend codex` |
| Continue an interrupted orchestrator | `./arena resume s5e8 --backend codex` (if state was initialized) |
| Recover worker before orchestrator initialized | `./arena start s5e8 --backend codex`, then `./arena launch s5e8 --backend codex` |
| Pause/resume jobs | `./arena pause s5e8`, `./arena continue s5e8` |
| Stop after current step | `./arena stop s5e8` |
| Revoke unattended submissions | `./arena revoke s5e8` |
| Restore standing approval | `./arena approve s5e8` (explicit plan approval) |
| Stop watcher only | `./arena stop-watcher s5e8` |
| Manual CSV submit | Revoke, stop watcher, check it is stopped, `./arena submit s5e8` |
| Manual notebook build | Revoke, stop watcher, `./arena notebook ntl --model MODEL_ID` |
| Manual recorded score | `./arena record ntl --model MODEL_ID --public-score SCORE` |
| Manual final export/replay | `./arena export NAME` (final choice and reviewed docs required) |

Workers use OS advisory locks and durable on-disk state, not tmux. A worker reported alive does not prove experiments are advancing; check the executor heartbeat, job status and the orchestrator's state. If no new jobs appear and current job is null, the executor is waiting for orchestration. Do not initialize a second run. A local orchestration-session lock prevents simultaneous launch of two leaders through this CLI. Cloud sessions require the operator to avoid opening a duplicate leader.

Kaggle submission is disabled unless explicitly approved. Caps are local to one run and are not a guarantee of account-wide availability. A revoke marker prevents subsequent watcher writes, but an in-flight remote call can finish. Manual submission checks for stopped watcher to avoid racing the same state. Real notebook submission may need one manual click; follow the watcher record. Code-competition submissions may upload private model artifacts, so grant approval only for permitted data/models.

GPU jobs use the existing CUDA-only ladder and actual short offline model trials. GPU availability checks are conservative and inspect known legacy executors and NVIDIA compute processes; no existing job is killed or paused. New runs can fall back to counts. Previously accepted GPU specs are not silently downgraded on resume. All versions still share hardware, so an unrelated job launched later can cause contention. Avoid running two GPU research runs at once.

The final exporter waits for the reviewed handoff and a READY final model. It writes a standalone `reproduce.py`, exact selected code, optional row-local adapter, pinned relevant dependencies, predictions, WRITEUP.md, HOW_TO_EXPLAIN_IT.md, RED_TEAM_REPORT.md and REPLAY.json into `~/.arena-ml/v1.6.1/exports/<backend>/<name>/`. It does not copy raw data, model weights or credentials. An exact replay mismatch refuses the export; non-exact policies report the difference rather than claiming equality. GPU exports need compatible separately obtained model weights and dependencies. The default independent replay happens after reviewer handoff; if that handoff is incomplete, use the manual export command once the files exist.
