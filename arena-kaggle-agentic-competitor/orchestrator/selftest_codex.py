#!/usr/bin/env python3
"""Disposable, offline tests for the Codex-only additions."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
n = 0


def run(script, *args, expect=0, contains=None, env=None):
    global n
    r = subprocess.run([PY, str(ROOT / script), *map(str, args)], text=True,
                       capture_output=True, env=env, timeout=60)
    out = r.stdout + r.stderr
    assert (r.returncode == 0) == (expect == 0), (args, out)
    assert contains is None or contains in out, (args, out)
    n += 1
    print('PASS', script, *args[:1], contains or '', flush=True)
    return out


def main():
    with tempfile.TemporaryDirectory(prefix='codex_v14_test_') as t:
        root = Path(t) / 'arena_shared_codex'
        w, sh = root / 'arena_work' / 'demo', root / 'demo'
        for folder in ('control', 'jobs', 'reports'):
            (sh / folder).mkdir(parents=True)
        orch = 'orchestrator/orch.py'
        local = 'orchestrator/local_exchange.py'
        run(orch, 'init', w, 'demo', '--unattended', '--test-predictions-each-round')
        run(orch, 'init', w, 'demo', expect=1, contains='already exists')
        spec = w / 'competition.yaml'
        spec.write_text('name: demo\ndata: {id_column: id, target_column: label}\nholdout: {method: random_stratified}\n')
        run(local, 'publish', w, sh, spec, '--kind', 'spec')
        run(local, 'publish', w, sh, spec, '--kind', 'spec')
        spec.write_text(spec.read_text() + 'limits: {max_rounds: 3}\n')
        run(local, 'publish', w, sh, spec, '--kind', 'spec', expect=1, contains='conflicting spec')
        import hashlib
        old = hashlib.sha256((sh / 'control/competition.yaml').read_bytes()).hexdigest()[:16]
        (sh / 'reports/setup_spec_problems.md').write_text(f'Spec version: {old}\n')
        run(local, 'publish', w, sh, spec, '--kind', 'spec')
        # A synthetically requested GPU model must be refused without real-trial evidence.
        spec.write_text('name: demo\ndata: {id_column: id, target_column: label, group_column: prompt, train_only_columns: [prompt]}\n'
                        'holdout: {method: group}\ntask: {type: multiclass}\nmetric: {primary: balanced_accuracy}\n'
                        'adversarial_auditor: {fraudster_jobs: false}\ntext: {column: text, rungs: {encoder: {models: [tiny]}}}\n')
        run(local, 'publish', w, sh, spec, '--kind', 'spec', expect=1, contains='GPU readiness evidence missing')
        job = json.loads(run(orch, 'make-job', w, '--kind', 'experiment', '--round', 1, '--title', 'smoke',
                             '--steps', _steps(w), '--code', w/'code').strip().splitlines()[-1])
        z = Path(job['file'])
        run(local, 'publish', w, sh, z, '--kind', 'job')
        run(local, 'publish', w, sh, z, '--kind', 'job')
        run(local, 'inspect', w, sh, contains='"destination_present": true')
        (sh / 'jobs' / z.name).unlink()
        run(local, 'publish', w, sh, z, '--kind', 'job', expect=1, contains='checkpoint exists but destination is absent')
        (sh / 'reports' / (job['job'] + '_report.md')).write_text('finished')
        run(local, 'publish', w, sh, z, '--kind', 'job', expect=1, contains='report already exists')
        # 1.5.1 supports notebook adoption and must not silently downgrade it.
        kh = Path(t) / 'kaggle'; kh.mkdir()
        comps = Path(t) / 'competitions'; (comps / 'code').mkdir(parents=True)
        env = dict(os.environ, ARENA_KAGGLE_HOME=str(kh), ARENA_COMPETITIONS=str(comps), ARENA_SHARED=str(root),
                   ARENA_KAGGLE_EXE=f'{PY} {ROOT / "kaggle_part/_stub_kaggle.py"}', STUB_STATE=str(Path(t)/'stub.json'))
        kg = 'kaggle_part/kaggle_tool.py'
        run(kg, 'adopt', 'dummy-code', '--name', 'code', '--notebook-output', 'submission.csv', '--kaggle-user', 'test-user', env=env)
        run(kg, 'adopt', 'dummy-code', '--name', 'code', env=env)
        assert json.loads((kh / 'state/code.json').read_text())['notebook']['output_file'] == 'submission.csv'
    print(f'PASS all {n} Codex command checks')


def _steps(w):
    (w/'code').mkdir()
    (w/'code/smoke.py').write_text('print(1)\n')
    p = w / 'steps.yaml'
    p.write_text('steps:\n- name: smoke\n  run: [python, smoke.py]\n  timeout_minutes: 1\n')
    return p


if __name__ == '__main__':
    main()
