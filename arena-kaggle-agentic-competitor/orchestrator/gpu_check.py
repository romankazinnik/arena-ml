#!/usr/bin/env python3
"""Run the existing 1.4 offline GPU trial on only the requested models."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from local_exchange import atomic
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
from arena import config, doctor, machine


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('models', nargs='+', help='encoder:folder or small_llm:folder')
    a = p.parse_args()
    os.environ.pop('ARENA_FAKE_GPU', None)
    os.environ['ARENA_HALF_PRECISION'] = '1'
    requests = []
    for token in a.models:
        rung, sep, model = token.partition(':')
        if not sep or rung not in config.GPU_RUNGS or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', model):
            p.error(f'invalid model request: {token}')
        if (rung, model) not in requests:
            requests.append((rung, model))
    report = doctor.Report()
    gpu = machine.gpu(refresh=True)
    evidence = {'utc': datetime.now(timezone.utc).isoformat(), 'versions': machine.versions(),
                'gpu': gpu, 'half_precision': '1', 'models': []}
    # Invalidate stale evidence before running any tests.
    atomic(a.output, (json.dumps(evidence, indent=2)+'\n').encode())
    if not doctor._gpu(report) or not gpu.get('cuda'):
        sys.exit('FAIL no verified real CUDA training step; GPU rungs stay closed')
    for rung, model in requests:
        cfg = config.models_root() / model / 'config.json'
        sha = hashlib.sha256(cfg.read_bytes()).hexdigest() if cfg.is_file() else None
        if sha is None:
            ok, detail = False, ['Missing model config.json']
        else:
            ok, detail = doctor.trial(model, rung, half_precision=True)
        result = {'rung': rung, 'model': model, 'passed': bool(ok), 'config_sha256': sha, 'detail': detail}
        evidence['models'].append(result)
        atomic(a.output, (json.dumps(evidence, indent=2)+'\n').encode())
        print(('PASS ' if ok else 'FAIL ') + rung + ':' + model + ' — ' + ' | '.join(detail), flush=True)
    print('GPU readiness evidence:', a.output)
    if not all(x['passed'] for x in evidence['models']):
        sys.exit('FAIL one or more models did not pass. Exclude them from the spec or repair and rerun all desired trials.')


if __name__ == '__main__':
    main()
