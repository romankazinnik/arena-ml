#!/usr/bin/env python3
"""Local publication for Codex. No job execution, no private executor access."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from datetime import datetime, timezone


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.part', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(path):
    return json.loads(path.read_text())


def checkpoint(path, data):
    atomic(path, (json.dumps(data, indent=2) + '\n').encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    for cmd in ('publish', 'inspect'):
        q = sub.add_parser(cmd)
        q.add_argument('work', type=Path)
        q.add_argument('shared', type=Path)
        if cmd == 'publish':
            q.add_argument('source', type=Path)
            q.add_argument('--kind', choices=('job', 'spec', 'spec-update'), required=True)
    a = p.parse_args()
    w, shared = a.work.resolve(), a.shared.resolve()
    st = read_json(w / 'state.json')
    if shared.name != st['competition'] or shared.parent.name != 'arena_shared_codex' or w != shared.parent / 'arena_work' / shared.name:
        p.error('work and shared must be separate matching competition children of the local Codex project')
    if not shared.is_dir() or not (shared / 'control').is_dir() or not (shared / 'jobs').is_dir():
        p.error('executor shared folders not ready')
    for folder in ('control', 'jobs', 'reports'):
        if (shared / folder).is_symlink():
            p.error('unsafe symlink in shared folders')
    cpdir = w / 'dispatch'
    if a.cmd == 'inspect':
        for f in sorted(cpdir.glob('*.json')):
            c = read_json(f)
            dest = shared / c['destination']
            c['destination_present'] = dest.is_file()
            c['report_present'] = bool(c.get('report') and (shared / c['report']).is_file())
            print(json.dumps(c))
        return
    src = a.source.resolve()
    if not src.is_file() or not src.is_relative_to(w):
        p.error('source must be a file within work')
    data = src.read_bytes()
    sha = digest(data)
    if a.kind == 'job':
        m = re.fullmatch(r'(j\d{4,})_[A-Za-z0-9_-]+\.zip', src.name)
        if not m or src.parent != w / 'outbox':
            p.error('use the ZIP produced by orch.py make-job in outbox')
        jid = m.group(1)
        if st.get('jobs', {}).get(jid, {}).get('file') != src.name:
            p.error('job does not match durable orchestrator state')
        import zipfile
        import yaml
        with zipfile.ZipFile(src) as z:
            if z.testzip() is not None or yaml.safe_load(z.read('job.yaml'))['id'] != jid:
                p.error('job archive failed identity/integrity check')
        dest = shared / 'jobs' / src.name
        report = f'reports/{jid}_report.md'
        cp = cpdir / (jid + '.json')
        if (shared / report).exists():
            p.error('report already exists; file it rather than redispatching')
        if any(p != dest for p in dest.parent.glob(jid + '_*.zip')):
            p.error('another ZIP has the same job ID')
    else:
        import sys
        import yaml
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
        from arena import config, machine
        cfg = config.normalise(yaml.safe_load(data))
        if cfg['name'] != shared.name:
            p.error('spec name does not match competition')
        desired = [(rung, model) for rung in config.GPU_RUNGS
                   for model in cfg['text']['rungs'].get(rung, {}).get('models', [])]
        if desired:
            proof = shared / 'GPU_READINESS.json'
            if not proof.is_file():
                p.error('GPU readiness evidence missing; operator must run gpu-check')
            ev = read_json(proof)
            from datetime import timedelta
            try:
                age = datetime.now(timezone.utc) - datetime.fromisoformat(ev['utc'])
                recent = timedelta(0) <= age <= timedelta(days=7)
            except (KeyError, ValueError, TypeError):
                recent = False
            if not recent or not ev.get('gpu', {}).get('cuda') or ev.get('half_precision') != '1' or ev.get('versions') != machine.versions():
                p.error('GPU evidence is invalid or Python libraries changed; rerun gpu-check')
            verified = {(x['rung'], x['model']) for x in ev['models'] if x['passed']}
            if not set(desired).issubset(verified):
                p.error('spec approves an unverified GPU model; rerun gpu-check or omit it')
        dest, report = shared / 'control/competition.yaml', 'reports/setup_done.md'
        cp = cpdir / 'spec.json'
        if a.kind == 'spec-update':
            if not (shared / report).exists() or not dest.exists():
                p.error('spec-update requires an accepted spec')
            old_cfg = config.normalise(yaml.safe_load(dest.read_bytes()))
            if any(old_cfg[key] != cfg[key] for key in ('data','task','holdout','submission','metric')):
                p.error('spec-update may not change split, task, submission format or deciding metric in an existing run')
            hb = read_json(shared / 'control/executor_heartbeat.json')
            from datetime import timedelta
            if hb.get('current_job') or any(not (shared/'reports'/f'{f.name.split("_",1)[0]}_report.md').exists() for f in (shared/'jobs').glob('*.zip')) or st.get('waiting_for') or datetime.now(timezone.utc)-datetime.fromisoformat(hb['time']) > timedelta(minutes=5):
                p.error('spec-update requires a fresh idle executor and no pending jobs')
            cp = cpdir / ('spec-update-' + sha[:16] + '.json')
        elif (shared / report).exists():
            p.error('spec already accepted; use explicit spec-update at an idle checkpoint')
        # The core allows a corrected spec after it writes a rejection report.
        if a.kind == 'spec' and dest.exists() and dest.read_bytes() != data:
            rejected = shared / 'reports/setup_spec_problems.md'
            if not rejected.is_file() or f"Spec version: {digest(dest.read_bytes())[:16]}" not in rejected.read_text():
                p.error('conflicting spec without a newer rejection report')
            cp = cpdir / ('spec-' + sha[:16] + '.json')
    if dest.is_symlink():
        p.error('destination is a symlink')
    if cp.exists():
        old = read_json(cp)
        if old['sha256'] != sha:
            p.error('checkpoint conflicts with source bytes')
        if not dest.exists():
            p.error('checkpoint exists but destination is absent; reconcile executor/report before any retry')
    if dest.exists() and dest.read_bytes() != data and a.kind == 'job':
        p.error('destination bytes conflict; refusing overwrite')
    record = {'kind': a.kind, 'sha256': sha, 'source': str(src.relative_to(w)),
              'destination': str(dest.relative_to(shared)), 'report': report,
              'utc': datetime.now(timezone.utc).isoformat(), 'status': 'publishing'}
    checkpoint(cp, record)
    if not dest.exists() or dest.read_bytes() != data:
        atomic(dest, data)
    record['status'] = 'published'
    checkpoint(cp, record)
    print(json.dumps(record))


if __name__ == '__main__':
    main()
