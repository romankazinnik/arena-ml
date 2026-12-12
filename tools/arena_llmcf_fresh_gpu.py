#!/usr/bin/env python3
"""Create a fresh LLM Classification Finetuning runbook; never modify an existing run."""
import json, os, re, shutil, tempfile
from pathlib import Path

root = Path.cwd()
cli = root / 'arena_cli.py'
if not cli.is_file():
    raise SystemExit('Run from your extracted Arena_1.6.0 or Arena_1.6.1 folder.')
text = cli.read_text()
m = re.search(r"^VERSION='(1\.6\.[01])'$", text, re.M)
if not m or '# SHARED_GPU_OPT_IN_V1' not in text:
    raise SystemExit('Apply arena_shared_gpu_patch.py first; no runbook created.')
v = m.group(1)
runtime = Path(os.environ.get('ARENA'+v.replace('.','')+'_HOME', str(Path.home()/'.arena-ml'/('v'+v)))).expanduser()
backend = runtime/'backends/codex'
manager = backend/'manager.py'
for p in (root/'manager.py', manager):
    if not p.is_file() or '# SHARED_GPU_OPT_IN_V1' not in p.read_text():
        raise SystemExit('Shared GPU patch missing in '+str(p)+'; no runbook created.')
src = root/'runbooks/llmcf'
name = 'llmcf_gpu'
dst = root/'runbooks'/name
for p in (dst, runtime/'runbooks'/name, backend/'runbooks'/name, backend/'private/arena-kaggle-agentic-competitor/competitions'/name, backend/'arena_shared_codex'/name, backend/'arena_shared_codex/arena_work'/name, backend/'tmp'/f'{name}.plan.json'):
    if p.exists() or p.is_symlink():
        raise SystemExit('Fresh name already exists: '+str(p)+'; nothing overwritten.')
with tempfile.TemporaryDirectory(prefix='.llmcf-gpu-',dir=dst.parent) as td:
    stage = Path(td)/name
    shutil.copytree(src,stage)
    p = stage/'competition.json'
    c = json.loads(p.read_text()); c['name'] = name
    c['models'] = [x for x in c['models'] if x[:2] == ['small_llm','Qwen3-0.6B-Base']]
    if len(c['models']) != 1: raise SystemExit('Expected exactly one Qwen3-0.6B-Base definition; nothing changed.')
    p.write_text(json.dumps(c,indent=2)+'\n')
    for p in stage.glob('*.md'):
        s = re.sub(r'\bllmcf\b',name,p.read_text())
        if p.name == 'KICKOFF.md':
            s,n = re.subn(r'  - `encoder`: from round[^\n]+', '  - `encoder`: closed (shared GPU mode)',s)
            if n!=1: raise SystemExit('Unexpected encoder runbook revision.')
            s,n = re.subn(r'  - `small_llm`: from round[^\n]+', '  - `small_llm`: from round 2, approved models: `Qwen3-0.6B-Base`, time limit 300 minutes',s)
            if n!=1: raise SystemExit('Unexpected small LLM runbook revision.')
            s = s.replace('If none pass, close GPU rungs and use CPU counts; do not invent readiness.', 'If the requested model does not pass, stop and report the blocker; do not invent readiness.')
            s = s.replace('Use actual machine readiness; on CPU-only systems close encoder and small_llm rungs and use counts. Never invent GPU evidence.', 'Require actual CUDA readiness. Do not silently fall back to a CPU-only research run.')
            s += '\nShared-GPU run: require passing Qwen3-0.6B-Base readiness before spec publication. Close encoder rung. Keep the CPU baseline; execute a small_llm GPU experiment by round 2, or stop and report the blocker. Never alter another run.\n'
        p.write_text(s)
    stage.rename(dst)
print('PASS fresh runbook:',dst)
print('Old llmcf state, scores and submissions unchanged.')
print('Next: ARENA_GPU_SHARE=1 ./arena kickoff llmcf_gpu --backend codex')
