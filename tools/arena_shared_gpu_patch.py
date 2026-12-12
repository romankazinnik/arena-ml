#!/usr/bin/env python3
"""Opt-in, best-effort shared GPU admission for Arena 1.6.0/1.6.1. Run in extracted Arena source directory.
Does not modify existing worker processes, dependencies, models, or other Arena versions.
"""
from pathlib import Path
import os, re, json, tempfile, shutil

MARK = '# SHARED_GPU_OPT_IN_V1'

def replace_once(s, old, new):
    if s.count(old) != 1:
        raise ValueError('unexpected source revision; expected unique anchor: '+old.splitlines()[0])
    return s.replace(old,new,1)

def patch_cli(s):
    if MARK in s: return s
    anchor="BASE_ENV.update(PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',PIP_DISABLE_PIP_VERSION_CHECK='1')"
    return replace_once(s,anchor,anchor+"\n"+MARK+"\nif os.environ.get('ARENA_GPU_SHARE')=='1': BASE_ENV['ARENA_GPU_SHARE']='1'")

def patch_manager(s):
    if MARK in s: return s
    old="    prior_gpu=accepted.is_file() and any((x or {}).get('models') for key,x in (yaml.safe_load(accepted.read_text()).get('text',{}).get('rungs',{})).items() if key in ('encoder','small_llm'))"
    new=old+'''
    # SHARED_GPU_OPT_IN_V1
    share=os.environ.get('ARENA_GPU_SHARE')=='1'
    if share:
        # Conservative single-model admission; legacy executors cannot reserve VRAM cooperatively.
        requests=[x for x in requests if x[:2]==['small_llm','Qwen3-0.6B-Base'] or tuple(x[:2])==('small_llm','Qwen3-0.6B-Base')]
        if not requests: fail('shared GPU mode supports only Qwen3-0.6B-Base')
        if accepted.is_file():
            rungs=yaml.safe_load(accepted.read_text()).get('text',{}).get('rungs',{})
            approved={(key,m) for key,x in rungs.items() if key in ('encoder','small_llm') for m in (x or {}).get('models',[])}
            if approved!={('small_llm','Qwen3-0.6B-Base')}: fail('existing accepted spec is not a shared-GPU small-model spec; no spec changes made')
        say('WARN explicit GPU sharing: Qwen3-0.6B-Base only; legacy jobs may still cause CUDA OOM')'''
    s=replace_once(s,old,new)
    s=replace_once(s,"        if prior_gpu: fail('accepted GPU run cannot resume without CUDA; no spec changes made')", "        if share or prior_gpu: fail('GPU requested but CUDA unavailable; no spec changes made')")
    s=replace_once(s,"    try: gpu_guard(n)","    try:\n        if not share: gpu_guard(n)")
    s=replace_once(s,"        if prior_gpu: fail('accepted GPU run cannot resume without working CUDA')", "        if share or prior_gpu: fail('GPU requested but PyTorch CUDA probe failed')")
    old="    if current.get('free_gb',0)<0.8*current.get('memory_gb',1):"
    s=replace_once(s,old,"    if share and current.get('free_gb',0)<4.5: fail(f\"shared GPU admission requires 4.5 GiB free; found {current.get('free_gb',0)}; retry when more memory is free\")\n    if not share and current.get('free_gb',0)<0.8*current.get('memory_gb',1):")
    s=replace_once(s,"    for path in (OLD/'arena_shared_codex/GPU_READINESS.json',proof):", "    for path in (() if share else (OLD/'arena_shared_codex/GPU_READINESS.json',proof)):")
    s=replace_once(s,"        if prior_gpu: fail('accepted GPU run requires passing readiness; no spec changes made')", "        if share or prior_gpu: fail('GPU run requires passing readiness; no CPU fallback or spec changes made')")
    s=replace_once(s,"    say('PASS verified GPU models: '+', '.join(x['model'] for x in entries if x['passed']))", "    if share:\n        free=machine.gpu(refresh=True).get('free_gb',0)\n        if free<4.5: fail(f'shared GPU memory changed during validation: {free} GiB free; retry later')\n    say('PASS verified GPU models: '+', '.join(x['model'] for x in entries if x['passed']))")
    return s

def main():
    src=Path.cwd(); cli=src/'arena_cli.py'; mgr=src/'manager.py'
    if not cli.is_file() or not mgr.is_file(): raise SystemExit('Run from your extracted Arena_1.6.0 or Arena_1.6.1 directory.')
    version=re.search(r"^VERSION='(1\.6\.[01])'$",cli.read_text(),re.M)
    if not version: raise SystemExit('Unsupported Arena version; no files changed.')
    v=version.group(1); root=Path(os.environ.get('ARENA'+v.replace('.','')+'_HOME',Path.home()/'.arena-ml'/('v'+v))).expanduser().resolve()
    targets={cli:patch_cli,mgr:patch_manager}
    # Patch only the deployed Codex manager for this source version. No other backend or old version changes.
    deployed=root/'backends/codex/manager.py'
    if deployed.is_file():
        marker=root/('arena'+v.replace('.','')+'-owner.json')
        if not marker.is_file() or json.loads(marker.read_text()).get('version')!=v: raise SystemExit('Runtime ownership marker differs; no files changed.')
        if deployed.is_symlink() or not deployed.resolve().is_relative_to(root): raise SystemExit('Unsafe deployed path; no files changed.')
        targets[deployed]=patch_manager
    edits={}
    for p,fn in targets.items():
        if p.is_symlink(): raise SystemExit('Refusing symlink: '+str(p))
        before=p.read_text(); after=fn(before); compile(after,str(p),'exec')
        if after!=before: edits[p]=after
    for p,after in edits.items():
        backup=p.with_name(p.name+'.before-shared-gpu');
        if not backup.exists(): shutil.copy2(p,backup)
        fd,t=tempfile.mkstemp(dir=p.parent,prefix='.'+p.name+'.'); os.close(fd)
        tmp=Path(t); tmp.write_text(after); tmp.chmod(p.stat().st_mode & 0o777); tmp.replace(p)
        print('PASS patched',p)
    print('PASS shared GPU opt-in available; existing jobs unchanged. Default remains exclusive.')
    print('Example: ARENA_GPU_SHARE=1 ./arena kickoff ntl --backend codex')

if __name__=='__main__': main()
