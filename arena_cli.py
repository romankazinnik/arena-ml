#!/usr/bin/env python3
"""Arena 1.6.1: portable bootstrap and unified CLI. No runtime files in the source tree."""
import argparse, csv, fcntl, hashlib, json, os, platform, re, shlex, shutil, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
SRC=Path(__file__).resolve().parent
KIT='arena-kaggle-agentic-competitor'
VERSION='1.6.1'
BACKENDS=('codex','claude','claude-local')
ROOT=Path(os.environ.get('ARENA161_HOME',Path.home()/'.arena-ml'/('v'+VERSION))).expanduser().absolute()
BASE_ENV={k:v for k,v in os.environ.items() if not k.startswith('ARENA_') and k!='ARENA161_HOME'}
BASE_ENV.update(PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',PIP_DISABLE_PIP_VERSION_CHECK='1')

def say(*args): print(*args,flush=True)
def fail(msg): raise SystemExit('FAIL '+msg)
def run(args,**kw): return subprocess.run(list(map(str,args)),env=kw.pop('env',BASE_ENV),**kw)
def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f: json.dump(obj,f,indent=2); f.write('\n'); temp=Path(f.name)
    temp.chmod(0o600); temp.replace(path)
def read(path): return json.loads(path.read_text())
def safe_name(n):
    if not n or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',n): fail('name must contain only letters, digits, underscores and hyphens')
    return n

def protected_root():
    if ROOT.is_symlink(): fail('runtime root must not be a symlink')
    p=ROOT.resolve(); h=Path.home().resolve()
    # An override is only allowed for a new dedicated v1.6.1 directory; never write into legacy trees.
    if p.name!='v1.6.1' or p==h or p in h.parents or any(x in p.parts for x in ('v1.4','v1.5','v1.5.1','v1.6.0','arena_shared_codex','arena_shared','arena_shared_v160')) or p==SRC or SRC in p.parents:
        fail('ARENA161_HOME must point to a separate v1.6.1 directory outside the source and all legacy installations')
    if p.exists() and not (p/'arena161-owner.json').is_file():
        if any(p.iterdir()): fail('existing nonempty directory is not an Arena 1.6.1 runtime; refusing to modify it')
    p.mkdir(parents=True,exist_ok=True); p.chmod(0o700)
    marker=p/'arena161-owner.json'
    if marker.exists() and read(marker).get('version')!=VERSION: fail('runtime version marker differs')
    if not marker.exists(): atomic(marker,{'version':VERSION})
    return p

def command_path(name,extra=()):
    return next((str(p) for p in map(Path,extra) if p.is_file() and os.access(p,os.X_OK)),None) or shutil.which(name)

def candidate_pythons(explicit=None):
    if explicit:
        p=Path(explicit).expanduser().absolute()
        if not os.access(p,os.X_OK): fail('requested interpreter not executable: '+str(p))
        return [p]
    candidates=[]
    previous=Path.home()/'.arena-ml/v1.6.0/settings.json'
    if previous.is_file():
        try: candidates.append(Path(read(previous)['python']).expanduser())
        except (OSError,ValueError,KeyError,TypeError): pass
    for v in ('v1.5.1','v1.5','v1.4'):
        old=Path.home()/'arena_codex_linux'/v/'python-selected'
        if old.is_file(): candidates.append(Path(old.read_text().strip()).expanduser())
    for v in ('CONDA_PREFIX','VIRTUAL_ENV'):
        if os.environ.get(v): candidates.append(Path(os.environ[v])/'bin/python')
    candidates.extend([Path(sys.executable),Path.home()/'arena-env/bin/python'])
    # Probe plausible existing Conda/venv interpreters, not arbitrary filesystem search.
    for parent in (Path.home()/'miniconda3/envs',Path.home()/'anaconda3/envs',Path.home()/'miniforge3/envs',Path.home()/'.conda/envs',Path.home()/'.virtualenvs'):
        candidates+=sorted(parent.glob('*/bin/python'))
    for x in ('python3.12','python3.11','python3.10','python3','python'):
        p=shutil.which(x)
        if p: candidates.append(Path(p))
    seen=set(); out=[]
    for p in candidates:
        p=p.absolute() # Do not resolve venv symlinks; that changes Python's environment.
        if p not in seen and p.is_file() and os.access(p,os.X_OK): seen.add(p); out.append(p)
    return out

PROBE=r'''import json, platform, sys
from importlib.metadata import version,PackageNotFoundError
from importlib.util import find_spec
from importlib import import_module
req={'numpy':'1.24','pandas':'2.0','scikit-learn':'1.3','xgboost':'2.0','pyyaml':'5.4','joblib':'1.2'}
mods={'scikit-learn':'sklearn','pyyaml':'yaml'}
def number(s):
 import re
 return tuple(int(x) for x in re.findall(r'\d+',s.split('+')[0])[:3])
out={'python':platform.python_version(),'compatible':sys.version_info>=(3,10),'versions':{},'missing':[],'cuda':False,'mps':False}
for k,v in req.items():
 try:
  z=version(k); out['versions'][k]=z
  if number(z)<number(v): out['missing'].append(k+' >= '+v)
  else: import_module(mods.get(k,k))
 except Exception: out['missing'].append(k)
for k in ('pyarrow','kaggle','torch','transformers','sentencepiece','protobuf','six'):
 try: out['versions'][k]=version(k)
 except PackageNotFoundError: pass
try:
 import torch
 out['cuda']=bool(torch.cuda.is_available()); out['mps']=bool(hasattr(torch.backends,'mps') and torch.backends.mps.is_available())
 if out['cuda']:
  p=torch.cuda.get_device_properties(0); out.update(gpu=p.name,vram_gib=round(p.total_memory/2**30,2),torch_cuda=torch.version.cuda)
except Exception: pass
print('ARENA_PROBE '+json.dumps(out))'''
def probe(py):
    try:
        r=run([py,'-c',PROBE],capture_output=True,text=True,timeout=60)
        line=next((x for x in r.stdout.splitlines() if x.startswith('ARENA_PROBE ')),None)
        return json.loads(line[12:]) if line else {'compatible':False,'missing':['interpreter probe failed'],'cuda':False,'mps':False}
    except (OSError,subprocess.TimeoutExpired,ValueError): return {'compatible':False,'missing':['interpreter probe failed'],'cuda':False,'mps':False}

def hw(py, info=None):
    d=info or probe(py); d.update(os=platform.system(),arch=platform.machine(),cpu_count=os.cpu_count())
    try:
        d['ram_gib']=round(os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/2**30,2)
    except (ValueError,OSError,AttributeError):
        try: d['ram_gib']=round(int(run(['sysctl','-n','hw.memsize'],capture_output=True,text=True,check=True).stdout)/2**30,2)
        except Exception: d['ram_gib']=None
    d['nvidia_driver_detected']=False
    if shutil.which('nvidia-smi'):
        try:
            r=run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
            if r.returncode==0: d['nvidia_driver_detected']=True; d['nvidia_devices']=r.stdout.strip().splitlines()
        except (OSError,subprocess.TimeoutExpired): pass
    d['arena_accelerator']='cuda' if d['cuda'] else 'cpu'
    if d['mps'] and not d['cuda']: d['acceleration_note']='MPS detected; inherited 1.5.1 neural templates require CUDA. CPU counts remain available.'
    return d

def install_fresh(root,base,enable_gpu=False):
    v=root/'env'; py=v/'bin/python'
    if not py.is_file():
        say('Creating isolated environment:',v)
        run([base,'-m','venv',v],check=True)
    # Never install into an external interpreter. Use the one new venv only.
    if v.is_symlink() or not (v/'pyvenv.cfg').is_file(): fail('new environment is not an owned venv')
    if not probe(py).get('compatible'): fail('new environment Python is unusable')
    say('Installing dependencies into the new Arena environment only; existing environments untouched.')
    run([py,'-m','pip','install','-r',SRC/KIT/'requirements.txt'],check=True)
    if enable_gpu:
        say('Installing PyTorch and GPU libraries into the new environment only. No drivers or CUDA toolkit are installed.')
        # pip chooses the distribution; actual CUDA compatibility is verified, never assumed.
        run([py,'-m','pip','install','-r',SRC/KIT/'requirements-gpu.txt'],check=True)
    return py

def discover_tools(py):
    h=Path.home(); old=h/'arena_codex_linux'; roots=[old/'v1.5.1',old/'v1.4',old]
    kg=command_path('kaggle',[py.parent/'kaggle',*[r/'kaggle-modern/bin/kaggle' for r in roots]])
    codex=command_path('codex',[*[r/'codex-bin/bin/codex' for r in roots]])
    claude=command_path('claude',[h/'.local/bin/claude'])
    found={'kaggle':kg,'codex':codex,'claude':claude}
    old=h/'.arena-ml/v1.6.0/settings.json'
    if old.is_file():
        try:
            previous=read(old).get('tools',{})
            for name in found:
                path=previous.get(name)
                if not found[name] and path and Path(path).is_file() and os.access(path,os.X_OK): found[name]=path
        except (OSError,ValueError,TypeError,AttributeError): pass
    return found

def drive_path(explicit=None):
    if explicit:
        p=Path(explicit).expanduser().resolve()
        if not p.is_dir(): fail('Drive root does not exist: '+str(p))
        return p
    previous=Path.home()/'.arena-ml/v1.6.0/backends/claude/deployment.json'
    if previous.is_file():
        try:
            old=Path(read(previous)['cloud_shared'])
            if old.name=='arena_shared_v160' and old.parent.is_dir(): return old.parent.resolve()
        except (OSError,ValueError,KeyError,TypeError): pass
    candidates=sorted((Path.home()/'Library/CloudStorage').glob('GoogleDrive-*/My Drive'))
    candidates += [Path.home()/'Google Drive/My Drive',Path.home()/'gdrive/My Drive',Path.home()/'gdrive']
    candidates=[p for p in candidates if p.is_dir()]
    return candidates[0].resolve() if len(candidates)==1 else None

def overlay_copy(source,dest):
    shutil.copytree(source,dest,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git'))
def wrapper(p,py):
    p.parent.mkdir(parents=True,exist_ok=True); p.write_text('#!/bin/bash\nexport PYTHONDONTWRITEBYTECODE=1\nexec '+shlex.quote(str(py))+' "$@"\n'); p.chmod(0o700)

def cloud_zip(dest):
    with tempfile.TemporaryDirectory() as tmp:
        k=Path(tmp)/KIT; overlay_copy(SRC/KIT,k); overlay_copy(SRC/'backends/claude',k)
        # Remove local-only helpers from cloud starter docs, not the common verifier.
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(k.rglob('*')):
                if p.is_file(): z.write(p,p.relative_to(k.parent))

def deploy(root,backend,settings,drive=None):
    dest=root/'backends'/backend
    if dest.exists():
        if not (dest/'deployment.json').is_file(): fail('incomplete backend deployment: '+str(dest))
        old=read(dest/'deployment.json')
        if old['python']!=settings['python']: fail('runtime interpreter differs; do not change it while runs may exist')
        # Refresh only discovery metadata when no workers hold their liveness locks. Never overwrite code or state.
        busy=False
        for file in (dest/'tmp').glob('*.lock'):
            with file.open('a') as lock:
                try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError: busy=True; break
        if not busy:
            for key in ('hardware','tools','kaggle','path_prefix'): old[key]=settings[key]
            atomic(dest/'deployment.json',old)
        say('PASS existing',backend,'deployment reused'); return dest
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.stage-',dir=dest.parent) as tmp:
        stage=Path(tmp)/backend; stage.mkdir(); (stage/'tmp').mkdir(); (stage/'logs').mkdir()
        py=Path(settings['python']); public=stage/'arena_shared_codex'; private=stage/'private'/KIT
        overlay_copy(SRC/KIT,private)
        overlay_copy(SRC/'runbooks',stage/'runbooks')
        for f in ('manager.py','exporter.py','demo.py'): shutil.copy2(SRC/f,stage/f)
        if backend=='claude':
            if drive is None: fail('Cloud backend requires a synced Google Drive root. Run ./arena setup --backend claude --drive-root "<My Drive path>". No old Drive folder is changed.')
            shared=drive/'arena_shared_v161'
            if shared.exists() and not (shared/'.arena161-owner.json').is_file(): fail('cloud exchange exists without Arena 1.6.1 ownership marker; refusing to overwrite')
            shared.mkdir(exist_ok=True); atomic(shared/'.arena161-owner.json',{'version':VERSION}); exchange=shared
            cloud_zip(stage/'cloud_kit.zip')
        else:
            public.mkdir(); overlay_copy(SRC/KIT,public/KIT); overlay_copy(SRC/'backends/codex',public)
            overlay_copy(SRC/'runbooks',public/'runbooks'); wrapper(public/KIT/'.venv/bin/python',py)
            if backend=='claude-local':
                for f in (public/'AGENTS.md',public/'CODEX_RUN_PROTOCOL.md',public/KIT/'orchestrator/NEW_CHAT_START.md',public/KIT/'orchestrator/PLAYBOOK.md'):
                    f.write_text(f.read_text().replace('Codex','Claude Code').replace('fork_turns:none','fresh independent context'))
                shutil.copy2(public/'AGENTS.md',public/'CLAUDE.md')
            exchange=dest/'arena_shared_codex'
        (private/'shared').symlink_to(exchange,target_is_directory=True); wrapper(private/'.venv/bin/python',py)
        d=dict(settings,backend=backend,exchange=str(exchange),cloud_shared=str(exchange) if backend=='claude' else '')
        atomic(stage/'deployment.json',d); stage.rename(dest)
    say('PASS deployed',backend); return dest

def choose_backend(requested=None,settings=None):
    if requested: return requested
    if settings and settings.get('default_backend'): return settings['default_backend']
    return 'claude-local' if platform.system()=='Darwin' and shutil.which('claude') else 'codex' if shutil.which('codex') else 'claude-local' if shutil.which('claude') else 'codex'

def setup(a):
    if platform.system() not in ('Linux','Darwin'): fail('supported operating systems: Ubuntu/Linux and macOS')
    root=protected_root(); lockfile=root/'setup.lock'
    with lockfile.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=root/'settings.json'
        if path.exists():
            d=read(path); py=Path(d['python'])
            if a.fresh or (a.python and Path(a.python).expanduser().absolute()!=py): fail('1.6.1 already configured. Do not replace its interpreter; use a separate dedicated v1.6.1 root.')
            say('PASS existing setup reused:',py)
            info=probe(py)
            if not info['compatible'] or info['missing']: fail('saved environment is no longer compatible; old installations untouched')
        else:
            candidates=candidate_pythons(a.python); py=None; info=None
            if not a.fresh:
                for cand in candidates:
                    say('Checking existing Python:',cand)
                    r=probe(cand)
                    if r['compatible'] and not r['missing']:
                        # A simple core training probe before reuse. Optional parquet failure does not block CPU CSV.
                        v=run([cand,SRC/KIT/'core/run.py','doctor','--chat'],capture_output=True,text=True,timeout=90)
                        if v.returncode==0: py=cand; info=r; break
                        say('Existing environment failed core training probe; not modifying it.')
            if py is None:
                if a.reuse: fail('no compatible existing environment found; run ./arena setup for a new isolated venv')
                # choose valid bootstrap Python, not necessarily the current environment
                base=next((x for x in candidates if run([x,'-c','import sys; sys.exit(sys.version_info < (3,10))'],capture_output=True).returncode==0),None)
                if not base: fail('Python 3.10+ not found')
                py=install_fresh(root,base,enable_gpu=a.gpu or bool(shutil.which('nvidia-smi'))); info=probe(py)
                if not info['compatible'] or info['missing']: fail('new environment failed dependency checks')
            h=hw(py,info); tools=discover_tools(py); backend=a.backend or ('claude-local' if platform.system()=='Darwin' and tools['claude'] else 'codex' if tools['codex'] else 'claude-local' if tools['claude'] else 'codex')
            prefixes=[str(py.parent)]+[str(Path(x).parent) for x in tools.values() if x]
            d=dict(version=VERSION,python=str(py),old=str(Path.home()/'arena_codex_linux/v1.5.1'),models=str(Path.home()/'arena_models'),path_prefix=os.pathsep.join(dict.fromkeys(prefixes)),kaggle=tools['kaggle'] or '',tools=tools,hardware=h,default_backend=backend)
            atomic(path,d)
        # Re-probe actual device each setup (stored metadata is not trial evidence).
        d['hardware']=hw(py,info); d['tools']=discover_tools(py); d['kaggle']=d['tools']['kaggle'] or ''
        d['path_prefix']=os.pathsep.join(dict.fromkeys([str(py.parent)]+[str(Path(x).parent) for x in d['tools'].values() if x])); atomic(path,d)
        atomic(root/'hardware_profile.json',d['hardware'])
        backend=choose_backend(a.backend,d); drive=drive_path(a.drive_root) if backend=='claude' else None
        deploy(root,backend,d,drive)
        say('Hardware:',d['hardware']['os'],d['hardware']['arch'],'accelerator:',d['hardware']['arena_accelerator'])
        if d['hardware'].get('acceleration_note'): say('NOTE',d['hardware']['acceleration_note'])
        say('PASS setup complete. Next: ./arena doctor; ./arena kickoff demo')

def settings():
    p=ROOT/'settings.json'
    if not p.is_file(): fail('run ./arena setup first')
    return read(p)

def backend_dir(backend,need=True):
    s=settings(); b=choose_backend(backend,s); dest=ROOT/'backends'/b
    if not dest.exists() and need:
        # local backends can be deployed from the already validated environment with no install
        with (ROOT/'setup.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX); deploy(ROOT,b,s,drive_path() if b=='claude' else None)
    return b,dest

def doctor(a):
    s=settings(); py=s['python']; h=hw(py); atomic(ROOT/'hardware_profile.json',h)
    say('Hardware:',json.dumps({k:v for k,v in h.items() if k not in ('versions','missing')},indent=2)); say('Checking deterministic core:')
    v=run([py,SRC/KIT/'core/run.py','doctor','--chat']);
    for key,path in discover_tools(Path(py)).items(): say(('PASS' if path else 'WARN'),key, 'found' if path else 'not found (optional for demo)')
    if h['cuda'] and not {'transformers','sentencepiece','protobuf'}<=h['versions'].keys(): say('WARN GPU text dependencies missing; CPU models remain available. Existing environment will not be changed.')
    if v.returncode: fail('core doctor failed')
    say('PASS doctor (actual agent authentication and GPU training are checked separately at kickoff)')

def call_manager(dest,args):
    d=read(dest/'deployment.json'); return run([d['python'],dest/'manager.py',*args]).returncode

def copy_definition(dest,n):
    source=ROOT/'runbooks'/n
    if not source.exists(): source=SRC/'runbooks'/n
    if not source.is_dir(): fail('unknown problem; run ./arena list or ./arena create-runbook')
    target=dest/'runbooks'/n
    if not target.exists(): overlay_copy(source,target)
    elif (source/'competition.json').read_bytes()!=(target/'competition.json').read_bytes(): fail('existing definition differs; choose a new run name')
    public=dest/'arena_shared_codex/runbooks'/n
    if public.parent.is_dir() and not public.exists():
        overlay_copy(target,public)
        pc=read(public/'competition.json'); pc.pop('data_dir',None); atomic(public/'competition.json',pc)
    return read(target/'competition.json')

def approve_plan(text,yes):
    say(text)
    if yes: say('Plan approved by explicit --yes'); return
    try: ans=input('Type yes to approve this plan: ').strip().lower()
    except EOFError: fail('no approval input; use --yes only after reviewing the plan')
    if ans!='yes': fail('plan not approved; no launch')

def kickoff(a):
    n=safe_name(a.name); b,dest=backend_dir(a.backend); c=copy_definition(dest,n); d=read(dest/'deployment.json'); py=d['python']
    if n=='demo' and not a.agent:
        approve_plan('Plan: local deterministic synthetic smoke test; CPU only; no agent, credentials, internet or Kaggle.',a.yes)
        return run([py,dest/'demo.py',str(dest/'smoke')]).returncode
    if b!='claude':
        cli='claude' if b=='claude-local' else 'codex'
        if not d['tools'].get(cli) and not shutil.which(cli): fail(cli+' CLI not found. Install/authenticate it separately or run the offline demo.')
        if cli=='codex' and run([d['tools'].get(cli) or cli,'login','status']).returncode: fail('authenticate Codex before kickoff')
    if not c.get('local') and not d['kaggle']: fail('Kaggle CLI missing; install it in a separate user environment, then rerun setup. No existing environment modified.')
    if c['notebook_output'] and c['notebook_output'].endswith('.parquet') and 'pyarrow' not in probe(py)['versions']: fail('this notebook requires PyArrow; use a compatible preexisting environment or a new separate Arena environment')
    folder=a.data
    if c.get('synthetic') and not folder:
        folder=str(dest/'synthetic'/n)
        if not Path(folder,'train.csv').exists(): run([py,dest/'demo.py','--generate',folder],check=True)
    if c.get('local') and not folder: folder=c.get('data_dir')
    if c.get('local') and not folder: fail('local task needs --data directory')
    # read existing run approval record before creating a new one; explicit revocation is never silently undone
    approval_file=dest/'tmp'/f'{n}.plan.json'; state=dest/'private'/KIT/'competitions'/n/'arena161-definition.json'
    plan=dict(name=n,backend=b,source='local' if c.get('local') else c['slug'],data=str(Path(folder).expanduser().resolve()) if folder else None,metric=c.get('metric','from approved runbook'),holdout=c.get('holdout','profile-guided; recorded by orchestrator'),max_rounds=c.get('max_rounds',6),hardware=d['hardware']['arena_accelerator'] if c['models'] else 'cpu',scientific_red_team=True,domain_stress_tests=bool(c.get('domain_stress_tests',False)),independent_replay=True,submission=bool(a.submit and not c.get('local')),caps=[c['max_submissions'],c['per_day']],download_models=bool(a.download_models))
    if approval_file.exists():
        prior=read(approval_file)
        if prior!=plan:
            # do not enable submissions by re-running kickoff; separate approve command required
            fail('previous plan differs; use status/resume or explicit approve/revoke; do not restart')
        say('PASS existing execution plan reused')
    else:
        approve_plan('Execution plan:\n'+json.dumps(plan,indent=2)+'\nIf submission is true, file tasks send predictions and code tasks upload private model artifacts and notebooks under these local caps; manual fallback remains. Check Kaggle rules and remaining account-wide allowance. Existing Arena versions remain untouched.',a.yes)
        atomic(approval_file,plan)
    args=['kickoff',n,'--confirmed']
    if folder: args+=['--data',folder]
    if a.download_models: args+=['--download-models']
    if plan['submission'] and not (dest/'tmp'/f'{n}.revoked').exists(): args+=['--approve-plan']
    return call_manager(dest,args)

def generate(a):
    s=settings(); py=s['python']; return run([py,SRC/'runbook_generator.py','--output',ROOT/'runbooks',*a.rest]).returncode

def main():
    p=argparse.ArgumentParser(description=__doc__); sp=p.add_subparsers(dest='action',required=True)
    q=sp.add_parser('setup'); q.add_argument('--backend',choices=BACKENDS); q.add_argument('--python'); q.add_argument('--fresh',action='store_true'); q.add_argument('--reuse',action='store_true'); q.add_argument('--gpu',action='store_true'); q.add_argument('--drive-root'); q.set_defaults(fn=setup)
    q=sp.add_parser('doctor'); q.set_defaults(fn=doctor)
    q=sp.add_parser('list'); q.set_defaults(fn=lambda a: list_problems())
    q=sp.add_parser('create-runbook',add_help=False); q.set_defaults(fn=generate); q.add_argument('rest',nargs=argparse.REMAINDER)
    q=sp.add_parser('kickoff'); q.add_argument('name'); q.add_argument('--backend',choices=BACKENDS); q.add_argument('--data'); q.add_argument('--yes',action='store_true'); q.add_argument('--submit',action='store_true'); q.add_argument('--download-models',action='store_true'); q.add_argument('--agent',action='store_true',help='use real agents for demo instead of deterministic smoke test'); q.set_defaults(fn=kickoff)
    for action in ('status','resume','launch','start','stop','pause','continue','approve','revoke','stop-watcher','submit','notebook','notebook-test','record','gpu-check','export'):
        q=sp.add_parser(action); q.add_argument('name'); q.add_argument('--backend',choices=BACKENDS); q.add_argument('--model'); q.add_argument('--file'); q.add_argument('--public-score',type=float); q.add_argument('--private-score',type=float); q.add_argument('--download-models',action='store_true'); q.add_argument('--yes',action='store_true'); q.add_argument('--output'); q.set_defaults(fn=manage)
    if len(sys.argv)>1 and sys.argv[1]=='create-runbook':
        return generate(argparse.Namespace(rest=sys.argv[2:]))
    a=p.parse_args()
    if a.action=='setup' and a.fresh and a.reuse: p.error('--fresh and --reuse are mutually exclusive')
    return a.fn(a)
def list_problems():
    paths={p.name:p for p in (SRC/'runbooks').iterdir() if p.is_dir()}; paths.update({p.name:p for p in (ROOT/'runbooks').glob('*') if p.is_dir()})
    for name,p in sorted(paths.items()):
        c=read(p/'competition.json'); say(name,'—',c['slug'], '(local)' if c.get('local') else '(Kaggle)')

def manage(a):
    b,dest=backend_dir(a.backend); n=safe_name(a.name); c=copy_definition(dest,n); d=read(dest/'deployment.json')
    if a.action=='status' and n=='demo' and (dest/'smoke/result.json').exists() and not (dest/'private'/KIT/'competitions'/n).exists(): say((dest/'smoke/result.json').read_text()); return 0
    if a.action=='approve': approve_plan('Grant automatic Kaggle submission approval for '+n+' within the configured caps? This may upload private notebook/model artifacts for code competitions.',a.yes)
    if a.action=='export':
        args=[d['python'],dest/'exporter.py',str(dest/'private'/KIT/'competitions'/n),str(Path(d['exchange'])/n/'delivery' if b=='claude' else Path(d['exchange'])/'arena_work'/n),str(Path(a.output).expanduser() if a.output else ROOT/'exports'/b/n)]
        return run(args,env=dict(BASE_ENV,ARENA_MODELS_DIR=d['models'],ARENA_JOB_LOCK=str(dest/'tmp'/f'{n}.job.lock'))).returncode
    args=[a.action,n]
    for k in ('model','file','public_score','private_score'):
        x=getattr(a,k)
        if x is not None: args+=['--'+k.replace('_','-'),str(x)]
    if a.download_models: args+=['--download-models']
    return call_manager(dest,args)
if __name__=='__main__':
    try: sys.exit(main() or 0)
    except (OSError,subprocess.CalledProcessError,subprocess.TimeoutExpired,ValueError,KeyError) as e: fail(f'{type(e).__name__}: {e}. Existing installations were not modified.')
