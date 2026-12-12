#!/usr/bin/env python3
"""Competition management in a new, versioned tree. Run from a real local terminal."""
import argparse,csv,datetime,fcntl,hashlib,json,os,re,shlex,shutil,stat,subprocess,sys,time,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parent
KIT='arena-kaggle-agentic-competitor'; P=BASE/'arena_shared_codex'; E=BASE/'private'/KIT
SET=json.loads((BASE/'deployment.json').read_text());
P=Path(SET.get('exchange',str(P)));  OLD=Path(SET['old']); BACKEND=SET.get('backend','codex'); PY=SET['python']; KG=SET['kaggle']; MODELS=Path(SET['models'])
ENV=dict(os.environ,PATH=SET['path_prefix']+os.pathsep+os.environ['PATH'],PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',ARENA_PYTHON=PY,ARENA_KAGGLE_EXE=KG,ARENA_KAGGLE_EXE_PATH=KG,ARENA_MODELS_DIR=str(MODELS),ARENA_HALF_PRECISION='1',ARENA_REMOTE_PREFIX='arena161'+BACKEND.replace('-',''),TMPDIR=str(BASE/'tmp'))
for key in ('ARENA_SHARED','ARENA_COMPETITIONS','ARENA_KAGGLE_HOME','ARENA_FAKE_GPU','ARENA_CLAUDE','ARENA_SELFTEST_PARTS','ARENA_API_KEY','ARENA_FAKE_GPU'): ENV.pop(key,None)
TM=['tmux','-L','arena-v161-'+BACKEND]
def fail(s): raise SystemExit('FAIL '+s)
def say(s): print(s,flush=True)
def run(args,check=True,**kw):
    return subprocess.run(list(map(str,args)),check=check,env=kw.pop('env',ENV),cwd=kw.pop('cwd',E),**kw)
def kg(*args,**kw):
    env=dict(ENV)
    if args[0] in ('approve','revoke','record','submit'):
        n=args[1]; env['ARENA_SUBMIT_LOCK']=str(BASE/'tmp'/f'{n}.submit.lock'); env['ARENA_REVOKE_MARKER']=str(BASE/'tmp'/f'{n}.revoked')
    return run([PY,E/'kaggle_part/kaggle_tool.py',*args],env=env,**kw)
def arena(*args,**kw): return run(['bash',E/'arena.sh',*args],**kw)
def conf(n):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',n): fail('invalid local name')
    d=BASE/'runbooks'/n; c=json.loads((d/'competition.json').read_text());
    if c['name']!=n or not re.fullmatch(r'[A-Za-z0-9_-]+',c['slug']): fail('invalid definition')
    if c.get('adapter') and Path(c['adapter']).name!=c['adapter']: fail('adapter must be in runbook folder')
    return c,d
def state(n): return E/'kaggle_part/state'/f'{n}.json'
def sess(n): return 'arena161-'+n
def worker_alive(n,which):
    # Kernel lock is the liveness authority, not a stale PID or log file.
    with (BASE/'tmp'/f'{n}.{which}.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return True
        return False
def alive(n): return any(worker_alive(n,w) for w in ('executor','watcher'))
def panes(n): return [f'{w}:0' for w in ('executor','watcher','exporter') if worker_alive(n,w)]
def spawn_worker(c,which):
    n=c['name']; log=BASE/'logs'/f'{n}-{which}-launcher.log'
    with log.open('a') as out:
        proc=subprocess.Popen([PY,str(BASE/'manager.py'),'worker',n,which],cwd=E,env=ENV,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(100):
        if proc.poll() is not None: fail(f'{which} exited; inspect {log}')
        if worker_alive(n,which): return
        time.sleep(.1)
    fail(f'{which} did not acquire its lock; inspect {log}')
def gpu_guard(n):
    # 1.4 is not lock-aware. Conservatively refuse while any old executor session exists.
    if shutil.which('tmux'):
        for socket in ('arena-codex-v4','arena-codex-v151'):
            q=run(['tmux','-L',socket,'list-panes','-a','-F','#{window_name}:#{pane_dead}'],check=False,capture_output=True,text=True)
            if any(x=='executor:0' for x in q.stdout.splitlines()): fail('old Arena executor active; no GPU interference allowed')
    # Check all 1.6.1 backends, plus old version heartbeats. CPU workloads may continue independently.
    for root in BASE.parent.iterdir():
        if root==BASE or not (root/'tmp').is_dir(): continue
        for file in (root/'tmp').glob('*.executor.lock'):
            with file.open('a') as lock:
                try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError: fail('another 1.6.1 executor active; defer GPU task')
    for file in (Path.home()/'.arena-ml/v1.6.0/backends').glob('*/tmp/*.executor.lock'):
        with file.open('rb') as lock:
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: fail('Arena 1.6.0 executor active; defer GPU task')
    oldp=OLD/'arena_shared_codex' 
    old_heartbeats=list(oldp.glob('*/control/executor_heartbeat.json'))
    for version in ('v1.4','v1.5','v1.5.1'):
        old_heartbeats+=list((Path.home()/'arena_codex_linux'/version/'arena_shared_codex').glob('*/control/executor_heartbeat.json'))
    for hb in old_heartbeats:
        try:
            if time.time()-hb.stat().st_mtime<300 and json.loads(hb.read_text()).get('phase')!='stopped': fail(f'old executor heartbeat is active: {hb}; do not compete for GPU')
        except (OSError,ValueError): pass
    for d in (BASE/'runbooks').iterdir():
        if d.name!=n and (d/'competition.json').is_file() and conf(d.name)[0]['models'] and alive(d.name): fail(f'GPU run {d.name} is already active; stop it yourself before starting another GPU competition')
    r=run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],check=False,capture_output=True,text=True)
    if r.returncode: fail('nvidia-smi failed in this terminal; run GPU commands on the actual Ubuntu desktop, not a sandbox')
    if any(line.strip().isdigit() for line in r.stdout.splitlines()): fail('GPU compute process already active; will not interfere with it')
def read_header(path):
    with path.open(newline='',encoding='utf-8-sig') as f: return next(csv.reader(f))
def locate(folder):
    folder=Path(folder)
    if not folder.is_dir(): return None
    for train in sorted(folder.rglob('train.csv')):
        test=train.parent/'test.csv'
        if test.is_file():
            sample=next((train.parent/x for x in ('sample_submission.csv','samplesubmission.csv','sample_submissions.csv') if (train.parent/x).is_file()),None)
            return train,test,sample
    return None
def data(c,override):
    if override:
        got=locate(Path(override).expanduser());
        if not got: fail('ARENA_DATA/--data must contain train.csv and test.csv')
        return got
    slug=c['slug']; name=c['name']; roots=[Path.home()/'Downloads/__arena'/slug]
    # Reuse only source data from old deployments, not accepted specs, scores, or models.
    # An adapter's original folder contains the raw input; the adapted raw folder may not.
    for backend in ('claude','claude-local','codex'):
        old_core=Path.home()/'.arena-ml/v1.6.0/backends'/backend/'private'/KIT
        roots.extend([old_core/'kaggle_part/downloads'/slug,old_core/'competitions'/name/'data/original',old_core/'competitions'/name/'data/raw'])
    roots.extend([OLD/'private'/KIT/'kaggle_part/downloads'/slug,OLD/'private'/KIT/'competitions'/name/'data/original',OLD/'private'/KIT/'competitions'/name/'data/raw',E/'kaggle_part/downloads'/slug])
    for root in roots:
        got=locate(root)
        if got:
            # When using old raw symlinks, recover the adjacent official sample if present.
            train,test,sample=got
            if set(c.get('train_required',[]))-set(read_header(train)) or set(c.get('test_required',[]))-set(read_header(test)):
                continue  # not the original data schema, e.g. one-hot labels already adapted
            if sample is None:
                sample=next((test.resolve().parent/x for x in ('sample_submission.csv','samplesubmission.csv','sample_submissions.csv') if (test.resolve().parent/x).is_file()),None)
            if c['notebook_output'] or sample: say(f'PASS reuse competition data: {root}'); return train.resolve(),test.resolve(),sample.resolve() if sample else None
    dest=E/'kaggle_part/downloads'/slug; dest.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(dest).free < 5*1024**3: fail('less than 5 GiB free in the new arena tree; not downloading')
    say(f'Downloading competition files only (no infrastructure): {slug}')
    run([KG,'competitions','download',slug,'-p',dest])
    for z in dest.glob('*.zip'):
        with zipfile.ZipFile(z) as f:
            for member in f.infolist():
                p=Path(member.filename)
                if p.is_absolute() or '..' in p.parts or stat.S_ISLNK(member.external_attr>>16): fail('unsafe competition ZIP member')
                if not (dest/p).resolve().is_relative_to(dest.resolve()): fail('unsafe competition extraction path')
            f.extractall(dest)
    got=locate(dest)
    if not got: fail('download lacks train.csv/test.csv; check Kaggle rules or set --data')
    return got
def check_files(c,files):
    train,test,sample=files; expected=c['header'].split(','); idcol=expected[0]
    for f, required in ((train,c.get('train_required',[idcol])),(test,c.get('test_required',[idcol]))):
        missing=set(required)-set(read_header(f))
        if missing: fail(f'{f} lacks required columns {sorted(missing)}')
    if c.get('local'):
        for f in (train,test):
            with f.open(newline='',encoding='utf-8-sig') as h:
                keys=[r[idcol] for r in csv.DictReader(h)]
            if not keys or '' in keys or len(keys)!=len(set(keys)): fail(f'{f} has missing/duplicate IDs')
    if c['notebook_output'] and sample and read_header(sample)!=expected: fail(f'official sample header differs: {read_header(sample)} vs {expected}; review runbook')
    if not c['notebook_output'] and not c.get('local'):
        if not sample: fail('official sample submission CSV required for file competitions')
        if read_header(sample)!=expected: fail(f'official sample header differs: {read_header(sample)} vs {expected}; review runbook')
        # Compare exact IDs without converting them to numeric values.
        def ids(f):
            with f.open(newline='',encoding='utf-8-sig') as inp:
                return [r[idcol] for r in csv.DictReader(inp)]
        a,b=ids(test),ids(sample)
        if len(a)!=len(b) or len(set(a))!=len(a) or len(set(b))!=len(b) or set(a)!=set(b): fail('test/sample IDs mismatch or duplicate')
    say('PASS dataset and submission header checks')
def prepare(c,d,override=None):
    n=c['name']; comp=E/'competitions'/n; mark=comp/'arena161-definition.json'; shared=P/n
    if c.get('local') and mark.is_file() and (comp/'data/raw/train.csv').is_file() and (comp/'data/raw/test.csv').is_file():
        if json.loads(mark.read_text())!=c: fail('existing local definition differs; use a new name')
        say('PASS existing local preparation reused'); return
    if state(n).exists():
        st=json.loads(state(n).read_text());
        if not comp.is_dir() or st['slug']!=c['slug'] or bool(st.get('notebook'))!=bool(c['notebook_output']) or not mark.is_file() or json.loads(mark.read_text())!=c: fail('existing state conflicts with definition; will not overwrite')
        say('PASS existing preparation reused'); return
    if (P/'arena_work'/n/'state.json').exists() or (shared/'control/competition.yaml').exists(): fail('orchestration exists without Kaggle state; investigate, do not reinitialize')
    if comp.exists() and (not mark.is_file() or json.loads(mark.read_text())!=c): fail(f'partial/unknown competition directory {comp}; inspect before retry')
    if not c.get('local'): kg('check')
    if c.get('local') and not override: fail('local task requires --data folder containing train.csv/test.csv')
    files=data(c,override); check_files(c,files)
    train,test,sample=files
    if not comp.exists(): comp.mkdir(parents=True); mark.write_text(json.dumps(c,indent=2)+'\n')
    if not (comp/'data/raw/train.csv').is_file() or not (comp/'data/raw/test.csv').is_file() or (c.get('adapter') and not (comp/'adapter.json').is_file()):
        args=['new',n,'--train',train,'--test',test]
        if c.get('adapter'): args+=['--adapter',d/c['adapter']]
        arena(*args)
    if c.get('local'): say('PASS prepared local '+n); return
    args=['adopt',c['slug'],'--name',n,'--max-submissions',str(c['max_submissions'])]
    if sample: args+=['--sample-submission',sample]
    if c['notebook_output']:
        args+=['--notebook-output',c['notebook_output']]
        if c.get('notebook_columns'): args+=['--notebook-columns',c['notebook_columns']]
        if os.environ.get('KAGGLE_USER'): args+=['--kaggle-user',os.environ['KAGGLE_USER']]
    kg(*args); say('PASS prepared '+n)
def readiness(c,download=False):
    n=c['name']; requests=c['models'];
    if not requests: return
    import yaml
    accepted=E/'competitions'/n/'competition.yaml'
    prior_gpu=accepted.is_file() and any((x or {}).get('models') for key,x in (yaml.safe_load(accepted.read_text()).get('text',{}).get('rungs',{})).items() if key in ('encoder','small_llm'))
    # Only the inherited CUDA rungs are supported. CPU counts remain available.
    if not shutil.which('nvidia-smi') or not SET.get('hardware',{}).get('cuda'):
        if prior_gpu: fail('accepted GPU run cannot resume without CUDA; no spec changes made')
        proof=P/n/'GPU_READINESS.json'; proof.parent.mkdir(parents=True,exist_ok=True); proof.write_text(json.dumps({'models':[], 'gpu':{'cuda':False}, 'reason':'CUDA unavailable; counts only'})); say('WARN CUDA unavailable; CPU text counts only'); return
    try: gpu_guard(n)
    except SystemExit as e:
        if prior_gpu: raise
        say(str(e)+'; CPU counts only'); proof=P/n/'GPU_READINESS.json'; proof.parent.mkdir(parents=True,exist_ok=True); proof.write_text(json.dumps({'models':[], 'gpu':{'cuda':False}, 'reason':'GPU busy'})); return
    proof=P/n/'GPU_READINESS.json'; proof.parent.mkdir(parents=True,exist_ok=True)
    # Reuse previous successful evidence if recent and exact library versions + model configuration match.
    sys.path.insert(0,str(E/'core')); from arena import machine
    os.environ.pop('ARENA_FAKE_GPU',None)
    versions=machine.versions(); current=machine.gpu(refresh=True)
    if not current.get('cuda'):
        if prior_gpu: fail('accepted GPU run cannot resume without working CUDA')
        proof.write_text(json.dumps({'models':[], 'gpu':{'cuda':False},'reason':'PyTorch CUDA probe failed'})); say('WARN CUDA probe failed; counts only'); return
    if current.get('free_gb',0)<0.8*current.get('memory_gb',1):
        if prior_gpu: fail('GPU busy; accepted GPU run left unchanged')
        proof.write_text(json.dumps({'models':[], 'gpu':{'cuda':False},'reason':'GPU busy'})); say('WARN GPU busy; counts only'); return
    def configsha(m):
        f=MODELS/m/'config.json'; return hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None
    known={}
    for path in (OLD/'arena_shared_codex/GPU_READINESS.json',proof):
        try:
            ev=json.loads(path.read_text()); age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(ev['utc'])).total_seconds()
            if 0<=age<=7*86400 and ev.get('versions')==versions and ev.get('half_precision')=='1' and ev['gpu'].get('cuda') and all(ev['gpu'].get(k)==current.get(k) for k in ('name','memory_gb','cuda_version','torch')):
                for x in ev['models']:
                    if x.get('config_sha256') and x['config_sha256']==configsha(x['model']): known[(x['rung'],x['model'])]=x
        except (OSError,ValueError,KeyError,TypeError): pass
    fresh=[]; missing=[]
    for rung,model,repo in requests:
        if not configsha(model):
            if not download: missing.append(model); continue
            say('Downloading missing approved model '+model)
            MODELS.mkdir(parents=True,exist_ok=True)
            if not shutil.which('hf',path=ENV['PATH']): say('WARN hf CLI unavailable; skipping '+model); continue
            cmd=['hf','download',repo,'--local-dir',MODELS/model]
            if model=='deberta-v3-base': cmd+=['--revision','refs/pr/14']
            if run(cmd,check=False).returncode: say('WARN model download failed; skipping '+model); continue
        if (rung,model) not in known: fresh.append(f'{rung}:{model}')
        else: say(('PASS reuse ' if known[(rung,model)]['passed'] else 'SKIP known failed ')+model)
    if missing: say('Missing approved models (not installed automatically): '+', '.join(missing))
    if fresh:
        scratch=proof.with_suffix('.trial.json')
        scratch.unlink(missing_ok=True)
        r=run([PY,E/'orchestrator/gpu_check.py',scratch,*fresh],check=False)
        if scratch.exists():
            ev=json.loads(scratch.read_text());
            for x in ev.get('models',[]): known[(x['rung'],x['model'])]=x
            scratch.unlink()
        if r.returncode: say('WARN one or more fresh model trials failed; only passing models may be used')
    entries=[known[(r,m)] for r,m,_ in requests if (r,m) in known]
    out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),versions=versions,gpu=current,half_precision='1',models=entries)
    tmp=proof.with_suffix('.part'); tmp.write_text(json.dumps(out,indent=2)+'\n'); tmp.replace(proof)
    if not any(x['passed'] for x in entries):
        if prior_gpu: fail('accepted GPU run requires passing readiness; no spec changes made')
        say('WARN no approved GPU model passed; CPU counts only')
    say('PASS verified GPU models: '+', '.join(x['model'] for x in entries if x['passed']))
def approval(c, approved=False):
    n=c['name'];
    if c.get('local'): return
    st=json.loads(state(n).read_text())
    marker=BASE/'tmp'/f'{n}.revoked'
    if marker.exists(): kg('revoke',n); st=json.loads(state(n).read_text())
    if not st['standing'].get('approved'):
        say('Check Kaggle rules, current eligibility and remaining account-wide allowance. Default caps 8 total / 3 per UTC day are local only. Type yes to approve; any other response runs without submissions.')
        if approved: kg('approve',n,'--max',str(c['max_submissions']),'--per-day',str(c['per_day']),input='yes\n',text=True)
        else: say('No new submission approval granted. Use ./arena approve explicitly.'); return
        if json.loads(state(n).read_text())['standing'].get('approved'): marker.unlink(missing_ok=True)
def worker_cmd(c,which):
    return shlex.join([PY,str(BASE/'manager.py'),'worker',c['name'],which])
def start(c,download=False):
    n=c['name'];
    if not state(n).exists() and not (c.get('local') and (E/'competitions'/n/'arena161-definition.json').exists()): fail('prepare first')
    if alive(n):
        ps=panes(n); say('Existing workers: '+', '.join(ps))
        if 'executor:0' in ps:
            if not c.get('local') and 'watcher:0' not in ps:
                (BASE/'tmp'/f'{n}.watch-stop').unlink(missing_ok=True); spawn_worker(c,'watcher')
            if not worker_alive(n,'exporter') and not (BASE.parent.parent/'exports'/BACKEND/n/'REPLAY.json').is_file(): spawn_worker(c,'exporter')
            return
        if 'watcher:0' in ps: fail('executor stopped but watcher still active; run stop, allow watcher step to end, then retry start')
    (BASE/'tmp'/f'{n}.watch-stop').unlink(missing_ok=True)
    if c['models']: readiness(c,download)
    else: arena('doctor','--chat')
    # Resume from accepted state, never initialize a second run.
    if (P/n/'control/command.txt').is_file(): arena('resume',n)
    spawn_worker(c,'executor')
    if not c.get('local'): spawn_worker(c,'watcher')
    if not worker_alive(n,'exporter') and not (BASE.parent.parent/'exports'/BACKEND/n/'REPLAY.json').is_file(): spawn_worker(c,'exporter')
    say('PASS started worker processes for '+n)
def worker(c,which):
    n=c['name']; env=dict(ENV)
    if not c['models'] or not SET.get('hardware',{}).get('cuda') or not any(m.get('passed') for m in json.loads((P/n/'GPU_READINESS.json').read_text()).get('models',[])): env['CUDA_VISIBLE_DEVICES']=''
    if c.get('local') and which=='watcher': fail('local task has no watcher')
    # Retain exclusive run worker lock; separate lock serializes training and local notebook replay.
    env['ARENA_JOB_LOCK']=str(BASE/'tmp'/f'{n}.job.lock')
    env['ARENA_SUBMIT_LOCK']=str(BASE/'tmp'/f'{n}.submit.lock')
    env['ARENA_REVOKE_MARKER']=str(BASE/'tmp'/f'{n}.revoked')
    env['ARENA_WATCH_STOP']=str(BASE/'tmp'/f'{n}.watch-stop')
    cmd=['bash',str(E/'arena.sh'),'run',n,'--no-model'] if which=='executor' else [PY,str(E/'kaggle_part/kaggle_tool.py'),'watch',n]
    if which=='exporter':
        work=P/'arena_work'/n if BACKEND!='claude' else P/n/'delivery'
        cmd=[PY,str(BASE/'exporter.py'),str(E/'competitions'/n),str(work),str(BASE.parent.parent/'exports'/BACKEND/n),'--watch',str(P/n/'control/command.txt')]
    if which!='watcher':
        # No Kaggle or other API credentials are required for the private executor/exporter.
        for k in list(env):
            if any(x in k.upper() for x in ('TOKEN','API_KEY','PASSWORD','SECRET','KAGGLE_KEY','KAGGLE_USERNAME','AWS_ACCESS_KEY','AWS_SESSION_KEY')): env.pop(k,None)
    with (BASE/'tmp'/f'{n}.{which}.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: fail(f'{which} already active')
        with (BASE/'logs'/f'{n}-{which}.log').open('a') as log:
            # keep both tmux output and durable logs, without capturing credentials
            proc=subprocess.Popen(cmd,cwd=E,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            try:
                for line in proc.stdout: print(line,end='',flush=True); log.write(line); log.flush()
            finally:
                if proc.poll() is None: proc.terminate()
            return proc.wait()
def launch(c,d,resume=False):
    n=c['name']; work=P/'arena_work'/n/'state.json'
    if not alive(n) or 'executor:0' not in panes(n): fail('executor not active; run start first')
    hb=P/n/'control/executor_heartbeat.json'; profile=P/n/'reports/setup_profile.json'
    # Do not wait for setup_done: requires the spec that Codex will publish.
    for _ in range(60):
        if hb.exists() and time.time()-hb.stat().st_mtime<300 and profile.exists(): break
        if not alive(n) or 'executor:0' not in panes(n): fail('executor exited before profile; inspect status and logs')
        say('Waiting for local executor profile (not reinstalling anything)...'); time.sleep(5)
    else: fail('profile not ready; executor remains running. Inspect status and run launch later.')
    if resume and BACKEND!='claude' and not work.exists(): fail('no existing orchestration state; use launch')
    prefix='Resume existing durable state; never initialize twice.\n' if work.exists() else 'Start a new run. Initialize once only.\n'
    prompt=prefix+(d/'KICKOFF.md').read_text().replace('Codex orchestrator','Claude Code orchestrator' if BACKEND=='claude-local' else 'Codex orchestrator')+'\nRead CODEX_RUN_PROTOCOL.md. Actual submission approval is recorded by the private watcher; never ask roles to access it.\n'
    if BACKEND=='claude':
        # Cloud tools are outside the local launcher; give the operator an exact handoff.
        shared=Path(SET['cloud_shared']); kickoff=shared/n/'CLOUD_KICKOFF.md'
        source=(BASE/'cloud_kit.zip'); dst=shared/'arena-1.6.1-cloud-kit.zip'
        if not dst.exists(): shutil.copy2(source,dst)
        cloud=(d/'CLOUD_KICKOFF.md').read_text()
        cloud=cloud.replace('ARENA_SHARED_FOLDER_NAME',shared.name)
        kickoff.write_text(prefix+cloud)
        if resume or (shared/n/'control/competition.yaml').exists(): kickoff.write_text('Resume the existing cloud chat and its durable state. Never initialize a second run.\n'+cloud)
        say(f'Cloud handoff: open Claude with Drive and fresh role tools; attach {dst} and paste {kickoff}. Executor is running.'); return
    cli='claude' if BACKEND=='claude-local' else 'codex'
    if cli=='codex': run([SET.get('tools',{}).get('codex') or 'codex','login','status'],cwd=P)
    if not shutil.which(cli,path=ENV['PATH']): fail(f'{cli} CLI unavailable; authenticate/install separately')
    executable=SET.get('tools',{}).get(cli) or cli
    # Hold an orchestration session lock through the real CLI, preventing duplicate sessions.
    with (BASE/'tmp'/f'{n}.orchestrator.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: fail('orchestrator already active for this run; do not initialize twice')
        return run([executable,prompt],cwd=P,check=False).returncode
def status(c):
    n=c['name'];
    if (BASE/'tmp'/f'{n}.revoked').exists(): say('Standing approval revoked (marker set)')
    say('workers: '+(', '.join(panes(n)) or 'not active'))
    if (E/'competitions'/n).exists(): arena('status',n,check=False)
    for rel in ('control/executor_heartbeat.json','kaggle/kaggle_submissions.md'):
        p=P/n/rel
        if p.exists(): say(f'\n{rel}:\n'+p.read_text())
    work=P/'arena_work'/n/'state.json'
    if work.exists(): run([PY,P/KIT/'orchestrator/orch.py','show',work.parent],check=False,cwd=P)
    out=BASE.parent.parent/'exports'/BACKEND/n/'REPLAY.json'
    if out.is_file(): say('Export: '+str(out.parent)); say(out.read_text())
    say('Logs: '+str(BASE/'logs'))
def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('action',choices=['list','prepare','kickoff','start','launch','resume','status','approve','revoke','stop','pause','continue','gpu-check','notebook','notebook-test','record','submit','worker','stop-watcher']); ap.add_argument('name',nargs='?'); ap.add_argument('extra',nargs='*'); ap.add_argument('--data'); ap.add_argument('--confirmed',action='store_true'); ap.add_argument('--approve-plan',action='store_true'); ap.add_argument('--download-models',action='store_true'); ap.add_argument('--model'); ap.add_argument('--public-score',type=float); ap.add_argument('--private-score',type=float); ap.add_argument('--file'); a=ap.parse_args()
    if a.action=='list':
        for d in sorted((BASE/'runbooks').iterdir()):
            if (d/'competition.json').is_file(): say(d.name+'  '+conf(d.name)[0]['slug'])
        return
    if not a.name: ap.error('competition name required')
    c,d=conf(a.name); n=a.name
    if a.action=='worker':
        if len(a.extra)!=1 or a.extra[0] not in ('executor','watcher','exporter'): fail('invalid worker')
        return worker(c,a.extra[0])
    if a.action=='status': return status(c)
    if a.action=='launch': return launch(c,d)
    if a.action=='resume':
        if BACKEND!='claude' and not (P/'arena_work'/n/'state.json').exists(): fail('no existing orchestration state; use kickoff or launch')
        if not alive(n) or 'executor:0' not in panes(n):
            with (BASE.parent.parent/'management.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX); start(c,a.download_models)
        return launch(c,d,True)
    # Serialize management without holding lock during Codex or workers.
    with (BASE.parent.parent/'management.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if a.action in ('prepare','kickoff'):
            prepare(c,d,a.data or os.environ.get('ARENA_DATA'))
            if a.action=='prepare': return
            if c.get('local') and not a.confirmed: fail('local launch requires approved plan (--confirmed internally)')
            approval(c,a.approve_plan); start(c,a.download_models)
        elif a.action=='start': start(c,a.download_models)
        elif a.action=='gpu-check':
            if alive(n): fail('stop this run before revalidating GPU; do not interrupt training')
            readiness(c,a.download_models)
        elif a.action=='approve': approval(c,True); (BASE/'tmp'/f'{n}.revoked').unlink(missing_ok=True) if json.loads(state(n).read_text())['standing'].get('approved') else None
        elif a.action=='stop-watcher':
            if not c.get('local'): (BASE/'tmp'/f'{n}.watch-stop').touch()
            say('Watcher stops after its current step; check status before manual submission')
        elif a.action in ('revoke','stop'):
            if c.get('local'):
                if a.action=='stop': arena('stop',n)
                else: say('No Kaggle submission for local tasks')
                return
            (BASE/'tmp'/f'{n}.revoked').touch()
            # Marker blocks subsequent network writes immediately; watcher reconciles persisted approval on next pass.
            with (BASE/'tmp'/f'{n}.submit.lock').open('a') as sl:
                try:
                    fcntl.flock(sl,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError: say('Revocation marker written; watcher is in a step. No new remote writes; an already in-flight request may finish.')
                else:
                    fcntl.flock(sl,fcntl.LOCK_UN); kg('revoke',n)
            if a.action=='stop':
                (BASE/'tmp'/f'{n}.watch-stop').touch(); arena('stop',n); say('Executor stops after current job; watcher stops after its current step. Approval revoked. An in-flight remote request may finish.')
        elif a.action in ('pause','continue'): arena('pause' if a.action=='pause' else 'resume',n)
        elif a.action in ('notebook','notebook-test','record','submit'):
            # Avoid concurrent watcher mutations or replay racing GPU jobs. Require watcher stopped for manual submissions/records.
            if c.get('local'): fail('local task has no Kaggle integration')
            if a.action in ('record','submit') and worker_alive(n,'watcher'): fail('revoke, then use stop-watcher before manual record/submit')
            if a.action=='notebook':
                if alive(n) and 'watcher:0' in panes(n): fail('revoke and use stop-watcher before manual notebook build')
                if not c['notebook_output']: fail('file competition; use submit')
                args=['notebook',n,'--output-file',c['notebook_output']]
                if c.get('notebook_columns'): args+=['--columns',c['notebook_columns']]
                if a.model: args+=['--submission',a.model]
                with (BASE/'tmp'/f'{n}.job.lock').open('a') as jl: fcntl.flock(jl,fcntl.LOCK_EX); kg(*args)
            elif a.action=='notebook-test':
                with (BASE/'tmp'/f'{n}.job.lock').open('a') as jl: fcntl.flock(jl,fcntl.LOCK_EX); kg('notebook-test',n)
            elif a.action=='record':
                if not a.model or a.public_score is None: fail('record requires --model and --public-score')
                args=['record',n,'--model',a.model,'--public-score',str(a.public_score)]
                if a.private_score is not None: args+=['--private-score',str(a.private_score)]
                kg(*args)
            else:
                if c['notebook_output']: fail('code competition: use notebook and upload manually')
                kg('submit',n,*(['--file',a.file] if a.file else []))
    if a.action=='kickoff': return launch(c,d)
if __name__=='__main__':
    try: sys.exit(main() or 0)
    except subprocess.CalledProcessError as e: fail(f'command exited {e.returncode}; see lines above. No environment modifications attempted.')
