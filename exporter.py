#!/usr/bin/env python3
"""Export exact selected code, predictions and docs; independently replay in a new directory."""
import argparse, time, fcntl, hashlib, importlib.metadata as md, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent; KIT='arena-kaggle-agentic-competitor'
CORE=next((p for p in (HERE/'private'/KIT/'core',HERE/KIT/'core') if p.is_dir()),None)
if CORE: sys.path.insert(0,str(CORE))
from arena import config, referee, machine
import pandas as pd
import numpy as np

REPLAY='''#!/usr/bin/env python3
import argparse, json, os, subprocess, sys, tempfile, importlib.util
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser(); p.add_argument('--train',required=True,type=Path); p.add_argument('--test',required=True,type=Path); p.add_argument('--output',default='predictions.csv',type=Path); p.add_argument('--models',default=Path.home()/'arena_models',type=Path); a=p.parse_args()
train,test=a.train.resolve(),a.test.resolve(); out=a.output.resolve(); out.parent.mkdir(parents=True,exist_ok=True)
settings=json.loads((R/'replay_config.json').read_text()); env=dict(os.environ,**settings['env']); env['ARENA_MODELS_DIR']=str(a.models.resolve())
# Use only the model code and optional original row-local adapter; Arena itself is not imported.
with tempfile.TemporaryDirectory(prefix='arena-replay-') as temp:
    work=Path(temp); model=work/'model'; model.mkdir()
    if (R/'adapter.py').exists():
        spec=importlib.util.spec_from_file_location('adapter',R/'adapter.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        def adapt(src,dst):
            x=pd.read_parquet(src) if src.suffix.lower()=='.parquet' else pd.read_csv(src,sep='\\t' if src.suffix.lower()=='.tsv' else ',',low_memory=False)
            y=mod.adapt(x.copy()); assert len(x)==len(y); y.to_csv(dst,index=False); return dst
        train=adapt(train,work/'train.csv'); test=adapt(test,work/'test.csv')
    for script,args in [('train.py',['--train',str(train),'--model-dir',str(model)]),('predict.py',['--model-dir',str(model),'--input',str(test),'--output',str(work/'pred.csv')])]:
        subprocess.run([sys.executable,script,*args],cwd=R/'code',env=env,check=True,timeout=settings['timeout'])
    idc=settings['id']; ids=pd.read_csv(test,usecols=[idc],dtype=str,keep_default_na=False)[idc]; pred=pd.read_csv(work/'pred.csv',dtype=str,keep_default_na=False)
    assert list(pred.columns)==settings['columns'] and pred[idc].is_unique and set(pred[idc])==set(ids) and len(pred)==len(ids)
    pred.set_index(idc).loc[ids].reset_index().to_csv(out,index=False)
print('Predictions:',out)
'''

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def export(comp,work,out,chosen=None,docs=None):
    comp,work,out=map(Path,(comp,work,out)); cfg=config.load(comp); P=config.paths(comp,cfg)
    if chosen is None:
        state=work/'state.json'; choice=work/'record/final_choice.md'
        if not state.is_file() or not choice.is_file(): raise ValueError('recorded final choice is required; do not infer a winner from directory order')
        chosen=json.loads(state.read_text()).get('final_model')
        if not chosen or f'`{chosen}`' not in choice.read_text(): raise ValueError('final choice record mismatch')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',chosen) or chosen in ('.','..'): raise ValueError('invalid selected model')
    final=P['final_dir']/chosen; code=P['runs']/chosen/'code'
    if not (final/'READY').is_file() or not (final/'predictions.csv').is_file(): raise ValueError('selected final predictions not READY')
    docs=Path(docs) if docs else work/'record'
    required={'WRITEUP.md':docs/'REPORT.md','HOW_TO_EXPLAIN_IT.md':docs/'HOW_TO_EXPLAIN_IT.md'}
    if any(not x.is_file() or not x.stat().st_size for x in required.values()): raise ValueError('writer/reviewer documents not ready')
    if out.exists():
        marker=out/'REPLAY.json'
        if marker.is_file() and json.loads(marker.read_text()).get('model')==chosen and json.loads(marker.read_text()).get('predictions_sha256')==sha(final/'predictions.csv'):
            print('PASS existing export:',out); return out
        raise ValueError('export destination already exists; choose a new --output directory')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.arena-export-',dir=out.parent) as tmp:
        stage=Path(tmp)/'export'; stage.mkdir(); shutil.copytree(code,stage/'code',ignore=referee.IGNORE)
        # Keep no raw files, logs, credentials, model weights or role transcripts.
        if (comp/'adapter.py').is_file(): shutil.copy2(comp/'adapter.py',stage/'adapter.py')
        for dst,src in required.items(): shutil.copy2(src,stage/dst)
        audit=sorted(docs.glob('r*_auditor_findings.md'))
        (stage/'RED_TEAM_REPORT.md').write_text('# RED TEAM findings\n\n'+'\n\n'.join(x.read_text() for x in audit) if audit else '# RED TEAM findings\n\nNo agent findings supplied; this is not evidence of an audit.\n')
        shutil.copy2(comp/'competition.yaml',stage/'competition.yaml'); shutil.copy2(final/'predictions.csv',stage/'predictions.csv')
        env=referee.env_for(cfg)
        keys=('ARENA_ID_COLUMN','ARENA_TARGET_COLUMN','ARENA_POSITIVE_CLASS','ARENA_TRAIN_ONLY_COLUMNS','ARENA_SCORE_COLUMN','ARENA_CORES','ARENA_INPUTS','ARENA_TASK','ARENA_VALUE','ARENA_TEXT_COLUMN','ARENA_GROUP_COLUMN','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE','TOKENIZERS_PARALLELISM','CUBLAS_WORKSPACE_CONFIG','TQDM_DISABLE','PYTHONHASHSEED','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','LOKY_MAX_CPU_COUNT')
        chosen_env={k:env[k] for k in keys if k in env}; chosen_env['ARENA_HALF_PRECISION']=os.environ.get('ARENA_HALF_PRECISION','1')
        expected=pd.read_csv(final/'predictions.csv',dtype=str,keep_default_na=False)
        cols=list(expected.columns); idc=cfg['id_column']
        settings=dict(env=chosen_env,timeout=int(max(60, cfg['limits']['train_minutes']*60, *[r.get('train_minutes',0)*60 for r in cfg['text']['rungs'].values()])),columns=cols,id=idc)
        (stage/'replay_config.json').write_text(json.dumps(settings,indent=2)+'\n'); (stage/'reproduce.py').write_text(REPLAY)
        # Pin packages actually present, including transitive packages if used by the chosen code. Avoid editable/private URLs.
        packages=machine.versions(); declared=__import__('arena.limits',fromlist=['declared']).declared(code)
        gpu=bool(declared.get('base_model')) or any('import torch' in p.read_text(errors='ignore') for p in code.glob('*.py'))
        names=['numpy','pandas','scikit-learn','xgboost','pyyaml','joblib','pyarrow','scipy','threadpoolctl','python-dateutil','pytz','tzdata','six']
        if gpu: names+=['torch','transformers','tokenizers','sentencepiece','protobuf','huggingface-hub','safetensors','accelerate','peft','regex','tqdm','packaging','filelock','fsspec','requests']
        pins=[]
        for name in sorted(set(names)):
            try: pins.append(name+'=='+md.version(name))
            except md.PackageNotFoundError: pass
        (stage/'requirements.txt').write_text('\n'.join(pins)+'\n')
        if (comp/'adapter.py').is_file():
            raw=comp/'data/original'; train=next(raw.glob('train.*')); test=next(raw.glob('test.*'))
        else: train=P['raw_train']; test=P['raw_test']
        replay=Path(tmp)/'replayed.csv'
        subprocess.run([sys.executable,stage/'reproduce.py','--train',train.resolve(),'--test',test.resolve(),'--output',replay,'--models',config.models_root()],check=True)
        actual=pd.read_csv(replay,dtype=str,keep_default_na=False)
        if list(actual.columns)!=cols or not expected[idc].equals(actual[idc]): raise ValueError('independent replay IDs/columns differ')
        exact=cfg['checks']['rerun']=='exact'; maxdiff=0.0; equal=True
        for col in cols[1:]:
            if cfg['task_type']=='binary' or cfg['probabilities']:
                a,b=pd.to_numeric(expected[col]).to_numpy(),pd.to_numeric(actual[col]).to_numpy(); maxdiff=max(maxdiff,float(np.max(np.abs(a-b)))); equal=equal and bool(np.allclose(a,b,rtol=0,atol=1e-10))
            else: equal=equal and expected[col].equals(actual[col])
        evidence=dict(model=chosen,rows=len(expected),columns=cols,train_sha256=sha(train),test_sha256=sha(test),predictions_sha256=sha(final/'predictions.csv'),reproduced_predictions_match=equal,max_absolute_numeric_difference=maxdiff,exact_required=exact,python=packages.get('python',sys.version.split()[0]),gpu_dependencies=gpu)
        if exact and not equal: raise ValueError('independent replay mismatch under exact policy')
        (stage/'REPLAY.json').write_text(json.dumps(evidence,indent=2)+'\n')
        (stage/'README.md').write_text('# Arena solution export\n\nUse the same Python and compatible hardware as recorded in REPLAY.json. Keep supplied datasets private.\n\n```sh\npython -m pip install -r requirements.txt\npython reproduce.py --train /path/to/train.csv --test /path/to/test.csv --output reproduced.csv\n```\n\nGPU solutions require the recorded compatible PyTorch wheel and separately obtained approved model weights in `--models`; see code and competition.yaml. Check REPLAY.json for actual replay evidence; a non-exact GPU run is not proof of identical predictions. Review all code, docs and distribution rights before sharing.\n')
        (stage/'.gitignore').write_text('*.csv\n*.parquet\n*.joblib\n*.pkl\n*.safetensors\n*.pt\n.env*\n__pycache__/\n.venv/\nmodels/\n')
        stage.rename(out)
    print('PASS export',out,'exact replay:',equal,flush=True); return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('comp'); p.add_argument('work'); p.add_argument('output'); p.add_argument('--watch',type=Path); a=p.parse_args()
    try:
        if a.watch:
            marker=Path(a.work)/'record/DELIVERY_READY'
            print('Waiting for reviewed final-delivery marker:',marker,flush=True)
            while not marker.is_file():
                if a.watch.is_file() and a.watch.read_text().strip()=='stop': sys.exit(0)
                time.sleep(5)
        lock=os.environ.get('ARENA_JOB_LOCK')
        if lock:
            with open(lock,'a') as f:
                fcntl.flock(f,fcntl.LOCK_EX); export(a.comp,a.work,a.output)
        else: export(a.comp,a.work,a.output)
    except (ValueError,OSError,subprocess.CalledProcessError,StopIteration) as e: sys.exit('FAIL export: '+str(e))
