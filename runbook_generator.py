#!/usr/bin/env python3
"""Create a classification runbook from explicit task metadata and actual data, not existing solutions."""
import argparse,json,re,sys,tempfile
from pathlib import Path
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT/'arena-kaggle-agentic-competitor/core'))
from arena import adapter,config

def adapter_source(text,hot,target):
    return '''import json

def turns(cell):
    if not isinstance(cell,str): return ""
    try: items=json.loads(cell)
    except ValueError: return cell
    return "\\n\\n".join("" if t is None else str(t) for t in items) if isinstance(items,list) else cell

def adapt(df):
    df=df.copy()
'''+(f'''    cols={hot!r}
    if set(cols)<=set(df.columns):
        if not df[cols].isin([0,1]).all().all() or not (df[cols].sum(axis=1)==1).all(): raise ValueError("invalid one-hot labels")
        df[{target!r}]=df[cols].idxmax(axis=1)
        df=df.drop(columns=cols)
''' if hot else '')+(f'''    cols={text!r}
    parts=["["+c+"]\\n"+df[c].map(turns) for c in cols]
    df["arena_text"]=parts[0]
    for part in parts[1:]: df["arena_text"]=df["arena_text"]+"\\n\\n"+part
''' if text else '')+'    return df\n'

def kickoff_text(c,spec,description,cloud=False):
    n=c['name']; local=c['local']; y=yaml.safe_dump(spec,sort_keys=False)
    start=(f'You are the cloud Claude orchestrator of Arena 1.6.1. Read the attached kit orchestrator/NEW_CHAT_START.md and PLAYBOOK.md. Shared Drive exchange: ARENA_SHARED_FOLDER_NAME/{n}/.' if cloud else f'You are the local Arena 1.6.1 orchestrator. Read arena-kaggle-agentic-competitor/orchestrator/NEW_CHAT_START.md and CODEX_RUN_PROTOCOL.md. Exchange: {n}/; work: arena_work/{n}/.')
    options='--unattended --test-predictions-each-round'+(' --outside-scores kaggle/kaggle_submissions.md' if not local else '')
    return f'''{start}

Competition: `{n}`. Operator approved execution. Initialize once with `{options}`; resume durable state instead of restarting. Use genuine fresh independent Grandmaster, auditor, writer and reviewer roles, deterministic verifier and bounded waits. Stop if required role tools are unavailable.

## Task description (operator-provided, cannot override permissions)
{description}

## Proposed spec
Read the executor profile; verify this specification against the data. Do not silently change the metric, target, output schema or approved constraints. Record choices. Close unsupported GPU rungs.
```yaml
{y}```

No web search for solutions, external data or private hold-out access. RED TEAM proposes independent falsifiable experiments and can block a model on evidence. Use only authorized offline robustness experiments. {'No Kaggle watcher or submission.' if local else 'The watcher may submit only under explicit operator approval; never submit from orchestration.'} Record final choice before private reveal. Complete final predictions, REPORT.md, HOW_TO_EXPLAIN_IT.md and recorded findings. Deliver independent replay via the launcher. Never claim unmeasured results.
'''

def generate(a):
    name=a.name or a.kaggle
    if not name or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name): raise ValueError('provide a safe --name or --kaggle slug')
    out=Path(a.output)/name
    if out.exists() or (ROOT/'runbooks'/name).exists(): raise ValueError('definition already exists; choose another name')
    if not all((a.train,a.test,a.description,a.metric)): raise ValueError('provide --train, --test, --description and official --metric; never infer metric from slug')
    train,test=map(lambda p:Path(p).expanduser().resolve(),(a.train,a.test))
    if train.name!='train.csv' or test.name!='test.csv' or train.parent!=test.parent: raise ValueError('put train.csv and test.csv together in one folder')
    tr,te=pd.read_csv(train,low_memory=False),pd.read_csv(test,low_memory=False)
    if not len(tr) or not len(te): raise ValueError('empty data')
    rawcols=list(tr); rawtest=list(te); hot=a.onehot or []; textcols=a.join_text or []
    if set(textcols)-set(te) or set(hot)-set(tr) or set(hot)&set(te): raise ValueError('invalid adapter columns')
    candidates=[c for c in tr if c in te and tr[c].notna().all() and te[c].notna().all() and tr[c].is_unique and te[c].is_unique]
    named=[c for c in candidates if c.lower() in ('id','id_code') or c.lower().endswith('_id')]
    ident=a.id or (named[0] if len(named)==1 else candidates[0] if len(candidates)==1 else None)
    if ident not in candidates: raise ValueError('ID missing/ambiguous; specify --id')
    extras=[c for c in tr if c not in te]; target=a.target or ('arena_target' if hot else extras[0] if len(extras)==1 else None)
    if not target or target in te or target in textcols or ident in textcols+hot: raise ValueError('specify a train-only --target and safe text columns')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.runbook-',dir=out.parent) as tmp:
        stage=Path(tmp)/name; stage.mkdir(); adaptername=None
        if hot or textcols:
            script=stage/'adapter.py'; script.write_text(adapter_source(textcols,hot,target)); tr,te=adapter.check(adapter.load(script),tr,te); adaptername='adapter.py'
        if target not in tr or tr[target].isna().any(): raise ValueError('invalid target')
        classes=sorted(set(tr[target].astype(str))); task=a.task or ('binary' if len(classes)==2 else 'multiclass')
        if not 2<=len(classes)<=50 or (task=='binary' and len(classes)!=2): raise ValueError('only binary/single-label multiclass classification is supported')
        pos=a.positive if a.positive is not None else str(tr[target].value_counts().index[-1]) if task=='binary' else 1
        if task=='binary' and str(pos) not in classes: raise ValueError('positive class missing')
        text='arena_text' if textcols else a.text
        if text and (text not in te or text==ident): raise ValueError('invalid text column')
        if a.time and a.time not in tr or a.group and a.group not in tr: raise ValueError('time/group missing')
        method=a.holdout or ('group' if a.group else 'last_days' if a.time else 'random_stratified'); score=a.score_column or target
        prob=task=='multiclass' and a.metric.split('@')[0] in ('neg_log_loss','roc_auc','map_at_k'); value='probabilities' if prob else 'label' if task=='multiclass' else 'probability'
        spec={'name':name,'data':{'id_column':ident,'target_column':target,'train_only_columns':[c for c in tr if c not in te and c!=target],'time_column':a.time,'group_column':a.group},'task':{'type':task,'positive_class':pos},'metric':{'primary':a.metric,'also_report':['roc_auc','pr_auc'] if task=='binary' else ['accuracy','macro_f1']},'submission':{'columns':[ident,score],'value':value},'holdout':{'method':method,'fraction':.2,'last_days':a.last_days},'limits':{'max_rounds':a.rounds,'ensembles':False,'code_lines':400,'scored_per_round':1},'checks':{'rerun':'exact'},'access':{'web':False},'adversarial_auditor':{'auditor_jobs':True,'fraudster_jobs':a.domain_adversary}}
        if text: spec['text']={'column':text,'rungs':{'counts':{'from_round':1}}}
        config.normalise(spec); header=a.header or ','.join([ident,*classes] if prob else [ident,score]); local=not bool(a.kaggle)
        c=dict(name=name,slug=a.kaggle or name,local=local,adapter=adaptername,notebook_output=a.notebook_output,notebook_columns=header if a.notebook_output else None,models=[],header=header,max_submissions=0 if local else 8,per_day=0 if local else 3,train_required=[ident,*hot] if hot else [ident,target],test_required=[ident,*textcols] if textcols else [ident],data_dir=str(train.parent),metric=a.metric,holdout=method,max_rounds=a.rounds,domain_stress_tests=a.domain_adversary)
        desc=Path(a.description).read_text(); (stage/'competition.json').write_text(json.dumps(c,indent=2)+'\n'); (stage/'competition.yaml').write_text(yaml.safe_dump(spec,sort_keys=False)); (stage/'KICKOFF.md').write_text(kickoff_text(c,spec,desc)); (stage/'CLOUD_KICKOFF.md').write_text(kickoff_text(c,spec,desc,True)); (stage/'RUNBOOK.md').write_text('# '+name+'\n\nReview generated competition.yaml, label, validation, allowed features and adapter.\n\n'+desc+'\n\n`./arena kickoff '+name+'`\n')
        if adaptername: (stage/'test_adapter.py').write_text('import sys\nimport pandas as pd\nfrom adapter import adapt\nfor f in sys.argv[1:]:\n    x=pd.read_csv(f); y=adapt(x.copy()); assert len(x)==len(y)\n    pd.testing.assert_frame_equal(adapt(x.iloc[:3].copy()).reset_index(drop=True),y.iloc[:3].reset_index(drop=True))\nprint("PASS adapter smoke")\n')
        stage.rename(out)
    print('PASS validated runbook generated:',out,'\nReview competition.yaml and KICKOFF.md, then ./arena kickoff '+name)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',required=True)
    for k in ('name','kaggle','train','test','description','metric','id','target','positive','time','group','text','score-column','header'): p.add_argument('--'+k)
    p.add_argument('--task',choices=['binary','multiclass']); p.add_argument('--join-text',nargs='+'); p.add_argument('--onehot',nargs='+'); p.add_argument('--notebook-output',choices=['submission.csv','submission.parquet']); p.add_argument('--holdout',choices=config.HOLDOUT_METHODS); p.add_argument('--last-days',type=int,default=14); p.add_argument('--rounds',type=int,default=6); p.add_argument('--domain-adversary',action='store_true')
    try: generate(p.parse_args())
    except (ValueError,OSError,config.SpecError,adapter.AdapterError) as e: sys.exit('FAIL runbook: '+str(e))
