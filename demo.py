#!/usr/bin/env python3
"""Deterministic offline end-to-end smoke test: real core, not simulated agents."""
import json, os, shutil, sys, tempfile, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; KIT='arena-kaggle-agentic-competitor'
CORE=next(p for p in (HERE/'private'/KIT/'core',HERE/KIT/'core') if p.is_dir()); sys.path.insert(0,str(CORE))
from arena import synthetic, bundle, config, referee
from arena.executor import Executor
import yaml

def generate(path,small=False):
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    tr,te,_=synthetic.make(n_train=1600 if small else 6000,n_test=300 if small else 1500,seed=10,positive_rate=.15)
    tr.to_csv(path/'train.csv',index=False); te.to_csv(path/'test.csv',index=False)

def demo(root):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    if (root/'result.json').is_file(): print((root/'result.json').read_text()); return
    # Unique temp directory ensures re-run after failure never overwrites evidence.
    work=Path(tempfile.mkdtemp(prefix='demo-',dir=root)); comp=work/'competitions/demo'; raw=comp/'data/raw'; generate(raw,small=True)
    shared=work/'shared'; shared.mkdir(); os.environ.update(ARENA_SHARED=str(shared),ARENA_COMPETITIONS=str(work/'competitions'),ARENA_FAKE_GPU='0',CUDA_VISIBLE_DEVICES='')
    ex=Executor(comp,use_llm=False,poll=0); ex.run(once=True); x=shared/'demo'
    spec={'name':'demo','data':{'id_column':'row_id','target_column':'label','time_column':'event_time'},'task':{'type':'binary','positive_class':1},'metric':{'primary':'roc_auc','also_report':['pr_auc']},'holdout':{'method':'random_stratified','fraction':.2},'limits':{'cores':2,'train_minutes':2,'max_rounds':2},'checks':{'rerun':'exact','id_and_order_invariance':'reject'},'significance':{'resamples':100,'win_share':.9},'adversarial_auditor':{'auditor_jobs':True,'fraudster_jobs':False}}
    (x/'control/competition.yaml').write_text(yaml.safe_dump(spec)); ex.run(once=True)
    assert (x/'reports/setup_done.md').is_file(), 'spec not accepted'
    def job(id,kind,**more):
        bundle.make_job(x/'jobs',dict(id=id,round=0 if kind in ('reference','baseline') else 1,kind=kind,title=kind,**more));
        for _ in range(4):
            ex.run(once=True)
            report=x/'reports'/f'{id}_report.md'
            if report.is_file(): break
        assert report.is_file() and 'status: **ok**' in report.read_text(), report.read_text() if report.is_file() else 'report missing'
    job('j0001','reference'); job('j0002','baseline')
    P=config.paths(comp); runs=referee.ok_runs(P); best=referee.best_run([r for r in runs if r.get('kind')=='baseline'] or runs); chosen=best['submission']
    w=work/'orchestration'; record=w/'record'; record.mkdir(parents=True); (w/'state.json').write_text(json.dumps({'final_model':chosen})); (record/'final_choice.md').write_text('Final model: `'+chosen+'`\n'); job('j0003','final',submission_id=chosen)
    (record/'REPORT.md').write_text('# Offline smoke test\n\nSynthetic data, deterministic logistic reference and XGBoost baseline. No AI roles were invoked; this verifies the executor and replay path only.\n\n'+(x/'reports/j0003_report.md').read_text().replace(str(work),'<demo>'))
    (record/'HOW_TO_EXPLAIN_IT.md').write_text('# Smoke test explanation\n\nThe selected template was fitted on labeled rows, then scored on held-out rows by the verifier. The final model was retrained and independently replayed. This is not an agentic research benchmark.\n')
    from exporter import export
    out=export(comp,w,work/'export'); evidence=json.loads((out/'REPLAY.json').read_text()); assert evidence['reproduced_predictions_match']
    result={'status':'PASS','mode':'deterministic smoke test (no live agent)','jobs':3,'selected_model':chosen,'predictions_rows':evidence['rows'],'independent_replay':True,'export':str(out)}
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='--generate': generate(sys.argv[2])
    else: demo(sys.argv[1])
