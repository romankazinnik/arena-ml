"""Real local training/prediction subprocesses; synthetic data; no external AI or GPU."""
import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'arena-kaggle-agentic-competitor/core'))
from arena import config, stress, referee, stress_generic

TRAIN='''import argparse, os, joblib, pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
p=argparse.ArgumentParser(); p.add_argument('--train'); p.add_argument('--model-dir'); a=p.parse_args()
d=pd.read_csv(a.train, keep_default_na=False); x=d.drop(columns=['id','label']); v=DictVectorizer(); m=LogisticRegression(random_state=0,max_iter=1000).fit(v.fit_transform(x.to_dict('records')),d.label.astype(str)); joblib.dump((v,m),a.model_dir+'/m.joblib')
'''
PRED='''import argparse,os,joblib,pandas as pd
p=argparse.ArgumentParser(); p.add_argument('--model-dir'); p.add_argument('--input'); p.add_argument('--output'); a=p.parse_args()
d=pd.read_csv(a.input,keep_default_na=False,dtype={'id':str}); v,m=joblib.load(a.model_dir+'/m.joblib'); x=v.transform(d.drop(columns=['id']).to_dict('records')); proba=m.predict_proba(x); mode=os.environ['ARENA_VALUE']; out=pd.DataFrame({'id':d.id})
if mode=='probabilities':
 for i,c in enumerate(m.classes_): out[c]=proba[:,i]
elif mode=='label': out['score']=m.predict(x)
else: out['score']=proba[:,list(m.classes_).index('1')]
out.to_csv(a.output,index=False)
'''
class Stress(unittest.TestCase):
 def run_case(self, mode, text):
  with tempfile.TemporaryDirectory() as t:
   comp=Path(t); multi=mode!='binary'; classes=['NA','blue','red'] if multi else ['0','1']
   spec={'name':'synthetic','data':{'id_column':'id','target_column':'label'},'task':{'type':'multiclass' if multi else 'binary'},'metric':{'primary':'neg_log_loss' if mode=='probabilities' else 'balanced_accuracy' if multi else 'roc_auc','also_report':[]},'submission':{'columns':['id','score'],'value':mode if multi else 'probability'},'limits':{'train_minutes':1,'cores':1},'adversarial_auditor':{'fraudster_jobs':True}}
   if text: spec['text']={'column':'text'}
   (comp/'competition.yaml').write_text(yaml.safe_dump(spec)); cfg=config.load(comp); P=config.paths(comp,cfg)
   def rows(n,prefix):
    d=pd.DataFrame({'id':[f'{prefix}{i}' for i in range(n)],'num':[i%len(classes) for i in range(n)],'group':['a' if (i//len(classes))%2 else 'b' for i in range(n)],'label':[classes[i%len(classes)] for i in range(n)]})
    if text: d['text']=['SAMPLE   '+c+' word' for c in d.label]
    return d
   dev=rows(180,'d'); hold=rows(120,'h'); hold['_half']=['public']*90+['private']*30
   hold.loc[hold['_half']=='private','id']=[f'PRIVATE_SENTINEL_{i}' for i in range(30)]
   for k,d in [('dev',dev),('holdout_full',hold),('holdout_features',hold.drop(columns=['label','_half'])),('raw_test',rows(48,'t').drop(columns='label'))]:
    P[k].parent.mkdir(parents=True,exist_ok=True); d.to_csv(P[k],index=False)
   P['split_info'].write_text(json.dumps({'classes':sorted(classes) if multi else None})); run=P['runs']/'r01'; code=run/'code'; code.mkdir(parents=True); (code/'train.py').write_text(TRAIN); (code/'predict.py').write_text(PRED)
   out,_,_=referee.pipeline(code,run/'initial','initial',cfg,P['dev'],P['holdout_features'],run/'initial.log')
   pred=referee.read_predictions(out,cfg,hold.id.tolist(),sorted(classes) if multi else None); pred.to_csv(run/'predictions.csv',index=False)
   P['stress_dir'].mkdir(); defs=[('slice',{'where':{'label':classes[0]}}),('perturb',{'where':{},'set':{'num':{'value':0}}}),('attack',{'where':{},'options':{'num':[0,1]},'budget':1}),('train_exclude',{'where':{'group':'a'}}),('reweight',{'match_test_on':['group']})]
   if text: defs.extend([('perturb',{'where':{},'set':{'text':{'text_op':'normalize_whitespace'}}}),('perturb',{'where':{},'set':{'text':{'text_op':'truncate_chars','chars':5}}}),('attack',{'where':{},'options':{'text':[{'text_op':'lowercase'},{'text_op':'mask_every_nth_word','every':2}]},'budget':1})])
   for i,(kind,fields) in enumerate(defs):
    (P['stress_dir']/f'{i}.yaml').write_text(yaml.safe_dump(dict(name=f'test{i}',kind=kind,why='synthetic robustness probe',**fields)))
   result=stress.run_for_submission(comp,'r01'); self.assertEqual(len(result['tests']),len(defs)); self.assertFalse(result['spec_errors']); self.assertFalse([x for x in result['tests'] if 'error' in x],result)
   self.assertNotIn('PRIVATE_SENTINEL',json.dumps(result)); self.assertTrue((run/'stress_public.md').is_file()); self.assertFalse((P['private_scores']/'r01_stress.json').exists())
   if multi or text:
    self.assertEqual(result['evaluation'],'public_only'); self.assertEqual(result['tests'][1]['public']['before']['rows'],90); self.assertIsNotNone(result['tests'][1]['public']['after']['primary']); self.assertAlmostEqual(result['tests'][4]['public']['test_mix_covered'],1)
    self.assertIn(classes[0],result['tests'][0]['public']['after']['per_class']) if multi else None
   # Protected columns and malformed specs must fail explicitly.
   (P['stress_dir']/'bad.yaml').write_text(yaml.safe_dump(dict(name='blocked',kind='perturb',why='bad input',where={},set={'id':'bad'})))
   specs,err=stress.load_specs(comp); self.assertFalse(err); self.assertRaises(ValueError,stress.check_columns,specs['blocked'],hold.drop(columns=['label','_half']),cfg)
 def test_multiclass_hard_tabular(self): self.run_case('label',False)
 def test_multiclass_probability_tabular(self): self.run_case('probabilities',False)
 def test_multiclass_hard_text(self): self.run_case('label',True)
 def test_multiclass_probability_text(self): self.run_case('probabilities',True)
 def test_binary_text(self): self.run_case('binary',True)
 def test_binary_tabular_legacy(self): self.run_case('binary',False)
 def test_grammar_and_text_ops(self):
  for name in ('../escape','/tmp/test','a b'):
   with self.assertRaises(ValueError): stress._validate(dict(name=name,kind='slice',why='x',where={}))
  self.assertEqual(stress_generic.text_change(pd.Series(['A  B']),{'text_op':'normalize_whitespace'}).iloc[0],'A B')
  self.assertEqual(stress_generic.text_change(pd.Series(['a b c']),{'text_op':'mask_every_nth_word','every':2}).iloc[0],'a [MASK] c')
  self.assertEqual(stress_generic.text_change(pd.Series(['AbC']),{'text_op':'lowercase'}).iloc[0],'abc')
  self.assertEqual(stress_generic.text_change(pd.Series(['AbC']),{'text_op':'uppercase'}).iloc[0],'ABC')
  self.assertEqual(stress_generic.text_change(pd.Series(['AbC']),{'text_op':'truncate_chars','chars':2}).iloc[0],'Ab')
  with self.assertRaises(ValueError): stress_generic.text_change(pd.Series(['a']),{'text_op':'truncate_chars','chars':0})
if __name__=='__main__': unittest.main(verbosity=2)
