"""Numerical and input-contract checks, independent of the subprocess matrix."""
import sys, unittest
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'arena-kaggle-agentic-competitor/core'))
from arena import stress, stress_generic, metrics

class Contract(unittest.TestCase):
    def test_weighted_metrics_equal_unweighted_with_unit_weights(self):
        binary_y=np.array([0,0,0,1,1,1]); binary_p=np.array([.1,.2,.6,.3,.8,.9]); multi_y=np.array([0,1,2,0,1,2]); multi_p=np.array([[.8,.1,.1],[.2,.6,.2],[.1,.3,.6],[.3,.5,.2],[.1,.8,.1],[.2,.2,.6]])
        for task,y,p,proba in [('binary',binary_y,binary_p,False),('multiclass',multi_y,multi_p,True),('multiclass',multi_y,multi_p.argmax(axis=1),False)]:
            for metric in metrics.available(task):
                if task=='multiclass' and not proba and metric in metrics.NEEDS_PROBABILITIES: continue
                param=2 if metric=='map_at_k' else .5 if metrics.METRICS[metric][1] else None
                cfg={'task_type':task,'probabilities':proba,'metric':{'primary_name':metric,'primary_param':param}}
                with self.subTest(task=task,metric=metric,proba=proba):
                    self.assertAlmostEqual(metrics.primary(y,p,cfg),stress_generic.weighted_primary(y,p,np.ones(len(y)),cfg),places=12)
    def test_empty_or_unsupported_cohorts(self):
        cfg={'task_type':'binary','probabilities':False,'metric':{'primary_name':'roc_auc','primary_param':None}}
        self.assertIsNone(stress_generic.measure(np.array([]),np.array([]),cfg,None)['primary'])
        self.assertIsNone(stress_generic.measure(np.ones(3),np.array([.1,.2,.9]),cfg,None)['primary'])
        self.assertIsNone(stress_generic.measure(np.array([0,1]),np.array([.2,.9]),cfg,None,np.zeros(2))['primary'])
    def test_class_aware_quality(self):
        y=np.array([0,1,2]); s=np.array([[.7,.2,.1],[.1,.2,.7],[.1,.1,.8]])
        np.testing.assert_allclose(stress_generic.true_quality(y,s,{'task_type':'multiclass','probabilities':True}),[.7,.2,.8])
        np.testing.assert_allclose(stress_generic.true_quality(y,s.argmax(1),{'task_type':'multiclass','probabilities':False}),[1,0,1])
    def test_protected_and_malformed_inputs(self):
        f=pd.DataFrame({'id':['a'],'text':['A b'],'num':[1],'group':['x']})
        cfg={'id_column':'id','target_column':'label','train_only_columns':['group'],'text_column':'text','task_type':'multiclass'}
        for col in ('id','label','group','_half','unknown'):
            with self.subTest(col=col),self.assertRaises(ValueError):
                stress.check_columns({'kind':'perturb','set':{col:'x'}},f,cfg)
        for test in ({'kind':'perturb','set':{'num':{'text_op':'lowercase'}}},{'kind':'perturb','set':{'text':{'text_op':'nonexistent'}}},{'kind':'perturb','set':{'num':{'unknown':1}}},{'kind':'slice','where':{'_half':'private'}}):
            with self.assertRaises(ValueError): stress.check_columns(test,f,cfg)
        for b in (0,4,True):
            with self.assertRaises(ValueError): stress._validate(dict(name='test',kind='attack',why='test',options={'num':[1]},budget=b))
        # Transformations work on a shared, mixed-feature input without changing identity.
        altered=stress_generic.apply_set(f,{'num':{'scale':2},'text':{'text_op':'lowercase'}},cfg)
        self.assertEqual(altered.iloc[0].to_dict(),{'id':'a','text':'a b','num':2,'group':'x'})
        self.assertEqual(f.iloc[0].to_dict(),{'id':'a','text':'A b','num':1,'group':'x'})
if __name__=='__main__': unittest.main(verbosity=2)
