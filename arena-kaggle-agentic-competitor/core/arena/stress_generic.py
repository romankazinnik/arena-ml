"""Deterministic, offline stress evaluation for text and multiclass classification.

Only the public validation half is scored during research. Changes are defined in
YAML, never executable code. The existing binary-tabular evaluator remains available.
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as sk

from . import config, metrics, referee

MAX_VARIANTS = 100_000
MAX_STEPS = 3
TEXT_OPS = ('normalize_whitespace', 'lowercase', 'uppercase', 'truncate_chars', 'mask_every_nth_word')


def text_change(series, rule):
    op = rule['text_op']
    if op not in TEXT_OPS:
        raise ValueError('unknown text_op')
    s = series.fillna('').astype(str)
    if op == 'normalize_whitespace':
        return s.str.replace(r'\s+', ' ', regex=True).str.strip()
    if op == 'lowercase':
        return s.str.lower()
    if op == 'uppercase':
        return s.str.upper()
    if op == 'truncate_chars':
        n = rule.get('chars')
        if type(n) is not int or not 1 <= n <= 100_000:
            raise ValueError('chars must be an integer between 1 and 100000')
        return s.str.slice(0, n)
    n = rule.get('every')
    if type(n) is not int or not 2 <= n <= 100:
        raise ValueError('every must be an integer between 2 and 100')
    return s.map(lambda x: ' '.join('[MASK]' if (i+1) % n == 0 else w for i,w in enumerate(x.split())))


def apply_set(feats, setting, cfg):
    from .stress import _apply_set
    out = feats.copy()
    for col, rule in setting.items():
        if isinstance(rule, dict) and 'text_op' in rule:
            if col not in out or col != cfg.get('text_column'):
                raise ValueError('text_op requires the configured text column')
            out[col] = text_change(out[col], rule)
        else:
            out = _apply_set(out, {col: rule})
    return out


def true_quality(y, s, cfg):
    """Higher is better: true-class probability, correct label, or signed binary score."""
    if cfg['probabilities']:
        return s[np.arange(len(y)), y.astype(int)]
    if cfg['task_type'] == 'multiclass':
        return (s == y).astype(float)
    return np.where(y == 1, s, -s)


def finite(v):
    return float(v) if np.isfinite(v) else None


def measure(y, s, cfg, classes, w=None):
    if not len(y) or (w is not None and not np.sum(w)>0):
        return {'rows': int(len(y)), 'primary': None}
    if w is not None:
        keep = w > 0
        y, s, w = y[keep], s[keep], w[keep]
    out = {'rows': int(len(y))}
    m = cfg['metric']; name, param = m['primary_name'], m['primary_param']
    multi = cfg['task_type'] == 'multiclass'
    # Scores are higher-is-better, following the referee's sign for log loss.
    if w is None:
        try:
            out['primary'] = finite(metrics.primary(y, s, cfg))
        except (ValueError, ZeroDivisionError):
            out['primary'] = None
    else:
        out['primary'] = weighted_primary(y, s, w, cfg)
    if multi:
        hard = metrics.hard(s)
        out['accuracy'] = finite(sk.accuracy_score(y, hard, sample_weight=w))
        labels = np.unique(y)
        recall = sk.recall_score(y, hard, labels=labels, average=None, zero_division=0, sample_weight=w)
        out['balanced_accuracy'] = float(np.mean(recall))
        out['macro_f1'] = float(sk.f1_score(y, hard, average='macro', zero_division=0, sample_weight=w))
        out['per_class'] = {str(classes[int(k)] if cfg['probabilities'] else k):
                            {'support': int((y == k).sum()), 'recall': float(v)} for k,v in zip(labels,recall)}
        if cfg['probabilities']:
            out['neg_log_loss'] = float(np.average(np.log(np.clip(true_quality(y,s,cfg),1e-15,1)),weights=w))
    elif len(np.unique(y)) == 2:
        out['roc_auc'] = float(sk.roc_auc_score(y,s,sample_weight=w))
        out['pr_auc'] = float(sk.average_precision_score(y,s,sample_weight=w))
    return out


def weighted_primary(y,s,w,cfg):
    """Importance-weighted version of the same primary metric, on observed support only."""
    name, param = cfg['metric']['primary_name'], cfg['metric']['primary_param']
    multi = cfg['task_type']=='multiclass'
    if not multi and len(np.unique(y)) < 2:
        return None
    hard = metrics.hard(s)
    if name == 'accuracy': return float(sk.accuracy_score(y,hard,sample_weight=w))
    if name == 'balanced_accuracy':
        return float(np.mean(sk.recall_score(y,hard,labels=np.unique(y),average=None,sample_weight=w,zero_division=0)))
    if name == 'macro_f1': return float(sk.f1_score(y,hard,average='macro',sample_weight=w,zero_division=0))
    if name == 'neg_log_loss':
        p = true_quality(y,s,cfg) if multi else np.where(y==1,s,1-s)
        return float(np.average(np.log(np.clip(p,1e-15 if multi else 1e-7,1 if multi else 1-1e-7)),weights=w))
    if name == 'roc_auc':
        if not multi: return float(sk.roc_auc_score(y,s,sample_weight=w))
        a = [sk.roc_auc_score(y==k,s[:,k],sample_weight=w) for k in range(s.shape[1]) if 0<(y==k).sum()<len(y)]
        return float(np.mean(a)) if a else None
    if name == 'pr_auc': return float(sk.average_precision_score(y,s,sample_weight=w))
    if name == 'map_at_k':
        top=np.argsort(-s,axis=1,kind='stable')[:,:int(param)]
        return float(np.average(((top==y[:,None])/np.arange(1,top.shape[1]+1)).sum(axis=1),weights=w))
    # Threshold metrics: conservative strict > threshold, weighted ties excluded.
    ref = y==0 if name=='recall_at_fpr' else np.ones(len(y),dtype=bool)
    order=np.argsort(-s[ref],kind='stable'); ss=s[ref][order]; ww=w[ref][order]
    idx=np.searchsorted(np.cumsum(ww)/ww.sum(),param,side='right')
    t=ss[idx] if idx<len(ss) else -np.inf
    flags=s>t
    if name=='precision_at_block_rate': return float(np.sum(w[flags]*y[flags])/np.sum(w[flags])) if flags.any() else 0.0
    if name in ('recall_at_fpr','recall_at_block_rate'): return float(np.sum(w[flags & (y==1)])/np.sum(w[y==1]))
    return None


def run_for_submission(comp, sub_id, cfg, P, specs, errors):
    from .stress import Runner, _mask, _publish, check_columns
    run_dir=P['runs']/sub_id
    if not (run_dir/'predictions.csv').is_file():
        raise referee.Refused('no saved predictions for scored submission')
    idc,tgt=cfg['id_column'],cfg['target_column']; classes=referee.classes_of(P)
    full=config.read_labeled(P['holdout_full'],cfg,dtype={idc:str})
    # Do not run adaptive stress experiments on the private half or send its rows to model code.
    full=full.loc[full['_half']=='public'].reset_index(drop=True)
    feats=pd.read_csv(P['holdout_features'],dtype={idc:str}).set_index(idc).loc[full[idc]].reset_index()
    y=referee.truth(full[tgt],cfg,classes)
    if cfg['task_type']=='binary': full['_positive']=y
    saved=referee.values(config.read_saved_predictions(run_dir/'predictions.csv',cfg),full[idc],cfg,classes)
    if not len(y) or not referee.complete(saved): raise referee.Refused('no complete public predictions')
    results=[]
    with tempfile.TemporaryDirectory(prefix='stress-',dir=run_dir) as tmp:
        work=Path(tmp); runner=Runner(run_dir/'code',work,cfg,P)
        base_model=None; base_scores=None
        def base():
            nonlocal base_model,base_scores
            if base_model is None:
                model=runner.train(P['dev'],'base')
                scores=runner.predict(model,feats)
                base_model,base_scores=model,scores
            return base_model,base_scores
        for name,spec in specs.items():
            kind=spec['kind']; r={'name':name,'kind':kind,'why':str(spec['why'])}
            try:
                check_columns(spec,feats,cfg)
                if kind=='reweight':
                    cols=spec['match_test_on']
                    # Adapted test has the same feature schema as the scored input.
                    test=pd.read_csv(P['test'],low_memory=False) if 'test' in P else pd.read_csv(P['raw_test'],low_memory=False)
                    if not set(cols)<=set(test.columns): raise ValueError('reweight columns must exist in the test file')
                    key=lambda d: pd.Series(list(map(tuple,d[cols].fillna('<missing>').astype(str).to_numpy())),index=d.index)
                    target=key(test).value_counts(normalize=True); keys=key(full); observed=keys.value_counts(normalize=True)
                    w=(keys.map(target).fillna(0)/keys.map(observed)).to_numpy(float)
                    coverage=float(target[target.index.isin(observed.index)].sum())
                    before=measure(y,saved,cfg,classes); after=measure(y,saved,cfg,classes,w)
                    r['public']={'before':before,'after':after,'test_mix_covered':coverage,'largest_weight':float(w.max()),
                                 'effective_sample_size':float(w.sum()**2/(w@w)) if (w@w)>0 else 0.0,
                                 'interpretation':'Observed strata only; no inference for unsupported test strata.'}
                else:
                    sel=_mask(full,spec.get('where') or {})
                    idx=np.flatnonzero(sel)
                    if not len(idx):
                        r['public']={'before':measure(y[sel],saved[sel],cfg,classes),'after':None,'status':'empty slice'}
                        results.append(r); continue
                    if kind=='slice':
                        r['public']={'before':None,'after':measure(y[sel],saved[sel],cfg,classes)}
                    else:
                        model,original=base()
                        changed=original.copy()
                        if kind=='perturb':
                            alt=feats.copy(); patch=apply_set(feats.loc[sel],spec['set'],cfg)
                            for col in spec['set']: alt[col]=alt[col].where(~sel,patch[col].reindex(alt.index))
                            changed=runner.predict(model,alt)
                        elif kind=='train_exclude':
                            dev=config.read_labeled(P['dev'],cfg,dtype={idc:str}); dm=_mask(dev,spec['where'])
                            if set(config.target_values(dev.loc[~dm,tgt],cfg))!=set(config.target_values(dev[tgt],cfg)):
                                raise ValueError('exclusion removes an entire class; no comparable classifier')
                            if not dm.any(): raise ValueError('no training rows match the exclusion')
                            ex=work/f'exclude_{len(results)}.csv'; dev.loc[~dm].to_csv(ex,index=False)
                            changed=runner.predict(runner.train(ex,f'ex_{len(results)}'),feats)
                            r['training_rows_removed']=int(dm.sum())
                        elif kind=='attack':
                            if cfg['limits'].get('inputs')!='row_by_row': raise ValueError('search requires row_by_row inputs')
                            options=spec['options']; budget=spec.get('budget',2)
                            if type(budget) is not int or not 1<=budget<=MAX_STEPS: raise ValueError('budget must be 1..3')
                            if len(idx)*sum(map(len,options.values()))*budget>MAX_VARIANTS: raise ValueError('candidate limit exceeded; use a smaller slice/options')
                            if feats.iloc[idx].memory_usage(deep=True).sum()*sum(map(len,options.values()))>256*1024**2: raise ValueError('candidate memory estimate exceeds 256 MiB; choose a smaller slice/options')
                            cur=feats.iloc[idx].reset_index(drop=True); cur_s=original[idx].copy(); used=[set() for _ in idx]
                            for _ in range(budget):
                                frames=[]; owners=[]; cols=[]
                                for col,vs in options.items():
                                    for v in vs:
                                        ids=[i for i in range(len(cur)) if col not in used[i]]
                                        if not ids: continue
                                        q=apply_set(cur.iloc[ids],{col:v},cfg)
                                        frames.append(q); owners.extend(ids); cols.extend([col]*len(ids))
                                if not frames: break
                                cand=pd.concat(frames,ignore_index=True); owner=np.asarray(owners)
                                scores=runner.predict(model,cand); quality=true_quality(y[idx][owner],scores,cfg)
                                old=true_quality(y[idx],cur_s,cfg); best={}
                                for j,i in enumerate(owner):
                                    if quality[j]<old[i] and (i not in best or quality[j]<quality[best[i]]): best[i]=j
                                if not best: break
                                for i,j in best.items():
                                    cur.at[i,cols[j]]=cand.at[j,cols[j]]; cur_s[i]=scores[j]; used[i].add(cols[j])
                            # Confirm selected candidates in the original cohort; do not publish row-level choices.
                            alt=feats.copy()
                            for col in options: alt.loc[sel,col]=cur[col].to_numpy()
                            changed=runner.predict(model,alt)
                        before=measure(y[sel],original[sel],cfg,classes); after=measure(y[sel],changed[sel],cfg,classes)
                        r['public']={'before':before,'after':after,
                            'saved_baseline_primary':measure(y[sel],saved[sel],cfg,classes)['primary'],
                            'replay_max_difference':float(referee._changed(original[sel],saved[sel],cfg).max()),
                            'share_true_class_score_lower':float(np.mean(true_quality(y[sel],changed[sel],cfg)<true_quality(y[sel],original[sel],cfg))),
                            'interpretation':'Paired public-cohort replay; changed labels are assumed, not established. Review semantic validity.'}
                        if cfg['task_type']=='multiclass':
                            r['public']['prediction_flip_rate']=float(np.mean(metrics.hard(original[sel])!=metrics.hard(changed[sel])))
                        else:
                            if (y==0).any():
                                t=metrics.threshold_at_fpr(y,original,float(cfg['adversarial_auditor']['stress_fpr']))
                                for tag,score in [('before',original),('after',changed)]:
                                    for label,key in [(0,'fpr_at_baseline_threshold'),(1,'recall_at_baseline_threshold')]:
                                        m=sel & (y==label); r['public'][tag][key]=float(np.mean(score[m]>t)) if m.any() else None
            except Exception as e:
                r['error']=f'{type(e).__name__}: {e}'[:500]
            results.append(r)
    public={'submission':sub_id,'tests':results,'spec_errors':errors,'evaluation':'public_only','primary_metric':metrics.label(cfg['metric']['primary_name'],cfg['metric']['primary_param'])}
    (run_dir/'stress_public.json').write_text(json.dumps(public,indent=2,allow_nan=False))
    _publish(comp,P,public)
    return public
