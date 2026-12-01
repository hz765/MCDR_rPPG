"""区域编号对称化的开发实验。仅用旧55人，不读取前轮未见12人的信号。"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,re,json,itertools,time
import numpy as np,pandas as pd,joblib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from candidate_learning import model,fit_weights
from risk_agreement import decide
from evaluation import development_refs,csv
from age_audit import summarize
from peak_correction import read_rate
from features import save,sha
PERMS=list(itertools.permutations(range(3)))

def permutation_indices(names,perm):
    mapped=[]
    for n in names:
        s=re.sub(r'_r([012])_',lambda m:f'_r{perm[int(m[1])]}_',n)
        s=re.sub(r'^roi([012])_',lambda m:f'roi{perm[int(m[1])]}_',s)
        mapped.append(names.index(s))
    return np.array(mapped)

def averaged_prediction(m,x,indices):return np.mean([m.predict(x[:,p]) for p in indices],axis=0)

def harmonic_fallback(frame,powers):
    # 所有判断在读取标签之前完成；nativePOS功率按自身总量归一化不改变峰位。
    modes=np.array([[read_rate(p) for p in a[0]] for a in powers]);out=frame.hr.to_numpy().copy()
    for i,r in frame.iterrows():
        if not r.input_valid:continue
        near=frame[(frame.person==r.person)&(frame.state==r.state)&frame.input_valid&(np.abs(frame.start-r.start)<=40)].index
        near=near[near!=i];vals=[];origins=[]
        for j in near:
            for h in modes[j]:
                if np.isfinite(h):vals.append(h);origins.append(j)
        if not vals:continue
        a=np.median(vals);support=np.abs(np.array(vals)-a)<=6
        if support.mean()<.5 or len(set(np.array(origins)[support]))<2 or abs(r.hr-a)<=6:continue
        for alias in [r.hr/2,2*r.hr]:
            if 42<=alias<=180 and abs(alias-a)<=6 and np.sum(np.abs(modes[i]-alias)<=6)>=2:
                out[i]=alias;break
    return out

def main():
    out=ROOT/'runs/region_symmetry_v1';out.mkdir(exist_ok=False);(out/'models').mkdir();begin=time.perf_counter()
    prior=ROOT/'inputs/prior_runs';f=pd.read_csv(prior/'bank_v1/source.csv',dtype={'subject':str})
    c=pd.read_csv(prior/'learning_v1/candidate_oof_scores.csv').drop(columns=['predicted_benefit','predicted_error'])
    c=c.merge(development_refs(),on='uid',validate='many_to_one')
    x=np.load(prior/'candidates_v1/features.npz')['X'];names=json.loads((prior/'candidates_v1/feature_names.json').read_text(encoding='utf-8'))
    indices=[permutation_indices(names,p) for p in PERMS];gain=np.minimum(abs(c.original-c.reference),30)-np.minimum(abs(c.candidate-c.reference),30)
    targets={'benefit':gain,'error':np.minimum(abs(c.candidate-c.reference),30)}
    scores={name:c.drop(columns='reference').copy() for name in ['baseline_refit','baseline_TTA','permutation_TTA']}
    for s in scores.values():s['predicted_benefit']=np.nan;s['predicted_error']=np.nan
    for fold in range(5):
        train=(c.fold!=fold)&c.reference.notna();test=c.fold==fold
        assert set(c.loc[train,'person']).isdisjoint(set(c.loc[test,'person']))
        tx=x[train];vx=x[test];w=fit_weights(c.loc[train]);augx=np.concatenate([tx[:,p] for p in indices]);augw=np.tile(w/6,6)
        for label,y in targets.items():
            base=model();base.fit(tx,y[train],sample_weight=w)
            scores['baseline_refit'].loc[test,'predicted_'+label]=base.predict(vx)
            scores['baseline_TTA'].loc[test,'predicted_'+label]=averaged_prediction(base,vx,indices)
            aug=model().set_params(min_samples_leaf=180);aug.fit(augx,np.tile(y[train],6),sample_weight=augw)
            scores['permutation_TTA'].loc[test,'predicted_'+label]=averaged_prediction(aug,vx,indices)
            joblib.dump(aug,out/'models'/f'fold{fold}_{label}.joblib')
        print('Person-disjoint fold',fold,'completed',flush=True)
    old=pd.read_csv(prior/'learning_v1/candidate_oof_scores.csv')
    parity={k:float(np.max(abs(scores['baseline_refit']['predicted_'+k]-old['predicted_'+k]))) for k in targets}
    assert max(parity.values())<1e-8,parity
    pred=pd.DataFrame(dict(uid=f.uid,original=f.hr))
    for name,s in scores.items():
        csv(out/(name+'_candidate_scores.csv'),s)
        mapping={uid:decide(g,1.,0.) for uid,g in s.groupby('uid',sort=False)}
        pred[name]=pred.uid.map(mapping).fillna(f.hr)
    z=np.load(prior/'bank_v1/spectra.npz',allow_pickle=False);fallback=harmonic_fallback(f,z['power'])
    for name in list(scores):pred[name+'_harmonic']=np.where(np.abs(pred[name]-f.hr)<1e-7,fallback,pred[name])
    csv(out/'source_predictions.csv',pred)
    result,people,decisions=summarize(f,pred)
    csv(out/'summary.csv',result);csv(out/'person.csv',people);csv(out/'decisions.csv',decisions)
    save(out/'receipt.json',dict(old12_signals_read=False,wrinkle_labels_used=False,person_folds_disjoint=True,
        baseline_refit_parity=parity,code_sha256=sha(__file__),protocol_sha256=sha(ROOT/'protocol_region_symmetry.json'),
        elapsed_seconds=time.perf_counter()-begin,all_results_are_development=True))
    print(result.to_string(index=False),flush=True)
if __name__=='__main__':main()
