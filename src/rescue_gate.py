"""保留旧方法的替换，只在旧方法未改值时用最差排列证据补救。"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd,joblib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from region_symmetry import PERMS,permutation_indices,harmonic_fallback
from age_audit import summarize
from evaluation import csv
from features import save,sha

def main():
    out=ROOT/'runs/rescue_v1';out.mkdir(exist_ok=False)
    prior=ROOT/'inputs/prior_runs';f=pd.read_csv(prior/'bank_v1/source.csv',dtype={'subject':str})
    c=pd.read_csv(prior/'learning_v1/candidate_oof_scores.csv');x=np.load(prior/'candidates_v1/features.npz')['X']
    names=json.loads((prior/'candidates_v1/feature_names.json').read_text(encoding='utf-8'));indices=[permutation_indices(names,p) for p in PERMS]
    b=np.empty((len(PERMS),len(c)));r=b.copy()
    for fold in range(5):
        use=c.fold==fold
        bm=joblib.load(ROOT/'runs/region_symmetry_v1/models'/f'fold{fold}_benefit.joblib')
        rm=joblib.load(ROOT/'runs/region_symmetry_v1/models'/f'fold{fold}_error.joblib')
        for j,p in enumerate(indices):b[j,use]=bm.predict(x[use][:,p]);r[j,use]=rm.predict(x[use][:,p])
    pred=pd.read_csv(ROOT/'runs/region_symmetry_v1/source_predictions.csv');gate=[];strict=pred.baseline_refit.to_numpy().copy();permissive=strict.copy()
    for uid,g in c.groupby('uid',sort=False):
        i=f.index[f.uid==uid][0];old=pred.loc[i,'baseline_refit'];proposal=pred.loc[i,'permutation_TTA']
        if abs(old-f.loc[i,'hr'])>1e-7 or abs(proposal-old)<=3:continue
        target=g.index[np.argmin(abs(g.candidate-proposal))];origin=g.index[np.argmin(abs(g.candidate-g.original))]
        minimum_gain=float(b[:,target].min());max_delta=float((r[:,target]-r[:,origin]).max());allowed=minimum_gain>=1 and max_delta<0
        permissive[i]=proposal
        if allowed:strict[i]=proposal
        gate.append(dict(uid=uid,original=old,proposal=proposal,minimum_gain=minimum_gain,max_risk_delta=max_delta,allowed=allowed))
    p=np.load(prior/'bank_v1/spectra.npz')['power'];harmonic=harmonic_fallback(f,p)
    pred['permissive_rescue']=permissive;pred['unanimous_rescue']=strict
    pred['unanimous_rescue_harmonic']=np.where(abs(strict-f.hr)<1e-7,harmonic,strict)
    csv(out/'source_predictions.csv',pred);csv(out/'gates.csv',pd.DataFrame(gate))
    summary,people,decisions=summarize(f,pred)
    csv(out/'summary.csv',summary);csv(out/'person.csv',people);csv(out/'decisions.csv',decisions)
    save(out/'receipt.json',dict(old12_signals_read=False,age_or_wrinkle_label_used_in_decision=False,
        code_sha256=sha(__file__),all_results_are_development=True))
    print(summary[summary.method.isin(['original','baseline_refit','permissive_rescue','unanimous_rescue','unanimous_rescue_harmonic'])].to_string(index=False),flush=True)
if __name__=='__main__':main()
