"""年龄分层重审已公开的按人隔离预测，不把它说成新的独立老年验证。"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from evaluation import select_qd,csv,development_refs

def summarize(frame,pred):
    f=frame.merge(development_refs(),on='uid',validate='one_to_one');f['selected']=select_qd(f)
    ages=pd.read_csv(ROOT/'inputs/age_only.csv',dtype={'subject':str})
    f=f.merge(ages,on='subject',how='left',validate='many_to_one')
    f=f.merge(pred,on='uid',validate='one_to_one');people=[]
    for method in [c for c in pred if c!='uid']:
        for person,g in f[f.selected].groupby('person'):
            q=g[g.reference.notna()];error=(q[method]-q.reference).abs()
            people.append(dict(person=person,subject=g.subject.iloc[0],source=g.source.iloc[0],age=g.age.iloc[0],
                method=method,selected=len(g),scored=len(q),unknown=len(g)-len(q),mae=error.mean(),bad5=int((error>5).sum())))
    people=pd.DataFrame(people);records=[]
    for label,mask in [('MCD_age60plus',(people.source!='rPPG10')&(people.age>=60)),
                       ('MCD_under60',(people.source!='rPPG10')&(people.age<60)),
                       ('MCD_age65plus',(people.source!='rPPG10')&(people.age>=65)),('rPPG10_young',people.source=='rPPG10')]:
        for method,g in people[mask].groupby('method',sort=False):
            old=people[mask&(people.method=='original')].set_index('person').mae
            d=(g.set_index('person').mae-old).dropna().to_numpy();b=np.random.default_rng(8113).integers(0,len(d),(10000,len(d)))
            lo,hi=np.quantile(d[b].mean(1),[.025,.975])
            records.append(dict(group=label,method=method,people=len(g),scored_people=len(d),selected=g.selected.sum(),scored=g.scored.sum(),unknown=g.unknown.sum(),
                macro_mae=g.mae.mean(),bad5=g.bad5.sum(),improved_gt001=int((d<-.01).sum()),worsened_gt001=int((d>.01).sum()),
                unchanged=int((abs(d)<=.01).sum()),delta=d.mean(),low95=lo,high95=hi,
                drop_best2_delta=np.sort(d)[2:].mean() if len(d)>2 else np.nan))
    return pd.DataFrame(records),people,f

def main():
    f=pd.read_csv(ROOT/'inputs/prior_runs/bank_v1/source.csv',dtype={'subject':str})
    p=pd.read_csv(ROOT/'inputs/prior_runs/agreement_v1/source_predictions.csv')[['uid','original','agree_gain1_risk0']].rename(columns={'agree_gain1_risk0':'CRD_previous_OOF'})
    result,persons,decisions=summarize(f,p)
    csv(ROOT/'outputs/现有方法年龄分层.csv',result);csv(ROOT/'outputs/现有方法年龄分层逐人.csv',persons);csv(ROOT/'outputs/年龄分层逐窗.csv',decisions)
    print(result.to_string(index=False),flush=True)
if __name__=='__main__':main()
