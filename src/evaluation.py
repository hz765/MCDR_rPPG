"""固定原Qd窗口的计分工具；源预测先落盘，之后调用本模块合并开发参照。"""
from pathlib import Path
import math
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def csv(path,frame):frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.17g')

def select_qd(f,coverage=.8):
    score=f.sqi*np.maximum(0,np.minimum(f.hr-42,180-f.hr))/69
    selected=pd.Series(False,index=f.index)
    for _,g in f.groupby('person'):
        k=math.floor(coverage*len(g)+.5)
        order=g[g.input_valid].assign(score=score.loc[g.index]).sort_values(['score','state_order','start'],ascending=[False,True,True])
        selected.loc[order.head(k).index]=True
    return selected

def development_refs():
    return pd.concat([pd.read_csv(ROOT/'inputs/base/reference.csv'),pd.read_csv(ROOT/'inputs/former_holdout7/reference.csv')],ignore_index=True)

def evaluate(source,pred,out,refs=None):
    f=source.merge(development_refs() if refs is None else refs,on='uid',validate='one_to_one');f['selected']=select_qd(f)
    p=f[['uid','source','person','state','start','hr','reference','selected','input_valid']].merge(pred,on='uid',validate='one_to_one')
    rows=[];events=[]
    methods=[c for c in pred if c!='uid']
    for method in methods:
        assert np.isfinite(p.loc[p.input_valid,method]).all(),method
        for (s,person),g in p[p.selected].groupby(['source','person']):
            mask=g.reference.notna();a=(g.loc[mask,method]-g.loc[mask,'reference']).abs()
            rows.append(dict(source=s,person=person,method=method,selected=len(g),scored=len(a),unknown=len(g)-len(a),
                mae=a.mean(),bad5=int((a>5).sum()),bad20=int((a>20).sum())))
        q=p[p.selected&p.reference.notna()&(np.abs(p[method]-p.hr)>1e-7)].copy()
        q['method']=method;q['original_error']=(q.hr-q.reference).abs();q['corrected']=q[method];q['error']=(q.corrected-q.reference).abs()
        events.append(q[['uid','source','person','method','hr','corrected','reference','original_error','error']])
    people=pd.DataFrame(rows);summary=[]
    for (s,m),g in people.groupby(['source','method'],sort=False):
        o=people[(people.source==s)&(people.method=='original')].set_index('person');delta=g.set_index('person').mae-o.mae;d=delta.dropna().to_numpy()
        boot=np.random.default_rng(8113).integers(0,len(d),size=(10000,len(d)))
        low,high=np.quantile(d[boot].mean(axis=1),[.025,.975])
        summary.append(dict(source=s,method=m,macro_mae=g.mae.mean(),bad5=g.bad5.sum(),bad20=g.bad20.sum(),
            selected=g.selected.sum(),scored=g.scored.sum(),unknown=g.unknown.sum(),improved=int((d<-.01).sum()),
            worsened=int((d>.01).sum()),unchanged=int((np.abs(d)<=.01).sum()),delta=d.mean(),low95=low,high95=high,
            drop_best_delta=np.mean(np.delete(d,np.argmin(d))) if len(d)>1 else np.nan))
    summary=pd.DataFrame(summary)
    csv(out/'summary.csv',summary);csv(out/'person.csv',people);csv(out/'events.csv',pd.concat(events,ignore_index=True));csv(out/'decisions.csv',p)
    return summary
