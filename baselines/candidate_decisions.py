"""同一批候选、同一套按人隔离分数上的判决消融。"""
import numpy as np,pandas as pd
from risk_agreement import decide

def predict(frame,scores):
    out=pd.DataFrame(dict(uid=frame.uid));lookup=frame.set_index('uid').hr
    maps={name:{} for name in ['error_only','CRD_previous','benefit_gate0','benefit_gate3','benefit_gate6','benefit_gate10']}
    for uid,g in scores.groupby('uid',sort=False):
        maps['error_only'][uid]=float(g.sort_values(['predicted_error','candidate']).iloc[0].candidate)
        maps['CRD_previous'][uid]=decide(g,1.,0.)
        alt=g[abs(g.candidate-g.original)>3]
        best=alt.sort_values(['predicted_benefit','candidate'],ascending=[False,True]).iloc[0]
        for threshold in [0,3,6,10]:maps['benefit_gate'+str(threshold)][uid]=float(best.candidate if best.predicted_benefit>=threshold else lookup.loc[uid])
    for name,mapping in maps.items():out[name]=out.uid.map(mapping).fillna(frame.hr)
    catalog=[dict(method='error_only',family='candidate_decision_ablation',implementation='baselines/candidate_decisions.py::predict',description='仅选择预测绝对误差最小的候选，不检查相对收益'),
        dict(method='CRD_previous',family='previous_project_method',implementation='src/risk_agreement.py::decide',description='上版CRD：收益至少1 bpm且候选预测误差小于原值')]
    for threshold in [0,3,6,10]:catalog.append(dict(method='benefit_gate'+str(threshold),family='candidate_decision_ablation',implementation='baselines/candidate_decisions.py::predict',description=f'只按预测收益最大选择，收益门槛{threshold} bpm，不检查绝对风险'))
    return out,catalog
