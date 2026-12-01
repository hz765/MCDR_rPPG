"""候选替换需同时满足相对收益与绝对风险下降；不使用当前人的真值作决策。"""
from pathlib import Path
import sys
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from features import save,sha
from evaluation import evaluate,csv

def decide(g,threshold=1.,margin=0.):
    original=g.iloc[np.argmin(np.abs(g.candidate-g.original))]
    qualified=g[(np.abs(g.candidate-g.original)>3)&(g.predicted_benefit>=threshold)&
                (g.predicted_error<original.predicted_error-margin)]
    if not len(qualified):return float(original.original)
    return float(qualified.sort_values(['predicted_error','candidate']).iloc[0].candidate)

def main():
    out=ROOT/'runs/agreement_v1';out.mkdir(exist_ok=False)
    f=pd.read_csv(ROOT/'runs/bank_v1/source.csv',dtype={'subject':str});s=pd.read_csv(ROOT/'runs/learning_v1/candidate_oof_scores.csv')
    pred=pd.read_csv(ROOT/'runs/learning_v1/source_predictions.csv')
    for threshold in [0,1,3,6]:
        for margin in [0,3]:
            mapping={uid:decide(g,threshold,margin) for uid,g in s.groupby('uid',sort=False)}
            pred[f'agree_gain{threshold}_risk{margin}']=pred.uid.map(mapping).fillna(f.hr)
    csv(out/'source_predictions.csv',pred)
    save(out/'source_receipt.json',dict(new_test_signals_read=False,code_sha256=sha(__file__),
        predicted_before_current_evaluation=True,OOF_person_labels_excluded_from_fit=True))
    result=evaluate(f,pred,out);print(result[result.method.str.startswith('agree')].to_string(index=False),flush=True)
if __name__=='__main__':main()
