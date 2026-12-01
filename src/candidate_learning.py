"""按人隔离的候选收益学习。所有交叉验证只属于开发，另保留未见12人。"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
import joblib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from features import sha,save
from evaluation import csv,evaluate,development_refs

def model():return HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=30,
    l2_regularization=10,learning_rate=.05,random_state=8113,early_stopping=False)

def fit_weights(cases):
    counts=cases.groupby('uid').uid.transform('size')
    windows=cases[['uid','person']].drop_duplicates().groupby('person').size()
    persons=cases[['source','person']].drop_duplicates().groupby('source').size()
    w=1/(counts*cases.person.map(windows)*cases.source.map(persons))
    return (w/w.mean()).to_numpy()

def main():
    out=ROOT/'runs/learning_v1';out.mkdir(exist_ok=False);(out/'models').mkdir()
    f=pd.read_csv(ROOT/'runs/bank_v1/source.csv',dtype={'subject':str});c=pd.read_csv(ROOT/'runs/candidates_v1/candidates.csv')
    x=np.load(ROOT/'runs/candidates_v1/features.npz')['X']
    c=c.merge(f[['uid','source','person']],on='uid',validate='many_to_one').merge(development_refs(),on='uid',validate='many_to_one')
    assert len(c)==len(x)
    olderr=(c.original-c.reference).abs();newerr=(c.candidate-c.reference).abs()
    gain=np.minimum(olderr,30)-np.minimum(newerr,30)
    persons=f[['person','source']].drop_duplicates().sort_values('person').reset_index(drop=True);folds={}
    split=StratifiedKFold(5,shuffle=True,random_state=8113)
    for fold,(_,ids) in enumerate(split.split(persons,persons.source)):
        for p in persons.iloc[ids].person:folds[p]=fold
    c['fold']=c.person.map(folds);scores=np.full(len(c),np.nan);error_scores=np.full(len(c),np.nan);logs=[]
    for fold in range(5):
        train=(c.fold!=fold)&c.reference.notna();test=c.fold==fold
        assert set(c.loc[train,'person']).isdisjoint(set(c.loc[test,'person']))
        w=fit_weights(c.loc[train]);m=model();m.fit(x[train],gain[train],sample_weight=w);scores[test]=m.predict(x[test])
        error_model=model();error_model.fit(x[train],np.minimum(newerr[train],30),sample_weight=w);error_scores[test]=error_model.predict(x[test])
        joblib.dump(m,out/'models'/f'fold{fold}_benefit.joblib')
        logs.append(dict(fold=fold,train_people=sorted(c.loc[train,'person'].unique()),test_people=sorted(c.loc[test,'person'].unique()),
            train_rows=int(train.sum()),test_rows=int(test.sum()),target_labels_used_for_fit=False))
        print('Fold',fold,'complete',flush=True)
    c['predicted_benefit']=scores;c['predicted_error']=error_scores
    csv(out/'candidate_oof_scores.csv',c.drop(columns='reference'))
    pred=pd.DataFrame(dict(uid=f.uid,original=f.hr));lookup=f.set_index('uid')
    for threshold in [0,3,6,10]:
        mapping={}
        for uid,g in c.groupby('uid',sort=False):
            alternative=g[np.abs(g.candidate-g.original)>3];best=alternative.sort_values(['predicted_benefit','candidate'],ascending=[False,True]).iloc[0]
            mapping[uid]=best.candidate if best.predicted_benefit>=threshold else lookup.loc[uid,'hr']
        pred[f'benefit_gate{threshold}']=pred.uid.map(mapping).fillna(f.hr)
    mapping={uid:g.sort_values(['predicted_error','candidate']).iloc[0].candidate for uid,g in c.groupby('uid',sort=False)}
    pred['candidate_error_regression']=pred.uid.map(mapping).fillna(f.hr)
    old=pd.read_csv(ROOT/'runs/path_v1/source_predictions.csv')[['uid','REHAC','GREEN_direct','LGI_direct','moving_median']]
    pred=pred.merge(old,on='uid',validate='one_to_one');csv(out/'source_predictions.csv',pred)
    save(out/'fit_log.json',logs);save(out/'source_receipt.json',dict(new_test_signals_read=False,
        code_sha256=sha(__file__),predictions_sha256=sha(out/'source_predictions.csv'),
        group_folds=5,reference_labels_used_for_training_persons_only=True,all_data_is_development=True))
    result=evaluate(f,pred,out);print(result.to_string(index=False),flush=True)
    # 全开发模型仅为之后冻结候选准备，不读取测试信号。
    train=c.reference.notna();m=model();m.fit(x[train],gain[train],sample_weight=fit_weights(c.loc[train]));joblib.dump(m,out/'models/full_development_benefit.joblib')
if __name__=='__main__':main()
