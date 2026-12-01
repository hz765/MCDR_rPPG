"""固定h与保留数的跨来源质量实验。训练只用训练组的参考标签。"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,hashlib,json,math,platform,sys,time,warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,MinMaxScaler,RobustScaler
from sklearn.feature_selection import SelectKBest,chi2
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import sklearn,xgboost,scipy,joblib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from features import LITERATURE_NAMES,COMMON_NAMES,sha,save
MODEL_NAMES=['native_center_xgb5','native_center_svm5','common_center_xgb5','relative_lr']
BASE_NAMES=['Q','Qd','h_only','Qprom','edge6','common_Q']
LEGACY_MINMAX=False

def csv(p,x):x.to_csv(p,index=False,encoding='utf-8-sig',float_format='%.17g')
def columns(name):
    if name=='relative_lr':return COMMON_NAMES
    prefix='g_' if name.startswith('common') else 'n_'
    return [prefix+x for x in LITERATURE_NAMES]

def make_model(name):
    if name=='relative_lr':
        return Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),
            ('model',LogisticRegression(C=1.,penalty='l2',solver='lbfgs',max_iter=5000,random_state=7411))])
    classifier=(SVC(C=10,gamma=.01,kernel='rbf',probability=False) if 'svm' in name else
        XGBClassifier(n_estimators=200,learning_rate=.01,max_depth=4,min_child_weight=3,
            gamma=.4,subsample=.5,colsample_bytree=.875,n_jobs=1,random_state=7411,
            tree_method='hist',objective='binary:logistic',eval_metric='logloss'))
    # chi2只在训练数据上要求非负，故用训练期MinMax供特征选择。
    # 原文分类器使用RobustScaler。对所选列再做RobustScaler，且不截断测试值。
    # --legacy-minmax仅复现本轮早期存在差异的基线，不能称其为原文一致版本。
    steps=[('impute',SimpleImputer(strategy='median')),('scale',MinMaxScaler(clip=LEGACY_MINMAX)),
        ('select',SelectKBest(chi2,k=5))]
    if not LEGACY_MINMAX:steps.append(('robust',RobustScaler()))
    return Pipeline(steps+[('model',classifier)])

def weights(frame):
    # 每来源等总权重，同一来源内每人等总权重；再缩放到均值1。
    counts=frame.groupby('person').uid.transform('size').to_numpy(float)
    persons=frame[['source','person']].drop_duplicates().groupby('source').size()
    source_n=frame.source.map(persons).to_numpy(float)
    w=1/(counts*source_n);return w*len(w)/w.sum()

def fit_predict(frame,train,test,name,out,fold):
    train=frame.loc[train & frame.error.notna() & frame.input_valid].copy()
    target=frame.loc[test].copy()
    assert set(train.person).isdisjoint(set(target.person))
    assert set(train.uid).isdisjoint(set(target.uid))
    cols=columns(name);assert not any(c in cols for c in ['hr','reference','error','source','cohort'])
    y=(train.error<=5).astype(int).to_numpy()
    model=make_model(name)
    if len(np.unique(y))<2:
        score=np.full(len(target),float(y.mean()));selected=[]
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=RuntimeWarning)
            model.fit(train[cols],y,model__sample_weight=weights(train))
        score=(model.decision_function(target[cols]) if 'svm' in name else model.predict_proba(target[cols])[:,1])
        selected=[cols[i] for i in model['select'].get_support(indices=True)] if name!='relative_lr' else cols
        if fold.startswith('cross_'):joblib.dump(model,out/'models'/f'{fold}_{name}.joblib')
    log=dict(fold=fold,model=name,train_sources=sorted(train.source.unique()),
        train_people=sorted(train.person.unique()),target_people=sorted(target.person.unique()),
        train_rows=len(train),target_rows=len(target),good_train=int(y.sum()),bad_train=int((y==0).sum()),
        selected_features=selected,train_uid_sha256=hashlib.sha256('\n'.join(sorted(train.uid)).encode()).hexdigest(),
        target_reference_used_for_fit=False)
    with (out/'fits.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(log,ensure_ascii=False)+'\n')
    return target.index.to_numpy(),score

def rank(frame,score,coverage=.8,valid_reference_only=False):
    use=frame[frame.reference.notna()&frame.input_valid] if valid_reference_only else frame
    selected=pd.Series(False,index=frame.index)
    for _,person in use.groupby('person',sort=True):
        k=math.floor(coverage*len(person)+.5)
        valid=person[person.input_valid]
        order=valid.assign(_score=score.loc[valid.index]).sort_values(['_score','state_order','start'],ascending=[False,True,True])
        selected.loc[order.head(k).index]=True
    return selected

def persons(frame,selected,method,regime,scope='all_planned',coverage=.8):
    use=frame[frame.reference.notna()&frame.input_valid] if scope=='reference_valid' else frame
    rows=[]
    for person,g in use.groupby('person',sort=True):
        chosen=g[selected.loc[g.index]];scored=chosen[chosen.reference.notna()]
        rows.append(dict(regime=regime,scope=scope,method=method,source=g.source.iloc[0],
            person=person,cohort=g.cohort.iloc[0],planned=len(g),available=int(g.input_valid.sum()),
            target=math.floor(coverage*len(g)+.5),selected=len(chosen),scored=len(scored),unknown=len(chosen)-len(scored),
            good=int((scored.error<=5).sum()),bad5=int((scored.error>5).sum()),bad20=int((scored.error>20).sum()),mae=scored.error.mean()))
    return pd.DataFrame(rows)

def summarize(person):
    records=[]
    for (regime,scope,method,source),group in person.groupby(['regime','scope','method','source'],sort=False):
        panels=[('all',group)]
        if source=='MCD':panels += [('older',group[group.cohort=='older']),('young',group[group.cohort=='young'])]
        for panel,g in panels:
            records.append(dict(regime=regime,scope=scope,method=method,source=source,panel=panel,
                people=len(g),scored_people=int(g.mae.notna().sum()),macro_mae=g.mae.mean(),
                **{c:int(g[c].sum()) for c in ['planned','available','target','selected','scored','unknown','good','bad5','bad20']},
                actual_coverage=g.selected.sum()/g.planned.sum()))
    return pd.DataFrame(records)

def baseline_scores(frame):
    d=np.maximum(0,np.minimum(frame.hr-42,180-frame.hr))/69
    return pd.DataFrame(dict(Q=frame.sqi,Qd=frame.sqi*d,h_only=frame.hr,
        Qprom=frame.sqi*frame.prominence_fraction,edge6=frame.sqi*frame.hr.between(48,174),
        common_Q=np.exp(frame.c_logq)),index=frame.index)

def evaluate(frame,scores,out):
    p=[];dec=[];swaps=[];pair=[];curve=[];strata=[]
    for regime,table in scores.items():
        selections={}
        for method in table:
            score=table[method]
            selected=rank(frame,score);selections[method]=selected
            p.append(persons(frame,selected,method,regime))
            valid=rank(frame,score,valid_reference_only=True)
            p.append(persons(frame,valid,method,regime,scope='reference_valid'))
            keep=frame[['uid','source','person','cohort','state','start','hr','reference','error','input_valid']].copy()
            dec.append(keep.assign(regime=regime,method=method,score=score,selected=selected))
            for coverage in [.5,.65,.8,.9,1.]:
                pp=persons(frame,rank(frame,score,coverage),method,regime,coverage=coverage)
                totals=summarize(pp);totals['requested_coverage']=coverage;curve.append(totals)
            group=frame[selected & frame.reference.notna()].copy()
            group['reference_band']=pd.cut(group.reference,[0,60,100,300],labels=['below60','60to100','above100'])
            for (source,band),g in group.groupby(['source','reference_band'],observed=True):
                strata.append(dict(regime=regime,method=method,source=source,reference_band=str(band),
                    selected_valid=len(g),people=g.person.nunique(),bad5=int((g.error>5).sum()),window_mae=g.error.mean()))
        for comparator in ['Q','Qd','native_center_xgb5']:
            if comparator not in selections:continue
            for method in table:
                if method==comparator:continue
                added=selections[method]&~selections[comparator];removed=selections[comparator]&~selections[method]
                for source in frame.source.unique():
                    source_mask=frame.source==source
                    a=frame[added&source_mask];r=frame[removed&source_mask]
                    diff=int((a.error>5).sum()-(r.error>5).sum())
                    swaps.append(dict(regime=regime,source=source,method=method,comparator=comparator,
                        added=len(a),removed=len(r),bad5_added=int((a.error>5).sum()),bad5_removed=int((r.error>5).sum()),
                        unknown_added=int(a.reference.isna().sum()),unknown_removed=int(r.reference.isna().sum()),
                        known_bad5_delta=diff,worst_bad5_delta=diff+int(a.reference.isna().sum()),
                        best_bad5_delta=diff-int(r.reference.isna().sum())))
    person=pd.concat(p,ignore_index=True);summary=summarize(person)
    for (regime,scope,source),g in person.groupby(['regime','scope','source'],sort=False):
        for comparator in ['Q','Qd','native_center_xgb5']:
            for method in g.method.unique():
                if method==comparator or comparator not in set(g.method):continue
                for metric in ['mae','bad5','bad20']:
                    wide=g.pivot(index='person',columns='method',values=metric)
                    delta=(wide[method]-wide[comparator]).dropna().to_numpy()
                    if len(delta)<3:continue
                    index=np.random.default_rng(7411).integers(len(delta),size=(10000,len(delta)))
                    lo,hi=np.quantile(delta[index].mean(axis=1),[.025,.975])
                    pair.append(dict(regime=regime,scope=scope,source=source,method=method,comparator=comparator,
                        metric=metric,people=len(delta),delta=delta.mean(),low95=lo,high95=hi,
                        improved=int((delta<-1e-10).sum()),worsened=int((delta>1e-10).sum()),ties=int((np.abs(delta)<=1e-10).sum())))
    csv(out/'summary.csv',summary);csv(out/'person.csv',person);csv(out/'decisions.csv',pd.concat(dec,ignore_index=True))
    csv(out/'swaps.csv',pd.DataFrame(swaps));csv(out/'paired.csv',pd.DataFrame(pair));csv(out/'risk_coverage.csv',pd.concat(curve,ignore_index=True))
    csv(out/'reference_strata.csv',pd.DataFrame(strata))
    return summary

def main():
    global LEGACY_MINMAX
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',default='runs/model_v2_scaler_corrected')
    parser.add_argument('--legacy-minmax',action='store_true',help='仅复现已保留的早期适配版本')
    args=parser.parse_args();out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False);(out/'models').mkdir()
    LEGACY_MINMAX=args.legacy_minmax
    begin=time.perf_counter()
    env={name:dict(version=mod.__version__,location=mod.__file__) for name,mod in [('numpy',np),('pandas',pd),('scipy',scipy),('sklearn',sklearn),('xgboost',xgboost)]}
    assert sys.prefix!=sys.base_prefix and sys.flags.isolated
    assert all(Path(x['location']).resolve().is_relative_to(Path(sys.prefix).resolve()) for x in env.values())
    protocol=dict(parent_sha256=sha(ROOT/'protocol_v1.json'),conditional_sha256=sha(ROOT/'protocol_v2_conditional_prior.json'),
        model_code_sha256=sha(__file__),features_sha256=sha(ROOT/'runs/source_features_v1/features.csv'),
        python=platform.python_version(),executable=sys.executable,environment=env,
        outcome_scope='New fits on previously inspected development sources, not a pristine external test',
        classifier_scaler='legacy MinMax clipped' if LEGACY_MINMAX else 'RobustScaler after training-only nonnegative chi2 preprocessing; no test clipping',
        protected_data_read=False)
    save(out/'protocol.json',protocol)
    frame=pd.read_csv(ROOT/'runs/source_features_v1/features.csv',dtype={'subject':str})
    reference=pd.read_csv(ROOT/'inputs/reference.csv')
    frame=frame.merge(reference,on='uid',validate='one_to_one')
    frame['error']=(frame.hr-frame.reference).abs()
    assert len(frame)==622 and frame.person.nunique()==48
    base=baseline_scores(frame)
    parity=[]
    expected={'rPPG10':{'Q':(334,299,35,127,12.687875240033),'Qd':(334,297,37,100,9.718581325782)},
              'MCD':{'Q':(170,152,18,16,4.22292911341),'Qd':(170,154,16,16,4.46562859782)}}
    for method in ['Q','Qd']:
        summary=summarize(persons(frame,rank(frame,base[method]),method,'parity'))
        for source in expected:
            row=summary[(summary.source==source)&(summary.panel=='all')].iloc[0]
            want=expected[source][method]
            assert tuple(int(row[c]) for c in ['selected','scored','unknown','bad5'])==want[:4]
            assert abs(row.macro_mae-want[4])<1e-8
            parity.append(dict(source=source,method=method,passed=True))
    save(out/'baseline_parity.json',parity)
    print('Historical Q/Qd parity PASS on both sources.',flush=True)
    scores={'cross_source':base.copy(),'pooled_lopo':base.copy()}
    for name in MODEL_NAMES:
        cross=pd.Series(np.nan,index=frame.index);lopo=pd.Series(np.nan,index=frame.index)
        for target_source in ['rPPG10','MCD']:
            index,pred=fit_predict(frame,frame.source!=target_source,frame.source==target_source,name,out,'cross_'+target_source)
            cross.loc[index]=pred
        for n,person in enumerate(sorted(frame.person.unique())):
            index,pred=fit_predict(frame,frame.person!=person,frame.person==person,name,out,'lopo_'+person)
            lopo.loc[index]=pred
            if n%12==0:print(name,'LOPO',n,'/48',flush=True)
        assert cross.notna().all() and lopo.notna().all()
        scores['cross_source'][name]=cross;scores['pooled_lopo'][name]=lopo
    for regime,table in scores.items():
        p=table.relative_lr;distance=np.maximum(0,np.minimum(frame.hr-42,180-frame.hr))/69
        table['Q_times_lr']=frame.sqi*p
        table['conditional_edge_lr']=frame.sqi*(p+(1-p)*distance)
        table['conditional_noQ']=p+(1-p)*distance
        csv(out/f'{regime}_scores_before_evaluation.csv',pd.concat([frame[['uid']],table],axis=1))
    summary=evaluate(frame,scores,out)
    main_summary=summary[(summary.scope=='all_planned')&(summary.panel=='all')]
    print(main_summary[['regime','source','method','selected','scored','unknown','bad5','macro_mae']].to_string(index=False),flush=True)
    save(out/'receipt.json',dict(baseline_parity=True,protected_data_read=False,
        target_reference_used_for_fit=False,elapsed_seconds=time.perf_counter()-begin,
        results_sha256={n:sha(out/n) for n in ['summary.csv','person.csv','decisions.csv','swaps.csv','paired.csv']},
        method_selection_is_development=True))
    print('Model round complete.',flush=True)

if __name__=='__main__':main()
