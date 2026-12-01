"""固定POS输入与已保留窗口，单独验证原脉率读数的纠正，不靠换窗减少误差。"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
from itertools import combinations
import sys,time
import numpy as np,pandas as pd
from scipy.ndimage import convolve1d
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from features import BPM,gls_regions,pool,mode,sha,save
from competitive_features import mass,at
from experiment import baseline_scores,rank,persons,summarize,csv

def read_rate(power):
    if not np.isfinite(power).all() or power.max()<1e-24:return np.nan
    j=mode(power);h=float(BPM[j])
    if 0<j<len(power)-1:
        a,b,c=np.log(np.maximum(power[j-1:j+2],1e-30));den=a-2*b+c
        if den<-1e-12:h+=float(np.clip(.5*(a-c)/den,-.5,.5)*.3)
    return h

def choose_cluster(rates,h,p1,p2,require_half):
    finite=rates[np.isfinite(rates)];own=int(np.sum(np.abs(finite-h)<=6))
    if own>=2:return h,dict(reason='original_has_regional_support',own=own)
    b1=at(p1,h);b2=at(p2,h);candidates=[]
    for size in range(2,len(finite)+1):
        for subset in combinations(finite,size):
            spread=max(subset)-min(subset)
            if spread>6:continue
            target=float(np.median(subset))
            if abs(target-h)<=6:continue
            t1=at(p1,target);t2=at(p2,target)
            dominance=t1>=b1-1e-12 and t2>=b2-1e-12 and (t1>b1+1e-12 or t2>b2+1e-12)
            if require_half and not dominance:continue
            strength=min(t1/max(b1,1e-8),t2/max(b2,1e-8))
            candidates.append((strength,size,-spread,-abs(target-h),-target,target,t1,t2))
    if not candidates:return h,dict(reason='no_qualified_alternative',own=own)
    winner=max(candidates)
    return winner[5],dict(reason='region_half_dominance' if require_half else 'region_only',own=own,
        ratio=winner[0],support=winner[1],spread=-winner[2],half1_original=b1,half2_original=b2,
        half1_alternative=winner[6],half2_alternative=winner[7])

def point_tables(frame,predictions,out):
    summary=[];people=[];decisions=[];paired=[];curves=[]
    base=baseline_scores(frame)
    for scope in ['all_planned','reference_valid']:
        for selector in ['Q','Qd']:
            for method in predictions:
                hnew=predictions[method]
                scored=frame.copy();scored['hr']=hnew;scored['error']=(hnew-frame.reference).abs()
                selection=rank(frame,base[selector],valid_reference_only=scope=='reference_valid')
                pp=persons(scored,selection,method,selector,scope=scope);people.append(pp)
                subset=frame[['uid','source','person','cohort','state','start','reference','input_valid','hr']].copy()
                subset['original_hr']=subset.pop('hr');subset['corrected_hr']=hnew;subset['error']=scored.error
                subset['original_error']=(frame.hr-frame.reference).abs();subset['selected']=selection
                subset['scope']=scope;subset['selector']=selector;subset['method']=method;decisions.append(subset)
                if scope=='all_planned':
                    for coverage in [.5,.65,.8,.9,1.]:
                        sel=rank(frame,base[selector],coverage)
                        curve=summarize(persons(scored,sel,method,selector,coverage=coverage));curve['requested_coverage']=coverage;curves.append(curve)
    person=pd.concat(people,ignore_index=True);result=summarize(person)
    for (scope,selector,source),g in person.groupby(['scope','regime','source']):
        for metric in ['mae','bad5','bad20']:
            w=g.pivot(index='person',columns='method',values=metric)
            for method in predictions:
                if method=='original':continue
                delta=(w[method]-w.original).dropna().to_numpy()
                if len(delta)<3:continue
                indices=np.random.default_rng(7411).integers(len(delta),size=(10000,len(delta)))
                low,high=np.quantile(delta[indices].mean(axis=1),[.025,.975])
                paired.append(dict(scope=scope,selector=selector,source=source,method=method,metric=metric,
                    delta=float(delta.mean()),low95=float(low),high95=float(high),people=len(delta),
                    improved=int((delta<-1e-9).sum()),worsened=int((delta>1e-9).sum()),ties=int((np.abs(delta)<=1e-9).sum())))
    decision=pd.concat(decisions,ignore_index=True)
    # 每一组的窗口集合完全相同，故未知参照的差别被彻底排除。
    assert (decision.groupby(['scope','selector','uid']).selected.nunique()==1).all()
    for metric in ['selected','scored','unknown']:
        assert (person.groupby(['scope','regime','person'])[metric].nunique()==1).all()
    csv(out/'summary.csv',result);csv(out/'person.csv',person);csv(out/'decisions.csv',decision)
    csv(out/'paired.csv',pd.DataFrame(paired));csv(out/'coverage.csv',pd.concat(curves,ignore_index=True))
    return result

def main():
    out=ROOT/'runs/point_v1';out.mkdir(parents=True,exist_ok=False);begin=time.perf_counter()
    frame=pd.read_csv(ROOT/'runs/source_v1/features.csv',dtype={'subject':str})
    retrospective=pd.read_csv(ROOT/'inputs/context.csv').set_index('uid')
    # 从波形新算过去邻窗信息只需原区域主峰；此处同状态前2窗聚合，不读取参考。
    raw_roi={}
    with np.load(ROOT/'inputs/base/waveforms_and_spectra.npz',allow_pickle=False) as z:
        for r in frame.itertuples(index=False):raw_roi[r.uid]=[read_rate(x) for x in z[f'case_{r.case:04d}_native_regions']]
    causal={}
    for _,g in frame.groupby(['person','state'],sort=True):
        g=g.sort_values('start');ids=g.uid.tolist()
        for pos,uid in enumerate(ids):
            neighbors=ids[max(0,pos-2):pos];values=[];origins=[]
            for j in neighbors:
                for h in raw_roi[j]:
                    if np.isfinite(h):values.append(h);origins.append(j)
            if values:
                a=float(np.median(values));near=np.abs(np.array(values)-a)<=6
                causal[uid]=(a,float(near.mean()),len(set(np.array(origins)[near])))
    rows=[];events=[];kernel=np.r_[np.arange(1,12),np.arange(10,0,-1)].astype(float);kernel/=kernel.sum()
    with np.load(ROOT/'inputs/base/waveforms_and_spectra.npz',allow_pickle=False) as z,np.load(ROOT/'runs/source_v1/common_regions.npz',allow_pickle=False) as zp:
        for r in frame.itertuples(index=False):
            record=dict(uid=r.uid,original=r.hr)
            if r.input_valid:
                key=f'case_{r.case:04d}';t=z[key+'_time'];wave=z[key+'_wave'];regions=zp['power'][r.case]
                p1=mass(pool(gls_regions(t[t<10],wave[:,t<10])),6);p2=mass(pool(gls_regions(t[t>=10],wave[:,t>=10])),6)
                rates=np.array([read_rate(x) for x in regions]);full=pool(regions)
                record['GLS_only']=read_rate(full)
                smooth=convolve1d(regions,kernel,axis=1,mode='constant',cval=0.)
                record['smoothed_fusion']=read_rate(pool(smooth))
                record['regional_median']=float(np.nanmedian(rates))
                for method,require_half in [('consensus_half_correction',True),('region_only_correction',False)]:
                    h,why=choose_cluster(rates,r.hr,p1,p2,require_half);record[method]=h
                    if abs(h-r.hr)>1e-7:events.append(dict(uid=r.uid,method=method,original_hr=r.hr,corrected_hr=h,**why))
                persistent=np.minimum(p1,p2);allowed=np.abs(BPM-r.hr)>12
                j=int(np.argmax(np.where(allowed,persistent,-np.inf)));candidate=float(BPM[j])
                d1=at(p1,candidate);d2=at(p2,candidate)
                record['persistent_only_correction']=candidate if d1>at(p1,r.hr) and d2>at(p2,r.hr) else r.hr
                old=retrospective.loc[r.uid];anchor=old.anchor
                reliable=old.current_support<2 and old.anchor_fraction>=.5 and old.anchor_windows>=2 and abs(r.hr-anchor)>6
                record['retrospective_neighbor_correction']=anchor if reliable else r.hr
                a,frac,count=causal.get(r.uid,(np.nan,0.,0))
                own=np.sum(np.abs(np.array(raw_roi[r.uid])-r.hr)<=6)
                record['past_neighbor_correction']=a if own<2 and frac>=.5 and count>=2 and abs(r.hr-a)>6 else r.hr
            else:
                for name in ['GLS_only','smoothed_fusion','regional_median','consensus_half_correction','region_only_correction','persistent_only_correction','retrospective_neighbor_correction','past_neighbor_correction']:record[name]=np.nan
            rows.append(record)
            if r.case%80==0:print('Source peak correction',r.case,'/622',flush=True)
    predictions=pd.DataFrame(rows).set_index('uid').loc[frame.uid].reset_index()
    csv(out/'source_predictions_before_reference.csv',predictions);csv(out/'source_correction_events.csv',pd.DataFrame(events))
    save(out/'source_receipt.json',dict(reference_values_read=False,protected_data_read=False,code_sha256=sha(__file__),
        protocol_sha256=sha(ROOT/'protocol_02_peak_correction.json'),predictions_sha256=sha(out/'source_predictions_before_reference.csv')))
    print('All candidate predictions saved before reference parsing.',flush=True)
    reference=pd.read_csv(ROOT/'inputs/base/reference.csv');frame=frame.merge(reference,on='uid',validate='one_to_one')
    frame['error']=(frame.hr-frame.reference).abs()
    result=point_tables(frame,predictions.drop(columns='uid'),out)
    print(result[(result.scope=='all_planned')&(result.panel=='all')][['regime','source','method','selected','scored','unknown','bad5','macro_mae']].to_string(index=False),flush=True)
    save(out/'receipt.json',dict(same_selected_UIDs=True,same_reference_counts=True,protected_data_read=False,
        elapsed_seconds=time.perf_counter()-begin,summary_sha256=sha(out/'summary.csv')))
if __name__=='__main__':main()
