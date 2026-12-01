"""用当前颜色提取证据否决错误的邻窗修正；按固定选择集合验证读数纠正。"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,time
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from features import BPM,mode,sha,save
from peak_correction import read_rate,point_tables
from experiment import csv

def near_readout(spectrum,a):
    lohi=np.abs(BPM-a)<=6+1e-9
    i=int(np.argmax(np.where(lohi,spectrum,-np.inf)))
    h=float(BPM[i])
    if 0<i<len(BPM)-1:
        l,m,r=np.log(np.maximum(spectrum[i-1:i+2],1e-30));den=l-2*m+r
        if den<-1e-12:h+=float(np.clip(.5*(l-r)/den,-.5,.5)*.3)
    return float(np.clip(h,max(42,a-6),min(180,a+6)))

def past_context(frame,roi):
    result={}
    for _,g in frame.groupby(['person','state'],sort=True):
        ids=g.sort_values('start').uid.tolist()
        for pos,uid in enumerate(ids):
            values=[];origins=[]
            for j in ids[max(0,pos-2):pos]:
                for rate in roi.loc[j,['roi0','roi1','roi2']].to_numpy(float):
                    if np.isfinite(rate):values.append(rate);origins.append(j)
            if values:
                a=float(np.median(values));near=np.abs(np.array(values)-a)<=6
                result[uid]=(a,float(near.mean()),len(set(np.array(origins)[near])))
    return result

def main():
    out=ROOT/'runs/point_v2_witness';out.mkdir(parents=True,exist_ok=False);begin=time.perf_counter()
    source=pd.read_csv(ROOT/'runs/source_v1/features.csv',dtype={'subject':str})
    context=pd.read_csv(ROOT/'inputs/context.csv').set_index('uid');past=past_context(source,context)
    previous=pd.read_csv(ROOT/'runs/point_v1/source_predictions_before_reference.csv').set_index('uid')
    rows=[];events=[]
    methods=['dual_witness_context','green_only_context','dual_current_without_context','dual_context_ROI_gate',
        'dual_past_context','joint_context_without_veto','CHROM_always','GREEN_always','joint_always',
        'original','temporal_only_previous','GLS_only']
    with np.load(ROOT/'inputs/color_spectra.npz',allow_pickle=False) as z:
        powers=z['power']
        for r in source.itertuples(index=False):
            record=dict(uid=r.uid,**{name:r.hr for name in methods})
            c=context.loc[r.uid];cp,gp=powers[r.case]
            if r.input_valid and np.isfinite(cp).all() and np.isfinite(gp).all():
                ch=read_rate(cp);gh=read_rate(gp);joint=np.sqrt(np.maximum(cp*gp,0))
                record['CHROM_always']=ch;record['GREEN_always']=gh;record['joint_always']=read_rate(joint)
                a=c.anchor
                reliable=c.anchor_fraction>=.5 and c.anchor_windows>=2 and abs(r.hr-a)>6
                dual=abs(ch-a)<=6 and abs(gh-a)<=6
                if reliable:
                    candidate=near_readout(joint,a);record['joint_context_without_veto']=candidate
                    if abs(gh-a)<=6:record['green_only_context']=candidate
                    if dual:
                        record['dual_witness_context']=candidate
                        if c.current_support<2:record['dual_context_ROI_gate']=candidate
                # 去掉邻窗证据的强消融：仅靠当前两方法接近，再在其中心附近联合读峰。
                if abs(ch-gh)<=6 and abs((ch+gh)/2-r.hr)>6:
                    record['dual_current_without_context']=near_readout(joint,(ch+gh)/2)
                pa,pf,pn=past.get(r.uid,(np.nan,0.,0))
                if pf>=.5 and pn>=2 and abs(r.hr-pa)>6 and abs(ch-pa)<=6 and abs(gh-pa)<=6:
                    record['dual_past_context']=near_readout(joint,pa)
                for name in methods:
                    if name in ['original','temporal_only_previous','GLS_only']:continue
                    if abs(record[name]-r.hr)>1e-7:
                        events.append(dict(uid=r.uid,method=name,original_hr=r.hr,corrected_hr=record[name],
                            anchor=a,chrom_mode=ch,green_mode=gh,current_support=c.current_support,
                            anchor_fraction=c.anchor_fraction,anchor_windows=c.anchor_windows))
            record['temporal_only_previous']=previous.loc[r.uid,'retrospective_neighbor_correction']
            record['GLS_only']=previous.loc[r.uid,'GLS_only'];rows.append(record)
    predictions=pd.DataFrame(rows)
    csv(out/'source_predictions_before_reference.csv',predictions);csv(out/'source_correction_events.csv',pd.DataFrame(events))
    save(out/'source_receipt.json',dict(reference_values_read=False,protected_data_read=False,code_sha256=sha(__file__),
        protocol_sha256=sha(ROOT/'protocol_03_cross_extractor_veto.json'),predictions_sha256=sha(out/'source_predictions_before_reference.csv')))
    frame=source.merge(pd.read_csv(ROOT/'inputs/base/reference.csv'),on='uid',validate='one_to_one')
    frame['error']=(frame.hr-frame.reference).abs()
    summary=point_tables(frame,predictions.drop(columns='uid'),out)
    print(summary[(summary.scope=='all_planned')&(summary.panel=='all')][['regime','source','method','selected','scored','unknown','bad5','macro_mae']].to_string(index=False),flush=True)
    save(out/'receipt.json',dict(same_selected_UIDs=True,same_reference_counts=True,protected_data_read=False,
        elapsed_seconds=time.perf_counter()-begin,summary_sha256=sha(out/'summary.csv')))
if __name__=='__main__':main()
