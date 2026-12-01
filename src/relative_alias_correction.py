"""相对谱证据与谐波歧义纠正。使用原公式/旧信号，只改变有证据支持的峰判决。"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,time
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from features import sha,save
from competitive_features import mass,at
from cross_extractor_correction import near_readout,past_context
from peak_correction import point_tables,read_rate
from experiment import csv

def policy(h,a,fraction,windows,rates,cp,gp,relative=True,harmonic=True,joint_only=False):
    """该函数不接收参照。返回新读数与理由，便于逐窗追踪为什么改或不改。"""
    if fraction<.5 or windows<2 or not np.isfinite(a) or abs(h-a)<=6:return h,'no_reliable_disagreement'
    if harmonic:
        for alias in [h/2,2*h]:
            if 42<=alias<=180 and abs(alias-a)<=6 and np.sum(np.abs(rates-alias)<=6)>=2:
                return float(alias),'spatial_temporal_harmonic_agreement'
    if relative:
        joint=np.sqrt(np.maximum(cp*gp,0));candidate=near_readout(joint,a)
        cm=mass(cp,3);gm=mass(gp,3)
        old=np.array([at(cm,h),at(gm,h)]);new=np.array([at(cm,candidate),at(gm,candidate)])
        dominates=(np.prod(new)>np.prod(old)+1e-12) if joint_only else (np.all(new>=old-1e-12) and np.any(new>old+1e-12))
        if dominates:return candidate,'relative_joint_product' if joint_only else 'relative_extractor_dominance'
    return h,'evidence_veto'

def main():
    out=ROOT/'runs/point_v3_relative_alias';out.mkdir(parents=True,exist_ok=False);begin=time.perf_counter()
    source=pd.read_csv(ROOT/'runs/source_v1/features.csv',dtype={'subject':str})
    context=pd.read_csv(ROOT/'inputs/context.csv').set_index('uid');past=past_context(source,context)
    previous=pd.read_csv(ROOT/'runs/point_v2_witness/source_predictions_before_reference.csv').set_index('uid')
    names=['REHAC','relative_only','harmonic_only','joint_product_gate','REHAC_past','relative_without_context',
        'original','GLS_only','GREEN_always','CHROM_always','joint_always','joint_context_without_veto','dual_witness_context']
    rows=[];events=[]
    with np.load(ROOT/'inputs/color_spectra.npz',allow_pickle=False) as z:
        powers=z['power']
        for r in source.itertuples(index=False):
            record=dict(uid=r.uid,**{name:r.hr for name in names});c=context.loc[r.uid]
            rates=c[['roi0','roi1','roi2']].to_numpy(float);cp,gp=powers[r.case]
            if r.input_valid and np.isfinite(cp).all() and np.isfinite(gp).all():
                configs=[('REHAC',True,True,False),('relative_only',True,False,False),
                    ('harmonic_only',False,True,False),('joint_product_gate',True,True,True)]
                for name,relative,harmonic,joint in configs:
                    h,reason=policy(r.hr,c.anchor,c.anchor_fraction,c.anchor_windows,rates,cp,gp,relative,harmonic,joint)
                    record[name]=h
                    if abs(h-r.hr)>1e-7:events.append(dict(uid=r.uid,method=name,original_hr=r.hr,corrected_hr=h,reason=reason,
                        anchor=c.anchor,anchor_fraction=c.anchor_fraction,anchor_windows=c.anchor_windows,
                        chrom_support_old=at(mass(cp,3),r.hr),chrom_support_new=at(mass(cp,3),h),
                        green_support_old=at(mass(gp,3),r.hr),green_support_new=at(mass(gp,3),h)))
                a,f,n=past.get(r.uid,(np.nan,0.,0));record['REHAC_past']=policy(r.hr,a,f,n,rates,cp,gp)[0]
                candidate=read_rate(np.sqrt(cp*gp))
                record['relative_without_context']=policy(r.hr,candidate,1.,2,rates,cp,gp,True,False)[0]
            for name in ['GLS_only','GREEN_always','CHROM_always','joint_always','joint_context_without_veto','dual_witness_context']:
                record[name]=previous.loc[r.uid,name]
            rows.append(record)
    predictions=pd.DataFrame(rows);csv(out/'source_predictions_before_reference.csv',predictions)
    csv(out/'source_correction_events.csv',pd.DataFrame(events))
    save(out/'source_receipt.json',dict(reference_values_read=False,protected_data_read=False,code_sha256=sha(__file__),
        protocol_sha256=sha(ROOT/'protocol_04_relative_evidence_alias.json'),predictions_sha256=sha(out/'source_predictions_before_reference.csv')))
    frame=source.merge(pd.read_csv(ROOT/'inputs/base/reference.csv'),on='uid',validate='one_to_one');frame['error']=(frame.hr-frame.reference).abs()
    result=point_tables(frame,predictions.drop(columns='uid'),out)
    print(result[(result.scope=='all_planned')&(result.panel=='all')][['regime','source','method','selected','scored','unknown','bad5','macro_mae']].to_string(index=False),flush=True)
    save(out/'receipt.json',dict(same_selected_UIDs=True,same_reference_counts=True,protected_data_read=False,
        elapsed_seconds=time.perf_counter()-begin,summary_sha256=sha(out/'summary.csv')))
if __name__=='__main__':main()
