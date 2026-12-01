"""源阶段：检查另一个频率是否比原候选更持久；绝不读取参照数值。"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,time
import numpy as np,pandas as pd
from scipy.ndimage import convolve1d
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from features import gls_regions,pool,BPM,sha,save

def mass(power,width):
    """带内频率能量分布的滑动积分；边界补0，保留真实截带影响。"""
    if not np.isfinite(power).all():return np.full(len(BPM),np.nan)
    width_bins=int(round(width/.3));x=power/max(power.sum(),1e-24)
    return convolve1d(x,np.ones(2*width_bins+1),mode='constant',cval=0.)

def at(values,h):return float(np.interp(h,BPM,values)) if np.isfinite(h) else np.nan

def extract(t,waves,regions,hr,brightness):
    first=pool(gls_regions(t[t<10],waves[:,t<10]));second=pool(gls_regions(t[t>=10],waves[:,t>=10]))
    full=pool(regions);persistent=np.minimum(mass(first,6),mass(second,6))
    candidate=at(persistent,hr);other=np.abs(BPM-hr)>12
    competitor=int(np.nanargmax(np.where(other,persistent,-np.inf)))
    competitor_support=float(persistent[competitor]);eps=1e-6
    harmonic=[at(persistent,x) for x in [hr/2,2*hr] if BPM[0]<=x<=BPM[-1]]
    harmonic_margin=np.log((candidate+eps)/(max(harmonic)+eps)) if harmonic else 0.
    region_margin=[]
    for rp in regions:
        if not np.isfinite(rp).all() or rp.max()<1e-24:continue
        m=mass(rp,3);region_margin.append(np.log((at(m,hr)+eps)/(float(m[other].max())+eps)))
    bp=pool(gls_regions(t,brightness));illum=at(mass(bp,3),hr)
    enrichment=np.log((at(mass(full,3),hr)+eps)/(illum+eps)) if np.isfinite(illum) else np.nan
    return dict(persistent_qlog=np.log(candidate+eps),comp_margin=np.log((candidate+eps)/(competitor_support+eps)),
        competitor_bpm=float(BPM[competitor]),competitor_support=competitor_support,candidate_support=candidate,
        harmonic_margin=harmonic_margin,roi_margin=float(np.median(region_margin)),illum_enrichment=enrichment)

def main():
    out=ROOT/'runs/source_v1';out.mkdir(parents=True,exist_ok=False);begin=time.perf_counter()
    source=pd.read_csv(ROOT/'inputs/common_features.csv',dtype={'subject':str})
    color=pd.read_csv(ROOT/'inputs/color_features.csv')[['uid','chrom_support','green_support']]
    context=pd.read_csv(ROOT/'inputs/context.csv')[['uid','anchor_fraction','anchor_windows','distance_to_anchor','current_support']]
    source=source.merge(color,on='uid',validate='one_to_one').merge(context,on='uid',validate='one_to_one')
    assert not any(c in source.columns for c in ['reference','error'])
    data=[];spectrum=[]
    with np.load(ROOT/'inputs/base/waveforms_and_spectra.npz',allow_pickle=False) as z,np.load(ROOT/'inputs/base/witness_rgb.npz',allow_pickle=False) as zr:
        for row in source.itertuples(index=False):
            key=f'case_{row.case:04d}';t=z[key+'_time'];wave=z[key+'_wave'];rgb=zr[key+'_rgb'];valid=zr[key+'_valid']
            brightness=np.full((3,len(t)),np.nan)
            for j in range(3):
                ok=valid[:,j]&np.isfinite(rgb[:,j]).all(axis=1)&(rgb[:,j]>0).all(axis=1)
                if ok.mean()<.9:continue
                xx=np.stack([np.interp(t,t[ok],rgb[ok,j,c]) for c in range(3)],axis=1)
                brightness[j]=(xx/xx.mean(axis=0)-1).mean(axis=1)
            if row.input_valid:
                regional=gls_regions(t,wave);r=extract(t,wave,regional,row.hr,brightness)
            else:
                regional=np.full((3,len(BPM)),np.nan);r={k:np.nan for k in ['persistent_qlog','comp_margin','competitor_bpm','competitor_support','candidate_support','harmonic_margin','roi_margin','illum_enrichment']}
            data.append(dict(uid=row.uid,**r));spectrum.append(regional)
            if row.case%80==0:print('Competition features',row.case,'/622',flush=True)
    source=source.merge(pd.DataFrame(data),on='uid',validate='one_to_one')
    reliable=(source.anchor_fraction>=.5)&(source.anchor_windows>=2)
    source['anchor_agreement']=(1/(1+source.distance_to_anchor/6)).where(reliable,.5)
    source['own_support']=source.current_support/3
    source['logd']=np.log((np.minimum(source.hr-42,180-source.hr)/69).clip(1e-6,1))
    for name in ['comp_margin','illum_enrichment','chrom_support','own_support']:
        source['d_x_'+name]=source.logd*source[name]
    source.to_csv(out/'features.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    np.savez_compressed(out/'common_regions.npz',power=np.array(spectrum),bpm=BPM)
    save(out/'receipt.json',dict(reference_values_read=False,protected_data_read=False,features_sha256=sha(out/'features.csv'),
        code_sha256=sha(__file__),protocol_sha256=sha(ROOT/'protocol_01.json'),rows=622,people=48,elapsed_seconds=time.perf_counter()-begin))
    print('Competition source stage complete before reference evaluation.',flush=True)
if __name__=='__main__':main()
