"""不同颜色投影只核对原候选，不替换原脉率。颜色投影公式归属CHROM原作者。"""
from pathlib import Path
import sys,time
import numpy as np,pandas as pd
from scipy.signal import butter,sosfiltfilt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from features import sha,save,BPM,gls_regions,pool,fraction
from experiment import csv,baseline_scores,evaluate

def witness(t,rgb,valid):
    """同一色通道乘以常数不会改变均值归一化后的波形。"""
    grid=np.arange(0,t[-1]+1e-9,1/30)
    green=np.full((3,len(grid)),np.nan);chrom=green.copy()
    sos=butter(3,[.7,3.],btype='bandpass',fs=30,output='sos')
    for j in range(3):
        ok=valid[:,j]&np.isfinite(rgb[:,j]).all(axis=1)&(rgb[:,j]>0).all(axis=1)
        if np.mean(ok)<.9 or ok.sum()<30:continue
        x=np.stack([np.interp(grid,t[ok],rgb[ok,j,c]) for c in range(3)],axis=1)
        x=x/x.mean(axis=0)-1
        xf=sosfiltfilt(sos,3*x[:,0]-2*x[:,1]);yf=sosfiltfilt(sos,1.5*x[:,0]+x[:,1]-1.5*x[:,2])
        chrom[j]=xf-np.std(xf)/max(np.std(yf),1e-12)*yf
        green[j]=sosfiltfilt(sos,x[:,1])
    return grid,chrom,green

def support(power,h):
    if not np.isfinite(h) or not np.isfinite(power).all():return np.nan,np.nan
    return float(power[np.abs(BPM-h)<=3+1e-8].max()/max(power.max(),1e-24)),fraction(power,h,3)

def main():
    out=ROOT/'runs/witness_v1';out.mkdir(parents=True,exist_ok=False);begin=time.perf_counter()
    source=pd.read_csv(ROOT/'runs/source_features_v1/features.csv',dtype={'subject':str})
    rows=[];spectra=[];invariance=[]
    with np.load(ROOT/'inputs/witness_rgb.npz',allow_pickle=False) as rgbz,np.load(ROOT/'inputs/waveforms_and_spectra.npz',allow_pickle=False) as wavez:
        for row in source.itertuples(index=False):
            key=f'case_{row.case:04d}';t=wavez[key+'_time'];rgb=rgbz[key+'_rgb'];valid=rgbz[key+'_valid']
            grid,chrom,green=witness(t,rgb,valid)
            cp=pool(gls_regions(grid,chrom));gp=pool(gls_regions(grid,green))
            cs,cq=support(cp,row.hr);gs,gq=support(gp,row.hr)
            rows.append(dict(uid=row.uid,chrom_support=cs,chrom_q=cq,green_support=gs,green_q=gq))
            spectra.append([cp,gp])
            if row.case%80==0:
                _,c2,g2=witness(t,rgb*np.array([1.3,.7,2.]),valid)
                mask=np.isfinite(chrom)&np.isfinite(c2)
                if mask.any():invariance.append(float(np.max(np.abs(chrom[mask]-c2[mask]))))
                print('witness',row.case,'/622',flush=True)
    assert max(invariance)<1e-9
    source=source.merge(pd.DataFrame(rows),on='uid',validate='one_to_one')
    csv(out/'source_features.csv',source);np.savez_compressed(out/'spectra.npz',power=np.array(spectra),bpm=BPM)
    save(out/'source_receipt.json',dict(source_features_sha256=sha(out/'source_features.csv'),
        protocol_sha256=sha(ROOT/'protocol_v5_color_witness.json'),code_sha256=sha(__file__),
        rgb_sha256=sha(ROOT/'inputs/witness_rgb.npz'),reference_values_read=False,protected_data_read=False,
        gain_invariance_max_delta=max(invariance),finite_chrom_support=int(source.chrom_support.notna().sum())))
    print('Witness scores saved before parsing references.',flush=True)
    frame=source.merge(pd.read_csv(ROOT/'inputs/reference.csv'),on='uid',validate='one_to_one')
    frame['error']=(frame.hr-frame.reference).abs()
    scores=baseline_scores(frame);cs=frame.chrom_support.fillna(0);gs=frame.green_support.fillna(0)
    d=np.maximum(0,np.minimum(frame.hr-42,180-frame.hr))/69
    scores['Q_CHROM']=frame.sqi*cs
    scores['Q_GREEN']=frame.sqi*gs
    scores['Q_both']=frame.sqi*np.sqrt(cs*gs)
    scores['CHROM_conditional_edge']=frame.sqi*(cs+(1-cs)*d)
    scores['Qd_CHROM']=scores.Qd*cs
    scores['Q_CHROM_energy']=frame.sqi*frame.chrom_q.fillna(0)
    csv(out/'scores_before_evaluation.csv',pd.concat([frame[['uid']],scores],axis=1))
    result=evaluate(frame,{'fixed_rule':scores},out)
    print(result[(result.scope=='all_planned')&(result.panel=='all')][['source','method','selected','scored','unknown','bad5','macro_mae']].to_string(index=False),flush=True)
    save(out/'receipt.json',dict(protected_data_read=False,reference_used_for_score=False,fixed_point=True,
        elapsed_seconds=time.perf_counter()-begin,summary_sha256=sha(out/'summary.csv')))

if __name__=='__main__':main()
