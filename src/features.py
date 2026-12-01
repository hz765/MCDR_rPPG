"""源信号质量特征。只接收波形/谱/候选h，不读取参考或误差。

主读数h不在此重新定义。共同GLS只用于质量特征。峰对齐统计参考
Babac2026的表示思想；20秒与区域融合是本实验固定工程条件。
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
from scipy.signal import detrend,find_peaks,peak_prominences,correlate
from scipy.stats import skew,kurtosis

ROOT=Path(__file__).resolve().parents[1]
BPM=np.arange(42.,180.00001,.3)
LITERATURE_NAMES=['mean','std','maximum','minimum','skew','kurtosis','centroid','bandwidth',
    'rolloff85','flatness','entropy','peak_frequency','median_frequency','total_power',
    'mean_absolute_change','max_mean_difference','max_min_difference','absolute_sum_changes']
COMMON_NAMES=['c_logq','c_prom','c_log_peak_other','c_entropy','c_flatness','c_roi_agree',
    'c_log_half_min','c_half_balance','c_est_agree','c_periodic','c_absvar_ratio','c_curvature']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def gls_regions(t,waves):
    """Hann加权GLS，常数和线性趋势作为共同干扰项，每个频率两项回归。"""
    t=np.asarray(t,float);waves=np.asarray(waves,float)
    good=np.isfinite(waves).all(axis=1)&(np.std(np.nan_to_num(waves),axis=1)>1e-16)
    if len(t)<30 or np.any(np.diff(t)<=0) or not np.isfinite(t).all():
        return np.full((3,len(BPM)),np.nan)
    ts=t-t[0];scaled=(ts-ts.mean())/max(np.ptp(ts),1e-8)
    base=np.stack([np.ones(len(t)),scaled],axis=1)
    weight=np.hanning(len(t))
    gram=base.T@(weight[:,None]*base)
    inv=np.linalg.pinv(gram)
    angles=2*np.pi*(BPM[:,None]/60)*ts[None,:]
    co=np.cos(angles).T;si=np.sin(angles).T
    co-=base@(inv@(base.T@(weight[:,None]*co)))
    si-=base@(inv@(base.T@(weight[:,None]*si)))
    cc=np.sum(weight[:,None]*co*co,axis=0)
    ss=np.sum(weight[:,None]*si*si,axis=0)
    cs=np.sum(weight[:,None]*co*si,axis=0)
    det=np.maximum(cc*ss-cs*cs,1e-24)
    out=np.full((3,len(BPM)),np.nan)
    for j in np.flatnonzero(good):
        y=waves[j].copy();y-=base@(inv@(base.T@(weight*y)))
        gc=(weight*y)@co;gs=(weight*y)@si
        power=(ss*gc*gc+cc*gs*gs-2*cs*gc*gs)/det
        out[j]=np.maximum(power,0)/max(np.sum(weight*y*y),1e-24)
    return out

def pool(regions):
    ok=np.isfinite(regions).all(axis=1)&(np.nan_to_num(regions,nan=0).max(axis=1)>1e-24)
    if ok.sum()<2:return np.full(len(BPM),np.nan)
    x=regions[ok];return np.median(x/x.max(axis=1,keepdims=True),axis=0)

def mode(x):
    peaks=find_peaks(x)[0]
    return int(peaks[np.argmax(x[peaks])]) if len(peaks) else int(np.argmax(x))

def fraction(power,h,width):
    return float(power[np.abs(BPM-h)<=width+1e-8].sum()/max(power.sum(),1e-24))

def centered_features(power,h):
    """候选峰循环移至中央。坐标为相对频率，不把原h作为模型输入。

    使用sqrt(功率)得到幅度谱。候选取冻结h的最近网格点；这一点不同于
    原文重新选择全局峰。本地只对42–180带内表示，截带局限在报告披露。
    """
    if not np.isfinite(power).all():return np.full(len(LITERATURE_NAMES),np.nan)
    j=int(np.argmin(np.abs(BPM-h)))
    x=np.roll(np.sqrt(np.maximum(power,0)),len(power)//2-j)
    # 缩放去除波形振幅量纲；峰高仍保留相对于分布的结构差异。
    x=x/max(float(np.max(x)),1e-24)
    f=(np.arange(len(x))-len(x)//2)*.3
    w=x*x;prob=w/max(float(w.sum()),1e-24)
    centroid=float(prob@f);cum=np.cumsum(prob)
    mean=float(x.mean());maximum=float(x.max());minimum=float(x.min())
    changes=np.abs(np.diff(x))
    return np.array([mean,float(x.std()),maximum,minimum,float(skew(x)),float(kurtosis(x)),
        centroid,float(np.sqrt(prob@((f-centroid)**2))),float(f[min(np.searchsorted(cum,.85),len(f)-1)]),
        float(np.exp(np.mean(np.log(np.maximum(w,1e-24))))/max(w.mean(),1e-24)),
        float(-np.sum(prob*np.log(np.maximum(prob,1e-24)))/np.log(len(prob))),
        float(f[np.argmax(x)]),float(f[min(np.searchsorted(cum,.5),len(f)-1)]),float(w.sum()),
        float(changes.mean()),maximum-mean,maximum-minimum,float(changes.sum())])

def periodicity(t,waves,h):
    periodic=[];absvar=[]
    grid=np.arange(0,t[-1]+1e-9,1/30)
    for y in waves:
        if not np.isfinite(y).all() or np.std(y)<1e-16:continue
        z=detrend(np.interp(grid,t,y));sd=np.std(z)
        if sd<1e-16:continue
        ac=correlate(z,z,mode='full',method='fft')[len(z)-1:];ac/=max(ac[0],1e-24)
        lag=60/h*30;lo=int(np.floor(lag));hi=min(lo+1,len(ac)-1)
        periodic.append(float(ac[lo]*(hi-lag)+ac[hi]*(lag-lo)) if hi>lo else float(ac[lo]))
        absvar.append(float(np.var(np.abs(z))/max(np.var(z),1e-24)))
    return (float(np.median(periodic)),float(np.median(absvar))) if periodic else (np.nan,np.nan)

def common_features(t,waves,h,regions,full):
    if not np.isfinite(full).all():return np.full(len(COMMON_NAMES),np.nan)
    j=int(np.argmin(np.abs(BPM-h)));height=float(full[j]);peaks=find_peaks(full)[0]
    prom=float(peak_prominences(full,[j])[0][0]/max(height,1e-24)) if j in peaks else 0.
    other=float(full[np.abs(BPM-h)>6].max())
    prob=full/max(full.sum(),1e-24)
    valid=np.isfinite(regions).all(axis=1)&(np.nan_to_num(regions).max(axis=1)>1e-24)
    region_h=[BPM[mode(x)] for x in regions[valid]]
    agreement=1/(1+float(np.median(np.abs(np.array(region_h)-h)))/3)
    half=[]
    for mask in (t<10,t>=10):
        pp=pool(gls_regions(t[mask],waves[:,mask]));half.append(fraction(pp,h,6) if np.isfinite(pp).all() else 0.)
    ac,absvar=periodicity(t,waves,h)
    q=fraction(full,h,3)
    near_left=max(0,j-10);near_right=min(len(full)-1,j+10)
    curvature=(height-.5*(full[near_left]+full[near_right]))/max(height,1e-24)
    return np.array([np.log(max(q,1e-12)),prom,np.log(max(height/max(other,1e-24),1e-12)),
        -np.sum(prob*np.log(np.maximum(prob,1e-24)))/np.log(len(prob)),
        np.exp(np.mean(np.log(np.maximum(full,1e-24))))/max(full.mean(),1e-24),agreement,
        np.log(max(min(half),1e-12)),min(half)/max(max(half),1e-24),
        1/(1+abs(float(BPM[mode(full)])-h)/3),ac,absvar,curvature])

def main():
    out=ROOT/'runs/source_features_v1';out.mkdir(parents=True,exist_ok=False)
    begin=time.perf_counter();manifest=json.loads((ROOT/'inputs/SHA256.json').read_text(encoding='utf-8'))
    # 完整性哈希可以读取参考文件字节，但不解析其数值。
    assert all(sha(ROOT/'inputs'/n)==v for n,v in manifest.items())
    source=pd.read_csv(ROOT/'inputs/source.csv',dtype={'subject':str})
    assert len(source)==622 and source.person.nunique()==48
    save(out/'protocol.json',dict(parent_protocol_sha256=sha(ROOT/'protocol_v1.json'),
        feature_code_sha256=sha(__file__),literature_features=LITERATURE_NAMES,
        common_features=COMMON_NAMES,reference_values_read=False,protected_data_read=False,
        spectrum='same source-time Hann weighted floating-mean linear-trend GLS,42..180 by0.3bpm',
        native_point_kept=True,common_features_do_not_replace_point=True))
    rows=[];spectra=[];invariance=[]
    with np.load(ROOT/'inputs/waveforms_and_spectra.npz',allow_pickle=False) as z:
        for row in source.itertuples(index=False):
            prefix=f'case_{row.case:04d}';t=z[prefix+'_time'];waves=z[prefix+'_wave']
            native=z[prefix+'_native_full'];common=gls_regions(t,waves) if row.input_valid else np.full((3,len(BPM)),np.nan)
            full=pool(common)
            nf=centered_features(native,row.hr);cf=centered_features(full,row.hr)
            rr=common_features(t,waves,row.hr,common,full) if row.input_valid else np.full(len(COMMON_NAMES),np.nan)
            record=dict(uid=row.uid,**{'n_'+k:float(v) for k,v in zip(LITERATURE_NAMES,nf)},
                **{'g_'+k:float(v) for k,v in zip(LITERATURE_NAMES,cf)},**{k:float(v) for k,v in zip(COMMON_NAMES,rr)})
            rows.append(record);spectra.append(full)
            if row.input_valid:
                j=int(np.argmin(np.abs(BPM-row.hr)));shift=37
                shifted=centered_features(np.roll(native,shift),BPM[(j+shift)%len(BPM)])
                invariance.append(float(np.nanmax(np.abs(nf-shifted))))
            if row.case%50==0:print('source features',row.case,'/622',flush=True)
    features=source.merge(pd.DataFrame(rows),on='uid',validate='one_to_one')
    features.to_csv(out/'features.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    np.savez_compressed(out/'common_spectra.npz',bpm=BPM,power=np.array(spectra))
    assert not any(c.startswith(('reference','error','bad5')) for c in features.columns)
    assert max(invariance)<1e-8
    save(out/'receipt.json',dict(features_sha256=sha(out/'features.csv'),input_sha256=manifest,
        reference_values_used=False,protected_data_read=False,source_rows=622,
        finite_common_rows=int(np.isfinite(features.c_logq).sum()),native_peak_center_shift_max_delta=max(invariance),
        elapsed_seconds=time.perf_counter()-begin))
    print('Feature extraction complete; reference values not read.',flush=True)

if __name__=='__main__':main()
