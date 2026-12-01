"""建立各ROI的完整辅助频谱，保留弱峰。无参照或新测试数据输入。

POS/CHROM/GREEN/LGI/OMIT均为已有方法。PCA_residual是中心化颜色
主成分投影对照；本文件不将这些投影声称为新算法。
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,time,json,hashlib
import numpy as np,pandas as pd
from scipy.signal import butter,sosfiltfilt,detrend
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from features import BPM,save,sha
from peak_correction import read_rate
METHODS=['POS','CHROM','GREEN','LGI','OMIT','PCA_residual']
FFT=6000;FS=30;BIN=np.flatnonzero((np.fft.rfftfreq(FFT,1/FS)>=.7)&(np.fft.rfftfreq(FFT,1/FS)<=3))

def norm(p):
    return p/np.maximum(np.sum(p,axis=-1,keepdims=True),1e-24)

def spectra(t,rgb,valid,native):
    grid=np.arange(0,t[-1]+1e-9,1/30);n=len(grid)
    waves=np.full((5,3,n),np.nan);colors=np.full((3,n,3),np.nan)
    sos=butter(3,[.7,3.],btype='bandpass',fs=30,output='sos')
    for j in range(3):
        ok=valid[:,j]&np.isfinite(rgb[:,j]).all(axis=1)&(rgb[:,j]>0).all(axis=1)
        if ok.mean()<.9 or ok.sum()<30:continue
        raw=np.stack([np.interp(grid,t[ok],rgb[ok,j,c]) for c in range(3)],axis=1)
        x=raw/raw.mean(axis=0)-1;colors[j]=x
        a=sosfiltfilt(sos,3*x[:,0]-2*x[:,1]);b=sosfiltfilt(sos,1.5*x[:,0]+x[:,1]-1.5*x[:,2])
        waves[0,j]=a-np.std(a)/max(np.std(b),1e-12)*b
        waves[1,j]=sosfiltfilt(sos,x[:,1])
        # LGI及OMIT依照官方公开公式，使用未中心化原始RGB颜色矩阵。
        X=raw.T;u=np.linalg.svd(X,full_matrices=False)[0][:,0];q=np.linalg.qr(X,mode='reduced')[0][:,0]
        waves[2,j]=sosfiltfilt(sos,((np.eye(3)-np.outer(u,u))@X)[1])
        waves[3,j]=sosfiltfilt(sos,((np.eye(3)-np.outer(q,q))@X)[1])
        xc=detrend(x,axis=0);u=np.linalg.svd(xc.T,full_matrices=False)[0][:,0]
        waves[4,j]=sosfiltfilt(sos,((np.eye(3)-np.outer(u,u))@xc.T)[1])
    p=np.abs(np.fft.rfft(detrend(np.nan_to_num(waves),axis=-1)*np.hanning(n),FFT,axis=-1)[...,BIN])**2
    p[~np.isfinite(waves).all(axis=-1)]=np.nan
    full=np.concatenate([native[None],p],axis=0)
    # 颜色傅里叶系数用于候选的颜色方向核对，不能靠标签挑选频率。
    coeff=np.fft.rfft(detrend(np.nan_to_num(colors),axis=1)*np.hanning(n)[None,:,None],FFT,axis=1)[:,BIN,:]
    return norm(full),coeff

def records():
    f=pd.read_csv(ROOT/'inputs/base/source.csv',dtype={'subject':str})
    with np.load(ROOT/'inputs/base/witness_rgb.npz',allow_pickle=False) as rgbz,np.load(ROOT/'inputs/base/waveforms_and_spectra.npz',allow_pickle=False) as z:
        for r in f.itertuples(index=False):
            k=f'case_{r.case:04d}';yield r._asdict(),z[k+'_time'],rgbz[k+'_rgb'],rgbz[k+'_valid'],z[k+'_native_regions']
    f=pd.read_csv(ROOT/'inputs/former_holdout7/source.csv',dtype={'subject':str})
    with np.load(ROOT/'inputs/former_holdout7/waveforms_and_spectra.npz',allow_pickle=False) as z:
        last=None
        for r in f.itertuples(index=False):
            group=(r.subject,r.state)
            if group!=last:
                with np.load(ROOT/'inputs/former_holdout7/rgb'/f'{r.subject}_FullHDwebcam_{r.state}_v2_prefix_candidate.npz',allow_pickle=False) as x:
                    rt=x['time_s'];rx=x['rgb'][:,:3].astype(float);rv=x['valid'][:,:3]
                last=group
            choose=(rt>=r.start)&(rt<r.start+20);k=f'case_{r.case:04d}'
            yield r._asdict(),z[k+'_time'],rx[choose],rv[choose],z[k+'_native_regions']

def main():
    out=ROOT/'runs/bank_v1';out.mkdir(exist_ok=False);rows=[];powers=[];coeff=[];begin=time.perf_counter()
    for i,(r,t,x,v,p) in enumerate(records()):
        r['bank_case']=i;r['source']='MCD_former7' if r['source']=='MCD_holdout7' else r['source']
        a,b=spectra(t,x,v,p);rows.append(r);powers.append(a);coeff.append(b)
        if i%100==0:print('Source bank',i,flush=True)
    pd.DataFrame(rows).to_csv(out/'source.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    np.savez_compressed(out/'spectra.npz',power=np.array(powers),rgb_coeff=np.array(coeff),methods=METHODS,bpm=BPM)
    save(out/'source_receipt.json',dict(reference_values_read=False,new_reserved_signals_read=False,
        code_sha256=sha(__file__),rows=len(rows),elapsed_seconds=time.perf_counter()-begin))
    print('Bank complete',len(rows),flush=True)
if __name__=='__main__':main()
