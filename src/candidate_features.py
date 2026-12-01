"""保留各区域的候选弱峰，并为具体候选建立相对证据。纯源阶段，无参照。

区域和颜色投影是已有方法。新研究对象是原值与替代值之间的收益判决，
不能将已知投影、峰搜索或通用回归器写成本项目首创。
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time
import numpy as np,pandas as pd
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from features import BPM,sha,save
from evaluation import csv

def at(x,h):return np.interp(h,BPM,x)

def neighborhood(frame,i):
    r=frame.loc[i];g=frame[(frame.person==r.person)&(frame.state==r.state)&frame.input_valid&(np.abs(frame.start-r.start)<=40)]
    return g.index[g.index!=i].to_numpy()

def proposals(p,hr,neighbor_hr):
    values=[]
    for x in p.reshape(-1,len(BPM)):
        if not np.isfinite(x).all():continue
        peaks=find_peaks(x,distance=20)[0];peaks=peaks[np.argsort(x[peaks])[::-1]][:3]
        values.extend(BPM[peaks].tolist())
    values.extend([float(x) for x in neighbor_hr if np.isfinite(x)])
    groups=[]
    for x in sorted(values):
        if not groups or x-np.mean(groups[-1])>2:groups.append([x])
        else:groups[-1].append(x)
    return np.array([hr]+[np.mean(g) for g in groups if abs(np.mean(g)-hr)>3])

def build(frame,powers,coeff):
    p=np.nan_to_num(powers,nan=0.);mass=uniform_filter1d(p,size=21,axis=-1,mode='constant')*21
    entropy=-np.sum(np.where(p>0,p*np.log(np.maximum(p,1e-24)),0),axis=-1)/np.log(len(BPM))
    allrows=[];allfeatures=[];names=None
    for i,r in frame.iterrows():
        if not r.input_valid:continue
        neighbors=neighborhood(frame,i);candidates=proposals(powers[i],r.hr,frame.loc[neighbors,'hr'].to_numpy())
        for h in candidates:
            d={};old=np.array([[at(x,r.hr) for x in method] for method in mass[i]])
            new=np.array([[at(x,h) for x in method] for method in mass[i]])
            ratio=np.log((new+1e-5)/(old+1e-5))
            peak=np.array([[at(x,h)/max(x.max(),1e-24) for x in method] for method in p[i]])
            # 不使用绝对心率或人/来源身份；只输入相对移动距离及证据。
            d.update(delta_abs=abs(h-r.hr),delta_relative=abs(h-r.hr)/max(r.hr,1),original_quality=r.sqi,
                alias_distance=min(abs(h-r.hr/2),abs(h-2*r.hr)),original_is_candidate=float(abs(h-r.hr)<1e-7))
            for m in range(p.shape[1]):
                for j in range(3):
                    for label,a in [('mass',new),('gain',ratio),('relative_peak',peak)]:d[f'm{m}_r{j}_{label}']=a[m,j]
                    d[f'm{m}_r{j}_entropy']=entropy[i,m,j]
                d[f'm{m}_best_roi']=new[m].max();d[f'm{m}_median_roi']=np.median(new[m]);d[f'm{m}_roi_disparity']=np.ptp(new[m])
            if len(neighbors):
                near=np.array([[[at(x,h) for x in method] for method in mass[n]] for n in neighbors])
                oldnear=np.array([[[at(x,r.hr) for x in method] for method in mass[n]] for n in neighbors])
                avg=near.mean(axis=0);relative=np.log((avg+1e-5)/(oldnear.mean(axis=0)+1e-5))
            else:avg=np.zeros_like(new);relative=np.zeros_like(new)
            for m in range(p.shape[1]):
                for j in range(3):
                    d[f'm{m}_r{j}_neighbor_support']=avg[m,j];d[f'm{m}_r{j}_neighbor_gain']=relative[m,j]
                d[f'm{m}_best_joint_support']=np.max(np.sqrt(new[m]*avg[m]))
            for j in range(3):
                # z z^H 的实部对共同时间相位不变；归一化去除整体振幅。
                c=np.array([at(coeff[i,j,:,k].real,h)+1j*at(coeff[i,j,:,k].imag,h) for k in range(3)])
                gram=np.real(c[:,None]*c[None,:].conj());gram/=max(np.trace(gram),1e-24)
                for a,b in [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]:d[f'roi{j}_color_{a}{b}']=gram[a,b]
            if names is None:names=list(d)
            assert names==list(d)
            allfeatures.append(list(d.values()));allrows.append(dict(uid=r.uid,case=i,candidate=h,original=r.hr))
        if i%100==0:print('Candidates',i,flush=True)
    return pd.DataFrame(allrows),np.asarray(allfeatures,float),names

def main():
    out=ROOT/'runs/candidates_v1';out.mkdir(exist_ok=False)
    f=pd.read_csv(ROOT/'runs/bank_v1/source.csv',dtype={'subject':str});z=np.load(ROOT/'runs/bank_v1/spectra.npz',allow_pickle=False)
    rows,x,names=build(f,z['power'],z['rgb_coeff']);csv(out/'candidates.csv',rows)
    np.savez_compressed(out/'features.npz',X=x);save(out/'feature_names.json',names)
    save(out/'source_receipt.json',dict(reference_values_read=False,new_test_signals_read=False,
        candidates=len(rows),windows=rows.uid.nunique(),features=len(names),code_sha256=sha(__file__),
        candidates_sha256=sha(out/'candidates.csv'),features_sha256=sha(out/'features.npz')))
    print('Candidate source bank complete',x.shape,flush=True)
if __name__=='__main__':main()
