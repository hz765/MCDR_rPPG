"""保留完整区域频谱的轨迹对照。所有新测试人仍未读取。

动态规划追踪与多方法融合都是已有思想；本阶段验证这些强对照能否解释
重复的弱峰丢失。参数只在本轮开发数据中选择，全部候选均保留。
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time,argparse,shutil
import numpy as np,pandas as pd
from scipy.ndimage import uniform_filter1d,median_filter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from features import BPM,sha,save
from peak_correction import read_rate
from evaluation import csv,evaluate

def mass(p):return uniform_filter1d(p,size=21,axis=-1,mode='constant',cval=0)*21

def path(score,rate=12.):
    """最大化对数谱支持减去相邻差异；截断代价允许真正的心率变化。"""
    transition=np.minimum(np.abs(BPM[:,None]-BPM[None,:])/rate,3.)
    prev=score[0].copy();back=[]
    for x in score[1:]:
        candidate=prev[:,None]-transition;b=np.argmax(candidate,axis=0);back.append(b)
        prev=x+candidate[b,np.arange(len(BPM))]
    state=int(np.argmax(prev));states=[state]
    for b in back[::-1]:state=int(b[state]);states.append(state)
    return BPM[np.array(states[::-1])]

def smooth_groups(frame,power,rate):
    out=np.full(len(frame),np.nan)
    for _,g in frame.groupby(['person','state'],sort=False):
        order=g[g.input_valid].sort_values('start').index.to_numpy()
        if not len(order):continue
        # 不跨过缺失窗或时间间隔拼接；每条段在最多5个相邻窗口内求解，限制前瞻。
        for k,i in enumerate(order):
            use=order[max(0,k-2):k+3];keep=np.abs(frame.loc[use,'start'].to_numpy()-frame.loc[i,'start'])<=40
            use=use[keep];v=path(np.log(np.maximum(power[use],1e-6)),rate)
            out[i]=v[np.flatnonzero(use==i)[0]]
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume-evaluation',action='store_true');args=ap.parse_args()
    out=ROOT/'runs/path_v1';f=pd.read_csv(ROOT/'runs/bank_v1/source.csv',dtype={'subject':str})
    if args.resume_evaluation:
        pred=pd.read_csv(out/'source_predictions.csv')
        shutil.copy2(out/'source_predictions.csv',out/'failed_median_nan_predictions.csv')
        # 只修复移动中位数对无效输入的NaN传播；其他源预测逐字保留。
        for _,g in f.groupby(['person','state']):
            order=g.sort_values('start').index.to_numpy();h=f.loc[order,'hr'].to_numpy()
            pred.loc[order,'moving_median']=[np.nanmedian(h[max(0,k-1):k+2]) for k in range(len(h))]
        csv(out/'source_predictions.csv',pred)
        result=evaluate(f,pred,out);print(result.sort_values(['source','macro_mae']).to_string(index=False),flush=True)
        save(out/'median_nan_repair.json',dict(only_control_changed='moving_median',other_predictions_unchanged=True,
            original_sha256=sha(out/'failed_median_nan_predictions.csv'),repaired_sha256=sha(out/'source_predictions.csv')))
        return
    out.mkdir(exist_ok=False)
    z=np.load(ROOT/'runs/bank_v1/spectra.npz',allow_pickle=False);p=z['power'];names=z['methods'].tolist();pred=pd.DataFrame(dict(uid=f.uid,original=f.hr))
    # 无效区域不参与，不以缺失输入制造方法差别；不足两个区域时沿用原值。
    q=mass(p);q=np.nan_to_num(q,nan=0.);h=np.array([[read_rate(np.nanmedian(a,axis=0)) for a in x] for x in p])
    for j,name in enumerate(names):
        pooled=np.nanmedian(p[:,j],axis=1);pred[name+'_direct']=np.where(f.input_valid,h[:,j],f.hr)
        pred[name+'_forehead']=np.where(f.input_valid,np.array([read_rate(x) for x in p[:,j,0]]),f.hr)
        for rate in [6.,12.,24.]:
            ps=np.nanmedian(q[:,j],axis=1);a=smooth_groups(f,ps,rate)
            pred[name+f'_path{rate:g}']=np.where(f.input_valid,a,f.hr)
    families=[0,1,2,3] # OMIT与LGI高度相关，不重复计为独立证据。
    local=np.mean(np.log(np.maximum(q[:,families],1e-6)),axis=1)
    # median保留多数区域，max对照保留单个幸存区域；均无参照输入。
    for spatial in ['median','max']:
        s=np.median(local,axis=1) if spatial=='median' else np.max(local,axis=1)
        for rate in [6.,12.,24.]:
            a=smooth_groups(f,np.exp(s),rate);pred[f'multifamily_{spatial}_path{rate:g}']=np.where(f.input_valid,a,f.hr)
    for _,g in f.groupby(['person','state']):
        order=g.sort_values('start').index.to_numpy();h=f.loc[order,'hr'].to_numpy()
        pred.loc[order,'moving_median']=[np.nanmedian(h[max(0,k-1):k+2]) for k in range(len(h))]
    old=pd.concat([pd.read_csv(ROOT/'inputs/previous_development_results/source_predictions_before_reference.csv')[['uid','REHAC']],
                   pd.read_csv(ROOT/'inputs/former_holdout7/source_predictions_before_reference.csv')[['uid','REHAC']]],ignore_index=True)
    pred=pred.merge(old,on='uid',validate='one_to_one');csv(out/'source_predictions.csv',pred)
    save(out/'source_receipt.json',dict(reference_values_read=False,new_test_signals_read=False,
        code_sha256=sha(__file__),predictions_sha256=sha(out/'source_predictions.csv')))
    result=evaluate(f,pred,out)
    print(result.sort_values(['source','macro_mae']).to_string(index=False),flush=True)
if __name__=='__main__':main()
