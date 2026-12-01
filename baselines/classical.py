"""传统投影的空间融合与时间追踪，计算规则保持历史path_v1不变。

投影波形计算见src/color_bank.py::spectra。
CHROM为本项目20秒整窗工程变体；这里没有声称复现原作者全套工程。
"""
import numpy as np,pandas as pd
from path_experiment import mass,smooth_groups
from peak_correction import read_rate

def predict(frame,power,names):
    """power轴顺序必须为[窗口,方法,区域,频率]，避免把区域轴当方法轴。"""
    assert power.shape[:3]==(len(frame),6,3)
    assert list(names)==['POS','CHROM','GREEN','LGI','OMIT','PCA_residual']
    result=pd.DataFrame(dict(uid=frame.uid,original=frame.hr));catalog=[]
    q=np.nan_to_num(mass(power),nan=0.)
    for j,name in enumerate(names):
        print('Traditional projection and paths:',name,flush=True)
        pooled=np.nanmedian(power[:,j,:,:],axis=1)
        result[name+'_direct']=np.where(frame.input_valid,[read_rate(p) for p in pooled],frame.hr)
        result[name+'_forehead']=np.where(frame.input_valid,[read_rate(p) for p in power[:,j,0,:]],frame.hr)
        catalog.extend([dict(method=name+'_direct',family='classical_projection',implementation='src/color_bank.py::spectra; baselines/classical.py::predict',
            description=name+'投影，各ROI谱按总量归一化后取区域中位数读峰'),
            dict(method=name+'_forehead',family='single_region_control',implementation='src/color_bank.py::spectra; baselines/classical.py::predict',description=name+'投影，仅额头区域读峰')])
        for rate in [6.,12.,24.]:
            pred=smooth_groups(frame,np.nanmedian(q[:,j,:,:],axis=1),rate)
            key=name+f'_path{rate:g}';result[key]=np.where(frame.input_valid,pred,frame.hr)
            catalog.append(dict(method=key,family='temporal_path',implementation='src/path_experiment.py::path/smooth_groups',description=f'{name}投影加动态规划追踪，转移尺度{rate:g} bpm'))
    # 多投影联合追踪是强对照。LGI和OMIT相似，不作为两种独立证据重复计数。
    local=np.mean(np.log(np.maximum(q[:,[0,1,2,3],:,:],1e-6)),axis=1)
    for spatial in ['median','max']:
        print('Multi-projection paths:',spatial,flush=True)
        support=np.median(local,axis=1) if spatial=='median' else np.max(local,axis=1)
        for rate in [6.,12.,24.]:
            key=f'multifamily_{spatial}_path{rate:g}'
            result[key]=np.where(frame.input_valid,smooth_groups(frame,np.exp(support),rate),frame.hr)
            catalog.append(dict(method=key,family='multi_projection_path',implementation='src/path_experiment.py; baselines/classical.py::predict',description=f'POS/CHROM/GREEN/LGI对数证据联合，空间{spatial}，追踪尺度{rate:g}'))
    for _,g in frame.groupby(['person','state']):
        ids=g.sort_values('start').index.to_numpy();h=frame.loc[ids,'hr'].to_numpy()
        # 忽略NaN，修复历史中位数对照曾出现的NaN传播问题。
        result.loc[ids,'moving_median']=[np.nanmedian(h[max(0,k-1):k+2]) for k in range(len(h))]
    catalog.append(dict(method='moving_median',family='temporal_smoothing',implementation='baselines/classical.py::predict',description='原读数前后各一窗的移动中位数'))
    catalog.append(dict(method='original',family='frozen_backend_baseline',implementation='inputs/base/legacy_signal.py; frozen source.csv::hr',description='报告中固定POS后端的原读数，按原Qd保留窗计分'))
    return result,catalog
