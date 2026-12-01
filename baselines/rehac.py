"""从区域RGB和原POS区域谱重算前版REHAC，不读当前参照作决策。

REHAC是本项目的旧规则，不是外部论文原作者方法。其CHROM/GREEN证据
使用历史GLS谱，不能用color_bank的FFT谱静默替代。
本数据起点固定间隔20秒，±40秒等价于历史前后各两个计划窗口；
未来若起点不规则，需先明确窗口位置与秒数邻域的协议差别。
"""
from pathlib import Path
import numpy as np,pandas as pd
from color_bank import records
from frozen_auxiliary import witness
from features import gls_regions,pool
from peak_correction import read_rate
from relative_alias_correction import policy

def predict(frame,root):
    powers=[];modes=[];uids=[]
    for i,(r,t,rgb,valid,native) in enumerate(records()):
        grid,chrom,green=witness(t,rgb,valid)
        powers.append([pool(gls_regions(grid,chrom)),pool(gls_regions(grid,green))])
        modes.append([read_rate(p) for p in native]);uids.append(r['uid'])
        if i%100==0:print('REHAC GLS witness',i,flush=True)
    assert list(frame.uid)==uids
    powers=np.asarray(powers);modes=np.asarray(modes);context=frame[['uid','person','state','start','input_valid']].copy()
    for j in range(3):context['roi'+str(j)]=modes[:,j]
    for i,r in frame.iterrows():
        near=frame[(frame.person==r.person)&(frame.state==r.state)&frame.input_valid&(abs(frame.start-r.start)<=40)].index
        near=near[near!=i];values=[];origins=[]
        for j in near:
            for h in modes[j]:
                if np.isfinite(h):values.append(h);origins.append(j)
        if values:
            anchor=float(np.median(values));support=abs(np.asarray(values)-anchor)<=6
            fraction=float(support.mean());windows=len(set(np.asarray(origins)[support]))
        else:anchor=np.nan;fraction=0.;windows=0
        context.loc[i,['anchor','anchor_fraction','anchor_windows']]=[anchor,fraction,windows]
    # 与源端历史缓存核对，明确执行的是相同旧算法，而非读入旧预测充当运行。
    old=np.concatenate([np.load(root/'inputs/legacy_rehac_gls_spectra.npz')['power'],
        np.load(root/'inputs/former_holdout7/waveforms_and_spectra.npz')['color_power']])
    assert np.allclose(powers,old,atol=1e-8,rtol=1e-8,equal_nan=True),'REHAC GLS spectra differ'
    oldctx=pd.concat([pd.read_csv(root/'inputs/legacy_context.csv'),pd.read_csv(root/'inputs/former_holdout7/source.csv')],ignore_index=True).set_index('uid')
    errors={}
    for col in ['roi0','roi1','roi2','anchor','anchor_fraction','anchor_windows']:
        a=context[col].to_numpy();b=context.uid.map(oldctx[col]).to_numpy()
        assert np.allclose(a,b,atol=1e-7,rtol=1e-7,equal_nan=True),col
        errors[col]=float(np.nanmax(abs(a-b)))
    out=frame.hr.to_numpy().copy();events=[]
    for i,r in frame.iterrows():
        c=context.loc[i];cp,gp=powers[i]
        if r.input_valid and np.isfinite(cp).all() and np.isfinite(gp).all():
            out[i],reason=policy(r.hr,c.anchor,c.anchor_fraction,c.anchor_windows,modes[i],cp,gp)
        else:reason='invalid_input_retains_original'
        if np.isfinite(out[i]) and abs(out[i]-r.hr)>1e-7:events.append(dict(uid=r.uid,original=r.hr,corrected=out[i],reason=reason))
    return out,context,pd.DataFrame(events),dict(gls_spectra_recomputed=True,reference_read_for_decision=False,context_max_difference=errors)
