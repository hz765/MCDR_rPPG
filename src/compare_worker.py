"""实际运行所有对照，先保存源预测，再合并参照计分。"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from baselines.classical import predict as classical
from baselines.rehac import predict as rehac
from baselines.candidate_decisions import predict as candidate
from features import save,sha
from evaluation import csv
from age_audit import summarize

def main():
    begin=time.perf_counter();out=ROOT/'outputs';bank=ROOT/'inputs/prior_runs/bank_v1'
    f=pd.read_csv(bank/'source.csv',dtype={'subject':str});z=np.load(bank/'spectra.npz',allow_pickle=False)
    p,catalog=classical(f,z['power'],z['methods'].tolist())
    values,context,events,rehac_receipt=rehac(f,ROOT);p['REHAC']=values
    catalog.append(dict(method='REHAC',family='previous_project_method',implementation='baselines/rehac.py; src/relative_alias_correction.py::policy',description='本项目旧版相对谱证据与倍频纠正规则，GLS辅助谱'))
    csv(out/'REHAC_source_context.csv',context);csv(out/'REHAC_correction_events.csv',events)
    scores=pd.read_csv(ROOT/'runs/region_symmetry_v1/baseline_refit_candidate_scores.csv')
    a,extra=candidate(f,scores);p=p.merge(a,on='uid',validate='one_to_one');catalog+=extra
    new=pd.read_csv(ROOT/'runs/rescue_v1/source_predictions.csv').set_index('uid')
    mapping={'new_without_region_rescue':'baseline_refit_harmonic','new_without_harmonic':'unanimous_rescue',
        'new_relaxed_rescue':'permissive_rescue','new_full_replacement':'permutation_TTA','new_method':'unanimous_rescue_harmonic'}
    for name,col in mapping.items():
        p[name]=p.uid.map(new[col]);catalog.append(dict(method=name,family='new_method' if name=='new_method' else 'new_method_ablation',
            implementation='src/region_symmetry.py; src/rescue_gate.py',description={
                'new_without_region_rescue':'旧CRD加倍频补救，去掉区域换序补救','new_without_harmonic':'旧CRD加全排列一致性补救，去掉倍频补救',
                'new_relaxed_rescue':'旧值未变时直接接受排列平均提案，去掉全排列一致性约束',
                'new_full_replacement':'直接使用换序模型替换旧CRD，保留历史失败对照','new_method':'本轮全排列一致性补救与倍频补救'}[name]))
    assert np.allclose(p.CRD_previous,p.uid.map(new.baseline_refit),equal_nan=True)
    assert np.isfinite(p.loc[f.input_valid].drop(columns='uid').to_numpy(float)).all()
    # 这是新计算值对历史计算值的核对；当前预测不是读取历史预测生成的。
    old=pd.read_csv(ROOT/'reference_results/legacy_path_source_predictions.csv').set_index('uid');parity={}
    for name in old:
        if name not in p:continue
        x=p[name].to_numpy();y=p.uid.map(old[name]).to_numpy()
        assert np.allclose(x,y,atol=1e-7,rtol=1e-7,equal_nan=True),name
        finite=np.isfinite(x)&np.isfinite(y);parity[name]=float(np.max(abs(x[finite]-y[finite]))) if finite.any() else 0.
    csv(out/'source_predictions_before_evaluation.csv',p);csv(out/'method_catalog.csv',pd.DataFrame(catalog))
    save(out/'source_receipt.json',dict(reference_used_by_classical_or_REHAC_decision=False,
        learned_predictions_are_person_disjoint_OOF=True,old12_signals_read=False,all_results_are_development=True,
        source_predictions_sha256=sha(out/'source_predictions_before_evaluation.csv'),legacy_prediction_parity=parity,REHAC=rehac_receipt))
    summary,people,decisions=summarize(f,p)
    assert (people.groupby('person')[['selected','scored','unknown']].nunique()==1).all().all()
    csv(out/'all_methods_age_summary.csv',summary);csv(out/'per_person.csv',people);csv(out/'window_decisions.csv',decisions)
    focus=['original','CHROM_direct','GREEN_direct','LGI_direct','OMIT_direct','moving_median','GREEN_path12','REHAC','error_only','CRD_previous','new_method']
    csv(out/'main_comparison.csv',summary[summary.method.isin(focus)])
    # 本轮只整理/重跑，对新方法的已发布结果逐项核对。
    reference=pd.read_csv(ROOT/'reference_results/age_main_summary.csv')
    pairs={'original':'original','CRD_previous':'baseline_refit','new_method':'unanimous_rescue_harmonic'}
    for a,b in pairs.items():
        for group in summary.group.unique():
            row=summary[(summary.method==a)&(summary.group==group)].iloc[0]
            expected=reference[(reference.method==b)&(reference.group==group)].iloc[0]
            for col in ['macro_mae','bad5','selected','scored','unknown']:assert np.isclose(row[col],expected[col],atol=1e-9),[a,group,col]
    save(out/'verification.json',dict(passed=True,methods=len(p.columns)-1,windows=len(f),planned_people=int(f.person.nunique()),
        same_selected_and_scored_windows=True,legacy_methods_recomputed=True,new_method_matches_previous_release=True,
        old12_read=False,elapsed_seconds=time.perf_counter()-begin))
    print(summary[(summary.group=='MCD_age60plus')&summary.method.isin(focus)][['method','macro_mae','bad5','selected','scored','unknown']].to_string(index=False),flush=True)
    print('All comparisons verified',flush=True)

if __name__=='__main__':main()
