"""把 rPPG-Toolbox 中尚未对比的无监督方法（ICA_Poh, PBV）接入同一协议，
并与已有 50 方法结果合并为一套汇总表。

设计原则
--------
1. 不改动、不重算原有 50 方法的任何数值；只追加两个新方法。
2. 新方法走完全相同的窗口选择（Qd）、参考合并、年龄分层与 bootstrap 口径。
3. 输入仅用区域 RGB 与冻结缓存，不重开原始人脸视频，不读取额外参考。

运行
----
    python run_toolbox_extension.py
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'baselines'))

from color_bank import records  # noqa: E402
from toolbox_extra import spectra, METHODS  # noqa: E402
from peak_correction import read_rate  # noqa: E402
from age_audit import summarize  # noqa: E402

OUT = ROOT / 'results' / 'toolbox_extension'
BASE_RUN = ROOT / 'results' / '20261128_202400'


def fmt(frame):
    frame.to_csv


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()

    src_rows, powers = [], []
    cache = OUT / 'spectra.npz'
    for i, (r, t, x, v, _native) in enumerate(records()):
        src_rows.append(r)
        if i % 100 == 0:
            print('collect source', i, flush=True)

    frame = pd.DataFrame(src_rows)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            power = z['power']
        print('loaded cached spectra', power.shape, flush=True)
    else:
        powers = []
        for i, (r, t, x, v, _native) in enumerate(records()):
            powers.append(spectra(t, x, v))
            if i % 100 == 0:
                print('toolbox extra', i, flush=True)
        power = np.array(powers)
        np.savez_compressed(cache, power=power, methods=np.array(METHODS))
        print('spectra saved', power.shape, flush=True)

    assert power.shape[0] == len(frame)

    hr = frame.hr.to_numpy(dtype=float)
    valid = frame.input_valid.astype(bool).to_numpy()
    # summarize 需要 original 作为逐人基线，否则 delta/improved 无法计算
    pred = pd.DataFrame({'uid': frame.uid, 'original': hr})
    read_fail = {}
    for j, name in enumerate(METHODS):
        pooled = np.nanmedian(power[:, j, :, :], axis=1)
        vals = np.array([read_rate(p) for p in pooled])
        read_fail[name] = int(np.sum(valid & ~np.isfinite(vals)))
        vals = np.where(np.isfinite(vals), vals, hr)
        pred[name + '_direct'] = np.where(valid, vals, hr)

    summary, people, decisions = summarize(frame, pred)
    # original 已在主结果表中，合并时去除，避免重复
    summary_new = summary[summary.method != 'original'].reset_index(drop=True)
    people_new = people[people.method != 'original'].reset_index(drop=True)
    summary_new.to_csv(OUT / 'toolbox_methods_age_summary.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    people_new.to_csv(OUT / 'toolbox_methods_per_person.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    decisions.to_csv(OUT / 'toolbox_extension_windows.csv', index=False, encoding='utf-8-sig', float_format='%.17g')

    old_s = pd.read_csv(BASE_RUN / 'all_methods_age_summary.csv')
    old_p = pd.read_csv(BASE_RUN / 'per_person.csv')
    merged_s = pd.concat([old_s, summary_new[old_s.columns]], ignore_index=True)
    merged_p = pd.concat([old_p, people_new[old_p.columns]], ignore_index=True)
    merged_s.to_csv(OUT / 'all_methods_age_summary_plus_toolbox.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    merged_p.to_csv(OUT / 'per_person_plus_toolbox.csv', index=False, encoding='utf-8-sig', float_format='%.17g')

    cat = pd.read_csv(BASE_RUN / 'method_catalog.csv')
    extra = pd.DataFrame([
        dict(method='ICA_direct', family='classical_projection_toolbox',
             implementation='baselines/toolbox_extra.py; rPPG-Toolbox-main/rppg_classic.py::ICA_POH',
             description='ICA(Poh 2010, JADE 盲源分离)，各ROI谱按总量归一化后取区域中位数读峰'),
        dict(method='PBV_direct', family='classical_projection_toolbox',
             implementation='baselines/toolbox_extra.py; rPPG-Toolbox-main/rppg_classic.py::PBV',
             description='PBV(de Haan 2014, 血容量脉搏签名)，各ROI谱按总量归一化后取区域中位数读峰'),
    ])
    pd.concat([cat, extra], ignore_index=True).to_csv(
        OUT / 'method_catalog_plus_toolbox.csv', index=False, encoding='utf-8-sig')

    receipt = dict(
        new_methods=METHODS,
        windows=int(len(frame)),
        people=int(frame.person.nunique()),
        read_failures=read_fail,
        rows_in_merged_summary=int(len(merged_s)),
        methods_in_merged=int(merged_s.method.nunique()),
        base_run=str(BASE_RUN),
        input='区域RGB（witness_rgb.npz + former_holdout7/rgb），未重开原始视频',
        elapsed_seconds=time.perf_counter() - begin,
        note='仅追加 ICA/PBV，原有 50 方法数值未改动；非独立验证。',
    )
    (OUT / 'extension_receipt.json').write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')

    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    show = summary.pivot(index='method', columns='group', values='macro_mae')
    print('\n新增方法 macro-MAE（bpm）:')
    print(show.round(3).to_string())


if __name__ == '__main__':
    main()
