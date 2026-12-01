"""公平性补充：把纯信号倍频补救规则同时应用于 original / ICA / PBV。

动机
----
ICA 在本协议下呈"中位准、长尾崩"。若长尾确为倍频误选，则同一套
不依赖训练、不依赖年龄与参考的倍频补救规则，应当能显著改善 ICA，
而对本身已较准的 original 改变很小。

规则完全来自 src/region_symmetry.py::harmonic_fallback：锚点使用邻近窗
的 native POS 区域谱峰，本地支持也来自 POS 区域谱，因此对被纠正的
读数（POS/ICA/PBV）保持中立，构成同规则同口径的公平对照。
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
from peak_correction import read_rate  # noqa: E402
from age_audit import summarize  # noqa: E402

OUT = ROOT / 'results' / 'fairness_extension'


def harmonic_generic(frame, powers, pending):
    """与 harmonic_fallback 同规则，但待纠正值由 pending 给出。"""
    modes = np.array([[read_rate(p) for p in a[0]] for a in powers])
    out = np.asarray(pending, dtype=float).copy()
    for i, r in frame.iterrows():
        if not r.input_valid:
            continue
        cur = out[i]
        if not np.isfinite(cur):
            continue
        near = frame[(frame.person == r.person) & (frame.state == r.state)
                     & frame.input_valid & (np.abs(frame.start - r.start) <= 40)].index
        near = near[near != i]
        vals, origins = [], []
        for j in near:
            for h in modes[j]:
                if np.isfinite(h):
                    vals.append(h)
                    origins.append(j)
        if not vals:
            continue
        a = np.median(vals)
        support = np.abs(np.array(vals) - a) <= 6
        if support.mean() < .5 or len(set(np.array(origins)[support])) < 2 or abs(cur - a) <= 6:
            continue
        for alias in [cur / 2, 2 * cur]:
            if 42 <= alias <= 180 and abs(alias - a) <= 6 and np.sum(np.abs(modes[i] - alias) <= 6) >= 2:
                out[i] = alias
                break
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()

    frame = pd.read_csv(ROOT / 'results' / 'toolbox_extension' / 'toolbox_extension_windows.csv',
                        dtype={'uid': str, 'subject': str})
    # summarize 内部会自行 merge 参考，且 pred 含 original，去掉同名/同义列避免重名
    # 只保留原始窗表列；参考、年龄、预测列后续单独处理
    ica_vals = frame['ICA_direct'].astype(float)
    pbv_vals = frame['PBV_direct'].astype(float)
    hr_vals = frame['hr'].astype(float)
    keep = ['case', 'uid', 'source', 'subject', 'person', 'cohort', 'state', 'state_order',
            'start', 'duration', 'n_roi', 'input_valid', 'hr', 'sqi']
    frame = frame[[c for c in keep if c in frame.columns]]
    power_by_uid = {}
    for r, _t, _x, _v, native in records():
        power_by_uid[str(r['uid'])] = native
    powers = [(power_by_uid[str(u)],) for u in frame.uid]

    pred = pd.DataFrame({'uid': frame.uid, 'original': hr_vals})
    pred['ICA_direct'] = ica_vals
    pred['PBV_direct'] = pbv_vals
    pred['ICA_harmonic'] = harmonic_generic(frame, powers, ica_vals)
    pred['PBV_harmonic'] = harmonic_generic(frame, powers, pbv_vals)
    # 对照：original + 同一倍频规则（应与 v1 的 baseline_refit_harmonic 一致）
    pred['original_harmonic'] = harmonic_generic(frame, powers, hr_vals)

    summary, people, decisions = summarize(frame, pred)
    summary.to_csv(OUT / 'fairness_age_summary.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    decisions.to_csv(OUT / 'fairness_windows.csv', index=False, encoding='utf-8-sig', float_format='%.17g')

    receipt = dict(
        rule='src/region_symmetry.py::harmonic_fallback 同规则泛化',
        methods=list(pred.columns[1:]),
        windows=int(len(frame)),
        elapsed_seconds=time.perf_counter() - begin,
        note='同一纯信号规则应用于 original/ICA/PBV，构成公平对照；不涉及训练与参考。',
    )
    (OUT / 'fairness_receipt.json').write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')

    show = summary.pivot(index='method', columns='group', values='macro_mae')
    print(show.round(3).to_string())
    print('\nbad5:')
    print(summary.pivot(index='method', columns='group', values='bad5').to_string())
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
