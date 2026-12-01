"""公平性补充 2：把同一套候选判决层应用于 POS / ICA / PBV。

目的
----
回答"判决层的收益是否与投影无关"：候选池、155 维特征、按人隔离 fold、
HGB 超参、CRD 判决条件、倍频补救规则全部固定，唯一变化是"当前读数"
（底座）分别取 POS(original)、ICA_direct、PBV_direct。

若 ICA/PBV 在判决后显著改善且收益量级可复现，则说明本文方法不是
"POS 上的技巧"，而是与投影无关的通用判决框架。

自检：POS 分支应复现 v1 的 CRD_previous（MCD 60+ 约 1.630）。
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
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

from peak_correction import read_rate  # noqa: E402
from age_audit import summarize  # noqa: E402
from color_bank import records  # noqa: E402

OUT = ROOT / 'results' / 'decision_extension'

HGB = dict(max_iter=120, max_leaf_nodes=15, min_samples_leaf=30,
           l2_regularization=10, learning_rate=0.05, random_state=8113,
           early_stopping=False)


def harmonic_generic(frame, powers, pending):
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


def fit_weights_sub(sub):
    """与 src/candidate_learning.py::fit_weights 完全一致，但在训练子集内统计。"""
    counts = sub.groupby('uid').uid.transform('size')
    windows = sub[['uid', 'person']].drop_duplicates().groupby('person').size()
    persons = sub[['source', 'person']].drop_duplicates().groupby('source').size()
    w = 1 / (counts * sub.person.map(windows) * sub.source.map(persons))
    return (w / w.mean()).to_numpy()


def fit_oof(x, y, cand, fold, valid, n_fold=5):
    pred = np.full(len(y), np.nan)
    for f in range(n_fold):
        tr = valid & (fold != f)
        te = fold == f
        if tr.sum() < 50 or te.sum() == 0:
            continue
        w = fit_weights_sub(cand.loc[tr])
        m = HistGradientBoostingRegressor(**HGB).fit(x[tr], y[tr], sample_weight=w)
        pred[te] = m.predict(x[te])
    return pred


def rebase_features(x, cand, base_vals):
    """把 4 个依赖底座读数的特征改成基于新底座（见 src/candidate_features.py:49-50）。"""
    x2 = x.copy()
    h = cand.candidate.to_numpy(dtype=float)
    b = np.asarray(base_vals, dtype=float)
    x2[:, 0] = np.abs(h - b)
    x2[:, 1] = np.abs(h - b) / np.maximum(b, 1)
    x2[:, 3] = np.minimum(np.abs(h - b / 2), np.abs(h - 2 * b))
    x2[:, 4] = (np.abs(h - b) < 1e-7).astype(float)
    return x2


def crd_decide(cand, orig_map, pb, pe):
    """CRD 判决：|cand-orig|>3 且 benefit>=1 且 error<error(orig)，取 error 最小。"""
    out = {}
    for uid, g in cand.groupby('uid', sort=False):
        idx = g.index.to_numpy()
        orig_hr = float(orig_map.get(uid, g['original'].iloc[0]))
        dist = np.abs(g.candidate.to_numpy() - orig_hr)
        o_pos = int(np.argmin(dist))
        o_err = pe[idx[o_pos]]
        ok = (dist > 3) & (pb[idx] >= 1) & (pe[idx] < o_err)
        out[uid] = float(g.candidate.iloc[int(np.argmin(np.where(ok, pe[idx], np.inf)))]) if ok.any() \
            else float(g.candidate.iloc[o_pos])
    return pd.Series(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()

    frame_all = pd.read_csv(ROOT / 'results' / 'toolbox_extension' / 'toolbox_extension_windows.csv',
                            dtype={'uid': str, 'subject': str})
    pos_map = dict(zip(frame_all.uid, frame_all.hr.astype(float)))
    ica_map = dict(zip(frame_all.uid, frame_all.ICA_direct.astype(float)))
    pbv_map = dict(zip(frame_all.uid, frame_all.PBV_direct.astype(float)))
    hr_map = pos_map

    keep = ['case', 'uid', 'source', 'subject', 'person', 'cohort', 'state', 'state_order',
            'start', 'duration', 'n_roi', 'input_valid', 'hr', 'sqi']
    frame = frame_all[[c for c in keep if c in frame_all.columns]].copy()

    cand = pd.read_csv(ROOT / 'inputs' / 'prior_runs' / 'candidates_v1' / 'candidates.csv',
                       dtype={'uid': str, 'subject': str})
    x = np.load(ROOT / 'inputs' / 'prior_runs' / 'candidates_v1' / 'features.npz')['X']
    oof = pd.read_csv(ROOT / 'inputs' / 'prior_runs' / 'learning_v1' / 'candidate_oof_scores.csv',
                      dtype={'uid': str, 'subject': str})
    assert len(cand) == len(x) == len(oof)
    cand['fold'] = oof['fold'].to_numpy()
    cand['person'] = oof['person'].to_numpy()
    cand['source'] = oof['source'].to_numpy()

    refs = pd.concat([pd.read_csv(ROOT / 'inputs' / 'base' / 'reference.csv', dtype={'uid': str}),
                      pd.read_csv(ROOT / 'inputs' / 'former_holdout7' / 'reference.csv', dtype={'uid': str})])
    cand['ref'] = cand.uid.map(dict(zip(refs.uid, refs.reference)))

    fold = cand.fold.to_numpy()
    refv = cand.ref.to_numpy(dtype=float)
    valid = np.isfinite(refv)
    cand_v = cand.candidate.to_numpy(dtype=float)

    power_by_uid = {}
    for r, _t, _x, _v, native in records():
        power_by_uid[str(r['uid'])] = native
    powers = [(power_by_uid[str(u)],) for u in frame.uid]

    bases = {'POS': pos_map, 'ICA': ica_map, 'PBV': pbv_map}
    # summarize 需要 original 作为逐人基线
    pred = pd.DataFrame({'uid': frame.uid, 'original': frame.hr.astype(float)})
    audit = {}
    for name, mp in bases.items():
        orig = cand.uid.map(mp).fillna(pd.Series(cand.original)).to_numpy(dtype=float)
        xb = rebase_features(x, cand, orig)
        if name == 'POS':
            # 自检：POS 底座的修正特征应与缓存特征一致
            assert np.max(np.abs(xb - x)) < 1e-9, 'POS rebase 不一致'
        benefit = np.minimum(np.abs(orig - refv), 30) - np.minimum(np.abs(cand_v - refv), 30)
        error = np.minimum(np.abs(cand_v - refv), 30)
        pb = fit_oof(xb, benefit, cand, fold, valid)
        pe = fit_oof(xb, error, cand, fold, valid)

        dec_s = crd_decide(cand, mp, pb, pe)
        direct = pred.uid.map(mp).fillna(pred.uid.map(hr_map)).astype(float)
        decision = pred.uid.map(dec_s).fillna(direct).astype(float)
        pred[f'{name}_direct'] = direct
        pred[f'{name}_decision'] = decision
        pred[f'{name}_decision_harmonic'] = harmonic_generic(frame, powers, decision.to_numpy(dtype=float))
        audit[name] = {'decision_change_rate': round(float(np.mean(np.abs(decision - direct) > 1e-7)), 4)}

    summary, people, decisions = summarize(frame, pred)
    summary.to_csv(OUT / 'decision_age_summary.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    people.to_csv(OUT / 'decision_per_person.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    decisions.to_csv(OUT / 'decision_windows.csv', index=False, encoding='utf-8-sig', float_format='%.17g')

    receipt = dict(
        base_methods=list(bases.keys()),
        columns_compared=[c for c in pred.columns if c != 'uid'],
        audit=audit,
        windows=int(len(frame)),
        elapsed_seconds=time.perf_counter() - begin,
        note='候选池/特征/fold/超参/判决条件/倍频规则全部固定，仅更换底座读数；'
             'POS 分支用于复现 v1 的 CRD_previous 作为自检。',
    )
    (OUT / 'decision_receipt.json').write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')

    print(summary.pivot(index='method', columns='group', values='macro_mae').round(3).to_string())
    print('\nbad5:')
    print(summary.pivot(index='method', columns='group', values='bad5').to_string())
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
