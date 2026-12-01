"""rPPG-Toolbox 补充方法的频谱计算（仅新增：ICA_Poh, PBV）。

POS / CHROM / GREEN / LGI / OMIT 已由 src/color_bank.py 实现并对比过，
此处不重复。ICA(Poh 2010) 与 PBV(de Haan 2014) 是本项目此前未纳入的
两种无监督方法，直接调用 Toolbox 抽出的单文件实现 rppg_classic.py。

预处理、频带、FFT 点数、归一化方式与 color_bank.py::spectra 完全一致，
保证与其他投影方法在同一口径下比较。
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, detrend

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'rPPG-Toolbox-main'))

import rppg_classic as rc  # noqa: E402

from color_bank import FFT, FS, BIN, norm  # noqa: E402

METHODS = ['ICA', 'PBV']


def spectra(t, rgb, valid):
    """返回 (2, 3, n_bin) 归一化功率谱，轴顺序 [方法, 区域, 频率]。

    与 color_bank.py::spectra 的差异仅在于投影算法本身：
    POS/CHROM/GREEN/LGI/OMIT 换成本处的 ICA/PBV。
    """
    grid = np.arange(0, t[-1] + 1e-9, 1 / 30)
    n = len(grid)
    waves = np.full((len(METHODS), 3, n), np.nan)
    sos = butter(3, [.7, 3.], btype='bandpass', fs=30, output='sos')
    for j in range(3):
        ok = (valid[:, j] & np.isfinite(rgb[:, j]).all(axis=1) & (rgb[:, j] > 0).all(axis=1))
        if ok.mean() < .9 or ok.sum() < 30:
            continue
        raw = np.stack([np.interp(grid, t[ok], rgb[ok, j, c]) for c in range(3)], axis=1)
        for mi, name in enumerate(METHODS):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    if name == 'ICA':
                        bvp = rc.extract('ICA', raw, fs=30)
                    else:
                        bvp = rc.extract('PBV', raw)
                bvp = np.asarray(bvp, dtype=float).reshape(-1)
                if len(bvp) != n or not np.isfinite(bvp).all() or np.std(bvp) < 1e-16:
                    continue
                # 与其他方法一致：统一再经 0.7-3 Hz 带通
                waves[mi, j] = sosfiltfilt(sos, bvp)
            except Exception:
                continue
    p = np.abs(np.fft.rfft(detrend(np.nan_to_num(waves), axis=-1) * np.hanning(n), FFT, axis=-1)[..., BIN]) ** 2
    p[~np.isfinite(waves).all(axis=-1)] = np.nan
    return norm(p)
