# src/metrics.py
from __future__ import annotations
import json
import numpy as np
from typing import Dict, List, Tuple, Optional

def amp_spectrum(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """单边FFT幅值谱（µV）"""
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    f = np.fft.rfftfreq(N, d=1.0/fs)
    A = 2.0 * np.abs(np.fft.rfft(x)) / N
    A[0] /= 2.0
    return f, A

def peak_at(freqs: np.ndarray, amps: np.ndarray, f0: float) -> Tuple[float, float]:
    """取最接近f0的频点及其幅值"""
    i = int(np.argmin(np.abs(freqs - f0)))
    return float(freqs[i]), float(amps[i])

def square_harmonics(f_sq: float, f_max: float = 200.0) -> List[float]:
    """方波奇次谐波列表：f, 3f, 5f... <= f_max"""
    hs = []
    k = 1
    while True:
        fh = k * f_sq
        if fh > f_max:
            break
        hs.append(fh)
        k += 2
    return hs

def classify_harmonics(harmonics: List[float], f_pli: float, guard: float = 1.0):
    """把方波谐波分为“非重叠”和“与工频重叠(±guard Hz)”两类"""
    non_overlap, overlap = [], []
    for fh in harmonics:
        if abs(fh - f_pli) <= guard:
            overlap.append(fh)
        else:
            non_overlap.append(fh)
    return non_overlap, overlap

def retention_by_amp(
    freqs: np.ndarray, A_before: np.ndarray, A_after: np.ndarray,
    f_list: List[float]
) -> Dict[str, float]:
    """按幅值计算保留率；返回总和比和逐频点结果"""
    before_vals, after_vals = [], []
    per = {}
    for f0 in f_list:
        _, ab = peak_at(freqs, A_before, f0)
        _, aa = peak_at(freqs, A_after, f0)
        before_vals.append(ab)
        after_vals.append(aa)
        per[f"{f0:g}Hz"] = {
            "before_uV": ab,
            "after_uV": aa,
            "ratio_pct": (aa / ab * 100.0) if ab > 1e-12 else np.nan,
        }
    sum_b = float(np.sum(before_vals))
    sum_a = float(np.sum(after_vals))
    total_ratio = (sum_a / sum_b * 100.0) if sum_b > 1e-12 else np.nan
    return {"total_amp_retention_pct": total_ratio, "per_freq": per}

def retention_by_energy(
    freqs: np.ndarray, A_before: np.ndarray, A_after: np.ndarray,
    f_list: List[float]
) -> float:
    """按幅值平方和（能量近似）计算保留率"""
    eb = ea = 0.0
    for f0 in f_list:
        _, ab = peak_at(freqs, A_before, f0)
        _, aa = peak_at(freqs, A_after, f0)
        eb += ab ** 2
        ea += aa ** 2
    return (ea / eb * 100.0) if eb > 1e-12 else np.nan

def waveform_metrics(clean: np.ndarray, processed: np.ndarray) -> Dict[str, float]:
    """波形失真指标：相关系数、RMSE、峰峰值误差"""
    c = np.asarray(clean, dtype=np.float64)
    p = np.asarray(processed, dtype=np.float64)
    n = min(len(c), len(p))
    c, p = c[:n], p[:n]

    corr = float(np.corrcoef(c, p)[0, 1]) if np.std(c) > 1e-12 and np.std(p) > 1e-12 else np.nan
    rmse = float(np.sqrt(np.mean((c - p) ** 2)))
    pp_c = float(np.ptp(c))
    pp_p = float(np.ptp(p))
    pp_err_pct = float((pp_p - pp_c) / pp_c * 100.0) if pp_c > 1e-12 else np.nan
    return {
        "corr": corr,
        "rmse_uV": rmse,
        "pp_clean_uV": pp_c,
        "pp_proc_uV": pp_p,
        "pp_error_pct": pp_err_pct,
    }

def pli_suppression_db(
    freqs: np.ndarray,
    A_raw: np.ndarray,
    A_proc: np.ndarray,
    f_pli: float,
    A_pli_only: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    工频抑制比。
    - raw_pli_amp: 原始信号在f_pli处幅值（含方波重叠谐波）
    - proc_pli_amp: 处理后f_pli处幅值
    - suppression_db = 20*log10(raw/proc)
    若提供A_pli_only（纯工频干扰谱），可额外算干扰残留比。
    """
    _, a_raw = peak_at(freqs, A_raw, f_pli)
    _, a_proc = peak_at(freqs, A_proc, f_pli)
    supp_db = 20.0 * np.log10(a_raw / a_proc) if a_proc > 1e-12 else np.inf
    out = {
        "raw_pli_amp_uV": a_raw,
        "proc_pli_amp_uV": a_proc,
        "suppression_db": supp_db,
    }
    if A_pli_only is not None:
        _, a_pli = peak_at(freqs, A_pli_only, f_pli)
        out["pli_only_amp_uV"] = a_pli
        out["proc_vs_pli_only_ratio"] = (a_proc / a_pli) if a_pli > 1e-12 else np.nan
    return out

def evaluate_case(
    signal_raw: np.ndarray,
    signal_proc: np.ndarray,
    clean_square: np.ndarray,
    pli_only: np.ndarray,
    fs: float,
    f_sq: float,
    f_pli: float,
    f_max: float = 200.0,
    guard_hz: float = 1.0,
) -> Dict:
    """对单个case计算全部指标"""
    f, A_raw = amp_spectrum(signal_raw, fs)
    _, A_proc = amp_spectrum(signal_proc, fs)
    _, A_clean = amp_spectrum(clean_square, fs)
    _, A_pli = amp_spectrum(pli_only, fs)

    harmonics = square_harmonics(f_sq, f_max=f_max)
    non_ov, ov = classify_harmonics(harmonics, f_pli, guard=guard_hz)

    # 以“含干扰原始信号”为before，处理信号为after
    ret_non = retention_by_amp(f, A_raw, A_proc, non_ov)
    ret_non_energy = retention_by_energy(f, A_raw, A_proc, non_ov)

    # 50Hz重叠谐波：单独看
    ret_ov = retention_by_amp(f, A_raw, A_proc, ov) if ov else {"total_amp_retention_pct": np.nan, "per_freq": {}}

    # 以clean_square为基准，看处理后对方波本身的保留（更严格）
    ret_clean_non = retention_by_amp(f, A_clean, A_proc, non_ov)
    ret_clean_ov = retention_by_amp(f, A_clean, A_proc, ov) if ov else {"total_amp_retention_pct": np.nan, "per_freq": {}}

    wm = waveform_metrics(clean_square, signal_proc)
    supp = pli_suppression_db(f, A_raw, A_proc, f_pli, A_pli)

    return {
        "f_sq": f_sq,
        "f_pli": f_pli,
        "harmonics_all": harmonics,
        "harmonics_non_overlap": non_ov,
        "harmonics_overlap": ov,
        "retention_non_overlap_vs_raw": ret_non,
        "retention_non_overlap_energy_pct": ret_non_energy,
        "retention_overlap_vs_raw": ret_ov,
        "retention_non_overlap_vs_clean": ret_clean_non,
        "retention_overlap_vs_clean": ret_clean_ov,
        "waveform": wm,
        "pli_suppression": supp,
    }