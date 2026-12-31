import mne
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scipy
import scipy.signal as signal
# src/mne_io.py
# from __future__ import annotations
from typing import Optional, Dict, Any, Tuple

# 单位 -> 到 µV 的换算系数
UNIT_TO_UV = {
    "V": 1e6,
    "mV": 1e3,
    "uV": 1.0,
    "µV": 1.0,
    "μV": 1.0,
}


def _get_channel_unit(raw: mne.io.BaseRaw, ch_idx: int) -> str:
    """尽量从 mne channel info 中取单位"""
    ch = raw.info["chs"][ch_idx]
    unit = ch.get("unit", None)
    if unit is None:
        return "uV"
    # mne 的 unit 可能是 FIFF 常量，转成可读字符串
    try:
        return mne.io.constants.FIFF.FIFF_UNIT_STRINGS.get(unit, str(unit))
    except Exception:
        print("Unknown Unit!")
        return str(unit)


def read_edf(
    path: str,
    channel: int | str = 0,
    preload: bool = True,
    target_unit: str = "uV",
    verbose: bool = False,
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """
    读取 EDF，返回单通道信号（默认 µV）、采样率、元信息。

    Parameters
    ----------
    path : EDF 文件路径
    channel : int 通道索引 或 str 通道名
    target_unit : 输出单位，默认 uV
    """
    raw = mne.io.read_raw_edf(path, preload=preload, verbose=verbose)
    data = raw.get_data()  # shape (n_ch, n_times), 单位按 raw 内部（通常 V）
    fs = float(raw.info["sfreq"])

    if isinstance(channel, str):
        ch_idx = raw.ch_names.index(channel)
    else:
        ch_idx = int(channel)

    sig = data[ch_idx].astype(np.float64)

    # 尝试获取原始单位并转 µV
    unit = _get_channel_unit(raw, ch_idx)
    factor = UNIT_TO_UV.get(unit, None)

    # MNE 内部常常已经转成 V；若单位识别失败，用幅值量级兜底并记录警告
    warnings = []
    if factor is None:
        # 常见：内部单位 V -> µV
        factor = 1e6
        warnings.append(f"未识别单位 {unit!r}，按 V->µV (1e6) 处理")
    elif unit in ("V",):
        factor = 1e6
    elif unit in ("mV",):
        factor = 1e3
    else:
        factor = 1.0

    sig_uv = sig * factor

    meta = {
        "path": path,
        "fs": fs,
        "n_channels": len(raw.ch_names),
        "ch_names": list(raw.ch_names),
        "used_channel_index": ch_idx,
        "used_channel_name": raw.ch_names[ch_idx],
        "raw_unit_detected": unit,
        "output_unit": "uV",
        "unit_factor_applied": factor,
        "n_samples": sig_uv.shape[0],
        "duration_sec": sig_uv.shape[0] / fs,
        "warnings": warnings,
    }
    return sig_uv, fs, meta


def make_synthetic_raw(
    signal: np.ndarray,
    fs: float = 500.0,
    ch_name: str = "EEG0",
) -> mne.io.RawArray:
    """把 1D 信号包装成 MNE RawArray（单位 V），便于统一走 MNE 流程。"""
    sig_v = np.asarray(signal, dtype=np.float64).reshape(1, -1) / 1e6  # µV -> V
    info = mne.create_info([ch_name], fs, ch_types="eeg")
    raw = mne.io.RawArray(sig_v, info, verbose=False)
    return raw


def read_synthetic_npy(path: str, key: str = "signal") -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """读取合成的 npz/npy 数据。npz 需包含 signal 与 fs。"""
    if path.endswith(".npz"):
        d = np.load(path)
        sig = d[key]
        fs = float(d["fs"]) if "fs" in d else 500.0
    else:
        sig = np.load(path)
        fs = 500.0
    sig = np.asarray(sig, dtype=np.float64).ravel()
    meta = {
        "path": path,
        "fs": fs,
        "n_channels": 1,
        "used_channel_index": 0,
        "used_channel_name": "synthetic",
        "output_unit": "uV",
        "n_samples": len(sig),
        "duration_sec": len(sig) / fs,
        "warnings": [],
    }
    return sig, fs, meta


def sanity_check(sig_uv: np.ndarray, fs: float, meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    量级检查：用于判断 EDF 单位换算是否可能有问题。
    对 100µV 校准信号，pp 应约 200µV；若差 1e3/1e6 倍需人工确认。
    """
    pp = float(np.ptp(sig_uv))
    rms = float(np.sqrt(np.mean(sig_uv ** 2)))
    std = float(np.std(sig_uv))
    report = {
        "fs": fs,
        "duration_sec": len(sig_uv) / fs,
        "pp_uV": pp,
        "rms_uV": rms,
        "std_uV": std,
        "suspect_scale": bool(pp < 1e-3 or pp > 1e5),  # 明显异常量级
        "meta": meta,
    }
    return report


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("用法: python mne_io.py <file.edf> [channel_index]")
        sys.exit(1)
    ch = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    sig, fs, meta = read_edf(sys.argv[1], channel=ch)
    rep = sanity_check(sig, fs, meta)
    print("meta:", meta)
    print("sanity:", {k: v for k, v in rep.items() if k != "meta"})
    
    