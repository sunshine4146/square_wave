# scripts/make_dataset.py
import os
import json
import numpy as np
from scipy import signal

# ===== 全局参数 =====
FS = 500.0
DURATION = 30.0          # 每段30秒，便于FFT分辨率
OUT_DIR = "data/synthetic/task1_dataset"

# 方波参数
SQ_FREQS = [1.0, 10.0]           # Hz
SQ_AMPS = [25.0, 100.0]          # ±µV

# 50Hz 工频干扰参数
PLI_FREQS = [50.0]   # Hz（含±0.5Hz偏移）
PLI_AMPS = [10.0, 50.0, 100.0, 200.0]  # ±µV

# 可选附加：100/150Hz 谐波干扰、白噪声
ADD_HARMONIC_NOISE = False
HARMONIC_AMPS = [10.0, 10.0]     # 100Hz, 150Hz ±µV
WHITE_NOISE_STD = 0.0            # 先设0，需要时改

# 方波占空比
DUTY = 0.5


def generate_square(freq, amp, fs, duration):
    t = np.arange(0, duration, 1.0 / fs)
    sq = amp * signal.square(2 * np.pi * freq * t, duty=DUTY)
    return t, sq


def generate_pli(freq, amp, fs, duration):
    t = np.arange(0, duration, 1.0 / fs)
    pli = amp * np.sin(2 * np.pi * freq * t)
    return t, pli


def generate_harmonics_noise(fs, duration, amps=(10.0, 10.0)):
    t = np.arange(0, duration, 1.0 / fs)
    h100 = amps[0] * np.sin(2 * np.pi * 100.0 * t)
    h150 = amps[1] * np.sin(2 * np.pi * 150.0 * t)
    return t, h100, h150


def build_one(sq_f, sq_a, pli_f, pli_a, add_harm=True, noise_std=0.0):
    t, sq = generate_square(sq_f, sq_a, FS, DURATION)
    _, pli = generate_pli(pli_f, pli_a, FS, DURATION)
    sig = sq + pli

    h100 = h150 = None
    if add_harm:
        _, h100, h150 = generate_harmonics_noise(FS, DURATION, HARMONIC_AMPS)
        sig = sig + h100 + h150

    if noise_std > 0:
        rng = np.random.default_rng(0)
        sig = sig + rng.normal(0, noise_std, size=sig.shape)

    meta = {
        "fs": FS,
        "duration_sec": DURATION,
        "n_samples": len(t),
        "square_freq_hz": sq_f,
        "square_amp_uV": sq_a,
        "square_duty": DUTY,
        "pli_freq_hz": pli_f,
        "pli_amp_uV": pli_a,
        "add_harmonic_noise": add_harm,
        "harmonic_amps_uV": HARMONIC_AMPS if add_harm else None,
        "white_noise_std_uV": noise_std,
        "channel": "single (ch0)",
    }
    return sig, sq, pli, meta


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    index = []

    case_id = 0
    for sq_f in SQ_FREQS:
        for sq_a in SQ_AMPS:
            for pli_f in PLI_FREQS:
                for pli_a in PLI_AMPS:
                    sig, sq, pli, meta = build_one(
                        sq_f, sq_a, pli_f, pli_a,
                        add_harm=ADD_HARMONIC_NOISE,
                        noise_std=WHITE_NOISE_STD,
                    )
                    name = (f"sq{sq_f:g}Hz_amp{sq_a:g}uV_"
                            f"pli{pli_f:g}Hz_amp{pli_a:g}uV"
                            f"_id{case_id:03d}.npz")
                    path = os.path.join(OUT_DIR, name)
                    np.savez_compressed(
                        path,
                        signal=sig.astype(np.float32),
                        clean_square=sq.astype(np.float32),
                        pli=pli.astype(np.float32),
                        fs=FS,
                        meta_json=json.dumps(meta, ensure_ascii=False),
                    )
                    index.append({"file": name, **meta})
                    case_id += 1

    # 保存索引表
    with open(os.path.join(OUT_DIR, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    print(f"生成完成: {case_id} 个文件, 目录: {OUT_DIR}")
    print(f"索引: {os.path.join(OUT_DIR, 'index.json')}")


if __name__ == "__main__":
    main()