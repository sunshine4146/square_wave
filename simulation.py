import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, fft, fftpack
from scipy.signal import iirnotch, filtfilt, square

## ---------- 参数 ---------- ##
sf = 500
T = 30.0
square_wave_freq = 1.0
square_wave_amp = 50.0
powerline_interference_freq = 50.0
powerline_interference_amp = 10.0
t = np.arange(0,T,1/sf)
n = len(t)

# ===== 1) 10 Hz 方波，±50 µV =====
# scipy.signal.square 输出 ±1，乘 amp_sq 得 ±50 µV
square_wave = square_wave_amp * signal.square(2 * np.pi * square_wave_freq * t, duty=0.5)

# ===== 2) 50 Hz 工频，±10 µV =====
pli_wave = powerline_interference_amp * np.sin(2 * np.pi * powerline_interference_freq * t)

# ===== 3) 叠加 =====
sig = square_wave + pli_wave

# ===== 4) 50Hz iirnotch 滤波 =====
Q = 50.0
b, a = iirnotch(powerline_interference_freq/(sf/2), Q)
sig_notch = filtfilt(b, a, sig)
square_notch = filtfilt(b, a, square_wave)  # 看陷波对方波本身的误伤

# ===== 画图：时域前0.3s + 频谱 =====
fig, axs = plt.subplots(4, 1, figsize=(12, 9))

# 前 0.3 s 看波形细节
mask = t <= 0.3
axs[0].plot(t[mask], square_wave[mask], label="10 Hz square (±50 µV)", lw=1.2)
axs[0].plot(t[mask], sig[mask], label="square + 50 Hz (±10 µV)", lw=1.0, alpha=0.8)
axs[0].set_xlabel("Time (s)")
axs[0].set_ylabel("Amplitude (µV)")
axs[0].set_title("Time domain (first 0.3 s)")
axs[0].legend()
axs[0].grid(True, alpha=0.3)

# 全 15 s
axs[1].plot(t, sig, lw=0.6)
axs[1].set_xlabel("Time (s)")
axs[1].set_ylabel("Amplitude (µV)")
axs[1].set_title("Full 15 s waveform")
axs[1].grid(True, alpha=0.3)

# 频谱（Welch 或 FFT）
freqs = np.fft.rfftfreq(len(sig), 1/sf)
amp = 2 * np.abs(np.fft.rfft(sig)) / len(sig)
axs[2].plot(freqs, amp + 1e-12)
axs[2].set_xlim(0, 250)
axs[2].set_xlabel("Frequency (Hz)")
axs[2].set_ylabel("Amplitude (µV)")
axs[2].set_title("Spectrum")
axs[2].grid(True, alpha=0.3)

freqs = np.fft.rfftfreq(len(square_wave), 1/sf)
amp = 2 * np.abs(np.fft.rfft(square_wave)) / len(square_wave)
axs[3].plot(freqs, amp + 1e-12)
axs[3].set_xlim(0, 250)
axs[3].set_xlabel("Frequency (Hz)")
axs[3].set_ylabel("Amplitude (µV)")
axs[3].set_title("Spectrum")
axs[3].grid(True, alpha=0.3)

plt.tight_layout()
# plt.savefig("data/synthetic/square10Hz_50Hz.png", dpi=150)
plt.show()

# ===== 打印基本检查 =====
print("fs =", sf, "Hz, n =", n, "samples, duration =", n/sf, "s")
print("IIR Notch Quality = ", Q)
print("square pp =", np.ptp(square_wave), "µV (期望 100)")
print("pli pp =", np.ptp(pli_wave), "µV (期望 20)")
print("combined pp =", np.ptp(sig), "µV")

# ===== 3. FFT 幅值谱 =====
def amp_spectrum(x):
    N = len(x)
    f = np.fft.rfftfreq(N, 1/sf)
    A = 2 * np.abs(np.fft.rfft(x)) / N
    A[0] /= 2
    return f, A

f, A_sig = amp_spectrum(sig)
_, A_notch = amp_spectrum(sig_notch)
_, A_sq = amp_spectrum(square_wave)
_, A_sq_notch = amp_spectrum(square_notch)

def peak(freqs, amps, f0):
    i = np.argmin(np.abs(freqs - f0))
    return freqs[i], amps[i]

# ===== 4. 50 Hz 幅值对比 =====
f50, a50_before = peak(f, A_sig, 50)
_, a50_after = peak(f, A_notch, 50)
_, a50_sq = peak(f, A_sq, 50)
_, a50_sq_notch = peak(f, A_sq_notch, 50)

print(f"50 Hz 前(含工频+方波5次谐波): {a50_before:.3f} µV")
print(f"50 Hz 后(陷波后):            {a50_after:.3f} µV")
print(f"方波自身50Hz谐波 前:         {a50_sq:.3f} µV")
print(f"方波自身50Hz谐波 后:         {a50_sq_notch:.3f} µV")

# ===== 5. 方波谐波保留率 =====
# 取方波非50Hz奇次谐波：10,30,70,90,110,130...（排除50Hz及其2倍频附近）
harmonics = [10, 30, 70, 90, 110, 130, 150, 170, 190]
before_vals = []
after_vals = []
for h in harmonics:
    _, ab = peak(f, A_sig, h)
    _, aa = peak(f, A_notch, h)
    before_vals.append(ab)
    after_vals.append(aa)

# 保留率：处理后方波谐波总幅值 / 处理前
retention_non50 = np.sum(after_vals) / np.sum(before_vals) * 100
# 只看 50 Hz 这一根方波谐波
retention_50 = a50_sq_notch / a50_sq * 100
# 以 clean_square 为基准：陷波后方波总谐波保留率（排除50Hz）
# 用非50Hz谐波能量比更稳
energy_before = np.sum(np.array(before_vals)**2)
energy_after = np.sum(np.array(after_vals)**2)
retention_energy = energy_after / energy_before * 100

print("\n方波非50Hz奇次谐波幅值对比:")
for h, ab, aa in zip(harmonics, before_vals, after_vals):
    print(f"  {h:3d} Hz: before={ab:7.3f}  after={aa:7.3f}  ratio={aa/ab*100:6.2f}%")

print(f"\n非50Hz方波谐波 幅值保留率: {retention_non50:.2f}%")
print(f"非50Hz方波谐波 能量保留率: {retention_energy:.2f}%")
print(f"50 Hz 方波谐波 保留率:     {retention_50:.2f}%")

# ===== 6. 画图 =====
plt.figure(figsize=(12,8))
plt.subplot(121)
plt.plot(f, A_sig, label="before notch", lw=0.8)
plt.xlim(0, 160)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude (µV)")
plt.legend()
plt.grid(alpha=0.3)
plt.subplot(122)
plt.plot(f, A_notch, label="after notch", lw=0.8, alpha=0.8)
plt.xlim(0, 160)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude (µV)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 波形对比（前0.3s）
mask = t <= 20
plt.figure(figsize=(12,4))
plt.plot(t[mask], sig[mask], label="before notch", lw=1)
plt.plot(t[mask], sig_notch[mask], label="after notch", lw=1)
plt.xlabel("Time (s)"); plt.ylabel("µV")
plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
