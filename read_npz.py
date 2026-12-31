import json
import numpy as np
from metrics_analysis import evaluate_case

path = "data/synthetic/task1_dataset/sq10Hz_amp100uV_pli50Hz_amp10uV_id000.npz"
d = np.load(path, allow_pickle=True)
sig = d["signal"]
clean = d["clean_square"]
pli = d["pli"]
fs = float(d["fs"])
meta = json.loads(str(d["meta_json"]))

# 假设 signal_proc 是某种滤波后的信号，这里先用 raw 占位
signal_proc = sig

res = evaluate_case(
    signal_raw=sig,
    signal_proc=signal_proc,
    clean_square=clean,
    pli_only=pli,
    fs=fs,
    f_sq=meta["square_freq_hz"],
    f_pli=meta["pli_freq_hz"],
    f_max=200.0,
    guard_hz=1.0,
)
print(json.dumps(res, ensure_ascii=False, indent=2))