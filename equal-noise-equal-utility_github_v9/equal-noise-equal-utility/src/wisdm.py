"""WISDM Smartphone and Smartwatch loader: 51 users, 18 activities, four streams (phone/watch accel/gyro), 20 Hz.
Devices have separate clocks, so streams of one (user, activity) recording are aligned by sample index from the
start of the recording and truncated to the shortest one."""
import glob, os, numpy as np, pandas as pd
WIN = 128
FS = 20.0   # WISDM sampling rate (Hz): the spectral bands of the features depend on it
STREAMS = [("PACC", "phone", "accel"), ("PGYR", "phone", "gyro"), ("WACC", "watch", "accel"), ("WGYR", "watch", "gyro")]

def load_wisdm(root="../data/wisdm/raw"):
    data = {}
    for name, dev, sen in STREAMS:
        for f in sorted(glob.glob(os.path.join(root, dev, sen, "data_*.txt"))):
            d = pd.read_csv(f, header=None, names=["u", "a", "t", "x", "y", "z"], lineterminator="\n")
            d["z"] = d.z.astype(str).str.rstrip(";\r").astype(float)
            for (u, a), g in d.groupby(["u", "a"]):
                g = g.drop_duplicates("t").sort_values("t")
                data.setdefault((int(u), a), {})[name] = g[["x", "y", "z"]].values.astype(np.float32)
    X, rows, seg = [], [], 0
    for (u, a), s in sorted(data.items()):
        if len(s) < 4: continue
        n = min(len(v) for v in s.values()); k = n // WIN
        if k < 4: continue
        Z = np.concatenate([s[name][:k * WIN] for name, _, _ in STREAMS], 1)
        for i in range(k):
            X.append(Z[i * WIN:(i + 1) * WIN]); rows.append((u, a, seg, i, k, 0))
        seg += 1
    meta = pd.DataFrame(rows, columns=["subject", "activity", "seg", "idx", "seg_len", "overlap"])
    sensors = {name: [3 * j, 3 * j + 1, 3 * j + 2] for j, (name, _, _) in enumerate(STREAMS)}
    return np.stack(X), meta, sensors, []
