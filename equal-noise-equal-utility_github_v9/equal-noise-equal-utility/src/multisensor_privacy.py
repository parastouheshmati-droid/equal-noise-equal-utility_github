#!/usr/bin/env python3
"""
Shared library: dataset loaders, hand-crafted features and the evaluation splits used by every
experiment (MotionSense, MHEALTH, UCI-HAR).
"""
import itertools, os, re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

SEED = 42
WIN = 128
FS = 50.0
N_TREES = 150
NOISE_SIGMAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


# =========================================================================== #
# 1. Dataset loaders. Each returns
#    X_raw (n, 128, C), meta (DataFrame), sensors {name: [channel idx]}, attrs
#    meta columns: subject, activity, seg, idx (window index in segment),
#                  seg_len, overlap (bool) + attribute columns
# =========================================================================== #
def _segment_windows(arr, subject, activity, seg_id, rows, X, extra=None):
    n = len(arr) // WIN
    for i in range(n):
        X.append(arr[i * WIN:(i + 1) * WIN])
        r = dict(subject=subject, activity=activity, seg=seg_id, idx=i, seg_len=n)
        if extra:
            r.update(extra)
        rows.append(r)


def load_motionsense(data_dir, subjects_csv):
    info = pd.read_csv(subjects_csv)
    info.columns = [c.strip().lstrip("﻿") for c in info.columns]
    info = info.set_index("code")
    med = info[["weight", "height", "age"]].median()
    cols = {"ATT": ["attitude.roll", "attitude.pitch", "attitude.yaw"],
            "GRV": ["gravity.x", "gravity.y", "gravity.z"],
            "GYR": ["rotationRate.x", "rotationRate.y", "rotationRate.z"],
            "ACC": ["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]}
    X, rows, seg = [], [], 0
    for d in sorted(os.listdir(data_dir)):
        m = re.match(r"([a-z]+)_(\d+)$", d)
        if not m:
            continue
        for f in sorted(os.listdir(os.path.join(data_dir, d))):
            sm = re.match(r"sub_(\d+)\.csv$", f)
            if not sm:
                continue
            sub = int(sm.group(1))
            df = pd.read_csv(os.path.join(data_dir, d, f))
            arr = np.concatenate([df[c].values for c in cols.values()], 1)
            extra = dict(gender=int(info.loc[sub, "gender"]),
                         weight=int(info.loc[sub, "weight"] >= med["weight"]),
                         height=int(info.loc[sub, "height"] >= med["height"]),
                         age=int(info.loc[sub, "age"] >= med["age"]))
            _segment_windows(arr, sub, m.group(1), seg, rows, X, extra)
            seg += 1
    sensors = {k: list(range(3 * i, 3 * i + 3)) for i, k in enumerate(cols)}
    meta = pd.DataFrame(rows)
    meta["overlap"] = False
    return np.stack(X).astype(np.float32), meta, sensors, ["gender", "weight", "height", "age"]


def load_mhealth(data_dir):
    X, rows, seg = [], [], 0
    for sub in range(1, 11):
        a = np.loadtxt(os.path.join(data_dir, f"mHealth_subject{sub}.log"))
        lab = a[:, 23].astype(int)
        # contiguous runs of the same non-null label = recording segments
        change = np.r_[0, np.where(np.diff(lab) != 0)[0] + 1, len(lab)]
        for s, e in zip(change[:-1], change[1:]):
            if lab[s] == 0 or e - s < WIN:
                continue
            _segment_windows(a[s:e, :23], sub, int(lab[s]), seg, rows, X)
            seg += 1
    sensors = {"CHEST": [0, 1, 2], "ECG": [3, 4],
               "ANKLE": list(range(5, 14)), "WRIST": list(range(14, 23))}
    meta = pd.DataFrame(rows)
    meta["overlap"] = False
    return np.stack(X).astype(np.float32), meta, sensors, []


def load_ucihar(root):
    sig = ["total_acc_x", "total_acc_y", "total_acc_z", "body_acc_x", "body_acc_y",
           "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"]
    parts = []
    for split in ["train", "test"]:
        chans = [np.loadtxt(os.path.join(root, split, "Inertial Signals", f"{s}_{split}.txt"))
                 for s in sig]
        Xs = np.stack(chans, 2)
        subj = np.loadtxt(os.path.join(root, split, f"subject_{split}.txt")).astype(int)
        y = np.loadtxt(os.path.join(root, split, f"y_{split}.txt")).astype(int)
        parts.append((Xs, subj, y))
    X = np.concatenate([p[0] for p in parts]).astype(np.float32)
    subj = np.concatenate([p[1] for p in parts])
    y = np.concatenate([p[2] for p in parts])
    # consecutive windows of the same (subject, activity) in file order = a segment
    seg = np.r_[0, np.cumsum((np.diff(subj) != 0) | (np.diff(y) != 0))]
    meta = pd.DataFrame(dict(subject=subj, activity=y, seg=seg))
    meta["idx"] = meta.groupby("seg").cumcount()
    meta["seg_len"] = meta.groupby("seg")["seg"].transform("size")
    meta["overlap"] = True        # 50 % overlapping windows -> leave a gap at the split
    sensors = {"TACC": [0, 1, 2], "BACC": [3, 4, 5], "GYR": [6, 7, 8]}
    return X, meta, sensors, []


# =========================================================================== #
# 2. Features
# =========================================================================== #
def channel_features(x, fs=None):
    f = [x.mean(1), x.std(1), x.min(1), x.max(1), np.median(x, 1),
         np.percentile(x, 10, axis=1), np.percentile(x, 90, axis=1),
         stats.skew(x, axis=1), stats.kurtosis(x, axis=1), (x ** 2).mean(1),
         np.abs(np.diff(x, axis=1)).mean(1)]
    spec = np.abs(np.fft.rfft(x - x.mean(1, keepdims=True), axis=1)) ** 2
    fr = np.fft.rfftfreq(x.shape[1], 1 / (fs or FS))
    f.append(fr[spec.argmax(1)])
    tot = spec.sum(1) + 1e-12
    for lo, hi in [(0, 2), (2, 5)]:
        f.append(spec[:, (fr >= lo) & (fr < hi)].sum(1) / tot)
    return np.nan_to_num(np.stack(f, 1))


def sensor_features(X, chans, fs=None):
    blocks = [channel_features(X[:, :, c], fs) for c in chans]
    for t in range(len(chans) // 3):                       # magnitude of each triad
        blocks.append(channel_features(np.linalg.norm(X[:, :, chans[3 * t:3 * t + 3]], axis=2), fs))
    return np.concatenate(blocks, 1)



# =========================================================================== #
# 3. Splits shared by every configuration of a dataset
# =========================================================================== #
class Splits:
    def __init__(self, meta, attrs):
        k = np.floor(0.7 * meta.seg_len).astype(int)
        gap = meta.overlap.astype(int)                      # drop one window if overlapping
        self.reid_tr = np.where(meta.idx < k - gap)[0]
        self.reid_te = np.where(meta.idx >= k)[0]
        g = meta.subject.values
        n_sub = meta.subject.nunique()
        nf = 4 if n_sub >= 20 else 5
        if attrs:
            self.folds = list(StratifiedGroupKFold(nf, shuffle=True, random_state=SEED)
                              .split(np.zeros(len(meta)), meta[attrs[0]], g))
        else:
            self.folds = list(GroupKFold(nf).split(np.zeros(len(meta)), groups=g))
        rng = np.random.RandomState(SEED)
        sub_te = meta.subject.values[self.reid_te]
        same, diff = [], []
        while len(same) < 10000 or len(diff) < 10000:
            i, j = rng.randint(0, len(self.reid_te), 2)
            if i == j:
                continue
            (same if sub_te[i] == sub_te[j] else diff).append((i, j))
        self.pairs = np.array(same[:10000] + diff[:10000])
        self.pair_lab = np.r_[np.ones(10000), np.zeros(10000)]
        n_mem = min(len(self.reid_tr), len(self.reid_te))
        self.mia_in = rng.choice(self.reid_tr, n_mem, replace=False)
        self.mia_out = rng.choice(self.reid_te, n_mem, replace=False)
