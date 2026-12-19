#!/usr/bin/env python3
"""
Shared library: MotionSense loader with trial numbers (for the cross-session protocol), the
Extra-Trees attacker / activity model, and TPR at a fixed false-positive rate.
"""
import os, re

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

import multisensor_privacy as M

SEED = 42


def et():
    return ExtraTreesClassifier(n_estimators=M.N_TREES, max_features="sqrt", min_samples_leaf=2,
                                n_jobs=-1, random_state=SEED)


def fit_pred(X, y, tr, te, classes):
    sc = StandardScaler().fit(X[tr]); m = et().fit(sc.transform(X[tr]), y[tr])
    p = m.predict_proba(sc.transform(X[te])); full = np.zeros((len(te), len(classes)))
    full[:, np.searchsorted(classes, m.classes_)] = p
    return full


def tpr_at(lab, s, f):
    fpr, tpr, _ = roc_curve(lab, s); return float(np.interp(f, fpr, tpr))


def load_ms(d):
    X, meta, sensors, attrs = M.load_motionsense(os.path.join(d, "A_DeviceMotion_data"), os.path.join(d, "data_subjects_info.csv"))
    # recover trial numbers and raw attribute values
    trials = []
    for dd in sorted(os.listdir(os.path.join(d, "A_DeviceMotion_data"))):
        import re
        m = re.match(r"([a-z]+)_(\d+)$", dd)
        if not m: continue
        for f in sorted(os.listdir(os.path.join(d, "A_DeviceMotion_data", dd))):
            if re.match(r"sub_(\d+)\.csv$", f): trials.append(int(m.group(2)))
    meta["trial"] = np.array(trials)[meta.seg.values]
    info = pd.read_csv(os.path.join(d, "data_subjects_info.csv")); info.columns = [c.strip().lstrip("﻿") for c in info.columns]
    info = info.set_index("code")
    for c in ["weight", "height", "age"]:
        meta[c + "_raw"] = info.loc[meta.subject.values, c].values
    return X, meta, sensors, attrs
