#!/usr/bin/env python3
"""
Reference check for the equal-utility LDP comparison.

The main runs (dp_defense5.py) compare the fused release with the most identifiable single sensor.
A designer who needs utility might instead pick the most useful sensor, or any other sensor.
This script applies the same per-window LDP mechanism (8 principal components, clipping at the
median norm, analytic Gaussian mechanism, delta = 1e-5, seeds 100-104) to EVERY single sensor and
records re-identification top-1 and activity macro-F1. Membership inference is not repeated.

Usage:  python dp_all_single.py MotionSense|MHEALTH|UCI-HAR
Output: ../results/dp_allsingle_<dataset>.csv
"""
import sys, time
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.decomposition import PCA
import multisensor_privacy as M
import revision as R
import dp_defense as D

SEEDS = [100, 101, 102, 103, 104]


def main(name):
    t0 = time.time()
    if name == "MotionSense": X, meta, sensors, attrs = R.load_ms("../data")
    elif name == "MHEALTH": X, meta, sensors, attrs = M.load_mhealth("../data/MHEALTHDATASET")
    else: X, meta, sensors, attrs = M.load_ucihar("../data/UCI HAR Dataset")
    S = list(sensors); F = {s: M.sensor_features(X, sensors[s]) for s in S}
    sp = M.Splits(meta, attrs); u = meta.subject.values; a = meta.activity.values; ac = np.unique(a)
    rows = []
    for s in S:
        tr0 = sp.reid_tr
        mu, sdv = F[s][tr0].mean(0), F[s][tr0].std(0) + 1e-8
        Z = (F[s] - mu) / sdv
        Z = PCA(D.KPC, random_state=42).fit(Z[tr0]).transform(Z)
        nrm = np.linalg.norm(Z, axis=1, keepdims=True); C = float(np.median(nrm[tr0]))
        Xc = Z * np.minimum(1, C / (nrm + 1e-12)); Delta = 2 * C
        for eps in D.EPS:
            sig = 0.0 if np.isinf(eps) else D.analytic_sigma(eps, D.DELTA, Delta)
            for sd in (SEEDS if sig > 0 else SEEDS[:1]):
                Xn = Xc + np.random.RandomState(sd).normal(0, sig, Xc.shape) if sig > 0 else Xc
                m = D.et().fit(Xn[sp.reid_tr], u[sp.reid_tr])
                top1 = float((m.predict(Xn[sp.reid_te]) == u[sp.reid_te]).mean())
                oof = np.zeros((len(meta), len(ac)))
                for tr, te in sp.folds: oof[te] = D.proba(D.et().fit(Xn[tr], a[tr]), Xn[te], ac)
                f1 = float(f1_score(a, ac[oof.argmax(1)], average="macro"))
                rows.append(dict(dataset=name, config=s, eps=eps, sigma=sig, seed=sd, top1=top1, f1=f1))
                print(name, s, eps, sd, round(top1, 3), round(f1, 3), f"{time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(f"../results/dp_allsingle_{name}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
