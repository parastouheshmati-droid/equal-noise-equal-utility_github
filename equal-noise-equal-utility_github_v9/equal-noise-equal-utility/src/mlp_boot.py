#!/usr/bin/env python3
"""Per-window MLP re-identification predictions for the user bootstrap (conference paper, v6).
Same releases (seeds, projections, clipping) as strengthen.py; activity predictions are copied from the
matching ../results/v3/<dataset>_<defense>_<protocol>_train.npz, since utility does not depend on the attacker.
  python mlp_boot.py <dataset> <protocol>     -> ../results/v3/mlp_<dataset>_<defense>_<protocol>.npz
"""
import sys, time, numpy as np
from sklearn.preprocessing import StandardScaler
import multisensor_privacy as M, revision as R, dp_defense as D
from neural_attack import mlp
from defense_mlp import ldp_blocks
name, protocol = sys.argv[1:3]; t0 = time.time()
if name == "MotionSense": X, meta, sensors, attrs = R.load_ms("../data")
elif name == "MHEALTH": X, meta, sensors, attrs = M.load_mhealth("../data/MHEALTHDATASET")
else: X, meta, sensors, attrs = M.load_ucihar("../data/UCI HAR Dataset")
S = list(sensors); F = {s: M.sensor_features(X, sensors[s]) for s in S}
sp = M.Splits(meta, attrs); u = meta.subject.values
if protocol == "within": tr, te = sp.reid_tr, sp.reid_te; ref = {"MotionSense": "GRV", "MHEALTH": "WRIST", "UCI-HAR": "TACC"}[name]
else:
    tri = meta["trial"].values; tr = np.where(tri <= 9)[0]; te = np.where(tri >= 11)[0]; ref = "GYR"
def pred(Xn):
    sc = StandardScaler().fit(Xn[tr]); return mlp().fit(sc.transform(Xn[tr]), u[tr]).predict(sc.transform(Xn[te])).astype(np.int16)
for defense in ["noise", "ldp"]:
    src = dict(np.load(f"../results/v3/{name}_{defense}_{protocol}_train.npz"))
    out = {k: src[k] for k in ["users", "labels", "te", "evalmask", "sensors"]}
    assert np.array_equal(src["te"], te)
    for cname, sub in [(ref, [ref]), ("multi", S)]:
        if defense == "noise":
            Z = np.concatenate([F[s] for s in sub], 1); Xb = StandardScaler().fit(Z[tr]).transform(Z)  # training windows only
            for sd in range(5):
                for sg in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]:
                    k = f"{cname}|{sg}|{sd}"; out[k + "|u"] = pred(Xb + np.random.RandomState(100 + sd).normal(0, sg, Xb.shape)); out[k + "|a"] = src[k + "|a"]
                    print(k, f"{time.time()-t0:.0f}s", flush=True)
        else:
            Xc, Delta = ldp_blocks(F, sub, tr)
            for eps in D.EPS:
                sig = 0.0 if np.isinf(eps) else D.analytic_sigma(eps, D.DELTA, Delta)
                for sd in ([100, 101, 102, 103, 104] if sig > 0 else [100]):
                    Xn = Xc + np.random.RandomState(sd).normal(0, sig, Xc.shape) if sig > 0 else Xc
                    k = f"{cname}|{eps}|{sd}"; out[k + "|u"] = pred(Xn); out[k + "|a"] = src[k + "|a"]
                    print(k, f"{time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(f"../results/v3/mlp_{name}_{defense}_{protocol}.npz", **out)
print("done", f"{time.time()-t0:.0f}s")
