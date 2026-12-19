#!/usr/bin/env python3
"""Revision experiments (conference paper, v3). Saves PER-WINDOW predictions so that uncertainty can be
estimated by resampling users (see bootstrap_users.py).

  python strengthen.py <dataset> <defense> <protocol> <fit>
    defense : ldp | noise
    protocol: within (first 70% / last 30% of every segment) | cross (MotionSense trials 1-9 / 11-16)
    fit     : train  (LDP constants fitted on the attacker's training windows, as in the paper)
              public (constants fitted on a disjoint third of the users, which are then excluded from
                      every evaluation; the remaining users are re-identified and used for utility)
Every single sensor and the all-sensor fusion are run with the same seeds and levels as the paper.
Output: ../results/v3/<dataset>_<defense>_<protocol>_<fit>.npz
"""
import sys, os, time
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import multisensor_privacy as M, revision as R, dp_defense as D

name, defense, protocol, fit = sys.argv[1:5]
t0 = time.time()
if name == "MotionSense": X, meta, sensors, attrs = R.load_ms("../data")
elif name == "MHEALTH": X, meta, sensors, attrs = M.load_mhealth("../data/MHEALTHDATASET")
else: X, meta, sensors, attrs = M.load_ucihar("../data/UCI HAR Dataset")
S = list(sensors); F = {s: M.sensor_features(X, sensors[s]) for s in S}
sp = M.Splits(meta, attrs); u = meta.subject.values; a = meta.activity.values; ac = np.unique(a)
if protocol == "within": tr, te = sp.reid_tr, sp.reid_te
else:
    trial = meta["trial"].values; tr = np.where(trial <= 9)[0]; te = np.where(trial >= 11)[0]
folds = sp.folds; fit_idx = tr; evalmask = np.ones(len(meta), bool)
if fit == "public":
    users = np.unique(u); rng = np.random.RandomState(42)
    pub = rng.choice(users, int(round(len(users) / 3)), replace=False)
    evalmask = ~np.isin(u, pub); fit_idx = np.where(~evalmask)[0]
    tr = tr[evalmask[tr]]; te = te[evalmask[te]]
    ev = np.where(evalmask)[0]; nf = 4 if len(users) - len(pub) >= 20 else 5
    folds = [(ev[a_], ev[b_]) for a_, b_ in GroupKFold(nf).split(ev, groups=u[ev])]
uc = np.unique(u[te])
configs = [(s, [s]) for s in S] + [("multi", S)]
out = dict(users=u, labels=np.searchsorted(ac, a).astype(np.int16), te=te, evalmask=evalmask, sensors=np.array(S))
if defense == "ldp":
    levels = D.EPS; seeds = [100, 101, 102, 103, 104]
    for cname, sub in configs:
        blocks, Cs = [], []
        for s in sub:
            mu, sdv = F[s][fit_idx].mean(0), F[s][fit_idx].std(0) + 1e-8
            Z = (F[s] - mu) / sdv
            Z = PCA(D.KPC, random_state=42).fit(Z[fit_idx]).transform(Z)
            nrm = np.linalg.norm(Z, axis=1, keepdims=True); C = float(np.median(nrm[fit_idx]))
            blocks.append(Z * np.minimum(1, C / (nrm + 1e-12))); Cs.append(C)
        Xc = np.concatenate(blocks, 1); Delta = 2 * np.sqrt(np.sum(np.square(Cs)))
        for eps in levels:
            sig = 0.0 if np.isinf(eps) else D.analytic_sigma(eps, D.DELTA, Delta)
            for sd in (seeds if sig > 0 else seeds[:1]):
                Xn = Xc + np.random.RandomState(sd).normal(0, sig, Xc.shape) if sig > 0 else Xc
                pred_u = D.et().fit(Xn[tr], u[tr]).predict(Xn[te])
                pa = np.full(len(meta), -1, np.int16)
                for ftr, fte in folds: pa[fte] = D.proba(D.et().fit(Xn[ftr], a[ftr]), Xn[fte], ac).argmax(1)
                key = f"{cname}|{eps}|{sd}"
                out[key + "|u"] = pred_u.astype(np.int16); out[key + "|a"] = pa
                print(key, round(float((pred_u == u[te]).mean()), 3), f"{time.time()-t0:.0f}s", flush=True)
else:
    levels = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]; seeds = range(5)
    for cname, sub in configs:
        Z = np.concatenate([F[s] for s in sub], 1); Xb = StandardScaler().fit(Z[tr]).transform(Z)  # training windows only
        for sd in seeds:
            for sg in levels:
                Xn = Xb + np.random.RandomState(100 + sd).normal(0, sg, Xb.shape)
                pred_u = np.unique(u[tr])[R.fit_pred(Xn, u, tr, te, np.unique(u[tr])).argmax(1)]
                pa = np.full(len(meta), -1, np.int16)
                for ftr, fte in folds: pa[fte] = R.fit_pred(Xn, a, ftr, fte, ac).argmax(1)
                key = f"{cname}|{sg}|{sd}"
                out[key + "|u"] = pred_u.astype(np.int16); out[key + "|a"] = pa
                print(key, round(float((pred_u == u[te]).mean()), 3), f"{time.time()-t0:.0f}s", flush=True)
os.makedirs("../results/v3", exist_ok=True)
np.savez_compressed(f"../results/v3/{name}_{defense}_{protocol}_{fit}.npz", **out)
print("done", f"{time.time()-t0:.0f}s")
