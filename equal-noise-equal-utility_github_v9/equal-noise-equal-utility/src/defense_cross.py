#!/usr/bin/env python3
"""
Cross-session defenses on MotionSense (conference paper, revision).

Same two defenses as rq4_seeds.py (feature noise) and dp_defense.py (per-window LDP), but the
re-identification attacker is trained on trials 1-9 and tested on trials 11-16 of the same users,
as in the cross-trial protocol of revision.py. The single-sensor reference is the best single sensor
UNDER THIS PROTOCOL. Utility (activity macro-F1, user-disjoint folds) is computed exactly as before.
Projection / clipping constants of the LDP mechanism are fitted on the cross-protocol training windows.

Output: ../results/defense_cross_MotionSense.csv
"""
import time
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
import multisensor_privacy as M
import revision as R
import dp_defense as D

SIG = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]; NOISE_SEEDS = range(5); DP_SEEDS = [100, 101, 102, 103, 104]

t0 = time.time()
X, meta, sensors, attrs = R.load_ms("../data")
S = list(sensors); F = {s: M.sensor_features(X, sensors[s]) for s in S}
sp = M.Splits(meta, attrs); u = meta.subject.values; uc = np.unique(u); a = meta.activity.values; ac = np.unique(a)
trial = meta["trial"].values; tr = np.where(trial <= 9)[0]; te = np.where(trial >= 11)[0]
acc = {s: float((uc[R.fit_pred(F[s], u, tr, te, uc).argmax(1)] == u[te]).mean()) for s in S}
best = max(S, key=acc.get); print("cross-session single-sensor accuracy:", acc, "best:", best, flush=True)
rows = []
# ---------------- defense 1: feature noise (as rq4_seeds.py)
for cname, sub in [("single", [best]), ("multi", S)]:
    Z = np.concatenate([F[s] for s in sub], 1); Xb = StandardScaler().fit(Z[tr]).transform(Z)  # training windows only
    for seed in NOISE_SEEDS:
        for sg in SIG:
            Xn = Xb + np.random.RandomState(100 + seed).normal(0, sg, Xb.shape)
            top1 = float((uc[R.fit_pred(Xn, u, tr, te, uc).argmax(1)] == u[te]).mean())
            oof = np.zeros((len(meta), len(ac)))
            for ftr, fte in sp.folds: oof[fte] = R.fit_pred(Xn, a, ftr, fte, ac)
            f1 = float(f1_score(a, ac[oof.argmax(1)], average="macro"))
            rows.append(dict(defense="noise", config=cname, sensors="+".join(sub), level=sg, seed=seed, top1=top1, f1=f1))
            print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)
# ---------------- defense 2: per-window LDP (as dp_defense.py)
for cname, sub in [("single", [best]), ("multi", S)]:
    blocks, Cs = [], []
    for s in sub:
        mu, sdv = F[s][tr].mean(0), F[s][tr].std(0) + 1e-8
        Z = PCA(D.KPC, random_state=42).fit(((F[s] - mu) / sdv)[tr]).transform((F[s] - mu) / sdv)
        nrm = np.linalg.norm(Z, axis=1, keepdims=True); C = float(np.median(nrm[tr]))
        blocks.append(Z * np.minimum(1, C / (nrm + 1e-12))); Cs.append(C)
    Xc = np.concatenate(blocks, 1); Delta = 2 * np.sqrt(np.sum(np.square(Cs)))
    for eps in D.EPS:
        sig = 0.0 if np.isinf(eps) else D.analytic_sigma(eps, D.DELTA, Delta)
        for sd in (DP_SEEDS if sig > 0 else DP_SEEDS[:1]):
            Xn = Xc + np.random.RandomState(sd).normal(0, sig, Xc.shape) if sig > 0 else Xc
            top1 = float((D.et().fit(Xn[tr], u[tr]).predict(Xn[te]) == u[te]).mean())
            oof = np.zeros((len(meta), len(ac)))
            for ftr, fte in sp.folds: oof[fte] = D.proba(D.et().fit(Xn[ftr], a[ftr]), Xn[fte], ac)
            f1 = float(f1_score(a, ac[oof.argmax(1)], average="macro"))
            rows.append(dict(defense="ldp", config=cname, sensors="+".join(sub), level=eps, seed=sd, top1=top1, f1=f1))
            print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv("../results/defense_cross_MotionSense.csv", index=False)
print("done", f"{time.time()-t0:.0f}s")
