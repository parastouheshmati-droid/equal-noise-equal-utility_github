#!/usr/bin/env python3
"""
Conference revision: does the equal-noise / equal-utility conclusion depend on the attacker?

Re-runs the re-identification attack of rq4_seeds.py (feature noise), dp_defense5.py (LDP) and
defense_cross.py (cross-session, MotionSense) with a neural attacker (MLP, 256-128 ReLU, Adam,
L2 1e-3, early stopping) instead of Extra-Trees. The protected releases are regenerated with
exactly the same seeds, projections and clipping constants, so each MLP accuracy is paired with
the activity macro-F1 already computed for that release (the service's utility does not depend on
the attacker) and the single-sensor reference is the same sensor as in the Extra-Trees runs.

Usage:  python defense_mlp.py MotionSense|MHEALTH|UCI-HAR
Output: ../results/defense_mlp_<dataset>.csv  (protocol, defense, config, level, seed, top1_mlp, f1)
"""
import sys, time
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import multisensor_privacy as M
import revision as R
import dp_defense as D
from neural_attack import mlp

SIG = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]; DP_SEEDS = [100, 101, 102, 103, 104]


def top1(Xn, u, uc, tr, te):
    sc = StandardScaler().fit(Xn[tr]); m = mlp().fit(sc.transform(Xn[tr]), u[tr])
    return float((m.predict(sc.transform(Xn[te])) == u[te]).mean())


def ldp_blocks(F, sub, tr):
    blocks, Cs = [], []
    for s in sub:
        mu, sdv = F[s][tr].mean(0), F[s][tr].std(0) + 1e-8
        Z = PCA(D.KPC, random_state=42).fit(((F[s] - mu) / sdv)[tr]).transform((F[s] - mu) / sdv)
        nrm = np.linalg.norm(Z, axis=1, keepdims=True); C = float(np.median(nrm[tr]))
        blocks.append(Z * np.minimum(1, C / (nrm + 1e-12))); Cs.append(C)
    return np.concatenate(blocks, 1), 2 * np.sqrt(np.sum(np.square(Cs)))


def main(name):
    t0 = time.time()
    if name == "MotionSense": X, meta, sensors, attrs = R.load_ms("../data")
    elif name == "MHEALTH": X, meta, sensors, attrs = M.load_mhealth("../data/MHEALTHDATASET")
    else: X, meta, sensors, attrs = M.load_ucihar("../data/UCI HAR Dataset")
    S = list(sensors); F = {s: M.sensor_features(X, sensors[s]) for s in S}
    sp = M.Splits(meta, attrs); u = meta.subject.values; uc = np.unique(u)
    # utility and reference sensor from the Extra-Trees runs
    nz = pd.read_csv(f"../results/rq4_seeds_{name}.csv"); dp = pd.read_csv(f"../results/dp5_{name}.csv")
    best = dp[dp.config == "single"].sensors.iloc[0]
    prots = {"within": (sp.reid_tr, sp.reid_te, best, nz, dp)}
    if name == "MotionSense":
        cr = pd.read_csv("../results/defense_cross_MotionSense.csv")
        tri = meta["trial"].values
        prots["cross"] = (np.where(tri <= 9)[0], np.where(tri >= 11)[0], cr[cr.config == "single"].sensors.iloc[0], cr, cr)
    rows = []
    for prot, (tr, te, ref, nzdf, dpdf) in prots.items():
        for cname, sub in [("single", [ref]), ("multi", S)]:
            Z = np.concatenate([F[s] for s in sub], 1); Xb = StandardScaler().fit(Z[tr]).transform(Z)  # training windows only
            for seed in range(5):
                for sg in SIG:
                    Xn = Xb + np.random.RandomState(100 + seed).normal(0, sg, Xb.shape)
                    if prot == "within":
                        key = {"single": "best single", "multi": "all-stream fusion"}[cname]
                        f1 = nzdf[(nzdf.config == key) & (nzdf.seed == seed) & np.isclose(nzdf.sigma, sg)].f1.iloc[0]
                    else:
                        q = nzdf[(nzdf.defense == "noise") & (nzdf.config == cname) & (nzdf.seed == seed)]
                        f1 = q[np.isclose(q.level.astype(float), sg)].f1.iloc[0]
                    rows.append(dict(protocol=prot, defense="noise", config=cname, level=sg, seed=seed,
                                     top1_mlp=top1(Xn, u, uc, tr, te), f1=float(f1)))
                    print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)
            Xc, Delta = ldp_blocks(F, sub, tr)
            for eps in D.EPS:
                sig = 0.0 if np.isinf(eps) else D.analytic_sigma(eps, D.DELTA, Delta)
                for sd in (DP_SEEDS if sig > 0 else DP_SEEDS[:1]):
                    Xn = Xc + np.random.RandomState(sd).normal(0, sig, Xc.shape) if sig > 0 else Xc
                    if prot == "within":
                        q = dpdf[(dpdf.config == cname) & (dpdf.seed == sd)]; f1 = q[np.isclose(q.eps.astype(float), eps) | (np.isinf(eps) & np.isinf(q.eps.astype(float)))].f1.iloc[0]
                    else:
                        q = dpdf[(dpdf.defense == "ldp") & (dpdf.config == cname) & (dpdf.seed == sd)]
                        lv = q.level.astype(float); f1 = q[np.isclose(lv, eps) | (np.isinf(eps) & np.isinf(lv))].f1.iloc[0]
                    rows.append(dict(protocol=prot, defense="ldp", config=cname, level=eps, seed=sd,
                                     top1_mlp=top1(Xn, u, uc, tr, te), f1=float(f1)))
                    print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(f"../results/defense_mlp_{name}.csv", index=False)
    print("done", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
