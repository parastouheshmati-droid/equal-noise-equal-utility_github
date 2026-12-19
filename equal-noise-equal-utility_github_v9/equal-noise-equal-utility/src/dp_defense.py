#!/usr/bin/env python3
"""
Formal local differential privacy for the released features (Q6, equal-epsilon comparison).

Mechanism (applied on the device to every released window):
  1. standardise each sensor's features and project them onto 8 principal components (constants
     fitted on the training users and then treated as public);
  2. clip each sensor's block to L2 norm C_s (median block norm on the training users, public);
  3. add i.i.d. Gaussian noise to every coordinate of the released vector, with sigma set by the
     analytic Gaussian mechanism (Balle & Wang, ICML 2018) for replacement sensitivity
     Delta = 2 * sqrt(sum_s C_s^2), so that EVERY released window is (epsilon, delta)-LDP,
     whether it contains one sensor or all of them.
The single-sensor and the multisensor system therefore get exactly the same privacy guarantee
per window; the multisensor system pays with more noise per coordinate.

Measured at each epsilon (attacker and activity model are trained on privatised data):
  re-identification top-1 (within-session split), activity macro-F1 (subject-disjoint folds),
  membership inference AUC / TPR@1%FPR (interleaved blocks, as in revision.py); the third-party
  membership attacker queries an independent privatised release of each window.

Usage:  python dp_defense.py MotionSense|MHEALTH|UCI-HAR
Output: ../results/dp_<dataset>.csv
"""
import sys, time
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.decomposition import PCA
import multisensor_privacy as M
import revision as R

EPS = [4, 16, 32, 64, 128, 256, 512, np.inf]; KPC = 8; DELTA = 1e-5; SEEDS = [100, 101]; NT = 100


def analytic_sigma(eps, delta, Delta):
    """Smallest sigma such that the Gaussian mechanism with L2 sensitivity Delta is (eps, delta)-DP."""
    def dlt(s):
        a = Delta / (2 * s); b = eps * s / Delta
        return norm.cdf(a - b) - np.exp(eps) * norm.cdf(-a - b)
    lo, hi = 1e-6, 1e6
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if dlt(mid) > delta: lo = mid
        else: hi = mid
    return hi


def et(seed=42):
    return ExtraTreesClassifier(n_estimators=NT, max_features="sqrt", min_samples_leaf=2, n_jobs=-1, random_state=seed)


def proba(m, X, classes):
    p = m.predict_proba(X); f = np.zeros((len(X), len(classes))); f[:, np.searchsorted(classes, m.classes_)] = p; return f


def main(name):
    t0 = time.time()
    if name == "MotionSense": X, meta, sensors, attrs = R.load_ms("../data")
    elif name == "MHEALTH": X, meta, sensors, attrs = M.load_mhealth("../data/MHEALTHDATASET")
    else: X, meta, sensors, attrs = M.load_ucihar("../data/UCI HAR Dataset")
    S = list(sensors); F = {s: M.sensor_features(X, sensors[s]) for s in S}
    sp = M.Splits(meta, attrs); u = meta.subject.values; uc = np.unique(u); a = meta.activity.values; ac = np.unique(a)
    best = max(S, key=lambda s: (uc[R.fit_pred(F[s], u, sp.reid_tr, sp.reid_te, uc).argmax(1)] == u[sp.reid_te]).mean())
    # interleaved member / non-member blocks (same construction as revision.py)
    rng = np.random.RandomState(42); blk = 4; bid = meta.idx.values // blk; seg = meta.seg.values
    assign = {k: rng.rand() < 0.5 for k in sorted(set(zip(seg, bid)))}
    mem = np.array([assign[k] for k in zip(seg, bid)])
    pos = meta.idx.values % blk
    edge = ((pos == 0) | (pos == blk - 1)) if meta.overlap.iloc[0] else np.zeros(len(meta), bool)
    members = np.where(mem & ~edge)[0]; nonmem = np.where(~mem & ~edge)[0]
    n = min(len(members), len(nonmem), 3000)
    q_in = rng.choice(members, n, replace=False); q_out = rng.choice(nonmem, n, replace=False); lab = np.r_[np.ones(n), np.zeros(n)]
    rows = []
    for cname, sub in [("single", [best]), ("multi", S)]:
        blocks = []; Cs = []
        for s in sub:
            tr0 = sp.reid_tr
            mu, sdv = F[s][tr0].mean(0), F[s][tr0].std(0) + 1e-8
            Z = (F[s] - mu) / sdv
            Z = PCA(KPC, random_state=42).fit(Z[tr0]).transform(Z)          # public projection
            nrm = np.linalg.norm(Z, axis=1, keepdims=True); C = float(np.median(nrm[tr0]))
            blocks.append(Z * np.minimum(1, C / (nrm + 1e-12))); Cs.append(C)
        Xc = np.concatenate(blocks, 1); d = Xc.shape[1]; Delta = 2 * np.sqrt(np.sum(np.square(Cs)))
        for eps in EPS:
            sig = 0.0 if np.isinf(eps) else analytic_sigma(eps, DELTA, Delta)
            for sd in (SEEDS if sig > 0 else SEEDS[:1]):
                Xn = Xc + np.random.RandomState(sd).normal(0, sig, Xc.shape) if sig > 0 else Xc
                m = et().fit(Xn[sp.reid_tr], u[sp.reid_tr])
                top1 = float((m.predict(Xn[sp.reid_te]) == u[sp.reid_te]).mean())
                oof = np.zeros((len(meta), len(ac)))
                for tr, te in sp.folds: oof[te] = proba(et().fit(Xn[tr], a[tr]), Xn[te], ac)
                f1 = float(f1_score(a, ac[oof.argmax(1)], average="macro"))
                mm = et().fit(Xn[members], a[members])
                # the membership attacker is a third party: it queries a FRESH privatised release of the window
                Xq = Xc + np.random.RandomState(sd + 1000).normal(0, sig, Xc.shape) if sig > 0 else Xc
                pin = proba(mm, Xq[q_in], ac)[np.arange(n), np.searchsorted(ac, a[q_in])]
                pout = proba(mm, Xq[q_out], ac)[np.arange(n), np.searchsorted(ac, a[q_out])]
                scs = np.r_[pin, pout]
                rows.append(dict(dataset=name, config=cname, sensors="+".join(sub), dim=d, eps=eps, delta=DELTA, sigma=sig,
                                 seed=sd, top1=top1, f1=f1, mia_auc=float(roc_auc_score(lab, scs)), mia_tpr1=R.tpr_at(lab, scs, 0.01)))
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, f"{time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(f"../results/dp_{name}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
