#!/usr/bin/env python3
"""Stronger membership inference (conference paper, v3): online likelihood-ratio attack (LiRA,
Carlini et al., S&P 2022) against the activity model, under the same per-window LDP release as dp_defense.py.

Target: ET activity model trained on the member blocks of the privatised release (exactly as dp_defense.py).
Attacker: sees a fresh privatised release of every window (third party), trains NSH shadow ET models on random
halves of the blocks of that release, and for each query fits Gaussians to the logit-scaled confidence of the
true activity under shadows that did / did not contain it. Score = log N(phi; mu_in, s_in) - log N(phi; mu_out, s_out).
Reports AUC and TPR at 1% and 0.1% FPR, next to the confidence-threshold attack of the paper.

  python lira.py <dataset> [shadows=64]   ->  ../results/v3/lira_<dataset>_64.csv
"""
import sys, time, numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
import multisensor_privacy as M, revision as R, dp_defense as D

name = sys.argv[1]; NSH = int(sys.argv[2]) if len(sys.argv) > 2 else 64; EPS = [64, 256, 512, np.inf]; SEEDS = [100, 101]
t0 = time.time()
if name == "MotionSense": X, meta, sensors, attrs = R.load_ms("../data")
elif name == "MHEALTH": X, meta, sensors, attrs = M.load_mhealth("../data/MHEALTHDATASET")
else: X, meta, sensors, attrs = M.load_ucihar("../data/UCI HAR Dataset")
S = list(sensors); F = {s: M.sensor_features(X, sensors[s]) for s in S}
sp = M.Splits(meta, attrs); u = meta.subject.values; uc = np.unique(u); a = meta.activity.values; ac = np.unique(a)
best = {"MotionSense": "GRV", "MHEALTH": "WRIST", "UCI-HAR": "TACC"}[name]
rng = np.random.RandomState(42); blk = 4; bid = meta.idx.values // blk; seg = meta.seg.values
keys = sorted(set(zip(seg, bid))); kid = {k: i for i, k in enumerate(keys)}
wb = np.array([kid[k] for k in zip(seg, bid)])
assign = {k: rng.rand() < 0.5 for k in keys}
mem = np.array([assign[k] for k in zip(seg, bid)])
pos = meta.idx.values % blk
edge = ((pos == 0) | (pos == blk - 1)) if meta.overlap.iloc[0] else np.zeros(len(meta), bool)
members = np.where(mem & ~edge)[0]; nonmem = np.where(~mem & ~edge)[0]
n = min(len(members), len(nonmem), 3000)
q_in = rng.choice(members, n, replace=False); q_out = rng.choice(nonmem, n, replace=False); lab = np.r_[np.ones(n), np.zeros(n)]
Q = np.r_[q_in, q_out]; yq = np.searchsorted(ac, a[Q])
shadow_in = np.random.RandomState(7).rand(NSH, len(keys)) < 0.5            # block -> in shadow k
def phi(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p) - np.log(1 - p)
def tpr(lab, s, f):
    neg = np.sort(s[lab == 0]); thr = neg[int(np.ceil((1 - f) * len(neg))) - 1]; return float(np.mean(s[lab == 1] > thr))
rows = []
for cname, sub in [("single", [best]), ("multi", S)]:
    blocks, Cs = [], []
    for s in sub:
        tr0 = sp.reid_tr; mu, sdv = F[s][tr0].mean(0), F[s][tr0].std(0) + 1e-8
        Z = PCA(D.KPC, random_state=42).fit(((F[s] - mu) / sdv)[tr0]).transform((F[s] - mu) / sdv)
        nrm = np.linalg.norm(Z, axis=1, keepdims=True); C = float(np.median(nrm[tr0]))
        blocks.append(Z * np.minimum(1, C / (nrm + 1e-12))); Cs.append(C)
    Xc = np.concatenate(blocks, 1); Delta = 2 * np.sqrt(np.sum(np.square(Cs)))
    for eps in EPS:
        sig = 0.0 if np.isinf(eps) else D.analytic_sigma(eps, D.DELTA, Delta)
        for sd in (SEEDS if sig > 0 else SEEDS[:1]):
            Xn = Xc + np.random.RandomState(sd).normal(0, sig, Xc.shape) if sig > 0 else Xc
            Xq = Xc + np.random.RandomState(sd + 1000).normal(0, sig, Xc.shape) if sig > 0 else Xc
            tgt = D.et().fit(Xn[members], a[members])
            pt = phi(D.proba(tgt, Xq[Q], ac)[np.arange(len(Q)), yq])
            conf = D.proba(tgt, Xq[Q], ac)[np.arange(len(Q)), yq]
            P = np.zeros((NSH, len(Q))); I = np.zeros((NSH, len(Q)), bool)
            pool = np.where(~edge)[0]
            for k in range(NSH):
                tr_k = pool[shadow_in[k, wb[pool]]]
                P[k] = phi(D.proba(D.et(seed=k).fit(Xq[tr_k], a[tr_k]), Xq[Q], ac)[np.arange(len(Q)), yq])
                I[k] = shadow_in[k, wb[Q]]
            def stats(mask):
                cnt = mask.sum(0); m = np.where(mask, P, 0).sum(0) / np.maximum(cnt, 1)
                v = np.where(mask, (P - m) ** 2, 0).sum(0) / np.maximum(cnt - 1, 1); return m, v
            mi, vi = stats(I); mo, vo = stats(~I)
            s_glob = np.sqrt(0.5 * (np.median(vi) + np.median(vo))) + 1e-6       # global variance (Carlini et al., small-shadow regime)
            score = norm.logpdf(pt, mi, s_glob) - norm.logpdf(pt, mo, s_glob)
            rows.append(dict(dataset=name, config=cname, eps=eps, seed=sd,
                             conf_auc=roc_auc_score(lab, conf), conf_tpr1=tpr(lab, conf, 0.01),
                             lira_auc=roc_auc_score(lab, score), lira_tpr1=tpr(lab, score, 0.01), lira_tpr01=tpr(lab, score, 0.001)))
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, f"{time.time()-t0:.0f}s", flush=True)
import os; os.makedirs("../results/v3", exist_ok=True)
pd.DataFrame(rows).to_csv(f"../results/v3/lira_{name}" + ("" if NSH == 16 else f"_{NSH}") + ".csv", index=False)
