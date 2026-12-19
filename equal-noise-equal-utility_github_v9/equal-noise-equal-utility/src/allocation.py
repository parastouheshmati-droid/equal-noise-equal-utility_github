"""WISDM experiments and non-uniform privacy-budget allocation across sensors (all four datasets).

Release of sensor s gets noise sd 2*C_s/(mu*sqrt(w_s)), sum(w_s)=1, so every allocation has the same
(eps, delta) guarantee. Two rules, fixed before looking at any test result; both use F_s, the activity macro-F1
of sensor s estimated on training windows only (user-disjoint folds):
  weighted: w_s proportional to F_s**4          top2: equal split over the two sensors with the largest F_s
Resumable: one file per condition under ../results/cache/ (delete it to recompute; then repeat until "ALL DONE"). Usage: python allocation.py [time budget in s]"""
import json, os, sys, time, numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import multisensor_privacy as M, revision as R, dp_defense as D, wisdm
T0 = time.time(); BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 265; CACHE = "../results/cache/"; C = CACHE + "w_"; os.makedirs(CACHE, exist_ok=True)
def late():
    if time.time() - T0 > BUDGET: print("budget:", CUR, flush=True); sys.exit()
def load(ds):
    if ds == "WISDM":
        X, meta, sensors, attrs = wisdm.load_wisdm(); F = {s: M.sensor_features(X, sensors[s], fs=wisdm.FS) for s in sensors}
        meta.to_csv(CACHE + "meta_WISDM.csv", index=False)
    else:
        X, meta, sensors, attrs = (R.load_ms("../data") if ds == "MotionSense" else M.load_mhealth("../data/MHEALTHDATASET")
                                   if ds == "MHEALTH" else M.load_ucihar("../data/UCI HAR Dataset"))
        F = {s: M.sensor_features(X, sensors[s]) for s in sensors}
    sp = M.Splits(meta, attrs)
    D.NT = 50 if ds == "WISDM" else 100; M.N_TREES = 50 if ds == "WISDM" else 150
    return meta, F, sp
def project(F, tr, d=8):
    bl, Cs = {}, {}
    for s in F:
        Z = (F[s] - F[s][tr].mean(0)) / (F[s][tr].std(0) + 1e-8); Z = PCA(d, random_state=42).fit(Z[tr]).transform(Z)
        n = np.linalg.norm(Z, axis=1, keepdims=True); c = float(np.median(n[tr]))
        bl[s] = Z * np.minimum(1, c / (n + 1e-12)); Cs[s] = c
    return bl, Cs
def release(bl, Cs, w, eps, sd):
    sub = [s for s in bl if w.get(s, 0) > 0]; X = np.concatenate([bl[s] for s in sub], 1)
    if np.isinf(eps): return X
    mu = 1.0 / D.analytic_sigma(eps, 1e-5, 1.0)
    sig = np.concatenate([np.full(bl[s].shape[1], 2 * Cs[s] / (mu * np.sqrt(w[s]))) for s in sub])
    return X + np.random.RandomState(100 + sd).normal(0, 1, X.shape) * sig
def weights(S, Cs, cfg, Fs):
    if cfg in S: return {cfg: 1.0}
    if cfg == "multi":   # uniform noise: share proportional to C_s^2
        t = sum(Cs[s] ** 2 for s in S); return {s: Cs[s] ** 2 / t for s in S}
    if cfg == "weighted":
        t = sum(Fs[s] ** 4 for s in S); return {s: Fs[s] ** 4 / t for s in S}
    top = sorted(S, key=lambda s: -Fs[s])[:2]; return {s: 0.5 for s in top}
def activity(Xn, a, folds, ac):
    o = np.full(len(a), -1, np.int16)
    for ftr, fte in folds: o[fte] = D.proba(D.et().fit(Xn[ftr], a[ftr]), Xn[fte], ac).argmax(1)
    return o
def pooled(P, meta, te, classes, u, k=5):
    keys = list(zip(meta.seg.values[te], meta.idx.values[te])); blocks, first = {}, {}
    for i, (s, j) in enumerate(keys):
        first.setdefault(s, j); blocks.setdefault((s, (j - first[s]) // k), []).append(i)
    pred = np.empty(len(te), int)
    for ii in blocks.values(): pred[ii] = classes[P[ii].mean(0).argmax()]
    return float((pred == u[te]).mean())
EPS = [16, 32, 64, 128, 256, 512]; CUR = ""
if __name__ == "__main__":
    for ds in ["MHEALTH", "UCI-HAR", "MotionSense", "WISDM"]:
        d = C + ds + "/"; os.makedirs(d, exist_ok=True)
        if os.path.exists(d + "DONE"): continue
        late(); CUR = ds; meta, F, sp = load(ds); S = list(F); tr, te = sp.reid_tr, sp.reid_te
        u = meta.subject.values; a = meta.activity.values; uc, ac = np.unique(u), np.unique(a)
        bl, Cs = project(F, tr)
        if os.path.exists(d + "rules.json"): info = json.load(open(d + "rules.json"))
        else:
            Fs, val = {}, {}
            g = u[tr]; inner = [(tr[i], tr[j]) for i, j in GroupKFold(4).split(tr, groups=g)]
            order = meta.iloc[tr].assign(pos=tr).sort_values(["seg", "idx"])
            v = np.sort(np.concatenate([x.pos.values[-max(1, len(x) // 4):] for _, x in order.groupby("seg") if len(x) > 1]))
            for s in S:
                o = activity(bl[s], a, inner, ac); Fs[s] = float(f1_score(a[tr], ac[o[tr]], average="macro"))
                val[s] = float((uc[R.fit_pred(F[s], u, np.setdiff1d(tr, v), v, uc).argmax(1)] == u[v]).mean())
            test = {s: float((uc[R.fit_pred(F[s], u, tr, te, uc).argmax(1)] == u[te]).mean()) for s in S}
            info = dict(Fs=Fs, val=val, test=test, ref=max(test, key=test.get), valref=max(val, key=val.get), C=Cs)
            json.dump(info, open(d + "rules.json", "w"))
        Fs, ref = info["Fs"], info["ref"]
        # (1) LDP: allocations (all datasets) and, for WISDM, singles and uniform fusion
        cfgs = ["weighted", "top2"] + (S + ["multi"] if ds == "WISDM" else [])
        eps_list = EPS + ([float("inf")] if ds == "WISDM" else []); seeds = 3 if ds == "WISDM" else 5
        if ds != "WISDM" and not os.path.exists(d + "check"):
            o = activity(release(bl, Cs, weights(S, Cs, "multi", Fs), 128, 0), a, sp.folds, ac)
            print(ds, "sanity uniform-fusion F1", round(f1_score(a, ac[o], average="macro"), 4)); open(d + "check", "w").close()
        for cfg in cfgs:
            for e in eps_list:
                for sd in range(1 if np.isinf(e) else seeds):
                    f = d + f"ldp|{cfg}|{e}|{sd}.npz"
                    if os.path.exists(f): continue
                    late(); Xn = release(bl, Cs, weights(S, Cs, cfg, Fs), e, sd)
                    pu = uc[D.proba(D.et().fit(Xn[tr], u[tr]), Xn[te], uc).argmax(1)]
                    np.savez_compressed(f, u=pu.astype(np.int16), a=activity(Xn, a, sp.folds, ac))
        if ds == "WISDM":
            Zs = {c: (lambda Z: StandardScaler().fit(Z[tr]).transform(Z))(np.concatenate([F[s] for s in (S if c == "multi" else [c])], 1)) for c in S + ["multi"]}
            for c in S + ["multi"]:     # (2) feature noise
                for lv in [0.0, 0.5, 1.0, 2.0, 4.0]:
                    for sd in range(3):
                        f = d + f"noise|{c}|{lv}|{sd}.npz"
                        if os.path.exists(f): continue
                        late(); Xn = Zs[c] + np.random.RandomState(100 + sd).normal(0, lv, Zs[c].shape)
                        pu = uc[R.fit_pred(Xn, u, tr, te, uc).argmax(1)]
                        np.savez_compressed(f, u=pu.astype(np.int16), a=activity(Xn, a, sp.folds, ac))
            for c in [ref, "multi"]:    # (3) several windows, (4) PCA dimension
                for mech, lv in [("noise", 0.0), ("noise", 1.0), ("ldp", 128)]:
                    for sd in range(3):
                        f = d + f"mw|{c}|{mech}|{lv}|{sd}.json"
                        if os.path.exists(f): continue
                        late()
                        if mech == "noise":
                            Xn = Zs[c] + np.random.RandomState(100 + sd).normal(0, lv, Zs[c].shape); P = R.fit_pred(Xn, u, tr, te, uc)
                        else:
                            Xn = release(bl, Cs, weights(S, Cs, c, Fs), lv, sd); P = D.proba(D.et().fit(Xn[tr], u[tr]), Xn[te], uc)
                        json.dump([float((uc[P.argmax(1)] == u[te]).mean()), pooled(P, meta, te, uc, u)], open(f, "w"))
                for dim in [4, 8, 12, 16]:
                    for sd in range(3):
                        f = d + f"pca|{dim}|{c}|{sd}.json"
                        if os.path.exists(f): continue
                        late(); b2, C2 = project(F, tr, dim); Xn = release(b2, C2, weights(S, C2, c, Fs), 128, sd)
                        top = float((uc[D.proba(D.et().fit(Xn[tr], u[tr]), Xn[te], uc).argmax(1)] == u[te]).mean())
                        o = activity(Xn, a, sp.folds, ac)
                        json.dump([top, float(f1_score(a, ac[o], average="macro"))], open(f, "w"))
        open(d + "DONE", "w").close(); print("done", ds, round(time.time() - T0), flush=True)
    print("ALL DONE")
