"""Reference-sensor selection on a validation split of the training windows, and PCA-dimension sensitivity."""
import json, os, sys, time, numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
import multisensor_privacy as M, revision as R, dp_defense as D
REF = {"MotionSense": "GRV", "MHEALTH": "WRIST", "UCI-HAR": "TACC"}
def featurize(ds):
    X, meta, sensors, attrs = (R.load_ms("../data") if ds == "MotionSense" else M.load_mhealth("../data/MHEALTHDATASET")
                               if ds == "MHEALTH" else M.load_ucihar("../data/UCI HAR Dataset"))
    return meta, list(sensors), attrs, {s: M.sensor_features(X, sensors[s]) for s in sensors}
T0 = time.time(); OUT = "../results/robustness.json"
res = {}
def save(k, v): res[k] = v; json.dump(res, open(OUT, "w"))
def late(): pass
for ds in ["MHEALTH", "UCI-HAR", "MotionSense"]:
    meta, S, attrs, F = featurize(ds); sp = M.Splits(meta, attrs)
    u = meta.subject.values; a = meta.activity.values; uc = np.unique(u); ac = np.unique(a)
    for prot in (["within", "cross"] if ds == "MotionSense" else ["within"]):
        tr = sp.reid_tr if prot == "within" else np.where(meta.trial.values <= 9)[0]
        order = meta.iloc[tr].assign(pos=tr).sort_values(["seg", "idx"])
        val = np.sort(np.concatenate([g.pos.values[-max(1, len(g) // 4):] for _, g in order.groupby("seg") if len(g) > 1]))
        fit = np.setdiff1d(tr, val)
        for s in S:
            k = f"val|{ds}|{prot}|{s}"
            if k in res: continue
            late(); save(k, float((uc[R.fit_pred(F[s], u, fit, val, uc).argmax(1)] == u[val]).mean()))
    tr, te = sp.reid_tr, sp.reid_te
    for d in [4, 8, 12, 16]:
        for c in [REF[ds], "multi"]:
            sub = S if c == "multi" else [c]; base = None
            for eps, sd in [("inf", 0), ("128", 0), ("128", 1), ("128", 2)]:
                k = f"pca|{ds}|{d}|{c}|{eps}|{sd}"
                if k in res: continue
                late()
                if base is None:
                    bl, Cs, ev = [], [], []
                    for s in sub:
                        Z = (F[s] - F[s][tr].mean(0)) / (F[s][tr].std(0) + 1e-8); p = PCA(d, random_state=42).fit(Z[tr]); Z = p.transform(Z)
                        n = np.linalg.norm(Z, axis=1, keepdims=True); C = float(np.median(n[tr]))
                        bl.append(Z * np.minimum(1, C / (n + 1e-12))); Cs.append(C); ev.append(float(p.explained_variance_ratio_.sum()))
                    base = np.concatenate(bl, 1), 2 * np.sqrt(np.sum(np.square(Cs))), ev
                Xn = base[0] if eps == "inf" else base[0] + np.random.RandomState(100 + sd).normal(0, D.analytic_sigma(float(eps), 1e-5, base[1]), base[0].shape)
                top = float((uc[R.fit_pred(Xn, u, tr, te, uc).argmax(1)] == u[te]).mean())
                o = np.zeros((len(meta), len(ac)))
                for ftr, fte in sp.folds: o[fte] = R.fit_pred(Xn, a, ftr, fte, ac)
                save(k, [top, float(f1_score(a, ac[o.argmax(1)], average="macro")), base[2]])

from sklearn.preprocessing import StandardScaler
def pooled(P, meta, te, classes, u, k=5):
    keys = list(zip(meta.seg.values[te], meta.idx.values[te]))
    blocks = {}; first = {}
    for i, (s, j) in enumerate(keys):
        first.setdefault(s, j); blocks.setdefault((s, (j - first[s]) // k), []).append(i)
    pred = np.empty(len(te), int)
    for ii in blocks.values(): pred[ii] = classes[P[ii].mean(0).argmax()]
    return float((pred == u[te]).mean())

# attacker averaging posteriors over 5 consecutive windows
for ds in ["MHEALTH", "UCI-HAR", "MotionSense"]:
    meta, S, attrs, F = featurize(ds); sp = M.Splits(meta, attrs); u = meta.subject.values
    tr, te = sp.reid_tr, sp.reid_te; uc = np.unique(u)
    for c in [REF[ds], "multi"]:
        sub = S if c == "multi" else [c]
        Z = np.concatenate([F[s] for s in sub], 1); Zn = StandardScaler().fit(Z[tr]).transform(Z)
        bl, Cs = [], []
        for s in sub:
            W = (F[s] - F[s][tr].mean(0)) / (F[s][tr].std(0) + 1e-8); W = PCA(8, random_state=42).fit(W[tr]).transform(W)
            n = np.linalg.norm(W, axis=1, keepdims=True); C = float(np.median(n[tr])); bl.append(W * np.minimum(1, C / (n + 1e-12))); Cs.append(C)
        L = np.concatenate(bl, 1); Delta = 2 * np.sqrt(np.sum(np.square(Cs)))
        for mech, lv in [("noise", 0.0), ("noise", 1.0), ("ldp", 128)]:
            for sd in range(5):
                base = Zn if mech == "noise" else L
                sig = lv if mech == "noise" else D.analytic_sigma(lv, 1e-5, Delta)
                Xn = base + np.random.RandomState(100 + sd).normal(0, sig, base.shape)
                P = R.fit_pred(Xn, u, tr, te, uc) if mech == "noise" else D.proba(D.et().fit(Xn[tr], u[tr]), Xn[te], uc)
                save(f"multiwindow|{ds}|{c}|{mech}|{lv}|{sd}", [float((uc[P.argmax(1)] == u[te]).mean()), pooled(P, meta, te, uc, u)])
