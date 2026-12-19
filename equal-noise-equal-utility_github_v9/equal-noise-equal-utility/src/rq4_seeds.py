import numpy as np, pandas as pd, json, sys
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import multisensor_privacy as M
from revision import load_ms, fit_pred
SIG = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
def run(name, X, meta, sensors, attrs):
    sp = M.Splits(meta, attrs); S = list(sensors); F = {s: M.sensor_features(X, sensors[s]) for s in S}
    u = meta.subject.values; uc = np.unique(u); a = meta.activity.values; ac = np.unique(a)
    best = max(S, key=lambda s: (uc[fit_pred(F[s], u, sp.reid_tr, sp.reid_te, uc).argmax(1)] == u[sp.reid_te]).mean())
    rows = []
    for cname, sub in [('best single', [best]), ('all-stream fusion', S)]:
        Z = np.concatenate([F[s] for s in sub], 1); Xb = StandardScaler().fit(Z[sp.reid_tr]).transform(Z)  # training windows only
        for seed in range(5):
            for sg in SIG:
                Xn = Xb + np.random.RandomState(100 + seed).normal(0, sg, Xb.shape)
                P = fit_pred(Xn, u, sp.reid_tr, sp.reid_te, uc); top1 = float((uc[P.argmax(1)] == u[sp.reid_te]).mean())
                oof = np.zeros((len(meta), len(ac)))
                for tr, te in sp.folds: oof[te] = fit_pred(Xn, a, tr, te, ac)
                f1 = float(f1_score(a, ac[oof.argmax(1)], average='macro'))
                rows.append(dict(dataset=name, config=cname, seed=seed, sigma=sg, top1=top1, f1=f1)); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f'../results/rq4_seeds_{name}.csv', index=False)
which = sys.argv[1]
if which == 'MHEALTH': run('MHEALTH', *M.load_mhealth('../data/MHEALTHDATASET'))
if which == 'UCI-HAR': run('UCI-HAR', *M.load_ucihar('../data/UCI HAR Dataset'))
if which == 'MotionSense': run('MotionSense', *load_ms('../data'))
