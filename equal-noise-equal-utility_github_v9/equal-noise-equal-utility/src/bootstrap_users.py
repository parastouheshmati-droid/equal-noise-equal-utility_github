#!/usr/bin/env python3
"""User-level bootstrap for the equal-utility comparisons (conference paper, v3).
Reads ../results/v3/<dataset>_<defense>_<protocol>_<fit>.npz written by strengthen.py. Users are resampled
with replacement (B resamples); re-identification top-1 and activity macro-F1 are recomputed on the resampled
evaluation users from the saved per-window predictions (models are not refitted, so the intervals capture
variation over evaluation users). For each resample the equal-utility curve fused-minus-reference is computed
per noise seed, averaged over seeds, and summarised by: Delta at macro-F1 0.6 and 0.7, share of the common
range where the fused release leaks less, and the largest excess. Reports point estimate and 95% percentile CI.

  python bootstrap_users.py <dataset> <defense> <protocol> <fit> <reference: sensor name | envelope> [B]
"""
import sys, json, numpy as np

def load(path):
    z = np.load(path, allow_pickle=False); d = {k: z[k] for k in z.files}
    u = d["users"]; lab = d["labels"]; te = d["te"]; ev = d["evalmask"]
    users = np.unique(u[ev]); classes = np.unique(lab)
    runs = {}
    for k in d:
        if not k.endswith("|u"): continue
        cfg, lev, sd, _ = k.split("|"); lev = float(lev); sd = int(sd)
        pu = d[k]; pa = d[k[:-1] + "a"]
        corr = np.array([np.sum(pu[u[te] == x] == x) for x in users], float)
        ntest = np.array([np.sum(u[te] == x) for x in users], float)
        m = (pa >= 0)
        tp = np.zeros((len(users), len(classes))); fp = tp.copy(); fn = tp.copy()
        for i, x in enumerate(users):
            sel = m & (u == x); y = lab[sel]; p = pa[sel]
            for j, c in enumerate(classes):
                tp[i, j] = np.sum((p == c) & (y == c)); fp[i, j] = np.sum((p == c) & (y != c)); fn[i, j] = np.sum((p != c) & (y == c))
        runs[(cfg, lev, sd)] = (corr, ntest, tp, fp, fn)
    return runs, users

def metrics(run, W):
    corr, ntest, tp, fp, fn = run
    top1 = (W @ corr) / (W @ ntest)
    TP, FP, FN = W @ tp, W @ fp, W @ fn
    f1 = np.where(2 * TP + FP + FN > 0, 2 * TP / np.maximum(2 * TP + FP + FN, 1e-12), 0).mean(1)
    return top1, f1

def curves(runs, cfg, W, finite=True):
    """dict seed -> (levels, top1[B,L], f1[B,L])"""
    out = {}
    for (c, lev, sd), r in runs.items():
        if c != cfg or (finite and not np.isfinite(lev)): continue
        out.setdefault(sd, []).append((lev, *metrics(r, W)))
    res = {}
    for sd, lst in out.items():
        lst.sort(key=lambda t: t[0]); res[sd] = (np.array([t[1] for t in lst]).T, np.array([t[2] for t in lst]).T)
    return res

def interp_rows(fq, f1, t1):
    # f1, t1: [B, L]; returns t1 interpolated at fq [B, G] (each row sorted by f1)
    o = np.argsort(f1, 1); f1s = np.take_along_axis(f1, o, 1); t1s = np.take_along_axis(t1, o, 1)
    return np.stack([np.interp(fq[b], f1s[b], t1s[b]) for b in range(len(f1))])

def compare(runs, users, ref, B=1000, seed=0, defense="ldp", raw=False):
    rng = np.random.RandomState(seed); n = len(users)
    W = np.vstack([np.ones(n)] + [np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(B)]).astype(float)
    singles = sorted({c for (c, _, _) in runs if c != "multi"})
    finite = defense == "ldp"
    M = curves(runs, "multi", W, finite)
    R = {s: curves(runs, s, W, finite) for s in (singles if ref == "envelope" else [ref])}
    seeds = sorted(M)
    stats = {k: [] for k in ["d06", "d07", "frac", "max"]}
    for sd in seeds:
        mt, mf = M[sd]
        lo = np.maximum(mf.min(1), np.min([R[s][sd][1].min(1) for s in R], 0)) if ref == "envelope" else np.maximum(mf.min(1), R[ref][sd][1].min(1))
        hi = np.minimum(mf.max(1), np.max([R[s][sd][1].max(1) for s in R], 0)) if ref == "envelope" else np.minimum(mf.max(1), R[ref][sd][1].max(1))
        G = np.linspace(lo, hi, 50).T  # [B, 50]
        Gp = np.column_stack([G, np.full(len(G), 0.6), np.full(len(G), 0.7)])
        fm = interp_rows(Gp, mf, mt)
        if ref == "envelope":
            vals = []
            for s in R:
                st, sf = R[s][sd]
                v = interp_rows(Gp, sf, st)
                inside = (Gp >= sf.min(1, keepdims=True)) & (Gp <= sf.max(1, keepdims=True))
                vals.append(np.where(inside, v, np.inf))
            fs = np.min(vals, 0)
        else:
            st, sf = R[ref][sd]; fs = interp_rows(Gp, sf, st)
        D = 100 * (fm - fs)
        stats["d06"].append(D[:, 50]); stats["d07"].append(D[:, 51]); stats.setdefault("curves", []).append((G, D[:, :50]))
    # as in the paper: average the seed curves on the first seed's grid, then share below zero and maximum
    g0 = stats["curves"][0][0]
    Dm = np.mean([np.stack([np.interp(g0[b], g[b], d[b]) for b in range(len(g0))]) for g, d in stats.pop("curves")], 0)
    stats["frac"] = [(Dm < 0).mean(1)]; stats["max"] = [Dm.max(1)]
    out = {}
    for k, v in stats.items():
        v = np.mean(v, 0)  # mean over noise seeds, per resample
        out[k] = dict(point=round(float(v[0]), 3), lo=round(float(np.percentile(v[1:], 2.5)), 3), hi=round(float(np.percentile(v[1:], 97.5)), 3))
    if raw: return {k: np.mean(v, 0) for k, v in stats.items()}
    out["p_fused_more_at_0.7"] = round(float(np.mean(np.mean(stats["d07"], 0)[1:] > 0)), 3)
    out["p_fused_more_at_0.6"] = round(float(np.mean(np.mean(stats["d06"], 0)[1:] > 0)), 3)
    return out

if __name__ == "__main__":
    name, defense, protocol, fit, ref = sys.argv[1:6]; B = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
    runs, users = load(f"../results/v3/{name}_{defense}_{protocol}_{fit}.npz")
    print(json.dumps(dict(dataset=name, defense=defense, protocol=protocol, fit=fit, ref=ref, n_users=len(users), **compare(runs, users, ref, B, defense=defense))))

def gap(runs, users, ref, level, B=1000, seed=0):
    """Equal-noise gap: fused minus reference top-1 at one noise level (pp), mean over seeds, user bootstrap."""
    rng = np.random.RandomState(seed); n = len(users)
    W = np.vstack([np.ones(n)] + [np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(B)]).astype(float)
    seeds = sorted({sd for (c, l, sd) in runs if c == "multi" and l == level})
    g = np.mean([100 * (metrics(runs[("multi", level, sd)], W)[0] - metrics(runs[(ref, level, sd)], W)[0]) for sd in seeds], 0)
    return dict(point=round(float(g[0]), 2), lo=round(float(np.percentile(g[1:], 2.5)), 2), hi=round(float(np.percentile(g[1:], 97.5)), 2))
