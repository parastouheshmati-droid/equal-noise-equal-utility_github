import numpy as np, pandas as pd
def equal_utility(d, single='single', multi='multi', seeds=None, f_points=(0.5, 0.6, 0.7)):
    """Per seed: interpolate top-1 as a function of F1 for both systems on a common F1 grid; average the difference."""
    seeds = sorted(d.seed.unique()) if seeds is None else seeds
    res = []
    for sd in seeds:
        a = d[(d.seed == sd) & (d.config == single)].sort_values('f1'); b = d[(d.seed == sd) & (d.config == multi)].sort_values('f1')
        lo, hi = max(a.f1.min(), b.f1.min()), min(a.f1.max(), b.f1.max()); g = np.linspace(lo, hi, 50)
        res.append((g, np.interp(g, b.f1, b.top1) - np.interp(g, a.f1, a.top1)))
    g = res[0][0]; D = np.array([np.interp(g, r[0], r[1]) for r in res]); m = D.mean(0)
    out = dict(range=(round(g[0], 3), round(g[-1], 3)), frac_multi_lower=round(float(np.mean(m < 0)), 2))
    for f in f_points:
        if g[0] <= f <= g[-1]:
            v = np.array([np.interp(f, r[0], r[1]) for r in res]); out[f'diff_at_{f}'] = (round(100 * v.mean(), 1), round(100 * v.std(ddof=1), 1) if len(v) > 1 else None)
    return out
