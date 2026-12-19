"""Equal-utility LDP comparison of the fused release against every single sensor and against the
lower envelope of all single sensors (least identifiable single sensor at each utility).
Inputs: ../results/dp5_<d>.csv (fused, main runs) and ../results/dp_allsingle_<d>.csv.
Output: ../results/dp_refcheck.json"""
import json, sys, numpy as np, pandas as pd
def curve(d):  # per seed: f1 -> top1
    return {sd: g.sort_values('f1') for sd, g in d.groupby('seed')}
def compare(fused, singles, grid_pts=(0.6, 0.7, 0.8)):
    seeds = sorted(fused.seed.unique()); out = {}
    for sd in seeds:
        b = fused[fused.seed == sd].sort_values('f1')
        cs = {s: g[g.seed == sd].sort_values('f1') for s, g in singles.items()}
        for name, sel in [('envelope', list(cs))] + [(s, [s]) for s in cs]:
            lo = max(b.f1.min(), min(cs[s].f1.min() for s in sel)); hi = min(b.f1.max(), max(cs[s].f1.max() for s in sel))
            if hi <= lo: continue
            g = np.linspace(lo, hi, 50)
            def single_at(x):
                v = [np.interp(x, cs[s].f1, cs[s].top1) for s in sel if cs[s].f1.min() <= x <= cs[s].f1.max()]
                return min(v) if v else np.nan
            sv = np.array([single_at(x) for x in g]); fv = np.interp(g, b.f1, b.top1); dd = fv - sv; ok = ~np.isnan(dd)
            r = out.setdefault(name, dict(curves=[], range=[], at={}))
            r['curves'].append((g, dd)); r['range'].append((float(lo), float(hi)))
            for x in grid_pts:
                if lo <= x <= hi and not np.isnan(single_at(x)): r['at'].setdefault(str(x), []).append(float(np.interp(x, b.f1, b.top1) - single_at(x)))
    res = {}
    for k, r in out.items():
        g0 = r['curves'][0][0]; D = np.array([np.interp(g0, c[0], c[1]) for c in r['curves']]); m = np.nanmean(D, 0); ok = ~np.isnan(m)
        res[k] = dict(frac_fused_lower=round(float(np.mean(m[ok] < 0)), 2), max_excess_pp=round(100 * float(np.nanmax(m)), 1),
                      f1_range=[round(float(np.mean([x[0] for x in r['range']])), 2), round(float(np.mean([x[1] for x in r['range']])), 2)],
                      diff_pp={x: [round(100 * np.mean(v), 1), round(100 * np.std(v, ddof=1), 1)] for x, v in r['at'].items() if len(v) > 1})
    return res
R = {}
for d in sys.argv[1:]:
    f = pd.read_csv(f'../results/dp5_{d}.csv'); f = f[np.isfinite(f.eps)]
    a = pd.read_csv(f'../results/dp_allsingle_{d}.csv'); a = a[np.isfinite(a.eps)]
    singles = {s: g for s, g in a.groupby('config')}
    R[d] = compare(f[f.config == 'multi'], singles)
    print(d, json.dumps(R[d], indent=0))
json.dump(R, open('../results/dp_refcheck.json', 'w'), indent=1)
