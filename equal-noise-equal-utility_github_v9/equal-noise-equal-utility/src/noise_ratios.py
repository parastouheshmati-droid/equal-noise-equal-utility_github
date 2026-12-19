#!/usr/bin/env python3
"""Noise needed for equal protection (Table IV, columns sigma_K / sigma_1; Sections V-B, VII, VIII).

For every noise seed, find the fused noise level at which fused re-identification top-1 falls to the
single-sensor top-1 at sigma_1, interpolating linearly in log(sigma); divide by sigma_1 and average
over seeds. Output: ../results/noise_ratios.json"""
import json
import numpy as np, pandas as pd

def ratio(d, sigma1):
    out = []
    for _, g in d.groupby("seed"):
        s = g[g.config == "single"].set_index("level").top1
        f = g[g.config == "multi"].set_index("level").top1.sort_index()
        f = f[f.index > 0]
        x, y, t = f.index.values.astype(float), f.values, s.loc[sigma1]
        i = next(i for i in range(len(x) - 1) if y[i] >= t >= y[i + 1])
        w = (y[i] - t) / (y[i] - y[i + 1])
        out.append(np.exp(np.log(x[i]) + w * np.log(x[i + 1] / x[i])) / sigma1)
    return round(float(np.mean(out)), 2)

res = {}
cross = pd.read_csv("../results/defense_cross_MotionSense.csv")
cross = cross[cross.defense == "noise"].assign(level=lambda t: t.level.astype(float))
for ds in ["MotionSense", "MHEALTH", "UCI-HAR"]:
    et = pd.read_csv(f"../results/rq4_seeds_{ds}.csv").rename(columns={"sigma": "level"})
    et = et.replace({"best single": "single", "all-stream fusion": "multi"})
    res[f"{ds}|within|ET"] = [ratio(et, 0.5), ratio(et, 1.0)]
    m = pd.read_csv(f"../results/defense_mlp_{ds}.csv")
    m = m[m.defense == "noise"].assign(level=lambda t: t.level.astype(float)).rename(columns={"top1_mlp": "top1"})
    for prot, g in m.groupby("protocol"):
        res[f"{ds}|{prot}|MLP"] = [ratio(g, 0.5), ratio(g, 1.0)]
res["MotionSense|cross|ET"] = [ratio(cross, 0.5), ratio(cross, 1.0)]
for k, v in res.items():
    print(f"{k:24s} sigma1=0.5: {v[0]:.2f}   sigma1=1: {v[1]:.2f}")
json.dump(res, open("../results/noise_ratios.json", "w"), indent=1)
