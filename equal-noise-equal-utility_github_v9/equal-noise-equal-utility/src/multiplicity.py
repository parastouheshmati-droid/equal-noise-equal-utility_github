"""Bonferroni check for the 16 intervals of Table II (family-wise alpha 0.05, i.e. 0.05/16 per interval).
Output: ../results/v3/bonferroni.json"""
import json, numpy as np, bootstrap_users as B
REF = {"MotionSense": "GRV", "MHEALTH": "WRIST", "UCI-HAR": "TACC"}
cells = [(d, f, "within", r) for d in REF for f in ["ldp", "noise"] for r in [REF[d], "envelope"]] + \
        [("MotionSense", f, "cross", r) for f in ["ldp", "noise"] for r in ["GRV", "envelope"]]
lo, hi = 100 * 0.05 / 16 / 2, 100 - 100 * 0.05 / 16 / 2; out = {}
for d, f, prot, r in cells:
    runs, users = B.load(f"../results/v3/{d}_{f}_{prot}_train.npz")
    v = B.compare(runs, users, r, 4000, seed=1, defense=f, raw=True)["d07"]
    out[f"{d}|{f}|{prot}|{r}"] = dict(point=round(float(v[0]), 2), lo=round(float(np.percentile(v[1:], lo)), 2), hi=round(float(np.percentile(v[1:], hi)), 2))
    print(f"{d}|{f}|{prot}|{r}", out[f"{d}|{f}|{prot}|{r}"], flush=True)
json.dump(out, open("../results/v3/bonferroni.json", "w"), indent=1)
