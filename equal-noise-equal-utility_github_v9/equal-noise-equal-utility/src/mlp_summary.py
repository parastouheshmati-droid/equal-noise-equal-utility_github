"""User-bootstrap intervals for the MLP attacker (Table IV): equal-noise gap at sigma=1 and equal-utility
difference at macro-F1 0.7 under LDP, against the same reference as the ET rows; ET values for comparison.
Output: ../results/v3/mlp_summary.json"""
import json, os, numpy as np, bootstrap_users as B
REF = {"MotionSense": "GRV", "MHEALTH": "WRIST", "UCI-HAR": "TACC"}
out = {}
for ds, prot, ref in [(d, "within", REF[d]) for d in REF] + [("MotionSense", "cross", "GYR")]:
    for att, pre in [("MLP", "mlp_"), ("ET", "")]:
        fn = (lambda dfn: f"../results/v3/mlp_{ds}_{dfn}_{prot}.npz") if att == "MLP" else (lambda dfn: f"../results/v3/{ds}_{dfn}_{prot}_train.npz")
        if not os.path.exists(fn("ldp")): continue
        rn, un = B.load(fn("noise")); rl, ul = B.load(fn("ldp"))
        g = B.gap(rn, un, ref, 1.0); e = B.compare(rl, ul, ref, 1000, defense="ldp")["d07"]
        out[f"{ds}|{prot}|{att}"] = dict(gap1=g, ldp_d07=e)
        print(ds, prot, att, g, e, flush=True)
json.dump(out, open("../results/v3/mlp_summary.json", "w"), indent=1)
