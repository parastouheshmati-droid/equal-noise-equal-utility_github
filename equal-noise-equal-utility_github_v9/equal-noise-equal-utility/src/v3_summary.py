"""Collects every v3 result used in the paper (user-bootstrap CIs, public-fit, cross-session, LiRA).
Output: ../results/v3/summary.json"""
import json, os, numpy as np, pandas as pd, bootstrap_users as B
REF = {"MotionSense": "GRV", "MHEALTH": "WRIST", "UCI-HAR": "TACC"}
out = {}
def run(ds, dfn, prot, fit, ref, Bn=1000):
    f = f"../results/v3/{ds}_{dfn}_{prot}_{fit}.npz"
    if not os.path.exists(f): return None
    runs, users = B.load(f); return dict(n_users=len(users), **B.compare(runs, users, ref, Bn, defense=dfn))
for ds in REF:
    for dfn in ["ldp", "noise"]:
        f = f"../results/v3/{ds}_{dfn}_within_train.npz"
        if not os.path.exists(f): continue
        runs, users = B.load(f)
        for ref in [REF[ds], "envelope"]:
            out[f"{ds}|{dfn}|within|train|{ref}"] = dict(n_users=len(users), **B.compare(runs, users, ref, 1000, defense=dfn))
        if dfn == "noise":
            for lev in [0.5, 1.0, 2.0]: out[f"{ds}|noise|gap|{lev}"] = B.gap(runs, users, REF[ds], lev)
    for ref in [REF[ds], "envelope"]:
        r = run(ds, "ldp", "within", "public", ref)
        if r: out[f"{ds}|ldp|within|public|{ref}"] = r
for dfn in ["ldp", "noise"]:
    f = f"../results/v3/MotionSense_{dfn}_cross_train.npz"
    if os.path.exists(f):
        runs, users = B.load(f)
        # most identifiable single sensor across sessions without defense
        lev0 = np.inf if dfn == "ldp" else 0.0
        W = np.ones((1, len(users)))
        acc = {c: float(np.mean([B.metrics(runs[(c, l, s)], W)[0][0] for (cc, l, s) in runs if cc == c and l == lev0]))
               for c in {c for (c, _, _) in runs}}
        out[f"MotionSense|{dfn}|cross|acc0"] = acc
        for ref in ["GRV", "GYR", "envelope"]:
            out[f"MotionSense|{dfn}|cross|train|{ref}"] = dict(n_users=len(users), **B.compare(runs, users, ref, 1000, defense=dfn))
        if dfn == "noise":
            for ref in ["GRV", "GYR"]: out[f"MotionSense|noise|cross|gap1|{ref}"] = B.gap(runs, users, ref, 1.0)
for ds in REF:
    f = f"../results/v3/lira_{ds}_64.csv"
    if os.path.exists(f):
        x = pd.read_csv(f); g = x.groupby(["config", "eps"]).mean(numeric_only=True).round(4)
        out[f"lira|{ds}"] = {f"{c}|{e}": r.to_dict() for (c, e), r in g.iterrows()}
json.dump(out, open("../results/v3/summary.json", "w"), indent=1)
for k, v in out.items(): print(k, v)
