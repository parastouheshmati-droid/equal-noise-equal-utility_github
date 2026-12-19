"""Summary of defense_mlp_*.csv: equal noise (sigma=1, eps=128), noise law check, equal utility (per seed)."""
import numpy as np, pandas as pd, json
from equal_utility import equal_utility
out = {}
for ds in ["MotionSense", "MHEALTH", "UCI-HAR"]:
    d = pd.read_csv(f"../results/defense_mlp_{ds}.csv").rename(columns={"top1_mlp": "top1"})
    d["level"] = d.level.astype(float)
    for prot in sorted(d.protocol.unique()):
        for dfn in ["noise", "ldp"]:
            x = d[(d.protocol == prot) & (d.defense == dfn)]
            fin = x[np.isfinite(x.level)]; inf = x[~np.isfinite(x.level)]
            if len(inf): x = pd.concat([fin] + [inf.assign(seed=s) for s in fin.seed.unique()])
            m = x.groupby(["config", "level"]).top1.mean().unstack(0)
            r = {"equal_utility": equal_utility(x, f_points=(0.5, 0.6, 0.7, 0.8))}
            if dfn == "noise":
                r["sigma1"] = (round(100 * m.loc[1.0, "single"], 1), round(100 * m.loc[1.0, "multi"], 1))
                r["multi_minus_single_by_sigma"] = {k: round(100 * (m.loc[k, "multi"] - m.loc[k, "single"]), 1) for k in m.index}
            else:
                r["multi_minus_single_by_eps"] = {str(k): round(100 * (m.loc[k, "multi"] - m.loc[k, "single"]), 1) for k in m.index}
            out[f"{ds}|{prot}|{dfn}"] = r
            print(ds, prot, dfn, json.dumps(r))
json.dump(out, open("../results/defense_mlp_summary.json", "w"), indent=1)
