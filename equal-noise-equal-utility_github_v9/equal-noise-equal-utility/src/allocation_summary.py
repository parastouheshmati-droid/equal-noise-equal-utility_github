"""Equal-utility comparison (macro-F1 0.7 and 0.6) of the budget allocations, with user-bootstrap intervals.
Writes ../results/v3/WISDM_{ldp,noise}_within_train.npz and ../results/allocation.json"""
import json, os, numpy as np, pandas as pd
import bootstrap_users as B
C = "../results/cache/w_"; EPS = [16, 32, 64, 128, 256, 512]; V = "../results/v3/"
def wisdm_base():
    meta = pd.read_csv("../results/cache/meta_WISDM.csv")
    k = np.floor(0.7 * meta.seg_len).astype(int)
    a = meta.activity.values; ac = np.unique(a); info = json.load(open(C + "WISDM/rules.json"))
    return dict(users=meta.subject.values, labels=np.searchsorted(ac, a).astype(np.int16),
                te=np.where(meta.idx >= k)[0], evalmask=np.ones(len(meta), bool), sensors=np.array(list(info["Fs"])))
def build_wisdm():
    info = json.load(open(C + "WISDM/rules.json")); S = list(info["Fs"])
    for mech, levels in [("ldp", EPS + [float("inf")]), ("noise", [0.0, 0.5, 1.0, 2.0, 4.0])]:
        out = wisdm_base()
        for c in S + ["multi"]:
            for l in levels:
                for s in range(1 if (mech == "ldp" and np.isinf(l)) else 3):
                    z = np.load(C + f"WISDM/{mech}|{c}|{l}|{s}.npz")
                    n = 100 + s if mech == "ldp" else s; out[f"{c}|{l}|{n}|u"] = z["u"]; out[f"{c}|{l}|{n}|a"] = z["a"]
        np.savez_compressed(V + f"WISDM_{mech}_within_train.npz", **out)
if not os.environ.get("SKIP_WISDM"): build_wisdm()
res = {}
for ds in ["MHEALTH", "UCI-HAR", "MotionSense", "WISDM"]:
    info = json.load(open(C + ds + "/rules.json")); S = list(info["Fs"])
    base = dict(np.load(V + f"{ds}_ldp_within_train.npz")); off = base["labels"].min()
    res[ds] = dict(Fs=info["Fs"], ref=info["ref"], valref=info["valref"])
    for cfg in ["multi", "weighted", "top2"]:
        d = {k: base[k] for k in ["users", "labels", "te", "evalmask", "sensors"]}
        for k in base:
            p = k.split("|")
            if len(p) == 4 and p[0] != "multi" and float(p[1]) in EPS: d[k] = base[k]
        for e in EPS:
            for s in range(5):
                key = f"multi|{e}|{100 + s}"   # LDP noise seeds are numbered from 100 in the stored files
                if cfg == "multi":
                    if key + "|u" not in base: continue
                    d[key + "|u"], d[key + "|a"] = base[key + "|u"], base[key + "|a"]
                else:
                    f = C + f"{ds}/ldp|{cfg}|{e}|{s}.npz"
                    if not os.path.exists(f): continue
                    z = np.load(f); d[key + "|u"] = z["u"]; d[key + "|a"] = z["a"] + off
        tmp = f"/tmp/alloc_{ds}_{cfg}.npz"; np.savez(tmp, **d); runs, users = B.load(tmp)
        for ref in dict.fromkeys([info["ref"], info["valref"], "envelope"]):
            r = B.compare(runs, users, ref)
            res[ds][f"{cfg}|{ref}"] = {k: r[k] for k in r if k in ("d07", "d06")}
            print(ds, cfg, "vs", ref, {k: (round(v["point"], 1), round(v["lo"], 1), round(v["hi"], 1)) if isinstance(v, dict) else v
                                       for k, v in res[ds][f"{cfg}|{ref}"].items()})
json.dump(res, open("../results/allocation.json", "w"), indent=1)

# WISDM: phone streams never reach macro-F1 0.5, so the equal-utility comparison is made at 0.5 against the
# watch accelerometer (the only single sensor that reaches it) over the same user bootstrap.
def at_target(runs, users, cfg, target, W):
    c = B.curves(runs, cfg, W, True); vals = []
    for sd in sorted(c):
        t, f = c[sd]
        o = np.argsort(f, axis=1); f2 = np.take_along_axis(f, o, 1); t2 = np.take_along_axis(t, o, 1)
        v = np.array([np.interp(target, f2[b], t2[b]) for b in range(len(W))])
        v[(target < f2[:, 0]) | (target > f2[:, -1])] = np.nan; vals.append(v)
    return 100 * np.mean(vals, 0)
rng = np.random.RandomState(0); res["WISDM_at_target"] = {}
for cfg in ["multi", "weighted", "top2"]:
    runs, users = B.load(f"/tmp/alloc_WISDM_{cfg}.npz"); n = len(users)
    W = np.vstack([np.ones(n)] + [np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(1000)]).astype(float)
    rng = np.random.RandomState(0)
    for tg in [0.4, 0.5]:
        f = at_target(runs, users, "multi", tg, W); s = at_target(runs, users, "WACC", tg, W); d = f - s
        res["WISDM_at_target"][f"{cfg}|{tg}"] = dict(fused=f[0], wacc=s[0], point=d[0], lo=np.nanpercentile(d[1:], 2.5), hi=np.nanpercentile(d[1:], 97.5), valid=float(np.isfinite(d[1:]).mean()))
        print(cfg, tg, {k: round(float(v), 2) for k, v in res["WISDM_at_target"][f"{cfg}|{tg}"].items()})
for k in list(res["WISDM"]):
    if "|" in k: del res["WISDM"][k]
json.dump(res, open("../results/allocation.json", "w"), indent=1, default=float)
runs, users = B.load(V + "WISDM_noise_within_train.npz")
for l in [0.5, 1.0, 2.0]:
    for r in ["PACC", "WACC"]: print("noise gap", l, r, B.gap(runs, users, r, l))
w = B.curves(runs, "multi", np.ones((1, len(users))), False)
for c in ["PACC", "PGYR", "WACC", "WGYR", "multi"]:
    cu = B.curves(runs, c, np.ones((1, len(users))), False) if c != "multi" else w
    j = 1 if c == "multi" else 0
    print(c, "noise top1", np.round(100 * np.mean([cu[k][j][0] for k in cu], 0), 1), "F1", np.round(np.mean([cu[k][1][0] for k in cu], 0), 2))
