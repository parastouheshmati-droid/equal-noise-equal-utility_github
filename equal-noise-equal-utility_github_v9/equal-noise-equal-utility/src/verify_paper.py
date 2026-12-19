#!/usr/bin/env python3
"""Checks the numbers printed in Tables I-III and V (attacker comparison) against the files in ../results (no datasets needed).
Run from src/:  python verify_paper.py"""
import json, sys
import numpy as np, pandas as pd

R = "../results/"
J = lambda f: json.load(open(R + f))
n = bad = 0
def check(tag, got, paper, tol):
    global n, bad
    n += 1
    if not np.all(np.abs(np.array(got, float) - np.array(paper, float)) <= tol + 1e-9):
        bad += 1; print("MISMATCH", tag, "results:", got, "paper:", paper)

# Table I: (top1 S, top1 F, F1 S, F1 F)
T1 = {
 "MotionSense": {"n0":(80.1,93.4,.85,.92),"n0.5":(50.5,73.3,.75,.89),"n1":(31.7,47.2,.60,.70),"n2":(16.2,19.8,.41,.54),"n4":(8.0,8.3,.26,.36),
   "e16":(7.6,5.8,.29,.26),"e64":(20.8,14.9,.57,.52),"e128":(30.8,27.5,.67,.68),"e256":(40.7,42.4,.72,.80),"e512":(48.1,56.8,.75,.85),"einf":(61.5,84.0,.78,.89)},
 "MHEALTH": {"n0":(96.2,97.6,.84,.98),"n0.5":(80.4,93.5,.82,.96),"n1":(45.6,70.8,.73,.92),"n2":(18.9,29.6,.52,.69),"n4":(10.9,13.3,.28,.32),
   "e16":(11.5,11.0,.24,.23),"e64":(21.2,19.3,.53,.60),"e128":(34.2,32.1,.65,.75),"e256":(49.6,55.0,.70,.85),"e512":(64.3,75.3,.73,.90),"einf":(83.7,96.7,.74,.97)},
 "UCI-HAR": {"n0":(82.2,78.0,.89,.92),"n0.5":(35.4,45.4,.86,.90),"n1":(17.5,23.9,.79,.84),"n2":(6.7,8.8,.62,.68),"n4":(4.0,4.5,.40,.45),
   "e16":(4.3,3.9,.39,.35),"e64":(8.8,7.0,.68,.61),"e128":(14.9,12.3,.76,.73),"e256":(22.4,20.6,.81,.81),"e512":(30.8,30.4,.83,.85),"einf":(48.4,54.3,.86,.90)}}
for ds, rows in T1.items():
    a = pd.read_csv(R + f"rq4_seeds_{ds}.csv").groupby(["config","sigma"])[["top1","f1"]].mean()
    b = pd.read_csv(R + f"dp5_{ds}.csv").groupby(["config","eps"])[["top1","f1"]].mean()
    for k, p in rows.items():
        t, lv = (a, float(k[1:])) if k[0] == "n" else (b, float(k[1:]))
        s, f = (("best single","all-stream fusion") if k[0] == "n" else ("single","multi"))
        x, y = t.loc[(s, lv)], t.loc[(f, lv)]
        check(f"T1 {ds} {k} top1", [100*x.top1, 100*y.top1], p[:2], 0.05)
        check(f"T1 {ds} {k} F1", [x.f1, y.f1], p[2:], 0.005)

# Table II: equal utility at macro-F1 0.7 (point, lo, hi)
S, B = J("v3/summary.json"), J("v3/bonferroni.json")
ref = {"MotionSense":"GRV","MHEALTH":"WRIST","UCI-HAR":"TACC"}
T2 = {("MotionSense","ldp"):[(-7.0,-14.2,-1.1),(10.1,4.6,15.1)], ("MotionSense","noise"):[(3.7,-.5,8.0),(11.2,6.3,16.5)],
      ("MHEALTH","ldp"):[(-21.4,-40.8,-4.9),(2.6,-2.0,6.7)], ("MHEALTH","noise"):[(-10.4,-20.9,-1.8),(2.0,-4.0,7.7)],
      ("UCI-HAR","ldp"):[(.6,-1.3,2.4),(.6,-1.3,2.4)], ("UCI-HAR","noise"):[(-1.2,-3.0,.6),(-1.2,-3.0,.6)]}
def ci(d): return [d["point"], d["lo"], d["hi"]]
for (ds, dfn), p in T2.items():
    for r, pv in zip([ref[ds], "envelope"], p):
        check(f"T2 {ds} {dfn} {r}", ci(S[f"{ds}|{dfn}|within|train|{r}"]["d07"]), pv, 0.051)
for dfn, p in {"ldp":[(-1.4,-5.6,3.0),(6.9,2.2,12.2)], "noise":[(4.4,-1.0,9.2),(8.7,5.4,14.4)]}.items():
    for r, pv in zip(["GRV","envelope"], p):
        check(f"T2 across {dfn} {r}", ci(S[f"MotionSense|{dfn}|cross|train|{r}"]["d07"]), pv, 0.051)
dagger = {"MotionSense|ldp|within|envelope","MotionSense|noise|within|envelope","MHEALTH|ldp|within|WRIST",
          "MotionSense|ldp|cross|envelope","MotionSense|noise|cross|envelope"}
check("T2 Bonferroni daggers", [int((v["lo"] > 0 or v["hi"] < 0) == (k in dagger)) for k, v in B.items()], [1]*16, 0)

# Table III: LiRA, 64 shadows (AUC S,F ; TPR% S,F)
T3 = {"MotionSense":[(.880,.830,20.0,2.7),(.601,.557,2.7,1.5)], "MHEALTH":[(.879,.884,17.3,25.5),(.644,.621,3.5,2.9)],
      "UCI-HAR":[(.931,.983,38.1,79.7),(.574,.563,1.8,1.9)]}
for ds, (clean, ldp) in T3.items():
    g = pd.read_csv(R + f"v3/lira_{ds}_64.csv").groupby(["config","eps"])[["lira_auc","lira_tpr1"]].mean()
    for tag, t, p in [("no noise", g.loc[(slice(None), np.inf), :].groupby("config").max(), clean),
                      ("LDP", g[np.isfinite(g.index.get_level_values("eps"))].groupby("config").max(), ldp)]:
        check(f"T3 {ds} {tag} AUC", [t.loc["single"].lira_auc, t.loc["multi"].lira_auc], p[:2], 0.0005)
        check(f"T3 {ds} {tag} TPR", [100*t.loc["single"].lira_tpr1, 100*t.loc["multi"].lira_tpr1], p[2:], 0.05)

# Table IV
M, N = J("v3/mlp_summary.json"), J("noise_ratios.json")
T4 = [('MotionSense', 'within', 'ET', 15.6, 12.9, 18.7, 1.83, 1.48, -7.0, -14.2, -1.1),
      ('MotionSense', 'within', 'MLP', 21.9, 19.9, 24.1, 2.25, 1.74, -3.3, -10.4, 2.0),
      ('MHEALTH', 'within', 'ET', 25.1, 17.3, 34.4, 1.49, 1.53, -21.4, -40.8, -4.9),
      ('MHEALTH', 'within', 'MLP', 27.4, 21.3, 34.0, 2.03, 1.79, -18.9, -33.8, -4.7),
      ('UCI-HAR', 'within', 'ET', 6.4, 4.4, 8.8, 1.38, 1.34, 0.6, -1.3, 2.4),
      ('UCI-HAR', 'within', 'MLP', 9.2, 7.1, 11.3, 1.49, 1.47, 0.2, -1.8, 2.2),
      ('MotionSense', 'cross', 'ET', 10.8, 5.9, 15.6, 1.91, 1.56, -1.7, -6.6, 2.4),
      ('MotionSense', 'cross', 'MLP', 15.4, 11.1, 19.9, 2.43, 1.9, 0.8, -4.0, 5.4)]
for ds, pr, att, g, gl, gh, r05, r1, d, dl, dh in T4:
    m = M[f"{ds}|{pr}|{att}"]
    check(f"T4 {ds} {pr} {att} gap", ci(m["gap1"]), [g, gl, gh], 0.051)
    check(f"T4 {ds} {pr} {att} ratios", N[f"{ds}|{pr}|{att}"], [r05, r1], 0.005)
    check(f"T4 {ds} {pr} {att} D0.7", ci(m["ldp_d07"]), [d, dl, dh], 0.051)


# Allocation table (IV), WISDM text and robustness table (VI)
n0, bad = n, bad
A = J("allocation.json")
T = {"MotionSense": [(10.1,4.6,15.1),(8.6,3.2,13.9),(6.1,.4,10.5)], "MHEALTH": [(2.6,-2.0,6.7),(-2.3,-5.8,1.0),(2.4,-1.2,5.9)],
     "UCI-HAR": [(.6,-1.3,2.4),(0.0,-1.5,1.3),(.6,-.9,2.0)]}
for ds, rows in T.items():
    for cfg, p in zip(["multi","weighted","top2"], rows):
        check(f"T4 {ds} {cfg}", ci(A[ds][f"{cfg}|envelope"]["d07"]), p, 0.051)
for cfg, p in zip(["multi","weighted","top2"], [(16.0,12.2,20.2),(-1.2,-3.3,.2),(-1.6,-3.7,-.3)]):
    check(f"T4 WISDM {cfg}", ci(A["WISDM_at_target"][f"{cfg}|0.5"]), p, 0.051)
for cfg, p in zip(["multi","weighted","top2"], [32.7,15.6,15.1]):
    check(f"WISDM fused top1 {cfg}", A["WISDM_at_target"][f"{cfg}|0.5"]["fused"], p, 0.051)
RB = J("robustness.json")
pooled = {"MotionSense":("GRV",[31.7,47.2,38.7,57.2],[4.4,-2.6,-3.9,-5.9]), "MHEALTH":("WRIST",[45.6,70.8,60.2,83.1],[6.9,-.8,-.7,-5.9]),
          "UCI-HAR":("TACC",[17.5,23.9,25.8,33.8],[.3,-2.3,-3.6,-5.4])}
for ds, (ref, mwv, gap) in pooled.items():
    got = {c: 100*np.mean([RB[k] for k in RB if k.startswith(f"multiwindow|{ds}|{c}|noise|1.0|")], 0) for c in [ref,"multi"]}
    check(f"T6 {ds} pooled", [got[ref][0], got["multi"][0], got[ref][1], got["multi"][1]], mwv, 0.051)
    g = [100*(np.mean([RB[k][0] for k in RB if k.startswith(f"pca|{ds}|{d}|multi|128|")]) - np.mean([RB[k][0] for k in RB if k.startswith(f"pca|{ds}|{d}|{ref}|128|")])) for d in [4,8,12,16]]
    check(f"T6 {ds} PCA", g, gap, 0.051)
W = R + "cache/w_WISDM/"
load = lambda f: np.array(json.load(open(W + f)))
mwv = {c: np.mean([load(f"mw|{c}|noise|1.0|{s}.json") for s in range(3)], 0)*100 for c in ["PACC","multi"]}
check("T6 WISDM pooled", [mwv["PACC"][0], mwv["multi"][0], mwv["PACC"][1], mwv["multi"][1]], [21.5,29.1,34.5,46.6], 0.051)
pc = lambda c, d: np.mean([load(f"pca|{d}|{c}|{s}.json")[0] for s in range(3)])*100
check("T6 WISDM PCA", [pc("multi",d)-pc("PACC",d) for d in [4,8,12,16]], [3.5,-5.1,-9.1,-11.7], 0.051)
z = np.load(R + "v3/WISDM_noise_within_train.npz"); u = z["users"][z["te"]]
top = lambda c, l: 100*np.mean([(z[f"{c}|{l}|{s}|u"] == u).mean() for s in range(3)])
for c, p in [("multi",[97.1,65.1,29.1]), ("PACC",[91.4,45.9,21.5])]:
    check(f"WISDM noise {c}", [top(c,l) for l in [0.0,0.5,1.0]], p, 0.051)
check("WISDM noise WACC", [top("WACC",l) for l in [0.5,1.0]], [27.0,11.5], 0.051)
print(f"all tables: {n - bad}/{n} checks passed")
sys.exit(1 if bad else 0)
