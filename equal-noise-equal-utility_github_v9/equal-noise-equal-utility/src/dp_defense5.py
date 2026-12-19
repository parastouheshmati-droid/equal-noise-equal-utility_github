"""Within-session LDP rerun with five noise seeds (100-104); identical to dp_defense.py otherwise.
Output: ../results/dp5_<dataset>.csv"""
import sys, dp_defense as D, pandas as pd
D.SEEDS = [100, 101, 102, 103, 104]
orig = pd.DataFrame.to_csv
def to_csv(self, path, *a, **k): return orig(self, path.replace('/dp_', '/dp5_'), *a, **k)
pd.DataFrame.to_csv = to_csv
D.main(sys.argv[1])
