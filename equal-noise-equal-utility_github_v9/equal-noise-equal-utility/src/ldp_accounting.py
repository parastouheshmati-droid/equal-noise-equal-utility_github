"""User-level accounting for the per-window LDP release (conference paper, Section VI-A).
The analytic Gaussian mechanism with L2 sensitivity Delta and noise s.d. s is exactly mu-GDP with
mu = Delta / s (Dong, Roth & Su, JRSS-B 2022); k releases compose to mu*sqrt(k).
Checks mu*s = Delta is constant per configuration in ../results/dp5_*.csv, then prints the
per-window mu and the user-level epsilon (delta = 1e-5) for 1 min, 10 min and 1 h of
non-overlapping 2.56 s windows. Run from src/:  python ldp_accounting.py"""
import numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
DELTA = 1e-5
def delta(eps, mu): return norm.cdf(-eps / mu + mu / 2) - np.exp(eps + norm.logcdf(-eps / mu - mu / 2))
def mu_of(eps): return brentq(lambda m: delta(eps, m) - DELTA, 1e-4, 500)
def eps_of(mu): return brentq(lambda e: delta(e, mu) - DELTA, 0, mu * mu + 50 * mu + 50)
for d in ['MotionSense', 'MHEALTH', 'UCI-HAR']:
    x = pd.read_csv(f'../results/dp5_{d}.csv'); x = x[np.isfinite(x.eps)]
    D = (x.sigma * x.eps.map(mu_of)).groupby(x.config).agg(['min', 'max'])
    print(d, 'Delta = mu * sigma per config (min, max):', D.round(4).to_dict('index'))
per_min = 60 / 2.56
for e in [4, 16, 32, 64, 128, 256, 512]:
    m = mu_of(e)
    print(f'eps/window={e:4d}  mu={m:6.2f}  user eps: 1 min={eps_of(m*np.sqrt(per_min)):9.0f}  '
          f'10 min={eps_of(m*np.sqrt(10*per_min)):9.0f}  1 h={eps_of(m*np.sqrt(60*per_min)):9.0f}')
for t in [1, 4, 8]:
    m = mu_of(t) / np.sqrt(per_min); print(f'user eps {t} per minute -> per-window eps {eps_of(m):.2f}')
