# Equal Noise or Equal Utility?

Code and results for the paper *Equal Noise or Equal Utility? Sizing Local Differential Privacy for
Fused Wearable Sensors* (Parastoo Heshmati, Vahideh Moghtadaiee).

We compare single wearable sensor streams with all-stream feature-level fusion under Gaussian feature
perturbation and per-window (ε, δ = 1e-5) local differential privacy, on MotionSense, MHEALTH, UCI-HAR and WISDM.

## Quick check (no datasets needed)

```bash
pip install -r requirements.txt
cd src
python verify_paper.py   # compares the values of Tables I-IV with results/
```

## Full run

1. Download the datasets as described in [`data/README_DATA.md`](data/README_DATA.md) (Python 3.10+).
2. `bash run_conference.sh` (takes hours on a CPU). It overwrites the files in `results/`.

Seeds are fixed. Other library versions may change the last digits; `verify_paper.py` will report that.

## Paper to code (run from `src/`)

| Paper | Script | Output in `results/` |
|---|---|---|
| Table I, feature noise | `rq4_seeds.py <dataset>` | `rq4_seeds_*.csv` |
| Table I, LDP | `dp_defense5.py <dataset>` | `dp5_*.csv` |
| Fig. 2 | `fig_conf.py` | `../figures/fig_defense_plane.pdf` |
| Sec. VI-D, every single sensor | `dp_all_single.py`, `ref_check_summary.py` | `dp_allsingle_*.csv`, `dp_refcheck.json` |
| Cross-session (Sec. VII) | `defense_cross.py` | `defense_cross_MotionSense.csv` |
| MLP attacker (Sec. VIII) | `defense_mlp.py`, `defense_mlp_summary.py` | `defense_mlp_*` |
| Per-window predictions | `strengthen.py <dataset> <ldp\|noise> <within\|cross> <train\|public>` | `v3/*.npz` |
| Table II, user bootstrap, public-fit LDP | `bootstrap_users.py`, `v3_summary.py` | `v3/summary.json` |
| Table II, Bonferroni | `multiplicity.py` | `v3/bonferroni.json` |
| Table III, LiRA (64 shadows) | `lira.py <dataset> 64` | `v3/lira_*_64.csv` |
| Table IV, intervals | `mlp_boot.py`, `mlp_summary.py` | `v3/mlp_*` |
| Table IV, noise ratios | `noise_ratios.py` | `noise_ratios.json` |
| Validation-selected reference, PCA dimension, multi-window attacker | `robustness.py` | `robustness.json` |
| WISDM and sensor-aware budget allocation | `wisdm.py`, `allocation.py 100000`, `allocation_summary.py` | `allocation.json`, `cache/` |
| Sec. VI-A, privacy composition | `ldp_accounting.py` | printed |

Shared modules: `multisensor_privacy.py` (loaders, features, splits), `revision.py` (attacker, MotionSense
trials), `dp_defense.py` (LDP mechanism), `neural_attack.py` (MLP), `equal_utility.py`, `plot_style.py`.
`figures/fig_pipeline.pdf` (Fig. 1) is a hand-made diagram with no generating script.

## Scope of the privacy guarantee

The guarantee is **per window**; it composes over time (about ε ≈ 890 per minute at ε = 64 per window).
The projection and clipping constants are treated as public. This is research code, not a deployable
privacy library.

Feature-noise standardization constants are fitted on the attacker's training windows only.

WISDM uses 50 trees and three noise seeds; phone and watch streams are aligned by sample index.

Note: spectral band edges of the features follow each dataset's sampling rate (50 Hz; 20 Hz for WISDM, set in `wisdm.py`).
