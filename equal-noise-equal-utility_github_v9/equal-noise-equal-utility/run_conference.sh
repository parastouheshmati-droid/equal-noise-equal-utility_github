#!/usr/bin/env bash
# Reproduces every result of the conference paper. Run from this folder:  bash run_conference.sh
# Datasets must be placed in ./data as described in data/README_DATA.md.
set -e
cd "$(dirname "$0")/src"
echo "== 1  Feature noise, five seeds (Table I, Fig. 2)"
for d in MotionSense MHEALTH UCI-HAR; do python rq4_seeds.py $d; done
echo "== 2  Local differential privacy, five seeds (Table I, Fig. 2)"
for d in MotionSense MHEALTH UCI-HAR; do python dp_defense5.py $d; done
echo "== 2b LDP for every single sensor; equal utility against all single sensors (Table II)"
for d in MotionSense MHEALTH UCI-HAR; do python dp_all_single.py $d; done
python ref_check_summary.py MotionSense MHEALTH UCI-HAR
echo "== 3  Across recording sessions, MotionSense (Fig. 2, Section VII)"
python defense_cross.py
echo "== 4  Second attacker (MLP) on all defended releases (Table IV)"
for d in MHEALTH UCI-HAR MotionSense; do python defense_mlp.py $d; done
python defense_mlp_summary.py
echo "== 5b Per-window runs for every sensor, user bootstrap, public-fit LDP, cross-session, LiRA"
for d in MHEALTH UCI-HAR MotionSense; do
  for j in "ldp within train" "noise within train" "ldp within public"; do python strengthen.py $d $j; done
  python lira.py $d 64
done
python strengthen.py MotionSense ldp cross train; python strengthen.py MotionSense noise cross train
python v3_summary.py
for d in MHEALTH UCI-HAR MotionSense; do python mlp_boot.py $d within; done; python mlp_boot.py MotionSense cross
python mlp_summary.py; python multiplicity.py
echo "== 5  Figure"
python ldp_accounting.py
mkdir -p ../figures
python fig_conf.py
echo "== 6  Noise ratios (Table IV) and check of Tables I-IV"
python noise_ratios.py
python robustness.py
python allocation.py 100000
python allocation_summary.py
python verify_paper.py
echo "Done. Results: ./results   Figure: ./figures"
