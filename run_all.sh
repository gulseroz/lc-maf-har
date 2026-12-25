#!/bin/bash
# Trains and analyzes all controlled experiments. Resumable: finished runs are skipped.
# Needs data/processed/{uci_har,wisdm}_processed.npz (benchmark.ipynb) and data/pamap2_processed.npz (pamap2.py prepare).
cd "$(dirname "$0")"
train() { s=train.py; [ "$2" = sensorattn ] && s=train_sensorattn.py; python3 $s . "$@" || echo "FAILED $*"; }
BASELINES="cnn1d tcn lstm transformer sensorattn"
for ds in uci_har wisdm; do for seed in 42 43 44 45 46; do
  train $ds lc_maf_har $seed tuned runs
  for v in base md mdt; do for m in $BASELINES; do train $ds $m $seed $v runs; done; done
  for m in lc_maf_har $BASELINES; do python3 calibrate_available.py . "${ds}_${m}_*_seed$seed" runs; done
done; done
for seed in 47 48 49 50 51 52 53 54 55 56; do
  train wisdm lc_maf_har $seed tuned runs_confirm; train wisdm sensorattn $seed md runs_confirm
  for m in lc_maf_har sensorattn; do python3 calibrate_available.py . "wisdm_${m}_*_seed$seed" runs_confirm; done
done
for fold in 11 12 13 14 15 16 17 18; do
  python3 pamap2.py train lc_maf_har $fold tuned
  for v in md mdt; do for m in $BASELINES; do python3 pamap2.py train $m $fold $v; done; done
  for m in lc_maf_har $BASELINES; do python3 pamap2.py calibrate "pamap2_${m}_*_seed$fold"; done
done
python3 analyze.py; python3 analyze_calibration.py; python3 analyze_confirm.py; python3 analyze_pamap2.py
