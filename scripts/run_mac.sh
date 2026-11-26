#!/usr/bin/env bash
# MAC (masked multi-scale memory backbone) on the 8 multivariate datasets used for the leaderboard.
# Defaults = best recorded run (lr 3e-4, batch 256, window 100, 15 epochs, patience 5).
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:-../MAC/dataset/anomaly_detect}"
DEVICE="${DEVICE:-cuda:0}"

python -m mac_ad \
  --model mac \
  --data-dir "$DATA_ROOT/data" \
  --meta "$DATA_ROOT/DETECT_META.csv" \
  --datasets PSM.csv SMD.csv SWAN.csv SWAT.csv GECCO.csv MSL.csv PUMP.csv SMAP.csv \
  --params '{"n_window": 100, "num_epochs": 15, "batch_size": 256, "lr": 0.0003, "patience": 5}' \
  --device "$DEVICE" \
  --cache-dir cache \
  --out "runs/mac" \
  "$@"
