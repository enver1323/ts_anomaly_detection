#!/usr/bin/env bash
# Masked conv autoencoder (MAC_model.MaskedAnomalyDetector @ ed6e046) on the 8 multivariate datasets.
# Settings follow that version's last benchmark script (MAC_all.sh @ ed6e046).
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:-../MAC/dataset/anomaly_detect}"
DEVICE="${DEVICE:-cuda:0}"

python -m mac_ad \
  --model masked_ae \
  --data-dir "$DATA_ROOT/data" \
  --meta "$DATA_ROOT/DETECT_META.csv" \
  --datasets PSM.csv SMD.csv SWAN.csv SWAT.csv GECCO.csv MSL.csv PUMP.csv SMAP.csv \
  --params '{"n_window": 100, "num_epochs": 15, "batch_size": 256, "lr": 0.003, "patience": 5}' \
  --device "$DEVICE" \
  --cache-dir cache \
  --out "runs/masked_ae" \
  "$@"
