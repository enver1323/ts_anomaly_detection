# mac_ad

Standalone, pip-installable versions of the two MAC anomaly detectors developed in
`../MAC` (the TAB-benchmark fork). Includes the full training pipeline, data assembly from
TAB-format CSVs, scoring, thresholding, and TAB-compatible metrics. Nothing here imports
`ts_benchmark`.

| detector | network | origin |
|---|---|---|
| `MAC` (`--model mac`) | learnable temporal mask -> multi-scale memory backbone (series decomposition, dilated-conv scale projectors, per-scale memory, twin Autoformer decoders) -> entropy-based memory confidence gate | `MAC/ts_benchmark/baselines/self_impl/MAC/{MAC.py, MAC_model.py, layers/}`, **current working tree** of `feature/integrated_mask` (incl. uncommitted edits of 2026-06-06) |
| `MaskedAE` (`--model masked_ae`) | learnable temporal mask -> dilated-conv encoder -> 1x1 bottleneck -> mirrored dilated-conv decoder (no memory) | `MaskedAnomalyDetector` + `MAC.py` at commit `ed6e046` ("feat: polish the code", 2026-05-11; cleaned-up `be2cadf`) |

## Which versions, and why

Only the MAC runs in `MAC/result/label/MAC/` (2026-06-04..06, all `IntegratedMaskedMAC`) have
recorded results. Comparing the five full 8-dataset runs:

| run | lr | batch | TAB mean affiliation-F | mean adj-F1 | best-ratio affiliation-F | best-ratio adj-F1 |
|---|---|---|---|---|---|---|
| 1780544936 | 3e-4 | 256 | 0.5258 | 0.5655 | 0.7214 | 0.7173 |
| 1780549070 | 3e-4 | 256 | 0.5861 | 0.5896 | 0.7213 | 0.7547 |
| 1780676270 | 3e-3 | 256 | **0.6015** | 0.5997 | **0.7289** | 0.7599 |
| 1780683270 | 3e-4 | 64 | 0.5933 | 0.5835 | 0.7138 | 0.7372 |
| **1780704319** | 3e-4 | 256 | 0.5871 | **0.6024** | 0.7285 | **0.7829** |

"TAB mean" = mean over datasets x the 10 anomaly-ratio thresholds (what `test_report*.csv` shows);
"best-ratio" = per dataset, best of the 10 thresholds, then averaged.

`1780704319` is the only run of the exact current code (it started after the last source edits),
is best on adjusted F1 and ties on best-ratio affiliation-F, so `MACConfig` defaults to its
settings. `1780676270` (lr 3e-3) is marginally higher on TAB's mean affiliation-F, but it ran on
an earlier code state; pass `lr=3e-3` to try it. Per-dataset numbers of the default run
(best threshold per metric):

| dataset | affiliation-F | adj-F1 | F1 |
|---|---|---|---|
| GECCO | 0.8972 | 0.7052 | 0.3583 |
| MSL | 0.6881 | 0.7144 | 0.1697 |
| PSM | 0.8510 | 0.9250 | 0.4653 |
| PUMP | 0.7413 | 0.9067 | 0.3306 |
| SMAP | 0.5854 | 0.7316 | 0.1162 |
| SMD | 0.8379 | 0.6456 | 0.2554 |
| SWAN | 0.4575 | 0.7380 | 0.6040 |
| SWAT | 0.7699 | 0.8969 | 0.7403 |
| **mean** | **0.7285** | **0.7829** | **0.3800** |

**`MaskedAE` has no recorded results** (no logs or checkpoints from that period survive), so
its quality is unverified. Its defaults follow the last script of that version
(`MAC_all.sh @ ed6e046`: lr 3e-3, batch 256, window 100, 15 epochs). An intermediate variant
with a memory module at the AE bottleneck was never committed and could not be recovered.

## Install

```bash
pip install -e .            # or: pip install -r requirements.txt
pip install -e .[test] && pytest tests
```

## Python API

```python
from mac_ad import MAC, MaskedAE, load_dataset, evaluate, fix_random_seed

ds = load_dataset(
    "PSM.csv",
    data_dir="../MAC/dataset/anomaly_detect/data",
    meta_path="../MAC/dataset/anomaly_detect/DETECT_META.csv",  # train/test border = train_lens
)
fix_random_seed(2021)
det = MAC(device="cuda:0")              # any MACConfig field can be overridden: MAC(lr=3e-3, n_mem=32)
det.fit(ds.train)                       # (T, D) array or DataFrame
preds, scores = det.predict(ds.test)    # {anomaly_ratio: 0/1 labels}, point-wise scores
results = evaluate(ds.test_labels, preds, scores)   # {ratio: {affiliation_f, adjust_f_score, ...}}

scores = det.score(any_series)          # scores only
det.save("psm_mac.pt"); det = MAC.load("psm_mac.pt")
```

Arrays work without the TAB files too: `MAC().fit(train_array)`, with `load_dataset(path, train_ratio=0.5)`
or `train_len=...` for other CSVs (wide CSVs with an optional `label` column are accepted).

## CLI

```bash
python -m mac_ad --model mac \
  --data-dir ../MAC/dataset/anomaly_detect/data --meta ../MAC/dataset/anomaly_detect/DETECT_META.csv \
  --datasets PSM.csv GECCO.csv --device cuda:0 --out runs/mac --cache-dir cache \
  [--params '{"lr": 3e-3}'] [--save-model] [--save-scores]

DEVICE=cuda:1 sh scripts/run_mac.sh        # all 8 datasets, default settings
DEVICE=cuda:1 sh scripts/run_masked_ae.sh
```

Outputs: `metrics.csv` (dataset x anomaly ratio), `summary.csv` (best ratio per dataset by
`--select-metric`, default `affiliation_f`), `run_config.json`. `--cache-dir` stores parsed
CSVs as `.npz` (SMD.csv is 1.3 GB of text, so parsing it once saves time).

## Pipeline (identical for both detectors)

1. **Data assembly** (`mac_ad/data.py`): TAB long-format CSV (`date,data,cols`, one block per
   column, `label` block last) -> wide array; split at `train_lens` from `DETECT_META.csv`.
2. **fit**: `StandardScaler` on the full train series -> chronological 80/20 train/val split ->
   stride-1 windows of `n_window` (shuffled for training) -> AdamW (wd 1e-5) + StepLR(5, 0.9),
   grad-clip max-norm annealed 5 -> 1 over the first epoch, early stopping on val loss
   (patience 5, best weights restored).
   - MAC loss: recon MSE + 0.5 x masked-region MSE + 1e-2 x memory entropy + mask sparsity/smoothness + 1e-3 x memory diversity.
   - MaskedAE loss: mask-weighted recon MSE + mask sparsity/smoothness.
3. **Scoring** (`mac_ad/scoring.py`): point-wise squared residuals -> per-feature robust
   normalisation `relu((r - median) / IQR)` fitted on the train split (<= 200k sampled rows) ->
   channel aggregation `0.7 * mean + 0.3 * mean(top-ceil(sqrt(D)))` -> overlapping windows folded
   back to timesteps with the `mean_max` blend.
4. **Labels**: for each anomaly ratio r, flag test points above the (100 - r)-th percentile of
   the combined train + test scores (ratios 0.1 ... 25 by default).

## Verification

- **A/B against the original code** (same seed, CPU, GECCO slice, 3 epochs): for both
  detectors the trained weights and normaliser statistics are bit-identical to the original
  TAB adapters, the 0/1 labels are identical at every ratio, and scores agree within float32
  rounding (max abs diff ~1e-5 on scores of scale ~4000; batched vs. whole-tensor reductions).
- **Metrics** match TAB's `classification_metrics_label` exactly (F1, point-adjusted P/R/F1,
  affiliation-F) on 200 random cases.
- `tests/` covers the vectorised score folding and point adjustment against the original loop
  implementations, residual subsampling, CSV parsing/splitting/caching, fit/predict/save/load and
  seeded determinism.
- Not done here: a full-length GPU rerun to reproduce the leaderboard numbers.

## Differences from the original adapters (behaviour-preserving)

- Residuals are processed batch by batch and the normaliser's 200k-row sample is gathered while
  streaming, instead of concatenating all windows in memory (the original needed ~10 GB+ per
  tensor on SMD/SWAT). The random draw is the same, so the statistics are identical.
- `windows_to_point_scores` and point adjustment are vectorised with the same summation order.
- Dropped dead code: DTW / k-means weighting (unused in both versions), `MAC_constants` per-dataset
  LR map (the runs passed `lr` explicitly), POT/SPOT, the TranAD-era backup model.
- `state_dict` keys are unchanged, so checkpoints such as `MAC/checkpoints/mac/*_w100.pth`
  load into `MAC().build_model(D)` directly.
- On a busy CPU box, set `OMP_NUM_THREADS` (PyTorch otherwise spawns one thread per core).
