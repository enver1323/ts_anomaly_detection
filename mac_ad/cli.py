"""
Train + evaluate a detector on TAB-format datasets.

    python -m mac_ad --model mac \
        --data-dir ../MAC/dataset/anomaly_detect/data \
        --meta ../MAC/dataset/anomaly_detect/DETECT_META.csv \
        --datasets PSM.csv GECCO.csv --device cuda:0 --out runs/mac

Writes <out>/metrics.csv (one row per dataset x anomaly ratio), <out>/summary.csv (best ratio
per dataset by --select-metric) and, with --save-model / --save-scores, the fitted detectors
and test scores.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import traceback
from typing import Dict, List

import numpy as np

from .data import load_dataset
from .detectors import DETECTORS, get_detector
from .metrics import evaluate
from .training import fix_random_seed

METRIC_ORDER = [
    "affiliation_f",
    "adjust_f_score",
    "f_score",
    "auc_roc",
    "auc_pr",
    "affiliation_precision",
    "affiliation_recall",
    "adjust_precision",
    "adjust_recall",
    "precision",
    "recall",
]


def _parse_args(argv=None):
    p = argparse.ArgumentParser(prog="mac_ad", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(DETECTORS), default="mac")
    p.add_argument("--datasets", nargs="+", required=True, help="CSV file names (relative to --data-dir) or paths")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--meta", default=None, help="DETECT_META.csv with train_lens per file")
    p.add_argument("--train-ratio", type=float, default=None, help="fallback train/test split if no --meta")
    p.add_argument("--params", default="{}", help="JSON dict of config overrides, e.g. '{\"lr\": 3e-4}'")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--out", default="runs")
    p.add_argument("--cache-dir", default=None, help="cache parsed CSVs as .npz here")
    p.add_argument("--select-metric", default="affiliation_f", help="metric used to pick the best ratio in summary.csv")
    p.add_argument("--save-model", action="store_true")
    p.add_argument("--save-scores", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def _write_csv(path: str, rows: List[Dict], fields: List[str]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    args = _parse_args(argv)
    params = json.loads(args.params)
    if args.device:
        params["device"] = args.device
    if args.quiet:
        params["verbose"] = False
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump({**vars(args), "params": params}, f, indent=2)

    detector_cls = get_detector(args.model)
    rows, summary = [], []
    fields = ["dataset", "model", "anomaly_ratio"] + METRIC_ORDER + ["fit_time", "inference_time"]

    for file in args.datasets:
        print(f"===== {args.model} on {file}")
        try:
            ds = load_dataset(file, args.data_dir, args.meta, train_ratio=args.train_ratio, cache_dir=args.cache_dir)
            print(ds)
            fix_random_seed(args.seed)
            det = detector_cls(**params)

            t0 = time.time()
            det.fit(ds.train)
            t1 = time.time()
            preds, scores = det.predict(ds.test)
            t2 = time.time()

            if args.save_model:
                det.save(os.path.join(args.out, f"{ds.name}.{args.model}.pt"))
            if args.save_scores:
                np.save(os.path.join(args.out, f"{ds.name}.scores.npy"), scores)

            if ds.test_labels is None:
                print("  no labels; skipping evaluation")
                continue
            results = evaluate(ds.test_labels, preds, scores)
            ds_rows = []
            for ratio, m in results.items():
                row = {"dataset": ds.name, "model": args.model, "anomaly_ratio": ratio, **m}
                row.update(fit_time=round(t1 - t0, 2), inference_time=round(t2 - t1, 2))
                ds_rows.append(row)
            rows.extend(ds_rows)

            valid = [r for r in ds_rows if not math.isnan(r.get(args.select_metric, float("nan")))]
            if valid:
                best = max(valid, key=lambda r: r[args.select_metric])
                summary.append(best)
                print(
                    f"  best by {args.select_metric}: ratio={best['anomaly_ratio']}  "
                    + "  ".join(f"{k}={best[k]:.4f}" for k in METRIC_ORDER[:5])
                )
        except Exception:  # keep going with the other datasets
            traceback.print_exc()
        _write_csv(os.path.join(args.out, "metrics.csv"), rows, fields)
        _write_csv(os.path.join(args.out, "summary.csv"), summary, fields)

    if summary:
        print(f"\n===== summary ({args.model}, best ratio per dataset by {args.select_metric})")
        cols = METRIC_ORDER[:5]
        print("dataset".ljust(10) + "ratio".rjust(7) + "".join(c[:14].rjust(16) for c in cols))
        for r in summary:
            print(r["dataset"].ljust(10) + str(r["anomaly_ratio"]).rjust(7) + "".join(f"{r[c]:16.4f}" for c in cols))
        means = {c: np.nanmean([r[c] for r in summary]) for c in cols}
        print("MEAN".ljust(17) + "".join(f"{means[c]:16.4f}" for c in cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
