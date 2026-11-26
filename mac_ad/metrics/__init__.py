"""
Evaluation metrics, matching the TAB benchmark definitions used for the MAC leaderboard:

- f_score / precision / recall:       point-wise, on the positive class
- adjust_*:                           point-adjusted (an anomaly segment counts as fully detected
                                      if any of its points is flagged)
- affiliation_*:                      affiliation precision / recall / F1
- auc_roc / auc_pr:                   threshold-free, on the continuous scores
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn import metrics as skm

from .affiliation import convert_vector_to_events, pr_from_events


def point_adjust(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Mark every ground-truth anomaly segment that contains at least one detection as detected."""
    actual = np.asarray(actual).astype(bool)
    adjusted = np.asarray(predicted).astype(int).copy()
    if not actual.any():
        return adjusted
    padded = np.concatenate([[False], actual, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    for start, stop in zip(edges[0::2], edges[1::2]):
        if adjusted[start:stop].any():
            adjusted[start:stop] = 1
    return adjusted


def _prf(actual: np.ndarray, predicted: np.ndarray):
    p, r, f, _ = skm.precision_recall_fscore_support(actual, predicted, zero_division=0)
    if len(p) < 2:  # only one class present in both vectors
        return 0.0, 0.0, 0.0
    return float(p[1]), float(r[1]), float(f[1])


def affiliation_prf(actual: np.ndarray, predicted: np.ndarray):
    events_pred = convert_vector_to_events(predicted)
    events_label = convert_vector_to_events(actual)
    result = pr_from_events(events_pred, events_label, (0, len(predicted)))
    p, r = float(result["precision"]), float(result["recall"])
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def label_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    actual = np.asarray(actual).astype(int)
    predicted = np.asarray(predicted).astype(int)
    p, r, f = _prf(actual, predicted)
    ap, ar, af = _prf(actual, point_adjust(actual, predicted))
    out = {
        "precision": p,
        "recall": r,
        "f_score": f,
        "adjust_precision": ap,
        "adjust_recall": ar,
        "adjust_f_score": af,
    }
    try:
        out["affiliation_precision"], out["affiliation_recall"], out["affiliation_f"] = affiliation_prf(actual, predicted)
    except ValueError:  # no ground-truth events, or single-point events
        out["affiliation_precision"] = out["affiliation_recall"] = out["affiliation_f"] = float("nan")
    return out


def score_metrics(actual: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    actual = np.asarray(actual).astype(int)
    if actual.min() == actual.max():
        return {"auc_roc": float("nan"), "auc_pr": float("nan")}
    return {
        "auc_roc": float(skm.roc_auc_score(actual, scores)),
        "auc_pr": float(skm.average_precision_score(actual, scores)),
    }


def evaluate(actual: np.ndarray, preds: Dict[float, np.ndarray], scores: Optional[np.ndarray] = None):
    """Per-ratio label metrics; score metrics (if `scores` is given) are repeated on every row."""
    extra = score_metrics(actual, scores) if scores is not None else {}
    return {ratio: {**label_metrics(actual, pred), **extra} for ratio, pred in preds.items()}


__all__ = ["affiliation_prf", "evaluate", "label_metrics", "point_adjust", "score_metrics"]
