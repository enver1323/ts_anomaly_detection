"""Turning reconstruction residuals into point-wise anomaly scores and labels."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch

MAX_QUANTILE_SAMPLES = 200_000


class RobustResidualNormalizer:
    """
    Per-feature robust scaling of residuals, fitted once on training residuals:
        r -> relu((r - median) / (IQR + 1e-8))
    Statistics are estimated from at most 200k (window, timestep) rows sampled uniformly.
    """

    def __init__(self, median: Optional[torch.Tensor] = None, iqr: Optional[torch.Tensor] = None):
        self.median = median  # (1, 1, D)
        self.iqr = iqr  # (1, 1, D)

    @property
    def fitted(self) -> bool:
        return self.median is not None and self.iqr is not None

    def fit_rows(self, flat: torch.Tensor) -> "RobustResidualNormalizer":
        qs = torch.quantile(flat, torch.tensor([0.25, 0.50, 0.75], dtype=flat.dtype, device=flat.device), dim=0)
        q25, q50, q75 = qs[0], qs[1], qs[2]
        self.median = q50.view(1, 1, -1)
        self.iqr = (q75 - q25).clamp_min(1e-6).view(1, 1, -1)
        return self

    def transform(self, residual: torch.Tensor) -> torch.Tensor:
        if not self.fitted:
            return residual
        return torch.relu((residual - self.median) / (self.iqr + 1e-8))

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {"median": self.median, "iqr": self.iqr}

    @classmethod
    def from_state_dict(cls, state: Dict[str, torch.Tensor]) -> "RobustResidualNormalizer":
        return cls(state.get("median"), state.get("iqr"))


class RowSampler:
    """
    Streams (B, L, D) residual batches and keeps the rows of the flattened (N*L, D) residual
    that a single `torch.randint(N*L, (200k,))` draw would select, so the normalizer can be fit
    without materialising all train residuals in memory.
    """

    def __init__(self, n_windows: int, win_size: int, n_features: int, max_rows: int = MAX_QUANTILE_SAMPLES):
        self.win_size = win_size
        n_rows = n_windows * win_size
        self.subsample = n_rows > max_rows
        if self.subsample:
            idx = torch.randint(n_rows, (max_rows,))
            self.order = torch.argsort(idx)
            self.sorted_idx = idx[self.order]
            self.rows = torch.empty(max_rows, n_features)
        else:
            self.chunks = []
        self.offset = 0  # number of flattened rows consumed so far

    def add(self, residual: torch.Tensor) -> None:
        flat = residual.reshape(-1, residual.size(-1))
        lo, hi = self.offset, self.offset + flat.size(0)
        self.offset = hi
        if not self.subsample:
            self.chunks.append(flat)
            return
        a = int(torch.searchsorted(self.sorted_idx, lo))
        b = int(torch.searchsorted(self.sorted_idx, hi))
        if b > a:
            self.rows[self.order[a:b]] = flat[self.sorted_idx[a:b] - lo]

    def result(self) -> torch.Tensor:
        return self.rows if self.subsample else torch.cat(self.chunks, dim=0)


def aggregate_channels(residual: torch.Tensor) -> torch.Tensor:
    """(B, L, D) -> (B, L): 0.7 * mean over channels + 0.3 * mean of the top-ceil(sqrt(D)) channels."""
    d = residual.size(2)
    k = max(1, int(np.ceil(np.sqrt(d))))
    mean_loss = residual.mean(dim=2)
    topk_loss = residual.topk(k=k, dim=2).values.mean(dim=2)
    return 0.7 * mean_loss + 0.3 * topk_loss


def windows_to_point_scores(window_scores: np.ndarray, total_len: int, agg: str = "mean_max") -> np.ndarray:
    """
    Fold overlapping stride-1 window scores (N, L) back to per-timestep scores (total_len,).

    agg="mean": average over the windows covering each step; "max": maximum;
    "mean_max": blend that moves toward max where max/mean > ~1.5 (keeps short spikes
    visible without losing smooth subsequence scores).
    """
    n, win = window_scores.shape
    if agg == "mean":
        s = np.zeros(total_len, dtype=np.float64)
        c = np.zeros(total_len, dtype=np.float64)
        # Iterate offsets in reverse so each step accumulates windows in ascending start order.
        for j in range(win - 1, -1, -1):
            end = min(j + n, total_len)
            s[j:end] += window_scores[: end - j, j]
            c[j:end] += 1.0
        return s / np.maximum(c, 1.0)

    if agg == "max":
        s = np.zeros(total_len, dtype=np.float64)
        for j in range(win):
            end = min(j + n, total_len)
            s[j:end] = np.maximum(s[j:end], window_scores[: end - j, j])
        return s

    if agg == "mean_max":
        mean_s = windows_to_point_scores(window_scores, total_len, "mean")
        max_s = windows_to_point_scores(window_scores, total_len, "max")
        k, r = 5, 1.5
        g = max_s / (mean_s + 1e-8)
        w = 1 / (1 + np.exp(-k * (g - r)))
        return (1 - w) * mean_s + w * max_s

    raise ValueError(f"unknown agg {agg!r}")


def threshold_labels(
    test_scores: np.ndarray,
    reference_scores: np.ndarray,
    anomaly_ratios: Sequence[float],
) -> Dict[float, np.ndarray]:
    """
    For each ratio r (in percent), flag test points above the (100 - r)-th percentile of the
    combined reference (train) + test score distribution.
    """
    combined = np.concatenate([reference_scores, test_scores])
    preds = {}
    for ratio in anomaly_ratios:
        thr = np.percentile(combined, max(0.0, 100 - ratio))
        preds[ratio] = (test_scores > thr).astype(int)
    return preds
