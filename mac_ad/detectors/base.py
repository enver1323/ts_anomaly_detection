"""
Shared fit / score / predict pipeline for the reconstruction-based detectors.

    fit(train)       standardise -> chronological 80/20 train/val split -> train with AdamW +
                     StepLR + annealed grad clipping + early stopping on val loss -> fit the
                     robust residual normaliser on the train part -> cache train point scores
    score(x)         point-wise anomaly scores, one per timestep of x
    predict(test)    {anomaly_ratio: 0/1 labels} by thresholding at percentiles of the
                     combined train + test score distribution, plus the test scores
"""
from __future__ import annotations

import copy
import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from ..data import ArrayLike, as_2d_array, make_window_loader, train_val_split
from ..models.mask import MaskConfig
from ..scoring import (
    RobustResidualNormalizer,
    RowSampler,
    aggregate_channels,
    threshold_labels,
    windows_to_point_scores,
)
from ..training import EarlyStopping, clip_max_norm

DEFAULT_ANOMALY_RATIOS = [0.1, 0.5, 1, 2, 3, 5, 10, 15, 20, 25]


@dataclass
class DetectorConfig:
    # Windowing / optimisation
    n_window: int = 100
    batch_size: int = 256
    num_epochs: int = 15
    patience: int = 5
    lr: float = 3e-4
    weight_decay: float = 1e-5
    train_ratio: float = 0.8  # train/val split of the training series
    lr_step_size: int = 5
    lr_gamma: float = 0.9
    clip_start: float = 5.0
    clip_end: float = 1.0
    clip_warmup_epochs: int = 1

    # Scoring / labelling
    score_agg: str = "mean_max"
    anomaly_ratio: List[float] = field(default_factory=lambda: list(DEFAULT_ANOMALY_RATIOS))

    # Learnable mask (shared by both networks)
    mask_mode: str = "channel_wise"
    mask_hidden_dim: int = 32
    mask_num_conv_layers: int = 3
    mask_kernel_size: int = 5
    mask_sparsity_target: float = 0.5
    mask_sparsity_weight: float = 1e-2
    mask_smoothness_weight: float = 1e-3
    mask_threshold: float = 0.5

    # Runtime
    device: Optional[str] = None  # default: "cuda" if available, else "cpu"
    checkpoint_path: Optional[str] = None  # if set, the best state_dict is also written here
    verbose: bool = True

    def mask_config(self, n_features: int, hard_eval_mask: bool) -> MaskConfig:
        return MaskConfig(
            in_channels=n_features,
            seq_len=self.n_window,
            mode=self.mask_mode,
            hidden_dim=self.mask_hidden_dim,
            num_conv_layers=self.mask_num_conv_layers,
            kernel_size=self.mask_kernel_size,
            sparsity_target=self.mask_sparsity_target,
            sparsity_weight=self.mask_sparsity_weight,
            smoothness_weight=self.mask_smoothness_weight,
            hard_eval_mask=hard_eval_mask,
            threshold=self.mask_threshold,
        )


class ReconstructionDetector:
    """Base class; subclasses define the network, its losses and its residuals."""

    name = "base"
    config_cls: Type[DetectorConfig] = DetectorConfig

    def __init__(self, config: Optional[DetectorConfig] = None, **overrides: Any):
        cfg = copy.deepcopy(config) if config is not None else self.config_cls()
        valid = {f.name for f in dataclasses.fields(cfg)}
        unknown = sorted(set(overrides) - valid)
        if unknown:
            raise TypeError(f"Unknown {type(cfg).__name__} fields: {unknown}. Valid fields: {sorted(valid)}")
        self.config = dataclasses.replace(cfg, **overrides)

        self.model: Optional[nn.Module] = None
        self.n_features_: Optional[int] = None
        self.scaler: Optional[StandardScaler] = None
        self.normalizer = RobustResidualNormalizer()
        self.train_scores_: Optional[np.ndarray] = None
        self.history: List[Dict[str, float]] = []

    # ------------------------------------------------------------------ #
    # Subclass hooks
    # ------------------------------------------------------------------ #
    def build_model(self, n_features: int) -> nn.Module:
        raise NotImplementedError

    def training_loss(self, x: torch.Tensor) -> torch.Tensor:
        """Scalar loss for a (B, L, D) batch; called in train mode."""
        raise NotImplementedError

    def validation_loss(self, x: torch.Tensor) -> torch.Tensor:
        """Scalar loss for a (B, L, D) batch; called in eval mode under no_grad."""
        raise NotImplementedError

    def residuals(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Called in eval mode under no_grad. Returns, on CPU:
          residual (B, L, D) before robust normalisation, and
          an optional (B, L, D) weight multiplied in after normalisation.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    @property
    def device(self) -> torch.device:
        if self.model is not None:
            return next(self.model.parameters()).device
        if self.config.device:
            return torch.device(self.config.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, train: ArrayLike) -> "ReconstructionDetector":
        cfg = self.config
        x = as_2d_array(train)
        self.n_features_ = x.shape[1]

        self.scaler = StandardScaler().fit(x)
        train_part, val_part = train_val_split(x, cfg.train_ratio)
        train_part = self.scaler.transform(train_part)
        val_part = self.scaler.transform(val_part)

        train_loader = make_window_loader(train_part, cfg.n_window, cfg.batch_size, shuffle=True)
        val_loader = make_window_loader(val_part, cfg.n_window, cfg.batch_size, shuffle=False)

        device = self.device
        self.model = self.build_model(self.n_features_).float().to(device)
        self._train(train_loader, val_loader)

        self.normalizer = self._fit_normalizer(train_part)
        self.train_scores_ = self._score_scaled(train_part)
        return self

    def score(self, data: ArrayLike) -> np.ndarray:
        """Point-wise anomaly scores (len(data),)."""
        self._check_fitted()
        return self._score_scaled(self.scaler.transform(as_2d_array(data)))

    def predict(
        self, test: ArrayLike, anomaly_ratio: Optional[Sequence[float]] = None
    ) -> Tuple[Dict[float, np.ndarray], np.ndarray]:
        """Returns ({anomaly_ratio: 0/1 labels}, test scores)."""
        self._check_fitted()
        ratios = anomaly_ratio if anomaly_ratio is not None else self.config.anomaly_ratio
        if np.isscalar(ratios):
            ratios = [ratios]
        test_scores = self.score(test)
        return threshold_labels(test_scores, self.train_scores_, ratios), test_scores

    def save(self, path: str) -> None:
        self._check_fitted()
        torch.save(
            {
                "detector": self.name,
                "config": dataclasses.asdict(self.config),
                "n_features": self.n_features_,
                "state_dict": self.model.state_dict(),
                "scaler_mean": torch.from_numpy(self.scaler.mean_),
                "scaler_scale": torch.from_numpy(self.scaler.scale_),
                "scaler_var": torch.from_numpy(self.scaler.var_),
                "scaler_n_samples": int(self.scaler.n_samples_seen_),
                "normalizer": self.normalizer.state_dict(),
                "train_scores": torch.from_numpy(self.train_scores_),
                "history": self.history,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "ReconstructionDetector":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        if blob["detector"] != cls.name:
            raise ValueError(f"{path} holds a {blob['detector']!r} detector, not {cls.name!r}")
        config = cls.config_cls(**blob["config"])
        if device is not None:
            config.device = device
        det = cls(config)
        det.n_features_ = blob["n_features"]
        det.model = det.build_model(det.n_features_).float()
        det.model.load_state_dict(blob["state_dict"])
        det.model.to(det.device if device is None else torch.device(device))
        det.model.eval()

        scaler = StandardScaler()
        scaler.mean_ = blob["scaler_mean"].numpy()
        scaler.scale_ = blob["scaler_scale"].numpy()
        scaler.var_ = blob["scaler_var"].numpy()
        scaler.n_samples_seen_ = blob["scaler_n_samples"]
        scaler.n_features_in_ = det.n_features_
        det.scaler = scaler

        det.normalizer = RobustResidualNormalizer.from_state_dict(blob["normalizer"])
        det.train_scores_ = blob["train_scores"].numpy()
        det.history = blob.get("history", [])
        return det

    def __repr__(self) -> str:
        return f"{type(self).__name__}(fitted={self.model is not None})"

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _check_fitted(self) -> None:
        if self.model is None or self.scaler is None or self.train_scores_ is None:
            raise RuntimeError("Detector is not fitted; call fit() first")

    def _log(self, msg: str) -> None:
        if self.config.verbose:
            print(msg)

    def _train(self, train_loader, val_loader) -> None:
        cfg = self.config
        device = self.device
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.lr_step_size, gamma=cfg.lr_gamma)
        stopper = EarlyStopping(patience=cfg.patience, verbose=cfg.verbose)

        global_step = 0
        warmup_steps = cfg.clip_warmup_epochs * len(train_loader)
        self.history = []
        for epoch in range(1, cfg.num_epochs + 1):
            t0 = time.time()
            self.model.train()
            losses = []
            for batch in train_loader:
                optimizer.zero_grad()
                loss = self.training_loss(batch.float().to(device))
                loss.backward()
                max_norm = clip_max_norm(global_step, warmup_steps, cfg.clip_start, cfg.clip_end)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)
                optimizer.step()
                losses.append(loss.item())
                global_step += 1
            train_loss = float(np.mean(losses)) if losses else 0.0

            self.model.eval()
            val_losses = []
            with torch.no_grad():
                for batch in val_loader:
                    val_losses.append(self.validation_loss(batch.float().to(device)).item())
            val_loss = float(np.mean(val_losses)) if val_losses else 0.0
            scheduler.step()

            self.history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            self._log(
                f"[{self.name}] epoch {epoch:3d}  train {train_loss:.6f}  val {val_loss:.6f}  ({time.time() - t0:.1f}s)"
            )
            stopper(val_loss, self.model, cfg.checkpoint_path)
            if stopper.early_stop:
                self._log(f"[{self.name}] early stopping at epoch {epoch}")
                break

        self.model.load_state_dict(stopper.best_state)
        self.model.eval()

    def _fit_normalizer(self, train_part: np.ndarray) -> RobustResidualNormalizer:
        cfg = self.config
        loader = make_window_loader(train_part, cfg.n_window, cfg.batch_size, shuffle=False)
        self.model.eval()
        batches = iter(loader)
        sampler = RowSampler(len(loader.dataset), cfg.n_window, self.n_features_)
        with torch.no_grad():
            for batch in batches:
                residual, _ = self.residuals(batch.float().to(self.device))
                sampler.add(residual)
        flat = sampler.result()
        return RobustResidualNormalizer().fit_rows(flat) if flat.numel() <= 2**24 else _fit_by_columns(flat)

    def _score_scaled(self, scaled: np.ndarray) -> np.ndarray:
        cfg = self.config
        loader = make_window_loader(scaled, cfg.n_window, cfg.batch_size, shuffle=False)
        self.model.eval()
        window_scores = []
        with torch.no_grad():
            for batch in loader:
                residual, weight = self.residuals(batch.float().to(self.device))
                residual = self.normalizer.transform(residual)
                if weight is not None:
                    residual = residual * weight
                window_scores.append(aggregate_channels(residual))
        window_scores = torch.cat(window_scores, dim=0).numpy()
        return windows_to_point_scores(window_scores, total_len=len(scaled), agg=cfg.score_agg)


def _fit_by_columns(flat: torch.Tensor, chunk: int = 32) -> RobustResidualNormalizer:
    """torch.quantile caps input size at 2**24 elements; fit column chunks separately (same result)."""
    medians, iqrs = [], []
    for start in range(0, flat.size(1), chunk):
        part = RobustResidualNormalizer().fit_rows(flat[:, start : start + chunk].contiguous())
        medians.append(part.median)
        iqrs.append(part.iqr)
    return RobustResidualNormalizer(torch.cat(medians, dim=-1), torch.cat(iqrs, dim=-1))
