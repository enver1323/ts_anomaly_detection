"""Masked autoencoder detector (the conv-autoencoder version of MAC from commit ed6e046)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.masked_ae_net import MaskedAENetConfig, MaskedAnomalyDetector
from .base import DetectorConfig, ReconstructionDetector


@dataclass
class MaskedAEConfig(DetectorConfig):
    # Defaults follow the last benchmark script of that version
    # (scripts/multivariate/label/MAC_all.sh @ ed6e046: lr=3e-3, batch 256, window 100, 15 epochs).
    lr: float = 3e-3
    enc_hidden: int = 64
    enc_layers: int = 4
    dec_hidden: int = 64
    dec_layers: int = 4
    score_on_masked_only: bool = True


class MaskedAE(ReconstructionDetector):
    name = "masked_ae"
    config_cls = MaskedAEConfig

    def __init__(self, config: Optional[MaskedAEConfig] = None, **overrides):
        super().__init__(config, **overrides)

    def build_model(self, n_features: int) -> nn.Module:
        c = self.config
        return MaskedAnomalyDetector(
            MaskedAENetConfig(
                mask=c.mask_config(n_features, hard_eval_mask=True),
                enc_hidden=c.enc_hidden,
                enc_layers=c.enc_layers,
                dec_hidden=c.dec_hidden,
                dec_layers=c.dec_layers,
                score_on_masked_only=c.score_on_masked_only,
            )
        )

    def training_loss(self, x: torch.Tensor) -> torch.Tensor:
        # Mask-weighted reconstruction + mask sparsity/smoothness, computed inside the network.
        return self.model(x)[3]

    def validation_loss(self, x: torch.Tensor) -> torch.Tensor:
        z = self.model(x)[0]
        return F.mse_loss(z, x, reduction="none").mean()

    def residuals(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        z = self.model(x)[0]
        return F.mse_loss(z.cpu(), x.cpu(), reduction="none"), None
