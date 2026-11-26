"""MAC detector: IntegratedMaskedMAC (mask + multi-scale memory backbone + confidence gate)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.layers.entropy_loss import EntropyLoss
from ..models.mac_net import IntegratedMaskedMAC, MACNetConfig
from .base import DetectorConfig, ReconstructionDetector


@dataclass
class MACConfig(DetectorConfig):
    # Defaults reproduce the best recorded run of this exact code (MAC/result/label/MAC/
    # MAC.1780704319: lr=3e-4, batch 256, window 100, 15 epochs, patience 5, no direct-residual
    # scoring). lr=3e-3 scored marginally higher on TAB's mean affiliation-F (0.6015 vs 0.5871)
    # but on a slightly older code state, and lower on adjusted F1; see README.
    lr: float = 3e-4

    # Loss: recon MSE + masked-region MSE + memory entropy + mask reg + memory diversity
    masked_recon_weight: float = 0.5
    memory_entropy_weight: float = 1e-2
    mask_reg_weight: float = 1.0
    memory_diversity_weight: float = 1e-3

    # Network
    n_mem: int = 16
    mem_shrink_thres: float = 5e-3
    h_dim: int = 128
    h_dim2: int = 512
    n_scales: int = 2
    mask_floor: float = 0.05
    memory_gate_scale: float = 6.0
    memory_gate_center: float = 0.5
    memory_gate_floor: float = 0.1

    # Scoring options (both off in the best run)
    use_direct_residual_scoring: bool = False
    direct_residual_weight: float = 0.3
    use_mask_score_weighting: bool = False


class MAC(ReconstructionDetector):
    name = "mac"
    config_cls = MACConfig

    def __init__(self, config: Optional[MACConfig] = None, **overrides):
        super().__init__(config, **overrides)
        self.entropy_loss = EntropyLoss()

    def build_model(self, n_features: int) -> nn.Module:
        c = self.config
        return IntegratedMaskedMAC(
            MACNetConfig(
                mask=c.mask_config(n_features, hard_eval_mask=False),
                n_mem=c.n_mem,
                mem_shrink_thres=c.mem_shrink_thres,
                h_dim=c.h_dim,
                h_dim2=c.h_dim2,
                n_scales=c.n_scales,
                mask_floor=c.mask_floor,
                memory_gate_scale=c.memory_gate_scale,
                memory_gate_center=c.memory_gate_center,
                memory_gate_floor=c.memory_gate_floor,
            )
        )

    def _loss(self, x: torch.Tensor) -> torch.Tensor:
        c = self.config
        z, mask, memory_weight, mask_reg_loss, _ = self.model(x)

        # The squared error is built twice on purpose: it reproduces the original autograd graph,
        # so training is bit-identical to the benchmark implementation.
        loss_i = (z - x).pow(2).mean(dim=(1, 2))
        if c.masked_recon_weight > 0:
            err = (z - x).pow(2)
            masked_i = (err * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp_min(1.0)
            loss_i = loss_i + c.masked_recon_weight * masked_i

        loss = loss_i.mean()
        if c.memory_entropy_weight > 0:
            loss = loss + c.memory_entropy_weight * self.entropy_loss(memory_weight)
        if c.mask_reg_weight > 0:
            loss = loss + c.mask_reg_weight * mask_reg_loss
        if c.memory_diversity_weight > 0:
            loss = loss + c.memory_diversity_weight * self.model.backbone.diversity_loss()
        return loss

    def training_loss(self, x: torch.Tensor) -> torch.Tensor:
        return self._loss(x)

    def validation_loss(self, x: torch.Tensor) -> torch.Tensor:
        return self._loss(x)

    def residuals(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        c = self.config
        z, *_, aux = self.model(x)
        x = x.cpu()
        residual = F.mse_loss(z.cpu(), x, reduction="none")
        if c.use_direct_residual_scoring:
            direct = F.mse_loss(aux["direct_recon"].cpu(), x, reduction="none")
            residual = residual + c.direct_residual_weight * torch.relu(direct - residual)

        weight = None
        if c.use_mask_score_weighting:
            # Up-weight errors where the mask suppressed the input (1.0 kept .. 1.95 at floor 0.05).
            weight = 2.0 - aux["effective_mask"].cpu()
            weight = weight / weight.mean(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        return residual, weight
