"""Learnable temporal mask shared by both networks. Tensors here are (B, C, T)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn


@dataclass
class MaskConfig:
    in_channels: int = 1
    seq_len: int = 128

    # "channel_wise": independent mask per channel; "shared": one mask broadcast to all channels
    mode: str = "channel_wise"

    hidden_dim: int = 32
    num_conv_layers: int = 3
    kernel_size: int = 5
    dilation_base: int = 2

    init_temperature: float = 1.0
    min_temperature: float = 0.1

    sparsity_target: float = 0.5
    sparsity_weight: float = 1e-2
    smoothness_weight: float = 1e-3

    # Eval-time behaviour. MAC keeps the soft mask at test time; the masked AE binarises it
    # at `threshold` (this is how each variant was run in the benchmark).
    hard_eval_mask: bool = False
    threshold: float = 0.5


class DilatedConvBlock(nn.Module):
    """Depthwise dilated conv -> pointwise conv -> LayerNorm -> GELU, with residual. (B, H, T)."""

    def __init__(self, hidden: int, kernel: int, dilation: int):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.conv = nn.Conv1d(hidden, hidden, kernel, padding=pad, dilation=dilation, groups=hidden)
        self.point = nn.Conv1d(hidden, hidden, 1)
        self.norm = nn.LayerNorm(hidden)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.point(self.conv(x))
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        return self.act(x) + residual


class LearnableMaskGenerator(nn.Module):
    """Produces temperature-scaled mask logits (B, out_ch, T)."""

    def __init__(self, cfg: MaskConfig):
        super().__init__()
        self.cfg = cfg
        C, H = cfg.in_channels, cfg.hidden_dim

        self.input_proj = nn.Conv1d(C, H, kernel_size=1)
        self.backbone = nn.Sequential(
            *[
                DilatedConvBlock(H, cfg.kernel_size, cfg.dilation_base**i)
                for i in range(cfg.num_conv_layers)
            ]
        )
        out_ch = 1 if cfg.mode == "shared" else C
        self.score_head = nn.Sequential(
            nn.Conv1d(H, H // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(H // 2, out_ch, kernel_size=1),
        )
        # Learnable log-temperature, one per output channel.
        self.log_temperature = nn.Parameter(torch.full((out_ch, 1), math.log(cfg.init_temperature)))
        self._min_log_temp = math.log(cfg.min_temperature)

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.clamp(min=self._min_log_temp).exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(self.input_proj(x))
        logits = self.score_head(h)
        return logits / self.temperature.unsqueeze(0)


class LearnableTemporalMask(nn.Module):
    """
    Returns (masked_x, mask, reg_losses). `mask` is in [0, 1] (1 = keep).
    `reg_losses` holds sparsity / smoothness penalties and is only populated in training mode.
    """

    def __init__(self, cfg: MaskConfig):
        super().__init__()
        self.cfg = cfg
        self.generator = LearnableMaskGenerator(cfg)

    def _sparsity_loss(self, mask: torch.Tensor) -> torch.Tensor:
        active_frac = mask.mean(dim=-1)
        return self.cfg.sparsity_weight * (active_frac - self.cfg.sparsity_target).pow(2).mean()

    def _smoothness_loss(self, mask: torch.Tensor) -> torch.Tensor:
        diff = (mask[..., 1:] - mask[..., :-1]).abs().mean()
        return self.cfg.smoothness_weight * diff

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        B, C, T = x.shape
        logits = self.generator(x)
        if self.cfg.mode == "shared":
            logits = logits.expand(B, C, T)

        mask = torch.sigmoid(logits)
        if self.cfg.hard_eval_mask and not self.training:
            mask = (mask >= self.cfg.threshold).to(x.dtype)

        masked_x = x * mask

        losses: Dict[str, torch.Tensor] = {}
        if self.training:
            losses["sparsity"] = self._sparsity_loss(mask)
            losses["smoothness"] = self._smoothness_loss(mask)
        return masked_x, mask, losses
