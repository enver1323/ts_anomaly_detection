"""
Masked autoencoder variant of MAC (commits be2cadf / ed6e046, May 2026): learnable temporal
mask -> dilated-conv encoder -> 1x1 bottleneck -> mirrored dilated-conv decoder. No memory.
Boundary tensors are (B, L, D).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .mask import DilatedConvBlock, LearnableTemporalMask, MaskConfig


@dataclass
class MaskedAENetConfig:
    mask: MaskConfig = field(default_factory=lambda: MaskConfig(hard_eval_mask=True))
    enc_hidden: int = 64
    enc_layers: int = 4
    dec_hidden: int = 64
    dec_layers: int = 4
    # Training reconstruction loss is averaged only over the kept (mask-weighted) steps.
    score_on_masked_only: bool = True


class TemporalEncoder(nn.Module):
    """(B, C, T) -> (B, hidden, T), no temporal pooling."""

    def __init__(self, in_channels: int, hidden: int, layers: int, kernel: int = 5, dilation_base: int = 2):
        super().__init__()
        self.proj = nn.Conv1d(in_channels, hidden, 1)
        self.blocks = nn.ModuleList([DilatedConvBlock(hidden, kernel, dilation_base**i) for i in range(layers)])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        for block in self.blocks:
            h = block(h)
        return self.norm(h.transpose(1, 2)).transpose(1, 2)


class TemporalDecoder(nn.Module):
    """Mirror of the encoder (dilations in reverse): (B, hidden, T) -> (B, C, T)."""

    def __init__(self, out_channels: int, hidden: int, layers: int, kernel: int = 5, dilation_base: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList(
            [DilatedConvBlock(hidden, kernel, dilation_base ** (layers - 1 - i)) for i in range(layers)]
        )
        self.norm = nn.LayerNorm(hidden)
        self.proj = nn.Conv1d(hidden, out_channels, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            h = block(h)
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        return self.proj(h)


class MaskedAnomalyDetector(nn.Module):
    """
    forward(x: (B, L, D)) -> (x_recon, mask, latent, total_loss)

    total_loss = mask-weighted reconstruction MSE + mask sparsity + mask smoothness.
    """

    def __init__(self, cfg: MaskedAENetConfig):
        super().__init__()
        self.cfg = cfg
        mc = cfg.mask
        self.mask_module = LearnableTemporalMask(mc)
        self.encoder = TemporalEncoder(in_channels=mc.in_channels, hidden=cfg.enc_hidden, layers=cfg.enc_layers)
        self.bottleneck = nn.Conv1d(cfg.enc_hidden, cfg.dec_hidden, 1)
        self.decoder = TemporalDecoder(out_channels=mc.in_channels, hidden=cfg.dec_hidden, layers=cfg.dec_layers)

    def forward(self, x: torch.Tensor):
        x = x.transpose(-1, -2)  # (B, C, T)
        masked_x, mask, reg_losses = self.mask_module(x)

        latent = self.bottleneck(self.encoder(masked_x))
        x_recon = self.decoder(latent)

        err = (x_recon - x).pow(2)
        if self.cfg.score_on_masked_only:
            norm = mask.sum(dim=-1).clamp(min=1)
            recon_loss = ((err * mask).sum(dim=-1) / norm).mean()
        else:
            recon_loss = err.mean()

        total_loss = recon_loss
        for v in reg_losses.values():
            total_loss = total_loss + v

        return x_recon.transpose(-1, -2), mask.transpose(-1, -2), latent, total_loss
