"""
MAC network: learnable temporal mask -> multi-scale memory backbone -> confidence-gated
reconstruction. Boundary tensors are (B, L, D).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

from .layers.autoformer import Decoder, DecoderLayer, SeasonalLayerNorm
from .layers.embed import DataEmbeddingWoPos
from .layers.memory import MemModule
from .layers.scale_projector import DilatedConvScaleProjector
from .layers.series_decomp import SeriesDecomp
from .mask import LearnableTemporalMask, MaskConfig


@dataclass
class MACNetConfig:
    mask: MaskConfig = field(default_factory=MaskConfig)

    # Memory backbone
    n_mem: int = 16
    mem_shrink_thres: float = 5e-3
    h_dim: int = 128
    h_dim2: int = 512
    n_scales: int = 2

    # Reliability-guided integration
    mask_floor: float = 0.05
    memory_gate_scale: float = 6.0
    memory_gate_center: float = 0.5
    memory_gate_floor: float = 0.1


@dataclass
class ReconstructionRoutes:
    direct_recon: torch.Tensor
    memory_recon: torch.Tensor
    memory_weight: torch.Tensor


class MemoryConfidenceGate(nn.Module):
    """Gate in [floor, 1] from memory-attention entropy: high entropy -> low confidence -> small gate."""

    def __init__(self, scale: float, center: float, floor: float):
        super().__init__()
        self.scale = scale
        self.center = center
        self.floor = floor

    def forward(self, memory_weight: torch.Tensor, batch_size: int, num_scales: int) -> torch.Tensor:
        mem_dim = memory_weight.size(1)
        att = memory_weight.view(num_scales, batch_size, mem_dim, -1)
        entropy = -(att * (att + 1e-12).log()).sum(dim=2)
        confidence = (1.0 - entropy / math.log(mem_dim)).clamp(0.0, 1.0).mean(dim=0)
        gate = torch.sigmoid(self.scale * (confidence - self.center))
        gate = self.floor + (1.0 - self.floor) * gate
        return gate.unsqueeze(1)  # (B, 1, L)


class MultiScaleMemoryBackbone(nn.Module):
    """
    Decompose the window into seasonal/trend, build seasonal prototypes at several temporal
    scales, retrieve memory representations, and decode both the raw seasonal path (direct)
    and the memory-augmented path.
    """

    def __init__(
        self,
        feats: int,
        n_window: int = 50,
        n_mem: int = 40,
        h_dim: int = 128,
        h_dim2: int = 512,
        n_scales: int = 2,
        shrink_thres: float = 1e-5,
    ):
        super().__init__()
        self.n_feats = feats
        self.n_window = n_window
        self.seq_len = n_window
        self.pred_len = n_window
        self.n_mem = n_mem
        self.h_dim = h_dim
        self.h_dim2 = h_dim2
        self.n_scales = n_scales
        self.shrink_thres = shrink_thres

        kernel_size = 25
        self.decomp = SeriesDecomp(kernel_size)

        self.scale_projectors = nn.ModuleList(
            [
                DilatedConvScaleProjector(
                    in_channels=feats,
                    seq_len=self.seq_len,
                    pred_len=self.pred_len,
                    dilation=2**i,
                    kernel_size=5,
                    decomp_kernel=kernel_size,
                )
                for i in range(self.n_scales)
            ]
        )
        self.scale_aggregator1 = nn.Linear((self.n_scales + 1) * self.pred_len, 2 * self.pred_len)
        self.scale_aggregator2 = nn.Linear(2 * self.pred_len, self.pred_len)
        self.projection_seasonal = nn.Linear(self.seq_len, self.pred_len)

        self.dec_embedding = DataEmbeddingWoPos(self.n_feats, self.h_dim, 0.1)
        self.dec_embedding_memory = DataEmbeddingWoPos(self.n_feats, self.h_dim, 0.1)

        self.decoder = Decoder(
            self._build_decoder_layers(),
            seq_len=self.seq_len,
            label_len=self.seq_len,
            pred_len=self.pred_len,
            norm_layer=SeasonalLayerNorm(self.h_dim),
            projection=nn.Linear(self.h_dim, self.n_feats, bias=True),
        )
        self.decoder_memory = Decoder(
            self._build_decoder_layers(),
            seq_len=self.seq_len,
            label_len=self.seq_len,
            pred_len=self.pred_len,
            norm_layer=SeasonalLayerNorm(self.h_dim),
            projection=nn.Linear(self.h_dim, self.n_feats, bias=True),
        )

        self.proj_decoder = nn.Linear(self.pred_len, self.seq_len)
        self.mem_reps = nn.ModuleList(
            [
                MemModule(
                    mem_dim=self.n_mem,
                    fea_dim=self.pred_len,
                    pred_len=self.pred_len,
                    shrink_thres=self.shrink_thres,
                )
                for _ in range(self.n_scales + 1)
            ]
        )

    def _build_decoder_layers(self):
        return [
            DecoderLayer(
                self.seq_len,
                self.seq_len,
                self.pred_len,
                self.h_dim,
                self.n_feats,
                self.h_dim2,
                moving_avg=25,
                dropout=0.1,
                activation="gelu",
            )
        ]

    def diversity_loss(self) -> torch.Tensor:
        return sum(m.diversity_loss() for m in self.mem_reps) / len(self.mem_reps)

    def agg_memory_reprs(self, x: torch.Tensor):
        x = x.transpose(-1, -2)  # (B, D, L)
        projected = [self.projection_seasonal(x)]

        last_season = x
        for i in range(self.n_scales):
            proj, (last_season, _) = self.scale_projectors[i](last_season)
            projected.append(proj)

        projected = [item.transpose(-1, -2) for item in projected]
        mem_reps, mem_weights = [], []
        for i in range(self.n_scales + 1):
            mem_out = self.mem_reps[i](projected[i])
            mem_reps.append(mem_out["output"])
            mem_weights.append(mem_out["att"])

        mem_weights = torch.stack(mem_weights).flatten(0, 1)  # ((S+1)*B, n_mem, D)
        mem_reps = torch.stack(mem_reps, dim=-3).flatten(-3, -2).transpose(-1, -2)
        mem_reps = torch.relu(mem_reps)
        mem_reps = torch.relu(self.scale_aggregator1(mem_reps))
        mem_reps = self.scale_aggregator2(mem_reps).transpose(-1, -2)
        return mem_weights, mem_reps

    def reconstruct_from_parts(
        self,
        seasonal_init: torch.Tensor,
        trend_init: torch.Tensor,
        memory_input: Optional[torch.Tensor] = None,
        memory_trend: Optional[torch.Tensor] = None,
    ) -> ReconstructionRoutes:
        if memory_input is None:
            memory_input = seasonal_init
        if memory_trend is None:
            memory_trend = trend_init

        memory_weight, mem_rep_init = self.agg_memory_reprs(memory_input)

        dec_in = self.dec_embedding(seasonal_init)
        dec_in_memory = self.dec_embedding_memory(mem_rep_init)

        seasonal_part, trend_part = self.decoder(dec_in, trend=trend_init)
        seasonal_memory, trend_memory = self.decoder_memory(dec_in_memory, trend=memory_trend)

        recon_output = self.proj_decoder((trend_part + seasonal_part).transpose(-1, -2)).transpose(-1, -2)
        memory_output = self.proj_decoder((trend_memory + seasonal_memory).transpose(-1, -2)).transpose(-1, -2)

        return ReconstructionRoutes(
            direct_recon=recon_output[:, -self.pred_len :, :],
            memory_recon=memory_output[:, -self.pred_len :, :],
            memory_weight=memory_weight,
        )

    def forward(self, x_enc: torch.Tensor):
        seasonal_init, trend_init = self.decomp(x_enc)
        routes = self.reconstruct_from_parts(seasonal_init, trend_init)
        return routes.direct_recon + routes.memory_recon, routes.memory_weight


class IntegratedMaskedMAC(nn.Module):
    """
    Learnable-mask front end + multi-scale memory backbone.

    forward(x: (B, L, D)) -> (x_recon, mask, memory_weight, mask_reg_loss, aux) where aux has
    direct_recon, memory_recon, memory_gate and effective_mask.
    """

    def __init__(self, cfg: MACNetConfig):
        super().__init__()
        self.cfg = cfg
        mc = cfg.mask
        self.mask_module = LearnableTemporalMask(mc)
        self.backbone = MultiScaleMemoryBackbone(
            feats=mc.in_channels,
            n_window=mc.seq_len,
            n_mem=cfg.n_mem,
            h_dim=cfg.h_dim,
            h_dim2=cfg.h_dim2,
            n_scales=cfg.n_scales,
            shrink_thres=cfg.mem_shrink_thres,
        )
        self.memory_gate = MemoryConfidenceGate(
            scale=cfg.memory_gate_scale,
            center=cfg.memory_gate_center,
            floor=cfg.memory_gate_floor,
        )

    def forward(self, x: torch.Tensor):
        x_channels = x.transpose(-1, -2)  # (B, D, L)
        _, mask, reg_losses = self.mask_module(x_channels)
        effective_mask = self.cfg.mask_floor + (1.0 - self.cfg.mask_floor) * mask
        masked_x = (x_channels * effective_mask).transpose(-1, -2)  # (B, L, D)
        mask = mask.transpose(-1, -2)

        seasonal_init, trend_init = self.backbone.decomp(masked_x)
        routes = self.backbone.reconstruct_from_parts(seasonal_init, trend_init)
        memory_gate = self.memory_gate(
            routes.memory_weight,
            batch_size=x.size(0),
            num_scales=self.backbone.n_scales + 1,
        )
        x_recon = routes.direct_recon + memory_gate * routes.memory_recon

        mask_reg_loss = x.new_tensor(0.0)
        for value in reg_losses.values():
            mask_reg_loss = mask_reg_loss + value

        aux = {
            "direct_recon": routes.direct_recon,
            "memory_recon": routes.memory_recon,
            "memory_gate": memory_gate,
            "effective_mask": effective_mask.transpose(-1, -2),
        }
        return x_recon, mask, routes.memory_weight, mask_reg_loss, aux
