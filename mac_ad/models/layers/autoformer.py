"""Autoformer-style decoder with progressive decomposition."""
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .series_decomp import SeriesDecomp


class SeasonalLayerNorm(nn.Module):
    """LayerNorm tailored for the seasonal part: normalise, then remove the temporal mean."""

    def __init__(self, channels: int):
        super().__init__()
        self.layernorm = nn.LayerNorm(channels)

    def forward(self, x):
        x_hat = self.layernorm(x)
        bias = torch.mean(x_hat, dim=1).unsqueeze(1).repeat(1, x.shape[1], 1)
        return x_hat - bias


class DecoderLayer(nn.Module):
    def __init__(
        self,
        seq_len: int,
        label_len: int,
        pred_len: int,
        d_model: int,
        c_out: int,
        d_ff: Optional[int] = None,
        moving_avg: int = 25,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1, bias=False)
        self.decomp1 = SeriesDecomp(moving_avg)
        self.decomp2 = SeriesDecomp(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Conv1d(
            d_model,
            c_out,
            kernel_size=3,
            stride=1,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x):
        x, trend1 = self.decomp1(x)

        y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        x, trend2 = self.decomp2(x + y)
        residual_trend = trend1 + trend2
        residual_trend = self.projection(residual_trend.permute(0, 2, 1)).transpose(1, 2)
        return x, residual_trend


class Decoder(nn.Module):
    def __init__(
        self,
        layers: List[nn.Module],
        seq_len: int = 100,
        label_len: int = 100,
        pred_len: int = 100,
        norm_layer: Optional[nn.Module] = None,
        projection: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len

    def forward(self, x, trend=None):
        for layer in self.layers:
            x, residual_trend = layer(x)
            trend = trend + residual_trend

        if self.norm is not None:
            x = self.norm(x)
        if self.projection is not None:
            x = self.projection(x)
        return x, trend
