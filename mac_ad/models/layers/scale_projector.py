"""Multi-scale seasonal projector used by the MAC memory backbone."""
from typing import Tuple

import torch.nn.functional as F
from torch import Tensor, nn

from .series_decomp import SeriesDecomp


class DilatedConvScaleProjector(nn.Module):
    """
    Decompose (along time), then a dilated depthwise conv + adaptive pooling on the seasonal part.
    The dilation sets the receptive field, so each scale sees a different temporal context.

    Input/output: (B, D, L) with time last.
    """

    def __init__(
        self,
        in_channels: int,
        seq_len: int,
        pred_len: int,
        dilation: int,
        kernel_size: int = 5,
        decomp_kernel: int = 25,
    ):
        super().__init__()
        self.decomp = SeriesDecomp(decomp_kernel)
        pad = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size,
            padding=pad,
            dilation=dilation,
            groups=in_channels,
        )
        self.pool = nn.AdaptiveAvgPool1d(pred_len)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        season_t, trend_t = self.decomp(x.transpose(-1, -2))  # (B, L, D)
        season = season_t.transpose(-1, -2)
        trend = trend_t.transpose(-1, -2)
        out = self.pool(F.gelu(self.conv(season)))
        return out, (season, trend)
