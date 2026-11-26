"""Moving-average series decomposition (Autoformer style). Tensors are (B, L, D)."""
import torch
from torch import Tensor, nn


class MovingAvg(nn.Module):
    """Moving average with edge replication, so the output keeps length L."""

    def __init__(self, kernel_size: int, stride: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        seq_len = x.shape[1]
        pad = (seq_len - 1) * self.stride + self.kernel_size - seq_len
        start_pad = pad // 2 + int(pad & 1)
        end_pad = pad // 2

        front = x[:, 0:1, :].repeat(1, start_pad, 1)
        end = x[:, -1:, :].repeat(1, end_pad, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class SeriesDecomp(nn.Module):
    """Split a series into (seasonal residual, trend)."""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x: Tensor):
        moving_mean = self.moving_avg(x)
        return x - moving_mean, moving_mean
