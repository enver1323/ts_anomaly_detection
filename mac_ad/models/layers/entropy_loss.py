"""Entropy of memory addressing weights (encourages sparse, confident addressing)."""
import torch
from torch import nn


def _feature_map_permute(x):
    shape = x.shape
    rank = len(shape)
    if rank == 2:
        out = x
    elif rank == 3:
        out = x.permute(0, 2, 1)
    elif rank == 4:
        out = x.permute(0, 2, 3, 1)
    elif rank == 5:
        out = x.permute(0, 2, 3, 4, 1)
    else:
        raise ValueError("Unsupported tensor rank for entropy loss")
    return out.contiguous().view(-1, shape[1])


class EntropyLoss(nn.Module):
    """Mean entropy of attention distributions laid out along dim 1."""

    def __init__(self, eps: float = 1e-12):
        super().__init__()
        self.eps = eps

    def forward(self, att):
        p = _feature_map_permute(att)
        return (-1.0 * (p * torch.log(p + self.eps)).sum(dim=1)).mean()
