"""MemAE-style memory module with hard-shrink addressing."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.parameter import Parameter


def hard_shrink_relu(x, lambd: float = 0.0, epsilon: float = 1e-12):
    return (F.relu(x - lambd) * x) / (torch.abs(x - lambd) + epsilon)


class MemoryUnit(nn.Module):
    def __init__(self, mem_dim: int, fea_dim: int, pred_len: int, shrink_thres: float = 1e-5):
        super().__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim
        self.pred_len = pred_len
        self.weight = Parameter(torch.Tensor(self.mem_dim, self.fea_dim))
        self.bias = None
        self.shrink_thres = shrink_thres
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)

    def forward(self, x):
        att_weight = F.softmax(F.linear(x, self.weight), dim=1)
        if self.shrink_thres > 0:
            att_weight = hard_shrink_relu(att_weight, lambd=self.shrink_thres)
            att_weight = F.normalize(att_weight, p=1, dim=1)
        output = F.linear(att_weight, self.weight.permute(1, 0))
        return {"output": output, "att": att_weight}

    def diversity_loss(self) -> torch.Tensor:
        """Mean squared off-diagonal cosine similarity between memory slots."""
        mem = F.normalize(self.weight, p=2, dim=1)
        sim = mem @ mem.T
        off_diag = sim - torch.eye(self.mem_dim, device=sim.device)
        return off_diag.pow(2).mean()


class MemModule(nn.Module):
    """Applies a MemoryUnit along the feature axis (dim 1) of a (B, F, ...) tensor."""

    def __init__(self, mem_dim: int, fea_dim: int, pred_len: int, shrink_thres: float = 1e-5):
        super().__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim
        self.pred_len = pred_len
        self.memory = MemoryUnit(mem_dim, fea_dim, pred_len, shrink_thres)

    def forward(self, x):
        shape = x.shape
        dims = len(shape)
        if dims == 3:
            flat = x.permute(0, 2, 1)
        elif dims == 4:
            flat = x.permute(0, 2, 3, 1)
        elif dims == 5:
            flat = x.permute(0, 2, 3, 4, 1)
        else:
            raise ValueError("Unsupported tensor rank for MemModule")

        out = self.memory(flat.contiguous().view(-1, shape[1]))
        y, att = out["output"], out["att"]

        if dims == 3:
            y = y.view(shape[0], shape[2], shape[1]).permute(0, 2, 1)
            att = att.view(shape[0], shape[2], self.mem_dim).permute(0, 2, 1)
        elif dims == 4:
            y = y.view(shape[0], shape[2], shape[3], shape[1]).permute(0, 3, 1, 2)
            att = att.view(shape[0], shape[2], shape[3], self.mem_dim).permute(0, 3, 1, 2)
        else:
            y = y.view(shape[0], shape[2], shape[3], shape[4], shape[1]).permute(0, 4, 1, 2, 3)
            att = att.view(shape[0], shape[2], shape[3], shape[4], self.mem_dim).permute(0, 4, 1, 2, 3)
        return {"output": y, "att": att}

    def diversity_loss(self) -> torch.Tensor:
        return self.memory.diversity_loss()
