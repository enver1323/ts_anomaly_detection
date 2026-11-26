"""Training utilities shared by the detectors."""
from __future__ import annotations

import copy
import os
import random
from typing import Optional

import numpy as np
import torch


def fix_random_seed(seed: Optional[int] = 2021) -> None:
    """Same seeding as the TAB harness (python, numpy, torch)."""
    if seed is None:
        return
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


class EarlyStopping:
    """Keeps an in-memory copy of the best state_dict; optionally also writes it to disk."""

    def __init__(self, patience: int = 7, delta: float = 0.0, verbose: bool = True):
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False
        self.val_loss_min = float("inf")
        self.best_state = None

    def __call__(self, val_loss: float, model: torch.nn.Module, path: Optional[str] = None) -> None:
        score = -val_loss
        if self.best_score is not None and score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"  EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
            return
        if self.verbose:
            print(f"  Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model ...")
        self.best_score = score
        self.val_loss_min = val_loss
        self.best_state = copy.deepcopy(model.state_dict())
        self.counter = 0
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            torch.save(self.best_state, path)


def clip_max_norm(global_step: int, warmup_steps: int, start: float = 5.0, end: float = 1.0) -> float:
    """Gradient-clipping threshold annealed linearly from `start` to `end` over the warmup steps."""
    if warmup_steps <= 0:
        return end
    t = min(1.0, global_step / warmup_steps)
    return start + (end - start) * t
