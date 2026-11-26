"""
Data assembly: reading TAB-format CSVs, train/test splitting, and sliding-window loaders.

TAB stores every series in "long" format, one block per column, with the label block last:

    date,data,cols
    1,0.73,feature_0
    ...
    1,0.0,label

The train/test border for each file is the `train_lens` field of `DETECT_META.csv`.
Plain wide CSVs (one column per feature + an optional `label` column) are also accepted.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ArrayLike = Union[np.ndarray, pd.DataFrame]


@dataclass
class AnomalyDataset:
    name: str
    train: np.ndarray  # (T_train, D) float64
    test: np.ndarray  # (T_test, D) float64
    train_labels: Optional[np.ndarray]  # (T_train,) int or None
    test_labels: Optional[np.ndarray]  # (T_test,) int or None
    feature_names: List[str]

    @property
    def n_features(self) -> int:
        return self.train.shape[1]

    def __repr__(self) -> str:
        rate = "n/a" if self.test_labels is None else f"{self.test_labels.mean():.2%}"
        return (
            f"AnomalyDataset({self.name!r}, features={self.n_features}, train={len(self.train)}, "
            f"test={len(self.test)}, test_anomaly_rate={rate})"
        )


def read_tab_csv(path: str, nrows: Optional[int] = None) -> pd.DataFrame:
    """Read a TAB long-format CSV (or a plain wide CSV) into a wide DataFrame."""
    raw = pd.read_csv(path)
    if {"data", "cols"}.issubset(raw.columns):
        cols = raw["cols"].to_numpy()
        names = pd.unique(cols)
        n_points = len(raw) // len(names)
        contiguous = len(raw) == n_points * len(names) and np.array_equal(cols, np.repeat(names, n_points))
        if contiguous:
            values = raw["data"].to_numpy().reshape(len(names), n_points).T
            df = pd.DataFrame(values, columns=list(names))
        else:
            index_col = raw.columns[0] if raw.columns[0] not in ("data", "cols") else None
            if index_col is None:
                raise ValueError(f"{path}: long-format blocks are not contiguous and there is no index column")
            df = raw.pivot(index=index_col, columns="cols", values="data")[list(names)].reset_index(drop=True)
    else:
        df = raw.drop(columns=[c for c in ("date", "timestamp") if c in raw.columns])

    if nrows is not None:
        df = df.iloc[:nrows]
    return df.reset_index(drop=True)


def read_meta(meta_path: str) -> pd.DataFrame:
    return pd.read_csv(meta_path)


def _meta_train_len(meta_path: str, file_name: str) -> int:
    meta = read_meta(meta_path)
    row = meta.loc[meta["file_name"] == file_name]
    if row.empty:
        raise KeyError(f"{file_name} not found in {meta_path}")
    return int(row["train_lens"].iloc[0])


def load_dataset(
    file: str,
    data_dir: Optional[str] = None,
    meta_path: Optional[str] = None,
    train_len: Optional[int] = None,
    train_ratio: Optional[float] = None,
    cache_dir: Optional[str] = None,
) -> AnomalyDataset:
    """
    Load one series and split it into train/test.

    The split point is taken from (in order): `train_len`, the `train_lens` entry of
    `meta_path` (TAB's DETECT_META.csv), or `train_ratio`.

    `cache_dir`, if given, stores the parsed series as .npz so that later loads skip CSV parsing
    (SMD.csv is ~1.3 GB of text).
    """
    path = file if data_dir is None else os.path.join(data_dir, file)
    file_name = os.path.basename(path)
    name = os.path.splitext(file_name)[0]

    values, labels, feature_names = None, None, None
    cache_file = os.path.join(cache_dir, f"{name}.npz") if cache_dir else None
    if cache_file and os.path.exists(cache_file) and os.path.getmtime(cache_file) >= os.path.getmtime(path):
        cached = np.load(cache_file, allow_pickle=False)
        values = cached["values"]
        labels = cached["labels"] if cached["has_labels"] else None
        feature_names = [str(c) for c in cached["feature_names"]]

    if values is None:
        df = read_tab_csv(path)
        if "label" in df.columns:
            labels = df.pop("label").to_numpy().astype(np.int64)
        feature_names = [str(c) for c in df.columns]
        values = df.to_numpy(dtype=np.float64)
        if cache_file:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez(
                cache_file,
                values=values,
                labels=labels if labels is not None else np.zeros(0, dtype=np.int64),
                has_labels=labels is not None,
                feature_names=np.array(feature_names),
            )

    if train_len is None and meta_path is not None:
        train_len = _meta_train_len(meta_path, file_name)
    if train_len is None and train_ratio is not None:
        train_len = int(len(values) * train_ratio)
    if train_len is None:
        raise ValueError("Pass one of train_len, meta_path or train_ratio to define the train/test split")

    return AnomalyDataset(
        name=name,
        train=values[:train_len],
        test=values[train_len:],
        train_labels=None if labels is None else labels[:train_len],
        test_labels=None if labels is None else labels[train_len:],
        feature_names=feature_names,
    )


def as_2d_array(data: ArrayLike) -> np.ndarray:
    """DataFrame / array -> (T, D) float64 array. A `label` column, if present, is dropped."""
    if isinstance(data, pd.DataFrame):
        data = data.drop(columns=[c for c in ("label",) if c in data.columns]).to_numpy()
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"Expected a (T, D) array, got shape {arr.shape}")
    return arr


class SlidingWindowDataset(Dataset):
    """All length-`win_size` windows with stride 1 over a (T, D) float32 array."""

    def __init__(self, data: np.ndarray, win_size: int):
        if len(data) < win_size:
            raise ValueError(f"Series of length {len(data)} is shorter than the window size {win_size}")
        self.data = np.ascontiguousarray(data, dtype=np.float32)
        self.win_size = win_size

    def __len__(self) -> int:
        return len(self.data) - self.win_size + 1

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(self.data[index : index + self.win_size])


def make_window_loader(data: np.ndarray, win_size: int, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        SlidingWindowDataset(data, win_size),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
    )


def train_val_split(data: np.ndarray, train_ratio: float):
    """Chronological split: first `train_ratio` of the rows for training, the rest for validation."""
    border = int(len(data) * train_ratio)
    return data[:border], data[border:]
