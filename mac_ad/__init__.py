"""
mac_ad: standalone MAC time-series anomaly detectors extracted from the TAB-based research repo.

    from mac_ad import MAC, load_dataset, evaluate

    ds = load_dataset("PSM.csv", data_dir=".../anomaly_detect/data", meta_path=".../DETECT_META.csv")
    det = MAC().fit(ds.train)
    preds, scores = det.predict(ds.test)          # {anomaly_ratio: 0/1 labels}, point scores
    results = evaluate(ds.test_labels, preds, scores)
"""
from .data import AnomalyDataset, load_dataset, read_tab_csv
from .detectors import DETECTORS, MAC, MACConfig, MaskedAE, MaskedAEConfig, get_detector
from .metrics import evaluate, label_metrics, score_metrics
from .training import fix_random_seed

__version__ = "0.1.0"

__all__ = [
    "AnomalyDataset",
    "DETECTORS",
    "MAC",
    "MACConfig",
    "MaskedAE",
    "MaskedAEConfig",
    "evaluate",
    "fix_random_seed",
    "get_detector",
    "label_metrics",
    "load_dataset",
    "read_tab_csv",
    "score_metrics",
]
