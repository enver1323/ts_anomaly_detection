import numpy as np
import pandas as pd
import pytest
import torch

from mac_ad import MAC, MaskedAE, evaluate, fix_random_seed, load_dataset, read_tab_csv
from mac_ad.metrics import point_adjust
from mac_ad.scoring import RowSampler, threshold_labels, windows_to_point_scores

torch.set_num_threads(2)


def _reference_fold(loss_t, total_len, agg):
    """The original loop implementation from the TAB adapter."""
    n, win = loss_t.shape
    if agg == "mean":
        s = np.zeros(total_len)
        c = np.zeros(total_len)
        for i in range(n):
            end = min(i + win, total_len)
            s[i:end] += loss_t[i, : end - i]
            c[i:end] += 1.0
        return s / np.maximum(c, 1.0)
    if agg == "max":
        s = np.zeros(total_len)
        for i in range(n):
            end = min(i + win, total_len)
            s[i:end] = np.maximum(s[i:end], loss_t[i, : end - i])
        return s
    mean_s, max_s = _reference_fold(loss_t, total_len, "mean"), _reference_fold(loss_t, total_len, "max")
    g = max_s / (mean_s + 1e-8)
    w = 1 / (1 + np.exp(-5 * (g - 1.5)))
    return (1 - w) * mean_s + w * max_s


def _reference_point_adjust(actual, predicted):
    predicted = predicted.copy()
    state = False
    for i in range(len(actual)):
        if actual[i] == 1 and predicted[i] == 1 and not state:
            state = True
            for j in range(i, -1, -1):
                if actual[j] == 0:
                    break
                predicted[j] = 1
            for j in range(i, len(actual)):
                if actual[j] == 0:
                    break
                predicted[j] = 1
        elif actual[i] == 0:
            state = False
        if state:
            predicted[i] = 1
    return predicted


def _toy_series(T=1200, D=4, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    x = np.stack([np.sin(t / 15 + i) + 0.1 * rng.standard_normal(T) for i in range(D)], 1)
    labels = np.zeros(T, int)
    x[1000:1015, 0] += 4
    labels[1000:1015] = 1
    return x, labels


@pytest.mark.parametrize("agg", ["mean", "max", "mean_max"])
def test_fold_matches_reference_exactly(agg):
    rng = np.random.default_rng(1)
    loss_t = rng.random((300, 25)).astype(np.float32)
    ours = windows_to_point_scores(loss_t, 300 + 25 - 1, agg)
    np.testing.assert_array_equal(ours, _reference_fold(loss_t, 300 + 25 - 1, agg))


def test_point_adjust_matches_reference():
    rng = np.random.default_rng(2)
    for _ in range(50):
        actual = (rng.random(400) < 0.1).astype(int)
        actual[100:140] = 1
        pred = (rng.random(400) < 0.05).astype(int)
        np.testing.assert_array_equal(point_adjust(actual, pred), _reference_point_adjust(actual, pred))


def test_row_sampler_matches_full_index_select():
    n_windows, win, d = 5000, 50, 3  # 250k rows > 200k -> subsampled
    full = torch.rand(n_windows, win, d)
    torch.manual_seed(0)
    expected = full.reshape(-1, d).index_select(0, torch.randint(n_windows * win, (200_000,)))
    torch.manual_seed(0)
    sampler = RowSampler(n_windows, win, d)
    for start in range(0, n_windows, 128):
        sampler.add(full[start : start + 128])
    assert torch.equal(sampler.result(), expected)


def test_threshold_labels_percentile_convention():
    ref, test = np.arange(100.0), np.array([50.0, 98.5, 99.5])
    preds = threshold_labels(test, ref, [1, 50])
    assert preds[1].tolist() == [0, 0, 1]
    assert preds[50].tolist() == [0, 1, 1]


def test_read_and_split_tab_long_format(tmp_path):
    x, labels = _toy_series(T=60, D=2)
    rows = []
    for j, name in enumerate(["a", "b"]):
        rows += [(i + 1, x[i, j], name) for i in range(60)]
    rows += [(i + 1, labels[i], "label") for i in range(60)]
    pd.DataFrame(rows, columns=["date", "data", "cols"]).to_csv(tmp_path / "toy.csv", index=False)
    pd.DataFrame({"file_name": ["toy.csv"], "train_lens": [40]}).to_csv(tmp_path / "META.csv", index=False)

    df = read_tab_csv(str(tmp_path / "toy.csv"))
    assert list(df.columns) == ["a", "b", "label"]
    np.testing.assert_allclose(df[["a", "b"]].to_numpy(), x)

    ds = load_dataset("toy.csv", str(tmp_path), str(tmp_path / "META.csv"), cache_dir=str(tmp_path / "cache"))
    assert ds.train.shape == (40, 2) and ds.test.shape == (20, 2)
    assert ds.test_labels.tolist() == labels[40:].tolist()
    cached = load_dataset("toy.csv", str(tmp_path), str(tmp_path / "META.csv"), cache_dir=str(tmp_path / "cache"))
    np.testing.assert_array_equal(cached.test, ds.test)


@pytest.mark.parametrize("cls", [MAC, MaskedAE])
def test_fit_predict_save_load(cls, tmp_path):
    x, labels = _toy_series()
    fix_random_seed(2021)
    det = cls(n_window=32, num_epochs=1, batch_size=64, device="cpu", verbose=False).fit(x[:800])
    preds, scores = det.predict(x[800:])
    assert scores.shape == (400,) and np.isfinite(scores).all()
    assert set(preds) == set(det.config.anomaly_ratio)
    assert all(p.shape == (400,) for p in preds.values())
    results = evaluate(labels[800:], preds, scores)
    assert 0.0 <= results[5]["affiliation_f"] <= 1.0

    det.save(str(tmp_path / "det.pt"))
    again = cls.load(str(tmp_path / "det.pt"), device="cpu")
    np.testing.assert_array_equal(again.score(x[800:]), scores)


def test_seeded_training_is_deterministic():
    x, _ = _toy_series()
    runs = []
    for _ in range(2):
        fix_random_seed(7)
        runs.append(MAC(n_window=32, num_epochs=1, batch_size=64, device="cpu", verbose=False).fit(x[:800]).score(x[800:]))
    np.testing.assert_array_equal(runs[0], runs[1])


def test_unknown_override_raises():
    with pytest.raises(TypeError, match="use_dtw"):
        MAC(use_dtw=True)
