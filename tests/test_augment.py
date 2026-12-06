"""Training-time augmentation (results/augment_dhth_protocol.md) and AUC helpers."""
import numpy as np
import pytest
import torch

from src import cnn, metrics
from tests.test_cnn import synthetic


def batch(n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, 64, 30, generator=g)
    x[:, 1] = 0.0
    x[:, 1, :, 12:18] = 1.0
    return x


def test_zero_widths_and_no_shift_is_identity():
    x = batch()
    out = cnn.augment_batch(x, torch.Generator().manual_seed(0), max_shift=0, max_freq=0, max_time=0)
    assert torch.equal(out, x)


def test_augment_does_not_modify_its_input():
    x = batch()
    before = x.clone()
    cnn.augment_batch(x, torch.Generator().manual_seed(0))
    assert torch.equal(x, before)


def test_shape_is_preserved_and_mask_stays_binary():
    out = cnn.augment_batch(batch(), torch.Generator().manual_seed(1))
    assert out.shape == (8, 2, 64, 30)
    assert set(out[:, 1].unique().tolist()) <= {0.0, 1.0}


def test_shift_moves_spectrogram_and_mask_together():
    x = batch(n=64)
    x[:, 0] = torch.arange(30, dtype=torch.float32)  # each frame tagged with its index
    out = cnn.augment_batch(x, torch.Generator().manual_seed(2), max_shift=2, max_freq=0, max_time=0)
    for i in range(64):
        mask_start = int(out[i, 1, 0].nonzero()[0])
        shift = mask_start - 12
        assert -2 <= shift <= 2
        assert out[i, 0, 0, mask_start] == 12  # the frame that carried the phone moved with the mask
    shifts = {int(out[i, 1, 0].nonzero()[0]) - 12 for i in range(64)}
    assert len(shifts) > 1


def test_shift_fills_vacated_frames_with_the_window_minimum():
    x = batch(n=32)
    out = cnn.augment_batch(x, torch.Generator().manual_seed(3), max_shift=2, max_freq=0, max_time=0)
    for i in range(32):
        shift = int(out[i, 1, 0].nonzero()[0]) - 12
        if shift > 0:
            assert torch.all(out[i, 0, :, :shift] == x[i, 0].min())
            assert torch.all(out[i, 1, :, :shift] == 0)
        if shift < 0:
            assert torch.all(out[i, 0, :, shift:] == x[i, 0].min())


def test_frequency_mask_zeroes_whole_mel_rows_of_the_spectrogram_only():
    x = batch(n=32) + 5.0  # no exact zeros in the spectrogram
    x[:, 1] -= 5.0
    out = cnn.augment_batch(x, torch.Generator().manual_seed(4), max_shift=0, max_freq=8, max_time=0)
    zero_rows = (out[:, 0] == 0).all(dim=2)  # (N, 64)
    widths = zero_rows.sum(dim=1)
    assert widths.max() <= 8 and widths.max() > 0
    assert torch.equal(out[:, 1], x[:, 1])


def test_time_mask_is_at_most_three_frames():
    x = batch(n=64) + 5.0
    x[:, 1] -= 5.0
    out = cnn.augment_batch(x, torch.Generator().manual_seed(5), max_shift=0, max_freq=0, max_time=3)
    widths = (out[:, 0] == 0).all(dim=1).sum(dim=1)
    assert widths.max() <= 3 and widths.max() > 0


def test_training_with_augmentation_still_learns_and_is_deterministic():
    train, val, test = synthetic(600, 1), synthetic(300, 2), synthetic(300, 3)
    model, norm, h1 = cnn.train_model(train, val, epochs=6, batch_size=64, seed=0, device="cpu", augment=True)
    _, _, h2 = cnn.train_model(train, val, epochs=2, batch_size=64, seed=0, device="cpu", augment=True)
    _, _, h3 = cnn.train_model(train, val, epochs=2, batch_size=64, seed=0, device="cpu", augment=False)
    pred = (cnn.predict_scores(model, norm, test, device="cpu") >= h1["threshold"]).astype(int)
    assert metrics.prf(test["label"], pred)["f1"] > 0.8
    assert h1["train_loss"][:2] == h2["train_loss"]
    assert h2["train_loss"] != h3["train_loss"]


# --- AUC ----------------------------------------------------------------------


def test_auc_perfect_reversed_and_ties():
    y = np.array([0, 0, 1, 1])
    assert metrics.auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert metrics.auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert metrics.auc(y, np.full(4, 0.5)) == 0.5


def test_auc_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200), 1)  # many ties
    pos, neg = s[y == 1], s[y == 0]
    expected = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
    assert metrics.auc(y, s) == pytest.approx(expected)


def test_bootstrap_auc_interval_is_deterministic_and_brackets_point():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = y * 0.3 + rng.random(300)
    lo1, hi1 = metrics.bootstrap_auc_ci(y, s, n=200, seed=0)
    lo2, hi2 = metrics.bootstrap_auc_ci(y, s, n=200, seed=0)
    assert (lo1, hi1) == (lo2, hi2)
    assert lo1 < metrics.auc(y, s) < hi1
