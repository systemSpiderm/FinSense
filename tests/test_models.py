"""Contract tests for the Member 3 dataset and models.

Run with ``python -m pytest tests/test_models.py -q`` from the repository root.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dataset import (
    FORWARD_HORIZON,
    MARKET_FEATURES,
    SENTIMENT_FEATURES,
    build_datasets,
    load_panel,
)
from models import MODEL_NAMES, build_model, count_parameters

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "processed"
SEQ_LEN = 12


@pytest.fixture(scope="module")
def bundle():
    return build_datasets(DATA_DIR, seq_len=SEQ_LEN)


@pytest.fixture(scope="module")
def dims(bundle):
    return len(MARKET_FEATURES), len(SENTIMENT_FEATURES)


def test_splits_are_non_empty_and_chronological(bundle):
    counts = bundle.meta["counts"]
    assert all(counts[name] > 0 for name in ("train", "val", "test"))
    assert counts["train"] > counts["val"] + counts["test"]

    # Splits are ordered by the date on which each label is realised.
    # (builtin max: numpy 2.x no longer provides a string ufunc)
    assert max(bundle.train.realised) < min(bundle.val.realised)
    assert max(bundle.val.realised) < min(bundle.test.realised)


def test_labels_do_not_leak_across_splits(bundle):
    """A training label must never be realised inside validation or test."""
    assert (bundle.train.realised <= "2021-12-31").all()
    assert (bundle.val.realised > "2021-12-31").all()
    assert (bundle.val.realised <= "2022-12-31").all()
    assert (bundle.test.realised > "2022-12-31").all()
    assert FORWARD_HORIZON == 5


def test_scaler_is_fitted_on_train_rows_only(bundle):
    """Statistics must come from the training slice, never from val/test rows."""
    frame = load_panel(DATA_DIR)
    cutoff = pd.Timestamp("2021-12-31")
    train_only = frame.loc[frame["date"] <= cutoff, MARKET_FEATURES].to_numpy(dtype=float)
    everything = frame[MARKET_FEATURES].to_numpy(dtype=float)

    assert np.allclose(bundle.scaler.market_mean, train_only.mean(axis=0), atol=1e-5)
    # ... and it is genuinely different from a full-panel fit (no leakage).
    assert not np.allclose(bundle.scaler.market_mean, everything.mean(axis=0), atol=1e-5)


def test_windows_have_expected_shape_and_no_nan(bundle):
    sample = bundle.train[0]
    assert sample["market"].shape == (SEQ_LEN, len(MARKET_FEATURES))
    assert sample["sentiment"].shape == (SEQ_LEN, len(SENTIMENT_FEATURES))
    assert sample["trend"].shape == (1,)
    assert sample["vol"].shape == (1,)
    for key in ("market", "sentiment", "trend", "vol"):
        assert torch.isfinite(sample[key]).all(), f"non-finite values in {key}"


def test_window_does_not_cross_tickers(bundle):
    for sample, sample_date in list(zip(bundle.train.samples, bundle.train.sample_dates))[::200]:
        window = bundle.train.dates[sample.start : sample.end + 1]
        assert len(window) == SEQ_LEN
        assert len(set(window)) == SEQ_LEN  # strictly increasing dates
        assert window[-1] == sample_date


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_forward_shapes(name, dims, bundle):
    n_market, n_sent = dims
    model = build_model(
        name,
        n_market=n_market,
        n_sentiment=n_sent,
        seq_len=SEQ_LEN,
        hidden=16,
        dropout=0.0,
    )
    batch = torch.utils.data.default_collate([bundle.train[i] for i in range(8)])
    out = model(batch["market"], batch["sentiment"])

    assert out["trend_logit"].shape == (8, 1)
    assert out["vol"].shape == (8, 1)
    assert torch.isfinite(out["trend_logit"]).all()
    assert torch.isfinite(out["vol"]).all()
    if "attention" in out:
        assert out["attention"].shape == (8, SEQ_LEN)
        assert torch.allclose(out["attention"].sum(dim=1), torch.ones(8), atol=1e-5)
    if "gate" in out:
        assert out["gate"].shape == (8, SEQ_LEN)
        assert ((out["gate"] >= 0) & (out["gate"] <= 1)).all()


def test_gradients_flow(dims, bundle):
    n_market, n_sent = dims
    model = build_model(
        "finsense_vol", n_market=n_market, n_sentiment=n_sent, seq_len=SEQ_LEN, hidden=16
    )
    batch = torch.utils.data.default_collate([bundle.train[i] for i in range(4)])
    out = model(batch["market"], batch["sentiment"])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        out["trend_logit"], batch["trend"]
    ) + torch.nn.functional.mse_loss(out["vol"], batch["vol"])
    loss.backward()

    grads = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert grads, "no gradients were produced"
    assert all(np.isfinite(g) for g in grads)
    assert sum(grads) > 0


def test_price_only_variant_ignores_sentiment(dims):
    n_market, _ = dims
    model = build_model(
        "finsense_vol",
        n_market=n_market,
        n_sentiment=0,
        seq_len=SEQ_LEN,
        hidden=16,
        fusion="market_only",
    )
    market = torch.randn(3, SEQ_LEN, n_market)
    out = model(market, None)
    assert "gate" not in out
    assert out["trend_logit"].shape == (3, 1)


def test_parameter_counts_are_modest(dims):
    """Sanity check that we are not accidentally building a huge network."""
    n_market, n_sent = dims
    for name in MODEL_NAMES:
        model = build_model(
            name, n_market=n_market, n_sentiment=n_sent, seq_len=SEQ_LEN, hidden=64
        )
        assert 0 < count_parameters(model) < 500_000
