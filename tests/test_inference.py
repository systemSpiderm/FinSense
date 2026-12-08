"""Regression tests for the inference interface used by Members 4 and 5."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from dataset import build_datasets
from inference import collect_predictions
from models import build_model

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "processed"
SEQ_LEN = 12


@pytest.fixture(scope="module")
def bundle():
    return build_datasets(DATA_DIR, seq_len=SEQ_LEN)


@pytest.fixture(scope="module")
def tiny_model(bundle):
    return build_model(
        "finsense_vol",
        n_market=len(bundle.meta["market_features"]),
        n_sentiment=len(bundle.meta["sentiment_features"]),
        seq_len=SEQ_LEN,
        hidden=8,
        dropout=0.0,
    )


def test_inference_reports_original_units(bundle, tiny_model):
    """Predictions and truth must both be in original volatility units.

    A previous version leaked the standardised target into ``vol_true`` while
    returning un-standardised predictions, which silently produced R2 < 0.
    """
    loader = DataLoader(bundle.test, batch_size=128, shuffle=False)
    result = collect_predictions(tiny_model, loader, bundle.scaler, torch.device("cpu"))
    frame = result["frame"]

    ends = np.array([s.end for s in bundle.test.samples])
    np.testing.assert_allclose(
        frame["vol_true"].to_numpy(), bundle.test.raw_vol[ends], rtol=1e-5, atol=1e-6
    )


def test_inference_row_order_matches_dataset(bundle, tiny_model):
    loader = DataLoader(bundle.test, batch_size=64, shuffle=False)
    result = collect_predictions(tiny_model, loader, bundle.scaler, torch.device("cpu"))
    frame = result["frame"]

    expected_dates = bundle.test.dates[[s.end for s in bundle.test.samples]]
    assert (frame["date"].to_numpy() == expected_dates).all()

    expected_tickers = bundle.test.tickers[[s.end for s in bundle.test.samples]]
    assert (frame["ticker"].to_numpy() == expected_tickers).all()


def test_attention_matrix_is_aligned_with_predictions(bundle, tiny_model):
    loader = DataLoader(bundle.test, batch_size=64, shuffle=False)
    result = collect_predictions(tiny_model, loader, bundle.scaler, torch.device("cpu"))
    attention = result["attention"]
    frame = result["frame"]

    assert attention is not None
    assert attention.shape == (len(frame), SEQ_LEN)
    assert np.allclose(attention.sum(axis=1), 1.0, atol=1e-5)


def test_probabilities_are_valid(bundle, tiny_model):
    loader = DataLoader(bundle.test, batch_size=256, shuffle=False)
    result = collect_predictions(tiny_model, loader, bundle.scaler, torch.device("cpu"))
    frame = result["frame"]

    prob = frame["trend_prob"].to_numpy()
    assert ((prob >= 0) & (prob <= 1)).all()
    assert np.isfinite(frame["vol_pred"].to_numpy()).all()
    assert (frame["vol_pred"].to_numpy() > 0).all()
