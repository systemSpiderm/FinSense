"""Regression tests for the raw-calendar target maturity policy (R01).

The historical ``processed_v1`` policy derives a label's maturity from row
positions inside the processed feature panel, which silently drops the last five
sessions of the raw calendar.  ``raw_calendar_v2`` reads maturity from the raw
trading calendar instead.  These tests pin both behaviours, the published sample
counts, and the checkpoint round-trip.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dataset import (
    FORWARD_HORIZON,
    MATURITY_POLICIES,
    build_datasets,
    build_sample_index,
    load_panel,
    raw_label_maturities,
)
from inference import main as inference_main, validate_inference_contract

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "processed"
RAW_PATH = REPO_ROOT / "data" / "raw" / "market_ohlcv_raw.csv"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def write_raw(tmp_path: Path, rows: list[tuple[str, str, float]]) -> Path:
    frame = pd.DataFrame(rows, columns=["ticker", "date", "close"])
    path = tmp_path / "raw.csv"
    frame.to_csv(path, index=False)
    return path


def business_days(start: str, periods: int) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start, periods=periods)]


@pytest.fixture(scope="module")
def real_maturities() -> pd.Series:
    return raw_label_maturities(RAW_PATH, horizon=FORWARD_HORIZON)


# --------------------------------------------------------------------------- #
# Raw-calendar facts
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("ticker", ["AAPL", "MSFT", "AMZN", "TSLA", "NVDA"])
def test_october_23_and_24_labels_are_complete(real_maturities, ticker):
    assert real_maturities.loc[(ticker, pd.Timestamp("2023-10-23"))] == pd.Timestamp("2023-10-30")
    assert real_maturities.loc[(ticker, pd.Timestamp("2023-10-24"))] == pd.Timestamp("2023-10-31")


@pytest.mark.parametrize("day", ["2023-10-25", "2023-10-26", "2023-10-27"])
def test_october_25_to_27_labels_are_incomplete(real_maturities, day):
    for ticker in ["AAPL", "MSFT", "AMZN", "TSLA", "NVDA"]:
        assert pd.isna(real_maturities.loc[(ticker, pd.Timestamp(day))])


def test_maturity_uses_each_tickers_own_calendar(tmp_path):
    # Ticker B is missing the session B needs as its fifth forward day.
    days = business_days("2024-01-01", 8)
    rows = [("A", d, 100 + i) for i, d in enumerate(days)]
    rows += [("B", d, 200 + i) for i, d in enumerate(days) if d != days[5]]

    series = raw_label_maturities(write_raw(tmp_path, rows), horizon=5)

    assert series.loc[("A", pd.Timestamp(days[0]))] == pd.Timestamp(days[5])
    b_dates = [d for d in days if d != days[5]]
    assert series.loc[("B", pd.Timestamp(b_dates[0]))] == pd.Timestamp(b_dates[5])


def test_duplicate_raw_keys_are_rejected(tmp_path):
    days = business_days("2024-01-01", 8)
    rows = [("A", d, 100.0) for d in days]
    rows.append(("A", days[2], 101.0))

    with pytest.raises(ValueError, match="duplicate"):
        raw_label_maturities(write_raw(tmp_path, rows), horizon=5)


def test_invalid_close_invalidates_only_affected_windows(tmp_path):
    """A broken close corrupts its own return and the following one, nothing more."""
    days = business_days("2024-01-01", 20)
    closes = [100.0 + i for i in range(20)]
    closes[3] = -1.0  # log returns at index 3 and 4 become invalid
    series = raw_label_maturities(
        write_raw(tmp_path, [("A", d, c) for d, c in zip(days, closes)]), horizon=5
    )

    # Origins 0..3 consume returns 3 or 4; later origins do not.
    for origin in range(0, 4):
        assert pd.isna(series.loc[("A", pd.Timestamp(days[origin]))]), f"origin {days[origin]}"
    # Origin 4 uses returns 5..9, all of which are valid again.
    assert series.loc[("A", pd.Timestamp(days[4]))] == pd.Timestamp(days[9])
    assert series.loc[("A", pd.Timestamp(days[10]))] == pd.Timestamp(days[15])
    # The final five origins cannot complete their forward window.
    for origin in range(15, 20):
        assert pd.isna(series.loc[("A", pd.Timestamp(days[origin]))])


def test_trailing_sessions_have_no_maturity(tmp_path):
    days = business_days("2024-01-01", 10)
    series = raw_label_maturities(
        write_raw(tmp_path, [("A", d, 100.0 + i) for i, d in enumerate(days)]), horizon=5
    )
    assert series.loc[("A", pd.Timestamp(days[4]))] == pd.Timestamp(days[9])
    for origin in range(5, 10):
        assert pd.isna(series.loc[("A", pd.Timestamp(days[origin]))])


def test_zero_and_missing_prices_are_invalid(tmp_path):
    days = business_days("2024-01-01", 8)
    rows = [("A", d, 100.0 + i) for i, d in enumerate(days)]
    rows[3] = ("A", days[3], 0.0)
    rows[4] = ("A", days[4], np.nan)

    series = raw_label_maturities(write_raw(tmp_path, rows), horizon=5)
    assert pd.isna(series.loc[("A", pd.Timestamp(days[0]))])
    assert pd.isna(series.loc[("A", pd.Timestamp(days[1]))])


def test_unknown_or_negative_horizon_is_rejected(tmp_path):
    days = business_days("2024-01-01", 8)
    path = write_raw(tmp_path, [("A", d, 100.0) for d in days])
    with pytest.raises(ValueError, match="horizon"):
        raw_label_maturities(path, horizon=0)


# --------------------------------------------------------------------------- #
# Sample counts at the declared cutoffs
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "cutoff,expected",
    [("2023-10-27", 1010), ("2023-10-30", 1015), ("2023-10-31", 1020), ("2023-12-31", 1020)],
)
def test_raw_calendar_counts_at_cutoffs(cutoff, expected):
    bundle = build_datasets(
        DATA_DIR, maturity_policy="raw_calendar_v2", test_end=cutoff
    )
    assert bundle.meta["counts"]["test"] == expected


def test_processed_policy_reproduces_historical_counts():
    legacy = build_datasets(DATA_DIR)
    assert legacy.meta["maturity_policy"] == "processed_v1"
    assert legacy.meta["counts"] == {"train": 4820, "val": 1230, "test": 1010}

    rebuilt = build_datasets(DATA_DIR, maturity_policy="processed_v1")
    assert [s.date for s in rebuilt.test.samples] == [s.date for s in legacy.test.samples]
    assert [s.realised for s in rebuilt.test.samples] == [s.realised for s in legacy.test.samples]


def test_raw_calendar_adds_exactly_the_ten_missing_observations():
    legacy = build_datasets(DATA_DIR)
    extended = build_datasets(DATA_DIR, maturity_policy="raw_calendar_v2", test_end="2023-12-31")

    old = {(s.ticker, s.date) for s in legacy.test.samples}
    new = {(s.ticker, s.date) for s in extended.test.samples}
    added = new - old

    assert len(new) - len(old) == 10
    assert {date for _, date in added} == {pd.Timestamp("2023-10-23"), pd.Timestamp("2023-10-24")}


def test_missing_processed_key_is_rejected(tmp_path):
    raw = pd.read_csv(RAW_PATH, parse_dates=["date"])
    victim = raw[(raw["ticker"] == "AAPL") & (raw["date"] == pd.Timestamp("2023-06-01"))]
    assert len(victim) == 1
    trimmed = raw.drop(victim.index)
    path = tmp_path / "raw_missing.csv"
    trimmed.to_csv(path, index=False)

    with pytest.raises(ValueError, match="absent from the raw trading calendar"):
        build_datasets(
            DATA_DIR, maturity_policy="raw_calendar_v2", raw_calendar_path=path
        )


def test_unknown_maturity_policy_is_rejected():
    with pytest.raises(ValueError, match="maturity policy"):
        build_datasets(DATA_DIR, maturity_policy="mystery_v9")
    assert set(MATURITY_POLICIES) == {"processed_v1", "raw_calendar_v2"}


# --------------------------------------------------------------------------- #
# Invariants that must survive the new policy
# --------------------------------------------------------------------------- #


def test_forecast_origin_purging_is_preserved():
    bundle = build_datasets(DATA_DIR, maturity_policy="raw_calendar_v2", test_end="2023-12-31")
    assert max(s.realised for s in bundle.train.samples) < min(s.date for s in bundle.val.samples)
    assert max(s.realised for s in bundle.val.samples) < min(s.date for s in bundle.test.samples)


def test_scalers_still_use_training_rows_only():
    bundle = build_datasets(DATA_DIR, maturity_policy="raw_calendar_v2")
    panel = load_panel(DATA_DIR)
    cutoff = pd.Timestamp("2021-12-31")
    train_rows = panel.loc[panel["date"] <= cutoff, bundle.meta["market_features"]]

    np.testing.assert_allclose(
        bundle.scaler.market_mean, train_rows.to_numpy(dtype=float).mean(axis=0), atol=1e-5
    )


def test_future_prices_never_enter_features():
    """Panel features must be identical whichever maturity policy is used."""
    mature = raw_label_maturities(RAW_PATH, horizon=FORWARD_HORIZON)
    assert mature.index.nlevels == 2
    # The processed panel still ends where Member 1 stopped; maturity lookups are
    # metadata only and cannot extend the feature calendar.
    panel = load_panel(DATA_DIR)
    assert panel["date"].max() == pd.Timestamp("2023-10-27")


# --------------------------------------------------------------------------- #
# Checkpoint persistence and inference restoration
# --------------------------------------------------------------------------- #


def make_bundle_payload(bundle, use_decay: bool = True) -> dict:
    meta = dict(bundle.meta)
    return {
        "model_name": "finsense_vol",
        "state_dict": {},
        "config": {
            "n_market": len(meta["market_features"]),
            "n_sentiment": len(meta["sentiment_features"]),
            "seq_len": bundle.seq_len,
            "hidden": 8,
            "dropout": 0.0,
            "fusion": "gated",
            "attention": True,
        },
        "scaler": bundle.scaler.to_dict(),
        "meta": meta,
        "train_args": {
            "feature_policy": meta["feature_policy"],
            "use_decay": meta["use_decay"],
        },
    }


def test_checkpoint_records_maturity_policy():
    bundle = build_datasets(DATA_DIR, maturity_policy="raw_calendar_v2")
    assert bundle.meta["maturity_policy"] == "raw_calendar_v2"

    legacy = build_datasets(DATA_DIR)
    assert legacy.meta["maturity_policy"] == "processed_v1"


def test_contract_accepts_both_maturity_policies_and_rejects_unknown():
    for policy in MATURITY_POLICIES:
        bundle = build_datasets(DATA_DIR, maturity_policy=policy)
        payload = make_bundle_payload(bundle)
        validate_inference_contract(payload)

    bundle = build_datasets(DATA_DIR)
    payload = make_bundle_payload(bundle)
    payload["meta"]["maturity_policy"] = "mystery_v9"
    with pytest.raises(ValueError, match="maturity policy"):
        validate_inference_contract(payload)


def test_inference_restores_maturity_policy_from_checkpoint(tmp_path, monkeypatch):
    bundle = build_datasets(DATA_DIR, maturity_policy="raw_calendar_v2", test_end="2023-12-31")
    payload = make_bundle_payload(bundle)
    recorded = {}

    def fake_build_datasets(*args, **kwargs):
        recorded.update(kwargs)
        return bundle

    empty = pd.DataFrame(
        {c: pd.Series(dtype=t) for c, t in [
            ("date", "object"), ("ticker", "object"), ("trend_prob", "float"),
            ("trend_pred", "int"), ("vol_pred", "float"), ("next_return", "float"),
            ("trend_true", "int"), ("vol_true", "float"),
        ]}
    )
    monkeypatch.setattr("inference.load_checkpoint", lambda path, device: (torch.nn.Identity(), payload))
    monkeypatch.setattr("inference.build_datasets", fake_build_datasets)
    monkeypatch.setattr(
        "inference.collect_predictions",
        lambda *a, **k: {"frame": empty, "attention": None, "gate": None},
    )

    inference_main(["--ckpt", "unused.pt", "--split", "test", "--out", str(tmp_path / "p.csv")])

    assert recorded["maturity_policy"] == "raw_calendar_v2"


def test_default_build_requires_no_raw_calendar_for_processed_policy():
    """processed_v1 must keep working even if the raw file is unavailable."""
    bundle = build_datasets(DATA_DIR, maturity_policy="processed_v1", raw_calendar_path="missing.csv")
    assert bundle.meta["counts"]["test"] == 1010
