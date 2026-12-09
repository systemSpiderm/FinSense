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
    calendar_digest,
    expected_trading_sessions,
    load_panel,
    raw_label_maturities,
    read_reference_calendar,
)
from inference import (
    main as inference_main,
    resolve_reference_calendar,
    validate_inference_contract,
)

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
    # A hole inside a ticker's coverage is rejected rather than reinterpreted.
    days = business_days("2024-01-01", 8)
    rows = [("A", d, 100 + i) for i, d in enumerate(days)]
    rows += [("B", d, 200 + i) for i, d in enumerate(days) if d != days[5]]

    with pytest.raises(ValueError, match="missing for B"):
        raw_label_maturities(write_raw(tmp_path, rows), horizon=5)


def test_shorter_ticker_coverage_is_not_a_missing_session(tmp_path):
    """A ticker whose history simply starts later must still be accepted."""
    days = business_days("2024-01-01", 10)
    rows = [("A", d, 100 + i) for i, d in enumerate(days)]
    rows += [("B", d, 200 + i) for i, d in enumerate(days) if i >= 3]

    series = raw_label_maturities(write_raw(tmp_path, rows), horizon=5)

    assert series.loc[("A", pd.Timestamp(days[0]))] == pd.Timestamp(days[5])
    assert series.loc[("B", pd.Timestamp(days[3]))] == pd.Timestamp(days[8])
    # B has no rows before its coverage starts, and that is not a gap.
    assert ("B", pd.Timestamp(days[2])) not in series.index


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

    with pytest.raises(ValueError, match="missing for AAPL|absent from the raw trading calendar"):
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


# --------------------------------------------------------------------------- #
# V3 Fix B — missing trading sessions must not shift maturity
# --------------------------------------------------------------------------- #


def _raw_without(dates: list[str], tickers: list[str] | None = None) -> pd.DataFrame:
    raw = pd.read_csv(RAW_PATH, parse_dates=["date"])
    mask = raw["date"].isin(pd.to_datetime(dates))
    if tickers is not None:
        mask &= raw["ticker"].isin(tickers)
    return raw.loc[~mask].copy()


def _reference_csv(raw: pd.DataFrame, path: Path) -> Path:
    sessions = pd.Series(sorted(pd.unique(raw["date"]))).dt.strftime("%Y-%m-%d")
    pd.DataFrame({"date": sessions}).to_csv(path, index=False)
    return path


def test_missing_single_ticker_session_is_rejected(tmp_path):
    trimmed = _raw_without(["2023-10-30"], tickers=["AAPL"])
    path = tmp_path / "raw_missing_aapl.csv"
    trimmed.to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing for AAPL"):
        raw_label_maturities(path, horizon=5)


def test_missing_session_cannot_shift_october_23_maturity(tmp_path):
    """The reviewed defect: 2023-10-23 must never mature on 2023-10-31."""
    trimmed = _raw_without(["2023-10-30"], tickers=["AAPL"])
    path = tmp_path / "raw_missing_aapl.csv"
    trimmed.to_csv(path, index=False)

    with pytest.raises(ValueError, match="2023-10-30"):
        raw_label_maturities(path, horizon=5)

    unchanged = raw_label_maturities(RAW_PATH, horizon=5)
    assert unchanged.loc[("AAPL", pd.Timestamp("2023-10-23"))] == pd.Timestamp("2023-10-30")


def test_missing_session_inside_processed_period_is_rejected(tmp_path):
    trimmed = _raw_without(["2023-06-01"], tickers=["MSFT"])
    path = tmp_path / "raw_missing_msft.csv"
    trimmed.to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing for MSFT"):
        raw_label_maturities(path, horizon=5)

    with pytest.raises(ValueError, match="missing for MSFT"):
        build_datasets(DATA_DIR, maturity_policy="raw_calendar_v2", raw_calendar_path=path)


def test_session_missing_from_every_ticker_needs_reference_calendar(tmp_path):
    """Documented limitation: cross-ticker union cannot see a universal gap."""
    raw = pd.read_csv(RAW_PATH, parse_dates=["date"])
    trimmed = _raw_without(["2023-10-30"])
    path = tmp_path / "raw_no_1030.csv"
    trimmed.to_csv(path, index=False)

    # Without a reference calendar the omission is invisible and shifts maturity.
    shifted = raw_label_maturities(path, horizon=5)
    assert shifted.loc[("AAPL", pd.Timestamp("2023-10-23"))] == pd.Timestamp("2023-10-31")

    # With a validated reference calendar the same omission is detected.
    reference = read_reference_calendar(_reference_csv(raw, tmp_path / "calendar.csv"))
    with pytest.raises(ValueError, match="missing for AAPL"):
        raw_label_maturities(path, horizon=5, reference_calendar=reference)


def test_original_calendar_passes_session_validation():
    maturities = raw_label_maturities(RAW_PATH, horizon=5)
    assert maturities.loc[("AAPL", pd.Timestamp("2023-10-23"))] == pd.Timestamp("2023-10-30")
    assert maturities.loc[("TSLA", pd.Timestamp("2023-10-24"))] == pd.Timestamp("2023-10-31")
    for day in ("2023-10-25", "2023-10-26", "2023-10-27"):
        assert pd.isna(maturities.loc[("AAPL", pd.Timestamp(day))])


def test_exchange_holiday_is_not_a_missing_session(tmp_path):
    """The bundled calendar contains holidays; it must not be rejected."""
    raw = pd.read_csv(RAW_PATH, parse_dates=["date"])
    reference = read_reference_calendar(_reference_csv(raw, tmp_path / "calendar.csv"))
    maturities = raw_label_maturities(RAW_PATH, horizon=5, reference_calendar=reference)
    assert maturities.loc[("AAPL", pd.Timestamp("2023-10-23"))] == pd.Timestamp("2023-10-30")

    observed = set(pd.unique(raw["date"]))
    holidays = [pd.Timestamp("2023-01-16"), pd.Timestamp("2023-07-04"), pd.Timestamp("2023-12-25")]
    absent = [day for day in holidays if day not in observed]
    assert len(absent) >= 2, "expected exchange holidays to be absent from the raw calendar"
    # Holidays are simply not expected sessions, so they are never 'missing'.
    assert not set(absent) & set(pd.DatetimeIndex(reference))


def test_weekend_is_not_treated_as_missing(tmp_path):
    days = business_days("2024-01-01", 10)
    path = write_raw(tmp_path, [("A", d, 100.0 + i) for i, d in enumerate(days)])
    maturities = raw_label_maturities(path, horizon=5)
    assert maturities.loc[("A", pd.Timestamp(days[4]))] == pd.Timestamp(days[9])


def test_reference_calendar_rejects_weekends_and_duplicates(tmp_path):
    weekend = tmp_path / "weekend.csv"
    pd.DataFrame({"date": ["2024-01-06"]}).to_csv(weekend, index=False)  # Saturday
    with pytest.raises(ValueError, match="weekend"):
        read_reference_calendar(weekend)

    duplicates = tmp_path / "dup.csv"
    pd.DataFrame({"date": ["2024-01-02", "2024-01-02"]}).to_csv(duplicates, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        read_reference_calendar(duplicates)

    missing_column = tmp_path / "bad.csv"
    pd.DataFrame({"session": ["2024-01-02"]}).to_csv(missing_column, index=False)
    with pytest.raises(ValueError, match="'date' column"):
        read_reference_calendar(missing_column)


def test_reference_calendar_must_contain_observed_sessions(tmp_path):
    raw = pd.read_csv(RAW_PATH, parse_dates=["date"])
    reference = raw[raw["date"] < pd.Timestamp("2023-10-27")]
    path = tmp_path / "short_calendar.csv"
    _reference_csv(reference, path)

    with pytest.raises(ValueError, match="absent from the reference calendar"):
        raw_label_maturities(RAW_PATH, horizon=5, reference_calendar=read_reference_calendar(path))


def test_missing_future_close_invalidates_windows_without_shifting(tmp_path):
    days = business_days("2024-01-01", 20)
    closes = [100.0 + i for i in range(20)]
    closes[10] = np.nan  # invalidates returns 10 and 11
    path = write_raw(tmp_path, [("A", d, c) for d, c in zip(days, closes)])

    maturities = raw_label_maturities(path, horizon=5)
    # Windows consuming return 10 or 11 are invalidated ...
    for origin in range(5, 11):
        assert pd.isna(maturities.loc[("A", pd.Timestamp(days[origin]))])
    # ... while unaffected windows keep the exact expected maturity date.
    assert maturities.loc[("A", pd.Timestamp(days[0]))] == pd.Timestamp(days[5])
    assert maturities.loc[("A", pd.Timestamp(days[4]))] == pd.Timestamp(days[9])
    assert maturities.loc[("A", pd.Timestamp(days[11]))] == pd.Timestamp(days[16])


def test_invalid_price_does_not_move_maturity(tmp_path):
    days = business_days("2024-01-01", 20)
    closes = [100.0 + i for i in range(20)]
    closes[12] = -5.0
    path = write_raw(tmp_path, [("A", d, c) for d, c in zip(days, closes)])

    maturities = raw_label_maturities(path, horizon=5)
    assert maturities.loc[("A", pd.Timestamp(days[0]))] == pd.Timestamp(days[5])
    assert maturities.loc[("A", pd.Timestamp(days[5]))] == pd.Timestamp(days[10])


def test_train_and_val_keys_are_unchanged_on_original_data():
    legacy = build_datasets(DATA_DIR)
    extended = build_datasets(DATA_DIR, maturity_policy="raw_calendar_v2", test_end="2023-12-31")
    for split in ("train", "val"):
        before = getattr(legacy, split)
        after = getattr(extended, split)
        assert [(s.ticker, s.date) for s in before.samples] == [
            (s.ticker, s.date) for s in after.samples
        ]


def test_predictor_tensors_and_scalers_ignore_future_prices():
    legacy = build_datasets(DATA_DIR)
    extended = build_datasets(DATA_DIR, maturity_policy="raw_calendar_v2", test_end="2023-12-31")

    np.testing.assert_allclose(legacy.scaler.market_mean, extended.scaler.market_mean)
    np.testing.assert_allclose(legacy.scaler.market_scale, extended.scaler.market_scale)

    sample = legacy.train.samples[0]
    key = (sample.ticker, sample.date)
    index = next(
        i for i, ref in enumerate(extended.train.samples) if (ref.ticker, ref.date) == key
    )
    assert torch.allclose(legacy.train[0]["market"], extended.train[index]["market"])


def test_checkpoint_binds_reference_calendar_digest(tmp_path):
    raw = pd.read_csv(RAW_PATH, parse_dates=["date"])
    calendar_path = _reference_csv(raw, tmp_path / "calendar.csv")
    digest = calendar_digest(read_reference_calendar(calendar_path))

    with_reference = build_datasets(
        DATA_DIR, maturity_policy="raw_calendar_v2",
        reference_calendar_path=calendar_path, test_end="2023-12-31",
    )
    assert with_reference.meta["reference_calendar_digest"] == digest
    assert len(with_reference.test) == 1020

    without = build_datasets(DATA_DIR, maturity_policy="raw_calendar_v2")
    assert without.meta["reference_calendar_digest"] is None

    assert resolve_reference_calendar(with_reference.meta, calendar_path) == calendar_path
    with pytest.raises(ValueError, match="pass --reference-calendar"):
        resolve_reference_calendar(with_reference.meta, None)

    other = tmp_path / "other_calendar.csv"
    _reference_csv(raw[raw["date"] < pd.Timestamp("2023-10-31")], other)
    with pytest.raises(ValueError, match="does not match"):
        resolve_reference_calendar(with_reference.meta, str(other))

    with pytest.raises(ValueError, match="was not built with a reference calendar"):
        resolve_reference_calendar(without.meta, calendar_path)
