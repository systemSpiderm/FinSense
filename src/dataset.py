"""Feature definitions, windowing and leakage-free splits for FinSense-Vol.

Member 3 owns this module: it turns the two CSVs delivered by Members 1 and 2
into model-ready tensors.

Design notes
------------
* Windows never cross ticker boundaries: every ticker is an independent series.
* A sample is assigned to train/validation/test by the date on which its label
  is *fully realised* (``t + FORWARD_HORIZON`` trading days).  Since
  ``target_vol_5d`` is built from returns ``t+1 .. t+5``, splitting on ``t``
  alone would let the last five training labels peek into the validation
  period.
* Validation/test forecast dates must also follow the preceding cutoff.
  Boundary samples whose forward labels cross a cutoff are purged.
* Feature scalers and the volatility target are standardised with training
  statistics only; the fitted statistics are stored inside the checkpoint so
  inference reproduces the exact same transform.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# --------------------------------------------------------------------------- #
# Feature contract
# --------------------------------------------------------------------------- #

#: Point-in-time market features.  Raw price levels (open/high/low/close/volume,
#: moving averages, Bollinger bounds) are deliberately excluded: they are
#: non-stationary and differ by orders of magnitude across tickers.  Their
#: stationary ratio counterparts are used instead.
LEGACY_MARKET_FEATURES: List[str] = [
    "return_1d",
    "log_return_1d",
    "return_5d",
    "return_10d",
    "high_low_pct",
    "close_open_pct",
    "close_to_ma5",
    "close_to_ma10",
    "close_to_ma20",
    "macd_pct",
    "macd_signal_pct",
    "macd_hist_pct",
    "rsi_14",
    "bb_width",
    "bb_pos",
    "volume_ratio_5d",
    "realized_vol_5d",
    "realized_vol_10d",
    "realized_vol_20d",
    "parkinson_vol_10d",
    "news_count_log",
    # Cross-sectional market state (identical for every ticker on a date).
    # Without these the model only ever sees one stock's own history, which
    # makes it unable to tell a bull tape from a bear tape -- the main reason a
    # 2018-2021 trained model collapses on the 2022 validation year.
    "market_momentum_20d",
    "market_vol_20d",
]


# Versioned input contracts preserve historical checkpoints while new experiments
# use only next-session eligible news counts and news-free price baselines.
FEATURE_POLICIES = ("eligible_news_v2", "legacy_v1")
MARKET_FEATURES = [
    "eligible_news_count_log" if name == "news_count_log" else name
    for name in LEGACY_MARKET_FEATURES
]
STRICT_MARKET_FEATURES = [name for name in MARKET_FEATURES if name != "eligible_news_count_log"]


def market_feature_columns(feature_policy: str, use_sentiment: bool) -> List[str]:
    if feature_policy not in FEATURE_POLICIES:
        raise ValueError(f"Unknown feature policy: {feature_policy}")
    if feature_policy == "legacy_v1":
        return list(LEGACY_MARKET_FEATURES)
    return list(MARKET_FEATURES if use_sentiment else STRICT_MARKET_FEATURES)


#: Sentiment channels produced by Member 2 plus two derived asymmetries.
#: ``polarity`` and ``decay_net`` are the features the gated fusion relies on
#: to separate good news from bad news instead of collapsing them to one score.
SENTIMENT_FEATURES: List[str] = [
    "sentiment_pos_mean",
    "sentiment_neg_mean",
    "sentiment_neu_mean",
    "sentiment_polarity",
    "sentiment_pos_decay",
    "sentiment_neg_decay",
    "sentiment_decay_net",
]

TARGET_TREND = "target_trend_1d"
TARGET_VOL = "target_vol_5d"
NEXT_RETURN = "target_return_1d"

#: ``target_vol_5d`` is computed from the next five sessions, so a label is only
#: fully known five sessions later.
FORWARD_HORIZON = 5

#: How the five-session label maturity is determined.
#:
#: ``processed_v1``    historical behaviour: maturity is read from row positions
#:                     inside the processed panel, which truncates the last five
#:                     sessions of the raw calendar.
#: ``raw_calendar_v2`` maturity is read from the raw trading calendar, so
#:                     origins whose labels complete after the processed panel
#:                     ends are still evaluated.  Opt-in only: it changes the
#:                     evaluated sample keys and must not alter archived runs.
MATURITY_POLICIES: Tuple[str, str] = ("processed_v1", "raw_calendar_v2")

#: SHA-256 of the bundled raw OHLCV file with LF line endings, i.e. the exact
#: content committed by Member 1.  Trust is bound to the file *content*, not to
#: its path or name, so a modified copy cannot inherit it.  If the bundled
#: dataset is ever legitimately regenerated, this constant must be updated in
#: the same commit so the change is explicit and reviewable.
BUNDLED_RAW_CALENDAR_SHA256 = (
    "68542c6b899deb4937775bdc76b342fe2155502b87b801fa344a153198df43a1"
)

SPLIT_NAMES: Tuple[str, str, str] = ("train", "val", "test")


def normalized_file_digest(path: str | Path) -> str:
    """SHA-256 of a text file with CRLF normalised, so checkouts agree."""
    import hashlib

    payload = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(payload).hexdigest()


def is_bundled_raw_calendar(path: str | Path) -> bool:
    """True when the file is the verified bundled dataset, by content."""
    return normalized_file_digest(path) == BUNDLED_RAW_CALENDAR_SHA256


def add_derived_features(
    df: pd.DataFrame, use_sentiment: bool = True, feature_policy: str = "eligible_news_v2"
) -> pd.DataFrame:
    """Add stationary rescaling of MACD and the derived sentiment asymmetries."""
    df = df.copy()
    close = df["close"].astype(float)

    # MACD lives in dollar units; divide by price so the series is comparable
    # across a $30 stock and a $400 stock.
    df["macd_pct"] = df["macd"] / close
    df["macd_signal_pct"] = df["macd_signal"] / close
    df["macd_hist_pct"] = df["macd_hist"] / close

    # News counts are count data with a long right tail: log1p keeps the
    # "quiet day vs busy day" distinction without letting one news storm
    # dominate the scaled input.
    if feature_policy == "legacy_v1":
        df["news_count_log"] = np.log1p(df["news_count"].astype(float))
    elif use_sentiment:
        counts = df["sentiment_news_count"].to_numpy(dtype=float)
        if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
            raise ValueError("Eligible news counts must be finite nonnegative integers")
        df["eligible_news_count_log"] = np.log1p(counts)

    if use_sentiment:
        df["sentiment_polarity"] = df["sentiment_pos_mean"] - df["sentiment_neg_mean"]
        df["sentiment_decay_net"] = (
            df["sentiment_pos_decay"] - df["sentiment_neg_decay"]
        )
    return df


def add_market_context(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Attach cross-sectional market state (same value for all tickers per date).

    Both columns use information available at ``t`` only: the equal-weight mean
    of the five tickers' daily returns, plus its rolling mean and standard
    deviation.  They let the network distinguish a rising tape from a falling
    one instead of extrapolating the training-period drift.  The first
    ``window - 1`` sessions have no history and are set to the neutral value 0
    (i.e. "average market") *before* standardisation.
    """
    market = (
        df.groupby("date", as_index=False)["return_1d"]
        .mean()
        .rename(columns={"return_1d": "market_return_1d"})
        .sort_values("date")
        .reset_index(drop=True)
    )
    market["market_momentum_20d"] = market["market_return_1d"].rolling(window).mean()
    market["market_vol_20d"] = market["market_return_1d"].rolling(window).std()

    columns = ["date", "market_momentum_20d", "market_vol_20d"]
    merged = df.merge(market[columns], on="date", how="left", validate="m:1")
    merged[["market_momentum_20d", "market_vol_20d"]] = merged[
        ["market_momentum_20d", "market_vol_20d"]
    ].fillna(0.0)
    return merged


def load_panel(
    csv_dir: str | Path,
    use_sentiment: bool = True,
    use_decay: bool = True,
    feature_policy: str = "eligible_news_v2",
) -> pd.DataFrame:
    """Load, merge and validate the Member 1 + Member 2 panels."""
    columns = market_feature_columns(feature_policy, use_sentiment)
    csv_dir = Path(csv_dir)
    market_path = csv_dir / "market_features.csv"
    if not market_path.exists():
        raise FileNotFoundError(
            f"{market_path} not found. Run `python src/data_pipeline.py` first."
        )
    market = pd.read_csv(market_path, parse_dates=["date"])

    if use_sentiment:
        sent_path = csv_dir / "sentiment_features.csv"
        if not sent_path.exists():
            raise FileNotFoundError(
                f"{sent_path} not found. Member 2 must deliver sentiment_features.csv "
                "before the multimodal models can be trained."
            )
        sentiment = pd.read_csv(sent_path, parse_dates=["date"])
        df = market.merge(sentiment, on=["date", "ticker"], how="left", validate="one_to_one")
        missing = df[SENTIMENT_FEATURES[:3]].isna().any(axis=1).sum()
        if missing:
            raise ValueError(
                f"{missing} rows have no sentiment features after the merge; "
                "the two manifests are not aligned on (date, ticker)."
            )
    else:
        df = market

    df = add_derived_features(df, use_sentiment=use_sentiment, feature_policy=feature_policy)
    if use_sentiment and not use_decay:
        df[SENTIMENT_FEATURES[4:]] = 0.0
    df = add_market_context(df)
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    needed = columns + [TARGET_TREND, TARGET_VOL, NEXT_RETURN]
    if use_sentiment:
        needed += SENTIMENT_FEATURES
    absent = [c for c in needed if c not in df.columns]
    if absent:
        raise KeyError(f"Missing expected columns: {absent}")
    if df[needed].isna().any().any():
        bad = df[needed].isna().sum()
        raise ValueError(f"NaN in required columns:\n{bad[bad > 0]}")
    return df


# --------------------------------------------------------------------------- #
# Sample index
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SampleRef:
    """One labelled window: row positions are global into the panel frame.

    ``date`` is the last input session, while ``realised`` is the session on
    which the label is fully known (``date + FORWARD_HORIZON`` trading days).
    Splits are assigned from ``realised``; keeping both around makes the
    leakage guard auditable in tests and in Member 4's write-up.
    """

    ticker: str
    start: int
    end: int
    date: pd.Timestamp
    realised: pd.Timestamp
    split: str


def _assign_split(realised: pd.Timestamp, train_end: pd.Timestamp, val_end: pd.Timestamp) -> str:
    if realised <= train_end:
        return "train"
    if realised <= val_end:
        return "val"
    return "test"


def read_reference_calendar(path: str | Path) -> pd.DatetimeIndex:
    """Read and validate an explicitly supplied expected trading calendar.

    The file must contain a ``date`` column of unique ISO dates.  Weekends are
    rejected because no US equity session falls on one; holidays simply do not
    appear, which is what distinguishes them from a missing session.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Reference calendar not found at {path}")

    frame = pd.read_csv(path)
    if "date" not in frame.columns:
        raise ValueError("Reference calendar must contain a 'date' column")

    dates = pd.to_datetime(frame["date"], errors="raise")
    if dates.isna().any():
        raise ValueError("Reference calendar contains missing dates")
    if dates.duplicated().any():
        raise ValueError("Reference calendar contains duplicate dates")

    calendar = pd.DatetimeIndex(dates.dt.normalize().unique()).sort_values()
    if len(calendar) == 0:
        raise ValueError("Reference calendar is empty")
    if (calendar.dayofweek >= 5).any():
        bad = calendar[calendar.dayofweek >= 5][:3]
        raise ValueError(f"Reference calendar contains weekend sessions: {list(bad)}")
    return calendar


def expected_trading_sessions(
    raw: pd.DataFrame,
    reference_calendar: Optional[pd.DatetimeIndex] = None,
) -> pd.DatetimeIndex:
    """Return the expected session sequence used to measure maturity.

    The caller decides whether the sequence is trustworthy.  ``raw_label_maturities``
    only falls back to the union of observed ticker dates when the file is the
    content-verified bundled dataset; replacement data must supply an
    independently established reference calendar.
    """
    observed = pd.DatetimeIndex(pd.to_datetime(raw["date"]).unique()).sort_values()
    if reference_calendar is None:
        return observed

    extra = observed.difference(reference_calendar)
    if len(extra):
        raise ValueError(
            f"{len(extra)} raw sessions are absent from the reference calendar; "
            f"first: {extra[0].date()}"
        )
    return reference_calendar


def calendar_digest(calendar: pd.DatetimeIndex) -> str:
    """Stable digest of a session sequence, used to bind a checkpoint to it."""
    import hashlib

    payload = "\n".join(date.strftime("%Y-%m-%d") for date in calendar)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def raw_label_maturities(
    path: str | Path,
    horizon: int = FORWARD_HORIZON,
    reference_calendar: Optional[pd.DatetimeIndex] = None,
) -> pd.Series:
    """Return the session on which each raw-calendar label becomes complete.

    Member 1 defines ``target_vol_5d`` as the standard deviation of the log
    returns ``t+1 .. t+5`` (annualised).  A label is therefore complete only if
    all five forward returns exist and are finite.  Working on the raw calendar
    lets those five forward sessions cross the end of the processed panel, which
    is exactly where the historical position-based calculation loses valid
    observations.

    Maturity is measured on the **expected** session sequence, never by counting
    rows: a missing session must invalidate or reject the affected window rather
    than silently move the maturity date one session later.  Each ticker is
    checked against the expected calendar inside its own coverage, so a valid
    history that simply ends earlier is not treated as a gap.

    Trust boundary: the bundled dataset is recognised by a content digest, so
    its own session union is acceptable evidence.  Any other file is replacement
    data and must be accompanied by an independently established reference
    calendar covering every observed session; a replacement file's own dates are
    never accepted as proof of completeness.

    The result is indexed by ``(ticker, date)`` and holds ``NaT`` where the
    forward window is incomplete.  Future prices are used **only** to decide
    completeness; they never enter predictor tensors or scalers.
    """
    if horizon < 1:
        raise ValueError("Target horizon must be positive")

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw trading calendar not found at {path}; it is required by the "
            "raw_calendar_v2 maturity policy"
        )

    raw = pd.read_csv(path, usecols=["ticker", "date", "close"])
    raw["date"] = pd.to_datetime(raw["date"], errors="raise")

    keys = ["ticker", "date"]
    if raw[keys].isna().any().any():
        raise ValueError("Raw trading calendar contains missing keys")
    if raw.duplicated(keys).any():
        raise ValueError("Raw trading calendar contains duplicate (ticker, date) keys")

    # Trust boundary: the bundled dataset is verified by content, so its own
    # session union is acceptable evidence.  Anything else is replacement data,
    # and the union of its dates can never prove that a session is not missing.
    if reference_calendar is None and not is_bundled_raw_calendar(path):
        raise ValueError(
            "Replacement OHLCV data require a trusted reference calendar. Pass a "
            "validated CSV with a 'date' column: the union of the replacement "
            "file's own dates cannot prove calendar completeness."
        )

    raw = raw.sort_values(keys).reset_index(drop=True)

    calendar = expected_trading_sessions(raw, reference_calendar)

    tickers: List[str] = []
    dates_out: List[pd.Timestamp] = []
    maturity_out: List[pd.Timestamp] = []

    for ticker, group in raw.groupby("ticker", sort=True):
        group = group.sort_values("date")
        observed = pd.DatetimeIndex(group["date"])
        first, last = observed[0], observed[-1]

        # Coverage boundaries are legitimate; a gap inside them is not.
        required = calendar[(calendar >= first) & (calendar <= last)]
        if len(required) == 0:
            raise ValueError(f"No expected trading sessions found for {ticker}")

        missing = required.difference(observed)
        if len(missing):
            preview = ", ".join(date.strftime("%Y-%m-%d") for date in missing[:5])
            raise ValueError(
                f"{len(missing)} trading session(s) are missing for {ticker} "
                f"between {first.date()} and {last.date()}: {preview}"
            )

        close = pd.Series(
            pd.to_numeric(group["close"], errors="coerce").to_numpy(dtype=float),
            index=observed,
        ).reindex(required)
        close = close.where(np.isfinite(close) & close.gt(0))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            log_return = np.log(close / close.shift(1))

        valid = np.isfinite(log_return.to_numpy(dtype=float))
        n = len(required)

        window_ok = np.ones(n, dtype=bool)
        for offset in range(1, horizon + 1):
            shifted = np.zeros(n, dtype=bool)
            if offset < n:
                shifted[: n - offset] = valid[offset:]
            window_ok &= shifted

        # Maturity is the expected session `horizon` steps ahead -- never a row
        # count -- so an invalid price or a short window cannot shift the date.
        maturity = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        if horizon < n:
            maturity[: n - horizon] = required[horizon:].to_numpy()
        maturity[~window_ok] = np.datetime64("NaT", "ns")

        tickers.extend([str(ticker)] * n)
        dates_out.extend(required.to_list())
        maturity_out.extend(pd.to_datetime(maturity).to_list())

    return pd.Series(
        pd.to_datetime(maturity_out),
        index=pd.MultiIndex.from_arrays([tickers, dates_out], names=keys),
        name="label_maturity",
    )


def build_sample_index(
    df: pd.DataFrame,
    seq_len: int = 20,
    train_end: str = "2021-12-31",
    val_end: str = "2022-12-31",
    horizon: int = FORWARD_HORIZON,
    purge_boundaries: bool = True,
    test_end: Optional[str] = None,
    maturity_policy: str = "processed_v1",
    label_maturities: Optional[pd.Series] = None,
) -> List[SampleRef]:
    """Enumerate windows and purge samples spanning split boundaries.

    ``purge_boundaries=False`` reproduces historical checkpoints. New training
    requires the forecast date to follow the previous split cutoff as well as
    the complete label to fall within the current split.

    ``maturity_policy`` selects how the label maturity date is determined.
    ``processed_v1`` keeps the historical position-based behaviour;
    ``raw_calendar_v2`` requires ``label_maturities`` from
    :func:`raw_label_maturities` and skips origins whose label is incomplete.
    """
    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    if maturity_policy not in MATURITY_POLICIES:
        raise ValueError(f"Unknown maturity policy: {maturity_policy}")
    if maturity_policy == "raw_calendar_v2" and label_maturities is None:
        raise ValueError(
            "raw_calendar_v2 requires label maturities from raw_label_maturities()"
        )

    maturity_lookup: Optional[Dict[Tuple[str, pd.Timestamp], pd.Timestamp]] = None
    if label_maturities is not None:
        maturity_lookup = {
            (str(ticker), pd.Timestamp(date)): value
            for (ticker, date), value in label_maturities.items()
        }

    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    test_end_ts = pd.Timestamp(test_end) if test_end else None
    if test_end_ts is not None and test_end_ts <= val_end_ts:
        raise ValueError("test_end must be later than val_end")
    if train_end_ts >= val_end_ts:
        raise ValueError("train_end must be earlier than val_end")

    samples: List[SampleRef] = []
    for ticker, group in df.groupby("ticker", sort=True):
        positions = group.index.to_numpy()
        dates = group["date"].to_numpy()
        n = len(positions)
        for i in range(seq_len - 1, n):
            origin = pd.Timestamp(dates[i])
            if maturity_policy == "processed_v1":
                realised_pos = i + horizon
                if realised_pos >= n:
                    break  # label horizon runs past the end of the series
                realised = pd.Timestamp(dates[realised_pos])
            else:
                assert maturity_lookup is not None
                key = (str(ticker), origin)
                if key not in maturity_lookup:
                    raise KeyError(
                        f"Processed forecast key {key} is missing from the raw "
                        "trading calendar"
                    )
                realised = maturity_lookup[key]
                if pd.isna(realised):
                    continue  # incomplete five-session label
                realised = pd.Timestamp(realised)
            if test_end_ts is not None and realised > test_end_ts:
                continue
            split = _assign_split(realised, train_end_ts, val_end_ts)
            # A forecast must occur after all labels used to fit/select its model.
            if purge_boundaries and (
                (split == "val" and origin <= train_end_ts)
                or (split == "test" and origin <= val_end_ts)
            ):
                continue
            samples.append(
                SampleRef(
                    ticker=str(ticker),
                    start=int(positions[i - seq_len + 1]),
                    end=int(positions[i]),
                    date=origin,
                    realised=realised,
                    split=split,
                )
            )
    if not samples:
        raise ValueError("No windows could be built; check seq_len against series length")
    return samples


# --------------------------------------------------------------------------- #
# Scaling
# --------------------------------------------------------------------------- #


@dataclass
class FeatureScaler:
    """Standardisation statistics fitted on training rows only."""

    market_mean: np.ndarray
    market_scale: np.ndarray
    sentiment_mean: Optional[np.ndarray]
    sentiment_scale: Optional[np.ndarray]
    target_mean: float
    target_scale: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "market_mean": self.market_mean.tolist(),
            "market_scale": self.market_scale.tolist(),
            "sentiment_mean": None if self.sentiment_mean is None else self.sentiment_mean.tolist(),
            "sentiment_scale": None if self.sentiment_scale is None else self.sentiment_scale.tolist(),
            "target_mean": float(self.target_mean),
            "target_scale": float(self.target_scale),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "FeatureScaler":
        sent_mean = payload.get("sentiment_mean")
        sent_scale = payload.get("sentiment_scale")
        return cls(
            market_mean=np.asarray(payload["market_mean"], dtype=np.float32),
            market_scale=np.asarray(payload["market_scale"], dtype=np.float32),
            sentiment_mean=None if sent_mean is None else np.asarray(sent_mean, dtype=np.float32),
            sentiment_scale=None if sent_scale is None else np.asarray(sent_scale, dtype=np.float32),
            target_mean=float(payload["target_mean"]),
            target_scale=float(payload["target_scale"]),
        )

    @staticmethod
    def _fit_block(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean = values.mean(axis=0)
        scale = values.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        return mean.astype(np.float32), scale.astype(np.float32)

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        train_end: str,
        use_sentiment: bool = True,
        market_features: Optional[Sequence[str]] = None,
    ) -> "FeatureScaler":
        train_rows = df[df["date"] <= pd.Timestamp(train_end)]
        if train_rows.empty:
            raise ValueError("Training slice is empty; check train_end")

        columns = market_feature_columns("eligible_news_v2", use_sentiment) if market_features is None else list(market_features)
        market_mean, market_scale = cls._fit_block(
            train_rows[columns].to_numpy(dtype=np.float64)
        )
        if use_sentiment:
            sentiment_mean, sentiment_scale = cls._fit_block(
                train_rows[SENTIMENT_FEATURES].to_numpy(dtype=np.float64)
            )
        else:
            sentiment_mean, sentiment_scale = None, None

        # Training *samples* (not rows) define the target statistics, because
        # the last few rows of a series may never appear as a window end.
        return cls(
            market_mean=market_mean,
            market_scale=market_scale,
            sentiment_mean=sentiment_mean,
            sentiment_scale=sentiment_scale,
            target_mean=0.0,
            target_scale=1.0,
        )

    def transform_market(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.market_mean) / self.market_scale).astype(np.float32)

    def transform_sentiment(self, values: np.ndarray) -> np.ndarray:
        if self.sentiment_mean is None or self.sentiment_scale is None:
            return np.zeros((len(values), 0), dtype=np.float32)
        return ((values - self.sentiment_mean) / self.sentiment_scale).astype(np.float32)

    def transform_target(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.target_mean) / self.target_scale).astype(np.float32)

    def inverse_target(self, values: np.ndarray) -> np.ndarray:
        return values * self.target_scale + self.target_mean


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


class WindowDataset(Dataset):
    """Sliding windows of market + sentiment features with two targets."""

    def __init__(
        self,
        df: pd.DataFrame,
        samples: Sequence[SampleRef],
        scaler: FeatureScaler,
        use_sentiment: bool = True,
        market_features: Optional[Sequence[str]] = None,
    ) -> None:
        self.samples = list(samples)
        self.use_sentiment = use_sentiment

        columns = market_feature_columns("eligible_news_v2", use_sentiment) if market_features is None else list(market_features)
        market = scaler.transform_market(df[columns].to_numpy(dtype=np.float64))
        self._market = torch.from_numpy(market)
        if use_sentiment:
            sent = scaler.transform_sentiment(
                df[SENTIMENT_FEATURES].to_numpy(dtype=np.float64)
            )
        else:
            sent = np.zeros((len(df), 0), dtype=np.float32)
        self._sentiment = torch.from_numpy(sent)

        self._trend = torch.from_numpy(
            df[TARGET_TREND].to_numpy(dtype=np.float32).reshape(-1, 1)
        )
        self._vol = torch.from_numpy(
            scaler.transform_target(df[TARGET_VOL].to_numpy(dtype=np.float64)).reshape(-1, 1)
        )
        self._next_return = torch.from_numpy(
            df[NEXT_RETURN].to_numpy(dtype=np.float32).reshape(-1, 1)
        )
        # Raw vol kept for reporting in original units without a round trip.
        self.raw_vol = df[TARGET_VOL].to_numpy(dtype=np.float32)
        self.raw_trend = df[TARGET_TREND].to_numpy(dtype=np.int64)
        self.next_return = df[NEXT_RETURN].to_numpy(dtype=np.float32)
        self.dates = df["date"].dt.strftime("%Y-%m-%d").to_numpy()
        self.tickers = df["ticker"].to_numpy()

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def realised(self) -> np.ndarray:
        """ISO date on which each sample's label becomes fully known."""
        return np.array([s.realised.strftime("%Y-%m-%d") for s in self.samples])

    @property
    def sample_dates(self) -> np.ndarray:
        """ISO date of each sample's last input session."""
        return np.array([s.date.strftime("%Y-%m-%d") for s in self.samples])

    def __getitem__(self, idx: int) -> Dict[str, object]:
        ref = self.samples[idx]
        sl = slice(ref.start, ref.end + 1)
        return {
            "market": self._market[sl],
            "sentiment": self._sentiment[sl],
            "trend": self._trend[ref.end],
            "vol": self._vol[ref.end],
            "next_return": self._next_return[ref.end],
            "date": str(self.dates[ref.end]),
            "ticker": str(self.tickers[ref.end]),
            "position": ref.end,
        }

    def split_mask(self, split: str) -> np.ndarray:
        return np.array([s.split == split for s in self.samples], dtype=bool)

    def subset(self, split: str) -> "WindowDataset":
        chosen = [s for s in self.samples if s.split == split]
        if not chosen:
            raise ValueError(f"Split '{split}' contains no samples")
        clone = object.__new__(WindowDataset)
        clone.samples = chosen
        clone.use_sentiment = self.use_sentiment
        clone._market = self._market
        clone._sentiment = self._sentiment
        clone._trend = self._trend
        clone._vol = self._vol
        clone._next_return = self._next_return
        clone.raw_vol = self.raw_vol
        clone.raw_trend = self.raw_trend
        clone.next_return = self.next_return
        clone.dates = self.dates
        clone.tickers = self.tickers
        return clone


@dataclass
class DatasetBundle:
    train: WindowDataset
    val: WindowDataset
    test: WindowDataset
    scaler: FeatureScaler
    use_sentiment: bool
    seq_len: int
    meta: Dict[str, object] = field(default_factory=dict)


def build_datasets(
    csv_dir: str | Path,
    seq_len: int = 20,
    train_end: str = "2021-12-31",
    val_end: str = "2022-12-31",
    use_sentiment: bool = True,
    scaler: Optional[FeatureScaler] = None,
    use_decay: bool = True,
    purge_boundaries: bool = True,
    test_end: Optional[str] = None,
    feature_policy: str = "eligible_news_v2",
    maturity_policy: str = "processed_v1",
    raw_calendar_path: Optional[str | Path] = None,
    reference_calendar_path: Optional[str | Path] = None,
) -> DatasetBundle:
    """Load the panel, build windows and fit scalers on the training slice only.

    ``scaler`` lets inference reuse the statistics stored in a checkpoint
    instead of refitting on whatever data happens to be on disk.

    ``maturity_policy`` defaults to the historical ``processed_v1`` behaviour so
    archived runs replay exactly; ``raw_calendar_v2`` is opt-in and changes the
    evaluated sample keys.
    """
    if maturity_policy not in MATURITY_POLICIES:
        raise ValueError(f"Unknown maturity policy: {maturity_policy}")

    columns = market_feature_columns(feature_policy, use_sentiment)
    df = load_panel(csv_dir, use_sentiment=use_sentiment, use_decay=use_decay, feature_policy=feature_policy)

    label_maturities: Optional[pd.Series] = None
    reference_digest: Optional[str] = None
    raw_identity: Optional[str] = None
    if maturity_policy == "raw_calendar_v2":
        raw_path = (
            Path(raw_calendar_path)
            if raw_calendar_path
            else Path(csv_dir).parent / "raw" / "market_ohlcv_raw.csv"
        )
        raw_identity = (
            "bundled" if is_bundled_raw_calendar(raw_path) else "replacement"
        )
        reference = (
            read_reference_calendar(reference_calendar_path)
            if reference_calendar_path
            else None
        )
        label_maturities = raw_label_maturities(
            raw_path, horizon=FORWARD_HORIZON, reference_calendar=reference
        )
        if reference is not None:
            reference_digest = calendar_digest(reference)

        processed_keys = pd.MultiIndex.from_arrays(
            [df["ticker"].astype(str), df["date"]], names=["ticker", "date"]
        )
        missing = processed_keys.difference(label_maturities.index)
        if len(missing):
            raise ValueError(
                f"{len(missing)} processed forecast keys are absent from the raw "
                f"trading calendar; first missing: {tuple(missing[0])}"
            )

    samples = build_sample_index(
        df, seq_len=seq_len, train_end=train_end, val_end=val_end,
        purge_boundaries=purge_boundaries, test_end=test_end,
        maturity_policy=maturity_policy, label_maturities=label_maturities,
    )
    if scaler is None:
        scaler = FeatureScaler.fit(df, train_end=train_end, use_sentiment=use_sentiment, market_features=columns)

        # Target statistics come from training *samples* and must be fitted
        # before the datasets transform the target column.
        train_rows = [s.end for s in samples if s.split == "train"]
        if not train_rows:
            raise ValueError("No training samples; check splits and horizon")
        train_targets = df.loc[train_rows, TARGET_VOL].to_numpy(dtype=np.float64)
        scaler.target_mean = float(train_targets.mean())
        scaler.target_scale = float(train_targets.std()) or 1.0

    if len(scaler.market_mean) != len(columns):
        raise ValueError("Scaler dimension does not match the checkpoint feature contract")
    full = WindowDataset(df, samples, scaler, use_sentiment=use_sentiment, market_features=columns)
    counts = {name: sum(1 for s in samples if s.split == name) for name in SPLIT_NAMES}
    if counts["train"] == 0 or counts["val"] == 0 or counts["test"] == 0:
        raise ValueError(f"Empty split detected: {counts}")

    meta = {
        "seq_len": seq_len,
        "train_end": train_end,
        "val_end": val_end,
        "use_sentiment": use_sentiment,
        "market_features": columns,
        "feature_policy": feature_policy,
        "maturity_policy": maturity_policy,
        "reference_calendar_digest": reference_digest,
        "raw_calendar_identity": raw_identity,
        "news_count_source": ("news_count" if feature_policy == "legacy_v1" else "sentiment_news_count" if use_sentiment else None),
        "sentiment_features": SENTIMENT_FEATURES if use_sentiment else [],
        "forward_horizon": FORWARD_HORIZON,
        "use_decay": use_decay,
        "purge_boundaries": purge_boundaries,
        "test_end": test_end,
        "counts": counts,
        "date_range": {
            "start": str(df["date"].min().date()),
            "end": str(df["date"].max().date()),
        },
    }
    return DatasetBundle(
        train=full.subset("train"),
        val=full.subset("val"),
        test=full.subset("test"),
        scaler=scaler,
        use_sentiment=use_sentiment,
        seq_len=seq_len,
        meta=meta,
    )
