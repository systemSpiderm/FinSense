"""
Member 1: Data Acquisition & Financial Feature Engineering
==========================================================
Fetches historical US stock OHLCV data (via AkShare with yfinance fallback)
and aligned financial news headlines (via HuggingFace `oliverwang15/us_stock_news_with_price`),
aligns non-trading-day news to the next trading day without look-ahead bias,
computes classic financial technical indicators and realized volatility features,
and exports clean datasets for downstream modules (Member 2, 3, 4, 5).

Outputs:
  - data/raw/market_ohlcv_raw.csv
  - data/raw/news_raw.csv
  - data/processed/aligned_news.csv      (Interface -> Member 2)
  - data/processed/market_features.csv   (Interface -> Member 3 & 4)
  - data/processed/data_summary.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

# Default target stock universe (5 flagship US tech stocks on NASDAQ)
DEFAULT_TICKERS: List[str] = ["AAPL", "MSFT", "AMZN", "TSLA", "NVDA"]
AKSHARE_US_SYMBOL_MAP: Dict[str, str] = {
    "AAPL": "105.AAPL",
    "MSFT": "105.MSFT",
    "AMZN": "105.AMZN",
    "TSLA": "105.TSLA",
    "NVDA": "105.NVDA",
}

DEFAULT_START_DATE = "2018-01-01"
DEFAULT_END_DATE = "2023-10-31"
HF_NEWS_DATASET = "oliverwang15/us_stock_news_with_price"


def fetch_market_ohlcv_akshare(
    ticker: str, start_date: str, end_date: str
) -> pd.DataFrame:
    """Fetch forward-adjusted daily OHLCV from Eastmoney via AkShare."""
    import akshare as ak

    sym = AKSHARE_US_SYMBOL_MAP.get(ticker, f"105.{ticker}")
    s_str = start_date.replace("-", "")
    e_str = end_date.replace("-", "")
    df = ak.stock_us_hist(
        symbol=sym, period="daily", start_date=s_str, end_date=e_str, adjust="qfq"
    )
    if df is None or df.empty:
        raise ValueError(f"AkShare returned empty DataFrame for {ticker} ({sym})")

    rename_map = {
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
        "换手率": "turnover",
    }
    df = df.rename(columns=rename_map)
    keep_cols = ["date", "open", "high", "low", "close", "volume"]
    if "amount" in df.columns:
        keep_cols.append("amount")
    if "turnover" in df.columns:
        keep_cols.append("turnover")
    df = df[keep_cols].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["ticker"] = ticker
    return df


def fetch_market_ohlcv_yfinance(
    ticker: str, start_date: str, end_date: str
) -> pd.DataFrame:
    """Fallback OHLCV fetcher using yfinance."""
    import yfinance as yf

    df = yf.download(
        ticker, start=start_date, end=end_date, auto_adjust=True, progress=False
    )
    if df is None or df.empty:
        raise ValueError(f"yfinance returned empty DataFrame for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]
    df = df.reset_index().rename(columns={"Date": "date", "index": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["ticker"] = ticker
    return df[["date", "open", "high", "low", "close", "volume", "ticker"]].copy()


def fetch_all_market_data(
    tickers: List[str], start_date: str, end_date: str
) -> pd.DataFrame:
    """Download OHLCV for all target tickers."""
    frames: List[pd.DataFrame] = []
    for ticker in tickers:
        try:
            df = fetch_market_ohlcv_akshare(ticker, start_date, end_date)
            source = "akshare"
        except Exception as ak_err:
            print(f"[WARN] AkShare failed for {ticker} ({ak_err}); trying yfinance...")
            df = fetch_market_ohlcv_yfinance(ticker, start_date, end_date)
            source = "yfinance"
        df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
        print(
            f"[Market] {ticker} ({source}): {len(df)} trading days "
            f"({df['date'].min().date()} -> {df['date'].max().date()})"
        )
        frames.append(df)

    market_df = pd.concat(frames, ignore_index=True)
    market_df = market_df.sort_values(["ticker", "date"]).reset_index(drop=True)
    return market_df


def fetch_financial_news(
    tickers: List[str], start_date: str, end_date: str
) -> pd.DataFrame:
    """Load and filter financial news headlines from HuggingFace."""
    # Default to hf-mirror if HF_ENDPOINT is not already configured
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from datasets import load_dataset

    print(f"[News] Loading HuggingFace dataset: {HF_NEWS_DATASET} ...")
    ds = load_dataset(HF_NEWS_DATASET)
    raw_df = pd.concat(
        [ds["train"].to_pandas(), ds["test"].to_pandas()], ignore_index=True
    )

    news_df = raw_df[["date", "stock", "title"]].rename(
        columns={"date": "news_date", "stock": "ticker"}
    )
    news_df = news_df[news_df["ticker"].isin(tickers)].copy()
    news_df["news_date"] = pd.to_datetime(news_df["news_date"]).dt.normalize()

    # Include a 7-day buffer before start_date so weekend/holiday news aligns cleanly
    start_buf = pd.to_datetime(start_date) - pd.Timedelta(days=7)
    end_dt = pd.to_datetime(end_date)
    news_df = news_df[
        (news_df["news_date"] >= start_buf) & (news_df["news_date"] <= end_dt)
    ].copy()

    # Clean headline text
    news_df["title"] = (
        news_df["title"]
        .astype(str)
        .str.replace(r"[\r\n\t]+", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    news_df = news_df[news_df["title"].str.len() >= 5].copy()
    news_df = news_df.drop_duplicates(subset=["ticker", "news_date", "title"])
    news_df = news_df.sort_values(["ticker", "news_date"]).reset_index(drop=True)

    print(
        f"[News] Filtered {len(news_df)} unique headlines across {news_df['ticker'].nunique()} tickers."
    )
    return news_df


def align_news_to_trading_days(
    news_df: pd.DataFrame, market_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Align each news article's calendar date to the first valid trading day >= news_date.
    Weekend and holiday news automatically maps to the next open trading day (no look-ahead bias).
    """
    aligned_frames: List[pd.DataFrame] = []
    for ticker, n_grp in news_df.groupby("ticker"):
        trading_dates = np.sort(
            market_df.loc[market_df["ticker"] == ticker, "date"].unique()
        )
        if len(trading_dates) == 0:
            continue

        news_dates = n_grp["news_date"].values
        idx = np.searchsorted(trading_dates, news_dates, side="left")
        valid_mask = idx < len(trading_dates)

        grp = n_grp.loc[valid_mask].copy()
        grp["trading_date"] = pd.to_datetime(trading_dates[idx[valid_mask]])
        grp["is_non_trading_day_news"] = (
            grp["trading_date"] != grp["news_date"]
        ).astype(int)
        aligned_frames.append(grp)

    aligned_df = pd.concat(aligned_frames, ignore_index=True)
    aligned_df = aligned_df[
        ["trading_date", "news_date", "ticker", "title", "is_non_trading_day_news"]
    ].sort_values(["ticker", "trading_date", "news_date"]).reset_index(drop=True)

    weekend_pct = aligned_df["is_non_trading_day_news"].mean() * 100
    print(
        f"[Align] Aligned {len(aligned_df)} headlines to trading days "
        f"({weekend_pct:.1f}% originated on weekends/holidays -> shifted to next trading day)."
    )
    return aligned_df


def compute_technical_indicators_and_targets(
    market_df: pd.DataFrame, aligned_news_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Compute classic financial technical indicators, realized volatility estimators,
    daily news counts, and strictly forward-looking targets per ticker.
    """
    news_counts = (
        aligned_news_df.groupby(["ticker", "trading_date"])
        .size()
        .reset_index(name="news_count")
        .rename(columns={"trading_date": "date"})
    )

    feature_frames: List[pd.DataFrame] = []
    for ticker, g in market_df.groupby("ticker"):
        df = g.sort_values("date").reset_index(drop=True).copy()
        close = df["close"].astype(float)
        open_ = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        vol = df["volume"].astype(float)

        # 1. Returns & intraday price structure
        df["return_1d"] = close.pct_change()
        df["log_return_1d"] = np.log(close / close.shift(1))
        df["return_5d"] = close.pct_change(5)
        df["return_10d"] = close.pct_change(10)
        df["high_low_pct"] = (high - low) / close.replace(0, np.nan)
        df["close_open_pct"] = (close - open_) / open_.replace(0, np.nan)

        # 2. Moving Averages (SMA & EMA) and stationary relative ratios
        df["ma_5"] = close.rolling(window=5).mean()
        df["ma_10"] = close.rolling(window=10).mean()
        df["ma_20"] = close.rolling(window=20).mean()
        df["ema_12"] = close.ewm(span=12, adjust=False).mean()
        df["ema_26"] = close.ewm(span=26, adjust=False).mean()

        df["close_to_ma5"] = close / df["ma_5"] - 1.0
        df["close_to_ma10"] = close / df["ma_10"] - 1.0
        df["close_to_ma20"] = close / df["ma_20"] - 1.0

        # 3. MACD (12, 26, 9)
        df["macd"] = df["ema_12"] - df["ema_26"]
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]

        # 4. RSI (14-day)
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        df["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
        df["rsi_14"] = df["rsi_14"].fillna(50.0)

        # 5. Bollinger Bands (20-day, 2 std)
        std_20 = close.rolling(window=20).std()
        df["bb_upper"] = df["ma_20"] + 2.0 * std_20
        df["bb_lower"] = df["ma_20"] - 2.0 * std_20
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["ma_20"].replace(0, np.nan)
        bb_range = (df["bb_upper"] - df["bb_lower"]).replace(0, np.nan)
        df["bb_pos"] = (close - df["bb_lower"]) / bb_range

        # 6. Volume ratio & historical realized volatility (annualized)
        vol_ma5 = vol.rolling(window=5).mean()
        df["volume_ratio_5d"] = vol / vol_ma5.replace(0, np.nan)
        df["realized_vol_5d"] = df["log_return_1d"].rolling(window=5).std() * np.sqrt(252)
        df["realized_vol_10d"] = df["log_return_1d"].rolling(window=10).std() * np.sqrt(252)
        df["realized_vol_20d"] = df["log_return_1d"].rolling(window=20).std() * np.sqrt(252)

        # Parkinson high-low volatility estimator (10-day annualized)
        hl_log_sq = (np.log(high / low.replace(0, np.nan)) ** 2) / (4.0 * np.log(2.0))
        df["parkinson_vol_10d"] = np.sqrt(hl_log_sq.rolling(window=10).mean() * 252)

        # 7. Merge aligned news count
        df = df.merge(news_counts[news_counts["ticker"] == ticker], on=["ticker", "date"], how="left")
        df["news_count"] = df["news_count"].fillna(0).astype(int)

        # 8. Strictly forward-looking targets (computed from t+1..t+5 only)
        df["target_return_1d"] = np.log(close.shift(-1) / close)
        df["target_trend_1d"] = (close.shift(-1) > close).astype(float)
        df.loc[df["target_return_1d"].isna(), "target_trend_1d"] = np.nan

        # Forward 5-day annualized realized volatility: std(r_{t+1} ... r_{t+5}) * sqrt(252)
        fwd_returns = pd.concat(
            [df["log_return_1d"].shift(-k) for k in range(1, 6)], axis=1
        )
        df["target_vol_5d"] = fwd_returns.std(axis=1, ddof=1) * np.sqrt(252)

        # Drop warmup rows (initial rolling NaNs) and trailing rows (missing targets)
        df = df.dropna().reset_index(drop=True)
        df["target_trend_1d"] = df["target_trend_1d"].astype(int)
        feature_frames.append(df)

    full_df = pd.concat(feature_frames, ignore_index=True)
    full_df = full_df.sort_values(["ticker", "date"]).reset_index(drop=True)
    return full_df


def run_pipeline(
    tickers: List[str],
    start_date: str,
    end_date: str,
    project_root: Path,
) -> None:
    raw_dir = project_root / "data" / "raw"
    proc_dir = project_root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    # 1. Market OHLCV
    market_df = fetch_all_market_data(tickers, start_date, end_date)
    market_raw_path = raw_dir / "market_ohlcv_raw.csv"
    market_df.to_csv(market_raw_path, index=False)

    # 2. Financial News & Alignment
    news_df = fetch_financial_news(tickers, start_date, end_date)
    news_raw_path = raw_dir / "news_raw.csv"
    news_df.to_csv(news_raw_path, index=False)

    aligned_news_df = align_news_to_trading_days(news_df, market_df)
    aligned_news_path = proc_dir / "aligned_news.csv"
    aligned_news_df.to_csv(aligned_news_path, index=False)

    # 3. Technical Indicators & Targets
    features_df = compute_technical_indicators_and_targets(market_df, aligned_news_df)
    features_path = proc_dir / "market_features.csv"
    features_df.to_csv(features_path, index=False)

    # 4. Summary Report
    summary = {
        "tickers": tickers,
        "date_range": {
            "start": str(features_df["date"].min().date()),
            "end": str(features_df["date"].max().date()),
        },
        "market_features_rows": int(len(features_df)),
        "market_features_columns": list(features_df.columns),
        "aligned_news_rows": int(len(aligned_news_df)),
        "non_trading_day_news_ratio": round(
            float(aligned_news_df["is_non_trading_day_news"].mean()), 4
        ),
        "per_ticker_stats": {},
    }
    for t, g in features_df.groupby("ticker"):
        summary["per_ticker_stats"][t] = {
            "trading_days": int(len(g)),
            "news_coverage_ratio": round(float((g["news_count"] > 0).mean()), 4),
            "avg_daily_news": round(float(g["news_count"].mean()), 2),
            "up_trend_ratio": round(float(g["target_trend_1d"].mean()), 4),
            "mean_target_vol_5d": round(float(g["target_vol_5d"].mean()), 4),
        }

    summary_path = proc_dir / "data_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Pipeline Completed Successfully ===")
    print(f"Saved: {market_raw_path} ({len(market_df)} rows)")
    print(f"Saved: {news_raw_path} ({len(news_df)} rows)")
    print(f"Saved: {aligned_news_path} ({len(aligned_news_df)} rows)")
    print(f"Saved: {features_path} ({len(features_df)} rows, {features_df.shape[1]} cols)")
    print(f"Saved: {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FinSense-Vol Member 1 Data Acquisition & Feature Engineering Pipeline"
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=DEFAULT_TICKERS,
        help="List of stock tickers (default: AAPL MSFT AMZN TSLA NVDA)",
    )
    parser.add_argument("--start", default=DEFAULT_START_DATE, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=DEFAULT_END_DATE, help="End date YYYY-MM-DD")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    root = Path(__file__).resolve().parent.parent
    run_pipeline(args.tickers, args.start, args.end, root)
