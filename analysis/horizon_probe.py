"""Does the direction label become predictable at longer horizons?

The project label is *next-day* up/down, which the signal probe shows is
essentially noise (AUC ~0.48-0.53).  This script asks the natural follow-up:
is the same feature set predictive of the 5- or 10-day forward direction?
If yes, the negative one-day result is a statement about the horizon rather
than about the features or the model.

Run: python analysis/horizon_probe.py
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from dataset import MARKET_FEATURES, SENTIMENT_FEATURES, load_panel  # noqa: E402

TRAIN_END = pd.Timestamp("2021-12-31")
VAL_END = pd.Timestamp("2022-12-31")
START = pd.Timestamp("2018-02-01")


def build(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Attach an h-day forward direction label computed inside each ticker."""
    parts = []
    for ticker, group in df.groupby("ticker", sort=True):
        group = group.sort_values("date").reset_index(drop=True)
        future = group["close"].shift(-horizon)
        group["label"] = (future > group["close"]).astype(float)
        group.loc[future.isna(), "label"] = np.nan
        parts.append(group)
    out = pd.concat(parts, ignore_index=True)
    return out.dropna(subset=["label"])


def split_of(dates: pd.Series) -> np.ndarray:
    return np.where(
        dates <= TRAIN_END, "train", np.where(dates <= VAL_END, "val", "test")
    )


def evaluate(frame: pd.DataFrame, features: list[str], horizon: int) -> dict:
    frame = frame.sort_values(["ticker", "date"]).reset_index(drop=True)
    split = split_of(frame["date"])
    X = frame[features].to_numpy(dtype=float)
    y = frame["label"].to_numpy(dtype=int)

    tr, va, te = split == "train", split == "val", split == "test"
    scaler = StandardScaler().fit(X[tr])
    Xtr, Xva, Xte = scaler.transform(X[tr]), scaler.transform(X[va]), scaler.transform(X[te])

    lr = LogisticRegression(max_iter=2000, C=0.1).fit(Xtr, y[tr])
    hgb = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_depth=3, l2_regularization=1.0,
        min_samples_leaf=40, random_state=42,
    ).fit(Xtr, y[tr])

    return {
        "horizon": horizon,
        "train_up": float(y[tr].mean()),
        "val_up": float(y[va].mean()),
        "test_up": float(y[te].mean()),
        "lr_val": roc_auc_score(y[va], lr.predict_proba(Xva)[:, 1]),
        "lr_test": roc_auc_score(y[te], lr.predict_proba(Xte)[:, 1]),
        "hgb_val": roc_auc_score(y[va], hgb.predict_proba(Xva)[:, 1]),
        "hgb_test": roc_auc_score(y[te], hgb.predict_proba(Xte)[:, 1]),
    }


def main() -> None:
    df = load_panel(REPO_ROOT / "data" / "processed").query("date >= @START")
    features = MARKET_FEATURES + SENTIMENT_FEATURES

    rows = [evaluate(build(df, h), features, h) for h in (1, 5, 10, 20)]
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    table.to_csv(REPO_ROOT / "results" / "horizon_probe.csv", index=False)
    print(f"\n[Saved] {REPO_ROOT / 'results' / 'horizon_probe.csv'}")


if __name__ == "__main__":
    main()
