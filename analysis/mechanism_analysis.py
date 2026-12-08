"""Mechanism analysis for the gated fusion and temporal attention.

Two questions the ablation table alone cannot answer:

1. Does the gate actually open towards the sentiment stream when a day is
   news-heavy?  If the mechanism works as designed, per-sample gate mass should
   rise with the number of headlines in the window.
2. Does the multimodal model help specifically on high-news days, even when the
   pooled test metric shows no significant difference?  A pooled average can
   hide a subgroup effect, so we slice by news intensity.

Usage
-----
    python analysis/mechanism_analysis.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def news_bucket(count: np.ndarray) -> pd.Series:
    return pd.cut(
        count,
        bins=[-0.5, 0.5, 2.5, 5.5, np.inf],
        labels=["0", "1-2", "3-5", "6+"],
    )


def load_market() -> pd.DataFrame:
    market = pd.read_csv(REPO_ROOT / "data" / "processed" / "market_features.csv",
                         usecols=["date", "ticker", "news_count"], parse_dates=["date"])
    return market


def subgroup_table(pred_path: Path, news: pd.DataFrame) -> pd.DataFrame:
    preds = pd.read_csv(pred_path, parse_dates=["date"])
    merged = preds.merge(news, on=["date", "ticker"], how="left", validate="one_to_one")
    merged["news_bucket"] = news_bucket(merged["news_count"].to_numpy())

    rows = []
    for bucket, group in merged.groupby("news_bucket", observed=True):
        if len(group) < 20:
            continue
        auc = (
            roc_auc_score(group["trend_true"], group["trend_prob"])
            if group["trend_true"].nunique() > 1
            else float("nan")
        )
        rows.append(
            {
                "bucket": str(bucket),
                "n": len(group),
                "auc": auc,
                "acc": float((group["trend_pred"] == group["trend_true"]).mean()),
                "rmse": rmse(group["vol_true"].to_numpy(), group["vol_pred"].to_numpy()),
                "up_rate": float(group["trend_true"].mean()),
            }
        )
    return pd.DataFrame(rows)


def gate_diagnostics(tag: str) -> Optional[Dict[str, float]]:
    npz_path = RESULTS / f"pred_{tag}_test_attention.npz"
    if not npz_path.exists():
        return None
    blob = np.load(npz_path, allow_pickle=True)
    if "gate" not in blob:
        return None

    gate = blob["gate"]  # [N, T]
    dates = blob["dates"].astype(str)
    tickers = blob["tickers"].astype(str)

    mech = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "ticker": tickers,
            "gate_mean": gate.mean(axis=1),
            "gate_last": gate[:, -1],
            "gate_std": gate.std(axis=1),
        }
    )
    news = load_market()
    mech = mech.merge(news, on=["date", "ticker"], how="left")

    attention = blob["attention"]
    # Normalised entropy: 0 = all weight on one day, 1 = uniform.
    probs = np.clip(attention, 1e-12, 1.0)
    entropy = -(probs * np.log(probs)).sum(axis=1)
    mech["attn_entropy_norm"] = entropy / np.log(attention.shape[1])

    return {
        "n": int(len(mech)),
        "corr_gate_news": float(mech["gate_mean"].corr(mech["news_count"])),
        "corr_gate_news_spearman": float(
            mech["gate_mean"].corr(mech["news_count"], method="spearman")
        ),
        "gate_mean": float(mech["gate_mean"].mean()),
        "gate_std_over_time": float(mech["gate_mean"].std()),
        "gate_mean_news0": float(mech.loc[mech["news_count"] == 0, "gate_mean"].mean()),
        "gate_mean_news_pos": float(mech.loc[mech["news_count"] > 0, "gate_mean"].mean()),
        "attn_entropy_norm": float(mech["attn_entropy_norm"].mean()),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate and attention mechanism analysis")
    parser.add_argument("--model", default="finsense_vol_gated_attn")
    parser.add_argument("--baseline", default="ablation_price_only")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    news = load_market()

    for tag in (args.model, args.baseline, "mlp"):
        path = RESULTS / f"pred_{tag}_test.csv"
        if not path.exists():
            print(f"[skip] {path.name} missing")
            continue
        print(f"\n=== {tag}: metrics by news intensity (test split) ===")
        print(subgroup_table(path, news).to_string(index=False))

    print("\n=== gate diagnostics ===")
    diag = gate_diagnostics(args.model)
    if diag is None:
        print(f"no gate arrays found for '{args.model}'")
    else:
        for key, value in diag.items():
            print(f"  {key:28s} {value:.4f}" if isinstance(value, float) else f"  {key:28s} {value}")


if __name__ == "__main__":
    main()
