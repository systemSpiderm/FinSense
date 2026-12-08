"""Compare two model runs on the test split with bootstrap confidence intervals.

Motivation
----------
The test split has ~1,000 windows and several architectures land within a few
thousandths of each other on volatility RMSE.  Point estimates alone invite
over-reading of noise, so this script reports paired bootstrap CIs for

* AUC of the next-day direction head (higher is better)
* RMSE and R2 of the 5-day volatility head (lower RMSE is better)

and the paired difference against a reference run.  If the difference CI
straddles zero, the two models are statistically indistinguishable on this
sample and the report should say so.

Usage
-----
    python analysis/compare_models.py --ref mlp
    python analysis/compare_models.py --ref mlp --preds results/pred_mlp_test.csv ...
"""

from __future__ import annotations

import argparse
import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
RNG_SEED = 2024
N_BOOT = 2000


@dataclass
class RunPreds:
    tag: str
    frame: pd.DataFrame

    @property
    def trend_true(self) -> np.ndarray:
        return self.frame["trend_true"].to_numpy(dtype=int)

    @property
    def prob(self) -> np.ndarray:
        return self.frame["trend_prob"].to_numpy(dtype=float)

    @property
    def vol_true(self) -> np.ndarray:
        return self.frame["vol_true"].to_numpy(dtype=float)

    @property
    def vol_pred(self) -> np.ndarray:
        return self.frame["vol_pred"].to_numpy(dtype=float)


def load_runs(pattern: str = "results/pred_*_test.csv") -> Dict[str, RunPreds]:
    runs: Dict[str, RunPreds] = {}
    for path in sorted(glob.glob(str(REPO_ROOT / pattern))):
        name = Path(path).name
        tag = name[len("pred_") : -len("_test.csv")]
        frame = pd.read_csv(path, parse_dates=["date"])
        frame = frame.sort_values(["ticker", "date"]).reset_index(drop=True)
        runs[tag] = RunPreds(tag=tag, frame=frame)
    return runs


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def bootstrap_auc(y_true: np.ndarray, prob: np.ndarray, n_boot: int = N_BOOT) -> Dict[str, float]:
    rng = np.random.default_rng(RNG_SEED)
    n = len(y_true)
    values: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        values.append(roc_auc_score(y_true[idx], prob[idx]))
    point = roc_auc_score(y_true, prob)
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {"auc": float(point), "auc_lo": float(lo), "auc_hi": float(hi)}


def bootstrap_vol(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = N_BOOT) -> Dict[str, float]:
    rng = np.random.default_rng(RNG_SEED)
    n = len(y_true)
    rmses, r2s = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rmses.append(rmse(y_true[idx], y_pred[idx]))
        r2s.append(r2(y_true[idx], y_pred[idx]))
    return {
        "rmse": rmse(y_true, y_pred),
        "rmse_lo": float(np.percentile(rmses, 2.5)),
        "rmse_hi": float(np.percentile(rmses, 97.5)),
        "r2": r2(y_true, y_pred),
        "r2_lo": float(np.percentile(r2s, 2.5)),
        "r2_hi": float(np.percentile(r2s, 97.5)),
    }


def paired_rmse_diff(a: RunPreds, b: RunPreds, n_boot: int = N_BOOT) -> Dict[str, float]:
    """RMSE(a) - RMSE(b); negative means `a` is better (lower error)."""
    if not np.allclose(a.vol_true, b.vol_true):
        raise ValueError(f"{a.tag} and {b.tag} are not aligned on the same windows")
    rng = np.random.default_rng(RNG_SEED)
    n = len(a.vol_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(rmse(a.vol_true[idx], a.vol_pred[idx]) - rmse(a.vol_true[idx], b.vol_pred[idx]))
    point = rmse(a.vol_true, a.vol_pred) - rmse(b.vol_true, b.vol_pred)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "lo": float(lo), "hi": float(hi)}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap comparison of prediction files")
    parser.add_argument("--ref", default=None, help="Reference tag for paired differences")
    parser.add_argument("--pattern", default="results/pred_*_test.csv")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    runs = load_runs(args.pattern)
    if not runs:
        raise SystemExit(
            "No prediction files found. Run src/inference.py for each checkpoint first, e.g.\n"
            "  python src/inference.py --ckpt checkpoints/mlp.pt --split test"
        )

    print(f"{'tag':26s} {'AUC':>6s} {'[95% CI]':>16s} {'RMSE':>7s} {'[95% CI]':>16s} {'R2':>7s}")
    print("-" * 80)
    for tag in sorted(runs):
        run = runs[tag]
        a = bootstrap_auc(run.trend_true, run.prob)
        v = bootstrap_vol(run.vol_true, run.vol_pred)
        print(
            f"{tag:26s} {a['auc']:6.3f} [{a['auc_lo']:6.3f},{a['auc_hi']:6.3f}] "
            f"{v['rmse']:7.4f} [{v['rmse_lo']:7.4f},{v['rmse_hi']:7.4f}] {v['r2']:7.3f}"
        )

    if args.ref:
        if args.ref not in runs:
            raise SystemExit(f"Reference '{args.ref}' not found among {sorted(runs)}")
        print(f"\nPaired volatility RMSE difference vs '{args.ref}' (negative = better):")
        for tag in sorted(runs):
            if tag == args.ref:
                continue
            d = paired_rmse_diff(runs[tag], runs[args.ref])
            verdict = "significant" if (d["lo"] < 0 < d["hi"]) is False else "not significant"
            print(
                f"  {tag:24s} {d['diff']:+.4f}  [{d['lo']:+.4f},{d['hi']:+.4f}]  {verdict}"
            )


if __name__ == "__main__":
    main()
