"""Reproduce the Member 3 experiment matrix and write a comparison table.

Runs the four architectures described in the README's ablation design plus the
three internal ablations of FinSense-Vol, then collates every
``results/<tag>_metrics.json`` into ``results/model_comparison.csv``.

Usage
-----
    python src/run_experiments.py                 # all configs
    python src/run_experiments.py --only mlp finsense_vol_gated_attn
    python src/run_experiments.py --epochs 60 --dry-run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
PYTHON = sys.executable

#: Shared hyper-parameters so the comparison is apples-to-apples.
COMMON: List[str] = [
    "--hidden", "64",
    "--dropout", "0.2",
    "--lr", "5e-4",
    "--weight-decay", "1e-4",
    "--lambda-vol", "5.0",
    "--select-metric", "loss",
    "--patience", "12",
    "--seed", "42",
]

CONFIGS: List[Dict[str, object]] = [
    {
        "tag": "mlp",
        "model": "mlp",
        "extra": [],
        "note": "Baseline 1: MLP on flattened market features",
    },
    {
        "tag": "lstm",
        "model": "lstm",
        "extra": [],
        "note": "Baseline 2: LSTM, price only",
    },
    {
        "tag": "bilstm_concat",
        "model": "bilstm_concat",
        "extra": [],
        "note": "Baseline 3: BiLSTM with naive sentiment concatenation",
    },
    {
        "tag": "finsense_vol_gated_attn",
        "model": "finsense_vol",
        "extra": [],
        "note": "Full model: gated fusion + temporal attention",
    },
    {
        "tag": "ablation_gated_noattn",
        "model": "finsense_vol",
        "extra": ["--attention", "false"],
        "note": "Ablation: gated fusion, mean pooling instead of attention",
    },
    {
        "tag": "ablation_concat_attn",
        "model": "finsense_vol",
        "extra": ["--fusion", "concat"],
        "note": "Ablation: concat fusion (no gate), attention on",
    },
    {
        "tag": "ablation_price_only",
        "model": "finsense_vol",
        "extra": ["--use-sentiment", "false", "--fusion", "market_only"],
        "note": "Ablation: no sentiment branch at all",
    },
]


def run_config(cfg: Dict[str, object], epochs: int, dry_run: bool) -> int:
    tag = str(cfg["tag"])
    cmd = [
        PYTHON, str(REPO_ROOT / "src" / "train.py"),
        "--model", str(cfg["model"]),
        "--tag", tag,
        "--epochs", str(epochs),
        *COMMON,
        *[str(x) for x in cfg["extra"]],
    ]
    print(f"\n=== {tag}: {cfg['note']} ===")
    print(" ".join(cmd))
    if dry_run:
        return 0
    log_path = RESULTS / f"train_{tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as sink:
        sink.write(f"\n=== {tag} ===\n")
        sink.flush()
        return subprocess.call(cmd, cwd=REPO_ROOT, stdout=sink, stderr=subprocess.STDOUT)


def collect() -> None:
    """Collate every metrics JSON into one CSV sorted by test volatility RMSE."""
    import csv

    rows = []
    for path in sorted(RESULTS.glob("*_metrics.json")):
        tag = path.name[: -len("_metrics.json")]
        if tag.startswith(("smoke", "sweep", "lam")):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        val, test = payload["val"], payload["test"]
        rows.append(
            {
                "tag": tag,
                "model": payload["model"],
                "fusion": payload["fusion"],
                "attention": payload["attention"],
                "sentiment": payload["use_sentiment"],
                "best_epoch": payload["best_epoch"],
                "val_auc": round(val["roc_auc"], 4),
                "val_rmse": round(val["rmse"], 4),
                "val_r2": round(val["r2"], 4),
                "test_acc": round(test["accuracy"], 4),
                "test_f1": round(test["f1"], 4),
                "test_auc": round(test["roc_auc"], 4),
                "test_rmse": round(test["rmse"], 4),
                "test_mae": round(test["mae"], 4),
                "test_r2": round(test["r2"], 4),
            }
        )

    if not rows:
        print("No metrics found; nothing to collect.")
        return

    rows.sort(key=lambda r: r["test_rmse"])
    out = RESULTS / "model_comparison.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[Saved] {out}")

    header = (
        f"{'tag':24s} {'vAUC':>6s} {'vR2':>6s} {'acc':>6s} {'f1':>6s} "
        f"{'auc':>6s} {'rmse':>6s} {'r2':>6s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['tag']:24s} {r['val_auc']:6.4f} {r['val_r2']:6.3f} {r['test_acc']:6.4f} "
            f"{r['test_f1']:6.4f} {r['test_auc']:6.4f} {r['test_rmse']:6.4f} {r['test_r2']:6.3f}"
        )


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Member 3 experiment matrix")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--only", nargs="*", default=None, help="Subset of tags to run")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-collect", action="store_true")
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)
    selected = [c for c in CONFIGS if not args.only or c["tag"] in args.only]
    if not selected:
        raise SystemExit(f"No config matched {args.only}")

    for cfg in selected:
        code = run_config(cfg, args.epochs, args.dry_run)
        if code != 0:
            print(f"[WARN] {cfg['tag']} exited with {code}")

    if not args.dry_run and not args.no_collect:
        collect()


if __name__ == "__main__":
    main()
