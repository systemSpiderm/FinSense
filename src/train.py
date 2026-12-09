"""Training entry point for FinSense-Vol (Member 3).

Example
-------
    python src/train.py --model finsense_vol --epochs 60
    python src/train.py --model lstm --epochs 40 --use-sentiment false

The script writes a checkpoint that carries everything inference needs
(weights, architecture config, scaler statistics and the feature contract), so
Member 4 and Member 5 never have to guess how the data was transformed.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from dataset import (
    FEATURE_POLICIES,
    MATURITY_POLICIES,
    DatasetBundle,
    FeatureScaler,
    build_datasets,
)
from metrics import summarise
from models import MODEL_NAMES, build_model, count_parameters

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean, got '{value}'")


def _to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "market": batch["market"].to(device),
        "sentiment": batch["sentiment"].to(device),
        "trend": batch["trend"].to(device),
        "vol": batch["vol"].to(device),
    }


# --------------------------------------------------------------------------- #
# Train / evaluate loops
# --------------------------------------------------------------------------- #


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion_trend: nn.Module,
    criterion_vol: nn.Module,
    device: torch.device,
    lambda_vol: float,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[FeatureScaler] = None,
    max_batches: int = 0,
    task: str = "joint",
    trend_prior: Optional[float] = None,
) -> Dict[str, object]:
    """One pass over ``loader``; trains when ``optimizer`` is provided."""
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    n_seen = 0
    probs: List[np.ndarray] = []
    trends: List[np.ndarray] = []
    vol_preds: List[np.ndarray] = []
    vol_trues: List[np.ndarray] = []

    for step, batch in enumerate(loader):
        if max_batches and step >= max_batches:
            break
        tensors = _to_device(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            out = model(tensors["market"], tensors["sentiment"])
            loss_trend = criterion_trend(out["trend_logit"], tensors["trend"])
            loss_vol = criterion_vol(out["vol"], tensors["vol"])
            loss = lambda_vol * loss_vol
            if task == "joint":
                loss = loss + loss_trend
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        batch_size = tensors["market"].size(0)
        total_loss += float(loss.item()) * batch_size
        n_seen += batch_size

        probs.append(torch.sigmoid(out["trend_logit"]).detach().cpu().numpy().ravel())
        trends.append(tensors["trend"].detach().cpu().numpy().ravel())
        vol_preds.append(out["vol"].detach().cpu().numpy().ravel())
        vol_trues.append(tensors["vol"].detach().cpu().numpy().ravel())

    if n_seen == 0:
        raise RuntimeError("No samples were processed; the loader is empty")

    prob = np.concatenate(probs)
    trend_true = np.concatenate(trends).astype(int)
    if task == "volatility":
        if trend_prior is None:
            raise ValueError("Volatility-only evaluation requires the training direction prior")
        prob = np.full_like(prob, trend_prior)
    vol_pred_scaled = np.concatenate(vol_preds)
    vol_true_scaled = np.concatenate(vol_trues)

    if scaler is None:
        raise ValueError("A fitted FeatureScaler is required to report original-unit metrics")
    metrics = summarise(
        trend_true,
        prob,
        scaler.inverse_target(vol_true_scaled),
        scaler.inverse_target(vol_pred_scaled),
    )
    metrics["loss"] = total_loss / n_seen
    return metrics


# --------------------------------------------------------------------------- #
# Checkpointing
# --------------------------------------------------------------------------- #


def save_checkpoint(
    path: Path,
    model: nn.Module,
    args: argparse.Namespace,
    bundle: DatasetBundle,
    metrics: Dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": args.model,
        "state_dict": model.state_dict(),
        "config": {
            "n_market": len(bundle.meta["market_features"]),
            "n_sentiment": len(bundle.meta["sentiment_features"]),
            "seq_len": bundle.seq_len,
            "hidden": args.hidden,
            "dropout": args.dropout,
            "fusion": args.fusion,
            "attention": bool(args.attention),
        },
        "scaler": bundle.scaler.to_dict(),
        "meta": bundle.meta,
        "metrics": metrics,
        "train_args": vars(args),
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: torch.device) -> Tuple[nn.Module, Dict[str, object]]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = payload["config"]
    model = build_model(
        payload["model_name"],
        n_market=cfg["n_market"],
        n_sentiment=cfg["n_sentiment"],
        seq_len=cfg["seq_len"],
        hidden=cfg["hidden"],
        dropout=cfg["dropout"],
        fusion=cfg["fusion"],
        attention=cfg["attention"],
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FinSense-Vol models")
    parser.add_argument("--model", default="finsense_vol", choices=MODEL_NAMES)
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "processed"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--ckpt-dir", default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--tag", default=None, help="Output name; defaults to model+flags")

    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2022-12-31")
    parser.add_argument("--test-end", default=None)
    parser.add_argument("--task", choices=["joint", "volatility"], default="joint")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--fusion", default="gated", choices=["gated", "concat", "market_only"])
    parser.add_argument("--attention", type=parse_bool, default=True)
    parser.add_argument("--use-sentiment", type=parse_bool, default=True)

    parser.add_argument("--feature-policy", choices=FEATURE_POLICIES, default="eligible_news_v2")
    parser.add_argument("--use-decay", type=parse_bool, default=True)
    parser.add_argument(
        "--maturity-policy",
        choices=MATURITY_POLICIES,
        default="processed_v1",
        help=(
            "How the five-session label maturity is determined. processed_v1 "
            "keeps historical behaviour; raw_calendar_v2 reads the raw trading "
            "calendar and changes the evaluated sample keys."
        ),
    )
    parser.add_argument(
        "--raw-calendar",
        default=None,
        help=(
            "Raw OHLCV CSV for raw_calendar_v2; defaults to the bundled "
            "data/raw/market_ohlcv_raw.csv. Replacement data require "
            "--reference-calendar."
        ),
    )
    parser.add_argument(
        "--reference-calendar",
        default=None,
        help=(
            "Optional CSV with a 'date' column defining the expected trading "
            "sessions. Needed to detect a session missing from every ticker."
        ),
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lambda-vol", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--select-metric",
        default="loss",
        choices=["loss", "auc", "rmse"],
        help="Validation criterion for keeping a checkpoint (default: total loss)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--max-batches", type=int, default=0, help="Cap batches per epoch (0 = all); for smoke runs"
    )
    return parser.parse_args(argv)


def selection_value(metrics: Dict[str, float], mode: str) -> float:
    """Score used for checkpoint selection; larger is always better."""
    if mode == "auc":
        value = metrics.get("roc_auc", float("nan"))
        return float(value) if np.isfinite(value) else -1.0
    if mode == "rmse":
        return -float(metrics["rmse"])
    return -float(metrics["loss"])


def default_tag(args: argparse.Namespace) -> str:
    parts = [args.model]
    if args.model == "finsense_vol":
        parts.append(args.fusion)
        parts.append("attn" if args.attention else "noattn")
        if not args.use_sentiment:
            parts.append("priceonly")
    if args.task == "volatility":
        parts.append("volatility")
    if not args.use_decay:
        parts.append("nodecay")
    return "_".join(parts)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)
    tag = args.tag or default_tag(args)

    if args.feature_policy == "eligible_news_v2" and (
        args.model in {"mlp", "lstm"} or (args.model == "finsense_vol" and args.fusion == "market_only")
    ):
        args.use_sentiment = False
    bundle = build_datasets(
        args.data_dir,
        seq_len=args.seq_len,
        train_end=args.train_end,
        val_end=args.val_end,
        use_sentiment=args.use_sentiment,
        use_decay=args.use_decay,
        test_end=args.test_end,
        feature_policy=args.feature_policy,
        maturity_policy=args.maturity_policy,
        raw_calendar_path=args.raw_calendar,
        reference_calendar_path=args.reference_calendar,
    )
    train_positions = [sample.end for sample in bundle.train.samples]
    bundle.meta["train_trend_prior"] = float(bundle.train.raw_trend[train_positions].mean())
    n_market = len(bundle.meta["market_features"])
    n_sentiment = len(bundle.meta["sentiment_features"])
    print(
        f"[Data] {bundle.meta['counts']} | market={n_market} sentiment={n_sentiment} "
        f"| seq_len={args.seq_len} | {bundle.meta['date_range']['start']} -> "
        f"{bundle.meta['date_range']['end']}"
    )

    loaders = {
        "train": DataLoader(
            bundle.train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers
        ),
        "val": DataLoader(
            bundle.val, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
        ),
        "test": DataLoader(
            bundle.test, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
        ),
    }

    model = build_model(
        args.model,
        n_market=n_market,
        n_sentiment=n_sentiment,
        seq_len=args.seq_len,
        hidden=args.hidden,
        dropout=args.dropout,
        fusion=args.fusion,
        attention=args.attention,
    ).to(device)
    print(f"[Model] {args.model} | trainable params: {count_parameters(model):,} | device: {device}")

    criterion_trend = nn.BCEWithLogitsLoss()
    criterion_vol = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    ckpt_path = Path(args.ckpt_dir) / f"{tag}.pt"
    history: List[Dict[str, float]] = []
    best_score = float("-inf")
    best_epoch = -1
    stale = 0

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            loaders["train"],
            criterion_trend,
            criterion_vol,
            device,
            args.lambda_vol,
            optimizer=optimizer,
            scaler=bundle.scaler,
            max_batches=args.max_batches,
            task=args.task, trend_prior=bundle.meta["train_trend_prior"],
        )
        val_metrics = run_epoch(
            model,
            loaders["val"],
            criterion_trend,
            criterion_vol,
            device,
            args.lambda_vol,
            optimizer=None,
            scaler=bundle.scaler,
            max_batches=args.max_batches,
            task=args.task, trend_prior=bundle.meta["train_trend_prior"],
        )
        scheduler.step(val_metrics["loss"])

        row = {"epoch": epoch}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        history.append(row)
        print(
            f"[Epoch {epoch:03d}] train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1={val_metrics['f1']:.4f} val_auc={val_metrics['roc_auc']:.4f} "
            f"val_rmse={val_metrics['rmse']:.4f}"
        )

        score = selection_value(val_metrics, args.select_metric)
        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            stale = 0
            save_checkpoint(ckpt_path, model, args, bundle, val_metrics)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"[EarlyStop] no improvement for {args.patience} epochs; stopping.")
                break

    # Reload the best weights before reporting the test score.
    model, payload = load_checkpoint(ckpt_path, device)
    test_metrics = run_epoch(
        model,
        loaders["test"],
        criterion_trend,
        criterion_vol,
        device,
        args.lambda_vol,
        optimizer=None,
        scaler=bundle.scaler,
        task=args.task, trend_prior=bundle.meta["train_trend_prior"],
    )
    print(f"[Test] {json.dumps(test_metrics, indent=2)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / f"{tag}_history.csv", index=False)

    summary = {
        "tag": tag,
        "model": args.model,
        "fusion": args.fusion,
        "attention": bool(args.attention),
        "use_sentiment": bool(args.use_sentiment),
        "task": args.task,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "select_metric": args.select_metric,
        "val": payload["metrics"],
        "test": test_metrics,
        "config": payload["config"],
        "dataset": bundle.meta,
        "train_args": vars(args),
    }
    (out_dir / f"{tag}_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Saved] checkpoint -> {ckpt_path}")
    print(f"[Saved] metrics    -> {out_dir / (tag + '_metrics.json')}")


if __name__ == "__main__":
    main()
