"""Inference interface for Member 4 (backtesting) and Member 5 (attention plots).

Loads a checkpoint produced by ``src/train.py`` and returns, for every window:

* ``trend_prob``  - probability that the next session closes higher
* ``vol_pred``    - predicted 5-day forward annualised volatility
* ``attention``   - the temporal attention weights over the input window
* ``gate``        - the per-timestep sentiment gate (full model only)

Example
-------
    python src/inference.py --ckpt checkpoints/finsense_vol_gated_attn.pt \
        --split test --out results/predictions_test.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import FeatureScaler, build_datasets
from train import REPO_ROOT, load_checkpoint, resolve_device


def collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    scaler,
    device: torch.device,
    trend_prior: Optional[float] = None,
) -> Dict[str, object]:
    """Run the model over a loader and gather predictions plus attention."""
    model.eval()
    rows: List[Dict[str, object]] = []
    attention_rows: List[np.ndarray] = []
    gate_rows: List[np.ndarray] = []
    has_attention = False
    has_gate = False

    with torch.no_grad():
        for batch in loader:
            market = batch["market"].to(device)
            sentiment = batch["sentiment"].to(device)
            out = model(market, sentiment)

            prob = torch.sigmoid(out["trend_logit"]).cpu().numpy().ravel()
            if trend_prior is not None:
                prob = np.full_like(prob, trend_prior)
            vol = scaler.inverse_target(out["vol"].cpu().numpy().ravel())
            # The loader yields the *standardised* target; report it in the same
            # original units as the prediction so downstream comparisons are valid.
            vol_true = scaler.inverse_target(batch["vol"].cpu().numpy().ravel())
            attn = out.get("attention")
            gate = out.get("gate")

            if attn is not None:
                has_attention = True
                attn_np = attn.cpu().numpy()
            else:
                attn_np = None
            if gate is not None:
                has_gate = True
                gate_np = gate.cpu().numpy()
            else:
                gate_np = None

            for i in range(len(prob)):
                rows.append(
                    {
                        "date": batch["date"][i],
                        "ticker": batch["ticker"][i],
                        "trend_prob": float(prob[i]),
                        "trend_pred": int(prob[i] >= 0.5),
                        "vol_pred": float(vol[i]),
                        "next_return": float(batch["next_return"][i].item()),
                        "trend_true": int(batch["trend"][i].item()),
                        "vol_true": float(vol_true[i]),
                    }
                )
                if attn_np is not None:
                    attention_rows.append(attn_np[i])
                if gate_np is not None:
                    gate_rows.append(gate_np[i])

    return {
        "frame": pd.DataFrame(rows),
        "attention": np.vstack(attention_rows) if has_attention and attention_rows else None,
        "gate": np.vstack(gate_rows) if has_gate and gate_rows else None,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a FinSense-Vol checkpoint")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "processed"))
    parser.add_argument("--out", default=None, help="CSV path; defaults to results/pred_<split>.csv")
    parser.add_argument("--attn-out", default=None, help="NPZ path for attention/gate arrays")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=None, help="Override; defaults to checkpoint")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    model, payload = load_checkpoint(args.ckpt, device)

    meta = payload["meta"]
    cfg = payload["config"]
    seq_len = args.seq_len or cfg["seq_len"]
    use_sentiment = bool(payload["config"]["n_sentiment"] > 0)

    bundle = build_datasets(
        args.data_dir,
        seq_len=seq_len,
        train_end=meta["train_end"],
        val_end=meta["val_end"],
        use_sentiment=use_sentiment,
        scaler=FeatureScaler.from_dict(payload["scaler"]),
        use_decay=meta.get("use_decay", True),
        purge_boundaries=meta.get("purge_boundaries", False),
        test_end=meta.get("test_end"),
        feature_policy=meta.get("feature_policy", "legacy_v1"),
    )
    if bundle.meta["market_features"] != meta["market_features"]:
        raise ValueError("Checkpoint market-feature order differs from the inference contract")
    if args.split == "all":
        from torch.utils.data import ConcatDataset

        dataset = ConcatDataset([bundle.train, bundle.val, bundle.test])
    else:
        dataset = getattr(bundle, args.split)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    trend_prior = meta.get("train_trend_prior") if payload.get("train_args", {}).get("task") == "volatility" else None
    result = collect_predictions(model, loader, bundle.scaler, device, trend_prior=trend_prior)

    # Keep the attention matrix row-aligned with the frame after sorting.
    frame: pd.DataFrame = result["frame"]
    order = frame.sort_values(["ticker", "date"]).index.to_numpy()
    frame = frame.iloc[order].reset_index(drop=True)
    attention = result["attention"]
    attention = None if attention is None else attention[order]
    gate = result["gate"]
    gate = None if gate is None else gate[order]

    tag = Path(args.ckpt).stem
    out_path = Path(args.out) if args.out else REPO_ROOT / "results" / f"pred_{tag}_{args.split}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    print(f"[Saved] predictions ({len(frame)} rows) -> {out_path}")

    if attention is not None:
        attn_path = (
            Path(args.attn_out)
            if args.attn_out
            else out_path.with_name(out_path.stem + "_attention.npz")
        )
        payload_npz = {
            "attention": attention.astype(np.float32),
            "dates": frame["date"].to_numpy(),
            "tickers": frame["ticker"].to_numpy(),
        }
        if gate is not None:
            payload_npz["gate"] = gate.astype(np.float32)
        np.savez_compressed(attn_path, **payload_npz)
        print(f"[Saved] attention weights -> {attn_path}")

    summary = {
        "checkpoint": str(args.ckpt),
        "split": args.split,
        "rows": int(len(frame)),
        "trend_mean_prob": float(frame["trend_prob"].mean()),
        "vol_pred_mean": float(frame["vol_pred"].mean()),
        "metrics": payload.get("metrics", {}),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
