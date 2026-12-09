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
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import (
    FEATURE_POLICIES,
    MATURITY_POLICIES,
    SENTIMENT_FEATURES,
    FeatureScaler,
    build_datasets,
    calendar_digest,
    market_feature_columns,
    read_reference_calendar,
)
from train import REPO_ROOT, load_checkpoint, resolve_device


# --------------------------------------------------------------------------- #
# Checkpoint contract validation
# --------------------------------------------------------------------------- #


def resolve_maturity_policy(
    meta: Dict[str, object], train_args: Dict[str, object]
) -> str:
    """Resolve the checkpoint's target-maturity policy without guessing.

    Current training runs write the policy into both ``meta`` and ``train_args``,
    so the two must agree.  Contradictory metadata would silently change which
    labels are mature, so it is rejected rather than resolved in favour of one
    field.

    Compatibility rules:
    * both fields absent  -> historical ``processed_v1`` (legacy checkpoints);
    * both fields present -> must be valid and identical;
    * exactly one field   -> accepted only if it names a supported policy, which
      keeps checkpoints from either side of the field's introduction readable.
    """
    has_meta = "maturity_policy" in meta
    has_args = "maturity_policy" in train_args
    meta_policy = meta.get("maturity_policy")
    args_policy = train_args.get("maturity_policy")

    def _validate(value: object, label: str) -> str:
        if not isinstance(value, str) or value not in MATURITY_POLICIES:
            raise ValueError(f"Invalid {label}: {value!r}")
        return value

    if has_meta:
        _validate(meta_policy, "checkpoint maturity policy")
    if has_args:
        _validate(args_policy, "training maturity policy")

    if has_meta and has_args and meta_policy != args_policy:
        raise ValueError(
            "Contradictory checkpoint maturity policies: "
            f"meta={meta_policy!r}, train_args={args_policy!r}"
        )

    if has_meta:
        return str(meta_policy)
    if has_args:
        return str(args_policy)
    return "processed_v1"


def validate_inference_contract(
    payload: Dict[str, object],
) -> Tuple[str, bool, bool, FeatureScaler]:
    """Validate a checkpoint before any dataset transformation or forecast.

    A checkpoint stores the exact ordered feature contract it was trained with
    together with the fitted scaler.  Applying those weights to a differently
    ordered panel silently produces wrong predictions, so every contract element
    that the model actually consumes is checked here, and mismatches are
    rejected instead of repaired.

    Returns ``(feature_policy, use_sentiment, use_decay, scaler)``.

    Compatibility rules
    -------------------
    * A payload without ``feature_policy`` is a legacy checkpoint and is
      interpreted under ``legacy_v1``.
    * Market-only models are not required to carry sentiment metadata or a
      sentiment scaler; unused entries are ignored rather than enforced.
    * Feature lists are never reordered or repaired.
    """
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload must be a mapping")
    meta = payload.get("meta")
    cfg = payload.get("config")
    if not isinstance(meta, dict) or not isinstance(cfg, dict):
        raise ValueError("Checkpoint is missing its 'meta' or 'config' section")
    train_args = payload.get("train_args") or {}
    if not isinstance(train_args, dict):
        raise ValueError("Checkpoint 'train_args' must be a mapping")

    policy = meta.get("feature_policy", "legacy_v1")
    if policy not in FEATURE_POLICIES:
        raise ValueError(f"Unknown checkpoint feature policy: {policy!r}")

    use_sentiment = int(cfg.get("n_sentiment", 0)) > 0

    expected_market = list(market_feature_columns(policy, use_sentiment))
    saved_market = meta.get("market_features")
    if saved_market is None:
        raise ValueError("Checkpoint is missing its market feature contract")
    if list(saved_market) != expected_market:
        raise ValueError(
            "Checkpoint market feature order is incompatible with the "
            f"{policy} policy: expected {len(expected_market)} ordered features"
        )

    expected_sentiment = list(SENTIMENT_FEATURES) if use_sentiment else []
    saved_sentiment = meta.get("sentiment_features", None)
    if use_sentiment and list(saved_sentiment or []) != expected_sentiment:
        raise ValueError(
            "Checkpoint sentiment feature order is incompatible: expected "
            f"{len(expected_sentiment)} ordered features"
        )

    expected_dims = (len(expected_market), len(expected_sentiment))
    actual_dims = (int(cfg.get("n_market", -1)), int(cfg.get("n_sentiment", -1)))
    if actual_dims != expected_dims:
        raise ValueError(
            "Checkpoint model input dimensions are incompatible: "
            f"expected {expected_dims}, found {actual_dims}"
        )

    if bool(meta.get("use_sentiment", use_sentiment)) != use_sentiment:
        raise ValueError("Inconsistent sentiment configuration in checkpoint")

    if train_args.get("feature_policy", policy) != policy:
        raise ValueError("Inconsistent feature policy between checkpoint sections")

    if "feature_policy" in meta and "use_decay" not in meta:
        raise ValueError("Versioned checkpoint is missing its decay setting")
    use_decay = meta.get("use_decay", True)
    if type(use_decay) is not bool:
        raise ValueError("Invalid decay configuration in checkpoint")
    if train_args.get("use_decay", use_decay) != use_decay:
        raise ValueError("Inconsistent decay configuration between checkpoint sections")

    maturity_policy = resolve_maturity_policy(meta, train_args)

    if "scaler" not in payload:
        raise ValueError("Checkpoint is missing its scaler")
    scaler = FeatureScaler.from_dict(payload["scaler"])

    def check_block(name: str, mean, scale, width: int) -> None:
        if (
            mean is None
            or scale is None
            or np.asarray(mean).shape != (width,)
            or np.asarray(scale).shape != (width,)
            or not np.isfinite(mean).all()
            or not np.isfinite(scale).all()
            or not (scale > 0).all()
        ):
            raise ValueError(f"Invalid {name} scaler for width {width}")

    check_block("market", scaler.market_mean, scaler.market_scale, len(expected_market))
    if use_sentiment:
        check_block(
            "sentiment",
            scaler.sentiment_mean,
            scaler.sentiment_scale,
            len(expected_sentiment),
        )

    target_values = np.asarray([scaler.target_mean, scaler.target_scale], dtype=float)
    if not np.isfinite(target_values).all() or scaler.target_scale <= 0:
        raise ValueError("Invalid target scaler")

    return policy, use_sentiment, use_decay, scaler


def resolve_reference_calendar(
    meta: Dict[str, object], supplied: Optional[str]
) -> Optional[str]:
    """Bind a checkpoint to the expected-session calendar it was built with.

    A reference calendar changes which labels are mature, so replaying with a
    different (or missing) calendar would silently change the evaluated sample
    keys.  The checkpoint stores only a digest; the caller must supply the file.
    """
    digest = meta.get("reference_calendar_digest")
    if digest is None:
        if supplied:
            raise ValueError(
                "Checkpoint was not built with a reference calendar; supplying "
                "one would change its evaluated sample keys"
            )
        return None
    if not supplied:
        raise ValueError(
            "Checkpoint records a reference-calendar digest; pass --reference-calendar"
        )
    calendar = read_reference_calendar(supplied)
    if calendar_digest(calendar) != digest:
        raise ValueError("Reference calendar does not match the checkpoint digest")
    return supplied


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
    parser.add_argument(
        "--raw-calendar",
        default=None,
        help=(
            "Raw OHLCV CSV for raw_calendar_v2 checkpoints; defaults to the "
            "bundled data/raw/market_ohlcv_raw.csv. Replacement data require "
            "--reference-calendar."
        ),
    )
    parser.add_argument(
        "--reference-calendar",
        default=None,
        help=(
            "CSV with a 'date' column. Required when the checkpoint records a "
            "reference-calendar digest."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    model, payload = load_checkpoint(args.ckpt, device)

    # The ordered feature contract and every fitted scaler are validated before
    # the panel is transformed or any prediction file is written.
    feature_policy, use_sentiment, use_decay, checkpoint_scaler = (
        validate_inference_contract(payload)
    )

    meta = payload["meta"]
    cfg = payload["config"]
    seq_len = args.seq_len or cfg["seq_len"]
    reference_calendar = resolve_reference_calendar(meta, args.reference_calendar)
    maturity_policy = resolve_maturity_policy(meta, payload.get("train_args") or {})

    bundle = build_datasets(
        args.data_dir,
        seq_len=seq_len,
        train_end=meta["train_end"],
        val_end=meta["val_end"],
        use_sentiment=use_sentiment,
        scaler=checkpoint_scaler,
        use_decay=use_decay,
        purge_boundaries=meta.get("purge_boundaries", False),
        test_end=meta.get("test_end"),
        feature_policy=feature_policy,
        maturity_policy=maturity_policy,
        raw_calendar_path=args.raw_calendar,
        reference_calendar_path=reference_calendar,
    )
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
        # Deferred (R04): a gated model without attention still produces gate
        # values, but the Phase 4 robustness runner currently reads
        # arrays["attention"] unconditionally. Gate-only sidecars will be
        # exported once Members 4 and 5 confirm their consumers treat the two
        # arrays as independently optional. Until then this branch keeps the
        # existing filename and payload conventions unchanged.
        attn_path = (
            Path(args.attn_out)
            if args.attn_out
            else out_path.with_name(out_path.stem + "_attention.npz")
        )
        payload_npz = {
            "attention": attention.astype(np.float32),
            # Row keys must be real NumPy string arrays. A pandas object array
            # would be pickled into the NPZ, and every consumer loads these
            # sidecars with allow_pickle=False (Member 4's artifact checks and
            # Member 5's version-3 diagnostic reader), so the export would fail
            # to open. The canonical YYYY-MM-DD formatting is preserved.
            "dates": np.asarray(frame["date"], dtype=str),
            "tickers": np.asarray(frame["ticker"], dtype=str),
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
