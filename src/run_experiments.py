"""Reproduce the Member 3 experiment matrix and write a comparison table.

Runs the four architectures described in the README's ablation design plus the
three internal ablations of FinSense-Vol, then collates every
``<out-dir>/<tag>_metrics.json`` into ``<out-dir>/model_comparison.csv``.

Real runs require an explicit, fresh output directory.  This module previously
wrote into ``results/`` and ``checkpoints/``, which would overwrite the archived
Member 3 and Phase 4 results; that is now refused.

Usage
-----
    python src/run_experiments.py --dry-run --only mlp
    python src/run_experiments.py --out-dir results/member3/scratch_2026-01 --epochs 60
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
PYTHON = sys.executable

#: Directories whose contents are historical evidence and must never be written.
ARCHIVED_DIRS: List[Path] = [RESULTS, REPO_ROOT / "results" / "member4"]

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


def is_archived_path(path: Path) -> bool:
    """True when ``path`` is, or lives inside, an archived results directory."""
    target = path.resolve()
    for archived in ARCHIVED_DIRS:
        root = archived.resolve()
        if target == root or root in target.parents:
            return True
    return False


def is_alias(path: Path) -> bool:
    """True for symbolic links, junctions and other reparse-point aliases.

    Junctions are not reported by ``Path.is_symlink()``, yet they redirect every
    write exactly like a symbolic link, so both must be treated as unsafe.
    """
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction and is_junction())


def validate_out_dir(out_dir: Path) -> Path:
    """Validate a destination that must be created fresh, without creating it.

    The policy is deliberately strict: every run gets a new directory.  Rejecting
    any pre-existing destination removes the whole class of planted aliases —
    a symlinked log, a hard-linked comparison CSV or a junctioned checkpoint
    directory inside an otherwise accepted folder can no longer redirect writes
    into archived evidence.

    This function performs no filesystem mutation, so ``--dry-run`` stays inert.
    """
    requested = Path(out_dir).expanduser()

    if is_alias(requested):
        raise SystemExit(
            f"Output destination must not be a symbolic link or junction: {requested}"
        )

    destination = requested.resolve()

    if is_archived_path(destination):
        raise SystemExit(
            f"Refusing to write into archived results: {destination}\n"
            "Choose a new scratch directory outside results/, for example "
            "scratch/member3_run_001."
        )

    if requested.exists() or destination.exists():
        raise SystemExit(
            f"Output destination must not already exist: {destination}\n"
            "Use a fresh directory so nothing can be overwritten or redirected."
        )

    return destination


def create_fresh_out_dir(destination: Path) -> Path:
    """Create the validated destination exclusively and re-check it afterwards."""
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise SystemExit(
            f"Output destination appeared while starting the run: {destination}"
        ) from exc

    if is_alias(destination) or is_archived_path(destination):
        raise SystemExit(
            f"Output destination became unsafe after creation: {destination}"
        )
    return destination


def run_config(
    cfg: Dict[str, object],
    epochs: int,
    dry_run: bool,
    out_dir: Path,
    ckpt_dir: Path,
    feature_policy: str,
) -> int:
    tag = str(cfg["tag"])
    cmd = [
        PYTHON, str(REPO_ROOT / "src" / "train.py"),
        "--model", str(cfg["model"]),
        "--tag", tag,
        "--epochs", str(epochs),
        "--feature-policy", feature_policy,
        *COMMON,
        *[str(x) for x in cfg["extra"]],
    ]
    if out_dir is not None:
        cmd += ["--out-dir", str(out_dir), "--ckpt-dir", str(ckpt_dir)]
    print(f"\n=== {tag}: {cfg['note']} ===")
    print(" ".join(cmd))
    if dry_run:
        return 0
    log_path = out_dir / f"train_{tag}.log"
    # main() created this destination exclusively; creating paths here would
    # reopen the alias-redirection risk this module is guarding against.
    with log_path.open("a", encoding="utf-8") as sink:
        sink.write(f"\n=== {tag} ===\n")
        sink.flush()
        return subprocess.call(cmd, cwd=REPO_ROOT, stdout=sink, stderr=subprocess.STDOUT)


def collect(out_dir: Path) -> None:
    """Collate the metrics JSON files written into ``out_dir`` only."""
    import csv

    rows = []
    for path in sorted(out_dir.glob("*_metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        val, test = payload["val"], payload["test"]
        rows.append(
            {
                "tag": path.name[: -len("_metrics.json")],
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
        print(f"No metrics found in {out_dir}; nothing to collect.")
        return

    rows.sort(key=lambda r: r["test_rmse"])
    out = out_dir / "model_comparison.csv"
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Member 3 experiment matrix")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--only", nargs="*", default=None, help="Subset of tags to run")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-collect", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Fresh output directory for metrics, logs and checkpoints. Required "
            "for real runs; archived results directories are rejected."
        ),
    )
    parser.add_argument(
        "--feature-policy",
        default="eligible_news_v2",
        choices=["eligible_news_v2", "legacy_v1"],
        help="Feature policy forwarded to train.py",
    )
    return parser


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.dry_run and args.out_dir is None:
        parser.error("Use --out-dir with a new scratch directory for a real run")

    out_dir = None
    ckpt_dir = None
    if args.out_dir is not None:
        out_dir = validate_out_dir(args.out_dir)
        if not args.dry_run:
            out_dir = create_fresh_out_dir(out_dir)
        ckpt_dir = out_dir / "checkpoints"

    selected = [c for c in CONFIGS if not args.only or c["tag"] in args.only]
    if not selected:
        raise SystemExit(f"No config matched {args.only}")

    for cfg in selected:
        code = run_config(
            cfg,
            args.epochs,
            args.dry_run,
            out_dir,
            ckpt_dir,
            args.feature_policy,
        )
        if code != 0:
            print(f"[WARN] {cfg['tag']} exited with {code}")

    if not args.dry_run and not args.no_collect:
        collect(out_dir)


if __name__ == "__main__":
    main()
