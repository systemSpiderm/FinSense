"""Regression tests for the archived-results protection in run_experiments.py (R03).

The original runner wrote into ``results/`` and ``checkpoints/`` by default,
which would overwrite the archived Member 3 and Phase 4 evidence.  Real runs now
require an explicit fresh directory, archived destinations are refused, and the
collation step only reads the requested directory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import run_experiments as runner

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"


def metrics_payload(tag: str) -> dict:
    return {
        "tag": tag,
        "model": "mlp",
        "fusion": "gated",
        "attention": True,
        "use_sentiment": True,
        "best_epoch": 2,
        "val": {"roc_auc": 0.51, "rmse": 0.19, "r2": 0.25},
        "test": {
            "accuracy": 0.54,
            "f1": 0.70,
            "roc_auc": 0.52,
            "rmse": 0.186,
            "mae": 0.13,
            "r2": 0.25,
        },
    }


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Argument protection
# --------------------------------------------------------------------------- #


def test_real_run_requires_explicit_out_dir():
    with pytest.raises(SystemExit):
        runner.main([])


@pytest.mark.parametrize(
    "target",
    [
        RESULTS,
        RESULTS / "member4",
        RESULTS / "member4" / "review_v2",
        RESULTS / "member4" / "review_v2" / "robustness",
    ],
)
def test_archived_directories_are_rejected(target):
    with pytest.raises(SystemExit):
        runner.validate_out_dir(target)


def test_existing_results_directory_is_rejected(tmp_path):
    (tmp_path / "some_metrics.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        runner.validate_out_dir(tmp_path)


def test_fresh_directory_is_accepted(tmp_path):
    target = tmp_path / "scratch_run"
    assert runner.validate_out_dir(target) == target.resolve()


# --------------------------------------------------------------------------- #
# Command construction
# --------------------------------------------------------------------------- #


def test_dry_run_needs_no_out_dir(monkeypatch, capsys):
    recorded = []
    monkeypatch.setattr(runner.subprocess, "call", lambda *a, **k: recorded.append(a) or 0)

    runner.main(["--dry-run", "--only", "mlp"])

    assert recorded == []
    out = capsys.readouterr().out
    assert "--feature-policy" in out


def test_command_forwards_paths_and_policy(tmp_path, capsys):
    """A dry run prints the exact command it would execute."""
    out_dir = (tmp_path / "run").resolve()

    runner.main([
        "--dry-run", "--only", "mlp", "--epochs", "3",
        "--out-dir", str(out_dir), "--feature-policy", "legacy_v1",
    ])

    out = capsys.readouterr().out
    command = next(line for line in out.splitlines() if "train.py" in line)

    assert f"--out-dir {out_dir}" in command
    assert f"--ckpt-dir {out_dir / 'checkpoints'}" in command
    assert "--feature-policy legacy_v1" in command
    assert "--epochs 3" in command
    assert str(REPO_ROOT / "src" / "train.py") in command


def test_dry_run_never_executes_training(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("training must not run during --dry-run")

    monkeypatch.setattr(runner.subprocess, "call", explode)
    runner.main(["--dry-run", "--only", "mlp", "--out-dir", str(Path("scratch_dry"))])


# --------------------------------------------------------------------------- #
# Collation scope and shared constants
# --------------------------------------------------------------------------- #


def test_collect_reads_only_the_requested_directory(tmp_path):
    archived = RESULTS / "model_comparison.csv"
    before = file_hash(archived) if archived.exists() else None

    for tag in ("mlp", "lstm"):
        (tmp_path / f"{tag}_metrics.json").write_text(
            json.dumps(metrics_payload(tag)), encoding="utf-8"
        )
    runner.collect(tmp_path)

    out = tmp_path / "model_comparison.csv"
    assert out.exists()
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3  # header + two rows
    assert "mlp" in lines[1] or "mlp" in lines[2]

    after = file_hash(archived) if archived.exists() else None
    assert before == after, "archived model_comparison.csv must not be touched"


def test_collect_reports_empty_directory(tmp_path, capsys):
    runner.collect(tmp_path)
    assert "nothing to collect" in capsys.readouterr().out


def test_shared_config_constants_are_preserved():
    """evaluate.py and run_member4.py import CONFIGS and COMMON."""
    tags = [c["tag"] for c in runner.CONFIGS]
    assert tags == [
        "mlp",
        "lstm",
        "bilstm_concat",
        "finsense_vol_gated_attn",
        "ablation_gated_noattn",
        "ablation_concat_attn",
        "ablation_price_only",
    ]
    assert "--lambda-vol" in runner.COMMON
    assert runner.COMMON[runner.COMMON.index("--lambda-vol") + 1] == "5.0"
    assert runner.COMMON[runner.COMMON.index("--seed") + 1] == "42"
