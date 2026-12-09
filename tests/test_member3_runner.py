"""Regression tests for the archived-results protection in run_experiments.py (R03).

The original runner wrote into ``results/`` and ``checkpoints/`` by default,
which would overwrite the archived Member 3 and Phase 4 evidence.  Real runs now
require an explicit fresh directory, archived destinations are refused, and the
collation step only reads the requested directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

import run_experiments as runner

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"

#: Archive files whose bytes must survive every rejected runner operation.
PROTECTED_SENTINELS = [
    RESULTS / "model_comparison.csv",
    RESULTS / "member4" / "review_v2" / "ablation_table.csv",
]


def protected_digests() -> dict:
    return {
        path: file_hash(path)
        for path in PROTECTED_SENTINELS
        if path.exists()
    }


def try_symlink(link: Path, target: Path, target_is_directory: bool = False) -> bool:
    """Create a symbolic link, or report that the OS refused (Windows privilege)."""
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
        return True
    except (OSError, NotImplementedError):
        return False


def make_junction(link: Path, target: Path) -> bool:
    """Create a directory junction; works without the symlink privilege."""
    if os.name != "nt":
        return False
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    is_junction = getattr(link, "is_junction", lambda: False)
    return link.exists() and bool(is_junction())


def make_file_alias(link: Path, target: Path) -> bool:
    """Alias a file with a symlink when possible, else a hard link."""
    if try_symlink(link, target):
        return True
    try:
        os.link(target, link)
        return True
    except OSError:
        return False


def make_dir_alias(link: Path, target: Path) -> bool:
    """Alias a directory with a symlink when possible, else a junction."""
    if try_symlink(link, target, target_is_directory=True):
        return True
    return make_junction(link, target)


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


# --------------------------------------------------------------------------- #
# Fresh-directory policy (V3 Fix A)
# --------------------------------------------------------------------------- #


def test_fresh_destination_is_accepted_and_created_exclusively(tmp_path):
    requested = tmp_path / "fresh_run"

    resolved = runner.validate_out_dir(requested)
    assert resolved == requested.resolve()
    assert not requested.exists(), "validation must not create the directory"

    created = runner.create_fresh_out_dir(resolved)
    assert created.is_dir()

    with pytest.raises(SystemExit, match="must not already exist"):
        runner.validate_out_dir(requested)
    with pytest.raises(SystemExit):
        runner.create_fresh_out_dir(created)


def test_existing_empty_directory_is_rejected(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="must not already exist"):
        runner.validate_out_dir(empty)


def test_symlinked_destination_is_rejected(tmp_path):
    target = tmp_path / "real_target"
    target.mkdir()
    link = tmp_path / "linked_out"
    if not try_symlink(link, target, target_is_directory=True):
        pytest.skip("symbolic links are not permitted on this platform")

    with pytest.raises(SystemExit, match="symbolic link"):
        runner.validate_out_dir(link)


def test_dangling_symlink_is_rejected(tmp_path):
    link = tmp_path / "dangling"
    if not try_symlink(link, tmp_path / "no_such_target", target_is_directory=True):
        pytest.skip("symbolic links are not permitted on this platform")

    with pytest.raises(SystemExit, match="symbolic link"):
        runner.validate_out_dir(link)


def test_parent_alias_resolving_into_archive_is_rejected(tmp_path, monkeypatch):
    fake_archive = tmp_path / "fake_results"
    fake_archive.mkdir()
    monkeypatch.setattr(runner, "ARCHIVED_DIRS", [fake_archive])

    parent = tmp_path / "alias_parent"
    if not make_dir_alias(parent, fake_archive):
        pytest.skip("no directory alias type is available on this platform")

    with pytest.raises(SystemExit, match="archived"):
        runner.validate_out_dir(parent / "new_run")
    assert not (fake_archive / "new_run").exists()


def _run_rejected(tmp_path: Path, out_dir: Path) -> None:
    with pytest.raises(SystemExit):
        runner.main(["--only", "mlp", "--out-dir", str(out_dir)])


def test_file_alias_log_is_rejected_before_writing(tmp_path):
    sentinel = tmp_path / "archived_train.log"
    sentinel.write_text("ARCHIVED LOG\n", encoding="utf-8")
    out_dir = tmp_path / "run_with_alias"
    out_dir.mkdir()
    if not make_file_alias(out_dir / "train_mlp.log", sentinel):
        pytest.skip("no file alias type is available on this platform")

    _run_rejected(tmp_path, out_dir)

    assert sentinel.read_text(encoding="utf-8") == "ARCHIVED LOG\n"
    assert not (out_dir / "mlp_metrics.json").exists()


def test_file_alias_comparison_csv_is_rejected_before_writing(tmp_path):
    sentinel = tmp_path / "archived_comparison.csv"
    sentinel.write_text("tag,test_rmse\nmlp,0.19\n", encoding="utf-8")
    out_dir = tmp_path / "run_with_csv_alias"
    out_dir.mkdir()
    if not make_file_alias(out_dir / "model_comparison.csv", sentinel):
        pytest.skip("no file alias type is available on this platform")

    _run_rejected(tmp_path, out_dir)

    assert sentinel.read_text(encoding="utf-8") == "tag,test_rmse\nmlp,0.19\n"


def test_dir_alias_checkpoints_is_rejected_before_writing(tmp_path):
    sentinel_dir = tmp_path / "archived_checkpoints"
    sentinel_dir.mkdir()
    (sentinel_dir / "best_model.pt").write_bytes(b"archived weights")
    out_dir = tmp_path / "run_with_dir_alias"
    out_dir.mkdir()
    if not make_dir_alias(out_dir / "checkpoints", sentinel_dir):
        pytest.skip("no directory alias type is available on this platform")

    _run_rejected(tmp_path, out_dir)

    assert (sentinel_dir / "best_model.pt").read_bytes() == b"archived weights"
    assert sorted(p.name for p in sentinel_dir.iterdir()) == ["best_model.pt"]


def test_rejected_runs_leave_protected_files_byte_identical(tmp_path):
    before = protected_digests()
    if not before:
        pytest.skip("no protected sentinel files are available")

    archives = [RESULTS, RESULTS / "member4", RESULTS / "member4" / "review_v2"]
    for target in archives:
        with pytest.raises(SystemExit):
            runner.validate_out_dir(target)

    populated = tmp_path / "populated"
    populated.mkdir()
    (populated / "mlp_metrics.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        runner.validate_out_dir(populated)

    assert protected_digests() == before


def test_dry_run_creates_no_output_directory(tmp_path, monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("training must not run during --dry-run")

    monkeypatch.setattr(runner.subprocess, "call", explode)
    target = tmp_path / "dry_run_target"

    runner.main(["--dry-run", "--only", "mlp", "--out-dir", str(target)])

    assert not target.exists()


def test_documentation_examples_use_a_fresh_non_archive_destination():
    """V3 Fix D: the documented command must satisfy the runner's own policy."""
    doc = (REPO_ROOT / "docs" / "member3_models.md").read_text(encoding="utf-8")
    examples = [
        line.strip()
        for line in doc.splitlines()
        if "python" in line and "run_experiments.py" in line and "--out-dir" in line
    ]

    assert examples, "expected at least one documented --out-dir example"
    for line in examples:
        assert "results/" not in line, f"documented destination is inside the archive: {line}"
        assert "scratch/" in line, f"documented destination is not a scratch directory: {line}"
