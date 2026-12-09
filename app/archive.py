"""Read-only access to the corrected historical experiment archive."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path

import numpy as np
import pandas as pd
from app.study_contract import PRODUCERS, read_json, study_relative, verify_v3_run

ROOT = Path(__file__).resolve().parents[1]
CORRECTED = Path("results/member4/review_v2/robustness")
POLICY = "eligible_news_v2"
TICKERS = ("AAPL", "AMZN", "MSFT", "NVDA", "TSLA")


def archive_dir():
    return (ROOT / os.environ.get("FINSENSE_ARCHIVE", str(CORRECTED))).resolve()


def artifact(directory, reference):
    """Resolve a manifest reference within a checkout or a relocated archive."""
    path = Path(reference)
    if path.is_relative_to(CORRECTED):
        path = path.relative_to(CORRECTED)
    if path.is_absolute() or ".." in path.parts or path.parts[:1] == ("results",):
        raise ValueError(f"Invalid corrected-archive reference: {reference}")
    candidate = (directory / path).resolve()
    if not candidate.is_relative_to(directory.resolve()):
        raise ValueError(f"Reference leaves the corrected archive: {reference}")
    return candidate


@dataclass(frozen=True)
class Run:
    fold: str
    model: str
    seed: int
    forecasts: Path
    direction_source: str
    attention: Path | None = None
    gate: Path | None = None
    version: int | None = None
    provenance: str | None = None
    forecast_sha: str | None = None
    sidecar_sha: str | None = None


def catalog(directory):
    demo = read_json(directory / "demo_manifest.json")
    manifest = read_json(directory / "run_manifest.json")
    version = manifest.get("format_version")
    if version not in (2, 3):
        raise ValueError("Unsupported run manifest version.")
    prefix = Path(demo["run_manifest"]).parent if version == 3 else Path(".")
    def resolve(reference):
        return artifact(directory, study_relative(reference, prefix))
    if resolve(demo["run_manifest"]) != directory / "run_manifest.json":
        raise ValueError("Invalid run manifest reference.")
    if version == 3:
        status = resolve(manifest["study_status"])
        if (manifest.get("direction_provenance_version") != 1 or status != directory / "study_status.json"
                or read_json(status).get("status") != "complete"):
            raise ValueError("Select a completed study with supported direction provenance.")
        protocol = read_json(directory / "protocol.json")
        if (protocol.get("protocol_version") != 1 or protocol.get("feature_policy") != POLICY
                or protocol.get("retrospective") is not True):
            raise ValueError("Unsupported historical study protocol.")
        for name in ("market_features.csv", "sentiment_features.csv", "aligned_news.csv"):
            if protocol["input_hashes"].get(name) != sha256((ROOT / "data/processed" / name).read_bytes()).hexdigest():
                raise ValueError(f"Study inputs disagree with the dashboard data: {name}.")
    if any(m.get("feature_policy") != POLICY for m in (demo, manifest)):
        raise ValueError("Select the corrected eligible_news_v2 archive.")
    runs = {}
    default = None
    reference = resolve(demo["forecasts"])
    paths = set()
    for row in manifest["runs"]:
        if row["split"] not in {"val", "test"}:
            raise ValueError(f"Unknown split in the run manifest: {row['split']}")
        if row["split"] != "test":
            continue
        run = Run(row["fold"], row["model"], row["seed"], resolve(row["forecasts"]),
                  row.get("direction_source", "unknown"),
                  resolve(row["attention_arrays"]) if row.get("attention_arrays") else None,
                  resolve(row["gate_arrays"]) if row.get("gate_arrays") else None,
                  version, row.get("direction_provenance"))
        key = (run.fold, run.model, run.seed)
        if key in runs or row.get("feature_policy") != POLICY:
            raise ValueError(f"Duplicate run or incorrect feature policy: {key}")
        identity = row.get("evaluation_filter", {})
        if any(identity.get(k) != row[k] for k in ("fold", "model", "seed", "split")):
            raise ValueError(f"Manifest evaluation filter disagrees with run {key}.")
        seed_suffix = f"_seed{run.seed}" if run.seed != 0 else ""
        expected_name = f"pred_{run.model}{seed_suffix}_test.csv"
        if (run.forecasts in paths or run.forecasts.parent != directory / run.fold
                or run.forecasts.name != expected_name):
            raise ValueError(f"Incorrect or repeated forecast path for {key}.")
        paths.add(run.forecasts)
        if version == 3:
            proof = row.get("artifact_provenance")
            forecast_sha, sidecar_sha = verify_v3_run(run, row, resolve(proof) if proof else None, protocol)
            run = replace(run, forecast_sha=forecast_sha, sidecar_sha=sidecar_sha)
        runs[key] = run
        if run.forecasts == reference:
            default = key
    if default is None:
        raise ValueError("The reference test forecast is absent from the run manifest.")
    if default != ("test_2023", "full", 42) or demo["reference_model"] != "full_seed42":
        raise ValueError("The published reference identity is inconsistent.")
    if version == 3:
        for name in ("forecasts", "attention", "gate", "volatility_only_forecasts", "backtest_summary",
                     "equity_curves", "metrics", "run_manifest"):
            if demo.get(name):
                demo[name] = str(resolve(demo[name]).relative_to(directory))
    demo["format_version"] = version
    return demo, runs, default


DAILY = ["sentiment_pos_mean", "sentiment_neg_mean", "sentiment_neu_mean"]
DECAY = ["sentiment_pos_decay", "sentiment_neg_decay"]
# Required display columns and the columns that identify one archived observation.
TABLES = {
    "split_audit": ("fold split samples first_signal last_signal first_label_realised last_label_realised", "fold split"),
    "metrics": ("fold model split rmse_mean mae_mean r2_mean r2_std within_ticker_r2_mean roc_auc_mean", "fold model split"),
    "all_metrics": ("fold model seed split samples direction_trained accuracy roc_auc rmse mae r2 within_ticker_r2", "fold model seed split"),
    "metrics_by_ticker": ("fold model seed split ticker samples accuracy roc_auc rmse mae r2", "fold model seed split ticker"),
    "paired_seed_differences": ("fold candidate reference seeds mean_delta_rmse std_delta_rmse seeds_with_lower_rmse", "fold candidate reference"),
    "bootstrap_reference_seed": ("fold reference candidate seed delta_rmse ci_low ci_high", "fold reference candidate seed"),
    "backtest_summary": ("fold model seed strategy cost_bps total_return max_drawdown sharpe mean_gross_exposure win_rate", "fold model seed strategy cost_bps"),
    "equity_curves": ("fold model seed strategy date equity drawdown", "fold model seed strategy date"),
}


def read_csv(path, required, expected_sha=None):
    source = path
    if expected_sha:
        contents = path.read_bytes()
        if sha256(contents).hexdigest() != expected_sha:
            raise ValueError("Forecast changed after verification of the published study.")
        source = BytesIO(contents)
    frame = pd.read_csv(source)
    missing = set(required) - set(frame)
    if missing or frame.empty:
        detail = f"missing columns {sorted(missing)}" if missing else "empty table"
        raise ValueError(f"{path.name}: {detail}")
    return frame


def keys(frame, columns):
    if frame[columns].isna().any().any() or frame.duplicated(columns).any():
        raise ValueError(f"Missing or duplicate key in {columns}.")


def dated(frame, column="date"):
    frame[column] = pd.to_datetime(frame[column], format="%Y-%m-%d", errors="raise")
    if frame[column].isna().any():
        raise ValueError(f"Missing {column}.")


def finite(frame, columns):
    for name in columns:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
        if not np.isfinite(frame[name]).all():
            raise ValueError(f"Non-finite value in {name}.")


def stock_keys(frame):
    dated(frame)
    keys(frame, ["ticker", "date"])
    if not frame.ticker.isin(TICKERS).all():
        raise ValueError("Unsupported ticker in the historical panel.")


def market_panel(data_dir):
    market_cols = ["close", "return_1d"]
    sentiment_cols = ["sentiment_news_count", *DAILY, *DECAY]
    fields = ["ticker", "date"]
    market = read_csv(data_dir / "market_features.csv", fields + market_cols)[fields + market_cols].copy()
    sentiment = read_csv(data_dir / "sentiment_features.csv", fields + sentiment_cols)[fields + sentiment_cols].copy()
    for table, columns in ((market, market_cols), (sentiment, sentiment_cols)):
        stock_keys(table)
        finite(table, columns)
    panel = market.merge(sentiment, on=fields, how="outer", validate="1:1")
    if panel.isna().any().any():
        raise ValueError("Stock/date coverage differs between market and sentiment files.")
    count = panel.sentiment_news_count
    if (count < 0).any() or (count % 1 != 0).any():
        raise ValueError("Invalid eligible headline count.")
    scores = panel[DAILY + DECAY]
    if ((scores < 0) | (scores > 1)).any().any() or not np.allclose(
            panel[DAILY].sum(axis=1), (count > 0).astype(float), atol=1e-5):
        raise ValueError("Daily probabilities disagree with eligible news counts or exceed their bounds.")
    return panel.sort_values(fields, ignore_index=True)


def study_table(directory, demo, name):
    required, identity = TABLES[name]
    path = artifact(directory, demo.get(name, name + ".csv"))
    expected = "seed_summary.csv" if name == "metrics" else name + ".csv"
    if path != directory / expected:
        raise ValueError(f"Study table {name} does not point to its declared source.")
    frame = read_csv(path, required.split())
    if "date" in frame:
        dated(frame)
    if "split" in frame and not frame.split.isin({"train", "val", "test"}).all():
        raise ValueError(f"Invalid split in {path.name}.")
    keys(frame, identity.split())
    labels = {"fold", "model", "split", "candidate", "reference", "ticker", "strategy", "date",
              "direction_trained", "r2_std", "first_signal", "last_signal", "first_label_realised", "last_label_realised"}
    finite(frame, [col for col in required.split() if col not in labels])
    if "r2_std" in frame:
        available = frame.r2_std.dropna().astype(float)
        if not np.isfinite(available).all() or (available < 0).any():
            raise ValueError("Invalid seed standard deviation.")
    return frame


def forecast_frame(run, audit):
    optional = ["trend_prob", "trend_true", "trend_pred", "next_return"]
    frame = read_csv(run.forecasts, ["date", "ticker", "vol_pred", "vol_true"], run.forecast_sha)
    stock_keys(frame)
    finite(frame, ["vol_pred", "vol_true", *[c for c in optional if c in frame]])
    if (frame.vol_true < 0).any():
        raise ValueError("Negative realised volatility.")
    if "trend_prob" in frame and not frame.trend_prob.between(0, 1).all():
        raise ValueError("Direction probabilities must lie in [0, 1].")
    for col in ["trend_pred", "trend_true"]:
        if col in frame and not frame[col].isin([0, 1]).all():
            raise ValueError(f"Invalid binary direction field: {col}")
    bounds = audit.loc[audit.fold.eq(run.fold) & audit.split.eq("test")]
    if len(bounds) != 1:
        raise ValueError(f"Missing test-period audit for {run.fold}.")
    row = bounds.iloc[0]
    if len(frame) != row.samples or not frame.date.between(pd.Timestamp(row.first_signal), pd.Timestamp(row.last_signal)).all():
        raise ValueError(f"Forecast dates or sample count disagree with the {run.fold} test audit.")
    if run.version == 2:
        expected = read_json(ROOT / "app/review_v2_integrity.json")["forecasts"].get(f"{run.fold}/{run.model}/{run.seed}")
        if expected is None or any(expected.get(k) != v for k, v in forecast_digests(frame).items()):
            raise ValueError("Forecast keys or values differ from the published test run.")
    return frame


def forecast_digests(frame):
    """Bind core values and any available direction columns to their native observations."""
    core = frame[["date", "ticker", "vol_pred", "vol_true"]].copy()
    core["date"] = pd.to_datetime(core.date).dt.strftime("%Y-%m-%d")
    columns = {"core": core}
    for name in ("trend_prob", "trend_true", "trend_pred", "next_return"):
        if name in frame:
            columns[name] = frame[[name]].astype(float)
    return {name: sha256(table.to_csv(index=False, header=False, float_format="%.10f",
                                      lineterminator="\n").encode()).hexdigest()
            for name, table in columns.items()}


def direction_available(run, metric, frame):
    """Only a jointly trained run with corroborating metadata can show a probability."""
    return (run.model in {"mlp", "full", "market_only", "no_decay", "no_attention"}
            and run.direction_source == "model" and str(metric.direction_trained).lower() == "true"
            and (run.version != 3 or run.provenance == "learned_probability"
                 and getattr(metric, "direction_provenance", None) == run.provenance)
            and {"trend_prob", "trend_pred", "trend_true"}.issubset(frame))


def period_rows(frame, fold):
    rows = frame.loc[frame.fold.eq(fold)]
    if rows.empty:
        raise ValueError(f"No archived rows for {fold}.")
    return rows


def direction_note(run, frame, metric=None):
    """Interpret verified control definitions conservatively for revision a19484a."""
    unavailable = "Direction interpretation is unavailable for this run."
    if run.version == 3 and (run.provenance != PRODUCERS.get(run.model)
                             or getattr(metric, "direction_provenance", None) != run.provenance
                             or str(getattr(metric, "direction_trained", None)).lower() != "false"):
        return unavailable
    if "trend_prob" not in frame or run.direction_source not in {"training_prior", "always_up"}:
        return "Direction interpretation is unavailable for this run."
    probs = frame.trend_prob
    if run.model == "always_up_historical_vol" and probs.eq(1).all():
        return "Direction control: always up (fixed output 1.0)."
    if run.model == "train_ticker_mean" and frame.groupby("ticker").trend_prob.nunique().eq(1).all():
        return "Direction control: stock-specific training up-rate. The value stays fixed within each stock."
    if run.model in {"volatility_only", "train_prior_mean", "ridge_vol_history"} and probs.nunique() == 1:
        return f"Training-period up-rate: {probs.iloc[0]:.1%}. This run uses a constant direction reference."
    return "Direction interpretation is unavailable for this run."
