"""Historical data contracts and user journeys. Artificial files live only in tmp_path."""
import json
import sys
from pathlib import Path
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.archive import (CORRECTED, ROOT, Run, archive_dir, artifact, catalog, direction_available,
                         forecast_frame, market_panel, period_rows, study_table)


@pytest.fixture
def small_run(tmp_path):
    path = tmp_path / "forecast.csv"
    data = pd.DataFrame({"date": ["2023-01-03", "2023-01-04"], "ticker": ["AAPL"] * 2,
                         "vol_pred": [.25, .3], "vol_true": [.2, .35]})
    data.to_csv(path, index=False)
    run = Run("test_2023", "full", 42, path, "model")
    audit = pd.DataFrame([dict(fold=run.fold, split="test", samples=2, first_signal="2023-01-03",
                               last_signal="2023-01-04")])
    return run, data, audit


def test_relocated_archive_and_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert archive_dir() == ROOT / CORRECTED
    monkeypatch.setenv("FINSENSE_ARCHIVE", str(tmp_path))
    assert archive_dir() == tmp_path
    assert artifact(tmp_path, CORRECTED / "test_2023" / "pred.csv") == tmp_path / "test_2023/pred.csv"
    for path in ["../out.csv", "results/member4/robustness/data.csv", "/outside.csv"]:
        with pytest.raises(ValueError):
            artifact(tmp_path, path)


def test_manifest_identity_and_default(tmp_path):
    demo, runs, default = catalog(ROOT / CORRECTED)
    assert default == ("test_2023", "full", 42)
    assert runs[default].forecasts == ROOT / demo["forecasts"]
    assert len(runs) == 66
    (tmp_path / "demo_manifest.json").write_text(json.dumps(demo))
    manifest = json.loads((ROOT / demo["run_manifest"]).read_text())
    row = next(r for r in manifest["runs"] if r["forecasts"] == demo["forecasts"])
    manifest["runs"] = [row]
    manifest_path = tmp_path / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    assert list(catalog(tmp_path)[1]) == [default]  # Absent model/fold combinations never become selectors.
    with pytest.raises(ValueError, match="No archived rows"):
        period_rows(pd.DataFrame({"fold": ["test_2023"]}), "test_2022")
    for field, value in [("model", "mlp"), ("seed", 17), ("fold", "test_2022"),
                         ("feature_policy", "legacy_v1"), ("split", "training")]:
        manifest["runs"] = [{**row, field: value}]
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError):
            catalog(tmp_path)
    manifest["runs"] = [{**row, "forecasts": row["forecasts"].replace("_seed42_", "_seed17_")}]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="forecast path"):
        catalog(tmp_path)
    manifest["runs"] = []
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="reference test forecast"):
        catalog(tmp_path)


def test_optional_direction_and_missing_file(small_run):
    run, _, audit = small_run
    frame = forecast_frame(run, audit)
    assert list(frame.columns) == ["date", "ticker", "vol_pred", "vol_true"]
    assert not direction_available(run, SimpleNamespace(direction_trained=True), frame)
    run.forecasts.unlink()
    with pytest.raises(FileNotFoundError):
        forecast_frame(run, audit)


@pytest.mark.parametrize("fault", ["column", "duplicate", "date", "ticker", "count", "period", "nan", "prob", "class"])
def test_forecast_validation(small_run, fault):
    run, data, audit = small_run
    if fault == "column":
        data = data.drop(columns="vol_true")
    elif fault == "duplicate":
        data.loc[1, "date"] = data.date[0]
    elif fault == "date":
        data.loc[1, "date"] = "2023-13-01"
    elif fault == "ticker":
        data.loc[0, "ticker"] = "SPY"
    elif fault == "count":
        audit.loc[0, "samples"] = 3
    elif fault == "period":
        data.loc[0, "date"] = "2022-12-30"
    elif fault == "nan":
        data.loc[0, "vol_pred"] = np.inf
    elif fault == "prob":
        data["trend_prob"] = 1.5
    else:
        data["trend_true"] = -1
    data.to_csv(run.forecasts, index=False)
    with pytest.raises(ValueError):
        forecast_frame(run, audit)


def test_ambiguous_direction_hidden(small_run):
    run, frame, _ = small_run
    frame = frame.assign(trend_prob=.51, trend_pred=1, trend_true=0)
    trained = SimpleNamespace(direction_trained=True)
    assert direction_available(run, trained, frame)
    assert not direction_available(replace(run, direction_source="unconfirmed"), trained, frame)
    assert not direction_available(replace(run, model="always_up_historical_vol"), trained, frame)
    assert not direction_available(replace(run, model="volatility_only"), trained, frame)
    assert not direction_available(run, SimpleNamespace(direction_trained=False), frame)


def test_all_archived_test_files_match_reported_metrics():
    directory = ROOT / CORRECTED
    demo, runs, _ = catalog(directory)
    audit = study_table(directory, demo, "split_audit")
    scores = study_table(directory, demo, "all_metrics").query("split == 'test'").set_index(["fold", "model", "seed"])
    assert set(scores.index) == set(runs)
    for key, run in runs.items():
        frame = forecast_frame(run, audit)
        err = frame.vol_pred - frame.vol_true
        assert np.sqrt((err ** 2).mean()) == pytest.approx(scores.loc[key, "rmse"], abs=1e-8)
        assert err.abs().mean() == pytest.approx(scores.loc[key, "mae"], abs=1e-8)
    summary = study_table(directory, demo, "metrics").query("model=='full' and split=='test'").sort_values("fold")
    np.testing.assert_allclose(summary.r2_mean, [.26398, .28666, .18243], atol=.00001)
    np.testing.assert_allclose(summary.within_ticker_r2_mean, [-.08696, .01142, -.15951], atol=.00001)
    reference = forecast_frame(runs["test_2023", "full", 42], audit)
    assert len(reference) == 1010 and reference.date.max() == pd.Timestamp("2023-10-20")


def test_no_news_keeps_decay_state():
    panel = market_panel(ROOT / "data/processed")
    assert len(panel) == 7230
    quiet = panel[panel.sentiment_news_count.eq(0)]
    assert (quiet[["sentiment_pos_mean", "sentiment_neg_mean", "sentiment_neu_mean"]] == 0).all().all()
    assert quiet.sentiment_pos_decay.gt(0).any()


def open_app():
    return AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=30).run()


def clean(app):
    assert not app.exception and not app.error


def select_page(app, name):
    app.sidebar.radio[0].set_value(name).run()
    clean(app)


def select(app, label, value):
    next(w for w in app.selectbox if w.label == label).set_value(value).run()
    clean(app)


def test_pages_and_negative_scores():
    app = open_app()
    clean(app)
    assert app.metric[2].value == "3,475"
    for page in app.sidebar.radio[0].options:
        select_page(app, page)
    assert app.metric[0].value == "42.1%" and app.metric[2].value == "4"
    select_page(app, "Evaluation")
    assert app.dataframe[0].value["Within-stock R²"].min() < 0
    next(w for w in app.radio if w.label == "Comparison").set_value("Individual runs").run()
    clean(app)
    assert set(app.dataframe[0].value["Seed"]) == {0, 17, 42, 123}
    select_page(app, "Ablations")
    for label in ("market_only", "no_decay", "no_attention", "volatility_only"):
        select(app, "Compare the full model with", label)
        assert len(app.dataframe[0].value) == 3


def test_stock_date_model_seed_controls_and_units():
    app = open_app()
    select_page(app, "Forecasts")
    select(app, "Test period", "test_2022")
    select(app, "Model", "no_attention")
    select(app, "Run", 17)
    select(app, "Stock", "AAPL")
    select(app, "Forecast origin", "2022-03-08")
    _, runs, _ = catalog(ROOT / CORRECTED)
    frame = pd.read_csv(runs["test_2022", "no_attention", 17].forecasts)
    row = frame.query("ticker=='AAPL' and date=='2022-03-08'").iloc[0]
    assert app.metric[0].value == f"{row.vol_pred:.1%}"
    assert app.metric[2].value == f"{100*(row.vol_true-row.vol_pred):+.1f} pp"
    assert "trend_pred" in app.dataframe[0].value
    for model, label in [("volatility_only", "Training-period up-rate"), ("always_up_historical_vol", "always up")]:
        select(app, "Model", model)
        assert label in app.info[0].value


def test_market_range_and_empty_selections():
    app = open_app()
    select_page(app, "Market & sentiment")
    select(app, "Stock", "TSLA")
    app.date_input[0].set_value((date(2023, 6, 3), date(2023, 6, 4))).run()
    clean(app)
    assert "no trading sessions" in app.info[0].value
    app.date_input[0].set_value((date(2023, 6, 5), date(2023, 6, 6))).run()
    clean(app)
    assert len(app.dataframe[0].value) == 2
    app.multiselect[0].set_value([]).run()
    clean(app)
    assert "at least one sentiment" in app.info[0].value


def test_portfolio_cost_and_missing_curve():
    app = open_app()
    select_page(app, "Portfolio")
    assert len(app.get("vega_lite_chart")) == 1
    next(w for w in app.radio if w.label == "Daily path").set_value("Drawdown").run()
    clean(app)
    assert len(app.dataframe[0].value) == 3
    select(app, "One-way cost (bps)", 25)
    assert not app.get("vega_lite_chart") and len(app.dataframe[0].value) == 3
    select(app, "One-way cost (bps)", 10)
    select(app, "Run", 123)
    assert not app.get("vega_lite_chart") and len(app.dataframe[0].value) == 3
    app.multiselect[0].set_value([]).run()
    assert "Select one or more" in app.info[0].value


def test_missing_archive_error(tmp_path, monkeypatch):
    monkeypatch.setenv("FINSENSE_ARCHIVE", str(tmp_path))
    app = open_app()
    assert not app.exception
    assert "demo_manifest.json" in app.error[0].value


def test_offline_startup_without_training_imports(tmp_path):
    import os
    import subprocess

    program = """
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
def offline(event, args):
    if event == "socket.connect":
        raise AssertionError("External connection during historical startup")
    if event == "open" and isinstance(args[0], str):
        path = Path(args[0])
        if path.suffix in {".pt", ".pth"} or "checkpoints" in path.parts:
            raise AssertionError(f"Unexpected model artifact: {path}")
sys.addaudithook(offline)
app = AppTest.from_file(sys.argv[1], default_timeout=30).run()
for page in app.sidebar.radio[0].options:
    app.sidebar.radio[0].set_value(page).run()
    assert not app.error and not app.exception, page
assert "torch" not in sys.modules and "transformers" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", program, str(ROOT / "app/streamlit_app.py")],
                   cwd=tmp_path, check=True, capture_output=True, text=True, timeout=90,
                   env={**os.environ, "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"})


def test_replay_with_missing_optional_artifacts(tmp_path, monkeypatch):
    """A portable archive can serve forecasts and summary metrics using CSVs alone."""
    import shutil

    directory = ROOT / CORRECTED
    demo, runs, default = catalog(directory)
    ref = runs[default].forecasts
    for source in [directory / "demo_manifest.json", directory / "run_manifest.json", directory / "all_metrics.csv",
                   directory / "split_audit.csv", directory / "backtest_summary.csv", directory / "seed_summary.csv", ref]:
        target = tmp_path / source.relative_to(directory)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    # A copied test fixture can omit direction columns without losing volatility replay.
    copy = artifact(tmp_path, demo["forecasts"])
    pd.read_csv(copy).drop(columns=["trend_prob", "trend_pred"]).to_csv(copy, index=False)
    monkeypatch.setenv("FINSENSE_ARCHIVE", str(tmp_path))
    app = open_app()
    select_page(app, "Forecasts")
    assert app.metric[0].label == "Predicted volatility" and app.info
    select_page(app, "Evaluation")
    assert len(app.dataframe[0].value) == 10 and len(app.info) == 2
    select_page(app, "Portfolio")
    assert len(app.dataframe[0].value) == 3 and app.info


def test_diagnostic_catalog_and_eligible_event():
    from src.visualize_attention import calendar_and_news, entropy, load_diagnostics, window_for
    directory = ROOT / CORRECTED
    demo, runs, default = catalog(directory)
    audit = study_table(directory, demo, "split_audit")
    counts = {}
    for key, run in runs.items():
        frame = forecast_frame(run, audit)
        matrices = load_diagnostics(run, frame)
        channels = tuple(matrices)
        counts[channels] = counts.get(channels, 0) + 1
        if key == default:
            _, window, news = window_for(frame, matrices, *calendar_and_news(), "NVDA", "2023-05-25")
            assert window.date.min() == pd.Timestamp("2023-04-28")
            assert window.eligible_headlines.iloc[-1] == 4
            assert window.gate.iloc[-1] == pytest.approx(.72874, abs=.00001)
            assert entropy(window.attention) == pytest.approx(.974566, abs=.000001)
            assert (news.news_date < news.date).all()
            with pytest.raises(ValueError, match="native row order"):
                load_diagnostics(run, frame.iloc[::-1])
    assert counts == {(): 30, ("attention",): 9, ("attention", "gate"): 27}


def test_legacy_diagnostics_require_published_forecast_values(tmp_path):
    from src.visualize_attention import load_diagnostics
    directory = ROOT / CORRECTED
    demo, runs, default = catalog(directory)
    run = runs[default]
    audit = study_table(directory, demo, "split_audit")
    forecast = tmp_path / run.forecasts.name
    archive = tmp_path / run.attention.name
    archive.write_bytes(run.attention.read_bytes())
    forecast.write_bytes(run.forecasts.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    local = replace(run, forecasts=forecast, attention=archive, gate=archive)
    frame = forecast_frame(local, audit)
    assert set(load_diagnostics(local, frame)) == {"attention", "gate"}
    frame.loc[0, "vol_pred"] += .01
    frame.to_csv(forecast, index=False)
    with pytest.raises(ValueError, match="published test run"):
        forecast_frame(local, audit)
    with pytest.raises(ValueError, match="published diagnostic pair"):
        load_diagnostics(local, frame)


def test_optional_gate_only_and_mispaired_files(tmp_path):
    from src.visualize_attention import load_diagnostics
    frame = pd.DataFrame({"date": pd.to_datetime(["2023-05-25"]), "ticker": ["NVDA"]})
    base = tmp_path / "pred_full_seed42_test.csv"
    path = tmp_path / "pred_full_seed42_test_gate.npz"
    run = Run("test_2023", "full", 42, base, "model", gate=path)
    assert load_diagnostics(run, frame) == {}
    np.savez(path, gate=np.full((1, 20), .6), dates=["2023-05-25"], tickers=["NVDA"])
    assert set(load_diagnostics(run, frame)) == {"gate"}
    np.savez(path, gate=np.zeros((1, 20)), dates=["2023-05-24"], tickers=["NVDA"])
    with pytest.raises(ValueError, match="dates disagree"):
        load_diagnostics(run, frame)
    np.savez(path, gate=np.zeros((1, 20)), dates=np.array(["2023-05-25"], dtype=object), tickers=["NVDA"])
    with pytest.raises(ValueError, match="allow_pickle=False"):
        load_diagnostics(run, frame)


def test_diagnostics_controls_and_missing_channels():
    app = open_app()
    select_page(app, "Model diagnostics")
    assert app.metric[1].value == "68.8%"
    select(app, "Model", "market_only")
    assert app.metric and "gate" not in app.dataframe[1].value.columns
    select(app, "Model", "mlp")
    assert "no available diagnostic" in app.info[0].value


@pytest.mark.parametrize("change", ["ticker_date", "vol_pred", "trend_prob"])
def test_historical_identity_without_attention(tmp_path, change):
    directory = ROOT / CORRECTED
    demo, runs, _ = catalog(directory)
    run = runs["test_2023", "mlp", 42]
    frame = pd.read_csv(run.forecasts)
    if change == "ticker_date":
        frame.loc[0, "date"] = "2023-01-07"
    else:
        frame.loc[0, change] += .013
    path = tmp_path / run.forecasts.name
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="published test run"):
        forecast_frame(replace(run, forecasts=path), study_table(directory, demo, "split_audit"))


@pytest.fixture
def completed_study(tmp_path):
    """Member 4 v3 serialization over two real test CSVs, with fixture receipts."""
    from hashlib import sha256
    import shutil
    directory = ROOT / CORRECTED
    demo = json.loads((directory / "demo_manifest.json").read_text())
    manifest = json.loads((directory / "run_manifest.json").read_text())
    prefix = Path("runs/member4/rehearsal")
    def move_reference(value):
        return str(prefix / Path(value).relative_to(CORRECTED))
    def write(path, obj):
        path.write_text(json.dumps(obj))
    for key, value in demo.items():
        if isinstance(value, str) and value.startswith(str(CORRECTED)):
            demo[key] = move_reference(value)
    write(tmp_path / "demo_manifest.json", demo)
    write(tmp_path / "study_status.json", {"status": "complete"})
    protocol = json.loads((directory / "protocol.json").read_text())
    protocol["protocol_version"] = 1
    write(tmp_path / "protocol.json", protocol)
    manifest.update(format_version=3, direction_provenance_version=1, study_status=str(prefix / "study_status.json"))
    rows = [r for r in manifest["runs"] if r["split"] == "test" and r["fold"] == "test_2023"
            and r["model"] in {"full", "always_up_historical_vol"} and r["seed"] in {0, 42}]
    manifest["runs"] = rows
    for row in rows:
        neural = row["model"] == "full"
        src = ROOT / row["forecasts"]
        file = tmp_path / src.relative_to(directory)
        file.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, file)
        row.update(forecasts=move_reference(row["forecasts"]), maturity_policy="processed_v1",
                   direction_provenance="learned_probability" if neural else "always_up",
                   direction_source="model" if neural else "always_up")
        if neural:
            tag = "full_seed42"
            source = ROOT / row["gate_arrays"]
            sidecar = file.with_name(file.stem + "_attention.npz")
            with np.load(source, allow_pickle=False) as z:
                matrix = z["gate"]
            frame = pd.read_csv(src)
            np.savez(sidecar, gate=matrix, dates=frame.date.to_numpy(dtype=str), tickers=frame.ticker.to_numpy(dtype=str))
            row.update(attention_arrays=None, gate_arrays=move_reference(row["gate_arrays"]))
            receipt = file.with_name(file.stem + "_provenance.json")
            row["artifact_provenance"] = str(prefix / receipt.relative_to(tmp_path))
            meta = file.parent / (tag + "_metrics.json")
            write(meta, {"model": "finsense_vol", "task": "joint"})
            checkpoint = sha256(b"fixture checkpoint identity").hexdigest()
            write(file.parent / (tag + "_run_status.json"), dict(status="complete", phase="complete", tag=tag,
                                                                 checkpoint_sha256=checkpoint))
            write(receipt, dict(status="complete", format_version=1,
                identity=dict(seed=42, split="test", training_objective="joint", checkpoint_sha256=checkpoint,
                    maturity_policy="processed_v1", feature_policy="eligible_news_v2",
                    training_metrics_sha256=sha256(meta.read_bytes()).hexdigest(),
                    context=dict(fold=row["fold"], configuration=next(c for c in protocol["configs"] if c["name"] == "full"),
                                 protocol=protocol)),
                artifacts=dict(forecast_sha256=sha256(file.read_bytes()).hexdigest(),
                               sidecar_sha256=sha256(sidecar.read_bytes()).hexdigest())))
    write(tmp_path / "run_manifest.json", manifest)
    shutil.copyfile(directory / "split_audit.csv", tmp_path / "split_audit.csv")
    return tmp_path


def test_completed_study_gate_and_direction(completed_study):
    from src.visualize_attention import load_diagnostics
    from app.archive import direction_note
    demo, runs, key = catalog(completed_study)
    audit = study_table(completed_study, demo, "split_audit")
    run = runs[key]
    frame = forecast_frame(run, audit)
    assert list(load_diagnostics(run, frame)) == ["gate"]
    assert direction_available(run, SimpleNamespace(direction_trained=True, direction_provenance="learned_probability"), frame)
    assert not direction_available(run, SimpleNamespace(direction_trained=True, direction_provenance="always_up"), frame)
    control = runs["test_2023", "always_up_historical_vol", 0]
    assert "always up" in direction_note(control, forecast_frame(control, audit),
                                         SimpleNamespace(direction_trained=False, direction_provenance="always_up"))


@pytest.mark.parametrize("change", ["study", "run", "forecast", "gate", "receipt", "source", "maturity", "protocol"])
def test_completed_study_rejects_inconsistent_evidence(completed_study, change):
    root = completed_study
    folder = root / "test_2023"
    if change == "study":
        (root / "study_status.json").write_text('{"status":"running"}')
    elif change == "run":
        (folder / "full_seed42_run_status.json").write_text('{"status":"failed"}')
    elif change in {"forecast", "gate"}:
        path = folder / ("pred_full_seed42_test.csv" if change == "forecast" else "pred_full_seed42_test_attention.npz")
        with path.open("ab") as f:
            f.write(b" ")
    elif change == "receipt":
        (folder / "pred_full_seed42_test_provenance.json").unlink()
    elif change == "protocol":
        obj = json.loads((root / "protocol.json").read_text())
        obj["input_hashes"]["market_features.csv"] = "mismatch"
        (root / "protocol.json").write_text(json.dumps(obj))
    else:
        path = root / "run_manifest.json"
        obj = json.loads(path.read_text())
        row = next(r for r in obj["runs"] if r["model"] == "full")
        row["direction_provenance" if change == "source" else "maturity_policy"] = "incompatible"
        path.write_text(json.dumps(obj))
    with pytest.raises((ValueError, FileNotFoundError)):
        catalog(root)


def test_changed_after_catalog_read(completed_study):
    from src.visualize_attention import load_diagnostics
    demo, runs, default = catalog(completed_study)
    run = runs[default]
    audit = study_table(completed_study, demo, "split_audit")
    frame = forecast_frame(run, audit)
    with run.forecasts.open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="changed after verification"):
        forecast_frame(run, audit)
    with run.gate.open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="changed after verification"):
        load_diagnostics(run, frame)
