"""Exercise the dashboard with the integrated Member 3 and Member 4 producers."""

from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import pytest

from app.archive import ROOT, catalog, forecast_frame, study_table
from src.visualize_attention import calendar_and_news, load_diagnostics, window_for


@pytest.mark.skipif(
    not (ROOT / "src/evaluation_artifacts.py").is_file(),
    reason="The checkpoint receipt producer is available on the integrated Member 4 branch.",
)
@pytest.mark.parametrize("channels", [("attention", "gate"), ("attention",), ("gate",), ()],
                         ids=["native-export", "attention-only", "gate-only", "absent"])
def test_real_export_receipt_manifest_and_dashboard(tmp_path, monkeypatch, channels):
    """Use an untrained checkpoint for transport only. Publish solely under tmp_path."""
    from sklearn.metrics import r2_score
    from streamlit.testing.v1 import AppTest
    import torch
    import inference
    import run_robustness as runner
    from dataset import build_datasets
    from evaluation_artifacts import ensure_neural_run, initialize_or_validate_study, sha256_file, write_json
    from models import build_model
    from train import parse_args, save_checkpoint

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    out = tmp_path / "runs" / "transport"
    out.mkdir(parents=True)
    data = ROOT / "data/processed"
    archived = ROOT / "results/member4/review_v2/robustness"
    fold, tag, policy = "test_2023", "full_seed42", "eligible_news_v2"
    config = next(c for c in runner.CONFIGS if c["name"] == "full")
    protocol = initialize_or_validate_study(out, dict(
        protocol_version=1, configs=[config], feature_policy=policy, retrospective=True,
        input_hashes={p.name: sha256_file(p) for p in data.glob("*.csv")},
    ), resume=False)
    folder = out / fold
    folder.mkdir()
    args = parse_args(["--model", config["model"], "--hidden", "8", "--seed", "42",
                       "--tag", tag, "--test-end", "2023-12-31", "--device", "cpu"])
    bundle = build_datasets(data, test_end=args.test_end, feature_policy=policy)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed)
        model = build_model(args.model, len(bundle.meta["market_features"]),
                            len(bundle.meta["sentiment_features"]), args.seq_len,
                            hidden=args.hidden, dropout=args.dropout)
    checkpoint = out / "checkpoints" / fold / f"{tag}.pt"
    save_checkpoint(checkpoint, model, args, bundle, {})

    def read_checkpoint(path):
        return torch.load(path, map_location="cpu", weights_only=False)

    write_json(folder / f"{tag}_metrics.json", dict(model=args.model, config=read_checkpoint(checkpoint)["config"],
               dataset=bundle.meta, train_args=vars(args)), study_root=out)
    expected = {split: pd.DataFrame([(s.date, s.ticker) for s in getattr(bundle, split).samples],
                                    columns=["date", "ticker"]) for split in ("val", "test")}

    def export(command):
        inference.main([*command, "--device", "cpu"])
        if channels == ("attention", "gate"):
            return
        # Consumer-only fixtures use a subset of the genuine values before receipting.
        # The native-export case reads the unmodified producer output.
        forecast = Path(command[command.index("--out") + 1])
        path = forecast.with_name(forecast.stem + "_attention.npz")
        if not channels:
            path.unlink()
            return
        with np.load(path, allow_pickle=False) as arrays:
            kept = {key: arrays[key] for key in ("dates", "tickers", *channels)}
        np.savez_compressed(path, **kept)

    _, forecasts = ensure_neural_run(
        folder=folder, checkpoint=checkpoint, tag=tag, command=[], expected_args=vars(args),
        expected_keys=expected, context=dict(protocol=protocol, fold=fold, configuration=config),
        resume=True, train_fn=lambda _: pytest.fail("Transport checks must never train"),
        inference_fn=export,
        checkpoint_payload_fn=read_checkpoint, study_root=out,
    )
    rows = [dict(fold=fold, model="full", seed=42, split=split, direction_trained=True,
                 r2=r2_score(frame.vol_true, frame.vol_pred)) for split, frame in forecasts.items()]
    runner.write_run_manifest(out, pd.DataFrame(rows), policy)
    rel = out.relative_to(tmp_path)
    write_json(out / "demo_manifest.json", dict(reference_model=tag, feature_policy=policy,
               run_manifest=str(rel / "run_manifest.json"),
               forecasts=str(rel / fold / f"pred_{tag}_test.csv")), study_root=out)
    write_json(out / "study_status.json", {"status": "complete"}, study_root=out)

    copyfile(archived / "split_audit.csv", out / "split_audit.csv")
    _, runs, key = catalog(out)
    run = runs[key]
    audit = study_table(out, {}, "split_audit")
    frame = forecast_frame(run, audit)
    assert (key, run.version, run.provenance) == ((fold, "full", 42), 3, "learned_probability")
    assert len(frame) == 1010
    matrices = load_diagnostics(run, frame)
    assert set(matrices) == set(channels)
    monkeypatch.setenv("FINSENSE_ARCHIVE", str(out))
    app = AppTest.from_string(
        "from app.archive import archive_dir, catalog\n"
        "from app.views import diagnostics\n"
        "d = archive_dir()\ndemo, runs, selected = catalog(d)\n"
        "diagnostics(d, demo, runs[selected])", default_timeout=30,
    ).run()
    assert not app.exception and not app.error
    if not channels:
        assert "no available diagnostic arrays" in app.info[0].value
        return
    assert app.metric[1].value == "68.8%" and app.metric[2].value == "4"
    displayed = app.dataframe[1].value
    assert set(channels) == {"attention", "gate"}.intersection(displayed.columns)
    with np.load(run.attention or run.gate, allow_pickle=False) as arrays:
        for name, values in (("dates", frame.date.dt.strftime("%Y-%m-%d")), ("tickers", frame.ticker)):
            assert arrays[name].dtype.kind == "U"
            np.testing.assert_array_equal(arrays[name], values)
        if "attention" in channels:
            np.testing.assert_array_equal(matrices["attention"], arrays["attention"])
        if "gate" in channels:
            gate = arrays["gate"]
            np.testing.assert_array_equal(matrices["gate"], gate.mean(axis=2) if gate.ndim == 3 else gate)
    row, window, _ = window_for(frame, matrices, *calendar_and_news(), "NVDA", "2023-05-25")
    assert len(window) == 20 and window.date.iloc[-1] == row.date
    assert app.metric[0].value == f"{row.vol_pred:.1%}"
    np.testing.assert_array_equal(window.date, displayed.date)
    for name in channels:
        np.testing.assert_array_equal(window[name], matrices[name][row.name])
        np.testing.assert_array_equal(window[name], displayed[name])
