"""Regression tests for the inference interface used by Members 4 and 5."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from dataset import (
    FEATURE_POLICIES,
    SENTIMENT_FEATURES,
    build_datasets,
    market_feature_columns,
)
from inference import (
    collect_predictions,
    main as inference_main,
    resolve_maturity_policy,
    validate_inference_contract,
)
from models import build_model

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "processed"
SEQ_LEN = 12


@pytest.fixture(scope="module")
def bundle():
    return build_datasets(DATA_DIR, seq_len=SEQ_LEN)


@pytest.fixture(scope="module")
def tiny_model(bundle):
    return build_model(
        "finsense_vol",
        n_market=len(bundle.meta["market_features"]),
        n_sentiment=len(bundle.meta["sentiment_features"]),
        seq_len=SEQ_LEN,
        hidden=8,
        dropout=0.0,
    )


def test_inference_reports_original_units(bundle, tiny_model):
    """Predictions and truth must both be in original volatility units.

    A previous version leaked the standardised target into ``vol_true`` while
    returning un-standardised predictions, which silently produced R2 < 0.
    """
    loader = DataLoader(bundle.test, batch_size=128, shuffle=False)
    result = collect_predictions(tiny_model, loader, bundle.scaler, torch.device("cpu"))
    frame = result["frame"]

    ends = np.array([s.end for s in bundle.test.samples])
    np.testing.assert_allclose(
        frame["vol_true"].to_numpy(), bundle.test.raw_vol[ends], rtol=1e-5, atol=1e-6
    )


def test_inference_row_order_matches_dataset(bundle, tiny_model):
    loader = DataLoader(bundle.test, batch_size=64, shuffle=False)
    result = collect_predictions(tiny_model, loader, bundle.scaler, torch.device("cpu"))
    frame = result["frame"]

    expected_dates = bundle.test.dates[[s.end for s in bundle.test.samples]]
    assert (frame["date"].to_numpy() == expected_dates).all()

    expected_tickers = bundle.test.tickers[[s.end for s in bundle.test.samples]]
    assert (frame["ticker"].to_numpy() == expected_tickers).all()


def test_attention_matrix_is_aligned_with_predictions(bundle, tiny_model):
    loader = DataLoader(bundle.test, batch_size=64, shuffle=False)
    result = collect_predictions(tiny_model, loader, bundle.scaler, torch.device("cpu"))
    attention = result["attention"]
    frame = result["frame"]

    assert attention is not None
    assert attention.shape == (len(frame), SEQ_LEN)
    assert np.allclose(attention.sum(axis=1), 1.0, atol=1e-5)


def test_probabilities_are_valid(bundle, tiny_model):
    loader = DataLoader(bundle.test, batch_size=256, shuffle=False)
    result = collect_predictions(tiny_model, loader, bundle.scaler, torch.device("cpu"))
    frame = result["frame"]

    prob = frame["trend_prob"].to_numpy()
    assert ((prob >= 0) & (prob <= 1)).all()
    assert np.isfinite(frame["vol_pred"].to_numpy()).all()
    assert (frame["vol_pred"].to_numpy() > 0).all()


# --------------------------------------------------------------------------- #
# Checkpoint input-contract validation (R02)
# --------------------------------------------------------------------------- #

_BUNDLE_CACHE: dict = {}


def _bundle(feature_policy: str = "eligible_news_v2", use_sentiment: bool = True,
            use_decay: bool = True):
    key = (feature_policy, use_sentiment, use_decay)
    if key not in _BUNDLE_CACHE:
        _BUNDLE_CACHE[key] = build_datasets(
            DATA_DIR,
            seq_len=SEQ_LEN,
            feature_policy=feature_policy,
            use_sentiment=use_sentiment,
            use_decay=use_decay,
        )
    return _BUNDLE_CACHE[key]


def make_payload(feature_policy: str = "eligible_news_v2", use_sentiment: bool = True,
                 use_decay: bool = True) -> dict:
    """Build a checkpoint-shaped payload without training a model."""
    bundle = _bundle(feature_policy, use_sentiment, use_decay)
    meta = copy.deepcopy(bundle.meta)
    return {
        "model_name": "finsense_vol",
        "state_dict": {},
        "config": {
            "n_market": len(meta["market_features"]),
            "n_sentiment": len(meta["sentiment_features"]),
            "seq_len": SEQ_LEN,
            "hidden": 8,
            "dropout": 0.0,
            "fusion": "gated" if use_sentiment else "market_only",
            "attention": True,
        },
        "scaler": copy.deepcopy(bundle.scaler.to_dict()),
        "meta": meta,
        "train_args": {"feature_policy": feature_policy, "use_decay": use_decay},
    }


def test_contract_accepts_correct_multimodal_checkpoint():
    payload = make_payload()
    policy, use_sentiment, use_decay, scaler = validate_inference_contract(payload)

    assert policy == "eligible_news_v2"
    assert use_sentiment is True
    assert use_decay is True
    assert scaler.market_mean.shape == (len(market_feature_columns(policy, True)),)
    assert scaler.sentiment_mean.shape == (len(SENTIMENT_FEATURES),)


def test_contract_accepts_correct_strict_market_only_checkpoint():
    payload = make_payload(use_sentiment=False)
    policy, use_sentiment, _, scaler = validate_inference_contract(payload)

    assert use_sentiment is False
    assert len(market_feature_columns(policy, False)) == 22
    assert payload["meta"]["sentiment_features"] == []
    assert scaler.sentiment_mean is None


def test_contract_accepts_no_decay_checkpoint():
    payload = make_payload(use_decay=False)
    _, _, use_decay, _ = validate_inference_contract(payload)
    assert use_decay is False


def test_contract_rejects_reversed_market_features():
    payload = make_payload()
    payload["meta"]["market_features"] = list(reversed(payload["meta"]["market_features"]))
    with pytest.raises(ValueError, match="market feature"):
        validate_inference_contract(payload)


def test_contract_rejects_reversed_sentiment_features():
    payload = make_payload()
    payload["meta"]["sentiment_features"] = list(reversed(SENTIMENT_FEATURES))
    with pytest.raises(ValueError, match="sentiment feature"):
        validate_inference_contract(payload)


def test_contract_rejects_wrong_feature_name_with_correct_count():
    payload = make_payload()
    market = list(payload["meta"]["market_features"])
    market[-1] = "renamed_feature"
    payload["meta"]["market_features"] = market
    with pytest.raises(ValueError, match="market feature"):
        validate_inference_contract(payload)


def test_contract_rejects_model_input_dimension_mismatch():
    payload = make_payload()
    payload["config"]["n_market"] = payload["config"]["n_market"] + 1
    with pytest.raises(ValueError, match="dimensions"):
        validate_inference_contract(payload)


def test_contract_rejects_scaler_dimension_mismatch():
    payload = make_payload()
    payload["scaler"]["market_mean"] = payload["scaler"]["market_mean"][:-1]
    with pytest.raises(ValueError, match="market scaler"):
        validate_inference_contract(payload)


def test_contract_rejects_nonfinite_scaler_values():
    payload = make_payload()
    payload["scaler"]["market_mean"][0] = float("nan")
    with pytest.raises(ValueError, match="market scaler"):
        validate_inference_contract(payload)


def test_contract_rejects_nonpositive_scaler_scale():
    payload = make_payload()
    payload["scaler"]["market_scale"][0] = 0.0
    with pytest.raises(ValueError, match="market scaler"):
        validate_inference_contract(payload)

    negative = make_payload()
    negative["scaler"]["sentiment_scale"][0] = -1.0
    with pytest.raises(ValueError, match="sentiment scaler"):
        validate_inference_contract(negative)


def test_contract_rejects_invalid_target_scaler():
    payload = make_payload()
    payload["scaler"]["target_scale"] = 0.0
    with pytest.raises(ValueError, match="target scaler"):
        validate_inference_contract(payload)


def test_contract_rejects_inconsistent_feature_policy_metadata():
    payload = make_payload()
    payload["train_args"]["feature_policy"] = "legacy_v1"
    with pytest.raises(ValueError, match="feature policy"):
        validate_inference_contract(payload)


def test_contract_rejects_inconsistent_decay_metadata():
    payload = make_payload()
    payload["train_args"]["use_decay"] = False
    with pytest.raises(ValueError, match="decay configuration"):
        validate_inference_contract(payload)


def test_contract_rejects_versioned_checkpoint_without_decay_setting():
    payload = make_payload()
    del payload["meta"]["use_decay"]
    with pytest.raises(ValueError, match="decay setting"):
        validate_inference_contract(payload)


def test_contract_rejects_unknown_feature_policy():
    payload = make_payload()
    payload["meta"]["feature_policy"] = "mystery_v9"
    with pytest.raises(ValueError, match="feature policy"):
        validate_inference_contract(payload)


def test_contract_accepts_compatible_legacy_checkpoint():
    payload = make_payload(feature_policy="legacy_v1")
    # Genuine Member 3 checkpoints carry neither a policy nor a decay field.
    payload["meta"].pop("feature_policy", None)
    payload["meta"].pop("use_decay", None)
    payload["meta"].pop("news_count_source", None)
    payload["train_args"] = {}

    policy, use_sentiment, use_decay, _ = validate_inference_contract(payload)
    assert policy == "legacy_v1"
    assert use_sentiment is True
    assert use_decay is True
    assert len(market_feature_columns("legacy_v1", True)) == 23


def test_contract_accepts_legacy_market_only_with_unused_sentiment_metadata():
    """Historical contracts may list sentiment inputs the architecture ignores."""
    payload = make_payload(feature_policy="legacy_v1")
    payload["config"]["n_sentiment"] = 0
    payload["meta"].pop("feature_policy", None)
    payload["meta"].pop("use_decay", None)
    payload["meta"]["use_sentiment"] = False
    payload["meta"]["sentiment_features"] = list(SENTIMENT_FEATURES)
    payload["scaler"]["sentiment_mean"] = None
    payload["scaler"]["sentiment_scale"] = None

    policy, use_sentiment, _, _ = validate_inference_contract(payload)
    assert policy == "legacy_v1"
    assert use_sentiment is False


def test_contract_rejects_incompatible_legacy_checkpoint():
    payload = make_payload(feature_policy="legacy_v1")
    payload["meta"].pop("feature_policy", None)
    payload["meta"].pop("use_decay", None)
    payload["train_args"] = {}
    payload["meta"]["market_features"] = list(
        market_feature_columns("eligible_news_v2", True)
    )
    with pytest.raises(ValueError, match="market feature"):
        validate_inference_contract(payload)


def test_invalid_checkpoint_fails_before_writing_predictions(tmp_path, monkeypatch):
    payload = make_payload()
    payload["meta"]["sentiment_features"] = list(reversed(SENTIMENT_FEATURES))

    monkeypatch.setattr(
        "inference.load_checkpoint", lambda path, device: (torch.nn.Identity(), payload)
    )
    out = tmp_path / "pred_should_not_exist.csv"

    with pytest.raises(ValueError, match="sentiment feature"):
        inference_main([
            "--ckpt", str(tmp_path / "bad.pt"),
            "--split", "test",
            "--out", str(out),
        ])

    assert not out.exists()


# --------------------------------------------------------------------------- #
# V3 Fix C — contradictory maturity metadata
# --------------------------------------------------------------------------- #


def maturity_payload(
    meta_policy: object = "sentinel-unset",
    args_policy: object = "sentinel-unset",
) -> dict:
    payload = make_payload()
    payload["meta"].pop("maturity_policy", None)
    payload["train_args"].pop("maturity_policy", None)
    if meta_policy != "sentinel-unset":
        payload["meta"]["maturity_policy"] = meta_policy
    if args_policy != "sentinel-unset":
        payload["train_args"]["maturity_policy"] = args_policy
    return payload


@pytest.mark.parametrize("policy", ["processed_v1", "raw_calendar_v2"])
def test_maturity_both_fields_agree_is_accepted(policy):
    payload = maturity_payload(policy, policy)
    assert resolve_maturity_policy(payload["meta"], payload["train_args"]) == policy
    validate_inference_contract(payload)


def test_maturity_both_fields_absent_defaults_to_processed_v1():
    payload = maturity_payload()
    assert resolve_maturity_policy(payload["meta"], payload["train_args"]) == "processed_v1"


def test_maturity_contradictory_fields_are_rejected():
    for meta_policy, args_policy in [
        ("processed_v1", "raw_calendar_v2"),
        ("raw_calendar_v2", "processed_v1"),
    ]:
        payload = maturity_payload(meta_policy, args_policy)
        with pytest.raises(ValueError, match="Contradictory checkpoint maturity"):
            resolve_maturity_policy(payload["meta"], payload["train_args"])
        with pytest.raises(ValueError, match="Contradictory checkpoint maturity"):
            validate_inference_contract(payload)


@pytest.mark.parametrize("bad", ["mystery_v9", None, 1, True, ""])
def test_maturity_invalid_values_are_rejected(bad):
    with pytest.raises(ValueError, match="Invalid (checkpoint|training) maturity policy"):
        resolve_maturity_policy({"maturity_policy": bad}, {})
    with pytest.raises(ValueError, match="Invalid (checkpoint|training) maturity policy"):
        resolve_maturity_policy({}, {"maturity_policy": bad})


def test_maturity_single_field_is_accepted_when_valid():
    assert resolve_maturity_policy({"maturity_policy": "raw_calendar_v2"}, {}) == "raw_calendar_v2"
    assert resolve_maturity_policy({}, {"maturity_policy": "processed_v1"}) == "processed_v1"


def test_maturity_is_validated_before_dataset_construction(monkeypatch, tmp_path):
    payload = maturity_payload("processed_v1", "raw_calendar_v2")

    def explode(*args, **kwargs):
        raise AssertionError("dataset construction must not run for an invalid checkpoint")

    monkeypatch.setattr("inference.load_checkpoint", lambda path, device: (torch.nn.Identity(), payload))
    monkeypatch.setattr("inference.build_datasets", explode)

    with pytest.raises(ValueError, match="Contradictory checkpoint maturity"):
        inference_main([
            "--ckpt", str(tmp_path / "bad.pt"),
            "--split", "test",
            "--out", str(tmp_path / "pred.csv"),
        ])


def test_invalid_maturity_creates_no_prediction_or_sidecar_files(monkeypatch, tmp_path):
    payload = maturity_payload("processed_v1", "raw_calendar_v2")
    monkeypatch.setattr("inference.load_checkpoint", lambda path, device: (torch.nn.Identity(), payload))

    out = tmp_path / "pred_invalid.csv"
    attn = tmp_path / "pred_invalid_attention.npz"

    with pytest.raises(ValueError, match="Contradictory checkpoint maturity"):
        inference_main([
            "--ckpt", str(tmp_path / "bad.pt"),
            "--split", "test",
            "--out", str(out),
            "--attn-out", str(attn),
        ])

    assert not out.exists()
    assert not attn.exists()
    assert list(tmp_path.glob("*.csv")) == []
    assert list(tmp_path.glob("*.npz")) == []


# --------------------------------------------------------------------------- #
# Diagnostic sidecar serialization (producer/consumer compatibility)
# --------------------------------------------------------------------------- #


def synthetic_checkpoint(tmp_path: Path, bundle, hidden: int = 8):
    """Build an untrained scratch checkpoint so the exporter can be exercised."""
    n_market = len(bundle.meta["market_features"])
    n_sentiment = len(bundle.meta["sentiment_features"])
    model = build_model(
        "finsense_vol",
        n_market=n_market,
        n_sentiment=n_sentiment,
        seq_len=bundle.seq_len,
        hidden=hidden,
        dropout=0.0,
        fusion="gated",
        attention=True,
    )
    payload = {
        "model_name": "finsense_vol",
        "state_dict": model.state_dict(),
        "config": {
            "n_market": n_market,
            "n_sentiment": n_sentiment,
            "seq_len": bundle.seq_len,
            "hidden": hidden,
            "dropout": 0.0,
            "fusion": "gated",
            "attention": True,
        },
        "scaler": bundle.scaler.to_dict(),
        "meta": copy.deepcopy(bundle.meta),
        "train_args": {
            "feature_policy": bundle.meta["feature_policy"],
            "use_decay": bundle.meta["use_decay"],
        },
    }
    path = tmp_path / "scratch_checkpoint.pt"
    torch.save(payload, path)
    return path, model


def test_diagnostic_export_loads_without_pickle(tmp_path, bundle):
    """Members 4 and 5 read these sidecars with allow_pickle=False."""
    ckpt, _ = synthetic_checkpoint(tmp_path, bundle)
    out = tmp_path / "pred.csv"
    diag = tmp_path / "diag.npz"

    inference_main([
        "--ckpt", str(ckpt), "--split", "test",
        "--out", str(out), "--attn-out", str(diag),
    ])

    with np.load(diag, allow_pickle=False) as data:
        files = set(data.files)
        dates = data["dates"]
        tickers = data["tickers"]
        attention = data["attention"]
        gate = data["gate"]

    assert files == {"attention", "gate", "dates", "tickers"}
    assert dates.dtype.kind == "U", f"dates must be unicode, got {dates.dtype}"
    assert tickers.dtype.kind == "U", f"tickers must be unicode, got {tickers.dtype}"

    frame = pd.read_csv(out)
    np.testing.assert_array_equal(dates, frame["date"].to_numpy())
    np.testing.assert_array_equal(tickers, frame["ticker"].to_numpy())

    assert attention.shape == (len(frame), bundle.seq_len)
    assert gate.shape == (len(frame), bundle.seq_len)
    assert np.allclose(attention.sum(axis=1), 1.0, atol=1e-5)
    assert np.isfinite(attention).all() and np.isfinite(gate).all()


def test_diagnostic_values_match_inference_results(tmp_path, bundle):
    """The exported matrices must be the same values, in the same row order."""
    ckpt, model = synthetic_checkpoint(tmp_path, bundle)
    out = tmp_path / "pred.csv"
    diag = tmp_path / "diag.npz"

    inference_main([
        "--ckpt", str(ckpt), "--split", "test",
        "--out", str(out), "--attn-out", str(diag),
    ])

    loader = DataLoader(bundle.test, batch_size=128, shuffle=False)
    expected = collect_predictions(model, loader, bundle.scaler, torch.device("cpu"))
    order = expected["frame"].sort_values(["ticker", "date"]).index.to_numpy()

    with np.load(diag, allow_pickle=False) as data:
        np.testing.assert_allclose(data["attention"], expected["attention"][order], atol=1e-6)
        np.testing.assert_allclose(data["gate"], expected["gate"][order], atol=1e-6)

        frame = pd.read_csv(out)
        np.testing.assert_array_equal(
            data["dates"], frame["date"].to_numpy()
        )
        np.testing.assert_array_equal(
            data["tickers"], frame["ticker"].to_numpy()
        )
