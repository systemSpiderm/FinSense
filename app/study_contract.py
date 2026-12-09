"""Read the metadata published by the approved Phase 4 robustness runner."""
from hashlib import sha256
import json
from pathlib import Path


PRODUCERS = {
    "always_up_historical_vol": "always_up",
    "train_ticker_mean": "per_ticker_training_prior",
    "train_prior_mean": "pooled_training_prior",
    "ridge_vol_history": "pooled_training_prior",
    "volatility_only": "volatility_only_placeholder",
    **dict.fromkeys(("full", "no_decay", "no_attention", "market_only", "mlp"), "learned_probability"),
}


def read_json(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}.")
    return value


def study_relative(reference, prefix):
    path = Path(reference)
    if prefix.is_absolute() or ".." in prefix.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError("Invalid study-relative path.")
    return path.relative_to(prefix)


def verify_v3_run(run, row, receipt_path, protocol):
    """Verify the selected test run without loading executable checkpoints."""
    producer = PRODUCERS.get(run.model)
    source = {"learned_probability": "model", "always_up": "always_up"}.get(producer, "training_prior")
    if not producer or run.provenance != producer or run.direction_source != source:
        raise ValueError("Direction provenance disagrees with the run identity.")
    if row.get("maturity_policy") != "processed_v1":
        raise ValueError("This historical dashboard requires the processed_v1 study.")
    neural = producer in {"learned_probability", "volatility_only_placeholder"}
    if (run.seed != 0) != neural:
        raise ValueError("The seed contradicts the producer type.")
    if not neural:
        if receipt_path or run.attention or run.gate:
            raise ValueError("Unexpected neural artifact for a deterministic control.")
        return sha256(run.forecasts.read_bytes()).hexdigest(), None
    folder = run.forecasts.parent
    tag = f"{run.model}_seed{run.seed}"
    expected_receipt = run.forecasts.with_name(run.forecasts.stem + "_provenance.json")
    if receipt_path != expected_receipt:
        raise ValueError("Missing or mismatched test receipt.")
    state = read_json(folder / f"{tag}_run_status.json")
    receipt = read_json(receipt_path)
    identity = receipt["identity"]
    context = identity["context"]
    meta_path = folder / f"{tag}_metrics.json"
    if (receipt.get("format_version") != 1 or receipt.get("status") != "complete"
            or state.get("status") != "complete" or state.get("phase") != "complete" or state.get("tag") != tag
            or not state.get("checkpoint_sha256") or identity.get("checkpoint_sha256") != state["checkpoint_sha256"]
            or identity.get("training_metrics_sha256") != sha256(meta_path.read_bytes()).hexdigest()
            or context.get("fold") != run.fold or context.get("protocol") != protocol
            or context["configuration"].get("name") != run.model or context["configuration"] not in protocol["configs"]
            or identity.get("seed") != run.seed or identity.get("split") != "test"
            or identity.get("feature_policy") != row["feature_policy"]
            or identity.get("maturity_policy") != row["maturity_policy"]
            or identity.get("training_objective") != ("joint" if producer == "learned_probability" else "volatility")):
        raise ValueError("Incomplete run or incompatible checkpoint-bound receipt.")
    sidecar = run.forecasts.with_name(run.forecasts.stem + "_attention.npz")
    linked = {p for p in (run.attention, run.gate) if p}
    if linked != ({sidecar} if sidecar.exists() else set()):
        raise ValueError("Sidecar links disagree with the completed run.")
    digests = {"forecast_sha256": sha256(run.forecasts.read_bytes()).hexdigest(),
               "sidecar_sha256": sha256(sidecar.read_bytes()).hexdigest() if linked else None}
    if receipt.get("artifacts") != digests:
        raise ValueError("Forecast or diagnostic data differs from the completed run receipt.")
    return digests["forecast_sha256"], digests["sidecar_sha256"]
