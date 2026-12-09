"""Checkpoint-bound artifact reuse for the Phase 4 robustness runner."""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile

import numpy as np
import pandas as pd

from evaluate import validate_predictions


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    """Replace a JSON marker atomically on the destination filesystem."""
    path = Path(path)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf-8') as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write('\n')
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sidecar_path(forecast):
    return forecast.with_name(forecast.stem + '_attention.npz')


def receipt_path(forecast):
    return forecast.with_name(forecast.stem + '_provenance.json')


def validate_artifacts(forecast, expected_keys, seq_len):
    """Validate numerical outputs and explanation keys in stored CSV row order."""
    raw = pd.read_csv(forecast, parse_dates=['date'])
    frame = validate_predictions(raw)
    expected = expected_keys[['date', 'ticker']].sort_values(['date', 'ticker']).reset_index(drop=True)
    if not frame[['date', 'ticker']].equals(expected):
        raise ValueError('Prediction keys do not match the requested fold')
    path = sidecar_path(forecast)
    if path.exists():
        with np.load(path, allow_pickle=True) as arrays:
            if not {'dates', 'tickers'} <= set(arrays.files):
                raise ValueError('Explanation sidecar is missing row identities')
            if not np.array_equal(pd.to_datetime(arrays['dates']).to_numpy(), raw.date.to_numpy()):
                raise ValueError('Explanation dates are not aligned with the CSV')
            if not np.array_equal(arrays['tickers'].astype(str), raw.ticker.to_numpy(dtype=str)):
                raise ValueError('Explanation tickers are not aligned with the CSV')
            available = {'attention', 'gate'} & set(arrays.files)
            if not available:
                raise ValueError('Explanation sidecar contains no attention or gate')
            for name in available:
                values = arrays[name]
                dimensions = (2,) if name == 'attention' else (2, 3)
                if values.ndim not in dimensions or values.shape[:2] != (len(raw), seq_len):
                    raise ValueError(f'Invalid {name} shape')
                if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
                    raise ValueError(f'Invalid {name} values')
                if name == 'attention' and not np.allclose(values.sum(axis=1), 1, atol=1e-6):
                    raise ValueError('Attention weights are not normalized')
    return frame


def artifact_hashes(forecast):
    arrays = sidecar_path(forecast)
    return dict(forecast_sha256=sha256_file(forecast),
                sidecar_sha256=sha256_file(arrays) if arrays.exists() else None)


def explanation_diagnostics(path):
    """Consume existing optional NPZ keys independently; no export schema is changed."""
    if not path.exists():
        return None
    with np.load(path) as arrays:
        entropy = float('nan')
        if 'attention' in arrays.files:
            weights = arrays['attention']
            entropy = float((-(weights*np.log(np.maximum(weights, 1e-12))).sum(axis=1)
                             / np.log(weights.shape[1])).mean())
        return dict(normalized_attention_entropy=entropy,
                    gate_mean=float(arrays['gate'].mean()) if 'gate' in arrays.files else float('nan'),
                    has_attention='attention' in arrays.files, has_gate='gate' in arrays.files)


def artifacts_compatible(forecast, identity, expected_keys, seq_len):
    """File existence alone never authorizes inference reuse."""
    try:
        saved = json.loads(receipt_path(forecast).read_text())
        if saved.get('format_version') != 1 or saved.get('status') != 'complete':
            return False
        if saved['identity'] != identity or saved['artifacts'] != artifact_hashes(forecast):
            return False
        validate_artifacts(forecast, expected_keys, seq_len)
        return True
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return False


def _metadata(path, expected_args):
    metadata = json.loads(path.read_text())
    # Training paths change during staged publication; computational arguments do not.
    ignored = {'out_dir', 'ckpt_dir'}
    actual = metadata['train_args']
    different = [key for key, value in expected_args.items()
                 if key not in ignored and actual.get(key) != value]
    if different:
        raise ValueError(f'Saved training arguments differ: {different}; use a separate run directory')
    policy = metadata['dataset'].get('feature_policy', 'legacy_v1')
    if policy != expected_args['feature_policy']:
        raise ValueError('Saved feature policy differs from the requested policy')
    return metadata


def _validate_checkpoint_metadata(payload, metadata):
    """Bind the reported run configuration to the serialized producer's metadata."""
    for saved_key, reported_key in [('model_name', 'model'), ('config', 'config'),
                                    ('meta', 'dataset'), ('train_args', 'train_args')]:
        if payload[saved_key] != metadata[reported_key]:
            raise ValueError(f'Checkpoint and training metadata disagree on {reported_key}')


def ensure_neural_run(*, folder, checkpoint, tag, command, expected_args,
                      expected_keys, context, resume, train_fn, inference_fn, checkpoint_payload_fn):
    """Stage generation, bind both splits to weights/configuration, and mark failures."""
    folder.mkdir(parents=True, exist_ok=True)
    metadata_path = folder/f'{tag}_metrics.json'
    state_path = folder/f'{tag}_run_status.json'
    forecasts = {split: folder/f'pred_{tag}_{split}.csv' for split in ['val', 'test']}
    try:
        previous = json.loads(state_path.read_text())
    except (OSError, ValueError):
        previous = {}
    retrain = (not resume or not checkpoint.exists() or not metadata_path.exists()
               or (previous.get('status') != 'complete' and previous.get('phase') == 'training'))
    state = dict(status='running', phase='preflight', tag=tag)
    write_json(state_path, state)
    try:
        if retrain:
            # Invalidate both splits before training can mutate any published artifact.
            for forecast in forecasts.values():
                receipt_path(forecast).unlink(missing_ok=True)
            state['phase'] = 'training'
            write_json(state_path, state)
            with TemporaryDirectory(prefix=f'.{tag}-training-', dir=folder) as temporary:
                staging = Path(temporary)
                staged_checkpoints = staging/'checkpoints'
                with (folder/f'train_{tag}.log').open('w') as log, redirect_stdout(log):
                    train_fn([*command, '--out-dir', str(staging), '--ckpt-dir', str(staged_checkpoints)])
                staged_checkpoint = staged_checkpoints/f'{tag}.pt'
                if not staged_checkpoint.is_file():
                    raise ValueError('Training returned without a checkpoint')
                staged_metadata = _metadata(staging/f'{tag}_metrics.json', expected_args)
                _validate_checkpoint_metadata(checkpoint_payload_fn(staged_checkpoint), staged_metadata)
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged_checkpoint, checkpoint)
                os.replace(staging/f'{tag}_metrics.json', metadata_path)
                history = staging/f'{tag}_history.csv'
                if history.exists():
                    os.replace(history, folder/history.name)
                else:
                    (folder/f'{tag}_history.csv').unlink(missing_ok=True)
        metadata = _metadata(metadata_path, expected_args)
        _validate_checkpoint_metadata(checkpoint_payload_fn(checkpoint), metadata)
        identity = dict(context=context, checkpoint_sha256=sha256_file(checkpoint),
                        training_metrics_sha256=sha256_file(metadata_path),
                        config=metadata['config'], seed=metadata['train_args']['seed'],
                        feature_policy=metadata['dataset'].get('feature_policy', 'legacy_v1'),
                        maturity_policy=metadata['dataset'].get('maturity_policy', 'processed_v1'))
        state.update(phase='inference', checkpoint_sha256=identity['checkpoint_sha256'])
        write_json(state_path, state)
        frames = {}
        for split, forecast in forecasts.items():
            split_identity = dict(identity, split=split)
            seq_len = metadata['config']['seq_len']
            reusable = (resume and not retrain and artifacts_compatible(
                forecast, split_identity, expected_keys[split], seq_len))
            if not reusable:
                receipt_path(forecast).unlink(missing_ok=True)
                with TemporaryDirectory(prefix=f'.{tag}-{split}-', dir=folder) as temporary:
                    staged_forecast = Path(temporary)/forecast.name
                    with (folder/f'inference_{tag}_{split}.log').open('w') as log, redirect_stdout(log):
                        inference_fn(['--ckpt', str(checkpoint), '--split', split,
                                      '--out', str(staged_forecast)])
                    validate_artifacts(staged_forecast, expected_keys[split], seq_len)
                    # Detect a concurrent checkpoint/metadata replacement before publication.
                    if (sha256_file(checkpoint) != identity['checkpoint_sha256']
                            or sha256_file(metadata_path) != identity['training_metrics_sha256']):
                        raise ValueError('Training artifacts changed during inference')
                    os.replace(staged_forecast, forecast)
                    staged_arrays = sidecar_path(staged_forecast)
                    if staged_arrays.exists():
                        os.replace(staged_arrays, sidecar_path(forecast))
                    else:
                        sidecar_path(forecast).unlink(missing_ok=True)
                    write_json(receipt_path(forecast), dict(format_version=1, status='complete',
                               identity=split_identity, artifacts=artifact_hashes(forecast)))
            frames[split] = validate_artifacts(forecast, expected_keys[split], seq_len)
        if (sha256_file(checkpoint) != identity['checkpoint_sha256']
                or sha256_file(metadata_path) != identity['training_metrics_sha256']):
            raise ValueError('Training artifacts changed before run completion')
        state.update(status='complete', phase='complete')
        write_json(state_path, state)
        return metadata, frames
    except BaseException:
        state['status'] = 'failed'
        write_json(state_path, state)
        raise
