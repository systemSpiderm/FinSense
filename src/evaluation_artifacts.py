"""Checkpoint-bound artifact reuse for the Phase 4 robustness runner."""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from evaluate import validate_predictions
from evaluation_paths import (validate_write_destination, validate_output_tree, safe_replace, safe_unlink)

DIAGNOSTIC_COLUMNS = ['fold', 'model', 'seed', 'split', 'feature_policy',
                      'normalized_attention_entropy', 'gate_mean', 'has_attention', 'has_gate']


def diagnostic_frame(records):
    frame = pd.DataFrame.from_records(records, columns=DIAGNOSTIC_COLUMNS)
    keys = ['fold', 'model', 'seed', 'split']
    if frame.duplicated(keys).any():
        raise ValueError('Duplicate diagnostic run identities')
    return frame.sort_values(keys).reset_index(drop=True)


def _verify_empty_diagnostics(path):
    """An empty test summary is valid only when both files and manifest agree."""
    study = path.parent
    candidates = {p.resolve(): set() for p in study.rglob('pred_*_test_attention.npz')}
    manifest_path = study/'run_manifest.json'
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
            runs = manifest['runs']
            if not isinstance(runs, list):
                raise ValueError('runs must be a list')
            for run in runs:
                if run['split'] != 'test':
                    continue
                for field, key in [('attention_arrays', 'attention'), ('gate_arrays', 'gate')]:
                    if run.get(field) is not None:
                        linked = (Path(__file__).resolve().parents[1]/run[field]).resolve()
                        forecast = (Path(__file__).resolve().parents[1]/run['forecasts']).resolve()
                        if linked != sidecar_path(forecast):
                            raise ValueError('Diagnostic link does not match its forecast')
                        candidates.setdefault(linked, set()).add(key)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError('Cannot verify empty diagnostic summary: invalid run manifest') from error
    for arrays, required_keys in candidates.items():
        if not arrays.is_file():
            raise ValueError(f'Missing linked test diagnostic artifact: {arrays}')
        try:
            diagnostics = explanation_diagnostics(arrays)
            with np.load(arrays) as archive:
                if not required_keys <= set(archive.files):
                    raise ValueError('Manifest claims unavailable diagnostic arrays')
                key = 'attention' if diagnostics['has_attention'] else 'gate'
                seq_len = archive[key].shape[1]
            forecast = arrays.with_name(arrays.name.removesuffix('_attention.npz')+'.csv')
            keys = pd.read_csv(forecast, parse_dates=['date'])[['date', 'ticker']]
            validate_artifacts(forecast, keys, seq_len)
        except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as error:
            raise ValueError(f'Malformed test diagnostic artifact or forecast: {arrays}') from error
    if candidates:
        raise ValueError('Empty diagnostic summary contradicts verified test diagnostic artifacts; '
                         'restore or regenerate the summary before publishing the handover')


def read_diagnostic_summary(path):
    """Accept empty summaries only after checking actual test artifacts and links."""
    path = Path(path)
    if not path.exists() or not path.read_bytes().strip():
        _verify_empty_diagnostics(path)
        return diagnostic_frame([])
    frame = pd.read_csv(path)
    required = {'fold', 'model', 'seed', 'normalized_attention_entropy', 'gate_mean'}
    if not required <= set(frame):
        raise ValueError('Malformed diagnostic summary columns')
    if frame.empty:
        _verify_empty_diagnostics(path)
    keys = ['fold', 'model', 'seed'] + (['split'] if 'split' in frame else [])
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError('Malformed diagnostic run identities')
    seeds = pd.to_numeric(frame['seed'], errors='raise')
    if not np.isfinite(seeds).all() or (seeds < 0).any() or (seeds != np.floor(seeds)).any():
        raise ValueError('Malformed diagnostic seed identities')
    for column in ['normalized_attention_entropy', 'gate_mean']:
        frame[column] = pd.to_numeric(frame[column], errors='raise')
        values = frame[column].dropna()
        # Float32 entropy can exceed one by a few ulps for uniform weights.
        if not np.isfinite(values).all() or not values.between(-1e-6, 1 + 1e-6).all():
            raise ValueError(f'Malformed diagnostic values: {column}')
    for flag, metric in [('has_attention', 'normalized_attention_entropy'), ('has_gate', 'gate_mean')]:
        if flag in frame:
            if (not frame[flag].isin([True, False]).all()
                    or (frame[flag] != frame[metric].notna()).any()):
                raise ValueError('Malformed diagnostic availability metadata')
    return frame


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value, *, study_root=None):
    """Replace a JSON marker atomically on the destination filesystem."""
    study_root = Path(study_root) if study_root is not None else Path(path).parent
    path = validate_write_destination(path, study_root)
    validate_write_destination(path.parent, study_root, directory=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf-8') as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write('\n')
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        safe_replace(temporary, path, study_root)
    finally:
        temporary.unlink(missing_ok=True)


def sidecar_path(forecast):
    return forecast.with_name(forecast.stem + '_attention.npz')


def receipt_path(forecast):
    return forecast.with_name(forecast.stem + '_provenance.json')


def initialize_or_validate_study(study_root, expected_protocol, resume):
    """Never establish a new training/data identity over an ambiguous existing study."""
    path = validate_write_destination(Path(study_root)/'protocol.json', study_root)
    validate_output_tree(study_root)
    if path.exists():
        if not resume:
            raise FileExistsError('Study directory already exists. Use --resume to verify its protocol.')
        try:
            stored = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise ValueError('Study protocol is invalid or unreadable') from error
        if not isinstance(stored, dict):
            raise ValueError('Study protocol must be a JSON object')
        version = stored.get('protocol_version', 1)
        if type(version) is not int or version != 1:
            raise ValueError('Unsupported study protocol version')
        # Legacy unversioned protocols are accepted only on exact remaining-field equality.
        normalized = dict(stored, protocol_version=version)
        if normalized != expected_protocol:
            raise ValueError('Study protocol does not match current inputs or configuration')
        return stored
    if any(path.is_file() for path in Path(study_root).rglob('*')):
        raise ValueError('Existing study artifacts have no verified protocol; use a fresh study directory')
    write_json(path, expected_protocol, study_root=study_root)
    return expected_protocol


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
        available = {'attention', 'gate'} & set(arrays.files)
        if not available:
            raise ValueError('Diagnostic sidecar contains no attention or gate')
        for name in available:
            values = arrays[name]
            if (values.ndim not in ((2,) if name == 'attention' else (2, 3))
                    or values.shape[0] == 0 or values.shape[1] < 2):
                raise ValueError(f'Malformed diagnostic shape: {name}')
            if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
                raise ValueError(f'Malformed diagnostic values: {name}')
        if 'attention' in available and not np.allclose(arrays['attention'].sum(axis=1), 1, atol=1e-6):
            raise ValueError('Diagnostic attention is not normalized')
        if available == {'attention', 'gate'} and arrays['attention'].shape[:2] != arrays['gate'].shape[:2]:
            raise ValueError('Malformed diagnostic array alignment')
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


def _consistent_objective(sources):
    available = {name: value for name, value in sources.items() if value is not None}
    if not available or any(not isinstance(value, str) or value not in {'joint', 'volatility'}
                            for value in available.values()):
        raise ValueError(f'Missing or unsupported training objective: {available}')
    if len(set(available.values())) != 1:
        raise ValueError(f'Contradictory training objectives: {available}')
    return next(iter(available.values()))


def summary_training_objective(metadata, expected_task):
    """Check reported fields against the expected producer; never trust metrics.task alone."""
    task = metadata.get('train_args', {}).get('task')
    if task is None:
        raise ValueError('Training objective is missing from saved training arguments')
    return _consistent_objective(dict(expected_configuration=expected_task,
        metrics_train_args=task, metrics=metadata.get('task'),
        metrics_dataset=metadata.get('dataset', {}).get('task')))


def _validate_checkpoint_metadata(payload, metadata, expected_task=None):
    """Bind the reported run configuration to the serialized producer's metadata."""
    task = payload.get('train_args', {}).get('task')
    if task is None:
        raise ValueError('Checkpoint training objective is missing; legacy inference remains a separate interface')
    verified = _consistent_objective(dict(checkpoint_train_args=task,
        checkpoint_meta=payload.get('meta', {}).get('task'),
        declared=summary_training_objective(metadata, expected_task)))
    for saved_key, reported_key in [('model_name', 'model'), ('config', 'config'),
                                    ('meta', 'dataset'), ('train_args', 'train_args')]:
        if payload[saved_key] != metadata[reported_key]:
            raise ValueError(f'Checkpoint and training metadata disagree on {reported_key}')
    return verified


def ensure_neural_run(*, folder, checkpoint, tag, command, expected_args,
                      expected_keys, context, resume, train_fn, inference_fn, checkpoint_payload_fn, study_root=None):
    """Stage generation, bind both splits to weights/configuration, and mark failures."""
    study_root = Path(study_root) if study_root is not None else Path(os.path.commonpath([folder, checkpoint]))
    if study_root.resolve() == Path(study_root.resolve().anchor):
        raise ValueError('An explicit bounded study directory is required')
    validate_output_tree(study_root)
    def checked(path, directory=False):
        return validate_write_destination(path, study_root, directory=directory)
    folder = checked(folder, directory=True)
    checkpoint = checked(checkpoint)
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
    write_json(state_path, state, study_root=study_root)
    try:
        if retrain:
            # Invalidate both splits before training can mutate any published artifact.
            for forecast in forecasts.values():
                safe_unlink(receipt_path(forecast), study_root)
            state['phase'] = 'training'
            write_json(state_path, state, study_root=study_root)
            with TemporaryDirectory(prefix=f'.{tag}-training-', dir=folder) as temporary:
                staging = Path(temporary)
                staged_checkpoints = checked(staging/'checkpoints', directory=True)
                with checked(folder/f'train_{tag}.log').open('w') as log, redirect_stdout(log):
                    train_fn([*command, '--out-dir', str(staging), '--ckpt-dir', str(staged_checkpoints)])
                validate_output_tree(staging)
                staged_checkpoint = checked(staged_checkpoints/f'{tag}.pt')
                if not staged_checkpoint.is_file():
                    raise ValueError('Training returned without a checkpoint')
                staged_metadata = _metadata(staging/f'{tag}_metrics.json', expected_args)
                _validate_checkpoint_metadata(checkpoint_payload_fn(staged_checkpoint), staged_metadata,
                                              expected_args.get('task'))
                checked(checkpoint.parent, directory=True).mkdir(parents=True, exist_ok=True)
                safe_replace(staged_checkpoint, checkpoint, study_root)
                safe_replace(staging/f'{tag}_metrics.json', metadata_path, study_root)
                history = staging/f'{tag}_history.csv'
                if history.exists():
                    safe_replace(history, folder/history.name, study_root)
                else:
                    safe_unlink(folder/f'{tag}_history.csv', study_root)
        metadata = _metadata(metadata_path, expected_args)
        task = _validate_checkpoint_metadata(checkpoint_payload_fn(checkpoint), metadata,
                                             expected_args.get('task'))
        identity = dict(context=context, checkpoint_sha256=sha256_file(checkpoint),
                        training_metrics_sha256=sha256_file(metadata_path),
                        config=metadata['config'], seed=metadata['train_args']['seed'],
                        training_objective=task,
                        feature_policy=metadata['dataset'].get('feature_policy', 'legacy_v1'),
                        maturity_policy=metadata['dataset'].get('maturity_policy', 'processed_v1'))
        state.update(phase='inference', checkpoint_sha256=identity['checkpoint_sha256'])
        write_json(state_path, state, study_root=study_root)
        frames = {}
        for split, forecast in forecasts.items():
            split_identity = dict(identity, split=split)
            seq_len = metadata['config']['seq_len']
            reusable = (resume and not retrain and artifacts_compatible(
                forecast, split_identity, expected_keys[split], seq_len))
            if not reusable:
                safe_unlink(receipt_path(forecast), study_root)
                with TemporaryDirectory(prefix=f'.{tag}-{split}-', dir=folder) as temporary:
                    staged_forecast = checked(Path(temporary)/forecast.name)
                    with checked(folder/f'inference_{tag}_{split}.log').open('w') as log, redirect_stdout(log):
                        inference_fn(['--ckpt', str(checkpoint), '--split', split,
                                      '--out', str(staged_forecast)])
                    validate_output_tree(Path(temporary))
                    validate_artifacts(staged_forecast, expected_keys[split], seq_len)
                    # Detect a concurrent checkpoint/metadata replacement before publication.
                    if (sha256_file(checkpoint) != identity['checkpoint_sha256']
                            or sha256_file(metadata_path) != identity['training_metrics_sha256']):
                        raise ValueError('Training artifacts changed during inference')
                    safe_replace(staged_forecast, forecast, study_root)
                    staged_arrays = sidecar_path(staged_forecast)
                    if staged_arrays.exists():
                        safe_replace(staged_arrays, sidecar_path(forecast), study_root)
                    else:
                        safe_unlink(sidecar_path(forecast), study_root)
                    write_json(receipt_path(forecast), dict(format_version=1, status='complete',
                               identity=split_identity, artifacts=artifact_hashes(forecast)), study_root=study_root)
            frames[split] = validate_artifacts(forecast, expected_keys[split], seq_len)
        if (sha256_file(checkpoint) != identity['checkpoint_sha256']
                or sha256_file(metadata_path) != identity['training_metrics_sha256']):
            raise ValueError('Training artifacts changed before run completion')
        state.update(status='complete', phase='complete')
        write_json(state_path, state, study_root=study_root)
        return dict(metadata, task=task), frames
    except BaseException:
        state['status'] = 'failed'
        write_json(state_path, state, study_root=study_root)
        raise
