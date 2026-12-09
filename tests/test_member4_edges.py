"""Focused edge regressions preserve real archives and exercise temporary studies."""
import json
from pathlib import Path

import pytest
import numpy as np
import pandas as pd

from evaluation_paths import validate_write_destination, validate_output_tree, safe_replace
from evaluation_artifacts import initialize_or_validate_study, _validate_checkpoint_metadata
from evaluation_artifacts import (diagnostic_frame, read_diagnostic_summary, explanation_diagnostics,
                                  DIAGNOSTIC_COLUMNS, sidecar_path)
from test_member4_artifacts import run
from test_member4_provenance import manifest_inputs


@pytest.mark.parametrize('relative,is_directory', [
    ('fold', True), ('fold/seed17', True), ('checkpoints', True),
    ('fold/pred_full_seed42_test.csv', False),
    ('fold/pred_full_seed42_test_attention.npz', False),
    ('fold/train_full_seed42.log', False), ('protocol.json', False),
    ('study_status.json', False), ('fold/full_seed42_metrics.json', False),
])
def test_a_rejects_child_symlinks_without_modifying_temporary_archive(tmp_path, relative, is_directory):
    study = tmp_path/'study'
    study.mkdir()
    protected = tmp_path/'protected'
    protected.mkdir()
    sentinel = protected/'sentinel'
    sentinel.write_bytes(b'unchanged')
    destination = study/relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(protected if is_directory else sentinel, target_is_directory=is_directory)
    with pytest.raises(ValueError, match='symbolic-link'):
        validate_output_tree(study)
    assert sentinel.read_bytes() == b'unchanged'
    assert destination.is_symlink()
    assert not (study/'run_manifest.json').exists()


def test_a_dangling_symlink_and_path_escape_are_rejected(tmp_path):
    study = tmp_path/'study'
    study.mkdir()
    (study/'dangling').symlink_to(tmp_path/'missing')
    with pytest.raises(ValueError, match='symbolic-link'):
        validate_output_tree(study)
    for path in [tmp_path/'outside', Path('../outside'), study/'fold/../../outside']:
        with pytest.raises(ValueError, match='escapes|traversal'):
            validate_write_destination(path, study)


def test_a_hardlinks_and_non_regular_files_are_rejected(tmp_path):
    import os
    study = tmp_path/'study'
    study.mkdir()
    protected = tmp_path/'protected'
    protected.write_text('unchanged')
    os.link(protected, study/'alias')
    with pytest.raises(ValueError, match='hard-linked'):
        validate_output_tree(study)
    (study/'alias').unlink()
    os.mkfifo(study/'fifo')
    with pytest.raises(ValueError, match='file type'):
        validate_output_tree(study)
    assert protected.read_text() == 'unchanged'


def test_a_unsafe_producer_paths_fail_before_training_or_inference(run, tmp_path):
    protected = tmp_path/'protected'
    protected.mkdir()
    sentinel = protected/'sentinel'
    sentinel.write_text('unchanged')
    run.folder.symlink_to(protected, target_is_directory=True)
    with pytest.raises(ValueError, match='symbolic-link'):
        run.execute()
    assert run.calls == []
    assert sentinel.read_text() == 'unchanged'
    assert not (protected/(run.tag+'_run_status.json')).exists()


def test_a_temporary_producer_symlink_is_rejected_before_publication(run, tmp_path):
    protected = tmp_path/'protected.csv'
    protected.write_text('unchanged')
    def unsafe_inference(command):
        Path(run.argument(command, '--out')).symlink_to(protected)
    run.inference = unsafe_inference
    with pytest.raises(ValueError, match='symbolic-link'):
        run.execute()
    assert protected.read_text() == 'unchanged'
    assert run.state()['status'] == 'failed'
    assert not run.forecast('val').exists()


def test_a_publication_rechecks_destination_and_allows_existing_regular_files(tmp_path):
    study = tmp_path/'study'
    study.mkdir()
    source, destination = study/'staged', study/'forecast'
    source.write_text('new')
    destination.write_text('old')
    safe_replace(source, destination, study)
    assert destination.read_text() == 'new'
    source.write_text('next')
    protected = tmp_path/'protected'
    protected.write_text('unchanged')
    destination.unlink()
    destination.symlink_to(protected)
    with pytest.raises(ValueError, match='symbolic-link'):
        safe_replace(source, destination, study)
    assert protected.read_text() == 'unchanged'


def test_a_study_root_alias_cannot_point_to_protected_archive(monkeypatch, tmp_path):
    import run_robustness as runner
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    protected = tmp_path/'results/member4/archive'
    protected.mkdir(parents=True)
    (protected/'sentinel').write_text('unchanged')
    alias = tmp_path/'alias'
    alias.symlink_to(protected, target_is_directory=True)
    with pytest.raises(ValueError, match='read-only'):
        runner.main(['--out-dir', str(alias)])
    assert (protected/'sentinel').read_text() == 'unchanged'


def test_b_new_and_valid_existing_protocols(tmp_path):
    expected = dict(protocol_version=1, input_hashes=dict(market='original'), seeds=[42])
    assert initialize_or_validate_study(tmp_path, expected, True) == expected
    original = (tmp_path/'protocol.json').read_bytes()
    assert initialize_or_validate_study(tmp_path, expected, True) == expected
    assert (tmp_path/'protocol.json').read_bytes() == original
    legacy = dict(expected)
    legacy.pop('protocol_version')
    (tmp_path/'protocol.json').write_text(json.dumps(legacy))
    assert initialize_or_validate_study(tmp_path, expected, True) == legacy
    assert 'protocol_version' not in json.loads((tmp_path/'protocol.json').read_text())


@pytest.mark.parametrize('artifact', ['checkpoints/model.pt', 'fold/model_metrics.json',
    'fold/training_receipt.json', 'fold/pred_model_test.csv', 'study_status.json'])
def test_b_missing_protocol_cannot_authorize_existing_artifacts(tmp_path, artifact):
    path = tmp_path/artifact
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'old generation')
    before = path.read_bytes()
    expected = dict(protocol_version=1, input_hashes=dict(market='new predictor values'), seeds=[42])
    with pytest.raises(ValueError, match='no verified protocol'):
        initialize_or_validate_study(tmp_path, expected, True)
    assert path.read_bytes() == before
    assert not (tmp_path/'protocol.json').exists()


@pytest.mark.parametrize('change', ['data', 'configuration', 'invalid', 'unsupported', 'wrong_type'])
def test_b_bad_protocol_is_rejected_without_rewriting_it(tmp_path, change):
    expected = dict(protocol_version=1, input_hashes=dict(market='original'), seeds=[42])
    initialize_or_validate_study(tmp_path, expected, False)
    requested = dict(expected)
    if change == 'data':
        requested['input_hashes'] = dict(market='changed')
    elif change == 'configuration':
        requested['seeds'] = [123]
    elif change == 'invalid':
        (tmp_path/'protocol.json').write_text('{broken')
    elif change == 'unsupported':
        (tmp_path/'protocol.json').write_text(json.dumps(dict(expected, protocol_version=999)))
    else:
        (tmp_path/'protocol.json').write_text('[]')
    original = (tmp_path/'protocol.json').read_bytes()
    with pytest.raises(ValueError):
        initialize_or_validate_study(tmp_path, requested, True)
    assert (tmp_path/'protocol.json').read_bytes() == original


def test_b_entrypoint_rejection_never_calls_producers_or_replaces_completion(monkeypatch, tmp_path):
    import run_robustness as runner
    import pandas as pd

    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    data = tmp_path/'data/processed'
    data.mkdir(parents=True)
    pd.DataFrame(dict(date=['2021-01-04'])).to_csv(data/'market_features.csv', index=False)
    monkeypatch.setattr(runner, 'load_panel', lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(runner.train, 'main', lambda *a: pytest.fail('training must not run'))
    monkeypatch.setattr(runner.inference, 'main', lambda *a: pytest.fail('inference must not run'))
    study = tmp_path/'runs/study'
    study.mkdir(parents=True)
    (study/'model.pt').write_bytes(b'old weights')
    marker = study/'study_status.json'
    marker.write_text('{"status":"complete","identity":"old"}')
    original = marker.read_bytes()
    with pytest.raises(ValueError, match='no verified protocol'):
        runner.main(['--out-dir', str(study), '--resume'])
    assert marker.read_bytes() == original
    assert not (study/'protocol.json').exists()


def objective_pair(task):
    payload = dict(model_name='finsense_vol', config=dict(seq_len=20), meta={}, train_args=dict(task=task))
    metrics = dict(model='finsense_vol', config=payload['config'], dataset={},
                   train_args=dict(task=task), task=task)
    return payload, metrics


@pytest.mark.parametrize('task', ['joint', 'volatility'])
def test_c_valid_objectives_are_checkpoint_backed(task):
    payload, metrics = objective_pair(task)
    assert _validate_checkpoint_metadata(payload, metrics, task) == task


@pytest.mark.parametrize('task', ['joint', 'volatility'])
def test_c_editing_only_metrics_task_is_rejected(task):
    payload, metrics = objective_pair(task)
    metrics['task'] = 'joint' if task == 'volatility' else 'volatility'
    with pytest.raises(ValueError, match='Contradictory training objectives'):
        _validate_checkpoint_metadata(payload, metrics, task)


@pytest.mark.parametrize('change', ['checkpoint_meta', 'expected', 'missing_checkpoint',
                                   'missing_metrics_args', 'unsupported'])
def test_c_contradictory_or_unestablished_objectives_fail_explicitly(change):
    payload, metrics = objective_pair('joint')
    expected = 'joint'
    if change == 'checkpoint_meta':
        payload['meta']['task'] = 'volatility'
        metrics['dataset'] = dict(payload['meta'])
    elif change == 'expected':
        expected = 'volatility'
    elif change == 'missing_checkpoint':
        payload['train_args'].pop('task')
    elif change == 'missing_metrics_args':
        metrics['train_args'].pop('task')
    else:
        payload['train_args']['task'] = metrics['train_args']['task'] = metrics['task'] = 'unknown'
    with pytest.raises(ValueError, match='objective'):
        _validate_checkpoint_metadata(payload, metrics, expected)


def test_c_invalid_run_cannot_publish_a_complete_manifest(manifest_inputs):
    # The fixture is provided by test_member4_provenance below.
    import run_robustness as runner
    out, table = manifest_inputs
    path = out/'test_2021/volatility_only_seed42_metrics.json'
    metrics = json.loads(path.read_text())
    metrics['task'] = 'joint'
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match='Contradictory training objectives'):
        runner.write_run_manifest(out, table, 'eligible_news_v2')
    assert not (out/'run_manifest.json').exists()


@pytest.mark.parametrize('all_missing', [False, True])
def test_d_real_orchestration_preserves_all_seeds_and_publishes_optional_diagnostics(monkeypatch, tmp_path, all_missing):
    import run_robustness as runner
    import test_member4_artifacts as existing
    original_configs = list(runner.CONFIGS)
    publish = runner.publish_outputs
    # Reuse the trusted synthetic backend; all training calls remain mocked.
    existing.test_robustness_entrypoint_resumes_and_retrains_only_the_missing_run(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, 'CONFIGS', original_configs)
    monkeypatch.setattr(runner, 'publish_outputs', publish)
    infer = runner.inference.main
    def optional_inference(command):
        infer(command)
        args = runner.inference.parse_args(command)
        path = sidecar_path(Path(args.out))
        if not path.exists():
            return
        if all_missing or 'market_only' in path.name:
            path.unlink()
            return
        with np.load(path, allow_pickle=True) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if 'full_seed42_' in path.name:
            arrays.pop('gate', None)
        if 'full_seed123_' in path.name:
            arrays.pop('attention', None)
        np.savez_compressed(path, **arrays)
    monkeypatch.setattr(runner.inference, 'main', optional_inference)
    def prepare(frame, market):
        returns = pd.DataFrame(0.01, index=pd.date_range('2021-01-01', periods=3), columns=['A', 'B'])
        return returns, {name: returns*0+0.25 for name in ['forecast_vol_target', 'historical_vol_target',
                                                        'fixed_exposure_50', 'equal_weight_daily']}
    monkeypatch.setattr(runner, 'prepare_panel', prepare)
    out = tmp_path/'multi-seed'
    runner.main(['--out-dir', str(out), '--seeds', '42', '123'])
    diagnostics = pd.read_csv(out/'attention_diagnostics.csv')
    assert list(diagnostics.columns) == DIAGNOSTIC_COLUMNS
    assert json.loads((out/'study_status.json').read_text())['status'] == 'complete'
    assert (out/'phase5_handover.md').is_file()
    manifest = json.loads((out/'run_manifest.json').read_text())
    if all_missing:
        assert diagnostics.empty
        assert all(row['attention_arrays'] is None and row['gate_arrays'] is None for row in manifest['runs'])
        assert 'No optional attention or gate artifacts' in (out/'phase5_handover.md').read_text()
        assert 'N/A' in (out/'phase5_handover.md').read_text()
    else:
        expected = {(fold['name'], model, seed, 'test') for fold in runner.FOLDS
                    for model in ['full', 'no_decay', 'volatility_only'] for seed in [42, 123]}
        assert set(diagnostics[['fold', 'model', 'seed', 'split']].itertuples(index=False, name=None)) == expected
        assert not diagnostics.duplicated(['fold', 'model', 'seed', 'split']).any()
        gates = diagnostics.loc[diagnostics.model.eq('full') & diagnostics.seed.eq(123)]
        assert gates.normalized_attention_entropy.isna().all()
        assert gates.gate_mean.notna().all()
        for row in manifest['runs']:
            if row['split'] != 'test':
                continue
            match = diagnostics.loc[diagnostics.fold.eq(row['fold']) & diagnostics.model.eq(row['model'])
                                    & diagnostics.seed.eq(row['seed'])]
            assert (not match.empty) == bool(row['attention_arrays'] or row['gate_arrays'])


@pytest.mark.parametrize('kind', ['missing', 'legacy_blank', 'headers'])
def test_d_empty_diagnostic_tables_are_readable_or_explicitly_unavailable(tmp_path, kind):
    path = tmp_path/'attention_diagnostics.csv'
    if kind == 'legacy_blank':
        path.write_text('\n')
    elif kind == 'headers':
        diagnostic_frame([]).to_csv(path, index=False)
        assert pd.read_csv(path).empty
    assert read_diagnostic_summary(path).empty


@pytest.mark.parametrize('kind', ['columns', 'values', 'blank_with_sidecars', 'malformed_npz'])
def test_d_malformed_diagnostics_are_not_silently_treated_as_absent(tmp_path, kind):
    path = tmp_path/'attention_diagnostics.csv'
    if kind == 'columns':
        path.write_text('wrong,columns\n1,2\n')
    elif kind == 'values':
        diagnostic_frame([dict(fold='test_2021', model='full', seed=42, split='test',
            feature_policy='eligible_news_v2', normalized_attention_entropy='bad', gate_mean=0.5)]).to_csv(path, index=False)
    elif kind == 'blank_with_sidecars':
        path.write_text('')
        np.savez_compressed(tmp_path/'pred_model_test_attention.npz', gate=np.ones((2, 2)))
    else:
        np.savez_compressed(tmp_path/'bad.npz', attention=np.array([[np.nan, 0.5]]))
        with pytest.raises(ValueError, match='Malformed'):
            explanation_diagnostics(tmp_path/'bad.npz')
        return
    with pytest.raises(ValueError):
        read_diagnostic_summary(path)


def test_d_duplicate_identity_is_rejected_and_unicode_row_keys_are_supported(run):
    record = dict(fold='test_2021', model='full', seed=42, split='test')
    with pytest.raises(ValueError, match='Duplicate diagnostic'):
        diagnostic_frame([record, record])
    for frame in run.keys.values():
        frame['ticker'] = ['台积电', 'ÅAPL']
    run.execute()
    assert explanation_diagnostics(sidecar_path(run.forecast('test')))['has_gate']


@pytest.mark.parametrize('change', ['seed', 'availability', 'array_alignment'])
def test_d_invalid_identity_or_availability_is_rejected(tmp_path, change):
    if change == 'array_alignment':
        path = tmp_path/'bad.npz'
        np.savez_compressed(path, attention=np.full((2, 2), 0.5), gate=np.full((3, 2, 3), 0.4))
        with pytest.raises(ValueError, match='alignment'):
            explanation_diagnostics(path)
        return
    record = dict(fold='test_2021', model='full', seed=-0.5 if change == 'seed' else 42,
                  split='test', feature_policy='eligible_news_v2', normalized_attention_entropy=np.nan,
                  gate_mean=0.4, has_attention=change == 'availability', has_gate=True)
    path = tmp_path/'attention_diagnostics.csv'
    diagnostic_frame([record]).to_csv(path, index=False)
    with pytest.raises(ValueError, match='Malformed diagnostic'):
        read_diagnostic_summary(path)


def test_d_float32_uniform_attention_roundoff_is_valid(tmp_path):
    path = tmp_path/'uniform.npz'
    np.savez_compressed(path, attention=np.full((2, 20), 0.05, dtype=np.float32))
    record = dict(fold='test_2021', model='full', seed=42, split='test',
                  feature_policy='eligible_news_v2', **explanation_diagnostics(path))
    summary = tmp_path/'attention_diagnostics.csv'
    diagnostic_frame([record]).to_csv(summary, index=False)
    assert len(read_diagnostic_summary(summary)) == 1
