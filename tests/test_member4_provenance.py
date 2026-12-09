"""Direction provenance and optional explanations never change forecast values."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation_baselines import baseline_predictions, direction_provenance
from evaluation_artifacts import explanation_diagnostics, sha256_file
import run_robustness as runner


@pytest.mark.parametrize('model,task,expected', [
    ('always_up_historical_vol', None, 'always_up'),
    ('train_prior_mean', None, 'pooled_training_prior'),
    ('ridge_vol_history', None, 'pooled_training_prior'),
    ('train_ticker_mean', None, 'per_ticker_training_prior'),
    ('mlp', 'joint', 'learned_probability'),
    ('lstm', 'joint', 'learned_probability'),
    ('bilstm_concat', 'joint', 'learned_probability'),
    ('finsense_vol', 'joint', 'learned_probability'),
    ('finsense_vol', 'volatility', 'volatility_only_placeholder'),
])
def test_direction_categories_follow_actual_producer(model, task, expected):
    assert direction_provenance(model, task) == expected


@pytest.mark.parametrize('model,task', [('unknown', None), ('finsense_vol', None),
    ('finsense_vol', 'unsupported'), ('always_up_historical_vol', 'joint')])
def test_unknown_or_contradictory_producers_are_rejected(model, task):
    with pytest.raises(ValueError):
        direction_provenance(model, task)


def test_baseline_metadata_leaves_probabilities_and_volatility_unchanged():
    class RidgeFixture:
        def predict(self, features):
            return np.array([0.21, 0.29])

    frame = pd.DataFrame(dict(date=pd.to_datetime(['2021-01-04']*2), ticker=['A', 'B'],
        trend_prob=[0.9, 0.8], trend_pred=[1, 1], vol_pred=[0.3, 0.4], next_return=[0.01, -0.01],
        trend_true=[1, 0], vol_true=[0.2, 0.3]))
    before = frame.copy(deep=True)
    panel = frame[['date', 'ticker']].assign(realized_vol_5d=0.1, realized_vol_10d=0.2,
                                           realized_vol_20d=[0.22, 0.28])
    fitted = dict(prior=0.55, mean=0.25, ticker_mean=pd.Series(dict(A=0.2, B=0.3)),
                  ticker_prior=pd.Series(dict(A=0.4, B=0.7)), ridge=RidgeFixture())
    output = baseline_predictions(frame, panel, fitted)
    expected = dict(train_prior_mean=([0.55, 0.55], [0.25, 0.25]),
                    ridge_vol_history=([0.55, 0.55], [0.21, 0.29]),
                    train_ticker_mean=([0.4, 0.7], [0.2, 0.3]),
                    always_up_historical_vol=([1., 1.], [0.22, 0.28]))
    for name, generated in output.items():
        assert list(generated.columns) == list(frame.columns)
        np.testing.assert_array_equal(generated.trend_prob, expected[name][0])
        np.testing.assert_array_equal(generated.vol_pred, expected[name][1])
        assert generated.attrs['direction_provenance'] == direction_provenance(name)
    pd.testing.assert_frame_equal(frame, before)


@pytest.fixture
def manifest_inputs(tmp_path):
    folder = tmp_path/'test_2021'
    folder.mkdir()
    configurations = {config['name']: config for config in runner.CONFIGS}
    models = [*configurations, 'always_up_historical_vol', 'train_prior_mean',
              'train_ticker_mean', 'ridge_vol_history']
    rows = []
    for model in models:
        neural = model in configurations
        task = 'volatility' if model == 'volatility_only' else 'joint'
        seed = 42 if neural else 0
        tag = f'{model}_seed{seed}' if neural else model
        frame = pd.DataFrame(dict(date=['2021-01-04']*2, ticker=['A', 'B'],
                trend_prob=[1., 1.] if model == 'always_up_historical_vol' else [0.5, 0.5],
                trend_pred=[1, 1], vol_pred=[0.2, 0.3], next_return=[0.01, -0.01],
                trend_true=[1, 0], vol_true=[0.2, 0.4]))
        frame.to_csv(folder/f'pred_{tag}_test.csv', index=False)
        if neural:
            metadata = dict(model=configurations[model]['model'], task=task,
                train_args=dict(seed=seed, task=task),
                dataset=dict(market_features=['return_1d'], news_count_source=None,
                             maturity_policy='processed_v1'))
            (folder/f'{tag}_metrics.json').write_text(json.dumps(metadata))
        rows.append(dict(fold='test_2021', model=model, seed=seed, split='test', r2=0.2,
                         direction_trained=neural and task == 'joint', maturity_policy='processed_v1'))
    return tmp_path, pd.DataFrame(rows)


def test_manifest_provenance_maps_all_runs_and_preserves_numerical_files(manifest_inputs):
    out, table = manifest_inputs
    files = list(out.rglob('*.csv'))
    before = {path: sha256_file(path) for path in files}
    runner.write_run_manifest(out, table, 'eligible_news_v2')
    result = json.loads((out/'run_manifest.json').read_text())
    assert result['format_version'] == 3
    rows = {row['model']: row for row in result['runs']}
    assert rows['always_up_historical_vol']['direction_source'] == 'always_up'
    assert rows['always_up_historical_vol']['direction_provenance'] == 'always_up'
    assert rows['train_prior_mean']['direction_provenance'] == 'pooled_training_prior'
    assert rows['train_ticker_mean']['direction_provenance'] == 'per_ticker_training_prior'
    assert rows['ridge_vol_history']['direction_provenance'] == 'pooled_training_prior'
    assert rows['full']['direction_provenance'] == 'learned_probability'
    assert rows['volatility_only']['direction_provenance'] == 'volatility_only_placeholder'
    for row in result['runs']:
        forecast = runner.ROOT/row['forecasts']
        assert forecast.is_file()
        match = table
        for key, value in row['evaluation_filter'].items():
            match = match.loc[match[key].eq(value)]
        assert len(match) == 1
    assert before == {path: sha256_file(path) for path in files}


def test_unknown_manifest_model_does_not_write_a_manifest(manifest_inputs):
    out, table = manifest_inputs
    unknown = table.iloc[[0]].copy()
    unknown['model'] = 'unknown'
    with pytest.raises(ValueError, match='Unknown direction producer'):
        runner.write_run_manifest(out, unknown, 'eligible_news_v2')
    assert not (out/'run_manifest.json').exists()


def test_manifest_rejects_training_flag_inconsistent_with_actual_objective(manifest_inputs):
    out, table = manifest_inputs
    table.loc[table.model.eq('volatility_only'), 'direction_trained'] = True
    with pytest.raises(ValueError, match='training flag conflicts'):
        runner.write_run_manifest(out, table, 'eligible_news_v2')


@pytest.mark.parametrize('attention,gate', [(False, False), (True, False), (False, True), (True, True)])
def test_diagnostics_read_optional_explanation_arrays_independently(tmp_path, attention, gate):
    path = tmp_path/'explanations.npz'
    values = {}
    if attention:
        values['attention'] = np.full((2, 2), 0.5)
    if gate:
        values['gate'] = np.full((2, 2, 3), 0.4)
    if values:
        np.savez_compressed(path, **values)
    result = explanation_diagnostics(path)
    if not values:
        assert result is None
    else:
        assert result['has_attention'] == attention
        assert result['has_gate'] == gate
        assert result['normalized_attention_entropy'] == pytest.approx(1) if attention else np.isnan(result['normalized_attention_entropy'])
        assert result['gate_mean'] == pytest.approx(0.4) if gate else np.isnan(result['gate_mean'])


def test_gate_only_manifest_has_no_attention_link(manifest_inputs):
    out, table = manifest_inputs
    path = out/'test_2021/pred_full_seed42_test_attention.npz'
    np.savez_compressed(path, gate=np.full((2, 2, 3), 0.4))
    runner.write_run_manifest(out, table, 'eligible_news_v2')
    manifest = json.loads((out/'run_manifest.json').read_text())
    full = next(row for row in manifest['runs'] if row['model'] == 'full')
    assert full['attention_arrays'] is None
    assert (runner.ROOT/full['gate_arrays']).resolve() == path.resolve()
