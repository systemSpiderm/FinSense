"""Regression checks for purging, sentiment ablations and portfolio accounting."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest import portfolio_backtest, performance, prepare_panel
from dataset import build_datasets, load_panel, SENTIMENT_FEATURES, FeatureScaler
from evaluate import paired_block_ci, validate_predictions

DATA = Path(__file__).resolve().parents[1]/'data'/'processed'


def test_forecasts_occur_after_fitting_and_selection_labels():
    bundle = build_datasets(DATA)
    assert max(s.realised for s in bundle.train.samples) < min(s.date for s in bundle.val.samples)
    assert max(s.realised for s in bundle.val.samples) < min(s.date for s in bundle.test.samples)
    legacy = build_datasets(DATA, purge_boundaries=False)
    assert len(legacy.test) > len(bundle.test)


def test_decay_ablation_zeros_only_historical_channels():
    full = load_panel(DATA)
    ablated = load_panel(DATA, use_decay=False)
    assert (ablated[SENTIMENT_FEATURES[4:]] == 0).all().all()
    pd.testing.assert_frame_equal(full.drop(columns=SENTIMENT_FEATURES[4:]), ablated.drop(columns=SENTIMENT_FEATURES[4:]))
    bundle = build_datasets(DATA, use_decay=False)
    rebuilt = build_datasets(DATA, use_decay=False, scaler=FeatureScaler.from_dict(bundle.scaler.to_dict()))
    np.testing.assert_allclose(bundle.test[0]['sentiment'], rebuilt.test[0]['sentiment'])


def test_costs_log_returns_delay_and_initial_drawdown():
    dates = pd.date_range('2023-01-02', periods=4)
    market = pd.DataFrame(dict(date=dates, ticker='X', realized_vol_20d=0.3))
    frame = pd.DataFrame(dict(date=dates[:3], ticker='X', trend_prob=[1., 0., 1.],
                              vol_pred=0.3, next_return=np.log1p([.1, -.1, .2]), trend_true=[1, 0, 1], vol_true=.3))
    returns, targets = prepare_panel(frame, market)
    np.testing.assert_allclose(returns.X, [-.1, .2])
    np.testing.assert_allclose(targets['direction_long_short'].X, [1., -1.])
    assert returns.index[0] == dates[2]
    curve = portfolio_backtest(returns, targets['direction_long_short'], 10)
    assert curve.equity.iloc[0] == pytest.approx(.9/1.001)
    assert curve.drawdown.iloc[0] == pytest.approx(.9/1.001-1)
    assert curve.turnover.iloc[1] == pytest.approx(2/1.001)
    assert performance(curve)['win_rate'] == 0


def test_buy_and_hold_only_pays_entry_cost():
    returns = pd.DataFrame([[.1, -.1], [0, 0]], index=pd.date_range('2023-01-02', periods=2), columns=['A', 'B'])
    targets = returns*0+.5
    curve = portfolio_backtest(returns, targets, 10, rebalance=False)
    assert curve.cost.sum() == pytest.approx(.001/1.001)
    assert curve.equity.iloc[-1] == pytest.approx(1/1.001)
    assert curve.turnover.iloc[1] == 0


def test_constant_cash_has_undefined_sharpe_and_win_rate():
    returns = pd.DataFrame({'A':[.1, -.1]}, index=pd.date_range('2023-01-02', periods=2))
    curve = portfolio_backtest(returns, returns*0)
    assert curve.equity.eq(1).all()
    assert np.isnan(performance(curve)['sharpe'])
    assert np.isnan(performance(curve)['win_rate'])


def test_duplicate_and_missing_inputs_rejected():
    frame = pd.read_csv(Path(__file__).resolve().parents[1]/'results'/'pred_mlp_test.csv')
    with pytest.raises(ValueError, match='duplicate'):
        validate_predictions(pd.concat([frame, frame.iloc[:1]]))
    with pytest.raises(ValueError, match='Nonfinite'):
        validate_predictions(frame.assign(vol_pred=np.nan))
    frame = validate_predictions(frame)
    with pytest.raises(ValueError, match='complete'):
        prepare_panel(frame.iloc[1:], pd.read_csv(DATA/'market_features.csv', parse_dates=['date']))


def test_panel_bootstrap_identical_predictions_have_zero_difference():
    frame = pd.read_csv(Path(__file__).resolve().parents[1]/'results'/'pred_mlp_test.csv')
    ci = paired_block_ci(frame, frame.sample(frac=1, random_state=5), repeats=100)
    assert ci['delta_rmse'] == 0
    assert ci['ci_low'] == 0
    assert ci['ci_high'] == 0
    assert not ci['excludes_zero']


def test_no_decay_default_checkpoint_has_distinct_name():
    from train import default_tag, parse_args

    full = default_tag(parse_args([]))
    no_decay = default_tag(parse_args(['--use-decay', 'false']))
    assert no_decay == full + '_nodecay'


def test_fold_test_end_caps_label_realisation():
    bundle = build_datasets(DATA, train_end='2019-12-31', val_end='2020-12-31', test_end='2021-12-31')
    assert max(bundle.test.realised) <= '2021-12-31'
    assert min(bundle.test.sample_dates) > '2020-12-31'
    assert max(bundle.val.realised) < min(bundle.test.sample_dates)
    with pytest.raises(ValueError, match='test_end'):
        build_datasets(DATA, test_end='2022-01-01')


def test_volatility_only_training_leaves_direction_head_untrained():
    import torch
    from torch.utils.data import DataLoader, Subset
    from inference import collect_predictions
    from models import build_model
    from train import run_epoch, selection_value

    bundle = build_datasets(DATA, seq_len=12)
    model = build_model('finsense_vol', n_market=len(bundle.meta['market_features']),
                        n_sentiment=len(bundle.meta['sentiment_features']), seq_len=12, hidden=8)
    before = model.trend_head.weight.detach().clone()
    loader = DataLoader(Subset(bundle.train, list(range(8))), batch_size=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    metrics = run_epoch(model, loader, torch.nn.BCEWithLogitsLoss(), torch.nn.MSELoss(),
                        torch.device('cpu'), 5.0, optimizer=optimizer, scaler=bundle.scaler,
                        task='volatility', trend_prior=0.55)
    assert torch.equal(before, model.trend_head.weight)
    assert model.trend_head.weight.grad is None
    assert np.isfinite(metrics['rmse'])
    assert selection_value(metrics, 'rmse') == -metrics['rmse']
    frame = collect_predictions(model, loader, bundle.scaler, torch.device('cpu'), trend_prior=0.55)['frame']
    np.testing.assert_allclose(frame.trend_prob, 0.55)


def test_within_stock_metrics_distinguish_cross_stock_levels():
    from evaluation_baselines import volatility_diagnostics

    frame = pd.DataFrame(dict(ticker=['A', 'A', 'B', 'B'],
                              vol_true=[1., 3., 9., 11.], vol_pred=[2., 2., 10., 10.]))
    diagnostics = volatility_diagnostics(frame)
    assert diagnostics['within_ticker_r2'] == pytest.approx(0)
    assert diagnostics['between_ticker_variance_share'] > 0.9
    assert np.isnan(diagnostics['within_ticker_corr'])


def test_training_stock_mean_baseline_uses_only_training_targets():
    from evaluation_baselines import fit_baselines, baseline_predictions

    panel = load_panel(DATA)
    bundle = build_datasets(DATA)
    train = panel.iloc[[s.end for s in bundle.train.samples]]
    validation = panel.iloc[[s.end for s in bundle.val.samples]]
    fitted = fit_baselines(train, validation)
    frame = validate_predictions(pd.read_csv(Path(__file__).resolve().parents[1]/'results/member4/pred_mlp_test.csv'))
    output = baseline_predictions(frame, panel, fitted)['train_ticker_mean']
    expected = frame.ticker.map(train.groupby('ticker').target_vol_5d.mean())
    np.testing.assert_allclose(output.vol_pred, expected)
    changed = panel.copy()
    changed.loc[changed.date > '2022-12-31', 'target_vol_5d'] = 9999
    replay = baseline_predictions(frame, changed, fitted)['train_ticker_mean']
    np.testing.assert_allclose(output.vol_pred, replay.vol_pred)


def test_news_grouping_uses_sentiment_eligibility_calendar():
    from run_robustness import news_masks

    frame = pd.DataFrame(dict(news_count=[99, 0], sentiment_news_count=[0, 3], sentiment_neg_mean=[0., 0.8]))
    masks, thresholds = news_masks(frame, frame)
    assert list(masks['no_news']) == [True, False]
    assert list(masks['has_news']) == [False, True]
    assert thresholds['high_news_min'] > 0


def test_corrected_news_volume_uses_eligible_sessions(tmp_path):
    from dataset import MARKET_FEATURES

    original = load_panel(DATA)
    np.testing.assert_allclose(original.eligible_news_count_log, np.log1p(original.sentiment_news_count))
    market = pd.read_csv(DATA/'market_features.csv')
    market['news_count'] = 999999
    market.to_csv(tmp_path/'market_features.csv', index=False)
    (tmp_path/'sentiment_features.csv').write_bytes((DATA/'sentiment_features.csv').read_bytes())
    changed = load_panel(tmp_path)
    pd.testing.assert_frame_equal(original[MARKET_FEATURES], changed[MARKET_FEATURES])
    legacy = load_panel(DATA, feature_policy='legacy_v1')
    np.testing.assert_allclose(legacy.news_count_log, np.log1p(legacy.news_count))


def test_strict_market_inputs_are_independent_of_news_and_sentiment(tmp_path):
    from dataset import STRICT_MARKET_FEATURES

    original = load_panel(DATA, use_sentiment=False)
    market = pd.read_csv(DATA/'market_features.csv')
    market['news_count'] = 999999
    market.to_csv(tmp_path/'market_features.csv', index=False)
    # No sentiment CSV is supplied to the strict market-only entry point.
    changed = load_panel(tmp_path, use_sentiment=False)
    pd.testing.assert_frame_equal(original[STRICT_MARKET_FEATURES], changed[STRICT_MARKET_FEATURES])
    bundle = build_datasets(tmp_path, use_sentiment=False)
    assert len(bundle.meta['market_features']) == 22
    assert bundle.meta['news_count_source'] is None
    assert all('news' not in name and 'sentiment' not in name for name in bundle.meta['market_features'])
    assert bundle.train[0]['sentiment'].shape[1] == 0


@pytest.mark.parametrize('invalid', [-1, 0.5, np.nan])
def test_eligible_news_counts_are_validated(invalid):
    from dataset import add_derived_features

    frame = load_panel(DATA).iloc[:2].copy()
    frame['sentiment_news_count'] = invalid
    with pytest.raises(ValueError, match='Eligible news counts'):
        add_derived_features(frame)


def test_pre_policy_checkpoint_replays_original_feature_contract(tmp_path):
    import torch
    from torch.utils.data import DataLoader
    from dataset import LEGACY_MARKET_FEATURES
    from models import build_model
    from train import parse_args, save_checkpoint, load_checkpoint
    from inference import main, collect_predictions

    args = parse_args(['--model', 'mlp', '--seq-len', '12', '--feature-policy', 'legacy_v1'])
    bundle = build_datasets(DATA, seq_len=12, feature_policy='legacy_v1')
    model = build_model('mlp', n_market=23, n_sentiment=7, seq_len=12)
    path = tmp_path/'legacy.pt'
    save_checkpoint(path, model, args, bundle, {})
    payload = torch.load(path, weights_only=False)
    payload['meta'].pop('feature_policy')
    payload['meta'].pop('news_count_source')
    payload['train_args'].pop('feature_policy')
    torch.save(payload, path)
    output = tmp_path/'predictions.csv'
    main(['--ckpt', str(path), '--out', str(output), '--device', 'cpu'])
    replayed = validate_predictions(pd.read_csv(output))
    restored, _ = load_checkpoint(path, torch.device('cpu'))
    expected = validate_predictions(collect_predictions(restored, DataLoader(bundle.test, batch_size=128),
                                    bundle.scaler, torch.device('cpu'))['frame'])
    np.testing.assert_allclose(replayed.vol_pred, expected.vol_pred)
    np.testing.assert_allclose(replayed.trend_prob, expected.trend_prob)
    assert bundle.meta['market_features'] == LEGACY_MARKET_FEATURES


@pytest.mark.parametrize('model,extra', [('mlp', []), ('lstm', []), ('finsense_vol', ['--fusion', 'market_only'])])
def test_training_entry_point_enforces_strict_market_baseline(model, extra, tmp_path):
    import json
    from train import main
    from inference import main as infer

    results = tmp_path/'results'
    checkpoints = tmp_path/'checkpoints'
    main(['--model', model, '--tag', 'strict', '--hidden', '8', '--epochs', '1', '--max-batches', '1',
          '--out-dir', str(results), '--ckpt-dir', str(checkpoints), *extra])
    metadata = json.loads((results/'strict_metrics.json').read_text())
    assert metadata['config']['n_market'] == 22
    assert metadata['config']['n_sentiment'] == 0
    assert metadata['dataset']['feature_policy'] == 'eligible_news_v2'
    assert metadata['dataset']['news_count_source'] is None
    output = tmp_path/'strict_predictions.csv'
    infer(['--ckpt', str(checkpoints/'strict.pt'), '--out', str(output)])
    assert not validate_predictions(pd.read_csv(output)).empty
