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
