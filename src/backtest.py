"""Daily portfolio backtests with delayed close execution, drift and turnover fees."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import read_predictions

ROOT = Path(__file__).resolve().parents[1]


def portfolio_backtest(returns, targets, cost_bps=10.0, rebalance=True):
    """Simple returns and target fractions indexed by realised return session.

    Cash earns zero. Costs are basis points per unit one-way turnover, charged
    on entry and each rebalance. Holdings drift before the next rebalance.
    The final portfolio is marked to market without forced liquidation.
    """
    if returns.empty or not returns.index.equals(targets.index) or not returns.columns.equals(targets.columns):
        raise ValueError('Returns and targets must have matching nonempty panels')
    if not np.isfinite(returns.to_numpy()).all() or not np.isfinite(targets.to_numpy()).all():
        raise ValueError('Nonfinite portfolio inputs')
    if (returns <= -1).any().any() or not 0 <= cost_bps < 10000 or not np.isfinite(cost_bps):
        raise ValueError('Invalid returns or costs')
    if (targets.abs().sum(axis=1) > 1 + 1e-8).any():
        raise ValueError('Gross exposure exceeds one')
    previous = np.zeros(len(returns.columns))
    equity, peak = 1.0, 1.0
    rows = []
    for i, (date, ret) in enumerate(returns.iterrows()):
        weights = targets.iloc[i].to_numpy() if rebalance or i == 0 else previous
        # Solve fee = rate * |(1-fee)*target - drifted holdings|.
        # Target weights are fractions of post-fee capital, keeping cash funded.
        fee = 0.0
        rate = cost_bps / 10000
        for _ in range(100):
            turnover = float(np.abs((1-fee)*weights-previous).sum())
            updated_fee = turnover*rate
            if abs(updated_fee-fee) < 1e-12:
                fee = updated_fee
                break
            fee = updated_fee
        else:
            raise ValueError('Transaction cost accounting failed to converge')
        gross = float(weights @ ret.to_numpy())
        net = (1-fee)*(1+gross)-1
        if net <= -1:
            raise ValueError('Portfolio equity exhausted')
        equity *= 1+net
        peak = max(peak, equity)
        rows.append(dict(date=date, gross_return=gross, cost=fee, net_return=net,
                         turnover=turnover, gross_exposure=float(np.abs(weights).sum()),
                         equity=equity, drawdown=equity/peak-1))
        previous = weights*(1+ret.to_numpy())/(1+gross)
    return pd.DataFrame(rows)


def performance(curve, periods=252):
    returns = curve.net_return.to_numpy()
    sd = returns.std(ddof=1) if len(returns) > 1 else 0.0
    active = curve.gross_exposure.to_numpy() > 0
    return dict(days=len(returns), total_return=float(curve.equity.iloc[-1]-1),
                annualized_return=float(curve.equity.iloc[-1]**(periods/len(returns))-1),
                annualized_volatility=float(sd*np.sqrt(periods)),
                sharpe=float(returns.mean()/sd*np.sqrt(periods)) if sd > 1e-12 else float('nan'),
                max_drawdown=float(curve.drawdown.min()),
                win_rate=float((returns[active] > 0).mean()) if active.any() else float('nan'),
                active_days=int(active.sum()), total_turnover=float(curve.turnover.sum()),
                mean_gross_exposure=float(curve.gross_exposure.mean()))


def prepare_panel(frame, market, target_vol=0.15):
    """Signal at close t executes at close t+1 and earns return t+1 to t+2.

    Each prediction row already contains return t to t+1, so shift the signal
    one row per ticker before applying it. expm1 converts the log-return label.
    """
    if target_vol <= 0 or not np.isfinite(target_vol):
        raise ValueError('Target volatility must be positive')
    frame = frame.copy()
    dates = sorted(frame.date.unique())
    tickers = sorted(frame.ticker.unique())
    if len(frame) != len(dates)*len(tickers):
        raise ValueError('Backtest requires a complete date/ticker panel')
    calendar = market[market.ticker.isin(tickers)].copy()
    calendar['return_date'] = calendar.groupby('ticker').date.shift(-1)
    known = calendar[calendar.date.between(min(dates), max(dates))]
    if len(known) != len(frame):
        raise ValueError('Prediction panel skips trading sessions')
    joined = frame.merge(calendar[['date', 'ticker', 'return_date', 'realized_vol_20d']], on=['date', 'ticker'], validate='1:1')
    if joined[['return_date', 'realized_vol_20d']].isna().any().any():
        raise ValueError('Cannot map returns to execution calendar')
    n = len(tickers)
    probs = joined.pivot(index='date', columns='ticker', values='trend_prob').sort_index()
    vols = joined.pivot(index='date', columns='ticker', values='vol_pred').reindex_like(probs)
    historical = joined.pivot(index='date', columns='ticker', values='realized_vol_20d').reindex_like(probs)
    returns = np.expm1(joined.pivot(index='date', columns='ticker', values='next_return').reindex_like(probs))
    strategies = dict(
        buy_and_hold=probs*0+1/n,
        equal_weight_daily=probs*0+1/n,
        fixed_exposure_25=probs*0+0.25/n,
        fixed_exposure_50=probs*0+0.50/n,
        fixed_exposure_75=probs*0+0.75/n,
        direction_long_short=(probs.ge(0.5).astype(float)*2-1).shift(1)/n,
        direction_long_cash=probs.ge(0.5).astype(float).shift(1)/n,
        forecast_vol_target=(target_vol/vols.clip(lower=0.01)).clip(upper=1).shift(1)/n,
        historical_vol_target=(target_vol/historical.clip(lower=0.01)).clip(upper=1).shift(1)/n,
    )
    mapping = joined.groupby('date').return_date.agg(['min', 'max'])
    if not mapping['min'].equals(mapping['max']):
        raise ValueError('Tickers have different next trading sessions')
    returns = returns.iloc[1:].copy()
    return_dates = pd.DatetimeIndex(mapping.loc[returns.index, 'min'], name='date')
    returns.index = return_dates
    targets = {}
    for name, weights in strategies.items():
        weights = weights.iloc[1:].copy()
        weights.index = return_dates
        targets[name] = weights
    return returns, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT/'results'/'member4'/'review_v2')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data'/'processed')
    parser.add_argument('--target-vol', type=float, default=0.15)
    args = parser.parse_args()
    out = args.results_dir
    selected = json.loads((out/'validation_selection.json').read_text())['selected']
    market = pd.read_csv(args.data_dir/'market_features.csv', parse_dates=['date'])
    rows, daily, displayed = [], [], {}
    for path in sorted(out.glob('pred_*_test.csv')):
        tag = path.name[len('pred_'):-len('_test.csv')]
        returns, targets = prepare_panel(read_predictions(path), market, args.target_vol)
        for name, weights in targets.items():
            for cost in [0, 10, 25]:
                curve = portfolio_backtest(returns, weights, cost, rebalance=name!='buy_and_hold')
                rows.append(dict(tag=tag, strategy=name, cost_bps=cost, **performance(curve)))
                if cost == 10:
                    daily.append(curve.assign(tag=tag, strategy=name))
                    if tag == selected:
                        displayed[name] = curve
    pd.DataFrame(rows).to_csv(out/'backtest_summary.csv', index=False)
    pd.concat(daily, ignore_index=True).to_csv(out/'equity_curves.csv', index=False)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={'height_ratios':[2, 1]})
    for name in ['buy_and_hold', 'fixed_exposure_50', 'forecast_vol_target', 'historical_vol_target']:
        curve = displayed[name]
        axes[0].plot(curve.date, curve.equity, label=name.replace('_', ' '))
        axes[1].plot(curve.date, curve.drawdown*100)
    axes[0].axhline(1, color='grey', linewidth=0.5)
    axes[0].set(ylabel='Portfolio value', title=f'Validation-selected model: {selected}\nOne-session execution lag, 10 bps one-way costs')
    axes[0].legend(fontsize=9)
    axes[1].set(ylabel='Drawdown (%)', xlabel='Realised return date')
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out/'equity_curve.png', dpi=160)
    plt.close(fig)
    print(pd.DataFrame(rows).query('tag == @selected and cost_bps == 10').to_string(index=False))


if __name__ == '__main__':
    main()
