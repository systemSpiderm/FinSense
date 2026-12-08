"""Frozen expanding-window, multi-seed robustness study for the Phase 5 handover."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import torch

from backtest import performance, portfolio_backtest, prepare_panel
from dataset import build_datasets, load_panel
from evaluate import paired_block_ci, read_predictions, score
from evaluation_baselines import baseline_predictions, fit_baselines
from sentiment_extractor import read_market_keys, read_news, assign_eligible_sessions
import inference
import train

ROOT = Path(__file__).resolve().parents[1]
FOLDS = [dict(name=f'test_{year}', train_end=f'{year-2}-12-31',
              val_end=f'{year-1}-12-31', test_end=f'{year}-12-31') for year in [2021, 2022, 2023]]
CONFIGS = [
    dict(name='mlp', model='mlp', extra=[]),
    dict(name='full', model='finsense_vol', extra=[]),
    dict(name='no_attention', model='finsense_vol', extra=['--attention', 'false']),
    dict(name='no_decay', model='finsense_vol', extra=['--use-decay', 'false']),
    dict(name='market_only', model='finsense_vol', extra=['--use-sentiment', 'false', '--fusion', 'market_only']),
    dict(name='volatility_only', model='finsense_vol', extra=['--task', 'volatility']),
]


def news_masks(frame, training):
    news_cut = max(1.0, float(training.sentiment_news_count.quantile(0.75)))
    informed = training.loc[training.sentiment_news_count > 0, 'sentiment_neg_mean']
    negative_cut = float(informed.quantile(0.75))
    return dict(all=np.ones(len(frame), dtype=bool), no_news=frame.sentiment_news_count.eq(0),
                has_news=frame.sentiment_news_count.gt(0), high_news=frame.sentiment_news_count.ge(news_cut),
                strong_negative_news=frame.sentiment_news_count.gt(0) & frame.sentiment_neg_mean.ge(negative_cut)), dict(
                    high_news_min=news_cut, strong_negative_probability_min=negative_cut)


def audit_news(data_dir, panel):
    news = pd.read_csv(data_dir/'aligned_news.csv', parse_dates=['trading_date', 'news_date'])
    columns = ['sentiment_pos_mean', 'sentiment_neg_mean', 'sentiment_neu_mean']
    active = panel.sentiment_news_count > 0
    raw_keys = read_market_keys(data_dir.parent/'raw'/'market_ohlcv_raw.csv')
    eligible, before, after = assign_eligible_sessions(read_news(data_dir/'aligned_news.csv'), raw_keys)
    counts = eligible.groupby(['date', 'ticker']).size().rename('reconstructed_count').reset_index()
    reconstructed = panel[['date', 'ticker', 'sentiment_news_count']].merge(counts, on=['date', 'ticker'], how='left')
    mismatches = int(reconstructed.sentiment_news_count.ne(reconstructed.reconstructed_count.fillna(0)).sum())
    probability_sum = panel.loc[active, columns].sum(axis=1)
    return dict(headlines=len(news), panel_rows=len(panel),
                date_only_timestamps=True, intraday_release_time_verifiable=False,
                missing_titles=int(news.title.fillna('').str.strip().eq('').sum()),
                duplicate_ticker_date_title=int(news.duplicated(['ticker', 'news_date', 'title']).sum()),
                aligned_before_publication=int((news.trading_date < news.news_date).sum()),
                market_sentiment_count_differences=int((panel.news_count != panel.sentiment_news_count).sum()),
                sentiment_reconstruction_count_mismatches=mismatches,
                excluded_before_calendar=before, excluded_after_calendar=after,
                alignment_convention='Market counts use Member 1 date alignment; sentiment counts use strictly later sessions. Differences are expected.',
                news_day_fraction=float(active.mean()),
                probability_sum_max_error=float((probability_sum-1).abs().max()),
                caveat='Date-only input cannot distinguish pre-close and post-close news. Event groups are observational.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--seeds', type=int, nargs='+', default=[17, 42, 123])
    parser.add_argument('--out-dir', type=Path, default=ROOT/'results'/'member4'/'robustness')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds) or 42 not in args.seeds:
        parser.error('Use positive epochs and distinct seeds including reference seed 42')
    torch.set_num_threads(1)
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_root = ROOT/'checkpoints'/'member4'/'robustness'
    if out != (ROOT/'results'/'member4'/'robustness').resolve():
        checkpoint_root = out/'checkpoints'
    data_dir = ROOT/'data'/'processed'
    panel = load_panel(data_dir)
    market = pd.read_csv(data_dir/'market_features.csv', parse_dates=['date'])
    protocol = dict(folds=FOLDS, configs=CONFIGS, seeds=args.seeds, epochs=args.epochs,
                    lr=0.0005, patience=12, select_metric='rmse', lambda_vol=5.0,
                    block_length=10, bootstrap_repeats=2000, cost_bps=[0, 10, 25],
                    fixed_exposures=[0.25, 0.50, 0.75], retrospective=True,
                    environment=dict(python=platform.python_version(), torch=torch.__version__,
                                     numpy=np.__version__, pandas=pd.__version__),
                    input_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(data_dir.glob('*.csv'))})
    protocol_path = out/'protocol.json'
    if args.resume and protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError('Resume protocol differs from the saved run')
    elif protocol_path.exists():
        raise FileExistsError('Study directory already exists. Use --resume to verify and reuse its protocol.')
    protocol_path.write_text(json.dumps(protocol, indent=2))
    (out/'news_audit.json').write_text(json.dumps(audit_news(data_dir, panel), indent=2))
    scores, ticker_rows, news_rows, backtests, curves, audits, intervals = [], [], [], [], [], [], []
    attention_rows = []
    for fold in FOLDS:
        folder = out/fold['name']
        folder.mkdir(exist_ok=True)
        boundaries = {key:fold[key] for key in ['train_end', 'val_end', 'test_end']}
        bundle = build_datasets(data_dir, **boundaries)
        split_panel = {name:panel.iloc[[sample.end for sample in getattr(bundle, name).samples]]
                       for name in ['train', 'val', 'test']}
        for split in ['train', 'val', 'test']:
            samples = getattr(bundle, split).samples
            audits.append(dict(fold=fold['name'], split=split, samples=len(samples),
                               first_signal=str(min(s.date for s in samples).date()),
                               last_signal=str(max(s.date for s in samples).date()),
                               first_label_realised=str(min(s.realised for s in samples).date()),
                               last_label_realised=str(max(s.realised for s in samples).date())))
        if max(s.realised for s in bundle.train.samples) >= min(s.date for s in bundle.val.samples):
            raise ValueError('Training/validation boundary overlap')
        if max(s.realised for s in bundle.val.samples) >= min(s.date for s in bundle.test.samples):
            raise ValueError('Validation/test boundary overlap')
        fitted = fit_baselines(split_panel['train'], split_panel['val'])
        (folder/'baseline_selection.json').write_text(json.dumps(dict(alpha=fitted['ridge_alpha'], candidates=fitted['candidates']), indent=2))
        frames = {}
        for config in CONFIGS:
            for seed in args.seeds:
                tag = f"{config['name']}_seed{seed}"
                ckpt_dir = checkpoint_root/fold['name']
                ckpt = ckpt_dir/f'{tag}.pt'
                metrics_file = folder/f'{tag}_metrics.json'
                print(f"[{fold['name']}] {tag}", flush=True)
                if not (args.resume and ckpt.exists() and metrics_file.exists()):
                    command = ['--model', config['model'], '--tag', tag, '--epochs', str(args.epochs),
                               '--out-dir', str(folder), '--ckpt-dir', str(ckpt_dir), '--lr', '0.0005',
                               '--lambda-vol', '5', '--patience', '12', '--select-metric', 'rmse',
                               '--seed', str(seed)]
                    for key, value in boundaries.items():
                        command.extend(['--'+key.replace('_', '-'), value])
                    with (folder/f'train_{tag}.log').open('w') as log, redirect_stdout(log):
                        train.main([*command, *config['extra']])
                metadata = json.loads(metrics_file.read_text())
                for split in ['val', 'test']:
                    prediction_path = folder/f'pred_{tag}_{split}.csv'
                    if not (args.resume and prediction_path.exists()):
                        with (folder/f'inference_{tag}_{split}.log').open('w') as log, redirect_stdout(log):
                            inference.main(['--ckpt', str(ckpt), '--split', split, '--out', str(prediction_path)])
                    frame = read_predictions(prediction_path)
                    expected = split_panel[split][['date', 'ticker']].sort_values(['date', 'ticker']).reset_index(drop=True)
                    if not expected.equals(frame[['date', 'ticker']]):
                        raise ValueError('Prediction keys do not match the saved fold')
                    frames[config['name'], seed, split] = frame
                    scores.append(dict(fold=fold['name'], model=config['name'], seed=seed, split=split,
                                       direction_trained=config['name']!='volatility_only', samples=len(frame),
                                       best_epoch=metadata['best_epoch'], **score(frame)))
                    for ticker, group in frame.groupby('ticker'):
                        ticker_rows.append(dict(fold=fold['name'], model=config['name'], seed=seed,
                                                split=split, ticker=ticker, samples=len(group), **score(group)))
                    if split == 'test':
                        enriched = frame.merge(panel[['date', 'ticker', 'sentiment_news_count', 'sentiment_neg_mean']], on=['date', 'ticker'], validate='1:1')
                        masks, thresholds = news_masks(enriched, split_panel['train'])
                        (folder/'news_thresholds.json').write_text(json.dumps(thresholds, indent=2))
                        for group_name, mask in masks.items():
                            group = enriched.loc[mask]
                            if len(group):
                                news_rows.append(dict(fold=fold['name'], model=config['name'], seed=seed,
                                                      group=group_name, samples=len(group), **score(group)))
                path = folder/f'pred_{tag}_test_attention.npz'
                if path.exists():
                    with np.load(path, allow_pickle=True) as arrays:
                        weights = arrays['attention']
                        entropy = -(weights*np.log(np.maximum(weights, 1e-12))).sum(axis=1)/np.log(weights.shape[1])
                        attention_rows.append(dict(fold=fold['name'], model=config['name'], seed=seed,
                                                   normalized_attention_entropy=float(entropy.mean()),
                                                   gate_mean=float(arrays['gate'].mean()) if 'gate' in arrays else float('nan')))
        for split in ['val', 'test']:
            reference = frames['full', 42, split]
            for name, frame in baseline_predictions(reference, panel, fitted).items():
                frame.to_csv(folder/f'pred_{name}_{split}.csv', index=False)
                frames[name, 0, split] = frame
                scores.append(dict(fold=fold['name'], model=name, seed=0, split=split,
                                   direction_trained=False, samples=len(frame), best_epoch=0, **score(frame)))
                for ticker, group in frame.groupby('ticker'):
                    ticker_rows.append(dict(fold=fold['name'], model=name, seed=0, split=split,
                                            ticker=ticker, samples=len(group), **score(group)))
        # Date-block intervals are reported for the fixed reference seed only.
        for reference in ['mlp', 'train_ticker_mean', 'ridge_vol_history']:
            reference_seed = 42 if reference == 'mlp' else 0
            for config in CONFIGS:
                if config['name'] != reference:
                    intervals.append(dict(fold=fold['name'], reference=reference, candidate=config['name'], seed=42,
                        **paired_block_ci(frames[reference, reference_seed, 'test'], frames[config['name'], 42, 'test'])))
        for (name, seed, split), frame in frames.items():
            if split != 'test':
                continue
            returns, targets = prepare_panel(frame, market)
            for strategy, weights in targets.items():
                if strategy.startswith('direction_'):
                    continue
                for cost in [0, 10, 25]:
                    curve = portfolio_backtest(returns, weights, cost, rebalance=strategy!='buy_and_hold')
                    backtests.append(dict(fold=fold['name'], model=name, seed=seed, strategy=strategy,
                                          cost_bps=cost, **performance(curve)))
                    if cost == 10 and seed in [0, 42]:
                        curves.append(curve.assign(fold=fold['name'], model=name, seed=seed, strategy=strategy))
        # Save progress per fold so interruption recovery retains completed summaries.
        pd.DataFrame(scores).to_csv(out/'all_metrics.csv', index=False)
        pd.DataFrame(ticker_rows).to_csv(out/'metrics_by_ticker.csv', index=False)
        pd.DataFrame(news_rows).to_csv(out/'news_group_metrics.csv', index=False)
        pd.DataFrame(backtests).to_csv(out/'backtest_summary.csv', index=False)
        pd.DataFrame(audits).to_csv(out/'split_audit.csv', index=False)
        pd.DataFrame(intervals).to_csv(out/'bootstrap_reference_seed.csv', index=False)
        pd.DataFrame(attention_rows).to_csv(out/'attention_diagnostics.csv', index=False)
        pd.concat(curves, ignore_index=True).to_csv(out/'equity_curves.csv', index=False)
    table = pd.DataFrame(scores)
    metrics = ['rmse', 'mae', 'r2', 'within_ticker_r2', 'within_ticker_corr', 'roc_auc']
    summary = table.groupby(['fold', 'model', 'split'])[metrics].agg(['mean', 'std']).reset_index()
    summary.columns = ['_'.join(filter(None, column)) for column in summary.columns]
    summary.to_csv(out/'seed_summary.csv', index=False)
    test = table.query("split == 'test'")
    paired = []
    for fold in FOLDS:
        fold_test = test.loc[test.fold.eq(fold['name'])]
        full = fold_test.loc[fold_test.model.eq('full')].set_index('seed')
        for config in CONFIGS:
            if config['name'] == 'full':
                continue
            candidate = fold_test.loc[fold_test.model.eq(config['name'])].set_index('seed')
            difference = candidate.rmse-full.rmse
            paired.append(dict(fold=fold['name'], candidate=config['name'], reference='full',
                               seeds=len(difference), mean_delta_rmse=float(difference.mean()),
                               std_delta_rmse=float(difference.std()), seeds_with_lower_rmse=int((difference < 0).sum())))
    pd.DataFrame(paired).to_csv(out/'paired_seed_differences.csv', index=False)
    latest = out/'test_2023'
    manifest = dict(reference_model='full_seed42',
                    rationale='Fixed-seed full architecture for explaining gates and attention; performance comparisons include all seeds and baselines.',
                    forecasts=os.path.relpath(latest/'pred_full_seed42_test.csv', ROOT),
                    attention=os.path.relpath(latest/'pred_full_seed42_test_attention.npz', ROOT),
                    volatility_only_forecasts=os.path.relpath(latest/'pred_volatility_only_seed42_test.csv', ROOT),
                    volatility_only_direction_source='training prior; direction head is untrained',
                    backtest_summary=os.path.relpath(out/'backtest_summary.csv', ROOT),
                    equity_curves=os.path.relpath(out/'equity_curves.csv', ROOT),
                    metrics=os.path.relpath(out/'seed_summary.csv', ROOT))
    (out/'demo_manifest.json').write_text(json.dumps(manifest, indent=2))
    from summarize_robustness import summarize
    summarize(out)
    print(f'Completed robustness study in {out}', flush=True)


if __name__ == '__main__':
    main()
