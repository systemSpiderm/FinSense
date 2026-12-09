"""Evaluate Member 3-compatible predictions with purged split and panel-block checks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import build_datasets, load_panel, TARGET_VOL
from metrics import summarise
from evaluation_baselines import fit_baselines, baseline_predictions, volatility_diagnostics
from run_experiments import CONFIGS

ROOT = Path(__file__).resolve().parents[1]
KEYS = ['date', 'ticker']


def validate_predictions(frame):
    required = KEYS + ['trend_prob', 'vol_pred', 'next_return', 'trend_true', 'vol_true']
    if frame.empty or set(required) - set(frame):
        raise ValueError('Predictions must contain nonempty complete inference rows')
    frame = frame.copy()
    frame['date'] = pd.to_datetime(frame['date'], errors='raise')
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('Missing or duplicate prediction keys')
    numeric = frame[required[2:]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError('Nonfinite predictions or targets')
    if not frame.trend_prob.between(0, 1).all() or not frame.trend_true.isin([0, 1]).all():
        raise ValueError('Invalid probabilities or direction labels')
    if (frame.vol_true < 0).any():
        raise ValueError('Negative volatility labels')
    return frame.sort_values(KEYS).reset_index(drop=True)


def read_predictions(path):
    return validate_predictions(pd.read_csv(path))


def score(frame):
    return {**summarise(frame.trend_true, frame.trend_prob, frame.vol_true, frame.vol_pred),
            **volatility_diagnostics(frame)}


def paired_block_ci(reference, candidate, repeats=2000, block_length=10, seed=42):
    """Resample whole dates in circular moving blocks, retaining every ticker."""
    ref = validate_predictions(reference)
    cand = validate_predictions(candidate)
    if not ref[KEYS].equals(cand[KEYS]):
        raise ValueError('Paired comparisons require identical date/ticker keys')
    if not np.allclose(ref.vol_true, cand.vol_true):
        raise ValueError('Paired targets disagree')
    loss = pd.DataFrame(dict(date=ref.date, ref=(ref.vol_true-ref.vol_pred)**2,
                             cand=(cand.vol_true-cand.vol_pred)**2))
    daily = loss.groupby('date')[['ref', 'cand']].sum().to_numpy()
    counts = loss.groupby('date').size().to_numpy()
    n = len(daily)
    if repeats < 1 or block_length < 1:
        raise ValueError('Bootstrap repetitions and block length must be positive')
    rng = np.random.default_rng(seed)
    deltas = np.empty(repeats)
    for i in range(repeats):
        starts = rng.integers(0, n, size=int(np.ceil(n/block_length)))
        indices = ((starts[:, None] + np.arange(block_length)) % n).ravel()[:n]
        means = daily[indices].sum(axis=0) / counts[indices].sum()
        deltas[i] = np.sqrt(means[1]) - np.sqrt(means[0])
    low, high = np.quantile(deltas, [0.025, 0.975])
    return dict(delta_rmse=score(cand)['rmse']-score(ref)['rmse'],
                ci_low=float(low), ci_high=float(high), excludes_zero=bool(low > 0 or high < 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT/'results'/'member4'/'review_v2')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data'/'processed')
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    out = args.results_dir
    protocol = json.loads((out/'protocol.json').read_text())
    policy = protocol.get('feature_policy', 'legacy_v1')
    bundle = build_datasets(args.data_dir, feature_policy=policy)
    panel = load_panel(args.data_dir, feature_policy=policy)
    audit = []
    for split in ['train', 'val', 'test']:
        samples = getattr(bundle, split).samples
        audit.append(dict(split=split, samples=len(samples),
                          first_signal=str(min(s.date for s in samples).date()),
                          last_signal=str(max(s.date for s in samples).date()),
                          first_label_realised=str(min(s.realised for s in samples).date()),
                          last_label_realised=str(max(s.realised for s in samples).date())))
    assert max(s.realised for s in bundle.train.samples) < min(s.date for s in bundle.val.samples)
    assert max(s.realised for s in bundle.val.samples) < min(s.date for s in bundle.test.samples)
    pd.DataFrame(audit).to_csv(out/'split_audit.csv', index=False)
    selected = json.loads((out/'validation_selection.json').read_text())['selected']
    tags = [c['tag'] for c in CONFIGS] + ['ablation_no_decay', 'tune_full_lr001']
    split_rows = {name: panel.iloc[[sample.end for sample in getattr(bundle, name).samples]]
                  for name in ['train', 'val', 'test']}
    fitted = fit_baselines(split_rows['train'], split_rows['val'])
    (out/'baseline_selection.json').write_text(json.dumps(dict(ridge_alpha=fitted['ridge_alpha'],
        candidates=fitted['candidates']), indent=2))
    rows, grouped, frames = [], [], {}
    for split in ['val', 'test']:
        refs = getattr(bundle, split).samples
        expected = pd.DataFrame([dict(date=s.date, ticker=s.ticker) for s in refs]).sort_values(KEYS).reset_index(drop=True)
        baseline = None
        for tag in tags:
            frame = read_predictions(out/f'pred_{tag}_{split}.csv')
            if not frame[KEYS].equals(expected):
                raise ValueError(f'{tag}/{split} does not match purged split')
            actual = frame.merge(panel[KEYS + [TARGET_VOL, 'target_return_1d', 'target_trend_1d']], on=KEYS, validate='1:1')
            for supplied, source in [('vol_true', TARGET_VOL), ('next_return', 'target_return_1d'), ('trend_true', 'target_trend_1d')]:
                if not np.allclose(actual[supplied], actual[source], rtol=1e-5, atol=1e-6):
                    raise ValueError(f'{tag}/{split}: target mismatch in {supplied}')
            meta = json.loads((out/f'{tag}_metrics.json').read_text())
            model = meta['model']
            sentiment = meta['use_sentiment'] and model not in ['mlp', 'lstm']
            fusion = meta['fusion'] if model == 'finsense_vol' else ('concat' if sentiment else 'market_only')
            attention = model == 'finsense_vol' and meta['attention']
            rows.append(dict(tag=tag, split=split, samples=len(frame), selected_on_validation=tag==selected,
                             model=model, fusion=fusion, attention=attention,
                             use_sentiment=sentiment, use_decay=sentiment and meta['dataset']['use_decay'],
                             best_epoch=meta['best_epoch'], feature_policy=meta['dataset'].get('feature_policy', 'legacy_v1'),
                             market_feature_count=len(meta['dataset']['market_features']),
                             news_count_source=meta['dataset'].get('news_count_source'), **score(frame)))
            for ticker, group in frame.groupby('ticker'):
                grouped.append(dict(tag=tag, split=split, ticker=ticker, samples=len(group), **score(group)))
            frames[tag, split] = frame
            baseline = frame.copy()
        for name, frame in baseline_predictions(baseline, panel, fitted).items():
            rows.append(dict(tag=name, split=split, samples=len(frame), selected_on_validation=False, **score(frame)))
            for ticker, group in frame.groupby('ticker'):
                grouped.append(dict(tag=name, split=split, ticker=ticker, samples=len(group), **score(group)))
            frames[name, split] = frame
            frame.to_csv(out/f'pred_{name}_{split}.csv', index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out/'evaluation_all_splits.csv', index=False)
    table.query("split == 'test'").to_csv(out/'ablation_table.csv', index=False)
    pd.DataFrame(grouped).to_csv(out/'metrics_by_ticker.csv', index=False)
    comparisons = []
    for ref in ['mlp', 'finsense_vol_gated_attn', 'train_ticker_mean', 'ridge_vol_history']:
        for tag in tags:
            if tag != ref:
                comparisons.append(dict(reference=ref, candidate=tag, block_length=10, repeats=args.bootstrap,
                    **paired_block_ci(frames[ref, 'test'], frames[tag, 'test'], repeats=args.bootstrap)))
    pd.DataFrame(comparisons).to_csv(out/'bootstrap_comparison.csv', index=False)
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(args.data_dir.glob('*.csv'))}
    (out/'data_hashes.json').write_text(json.dumps(hashes, indent=2))
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
