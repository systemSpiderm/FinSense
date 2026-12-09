"""Render robustness figures and generate the English Phase 5 handover from saved outputs."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation_paths import validate_write_destination, validate_output_tree
from evaluation_artifacts import read_diagnostic_summary

ROOT = Path(__file__).resolve().parents[1]
MODEL_LABELS = dict(mlp='MLP', full='Full joint model', no_attention='Attention removed',
                    no_decay='Decay removed', market_only='Sentiment branch removed',
                    volatility_only='Volatility-only training', train_prior_mean='Training pooled mean',
                    train_ticker_mean='Training per-stock mean', ridge_vol_history='Ridge on historical volatility',
                    always_up_historical_vol='Historical 20-day volatility')


def point(row, metric):
    mean, std = row[f'{metric}_mean'], row[f'{metric}_std']
    return f'{mean:.3f} ± {std:.3f}' if pd.notna(std) else f'{mean:.3f}'


def summarize(out):
    from run_robustness import require_mutable_output
    require_mutable_output(out.resolve())
    validate_output_tree(out)
    def checked(path):
        return validate_write_destination(path, out)
    protocol = json.loads((out/'protocol.json').read_text())
    corrected = protocol.get('feature_policy', 'legacy_v1') == 'eligible_news_v2'
    result_path = out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else out.as_posix()
    labels = dict(MODEL_LABELS)
    if corrected:
        labels['market_only'] = 'Strict market-only'
    verification = json.loads((out/'verification.json').read_text()) if (out/'verification.json').exists() else None
    verification_text = (f"Verified {verification['tests_passed']} automated tests, {verification['prediction_csvs']} forecast CSVs, "
                         f"{verification['attention_npzs']} aligned attention NPZ files and {verification['portfolio_scenarios']:,} portfolio scenarios."
                         if verification else 'Verification results are recorded in verification.json after the artifact checks complete.')
    policy_text = (
        'The corrected eligible_news_v2 protocol uses log1p(sentiment_news_count) for news volume in multimodal inputs. '
        'MLP, LSTM and strict market-only configurations use 22 price/volume features with all news-derived inputs excluded. '
        'Multimodal configurations use those 22 features plus eligible_news_count_log and seven sentiment channels. '
        'The no-decay variant zeros only the three historical sentiment channels. '
        'Feature names, order, news-count source and policy are stored in each checkpoint. '
        'Historical checkpoints without a policy field use legacy_v1 during inference.'
        if corrected else
        'This archived legacy_v1 protocol uses the original news_count feature across neural configurations. '
        'Its market-only model removes the sentiment branch and retains news_count_log. '
        'The corrected protocol is documented in docs/phase5_handover.md.')
    seed_text = ', '.join(map(str, protocol['seeds']))
    seed_count = len(protocol['seeds'])
    run_count = len(protocol['configs'])*len(protocol['folds'])*seed_count
    summary = pd.read_csv(out/'seed_summary.csv')
    test = summary.query("split == 'test'")
    folds = ['test_2021', 'test_2022', 'test_2023']
    models = list(labels)
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharey=True)
    for axis, metric, title in zip(axes, ['r2', 'within_ticker_r2'], ['Pooled volatility R²', 'Within-stock volatility R²']):
        matrix = test.pivot(index='model', columns='fold', values=f'{metric}_mean').reindex(index=models, columns=folds)
        heatmap = axis.imshow(matrix.to_numpy(), cmap='coolwarm_r', vmin=-0.5, vmax=0.5, aspect='auto')
        axis.set_xticks(range(3), ['2021', '2022', '2023*'])
        axis.set_title(title)
        axis.set_yticks(range(len(models)), [labels[name] for name in models])
        for i, model in enumerate(models):
            for j, fold in enumerate(folds):
                row = test.loc[test.model.eq(model) & test.fold.eq(fold)].iloc[0]
                axis.text(j, i, point(row, metric), ha='center', va='center', fontsize=9,
                          color='white' if abs(row[f'{metric}_mean']) > 0.4 else 'black')
    fig.suptitle(f'Expanding-window evaluation | Mean ± sample SD over seeds {seed_text}\nBaselines are deterministic. *2023 ends in October.', fontsize=12)
    colour_axis = fig.add_axes([0.92, 0.15, 0.02, 0.68])
    fig.colorbar(heatmap, cax=colour_axis, label='R² colour clipped to ±0.5')
    fig.subplots_adjust(left=0.22, right=0.89, top=0.87, bottom=0.09, wspace=0.18)
    fig.savefig(checked(out/'robustness_metrics.png'), dpi=160)
    plt.close(fig)
    backtest = pd.read_csv(out/'backtest_summary.csv')
    strategies = ['forecast_vol_target', 'historical_vol_target', 'fixed_exposure_50', 'equal_weight_daily']
    selected = backtest.query("model == 'full' and seed == 42 and cost_bps == 10")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    positions = np.arange(3)
    for i, strategy in enumerate(strategies):
        values = selected.loc[selected.strategy.eq(strategy)].set_index('fold').reindex(folds)
        label = strategy.replace('_', ' ')
        axes[0].bar(positions+(i-1.5)*0.2, values.sharpe, width=0.2, label=label)
        axes[1].bar(positions+(i-1.5)*0.2, values.max_drawdown*100, width=0.2, label=label)
    for axis in axes:
        axis.set_xticks(positions, ['2021', '2022', '2023*'])
        axis.axhline(0, color='grey', linewidth=0.6)
        axis.grid(axis='y', alpha=0.2)
    axes[0].set_ylabel('Annualised Sharpe ratio')
    axes[1].set_ylabel('Maximum drawdown (%)')
    axes[0].legend(fontsize=8)
    fig.suptitle('Full joint model, reference seed 42 | One-session execution lag | 10 bps costs\n*2023 data through October')
    fig.tight_layout()
    fig.savefig(checked(out/'robustness_backtests.png'), dpi=160)
    plt.close(fig)
    protocol = json.loads((out/'protocol.json').read_text())
    audit = json.loads((out/'news_audit.json').read_text())
    manifest = json.loads((out/'demo_manifest.json').read_text())
    table = ['| Model | 2021 R² | 2022 R² | 2023 R² |', '| --- | --- | --- | --- |']
    for model in models:
        cells = [point(test.loc[test.model.eq(model) & test.fold.eq(fold)].iloc[0], 'r2') for fold in folds]
        table.append('| '+labels[model]+' | '+' | '.join(cells)+' |')
    within = ['| Period | Pooled R² | Within-stock R² | Within-stock correlation |', '| --- | --- | --- | --- |']
    for fold in folds:
        row = test.loc[test.model.eq('full') & test.fold.eq(fold)].iloc[0]
        within.append('| '+fold.replace('test_', '')+' | '+' | '.join(point(row, metric) for metric in ['r2', 'within_ticker_r2', 'within_ticker_corr'])+' |')
    trading = ['| Period | Strategy | Total return | Sharpe | Maximum drawdown |', '| --- | --- | --- | --- | --- |']
    for fold in folds:
        for strategy in strategies:
            row = selected.loc[selected.fold.eq(fold) & selected.strategy.eq(strategy)].iloc[0]
            trading.append(f"| {fold.replace('test_', '')} | {strategy.replace('_', ' ')} | {row.total_return:.2%} | {row.sharpe:.3f} | {row.max_drawdown:.2%} |")
    differences = pd.read_csv(out/'paired_seed_differences.csv')
    paired_table = ['| Period | Variant versus full joint model | Mean ΔRMSE | Seed SD | Seeds with lower RMSE |', '| --- | --- | --- | --- | --- |']
    for _, row in differences.iterrows():
        paired_table.append(f"| {row.fold.replace('test_', '')} | {labels[row.candidate]} | {row.mean_delta_rmse:+.4f} | {row.std_delta_rmse:.4f} | {row.seeds_with_lower_rmse}/{row.seeds} |")
    news = pd.read_csv(out/'news_group_metrics.csv')
    news_summary = news.groupby(['fold', 'model', 'group']).agg(samples=('samples', 'first'),
                    rmse_mean=('rmse', 'mean'), rmse_std=('rmse', 'std')).reset_index()
    news_summary.to_csv(checked(out/'news_group_summary.csv'), index=False)
    news_table = ['| Period | News group | Samples | Full RMSE | Market-only RMSE | No-decay RMSE |',
                  '| --- | --- | --- | --- | --- | --- |']
    for fold in folds:
        for group in ['no_news', 'high_news', 'strong_negative_news']:
            cells = []
            for model in ['full', 'market_only', 'no_decay']:
                row = news_summary.loc[news_summary.fold.eq(fold) & news_summary.group.eq(group) & news_summary.model.eq(model)].iloc[0]
                cells.append(f'{row.rmse_mean:.4f} ± {row.rmse_std:.4f}')
            news_table.append(f"| {fold.replace('test_', '')} | {group.replace('_', ' ')} | {row.samples} | "+' | '.join(cells)+' |')
    attention = read_diagnostic_summary(out/'attention_diagnostics.csv')
    attention_table = ['| Period | Full model attention entropy | Mean market gate |', '| --- | --- | --- |']
    def optional_mean(values):
        mean = values.mean()
        return f'{mean:.3f}' if pd.notna(mean) else 'N/A'
    for fold in folds:
        group = attention.loc[attention.fold.eq(fold) & attention.model.eq('full')]
        attention_table.append(f"| {fold.replace('test_', '')} | {optional_mean(group.normalized_attention_entropy)} | {optional_mean(group.gate_mean)} |")
    availability_text = ('No optional attention or gate artifacts were available for this study.'
                         if attention.empty else 'Diagnostic averages use available artifacts; missing arrays are reported as N/A.')
    interpretation = []
    full_rows = test.loc[test.model.eq('full')].set_index('fold')
    for name in ['mlp', 'market_only', 'train_ticker_mean', 'ridge_vol_history']:
        comparison = test.loc[test.model.eq(name)].set_index('fold')
        wins = int((full_rows.rmse_mean < comparison.rmse_mean).sum())
        interpretation.append(f"- The full joint model has lower mean RMSE than {labels[name]} in {wins} of the three periods.")
    vol_rows = test.loc[test.model.eq('volatility_only')].set_index('fold')
    vol_wins = int((vol_rows.rmse_mean < full_rows.rmse_mean).sum())
    interpretation.append(f"- Volatility-only training has lower mean RMSE than joint training in {vol_wins} of the three periods. The paired-seed table quantifies the differences.")
    direction = pd.read_csv(out/'all_metrics.csv').query("split == 'test' and model == 'full'")
    direction_table = ['| Period | Full model AUC, mean ± SD | Full model accuracy, mean ± SD | Always-up accuracy |',
                       '| --- | --- | --- | --- |']
    raw = pd.read_csv(out/'all_metrics.csv')
    for fold in folds:
        rows = direction.loc[direction.fold.eq(fold)]
        baseline = raw.loc[raw.fold.eq(fold) & raw.model.eq('always_up_historical_vol') & raw.split.eq('test')].iloc[0]
        direction_table.append(f"| {fold.replace('test_', '')} | {rows.roc_auc.mean():.3f} ± {rows.roc_auc.std():.3f} | {rows.accuracy.mean():.3f} ± {rows.accuracy.std():.3f} | {baseline.accuracy:.3f} |")
    report = f'''# Phase 4 extended evaluation and Phase 5 handover

The extended evaluation is complete on branch `feature/member-4-evaluation`, based on Member 3 commit `e5713ba`. The implementation, generated results and run manifests are included in this branch. The branch entry point is [Phase 4 evaluation](https://github.com/systemSpiderm/FinSense/tree/feature/member-4-evaluation).

## What has been completed

- Formal training-only baselines for pooled mean volatility, per-stock mean volatility, historical 20-day volatility and Ridge regression on historical 5-, 10- and 20-day volatility.
- Pooled metrics, per-stock metrics and within-stock diagnostic metrics.
- Fixed 25%, 50% and 75% equity-exposure backtests, alongside buy-and-hold, daily equal weighting and volatility-based sizing.
- Three expanding-window evaluation periods and {seed_count} training seeds for six neural configurations, giving {run_count} complete training runs.
- A volatility-only objective, with its direction output explicitly represented by the training-period class prior.
- News eligibility and probability audits, training-defined news subgroups and attention diagnostics.

{policy_text}

## Evaluation protocol

| Test period | Training label cutoff | Validation label cutoff | Test label cutoff |
| --- | --- | --- | --- |
| 2021 | 2019-12-31 | 2020-12-31 | 2021-12-31 |
| 2022 | 2020-12-31 | 2021-12-31 | 2022-12-31 |
| 2023 | 2021-12-31 | 2022-12-31 | 2023-12-31, limited by data ending in October |

A sample enters a split only when its complete five-session label belongs to that split and its forecast date follows the preceding cutoff. Standardisation and baseline coefficients use training data. Ridge regularisation is selected on validation data. All robustness neural models use learning rate 0.0005, a maximum of {protocol['epochs']} epochs, early-stopping patience 12 and seeds {seed_text}. The checkpoint criterion is validation volatility RMSE for every neural variant. The learning-rate scheduler monitors the corresponding validation objective loss.

The review correction is documented in `docs/review_response.md`. Historical results at `results/member4/robustness/` retain their archived feature policy. Corrected results at `results/member4/review_v2/robustness/` use eligible_news_v2. `methodology_comparison.csv` pairs archived and corrected metrics by fold, model, seed and split. The initial model matrix selects checkpoints by joint validation loss, while this robustness study selects by validation volatility RMSE.

The universe contains AAPL, AMZN, MSFT, NVDA and TSLA. These are retrospective historical evaluations. The data periods have already been examined during project development. There is no untouched future evaluation period in this study.

## Volatility results

Values below are test-period pooled R². The uncertainty shown is the sample standard deviation across {seed_count} training seeds. Baselines have one deterministic result per period.

{chr(10).join(table)}

The following table separates pooled prediction performance from within-stock temporal performance for the full joint model.

{chr(10).join(within)}

Within-stock R² uses the sum of deviations from each stock's realised evaluation-period mean as its denominator. Those realised means are used only for diagnosis. The deployable per-stock mean baseline uses training-period targets. Positive pooled R² can reflect differences between stocks' typical volatility levels. Per-stock and within-stock metrics are therefore part of the evidence needed to assess temporal forecasting.

## Interpretation for the presentation

{chr(10).join(interpretation)}

These counts are descriptive comparisons across three historical periods. The period-specific tables, seed variability and within-stock metrics define the scope of the result. The evidence supports discussion of market-regime sensitivity and the incremental value of sentiment relative to simple baselines. The architecture and preprocessing pipeline are reproducible project outputs.

The full joint model's direction results are included below for context.

{chr(10).join(direction_table)}

## Paired training-seed comparisons

ΔRMSE is the variant's RMSE minus the full joint model's RMSE for the same fold and seed. Negative values indicate lower error. These summaries describe training variability over {seed_count} seeds. They are separate from the date-block confidence intervals.

{chr(10).join(paired_table)}

`bootstrap_reference_seed.csv` contains paired circular moving-date-block intervals for the fixed reference seed 42. Blocks contain ten trading dates and retain all stocks for each date. The study uses 2,000 replicates. Intervals are pointwise 95% intervals, with no multiple-comparison adjustment. They condition on one fitted seed and do not quantify the full joint uncertainty across seeds, periods and stocks.

## Portfolio results

The table below uses the full joint model with reference seed 42 and 10 bps per unit one-way turnover. Forecasts formed from date t execute at the following close and earn the subsequent close-to-close return. Log-return labels are converted with `expm1`. Costs include entry and rebalancing, with drifted holdings and post-fee capital accounting. Cash earns zero. Portfolio gross exposure is capped at one for the target weights.

{chr(10).join(trading)}

The volatility sizing rule allocates `min(1, 0.15 / max(predicted_volatility, 0.01)) / N` to each stock. Historical volatility uses the same rule. Fixed-exposure baselines rebalance to equal stock weights at 25%, 50% or 75% total equity exposure. All rules are fixed across folds. Full cost sensitivity at 0, 10 and 25 bps is available in `backtest_summary.csv`. Reduced exposure affects both return and risk, so the fixed-exposure comparisons are part of the performance assessment.

Sharpe ratios use daily portfolio net returns and a zero risk-free rate. Win rate means the fraction of invested days with positive net returns. Drawdown includes starting equity of one. The terminal portfolio is marked to market. Financing charges, short-borrow fees, separate dividend cash flows, taxes and market impact beyond the stated turnover costs are outside the simulation. The 2023 observation period is shorter than a year.

## News and attention diagnostics

The audit contains {audit['headlines']:,} headlines and {audit['panel_rows']:,} market-panel rows. There are {audit['missing_titles']} missing titles, {audit['duplicate_ticker_date_title']} duplicate ticker/date/title rows, and {audit['sentiment_reconstruction_count_mismatches']} mismatches after reconstructing Member 2's eligible-session counts. The maximum active-news probability-sum error is {audit['probability_sum_max_error']:.2e}.

Member 1's `news_count` follows its date-alignment convention. Member 2's `sentiment_news_count` admits headlines on strictly later sessions than publication dates. Their counts differ on {audit['market_sentiment_count_differences']:,} rows, as expected under these conventions. News subgroups use `sentiment_news_count`. High-news and strong-negative thresholds are fitted separately from each fold's training data and recorded in `news_thresholds.json`.

The source archive has publication dates without intraday release times. Eligible news is admitted only on a strictly later trading session. Corrected news-volume inputs use that same calendar, and strict market-only models exclude news inputs. Purged splitting controls overlapping label horizons. Backtests defer execution by one trading session. Exact intraday release times remain unavailable in the source archive.

`news_group_metrics.csv` reports descriptive results for all days, no-news days, eligible-news days, high-news days and strong-negative-news days. Groups overlap and their samples are observational. No-news sessions have no newly eligible headlines that day, while decayed sentiment from earlier sessions can remain. In the corrected study, the strict market-only FinSense variant removes both the sentiment branch and the news-volume input. This comparison measures the joint contribution of those news-derived inputs. The no-decay variant isolates the historical sentiment channels while retaining eligible news volume and daily sentiment.

The following group comparisons show mean ± SD of RMSE across the {seed_count} training seeds. Group definitions are fixed by each fold's training thresholds.

{chr(10).join(news_table)}

`news_group_summary.csv` contains the corresponding aggregate table for every group and model.

`attention_diagnostics.csv` reports mean normalized entropy for each available attention array. An entropy close to one corresponds to diffuse weights. Attention weights and gates describe the fitted computation and require this quantitative context when used in case studies.

The following attention and gate values are averaged across available training seeds. {availability_text}

{chr(10).join(attention_table)}

The stored gate is the market-branch coefficient `g` in `g * market + (1 - g) * sentiment`. Larger values place more weight on the market branch within this fusion operation. The volatility head also has a linear skip from the most recent inputs, so temporal attention describes the encoded sequence path and covers only part of the prediction computation.

## Phase 5 integration contract

Use `{result_path}/run_manifest.json` to match forecast CSVs, attention arrays and gate arrays for all three test periods. It lists the reference runs, the model and seed for every prediction file, and the aggregate R² values. Use `{result_path}/demo_manifest.json` for the default demo entry point. Its fixed reference model is `full_seed42` in the 2023 fold. This choice provides the full architecture for explaining gates and attention. Performance tables include every seed and baseline.

| Resource | Path relative to the repository root |
| --- | --- |
| Reference forecast CSV | `{manifest['forecasts']}` |
| Matching attention and gate arrays | `{manifest['attention'] or manifest.get('gate') or 'Unavailable'}` |
| Volatility-only forecast CSV | `{manifest['volatility_only_forecasts']}` |
| All fold and seed metrics | `{result_path}/all_metrics.csv` |
| Mean and SD summaries | `{manifest['metrics']}` |
| Per-stock metrics | `{result_path}/metrics_by_ticker.csv` |
| Backtest summary | `{manifest['backtest_summary']}` |
| Daily equity and drawdown | `{manifest['equity_curves']}` |
| Metric comparison figure | `{result_path}/robustness_metrics.png` |
| Portfolio comparison figure | `{result_path}/robustness_backtests.png` |

Forecast CSV columns include `date`, `ticker`, `trend_prob`, `trend_pred`, `vol_pred`, `next_return`, `trend_true` and `vol_true`. `date` is the last input-session date. `vol_pred` and `vol_true` are annualised five-session forward volatility in decimal units, so 0.20 represents 20%. `next_return` is the log return from that input date to the following close and is an evaluation label.

For volatility-only runs, `trend_prob` is the training class prior. The direction head has no training signal. The demo should label the task as volatility-only and present its volatility outputs.

The NPZ arrays are row-aligned with the corresponding CSV as stored, ordered by ticker then date. They contain `attention`, optional `gate`, `dates` and `tickers`. Apply the same row mask or sorting permutation to the CSV and arrays when filtering or reordering. The evaluation reader sorts by date then ticker, so use raw CSV row order when loading arrays for the demo. The 20 columns run from the oldest to the newest input session. Reconstruct those dates from the ticker-specific trading calendar ending at the CSV date. When overlaying headlines, use Member 2's strictly-later eligibility convention recorded in `sentiment_extractor.assign_eligible_sessions`. Checkpoint and protocol metadata record fold boundaries and task type. Historical context windows may include dates from the preceding split.

Daily equity rows are indexed by realised return date. They can be filtered by `fold`, `model`, `seed` and `strategy`. Only reference seed 42 and deterministic baselines are included in the daily equity export to keep its size manageable. The backtest summary includes every seed and all three transaction-cost assumptions.

## Reproduction and verification

{verification_text}

Use Python 3.12 with the versions recorded in `protocol.json`. The validated environment uses PyTorch 2.6.0, NumPy 1.26.4, pandas 2.2.2, scikit-learn 1.5.1 and matplotlib 3.9.2.

Saved CSV and NPZ files can be used immediately in a fresh checkout. Full regeneration uses the following commands.

```bash
python -m pytest -q
python src/run_member4.py --epochs 50
python src/run_robustness.py --resume
```

When corrected experiment checkpoints already exist, `python src/run_member4.py --skip-training` rebuilds their inference and evaluation outputs. To replay archived runs, pass `--feature-policy legacy_v1` and their original `--out-dir` explicitly.

For a new robustness output directory, omit `--resume` and optionally pass `--out-dir`. Completed checkpoints and predictions are reused only with `--resume` and a matching protocol. Corrected checkpoints are in `checkpoints/member4/review_v2/robustness/` and follow the repository's Git ignore rules. Regenerating them requires the full training run.

```bash
python src/summarize_robustness.py
```

The summary command regenerates the figures and this handover from saved result tables. Input CSV hashes, run parameters, split audits and environment versions are recorded with the results.
'''
    checked(out/'phase5_handover.md').write_text(report, encoding='utf-8')
    print(f'Generated figures and English handover in {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=ROOT/'runs'/'member4'/'robustness')
    summarize(parser.parse_args().out_dir)


if __name__ == '__main__':
    main()
