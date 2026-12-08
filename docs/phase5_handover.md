# Phase 4 extended evaluation and Phase 5 handover

The extended evaluation is complete on branch `feature/member-4-evaluation`, based on Member 3 commit `e5713ba`. The implementation, generated results and run manifests are included in this branch. The branch entry point is [Phase 4 evaluation](https://github.com/systemSpiderm/FinSense/tree/feature/member-4-evaluation).

## What has been completed

- Formal training-only baselines for pooled mean volatility, per-stock mean volatility, historical 20-day volatility and Ridge regression on historical 5-, 10- and 20-day volatility.
- Pooled metrics, per-stock metrics and within-stock diagnostic metrics.
- Fixed 25%, 50% and 75% equity-exposure backtests, alongside buy-and-hold, daily equal weighting and volatility-based sizing.
- Three expanding-window evaluation periods and 3 training seeds for six neural configurations, giving 54 complete training runs.
- A volatility-only objective, with its direction output explicitly represented by the training-period class prior.
- News eligibility and probability audits, training-defined news subgroups and attention diagnostics.

The corrected eligible_news_v2 protocol uses log1p(sentiment_news_count) for news volume in multimodal inputs. MLP, LSTM and strict market-only configurations use 22 price/volume features with all news-derived inputs excluded. Multimodal configurations use those 22 features plus eligible_news_count_log and seven sentiment channels. The no-decay variant zeros only the three historical sentiment channels. Feature names, order, news-count source and policy are stored in each checkpoint. Historical checkpoints without a policy field use legacy_v1 during inference.

## Evaluation protocol

| Test period | Training label cutoff | Validation label cutoff | Test label cutoff |
| --- | --- | --- | --- |
| 2021 | 2019-12-31 | 2020-12-31 | 2021-12-31 |
| 2022 | 2020-12-31 | 2021-12-31 | 2022-12-31 |
| 2023 | 2021-12-31 | 2022-12-31 | 2023-12-31, limited by data ending in October |

A sample enters a split only when its complete five-session label belongs to that split and its forecast date follows the preceding cutoff. Standardisation and baseline coefficients use training data. Ridge regularisation is selected on validation data. All robustness neural models use learning rate 0.0005, a maximum of 50 epochs, early-stopping patience 12 and seeds 17, 42, 123. The checkpoint criterion is validation volatility RMSE for every neural variant. The learning-rate scheduler monitors the corresponding validation objective loss.

The review correction is documented in `docs/review_response.md`. Historical results at `results/member4/robustness/` retain their archived feature policy. Corrected results at `results/member4/review_v2/robustness/` use eligible_news_v2. `methodology_comparison.csv` pairs archived and corrected metrics by fold, model, seed and split. The initial model matrix selects checkpoints by joint validation loss, while this robustness study selects by validation volatility RMSE.

The universe contains AAPL, AMZN, MSFT, NVDA and TSLA. These are retrospective historical evaluations. The data periods have already been examined during project development. There is no untouched future evaluation period in this study.

## Volatility results

Values below are test-period pooled R². The uncertainty shown is the sample standard deviation across 3 training seeds. Baselines have one deterministic result per period.

| Model | 2021 R² | 2022 R² | 2023 R² |
| --- | --- | --- | --- |
| MLP | 0.292 ± 0.025 | 0.276 ± 0.013 | 0.174 ± 0.012 |
| Full joint model | 0.264 ± 0.011 | 0.287 ± 0.022 | 0.182 ± 0.028 |
| Attention removed | 0.279 ± 0.007 | 0.266 ± 0.005 | 0.196 ± 0.014 |
| Decay removed | 0.324 ± 0.010 | 0.237 ± 0.117 | 0.187 ± 0.018 |
| Strict market-only | 0.319 ± 0.016 | 0.301 ± 0.009 | 0.173 ± 0.023 |
| Volatility-only training | 0.264 ± 0.009 | 0.300 ± 0.001 | 0.182 ± 0.029 |
| Training pooled mean | -0.024 | -0.115 | -0.030 |
| Training per-stock mean | 0.289 | 0.089 | 0.191 |
| Ridge on historical volatility | 0.331 | 0.162 | 0.171 |
| Historical 20-day volatility | 0.290 | 0.128 | 0.056 |

The following table separates pooled prediction performance from within-stock temporal performance for the full joint model.

| Period | Pooled R² | Within-stock R² | Within-stock correlation |
| --- | --- | --- | --- |
| 2021 | 0.264 ± 0.011 | -0.087 ± 0.016 | 0.290 ± 0.010 |
| 2022 | 0.287 ± 0.022 | 0.011 ± 0.030 | 0.272 ± 0.011 |
| 2023 | 0.182 ± 0.028 | -0.160 ± 0.040 | 0.082 ± 0.027 |

Within-stock R² uses the sum of deviations from each stock's realised evaluation-period mean as its denominator. Those realised means are used only for diagnosis. The deployable per-stock mean baseline uses training-period targets. Positive pooled R² can reflect differences between stocks' typical volatility levels. Per-stock and within-stock metrics are therefore part of the evidence needed to assess temporal forecasting.

## Interpretation for the presentation

- The full joint model has lower mean RMSE than MLP in 2 of the three periods.
- The full joint model has lower mean RMSE than Strict market-only in 1 of the three periods.
- The full joint model has lower mean RMSE than Training per-stock mean in 1 of the three periods.
- The full joint model has lower mean RMSE than Ridge on historical volatility in 2 of the three periods.
- Volatility-only training has lower mean RMSE than joint training in 1 of the three periods. The paired-seed table quantifies the differences.

These counts are descriptive comparisons across three historical periods. The period-specific tables, seed variability and within-stock metrics define the scope of the result. The evidence supports discussion of market-regime sensitivity and the incremental value of sentiment relative to simple baselines. The architecture and preprocessing pipeline are reproducible project outputs.

The full joint model's direction results are included below for context.

| Period | Full model AUC, mean ± SD | Full model accuracy, mean ± SD | Always-up accuracy |
| --- | --- | --- | --- |
| 2021 | 0.512 ± 0.005 | 0.534 ± 0.002 | 0.537 |
| 2022 | 0.451 ± 0.009 | 0.469 ± 0.003 | 0.472 |
| 2023 | 0.506 ± 0.018 | 0.545 ± 0.000 | 0.545 |

## Paired training-seed comparisons

ΔRMSE is the variant's RMSE minus the full joint model's RMSE for the same fold and seed. Negative values indicate lower error. These summaries describe training variability over 3 seeds. They are separate from the date-block confidence intervals.

| Period | Variant versus full joint model | Mean ΔRMSE | Seed SD | Seeds with lower RMSE |
| --- | --- | --- | --- | --- |
| 2021 | MLP | -0.0034 | 0.0019 | 3/3 |
| 2021 | Attention removed | -0.0018 | 0.0009 | 3/3 |
| 2021 | Decay removed | -0.0072 | 0.0008 | 3/3 |
| 2021 | Strict market-only | -0.0065 | 0.0024 | 3/3 |
| 2021 | Volatility-only training | +0.0000 | 0.0002 | 1/3 |
| 2022 | MLP | +0.0015 | 0.0017 | 1/3 |
| 2022 | Attention removed | +0.0028 | 0.0034 | 1/3 |
| 2022 | Decay removed | +0.0063 | 0.0122 | 1/3 |
| 2022 | Strict market-only | -0.0020 | 0.0037 | 2/3 |
| 2022 | Volatility-only training | -0.0018 | 0.0031 | 2/3 |
| 2023 | MLP | +0.0009 | 0.0021 | 1/3 |
| 2023 | Attention removed | -0.0016 | 0.0048 | 2/3 |
| 2023 | Decay removed | -0.0005 | 0.0012 | 2/3 |
| 2023 | Strict market-only | +0.0011 | 0.0056 | 1/3 |
| 2023 | Volatility-only training | +0.0000 | 0.0001 | 1/3 |

`bootstrap_reference_seed.csv` contains paired circular moving-date-block intervals for the fixed reference seed 42. Blocks contain ten trading dates and retain all stocks for each date. The study uses 2,000 replicates. Intervals are pointwise 95% intervals, with no multiple-comparison adjustment. They condition on one fitted seed and do not quantify the full joint uncertainty across seeds, periods and stocks.

## Portfolio results

The table below uses the full joint model with reference seed 42 and 10 bps per unit one-way turnover. Forecasts formed from date t execute at the following close and earn the subsequent close-to-close return. Log-return labels are converted with `expm1`. Costs include entry and rebalancing, with drifted holdings and post-fee capital accounting. Cash earns zero. Portfolio gross exposure is capped at one for the target weights.

| Period | Strategy | Total return | Sharpe | Maximum drawdown |
| --- | --- | --- | --- | --- |
| 2021 | forecast vol target | 25.84% | 2.113 | -6.41% |
| 2021 | historical vol target | 29.57% | 2.168 | -7.31% |
| 2021 | fixed exposure 50 | 26.80% | 1.854 | -9.39% |
| 2021 | equal weight daily | 57.91% | 1.855 | -18.13% |
| 2022 | forecast vol target | -18.72% | -1.401 | -18.72% |
| 2022 | historical vol target | -16.32% | -1.231 | -16.33% |
| 2022 | fixed exposure 50 | -23.80% | -1.152 | -23.80% |
| 2022 | equal weight daily | -44.61% | -1.150 | -44.61% |
| 2023 | forecast vol target | 25.46% | 2.476 | -6.76% |
| 2023 | historical vol target | 26.34% | 2.510 | -6.55% |
| 2023 | fixed exposure 50 | 35.68% | 2.740 | -6.54% |
| 2023 | equal weight daily | 81.10% | 2.741 | -13.03% |

The volatility sizing rule allocates `min(1, 0.15 / max(predicted_volatility, 0.01)) / N` to each stock. Historical volatility uses the same rule. Fixed-exposure baselines rebalance to equal stock weights at 25%, 50% or 75% total equity exposure. All rules are fixed across folds. Full cost sensitivity at 0, 10 and 25 bps is available in `backtest_summary.csv`. Reduced exposure affects both return and risk, so the fixed-exposure comparisons are part of the performance assessment.

Sharpe ratios use daily portfolio net returns and a zero risk-free rate. Win rate means the fraction of invested days with positive net returns. Drawdown includes starting equity of one. The terminal portfolio is marked to market. Financing charges, short-borrow fees, separate dividend cash flows, taxes and market impact beyond the stated turnover costs are outside the simulation. The 2023 observation period is shorter than a year.

## News and attention diagnostics

The audit contains 14,607 headlines and 7,230 market-panel rows. There are 0 missing titles, 0 duplicate ticker/date/title rows, and 0 mismatches after reconstructing Member 2's eligible-session counts. The maximum active-news probability-sum error is 1.35e-07.

Member 1's `news_count` follows its date-alignment convention. Member 2's `sentiment_news_count` admits headlines on strictly later sessions than publication dates. Their counts differ on 5,366 rows, as expected under these conventions. News subgroups use `sentiment_news_count`. High-news and strong-negative thresholds are fitted separately from each fold's training data and recorded in `news_thresholds.json`.

The source archive has publication dates without intraday release times. Eligible news is admitted only on a strictly later trading session. Corrected news-volume inputs use that same calendar, and strict market-only models exclude news inputs. Purged splitting controls overlapping label horizons. Backtests defer execution by one trading session. Exact intraday release times remain unavailable in the source archive.

`news_group_metrics.csv` reports descriptive results for all days, no-news days, eligible-news days, high-news days and strong-negative-news days. Groups overlap and their samples are observational. No-news sessions have no newly eligible headlines that day, while decayed sentiment from earlier sessions can remain. In the corrected study, the strict market-only FinSense variant removes both the sentiment branch and the news-volume input. This comparison measures the joint contribution of those news-derived inputs. The no-decay variant isolates the historical sentiment channels while retaining eligible news volume and daily sentiment.

The following group comparisons show mean ± SD of RMSE across the 3 training seeds. Group definitions are fixed by each fold's training thresholds.

| Period | News group | Samples | Full RMSE | Market-only RMSE | No-decay RMSE |
| --- | --- | --- | --- | --- | --- |
| 2021 | no news | 230 | 0.1749 ± 0.0010 | 0.1705 ± 0.0014 | 0.1690 ± 0.0016 |
| 2021 | high news | 689 | 0.1708 ± 0.0016 | 0.1650 ± 0.0022 | 0.1637 ± 0.0010 |
| 2021 | strong negative news | 235 | 0.1741 ± 0.0013 | 0.1682 ± 0.0023 | 0.1690 ± 0.0017 |
| 2022 | no news | 166 | 0.2081 ± 0.0060 | 0.2026 ± 0.0044 | 0.2211 ± 0.0232 |
| 2022 | high news | 799 | 0.1906 ± 0.0021 | 0.1902 ± 0.0004 | 0.1943 ± 0.0123 |
| 2022 | strong negative news | 432 | 0.1903 ± 0.0033 | 0.1876 ± 0.0008 | 0.2010 ± 0.0191 |
| 2023 | no news | 108 | 0.2381 ± 0.0048 | 0.2385 ± 0.0034 | 0.2376 ± 0.0032 |
| 2023 | high news | 464 | 0.1645 ± 0.0025 | 0.1666 ± 0.0030 | 0.1643 ± 0.0016 |
| 2023 | strong negative news | 338 | 0.1586 ± 0.0016 | 0.1622 ± 0.0022 | 0.1584 ± 0.0012 |

`news_group_summary.csv` contains the corresponding aggregate table for every group and model.

`attention_diagnostics.csv` reports mean normalized entropy for each available attention array. An entropy close to one corresponds to diffuse weights. Attention weights and gates describe the fitted computation and require this quantitative context when used in case studies.

The following attention and gate values are averaged across the 3 training seeds.

| Period | Full model attention entropy | Mean market gate |
| --- | --- | --- |
| 2021 | 0.948 | 0.542 |
| 2022 | 0.888 | 0.703 |
| 2023 | 0.980 | 0.677 |

The stored gate is the market-branch coefficient `g` in `g * market + (1 - g) * sentiment`. Larger values place more weight on the market branch within this fusion operation. The volatility head also has a linear skip from the most recent inputs, so temporal attention describes the encoded sequence path and covers only part of the prediction computation.

## Phase 5 integration contract

Use `results/member4/review_v2/robustness/run_manifest.json` to match forecast CSVs, attention arrays and gate arrays for all three test periods. It lists the reference runs, the model and seed for every prediction file, and the aggregate R² values. Use `results/member4/review_v2/robustness/demo_manifest.json` for the default demo entry point. Its fixed reference model is `full_seed42` in the 2023 fold. This choice provides the full architecture for explaining gates and attention. Performance tables include every seed and baseline.

| Resource | Path relative to the repository root |
| --- | --- |
| Reference forecast CSV | `results/member4/review_v2/robustness/test_2023/pred_full_seed42_test.csv` |
| Matching attention and gate arrays | `results/member4/review_v2/robustness/test_2023/pred_full_seed42_test_attention.npz` |
| Volatility-only forecast CSV | `results/member4/review_v2/robustness/test_2023/pred_volatility_only_seed42_test.csv` |
| All fold and seed metrics | `results/member4/review_v2/robustness/all_metrics.csv` |
| Mean and SD summaries | `results/member4/review_v2/robustness/seed_summary.csv` |
| Per-stock metrics | `results/member4/review_v2/robustness/metrics_by_ticker.csv` |
| Backtest summary | `results/member4/review_v2/robustness/backtest_summary.csv` |
| Daily equity and drawdown | `results/member4/review_v2/robustness/equity_curves.csv` |
| Metric comparison figure | `results/member4/review_v2/robustness/robustness_metrics.png` |
| Portfolio comparison figure | `results/member4/review_v2/robustness/robustness_backtests.png` |

Forecast CSV columns include `date`, `ticker`, `trend_prob`, `trend_pred`, `vol_pred`, `next_return`, `trend_true` and `vol_true`. `date` is the last input-session date. `vol_pred` and `vol_true` are annualised five-session forward volatility in decimal units, so 0.20 represents 20%. `next_return` is the log return from that input date to the following close and is an evaluation label.

For volatility-only runs, `trend_prob` is the training class prior. The direction head has no training signal. The demo should label the task as volatility-only and present its volatility outputs.

The NPZ arrays are row-aligned with the corresponding CSV as stored, ordered by ticker then date. They contain `attention`, optional `gate`, `dates` and `tickers`. Apply the same row mask or sorting permutation to the CSV and arrays when filtering or reordering. The evaluation reader sorts by date then ticker, so use raw CSV row order when loading arrays for the demo. The 20 columns run from the oldest to the newest input session. Reconstruct those dates from the ticker-specific trading calendar ending at the CSV date. When overlaying headlines, use Member 2's strictly-later eligibility convention recorded in `sentiment_extractor.assign_eligible_sessions`. Checkpoint and protocol metadata record fold boundaries and task type. Historical context windows may include dates from the preceding split.

Daily equity rows are indexed by realised return date. They can be filtered by `fold`, `model`, `seed` and `strategy`. Only reference seed 42 and deterministic baselines are included in the daily equity export to keep its size manageable. The backtest summary includes every seed and all three transaction-cost assumptions.

## Reproduction and verification

Verified 48 automated tests, 132 forecast CSVs, 72 aligned attention NPZ files and 1,386 portfolio scenarios.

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
