# Phase 4 review response and integration notes

This revision addresses [Natalia's technical review of PR #2](https://github.com/systemSpiderm/FinSense/pull/2#pullrequestreview-6239575349). It updates the shared Phase 3 training/inference interface and regenerates Phase 4 evaluations on branch `feature/member-4-evaluation`.

## Feature contract

| Configuration | Structured inputs | Sentiment inputs | News-count source |
| --- | --- | --- | --- |
| MLP and LSTM | 22 market features | None | None |
| FinSense strict market-only | The same 22 market features | None | None |
| Multimodal models | 22 market features plus `eligible_news_count_log` | Seven channels | `sentiment_news_count` |
| Multimodal no-decay ablation | The same 23 structured inputs | Four daily channels and three zeroed historical channels | `sentiment_news_count` |

`eligible_news_count_log = log1p(sentiment_news_count)` uses Member 2's strictly-later trading-session eligibility calendar. The original Member 1 `news_count` remains in the source data and audit, and is excluded from corrected model tensors. Eligible counts are validated as finite, nonnegative integers. Strict market-only models can load their inputs without the sentiment CSV.

The default policy in `train.py` and the Phase 4 runners is `eligible_news_v2`. For MLP, LSTM and FinSense `--fusion market_only`, training automatically disables sentiment and selects the 22 market features. Other multimodal variants retain eligible news volume. Removing the sentiment branch and news volume together measures their joint contribution. The no-decay variant measures the incremental effect of historical sentiment channels while retaining daily sentiment and eligible news volume.

## Checkpoint compatibility for Phase 3

Each new checkpoint and metrics JSON records the policy, exact ordered feature names, source count column and effective sentiment setting. Inference reconstructs the saved contract and validates feature ordering and scaler dimensions. A checkpoint without a `feature_policy` field falls back to `legacy_v1`, which retains the original 23 inputs and original news-count transformation. Existing weights must be loaded with their saved input contract. New strict baselines require retraining because their input dimension is 22.

Regression coverage includes independence from changes to the original `news_count`, a strict baseline without sentiment files, invalid eligible counts, legacy checkpoint replay, and training/inference smoke tests for MLP, LSTM and strict market-only FinSense. A real archived MLP checkpoint reproduced all 1,010 published test forecast rows exactly under the updated inference code.

## Runs and files for Phase 5

The published historical CSVs, NPZ arrays and reports under `results/member4/` and `results/member4/robustness/` are preserved. Their results use the archived `legacy_v1` feature policy. The archived robustness handover remains at `results/member4/robustness/phase5_handover.md`.

Current corrected outputs use these locations.

| Resource | Corrected path |
| --- | --- |
| Initial nine-run model/ablation matrix | `results/member4/review_v2/` |
| Expanding-window, three-seed study | `results/member4/review_v2/robustness/` |
| Complete forecast/attention/gate mapping | `results/member4/review_v2/robustness/run_manifest.json` |
| Default demo entry point | `results/member4/review_v2/robustness/demo_manifest.json` |
| Paired archived/corrected metrics | `results/member4/review_v2/robustness/methodology_comparison.csv` |
| Verification record | `results/member4/review_v2/robustness/verification.json` |
| Current English handover | `docs/phase5_handover.md` |

The corrected study repeats the same six configurations, three seeds and 2021/2022/2023 periods, giving 54 training runs, alongside four deterministic baselines. The initial model matrix contains nine additional training runs. Split keys, targets, source data, hyperparameters, validation selection rules and portfolio accounting are held fixed relative to the corresponding archived study. MLP and strict market-only change feature dimension as part of the correction.

Use a CSV and NPZ from the same directory and tag. The corrected run manifest records policy and feature names and lists full-model seed 42 reference runs for all three periods. The root `results/ablation_table.csv`, `results/backtest_summary.csv` and `results/equity_curve.png` now mirror the corrected initial model matrix. Mean pooled R² values in the extended handover aggregate seeds 17, 42 and 123. A reference seed's forecast CSV represents one fitted model.

## Interpretation and limitations

The original reported mean pooled R² values of 0.264, 0.290 and 0.182 belong to the archived study. Use the corrected values and their seed standard deviations from the current handover for the revised methodology. `methodology_comparison.csv` pairs the two versions by fold, model, seed and split, including RMSE, pooled R² and within-stock R².

| Test period | Archived full pooled R², mean ± seed SD | Corrected full pooled R², mean ± seed SD | Corrected strict market-only pooled R² | Corrected full within-stock R² |
| --- | --- | --- | --- | --- |
| 2021 | 0.264 ± 0.009 | 0.264 ± 0.011 | 0.319 ± 0.016 | -0.087 |
| 2022 | 0.290 ± 0.018 | 0.287 ± 0.022 | 0.301 ± 0.009 | 0.011 |
| 2023 through October | 0.182 ± 0.029 | 0.182 ± 0.028 | 0.173 ± 0.023 | -0.160 |

The full model has lower mean RMSE than the corrected strict market-only model in one of the three periods. Pooled full-model scores changed little, while the stricter baseline comparison changes the interpretation of incremental news value. Within-stock forecasting remains weak. Seed standard deviations describe training variability and are separate from the date-block confidence intervals in the handover.

These are retrospective evaluations of five technology stocks. The source supplies publication dates without intraday release times, so the next-session convention remains a conservative date-level assumption. Within-stock metrics, simple forecasting baselines, fixed-exposure portfolio comparisons and transaction costs remain necessary context. Attention and gates describe the fitted computation. The evidence does not establish reliable next-day direction prediction or consistent superiority of the full architecture.

## Reproduction

The completed revision passed 48 automated tests. Artifact verification checked 132 robustness forecast CSVs, 72 matching attention NPZ files, 1,386 portfolio scenarios, 48,440 daily equity rows, all manifest references and all 54 neural input contracts. Forecast metrics and exported equity-summary metrics were recomputed. All 408 tracked historical data and result artifacts checked against the previously published commit remained byte-identical. The initial matrix additionally contains 26 forecast CSVs from nine neural configurations and four baselines across validation and test splits. Full details are recorded in `verification.json`.

```bash
python -m pytest -q
python src/run_member4.py --epochs 50
python src/run_robustness.py --resume
python src/summarize_robustness.py
```

On a fresh checkout, the robustness runner trains missing checkpoints when `--resume` is supplied. Saved result files are available immediately without checkpoint downloads. Checkpoints follow the repository's ignore rules and are stored locally under `checkpoints/member4/review_v2/`.

To deliberately replay an archived study, specify both its policy and original output directory. For example, with the archived initial checkpoints present, use `python src/run_member4.py --feature-policy legacy_v1 --out-dir results/member4 --skip-training`. Keep corrected and archived outputs in separate directories.
