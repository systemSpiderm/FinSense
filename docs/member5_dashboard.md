# FinSense-Vol historical dashboard

The dashboard replays the corrected historical experiments on five US stocks. Open **Overview** for the research question, test coverage and full-model results. **Forecasts** and **Portfolio** default to the 2023 full model with seed 42. Each page reads saved data locally.

## Launch

From the repository root, use an environment with Streamlit, pandas, NumPy, Matplotlib and Altair 5 or 6. The server's existing `fairness` environment provides Python 3.11.2, Streamlit 1.56.0, pandas 2.2.3, NumPy 1.24.2 and Altair 6.0.0.

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit. For an SSH session, forward the displayed server port to your browser. The historical dashboard starts directly from the repository files. The data-preparation and training commands elsewhere in the README are for reproducing upstream experiments.

The default archive is `results/member4/review_v2/robustness/`. To use a relocated copy of the complete corrected archive, set `FINSENSE_ARCHIVE` to its directory. Relative values resolve from the repository root. Keep the processed market and sentiment CSVs under `data/processed/`. Restart the app or clear Streamlit’s data cache after replacing an archive. Use a separate directory and protocol for any expanded evaluation.

## Presentation walkthrough

1. **Overview.** Compare the pooled R² bars with the within-stock bars. Five stocks have different typical risk levels. A model can explain a share of pooled variation even when it tracks a stock’s changes poorly. Negative within-stock scores use the stock’s realised test-period mean as a diagnostic reference.
2. **Market & sentiment.** Select a stock and a date range. Compare daily positive and negative FinBERT probabilities with their decayed states. Switch the market series to eligible headline count. A session with zero newly eligible headlines appears as a gap in the daily sentiment chart and as zeros in the raw probability columns. The decayed states persist. Headlines enter on a strictly later trading session because publication times and time zones are unavailable.
3. **Forecasts.** Choose a test period, model, run, ticker and origin. Read predicted and realised forward five-session volatility in annualised percent. The signed error is realised minus forecast, in percentage points. The realised value on the chart is aligned to its forecast origin and uses subsequent returns. The optional direction chart and class comparison require agreement between the run manifest and the archived training indicator. Direction forecasts were close to chance by AUC and close to always-up accuracy. A control annotation distinguishes constant always-up output, stock-level training priors and the pooled training up-rate. The volatility-only head shows its prior separately from the volatility forecast. Inconsistent or unknown metadata has an unavailable state.
4. **Evaluation.** Compare RMSE, MAE, R², within-stock R², accuracy and AUC. Switch between seed means and individual fits. Seed standard deviations describe fitting variability. The separate fixed-seed bootstrap table uses blocks of ten trading dates across all stocks. The 2023 test contains 1,010 stock-date observations, with forecast origins through October 20 and realised labels through October 27.
5. **Ablations.** Select the strict market-only, no-decay, no-attention or volatility-only variant. Each delta is variant RMSE minus full-model RMSE. A negative value favours the variant. Comparing full with market-only changes eligible news volume and the sentiment branch together. The archive has no volume-only ablation. News and decay gains vary by test period.
6. **Portfolio.** Start with full / seed 42 / 10 bps. Compare forecast-based sizing, historical-volatility sizing and fixed 50% exposure. Switch between equity, cumulative return and drawdown. Then select 25 bps to see the archived summary at that cost. Curves cover 10 bps for seed 42 and deterministic controls. A signal formed at one close trades at the next close and earns the subsequent return. Historical sizing had higher return and Sharpe than forecast sizing in each reference period. Exposure differences affect both drawdown and return.
7. **Model diagnostics.** The reference selection opens NVDA on May 25, 2023. Its 20-session window has normalised attention entropy 0.975 and a final market-branch gate of 0.729. Scroll to the four May 24 headlines that first became eligible on May 25. Change the origin to May 24 to compare the forecast preceding the price jump. Select a strict market-only model to see attention alone, or an MLP to see the unavailable state. Ordinary historical pages can run without diagnostics. Synthetic fixtures are confined to tests.

## Data and integration contract

| Input | Used for |
|---|---|
| `demo_manifest.json`, `run_manifest.json` | Default run and selectable test identities under `eligible_news_v2` |
| `market_features.csv`, `sentiment_features.csv` | One-to-one joins by ticker and trading date, adjusted close, daily return, eligible news counts, daily probabilities and decay |
| Manifest-listed forecast CSVs, `split_audit.csv` | Native-order forecasts with scope, sample count, origin date, units and key checks |
| `all_metrics.csv`, `seed_summary.csv`, `metrics_by_ticker.csv` | Run-level training indicators, individual scores, seed aggregates and stock-level scores |
| `paired_seed_differences.csv`, `bootstrap_reference_seed.csv` | Matched ablation contrasts and fixed-fit uncertainty |
| `backtest_summary.csv`, `equity_curves.csv` | Archived scenario summaries and daily realised portfolio paths |

The diagnostic loader in `src/visualize_attention.py` checks native CSV keys and independently reads the attention and gate channels declared for each run. For the historical archive, published digests bind each NPZ to its run and paired CSV. The loader verifies the six published legacy row-key buffers against the CSV keys without executing pickle. New buffers can use Unicode dates and tickers. Vector-valued gates are averaged across hidden units for the per-session display. A missing channel simply has no display. Recreate the event figure with `python src/visualize_attention.py --out nvda_case.png`.

The historical loader checks all 66 test forecasts against the published row order, stock/date keys and numeric values. The core volatility fields and each available direction field have independent digests. A CSV with optional direction columns removed can still display verified volatility. Numeric fingerprints use ten decimal places to allow equivalent CSV serialization.

For a completed version-3 export, point `FINSENSE_ARCHIVE` at the study directory with its manifests, protocol, completion markers, training-metrics JSONs, per-split receipts, and forecast and diagnostic files. The study must use the same processed input tables, `eligible_news_v2` features and the historical `processed_v1` maturity policy. The dashboard checks study and run completion, fold, seed, configuration, objective, checkpoint identity, and file digests. The five `direction_provenance` categories distinguish learned probabilities, always-up, pooled and per-ticker training priors, and the volatility-only placeholder. The original v2 archive keeps its original coarse labels.

Gate-only consumers can set `attention_arrays` to null and supply the file in `gate_arrays`. Preserve native CSV ordering and use Unicode row identifiers for new serializations. The accepted package contains 27 combined, nine attention-only, and 30 diagnostic-free test runs. The version-3 integration test runs the corrected Member 3 exporter on an untrained CPU checkpoint and loads the result through Member 4’s receipts and run manifest. It compares every date and ticker in native order and checks both the attention and market gate shown on the diagnostics page. Separate temporary fixtures exercise each channel alone and the absence of both. Production gate-only export remains deferred. The ZIP includes the pinned modules and instructions to run all four checks. [Integration test](../tests/test_dashboard_producer.py)

## Course materials and final status

The [course report](final_report.pdf), [presentation with speaker notes](Presentation_Group21.pptx) and [completion record](member5_completion.md) use the same corrected archive. The completion record lists upstream interface limitations and GitHub publication status. See the [Phase 4 handover](phase5_handover.md) for the evaluation protocol.
