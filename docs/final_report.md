# Can financial news improve five-session volatility forecasts?

**FinSense-Vol · FinTech and Artificial Intelligence · Final course report**

## Abstract

We evaluated whether financial headlines add information about short-horizon stock volatility beyond recent market history. We joined daily prices and date-stamped headlines for five US stocks, scored eligible headlines with FinBERT, and trained a gated recurrent model to predict next-session direction and volatility over the next five sessions. The corrected study contains 54 neural fits across three expanding-window evaluations. Mean pooled volatility R² was 0.264 in 2021, 0.287 in 2022 and 0.182 in 2023 through October. Within-stock R² was −0.087, 0.011 and −0.160. The full model improved on the strict market-only variant in one period by mean RMSE. Its directional accuracy tracked the always-up benchmark. A historical-volatility sizing rule earned higher returns and Sharpe ratios than forecast-based sizing in all three reference backtests. The clearest finding concerns the level of volatility across this five-stock panel. Changes in the risk of an individual stock proved harder to forecast.

## Research questions and sample

We began with two hypotheses. First, moving market risk should make the magnitude of future price changes easier to forecast than their sign. Second, the arrival and decay of financial news might improve volatility forecasts beyond price and volume alone. The second hypothesis requires an explicit comparison against a model that receives no news-derived inputs.

The processed panel contains 7,230 stock-days for AAPL, AMZN, MSFT, NVDA and TSLA between January 31, 2018 and October 27, 2023. The aligned archive contains 14,607 headlines. We used five sessions of future log returns to evaluate each volatility forecast. Each stock-date contributes once to the test sample of a single model and seed.

| Test period | Training label cutoff | Validation year | Test stock-days | Last forecast origin |
|---|---|---|---:|---|
| 2021 | Dec 31, 2019 | 2020 | 1,235 | Dec 23, 2021 |
| 2022 | Dec 31, 2020 | 2021 | 1,230 | Dec 22, 2022 |
| 2023 through October | Dec 31, 2021 | 2022 | 1,010 | Oct 20, 2023 |

*Table 1. Forecast origins and complete label horizons follow the archived split audit. The three test periods contain 3,475 distinct stock-days. Repeated model fits use those same observations.*

---

## From a publication date to a model input

The data pipeline constructs returns, price ranges, momentum, volume ratios and rolling measures of historical volatility from adjusted daily market data. For the target at close *t*, it takes the sample standard deviation of log returns from *t* + 1 through *t* + 5 and multiplies by √252. A decimal target of 0.30 means 30% annualised volatility. The binary direction target records whether the next close exceeds the current close.

The headline archive gives dates without intraday times or time zones. We assign each headline to the first strictly later trading session for its ticker. FinBERT provides positive, negative and neutral probabilities. We pinned ProsusAI/finbert at revision `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`. We average those probabilities across the headlines that first become eligible on each session. When no headlines qualify, the three daily probabilities are zero. The positive and negative decay states follow **sₜ = ρsₜ₋₁ + (1 − ρ)xₜ**, with **ρ = 2⁻¹ᐟ³**. We set the half-life to three trading sessions for this experiment. [Dataset](https://huggingface.co/datasets/oliverwang15/us_stock_news_with_price) · [FinBERT model card](https://huggingface.co/ProsusAI/finbert)

![NVDA daily sentiment scores and decay states](figures/nvda_sentiment.png)

*Figure 1. NVDA, May–June 2023. Dots are scores on sessions with eligible headlines. Lines are the daily decay states. Shading marks May 25, the first eligible session for the May 24 earnings headlines.*

### Forecast architecture

The strict market-only neural models use 22 market features. In the corrected full model, Member 2’s eligible-session count (`sentiment_news_count`) replaces Member 1’s same-date `news_count`. The model uses log(1 + eligible count) and seven sentiment channels covering daily probabilities, polarity, decayed positive and negative states, and their difference. A bidirectional LSTM encodes 20 observed sessions. At each session a sigmoid gate weights the market representation by *g* and the sentiment representation by *1 − g*. Temporal attention pools the resulting sequence. The volatility head also takes a linear projection of the latest inputs. A separate head estimates next-session direction.

Training uses binary cross-entropy for direction and five times the squared loss for standardised volatility. Scalers use training data. Each robustness run uses learning rate 0.0005, up to 50 epochs, patience 12 and validation volatility RMSE for checkpoint selection. Six neural configurations, seeds 17, 42 and 123, and three periods give 54 fitted models. Four deterministic controls use training-period statistics or historical volatility.

---

## Pooled performance and changes within a stock

Pooled R² compares forecast squared error with the variation of volatility around the overall test mean. Within-stock R² keeps the same forecast errors and replaces the denominator with variation around each stock’s own realised test mean. The latter means are available only after the period and serve as diagnostic references. A deployable stock-mean benchmark instead uses each ticker’s historical training average.

![Pooled versus within-stock R squared across three periods](figures/pooled_within.png)

*Figure 2. Full model, test-period means across three seeds. Error bars show one sample standard deviation across fits. They describe training variability.*

| Volatility model or control | 2021 pooled R² | 2022 pooled R² | 2023 pooled R² |
|---|---:|---:|---:|
| Full gated model | 0.264 | 0.287 | 0.182 |
| Strict market-only recurrent model | 0.319 | 0.301 | 0.173 |
| Market MLP | 0.292 | 0.276 | 0.174 |
| Training per-stock mean | 0.289 | 0.089 | 0.191 |
| Ridge on historical volatility | 0.331 | 0.162 | 0.171 |
| Trailing 20-session volatility | 0.290 | 0.128 | 0.056 |

*Table 2. Neural rows average three seeds. Each deterministic control has one result. The ridge model uses historical 5-, 10- and 20-session volatility and selects its penalty on validation data.*

The full model’s RMSE was 0.1713, 0.1958 and 0.1869 in annualised decimal units. The simple per-stock mean exceeded its pooled R² in 2021 and 2023. Demeaned prediction–outcome correlations were positive in all three periods (0.290, 0.272, 0.082), even as within-stock R² fell below zero in two. An association with changes over time can coexist with large errors in their size or level.

---

## What did sentiment fusion add?

We compared each variant with the full model in the same period and seed. The table gives variant RMSE minus full-model RMSE, averaged over the three paired seeds. A negative difference favours the variant.

| Variant | Change to inputs or objective | 2021 ΔRMSE | 2022 ΔRMSE | 2023 ΔRMSE |
|---|---|---:|---:|---:|
| Strict market-only | Remove eligible count and sentiment branch | −0.0065 | −0.0020 | +0.0011 |
| Without decay | Zero the three historical sentiment channels | −0.0072 | +0.0063 | −0.0005 |
| Without attention | Remove temporal attention pooling | −0.0018 | +0.0028 | −0.0016 |
| Volatility only | Train on the volatility objective alone | +0.0000 | −0.0018 | +0.0000 |

*Table 3. Differences are rounded to four decimals. Values displayed as +0.0000 are small rounded estimates.*

Full inputs lowered mean RMSE against strict market-only in 2023 alone. That comparison changes both eligible headline volume and the sentiment branch, so it estimates their joint contribution. Isolating the value of the FinBERT scores would require a separate eligible-volume-only fit. In the 2022 strong-negative-news subgroup, full-model RMSE was 0.1903 against 0.1876 for strict market-only. In 2023 those values were 0.1586 and 0.1622. Subgroup thresholds use training data, and membership is observational.

The paired uncertainty analysis used seed 42 and 2,000 resamples of ten-date circular blocks, keeping the stocks on each date together. The 95% intervals for full-model RMSE minus MLP RMSE were [−0.0016, 0.0091], [−0.0086, 0.0094] and [−0.0068, 0.0106]. All include zero. These pointwise intervals condition on a fitted seed.

### Next-session direction

| Test period | Full-model AUC | Full-model accuracy | Always-up accuracy |
|---|---:|---:|---:|
| 2021 | 0.512 | 53.4% | 53.7% |
| 2022 | 0.451 | 46.9% | 47.2% |
| 2023 through October | 0.506 | 54.5% | 54.5% |

*Table 4. Means across three neural seeds and a deterministic direction control.*

In 2022, discrimination fell below chance. In 2023, the full model matched the accuracy of predicting an up close every day. These trials offer no evidence of reliable direction prediction. The volatility-only run exports a training up-rate as its direction reference.

---

## Case study · NVIDIA’s May 2023 earnings release

On May 24, NVIDIA reported quarterly revenue of $7.19 billion and issued second-quarter revenue guidance of $11.00 billion. The archive lists four earnings-related headlines dated May 24. One anticipated the release. Individual publication times are unavailable. Under our date-only rule, May 25 was the first eligible session for all four headlines. This event illustrates the timing convention for one stock and one fitted model. [NVIDIA earnings release](https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-first-quarter-fiscal-2024)

| NVDA forecast origin | Eligible headlines that session | Five-session target window | Forecast | Realised |
|---|---:|---|---:|---:|
| May 24 close | 1 | May 25–June 1 | 34.3% | 163.6% |
| May 25 close | 4 | May 26–June 2 | 42.1% | 68.8% |

*Table 5. Corrected 2023 full model, seed 42. The headline eligible on May 24 came from an earlier publication date. Volatility is annualised.*

The adjusted close rose 24.85% on May 25. That return enters the first target window and is already part of observed history at the second origin. The forecast rose by 7.7 percentage points, while the realised target fell as the window rolled forward. Both the market inputs and the news inputs changed. This comparison cannot attribute the change to the earnings headlines.

![Temporal attention heatmap and market gate for the NVDA event](figures/nvda_2023-05-25.png)

*Figure 3. The selected forecast’s 20 input sessions run from April 28 to May 25. Attention sums to one across sessions. Each market gate is a separate mixing coefficient.*

On May 25 the final session received 4.55% of temporal attention, close to a uniform 5%. Normalised entropy was 0.975. The largest weight was 9.05% on April 28. The final market gate was 0.729. The structured branch itself includes eligible news volume, and the volatility head has a direct path from the latest inputs. Neither weight measures the contribution of an individual headline to the final forecast.

---

## Portfolio evaluation · What did sizing achieve?

Each stock receives weight min(1, 0.15 / max(σ, 0.01)) / 5, where σ is forecast annualised volatility or the historical 20-session estimate. Fixed-exposure benchmarks divide their equity allocation equally across the five stocks. A signal at close *t* executes at the next close and earns the subsequent close-to-close return. The simulation charges entry and rebalancing costs on one-way turnover. Cash earns zero.

![Daily equity for forecast, historical and fixed-exposure portfolios](figures/portfolio_reference.png)

*Figure 4. Each period starts with $1. Daily paths use full-model seed 42 and 10 bps per unit turnover. The 2023 path ends in October.*

| Period | Sizing rule | Total return | Sharpe | Max drawdown | Mean exposure |
|---|---|---:|---:|---:|---:|
| 2021 | Forecast sizing | 25.84% | 2.113 | -6.41% | 49.4% |
| 2021 | Historical sizing | 29.57% | 2.168 | -7.31% | 55.1% |
| 2021 | Fixed 50% | 26.80% | 1.854 | -9.39% | 50.0% |
| 2022 | Forecast sizing | -18.72% | -1.401 | -18.72% | 35.4% |
| 2022 | Historical sizing | -16.32% | -1.231 | -16.33% | 33.7% |
| 2022 | Fixed 50% | -23.80% | -1.152 | -23.80% | 50.0% |
| 2023 | Forecast sizing | 25.46% | 2.476 | -6.76% | 45.8% |
| 2023 | Historical sizing | 26.34% | 2.510 | -6.55% | 48.0% |
| 2023 | Fixed 50% | 35.68% | 2.740 | -6.54% | 50.0% |

*Table 6. Returns are for the observed period. Sharpe ratios annualise daily net returns at a zero risk-free rate.*

In 2022 forecast sizing lost less than the fixed 50% benchmark, while its average equity exposure was only 35%. Historical sizing held a similar 34% exposure and incurred a smaller loss. Across all three reference periods, historical sizing had higher total return and Sharpe than forecast sizing. The dashboard also exposes 0 and 25 bps summary scenarios. The experiment excludes taxes and price impact beyond the turnover charge. These historical paths cannot establish future profitability.

---

## Interpretation and reproducibility

The initial hypothesis anticipated that dated sentiment would help a recurrent model respond to shocks. In this panel the sign of its incremental advantage changed across years. Pooled volatility forecasts captured some differences in typical stock risk, but the low within-stock scores and the earnings example expose the limits of timing individual shocks. The strict comparison also leaves eligible news volume and headline sentiment coupled. A future experiment could separate the count channel and evaluate on stocks and dates chosen before model development. The present evidence supports a historical demonstration and a limited empirical conclusion about these five stocks.

### Replaying the analysis

The historical archive at **a19484a** uses the **eligible_news_v2** feature policy and the **processed_v1** label calendar. The independent review covered the dashboard and course materials at **bbfc266**. The subsequent revision on PR #5 clarifies the methodology and NVIDIA case and updates the visible slides. [Material revisions](https://github.com/systemSpiderm/FinSense/pull/5/files) The three test periods contain 1,235, 1,230 and 1,010 stock-days per run. The last 2023 origin is October 20. A separate check with the optional `raw_calendar_v2` policy identified ten additional stock-days whose labels mature on October 30 or 31. Those observations fall outside the reported evaluation. The 2023 period is partial, five-session targets overlap, and the five stocks share market shocks. We examined these periods during development. [Calendar correction](https://github.com/systemSpiderm/FinSense/pull/4)

Run the dashboard from the repository root with `python -m streamlit run app/streamlit_app.py`. The Model diagnostics page defaults to the May 25 NVDA case for the reference run. Recreate Figure 3 with `python src/visualize_attention.py --out nvda_case.png`. Changing the period, seed, ticker or date selects another archived forecast. Both workflows use saved outputs and the ticker’s trading calendar.

### Sources and team contributions

- [Corrected handover, protocol and uncertainty definitions](https://github.com/systemSpiderm/FinSense/blob/a19484a/docs/phase5_handover.md) · [Reference data and result tables](https://github.com/systemSpiderm/FinSense/tree/a19484a/results/member4/review_v2/robustness).
- The quantitative exhibits use the split audit, seed summary, paired seed differences, bootstrap table, reference predictions and arrays, equity curves and backtest summary from that revision. The processed market, sentiment and aligned headline tables supply the event context.
- Aracı, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. [Paper](https://arxiv.org/abs/1908.10063) · [Model used by the project](https://huggingface.co/ProsusAI/finbert).
- NVIDIA (May 24, 2023). Financial results for the first quarter of fiscal 2024. [Company release](https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-first-quarter-fiscal-2024).

Member 1 built the financial panel and targets. Member 2 aligned headline eligibility and computed FinBERT features. Member 3 implemented the models, training and inference. Member 4 designed the evaluation, ablations and backtests. Member 5 joined the archived evidence for the dashboard, reconstructed the event window and prepared the report and presentation.
