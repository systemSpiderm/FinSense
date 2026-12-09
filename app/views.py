"""Pages for exploring historical data, completed runs and published comparisons."""
import altair as alt
import pandas as pd
import streamlit as st

from app.archive import (DAILY, DECAY, ROOT, direction_available, direction_note, forecast_frame, market_panel,
                         period_rows, study_table)
from app.charts import COLORS, r2_chart, time_series

load_panel = st.cache_data(show_spinner=False)(market_panel)

MODELS = {
    "full": "Full joint model", "mlp": "Market MLP", "market_only": "Strict market-only",
    "no_attention": "Without attention", "no_decay": "Without decay", "volatility_only": "Volatility-only model",
    "always_up_historical_vol": "Always up / historical volatility", "train_prior_mean": "Training pooled mean",
    "train_ticker_mean": "Training stock mean", "ridge_vol_history": "Ridge on historical volatility",
}
STRATEGIES = {
    "forecast_vol_target": "Forecast-based sizing", "historical_vol_target": "Historical-volatility sizing",
    "fixed_exposure_25": "Fixed 25%", "fixed_exposure_50": "Fixed 50%", "fixed_exposure_75": "Fixed 75%",
    "equal_weight_daily": "Daily equal weight", "buy_and_hold": "Buy and hold",
}
SERIES = {**dict(zip(DAILY, ["Positive", "Negative", "Neutral"])),
          **dict(zip(DECAY, ["Positive decay", "Negative decay"]))}
ABLATIONS = {
    "market_only": "The strict market-only variant removes both eligible news volume and the seven sentiment channels. This measures their combined contribution.",
    "no_decay": "The no-decay variant zeroes the three historical sentiment channels and retains daily sentiment and eligible news volume.",
    "no_attention": "Removing temporal attention changes how the model pools information across the input window.",
    "volatility_only": "The volatility-only variant trains on the volatility objective alone. Its direction head receives no training signal.",
}


def pick(label, items, default=None, names=None):
    items = list(items)
    if not items:
        raise ValueError(f"No archived options for {label.lower()}.")
    return st.sidebar.selectbox(label, items, index=items.index(default) if default in items else 0,
                                format_func=lambda x: (names or {}).get(x, str(x)))


def run_select(runs, fold, default):
    subset = [r for r in runs.values() if r.fold == fold]
    model = pick("Model", sorted({r.model for r in subset}), default[1], MODELS)
    seeds = sorted(r.seed for r in subset if r.model == model)
    seed = pick("Run", seeds, default[2], {s: ("Deterministic baseline" if s == 0 else f"Seed {s}") for s in seeds})
    return runs[fold, model, seed]


def test_rows(frame):
    return frame.loc[frame.split.eq("test")]


def overview(directory, demo, runs):
    st.title("Forecasting five-session volatility")
    st.write("Can financial news improve on a stock’s recent price history? FinSense-Vol tests this question across five US stocks using archived forecasts from 2021–2023.")
    panel = load_panel(ROOT / "data/processed")
    audit = test_rows(study_table(directory, demo, "split_audit"))
    a, b, c = st.columns(3)
    a.metric("Stocks", f"{panel.ticker.nunique()}")
    b.metric("Market and sentiment rows", f"{len(panel):,}")
    c.metric("Evaluated stock-days¹", f"{audit.samples.sum():,}")
    st.caption("¹ Sum across the three historical test periods, counting each stock and date once. The 2023 test ends in October.")
    st.subheader("How much of the variation did the full model explain?")
    summary = test_rows(study_table(directory, demo, "metrics"))
    r2_chart(summary.loc[summary.model.eq("full")])
    full = summary.loc[summary.model.eq("full")]
    st.write(f"Within-stock R² is negative in {int(full.within_ticker_r2_mean.lt(0).sum())} of {len(full)} periods. "
             "A negative value means the forecasts have greater squared error than the within-stock reference.")
    st.subheader("From a headline to a historical forecast")
    st.markdown("The panel covers **" + ", ".join(sorted(panel.ticker.unique())) + "** from "
                + f"{panel.date.min():%d %b %Y} to {panel.date.max():%d %b %Y}. "
                "FinBERT assigns each eligible headline positive, negative and neutral probabilities. "
                "Separate positive and negative states carry older news forward with a three-session half-life.")
    st.write("A bidirectional LSTM encodes the observed market window. A gate mixes market and sentiment representations, then attention pools the sequence. A direct connection also feeds the latest inputs to the volatility head. The study compares neural variants and simple baselines, then evaluates historical portfolio sizing.")
    with st.expander("Evaluation periods and coverage"):
        st.dataframe(audit[["fold", "samples", "first_signal", "last_signal", "last_label_realised"]], hide_index=True)
        st.caption(f"{len(runs)} test forecast files correspond to these stock-days across models and runs. The periods were examined during development.")


def market():
    panel = load_panel(ROOT / "data/processed")
    st.title("Market and sentiment")
    ticker = pick("Stock", sorted(panel.ticker.unique()), "NVDA")
    stock = panel.loc[panel.ticker.eq(ticker)]
    first, last = stock.date.min().date(), stock.date.max().date()
    dates = st.sidebar.date_input("Session range", value=(max(first, last - pd.Timedelta(days=120)), last),
                                  min_value=first, max_value=last)
    if len(dates) != 2:
        st.info("Choose both endpoints of the date range.")
        return
    rows = stock[stock.date.between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))]
    if rows.empty:
        st.info("There are no trading sessions for this stock in the selected range.")
        return
    st.caption(f"{ticker}  /  {len(rows)} sessions  /  {rows.date.min():%d %b %Y} – {rows.date.max():%d %b %Y}")
    a, b, c = st.columns(3)
    a.metric("Last adjusted close", f"${rows.close.iloc[-1]:,.2f}")
    b.metric("Eligible headlines", f"{rows.sentiment_news_count.sum():,.0f}")
    c.metric("Sessions with eligible news", f"{rows.sentiment_news_count.gt(0).mean():.0%}")
    metric = st.radio("Market series", ["Adjusted close", "Daily return", "Eligible headline count"], horizontal=True)
    field = {"Adjusted close": "close", "Daily return": "return_1d", "Eligible headline count": "sentiment_news_count"}[metric]
    time_series(rows, [field], {field: metric}, metric, percent=field == "return_1d", height=180)
    st.subheader("Daily sentiment and its decay")
    selected = st.multiselect("Sentiment series", list(SERIES), default=[DAILY[0], DECAY[0], DAILY[1], DECAY[1]], format_func=SERIES.get)
    if selected:
        # Daily all-zero rows encode absence of eligible news. Render a gap in probability series.
        plotted = rows.copy()
        plotted.loc[rows.sentiment_news_count.eq(0), DAILY] = float("nan")
        time_series(plotted, selected, SERIES, "Probability / decay state", percent=True)
    else:
        st.info("Select at least one sentiment series.")
    st.caption("Daily lines show the mean FinBERT probabilities of newly eligible headlines. Gaps mark sessions with zero eligible headlines. Decay continues across these sessions. The archive provides dates without exact times or time zones, so eligibility starts on the first strictly later trading session.")
    with st.expander("Session values"):
        st.dataframe(rows[["date", "close", "return_1d", "sentiment_news_count", *DAILY, *DECAY]], hide_index=True)


def forecasts(directory, demo, run):
    frame = forecast_frame(run, study_table(directory, demo, "split_audit"))
    ticker = pick("Stock", sorted(frame.ticker.unique()), "NVDA")
    stock = frame.loc[frame.ticker.eq(ticker)].sort_values("date")
    date = pick("Forecast origin", stock.date.dt.strftime("%Y-%m-%d"), stock.date.iloc[-1].strftime("%Y-%m-%d"))
    origin = pd.Timestamp(date)
    row = stock.loc[stock.date.eq(origin)].iloc[0]
    st.title(f"{ticker} volatility forecasts")
    st.caption(f"{MODELS.get(run.model, run.model)}  /  {run.fold[-4:]} test  /  "
               + (f"seed {run.seed}" if run.seed else "deterministic baseline") + f"  /  {date} close")
    a, b, c = st.columns(3)
    a.metric("Predicted volatility", f"{row.vol_pred:.1%}")
    b.metric("Subsequently realised", f"{row.vol_true:.1%}")
    c.metric("Realised minus predicted", f"{100 * (row.vol_true - row.vol_pred):+.1f} pp")
    time_series(stock, ["vol_pred", "vol_true"], {"vol_pred": "Forecast", "vol_true": "Realised"},
                "Annualised volatility", percent=True, date_title="Forecast origin", marker=origin)
    st.caption("The vertical rule marks the selected origin. Each realised value uses the sample standard deviation of the next five session log returns, annualised by √252. Outcomes became observable after the forecast.")
    metrics = study_table(directory, demo, "all_metrics")
    scores = metrics.loc[metrics.fold.eq(run.fold) & metrics.model.eq(run.model) & metrics.seed.eq(run.seed) & metrics.split.eq("test")]
    if len(scores) != 1:
        raise ValueError("The run has no unique matching test score.")
    st.subheader("Next-session direction")
    if direction_available(run, scores.iloc[0], frame):
        up = "Up" if row.trend_pred else "Flat / down"
        true = "Up" if row.trend_true else "Flat / down"
        st.write(f"On {date} the model assigned {row.trend_prob:.1%} to an up close. The forecast was **{up}** and the realised close was **{true}**.")
        time_series(stock, ["trend_prob"], {"trend_prob": "Up probability"}, "Archived probability", percent=True,
                    date_title="Forecast origin", marker=origin, height=135)
        with st.expander("Compare predicted and realised directions by date"):
            st.dataframe(stock[["date", "trend_prob", "trend_pred", "trend_true"]], hide_index=True)
        st.caption("Direction accuracy across the study was close to the always-up baseline. These trials did not establish reliable next-day direction forecasting.")
    else:
        st.info(direction_note(run, frame, scores.iloc[0]))


def optional_table(directory, demo, name):
    try:
        return study_table(directory, demo, name)
    except FileNotFoundError:
        st.info(f"The optional {name} export is unavailable in this archive.")
        return None


def evaluation(directory, demo, fold):
    st.title("Model performance")
    summary = test_rows(study_table(directory, demo, "metrics"))
    full = summary.loc[summary.model.eq("full")]
    st.subheader("Pooled and within-stock R²")
    r2_chart(full)
    st.caption("Both scores use the same forecast errors. Pooled R² compares them with variation around the overall test mean. Within-stock R² uses variation around each stock’s realised test mean. A negative score means the forecast has greater squared error than that diagnostic reference.")
    rows = period_rows(summary, fold).copy()
    individual = period_rows(test_rows(study_table(directory, demo, "all_metrics")), fold).copy()
    st.subheader(f"{fold[-4:]} test results")
    mode = st.radio("Comparison", ["Mean across runs", "Individual runs"], horizontal=True)
    if mode == "Mean across runs":
        rows = rows.merge(individual.groupby("model").agg(accuracy=("accuracy", "mean"), runs=("seed", "size")),
                          on="model", validate="1:1")
        cols = {"model": "Model", "runs": "Runs", "rmse_mean": "RMSE", "mae_mean": "MAE", "r2_mean": "Pooled R²",
                "r2_std": "R² seed SD", "within_ticker_r2_mean": "Within-stock R²", "accuracy": "Accuracy", "roc_auc_mean": "AUC"}
        rows = rows.sort_values("rmse_mean")
    else:
        rows = individual.sort_values(["model", "seed"]).copy()
        cols = {"model": "Model", "seed": "Seed", "rmse": "RMSE", "mae": "MAE", "r2": "Pooled R²",
                "within_ticker_r2": "Within-stock R²", "accuracy": "Accuracy", "roc_auc": "AUC"}
    rows["model"] = rows.model.replace(MODELS)
    st.dataframe(rows[list(cols)].rename(columns=cols).round(4), use_container_width=True, hide_index=True)
    st.caption("Neural summaries average seeds 17, 42 and 123. Deterministic controls have one run (seed code 0). Seed SD describes training variability. RMSE and MAE use annualised decimal volatility. Direction scores include control outputs and the volatility-only training prior.")
    with st.expander("Per-stock results for the full reference model"):
        by_stock = optional_table(directory, demo, "metrics_by_ticker")
        if by_stock is not None:
            sample = by_stock.query("fold == @fold and split == 'test' and model == 'full' and seed == 42")
            st.dataframe(sample[["ticker", "samples", "accuracy", "roc_auc", "rmse", "mae", "r2"]].round(4), hide_index=True)
    with st.expander("Paired date-block confidence intervals · reference seed 42"):
        ci = optional_table(directory, demo, "bootstrap_reference_seed")
        if ci is not None:
            st.dataframe(ci.loc[ci.fold.eq(fold), ["reference", "candidate", "delta_rmse", "ci_low", "ci_high"]].round(4), hide_index=True)
            st.caption("Candidate RMSE minus reference RMSE. These pointwise 95% intervals resample ten-date blocks with all stocks together. Each interval uses 2,000 replicates of a fixed fit.")


def ablations(directory, demo):
    st.title("What does each model component add?")
    st.write("Each comparison pairs the same seed and test period. A positive difference means the variant made larger volatility errors than the full model.")
    pairs = study_table(directory, demo, "paired_seed_differences")
    pairs = pairs[pairs.reference.eq("full") & pairs.candidate.isin(ABLATIONS)].copy()
    if pairs.empty:
        st.info("No paired component comparisons are available.")
        return
    choice = st.selectbox("Compare the full model with", [c for c in ABLATIONS if c in set(pairs.candidate)],
                          format_func=MODELS.get)
    st.write(ABLATIONS[choice])
    rows = pairs[pairs.candidate.eq(choice)].sort_values("fold").copy()
    rows["Test period"] = rows.fold.str[-4:]
    chart = alt.Chart(rows).mark_bar(color=COLORS[0]).encode(
        x=alt.X("Test period:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("mean_delta_rmse:Q", title="Variant minus full RMSE"),
        tooltip=["Test period", alt.Tooltip("mean_delta_rmse:Q", format="+.4f")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#52646d").encode(y="y:Q")
    st.altair_chart((chart + zero).properties(height=220), use_container_width=True)
    cols = {"Test period": "Test period", "mean_delta_rmse": "Mean ΔRMSE", "std_delta_rmse": "Seed SD",
            "seeds_with_lower_rmse": "Seeds favouring variant", "seeds": "Total seeds"}
    st.dataframe(rows[list(cols)].rename(columns=cols).round(4), hide_index=True)
    if choice == "market_only":
        wins = int(rows.mean_delta_rmse.gt(0).sum())
        st.caption(f"The full news bundle has lower mean RMSE than strict market-only in {wins} of {len(rows)} periods. "
                   "This comparison changes eligible news volume and sentiment together.")
    elif choice == "no_decay":
        st.caption("The effect of including the historical decay channels varies across periods.")


def portfolio(directory, demo, run):
    st.title("Historical portfolio results")
    st.caption(f"{run.fold[-4:]} test  /  {MODELS.get(run.model, run.model)}  /  "
               + (f"seed {run.seed}" if run.seed else "deterministic baseline"))
    all_rows = period_rows(study_table(directory, demo, "backtest_summary"), run.fold)
    rows = all_rows.loc[all_rows.model.eq(run.model) & all_rows.seed.eq(run.seed)]
    if rows.empty:
        st.info("This run has no archived portfolio summary.")
        return
    cost = pick("One-way cost (bps)", sorted(rows.cost_bps.unique()), 10)
    rows = rows.loc[rows.cost_bps.eq(cost)]
    choices = [s for s in STRATEGIES if s in set(rows.strategy)]
    strategies = st.multiselect("Strategies", choices, default=[s for s in
        ["forecast_vol_target", "historical_vol_target", "fixed_exposure_50"] if s in choices], format_func=STRATEGIES.get)
    if not strategies:
        st.info("Select one or more strategies to view their results.")
        return
    rows = rows[rows.strategy.isin(strategies)].copy()
    if cost == 10 and run.seed in {0, 42}:
        daily = optional_table(directory, demo, "equity_curves")
        if daily is not None:
            daily = daily.loc[daily.fold.eq(run.fold) & daily.model.eq(run.model) & daily.seed.eq(run.seed)
                              & daily.strategy.isin(strategies)]
        if daily is not None and daily.empty:
            st.info("No daily path was exported for this selection.")
        if daily is not None and not daily.empty:
            metric = st.radio("Daily path", ["Equity", "Drawdown", "Cumulative return"], horizontal=True)
            field = "drawdown" if metric == "Drawdown" else "equity"
            wide = daily.pivot(index="date", columns="strategy", values=field).sort_index()
            if metric == "Cumulative return":
                wide = wide - 1
            time_series(wide.reset_index(), list(wide), STRATEGIES, "Value of initial $1" if metric == "Equity" else metric,
                        percent=metric != "Equity", date_title="Realised return date")
    else:
        st.info("Daily paths were archived at 10 bps for seed 42 and deterministic controls. The summary below uses your selected run and cost.")
    cols = {"strategy": "Strategy", "total_return": "Total return", "sharpe": "Sharpe",
            "max_drawdown": "Max drawdown", "mean_gross_exposure": "Mean exposure", "win_rate": "Win rate"}
    rows["strategy"] = rows.strategy.replace(STRATEGIES)
    for col in ("total_return", "max_drawdown", "mean_gross_exposure", "win_rate"):
        rows[col] = rows[col].map("{:.2%}".format)
    st.dataframe(rows[list(cols)].rename(columns=cols).round(3), use_container_width=True, hide_index=True)
    st.caption("Signals formed at one close execute at the following close. Costs apply to one-way turnover and cash earns zero. Both sizing rules target 15% volatility. Fixed-exposure controls show how holding cash changes risk and return.")
    st.write("In the published review_v2 full-model comparison at 10 bps and seed 42, historical-volatility sizing earned higher returns and Sharpe ratios in all three periods. Compare the selected run and cost in the table above.")


def diagnostics(directory, demo, run):
    import matplotlib.pyplot as plt
    from src.visualize_attention import (CASE_DATE, attention_figure, calendar_and_news,
                                         entropy, load_diagnostics, window_for)

    st.title("Inside a historical forecast")
    frame = forecast_frame(run, study_table(directory, demo, "split_audit"))
    matrices = load_diagnostics(run, frame)
    if not matrices:
        st.info("This run has no available diagnostic arrays. Its archived predictions are available under Forecasts.")
        return
    ticker = pick("Stock", sorted(frame.ticker.unique()), "NVDA")
    dates = frame.loc[frame.ticker.eq(ticker), "date"].sort_values().dt.strftime("%Y-%m-%d").tolist()
    date = pick("Forecast origin", dates, CASE_DATE if ticker == "NVDA" and CASE_DATE in dates else dates[-1])
    calendar, news = st.cache_data(show_spinner=False)(calendar_and_news)()
    row, window, headlines = window_for(frame, matrices, calendar, news, ticker, date)
    st.caption(f"{ticker}  /  {date} close  /  {MODELS.get(run.model, run.model)}  /  seed {run.seed}")
    a, b, c = st.columns(3)
    a.metric("Five-session forecast", f"{row.vol_pred:.1%}")
    b.metric("Subsequently realised", f"{row.vol_true:.1%}")
    c.metric("Newly eligible headlines", int(window.eligible_headlines.iloc[-1]))
    fig = attention_figure(window)
    st.pyplot(fig)
    plt.close(fig)
    if "attention" in matrices:
        st.write(f"The final session received {window.attention.iloc[-1]:.1%} of temporal attention. "
                 f"Normalised window entropy was {entropy(window.attention):.3f}, where 1 is uniform.")
    if "gate" in matrices:
        st.write(f"The final market-branch gate was {window.gate.iloc[-1]:.3f}. This coefficient mixes the two representations. "
                 "A direct path from the latest inputs also contributes to the volatility forecast.")
    st.caption("These weights describe the fitted computation. They cannot establish a causal effect for an individual headline.")
    if ticker == "NVDA" and date == CASE_DATE:
        st.markdown("**Earnings case.** NVIDIA released its quarterly results on 24 May. The four archived headlines from that date first became eligible on 25 May. The later forecast covers 26 May through 2 June, after the initial price move. [Company release](https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-first-quarter-fiscal-2024)")
    st.subheader("Headlines first eligible on the forecast date")
    latest = headlines.loc[headlines.date.eq(row.date), ["news_date", "title"]]
    if latest.empty:
        st.info("No new headlines became eligible on this session.")
    else:
        st.dataframe(latest.rename(columns={"news_date": "Publication date", "title": "Archived headline"}), hide_index=True, use_container_width=True)
    with st.expander("Inspect all input sessions and eligible headlines"):
        st.dataframe(window, hide_index=True, use_container_width=True)
        st.dataframe(headlines.rename(columns={"date": "eligible_session"}), hide_index=True, use_container_width=True)
