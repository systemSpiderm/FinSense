"""Inspect a saved input window or export its figure without a checkpoint."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.archive import ROOT, archive_dir, catalog, forecast_frame, study_table
from src.sentiment_extractor import assign_eligible_sessions, read_market_keys, read_news

CASE_DATE = "2023-05-25"


def calendar_and_news():
    calendar = read_market_keys(ROOT / "data/raw/market_ohlcv_raw.csv")
    news, _, _ = assign_eligible_sessions(read_news(ROOT / "data/processed/aligned_news.csv"), calendar)
    return calendar, news


def load_diagnostics(run, frame):
    """Read only the declared channels, retaining native CSV row order.

    Published legacy key buffers are matched to their known row identities
    without executing pickle. New exports can use ordinary Unicode keys.
    """
    approved = json.loads((ROOT / "app/review_v2_diagnostic_hashes.json").read_text())
    legacy = json.loads((ROOT / "app/review_v2_integrity.json").read_text())["row_ids"]
    expected = approved.get(f"{run.fold}/{run.model}/{run.seed}")
    files = {}
    for channel, path in (("attention", run.attention), ("gate", run.gate)):
        if path and path.is_file():
            files.setdefault(path, []).append(channel)
        elif path and run.version == 3:
            raise ValueError("The completed study's declared diagnostic artifact is missing.")
    result = {}
    for path, channels in files.items():
        if path.parent != run.forecasts.parent or not path.name.startswith(run.forecasts.stem + "_"):
            raise ValueError("Diagnostic path does not belong to this forecast run.")
        contents = path.read_bytes()
        digest = sha256(contents).hexdigest()
        if run.sidecar_sha and digest != run.sidecar_sha:
            raise ValueError("Diagnostic artifact changed after verification of its receipt.")
        known_npz = expected is not None and digest == expected[1]
        if run.version == 2 and not known_npz:
            raise ValueError("Diagnostic values differ from the published historical run.")
        if known_npz and sha256(run.forecasts.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected[0]:
            raise ValueError("The forecast file differs from its published diagnostic pair.")
        try:
            with np.load(BytesIO(contents), allow_pickle=False) as data, ZipFile(BytesIO(contents)) as zipped:
                for key, values in (("tickers", frame.ticker), ("dates", frame.date.dt.strftime("%Y-%m-%d"))):
                    if key not in data.files:
                        raise ValueError(f"Missing diagnostic {key}.")
                    stored = legacy.get(sha256(zipped.read(key + ".npy")).hexdigest())
                    if stored is None:
                        aligned = np.array_equal(data[key].astype(str), values.to_numpy())
                    else:
                        aligned = stored == sha256("\n".join(values).encode()).hexdigest()
                    if not aligned:
                        raise ValueError(f"Forecast and diagnostic {key} disagree in native row order.")
                if run.version == 3 and set(channels) != {"attention", "gate"}.intersection(data.files):
                    raise ValueError("Diagnostic channels disagree with the completed study manifest.")
                for channel in channels:
                    if channel not in data:
                        continue
                    matrix = data[channel]
                    vector_gate = channel == "gate" and matrix.ndim == 3 and matrix.shape[2] > 0
                    if ((matrix.ndim != 2 and not vector_gate) or matrix.shape[:2] != (len(frame), 20)
                            or not np.isfinite(matrix).all()):
                        raise ValueError(f"Invalid {channel} dimensions or values.")
                    if ((matrix < 0) | (matrix > 1)).any():
                        raise ValueError(f"Invalid {channel} bounds.")
                    if channel == "attention" and not np.allclose(matrix.sum(axis=1), 1, atol=1e-5):
                        raise ValueError("Attention must sum to one within each input window.")
                    result[channel] = matrix.mean(axis=2) if vector_gate else matrix
        except (BadZipFile, EOFError) as error:
            raise ValueError("Unreadable diagnostic export.") from error
    return result


def window_for(frame, matrices, calendar, news, ticker, origin):
    origin = pd.Timestamp(origin)
    indices = np.flatnonzero(frame.ticker.eq(ticker) & frame.date.eq(origin))
    if len(indices) != 1:
        raise ValueError(f"No unique forecast for {ticker} on {origin.date()}.")
    i = indices[0]
    dates = calendar.loc[calendar.ticker.eq(ticker) & calendar.date.le(origin), "date"].tail(20)
    if len(dates) != 20 or dates.iloc[-1] != origin:
        raise ValueError("Incomplete trading calendar for this input window.")
    headlines = news.loc[news.ticker.eq(ticker) & news.date.isin(dates), ["news_date", "date", "title"]]
    window = pd.DataFrame({"date": dates.to_numpy(), **{k: matrix[i] for k, matrix in matrices.items()}})
    window["eligible_headlines"] = window.date.map(headlines.date.value_counts()).fillna(0).astype(int)
    return frame.iloc[i], window, headlines


def entropy(weights):
    values = np.asarray(weights, dtype=float)
    positive = values[values > 0]
    return float(-(positive * np.log(positive)).sum() / np.log(len(values)))


def attention_figure(window):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    channels = [name for name in ("attention", "gate") if name in window]
    if not channels:
        raise ValueError("This run has no archived diagnostic series.")
    fig, axes = plt.subplots(len(channels), 1, figsize=(9.7, 1.9 * len(channels) + .55),
                             sharex=True, squeeze=False, layout="constrained")
    n = len(window)
    for name, ax in zip(channels, axes[:, 0]):
        if name == "attention":
            upper = max(.1, window.attention.max())
            im = ax.imshow(window.attention.to_numpy()[None, :], aspect="auto", cmap="Blues", vmin=0, vmax=upper)
            fig.colorbar(im, ax=ax, fraction=.035, pad=.02, format=PercentFormatter(1, decimals=0))
            ax.set(yticks=[], title=f"Temporal attention   ·   uniform weight {1/n:.0%}   ·   entropy {entropy(window.attention):.3f}")
        else:
            ax.plot(np.arange(n), window.gate, color="#21736B", marker="o", markersize=4)
            ax.axhline(.5, linewidth=1, linestyle="--", color="#888888")
            ax.set(ylim=(0, 1), yticks=[0, .5, 1], ylabel="Market gate")
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ticks = [0, 4, 9, 14, n - 1]
    axes[-1, 0].set_xticks(ticks, window.date.dt.strftime("%b %d").iloc[ticks])
    axes[-1, 0].set_xlabel("Input session (oldest to newest)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--model", default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ticker", default="NVDA")
    parser.add_argument("--date", default=CASE_DATE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    directory = archive_dir()
    demo, runs, _ = catalog(directory)
    try:
        run = runs[f"test_{args.year}", args.model, args.seed]
        frame = forecast_frame(run, study_table(directory, demo, "split_audit"))
        row, window, headlines = window_for(frame, load_diagnostics(run, frame), *calendar_and_news(),
                                            args.ticker.upper(), args.date)
        fig = attention_figure(window)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    fig.suptitle(f"{row.ticker}  |  {row.date:%d %B %Y}  |  {run.model}, seed {run.seed}", fontweight="bold")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180, bbox_inches="tight")
    print(f"Forecast {row.vol_pred:.1%} | realised {row.vol_true:.1%}")
    print(headlines.loc[headlines.date.eq(row.date), ["news_date", "title"]].to_string(index=False))


if __name__ == "__main__":
    main()
