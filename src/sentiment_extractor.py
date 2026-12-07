"""Build FinSense daily sentiment features from the existing Member 1 CSVs.

Run from the repository with .venv/bin/python src/sentiment_extractor.py.
Publication times and timezones are unavailable. Treat source dates as US
publication dates and admit headlines only on the first later trading session.
Decay advances on raw trading sessions, with zero input and a zero news count
when the archive provides no eligible headlines. The three-session half-life
is an initial experimental assumption. Both polarities use the same decay.

Model weights are loaded locally when available. Validated headline scores are
reused from .cache/sentiment/ for the same titles and checkpoint. Smoke runs
always score a fresh sample and publish neither a probability cache nor a CSV.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd


MODEL_ID = "ProsusAI/finbert"
DEFAULT_REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
DEFAULT_HALF_LIFE = 3.0
MAX_LENGTH = 128
PROBABILITY_TOLERANCE = 1e-6
KEYS = ["date", "ticker"]
NEWS_COUNT = "sentiment_news_count"
DAILY = ["sentiment_pos_mean", "sentiment_neg_mean", "sentiment_neu_mean"]
DECAY = ["sentiment_pos_decay", "sentiment_neg_decay"]
OUTPUT_COLUMNS = [*KEYS, NEWS_COUNT, *DAILY, *DECAY]
LABELS = ("positive", "negative", "neutral")
LOGGER = logging.getLogger(__name__)


def read_market_keys(path: Path) -> pd.DataFrame:
    """Read only calendar keys, so the feature pipeline cannot use prices or targets."""
    keys = pd.read_csv(path, usecols=KEYS, dtype={"ticker": "string"})[KEYS]
    keys["date"] = pd.to_datetime(keys["date"], format="%Y-%m-%d")
    if keys.empty or keys.isna().any().any() or keys["ticker"].str.strip().eq("").any():
        raise ValueError(f"{path} must contain nonempty dates and tickers")
    if keys.duplicated().any():
        raise ValueError(f"Duplicate trading keys in {path}")
    return keys.sort_values(["ticker", "date"], ignore_index=True)


def read_news(path: Path) -> pd.DataFrame:
    """Use the source publication dates and headlines, independent of prior alignment."""
    columns = ["news_date", "ticker", "title"]
    news = pd.read_csv(
        path, usecols=columns, dtype={"ticker": "string", "title": "string"},
        keep_default_na=False,
    )[columns]
    news["news_date"] = pd.to_datetime(news["news_date"], format="%Y-%m-%d")
    news["title"] = news["title"].str.strip()
    if news.isna().any().any() or news[["ticker", "title"]].apply(
        lambda column: column.str.strip().eq("")
    ).any().any():
        raise ValueError(f"Missing publication date, ticker, or title in {path}")
    if news.duplicated().any():
        raise ValueError(f"Duplicate ticker, publication date, and title in {path}")
    return news


def assign_eligible_sessions(
    news: pd.DataFrame, raw_keys: pd.DataFrame
) -> tuple[pd.DataFrame, int, int]:
    """Map publication dates to strictly later sessions, returning exclusion counts."""
    calendars = {
        ticker: pd.DatetimeIndex(group["date"]).sort_values()
        for ticker, group in raw_keys.groupby("ticker")
    }
    unknown = set(news["ticker"]) - calendars.keys()
    if unknown:
        raise ValueError(f"News tickers missing from raw market calendar: {sorted(unknown)}")

    assigned = news.assign(date=pd.Series(pd.NaT, index=news.index, dtype=raw_keys["date"].dtype))
    before_calendar = after_calendar = 0
    for ticker, group in news.groupby("ticker"):
        sessions = calendars[ticker]
        publication_dates = pd.DatetimeIndex(group["news_date"])
        positions = sessions.searchsorted(publication_dates, side="right")
        before = publication_dates < sessions[0]
        after = positions == len(sessions)
        before_calendar += int(before.sum())
        after_calendar += int(after.sum())
        valid = ~(before | after)
        assigned.loc[group.index[valid], "date"] = sessions[positions[valid]]

    eligible = assigned.dropna(subset=["date"]).sort_values(
        ["ticker", "date", "news_date", "title"], ignore_index=True
    )
    return eligible, before_calendar, after_calendar


def label_indices(id_to_label: dict[int, str]) -> list[int]:
    """Return model logit indices in the output's positive, negative, neutral order."""
    by_name = {label.strip().lower(): int(index) for index, label in id_to_label.items()}
    if len(id_to_label) != len(LABELS) or set(by_name) != set(LABELS):
        raise ValueError(f"Expected exactly the FinBERT labels {LABELS}, got {id_to_label}")
    if set(by_name.values()) != set(range(len(LABELS))):
        raise ValueError(f"Invalid FinBERT logit indices: {id_to_label}")
    return [by_name[label] for label in LABELS]


def validate_probabilities(probabilities: np.ndarray, row_count: int) -> None:
    if probabilities.shape != (row_count, len(LABELS)):
        raise ValueError(f"Unexpected probability array shape: {probabilities.shape}")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Sentiment probabilities must be finite and in [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1, atol=PROBABILITY_TOLERANCE, rtol=0):
        raise ValueError("Positive, negative, and neutral probabilities must sum to one")


def infer_probabilities(
    titles: list[str], revision: str, device_name: str, batch_size: int, offline: bool
) -> np.ndarray:
    """Score English headlines in batches, returning columns in LABELS order."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    has_mps = torch.backends.mps.is_available()
    device = ("mps" if has_mps else "cpu") if device_name == "auto" else device_name
    if device == "mps" and not has_mps:
        raise RuntimeError("MPS is unavailable in this process. Use --device cpu or a Metal-enabled shell")

    def load(factory):
        try:
            return factory.from_pretrained(MODEL_ID, revision=revision, local_files_only=True)
        except OSError:
            if offline:
                raise
            return factory.from_pretrained(MODEL_ID, revision=revision)

    tokenizer = load(AutoTokenizer)
    model = load(AutoModelForSequenceClassification).to(device).eval()
    indices = label_indices(model.config.id2label)
    if model.config.num_labels != len(LABELS):
        raise ValueError("FinBERT must expose exactly three logits")
    LOGGER.info("Scoring %s unique headlines on %s (batch size %s)", len(titles), device, batch_size)
    probabilities = np.empty((len(titles), len(LABELS)), dtype=np.float64)
    total_batches = math.ceil(len(titles) / batch_size)
    with torch.inference_mode():
        for batch_number, start in enumerate(range(0, len(titles), batch_size), start=1):
            end = min(start + batch_size, len(titles))
            inputs = tokenizer(
                titles[start:end], padding=True, truncation=True,
                max_length=MAX_LENGTH, return_tensors="pt",
            ).to(device)
            logits = model(**inputs).logits
            scores = torch.softmax(logits.float(), dim=-1)[:, indices]
            probabilities[start:end] = scores.cpu().numpy()
            if batch_number == 1 or batch_number % 25 == 0 or batch_number == total_batches:
                LOGGER.info("Scored %s/%s unique headlines", end, len(titles))
    validate_probabilities(probabilities, len(titles))
    return probabilities


@contextmanager
def atomic_text_writer(path: Path):
    """Publish a complete file only after its write succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f".{path.name}.", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            yield stream
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def json_digest(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def cached_probabilities(
    titles: list[str], cache_dir: Path, revision: str, device: str, batch_size: int, offline: bool
) -> np.ndarray:
    """Reuse scores for the same ordered model inputs and immutable checkpoint."""
    if not titles:
        return np.empty((0, len(LABELS)), dtype=np.float64)

    request = {
        "format": 1,
        "model": MODEL_ID,
        "revision": revision,
        "max_length": MAX_LENGTH,
        "labels": list(LABELS),
        "titles_sha256": json_digest(titles),
    }
    cache_path = cache_dir / f"{json_digest(request)}.json"
    try:
        with cache_path.open(encoding="utf-8") as stream:
            cached = json.load(stream)
        if cached["request"] != request:
            raise ValueError("Cache request does not match current inputs")
        values = cached["probabilities"]
        if cached["probabilities_sha256"] != json_digest(values):
            raise ValueError("Cache probability checksum does not match")
        scores = np.asarray(values, dtype=np.float64)
        validate_probabilities(scores, len(titles))
    except FileNotFoundError:
        pass
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        LOGGER.warning("Ignoring unusable probability cache %s: %s", cache_path, exc)
    else:
        LOGGER.info("Reused cached probabilities for %s unique headlines", len(titles))
        return scores

    scores = infer_probabilities(titles, revision, device, batch_size, offline)
    validate_probabilities(scores, len(titles))
    values = scores.tolist()
    record = {"request": request, "probabilities": values, "probabilities_sha256": json_digest(values)}
    with atomic_text_writer(cache_path) as stream:
        json.dump(record, stream, separators=(",", ":"), allow_nan=False)
    LOGGER.info("Cached probabilities for %s unique headlines", len(titles))
    return scores


def decay_scores(inputs: np.ndarray, half_life: float) -> np.ndarray:
    """Advance positive and negative state once for each row of one ticker."""
    if not math.isfinite(half_life) or half_life <= 0:
        raise ValueError("Half-life must be finite and greater than zero")
    log_retention = -math.log(2) / half_life
    retention = math.exp(log_retention)
    injection = -math.expm1(log_retention)
    state = np.zeros(inputs.shape[1], dtype=np.float64)
    output = np.empty_like(inputs, dtype=np.float64)
    for index, daily in enumerate(inputs):
        state = retention * state + injection * daily
        output[index] = state
    return output


def build_features(
    scored_news: pd.DataFrame, raw_keys: pd.DataFrame, market_keys: pd.DataFrame, half_life: float
) -> pd.DataFrame:
    """Aggregate eligible headlines and decay over raw sessions before export selection."""
    validate_probabilities(scored_news[DAILY].to_numpy(dtype=float), len(scored_news))
    by_session = scored_news.groupby(KEYS)
    daily_means = by_session[DAILY].mean().join(by_session.size().rename(NEWS_COUNT))
    calendar = raw_keys.sort_values(["ticker", "date"], ignore_index=True)
    sessions = calendar.merge(daily_means, on=KEYS, how="left", validate="one_to_one")
    sessions[NEWS_COUNT] = sessions[NEWS_COUNT].fillna(0).astype("int64")
    sessions[DAILY] = sessions[DAILY].fillna(0.0)
    sessions[DECAY] = 0.0
    for _, ticker_sessions in sessions.groupby("ticker", sort=False):
        inputs = ticker_sessions[DAILY[:2]].to_numpy()
        sessions.loc[ticker_sessions.index, DECAY] = decay_scores(inputs, half_life)

    result = market_keys.merge(sessions, on=KEYS, how="left", validate="one_to_one")
    result = result[OUTPUT_COLUMNS].sort_values(["ticker", "date"], ignore_index=True)
    validate_features(result, market_keys)
    return result


def validate_features(features: pd.DataFrame, market_keys: pd.DataFrame) -> None:
    """Enforce the production CSV schema, complete key set, and numeric invariants."""
    expected = market_keys[KEYS].sort_values(["ticker", "date"], ignore_index=True)
    if (
        list(features.columns) != OUTPUT_COLUMNS
        or expected.duplicated().any()
        or features.duplicated(KEYS).any()
        or not features[KEYS].equals(expected)
    ):
        raise ValueError("Features must have the exact market keys, ordered by ticker and date")
    if features.isna().any().any() or not np.isfinite(features.iloc[:, 2:].to_numpy()).all():
        raise ValueError("Features must be complete and finite; check raw calendar coverage")

    counts = features[NEWS_COUNT]
    if not pd.api.types.is_integer_dtype(counts) or (counts < 0).any():
        raise ValueError("Sentiment news counts must be nonnegative integers")
    has_news = counts.gt(0)
    validate_probabilities(features.loc[has_news, DAILY].to_numpy(), int(has_news.sum()))
    if features.loc[~has_news, DAILY].ne(0).any().any():
        raise ValueError("Sessions without eligible news must have zero daily means")
    decayed = features[DECAY]
    if decayed.lt(0).any().any() or decayed.gt(1).any().any():
        raise ValueError("Decayed sentiment scores must be in [0, 1]")


def positive_integer(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=positive_integer, default=32, help="headlines per batch")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--model-revision", default=DEFAULT_REVISION, help="immutable 40-character commit SHA")
    parser.add_argument(
        "--half-life", type=float, default=DEFAULT_HALF_LIFE,
        help="experimental half-life in trading sessions (default: %(default)s)",
    )
    parser.add_argument("--offline", action="store_true", help="require model files in the local cache")
    parser.add_argument(
        "--smoke-limit", type=positive_integer, metavar="N",
        help="score up to N unique headlines without exporting a CSV",
    )
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-fA-F0-9]{40}", args.model_revision):
        parser.error("--model-revision must be a full commit SHA")
    args.model_revision = args.model_revision.lower()
    if not math.isfinite(args.half_life) or args.half_life <= 0:
        parser.error("--half-life must be finite and greater than zero")
    return args


def run(root: Path, args: argparse.Namespace) -> None:
    processed = root / "data" / "processed"
    raw_keys = read_market_keys(root / "data" / "raw" / "market_ohlcv_raw.csv")
    market_keys = read_market_keys(processed / "market_features.csv")
    calendar_match = market_keys.merge(
        raw_keys, on=KEYS, how="left", validate="one_to_one", indicator=True
    )
    if not calendar_match["_merge"].eq("both").all():
        raise ValueError("Raw trading calendar does not contain every processed market key")
    news = read_news(processed / "aligned_news.csv")
    eligible, before, after = assign_eligible_sessions(news, raw_keys)
    LOGGER.info(
        "Eligible headlines: %s/%s. Excluded before raw calendar: %s; no later raw session: %s",
        len(eligible), len(news), before, after,
    )

    titles = sorted(eligible["title"].unique())
    if args.smoke_limit is not None:
        sample = titles[:args.smoke_limit]
        if not sample:
            raise ValueError("No eligible headlines are available for the smoke test")
        scores = infer_probabilities(sample, args.model_revision, args.device, args.batch_size, args.offline)
        LOGGER.info("Smoke test scored %s headlines with %s probabilities each", *scores.shape)
        return

    scores = cached_probabilities(
        titles, root / ".cache" / "sentiment", args.model_revision,
        args.device, args.batch_size, args.offline,
    )
    by_title = pd.DataFrame(scores, index=pd.Index(titles, name="title"), columns=DAILY)
    scored = eligible.join(by_title, on="title", validate="many_to_one")
    features = build_features(scored, raw_keys, market_keys, args.half_life)
    output = processed / "sentiment_features.csv"
    with atomic_text_writer(output) as stream:
        features.to_csv(stream, index=False, date_format="%Y-%m-%d")
    LOGGER.info(
        "Wrote %s market keys to %s (half-life %.6g sessions, revision %s)",
        len(features), output, args.half_life, args.model_revision,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    try:
        run(Path(__file__).resolve().parents[1], args)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Sentiment extraction failed: {exc}") from exc


if __name__ == "__main__":
    main()
