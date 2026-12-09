"""Member 2 regression tests. Run with .venv/bin/python -m unittest discover -s tests -v."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import sentiment_extractor as sentiment


def sessions(rows):
    frame = pd.DataFrame(rows, columns=sentiment.KEYS)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def headlines(rows):
    frame = pd.DataFrame(rows, columns=["news_date", "ticker", "title"])
    frame["news_date"] = pd.to_datetime(frame["news_date"])
    return frame


def scored(news, raw):
    eligible, _, _ = sentiment.assign_eligible_sessions(news, raw)
    probabilities = {
        "warm-up": (0.8, 0.1, 0.1),
        "neutral": (0.0, 0.0, 1.0),
        "future": (0.0, 0.9, 0.1),
    }
    scores = np.asarray([probabilities[title] for title in eligible["title"]], dtype=float)
    eligible[sentiment.DAILY] = scores.reshape(-1, len(sentiment.DAILY))
    return eligible


class AvailabilityTests(unittest.TestCase):
    def test_publication_must_precede_first_available_session_for_each_ticker(self):
        raw = sessions([
            ("2023-01-13", "AAA"), ("2023-01-17", "AAA"), ("2023-01-18", "AAA"),
            ("2023-01-13", "BBB"), ("2023-01-18", "BBB"),
        ]).iloc[::-1]
        news = headlines([
            ("2023-01-12", "AAA", "before raw calendar"),
            ("2023-01-13", "AAA", "Friday"),
            ("2023-01-14", "AAA", "weekend"),
            ("2023-01-16", "AAA", "Monday holiday"),
            ("2023-01-17", "AAA", "Tuesday trading day"),
            ("2023-01-18", "AAA", "no later session"),
            ("2023-01-13", "BBB", "independent calendar"),
        ])
        eligible, before, after = sentiment.assign_eligible_sessions(news, raw)
        self.assertEqual((before, after), (1, 1))
        self.assertTrue(eligible["date"].gt(eligible["news_date"]).all())
        self.assertEqual(eligible.set_index("title")["date"].dt.strftime("%Y-%m-%d").to_dict(), {
            "Friday": "2023-01-17",
            "weekend": "2023-01-17",
            "Monday holiday": "2023-01-17",
            "Tuesday trading day": "2023-01-18",
            "independent calendar": "2023-01-18",
        })

    def test_unknown_ticker_is_rejected(self):
        raw = sessions([("2023-01-13", "AAA")])
        news = headlines([("2023-01-13", "BBB", "unknown ticker")])
        with self.assertRaisesRegex(ValueError, "missing from raw market calendar"):
            sentiment.assign_eligible_sessions(news, raw)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        dates = ["2023-01-12", "2023-01-13", "2023-01-17", "2023-01-18",
                 "2023-01-19", "2023-01-20", "2023-01-23"]
        self.raw = sessions([(date, ticker) for date in dates for ticker in ["BBB", "AAA"]])
        self.market = self.raw[self.raw["date"].ge("2023-01-17")].iloc[::-1]
        self.news = headlines([
            ("2023-01-12", "AAA", "warm-up"),
            ("2023-01-13", "AAA", "neutral"),
            ("2023-01-17", "AAA", "neutral"),
            ("2023-01-17", "AAA", "warm-up"),
        ])

    def test_no_news_decay_halves_after_three_sessions_in_each_channel(self):
        daily = np.array([[0.8, 0.1], [0, 0], [0, 0], [0, 0]])
        decayed = sentiment.decay_scores(daily, 3)
        retention = 2 ** (-1 / 3)
        np.testing.assert_allclose(decayed[0], (1 - retention) * daily[0])
        np.testing.assert_allclose(decayed[-1], decayed[0] / 2)

    def test_full_calendar_preserves_warmup_and_aggregates_headlines(self):
        result = sentiment.build_features(scored(self.news, self.raw), self.raw, self.market, 3)
        expected_keys = self.market.sort_values(["ticker", "date"], ignore_index=True)
        pd.testing.assert_frame_equal(result[sentiment.KEYS], expected_keys)
        self.assertEqual(len(self.market.merge(result, on=sentiment.KEYS, validate="one_to_one")), len(result))

        aaa = result[result["ticker"].eq("AAA")].set_index("date")
        neutral = aaa.loc["2023-01-17"]
        self.assertEqual(neutral[sentiment.NEWS_COUNT], 1)
        np.testing.assert_allclose(neutral[sentiment.DAILY].to_numpy(dtype=float), [0, 0, 1])
        retention = 2 ** (-1 / 3)
        np.testing.assert_allclose(
            neutral[sentiment.DECAY].to_numpy(dtype=float),
            retention * (1 - retention) * np.array([0.8, 0.1]),
        )

        aggregated = aaa.loc["2023-01-18"]
        self.assertEqual(aggregated[sentiment.NEWS_COUNT], 2)
        np.testing.assert_allclose(aggregated[sentiment.DAILY].to_numpy(dtype=float), [0.4, 0.05, 0.55])

        no_news = aaa.loc["2023-01-19"]
        self.assertEqual(no_news[sentiment.NEWS_COUNT], 0)
        self.assertTrue(no_news[sentiment.DAILY].eq(0).all())
        np.testing.assert_allclose(
            no_news[sentiment.DECAY].to_numpy(dtype=float),
            retention * aggregated[sentiment.DECAY].to_numpy(dtype=float),
        )
        bbb = result.loc[result["ticker"].eq("BBB"), sentiment.OUTPUT_COLUMNS[2:]]
        self.assertTrue(bbb.eq(0).all().all())

    def test_empty_news_preserves_every_market_session(self):
        empty = scored(self.news.iloc[:0], self.raw)
        result = sentiment.build_features(empty, self.raw, self.market, 3)
        self.assertEqual(len(result), len(self.market))
        self.assertTrue(result[sentiment.OUTPUT_COLUMNS[2:]].eq(0).all().all())

    def test_future_headline_append_or_change_leaves_past_features_identical(self):
        cutoff = pd.Timestamp("2023-01-19")
        future_news = pd.concat([
            self.news,
            headlines([("2023-01-19", "AAA", "future")]),
        ], ignore_index=True)
        changed_news = future_news.copy()
        changed_news.loc[changed_news["title"].eq("future"), "title"] = "warm-up"

        def features(news):
            return sentiment.build_features(scored(news, self.raw), self.raw, self.market, 3)

        original, appended, changed = (features(news) for news in (self.news, future_news, changed_news))
        for result in (appended, changed):
            pd.testing.assert_frame_equal(
                original[original["date"].le(cutoff)], result[result["date"].le(cutoff)]
            )
        self.assertFalse(appended.equals(original))
        self.assertFalse(changed.equals(appended))

    def test_validator_rejects_missing_keys_duplicates_and_invalid_values(self):
        result = sentiment.build_features(scored(self.news, self.raw), self.raw, self.market, 3)
        with self.assertRaisesRegex(ValueError, "exact market keys"):
            sentiment.validate_features(result.iloc[:-1], self.market)
        with self.assertRaisesRegex(ValueError, "exact market keys"):
            sentiment.validate_features(pd.concat([result, result.iloc[:1]], ignore_index=True), self.market)

        for column, value, message in [
            (sentiment.NEWS_COUNT, -1, "nonnegative integers"),
            (sentiment.DAILY[2], 0.5, "sum to one"),
            (sentiment.DECAY[0], np.inf, "complete and finite"),
            (sentiment.DECAY[1], -0.2, r"in \[0, 1\]"),
        ]:
            with self.subTest(column=column, value=value):
                invalid = result.copy()
                invalid.loc[0, column] = value
                with self.assertRaisesRegex(ValueError, message):
                    sentiment.validate_features(invalid, self.market)

        invalid = result.copy()
        row_without_news = invalid.index[invalid[sentiment.NEWS_COUNT].eq(0)][0]
        invalid.loc[row_without_news, sentiment.DAILY[0]] = 0.2
        with self.assertRaisesRegex(ValueError, "zero daily means"):
            sentiment.validate_features(invalid, self.market)


class InferenceTests(unittest.TestCase):
    def test_labels_use_model_mapping_and_three_probabilities(self):
        self.assertEqual(sentiment.label_indices({0: "Neutral", 1: "Positive", 2: "Negative"}), [1, 2, 0])
        with self.assertRaisesRegex(ValueError, "FinBERT labels"):
            sentiment.label_indices({0: "label_0", 1: "label_1", 2: "label_2"})
        sentiment.validate_probabilities(np.array([[0.3, 0.5, 0.2]]), 1)
        for invalid in (
            [[0.3, 0.5]], [[-0.1, 0.5, 0.6]], [[0.2, 0.3, 0.1]], [[0.3, 0.5, np.nan]],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                sentiment.validate_probabilities(np.array(invalid), 1)

    def test_cache_reuses_only_valid_scores_for_the_same_titles_and_revision(self):
        scores = np.array([[0.3, 0.5, 0.2]])
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            sentiment, "infer_probabilities", return_value=scores
        ) as infer:
            cache = Path(temporary)

            def load(titles, revision=sentiment.DEFAULT_REVISION):
                return sentiment.cached_probabilities(titles, cache, revision, "cpu", 2, True)

            np.testing.assert_array_equal(load(["Headline A"]), scores)
            np.testing.assert_array_equal(load(["Headline A"]), scores)
            infer.assert_called_once()
            load(["Headline B"])
            load(["Headline A"], revision="a" * 40)
            self.assertEqual(infer.call_count, 3)

            request_digest = sentiment.json_digest(["Headline A"])
            for path in cache.glob("*.json"):
                record = json.loads(path.read_text())
                if (
                    record["request"]["titles_sha256"] == request_digest
                    and record["request"]["revision"] == sentiment.DEFAULT_REVISION
                ):
                    record["probabilities"][0] = [0.2, 0.4, 0.4]
                    path.write_text(json.dumps(record))
                    break
            else:
                self.fail("Expected cache entry was not written")
            with self.assertLogs(sentiment.LOGGER, level="WARNING"):
                np.testing.assert_array_equal(load(["Headline A"]), scores)
            self.assertEqual(infer.call_count, 4)

    def test_smoke_run_cannot_overwrite_existing_production_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            processed = root / "data" / "processed"
            raw = root / "data" / "raw"
            processed.mkdir(parents=True)
            raw.mkdir()
            market = "date,ticker,ignored_future_return\n2023-01-12,AAA,99\n2023-01-13,AAA,99\n"
            (raw / "market_ohlcv_raw.csv").write_text(market)
            (processed / "market_features.csv").write_text(market)
            (processed / "aligned_news.csv").write_text(
                "news_date,ticker,title\n2023-01-12,AAA,Sample headline\n"
            )
            destination = processed / "sentiment_features.csv"
            destination.write_text("existing production CSV\n")
            args = argparse.Namespace(
                smoke_limit=1, model_revision=sentiment.DEFAULT_REVISION,
                device="cpu", batch_size=1, offline=True, half_life=3,
            )
            sample = np.array([[0.3, 0.5, 0.2]])
            with patch.object(sentiment, "infer_probabilities", return_value=sample) as infer:
                sentiment.run(root, args)
            infer.assert_called_once()
            self.assertEqual(destination.read_text(), "existing production CSV\n")
            self.assertFalse((root / ".cache").exists())


if __name__ == "__main__":
    unittest.main()
