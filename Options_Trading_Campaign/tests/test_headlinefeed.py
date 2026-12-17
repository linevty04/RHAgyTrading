#!/usr/bin/env python3
"""
test_headlinefeed.py - Unit and Integration Tests for HeadlineFeed API Client & Quota Feeder.
Part of the Autonomous GPU-Accelerated Options Campaign test suite.
"""

import os
import sys
import json
import time
import shutil
import tempfile
import unittest
from datetime import datetime, timezone, timedelta

CAMPAIGN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CAMPAIGN_ROOT not in sys.path:
    sys.path.insert(0, CAMPAIGN_ROOT)

from headlinefeed_client import (
    HeadlineFeedClient,
    HeadlineFeedQuotaManager,
    HeadlineItem,
    normalize_headlinefeed_source,
    TICKER_SEARCH_TERMS,
    SLUG_DOMAIN_MAP
)
from feed_sediment_calibrator import FeedSedimentCalibrator
from osint_radar import OSINTRadar


class TestHeadlineFeedQuotaManager(unittest.TestCase):
    """Tests for persistent quota management, rate tracking, and daily resets."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.quota_file = os.path.join(self.test_dir, "test_quota.json")
        self.mgr = HeadlineFeedQuotaManager(quota_file=self.quota_file, max_daily_budget=10)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_initial_state(self):
        self.assertTrue(self.mgr.can_query(count=1))
        self.assertEqual(self.mgr.remaining_budget(), 10)
        stats = self.mgr.get_stats()
        self.assertEqual(stats["queries_used"], 0)
        self.assertEqual(stats["max_daily_budget"], 10)

    def test_quota_consumption(self):
        self.mgr.record_query(term="SOFI", count=3, caller="test_caller")
        self.assertEqual(self.mgr.remaining_budget(), 7)
        self.assertTrue(self.mgr.can_query(count=7))
        self.assertFalse(self.mgr.can_query(count=8))

        stats = self.mgr.get_stats()
        self.assertEqual(stats["queries_used"], 3)
        self.assertEqual(stats["queries_by_caller"].get("test_caller"), 3)

    def test_budget_exhaustion(self):
        self.mgr.record_query(term="WBD", count=10, caller="batch")
        self.assertEqual(self.mgr.remaining_budget(), 0)
        self.assertFalse(self.mgr.can_query(count=1))

    def test_new_day_reset(self):
        # Create state for yesterday
        yesterday_str = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
        old_state = {
            "date_utc": yesterday_str,
            "queries_used": 10,
            "max_daily_budget": 10,
            "queries_by_caller": {"yesterday": 10},
            "recent_queries": []
        }
        with open(self.quota_file, "w", encoding="utf-8") as f:
            json.dump(old_state, f)

        # Re-initialize and verify automatic calendar reset
        new_mgr = HeadlineFeedQuotaManager(quota_file=self.quota_file, max_daily_budget=10)
        self.assertEqual(new_mgr.remaining_budget(), 10)
        self.assertEqual(new_mgr.get_stats()["queries_used"], 0)


class TestHeadlineFeedNormalizationAndTiming(unittest.TestCase):
    """Tests for slug normalization, sentiment scoring, and multi-horizon timing."""

    def setUp(self):
        self.client = HeadlineFeedClient(offline_mode=True)

    def test_source_domain_normalization(self):
        self.assertEqual(normalize_headlinefeed_source("investing-com"), "investing.com")
        self.assertEqual(normalize_headlinefeed_source("techcrunch"), "techcrunch.com")
        self.assertEqual(normalize_headlinefeed_source("the-drive"), "thedrive.com")
        self.assertEqual(normalize_headlinefeed_source("pymnts"), "pymnts.com")
        self.assertEqual(
            normalize_headlinefeed_source("custom-slug", url="https://www.bloomberg.com/news/123"),
            "bloomberg.com"
        )
        self.assertEqual(
            normalize_headlinefeed_source("custom-slug", url="https://news.yahoo.com/finance/123"),
            "yahoo.com"
        )

    def test_sentiment_scoring(self):
        bullish_text = "Company soars on record profit, merger approval, and massive stock buyback"
        bearish_text = "Stock tumbles on fraud investigation, severe recall, and major lawsuit"
        neutral_text = "Company releases scheduled quarterly governance document"

        score_bull = self.client.score_headline_sentiment(bullish_text)
        score_bear = self.client.score_headline_sentiment(bearish_text)
        score_neut = self.client.score_headline_sentiment(neutral_text)

        self.assertGreater(score_bull, 0.40)
        self.assertLess(score_bear, -0.40)
        self.assertEqual(score_neut, 0.0)

    def test_timing_metrics(self):
        now_dt = datetime.now(timezone.utc)

        # 30 minutes ago -> BREAKING
        ts_breaking = (now_dt - timedelta(minutes=30)).isoformat()
        age_b, tier_b, weight_b = self.client.compute_timing_metrics(ts_breaking)
        self.assertEqual(tier_b, "BREAKING")
        self.assertGreater(weight_b, 0.90)

        # 2 hours ago -> FRESH
        ts_fresh = (now_dt - timedelta(hours=2)).isoformat()
        age_f, tier_f, weight_f = self.client.compute_timing_metrics(ts_fresh)
        self.assertEqual(tier_f, "FRESH")
        self.assertGreater(weight_f, 0.80)

        # 12 hours ago -> INTRADAY
        ts_intra = (now_dt - timedelta(hours=12)).isoformat()
        age_i, tier_i, weight_i = self.client.compute_timing_metrics(ts_intra)
        self.assertEqual(tier_i, "INTRADAY")
        self.assertLess(weight_i, 0.60)

        # 48 hours ago -> MATURED
        ts_matured = (now_dt - timedelta(hours=48)).isoformat()
        age_m, tier_m, weight_m = self.client.compute_timing_metrics(ts_matured)
        self.assertEqual(tier_m, "MATURED")
        self.assertLess(weight_m, 0.10)


class TestHeadlineFeedClientOperations(unittest.TestCase):
    """Tests for searching, deduplication, caching, and offline handling."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.cache_dir = os.path.join(self.test_dir, "cache")
        self.quota_file = os.path.join(self.test_dir, "quota.json")
        self.quota_mgr = HeadlineFeedQuotaManager(quota_file=self.quota_file, max_daily_budget=50)
        self.client = HeadlineFeedClient(
            cache_dir=self.cache_dir,
            quota_manager=self.quota_mgr,
            cache_ttl_seconds=300,
            offline_mode=False
        )

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_search_terms_mapping(self):
        self.assertIn("SOFI", TICKER_SEARCH_TERMS["SOFI"])
        self.assertIn("SoFi", TICKER_SEARCH_TERMS["SOFI"])
        self.assertIn("WBD", TICKER_SEARCH_TERMS["WBD"])
        self.assertIn("Warner", TICKER_SEARCH_TERMS["WBD"])
        self.assertIn("Robinhood", TICKER_SEARCH_TERMS["HOOD"])
        self.assertIn("Palantir", TICKER_SEARCH_TERMS["PLTR"])
        self.assertIn("Ford", TICKER_SEARCH_TERMS["F"])

    def test_caching_mechanism(self):
        # Inject mock response into cache
        cache_key = self.client._get_cache_key("test_title", None, None, None)
        mock_data = {
            "headlines": [
                {
                    "title": "Test Headline On Innovation",
                    "source": "techcrunch",
                    "url": "https://techcrunch.com/test-1",
                    "publishedAt": datetime.now(timezone.utc).isoformat(),
                    "description": "Innovation test"
                }
            ],
            "total": 1
        }
        self.client._write_cache(cache_key, mock_data)

        # Ensure search retrieves cached data without calling live API
        res = self.client.search("test_title")
        self.assertEqual(res["total"], 1)
        self.assertEqual(res["headlines"][0]["title"], "Test Headline On Innovation")
        # Quota should remain untouched
        self.assertEqual(self.quota_mgr.get_stats()["queries_used"], 0)

    def test_offline_mode(self):
        offline_client = HeadlineFeedClient(offline_mode=True)
        res = offline_client.search("AnyTerm")
        self.assertEqual(res["total"], 0)
        self.assertEqual(res["headlines"], [])

    def test_quota_exhausted_fallback(self):
        # Exhaust quota
        self.quota_mgr.record_query("exhaust", count=50)
        res = self.client.search("NewLiveQuery")
        self.assertTrue(res.get("quota_exceeded", False))
        self.assertEqual(res["total"], 0)


class TestHeadlineFeedSubsystemIntegration(unittest.TestCase):
    """Tests integration between HeadlineFeedClient, OSINTRadar, and FeedSedimentCalibrator."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "test_sediment.db")
        self.calibrator = FeedSedimentCalibrator(db_path=self.db_path)
        self.radar = OSINTRadar(offline_mode=True, sediment_calibrator=self.calibrator)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_osint_radar_investigate_with_headlinefeed(self):
        # In offline mode, check that investigate_ticker executes without error
        report = self.radar.investigate_ticker("SOFI", spot_price=10.50)
        self.assertEqual(report.ticker, "SOFI")
        self.assertFalse(report.risk_veto)
        self.assertIsInstance(report.composite_bias, float)
        self.assertIsInstance(report.breaking_headlines, list)

    def test_sediment_calibrator_polling(self):
        if os.environ.get("RUN_LIVE_API_TESTS") == "1":
            count = self.calibrator.poll_headlinefeed_sediment(tickers=["SOFI"], max_tickers=1)
            self.assertIsInstance(count, int)
            self.assertGreaterEqual(count, 0)
            return
        from unittest.mock import MagicMock, patch
        temp_quota = HeadlineFeedQuotaManager(
            quota_file=os.path.join(self.test_dir, "poll_quota.json"),
            max_daily_budget=10,
        )
        mock_client = MagicMock()
        mock_client.quota_mgr = temp_quota
        mock_client.offline_mode = True
        mock_client.search_ticker.return_value = [
            HeadlineItem(
                title="SoFi Technologies Reports Record Member and Deposit Expansion",
                source_slug="reuters",
                source_domain="reuters.com",
                url="https://reuters.com/markets/sofi-growth",
                published_at=datetime.now(timezone.utc).isoformat(),
                description="Strong member growth and net interest margin expansion.",
                ticker="SOFI",
                matched_term="SOFI",
                age_hours=0.25,
                timing_tier="BREAKING",
                timing_weight=0.95,
                sentiment_score=0.65,
            )
        ]
        with patch("headlinefeed_client.HeadlineFeedClient", return_value=mock_client):
            count = self.calibrator.poll_headlinefeed_sediment(tickers=["SOFI"], max_tickers=1)
        self.assertIsInstance(count, int)
        self.assertGreaterEqual(count, 1)


class TestLiveHeadlineFeedAPI(unittest.TestCase):
    """Integration test with live HeadlineFeed API (skipped if unauthenticated or offline)."""

    def test_live_search_query(self):
        if os.environ.get("RUN_LIVE_API_TESTS") != "1":
            self.skipTest("Set RUN_LIVE_API_TESTS=1 to execute live HeadlineFeed API query.")
        client = HeadlineFeedClient()
        if not client.quota_mgr.can_query(count=1):
            self.skipTest("Daily quota exhausted, skipping live test.")

        res = client.search(title="SOFI", caller="unit_test")
        self.assertIn("headlines", res)
        self.assertIn("total", res)
        self.assertIsInstance(res["headlines"], list)

        if res["headlines"]:
            h = res["headlines"][0]
            self.assertIn("title", h)
            self.assertIn("source", h)
            self.assertIn("publishedAt", h)


if __name__ == "__main__":
    unittest.main()
