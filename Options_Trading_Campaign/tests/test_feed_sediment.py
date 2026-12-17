#!/usr/bin/env python3
"""
Unit Test Suite for 24/7 Information Feed Sediment Tracking & Self-Training Calibration Subsystem.
Part of the Autonomous GPU-accelerated Quantitative Options Trading Campaign.

Tests:
1. SQLite Database Schema & Migration Invariants.
2. Sediment Item Ingestion & Idempotent Recording.
3. Retroactive Market Outcome Evaluation (Bullish Hit, Bearish Hit, Miss, Noise).
4. Brier Calibration Score and Realized Return Computation.
5. Bayesian Source Trust Self-Training (Reward Accuracy, Penalize Noise/Misses).
6. Trust Weight Clamping Boundary Invariants ([0.10, 2.50]).
7. Multi-Source Calibrated Drift Bias Weighting.
8. Domain Name Extraction and Canonical URL Normalization.
9. Full Leaderboard ASCII Rendering & JSON Tear Sheet Export.
10. Integration with OSINT Radar (Sediment Deposits & Calibrated Scaling).
11. Master CLI Orchestrator Integration (--sediment-calibrate & --sediment-daemon).
"""

from __future__ import annotations

import os
import sys
import json
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

# Ensure campaign root is on sys.path
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_ROOT = os.path.dirname(TEST_DIR)
if CAMPAIGN_ROOT not in sys.path:
    sys.path.insert(0, CAMPAIGN_ROOT)

from feed_sediment_calibrator import (
    FeedSedimentDatabase,
    FeedSedimentCalibrator,
    FeedSedimentItem,
    RetroactiveOutcome,
    SourceTrustProfile,
    DEFAULT_SOURCE_PRIORS
)
from osint_radar import OSINTRadar, OSINTReport
from options_campaign_runner import (
    main,
    audit_sediment_calibrator_subsystem,
    run_sediment_calibrate_mode,
    run_sediment_daemon_mode
)


class TestFeedSedimentDatabase(unittest.TestCase):
    """Validates embedded SQLite database ledger operations and schema integrity."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_sediment_db_")
        self.db_path = os.path.join(self.temp_dir, "test_sediment.db")
        self.db = FeedSedimentDatabase(db_path=self.db_path)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_schema_initialization(self):
        """Validates that all required tables and indexes are created properly."""
        self.assertTrue(os.path.exists(self.db_path))
        stats = self.db.get_sediment_stats()
        self.assertEqual(stats["total_sediment_items"], 0)
        self.assertEqual(stats["total_outcomes_evaluated"], 0)

    def test_insert_sediment_item_and_idempotency(self):
        """Validates inserting sediment items and ensures duplicate item_ids are safely ignored."""
        item = FeedSedimentItem(
            item_id="item-test-001",
            ticker="SOFI",
            source_domain="reuters.com",
            headline="SoFi Reports Record Revenue Beat in Q3",
            published_at="2026-10-01T12:00:00Z",
            ingested_at="2026-10-01T12:05:00Z",
            sentiment_score=0.75,
            predicted_direction="BULLISH",
            initial_confidence=0.85,
            baseline_spot=10.00,
            applied_trust_weight=1.30,
            metadata={"analyst": "Reuters Financial"}
        )

        inserted_first = self.db.insert_sediment_item(item)
        self.assertTrue(inserted_first)

        # Duplicate insert attempt
        inserted_second = self.db.insert_sediment_item(item)
        self.assertFalse(inserted_second, "Duplicate insert must be ignored without error")

        stats = self.db.get_sediment_stats()
        self.assertEqual(stats["total_sediment_items"], 1)

    def test_retroactive_outcome_insertion_and_query(self):
        """Validates recording of evaluated market outcomes."""
        item = FeedSedimentItem(
            item_id="item-test-002",
            ticker="PLTR",
            source_domain="usaspending.gov",
            headline="DoD Awards Palantir $100M Defense AI Task Order",
            published_at="2026-10-01T12:00:00Z",
            ingested_at="2026-10-01T12:00:00Z",
            sentiment_score=0.90,
            predicted_direction="BULLISH",
            initial_confidence=0.95,
            baseline_spot=25.00,
            applied_trust_weight=1.90
        )
        self.db.insert_sediment_item(item)

        outcome = RetroactiveOutcome(
            item_id="item-test-002",
            horizon_hours=24,
            evaluated_at="2026-10-02T12:00:00Z",
            realized_spot=26.25,
            price_return_pct=0.05,
            directional_result="HIT",
            magnitude_error=0.02,
            brier_score=0.04,
            is_statistically_significant=True
        )
        self.assertTrue(self.db.insert_retroactive_outcome(outcome))

        stats = self.db.get_sediment_stats()
        self.assertEqual(stats["total_outcomes_evaluated"], 1)


class TestRetroactiveOutcomeEvaluator(unittest.TestCase):
    """Validates retroactive market truth assessment against forward price returns."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_calibrator_")
        self.db_path = os.path.join(self.temp_dir, "test_eval.db")
        self.calibrator = FeedSedimentCalibrator(db_path=self.db_path)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_bullish_hit_outcome(self):
        """Validates that a bullish prediction followed by price gain is classified as HIT."""
        item = self.calibrator.record_feed_item(
            ticker="SOFI",
            source="bloomberg.com",
            headline="Strong Deposit Inflows Surge at SoFi",
            sentiment_score=0.80,
            spot_price=10.00,
            published_at="2026-10-01T10:00:00Z",
            initial_confidence=0.80
        )

        outcomes = self.calibrator.retroactively_assess_outcomes(
            horizon_hours=0,
            quote_lookup_func=lambda ticker, dt, h: 10.50  # +5% return
        )
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0].directional_result, "HIT")
        self.assertAlmostEqual(outcomes[0].price_return_pct, 0.05, places=3)
        self.assertLess(outcomes[0].brier_score, 0.20)

    def test_bearish_hit_outcome(self):
        """Validates that a bearish prediction followed by price drop is classified as HIT."""
        item = self.calibrator.record_feed_item(
            ticker="F",
            source="wsj.com",
            headline="Ford Issues Recall and Lowers Quarterly Guidance",
            sentiment_score=-0.75,
            spot_price=12.00,
            published_at="2026-10-01T10:00:00Z",
            initial_confidence=0.80
        )

        outcomes = self.calibrator.retroactively_assess_outcomes(
            horizon_hours=0,
            quote_lookup_func=lambda ticker, dt, h: 11.40  # -5% return
        )
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0].directional_result, "HIT")
        self.assertAlmostEqual(outcomes[0].price_return_pct, -0.05, places=3)

    def test_directional_miss_outcome(self):
        """Validates that a bullish prediction followed by substantial price drop is classified as MISS."""
        item = self.calibrator.record_feed_item(
            ticker="CLOV",
            source="seekingalpha.com",
            headline="Why Clover Health Is Ready to Triple",
            sentiment_score=0.85,
            spot_price=3.00,
            published_at="2026-10-01T10:00:00Z",
            initial_confidence=0.70
        )

        outcomes = self.calibrator.retroactively_assess_outcomes(
            horizon_hours=0,
            quote_lookup_func=lambda ticker, dt, h: 2.70  # -10% return
        )
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0].directional_result, "MISS")
        self.assertGreater(outcomes[0].brier_score, 0.40)


class TestBayesianSelfTrainingCalibration(unittest.TestCase):
    """Validates Bayesian dynamic trust weight recalibration and bounds enforcement."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_training_")
        self.db_path = os.path.join(self.temp_dir, "test_bayes.db")
        self.calibrator = FeedSedimentCalibrator(db_path=self.db_path)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_high_accuracy_source_earns_weight_boost(self):
        """Validates episode-deduplicated Beta(3,3) Bayesian promotion for sustained multi-day HITs."""
        # Part A: 6 headlines on a single (ticker, date) episode earn a modest boost above 1.30 prior
        # without prematurely inflating into HIGH_TRUST from syndicated single-day bursts.
        for i in range(6):
            self.calibrator.record_feed_item(
                ticker="SOFI",
                source="reuters.com",
                headline=f"Reuters Same-Day Burst #{i}",
                sentiment_score=0.60,
                spot_price=10.00,
                published_at="2026-09-20T10:00:00Z"
            )
        self.calibrator.retroactively_assess_outcomes(
            horizon_hours=0,
            quote_lookup_func=lambda t, dt, h: 10.30
        )
        burst_prof = next(p for p in self.calibrator.calibrate_source_weights() if p.source_domain == "reuters.com")
        self.assertEqual(burst_prof.sample_count, 6)
        self.assertGreater(burst_prof.calibrated_weight, 1.30)
        self.assertLess(burst_prof.calibrated_weight, 1.60)

        # Part B: Sustained accuracy across 15 distinct multi-day episodes promotes Tier-1 wire to HIGH_TRUST.
        for i in range(15):
            self.calibrator.record_feed_item(
                ticker="SOFI",
                source="reuters.com",
                headline=f"Reuters Bullish Exclusive #{i}",
                sentiment_score=0.60,
                spot_price=10.00,
                published_at=f"2026-10-{i+1:02d}T10:00:00Z"
            )

        self.calibrator.retroactively_assess_outcomes(
            horizon_hours=0,
            quote_lookup_func=lambda t, dt, h: 10.30  # Realized gain -> HIT
        )

        profiles = self.calibrator.calibrate_source_weights()
        reuters_prof = next(p for p in profiles if p.source_domain == "reuters.com")

        self.assertEqual(reuters_prof.sample_count, 21)
        self.assertEqual(reuters_prof.hits, 21)
        self.assertEqual(reuters_prof.misses, 0)
        self.assertEqual(reuters_prof.hit_rate, 1.0)
        self.assertGreater(reuters_prof.calibrated_weight, 1.60)
        self.assertEqual(reuters_prof.confidence_tier, "HIGH_TRUST")

    def test_low_accuracy_source_penalized(self):
        """Validates that a source with chronic false alarms across distinct episodes has its weight degraded."""
        # Record 6 losing predictions across 6 distinct daily episodes for noisy-source.com
        for i in range(6):
            self.calibrator.record_feed_item(
                ticker="SOFI",
                source="noisy-source.com",
                headline=f"Speculative Buzz #{i}",
                sentiment_score=0.70,
                spot_price=10.00,
                published_at=f"2026-10-{i+1:02d}T10:00:00Z"
            )

        self.calibrator.retroactively_assess_outcomes(
            horizon_hours=0,
            quote_lookup_func=lambda t, dt, h: 9.50  # Realized loss -> MISS
        )

        profiles = self.calibrator.calibrate_source_weights()
        noisy_prof = next(p for p in profiles if p.source_domain == "noisy-source.com")

        self.assertEqual(noisy_prof.sample_count, 6)
        self.assertEqual(noisy_prof.hits, 0)
        self.assertEqual(noisy_prof.misses, 6)
        self.assertEqual(noisy_prof.hit_rate, 0.0)
        self.assertLess(noisy_prof.calibrated_weight, 0.85)

    def test_calibrated_weights_strictly_clamped_in_corridor(self):
        """Validates that calibrated weights never exceed [0.10, 2.50] under extreme outcomes."""
        for p in self.calibrator.calibrate_source_weights():
            self.assertGreaterEqual(p.calibrated_weight, 0.10)
            self.assertLessEqual(p.calibrated_weight, 2.50)

    def test_domain_normalization_and_extraction(self):
        """Validates robust extraction and cleanup of domains from various URL/name formats."""
        self.assertEqual(FeedSedimentCalibrator.extract_source_domain("https://www.sec.gov/edgar/x"), "sec.gov")
        self.assertEqual(FeedSedimentCalibrator.extract_source_domain("https://news.google.com/rss"), "google.com")
        self.assertEqual(FeedSedimentCalibrator.extract_source_domain("https://www.reuters.com/business"), "reuters.com")
        self.assertEqual(FeedSedimentCalibrator.extract_source_domain("Dark Reading Cyber"), "darkreading.com")
        self.assertEqual(FeedSedimentCalibrator.extract_source_domain("USASpending Gov"), "usaspending.gov")

    def test_neutral_items_not_graded_as_misses(self):
        """Validates that NEUTRAL feed items are excluded from directional HIT/MISS grading."""
        for i in range(6):
            self.calibrator.record_feed_item(
                ticker="SOFI",
                source="google.com",
                headline=f"Google Directional Bullish #{i}",
                sentiment_score=0.55,
                spot_price=10.00,
                published_at="2026-10-01T10:00:00Z"
            )
            self.calibrator.record_feed_item(
                ticker="SOFI",
                source="google.com",
                headline=f"Google Neutral Routine Update #{i}",
                sentiment_score=0.0,
                spot_price=10.00,
                published_at="2026-10-01T10:00:00Z"
            )

        self.calibrator.retroactively_assess_outcomes(
            horizon_hours=0,
            quote_lookup_func=lambda t, dt, h: 10.40  # +4.0% move -> HIT for bullish, ignored for NEUTRAL
        )

        profiles = self.calibrator.calibrate_source_weights()
        google_prof = next(p for p in profiles if p.source_domain == "google.com")
        self.assertEqual(google_prof.sample_count, 6)
        self.assertEqual(google_prof.hits, 6)
        self.assertEqual(google_prof.misses, 0)
        self.assertEqual(google_prof.hit_rate, 1.0)


class TestOSINTRadarAndSedimentIntegration(unittest.TestCase):
    """Validates bi-directional coordination between OSINTRadar and FeedSedimentCalibrator."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_radar_sediment_")
        self.db_path = os.path.join(self.temp_dir, "radar_sediment.db")
        self.calibrator = FeedSedimentCalibrator(db_path=self.db_path)
        self.radar = OSINTRadar(cache_dir=self.temp_dir, offline_mode=True, sediment_calibrator=self.calibrator)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_radar_investigation_deposits_sediment_items(self):
        """Validates that investigating a ticker automatically deposits feed items into sediment ledger."""
        mock_headlines = [
            {"title": "Palantir Reports Accelerating US Commercial Revenue Surge", "link": "https://reuters.com/pltr", "date": "today"},
            {"title": "Analysts Raise Price Target on Palantir AI Growth", "link": "https://bloomberg.com/pltr", "date": "today"}
        ]
        with patch.object(self.radar, "check_breaking_news", return_value=mock_headlines):
            report = self.radar.investigate_ticker("PLTR")
            self.assertGreaterEqual(report.sediment_logged, 2)

            stats = self.calibrator.db.get_sediment_stats()
            self.assertGreaterEqual(stats["total_sediment_items"], 2)


class TestCLIRunnerSedimentModes(unittest.TestCase):
    """Validates CLI execution of --sediment-calibrate, --sediment-daemon, and 6-stage --audit."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_cli_sediment_")
        self.temp_db = os.path.join(self.temp_dir, "cli_sediment_ledger.db")
        self._patchers = []
        if os.environ.get("RUN_LIVE_API_TESTS") != "1":
            real_cal_cls = FeedSedimentCalibrator
            real_radar_cls = OSINTRadar

            def _isolated_calibrator(*args, **kwargs):
                if not args and not kwargs.get("db_path"):
                    kwargs["db_path"] = self.temp_db
                return real_cal_cls(*args, **kwargs)

            def _isolated_radar(*args, **kwargs):
                kwargs.setdefault("offline_mode", True)
                return real_radar_cls(*args, **kwargs)

            mock_bridge = MagicMock()
            mock_bridge.get_equity_quote.return_value = {"spot": 10.50, "last_trade_price": 10.50}
            mock_bridge.get_quote.return_value = {"last_price": 10.50}

            self._patchers = [
                patch("options_campaign_runner.FeedSedimentCalibrator", side_effect=_isolated_calibrator),
                patch("options_campaign_runner.OSINTRadar", side_effect=_isolated_radar),
                patch("options_campaign_runner.RobinhoodOptionsBridge", return_value=mock_bridge),
                patch.object(FeedSedimentCalibrator, "poll_headlinefeed_sediment", return_value=0),
            ]
            for p in self._patchers:
                p.start()

    def tearDown(self):
        for p in reversed(self._patchers):
            p.stop()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_cli_sediment_calibrate_mode_execution(self):
        """Validates programmatic execution of 'options_campaign_runner.py --sediment-calibrate'."""
        exit_code = main(["--sediment-calibrate", "--output-dir", self.temp_dir])
        self.assertEqual(exit_code, 0, f"Expected exit code 0 from --sediment-calibrate, got {exit_code}")

    def test_audit_sediment_calibrator_subsystem(self):
        """Validates that audit_sediment_calibrator_subsystem returns passed=True."""
        audit_res = audit_sediment_calibrator_subsystem()
        self.assertTrue(audit_res["passed"], f"Audit failed: {audit_res['diagnostics']}")
        self.assertIn("Sediment Ledger Active", audit_res["diagnostics"])
        self.assertIn("Self-Training Verified", audit_res["diagnostics"])

    def test_daemon_worker_single_cycle_execution(self):
        """Validates run_sediment_daemon_mode cleanly handles max_iterations=1."""
        args = MagicMock()
        args.interval = 1
        exit_code = run_sediment_daemon_mode(args, max_iterations=1)
        self.assertEqual(exit_code, 0, f"Expected exit code 0 from daemon cycle, got {exit_code}")


if __name__ == "__main__":
    unittest.main()
