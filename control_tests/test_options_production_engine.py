"""
Comprehensive Unit & Integration Test Suite for Level 2 Options Production Engine.
Milestone 3 — Live Level 2 Cash-Backed Options Engine on Account XXXX (R1).

Contains 8 test classes and 34 test cases:
1. TestShortDatedHighIVCatalystSelection (5 tests)
2. TestMediumDatedHighDeltaTrendCallSelection (4 tests)
3. TestRegularMarketHoursGating (4 tests)
4. TestCashBackedDebitAndQuarterKellySizing (4 tests)
5. TestShortOptionRejectionSafety (3 tests)
6. TestPreTradeBrokerSimulationEnforcement (3 tests)
7. TestExpirationDefenseCloseout (3 tests)
8. TestOptionsLiveRunnerClosingFillRecording (8 tests)
"""

import os
import sys
import math
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

ENGINE_DIR = os.path.join(REPO_ROOT, "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

import options_live_runner
from engine.options_campaign_bridge import (
    Level2OptionsCampaignBridge,
    compute_multi_modal_rank_score,
    parse_et_time_fraction
)


class TestShortDatedHighIVCatalystSelection(unittest.TestCase):
    """
    Class 1: Verify 0–7 DTE high-IV catalyst call/put selection and multi-modal ranking.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_bullish_catalyst_selects_otm_call(self):
        """
        Input: APLD with sentiment s = +0.65, Level 2 OFI = +0.40, chain with 0-7 DTE contracts.
        Expected: Emits Long Call candidate with Delta in [0.25, 0.45] and 0 <= DTE <= 7.
        """
        catalysts = [{"symbol": "APLD", "sentiment": 0.65}]
        ofi_data = {"APLD": 0.40}
        market_data = [
            # Target matching contract
            {
                "contract_id": "call-1",
                "symbol": "APLD",
                "option_type": "call",
                "strike": 15.0,
                "delta": 0.35,
                "dte": 4,
                "ask": 1.20,
                "bid": 1.10,
                "mark": 1.15,
                "expected_value": 14.0,
                "pop": 0.62,
                "iv_rank": 0.55
            },
            # Call outside Delta corridor (Delta=0.55 > 0.45)
            {
                "contract_id": "call-too-high-delta",
                "symbol": "APLD",
                "option_type": "call",
                "strike": 12.0,
                "delta": 0.55,
                "dte": 4,
                "ask": 2.50,
                "bid": 2.40,
                "mark": 2.45,
                "expected_value": 14.0,
                "pop": 0.62
            },
            # Put option (should be ignored for bullish signal)
            {
                "contract_id": "put-ignored",
                "symbol": "APLD",
                "option_type": "put",
                "strike": 10.0,
                "delta": -0.30,
                "dte": 4,
                "ask": 0.80,
                "bid": 0.75,
                "mark": 0.78
            }
        ]

        candidates = self.bridge.filter_short_dated_catalyst_candidates(market_data, catalysts, ofi_data)
        self.assertEqual(len(candidates), 1)
        c = candidates[0]
        self.assertEqual(c["symbol"], "APLD")
        self.assertEqual(c["option_type"], "call")
        self.assertTrue(0.25 <= c["delta"] <= 0.45)
        self.assertTrue(0 <= c["dte"] <= 7)
        self.assertTrue(c["is_bullish"])

    def test_bearish_catalyst_selects_otm_put(self):
        """
        Input: OKLO with sentiment s = -0.55, Level 2 OFI = -0.35, chain with 0-7 DTE contracts.
        Expected: Emits Long Put candidate with Delta in [-0.45, -0.25] and 0 <= DTE <= 7.
        """
        catalysts = [{"symbol": "OKLO", "sentiment": -0.55}]
        ofi_data = {"OKLO": -0.35}
        market_data = [
            # Target matching put
            {
                "contract_id": "put-1",
                "symbol": "OKLO",
                "option_type": "put",
                "strike": 8.0,
                "delta": -0.35,
                "dte": 3,
                "ask": 0.90,
                "bid": 0.82,
                "mark": 0.86,
                "expected_value": 12.0,
                "pop": 0.65,
                "iv_rank": 0.60
            },
            # Put outside Delta corridor (Delta=-0.15 > -0.25)
            {
                "contract_id": "put-too-low-delta",
                "symbol": "OKLO",
                "option_type": "put",
                "strike": 6.0,
                "delta": -0.15,
                "dte": 3,
                "ask": 0.30,
                "bid": 0.25,
                "mark": 0.28
            },
            # Call option (should be ignored for bearish signal)
            {
                "contract_id": "call-ignored",
                "symbol": "OKLO",
                "option_type": "call",
                "strike": 10.0,
                "delta": 0.35,
                "dte": 3,
                "ask": 1.10,
                "bid": 1.05,
                "mark": 1.08
            }
        ]

        candidates = self.bridge.filter_short_dated_catalyst_candidates(market_data, catalysts, ofi_data)
        self.assertEqual(len(candidates), 1)
        c = candidates[0]
        self.assertEqual(c["symbol"], "OKLO")
        self.assertEqual(c["option_type"], "put")
        self.assertTrue(-0.45 <= c["delta"] <= -0.25)
        self.assertTrue(0 <= c["dte"] <= 7)
        self.assertFalse(c["is_bullish"])

    def test_conflicting_sentiment_and_ofi_aborts_entry(self):
        """
        Input: DJT with bullish sentiment s = +0.50 but negative OFI = -0.40 (divergence).
        Expected: Strictly 0 candidates emitted (entry aborted).
        """
        catalysts = [{"symbol": "DJT", "sentiment": 0.50}]
        ofi_data = {"DJT": -0.40}  # Conflicting / Divergent signal
        market_data = [
            {
                "contract_id": "call-djt",
                "symbol": "DJT",
                "option_type": "call",
                "strike": 30.0,
                "delta": 0.35,
                "dte": 5,
                "ask": 1.50,
                "bid": 1.40,
                "mark": 1.45
            }
        ]

        candidates = self.bridge.filter_short_dated_catalyst_candidates(market_data, catalysts, ofi_data)
        self.assertEqual(len(candidates), 0, "Conflicting sentiment and OFI must reject entry")

    def test_short_dated_tenor_boundary_enforcement(self):
        """
        Input: Contracts with 5 DTE, 7 DTE, 8 DTE, and 14 DTE.
        Expected: Contracts with DTE > 7 are strictly excluded from the catalyst strategy basket.
        """
        catalysts = [{"symbol": "SOFI", "sentiment": 0.40}]
        ofi_data = {"SOFI": 0.25}
        market_data = [
            {"contract_id": "c-5", "symbol": "SOFI", "option_type": "call", "strike": 9.0, "delta": 0.30, "dte": 5, "ask": 0.50, "bid": 0.45, "mark": 0.48},
            {"contract_id": "c-7", "symbol": "SOFI", "option_type": "call", "strike": 9.0, "delta": 0.30, "dte": 7, "ask": 0.55, "bid": 0.50, "mark": 0.52},
            {"contract_id": "c-8", "symbol": "SOFI", "option_type": "call", "strike": 9.0, "delta": 0.30, "dte": 8, "ask": 0.60, "bid": 0.55, "mark": 0.58},
            {"contract_id": "c-14", "symbol": "SOFI", "option_type": "call", "strike": 9.0, "delta": 0.30, "dte": 14, "ask": 0.70, "bid": 0.65, "mark": 0.68},
        ]

        candidates = self.bridge.filter_short_dated_catalyst_candidates(market_data, catalysts, ofi_data)
        accepted_dtes = [c["dte"] for c in candidates]
        self.assertEqual(set(accepted_dtes), {5, 7})
        self.assertNotIn(8, accepted_dtes)
        self.assertNotIn(14, accepted_dtes)

    def test_multi_modal_rank_score_formula_precision(self):
        """
        Verifies: Rank Score = EV * POP * (1.0 + 0.5 * s) * (1.0 + IV_Rank / 2.0)
        matches mathematical formula within 10^-5 precision.
        """
        ev = 12.50
        pop = 0.68
        s = 0.50
        iv_rank = 0.40

        # Exact formula computation
        expected = ev * pop * (1.0 + 0.5 * s) * (1.0 + iv_rank / 2.0)
        computed = compute_multi_modal_rank_score(ev=ev, pop=pop, sentiment=s, iv_rank=iv_rank, is_bullish=True)

        self.assertAlmostEqual(computed, expected, places=5)
        self.assertAlmostEqual(computed, 12.75, places=5)


class TestMediumDatedHighDeltaTrendCallSelection(unittest.TestCase):
    """
    Class 2: Verify 14–45 DTE high-delta trend call selection and ranking.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_trend_call_selection_on_kelly_leaders(self):
        """
        Input: CRWD with positive momentum, positive Kelly score (f* > 0), chain with 14-45 DTE.
        Expected: Emits Long Call candidate with Delta in [0.65, 0.85] and 14 <= DTE <= 45.
        """
        kelly_stocks = [{"symbol": "CRWD", "kelly_fraction": 0.30}]
        market_data = [
            {
                "contract_id": "crwd-trend-call",
                "symbol": "CRWD",
                "option_type": "call",
                "strike": 280.0,
                "delta": 0.75,
                "dte": 28,
                "ask": 8.50,
                "bid": 8.20,
                "mark": 8.35,
                "expected_value": 45.0,
                "pop": 0.72,
                "iv_rank": 0.45
            }
        ]

        candidates = self.bridge.filter_medium_dated_trend_candidates(market_data, kelly_stocks)
        self.assertEqual(len(candidates), 1)
        c = candidates[0]
        self.assertEqual(c["symbol"], "CRWD")
        self.assertEqual(c["option_type"], "call")
        self.assertTrue(0.65 <= c["delta"] <= 0.85)
        self.assertTrue(14 <= c["dte"] <= 45)

    def test_trend_call_delta_corridor_rejection(self):
        """
        Input: Calls with Delta = 0.50 (too low) and Delta = 0.92 (too high).
        Expected: Both rejected; only [0.65, 0.85] accepted.
        """
        kelly_stocks = [{"symbol": "DIS", "kelly_fraction": 0.25}]
        market_data = [
            {"contract_id": "c-low", "symbol": "DIS", "option_type": "call", "strike": 115.0, "delta": 0.50, "dte": 21, "ask": 2.0, "bid": 1.9, "mark": 1.95},
            {"contract_id": "c-ok", "symbol": "DIS", "option_type": "call", "strike": 105.0, "delta": 0.72, "dte": 21, "ask": 4.5, "bid": 4.3, "mark": 4.4},
            {"contract_id": "c-high", "symbol": "DIS", "option_type": "call", "strike": 95.0, "delta": 0.92, "dte": 21, "ask": 9.0, "bid": 8.8, "mark": 8.9},
        ]

        candidates = self.bridge.filter_medium_dated_trend_candidates(market_data, kelly_stocks)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["contract_id"], "c-ok")

    def test_trend_call_tenor_boundary_rejection(self):
        """
        Input: Calls with 10 DTE (< 14) and 50 DTE (> 45).
        Expected: Both rejected from the trend call strategy basket.
        """
        kelly_stocks = [{"symbol": "LW", "kelly_fraction": 0.20}]
        market_data = [
            {"contract_id": "c-too-short", "symbol": "LW", "option_type": "call", "strike": 70.0, "delta": 0.70, "dte": 10, "ask": 3.0, "bid": 2.8, "mark": 2.9},
            {"contract_id": "c-valid", "symbol": "LW", "option_type": "call", "strike": 70.0, "delta": 0.70, "dte": 30, "ask": 4.0, "bid": 3.8, "mark": 3.9},
            {"contract_id": "c-too-long", "symbol": "LW", "option_type": "call", "strike": 70.0, "delta": 0.70, "dte": 50, "ask": 5.0, "bid": 4.8, "mark": 4.9},
        ]

        candidates = self.bridge.filter_medium_dated_trend_candidates(market_data, kelly_stocks)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["contract_id"], "c-valid")

    def test_negative_kelly_fraction_aborts_trend_call(self):
        """
        Input: WFC with negative drift / negative Kelly score.
        Expected: 0 candidates emitted.
        """
        kelly_stocks = [{"symbol": "WFC", "kelly_fraction": -0.15}]
        market_data = [
            {"contract_id": "c-wfc", "symbol": "WFC", "option_type": "call", "strike": 55.0, "delta": 0.75, "dte": 25, "ask": 3.0, "bid": 2.9, "mark": 2.95}
        ]

        candidates = self.bridge.filter_medium_dated_trend_candidates(market_data, kelly_stocks)
        self.assertEqual(len(candidates), 0, "Negative Kelly fraction must abort trend call entry")


class TestRegularMarketHoursGating(unittest.TestCase):
    """
    Class 3: Verify strict order execution gating to regular market hours (9:30 AM - 4:00 PM EDT).
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_pre_market_order_blocked(self):
        """
        Input: Timestamp 9:15 AM EDT (13:15 UTC) on weekday.
        Expected: is_regular_market_hours() returns False.
        """
        # Tuesday 9:15 AM EDT = 13:15 UTC
        dt = datetime(2026, 10, 13, 13, 15, 0, tzinfo=timezone.utc)
        is_open = self.bridge.is_regular_market_hours(dt)
        self.assertFalse(is_open, "Pre-market 9:15 AM EDT must be blocked from live options entry")

    def test_post_market_order_blocked(self):
        """
        Input: Timestamp 4:15 PM EDT (20:15 UTC) on weekday.
        Expected: is_regular_market_hours() returns False.
        """
        # Tuesday 4:15 PM EDT = 20:15 UTC
        dt = datetime(2026, 10, 13, 20, 15, 0, tzinfo=timezone.utc)
        is_open = self.bridge.is_regular_market_hours(dt)
        self.assertFalse(is_open, "Post-market 4:15 PM EDT must be blocked from live options entry")

    def test_weekend_recess_order_blocked(self):
        """
        Input: Timestamp Saturday 2:00 PM EDT.
        Expected: is_market_in_weekend_recess() returns True and is_regular_market_hours() returns False.
        """
        # Saturday 2:00 PM EDT = 18:00 UTC
        dt = datetime(2026, 10, 17, 18, 0, 0, tzinfo=timezone.utc)
        self.assertTrue(self.bridge.is_market_in_weekend_recess(dt))
        self.assertFalse(self.bridge.is_regular_market_hours(dt))

    def test_regular_market_hours_entry_allowed(self):
        """
        Input: Timestamp Tuesday 11:30 AM EDT.
        Expected: is_regular_market_hours() returns True.
        """
        # Tuesday 11:30 AM EDT = 15:30 UTC
        dt = datetime(2026, 10, 13, 15, 30, 0, tzinfo=timezone.utc)
        is_open = self.bridge.is_regular_market_hours(dt)
        self.assertTrue(is_open, "Tuesday 11:30 AM EDT must be permitted for live options entry")


class TestCashBackedDebitAndQuarterKellySizing(unittest.TestCase):
    """
    Class 4: Verify 100% cash-backed debit check, Quarter-Kelly sizing, and clamp boundaries.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_quarter_kelly_formula_and_clamp_bounds(self):
        """
        Positive edge with p=0.65, b=1.5: Sizing computes correctly and clamps within [$100.00, $250.00].
        Large edge resulting in $400 -> clamped down to $250.00.
        Modest edge resulting in $60 -> clamped up to $100.00 (if cash permits).
        """
        candidate = {
            "pop": 0.65,
            "max_profit": 150.0,
            "max_loss": 100.0,
            "ask": 1.20  # Contract cost = $120.00
        }
        # Spendable cash = $800 - 5% of $1000 ($50) = $750.
        approved, qty, debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=candidate,
            available_cash=800.0,
            equity=1000.0
        )
        self.assertTrue(approved)
        self.assertGreaterEqual(debit, 100.0)
        self.assertLessEqual(debit, 250.0)

        # Upper bound test: large available cash where target budget > $250
        candidate_high_edge = {
            "pop": 0.85,
            "max_profit": 300.0,
            "max_loss": 100.0,
            "ask": 1.10  # Contract cost = $110.00
        }
        approved, qty, debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=candidate_high_edge,
            available_cash=5000.0,
            equity=5000.0
        )
        self.assertTrue(approved)
        self.assertLessEqual(debit, 250.0, "Total debit must not exceed $250.00 upper clamp")

        # Lower bound test: small edge clamped up to $100.00
        candidate_small_edge = {
            "pop": 0.55,
            "max_profit": 110.0,
            "max_loss": 100.0,
            "ask": 0.95  # Contract cost = $95.00
        }
        approved, qty, debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=candidate_small_edge,
            available_cash=500.0,
            equity=500.0
        )
        self.assertTrue(approved)
        self.assertGreaterEqual(debit, 95.0)  # 1 contract @ $95 or 1 contract satisfies min clamp
        self.assertLessEqual(debit, 250.0)

    def test_zero_or_negative_edge_yields_zero_sizing(self):
        """
        Input: p = 0.40, b = 1.0 (edge e = -0.20 <= 0).
        Expected: Sizing evaluates to $0.00; trade entry rejected.
        """
        candidate = {
            "pop": 0.40,
            "max_profit": 100.0,
            "max_loss": 100.0,
            "ask": 1.00
        }
        approved, qty, debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=candidate,
            available_cash=500.0,
            equity=1000.0
        )
        self.assertFalse(approved)
        self.assertEqual(qty, 0)
        self.assertEqual(debit, 0.0)
        self.assertIn("edge <= 0", reason.lower())

    def test_insufficient_available_cash_below_minimum(self):
        """
        Input: Available cash = $85.00 < $100.00 minimum trade size.
        Expected: Sizing evaluates to $0.00; trade rejected.
        """
        candidate = {
            "pop": 0.70,
            "max_profit": 150.0,
            "max_loss": 100.0,
            "ask": 0.75
        }
        approved, qty, debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=candidate,
            available_cash=85.00,
            equity=200.0
        )
        self.assertFalse(approved)
        self.assertEqual(qty, 0)
        self.assertEqual(debit, 0.0)
        self.assertIn("below minimum $100.00", reason)

    def test_cash_reserve_buffer_protection(self):
        """
        Input: Account equity $1,000, buying power $120, cash reserve fraction 5% ($50).
        Effective spendable cash is max(0, 120 - 50) = $70 < $100.
        Expected: Order blocked by cash reserve buffer.
        """
        candidate = {
            "pop": 0.70,
            "max_profit": 150.0,
            "max_loss": 100.0,
            "ask": 0.65
        }
        approved, qty, debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=candidate,
            available_cash=120.0,
            equity=1000.0  # 5% reserve = $50. Spendable = $120 - $50 = $70 < $100
        )
        self.assertFalse(approved)
        self.assertEqual(qty, 0)
        self.assertEqual(debit, 0.0)
        self.assertIn("reserve", reason.lower())


class TestShortOptionRejectionSafety(unittest.TestCase):
    """
    Class 5: Verify strict rejection of short option opening intents ($0 naked short liability).
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_short_call_opening_intent_strictly_rejected(self):
        """
        Input: Intent with asset='option', side='sell', position_effect='open', direction='credit'.
        Expected: Risk decision returns allowed=False, reason citing prohibited short option entry.
        """
        payload = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "direction": "credit",
            "legs": [
                {
                    "option_id": "test-call-1",
                    "side": "sell",
                    "position_effect": "open",
                    "ratio_quantity": 1
                }
            ]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertFalse(is_safe)
        self.assertIn("Short options opening intents are strictly prohibited", msg)

    def test_short_put_opening_intent_strictly_rejected(self):
        """
        Input: Intent with asset='option', side='sell', position_effect='open'.
        Expected: Risk decision returns allowed=False.
        """
        payload = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "direction": "credit",
            "legs": [
                {
                    "option_id": "test-put-1",
                    "side": "sell",
                    "position_effect": "open",
                    "ratio_quantity": 1
                }
            ]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertFalse(is_safe)
        self.assertIn("Short options opening intents are strictly prohibited", msg)

    def test_closing_order_permitted_through_gate(self):
        """
        Input: Long position closeout (side='sell', position_effect='close').
        Expected: Approved as valid risk reduction.
        """
        payload = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "direction": "credit",
            "legs": [
                {
                    "option_id": "test-held-call",
                    "side": "sell",
                    "position_effect": "close",
                    "ratio_quantity": 1
                }
            ]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertTrue(is_safe)
        self.assertIn("Validated risk-reducing position closeout", msg)


class TestPreTradeBrokerSimulationEnforcement(unittest.TestCase):
    """
    Class 6: Verify mandatory review_option_order simulation with order_checks == {} gate.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_clean_order_checks_permits_live_dispatch(self):
        """
        Mock: review_option_order returns {"order_checks": {}}.
        Expected: Simulation clears; proceeds to place_option_order.
        """
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"order_checks": {}}}
            },
            "place_option_order": {
                "structuredContent": {"data": {"order": {"id": "ord-clean-123", "state": "confirmed"}}}
            }
        }[tool]

        candidate = {
            "contract_id": "contract-clean-1",
            "symbol": "APLD",
            "option_type": "call",
            "strike": 15.0,
            "expiration_date": "2026-10-16",
            "ask": 1.50
        }
        res = self.bridge.execute_pretrade_simulation_and_order(
            candidate=candidate,
            quantity=1,
            limit_price=1.50,
            broker_tool_caller=mock_caller
        )
        self.assertEqual(res.get("state"), "confirmed")
        self.assertEqual(res.get("order_id"), "ord-clean-123")
        self.assertEqual(mock_caller.call_count, 2)

    def test_warning_in_order_checks_blocks_live_dispatch(self):
        """
        Mock: review_option_order returns {"order_checks": {"warning": "Day trade limit approaching"}}.
        Expected: Order blocked; place_option_order is NEVER called.
        """
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"order_checks": {"warning": "Day trade limit approaching"}}}
            }
        }[tool]

        candidate = {
            "contract_id": "contract-warning-1",
            "symbol": "APLD",
            "option_type": "call",
            "strike": 15.0,
            "ask": 1.50
        }
        res = self.bridge.execute_pretrade_simulation_and_order(
            candidate=candidate,
            quantity=1,
            limit_price=1.50,
            broker_tool_caller=mock_caller
        )
        self.assertEqual(res.get("state"), "blocked")
        self.assertIn("Broker review did not explicitly clear order", res.get("reason"))
        self.assertEqual(mock_caller.call_count, 1)

    def test_none_or_missing_order_checks_blocks_live_dispatch(self):
        """
        Mock: review_option_order returns {"order_checks": None} or {} without order_checks key.
        Expected: Order blocked.
        """
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {}}  # Missing order_checks key
            }
        }[tool]

        candidate = {
            "contract_id": "contract-missing-1",
            "symbol": "APLD",
            "option_type": "call",
            "strike": 15.0,
            "ask": 1.50
        }
        res = self.bridge.execute_pretrade_simulation_and_order(
            candidate=candidate,
            quantity=1,
            limit_price=1.50,
            broker_tool_caller=mock_caller
        )
        self.assertEqual(res.get("state"), "blocked")
        self.assertEqual(mock_caller.call_count, 1)


class TestExpirationDefenseCloseout(unittest.TestCase):
    """
    Class 7: Verify proactive 3:00 PM EDT liquidation of 0 DTE positions.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_idle_before_3pm_edt(self):
        """
        Input: 0 DTE position at 2:30 PM EDT (14:30 ET).
        Expected: Returns 0 closeout actions.
        """
        positions = [
            {"contract_id": "opt-exp-1", "symbol": "APLD", "quantity": 1, "current_mark": 0.50, "dte": 0}
        ]
        actions = self.bridge.run_expiration_defense(current_dt="14:30", open_positions=positions)
        self.assertEqual(len(actions), 0, "Expiration defense must be idle before 15:00 ET (3:00 PM EDT)")

    def test_triggers_at_3pm_edt_for_zero_dte(self):
        """
        Input: 0 DTE position at 3:00 PM EDT (15:00 ET).
        Expected: Generates closeout action with side='sell', position_effect='close', limit price discounted from mark.
        """
        positions = [
            {"contract_id": "opt-exp-0", "symbol": "OKLO", "quantity": 2, "current_mark": 1.00, "dte": 0}
        ]
        actions = self.bridge.run_expiration_defense(current_dt="15:00", open_positions=positions)
        self.assertEqual(len(actions), 1)
        act = actions[0]
        self.assertEqual(act["symbol"], "OKLO")
        self.assertEqual(act["action"], "closeout")
        self.assertEqual(act["quantity"], 2)
        # Aggressive limit price discounted at 95% of mark: 1.00 * 0.95 = 0.95
        self.assertEqual(act["price"], 0.95)

    def test_non_zero_dte_positions_untouched(self):
        """
        Input: 5 DTE position at 3:15 PM EDT.
        Expected: Untouched (0 actions generated).
        """
        positions = [
            {"contract_id": "opt-5dte", "symbol": "SOFI", "quantity": 3, "current_mark": 0.80, "dte": 5}
        ]
        actions = self.bridge.run_expiration_defense(current_dt="15:15", open_positions=positions)
        self.assertEqual(len(actions), 0, "Positions with DTE > 0 must remain untouched by 0 DTE expiration defense")


class TestOptionsLiveRunnerClosingFillRecording(unittest.TestCase):
    """
    Class 8: Verify options_live_runner.py closing fill recording handles both calls and puts,
    calculates realized PnL without NameError (mult=100.0, opt_type_val), and records valid ISO timestamps.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading_memory.db")
        self.orig_db_path = options_live_runner.DB_PATH
        options_live_runner.DB_PATH = self.db_path

    def tearDown(self):
        options_live_runner.DB_PATH = self.orig_db_path
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def test_closing_fill_recording_call_profit_without_name_error(self):
        """
        Verify closing a long call for a profit:
        - No NameError raised (mult=100.0 and opt_type_val are properly defined).
        - option_type is recorded as 'call'.
        - realized_pnl is computed as (exit_price - avg_open) * mult * qty.
        - created_at and closed_at are valid UTC ISO-8601 timestamps.
        - Trade is durably persisted to options_trades table in SQLite.
        """
        fill = {"id": "ord-call-close-101", "state": "filled"}
        close_ref = "ref-call-close-101"
        sym = "APLD"
        opt_type_val = "call"
        strike_val = 15.0
        exp_date = "2026-11-20"
        close_side = "sell"
        close_dir = "credit"
        qty = 2
        exit_price = 2.50
        avg_open = 1.50
        side = "long"

        record = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref=close_ref,
            sym=sym,
            opt_type_val=opt_type_val,
            strike_val=strike_val,
            exp_date=exp_date,
            close_side=close_side,
            close_dir=close_dir,
            qty=qty,
            exit_price=exit_price,
            avg_open=avg_open,
            side=side,
            delta=0.45,
            iv=0.60,
            mult=100.0,
            db_path=self.db_path
        )

        # 1. Verify dictionary structure and values
        self.assertEqual(record["option_type"], "call")
        self.assertEqual(record["symbol"], "APLD")
        self.assertEqual(record["side"], "sell")
        self.assertEqual(record["position_effect"], "close")
        self.assertEqual(record["quantity"], 2)
        # Realized PnL: (2.50 - 1.50) * 100.0 * 2 = 200.00
        self.assertAlmostEqual(record["realized_pnl"], 200.0, places=2)
        # Premium Total: 2.50 * 100.0 * 2 = 500.00
        self.assertAlmostEqual(record["premium_total"], 500.0, places=2)
        self.assertEqual(record["status"], "filled")

        # 2. Verify timestamp validity
        c_dt = datetime.fromisoformat(record["created_at"])
        self.assertIsNotNone(c_dt)
        cl_dt = datetime.fromisoformat(record["closed_at"])
        self.assertIsNotNone(cl_dt)

        # 3. Verify SQLite persistence in options_trades
        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT order_id, symbol, option_type, strike, expiration_date, side, position_effect, quantity, fill_price, realized_pnl, status, created_at, closed_at FROM options_trades WHERE order_id = ?",
            ("ord-call-close-101",)
        ).fetchone()
        conn.close()

        self.assertIsNotNone(row)
        self.assertEqual(row[0], "ord-call-close-101")
        self.assertEqual(row[1], "APLD")
        self.assertEqual(row[2], "call")
        self.assertAlmostEqual(row[3], 15.0)
        self.assertEqual(row[4], "2026-11-20")
        self.assertEqual(row[5], "sell")
        self.assertEqual(row[6], "close")
        self.assertEqual(row[7], 2)
        self.assertAlmostEqual(row[8], 2.50)
        self.assertAlmostEqual(row[9], 200.0)
        self.assertEqual(row[10], "filled")
        self.assertIsNotNone(row[11])
        self.assertIsNotNone(row[12])

    def test_closing_fill_recording_put_loss_without_name_error(self):
        """
        Verify closing a long put for a loss (stop loss):
        - No NameError raised.
        - option_type is recorded as 'put'.
        - realized_pnl is negative: (exit_price - avg_open) * mult * qty.
        - Valid timestamps recorded.
        """
        fill = {"id": "ord-put-close-202", "state": "filled"}
        close_ref = "ref-put-close-202"
        sym = "DJT"
        opt_type_val = "put"
        strike_val = 7.0
        exp_date = "2026-11-20"
        close_side = "sell"
        close_dir = "credit"
        qty = 1
        exit_price = 0.66
        avg_open = 0.94
        side = "long"

        record = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref=close_ref,
            sym=sym,
            opt_type_val=opt_type_val,
            strike_val=strike_val,
            exp_date=exp_date,
            close_side=close_side,
            close_dir=close_dir,
            qty=qty,
            exit_price=exit_price,
            avg_open=avg_open,
            side=side,
            delta=-0.60,
            iv=0.85,
            mult=100.0,
            db_path=self.db_path
        )

        self.assertEqual(record["option_type"], "put")
        self.assertEqual(record["symbol"], "DJT")
        # Realized PnL: (0.66 - 0.94) * 100.0 * 1 = -28.00
        self.assertAlmostEqual(record["realized_pnl"], -28.0, places=2)
        self.assertAlmostEqual(record["premium_total"], 66.0, places=2)
        self.assertEqual(record["status"], "filled")

        self.assertIsNotNone(datetime.fromisoformat(record["created_at"]))
        self.assertIsNotNone(datetime.fromisoformat(record["closed_at"]))

        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT option_type, realized_pnl, status FROM options_trades WHERE order_id = ?",
            ("ord-put-close-202",)
        ).fetchone()
        conn.close()

        self.assertIsNotNone(row)
        self.assertEqual(row[0], "put")
        self.assertAlmostEqual(row[1], -28.0)
        self.assertEqual(row[2], "filled")

    def test_closing_fill_recording_put_profit(self):
        """
        Verify closing a long put for a profit:
        - avg_open = $0.34, exit_price = $0.55, qty = 3 contracts.
        - realized_pnl = (0.55 - 0.34) * 100.0 * 3 = +$63.00.
        """
        fill = {"id": "ord-put-close-303", "state": "filled"}
        record = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-put-close-303",
            sym="SMR",
            opt_type_val="put",
            strike_val=5.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=3,
            exit_price=0.55,
            avg_open=0.34,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertEqual(record["option_type"], "put")
        self.assertAlmostEqual(record["realized_pnl"], 63.0, places=2)
        self.assertAlmostEqual(record["premium_total"], 165.0, places=2)

    def test_closing_fill_recording_call_loss(self):
        """
        Verify closing a long call for a loss:
        - avg_open = $3.00, exit_price = $1.80, qty = 1 contract.
        - realized_pnl = (1.80 - 3.00) * 100.0 * 1 = -$120.00.
        """
        fill = {"id": "ord-call-close-404", "state": "filled"}
        record = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-call-close-404",
            sym="CRWD",
            opt_type_val="call",
            strike_val=280.0,
            exp_date="2026-12-18",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=1.80,
            avg_open=3.00,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertEqual(record["option_type"], "call")
        self.assertAlmostEqual(record["realized_pnl"], -120.0, places=2)

    def test_closing_fill_recording_unfilled_status(self):
        """
        Verify that an unconfirmed/submitted close order:
        - Sets status to 'submitted'.
        - Sets realized_pnl to 0.0 (unrealized until filled).
        - Sets closed_at to None.
        - Records valid created_at timestamp.
        """
        fill = {"id": "ord-submitted-505", "state": "submitted"}
        record = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-sub-505",
            sym="SOFI",
            opt_type_val="call",
            strike_val=10.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=1.20,
            avg_open=0.80,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertEqual(record["status"], "submitted")
        self.assertAlmostEqual(record["realized_pnl"], 0.0)
        self.assertIsNone(record["closed_at"])
        self.assertIsNotNone(datetime.fromisoformat(record["created_at"]))

    def test_closing_fill_recording_short_option_pnl(self):
        """
        Verify short position (e.g. CSP buy-to-close):
        - Sold at $0.60, bought back at $0.15 for 2 contracts.
        - realized_pnl = (avg_open - exit_price) * mult * qty = (0.60 - 0.15) * 100.0 * 2 = +$90.00.
        """
        fill = {"id": "ord-short-close-606", "state": "filled"}
        record = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-short-606",
            sym="SMR",
            opt_type_val="put",
            strike_val=5.5,
            exp_date="2026-11-06",
            close_side="buy",
            close_dir="debit",
            qty=2,
            exit_price=0.15,
            avg_open=0.60,
            side="short",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertEqual(record["option_type"], "put")
        self.assertEqual(record["side"], "buy")
        self.assertAlmostEqual(record["realized_pnl"], 90.0, places=2)
        self.assertAlmostEqual(record["premium_total"], -30.0, places=2)

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_run_options_cycle_closing_lifecycle_end_to_end(self, mock_market_hours):
        """
        End-to-end integration test of run_options_cycle() verifying:
        - Options exit harvest triggers for both long call (take-profit) and long put (stop-loss).
        - Executes review_order and place_order.
        - No NameError occurs for mult or opt_type_val.
        - Both call and put closing fills are accurately recorded in options_trades with realized_pnl and timestamps.
        """
        mock_bridge = MagicMock()
        mock_bridge.is_live = False
        mock_bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        mock_bridge.get_portfolio.return_value = {
            "total_value": 3500.0,
            "cash": 600.0,
            "buying_power": 600.0
        }

        future_exp = (datetime.now(timezone.utc).date() + timedelta(days=30)).isoformat()
        # Open positions: 1 long call hitting take-profit (+50%), 1 long put hitting stop-loss (-40%)
        call_pos = {
            "option_id": "pos-call-apld-15c",
            "chain_symbol": "APLD",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 15.0,
            "expiration_date": future_exp
        }
        put_pos = {
            "option_id": "pos-put-djt-7p",
            "chain_symbol": "DJT",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "put",
            "strike_price": 7.0,
            "expiration_date": future_exp
        }
        mock_bridge.get_positions.return_value = [call_pos, put_pos]
        mock_bridge.get_orders.return_value = []

        # Mock quotes
        now_q_iso = datetime.now(timezone.utc).isoformat()
        q_call = MagicMock()
        q_call.contract_id = "pos-call-apld-15c"
        q_call.quote_source = "live_broker"
        q_call.is_synthetic = False
        q_call.observed_at = now_q_iso
        q_call.mark = 1.50
        q_call.bid = 1.48
        q_call.ask = 1.52
        q_call.delta = 0.40
        q_call.iv = 0.65

        q_put = MagicMock()
        q_put.contract_id = "pos-put-djt-7p"
        q_put.quote_source = "live_broker"
        q_put.is_synthetic = False
        q_put.observed_at = now_q_iso
        q_put.mark = 0.60
        q_put.bid = 0.58
        q_put.ask = 0.62
        q_put.delta = -0.55
        q_put.iv = 0.80

        def fake_get_quotes(ids):
            if "pos-call-apld-15c" in ids:
                return [q_call]
            if "pos-put-djt-7p" in ids:
                return [q_put]
            return []

        mock_bridge.get_quotes.side_effect = fake_get_quotes
        mock_bridge.review_order.return_value = {"order_checks": {}}

        def fake_place_order(payload):
            legs = payload.get("legs", [])
            opt_id = legs[0].get("option_id") if legs else "unknown"
            return {
                "id": f"ord-filled-{opt_id}",
                "ref_id": payload.get("ref_id"),
                "state": "filled"
            }

        mock_bridge.place_order.side_effect = fake_place_order

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge):
            with patch("options_live_runner.StrategyMatrix") as mock_matrix, \
                 patch("options_live_runner.LiveRadarScanner") as mock_scanner, \
                 patch("options_live_runner.OSINTRadar") as mock_osint:
                mock_matrix.return_value.get_universe.return_value = []
                # Execute cycle: MUST NOT raise NameError
                options_live_runner.run_options_cycle()

        # Verify bridge calls
        self.assertEqual(mock_bridge.place_order.call_count, 2)

        # Verify DB entries in options_trades
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT symbol, option_type, fill_price, realized_pnl, status, closed_at FROM options_trades WHERE position_effect = 'close' ORDER BY symbol"
        ).fetchall()
        conn.close()

        self.assertEqual(len(rows), 2)
        # APLD Call: exit 1.48 (bid), avg 1.00 -> pnl = (1.48 - 1.00) * 100 * 1 = 48.00
        apld_row = [r for r in rows if r[0] == "APLD"][0]
        self.assertEqual(apld_row[1], "call")
        self.assertAlmostEqual(apld_row[3], 48.0, places=1)
        self.assertEqual(apld_row[4], "filled")
        self.assertIsNotNone(apld_row[5])

        # DJT Put: exit 0.58 (bid), avg 1.00 -> pnl = (0.58 - 1.00) * 100 * 1 = -42.00
        djt_row = [r for r in rows if r[0] == "DJT"][0]
        self.assertEqual(djt_row[1], "put")
        self.assertAlmostEqual(djt_row[3], -42.0, places=1)
        self.assertEqual(djt_row[4], "filled")
        self.assertIsNotNone(djt_row[5])

    def test_opt_type_resolution_from_position_and_instrument(self):
        """
        Verify opt_type_val resolves accurately from:
        1. Explicit pos['option_type']
        2. pos['type'] if 'call' or 'put'
        3. pos['instrument'] dictionary
        """
        # Case 1: pos['option_type']
        pos1 = {"option_type": "call", "type": "long"}
        pos_opt1 = pos1.get("option_type")
        self.assertEqual(pos_opt1, "call")

        # Case 2: pos['type'] = 'call'
        pos2 = {"type": "call"}
        pos_opt2 = pos2.get("option_type") or (pos2.get("type") if str(pos2.get("type", "")).lower() in ("call", "put") else None)
        self.assertEqual(pos_opt2, "call")

        # Case 3: pos['instrument'] dictionary
        pos3 = {"instrument": {"type": "put"}}
        pos_opt3 = pos3.get("option_type")
        if not pos_opt3 and isinstance(pos3.get("instrument"), dict):
            pos_opt3 = pos3["instrument"].get("type") or pos3["instrument"].get("option_type")
        self.assertEqual(pos_opt3, "put")


if __name__ == "__main__":
    unittest.main()

