"""
control_tests/test_challenger_m1_settlement_unwind_stress.py

Empirical Challenger Adversarial Stress Suite for Milestone 1:
Equity Book Freeze & 2-Wave Settlement/PDT Unwind.

Challenges & Empirical Verifications:
1. Property Invariant: wave1_settled_qty + wave2_unsettled_qty == total_held_qty across all inputs.
2. HIFO Tax-Lot Invariant: short-term losses prioritized over gains, highest cost basis first.
3. Settlement Date Rollover: verify behavior pre-09:30 ET vs post-09:30 ET on settlement date (2026-11-16).
4. Resilience Tier Fallbacks: Broker MCP error -> Order history FIFO -> Prior-session fallback.
5. Live Database Audit: exactly 33.0 sh Wave 1 vs 73.0 sh Wave 2 on database/control.db.
6. FINRA PDT Governor Invariants: 5-day rolling window, holiday skipping, multi-fill collapsing,
   Token #3 emergency stop reservation, Token #4 hard block, overnight exemption.
7. Empirical Challenger Defect Reproductions:
   - Defect 1 (CRITICAL): Cache staleness deficit assumption causes GFV violation on new same-day buys.
   - Defect 2 (CRITICAL): Direct tax_lots input compares against next_settle_str instead of session_date.
   - Defect 3 (MEDIUM): compute_maker_exit_peg snaps to option ticks (0.05) instead of equity ticks (0.01).
   - Defect 4 (MEDIUM): _reconstruct_lots_from_orders leaks control.db state when explicit orders passed.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datetime import datetime, date, timezone, timedelta
import json
import math
import random
import sqlite3
import unittest
from unittest.mock import MagicMock, patch
import zoneinfo

from trading_control.pdt_and_settlement import (
    SettlementLotClassifier,
    TaxLotInfo,
    PDTGovernor,
    PDTLimitViolationError,
    snap_option_price,
    get_prior_nyse_session,
)
from trading_control.calendar import is_nyse_holiday
from trading_control.types import OrderIntent

DB_PATH = ROOT / "database" / "control.db"


class TestSettlementLotClassifierStress(unittest.TestCase):
    """Adversarial stress tests for SettlementLotClassifier."""

    def setUp(self):
        self.classifier = SettlementLotClassifier(
            broker=None,
            config={"next_settlement_date": "2026-11-16", "account_number": "YOUR_RH_ACCOUNT_ID"},
            db_path=DB_PATH,
        )

    # --------------------------------------------------------------------------
    # 1. PROPERTY INVARIANT TESTS: wave1 + wave2 == total_qty
    # --------------------------------------------------------------------------

    def test_property_invariant_zero_and_negative_quantities(self):
        """Stress: Zero and negative quantities must produce 0.0, 0.0, []."""
        w1, w2, lots = self.classifier.partition_lots("AAPL", 0.0)
        self.assertEqual(w1, 0.0)
        self.assertEqual(w2, 0.0)
        self.assertEqual(lots, [])

        w1_neg, w2_neg, lots_neg = self.classifier.partition_lots("AAPL", -10.5)
        self.assertEqual(w1_neg, 0.0)
        self.assertEqual(w2_neg, 0.0)
        self.assertEqual(lots_neg, [])

    def test_property_invariant_fractional_shares(self):
        """Stress: Fractional shares conservation (e.g. 0.123456, 13.5)."""
        orders = [
            {"id": "o1", "symbol": "FRAC_TEST", "side": "buy", "quantity": 0.5, "price": 100.0, "state": "filled", "created_at": "2026-11-10T10:00:00Z"},
            {"id": "o2", "symbol": "FRAC_TEST", "side": "buy", "quantity": 0.623456, "price": 105.0, "state": "filled", "created_at": "2026-11-13T10:00:00Z"},
        ]
        total_held = 1.123456
        account = {"orders": orders, "limited_margin": True, "unsettled_reinvested": 500.0}
        session = {"session": "2026-11-13"}

        w1, w2, lots = self.classifier.partition_lots(
            "FRAC_TEST", total_held, account=account, session=session
        )
        self.assertAlmostEqual(w1 + w2, total_held, places=5)
        self.assertAlmostEqual(w1, 0.5, places=5)
        self.assertAlmostEqual(w2, 0.623456, places=5)

    def test_property_invariant_massive_position(self):
        """Stress: 10 million shares conservation without numerical overflow."""
        total_held = 10_000_000.0
        orders = [
            {"id": "o1", "symbol": "MEGA_TEST", "side": "buy", "quantity": 4_000_000.0, "price": 50.0, "state": "filled", "created_at": "2026-11-10T10:00:00Z"},
            {"id": "o2", "symbol": "MEGA_TEST", "side": "buy", "quantity": 6_000_000.0, "price": 52.0, "state": "filled", "created_at": "2026-11-13T10:00:00Z"},
        ]
        account = {"orders": orders, "limited_margin": True, "unsettled_reinvested": 10_000_000.0}
        session = {"session": "2026-11-13"}

        w1, w2, lots = self.classifier.partition_lots("MEGA_TEST", total_held, account=account, session=session)
        self.assertEqual(w1 + w2, total_held)
        self.assertEqual(w1, 4_000_000.0)
        self.assertEqual(w2, 6_000_000.0)

    def test_property_invariant_deficit_reconciliation(self):
        """
        Stress: Position quantity exceeds sum of orders (e.g. transfer-in or gift).
        Deficit must be synthesized and wave1 + wave2 == total must strictly hold.
        """
        orders = [
            {"id": "o1", "symbol": "DEFICIT_SYM", "side": "buy", "quantity": 40.0, "price": 100.0, "state": "filled", "created_at": "2026-11-13T10:00:00Z"},
        ]
        account = {
            "positions": {"DEFICIT_SYM": {"quantity": 100.0, "average_cost": 95.0}},
            "orders": orders,
            "limited_margin": True,
            "unsettled_reinvested": 1000.0,
        }
        session = {"session": "2026-11-13"}

        w1, w2, lots = self.classifier.partition_lots("DEFICIT_SYM", 100.0, account=account, session=session)
        self.assertEqual(w1 + w2, 100.0)

    def test_property_invariant_excess_reconciliation(self):
        """
        Stress: Sum of orders exceeds position quantity (e.g. partial manual liquidation).
        Excess must be trimmed without negative quantities, preserving wave1 + wave2 == held.
        """
        orders = [
            {"id": "o1", "symbol": "EXCESS_SYM", "side": "buy", "quantity": 50.0, "price": 100.0, "state": "filled", "created_at": "2026-11-10T10:00:00Z"},
            {"id": "o2", "symbol": "EXCESS_SYM", "side": "buy", "quantity": 50.0, "price": 105.0, "state": "filled", "created_at": "2026-11-13T10:00:00Z"},
        ]
        account = {"orders": orders, "limited_margin": True, "unsettled_reinvested": 1000.0}
        session = {"session": "2026-11-13"}

        w1, w2, lots = self.classifier.partition_lots("EXCESS_SYM", 70.0, account=account, session=session)
        self.assertEqual(w1 + w2, 70.0)
        self.assertGreaterEqual(w1, 0.0)
        self.assertGreaterEqual(w2, 0.0)

    def test_property_invariant_randomized_fuzzing(self):
        """Adversarial Fuzzing: 50 randomized position sizes verifying w1 + w2 == total."""
        rng = random.Random(42)
        for i in range(50):
            q_prior = round(rng.uniform(1.0, 500.0), 4)
            q_today = round(rng.uniform(1.0, 500.0), 4)
            total_held = round(q_prior + q_today, 4)
            sym = f"FUZZ_{i}"

            orders = [
                {"id": f"p_{i}", "symbol": sym, "side": "buy", "quantity": q_prior, "price": 50.0, "state": "filled", "created_at": "2026-11-10T10:00:00Z"},
                {"id": f"t_{i}", "symbol": sym, "side": "buy", "quantity": q_today, "price": 55.0, "state": "filled", "created_at": "2026-11-13T10:00:00Z"},
            ]
            account = {"orders": orders, "limited_margin": True, "unsettled_reinvested": 5000.0}
            session = {"session": "2026-11-13"}

            # Fresh classifier per fuzz to test cold partitioning
            clf = SettlementLotClassifier(db_path=None)
            w1, w2, lots = clf.partition_lots(sym, total_held, account=account, session=session)
            self.assertAlmostEqual(
                w1 + w2, total_held, places=4,
                msg=f"Fuzz iteration {i} failed: w1={w1}, w2={w2}, expected={total_held}"
            )
            self.assertAlmostEqual(w1, q_prior, places=4)
            self.assertAlmostEqual(w2, q_today, places=4)

    # --------------------------------------------------------------------------
    # 2. HIFO TAX-LOT INVARIANT TESTS
    # --------------------------------------------------------------------------

    def test_hifo_tax_lot_loss_priority_and_cost_ordering(self):
        """
        Adversarial Check: HIFO tax-loss harvesting invariant.
        Priority 1: Short-term loss lots (highest cost first)
        Priority 2: Long-term loss lots (highest cost first)
        Priority 3: Gain lots (highest cost first)
        """
        lots = [
            TaxLotInfo("lot_D", 10.0, 40.0, "2026-11-10", "short_term"),
            TaxLotInfo("lot_A", 10.0, 70.0, "2026-11-10", "short_term"),
            TaxLotInfo("lot_C", 10.0, 80.0, "2025-01-10", "long_term"),
            TaxLotInfo("lot_E", 10.0, 30.0, "2025-01-10", "long_term"),
            TaxLotInfo("lot_B", 10.0, 60.0, "2026-11-10", "short_term"),
        ]
        sorted_lots = self.classifier._sort_hifo(lots, current_bid=50.0, account={}, symbol="TEST")
        sorted_ids = [l.open_lot_id for l in sorted_lots]

        # Expected Order:
        # 1. lot_A (ST Loss, $70)
        # 2. lot_B (ST Loss, $60)
        # 3. lot_C (LT Loss, $80)
        # 4. lot_D (ST Gain, $40)
        # 5. lot_E (LT Gain, $30)
        self.assertEqual(sorted_ids, ["lot_A", "lot_B", "lot_C", "lot_D", "lot_E"])

    def test_hifo_tax_lot_all_gains_highest_cost_first(self):
        """Stress: When all lots are profitable, sort purely by highest cost basis first."""
        lots = [
            TaxLotInfo("lot_1", 10.0, 20.0, "2026-11-10", "short_term"),
            TaxLotInfo("lot_2", 10.0, 45.0, "2026-11-10", "short_term"),
            TaxLotInfo("lot_3", 10.0, 35.0, "2026-11-10", "short_term"),
        ]
        sorted_lots = self.classifier._sort_hifo(lots, current_bid=100.0, account={}, symbol="TEST")
        sorted_ids = [l.open_lot_id for l in sorted_lots]
        self.assertEqual(sorted_ids, ["lot_2", "lot_3", "lot_1"])

    def test_hifo_tax_lot_zero_or_negative_bid_fallback(self):
        """Stress: Missing, zero, or negative bid price gracefully falls back to highest cost basis."""
        lots = [
            TaxLotInfo("lot_low", 10.0, 10.0, "2026-11-10", "short_term"),
            TaxLotInfo("lot_high", 10.0, 90.0, "2026-11-10", "short_term"),
            TaxLotInfo("lot_mid", 10.0, 50.0, "2026-11-10", "short_term"),
        ]
        for bad_bid in [0.0, -5.0, None]:
            sorted_lots = self.classifier._sort_hifo(lots, current_bid=bad_bid, account={}, symbol="TEST")
            sorted_ids = [l.open_lot_id for l in sorted_lots]
            self.assertEqual(sorted_ids, ["lot_high", "lot_mid", "lot_low"])

    # --------------------------------------------------------------------------
    # 3. SETTLEMENT DATE ROLLOVER TESTS
    # --------------------------------------------------------------------------

    def test_settlement_rollover_pre_0930_et_shields_wave2(self):
        """Verify: On settlement date 2026-11-16 at 09:29:59 ET, Wave 2 remains shielded."""
        pre_cutoff_dt = datetime(2026, 11, 16, 14, 29, 59, tzinfo=timezone.utc)
        orders = [
            {"id": "o_roll1", "symbol": "ROLL_TEST", "side": "buy", "quantity": 14.0, "price": 40.0, "state": "filled", "created_at": "2026-11-13T10:00:00Z"}
        ]
        account = {
            "positions": {"ROLL_TEST": {"quantity": 14.0, "average_cost": 40.0}},
            "orders": orders,
            "limited_margin": True,
            "unsettled_reinvested": 2000.0,
            "next_settlement_date": "2026-11-16",
        }
        w1, w2, lots = self.classifier.partition_lots(
            "ROLL_TEST", 14.0, account=account, as_of_time=pre_cutoff_dt
        )
        self.assertEqual(w1, 0.0, "Wave 1 must be 0 prior to 09:30 ET cutoff")
        self.assertEqual(w2, 14.0, "Wave 2 must remain shielded prior to 09:30 ET cutoff")

    def test_settlement_rollover_at_0930_et_promotes_wave2_to_wave1(self):
        """Verify: Exactly at 2026-11-16 09:30:00 ET, Wave 2 promotes 100% to Wave 1."""
        cutoff_dt = datetime(2026, 11, 16, 14, 30, 0, tzinfo=timezone.utc)
        orders = [
            {"id": "o_roll2", "symbol": "ROLL_PROMOTE", "side": "buy", "quantity": 14.0, "price": 40.0, "state": "filled", "created_at": "2026-11-13T10:00:00Z"}
        ]
        account = {
            "positions": {"ROLL_PROMOTE": {"quantity": 14.0, "average_cost": 40.0}},
            "orders": orders,
            "limited_margin": True,
            "unsettled_reinvested": 2000.0,
            "next_settlement_date": "2026-11-16",
        }
        w1, w2, lots = self.classifier.partition_lots(
            "ROLL_PROMOTE", 14.0, account=account, as_of_time=cutoff_dt
        )
        self.assertEqual(w1, 14.0, "Wave 1 must promote to full position quantity at 09:30 ET")
        self.assertEqual(w2, 0.0, "Wave 2 must be 0 after settlement promotion")

    def test_settlement_rollover_weekend_shields_wave2(self):
        """Verify: Over the weekend (2026-11-14 Saturday, 2026-11-15 Sunday), Wave 2 is shielded."""
        saturday = datetime(2026, 11, 14, 12, 0, 0, tzinfo=timezone.utc)
        sunday = datetime(2026, 11, 15, 18, 0, 0, tzinfo=timezone.utc)

        orders = [
            {"id": "o_wknd", "symbol": "WKND_TEST", "side": "buy", "quantity": 41.0, "price": 7.60, "state": "filled", "created_at": "2026-11-13T10:00:00Z"}
        ]
        account = {
            "positions": {"WKND_TEST": {"quantity": 41.0, "average_cost": 7.60}},
            "orders": orders,
            "limited_margin": True,
            "unsettled_reinvested": 2000.0,
            "next_settlement_date": "2026-11-16",
        }
        for weekend_dt in (saturday, sunday):
            w1, w2, _ = self.classifier.partition_lots("WKND_TEST", 41.0, account=account, as_of_time=weekend_dt)
            self.assertEqual(w1, 0.0, f"Wave 1 must be 0 on {weekend_dt}")
            self.assertEqual(w2, 41.0, f"Wave 2 must be shielded on {weekend_dt}")

    # --------------------------------------------------------------------------
    # 4. RESILIENCE TIER FALLBACK TESTS
    # --------------------------------------------------------------------------

    def test_resilience_tier1_broker_success(self):
        """Tier 1: Broker MCP returns valid tax lots with pagination."""
        mock_broker = MagicMock()
        mock_broker.schemas = {"get_equity_tax_lots": {}}
        mock_broker.call.return_value = {
            "tax_lots": [
                {"open_lot_id": "b_lot_1", "quantity_available": 10.0, "cost_per_share": 150.0, "acquisition_date": "2026-11-10", "is_selectable": True},
                {"open_lot_id": "b_lot_2", "quantity_available": 5.0, "cost_per_share": 155.0, "acquisition_date": "2026-11-10", "is_selectable": True},
            ],
            "next": None
        }
        classifier = SettlementLotClassifier(broker=mock_broker, db_path=None)
        account = {"account_number": "YOUR_RH_ACCOUNT_ID", "limited_margin": True}
        lots = classifier._get_tax_lots_resilient("AAPL_MOCK", 15.0, account, "2026-11-13")
        self.assertEqual(len(lots), 2)
        self.assertEqual(lots[0].open_lot_id, "b_lot_1")
        self.assertEqual(lots[1].open_lot_id, "b_lot_2")

    def test_resilience_tier1_broker_exception_falls_back_to_tier2(self):
        """Tier 1 Exception: Broker throws 500 error, falls back to Tier 2 (FIFO order reconstruction)."""
        mock_broker = MagicMock()
        mock_broker.schemas = {"get_equity_tax_lots": {}}
        mock_broker.call.side_effect = RuntimeError("Robinhood 500 Internal Server Error")

        classifier = SettlementLotClassifier(broker=mock_broker, db_path=None)
        orders = [
            {"id": "o_fallback_uniq", "symbol": "ISOLATED_SYM", "side": "buy", "quantity": 10.0, "price": 140.0, "state": "filled", "created_at": "2026-11-10T10:00:00Z"}
        ]
        account = {"account_number": "YOUR_RH_ACCOUNT_ID", "orders": orders, "limited_margin": True}
        lots = classifier._get_tax_lots_resilient("ISOLATED_SYM", 10.0, account, "2026-11-13")
        self.assertEqual(len(lots), 1)
        self.assertEqual(lots[0].open_lot_id, "o_fallback_uniq")
        self.assertEqual(lots[0].cost_per_share, 140.0)

    def test_resilience_tier2_empty_orders_falls_back_to_tier3_prior_session(self):
        """Tier 3: Broker fails and order history is empty -> safe synthetic prior-session lot."""
        mock_broker = MagicMock()
        mock_broker.schemas = {"get_equity_tax_lots": {}}
        mock_broker.call.side_effect = ConnectionError("Broker unreachable")

        classifier = SettlementLotClassifier(broker=mock_broker, db_path=Path("non_existent_db.sqlite"))
        account = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "positions": {"XYZ_FALLBACK": {"quantity": 25.0, "average_cost": 33.50}},
            "orders": [],
        }
        lots = classifier._get_tax_lots_resilient("XYZ_FALLBACK", 25.0, account, "2026-11-13")
        self.assertEqual(len(lots), 1)
        self.assertEqual(lots[0].open_lot_id, "fallback_XYZ_FALLBACK")
        self.assertEqual(lots[0].cost_per_share, 33.50)
        self.assertEqual(lots[0].acquisition_date, "1970-01-01")

    def test_resilience_cache_ttl_prevents_hammering(self):
        """Resilience: Ensure tax lot queries are cached for cache_ttl seconds."""
        mock_broker = MagicMock()
        mock_broker.schemas = {"get_equity_tax_lots": {}}
        mock_broker.call.return_value = {
            "tax_lots": [{"open_lot_id": "cache_lot", "quantity_available": 1.0, "cost_per_share": 10.0, "is_selectable": True}],
            "next": None
        }
        classifier = SettlementLotClassifier(broker=mock_broker, cache_ttl_seconds=60.0)
        account = {"account_number": "YOUR_RH_ACCOUNT_ID"}

        lots1 = classifier._get_tax_lots_resilient("CACHED_SYM", 1.0, account, "2026-11-13")
        self.assertEqual(mock_broker.call.call_count, 1)

        lots2 = classifier._get_tax_lots_resilient("CACHED_SYM", 1.0, account, "2026-11-13")
        self.assertEqual(mock_broker.call.call_count, 1)
        self.assertEqual(lots1[0].open_lot_id, lots2[0].open_lot_id)

    # --------------------------------------------------------------------------
    # 5. LIVE DATABASE AUDIT TESTS (database/control.db)
    # --------------------------------------------------------------------------

    def test_live_database_control_db_13_positions_audit(self):
        """
        Live Empirical Audit against database/control.db:
        Verifies exact 33.0 shares Wave 1 vs 73.0 shares Wave 2 across all 13 positions.
        """
        self.assertTrue(DB_PATH.exists(), f"Control DB missing at {DB_PATH}")
        with sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True) as conn:
            row = conn.cursor().execute("SELECT value FROM state WHERE key='account'").fetchone()
            self.assertIsNotNone(row, "Account row missing in control.db state table")
            account = json.loads(row[0])

        positions = account.get("positions", {})
        classifier = SettlementLotClassifier(broker=None, db_path=DB_PATH)
        classifications = {sym: classifier.classify_holding(sym, account) for sym in positions}

        total_w1 = sum(r["wave1_settled_sellable_qty"] for r in classifications.values())
        total_w2 = sum(r["wave2_unsettled_funded_qty"] for r in classifications.values())
        total_held = sum(r["held_quantity"] for r in classifications.values())
        self.assertAlmostEqual(total_w1 + total_w2, total_held, places=4, msg="Wave 1 + Wave 2 must strictly equal total held shares")

        if len(positions) == 13 and str(account.get("next_settlement_date") or "")[:10] == "2026-11-16":
            # Pre-Monday 2026-11-16 unwind snapshot check
            self.assertAlmostEqual(total_w1, 33.0, places=4, msg="Wave 1 settled shares must be exactly 33.0")
            self.assertAlmostEqual(total_w2, 73.0, places=4, msg="Wave 2 unsettled shares must be exactly 73.0")
            self.assertAlmostEqual(total_held, 106.0, places=4, msg="Total held shares must be exactly 106.0")

            w1_expected = {"ADT": 13.0, "AMZN": 1.0, "BRZE": 9.0, "PERI": 3.0, "VZ": 5.0, "WFC": 2.0}
            w2_expected = {"NVO": 14.0, "RDW": 41.0, "DIS": 2.0, "KO": 3.0, "MEOH": 4.0, "RRC": 3.0, "WWW": 6.0}

            for sym, exp_q in w1_expected.items():
                self.assertAlmostEqual(classifications[sym]["wave1_settled_sellable_qty"], exp_q, places=4)
                self.assertAlmostEqual(classifications[sym]["wave2_unsettled_funded_qty"], 0.0, places=4)
                self.assertTrue(classifications[sym]["is_fully_settled"])

            for sym, exp_q in w2_expected.items():
                self.assertAlmostEqual(classifications[sym]["wave1_settled_sellable_qty"], 0.0, places=4)
                self.assertAlmostEqual(classifications[sym]["wave2_unsettled_funded_qty"], exp_q, places=4)
                self.assertTrue(classifications[sym]["is_fully_unsettled"])
        else:
            # Post-settlement / active unwind state: every remaining position must have non-negative w1, w2
            for sym, r in classifications.items():
                self.assertGreaterEqual(r["wave1_settled_sellable_qty"], 0.0)
                self.assertGreaterEqual(r["wave2_unsettled_funded_qty"], 0.0)
                self.assertAlmostEqual(r["wave1_settled_sellable_qty"] + r["wave2_unsettled_funded_qty"], r["held_quantity"], places=4)


class TestPDTGovernorStress(unittest.TestCase):
    """Adversarial stress tests for PDTGovernor."""

    def setUp(self):
        self.gov = PDTGovernor(
            db_path=DB_PATH,
            config={
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "pdt_discretionary_tokens": 2,
                "pdt_hard_limit_tokens": 3,
                "pdt_equity_threshold": 25000.0,
            }
        )

    def test_trailing_sessions_holiday_and_weekend_skipping(self):
        """Stress: Verify trailing 5 sessions skips Thanksgiving 2026-11-26 and weekends."""
        as_of = datetime(2026, 11, 27, 15, 0, 0, tzinfo=timezone.utc)
        sessions = self.gov.get_trailing_sessions(as_of=as_of, count=5)
        session_strs = [s.strftime("%Y-%m-%d") for s in sessions]
        self.assertEqual(session_strs, ["2026-11-27", "2026-11-25", "2026-11-24", "2026-11-23", "2026-11-20"])

    def test_multi_fill_order_collapses_to_single_day_trade(self):
        """
        FINRA Invariant: An order executed in multiple partial fills within the same session
        constitutes ONE day trade, not separate day trades per fill.
        """
        buy_order = {
            "id": "buy_multi",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "asset": "equity",
            "symbol": "SPY",
            "side": "buy",
            "state": "filled",
            "executions": [
                {"timestamp": "2026-11-13T10:00:00-05:00", "quantity": 10.0},
                {"timestamp": "2026-11-13T10:05:00-05:00", "quantity": 15.0},
                {"timestamp": "2026-11-13T10:10:00-05:00", "quantity": 25.0},
            ]
        }
        sell_order = {
            "id": "sell_multi",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "asset": "equity",
            "symbol": "SPY",
            "side": "sell",
            "state": "filled",
            "executions": [
                {"timestamp": "2026-11-13T14:00:00-05:00", "quantity": 20.0},
                {"timestamp": "2026-11-13T14:30:00-05:00", "quantity": 30.0},
            ]
        }
        as_of = datetime(2026, 11, 13, 16, 0, 0, tzinfo=timezone.utc)
        dts = self.gov.get_rolling_day_trades(orders=[buy_order, sell_order], as_of=as_of)
        self.assertEqual(dts, 1, f"Multi-fill executions must collapse to 1 day trade, got {dts}")

    def test_token_progression_gates(self):
        """
        Adversarial Token Progression:
        - 0 DTTs: Discretionary permitted
        - 1 DTTs: Discretionary permitted
        - 2 DTTs: Discretionary blocked; Emergency stop permitted
        - 3 DTTs: Both discretionary AND emergency stop hard-blocked
        """
        account = {"equity": 3400.0, "limited_margin": True}

        # 0 day trades
        p, msg = self.gov.check_exit_permission(None, opened_same_session=True, is_emergency_stop=False, account=account, rolling_day_trades=0)
        self.assertTrue(p)
        self.assertIn("2 tokens remaining", msg)

        # 1 day trade
        p, msg = self.gov.check_exit_permission(None, opened_same_session=True, is_emergency_stop=False, account=account, rolling_day_trades=1)
        self.assertTrue(p)
        self.assertIn("1 tokens remaining", msg)

        # 2 day trades - discretionary blocked
        p, msg = self.gov.check_exit_permission(None, opened_same_session=True, is_emergency_stop=False, account=account, rolling_day_trades=2)
        self.assertFalse(p)
        self.assertIn("reserved for emergency stops", msg)

        # 2 day trades - emergency stop permitted
        p, msg = self.gov.check_exit_permission(None, opened_same_session=True, is_emergency_stop=True, account=account, rolling_day_trades=2)
        self.assertTrue(p)
        self.assertIn("Emergency stop permitted using reserved Token #3", msg)

        # 3 day trades - emergency stop hard blocked to prevent 90-day PDT margin lock
        p, msg = self.gov.check_exit_permission(None, opened_same_session=True, is_emergency_stop=True, account=account, rolling_day_trades=3)
        self.assertFalse(p)
        self.assertIn("PDTLimitViolationError", msg)

    def test_overnight_hold_and_open_leg_exemptions(self):
        """Overnight positions and opening legs must consume 0 PDT tokens under FINRA Rule 4210."""
        account = {"equity": 3400.0, "limited_margin": True}

        # Overnight position
        p, msg = self.gov.check_exit_permission(None, opened_same_session=False, is_emergency_stop=False, account=account, rolling_day_trades=3)
        self.assertTrue(p)
        self.assertIn("Overnight position", msg)

        # Opening leg
        open_intent = OrderIntent(
            ref_id="open_leg",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="SPY",
            side="buy",
            quantity=1,
            limit_price=2.50,
            effect="open",
            strategy_id="l2_long_call"
        )
        p, msg = self.gov.check_exit_permission(open_intent, opened_same_session=True, is_emergency_stop=False, account=account, rolling_day_trades=3)
        self.assertTrue(p)
        self.assertIn("Opening leg consumes 0 PDT tokens", msg)

    def test_high_equity_account_exempt_from_pdt(self):
        """Accounts with equity >= $25,000 are legally exempt from the 3-day-trade restriction."""
        high_eq_account = {"equity": 50000.0, "limited_margin": True}
        p, msg = self.gov.check_exit_permission(None, opened_same_session=True, is_emergency_stop=False, account=high_eq_account, rolling_day_trades=5)
        self.assertTrue(p)
        self.assertIn("equity >= $25,000", msg)


class TestEmpiricalDefectReproductions(unittest.TestCase):
    """
    Empirical challenger tests validating the remediations of defects found in M1 implementation.
    """

    def test_defect_1_cache_staleness_causes_gfv_deficit_misclassification(self):
        """
        DEFECT 1 REMEDIATION:
        Validates that SettlementLotClassifier invalidates cache on quantity mismatch and
        safely assigns positive deficits to Wave 2 under limited margin / unsettled reinvested funds,
        preventing Good-Faith Violations (GFVs).
        """
        classifier = SettlementLotClassifier(cache_ttl_seconds=60.0, db_path=None)
        session = {"session": "2026-11-13"}

        # Step 1: User buys 10 shares of XYZ today
        orders_1 = [{"id": "b1", "symbol": "XYZ_STALE", "side": "buy", "quantity": 10.0, "price": 50.0, "state": "filled", "created_at": "2026-11-13T10:00:00Z"}]
        account_1 = {"orders": orders_1, "limited_margin": True, "unsettled_reinvested": 500.0}
        w1_1, w2_1, _ = classifier.partition_lots("XYZ_STALE", 10.0, account=account_1, session=session)
        self.assertEqual(w1_1, 0.0)
        self.assertEqual(w2_1, 10.0)

        # Step 2: 15 seconds later (within 60s cache TTL), user buys 10 more shares (total 20 shares)
        orders_2 = [
            {"id": "b1", "symbol": "XYZ_STALE", "side": "buy", "quantity": 10.0, "price": 50.0, "state": "filled", "created_at": "2026-11-13T10:00:00Z"},
            {"id": "b2", "symbol": "XYZ_STALE", "side": "buy", "quantity": 10.0, "price": 50.0, "state": "filled", "created_at": "2026-11-13T10:00:15Z"},
        ]
        account_2 = {"orders": orders_2, "limited_margin": True, "unsettled_reinvested": 1000.0}
        w1_2, w2_2, _ = classifier.partition_lots("XYZ_STALE", 20.0, account=account_2, session=session)

        # In a sound implementation, w1_2 MUST be 0.0 and w2_2 MUST be 20.0 (all 20 shares bought today with unsettled funds).
        self.assertEqual(w1_2, 0.0, "Remediated Defect 1: 0 unsettled shares misclassified as Wave 1 settled")
        self.assertEqual(w2_2, 20.0, "Remediated Defect 1: all 20 unsettled shares assigned to Wave 2")

    def test_defect_2_explicit_tax_lots_compares_against_next_settlement_date(self):
        """
        DEFECT 2 REMEDIATION:
        Validates that step 3 in partition_lots compares acquisition_date against session_date (2026-11-13)
        rather than next_settle_str (2026-11-16), correctly keeping same-day lots in Wave 2.
        """
        classifier = SettlementLotClassifier(config={"next_settlement_date": "2026-11-16"}, db_path=None)
        # Lot acquired on Friday 2026-11-13 with unsettled funds
        lots_today = [{"open_lot_id": "lot_fri", "quantity": 10.0, "cost_per_share": 50.0, "acquisition_date": "2026-11-13"}]
        account = {"limited_margin": True, "unsettled_reinvested": 500.0, "session_date": "2026-11-13"}

        w1, w2, _ = classifier.partition_lots("TAX_LOT_TEST", 10.0, tax_lots=lots_today, account=account)
        # Remediated code assigns w1=0.0 and w2=10.0
        self.assertEqual(w1, 0.0, "Remediated Defect 2: Same-day lot must not be classified as Wave 1 settled")
        self.assertEqual(w2, 10.0, "Remediated Defect 2: Same-day lot correctly classified as Wave 2 unsettled")

    def test_defect_3_maker_exit_peg_option_tick_snapback(self):
        """
        DEFECT 3 REMEDIATION:
        Validates that compute_maker_exit_peg defaults to equity penny tick rules ($0.01)
        and clamps within spread [round(bid + 0.01, 2), round(ask - 0.01, 2)].
        """
        classifier = SettlementLotClassifier()
        # Tight stock spread: Bid $10.00, Ask $10.04 (spread $0.04)
        # ask - 0.35 * 0.04 = 10.026
        # Remediated equity penny snap: $10.03 (inside the spread)
        p_peg = classifier.compute_maker_exit_peg(10.00, 10.04, stage=1)
        self.assertEqual(
            p_peg, 10.03,
            "Remediated Defect 3: Maker exit peg snapped to $10.03 (penny tick inside spread)!"
        )

    def test_defect_4_db_order_isolation_when_explicit_orders_provided(self):
        """
        DEFECT 4 REMEDIATION:
        Validates that _reconstruct_lots_from_orders does not query control.db when orders
        argument is explicitly passed (even as an empty list).
        """
        classifier = SettlementLotClassifier(db_path=DB_PATH)
        # ADT exists in control.db; passing orders=[] must isolate and return []
        lots = classifier._reconstruct_lots_from_orders("ADT", 13.0, {}, "2026-11-13", orders=[])
        self.assertEqual(lots, [], "Remediated Defect 4: explicit orders=[] must not query control.db")

    def test_defect_5_dst_aware_settlement_morning_cutoff(self):
        """
        DEFECT 5 REMEDIATION:
        Validates that the 09:30 morning cutoff uses America/New_York timezone and correctly
        handles Daylight Saving Time (EDT vs EST).
        """
        classifier = SettlementLotClassifier(config={"next_settlement_date": "2026-06-15"}, db_path=None)
        # 2026-06-15 is EDT (UTC-4); 09:30 EDT == 13:30:00 UTC
        t_pre = datetime.fromisoformat("2026-06-15T13:29:59+00:00")
        w1_pre, w2_pre, _ = classifier.partition_lots("NVO", 10.0, as_of_time=t_pre)
        self.assertEqual(w1_pre, 0.0, "Pre-cutoff (13:29:59 UTC) must shield Wave 2 during EDT")
        self.assertEqual(w2_pre, 10.0, "Pre-cutoff (13:29:59 UTC) must keep 10.0 sh in Wave 2 during EDT")

        t_post = datetime.fromisoformat("2026-06-15T13:30:00+00:00")
        w1_post, w2_post, _ = classifier.partition_lots("NVO", 10.0, as_of_time=t_post)
        self.assertEqual(w1_post, 10.0, "At cutoff (13:30:00 UTC) must promote Wave 2 to Wave 1 during EDT")
        self.assertEqual(w2_post, 0.0, "At cutoff (13:30:00 UTC) Wave 2 must be 0 during EDT")


if __name__ == "__main__":
    unittest.main()
