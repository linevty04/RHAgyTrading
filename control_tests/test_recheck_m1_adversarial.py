"""
control_tests/test_recheck_m1_adversarial.py

Independent Adversarial Challenge & Verification Suite for Milestone 1 Re-Check.
Written by Challenger 1 Re-Check to rigorously stress-test all 5 worker remediations
in trading_control/pdt_and_settlement.py.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datetime import datetime, date, timezone, timedelta
import json
import sqlite3
import unittest
from unittest.mock import MagicMock
import zoneinfo

from trading_control.pdt_and_settlement import (
    SettlementLotClassifier,
    TaxLotInfo,
    snap_option_price,
)

DB_PATH = ROOT / "database" / "control.db"


class TestRecheckMilestone1Adversarial(unittest.TestCase):
    """Rigorous empirical verification of all 5 remediations."""

    # =========================================================================
    # REMEDIATION 1: Cache Invalidation & Deficit Safety
    # =========================================================================

    def test_remediation_1_cache_invalidation_on_quantity_increase(self):
        """Stress: Position quantity increases intraday within TTL -> cache must bust."""
        clf = SettlementLotClassifier(cache_ttl_seconds=60.0, db_path=None)
        sess = {"session": "2026-11-13"}

        # Buy 1: 10 shares
        o1 = [{"id": "b1", "symbol": "TEST_INC", "side": "buy", "quantity": 10.0, "price": 100.0, "state": "filled", "created_at": "2026-11-13T10:00:00Z"}]
        a1 = {"orders": o1, "limited_margin": True, "unsettled_reinvested": 1000.0}
        w1_1, w2_1, _ = clf.partition_lots("TEST_INC", 10.0, account=a1, session=sess)
        self.assertEqual(w1_1, 0.0)
        self.assertEqual(w2_1, 10.0)

        # Buy 2: 15s later, 10 more shares (now 20)
        o2 = o1 + [{"id": "b2", "symbol": "TEST_INC", "side": "buy", "quantity": 10.0, "price": 102.0, "state": "filled", "created_at": "2026-11-13T10:00:15Z"}]
        a2 = {"orders": o2, "limited_margin": True, "unsettled_reinvested": 2020.0}
        w1_2, w2_2, _ = clf.partition_lots("TEST_INC", 20.0, account=a2, session=sess)
        self.assertEqual(w1_2, 0.0, "Quantity increase must not classify newly bought shares as Wave 1")
        self.assertEqual(w2_2, 20.0, "All 20 shares must be classified as Wave 2")

    def test_remediation_1_cache_invalidation_on_quantity_decrease(self):
        """Stress: Position quantity decreases intraday within TTL -> cache must bust."""
        clf = SettlementLotClassifier(cache_ttl_seconds=60.0, db_path=None)
        sess = {"session": "2026-11-13"}

        # Initial holding 20 shares
        o1 = [{"id": "b1", "symbol": "TEST_DEC", "side": "buy", "quantity": 20.0, "price": 100.0, "state": "filled", "created_at": "2026-11-13T10:00:00Z"}]
        a1 = {"orders": o1, "limited_margin": True, "unsettled_reinvested": 2000.0}
        w1_1, w2_1, _ = clf.partition_lots("TEST_DEC", 20.0, account=a1, session=sess)
        self.assertEqual(w1_1, 0.0)
        self.assertEqual(w2_1, 20.0)

        # 10s later, partial sale (now 12 shares)
        o2 = o1 + [{"id": "s1", "symbol": "TEST_DEC", "side": "sell", "quantity": 8.0, "price": 105.0, "state": "filled", "created_at": "2026-11-13T10:00:10Z"}]
        a2 = {"orders": o2, "limited_margin": True, "unsettled_reinvested": 2000.0}
        w1_2, w2_2, _ = clf.partition_lots("TEST_DEC", 12.0, account=a2, session=sess)
        self.assertEqual(w1_2, 0.0)
        self.assertEqual(w2_2, 12.0)

    def test_remediation_1_conservative_deficit_assigned_to_wave_2(self):
        """
        Stress: Unexplained positive deficit under limited_margin=True or unsettled_reinvested > 0
        must default to Wave 2 (unsettled), NEVER Wave 1 (settled).
        """
        clf = SettlementLotClassifier(db_path=None)
        sess = {"session": "2026-11-13"}

        # Orders only account for 10 shares, but held position is 15 shares
        orders = [{"id": "o1", "symbol": "DEFICIT_SAFE", "side": "buy", "quantity": 10.0, "price": 50.0, "state": "filled", "created_at": "2026-11-10T10:00:00Z"}]
        
        # Case A: limited_margin = True
        acct_lm = {"orders": orders, "limited_margin": True, "unsettled_reinvested": 0.0}
        w1, w2, _ = clf.partition_lots("DEFICIT_SAFE", 15.0, account=acct_lm, session=sess)
        self.assertEqual(w1, 10.0, "Known prior-session orders go to Wave 1")
        self.assertEqual(w2, 5.0, "Unexplained deficit must be assigned to Wave 2 under limited margin")

        # Case B: unsettled_reinvested > 0
        acct_unsettled = {"orders": orders, "limited_margin": False, "unsettled_reinvested": 500.0}
        w1_u, w2_u, _ = clf.partition_lots("DEFICIT_SAFE", 15.0, account=acct_unsettled, session=sess)
        self.assertEqual(w1_u, 10.0)
        self.assertEqual(w2_u, 5.0, "Unexplained deficit must be assigned to Wave 2 when unsettled funds reinvested")

        # Case C: pure cash / standard margin without unsettled funds -> safely assigned to Wave 1
        acct_std = {"orders": orders, "limited_margin": False, "unsettled_reinvested": 0.0}
        w1_s, w2_s, _ = clf.partition_lots("DEFICIT_SAFE", 15.0, account=acct_std, session=sess)
        self.assertEqual(w1_s, 15.0, "Cash account with zero unsettled reinvested assigns deficit to Wave 1")
        self.assertEqual(w2_s, 0.0)

    # =========================================================================
    # REMEDIATION 2: Step 3 Date Comparison (acq < session_date)
    # =========================================================================

    def test_remediation_2_explicit_tax_lots_same_day_vs_prior_day(self):
        """Stress: Explicit tax lots must compare against session_date, not next_settle_str."""
        clf = SettlementLotClassifier(config={"next_settlement_date": "2026-11-16"}, db_path=None)
        session = {"session": "2026-11-13"}
        account = {"limited_margin": True, "unsettled_reinvested": 1000.0, "session_date": "2026-11-13"}

        # Lot 1: Bought prior session (2026-11-12) -> Settled -> Wave 1
        # Lot 2: Bought today (2026-11-13) -> Unsettled -> Wave 2
        tax_lots = [
            {"open_lot_id": "lot_prior", "quantity": 7.0, "cost_per_share": 50.0, "acquisition_date": "2026-11-12"},
            {"open_lot_id": "lot_today", "quantity": 13.0, "cost_per_share": 52.0, "acquisition_date": "2026-11-13"},
        ]

        w1, w2, w1_payload = clf.partition_lots("MIXED_LOTS", 20.0, account=account, session=session, tax_lots=tax_lots)
        self.assertEqual(w1, 7.0, "Prior day lot must be Wave 1")
        self.assertEqual(w2, 13.0, "Same day lot must be Wave 2")
        self.assertEqual(len(w1_payload), 1)
        self.assertEqual(w1_payload[0]["open_lot_id"], "lot_prior")

    def test_remediation_2_explicit_tax_lots_all_today(self):
        """Stress: All tax lots acquired today -> Wave 1 must be exactly 0, Wave 2 must be full."""
        clf = SettlementLotClassifier(config={"next_settlement_date": "2026-11-16"}, db_path=None)
        session = {"session": "2026-11-13"}
        account = {"limited_margin": True, "unsettled_reinvested": 1000.0}

        tax_lots = [
            {"open_lot_id": "lot_t1", "quantity": 5.0, "cost_per_share": 100.0, "acquisition_date": "2026-11-13"},
            {"open_lot_id": "lot_t2", "quantity": 5.0, "cost_per_share": 101.0, "acquisition_date": "2026-11-13"},
        ]

        w1, w2, w1_payload = clf.partition_lots("ALL_TODAY", 10.0, account=account, session=session, tax_lots=tax_lots)
        self.assertEqual(w1, 0.0, "Wave 1 must be 0 for same-day tax lots")
        self.assertEqual(w2, 10.0, "Wave 2 must contain all 10 shares")
        self.assertEqual(w1_payload, [])

    def test_remediation_2_explicit_tax_lots_missing_or_empty_date(self):
        """Stress: Tax lot with missing/empty acquisition_date must NOT be treated as Wave 1."""
        clf = SettlementLotClassifier(config={"next_settlement_date": "2026-11-16"}, db_path=None)
        session = {"session": "2026-11-13"}
        account = {"limited_margin": True, "unsettled_reinvested": 1000.0}

        tax_lots = [
            {"open_lot_id": "lot_nodate", "quantity": 10.0, "cost_per_share": 100.0, "acquisition_date": None},
        ]
        w1, w2, _ = clf.partition_lots("NODATE_SYM", 10.0, account=account, session=session, tax_lots=tax_lots)
        self.assertEqual(w1, 0.0)
        self.assertEqual(w2, 10.0)

    # =========================================================================
    # REMEDIATION 3: Equity Penny-Tick Snapping & In-Spread Clamping
    # =========================================================================

    def test_remediation_3_spread_1_cent_boundary(self):
        """Stress: 1 cent spread ($10.00 / $10.01) -> cannot place inside spread, returns floor bid ($10.00)."""
        clf = SettlementLotClassifier()
        p = clf.compute_maker_exit_peg(10.00, 10.01, stage=1)
        self.assertEqual(p, 10.00)

    def test_remediation_3_spread_2_cents_boundary(self):
        """Stress: 2 cents spread ($10.00 / $10.02) -> cannot place inside spread safely, returns floor bid ($10.00)."""
        clf = SettlementLotClassifier()
        p = clf.compute_maker_exit_peg(10.00, 10.02, stage=1)
        self.assertEqual(p, 10.00)

    def test_remediation_3_spread_3_cents_inside_spread(self):
        """Stress: 3 cents spread ($10.00 / $10.03) -> must place strictly inside spread ($10.02)."""
        clf = SettlementLotClassifier()
        p = clf.compute_maker_exit_peg(10.00, 10.03, stage=1)
        self.assertEqual(p, 10.02)
        self.assertGreater(p, 10.00)
        self.assertLess(p, 10.03)

    def test_remediation_3_spread_4_cents_inside_spread(self):
        """Stress: 4 cents spread ($10.00 / $10.04) -> must place strictly inside spread ($10.03)."""
        clf = SettlementLotClassifier()
        p = clf.compute_maker_exit_peg(10.00, 10.04, stage=1)
        self.assertEqual(p, 10.03)
        self.assertGreater(p, 10.00)
        self.assertLess(p, 10.04)

    def test_remediation_3_spread_10_cents_normal_stock(self):
        """Stress: Normal stock spread ($50.00 / $50.10) -> must place at $50.07 (inside spread)."""
        clf = SettlementLotClassifier()
        # raw = 50.10 - 0.35 * 0.10 = 50.065 -> ceil snap = 50.07
        p = clf.compute_maker_exit_peg(50.00, 50.10, stage=1)
        self.assertEqual(p, 50.07)
        self.assertGreater(p, 50.00)
        self.assertLess(p, 50.10)

    def test_remediation_3_high_price_stock(self):
        """Stress: High price stock ($250.00 / $250.20) -> must place inside spread."""
        clf = SettlementLotClassifier()
        # raw = 250.20 - 0.35 * 0.20 = 250.13 -> ceil snap = 250.13
        p = clf.compute_maker_exit_peg(250.00, 250.20, stage=1)
        self.assertEqual(p, 250.13)
        self.assertGreater(p, 250.00)
        self.assertLess(p, 250.20)

    def test_remediation_3_stage_2_urgent_exit_snaps_to_bid(self):
        """Stress: Stage 2 exit must always snap to the bid price."""
        clf = SettlementLotClassifier()
        p = clf.compute_maker_exit_peg(50.00, 50.10, stage=2)
        self.assertEqual(p, 50.00)

    # =========================================================================
    # REMEDIATION 4: Order Reconstruction DB Isolation
    # =========================================================================

    def test_remediation_4_explicit_empty_orders_strictly_isolated(self):
        """Stress: Explicit orders=[] must NOT query control.db, even if symbol is present in DB."""
        clf = SettlementLotClassifier(db_path=DB_PATH)
        # NVO is present in control.db
        lots = clf._reconstruct_lots_from_orders("NVO", 14.0, {}, "2026-11-13", orders=[])
        self.assertEqual(lots, [], "Explicit orders=[] must return [] without reading control.db")

    def test_remediation_4_explicit_custom_orders_strictly_isolated(self):
        """Stress: Explicit orders=[synthetic] must reconstruct ONLY from supplied orders."""
        clf = SettlementLotClassifier(db_path=DB_PATH)
        synthetic_orders = [
            {"id": "synth_1", "symbol": "NVO", "side": "buy", "quantity": 5.0, "price": 110.0, "state": "filled", "created_at": "2026-11-10T10:00:00Z"},
            {"id": "synth_2", "symbol": "NVO", "side": "buy", "quantity": 5.0, "price": 112.0, "state": "filled", "created_at": "2026-11-13T10:00:00Z"},
        ]
        lots = clf._reconstruct_lots_from_orders("NVO", 10.0, {}, "2026-11-13", orders=synthetic_orders)
        self.assertEqual(len(lots), 2)
        self.assertEqual(lots[0].open_lot_id, "synth_1")
        self.assertEqual(lots[1].open_lot_id, "synth_2")

    def test_remediation_4_orders_none_queries_control_db(self):
        """Stress: orders=None must query control.db broker_orders if db exists."""
        clf = SettlementLotClassifier(db_path=DB_PATH)
        lots = clf._reconstruct_lots_from_orders("NVO", 14.0, {}, "2026-11-13", orders=None)
        # NVO has historical orders in control.db
        self.assertGreater(len(lots), 0, "orders=None should query control.db when present")

    # =========================================================================
    # REMEDIATION 5: DST-Aware Settlement Cutoff
    # =========================================================================

    def test_remediation_5_dst_summer_cutoff(self):
        """Stress: Daylight Saving Time (EDT, UTC-4) 09:30:00 EDT == 13:30:00 UTC."""
        clf = SettlementLotClassifier(config={"next_settlement_date": "2026-07-20"}, db_path=None)
        orders = [
            {"id": "o_dst_s", "symbol": "SUMMER_SYM", "side": "buy", "quantity": 10.0, "price": 50.0, "state": "filled", "created_at": "2026-07-17T10:00:00Z"}
        ]
        account = {"orders": orders, "limited_margin": True, "unsettled_reinvested": 500.0}
        session = {"session": "2026-07-17"}
        
        # 1 second before cutoff in summer (13:29:59 UTC)
        t_pre = datetime(2026, 7, 20, 13, 29, 59, tzinfo=timezone.utc)
        w1, w2, _ = clf.partition_lots("SUMMER_SYM", 10.0, account=account, session=session, as_of_time=t_pre)
        self.assertEqual(w1, 0.0, "1s before 09:30 EDT cutoff, Friday shares must be in Wave 2")
        self.assertEqual(w2, 10.0, "1s before 09:30 EDT cutoff, Friday shares must be 10.0 in Wave 2")

        # Exactly at cutoff in summer (13:30:00 UTC)
        t_cut = datetime(2026, 7, 20, 13, 30, 0, tzinfo=timezone.utc)
        w1_cut, w2_cut, _ = clf.partition_lots("SUMMER_SYM", 10.0, account=account, session=session, as_of_time=t_cut)
        self.assertEqual(w1_cut, 10.0, "At 09:30 EDT cutoff, Friday shares must promote 100% to Wave 1")
        self.assertEqual(w2_cut, 0.0, "At 09:30 EDT cutoff, Wave 2 must be 0")

    def test_remediation_5_standard_winter_cutoff(self):
        """Stress: Standard Time (EST, UTC-5) 09:30:00 EST == 14:30:00 UTC."""
        clf = SettlementLotClassifier(config={"next_settlement_date": "2026-12-21"}, db_path=None)
        orders = [
            {"id": "o_dst_w", "symbol": "WINTER_SYM", "side": "buy", "quantity": 10.0, "price": 50.0, "state": "filled", "created_at": "2026-12-18T10:00:00Z"}
        ]
        account = {"orders": orders, "limited_margin": True, "unsettled_reinvested": 500.0}
        session = {"session": "2026-12-18"}
        
        # 1 second before cutoff in winter (14:29:59 UTC)
        t_pre = datetime(2026, 12, 21, 14, 29, 59, tzinfo=timezone.utc)
        w1, w2, _ = clf.partition_lots("WINTER_SYM", 10.0, account=account, session=session, as_of_time=t_pre)
        self.assertEqual(w1, 0.0, "1s before 09:30 EST cutoff, Friday shares must be in Wave 2")
        self.assertEqual(w2, 10.0, "1s before 09:30 EST cutoff, Friday shares must be 10.0 in Wave 2")

        # Exactly at cutoff in winter (14:30:00 UTC)
        t_cut = datetime(2026, 12, 21, 14, 30, 0, tzinfo=timezone.utc)
        w1_cut, w2_cut, _ = clf.partition_lots("WINTER_SYM", 10.0, account=account, session=session, as_of_time=t_cut)
        self.assertEqual(w1_cut, 10.0, "At 09:30 EST cutoff, Friday shares must promote 100% to Wave 1")
        self.assertEqual(w2_cut, 0.0, "At 09:30 EST cutoff, Wave 2 must be 0")

    # =========================================================================
    # LIVE DATABASE AUDIT: database/control.db
    # =========================================================================

    def test_recheck_live_database_13_positions_audit(self):
        """
        Verify live database audit on database/control.db:
        - Pre-unwind (13 equity positions): partitions into 33.0 Wave 1 vs 73.0 Wave 2 shares.
        - Post-unwind options_centric_mode (0 equity positions): verifies $0.00 equity drift and
          reconstructs historical Nov-13 Wave-2 NVO shielding directly from control.db:broker_orders.
        """
        self.assertTrue(DB_PATH.exists(), f"DB path missing: {DB_PATH}")
        cfg_path = DB_PATH.parent.parent / "trading_control" / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig")) if cfg_path.exists() else {}
        is_opt_centric = bool(cfg.get("options_centric_mode")) or not bool(cfg.get("equity_entries_enabled", True))
        with sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True) as conn:
            row = conn.cursor().execute("SELECT value FROM state WHERE key='account'").fetchone()
            self.assertIsNotNone(row)
            account = json.loads(row[0])

        positions = account.get("positions", {})
        if is_opt_centric and len(positions) == 0:
            self.assertAlmostEqual(float(account.get("equity_value") or 0.0), 0.0, places=4)
            clf = SettlementLotClassifier(broker=None, db_path=DB_PATH)
            w1_nvo, w2_nvo, _ = clf.partition_lots(
                "NVO",
                14.0,
                account={"limited_margin": True, "unsettled_reinvested": 3588.25, "next_settlement_date": "2026-11-16"},
                session={"session": "2026-11-13"},
            )
            self.assertAlmostEqual(w1_nvo, 0.0, places=4)
            self.assertAlmostEqual(w2_nvo, 14.0, places=4)
            return

        self.assertEqual(len(positions), 13)

        clf = SettlementLotClassifier(broker=None, db_path=DB_PATH)
        classifications = {sym: clf.classify_holding(sym, account) for sym in positions}

        total_w1 = sum(r["wave1_settled_sellable_qty"] for r in classifications.values())
        total_w2 = sum(r["wave2_unsettled_funded_qty"] for r in classifications.values())
        total_held = sum(r["held_quantity"] for r in classifications.values())

        self.assertAlmostEqual(total_w1, 33.0, places=4, msg="Wave 1 must be exactly 33.0 shares")
        self.assertAlmostEqual(total_w2, 73.0, places=4, msg="Wave 2 must be exactly 73.0 shares")
        self.assertAlmostEqual(total_held, 106.0, places=4, msg="Total held must be exactly 106.0 shares")

        # Symbol breakdown audit
        w1_audit = {"ADT": 13.0, "AMZN": 1.0, "BRZE": 9.0, "PERI": 3.0, "VZ": 5.0, "WFC": 2.0}
        w2_audit = {"NVO": 14.0, "RDW": 41.0, "DIS": 2.0, "KO": 3.0, "MEOH": 4.0, "RRC": 3.0, "WWW": 6.0}

        for sym, exp_q in w1_audit.items():
            self.assertAlmostEqual(classifications[sym]["wave1_settled_sellable_qty"], exp_q, places=4)
            self.assertAlmostEqual(classifications[sym]["wave2_unsettled_funded_qty"], 0.0, places=4)
            self.assertTrue(classifications[sym]["is_fully_settled"])

        for sym, exp_q in w2_audit.items():
            self.assertAlmostEqual(classifications[sym]["wave1_settled_sellable_qty"], 0.0, places=4)
            self.assertAlmostEqual(classifications[sym]["wave2_unsettled_funded_qty"], exp_q, places=4)
            self.assertTrue(classifications[sym]["is_fully_unsettled"])


if __name__ == "__main__":
    unittest.main()
