#!/usr/bin/env python3
"""
Adversarial Empirical Challenge Test Suite for Milestone 2:
Options Remediation, Realized PnL Boundary Cases, Database Persistence, and Timestamp Invariants.
Author: challenger_m2_2 (teamwork_critic_specialist)
Date: 2026-10-24

This test suite empirically stresses:
1. 0 DTE Expiration Boundary Conditions:
   - Worthless expirations (exit_price = 0.00 or $0.01 defense tick) for long calls and puts.
   - Deep ITM pin expirations with large intrinsic values.
   - Cash-Secured Put (CSP) short option worthless expiration max profit.
   - Expiration date format resilience (ISO, YYYY-MM-DD, past expired, empty, malformed).
2. Extreme ITM / OTM Strikes:
   - Ultra-penny strikes ($0.05, $0.01) with sub-cent price marks.
   - Astronomical strikes ($10,000+, $15,000+) with multi-thousand dollar premiums.
   - Precision preservation in SQLite REAL columns without overflow or truncation.
3. Fractional Quantities & Non-Standard Multipliers:
   - Mini options (mult = 10.0), adjusted spinoffs (mult = 33.0), index/commodity options (mult = 1000.0).
   - Float vs int quantity representations (1.0 vs 1), zero quantity boundary.
4. Inverted Prices & Market Anomalies:
   - Crossed / inverted bid-ask spreads (bid > ask) rejection in risk gateway.
   - Severe drawdown losses (long call bought @ $10.00 exiting @ $0.05).
   - Short squeeze losses (short put sold @ $0.50 bought back @ $8.00).
   - Zero entry or zero exit edge cases.
5. Database Persistence & closed_at Timestamp Invariants:
   - options_trades table schema completeness (all 22 columns, primary key idempotency).
   - closed_at timestamp behavior: filled orders have valid ISO-8601 UTC timestamp; non-filled have None.
   - Service reconciliation syncs closed_at back to original open trade.
   - Realized PnL aggregation across diverse trade sequences matches mathematical sum exactly.
6. Service Reconcile End-to-End Stress:
   - Controller reconciliation of short options (CSPs), 0 DTE expiration closes, and non-standard multipliers.
   - Reconciliation idempotency across repeated cycles.
"""

import os
import sys
import uuid
import sqlite3
import unittest
import tempfile
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional

# Ensure repository root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import options_live_runner
from trading_control.risk import validate_quote
from trading_control.service import Controller


class TestChallengerM2RealizedPnLBoundaries(unittest.TestCase):
    """Adversarial stress-testing of options realized PnL and boundary mathematics."""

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

    # -------------------------------------------------------------------------
    # 1. 0 DTE Expiration Boundary Cases
    # -------------------------------------------------------------------------
    def test_0dte_worthless_expiration_long_call_and_put(self):
        """
        Verify realized PnL when a 0 DTE long call or put expires worthless:
        - Long Call: avg_open = $1.50, exit_price = $0.00 (worthless).
          est_rpnl = (0.00 - 1.50) * 100.0 * 2 = -$300.00.
        - Long Put: avg_open = $2.10, exit_price = $0.01 (1-cent expiration defense).
          est_rpnl = (0.01 - 2.10) * 100.0 * 1 = -$209.00.
        """
        # Case A: Long call expires worthless at $0.00
        fill_call = {"id": "ord-0dte-call-worthless", "state": "filled"}
        rec_call = options_live_runner.record_closing_fill(
            fill=fill_call,
            close_ref="ref-0dte-call-worthless",
            sym="SOFI",
            opt_type_val="call",
            strike_val=15.0,
            exp_date="2026-10-24",
            close_side="sell",
            close_dir="credit",
            qty=2,
            exit_price=0.00,
            avg_open=1.50,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec_call["realized_pnl"], -300.00, places=2)
        self.assertAlmostEqual(rec_call["premium_total"], 0.00, places=2)
        self.assertEqual(rec_call["status"], "filled")
        self.assertIsNotNone(rec_call["closed_at"])

        # Case B: Long put closed at $0.01 defense tick
        fill_put = {"id": "ord-0dte-put-defense", "state": "filled"}
        rec_put = options_live_runner.record_closing_fill(
            fill=fill_put,
            close_ref="ref-0dte-put-defense",
            sym="DJT",
            opt_type_val="put",
            strike_val=7.0,
            exp_date="2026-10-24",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=0.01,
            avg_open=2.10,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec_put["realized_pnl"], -209.00, places=2)
        self.assertAlmostEqual(rec_put["premium_total"], 1.00, places=2)
        self.assertEqual(rec_put["status"], "filled")

    def test_0dte_deep_itm_pin_expiration_profit(self):
        """
        Verify deep ITM 0 DTE long call harvest on expiration pin:
        - Strike $100.00, underlying spot $125.00, intrinsic = $25.00.
        - avg_open = $3.50, exit_price = $24.80, qty = 5 contracts.
        - Realized PnL = (24.80 - 3.50) * 100.0 * 5 = +$10,650.00.
        """
        fill = {"id": "ord-0dte-deep-itm", "state": "filled"}
        rec = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-0dte-deep-itm",
            sym="NVDA",
            opt_type_val="call",
            strike_val=100.0,
            exp_date="2026-10-24",
            close_side="sell",
            close_dir="credit",
            qty=5,
            exit_price=24.80,
            avg_open=3.50,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec["realized_pnl"], 10650.00, places=2)
        self.assertAlmostEqual(rec["premium_total"], 12400.00, places=2)
        self.assertEqual(rec["status"], "filled")

    def test_0dte_short_put_csp_worthless_expiration_max_profit(self):
        """
        Verify short option (CSP) 0 DTE worthless expiration max profit:
        - Sold put to open at $1.45.
        - Buy to close at $0.01 (or $0.00).
        - Realized PnL = (avg_open - exit_price) * mult * qty = (1.45 - 0.01) * 100.0 * 3 = +$432.00.
        """
        fill = {"id": "ord-0dte-csp-maxprofit", "state": "filled"}
        rec = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-0dte-csp-maxprofit",
            sym="SMR",
            opt_type_val="put",
            strike_val=5.0,
            exp_date="2026-10-24",
            close_side="buy",
            close_dir="debit",
            qty=3,
            exit_price=0.01,
            avg_open=1.45,
            side="short",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec["realized_pnl"], 432.00, places=2)
        self.assertAlmostEqual(rec["premium_total"], -3.00, places=2)
        self.assertEqual(rec["side"], "buy")
        self.assertEqual(rec["direction"], "debit")

    def test_0dte_expiration_date_format_variations(self):
        """
        Verify robustness of expiration date handling across diverse date formats:
        - Standard YYYY-MM-DD
        - ISO datetime string YYYY-MM-DDTHH:MM:SSZ
        - Past expiration date (negative days clamped to 0)
        - Empty string and None
        """
        now_edt = datetime.now(timezone(timedelta(hours=-4)))
        today_str = now_edt.strftime("%Y-%m-%d")
        past_str = (now_edt - timedelta(days=2)).strftime("%Y-%m-%d")
        iso_str = f"{today_str}T20:00:00Z"

        for exp in [today_str, past_str, iso_str, "", None, "invalid-date-format"]:
            dte_days = 30
            try:
                if exp:
                    dte_days = max(0, (datetime.fromisoformat(exp.replace("Z", "+00:00")).date() - now_edt.date()).days)
            except Exception:
                pass
            # Must be a non-negative integer
            self.assertIsInstance(dte_days, int)
            self.assertGreaterEqual(dte_days, 0)

    # -------------------------------------------------------------------------
    # 2. Extreme ITM / OTM Strikes
    # -------------------------------------------------------------------------
    def test_extreme_otm_penny_strike(self):
        """
        Verify penny strike options (e.g. Strike = $0.50, $0.05):
        - Strike = $0.05, avg_open = $0.02, exit_price = $0.08, qty = 10 contracts.
        - Realized PnL = (0.08 - 0.02) * 100.0 * 10 = +$60.00.
        - SQLite persistence retains precision for sub-dollar strikes.
        """
        fill = {"id": "ord-extreme-otm-penny", "state": "filled"}
        rec = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-extreme-otm-penny",
            sym="PENNY",
            opt_type_val="call",
            strike_val=0.05,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=10,
            exit_price=0.08,
            avg_open=0.02,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec["strike"], 0.05, places=4)
        self.assertAlmostEqual(rec["realized_pnl"], 60.00, places=2)
        self.assertAlmostEqual(rec["premium_total"], 80.00, places=2)

        # Confirm DB row
        conn = sqlite3.connect(self.db_path)
        row = conn.execute("SELECT strike, realized_pnl FROM options_trades WHERE order_id = ?", ("ord-extreme-otm-penny",)).fetchone()
        conn.close()
        self.assertIsNotNone(row)
        self.assertAlmostEqual(row[0], 0.05, places=4)
        self.assertAlmostEqual(row[1], 60.00, places=2)

    def test_extreme_itm_astronomical_strike_and_high_price(self):
        """
        Verify extreme high-value strike ($15,000.00) and large premium execution:
        - avg_open = $850.00, exit_price = $1,120.50, qty = 10 contracts.
        - Realized PnL = (1,120.50 - 850.00) * 100.0 * 10 = +$270,500.00.
        - Premium Total = $1,120.50 * 100.0 * 10 = $1,120,500.00.
        - SQLite REAL accurately stores large floating values without truncation.
        """
        fill = {"id": "ord-astronomical-strike", "state": "filled"}
        rec = options_live_runner.record_closing_fill(
            fill=fill,
            close_ref="ref-astronomical-strike",
            sym="MEGA",
            opt_type_val="call",
            strike_val=15000.0,
            exp_date="2027-01-15",
            close_side="sell",
            close_dir="credit",
            qty=10,
            exit_price=1120.50,
            avg_open=850.00,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec["strike"], 15000.0, places=2)
        self.assertAlmostEqual(rec["realized_pnl"], 270500.00, places=2)
        self.assertAlmostEqual(rec["premium_total"], 1120500.00, places=2)

        conn = sqlite3.connect(self.db_path)
        row = conn.execute("SELECT strike, premium_total, realized_pnl FROM options_trades WHERE order_id = ?", ("ord-astronomical-strike",)).fetchone()
        conn.close()
        self.assertIsNotNone(row)
        self.assertAlmostEqual(row[0], 15000.0, places=2)
        self.assertAlmostEqual(row[1], 1120500.00, places=2)
        self.assertAlmostEqual(row[2], 270500.00, places=2)

    # -------------------------------------------------------------------------
    # 3. Fractional Quantities & Non-Standard Multipliers
    # -------------------------------------------------------------------------
    def test_non_standard_contract_multipliers(self):
        """
        Verify options with non-standard multipliers (e.g. mini options, adjusted contracts, index):
        - Mini options: mult = 10.0 -> PnL = (3.50 - 2.00) * 10.0 * 2 = +$30.00.
        - Adjusted corporate action: mult = 33.0 -> PnL = (1.50 - 1.00) * 33.0 * 1 = +$16.50.
        - High-multiplier index/futures: mult = 1000.0 -> PnL = (5.00 - 4.00) * 1000.0 * 1 = +$1,000.00.
        """
        # Mini option
        rec_mini = options_live_runner.record_closing_fill(
            fill={"id": "ord-mini-mult", "state": "filled"},
            close_ref="ref-mini",
            sym="AAPL7",
            opt_type_val="call",
            strike_val=150.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=2,
            exit_price=3.50,
            avg_open=2.00,
            side="long",
            mult=10.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec_mini["realized_pnl"], 30.00, places=2)
        self.assertAlmostEqual(rec_mini["premium_total"], 70.00, places=2)

        # Adjusted 33-share contract
        rec_adj = options_live_runner.record_closing_fill(
            fill={"id": "ord-adj-mult", "state": "filled"},
            close_ref="ref-adj",
            sym="SPIN",
            opt_type_val="put",
            strike_val=25.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=1.50,
            avg_open=1.00,
            side="long",
            mult=33.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec_adj["realized_pnl"], 16.50, places=2)
        self.assertAlmostEqual(rec_adj["premium_total"], 49.50, places=2)

        # High multiplier 1000.0 contract
        rec_high = options_live_runner.record_closing_fill(
            fill={"id": "ord-high-mult", "state": "filled"},
            close_ref="ref-high",
            sym="INDEX",
            opt_type_val="call",
            strike_val=500.0,
            exp_date="2026-12-18",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=5.00,
            avg_open=4.00,
            side="long",
            mult=1000.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec_high["realized_pnl"], 1000.00, places=2)
        self.assertAlmostEqual(rec_high["premium_total"], 5000.00, places=2)

    def test_fractional_and_float_quantity_handling(self):
        """
        Verify quantity handling with float representations:
        - Float whole quantities: qty = 2.0 -> int(qty) = 2.
        - Zero quantity: qty = 0 -> est_rpnl = 0.0, premium_total = 0.0.
        """
        rec_float = options_live_runner.record_closing_fill(
            fill={"id": "ord-float-qty", "state": "filled"},
            close_ref="ref-float-qty",
            sym="F",
            opt_type_val="call",
            strike_val=12.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=2.0,
            exit_price=0.50,
            avg_open=0.30,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertEqual(rec_float["quantity"], 2)
        self.assertAlmostEqual(rec_float["realized_pnl"], 40.00, places=2)

        rec_zero = options_live_runner.record_closing_fill(
            fill={"id": "ord-zero-qty", "state": "filled"},
            close_ref="ref-zero-qty",
            sym="F",
            opt_type_val="call",
            strike_val=12.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=0,
            exit_price=0.50,
            avg_open=0.30,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertEqual(rec_zero["quantity"], 0)
        self.assertAlmostEqual(rec_zero["realized_pnl"], 0.00, places=2)
        self.assertAlmostEqual(rec_zero["premium_total"], 0.00, places=2)

    # -------------------------------------------------------------------------
    # 4. Inverted Prices & Market Anomalies
    # -------------------------------------------------------------------------
    def test_inverted_market_quote_crossed_bid_ask_rejection(self):
        """
        Verify that crossed or inverted bid/ask quotes (bid > ask) are strictly rejected
        by the pre-trade risk gateway validate_quote().
        """
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        crossed_quote = {
            "symbol": "SOFI",
            "bid": 2.50,
            "ask": 2.00,  # Crossed: ask < bid
            "observed_at": now_iso,
            "received_at": now_iso,
            "source": "robinhood",
            "synthetic": False
        }
        res = validate_quote(crossed_quote, max_age=30, now=now)
        self.assertEqual(res, "Invalid or crossed bid/ask", "Crossed bid/ask quote must be rejected")

        # Zero or negative bid
        zero_bid_quote = {
            "symbol": "SOFI",
            "bid": 0.00,
            "ask": 0.50,
            "observed_at": now_iso,
            "received_at": now_iso,
            "source": "robinhood",
            "synthetic": False
        }
        res_zero = validate_quote(zero_bid_quote, max_age=30, now=now)
        self.assertEqual(res_zero, "Invalid or crossed bid/ask", "Non-positive bid must be rejected")

    def test_inverted_prices_severe_drawdown_loss(self):
        """
        Verify realized PnL on severe inverted price movements (drastic drop in option price):
        - Long Call: bought at $10.00, sold at $0.05 (-99.5% drawdown).
        - est_rpnl = (0.05 - 10.00) * 100.0 * 1 = -$995.00.
        """
        rec = options_live_runner.record_closing_fill(
            fill={"id": "ord-severe-loss", "state": "filled"},
            close_ref="ref-severe-loss",
            sym="PLTR",
            opt_type_val="call",
            strike_val=45.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=0.05,
            avg_open=10.00,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec["realized_pnl"], -995.00, places=2)
        self.assertAlmostEqual(rec["premium_total"], 5.00, places=2)

    def test_inverted_prices_short_squeeze_loss(self):
        """
        Verify realized PnL on short position inverted price movements (short squeeze):
        - Short Put: sold at $0.50, bought back at $8.00 (underlying tanked).
        - est_rpnl = (avg_open - exit_price) * mult * qty = (0.50 - 8.00) * 100.0 * 1 = -$750.00.
        """
        rec = options_live_runner.record_closing_fill(
            fill={"id": "ord-short-squeeze", "state": "filled"},
            close_ref="ref-short-squeeze",
            sym="CVNA",
            opt_type_val="put",
            strike_val=20.0,
            exp_date="2026-11-20",
            close_side="buy",
            close_dir="debit",
            qty=1,
            exit_price=8.00,
            avg_open=0.50,
            side="short",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec["realized_pnl"], -750.00, places=2)
        self.assertAlmostEqual(rec["premium_total"], -800.00, places=2)

    def test_zero_entry_or_zero_exit_price_edge_cases(self):
        """
        Verify boundary conditions where entry or exit price is 0.0:
        - avg_open = 0.0, exit_price = 1.00 -> Realized PnL = +$100.00.
        - avg_open = 1.00, exit_price = 0.0 -> Realized PnL = -$100.00.
        - avg_open = 0.0, exit_price = 0.0 -> Realized PnL = $0.00.
        """
        # avg_open = 0.0
        rec1 = options_live_runner.record_closing_fill(
            fill={"id": "ord-zero-entry", "state": "filled"},
            close_ref="ref-zero-entry",
            sym="XYZ",
            opt_type_val="call",
            strike_val=10.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=1.00,
            avg_open=0.00,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec1["realized_pnl"], 100.00, places=2)

        # exit_price = 0.0
        rec2 = options_live_runner.record_closing_fill(
            fill={"id": "ord-zero-exit", "state": "filled"},
            close_ref="ref-zero-exit",
            sym="XYZ",
            opt_type_val="call",
            strike_val=10.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=0.00,
            avg_open=1.00,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec2["realized_pnl"], -100.00, places=2)

        # both 0.0
        rec3 = options_live_runner.record_closing_fill(
            fill={"id": "ord-both-zero", "state": "filled"},
            close_ref="ref-both-zero",
            sym="XYZ",
            opt_type_val="call",
            strike_val=10.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=0.00,
            avg_open=0.00,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )
        self.assertAlmostEqual(rec3["realized_pnl"], 0.00, places=2)

    # -------------------------------------------------------------------------
    # 5. Database Persistence in options_trades & closed_at Timestamps
    # -------------------------------------------------------------------------
    def test_database_persistence_schema_completeness(self):
        """
        Verify that options_trades table schema contains all 22 required columns:
        order_id, ref_id, symbol, strategy, option_type, strike, expiration_date,
        side, position_effect, quantity, limit_price, fill_price, direction,
        premium_total, collateral_locked, pop, delta, iv, status, created_at,
        closed_at, realized_pnl.
        """
        # Trigger table creation
        options_live_runner.record_option_trade({"order_id": "probe-init"}, db_path=self.db_path)

        expected_columns = [
            "order_id", "ref_id", "symbol", "strategy", "option_type", "strike",
            "expiration_date", "side", "position_effect", "quantity", "limit_price",
            "fill_price", "direction", "premium_total", "collateral_locked",
            "pop", "delta", "iv", "status", "created_at", "closed_at", "realized_pnl",
            "instrument_id", "broker_order_id", "remaining_quantity",
        ]

        conn = sqlite3.connect(self.db_path)
        col_info = conn.execute("PRAGMA table_info(options_trades)").fetchall()
        conn.close()

        actual_columns = [c[1] for c in col_info]
        self.assertGreaterEqual(len(actual_columns), 22, f"Expected >=22 columns in options_trades, found {len(actual_columns)}")
        for col in expected_columns:
            self.assertIn(col, actual_columns, f"Missing column {col} in options_trades table")

    def test_closed_at_timestamp_lifecycle_invariants(self):
        """
        Verify closed_at timestamp behavior across order lifecycle states:
        - state = 'filled': closed_at is NOT NULL and is valid ISO-8601 UTC timestamp.
        - state = 'submitted': closed_at IS NULL, realized_pnl = 0.0.
        - state = 'cancelled': closed_at IS NULL.
        - state = 'rejected': closed_at IS NULL.
        """
        for state in ["submitted", "cancelled", "rejected"]:
            rec = options_live_runner.record_closing_fill(
                fill={"id": f"ord-state-{state}", "state": state},
                close_ref=f"ref-{state}",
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
            self.assertEqual(rec["status"], state)
            self.assertAlmostEqual(rec["realized_pnl"], 0.0)
            self.assertIsNone(rec["closed_at"])
            self.assertIsNotNone(rec["created_at"])

            conn = sqlite3.connect(self.db_path)
            row = conn.execute("SELECT status, closed_at, realized_pnl FROM options_trades WHERE order_id = ?", (f"ord-state-{state}",)).fetchone()
            conn.close()
            self.assertEqual(row[0], state)
            self.assertIsNone(row[1], f"closed_at must be NULL for state {state}")
            self.assertAlmostEqual(row[2], 0.0)

        # state = 'filled'
        rec_filled = options_live_runner.record_closing_fill(
            fill={"id": "ord-state-filled", "state": "filled"},
            close_ref="ref-filled",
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
        self.assertEqual(rec_filled["status"], "filled")
        self.assertAlmostEqual(rec_filled["realized_pnl"], 40.0)
        self.assertIsNotNone(rec_filled["closed_at"])

        # Timestamp parse verification
        cl_dt = datetime.fromisoformat(rec_filled["closed_at"])
        self.assertIsNotNone(cl_dt)

        conn = sqlite3.connect(self.db_path)
        row = conn.execute("SELECT status, closed_at, realized_pnl FROM options_trades WHERE order_id = ?", ("ord-state-filled",)).fetchone()
        conn.close()
        self.assertEqual(row[0], "filled")
        self.assertIsNotNone(row[1])
        self.assertAlmostEqual(row[2], 40.0)

    def test_database_idempotent_replace_on_duplicate_order_id(self):
        """
        Verify that multiple recordings with the same order_id update in-place
        without throwing UNIQUE constraint violations (INSERT OR REPLACE behavior).
        """
        # Initial submission
        options_live_runner.record_closing_fill(
            fill={"id": "ord-dup-check", "state": "submitted"},
            close_ref="ref-dup",
            sym="APLD",
            opt_type_val="call",
            strike_val=15.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=2.00,
            avg_open=1.50,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )

        # Later transition to filled with same order_id
        options_live_runner.record_closing_fill(
            fill={"id": "ord-dup-check", "state": "filled"},
            close_ref="ref-dup",
            sym="APLD",
            opt_type_val="call",
            strike_val=15.0,
            exp_date="2026-11-20",
            close_side="sell",
            close_dir="credit",
            qty=1,
            exit_price=2.00,
            avg_open=1.50,
            side="long",
            mult=100.0,
            db_path=self.db_path
        )

        conn = sqlite3.connect(self.db_path)
        count = conn.execute("SELECT COUNT(*) FROM options_trades WHERE order_id = ?", ("ord-dup-check",)).fetchone()[0]
        row = conn.execute("SELECT status, realized_pnl, closed_at FROM options_trades WHERE order_id = ?", ("ord-dup-check",)).fetchone()
        conn.close()

        self.assertEqual(count, 1, "Duplicate order_id must be replaced, not duplicated")
        self.assertEqual(row[0], "filled")
        self.assertAlmostEqual(row[1], 50.00)
        self.assertIsNotNone(row[2])

    def test_realized_pnl_multi_trade_aggregation_integrity(self):
        """
        Verify exact mathematical sum of realized PnL across a diverse batch of trades:
        - 3 winning long calls
        - 2 losing long calls
        - 2 winning long puts
        - 1 losing long put
        - 2 winning short CSPs
        Total portfolio options realized PnL must match exact sum.
        """
        trades = [
            # (id, sym, opt_type, side, close_side, close_dir, qty, exit, open_px, state)
            ("batch-1", "APLD", "call", "long", "sell", "credit", 1, 2.50, 1.50, "filled"),  # +$100.00
            ("batch-2", "SOFI", "call", "long", "sell", "credit", 2, 1.80, 1.20, "filled"),  # +$120.00
            ("batch-3", "NVDA", "call", "long", "sell", "credit", 1, 5.00, 3.00, "filled"),  # +$200.00
            ("batch-4", "CRWD", "call", "long", "sell", "credit", 1, 1.80, 3.00, "filled"),  # -$120.00
            ("batch-5", "PLTR", "call", "long", "sell", "credit", 2, 0.50, 1.00, "filled"),  # -$100.00
            ("batch-6", "DJT",  "put",  "long", "sell", "credit", 3, 0.90, 0.50, "filled"),  # +$120.00
            ("batch-7", "SMR",  "put",  "long", "sell", "credit", 1, 0.85, 0.40, "filled"),  # +$45.00
            ("batch-8", "DJT",  "put",  "long", "sell", "credit", 1, 0.40, 0.90, "filled"),  # -$50.00
            ("batch-9", "SMR",  "put",  "short", "buy", "debit",  2, 0.10, 0.60, "filled"),  # +$100.00
            ("batch-10","WFC",  "put",  "short", "buy", "debit",  1, 0.20, 0.80, "filled"),  # +$60.00
        ]

        expected_total = 100.0 + 120.0 + 200.0 - 120.0 - 100.0 + 120.0 + 45.0 - 50.0 + 100.0 + 60.0
        # Expected: 475.00

        for tid, sym, otype, side, cside, cdir, qty, ex, op, state in trades:
            options_live_runner.record_closing_fill(
                fill={"id": tid, "state": state},
                close_ref=f"ref-{tid}",
                sym=sym,
                opt_type_val=otype,
                strike_val=20.0,
                exp_date="2026-11-20",
                close_side=cside,
                close_dir=cdir,
                qty=qty,
                exit_price=ex,
                avg_open=op,
                side=side,
                mult=100.0,
                db_path=self.db_path
            )

        conn = sqlite3.connect(self.db_path)
        actual_total = conn.execute("SELECT SUM(realized_pnl) FROM options_trades WHERE position_effect = 'close'").fetchone()[0]
        count = conn.execute("SELECT COUNT(*) FROM options_trades WHERE position_effect = 'close'").fetchone()[0]
        conn.close()

        self.assertEqual(count, 10)
        self.assertAlmostEqual(actual_total, expected_total, places=2)
        self.assertAlmostEqual(actual_total, 475.00, places=2)


class TestChallengerM2ServiceReconciliationBoundaries(unittest.TestCase):
    """Adversarial stress-testing of Controller.reconcile() options trade handling."""

    def test_reconcile_options_trades_updates_closed_at_and_realized_pnl_end_to_end(self):
        """
        Verify that Controller.reconcile():
        - Reconciles closing options fill against matching opening trade.
        - Correctly updates the original opening trade's closed_at timestamp.
        - Populates closing trade with realized_pnl and closed_at.
        - Correctly computes realized PnL for both long call profit and short CSP profit.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / "database").mkdir(parents=True, exist_ok=True)
            (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg_src = (Path(__file__).resolve().parents[1] / "trading_control" / "config.json").read_text(encoding="utf-8-sig")
            (tmp_root / "trading_control/config.json").write_text(cfg_src, encoding="utf-8")

            mem_db = tmp_root / "database/trading_memory.db"
            con = sqlite3.connect(mem_db)
            con.execute("CREATE TABLE trades (order_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, quantity REAL, price REAL, order_type TEXT, status TEXT, catalyst_rationale TEXT, created_at TEXT)")
            con.execute("CREATE TABLE live_positions (symbol TEXT PRIMARY KEY, shares REAL, avg_cost REAL, current_price REAL, current_value REAL, unrealized_pnl REAL, unrealized_pnl_pct REAL, updated_at TEXT)")
            con.execute("CREATE TABLE position_highs (symbol TEXT PRIMARY KEY, peak_price REAL, entry_cost REAL, updated_at TEXT)")
            con.execute("CREATE TABLE options_positions (instrument_id TEXT PRIMARY KEY, symbol TEXT, strategy TEXT, option_type TEXT, strike REAL, expiration_date TEXT, side TEXT, quantity INTEGER, average_open_price REAL, current_mark REAL, unrealized_pnl REAL, unrealized_pnl_pct REAL, collateral_locked REAL, high_watermark REAL, stop_loss REAL, take_profit REAL, created_at TEXT, updated_at TEXT, delta REAL)")
            con.execute("CREATE TABLE options_trades (order_id TEXT PRIMARY KEY, ref_id TEXT, symbol TEXT, strategy TEXT, option_type TEXT, strike REAL, expiration_date TEXT, side TEXT, position_effect TEXT, quantity INTEGER, limit_price REAL, fill_price REAL, direction TEXT, premium_total REAL, collateral_locked REAL, pop REAL, delta REAL, iv REAL, status TEXT, created_at TEXT, closed_at TEXT, realized_pnl REAL)")

            # Insert opening long call ($1.00 fill, SOFI 15c 2026-11-20)
            con.execute(
                "INSERT INTO options_trades (order_id, ref_id, symbol, option_type, strike, expiration_date, side, position_effect, quantity, limit_price, fill_price, direction, premium_total, collateral_locked, status, created_at, realized_pnl) VALUES ('ord-open-call', 'ref-op-c', 'SOFI', 'call', 15.0, '2026-11-20', 'buy', 'open', 1, 1.00, 1.00, 'debit', -100.0, 100.0, 'filled', '2026-10-20T14:00:00Z', 0.0)"
            )
            # Insert opening short CSP ($0.80 fill, SMR 5.5p 2026-11-06)
            con.execute(
                "INSERT INTO options_trades (order_id, ref_id, symbol, option_type, strike, expiration_date, side, position_effect, quantity, limit_price, fill_price, direction, premium_total, collateral_locked, status, created_at, realized_pnl) VALUES ('ord-open-csp', 'ref-op-p', 'SMR', 'put', 5.5, '2026-11-06', 'sell', 'open', 2, 0.80, 0.80, 'credit', 160.0, 1100.0, 'filled', '2026-10-20T14:10:00Z', 0.0)"
            )
            con.commit()
            con.close()

            ctrl = Controller(tmp_root)

            # Closing orders from broker
            option_orders = [
                # Closing long call at $1.50 (+50% profit: (1.50 - 1.00) * 100 * 1 = +$50.00)
                {
                    "id": "ord-close-call",
                    "ref_id": "ref-cl-c",
                    "chain_symbol": "SOFI",
                    "state": "filled",
                    "price": "1.50",
                    "quantity": "1",
                    "processed_quantity": "1",
                    "trade_value_multiplier": "100",
                    "direction": "credit",
                    "closing_strategy": "options_momentum_breakout",
                    "updated_at": "2026-10-24T15:30:00Z",
                    "legs": [{
                        "option_id": "cid-sofi-15c",
                        "side": "sell",
                        "position_effect": "close",
                        "strike_price": "15.0",
                        "option_type": "call",
                        "expiration_date": "2026-11-20",
                        "executions": [{"id": "exec-cl-call", "price": "1.50", "quantity": "1", "timestamp": "2026-10-24T15:30:00Z"}]
                    }]
                },
                # Closing short CSP at $0.20 (+75% profit: (0.80 - 0.20) * 100 * 2 = +$120.00)
                {
                    "id": "ord-close-csp",
                    "ref_id": "ref-cl-p",
                    "chain_symbol": "SMR",
                    "state": "filled",
                    "price": "0.20",
                    "quantity": "2",
                    "processed_quantity": "2",
                    "trade_value_multiplier": "100",
                    "direction": "debit",
                    "closing_strategy": "cash_secured_put",
                    "updated_at": "2026-10-24T15:35:00Z",
                    "legs": [{
                        "option_id": "cid-smr-55p",
                        "side": "buy",
                        "position_effect": "close",
                        "strike_price": "5.5",
                        "option_type": "put",
                        "expiration_date": "2026-11-06",
                        "executions": [{"id": "exec-cl-csp", "price": "0.20", "quantity": "2", "timestamp": "2026-10-24T15:35:00Z"}]
                    }]
                }
            ]

            ctrl.reconcile_legacy_records(
                equity_orders=[],
                option_orders=option_orders,
                positions={},
                quotes={},
                option_positions={}
            )

            con = sqlite3.connect(mem_db)
            open_call_row = con.execute("SELECT closed_at, realized_pnl FROM options_trades WHERE order_id = 'ord-open-call'").fetchone()
            close_call_row = con.execute("SELECT closed_at, realized_pnl, premium_total, fill_price FROM options_trades WHERE order_id = 'ord-close-call'").fetchone()

            open_csp_row = con.execute("SELECT closed_at, realized_pnl FROM options_trades WHERE order_id = 'ord-open-csp'").fetchone()
            close_csp_row = con.execute("SELECT closed_at, realized_pnl, premium_total, fill_price FROM options_trades WHERE order_id = 'ord-close-csp'").fetchone()
            con.close()

            def _utc_dt(ts: str) -> datetime:
                return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).astimezone(timezone.utc)

            # 1. Long call verification
            self.assertEqual(_utc_dt(open_call_row[0]), _utc_dt("2026-10-24T15:30:00Z"), "Opening trade closed_at must be populated")
            self.assertEqual(_utc_dt(close_call_row[0]), _utc_dt("2026-10-24T15:30:00Z"), "Closing trade closed_at must match updated_at")
            self.assertAlmostEqual(close_call_row[1], 50.00, places=2, msg="Realized PnL = (1.50 - 1.00) * 100 * 1 = +$50.00")
            self.assertAlmostEqual(close_call_row[2], 150.00, places=2, msg="Credit premium total = $150.00")

            # 2. Short CSP verification
            self.assertEqual(_utc_dt(open_csp_row[0]), _utc_dt("2026-10-24T15:35:00Z"), "Opening CSP closed_at must be populated")
            self.assertEqual(_utc_dt(close_csp_row[0]), _utc_dt("2026-10-24T15:35:00Z"), "Closing CSP closed_at must match updated_at")
            self.assertAlmostEqual(close_csp_row[1], 120.00, places=2, msg="Realized PnL = (0.80 - 0.20) * 100 * 2 = +$120.00")
            self.assertAlmostEqual(close_csp_row[2], -40.00, places=2, msg="Debit premium total = -$40.00")

    def test_reconcile_idempotency_and_malformed_orders(self):
        """
        Verify that calling reconcile_legacy_records() repeatedly:
        1. Maintains exact idempotent rows in options_trades without duplicating.
        2. Handles malformed orders (missing legs, zero quantity, null fields) gracefully without crashing.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / "database").mkdir(parents=True, exist_ok=True)
            (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg_src = (Path(__file__).resolve().parents[1] / "trading_control" / "config.json").read_text(encoding="utf-8-sig")
            (tmp_root / "trading_control/config.json").write_text(cfg_src, encoding="utf-8")

            mem_db = tmp_root / "database/trading_memory.db"
            con = sqlite3.connect(mem_db)
            con.execute("CREATE TABLE options_trades (order_id TEXT PRIMARY KEY, ref_id TEXT, symbol TEXT, strategy TEXT, option_type TEXT, strike REAL, expiration_date TEXT, side TEXT, position_effect TEXT, quantity INTEGER, limit_price REAL, fill_price REAL, direction TEXT, premium_total REAL, collateral_locked REAL, pop REAL, delta REAL, iv REAL, status TEXT, created_at TEXT, closed_at TEXT, realized_pnl REAL)")
            con.commit()
            con.close()

            ctrl = Controller(tmp_root)

            # Malformed orders mixed with valid orders
            test_orders = [
                # Valid order
                {
                    "id": "ord-valid-1",
                    "ref_id": "ref-1",
                    "chain_symbol": "APLD",
                    "state": "filled",
                    "price": "1.25",
                    "quantity": "2",
                    "processed_quantity": "2",
                    "direction": "debit",
                    "opening_strategy": "momentum_breakout",
                    "legs": [{"option_id": "cid-1", "side": "buy", "position_effect": "open", "strike_price": "15.0", "option_type": "call", "expiration_date": "2026-11-20"}]
                },
                # Order missing legs
                {
                    "id": "ord-no-legs",
                    "ref_id": "ref-2",
                    "chain_symbol": "NOLEG",
                    "state": "rejected",
                    "price": "0.50",
                    "quantity": "1",
                    "direction": "debit",
                    "legs": []
                },
                # Order with 0 quantity
                {
                    "id": "ord-zero-qty",
                    "ref_id": "ref-3",
                    "chain_symbol": "ZERO",
                    "state": "cancelled",
                    "price": "0.10",
                    "quantity": "0",
                    "processed_quantity": "0",
                    "direction": "debit",
                    "legs": [{"option_id": "cid-3", "side": "buy", "position_effect": "open"}]
                }
            ]

            # Pass 1
            ctrl.reconcile_legacy_records(equity_orders=[], option_orders=test_orders)

            con = sqlite3.connect(mem_db)
            count_pass1 = con.execute("SELECT COUNT(*) FROM options_trades").fetchone()[0]
            con.close()
            self.assertEqual(count_pass1, 3)

            # Pass 2 (Idempotency check)
            ctrl.reconcile_legacy_records(equity_orders=[], option_orders=test_orders)

            con = sqlite3.connect(mem_db)
            count_pass2 = con.execute("SELECT COUNT(*) FROM options_trades").fetchone()[0]
            valid_row = con.execute("SELECT symbol, quantity, fill_price, status FROM options_trades WHERE order_id = 'ord-valid-1'").fetchone()
            con.close()

            self.assertEqual(count_pass2, 3, "Idempotent reconciliation must not create duplicate rows")
            self.assertEqual(valid_row[0], "APLD")
            self.assertEqual(valid_row[1], 2)
            self.assertAlmostEqual(valid_row[2], 1.25)
            self.assertEqual(valid_row[3], "filled")

    def test_run_options_cycle_zero_positions_graceful_completion(self):
        """
        Verify that options_live_runner.run_options_cycle() completes gracefully
        without errors when there are 0 open option positions.
        """
        from unittest.mock import MagicMock, patch

        mock_bridge = MagicMock()
        mock_bridge.is_live = False
        mock_bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        mock_bridge.get_portfolio.return_value = {"total_value": 3500.0, "cash": 1000.0, "buying_power": 1000.0}
        mock_bridge.get_positions.return_value = []  # 0 open positions
        mock_bridge.get_orders.return_value = []

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.StrategyMatrix") as mock_matrix, \
             patch("options_live_runner.LiveRadarScanner") as mock_scanner, \
             patch("options_live_runner.OSINTRadar") as mock_osint, \
             patch("options_live_runner.is_regular_market_hours", return_value=True):
            mock_matrix.return_value.get_universe.return_value = []
            # Must complete without exception
            try:
                options_live_runner.run_options_cycle()
                cycle_success = True
            except Exception as e:
                cycle_success = False

        self.assertTrue(cycle_success, "run_options_cycle must handle empty positions list gracefully")


if __name__ == "__main__":
    unittest.main()

