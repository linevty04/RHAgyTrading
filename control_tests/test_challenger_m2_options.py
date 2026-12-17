"""
test_challenger_m2_options.py - Empirical Challenger Adversarial Test Suite for Milestone 2

Adversarial Stress Harness verifying:
1. Concurrent exit fill simulations across calls and puts (multithreaded SQLite & state consistency).
2. Elimination of NameError across diverse, malformed, and edge-case payloads.
3. Resting close-order deduplication rejecting duplicate exit attempts and managing stale order cancellation.
4. Deterministic ref_id generation and execution service duplicate rejection.
5. Mathematical precision of realized PnL across long/short calls/puts.
6. Empirical reproduction of latent schema & environment defect in options_live_runner.py.
"""

import os
import sys
import uuid
import sqlite3
import tempfile
import unittest
import logging
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from unittest.mock import MagicMock, patch

# Ensure repo root is on path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import options_live_runner
from trading_control.execution import ExecutionService
from trading_control.types import OrderIntent


class TestMilestone2ChallengerEmpirical(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.test_db_path = os.path.join(self.tmp_dir.name, "test_trading_memory.db")
        self.orig_db_path = options_live_runner.DB_PATH
        options_live_runner.DB_PATH = self.test_db_path

    def tearDown(self):
        options_live_runner.DB_PATH = self.orig_db_path
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    # =========================================================================
    # 1. RAPID CONCURRENT EXIT FILLS ON CALLS AND PUTS
    # =========================================================================
    def test_rapid_concurrent_exit_fills_calls_and_puts(self):
        """
        Stress Test: 50 concurrent threads simultaneously recording exit fills on calls and puts
        across varying strikes, directions, states, quantities, and profit/loss scenarios.
        Verifies:
        - Multithreaded SQLite persistence without database corruption or lock timeouts.
        - Exactly 50 records created.
        - Realized PnL is mathematically accurate for all 50 concurrent records.
        - Valid ISO-8601 timestamps on all records.
        """
        trades_to_simulate = []

        # Generate 25 call exit fills
        for i in range(25):
            is_profit = (i % 2 == 0)
            avg_open = 1.00 + (i * 0.10)
            exit_price = (avg_open + 0.50) if is_profit else max(0.05, avg_open - 0.40)
            qty = (i % 4) + 1
            is_filled = (i % 5 != 0)  # 80% filled, 20% submitted
            trades_to_simulate.append({
                "type": "call",
                "sym": f"CALL_{i}",
                "order_id": f"ord-call-concurrent-{i}",
                "ref_id": f"ref-call-concurrent-{i}",
                "strike": 10.0 + i,
                "exp_date": "2026-11-20",
                "side": "long",
                "close_side": "sell",
                "close_dir": "credit",
                "qty": qty,
                "exit_price": round(exit_price, 2),
                "avg_open": round(avg_open, 2),
                "state": "filled" if is_filled else "submitted",
                "delta": round(0.30 + (i * 0.01), 2),
                "iv": round(0.50 + (i * 0.02), 2),
            })

        # Generate 25 put exit fills
        for i in range(25):
            is_profit = (i % 2 == 1)
            is_short = (i % 3 == 0)  # Mix of long puts and short CSP buy-to-close
            avg_open = 1.50 + (i * 0.05)
            if is_short:
                exit_price = (avg_open - 0.60) if is_profit else (avg_open + 0.50)
                close_side = "buy"
                close_dir = "debit"
                side = "short"
            else:
                exit_price = (avg_open + 0.70) if is_profit else max(0.10, avg_open - 0.50)
                close_side = "sell"
                close_dir = "credit"
                side = "long"
            qty = (i % 3) + 1
            is_filled = (i % 6 != 0)
            trades_to_simulate.append({
                "type": "put",
                "sym": f"PUT_{i}",
                "order_id": f"ord-put-concurrent-{i}",
                "ref_id": f"ref-put-concurrent-{i}",
                "strike": 25.0 - (i * 0.5),
                "exp_date": "2026-12-18",
                "side": side,
                "close_side": close_side,
                "close_dir": close_dir,
                "qty": qty,
                "exit_price": round(exit_price, 2),
                "avg_open": round(avg_open, 2),
                "state": "filled" if is_filled else "submitted",
                "delta": round(-0.40 - (i * 0.01), 2),
                "iv": round(0.60 + (i * 0.01), 2),
            })

        def _worker(trade):
            fill = {"id": trade["order_id"], "state": trade["state"], "ref_id": trade["ref_id"]}
            return options_live_runner.record_closing_fill(
                fill=fill,
                close_ref=trade["ref_id"],
                sym=trade["sym"],
                opt_type_val=trade["type"],
                strike_val=trade["strike"],
                exp_date=trade["exp_date"],
                close_side=trade["close_side"],
                close_dir=trade["close_dir"],
                qty=trade["qty"],
                exit_price=trade["exit_price"],
                avg_open=trade["avg_open"],
                side=trade["side"],
                delta=trade["delta"],
                iv=trade["iv"],
                mult=100.0,
                db_path=self.test_db_path
            )

        results = []
        with ThreadPoolExecutor(max_workers=20) as executor:
            futures = [executor.submit(_worker, t) for t in trades_to_simulate]
            for fut in as_completed(futures):
                results.append(fut.result())

        self.assertEqual(len(results), 50, "All 50 concurrent exit fills must return a record dictionary")

        conn = sqlite3.connect(self.test_db_path)
        c = conn.cursor()
        rows = c.execute("SELECT order_id, symbol, option_type, status, fill_price, realized_pnl, created_at, closed_at FROM options_trades").fetchall()
        conn.close()

        self.assertEqual(len(rows), 50, "All 50 records must be persisted in SQLite")

        row_map = {r[0]: r for r in rows}
        for trade in trades_to_simulate:
            oid = trade["order_id"]
            self.assertIn(oid, row_map, f"Missing order {oid} in database")
            db_row = row_map[oid]
            _, sym, opt_type, status, fill_px, rpnl, created_at, closed_at = db_row

            self.assertEqual(sym, trade["sym"])
            self.assertEqual(opt_type, trade["type"])
            self.assertEqual(status, trade["state"])
            self.assertAlmostEqual(fill_px, trade["exit_price"], places=2)

            if trade["state"] == "filled":
                expected_rpnl = round(
                    ((trade["exit_price"] - trade["avg_open"]) if trade["side"] == "long" else (trade["avg_open"] - trade["exit_price"]))
                    * 100.0 * int(trade["qty"]), 2
                )
                self.assertAlmostEqual(rpnl, expected_rpnl, places=2)
                self.assertIsNotNone(closed_at)
                self.assertIsNotNone(datetime.fromisoformat(closed_at))
            else:
                self.assertEqual(rpnl, 0.0)
                self.assertIsNone(closed_at)

            self.assertIsNotNone(created_at)
            self.assertIsNotNone(datetime.fromisoformat(created_at))

    # =========================================================================
    # 2. ADVERSARIAL PAYLOAD FORMATS (NO NameError OR UNHANDLED RUNTIME CRASHES)
    # =========================================================================
    def test_payload_format_adversarial_resilience(self):
        """
        Adversarial Test: Pass extreme, incomplete, and malformed payload formats into record_closing_fill:
        - Empty dictionary {}
        - Missing state / state is None / state is non-standard string
        - Missing id / missing ref_id
        - Float quantities, string quantities, float string prices
        - Zero prices and drawdowns
        - None delta / None iv
        - opt_type_val variations (lowercase, uppercase, empty, None)
        Verifies:
        - Zero NameError is raised under any permutation.
        - Robust defaults apply gracefully.
        - Realized PnL is correctly calculated or defaults to 0.0 for non-filled states.
        """
        cases = [
            {
                "fill": {},
                "close_ref": "ref-fallback-1",
                "sym": "EMPTY_TEST",
                "opt_type": "call",
                "expected_state": "submitted",
                "expected_pnl": 0.0,
            },
            {
                "fill": {"id": "ord-none-state", "state": None},
                "close_ref": "ref-fallback-2",
                "sym": "NONE_STATE",
                "opt_type": "put",
                "expected_state": "submitted",
                "expected_pnl": 0.0,
            },
            {
                "fill": {"id": "ord-none-greeks", "state": "filled", "ref_id": "ref-none-greeks"},
                "close_ref": "ref-fallback-3",
                "sym": "GREEKS_NONE",
                "opt_type": "call",
                "delta": None,
                "iv": None,
                "expected_state": "filled",
                "expected_pnl": 50.0,
                "qty": 1,
                "exit_price": 1.50,
                "avg_open": 1.00,
            },
            {
                "fill": {"id": "ord-part-filled", "state": "partially_filled"},
                "close_ref": "ref-fallback-4",
                "sym": "PART_FILL",
                "opt_type": "put",
                "expected_state": "partially_filled",
                "expected_pnl": 0.0,
                "qty": 2,
                "exit_price": 2.00,
                "avg_open": 1.00,
            },
            {
                "fill": {"id": "ord-float-qty", "state": "filled"},
                "close_ref": "ref-fallback-5",
                "sym": "FLOAT_QTY",
                "opt_type": "call",
                "qty": 3.0,
                "exit_price": 2.50,
                "avg_open": 2.00,
                "expected_state": "filled",
                "expected_pnl": 150.0,
            },
            {
                "fill": {"id": "ord-heavy-loss", "state": "filled"},
                "close_ref": "ref-fallback-6",
                "sym": "LOSS_TEST",
                "opt_type": "call",
                "qty": 2,
                "exit_price": 0.20,
                "avg_open": 1.00,
                "expected_state": "filled",
                "expected_pnl": -160.0,
            },
            {
                "fill": {"id": "ord-short-profit", "state": "filled"},
                "close_ref": "ref-fallback-7",
                "sym": "SHORT_CSP",
                "opt_type": "put",
                "side": "short",
                "close_side": "buy",
                "close_dir": "debit",
                "qty": 1,
                "exit_price": 0.10,
                "avg_open": 0.85,
                "expected_state": "filled",
                "expected_pnl": 75.0,
            },
        ]

        for i, c in enumerate(cases):
            record = options_live_runner.record_closing_fill(
                fill=c["fill"],
                close_ref=c["close_ref"],
                sym=c["sym"],
                opt_type_val=c.get("opt_type", "call"),
                strike_val=c.get("strike", 10.0),
                exp_date=c.get("exp_date", "2026-11-20"),
                close_side=c.get("close_side", "sell"),
                close_dir=c.get("close_dir", "credit"),
                qty=c.get("qty", 1),
                exit_price=c.get("exit_price", 1.50),
                avg_open=c.get("avg_open", 1.00),
                side=c.get("side", "long"),
                delta=c.get("delta", 0.0),
                iv=c.get("iv", 0.0),
                mult=100.0,
                db_path=self.test_db_path
            )

            self.assertEqual(record["status"], c["expected_state"], f"Case {i} status mismatch")
            self.assertAlmostEqual(record["realized_pnl"], c["expected_pnl"], places=2, msg=f"Case {i} PnL mismatch")
            self.assertIsNotNone(record["created_at"])
            if c["expected_state"] == "filled":
                self.assertIsNotNone(record["closed_at"])
            else:
                self.assertIsNone(record["closed_at"])

    # =========================================================================
    # 3. RESTING CLOSE-ORDER DEDUPLICATION
    # =========================================================================
    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_resting_close_order_deduplication_rejects_duplicate(self, mock_hours):
        """
        Adversarial Test: Verify resting close-order deduplication rejects duplicate exit attempts.
        Scenario:
        - Position eligible for take-profit (+60% gain).
        - Resting order list contains an active close order with position_effect: 'close' for this contract.
        - Verify that run_options_cycle() detects resting close order and does NOT call place_order or review_order.
        """
        mock_bridge = MagicMock()
        mock_bridge.is_live = False
        mock_bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        mock_bridge.get_portfolio.return_value = {"total_value": 3000.0, "cash": 500.0, "buying_power": 500.0}

        target_pos_id = "pos-apld-target-123"
        open_pos = {
            "option_id": target_pos_id,
            "chain_symbol": "APLD",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 15.0,
            "expiration_date": "2026-11-20"
        }
        mock_bridge.get_positions.return_value = [open_pos]

        # Active resting order for pos-apld-target-123 with position_effect: 'close'
        active_close_order = {
            "id": "ord-resting-close-999",
            "state": "confirmed",
            "price": "1.60",
            "chain_symbol": "APLD",
            "type": "limit",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "legs": [
                {
                    "option_id": target_pos_id,
                    "side": "sell",
                    "position_effect": "close",
                    "ratio_quantity": 1
                }
            ]
        }
        mock_bridge.get_orders.return_value = [active_close_order]

        # Quote indicating take-profit target reached (+60%)
        q = MagicMock()
        q.mark = 1.60
        q.bid = 1.58
        q.ask = 1.62
        q.delta = 0.45
        q.iv = 0.60
        mock_bridge.get_quotes.return_value = [q]

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer") as mock_pricer, \
             patch("options_live_runner.StrategyMatrix") as mock_matrix, \
             patch("options_live_runner.LiveRadarScanner") as mock_scanner, \
             patch("options_live_runner.OSINTRadar") as mock_osint:
            mock_matrix.return_value.get_universe.return_value = []
            options_live_runner.run_options_cycle()

        # Crucial Verification: place_order and review_order MUST NOT be called because resting close order was active!
        mock_bridge.review_order.assert_not_called()
        mock_bridge.place_order.assert_not_called()

        # Check DB: Zero close trades recorded
        conn = sqlite3.connect(self.test_db_path)
        tbl_exists = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='options_trades'").fetchone()
        count = conn.execute("SELECT COUNT(*) FROM options_trades WHERE position_effect = 'close'").fetchone()[0] if tbl_exists else 0
        conn.close()
        self.assertEqual(count, 0, "No duplicate close order should be persisted to options_trades")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_resting_order_deduplication_allows_exit_when_resting_is_open_effect(self, mock_hours):
        """
        Adversarial Test: Verify resting order deduplication does NOT falsely suppress an exit
        when the resting order has position_effect: 'open' (e.g., an add-on open order, not a close).
        """
        mock_bridge = MagicMock()
        mock_bridge.is_live = False
        mock_bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        mock_bridge.get_portfolio.return_value = {"total_value": 3000.0, "cash": 500.0, "buying_power": 500.0}

        target_pos_id = "pos-djt-open-effect-456"
        open_pos = {
            "option_id": target_pos_id,
            "chain_symbol": "DJT",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "put",
            "strike_price": 7.0,
            "expiration_date": "2026-11-20"
        }
        mock_bridge.get_positions.return_value = [open_pos]

        # Resting order with position_effect: 'open' (NOT close)
        open_effect_order = {
            "id": "ord-resting-open-888",
            "state": "confirmed",
            "price": "0.90",
            "chain_symbol": "DJT",
            "type": "limit",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "legs": [
                {
                    "option_id": target_pos_id,
                    "side": "buy",
                    "position_effect": "open",
                    "ratio_quantity": 1
                }
            ]
        }
        mock_bridge.get_orders.return_value = [open_effect_order]

        # Quote hitting take-profit
        q = MagicMock()
        q.contract_id = target_pos_id
        q.quote_source = "live_broker"
        q.is_synthetic = False
        q.observed_at = datetime.now(timezone.utc).isoformat()
        q.mark = 1.55
        q.bid = 1.52
        q.ask = 1.58
        q.delta = -0.50
        q.iv = 0.75
        mock_bridge.get_quotes.return_value = [q]
        mock_bridge.review_order.return_value = {"order_checks": {}}
        mock_bridge.place_order.return_value = {"id": "ord-close-dispatched-888", "state": "filled"}

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer") as mock_pricer, \
             patch("options_live_runner.StrategyMatrix") as mock_matrix, \
             patch("options_live_runner.LiveRadarScanner") as mock_scanner, \
             patch("options_live_runner.OSINTRadar") as mock_osint:
            mock_matrix.return_value.get_universe.return_value = []
            options_live_runner.run_options_cycle()

        # Place order MUST have been called because the resting order was 'open', not 'close'
        self.assertEqual(mock_bridge.place_order.call_count, 1)

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_stale_resting_close_order_cancelled_and_reissued(self, mock_hours):
        """
        Adversarial Test: Verify that when a resting close order is STALE (> 20 minutes old),
        the runner cancels the stale resting order via bridge.cancel_order() and proceeds to issue
        a fresh exit order.
        """
        mock_bridge = MagicMock()
        mock_bridge.is_live = False
        mock_bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        mock_bridge.get_portfolio.return_value = {"total_value": 3000.0, "cash": 500.0, "buying_power": 500.0}

        target_pos_id = "pos-stale-test-789"
        open_pos = {
            "option_id": target_pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": "2026-11-20"
        }
        mock_bridge.get_positions.return_value = [open_pos]

        # 30-minute-old resting close order
        stale_time = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
        stale_order = {
            "id": "ord-stale-close-777",
            "state": "confirmed",
            "quantity": "1",
            "price": "1.70",
            "chain_symbol": "SOFI",
            "type": "limit",
            "created_at": stale_time,
            "legs": [
                {
                    "option_id": target_pos_id,
                    "side": "sell",
                    "position_effect": "close",
                    "ratio_quantity": 1
                }
            ]
        }
        mock_bridge.get_orders.return_value = [stale_order]

        q = MagicMock()
        q.contract_id = target_pos_id
        q.quote_source = "live_broker"
        q.is_synthetic = False
        q.observed_at = datetime.now(timezone.utc).isoformat()
        q.mark = 1.50
        q.bid = 1.48
        q.ask = 1.52
        q.delta = 0.40
        q.iv = 0.60
        mock_bridge.get_quotes.return_value = [q]
        mock_bridge.cancel_order.return_value = {"id": "ord-stale-close-777", "state": "cancelled"}
        mock_bridge.review_order.return_value = {"order_checks": {}}
        mock_bridge.place_order.return_value = {"id": "ord-fresh-close-777", "state": "filled"}

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer") as mock_pricer, \
             patch("options_live_runner.StrategyMatrix") as mock_matrix, \
             patch("options_live_runner.LiveRadarScanner") as mock_scanner, \
             patch("options_live_runner.OSINTRadar") as mock_osint:
            mock_matrix.return_value.get_universe.return_value = []
            options_live_runner.run_options_cycle(adopted_order_ids=["ord-stale-close-777"])

        # Verify stale order was cancelled
        mock_bridge.cancel_order.assert_called_once_with("ord-stale-close-777", "YOUR_RH_ACCOUNT_ID")
        # Verify fresh close order was placed
        self.assertEqual(mock_bridge.place_order.call_count, 1)

    # =========================================================================
    # 4. CONTROLLER EXECUTION SERVICE DEDUPLICATION
    # =========================================================================
    def test_execution_service_idempotent_duplicate_rejection(self):
        """
        Verify that trading_control.execution.ExecutionService blocks duplicate submissions
        with the same ref_id and returns {'duplicate': True}.
        """
        mock_ledger = MagicMock()
        mock_ledger.path = MagicMock()
        mock_ledger.path.with_suffix.return_value = os.path.join(self.tmp_dir.name, "test.lock")

        mock_ledger.intent.side_effect = [
            None,
            {"state": "confirmed", "broker_id": "broker-order-123"}
        ]

        mock_broker = MagicMock()
        mock_broker.call.side_effect = [
            {"order_checks": {}},
            {"order": {"id": "broker-order-123", "state": "confirmed"}}
        ]

        config = {
            "mode": "live",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "max_risk_dollars": 1000.0,
            "max_position_cost": 250.0,
            "max_orders_per_cycle": 5,
            "daily_loss_limit": 500.0,
            "quote_max_age_seconds": 60,
            "account_max_age_seconds": 60,
        }

        now_iso = datetime.now(timezone.utc).isoformat()
        valid_quote = {
            "symbol": "APLD",
            "instrument_id": "opt-1",
            "bid": 1.80,
            "ask": 1.85,
            "observed_at": now_iso,
            "received_at": now_iso,
            "source": "robinhood",
            "synthetic": False
        }

        mock_ledger.pending.return_value = []

        intent = OrderIntent(
            ref_id="ref-unique-12345",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="APLD",
            side="sell",
            quantity=1,
            limit_price=1.85,
            effect="close",
            strategy_id="protection",
            direction="credit",
            quote=valid_quote,
            legs=({"option_id": "opt-1", "side": "sell", "position_effect": "close", "ratio_quantity": 1},)
        )

        account = {
            "equity": 3500.0,
            "cash": 600.0,
            "buying_power": 600.0,
            "complete": True,
            "account_max_age_seconds": 60,
            "option_positions": {"opt-1": {"symbol": "APLD", "quantity": 1, "average_premium": 1.20, "side": "long"}},
            "quotes": {"APLD": valid_quote},
            "orders": [],
            "observed_at": now_iso,
        }

        exec_service = ExecutionService(config, mock_ledger, mock_broker)

        # Submission 1: fresh
        res1 = exec_service.submit(intent, account)
        self.assertEqual(res1.get("state"), "confirmed")
        self.assertEqual(res1.get("order_id"), "broker-order-123")
        self.assertFalse(res1.get("duplicate", False))

        # Submission 2: duplicate ref_id
        res2 = exec_service.submit(intent, account)
        self.assertTrue(res2.get("duplicate"))
        self.assertEqual(res2.get("state"), "confirmed")
        self.assertEqual(res2.get("order_id"), "broker-order-123")
        self.assertEqual(mock_broker.call.call_count, 2)

    # =========================================================================
    # 5. EMPIRICAL REPRODUCTION OF LATENT ISSUES FOR FINDINGS & RECOMMENDATIONS
    # =========================================================================
    def test_defect_sync_options_positions_delta_column_mismatch_on_fresh_db(self):
        """
        Validates fix for Defect 1:
        In options_live_runner.py, CREATE TABLE IF NOT EXISTS options_positions defines columns including 'delta'.
        On a fresh database, sync_options_positions_to_db() succeeds cleanly and inserts records with delta.
        """
        fresh_db = os.path.join(self.tmp_dir.name, "fresh_isolated.db")
        options_live_runner.DB_PATH = fresh_db

        sample_record = [{
            "instrument_id": "pos-fresh-test",
            "symbol": "APLD",
            "strategy": "level2_option",
            "option_type": "call",
            "strike": 15.0,
            "expiration_date": "2026-11-20",
            "side": "long",
            "quantity": 1,
            "average_open_price": 1.00,
            "current_mark": 1.20,
            "unrealized_pnl": 20.0,
            "unrealized_pnl_pct": 20.0,
            "collateral_locked": 100.0,
            "high_watermark": 1.20,
            "stop_loss": 0.70,
            "take_profit": 1.38,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "delta": 0.45
        }]

        options_live_runner.sync_options_positions_to_db(sample_record)

        # Confirm 1 row was inserted successfully with delta on fresh DB
        conn = sqlite3.connect(fresh_db)
        row = conn.execute("SELECT instrument_id, delta FROM options_positions").fetchone()
        conn.close()
        self.assertIsNotNone(row, "Position must be successfully recorded on fresh databases")
        self.assertEqual(row[0], "pos-fresh-test")
        self.assertAlmostEqual(row[1], 0.45, places=2)

    def test_defect_gpu_options_pricer_unconditional_call_when_none(self):
        """
        Verifies both:
        1. Non-authoritative (is_live=False) snapshots safely skip screening before touching GPUOptionsPricer.
        2. With an authoritative live snapshot when GPUOptionsPricer is None (e.g., outside torch venv),
           run_options_cycle() logs an error cleanly rather than crashing uncaught.
        """
        mock_bridge_non_auth = MagicMock()
        mock_bridge_non_auth.is_live = False
        mock_bridge_non_auth.account_number = "YOUR_RH_ACCOUNT_ID"
        mock_bridge_non_auth.get_portfolio.return_value = {"total_value": 3000.0, "cash": 500.0, "buying_power": 500.0}
        mock_bridge_non_auth.get_positions.return_value = []
        mock_bridge_non_auth.get_orders.return_value = []

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge_non_auth), \
             patch("options_live_runner.is_regular_market_hours", return_value=True), \
             patch("options_live_runner.GPUOptionsPricer", None):
            with self.assertLogs("options_live_runner", level="WARNING") as warn_capture:
                options_live_runner.run_options_cycle()
            self.assertTrue(any("not authoritative" in msg for msg in warn_capture.output))

        mock_bridge_live = MagicMock()
        mock_bridge_live.is_live = True
        mock_bridge_live.account_number = "YOUR_RH_ACCOUNT_ID"
        mock_bridge_live.get_portfolio.return_value = {"total_value": 3000.0, "cash": 500.0, "buying_power": 500.0}
        mock_bridge_live.get_positions.return_value = []
        mock_bridge_live.get_positions_snapshot.return_value = {
            "positions": [],
            "authoritative": True,
            "complete": True,
            "source": "live_broker",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "generation": 1,
        }
        mock_bridge_live.get_orders.return_value = []

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge_live), \
             patch("options_live_runner.is_regular_market_hours", return_value=True), \
             patch("options_live_runner.GPUOptionsPricer", None):
            with self.assertLogs("options_live_runner", level="ERROR") as log_capture:
                options_live_runner.run_options_cycle()

            self.assertTrue(any("'NoneType' object is not callable" in msg for msg in log_capture.output),
                            "Calling GPUOptionsPricer when None raises unhandled TypeError")


if __name__ == "__main__":
    unittest.main()
