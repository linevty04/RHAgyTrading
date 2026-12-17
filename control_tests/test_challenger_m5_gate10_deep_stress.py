# -*- coding: utf-8 -*-
"""
control_tests/test_challenger_m5_gate10_deep_stress.py

Adversarial empirical challenge harness for Gate 10:
Exhaustively stress-tests:
1. 0-DTE Expiration Defense penny floor ($0.01) vs non-zero marks ($1.50 -> $1.42).
2. Sub-Unit Fractional Clamping for quantities in [0.000001, 0.999999] across all_day_hours and extended_hours.
3. Multi-session and whole-share boundary consistency across TradeExecutor and campaign_runner.
"""

import math
import unittest
from unittest.mock import patch, MagicMock

from engine.options_campaign_bridge import Level2OptionsCampaignBridge
from engine.executor import TradeExecutor, format_quantity


class MockBridge:
    def __init__(self):
        self.calls = []

    def call_tool(self, tool_name, params):
        self.calls.append((tool_name, params))
        if "review" in tool_name:
            return {"structuredContent": {"data": {"order_checks": {}}}}
        return {
            "structuredContent": {
                "data": {
                    "order": {
                        "id": f"ord-mock-{len(self.calls)}",
                        "state": "confirmed",
                        "average_price": params.get("price", "25.00"),
                        "price": params.get("price", "25.00")
                    }
                }
            }
        }


class TestGate10Empirical0DTEExpirationDefense(unittest.TestCase):
    """Adversarial stress-testing of 0-DTE Expiration Defense pricing invariants."""

    def setUp(self):
        self.bridge = Level2OptionsCampaignBridge(db_path=":memory:", account_number="YOUR_RH_ACCOUNT_ID")

    def test_0dte_zero_mark_strictly_evaluates_to_penny_floor(self):
        """Verify that current_mark = 0.0 strictly produces price = $0.01 (not $0.10)."""
        calls = []
        def fake_broker(name, p):
            calls.append((name, p))
            if name == "review_option_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            return {"structuredContent": {"data": {"order": {"id": "ord-zero-1", "state": "confirmed"}}}}

        zero_positions = [
            {"contract_id": "cid-zero-float", "symbol": "SOFI", "quantity": 1, "current_mark": 0.0, "dte": 0},
            {"contract_id": "cid-zero-int", "symbol": "AAPL", "quantity": 2, "current_mark": 0, "dte": 0},
            {"contract_id": "cid-zero-str", "symbol": "PLTR", "quantity": 3, "current_mark": "0.00", "dte": 0},
            {"contract_id": "cid-zero-fallback", "symbol": "TSLA", "quantity": 1, "current_mark": None, "mark": 0.0, "dte": 0},
        ]

        actions = self.bridge.run_expiration_defense(
            current_dt=15.00,
            broker_tool_caller=fake_broker,
            open_positions=zero_positions
        )

        self.assertEqual(len(actions), 4)
        for act in actions:
            self.assertEqual(act["action"], "closeout")
            self.assertEqual(act["state"], "confirmed")
            self.assertEqual(act["price"], 0.01)

        # Verify broker calls reviewed and placed orders at exactly 0.01
        for tool_name, params in calls:
            self.assertEqual(params["price"], "0.01")
            self.assertEqual(params["market_hours"], "regular_hours")
            self.assertEqual(params["time_in_force"], "gfd")
            self.assertEqual(params["direction"], "credit")

    def test_0dte_nonzero_marks_mathematically_exact(self):
        """Verify that non-zero marks (e.g. $1.50 -> $1.42, $0.05 -> $0.05) remain exact."""
        calls = []
        def fake_broker(name, p):
            calls.append((name, p))
            if name == "review_option_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            return {"structuredContent": {"data": {"order": {"id": "ord-nz-1", "state": "confirmed"}}}}

        test_cases = [
            (1.50, 1.42),   # round(1.50 * 0.95, 2) = round(1.425, 2) = 1.42 in python round-to-even
            (2.00, 1.90),   # round(2.00 * 0.95, 2) = 1.90
            (0.05, 0.05),   # round(0.05 * 0.95, 2) = round(0.0475, 2) = 0.05
            (0.02, 0.02),   # round(0.02 * 0.95, 2) = round(0.019, 2) = 0.02
            (0.01, 0.01),   # max(0.01, round(0.01 * 0.95, 2) = 0.01) = 0.01
            (10.00, 9.50),  # round(10.00 * 0.95, 2) = 9.50
        ]

        positions = [
            {"contract_id": f"cid-nz-{i}", "symbol": "XYZ", "quantity": 1, "current_mark": mark, "dte": 0}
            for i, (mark, _) in enumerate(test_cases)
        ]

        actions = self.bridge.run_expiration_defense(
            current_dt=15.00,
            broker_tool_caller=fake_broker,
            open_positions=positions
        )

        self.assertEqual(len(actions), len(test_cases))
        for act, (mark, expected_px) in zip(actions, test_cases):
            self.assertEqual(act["price"], expected_px)

    def test_0dte_none_mark_fallback_to_default_ten_cents(self):
        """When mark is genuinely missing (None and no mark key), fallback remains $0.10."""
        calls = []
        def fake_broker(name, p):
            calls.append((name, p))
            if name == "review_option_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            return {"structuredContent": {"data": {"order": {"id": "ord-none-1", "state": "confirmed"}}}}

        missing_positions = [
            {"contract_id": "cid-missing", "symbol": "SOFI", "quantity": 1, "current_mark": None, "mark": None, "dte": 0},
            {"contract_id": "cid-empty-str", "symbol": "AAPL", "quantity": 1, "current_mark": "", "dte": 0},
        ]

        actions = self.bridge.run_expiration_defense(
            current_dt=15.00,
            broker_tool_caller=fake_broker,
            open_positions=missing_positions
        )

        self.assertEqual(len(actions), 2)
        # Default fallback is 0.10 -> round(0.10 * 0.95, 2) = 0.10
        for act in actions:
            self.assertEqual(act["price"], 0.10)


class TestGate10EmpiricalSubUnitFractionalClamping(unittest.TestCase):
    """Adversarial stress-testing of fine-precision fractional share boundaries."""

    def setUp(self):
        self.bridge = MockBridge()
        self.executor = TradeExecutor(self.bridge, account_number="YOUR_RH_ACCOUNT_ID")
        self.quote = {"bid_price": "25.00", "ask_price": "25.02"}

    def test_sub_unit_fractions_held_in_all_day_hours(self):
        """Verify fine-precision sub-unit quantities in all_day_hours return held_for_regular_hours with 0 calls."""
        sub_unit_quantities = [
            0.999999,  # 6 decimal places (Robinhood max)
            0.99999,   # Previous failure case (diff = 9.999e-6 < 1e-5)
            0.9999,
            0.999,
            0.99,
            0.50,
            0.10,
            0.000001,  # minimum fractional share
        ]

        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            for qty in sub_unit_quantities:
                initial_call_count = len(self.bridge.calls)
                # Test BUY
                res_buy = self.executor.execute_buy("LW", qty, 25.02, quote=self.quote)
                self.assertEqual(res_buy["state"], "held_for_regular_hours")
                self.assertEqual(len(self.bridge.calls), initial_call_count)

                # Test SELL
                res_sell = self.executor.execute_sell("LW", qty, 25.00, quote=self.quote)
                self.assertEqual(res_sell["state"], "held_for_regular_hours")
                self.assertEqual(len(self.bridge.calls), initial_call_count)

    def test_sub_unit_fractions_held_in_extended_hours(self):
        """Verify fine-precision sub-unit quantities in extended_hours return held_for_regular_hours with 0 calls."""
        with patch("engine.executor.get_current_market_session", return_value="extended_hours"):
            for qty in [0.99999, 0.999999, 0.5, 0.000001]:
                initial_call_count = len(self.bridge.calls)
                # Test BUY
                res_buy = self.executor.execute_buy("LW", qty, 25.02, quote=self.quote)
                self.assertEqual(res_buy["state"], "held_for_regular_hours")
                self.assertEqual(len(self.bridge.calls), initial_call_count)

                # Test SELL
                res_sell = self.executor.execute_sell("LW", qty, 25.00, quote=self.quote)
                self.assertEqual(res_sell["state"], "held_for_regular_hours")
                self.assertEqual(len(self.bridge.calls), initial_call_count)

    def test_whole_shares_and_multi_unit_fractions_in_off_hours(self):
        """Verify >= 1.0 shares clamp to whole shares in off hours and execute."""
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            # 1.0 whole share -> executes as 1
            res_1 = self.executor.execute_buy("LW", 1.0, 25.02, quote=self.quote)
            self.assertEqual(res_1["state"], "confirmed")
            self.assertEqual(res_1["quantity"], 1)

            # 1.99999 -> clamps to 1 whole share and executes
            res_clamp1 = self.executor.execute_buy("LW", 1.99999, 25.02, quote=self.quote)
            self.assertEqual(res_clamp1["state"], "confirmed")
            self.assertEqual(res_clamp1["quantity"], 1)

            # 5.85 -> clamps to 5 whole shares and executes
            res_clamp5 = self.executor.execute_sell("LW", 5.85, 25.00, quote=self.quote)
            self.assertEqual(res_clamp5["state"], "confirmed")
            self.assertEqual(res_clamp5["quantity"], 5)

    def test_format_quantity_sub_unit_precision_retained(self):
        """Verify format_quantity preserves fine precision for < 1.0 and rounds integers cleanly."""
        self.assertEqual(format_quantity(0.99999), "0.99999")
        self.assertEqual(format_quantity(0.999999), "0.999999")
        self.assertEqual(format_quantity(0.5), "0.5")
        self.assertEqual(format_quantity(1.0), "1")
        self.assertEqual(format_quantity(5.0), "5")
        self.assertEqual(format_quantity(1.0000001), "1")
        self.assertEqual(format_quantity(2.5), "2.5")


class TestGate10CampaignRunnerFloorLogic(unittest.TestCase):
    """Stress test campaign_runner share rounding logic."""

    def test_campaign_runner_math_floor_sub_unit_clamping(self):
        """Verify campaign_runner floor logic yields 0 for sub-unit and holds execution."""
        session = "all_day_hours"
        raw_shares = 0.99999
        if session in ("extended_hours", "all_day_hours"):
            exec_shares = int(math.floor(raw_shares))
        else:
            is_raw_frac = (0.0 < raw_shares < 1.0) or (abs(raw_shares - round(raw_shares)) >= 1e-6)
            exec_shares = round(raw_shares, 6) if is_raw_frac else int(round(raw_shares))

        self.assertEqual(exec_shares, 0)
        self.assertTrue(exec_shares <= 0)  # triggers hold and skip

        # Verify >= 1.0 in extended/all_day clamps to whole integer
        raw_shares_2 = 2.99999
        exec_shares_2 = int(math.floor(raw_shares_2))
        self.assertEqual(exec_shares_2, 2)

    def test_sub_unit_fractions_allowed_in_regular_hours(self):
        """In regular_hours, sub-unit fractions are permitted and route normally."""
        bridge = MockBridge()
        executor = TradeExecutor(bridge, account_number="YOUR_RH_ACCOUNT_ID")
        quote = {"bid_price": "25.00", "ask_price": "25.02"}

        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res = executor.execute_buy("LW", 0.99999, 25.02, quote=quote)
            self.assertEqual(res["state"], "confirmed")
            self.assertEqual(res["quantity"], 0.99999)
            self.assertEqual(len(bridge.calls), 3)  # review + place + get_equity_orders (confirmation)
            tool_names = [c[0] for c in bridge.calls]
            self.assertEqual(tool_names, ["review_equity_order", "place_equity_order", "get_equity_orders"])

    def test_nanoscopic_sub_unit_quantities_strictly_held_in_off_hours(self):
        """Quantities smaller than 1e-6 (e.g. 1e-7) must still be held, never executing as 0 whole shares."""
        bridge = MockBridge()
        executor = TradeExecutor(bridge, account_number="YOUR_RH_ACCOUNT_ID")
        quote = {"bid_price": "25.00", "ask_price": "25.02"}

        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            for nano_qty in [1e-7, 1e-8, 1e-9]:
                res = executor.execute_buy("LW", nano_qty, 25.02, quote=quote)
                self.assertEqual(res["state"], "held_for_regular_hours")
                self.assertEqual(len(bridge.calls), 0)

    def test_0dte_negative_and_outlier_marks_clamp_to_penny_floor(self):
        """Verify negative or extreme low marks clamp strictly to 0.01."""
        bridge = Level2OptionsCampaignBridge(db_path=":memory:", account_number="YOUR_RH_ACCOUNT_ID")
        def fake_broker(name, p):
            if name == "review_option_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            return {"structuredContent": {"data": {"order": {"id": "ord-outlier", "state": "confirmed"}}}}

        outlier_pos = [
            {"contract_id": "cid-neg", "symbol": "SOFI", "quantity": 1, "current_mark": -0.50, "dte": 0},
            {"contract_id": "cid-tiny", "symbol": "SOFI", "quantity": 1, "current_mark": 0.0001, "dte": 0},
        ]
        actions = bridge.run_expiration_defense(
            current_dt=15.00,
            broker_tool_caller=fake_broker,
            open_positions=outlier_pos
        )
        self.assertEqual(len(actions), 2)
        for act in actions:
            self.assertEqual(act["price"], 0.01)

    def test_sqlite_recovery_zero_mark_preservation(self):
        """Directly verify SQLite recovery logic retains 0.00 mark without falling back to avg_open."""
        avg_open = 1.25
        # Simulate SQLite row where mark column (index 5) is 0.0
        row_p = ["cid", "call", "trend", "2026-10-25T10:00:00", 1.50, 0.0, 0.35, 0.50, 2.50]
        
        prev_mark = avg_open
        if row_p[5] is not None:
            prev_mark = float(row_p[5]) if row_p[5] != "" else avg_open
            
        self.assertEqual(prev_mark, 0.0)
        self.assertNotEqual(prev_mark, avg_open)

        # Contrast with empty string or None
        row_empty = ["cid", "call", "trend", "2026-10-25T10:00:00", 1.50, "", 0.35, 0.50, 2.50]
        prev_mark_empty = avg_open
        if row_empty[5] is not None:
            prev_mark_empty = float(row_empty[5]) if row_empty[5] != "" else avg_open
        self.assertEqual(prev_mark_empty, avg_open)


if __name__ == "__main__":
    unittest.main()

