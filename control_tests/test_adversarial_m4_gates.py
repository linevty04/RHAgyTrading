#!/usr/bin/env python3
"""
Adversarial Verification Test Suite for Milestone 4:
Broker Simulation Gates and Crypto Quarantine.

Author: challenger_m4_2 (Empirical Challenger)
Milestone: Milestone 4 — 24/7 Equities Volatility Exploitation & Spread Guards (R3)

Probes:
1. Broker simulation order_checks:
   - ANY non-empty dictionary ({"warning": "UNKNOWN"}, {"alertType": "PDT"}, etc.) blocks immediately.
   - None or missing order_checks blocks immediately.
   - Non-dict types block immediately.
   - Only explicitly empty dictionary {} clears order placement.
2. EQUITY_ALL_DAY_TRADING_ERROR fallback:
   - Triggers re-review with market_hours="extended_hours".
   - Proceeds if extended_hours review is clean {}.
   - Blocks immediately if extended_hours review is not clean (unclean warnings or None).
3. Off-hours whole share clamping:
   - Multi-share (5.7 shs) clamped down to 5 whole shares in off-hours.
   - Sub-unit (0.4 shs) held for regular hours with 0 broker calls.
4. Crypto quarantine:
   - Target symbols: "BTC-USD", "ETHUSD", "DOGE-USD", "SOLUSD".
   - Quarantined account: "YOUR_CRYPTO_ACCOUNT_ID".
   - Confirm instant fail-closed block with zero broker API calls across execute_buy, execute_sell, execute_equity_trade, and RiskManager.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from engine.executor import (
    TradeExecutor,
    execute_equity_trade,
    is_crypto_symbol,
    ACCOUNT_NUMBER,
    QUARANTINED_CRYPTO_ACCOUNT
)
from trading_control.execution import ExecutionService
from trading_control.risk import (
    RiskManager,
    is_crypto_symbol as risk_is_crypto_symbol
)
from trading_control.types import OrderIntent


class TestAdversarialBrokerSimulationGates(unittest.TestCase):
    """Adversarially probe broker review simulation order_checks gates."""

    def setUp(self):
        self.mock_bridge = MagicMock()
        self.executor = TradeExecutor(self.mock_bridge)

    def test_non_empty_dict_warning_unknown_blocks_immediately(self):
        """order_checks = {"warning": "UNKNOWN"} blocks order immediately with 0 place calls."""
        self.mock_bridge.call_tool.return_value = {
            "structuredContent": {
                "data": {
                    "order_checks": {"warning": "UNKNOWN"}
                }
            }
        }
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res_buy = self.executor.execute_buy("AAPL", 10, 150.0)
            self.assertEqual(res_buy["state"], "blocked")
            self.assertIn("Broker review failed clearance", res_buy["reason"])
            # bridge called once for review, zero times for place
            self.assertEqual(self.mock_bridge.call_tool.call_count, 1)
            self.assertEqual(self.mock_bridge.call_tool.call_args[0][0], "review_equity_order")

        self.mock_bridge.reset_mock()
        self.mock_bridge.call_tool.return_value = {
            "structuredContent": {
                "data": {
                    "order_checks": {"warning": "UNKNOWN"}
                }
            }
        }
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res_sell = self.executor.execute_sell("AAPL", 10, 150.0)
            self.assertEqual(res_sell["state"], "blocked")
            self.assertIn("Broker review failed clearance", res_sell["reason"])
            self.assertEqual(self.mock_bridge.call_tool.call_count, 1)

    def test_non_empty_dict_alert_pdt_blocks_immediately(self):
        """order_checks = {"alertType": "PDT"} blocks order immediately."""
        self.mock_bridge.call_tool.return_value = {
            "structuredContent": {
                "data": {
                    "order_checks": {"alertType": "PDT", "description": "Pattern Day Trader restriction"}
                }
            }
        }
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res = self.executor.execute_buy("MSFT", 5, 400.0)
            self.assertEqual(res["state"], "blocked")
            self.assertIn("Broker review failed clearance", res["reason"])
            self.assertEqual(self.mock_bridge.call_tool.call_count, 1)

    def test_arbitrary_non_empty_dict_blocks(self):
        """Any non-empty dictionary in order_checks blocks order unconditionally."""
        arbitrary_checks = [
            {"info": "scheduled_maintenance"},
            {"alert": "circuit_breaker"},
            {"some_key": 123},
            {"notes": []}
        ]
        for check in arbitrary_checks:
            self.mock_bridge.reset_mock()
            self.mock_bridge.call_tool.return_value = {
                "structuredContent": {
                    "data": {
                        "order_checks": check
                    }
                }
            }
            with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
                res = self.executor.execute_buy("GOOG", 2, 180.0)
                self.assertEqual(res["state"], "blocked", f"Failed to block for {check}")
                self.assertEqual(self.mock_bridge.call_tool.call_count, 1)

    def test_none_order_checks_blocks_immediately(self):
        """order_checks = None blocks immediately with 0 place calls."""
        self.mock_bridge.call_tool.return_value = {
            "structuredContent": {
                "data": {
                    "order_checks": None
                }
            }
        }
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res = self.executor.execute_buy("AMZN", 10, 190.0)
            self.assertEqual(res["state"], "blocked")
            self.assertIn("Broker review failed clearance", res["reason"])
            self.assertEqual(self.mock_bridge.call_tool.call_count, 1)

    def test_missing_order_checks_blocks_immediately(self):
        """Missing 'order_checks' key in review response blocks immediately."""
        self.mock_bridge.call_tool.return_value = {
            "structuredContent": {
                "data": {
                    "estimated_cost": "1900.00"
                }
            }
        }
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res = self.executor.execute_sell("AMZN", 10, 190.0)
            self.assertEqual(res["state"], "blocked")
            self.assertIn("Broker review failed clearance", res["reason"])
            self.assertEqual(self.mock_bridge.call_tool.call_count, 1)

    def test_non_dict_order_checks_blocks_immediately(self):
        """Non-dictionary types for order_checks (list, str, bool, int) block immediately."""
        for invalid in [["warning"], "all_clear", True, False, 123]:
            self.mock_bridge.reset_mock()
            self.mock_bridge.call_tool.return_value = {
                "structuredContent": {
                    "data": {
                        "order_checks": invalid
                    }
                }
            }
            with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
                res = self.executor.execute_buy("NVDA", 1, 120.0)
                self.assertEqual(res["state"], "blocked", f"Failed to block for invalid type {type(invalid)}")
                self.assertEqual(self.mock_bridge.call_tool.call_count, 1)

    def test_only_explicitly_empty_dict_clears_order_placement(self):
        """Only explicitly empty dict {} clears simulation and triggers place_equity_order."""
        self.mock_bridge.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},  # review_equity_order
            {"structuredContent": {"data": {"order": {"id": "ord-clean-123", "state": "confirmed", "average_price": "100.00"}}}},  # place_equity_order
            {"structuredContent": {"data": {"orders": [{"id": "ord-clean-123", "state": "confirmed", "average_price": "100.00"}]}}}  # get_equity_orders
        ]
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res = self.executor.execute_buy("AAPL", 5, 100.0)
            self.assertEqual(res["state"], "confirmed")
            self.assertEqual(res["order_id"], "ord-clean-123")
            # Must have called place_equity_order
            self.assertGreaterEqual(self.mock_bridge.call_tool.call_count, 2)
            self.assertEqual(self.mock_bridge.call_tool.call_args_list[1][0][0], "place_equity_order")


class TestAdversarialAllDayTradingErrorFallback(unittest.TestCase):
    """Adversarially probe EQUITY_ALL_DAY_TRADING_ERROR fallback re-review and gating."""

    def setUp(self):
        self.mock_bridge = MagicMock()
        self.executor = TradeExecutor(self.mock_bridge)

    def test_all_day_trading_error_triggers_extended_hours_fallback_and_succeeds_if_clean(self):
        """
        When all_day_hours returns EQUITY_ALL_DAY_TRADING_ERROR:
        1. Fallback re-review is executed with market_hours='extended_hours'.
        2. If re-review order_checks is clean {}, order is placed with market_hours='extended_hours'.
        """
        recorded_calls = []
        def mock_call(tool_name, params):
            recorded_calls.append((tool_name, dict(params)))
            if tool_name == "review_equity_order":
                if params.get("market_hours") == "all_day_hours":
                    return {"structuredContent": {"data": {"order_checks": {"alertType": "EQUITY_ALL_DAY_TRADING_ERROR"}}}}
                else:
                    return {"structuredContent": {"data": {"order_checks": {}}}}
            elif tool_name == "place_equity_order":
                return {"structuredContent": {"data": {"order": {"id": "ord-fallback-1", "state": "confirmed", "average_price": "25.00"}}}}
            elif tool_name == "get_equity_orders":
                return {"structuredContent": {"data": {"orders": [{"id": "ord-fallback-1", "state": "confirmed", "average_price": "25.00"}]}}}
            return {}

        self.mock_bridge.call_tool.side_effect = mock_call

        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = self.executor.execute_buy("DJT", 10, 25.00)
            self.assertEqual(res["state"], "confirmed")
            self.assertEqual(res["order_id"], "ord-fallback-1")

            # Check that call 0 was review with all_day_hours
            self.assertEqual(recorded_calls[0][0], "review_equity_order")
            self.assertEqual(recorded_calls[0][1]["market_hours"], "all_day_hours")

            # Check that call 1 was fallback re-review with extended_hours
            self.assertEqual(recorded_calls[1][0], "review_equity_order")
            self.assertEqual(recorded_calls[1][1]["market_hours"], "extended_hours")

            # Check that call 2 was place_equity_order with extended_hours
            self.assertEqual(recorded_calls[2][0], "place_equity_order")
            self.assertEqual(recorded_calls[2][1]["market_hours"], "extended_hours")

    def test_all_day_trading_error_triggers_fallback_and_blocks_if_not_clean(self):
        """
        When fallback re-review for extended_hours is NOT clean (e.g. returns warning),
        the order must be BLOCKED immediately and place_equity_order must NEVER be called.
        """
        self.mock_bridge.call_tool.side_effect = [
            # 1. First review in all_day_hours returns EQUITY_ALL_DAY_TRADING_ERROR
            {"structuredContent": {"data": {"order_checks": {"alertType": "EQUITY_ALL_DAY_TRADING_ERROR"}}}},
            # 2. Fallback review in extended_hours returns another alert
            {"structuredContent": {"data": {"order_checks": {"alertType": "EXTENDED_HOURS_RISK", "description": "High spread"}}}}
        ]
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = self.executor.execute_buy("DJT", 10, 25.00)
            self.assertEqual(res["state"], "blocked")
            self.assertIn("Broker review failed clearance", res["reason"])
            # Crucial: Exactly 2 calls (both review), ZERO place calls!
            self.assertEqual(self.mock_bridge.call_tool.call_count, 2)
            self.assertEqual(self.mock_bridge.call_tool.call_args_list[0][0][0], "review_equity_order")
            self.assertEqual(self.mock_bridge.call_tool.call_args_list[1][0][0], "review_equity_order")

    def test_all_day_trading_error_triggers_extended_hours_fallback_and_succeeds_if_clean_sell(self):
        """
        When all_day_hours returns EQUITY_ALL_DAY_TRADING_ERROR for SELL:
        1. Fallback re-review is executed with market_hours='extended_hours'.
        2. If re-review order_checks is clean {}, order is placed with market_hours='extended_hours'.
        """
        recorded_calls = []
        def mock_call(tool_name, params):
            recorded_calls.append((tool_name, dict(params)))
            if tool_name == "review_equity_order":
                if params.get("market_hours") == "all_day_hours":
                    return {"structuredContent": {"data": {"order_checks": {"alertType": "EQUITY_ALL_DAY_TRADING_ERROR"}}}}
                else:
                    return {"structuredContent": {"data": {"order_checks": {}}}}
            elif tool_name == "place_equity_order":
                return {"structuredContent": {"data": {"order": {"id": "ord-fallback-sell-1", "state": "confirmed", "average_price": "25.00"}}}}
            elif tool_name == "get_equity_orders":
                return {"structuredContent": {"data": {"orders": [{"id": "ord-fallback-sell-1", "state": "confirmed", "average_price": "25.00"}]}}}
            return {}

        self.mock_bridge.call_tool.side_effect = mock_call

        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = self.executor.execute_sell("DJT", 10, 25.00)
            self.assertEqual(res["state"], "confirmed")
            self.assertEqual(res["order_id"], "ord-fallback-sell-1")

            self.assertEqual(recorded_calls[0][0], "review_equity_order")
            self.assertEqual(recorded_calls[0][1]["market_hours"], "all_day_hours")

            self.assertEqual(recorded_calls[1][0], "review_equity_order")
            self.assertEqual(recorded_calls[1][1]["market_hours"], "extended_hours")

            self.assertEqual(recorded_calls[2][0], "place_equity_order")
            self.assertEqual(recorded_calls[2][1]["market_hours"], "extended_hours")

    def test_all_day_trading_error_fallback_blocks_if_fallback_returns_none(self):
        """When fallback re-review returns None, blocks immediately with 0 place calls."""
        self.mock_bridge.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {"alertType": "EQUITY_ALL_DAY_TRADING_ERROR"}}}},
            {"structuredContent": {"data": {"order_checks": None}}}
        ]
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = self.executor.execute_sell("DJT", 10, 25.00)
            self.assertEqual(res["state"], "blocked")
            self.assertIn("Broker review failed clearance", res["reason"])
            self.assertEqual(self.mock_bridge.call_tool.call_count, 2)


class TestAdversarialWholeShareOffHoursClamping(unittest.TestCase):
    """Adversarially probe off-hours whole share clamping and sub-unit holding."""

    def setUp(self):
        self.mock_bridge = MagicMock()
        self.executor = TradeExecutor(self.mock_bridge)

    def test_off_hours_5_7_shares_clamped_to_5_shares_buy(self):
        """5.7 shares BUY in all_day_hours is clamped down to exactly 5 whole shares."""
        self.mock_bridge.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},
            {"structuredContent": {"data": {"order": {"id": "ord-clamp-57-buy", "state": "confirmed", "average_price": "50.00"}}}},
            {"structuredContent": {"data": {"orders": [{"id": "ord-clamp-57-buy", "state": "confirmed", "average_price": "50.00"}]}}}
        ]
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = self.executor.execute_buy("PLTR", 5.7, 50.00)
            self.assertEqual(res["state"], "confirmed")
            self.assertEqual(res["quantity"], 5)

            # Verify review payload has quantity "5" and type "limit"
            review_args = self.mock_bridge.call_tool.call_args_list[0][0][1]
            self.assertEqual(review_args["quantity"], "5")
            self.assertEqual(review_args["type"], "limit")

    def test_off_hours_5_7_shares_clamped_to_5_shares_sell(self):
        """5.7 shares SELL in extended_hours is clamped down to exactly 5 whole shares."""
        self.mock_bridge.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},
            {"structuredContent": {"data": {"order": {"id": "ord-clamp-57-sell", "state": "confirmed", "average_price": "50.00"}}}},
            {"structuredContent": {"data": {"orders": [{"id": "ord-clamp-57-sell", "state": "confirmed", "average_price": "50.00"}]}}}
        ]
        with patch("engine.executor.get_current_market_session", return_value="extended_hours"):
            res = self.executor.execute_sell("PLTR", 5.7, 50.00)
            self.assertEqual(res["state"], "confirmed")
            self.assertEqual(res["quantity"], 5)

            review_args = self.mock_bridge.call_tool.call_args_list[0][0][1]
            self.assertEqual(review_args["quantity"], "5")
            self.assertEqual(review_args["type"], "limit")

    def test_off_hours_0_4_shares_held_for_regular_hours_buy(self):
        """0.4 shares BUY in all_day_hours is held for regular hours with 0 broker calls."""
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = self.executor.execute_buy("PLTR", 0.4, 50.00)
            self.assertEqual(res["state"], "held_for_regular_hours")
            self.assertEqual(self.mock_bridge.call_tool.call_count, 0)

    def test_off_hours_0_4_shares_held_for_regular_hours_sell(self):
        """0.4 shares SELL in extended_hours is held for regular hours with 0 broker calls."""
        with patch("engine.executor.get_current_market_session", return_value="extended_hours"):
            res = self.executor.execute_sell("PLTR", 0.4, 50.00)
            self.assertEqual(res["state"], "held_for_regular_hours")
            self.assertEqual(self.mock_bridge.call_tool.call_count, 0)

    def test_off_hours_sub_unit_edge_cases(self):
        """0.999 shares held for regular hours; 10.999 clamped to 10 shares."""
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res_sub = self.executor.execute_buy("SOFI", 0.999, 10.00)
            self.assertEqual(res_sub["state"], "held_for_regular_hours")
            self.assertEqual(self.mock_bridge.call_tool.call_count, 0)

        self.mock_bridge.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},
            {"structuredContent": {"data": {"order": {"id": "ord-10-clamp", "state": "confirmed", "average_price": "10.00"}}}},
            {"structuredContent": {"data": {"orders": [{"id": "ord-10-clamp", "state": "confirmed", "average_price": "10.00"}]}}}
        ]
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res_multi = self.executor.execute_buy("SOFI", 10.999, 10.00)
            self.assertEqual(res_multi["state"], "confirmed")
            self.assertEqual(res_multi["quantity"], 10)


class TestAdversarialCryptoQuarantineFailClosed(unittest.TestCase):
    """
    Adversarially probe crypto quarantine:
    Test symbols "BTC-USD", "ETHUSD", "DOGE-USD", "SOLUSD" and account "YOUR_CRYPTO_ACCOUNT_ID".
    Confirm instant fail-closed block with ZERO broker API calls.
    """

    def setUp(self):
        self.mock_bridge = MagicMock()
        self.executor = TradeExecutor(self.mock_bridge)

    def test_crypto_symbols_probed_individually(self):
        """Symbols 'BTC-USD', 'ETHUSD', 'DOGE-USD', 'SOLUSD' fail-closed with 0 broker calls."""
        target_crypto_symbols = ["BTC-USD", "ETHUSD", "DOGE-USD", "SOLUSD"]

        for sym in target_crypto_symbols:
            # 1. is_crypto_symbol verification
            self.assertTrue(is_crypto_symbol(sym), f"{sym} must be recognized as crypto")
            self.assertTrue(risk_is_crypto_symbol(sym), f"{sym} must be recognized as crypto by risk module")

            # 2. TradeExecutor execute_buy
            self.mock_bridge.reset_mock()
            res_buy = self.executor.execute_buy(sym, 1, 50000.0)
            self.assertEqual(res_buy["state"], "blocked")
            self.assertIn("quarantine", res_buy["reason"].lower())
            self.assertEqual(self.mock_bridge.call_tool.call_count, 0, f"Broker tool called for crypto {sym} BUY!")

            # 3. TradeExecutor execute_sell
            self.mock_bridge.reset_mock()
            res_sell = self.executor.execute_sell(sym, 1, 50000.0)
            self.assertEqual(res_sell["state"], "blocked")
            self.assertIn("quarantine", res_sell["reason"].lower())
            self.assertEqual(self.mock_bridge.call_tool.call_count, 0, f"Broker tool called for crypto {sym} SELL!")

            # 4. execute_equity_trade interface contract
            self.mock_bridge.reset_mock()
            quote = {"symbol": sym, "bid_price": 50000.0, "ask_price": 50000.02}
            res_trade = execute_equity_trade(
                symbol=sym,
                side="buy",
                quantity=1,
                session="all_day_hours",
                quote=quote,
                limit_price=50000.0,
                broker_bridge=self.mock_bridge
            )
            self.assertEqual(res_trade["state"], "blocked")
            self.assertIn("prohibited", res_trade["reason"].lower())
            self.assertEqual(self.mock_bridge.call_tool.call_count, 0)

    def test_quarantined_account_YOUR_CRYPTO_ACCOUNT_ID_blocked_instantly(self):
        """Account 'YOUR_CRYPTO_ACCOUNT_ID' is quenched and fail-closed with 0 broker calls even for non-crypto symbols."""
        executor_quarantined = TradeExecutor(self.mock_bridge, account_number="YOUR_CRYPTO_ACCOUNT_ID")

        # BUY equity on quarantined account
        self.mock_bridge.reset_mock()
        res_buy = executor_quarantined.execute_buy("AAPL", 10, 150.0)
        self.assertEqual(res_buy["state"], "blocked")
        self.assertIn("quarantine", res_buy["reason"].lower())
        self.assertEqual(self.mock_bridge.call_tool.call_count, 0, "Broker tool called on quarantined account YOUR_CRYPTO_ACCOUNT_ID!")

        # SELL equity on quarantined account
        self.mock_bridge.reset_mock()
        res_sell = executor_quarantined.execute_sell("AAPL", 10, 150.0)
        self.assertEqual(res_sell["state"], "blocked")
        self.assertIn("quarantine", res_sell["reason"].lower())
        self.assertEqual(self.mock_bridge.call_tool.call_count, 0, "Broker tool called on quarantined account YOUR_CRYPTO_ACCOUNT_ID!")

        # execute_equity_trade with quarantined account
        self.mock_bridge.reset_mock()
        quote = {"symbol": "AAPL", "bid_price": 150.0, "ask_price": 150.02}
        res_trade = execute_equity_trade(
            symbol="AAPL",
            side="buy",
            quantity=10,
            session="regular_hours",
            quote=quote,
            limit_price=150.0,
            broker_bridge=self.mock_bridge,
            account_number="YOUR_CRYPTO_ACCOUNT_ID"
        )
        self.assertEqual(res_trade["state"], "blocked")
        self.assertIn("prohibited", res_trade["reason"].lower())
        self.assertEqual(self.mock_bridge.call_tool.call_count, 0)

    def test_risk_manager_crypto_and_quarantined_account_rejection(self):
        """RiskManager.evaluate immediately rejects crypto intents and quarantined account YOUR_CRYPTO_ACCOUNT_ID."""
        mock_ledger = MagicMock()
        risk_mgr = RiskManager(config={"account_number": "YOUR_RH_ACCOUNT_ID", "mode": "live"}, ledger=mock_ledger)

        # 1. Quarantined account with equity
        intent_quarantined = MagicMock()
        intent_quarantined.account_number = "YOUR_CRYPTO_ACCOUNT_ID"
        intent_quarantined.symbol = "AAPL"
        intent_quarantined.asset = "equity"
        dec1 = risk_mgr.evaluate(intent_quarantined, account={})
        self.assertFalse(dec1.allowed)
        self.assertIn("prohibited", dec1.reason.lower())

        # 2. Target crypto symbols with target account
        for sym in ["BTC-USD", "ETHUSD", "DOGE-USD", "SOLUSD"]:
            intent_crypto = MagicMock()
            intent_crypto.account_number = "YOUR_RH_ACCOUNT_ID"
            intent_crypto.symbol = sym
            intent_crypto.asset = "crypto"
            dec2 = risk_mgr.evaluate(intent_crypto, account={})
            self.assertFalse(dec2.allowed)
            self.assertIn("prohibited", dec2.reason.lower())


if __name__ == "__main__":
    unittest.main()
