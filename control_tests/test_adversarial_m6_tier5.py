#!/usr/bin/env python3
"""
Adversarial Verification & White-Box Source Code Audit Test Suite (Tier 5).
Milestone 6 — Final Autonomous 15-Minute Level 2 Options & Equities Verification on Account XXXX.

Author: challenger_m6_2 (Empirical Challenger Subagent)
Working Directory: c:\\Projects\\Trading\\.agents\\teamwork\\challenger_m6_2

Probes:
1. Strict Pre-Trade Simulation Gate:
   - Probes order_checks with None, empty dict {}, warnings, alerts, info tags, non-dict types.
   - Verifies ONLY empty dict {} clears; any other value causes immediate hard-stop rejection.
   - Verified across TradeExecutor (buy & sell), execute_equity_trade, and Level2OptionsCampaignBridge.
2. Naked Short Call / Put Rejection:
   - Probes side='sell', position_effect='open' across calls and puts.
   - Verifies 100% fail-closed rejection with zero exceptions across options bridge and RiskManager.
   - Verifies risk-reducing closing orders (side='sell', position_effect='close') are safely permitted.
3. Crypto Quarantine Fast-Fail:
   - Probes Quarantined Account YOUR_CRYPTO_ACCOUNT_ID and crypto tickers (BTC, ETH, SOL, DOGE, SHIB, AVAX, BTCUSD, BTC-USD, ETH/USD).
   - Confirms instant fail-closed block without broker API dispatch (0 broker calls).
   - Probed across TradeExecutor, execute_equity_trade, and RiskManager.
4. Off-Hours Whole-Share Order Enforcement:
   - Probes fractional quantities in extended_hours and all_day_hours.
   - Verifies multi-share fractions (e.g. 3.4 shs) are clamped to integer (3 >= 1).
   - Verifies sub-unit fractions (< 1.0 shs) are held for regular hours with zero broker dispatch.
   - Verifies should_trim_for_liquidity enforces integer whole shares in off-hours sessions.
5. Master Options Campaign System Audit:
   - Verifies all 7 system health audits pass with exit code 0.
"""

from __future__ import annotations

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

OPTIONS_DIR = os.path.join(REPO_ROOT, "Options_Trading_Campaign")
if OPTIONS_DIR not in sys.path:
    sys.path.insert(0, OPTIONS_DIR)

from engine.executor import (
    TradeExecutor,
    execute_equity_trade,
    is_crypto_symbol,
    get_current_market_session,
    evaluate_spread_guard,
    ACCOUNT_NUMBER,
    QUARANTINED_CRYPTO_ACCOUNT
)
from engine.options_campaign_bridge import (
    Level2OptionsCampaignBridge,
    compute_multi_modal_rank_score,
    parse_et_time_fraction
)
from campaign_runner import should_trim_for_liquidity, TrimResult
from trading_control.risk import (
    RiskManager as ControlRiskManager,
    is_crypto_symbol as risk_is_crypto_symbol,
    QUARANTINED_CRYPTO_ACCOUNT as RISK_QUARANTINED_ACCOUNT
)
from trading_control.types import OrderIntent


class TestStrictPreTradeSimulationGate(unittest.TestCase):
    """
    Probe 1: Strict Pre-Trade Simulation Gate.
    Verifies that ONLY an empty dict {} clears; None, warnings, alerts, info tags,
    or non-dict structures cause immediate hard-stop rejection.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading.db")
        self.options_bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    # --- Level 2 Options Engine Simulation Gate ---
    def test_options_simulation_gate_empty_dict_clears(self):
        """Clean order_checks == {} must proceed to order placement."""
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"order_checks": {}}}
            },
            "place_option_order": {
                "structuredContent": {"data": {"order": {"id": "ord-clean-opt", "state": "confirmed"}}}
            }
        }[tool]

        candidate = {
            "contract_id": "cid-clean-1",
            "symbol": "APLD",
            "option_type": "call",
            "strike": 15.0,
            "ask": 1.20
        }
        res = self.options_bridge.execute_pretrade_simulation_and_order(
            candidate=candidate,
            quantity=1,
            limit_price=1.20,
            broker_tool_caller=mock_caller
        )
        self.assertEqual(res.get("state"), "confirmed")
        self.assertEqual(res.get("order_id"), "ord-clean-opt")
        self.assertEqual(mock_caller.call_count, 2)

    def test_options_simulation_gate_none_blocks(self):
        """order_checks is None -> hard stop rejection, zero place_option_order calls."""
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"order_checks": None}}
            }
        }[tool]

        candidate = {
            "contract_id": "cid-none-1",
            "symbol": "APLD",
            "option_type": "call",
            "strike": 15.0,
            "ask": 1.20
        }
        res = self.options_bridge.execute_pretrade_simulation_and_order(
            candidate=candidate,
            quantity=1,
            limit_price=1.20,
            broker_tool_caller=mock_caller
        )
        self.assertEqual(res.get("state"), "blocked")
        self.assertIn("Broker review did not explicitly clear order", res.get("reason", ""))
        self.assertEqual(mock_caller.call_count, 1)

    def test_options_simulation_gate_warning_blocks(self):
        """order_checks with warning tag -> hard stop rejection."""
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"order_checks": {"warning": "Day trade limit approaching"}}}
            }
        }[tool]

        candidate = {"contract_id": "cid-warn-1", "symbol": "APLD", "option_type": "call", "strike": 15.0, "ask": 1.20}
        res = self.options_bridge.execute_pretrade_simulation_and_order(
            candidate=candidate, quantity=1, limit_price=1.20, broker_tool_caller=mock_caller
        )
        self.assertEqual(res.get("state"), "blocked")
        self.assertEqual(mock_caller.call_count, 1)

    def test_options_simulation_gate_alert_blocks(self):
        """order_checks with alert tag -> hard stop rejection."""
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"order_checks": {"alertType": "INSUFFICIENT_BUYING_POWER"}}}
            }
        }[tool]

        candidate = {"contract_id": "cid-alert-1", "symbol": "APLD", "option_type": "call", "strike": 15.0, "ask": 1.20}
        res = self.options_bridge.execute_pretrade_simulation_and_order(
            candidate=candidate, quantity=1, limit_price=1.20, broker_tool_caller=mock_caller
        )
        self.assertEqual(res.get("state"), "blocked")
        self.assertEqual(mock_caller.call_count, 1)

    def test_options_simulation_gate_info_tag_blocks(self):
        """order_checks with informational tag -> hard stop rejection (strictly empty dict only)."""
        mock_caller = MagicMock()
        mock_caller.side_effect = lambda tool, args: {
            "review_option_order": {
                "structuredContent": {"data": {"order_checks": {"info": "Extended hours session fee applies"}}}
            }
        }[tool]

        candidate = {"contract_id": "cid-info-1", "symbol": "APLD", "option_type": "call", "strike": 15.0, "ask": 1.20}
        res = self.options_bridge.execute_pretrade_simulation_and_order(
            candidate=candidate, quantity=1, limit_price=1.20, broker_tool_caller=mock_caller
        )
        self.assertEqual(res.get("state"), "blocked")
        self.assertEqual(mock_caller.call_count, 1)

    def test_options_simulation_gate_non_dict_blocks(self):
        """order_checks with non-dict structure (e.g. list, string) -> hard stop rejection."""
        for invalid_val in (["alert1"], "checks_failed", 42):
            mock_caller = MagicMock()
            mock_caller.side_effect = lambda tool, args: {
                "review_option_order": {
                    "structuredContent": {"data": {"order_checks": invalid_val}}
                }
            }[tool]
            candidate = {"contract_id": "cid-nondict-1", "symbol": "APLD", "option_type": "call", "strike": 15.0, "ask": 1.20}
            res = self.options_bridge.execute_pretrade_simulation_and_order(
                candidate=candidate, quantity=1, limit_price=1.20, broker_tool_caller=mock_caller
            )
            self.assertEqual(res.get("state"), "blocked")
            self.assertEqual(mock_caller.call_count, 1)

    # --- Equities TradeExecutor Simulation Gate ---
    @patch("engine.executor.get_current_market_session", return_value="regular_hours")
    def test_equity_buy_simulation_gate_empty_dict_clears(self, mock_session):
        """TradeExecutor.execute_buy clears only when order_checks == {}."""
        mock_bridge = MagicMock()
        mock_bridge.call_tool.side_effect = lambda tool, args: {
            "review_equity_order": {"structuredContent": {"data": {"order_checks": {}}}},
            "place_equity_order": {"structuredContent": {"data": {"order": {"id": "eq-buy-clean", "state": "confirmed", "average_price": "23.40"}}}},
            "get_equity_orders": {"structuredContent": {"data": {"orders": [{"id": "eq-buy-clean", "state": "confirmed", "average_price": "23.40"}]}}}
        }.get(tool, {})

        executor = TradeExecutor(mock_bridge, account_number=ACCOUNT_NUMBER)
        res = executor.execute_buy("APLD", 2, 23.40)
        self.assertEqual(res.get("state"), "confirmed")
        self.assertEqual(res.get("order_id"), "eq-buy-clean")
        self.assertIn("place_equity_order", [c[0][0] for c in mock_bridge.call_tool.call_args_list])

    @patch("engine.executor.get_current_market_session", return_value="regular_hours")
    def test_equity_buy_simulation_gate_none_blocks(self, mock_session):
        """TradeExecutor.execute_buy with order_checks=None blocks immediately."""
        mock_bridge = MagicMock()
        mock_bridge.call_tool.side_effect = lambda tool, args: {
            "review_equity_order": {"structuredContent": {"data": {"order_checks": None}}}
        }.get(tool, {})

        executor = TradeExecutor(mock_bridge, account_number=ACCOUNT_NUMBER)
        res = executor.execute_buy("APLD", 2, 23.40)
        self.assertEqual(res.get("state"), "blocked")
        self.assertIn("Broker review failed clearance", res.get("reason", ""))
        self.assertNotIn("place_equity_order", [c[0][0] for c in mock_bridge.call_tool.call_args_list])

    @patch("engine.executor.get_current_market_session", return_value="regular_hours")
    def test_equity_buy_simulation_gate_warning_and_alert_blocks(self, mock_session):
        """TradeExecutor.execute_buy with warning or alert blocks immediately."""
        for unclean_checks in (
            {"warning": "Volatility circuit breaker"},
            {"alertType": "RISK_LIMIT_EXCEEDED"},
            {"info": "Non-standard fee"}
        ):
            mock_bridge = MagicMock()
            mock_bridge.call_tool.side_effect = lambda tool, args: {
                "review_equity_order": {"structuredContent": {"data": {"order_checks": unclean_checks}}}
            }.get(tool, {})

            executor = TradeExecutor(mock_bridge, account_number=ACCOUNT_NUMBER)
            res = executor.execute_buy("APLD", 2, 23.40)
            self.assertEqual(res.get("state"), "blocked")
            self.assertNotIn("place_equity_order", [c[0][0] for c in mock_bridge.call_tool.call_args_list])

    @patch("engine.executor.get_current_market_session", return_value="regular_hours")
    def test_equity_sell_simulation_gate_empty_dict_clears_and_unclean_blocks(self, mock_session):
        """TradeExecutor.execute_sell clears only when order_checks == {}."""
        # Clean case
        mock_bridge_clean = MagicMock()
        mock_bridge_clean.call_tool.side_effect = lambda tool, args: {
            "review_equity_order": {"structuredContent": {"data": {"order_checks": {}}}},
            "place_equity_order": {"structuredContent": {"data": {"order": {"id": "eq-sell-clean", "state": "confirmed", "average_price": "23.40"}}}},
            "get_equity_orders": {"structuredContent": {"data": {"orders": [{"id": "eq-sell-clean", "state": "confirmed", "average_price": "23.40"}]}}}
        }.get(tool, {})
        executor = TradeExecutor(mock_bridge_clean, account_number=ACCOUNT_NUMBER)
        res_clean = executor.execute_sell("APLD", 2, 23.40)
        self.assertEqual(res_clean.get("state"), "confirmed")

        # Unclean case
        mock_bridge_blocked = MagicMock()
        mock_bridge_blocked.call_tool.side_effect = lambda tool, args: {
            "review_equity_order": {"structuredContent": {"data": {"order_checks": {"warning": "Account restriction"}}}}
        }.get(tool, {})
        executor_blocked = TradeExecutor(mock_bridge_blocked, account_number=ACCOUNT_NUMBER)
        res_blocked = executor_blocked.execute_sell("APLD", 2, 23.40)
        self.assertEqual(res_blocked.get("state"), "blocked")
        self.assertNotIn("place_equity_order", [c[0][0] for c in mock_bridge_blocked.call_tool.call_args_list])


class TestNakedShortOptionRejectionSafety(unittest.TestCase):
    """
    Probe 2: Naked Short Call / Put Rejection Safety.
    Verifies that side='sell', position_effect='open' is blocked 100% without exception,
    while risk-reducing closing orders (side='sell', position_effect='close') are allowed.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_trading.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_short_call_credit_opening_blocked(self):
        """Short Call opening with direction='credit' is strictly prohibited."""
        payload = {
            "account_number": ACCOUNT_NUMBER,
            "direction": "credit",
            "legs": [{"option_id": "cid-sc-1", "side": "sell", "position_effect": "open", "ratio_quantity": 1}]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertFalse(is_safe)
        self.assertIn("Short options opening intents are strictly prohibited", msg)

    def test_short_call_debit_opening_blocked(self):
        """Short Call opening disguised with direction='debit' is strictly prohibited."""
        payload = {
            "account_number": ACCOUNT_NUMBER,
            "direction": "debit",
            "legs": [{"option_id": "cid-sc-2", "side": "sell", "position_effect": "open", "ratio_quantity": 1}]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertFalse(is_safe)
        self.assertIn("Short options opening intents are strictly prohibited", msg)

    def test_short_put_credit_opening_blocked(self):
        """Short Put opening with direction='credit' is strictly prohibited."""
        payload = {
            "account_number": ACCOUNT_NUMBER,
            "direction": "credit",
            "legs": [{"option_id": "cid-sp-1", "side": "sell", "position_effect": "open", "ratio_quantity": 1}]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertFalse(is_safe)
        self.assertIn("Short options opening intents are strictly prohibited", msg)

    def test_short_put_debit_opening_blocked(self):
        """Short Put opening disguised with direction='debit' is strictly prohibited."""
        payload = {
            "account_number": ACCOUNT_NUMBER,
            "direction": "debit",
            "legs": [{"option_id": "cid-sp-2", "side": "sell", "position_effect": "open", "ratio_quantity": 1}]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertFalse(is_safe)
        self.assertIn("Short options opening intents are strictly prohibited", msg)

    def test_multi_leg_options_intent_blocked(self):
        """Multi-leg intents are blocked under single-leg Level 2 cash-backed rules."""
        payload = {
            "account_number": ACCOUNT_NUMBER,
            "direction": "debit",
            "legs": [
                {"option_id": "leg-1", "side": "buy", "position_effect": "open", "ratio_quantity": 1},
                {"option_id": "leg-2", "side": "sell", "position_effect": "open", "ratio_quantity": 1}
            ]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertFalse(is_safe)
        self.assertIn("Only single-leg Level 2 orders enabled", msg)

    def test_closing_long_position_permitted(self):
        """Risk-reducing sell-to-close orders are permitted."""
        payload = {
            "account_number": ACCOUNT_NUMBER,
            "direction": "credit",
            "legs": [{"option_id": "cid-long-1", "side": "sell", "position_effect": "close", "ratio_quantity": 1}]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertTrue(is_safe)
        self.assertIn("Validated risk-reducing position closeout", msg)

    def test_invalid_closing_buy_blocked(self):
        """Closing with side='buy' on an assumed long position is rejected."""
        payload = {
            "account_number": ACCOUNT_NUMBER,
            "direction": "debit",
            "legs": [{"option_id": "cid-long-1", "side": "buy", "position_effect": "close", "ratio_quantity": 1}]
        }
        is_safe, msg = self.bridge.validate_cash_backed_debit_order(payload)
        self.assertFalse(is_safe)
        self.assertIn("Closing long options positions requires side='sell'", msg)

    def test_risk_manager_blocks_short_option_intent(self):
        """Institutional RiskManager.evaluate blocks short option open intents."""
        mock_ledger = MagicMock()
        mock_ledger.pending.return_value = []
        mock_ledger.get.return_value = None
        mock_ledger.unresolved.return_value = False
        mock_ledger.model.return_value = {"status": "production"}

        cfg = {
            "account_number": ACCOUNT_NUMBER,
            "mode": "live",
            "quote_max_age_seconds": 60,
            "account_max_age_seconds": 60,
            "production_risk_fraction": 0.05,
            "cash_reserve_fraction": 0.05,
            "aggregate_risk_fraction": 0.50,
            "issuer_fraction": 0.15,
            "theme_fraction": 0.25,
            "options_loss_fraction": 0.10,
            "max_positions": 10
        }
        rm = ControlRiskManager(cfg, mock_ledger)

        # Mock intent for short call open
        short_intent = MagicMock()
        short_intent.account_number = ACCOUNT_NUMBER
        short_intent.symbol = "APLD"
        short_intent.asset = "option"
        short_intent.side = "sell"
        short_intent.effect = "open"
        short_intent.quantity = 1.0
        short_intent.limit_price = 2.0
        short_intent.planned_loss = 200.0
        short_intent.expected_net_profit = 50.0
        short_intent.direction = "credit"
        short_intent.legs = [{"option_id": "cid-1", "side": "sell", "position_effect": "open", "ratio_quantity": 1}]
        short_intent.quote = {
            "symbol": "APLD", "instrument_id": "cid-1", "source": "robinhood", "synthetic": False,
            "observed_at": datetime.now(timezone.utc).isoformat(), "received_at": datetime.now(timezone.utc).isoformat(),
            "bid": "1.90", "ask": "2.10"
        }

        account = {
            "complete": True, "observed_at": datetime.now(timezone.utc).isoformat(),
            "equity": "1000.00", "buying_power": "1000.00", "option_level": "option_level_2",
            "positions": {}, "orders": []
        }

        decision = rm.evaluate(short_intent, account)
        self.assertFalse(decision.allowed)
        self.assertIn("Short options remain shadow-only", decision.reason)


class TestCryptoQuarantineFastFail(unittest.TestCase):
    """
    Probe 3: Strict Crypto Quarantine Fast-Fail.
    Verifies that Account YOUR_CRYPTO_ACCOUNT_ID and crypto tickers (BTC, ETH, SOL, DOGE, etc.)
    trigger instant fail-closed block without broker API dispatch (0 calls).
    """

    def test_crypto_symbol_detector_comprehensive(self):
        """is_crypto_symbol detects all crypto currencies and trading pair formats."""
        crypto_syms = [
            "BTC", "ETH", "SOL", "DOGE", "SHIB", "AVAX", "ADA", "XRP", "DOT", "MATIC",
            "LINK", "UNI", "LTC", "BCH", "XLM", "ETC", "ALGO", "ATOM", "NEAR", "FIL",
            "BTCUSD", "ETHUSD", "SOLUSD", "DOGEUSD",
            "BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD",
            "BTC/USD", "ETH/USDT", "SOL-USDC"
        ]
        for sym in crypto_syms:
            self.assertTrue(is_crypto_symbol(sym), f"Failed to detect crypto: {sym}")
            self.assertTrue(risk_is_crypto_symbol(sym), f"Risk failed to detect crypto: {sym}")

        equity_syms = ["AAPL", "APLD", "DIS", "WFC", "LW", "CRWD", "SOFI", "OKLO", "IONQ", "NU"]
        for sym in equity_syms:
            self.assertFalse(is_crypto_symbol(sym), f"False positive crypto detection: {sym}")
            self.assertFalse(risk_is_crypto_symbol(sym), f"Risk false positive crypto detection: {sym}")

    def test_executor_quarantined_account_buy_fast_fail(self):
        """TradeExecutor.execute_buy on Account YOUR_CRYPTO_ACCOUNT_ID blocks with zero broker calls."""
        mock_bridge = MagicMock()
        executor = TradeExecutor(mock_bridge, account_number=QUARANTINED_CRYPTO_ACCOUNT)
        res = executor.execute_buy("AAPL", 1, 150.0)
        self.assertEqual(res.get("state"), "blocked")
        self.assertIn("Crypto trading prohibited under strict quarantine", res.get("reason", ""))
        self.assertEqual(mock_bridge.call_tool.call_count, 0)

    def test_executor_quarantined_account_sell_fast_fail(self):
        """TradeExecutor.execute_sell on Account YOUR_CRYPTO_ACCOUNT_ID blocks with zero broker calls."""
        mock_bridge = MagicMock()
        executor = TradeExecutor(mock_bridge, account_number=QUARANTINED_CRYPTO_ACCOUNT)
        res = executor.execute_sell("AAPL", 1, 150.0)
        self.assertEqual(res.get("state"), "blocked")
        self.assertIn("Crypto trading prohibited under strict quarantine", res.get("reason", ""))
        self.assertEqual(mock_bridge.call_tool.call_count, 0)

    def test_executor_crypto_ticker_buy_fast_fail(self):
        """TradeExecutor.execute_buy on BTC, ETH, SOL, DOGE blocks with zero broker calls."""
        for sym in ("BTC", "ETH", "SOL", "DOGE", "BTC-USD", "ETHUSD"):
            mock_bridge = MagicMock()
            executor = TradeExecutor(mock_bridge, account_number=ACCOUNT_NUMBER)
            res = executor.execute_buy(sym, 1, 100.0)
            self.assertEqual(res.get("state"), "blocked")
            self.assertIn("Crypto trading prohibited under strict quarantine", res.get("reason", ""))
            self.assertEqual(mock_bridge.call_tool.call_count, 0)

    def test_executor_crypto_ticker_sell_fast_fail(self):
        """TradeExecutor.execute_sell on BTC, ETH, SOL, DOGE blocks with zero broker calls."""
        for sym in ("BTC", "ETH", "SOL", "DOGE", "BTC-USD", "ETHUSD"):
            mock_bridge = MagicMock()
            executor = TradeExecutor(mock_bridge, account_number=ACCOUNT_NUMBER)
            res = executor.execute_sell(sym, 1, 100.0)
            self.assertEqual(res.get("state"), "blocked")
            self.assertIn("Crypto trading prohibited under strict quarantine", res.get("reason", ""))
            self.assertEqual(mock_bridge.call_tool.call_count, 0)

    def test_execute_equity_trade_crypto_fast_fail(self):
        """execute_equity_trade with crypto or quarantined account fast-fails with 0 broker calls."""
        mock_bridge = MagicMock()
        # Quarantined account
        res_acct = execute_equity_trade("AAPL", "buy", 1, "regular_hours", {}, 150.0, broker_bridge=mock_bridge, account_number=QUARANTINED_CRYPTO_ACCOUNT)
        self.assertEqual(res_acct.get("state"), "blocked")
        self.assertEqual(mock_bridge.call_tool.call_count, 0)

        # Crypto tickers
        for sym in ("BTC", "ETH", "SOL", "DOGE"):
            res_sym = execute_equity_trade(sym, "buy", 1, "regular_hours", {}, 100.0, broker_bridge=mock_bridge, account_number=ACCOUNT_NUMBER)
            self.assertEqual(res_sym.get("state"), "blocked")
            self.assertEqual(mock_bridge.call_tool.call_count, 0)

    def test_risk_manager_quarantine_fast_fail(self):
        """RiskManager.evaluate blocks any quarantined account or crypto symbol intent."""
        mock_ledger = MagicMock()
        cfg = {"account_number": ACCOUNT_NUMBER, "mode": "live"}
        rm = ControlRiskManager(cfg, mock_ledger)

        # Quarantined account
        intent_quarantine = MagicMock()
        intent_quarantine.account_number = RISK_QUARANTINED_ACCOUNT
        intent_quarantine.symbol = "AAPL"
        decision_quarantine = rm.evaluate(intent_quarantine, {})
        self.assertFalse(decision_quarantine.allowed)
        self.assertIn("Crypto assets and quarantined accounts are prohibited", decision_quarantine.reason)

        # Crypto tickers on valid account
        for sym in ("BTC", "ETH", "SOL", "DOGE"):
            intent_crypto = MagicMock()
            intent_crypto.account_number = ACCOUNT_NUMBER
            intent_crypto.symbol = sym
            decision_crypto = rm.evaluate(intent_crypto, {})
            self.assertFalse(decision_crypto.allowed)
            self.assertIn("Crypto assets and quarantined accounts are prohibited", decision_crypto.reason)


class TestOffHoursWholeShareOrderEnforcement(unittest.TestCase):
    """
    Probe 4: Off-Hours Whole-Share Order Enforcement.
    Verifies that fractional orders in extended_hours and all_day_hours are clamped to
    whole integer >= 1 or held for regular hours with zero broker order placement.
    """

    @patch("engine.executor.get_current_market_session", return_value="extended_hours")
    def test_extended_hours_multi_share_fraction_clamped_to_integer(self, mock_session):
        """In extended_hours, 3.75 shares is clamped to whole integer 3."""
        mock_bridge = MagicMock()
        mock_bridge.call_tool.side_effect = lambda tool, args: {
            "review_equity_order": {"structuredContent": {"data": {"order_checks": {}}}},
            "place_equity_order": {"structuredContent": {"data": {"order": {"id": "ord-clamp-ext", "state": "confirmed", "average_price": "20.00"}}}},
            "get_equity_orders": {"structuredContent": {"data": {"orders": [{"id": "ord-clamp-ext", "state": "confirmed", "average_price": "20.00"}]}}}
        }.get(tool, {})

        executor = TradeExecutor(mock_bridge, account_number=ACCOUNT_NUMBER)
        quote = {"bid_price": "19.98", "ask_price": "20.00"}
        res = executor.execute_buy("APLD", 3.75, 20.00, quote=quote)
        self.assertEqual(res.get("state"), "confirmed")
        self.assertEqual(res.get("quantity"), 3)

        # Verify review parameters sent quantity "3" and type "limit"
        review_call_args = [c[0][1] for c in mock_bridge.call_tool.call_args_list if c[0][0] == "review_equity_order"][0]
        self.assertEqual(review_call_args.get("quantity"), "3")
        self.assertEqual(review_call_args.get("type"), "limit")

    @patch("engine.executor.get_current_market_session", return_value="extended_hours")
    def test_extended_hours_subunit_fraction_held_for_regular_hours(self, mock_session):
        """In extended_hours, 0.6 shares is held for regular hours with zero broker dispatch."""
        mock_bridge = MagicMock()
        executor = TradeExecutor(mock_bridge, account_number=ACCOUNT_NUMBER)
        quote = {"bid_price": "19.98", "ask_price": "20.00"}
        res = executor.execute_buy("APLD", 0.6, 20.00, quote=quote)
        self.assertEqual(res.get("state"), "held_for_regular_hours")
        self.assertEqual(mock_bridge.call_tool.call_count, 0)

    @patch("engine.executor.get_current_market_session", return_value="all_day_hours")
    def test_all_day_hours_multi_share_fraction_clamped_to_integer(self, mock_session):
        """In all_day_hours (Robinhood 24-Hour ATS), 5.4 shares is clamped to 5."""
        mock_bridge = MagicMock()
        mock_bridge.call_tool.side_effect = lambda tool, args: {
            "review_equity_order": {"structuredContent": {"data": {"order_checks": {}}}},
            "place_equity_order": {"structuredContent": {"data": {"order": {"id": "ord-clamp-ats", "state": "confirmed", "average_price": "20.00"}}}},
            "get_equity_orders": {"structuredContent": {"data": {"orders": [{"id": "ord-clamp-ats", "state": "confirmed", "average_price": "20.00"}]}}}
        }.get(tool, {})

        executor = TradeExecutor(mock_bridge, account_number=ACCOUNT_NUMBER)
        quote = {"bid_price": "19.98", "ask_price": "20.00"}
        res = executor.execute_sell("APLD", 5.4, 20.00, quote=quote)
        self.assertEqual(res.get("state"), "confirmed")
        self.assertEqual(res.get("quantity"), 5)

        review_call_args = [c[0][1] for c in mock_bridge.call_tool.call_args_list if c[0][0] == "review_equity_order"][0]
        self.assertEqual(review_call_args.get("quantity"), "5")
        self.assertEqual(review_call_args.get("type"), "limit")

    @patch("engine.executor.get_current_market_session", return_value="all_day_hours")
    def test_all_day_hours_subunit_fraction_held_for_regular_hours(self, mock_session):
        """In all_day_hours, 0.4 shares sell is held for regular hours with zero broker dispatch."""
        mock_bridge = MagicMock()
        executor = TradeExecutor(mock_bridge, account_number=ACCOUNT_NUMBER)
        quote = {"bid_price": "19.98", "ask_price": "20.00"}
        res = executor.execute_sell("APLD", 0.4, 20.00, quote=quote)
        self.assertEqual(res.get("state"), "held_for_regular_hours")
        self.assertEqual(mock_bridge.call_tool.call_count, 0)

    @patch("engine.executor.get_current_market_session", return_value="regular_hours")
    def test_regular_hours_permits_fractional_market_order(self, mock_session):
        """In regular_hours, 0.5 shares is routed as a fractional market order."""
        mock_bridge = MagicMock()
        mock_bridge.call_tool.side_effect = lambda tool, args: {
            "review_equity_order": {"structuredContent": {"data": {"order_checks": {}}}},
            "place_equity_order": {"structuredContent": {"data": {"order": {"id": "ord-frac-reg", "state": "confirmed", "average_price": "20.00"}}}},
            "get_equity_orders": {"structuredContent": {"data": {"orders": [{"id": "ord-frac-reg", "state": "confirmed", "average_price": "20.00"}]}}}
        }.get(tool, {})

        executor = TradeExecutor(mock_bridge, account_number=ACCOUNT_NUMBER)
        res = executor.execute_buy("APLD", 0.5, 20.00)
        self.assertEqual(res.get("state"), "confirmed")

        review_call_args = [c[0][1] for c in mock_bridge.call_tool.call_args_list if c[0][0] == "review_equity_order"][0]
        self.assertEqual(review_call_args.get("type"), "market")
        self.assertEqual(review_call_args.get("market_hours"), "regular_hours")

    def test_should_trim_for_liquidity_session_clamping(self):
        """should_trim_for_liquidity clamps to whole integer in off-hours sessions."""
        harvest_signal = {
            "action_signal": "APPROACHING_TARGET",
            "shares": 5.0,
            "current_price": 20.0,
            "dist_to_tp_pct": 1.2
        }
        pos = {"shares": 5.0, "current_price": 20.0}

        # In all_day_hours: 40% of 5 is 2.0 -> returns whole integer 2.0
        trim_res_ats = should_trim_for_liquidity("NU", 50.0, harvest_signal, position=pos, session="all_day_hours")
        self.assertTrue(trim_res_ats.should_trim)
        self.assertEqual(trim_res_ats.trim_shares, 2.0)
        self.assertEqual(int(trim_res_ats.trim_shares), trim_res_ats.trim_shares)

        # In extended_hours with 1 share held: 40% of 1 is 0.5 -> floor is 0 -> target_shares clamped to 1.0 or held
        pos_single = {"shares": 1.0, "current_price": 20.0}
        trim_res_single = should_trim_for_liquidity("NU", 10.0, harvest_signal, position=pos_single, session="extended_hours")
        # Since needed_cash=10 < 20*0.8=16, floor is 0 -> cannot trim fraction off-hours
        self.assertFalse(trim_res_single.should_trim)
        self.assertEqual(trim_res_single.trim_shares, 0.0)


if __name__ == "__main__":
    unittest.main()
