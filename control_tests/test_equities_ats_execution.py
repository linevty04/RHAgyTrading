#!/usr/bin/env python3
"""
Comprehensive Unit & Integration Test Suite for 24/7 Equities ATS Volatility Execution.
Milestone 4 — 24/7 Equities Volatility Exploitation & Spread Guards (R3).

Contains 6 test classes and 28 test methods:
1. TestMarketSessionMapping (6 tests)
2. TestSpreadGuardValidation (7 tests)
3. TestWholeShareOffHoursEnforcement (6 tests)
4. TestPreTradeBrokerSimulationClearance (4 tests)
5. TestZeroCryptoQuarantine (3 tests)
6. TestEquitiesATSIntegrationE2E (2 tests)
"""

import os
import sys
import math
import zoneinfo
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

import pytest

# Ensure repository root is in PYTHONPATH
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
ENGINE_DIR = os.path.join(REPO_ROOT, "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

from engine.executor import (
    get_current_market_session,
    is_market_in_weekend_recess,
    evaluate_spread_guard,
    calculate_uncrossed_limit_price,
    is_crypto_symbol,
    format_quantity,
    TradeExecutor,
    execute_equity_trade,
    ACCOUNT_NUMBER,
    QUARANTINED_CRYPTO_ACCOUNT
)
from trading_control.risk import (
    validate_quote,
    is_crypto_symbol as risk_is_crypto_symbol,
    RiskManager
)
from trading_control.types import OrderIntent

NY_TZ = zoneinfo.ZoneInfo("America/New_York")


# =====================================================================
# Class 1: TestMarketSessionMapping (6 tests)
# =====================================================================
class TestMarketSessionMapping:
    """Verifies timezone-aware session classification across all weekly market intervals."""

    def test_regular_market_hours_mapping(self):
        """Mon-Fri 09:30 to 16:00 ET maps strictly to regular_hours."""
        # Tuesday 10:30 AM EDT
        dt1 = datetime(2026, 10, 13, 10, 30, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt1) == "regular_hours"
        assert not is_market_in_weekend_recess(dt1)

        # Boundary: 09:30:00 EDT opening tick
        dt_open = datetime(2026, 10, 13, 9, 30, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_open) == "regular_hours"

        # Boundary: 15:59:59 EDT closing tick
        dt_close = datetime(2026, 10, 13, 15, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(dt_close) == "regular_hours"

    def test_extended_hours_premarket_mapping(self):
        """Mon-Fri 07:00 to 09:30 ET maps to extended_hours premarket."""
        # Wednesday 08:15 AM EDT
        dt = datetime(2026, 10, 14, 8, 15, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt) == "extended_hours"
        assert not is_market_in_weekend_recess(dt)

        # Boundary: 07:00:00 EDT premarket opening tick
        dt_pre_start = datetime(2026, 10, 14, 7, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_pre_start) == "extended_hours"

        # Boundary: 09:29:59 EDT last premarket tick
        dt_pre_end = datetime(2026, 10, 14, 9, 29, 59, tzinfo=NY_TZ)
        assert get_current_market_session(dt_pre_end) == "extended_hours"

    def test_extended_hours_postmarket_mapping(self):
        """Mon-Fri 16:00 to 20:00 ET maps to extended_hours postmarket."""
        # Thursday 17:30 EDT (5:30 PM)
        dt = datetime(2026, 10, 15, 17, 30, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt) == "extended_hours"
        assert not is_market_in_weekend_recess(dt)

        # Boundary: 16:00:00 EDT postmarket opening tick
        dt_post_start = datetime(2026, 10, 15, 16, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_post_start) == "extended_hours"

        # Boundary: 19:59:59 EDT last postmarket tick
        dt_post_end = datetime(2026, 10, 15, 19, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(dt_post_end) == "extended_hours"

    def test_all_day_hours_ats_overnight_mapping(self):
        """Overnight ATS hours map to all_day_hours (20:00 to 07:00 next day)."""
        # Tuesday 22:30 EDT
        dt_night = datetime(2026, 10, 13, 22, 30, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_night) == "all_day_hours"
        assert not is_market_in_weekend_recess(dt_night)

        # Wednesday 04:30 EDT (pre-dawn overnight)
        dt_dawn = datetime(2026, 10, 14, 4, 30, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_dawn) == "all_day_hours"

        # Boundary: 20:00:00 EDT overnight ATS start
        dt_overnight_start = datetime(2026, 10, 13, 20, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_overnight_start) == "all_day_hours"

        # Boundary: 06:59:59 EDT last overnight ATS tick
        dt_overnight_end = datetime(2026, 10, 14, 6, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(dt_overnight_end) == "all_day_hours"

    def test_weekend_recess_detection(self):
        """Friday 20:00 EDT through Sunday 20:00 EDT maps strictly to weekend_recess."""
        # Friday 20:00:00 EDT exact recess cutoff
        dt_fri_cutoff = datetime(2026, 10, 16, 20, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_fri_cutoff) == "weekend_recess"
        assert is_market_in_weekend_recess(dt_fri_cutoff)

        # Friday 21:00 EDT
        dt_fri_night = datetime(2026, 10, 16, 21, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_fri_night) == "weekend_recess"
        assert is_market_in_weekend_recess(dt_fri_night)

        # Saturday 14:00 EDT
        dt_sat = datetime(2026, 10, 17, 14, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_sat) == "weekend_recess"
        assert is_market_in_weekend_recess(dt_sat)

        # Sunday 12:00 EDT
        dt_sun_noon = datetime(2026, 10, 18, 12, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_sun_noon) == "weekend_recess"
        assert is_market_in_weekend_recess(dt_sun_noon)

        # Sunday 19:59:59 EDT final recess second
        dt_sun_pre = datetime(2026, 10, 18, 19, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(dt_sun_pre) == "weekend_recess"
        assert is_market_in_weekend_recess(dt_sun_pre)

    def test_sunday_evening_reopening_resumes_ats(self):
        """Sunday 20:00 EDT reopens Robinhood 24-Hour ATS session (all_day_hours)."""
        # Exact Sunday 20:00:00 EDT reopening tick
        dt_reopen = datetime(2026, 10, 18, 20, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_reopen) == "all_day_hours"
        assert not is_market_in_weekend_recess(dt_reopen)

        # Sunday 20:05 EDT
        dt_active = datetime(2026, 10, 18, 20, 5, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_active) == "all_day_hours"
        assert not is_market_in_weekend_recess(dt_active)

        # Sunday 23:59:59 EDT
        dt_late = datetime(2026, 10, 18, 23, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(dt_late) == "all_day_hours"
        assert not is_market_in_weekend_recess(dt_late)


# =====================================================================
# Class 2: TestSpreadGuardValidation (7 tests)
# =====================================================================
class TestSpreadGuardValidation:
    """Verifies uncrossed spread guard ceiling (<= $0.05) and pegging logic."""

    def test_spread_guard_tight_spread_approved(self):
        """Spread of $0.02 (<= $0.05) passes spread guard and clears order."""
        quote = {"symbol": "AAPL", "bid_price": 100.00, "ask_price": 100.02}
        allowed, reason, bid, ask, spread = evaluate_spread_guard(quote, max_spread=0.05)
        assert allowed is True
        assert spread == 0.02
        assert "Passed" in reason

        # Verify limit price pegging
        pegged_buy = calculate_uncrossed_limit_price(bid, ask, "buy", target_price=100.05)
        assert pegged_buy == 100.02  # Clamped to ask ceiling

        pegged_sell = calculate_uncrossed_limit_price(bid, ask, "sell", target_price=99.98)
        assert pegged_sell == 100.00  # Clamped to bid floor

    def test_spread_guard_exact_boundary_approved(self):
        """Spread of exactly $0.05 is inclusive boundary and clears."""
        quote = {"symbol": "MSFT", "bid_price": 20.00, "ask_price": 20.05}
        allowed, reason, bid, ask, spread = evaluate_spread_guard(quote, max_spread=0.05)
        assert allowed is True
        assert spread == 0.05
        assert "Passed" in reason

    def test_spread_guard_boundary_rejection(self):
        """Spread of $0.06 (> $0.05) exceeds guard and blocks."""
        quote = {"symbol": "MSFT", "bid_price": 20.00, "ask_price": 20.06}
        allowed, reason, bid, ask, spread = evaluate_spread_guard(quote, max_spread=0.05)
        assert allowed is False
        assert spread == 0.06
        assert "Spread guard exceeded" in reason

        # Executor verification in off-hours
        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = executor.execute_buy("MSFT", 10, 20.05, quote=quote)
            assert res["state"] == "blocked"
            assert "Spread guard exceeded" in res["reason"]
            assert bridge_mock.call_tool.call_count == 0

    def test_spread_guard_wide_illiquid_spread_rejected(self):
        """Wide illiquid spread of $0.40 is blocked; zero broker tools called."""
        quote = {"symbol": "ILLIQ", "bid_price": 50.00, "ask_price": 50.40}
        allowed, reason, bid, ask, spread = evaluate_spread_guard(quote, max_spread=0.05)
        assert allowed is False
        assert spread == 0.40

        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="extended_hours"):
            res = executor.execute_sell("ILLIQ", 5, 50.00, quote=quote)
            assert res["state"] == "blocked"
            assert bridge_mock.call_tool.call_count == 0

    def test_spread_guard_regular_hours_relaxed(self):
        """In regular_hours, off-hours strict $0.05 constraint is relaxed."""
        now = datetime.now(timezone.utc)
        # Wide quote in regular hours
        q = {
            "symbol": "WIDE",
            "bid": 10.00,
            "ask": 10.08,
            "observed_at": now.isoformat(),
            "received_at": now.isoformat(),
            "source": "robinhood",
            "synthetic": False
        }
        # regular hours validation does not enforce offhours spread guard
        err = validate_quote(q, max_age=10, now=now, allow_offhours=False)
        assert err == ""

        # but offhours does enforce it
        err_off = validate_quote(q, max_age=10, now=now, allow_offhours=True)
        assert "Spread guard exceeded" in err_off

    def test_spread_guard_crossed_or_inverted_bid_ask_rejected(self):
        """Crossed book (bid > ask) is immediately rejected."""
        quote = {"symbol": "CROSSED", "bid_price": 15.50, "ask_price": 15.20}
        allowed, reason, bid, ask, spread = evaluate_spread_guard(quote, max_spread=0.05)
        assert allowed is False
        assert "Crossed market" in reason

        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = executor.execute_buy("CROSSED", 1, 15.20, quote=quote)
            assert res["state"] == "blocked"
            assert "Crossed" in res["reason"]
            assert bridge_mock.call_tool.call_count == 0

    def test_spread_guard_zero_or_negative_price_rejected(self):
        """Zero or negative bid/ask is rejected as illiquid quote."""
        quote_zero_bid = {"symbol": "ZEROBID", "bid_price": 0.0, "ask_price": 10.0}
        allowed, reason, bid, ask, spread = evaluate_spread_guard(quote_zero_bid)
        assert allowed is False
        assert "Illiquid quote" in reason

        quote_neg = {"symbol": "NEGASk", "bid_price": 10.0, "ask_price": -1.0}
        allowed, reason, bid, ask, spread = evaluate_spread_guard(quote_neg)
        assert allowed is False
        assert "Illiquid quote" in reason


# =====================================================================
# Class 3: TestWholeShareOffHoursEnforcement (6 tests)
# =====================================================================
class TestWholeShareOffHoursEnforcement:
    """Verifies whole-share order enforcement and clamping outside regular market hours."""

    def test_regular_hours_allows_fractional_market_close(self):
        """Regular market hours permits fractional orders with market type."""
        bridge_mock = MagicMock()
        bridge_mock.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},  # review
            {"structuredContent": {"data": {"order": {"id": "ord-frac-1", "state": "confirmed", "average_price": "25.50"}}}},  # place
            {"structuredContent": {"data": {"orders": [{"id": "ord-frac-1", "state": "confirmed", "average_price": "25.50"}]}}}  # get_equity_orders
        ]
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res = executor.execute_sell("NU", 3.456, 25.50)
            assert res["state"] == "confirmed"
            # Verify review_equity_order received market type and fractional quantity
            call_args = bridge_mock.call_tool.call_args_list[0][0][1]
            assert call_args["type"] == "market"
            assert call_args["market_hours"] == "regular_hours"
            assert call_args["quantity"] == "3.456"

    def test_extended_hours_rejects_fractional_orders(self):
        """Sub-unit fractional orders in extended_hours are held for regular hours."""
        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="extended_hours"):
            res = executor.execute_buy("AAPL", 0.5, 150.0)
            assert res["state"] == "held_for_regular_hours"
            assert bridge_mock.call_tool.call_count == 0

    def test_all_day_hours_rejects_fractional_orders(self):
        """Sub-unit fractional orders in all_day_hours are held for regular hours."""
        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = executor.execute_buy("OKLO", 0.8, 12.0)
            assert res["state"] == "held_for_regular_hours"
            assert bridge_mock.call_tool.call_count == 0

    def test_off_hours_whole_share_clamping_for_multi_shares(self):
        """Multi-share orders with fractional parts are clamped down to integer whole shares."""
        bridge_mock = MagicMock()
        bridge_mock.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},  # review
            {"structuredContent": {"data": {"order": {"id": "ord-clamp-1", "state": "confirmed", "average_price": "100.00"}}}},  # place
            {"structuredContent": {"data": {"orders": [{"id": "ord-clamp-1", "state": "confirmed", "average_price": "100.00"}]}}}  # get_equity_orders
        ]
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = executor.execute_buy("AAPL", 4.7, 100.0)
            assert res["state"] == "confirmed"
            # Verify clamped to 4 whole shares
            assert res["quantity"] == 4
            call_args = bridge_mock.call_tool.call_args_list[0][0][1]
            assert call_args["quantity"] == "4"
            assert call_args["type"] == "limit"

    def test_off_hours_sub_unit_fractional_held(self):
        """Sub-unit fractional sell (e.g. 0.65 shs) in extended_hours is held."""
        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="extended_hours"):
            res = executor.execute_sell("AAPL", 0.65, 100.0)
            assert res["state"] == "held_for_regular_hours"
            assert bridge_mock.call_tool.call_count == 0

    def test_off_hours_type_must_be_limit(self):
        """Off-hours orders must specify type='limit', limit_price (string), and lack 'price'."""
        bridge_mock = MagicMock()
        bridge_mock.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},  # review
            {"structuredContent": {"data": {"order": {"id": "ord-lim-1", "state": "confirmed", "average_price": "50.00"}}}},  # place
            {"structuredContent": {"data": {"orders": [{"id": "ord-lim-1", "state": "confirmed", "average_price": "50.00"}]}}}  # get_equity_orders
        ]
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            executor.execute_buy("PLTR", 5, 50.25)
            review_payload = bridge_mock.call_tool.call_args_list[0][0][1]
            assert review_payload["type"] == "limit"
            assert review_payload["limit_price"] == "50.25"
            assert "price" not in review_payload
            assert review_payload["time_in_force"] == "gfd"
            assert review_payload["market_hours"] == "all_day_hours"


# =====================================================================
# Class 4: TestPreTradeBrokerSimulationClearance (4 tests)
# =====================================================================
class TestPreTradeBrokerSimulationClearance:
    """Verifies strict clearance gate: order_checks == {}."""

    def test_simulation_clean_order_checks_cleared(self):
        """Clean empty dictionary order_checks clears order for live placement."""
        bridge_mock = MagicMock()
        bridge_mock.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},  # review
            {"structuredContent": {"data": {"order": {"id": "ord-cleared-1", "state": "confirmed", "average_price": "10.00"}}}},  # place
            {"structuredContent": {"data": {"orders": [{"id": "ord-cleared-1", "state": "confirmed", "average_price": "10.00"}]}}}  # get_equity_orders
        ]
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res = executor.execute_buy("SOFI", 10, 10.00)
            assert res["state"] == "confirmed"
            assert bridge_mock.call_tool.call_count >= 2

    def test_simulation_warning_blocks_order(self):
        """Alert EQUITY_NOT_ENOUGH_BP blocks order with state insufficient_buying_power."""
        bridge_mock = MagicMock()
        bridge_mock.call_tool.return_value = {
            "structuredContent": {
                "data": {
                    "order_checks": {
                        "alertType": "EQUITY_NOT_ENOUGH_BP",
                        "equityNotEnoughBpAlertDetails": {"depositAmount": {"amount": "50.00"}}
                    }
                }
            }
        }
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res = executor.execute_buy("SOFI", 100, 10.00)
            assert res["state"] == "insufficient_buying_power"
            # place_equity_order must NEVER be called
            assert bridge_mock.call_tool.call_count == 1
            assert bridge_mock.call_tool.call_args[0][0] == "review_equity_order"

    def test_simulation_unknown_warning_blocks_order(self):
        """Any unexpected alert in order_checks blocks order unconditionally."""
        bridge_mock = MagicMock()
        bridge_mock.call_tool.return_value = {
            "structuredContent": {
                "data": {
                    "order_checks": {
                        "alertType": "UNKNOWN_VOLATILITY_ALERT",
                        "description": "High intraday volatility warning"
                    }
                }
            }
        }
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res = executor.execute_buy("SOFI", 10, 10.00)
            assert res["state"] == "blocked"
            assert "Broker review failed clearance" in res["reason"]
            assert bridge_mock.call_tool.call_count == 1

    def test_simulation_missing_or_none_order_checks_blocks(self):
        """Missing or None order_checks blocks order unconditionally."""
        bridge_mock = MagicMock()
        bridge_mock.call_tool.return_value = {
            "structuredContent": {
                "data": {
                    "order_checks": None
                }
            }
        }
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res = executor.execute_sell("SOFI", 10, 10.00)
            assert res["state"] == "blocked"
            assert "Broker review failed clearance" in res["reason"]
            assert bridge_mock.call_tool.call_count == 1


# =====================================================================
# Class 5: TestZeroCryptoQuarantine (3 tests)
# =====================================================================
class TestZeroCryptoQuarantine:
    """Verifies strict zero crypto quarantine enforcement ($0.00 balance invariant)."""

    def test_crypto_account_YOUR_CRYPTO_ACCOUNT_ID_blocked(self):
        """Account YOUR_CRYPTO_ACCOUNT_ID is quenched under quarantine and immediately blocked."""
        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock, account_number=QUARANTINED_CRYPTO_ACCOUNT)
        res = executor.execute_buy("AAPL", 10, 150.0)
        assert res["state"] == "blocked"
        assert "quarantine" in res["reason"].lower()
        assert bridge_mock.call_tool.call_count == 0

    def test_crypto_pair_symbol_rejected(self):
        """Crypto pairs (BTC-USD, ETHUSD, SOL-USD, DOGEUSD) are rejected fail-closed."""
        for sym in ["BTC-USD", "ETHUSD", "DOGE-USD", "SOLUSD", "BTC", "ETH"]:
            assert is_crypto_symbol(sym) is True
            assert risk_is_crypto_symbol(sym) is True

            bridge_mock = MagicMock()
            executor = TradeExecutor(bridge_mock)
            res = executor.execute_buy(sym, 1, 50000.0)
            assert res["state"] == "blocked"
            assert "quarantine" in res["reason"].lower()
            assert bridge_mock.call_tool.call_count == 0

    def test_crypto_broker_tool_prohibition(self):
        """execute_equity_trade interface contract instantly rejects crypto intents."""
        quote = {"symbol": "BTC-USD", "bid_price": 60000.0, "ask_price": 60000.02}
        res = execute_equity_trade("BTC-USD", "buy", 1, "all_day_hours", quote, limit_price=60000.0)
        assert res["state"] == "blocked"
        assert "prohibited" in res["reason"].lower()

        # Quarantined account
        res2 = execute_equity_trade("AAPL", "buy", 1, "all_day_hours", quote, limit_price=150.0, account_number="YOUR_CRYPTO_ACCOUNT_ID")
        assert res2["state"] == "blocked"
        assert "quarantined" in res2["reason"].lower()


# =====================================================================
# Class 6: TestEquitiesATSIntegrationE2E (2 tests)
# =====================================================================
class TestEquitiesATSIntegrationE2E:
    """End-to-End integration scenarios for 24/7 ATS volatility execution."""

    def test_overnight_ats_clean_execution_flow(self):
        """Overnight ATS clean execution flow at Tuesday 22:00 EDT."""
        # Simulated Tuesday 22:00 EDT
        dt_tue_night = datetime(2026, 10, 13, 22, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(dt_tue_night) == "all_day_hours"

        quote = {"symbol": "APLD", "bid_price": 12.40, "ask_price": 12.43}
        # Spread is $0.03 <= $0.05
        allowed, _, bid, ask, spread = evaluate_spread_guard(quote, max_spread=0.05, session="all_day_hours")
        assert allowed is True
        assert spread == 0.03

        bridge_mock = MagicMock()
        bridge_mock.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},  # review_equity_order
            {"structuredContent": {"data": {"order": {"id": "ord-ats-apld-1", "state": "confirmed", "average_price": "12.43"}}}},  # place_equity_order
            {"structuredContent": {"data": {"orders": [{"id": "ord-ats-apld-1", "state": "confirmed", "average_price": "12.43"}]}}}  # get_equity_orders
        ]

        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = execute_equity_trade(
                symbol="APLD",
                side="buy",
                quantity=15,
                session="all_day_hours",
                quote=quote,
                limit_price=12.43,
                broker_bridge=bridge_mock,
                account_number="YOUR_RH_ACCOUNT_ID"
            )

        assert res["state"] == "confirmed"
        assert res["order_id"] == "ord-ats-apld-1"
        assert res["quantity"] == 15
        assert res["price"] == 12.43

        # Verify Robinhood payload parameters
        review_call = bridge_mock.call_tool.call_args_list[0][0][1]
        assert review_call["symbol"] == "APLD"
        assert review_call["side"] == "buy"
        assert review_call["type"] == "limit"
        assert review_call["quantity"] == "15"
        assert review_call["limit_price"] == "12.43"
        assert review_call["market_hours"] == "all_day_hours"

        place_call = bridge_mock.call_tool.call_args_list[1][0][1]
        assert place_call["limit_price"] == "12.43"
        assert "ref_id" in place_call

    def test_weekend_recess_halts_active_orders_flow(self):
        """Weekend recess halts live order execution, preserving capital and safety."""
        # Simulated Saturday 14:00 EDT
        dt_sat = datetime(2026, 10, 17, 14, 0, 0, tzinfo=NY_TZ)
        assert is_market_in_weekend_recess(dt_sat) is True
        assert get_current_market_session(dt_sat) == "weekend_recess"

        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="weekend_recess"):
            res_buy = executor.execute_buy("AAPL", 10, 150.0)
            assert res_buy["state"] == "weekend_recess_halted"

            res_sell = executor.execute_sell("AAPL", 10, 150.0)
            assert res_sell["state"] == "weekend_recess_halted"

            # 0 broker tools called during weekend recess
            assert bridge_mock.call_tool.call_count == 0

        # Interface contract check
        quote = {"symbol": "AAPL", "bid_price": 150.00, "ask_price": 150.02}
        res_trade = execute_equity_trade("AAPL", "buy", 10, "weekend_recess", quote, broker_bridge=bridge_mock)
        assert res_trade["state"] == "weekend_recess_halted"
