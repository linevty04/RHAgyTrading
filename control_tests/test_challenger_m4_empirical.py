#!/usr/bin/env python3
"""
Adversarial Empirical Challenge Test Suite for Milestone 4 (24/7 Equities Volatility Exploitation).
Author: challenger_m4_1
Date: 2026-10-12

This test suite empirically verifies:
1. Session mapping and boundary transitions with sub-second precision:
   - Fri 19:59:59 ET vs Fri 20:00:00 ET (weekend recess transition)
   - Sun 19:59:59 ET vs Sun 20:00:00 ET (ATS reopening transition)
   - Mon 06:59:59 ET vs Mon 07:00:00 ET (extended hours premarket transition)
   - Mon 09:29:59 ET vs Mon 09:30:00 ET (regular hours transition)
   - Mon 15:59:59 ET vs Mon 16:00:00 ET (extended hours postmarket transition)
   - Mon 19:59:59 ET vs Mon 20:00:00 ET (ATS overnight transition)
   - DST robustness across EST (UTC-5) and EDT (UTC-4) seasonal calendar dates and daylight transitions.
2. Uncrossed spread guard boundary conditions:
   - Spread $0.0500 (approved) vs $0.0501 (rejected).
   - Crossed market (bid $10.05, ask $10.00 -> rejected).
   - Illiquid books (bid $0.00, ask $10.00 -> rejected; negative bid/ask).
3. Pre-trade broker simulation clearance, whole-share enforcement, and crypto quarantine invariants.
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

NY_TZ = zoneinfo.ZoneInfo("America/New_York")


# =====================================================================
# Test Class 1: Empirical Session Mapping & Boundary Ticks
# =====================================================================
class TestEmpiricalSessionBoundaries:
    """Rigorous empirical boundary checks at T-1s / T-0s / T+1s transitions."""

    def test_friday_weekend_recess_transition(self):
        """
        Fri 19:59:59 ET is postmarket extended_hours;
        Fri 20:00:00 ET transitions strictly to weekend_recess.
        """
        # Friday 2026-10-16
        # 19:59:59 EDT (1s before recess)
        t_before = datetime(2026, 10, 16, 19, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(t_before) == "extended_hours"
        assert is_market_in_weekend_recess(t_before) is False

        # 19:59:59.999999 EDT (sub-second microtick before recess)
        t_subsecond = datetime(2026, 10, 16, 19, 59, 59, 999999, tzinfo=NY_TZ)
        assert get_current_market_session(t_subsecond) == "extended_hours"
        assert is_market_in_weekend_recess(t_subsecond) is False

        # 20:00:00 EDT (exact recess boundary)
        t_exact = datetime(2026, 10, 16, 20, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(t_exact) == "weekend_recess"
        assert is_market_in_weekend_recess(t_exact) is True

        # 20:00:01 EDT (1s into recess)
        t_after = datetime(2026, 10, 16, 20, 0, 1, tzinfo=NY_TZ)
        assert get_current_market_session(t_after) == "weekend_recess"
        assert is_market_in_weekend_recess(t_after) is True

    def test_sunday_ats_reopening_transition(self):
        """
        Sun 19:59:59 ET is weekend_recess;
        Sun 20:00:00 ET transitions strictly to all_day_hours (ATS reopening).
        """
        # Sunday 2026-10-18
        # 19:59:59 EDT (1s before reopening)
        t_before = datetime(2026, 10, 18, 19, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(t_before) == "weekend_recess"
        assert is_market_in_weekend_recess(t_before) is True

        # 19:59:59.999999 EDT (sub-second microtick before reopening)
        t_subsecond = datetime(2026, 10, 18, 19, 59, 59, 999999, tzinfo=NY_TZ)
        assert get_current_market_session(t_subsecond) == "weekend_recess"
        assert is_market_in_weekend_recess(t_subsecond) is True

        # 20:00:00 EDT (exact reopening boundary)
        t_exact = datetime(2026, 10, 18, 20, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(t_exact) == "all_day_hours"
        assert is_market_in_weekend_recess(t_exact) is False

        # 20:00:01 EDT (1s into ATS session)
        t_after = datetime(2026, 10, 18, 20, 0, 1, tzinfo=NY_TZ)
        assert get_current_market_session(t_after) == "all_day_hours"
        assert is_market_in_weekend_recess(t_after) is False

    def test_monday_overnight_to_extended_hours_transition(self):
        """
        Mon 06:59:59 ET is all_day_hours;
        Mon 07:00:00 ET transitions strictly to extended_hours (premarket).
        """
        # Monday 2026-10-19
        # 06:59:59 EDT (1s before premarket)
        t_before = datetime(2026, 10, 19, 6, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(t_before) == "all_day_hours"
        assert is_market_in_weekend_recess(t_before) is False

        # 06:59:59.999999 EDT (sub-second microtick before premarket)
        t_subsecond = datetime(2026, 10, 19, 6, 59, 59, 999999, tzinfo=NY_TZ)
        assert get_current_market_session(t_subsecond) == "all_day_hours"

        # 07:00:00 EDT (exact premarket opening boundary)
        t_exact = datetime(2026, 10, 19, 7, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(t_exact) == "extended_hours"
        assert is_market_in_weekend_recess(t_exact) is False

        # 07:00:01 EDT (1s into premarket)
        t_after = datetime(2026, 10, 19, 7, 0, 1, tzinfo=NY_TZ)
        assert get_current_market_session(t_after) == "extended_hours"

    def test_monday_extended_hours_to_regular_hours_transition(self):
        """
        Mon 09:29:59 ET is extended_hours (premarket);
        Mon 09:30:00 ET transitions strictly to regular_hours.
        """
        # Monday 2026-10-19
        # 09:29:59 EDT (1s before opening bell)
        t_before = datetime(2026, 10, 19, 9, 29, 59, tzinfo=NY_TZ)
        assert get_current_market_session(t_before) == "extended_hours"
        assert is_market_in_weekend_recess(t_before) is False

        # 09:29:59.999999 EDT (sub-second microtick before bell)
        t_subsecond = datetime(2026, 10, 19, 9, 29, 59, 999999, tzinfo=NY_TZ)
        assert get_current_market_session(t_subsecond) == "extended_hours"

        # 09:30:00 EDT (exact opening bell boundary)
        t_exact = datetime(2026, 10, 19, 9, 30, 0, tzinfo=NY_TZ)
        assert get_current_market_session(t_exact) == "regular_hours"
        assert is_market_in_weekend_recess(t_exact) is False

        # 09:30:01 EDT (1s into regular trading)
        t_after = datetime(2026, 10, 19, 9, 30, 1, tzinfo=NY_TZ)
        assert get_current_market_session(t_after) == "regular_hours"

    def test_monday_regular_hours_to_extended_hours_transition(self):
        """
        Mon 15:59:59 ET is regular_hours;
        Mon 16:00:00 ET transitions strictly to extended_hours (postmarket).
        """
        # Monday 2026-10-19
        # 15:59:59 EDT (1s before closing bell)
        t_before = datetime(2026, 10, 19, 15, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(t_before) == "regular_hours"
        assert is_market_in_weekend_recess(t_before) is False

        # 15:59:59.999999 EDT (sub-second microtick before close)
        t_subsecond = datetime(2026, 10, 19, 15, 59, 59, 999999, tzinfo=NY_TZ)
        assert get_current_market_session(t_subsecond) == "regular_hours"

        # 16:00:00 EDT (exact closing bell boundary)
        t_exact = datetime(2026, 10, 19, 16, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(t_exact) == "extended_hours"
        assert is_market_in_weekend_recess(t_exact) is False

        # 16:00:01 EDT (1s into postmarket)
        t_after = datetime(2026, 10, 19, 16, 0, 1, tzinfo=NY_TZ)
        assert get_current_market_session(t_after) == "extended_hours"

    def test_monday_extended_hours_to_ats_overnight_transition(self):
        """
        Mon 19:59:59 ET is extended_hours (postmarket);
        Mon 20:00:00 ET transitions strictly to all_day_hours (ATS overnight).
        """
        # Monday 2026-10-19
        # 19:59:59 EDT (1s before overnight ATS)
        t_before = datetime(2026, 10, 19, 19, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(t_before) == "extended_hours"
        assert is_market_in_weekend_recess(t_before) is False

        # 19:59:59.999999 EDT (sub-second microtick before overnight ATS)
        t_subsecond = datetime(2026, 10, 19, 19, 59, 59, 999999, tzinfo=NY_TZ)
        assert get_current_market_session(t_subsecond) == "extended_hours"

        # 20:00:00 EDT (exact overnight ATS boundary)
        t_exact = datetime(2026, 10, 19, 20, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(t_exact) == "all_day_hours"
        assert is_market_in_weekend_recess(t_exact) is False

        # 20:00:01 EDT (1s into overnight ATS)
        t_after = datetime(2026, 10, 19, 20, 0, 1, tzinfo=NY_TZ)
        assert get_current_market_session(t_after) == "all_day_hours"


# =====================================================================
# Test Class 2: DST Robustness (EDT vs EST)
# =====================================================================
class TestDSTRobustness:
    """Verifies ZoneInfo('America/New_York') handles EST (UTC-5) and EDT (UTC-4) correctly."""

    def test_winter_est_standard_time_mapping(self):
        """
        In January (EST, UTC-5):
        Fri 19:59:59 EST is extended_hours.
        Fri 20:00:00 EST is weekend_recess.
        Sun 20:00:00 EST is all_day_hours.
        Mon 09:30:00 EST is regular_hours.
        """
        # Friday 2026-01-16 (Winter EST)
        t_fri_before = datetime(2026, 1, 16, 19, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(t_fri_before) == "extended_hours"

        t_fri_cutoff = datetime(2026, 1, 16, 20, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(t_fri_cutoff) == "weekend_recess"

        # Sunday 2026-01-18 (Winter EST)
        t_sun_before = datetime(2026, 1, 18, 19, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(t_sun_before) == "weekend_recess"

        t_sun_reopen = datetime(2026, 1, 18, 20, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(t_sun_reopen) == "all_day_hours"

        # Monday 2026-01-19 (Winter EST)
        t_mon_open = datetime(2026, 1, 19, 9, 30, 0, tzinfo=NY_TZ)
        assert get_current_market_session(t_mon_open) == "regular_hours"

    def test_utc_to_ny_tz_conversion_parity(self):
        """
        Verify that passing UTC datetime or naive datetime (interpreted as UTC)
        yields identical session mapping to passing explicit America/New_York datetime.
        """
        # Friday in summer EDT (UTC-4):
        # 20:00:00 EDT == 00:00:00 UTC (Saturday)
        dt_ny = datetime(2026, 7, 10, 20, 0, 0, tzinfo=NY_TZ)
        dt_utc = dt_ny.astimezone(timezone.utc)
        dt_naive_utc = dt_utc.replace(tzinfo=None)

        assert get_current_market_session(dt_ny) == "weekend_recess"
        assert get_current_market_session(dt_utc) == "weekend_recess"
        assert get_current_market_session(dt_naive_utc) == "weekend_recess"

        # Friday in winter EST (UTC-5):
        # 20:00:00 EST == 01:00:00 UTC (Saturday)
        dt_ny_winter = datetime(2026, 1, 16, 20, 0, 0, tzinfo=NY_TZ)
        dt_utc_winter = dt_ny_winter.astimezone(timezone.utc)
        dt_naive_winter = dt_utc_winter.replace(tzinfo=None)

        assert get_current_market_session(dt_ny_winter) == "weekend_recess"
        assert get_current_market_session(dt_utc_winter) == "weekend_recess"
        assert get_current_market_session(dt_naive_winter) == "weekend_recess"

    def test_spring_forward_dst_transition_day(self):
        """
        Spring forward: Sunday, March 8, 2026.
        2:00 AM EST jumps to 3:00 AM EDT.
        Reopening at 20:00 EDT must still map strictly to all_day_hours.
        """
        sun_dst_reopen = datetime(2026, 3, 8, 20, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(sun_dst_reopen) == "all_day_hours"

        sun_dst_pre = datetime(2026, 3, 8, 19, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(sun_dst_pre) == "weekend_recess"

    def test_fall_back_dst_transition_day(self):
        """
        Fall back: Sunday, November 1, 2026.
        2:00 AM EDT falls back to 1:00 AM EST.
        Reopening at 20:00 EST must still map strictly to all_day_hours.
        """
        sun_dst_reopen = datetime(2026, 11, 1, 20, 0, 0, tzinfo=NY_TZ)
        assert get_current_market_session(sun_dst_reopen) == "all_day_hours"

        sun_dst_pre = datetime(2026, 11, 1, 19, 59, 59, tzinfo=NY_TZ)
        assert get_current_market_session(sun_dst_pre) == "weekend_recess"


# =====================================================================
# Test Class 3: Uncrossed Spread Guard Boundary Conditions
# =====================================================================
class TestSpreadGuardEmpiricalBoundaries:
    """Stress tests for the <= $0.05 spread guard boundary."""

    def test_spread_boundary_0_0500_approved_vs_0_0501_rejected(self):
        """
        Spread of $0.0500 MUST be approved.
        Spread of $0.0501 MUST be rejected.
        """
        # Exact $0.0500 spread
        quote_pass = {"symbol": "AAPL", "bid_price": 10.00, "ask_price": 10.0500}
        ok, reason, bid, ask, spread = evaluate_spread_guard(quote_pass, max_spread=0.05)
        assert ok is True
        assert spread == 0.05
        assert "Passed" in reason

        # $0.0501 spread (1/10th of a cent above $0.05)
        quote_fail = {"symbol": "AAPL", "bid_price": 10.00, "ask_price": 10.0501}
        ok, reason, bid, ask, spread = evaluate_spread_guard(quote_fail, max_spread=0.05)
        assert ok is False
        assert spread == 0.0501
        assert "Spread guard exceeded" in reason

    def test_spread_microcent_boundaries(self):
        """Test fine-grained float tolerances near the $0.05 threshold."""
        # 0.0500000001 (floating point epsilon)
        quote_eps_pass = {"symbol": "AAPL", "bid_price": 10.00, "ask_price": 10.0500001}
        ok, reason, bid, ask, spread = evaluate_spread_guard(quote_eps_pass, max_spread=0.05)
        assert ok is True
        assert spread == 0.05

        # 0.05009 (rounds to 0.0501)
        quote_eps_fail = {"symbol": "AAPL", "bid_price": 10.00, "ask_price": 10.05009}
        ok, reason, bid, ask, spread = evaluate_spread_guard(quote_eps_fail, max_spread=0.05)
        assert ok is False
        assert spread == 0.0501

    def test_crossed_market_rejection(self):
        """Crossed book (bid $10.05, ask $10.00) MUST be rejected."""
        quote_crossed = {"symbol": "CROSSED", "bid_price": 10.05, "ask_price": 10.00}
        ok, reason, bid, ask, spread = evaluate_spread_guard(quote_crossed, max_spread=0.05)
        assert ok is False
        assert "Crossed market" in reason
        assert bid == 10.05
        assert ask == 10.00

        # Also verify via TradeExecutor
        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = executor.execute_buy("CROSSED", 10, 10.00, quote=quote_crossed)
            assert res["state"] == "blocked"
            assert "Crossed" in res["reason"]
            assert bridge_mock.call_tool.call_count == 0

    def test_illiquid_books_zero_and_negative_bid_ask(self):
        """Illiquid books (bid $0.00, ask $10.00; or negative prices) MUST be rejected."""
        # Zero bid
        q_zero_bid = {"symbol": "ILLIQ", "bid_price": 0.00, "ask_price": 10.00}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q_zero_bid)
        assert ok is False
        assert "Illiquid quote" in reason

        # Zero ask
        q_zero_ask = {"symbol": "ILLIQ", "bid_price": 10.00, "ask_price": 0.00}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q_zero_ask)
        assert ok is False
        assert "Illiquid quote" in reason

        # Negative bid
        q_neg_bid = {"symbol": "ILLIQ", "bid_price": -0.50, "ask_price": 10.00}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q_neg_bid)
        assert ok is False
        assert "Illiquid quote" in reason

        # Empty quote
        q_empty = {}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q_empty)
        assert ok is False
        assert "Illiquid quote" in reason

    def test_risk_manager_validate_quote_offhours_spread_guard(self):
        """Verify trading_control.risk.validate_quote enforces spread guard under off-hours."""
        now = datetime.now(timezone.utc)
        base_quote = {
            "source": "robinhood",
            "synthetic": False,
            "observed_at": now.isoformat(),
            "received_at": now.isoformat(),
            "symbol": "SOFI"
        }

        # $0.05 spread off-hours -> valid
        q_05 = dict(base_quote, bid=10.00, ask=10.05)
        err = validate_quote(q_05, max_age=60, now=now, allow_offhours=True)
        assert err == ""

        # $0.0501 spread off-hours -> rejected
        q_0501 = dict(base_quote, bid=10.00, ask=10.0501)
        err = validate_quote(q_0501, max_age=60, now=now, allow_offhours=True)
        assert "Spread guard exceeded" in err

        # Crossed bid/ask -> rejected
        q_crossed = dict(base_quote, bid=10.05, ask=10.00)
        err = validate_quote(q_crossed, max_age=60, now=now, allow_offhours=True)
        assert "Invalid or crossed bid/ask" in err

        # Zero bid -> rejected
        q_zerobid = dict(base_quote, bid=0.00, ask=10.00)
        err = validate_quote(q_zerobid, max_age=60, now=now, allow_offhours=True)
        assert "Invalid or crossed bid/ask" in err


# =====================================================================
# Test Class 4: Whole Share & Quarantine Invariants
# =====================================================================
class TestWholeShareAndCryptoInvariants:
    """Verifies whole-share off-hours execution and strict crypto quarantine."""

    def test_off_hours_quantity_clamping_boundary(self):
        """
        Quantity 1.0001 -> clamped to 1.
        Quantity 0.9999 -> held for regular hours.
        """
        bridge_mock = MagicMock()
        bridge_mock.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},
            {"structuredContent": {"data": {"order": {"id": "ord-1", "state": "confirmed", "average_price": "50.00"}}}},
            {"structuredContent": {"data": {"orders": [{"id": "ord-1", "state": "confirmed", "average_price": "50.00"}]}}}
        ]
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            # 1.0001 whole share + fractional dust
            res = executor.execute_buy("SOFI", 1.0001, 50.00)
            assert res["state"] == "confirmed"
            assert res["quantity"] == 1
            call_args = bridge_mock.call_tool.call_args_list[0][0][1]
            assert call_args["quantity"] == "1"
            assert call_args["type"] == "limit"
            assert "price" not in call_args

        # 0.9999 sub-unit fractional order
        with patch("engine.executor.get_current_market_session", return_value="extended_hours"):
            res_sub = executor.execute_buy("SOFI", 0.9999, 50.00)
            assert res_sub["state"] == "held_for_regular_hours"

    def test_crypto_quarantine_rejection(self):
        """Crypto assets and quarantined account YOUR_CRYPTO_ACCOUNT_ID are unconditionally blocked."""
        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock, account_number=QUARANTINED_CRYPTO_ACCOUNT)
        res = executor.execute_buy("AAPL", 10, 150.00)
        assert res["state"] == "blocked"
        assert "quarantine" in res["reason"].lower()
        assert bridge_mock.call_tool.call_count == 0

        # Normal account but crypto pair symbol
        normal_executor = TradeExecutor(bridge_mock, account_number=ACCOUNT_NUMBER)
        for sym in ["BTC-USD", "ETHUSD", "DOGE", "SOL-USD", "BTC"]:
            res_sym = normal_executor.execute_buy(sym, 1, 100.0)
            assert res_sym["state"] == "blocked"
            assert "quarantine" in res_sym["reason"].lower()
            assert bridge_mock.call_tool.call_count == 0


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
