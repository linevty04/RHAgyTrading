#!/usr/bin/env python3
"""
control_tests/test_challenger_m5_gate9_deep_stress.py

Adversarial Empirical Stress Harness for Milestone M5 Gate 9:
Market Sessions, Weekend Recess, 24/7 ATS, Whole-Share Clamping,
Spread Guards, Options 0-DTE Defense Cutoff, and All 10 NYSE Holidays.

Author: challenger_m5_gate9_sessions
Role: Empirical Challenger (Critic & Specialist)
"""

import os
import sys
import math
import uuid
import zoneinfo
import unittest
from datetime import datetime, timezone, timedelta, time, date
from typing import Optional, Dict, Any, List
from unittest.mock import patch, MagicMock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
ENGINE_DIR = os.path.join(REPO_ROOT, "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

import trading_control.calendar as ctrl_calendar
from trading_control.calendar import (
    market_session,
    get_nyse_holidays,
    is_nyse_holiday,
    get_next_nyse_session_date,
    get_easter_sunday,
)
import trading_control.risk as risk_module
from trading_control.risk import validate_quote, RiskManager
import trading_control.execution as execution_module
from trading_control.execution import ExecutionService
from trading_control.types import OrderIntent, RiskDecision, utcnow
from trading_control.service import Controller

import engine.executor as executor_module
from engine.executor import (
    TradeExecutor,
    get_current_market_session,
    is_market_in_weekend_recess,
    evaluate_spread_guard,
    calculate_uncrossed_limit_price,
    format_quantity,
)
import campaign_runner
from campaign_runner import should_trim_for_liquidity, TrimResult
import options_live_runner
from options_live_runner import is_regular_market_hours
from engine.options_campaign_bridge import Level2OptionsCampaignBridge, parse_et_time_fraction

NY = zoneinfo.ZoneInfo("America/New_York")


class TestGate9AdversarialCalendarAndHolidays(unittest.TestCase):
    """Deep stress testing of calendar sweeps, weekend recess, and all 10 NYSE holidays."""

    def test_all_10_nyse_holidays_multi_year_adherence(self):
        """
        Verify that for all 10 official NYSE holidays across 2024-2027:
        1. When include_extended=False during midday (11:00 AM ET), market_session reports open=False.
        2. When include_extended=True, market_session reports open=True and market_hours='all_day_hours'.
        3. get_next_nyse_session_date correctly advances past holidays and weekends.
        """
        years = [2024, 2025, 2026, 2027]
        total_holidays_tested = 0

        for yr in years:
            holidays = get_nyse_holidays(yr)
            self.assertIn(len(holidays), (9, 10), f"Unexpected holiday count in {yr}: {len(holidays)}")

            for hol_date in sorted(holidays):
                total_holidays_tested += 1
                self.assertTrue(is_nyse_holiday(hol_date))
                
                # Test at 11:00 AM ET on holiday date
                dt_holiday = datetime(hol_date.year, hol_date.month, hol_date.day, 11, 0, 0, tzinfo=NY)
                
                # Check regular hours only (include_extended=False)
                res_reg = market_session(dt_holiday, include_extended=False)
                self.assertFalse(
                    res_reg["open"],
                    f"Holiday {hol_date} ({dt_holiday.strftime('%A')}) unexpectedly reported open=True with include_extended=False"
                )
                self.assertIsNone(res_reg["session"])
                self.assertIsNone(res_reg["market_hours"])

                # Check extended / ATS hours (include_extended=True)
                res_ext = market_session(dt_holiday, include_extended=True)
                if dt_holiday.weekday() < 5:
                    self.assertTrue(res_ext["open"])
                    self.assertEqual(res_ext["market_hours"], "all_day_hours")
                    self.assertTrue(res_ext["is_extended"])
                    
                    next_sess = datetime.fromisoformat(res_ext["session"]).date() if isinstance(res_ext["session"], str) else res_ext["session"]
                    self.assertGreater(next_sess, hol_date)
                    self.assertFalse(is_nyse_holiday(next_sess))
                    self.assertLess(next_sess.weekday(), 5)

        self.assertGreaterEqual(total_holidays_tested, 38)

    def test_easter_computus_and_good_friday_precision(self):
        """Verify Gregorian Computus correctly computes Easter and Good Friday."""
        known_good_fridays = {
            2023: date(2023, 4, 7),
            2024: date(2024, 3, 29),
            2025: date(2025, 4, 18),
            2026: date(2026, 4, 3),
            2027: date(2027, 3, 26),
            2028: date(2028, 4, 14),
        }
        for yr, exp_gf in known_good_fridays.items():
            easter = get_easter_sunday(yr)
            gf = easter - timedelta(days=2)
            self.assertEqual(gf, exp_gf)
            self.assertIn(exp_gf, get_nyse_holidays(yr))

    def test_thanksgiving_holiday_exact_date(self):
        """Verify Thanksgiving is exactly 4th Thursday in November."""
        known_thanksgiving = {
            2024: date(2024, 11, 28),
            2025: date(2025, 11, 27),
            2026: date(2026, 11, 26),
            2027: date(2027, 11, 25),
        }
        for yr, exp_thx in known_thanksgiving.items():
            self.assertIn(exp_thx, get_nyse_holidays(yr))
            black_friday = get_next_nyse_session_date(exp_thx)
            self.assertEqual(black_friday, exp_thx + timedelta(days=1))
            self.assertEqual(black_friday.weekday(), 4)

    def test_sub_second_boundary_precision(self):
        """Verify microsecond/sub-second transitions across all market session barriers."""
        transitions = [
            (datetime(2026, 10, 23, 19, 59, 59, 999999, tzinfo=NY), "extended_hours", True),
            (datetime(2026, 10, 23, 20, 0, 0, 0, tzinfo=NY), "weekend_recess", False),
            (datetime(2026, 10, 25, 19, 59, 59, 999999, tzinfo=NY), "weekend_recess", False),
            (datetime(2026, 10, 25, 20, 0, 0, 0, tzinfo=NY), "all_day_hours", True),
            (datetime(2026, 10, 19, 6, 59, 59, 999999, tzinfo=NY), "all_day_hours", True),
            (datetime(2026, 10, 19, 7, 0, 0, 0, tzinfo=NY), "extended_hours", True),
            (datetime(2026, 10, 19, 9, 29, 59, 999999, tzinfo=NY), "extended_hours", True),
            (datetime(2026, 10, 19, 9, 30, 0, 0, tzinfo=NY), "regular_hours", True),
            (datetime(2026, 10, 19, 15, 59, 59, 999999, tzinfo=NY), "regular_hours", True),
            (datetime(2026, 10, 19, 16, 0, 0, 0, tzinfo=NY), "extended_hours", True),
            (datetime(2026, 10, 19, 19, 59, 59, 999999, tzinfo=NY), "extended_hours", True),
            (datetime(2026, 10, 19, 20, 0, 0, 0, tzinfo=NY), "all_day_hours", True),
        ]
        for dt, exp_session, exp_open in transitions:
            exec_sess = get_current_market_session(dt)
            cal_res = market_session(dt, include_extended=True)
            self.assertEqual(exec_sess, exp_session)
            self.assertEqual(cal_res["market_hours"], exp_session)
            self.assertEqual(cal_res["open"], exp_open)


class TestGate9AdversarialWholeShareClamping(unittest.TestCase):
    """Deep stress testing of whole share clamping across TradeExecutor, ExecutionService, and campaign_runner."""

    class MockBridge:
        def __init__(self):
            self.calls = []

        def call_tool(self, tool_name, args):
            self.calls.append((tool_name, dict(args)))
            if tool_name == "review_equity_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            elif tool_name == "place_equity_order":
                return {"structuredContent": {"data": {"order": {"id": "ord-stress-1", "state": "submitted"}}}}
            elif tool_name == "get_equity_orders":
                return {"structuredContent": {"data": {"orders": [{"id": "ord-stress-1", "state": "confirmed", "average_price": "25.00"}]}}}
            return {}

    def test_trade_executor_multi_fraction_clamping_stress(self):
        """Stress test TradeExecutor clamping over mixed fractions in off-hours."""
        bridge = self.MockBridge()
        executor = TradeExecutor(bridge, account_number="YOUR_RH_ACCOUNT_ID")

        test_fractions = [
            (1.05, 1),
            (1.4999, 1),
            (1.9999, 1),
            (7.85, 7),
            (25.123456, 25),
            (99.001, 99),
        ]
        quote = {"bid_price": "25.00", "ask_price": "25.02"}

        for frac_in, expected_out in test_fractions:
            for s in ("extended_hours", "all_day_hours"):
                bridge.calls.clear()
                with patch("engine.executor.get_current_market_session", return_value=s):
                    res_buy = executor.execute_buy("LW", frac_in, 25.02, quote=quote)
                    self.assertEqual(res_buy["quantity"], expected_out)
                    rev_call = [c for c in bridge.calls if c[0] == "review_equity_order"][0]
                    self.assertEqual(rev_call[1]["quantity"], str(expected_out))
                    self.assertEqual(rev_call[1]["type"], "limit")

                    bridge.calls.clear()
                    res_sell = executor.execute_sell("LW", frac_in, 25.00, quote=quote)
                    self.assertEqual(res_sell["quantity"], expected_out)
                    rev_call_s = [c for c in bridge.calls if c[0] == "review_equity_order"][0]
                    self.assertEqual(rev_call_s[1]["quantity"], str(expected_out))
                    self.assertEqual(rev_call_s[1]["type"], "limit")

    def test_trade_executor_coarse_sub_unit_fractions_held(self):
        """Sub-unit fractions (< 1.0) with standard precision must be held for regular hours."""
        bridge = self.MockBridge()
        executor = TradeExecutor(bridge, account_number="YOUR_RH_ACCOUNT_ID")
        sub_units = [0.001, 0.1, 0.45, 0.5, 0.99]
        quote = {"bid_price": "25.00", "ask_price": "25.02"}

        for su in sub_units:
            for s in ("extended_hours", "all_day_hours"):
                bridge.calls.clear()
                with patch("engine.executor.get_current_market_session", return_value=s):
                    res_b = executor.execute_buy("LW", su, 25.02, quote=quote)
                    self.assertEqual(res_b["state"], "held_for_regular_hours")
                    self.assertEqual(len(bridge.calls), 0)

                    res_s = executor.execute_sell("LW", su, 25.00, quote=quote)
                    self.assertEqual(res_s["state"], "held_for_regular_hours")
                    self.assertEqual(len(bridge.calls), 0)

    def test_execution_service_payload_rejection_matrix(self):
        """ExecutionService.payload rejection matrix for fractional intents."""
        for s in ("regular_hours", "extended_hours", "all_day_hours", "weekend_recess"):
            intent = OrderIntent(
                "ref-frac-open", "YOUR_RH_ACCOUNT_ID", "equity", "LW", "buy", 2.5,
                25.0, "open", "momentum", market_hours=s
            )
            with self.assertRaises(ValueError):
                ExecutionService.payload(intent)

        for s in ("extended_hours", "all_day_hours", "weekend_recess"):
            intent = OrderIntent(
                "ref-frac-close-off", "YOUR_RH_ACCOUNT_ID", "equity", "LW", "sell", 2.5,
                25.0, "close", "protection", market_hours=s
            )
            with self.assertRaises(ValueError):
                ExecutionService.payload(intent)

        intent_unauth = OrderIntent(
            "ref-frac-close-reg-unauth", "YOUR_RH_ACCOUNT_ID", "equity", "LW", "sell", 2.5,
            25.0, "close", "protection", market_hours="regular_hours"
        )
        # L08: Unexplicit fractional close must fail closed rather than silently converting to market
        with self.assertRaises(ValueError):
            ExecutionService.payload(intent_unauth)

        intent_ok = OrderIntent(
            "ref-frac-close-reg", "YOUR_RH_ACCOUNT_ID", "equity", "LW", "sell", 2.5,
            25.0, "close", "protection", market_hours="regular_hours",
            allow_fractional_market_residual=True,
        )
        p = ExecutionService.payload(intent_ok)
        self.assertEqual(p["type"], "market")
        self.assertEqual(p["quantity"], "2.5")
        self.assertNotIn("limit_price", p)

    def test_campaign_runner_should_trim_for_liquidity_deep_matrix(self):
        """Deep matrix test of should_trim_for_liquidity across sessions, actions, and fractional shares."""
        position = {"shares": 10.0, "avg_cost": 40.0, "current_price": 50.0}

        sig_app = {"action": "APPROACHING_TARGET", "current_price": 50.0, "target_trim_shares": 3.75}
        r_ats = should_trim_for_liquidity("LW", 100.0, sig_app, position=position, session="all_day_hours")
        self.assertTrue(r_ats.should_trim)
        self.assertEqual(r_ats.trim_shares, 3.0)
        self.assertEqual(r_ats.expected_cash, 150.0)

        r_reg = should_trim_for_liquidity("LW", 100.0, sig_app, position=position, session="regular_hours")
        self.assertTrue(r_reg.should_trim)
        self.assertEqual(r_reg.trim_shares, 3.75)
        self.assertEqual(r_reg.expected_cash, 187.5)

        pos_small = {"shares": 0.5, "avg_cost": 40.0, "current_price": 50.0}
        sig_small = {"action": "TRIM_LOWER_SHARPE", "current_price": 50.0, "target_trim_shares": 0.5}
        r_small_ats = should_trim_for_liquidity("LW", 25.0, sig_small, position=pos_small, session="all_day_hours")
        self.assertFalse(r_small_ats.should_trim)
        self.assertEqual(r_small_ats.trim_shares, 0.0)


class TestGate9AdversarialSpreadGuards(unittest.TestCase):
    """Deep stress testing of uncrossed spread guards and pegged limit price calculation."""

    def test_evaluate_spread_guard_exhaustive_boundary_values(self):
        """Test boundary conditions around $0.05 spread guard."""
        q_exact = {"bid_price": "50.00", "ask_price": "50.05"}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q_exact, max_spread=0.05)
        self.assertTrue(ok)
        self.assertAlmostEqual(spread, 0.05, places=4)

        q_eps = {"bid_price": "50.00", "ask_price": "50.0500001"}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q_eps, max_spread=0.05)
        self.assertTrue(ok)

        q_breach = {"bid_price": "50.00", "ask_price": "50.0501"}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q_breach, max_spread=0.05)
        self.assertFalse(ok)
        self.assertIn("Spread guard exceeded", reason)

        q_crossed = {"bid_price": "50.02", "ask_price": "50.00"}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q_crossed)
        self.assertFalse(ok)
        self.assertIn("Crossed market", reason)

        for b, a in [(0.0, 50.0), (-1.0, 50.0), (50.0, 0.0), (50.0, -2.0)]:
            ok, reason, _, _, _ = evaluate_spread_guard({"bid_price": str(b), "ask_price": str(a)})
            self.assertFalse(ok)
            self.assertIn("Illiquid quote", reason)

    def test_calculate_uncrossed_limit_price_adversarial(self):
        """Stress calculate_uncrossed_limit_price against extreme inputs."""
        self.assertEqual(calculate_uncrossed_limit_price(50.00, 50.02, "buy", 1000.0), 50.02)
        self.assertEqual(calculate_uncrossed_limit_price(50.00, 50.02, "buy", 49.00), 49.00)
        self.assertEqual(calculate_uncrossed_limit_price(50.00, 50.02, "sell", 0.01), 50.00)
        self.assertEqual(calculate_uncrossed_limit_price(50.00, 50.02, "sell", 51.00), 51.00)
        self.assertEqual(calculate_uncrossed_limit_price(50.01, 50.04, "buy", None), 50.02)


class TestGate9AdversarialOptionsDefense(unittest.TestCase):
    """Deep stress testing of Options 0-DTE 3:00 PM ET defense cutoff and regular hours gating."""

    def test_is_regular_market_hours_exact_second_grid(self):
        """Test sub-second precision around 9:30 AM open and 4:00 PM close."""
        grid = [
            (datetime(2026, 10, 21, 9, 29, 59, 999999, tzinfo=NY), False),
            (datetime(2026, 10, 21, 9, 30, 0, 0, tzinfo=NY), True),
            (datetime(2026, 10, 21, 15, 59, 59, 999999, tzinfo=NY), True),
            (datetime(2026, 10, 21, 16, 0, 0, 0, tzinfo=NY), False),
        ]
        for dt, expected in grid:
            actual = is_regular_market_hours(dt)
            self.assertEqual(actual, expected)

    def test_options_0dte_defense_limit_price_nonzero_marks(self):
        """Verify non-zero marks correctly scale with round(mark * 0.95, 2)."""
        bridge = Level2OptionsCampaignBridge(db_path=":memory:")
        test_cases = [
            (5.00, 4.75),
            (2.00, 1.90),
            (1.50, 1.42),
            (1.00, 0.95),
            (0.10, 0.10),
            (0.05, 0.05),
            (0.02, 0.02),
            (0.01, 0.01),
        ]
        for mark_in, exp_price in test_cases:
            pos = [{
                "contract_id": f"cid-test-{mark_in}",
                "symbol": "SOFI",
                "quantity": 1,
                "current_mark": mark_in,
                "dte": 0
            }]
            calls = []
            def fake_broker(name, p):
                calls.append((name, dict(p)))
                if name == "review_option_order":
                    return {"structuredContent": {"data": {"order_checks": {}}}}
                return {"structuredContent": {"data": {"order": {"id": "ord-test", "state": "confirmed"}}}}

            actions = bridge.run_expiration_defense(
                current_dt=15.00,
                broker_tool_caller=fake_broker,
                open_positions=pos
            )
            self.assertEqual(len(actions), 1)
            self.assertAlmostEqual(actions[0]["price"], exp_price, places=2)


class TestGate9EmpiricalBugReproductions(unittest.TestCase):
    """
    Empirical bug reproduction suite validating exact failure modes discovered:
    1. options_campaign_bridge.py:803 truthiness bug on zero mark.
    2. executor.py:173/417 sub-unit fine-precision fraction clamping bypass.
    """

    def test_reproduce_options_0dte_zero_mark_truthiness_bug(self):
        """
        EMPIRICAL BUG REPRODUCTION 1:
        In options_campaign_bridge.py line 803:
            mark = float(pos.get("current_mark") or pos.get("mark") or 0.10)
        When an option is expiring worthless (mark = 0.00), Python's `or` evaluates
        `0.0 or 0.10` as 0.10.
        The limit price max(0.01, round(0.10 * 0.95, 2)) becomes $0.10 instead of $0.01!
        """
        bridge = Level2OptionsCampaignBridge(db_path=":memory:")
        zero_pos = [{
            "contract_id": "cid-zero-mark",
            "symbol": "SOFI",
            "quantity": 1,
            "current_mark": 0.0,
            "dte": 0
        }]
        def fake_broker(name, p):
            if name == "review_option_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            return {"structuredContent": {"data": {"order": {"id": "ord-zero", "state": "confirmed"}}}}

        actions = bridge.run_expiration_defense(
            current_dt=15.00,
            broker_tool_caller=fake_broker,
            open_positions=zero_pos
        )
        self.assertEqual(len(actions), 1)
        actual_price = actions[0]["price"]
        # Verified fix: 0.00 mark clamps to $0.01 penny floor (not 0.10)
        self.assertAlmostEqual(actual_price, 0.01, places=2)

    def test_reproduce_executor_sub_unit_fine_fraction_bypass_bug(self):
        """
        EMPIRICAL BUG REPRODUCTION 2:
        In executor.py lines 173 and 417:
            is_fractional = abs(quantity - round(quantity)) >= 1e-5
        When quantity is 0.99999 (sub-unit fractional share < 1.0 with 5 decimals),
        abs(0.99999 - 1) is 9.99999999995449e-06, which is < 1e-5!
        Therefore is_fractional is False!
        The executor fails to hold the order for regular hours, and instead executes
        a 1-share whole order in extended or ATS hours!
        """
        bridge = TestGate9AdversarialWholeShareClamping.MockBridge()
        executor = TradeExecutor(bridge, account_number="YOUR_RH_ACCOUNT_ID")
        quote = {"bid_price": "25.00", "ask_price": "25.02"}

        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = executor.execute_buy("LW", 0.99999, 25.02, quote=quote)
            # Verified fix: sub-unit fraction < 1.0 held for regular hours with zero broker calls
            self.assertEqual(res["state"], "held_for_regular_hours")
            self.assertEqual(len(bridge.calls), 0)


if __name__ == "__main__":
    unittest.main()
