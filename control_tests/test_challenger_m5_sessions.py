#!/usr/bin/env python3
"""
Adversarial Empirical Challenge Test Suite for Milestone M5:
Market Sessions, Weekend Recess, 24/7 ATS, Whole-Share Clamping,
Spread Guards, and Options Expiration Defense & Hours Gating.

Author: challenger_m5_sessions
Role: Empirical Challenger (Critic & Specialist)
Date: 2026-10-25

Verification Tasks:
1. Empirically verify `market_session` across a full 168-hour calendar week,
   asserting exact transitions for regular, extended, 24/7 ATS, and weekend recess.
2. Empirically test whole-share clamping outside regular hours.
3. Empirically test uncrossed spread guards (spreads > $0.05 or crossed quotes blocked).
4. Empirically test options 0-DTE 3:00 PM ET defense cutoff and regular hours gating.
"""

import os
import sys
import math
import uuid
import tempfile
import unittest
from unittest.mock import patch
import zoneinfo
from datetime import datetime, timezone, timedelta, time
from typing import Optional, Dict, Any, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
ENGINE_DIR = os.path.join(REPO_ROOT, "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

import trading_control.calendar as ctrl_calendar
from trading_control.calendar import market_session
import trading_control.risk as risk_module
from trading_control.risk import validate_quote, RiskManager
import trading_control.execution as execution_module
from trading_control.execution import ExecutionService
from trading_control.types import OrderIntent, RiskDecision, utcnow
from trading_control.ledger import Ledger
import trading_control.service as service_module
from trading_control.service import Controller

import engine.executor as executor_module
from engine.executor import (
    TradeExecutor,
    get_current_market_session,
    is_market_in_weekend_recess,
    evaluate_spread_guard,
    calculate_uncrossed_limit_price,
    format_quantity
)
import campaign_runner
from campaign_runner import should_trim_for_liquidity, TrimResult
import options_live_runner
from options_live_runner import is_regular_market_hours
from engine.options_campaign_bridge import Level2OptionsCampaignBridge

NY = zoneinfo.ZoneInfo("America/New_York")


# =============================================================================
# 1. Empirically Verify Market Sessions Across 168-Hour Calendar Week
# =============================================================================

class TestCalendar168HourEmpiricalChallenge(unittest.TestCase):
    """
    Exhaustive empirical challenge across all 168 hours of a standard calendar week,
    plus second-precision boundary transitions.
    """

    def setUp(self):
        # Anchor to a standard non-holiday week:
        # Monday 2026-10-19 00:00:00 EDT through Sunday 2026-10-25 23:59:59 EDT
        self.monday_start = datetime(2026, 10, 19, 0, 0, 0, tzinfo=NY)

    def test_full_168_hour_calendar_sweep(self):
        """
        Verify every single hour (0 through 167) of a full 7-day week against the
        ground-truth session partition specification.
        """
        session_counts = {
            "regular_hours": 0,
            "extended_hours": 0,
            "all_day_hours": 0,
            "weekend_recess": 0
        }

        for h in range(168):
            dt = self.monday_start + timedelta(hours=h)
            weekday = dt.weekday()  # 0=Mon, 4=Fri, 5=Sat, 6=Sun
            hr = dt.hour

            # Compute ground truth session
            if weekday == 5:  # Saturday
                expected_session = "weekend_recess"
            elif weekday == 6:  # Sunday
                expected_session = "weekend_recess" if hr < 20 else "all_day_hours"
            elif weekday == 4 and hr >= 20:  # Friday night
                expected_session = "weekend_recess"
            elif 9 <= hr < 16:
                if hr == 9:
                    # 9:00 - 9:30 is pre-market; at exactly 9:00 it is extended_hours
                    expected_session = "extended_hours"
                else:
                    expected_session = "regular_hours"
            elif (7 <= hr < 9) or (16 <= hr < 20):
                expected_session = "extended_hours"
            else:
                expected_session = "all_day_hours"

            # 1. Test engine.executor.get_current_market_session
            actual_exec_session = get_current_market_session(dt)
            self.assertEqual(
                actual_exec_session, expected_session,
                f"Hour {h} ({dt.strftime('%a %Y-%m-%d %H:%M %Z')}): "
                f"expected {expected_session}, got {actual_exec_session}"
            )

            # 2. Test trading_control.calendar.market_session(include_extended=True)
            cal_res = market_session(dt, include_extended=True)
            cal_session = cal_res["market_hours"]
            self.assertEqual(
                cal_session, expected_session,
                f"Hour {h} ({dt.strftime('%a %Y-%m-%d %H:%M %Z')}) calendar: "
                f"expected {expected_session}, got {cal_session}"
            )

            # 3. Test open / extended flags
            if expected_session == "weekend_recess":
                self.assertFalse(cal_res["open"])
                self.assertFalse(cal_res["is_extended"])
            elif expected_session == "regular_hours":
                self.assertTrue(cal_res["open"])
                self.assertFalse(cal_res["is_extended"])
            else:  # extended_hours or all_day_hours
                self.assertTrue(cal_res["open"])
                self.assertTrue(cal_res["is_extended"])

            # 4. Test is_market_in_weekend_recess
            in_recess = is_market_in_weekend_recess(dt)
            self.assertEqual(in_recess, (expected_session == "weekend_recess"))

            session_counts[expected_session] += 1

        # Assert total hours match expected weekly distribution
        # Weekend recess: Fri 20:00 to Sun 20:00 = 4h (Fri) + 24h (Sat) + 20h (Sun) = 48 hours
        self.assertEqual(session_counts["weekend_recess"], 48)
        # Regular hours: Mon-Fri 6.5h daily = 32.5h (with hourly samples, 9:00 is extended, 10-15 = 6h * 5 days = 30h)
        self.assertEqual(session_counts["regular_hours"], 30)
        # Extended hours: Mon-Fri pre (7,8) = 2h + 9 (part) + post (16,17,18,19) = 4h -> 7h * 5 = 35h
        self.assertEqual(session_counts["extended_hours"], 35)
        # ATS all_day_hours: (0-6 = 7h + 20-23 = 4h) * 4 (Mon-Thu) + 7h (Fri) + 4h (Sun 20-23) = 44 + 7 + 4 = 55h
        self.assertEqual(session_counts["all_day_hours"], 55)
        self.assertEqual(sum(session_counts.values()), 168)

    def test_exact_second_boundary_transitions(self):
        """
        Verify exact sub-minute transitions:
        - Friday 19:59:59 (extended) -> 20:00:00 (weekend recess)
        - Sunday 19:59:59 (weekend recess) -> 20:00:00 (ATS reopen)
        - Monday 06:59:59 (ATS) -> 07:00:00 (pre-market)
        - Monday 09:29:59 (pre-market) -> 09:30:00 (regular)
        - Monday 15:59:59 (regular) -> 16:00:00 (post-market)
        - Monday 19:59:59 (post-market) -> 20:00:00 (ATS overnight)
        """
        boundaries = [
            # (Test datetime, expected executor session, expected calendar session, expected open)
            (datetime(2026, 10, 23, 19, 59, 59, tzinfo=NY), "extended_hours", "extended_hours", True),
            (datetime(2026, 10, 23, 20, 0, 0, tzinfo=NY), "weekend_recess", "weekend_recess", False),
            (datetime(2026, 10, 23, 20, 0, 1, tzinfo=NY), "weekend_recess", "weekend_recess", False),

            (datetime(2026, 10, 25, 19, 59, 59, tzinfo=NY), "weekend_recess", "weekend_recess", False),
            (datetime(2026, 10, 25, 20, 0, 0, tzinfo=NY), "all_day_hours", "all_day_hours", True),
            (datetime(2026, 10, 25, 20, 0, 1, tzinfo=NY), "all_day_hours", "all_day_hours", True),

            (datetime(2026, 10, 19, 6, 59, 59, tzinfo=NY), "all_day_hours", "all_day_hours", True),
            (datetime(2026, 10, 19, 7, 0, 0, tzinfo=NY), "extended_hours", "extended_hours", True),

            (datetime(2026, 10, 19, 9, 29, 59, tzinfo=NY), "extended_hours", "extended_hours", True),
            (datetime(2026, 10, 19, 9, 30, 0, tzinfo=NY), "regular_hours", "regular_hours", True),

            (datetime(2026, 10, 19, 15, 59, 59, tzinfo=NY), "regular_hours", "regular_hours", True),
            (datetime(2026, 10, 19, 16, 0, 0, tzinfo=NY), "extended_hours", "extended_hours", True),

            (datetime(2026, 10, 19, 19, 59, 59, tzinfo=NY), "extended_hours", "extended_hours", True),
            (datetime(2026, 10, 19, 20, 0, 0, tzinfo=NY), "all_day_hours", "all_day_hours", True),
        ]

        for dt, exp_exec, exp_cal, exp_open in boundaries:
            actual_exec = get_current_market_session(dt)
            cal_res = market_session(dt, include_extended=True)
            self.assertEqual(
                actual_exec, exp_exec,
                f"Boundary transition failed at {dt}: expected exec {exp_exec}, got {actual_exec}"
            )
            self.assertEqual(
                cal_res["market_hours"], exp_cal,
                f"Boundary transition failed at {dt}: expected cal {exp_cal}, got {cal_res['market_hours']}"
            )
            self.assertEqual(
                cal_res["open"], exp_open,
                f"Boundary open flag failed at {dt}: expected open={exp_open}, got {cal_res['open']}"
            )

    def test_calendar_without_extended_hours_rejects_offhours(self):
        """
        When include_extended=False, market_session must report open=False for all off-hours,
        including extended pre/post, ATS overnight, and weekend recess.
        """
        pre_market = datetime(2026, 10, 19, 8, 0, 0, tzinfo=NY)
        res_pre = market_session(pre_market, include_extended=False)
        self.assertFalse(res_pre["open"])

        post_market = datetime(2026, 10, 19, 17, 0, 0, tzinfo=NY)
        res_post = market_session(post_market, include_extended=False)
        self.assertFalse(res_post["open"])

        ats = datetime(2026, 10, 19, 22, 0, 0, tzinfo=NY)
        res_ats = market_session(ats, include_extended=False)
        self.assertFalse(res_ats["open"])

        recess = datetime(2026, 10, 24, 12, 0, 0, tzinfo=NY)
        res_recess = market_session(recess, include_extended=False)
        self.assertFalse(res_recess["open"])
        self.assertEqual(res_recess["market_hours"], "weekend_recess")

        regular = datetime(2026, 10, 19, 11, 0, 0, tzinfo=NY)
        res_reg = market_session(regular, include_extended=False)
        self.assertTrue(res_reg["open"])
        self.assertEqual(res_reg["market_hours"], "regular_hours")

    def test_timezone_naive_input_raises_valueerror(self):
        """market_session requires timezone-aware clock; naive datetime must raise ValueError."""
        naive_dt = datetime(2026, 10, 19, 10, 0, 0)
        with self.assertRaises(ValueError):
            market_session(naive_dt)


# =============================================================================
# 2. Empirically Test Whole-Share Clamping Outside Regular Hours
# =============================================================================

class TestWholeShareClampingEmpiricalChallenge(unittest.TestCase):
    """
    Empirically test whole-share integer clamping and fractional routing blocks
    outside regular market hours across Executor, ExecutionService, and Campaign.
    """

    class DummyBridge:
        def __init__(self):
            self.calls = []

        def call_tool(self, name, args):
            self.calls.append((name, dict(args)))
            if name == "review_equity_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            elif name == "place_equity_order":
                return {"structuredContent": {"data": {"order": {"id": "ord-emp-1", "state": "submitted"}}}}
            elif name == "get_equity_orders":
                return {"structuredContent": {"data": {"orders": [{"id": "ord-emp-1", "state": "confirmed", "average_price": "50.00"}]}}}
            return {}

    def test_trade_executor_clamping_in_ats_and_extended_sessions(self):
        """
        TradeExecutor must clamp mixed fractional shares (e.g. 7.42 -> 7)
        and reject/hold sub-unit fractional shares (< 1.0 -> held_for_regular_hours).
        """
        for test_session in ("extended_hours", "all_day_hours"):
            bridge = self.DummyBridge()
            executor = TradeExecutor(bridge, account_number="YOUR_RH_ACCOUNT_ID")

            # 1. Mixed fractional buy >= 1.0 share (e.g. 5.85 shares) -> clamped to 5
            with patch("engine.executor.get_current_market_session", return_value=test_session):
                quote = {"symbol": "LW", "bid_price": "50.00", "ask_price": "50.02"}
                res = executor.execute_buy("LW", 5.85, 50.02, rationale="test_clamp", quote=quote)
                self.assertEqual(res["quantity"], 5)
                # Verify payload sent to broker uses integer formatted quantity
                rev_call = [c for c in bridge.calls if c[0] == "review_equity_order"][0]
                self.assertEqual(rev_call[1]["quantity"], "5")
                self.assertEqual(rev_call[1]["type"], "limit")

            # 2. Sub-unit fractional buy < 1.0 share (e.g. 0.65 shares) -> held_for_regular_hours
            bridge.calls.clear()
            with patch("engine.executor.get_current_market_session", return_value=test_session):
                quote = {"symbol": "LW", "bid_price": "50.00", "ask_price": "50.02"}
                res = executor.execute_buy("LW", 0.65, 50.02, rationale="test_sub_unit", quote=quote)
                self.assertEqual(res["state"], "held_for_regular_hours")
                self.assertEqual(len(bridge.calls), 0)  # Zero broker calls

            # 3. Mixed fractional sell >= 1.0 share (e.g. 3.25 shares) -> clamped to 3
            bridge.calls.clear()
            with patch("engine.executor.get_current_market_session", return_value=test_session):
                quote = {"symbol": "LW", "bid_price": "50.00", "ask_price": "50.02"}
                res = executor.execute_sell("LW", 3.25, 50.00, rationale="test_clamp_sell", quote=quote)
                self.assertEqual(res["quantity"], 3)
                rev_call = [c for c in bridge.calls if c[0] == "review_equity_order"][0]
                self.assertEqual(rev_call[1]["quantity"], "3")

            # 4. Sub-unit fractional sell < 1.0 share (e.g. 0.40 shares) -> held_for_regular_hours
            bridge.calls.clear()
            with patch("engine.executor.get_current_market_session", return_value=test_session):
                quote = {"symbol": "LW", "bid_price": "50.00", "ask_price": "50.02"}
                res = executor.execute_sell("LW", 0.40, 50.00, rationale="test_sub_unit_sell", quote=quote)
                self.assertEqual(res["state"], "held_for_regular_hours")
                self.assertEqual(len(bridge.calls), 0)

    def test_execution_service_payload_fractional_outside_regular_prohibited(self):
        """
        ExecutionService.payload must raise ValueError if fractional quantity is
        attempted outside regular_hours or for opening entries.
        """
        # Fractional entry in extended hours -> ValueError
        intent_ext = OrderIntent(
            "ref-frac-ext", "YOUR_RH_ACCOUNT_ID", "equity", "LW", "buy", 2.5,
            50.0, "open", "momentum", market_hours="extended_hours"
        )
        with self.assertRaises(ValueError) as cm:
            ExecutionService.payload(intent_ext)
        self.assertIn("Fractional entry or outside-session market order prohibited", str(cm.exception))

        # Fractional entry in all_day_hours -> ValueError
        intent_ats = OrderIntent(
            "ref-frac-ats", "YOUR_RH_ACCOUNT_ID", "equity", "LW", "buy", 1.8,
            50.0, "open", "momentum", market_hours="all_day_hours"
        )
        with self.assertRaises(ValueError) as cm:
            ExecutionService.payload(intent_ats)
        self.assertIn("Fractional entry or outside-session market order prohibited", str(cm.exception))

        # Fractional open in regular hours -> ValueError (only fractional closes allowed as market orders)
        intent_reg_open = OrderIntent(
            "ref-frac-reg-open", "YOUR_RH_ACCOUNT_ID", "equity", "LW", "buy", 1.5,
            50.0, "open", "momentum", market_hours="regular_hours"
        )
        with self.assertRaises(ValueError) as cm:
            ExecutionService.payload(intent_reg_open)
        self.assertIn("Fractional entry or outside-session market order prohibited", str(cm.exception))

        # Fractional close in regular hours without explicit authorization -> ValueError (L08)
        intent_reg_close_unauth = OrderIntent(
            "ref-frac-reg-close-unauth", "YOUR_RH_ACCOUNT_ID", "equity", "LW", "sell", 1.5,
            50.0, "close", "protection", market_hours="regular_hours"
        )
        with self.assertRaises(ValueError):
            ExecutionService.payload(intent_reg_close_unauth)

        # Fractional close in regular hours WITH explicit residual authorization -> allowed as market order
        intent_reg_close = OrderIntent(
            "ref-frac-reg-close", "YOUR_RH_ACCOUNT_ID", "equity", "LW", "sell", 1.5,
            50.0, "close", "protection", market_hours="regular_hours",
            allow_fractional_market_residual=True,
        )
        p = ExecutionService.payload(intent_reg_close)
        self.assertEqual(p["type"], "market")
        self.assertEqual(p["quantity"], "1.5")
        self.assertNotIn("limit_price", p)

    def test_campaign_runner_should_trim_clamping(self):
        """
        campaign_runner.should_trim_for_liquidity must clamp target_shares to integer
        floor during extended_hours and all_day_hours.
        """
        harvest_signal = {
            "action": "APPROACHING_TARGET",
            "current_price": 50.0,
            "target_trim_shares": 3.75,
            "shares": 10.0
        }
        position = {"shares": 10.0, "avg_cost": 45.0, "current_price": 50.0}

        # In all_day_hours: 3.75 clamped to 3.0
        trim_res_ats = should_trim_for_liquidity("LW", 100.0, harvest_signal, position=position, session="all_day_hours")
        self.assertTrue(trim_res_ats.should_trim)
        self.assertEqual(trim_res_ats.trim_shares, 3.0)
        self.assertEqual(trim_res_ats.expected_cash, 150.0)

        # In regular_hours: retains fractional 3.75
        trim_res_reg = should_trim_for_liquidity("LW", 100.0, harvest_signal, position=position, session="regular_hours")
        self.assertTrue(trim_res_reg.should_trim)
        self.assertEqual(trim_res_reg.trim_shares, 3.75)


# =============================================================================
# 3. Empirically Test Uncrossed Spread Guards
# =============================================================================

class TestUncrossedSpreadGuardsEmpiricalChallenge(unittest.TestCase):
    """
    Empirically test uncrossed spread guards (<= $0.05 ceiling, crossed quote blocking,
    pegged limit pricing) across evaluate_spread_guard, TradeExecutor, and validate_quote.
    """

    def test_evaluate_spread_guard_exhaustive_matrix(self):
        """Test wide variety of quote conditions against evaluate_spread_guard."""
        # 1. Normal liquid quotes within $0.05
        q1 = {"bid_price": "25.00", "ask_price": "25.02"}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q1)
        self.assertTrue(ok)
        self.assertEqual(spread, 0.02)

        # 2. Exact $0.05 threshold
        q2 = {"bid_price": "100.00", "ask_price": "100.05"}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q2)
        self.assertTrue(ok)
        self.assertEqual(spread, 0.05)

        # 3. Spread exceeding $0.05 ($0.06)
        q3 = {"bid_price": "50.00", "ask_price": "50.06"}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q3)
        self.assertFalse(ok)
        self.assertIn("Spread guard exceeded", reason)
        self.assertIn("0.06", reason)

        # 4. Micro-penny excess ($0.051)
        q4 = {"bid_price": "10.00", "ask_price": "10.051"}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q4)
        self.assertFalse(ok)
        self.assertIn("Spread guard exceeded", reason)

        # 5. Crossed market: bid > ask
        q5 = {"bid_price": "25.10", "ask_price": "25.00"}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q5)
        self.assertFalse(ok)
        self.assertIn("Crossed market", reason)

        # 6. Zero or negative prices
        q6 = {"bid_price": "0.00", "ask_price": "25.00"}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q6)
        self.assertFalse(ok)
        self.assertIn("Illiquid quote", reason)

        q7 = {"bid_price": "-1.00", "ask_price": "25.00"}
        ok, reason, bid, ask, spread = evaluate_spread_guard(q7)
        self.assertFalse(ok)
        self.assertIn("Illiquid quote", reason)

    def test_trade_executor_spread_guard_blocks_and_pegging(self):
        """
        TradeExecutor must block wide spreads and crossed quotes outside regular hours,
        and peg limit prices to uncrossed boundary.
        """
        bridge = TestWholeShareClampingEmpiricalChallenge.DummyBridge()
        executor = TradeExecutor(bridge, account_number="YOUR_RH_ACCOUNT_ID")

        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            # A. Wide spread > $0.05 blocks buy
            q_wide = {"bid_price": "50.00", "ask_price": "50.12"}
            res_wide_buy = executor.execute_buy("LW", 5, 50.12, quote=q_wide)
            self.assertEqual(res_wide_buy["state"], "blocked")
            self.assertIn("Spread guard exceeded", res_wide_buy["reason"])

            # B. Crossed market blocks sell
            q_crossed = {"bid_price": "50.10", "ask_price": "50.00"}
            res_crossed_sell = executor.execute_sell("LW", 5, 50.00, quote=q_crossed)
            self.assertEqual(res_crossed_sell["state"], "blocked")
            self.assertIn("Crossed or invalid quote", res_crossed_sell["reason"])

            # C. Valid quote pegs buy limit <= ask
            bridge.calls.clear()
            q_valid = {"bid_price": "50.00", "ask_price": "50.03"}
            # Attempt aggressive buy with target 50.10 -> clamped to ask 50.03
            res_pegged_buy = executor.execute_buy("LW", 2, 50.10, quote=q_valid)
            self.assertEqual(res_pegged_buy["state"], "confirmed")
            rev_call = [c for c in bridge.calls if c[0] == "review_equity_order"][0]
            self.assertEqual(rev_call[1]["limit_price"], "50.03")

            # D. Valid quote pegs sell limit >= bid
            bridge.calls.clear()
            # Attempt aggressive sell with target 49.90 -> clamped to bid 50.00
            res_pegged_sell = executor.execute_sell("LW", 2, 49.90, quote=q_valid)
            self.assertEqual(res_pegged_sell["state"], "confirmed")
            rev_call = [c for c in bridge.calls if c[0] == "review_equity_order"][0]
            self.assertEqual(rev_call[1]["limit_price"], "50.00")

    def test_validate_quote_offhours_spread_guard(self):
        """
        trading_control.risk.validate_quote must enforce <= $0.05 spread guard
        when allow_offhours=True.
        """
        now = datetime.now(timezone.utc)
        base_q = {
            "source": "robinhood",
            "synthetic": False,
            "observed_at": now.isoformat(),
            "received_at": now.isoformat(),
        }

        # Wide offhours quote
        q_wide = dict(base_q, bid="50.00", ask="50.08")
        err = validate_quote(q_wide, max_age=10, now=now, allow_offhours=True)
        self.assertEqual(err, "Spread guard exceeded: off-hours spread exceeds $0.05")

        # Crossed quote
        q_crossed = dict(base_q, bid="50.10", ask="50.00")
        err_crossed = validate_quote(q_crossed, max_age=10, now=now, allow_offhours=True)
        self.assertEqual(err_crossed, "Invalid or crossed bid/ask")

        # Compliant tight quote
        q_ok = dict(base_q, bid="50.00", ask="50.04")
        err_ok = validate_quote(q_ok, max_age=10, now=now, allow_offhours=True)
        self.assertEqual(err_ok, "")


# =============================================================================
# 4. Empirically Test Options 0-DTE 3:00 PM ET Defense Cutoff & Regular Gating
# =============================================================================

class TestOptionsDefenseAndGatingEmpiricalChallenge(unittest.TestCase):
    """
    Empirically test:
    - options_live_runner.is_regular_market_hours DST safety & boundaries
    - 0-DTE 3:00 PM ET defense cutoff in options_campaign_bridge
    - Options schedule gating in Controller.monitor_options
    """

    def test_is_regular_market_hours_exact_boundaries(self):
        """Verify 9:30 AM - 4:00 PM ET regular hours boundary conditions."""
        # 1. Weekday 9:29:59 ET -> False
        dt_pre = datetime(2026, 10, 21, 9, 29, 59, tzinfo=NY)
        self.assertFalse(is_regular_market_hours(dt_pre))

        # 2. Weekday 9:30:00 ET -> True
        dt_open = datetime(2026, 10, 21, 9, 30, 0, tzinfo=NY)
        self.assertTrue(is_regular_market_hours(dt_open))

        # 3. Weekday 15:59:59 ET -> True
        dt_close_sec = datetime(2026, 10, 21, 15, 59, 59, tzinfo=NY)
        self.assertTrue(is_regular_market_hours(dt_close_sec))

        # 4. Weekday 16:00:00 ET -> False
        dt_after = datetime(2026, 10, 21, 16, 0, 0, tzinfo=NY)
        self.assertFalse(is_regular_market_hours(dt_after))

        # 5. Weekend Saturday/Sunday at 11:00 AM -> False
        sat = datetime(2026, 10, 24, 11, 0, 0, tzinfo=NY)
        self.assertFalse(is_regular_market_hours(sat))
        sun = datetime(2026, 10, 25, 11, 0, 0, tzinfo=NY)
        self.assertFalse(is_regular_market_hours(sun))

        # 6. DST Safety: Test standard time (EST, UTC-5, Jan 2026)
        jan_open = datetime(2026, 1, 14, 9, 30, 0, tzinfo=NY)
        self.assertTrue(is_regular_market_hours(jan_open))
        # Equivalent UTC time: 14:30 UTC
        jan_open_utc = datetime(2026, 1, 14, 14, 30, 0, tzinfo=timezone.utc)
        self.assertTrue(is_regular_market_hours(jan_open_utc))

    def test_options_bridge_0dte_3pm_cutoff_precision(self):
        """
        Test Level2OptionsCampaignBridge.run_expiration_defense cutoff at exactly 15:00 ET:
        - 14:59:59 -> idle ([])
        - 15:00:00 -> triggers liquidation for 0-DTE positions with 0.95 * mark
        - Positive DTE positions (> 0) -> untouched
        """
        bridge = Level2OptionsCampaignBridge(db_path=":memory:")

        calls = []
        def fake_broker(tool_name, params):
            calls.append((tool_name, dict(params)))
            if tool_name == "review_option_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            return {"structuredContent": {"data": {"order": {"id": "ord-opt-1", "state": "confirmed"}}}}

        zero_dte_positions = [
            {
                "contract_id": "cid-0dte-call",
                "symbol": "SOFI",
                "quantity": 2,
                "current_mark": 1.50,
                "dte": 0
            }
        ]

        # 1. At 14:59:59 ET -> Must return []
        dt_before = datetime(2026, 10, 21, 14, 59, 59, tzinfo=NY)
        actions_before = bridge.run_expiration_defense(
            current_dt=dt_before,
            broker_tool_caller=fake_broker,
            open_positions=zero_dte_positions
        )
        self.assertEqual(actions_before, [])
        self.assertEqual(len(calls), 0)

        # Float representation: 14.9999 -> Must return []
        actions_dec = bridge.run_expiration_defense(
            current_dt=14.9999,
            broker_tool_caller=fake_broker,
            open_positions=zero_dte_positions
        )
        self.assertEqual(actions_dec, [])

        # 2. At 15:00:00 ET -> Must trigger liquidation
        dt_cutoff = datetime(2026, 10, 21, 15, 0, 0, tzinfo=NY)
        actions_cutoff = bridge.run_expiration_defense(
            current_dt=dt_cutoff,
            broker_tool_caller=fake_broker,
            open_positions=zero_dte_positions
        )
        self.assertEqual(len(actions_cutoff), 1)
        self.assertEqual(actions_cutoff[0]["action"], "closeout")
        self.assertIn("Expiration Defense", actions_cutoff[0]["reason"])
        self.assertAlmostEqual(actions_cutoff[0]["price"], 1.42, places=2)  # round(1.50 * 0.95, 2) = 1.42

        # 3. Positive DTE position (DTE=5) at 15:15 ET -> Ignored
        calls.clear()
        positive_dte_positions = [
            {
                "contract_id": "cid-5dte-call",
                "symbol": "SOFI",
                "quantity": 1,
                "current_mark": 2.00,
                "dte": 5
            }
        ]
        dt_after = datetime(2026, 10, 21, 15, 15, 0, tzinfo=NY)
        actions_pos_dte = bridge.run_expiration_defense(
            current_dt=dt_after,
            broker_tool_caller=fake_broker,
            open_positions=positive_dte_positions
        )
        self.assertEqual(actions_pos_dte, [])
        self.assertEqual(len(calls), 0)

    def test_service_monitor_options_regular_hours_gate_and_defense(self):
        """
        trading_control.service.Controller.monitor_options must:
        - Return [] immediately during extended or off-hours sessions
        - During regular hours inside 1 hour of close (15:00 - 16:00 ET):
          trigger 0-DTE expiration defense at 0.95 * mark with direction='credit'
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = tempfile.Path(tmpdir) if hasattr(tempfile, "Path") else None
            from pathlib import Path
            tmp_root = Path(tmpdir)
            (tmp_root / "database").mkdir(parents=True, exist_ok=True)
            (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg_src = Path(REPO_ROOT, "trading_control", "config.json").read_text(encoding="utf-8-sig")
            (tmp_root / "trading_control" / "config.json").write_text(cfg_src, encoding="utf-8")

            ctrl = Controller(tmp_root)
            submitted_intents = []

            class StubBroker:
                def call(self, name, args):
                    if name == "get_option_quotes":
                        return {
                            "results": [{
                                "quote": {
                                    "instrument_id": "cid-exp-opt",
                                    "bid_price": "2.00",
                                    "ask_price": "2.04",
                                    "delta": "0.50",
                                    "updated_at": utcnow(),
                                }
                            }]
                        }
                    return {}

            class StubExecutor:
                def submit(self, intent, account):
                    submitted_intents.append(intent)
                    return {"state": "confirmed", "id": "ord-exp-opt-1"}

            ctrl.broker = StubBroker()
            ctrl.executor = StubExecutor()

            today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            account = {
                "option_positions": {
                    "cid-exp-opt": {
                        "quantity": 1.0,
                        "side": "long",
                        "symbol": "LW",
                        "average_premium": 2.00,
                        "multiplier": 100.0,
                        "expiration_date": today_str,
                    }
                }
            }

            # 1. Extended hours session -> returns []
            ext_session = {
                "open": True,
                "is_extended": True,
                "market_hours": "extended_hours",
                "session": today_str,
                "close": (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat(),
            }
            props_ext = ctrl.monitor_options(account, ext_session)
            self.assertEqual(props_ext, [])
            self.assertEqual(len(submitted_intents), 0)

            # 2. Regular hours outside 1h of close (close in 3 hours) -> no expiration trigger
            reg_session_early = {
                "open": True,
                "is_extended": False,
                "market_hours": "regular_hours",
                "session": today_str,
                "close": (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat(),
            }
            props_early = ctrl.monitor_options(account, reg_session_early)
            # PnL is 0% (2.00 avg, 2.00 bid) -> no profit or stop or expiration
            self.assertEqual(props_early, [])
            self.assertEqual(len(submitted_intents), 0)

            # 3. Regular hours within 1h of close (close in 30 mins) -> triggers expiration defense
            reg_session_exp = {
                "open": True,
                "is_extended": False,
                "market_hours": "regular_hours",
                "session": today_str,
                "close": (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat(),
            }
            props_exp = ctrl.monitor_options(account, reg_session_exp)
            self.assertEqual(len(props_exp), 1)
            self.assertEqual(props_exp[0]["reason"], "expiration")
            self.assertEqual(len(submitted_intents), 1)
            intent = submitted_intents[0]
            self.assertEqual(intent.side, "sell")
            self.assertEqual(intent.direction, "credit")
            self.assertAlmostEqual(intent.limit_price, 1.90, places=2)  # round(2.00 * 0.95, 2)


    def test_daylight_saving_transitions(self):
        """
        Verify calendar session correctness during DST transitions:
        - Fall-Back (Standard Time transition, first Sunday in November): EST (UTC-5)
        - Spring-Forward (Daylight Time transition, second Sunday in March): EDT (UTC-4)
        """
        # Fall-Back 2026: Sunday Nov 1, 2026. At 21:00 EST (after 20:00 EST reopening) -> all_day_hours
        dt_fall_reopen = datetime(2026, 11, 1, 21, 0, 0, tzinfo=NY)
        self.assertEqual(get_current_market_session(dt_fall_reopen), "all_day_hours")
        cal_fall = market_session(dt_fall_reopen, include_extended=True)
        self.assertEqual(cal_fall["market_hours"], "all_day_hours")
        self.assertTrue(cal_fall["open"])

        # Spring-Forward 2026: Monday Mar 9, 2026 at 10:00 EDT -> regular_hours
        dt_spring_reg = datetime(2026, 3, 9, 10, 0, 0, tzinfo=NY)
        self.assertEqual(get_current_market_session(dt_spring_reg), "regular_hours")
        cal_spring = market_session(dt_spring_reg, include_extended=True)
        self.assertEqual(cal_spring["market_hours"], "regular_hours")
        self.assertTrue(cal_spring["open"])

    def test_recess_duration_exact_48_hours(self):
        """Verify weekend recess interval is exactly 48 hours: Friday 20:00 ET to Sunday 20:00 ET."""
        fri_20 = datetime(2026, 10, 23, 20, 0, 0, tzinfo=NY)
        sun_20 = datetime(2026, 10, 25, 20, 0, 0, tzinfo=NY)
        self.assertEqual((sun_20 - fri_20).total_seconds(), 48 * 3600)
        self.assertTrue(is_market_in_weekend_recess(fri_20))
        self.assertFalse(is_market_in_weekend_recess(sun_20))

    def test_executor_boundary_fractions(self):
        """Test boundary fractions: 0.99 held, 1.05 clamped to 1 integer share."""
        bridge = TestWholeShareClampingEmpiricalChallenge.DummyBridge()
        executor = TradeExecutor(bridge, account_number="YOUR_RH_ACCOUNT_ID")
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            q = {"bid_price": "10.00", "ask_price": "10.02"}
            # 0.99 -> fractional sub-unit held for regular hours
            res_sub = executor.execute_buy("LW", 0.99, 10.02, quote=q)
            self.assertEqual(res_sub["state"], "held_for_regular_hours")

            # 1.05 -> mixed fractional clamped to 1
            res_one = executor.execute_buy("LW", 1.05, 10.02, quote=q)
            self.assertEqual(res_one["quantity"], 1)
            self.assertEqual(res_one["state"], "confirmed")

    def test_calculate_uncrossed_limit_price_comprehensive(self):
        """Test calculate_uncrossed_limit_price helper under buy, sell, pegged, and unpegged regimes."""
        # 1. Buy: clamp <= ask
        px_buy_clamped = calculate_uncrossed_limit_price(bid=10.00, ask=10.04, side="buy", target_price=10.10)
        self.assertEqual(px_buy_clamped, 10.04)

        px_buy_lower = calculate_uncrossed_limit_price(bid=10.00, ask=10.04, side="buy", target_price=10.02)
        self.assertEqual(px_buy_lower, 10.02)

        # 2. Sell: clamp >= bid
        px_sell_clamped = calculate_uncrossed_limit_price(bid=10.00, ask=10.04, side="sell", target_price=9.95)
        self.assertEqual(px_sell_clamped, 10.00)

        px_sell_higher = calculate_uncrossed_limit_price(bid=10.00, ask=10.04, side="sell", target_price=10.03)
        self.assertEqual(px_sell_higher, 10.03)

        # 3. Target price omitted -> midpoint
        px_mid = calculate_uncrossed_limit_price(bid=10.00, ask=10.04, side="buy", target_price=None)
        self.assertEqual(px_mid, 10.02)

    def test_options_0dte_defense_penny_floor(self):
        """0-DTE defense price round(0.01 * 0.95, 2) must not drop to 0.00, strictly floor at $0.01."""
        bridge = Level2OptionsCampaignBridge(db_path=":memory:")
        penny_positions = [{
            "contract_id": "cid-penny",
            "symbol": "SOFI",
            "quantity": 1,
            "current_mark": 0.01,
            "dte": 0
        }]
        calls = []
        def fake_broker(tool_name, params):
            calls.append((tool_name, dict(params)))
            if tool_name == "review_option_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            return {"structuredContent": {"data": {"order": {"id": "ord-penny-1", "state": "confirmed"}}}}

        actions = bridge.run_expiration_defense(
            current_dt=15.00,
            broker_tool_caller=fake_broker,
            open_positions=penny_positions
        )
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["price"], 0.01)


if __name__ == "__main__":
    unittest.main()

