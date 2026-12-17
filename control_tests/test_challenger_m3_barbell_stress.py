"""
Adversarial Stress Test Suite: Milestone 3 Barbell Treasury & Tenor Corridors
File: control_tests/test_challenger_m3_barbell_stress.py

Empirical stress testing of:
1. Treasury Barbell Cash Floor: varied NAV ($1k to $100k), boundary cash at floor + 0.01, floor, floor - 0.01.
2. Credit vs Debit: credit orders bringing in cash do not falsely trigger cash floor breach.
3. Active Options Pool Cap: 70% of NAV boundary at 0.69*NAV, 0.70*NAV, 0.71*NAV, plus float precision edge cases.
4. Per-Trade Risk Ceiling: 12% of NAV boundary at 0.119*NAV, 0.120*NAV, 0.121*NAV across scales.
5. Tenor Corridor Sweep: DTE 0 to 60 boundary verification:
   - DTE 0..4: strictly prohibited ("contracts <= 4 DTE are strictly prohibited from entry")
   - DTE 5..6: rejected ("outside 7-35 DTE corridor")
   - DTE 7..35: permitted
   - DTE 36..60: rejected ("outside 7-35 DTE corridor")
6. RiskManager Integration: full pipeline Greek admission gate enforcement.
"""

import json
import math
import os
import sys
import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from trading_control.types import OrderIntent, RiskDecision
from trading_control.portfolio_greeks import PortfolioGreekEngine, calculate_cvar_kelly_sizing
from trading_control.risk import RiskManager


def _make_dummy_quote(symbol="SPY", dte=14, delta=0.05, theta=-0.01, spot=20.0, limit_price=1.50, now=None):
    now_dt = now or datetime.now(timezone.utc)
    obs_iso = (now_dt - timedelta(seconds=2)).isoformat()
    return {
        "symbol": symbol,
        "dte": dte,
        "delta": delta,
        "delta_usd": 100.0,
        "theta": theta,
        "spot": spot,
        "bid": round(max(0.01, limit_price - 0.02), 2),
        "ask": round(limit_price + 0.02, 2),
        "last_trade_price": limit_price,
        "timestamp": obs_iso,
        "created_at": obs_iso,
        "observed_at": obs_iso,
        "received_at": obs_iso,
        "source": "robinhood",
        "synthetic": False,
        "option_type": "call",
        "instrument_id": f"opt_{symbol}_{dte}",
    }


def _make_intent(
    ref_id="stress_intent",
    account_number="YOUR_RH_ACCOUNT_ID",
    symbol="SPY",
    side="buy",
    direction="debit",
    quantity=1,
    limit_price=1.50,
    planned_loss=150.0,
    dte=14,
    delta=0.05,
    theta=-0.01,
    theme="broad",
    effect="open",
    strategy_id="l2_long_call",
    quote=None,
    legs=None,
    now=None,
):
    now_dt = now or datetime.now(timezone.utc)
    obs_iso = (now_dt - timedelta(seconds=2)).isoformat()
    if quote is None:
        quote = _make_dummy_quote(symbol=symbol, dte=dte, delta=delta, theta=theta, limit_price=limit_price, now=now_dt)
    if legs is None:
        legs = (
            {
                "option_id": quote.get("instrument_id", f"opt_{symbol}_{dte}"),
                "side": side,
                "position_effect": effect,
                "ratio_quantity": 1,
                "option_type": quote.get("option_type", "call"),
            },
        )
    return OrderIntent(
        ref_id=ref_id,
        account_number=account_number,
        asset="option",
        symbol=symbol,
        side=side,
        quantity=quantity,
        limit_price=limit_price,
        effect=effect,
        strategy_id=strategy_id,
        planned_loss=planned_loss,
        direction=direction,
        theme=theme,
        quote=quote,
        legs=legs,
        model_version="pilot_v1",
        generated_at=obs_iso,
        expires_at=(now_dt + timedelta(seconds=300)).isoformat(),
        expected_net_profit=50.0,
    )


class TestTreasuryBarbellCashFloorStress(unittest.TestCase):
    """
    Stress-test the Treasury Barbell Untouchable Cash Floor: max($1,000, 0.30 * NAV).
    Tests across scales from $1,000 to $100,000 with boundary testing at floor + 0.01, floor, floor - 0.01.
    """

    def setUp(self):
        self.engine = PortfolioGreekEngine()

    def test_varied_nav_scales_floor_formula(self):
        """Verify floor formula max($1,000, 0.30 * NAV) across scales from $1,000 to $100,000."""
        scales = [
            (1000.0, 1000.0),       # 0.30*1000 = 300 <= 1000 -> 1000
            (2000.0, 1000.0),       # 0.30*2000 = 600 <= 1000 -> 1000
            (3000.0, 1000.0),       # 0.30*3000 = 900 <= 1000 -> 1000
            (3333.33, 1000.0),      # 0.30*3333.33 = 999.999 <= 1000 -> 1000
            (3474.0, 1042.20),      # Standard test portfolio NAV
            (5000.0, 1500.0),       # 0.30*5000 = 1500
            (10000.0, 3000.0),      # 0.30*10000 = 3000
            (25000.0, 7500.0),      # 0.30*25000 = 7500
            (50000.0, 15000.0),     # 0.30*50000 = 15000
            (100000.0, 30000.0),    # 0.30*100000 = 30000
        ]

        for nav, expected_floor in scales:
            with self.subTest(nav=nav):
                floor = max(self.engine.cash_floor_usd, self.engine.cash_floor_fraction * nav)
                self.assertAlmostEqual(floor, expected_floor, places=2)

    def test_remaining_cash_exact_boundary_sweep(self):
        """
        At each NAV scale ($1k to $100k), verify:
        - remaining cash at floor + 0.01 passes
        - remaining cash at floor passes
        - remaining cash at floor - 0.01 fails with 'Breaches untouchable cash floor'
        """
        nav_values = [1000.0, 2000.0, 3333.33, 3474.0, 5000.0, 10000.0, 25000.0, 50000.0, 100000.0]
        cost = 100.0  # limit_price = 1.00, qty = 1

        for nav in nav_values:
            floor = max(1000.0, 0.30 * nav)
            greeks = {"daily_theta_usd": -1.0, "current_options_val": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}

            intent = _make_intent(limit_price=1.00, quantity=1, planned_loss=cost, direction="debit")

            # 1. remaining cash = floor + 0.01 -> cash = floor + cost + 0.01
            acct_plus = {"equity": nav, "cash": floor + cost + 0.01, "option_positions": {}}
            ok_plus, reason_plus, _ = self.engine.evaluate_greek_admission(greeks, intent, acct_plus)
            self.assertTrue(ok_plus, f"Failed at nav={nav} with remaining cash = floor + 0.01: {reason_plus}")

            # 2. remaining cash = floor -> cash = floor + cost
            acct_exact = {"equity": nav, "cash": floor + cost, "option_positions": {}}
            ok_exact, reason_exact, _ = self.engine.evaluate_greek_admission(greeks, intent, acct_exact)
            self.assertTrue(ok_exact, f"Failed at nav={nav} with remaining cash = floor: {reason_exact}")

            # 3. remaining cash = floor - 0.01 -> cash = floor + cost - 0.01
            acct_minus = {"equity": nav, "cash": floor + cost - 0.01, "option_positions": {}}
            ok_minus, reason_minus, _ = self.engine.evaluate_greek_admission(greeks, intent, acct_minus)
            self.assertFalse(ok_minus, f"Should have failed at nav={nav} with remaining cash = floor - 0.01")
            self.assertIn("Breaches untouchable cash floor", reason_minus)

    def test_zero_cost_cash_boundary(self):
        """Verify boundary behavior when trade cost is zero (e.g. limit_price = 0)."""
        nav = 3474.0
        floor = max(1000.0, 0.30 * nav)
        greeks = {"daily_theta_usd": 0.0, "current_options_val": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}
        intent = _make_intent(limit_price=0.0, quantity=1, planned_loss=0.0, direction="debit")

        # cash = floor + 0.01
        ok_plus, _, _ = self.engine.evaluate_greek_admission(greeks, intent, {"equity": nav, "cash": floor + 0.01})
        self.assertTrue(ok_plus)

        # cash = floor
        ok_exact, _, _ = self.engine.evaluate_greek_admission(greeks, intent, {"equity": nav, "cash": floor})
        self.assertTrue(ok_exact)

        # cash = floor - 0.01
        ok_minus, reason, _ = self.engine.evaluate_greek_admission(greeks, intent, {"equity": nav, "cash": floor - 0.01})
        self.assertFalse(ok_minus)
        self.assertIn("Breaches untouchable cash floor", reason)

    def test_buying_power_fallback_when_cash_omitted(self):
        """When 'cash' key is omitted, engine gracefully falls back to 'buying_power'."""
        nav = 3474.0
        floor = 1042.20
        greeks = {"daily_theta_usd": 0.0, "current_options_val": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}
        intent = _make_intent(limit_price=1.00, quantity=1, planned_loss=100.0, direction="debit")

        # buying_power = floor + 100.00 -> remaining = floor -> passes
        ok_pass, _, _ = self.engine.evaluate_greek_admission(greeks, intent, {"equity": nav, "buying_power": floor + 100.0})
        self.assertTrue(ok_pass)

        # buying_power = floor + 99.99 -> remaining = floor - 0.01 -> fails
        ok_fail, reason, _ = self.engine.evaluate_greek_admission(greeks, intent, {"equity": nav, "buying_power": floor + 99.99})
        self.assertFalse(ok_fail)
        self.assertIn("Breaches untouchable cash floor", reason)


class TestCreditVsDebitFloorStress(unittest.TestCase):
    """
    Stress-test credit vs debit order handling in cash floor evaluation.
    Credit orders bring in premium / cash and must NOT falsely fail the cash floor check.
    """

    def setUp(self):
        self.engine = PortfolioGreekEngine()

    def test_credit_order_passes_when_cash_equals_floor(self):
        """
        When cash is exactly at floor ($1,042.20), any debit order fails,
        but a credit order (which has cost = 0.0) must pass without falsely failing cash floor.
        """
        nav = 3474.0
        floor = max(1000.0, 0.30 * nav)  # 1042.20
        account = {"equity": nav, "cash": floor, "option_positions": {}}
        greeks = {"daily_theta_usd": 0.0, "current_options_val": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}

        # Credit order with limit_price = 2.00 ($200 premium brought in)
        credit_intent = _make_intent(
            limit_price=2.00,
            quantity=1,
            direction="credit",
            side="sell",
            planned_loss=150.0,
            strategy_id="l2_cash_secured_put",
        )
        ok_credit, reason_credit, _ = self.engine.evaluate_greek_admission(greeks, credit_intent, account)
        self.assertTrue(ok_credit, f"Credit order falsely rejected: {reason_credit}")

        # Debit order with identical limit_price = 2.00 ($200 cash outlay)
        debit_intent = _make_intent(
            limit_price=2.00,
            quantity=1,
            direction="debit",
            side="buy",
            planned_loss=200.0,
            strategy_id="l2_long_call",
        )
        ok_debit, reason_debit, _ = self.engine.evaluate_greek_admission(greeks, debit_intent, account)
        self.assertFalse(ok_debit, "Debit order should have failed cash floor")
        self.assertIn("Breaches untouchable cash floor", reason_debit)

    def test_large_credit_premium_does_not_deplete_cash(self):
        """Even with very large credit premium ($1,000 credit), cash floor check sees cost = 0."""
        nav = 10000.0
        floor = 3000.0
        account = {"equity": nav, "cash": floor, "option_positions": {}}
        greeks = {"daily_theta_usd": 0.0, "current_options_val": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}

        credit_intent = _make_intent(
            limit_price=10.00,
            quantity=1,
            direction="credit",
            side="sell",
            planned_loss=500.0,  # 5% NAV risk, within 12% ceiling
            strategy_id="l3_verticalcreditspread",
        )
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, credit_intent, account)
        self.assertTrue(ok, f"Credit order falsely failed: {reason}")

    def test_credit_order_still_enforces_risk_ceiling(self):
        """
        While credit orders bypass cash outlay (cost = 0), they MUST still enforce
        the per-trade risk ceiling (12% NAV) via planned_loss.
        """
        nav = 3474.0
        floor = 1042.20
        max_risk = 0.12 * nav  # 416.88
        account = {"equity": nav, "cash": floor + 500.0, "option_positions": {}}
        greeks = {"daily_theta_usd": 0.0, "current_options_val": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}

        # Credit order with planned_loss = 416.88 (exactly 12% NAV) -> Passes
        intent_at_cap = _make_intent(
            limit_price=1.50,
            quantity=1,
            direction="credit",
            side="sell",
            planned_loss=max_risk,
            strategy_id="l3_verticalcreditspread",
        )
        ok_cap, _, _ = self.engine.evaluate_greek_admission(greeks, intent_at_cap, account)
        self.assertTrue(ok_cap)

        # Credit order with planned_loss = 416.89 (> 12% NAV) -> Fails
        intent_over_cap = _make_intent(
            limit_price=1.50,
            quantity=1,
            direction="credit",
            side="sell",
            planned_loss=max_risk + 0.01,
            strategy_id="l3_verticalcreditspread",
        )
        ok_over, reason_over, _ = self.engine.evaluate_greek_admission(greeks, intent_over_cap, account)
        self.assertFalse(ok_over)
        self.assertIn("exceeds 12% max NAV risk ceiling", reason_over)


class TestActiveOptionsPoolCapStress(unittest.TestCase):
    """
    Stress-test the Active Options Pool Cap: strictly <= 70% of NAV.
    Tests boundary conditions at 0.69 * NAV, 0.70 * NAV, 0.71 * NAV across multiple NAV scales.
    """

    def setUp(self):
        self.engine = PortfolioGreekEngine()

    def test_active_pool_cap_scales_69_70_71(self):
        """
        Verify existing options value at 0.69*NAV passes, 0.70*NAV passes (with cost=0),
        and 0.71*NAV fails with 'Exceeds 70% active options pool allocation'.
        Cash is funded above cash floor to isolate the pool cap check.
        """
        nav_values = [1000.0, 2500.0, 5000.0, 10000.0, 50000.0, 100000.0]

        for nav in nav_values:
            with self.subTest(nav=nav):
                pool_cap = 0.70 * nav
                floor = max(1000.0, 0.30 * nav)
                greeks = {"daily_theta_usd": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}
                intent_cost_zero = _make_intent(limit_price=0.0, quantity=1, planned_loss=0.0, direction="debit")

                # 1. Existing options = 0.69 * NAV -> passes
                acct_69 = {
                    "equity": nav,
                    "cash": floor + 100.0,
                    "option_positions": {
                        "p1": {"market_value": 0.69 * nav, "quantity": 1, "delta": 0.0, "theta": 0.0}
                    }
                }
                ok_69, reason_69, _ = self.engine.evaluate_greek_admission(greeks, intent_cost_zero, acct_69)
                self.assertTrue(ok_69, f"0.69*NAV failed at nav={nav}: {reason_69}")

                # 2. Existing options = 0.70 * NAV -> passes (at exact cap with cost = 0)
                acct_70 = {
                    "equity": nav,
                    "cash": floor + 100.0,
                    "option_positions": {
                        "p1": {"market_value": 0.70 * nav, "quantity": 1, "delta": 0.0, "theta": 0.0}
                    }
                }
                ok_70, reason_70, _ = self.engine.evaluate_greek_admission(greeks, intent_cost_zero, acct_70)
                self.assertTrue(ok_70, f"0.70*NAV failed at nav={nav}: {reason_70}")

                # 3. Existing options = 0.71 * NAV -> fails
                acct_71 = {
                    "equity": nav,
                    "cash": floor + 100.0,
                    "option_positions": {
                        "p1": {"market_value": 0.71 * nav, "quantity": 1, "delta": 0.0, "theta": 0.0}
                    }
                }
                ok_71, reason_71, _ = self.engine.evaluate_greek_admission(greeks, intent_cost_zero, acct_71)
                self.assertFalse(ok_71, f"0.71*NAV should have failed at nav={nav}")
                self.assertIn("Exceeds 70% active options pool allocation", reason_71)

    def test_float_precision_edge_case_at_exact_70pct_allocation(self):
        """
        Adversarial Finding: At NAV = $3,474.00, 0.70 * 3474.0 = 2431.7999999999997 in float.
        Because active_options_pool_cap is not rounded to 2 decimals, an exact rounded positions
        value of $2,431.80 is rejected (2431.80 > 2431.7999999999997).
        """
        nav = 3474.0
        greeks = {"daily_theta_usd": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}
        intent = _make_intent(limit_price=0.0, quantity=1, planned_loss=0.0, direction="debit")

        # 1. Float representation 0.70 * nav (2431.7999999999997) -> passes
        acct_float = {"equity": nav, "cash": 1500.0, "option_positions": {"p": {"market_value": 0.70 * nav}}}
        ok_float, _, _ = self.engine.evaluate_greek_admission(greeks, intent, acct_float)
        self.assertTrue(ok_float)

        # 2. Rounded currency representation 2431.80 -> fails due to float inexactness
        acct_round = {"equity": nav, "cash": 1500.0, "option_positions": {"p": {"market_value": 2431.80}}}
        ok_round, reason_round, _ = self.engine.evaluate_greek_admission(greeks, intent, acct_round)
        # Documents the empirical behavior:
        self.assertFalse(ok_round)
        self.assertIn("Exceeds 70% active options pool allocation ($2431.80)", reason_round)

    def test_pool_cap_with_new_order_cost_boundary(self):
        """
        Verify boundary when existing options + new order cost hits or exceeds 70% NAV.
        At NAV = $10,000.00, cap is exactly $7,000.00.
        """
        nav = 10000.0
        cap = 0.70 * nav  # 7000.00 exactly in float
        existing_val = 6500.00
        remaining_capacity = cap - existing_val  # $500.00

        account = {
            "equity": nav,
            "cash": 4500.00,  # Well above cash floor $3000.00 so pool cap is isolated
            "option_positions": {
                "pos_a": {"market_value": existing_val, "quantity": 2, "cost_basis": existing_val}
            }
        }
        greeks = {"daily_theta_usd": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}

        # Order requiring exactly $500.00 (limit_price = 5.00, qty = 1 -> cost = 500.00) -> total = $7,000.00 -> Passes
        intent_exact = _make_intent(limit_price=5.00, quantity=1, planned_loss=500.0, direction="debit")
        ok_exact, _, _ = self.engine.evaluate_greek_admission(greeks, intent_exact, account)
        self.assertTrue(ok_exact)

        # Order requiring $500.01 (cost = 500.01) -> total = $7,000.01 > $7,000.00 -> Fails
        intent_over = _make_intent(limit_price=5.0001, quantity=1, planned_loss=500.01, direction="debit")
        ok_over, reason_over, _ = self.engine.evaluate_greek_admission(greeks, intent_over, account)
        self.assertFalse(ok_over)
        self.assertIn("Exceeds 70% active options pool allocation", reason_over)

    def test_positions_as_list_format(self):
        """Verify engine correctly aggregates market_value when option_positions is a list."""
        nav = 3474.0
        greeks = {"daily_theta_usd": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}
        intent = _make_intent(limit_price=1.00, quantity=1, planned_loss=100.0, direction="debit")

        # 3 positions totaling $2,400 + cost $100 = $2,500 > $2,431.80 -> Fails
        acct_list = {
            "equity": nav,
            "cash": 1200.0,
            "option_positions": [
                {"market_value": 800.0, "quantity": 1},
                {"market_value": 800.0, "quantity": 1},
                {"market_value": 800.0, "quantity": 1},
            ]
        }
        ok, reason, _ = self.engine.evaluate_greek_admission(greeks, intent, acct_list)
        self.assertFalse(ok)
        self.assertIn("Exceeds 70% active options pool allocation", reason)


class TestPerTradeRiskCeilingStress(unittest.TestCase):
    """
    Stress-test the Per-Trade Risk Ceiling: strictly <= 12% of NAV.
    Tests boundary conditions at 0.119 * NAV, 0.120 * NAV, 0.121 * NAV across scales.
    """

    def setUp(self):
        self.engine = PortfolioGreekEngine()

    def test_risk_ceiling_scales_119_120_121(self):
        """
        Verify planned loss at 0.119*NAV passes, 0.120*NAV passes, and 0.121*NAV fails
        with 'exceeds 12% max NAV risk ceiling'.
        Cash is funded above floor + trade cost to isolate risk ceiling check.
        """
        nav_values = [1000.0, 3474.0, 10000.0, 50000.0, 100000.0]

        for nav in nav_values:
            with self.subTest(nav=nav):
                floor = max(1000.0, 0.30 * nav)
                account = {"equity": nav, "cash": floor + 200.0, "option_positions": {}}
                greeks = {"daily_theta_usd": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}

                # 1. planned_loss = 0.119 * NAV -> passes
                loss_119 = round(0.119 * nav, 2)
                intent_119 = _make_intent(limit_price=0.50, quantity=1, planned_loss=loss_119, direction="debit")
                ok_119, reason_119, _ = self.engine.evaluate_greek_admission(greeks, intent_119, account)
                self.assertTrue(ok_119, f"0.119*NAV failed at nav={nav}: {reason_119}")

                # 2. planned_loss = 0.120 * NAV -> passes (exact ceiling)
                loss_120 = round(0.120 * nav, 2)
                intent_120 = _make_intent(limit_price=0.50, quantity=1, planned_loss=loss_120, direction="debit")
                ok_120, reason_120, _ = self.engine.evaluate_greek_admission(greeks, intent_120, account)
                self.assertTrue(ok_120, f"0.120*NAV failed at nav={nav}: {reason_120}")

                # 3. planned_loss = 0.121 * NAV -> fails
                loss_121 = round(0.121 * nav, 2)
                intent_121 = _make_intent(limit_price=0.50, quantity=1, planned_loss=loss_121, direction="debit")
                ok_121, reason_121, _ = self.engine.evaluate_greek_admission(greeks, intent_121, account)
                self.assertFalse(ok_121, f"0.121*NAV should have failed at nav={nav}")
                self.assertIn("exceeds 12% max NAV risk ceiling", reason_121)

    def test_exact_cent_boundary_at_standard_nav(self):
        """
        At NAV = $3,474.00, max risk = 0.12 * 3474.00 = $416.88.
        Verify:
        - $416.87 -> passes
        - $416.88 -> passes
        - $416.89 -> fails
        """
        nav = 3474.0
        account = {"equity": nav, "cash": 2000.0, "option_positions": {}}
        greeks = {"daily_theta_usd": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}

        # $416.87 -> passes
        intent_87 = _make_intent(limit_price=2.00, quantity=1, planned_loss=416.87, direction="debit")
        ok_87, _, _ = self.engine.evaluate_greek_admission(greeks, intent_87, account)
        self.assertTrue(ok_87)

        # $416.88 -> passes
        intent_88 = _make_intent(limit_price=2.00, quantity=1, planned_loss=416.88, direction="debit")
        ok_88, _, _ = self.engine.evaluate_greek_admission(greeks, intent_88, account)
        self.assertTrue(ok_88)

        # $416.89 -> fails
        intent_89 = _make_intent(limit_price=2.00, quantity=1, planned_loss=416.89, direction="debit")
        ok_89, reason_89, _ = self.engine.evaluate_greek_admission(greeks, intent_89, account)
        self.assertFalse(ok_89)
        self.assertIn("Planned loss $416.89 exceeds 12% max NAV risk ceiling ($416.88)", reason_89)

    def test_planned_loss_fallback_to_cost(self):
        """When planned_loss is None, engine falls back to cost (limit_price * 100 * qty)."""
        nav = 3474.0
        account = {"equity": nav, "cash": 2000.0, "option_positions": {}}
        greeks = {"daily_theta_usd": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}

        # limit_price = 4.16 -> cost = $416.00 <= $416.88 -> passes
        intent_pass = _make_intent(limit_price=4.16, quantity=1, planned_loss=None, direction="debit")
        ok_pass, _, _ = self.engine.evaluate_greek_admission(greeks, intent_pass, account)
        self.assertTrue(ok_pass)

        # limit_price = 4.17 -> cost = $417.00 > $416.88 -> fails
        intent_fail = _make_intent(limit_price=4.17, quantity=1, planned_loss=None, direction="debit")
        ok_fail, reason_fail, _ = self.engine.evaluate_greek_admission(greeks, intent_fail, account)
        self.assertFalse(ok_fail)
        self.assertIn("exceeds 12% max NAV risk ceiling", reason_fail)


class TestTenorCorridorBoundaryStress(unittest.TestCase):
    """
    Exhaustive sweep of the Tenor Corridor from DTE 0 to 60.
    Verifies:
    - DTE in [0, 1, 2, 3, 4]: strictly prohibited ("contracts <= 4 DTE are strictly prohibited from entry")
    - DTE in [5, 6]: rejected ("outside 7-35 DTE corridor")
    - DTE in [7..35]: permitted
    - DTE in [36..60]: rejected ("outside 7-35 DTE corridor")
    """

    def setUp(self):
        self.engine = PortfolioGreekEngine()
        self.account = {"equity": 3474.0, "cash": 2000.0, "option_positions": {}}
        self.greeks = {"daily_theta_usd": 0.0, "net_spy_beta_delta_usd": 0.0, "cluster_allocations": {}}

    def test_full_integer_sweep_0_to_60_dte(self):
        """Sweep every single integer DTE from 0 to 60 and assert precise category verdict and error reason."""
        prohibited_dtes = list(range(0, 5))    # 0, 1, 2, 3, 4
        sub_corridor_dtes = [5, 6]              # 5, 6
        permitted_dtes = list(range(7, 36))     # 7 to 35 inclusive (29 values)
        super_corridor_dtes = list(range(36, 61))  # 36 to 60 inclusive (25 values)

        # Verify partitions cover exactly 0..60
        all_dtes = prohibited_dtes + sub_corridor_dtes + permitted_dtes + super_corridor_dtes
        self.assertEqual(all_dtes, list(range(0, 61)))

        for dte in range(0, 61):
            with self.subTest(dte=dte):
                intent = _make_intent(dte=dte, limit_price=1.00, quantity=1, planned_loss=100.0, direction="debit")
                ok, reason, _ = self.engine.evaluate_greek_admission(self.greeks, intent, self.account)

                if dte in prohibited_dtes:
                    self.assertFalse(ok, f"DTE {dte} should be prohibited")
                    self.assertIn("contracts <= 4 DTE are strictly prohibited from entry", reason)
                    self.assertEqual(reason, f"DTE {dte} rejected: contracts <= 4 DTE are strictly prohibited from entry")
                elif dte in sub_corridor_dtes:
                    self.assertFalse(ok, f"DTE {dte} should be rejected as outside corridor")
                    self.assertIn("outside 7-35 DTE corridor", reason)
                    self.assertEqual(reason, f"DTE {dte} rejected: outside 7-35 DTE corridor")
                elif dte in permitted_dtes:
                    self.assertTrue(ok, f"DTE {dte} should be permitted: {reason}")
                    self.assertEqual(reason, "Greek admission passed")
                else:  # super_corridor_dtes (36..60)
                    self.assertFalse(ok, f"DTE {dte} should be rejected as outside corridor")
                    self.assertIn("outside 7-35 DTE corridor", reason)
                    self.assertEqual(reason, f"DTE {dte} rejected: outside 7-35 DTE corridor")

    def test_critical_corridor_boundary_transitions(self):
        """Pinpoint boundary transitions: 4->5, 6->7, 35->36."""
        # 4 DTE: strictly prohibited
        ok_4, r_4, _ = self.engine.evaluate_greek_admission(self.greeks, _make_intent(dte=4), self.account)
        self.assertFalse(ok_4)
        self.assertIn("contracts <= 4 DTE are strictly prohibited", r_4)

        # 5 DTE: outside corridor (NOT prohibited message)
        ok_5, r_5, _ = self.engine.evaluate_greek_admission(self.greeks, _make_intent(dte=5), self.account)
        self.assertFalse(ok_5)
        self.assertIn("outside 7-35 DTE corridor", r_5)
        self.assertNotIn("strictly prohibited", r_5)

        # 6 DTE: outside corridor
        ok_6, r_6, _ = self.engine.evaluate_greek_admission(self.greeks, _make_intent(dte=6), self.account)
        self.assertFalse(ok_6)
        self.assertIn("outside 7-35 DTE corridor", r_6)

        # 7 DTE: first permitted tenor
        ok_7, r_7, _ = self.engine.evaluate_greek_admission(self.greeks, _make_intent(dte=7), self.account)
        self.assertTrue(ok_7)

        # 35 DTE: last permitted tenor
        ok_35, r_35, _ = self.engine.evaluate_greek_admission(self.greeks, _make_intent(dte=35), self.account)
        self.assertTrue(ok_35)

        # 36 DTE: first rejected long tenor
        ok_36, r_36, _ = self.engine.evaluate_greek_admission(self.greeks, _make_intent(dte=36), self.account)
        self.assertFalse(ok_36)
        self.assertIn("outside 7-35 DTE corridor", r_36)

    def test_fractional_and_negative_dte_stress(self):
        """Stress-test non-standard DTE inputs: fractional values and negative values."""
        # Negative DTE (expired): <= 4 DTE -> prohibited
        ok_neg, r_neg, _ = self.engine.evaluate_greek_admission(self.greeks, _make_intent(dte=-1), self.account)
        self.assertFalse(ok_neg)
        self.assertIn("contracts <= 4 DTE are strictly prohibited", r_neg)

        # Fractional DTE = 4.5: > 4, but < 7 -> outside corridor
        ok_4_5, r_4_5, _ = self.engine.evaluate_greek_admission(self.greeks, _make_intent(dte=4.5), self.account)
        self.assertFalse(ok_4_5)
        self.assertIn("outside 7-35 DTE corridor", r_4_5)

        # Fractional DTE = 35.5: > 35 -> outside corridor
        ok_35_5, r_35_5, _ = self.engine.evaluate_greek_admission(self.greeks, _make_intent(dte=35.5), self.account)
        self.assertFalse(ok_35_5)
        self.assertIn("outside 7-35 DTE corridor", r_35_5)

    def test_missing_dte_defaults_to_14(self):
        """When quote omits 'dte', engine defaults to 14 DTE (in-corridor)."""
        quote_no_dte = _make_dummy_quote(dte=14)
        del quote_no_dte["dte"]
        intent = _make_intent(quote=quote_no_dte)
        ok, reason, _ = self.engine.evaluate_greek_admission(self.greeks, intent, self.account)
        self.assertTrue(ok, f"Default DTE should pass corridor: {reason}")


class TestRiskManagerBarbellIntegrationStress(unittest.TestCase):
    """
    Stress-test full end-to-end integration through RiskManager.evaluate.
    Verifies that Greek admission and barbell treasury constraints bubble up
    accurately through RiskManager decisions for opening option intents.
    """

    def setUp(self):
        with open(os.path.join(REPO_ROOT, "trading_control", "config.json")) as fp:
            self.config = json.load(fp)
        self.config["mode"] = "live"
        self.config["account_number"] = "YOUR_RH_ACCOUNT_ID"

        import tempfile
        from pathlib import Path
        from trading_control.discovery_store import DiscoveryStore
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        DiscoveryStore(Path(self._tmp_dir.name) / "discovery.db").set(
            "news_health", {"status": "healthy", "observed_at": datetime.now(timezone.utc).isoformat()}
        )

        self.ledger = MagicMock()
        self.ledger.get.return_value = None
        self.ledger.unresolved.return_value = False
        self.ledger.pending.return_value = []
        self.ledger.model.return_value = self._auth_option_model(self.config, "pilot_v1", "l2_long_call")
        self.ledger.path = Path(self._tmp_dir.name) / "control.db"

        self.risk_manager = RiskManager(self.config, self.ledger)

    def _auth_option_model(self, cfg, version="pilot_v1", strategy_id="l2_long_call"):
        from pathlib import Path
        from trading_control.ledger import Ledger
        from trading_control.cli import authorize_policy
        auth_ledger = Ledger(Path(self._tmp_dir.name) / f"auth_{version}_{abs(hash(json.dumps(cfg, sort_keys=True)))}.db")
        authorize_policy(
            auth_ledger,
            cfg,
            version=version,
            asset="option",
            strategy_id=strategy_id,
            status="production",
            reference=f"m3_barbell_{version}",
        )
        return auth_ledger.model(version)

    def _make_account(self, nav=3474.0, cash=2500.0, option_positions=None, now=None):
        now_dt = now or datetime.now(timezone.utc)
        obs_iso = (now_dt - timedelta(seconds=2)).isoformat()
        return {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "complete": True,
            "observed_at": obs_iso,
            "equity": nav,
            "buying_power": cash,
            "cash": cash,
            "positions": {},
            "option_positions": option_positions or {},
            "option_level": "option_level_2",
            "option_exposure": {},
            "theme_exposure": {},
            "options_maximum_loss": 0.0,
            "exposure_complete": True,
            "planned_risk": 0.0,
        }

    def test_risk_manager_permits_compliant_option_intent(self):
        """RiskManager.evaluate permits fully compliant option intent within all corridors."""
        now = datetime.now(timezone.utc)
        account = self._make_account(nav=3474.0, cash=2500.0, now=now)
        intent_ok = _make_intent(dte=14, limit_price=1.50, quantity=1, planned_loss=150.0, direction="debit", now=now)

        decision = self.risk_manager.evaluate(intent_ok, account, now=now)
        self.assertTrue(decision.allowed, f"Compliant intent was unexpectedly rejected: {decision.reason}")

    def test_risk_manager_rejects_cash_floor_breach(self):
        """RiskManager.evaluate rejects opening option intent that breaches cash floor."""
        now = datetime.now(timezone.utc)
        nav = 3474.0
        # Cash is $1,100. Order cost is $200 -> remaining cash is $900 < $1,042.20 -> Rejected
        account = self._make_account(nav=nav, cash=1100.0, now=now)
        intent = _make_intent(dte=14, limit_price=2.00, quantity=1, planned_loss=200.0, direction="debit", now=now)

        decision = self.risk_manager.evaluate(intent, account, now=now)
        self.assertFalse(decision.allowed)
        self.assertIn("cash floor", decision.reason.lower())

    def test_risk_manager_rejects_active_options_pool_breach(self):
        """RiskManager.evaluate rejects opening option intent exceeding 70% NAV active pool."""
        now = datetime.now(timezone.utc)
        nav = 3474.0
        account = self._make_account(
            nav=nav,
            cash=1500.0,
            option_positions={
                "opt_heavy": {"market_value": 2400.0, "quantity": 3, "cost_basis": 2400.0}
            },
            now=now
        )
        # Order adds $100 -> total $2,500 > $2,431.80 -> Rejected
        intent = _make_intent(dte=14, limit_price=1.00, quantity=1, planned_loss=100.0, direction="debit", now=now)
        decision = self.risk_manager.evaluate(intent, account, now=now)
        self.assertFalse(decision.allowed)
        self.assertIn("Exceeds 70% active options pool allocation", decision.reason)

    def test_risk_manager_rejects_per_trade_risk_ceiling_breach(self):
        """RiskManager.evaluate rejects opening option intent exceeding 12% NAV risk ceiling."""
        now = datetime.now(timezone.utc)
        nav = 3474.0
        # Relax legacy fractions so intent reaches and tests PortfolioGreekEngine 12% ceiling gate
        relaxed_config = dict(self.config, option_risk_fraction=0.20, aggregate_risk_fraction=0.25)
        self.ledger.model.return_value = self._auth_option_model(relaxed_config, "pilot_v1", "l2_long_call")
        rm = RiskManager(relaxed_config, self.ledger)
        account = self._make_account(nav=nav, cash=2500.0, now=now)
        # 12% NAV = $416.88. Planned loss = $450.00 -> Rejected by PortfolioGreekEngine
        intent = _make_intent(dte=14, limit_price=4.50, quantity=1, planned_loss=450.0, direction="debit", now=now)
        decision = rm.evaluate(intent, account, now=now)
        self.assertFalse(decision.allowed)
        self.assertIn("exceeds 12% max NAV risk ceiling", decision.reason)

    def test_risk_manager_rejects_prohibited_dte(self):
        """RiskManager.evaluate rejects DTE <= 4 with strict prohibition message."""
        now = datetime.now(timezone.utc)
        nav = 3474.0
        account = self._make_account(nav=nav, cash=2500.0, now=now)
        intent_2dte = _make_intent(dte=2, limit_price=1.00, quantity=1, planned_loss=100.0, direction="debit", now=now)

        decision = self.risk_manager.evaluate(intent_2dte, account, now=now)
        self.assertFalse(decision.allowed)
        self.assertIn("contracts <= 4 DTE are strictly prohibited from entry", decision.reason)

    def test_risk_manager_rejects_outside_corridor_dte(self):
        """RiskManager.evaluate rejects DTE 5 and DTE 45 with outside corridor message."""
        now = datetime.now(timezone.utc)
        nav = 3474.0
        account = self._make_account(nav=nav, cash=2500.0, now=now)
        # Pin a non-holiday session_date so the standard 7-35 DTE corridor is tested deterministically year-round
        account["session_date"] = "2026-11-30"

        # 5 DTE
        intent_5dte = _make_intent(dte=5, limit_price=1.00, quantity=1, planned_loss=100.0, direction="debit", now=now)
        decision_5 = self.risk_manager.evaluate(intent_5dte, account, now=now)
        self.assertFalse(decision_5.allowed)
        self.assertIn("outside 7-35 DTE corridor", decision_5.reason)

        # 45 DTE
        intent_45dte = _make_intent(dte=45, limit_price=1.00, quantity=1, planned_loss=100.0, direction="debit", now=now)
        decision_45 = self.risk_manager.evaluate(intent_45dte, account, now=now)
        self.assertFalse(decision_45.allowed)
        self.assertIn("outside 7-35 DTE corridor", decision_45.reason)


if __name__ == "__main__":
    unittest.main()
