"""
test_risk_guard.py - Comprehensive Unit Test Suite for Milestone 4 Risk Guard Engine

Covers all 7 mandatory test classes specified by spec_miner_m4_contracts:
1. TestCashCeilingEnforcement
2. TestCashSecuredPutAllocation
3. TestCoveredCallBackingAndNakedCallShield
4. TestQuarterKellySizingAndClamping
5. TestCollateralLifecycleMultiLeg
6. TestDailyDrawdownCircuitBreaker
7. TestConcurrencyAndIdempotency
"""

from __future__ import annotations

import math
import threading
import unittest
from typing import Any, Dict

from risk_guard import (
    AllocationDecision,
    BudgetExceededError,
    CollateralLockRecord,
    CollateralViolationError,
    NakedCallViolationError,
    OptionsRiskGuard,
    RiskAssertionError,
    RiskBudgetState,
    RiskGuard,
)

try:
    from rh_options_bridge import OptionOrderPayload, OrderLeg
    HAS_BRIDGE = True
except ImportError:
    HAS_BRIDGE = False


class TestCashCeilingEnforcement(unittest.TestCase):
    """Verifies the hard account-level $1,000.00 capital ceiling."""

    def setUp(self) -> None:
        self.guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)

    def test_exact_1000_ceiling_boundary(self) -> None:
        """Verify allocation of exactly $1000.00 succeeds."""
        allowed, reason = self.guard.can_allocate_csp(strike=10.0, contracts=1)
        self.assertTrue(allowed)
        self.assertEqual(reason, "Approved")

    def test_1000_ceiling_exceeded_by_one_cent(self) -> None:
        """Verify allocation of $1000.01 is rejected."""
        allowed, reason = self.guard.can_allocate_csp(strike=10.0001, contracts=1)
        # 100 * 10.0001 = 1000.01 > 1000.0
        self.assertFalse(allowed)
        self.assertIn("Insufficient", reason)

    def test_cumulative_allocations_ceiling(self) -> None:
        """Verify multiple orders cannot cumulatively exceed $1000."""
        # Order 1: CSP strike 6.0 ($600)
        res = self.guard.lock_collateral_for_order({
            "ref_id": "ord-1",
            "legs": [{"side": "sell", "position_effect": "open", "option_id": "opt-1", "ratio_quantity": 1}],
            "quantity": 1,
            "strike": 6.0,
            "strategy_type": "wheel_csp"
        })
        self.assertTrue(res)
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 600.0)
        self.assertEqual(self.guard.get_risk_budget_state()["available_cash"], 400.0)

        # Order 2: CSP strike 5.0 ($500) -> 600 + 500 = 1100 > 1000 -> REJECTED
        allowed, reason = self.guard.can_allocate_csp(strike=5.0, contracts=1)
        self.assertFalse(allowed)

        # Order 3: CSP strike 4.0 ($400) -> 600 + 400 = 1000 -> APPROVED
        allowed, reason = self.guard.can_allocate_csp(strike=4.0, contracts=1)
        self.assertTrue(allowed)

    def test_cash_balance_above_1000_clamped(self) -> None:
        """Verify initial cash balance above $1000 is clamped to max_capital."""
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1500.0)
        state = guard.get_risk_budget_state()
        self.assertEqual(state["max_capital"], 1000.0)
        self.assertEqual(state["available_cash"], 1000.0)
        self.assertEqual(state["cash_balance"], 1000.0)

    def test_assert_total_cash_risk_raises_assertion_error(self) -> None:
        """Verify assert_total_cash_risk raises RiskAssertionError on breach."""
        with self.assertRaises(RiskAssertionError):
            self.guard.assert_total_cash_risk(proposed_risk=600.0, current_committed_risk=500.0)

    def test_assert_total_cash_risk_negative_raises(self) -> None:
        """Verify negative risk raises RiskAssertionError."""
        with self.assertRaises(RiskAssertionError):
            self.guard.assert_total_cash_risk(proposed_risk=-10.0, current_committed_risk=500.0)

    def test_class_alias_conformance(self) -> None:
        """Verify RiskGuard alias behaves identically to OptionsRiskGuard."""
        alias_guard = RiskGuard(max_cash_budget=1000.0)
        self.assertIsInstance(alias_guard, OptionsRiskGuard)
        allowed, _ = alias_guard.can_allocate_csp(strike=8.0, contracts=1)
        self.assertTrue(allowed)


class TestCashSecuredPutAllocation(unittest.TestCase):
    """Verifies 100% cash backing for Cash-Secured Puts."""

    def setUp(self) -> None:
        self.guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)

    def test_csp_100_percent_cash_backing_success(self) -> None:
        """Strike $8.00 (requires $800) with $1000 available approved."""
        allowed, reason = self.guard.can_allocate_csp(strike=8.0, contracts=1)
        self.assertTrue(allowed)
        self.assertEqual(reason, "Approved")

    def test_csp_insufficient_cash_rejected(self) -> None:
        """Strike $9.00 with only $800 available rejected."""
        self.guard.locked_cash = 200.0  # available = 800.0
        allowed, reason = self.guard.can_allocate_csp(strike=9.0, contracts=1)
        self.assertFalse(allowed)
        self.assertIn("Insufficient cash", reason)

    def test_csp_multi_contract_scaling(self) -> None:
        """Multi-contract CSP requires 100 * strike * contracts."""
        # Strike $4.00, 2 contracts = $800 -> Approved
        allowed, _ = self.guard.can_allocate_csp(strike=4.0, contracts=2)
        self.assertTrue(allowed)

        # Strike $4.00, 3 contracts = $1200 -> Exceeds $1000 -> Rejected
        allowed, _ = self.guard.can_allocate_csp(strike=4.0, contracts=3)
        self.assertFalse(allowed)

    def test_csp_invalid_strike_or_contracts(self) -> None:
        """Non-positive strike or contracts rejected."""
        allowed, _ = self.guard.can_allocate_csp(strike=-5.0, contracts=1)
        self.assertFalse(allowed)
        allowed, _ = self.guard.can_allocate_csp(strike=0.0, contracts=1)
        self.assertFalse(allowed)
        allowed, _ = self.guard.can_allocate_csp(strike=8.0, contracts=0)
        self.assertFalse(allowed)
        allowed, _ = self.guard.can_allocate_csp(strike=8.0, contracts=-1)
        self.assertFalse(allowed)

    def test_uppercase_casing_normalization_csp(self) -> None:
        """Verify order with uppercase 'SELL', 'OPEN', 'PUT' is correctly processed."""
        order = {
            "ref_id": "case-csp-1",
            "symbol": "SOFI",
            "quantity": 1,
            "strike": 7.0,
            "legs": [{"side": "SELL", "position_effect": "OPEN", "option_type": "PUT", "ratio_quantity": 1}],
            "strategy_type": "wheel_csp"
        }
        self.assertTrue(self.guard.validate_order(order))
        self.assertTrue(self.guard.lock_collateral_for_order(order))
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 700.0)


class TestCoveredCallBackingAndNakedCallShield(unittest.TestCase):
    """Verifies 100-share backing per contract and complete prohibition of naked calls."""

    def setUp(self) -> None:
        self.guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)

    def test_covered_call_100_shares_success(self) -> None:
        """100 shares held and unlocked approves 1 call contract."""
        allowed, reason = self.guard.can_allocate_covered_call(symbol="SOFI", shares_held=100, contracts=1)
        self.assertTrue(allowed)
        self.assertEqual(reason, "Approved")

    def test_covered_call_insufficient_shares_rejected(self) -> None:
        """99 shares held rejects 1 call contract."""
        allowed, reason = self.guard.can_allocate_covered_call(symbol="SOFI", shares_held=99, contracts=1)
        self.assertFalse(allowed)
        self.assertIn("Insufficient shares", reason)

    def test_covered_call_already_locked_shares_rejected(self) -> None:
        """100 shares held but 100 already locked rejects additional call contract."""
        self.guard.locked_shares["SOFI"] = 100
        allowed, reason = self.guard.can_allocate_covered_call(symbol="SOFI", shares_held=100, contracts=1)
        self.assertFalse(allowed)
        self.assertIn("Insufficient shares", reason)

    def test_naked_call_assertion_error_in_validate_order(self) -> None:
        """validate_order raises NakedCallViolationError on naked call."""
        naked_call_order = {
            "legs": [{"side": "sell", "position_effect": "open", "option_type": "call", "ratio_quantity": 1}],
            "quantity": 1,
            "symbol": "SOFI"
        }
        portfolio_no_shares = {"equity_positions": {}}
        with self.assertRaises(NakedCallViolationError):
            self.guard.validate_order(naked_call_order, portfolio_no_shares)

        # Confirm NakedCallViolationError is also an instance of RiskAssertionError
        with self.assertRaises(RiskAssertionError):
            self.guard.validate_order(naked_call_order, portfolio_no_shares)

    def test_covered_call_cost_basis_protection(self) -> None:
        """Selling below cost basis is rejected when cost basis is provided."""
        # Strike $9.00 < cost basis $10.00 -> Rejected
        allowed, reason = self.guard.can_allocate_covered_call(
            strike=9.0, contracts=1, held_shares=100, cost_basis=10.0, symbol="SOFI"
        )
        self.assertFalse(allowed)
        self.assertIn("cost basis", reason.lower())

        # Strike $11.00 >= cost basis $10.00 -> Approved
        allowed, reason = self.guard.can_allocate_covered_call(
            strike=11.0, contracts=1, held_shares=100, cost_basis=10.0, symbol="SOFI"
        )
        self.assertTrue(allowed)

    def test_naked_call_with_bridge_payload_object(self) -> None:
        """If rh_options_bridge is available, test with OptionOrderPayload object."""
        if not HAS_BRIDGE:
            return
        leg = OrderLeg(option_id="opt-call-1", side="sell", position_effect="open", ratio_quantity=1)
        payload = OptionOrderPayload(
            account_number="test-acc",
            legs=[leg],
            quantity=1,
            price=0.50,
            chain_symbol="SOFI"
        )
        portfolio = {"equity_positions": {"SOFI": {"shares": 0}}}
        with self.assertRaises(NakedCallViolationError):
            self.guard.validate_order(payload, portfolio)


class TestQuarterKellySizingAndClamping(unittest.TestCase):
    """Verifies mathematical Quarter-Kelly formula, positive edge requirement, and [$100.00, $250.00] clamping."""

    def setUp(self) -> None:
        self.guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)

    def test_quarter_kelly_negative_edge_rejected(self) -> None:
        """POP = 0.40, win/loss ratio = 1.0 (negative edge) rejected."""
        allowed, size, reason = self.guard.can_allocate_momentum_debit(debit_amount=150.0, pop=0.40, b_ratio=1.0)
        self.assertFalse(allowed)
        self.assertEqual(size, 0.0)
        self.assertIn("edge", reason.lower())

    def test_quarter_kelly_zero_edge_rejected(self) -> None:
        """POP = 0.50, win/loss ratio = 1.0 (zero edge) rejected."""
        allowed, size, reason = self.guard.can_allocate_momentum_debit(debit_amount=150.0, pop=0.50, b_ratio=1.0)
        self.assertFalse(allowed)
        self.assertEqual(size, 0.0)

    def test_quarter_kelly_clamped_to_lower_bound_100(self) -> None:
        """Positive edge with small raw size ($35.23) clamped up to $100.00 minimum."""
        # pop=0.55, b=1.1 -> f* = 0.55 - 0.45/1.1 = 0.1409 -> f_qk = 0.0352 -> raw = $35.23
        allowed, size, reason = self.guard.can_allocate_momentum_debit(debit_amount=100.0, pop=0.55, b_ratio=1.1)
        self.assertTrue(allowed)
        self.assertGreaterEqual(size, 100.0)

    def test_quarter_kelly_clamped_to_upper_bound_250(self) -> None:
        """Large calculated size clamped down to $250.00 maximum."""
        # pop=0.95, b=3.0 -> f* = 0.9333 -> f_qk = 0.2333 -> raw = 0.2333 * 1500 = $350 -> clamped to 250.0
        clamped_size = self.guard.compute_quarter_kelly_size(pop=0.95, win_loss_ratio=3.0, available_budget=1500.0)
        self.assertEqual(clamped_size, 250.0)

    def test_quarter_kelly_budget_below_minimum_trade(self) -> None:
        """Available cash $75 (< $100 min trade) rejected."""
        self.guard.locked_cash = 925.0  # available = 75.0
        allowed, size, reason = self.guard.can_allocate_momentum_debit(debit_amount=75.0, pop=0.60, b_ratio=2.0)
        self.assertFalse(allowed)
        self.assertEqual(size, 0.0)
        self.assertIn("minimum", reason.lower())

    def test_quarter_kelly_invalid_inputs(self) -> None:
        """Invalid pop (<=0 or >=1) or b_ratio (<=0) rejected."""
        allowed, _, _ = self.guard.can_allocate_momentum_debit(100.0, pop=0.0, b_ratio=1.5)
        self.assertFalse(allowed)
        allowed, _, _ = self.guard.can_allocate_momentum_debit(100.0, pop=1.0, b_ratio=1.5)
        self.assertFalse(allowed)
        allowed, _, _ = self.guard.can_allocate_momentum_debit(100.0, pop=0.60, b_ratio=0.0)
        self.assertFalse(allowed)

    def test_pure_quarter_kelly_formula_precision(self) -> None:
        """Verify mathematical calculation matches formula: f* = 0.25 * ((p * b - (1 - p)) / b)."""
        p = 0.60
        b = 1.5
        q = 0.40
        edge = p * b - q  # 0.90 - 0.40 = 0.50
        f_star = 0.25 * (edge / b)  # 0.25 * (0.50 / 1.5) = 0.25 / 3 = 0.083333...
        budget = 1000.0
        raw = f_star * budget  # 83.333...
        # Raw is 83.33, which is below 100.0 floor, so it clamps up to 100.0
        calculated = self.guard.compute_quarter_kelly_size(pop=p, win_loss_ratio=b, available_budget=budget)
        self.assertEqual(calculated, 100.0)

        # Budget of 2000: raw is 166.67, within [100, 250]
        calculated_2000 = self.guard.compute_quarter_kelly_size(pop=p, win_loss_ratio=b, available_budget=2000.0)
        self.assertAlmostEqual(calculated_2000, round(raw * 2.0, 2), places=1)


class TestCollateralLifecycleMultiLeg(unittest.TestCase):
    """Verifies locking, holding, and releasing collateral across single and multi-leg orders."""

    def setUp(self) -> None:
        self.guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)

    def test_single_leg_csp_lock_and_release(self) -> None:
        """Locking CSP segregates cash; fill event releases it."""
        order = {
            "ref_id": "csp-order-1",
            "symbol": "SOFI",
            "quantity": 1,
            "strike": 8.0,
            "legs": [{"side": "sell", "position_effect": "open", "option_id": "opt-1", "ratio_quantity": 1}],
            "strategy_type": "wheel_csp"
        }
        # Lock
        self.assertTrue(self.guard.lock_collateral_for_order(order))
        state = self.guard.get_risk_budget_state()
        self.assertEqual(state["locked_cash"], 800.0)
        self.assertEqual(state["available_cash"], 200.0)

        # Release
        fill_event = {"order_ref_id": "csp-order-1", "action": "close", "realized_pnl": 35.0}
        self.guard.release_collateral_for_fill(fill_event)
        state = self.guard.get_risk_budget_state()
        self.assertEqual(state["locked_cash"], 0.0)
        self.assertEqual(state["daily_realized_pnl"], 35.0)

    def test_covered_call_lock_and_release(self) -> None:
        """Covered Call locks 100 shares; closing release unlocks shares."""
        # Seed held shares
        self.guard.equity_holdings["SOFI"] = 100

        order = {
            "ref_id": "cc-order-1",
            "symbol": "SOFI",
            "quantity": 1,
            "legs": [{"side": "sell", "position_effect": "open", "option_id": "opt-2", "ratio_quantity": 1}],
            "strategy_type": "wheel_cc"
        }
        self.assertTrue(self.guard.lock_collateral_for_order(order))
        self.assertEqual(self.guard.get_risk_budget_state()["locked_shares"].get("SOFI"), 100)

        fill_event = {"order_ref_id": "cc-order-1", "action": "close"}
        self.guard.release_collateral_for_fill(fill_event)
        self.assertEqual(self.guard.get_risk_budget_state()["locked_shares"].get("SOFI", 0), 0)

    def test_bull_put_spread_collateral_locking(self) -> None:
        """Vertical Bull Put spread locks spread width (K_short - K_long) * 100."""
        order = {
            "ref_id": "bps-order-1",
            "symbol": "SOFI",
            "quantity": 1,
            "strategy_type": "bull_put_credit",
            "legs": [
                {"side": "sell", "position_effect": "open", "strike": 10.0, "ratio_quantity": 1},
                {"side": "buy", "position_effect": "open", "strike": 8.0, "ratio_quantity": 1}
            ]
        }
        self.assertTrue(self.guard.lock_collateral_for_order(order))
        # Spread width = 10 - 8 = 2.0 -> Collateral = $200.00
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 200.0)

    def test_credit_spread_allocation_evaluation(self) -> None:
        """can_allocate_credit_spread evaluates max loss: (width - credit) * 100 * Q."""
        # Width 2.0, Credit 0.50 -> Max Loss = $150.00
        allowed, reason = self.guard.can_allocate_credit_spread(spread_width=2.0, net_credit=0.50, quantity=1)
        self.assertTrue(allowed)
        self.assertEqual(reason, "Approved")

        # Invalid width or credit
        allowed, _ = self.guard.can_allocate_credit_spread(spread_width=2.0, net_credit=2.50, quantity=1)
        self.assertFalse(allowed)

    def test_partial_fill_collateral_release(self) -> None:
        """Partial fill releases proportionate collateral."""
        order = {
            "ref_id": "csp-2ct",
            "symbol": "SOFI",
            "quantity": 2,
            "strike": 5.0,
            "legs": [{"side": "sell", "position_effect": "open", "ratio_quantity": 1}],
            "strategy_type": "wheel_csp"
        }
        self.guard.lock_collateral_for_order(order)
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 1000.0)

        # Release 1 contract of 2
        fill = {"order_ref_id": "csp-2ct", "closed_quantity": 1, "total_quantity": 2}
        self.guard.release_collateral_for_fill(fill)
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 500.0)

    def test_debit_spread_collateral_locking(self) -> None:
        """Vertical debit spread locks max loss = price * 100 * qty."""
        order = {
            "ref_id": "bcs-debit-1",
            "symbol": "SOFI",
            "quantity": 1,
            "direction": "debit",
            "price": 1.20,
            "legs": [
                {"side": "buy", "position_effect": "open", "strike": 8.0, "ratio_quantity": 1},
                {"side": "sell", "position_effect": "open", "strike": 10.0, "ratio_quantity": 1}
            ],
            "strategy_type": "bull_call_debit"
        }
        self.assertTrue(self.guard.lock_collateral_for_order(order))
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 120.0)

    def test_max_concurrent_positions_cap_at_3(self) -> None:
        """Active positions are capped at 3; 4th opening order is rejected."""
        for i in range(3):
            order = {
                "ref_id": f"pos-{i}",
                "symbol": "SOFI",
                "quantity": 1,
                "strike": 2.0,
                "legs": [{"side": "sell", "position_effect": "open", "ratio_quantity": 1}],
                "strategy_type": "wheel_csp"
            }
            self.assertTrue(self.guard.lock_collateral_for_order(order))

        self.assertEqual(self.guard.get_risk_budget_state()["active_positions_count"], 3)

        # 4th position opening attempt -> rejected
        fourth_order = {
            "ref_id": "pos-3",
            "symbol": "SOFI",
            "quantity": 1,
            "strike": 2.0,
            "legs": [{"side": "sell", "position_effect": "open", "ratio_quantity": 1}],
            "strategy_type": "wheel_csp"
        }
        with self.assertRaises(RiskAssertionError):
            self.guard.validate_order(fourth_order)

        # But closing order is permitted!
        close_order = {
            "ref_id": "pos-0-close",
            "symbol": "SOFI",
            "quantity": 1,
            "legs": [{"side": "buy", "position_effect": "close", "ratio_quantity": 1}],
        }
        self.assertTrue(self.guard.validate_order(close_order))


class TestDailyDrawdownCircuitBreaker(unittest.TestCase):
    """Verifies the -$150.00 daily loss circuit breaker suspension and reset."""

    def setUp(self) -> None:
        self.guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)

    def test_circuit_breaker_inactive_under_threshold(self) -> None:
        """Loss of -$149.99 does not trip circuit breaker."""
        self.guard.release_collateral_for_fill({"realized_pnl": -149.99})
        self.assertFalse(self.guard.get_risk_budget_state()["circuit_breaker_active"])

    def test_circuit_breaker_trips_at_exact_minus_150(self) -> None:
        """Loss of -$150.00 trips circuit breaker."""
        self.guard.release_collateral_for_fill({"realized_pnl": -150.00})
        self.assertTrue(self.guard.get_risk_budget_state()["circuit_breaker_active"])

    def test_circuit_breaker_blocks_all_allocations_when_active(self) -> None:
        """Active circuit breaker rejects all new trade allocations."""
        self.guard.release_collateral_for_fill({"realized_pnl": -155.00})

        # CSP
        allowed, reason = self.guard.can_allocate_csp(strike=8.0)
        self.assertFalse(allowed)
        self.assertIn("circuit breaker", reason.lower())

        # Momentum debit
        allowed, size, reason = self.guard.can_allocate_momentum_debit(150.0, pop=0.65, b_ratio=2.0)
        self.assertFalse(allowed)
        self.assertEqual(size, 0.0)

        # Debit spread
        allowed, reason = self.guard.can_allocate_debit_spread(max_loss=100.0)
        self.assertFalse(allowed)

    def test_unrealized_pnl_trips_circuit_breaker(self) -> None:
        """Unrealized floating loss exceeding -$150.00 trips circuit breaker."""
        self.guard.update_unrealized_pnl([{"position_id": "p-1", "unrealized_pnl": -150.50}])
        self.assertTrue(self.guard.get_risk_budget_state()["circuit_breaker_active"])

    def test_combined_realized_and_unrealized_drawdown(self) -> None:
        """Realized -$75.00 + Unrealized -$75.00 = -$150.00 trips circuit breaker."""
        self.guard.release_collateral_for_fill({"realized_pnl": -75.00})
        self.assertFalse(self.guard.circuit_breaker_active)
        self.guard.update_unrealized_pnl([{"unrealized_pnl": -75.00}])
        self.assertTrue(self.guard.circuit_breaker_active)

    def test_circuit_breaker_permits_closing_orders(self) -> None:
        """Closing orders are permitted when circuit breaker is active."""
        self.guard.release_collateral_for_fill({"realized_pnl": -160.0})
        self.assertTrue(self.guard.circuit_breaker_active)

        # Closing order should pass validate_order
        closing_order = {
            "legs": [{"side": "buy", "position_effect": "close", "option_id": "opt-close", "ratio_quantity": 1}],
            "quantity": 1,
            "symbol": "SOFI"
        }
        self.assertTrue(self.guard.validate_order(closing_order))

    def test_circuit_breaker_reset(self) -> None:
        """reset_daily_stats clears circuit breaker."""
        self.guard.release_collateral_for_fill({"realized_pnl": -160.0})
        self.assertTrue(self.guard.circuit_breaker_active)
        self.guard.reset_daily_stats()
        self.assertFalse(self.guard.circuit_breaker_active)
        self.assertEqual(self.guard.daily_realized_pnl, 0.0)


class TestConcurrencyAndIdempotency(unittest.TestCase):
    """Verifies thread-safe atomic mutations, duplicate order deduplication, and safe unknown lock handling."""

    def setUp(self) -> None:
        self.guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)

    def test_idempotent_order_lock(self) -> None:
        """Locking same order payload twice does not double-lock collateral."""
        order = {
            "ref_id": "idempotent-order",
            "symbol": "SOFI",
            "quantity": 1,
            "strike": 5.0,
            "legs": [{"side": "sell", "position_effect": "open", "ratio_quantity": 1}],
            "strategy_type": "wheel_csp"
        }
        res1 = self.guard.lock_collateral_for_order(order)
        res2 = self.guard.lock_collateral_for_order(order)
        self.assertTrue(res1)
        self.assertTrue(res2)
        # Should be locked exactly once ($500, not $1000)
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 500.0)

    def test_idempotent_fill_release(self) -> None:
        """Releasing same fill event twice does not double-release or over-credit cash."""
        order = {
            "ref_id": "idemp-fill",
            "quantity": 1,
            "strike": 6.0,
            "legs": [{"side": "sell", "position_effect": "open"}],
            "strategy_type": "wheel_csp"
        }
        self.guard.lock_collateral_for_order(order)
        self.guard.release_collateral_for_fill({"order_ref_id": "idemp-fill", "realized_pnl": 50.0})
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 0.0)
        self.assertEqual(self.guard.daily_realized_pnl, 50.0)

        # Duplicate release
        self.guard.release_collateral_for_fill({"order_ref_id": "idemp-fill", "realized_pnl": 50.0})
        # Locked cash remains 0, realized pnl not double-counted
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 0.0)
        self.assertEqual(self.guard.daily_realized_pnl, 50.0)

    def test_concurrent_allocations_thread_safety(self) -> None:
        """Concurrent threads competing for budget cannot exceed $1000 total."""
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        successes = []
        lock = threading.Lock()

        def worker(idx: int) -> None:
            order = {
                "ref_id": f"thread-order-{idx}",
                "symbol": "SOFI",
                "quantity": 1,
                "strike": 6.0,  # requires $600 each
                "legs": [{"side": "sell", "position_effect": "open"}],
                "strategy_type": "wheel_csp"
            }
            try:
                allowed, _ = guard.can_allocate_csp(strike=6.0, contracts=1)
                if allowed:
                    if guard.lock_collateral_for_order(order):
                        with lock:
                            successes.append(idx)
            except Exception:
                pass

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Only 1 thread should succeed ($600 allocated; second would require $1200 > $1000)
        self.assertEqual(len(successes), 1)
        self.assertEqual(guard.get_risk_budget_state()["locked_cash"], 600.0)

    def test_releasing_unknown_lock_id_safe(self) -> None:
        """Releasing non-existent lock handles gracefully without exception."""
        self.guard.release_collateral_for_fill({"order_ref_id": "unknown-ref-id-999"})
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 0.0)

    def test_dataclass_subscriptability(self) -> None:
        """Verifies dataclasses support dict subscripting, get(), in, and to_dict()."""
        state = self.guard.get_risk_budget_state()
        self.assertEqual(state["max_capital"], 1000.0)
        self.assertEqual(state.get("available_cash"), 1000.0)
        self.assertTrue("locked_cash" in state)

        lock_rec = CollateralLockRecord(
            lock_id="test-lock",
            order_id="test-order",
            symbol="SOFI",
            cash_locked=500.0
        )
        self.assertEqual(lock_rec["cash_locked"], 500.0)
        self.assertEqual(lock_rec.get("symbol"), "SOFI")
        self.assertTrue("amount" in lock_rec)

        decision = AllocationDecision(
            approved=True,
            allocated_amount=150.0,
            reason="Approved"
        )
        self.assertTrue(decision["approved"])
        self.assertEqual(decision["allocated_amount"], 150.0)
        self.assertEqual(decision.get("reason"), "Approved")


if __name__ == "__main__":
    unittest.main()
