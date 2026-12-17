"""
test_empirical_challenger_m4_2.py - Empirical Challenger Stress Harness for Milestone 4

Adversarial verification of:
1. Multi-threaded concurrency, contention, race conditions, deadlocks, and accounting leaks (10+ to 50 threads).
2. Circuit breaker boundaries at -$149.99 (open allowed), -$150.00 (open blocked, close allowed), and -$200.00.
3. Max positions hard boundary at 3 positions (4th blocked, closing allowed, re-opening after fill).
4. Subclass error assertions, Quarter-Kelly boundaries, and multi-leg composite positions.
"""

from __future__ import annotations

import concurrent.futures
import math
import threading
import time
import unittest
from typing import Any, Dict, List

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


class TestConcurrencyAdversarialHarness(unittest.TestCase):
    """Stress tests thread-safety, concurrency limits, and accounting consistency across 10+ threads."""

    def test_high_concurrency_lock_contention_20_threads(self) -> None:
        """
        20 threads concurrently compete to allocate $300 cash locks from a $1,000 budget.
        Only 3 allocations ($900 total) can succeed; 17 must be safely rejected.
        Verify zero race conditions, zero over-allocation, and exact budget accounting.
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        success_indices: List[int] = []
        failure_indices: List[int] = []
        results_lock = threading.Lock()

        def worker(thread_idx: int) -> None:
            order = {
                "ref_id": f"contention-order-{thread_idx}",
                "symbol": "SOFI",
                "quantity": 1,
                "strike": 3.0,  # 100 * 3.0 * 1 = $300.00
                "legs": [{"side": "sell", "position_effect": "open", "option_id": f"opt-{thread_idx}", "ratio_quantity": 1}],
                "strategy_type": "wheel_csp"
            }
            try:
                allowed, _ = guard.can_allocate_csp(strike=3.0, contracts=1)
                if allowed:
                    if guard.lock_collateral_for_order(order):
                        with results_lock:
                            success_indices.append(thread_idx)
                        return
                with results_lock:
                    failure_indices.append(thread_idx)
            except RiskAssertionError:
                with results_lock:
                    failure_indices.append(thread_idx)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            self.assertFalse(t.is_alive(), "Worker thread deadlocked during concurrent allocation!")

        # Exactly 3 succeed ($300 * 3 = $900 <= $1000, 4th would require $1200 > $1000 or hit 3 max positions)
        self.assertEqual(len(success_indices), 3, f"Expected exactly 3 allocations, got {len(success_indices)}")
        self.assertEqual(len(failure_indices), 17)

        state = guard.get_risk_budget_state()
        self.assertEqual(state["locked_cash"], 900.0)
        self.assertEqual(state["available_cash"], 100.0)
        self.assertEqual(state["active_positions_count"], 3)
        self.assertEqual(len(guard.locks), 3)

    def test_high_velocity_churn_concurrent_lock_and_release_50_threads(self) -> None:
        """
        50 concurrent workers perform rapid interleaved locking and releasing operations.
        Ensures zero deadlocks, zero negative balances, and zero accounting leaks when fully liquidated.
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0, max_concurrent_positions=50)
        num_workers = 50
        errors: List[str] = []
        successful_locks = []
        locks_lock = threading.Lock()

        def churn_worker(worker_id: int) -> None:
            order_id = f"churn-ord-{worker_id}"
            order = {
                "ref_id": order_id,
                "symbol": "SOFI",
                "quantity": 1,
                "strike": 1.0,  # $100 cash lock
                "legs": [{"side": "sell", "position_effect": "open", "option_id": f"opt-{worker_id}", "ratio_quantity": 1}],
                "strategy_type": "wheel_csp"
            }
            try:
                # Attempt lock
                locked = guard.lock_collateral_for_order(order)
                if locked:
                    with locks_lock:
                        successful_locks.append(worker_id)
                    # Small jitter
                    time.sleep(0.001)
                    # Release
                    guard.release_collateral_for_fill({
                        "order_ref_id": order_id,
                        "realized_pnl": 5.0
                    })
            except RiskAssertionError:
                # Valid rejection when capital pool is temporarily fully committed
                pass
            except Exception as e:
                errors.append(f"Worker {worker_id} unexpected exception: {type(e).__name__}: {e}")

        threads = [threading.Thread(target=churn_worker, args=(i,)) for i in range(num_workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            self.assertFalse(t.is_alive(), "Worker thread deadlocked during churn stress!")

        self.assertEqual(len(errors), 0, f"Encountered unexpected errors during churn: {errors}")
        self.assertGreater(len(successful_locks), 0, "At least some workers should have acquired locks")

        # When all workers complete, all cash must be completely unlocked
        state = guard.get_risk_budget_state()
        self.assertEqual(state["locked_cash"], 0.0, "Accounting leak detected: locked_cash is not 0.0!")
        self.assertEqual(state["available_cash"], 1000.0, "Accounting leak detected: available_cash did not recover to 1000.0!")
        self.assertEqual(state["active_positions_count"], 0, "Accounting leak detected: active_positions_count is not 0!")
        self.assertEqual(state["daily_realized_pnl"], round(len(successful_locks) * 5.0, 2))

    def test_concurrent_idempotency_storm_same_order(self) -> None:
        """
        25 threads simultaneously attempt to lock the exact same order ref_id.
        Verifies that idempotency locks prevent duplicate collateral deduction under extreme concurrency.
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        order = {
            "ref_id": "duplicate-storm-order-1",
            "symbol": "SOFI",
            "quantity": 1,
            "strike": 4.0,  # $400 cash lock
            "legs": [{"side": "sell", "position_effect": "open", "ratio_quantity": 1}],
            "strategy_type": "wheel_csp"
        }

        def lock_attempt() -> bool:
            return guard.lock_collateral_for_order(order)

        with concurrent.futures.ThreadPoolExecutor(max_workers=25) as executor:
            futures = [executor.submit(lock_attempt) for _ in range(25)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]

        self.assertTrue(all(results))
        # Cash must be locked exactly ONCE ($400, not 25 * $400 = $10,000!)
        state = guard.get_risk_budget_state()
        self.assertEqual(state["locked_cash"], 400.0)
        self.assertEqual(state["available_cash"], 600.0)
        self.assertEqual(state["active_positions_count"], 1)
        self.assertEqual(len(guard.locks), 1)

    def test_concurrent_idempotency_storm_same_fill(self) -> None:
        """
        25 threads simultaneously attempt to release the exact same fill event.
        Verifies that realized PnL is credited exactly ONCE and cash released cleanly.
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        order = {
            "ref_id": "single-order-to-release",
            "symbol": "SOFI",
            "quantity": 1,
            "strike": 5.0,
            "legs": [{"side": "sell", "position_effect": "open"}],
            "strategy_type": "wheel_csp"
        }
        guard.lock_collateral_for_order(order)
        self.assertEqual(guard.get_risk_budget_state()["locked_cash"], 500.0)

        fill_event = {
            "order_ref_id": "single-order-to-release",
            "realized_pnl": 50.0
        }

        def release_attempt() -> None:
            guard.release_collateral_for_fill(fill_event)

        with concurrent.futures.ThreadPoolExecutor(max_workers=25) as executor:
            futures = [executor.submit(release_attempt) for _ in range(25)]
            for f in concurrent.futures.as_completed(futures):
                f.result()

        state = guard.get_risk_budget_state()
        self.assertEqual(state["locked_cash"], 0.0)
        self.assertEqual(state["available_cash"], 1000.0)
        # Realized PnL credited exactly ONCE ($50.0, not 25 * $50 = $1250!)
        self.assertEqual(state["daily_realized_pnl"], 50.0)
        self.assertEqual(state["active_positions_count"], 0)


class TestCircuitBreakerBoundaryConditions(unittest.TestCase):
    """
    Stress-tests circuit breaker state transitions at -$149.99, -$150.00, and -$200.00.
    Verifies that open orders are permitted below -$150.00, blocked at/above -$150.00,
    and that closing orders are strictly allowed across all trip states.
    """

    def setUp(self) -> None:
        self.guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0, circuit_breaker_limit=-150.0)

    def test_daily_loss_at_minus_149_99_open_orders_permitted(self) -> None:
        """
        At daily loss -$149.99:
        - circuit_breaker_active must be False.
        - Open orders (CSP, CC, Spreads, Momentum) must be permitted.
        - Closing orders must be permitted.
        """
        # Set realized loss to -$149.99
        self.guard.update_daily_pnl(realized_delta=-149.99)
        active, reason = self.guard.check_circuit_breakers()
        self.assertFalse(active, "Circuit breaker should NOT trip at -$149.99")
        self.assertFalse(self.guard.get_risk_budget_state()["circuit_breaker_active"])

        # CSP open permitted
        allowed_csp, _ = self.guard.can_allocate_csp(strike=5.0)
        self.assertTrue(allowed_csp, "CSP open should be permitted at -$149.99")

        # Covered Call open permitted (with 100 shares held)
        allowed_cc, _ = self.guard.can_allocate_covered_call(symbol="SOFI", shares_held=100, contracts=1)
        self.assertTrue(allowed_cc, "Covered Call open should be permitted at -$149.99")

        # Debit spread open permitted
        allowed_ds, _ = self.guard.can_allocate_debit_spread(max_loss=100.0)
        self.assertTrue(allowed_ds, "Debit spread open should be permitted at -$149.99")

        # Credit spread open permitted
        allowed_cs, _ = self.guard.can_allocate_credit_spread(spread_width=2.0, net_credit=0.50)
        self.assertTrue(allowed_cs, "Credit spread open should be permitted at -$149.99")

        # Momentum debit open permitted
        allowed_mom, size, _ = self.guard.can_allocate_momentum_debit(debit_amount=150.0, pop=0.65, b_ratio=2.0)
        self.assertTrue(allowed_mom, "Momentum open should be permitted at -$149.99")
        self.assertGreater(size, 0.0)

        # validate_order on open order succeeds
        open_order = {
            "legs": [{"side": "sell", "position_effect": "open", "option_id": "opt-1", "ratio_quantity": 1}],
            "quantity": 1,
            "strike": 5.0,
            "symbol": "SOFI"
        }
        self.assertTrue(self.guard.validate_order(open_order))

        # validate_order on close order succeeds
        close_order = {
            "legs": [{"side": "buy", "position_effect": "close", "option_id": "opt-1", "ratio_quantity": 1}],
            "quantity": 1,
            "symbol": "SOFI"
        }
        self.assertTrue(self.guard.validate_order(close_order))

    def test_daily_loss_at_exact_minus_150_00_circuit_breaker_tripped(self) -> None:
        """
        At daily loss -$150.00:
        - circuit_breaker_active must be True.
        - Open orders must be strictly BLOCKED across all methods.
        - Closing orders must be strictly ALLOWED.
        """
        self.guard.update_daily_pnl(realized_delta=-150.00)
        active, reason = self.guard.check_circuit_breakers()
        self.assertTrue(active, "Circuit breaker MUST trip at exact -$150.00")
        self.assertTrue(self.guard.get_risk_budget_state()["circuit_breaker_active"])
        self.assertIn("150.00", reason)

        # Open allocations strictly blocked
        allowed_csp, reason_csp = self.guard.can_allocate_csp(strike=5.0)
        self.assertFalse(allowed_csp)
        self.assertIn("circuit breaker", reason_csp.lower())

        allowed_cc, reason_cc = self.guard.can_allocate_covered_call(symbol="SOFI", shares_held=100, contracts=1)
        self.assertFalse(allowed_cc)
        self.assertIn("circuit breaker", reason_cc.lower())

        allowed_ds, reason_ds = self.guard.can_allocate_debit_spread(max_loss=100.0)
        self.assertFalse(allowed_ds)
        self.assertIn("circuit breaker", reason_ds.lower())

        allowed_cs, reason_cs = self.guard.can_allocate_credit_spread(spread_width=2.0, net_credit=0.50)
        self.assertFalse(allowed_cs)
        self.assertIn("circuit breaker", reason_cs.lower())

        allowed_mom, size, reason_mom = self.guard.can_allocate_momentum_debit(150.0, pop=0.65, b_ratio=2.0)
        self.assertFalse(allowed_mom)
        self.assertEqual(size, 0.0)
        self.assertIn("circuit breaker", reason_mom.lower())

        # validate_order on open order raises RiskAssertionError
        open_order = {
            "legs": [{"side": "sell", "position_effect": "open", "option_id": "opt-1", "ratio_quantity": 1}],
            "quantity": 1,
            "strike": 5.0,
            "symbol": "SOFI"
        }
        with self.assertRaises(RiskAssertionError):
            self.guard.validate_order(open_order)

        # Closing orders strictly permitted
        close_order = {
            "legs": [{"side": "buy", "position_effect": "close", "option_id": "opt-1", "ratio_quantity": 1}],
            "quantity": 1,
            "symbol": "SOFI"
        }
        self.assertTrue(self.guard.validate_order(close_order), "Closing orders MUST be permitted when tripped!")

    def test_daily_loss_at_minus_200_00_deep_drawdown_behavior(self) -> None:
        """
        At daily loss -$200.00 (deep in drawdown):
        - circuit_breaker_active must be True.
        - Open orders strictly blocked.
        - Closing orders strictly allowed.
        """
        # Create -$200.00 loss via combined realized -$120.00 and unrealized -$80.00
        self.guard.update_daily_pnl(realized_delta=-120.00, unrealized_val=-80.00)
        state = self.guard.get_risk_budget_state()
        self.assertTrue(state["circuit_breaker_active"])
        self.assertEqual(state["daily_realized_pnl"], -120.00)
        self.assertEqual(state["daily_unrealized_pnl"], -80.00)

        # Open orders blocked
        with self.assertRaises(RiskAssertionError):
            self.guard.validate_order({
                "legs": [{"side": "sell", "position_effect": "open"}],
                "quantity": 1,
                "strike": 5.0
            })

        # Closing order allowed
        close_order = {
            "legs": [{"side": "buy", "position_effect": "close", "option_id": "opt-99"}],
            "quantity": 1,
            "symbol": "SOFI"
        }
        self.assertTrue(self.guard.validate_order(close_order))

    def test_circuit_breaker_reset_restores_trading(self) -> None:
        """Verifies that reset_daily_stats completely restores full trading capability."""
        self.guard.update_daily_pnl(realized_delta=-200.00)
        self.assertTrue(self.guard.circuit_breaker_active)

        self.guard.reset_daily_stats()
        self.assertFalse(self.guard.circuit_breaker_active)
        self.assertEqual(self.guard.daily_realized_pnl, 0.0)
        self.assertEqual(self.guard.daily_unrealized_pnl, 0.0)

        # New open allocation succeeds
        allowed, _ = self.guard.can_allocate_csp(strike=5.0)
        self.assertTrue(allowed)


class TestMaxPositionsBoundaryEnforcement(unittest.TestCase):
    """
    Stress-tests the active positions boundary:
    Strict hard cap of 3 active positions, rejecting 4th open order while allowing closing orders.
    """

    def setUp(self) -> None:
        self.guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0, max_concurrent_positions=3)

    def test_active_positions_cap_at_3_and_rejection_of_4th(self) -> None:
        """
        Positions 1, 2, 3 open cleanly.
        Position 4 is rejected across can_allocate_* and validate_order.
        Closing order is allowed at full capacity.
        """
        for i in range(1, 4):
            order = {
                "ref_id": f"pos-order-{i}",
                "symbol": "SOFI",
                "quantity": 1,
                "strike": 2.0,  # $200 each -> $600 total
                "legs": [{"side": "sell", "position_effect": "open", "option_id": f"opt-{i}", "ratio_quantity": 1}],
                "strategy_type": "wheel_csp"
            }
            self.assertTrue(self.guard.lock_collateral_for_order(order))
            self.assertEqual(self.guard.get_risk_budget_state()["active_positions_count"], i)

        self.assertEqual(self.guard.get_risk_budget_state()["active_positions_count"], 3)

        # 4th position opening attempts MUST BE REJECTED
        # Method 1: can_allocate_csp
        allowed_csp, reason_csp = self.guard.can_allocate_csp(strike=2.0)
        self.assertFalse(allowed_csp)
        self.assertIn("max concurrent positions", reason_csp.lower())

        # Method 2: can_allocate_momentum_debit
        allowed_mom, size, reason_mom = self.guard.can_allocate_momentum_debit(100.0, pop=0.60, b_ratio=1.5)
        self.assertFalse(allowed_mom)
        self.assertEqual(size, 0.0)
        self.assertIn("max concurrent positions", reason_mom.lower())

        # Method 3: can_allocate_covered_call
        allowed_cc, reason_cc = self.guard.can_allocate_covered_call(symbol="SOFI", shares_held=200, contracts=1)
        self.assertFalse(allowed_cc)
        self.assertIn("max concurrent positions", reason_cc.lower())

        # Method 4: can_allocate_debit_spread
        allowed_ds, reason_ds = self.guard.can_allocate_debit_spread(max_loss=50.0)
        self.assertFalse(allowed_ds)
        self.assertIn("max concurrent positions", reason_ds.lower())

        # Method 5: can_allocate_credit_spread
        allowed_cs, reason_cs = self.guard.can_allocate_credit_spread(spread_width=1.0, net_credit=0.30)
        self.assertFalse(allowed_cs)
        self.assertIn("max concurrent positions", reason_cs.lower())

        # Method 6: validate_order with open effect
        fourth_order = {
            "ref_id": "pos-order-4",
            "symbol": "SOFI",
            "quantity": 1,
            "strike": 2.0,
            "legs": [{"side": "sell", "position_effect": "open", "option_id": "opt-4"}],
            "strategy_type": "wheel_csp"
        }
        with self.assertRaises(RiskAssertionError):
            self.guard.validate_order(fourth_order)

        # Closing order MUST be allowed
        close_order = {
            "ref_id": "pos-order-1-close",
            "symbol": "SOFI",
            "quantity": 1,
            "legs": [{"side": "buy", "position_effect": "close", "option_id": "opt-1"}],
        }
        self.assertTrue(self.guard.validate_order(close_order), "Closing order must be permitted even at max positions!")

    def test_position_closure_frees_slot_for_subsequent_allocation(self) -> None:
        """
        When at max positions (3/3), closing 1 position reduces count to 2,
        allowing a subsequent 4th position to open cleanly.
        """
        for i in range(1, 4):
            order = {
                "ref_id": f"slot-order-{i}",
                "symbol": "SOFI",
                "quantity": 1,
                "strike": 2.0,
                "legs": [{"side": "sell", "position_effect": "open"}],
                "strategy_type": "wheel_csp"
            }
            self.guard.lock_collateral_for_order(order)

        self.assertEqual(self.guard.get_risk_budget_state()["active_positions_count"], 3)

        # Close position 1
        self.guard.release_collateral_for_fill({"order_ref_id": "slot-order-1", "action": "close"})
        self.assertEqual(self.guard.get_risk_budget_state()["active_positions_count"], 2)

        # Now slot is free: new position 4 can be allocated
        new_order = {
            "ref_id": "slot-order-4",
            "symbol": "SOFI",
            "quantity": 1,
            "strike": 2.0,
            "legs": [{"side": "sell", "position_effect": "open"}],
            "strategy_type": "wheel_csp"
        }
        self.assertTrue(self.guard.validate_order(new_order))
        self.assertTrue(self.guard.lock_collateral_for_order(new_order))
        self.assertEqual(self.guard.get_risk_budget_state()["active_positions_count"], 3)

    def test_multi_leg_vertical_spread_counts_as_single_position(self) -> None:
        """
        A 2-leg vertical spread must count as 1 active position (not 2).
        Locking 3 vertical spreads fills capacity to 3; a 4th spread is rejected.
        """
        for i in range(1, 4):
            order = {
                "ref_id": f"spread-pos-{i}",
                "symbol": "SOFI",
                "quantity": 1,
                "direction": "credit",
                "strategy_type": "bull_put_credit",
                "legs": [
                    {"side": "sell", "position_effect": "open", "strike": 10.0, "ratio_quantity": 1},
                    {"side": "buy", "position_effect": "open", "strike": 8.0, "ratio_quantity": 1}
                ]
            }
            self.assertTrue(self.guard.lock_collateral_for_order(order))
            self.assertEqual(self.guard.get_risk_budget_state()["active_positions_count"], i)

        self.assertEqual(self.guard.get_risk_budget_state()["active_positions_count"], 3)

        # 4th spread rejected
        fourth_spread = {
            "ref_id": "spread-pos-4",
            "symbol": "SOFI",
            "quantity": 1,
            "direction": "credit",
            "strategy_type": "bull_put_credit",
            "legs": [
                {"side": "sell", "position_effect": "open", "strike": 10.0, "ratio_quantity": 1},
                {"side": "buy", "position_effect": "open", "strike": 8.0, "ratio_quantity": 1}
            ]
        }
        with self.assertRaises(RiskAssertionError):
            self.guard.validate_order(fourth_spread)


class TestAdversarialRiskBudgetingInvariants(unittest.TestCase):
    """
    Adversarial probes on edge cases, malformed payloads, and exception hierarchy contracts.
    """

    def setUp(self) -> None:
        self.guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)

    def test_naked_call_violation_error_inheritance(self) -> None:
        """NakedCallViolationError must be a subclass of RiskAssertionError."""
        self.assertTrue(issubclass(NakedCallViolationError, RiskAssertionError))
        self.assertTrue(issubclass(CollateralViolationError, RiskAssertionError))
        self.assertTrue(issubclass(BudgetExceededError, RiskAssertionError))

    def test_malformed_order_payload_does_not_crash(self) -> None:
        """Malformed order payloads with None or NaN fields are handled defensively."""
        malformed_order = {
            "ref_id": None,
            "symbol": None,
            "quantity": None,
            "legs": [{"side": None, "position_effect": None, "option_type": None}],
            "price": float("nan")
        }
        # Quantity defaults to 1, legs side defaults to empty -> does not crash with unhandled exception
        # It may return True or raise RiskAssertionError, but NEVER TypeError or AttributeError
        try:
            self.guard.validate_order(malformed_order)
        except RiskAssertionError:
            pass  # Expected defensive rejection

    def test_quarter_kelly_exact_mathematical_boundaries(self) -> None:
        """
        Quarter-Kelly formula verification:
        f* = 0.25 * ((p * b - (1 - p)) / b)
        Clamping into [$100.00, $250.00].
        """
        # Exact edge = 0 -> returns 0.0
        size_zero = self.guard.compute_quarter_kelly_size(pop=0.5, win_loss_ratio=1.0, available_budget=1000.0)
        self.assertEqual(size_zero, 0.0)

        # Budget below $100 -> returns 0.0
        size_low_budget = self.guard.compute_quarter_kelly_size(pop=0.8, win_loss_ratio=2.0, available_budget=99.99)
        self.assertEqual(size_low_budget, 0.0)

        # Clamped to upper bound $250 (raw = 0.2167 * 1500 = $325.0 -> clamped to 250.0)
        size_high = self.guard.compute_quarter_kelly_size(pop=0.9, win_loss_ratio=3.0, available_budget=1500.0)
        self.assertEqual(size_high, 250.0)

        # Unclamped middle value: raw = 0.216666 * 1000 = $216.67
        size_mid = self.guard.compute_quarter_kelly_size(pop=0.9, win_loss_ratio=3.0, available_budget=1000.0)
        self.assertEqual(size_mid, 216.67)

        # Clamped to lower bound $100
        size_low = self.guard.compute_quarter_kelly_size(pop=0.55, win_loss_ratio=1.05, available_budget=1000.0)
        self.assertEqual(size_low, 100.0)

    def test_concurrent_covered_call_share_exhaustion_10_threads(self) -> None:
        """
        10 threads concurrently attempt to sell 1 covered call contract (100 shares each)
        on SOFI when only 200 shares are held.
        Exactly 2 threads must succeed ($0 cash locked, 200 shares locked); 8 must fail.
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        guard.equity_holdings["SOFI"] = 200
        portfolio = {"equity_positions": {"SOFI": {"shares": 200}}}
        success_indices: List[int] = []
        lock = threading.Lock()

        def cc_worker(idx: int) -> None:
            order = {
                "ref_id": f"cc-race-{idx}",
                "symbol": "SOFI",
                "quantity": 1,
                "legs": [{"side": "sell", "position_effect": "open", "option_type": "call", "ratio_quantity": 1}],
                "strategy_type": "wheel_cc"
            }
            try:
                if guard.lock_collateral_for_order(order):
                    with lock:
                        success_indices.append(idx)
            except (RiskAssertionError, NakedCallViolationError):
                pass

        threads = [threading.Thread(target=cc_worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        self.assertEqual(len(success_indices), 2, f"Expected exactly 2 CC allocations, got {len(success_indices)}")
        state = guard.get_risk_budget_state()
        self.assertEqual(state["locked_shares"]["SOFI"], 200)

    def test_circuit_breaker_latching_persistence(self) -> None:
        """
        Once tripped by reaching -$150.00, the circuit breaker remains latched active
        even if floating unrealized PnL improves, until explicit reset_daily_stats().
        """
        # Trip via unrealized loss
        self.guard.update_daily_pnl(realized_delta=0.0, unrealized_val=-160.00)
        self.assertTrue(self.guard.circuit_breaker_active)

        # Floating unrealized PnL improves back to -$50.00
        self.guard.update_daily_pnl(realized_delta=0.0, unrealized_val=-50.00)
        # In OptionsRiskGuard, latching keeps circuit_breaker_active = True
        self.assertTrue(self.guard.circuit_breaker_active, "Circuit breaker must remain latched until session reset!")

        # Reset explicitly
        self.guard.reset_daily_stats()
        self.assertFalse(self.guard.circuit_breaker_active)

    def test_partial_fill_two_step_lifecycle(self) -> None:
        """
        Multi-contract CSP with 4 contracts ($2.00 strike = $800 lock).
        Step 1: Release 2 contracts (50%) -> $400 remains locked, position remains active.
        Step 2: Release remaining 2 contracts -> $0 remains locked, position is removed.
        """
        order = {
            "ref_id": "multi-csp-4ct",
            "symbol": "SOFI",
            "quantity": 4,
            "strike": 2.0,
            "legs": [{"side": "sell", "position_effect": "open", "ratio_quantity": 1}],
            "strategy_type": "wheel_csp"
        }
        self.guard.lock_collateral_for_order(order)
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 800.0)
        self.assertEqual(self.guard.get_risk_budget_state()["active_positions_count"], 1)

        # Step 1: Release 2 contracts of 4
        self.guard.release_collateral_for_fill({
            "order_ref_id": "multi-csp-4ct",
            "closed_quantity": 2,
            "total_quantity": 4,
            "realized_pnl": 20.0
        })
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 400.0)
        self.assertEqual(self.guard.get_risk_budget_state()["active_positions_count"], 1)
        self.assertEqual(self.guard.daily_realized_pnl, 20.0)

        # Step 2: Release remaining 2 contracts
        self.guard.release_collateral_for_fill({
            "order_ref_id": "multi-csp-4ct",
            "closed_quantity": 2,
            "total_quantity": 2,
            "realized_pnl": 25.0
        })
        self.assertEqual(self.guard.get_risk_budget_state()["locked_cash"], 0.0)
        self.assertEqual(self.guard.get_risk_budget_state()["active_positions_count"], 0)
        self.assertEqual(self.guard.daily_realized_pnl, 45.0)


if __name__ == "__main__":
    unittest.main()
