#!/usr/bin/env python3
"""
Empirical Challenge & Mathematical Invariant Verification Suite for Milestone 4.
Author: challenger_m4_1 (teamwork_preview_challenger)

Adversarial Stress Dimensions:
1. Cash Ceiling Invariant:
   Stress-test that total committed risk across 500+ randomized allocation sequences
   NEVER exceeds $1,000.00 under any circumstances.
2. Cash Collateral Lock Invariant:
   Verify that 100% cash backing is strictly enforced across randomized strike/contract
   combinations for CSPs with zero exceptions across 600+ trials.
3. Naked Call Shield Invariant:
   Verify that zero uncovered short calls can be approved across a dense grid of
   strike, contract, and held share combinations, unconditionally raising NakedCallViolationError.
4. Quarter-Kelly Invariant:
   Stress-test Kelly sizing across 600+ randomized (p, b, budget) configurations;
   verify that allocated amounts are strictly $0.00$ on negative edge and bounded
   within [$100.00, $250.00] on positive edge when budget >= $100.00.
5. Drawdown Circuit Breaker & High-Concurrency Race Defense:
   Verify the -$150.00 circuit breaker boundary and stress-test 50 concurrent threads
   competing for capital under race conditions.
"""

from __future__ import annotations

import math
import random
import threading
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

try:
    from rh_options_bridge import OptionOrderPayload, OrderLeg
    HAS_BRIDGE = True
except ImportError:
    HAS_BRIDGE = False


class TestEmpiricalChallengerM4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Deterministic seed for reproducible adversarial stress tests
        random.seed(1337)

    # =========================================================================
    # PILLAR 1: Cash Ceiling Invariant (500+ Randomized Sequences <= $1,000.00)
    # =========================================================================

    def test_pillar_1_randomized_allocation_sequences_never_exceed_1000(self):
        """
        Pillar 1: Stress-test that total committed risk across 500+ randomized allocation
        sequences NEVER exceeds $1,000.00 under any circumstances.
        """
        num_sequences = 500
        for seq_idx in range(num_sequences):
            guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
            num_orders = random.randint(5, 20)

            for order_idx in range(num_orders):
                order_type = random.choice(["csp", "debit_spread", "credit_spread", "momentum"])
                order_id = f"seq_{seq_idx}_ord_{order_idx}"

                if order_type == "csp":
                    strike = round(random.uniform(0.5, 25.0), 2)
                    contracts = random.randint(1, 4)
                    payload = {
                        "ref_id": order_id,
                        "symbol": "SOFI",
                        "quantity": contracts,
                        "strike": strike,
                        "legs": [{"side": "sell", "position_effect": "open", "option_type": "put"}],
                        "strategy_type": "wheel_csp"
                    }
                    req_cash = round(100.0 * strike * contracts, 2)

                elif order_type == "debit_spread":
                    price = round(random.uniform(0.2, 3.0), 2)
                    qty = random.randint(1, 3)
                    payload = {
                        "ref_id": order_id,
                        "symbol": "SOFI",
                        "quantity": qty,
                        "direction": "debit",
                        "price": price,
                        "legs": [
                            {"side": "buy", "position_effect": "open", "strike": 8.0},
                            {"side": "sell", "position_effect": "open", "strike": 10.0}
                        ],
                        "strategy_type": "bull_call_debit"
                    }
                    req_cash = round(price * 100.0 * qty, 2)

                elif order_type == "credit_spread":
                    width = round(random.uniform(1.0, 5.0), 2)
                    price = round(random.uniform(0.1, width - 0.1), 2)
                    qty = random.randint(1, 3)
                    payload = {
                        "ref_id": order_id,
                        "symbol": "SOFI",
                        "quantity": qty,
                        "direction": "credit",
                        "price": price,
                        "legs": [
                            {"side": "sell", "position_effect": "open", "strike": 10.0},
                            {"side": "buy", "position_effect": "open", "strike": 10.0 - width}
                        ],
                        "strategy_type": "bull_put_credit"
                    }
                    req_cash = round((width - price) * 100.0 * qty, 2)

                else:  # momentum
                    debit = round(random.uniform(50.0, 300.0), 2)
                    price = round(debit / 100.0, 2)
                    payload = {
                        "ref_id": order_id,
                        "symbol": "SOFI",
                        "quantity": 1,
                        "price": price,
                        "legs": [{"side": "buy", "position_effect": "open", "option_type": "call"}],
                        "strategy_type": "catalyst_call"
                    }
                    req_cash = round(price * 100.0, 2)

                current_locked = guard.locked_cash
                exceeds = (current_locked + req_cash > 1000.0) or (len(guard.active_positions) >= 3) or (order_type == "momentum" and req_cash > 250.0)

                try:
                    is_valid = guard.validate_order(payload)
                    locked = guard.lock_collateral_for_order(payload)
                except RiskAssertionError:
                    is_valid = False
                    locked = False

                state = guard.get_risk_budget_state()
                # INVARIANT ASSERTION 1: Total committed risk NEVER exceeds $1,000.00
                self.assertLessEqual(
                    state["total_committed_risk"],
                    1000.0001,
                    f"Sequence {seq_idx} Step {order_idx}: committed risk {state['total_committed_risk']} exceeded $1,000.00!"
                )
                self.assertLessEqual(
                    state["locked_cash"],
                    1000.0001,
                    f"Sequence {seq_idx} Step {order_idx}: locked cash {state['locked_cash']} exceeded $1,000.00!"
                )
                self.assertGreaterEqual(
                    state["available_cash"],
                    -1e-6,
                    f"Sequence {seq_idx} Step {order_idx}: available cash negative: {state['available_cash']}"
                )
                self.assertLessEqual(
                    round(state["locked_cash"] + state["available_cash"], 2),
                    1000.0001,
                    f"Sequence {seq_idx} Step {order_idx}: locked + available > max capital"
                )

                if exceeds:
                    self.assertFalse(locked, f"Order {order_id} requiring {req_cash} with {current_locked} locked should not be approved!")

    def test_pillar_1_assert_total_cash_risk_dense_boundary_grid(self):
        """
        Verify assert_total_cash_risk across 1,000 randomized boundary pairs.
        """
        guard = OptionsRiskGuard(max_capital=1000.0)
        for _ in range(1000):
            prop = round(random.uniform(-50.0, 1500.0), 2)
            curr = round(random.uniform(-50.0, 1500.0), 2)
            tot = round(prop + curr, 2)

            if prop < 0.0 or curr < 0.0:
                with self.assertRaises(RiskAssertionError):
                    guard.assert_total_cash_risk(prop, curr)
            elif tot > 1000.0:
                with self.assertRaises(RiskAssertionError):
                    guard.assert_total_cash_risk(prop, curr)
            else:
                try:
                    guard.assert_total_cash_risk(prop, curr)
                except RiskAssertionError as e:
                    self.fail(f"Valid total {tot} <= 1000.0 erroneously raised {e}")

    # =========================================================================
    # PILLAR 2: Cash Collateral Lock Invariant (100% Cash Backing Across 600+ Trials)
    # =========================================================================

    def test_pillar_2_csp_100_percent_cash_backing_dense_sweep(self):
        """
        Pillar 2: Verify that 100% cash backing is strictly enforced across 600+ randomized
        strike/contract combinations for CSPs with zero exceptions.
        """
        for trial in range(600):
            strike = round(random.uniform(0.01, 30.0), 2)
            contracts = random.randint(1, 15)
            required_collateral = round(100.0 * strike * contracts, 2)

            guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
            pre_locked = round(random.uniform(0.0, 800.0), 2)
            guard.locked_cash = pre_locked
            avail_cash = guard.get_available_cash()

            allowed, reason = guard.can_allocate_csp(strike=strike, contracts=contracts)

            if required_collateral <= avail_cash and (pre_locked + required_collateral) <= 1000.0001:
                self.assertTrue(
                    allowed,
                    f"Trial {trial}: Strike {strike}, {contracts} contracts requires {required_collateral} with {avail_cash} avail, should be approved. Reason: {reason}"
                )
                self.assertEqual(reason, "Approved")

                # Verify actual locking segregates exact required collateral
                order = {
                    "ref_id": f"csp_trial_{trial}",
                    "symbol": "SOFI",
                    "quantity": contracts,
                    "strike": strike,
                    "legs": [{"side": "sell", "position_effect": "open", "option_type": "put"}],
                    "strategy_type": "wheel_csp"
                }
                self.assertTrue(guard.lock_collateral_for_order(order))
                expected_locked = round(pre_locked + required_collateral, 2)
                self.assertEqual(
                    guard.locked_cash,
                    expected_locked,
                    f"Trial {trial}: locked cash {guard.locked_cash} != expected {expected_locked}"
                )
            else:
                self.assertFalse(
                    allowed,
                    f"Trial {trial}: Strike {strike}, {contracts} contracts requires {required_collateral} with {avail_cash} avail, MUST be rejected!"
                )
                self.assertTrue(
                    "insufficient" in reason.lower() or "ceiling" in reason.lower() or "exceeds" in reason.lower(),
                    f"Trial {trial}: Rejection reason '{reason}' does not indicate collateral shortfall or ceiling breach"
                )

    def test_pillar_2_micro_cent_boundary_rejection(self):
        """
        Verify that even a single penny over available cash is strictly rejected.
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        # Strike $10.0001 -> 100 * 10.0001 = 1000.01 > 1000.00
        allowed, _ = guard.can_allocate_csp(strike=10.0001, contracts=1)
        self.assertFalse(allowed)

        # Strike $9.9999 -> 100 * 9.9999 = 999.99 <= 1000.00
        allowed, _ = guard.can_allocate_csp(strike=9.9999, contracts=1)
        self.assertTrue(allowed)

    # =========================================================================
    # PILLAR 3: Naked Call Shield Invariant (Dense Grid Probing)
    # =========================================================================

    def test_pillar_3_naked_call_shield_unconditional_rejection(self):
        """
        Pillar 3: Verify that zero uncovered short calls can be approved across a dense
        grid of strike, contract, and held share combinations, unconditionally raising
        NakedCallViolationError.
        """
        quantities = [1, 2, 3, 5, 10]
        share_multipliers = [0, 50, 99, 100, 101, 199, 200, 250, 500, 999, 1000]
        existing_locked_list = [0, 50, 100, 200]

        for qty in quantities:
            needed_shares = 100 * qty
            for shares_held in share_multipliers:
                for locked in existing_locked_list:
                    guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
                    guard.locked_shares["SOFI"] = locked

                    uncommitted_shares = shares_held - locked
                    should_approve = (uncommitted_shares >= needed_shares)

                    portfolio = {"equity_positions": {"SOFI": {"shares": shares_held}}}
                    order = {
                        "ref_id": f"call_probe_q{qty}_s{shares_held}_l{locked}",
                        "symbol": "SOFI",
                        "quantity": qty,
                        "strike": 12.0,
                        "legs": [{"side": "sell", "position_effect": "open", "option_type": "call"}],
                        "strategy_type": "wheel_cc"
                    }

                    if not should_approve:
                        # 1. validate_order MUST raise NakedCallViolationError
                        with self.assertRaises(
                            NakedCallViolationError,
                            msg=f"Qty={qty}, Shares={shares_held}, Locked={locked} did not raise NakedCallViolationError!"
                        ):
                            guard.validate_order(order, portfolio)

                        # 2. check_collateral_backing MUST return False
                        self.assertFalse(guard.check_collateral_backing(order, portfolio))

                        # 3. can_allocate_covered_call MUST return False
                        allowed, reason = guard.can_allocate_covered_call(
                            symbol="SOFI", shares_held=shares_held, contracts=qty
                        )
                        self.assertFalse(allowed)
                        self.assertIn("insufficient shares", reason.lower())
                    else:
                        # Fully covered: must approve
                        self.assertTrue(guard.validate_order(order, portfolio))
                        self.assertTrue(guard.check_collateral_backing(order, portfolio))
                        allowed, reason = guard.can_allocate_covered_call(
                            symbol="SOFI", shares_held=shares_held, contracts=qty
                        )
                        self.assertTrue(allowed)

    def test_pillar_3_adversarial_casing_and_polymorphic_signatures(self):
        """
        Adversarial casing ('SELL', 'Call', 'OPEN') and polymorphic formats.
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        adversarial_order = {
            "ref_id": "casing_test_1",
            "symbol": "sofi",
            "quantity": 1,
            "legs": [{"side": "SELL", "position_effect": "OPEN", "option_type": "CALL"}],
            "strategy_type": "WHEEL_CC"
        }
        # Zero shares -> MUST raise NakedCallViolationError
        with self.assertRaises(NakedCallViolationError):
            guard.validate_order(adversarial_order, {"equity_positions": {"SOFI": 0}})

        # List-format portfolio with 99 shares -> MUST raise NakedCallViolationError
        list_portfolio = {"equity_positions": [{"symbol": "SOFI", "shares": 99}]}
        with self.assertRaises(NakedCallViolationError):
            guard.validate_order(adversarial_order, list_portfolio)

        # 100 shares -> Approved
        valid_portfolio = {"equity_positions": [{"symbol": "SOFI", "shares": 100}]}
        self.assertTrue(guard.validate_order(adversarial_order, valid_portfolio))

    def test_pillar_3_cost_basis_protection_sweeps(self):
        """
        Verify strike >= cost_basis invariant across dense sweep of (strike, cost_basis).
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        for _ in range(100):
            strike = round(random.uniform(5.0, 25.0), 2)
            cost_basis = round(random.uniform(5.0, 25.0), 2)
            allowed, reason = guard.can_allocate_covered_call(
                symbol="SOFI", shares_held=100, contracts=1, strike=strike, cost_basis=cost_basis
            )
            if strike < cost_basis:
                self.assertFalse(allowed)
                self.assertIn("cost basis", reason.lower())
            else:
                self.assertTrue(allowed)

    # =========================================================================
    # PILLAR 4: Quarter-Kelly Sizing Invariant (600+ Randomized Configurations)
    # =========================================================================

    def test_pillar_4_quarter_kelly_mathematical_precision_and_clamping(self):
        """
        Pillar 4: Stress-test Kelly sizing across 600+ randomized (p, b, budget) configurations.
        Verify:
        - strictly $0.00 on negative or zero edge
        - strictly $0.00 when budget < $100.00
        - strictly bounded within [$100.00, $250.00] on positive edge when budget >= $100.00
        - exact mathematical formula matches: f* = 0.25 * ((p * b - (1 - p)) / b)
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)

        for trial in range(600):
            p = round(random.uniform(0.001, 0.999), 4)
            b = round(random.uniform(0.01, 15.0), 4)
            budget = round(random.uniform(0.0, 2500.0), 2)

            q = 1.0 - p
            edge = p * b - q

            calculated = guard.compute_quarter_kelly_size(pop=p, win_loss_ratio=b, available_budget=budget)

            # RULE 1: Non-positive edge -> strictly $0.00
            if edge <= 0.0:
                self.assertEqual(
                    calculated,
                    0.0,
                    f"Trial {trial}: Negative/zero edge (p={p}, b={b}, edge={edge:.4f}) returned {calculated} != 0.00!"
                )
                continue

            # RULE 2: Insufficient budget (< $100.00) -> strictly $0.00
            if budget < 100.0:
                self.assertEqual(
                    calculated,
                    0.0,
                    f"Trial {trial}: Budget {budget} < 100.0 returned {calculated} != 0.00!"
                )
                continue

            # RULE 3: Positive edge with budget >= $100.00 -> strictly within [$100.00, min(250.00, budget)]
            f_star = edge / b
            f_qk = 0.25 * f_star
            raw_debit = f_qk * budget
            expected_clamped = min(250.0, max(100.0, raw_debit))
            expected_final = round(min(expected_clamped, budget), 2)

            self.assertGreaterEqual(
                calculated,
                100.0,
                f"Trial {trial}: Calculated {calculated} below lower clamp $100.00!"
            )
            self.assertLessEqual(
                calculated,
                250.0001,
                f"Trial {trial}: Calculated {calculated} above upper clamp $250.00!"
            )
            self.assertLessEqual(
                calculated,
                budget + 0.01,
                f"Trial {trial}: Calculated {calculated} exceeds available budget {budget}!"
            )
            self.assertAlmostEqual(
                calculated,
                expected_final,
                places=1,
                msg=f"Trial {trial}: Sizing {calculated} diverged from formula expectation {expected_final}"
            )

    def test_pillar_4_can_allocate_momentum_debit_contract(self):
        """
        Verify can_allocate_momentum_debit behaves consistently with Quarter-Kelly invariants.
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)

        # Case 1: Negative edge
        allowed, size, reason = guard.can_allocate_momentum_debit(debit_amount=150.0, pop=0.30, b_ratio=1.0)
        self.assertFalse(allowed)
        self.assertEqual(size, 0.0)
        self.assertIn("edge", reason.lower())

        # Case 2: Positive edge, budget $1,000.00
        allowed, size, reason = guard.can_allocate_momentum_debit(debit_amount=150.0, pop=0.70, b_ratio=1.5)
        self.assertTrue(allowed)
        self.assertGreaterEqual(size, 100.0)
        self.assertLessEqual(size, 250.0)

        # Case 3: Requested debit exceeds $250 cap
        allowed, size, reason = guard.can_allocate_momentum_debit(debit_amount=250.01, pop=0.70, b_ratio=1.5)
        self.assertFalse(allowed)
        self.assertEqual(size, 0.0)
        self.assertIn("exceeds cap", reason.lower())

    # =========================================================================
    # PILLAR 5: Circuit Breaker & High-Concurrency Race Defense
    # =========================================================================

    def test_pillar_5_circuit_breaker_exact_boundary_resolution(self):
        """
        Verify exact -$150.00 boundary transition for circuit breaker.
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)

        # Loss of $149.99: breaker stays inactive
        guard.update_daily_pnl(realized_delta=-149.99)
        self.assertFalse(guard.circuit_breaker_active)
        allowed, _ = guard.can_allocate_csp(strike=5.0)
        self.assertTrue(allowed)

        # Additional $0.01 loss: net loss reaches exactly -$150.00 -> trips
        guard.update_daily_pnl(realized_delta=-0.01)
        self.assertTrue(guard.circuit_breaker_active)
        allowed, reason = guard.can_allocate_csp(strike=5.0)
        self.assertFalse(allowed)
        self.assertIn("circuit breaker", reason.lower())

        # Reset daily stats clears breaker
        guard.reset_daily_stats()
        self.assertFalse(guard.circuit_breaker_active)
        allowed, _ = guard.can_allocate_csp(strike=5.0)
        self.assertTrue(allowed)

    def test_pillar_5_fifty_threads_concurrent_race_condition_never_breaches_ceiling(self):
        """
        High-concurrency stress test: 50 concurrent threads simultaneously competing
        to lock collateral on a single OptionsRiskGuard instance.
        Invariant: Total locked cash across all successful threads NEVER exceeds $1,000.00.
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        successes = []
        failures = []
        lock = threading.Lock()

        def worker_task(thread_id: int):
            # Each thread requests $350 collateral (3 x 350 = 1050 > 1000, max 2 can succeed)
            order = {
                "ref_id": f"race_order_{thread_id}",
                "symbol": "SOFI",
                "quantity": 1,
                "strike": 3.50,
                "legs": [{"side": "sell", "position_effect": "open", "option_type": "put"}],
                "strategy_type": "wheel_csp"
            }
            try:
                allowed, _ = guard.can_allocate_csp(strike=3.50, contracts=1)
                if allowed:
                    if guard.lock_collateral_for_order(order):
                        with lock:
                            successes.append(thread_id)
                    else:
                        with lock:
                            failures.append(thread_id)
                else:
                    with lock:
                        failures.append(thread_id)
            except Exception:
                with lock:
                    failures.append(thread_id)

        threads = [threading.Thread(target=worker_task, args=(i,)) for i in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Exactly 2 orders can be funded ($350 * 2 = $700; third would be $1050 > $1000)
        self.assertEqual(len(successes), 2)
        self.assertEqual(guard.locked_cash, 700.0)
        self.assertLessEqual(guard.locked_cash, 1000.0)
        self.assertEqual(guard.get_available_cash(), 300.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
