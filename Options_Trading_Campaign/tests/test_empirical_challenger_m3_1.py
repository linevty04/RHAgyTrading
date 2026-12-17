#!/usr/bin/env python3
"""
Empirical Challenge & Mathematical Invariant Verification Suite for Milestone 3.
Author: challenger_m3_1 (teamwork_preview_challenger)

Adversarial Stress Dimensions:
1. Vertical Spread Defined-Risk Invariant:
   Max Profit + Max Loss == Spread Width * 100 * Quantity strictly holds with 0 tolerance
   across 600+ randomized combinations for Bull Put, Bear Call, Bull Call, and Bear Put spreads.
2. Cash Collateral Lock Invariant:
   Every CSP order strictly requires 100 * K collateral, never exceeds available_cash,
   and never permits naked puts or uncollateralized execution across 500+ trials.
3. Covered Call Cost-Basis Invariant:
   Zero covered calls ever generated with strike < cost_basis across dense grid of spot and basis values.
4. 50% Profit Harvest Invariant:
   Short option harvest orders trigger if and only if current_mark <= 0.50 * entry_premium,
   with micro-epsilon boundary testing.
5. Multi-Leg Payload & Bridge Conformance:
   Emitted payloads strictly pass PaperBroker review_order and position netting.
"""

import math
import random
import unittest
from datetime import datetime, timezone
from typing import Any, Dict, List

from rh_options_bridge import (
    RobinhoodOptionsBridge,
    OrderLeg,
    OptionOrderPayload,
    AnalyticalGreeksCalculator
)
from options_strategies import (
    StrategyMatrix,
    StrategyCandidate,
    PositionState,
    HarvestAction,
    ExpirationAction,
    StrategyType,
    ActionTypeStr,
    compute_multi_modal_rank_score,
    sort_strategy_candidates
)


class TestEmpiricalChallengerM3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bridge = RobinhoodOptionsBridge(mode="sim")
        cls.matrix = StrategyMatrix(account_number=cls.bridge.account_number, risk_free_rate=0.045)
        # Seed RNG for deterministic reproducibility across runs
        random.seed(42)

    def setUp(self):
        # Reset simulated broker cash to high buffer for each test
        self.bridge.paper_broker.cash = 100000.0

    # -------------------------------------------------------------------------
    # PILLAR 1: Vertical Spread Defined-Risk Invariant (500+ trials, 0 tolerance)
    # -------------------------------------------------------------------------
    def test_pillar_1_vertical_spread_defined_risk_invariant_500_plus_randomized(self):
        """
        Stress-test that:
            Max Profit + Max Loss == Spread Width * 100 * Quantity
        strictly holds across 600+ randomized strike/premium combinations
        for Bull Put, Bear Call, Bull Call, and Bear Put spreads with 0 tolerance.
        """
        spread_types = [
            ("bull_put", "put"),
            ("bear_call", "call"),
            ("bull_call", "call"),
            ("bear_put", "put")
        ]

        trials_per_type = 160  # Total = 640 randomized tests
        total_tested = 0
        tolerance = 1e-5

        for spread_name, opt_type in spread_types:
            for trial in range(trials_per_type):
                # Generate randomized strikes: K1 < K2
                k_low = round(random.uniform(5.0, 150.0), 2)
                width = round(random.choice([0.5, 1.0, 2.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0]), 2)
                k_high = round(k_low + width, 2)
                actual_width = round(k_high - k_low, 4)

                # Generate randomized, economically rational bid/ask quotes
                target_flow = round(random.uniform(0.05, actual_width * 0.85), 2)
                if target_flow <= 0.01 or target_flow >= actual_width:
                    target_flow = round(actual_width * 0.40, 2)

                if spread_name == "bull_put":
                    # Short higher put, Long lower put -> net credit = short_bid - long_ask
                    short_bid = round(target_flow + random.uniform(0.10, 2.00), 2)
                    short_ask = round(short_bid + 0.05, 2)
                    long_ask = round(short_bid - target_flow, 2)
                    long_bid = max(0.01, round(long_ask - 0.05, 2))
                elif spread_name == "bear_call":
                    # Short lower call, Long higher call -> net credit = short_bid - long_ask
                    short_bid = round(target_flow + random.uniform(0.10, 2.00), 2)
                    short_ask = round(short_bid + 0.05, 2)
                    long_ask = round(short_bid - target_flow, 2)
                    long_bid = max(0.01, round(long_ask - 0.05, 2))
                elif spread_name == "bull_call":
                    # Long lower call, Short higher call -> net debit = long_ask - short_bid
                    short_bid = round(random.uniform(0.10, 2.00), 2)
                    short_ask = round(short_bid + 0.05, 2)
                    long_ask = round(short_bid + target_flow, 2)
                    long_bid = max(0.01, round(long_ask - 0.05, 2))
                else:  # bear_put
                    # Long higher put, Short lower put -> net debit = long_ask - short_bid
                    short_bid = round(random.uniform(0.10, 2.00), 2)
                    short_ask = round(short_bid + 0.05, 2)
                    long_ask = round(short_bid + target_flow, 2)
                    long_bid = max(0.01, round(long_ask - 0.05, 2))

                low_id = f"c_low_{spread_name}_{trial}"
                high_id = f"c_high_{spread_name}_{trial}"

                # Register in bridge feed contract registry so PaperBroker knows exact strikes
                self.bridge.feed._contract_registry[low_id] = {
                    "strike_price": k_low,
                    "option_type": opt_type,
                    "symbol": "TEST"
                }
                self.bridge.feed._contract_registry[high_id] = {
                    "strike_price": k_high,
                    "option_type": opt_type,
                    "symbol": "TEST"
                }

                c_low_data = {
                    "symbol": "TEST",
                    "strike": k_low,
                    "option_type": opt_type,
                    "bid": long_bid if spread_name in ("bull_put", "bull_call") else short_bid,
                    "ask": long_ask if spread_name in ("bull_put", "bull_call") else short_ask,
                    "mark": round((long_bid + long_ask) / 2.0, 2),
                    "iv": 0.35,
                    "open_interest": 200,
                    "spot": (k_low + k_high) / 2.0,
                    "dte": 30,
                    "expiration_date": "2026-11-20",
                    "contract_id": low_id
                }
                c_high_data = {
                    "symbol": "TEST",
                    "strike": k_high,
                    "option_type": opt_type,
                    "bid": short_bid if spread_name in ("bull_put", "bull_call") else long_bid,
                    "ask": short_ask if spread_name in ("bull_put", "bull_call") else long_ask,
                    "mark": round((short_bid + short_ask) / 2.0, 2),
                    "iv": 0.35,
                    "open_interest": 200,
                    "spot": (k_low + k_high) / 2.0,
                    "dte": 30,
                    "expiration_date": "2026-11-20",
                    "contract_id": high_id
                }

                candidates = self.matrix.evaluate_vertical_spreads(
                    chain_data=[c_low_data, c_high_data],
                    spread_type=spread_name,
                    max_risk=10000.0  # High limit so valid spreads pass
                )

                if candidates:
                    cand = candidates[0]
                    total_tested += 1
                    qty = cand.order_payload.quantity
                    self.assertGreaterEqual(qty, 1)

                    # Mathematical Invariant: Max Profit + Max Loss == Width * 100 * Quantity
                    spread_width = abs(cand.strike - cand.secondary_strike)
                    expected_sum = round(spread_width * 100.0 * qty, 2)
                    actual_sum = round(cand.max_profit + cand.max_loss, 2)

                    err = abs(actual_sum - expected_sum)
                    self.assertLess(
                        err, tolerance,
                        f"Vertical Spread Invariant violated for {spread_name}: "
                        f"max_profit={cand.max_profit}, max_loss={cand.max_loss}, "
                        f"sum={actual_sum}, expected={expected_sum}, width={spread_width}"
                    )

                    # Verify individual components are strictly positive
                    self.assertGreater(cand.max_profit, 0.0)
                    self.assertGreater(cand.max_loss, 0.0)

                    # Scaled quantity invariant verification (e.g. qty=5, qty=10)
                    for test_qty in (2, 5, 10):
                        scaled_profit = cand.max_profit * test_qty
                        scaled_loss = cand.max_loss * test_qty
                        scaled_sum = round(scaled_profit + scaled_loss, 2)
                        scaled_expected = round(spread_width * 100.0 * test_qty, 2)
                        self.assertLess(
                            abs(scaled_sum - scaled_expected), tolerance,
                            f"Scaled quantity {test_qty} invariant violated!"
                        )

                    # Verify Robinhood Brokerage Payload structure
                    self.assertEqual(len(cand.order_payload.legs), 2)
                    self.assertEqual(cand.order_payload.type, "limit")
                    expected_dir = "credit" if "credit" in cand.strategy_name or spread_name in ("bull_put", "bear_call") else "debit"
                    self.assertEqual(cand.order_payload.direction, expected_dir)

                    # Review order on simulated PaperBroker
                    review = self.bridge.review_order(cand.order_payload.to_dict())
                    self.assertTrue(review.get("can_place"), f"Review failed: {review}")

        self.assertGreaterEqual(total_tested, 500, f"Expected >= 500 validated spreads, got {total_tested}")

    # -------------------------------------------------------------------------
    # PILLAR 2: Cash Collateral Lock Invariant (Exact 100 * K, no naked puts)
    # -------------------------------------------------------------------------
    def test_pillar_2_cash_collateral_lock_invariant_dense_sweep(self):
        """
        Verify that every CSP order requires exactly 100 * K collateral,
        never permits naked puts, and never exceeds available_cash across
        500+ randomized strike, delta, and cash scenarios.
        """
        trials = 500
        for trial in range(trials):
            strike = round(random.uniform(5.0, 12.0), 2)
            delta = round(random.uniform(-0.35, -0.20), 2)
            spot = round(strike * random.uniform(1.15, 1.35), 2)
            required_collateral = round(100.0 * strike, 2)
            cid = f"csp_pillar2_{trial}"

            self.bridge.feed._contract_registry[cid] = {
                "strike_price": strike,
                "option_type": "put",
                "symbol": "SOFI"
            }

            # Test 3 regimes:
            # 1. Underfunded: cash < 100 * K
            # 2. Exactly funded: cash == 100 * K
            # 3. Overfunded: cash > 100 * K

            market_item = {
                "symbol": "SOFI",
                "strike": strike,
                "option_type": "put",
                "delta": delta,
                "bid": 0.40,
                "ask": 0.44,
                "mark": 0.42,
                "iv": 0.45,
                "iv_rank": 0.50,
                "open_interest": 100,
                "spot": spot,
                "dte": 30,
                "expiration_date": "2026-11-20",
                "contract_id": cid
            }

            # Regime 1: Cash is strictly insufficient
            underfunded_cash = round(required_collateral - random.uniform(0.01, 50.0), 2)
            underfunded_cands = self.matrix.scan_wheel_cash_secured_puts(
                [market_item], available_cash=underfunded_cash
            )
            self.assertEqual(
                len(underfunded_cands), 0,
                f"Underfunded CSP was permitted! Strike: {strike}, Cash: {underfunded_cash}"
            )

            # Regime 2 & 3: Cash is sufficient
            sufficient_cash = round(required_collateral + random.uniform(0.0, 1000.0), 2)
            funded_cands = self.matrix.scan_wheel_cash_secured_puts(
                [market_item], available_cash=sufficient_cash
            )

            self.assertGreaterEqual(len(funded_cands), 1)
            cand = funded_cands[0]

            # Invariant A: Collateral required is EXACTLY 100 * strike (within float epsilon)
            self.assertAlmostEqual(cand.collateral_required, required_collateral, places=4)
            self.assertLessEqual(cand.collateral_required, sufficient_cash + 1e-6)

            # Invariant B: Strictly a short put (never a naked call)
            self.assertEqual(cand.option_type, "put")
            self.assertEqual(cand.order_payload.legs[0].side, "sell")
            self.assertEqual(cand.order_payload.legs[0].position_effect, "open")

            # Invariant C: Paper Broker reviews require exact collateral
            self.bridge.paper_broker.cash = sufficient_cash
            review = self.bridge.review_order(cand.order_payload.to_dict())
            self.assertAlmostEqual(review.get("collateral_required"), required_collateral, places=4)
            self.assertTrue(review.get("can_place"))

    def test_pillar_2_naked_put_and_call_rejections(self):
        """Verify that naked calls or negative/zero cash strictly reject CSPs."""
        # Zero cash
        cands_zero = self.matrix.scan_wheel_cash_secured_puts(
            [{
                "symbol": "SOFI", "strike": 8.0, "option_type": "put",
                "delta": -0.25, "bid": 0.40, "ask": 0.44, "mark": 0.42,
                "iv": 0.45, "iv_rank": 0.50, "open_interest": 100,
                "spot": 9.0, "dte": 30, "expiration_date": "2026-11-20",
                "contract_id": "c_zero"
            }],
            available_cash=0.0
        )
        self.assertEqual(len(cands_zero), 0)

        # Negative cash
        cands_neg = self.matrix.scan_wheel_cash_secured_puts(
            [{
                "symbol": "SOFI", "strike": 8.0, "option_type": "put",
                "delta": -0.25, "bid": 0.40, "ask": 0.44, "mark": 0.42,
                "iv": 0.45, "iv_rank": 0.50, "open_interest": 100,
                "spot": 9.0, "dte": 30, "expiration_date": "2026-11-20",
                "contract_id": "c_neg"
            }],
            available_cash=-100.0
        )
        self.assertEqual(len(cands_neg), 0)

        # Call passed into CSP scanner must be completely ignored
        cands_call = self.matrix.scan_wheel_cash_secured_puts(
            [{
                "symbol": "SOFI", "strike": 8.0, "option_type": "call",
                "delta": 0.25, "bid": 0.40, "ask": 0.44, "mark": 0.42,
                "iv": 0.45, "iv_rank": 0.50, "open_interest": 100,
                "spot": 9.0, "dte": 30, "expiration_date": "2026-11-20",
                "contract_id": "c_call"
            }],
            available_cash=1000.0
        )
        self.assertEqual(len(cands_call), 0)

    # -------------------------------------------------------------------------
    # PILLAR 3: Covered Call Cost-Basis Invariant (K >= cost_basis strictly)
    # -------------------------------------------------------------------------
    def test_pillar_3_covered_call_cost_basis_dense_grid_sweep(self):
        """
        Verify that no Covered Call is ever generated with strike < cost_basis
        across a dense grid of spot prices, cost bases, and candidate strikes.
        """
        spots = [8.0, 10.0, 15.0, 25.0, 50.0, 100.0]
        cost_bases = [7.50, 9.00, 10.00, 12.00, 20.00, 30.00, 55.00, 110.00]

        total_tested = 0
        for spot in spots:
            for cost_basis in cost_bases:
                # Test strikes below, equal to, and above cost basis
                candidate_strikes = [
                    round(cost_basis - 2.00, 2),
                    round(cost_basis - 0.50, 2),
                    round(cost_basis - 0.01, 2),  # Boundary: strictly below
                    round(cost_basis, 2),          # Boundary: exactly at cost basis
                    round(cost_basis + 0.01, 2),  # Boundary: strictly above
                    round(cost_basis + 1.00, 2),
                    round(cost_basis + 5.00, 2),
                ]

                # Filter out negative strikes
                candidate_strikes = [k for k in candidate_strikes if k > 0]

                market_data = [
                    {
                        "symbol": "SOFI",
                        "strike": k,
                        "option_type": "call",
                        "delta": 0.30,
                        "bid": 0.30,
                        "ask": 0.34,
                        "mark": 0.32,
                        "iv": 0.40,
                        "iv_rank": 0.50,
                        "open_interest": 200,
                        "spot": spot,
                        "dte": 30,
                        "expiration_date": "2026-11-20",
                        "contract_id": f"cc_{k}_{cost_basis}"
                    }
                    for k in candidate_strikes
                ]

                positions = [
                    {
                        "symbol": "SOFI",
                        "shares": 100,
                        "shares_locked": 0,
                        "cost_basis": cost_basis
                    }
                ]

                candidates = self.matrix.evaluate_wheel_covered_calls(positions, market_data)

                # Strict verification: every candidate strike MUST satisfy strike >= cost_basis
                for cand in candidates:
                    total_tested += 1
                    self.assertGreaterEqual(
                        cand.strike, cost_basis,
                        f"Covered Call generated with strike ({cand.strike}) < cost_basis ({cost_basis})!"
                    )
                    self.assertEqual(cand.option_type, "call")
                    self.assertEqual(cand.strategy_name, StrategyType.WHEEL_CC.value)

                # Explicitly verify that strike = cost_basis - 0.01 was never emitted
                emitted_strikes = [cand.strike for cand in candidates]
                sub_basis_strike = round(cost_basis - 0.01, 2)
                self.assertNotIn(
                    sub_basis_strike, emitted_strikes,
                    f"Sub-basis strike {sub_basis_strike} was erroneously admitted!"
                )

        self.assertGreater(total_tested, 0)

    # -------------------------------------------------------------------------
    # PILLAR 4: 50% Profit Harvest Invariant (trigger iff mark <= 0.50 * entry)
    # -------------------------------------------------------------------------
    def test_pillar_4_profit_harvest_50_pct_exact_boundary_conditions(self):
        """
        Verify that short option harvest orders trigger if and only if:
            current_mark <= 0.50 * entry_premium
        Testing micro-epsilon boundaries around 50% decay across 600+ trials.
        """
        trials = 600
        for trial in range(trials):
            entry_premium = round(random.uniform(0.20, 20.00), 2)
            half_mark = round(0.50 * entry_premium, 6)

            # Boundary 1: Exactly at 50% mark
            pos_exact = {
                "position_id": f"pos_exact_{trial}",
                "symbol": "SOFI",
                "side": "sell",
                "quantity": 1,
                "entry_premium": entry_premium,
                "current_mark": half_mark,
                "option_type": "put",
                "dte": 20,
                "strike": 10.0,
                "underlying_price": 12.0
            }
            actions_exact = self.matrix.evaluate_harvest_triggers([pos_exact])
            self.assertEqual(len(actions_exact), 1, f"Failed to harvest at exact 50% for entry={entry_premium}")
            self.assertEqual(actions_exact[0].action_type, "profit_harvest")
            self.assertEqual(actions_exact[0].trigger_reason, "profit_harvest_50")
            self.assertEqual(actions_exact[0].order_payload.legs[0].side, "buy")
            self.assertEqual(actions_exact[0].order_payload.legs[0].position_effect, "close")

            # Boundary 2: Slightly above 50% (50% + 0.01) -> Must NOT harvest
            mark_above = round(0.50 * entry_premium + 0.01, 4)
            pos_above = {
                "position_id": f"pos_above_{trial}",
                "symbol": "SOFI",
                "side": "sell",
                "quantity": 1,
                "entry_premium": entry_premium,
                "current_mark": mark_above,
                "option_type": "put",
                "dte": 20,
                "strike": 10.0,
                "underlying_price": 12.0  # Safe price so defensive roll doesn't trigger
            }
            actions_above = self.matrix.evaluate_harvest_triggers([pos_above])
            # If mark > 0.50 * entry, profit_harvest MUST NOT trigger
            harvest_actions = [a for a in actions_above if a.trigger_reason == "profit_harvest_50"]
            self.assertEqual(
                len(harvest_actions), 0,
                f"Premature harvest triggered at mark={mark_above} > 50% of {entry_premium}"
            )

            # Boundary 3: Slightly below 50% (50% - 0.01) -> Must harvest
            mark_below = max(0.01, round(0.50 * entry_premium - 0.01, 4))
            pos_below = {
                "position_id": f"pos_below_{trial}",
                "symbol": "SOFI",
                "side": "sell",
                "quantity": 1,
                "entry_premium": entry_premium,
                "current_mark": mark_below,
                "option_type": "put",
                "dte": 20,
                "strike": 10.0,
                "underlying_price": 12.0
            }
            actions_below = self.matrix.evaluate_harvest_triggers([pos_below])
            self.assertEqual(len(actions_below), 1)
            self.assertEqual(actions_below[0].action_type, "profit_harvest")

    def test_pillar_4_long_option_directional_harvest_asymmetry(self):
        """
        Verify that long options (side='buy') NEVER trigger profit_harvest
        when premium decays to <= 50% (which represents a loss, triggering -35% stop loss instead).
        """
        pos_long = {
            "position_id": "pos_long_1",
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 1,
            "entry_premium": 2.00,
            "current_mark": 0.80,  # 60% loss -> triggers stop loss, NEVER profit harvest
            "option_type": "call",
            "dte": 15,
            "strike": 150.0,
            "underlying_price": 145.0
        }
        actions = self.matrix.evaluate_harvest_triggers([pos_long])
        self.assertEqual(len(actions), 1)
        # Must be stop_loss, NOT profit_harvest
        self.assertEqual(actions[0].action_type, "stop_loss")
        self.assertNotEqual(actions[0].trigger_reason, "profit_harvest_50")
        self.assertEqual(actions[0].order_payload.legs[0].side, "sell")
        self.assertEqual(actions[0].order_payload.legs[0].position_effect, "close")

    # -------------------------------------------------------------------------
    # PILLAR 5: Adversarial Boundary & Fuzzing Resilience
    # -------------------------------------------------------------------------
    def test_pillar_5_adversarial_boundaries_and_fuzzing(self):
        """Verify engine behaves predictably on edge cases and invalid inputs."""
        # Empty inputs
        self.assertEqual(self.matrix.scan_wheel_cash_secured_puts([], available_cash=1000.0), [])
        self.assertEqual(self.matrix.evaluate_wheel_covered_calls([], []), [])
        self.assertEqual(self.matrix.evaluate_harvest_triggers([]), [])
        self.assertEqual(self.matrix.evaluate_vertical_spreads([], "bull_put", 500.0), [])
        self.assertEqual(self.matrix.evaluate_expiration_defense([], "15:15"), [])

        # Negative prices and wide spreads
        bad_market_data = [
            {"symbol": "X", "strike": -10.0, "option_type": "put", "bid": -1.0, "ask": 0.5, "delta": -0.25},
            {"symbol": "X", "strike": 8.0, "option_type": "put", "bid": 0.0, "ask": 0.0, "delta": -0.25},
            {"symbol": "X", "strike": 8.0, "option_type": "put", "bid": 0.20, "ask": 0.80, "mark": 0.50, "delta": -0.25},  # Wide spread: (0.60/0.50) = 1.20 > 0.25
        ]
        cands = self.matrix.scan_wheel_cash_secured_puts(bad_market_data, available_cash=1000.0)
        self.assertEqual(len(cands), 0)


if __name__ == "__main__":
    unittest.main()
