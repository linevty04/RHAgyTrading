#!/usr/bin/env python3
"""
Empirical Challenge & Invariant Stress-Testing Suite for Milestone 3 Iteration 2.
Author: challenger_m3_iter2_1 (teamwork_preview_challenger)

This test suite executes empirical adversarial challenges against:
1. Vertical Spread Invariant:
   Max Profit + Max Loss == Spread Width * 100 * Quantity
   Strictly verified across 640+ randomized trials for Bull Put, Bear Call,
   Bull Call, and Bear Put spreads with 0 tolerance.
2. Cash Collateral Lock Invariant:
   Every CSP order strictly requires 100 * K collateral and never permits naked puts
   or exceeds available_cash across 500+ randomized trials.
3. Covered Call Cost-Basis Invariant:
   Zero covered calls ever generated with strike < cost_basis across dense grid sweep.
4. Null-Safety & Edge-Case Boundary Verification:
   - Feeds dictionaries with explicit None for EVERY field (strike, bid, ask, delta, iv,
     gamma, theta, vega, mark, spot, dte, quantity, option_id, etc.). Verifies 0 crashes.
   - Verifies emitted order legs never have option_id == 'None' or 'null'.
   - Verifies positions with quantity <= 0 emit 0 harvest and defense orders.
5. Expiration Defense & Time Parsing Adversarial Bounds:
   Validates 12-hr AM/PM formats and out-of-bounds timestamp rejections.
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
    parse_et_time_fraction,
    _safe_float,
    _safe_int,
    compute_multi_modal_rank_score,
    sort_strategy_candidates
)


class TestEmpiricalChallengerM3Iter2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bridge = RobinhoodOptionsBridge(mode="sim")
        cls.matrix = StrategyMatrix(account_number=cls.bridge.account_number, risk_free_rate=0.045)
        # Deterministic seed for repeatable adversarial verification
        random.seed(1337)

    def setUp(self):
        self.bridge.paper_broker.cash = 100000.0

    # -------------------------------------------------------------------------
    # 1. Vertical Spread Invariant: Max Profit + Max Loss == Width * 100 * Q
    # -------------------------------------------------------------------------
    def test_vertical_spread_invariant_640_randomized_trials(self):
        """
        Stress-test that:
            Max Profit + Max Loss == Spread Width * 100 * Quantity
        strictly holds across 640 randomized strike/premium combinations for:
        - Bull Put Credit Spreads
        - Bear Call Credit Spreads
        - Bull Call Debit Spreads
        - Bear Put Debit Spreads
        with 0 tolerance.
        """
        spread_configs = [
            ("bull_put", "put", "credit"),
            ("bear_call", "call", "credit"),
            ("bull_call", "call", "debit"),
            ("bear_put", "put", "debit")
        ]

        trials_per_type = 160  # 4 * 160 = 640 trials
        total_validated = 0
        tolerance = 1e-4

        for spread_name, opt_type, expected_dir in spread_configs:
            for trial in range(trials_per_type):
                k_low = round(random.uniform(5.0, 150.0), 2)
                width = round(random.choice([0.5, 1.0, 1.5, 2.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0]), 2)
                k_high = round(k_low + width, 2)
                actual_width = round(k_high - k_low, 4)
                if actual_width <= 0.0:
                    continue

                target_flow = round(random.uniform(0.05, actual_width * 0.85), 2)
                if target_flow <= 0.01 or target_flow >= actual_width:
                    target_flow = round(actual_width * 0.50, 2)

                if spread_name == "bull_put":
                    short_bid = round(target_flow + random.uniform(0.10, 2.00), 2)
                    short_ask = round(short_bid + 0.05, 2)
                    long_ask = round(short_bid - target_flow, 2)
                    long_bid = max(0.01, round(long_ask - 0.05, 2))
                elif spread_name == "bear_call":
                    short_bid = round(target_flow + random.uniform(0.10, 2.00), 2)
                    short_ask = round(short_bid + 0.05, 2)
                    long_ask = round(short_bid - target_flow, 2)
                    long_bid = max(0.01, round(long_ask - 0.05, 2))
                elif spread_name == "bull_call":
                    short_bid = round(random.uniform(0.10, 2.00), 2)
                    short_ask = round(short_bid + 0.05, 2)
                    long_ask = round(short_bid + target_flow, 2)
                    long_bid = max(0.01, round(long_ask - 0.05, 2))
                else:  # bear_put
                    short_bid = round(random.uniform(0.10, 2.00), 2)
                    short_ask = round(short_bid + 0.05, 2)
                    long_ask = round(short_bid + target_flow, 2)
                    long_bid = max(0.01, round(long_ask - 0.05, 2))

                low_id = f"c_low_{spread_name}_{trial}"
                high_id = f"c_high_{spread_name}_{trial}"

                self.bridge.feed._contract_registry[low_id] = {
                    "strike_price": k_low,
                    "option_type": opt_type,
                    "symbol": "CHALLENGE"
                }
                self.bridge.feed._contract_registry[high_id] = {
                    "strike_price": k_high,
                    "option_type": opt_type,
                    "symbol": "CHALLENGE"
                }

                c_low_data = {
                    "symbol": "CHALLENGE",
                    "strike": k_low,
                    "option_type": opt_type,
                    "bid": long_bid if spread_name in ("bull_put", "bull_call") else short_bid,
                    "ask": long_ask if spread_name in ("bull_put", "bull_call") else short_ask,
                    "mark": round((long_bid + long_ask) / 2.0, 2),
                    "iv": 0.35,
                    "open_interest": 300,
                    "spot": (k_low + k_high) / 2.0,
                    "dte": 30,
                    "expiration_date": "2026-11-20",
                    "contract_id": low_id
                }
                c_high_data = {
                    "symbol": "CHALLENGE",
                    "strike": k_high,
                    "option_type": opt_type,
                    "bid": short_bid if spread_name in ("bull_put", "bull_call") else long_bid,
                    "ask": short_ask if spread_name in ("bull_put", "bull_call") else long_ask,
                    "mark": round((short_bid + short_ask) / 2.0, 2),
                    "iv": 0.35,
                    "open_interest": 300,
                    "spot": (k_low + k_high) / 2.0,
                    "dte": 30,
                    "expiration_date": "2026-11-20",
                    "contract_id": high_id
                }

                candidates = self.matrix.evaluate_vertical_spreads(
                    chain_data=[c_low_data, c_high_data],
                    spread_type=spread_name,
                    max_risk=50000.0
                )

                if candidates:
                    cand = candidates[0]
                    total_validated += 1
                    qty = cand.order_payload.quantity
                    self.assertGreaterEqual(qty, 1)

                    spread_width = abs(cand.strike - cand.secondary_strike)
                    expected_sum = round(spread_width * 100.0 * qty, 2)
                    actual_sum = round(cand.max_profit + cand.max_loss, 2)

                    err = abs(actual_sum - expected_sum)
                    self.assertLess(
                        err, tolerance,
                        f"Vertical Spread Invariant violated for {spread_name} trial {trial}: "
                        f"max_profit={cand.max_profit}, max_loss={cand.max_loss}, "
                        f"actual_sum={actual_sum}, expected_sum={expected_sum}, width={spread_width}"
                    )

                    # Multi-quantity invariant scaling
                    for test_q in (2, 5, 10, 25):
                        scaled_profit = cand.max_profit * test_q
                        scaled_loss = cand.max_loss * test_q
                        scaled_sum = round(scaled_profit + scaled_loss, 2)
                        scaled_expected = round(spread_width * 100.0 * test_q, 2)
                        self.assertLess(
                            abs(scaled_sum - scaled_expected), tolerance,
                            f"Quantity scaling {test_q} failed invariant!"
                        )

                    # Verify legs and direction
                    self.assertEqual(len(cand.order_payload.legs), 2)
                    self.assertEqual(cand.order_payload.direction, expected_dir)

                    # Simulated review on PaperBroker
                    review = self.bridge.review_order(cand.order_payload.to_dict())
                    self.assertTrue(review.get("can_place"), f"Review failed: {review}")

        self.assertGreaterEqual(total_validated, 500, f"Expected >= 500 validated spreads, got {total_validated}")

    # -------------------------------------------------------------------------
    # 2. Cash Collateral Lock Invariant: Exactly 100 * K, no naked puts
    # -------------------------------------------------------------------------
    def test_cash_collateral_lock_invariant_500_trials(self):
        """
        Verify that every CSP order requires exactly 100 * K collateral,
        never permits naked puts, and never exceeds available_cash across 500+ trials.
        """
        trials = 500
        for trial in range(trials):
            strike = round(random.uniform(5.0, 12.0), 2)
            delta = round(random.uniform(-0.35, -0.20), 2)
            spot = round(strike * random.uniform(1.10, 1.40), 2)
            required_collateral = round(100.0 * strike, 2)
            cid = f"csp_iter2_{trial}"

            self.bridge.feed._contract_registry[cid] = {
                "strike_price": strike,
                "option_type": "put",
                "symbol": "SOFI"
            }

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
                "open_interest": 150,
                "spot": spot,
                "dte": 30,
                "expiration_date": "2026-11-20",
                "contract_id": cid
            }

            # 1. Underfunded regime: cash < 100 * K (must emit 0 candidates)
            underfunded_cash = round(required_collateral - random.uniform(0.01, 100.0), 2)
            under_cands = self.matrix.scan_wheel_cash_secured_puts([market_item], available_cash=underfunded_cash)
            self.assertEqual(len(under_cands), 0, f"Underfunded CSP admitted with cash {underfunded_cash} < {required_collateral}")

            # 2. Fully funded regime: cash >= 100 * K
            funded_cash = round(required_collateral + random.uniform(0.0, 500.0), 2)
            cands = self.matrix.scan_wheel_cash_secured_puts([market_item], available_cash=funded_cash)
            self.assertGreaterEqual(len(cands), 1)

            cand = cands[0]
            # Exact 100 * strike collateral requirement
            self.assertAlmostEqual(cand.collateral_required, required_collateral, places=4)
            self.assertLessEqual(cand.collateral_required, funded_cash + 1e-6)

            # Strict Put side sell (never buy, never call)
            self.assertEqual(cand.option_type, "put")
            self.assertEqual(cand.order_payload.legs[0].side, "sell")
            self.assertEqual(cand.order_payload.legs[0].position_effect, "open")

            # Paper broker validation
            self.bridge.paper_broker.cash = funded_cash
            review = self.bridge.review_order(cand.order_payload.to_dict())
            self.assertTrue(review.get("can_place"))
            self.assertAlmostEqual(review.get("collateral_required"), required_collateral, places=4)

    # -------------------------------------------------------------------------
    # 3. Covered Call Cost-Basis Invariant: Strike >= cost_basis
    # -------------------------------------------------------------------------
    def test_covered_call_cost_basis_invariant_grid(self):
        """
        Verify that no Covered Call is ever generated with strike < cost_basis
        across a dense grid of spot prices, cost bases, and candidate strikes.
        """
        spots = [6.0, 10.0, 15.0, 30.0, 75.0]
        cost_bases = [5.50, 9.00, 10.00, 14.50, 25.00, 70.00]

        total_tested = 0
        for spot in spots:
            for cost_basis in cost_bases:
                candidate_strikes = [
                    round(cost_basis - 3.00, 2),
                    round(cost_basis - 0.50, 2),
                    round(cost_basis - 0.01, 2),  # Boundary: strictly below
                    round(cost_basis, 2),          # Boundary: exactly at cost basis
                    round(cost_basis + 0.01, 2),  # Boundary: strictly above
                    round(cost_basis + 1.00, 2),
                    round(cost_basis + 5.00, 2),
                ]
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

                for cand in candidates:
                    total_tested += 1
                    self.assertGreaterEqual(
                        cand.strike, cost_basis,
                        f"Covered Call emitted with strike {cand.strike} < cost_basis {cost_basis}"
                    )
                    self.assertEqual(cand.option_type, "call")
                    self.assertEqual(cand.strategy_name, StrategyType.WHEEL_CC.value)

                # Ensure boundary strike cost_basis - 0.01 was never emitted
                emitted_strikes = [cand.strike for cand in candidates]
                sub_basis_k = round(cost_basis - 0.01, 2)
                self.assertNotIn(sub_basis_k, emitted_strikes)

        self.assertGreater(total_tested, 0)

    # -------------------------------------------------------------------------
    # 4. Null-Safety: Explicit None for Every Field (0 Unhandled Exceptions)
    # -------------------------------------------------------------------------
    def test_null_safety_explicit_none_every_field(self):
        """
        Feed dictionaries with explicit None for every single field:
        (strike, bid, ask, delta, iv, gamma, theta, vega, mark, spot, dte, quantity, option_id, etc.)
        Verify 0 unhandled exceptions across all StrategyMatrix methods.
        """
        all_none_dict = {
            "strike": None,
            "strike_price": None,
            "bid": None,
            "bid_price": None,
            "ask": None,
            "ask_price": None,
            "delta": None,
            "iv": None,
            "implied_volatility": None,
            "gamma": None,
            "theta": None,
            "vega": None,
            "mark": None,
            "spot": None,
            "spot_price": None,
            "underlying_price": None,
            "dte": None,
            "dte_days": None,
            "days_to_expiration": None,
            "quantity": None,
            "contracts": None,
            "option_id": None,
            "contract_id": None,
            "id": None,
            "position_id": None,
            "symbol": None,
            "option_type": None,
            "type": None,
            "open_interest": None,
            "sentiment": None,
            "side": None,
            "entry_price": None,
            "entry_premium": None,
            "current_mark": None,
            "current_price": None,
            "cost_basis": None,
            "shares": None,
            "shares_held": None,
            "shares_locked": None,
            "high_water_mark": None
        }

        # 1. Internal contract parser returns None gracefully
        res = self.matrix._parse_contract_data(all_none_dict)
        self.assertIsNone(res)

        # 2. CSP Scanner: 0 exceptions, 0 candidates
        csp_res = self.matrix.scan_wheel_cash_secured_puts([all_none_dict], available_cash=1000.0)
        self.assertEqual(csp_res, [])

        # 3. Covered Call Scanner: 0 exceptions, 0 candidates
        cc_res = self.matrix.evaluate_wheel_covered_calls([all_none_dict], [all_none_dict])
        self.assertEqual(cc_res, [])

        # 4. Harvest Triggers: 0 exceptions, 0 actions
        h_res = self.matrix.evaluate_harvest_triggers([all_none_dict])
        self.assertEqual(h_res, [])

        # 5. Expiration Defense: 0 exceptions, 0 actions
        d_res = self.matrix.evaluate_expiration_defense([all_none_dict], "15:05")
        self.assertEqual(d_res, [])

        # 6. Momentum Breakouts: 0 exceptions, 0 candidates
        m_res = self.matrix.scan_momentum_breakouts(
            [all_none_dict],
            catalysts=[{"symbol": None, "sentiment": None}],
            ofi_data={"": {"ofi": None}},
            available_cash=1000.0
        )
        self.assertEqual(m_res, [])

        # 7. Vertical Spreads: 0 exceptions, 0 candidates
        for st in ("bull_put", "bear_call", "bull_call", "bear_put"):
            v_res = self.matrix.evaluate_vertical_spreads([all_none_dict, all_none_dict], st, 1000.0)
            self.assertEqual(v_res, [])

        # 8. Feed a list of 50 all-None dictionaries
        bulk_none = [dict(all_none_dict) for _ in range(50)]
        self.assertEqual(self.matrix.scan_wheel_cash_secured_puts(bulk_none, 1000.0), [])
        self.assertEqual(self.matrix.evaluate_harvest_triggers(bulk_none), [])
        self.assertEqual(self.matrix.evaluate_expiration_defense(bulk_none, "15:00"), [])

    # -------------------------------------------------------------------------
    # 5. Order Leg Option ID Never Literal String "None"
    # -------------------------------------------------------------------------
    def test_emitted_order_legs_never_have_option_id_none_string(self):
        """
        Verify that emitted order legs NEVER contain option_id == 'None', 'none', 'null', or empty.
        Tested across:
        - Harvest triggers (profit harvest)
        - Expiration defense
        - Tactical Wheel CSP
        - Tactical Wheel CC
        - Vertical Spreads
        - Momentum Breakouts
        """
        # A. Harvest triggers with option_id=None
        p_harvest = {
            "position_id": "pos_valid_h1",
            "symbol": "SOFI",
            "side": "sell",
            "quantity": 1,
            "entry_premium": 1.00,
            "current_mark": 0.40,  # 60% decay -> triggers profit harvest
            "option_id": None,
            "contract_id": None,
            "dte": 10,
            "strike": 10.0,
            "spot": 12.0
        }
        h_actions = self.matrix.evaluate_harvest_triggers([p_harvest])
        self.assertEqual(len(h_actions), 1)
        leg_opt_id = h_actions[0].order_payload.legs[0].option_id
        self.assertNotEqual(leg_opt_id, "None")
        self.assertNotEqual(leg_opt_id, "null")
        self.assertEqual(leg_opt_id, "pos_valid_h1")

        # B. Expiration defense with option_id="None" string literal
        p_defense = {
            "position_id": "pos_valid_d1",
            "symbol": "SOFI",
            "side": "sell",
            "quantity": 1,
            "entry_premium": 1.00,
            "current_mark": 0.10,
            "option_id": "None",  # String literal None
            "contract_id": "None",
            "dte": 0,
            "strike": 10.0,
            "spot": 12.0
        }
        d_actions = self.matrix.evaluate_expiration_defense([p_defense], "15:05")
        self.assertEqual(len(d_actions), 1)
        def_opt_id = d_actions[0].order_payload.legs[0].option_id
        self.assertNotEqual(def_opt_id, "None")
        self.assertNotEqual(def_opt_id, "null")
        self.assertEqual(def_opt_id, "pos_valid_d1")

        # C. Tactical Wheel CSP with option_id=None
        csp_data = [{
            "symbol": "SOFI", "strike": 10.0, "option_type": "put", "spot": 12.0,
            "bid": 0.40, "ask": 0.44, "delta": -0.25, "dte": 30,
            "contract_id": None, "option_id": None
        }]
        csps = self.matrix.scan_wheel_cash_secured_puts(csp_data, available_cash=1500.0)
        self.assertEqual(len(csps), 1)
        csp_leg_id = csps[0].order_payload.legs[0].option_id
        self.assertNotEqual(csp_leg_id, "None")
        self.assertNotEqual(csp_leg_id, "null")
        self.assertGreater(len(csp_leg_id), 0)

        # D. Tactical Wheel CC with option_id=None
        cc_positions = [{"symbol": "SOFI", "shares": 100, "cost_basis": 9.0}]
        cc_data = [{
            "symbol": "SOFI", "strike": 10.0, "option_type": "call", "spot": 10.0,
            "bid": 0.40, "ask": 0.44, "delta": 0.30, "dte": 30,
            "contract_id": None, "option_id": None
        }]
        ccs = self.matrix.evaluate_wheel_covered_calls(cc_positions, cc_data)
        self.assertEqual(len(ccs), 1)
        cc_leg_id = ccs[0].order_payload.legs[0].option_id
        self.assertNotEqual(cc_leg_id, "None")
        self.assertNotEqual(cc_leg_id, "null")
        self.assertGreater(len(cc_leg_id), 0)

        # E. Vertical Spread with option_id=None
        c_low = {
            "symbol": "SOFI", "strike": 9.0, "option_type": "put", "bid": 0.20, "ask": 0.22,
            "delta": -0.20, "dte": 30, "expiration_date": "2026-11-20", "contract_id": None
        }
        c_high = {
            "symbol": "SOFI", "strike": 10.0, "option_type": "put", "bid": 0.60, "ask": 0.65,
            "delta": -0.30, "dte": 30, "expiration_date": "2026-11-20", "contract_id": None
        }
        spreads = self.matrix.evaluate_vertical_spreads([c_low, c_high], "bull_put", 500.0)
        self.assertEqual(len(spreads), 1)
        for leg in spreads[0].order_payload.legs:
            self.assertNotEqual(leg.option_id, "None")
            self.assertNotEqual(leg.option_id, "null")
            self.assertGreater(len(leg.option_id), 0)

        # F. Momentum Breakout with option_id=None
        moms = self.matrix.scan_momentum_breakouts(
            [{
                "symbol": "SOFI", "strike": 12.0, "option_type": "call", "spot": 11.0,
                "bid": 0.50, "ask": 0.55, "delta": 0.35, "dte": 30, "contract_id": None
            }],
            catalysts=[{"symbol": "SOFI", "sentiment": 0.85}],
            ofi_data={"SOFI": {"ofi": 0.70}},
            available_cash=1000.0
        )
        self.assertEqual(len(moms), 1)
        mom_leg_id = moms[0].order_payload.legs[0].option_id
        self.assertNotEqual(mom_leg_id, "None")
        self.assertNotEqual(mom_leg_id, "null")
        self.assertGreater(len(mom_leg_id), 0)

    # -------------------------------------------------------------------------
    # 6. Non-Positive Quantity Invariant: Quantity <= 0 Emits 0 Orders
    # -------------------------------------------------------------------------
    def test_non_positive_quantity_emits_zero_harvest_and_defense_orders(self):
        """
        Verify that positions with quantity <= 0 (quantity=0, -1, -100)
        emit 0 harvest orders and 0 expiration defense orders across all trigger types.
        """
        for test_qty in (0, -1, -5, -100):
            # Short position eligible for 50% profit harvest
            pos_short = {
                "position_id": f"pos_q_{test_qty}",
                "symbol": "SOFI",
                "side": "sell",
                "quantity": test_qty,
                "entry_premium": 2.00,
                "current_mark": 0.50,  # 75% decay
                "dte": 15,
                "strike": 10.0,
                "spot": 12.0
            }
            h_short = self.matrix.evaluate_harvest_triggers([pos_short])
            self.assertEqual(
                len(h_short), 0,
                f"Harvest trigger fired for non-positive quantity={test_qty}"
            )

            # Long position eligible for -35% stop loss
            pos_long = {
                "position_id": f"pos_ql_{test_qty}",
                "symbol": "SOFI",
                "side": "buy",
                "quantity": test_qty,
                "entry_premium": 2.00,
                "current_mark": 0.80,  # -60% loss
                "dte": 15,
                "strike": 10.0,
                "spot": 12.0
            }
            h_long = self.matrix.evaluate_harvest_triggers([pos_long])
            self.assertEqual(
                len(h_long), 0,
                f"Stop loss fired for non-positive quantity={test_qty}"
            )

            # 0 DTE position eligible for expiration defense at 15:15 ET
            pos_defense = {
                "position_id": f"pos_qd_{test_qty}",
                "symbol": "SOFI",
                "side": "sell",
                "quantity": test_qty,
                "entry_premium": 1.00,
                "current_mark": 0.20,
                "dte": 0,
                "strike": 10.0,
                "spot": 12.0
            }
            d_res = self.matrix.evaluate_expiration_defense([pos_defense], "15:15")
            self.assertEqual(
                len(d_res), 0,
                f"Expiration defense fired for non-positive quantity={test_qty}"
            )

    # -------------------------------------------------------------------------
    # 7. Time Parsing & Expiration Defense Bounds
    # -------------------------------------------------------------------------
    def test_parse_et_time_fraction_adversarial_matrix(self):
        """
        Verify parse_et_time_fraction handles 12-hr AM/PM, bounds checking,
        and invalid inputs safely.
        """
        # Valid 24-hr and 12-hr formats
        self.assertAlmostEqual(parse_et_time_fraction("15:00"), 15.0)
        self.assertAlmostEqual(parse_et_time_fraction("15:30"), 15.5)
        self.assertAlmostEqual(parse_et_time_fraction("3:00 PM"), 15.0)
        self.assertAlmostEqual(parse_et_time_fraction("3:30 pm"), 15.5)
        self.assertAlmostEqual(parse_et_time_fraction("12:00 PM"), 12.0)
        self.assertAlmostEqual(parse_et_time_fraction("12:00 AM"), 0.0)
        self.assertAlmostEqual(parse_et_time_fraction("9:30 AM"), 9.5)
        self.assertAlmostEqual(parse_et_time_fraction("2026-10-07T15:05:00-04:00"), 15.0833, places=3)

        # Out of bounds / invalid inputs -> returns 0.0 safely
        self.assertEqual(parse_et_time_fraction("25:00"), 0.0)
        self.assertEqual(parse_et_time_fraction("14:75"), 0.0)
        self.assertEqual(parse_et_time_fraction("13:00 PM"), 0.0)  # Invalid 12-hr format
        self.assertEqual(parse_et_time_fraction(""), 0.0)
        self.assertEqual(parse_et_time_fraction("invalid"), 0.0)
        self.assertEqual(parse_et_time_fraction(None), 0.0)


if __name__ == "__main__":
    unittest.main()
