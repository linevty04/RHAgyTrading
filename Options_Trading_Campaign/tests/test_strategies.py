"""
Comprehensive Unit Test Suite for Milestone 3 Quantitative Options Strategy Matrix
Testing options_strategies.py against all requirements in ORIGINAL_REQUEST.md,
PROJECT.md, and spec_miner_m3_contracts survey reports.

Covers:
1. TestTacticalWheelCSP: Strike corridor $5-$12, Delta [-0.20, -0.35], IV Rank >= 35%, Collateral locks, POP >= 70%.
2. TestTacticalWheelCoveredCall: 100-share requirement, cost-basis protection (K >= cost_basis), Delta [0.20, 0.40].
3. TestHarvestTriggers: 50% profit-taking harvest on short options, defensive roll on tested puts, holding when < 50%.
4. TestMomentumBreakouts: Sentiment/OFI triggers, -35% stop-loss, trailing take-profit (+50%, +100%, +200%), Quarter-Kelly budget.
5. TestVerticalSpreads: Bull Put Credit, Bear Call Credit, debit spreads, theoretical invariants (Max Profit + Max Loss == W * 100).
6. TestExpirationDefense: Triggers at 15:00 ET for 0 DTE, ignores pre-15:00 ET and non-0 DTE, ISO ET timestamp parsing.
7. TestRankingAndOrderPayloads: Multi-modal ranking formula precision, deterministic tie-breaking, subscriptable dataclasses, bridge review_order validation.
"""

import math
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
    sort_strategy_candidates,
    parse_et_time_fraction
)


class TestTacticalWheelCSP(unittest.TestCase):
    """Class 1: Tactical Wheel Cash-Secured Put (CSP) Scanner Verification."""

    def setUp(self) -> None:
        self.matrix = StrategyMatrix(account_number="YOUR_RH_ACCOUNT_ID", risk_free_rate=0.045)

    def test_wheel_csp_strike_corridor_filtering(self) -> None:
        """Verify strike corridor $5.00 <= strike <= $12.00 filtering boundary behavior."""
        strikes = [4.50, 5.00, 7.50, 10.00, 12.00, 12.50]
        market_data = [
            {
                "symbol": "SOFI",
                "strike": k,
                "option_type": "put",
                "delta": -0.25,
                "bid": 0.40,
                "ask": 0.44,
                "mark": 0.42,
                "iv": 0.50,
                "iv_rank": 0.45,
                "open_interest": 100,
                "spot": k * 1.10,
                "dte": 30,
                "expiration_date": "2026-11-06",
                "contract_id": f"put_{k}"
            }
            for k in strikes
        ]

        # Available cash = $1,500 ensures strikes up to $12.00 are collateralized
        candidates = self.matrix.scan_wheel_cash_secured_puts(market_data, available_cash=1500.0)
        emitted_strikes = [c.strike for c in candidates]

        # Strikes 5.00, 7.50, 10.00, 12.00 must be accepted
        self.assertIn(5.00, emitted_strikes)
        self.assertIn(7.50, emitted_strikes)
        self.assertIn(10.00, emitted_strikes)
        self.assertIn(12.00, emitted_strikes)

        # Strikes 4.50 (< 5.00) and 12.50 (> 12.00) must be rejected
        self.assertNotIn(4.50, emitted_strikes)
        self.assertNotIn(12.50, emitted_strikes)

    def test_wheel_csp_delta_corridor_filtering(self) -> None:
        """Verify Delta corridor |Delta| in [0.20, 0.35] filtering."""
        deltas = [-0.15, -0.20, -0.28, -0.35, -0.42]
        market_data = [
            {
                "symbol": "SOFI",
                "strike": 9.0,
                "option_type": "put",
                "delta": d,
                "bid": 0.35,
                "ask": 0.39,
                "mark": 0.37,
                "iv": 0.50,
                "iv_rank": 0.45,
                "open_interest": 100,
                "spot": 9.5,
                "dte": 30,
                "expiration_date": "2026-11-06",
                "contract_id": f"put_d_{d}"
            }
            for d in deltas
        ]

        candidates = self.matrix.scan_wheel_cash_secured_puts(market_data, available_cash=1000.0)
        emitted_deltas = [round(c.delta, 2) for c in candidates]

        self.assertIn(-0.20, emitted_deltas)
        self.assertIn(-0.28, emitted_deltas)
        self.assertIn(-0.35, emitted_deltas)
        self.assertNotIn(-0.15, emitted_deltas)
        self.assertNotIn(-0.42, emitted_deltas)

    def test_wheel_csp_iv_rank_floor(self) -> None:
        """Verify IV Rank floor >= 35% (0.35)."""
        iv_ranks = [0.20, 0.34, 0.35, 0.55]
        market_data = [
            {
                "symbol": "SOFI",
                "strike": 9.0,
                "option_type": "put",
                "delta": -0.25,
                "bid": 0.35,
                "ask": 0.39,
                "mark": 0.37,
                "iv": 0.50,
                "iv_rank": r,
                "open_interest": 100,
                "spot": 9.5,
                "dte": 30,
                "expiration_date": "2026-11-06",
                "contract_id": f"put_r_{r}"
            }
            for r in iv_ranks
        ]

        candidates = self.matrix.scan_wheel_cash_secured_puts(market_data, available_cash=1000.0)
        emitted_ranks = [round(c.iv_rank, 2) for c in candidates if c.iv_rank is not None]

        self.assertIn(0.35, emitted_ranks)
        self.assertIn(0.55, emitted_ranks)
        self.assertNotIn(0.20, emitted_ranks)
        self.assertNotIn(0.34, emitted_ranks)

    def test_wheel_csp_cash_collateral_assertion(self) -> None:
        """Verify cash collateral lock assertion: 100 * strike <= available_cash."""
        market_data = [
            {
                "symbol": "SOFI",
                "strike": 10.0,
                "option_type": "put",
                "delta": -0.25,
                "bid": 0.40,
                "ask": 0.44,
                "mark": 0.42,
                "iv": 0.50,
                "iv_rank": 0.45,
                "open_interest": 100,
                "spot": 10.5,
                "dte": 30,
                "expiration_date": "2026-11-06",
                "contract_id": "put_k10"
            }
        ]

        # Case A: Available cash $800 < $1,000 required -> rejected
        cands_under = self.matrix.scan_wheel_cash_secured_puts(market_data, available_cash=800.0)
        self.assertEqual(len(cands_under), 0)

        # Case B: Available cash $1,000 == $1,000 required -> accepted
        cands_exact = self.matrix.scan_wheel_cash_secured_puts(market_data, available_cash=1000.0)
        self.assertEqual(len(cands_exact), 1)
        self.assertEqual(cands_exact[0].collateral_required, 1000.0)

    def test_wheel_csp_pop_floor_filtering(self) -> None:
        """Verify that CSP candidate requires POP >= 70% (0.70)."""
        market_data = [
            {
                "symbol": "SOFI",
                "strike": 9.0,
                "option_type": "put",
                "delta": -0.22,
                "bid": 0.35,
                "ask": 0.39,
                "mark": 0.37,
                "iv": 0.45,
                "iv_rank": 0.40,
                "open_interest": 150,
                "spot": 10.0,
                "dte": 30,
                "expiration_date": "2026-11-06",
                "contract_id": "put_pop_ok"
            }
        ]
        candidates = self.matrix.scan_wheel_cash_secured_puts(market_data, available_cash=1000.0)
        self.assertGreaterEqual(len(candidates), 1)
        for c in candidates:
            self.assertGreaterEqual(c.pop, 0.70)

    def test_wheel_csp_order_payload_structure(self) -> None:
        """Verify emitted order payload conforms to Robinhood Bridge specification."""
        market_data = [
            {
                "symbol": "SOFI",
                "strike": 9.0,
                "option_type": "put",
                "delta": -0.25,
                "bid": 0.40,
                "ask": 0.44,
                "mark": 0.42,
                "iv": 0.50,
                "iv_rank": 0.45,
                "open_interest": 100,
                "spot": 9.5,
                "dte": 30,
                "expiration_date": "2026-11-06",
                "contract_id": "sofi_put_9"
            }
        ]
        candidates = self.matrix.scan_wheel_cash_secured_puts(market_data, available_cash=1000.0)
        self.assertEqual(len(candidates), 1)
        cand = candidates[0]
        payload = cand.order_payload

        self.assertEqual(len(payload.legs), 1)
        leg = payload.legs[0]
        self.assertEqual(leg.side, "sell")
        self.assertEqual(leg.position_effect, "open")
        self.assertEqual(leg.option_id, "sofi_put_9")
        self.assertEqual(payload.quantity, 1)
        self.assertEqual(payload.type, "limit")
        self.assertEqual(payload.direction, "credit")
        self.assertEqual(payload.price, 0.40)


class TestTacticalWheelCoveredCall(unittest.TestCase):
    """Class 2: Tactical Wheel Covered Call (CC) Seller Verification."""

    def setUp(self) -> None:
        self.matrix = StrategyMatrix(account_number="YOUR_RH_ACCOUNT_ID")

    def test_covered_call_cost_basis_protection(self) -> None:
        """
        Verify strict Cost-Basis Protection: strike >= cost_basis.
        If underlying shares acquired at $10.50, strikes < $10.50 are strictly rejected.
        """
        equity_positions = [
            {"symbol": "SOFI", "shares": 100, "cost_basis": 10.50}
        ]
        strikes = [9.50, 10.00, 10.50, 11.00, 12.00]
        market_data = [
            {
                "symbol": "SOFI",
                "strike": k,
                "option_type": "call",
                "delta": 0.30,
                "bid": 0.35,
                "ask": 0.40,
                "mark": 0.375,
                "iv": 0.45,
                "dte": 30,
                "expiration_date": "2026-11-06",
                "contract_id": f"call_{k}",
                "spot": 10.2
            }
            for k in strikes
        ]

        candidates = self.matrix.evaluate_wheel_covered_calls(equity_positions, market_data)
        emitted_strikes = [c.strike for c in candidates]

        # Strikes 10.50, 11.00, 12.00 must be accepted
        self.assertIn(10.50, emitted_strikes)
        self.assertIn(11.00, emitted_strikes)
        self.assertIn(12.00, emitted_strikes)

        # Strikes 9.50 and 10.00 (< 10.50 cost basis) must be strictly rejected
        self.assertNotIn(9.50, emitted_strikes)
        self.assertNotIn(10.00, emitted_strikes)

    def test_covered_call_insufficient_shares(self) -> None:
        """Verify that holding < 100 shares emits 0 Covered Call candidates."""
        equity_positions = [
            {"symbol": "SOFI", "shares": 90, "cost_basis": 8.00}
        ]
        market_data = [
            {
                "symbol": "SOFI",
                "strike": 9.0,
                "option_type": "call",
                "delta": 0.30,
                "bid": 0.35,
                "ask": 0.40,
                "mark": 0.375,
                "iv": 0.45,
                "dte": 30,
                "expiration_date": "2026-11-06",
                "contract_id": "call_9",
                "spot": 8.5
            }
        ]
        candidates = self.matrix.evaluate_wheel_covered_calls(equity_positions, market_data)
        self.assertEqual(len(candidates), 0)

    def test_covered_call_locked_shares_deduction(self) -> None:
        """Verify that resting CC commitments deduct from eligible shares."""
        # Case A: 100 held, 100 locked -> 0 uncommitted shares -> 0 candidates
        positions_locked = [
            {"symbol": "SOFI", "shares": 100, "shares_locked": 100, "cost_basis": 8.00}
        ]
        market_data = [
            {
                "symbol": "SOFI",
                "strike": 9.0,
                "option_type": "call",
                "delta": 0.30,
                "bid": 0.35,
                "ask": 0.40,
                "mark": 0.375,
                "iv": 0.45,
                "dte": 30,
                "expiration_date": "2026-11-06",
                "contract_id": "call_9",
                "spot": 8.5
            }
        ]
        candidates = self.matrix.evaluate_wheel_covered_calls(positions_locked, market_data)
        self.assertEqual(len(candidates), 0)

        # Case B: 200 held, 100 locked -> 100 uncommitted shares -> 1 contract candidate
        positions_partial = [
            {"symbol": "SOFI", "shares": 200, "shares_locked": 100, "cost_basis": 8.00}
        ]
        cands_partial = self.matrix.evaluate_wheel_covered_calls(positions_partial, market_data)
        self.assertEqual(len(cands_partial), 1)
        self.assertEqual(cands_partial[0].order_payload.quantity, 1)


class TestHarvestTriggers(unittest.TestCase):
    """Class 3: Automated Harvest & Exit Trigger Verification."""

    def setUp(self) -> None:
        self.matrix = StrategyMatrix(account_number="YOUR_RH_ACCOUNT_ID")

    def test_short_position_50_pct_profit_harvest(self) -> None:
        """Verify automated 50% profit-taking harvest on short options."""
        # Short CSP entered at $0.80 premium
        pos_entry_80 = PositionState(
            position_id="pos_csp_1",
            symbol="SOFI",
            option_type="put",
            strike=9.0,
            quantity=1,
            side="sell",
            entry_premium=0.80,
            current_mark=0.50,  # 37.5% profit (< 50%) -> should NOT trigger
            option_id="opt_csp_1"
        )
        actions_a = self.matrix.evaluate_harvest_triggers([pos_entry_80])
        self.assertEqual(len(actions_a), 0)

        # Mark drops to $0.40 (exactly 50% profit) -> SHOULD trigger
        pos_entry_80.current_mark = 0.40
        actions_b = self.matrix.evaluate_harvest_triggers([pos_entry_80])
        self.assertEqual(len(actions_b), 1)
        act = actions_b[0]
        self.assertEqual(act.action_type, "profit_harvest")
        self.assertEqual(act.action_type, "buy_to_close")  # Bidirectional equivalence check
        self.assertEqual(act.trigger_reason, "profit_harvest_50")
        self.assertEqual(act.pnl_pct, 50.0)
        self.assertEqual(act.order_payload.legs[0].side, "buy")
        self.assertEqual(act.order_payload.legs[0].position_effect, "close")

        # Mark drops to $0.20 (75% profit) -> SHOULD trigger
        pos_entry_80.current_mark = 0.20
        actions_c = self.matrix.evaluate_harvest_triggers([pos_entry_80])
        self.assertEqual(len(actions_c), 1)
        self.assertEqual(actions_c[0].action_type, "profit_harvest")

    def test_momentum_long_35_pct_stop_loss(self) -> None:
        """Verify strict -35% premium stop-loss on long option positions."""
        # Long Call entered at $1.20
        pos_long = PositionState(
            position_id="pos_long_1",
            symbol="SOFI",
            option_type="call",
            strike=11.0,
            quantity=1,
            side="buy",
            entry_premium=1.20,
            current_mark=0.85,  # -29.2% loss -> should NOT trigger
            option_id="opt_long_1"
        )
        actions_a = self.matrix.evaluate_harvest_triggers([pos_long])
        self.assertEqual(len(actions_a), 0)

        # Mark drops to $0.78 (-35.0% loss) -> SHOULD trigger
        pos_long.current_mark = 0.78
        actions_b = self.matrix.evaluate_harvest_triggers([pos_long])
        self.assertEqual(len(actions_b), 1)
        act = actions_b[0]
        self.assertEqual(act.action_type, "stop_loss")
        self.assertEqual(act.action_type, "sell_to_close")
        self.assertEqual(act.trigger_reason, "momentum_stop_loss_35")
        self.assertEqual(act.order_payload.legs[0].side, "sell")
        self.assertEqual(act.order_payload.legs[0].position_effect, "close")

        # Mark drops to $0.60 (-50.0% loss) -> SHOULD trigger
        pos_long.current_mark = 0.60
        actions_c = self.matrix.evaluate_harvest_triggers([pos_long])
        self.assertEqual(len(actions_c), 1)

    def test_momentum_trailing_take_profit(self) -> None:
        """Verify dynamic trailing take-profit triggers (+50% activation, 20% pullback)."""
        # Long option entry at $1.00, reached peak $2.00 (+100%), pulled back to $1.55 (< 2.00 * 0.80 = 1.60)
        pos_trailing = PositionState(
            position_id="pos_trail_1",
            symbol="SOFI",
            option_type="call",
            strike=10.0,
            quantity=1,
            side="buy",
            entry_premium=1.00,
            current_mark=1.55,
            high_water_mark=2.00,
            option_id="opt_trail_1"
        )
        actions = self.matrix.evaluate_harvest_triggers([pos_trailing])
        self.assertEqual(len(actions), 1)
        act = actions[0]
        self.assertEqual(act.action_type, "trailing_stop")
        self.assertEqual(act.trigger_reason, "trailing_take_profit")

        # If peak was only $1.40 (+40% gain, did not reach +50% threshold), trailing is NOT activated
        pos_sub_threshold = PositionState(
            position_id="pos_trail_2",
            symbol="SOFI",
            option_type="call",
            strike=10.0,
            quantity=1,
            side="buy",
            entry_premium=1.00,
            current_mark=1.12,
            high_water_mark=1.40,
            option_id="opt_trail_2"
        )
        actions_sub = self.matrix.evaluate_harvest_triggers([pos_sub_threshold])
        self.assertEqual(len(actions_sub), 0)

    def test_defensive_roll_tested_put(self) -> None:
        """Verify defensive rolling evaluation when short put is tested (S <= K and DTE <= 7)."""
        pos_tested = PositionState(
            position_id="pos_test_put",
            symbol="SOFI",
            option_type="put",
            strike=10.0,
            quantity=1,
            side="sell",
            entry_premium=0.50,
            current_mark=0.60,
            underlying_price=9.50,  # Spot <= Strike (Tested)
            dte=5,                  # DTE <= 7
            option_id="opt_tested_put"
        )
        actions = self.matrix.evaluate_harvest_triggers([pos_tested])
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].action_type, "defensive_roll")
        self.assertEqual(actions[0].trigger_reason, "defensive_roll_tested_put")


class TestMomentumBreakouts(unittest.TestCase):
    """Class 4: Momentum & Catalyst Breakouts (Level 2) Verification."""

    def setUp(self) -> None:
        self.matrix = StrategyMatrix(account_number="YOUR_RH_ACCOUNT_ID")

    def test_bullish_catalyst_triggers_call(self) -> None:
        """Verify bullish catalyst (sentiment >= +0.30, OFI > 0) emits Long Call."""
        catalysts = [{"symbol": "SOFI", "sentiment": 0.65}]
        ofi_data = {"SOFI": 0.40}
        market_data = [
            {
                "symbol": "SOFI",
                "strike": 11.0,
                "option_type": "call",
                "delta": 0.35,
                "bid": 0.40,
                "ask": 0.45,
                "mark": 0.425,
                "iv": 0.50,
                "dte": 25,
                "spot": 10.0,
                "expiration_date": "2026-11-06",
                "contract_id": "call_bull"
            }
        ]
        candidates = self.matrix.scan_momentum_breakouts(market_data, catalysts, ofi_data, available_cash=1000.0)
        self.assertEqual(len(candidates), 1)
        cand = candidates[0]
        self.assertEqual(cand.option_type, "call")
        self.assertEqual(cand.direction, "debit")
        self.assertGreaterEqual(cand.delta, 0.25)
        self.assertLessEqual(cand.delta, 0.45)
        self.assertEqual(cand.order_payload.legs[0].side, "buy")

    def test_bearish_catalyst_triggers_put(self) -> None:
        """Verify bearish catalyst (sentiment <= -0.30, OFI < 0) emits Long Put."""
        catalysts = [{"symbol": "SOFI", "sentiment": -0.70}]
        ofi_data = {"SOFI": -0.35}
        market_data = [
            {
                "symbol": "SOFI",
                "strike": 9.0,
                "option_type": "put",
                "delta": -0.35,
                "bid": 0.40,
                "ask": 0.45,
                "mark": 0.425,
                "iv": 0.50,
                "dte": 25,
                "spot": 10.0,
                "expiration_date": "2026-11-06",
                "contract_id": "put_bear"
            }
        ]
        candidates = self.matrix.scan_momentum_breakouts(market_data, catalysts, ofi_data, available_cash=1000.0)
        self.assertEqual(len(candidates), 1)
        cand = candidates[0]
        self.assertEqual(cand.option_type, "put")
        self.assertEqual(cand.direction, "debit")
        self.assertGreaterEqual(cand.delta, -0.45)
        self.assertLessEqual(cand.delta, -0.25)

    def test_conflicting_catalyst_ofi_ignored(self) -> None:
        """Verify conflicting catalyst sentiment and OFI divergence is rejected."""
        # Bullish sentiment (+0.60) but negative OFI (-0.50)
        catalysts = [{"symbol": "SOFI", "sentiment": 0.60}]
        ofi_data = {"SOFI": -0.50}
        market_data = [
            {
                "symbol": "SOFI",
                "strike": 11.0,
                "option_type": "call",
                "delta": 0.35,
                "bid": 0.40,
                "ask": 0.45,
                "mark": 0.425,
                "iv": 0.50,
                "dte": 25,
                "spot": 10.0,
                "expiration_date": "2026-11-06",
                "contract_id": "call_div"
            }
        ]
        candidates = self.matrix.scan_momentum_breakouts(market_data, catalysts, ofi_data, available_cash=1000.0)
        self.assertEqual(len(candidates), 0)

    def test_quarter_kelly_budget_cap(self) -> None:
        """Verify Quarter-Kelly $250 maximum premium debit per trade."""
        catalysts = [{"symbol": "SOFI", "sentiment": 0.65}]
        ofi_data = {"SOFI": 0.40}

        # Case A: Ask = $3.00 ($300 debit per contract) > $250 cap -> Rejected
        market_data_expensive = [
            {
                "symbol": "SOFI",
                "strike": 11.0,
                "option_type": "call",
                "delta": 0.35,
                "bid": 2.90,
                "ask": 3.00,
                "mark": 2.95,
                "iv": 0.50,
                "dte": 25,
                "spot": 10.0,
                "expiration_date": "2026-11-06",
                "contract_id": "call_exp"
            }
        ]
        cands_exp = self.matrix.scan_momentum_breakouts(market_data_expensive, catalysts, ofi_data, available_cash=1000.0)
        self.assertEqual(len(cands_exp), 0)

        # Case B: Ask = $1.50 ($150 debit) <= $250 cap -> Accepted with quantity 1
        market_data_ok = [
            {
                "symbol": "SOFI",
                "strike": 11.0,
                "option_type": "call",
                "delta": 0.35,
                "bid": 1.45,
                "ask": 1.50,
                "mark": 1.475,
                "iv": 0.50,
                "dte": 25,
                "spot": 10.0,
                "expiration_date": "2026-11-06",
                "contract_id": "call_ok"
            }
        ]
        cands_ok = self.matrix.scan_momentum_breakouts(market_data_ok, catalysts, ofi_data, available_cash=1000.0)
        self.assertEqual(len(cands_ok), 1)
        self.assertEqual(cands_ok[0].order_payload.quantity, 1)


class TestVerticalSpreads(unittest.TestCase):
    """Class 5: Level 3 Vertical Spreads & Defined Risk Invariants Verification."""

    def setUp(self) -> None:
        self.matrix = StrategyMatrix(account_number="YOUR_RH_ACCOUNT_ID")

    def test_bull_put_credit_spread_invariants(self) -> None:
        """
        Verify Bull Put Credit Spread mathematical invariants:
        Short Put K=10 ($0.80 bid), Long Put K=8 ($0.25 ask).
        Net Credit = 0.55 ($55)
        Spread Width = 2.00 ($200)
        Max Profit = 55.00
        Max Loss = 145.00
        Max Profit + Max Loss == Width * 100
        """
        chain_data = {
            "symbol": "SOFI",
            "contracts": [
                {"symbol": "SOFI", "strike": 10.0, "option_type": "put", "delta": -0.30, "bid": 0.80, "ask": 0.85, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "put_10"},
                {"symbol": "SOFI", "strike": 8.0, "option_type": "put", "delta": -0.15, "bid": 0.20, "ask": 0.25, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "put_8"}
            ]
        }
        candidates = self.matrix.evaluate_vertical_spreads(chain_data, spread_type="bull_put", max_risk=200.0)
        self.assertEqual(len(candidates), 1)
        cand = candidates[0]

        self.assertEqual(cand.strategy_name, StrategyType.BULL_PUT_CREDIT.value)
        self.assertEqual(cand.max_profit, 55.00)
        self.assertEqual(cand.max_loss, 145.00)
        self.assertAlmostEqual(cand.max_profit + cand.max_loss, 200.00, places=4)
        self.assertEqual(cand.direction, "credit")

    def test_bear_call_credit_spread_invariants(self) -> None:
        """Verify Bear Call Credit Spread mathematical invariants."""
        chain_data = {
            "symbol": "SOFI",
            "contracts": [
                {"symbol": "SOFI", "strike": 10.0, "option_type": "call", "delta": 0.30, "bid": 0.80, "ask": 0.85, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "call_10"},
                {"symbol": "SOFI", "strike": 12.0, "option_type": "call", "delta": 0.15, "bid": 0.20, "ask": 0.25, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "call_12"}
            ]
        }
        candidates = self.matrix.evaluate_vertical_spreads(chain_data, spread_type="bear_call", max_risk=200.0)
        self.assertEqual(len(candidates), 1)
        cand = candidates[0]

        self.assertEqual(cand.strategy_name, StrategyType.BEAR_CALL_CREDIT.value)
        self.assertEqual(cand.max_profit, 55.00)
        self.assertEqual(cand.max_loss, 145.00)
        self.assertAlmostEqual(cand.max_profit + cand.max_loss, 200.00, places=4)

    def test_bull_call_debit_spread_invariants(self) -> None:
        """Verify Bull Call Debit Spread mathematical invariants."""
        chain_data = {
            "symbol": "SOFI",
            "contracts": [
                {"symbol": "SOFI", "strike": 9.0, "option_type": "call", "delta": 0.55, "bid": 1.10, "ask": 1.15, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "call_9"},
                {"symbol": "SOFI", "strike": 11.0, "option_type": "call", "delta": 0.30, "bid": 0.40, "ask": 0.45, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "call_11"}
            ]
        }
        # Width = 2.00. Long call ask = 1.15, Short call bid = 0.40 -> Net Debit = 0.75 ($75)
        # Max Loss = 75.00, Max Profit = 125.00 -> Sum = 200.00
        candidates = self.matrix.evaluate_vertical_spreads(chain_data, spread_type="bull_call", max_risk=200.0)
        self.assertEqual(len(candidates), 1)
        cand = candidates[0]
        self.assertEqual(cand.strategy_name, StrategyType.BULL_CALL_DEBIT.value)
        self.assertEqual(cand.direction, "debit")
        self.assertEqual(cand.max_loss, 75.00)
        self.assertEqual(cand.max_profit, 125.00)
        self.assertAlmostEqual(cand.max_profit + cand.max_loss, 200.00, places=4)

    def test_bear_put_debit_spread_invariants(self) -> None:
        """Verify Bear Put Debit Spread mathematical invariants."""
        chain_data = {
            "symbol": "SOFI",
            "contracts": [
                {"symbol": "SOFI", "strike": 11.0, "option_type": "put", "delta": -0.55, "bid": 1.10, "ask": 1.15, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "put_11"},
                {"symbol": "SOFI", "strike": 9.0, "option_type": "put", "delta": -0.30, "bid": 0.40, "ask": 0.45, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "put_9"}
            ]
        }
        candidates = self.matrix.evaluate_vertical_spreads(chain_data, spread_type="bear_put", max_risk=200.0)
        self.assertEqual(len(candidates), 1)
        cand = candidates[0]
        self.assertEqual(cand.strategy_name, StrategyType.BEAR_PUT_DEBIT.value)
        self.assertEqual(cand.direction, "debit")
        self.assertEqual(cand.max_loss, 75.00)
        self.assertEqual(cand.max_profit, 125.00)
        self.assertAlmostEqual(cand.max_profit + cand.max_loss, 200.00, places=4)

    def test_vertical_spread_max_risk_rejection(self) -> None:
        """Verify that spreads with max loss > max_risk budget are rejected."""
        chain_data = {
            "symbol": "SOFI",
            "contracts": [
                {"symbol": "SOFI", "strike": 10.0, "option_type": "put", "delta": -0.30, "bid": 0.80, "ask": 0.85, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "put_10"},
                {"symbol": "SOFI", "strike": 8.0, "option_type": "put", "delta": -0.15, "bid": 0.20, "ask": 0.25, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "put_8"}
            ]
        }
        # Max loss is $145.00. If max_risk is $100.00 -> Rejected
        cands_reject = self.matrix.evaluate_vertical_spreads(chain_data, spread_type="bull_put", max_risk=100.0)
        self.assertEqual(len(cands_reject), 0)

        # If max_risk is $200.00 -> Accepted
        cands_accept = self.matrix.evaluate_vertical_spreads(chain_data, spread_type="bull_put", max_risk=200.0)
        self.assertEqual(len(cands_accept), 1)

    def test_vertical_spread_order_payload_compatibility(self) -> None:
        """Verify multi-leg vertical spread payload contains 2 legs, limit type, credit direction."""
        chain_data = {
            "symbol": "SOFI",
            "contracts": [
                {"symbol": "SOFI", "strike": 10.0, "option_type": "put", "delta": -0.30, "bid": 0.80, "ask": 0.85, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "put_10"},
                {"symbol": "SOFI", "strike": 8.0, "option_type": "put", "delta": -0.15, "bid": 0.20, "ask": 0.25, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "put_8"}
            ]
        }
        candidates = self.matrix.evaluate_vertical_spreads(chain_data, spread_type="bull_put", max_risk=200.0)
        cand = candidates[0]
        payload = cand.order_payload

        self.assertEqual(len(payload.legs), 2)
        self.assertEqual(payload.type, "limit")
        self.assertEqual(payload.direction, "credit")
        self.assertEqual(payload.price, 0.55)
        # Leg 0 is short put
        self.assertEqual(payload.legs[0].side, "sell")
        self.assertEqual(payload.legs[0].position_effect, "open")
        # Leg 1 is long put
        self.assertEqual(payload.legs[1].side, "buy")
        self.assertEqual(payload.legs[1].position_effect, "open")

    def test_dynamic_vertical_spread_pop_deep_itm_rejected(self):
        """
        [M5-ITER2-DEFECT-3] Asserts that a Deep ITM Bear Call Spread (short strike $6.00,
        long strike $10.00 on spot $9.50) evaluates to dynamic POP < 0.05 and is REJECTED
        when min_pop = 0.70.
        Eliminates the hardcoded 0.72 POP bug that recommended this trade as #1 top recommendation.
        """
        chain_data = {
            "symbol": "SOFI",
            "spot": 9.50,
            "contracts": [
                {
                    "symbol": "SOFI",
                    "strike": 6.00,
                    "option_type": "call",
                    "delta": 0.98,
                    "bid": 3.60,
                    "ask": 3.70,
                    "iv": 0.50,
                    "dte": 7,
                    "expiration_date": "2026-10-14",
                    "contract_id": "call_itm_6"
                },
                {
                    "symbol": "SOFI",
                    "strike": 10.00,
                    "option_type": "call",
                    "delta": 0.35,
                    "bid": 0.15,
                    "ask": 0.20,
                    "iv": 0.50,
                    "dte": 7,
                    "expiration_date": "2026-10-14",
                    "contract_id": "call_otm_10"
                }
            ]
        }

        candidates = self.matrix.evaluate_vertical_spreads(chain_data, spread_type="bear_call", max_risk=500.0)

        for cand in candidates:
            self.assertLess(
                cand.pop, 0.05,
                f"CRITICAL: Deep ITM Bear Call Spread must evaluate to POP < 0.05, got {cand.pop:.4f}"
            )

        qualifying = [c for c in candidates if c.pop >= 0.70]
        self.assertEqual(
            len(qualifying), 0,
            "Deep ITM Bear Call Spread must be strictly REJECTED when min_pop = 0.70!"
        )

    def test_dynamic_vertical_spread_pop_realistic_otm_accepted(self):
        """
        [M5-ITER2-DEFECT-3] Asserts that a realistic OTM Bear Call Spread (short strike $11.00,
        long strike $12.00 on spot $9.50) evaluates to dynamic POP > 0.70 and is ACCEPTED when min_pop = 0.70.
        """
        chain_data = {
            "symbol": "SOFI",
            "spot": 9.50,
            "contracts": [
                {
                    "symbol": "SOFI",
                    "strike": 11.00,
                    "option_type": "call",
                    "delta": 0.20,
                    "bid": 0.25,
                    "ask": 0.28,
                    "iv": 0.45,
                    "dte": 30,
                    "expiration_date": "2026-11-06",
                    "contract_id": "call_otm_11"
                },
                {
                    "symbol": "SOFI",
                    "strike": 12.00,
                    "option_type": "call",
                    "delta": 0.10,
                    "bid": 0.10,
                    "ask": 0.12,
                    "iv": 0.45,
                    "dte": 30,
                    "expiration_date": "2026-11-06",
                    "contract_id": "call_otm_12"
                }
            ]
        }

        candidates = self.matrix.evaluate_vertical_spreads(chain_data, spread_type="bear_call", max_risk=200.0)
        self.assertGreaterEqual(len(candidates), 1, "Expected at least 1 valid OTM Bear Call Spread candidate")

        cand = candidates[0]
        self.assertGreater(
            cand.pop, 0.70,
            f"Realistic OTM Bear Call Spread POP must be > 0.70, got {cand.pop:.4f}"
        )
        self.assertLessEqual(cand.pop, 1.00)

    def test_no_hardcoded_pop_constants_in_vertical_spreads(self):
        """
        [M5-ITER2-DEFECT-3] Static AST and source code assertion verifying that neither
        'pop = 0.72' nor 'pop = 0.55' is hardcoded in options_strategies.py for vertical spreads.
        """
        import inspect
        import options_strategies
        source = inspect.getsource(options_strategies.StrategyMatrix.evaluate_vertical_spreads)

        self.assertNotIn("pop = 0.72", source, "CRITICAL: Hardcoded 'pop = 0.72' found in evaluate_vertical_spreads!")
        self.assertNotIn("pop = 0.55", source, "CRITICAL: Hardcoded 'pop = 0.55' found in evaluate_vertical_spreads!")

    def test_dynamic_vertical_spread_pop_bull_put_credit(self):
        """
        [M5-ITER2-DEFECT-3] Asserts that Bull Put Credit Spread computes dynamic POP based on
        breakeven and lognormal probability distribution: OTM spread has high POP, ITM has low POP.
        """
        chain_otm = {
            "symbol": "SOFI",
            "spot": 9.50,
            "contracts": [
                {"symbol": "SOFI", "strike": 8.0, "option_type": "put", "delta": -0.15, "bid": 0.25, "ask": 0.30, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "p_8"},
                {"symbol": "SOFI", "strike": 7.0, "option_type": "put", "delta": -0.08, "bid": 0.10, "ask": 0.15, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "p_7"}
            ]
        }
        cands_otm = self.matrix.evaluate_vertical_spreads(chain_otm, spread_type="bull_put", max_risk=200.0)
        self.assertGreaterEqual(len(cands_otm), 1)
        pop_otm = cands_otm[0].pop

        chain_itm = {
            "symbol": "SOFI",
            "spot": 9.50,
            "contracts": [
                {"symbol": "SOFI", "strike": 12.0, "option_type": "put", "delta": -0.85, "bid": 2.70, "ask": 2.80, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "p_12"},
                {"symbol": "SOFI", "strike": 11.0, "option_type": "put", "delta": -0.75, "bid": 1.75, "ask": 1.85, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "p_11"}
            ]
        }
        cands_itm = self.matrix.evaluate_vertical_spreads(chain_itm, spread_type="bull_put", max_risk=200.0)
        if cands_itm:
            pop_itm = cands_itm[0].pop
            self.assertGreater(pop_otm, pop_itm, "OTM Bull Put POP must be strictly greater than ITM Bull Put POP")
            self.assertLess(pop_itm, 0.30, "ITM Bull Put POP must be < 30%")
        self.assertGreater(pop_otm, 0.70, "OTM Bull Put POP must be > 70%")


class TestExpirationDefense(unittest.TestCase):
    """Class 6: 3:00 PM ET Expiration Defense Protocol Verification."""

    def setUp(self) -> None:
        self.matrix = StrategyMatrix(account_number="YOUR_RH_ACCOUNT_ID")

    def test_expiration_defense_pre_1500_et_ignored(self) -> None:
        """Verify that defense remains idle before 15:00 ET (e.g. 14:59)."""
        positions = [
            PositionState(position_id="p0", symbol="SOFI", option_type="put", strike=9.0, quantity=1, side="sell", dte=0)
        ]
        actions = self.matrix.evaluate_expiration_defense(positions, current_et_time="14:59")
        self.assertEqual(len(actions), 0)

        actions_sec = self.matrix.evaluate_expiration_defense(positions, current_et_time="14:59:59")
        self.assertEqual(len(actions_sec), 0)

    def test_expiration_defense_1500_et_triggered(self) -> None:
        """Verify that defense triggers at 15:00 ET on 0 DTE positions with Buy-to-Close."""
        positions = [
            PositionState(position_id="p1", symbol="SOFI", option_type="put", strike=9.0, quantity=1, side="sell", dte=0, option_id="opt_0dte")
        ]
        actions = self.matrix.evaluate_expiration_defense(positions, current_et_time="15:00")
        self.assertEqual(len(actions), 1)
        act = actions[0]

        self.assertEqual(act.action_type, "closeout")
        self.assertEqual(act.action_type, "buy_to_close")
        self.assertEqual(act.urgency, "CRITICAL")
        self.assertEqual(act.order_payload.legs[0].side, "buy")
        self.assertEqual(act.order_payload.legs[0].position_effect, "close")
        self.assertEqual(act.order_payload.direction, "debit")

    def test_expiration_defense_non_0dte_ignored(self) -> None:
        """Verify that positions with DTE > 0 are safely ignored."""
        positions = [
            PositionState(position_id="p2", symbol="SOFI", option_type="put", strike=9.0, quantity=1, side="sell", dte=5)
        ]
        actions = self.matrix.evaluate_expiration_defense(positions, current_et_time="15:15")
        self.assertEqual(len(actions), 0)

    def test_expiration_defense_iso_timestamp_parsing(self) -> None:
        """Verify correct parsing of ISO ET timestamps (e.g. 2026-10-07T15:05:00-04:00)."""
        positions = [
            PositionState(position_id="p3", symbol="SOFI", option_type="call", strike=10.0, quantity=1, side="buy", dte=0)
        ]
        actions = self.matrix.evaluate_expiration_defense(positions, current_et_time="2026-10-07T15:05:00-04:00")
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].order_payload.legs[0].side, "sell")
        self.assertEqual(actions[0].order_payload.direction, "credit")


class TestRankingAndOrderPayloads(unittest.TestCase):
    """Class 7: Multi-Modal Scoring, Tie-Breaking, Dataclass & Bridge Validation."""

    def setUp(self) -> None:
        self.bridge = RobinhoodOptionsBridge(mode="sim")
        self.matrix = StrategyMatrix(account_number=self.bridge.account_number)

    def test_rank_score_formula_precision(self) -> None:
        """
        Verify multi-modal score formula:
        Rank = EV * POP * NLP Bias
        where NLP Bias = 1.0 + 0.5 * sentiment.
        For EV = 25.0, POP = 0.70, sentiment = 0.40:
        NLP Bias = 1.0 + 0.5 * 0.40 = 1.20
        Rank = 25.0 * 0.70 * 1.20 = 21.00.
        """
        rank_score, nlp_bias = compute_multi_modal_rank_score(ev=25.0, pop=0.70, sentiment=0.40, is_bullish=True)
        self.assertAlmostEqual(nlp_bias, 1.20, places=4)
        self.assertAlmostEqual(rank_score, 21.00, places=4)

    def test_deterministic_top_n_tie_breaking(self) -> None:
        """Verify deterministic 5-tier sorting produces identical ordering across 50 runs."""
        c1 = StrategyCandidate(
            strategy_name="wheel_csp",
            symbol="SOFI",
            option_type="put",
            strike=9.0,
            expiration_date="2026-11-06",
            dte=30,
            delta=-0.25,
            iv=0.45,
            pop=0.75,
            expected_value=10.0,
            roc_annualized=15.0,
            max_profit=40.0,
            max_loss=860.0,
            collateral_required=900.0,
            rank_score=10.0,
            order_payload={},
            reasoning="Candidate 1"
        )
        c2 = StrategyCandidate(
            strategy_name="wheel_csp",
            symbol="F",
            option_type="put",
            strike=8.0,
            expiration_date="2026-11-06",
            dte=30,
            delta=-0.25,
            iv=0.45,
            pop=0.75,
            expected_value=10.0,
            roc_annualized=15.0,
            max_profit=40.0,
            max_loss=760.0,
            collateral_required=800.0,
            rank_score=10.0,
            order_payload={},
            reasoning="Candidate 2"
        )
        c3 = StrategyCandidate(
            strategy_name="wheel_csp",
            symbol="PLTR",
            option_type="put",
            strike=12.0,
            expiration_date="2026-11-06",
            dte=30,
            delta=-0.28,
            iv=0.50,
            pop=0.80,
            expected_value=15.0,
            roc_annualized=20.0,
            max_profit=50.0,
            max_loss=1150.0,
            collateral_required=1200.0,
            rank_score=15.0,
            order_payload={},
            reasoning="Candidate 3"
        )

        candidates = [c1, c2, c3]
        reference_order = [c.symbol for c in sort_strategy_candidates(candidates)]

        for _ in range(50):
            res_order = [c.symbol for c in sort_strategy_candidates([c2, c3, c1])]
            self.assertEqual(res_order, reference_order)

    def test_subscriptable_dataclass_contracts(self) -> None:
        """Verify all dataclasses support dictionary subscripting (__getitem__, get, __contains__, to_dict)."""
        cand = StrategyCandidate(
            strategy_name="wheel_csp",
            symbol="SOFI",
            option_type="put",
            strike=9.0,
            expiration_date="2026-11-06",
            dte=30,
            delta=-0.25,
            iv=0.45,
            pop=0.75,
            expected_value=10.0,
            roc_annualized=15.0,
            max_profit=40.0,
            max_loss=860.0,
            collateral_required=900.0,
            rank_score=10.0,
            order_payload={},
            reasoning="Test"
        )
        # Subscripting tests
        self.assertEqual(cand["strategy_name"], "wheel_csp")
        self.assertEqual(cand["strategy_type"], "wheel_csp")
        self.assertEqual(cand["strike"], 9.0)
        self.assertEqual(cand["strike_price"], 9.0)
        self.assertEqual(cand["expected_value"], 10.0)
        self.assertEqual(cand["ev"], 10.0)
        self.assertTrue("strike" in cand)
        self.assertEqual(cand.get("symbol"), "SOFI")
        self.assertIsInstance(cand.to_dict(), dict)

        pos = PositionState(position_id="p1", symbol="SOFI", entry_premium=0.80, strike=9.0, quantity=1)
        self.assertEqual(pos["entry_premium"], 0.80)
        self.assertEqual(pos["entry_price"], 0.80)
        self.assertEqual(pos["contracts"], 1)

        act = HarvestAction(action_type="profit_harvest", position_id="p1", symbol="SOFI", contracts=1, pnl_pct=50.0)
        self.assertEqual(act["contracts"], 1)
        self.assertEqual(act["profit_loss_pct"], 50.0)

        exp = ExpirationAction(action_type="closeout", position_id="p1", symbol="SOFI", dte=0)
        self.assertEqual(exp["dte"], 0)
        self.assertEqual(exp["urgency"], "CRITICAL")

    def test_bridge_payload_validation(self) -> None:
        """Verify emitted payloads pass PaperBroker.review_order() validation cleanly."""
        market_data = [
            {
                "symbol": "SOFI",
                "strike": 9.0,
                "option_type": "put",
                "delta": -0.25,
                "bid": 0.40,
                "ask": 0.44,
                "mark": 0.42,
                "iv": 0.50,
                "iv_rank": 0.45,
                "open_interest": 100,
                "spot": 9.5,
                "dte": 30,
                "expiration_date": "2026-11-06",
                "contract_id": "sofi_put_review"
            }
        ]
        candidates = self.matrix.scan_wheel_cash_secured_puts(market_data, available_cash=1000.0)
        self.assertEqual(len(candidates), 1)
        cand = candidates[0]

        review_res = self.bridge.review_order(cand.order_payload.to_dict())
        self.assertTrue(review_res["can_place"])
        self.assertEqual(review_res["direction"], "credit")

    def test_spread_review_order_validation(self) -> None:
        """Verify emitted vertical spread payload passes review_order() validation."""
        chain_data = {
            "symbol": "SOFI",
            "contracts": [
                {"symbol": "SOFI", "strike": 10.0, "option_type": "put", "delta": -0.30, "bid": 0.80, "ask": 0.85, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "rev_put_10"},
                {"symbol": "SOFI", "strike": 8.0, "option_type": "put", "delta": -0.15, "bid": 0.20, "ask": 0.25, "dte": 30, "expiration_date": "2026-11-06", "contract_id": "rev_put_8"}
            ]
        }
        candidates = self.matrix.evaluate_vertical_spreads(chain_data, spread_type="bull_put", max_risk=200.0)
        self.assertEqual(len(candidates), 1)
        spread_cand = candidates[0]
        review_res = self.bridge.review_order(spread_cand.order_payload.to_dict())
        self.assertTrue(review_res["can_place"])
        self.assertEqual(review_res["direction"], "credit")

    def test_expiration_defense_urgency_escalation(self) -> None:
        """Verify that expiration defense escalates urgency to EMERGENCY after 15:30 ET."""
        positions = [
            PositionState(position_id="p_urg", symbol="SOFI", option_type="put", strike=9.0, quantity=1, side="sell", dte=0)
        ]
        actions_emergency = self.matrix.evaluate_expiration_defense(positions, current_et_time="15:35")
        self.assertEqual(len(actions_emergency), 1)
        self.assertEqual(actions_emergency[0].urgency, "EMERGENCY")


class TestIteration2EdgeCasesAndNullSafety(unittest.TestCase):
    """Class 8: Milestone 3 Iteration 2 Edge-Case & Null-Safety Hardening Tests."""

    def setUp(self) -> None:
        self.matrix = StrategyMatrix(account_number="YOUR_RH_ACCOUNT_ID")

    def test_default_position_state_null_safety_harvest_and_defense(self) -> None:
        """
        Mode 1: Verify PositionState instantiated with default strike=None, option_type=None,
        and option_id=None evaluates cleanly in evaluate_harvest_triggers and evaluate_expiration_defense
        without raising TypeError.
        """
        # A. Expiration defense with default PositionState
        pos_def_exp = PositionState(position_id="pos_def_exp_1", symbol="SOFI", dte=0)
        try:
            exp_actions = self.matrix.evaluate_expiration_defense([pos_def_exp], current_et_time="15:00:00")
        except TypeError as e:
            self.fail(f"evaluate_expiration_defense raised TypeError on default PositionState: {e}")

        self.assertEqual(len(exp_actions), 1)
        self.assertEqual(exp_actions[0].action_type, "closeout")
        self.assertEqual(exp_actions[0].position_id, "pos_def_exp_1")
        self.assertEqual(exp_actions[0].urgency, "CRITICAL")

        # B. Harvest triggers with default PositionState (strike=None, option_type=None)
        pos_def_harv = PositionState(
            position_id="pos_def_harv_1",
            symbol="SOFI",
            entry_premium=1.00,
            current_mark=0.40,  # 60% gain on short option
            side="sell"
        )
        try:
            harv_actions = self.matrix.evaluate_harvest_triggers([pos_def_harv])
        except TypeError as e:
            self.fail(f"evaluate_harvest_triggers raised TypeError on default PositionState: {e}")

        self.assertEqual(len(harv_actions), 1)
        self.assertEqual(harv_actions[0].action_type, "profit_harvest")
        self.assertEqual(harv_actions[0].position_id, "pos_def_harv_1")

    def test_market_data_null_fields_resilience_and_graceful_discard(self) -> None:
        """
        Mode 2: Verify market data contracts with explicit None fields
        (bid=None, ask=None, strike=None, iv=None, delta=None, gamma=None)
        do not crash scan_wheel_cash_secured_puts, scan_momentum_breakouts,
        or evaluate_vertical_spreads, and invalid items are safely discarded.
        """
        null_contracts = [
            {"symbol": "SOFI", "strike": None, "bid": None, "ask": None, "option_type": "put"},
            {"symbol": "SOFI", "strike": 10.0, "bid": None, "ask": 0.44, "option_type": "put"},
            {"symbol": "SOFI", "strike": 10.0, "bid": 0.40, "ask": None, "option_type": "put"},
            {"symbol": "SOFI", "strike": None, "bid": 0.40, "ask": 0.44, "option_type": "put"},
            {
                "symbol": "SOFI", "strike": 10.0, "bid": 0.40, "ask": 0.44, "option_type": "put",
                "iv": None, "delta": None, "gamma": None, "dte": 30, "spot": 10.5, "open_interest": 100
            }
        ]

        # A. scan_wheel_cash_secured_puts: must not crash
        try:
            csp_cands = self.matrix.scan_wheel_cash_secured_puts(null_contracts, available_cash=1500.0)
        except TypeError as e:
            self.fail(f"scan_wheel_cash_secured_puts crashed on explicit None fields: {e}")
        self.assertIsInstance(csp_cands, list)
        for c in csp_cands:
            self.assertIsNotNone(c.strike)
            self.assertGreater(c.strike, 0.0)

        # B. scan_momentum_breakouts: must not crash
        catalysts = [{"symbol": "SOFI", "sentiment": 0.65}]
        ofi_data = {"SOFI": 0.40}
        try:
            mom_cands = self.matrix.scan_momentum_breakouts(null_contracts, catalysts, ofi_data, available_cash=1000.0)
        except TypeError as e:
            self.fail(f"scan_momentum_breakouts crashed on explicit None fields: {e}")
        self.assertIsInstance(mom_cands, list)

        # C. evaluate_vertical_spreads: must not crash
        chain_with_nulls = {
            "symbol": "SOFI",
            "contracts": null_contracts
        }
        try:
            spread_cands = self.matrix.evaluate_vertical_spreads(chain_with_nulls, spread_type="bull_put", max_risk=200.0)
        except TypeError as e:
            self.fail(f"evaluate_vertical_spreads crashed on explicit None fields: {e}")
        self.assertIsInstance(spread_cands, list)

    def test_order_leg_option_id_never_literal_string_none(self) -> None:
        """
        Mode 3: Verify emitted order leg option_id is NEVER the literal string 'None'
        when PositionState is instantiated with default option_id=None.
        """
        # A. Expiration Defense
        pos_exp = PositionState(position_id="pos_exp_uuid_99", symbol="SOFI", dte=0, strike=9.0, option_id=None)
        exp_acts = self.matrix.evaluate_expiration_defense([pos_exp], current_et_time="15:00:00")
        self.assertEqual(len(exp_acts), 1)
        leg_opt_id_exp = exp_acts[0].order_payload.legs[0].option_id
        self.assertNotEqual(leg_opt_id_exp, "None")
        self.assertEqual(leg_opt_id_exp, "pos_exp_uuid_99")

        # B. Harvest Triggers
        pos_harv = PositionState(
            position_id="pos_harv_uuid_88",
            symbol="SOFI",
            strike=9.0,
            entry_premium=1.00,
            current_mark=0.40,
            side="sell",
            option_id=None
        )
        harv_acts = self.matrix.evaluate_harvest_triggers([pos_harv])
        self.assertEqual(len(harv_acts), 1)
        leg_opt_id_harv = harv_acts[0].order_payload.legs[0].option_id
        self.assertNotEqual(leg_opt_id_harv, "None")
        self.assertEqual(leg_opt_id_harv, "pos_harv_uuid_88")

    def test_harvest_triggers_zero_or_negative_quantity_ignored(self) -> None:
        """
        Mode 4: Verify positions with quantity <= 0 (e.g. quantity=0 or quantity=-5)
        in evaluate_harvest_triggers are safely ignored, emitting 0 harvest actions.
        """
        pos_zero = PositionState(
            position_id="pos_qty_0",
            symbol="SOFI",
            entry_premium=1.00,
            current_mark=0.40,
            side="sell",
            quantity=0,
            strike=9.0,
            option_id="opt_qty_0"
        )
        pos_neg = PositionState(
            position_id="pos_qty_neg",
            symbol="SOFI",
            entry_premium=1.00,
            current_mark=0.40,
            side="sell",
            quantity=-3,
            strike=9.0,
            option_id="opt_qty_neg"
        )
        actions = self.matrix.evaluate_harvest_triggers([pos_zero, pos_neg])
        self.assertEqual(len(actions), 0, f"Expected 0 actions for non-positive quantities, got {len(actions)}")

        # Mixed: 1 zero-quantity, 1 negative-quantity, and 1 valid positive-quantity position
        pos_valid = PositionState(
            position_id="pos_qty_pos",
            symbol="SOFI",
            entry_premium=1.00,
            current_mark=0.40,
            side="sell",
            quantity=2,
            strike=9.0,
            option_id="opt_qty_pos"
        )
        mixed_actions = self.matrix.evaluate_harvest_triggers([pos_zero, pos_valid, pos_neg])
        self.assertEqual(len(mixed_actions), 1)
        self.assertEqual(mixed_actions[0].position_id, "pos_qty_pos")
        self.assertEqual(mixed_actions[0].contracts, 2)

    def test_parse_et_time_fraction_12hr_ampm_and_defense_triggers(self) -> None:
        """
        Mode 5: Verify parse_et_time_fraction correctly converts 12-hour AM/PM formats
        ('3:00 PM', '3:30 PM', '12:00 PM', '12:00 AM') and triggers 3:00 PM expiration defense accurately.
        """
        # Mathematical conversions
        self.assertAlmostEqual(parse_et_time_fraction("3:00 PM"), 15.0, places=4)
        self.assertAlmostEqual(parse_et_time_fraction("3:30 PM"), 15.5, places=4)
        self.assertAlmostEqual(parse_et_time_fraction("12:00 PM"), 12.0, places=4)
        self.assertAlmostEqual(parse_et_time_fraction("12:00 AM"), 0.0, places=4)
        self.assertAlmostEqual(parse_et_time_fraction("1:15 PM"), 13.25, places=4)
        self.assertAlmostEqual(parse_et_time_fraction("9:30 AM"), 9.5, places=4)

        # Invalid bounds checking
        self.assertEqual(parse_et_time_fraction("25:00"), 0.0)
        self.assertEqual(parse_et_time_fraction("99:00"), 0.0)
        self.assertEqual(parse_et_time_fraction("14:65"), 0.0)
        self.assertEqual(parse_et_time_fraction("13:00 PM"), 0.0)

        # Defense trigger integration
        pos_exp = PositionState(position_id="pos_t_exp", symbol="SOFI", dte=0, strike=9.0, option_id="opt_t_exp")

        # 3:00 PM ET -> CRITICAL
        acts_300 = self.matrix.evaluate_expiration_defense([pos_exp], current_et_time="3:00 PM")
        self.assertEqual(len(acts_300), 1)
        self.assertEqual(acts_300[0].urgency, "CRITICAL")

        # 3:30 PM ET -> EMERGENCY
        acts_330 = self.matrix.evaluate_expiration_defense([pos_exp], current_et_time="3:30 PM")
        self.assertEqual(len(acts_330), 1)
        self.assertEqual(acts_330[0].urgency, "EMERGENCY")

        # Pre-cutoff times -> 0 actions
        self.assertEqual(len(self.matrix.evaluate_expiration_defense([pos_exp], current_et_time="2:59 PM")), 0)
        self.assertEqual(len(self.matrix.evaluate_expiration_defense([pos_exp], current_et_time="12:00 PM")), 0)
        self.assertEqual(len(self.matrix.evaluate_expiration_defense([pos_exp], current_et_time="25:00")), 0)


if __name__ == "__main__":
    unittest.main()
