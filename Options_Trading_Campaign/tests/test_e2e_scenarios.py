#!/usr/bin/env python3
"""
Comprehensive End-to-End (E2E) Test Suite for Autonomous GPU Options Trading Campaign.
Tiers 3 & 4: Multi-Module Integration Pipelines, Risk Invariants, and Real-World Scenarios.

Scenarios Covered:
1. Full Tactical Wheel Lifecycle Scenario:
   - Cash allocation -> OTM CSP writing -> 50% profit-take harvest ->
     ITM assignment into 100 shares -> Covered Call writing above cost basis ->
     3:00 PM expiration defense -> share call-away liquidation.
2. Momentum Breakout with Stop-Loss & Trailing Take-Profit:
   - Catalyst NLP sentiment ingest -> Level 2 OFI signal -> Quarter-Kelly long option debit ->
     strict -35% stop-loss liquidation & dynamic trailing take-profit (+50% activation, 20% pullback).
3. Level 3 Defined-Risk Vertical Spreads:
   - Bull Put and Bear Call spreads -> dynamic lognormal Black-Scholes POP filter ->
     $1,000 capital ceiling check -> defined-risk mathematical invariants -> expiration settlement.
4. Non-Destructive Live Radar Pipeline:
   - Live/sim ingestion -> GPU Monte Carlo probability evaluation -> 5-tier deterministic ranking ->
     top 3 candidate generation -> ASCII table & JSON report export -> 0 order mutations guaranteed.
5. Emergency Circuit Breaker Trigger:
   - Intraday -$150 loss simulation -> immediate halt on all opening orders ->
     permitted liquidation/closing of open positions -> daily session reset.
6. Multi-Module System Integrity:
   - Health audit pipeline (GPU, Bridge, RiskGuard, Filesystem) ->
     90-day multi-strategy backtester coordination without collateral double-counting.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

# Ensure campaign root is on sys.path
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_ROOT = os.path.dirname(TEST_DIR)
if CAMPAIGN_ROOT not in sys.path:
    sys.path.insert(0, CAMPAIGN_ROOT)

from gpu_options_pricer import GPUOptionsPricer
from live_radar_scanner import (
    LiveRadarScanner,
    export_radar_report,
    format_radar_table,
)
from options_backtester import (
    DailySnapshot,
    OptionsBacktester,
    SimulatedPosition,
    TradeRecord,
)
from options_campaign_runner import (
    audit_filesystem_isolation,
    audit_gpu_cuda_environment,
    audit_risk_guard_invariants,
    audit_robinhood_bridge,
    main as runner_main,
)
from options_strategies import (
    ActionTypeStr,
    ExpirationAction,
    HarvestAction,
    PositionState,
    StrategyCandidate,
    StrategyMatrix,
    StrategyType,
    compute_multi_modal_rank_score,
    sort_strategy_candidates,
)
from rh_options_bridge import (
    AnalyticalGreeksCalculator,
    OptionContract,
    OptionOrderPayload,
    OptionQuote,
    OrderLeg,
    RobinhoodOptionsBridge,
)
from risk_guard import (
    BudgetExceededError,
    CollateralLockRecord,
    CollateralViolationError,
    NakedCallViolationError,
    OptionsRiskGuard,
    RiskAssertionError,
    RiskBudgetState,
    RiskGuard,
)


# ===========================================================================
# Scenario 1: Full Tactical Wheel Lifecycle Pipeline
# ===========================================================================

class TestTacticalWheelLifecycleE2E(unittest.TestCase):
    """
    Tier 4 E2E Scenario: Full Tactical Wheel Multi-Stage Lifecycle.
    Verifies state transitions across the full options wheel cycle:
    1. Initial $1,000 cash risk budgeting.
    2. OTM Cash-Secured Put (CSP) scan & collateral locking ($900.00 locked, $100.00 free).
    3. Automated 50% profit-taking harvest on early decay & collateral unlock.
    4. Next cycle: OTM CSP writing with adverse price drop -> ITM assignment into 100 shares.
    5. Covered Call (CC) writing on assigned shares with strict cost-basis protection (K >= cost basis).
    6. 3:00 PM ET Expiration Defense evaluation ahead of Robinhood forced cutoff.
    7. Share call-away liquidation returning portfolio 100% back to unencumbered cash.
    """

    def setUp(self) -> None:
        self.risk_guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        self.strategy_matrix = StrategyMatrix(account_number="YOUR_RH_ACCOUNT_ID", risk_free_rate=0.045)
        self.pricer = GPUOptionsPricer()

    def test_wheel_stage_1_otm_csp_writing_and_50pct_profit_harvest(self) -> None:
        """
        Stage 1: Validates cash budgeting, OTM CSP generation, collateral locking,
        and automated 50% profit-taking harvest when option premium decays by 50%.
        """
        # Step 1: Initial state check
        state_init = self.risk_guard.get_risk_budget_state()
        self.assertEqual(state_init["cash_balance"], 1000.0)
        self.assertEqual(state_init["available_cash"], 1000.0)
        self.assertEqual(state_init["locked_cash"], 0.0)

        # Step 2: Scan for CSPs on SOFI ($10 spot)
        market_data = [
            {
                "symbol": "SOFI",
                "strike": 9.0,
                "option_type": "put",
                "delta": -0.25,
                "bid": 0.40,
                "ask": 0.44,
                "mark": 0.42,
                "iv": 0.48,
                "iv_rank": 0.45,
                "open_interest": 500,
                "spot": 10.0,
                "dte": 30,
                "expiration_date": "2026-11-06",
                "contract_id": "opt_sofi_put_9"
            }
        ]

        candidates = self.strategy_matrix.scan_wheel_cash_secured_puts(
            market_data, available_cash=self.risk_guard.get_available_cash()
        )
        self.assertGreaterEqual(len(candidates), 1, "Should find qualifying OTM CSP candidate")
        cand = candidates[0]
        self.assertEqual(cand.strike, 9.0)
        self.assertEqual(cand.option_type, "put")

        # Step 3: Validate and lock collateral ($900 required for 1 contract at strike $9)
        allowed, reason = self.risk_guard.can_allocate_csp(strike=cand.strike, contracts=1)
        self.assertTrue(allowed, f"CSP allocation should be approved: {reason}")

        order_dict = cand.order_payload.to_dict() if hasattr(cand.order_payload, "to_dict") else dict(cand.order_payload)
        order_dict["strike"] = cand.strike
        order_dict["strategy_type"] = cand.strategy_name

        lock_success = self.risk_guard.lock_collateral_for_order(order_dict)
        self.assertTrue(lock_success)

        # Verify collateral lock invariants
        state_locked = self.risk_guard.get_risk_budget_state()
        self.assertEqual(state_locked["locked_cash"], 900.0)
        self.assertEqual(state_locked["available_cash"], 100.0)
        self.assertEqual(state_locked["cash_balance"], 1000.0)

        # Step 4: Option decays from entry $0.42 to $0.21 (50% profit achieved)
        pos = PositionState(
            position_id=order_dict.get("ref_id", "pos_csp_1"),
            symbol="SOFI",
            option_type="put",
            strike=9.0,
            quantity=1,
            side="sell",
            entry_premium=0.42,
            current_mark=0.21,  # 50.0% gain
            option_id="opt_sofi_put_9"
        )

        actions = self.strategy_matrix.evaluate_harvest_triggers([pos])
        self.assertEqual(len(actions), 1, "50% profit-taking harvest trigger must fire")
        harvest_action = actions[0]
        self.assertEqual(harvest_action.action_type, "profit_harvest")
        self.assertEqual(harvest_action.action_type, "buy_to_close")
        self.assertEqual(harvest_action.trigger_reason, "profit_harvest_50")
        self.assertAlmostEqual(harvest_action.pnl_pct, 50.0, places=1)

        # Step 5: Execute harvest fill and release collateral
        fill_event = {
            "order_id": order_dict.get("ref_id", "pos_csp_1"),
            "realized_pnl": 21.0,  # $0.21 * 100 shares profit
            "closed_quantity": 1,
            "total_quantity": 1
        }
        self.risk_guard.release_collateral_for_fill(fill_event)

        # Verify post-harvest state: collateral unlocked, cash balance increased by profit
        state_released = self.risk_guard.get_risk_budget_state()
        self.assertEqual(state_released["locked_cash"], 0.0)
        self.assertEqual(state_released["daily_realized_pnl"], 21.0)
        self.assertAlmostEqual(state_released["available_cash"], 1000.0, delta=1.0)

    def test_wheel_stage_2_assignment_covered_call_and_callaway(self) -> None:
        """
        Stage 2: Validates CSP assignment into 100 shares, Covered Call generation
        with strict cost-basis protection (rejecting strikes < cost basis), 3:00 PM
        expiration defense monitoring, and ultimate share call-away liquidation.
        """
        # Step 1: Sell $10.00 strike CSP locking $1,000 cash
        csp_order = {
            "ref_id": "ord_csp_assign_10",
            "symbol": "SOFI",
            "quantity": 1,
            "strike": 10.0,
            "price": 0.45,
            "strategy_type": "wheel_csp",
            "legs": [
                {"side": "sell", "position_effect": "open", "option_id": "sofi_p_10", "strike_price": 10.0, "option_type": "put"}
            ]
        }
        self.risk_guard.lock_collateral_for_order(csp_order)
        self.assertEqual(self.risk_guard.locked_cash, 1000.0)

        # Step 2: Assignment simulation at expiration
        # Stock drops to $8.80 < $10.00 strike. Put is exercised against us.
        # $1,000 cash collateral is used to buy 100 shares at $10.00 strike.
        self.risk_guard.release_collateral_for_fill({
            "order_id": "ord_csp_assign_10",
            "closed_quantity": 1,
            "total_quantity": 1
        })
        # Update equity holdings: 100 shares with $10.00 cost basis
        self.risk_guard.equity_holdings["SOFI"] = 100
        self.risk_guard.cash_balance = 0.0 + 45.0  # Kept $45 premium

        equity_positions = [
            {"symbol": "SOFI", "shares": 100, "cost_basis": 10.00, "shares_locked": 0}
        ]

        # Step 3: Scan for Covered Calls on SOFI (Spot = $9.20)
        calls_market_data = [
            # Strike 9.00: below cost basis -> MUST BE REJECTED
            {"symbol": "SOFI", "strike": 9.00, "option_type": "call", "delta": 0.55, "bid": 0.60, "ask": 0.65, "mark": 0.625, "iv": 0.40, "dte": 20, "expiration_date": "2026-11-20", "contract_id": "c_900", "spot": 9.20},
            # Strike 9.50: below cost basis -> MUST BE REJECTED
            {"symbol": "SOFI", "strike": 9.50, "option_type": "call", "delta": 0.42, "bid": 0.35, "ask": 0.40, "mark": 0.375, "iv": 0.40, "dte": 20, "expiration_date": "2026-11-20", "contract_id": "c_950", "spot": 9.20},
            # Strike 10.00: equal to cost basis -> ACCEPTED
            {"symbol": "SOFI", "strike": 10.00, "option_type": "call", "delta": 0.30, "bid": 0.22, "ask": 0.26, "mark": 0.24, "iv": 0.40, "dte": 20, "expiration_date": "2026-11-20", "contract_id": "c_1000", "spot": 9.20},
            # Strike 10.50: above cost basis -> ACCEPTED (bid/ask spread within 25% filter: (0.15 - 0.13) / 0.14 = 14.3%)
            {"symbol": "SOFI", "strike": 10.50, "option_type": "call", "delta": 0.20, "bid": 0.13, "ask": 0.15, "mark": 0.14, "iv": 0.40, "dte": 20, "expiration_date": "2026-11-20", "contract_id": "c_1050", "spot": 9.20},
        ]

        cc_candidates = self.strategy_matrix.evaluate_wheel_covered_calls(equity_positions, calls_market_data)
        cc_strikes = [c.strike for c in cc_candidates]

        # Invariant: Strikes < cost basis ($10.00) strictly rejected
        self.assertNotIn(9.00, cc_strikes, "Strike $9.00 < cost basis must be rejected")
        self.assertNotIn(9.50, cc_strikes, "Strike $9.50 < cost basis must be rejected")
        self.assertIn(10.00, cc_strikes, "Strike $10.00 >= cost basis must be accepted")
        self.assertIn(10.50, cc_strikes, "Strike $10.50 >= cost basis must be accepted")

        # Step 4: Validate and lock Covered Call via RiskGuard
        selected_cc = next(c for c in cc_candidates if c.strike == 10.50)
        allowed_cc, reason_cc = self.risk_guard.can_allocate_covered_call(
            symbol="SOFI", shares_held=100, contracts=1, strike=10.50, cost_basis=10.00
        )
        self.assertTrue(allowed_cc, f"Covered Call must be approved: {reason_cc}")

        cc_order = {
            "ref_id": "ord_cc_sofi_1050",
            "symbol": "SOFI",
            "quantity": 1,
            "strike": 10.50,
            "price": 0.14,
            "strategy_type": "wheel_cc",
            "legs": [
                {"side": "sell", "position_effect": "open", "option_id": "c_1050", "strike_price": 10.50, "option_type": "call"}
            ]
        }
        self.risk_guard.lock_collateral_for_order(cc_order)
        self.assertEqual(self.risk_guard.locked_shares.get("SOFI", 0), 100)

        # Step 5: 3:00 PM Expiration Defense Evaluation
        # Position at DTE=0, current time 15:05 ET
        open_pos_cc = PositionState(
            position_id="ord_cc_sofi_1050",
            symbol="SOFI",
            option_type="call",
            strike=10.50,
            dte=0,
            quantity=1,
            side="sell",
            entry_premium=0.14,
            current_mark=0.55,
            underlying_price=11.00,  # ITM at expiration
            option_id="c_1050"
        )
        defense_actions = self.strategy_matrix.evaluate_expiration_defense([open_pos_cc], current_et_time="15:05")
        self.assertEqual(len(defense_actions), 1, "Expiration defense should flag 0 DTE position at 15:05 ET")
        self.assertEqual(defense_actions[0].urgency, "CRITICAL")

        # Step 6: Expiration settlement - Shares called away at $10.50 strike
        # Release share lock and credit proceeds ($1,050.00 from shares called away)
        self.risk_guard.release_collateral_for_fill({
            "order_id": "ord_cc_sofi_1050",
            "closed_quantity": 1,
            "total_quantity": 1
        })
        self.risk_guard.equity_holdings["SOFI"] = 0
        self.risk_guard.cash_balance = 1050.0 + 45.0 + 14.0  # Net proceeds + premiums

        # Verify complete cycle return to 100% unencumbered cash
        self.assertEqual(self.risk_guard.locked_shares.get("SOFI", 0), 0)
        self.assertEqual(self.risk_guard.locked_cash, 0.0)
        self.assertGreater(self.risk_guard.get_available_cash(), 1000.0, "Wheel cycle produced positive net profit")


# ===========================================================================
# Scenario 2: Momentum Breakout Pipeline
# ===========================================================================

class TestMomentumBreakoutPipelineE2E(unittest.TestCase):
    """
    Tier 4 E2E Scenario: Directional Momentum Breakout Strategy Pipeline.
    Verifies:
    1. Multi-modal conditioning: NLP catalyst sentiment + Order Flow Imbalance (OFI).
    2. Quarter-Kelly position sizing ($100 to $250 max per trade).
    3. Long Call and Long Put directional order emissions.
    4. Strict -35% premium stop-loss execution on adverse moves.
    5. Dynamic trailing take-profit execution (+50% activation, 20% pullback from peak).
    """

    def setUp(self) -> None:
        self.risk_guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        self.strategy_matrix = StrategyMatrix(account_number="YOUR_RH_ACCOUNT_ID")
        self.pricer = GPUOptionsPricer()

    def test_bullish_catalyst_to_quarter_kelly_long_call(self) -> None:
        """Validates bullish sentiment + positive OFI emits Long Call sized via Quarter-Kelly."""
        market_data = [
            {
                "symbol": "PLTR",
                "strike": 12.0,
                "option_type": "call",
                "delta": 0.40,
                "bid": 1.45,
                "ask": 1.55,
                "mark": 1.50,
                "iv": 0.55,
                "dte": 25,
                "spot": 11.20,
                "contract_id": "pltr_c_12"
            }
        ]
        catalysts = [
            {"symbol": "PLTR", "sentiment": 0.65, "title": "Major Defense AI Contract Awarded"}
        ]
        ofi_data = {"PLTR": 0.85}  # Strong positive order flow

        candidates = self.strategy_matrix.scan_momentum_breakouts(
            market_data=market_data,
            catalysts=catalysts,
            ofi_data=ofi_data,
            available_cash=self.risk_guard.get_available_cash()
        )

        self.assertEqual(len(candidates), 1, "Should emit exactly 1 long call candidate")
        cand = candidates[0]
        self.assertEqual(cand.option_type, "call")
        self.assertEqual(cand.direction, "debit")

        # Quarter-Kelly verification: sizing must fall strictly in [$100.00, $250.00]
        kelly_size = self.risk_guard.compute_quarter_kelly_size(
            pop=0.45,
            win_loss_ratio=2.0,
            available_budget=self.risk_guard.get_available_cash()
        )
        self.assertGreaterEqual(kelly_size, 100.0, "Quarter-Kelly size must be >= $100.00 floor")
        self.assertLessEqual(kelly_size, 250.0, "Quarter-Kelly size must be <= $250.00 cap")

        # Verify allocation approval in RiskGuard
        approved, allocated, reason = self.risk_guard.can_allocate_momentum_debit(
            debit_amount=150.0, pop=0.45, b_ratio=2.0
        )
        self.assertTrue(approved, f"Momentum debit should be approved: {reason}")
        self.assertLessEqual(allocated, 250.0)

    def test_conflicting_catalyst_and_ofi_rejection(self) -> None:
        """Verifies conflicting signals (bullish news + negative OFI) are strictly rejected."""
        market_data = [
            {
                "symbol": "PLTR",
                "strike": 12.0,
                "option_type": "call",
                "delta": 0.40,
                "bid": 1.45,
                "ask": 1.55,
                "mark": 1.50,
                "iv": 0.55,
                "dte": 25,
                "spot": 11.20,
                "contract_id": "pltr_c_12"
            }
        ]
        catalysts = [
            {"symbol": "PLTR", "sentiment": 0.65, "title": "Positive headline"}
        ]
        ofi_data = {"PLTR": -0.80}  # Bearish order flow divergence

        candidates = self.strategy_matrix.scan_momentum_breakouts(
            market_data=market_data,
            catalysts=catalysts,
            ofi_data=ofi_data,
            available_cash=self.risk_guard.get_available_cash()
        )
        self.assertEqual(len(candidates), 0, "Conflicting sentiment and OFI must produce 0 candidates")

    def test_strict_35pct_stop_loss_liquidation(self) -> None:
        """Validates strict -35% premium stop-loss liquidation on adverse market movement."""
        # Long call bought at $2.00 ($200 outlay)
        pos = PositionState(
            position_id="pos_long_call_1",
            symbol="PLTR",
            option_type="call",
            strike=12.0,
            quantity=1,
            side="buy",
            entry_premium=2.00,
            current_mark=1.28,  # -36.0% loss -> breaches -35% stop
            high_water_mark=2.00,
            option_id="pltr_c_12"
        )

        actions = self.strategy_matrix.evaluate_harvest_triggers([pos])
        self.assertEqual(len(actions), 1, "Stop-loss trigger must fire")
        act = actions[0]
        self.assertEqual(act.action_type, "stop_loss")
        self.assertEqual(act.action_type, "sell_to_close")
        self.assertEqual(act.trigger_reason, "momentum_stop_loss_35")
        self.assertLessEqual(act.pnl_pct, -35.0)

        # Verify closing order passes RiskGuard without hindrance
        closing_order = act.order_payload.to_dict() if hasattr(act.order_payload, "to_dict") else act.order_payload
        valid = self.risk_guard.validate_order(closing_order)
        self.assertTrue(valid, "Defensive closing order must always be validated and approved")

    def test_dynamic_trailing_take_profit_activation_and_pullback(self) -> None:
        """
        Validates dynamic trailing take-profit:
        Activates after +50% gain, locks profit when price pulls back >= 20% from peak.
        """
        # Long call bought at $1.50
        # Peak reaches $2.55 (+70.0% gain -> activated)
        # Pulls back to $2.00 (21.5% pullback from $2.55 peak: 2.55 * 0.80 = 2.04)
        pos = PositionState(
            position_id="pos_trailing_tp_1",
            symbol="PLTR",
            option_type="call",
            strike=12.0,
            quantity=1,
            side="buy",
            entry_premium=1.50,
            current_mark=2.00,
            high_water_mark=2.55,
            option_id="pltr_c_12"
        )

        actions = self.strategy_matrix.evaluate_harvest_triggers([pos])
        self.assertEqual(len(actions), 1, "Trailing take-profit trigger must fire")
        act = actions[0]
        self.assertEqual(act.action_type, "trailing_stop")
        self.assertEqual(act.action_type, "sell_to_close")
        self.assertEqual(act.trigger_reason, "trailing_take_profit")
        self.assertGreater(act.pnl_pct, 20.0, "Position locked in substantial profit")


# ===========================================================================
# Scenario 3: Level 3 Defined-Risk Vertical Spreads
# ===========================================================================

class TestVerticalSpreadsDefinedRiskE2E(unittest.TestCase):
    """
    Tier 4 E2E Scenario: Level 3 Defined-Risk Vertical Spreads.
    Verifies:
    1. Mathematical invariant: Max Profit + Max Loss == Spread Width * 100 * Quantity.
    2. Dynamic lognormal Black-Scholes win probabilities (no hardcoded 0.72/0.55 constants).
    3. Rejection of deep ITM spreads with negligible POP (< 1%).
    4. Strict $1,000 capital ceiling check and RiskGuard allocation.
    5. Expiration settlement (max profit on OTM expiration, defined loss cap on breach).
    """

    def setUp(self) -> None:
        self.risk_guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        self.strategy_matrix = StrategyMatrix(account_number="YOUR_RH_ACCOUNT_ID")
        self.pricer = GPUOptionsPricer()

    def test_bull_put_credit_spread_invariants_and_capital_check(self) -> None:
        """
        Validates Bull Put Credit Spread:
        Short strike $9.00, Long strike $8.00 (width $1.00).
        Net credit = $0.35 ($35.00), Max loss = $0.65 ($65.00).
        Invariant: Max Profit ($35) + Max Loss ($65) == Width ($100).
        """
        chain_data = {
            "symbol": "SOFI",
            "spot": 10.0,
            "puts": [
                {"strike": 9.0, "bid": 0.40, "ask": 0.44, "mark": 0.42, "delta": -0.25, "iv": 0.45, "dte": 30, "contract_id": "p_9"},
                {"strike": 8.0, "bid": 0.06, "ask": 0.08, "mark": 0.07, "delta": -0.08, "iv": 0.48, "dte": 30, "contract_id": "p_8"}
            ]
        }

        candidates = self.strategy_matrix.evaluate_vertical_spreads(
            chain_data=chain_data,
            spread_type="bull_put_credit",
            max_risk=1000.0
        )
        self.assertGreaterEqual(len(candidates), 1, "Should generate valid Bull Put spread")
        spread = candidates[0]

        # Verify mathematical invariant
        width = abs(spread.strike - spread.secondary_strike)
        expected_width_dollar = width * 100.0
        actual_total = round(spread.max_profit + spread.max_loss, 2)
        self.assertAlmostEqual(actual_total, expected_width_dollar, places=2,
                               msg="Max Profit + Max Loss must equal Spread Width * 100")

        # Dynamic POP check: realistic OTM spread must have POP >= 65%
        self.assertGreaterEqual(spread.pop, 0.65, "OTM Bull Put spread must have high dynamic POP")
        self.assertNotEqual(spread.pop, 0.72, "POP must be computed dynamically, not hardcoded to 0.72")

        # RiskGuard allocation check
        allowed, reason = self.risk_guard.can_allocate_credit_spread(
            spread_width=width,
            net_credit=spread.net_premium,
            quantity=1
        )
        self.assertTrue(allowed, f"Credit spread allocation should be approved: {reason}")

        # Lock collateral: specify distinct strikes on order legs for multi-leg validation
        order_dict = spread.order_payload.to_dict() if hasattr(spread.order_payload, "to_dict") else dict(spread.order_payload)
        order_dict["strategy_type"] = spread.strategy_name
        if "legs" in order_dict and len(order_dict["legs"]) == 2:
            order_dict["legs"][0]["strike_price"] = spread.strike
            order_dict["legs"][1]["strike_price"] = spread.secondary_strike

        self.risk_guard.lock_collateral_for_order(order_dict)
        self.assertEqual(self.risk_guard.locked_cash, spread.max_loss)

    def test_deep_itm_bear_call_spread_dynamic_pop_rejection(self) -> None:
        """
        Validates that a Deep ITM Bear Call Spread (short $6.00, long $7.00 on SOFI $9.50 spot)
        computes near-zero dynamic POP (< 0.01) and negative EV and is strictly rejected.
        """
        chain_data = {
            "symbol": "SOFI",
            "spot": 9.50,
            "calls": [
                # Deep ITM: spot is $9.50, short strike is $6.00
                {"strike": 6.0, "bid": 3.45, "ask": 3.55, "mark": 3.50, "delta": 0.98, "iv": 0.40, "dte": 30, "contract_id": "c_6"},
                {"strike": 7.0, "bid": 2.45, "ask": 2.55, "mark": 2.50, "delta": 0.92, "iv": 0.40, "dte": 30, "contract_id": "c_7"},
            ]
        }

        candidates = self.strategy_matrix.evaluate_vertical_spreads(
            chain_data=chain_data,
            spread_type="bear_call_credit",
            max_risk=1000.0
        )

        # Deep ITM spread must be completely discarded by dynamic POP / EV filter
        self.assertEqual(len(candidates), 0, "Deep ITM Bear Call spread with POP < 1% must be rejected")

    def test_vertical_spread_capital_ceiling_assertion(self) -> None:
        """
        Validates that attempting a multi-contract vertical spread exceeding $1,000
        cash risk triggers immediate RiskAssertionError.
        """
        # Spread width = $2.00, credit = $0.50 => Max loss per contract = $150.00.
        # 8 contracts => $1,200.00 cash risk > $1,000 ceiling.
        allowed, reason = self.risk_guard.can_allocate_credit_spread(
            spread_width=2.00,
            net_credit=0.50,
            quantity=8
        )
        self.assertFalse(allowed, "Exceeding $1,000 ceiling must be rejected")
        self.assertTrue("insufficient" in reason.lower() or "ceiling" in reason.lower())

        spread_order = {
            "ref_id": "ord_oversized_spread",
            "symbol": "SOFI",
            "quantity": 8,
            "direction": "credit",
            "price": 0.50,
            "strategy_type": "bull_put_credit",
            "legs": [
                {"side": "sell", "position_effect": "open", "strike_price": 10.0, "option_type": "put"},
                {"side": "buy", "position_effect": "open", "strike_price": 8.0, "option_type": "put"}
            ]
        }
        with self.assertRaises(RiskAssertionError):
            self.risk_guard.lock_collateral_for_order(spread_order)


# ===========================================================================
# Scenario 4: Non-Destructive Live Radar Pipeline
# ===========================================================================

class TestNonDestructiveLiveRadarPipelineE2E(unittest.TestCase):
    """
    Tier 4 E2E Scenario: Non-Destructive Live Radar Pipeline.
    Verifies:
    1. Read-only invariant: 0 order calls submitted to broker across entire sweep.
    2. GPU Monte Carlo probability evaluation & Greeks ingestion.
    3. 5-Tier deterministic ranking (Score -> EV -> POP -> ROC -> Contract ID).
    4. Top 3 candidate generation with valid non-zero bid/ask quotes.
    5. ASCII formatted table output and JSON file export serialization.
    """

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="test_radar_e2e_")
        self.bridge = RobinhoodOptionsBridge(mode="sim")
        self.scanner = LiveRadarScanner(bridge=self.bridge)

    def tearDown(self) -> None:
        if hasattr(self.bridge, "close"):
            self.bridge.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_non_destructive_radar_sweep_zero_orders(self) -> None:
        """Verifies scanner executes radar sweep without placing any orders."""
        self.assertTrue(self.scanner.is_read_only)

        with patch.object(self.scanner.bridge, "place_order") as mock_place_order, \
             patch.object(self.scanner.bridge, "review_order") as mock_review_order:

            candidates = self.scanner.scan_live_radar(
                tickers=["SOFI", "HOOD", "F"],
                strategy="level2",
                min_pop=0.60,
                max_strike=12.0,
                top_n=3
            )

            # Strict non-destructive invariant: 0 orders placed
            mock_place_order.assert_not_called()
            self.assertIsInstance(candidates, list)
            self.assertLessEqual(len(candidates), 3)

    def test_radar_deterministic_ranking_and_quote_integrity(self) -> None:
        """Verifies deterministic sorting, top 3 output, and non-zero bid/ask quotes."""
        candidates = self.scanner.scan_live_radar(
            tickers=["SOFI", "HOOD", "F"],
            strategy="level2",
            min_pop=0.60,
            max_strike=12.0,
            top_n=3
        )

        self.assertGreaterEqual(len(candidates), 1, "Must return at least 1 candidate")

        # Verify quote integrity (no $0.00/$0.00 disconnect)
        for c in candidates:
            bid = c.get("bid", 0.0)
            ask = c.get("ask", 0.0)
            self.assertGreater(bid, 0.0, f"Candidate {c['symbol']} bid must be > 0.0")
            self.assertGreater(ask, 0.0, f"Candidate {c['symbol']} ask must be > 0.0")
            self.assertGreaterEqual(ask, bid, "Ask must be >= bid")
            self.assertGreater(c.get("pop", 0.0), 0.50, "POP must be substantial")
            self.assertIn("rank_score", c, "Must include rank_score")

        # Verify ordering by rank_score
        if len(candidates) >= 2:
            self.assertGreaterEqual(candidates[0]["rank_score"], candidates[1]["rank_score"] - 1e-4)

    def test_radar_table_and_json_export_pipeline(self) -> None:
        """Verifies ASCII table formatting and JSON report export pipeline."""
        candidates = self.scanner.scan_live_radar(
            tickers=["SOFI", "F"],
            strategy="level2",
            min_pop=0.60,
            max_strike=12.0,
            top_n=3
        )

        # ASCII Table
        table_str = format_radar_table(candidates)
        self.assertIn("NON-DESTRUCTIVE LIVE OPTIONS RADAR SCANNER", table_str)
        self.assertNotIn("$0.00/$0.00", table_str)

        # JSON Export
        json_path = export_radar_report(candidates, output_dir=self.temp_dir)
        self.assertTrue(os.path.exists(json_path), f"JSON report should be created at {json_path}")

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertIn("candidates", data)
            self.assertIn("total_candidates", data)
            self.assertEqual(len(data["candidates"]), len(candidates))


# ===========================================================================
# Scenario 5: Emergency Circuit Breaker Trigger Pipeline
# ===========================================================================

class TestEmergencyCircuitBreakerE2E(unittest.TestCase):
    """
    Tier 3 & 4 E2E Scenario: Emergency Circuit Breaker Protocol.
    Verifies:
    1. Normal trading state approves valid opening orders.
    2. Simulated -$150.00 intraday loss breaches circuit breaker threshold.
    3. Circuit breaker immediately halts ALL opening orders (CSPs, CCs, Spreads, Debits).
    4. Circuit breaker permits closing / liquidation orders so positions can be de-risked.
    5. Daily session reset clears circuit breaker and restores normal trading.
    """

    def setUp(self) -> None:
        self.risk_guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0, circuit_breaker_limit=-150.0)

    def test_circuit_breaker_halts_openings_and_permits_liquidations(self) -> None:
        """
        Step-by-step verification of circuit breaker activation, opening halts,
        and permitted closing liquidations.
        """
        # Step 1: Normal state allows opening order
        normal_order = {
            "ref_id": "ord_normal_open",
            "symbol": "SOFI",
            "quantity": 1,
            "strike": 8.0,
            "price": 0.40,
            "strategy_type": "wheel_csp",
            "legs": [
                {"side": "sell", "position_effect": "open", "option_id": "p_8", "strike_price": 8.0, "option_type": "put"}
            ]
        }
        self.assertTrue(self.risk_guard.validate_order(normal_order))

        # Step 2: Simulate intraday loss reaching -$150.00
        # (e.g. realized loss -$100.00, unrealized loss -$55.00 => -$155.00)
        self.risk_guard.update_daily_pnl(realized_delta=-100.0, unrealized_val=-55.0)

        # Verify circuit breaker is tripped
        tripped, reason = self.risk_guard.check_circuit_breakers()
        self.assertTrue(tripped, "Circuit breaker must be tripped on -$155.00 net loss")
        self.assertIn("limit of $150.00", reason)

        # Step 3: Verify all opening allocation queries return False
        csp_ok, csp_msg = self.risk_guard.can_allocate_csp(strike=7.0, contracts=1)
        self.assertFalse(csp_ok, "Opening CSP must be blocked")
        self.assertIn("Circuit breaker active", csp_msg)

        cc_ok, cc_msg = self.risk_guard.can_allocate_covered_call(symbol="SOFI", shares_held=100, contracts=1)
        self.assertFalse(cc_ok, "Opening Covered Call must be blocked")
        self.assertIn("Circuit breaker active", cc_msg)

        spread_ok, spread_msg = self.risk_guard.can_allocate_credit_spread(spread_width=1.0, net_credit=0.30, quantity=1)
        self.assertFalse(spread_ok, "Opening Credit Spread must be blocked")
        self.assertIn("Circuit breaker active", spread_msg)

        debit_ok, _, debit_msg = self.risk_guard.can_allocate_momentum_debit(debit_amount=150.0, pop=0.50, b_ratio=2.0)
        self.assertFalse(debit_ok, "Opening Momentum Debit must be blocked")
        self.assertIn("Circuit breaker active", debit_msg)

        # Step 4: Verify validate_order raises RiskAssertionError for opening orders
        with self.assertRaises(RiskAssertionError) as ctx:
            self.risk_guard.validate_order(normal_order)
        self.assertIn("Circuit breaker active", str(ctx.exception))

        # Step 5: Verify CLOSING order is PERMITTED (de-risking must not deadlock!)
        closing_order = {
            "ref_id": "ord_emergency_close",
            "symbol": "SOFI",
            "quantity": 1,
            "strike": 8.0,
            "price": 0.85,
            "strategy_type": "wheel_csp",
            "legs": [
                {"side": "buy", "position_effect": "close", "option_id": "p_8", "strike_price": 8.0, "option_type": "put"}
            ]
        }
        closing_approved = self.risk_guard.validate_order(closing_order)
        self.assertTrue(closing_approved, "Closing liquidation order must be permitted even when circuit breaker is tripped")

        # Step 6: Session reset clears circuit breaker
        self.risk_guard.reset_daily_stats()
        tripped_after, _ = self.risk_guard.check_circuit_breakers()
        self.assertFalse(tripped_after, "Circuit breaker must be cleared after daily reset")
        self.assertTrue(self.risk_guard.validate_order(normal_order), "Opening orders must be permitted after reset")


# ===========================================================================
# Scenario 6: Multi-Module System Integrity Pipeline
# ===========================================================================

class TestMultiModuleSystemIntegrityE2E(unittest.TestCase):
    """
    Tier 4 E2E Scenario: Multi-Module System Integrity & Backtester Pipeline.
    Verifies:
    1. Full CLI audit pipeline passes all 4 environment and invariant checks.
    2. End-to-end 90-day simulation of Wheel & Momentum strategies without collateral double-counting.
    3. Conservation of portfolio equity on Day 1 ($1,000.00).
    4. Complete tear sheet generation with Sharpe ratio, max drawdown, and win rate.
    """

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="test_integrity_e2e_")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_full_system_cli_health_audit_pipeline(self) -> None:
        """Verifies that all 4 health audits pass cleanly."""
        a_gpu = audit_gpu_cuda_environment()
        self.assertTrue(a_gpu["passed"], f"GPU audit failed: {a_gpu['diagnostics']}")

        a_bridge = audit_robinhood_bridge()
        self.assertTrue(a_bridge["passed"], f"Bridge audit failed: {a_bridge['diagnostics']}")

        a_guard = audit_risk_guard_invariants()
        self.assertTrue(a_guard["passed"], f"RiskGuard audit failed: {a_guard['diagnostics']}")

        a_fs = audit_filesystem_isolation()
        self.assertTrue(a_fs["passed"], f"Filesystem isolation audit failed: {a_fs['diagnostics']}")

        # Test CLI runner main with --audit
        code = runner_main(["--audit"])
        self.assertEqual(code, 0, "CLI --audit must exit with code 0")

    def test_end_to_end_90_day_backtester_multi_strategy_coordination(self) -> None:
        """
        Validates 90-day multi-strategy backtester execution:
        Asserts Day 1 equity strictly conserved at $1,000, zero collateral double-counting,
        and clean export of markdown tear sheet and JSON log.
        """
        backtester = OptionsBacktester(
            initial_cash=1000.0,
            enable_friction=True,
            reports_dir=self.temp_dir,
            seed=42
        )

        results = backtester.run_backtest(days=90, initial_cash=1000.0, strategy="all")

        # Verify key summary metrics
        self.assertEqual(results["initial_cash"], 1000.0)
        self.assertGreater(results["total_equity"], 0.0)
        self.assertEqual(len(results["equity_curve"]), 90)

        # Day 1 equity conservation: no +90% jump on Day 1
        day1_equity = results["equity_curve"][0]["equity"]
        self.assertAlmostEqual(day1_equity, 1000.0, delta=25.0,
                               msg=f"Day 1 equity must not double-count collateral ($1000 expected, got ${day1_equity:.2f})")

        # Verify trade activity
        self.assertGreaterEqual(results["total_trades"], 1, "90-day simulation should execute trades")
        self.assertEqual(results["total_trades"], results["winning_trades"] + results["losing_trades"])

        # Export tear sheets
        json_path, md_path = backtester.export_backtest_report(results, output_dir=self.temp_dir)
        self.assertTrue(os.path.exists(json_path))
        self.assertTrue(os.path.exists(md_path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
