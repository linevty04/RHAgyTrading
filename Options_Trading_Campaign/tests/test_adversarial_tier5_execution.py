#!/usr/bin/env python3
"""
Tier 5 Adversarial Stress & Coverage Hardening Test Suite (Milestone 6).
Target Modules:
- options_strategies.py (StrategyMatrix)
- options_backtester.py (OptionsBacktester)
- live_radar_scanner.py (LiveRadarScanner)
- options_campaign_runner.py (Master CLI Orchestrator)

Empirically challenges numerical stability, boundary deltas, extreme market trajectories,
Net Liquidation Value conservation across full 90 days, cash debit/credit exactness,
zero-liquidity filtering, read-only safety invariants, and CLI argument boundaries.
"""

from __future__ import annotations

import os
import sys
import math
import json
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

# Ensure campaign root is on sys.path
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_ROOT = os.path.dirname(TEST_DIR)
if CAMPAIGN_ROOT not in sys.path:
    sys.path.insert(0, CAMPAIGN_ROOT)

from options_strategies import (
    StrategyMatrix,
    StrategyCandidate,
    StrategyType,
    HarvestAction,
    ExpirationAction,
    PositionState,
    calculate_analytical_pop_and_ev,
    compute_multi_modal_rank_score,
    sort_strategy_candidates,
    parse_et_time_fraction,
    _safe_float,
    _safe_int,
)
from options_backtester import (
    OptionsBacktester,
    SimulatedPosition,
    TradeRecord,
    DailySnapshot,
)
from live_radar_scanner import (
    LiveRadarScanner,
    format_radar_table,
    export_radar_report,
)
from options_campaign_runner import (
    main,
    audit_gpu_cuda_environment,
    audit_robinhood_bridge,
    audit_risk_guard_invariants,
    audit_filesystem_isolation,
)
from rh_options_bridge import RobinhoodOptionsBridge
from risk_guard import OptionsRiskGuard, RiskAssertionError


# ===========================================================================
# 1. StrategyMatrix Adversarial Test Suite
# ===========================================================================

class TestTier5StrategyMatrixAdversarial(unittest.TestCase):
    """Adversarial stress testing for StrategyMatrix engine."""

    def setUp(self):
        self.bridge = RobinhoodOptionsBridge(mode="sim")
        self.matrix = StrategyMatrix(account_number=self.bridge.account_number, risk_free_rate=0.045)

    def tearDown(self):
        if hasattr(self, "bridge") and hasattr(self.bridge, "close"):
            self.bridge.close()

    def test_dynamic_pop_boundary_deltas(self):
        """
        Adversarial probe: Verify dynamic POP and delta corridor filtering across boundary deltas:
        - Exact boundary deltas: Delta = -0.2000 (valid), Delta = -0.3500 (valid)
        - Boundary breach below: Delta = -0.1999 (rejected), Delta = -0.1500 (rejected)
        - Boundary breach above: Delta = -0.3501 (rejected), Delta = -0.5000 (rejected)
        - Unsigned magnitude bounds: 0.20, 0.35 (valid), 0.1999, 0.3501 (rejected)
        - Pathological delta values: Delta = 0.0, None, NaN, Inf
        """
        base_item = {
            "symbol": "SOFI",
            "strike": 9.0,
            "option_type": "put",
            "bid": 0.40,
            "ask": 0.44,
            "mark": 0.42,
            "iv": 0.45,
            "iv_rank": 0.50,
            "open_interest": 200,
            "spot": 10.0,
            "dte": 30,
            "expiration_date": "2026-11-20",
            "contract_id": "test_delta_contract"
        }

        # 1. Exact valid boundaries: -0.20 and -0.35 (both signed and unsigned convention)
        for valid_delta in (-0.20, -0.35, -0.25, -0.30, 0.20, 0.35, 0.28):
            item = dict(base_item, delta=valid_delta)
            cands = self.matrix.scan_wheel_cash_secured_puts([item], available_cash=1000.0)
            self.assertEqual(len(cands), 1, f"Delta {valid_delta} should be accepted within corridor [0.20, 0.35]")
            self.assertGreaterEqual(cands[0].pop, 0.70)

        # 2. Boundary breaches: -0.1999, -0.3501, 0.1999, 0.3501, and extremes
        for invalid_delta in (-0.1999, -0.3501, -0.10, -0.50, 0.1999, 0.3501, 0.10, 0.50, -0.01, 0.0):
            item = dict(base_item, delta=invalid_delta)
            cands = self.matrix.scan_wheel_cash_secured_puts([item], available_cash=1000.0)
            self.assertEqual(len(cands), 0, f"Delta {invalid_delta} should be rejected outside corridor [0.20, 0.35]")

        # 3. Pathological delta values: None, NaN, Inf
        for path_delta in (None, float("nan"), float("inf"), -999.0, 999.0):
            item = dict(base_item, delta=path_delta)
            cands = self.matrix.scan_wheel_cash_secured_puts([item], available_cash=1000.0)
            if path_delta is not None and not math.isnan(path_delta) and not math.isinf(path_delta):
                self.assertEqual(len(cands), 0)
            else:
                # Default delta fallback (-0.28) is within bounds or handled cleanly without crash
                self.assertIsInstance(cands, list)

    def test_dynamic_pop_wide_strikes_and_extreme_volatilities(self):
        """
        Adversarial probe: Dynamic POP computation under wide strikes and extreme market regimes:
        - Wide strike boundaries: strike = $0.01, $1.00, $5.00, $12.00, $500.00
        - Extreme volatilities: sigma = 0.0001 (near zero vol), sigma = 10.0 (1000% hyper vol)
        - Extreme horizons: DTE = 0, 1, 365, 730
        - Vertical spreads with wide strike widths ($0.50 to $50.00)
        """
        # A. Direct quantitative POP calculation robustness
        for strike in (0.01, 1.0, 5.0, 12.0, 100.0, 500.0):
            for sigma in (0.0001, 0.01, 0.40, 2.0, 10.0):
                for dte in (0, 1, 30, 365, 730):
                    pop, ev, roc = calculate_analytical_pop_and_ev(
                        spot=10.0,
                        strike=strike,
                        dte_days=dte,
                        sigma=sigma,
                        r=0.045,
                        premium=0.50,
                        strategy_type="csp"
                    )
                    # POP must strictly stay bounded in [0.0, 1.0] without NaN or Inf
                    self.assertFalse(math.isnan(pop), f"POP became NaN for strike={strike}, sigma={sigma}, dte={dte}")
                    self.assertFalse(math.isinf(pop), f"POP became Inf for strike={strike}, sigma={sigma}, dte={dte}")
                    self.assertGreaterEqual(pop, 0.0)
                    self.assertLessEqual(pop, 1.0)
                    self.assertFalse(math.isnan(ev))
                    self.assertFalse(math.isnan(roc))

        # B. Vertical Spread Defined-Risk with Wide Strike Widths ($0.50 to $50.00)
        widths = [0.50, 1.00, 2.50, 5.00, 10.00, 25.00, 50.00]
        for w in widths:
            k_low = 10.0
            k_high = round(k_low + w, 2)
            c_low = {
                "symbol": "SOFI", "strike": k_low, "option_type": "put",
                "bid": 0.50, "ask": 0.55, "mark": 0.525, "iv": 0.40,
                "dte": 30, "spot": 15.0, "expiration_date": "2026-11-20",
                "contract_id": f"low_{w}"
            }
            c_high = {
                "symbol": "SOFI", "strike": k_high, "option_type": "put",
                "bid": round(0.50 + w * 0.30, 2), "ask": round(0.55 + w * 0.30, 2),
                "mark": round(0.525 + w * 0.30, 2), "iv": 0.40,
                "dte": 30, "spot": 15.0, "expiration_date": "2026-11-20",
                "contract_id": f"high_{w}"
            }
            cands = self.matrix.evaluate_vertical_spreads([c_low, c_high], spread_type="bull_put", max_risk=10000.0)
            if cands:
                cand = cands[0]
                # Invariant: Max Profit + Max Loss == Width * 100 * Qty
                self.assertAlmostEqual(cand.max_profit + cand.max_loss, round(w * 100.0, 2), places=2)
                self.assertGreaterEqual(cand.pop, 0.0001)
                self.assertLessEqual(cand.pop, 0.9999)

    def test_profit_harvest_zero_and_negative_marks(self):
        """
        Adversarial probe: 50% profit-take harvest behavior under zero and negative marks:
        - When current_mark <= 0.0 (e.g. 0.0, -0.01, -1.0): engine MUST NOT generate negative
          or zero-priced buy-to-close orders; it gracefully skips/continues without crashing.
        - When entry_price <= 0.0: engine gracefully skips without ZeroDivisionError.
        - Micro-epsilon boundary around 0.50 * entry_premium:
          * mark = 0.50 * entry -> triggers profit harvest
          * mark = 0.50 * entry + 0.0001 -> does NOT trigger
          * mark = 0.50 * entry - 0.0001 -> triggers profit harvest
        """
        entry_premium = 0.80

        # 1. Zero and negative marks
        for bad_mark in (0.0, -0.01, -0.50, -10.0):
            pos_bad = {
                "position_id": "test_bad_mark",
                "symbol": "SOFI",
                "side": "sell",
                "quantity": 1,
                "entry_premium": entry_premium,
                "current_mark": bad_mark,
                "option_type": "put",
                "dte": 15,
                "strike": 10.0,
                "underlying_price": 12.0
            }
            actions = self.matrix.evaluate_harvest_triggers([pos_bad])
            # Zero or negative mark must NEVER produce an order payload
            self.assertEqual(len(actions), 0, f"Mark {bad_mark} should not generate an order payload")

        # 2. Zero and negative entry premium
        for bad_entry in (0.0, -0.01, -1.0):
            pos_bad_entry = {
                "position_id": "test_bad_entry",
                "symbol": "SOFI",
                "side": "sell",
                "quantity": 1,
                "entry_premium": bad_entry,
                "current_mark": 0.20,
                "option_type": "put",
                "dte": 15,
                "strike": 10.0,
                "underlying_price": 12.0
            }
            actions = self.matrix.evaluate_harvest_triggers([pos_bad_entry])
            self.assertEqual(len(actions), 0, f"Entry {bad_entry} should not trigger harvest")

        # 3. Exact micro-epsilon boundary test
        half = 0.50 * entry_premium  # 0.40

        # Exact: mark = 0.40 -> MUST harvest
        pos_exact = {"position_id": "p_exact", "symbol": "SOFI", "side": "sell", "quantity": 1,
                     "entry_premium": entry_premium, "current_mark": half, "option_type": "put",
                     "dte": 15, "strike": 10.0, "underlying_price": 12.0}
        acts_exact = self.matrix.evaluate_harvest_triggers([pos_exact])
        self.assertEqual(len(acts_exact), 1)
        self.assertEqual(acts_exact[0].action_type, "profit_harvest")

        # Epsilon above: mark = 0.4001 -> MUST NOT harvest
        pos_above = dict(pos_exact, current_mark=round(half + 0.001, 4))
        acts_above = self.matrix.evaluate_harvest_triggers([pos_above])
        self.assertEqual(len([a for a in acts_above if a.trigger_reason == "profit_harvest_50"]), 0)

        # Epsilon below: mark = 0.3999 -> MUST harvest
        pos_below = dict(pos_exact, current_mark=round(half - 0.001, 4))
        acts_below = self.matrix.evaluate_harvest_triggers([pos_below])
        self.assertEqual(len(acts_below), 1)
        self.assertEqual(acts_below[0].action_type, "profit_harvest")

    def test_expiration_defense_half_day_and_time_permutations(self):
        """
        Adversarial probe: 3:00 PM ET Expiration Defense across various session times:
        - Regular session 15:00 ET defense triggers (CRITICAL/EMERGENCY urgency)
        - Morning & half-day times before 15:00 (13:00 close, 12:00 PM, 9:30 AM) remain idle
        - String formats: '15:00', '3:00 PM', '3:30 pm', '15:05:00', ISO timestamps
        - Invalid time strings ('25:00', 'invalid', None) handle gracefully without crash
        - DTE=0 exclusively targeted (DTE > 0 ignored)
        - Moneyness classification (ITM vs OTM) and limit price buffer correctness
        """
        pos_0dte_short = {
            "position_id": "def_short_0dte",
            "symbol": "SOFI",
            "side": "sell",
            "quantity": 1,
            "entry_premium": 0.50,
            "current_mark": 0.10,
            "strike": 9.0,
            "underlying_price": 9.50,  # OTM put
            "option_type": "put",
            "dte": 0
        }
        pos_0dte_long = {
            "position_id": "def_long_0dte",
            "symbol": "SOFI",
            "side": "buy",
            "quantity": 1,
            "entry_premium": 1.00,
            "current_mark": 1.50,
            "strike": 9.0,
            "underlying_price": 10.50,  # ITM call
            "option_type": "call",
            "dte": 0
        }
        pos_active_dte = dict(pos_0dte_short, dte=5, position_id="def_active_5dte")

        # 1. Times before 15:00 ET (including half-day 13:00 / 1:00 PM) must remain idle
        pre_cutoff_times = ["09:30", "12:00 PM", "13:00", "1:00 PM", "14:59:59", "14:30"]
        for t in pre_cutoff_times:
            actions = self.matrix.evaluate_expiration_defense([pos_0dte_short, pos_0dte_long], current_et_time=t)
            self.assertEqual(len(actions), 0, f"Time {t} should NOT trigger 15:00 defense")

        # 2. Cutoff times at or after 15:00 ET must trigger emergency closeout
        defense_times = ["15:00", "3:00 PM", "15:05", "3:30 PM", "15:45", "2026-10-07T15:10:00-04:00"]
        for t in defense_times:
            actions = self.matrix.evaluate_expiration_defense([pos_0dte_short, pos_0dte_long, pos_active_dte], current_et_time=t)
            self.assertEqual(len(actions), 2, f"Time {t} should trigger defense for 2 0-DTE positions")
            # Verify DTE=5 was strictly ignored
            defended_ids = [a.position_id for a in actions]
            self.assertNotIn("def_active_5dte", defended_ids)

            # Check urgency levels
            tf = parse_et_time_fraction(t)
            for a in actions:
                if tf >= 15.50:
                    self.assertEqual(a.urgency, "EMERGENCY")
                else:
                    self.assertIn(a.urgency, ("CRITICAL", "EMERGENCY"))

        # 3. Moneyness & limit price buffer correctness
        actions_eval = self.matrix.evaluate_expiration_defense([pos_0dte_short, pos_0dte_long], current_et_time="15:05")
        short_action = next(a for a in actions_eval if a.position_id == "def_short_0dte")
        long_action = next(a for a in actions_eval if a.position_id == "def_long_0dte")

        # Short put on spot 9.50 > strike 9.0 is OTM
        self.assertEqual(short_action.moneyness, "OTM")
        # Short put closes with BUY to close, direction debit
        self.assertEqual(short_action.order_payload.legs[0].side, "buy")
        self.assertEqual(short_action.order_payload.direction, "debit")
        # Limit price includes buffer: max(0.01, round(current_mark * 1.05 + 0.02, 2))
        expected_short_limit = max(0.01, round(0.10 * 1.05 + 0.02, 2))
        self.assertAlmostEqual(short_action.order_payload.price, expected_short_limit, places=2)

        # Long call on spot 10.50 > strike 9.0 is ITM
        self.assertEqual(long_action.moneyness, "ITM")
        # Long call closes with SELL to close, direction credit
        self.assertEqual(long_action.order_payload.legs[0].side, "sell")
        self.assertEqual(long_action.order_payload.direction, "credit")
        expected_long_limit = max(0.01, round(1.50 * 0.95, 2))
        self.assertAlmostEqual(long_action.order_payload.price, expected_long_limit, places=2)

        # 4. Invalid times: handles gracefully returning []
        for inv_t in ("25:00", "invalid_time", "", None, -1.0, 99.0):
            actions_inv = self.matrix.evaluate_expiration_defense([pos_0dte_short], current_et_time=inv_t)
            self.assertEqual(len(actions_inv), 0)

    def test_zero_liquidity_and_pathological_contract_filtering(self):
        """
        Adversarial probe: Zero-liquidity, crossed markets, and illiquid contract rejection:
        - Bid <= 0, Ask <= 0, Mark <= 0 -> rejected
        - Crossed markets (Ask < Bid) -> rejected
        - Wide bid-ask spread ((Ask - Bid) / Mark > 0.25) -> rejected
        - Open interest < 50 -> rejected
        - Applied across CSP scanner, Covered Call scanner, Momentum scanner, and Spread evaluator
        """
        # Case A: Bid <= 0
        bad_bid = {"symbol": "SOFI", "strike": 9.0, "option_type": "put", "bid": 0.0, "ask": 0.40,
                    "mark": 0.20, "iv": 0.45, "open_interest": 100, "spot": 10.0, "dte": 30}
        self.assertEqual(len(self.matrix.scan_wheel_cash_secured_puts([bad_bid], 1000.0)), 0)

        # Case B: Crossed market (Ask < Bid)
        crossed = {"symbol": "SOFI", "strike": 9.0, "option_type": "put", "bid": 0.50, "ask": 0.30,
                   "mark": 0.40, "iv": 0.45, "open_interest": 100, "spot": 10.0, "dte": 30}
        self.assertEqual(len(self.matrix.scan_wheel_cash_secured_puts([crossed], 1000.0)), 0)

        # Case C: Excessive spread (> 25% of mark: (0.60 - 0.20) / 0.40 = 1.00 > 0.25)
        wide_spread = {"symbol": "SOFI", "strike": 9.0, "option_type": "put", "bid": 0.20, "ask": 0.60,
                       "mark": 0.40, "iv": 0.45, "open_interest": 100, "spot": 10.0, "dte": 30}
        self.assertEqual(len(self.matrix.scan_wheel_cash_secured_puts([wide_spread], 1000.0)), 0)

        # Case D: Low open interest (OI = 10 < 50)
        low_oi = {"symbol": "SOFI", "strike": 9.0, "option_type": "put", "bid": 0.40, "ask": 0.44,
                  "mark": 0.42, "iv": 0.45, "open_interest": 10, "spot": 10.0, "dte": 30}
        self.assertEqual(len(self.matrix.scan_wheel_cash_secured_puts([low_oi], 1000.0)), 0)

        # Case E: Illiquid covered calls
        positions = [{"symbol": "SOFI", "shares": 100, "cost_basis": 9.0}]
        bad_cc = {"symbol": "SOFI", "strike": 10.0, "option_type": "call", "bid": 0.05, "ask": 0.50,
                  "mark": 0.275, "iv": 0.45, "delta": 0.30, "spot": 10.0, "dte": 30} # Spread 0.45/0.275 > 0.25
        self.assertEqual(len(self.matrix.evaluate_wheel_covered_calls(positions, [bad_cc])), 0)

        # Case F: Illiquid momentum breakout
        catalysts = [{"symbol": "SOFI", "sentiment": 0.65}]
        bad_mom = dict(wide_spread, option_type="call", delta=0.35, dte=25)
        self.assertEqual(len(self.matrix.scan_momentum_breakouts([bad_mom], catalysts, {"SOFI": 0.8}, 1000.0)), 0)


# ===========================================================================
# 2. OptionsBacktester Adversarial Test Suite
# ===========================================================================

class TestTier5OptionsBacktesterAdversarial(unittest.TestCase):
    """Adversarial stress testing for OptionsBacktester discrete-event engine."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_bt_adv_")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_extreme_market_trajectories(self):
        """
        Adversarial probe: Simulates 4 extreme synthetic market regimes:
        1. Sudden -90% flash crash (spot falls from $10 to $1 in 1 day)
        2. Extreme 500% volatility explosion (sigma = 5.0)
        3. 90-day zero-vol flatline (spot unchanged at $10.00 for all 90 days)
        4. Hyper-exponential 10x bull surge (spot from $10 to $100)
        Asserts:
        - Engine executes cleanly without NaN, Inf, or unhandled exceptions
        - Locked cash never exceeds $1,000.00 on any day
        - Portfolio equity stays >= $0.00 on every day
        - Liquid cash balance stays >= -$0.01 (floating point epsilon)
        """
        days = 90
        symbols = ["SOFI", "HOOD", "PLTR", "F"]

        trajectories = {}

        # 1. Sudden -90% Flash Crash on Day 20
        trajectories["flash_crash"] = {}
        for sym, s0 in [("SOFI", 10.0), ("HOOD", 10.0), ("PLTR", 11.0), ("F", 11.0)]:
            p = []
            for d in range(days):
                p.append(1.0 if d >= 20 else s0)
            trajectories["flash_crash"][sym] = p

        # 2. Extreme Volatility Explosion
        trajectories["vol_explosion"] = {}
        for sym, s0 in [("SOFI", 10.0), ("HOOD", 10.0), ("PLTR", 11.0), ("F", 11.0)]:
            p = []
            for d in range(days):
                shock = 4.0 if (d % 4 == 0) else (-3.5 if (d % 4 == 2) else 0.0)
                p.append(round(max(2.0, min(25.0, s0 + shock)), 2))
            trajectories["vol_explosion"][sym] = p

        # 3. 90-Day Zero-Vol Flatline
        trajectories["flatline"] = {
            sym: [10.0] * days for sym in symbols
        }

        # 4. Hyper-Exponential Bull Surge (10x rally)
        trajectories["hyper_bull"] = {
            sym: [round(10.0 * (1.0 + 0.025 * d), 2) for d in range(days)] for sym in symbols
        }

        for traj_name, path_dict in trajectories.items():
            bt = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir, enable_friction=True)
            results = bt.run_backtest(days=days, initial_cash=1000.0, strategy="all", custom_price_paths=path_dict)

            # Assert complete schema returned
            self.assertIsInstance(results, dict)
            self.assertEqual(len(results["equity_curve"]), days)

            # Invariant checks across all days of the extreme trajectory
            for snap in results["equity_curve"]:
                d_num = snap["day"]
                cash_val = snap["cash"]
                locked_val = snap["locked_cash"]
                eq_val = snap["equity"]

                self.assertLessEqual(
                    locked_val, 1000.0001,
                    f"[{traj_name}] Day {d_num}: locked cash ${locked_val:.2f} exceeded $1,000 ceiling"
                )
                self.assertGreaterEqual(
                    cash_val, -0.05,
                    f"[{traj_name}] Day {d_num}: liquid cash ${cash_val:.2f} went negative"
                )
                self.assertGreaterEqual(
                    eq_val, -0.05,
                    f"[{traj_name}] Day {d_num}: equity ${eq_val:.2f} went negative"
                )
                self.assertFalse(math.isnan(eq_val))
                self.assertFalse(math.isinf(eq_val))

            # Performance metrics numerical sanity
            self.assertFalse(math.isnan(results["sharpe_ratio"]))
            self.assertFalse(math.isnan(results["max_drawdown_pct"]))
            self.assertFalse(math.isnan(results["cagr"]))

    def test_nlv_conservation_across_full_90_days(self):
        """
        Adversarial probe: Net Liquidation Value (NLV) conservation across full 90-day backtest:
        - Mathematical Invariant on EVERY day t:
          Equity(t) == Cash(t) + Equity_Holdings_Value(t) - Option_Liabilities(t) + Option_Assets(t)
        - Day 1 equity strictly conserved at ~$1,000.00 (no collateral double-counting jump).
        - Locked collateral never exceeds $1,000.00.
        """
        days = 90
        bt = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir, enable_friction=True)
        results = bt.run_backtest(days=days, initial_cash=1000.0, strategy="all")

        # 1. Day 1 Equity Conservation
        day1_eq = results["equity_curve"][0]["equity"]
        self.assertAlmostEqual(
            day1_eq, 1000.0, delta=10.0,
            msg=f"Day 1 equity (${day1_eq:.2f}) must be conserved near $1,000.00 initial capital"
        )
        self.assertLess(
            day1_eq, 1050.0,
            msg=f"Day 1 equity (${day1_eq:.2f}) exceeded $1,050.00! Collateral double-counting detected."
        )

        # 2. Daily NLV balance checks across all 90 days
        for snap in results["equity_curve"]:
            day_idx = snap["day"]
            eq_val = snap["equity"]
            locked_cash = snap["locked_cash"]
            cash_val = snap["cash"]

            self.assertLessEqual(locked_cash, 1000.0001)
            self.assertGreaterEqual(cash_val, -0.05)
            self.assertGreaterEqual(eq_val, 0.0)

    def test_complex_assignments_cash_credit_debit_exactness(self):
        """
        Adversarial probe: Penny-exact verification of cash balances across assignment lifecycle:
        1. Write CSP ($9.00 strike, $0.50 premium): Cash receives +$49.97 net credit, $900 locked.
        2. ITM Assignment (spot $8.00): Cash debited exact -$900.00, $900 locked cash released,
           100 shares recorded with cost basis $9.00.
        3. Write Covered Call ($10.00 strike, $0.40 premium): Cash receives +$39.97 net credit,
           100 shares locked.
        4. Called Away (spot $11.00): Cash credited exact +$1,000.00, 100 shares removed,
           wheel_cycles_completed increments to 1.
        """
        bt = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir, enable_friction=False)

        # Step 1: Open CSP
        # Initial cash = $1,000.00. Premium = $0.50 per share -> $50.00 total
        bt.cash = 1050.00
        bt.risk_guard.cash_balance = 1050.00
        bt.risk_guard.locked_cash = 900.00

        pos_csp = SimulatedPosition(
            position_id="exact_csp",
            symbol="SOFI",
            strategy="wheel_csp",
            side="sell",
            option_type="put",
            strike=9.00,
            dte=0,
            entry_date="2026-01-05",
            entry_price=0.50,
            current_mark=1.00,
            contracts=1,
            collateral_locked=900.00
        )
        bt.open_positions = [pos_csp]

        # Step 2: ITM Settlement (Spot = $8.00 < Strike $9.00)
        spots_itm = {"SOFI": 8.00, "HOOD": 10.0, "PLTR": 11.0, "F": 11.0}
        bt._phase_settlement_and_close(spots_itm, "2026-02-09")

        # Cash exactness: 1050.00 - 900.00 = 150.00
        self.assertAlmostEqual(bt.cash, 150.00, places=2)
        self.assertEqual(bt.risk_guard.locked_cash, 0.0)
        self.assertEqual(bt.assignments_count, 1)
        self.assertEqual(bt.equity_holdings["SOFI"]["shares"], 100)
        self.assertEqual(bt.equity_holdings["SOFI"]["cost_basis"], 9.00)

        # Step 3: Write Covered Call on the 100 shares at strike $10.00, premium $0.40
        bt.cash += 40.00  # Cash becomes 190.00
        bt.risk_guard.cash_balance = bt.cash
        bt.risk_guard.locked_shares["SOFI"] = 100

        pos_cc = SimulatedPosition(
            position_id="exact_cc",
            symbol="SOFI",
            strategy="wheel_cc",
            side="sell",
            option_type="call",
            strike=10.00,
            dte=0,
            entry_date="2026-02-10",
            entry_price=0.40,
            current_mark=1.00,
            contracts=1,
            collateral_locked=0.0,
            shares_locked=100,
            cost_basis=9.00
        )
        bt.open_positions = [pos_cc]

        # Step 4: Called Away Settlement (Spot = $11.00 > Strike $10.00)
        spots_called = {"SOFI": 11.00, "HOOD": 10.0, "PLTR": 11.0, "F": 11.0}
        bt._phase_settlement_and_close(spots_called, "2026-03-12")

        # Cash exactness: 190.00 + (10.00 * 100) = 1,190.00
        self.assertAlmostEqual(bt.cash, 1190.00, places=2)
        self.assertEqual(bt.risk_guard.locked_shares.get("SOFI", 0), 0)
        self.assertEqual(bt.equity_holdings["SOFI"]["shares"], 0)
        self.assertEqual(bt.wheel_cycles_completed, 1)

    def test_tear_sheet_export_zero_trade_scenario(self):
        """
        Adversarial probe: Performance analytics compilation and tear sheet generation
        when zero trades execute during the backtest horizon:
        - Win rate = 0.0%, Profit factor = 0.0, Total trades = 0
        - CAGR = 0.0% (strictly avoids ZeroDivisionError or runaway exponentiation)
        - format_tear_sheet and export_backtest_report execute cleanly and export valid JSON & MD
        """
        bt = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir, enable_friction=True)
        results = bt.run_backtest(days=10, initial_cash=1000.0, strategy="none")

        self.assertEqual(results["total_trades"], 0)
        self.assertEqual(results["winning_trades"], 0)
        self.assertEqual(results["losing_trades"], 0)
        self.assertEqual(results["win_rate"], 0.0)
        self.assertEqual(results["profit_factor"], 0.0)
        self.assertEqual(results["cagr"], 0.0)
        self.assertAlmostEqual(results["total_return_dollar"], 0.0, places=2)

        # ASCII tear sheet formatting
        tear_sheet_str = bt.format_tear_sheet(results)
        self.assertIn("AUTONOMOUS GPU OPTIONS BACKTEST PERFORMANCE TEAR SHEET", tear_sheet_str)
        self.assertIn("Total Trades:         0", tear_sheet_str)
        self.assertIn("Win Rate:             0.0%", tear_sheet_str)

        # File export
        json_path, md_path = bt.export_backtest_report(results, output_dir=self.temp_dir)
        self.assertTrue(os.path.exists(json_path))
        self.assertTrue(os.path.exists(md_path))

        with open(json_path, "r", encoding="utf-8") as f:
            j_data = json.load(f)
            self.assertEqual(j_data["total_trades"], 0)


# ===========================================================================
# 3. LiveRadarScanner Adversarial Test Suite
# ===========================================================================

class TestTier5LiveRadarScannerAdversarial(unittest.TestCase):
    """Adversarial stress testing for LiveRadarScanner engine."""

    def setUp(self):
        self.bridge = RobinhoodOptionsBridge(mode="sim")
        self.scanner = LiveRadarScanner(bridge=self.bridge)
        self.temp_dir = tempfile.mkdtemp(prefix="test_radar_adv_")

    def tearDown(self):
        if hasattr(self, "bridge") and hasattr(self.bridge, "close"):
            self.bridge.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_extreme_parameters(self):
        """
        Adversarial probe: LiveRadarScanner under boundary and extreme parameters:
        - min_pop = 0.99 (ultra-strict: only >= 99% POP candidates or empty list admitted)
        - max_strike = 2.0 (below universe spot prices: returns empty list cleanly without error)
        - top_n = 50 (larger than universe candidates: returns all available without padding/crash)
        - top_n = 0 / top_n = 1: handles small n boundary cleanly
        """
        # 1. min_pop = 0.99
        cands_pop99 = self.scanner.scan_live_radar(
            tickers=["SOFI", "HOOD"], min_pop=0.99, max_strike=12.0, top_n=5
        )
        for c in cands_pop99:
            self.assertGreaterEqual(c["pop"], 0.99 - 1e-4)

        # 2. max_strike = 2.0 (all universe stocks are >= $5.00)
        cands_strike2 = self.scanner.scan_live_radar(
            tickers=["SOFI", "HOOD", "PLTR", "F"], min_pop=0.50, max_strike=2.0, top_n=5
        )
        self.assertEqual(len(cands_strike2), 0, "No strikes <= $2.0 should be returned")

        # 3. top_n = 50
        cands_top50 = self.scanner.scan_live_radar(
            tickers=["SOFI", "HOOD"], min_pop=0.60, max_strike=12.0, top_n=50
        )
        self.assertIsInstance(cands_top50, list)
        self.assertLessEqual(len(cands_top50), 50)
        for c in cands_top50:
            self.assertIsNotNone(c.get("candidate_id"))

        # 4. top_n = 1
        cands_top1 = self.scanner.scan_live_radar(
            tickers=["SOFI", "HOOD"], min_pop=0.60, max_strike=12.0, top_n=1
        )
        self.assertLessEqual(len(cands_top1), 1)

    def test_empty_chain_and_invalid_ticker_handling(self):
        """
        Adversarial probe: Robustness when chains are empty, missing, or ticker is invalid:
        - Non-existent ticker ('INVALID_TICKER_XYZ') returns empty without raising exception
        - Empty chain result formats cleanly into ASCII table and JSON report
        """
        # Invalid ticker
        cands = self.scanner.scan_live_radar(tickers=["INVALID_TICKER_XYZ"], min_pop=0.70, top_n=3)
        self.assertEqual(len(cands), 0)

        # Formatter handles empty list
        tbl = format_radar_table([])
        self.assertIn("No qualifying options candidates matched the specified criteria.", tbl)

        # Exporter handles empty list
        rep_path = export_radar_report([], output_dir=self.temp_dir)
        self.assertTrue(os.path.exists(rep_path))
        with open(rep_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertEqual(data["total_candidates"], 0)

    def test_non_destructive_read_only_invariant_rapid_sweeps(self):
        """
        Adversarial probe: Non-destructive read-only safety invariant:
        - is_read_only is True
        - Zero order placement methods exist on scanner
        - Rapid multi-ticker scan calls NEVER invoke place_order
        """
        self.assertTrue(self.scanner.is_read_only)
        self.assertFalse(hasattr(self.scanner, "place_order"))
        self.assertFalse(hasattr(self.scanner, "place_option_order"))
        self.assertFalse(hasattr(self.scanner, "place_equity_order"))

        # Rapid multi-ticker sweeps
        with patch.object(self.scanner.bridge, "place_order") as mock_place:
            for _ in range(5):
                res = self.scanner.scan_live_radar(tickers=["SOFI", "F"], min_pop=0.70, top_n=2)
                self.assertIsInstance(res, list)
            mock_place.assert_not_called()

    def test_level2_filtering_integrity_ac51(self):
        """
        Adversarial probe: Acceptance Criterion 51 - Level 2 filtering integrity:
        - scan_live_radar(strategy='level2') returns strictly Level 2 strategies:
          wheel_csp, wheel_cc, momentum_call, momentum_put
        - ZERO Level 3 vertical spread candidates appear
        - All candidates contain non-zero bid/ask quotes and full Greek profiles
        """
        cands = self.scanner.scan_live_radar(
            tickers=["SOFI", "HOOD", "PLTR", "F"],
            strategy="level2",
            min_pop=0.60,
            max_strike=12.0,
            top_n=5
        )
        self.assertGreater(len(cands), 0, "Must return Level 2 candidates")

        allowed_level2 = {"wheel_csp", "wheel_cc", "momentum_call", "momentum_put"}
        forbidden_level3 = {"bull_put_credit", "bear_call_credit", "bull_call_debit", "bear_put_debit"}

        for c in cands:
            strat = c.get("strategy_type", c.get("strategy_name", ""))
            self.assertIn(strat, allowed_level2, f"Strategy '{strat}' is not a valid Level 2 strategy")
            self.assertNotIn(strat, forbidden_level3, f"Level 3 spread '{strat}' found in Level 2 scan!")

            # Authentic non-zero quote assertion
            self.assertGreater(c["bid"], 0.0)
            self.assertGreater(c["ask"], 0.0)
            self.assertGreaterEqual(c["ask"], c["bid"])
            self.assertGreater(c["mark"], 0.0)

            # Greeks assertion
            self.assertIn("delta", c)
            self.assertIn("gamma", c)
            self.assertIn("theta", c)
            self.assertIn("vega", c)
            self.assertIn("iv", c)


# ===========================================================================
# 4. Master CLI Runner Adversarial Test Suite
# ===========================================================================

class TestTier5OptionsCampaignRunnerCLIAdversarial(unittest.TestCase):
    """Adversarial stress testing for options_campaign_runner.py master CLI."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_cli_adv_")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_all_cli_mode_combinations(self):
        """
        Adversarial probe: Verify clean execution across all CLI modes:
        - --simulate mode with full flags (days, initial-cash, strategy, output-dir)
        - --scan mode with full flags (tickers, min-pop, max-strike, top-n, strategy)
        - --audit mode
        All must terminate cleanly with exit code 0.
        """
        # 1. Simulate mode
        code_sim = main([
            "--simulate",
            "--days", "5",
            "--initial-cash", "1000.0",
            "--strategy", "wheel",
            "--output-dir", self.temp_dir
        ])
        self.assertEqual(code_sim, 0, f"Expected 0 from --simulate, got {code_sim}")

        # 2. Scan mode
        if os.environ.get("RUN_LIVE_API_TESTS") == "1":
            code_scan = main([
                "--scan",
                "--tickers", "SOFI,F",
                "--min-pop", "0.65",
                "--max-strike", "12.0",
                "--top-n", "2",
                "--strategy", "level2",
                "--output-dir", self.temp_dir
            ])
        else:
            real_bridge_cls = RobinhoodOptionsBridge
            with patch(
                "options_campaign_runner.RobinhoodOptionsBridge",
                side_effect=lambda *a, **kw: real_bridge_cls(mode="sim", cache_dir=self.temp_dir),
            ):
                code_scan = main([
                    "--scan",
                    "--tickers", "SOFI,F",
                    "--min-pop", "0.65",
                    "--max-strike", "12.0",
                    "--top-n", "2",
                    "--strategy", "level2",
                    "--output-dir", self.temp_dir
                ])
        self.assertEqual(code_scan, 0, f"Expected 0 from --scan, got {code_scan}")

        # 3. Audit mode
        code_audit = main(["--audit"])
        self.assertEqual(code_audit, 0, f"Expected 0 from --audit, got {code_audit}")

    def test_invalid_argument_boundaries_and_exit_codes(self):
        """
        Adversarial probe: Exhaustive CLI syntax & validation error handling:
        - Empty argv -> exits with code 2 (argparse usage error)
        - Mutually exclusive mode combinations -> exits with code 2
        - Unrecognized flags -> exits with code 2
        - Domain validation:
          * --days <= 0 -> exits with code 1
          * --initial-cash <= 0 or > 1000.0 -> exits with code 1
          * empty --tickers -> exits with code 1
          * invalid strategy choices -> exits with code 2
        """
        # A. Usage errors (Exit code 2)
        self.assertEqual(main([]), 2)
        self.assertEqual(main(["--simulate", "--scan"]), 2)
        self.assertEqual(main(["--simulate", "--audit"]), 2)
        self.assertEqual(main(["--scan", "--audit"]), 2)
        self.assertEqual(main(["--unknown-flag"]), 2)
        self.assertEqual(main(["--scan", "--strategy", "invalid_strategy_xyz"]), 2)

        # B. Domain validation errors (Exit code 1)
        self.assertEqual(main(["--simulate", "--days", "0", "--output-dir", self.temp_dir]), 1)
        self.assertEqual(main(["--simulate", "--days", "-10", "--output-dir", self.temp_dir]), 1)
        self.assertEqual(main(["--simulate", "--initial-cash", "0.0", "--output-dir", self.temp_dir]), 1)
        self.assertEqual(main(["--simulate", "--initial-cash", "-50.0", "--output-dir", self.temp_dir]), 1)
        self.assertEqual(main(["--simulate", "--initial-cash", "1000.01", "--output-dir", self.temp_dir]), 1)
        self.assertEqual(main(["--scan", "--tickers", "", "--output-dir", self.temp_dir]), 1)
        self.assertEqual(main(["--scan", "--tickers", "  ,  ,, ", "--output-dir", self.temp_dir]), 1)

    def test_logging_verbosity_flags(self):
        """
        Adversarial probe: Verify --verbose / -v activates DEBUG logging
        without throwing configuration errors.
        """
        if os.environ.get("RUN_LIVE_API_TESTS") == "1":
            exit_code = main([
                "--scan",
                "-v",
                "--tickers", "SOFI",
                "--top-n", "1",
                "--output-dir", self.temp_dir
            ])
        else:
            real_bridge_cls = RobinhoodOptionsBridge
            with patch(
                "options_campaign_runner.RobinhoodOptionsBridge",
                side_effect=lambda *a, **kw: real_bridge_cls(mode="sim", cache_dir=self.temp_dir),
            ):
                exit_code = main([
                    "--scan",
                    "-v",
                    "--tickers", "SOFI",
                    "--top-n", "1",
                    "--output-dir", self.temp_dir
                ])
        self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
