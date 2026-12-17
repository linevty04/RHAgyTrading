#!/usr/bin/env python3
"""
Empirical Challenger Test Suite for Milestone 5 Iteration 2 (challenger_m5_iter2_1).
Part of the Autonomous GPU-accelerated Quantitative Options Trading Campaign.

Empirically challenges simulation mechanics, accounting conservation, and risk bounds:
1. Multi-horizon Day 1 portfolio equity conservation (10, 30, 90 days):
   - Day 1 equity strictly equals ~$1,000.00 (within friction bounds) and NEVER exceeds $1,050.
2. Worthless expiration equity curve and drawdown:
   - When CSP expires worthless, equity smoothly reflects retained premium without false -46% drawdown.
3. Zero-trade simulation CAGR verification:
   - Realistic CAGR (< 15%, strictly 0.0%), completely eliminating +1,207,449,340% artifact.
4. Total committed cash ceiling across adversarial market paths:
   - Committed cash (locked_cash) NEVER exceeds $1,000.00 under any market path.
"""

from __future__ import annotations

import os
import sys
import math
import shutil
import tempfile
import unittest
from typing import Dict, List

# Ensure campaign root is on sys.path
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_ROOT = os.path.dirname(TEST_DIR)
if CAMPAIGN_ROOT not in sys.path:
    sys.path.insert(0, CAMPAIGN_ROOT)

from options_backtester import (
    OptionsBacktester,
    SimulatedPosition,
    TradeRecord,
    DailySnapshot,
)
from risk_guard import (
    OptionsRiskGuard,
    RiskAssertionError,
    NakedCallViolationError,
    CollateralViolationError,
    BudgetExceededError,
)


class TestMilestone5Iteration2EmpiricalChallenges(unittest.TestCase):
    """Adversarial and empirical verification suite for Milestone 5 Iteration 2."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="challenger_m5_iter2_")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -----------------------------------------------------------------------
    # Challenge 1: Day 1 Equity Conservation across 10, 30, and 90-Day Horizons
    # -----------------------------------------------------------------------

    def test_day1_equity_conservation_multi_horizon(self):
        """
        Executes 10-day, 30-day, and 90-day simulations.
        Asserts:
        - Day 1 portfolio equity strictly equals ~$1,000.00 (within $1.00 friction when frictionless,
          and within $5.00 bid-ask spread/slippage/fees when friction enabled).
        - Day 1 portfolio equity NEVER exceeds $1,050.00 upon opening a CSP (guaranteeing no collateral double counting).
        """
        horizons = [10, 30, 90]
        strategies = ["wheel", "all"]

        for days in horizons:
            for strat in strategies:
                # Part A: With realistic market friction
                bt_friction = OptionsBacktester(
                    initial_cash=1000.0,
                    reports_dir=self.temp_dir,
                    enable_friction=True,
                    seed=42
                )
                res_f = bt_friction.run_backtest(
                    days=days,
                    initial_cash=1000.0,
                    strategy=strat
                )

                snap_day1_f = res_f["equity_curve"][0]
                day1_eq_f = snap_day1_f["equity"]
                day1_locked_f = snap_day1_f["locked_cash"]
                day1_cash_f = snap_day1_f["cash"]

                # Assert Day 1 equity strictly conforms to ~$1,000.00
                self.assertGreaterEqual(
                    day1_eq_f, 990.0,
                    f"[{days}d/{strat}/friction] Day 1 equity ${day1_eq_f:.2f} dragged too low by friction!"
                )
                self.assertLessEqual(
                    day1_eq_f, 1010.0,
                    f"[{days}d/{strat}/friction] Day 1 equity ${day1_eq_f:.2f} inflated above valid friction range!"
                )
                # Hard invariant: NEVER exceeds $1,050.00 upon opening a CSP
                self.assertLess(
                    day1_eq_f, 1050.0,
                    f"[{days}d/{strat}/friction] Day 1 equity ${day1_eq_f:.2f} exceeded $1,050 ceiling (collateral double counting detected)!"
                )

                # Part B: Frictionless verification (exact conservation test)
                bt_nofriction = OptionsBacktester(
                    initial_cash=1000.0,
                    reports_dir=self.temp_dir,
                    enable_friction=False,
                    seed=42
                )
                res_nf = bt_nofriction.run_backtest(
                    days=days,
                    initial_cash=1000.0,
                    strategy=strat
                )

                snap_day1_nf = res_nf["equity_curve"][0]
                day1_eq_nf = snap_day1_nf["equity"]

                # Assert frictionless Day 1 equity strictly equals $1,000.00 within $1.00
                self.assertAlmostEqual(
                    day1_eq_nf, 1000.0, delta=1.0,
                    msg=f"[{days}d/{strat}/frictionless] Day 1 equity ${day1_eq_nf:.2f} must equal ~$1,000.00!"
                )
                self.assertLess(
                    day1_eq_nf, 1050.0,
                    f"[{days}d/{strat}/frictionless] Day 1 equity ${day1_eq_nf:.2f} exceeded $1,050 ceiling!"
                )

    # -----------------------------------------------------------------------
    # Challenge 2: Worthless Expiration Equity Curve & Drawdown Analysis
    # -----------------------------------------------------------------------

    def test_worthless_expiration_smooth_equity_curve_no_false_drawdown(self):
        """
        Adversarially probes option expiration lifecycle for Cash-Secured Puts:
        - When a CSP is opened: Cash += Premium ($50), Collateral locked = $900, Liability = -$50 -> Equity = $1,000.
        - As time elapses and spot stays OTM: mark decays towards $0.00.
        - At expiration (DTE=0, spot > strike): CSP expires worthless, unlocking $900 collateral.
        - Invariant 1: Equity smoothly increases from $1,000.00 to $1,050.00 as premium is earned.
        - Invariant 2: Max drawdown during this entire lifecycle MUST be < 2.0% (and strictly zero under flat spot),
          completely eliminating the prior false -46% drawdown artifact.
        """
        bt = OptionsBacktester(
            initial_cash=1000.0,
            reports_dir=self.temp_dir,
            enable_friction=False
        )

        days = 30
        strike = 9.0
        entry_premium = 0.50
        collateral = strike * 100.0  # 900.0

        # Construct a synthetic market path where SOFI stays comfortably above strike (OTM put)
        spots_day0 = {"SOFI": 11.0, "HOOD": 11.0, "PLTR": 11.0, "F": 11.0}

        # Day 0 initial state
        bt.reset(initial_cash=1000.0)
        self.assertEqual(bt._calculate_current_equity(spots_day0), 1000.0)

        # Open CSP at Day 1
        pos = SimulatedPosition(
            position_id="test_worthless_exp_probe",
            symbol="SOFI",
            strategy="wheel_csp",
            side="sell",
            option_type="put",
            strike=strike,
            dte=20,
            entry_date="2026-01-05",
            entry_price=entry_premium,
            current_mark=entry_premium,
            contracts=1,
            collateral_locked=collateral
        )
        bt.open_positions.append(pos)
        bt.cash += entry_premium * 100.0  # $1,050.00
        bt.risk_guard.cash_balance = bt.cash
        bt.risk_guard.locked_cash = collateral

        # Test equity right after opening:
        eq_opened = bt._calculate_current_equity(spots_day0)
        self.assertEqual(
            eq_opened, 1000.0,
            f"Equity right after opening must be exactly $1,000.00, got {eq_opened}"
        )

        # Now simulate 20 days until expiration
        daily_equities = [eq_opened]
        for d in range(1, 21):
            dte_remaining = 20 - d
            pos.dte = dte_remaining
            # Option mark decays as DTE approaches 0 (spot $11.00 > strike $9.00 -> deep OTM put)
            new_mark = bt.reprice_option("put", spot=11.0, strike=strike, dte=dte_remaining)
            pos.current_mark = new_mark

            if dte_remaining == 0:
                # Expire worthless at 16:00 ET
                bt._phase_settlement_and_close(spots_day0, f"2026-01-{5+d:02d}")

            eq_today = bt._calculate_current_equity(spots_day0)
            daily_equities.append(eq_today)

        # Invariant checks across daily equity progression:
        # 1. Final equity after worthless expiration must equal $1,050.00
        final_equity = daily_equities[-1]
        self.assertAlmostEqual(
            final_equity, 1050.0, places=2,
            msg=f"Final equity after worthless expiration must be $1,050.00, got {final_equity}"
        )

        # 2. Daily equity must be monotonically non-decreasing (smooth appreciation)
        for i in range(1, len(daily_equities)):
            self.assertGreaterEqual(
                daily_equities[i], daily_equities[i - 1] - 1e-4,
                f"Equity decreased on day {i}: {daily_equities[i]} < {daily_equities[i-1]}"
            )

        # 3. Maximum drawdown across the lifecycle must be 0.0%
        peak = 1000.0
        max_dd_pct = 0.0
        for eq in daily_equities:
            peak = max(peak, eq)
            dd = (peak - eq) / peak * 100.0
            max_dd_pct = max(max_dd_pct, dd)

        self.assertAlmostEqual(
            max_dd_pct, 0.0, places=4,
            msg=f"Max drawdown for worthless expiration must be 0.0%, got {max_dd_pct}% (prior defect was -46%)"
        )

    # -----------------------------------------------------------------------
    # Challenge 3: Zero-Trade Simulation Realistic CAGR (< 15%)
    # -----------------------------------------------------------------------

    def test_zero_trade_simulation_cagr_realistic(self):
        """
        Adversarially forces zero trades to execute across multiple simulation horizons:
        - 10-day, 30-day, and 90-day runs with no trading signals or restricted capital.
        - Verifies that CAGR is reported realistically (< 15%, strictly 0.00%).
        - Asserts that the prior runaway exponentiation artifact (+1,207,449,340%) is completely eliminated.
        """
        for days in [10, 30, 90]:
            bt = OptionsBacktester(
                initial_cash=1000.0,
                reports_dir=self.temp_dir,
                enable_friction=True
            )

            res = bt.run_backtest(
                days=days,
                initial_cash=1000.0,
                strategy="none"
            )

            # Assert 0 trades were opened or closed
            self.assertEqual(res["total_trades"], 0, f"Expected 0 trades, got {res['total_trades']}")
            self.assertEqual(len(bt.open_positions), 0)

            # Ending equity strictly equals initial cash
            self.assertAlmostEqual(res["total_equity"], 1000.0, places=2)
            self.assertAlmostEqual(res["total_return_pct"], 0.0, places=2)

            # CAGR verification:
            cagr = res["cagr"]
            self.assertLess(
                cagr, 15.0,
                f"[{days}d zero-trade] CAGR {cagr}% must be realistic (< 15.0%)!"
            )
            self.assertAlmostEqual(
                cagr, 0.0, places=2,
                msg=f"[{days}d zero-trade] CAGR must be 0.00% when no return is generated, got {cagr}%"
            )

    # -----------------------------------------------------------------------
    # Challenge 4: Committed Cash Ceiling ($1,000.00) Across Adversarial Paths
    # -----------------------------------------------------------------------

    def test_total_committed_cash_bounded_under_adversarial_market_paths(self):
        """
        Executes simulations across 4 adversarial market paths:
        1. Extreme Bullish Exponential (Spot +200%)
        2. Flash Crash & Continuous Bleed (Spot -80%)
        3. Violent Jump Churn & High Volatility Whipsaw
        4. Stagnant Flatline

        Verifies:
        - Total committed cash (locked_cash) NEVER exceeds $1,000.00 on any day.
        - Liquid cash balance (cash) NEVER drops below $0.00.
        - RiskGuard actively rejects any allocation that would exceed $1,000.00.
        """
        days = 90
        paths = {}

        # 1. Extreme Bullish Exponential
        paths["hyper_bull"] = {
            sym: [round(min(30.0, s0 * (1.0 + 0.02 * d)), 2) for d in range(days)]
            for sym, s0 in [("SOFI", 9.5), ("HOOD", 10.5), ("PLTR", 11.5), ("F", 11.0)]
        }

        # 2. Flash Crash & Continuous Bleed
        paths["flash_crash"] = {
            sym: [round(max(3.0, s0 * (1.0 - 0.015 * d)), 2) for d in range(days)]
            for sym, s0 in [("SOFI", 9.5), ("HOOD", 10.5), ("PLTR", 11.5), ("F", 11.0)]
        }

        # 3. Violent Jump Churn
        paths["violent_churn"] = {}
        for sym, s0 in [("SOFI", 9.5), ("HOOD", 10.5), ("PLTR", 11.5), ("F", 11.0)]:
            p = []
            for d in range(days):
                spike = 3.0 if (d % 6 == 0) else (-2.5 if (d % 6 == 3) else 0.0)
                val = max(4.0, min(24.0, s0 + spike + math.sin(d)))
                p.append(round(val, 2))
            paths["violent_churn"][sym] = p

        # 4. Stagnant Flatline
        paths["flatline"] = {
            sym: [s0] * days
            for sym, s0 in [("SOFI", 9.5), ("HOOD", 10.5), ("PLTR", 11.5), ("F", 11.0)]
        }

        for path_name, trajectory in paths.items():
            bt = OptionsBacktester(
                initial_cash=1000.0,
                reports_dir=self.temp_dir,
                enable_friction=True
            )
            res = bt.run_backtest(
                days=days,
                initial_cash=1000.0,
                strategy="all",
                custom_price_paths=trajectory
            )

            # Invariant: locked_cash <= $1,000.00 and cash >= 0.00 on every single day
            for snap in res["equity_curve"]:
                day_num = snap["day"]
                locked = snap["locked_cash"]
                cash = snap["cash"]
                equity = snap["equity"]

                self.assertLessEqual(
                    locked, 1000.0001,
                    f"[{path_name}] Day {day_num}: committed cash ${locked:.2f} exceeded $1,000.00 limit!"
                )
                self.assertGreaterEqual(
                    cash, -1e-4,
                    f"[{path_name}] Day {day_num}: liquid cash ${cash:.2f} dropped below $0.00!"
                )
                self.assertGreaterEqual(
                    equity, -1e-4,
                    f"[{path_name}] Day {day_num}: portfolio equity ${equity:.2f} dropped below $0.00!"
                )

        # Direct RiskGuard Assertion: Attempting to commit > $1,000 must raise RiskAssertionError
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0)
        # Allocate $900 CSP
        ok1, reason1 = guard.can_allocate_csp(strike=9.0)
        self.assertTrue(ok1)
        guard.locked_cash = 900.0

        # Attempt to allocate another CSP requiring $200 (Total $1,100 > $1,000)
        ok2, reason2 = guard.can_allocate_csp(strike=2.0)
        self.assertFalse(ok2, "RiskGuard must disallow allocation exceeding $1,000 collateral")

        # Directly testing assert_total_cash_risk
        with self.assertRaises(RiskAssertionError):
            guard.assert_total_cash_risk(proposed_risk=200.0, current_committed_risk=guard.locked_cash)


if __name__ == "__main__":
    unittest.main()
