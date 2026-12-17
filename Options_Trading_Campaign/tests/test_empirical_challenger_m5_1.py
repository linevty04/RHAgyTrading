#!/usr/bin/env python3
"""
Empirical Challenger Test Suite for Milestone 5 (challenger_m5_1).
Part of the Autonomous GPU-accelerated Quantitative Options Trading Campaign.

Empirically challenges simulation mechanics, mathematical invariants, and risk bounds:
1. Backtest Stress Across Market Trajectories (Bullish, Severe Bearish, Volatile Chop, Zero-Vol Flatline).
   - Invariant: locked cash NEVER exceeds $1,000.00.
   - Invariant: uncovered short calls are NEVER approved.
2. Circuit Breaker Boundary Stress (-$150.00 threshold halts opening orders, permits closing orders).
3. Friction & Slippage Drag Stress (friction strictly reduces returns).
4. Tactical Wheel Assignment Mechanics (ITM Put assigns into 100 shares; ITM CC liquidates 100 shares).
5. Mathematical Invariant Probe: Equity Accounting & Collateral Double-Counting Analysis.
"""

from __future__ import annotations

import os
import sys
import math
import shutil
import tempfile
import unittest

# Ensure campaign root is on sys.path
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_ROOT = os.path.dirname(TEST_DIR)
if CAMPAIGN_ROOT not in sys.path:
    sys.path.insert(0, CAMPAIGN_ROOT)

from options_backtester import (
    OptionsBacktester,
    SimulatedPosition,
    TradeRecord,
    DailySnapshot
)
from risk_guard import (
    OptionsRiskGuard,
    RiskAssertionError,
    NakedCallViolationError,
    CollateralViolationError,
    BudgetExceededError
)


class TestMilestone5EmpiricalChallenges(unittest.TestCase):
    """Adversarial and empirical verification suite for Milestone 5."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="challenger_m5_")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -----------------------------------------------------------------------
    # Challenge 1: Backtest Stress Across Market Trajectories
    # -----------------------------------------------------------------------

    def test_backtest_stress_across_varied_trajectories(self):
        """
        Runs 90-day simulations across 4 synthetic market paths:
        1. Bullish jump-diffusion
        2. Severe bearish crash
        3. High-volatility chop
        4. Zero-vol flatline
        Verifies:
        - Total committed cash (locked_cash) NEVER exceeds $1,000.00 on any day.
        - Uncovered short calls are NEVER approved (zero naked calls).
        """
        days = 90
        symbols = ["SOFI", "HOOD", "PLTR", "F"]

        trajectories = {}

        # 1. Bullish Jump-Diffusion: Spots rally 80-120% with periodic jumps
        trajectories["bullish"] = {}
        for sym, s0 in [("SOFI", 9.5), ("HOOD", 10.5), ("PLTR", 11.5), ("F", 11.0)]:
            path = []
            curr = s0
            for d in range(days):
                curr = curr * (1.0 + 0.008 + (0.05 if d % 15 == 0 else 0.0))
                path.append(round(min(25.0, curr), 2))
            trajectories["bullish"][sym] = path

        # 2. Severe Bearish Crash: Spots crash 60% with sharp downward gaps
        trajectories["severe_bearish"] = {}
        for sym, s0 in [("SOFI", 9.5), ("HOOD", 10.5), ("PLTR", 11.5), ("F", 11.0)]:
            path = []
            curr = s0
            for d in range(days):
                curr = curr * (1.0 - 0.012 - (0.08 if d % 12 == 0 else 0.0))
                path.append(round(max(4.0, curr), 2))
            trajectories["severe_bearish"][sym] = path

        # 3. High-Volatility Chop: Spots oscillate wildly between $6 and $14
        trajectories["high_vol_chop"] = {}
        for sym, s0 in [("SOFI", 9.5), ("HOOD", 10.5), ("PLTR", 11.5), ("F", 11.0)]:
            path = []
            for d in range(days):
                osc = s0 + 3.5 * math.sin(2.0 * math.pi * d / 10.0) + (1.0 if d % 4 == 0 else -1.0)
                path.append(round(max(4.0, min(22.0, osc)), 2))
            trajectories["high_vol_chop"][sym] = path

        # 4. Zero-Vol Flatline: Spots remain constant for all 90 days
        trajectories["zero_vol_flatline"] = {}
        for sym, s0 in [("SOFI", 9.5), ("HOOD", 10.5), ("PLTR", 11.5), ("F", 11.0)]:
            trajectories["zero_vol_flatline"][sym] = [s0] * days

        # Execute simulations across all 4 trajectories
        for traj_name, path_dict in trajectories.items():
            backtester = OptionsBacktester(
                initial_cash=1000.0,
                reports_dir=self.temp_dir,
                enable_friction=True
            )
            results = backtester.run_backtest(
                days=days,
                initial_cash=1000.0,
                strategy="all",
                custom_price_paths=path_dict
            )

            # Verification 1: Committed cash never exceeds $1,000.00
            for snap in results["equity_curve"]:
                locked_cash = snap["locked_cash"]
                self.assertLessEqual(
                    locked_cash, 1000.0001,
                    f"[{traj_name}] Day {snap['day']}: locked cash ${locked_cash:.2f} exceeded $1,000.00 ceiling!"
                )
                self.assertGreaterEqual(
                    snap["cash"], -1e-4,
                    f"[{traj_name}] Day {snap['day']}: cash balance went negative (${snap['cash']:.2f})!"
                )

            # Verification 2: Zero uncovered short calls (zero naked calls)
            for trade in results["trade_log"]:
                if trade["strategy"] == "wheel_cc":
                    # Must have held 100 shares backing
                    self.assertEqual(trade["side"], "sell")
                elif trade["side"] == "sell" and trade.get("option_type") == "call":
                    # Any short call must be part of a defined risk spread or covered call
                    self.assertIn(trade["strategy"], ("wheel_cc", "bear_call_credit"))

            # Direct assertion against RiskGuard Naked Call rejection
            naked_order = {
                "symbol": "SOFI",
                "quantity": 1,
                "strategy_type": "naked_call",
                "legs": [{"side": "sell", "position_effect": "open", "option_type": "call", "strike_price": 10.0}]
            }
            with self.assertRaises(RiskAssertionError):
                backtester.risk_guard.validate_order(naked_order, current_portfolio={})

    # -----------------------------------------------------------------------
    # Challenge 2: Circuit Breaker Boundary Stress
    # -----------------------------------------------------------------------

    def test_circuit_breaker_boundary_stress(self):
        """
        Verifies that when cumulative intraday loss reaches -$150.00:
        1. Circuit breaker trips.
        2. All new opening orders are halted/rejected.
        3. Closing orders remain strictly permitted.
        """
        guard = OptionsRiskGuard(max_capital=1000.0, cash_balance=1000.0, circuit_breaker_limit=-150.0)

        # Baseline: zero loss
        self.assertFalse(guard.circuit_breaker_active)
        tripped, _ = guard.check_circuit_breakers()
        self.assertFalse(tripped)

        # Loss of -$149.99 (just below -$150 threshold)
        guard.update_daily_pnl(realized_delta=-149.99)
        tripped, _ = guard.check_circuit_breakers()
        self.assertFalse(tripped, "Circuit breaker should not trip at -$149.99")

        # Loss reaches -$150.00 exactly
        guard.update_daily_pnl(realized_delta=-0.01) # Cumulative = -150.00
        tripped, reason = guard.check_circuit_breakers()
        self.assertTrue(tripped, "Circuit breaker MUST trip at -$150.00 cumulative loss")
        self.assertTrue(guard.circuit_breaker_active)

        # 1. Opening order attempt must fail with RiskAssertionError
        open_csp_order = {
            "symbol": "SOFI",
            "quantity": 1,
            "legs": [{"side": "sell", "position_effect": "open", "option_type": "put", "strike_price": 8.0}]
        }
        with self.assertRaises(RiskAssertionError) as ctx:
            guard.validate_order(open_csp_order)
        self.assertIn("Circuit breaker active", str(ctx.exception))

        open_mom_order = {
            "symbol": "PLTR",
            "quantity": 1,
            "legs": [{"side": "buy", "position_effect": "open", "option_type": "call", "strike_price": 12.0}]
        }
        with self.assertRaises(RiskAssertionError) as ctx:
            guard.validate_order(open_mom_order)
        self.assertIn("Circuit breaker active", str(ctx.exception))

        # 2. Closing orders must be permitted
        close_short_order = {
            "symbol": "SOFI",
            "quantity": 1,
            "legs": [{"side": "buy", "position_effect": "close", "option_type": "put", "strike_price": 8.0}]
        }
        allowed = guard.validate_order(close_short_order)
        self.assertTrue(allowed, "Closing buy-to-close order MUST be permitted when circuit breaker is tripped")

        close_long_order = {
            "symbol": "PLTR",
            "quantity": 1,
            "legs": [{"side": "sell", "position_effect": "close", "option_type": "call", "strike_price": 12.0}]
        }
        allowed_long = guard.validate_order(close_long_order)
        self.assertTrue(allowed_long, "Closing sell-to-close order MUST be permitted when circuit breaker is tripped")

        # 3. Verify in Backtester simulation loop
        backtester = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir)
        backtester.risk_guard.update_daily_pnl(realized_delta=-150.0)
        spots = {"SOFI": 9.5, "HOOD": 10.5, "PLTR": 11.5, "F": 11.0}
        backtester._phase_strategy_allocation(spots, "2026-01-05", strategy_mode="all")
        self.assertEqual(len(backtester.open_positions), 0, "No new positions opened during tripped circuit breaker")

    # -----------------------------------------------------------------------
    # Challenge 3: Friction & Slippage Drag Stress
    # -----------------------------------------------------------------------

    def test_friction_and_slippage_drag_stress(self):
        """
        Verifies that execution friction (bid-ask spread and slippage)
        strictly lowers realized returns compared to frictionless mid-market pricing.
        """
        # Part A: Direct microstructure pricing comparison
        bt_f = OptionsBacktester(initial_cash=1000.0, enable_friction=True, reports_dir=self.temp_dir)
        bt_nof = OptionsBacktester(initial_cash=1000.0, enable_friction=False, reports_dir=self.temp_dir)

        mark = 0.50
        spot = 10.0
        strike = 9.0
        dte = 20

        # Buy side
        buy_f, fee_b_f = bt_f.compute_fill_price("buy", mark, spot, strike, dte)
        buy_nof, fee_b_nof = bt_nof.compute_fill_price("buy", mark, spot, strike, dte)

        self.assertGreater(buy_f, buy_nof, "Frictional buy fill must exceed frictionless mark")
        self.assertEqual(buy_nof, mark)
        self.assertGreater(fee_b_f, fee_b_nof)

        # Sell side
        sell_f, fee_s_f = bt_f.compute_fill_price("sell", mark, spot, strike, dte)
        sell_nof, fee_s_nof = bt_nof.compute_fill_price("sell", mark, spot, strike, dte)

        self.assertLess(sell_f, sell_nof, "Frictional sell fill must be lower than frictionless mark")
        self.assertEqual(sell_nof, mark)
        self.assertGreater(fee_s_f, fee_s_nof)

        # Part B: End-to-end backtest on identical deterministic market trajectory
        days = 30
        paths = bt_f._generate_merton_paths(days)

        res_f = bt_f.run_backtest(days=days, initial_cash=1000.0, strategy="all", custom_price_paths=paths)
        res_nof = bt_nof.run_backtest(days=days, initial_cash=1000.0, strategy="all", custom_price_paths=paths)

        # When trades occur, net realized return with friction must be <= frictionless return
        if res_f["total_trades"] > 0 and res_nof["total_trades"] > 0:
            total_pnl_f = sum(t["pnl"] for t in res_f["trade_log"])
            total_pnl_nof = sum(t["pnl"] for t in res_nof["trade_log"])
            self.assertLess(
                total_pnl_f, total_pnl_nof,
                f"Frictional trade PnL (${total_pnl_f:.2f}) must be strictly less than frictionless PnL (${total_pnl_nof:.2f})"
            )

    # -----------------------------------------------------------------------
    # Challenge 4: Tactical Wheel Assignment Mechanics
    # -----------------------------------------------------------------------

    def test_tactical_wheel_assignment_mechanics(self):
        """
        Verifies:
        1. ITM put at expiration (S_T < K) assigns into 100 shares, deducting cash and adding equity holdings.
        2. Covered call with S_T > K at expiration liquidates 100 shares at strike K, completing a full wheel cycle.
        """
        bt = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir, enable_friction=False)

        # Step 1: Simulate open CSP on SOFI: strike 9.0, entry_price 0.50, DTE = 0
        pos_csp = SimulatedPosition(
            position_id="csp_assign_test",
            symbol="SOFI",
            strategy="wheel_csp",
            side="sell",
            option_type="put",
            strike=9.0,
            dte=0,
            entry_date="2026-01-05",
            entry_price=0.50,
            current_mark=1.00,
            contracts=1,
            collateral_locked=900.0
        )
        bt.open_positions = [pos_csp]
        bt.cash = 1050.0 # $1,000 capital + $50 premium
        bt.risk_guard.cash_balance = 1050.0
        bt.risk_guard.locked_cash = 900.0

        # S_T = 8.00 < K (9.00) -> Put expires ITM
        spots_itm = {"SOFI": 8.00, "HOOD": 10.0, "PLTR": 11.0, "F": 11.0}
        bt._phase_settlement_and_close(spots_itm, "2026-02-09")

        # Invariants on CSP Assignment:
        self.assertEqual(len(bt.open_positions), 0, "Position should be closed after assignment")
        self.assertEqual(bt.assignments_count, 1, "assignments_count must increment to 1")
        self.assertEqual(bt.risk_guard.locked_cash, 0.0, "Locked cash must be released upon assignment")
        self.assertIn("SOFI", bt.equity_holdings, "SOFI shares must be recorded in equity holdings")
        self.assertEqual(bt.equity_holdings["SOFI"]["shares"], 100, "Must hold 100 shares after assignment")
        self.assertEqual(bt.equity_holdings["SOFI"]["cost_basis"], 9.0, "Cost basis must equal strike $9.0")
        self.assertEqual(bt.cash, 150.0, f"Cash must be 1050 - 900 = 150.0, got {bt.cash}")

        # Verify trade record
        self.assertEqual(len(bt.closed_trades), 1)
        t_assign = bt.closed_trades[0]
        self.assertEqual(t_assign.exit_reason, "assigned")
        self.assertEqual(t_assign.exit_price, 9.0)

        # Step 2: Now write Covered Call on the 100 shares of SOFI at strike 9.50, entry_price 0.40, DTE = 0
        pos_cc = SimulatedPosition(
            position_id="cc_called_away_test",
            symbol="SOFI",
            strategy="wheel_cc",
            side="sell",
            option_type="call",
            strike=9.50,
            dte=0,
            entry_date="2026-02-10",
            entry_price=0.40,
            current_mark=1.50,
            contracts=1,
            collateral_locked=0.0,
            shares_locked=100,
            cost_basis=9.0
        )
        bt.open_positions = [pos_cc]
        bt.cash = 190.0 # $150 + $40 CC premium
        bt.risk_guard.cash_balance = 190.0
        bt.risk_guard.locked_shares["SOFI"] = 100

        # S_T = 11.00 > K (9.50) -> Call expires ITM -> Called away!
        spots_cc_itm = {"SOFI": 11.00, "HOOD": 10.0, "PLTR": 11.0, "F": 11.0}
        bt._phase_settlement_and_close(spots_cc_itm, "2026-03-12")

        # Invariants on CC Called Away:
        self.assertEqual(len(bt.open_positions), 0, "Position should be closed after being called away")
        self.assertEqual(bt.wheel_cycles_completed, 1, "wheel_cycles_completed must increment to 1")
        self.assertEqual(bt.risk_guard.locked_shares.get("SOFI", 0), 0, "Locked shares must be released")
        self.assertEqual(bt.equity_holdings["SOFI"]["shares"], 0, "Shares holding must be reduced to 0")
        # Cash proceeds: 190 + (9.50 * 100) = 190 + 950 = 1140.0
        self.assertEqual(bt.cash, 1140.0, f"Cash proceeds must be $1,140.00, got {bt.cash}")

        # Verify trade record
        self.assertEqual(len(bt.closed_trades), 2)
        t_called = bt.closed_trades[1]
        self.assertEqual(t_called.exit_reason, "called_away")
        self.assertEqual(t_called.exit_price, 9.50)
        # PnL: stock_gain (9.50 - 9.0)*100 = 50 + prem_gain (0.40 * 100) = 40 -> total +90
        self.assertEqual(t_called.pnl, 90.0)

    # -----------------------------------------------------------------------
    # Challenge 5: Mathematical Invariant Probe: Equity Collateral Double-Counting
    # -----------------------------------------------------------------------

    def test_equity_accounting_collateral_double_counting_defect(self):
        """
        Adversarial inspection of options_backtester.py line 814:
            equity = self.cash + self.risk_guard.locked_cash
        Empirically probes whether locked cash collateral is double-counted as equity,
        inflating initial equity by $900 and triggering artificial 46% drawdowns upon expiry.
        """
        bt = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir, enable_friction=False)

        # Baseline: before opening any trade
        spots = {"SOFI": 9.50, "HOOD": 10.50, "PLTR": 11.50, "F": 11.00}
        eq_initial = bt._calculate_current_equity(spots)
        self.assertEqual(eq_initial, 1000.0, "Initial equity must be $1,000.00")

        # Open a Cash-Secured Put on SOFI (strike 9.0, premium 0.50, collateral 900.0)
        # Cash receives credit: cash = 1000.0 + 50.0 = 1050.0
        # Collateral locked: locked_cash = 900.0
        # Option mark: 0.50 (liability = 50.0)
        bt.cash = 1050.0
        bt.risk_guard.cash_balance = 1050.0
        bt.risk_guard.locked_cash = 900.0

        pos = SimulatedPosition(
            position_id="probe_csp",
            symbol="SOFI",
            strategy="wheel_csp",
            side="sell",
            option_type="put",
            strike=9.0,
            dte=30,
            entry_date="2026-01-05",
            entry_price=0.50,
            current_mark=0.50,
            contracts=1,
            collateral_locked=900.0
        )
        bt.open_positions = [pos]

        # Calculate marked-to-market equity via backtester
        eq_marked = bt._calculate_current_equity(spots)

        # Mathematical definition of Net Liquidation Value (NLV):
        # NLV = Total Cash ($1,050.0) - Option Liability ($50.0) = $1,000.0.
        # But backtester computes: cash ($1,050.0) + locked_cash ($900.0) - liability ($50.0) = $1,900.0!
        print(f"\n[EMPIRICAL PROBE] True NLV: $1000.00 | Backtester Calculated Equity: ${eq_marked:.2f}")

        self.assertAlmostEqual(
            eq_marked, 1000.0, places=2,
            msg=f"Calculated equity ${eq_marked:.2f} must strictly equal true NLV ($1,000.00)"
        )


if __name__ == "__main__":
    unittest.main()
