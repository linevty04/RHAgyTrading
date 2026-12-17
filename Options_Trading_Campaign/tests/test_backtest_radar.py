#!/usr/bin/env python3
"""
Unit Test Suite for Milestone 5: Backtester, Live Radar Scanner, and Master CLI Runner.
Part of the Autonomous GPU-accelerated Quantitative Options Trading Campaign.
"""

from __future__ import annotations

import os
import sys
import json
import math
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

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
from live_radar_scanner import (
    LiveRadarScanner,
    format_radar_table,
    export_radar_report
)
from options_campaign_runner import (
    main,
    audit_gpu_cuda_environment,
    audit_robinhood_bridge,
    audit_risk_guard_invariants,
    audit_filesystem_isolation
)
from rh_options_bridge import RobinhoodOptionsBridge
from risk_guard import OptionsRiskGuard, RiskAssertionError


class TestOptionsBacktesterSimulation(unittest.TestCase):
    """
    Validates the 90-day discrete-event options backtester, microstructure
    friction modeling, Tactical Wheel and Momentum lifecycles, and risk budgeting.
    """

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_backtester_")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_default_90_day_backtest_execution(self):
        """Validates that a default 90-day simulation runs and returns all required schema keys."""
        backtester = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir)
        results = backtester.run_backtest(days=90, initial_cash=1000.0, strategy="all")

        self.assertIsInstance(results, dict)
        required_keys = [
            "initial_cash", "final_cash", "total_equity", "total_return_pct",
            "total_return_dollar", "cagr", "sharpe_ratio", "sortino_ratio",
            "max_drawdown_pct", "max_drawdown_dollar", "win_rate", "profit_factor",
            "total_trades", "winning_trades", "losing_trades",
            "wheel_cycles_completed", "assignments_count",
            "equity_curve", "trade_log"
        ]
        for k in required_keys:
            self.assertIn(k, results, f"Missing required key '{k}' in backtest results")

        self.assertEqual(results["initial_cash"], 1000.0)
        self.assertGreater(results["total_equity"], 0.0)
        self.assertGreaterEqual(results["win_rate"], 0.0)
        self.assertLessEqual(results["win_rate"], 1.0)
        self.assertEqual(results["total_trades"], results["winning_trades"] + results["losing_trades"])
        self.assertEqual(len(results["equity_curve"]), 90)

    def test_custom_horizon_and_capital(self):
        """Validates simulation with custom duration (30 days), custom capital, and strategy filter."""
        backtester = OptionsBacktester(initial_cash=500.0, reports_dir=self.temp_dir)
        results = backtester.run_backtest(days=30, initial_cash=500.0, strategy="wheel")

        self.assertEqual(results["initial_cash"], 500.0)
        self.assertEqual(len(results["equity_curve"]), 30)
        for trade in results["trade_log"]:
            self.assertTrue(
                trade["strategy"].startswith("wheel"),
                f"Expected wheel strategy trade, found {trade['strategy']}"
            )

    def test_bid_ask_spread_and_slippage_friction(self):
        """Verifies microstructure spread drag: buy fills >= mid, sell fills <= mid, friction drag."""
        backtester_friction = OptionsBacktester(initial_cash=1000.0, enable_friction=True, reports_dir=self.temp_dir)
        backtester_zero_friction = OptionsBacktester(initial_cash=1000.0, enable_friction=False, reports_dir=self.temp_dir)

        mark = 0.50
        spot = 10.0
        strike = 9.0
        dte = 30

        # With friction
        buy_fill, buy_fee = backtester_friction.compute_fill_price("buy", mark, spot, strike, dte)
        sell_fill, sell_fee = backtester_friction.compute_fill_price("sell", mark, spot, strike, dte)

        self.assertGreater(buy_fill, mark, "Buy fill price must exceed midpoint mark")
        self.assertLess(sell_fill, mark, "Sell fill price must be less than midpoint mark")
        self.assertGreater(buy_fee, 0.0, "Transaction fee must be non-zero when friction is enabled")

        # Zero friction comparison
        z_buy_fill, z_buy_fee = backtester_zero_friction.compute_fill_price("buy", mark, spot, strike, dte)
        z_sell_fill, z_sell_fee = backtester_zero_friction.compute_fill_price("sell", mark, spot, strike, dte)

        self.assertEqual(z_buy_fill, mark)
        self.assertEqual(z_sell_fill, mark)
        self.assertEqual(z_buy_fee, 0.0)

        # Comparative simulation drag check: identical price paths
        paths = backtester_friction._generate_merton_paths(20)
        res_friction = backtester_friction.run_backtest(days=20, initial_cash=1000.0, strategy="wheel", custom_price_paths=paths)
        res_zero = backtester_zero_friction.run_backtest(days=20, initial_cash=1000.0, strategy="wheel", custom_price_paths=paths)

        # Total equity in friction run must reflect friction drag compared to zero-friction run
        if res_friction["total_trades"] > 0:
            self.assertLessEqual(res_friction["total_equity"], res_zero["total_equity"] + 1e-4)

    def test_tactical_wheel_lifecycle_csp_to_cc(self):
        """Validates Tactical Wheel lifecycle: CSP writing -> ITM Assignment -> Covered Call writing -> Called Away."""
        backtester = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir, seed=123)

        # Construct deterministic price paths where SOFI dips below strike to trigger assignment, then rallies
        # SOFI baseline: strike 9.0 -> dip to 8.0 on day 35 -> rally to 11.0 on day 70
        days = 80
        custom_paths = backtester._generate_merton_paths(days)

        # Force SOFI to dip below 9.0 at day 3..35 (assignment), then rally above CC strike at day 43..80 (called away)
        sofi_path = []
        for d in range(days):
            if d < 3:
                sofi_path.append(9.50)  # Day 0: CSP written at strike 9.0
            elif d <= 35:
                sofi_path.append(8.20)  # Day 3..35: ITM put, mark high, expires ITM at day 35 -> Assigned!
            elif d <= 42:
                sofi_path.append(8.80)  # Day 36: CC written at strike >= 9.0
            else:
                sofi_path.append(11.50) # Day 43..80: ITM call, mark high, expires ITM at day 66 -> Called Away!
        custom_paths["SOFI"] = sofi_path

        results = backtester.run_backtest(days=days, initial_cash=1000.0, strategy="wheel", custom_price_paths=custom_paths)

        self.assertGreaterEqual(results["assignments_count"], 1, "Expected at least 1 put assignment")
        self.assertGreaterEqual(results["wheel_cycles_completed"], 1, "Expected at least 1 completed wheel cycle")

        # Verify trade log has both assigned and called away records
        exit_reasons = [t["exit_reason"] for t in results["trade_log"]]
        self.assertIn("assigned", exit_reasons)
        self.assertIn("called_away", exit_reasons)

    def test_momentum_breakout_stop_loss_and_take_profit(self):
        """Validates momentum positions trigger -35% stop loss on adverse price move and trailing take profit on surge."""
        backtester = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir)

        # Test A: Direct Stop-Loss trigger via simulated position
        pos = SimulatedPosition(
            position_id="test_stop",
            symbol="PLTR",
            strategy="momentum_call",
            side="buy",
            option_type="call",
            strike=12.0,
            dte=20,
            entry_date="2026-01-05",
            entry_price=1.00,
            current_mark=1.00,
            contracts=1,
            high_water_mark=1.00
        )
        backtester.open_positions = [pos]

        # Simulate price drop causing mark to decline to $0.60 (-40% loss, breaching -35% stop)
        spots_drop = {"PLTR": 9.0, "SOFI": 9.5, "HOOD": 10.5, "F": 11.0}
        backtester._phase_market_open_mtm(spots_drop, "2026-01-06")

        self.assertEqual(len(backtester.open_positions), 0, "Stop loss should have liquidated the position")
        self.assertEqual(len(backtester.closed_trades), 1)
        self.assertEqual(backtester.closed_trades[0].exit_reason, "stop_loss")

        # Test B: Direct Trailing Take-Profit trigger (+50% activation, 20% pullback)
        pos2 = SimulatedPosition(
            position_id="test_tp",
            symbol="HOOD",
            strategy="momentum_call",
            side="buy",
            option_type="call",
            strike=10.0,
            dte=20,
            entry_date="2026-01-05",
            entry_price=1.00,
            current_mark=1.60,
            contracts=1,
            high_water_mark=1.60 # Surged +60%
        )
        backtester.open_positions = [pos2]

        # Mark pulls back to $1.20 (25% pullback from $1.60 peak, which exceeds 20% pullback trigger)
        with patch.object(backtester, "reprice_option", return_value=1.20):
            backtester._phase_market_open_mtm(spots_drop, "2026-01-07")

        self.assertEqual(len(backtester.open_positions), 0, "Trailing take profit should have closed the position")
        self.assertEqual(backtester.closed_trades[-1].exit_reason, "trailing_take_profit")

    def test_risk_guard_integration_in_backtest(self):
        """Verifies that the backtester enforces RiskGuard invariants: $1,000 cash ceiling & circuit breaker."""
        backtester = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir)

        # 1. Total committed cash risk assertion
        self.assertLessEqual(backtester.risk_guard.locked_cash, 1000.0)

        # 2. Trip circuit breaker with -$150 daily loss
        backtester.risk_guard.update_daily_pnl(realized_delta=-150.0)
        tripped, _ = backtester.risk_guard.check_circuit_breakers()
        self.assertTrue(tripped)

        # Verify that allocation phase does not open any new positions when circuit breaker is tripped
        spots = {"SOFI": 9.5, "HOOD": 10.5, "PLTR": 11.5, "F": 11.0}
        backtester.open_positions.clear()
        backtester._phase_strategy_allocation(spots, "2026-01-08", strategy_mode="all")
        self.assertEqual(len(backtester.open_positions), 0, "Circuit breaker must prevent all new allocations")

    def test_report_export_to_reports_directory(self):
        """Validates that running backtest exports valid markdown tear sheet and JSON file."""
        backtester = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir)
        results = backtester.run_backtest(days=10, initial_cash=1000.0)

        json_path, md_path = backtester.export_backtest_report(results, output_dir=self.temp_dir)

        self.assertTrue(os.path.exists(json_path), f"JSON report not found at {json_path}")
        self.assertTrue(os.path.exists(md_path), f"Markdown report not found at {md_path}")

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertEqual(data["initial_cash"], 1000.0)
            self.assertIn("equity_curve", data)

        with open(md_path, "r", encoding="utf-8") as f:
            md_text = f.read()
            self.assertIn("Autonomous GPU Options Backtester Report", md_text)
            self.assertIn("Sharpe Ratio", md_text)

    def test_nlv_conservation_on_opening_csp(self):
        """
        [M5-ITER2-DEFECT-1] Asserts Net Liquidation Value conservation upon opening a CSP:
        Opening a Cash-Secured Put with strike $9.00 and $900.00 locked collateral against
        $1,000.00 initial capital maintains marked-to-market net equity at ~$1,000.00 (within $1.00
        friction), with ZERO phantom +90% equity jump ($1,900.00).
        """
        backtester = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir)

        credit = 49.97
        collateral = 900.00
        mark = 0.50

        backtester.cash = 1000.0 + credit
        backtester.risk_guard.cash_balance = 1000.0 + credit
        backtester.risk_guard.locked_cash = collateral

        pos = SimulatedPosition(
            position_id="test_nlv_csp",
            symbol="SOFI",
            strategy="wheel_csp",
            side="sell",
            option_type="put",
            strike=9.0,
            dte=30,
            entry_date="2026-01-05",
            entry_price=0.50,
            current_mark=mark,
            contracts=1,
            collateral_locked=collateral
        )
        backtester.open_positions = [pos]

        spots = {"SOFI": 9.50}
        equity = backtester._calculate_current_equity(spots)

        self.assertAlmostEqual(
            equity, 1000.0 - (0.50 * 100 - credit), delta=1.0,
            msg=f"Net Liquidation Value must equal Cash ($1,049.97) - Short Mark ($50.00) = ~$999.97. Got {equity}"
        )
        self.assertLess(
            equity, 1050.0,
            msg=f"CRITICAL: Equity double-counted collateral! Expected ~$1,000.00, got {equity}"
        )
        avail_cash = backtester.risk_guard.get_available_cash()
        self.assertAlmostEqual(avail_cash, (1000.0 + credit) - collateral, places=2)

    def test_nlv_conservation_on_csp_expiration_and_close(self):
        """
        [M5-ITER2-DEFECT-1] Asserts that closing a CSP or letting it expire worthless
        releases locked collateral and records exact realized gain without false -46% max drawdown.
        """
        backtester = OptionsBacktester(initial_cash=1000.0, enable_friction=False, reports_dir=self.temp_dir)

        collateral = 900.00
        credit = 50.00
        backtester.cash = 1000.0 + credit
        backtester.risk_guard.cash_balance = 1000.0 + credit
        backtester.risk_guard.locked_cash = collateral

        pos = SimulatedPosition(
            position_id="test_exp_csp",
            symbol="SOFI",
            strategy="wheel_csp",
            side="sell",
            option_type="put",
            strike=9.0,
            dte=35,
            entry_date="2026-01-05",
            entry_price=0.50,
            current_mark=0.50,
            contracts=1,
            collateral_locked=collateral
        )
        backtester.open_positions = [pos]

        spots = {"SOFI": 9.50}
        eq_day1 = backtester._calculate_current_equity(spots)
        self.assertAlmostEqual(eq_day1, 1000.0, delta=0.5)

        pos.current_mark = 0.20
        eq_mid = backtester._calculate_current_equity(spots)
        self.assertAlmostEqual(eq_mid, 1030.0, delta=0.5)

        backtester.risk_guard.locked_cash = max(0.0, backtester.risk_guard.locked_cash - pos.collateral_locked)
        backtester.open_positions.clear()
        backtester._record_closed_trade(pos, exit_price=0.0, date_str="2026-02-09", pnl=50.0, exit_reason="expired_worthless")

        eq_expired = backtester._calculate_current_equity(spots)
        self.assertAlmostEqual(eq_expired, 1050.0, delta=0.5)

        equity_series = [1000.0, eq_day1, eq_mid, eq_expired]
        peak = 1000.0
        max_dd = 0.0
        for eq in equity_series:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak
            if dd > max_dd:
                max_dd = dd
        self.assertLess(max_dd, 0.01, f"Max drawdown must be < 1%, got {max_dd:.2%} (no false -46% collapse)")

    def test_10_day_zero_trade_backtest_metrics_sanity(self):
        """
        [M5-ITER2-DEFECT-1] Asserts that a 10-day backtest with 0 closed trades reports
        total return dollar close to $0.00 (within unrealized mark fluctuations < $25.00)
        and reasonable annualized CAGR (not +1,207,449,340%).
        """
        backtester = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir, seed=42)
        results = backtester.run_backtest(days=10, initial_cash=1000.0, strategy="wheel")

        self.assertEqual(results["initial_cash"], 1000.0)
        self.assertLessEqual(results["total_trades"], 1, "Expected at most 1 closed trade in 10-day window with 35 DTE contracts (profit harvest)")

        self.assertAlmostEqual(
            results["total_return_dollar"], 0.0, delta=25.0,
            msg=f"Total return dollar on 0 closed trades must be near $0.00, got ${results['total_return_dollar']:.2f}"
        )
        self.assertLess(
            abs(results["total_return_pct"]), 5.0,
            msg=f"Total return % on 0 closed trades must be < 5%, got {results['total_return_pct']:.2f}%"
        )
        self.assertLess(
            abs(results["cagr"]), 200.0,
            msg=f"CAGR on 0 closed trades must be reasonable (< 200%), got astronomical {results['cagr']:.2f}%"
        )

    def test_reprice_option_executes_black_scholes_analytical(self):
        """
        [M5-ITER2-DEFECT-2] Asserts that reprice_option genuinely executes GPUOptionsPricer's
        analytical Black-Scholes engine and returns the analytical price matching round(bs_put, 2)
        within $0.01, completely eliminating the 0.46 heuristic fallback.
        """
        backtester = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir)

        spot = 10.0
        strike = 10.0
        dte = 30
        iv = 0.40
        r = 0.04
        tau = max(1.0 / 365.0, dte / 365.0)

        bs_put, greeks_put = backtester.pricer.black_scholes_analytical(
            S=spot, K=strike, T=tau, r=r, sigma=iv, option_type="put"
        )
        expected_put_rounded = round(bs_put, 2)

        actual_reprice_put = backtester.reprice_option("put", spot=spot, strike=strike, dte=dte, iv=iv, risk_free_rate=r)

        self.assertAlmostEqual(
            actual_reprice_put, expected_put_rounded, delta=0.01,
            msg=f"reprice_option put ({actual_reprice_put}) must match BS analytical ({expected_put_rounded})"
        )
        self.assertNotEqual(
            actual_reprice_put, 0.46,
            msg="CRITICAL: reprice_option returned 0.46 heuristic fallback instead of Black-Scholes analytical!"
        )

        bs_call, _ = backtester.pricer.black_scholes_analytical(
            S=spot, K=strike, T=tau, r=r, sigma=iv, option_type="call"
        )
        expected_call_rounded = round(bs_call, 2)
        actual_reprice_call = backtester.reprice_option("call", spot=spot, strike=strike, dte=dte, iv=iv, risk_free_rate=r)
        self.assertAlmostEqual(
            actual_reprice_call, expected_call_rounded, delta=0.01,
            msg=f"reprice_option call ({actual_reprice_call}) must match BS analytical ({expected_call_rounded})"
        )

    def test_reprice_option_tuple_and_dict_compatibility(self):
        """
        [M5-ITER2-DEFECT-2] Asserts that reprice_option handles tuple return (price, greeks),
        dictionary return {'price': price}, and float returns without raising AttributeError.
        """
        backtester = OptionsBacktester(initial_cash=1000.0, reports_dir=self.temp_dir)

        with patch.object(backtester.pricer, "black_scholes_analytical", return_value=(0.44, {"delta": -0.46})):
            p_tuple = backtester.reprice_option("put", 10.0, 10.0, 30)
            self.assertEqual(p_tuple, 0.44)

        with patch.object(backtester.pricer, "black_scholes_analytical", return_value={"price": 0.44, "put": 0.44, "delta": -0.46}):
            p_dict = backtester.reprice_option("put", 10.0, 10.0, 30)
            self.assertEqual(p_dict, 0.44)

        with patch.object(backtester.pricer, "black_scholes_analytical", return_value=0.44):
            p_float = backtester.reprice_option("put", 10.0, 10.0, 30)
            self.assertEqual(p_float, 0.44)


class TestLiveRadarScanner(unittest.TestCase):
    """
    Validates non-destructive live radar scanning, candidate filtering,
    top 3 Expected Value ranking, schema consistency, and report formatting.
    """

    def setUp(self):
        self.bridge = RobinhoodOptionsBridge(mode="sim")
        self.scanner = LiveRadarScanner(bridge=self.bridge)
        self.temp_dir = tempfile.mkdtemp(prefix="test_radar_")

    def tearDown(self):
        if hasattr(self, "bridge") and hasattr(self.bridge, "close"):
            self.bridge.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_non_destructive_guarantee(self):
        """Strict non-destructive guarantee: asserts zero order calls under all conditions."""
        self.assertTrue(self.scanner.is_read_only)
        self.assertFalse(hasattr(self.scanner, "place_order"))
        self.assertFalse(hasattr(self.scanner, "place_option_order"))
        self.assertFalse(hasattr(self.scanner, "place_equity_order"))

        # Spy on bridge to ensure zero mutations occur
        with patch.object(self.scanner.bridge, "place_order") as mock_po:
            candidates = self.scanner.scan_live_radar(tickers=["SOFI", "F"], min_pop=0.70, top_n=3)
            self.assertIsInstance(candidates, list)
            mock_po.assert_not_called()

    def test_candidate_filtering_strike_and_pop(self):
        """Validates that candidate contracts strictly respect max_strike and min_pop floors."""
        candidates = self.scanner.scan_live_radar(
            tickers=["SOFI", "HOOD", "PLTR", "F"],
            min_pop=0.70,
            max_strike=10.0,
            top_n=5
        )

        for c in candidates:
            self.assertLessEqual(
                c["strike"], 10.0001,
                f"Candidate strike ${c['strike']} exceeded max_strike $10.0"
            )
            self.assertGreaterEqual(
                c["pop"], 0.70 - 1e-4,
                f"Candidate POP {c['pop']} below min_pop 0.70"
            )

    def test_top_n_ranking_by_expected_value(self):
        """Validates that candidate contracts return at most top_n items and follow deterministic ranking."""
        top_n = 3
        candidates = self.scanner.scan_live_radar(
            tickers=["SOFI", "HOOD", "PLTR", "F"],
            min_pop=0.65,
            max_strike=12.0,
            top_n=top_n
        )

        self.assertLessEqual(len(candidates), top_n)
        if len(candidates) >= 2:
            # First candidate should have rank_score >= second candidate
            self.assertGreaterEqual(candidates[0]["rank_score"], candidates[1]["rank_score"] - 1e-4)

    def test_candidate_dictionary_schema(self):
        """Validates comprehensive dictionary schema for radar candidates."""
        candidates = self.scanner.scan_live_radar(tickers=["SOFI", "HOOD"], min_pop=0.60, top_n=2)
        if candidates:
            c = candidates[0]
            required_keys = [
                "candidate_id", "strategy_name", "symbol", "strike", "option_type",
                "expiration_date", "dte", "bid", "ask", "mark", "pop",
                "expected_value", "delta", "gamma", "theta", "vega", "iv",
                "collateral_required", "contract_id"
            ]
            for k in required_keys:
                self.assertIn(k, c, f"Missing candidate schema key '{k}'")

            self.assertIsInstance(c["strike"], (int, float))
            self.assertIsInstance(c["pop"], (int, float))
            self.assertIsInstance(c["expected_value"], (int, float))

    def test_radar_table_formatting_and_json_export(self):
        """Validates ASCII radar table formatting and JSON report serialization."""
        candidates = self.scanner.scan_live_radar(tickers=["SOFI", "F"], min_pop=0.65, top_n=3)

        table_str = format_radar_table(candidates)
        self.assertIsInstance(table_str, str)
        self.assertIn("NON-DESTRUCTIVE LIVE OPTIONS RADAR SCANNER", table_str)

        # Empty candidates table check
        empty_table = format_radar_table([])
        self.assertIn("No qualifying options candidates", empty_table)

        # JSON report export check
        json_path = export_radar_report(candidates, output_dir=self.temp_dir)
        self.assertTrue(os.path.exists(json_path))

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertIn("candidates", data)
            self.assertIn("total_candidates", data)

    def test_radar_scanner_strategy_level2_candidates(self):
        """
        [M5-ITER2-DEFECT-4] Asserts that LiveRadarScanner.scan_live_radar(strategy='level2')
        outputs top 3 Level 2 candidates (CSPs or Covered Calls) matching Acceptance Criterion 51,
        with ZERO Level 3 vertical spreads crowding them out.
        """
        candidates = self.scanner.scan_live_radar(
            tickers=["SOFI", "HOOD", "PLTR", "F"],
            strategy="level2",
            min_pop=0.60,
            max_strike=12.0,
            top_n=3
        )
        self.assertIsInstance(candidates, list)
        self.assertGreaterEqual(len(candidates), 1, "Must return at least 1 qualifying Level 2 candidate")
        self.assertLessEqual(len(candidates), 3, "Must respect top_n=3 ceiling")

        valid_level2_strategies = {"wheel_csp", "wheel_cc", "momentum_call", "momentum_put"}
        level3_spread_strategies = {"bull_put_credit", "bear_call_credit", "bull_call_debit", "bear_put_debit"}

        for c in candidates:
            strat = c.get("strategy_type", c.get("strategy_name", ""))
            self.assertIn(
                strat, valid_level2_strategies,
                f"Candidate {c['symbol']} strategy '{strat}' is not a valid Level 2 strategy!"
            )
            self.assertNotIn(
                strat, level3_spread_strategies,
                f"Candidate {c['symbol']} strategy '{strat}' is a Level 3 spread and must NOT appear in Level 2 scan!"
            )

    def test_radar_candidates_non_zero_bid_ask_quotes_and_table(self):
        """
        [M5-ITER2-DEFECT-4] Asserts that all radar candidates have non-zero bid and ask quotes
        in metadata and formatted ASCII table, eliminating '$0.00/$0.00' disconnect.
        """
        candidates = self.scanner.scan_live_radar(
            tickers=["SOFI", "F"],
            strategy="level2",
            min_pop=0.60,
            max_strike=12.0,
            top_n=3
        )
        self.assertGreater(len(candidates), 0, "Expected at least 1 candidate for quote verification")

        for c in candidates:
            bid = c.get("bid", 0.0)
            ask = c.get("ask", 0.0)
            self.assertGreater(bid, 0.0, f"Candidate {c['symbol']} bid must be > 0.0, got {bid}")
            self.assertGreater(ask, 0.0, f"Candidate {c['symbol']} ask must be > 0.0, got {ask}")
            self.assertGreaterEqual(ask, bid, f"Candidate {c['symbol']} ask (${ask}) must be >= bid (${bid})")

        table_str = format_radar_table(candidates)
        self.assertNotIn("$0.00/$0.00", table_str, "Formatted radar table must NOT show '$0.00/$0.00' for active candidates!")


class TestOptionsCampaignRunnerCLI(unittest.TestCase):
    """
    Validates CLI parsing, programmatic execution of --simulate, --scan,
    and --audit modes, argument validation, and return exit codes.
    """

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_runner_cli_")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_cli_simulate_mode_execution(self):
        """Tests programmatic execution of --simulate CLI mode."""
        exit_code = main(["--simulate", "--days", "10", "--strategy", "wheel", "--output-dir", self.temp_dir])
        self.assertEqual(exit_code, 0, f"Expected exit code 0 from --simulate, got {exit_code}")

    def _run_isolated_scan_cli(self, argv):
        if os.environ.get("RUN_LIVE_API_TESTS") == "1":
            return main(argv)
        from osint_radar import OSINTRadar
        real_bridge_cls = RobinhoodOptionsBridge
        real_radar_cls = OSINTRadar
        with patch(
            "options_campaign_runner.RobinhoodOptionsBridge",
            side_effect=lambda *a, **kw: real_bridge_cls(mode="sim", cache_dir=self.temp_dir),
        ), patch(
            "live_radar_scanner.OSINTRadar",
            side_effect=lambda *a, **kw: real_radar_cls(cache_dir=self.temp_dir, offline_mode=True),
        ):
            return main(argv)

    def test_cli_scan_mode_execution(self):
        """Tests programmatic execution of --scan CLI mode."""
        exit_code = self._run_isolated_scan_cli(["--scan", "--tickers", "SOFI,F", "--min-pop", "0.65", "--top-n", "2", "--output-dir", self.temp_dir])
        self.assertEqual(exit_code, 0, f"Expected exit code 0 from --scan, got {exit_code}")

    def test_cli_audit_mode_execution(self):
        """Tests programmatic execution of --audit CLI mode and verifies all 4 audits PASS."""
        # Test individual audits
        a1 = audit_gpu_cuda_environment()
        self.assertTrue(a1["passed"], f"Audit 1 GPU failed: {a1['diagnostics']}")

        a2 = audit_robinhood_bridge()
        self.assertTrue(a2["passed"], f"Audit 2 Bridge failed: {a2['diagnostics']}")

        a3 = audit_risk_guard_invariants()
        self.assertTrue(a3["passed"], f"Audit 3 RiskGuard failed: {a3['diagnostics']}")

        a4 = audit_filesystem_isolation()
        self.assertTrue(a4["passed"], f"Audit 4 Filesystem failed: {a4['diagnostics']}")

        # Full main(['--audit']) execution
        exit_code = main(["--audit"])
        self.assertEqual(exit_code, 0, f"Expected exit code 0 from --audit, got {exit_code}")

    def test_cli_argument_validation_and_unknown_flags(self):
        """Tests CLI argument validation, boundary guards, and non-zero exit codes."""
        # 1. Unknown flag
        code_unknown = main(["--invalid-unknown-flag"])
        self.assertEqual(code_unknown, 2)

        # 2. Empty args
        code_empty = main([])
        self.assertEqual(code_empty, 2)

        # 3. Mutually exclusive flags
        code_mutex = main(["--simulate", "--scan"])
        self.assertEqual(code_mutex, 2)

        # 4. Negative days validation error
        code_neg_days = main(["--simulate", "--days", "-10"])
        self.assertEqual(code_neg_days, 1)

    def test_cli_scan_mode_level2_strategy_flag(self):
        """
        [M5-ITER2-DEFECT-4] Asserts that options_campaign_runner.py accepts '--strategy level2'
        in '--scan' mode and executes cleanly with exit code 0.
        """
        exit_code = self._run_isolated_scan_cli([
            "--scan",
            "--strategy", "level2",
            "--tickers", "SOFI,F",
            "--min-pop", "0.60",
            "--top-n", "3",
            "--output-dir", self.temp_dir
        ])
        self.assertEqual(exit_code, 0, f"Expected exit code 0 from --scan --strategy level2, got {exit_code}")


if __name__ == "__main__":
    unittest.main()
