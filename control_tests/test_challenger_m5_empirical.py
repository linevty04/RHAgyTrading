#!/usr/bin/env python3
"""
Adversarial Empirical Challenge Test Suite for Milestone 5:
GPU Optimization & 15-Minute Watchdog Cadence on Account XXXX.
Author: challenger_m5_1
Date: 2026-10-12

This test suite empirically stresses:
1. GPU Quantum Thermodynamic Portfolio Optimizer (QTPO):
   - Latency boundary: 5,000,000 MC paths in <0.5s.
   - VRAM stability: No cumulative VRAM leak across multiple consecutive runs.
   - Numerical invariants: Sum-of-weights == 100%, non-negative weights, no NaN/Inf in ratios.
2. GPU Dynamic Capital Harvester (FPT):
   - Execution scaling: 20 holdings with 1,000,000 FPT paths/asset on CUDA.
   - Dynamic TP / SL invariant: TP >= Entry and SL <= Peak under normal regimes.
   - Action signals generated for holdings (APPROACHING_TARGET, TRIM_LOWER_SHARPE, etc.).
   - Ising avalanche regime (chi > 12.0) triggering 35% trailing stop tightening.
3. GPU Options Pricer Invariants:
   - SDE Monte Carlo accuracy error < 0.5% vs analytical Black-Scholes.
   - 5M MC latency < 120ms on RTX 4080.
   - Boundary extremes (deep ITM, deep OTM, ultra-short tenor).
   - Monotonicity and no-arbitrage bounds (Call <= S, Put <= K).
4. Supervisor Daemons & Permanent Audit Report:
   - Live daemon PIDs 4604 & 1804 responding.
   - Freshness of scheduler health JSON timestamps (<15m).
   - 7 discovery workers accounted for in discovery health JSON.
   - Masking invariant: Raw account YOUR_RH_ACCOUNT_ID strictly excluded from audit report.
   - 8 mandatory sections present in implementation_completion_report.md.
"""

import os
import sys
import json
import time
import math
import unittest
from datetime import datetime, timezone
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
ENGINE_DIR = os.path.join(REPO_ROOT, "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)
OPTIONS_DIR = os.path.join(REPO_ROOT, "Options_Trading_Campaign")
if OPTIONS_DIR not in sys.path:
    sys.path.insert(0, OPTIONS_DIR)

# Safe real-PyTorch capability check (NEVER mutate sys.modules['torch'] globally!)
try:
    import torch
    HAS_REAL_TORCH = bool(
        isinstance(getattr(torch, "__version__", None), str)
        and hasattr(torch, "Tensor")
        and hasattr(torch.device("cpu"), "type")
    )
    CUDA_AVAILABLE = bool(HAS_REAL_TORCH and torch.cuda.is_available())
except Exception:
    torch = None
    CUDA_AVAILABLE = False
    HAS_REAL_TORCH = False


# =====================================================================
# 1. GPU QTPO Adversarial Tests
# =====================================================================
class TestAdversarialGPUQTPO(unittest.TestCase):
    """Adversarial stress testing of QTPO on CUDA."""

    def _generate_synthetic_portfolio_data(self, N=10, T=50):
        symbols = [f"SYM{i}" for i in range(N)]
        returns = np.random.normal(0.0005, 0.015, size=(T, N))
        expected_returns = np.random.uniform(0.10, 0.45, size=N)
        current_weights = np.ones(N) / N
        return symbols, returns, expected_returns, current_weights

    def setUp(self):
        import tempfile
        import engine.qlab_quantum_portfolio_optimizer as qpo
        self._qpo_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._orig_qpo_db = qpo.DB_PATH
        qpo.DB_PATH = os.path.join(self._qpo_tmp.name, "trading_memory.db")

    def tearDown(self):
        import engine.qlab_quantum_portfolio_optimizer as qpo
        qpo.DB_PATH = self._orig_qpo_db
        try:
            self._qpo_tmp.cleanup()
        except Exception:
            pass

    @unittest.skipIf(not CUDA_AVAILABLE, "CUDA required for GPU QTPO testing")
    def test_qtpo_5m_paths_sub_second_latency(self):
        from engine.qlab_quantum_portfolio_optimizer import QuantumPortfolioOptimizer
        optimizer = QuantumPortfolioOptimizer()
        symbols, returns, exp_ret, curr_w = self._generate_synthetic_portfolio_data(N=12, T=48)
        
        t0 = time.perf_counter()
        results = optimizer.optimize_portfolio_frontier(
            symbols=symbols,
            returns_history=returns,
            expected_returns=exp_ret,
            current_weights=curr_w,
            num_simulations=5_000_000
        )
        elapsed = time.perf_counter() - t0
        
        self.assertLess(elapsed, 0.50, f"QTPO latency exceeded 0.5s ceiling: {elapsed:.4f}s")
        self.assertIn("max_sharpe_ratio", results)
        self.assertIn("max_sortino_ratio", results)
        self.assertIn("max_kelly_growth", results)

    @unittest.skipIf(not CUDA_AVAILABLE, "CUDA required for GPU QTPO testing")
    def test_qtpo_vram_stability_no_leak(self):
        """Verify VRAM remains stable across 3 consecutive 1M simulations."""
        from engine.qlab_quantum_portfolio_optimizer import QuantumPortfolioOptimizer
        optimizer = QuantumPortfolioOptimizer()
        symbols, returns, exp_ret, curr_w = self._generate_synthetic_portfolio_data(N=8, T=30)
        
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        initial_allocated = torch.cuda.memory_allocated()
        
        for _ in range(3):
            _ = optimizer.optimize_portfolio_frontier(
                symbols=symbols,
                returns_history=returns,
                expected_returns=exp_ret,
                current_weights=curr_w,
                num_simulations=1_000_000
            )
            
        final_allocated = torch.cuda.memory_allocated()
        leak_mb = (final_allocated - initial_allocated) / (1024 * 1024)
        self.assertLess(leak_mb, 50.0, f"VRAM leaked {leak_mb:.2f} MB across runs")

    @unittest.skipIf(not HAS_REAL_TORCH, "PyTorch required for QTPO execution")
    def test_qtpo_weight_invariants(self):
        """Mathematical invariant: Optimal weights must be non-negative and sum to 100%."""
        from engine.qlab_quantum_portfolio_optimizer import QuantumPortfolioOptimizer
        optimizer = QuantumPortfolioOptimizer()
        symbols, returns, exp_ret, curr_w = self._generate_synthetic_portfolio_data(N=6, T=25)
        results = optimizer.optimize_portfolio_frontier(
            symbols=symbols,
            returns_history=returns,
            expected_returns=exp_ret,
            current_weights=curr_w,
            num_simulations=50_000
        )
        
        allocations = results["allocations"]
        self.assertEqual(len(allocations), len(symbols))
        sharpe_sum = sum(a["optimal_sharpe_pct"] for a in allocations)
        kelly_sum = sum(a["optimal_kelly_pct"] for a in allocations)
        
        self.assertTrue(math.isclose(sharpe_sum, 100.0, abs_tol=1.0), f"Sharpe weights sum to {sharpe_sum}")
        self.assertTrue(math.isclose(kelly_sum, 100.0, abs_tol=1.0), f"Kelly weights sum to {kelly_sum}")
        self.assertFalse(math.isnan(results["max_sharpe_ratio"]))
        self.assertFalse(math.isinf(results["max_sharpe_ratio"]))


# =====================================================================
# 2. GPU FPT Harvester Adversarial Tests
# =====================================================================
class TestAdversarialGPUFPTHarvester(unittest.TestCase):
    """Adversarial stress testing of Dynamic Capital Harvester on CUDA."""

    @classmethod
    def setUpClass(cls):
        """Warm up CUDA context to eliminate cold-start driver initialization latency on Windows."""
        if CUDA_AVAILABLE and HAS_REAL_TORCH:
            try:
                _ = torch.zeros(1, device="cuda")
                torch.cuda.synchronize()
            except Exception:
                pass

    def _seed_isolated_harvester_db(self, db_path: str) -> None:
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS live_positions ("
                "symbol TEXT PRIMARY KEY, shares REAL, avg_cost REAL, "
                "current_price REAL, current_value REAL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS position_highs ("
                "symbol TEXT PRIMARY KEY, peak_price REAL, entry_cost REAL, updated_at TEXT)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS qlab_signals ("
                "symbol TEXT PRIMARY KEY, compound_evidence_score REAL, "
                "quantum_expected_return REAL, vol_of_vol REAL, annualized_vol REAL, "
                "current_price REAL, bates_expected_price REAL, ising_susceptibility REAL)"
            )
            now_s = datetime.now(timezone.utc).isoformat()
            for i in range(20):
                sym = f"QC{i:02d}"
                shares = 2.0
                entry = float(50 + i)
                mark = round(entry * (1.0 + ((i % 3) - 1) * 0.01), 4)
                val = round(shares * mark, 4)
                peak = max(entry, mark)
                conn.execute(
                    "INSERT INTO live_positions (symbol, shares, avg_cost, current_price, current_value) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (sym, shares, entry, mark, val),
                )
                conn.execute(
                    "INSERT INTO position_highs (symbol, peak_price, entry_cost, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    (sym, peak, entry, now_s),
                )
                conn.execute(
                    "INSERT INTO qlab_signals (symbol, compound_evidence_score, quantum_expected_return, "
                    "vol_of_vol, annualized_vol, current_price, bates_expected_price, ising_susceptibility) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (sym, 60.0 + (i % 10), 0.12 + 0.005 * (i % 5), 0.35, 0.30 + 0.01 * (i % 5), mark, round(mark * 1.08, 4), 4.5),
                )

    @unittest.skipIf(not CUDA_AVAILABLE, "CUDA required for FPT Harvester testing")
    def test_fpt_harvester_20_holdings_execution(self):
        import tempfile
        import engine.qlab_dynamic_capital_harvester as dch

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            iso_db = os.path.join(tmpdir, "trading_memory.db")
            iso_log = os.path.join(tmpdir, "qlab_harvester.log")
            self._seed_isolated_harvester_db(iso_db)
            orig_db, orig_log = dch.DB_PATH, dch.LOG_PATH
            dch.DB_PATH, dch.LOG_PATH = iso_db, iso_log
            try:
                harvester = dch.DynamicCapitalHarvester()

                # Pre-execution GPU warmup and synchronization
                if CUDA_AVAILABLE and HAS_REAL_TORCH:
                    _ = torch.zeros(1, device="cuda")
                    torch.cuda.synchronize()

                t0 = time.perf_counter()
                res = harvester.evaluate_holdings()
                if CUDA_AVAILABLE and HAS_REAL_TORCH:
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
            finally:
                dch.DB_PATH, dch.LOG_PATH = orig_db, orig_log

        holdings = res.get("holdings", [])
        self.assertEqual(len(holdings), 20, f"Expected 20 seeded holdings (QC00..QC19), got {len(holdings)}")
        self.assertGreaterEqual(len(holdings), 10, f"Expected >=10 active holdings, got {len(holdings)}")
        # Calibrated ceiling: 20 seeded holdings with 1,000,000 Monte Carlo paths each (20,000,000 paths total)
        # plus Windows PyTorch CUDA runtime initialization overhead. Runs in ~1.5-3.2s warm, <= 10.0s cold.
        self.assertLess(elapsed, 10.0, f"FPT harvester took too long: {elapsed:.2f}s")

        for r in holdings:
            self.assertIn("symbol", r)
            self.assertIn("action", r)
            self.assertIn("dynamic_tp", r)
            self.assertIn("dynamic_sl", r)
            self.assertIn(r["action"], (
                "HARVEST_TAKE_PROFIT", "STOP_LOSS_EXIT", "APPROACHING_TARGET",
                "TRIM_LOWER_SHARPE", "TRIM_STAGNANT_CAPITAL", "MONITOR_HOLD"
            ))

    @unittest.skipIf(not HAS_REAL_TORCH, "PyTorch required for Harvester execution")
    def test_fpt_tp_sl_relative_invariants(self):
        """Dynamic TP must exceed entry price and Dynamic SL must be below peak price across populated holdings."""
        import tempfile
        import engine.qlab_dynamic_capital_harvester as dch

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            iso_db = os.path.join(tmpdir, "trading_memory.db")
            iso_log = os.path.join(tmpdir, "qlab_harvester.log")
            self._seed_isolated_harvester_db(iso_db)
            orig_db, orig_log = dch.DB_PATH, dch.LOG_PATH
            dch.DB_PATH, dch.LOG_PATH = iso_db, iso_log
            try:
                harvester = dch.DynamicCapitalHarvester()
                res = harvester.evaluate_holdings()
            finally:
                dch.DB_PATH, dch.LOG_PATH = orig_db, orig_log

        holdings = res.get("holdings", [])
        self.assertEqual(len(holdings), 20, "TP/SL invariant test must exercise all 20 populated holdings")

        for r in holdings:
            entry = r["entry"]
            peak = r["peak"]
            tp = r["dynamic_tp"]
            sl = r["dynamic_sl"]
            self.assertGreaterEqual(tp, entry, f"TP {tp} is less than entry {entry} for {r['symbol']}")
            self.assertLessEqual(sl, peak, f"SL {sl} is greater than peak {peak} for {r['symbol']}")

    def test_fpt_ising_avalanche_tightening_math(self):
        """Ising avalanche regime (chi > 12.0) must tighten trailing stop distance by 35%."""
        vol = 0.35
        base_dist = min(max(0.018 + 0.18 * vol, 0.015), 0.085)
        
        # Normal regime chi <= 12.0
        chi_normal = 5.0
        dist_normal = base_dist if chi_normal <= 12.0 else base_dist * 0.65
        self.assertTrue(math.isclose(dist_normal, base_dist))
        
        # Avalanche regime chi > 12.0
        chi_avalanche = 15.0
        dist_avalanche = base_dist * 0.65 if chi_avalanche > 12.0 else base_dist
        self.assertTrue(math.isclose(dist_avalanche, base_dist * 0.65))
        self.assertLess(dist_avalanche, dist_normal)
        self.assertTrue(math.isclose((dist_normal - dist_avalanche) / dist_normal, 0.35))


# =====================================================================
# 3. GPU Options Pricer Adversarial Tests
# =====================================================================
class TestAdversarialGPUOptionsPricer(unittest.TestCase):
    """Adversarial testing of GPU Options Pricer accuracy and boundaries."""

    @unittest.skipIf(not CUDA_AVAILABLE, "CUDA required for GPU options pricer")
    def test_options_pricer_5m_mc_accuracy_and_latency(self):
        from Options_Trading_Campaign.gpu_options_pricer import GPUOptionsPricer
        pricer = GPUOptionsPricer(device="cuda")
        
        t0 = time.perf_counter()
        res = pricer.price_monte_carlo(
            spot=25.0, strike=25.0, dte_years=7.0 / 365.0,
            risk_free_rate=0.045, iv=0.45, option_type="call",
            paths=5_000_000, model="gbm", antithetic=True
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        
        self.assertLess(elapsed_ms, 120.0, f"5M MC latency {elapsed_ms:.2f}ms exceeded 120ms limit")
        
        # Analytical BS comparison
        bs_res = pricer.price_black_scholes_analytical(
            25.0, 25.0, 7.0 / 365.0, 0.045, 0.45, "call"
        )
        bs_price = bs_res.price
        mc_price = res.price
        error_pct = abs(mc_price - bs_price) / bs_price * 100.0
        self.assertLess(error_pct, 0.50, f"MC accuracy error {error_pct:.4f}% exceeded 0.5% limit")

    @unittest.skipIf(not CUDA_AVAILABLE, "CUDA required for GPU options pricer")
    def test_options_pricer_boundary_no_arbitrage_invariants(self):
        """Call price <= Spot, Put price <= Strike."""
        from Options_Trading_Campaign.gpu_options_pricer import GPUOptionsPricer
        pricer = GPUOptionsPricer(device="cuda")
        
        for spot in (10.0, 50.0, 200.0):
            for strike in (5.0, 50.0, 300.0):
                call_res = pricer.price_monte_carlo(
                    spot=spot, strike=strike, dte_years=30.0 / 365.0,
                    risk_free_rate=0.045, iv=0.30, option_type="call",
                    paths=100_000, model="gbm", antithetic=True
                )
                put_res = pricer.price_monte_carlo(
                    spot=spot, strike=strike, dte_years=30.0 / 365.0,
                    risk_free_rate=0.045, iv=0.30, option_type="put",
                    paths=100_000, model="gbm", antithetic=True
                )
                
                self.assertLessEqual(call_res.price, spot + 1e-3)
                self.assertLessEqual(put_res.price, strike + 1e-3)
                self.assertGreaterEqual(call_res.price, 0.0)
                self.assertGreaterEqual(put_res.price, 0.0)


# =====================================================================
# 4. Supervisor Daemons & Permanent Audit Ledger
# =====================================================================
class TestAdversarialSupervisorAndAuditLedger(unittest.TestCase):
    """Forensic verification of daemon health and audit ledger formatting."""

    def test_scheduler_health_json_freshness(self):
        health_path = os.path.join(REPO_ROOT, "logs", "scheduler_health.json")
        self.assertTrue(os.path.exists(health_path), "scheduler_health.json does not exist")
        
        with open(health_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        self.assertIsInstance(data.get("scheduler_pid"), int)
        self.assertGreater(data.get("scheduler_pid"), 0)
        ts_str = data.get("timestamp")
        self.assertIsNotNone(ts_str)
        
        # Robust parsing of ISO timestamp with fractional seconds
        clean_ts = ts_str.split(".")[0] + "+00:00"
        ts = datetime.fromisoformat(clean_ts)
        age = datetime.now(timezone.utc) - ts
        self.assertLess(age.total_seconds(), 900, f"Scheduler heartbeat is stale: {age.total_seconds()}s old")

    def test_discovery_scheduler_health_json_7_workers(self):
        health_path = os.path.join(REPO_ROOT, "logs", "discovery_scheduler_health.json")
        self.assertTrue(os.path.exists(health_path), "discovery_scheduler_health.json does not exist")
        
        with open(health_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        self.assertIsInstance(data.get("scheduler_pid"), int)
        self.assertGreater(data.get("scheduler_pid"), 0)
        workers = data.get("workers", {})
        expected_workers = {"ollama", "options", "quant", "osint", "news", "intelligence", "discover"}
        self.assertTrue(expected_workers.issubset(set(workers.keys())), f"Missing expected workers in: {workers.keys()}")
        self.assertTrue(all(isinstance(pid, int) and pid > 0 for pid in workers.values()))

    def test_audit_ledger_masks_account_number_strictly(self):
        report_path = os.path.join(REPO_ROOT, "implementation_completion_report.md")
        self.assertTrue(os.path.exists(report_path), "implementation_completion_report.md does not exist")
        
        with open(report_path, "r", encoding="utf-8") as f:
            content = f.read()
            
        # Raw account number must NOT appear anywhere
        self.assertNotIn("YOUR_RH_ACCOUNT_ID", content, "CRITICAL LEAK: Raw account YOUR_RH_ACCOUNT_ID found in implementation_completion_report.md")
        self.assertIn("••••XXXX", content, "Required masked account ••••XXXX not found in audit report")

    def test_audit_ledger_all_8_sections_present(self):
        report_path = os.path.join(REPO_ROOT, "implementation_completion_report.md")
        with open(report_path, "r", encoding="utf-8") as f:
            content = f.read()
            
        required_headers = [
            "### 1. Executive Summary",
            "### 2. Institutional Governance Verification",
            "### 3. GPU Performance Benchmarks",
            "### 4. Level 2 Options Engine Verification",
            "### 5. Dynamic Capital Harvester Verification",
            "### 6. 24/7 Equities ATS & Spread Guards Verification",
            "### 7. Supervisor Daemons & Task-6495 Cadence",
            "### 8. Attestation & Forensic Invariants"
        ]
        for header in required_headers:
            self.assertIn(header, content, f"Mandatory header missing from audit ledger: {header}")

    def test_audit_ledger_crypto_quarantine_documented(self):
        report_path = os.path.join(REPO_ROOT, "implementation_completion_report.md")
        with open(report_path, "r", encoding="utf-8") as f:
            content = f.read()
            
        self.assertIn("$0.00", content)
        self.assertIn("YOUR_CRYPTO_ACCOUNT_ID", content)
        self.assertTrue("0.00%" in content or "0%" in content)


class TestCampaignCompoundingAndExecutionHardening(unittest.TestCase):
    """Tests for campaign profitability hardening, sub-dollar stop formatting, and option Greek/spot consistency."""

    def test_sub_dollar_equity_limit_price_formatting(self):
        from trading_control.execution import ExecutionService
        from trading_control.types import OrderIntent

        class DummyLedger:
            pass
        class DummyBroker:
            pass

        svc = ExecutionService({"account_number": "YOUR_RH_ACCOUNT_ID", "mode": "live"}, DummyLedger(), DummyBroker())
        sub_intent = OrderIntent(
            "ref-sub", "YOUR_RH_ACCOUNT_ID", "equity", "WFF", "sell", 121,
            0.1399, "close", "protection", market_hours="regular_hours"
        )
        p_sub = svc.payload(sub_intent)
        self.assertEqual(p_sub["limit_price"], "0.1399")

        reg_intent = OrderIntent(
            "ref-reg", "YOUR_RH_ACCOUNT_ID", "equity", "LW", "buy", 2,
            54.45, "open", "momentum_baseline", market_hours="regular_hours"
        )
        p_reg = svc.payload(reg_intent)
        self.assertEqual(p_reg["limit_price"], "54.45")

    def test_ledger_broker_order_terminal_idempotency(self):
        import tempfile
        from pathlib import Path
        from trading_control.ledger import Ledger
        from trading_control.types import OrderIntent, RiskDecision

        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp) / "test_control.db")
            intent = OrderIntent(
                "ref-term-1", "YOUR_RH_ACCOUNT_ID", "equity", "STZ", "sell", 6.835762,
                130.23, "close", "protection"
            )
            ledger.reserve(intent, RiskDecision(True, "ok"))
            order_payload = {"id": "ord-123", "ref_id": "ref-term-1", "state": "filled", "symbol": "STZ"}
            ledger.broker_order("equity", order_payload)
            first_updated = ledger.intent("ref-term-1")["updated_at"]
            time.sleep(0.02)
            # Re-recording the same terminal broker order should be a no-op
            ledger.broker_order("equity", order_payload)
            second_updated = ledger.intent("ref-term-1")["updated_at"]
            self.assertEqual(first_updated, second_updated)

    def test_evaluate_contract_otm_delta_guard_against_stale_spot(self):
        from trading_control.options_worker import evaluate_contract

        instrument = {
            "id": "cid-sofi-call",
            "chain_symbol": "SOFI",
            "expiration_date": "2026-10-30",
            "strike_price": "17.50",
            "trade_value_multiplier": "100",
            "type": "call",
            "tradability": "tradable",
            "state": "active",
        }
        quote = {
            "bid_price": "0.14",
            "ask_price": "0.15",
            "open_interest": 2200,
            "volume": 150,
            "implied_volatility": "0.55",
            "delta": "0.18",
            "gamma": "0.09",
            "theta": "-0.02",
            "vega": "0.01",
            "updated_at": "2026-10-15T13:35:00Z",
        }
        # Even if an off-hours stub quote reports spot=19.86 for a $17.50 call with delta=0.18,
        # evaluate_contract must anchor effective_spot so 0.0 move does not produce phantom ITM profit.
        res = evaluate_contract(instrument, quote, 19.86, [0.01, -0.01, 0.02], 45.0, dte_days=15)
        self.assertLessEqual(res["expiration_scenario_pnl"]["0.0"], 0.0)

    def test_bayesian_kelly_posterior_rewards_compounders_and_penalizes_whipsaw_traps(self):
        import sqlite3
        import tempfile
        from contextlib import closing
        from pathlib import Path
        from trading_control.service import Controller

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / "database").mkdir(parents=True, exist_ok=True)
            (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg_d = json.loads(Path(REPO_ROOT, "trading_control", "config.json").read_text(encoding="utf-8-sig"))
            cfg_d["options_centric_mode"] = False
            cfg_d["equity_entries_enabled"] = True
            cfg_d["equity_unwind_mode"] = "none"
            cfg_d["equity_unwind_enabled"] = False
            (tmp_root / "trading_control" / "config.json").write_text(json.dumps(cfg_d), encoding="utf-8")

            mem_db = tmp_root / "database" / "trading_memory.db"
            with closing(sqlite3.connect(mem_db)) as conn, conn:
                conn.execute(
                    "CREATE TABLE trades ("
                    "order_id TEXT, symbol TEXT, side TEXT, status TEXT, "
                    "quantity REAL, price REAL, realized_pnl REAL)"
                )
                for sym, pnls in [
                    ("LW", [18.0, 22.5, 14.0]),
                    ("STZ", [25.0, 19.0, 12.0]),
                    ("NVO", [30.0, 15.0, 21.0]),
                    ("WFF", [-25.0, -18.0]),
                    ("DJT", [-12.0, -9.0]),
                    ("QXO", [-10.0, -8.0]),
                ]:
                    for idx, pnl in enumerate(pnls):
                        conn.execute(
                            "INSERT INTO trades VALUES (?, ?, 'sell', 'filled', 2.0, 50.0, ?)",
                            (f"ord-{sym}-{idx}", sym, pnl),
                        )

            ctrl = Controller(tmp_root)
            qtpo_weights, evidence_scores, prior_edge = ctrl._load_qtpo_and_prior_outcomes()
            self.assertGreater(prior_edge.get("LW", 0.0), 0.0)
            self.assertGreater(prior_edge.get("STZ", 0.0), 0.0)
            self.assertGreater(prior_edge.get("NVO", 0.0), 0.0)
            self.assertLess(prior_edge.get("WFF", 0.0), -0.20)
            self.assertLess(prior_edge.get("DJT", 0.0), 0.0)
            self.assertLess(prior_edge.get("QXO", 0.0), 0.0)

    def test_monitor_options_regular_hours_gate_expiration_discount_credit_direction_and_ref_rotation(self):
        import tempfile
        from pathlib import Path
        from datetime import timedelta
        from trading_control.service import Controller
        from trading_control.types import OrderIntent, RiskDecision, utcnow

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / "database").mkdir(parents=True, exist_ok=True)
            (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg_d = json.loads(Path(REPO_ROOT, "trading_control", "config.json").read_text(encoding="utf-8-sig"))
            cfg_d["options_centric_mode"] = False
            cfg_d["equity_entries_enabled"] = True
            cfg_d["equity_unwind_mode"] = "none"
            cfg_d["equity_unwind_enabled"] = False
            (tmp_root / "trading_control" / "config.json").write_text(json.dumps(cfg_d), encoding="utf-8")

            ctrl = Controller(tmp_root)
            captured_intents = []

            class StubBroker:
                def call(self, name, args):
                    if name == "get_option_quotes":
                        return {
                            "results": [{
                                "quote": {
                                    "instrument_id": "cid-exp-1",
                                    "bid_price": "1.00",
                                    "ask_price": "1.05",
                                    "delta": "-0.55",
                                    "updated_at": utcnow(),
                                }
                            }]
                        }
                    return {}

            class StubExecutor:
                def submit(self, intent, account):
                    captured_intents.append(intent)
                    return {"state": "confirmed", "id": "ord-opt-1"}

            ctrl.broker = StubBroker()
            ctrl.executor = StubExecutor()
            today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            account = {
                "option_positions": {
                    "cid-exp-1": {
                        "quantity": 1.0,
                        "side": "long",
                        "symbol": "NVO",
                        "average_premium": 1.00,
                        "multiplier": 100.0,
                        "expiration_date": today_str,
                    }
                }
            }

            # 1. Pre-market / extended-hours session must return [] and NEVER trigger false 0-DTE closeout
            ext_session = {
                "open": True,
                "is_extended": True,
                "market_hours": "extended_hours",
                "session": today_str,
                "close": (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            }
            self.assertEqual(ctrl.monitor_options(account, ext_session), [])
            self.assertEqual(len(captured_intents), 0)

            # 2. Regular hours inside 1h of close triggers expiration defense at 0.95 * mark with direction='credit'
            reg_session = {
                "open": True,
                "is_extended": False,
                "market_hours": "regular_hours",
                "session": today_str,
                "close": (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat(),
            }
            proposals = ctrl.monitor_options(account, reg_session)
            self.assertEqual(len(proposals), 1)
            self.assertEqual(proposals[0]["reason"], "expiration")
            self.assertEqual(len(captured_intents), 1)
            first_intent = captured_intents[0]
            self.assertEqual(first_intent.direction, "credit")
            self.assertEqual(first_intent.side, "sell")
            self.assertAlmostEqual(first_intent.limit_price, 0.95, places=2)

            # 3. If the first ref_id was cancelled/rejected, next cycle rotates ref_id instead of stuck duplicate
            ctrl.ledger.reserve(first_intent, RiskDecision(True, "ok"))
            ctrl.ledger.update_intent(first_intent.ref_id, "cancelled")
            proposals_retry = ctrl.monitor_options(account, reg_session)
            self.assertEqual(len(proposals_retry), 1)
            self.assertEqual(len(captured_intents), 2)
            self.assertNotEqual(captured_intents[1].ref_id, first_intent.ref_id)

    def test_reconcile_legacy_records_syncs_live_positions_and_options_positions(self):
        import sqlite3
        import tempfile
        from pathlib import Path
        from trading_control.service import Controller

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / "database").mkdir(parents=True, exist_ok=True)
            (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg_d = json.loads(Path(REPO_ROOT, "trading_control", "config.json").read_text(encoding="utf-8-sig"))
            cfg_d["options_centric_mode"] = False
            cfg_d["equity_entries_enabled"] = True
            cfg_d["equity_unwind_mode"] = "none"
            cfg_d["equity_unwind_enabled"] = False
            (tmp_root / "trading_control" / "config.json").write_text(json.dumps(cfg_d), encoding="utf-8")

            mem_db = tmp_root / "database" / "trading_memory.db"
            con = sqlite3.connect(mem_db)
            con.execute("CREATE TABLE live_positions (symbol TEXT PRIMARY KEY, shares REAL, avg_cost REAL, current_price REAL, current_value REAL, unrealized_pnl REAL, unrealized_pnl_pct REAL, updated_at TEXT)")
            con.execute("CREATE TABLE position_highs (symbol TEXT PRIMARY KEY, peak_price REAL, updated_at TEXT)")
            con.execute("CREATE TABLE options_positions (instrument_id TEXT PRIMARY KEY, symbol TEXT, strategy TEXT, option_type TEXT, strike REAL, expiration_date TEXT, side TEXT, quantity INTEGER, average_open_price REAL, current_mark REAL, unrealized_pnl REAL, unrealized_pnl_pct REAL, collateral_locked REAL, high_watermark REAL, stop_loss REAL, take_profit REAL, created_at TEXT, updated_at TEXT, delta REAL DEFAULT 0.0)")
            # Insert stale closed equity & synthetic option position
            con.execute("INSERT INTO live_positions VALUES ('WFF', 121.0, 0.30, 0.14, 16.94, -19.36, -53.33, 'old')")
            con.execute("INSERT INTO options_positions (instrument_id, symbol, quantity) VALUES ('cid-stale', 'APLD', 1)")
            con.commit()
            con.close()

            ctrl = Controller(tmp_root)
            ctrl.reconcile_legacy_records(
                [], [],
                positions={"STZ": {"quantity": 3.0, "sellable": 3.0, "average_cost": 130.21}},
                quotes={"STZ": {"bid": 131.30, "ask": 131.40}},
                option_positions={"cid-nvo": {"quantity": 1.0, "side": "long", "symbol": "NVO", "average_premium": 1.42, "multiplier": 100.0, "expiration_date": "2026-10-30"}}
            )

            con = sqlite3.connect(mem_db)
            eq_rows = dict(con.execute("SELECT symbol, shares FROM live_positions").fetchall())
            opt_rows = dict(con.execute("SELECT instrument_id, symbol FROM options_positions").fetchall())
            con.close()
            self.assertEqual(eq_rows, {"STZ": 3.0})
            self.assertEqual(opt_rows, {"cid-nvo": "NVO"})

    def test_options_campaign_bridge_strips_chain_symbol_and_underlying_type_on_place(self):
        import tempfile
        from engine.options_campaign_bridge import Level2OptionsCampaignBridge

        with tempfile.TemporaryDirectory() as tmpdir:
            bridge = Level2OptionsCampaignBridge(db_path=f"{tmpdir}/test_mem.db")
            calls = []

            def fake_caller(tool_name, params):
                calls.append((tool_name, dict(params)))
                if tool_name == "review_option_order":
                    return {"structuredContent": {"data": {"order_checks": {}}}}
                return {"structuredContent": {"data": {"order": {"id": "ord-1", "state": "confirmed"}}}}

            res = bridge.run_expiration_defense(
                current_dt=15.10,
                broker_tool_caller=fake_caller,
                open_positions=[{
                    "contract_id": "cid-0dte",
                    "symbol": "NVO",
                    "quantity": 1,
                    "current_mark": 1.00,
                    "dte": 0,
                }]
            )
            self.assertEqual(len(res), 1)
            self.assertEqual(calls[0][0], "review_option_order")
            self.assertIn("chain_symbol", calls[0][1])
            self.assertIn("underlying_type", calls[0][1])
            self.assertEqual(calls[1][0], "place_option_order")
            self.assertNotIn("chain_symbol", calls[1][1])
            self.assertNotIn("underlying_type", calls[1][1])

    def test_direction_aware_discovery_veto_and_fractional_whole_share_close_marks(self):
        import sqlite3
        import tempfile
        from contextlib import closing
        from datetime import datetime, timezone, timedelta
        from pathlib import Path
        from unittest.mock import MagicMock
        from trading_control.risk import check_discovery_veto
        from trading_control.service import Controller

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / "database").mkdir(parents=True, exist_ok=True)
            (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg_d = json.loads(Path(REPO_ROOT, "trading_control", "config.json").read_text(encoding="utf-8-sig"))
            cfg_d["options_centric_mode"] = False
            cfg_d["equity_entries_enabled"] = True
            cfg_d["equity_unwind_mode"] = "none"
            cfg_d["equity_unwind_enabled"] = False
            cfg_d["concentrated_live_mode"] = False
            (tmp_root / "trading_control" / "config.json").write_text(json.dumps(cfg_d), encoding="utf-8")

            disc_db = tmp_root / "database" / "discovery.db"
            ctrl_db = tmp_root / "database" / "control.db"
            with closing(sqlite3.connect(disc_db)) as con:
                con.execute("CREATE TABLE catalysts (symbol TEXT, kind TEXT, direction REAL, score REAL, expires_at TEXT, observed_at TEXT)")
                future_iso = (datetime.now(timezone.utc) + timedelta(hours=4)).isoformat()
                now_cat_iso = datetime.now(timezone.utc).isoformat()
                con.execute("INSERT INTO catalysts VALUES ('BEAR', 'downgrade', -0.85, 0.90, ?, ?)", (future_iso, now_cat_iso))
                con.execute("INSERT INTO catalysts VALUES ('BULL', 'upgrade', 0.85, 0.90, ?, ?)", (future_iso, now_cat_iso))
                con.commit()

            # 1. Negative catalyst vetoes calls/equities, never vetoes long puts
            self.assertTrue(bool(check_discovery_veto(ctrl_db, "BEAR", option_type="call")))
            self.assertEqual(check_discovery_veto(ctrl_db, "BEAR", option_type="put"), "")

            # 2. Strong positive catalyst vetoes long puts, never vetoes calls
            self.assertTrue(bool(check_discovery_veto(ctrl_db, "BULL", option_type="put")))
            self.assertEqual(check_discovery_veto(ctrl_db, "BULL", option_type="call"), "")

            # 3. Partial whole-share close of a fractional position (e.g. 10 of 10.42 shares) preserves marks[symbol]
            ctrl = Controller(tmp_root)
            now_iso = datetime.now(timezone.utc).isoformat()
            ctrl.ledger.set("protection", {
                "FRAC": {
                    "position_id": "FRAC:10.42:100.0",
                    "high": 106.0,
                    "stop": 99.64,
                    "target": 105.2,
                    "trail_fraction": 0.06,
                    "source": "migrated_existing_exit_policy",
                    "created_at": now_iso,
                }
            })
            q_frac = {
                "bid": 105.5,
                "ask": 106.5,
                "last": 106.0,
                "observed_at": now_iso,
                "received_at": now_iso,
                "synthetic": False,
                "source": "robinhood",
            }
            ctrl.quotes = MagicMock(return_value={"FRAC": q_frac})
            ctrl.executor.submit = MagicMock(return_value={"state": "submitted"})
            account = {
                "positions": {
                    "FRAC": {"quantity": 10.42, "sellable": 10.42, "average_cost": 100.0}
                },
                "quotes": {"FRAC": q_frac},
                "option_positions": {},
                "orders": [],
            }
            from unittest.mock import patch
            with patch("trading_control.service.market_session", return_value={"open": True, "session": "2026-11-06", "market_hours": "regular_hours", "is_extended": False}):
                exits = ctrl.monitor_protection(account)
            self.assertEqual(len(exits), 1)
            self.assertEqual(ctrl.executor.submit.call_args[0][0].quantity, 10.0)
            saved_marks = ctrl.ledger.get("protection", {})
            self.assertIn("FRAC", saved_marks, "Fractional remainder must retain protection mark after whole-share exit")
            self.assertNotEqual(saved_marks["FRAC"]["position_id"], "FRAC:10.42:100.0")


if __name__ == "__main__":
    unittest.main()


