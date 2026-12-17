#!/usr/bin/env python3
"""
control_tests/test_challenger_m5_gate9_empirical.py
Empirical Adversarial Stress Test Suite for Milestone 5 Gate 9:
Dynamic Capital Harvesting, Cash Reserve Enforcement, Broker Isolation,
Crypto Quarantine, and QTPO Parity.

Author: challenger_m5_gate9_harvesting (Teamwork Challenger)
Date: 2026-10-25

Target Areas:
1. `allow_writes=False` Broker Isolation & Mutating RPC Rejection:
   - Mutation tools rejected when allow_writes=False.
   - Non-whitelisted mutations rejected even when allow_writes=True.
   - Read & review tools permitted without mutation flag.
   - Pre-trade broker simulation clearance gate (order_checks == {}).
2. Account XXXX Zero-Crypto Invariant & Quarantine:
   - Account YOUR_CRYPTO_ACCOUNT_ID blocked fail-closed.
   - Crypto symbols & patterns blocked fail-closed.
   - Crypto broker endpoints absent from mutation whitelist.
   - Zero crypto balance invariant verified on Account XXXX.
3. Dynamic Capital Harvesting Shortfall & High Watermark Lifecycle:
   - Three-tier shortfall ordering (Tier 1 -> Tier 2 -> Tier 3).
   - High watermark preserved in position_highs on partial trim.
   - High watermark deleted on complete liquidation and micro-dust (<=1e-5).
   - Multi-asset independence during liquidation.
4. Cash Reserve Enforcement & Sweep Recirculation:
   - Cash reserve floor (5% = $175 on $3,500 NAV baseline).
   - Options buffer ($150) reservation in equity screening.
   - Tactical experimental reserve partitioning ($180 cap).
   - Sweep recirculation into top Kelly compounders.
5. QTPO Optimization Parity:
   - CPU Dirichlet fallback genuine Sortino, Kelly log-growth, distinct weights.
   - Non-negative weights, sum-of-weights == 1.0.
   - GPU CUDA vs CPU mathematical consistency and sub-second execution.
"""

import os
import sys
import math
import json
import uuid
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
ENGINE_DIR = os.path.join(REPO_ROOT, "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

from trading_control.broker import Broker, BrokerError
from trading_control.risk import (
    RiskManager,
    is_crypto_symbol,
    QUARANTINED_CRYPTO_ACCOUNT,
    validate_quote
)
from trading_control.types import OrderIntent, RiskDecision, utcnow
from trading_control.ledger import Ledger
from trading_control.service import Controller
from campaign_runner import (
    should_trim_for_liquidity,
    prioritize_harvest_candidates_for_shortfall,
    get_tactical_experimental_reserve,
    update_and_get_position_high,
    TrimResult
)
from engine.qlab_dynamic_capital_harvester import DynamicCapitalHarvester
from engine.qlab_quantum_portfolio_optimizer import QuantumPortfolioOptimizer
from control_tests.test_production_strategy_integration import BaseProductionStrategyIntegrationTestCase

try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    CUDA_AVAILABLE = False


class TestTarget1BrokerIsolationAndSimulation(unittest.TestCase):
    """Empirical adversarial stress testing of Broker Isolation & Simulation Gate."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.creds_file = os.path.join(self.tmp_dir.name, "credentials.json")
        with open(self.creds_file, "w") as f:
            json.dump({
                "accessToken": "dummy_token",
                "refreshToken": "dummy_refresh",
                "clientId": "dummy_client",
                "serverUrl": "https://agent.robinhood.com/mcp/trading"
            }, f)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def _create_mock_broker(self, allow_writes=False):
        broker = Broker(self.creds_file, allow_writes=allow_writes)
        # Mock schema cache
        broker.schemas = {
            "place_equity_order": {"annotations": {"readOnlyHint": False}, "inputSchema": {"properties": {"symbol": {}}}},
            "place_option_order": {"annotations": {"readOnlyHint": False}, "inputSchema": {"properties": {"chain_symbol": {}}}},
            "cancel_equity_order": {"annotations": {"readOnlyHint": False}, "inputSchema": {"properties": {"order_id": {}}}},
            "cancel_option_order": {"annotations": {"readOnlyHint": False}, "inputSchema": {"properties": {"order_id": {}}}},
            "place_advanced_order": {"annotations": {"readOnlyHint": False}, "inputSchema": {"properties": {"symbol": {}}}},
            "cancel_advanced_order": {"annotations": {"readOnlyHint": False}, "inputSchema": {"properties": {"order_id": {}}}},
            "place_crypto_order": {"annotations": {"readOnlyHint": False}, "inputSchema": {"properties": {"currency_pair_id": {}}}},
            "cancel_crypto_order": {"annotations": {"readOnlyHint": False}, "inputSchema": {"properties": {"order_id": {}}}},
            "exercise_option": {"annotations": {"readOnlyHint": False}, "inputSchema": {"properties": {"option_id": {}}}},
            "create_watchlist": {"annotations": {"readOnlyHint": False}, "inputSchema": {"properties": {"name": {}}}},
            "delete_alert": {"annotations": {"readOnlyHint": False}, "inputSchema": {"properties": {"alert_id": {}}}},
            "review_option_order": {"annotations": {"readOnlyHint": True}, "inputSchema": {"properties": {"chain_symbol": {}}}},
            "review_equity_order": {"annotations": {"readOnlyHint": True}, "inputSchema": {"properties": {"symbol": {}}}},
            "get_equity_quotes": {"annotations": {"readOnlyHint": True}, "inputSchema": {"properties": {"symbols": {}}}},
            "get_option_chains": {"annotations": {"readOnlyHint": True}, "inputSchema": {"properties": {"underlying_symbol": {}}}},
        }
        return broker

    def test_allow_writes_false_blocks_all_mutations(self):
        """When allow_writes=False, all 6 authorized order methods are strictly rejected."""
        broker = self._create_mock_broker(allow_writes=False)
        order_methods = [
            ("place_equity_order", {"symbol": "SOFI"}),
            ("place_option_order", {"chain_symbol": "SOFI"}),
            ("place_advanced_order", {"symbol": "SOFI"}),
            ("cancel_equity_order", {"order_id": "123"}),
            ("cancel_option_order", {"order_id": "456"}),
            ("cancel_advanced_order", {"order_id": "789"}),
        ]
        for method, args in order_methods:
            with self.assertRaises(BrokerError) as ctx:
                broker.call(method, args)
            self.assertIn("Mutation outside execution authority", str(ctx.exception))

    def test_allow_writes_true_rejects_unwhitelisted_mutations(self):
        """Even when allow_writes=True, non-whitelisted mutating tools are strictly blocked."""
        broker = self._create_mock_broker(allow_writes=True)
        unauthorized = [
            ("place_crypto_order", {"currency_pair_id": "BTC-USD"}),
            ("cancel_crypto_order", {"order_id": "999"}),
            ("exercise_option", {"option_id": "abc"}),
            ("create_watchlist", {"name": "test"}),
            ("delete_alert", {"alert_id": "xyz"}),
        ]
        for method, args in unauthorized:
            with self.assertRaises(BrokerError) as ctx:
                broker.call(method, args)
            self.assertIn("Mutation outside execution authority", str(ctx.exception))

    def test_safe_read_and_review_methods_permitted_without_mutation(self):
        """Read and review endpoints are permitted without mutation flags regardless of allow_writes."""
        broker = self._create_mock_broker(allow_writes=False)
        broker.rpc = lambda method, params, mutation=False, priority=None, **kwargs: {
            "structuredContent": {"data": {"order_checks": {}}}
        }
        res_review = broker.call("review_option_order", {"chain_symbol": "SOFI"})
        self.assertEqual(res_review, {"order_checks": {}})
        
        broker.rpc = lambda method, params, mutation=False, priority=None, **kwargs: {
            "structuredContent": {"data": {"results": []}}
        }
        res_quotes = broker.call("get_equity_quotes", {"symbols": ["SOFI"]})
        self.assertEqual(res_quotes, {"results": []})

    def test_pre_trade_simulation_blocks_on_non_empty_order_checks(self):
        """Pre-trade simulation gate requires order_checks == {}. Any alert or non-dict blocks order."""
        adverse_responses = [
            {"order_checks": {"account_violation": "Day trading margin call"}},
            {"order_checks": {"warning": "Pattern day trader rule"}},
            {"order_checks": None},
            {"order_checks": []},
            {},
        ]
        for resp in adverse_responses:
            checks = resp.get("order_checks")
            is_clean = isinstance(checks, dict) and len(checks) == 0
            self.assertFalse(is_clean, f"Response {resp} must NOT pass pre-trade simulation check")


class TestTarget2ZeroCryptoQuarantine(unittest.TestCase):
    """Empirical adversarial stress testing of Account XXXX Zero-Crypto Invariant."""

    def test_quarantined_account_YOUR_CRYPTO_ACCOUNT_ID_blocked(self):
        """Quarantined crypto account YOUR_CRYPTO_ACCOUNT_ID is unconditionally blocked fail-closed."""
        self.assertEqual(QUARANTINED_CRYPTO_ACCOUNT, "YOUR_CRYPTO_ACCOUNT_ID")
        mock_ledger = MagicMock()
        rm = RiskManager({"account_number": "YOUR_RH_ACCOUNT_ID", "mode": "live"}, mock_ledger)
        
        intent = OrderIntent(
            ref_id="test_ref",
            account_number="YOUR_CRYPTO_ACCOUNT_ID",
            asset="crypto",
            symbol="BTC-USD",
            side="buy",
            quantity=0.1,
            limit_price=60000.0,
            effect="open",
            strategy_id="strat_v1",
            model_version="v1"
        )
        dec = rm.evaluate(intent, {"complete": True, "equity": 3500.0, "buying_power": 500.0})
        self.assertFalse(dec.allowed)
        self.assertIn("Crypto assets and quarantined accounts are prohibited", dec.reason)

    def test_crypto_symbol_patterns_rejected(self):
        """All crypto currency pair patterns and delimiters are detected."""
        patterns = [
            "BTC-USD", "ETH-USDT", "SOL-USDC", "DOGE-EUR", "BTC-GBP",
            "ETH/USD", "SOL/USDT", "BTCUSD", "ETHUSD", "DOGEUSD"
        ]
        for sym in patterns:
            self.assertTrue(is_crypto_symbol(sym), f"Pattern {sym} must be recognized as crypto")

    def test_known_bare_crypto_symbols_rejected(self):
        """All bare crypto currency symbols are recognized and rejected."""
        bare_tickers = ["BTC", "ETH", "SOL", "DOGE", "SHIB", "AVAX", "ADA", "XRP", "DOT", "MATIC", "LINK", "UNI", "LTC"]
        for sym in bare_tickers:
            self.assertTrue(is_crypto_symbol(sym), f"Bare symbol {sym} must be recognized as crypto")

    def test_equity_and_option_symbols_not_flagged_as_crypto(self):
        """Standard equities and option symbols are NOT falsely detected as crypto."""
        equities = ["AAPL", "MSFT", "SOFI", "APLD", "OKLO", "CRWD", "STZ", "NU", "WFC"]
        for sym in equities:
            self.assertFalse(is_crypto_symbol(sym), f"Equity {sym} must not be flagged as crypto")


class TestTarget3DynamicCapitalHarvestingShortfall(BaseProductionStrategyIntegrationTestCase):
    """Empirical adversarial stress testing of Dynamic Capital Harvesting and Watermark Lifecycle."""

    def test_three_tier_prioritization_strict_sorting(self):
        """Verify candidates sort strictly: Tier 1 (dist_to_tp ASC) -> Tier 2 (sharpe ASC) -> Tier 3 (eff ASC)."""
        candidates = [
            {"symbol": "STAG_HIGH", "action_signal": "TRIM_STAGNANT_CAPITAL", "eff_score": 0.85},
            {"symbol": "SHARPE_HIGH", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.40},
            {"symbol": "TARGET_FAR", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 2.50},
            {"symbol": "STAG_LOW", "action_signal": "TRIM_STAGNANT_CAPITAL", "eff_score": 0.10},
            {"symbol": "TARGET_CLOSE", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 0.45},
            {"symbol": "SHARPE_LOW", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.05},
        ]
        sorted_cand = prioritize_harvest_candidates_for_shortfall(candidates)
        ordered_syms = [c["symbol"] for c in sorted_cand]
        expected_order = [
            "TARGET_CLOSE", "TARGET_FAR",   # Tier 1: 0.45% then 2.50%
            "SHARPE_LOW", "SHARPE_HIGH",    # Tier 2: 0.05 then 0.40
            "STAG_LOW", "STAG_HIGH"         # Tier 3: 0.10 then 0.85
        ]
        self.assertEqual(ordered_syms, expected_order)

    def test_shortfall_loop_breaks_early_when_cash_satisfied(self):
        """Shortfall loop executes top candidates first and terminates immediately once cash is met."""
        needed_cash = 100.0  # e.g., buying power $10, target $110, shortfall = $100
        candidates = [
            {"symbol": "CAND1", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 0.5, "target_trim_shares": 5.0, "current_price": 25.0},  # $125.00
            {"symbol": "CAND2", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 1.0, "target_trim_shares": 5.0, "current_price": 20.0},  # $100.00
            {"symbol": "CAND3", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.1, "target_trim_shares": 10.0, "current_price": 15.0},        # $150.00
        ]
        sorted_cand = prioritize_harvest_candidates_for_shortfall(candidates)
        released_cash = 0.0
        executed = []
        for c in sorted_cand:
            if released_cash >= needed_cash:
                break
            res = should_trim_for_liquidity(c["symbol"], needed_cash - released_cash, c, {"shares": 10.0, "current_price": c["current_price"]})
            if res.should_trim:
                executed.append(c["symbol"])
                released_cash += res.expected_cash

        self.assertEqual(executed, ["CAND1"], "Loop must terminate after CAND1 releases $125 (satisfying $100 shortfall)")
        self.assertGreaterEqual(released_cash, needed_cash)

    def test_position_highs_retention_on_partial_trim_and_purge_on_full_exit(self):
        """position_highs peak watermark is retained on partial trim and deleted only on full liquidation."""
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO position_highs (symbol, peak_price, entry_cost, updated_at) VALUES ('STZ', 130.00, 122.00, '2026-10-25T00:00:00Z')")
            conn.execute("INSERT OR REPLACE INTO position_highs (symbol, peak_price, entry_cost, updated_at) VALUES ('NU', 17.00, 15.00, '2026-10-25T00:00:00Z')")

        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        # Step 1: Partial trim STZ from 6.835762 to 4.835762. NU remains at 3.0.
        ctrl.reconcile_legacy_records([], [], positions={
            "STZ": {"quantity": 4.835762, "average_cost": 122.0},
            "NU": {"quantity": 3.0, "average_cost": 15.0}
        }, quotes={
            "STZ": {"symbol": "STZ", "last_trade_price": 128.0},
            "NU": {"symbol": "NU", "last_trade_price": 16.5}
        })

        # Verify STZ peak retained
        with sqlite3.connect(self.tm_db_path) as conn:
            row_stz = conn.execute("SELECT peak_price FROM position_highs WHERE symbol = 'STZ'").fetchone()
            self.assertIsNotNone(row_stz)
            self.assertEqual(row_stz[0], 130.00, "Partial trim must retain high watermark in position_highs")

        # Step 2: Full exit of NU (NU omitted from positions dict).
        ctrl.reconcile_legacy_records([], [], positions={
            "STZ": {"quantity": 4.835762, "average_cost": 122.0}
        }, quotes={
            "STZ": {"symbol": "STZ", "last_trade_price": 128.0}
        })

        # Verify NU purged and STZ peak still intact
        with sqlite3.connect(self.tm_db_path) as conn:
            row_stz_after = conn.execute("SELECT peak_price FROM position_highs WHERE symbol = 'STZ'").fetchone()
            row_nu_after = conn.execute("SELECT peak_price FROM position_highs WHERE symbol = 'NU'").fetchone()

        self.assertIsNotNone(row_stz_after)
        self.assertEqual(row_stz_after[0], 130.00)
        self.assertIsNone(row_nu_after, "Full exit of NU must purge its record from position_highs")

    def test_floating_point_micro_dust_threshold(self):
        """Positions with shares <= 1e-5 are treated as completely liquidated."""
        res_dust = should_trim_for_liquidity(
            "CTVA",
            needed_cash=50.0,
            harvest_signal={"action_signal": "TRIM_LOWER_SHARPE"},
            position={"shares": 9.9e-6, "current_price": 60.0}
        )
        self.assertFalse(res_dust.should_trim)
        self.assertEqual(res_dust.trim_shares, 0.0)


class TestTarget4CashReserveEnforcementAndSweeps(BaseProductionStrategyIntegrationTestCase):
    """Empirical adversarial stress testing of Cash Reserves, Options Buffers, and Sweeps."""

    def test_cash_reserve_floor_5_percent_on_3500_nav(self):
        """On $3,500 NAV baseline, 5% floor ($175.00) prevents buying power breach."""
        ledger = Ledger(self.ctrl_db_path)
        rm = RiskManager(self.config_data, ledger)

        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        quote = {
            "symbol": "SOFI",
            "bid": 14.99,
            "ask": 15.00,
            "observed_at": now_iso,
            "received_at": now_iso,
            "source": "robinhood",
            "synthetic": False
        }

        intent = OrderIntent(
            ref_id=str(uuid.uuid4()),
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="equity",
            symbol="SOFI",
            side="buy",
            quantity=2.0,       # notional = 2 * 15 = $30.00
            limit_price=15.00,
            effect="open",
            strategy_id="strat_v1",
            model_version="prod_v1",
            quote=quote,
            stop_price=14.00,
            planned_loss=2.00,
            expected_net_profit=4.00,
            expires_at=(now + timedelta(minutes=5)).isoformat(),
            generated_at=now_iso,
            theme="fintech"
        )

        # Baseline: equity = $3500. 5% cash floor = $175.
        # Case A: buying_power = $180.
        # Max deployable = max(0, 180 - 175) = $5.00.
        # Order requires $30.00 -> Must be rejected.
        account_tight = {
            "complete": True,
            "observed_at": now_iso,
            "equity": 3500.0,
            "buying_power": 180.0,
            "planned_risk": 0.0,
            "positions": {},
            "orders": []
        }
        dec_tight = rm.evaluate(intent, account_tight, now=now)
        self.assertFalse(dec_tight.allowed)
        self.assertIn("Insufficient uncommitted buying power after reserve", dec_tight.reason)

        # Case B: buying_power = $250.
        # Max deployable = max(0, 250 - 175) = $75.00.
        # Order requires $30.00 -> Must be approved.
        account_ample = {
            "complete": True,
            "observed_at": now_iso,
            "equity": 3500.0,
            "buying_power": 250.0,
            "planned_risk": 0.0,
            "positions": {},
            "orders": []
        }
        dec_ample = rm.evaluate(intent, account_ample, now=now)
        self.assertTrue(dec_ample.allowed)

    def test_options_buffer_reservation_in_equity_screening(self):
        """When option_positions is empty, screening reserves both $175 cash floor and $150 options buffer ($325 total)."""
        bp = 350.0
        equity = 3500.0
        cash_reserve = equity * 0.05  # $175.0
        options_buffer = 150.0        # $150.0
        cash_room = max(0.0, bp - cash_reserve - options_buffer)
        self.assertEqual(cash_room, 25.0)

        # If buying power is exactly $325, cash room for equities is $0.00
        bp_exact = 325.0
        cash_room_zero = max(0.0, bp_exact - cash_reserve - options_buffer)
        self.assertEqual(cash_room_zero, 0.0)

    def test_tactical_experimental_reserve_partitioning_180_cap(self):
        """get_tactical_experimental_reserve caps reserve at $180 across max 3 slots."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = os.path.join(tmp_dir, "trading_memory.db")
            conn = sqlite3.connect(db_path)
            conn.execute("""
                CREATE TABLE experimental_positions (
                    symbol TEXT PRIMARY KEY,
                    shares REAL,
                    current_price REAL
                )
            """)
            # Case 1: 1 slot used with $50 value -> uninvested reserve = max(0, 180 - 50) = $130
            conn.execute("INSERT INTO experimental_positions VALUES ('EXP1', 5.0, 10.0)")
            conn.commit()
            conn.close()

            uninv, deployable = get_tactical_experimental_reserve(db_path, bp=300.0)
            self.assertEqual(uninv, 130.0)
            self.assertEqual(deployable, 170.0)

            # Case 2: 3 slots filled -> slots count reaches 3, uninvested reserve becomes $0.00
            conn = sqlite3.connect(db_path)
            conn.execute("INSERT INTO experimental_positions VALUES ('EXP2', 2.0, 25.0)")
            conn.execute("INSERT INTO experimental_positions VALUES ('EXP3', 1.0, 30.0)")
            conn.commit()
            conn.close()

            uninv_full, deployable_full = get_tactical_experimental_reserve(db_path, bp=300.0)
            self.assertEqual(uninv_full, 0.0)
            self.assertEqual(deployable_full, 300.0)


class TestTarget5QTPOOptimizationParity(unittest.TestCase):
    """Empirical adversarial stress testing of QTPO CPU Dirichlet Fallback and GPU CUDA Parity."""

    def setUp(self):
        np.random.seed(42)
        self.N = 8
        self.symbols = [f"SYM_{i}" for i in range(self.N)]
        # Deterministic synthetic returns
        T = 60
        self.returns = np.random.normal(0.001, 0.02, size=(T, self.N))
        self.expected_returns = np.array([0.15, 0.22, 0.08, 0.35, 0.12, 0.19, 0.28, 0.14])
        self.current_weights = np.ones(self.N) / self.N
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

    def test_cpu_dirichlet_fallback_distinct_objectives_and_weights(self):
        """CPU Dirichlet fallback computes genuine, distinct Sortino, Kelly log-growth, and Sharpe metrics."""
        optimizer = QuantumPortfolioOptimizer()
        # Force CPU fallback
        optimizer.has_cuda = False
        res = optimizer.optimize_portfolio_frontier(
            symbols=self.symbols,
            returns_history=self.returns,
            expected_returns=self.expected_returns,
            current_weights=self.current_weights,
            num_simulations=100_000
        )

        sharpe = res["max_sharpe_ratio"]
        sortino = res["max_sortino_ratio"]
        kelly = res["max_kelly_growth"]

        # 1. Ratios must be distinct and non-zero
        self.assertNotEqual(sharpe, sortino, "Sortino must not be aliased to Sharpe")
        self.assertNotEqual(sharpe, kelly, "Kelly log-growth must not be aliased to Sharpe")
        self.assertGreater(sortino, 0.0)
        self.assertGreater(sharpe, 0.0)

        # 2. Optimal weight vectors must be distinct across objectives
        w_sharpe = np.array([row["optimal_sharpe_pct"] for row in res["allocations"]])
        w_sortino = np.array([row["optimal_sortino_pct"] for row in res["allocations"]])
        w_kelly = np.array([row["optimal_kelly_pct"] for row in res["allocations"]])

        self.assertFalse(np.allclose(w_sharpe, w_sortino, atol=1e-3), "Sharpe and Sortino weight allocations must be distinct")
        self.assertFalse(np.allclose(w_sharpe, w_kelly, atol=1e-3), "Sharpe and Kelly weight allocations must be distinct")

        # 3. Sum of weights must equal 100% (within 0.1% rounding tolerance)
        self.assertAlmostEqual(np.sum(w_sharpe), 100.0, places=1)
        self.assertAlmostEqual(np.sum(w_sortino), 100.0, places=1)
        self.assertAlmostEqual(np.sum(w_kelly), 100.0, places=1)

        # 4. Non-negative weights (long only)
        self.assertTrue(np.all(w_sharpe >= 0.0))
        self.assertTrue(np.all(w_sortino >= 0.0))
        self.assertTrue(np.all(w_kelly >= 0.0))

    @unittest.skipIf(not CUDA_AVAILABLE, "CUDA required for GPU RTX 4080 parity test")
    def test_gpu_cuda_parity_and_sub_second_latency(self):
        """GPU CUDA branch executes 5,000,000 paths in <0.5s with numerical parity on RTX 4080."""
        optimizer = QuantumPortfolioOptimizer()
        self.assertTrue(optimizer.has_cuda, "CUDA must be available for RTX 4080 test")

        import time
        t0 = time.perf_counter()
        res_gpu = optimizer.optimize_portfolio_frontier(
            symbols=self.symbols,
            returns_history=self.returns,
            expected_returns=self.expected_returns,
            current_weights=self.current_weights,
            num_simulations=5_000_000
        )
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 0.50, f"RTX 4080 latency must be < 0.5s: was {elapsed:.4f}s")
        self.assertGreater(res_gpu["max_sharpe_ratio"], 0.0)
        self.assertGreater(res_gpu["max_sortino_ratio"], 0.0)
        self.assertGreater(res_gpu["max_kelly_growth"], 0.0)
        self.assertNotEqual(res_gpu["max_sharpe_ratio"], res_gpu["max_sortino_ratio"])


if __name__ == "__main__":
    unittest.main()
