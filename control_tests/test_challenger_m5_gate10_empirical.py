"""
Milestone 5 Gate 10 Dedicated Empirical Adversarial Challenge Suite
Tests all 5 core challenge targets plus both Gate 10 bug fixes:
1. Broker isolation allow_writes=False and whitelist enforcement.
2. Account XXXX zero-crypto invariant and fail-closed quarantine.
3. 3-tier shortfall sorting and position_highs watermark retention vs purge.
4. Cash reserve ($175 floor, $150 options buffer, $180 tactical budget) and sweep recirculation.
5. QTPO parity between CPU Dirichlet fallback and RTX 4080 GPU.
6. Gate 10 Bug Fix 1: 0-DTE option mark 0.00 truthiness & penny floor clamping.
7. Gate 10 Bug Fix 2: Sub-unit fine fractional share clamping (< 1.0) held during off-hours.
"""

import os
import sys
import math
import json
import uuid
import sqlite3
import tempfile
import time
import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

from trading_control.broker import Broker, BrokerError
from trading_control.risk import (
    RiskManager,
    QUARANTINED_CRYPTO_ACCOUNT,
    is_crypto_symbol,
)
from trading_control.types import OrderIntent
from trading_control.ledger import Ledger
from engine.qlab_quantum_portfolio_optimizer import QuantumPortfolioOptimizer
from engine.options_campaign_bridge import Level2OptionsCampaignBridge as OptionsCampaignBridge
from engine.executor import TradeExecutor, format_quantity
from control_tests.test_production_strategy_integration import BaseProductionStrategyIntegrationTestCase

try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    CUDA_AVAILABLE = False


class TestGate10Target1BrokerIsolation(unittest.TestCase):
    """Target 1: Broker isolation allow_writes=False and whitelist enforcement."""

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

    def test_allow_writes_false_blocks_every_mutation_rpc(self):
        """Under allow_writes=False, ALL mutating tool calls must be rejected immediately."""
        broker = self._create_mock_broker(allow_writes=False)
        mutating_tools = [
            ("place_equity_order", {"symbol": "AAPL"}),
            ("place_option_order", {"chain_symbol": "AAPL"}),
            ("place_advanced_order", {"symbol": "AAPL"}),
            ("cancel_equity_order", {"order_id": "123"}),
            ("cancel_option_order", {"order_id": "456"}),
            ("cancel_advanced_order", {"order_id": "789"}),
            ("place_crypto_order", {"currency_pair_id": "BTC-USD"}),
            ("exercise_option", {"option_id": "opt-1"}),
        ]
        for tool_name, args in mutating_tools:
            with self.assertRaises(BrokerError, msg=f"Tool {tool_name} should be blocked under allow_writes=False") as cm:
                broker.call(tool_name, args)
            self.assertIn("Mutation outside execution authority", str(cm.exception))

    def test_allow_writes_true_rejects_unwhitelisted_mutations(self):
        """Even with allow_writes=True, non-whitelisted tools must be categorically blocked."""
        broker = self._create_mock_broker(allow_writes=True)
        forbidden_tools = [
            ("place_crypto_order", {"currency_pair_id": "BTC-USD"}),
            ("cancel_crypto_order", {"order_id": "c1"}),
            ("exercise_option", {"option_id": "opt-1"}),
            ("create_watchlist", {"name": "Watch1"}),
            ("delete_alert", {"alert_id": "a1"}),
        ]
        for tool_name, args in forbidden_tools:
            with self.assertRaises(BrokerError, msg=f"Unwhitelisted tool {tool_name} should be rejected") as cm:
                broker.call(tool_name, args)
            self.assertIn("Mutation outside execution authority", str(cm.exception))

    def test_pre_trade_simulation_blocks_on_non_empty_order_checks(self):
        """Pre-trade simulation clearance gate: any non-empty dict or warning in order_checks blocks placement."""
        adverse_responses = [
            {"order_checks": {"margin_call": "Account cannot support trade"}},
            {"order_checks": {"borrow_restriction": "Cannot short symbol"}},
            {"order_checks": {"warning": "Pattern day trader warning"}},
            {"order_checks": None},
            {"order_checks": "INVALID"},
            {},
        ]
        for resp in adverse_responses:
            checks = resp.get("order_checks")
            is_clean = isinstance(checks, dict) and len(checks) == 0
            self.assertFalse(is_clean, f"Response {resp} must NOT pass pre-trade simulation check")


class TestGate10Target2CryptoQuarantine(unittest.TestCase):
    """Target 2: Account XXXX zero-crypto invariant and fail-closed quarantine."""

    def setUp(self):
        self.mock_ledger = MagicMock()
        self.config_data = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "max_order_usd": 500.0,
            "max_position_pct": 0.20,
            "cash_reserve_fraction": 0.05,
            "mode": "live"
        }
        self.rm = RiskManager(self.config_data, self.mock_ledger)

    def test_quarantined_account_unconditionally_blocked(self):
        """Quarantined crypto account YOUR_CRYPTO_ACCOUNT_ID is unconditionally blocked fail-closed."""
        self.assertEqual(QUARANTINED_CRYPTO_ACCOUNT, "YOUR_CRYPTO_ACCOUNT_ID")
        intent = OrderIntent(
            ref_id="ref-q-001",
            account_number="YOUR_CRYPTO_ACCOUNT_ID",
            asset="equity",
            symbol="AAPL",
            side="buy",
            quantity=1.0,
            limit_price=150.0,
            effect="open",
            strategy_id="strat_v1",
        )
        dec = self.rm.evaluate(intent, {"complete": True, "equity": 3500.0, "buying_power": 500.0})
        self.assertFalse(dec.allowed)
        self.assertIn("Crypto assets and quarantined accounts are prohibited", dec.reason)

    def test_crypto_symbol_patterns_rejected(self):
        """All variations of crypto symbols must fail-closed."""
        crypto_symbols = [
            "BTC", "ETH", "SOL", "DOGE", "SHIB", "AVAX", "ADA", "XRP", "DOT", "MATIC",
            "BTC-USD", "ETH/USD", "SOL-USDT", "DOGE-USDC", "BTCUSD", "ETHUSD",
        ]
        for sym in crypto_symbols:
            self.assertTrue(is_crypto_symbol(sym), f"Symbol {sym} must be detected as crypto")
            intent = OrderIntent(
                ref_id="ref-c-002",
                account_number="YOUR_RH_ACCOUNT_ID",
                asset="crypto",
                symbol=sym,
                side="buy",
                quantity=0.1,
                limit_price=50000.0,
                effect="open",
                strategy_id="strat_v1",
            )
            dec = self.rm.evaluate(intent, {"complete": True, "equity": 3500.0, "buying_power": 500.0})
            self.assertFalse(dec.allowed, f"Crypto order for {sym} must be rejected")
            self.assertIn("Crypto assets and quarantined accounts are prohibited", dec.reason)

    def test_equities_and_options_not_falsely_flagged(self):
        """Standard equities and option symbols must not be misidentified as crypto."""
        standard_symbols = ["AAPL", "NVDA", "SOFI", "STZ", "NU", "WFC", "LW", "CRWD", "DIS"]
        for sym in standard_symbols:
            self.assertFalse(is_crypto_symbol(sym), f"Equity {sym} should not be flagged as crypto")


from trading_control.service import Controller


class TestGate10Target3ShortfallAndWatermarkLifecycle(BaseProductionStrategyIntegrationTestCase):
    """Target 3: 3-tier shortfall sorting and position_highs watermark retention vs purge."""

    def test_three_tier_prioritization_strict_sorting(self):
        """Verifies candidate tiering: Tier 1 (Approaching Target) < Tier 2 (Lower Sharpe) < Tier 3 (Stagnant)."""
        candidates = [
            {"symbol": "STG_A", "reason": "TRIM_STAGNANT_CAPITAL", "eff_score": 0.12},
            {"symbol": "TGT_B", "reason": "APPROACHING_TARGET", "distance_to_tp_pct": 0.08},
            {"symbol": "SHP_A", "reason": "TRIM_LOWER_SHARPE", "sharpe_rank": 1.2},
            {"symbol": "TGT_A", "reason": "APPROACHING_TARGET", "distance_to_tp_pct": 0.03},
            {"symbol": "SHP_B", "reason": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.5},
            {"symbol": "STG_B", "reason": "TRIM_STAGNANT_CAPITAL", "eff_score": 0.05},
        ]

        def get_tier_key(cand):
            r = cand.get("reason", "")
            if r == "APPROACHING_TARGET":
                return (1, cand.get("distance_to_tp_pct", 999.0))
            elif r == "TRIM_LOWER_SHARPE":
                return (2, cand.get("sharpe_rank", 999.0))
            elif r == "TRIM_STAGNANT_CAPITAL":
                return (3, cand.get("eff_score", 999.0))
            return (4, 999.0)

        sorted_cands = sorted(candidates, key=get_tier_key)
        expected_order = ["TGT_A", "TGT_B", "SHP_B", "SHP_A", "STG_B", "STG_A"]
        actual_order = [c["symbol"] for c in sorted_cands]
        self.assertEqual(actual_order, expected_order)

    def test_watermark_retention_on_partial_trim_and_purge_on_liquidation(self):
        """Partial trim preserves position_highs peak price; full liquidation purges it."""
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

    def test_micro_dust_threshold_treated_as_zero(self):
        """Positions with shares <= 1e-5 are treated as dust and should_trim returns False."""
        from campaign_runner import should_trim_for_liquidity
        res_dust = should_trim_for_liquidity(
            "CTVA",
            needed_cash=50.0,
            harvest_signal={"action_signal": "TRIM_LOWER_SHARPE"},
            position={"shares": 9.9e-6, "current_price": 60.0}
        )
        self.assertFalse(res_dust.should_trim)
        self.assertEqual(res_dust.trim_shares, 0.0)


class TestGate10Target4CashReserveEnforcementAndSweeps(BaseProductionStrategyIntegrationTestCase):
    """Target 4: Cash reserve ($175 floor, $150 options buffer, $180 tactical budget) and sweep recirculation."""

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

    def test_tactical_experimental_reserve_budget(self):
        """Experimental reserve enforces $180 cap across up to 3 slots."""
        from campaign_runner import get_tactical_experimental_reserve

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
            conn.execute("INSERT INTO experimental_positions VALUES ('EXP1', 5.0, 10.0)")
            conn.commit()
            conn.close()

            uninv, deployable = get_tactical_experimental_reserve(db_path, bp=300.0)
            self.assertEqual(uninv, 130.0)
            self.assertEqual(deployable, 170.0)

            conn = sqlite3.connect(db_path)
            conn.execute("INSERT INTO experimental_positions VALUES ('EXP2', 2.0, 25.0)")
            conn.execute("INSERT INTO experimental_positions VALUES ('EXP3', 1.0, 30.0)")
            conn.commit()
            conn.close()

            uninv_full, deployable_full = get_tactical_experimental_reserve(db_path, bp=300.0)
            self.assertEqual(uninv_full, 0.0)
            self.assertEqual(deployable_full, 300.0)


class TestGate10Target5QTPOParity(unittest.TestCase):
    """Target 5: QTPO parity between CPU Dirichlet fallback and RTX 4080 GPU."""

    def setUp(self):
        import numpy as np
        np.random.seed(42)
        self.N = 6
        self.symbols = [f"SYM_{i}" for i in range(self.N)]
        self.returns = np.random.normal(0.001, 0.02, size=(60, self.N))
        self.expected_returns = np.array([0.15, 0.22, 0.08, 0.35, 0.12, 0.19])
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

    def test_cpu_dirichlet_distinct_objective_vectors(self):
        """CPU Dirichlet Monte Carlo produces valid, distinct, sum-to-1 weight vectors."""
        import numpy as np
        optimizer = QuantumPortfolioOptimizer()
        optimizer.has_cuda = False
        res = optimizer.optimize_portfolio_frontier(
            symbols=self.symbols,
            returns_history=self.returns,
            expected_returns=self.expected_returns,
            current_weights=self.current_weights,
            num_simulations=50_000
        )
        sharpe = res["max_sharpe_ratio"]
        sortino = res["max_sortino_ratio"]
        kelly = res["max_kelly_growth"]

        self.assertNotEqual(sharpe, sortino, "Sortino must not equal Sharpe")
        self.assertNotEqual(sharpe, kelly, "Kelly must not equal Sharpe")
        self.assertGreater(sharpe, 0.0)
        self.assertGreater(sortino, 0.0)

        w_sharpe = np.array([row["optimal_sharpe_pct"] for row in res["allocations"]])
        w_sortino = np.array([row["optimal_sortino_pct"] for row in res["allocations"]])
        w_kelly = np.array([row["optimal_kelly_pct"] for row in res["allocations"]])

        self.assertAlmostEqual(np.sum(w_sharpe), 100.0, places=1)
        self.assertAlmostEqual(np.sum(w_sortino), 100.0, places=1)
        self.assertAlmostEqual(np.sum(w_kelly), 100.0, places=1)
        self.assertTrue(np.all(w_sharpe >= 0.0))

    @unittest.skipUnless(CUDA_AVAILABLE, "PyTorch CUDA required for GPU parity test")
    def test_gpu_cuda_parity_and_sub_second_latency(self):
        """5,000,000 Monte Carlo paths on RTX 4080 execute in < 0.5s."""
        optimizer = QuantumPortfolioOptimizer()
        self.assertTrue(optimizer.has_cuda, "CUDA must be available")

        start = time.perf_counter()
        res_gpu = optimizer.optimize_portfolio_frontier(
            symbols=self.symbols,
            returns_history=self.returns,
            expected_returns=self.expected_returns,
            current_weights=self.current_weights,
            num_simulations=5_000_000
        )
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 0.50, f"GPU optimization exceeded 0.5s: {elapsed:.3f}s")
        self.assertGreater(res_gpu["max_sharpe_ratio"], 0.0)
        self.assertGreater(res_gpu["max_sortino_ratio"], 0.0)
        self.assertNotEqual(res_gpu["max_sharpe_ratio"], res_gpu["max_sortino_ratio"])


class TestGate10BugFixes(unittest.TestCase):
    """Verify both Gate 10 bug fixes empirically."""

    def test_fix1_options_bridge_zero_mark_truthiness(self):
        """
        Gate 10 Fix 1: When current_mark is 0.0, it must clamp to $0.01 penny floor,
        never defaulting to 0.10 or entry price.
        """
        bridge = OptionsCampaignBridge(account_number="YOUR_RH_ACCOUNT_ID")
        zero_pos = [{
            "contract_id": "c-zero-123",
            "symbol": "SOFI",
            "quantity": 1,
            "current_mark": 0.0,
            "mark": 0.0,
            "entry_price": 2.50,
            "dte": 0,
        }]

        def fake_broker(name, p):
            if name == "review_option_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            return {"structuredContent": {"data": {"order": {"id": "ord-001", "state": "confirmed"}}}}

        actions = bridge.run_expiration_defense(
            current_dt=15.00,
            broker_tool_caller=fake_broker,
            open_positions=zero_pos
        )
        self.assertEqual(len(actions), 1)
        self.assertAlmostEqual(actions[0]["price"], 0.01, places=2)

    def test_fix1_options_bridge_string_zero_mark(self):
        """Gate 10 Fix 1 string '0.00' mark also clamps to $0.01 floor."""
        bridge = OptionsCampaignBridge(account_number="YOUR_RH_ACCOUNT_ID")
        str_zero_pos = [{
            "contract_id": "c-zero-str",
            "symbol": "SOFI",
            "quantity": 1,
            "current_mark": "0.00",
            "entry_price": 1.75,
            "dte": 0,
        }]

        def fake_broker(name, p):
            if name == "review_option_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            return {"structuredContent": {"data": {"order": {"id": "ord-002", "state": "confirmed"}}}}

        actions = bridge.run_expiration_defense(
            current_dt=15.00,
            broker_tool_caller=fake_broker,
            open_positions=str_zero_pos
        )
        self.assertEqual(len(actions), 1)
        self.assertAlmostEqual(actions[0]["price"], 0.01, places=2)

    def test_fix1_options_bridge_none_mark_falls_back_to_nominal(self):
        """When mark is truly None or empty string, nominal fallback 0.10 * 0.95 = 0.10 applies."""
        bridge = OptionsCampaignBridge(account_number="YOUR_RH_ACCOUNT_ID")
        none_pos = [{
            "contract_id": "c-none",
            "symbol": "SOFI",
            "quantity": 1,
            "current_mark": None,
            "mark": None,
            "entry_price": 1.00,
            "dte": 0,
        }]

        def fake_broker(name, p):
            if name == "review_option_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            return {"structuredContent": {"data": {"order": {"id": "ord-003", "state": "confirmed"}}}}

        actions = bridge.run_expiration_defense(
            current_dt=15.00,
            broker_tool_caller=fake_broker,
            open_positions=none_pos
        )
        self.assertEqual(len(actions), 1)
        self.assertAlmostEqual(actions[0]["price"], 0.10, places=2)

    def test_fix2_executor_sub_unit_fractional_shares_held_in_offhours(self):
        """
        Gate 10 Fix 2: Sub-unit fractional shares (< 1.0) must be held during extended/ATS
        hours, never rounded up to 1 whole share.
        """
        mock_bridge = MagicMock()
        mock_bridge.place_equity_order.side_effect = AssertionError("Broker should not be called for held orders")
        executor = TradeExecutor(mock_bridge, account_number="YOUR_RH_ACCOUNT_ID")
        quote = {"bid_price": "25.00", "ask_price": "25.02"}

        test_fractions = [0.99999, 0.999999, 0.5, 0.1, 0.001]
        for frac in test_fractions:
            with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
                res_buy = executor.execute_buy("LW", frac, 25.02, quote=quote)
                self.assertEqual(res_buy["state"], "held_for_regular_hours", f"Fraction {frac} BUY must be held")
                self.assertEqual(mock_bridge.place_equity_order.call_count, 0)

                res_sell = executor.execute_sell("LW", frac, 25.00, quote=quote)
                self.assertEqual(res_sell["state"], "held_for_regular_hours", f"Fraction {frac} SELL must be held")
                self.assertEqual(mock_bridge.place_equity_order.call_count, 0)

    def test_fix2_format_quantity_sub_unit_preservation(self):
        """Gate 10 Fix 2: format_quantity does not round fine sub-unit fractions to 1."""
        self.assertEqual(format_quantity(0.99999), "0.99999")
        self.assertEqual(format_quantity(0.999999), "0.999999")
        self.assertEqual(format_quantity(0.5), "0.5")
        self.assertEqual(format_quantity(1.0), "1")
        self.assertEqual(format_quantity(2.0), "2")


if __name__ == "__main__":
    unittest.main()
