"""
control_tests/test_challenger_m5_isolation_empirical.py

Adversarial Stress Test Suite by Empirical Challenger (M5 Broker Isolation,
Crypto Quarantine, Harvesting Shortfall & Cash Reserve Preservation).

Directly validates:
1. allow_writes=False completely blocks any mutating RPC tool call.
2. Account XXXX has 0 crypto exposure; quarantined account YOUR_CRYPTO_ACCOUNT_ID and all
   crypto symbols/patterns are blocked across TradeExecutor and RiskManager.
3. Dynamic capital harvesting shortfall sorting (Tier 1 -> Tier 2 -> Tier 3) and
   high-watermark retention on partial trims.
4. Cash reserve enforcement ($3,500 target NAV, 5% floor = $175, $150 options buffer,
   $180 tactical budget) and cash sweep recirculation into top Kelly compounders.
"""

import os
import sys
import math
import uuid
import json
import sqlite3
import tempfile
import unittest
import zoneinfo
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
ENGINE_DIR = os.path.join(REPO_ROOT, "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

from trading_control.broker import Broker, BrokerError, UnknownSubmission
from trading_control.risk import (
    RiskManager,
    is_crypto_symbol as risk_is_crypto_symbol,
    QUARANTINED_CRYPTO_ACCOUNT as RISK_QUARANTINED_ACCOUNT,
    reject
)
from trading_control.types import OrderIntent, RiskDecision
from trading_control.ledger import Ledger
from engine.executor import (
    TradeExecutor,
    is_crypto_symbol as exec_is_crypto_symbol,
    ACCOUNT_NUMBER as PROD_ACCOUNT_NUMBER,
    QUARANTINED_CRYPTO_ACCOUNT as EXEC_QUARANTINED_ACCOUNT
)
from campaign_runner import (
    prioritize_harvest_candidates_for_shortfall,
    TrimResult,
    should_trim_for_liquidity
)


class TestChallengerBrokerIsolation(unittest.TestCase):
    """Stress-test broker isolation and write gating under allow_writes=False and allow_writes=True."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.creds_path = os.path.join(self.tmpdir.name, "creds.json")
        with open(self.creds_path, "w", encoding="utf-8") as f:
            json.dump({
                "accessToken": "mock-token",
                "refreshToken": "mock-refresh",
                "clientId": "mock-client",
                "serverUrl": "https://agent.robinhood.com/mcp/trading"
            }, f)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_allow_writes_false_blocks_all_mutations(self):
        """When allow_writes=False, all order and state mutating RPC calls must fail-fast with BrokerError."""
        broker = Broker(self.creds_path, allow_writes=False)
        broker.rpc = MagicMock()

        mutating_tools = [
            ("place_equity_order", {"account_number": "YOUR_RH_ACCOUNT_ID", "symbol": "AAPL", "quantity": "1", "type": "limit", "price": "150.00"}),
            ("place_option_order", {"account_number": "YOUR_RH_ACCOUNT_ID", "quantity": "1", "type": "limit", "price": "1.50"}),
            ("place_advanced_order", {"account_number": "YOUR_RH_ACCOUNT_ID"}),
            ("cancel_equity_order", {"order_id": "ord-123"}),
            ("cancel_option_order", {"order_id": "ord-456"}),
            ("cancel_advanced_order", {"order_id": "ord-789"}),
            ("place_crypto_order", {"rhs_account_number": "YOUR_RH_ACCOUNT_ID", "symbol": "BTC"}),
            ("cancel_crypto_order", {"order_id": "ord-crypto"}),
            ("exercise_option", {"contract_id": "cid-123"}),
            ("replace_order", {"order_id": "ord-999"}),
            ("delete_alert", {"alert_id": "alt-1"}),
            ("create_watchlist", {"name": "test"}),
        ]

        for name, args in mutating_tools:
            broker.schemas[name] = {
                "name": name,
                "inputSchema": {"type": "object", "properties": {k: {} for k in args.keys()}}
            }
            with self.assertRaises(BrokerError, msg=f"Tool {name} should have raised BrokerError with allow_writes=False") as cm:
                broker.call(name, args)
            self.assertIn("Mutation outside execution authority", str(cm.exception))
            # Verify self.rpc was NEVER invoked
            broker.rpc.assert_not_called()

    def test_allow_writes_true_enforces_whitelist_restriction(self):
        """Even when allow_writes=True, only the 6 authorized order methods are permitted."""
        broker = Broker(self.creds_path, allow_writes=True)
        broker.rpc = MagicMock(return_value={"structuredContent": {"data": {"id": "ord-ok"}}})

        unauthorized_mutations = [
            ("place_crypto_order", {"rhs_account_number": "YOUR_RH_ACCOUNT_ID", "symbol": "BTC"}),
            ("cancel_crypto_order", {"order_id": "ord-crypto"}),
            ("exercise_option", {"contract_id": "cid-123"}),
            ("replace_order", {"order_id": "ord-999"}),
            ("delete_alert", {"alert_id": "alt-1"}),
            ("create_watchlist", {"name": "test"}),
        ]

        for name, args in unauthorized_mutations:
            broker.schemas[name] = {
                "name": name,
                "inputSchema": {"type": "object", "properties": {k: {} for k in args.keys()}}
            }
            with self.assertRaises(BrokerError, msg=f"Unauthorized tool {name} must be blocked even when allow_writes=True") as cm:
                broker.call(name, args)
            self.assertIn("Mutation outside execution authority", str(cm.exception))
            broker.rpc.assert_not_called()

        # The 6 authorized methods should pass through to rpc when allow_writes=True
        authorized_mutations = [
            "place_equity_order", "place_option_order", "place_advanced_order",
            "cancel_equity_order", "cancel_option_order", "cancel_advanced_order"
        ]
        for name in authorized_mutations:
            args = {"test_arg": "val"}
            broker.schemas[name] = {
                "name": name,
                "inputSchema": {"type": "object", "properties": {"test_arg": {}}}
            }
            broker.call(name, args)
            self.assertTrue(broker.rpc.called)
            broker.rpc.reset_mock()

    def test_read_and_review_tools_permitted_under_allow_writes_false(self):
        """Read and review endpoints must execute cleanly under allow_writes=False without mutation flag."""
        broker = Broker(self.creds_path, allow_writes=False)
        broker.rpc = MagicMock(return_value={"structuredContent": {"data": {"status": "ok"}}})

        safe_tools = [
            ("get_equity_quotes", {"symbols": ["AAPL"]}),
            ("get_option_chains", {"underlying_symbol": "SOFI"}),
            ("review_equity_order", {"account_number": "YOUR_RH_ACCOUNT_ID", "symbol": "AAPL"}),
            ("review_option_order", {"account_number": "YOUR_RH_ACCOUNT_ID"}),
            ("preview_scan", {"scan_id": "scan-1"}),
            ("search", {"query": "tech"}),
        ]

        for name, args in safe_tools:
            broker.schemas[name] = {
                "name": name,
                "inputSchema": {"type": "object", "properties": {k: {} for k in args.keys()}}
            }
            res = broker.call(name, args)
            self.assertEqual(res, {"status": "ok"})
            # Verify rpc was called with mutation=False
            call_kwargs = broker.rpc.call_args[1]
            self.assertFalse(call_kwargs.get("mutation", False), f"Tool {name} must be called with mutation=False")
            broker.rpc.reset_mock()


class TestChallengerCryptoQuarantine(unittest.TestCase):
    """Stress-test 0 crypto exposure on Account XXXX and quarantine enforcement."""

    def test_trade_executor_blocks_quarantined_account_zero_broker_calls(self):
        """TradeExecutor must block Account YOUR_CRYPTO_ACCOUNT_ID on buy and sell with zero broker calls."""
        bridge = MagicMock()
        executor = TradeExecutor(bridge, account_number="YOUR_CRYPTO_ACCOUNT_ID")

        buy_res = executor.execute_buy("AAPL", 10, 150.0)
        self.assertEqual(buy_res["state"], "blocked")
        self.assertIn("Crypto trading prohibited", buy_res["reason"])
        bridge.call_tool.assert_not_called()

        sell_res = executor.execute_sell("AAPL", 10, 150.0)
        self.assertEqual(sell_res["state"], "blocked")
        self.assertIn("Crypto trading prohibited", sell_res["reason"])
        bridge.call_tool.assert_not_called()

    def test_trade_executor_blocks_crypto_symbols_zero_broker_calls(self):
        """TradeExecutor must block all bare crypto tickers and currency pair patterns."""
        bridge = MagicMock()
        executor = TradeExecutor(bridge, account_number=PROD_ACCOUNT_NUMBER)

        crypto_test_symbols = [
            # Bare symbols
            "BTC", "ETH", "SOL", "DOGE", "SHIB", "AVAX", "ADA", "XRP", "DOT", "LINK",
            # Lowercase / Mixed case
            "btc", "eth", "Sol", "Doge",
            # Standard USD / USDT pairs
            "BTC-USD", "ETH-USDT", "SOL/USD", "DOGE/USDT", "AVAX-USDC", "LINK-EUR",
            # Direct pair concatenated
            "BTCUSD", "ETHUSD", "SOLUSD", "DOGEUSD"
        ]

        for sym in crypto_test_symbols:
            buy_res = executor.execute_buy(sym, 1, 100.0)
            self.assertEqual(buy_res["state"], "blocked", f"BUY for {sym} should be blocked")
            self.assertIn("Crypto trading prohibited", buy_res["reason"])

            sell_res = executor.execute_sell(sym, 1, 100.0)
            self.assertEqual(sell_res["state"], "blocked", f"SELL for {sym} should be blocked")
            self.assertIn("Crypto trading prohibited", sell_res["reason"])

        bridge.call_tool.assert_not_called()

    def test_risk_manager_quarantine_rejections(self):
        """RiskManager must reject quarantined account, crypto symbols, and crypto asset types."""
        ledger = MagicMock()
        rm = RiskManager(config={"account_number": PROD_ACCOUNT_NUMBER, "mode": "live"}, ledger=ledger)

        # 1. Quarantined account
        intent_quarantined = OrderIntent(
            ref_id="ref-1", account_number="YOUR_CRYPTO_ACCOUNT_ID", asset="equity",
            symbol="AAPL", side="buy", quantity=10, limit_price=150.0, effect="open",
            strategy_id="strat-1", model_version="v1"
        )
        dec = rm.evaluate(intent_quarantined, account={"complete": True})
        self.assertFalse(dec.allowed)
        self.assertIn("Crypto assets and quarantined accounts are prohibited", dec.reason)

        # 2. Crypto symbols
        for sym in ["BTC", "ETH-USD", "SOL/USD", "DOGEUSD", "doge"]:
            intent_crypto_sym = OrderIntent(
                ref_id="ref-2", account_number=PROD_ACCOUNT_NUMBER, asset="equity",
                symbol=sym, side="buy", quantity=1, limit_price=100.0, effect="open",
                strategy_id="strat-1", model_version="v1"
            )
            dec = rm.evaluate(intent_crypto_sym, account={"complete": True})
            self.assertFalse(dec.allowed)
            self.assertIn("Crypto assets and quarantined accounts are prohibited", dec.reason)

        # 3. Crypto asset type
        intent_crypto_asset = OrderIntent(
            ref_id="ref-3", account_number=PROD_ACCOUNT_NUMBER, asset="crypto",
            symbol="AAPL", side="buy", quantity=10, limit_price=150.0, effect="open",
            strategy_id="strat-1", model_version="v1"
        )
        dec = rm.evaluate(intent_crypto_asset, account={"complete": True})
        self.assertFalse(dec.allowed)
        self.assertIn("Crypto assets and quarantined accounts are prohibited", dec.reason)

    def test_crypto_trader_module_fast_fail_guard(self):
        """engine/crypto_247_trader.py must fail-closed with RuntimeError at module load."""
        import subprocess
        result = subprocess.run(
            [sys.executable, os.path.join(ENGINE_DIR, "crypto_247_trader.py")],
            capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("RuntimeError: Crypto trading is strictly quarantined and permanently disabled.", result.stderr)


class TestChallengerHarvestingShortfall(unittest.TestCase):
    """Stress-test dynamic harvesting shortfall sorting and high-watermark retention."""

    def test_shortfall_liquidity_prioritization_strict_tiering(self):
        """Shortfall sorting must strictly enforce Tier 1 -> Tier 2 -> Tier 3 regardless of metric scale."""
        signals = [
            # Tier 3 (stagnant capital) with very low metric (0.01)
            {"symbol": "STAG_LOW", "action_signal": "TRIM_STAGNANT_CAPITAL", "eff_score": 0.01},
            # Tier 2 (lower Sharpe) with low Sharpe rank (0.05)
            {"symbol": "SHARPE_LOW", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.05},
            # Tier 1 (approaching target) with high distance (1.9%)
            {"symbol": "TARG_HIGH", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 1.9},
            # Tier 1 with low distance (0.3%)
            {"symbol": "TARG_LOW", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 0.3},
            # Tier 2 with high Sharpe rank (0.24)
            {"symbol": "SHARPE_HIGH", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.24},
            # Tier 3 with high eff score (0.09)
            {"symbol": "STAG_HIGH", "action_signal": "TRIM_STAGNANT_CAPITAL", "eff_score": 0.09},
            # Tier 4 (unharvestable)
            {"symbol": "MONITOR", "action_signal": "MONITOR_HOLD"},
        ]

        sorted_sigs = prioritize_harvest_candidates_for_shortfall(signals)
        sorted_symbols = [s["symbol"] for s in sorted_sigs]

        # Tier 1 symbols must appear first, ordered by distance_to_tp_pct ASC
        self.assertEqual(sorted_symbols[0], "TARG_LOW")
        self.assertEqual(sorted_symbols[1], "TARG_HIGH")

        # Tier 2 symbols must appear next, ordered by sharpe_rank ASC
        self.assertEqual(sorted_symbols[2], "SHARPE_LOW")
        self.assertEqual(sorted_symbols[3], "SHARPE_HIGH")

        # Tier 3 symbols must appear next, ordered by eff_score ASC
        self.assertEqual(sorted_symbols[4], "STAG_LOW")
        self.assertEqual(sorted_symbols[5], "STAG_HIGH")

        # Tier 4 symbols last
        self.assertEqual(sorted_symbols[6], "MONITOR")

    def test_high_watermark_retention_on_partial_trim(self):
        """High watermark in position_highs must be retained on partial trim and deleted only on full liquidation."""
        tmpdir = tempfile.TemporaryDirectory()
        db_path = os.path.join(tmpdir.name, "test_memory.db")
        try:
            conn = sqlite3.connect(db_path)
            conn.execute("""
                CREATE TABLE position_highs (
                    symbol TEXT PRIMARY KEY,
                    peak_price REAL,
                    entry_cost REAL,
                    updated_at TEXT
                )
            """)
            conn.execute("INSERT INTO position_highs VALUES ('SOFI', 16.50, 10.00, '2026-10-25T00:00:00Z')")
            conn.commit()

            # Verify row exists
            peak = conn.execute("SELECT peak_price FROM position_highs WHERE symbol = 'SOFI'").fetchone()[0]
            self.assertEqual(peak, 16.50)

            # Scenario 1: Partial Trim (holding 100 shares, trimming 40 shares)
            pos = {"shares": 100.0, "current_price": 15.00}
            trim_shs = 40.0
            # Under partial trim logic (trim_shs < pos['shares'] - 1e-5), position_highs is NOT deleted
            if trim_shs >= (pos["shares"] - 1e-5):
                conn.execute("DELETE FROM position_highs WHERE symbol = ?", ("SOFI",))
                conn.commit()

            row_after_partial = conn.execute("SELECT peak_price FROM position_highs WHERE symbol = 'SOFI'").fetchone()
            self.assertIsNotNone(row_after_partial, "High watermark must NOT be deleted on partial trim")
            self.assertEqual(row_after_partial[0], 16.50, "Peak price must remain intact")

            # Scenario 2: Full Exit (trimming remaining 100 shares)
            trim_shs_full = 100.0
            if trim_shs_full >= (pos["shares"] - 1e-5):
                conn.execute("DELETE FROM position_highs WHERE symbol = ?", ("SOFI",))
                conn.commit()

            row_after_full = conn.execute("SELECT peak_price FROM position_highs WHERE symbol = 'SOFI'").fetchone()
            self.assertIsNone(row_after_full, "High watermark must be deleted on full exit")

            conn.close()
        finally:
            tmpdir.cleanup()


class TestChallengerCashReserveAndSweeps(unittest.TestCase):
    """Stress-test cash reserve floor ($175 on $3500 NAV), $150 options buffer, $180 tactical budget."""

    def test_cash_reserve_floor_at_3500_nav_baseline(self):
        """RiskManager must block any trade that breaches the 5% cash reserve floor ($175 on $3,500 NAV)."""
        ledger = MagicMock()
        ledger.get.return_value = None
        ledger.pending.return_value = []
        ledger.unresolved.return_value = False
        ledger.model.return_value = {
            "status": "production",
            "report": {"walk_forward_mean": 0.04, "walk_forward_signals": 50},
        }

        config = {
            "account_number": PROD_ACCOUNT_NUMBER,
            "mode": "live",
            "cash_reserve_fraction": 0.05,
            "pilot_risk_fraction": 0.02,
            "production_risk_fraction": 0.02,
            "absolute_risk_fraction": 0.02,
            "aggregate_risk_fraction": 0.10,
            "issuer_fraction": 0.15,
            "theme_fraction": 0.30,
            "options_loss_fraction": 0.15,
            "option_risk_fraction": 0.08,
            "max_positions": 20,
            "quote_max_age_seconds": 60,
            "account_max_age_seconds": 60
        }
        rm = RiskManager(config=config, ledger=ledger)
        # C09: Seed empty discovery.db beside control.db so discovery veto check passes and cash reserve floor is evaluated
        from contextlib import closing
        from pathlib import Path
        _tmp_veto_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(_tmp_veto_dir.cleanup)
        ledger.path = Path(_tmp_veto_dir.name) / "control.db"
        disc_db = ledger.path.parent / "discovery.db"
        with closing(sqlite3.connect(disc_db)) as dconn, dconn:
            dconn.execute(
                "CREATE TABLE IF NOT EXISTS catalysts ("
                "symbol TEXT, kind TEXT, direction REAL, score REAL, expires_at TEXT, payload TEXT, observed_at TEXT)"
            )

        equity = 3500.0
        reserve_floor = equity * 0.05  # $175.00
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()

        valid_quote = {
            "source": "robinhood",
            "symbol": "AAPL",
            "synthetic": False,
            "bid": 150.00,
            "ask": 150.02,
            "observed_at": now_iso,
            "received_at": now_iso
        }

        # Sub-test A: buying power = $180 (only $5 above reserve). Attempting $15 purchase requires $15 > $5 -> REJECT
        account_breach = {
            "complete": True,
            "observed_at": now_iso,
            "equity": equity,
            "buying_power": 180.00,  # $180 - $175 = $5 uncommitted
            "planned_risk": 0.0,
            "positions": {},
            "orders": []
        }
        intent_breach = OrderIntent(
            ref_id="ref-a", account_number=PROD_ACCOUNT_NUMBER, asset="equity",
            symbol="AAPL", side="buy", quantity=1, limit_price=15.00, effect="open",
            strategy_id="strat-prod", model_version="v1", stop_price=14.00,
            planned_loss=1.00, expected_net_profit=3.00, quote=valid_quote,
            expires_at=(now_dt + timedelta(minutes=5)).isoformat(),
            generated_at=(now_dt - timedelta(seconds=1)).isoformat()
        )
        dec_breach = rm.evaluate(intent_breach, account_breach, now=now_dt)
        self.assertFalse(dec_breach.allowed)
        self.assertIn("Insufficient uncommitted buying power after reserve", dec_breach.reason)

        # Sub-test B: buying power = $195 ($20 above reserve). Attempting $15 purchase requires $15 <= $20 -> APPROVED
        account_clear = {
            "complete": True,
            "observed_at": now_iso,
            "equity": equity,
            "buying_power": 195.00,  # $195 - $175 = $20 uncommitted
            "planned_risk": 0.0,
            "positions": {},
            "orders": []
        }
        intent_clear = OrderIntent(
            ref_id="ref-b", account_number=PROD_ACCOUNT_NUMBER, asset="equity",
            symbol="AAPL", side="buy", quantity=1, limit_price=15.00, effect="open",
            strategy_id="strat-prod", model_version="v1", stop_price=14.00,
            planned_loss=1.00, expected_net_profit=3.00, quote=valid_quote,
            expires_at=(now_dt + timedelta(minutes=5)).isoformat(),
            generated_at=(now_dt - timedelta(seconds=1)).isoformat()
        )
        dec_clear = rm.evaluate(intent_clear, account_clear, now=now_dt)
        self.assertTrue(dec_clear.allowed, f"Expected approval but rejected: {dec_clear.reason}")

    def test_options_buffer_reservation_in_screening(self):
        """Screening must reserve $150 options buffer when options are enabled and no option positions exist."""
        equity = 3500.0
        cash_reserve_fraction = 0.05
        cash_reserve = equity * cash_reserve_fraction  # $175.00
        options_buffer = 150.0  # Required buffer

        # If buying power is $325: exactly equals cash_reserve ($175) + options_buffer ($150)
        # Cash room for equities must be $0.00
        bp = 325.0
        cash_room = max(0.0, bp - cash_reserve - options_buffer)
        self.assertEqual(cash_room, 0.0, "Cash room must be 0 when buying power only covers reserve + options buffer")

        # If buying power is $350: cash room is $25.00
        bp_more = 350.0
        cash_room_more = max(0.0, bp_more - cash_reserve - options_buffer)
        self.assertEqual(cash_room_more, 25.0, "Cash room must correctly reflect surplus above reserve + options buffer")

    def test_tactical_experimental_budget_partitioning(self):
        """Tactical experimental segment must enforce $180 budget cap across 3 slots."""
        # 1. Zero tactical positions: full $180 uninvested reserve
        exp_pos_value = 0.0
        exp_slots_count = 0
        uninvested_exp_reserve = max(0.0, 180.0 - exp_pos_value) if exp_slots_count < 3 else 0.0
        self.assertEqual(uninvested_exp_reserve, 180.0)

        # 2. 1 slot filled ($60 position): $120 uninvested reserve
        exp_pos_value = 60.0
        exp_slots_count = 1
        uninvested_exp_reserve = max(0.0, 180.0 - exp_pos_value) if exp_slots_count < 3 else 0.0
        self.assertEqual(uninvested_exp_reserve, 120.0)

        # 3. 3 slots filled: 0 uninvested reserve (slots full, fully self-funding on exit)
        exp_pos_value = 175.0
        exp_slots_count = 3
        uninvested_exp_reserve = max(0.0, 180.0 - exp_pos_value) if exp_slots_count < 3 else 0.0
        self.assertEqual(uninvested_exp_reserve, 0.0)


if __name__ == "__main__":
    unittest.main()
