"""
control_tests/test_challenger_m4_cross_isolation.py
Empirical Challenger Test Suite for Milestone 4: Cross-Asset Anti-Churn and Broker Write Isolation.
Author: challenger_m4_gate6_isolation
Mission:
  1. Empirically verify 24-hour anti-churn cross-engine enforcement across core equity trades,
     experimental tactical trades, and Level 2 cash-backed options trades.
  2. Empirically verify zero real broker writes or order placements during regression, simulation,
     and candidate screening cycles.
"""

import gc
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import campaign_runner
import options_live_runner
from engine.weekend_historical_regression import (
    DEFAULT_STRATEGY_EQUITIES,
    DEFAULT_STRATEGY_OPTIONS,
    WeekendHistoricalRegressionEngine,
    ensure_regression_table_exists,
)
from trading_control.broker import Broker, BrokerError
from trading_control.ledger import Ledger
from trading_control.service import Controller


class BaseCrossIsolationTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_path = Path(self.tmp_dir.name)
        self.db_dir = self.tmp_path / "database"
        self.ctrl_dir = self.tmp_path / "trading_control"
        self.logs_dir = self.tmp_path / "logs"
        self.res_dir = self.db_dir / "research"
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.ctrl_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.res_dir.mkdir(parents=True, exist_ok=True)

        orig_config = REPO_ROOT / "trading_control" / "config.json"
        if orig_config.exists():
            cfg_d = json.loads(orig_config.read_text(encoding="utf-8-sig"))
            cfg_d["options_centric_mode"] = False
            cfg_d["equity_entries_enabled"] = True
            cfg_d["equity_unwind_mode"] = "none"
            cfg_d["equity_unwind_enabled"] = False
            (self.ctrl_dir / "config.json").write_text(json.dumps(cfg_d), encoding="utf-8")
        else:
            (self.ctrl_dir / "config.json").write_text(json.dumps({
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "mode": "live",
                "extended_hours_enabled": True,
                "options_trading_enabled": True,
                "requests_per_second": 2,
                "quote_max_age_seconds": 10,
                "models": {
                    "momentum_baseline": {
                        "model_path": "database/research/baseline_candidate.json",
                        "stop_fraction": 0.07
                    }
                },
                "symbols": ["SOFI", "NVDA", "CRWD", "APLD", "PLTR"]
            }))

        orig_model = REPO_ROOT / "database" / "research" / "baseline_candidate.json"
        if orig_model.exists():
            shutil.copy2(orig_model, self.res_dir / "baseline_candidate.json")
        else:
            (self.res_dir / "baseline_candidate.json").write_text(json.dumps({
                "version": "v1",
                "weights": [0.1, 0.1, 0.1],
                "mean": [0, 0, 0],
                "scale": [1, 1, 1],
                "intercept": 0.0
            }))

        self.tm_db_path = self.db_dir / "trading_memory.db"
        self.ctrl_db_path = self.db_dir / "control.db"
        self.disc_db_path = self.db_dir / "discovery.db"
        self.sed_db_path = self.tmp_path / "sediment_ledger.db"

        self._init_trading_memory_db()
        self._init_control_db()
        self._init_discovery_db()

        # Register model in ledger
        l = Ledger(str(self.ctrl_db_path))
        try:
            m_ver = json.loads((self.res_dir / "baseline_candidate.json").read_text()).get("version", "v1")
            l.register_model(m_ver, "production", {
                "conditional_net_return_by_symbol": {
                    "SOFI": 0.05, "NVDA": 0.05, "CRWD": 0.05, "APLD": 0.05, "PLTR": 0.05
                }
            })
        except Exception:
            pass

        # Patch options_live_runner and campaign_runner DB_PATH
        self.orig_options_db = options_live_runner.DB_PATH
        self.orig_campaign_db = campaign_runner.DB_PATH
        options_live_runner.DB_PATH = str(self.tm_db_path)
        campaign_runner.DB_PATH = str(self.tm_db_path)

    def tearDown(self):
        options_live_runner.DB_PATH = self.orig_options_db
        campaign_runner.DB_PATH = self.orig_campaign_db
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def _init_trading_memory_db(self):
        with sqlite3.connect(self.tm_db_path) as conn:
            ensure_regression_table_exists(conn)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    shares REAL,
                    price REAL,
                    created_at TEXT NOT NULL,
                    last_trade_time TEXT
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experimental_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    shares REAL,
                    price REAL,
                    created_at TEXT NOT NULL,
                    closed_at TEXT
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS options_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT,
                    position_effect TEXT,
                    contracts INTEGER,
                    price REAL,
                    created_at TEXT NOT NULL,
                    closed_at TEXT
                );
            """)
            conn.commit()

    def _init_control_db(self):
        with sqlite3.connect(self.ctrl_db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS intents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ref_id TEXT UNIQUE,
                    payload TEXT NOT NULL,
                    state TEXT NOT NULL,
                    broker_id TEXT,
                    cash REAL,
                    risk REAL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS state (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
            """)
            conn.commit()

    def _init_discovery_db(self):
        with sqlite3.connect(self.disc_db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS catalysts (
                    id TEXT PRIMARY KEY,
                    symbol TEXT,
                    kind TEXT,
                    direction REAL,
                    score REAL,
                    payload TEXT,
                    metadata_json TEXT,
                    observed_at TEXT,
                    expires_at TEXT
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS bars (
                    symbol TEXT,
                    as_of TEXT,
                    close REAL,
                    volume REAL,
                    inserted_at TEXT
                );
            """)
            conn.commit()


    def _create_mock_broker(self):
        mock_broker = MagicMock()
        mock_broker.allow_writes = False
        def mock_call(tool_name, args):
            if tool_name == "get_equity_quotes":
                now_iso = datetime.now(timezone.utc).isoformat()
                syms = args.get("symbols", [])
                return {
                    "results": [
                        {
                            "symbol": s,
                            "last_trade_price": "100.00",
                            "bid_price": "99.98",
                            "ask_price": "100.02",
                            "updated_at": now_iso,
                        }
                        for s in syms
                    ]
                }
            return {}
        mock_broker.call.side_effect = mock_call
        return mock_broker


class TestCrossAssetAntiChurnIsolation(BaseCrossIsolationTestCase):
    """
    Empirical validation of 24-hour anti-churn cooldowns across all asset classes:
    - Equity trades in `trades`
    - Tactical experimental trades in `experimental_trades`
    - Options trades in `options_trades`
    """

    def test_options_live_runner_blocks_symbol_sold_in_core_trades(self):
        """Core equity sell within 24h must block options re-entry for that symbol."""
        now_dt = datetime.now(timezone.utc)
        sold_time = (now_dt - timedelta(hours=3)).isoformat()
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute(
                "INSERT INTO trades (symbol, side, shares, price, created_at, last_trade_time) VALUES (?, 'sell', 10, 100.0, ?, ?)",
                ("SOFI", sold_time, sold_time)
            )
            conn.commit()

        churn = options_live_runner.get_24h_churn_symbols(self.tm_db_path, cutoff_hours=24)
        self.assertIn("SOFI", churn, "Core equity sell within 24h must appear in options churn_symbols!")

    def test_options_live_runner_blocks_symbol_sold_in_experimental_trades(self):
        """Tactical experimental sell within 24h must block options re-entry."""
        now_dt = datetime.now(timezone.utc)
        sold_time = (now_dt - timedelta(hours=6)).isoformat()
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute(
                "INSERT INTO experimental_trades (symbol, side, shares, price, created_at, closed_at) VALUES (?, 'sell', 5, 50.0, ?, ?)",
                ("PLTR", sold_time, sold_time)
            )
            conn.commit()

        churn = options_live_runner.get_24h_churn_symbols(self.tm_db_path, cutoff_hours=24)
        self.assertIn("PLTR", churn, "Experimental tactical sell within 24h must appear in options churn_symbols!")

    def test_options_live_runner_blocks_symbol_closed_in_options_trades(self):
        """Closed options position within 24h must block options re-entry."""
        now_dt = datetime.now(timezone.utc)
        closed_time = (now_dt - timedelta(hours=1)).isoformat()
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute(
                "INSERT INTO options_trades (symbol, side, position_effect, contracts, price, created_at, closed_at) VALUES (?, 'sell', 'close', 1, 2.5, ?, ?)",
                ("CRWD", closed_time, closed_time)
            )
            conn.commit()

        churn = options_live_runner.get_24h_churn_symbols(self.tm_db_path, cutoff_hours=24)
        self.assertIn("CRWD", churn, "Closed option position within 24h must appear in options churn_symbols!")

    def test_options_live_runner_allows_symbol_sold_older_than_24h(self):
        """Trades older than 24 hours must NOT trigger anti-churn cooldown."""
        now_dt = datetime.now(timezone.utc)
        old_time = (now_dt - timedelta(hours=25)).isoformat()
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute(
                "INSERT INTO trades (symbol, side, shares, price, created_at, last_trade_time) VALUES (?, 'sell', 10, 100.0, ?, ?)",
                ("NVDA", old_time, old_time)
            )
            conn.commit()

        churn = options_live_runner.get_24h_churn_symbols(self.tm_db_path, cutoff_hours=24)
        self.assertNotIn("NVDA", churn, "Trade older than 24h must not be in churn_symbols!")

    def test_controller_screening_blocks_symbol_closed_in_options_trades(self):
        """Closed options position in options_trades within 24h must block equity screening re-entry."""
        now_dt = datetime.now(timezone.utc)
        closed_time = (now_dt - timedelta(hours=4)).isoformat()
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute(
                "INSERT INTO options_trades (symbol, side, position_effect, contracts, price, created_at, closed_at) VALUES (?, 'sell', 'close', 2, 3.0, ?, ?)",
                ("SOFI", closed_time, closed_time)
            )
            conn.commit()

        mock_broker = self._create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        account = {"positions": {}, "orders": [], "quotes": {}, "option_positions": {}}
        ctrl.ledger.set("momentum_features", {
            "SOFI": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()},
            "APLD": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()},
        })

        evaluated = []
        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d")}
        with patch("trading_control.service.market_session", return_value=session), \
             patch("trading_control.service.predict", return_value=0.60), \
             patch.object(ctrl, "compute_bayesian_kelly_posterior", side_effect=lambda sym, *a, **kw: evaluated.append(sym) or 0.70):
            ctrl.screen_entries(account)

        self.assertNotIn("SOFI", evaluated, "Symbol closed in options within 24h must be blocked from equity entry!")
        self.assertIn("APLD", evaluated, "Untraded symbol must be evaluated!")

    def test_controller_screening_blocks_symbol_sold_in_experimental_trades(self):
        """Experimental trade sell within 24h must block equity screening re-entry."""
        now_dt = datetime.now(timezone.utc)
        sold_time = (now_dt - timedelta(hours=2)).isoformat()
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute(
                "INSERT INTO experimental_trades (symbol, side, shares, price, created_at, closed_at) VALUES (?, 'sell', 5, 20.0, ?, ?)",
                ("PLTR", sold_time, sold_time)
            )
            conn.commit()

        mock_broker = self._create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        account = {"positions": {}, "orders": [], "quotes": {}, "option_positions": {}}
        ctrl.ledger.set("momentum_features", {
            "PLTR": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()},
            "NVDA": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()},
        })

        evaluated = []
        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d")}
        with patch("trading_control.service.market_session", return_value=session), \
             patch("trading_control.service.predict", return_value=0.60), \
             patch.object(ctrl, "compute_bayesian_kelly_posterior", side_effect=lambda sym, *a, **kw: evaluated.append(sym) or 0.70):
            ctrl.screen_entries(account)

        self.assertNotIn("PLTR", evaluated, "Symbol sold in experimental within 24h must be blocked from equity entry!")
        self.assertIn("NVDA", evaluated, "Untraded symbol must be evaluated!")


class TestBrokerIsolationDuringScreeningAndSimulation(BaseCrossIsolationTestCase):
    """
    Empirical validation that zero real broker writes or order placements occur during:
    - Equity entry screening
    - Options candidate ranking and catalyst filtering
    - Historical regression parameter search
    """

    def _create_mock_broker(self):
        mock_broker = MagicMock()
        mock_broker.allow_writes = False
        def mock_call(tool_name, args):
            if tool_name == "get_equity_quotes":
                now_iso = datetime.now(timezone.utc).isoformat()
                syms = args.get("symbols", [])
                return {
                    "results": [
                        {
                            "symbol": s,
                            "last_trade_price": "100.00",
                            "bid_price": "99.98",
                            "ask_price": "100.02",
                            "updated_at": now_iso,
                        }
                        for s in syms
                    ]
                }
            return {}
        mock_broker.call.side_effect = mock_call
        return mock_broker

    def test_zero_broker_order_calls_during_controller_screening(self):
        """Controller.screen_entries must make ZERO order placement or broker mutation calls."""
        now_dt = datetime.now(timezone.utc)
        mock_broker = self._create_mock_broker()

        # Forbidden order mutation methods
        forbidden_methods = [
            "place_order", "place_equity_order", "place_option_order", "place_advanced_order",
            "cancel_order", "cancel_equity_order", "cancel_option_order",
            "execute_order", "submit_order"
        ]
        for m in forbidden_methods:
            setattr(mock_broker, m, MagicMock())

        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)
        account = {"positions": {}, "orders": [], "quotes": {}, "option_positions": {}}
        ctrl.ledger.set("momentum_features", {
            "SOFI": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()},
            "NVDA": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()},
        })

        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d")}
        with patch("trading_control.service.market_session", return_value=session), \
             patch("trading_control.service.predict", return_value=0.60):
            proposals = ctrl.screen_entries(account)

        # Verify zero calls to forbidden methods
        for m in forbidden_methods:
            func = getattr(mock_broker, m)
            self.assertEqual(func.call_count, 0, f"Method {m} was unexpectedly called during screening!")

        # Verify broker.call was only called for safe read methods (e.g. get_equity_quotes)
        for call_arg in mock_broker.call.call_args_list:
            called_tool = call_arg[0][0]
            self.assertTrue(called_tool.startswith("get_") or called_tool.startswith("review_"),
                            f"Unexpected tool {called_tool} called during screening!")

    def test_broker_call_mutation_raises_when_allow_writes_false(self):
        """A Broker instance with allow_writes=False must reject any mutation tool call."""
        creds_file = self.tmp_path / "test_creds.json"
        creds_file.write_text(json.dumps({
            "clientId": "test_client",
            "accessToken": "test_token",
            "refreshToken": "test_refresh"
        }))
        ro_broker = Broker(credentials=creds_file, allow_writes=False)
        ro_broker.schemas = {
            "place_equity_order": {
                "annotations": {"readOnlyHint": False},
                "inputSchema": {"properties": {"symbol": {"type": "string"}}}
            },
            "place_option_order": {
                "annotations": {"readOnlyHint": False},
                "inputSchema": {"properties": {"contract_id": {"type": "string"}}}
            },
            "get_equity_quotes": {
                "annotations": {"readOnlyHint": True},
                "inputSchema": {"properties": {"symbols": {"type": "array"}}}
            }
        }

        # Mutations must raise BrokerError
        with self.assertRaises(BrokerError) as ctx:
            ro_broker.call("place_equity_order", {"symbol": "SOFI"})
        self.assertIn("Mutation outside execution authority", str(ctx.exception))

        with self.assertRaises(BrokerError) as ctx:
            ro_broker.call("place_option_order", {"contract_id": "test-cid"})
        self.assertIn("Mutation outside execution authority", str(ctx.exception))

    def test_zero_broker_calls_during_grid_search_and_calibration(self):
        """WeekendHistoricalRegressionEngine must make zero broker calls during grid search."""
        ro_broker = MagicMock()
        ro_broker.allow_writes = False

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.tm_db_path,
            discovery_db=self.disc_db_path,
            control_db=self.ctrl_db_path,
            sediment_db=self.sed_db_path,
            broker_transport=ro_broker,
        )

        winning_params, evals = engine.run_grid_search(
            strategy_name=DEFAULT_STRATEGY_OPTIONS,
            param_grid={
                "rapid_tp_pct": [30.0, 35.0],
                "post_spike_dip_exit_pct": [10.0],
                "stop_loss_pct": [25.0],
                "min_catalyst_score": [0.70],
            },
            catalysts=[],
        )
        self.assertIsNotNone(winning_params)
        self.assertEqual(len(ro_broker.method_calls), 0, "Regression engine must make zero broker calls during grid search!")


if __name__ == "__main__":
    unittest.main()
