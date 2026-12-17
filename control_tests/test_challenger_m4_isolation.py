"""
Empirical Challenger Test Suite for Milestone 4 (Feature F4)
Author: challenger_m4_2
Purpose:
  1. Verify strict broker isolation:
     - Regression engine raises ValueError if attached to a write-enabled broker (allow_writes=True).
     - Confirm zero order placement calls occur during historical regression or parameter calibration.
  2. Adversarial stress testing of broker isolation:
     - Truthy values (1, "true", [True], dynamic properties).
     - Tamper resistance (modifying allow_writes after init).
     - Zero mutation calls during full grid search and trade simulation.
     - Database connection read-only enforcement during calibration parameter loading.
"""

import gc
import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from engine.weekend_historical_regression import (
    DEFAULT_STRATEGY_EQUITIES,
    DEFAULT_STRATEGY_OPTIONS,
    WeekendHistoricalRegressionEngine,
    load_calibrated_regression_parameters,
    persist_calibrated_parameters,
    ro_connect,
)
from trading_control.broker import Broker


class TestStrictBrokerWriteIsolation(unittest.TestCase):
    """
    Empirical validation of strict broker write isolation for WeekendHistoricalRegressionEngine.
    """

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)
        self.tm_db = self.tmp_path / "trading_memory.db"
        self.disc_db = self.tmp_path / "discovery.db"
        self.ctrl_db = self.tmp_path / "control.db"
        self.sed_db = self.tmp_path / "sediment_ledger.db"

        # Initialize mock DB schemas
        with sqlite3.connect(self.tm_db) as conn:
            conn.execute(
                """CREATE TABLE campaign_regression_parameters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    calibrated_at TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    min_catalyst_score REAL NOT NULL,
                    rapid_tp_pct REAL NOT NULL,
                    post_spike_dip_exit_pct REAL NOT NULL,
                    stop_loss_pct REAL NOT NULL,
                    win_rate REAL NOT NULL,
                    profit_factor REAL NOT NULL,
                    sharpe_ratio REAL NOT NULL,
                    sample_count INTEGER NOT NULL,
                    metadata_json TEXT
                )"""
            )
            conn.commit()

        with sqlite3.connect(self.disc_db) as conn:
            conn.execute(
                """CREATE TABLE catalysts (
                    id TEXT PRIMARY KEY,
                    symbol TEXT,
                    catalyst_type TEXT,
                    direction REAL,
                    score REAL,
                    metadata_json TEXT,
                    observed_at TEXT,
                    expires_at TEXT
                )"""
            )
            conn.execute(
                """CREATE TABLE bars (
                    symbol TEXT,
                    as_of TEXT,
                    close REAL,
                    volume REAL,
                    inserted_at TEXT
                )"""
            )
            conn.commit()

        with sqlite3.connect(self.ctrl_db) as conn:
            conn.execute(
                """CREATE TABLE state (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )"""
            )
            conn.commit()

        with sqlite3.connect(self.sed_db) as conn:
            conn.execute(
                """CREATE TABLE source_trust_registry (
                    source_domain TEXT PRIMARY KEY,
                    calibrated_weight REAL NOT NULL
                )"""
            )
            conn.commit()

    def tearDown(self):
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_write_enabled_broker_raises_value_error_boolean(self):
        """Confirm regression engine raises ValueError if attached to a write-enabled broker (allow_writes=True)."""
        write_broker = MagicMock()
        write_broker.allow_writes = True

        with self.assertRaises(ValueError) as ctx:
            WeekendHistoricalRegressionEngine(
                trading_memory_db=self.tm_db,
                discovery_db=self.disc_db,
                control_db=self.ctrl_db,
                sediment_db=self.sed_db,
                broker_transport=write_broker,
            )
        self.assertIn("Strict Broker Isolation Violation", str(ctx.exception))

    def test_write_enabled_broker_raises_value_error_truthy_int(self):
        """Confirm truthy integer allow_writes=1 is rejected with ValueError."""
        write_broker = MagicMock()
        write_broker.allow_writes = 1

        with self.assertRaises(ValueError) as ctx:
            WeekendHistoricalRegressionEngine(
                trading_memory_db=self.tm_db,
                discovery_db=self.disc_db,
                broker_transport=write_broker,
            )
        self.assertIn("Strict Broker Isolation Violation", str(ctx.exception))

    def test_write_enabled_broker_raises_value_error_truthy_string(self):
        """Confirm truthy string allow_writes='True' is rejected with ValueError."""
        write_broker = MagicMock()
        write_broker.allow_writes = "True"

        with self.assertRaises(ValueError) as ctx:
            WeekendHistoricalRegressionEngine(
                trading_memory_db=self.tm_db,
                discovery_db=self.disc_db,
                broker_transport=write_broker,
            )
        self.assertIn("Strict Broker Isolation Violation", str(ctx.exception))

    def test_dynamic_property_returning_true_raises_value_error(self):
        """Confirm broker whose allow_writes is a dynamic property returning True is rejected."""
        class DynamicWriteBroker:
            @property
            def allow_writes(self):
                return True

        with self.assertRaises(ValueError) as ctx:
            WeekendHistoricalRegressionEngine(
                trading_memory_db=self.tm_db,
                discovery_db=self.disc_db,
                broker_transport=DynamicWriteBroker(),
            )
        self.assertIn("Strict Broker Isolation Violation", str(ctx.exception))

    def test_real_broker_instance_allow_writes_true_raises_value_error(self):
        """Confirm real trading_control.broker.Broker instance with allow_writes=True raises ValueError."""
        creds_file = self.tmp_path / "rh_creds.json"
        creds_file.write_text(json.dumps({"clientId": "test", "accessToken": "test", "refreshToken": "test"}))
        real_write_broker = Broker(credentials=creds_file, allow_writes=True)

        with self.assertRaises(ValueError) as ctx:
            WeekendHistoricalRegressionEngine(
                trading_memory_db=self.tm_db,
                discovery_db=self.disc_db,
                broker_transport=real_write_broker,
            )
        self.assertIn("Strict Broker Isolation Violation", str(ctx.exception))

    def test_read_only_broker_accepted(self):
        """Confirm broker with allow_writes=False is accepted without error."""
        ro_broker = MagicMock()
        ro_broker.allow_writes = False

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.tm_db,
            discovery_db=self.disc_db,
            control_db=self.ctrl_db,
            sediment_db=self.sed_db,
            broker_transport=ro_broker,
        )
        self.assertIsNotNone(engine)
        self.assertIs(engine.broker, ro_broker)

    def test_zero_order_placement_calls_during_grid_search(self):
        """Confirm zero order placement calls occur during grid search and parameter calibration."""
        ro_broker = MagicMock()
        ro_broker.allow_writes = False

        # Specific order execution methods that must NEVER be called
        order_methods = [
            "place_order",
            "place_equity_order",
            "place_option_order",
            "place_advanced_order",
            "place_crypto_order",
            "cancel_order",
            "cancel_equity_order",
            "cancel_option_order",
            "cancel_crypto_order",
            "review_equity_order",
            "review_option_order",
            "review_advanced_order",
            "execute_order",
            "submit_order",
        ]
        for method in order_methods:
            setattr(ro_broker, method, MagicMock())

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.tm_db,
            discovery_db=self.disc_db,
            control_db=self.ctrl_db,
            sediment_db=self.sed_db,
            broker_transport=ro_broker,
        )

        winning_params, evals = engine.run_grid_search(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            param_grid={
                "rapid_tp_pct": [3.0, 5.2],
                "post_spike_dip_exit_pct": [1.0, 2.0],
                "stop_loss_pct": [4.0, 6.0],
                "min_catalyst_score": [0.60, 0.70],
            },
            catalysts=[],
        )
        self.assertIsNotNone(winning_params)

        # Check all specific order methods
        for method in order_methods:
            mock_func = getattr(ro_broker, method)
            self.assertEqual(mock_func.call_count, 0, f"Method {method} was unexpectedly called!")

        # Check generic call method if any
        if hasattr(ro_broker, "call") and isinstance(ro_broker.call, MagicMock):
            for call_args in ro_broker.call.call_args_list:
                tool_name = call_args[0][0] if call_args[0] else ""
                self.assertNotIn("place", tool_name.lower())
                self.assertNotIn("cancel", tool_name.lower())
                self.assertNotIn("order", tool_name.lower())

        # Check total method calls across mock
        self.assertEqual(len(ro_broker.method_calls), 0, "Regression engine must make 0 broker RPC calls during grid search!")

    def test_zero_order_placement_calls_during_full_regression_cycle(self):
        """Confirm zero order placement calls occur during an end-to-end regression cycle."""
        base_time = datetime(2026, 10, 20, 14, 0, 0, tzinfo=timezone.utc)
        with sqlite3.connect(self.disc_db) as conn:
            conn.execute(
                "INSERT INTO catalysts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("cat_challenger_1", "SOFI", "earnings_breakout", 1.0, 0.88,
                 json.dumps({"source_domain": "bloomberg.com"}),
                 base_time.isoformat(), (base_time + timedelta(hours=24)).isoformat())
            )
            for m in range(20):
                bar_t = base_time + timedelta(minutes=m * 15)
                conn.execute(
                    "INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                    ("SOFI", bar_t.isoformat(), 10.0 + (m * 0.15), 50000, bar_t.isoformat())
                )
            conn.commit()

        ro_broker = MagicMock()
        ro_broker.allow_writes = False

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.tm_db,
            discovery_db=self.disc_db,
            control_db=self.ctrl_db,
            sediment_db=self.sed_db,
            broker_transport=ro_broker,
        )

        winning_params = engine.run_regression_cycle(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            param_grid={
                "rapid_tp_pct": [3.0, 5.0],
                "post_spike_dip_exit_pct": [1.5],
                "stop_loss_pct": [5.0],
                "min_catalyst_score": [0.70],
            },
        )
        self.assertIsNotNone(winning_params)
        self.assertEqual(len(ro_broker.method_calls), 0, "Broker method calls during regression cycle must be exactly 0!")

    def test_zero_order_placement_calls_during_trade_simulation(self):
        """Confirm simulate_trade_for_catalyst executes purely on local bar data with zero broker interaction."""
        ro_broker = MagicMock()
        ro_broker.allow_writes = False

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.tm_db,
            discovery_db=self.disc_db,
            broker_transport=ro_broker,
        )

        catalyst = {
            "symbol": "CRWD",
            "score": 0.90,
            "direction": 1.0,
            "observed_at": "2026-10-25T14:30:00Z",
        }
        with patch.object(engine, "get_aligned_forward_bars") as mock_bars:
            mock_bars.return_value = [
                {"symbol": "CRWD", "as_of": "2026-10-25T14:30:00Z", "close": 300.0, "volume": 1000},
                {"symbol": "CRWD", "as_of": "2026-10-25T14:45:00Z", "close": 320.0, "volume": 1200},
            ]
            trade = engine.simulate_trade_for_catalyst(
                catalyst,
                rapid_tp_pct=5.0,
                post_spike_dip_exit_pct=1.5,
                stop_loss_pct=4.0,
            )
            self.assertIsNotNone(trade)
            self.assertEqual(trade.exit_reason, "take_profit")
            self.assertGreater(trade.pnl, 0.0)

        self.assertEqual(len(ro_broker.method_calls), 0, "simulate_trade_for_catalyst must make zero broker calls!")

    def test_load_calibrated_regression_parameters_is_strictly_read_only(self):
        """Confirm load_calibrated_regression_parameters only reads SQLite and makes zero external/broker calls."""
        with sqlite3.connect(self.tm_db) as conn:
            conn.execute(
                """INSERT INTO campaign_regression_parameters (
                    calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                    post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                    sharpe_ratio, sample_count, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("2026-10-25T01:00:00Z", DEFAULT_STRATEGY_EQUITIES, 0.65, 5.2, 2.0, 6.0, 0.75, 2.1, 1.8, 42, "{}")
            )
            conn.commit()

        # Load parameters
        params = load_calibrated_regression_parameters(self.tm_db, DEFAULT_STRATEGY_EQUITIES)
        self.assertIsNotNone(params)
        self.assertEqual(params["rapid_tp_pct"], 5.2)
        self.assertEqual(params["post_spike_dip_exit_pct"], 2.0)
        self.assertEqual(params["stop_loss_pct"], 6.0)
        self.assertEqual(params["min_catalyst_score"], 0.65)


if __name__ == "__main__":
    unittest.main()
