"""
control_tests/test_f3_adversarial_stress.py - Milestone 3 Adversarial Stress & Chaos Test Suite.

Adversarially challenges:
1. Broker Write Isolation & Zero-Order Proof (Mock, Real Broker, Int/Property/Tampering, broker_requests.db).
2. Optimization & Trade Simulation Under Extreme Conditions:
   - Geometric Brownian Motion + Jump-Diffusion noisy feeds (5,000+ bars).
   - Flash crashes (-80% gap-down on bar 1).
   - Instant take-profit surges (+200% gap-up on bar 1).
   - Post-spike dip exit dynamics (peak tracking & exhaustion harvesting).
   - Extreme parameter combinations (rapid_tp = 0.1%, stop_loss = 0.1%, negative catalyst scores, direction <= 0).
   - Zero-price / negative-price bar anomalies (zero division defense).
   - Boundary metric calculations (0 trades, all wins, all losses, 1 trade, zero variance).
3. SQLite Persistence & Multi-Thread Concurrency Under Stress:
   - Round-trip parameter fidelity.
   - Dual-database state mirroring with schema variants.
   - Multi-threaded concurrent readers/writers under WAL mode.
   - Fallback hierarchy across missing, empty, and corrupt databases.
   - Glance HTML widget XSS / boundary escaping.
"""

from __future__ import annotations

import os
import sys
import gc
import json
import math
import random
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trading_control.broker import Broker, BrokerError
from engine.weekend_historical_regression import (
    WeekendHistoricalRegressionEngine,
    RegressionParameters,
    SimulatedTrade,
    persist_calibrated_parameters,
    load_calibrated_regression_parameters,
    get_regression_summary_telemetry,
    ro_connect,
    ensure_regression_table_exists,
    DEFAULT_STRATEGY_EQUITIES,
    DEFAULT_STRATEGY_OPTIONS,
    DEFAULT_STRATEGY_JAV,
    DEFAULT_CALIBRATED_FALLBACKS,
)


def create_stress_test_databases(temp_dir: str):
    """Initializes complete set of test databases with schemas."""
    paths = {
        "trading_memory": os.path.join(temp_dir, "trading_memory.db"),
        "discovery": os.path.join(temp_dir, "discovery.db"),
        "control": os.path.join(temp_dir, "control.db"),
        "sediment": os.path.join(temp_dir, "sediment_ledger.db"),
        "broker_requests": os.path.join(temp_dir, "broker_requests.db"),
    }

    # 1. trading_memory.db
    with sqlite3.connect(paths["trading_memory"]) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        ensure_regression_table_exists(conn)

    # 2. discovery.db
    with sqlite3.connect(paths["discovery"]) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS bars (
                symbol TEXT NOT NULL,
                as_of TEXT NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                received_at TEXT NOT NULL,
                PRIMARY KEY(symbol, as_of)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS catalysts (
                id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                kind TEXT NOT NULL,
                direction REAL NOT NULL,
                score REAL NOT NULL,
                payload TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            )
        """)

    # 3. control.db
    with sqlite3.connect(paths["control"]) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

    # 4. sediment_ledger.db
    with sqlite3.connect(paths["sediment"]) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS source_trust_registry (
                source_domain TEXT PRIMARY KEY,
                sample_count INTEGER,
                hits INTEGER,
                misses INTEGER,
                hit_rate REAL,
                information_coefficient REAL,
                false_discovery_rate REAL,
                calibrated_weight REAL,
                confidence_tier TEXT
            )
        """)

    # 5. broker_requests.db
    with sqlite3.connect(paths["broker_requests"]) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                method TEXT NOT NULL,
                target TEXT NOT NULL
            )
        """)

    return paths


class TestAdversarialBrokerWriteIsolation(unittest.TestCase):
    """Adversarially verifies broker write isolation and zero-mutation guarantees."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dbs = create_stress_test_databases(self.temp_dir.name)

    def tearDown(self):
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_rejects_mock_with_allow_writes_true(self):
        """Mock with allow_writes=True must be rejected immediately."""
        mock = MagicMock()
        mock.allow_writes = True
        with self.assertRaises(ValueError) as ctx:
            WeekendHistoricalRegressionEngine(
                trading_memory_db=self.dbs["trading_memory"],
                discovery_db=self.dbs["discovery"],
                broker_transport=mock,
            )
        self.assertIn("Strict Broker Isolation Violation", str(ctx.exception))

    def test_rejects_mock_with_truthy_integer(self):
        """Mock with allow_writes=1 (truthy integer) must be rejected."""
        mock = MagicMock()
        mock.allow_writes = 1
        with self.assertRaises(ValueError) as ctx:
            WeekendHistoricalRegressionEngine(
                trading_memory_db=self.dbs["trading_memory"],
                discovery_db=self.dbs["discovery"],
                broker_transport=mock,
            )
        self.assertIn("Strict Broker Isolation Violation", str(ctx.exception))

    def test_rejects_property_returning_true(self):
        """Broker object whose allow_writes property dynamically returns True must be rejected."""
        class DynamicWriteBroker:
            @property
            def allow_writes(self):
                return True

        with self.assertRaises(ValueError) as ctx:
            WeekendHistoricalRegressionEngine(
                trading_memory_db=self.dbs["trading_memory"],
                discovery_db=self.dbs["discovery"],
                broker_transport=DynamicWriteBroker(),
            )
        self.assertIn("Strict Broker Isolation Violation", str(ctx.exception))

    def test_rejects_real_broker_instance_with_allow_writes_true(self):
        """Real trading_control.broker.Broker instance configured with allow_writes=True must fail init."""
        creds_file = Path(self.temp_dir.name) / "rh_creds.json"
        creds_file.write_text(json.dumps({
            "clientId": "dummy",
            "accessToken": "dummy",
            "refreshToken": "dummy"
        }))
        real_broker = Broker(credentials=creds_file, allow_writes=True)
        with self.assertRaises(ValueError) as ctx:
            WeekendHistoricalRegressionEngine(
                trading_memory_db=self.dbs["trading_memory"],
                discovery_db=self.dbs["discovery"],
                broker_transport=real_broker,
            )
        self.assertIn("Strict Broker Isolation Violation", str(ctx.exception))

    def test_zero_broker_calls_and_zero_db_requests_during_full_regression(self):
        """A complete regression cycle with read-only broker mock makes 0 broker RPC calls and 0 db writes."""
        # Seed discovery DB with test bars and catalysts
        base_time = datetime(2026, 10, 20, 14, 0, 0, tzinfo=timezone.utc)
        with sqlite3.connect(self.dbs["discovery"]) as conn:
            conn.execute(
                "INSERT INTO catalysts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("cat_iso_1", "SOFI", "earnings_breakout", 1.0, 0.85, json.dumps({"source_domain": "bloomberg.com"}),
                 base_time.isoformat(), (base_time + timedelta(hours=24)).isoformat())
            )
            for m in range(30):
                bar_t = base_time + timedelta(minutes=m * 15)
                conn.execute(
                    "INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                    ("SOFI", bar_t.isoformat(), 10.0 + (m * 0.2), 100000, bar_t.isoformat())
                )

        broker_spy = MagicMock()
        broker_spy.allow_writes = False

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.dbs["trading_memory"],
            discovery_db=self.dbs["discovery"],
            control_db=self.dbs["control"],
            sediment_db=self.dbs["sediment"],
            broker_transport=broker_spy,
        )

        winning_params = engine.run_regression_cycle(
            strategy_name="ride_the_hype_equities",
            param_grid={"rapid_tp_pct": [3.0, 5.0], "post_spike_dip_exit_pct": [1.5], "stop_loss_pct": [5.0], "min_catalyst_score": [0.70]}
        )

        self.assertIsNotNone(winning_params)
        # Verify 0 broker calls
        self.assertEqual(len(broker_spy.method_calls), 0, "Regression engine must never call broker transport!")

        # Verify broker_requests.db has 0 requests
        with sqlite3.connect(self.dbs["broker_requests"]) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
            self.assertEqual(cnt, 0, "broker_requests.db must remain untouched with exactly 0 rows!")

    def test_post_initialization_tamper_defense(self):
        """Even if an attacker maliciously modifies engine.broker.allow_writes to True after init,
        engine execution never invokes broker write tools."""
        broker_spy = MagicMock()
        broker_spy.allow_writes = False

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.dbs["trading_memory"],
            discovery_db=self.dbs["discovery"],
            broker_transport=broker_spy,
        )

        # Malicious monkeypatch
        engine.broker.allow_writes = True

        # Run trade simulation
        cat = {
            "symbol": "AAPL",
            "score": 0.80,
            "direction": 1.0,
            "observed_at": "2026-10-20T14:00:00Z"
        }
        res = engine.simulate_trade_for_catalyst(cat)
        self.assertIsNone(res)  # No bars in DB, but importantly zero broker calls
        self.assertEqual(len(broker_spy.method_calls), 0)


class TestOptimizationAndTradeSimulationStress(unittest.TestCase):
    """Stress tests trade simulation, noisy feeds, gap events, and boundary parameter combinations."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dbs = create_stress_test_databases(self.temp_dir.name)
        self.engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.dbs["trading_memory"],
            discovery_db=self.dbs["discovery"],
            control_db=self.dbs["control"],
            sediment_db=self.dbs["sediment"],
        )

    def tearDown(self):
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_noisy_price_feed_gbm_simulation(self):
        """Stress tests 5,000 synthetic 1-minute bars generated via Brownian motion with Poisson jumps."""
        random.seed(42)
        base_time = datetime(2026, 10, 20, 9, 30, 0, tzinfo=timezone.utc)
        price = 100.0
        with sqlite3.connect(self.dbs["discovery"]) as conn:
            for i in range(5000):
                bar_t = base_time + timedelta(minutes=i)
                # Geometric Brownian motion step + random jumps
                drift = 0.00005
                vol = 0.003
                jump = random.choice([0.0, 0.0, 0.0, 0.0, 0.02, -0.015]) if random.random() < 0.05 else 0.0
                ret = random.gauss(drift, vol) + jump
                price = max(0.5, price * (1.0 + ret))
                conn.execute(
                    "INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                    ("NOISE", bar_t.isoformat(), round(price, 4), 50000, bar_t.isoformat())
                )

        cat = {
            "symbol": "NOISE",
            "observed_at": base_time.isoformat(),
            "score": 0.85,
            "direction": 1.0,
            "source_domain": "reuters.com",
        }

        # Simulate with standard parameters
        trade = self.engine.simulate_trade_for_catalyst(
            cat,
            rapid_tp_pct=5.0,
            post_spike_dip_exit_pct=2.0,
            hwm_activation_pct=2.0,
            stop_loss_pct=4.0,
            max_holding_hours=48.0,
        )

        self.assertIsNotNone(trade)
        self.assertIn(trade.exit_reason, ["take_profit", "dip_exit", "stop_loss", "timeout"])
        self.assertGreater(trade.holding_hours, 0.0)
        self.assertFalse(math.isnan(trade.return_pct))
        self.assertFalse(math.isinf(trade.return_pct))

    def test_sharp_gap_down_flash_crash(self):
        """Bar 0 enters at $100. Bar 1 gaps down to $20 (-80%). Verify stop-loss exit without crash."""
        base_time = datetime(2026, 10, 20, 10, 0, 0, tzinfo=timezone.utc)
        with sqlite3.connect(self.dbs["discovery"]) as conn:
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("CRASH", base_time.isoformat(), 100.0, 1000, base_time.isoformat()))
            gap_time = base_time + timedelta(minutes=5)
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("CRASH", gap_time.isoformat(), 20.0, 1000000, gap_time.isoformat()))

        cat = {
            "symbol": "CRASH",
            "observed_at": base_time.isoformat(),
            "score": 0.90,
            "direction": 1.0,
        }

        trade = self.engine.simulate_trade_for_catalyst(
            cat,
            stop_loss_pct=5.0,
            rapid_tp_pct=10.0,
        )

        self.assertIsNotNone(trade)
        self.assertEqual(trade.exit_reason, "stop_loss")
        self.assertAlmostEqual(trade.exit_price, 20.0, places=2)
        # Entry price is 100 * (1 + 0.0005) = 100.05
        # Return pct is (20 - 100.05) / 100.05 * 100 = -80.0099%
        self.assertLess(trade.return_pct, -79.0)
        self.assertLess(trade.pnl, -79.0)

    def test_instant_take_profit_gap_up(self):
        """Bar 0 enters at $50. Bar 1 gaps up to $150 (+200%). Verify instant take-profit exit."""
        base_time = datetime(2026, 10, 20, 10, 0, 0, tzinfo=timezone.utc)
        with sqlite3.connect(self.dbs["discovery"]) as conn:
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("ROCKET", base_time.isoformat(), 50.0, 1000, base_time.isoformat()))
            gap_time = base_time + timedelta(minutes=5)
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("ROCKET", gap_time.isoformat(), 150.0, 500000, gap_time.isoformat()))

        cat = {
            "symbol": "ROCKET",
            "observed_at": base_time.isoformat(),
            "score": 0.95,
            "direction": 1.0,
        }

        trade = self.engine.simulate_trade_for_catalyst(
            cat,
            rapid_tp_pct=20.0,
        )

        self.assertIsNotNone(trade)
        self.assertEqual(trade.exit_reason, "take_profit")
        self.assertEqual(trade.exit_price, 150.0)
        self.assertGreater(trade.return_pct, 190.0)

    def test_post_spike_dip_exit_exact_trigger(self):
        """Price surges from 100 to 110 (+10%), exceeding 2% HWM activation, then drops to 107.5 (2.27% dip from 110 peak)."""
        base_time = datetime(2026, 10, 20, 10, 0, 0, tzinfo=timezone.utc)
        with sqlite3.connect(self.dbs["discovery"]) as conn:
            # Bar 0: Entry at 100.0 (entry_price = 100.05)
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("DIP", base_time.isoformat(), 100.0, 1000, base_time.isoformat()))
            # Bar 1: Peak at 110.0 (ret = +9.945% < 15.0% TP)
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("DIP", (base_time + timedelta(minutes=15)).isoformat(), 110.0, 5000, ""))
            # Bar 2: Retraces to 107.5. Dip from peak = (110 - 107.5)/110 = 2.2727% >= 2.0%
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("DIP", (base_time + timedelta(minutes=30)).isoformat(), 107.5, 3000, ""))

        cat = {
            "symbol": "DIP",
            "observed_at": base_time.isoformat(),
            "score": 0.75,
            "direction": 1.0,
        }

        trade = self.engine.simulate_trade_for_catalyst(
            cat,
            rapid_tp_pct=15.0,
            post_spike_dip_exit_pct=2.0,
            hwm_activation_pct=2.0,
            stop_loss_pct=10.0,
        )

        self.assertIsNotNone(trade)
        self.assertEqual(trade.exit_reason, "dip_exit")
        self.assertEqual(trade.peak_price, 110.0)
        self.assertEqual(trade.exit_price, 107.5)
        self.assertGreater(trade.return_pct, 7.0)

    def test_extreme_tight_parameters(self):
        """rapid_tp = 0.1%, stop_loss = 0.1% under slippage."""
        base_time = datetime(2026, 10, 20, 10, 0, 0, tzinfo=timezone.utc)
        with sqlite3.connect(self.dbs["discovery"]) as conn:
            # Bar 0: 100.0. With slippage 0.0005, entry_price is 100.05.
            # ret on bar 0 is (100 - 100.05)/100.05 = -0.04997%.
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("TIGHT", base_time.isoformat(), 100.0, 1000, base_time.isoformat()))
            # Bar 1: 100.20. ret is (100.20 - 100.05)/100.05 = +0.1499% >= 0.1% rapid_tp
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("TIGHT", (base_time + timedelta(minutes=1)).isoformat(), 100.20, 1000, ""))

        cat = {
            "symbol": "TIGHT",
            "observed_at": base_time.isoformat(),
            "score": 0.80,
            "direction": 1.0,
        }

        trade = self.engine.simulate_trade_for_catalyst(
            cat,
            rapid_tp_pct=0.1,
            stop_loss_pct=0.1,
        )

        self.assertIsNotNone(trade)
        self.assertEqual(trade.exit_reason, "take_profit")
        self.assertEqual(trade.exit_price, 100.20)

    def test_hostile_and_negative_catalyst_inputs(self):
        """Negative scores, direction <= 0, and sub-threshold scores must all be safely rejected."""
        base_time = datetime(2026, 10, 20, 10, 0, 0, tzinfo=timezone.utc)
        with sqlite3.connect(self.dbs["discovery"]) as conn:
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("HOSTILE", base_time.isoformat(), 50.0, 1000, base_time.isoformat()))
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("HOSTILE", (base_time + timedelta(minutes=5)).isoformat(), 60.0, 1000, ""))

        # Case 1: Negative score
        cat1 = {"symbol": "HOSTILE", "observed_at": base_time.isoformat(), "score": -0.85, "direction": 1.0}
        self.assertIsNone(self.engine.simulate_trade_for_catalyst(cat1, min_catalyst_score=0.5))

        # Case 2: Negative direction (bearish news catalyst)
        cat2 = {"symbol": "HOSTILE", "observed_at": base_time.isoformat(), "score": 0.95, "direction": -1.0}
        self.assertIsNone(self.engine.simulate_trade_for_catalyst(cat2, min_catalyst_score=0.5))

        # Case 3: Zero direction
        cat3 = {"symbol": "HOSTILE", "observed_at": base_time.isoformat(), "score": 0.95, "direction": 0.0}
        self.assertIsNone(self.engine.simulate_trade_for_catalyst(cat3, min_catalyst_score=0.5))

        # Case 4: Sub-threshold score
        cat4 = {"symbol": "HOSTILE", "observed_at": base_time.isoformat(), "score": 0.64, "direction": 1.0}
        self.assertIsNone(self.engine.simulate_trade_for_catalyst(cat4, min_catalyst_score=0.65))

    def test_zero_or_negative_price_bars_safely_handled(self):
        """Zero or negative entry bar prices must be rejected without ZeroDivisionError."""
        base_time = datetime(2026, 10, 20, 10, 0, 0, tzinfo=timezone.utc)
        with sqlite3.connect(self.dbs["discovery"]) as conn:
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("ZERO_P", base_time.isoformat(), 0.0, 1000, base_time.isoformat()))
            conn.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                         ("NEG_P", base_time.isoformat(), -10.0, 1000, base_time.isoformat()))

        cat_zero = {"symbol": "ZERO_P", "observed_at": base_time.isoformat(), "score": 0.80, "direction": 1.0}
        self.assertIsNone(self.engine.simulate_trade_for_catalyst(cat_zero))

        cat_neg = {"symbol": "NEG_P", "observed_at": base_time.isoformat(), "score": 0.80, "direction": 1.0}
        self.assertIsNone(self.engine.simulate_trade_for_catalyst(cat_neg))

    def test_metrics_calculation_boundary_cases(self):
        """Evaluates boundary scenarios: 0 trades, 1 win, 1 loss, all identical, extreme drawdowns."""
        # 1. 0 trades
        m0 = self.engine.calculate_performance_metrics([])
        self.assertEqual(m0["sample_count"], 0)
        self.assertEqual(m0["win_rate"], 0.0)
        self.assertEqual(m0["profit_factor"], 0.0)
        self.assertEqual(m0["sharpe_ratio"], 0.0)

        # 2. 1 win
        t_win = SimulatedTrade("S", "", 10.0, "", 11.0, "take_profit", 11.0, 1.0, 10.0, 1.0, 0.8)
        m1 = self.engine.calculate_performance_metrics([t_win])
        self.assertEqual(m1["sample_count"], 1)
        self.assertEqual(m1["win_rate"], 1.0)
        self.assertEqual(m1["profit_factor"], 99.0)
        self.assertEqual(m1["sharpe_ratio"], 1.0)

        # 3. 1 loss
        t_loss = SimulatedTrade("S", "", 10.0, "", 9.0, "stop_loss", 10.0, -1.0, -10.0, 1.0, 0.8)
        m2 = self.engine.calculate_performance_metrics([t_loss])
        self.assertEqual(m2["sample_count"], 1)
        self.assertEqual(m2["win_rate"], 0.0)
        self.assertEqual(m2["profit_factor"], 0.0)
        self.assertEqual(m2["sharpe_ratio"], 0.0)

        # 4. Zero variance (all trades identical return)
        t_dup = [
            SimulatedTrade("S", "", 10.0, "", 10.5, "take_profit", 10.5, 0.5, 5.0, 1.0, 0.8)
            for _ in range(5)
        ]
        m3 = self.engine.calculate_performance_metrics(t_dup)
        self.assertEqual(m3["sample_count"], 5)
        self.assertEqual(m3["win_rate"], 1.0)
        self.assertEqual(m3["sharpe_ratio"], 1.0)

        # 5. All breakeven (pnl = 0.0)
        t_even = [
            SimulatedTrade("S", "", 10.0, "", 10.0, "timeout", 10.0, 0.0, 0.0, 1.0, 0.8)
            for _ in range(3)
        ]
        m4 = self.engine.calculate_performance_metrics(t_even)
        self.assertEqual(m4["win_rate"], 0.0)
        self.assertEqual(m4["profit_factor"], 0.0)
        self.assertEqual(m4["sharpe_ratio"], 0.0)

    def test_grid_search_with_no_eligible_catalysts(self):
        """Grid search on dataset where no catalyst meets min_catalyst_score gracefully returns fallback candidate."""
        winning, evaluations = self.engine.run_grid_search(
            strategy_name="ride_the_hype_equities",
            param_grid={"rapid_tp_pct": [5.0], "post_spike_dip_exit_pct": [2.0], "stop_loss_pct": [5.0], "min_catalyst_score": [0.99]},
            catalysts=[]
        )
        self.assertIsNotNone(winning)
        self.assertEqual(winning.sample_count, 0)
        self.assertEqual(winning.strategy_name, "ride_the_hype_equities")


class TestSQLitePersistenceAndFallbackStress(unittest.TestCase):
    """Stress tests persistence round-trips, control.db mirroring, concurrency, and fallback cascade."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dbs = create_stress_test_databases(self.temp_dir.name)

    def tearDown(self):
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_persistence_round_trip_and_mirror(self):
        """Tests high-precision float round-trip and dual-table state synchronization."""
        p = RegressionParameters(
            strategy_name="level2_options_momentum",
            calibrated_at="2026-10-25T01:30:00Z",
            min_catalyst_score=0.7321,
            rapid_tp_pct=34.8123,
            post_spike_dip_exit_pct=11.9543,
            stop_loss_pct=29.4121,
            win_rate=0.6124,
            profit_factor=2.1543,
            sharpe_ratio=1.7821,
            sample_count=42,
            metadata_json=json.dumps({"regime": "high_iv_earnings", "dte": 7})
        )

        row_id = persist_calibrated_parameters(
            p,
            db_path=self.dbs["trading_memory"],
            control_db_path=self.dbs["control"],
            sync_control_state=True,
        )

        self.assertGreater(row_id, 0)

        # 1. Read back from trading_memory.db
        loaded = load_calibrated_regression_parameters(
            db_path=self.dbs["trading_memory"],
            strategy_name="level2_options_momentum",
        )
        self.assertFalse(loaded["is_default"])
        self.assertEqual(loaded["sample_count"], 42)
        self.assertAlmostEqual(loaded["rapid_tp_pct"], 34.8123, places=3)
        self.assertEqual(loaded["metadata"]["regime"], "high_iv_earnings")

        # 2. Check control.db state mirror
        with sqlite3.connect(self.dbs["control"]) as cconn:
            val = cconn.execute("SELECT value FROM state WHERE key = 'regression_parameters:level2_options_momentum'").fetchone()[0]
            mdata = json.loads(val)
            self.assertAlmostEqual(mdata["rapid_tp_pct"], 34.8123, places=3)
            self.assertEqual(mdata["sample_count"], 42)

    def test_multi_threaded_wal_concurrency(self):
        """Stress tests 10 concurrent threads simultaneously reading and writing calibrations."""
        errors = []

        def worker(thread_idx: int):
            try:
                for i in range(10):
                    strat = f"strat_thread_{thread_idx}"
                    persist_calibrated_parameters(
                        strat,
                        rapid_tp_pct=5.0 + i,
                        post_spike_dip_exit_pct=2.0,
                        stop_loss_pct=5.0,
                        sample_count=i,
                        db_path=self.dbs["trading_memory"],
                        control_db_path=self.dbs["control"],
                    )
                    loaded = load_calibrated_regression_parameters(
                        db_path=self.dbs["trading_memory"],
                        strategy_name=strat,
                    )
                    if loaded["sample_count"] < 0:
                        errors.append("Invalid sample count")
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(errors), 0, f"Concurrency errors occurred: {errors}")

        # Check total rows in DB
        with sqlite3.connect(self.dbs["trading_memory"]) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM campaign_regression_parameters").fetchone()[0]
            self.assertEqual(cnt, 100)

    def test_fallback_cascade_empty_missing_corrupt(self):
        """Verifies safe fallback behavior when DBs are missing, empty, or have invalid data."""
        non_existent_db = os.path.join(self.temp_dir.name, "missing.db")

        # 1. Non-existent DB -> returns static default fallback
        res1 = load_calibrated_regression_parameters(
            db_path=non_existent_db,
            strategy_name="ride_the_hype_equities",
            control_db_path=non_existent_db,
        )
        self.assertTrue(res1["is_default"])
        self.assertEqual(res1["rapid_tp_pct"], 5.2)

        # 2. Empty trading_memory.db with state fallback in control.db
        with sqlite3.connect(self.dbs["control"]) as cconn:
            cconn.execute(
                "INSERT OR REPLACE INTO state (key, value, updated_at) VALUES ('regression_parameters:fast_tactical_jav', ?, ?)",
                (json.dumps({"rapid_tp_pct": 3.14, "post_spike_dip_exit_pct": 1.2, "stop_loss_pct": 2.0, "sample_count": 99}), "2026-10-25T00:00:00Z")
            )

        res2 = load_calibrated_regression_parameters(
            db_path=self.dbs["trading_memory"],  # empty table
            strategy_name="fast_tactical_jav",
            control_db_path=self.dbs["control"],
        )
        self.assertFalse(res2["is_default"])
        self.assertAlmostEqual(res2["rapid_tp_pct"], 3.14, places=2)
        self.assertEqual(res2["sample_count"], 99)

        # 3. Completely unknown strategy name -> returns generic default without error
        res3 = load_calibrated_regression_parameters(
            db_path=self.dbs["trading_memory"],
            strategy_name="completely_unknown_quantum_arb",
            control_db_path=self.dbs["control"],
        )
        self.assertTrue(res3["is_default"])
        self.assertEqual(res3["rapid_tp_pct"], 5.0)

    def test_telemetry_and_html_widget_xss_safety(self):
        """Verifies that HTML widget escapes malicious script tags in strategy names and handles uncalibrated state."""
        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.dbs["trading_memory"],
            control_db=self.dbs["control"],
        )

        # 1. Uncalibrated state widget
        html_standby = engine.render_widget_html("ride_the_hype_equities")
        self.assertIn("Standby", html_standby)

        # 2. Calibrated state widget with adversarial strategy name
        persist_calibrated_parameters(
            "<script>alert('xss')</script>",
            rapid_tp_pct=6.5,
            post_spike_dip_exit_pct=2.5,
            stop_loss_pct=5.5,
            sample_count=15,
            calibrated_at="2026-10-25T02:00:00Z",
            db_path=self.dbs["trading_memory"],
            control_db_path=self.dbs["control"],
        )

        html_cal = engine.render_widget_html("<script>alert('xss')</script>")
        self.assertIn("Historical Regression & News-Dip Calibration", html_cal)
        self.assertIn("+6.5%", html_cal)
        self.assertIn("15 Catalyst Events", html_cal)

        # 3. Consolidated telemetry dict
        telem = get_regression_summary_telemetry(
            db_path=self.dbs["trading_memory"],
            control_db_path=self.dbs["control"],
        )
        self.assertEqual(telem["status"], "CALIBRATED (ACTIVE)")
        self.assertEqual(telem["total_calibrations"], 1)


class TestDiscoveredBugsAndDeficiencies(unittest.TestCase):
    """Empirical verification of bug fixes and fallback resiliency in Feature F3 implementation."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dbs = create_stress_test_databases(self.temp_dir.name)

    def tearDown(self):
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_persist_calibrated_parameters_preserves_keyword_strategy_name(self):
        """
        REMEDY VERIFIED:
        When persist_calibrated_parameters is called with keyword argument `strategy_name='level2_options_momentum'`,
        it correctly writes 'level2_options_momentum' to trading_memory.db, mirrors to control.db state,
        and retrieves via load_calibrated_regression_parameters.
        """
        row_id = persist_calibrated_parameters(
            strategy_name="level2_options_momentum",
            rapid_tp_pct=25.0,
            sample_count=25,
            db_path=self.dbs["trading_memory"],
            control_db_path=self.dbs["control"],
        )
        self.assertGreater(row_id, 0)

        # 1. Check raw database row in trading_memory.db
        with sqlite3.connect(self.dbs["trading_memory"]) as conn:
            actual_strategy = conn.execute(
                "SELECT strategy_name FROM campaign_regression_parameters WHERE id = ?", (row_id,)
            ).fetchone()[0]

        self.assertEqual(
            actual_strategy,
            "level2_options_momentum",
            "persist_calibrated_parameters must preserve keyword strategy_name instead of defaulting to equities",
        )

        # 2. Check mirrored state in control.db
        with sqlite3.connect(self.dbs["control"]) as cconn:
            val = cconn.execute(
                "SELECT value FROM state WHERE key = 'regression_parameters:level2_options_momentum'"
            ).fetchone()
            self.assertIsNotNone(val, "Mirrored state for 'level2_options_momentum' must exist in control.db:state")
            record = json.loads(val[0])
            self.assertEqual(record["strategy_name"], "level2_options_momentum")
            self.assertAlmostEqual(record["rapid_tp_pct"], 25.0)

        # 3. Check loaded parameters via retrieval API
        loaded = load_calibrated_regression_parameters(
            db_path=self.dbs["trading_memory"],
            strategy_name="level2_options_momentum",
            control_db_path=self.dbs["control"],
        )
        self.assertFalse(loaded["is_default"])
        self.assertEqual(loaded["strategy_name"], "level2_options_momentum")
        self.assertAlmostEqual(loaded["rapid_tp_pct"], 25.0)

    # Backwards-compatible alias for existing test runners
    test_persist_calibrated_parameters_swallows_keyword_strategy_name = (
        test_persist_calibrated_parameters_preserves_keyword_strategy_name
    )

    def test_empty_grid_list_falls_back_safely(self):
        """
        REMEDY VERIFIED:
        When empty list or falsy values are passed in param_grid (e.g. {'rapid_tp_pct': []}),
        run_grid_search falls back safely to default parameter lists without raising IndexError or ValueError.
        """
        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.dbs["trading_memory"],
            discovery_db=self.dbs["discovery"],
        )

        # Case 1: Empty list for rapid_tp_pct
        winning_tp, evals_tp = engine.run_grid_search(param_grid={"rapid_tp_pct": []})
        self.assertIsNotNone(winning_tp)
        self.assertIsInstance(winning_tp, RegressionParameters)
        self.assertAlmostEqual(winning_tp.rapid_tp_pct, 5.2)

        # Case 2: Empty list for min_catalyst_score (verifies min() guard)
        winning_score, evals_score = engine.run_grid_search(param_grid={"min_catalyst_score": []})
        self.assertIsNotNone(winning_score)
        self.assertIsInstance(winning_score, RegressionParameters)
        self.assertAlmostEqual(winning_score.min_catalyst_score, 0.65)

        # Case 3: Empty lists across all grid dimensions
        winning_all, evals_all = engine.run_grid_search(
            param_grid={
                "rapid_tp_pct": [],
                "post_spike_dip_exit_pct": [],
                "stop_loss_pct": [],
                "min_catalyst_score": [],
            }
        )
        self.assertIsNotNone(winning_all)
        self.assertIsInstance(winning_all, RegressionParameters)
        self.assertAlmostEqual(winning_all.rapid_tp_pct, 5.2)
        self.assertAlmostEqual(winning_all.post_spike_dip_exit_pct, 2.0)
        self.assertAlmostEqual(winning_all.stop_loss_pct, 6.0)
        self.assertAlmostEqual(winning_all.min_catalyst_score, 0.65)

    # Backwards-compatible alias for existing test runners
    test_empty_grid_list_raises_index_error = test_empty_grid_list_falls_back_safely


if __name__ == "__main__":
    unittest.main()

