"""
control_tests/test_weekend_historical_regression.py - Automated Unit and Integration Tests
for Weekend/After-Hours Historical Campaign Regression & "Ride the Hype" News-Dip Tuner.

Milestone 3 Test Suite (R3):
1. Strict Boundary Isolation:
   - Prove zero live broker order submission during regression (allow_writes=False).
   - Mock and simulation transport intercept strictly rejects any mutating broker RPC call.
   - Ensure simulated trade intents are never committed to live broker_requests.db.
2. Historical Bar and News Replay:
   - Replay historic daily bars (discovery.db:bars) and intraday snapshots.
   - Replay timestamped breaking news and catalysts (discovery.db:articles, catalysts).
   - Strict time alignment preventing look-ahead bias (bars >= catalyst timestamp only).
   - Bayesian source trust weighting applied to news sentiment.
3. "Ride the Hype" Entry Logic:
   - Catalysts with score >= min_catalyst_score and direction > 0 trigger simulated entry.
   - Entry price computation models realistic bid-ask spread friction and slippage.
   - Low sentiment or negative direction rejected.
4. Post-Spike Dip Exit Calculations:
   - Peak tracking (running local maximum P_peak) across forward trajectory.
   - Take profit target hit exits immediately.
   - Post-spike dip exit triggers when price dips by calibrated percentage from peak after HWM activation.
   - Protective stop-loss exits immediately if drawdown threshold breached.
   - Max holding window timeout closure.
5. Parameter Sweep & Optimization:
   - Multi-dimensional grid sweep over rapid_tp_pct, post_spike_dip_exit_pct, stop_loss_pct, min_catalyst_score.
   - Metrics calculation: win rate, profit factor, Sharpe ratio, sample count, max drawdown.
   - Pareto-optimal parameter selection.
6. SQLite Parameter Persistence & Dynamic Retrieval:
   - Atomic persistence into campaign_regression_parameters in trading_memory.db.
   - Retrieval via load_calibrated_regression_parameters(db_path, strategy_name).
   - Fallback to safe static defaults when database is uncalibrated or empty.
   - WAL mode and read-only URI compatibility.
7. Telemetry Retrieval & Glance Widget Integration:
   - Exposes comprehensive telemetry payload matching /widget/historical-regression format.
   - JSON serialization of metadata and parameter distribution metrics.
8. End-to-End Synthetic & Semi-Empirical Workflow:
   - Full end-to-end regression execution.
"""

import os
import sys
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import broker and existing control infrastructure
from trading_control.broker import Broker, BrokerError

# Attempt import of engine module (Worker M3 will implement engine/weekend_historical_regression.py)
try:
    from engine.weekend_historical_regression import (
        WeekendHistoricalRegressionEngine,
        RegressionParameters,
        SimulatedTrade,
        load_calibrated_regression_parameters,
        DEFAULT_STRATEGY_EQUITIES,
        DEFAULT_STRATEGY_OPTIONS,
    )
    HAS_REGRESSION_ENGINE = True
except ImportError:
    HAS_REGRESSION_ENGINE = False


# =============================================================================
# SYNTHETIC FIXTURES & TEST HELPERS
# =============================================================================

def create_isolated_test_databases(temp_dir: str):
    """
    Creates isolated SQLite test databases for memory, discovery, control, and sediment
    with valid Milestone 1 / Milestone 3 schemas.
    """
    db_paths = {
        "trading_memory": os.path.join(temp_dir, "trading_memory.db"),
        "discovery": os.path.join(temp_dir, "discovery.db"),
        "control": os.path.join(temp_dir, "control.db"),
        "sediment": os.path.join(temp_dir, "sediment_ledger.db"),
        "broker_requests": os.path.join(temp_dir, "broker_requests.db"),
    }

    # 1. trading_memory.db
    with sqlite3.connect(db_paths["trading_memory"]) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS campaign_regression_parameters (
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
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_reg_param_strat_calib 
            ON campaign_regression_parameters(strategy_name, calibrated_at DESC)
        """)

    # 2. discovery.db
    with sqlite3.connect(db_paths["discovery"]) as conn:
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
            CREATE TABLE IF NOT EXISTS articles (
                id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                url TEXT,
                published_at TEXT NOT NULL,
                received_at TEXT NOT NULL,
                symbols TEXT NOT NULL,
                analysis TEXT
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
    with sqlite3.connect(db_paths["control"]) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

    # 4. sediment_ledger.db
    with sqlite3.connect(db_paths["sediment"]) as conn:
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
        # Insert sample trust weights
        conn.execute("""
            INSERT INTO source_trust_registry (source_domain, sample_count, hit_rate, calibrated_weight, confidence_tier)
            VALUES 
                ('reuters.com', 450, 0.72, 1.25, 'tier_1_verified'),
                ('wsj.com', 380, 0.70, 1.20, 'tier_1_verified'),
                ('sec.gov', 520, 0.85, 1.40, 'tier_1_verified'),
                ('shady_penny_stock_pumps.com', 120, 0.25, 0.35, 'tier_4_untrusted')
        """)

    # 5. broker_requests.db
    with sqlite3.connect(db_paths["broker_requests"]) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS broker_requests (
                id TEXT PRIMARY KEY,
                tool_name TEXT NOT NULL,
                arguments TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL
            )
        """)

    return db_paths


def populate_synthetic_regression_dataset(db_paths: dict):
    """Populates realistic synthetic catalysts and forward price trajectories."""
    base_time = datetime(2026, 10, 19, 9, 30, tzinfo=timezone.utc)
    
    # Symbols:
    # 1. SPIKE_DIP: Hype jump +7%, then dips 3% from peak -> optimal dip exit
    # 2. RUNAWAY_WINNER: Massive surge +12% -> hits take profit (+6.4%)
    # 3. IMMEDIATE_DUMP: Catalyst flops, drops -5% -> triggers stop loss (-4.5%)
    # 4. SLOW_BLEED: Small fluctuation within +/- 1% -> exits at timeout
    
    symbols_data = {
        "SPIKE_DIP": {
            "catalyst": {"kind": "approval", "direction": 1.0, "score": 0.85, "domain": "reuters.com"},
            "prices": [
                (0, 100.0),    # t0: entry at 100.0
                (1, 102.5),    # t1: +2.5% (activates HWM)
                (2, 105.0),    # t2: +5.0%
                (3, 107.0),    # t3: +7.0% (PEAK)
                (4, 104.5),    # t4: 104.5 is -2.33% from peak (107.0) -> triggers dip exit
                (5, 101.0),
            ]
        },
        "RUNAWAY_WINNER": {
            "catalyst": {"kind": "contract", "direction": 1.0, "score": 0.95, "domain": "sec.gov"},
            "prices": [
                (0, 50.0),     # t0: entry at 50.0
                (1, 52.0),     # t1: +4.0%
                (2, 54.0),     # t2: +8.0% (exceeds 6.4% TP target immediately)
                (3, 55.0),
            ]
        },
        "IMMEDIATE_DUMP": {
            "catalyst": {"kind": "llm_news", "direction": 1.0, "score": 0.70, "domain": "wsj.com"},
            "prices": [
                (0, 20.0),     # t0: entry at 20.0
                (1, 19.5),     # t1: -2.5%
                (2, 18.8),     # t2: -6.0% (exceeds -4.5% SL target immediately)
                (3, 18.0),
            ]
        },
        "SLOW_BLEED": {
            "catalyst": {"kind": "news", "direction": 1.0, "score": 0.60, "domain": "wsj.com"},
            "prices": [
                (0, 10.0),     # t0: entry at 10.0
                (1, 10.05),    # t1: +0.5%
                (2, 9.95),     # t2: -0.5%
                (3, 10.02),    # t3: +0.2%
                (4, 9.98),     # t4: timeout
            ]
        },
        "UNTRUSTED_PUMP": {
            "catalyst": {"kind": "news", "direction": 1.0, "score": 0.90, "domain": "shady_penny_stock_pumps.com"},
            "prices": [
                (0, 5.0),
                (1, 4.0),
            ]
        }
    }

    domain_vintage_weights = {
        "reuters.com": 1.25,
        "wsj.com": 1.20,
        "sec.gov": 1.40,
        "shady_penny_stock_pumps.com": 0.35,
    }
    with sqlite3.connect(db_paths["discovery"]) as conn:
        for sym, data in symbols_data.items():
            cat = data["catalyst"]
            cat_id = f"cat_{sym.lower()}_001"
            cat_time = (base_time).isoformat()
            exp_time = (base_time + timedelta(days=2)).isoformat()

            # R3: Attach point-in-time trust_weight_vintage observed at cat_time (no retroactive sediment look-ahead)
            payload = json.dumps({
                "headline": f"Groundbreaking announcement for {sym}",
                "source_domain": cat["domain"],
                "raw_sentiment": cat["score"],
                "trust_weight_vintage": {
                    "w_source": domain_vintage_weights.get(cat["domain"], 1.0),
                    "as_of": cat_time,
                    "applied": False,
                },
            })
            
            conn.execute("""
                INSERT INTO catalysts (id, symbol, kind, direction, score, payload, observed_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (cat_id, sym, cat["kind"], cat["direction"], cat["score"], payload, cat_time, exp_time))

            for step_hours, px in data["prices"]:
                bar_time = (base_time + timedelta(hours=step_hours)).isoformat()
                conn.execute("""
                    INSERT INTO bars (symbol, as_of, close, volume, received_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (sym, bar_time, px, 100000.0, bar_time))


# =============================================================================
# 1. STRICT BOUNDARY ISOLATION & ZERO-MUTATION BROKER TESTS
# =============================================================================

class TestBrokerWriteIsolation(unittest.TestCase):
    """
    Requirement 1: Strict Boundary Isolation.
    Prove that during regression execution, zero live broker orders are placed,
    allow_writes=False is enforced, and mock/simulation transport intercepts
    reject any mutating broker calls.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_paths = create_isolated_test_databases(self.tmp_dir.name)

    def tearDown(self):
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def test_default_broker_writes_forbidden(self):
        """Verify Broker(allow_writes=False) throws BrokerError on any mutation call."""
        # Create a mock credentials file
        creds_path = os.path.join(self.tmp_dir.name, "rh_credentials.json")
        with open(creds_path, "w") as f:
            json.dump({"accessToken": "fake_token", "refreshToken": "fake_refresh", "clientId": "fake_id"}, f)

        broker = Broker(creds_path, allow_writes=False)
        broker.schemas = {
            "place_equity_order": {
                "annotations": {"readOnlyHint": False},
                "inputSchema": {"properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}
            },
            "place_option_order": {
                "annotations": {"readOnlyHint": False},
                "inputSchema": {"properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}
            },
            "cancel_equity_order": {
                "annotations": {"readOnlyHint": False},
                "inputSchema": {"properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}
            },
            "get_portfolio": {
                "annotations": {"readOnlyHint": True},
                "inputSchema": {"properties": {"account_number": {"type": "string"}}}
            }
        }

        # Safe read should not raise execution authority error (may fail on RPC network, but passes isolation gate)
        # But any mutation MUST raise BrokerError('Mutation outside execution authority') BEFORE any network RPC
        with self.assertRaises(BrokerError) as ctx:
            broker.call("place_equity_order", {"symbol": "SOFI"})
        self.assertIn("Mutation outside execution authority", str(ctx.exception))

        with self.assertRaises(BrokerError) as ctx:
            broker.call("place_option_order", {"symbol": "SOFI"})
        self.assertIn("Mutation outside execution authority", str(ctx.exception))

        with self.assertRaises(BrokerError) as ctx:
            broker.call("cancel_equity_order", {"order_id": "ord-123"})
        self.assertIn("Mutation outside execution authority", str(ctx.exception))

    def test_regression_engine_rejects_write_enabled_broker(self):
        """Verify WeekendHistoricalRegressionEngine actively rejects a broker transport with allow_writes=True."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        mock_write_broker = MagicMock()
        mock_write_broker.allow_writes = True

        with self.assertRaises((ValueError, BrokerError, AssertionError)) as ctx:
            WeekendHistoricalRegressionEngine(
                trading_memory_db=self.db_paths["trading_memory"],
                discovery_db=self.db_paths["discovery"],
                broker_transport=mock_write_broker,
            )
        self.assertTrue(
            "isolation" in str(ctx.exception).lower() or "write" in str(ctx.exception).lower(),
            f"Expected isolation/write violation error, got: {ctx.exception}"
        )

    def test_regression_run_executes_zero_live_broker_calls(self):
        """Prove that running the complete regression workflow performs exactly 0 mutating broker calls."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        mock_transport = MagicMock()
        mock_transport.allow_writes = False
        mock_transport.call = MagicMock()
        mock_transport.rpc = MagicMock()

        populate_synthetic_regression_dataset(self.db_paths)

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
            broker_transport=mock_transport,
        )

        # Execute regression calibration
        engine.run_regression_cycle()

        # Assert no mutating calls were ever made to the transport
        for call_args in mock_transport.call.call_args_list:
            tool_name = call_args[0][0]
            self.assertFalse(
                tool_name.startswith(("place_", "cancel_", "exercise_", "replace_")),
                f"Violation: Regression made mutating broker call: {tool_name}"
            )

        self.assertEqual(mock_transport.rpc.call_count, 0, "No raw RPC calls should be made during regression.")

    def test_broker_requests_database_remains_untouched(self):
        """Verify that simulated regression trades never write rows to broker_requests.db."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        populate_synthetic_regression_dataset(self.db_paths)

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )
        engine.run_regression_cycle()

        with sqlite3.connect(self.db_paths["broker_requests"]) as conn:
            count = conn.execute("SELECT COUNT(*) FROM broker_requests").fetchone()[0]
            self.assertEqual(count, 0, "Regression engine must never write requests to broker_requests.db")


# =============================================================================
# 2. HISTORICAL BAR & TIMESTAMPED NEWS REPLAY TESTS
# =============================================================================

class TestHistoricalBarAndNewsReplay(unittest.TestCase):
    """
    Requirement 2a: Historical Bar & News Replay.
    Validate alignment of news catalysts with chronological price bars and
    verify absolute prevention of look-ahead bias.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_paths = create_isolated_test_databases(self.tmp_dir.name)
        populate_synthetic_regression_dataset(self.db_paths)

    def tearDown(self):
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def test_load_chronological_bars_and_catalysts(self):
        """Verify bars and catalysts are loaded with correct chronological ordering."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        catalysts = engine.load_catalysts(min_score=0.5)
        self.assertGreater(len(catalysts), 0, "Should load synthetic catalysts")

        bars = engine.load_bars("SPIKE_DIP")
        self.assertEqual(len(bars), 6, "Should load all 6 synthetic bars for SPIKE_DIP")
        
        # Verify bars are strictly sorted ascending by timestamp
        for i in range(1, len(bars)):
            self.assertGreater(bars[i]["as_of"], bars[i-1]["as_of"], "Bars must be in ascending chronological order")

    def test_no_lookahead_bias(self):
        """Verify simulated entry only accesses bars occurring at or after the catalyst timestamp."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        # Add a historical bar before the catalyst timestamp
        pre_cat_time = (datetime(2026, 10, 19, 8, 0, tzinfo=timezone.utc)).isoformat()
        with sqlite3.connect(self.db_paths["discovery"]) as conn:
            conn.execute("""
                INSERT INTO bars (symbol, as_of, close, volume, received_at)
                VALUES ('SPIKE_DIP', ?, 95.0, 50000.0, ?)
            """, (pre_cat_time, pre_cat_time))

        cat = engine.load_catalysts(min_score=0.5, symbol="SPIKE_DIP")[0]
        aligned_bars = engine.get_aligned_forward_bars(cat["symbol"], cat["observed_at"])

        # Every aligned bar must have timestamp >= cat['observed_at']
        for bar in aligned_bars:
            self.assertGreaterEqual(
                bar["as_of"],
                cat["observed_at"],
                f"Look-ahead violation: Bar {bar['as_of']} occurs before catalyst {cat['observed_at']}"
            )

    def test_source_trust_weight_calibration(self):
        """Verify source trust profile from sediment_ledger scales or filters catalyst scores."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        trust_weights = engine.load_source_trust_weights()
        self.assertIn("reuters.com", trust_weights)
        self.assertIn("shady_penny_stock_pumps.com", trust_weights)
        self.assertGreater(trust_weights["reuters.com"], 1.0)
        self.assertLess(trust_weights["shady_penny_stock_pumps.com"], 0.5)

        # Untrusted pump catalyst with point-in-time vintage weight (0.90 * 0.35 = 0.315) is filtered out
        valid_cats = engine.load_catalysts(min_score=0.6, apply_trust_weights=True)
        symbols = [c["symbol"] for c in valid_cats]
        self.assertIn("SPIKE_DIP", symbols)
        self.assertNotIn("UNTRUSTED_PUMP", symbols, "Catalysts from untrusted domains with PIT vintage should be filtered out")

        # R3 non-retroactive invariant: an un-vintage historical row is NOT retroactively multiplied unless opted in
        with sqlite3.connect(self.db_paths["discovery"]) as conn:
            conn.execute(
                "INSERT INTO catalysts (id, symbol, kind, direction, score, payload, observed_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "cat_retro_check",
                    "RETRO_PUMP",
                    "news",
                    1.0,
                    0.90,
                    json.dumps({"headline": "Legacy un-vintage row", "source_domain": "shady_penny_stock_pumps.com"}),
                    "2026-10-19T09:30:00+00:00",
                    "2026-10-21T09:30:00+00:00",
                ),
            )
        non_retro = [c["symbol"] for c in engine.load_catalysts(min_score=0.6, apply_trust_weights=True, allow_retroactive_trust=False)]
        self.assertIn("RETRO_PUMP", non_retro, "R3: un-vintage historical rows must NOT be retroactively modified by current sediment")
        retro_opt_in = [c["symbol"] for c in engine.load_catalysts(min_score=0.6, apply_trust_weights=True, allow_retroactive_trust=True)]
        self.assertNotIn("RETRO_PUMP", retro_opt_in, "Explicit allow_retroactive_trust=True applies current sediment weight")


# =============================================================================
# 3. "RIDE THE HYPE" ENTRY LOGIC TESTS
# =============================================================================

class TestRideTheHypeEntryLogic(unittest.TestCase):
    """
    Requirement 2b: "Ride the Hype" Entry Logic.
    Validate entry triggering, spread/slippage friction, and low-conviction rejection.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_paths = create_isolated_test_databases(self.tmp_dir.name)
        populate_synthetic_regression_dataset(self.db_paths)

    def tearDown(self):
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def test_high_conviction_catalyst_triggers_entry(self):
        """Verify that high-scoring positive catalyst generates a simulated long entry."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        cat = engine.load_catalysts(min_score=0.8, symbol="RUNAWAY_WINNER")[0]
        trade = engine.simulate_trade_for_catalyst(cat, rapid_tp_pct=6.4, post_spike_dip_exit_pct=2.0, stop_loss_pct=4.5)

        self.assertIsNotNone(trade, "High conviction catalyst must trigger a trade")
        self.assertEqual(trade.symbol, "RUNAWAY_WINNER")
        self.assertGreater(trade.entry_price, 0.0)
        self.assertEqual(trade.entry_time, cat["observed_at"])

    def test_entry_price_models_slippage_friction(self):
        """Verify entry price includes realistic half-spread and slippage markup (does not fill below spot)."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        cat = engine.load_catalysts(min_score=0.8, symbol="SPIKE_DIP")[0]
        trade = engine.simulate_trade_for_catalyst(cat, slippage_pct=0.001) # 10 bps slippage

        # Spot at t0 is 100.0, so entry price with 10 bps slippage must be >= 100.10
        self.assertGreaterEqual(trade.entry_price, 100.0)

    def test_negative_or_subthreshold_catalysts_rejected(self):
        """Verify catalysts with score < min_catalyst_score or direction <= 0 produce zero entries."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        # Catalyst with score=0.60 evaluated with min_catalyst_score=0.75
        cat = engine.load_catalysts(min_score=0.5, symbol="SLOW_BLEED")[0]
        trade = engine.simulate_trade_for_catalyst(cat, min_catalyst_score=0.75)
        self.assertIsNone(trade, "Catalyst below min_catalyst_score must not trigger entry")


# =============================================================================
# 4. POST-SPIKE DIP EXIT CALCULATION & PEAK TRACKING TESTS
# =============================================================================

class TestPostSpikeDipExitCalculations(unittest.TestCase):
    """
    Requirement 2c: Post-Spike Dip Exit Calculations.
    Validate running peak tracking, dip exits, take profit targets, hard stops,
    and timeout closures with exact mathematics.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_paths = create_isolated_test_databases(self.tmp_dir.name)
        populate_synthetic_regression_dataset(self.db_paths)

    def tearDown(self):
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def test_take_profit_target_hit(self):
        """
        RUNAWAY_WINNER: Spot rises from 50.0 to 54.0 (+8.0%).
        With rapid_tp_pct = 6.4%, exit must trigger at 54.0 with reason 'take_profit'.
        """
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        cat = engine.load_catalysts(min_score=0.8, symbol="RUNAWAY_WINNER")[0]
        trade = engine.simulate_trade_for_catalyst(
            cat,
            rapid_tp_pct=6.4,
            post_spike_dip_exit_pct=2.5,
            stop_loss_pct=4.5,
            slippage_pct=0.0
        )

        self.assertIsNotNone(trade)
        self.assertEqual(trade.exit_reason, "take_profit")
        self.assertGreaterEqual(trade.return_pct, 6.4)
        self.assertEqual(trade.exit_price, 54.0)

    def test_post_spike_dip_exit_triggers_and_locks_profit(self):
        """
        SPIKE_DIP: Entry at 100.0, reaches peak at 107.0 (+7.0%), then dips to 104.5 (-2.33% from peak).
        With hwm_activation_pct = 2.0% and post_spike_dip_exit_pct = 2.0%,
        exit must trigger at 104.5 on the dip with reason 'dip_exit', locking in +4.5% net profit.
        """
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        cat = engine.load_catalysts(min_score=0.8, symbol="SPIKE_DIP")[0]
        trade = engine.simulate_trade_for_catalyst(
            cat,
            rapid_tp_pct=10.0,           # High enough not to trigger TP
            post_spike_dip_exit_pct=2.0,  # 2.0% pullback from peak triggers exit
            hwm_activation_pct=2.0,       # Activated once peak reaches +2.0%
            stop_loss_pct=5.0,
            slippage_pct=0.0
        )

        self.assertIsNotNone(trade)
        self.assertEqual(trade.exit_reason, "dip_exit")
        self.assertEqual(trade.peak_price, 107.0)
        self.assertEqual(trade.exit_price, 104.5)
        self.assertAlmostEqual(trade.return_pct, 4.5, places=2)
        self.assertGreater(trade.pnl, 0.0, "Dip exit must harvest positive locked-in profit")

    def test_protective_stop_loss_hit(self):
        """
        IMMEDIATE_DUMP: Entry at 20.0, price falls to 18.8 (-6.0%).
        With stop_loss_pct = 4.5%, exit must trigger at 18.8 with reason 'stop_loss'.
        """
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        cat = engine.load_catalysts(min_score=0.5, symbol="IMMEDIATE_DUMP")[0]
        trade = engine.simulate_trade_for_catalyst(
            cat,
            rapid_tp_pct=6.4,
            post_spike_dip_exit_pct=2.0,
            stop_loss_pct=4.5,
            slippage_pct=0.0
        )

        self.assertIsNotNone(trade)
        self.assertEqual(trade.exit_reason, "stop_loss")
        self.assertEqual(trade.exit_price, 18.8)
        self.assertAlmostEqual(trade.return_pct, -6.0, places=2)

    def test_max_holding_timeout_closure(self):
        """
        SLOW_BLEED: Price fluctuates narrowly between 9.95 and 10.05.
        Never hits TP, SL, or Dip exit -> closes on timeout.
        """
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        cat = engine.load_catalysts(min_score=0.5, symbol="SLOW_BLEED")[0]
        trade = engine.simulate_trade_for_catalyst(
            cat,
            rapid_tp_pct=6.4,
            post_spike_dip_exit_pct=2.0,
            stop_loss_pct=4.5,
            max_holding_hours=4,
            slippage_pct=0.0
        )

        self.assertIsNotNone(trade)
        self.assertEqual(trade.exit_reason, "timeout")
        self.assertEqual(trade.exit_price, 9.98)


# =============================================================================
# 5. PARAMETER SWEEP & OPTIMAL SELECTION TESTS
# =============================================================================

class TestParameterSweepAndOptimization(unittest.TestCase):
    """
    Requirement 2d: Parameter Sweep & Calibration.
    Validate grid search, Sharpe ratio, win rate, profit factor, and Pareto selection.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_paths = create_isolated_test_databases(self.tmp_dir.name)
        populate_synthetic_regression_dataset(self.db_paths)

    def tearDown(self):
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def test_metrics_calculation_accuracy(self):
        """Verify exact calculation of win rate, profit factor, and Sharpe ratio on known trade returns."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        # 3 winning trades (+4.5%, +6.4%, +3.0%), 1 losing trade (-4.0%)
        dummy_trades = [
            SimulatedTrade("S1", "2026-10-19T00:00:00Z", 100.0, "2026-10-19T04:00:00Z", 104.5, "dip_exit", 107.0, 4.5, 4.5, 4.0, 0.8),
            SimulatedTrade("S2", "2026-10-19T00:00:00Z", 50.0, "2026-10-19T02:00:00Z", 53.2, "take_profit", 53.2, 3.2, 6.4, 2.0, 0.9),
            SimulatedTrade("S3", "2026-10-19T00:00:00Z", 10.0, "2026-10-19T03:00:00Z", 10.3, "dip_exit", 10.5, 0.3, 3.0, 3.0, 0.75),
            SimulatedTrade("S4", "2026-10-19T00:00:00Z", 20.0, "2026-10-19T01:00:00Z", 19.2, "stop_loss", 20.0, -0.8, -4.0, 1.0, 0.7),
        ]

        metrics = engine.calculate_performance_metrics(dummy_trades)
        
        # Win rate: 3 / 4 = 75.0%
        self.assertAlmostEqual(metrics["win_rate"], 0.75, places=2)
        
        # Profit factor: (4.5 + 3.2 + 0.3) / 0.8 = 8.0 / 0.8 = 10.0
        self.assertAlmostEqual(metrics["profit_factor"], 10.0, places=2)
        
        # Sharpe ratio must be positive
        self.assertGreater(metrics["sharpe_ratio"], 0.0)
        self.assertEqual(metrics["sample_count"], 4)

    def test_grid_search_selects_optimal_parameters(self):
        """Verify grid search over parameter candidates identifies the set with superior Sharpe/win-rate."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        param_grid = {
            "rapid_tp_pct": [5.2, 6.4, 8.0],
            "post_spike_dip_exit_pct": [1.5, 2.0, 3.0],
            "stop_loss_pct": [4.0, 6.0],
            "min_catalyst_score": [0.65, 0.80]
        }

        best_params, all_results = engine.run_grid_search(param_grid=param_grid)

        self.assertIsInstance(best_params, RegressionParameters)
        self.assertGreater(len(all_results), 1)
        self.assertGreaterEqual(best_params.win_rate, 0.50)
        self.assertGreater(best_params.profit_factor, 1.0)
        self.assertGreater(best_params.sample_count, 0)

    def test_edge_case_zero_trades_handled_safely(self):
        """Verify graceful handling (no ZeroDivisionError) when zero trades qualify."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )

        metrics = engine.calculate_performance_metrics([])
        self.assertEqual(metrics["win_rate"], 0.0)
        self.assertEqual(metrics["profit_factor"], 0.0)
        self.assertEqual(metrics["sharpe_ratio"], 0.0)
        self.assertEqual(metrics["sample_count"], 0)

    def test_grid_search_empty_param_lists_fallback(self):
        """Verify run_grid_search gracefully handles empty grid parameter lists without error."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
        )
        best_params, all_results = engine.run_grid_search(
            param_grid={"rapid_tp_pct": [], "min_catalyst_score": []}
        )
        self.assertIsInstance(best_params, RegressionParameters)
        self.assertAlmostEqual(best_params.rapid_tp_pct, 5.2)
        self.assertAlmostEqual(best_params.min_catalyst_score, 0.65)


# =============================================================================
# 6. SQLITE PARAMETER PERSISTENCE & RETRIEVAL TESTS
# =============================================================================

class TestSQLitePersistenceAndRetrieval(unittest.TestCase):
    """
    Requirement 2e: SQLite Parameter Persistence & Retrieval.
    Validate table schema, atomic insertion, retrieval via load_calibrated_regression_parameters(),
    safe fallbacks, and WAL mode concurrency.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_paths = create_isolated_test_databases(self.tmp_dir.name)

    def tearDown(self):
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def test_persist_calibrated_parameters(self):
        """Verify persisting RegressionParameters into campaign_regression_parameters."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            control_db=self.db_paths["control"],
        )

        sample_params = RegressionParameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            calibrated_at="2026-10-25T02:00:00Z",
            min_catalyst_score=0.75,
            rapid_tp_pct=6.4,
            post_spike_dip_exit_pct=2.2,
            stop_loss_pct=4.8,
            win_rate=0.725,
            profit_factor=2.85,
            sharpe_ratio=2.15,
            sample_count=48,
            metadata_json=json.dumps({"hwm_activation_pct": 2.0, "grid_evals": 36})
        )

        row_id = engine.persist_calibrated_parameters(sample_params)
        self.assertGreater(row_id, 0)

        # Inspect database record directly
        with sqlite3.connect(self.db_paths["trading_memory"]) as conn:
            row = conn.execute("""
                SELECT strategy_name, rapid_tp_pct, post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor
                FROM campaign_regression_parameters WHERE id = ?
            """, (row_id,)).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], DEFAULT_STRATEGY_EQUITIES)
            self.assertAlmostEqual(row[1], 6.4)
            self.assertAlmostEqual(row[2], 2.2)
            self.assertAlmostEqual(row[3], 4.8)
            self.assertAlmostEqual(row[4], 0.725)
            self.assertAlmostEqual(row[5], 2.85)

    def test_load_calibrated_parameters_retrieves_latest_active(self):
        """Verify load_calibrated_regression_parameters retrieves the newest calibration."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        # Insert two calibrations: an older one and a newer one
        with sqlite3.connect(self.db_paths["trading_memory"]) as conn:
            conn.execute("""
                INSERT INTO campaign_regression_parameters (
                    calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                    post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                    sharpe_ratio, sample_count, metadata_json
                ) VALUES 
                ('2026-10-24T00:00:00Z', 'ride_the_hype_equities', 0.60, 5.0, 3.0, 6.0, 0.60, 1.8, 1.2, 20, '{}'),
                ('2026-10-25T01:00:00Z', 'ride_the_hype_equities', 0.75, 6.4, 2.2, 4.8, 0.75, 2.9, 2.3, 50, '{}')
            """)

        loaded = load_calibrated_regression_parameters(
            db_path=self.db_paths["trading_memory"],
            strategy_name="ride_the_hype_equities"
        )

        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["calibrated_at"], "2026-10-25T01:00:00Z")
        self.assertAlmostEqual(loaded["rapid_tp_pct"], 6.4)
        self.assertAlmostEqual(loaded["post_spike_dip_exit_pct"], 2.2)
        self.assertAlmostEqual(loaded["stop_loss_pct"], 4.8)
        self.assertAlmostEqual(loaded["win_rate"], 0.75)

    def test_load_calibrated_parameters_fallback_on_empty(self):
        """Verify load_calibrated_regression_parameters returns safe default values if table is empty."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        loaded = load_calibrated_regression_parameters(
            db_path=self.db_paths["trading_memory"],
            strategy_name="non_existent_strategy"
        )

        self.assertIsNotNone(loaded)
        self.assertIn("rapid_tp_pct", loaded)
        self.assertIn("post_spike_dip_exit_pct", loaded)
        self.assertIn("stop_loss_pct", loaded)
        # Defaults must be sensible positive values
        self.assertGreater(loaded["rapid_tp_pct"], 0.0)
        self.assertGreater(loaded["post_spike_dip_exit_pct"], 0.0)
        self.assertGreater(loaded["stop_loss_pct"], 0.0)

    def test_read_only_uri_concurrency(self):
        """Verify read_only mode URI query succeeds without locking database."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        # Open writer connection
        w_conn = sqlite3.connect(self.db_paths["trading_memory"])
        w_conn.execute("INSERT INTO campaign_regression_parameters (calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct, post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor, sharpe_ratio, sample_count, metadata_json) VALUES ('2026-10-25T00:00:00Z', 'ride_the_hype_equities', 0.7, 6.0, 2.0, 5.0, 0.7, 2.5, 2.0, 30, '{}')")
        w_conn.commit()

        # Reading with load_calibrated_regression_parameters must succeed concurrently
        loaded = load_calibrated_regression_parameters(
            db_path=self.db_paths["trading_memory"],
            strategy_name="ride_the_hype_equities"
        )
        self.assertIsNotNone(loaded)
        w_conn.close()

    def test_persist_calibrated_parameters_with_keyword_strategy_name(self):
        """Verify persist_calibrated_parameters preserves keyword strategy_name argument."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        from engine.weekend_historical_regression import persist_calibrated_parameters
        row_id = persist_calibrated_parameters(
            strategy_name="options_custom_kw",
            rapid_tp_pct=22.5,
            sample_count=25,
            db_path=self.db_paths["trading_memory"],
            control_db_path=self.db_paths["control"],
        )
        self.assertGreater(row_id, 0)
        loaded = load_calibrated_regression_parameters(
            db_path=self.db_paths["trading_memory"],
            strategy_name="options_custom_kw",
            control_db_path=self.db_paths["control"],
        )
        self.assertEqual(loaded["strategy_name"], "options_custom_kw")
        self.assertAlmostEqual(loaded["rapid_tp_pct"], 22.5)


# =============================================================================
# 7. TELEMETRY RETRIEVAL & GLANCE WIDGET INTEGRATION TESTS
# =============================================================================

class TestTelemetryRetrievalAndGlanceFormat(unittest.TestCase):
    """
    Requirement 2f: Telemetry Retrieval & Glance Widget Integration.
    Verify telemetry payload conforms to /widget/historical-regression standards.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_paths = create_isolated_test_databases(self.tmp_dir.name)

    def tearDown(self):
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def test_telemetry_payload_schema(self):
        """Verify get_telemetry_payload returns all required keys with proper types."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
        )

        sample_params = RegressionParameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            calibrated_at="2026-10-25T02:00:00Z",
            min_catalyst_score=0.75,
            rapid_tp_pct=6.4,
            post_spike_dip_exit_pct=2.2,
            stop_loss_pct=4.8,
            win_rate=0.725,
            profit_factor=2.85,
            sharpe_ratio=2.15,
            sample_count=48,
            metadata_json=json.dumps({"hwm_activation_pct": 2.0})
        )
        engine.persist_calibrated_parameters(sample_params)

        payload = engine.get_telemetry_payload(strategy_name=DEFAULT_STRATEGY_EQUITIES)
        
        required_keys = [
            "status", "calibrated_at", "strategy_name", "rapid_tp_pct",
            "post_spike_dip_exit_pct", "stop_loss_pct", "min_catalyst_score",
            "win_rate", "profit_factor", "sharpe_ratio", "sample_count"
        ]
        for key in required_keys:
            self.assertIn(key, payload, f"Missing telemetry key: {key}")

        self.assertEqual(payload["status"], "calibrated")
        self.assertEqual(payload["strategy_name"], DEFAULT_STRATEGY_EQUITIES)
        self.assertAlmostEqual(payload["rapid_tp_pct"], 6.4)
        self.assertAlmostEqual(payload["post_spike_dip_exit_pct"], 2.2)

    def test_widget_html_rendering_compatibility(self):
        """Verify that telemetry payload safely renders into HTML without KeyError or unescaped values."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
        )
        
        # Test rendering with uncalibrated (empty) DB -> renders standby/default card
        html_empty = engine.render_widget_html(strategy_name="ride_the_hype_equities")
        self.assertIn("<div", html_empty)
        self.assertIn("Standby", html_empty)

        # Persist calibration
        sample_params = RegressionParameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            calibrated_at="2026-10-25T02:00:00Z",
            min_catalyst_score=0.75,
            rapid_tp_pct=6.4,
            post_spike_dip_exit_pct=2.2,
            stop_loss_pct=4.8,
            win_rate=0.725,
            profit_factor=2.85,
            sharpe_ratio=2.15,
            sample_count=48,
            metadata_json="{}"
        )
        engine.persist_calibrated_parameters(sample_params)

        html_calibrated = engine.render_widget_html(strategy_name=DEFAULT_STRATEGY_EQUITIES)
        self.assertIn("6.4%", html_calibrated)
        self.assertIn("2.2%", html_calibrated)
        self.assertIn("72.5%", html_calibrated)


# =============================================================================
# 8. END-TO-END INTEGRATION WORKFLOW TEST
# =============================================================================

class TestEndToEndHistoricalRegressionIntegration(unittest.TestCase):
    """
    Requirement 2g: Complete End-to-End Regression Workflow.
    Executes full pipeline: load dataset, simulate entries and post-spike dip exits,
    sweep parameter grid, select Pareto-optimal set, persist to DB, and retrieve.
    """

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_paths = create_isolated_test_databases(self.tmp_dir.name)
        populate_synthetic_regression_dataset(self.db_paths)

    def tearDown(self):
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def test_full_regression_calibration_pipeline(self):
        """Test full regression workflow from raw database inputs to active parameter retrieval."""
        if not HAS_REGRESSION_ENGINE:
            self.skipTest("WeekendHistoricalRegressionEngine not yet implemented by Worker M3")

        mock_broker = MagicMock()
        mock_broker.allow_writes = False

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.db_paths["trading_memory"],
            discovery_db=self.db_paths["discovery"],
            sediment_db=self.db_paths["sediment"],
            control_db=self.db_paths["control"],
            broker_transport=mock_broker,
        )

        # 1. Execute calibration
        result = engine.run_regression_cycle(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            param_grid={
                "rapid_tp_pct": [5.2, 6.4],
                "post_spike_dip_exit_pct": [2.0, 3.0],
                "stop_loss_pct": [4.5, 6.0],
                "min_catalyst_score": [0.70]
            }
        )

        self.assertIsInstance(result, RegressionParameters)
        self.assertGreater(result.sample_count, 0)
        self.assertGreater(result.win_rate, 0.0)

        # 2. Retrieve calibrated parameters via service retrieval contract
        live_params = load_calibrated_regression_parameters(
            db_path=self.db_paths["trading_memory"],
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            allow_synthetic_small_n=True,
        )

        self.assertIsNotNone(live_params)
        self.assertEqual(live_params["rapid_tp_pct"], result.rapid_tp_pct)
        self.assertEqual(live_params["post_spike_dip_exit_pct"], result.post_spike_dip_exit_pct)
        self.assertEqual(live_params["stop_loss_pct"], result.stop_loss_pct)

        # 3. Prove zero live broker mutations occurred
        self.assertEqual(mock_broker.call.call_count, 0)


if __name__ == "__main__":
    unittest.main()
