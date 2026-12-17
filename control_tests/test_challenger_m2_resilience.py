"""
test_challenger_m2_resilience.py - Adversarial Verification Harness for Milestone 2

Empirical Challenger verification of:
1. Transient Quote Failure Resilience:
   - Network timeouts / HTTP 503 / connection drops from get_quotes
   - Empty quote batch responses
   - Multi-position partial quote outages
   - 10-cycle intermittent quote failure resilience
   - Preservation of options_positions rows, high watermarks, marks, stops, and targets
   - Suppression of premature exit orders during quote outages
2. Legacy Schema DDL Migration:
   - Pre-existing options_positions table lacking delta column (legacy 18-column schema)
   - Dynamic ALTER TABLE execution during sync_options_positions_to_db()
   - Idempotency across repeated sync calls without duplicate column errors
   - Preservation of existing rows and accurate persistence of new delta values
3. SQLite File Lock Release on Windows:
   - 100 rapid successive cycles without leaking open database connections
   - Zero WinError 32 PermissionError violations upon post-cycle file rename/unlink
   - Multithreaded concurrent read access during rapid write cycles
   - NLP catalyst extractor connection cleanup verification
"""

import os
import sys
import uuid
import time
import sqlite3
import tempfile
import unittest
import threading
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

# Ensure repository root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import options_live_runner
import engine.nlp_catalyst_extractor as nce


class BaseResilienceTest(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.test_db_path = os.path.join(self.tmp_dir.name, "test_trading_memory.db")
        self.orig_db_path = options_live_runner.DB_PATH
        options_live_runner.DB_PATH = self.test_db_path

    def tearDown(self):
        options_live_runner.DB_PATH = self.orig_db_path
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def _init_positions_table(self):
        """Initializes options_positions table with full modern schema including delta."""
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS options_positions (
                instrument_id TEXT PRIMARY KEY,
                symbol TEXT,
                strategy TEXT,
                option_type TEXT,
                strike REAL,
                expiration_date TEXT,
                side TEXT,
                quantity INTEGER,
                average_open_price REAL,
                current_mark REAL,
                unrealized_pnl REAL,
                unrealized_pnl_pct REAL,
                collateral_locked REAL,
                high_watermark REAL,
                stop_loss REAL,
                take_profit REAL,
                created_at TEXT,
                updated_at TEXT,
                delta REAL DEFAULT 0.0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS options_trades (
                order_id TEXT PRIMARY KEY,
                ref_id TEXT,
                symbol TEXT,
                strategy TEXT,
                option_type TEXT,
                strike REAL,
                expiration_date TEXT,
                side TEXT,
                position_effect TEXT,
                quantity INTEGER,
                limit_price REAL,
                fill_price REAL,
                direction TEXT,
                premium_total REAL,
                collateral_locked REAL,
                pop REAL,
                delta REAL,
                iv REAL,
                status TEXT,
                created_at TEXT,
                closed_at TEXT,
                realized_pnl REAL
            )
        """)
        conn.commit()
        conn.close()

    def _init_legacy_positions_table(self):
        """Initializes options_positions table with legacy 18-column schema LACKING delta."""
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS options_positions (
                instrument_id TEXT PRIMARY KEY,
                symbol TEXT,
                strategy TEXT,
                option_type TEXT,
                strike REAL,
                expiration_date TEXT,
                side TEXT,
                quantity INTEGER,
                average_open_price REAL,
                current_mark REAL,
                unrealized_pnl REAL,
                unrealized_pnl_pct REAL,
                collateral_locked REAL,
                high_watermark REAL,
                stop_loss REAL,
                take_profit REAL,
                created_at TEXT,
                updated_at TEXT
            )
        """)
        conn.commit()
        conn.close()

    def _create_mock_bridge(self, open_positions, quotes=None, resting_orders=None, cash=500.0, equity=3000.0):
        bridge = MagicMock()
        bridge.is_live = True
        bridge.account_number = "YOUR_RH_ACCOUNT_ID"
        bridge.get_portfolio.return_value = {
            "total_value": equity,
            "cash": cash,
            "buying_power": cash
        }
        bridge.get_positions.return_value = open_positions
        bridge.get_positions_snapshot.return_value = {
            "positions": open_positions,
            "authoritative": True,
            "complete": True,
            "source": "live_broker",
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "generation": 1,
        }
        bridge.get_orders.return_value = resting_orders or []
        bridge.review_order.return_value = {"order_checks": {}}
        bridge.place_order.return_value = {"id": f"ord-exit-{uuid.uuid4().hex[:8]}", "state": "filled"}
        bridge.get_quotes.return_value = quotes or []
        return bridge


# =============================================================================
# PART 1: ADVERSARIAL TRANSIENT QUOTE FAILURE VERIFICATION
# =============================================================================

class TestTransientQuoteFailureEmpirical(BaseResilienceTest):
    """
    Adversarial verification that transient quote failures NEVER wipe open positions
    or destroy high watermarks in options_positions.
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_network_timeout_exception_preserves_position_and_hwm(self, mock_hours):
        """Network timeout during get_quotes must retain row and preserve historical HWM."""
        pos_id = "pos-timeout-test"
        self._init_positions_table()
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("""
            INSERT INTO options_positions (
                instrument_id, symbol, strategy, option_type, strike,
                expiration_date, side, quantity, average_open_price, current_mark,
                high_watermark, stop_loss, take_profit, delta
            ) VALUES (?, 'SOFI', 'level2_option', 'call', 10.0, '2026-11-20', 'buy', 1, 1.00, 1.45, 1.50, 1.32, 1.38, 0.45)
        """, (pos_id,))
        conn.commit()
        conn.close()

        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": "2026-11-20"
        }]

        mock_bridge = self._create_mock_bridge(open_pos)
        mock_bridge.get_quotes.side_effect = TimeoutError("HTTPSConnectionPool: Read timed out. (read timeout=5.0)")

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        conn = sqlite3.connect(self.test_db_path)
        row = conn.execute(
            "SELECT instrument_id, symbol, current_mark, high_watermark, stop_loss, take_profit, delta FROM options_positions WHERE instrument_id = ?",
            (pos_id,)
        ).fetchone()
        conn.close()

        self.assertIsNotNone(row, "Position must NOT be deleted when quote raises TimeoutError")
        self.assertEqual(row[1], "SOFI")
        self.assertAlmostEqual(row[2], 1.45, places=2, msg="Mark must be preserved from DB")
        self.assertAlmostEqual(row[3], 1.50, places=2, msg="HWM must be preserved across timeout")
        self.assertAlmostEqual(row[4], 1.32, places=2, msg="Stop loss must be preserved across timeout")
        self.assertAlmostEqual(row[5], 1.38, places=2, msg="Take profit must be preserved across timeout")
        self.assertAlmostEqual(row[6], 0.45, places=2, msg="Delta must be preserved across timeout")
        self.assertEqual(mock_bridge.place_order.call_count, 0, "No exit order should be placed during timeout")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_empty_quote_batch_preserves_multi_position_state(self, mock_hours):
        """Multiple open positions must all be retained when get_quotes returns empty list []."""
        self._init_positions_table()
        positions_meta = [
            ("pos-multi-a", "SOFI", 1.00, 1.25, 1.30, 0.40),
            ("pos-multi-b", "PLTR", 2.00, 2.60, 2.75, 0.55),
            ("pos-multi-c", "CRWD", 5.00, 6.20, 6.50, 0.70),
        ]
        conn = sqlite3.connect(self.test_db_path)
        for pid, sym, avg_open, mark, hwm, delta in positions_meta:
            conn.execute("""
                INSERT INTO options_positions (
                    instrument_id, symbol, strategy, option_type, strike,
                    expiration_date, side, quantity, average_open_price, current_mark,
                    high_watermark, stop_loss, take_profit, delta
                ) VALUES (?, ?, 'level2_option', 'call', 20.0, '2026-11-20', 'buy', 1, ?, ?, ?, 0.7, 1.38, ?)
            """, (pid, sym, avg_open, mark, hwm, delta))
        conn.commit()
        conn.close()

        open_pos = [
            {"option_id": pid, "chain_symbol": sym, "quantity": 1, "average_price": avg_open, "type": "long", "expiration_date": "2026-11-20"}
            for pid, sym, avg_open, mark, hwm, delta in positions_meta
        ]

        # Broker returns open positions, but quote returns empty []
        mock_bridge = self._create_mock_bridge(open_pos, quotes=[])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        conn = sqlite3.connect(self.test_db_path)
        rows = conn.execute("SELECT instrument_id, symbol, high_watermark, delta FROM options_positions ORDER BY instrument_id").fetchall()
        conn.close()

        self.assertEqual(len(rows), 3, "All 3 positions must remain in database")
        hwms = {r[0]: (r[2], r[3]) for r in rows}
        self.assertAlmostEqual(hwms["pos-multi-a"][0], 1.30, places=2)
        self.assertAlmostEqual(hwms["pos-multi-a"][1], 0.40, places=2)
        self.assertAlmostEqual(hwms["pos-multi-b"][0], 2.75, places=2)
        self.assertAlmostEqual(hwms["pos-multi-b"][1], 0.55, places=2)
        self.assertAlmostEqual(hwms["pos-multi-c"][0], 6.50, places=2)
        self.assertAlmostEqual(hwms["pos-multi-c"][1], 0.70, places=2)

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_prolonged_intermittent_quote_outage_resilience(self, mock_hours):
        """
        Adversarial simulation across 10 consecutive cycles:
        - Outages, exceptions, empty batches, and higher price spikes.
        - Verifies row is NEVER deleted and HWM is monotonic non-decreasing.
        """
        pos_id = "pos-intermittent-stress"
        self._init_positions_table()
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("""
            INSERT INTO options_positions (
                instrument_id, symbol, strategy, option_type, strike,
                expiration_date, side, quantity, average_open_price, current_mark,
                high_watermark, stop_loss, take_profit, delta
            ) VALUES (?, 'SOFI', 'level2_option', 'call', 10.0, '2026-11-20', 'buy', 1, 1.00, 1.10, 1.10, 0.70, 1.38, 0.35)
        """, (pos_id,))
        conn.commit()
        conn.close()

        open_pos = [{
            "option_id": pos_id,
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": "2026-11-20"
        }]

        # Sequence of 10 market events
        def make_quote(mark, bid, ask, delta=0.35):
            q = MagicMock()
            q.contract_id = pos_id
            q.quote_source = "live_broker"
            q.is_synthetic = False
            q.observed_at = datetime.now(timezone.utc).isoformat()
            q.mark = mark
            q.bid = bid
            q.ask = ask
            q.delta = delta
            q.iv = 0.50
            return q

        cycle_events = [
            ("Cycle 1: Price rises to $1.15", [make_quote(1.15, 1.14, 1.16)]),
            ("Cycle 2: Quote returns empty list []", []),
            ("Cycle 3: Quote raises TimeoutError", TimeoutError("Read timeout")),
            ("Cycle 4: Quote returns None in batch", [None]),
            ("Cycle 5: Quote raises ConnectionResetError", ConnectionResetError("Connection dropped")),
            ("Cycle 6: Quote recovers with spike to $1.28", [make_quote(1.28, 1.27, 1.29)]),
            ("Cycle 7: Quote raises 503 error", RuntimeError("503 Service Unavailable")),
            ("Cycle 8: Quote returns empty list []", []),
            ("Cycle 9: Price dips to $1.18 (HWM must stay $1.28)", [make_quote(1.18, 1.17, 1.19)]),
            ("Cycle 10: Final empty quote", []),
        ]

        expected_hwms = [1.15, 1.15, 1.15, 1.15, 1.15, 1.28, 1.28, 1.28, 1.28, 1.28]

        for i, (desc, event) in enumerate(cycle_events):
            mock_bridge = self._create_mock_bridge(open_pos)
            if isinstance(event, Exception):
                mock_bridge.get_quotes.side_effect = event
            else:
                mock_bridge.get_quotes.return_value = event

            with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
                 patch("options_live_runner.GPUOptionsPricer"), \
                 patch("options_live_runner.StrategyMatrix"), \
                 patch("options_live_runner.LiveRadarScanner"), \
                 patch("options_live_runner.OSINTRadar"):
                options_live_runner.run_options_cycle()

            conn = sqlite3.connect(self.test_db_path)
            row = conn.execute("SELECT high_watermark FROM options_positions WHERE instrument_id = ?", (pos_id,)).fetchone()
            conn.close()

            self.assertIsNotNone(row, f"Position deleted at {desc}")
            current_hwm = row[0]
            self.assertAlmostEqual(
                current_hwm, expected_hwms[i], places=2,
                msg=f"HWM incorrect at {desc}: expected {expected_hwms[i]}, got {current_hwm}"
            )

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_asymmetric_quote_failure_in_mixed_portfolio(self, mock_hours):
        """Mixed scenario: 4 positions where 1 succeeds, 1 returns empty, 1 times out, 1 returns malformed."""
        self._init_positions_table()
        pids = ["pos-mix-1", "pos-mix-2", "pos-mix-3", "pos-mix-4"]
        conn = sqlite3.connect(self.test_db_path)
        for pid in pids:
            conn.execute("""
                INSERT INTO options_positions (
                    instrument_id, symbol, average_open_price, current_mark, high_watermark, delta
                ) VALUES (?, 'TEST', 1.00, 1.05, 1.10, 0.40)
            """, (pid,))
        conn.commit()
        conn.close()

        open_pos = [
            {"option_id": pid, "chain_symbol": "TEST", "quantity": 1, "average_price": 1.00, "type": "long", "expiration_date": "2026-11-20"}
            for pid in pids
        ]

        q1 = MagicMock(
            contract_id="pos-mix-1",
            quote_source="live_broker",
            is_synthetic=False,
            observed_at=datetime.now(timezone.utc).isoformat(),
            mark=1.20,
            bid=1.19,
            ask=1.21,
            delta=0.45,
            iv=0.5,
        )

        # Mock get_quotes behavior per call:
        # Call 1 (pos 1): returns [q1]
        # Call 2 (pos 2): returns []
        # Call 3 (pos 3): raises TimeoutError
        # Call 4 (pos 4): returns [None]
        mock_bridge = self._create_mock_bridge(open_pos)
        mock_bridge.get_quotes.side_effect = [
            [q1],
            [],
            TimeoutError("Broker timed out"),
            [None]
        ]

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            options_live_runner.run_options_cycle()

        conn = sqlite3.connect(self.test_db_path)
        count = conn.execute("SELECT COUNT(*) FROM options_positions").fetchone()[0]
        pos_rows = {r[0]: r[1] for r in conn.execute("SELECT instrument_id, high_watermark FROM options_positions").fetchall()}
        conn.close()

        self.assertEqual(count, 4, "All 4 positions must remain in DB despite asymmetric failures")
        self.assertAlmostEqual(pos_rows["pos-mix-1"], 1.20, places=2, msg="Pos 1 updated to new mark")
        self.assertAlmostEqual(pos_rows["pos-mix-2"], 1.10, places=2, msg="Pos 2 preserved previous HWM")
        self.assertAlmostEqual(pos_rows["pos-mix-3"], 1.10, places=2, msg="Pos 3 preserved previous HWM")
        self.assertAlmostEqual(pos_rows["pos-mix-4"], 1.10, places=2, msg="Pos 4 preserved previous HWM")


# =============================================================================
# PART 2: DYNAMIC SCHEMA DDL MIGRATION (ALTER TABLE FOR DELTA)
# =============================================================================

class TestLegacySchemaDDLMigration(BaseResilienceTest):
    """
    Adversarial verification of dynamic ALTER TABLE DDL schema migration
    when options_positions was created under a legacy schema lacking 'delta'.
    """

    def test_legacy_schema_lacking_delta_column_auto_migrates_cleanly(self):
        """Verify dynamic ALTER TABLE adds 'delta' column and successfully persists data without error."""
        self._init_legacy_positions_table()

        # Confirm delta column is NOT present initially
        conn = sqlite3.connect(self.test_db_path)
        cols_before = [info[1] for info in conn.execute("PRAGMA table_info(options_positions)").fetchall()]
        conn.close()
        self.assertNotIn("delta", cols_before, "Setup error: legacy table must not have delta")
        self.assertEqual(len(cols_before), 18, "Legacy table must have exactly 18 columns")

        # Sync records with delta values
        test_records = [
            {
                "instrument_id": "pos-leg-1",
                "symbol": "SOFI",
                "strategy": "level2_option",
                "option_type": "call",
                "strike": 10.0,
                "expiration_date": "2026-11-20",
                "side": "buy",
                "quantity": 2,
                "average_open_price": 1.20,
                "current_mark": 1.35,
                "unrealized_pnl": 30.0,
                "unrealized_pnl_pct": 12.5,
                "collateral_locked": 240.0,
                "high_watermark": 1.40,
                "stop_loss": 0.84,
                "take_profit": 1.66,
                "created_at": "2026-10-24T12:00:00Z",
                "delta": 0.48
            },
            {
                "instrument_id": "pos-leg-2",
                "symbol": "PLTR",
                "strategy": "level2_option",
                "option_type": "put",
                "strike": 25.0,
                "expiration_date": "2026-11-20",
                "side": "buy",
                "quantity": 1,
                "average_open_price": 2.50,
                "current_mark": 2.20,
                "unrealized_pnl": -30.0,
                "unrealized_pnl_pct": -12.0,
                "collateral_locked": 250.0,
                "high_watermark": 2.50,
                "stop_loss": 1.75,
                "take_profit": 3.45,
                "created_at": "2026-10-24T12:00:00Z",
                "delta": -0.32
            }
        ]

        options_live_runner.sync_options_positions_to_db(test_records)

        # Inspect table structure and inserted values
        conn = sqlite3.connect(self.test_db_path)
        cols_after = [info[1] for info in conn.execute("PRAGMA table_info(options_positions)").fetchall()]
        rows = conn.execute("SELECT instrument_id, symbol, delta FROM options_positions ORDER BY instrument_id").fetchall()
        conn.close()

        self.assertIn("delta", cols_after, "Column 'delta' must be dynamically added by ALTER TABLE")
        self.assertEqual(len(cols_after), 19, "Migrated table must have 19 columns")
        self.assertEqual(len(rows), 2, "Both records must be inserted into the migrated table")
        self.assertAlmostEqual(rows[0][2], 0.48, places=2)
        self.assertAlmostEqual(rows[1][2], -0.32, places=2)

    def test_ddl_migration_idempotency_under_repeated_syncs(self):
        """Dynamic ALTER TABLE must be idempotent: repeated calls must not throw duplicate column errors."""
        self._init_legacy_positions_table()

        records = [{
            "instrument_id": "pos-idem-1",
            "symbol": "SOFI",
            "delta": 0.50
        }]

        # Call 10 times in a row
        for i in range(10):
            records[0]["delta"] = round(0.50 + i * 0.01, 2)
            try:
                options_live_runner.sync_options_positions_to_db(records)
            except Exception as e:
                self.fail(f"sync_options_positions_to_db threw exception on iteration {i}: {e}")

        conn = sqlite3.connect(self.test_db_path)
        count = conn.execute("SELECT count(*) FROM options_positions").fetchone()[0]
        final_delta = conn.execute("SELECT delta FROM options_positions WHERE instrument_id = 'pos-idem-1'").fetchone()[0]
        conn.close()

        self.assertEqual(count, 1)
        self.assertAlmostEqual(final_delta, 0.59, places=2)

    def test_preexisting_legacy_rows_preserve_data_and_receive_default_delta(self):
        """If legacy table already contains rows before migration, they must not be corrupted."""
        self._init_legacy_positions_table()
        conn = sqlite3.connect(self.test_db_path)
        conn.execute("""
            INSERT INTO options_positions (
                instrument_id, symbol, strategy, option_type, strike,
                expiration_date, side, quantity, average_open_price, current_mark,
                high_watermark, stop_loss, take_profit
            ) VALUES ('pos-pre-existing', 'AAPL', 'level2_option', 'call', 220.0, '2026-11-20', 'buy', 1, 3.50, 4.00, 4.20, 2.45, 4.83)
        """)
        conn.commit()
        conn.close()

        # Now sync keeping that record
        records = [{
            "instrument_id": "pos-pre-existing",
            "symbol": "AAPL",
            "strike": 220.0,
            "high_watermark": 4.20,
            "delta": 0.62
        }]

        options_live_runner.sync_options_positions_to_db(records)

        conn = sqlite3.connect(self.test_db_path)
        row = conn.execute("SELECT symbol, high_watermark, delta FROM options_positions WHERE instrument_id = 'pos-pre-existing'").fetchone()
        conn.close()

        self.assertIsNotNone(row)
        self.assertEqual(row[0], "AAPL")
        self.assertAlmostEqual(row[1], 4.20, places=2)
        self.assertAlmostEqual(row[2], 0.62, places=2)


# =============================================================================
# PART 3: SQLITE FILE LOCKS AND CONCURRENCY ON WINDOWS
# =============================================================================

class TestSQLiteFileLocksAndWindowsConcurrency(BaseResilienceTest):
    """
    Empirical verification that all sqlite3 connections are safely closed in finally: blocks,
    preventing WinError 32 PermissionError on Windows during rapid successive cycles
    and enabling clean file deletion / renaming.
    """

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_100_rapid_successive_cycles_release_file_locks(self, mock_hours):
        """
        Run 100 rapid successive cycles of run_options_cycle().
        After 100 cycles, verify the database file can be immediately renamed and removed
        without encountering Windows [WinError 32] (sharing violation / open file handle).
        """
        self._init_positions_table()

        open_pos = [{
            "option_id": "pos-lock-stress",
            "chain_symbol": "SOFI",
            "quantity": 1,
            "average_price": 1.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 10.0,
            "expiration_date": "2026-11-20"
        }]

        q = MagicMock(mark=1.05, bid=1.04, ask=1.06, delta=0.42, iv=0.55)
        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
             patch("options_live_runner.GPUOptionsPricer"), \
             patch("options_live_runner.StrategyMatrix"), \
             patch("options_live_runner.LiveRadarScanner"), \
             patch("options_live_runner.OSINTRadar"):
            for cycle_idx in range(100):
                options_live_runner.run_options_cycle()

        # Verify DB content after 100 cycles
        conn = sqlite3.connect(self.test_db_path)
        row = conn.execute("SELECT instrument_id, delta FROM options_positions").fetchone()
        conn.close()
        self.assertIsNotNone(row)
        self.assertEqual(row[0], "pos-lock-stress")

        # Crucial Windows Lock Test: Attempt to rename and remove the SQLite file immediately
        renamed_path = self.test_db_path + ".renamed"
        try:
            os.rename(self.test_db_path, renamed_path)
            os.remove(renamed_path)
        except PermissionError as pe:
            self.fail(f"Leaked SQLite file descriptor detected! WinError 32 PermissionError: {pe}")
        except Exception as e:
            self.fail(f"Unexpected file operation error: {e}")

    @patch("options_live_runner.is_regular_market_hours", return_value=True)
    def test_multithreaded_concurrent_readers_during_rapid_writes(self, mock_hours):
        """
        Adversarial test: 5 concurrent threads read options_positions while the main thread
        runs 30 cycles of run_options_cycle().
        Verifies:
        - Zero sqlite3.OperationalError: database is locked
        - Zero thread deadlocks
        - Clean file release post-test
        """
        self._init_positions_table()
        open_pos = [{
            "option_id": "pos-concurrent",
            "chain_symbol": "PLTR",
            "quantity": 1,
            "average_price": 2.00,
            "type": "long",
            "option_type": "call",
            "strike_price": 25.0,
            "expiration_date": "2026-11-20"
        }]
        q = MagicMock(mark=2.10, bid=2.08, ask=2.12, delta=0.52, iv=0.60)
        mock_bridge = self._create_mock_bridge(open_pos, quotes=[q])

        stop_event = threading.Event()
        read_errors = []
        read_counts = [0] * 5

        def reader_worker(worker_id):
            while not stop_event.is_set():
                try:
                    c = sqlite3.connect(self.test_db_path, timeout=5)
                    rows = c.execute("SELECT count(*), high_watermark FROM options_positions").fetchall()
                    c.close()
                    read_counts[worker_id] += 1
                except Exception as e:
                    read_errors.append((worker_id, str(e)))
                time.sleep(0.005)

        threads = [threading.Thread(target=reader_worker, args=(i,), daemon=True) for i in range(5)]
        for t in threads:
            t.start()

        try:
            with patch("options_live_runner.RobinhoodOptionsBridge", return_value=mock_bridge), \
                 patch("options_live_runner.GPUOptionsPricer"), \
                 patch("options_live_runner.StrategyMatrix"), \
                 patch("options_live_runner.LiveRadarScanner"), \
                 patch("options_live_runner.OSINTRadar"):
                for _ in range(30):
                    options_live_runner.run_options_cycle()
        finally:
            stop_event.set()
            for t in threads:
                t.join(timeout=5.0)
            time.sleep(0.05)

        self.assertEqual(len(read_errors), 0, f"Concurrent reader encountered database errors: {read_errors}")
        self.assertGreater(sum(read_counts), 50, "Concurrent readers must have successfully completed queries")

        # Verify file release on Windows
        try:
            test_probe = self.test_db_path + ".probe"
            os.rename(self.test_db_path, test_probe)
            os.rename(test_probe, self.test_db_path)
        except PermissionError as pe:
            self.fail(f"Leaked connection lock post-concurrency: {pe}")

    def test_nlp_catalyst_extractor_connection_cleanup_releases_file_locks(self):
        """
        Verify engine/nlp_catalyst_extractor.py get_calibrated_source_weights()
        and extract_catalysts() close connections in finally blocks and release file locks.
        """
        test_nlp_db = os.path.join(self.tmp_dir.name, "test_nlp_memory.db")
        test_sediment_db = os.path.join(self.tmp_dir.name, "test_sediment.db")

        # Initialize tables
        c = sqlite3.connect(test_nlp_db)
        c.execute("CREATE TABLE articles (id INTEGER PRIMARY KEY, title TEXT, description TEXT, feed_name TEXT, pub_date TEXT, processed INTEGER DEFAULT 0)")
        c.execute("INSERT INTO articles (title, description, feed_name, pub_date) VALUES ('SOFI earnings breakout', 'Strong profit surge', 'headlinefeed:wsj.com', '2026-10-24T12:00:00Z')")
        c.commit()
        c.close()

        c = sqlite3.connect(test_sediment_db)
        c.execute("CREATE TABLE source_trust_registry (source_domain TEXT PRIMARY KEY, calibrated_weight REAL)")
        c.execute("INSERT INTO source_trust_registry VALUES ('wsj.com', 1.45)")
        c.commit()
        c.close()

        orig_db = nce.DB_PATH
        orig_sed = nce.SEDIMENT_DB_PATH
        nce.DB_PATH = test_nlp_db
        nce.SEDIMENT_DB_PATH = test_sediment_db

        try:
            for _ in range(25):
                weights = nce.get_calibrated_source_weights()
                self.assertIn("wsj.com", weights)
                cats = nce.extract_catalysts(min_score=0.1, include_processed=True)
                self.assertIsInstance(cats, list)

            # Test Windows lock release on both DB files
            os.rename(test_nlp_db, test_nlp_db + ".bak")
            os.rename(test_sediment_db, test_sediment_db + ".bak")
        except PermissionError as pe:
            self.fail(f"WinError 32 in nlp_catalyst_extractor connection release: {pe}")
        finally:
            nce.DB_PATH = orig_db
            nce.SEDIMENT_DB_PATH = orig_sed


if __name__ == "__main__":
    unittest.main()
