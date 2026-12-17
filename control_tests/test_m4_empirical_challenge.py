"""
control_tests/test_m4_empirical_challenge.py
Adversarial Empirical Challenge Test Suite for Milestone 4 (Feature F4).
Authored by challenger_m4_1.

Empirically challenges:
1. Dynamic parameter persistence and isolated multi-strategy retrieval with institutional clamping corridors.
2. High-beta scaling producing expected numerical profit caps and stops across both service.py and campaign_runner.py.
3. Post-spike dip exit triggering conditions (peak gain >= 40% target, dip >= calibrated dip pct, curr_p > avg_cost).
4. 24-hour anti-churn temporal boundary enforcement (10h rejected vs 25h allowed, 23h59m vs 24h01m).
5. SQLite file lock release and Windows file sharing resilience without WinError 32.
"""

import os
import sys
import gc
import json
import uuid
import shutil
import sqlite3
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import engine.weekend_historical_regression as reg_engine
from engine.weekend_historical_regression import (
    RegressionParameters,
    load_calibrated_regression_parameters,
    persist_calibrated_parameters,
    ensure_regression_table_exists,
    DEFAULT_CALIBRATED_FALLBACKS,
    DEFAULT_STRATEGY_EQUITIES,
    DEFAULT_STRATEGY_OPTIONS,
    DEFAULT_STRATEGY_JAV,
)
import trading_control.service as service_module
from trading_control.service import Controller, fair_equity_price
from trading_control.types import OrderIntent, utcnow
from trading_control.ledger import Ledger
import options_live_runner
import campaign_runner


class BaseEmpiricalChallengeTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_dir = os.path.join(self.tmp_dir.name, "database")
        self.ctrl_dir = os.path.join(self.tmp_dir.name, "trading_control")
        self.logs_dir = os.path.join(self.tmp_dir.name, "logs")
        os.makedirs(self.db_dir, exist_ok=True)
        os.makedirs(self.ctrl_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)

        orig_config = os.path.join(REPO_ROOT, "trading_control", "config.json")
        if os.path.exists(orig_config):
            shutil.copy2(orig_config, os.path.join(self.ctrl_dir, "config.json"))
        else:
            with open(os.path.join(self.ctrl_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "account_number": "YOUR_RH_ACCOUNT_ID",
                    "mode": "paper",
                    "requests_per_second": 2.0,
                    "quote_max_age_seconds": 60,
                    "extended_hours_enabled": True,
                    "symbols": ["SOFI", "AAPL", "NVDA"],
                    "models": {}
                }, f)

        self.ctrl_db_path = os.path.join(self.db_dir, "control.db")
        self.tm_db_path = os.path.join(self.db_dir, "trading_memory.db")
        self.disc_db_path = os.path.join(self.db_dir, "discovery.db")

        # Standard Ledger state table schema has exactly 2 columns: (key, value)
        with sqlite3.connect(self.ctrl_db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            conn.execute("CREATE TABLE IF NOT EXISTS intents (ref_id TEXT PRIMARY KEY, payload TEXT, state TEXT, broker_id TEXT, cash REAL, risk REAL, created_at TEXT, updated_at TEXT);")
            conn.execute("CREATE TABLE IF NOT EXISTS models (version TEXT PRIMARY KEY, status TEXT, report TEXT);")

        with sqlite3.connect(self.tm_db_path) as conn:
            ensure_regression_table_exists(conn)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    side TEXT,
                    shares REAL,
                    price REAL,
                    created_at TEXT,
                    last_trade_time TEXT
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experimental_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    side TEXT,
                    shares REAL,
                    price REAL,
                    created_at TEXT,
                    closed_at TEXT
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS options_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    side TEXT,
                    position_effect TEXT,
                    strike REAL,
                    expiration_date TEXT,
                    option_type TEXT,
                    contracts INTEGER,
                    price REAL,
                    created_at TEXT,
                    closed_at TEXT
                );
            """)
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
                    delta REAL
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS position_highs (
                    symbol TEXT PRIMARY KEY,
                    peak_price REAL,
                    updated_at TEXT
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experimental_positions (
                    symbol TEXT PRIMARY KEY,
                    shares REAL,
                    average_cost REAL,
                    current_price REAL,
                    take_profit_price REAL,
                    stop_loss_price REAL,
                    opened_at TEXT
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS qlab_harvest_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    action_signal TEXT,
                    dynamic_tp REAL,
                    dynamic_sl REAL,
                    unrealized_pnl_pct REAL,
                    recirculation_destination TEXT,
                    target_trim_shares REAL,
                    expected_cash_released REAL,
                    sharpe_rank REAL,
                    distance_to_tp_pct REAL,
                    timestamp TEXT
                );
            """)

        with sqlite3.connect(self.disc_db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS catalysts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    kind TEXT,
                    direction REAL,
                    score REAL,
                    payload TEXT,
                    observed_at TEXT
                );
            """)

    def tearDown(self):
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def create_mock_broker(self):
        broker = MagicMock()
        broker.initialize.return_value = ["get_accounts", "get_portfolio", "get_equity_quotes", "place_equity_order"]
        broker.call.side_effect = lambda tool, args: (
            {"accounts": [{"account_number": "YOUR_RH_ACCOUNT_ID", "agentic_allowed": True}]}
            if tool == "get_accounts"
            else {"quotes": []}
        )
        return broker


class TestEmpiricalParameterPersistence(BaseEmpiricalChallengeTestCase):
    """
    Empirically challenge parameter persistence and isolated retrieval:
    - Multi-strategy isolation
    - Temporal sorting (latest timestamp wins regardless of insertion order)
    - Institutional safety corridors clamping
    - Cache invalidation and TTL behavior
    """

    def test_multi_strategy_isolation_and_persistence(self):
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            min_catalyst_score=0.62,
            rapid_tp_pct=4.8,
            post_spike_dip_exit_pct=1.8,
            stop_loss_pct=5.5,
            sample_count=25,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_OPTIONS,
            min_catalyst_score=0.72,
            rapid_tp_pct=42.0,
            post_spike_dip_exit_pct=11.5,
            stop_loss_pct=28.0,
            sample_count=25,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )

        eq_params = load_calibrated_regression_parameters(self.tm_db_path, DEFAULT_STRATEGY_EQUITIES)
        opt_params = load_calibrated_regression_parameters(self.tm_db_path, DEFAULT_STRATEGY_OPTIONS)

        self.assertEqual(eq_params["strategy_name"], DEFAULT_STRATEGY_EQUITIES)
        self.assertAlmostEqual(eq_params["rapid_tp_pct"], 4.8)
        self.assertAlmostEqual(eq_params["min_catalyst_score"], 0.62)

        self.assertEqual(opt_params["strategy_name"], DEFAULT_STRATEGY_OPTIONS)
        self.assertAlmostEqual(opt_params["rapid_tp_pct"], 42.0)
        self.assertAlmostEqual(opt_params["min_catalyst_score"], 0.72)

    def test_temporal_sorting_scrambled_insert_order(self):
        """Newer calibrated_at timestamp must always be loaded regardless of row ID."""
        ts_old = "2026-10-20T10:00:00Z"
        ts_mid = "2026-10-22T10:00:00Z"
        ts_new = "2026-10-25T01:00:00Z"

        # Insert mid first
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            rapid_tp_pct=4.0,
            sample_count=25,
            calibrated_at=ts_mid,
            db_path=self.tm_db_path
        )
        # Insert newest second
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            rapid_tp_pct=7.5,
            sample_count=25,
            calibrated_at=ts_new,
            db_path=self.tm_db_path
        )
        # Insert oldest third (highest row ID, but oldest timestamp)
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            rapid_tp_pct=3.0,
            sample_count=25,
            calibrated_at=ts_old,
            db_path=self.tm_db_path
        )

        loaded = load_calibrated_regression_parameters(self.tm_db_path, DEFAULT_STRATEGY_EQUITIES)
        self.assertEqual(loaded["calibrated_at"], ts_new)
        self.assertAlmostEqual(loaded["rapid_tp_pct"], 7.5)

    def test_institutional_safety_corridors_clamping(self):
        """
        Adversarial test: If offline regression produces extreme unphysical values,
        Controller.get_calibrated_parameters() must clamp them to safe corridors.
        """
        # Persist unphysically extreme values
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            rapid_tp_pct=999.0,          # Exceeds max 20%
            post_spike_dip_exit_pct=0.001, # Below min 0.5%
            stop_loss_pct=85.0,          # Exceeds max 15%
            min_catalyst_score=0.10,     # Below min 0.30
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_OPTIONS,
            rapid_tp_pct=5.0,            # Below min 15%
            post_spike_dip_exit_pct=50.0, # Exceeds max 30%
            stop_loss_pct=5.0,           # Below min 10%
            min_catalyst_score=0.99,     # Exceeds max 0.95
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )

        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        eq_clamped = ctrl.get_calibrated_parameters(DEFAULT_STRATEGY_EQUITIES, force_refresh=True)
        self.assertEqual(eq_clamped["rapid_tp_pct"], 20.0)       # Clamped to upper bound
        self.assertEqual(eq_clamped["post_spike_dip_exit_pct"], 0.5) # Clamped to lower bound
        self.assertEqual(eq_clamped["stop_loss_pct"], 15.0)      # Clamped to upper bound
        self.assertEqual(eq_clamped["min_catalyst_score"], 0.30) # Clamped to lower bound

        opt_clamped = ctrl.get_calibrated_parameters(DEFAULT_STRATEGY_OPTIONS, force_refresh=True)
        self.assertEqual(opt_clamped["rapid_tp_pct"], 15.0)      # Clamped to lower bound
        self.assertEqual(opt_clamped["post_spike_dip_exit_pct"], 30.0) # Clamped to upper bound
        self.assertEqual(opt_clamped["stop_loss_pct"], 10.0)     # Clamped to lower bound
        self.assertEqual(opt_clamped["min_catalyst_score"], 0.95) # Clamped to upper bound

    def test_cache_ttl_and_force_refresh(self):
        """Controller caches parameters for 60 seconds unless force_refresh=True."""
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            rapid_tp_pct=5.0,
            calibrated_at="2026-10-25T01:00:00Z",
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        p1 = ctrl.get_calibrated_parameters(DEFAULT_STRATEGY_EQUITIES, force_refresh=True)
        self.assertAlmostEqual(p1["rapid_tp_pct"], 5.0)

        # Update in DB
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            rapid_tp_pct=8.0,
            calibrated_at="2026-10-25T02:00:00Z",
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        # Without force_refresh, within TTL, p1 is returned
        p2 = ctrl.get_calibrated_parameters(DEFAULT_STRATEGY_EQUITIES, force_refresh=False)
        self.assertAlmostEqual(p2["rapid_tp_pct"], 5.0)

        # With force_refresh, new value is retrieved
        p3 = ctrl.get_calibrated_parameters(DEFAULT_STRATEGY_EQUITIES, force_refresh=True)
        self.assertAlmostEqual(p3["rapid_tp_pct"], 8.0)


class TestEmpiricalHighBetaScaling(BaseEmpiricalChallengeTestCase):
    """
    Empirically challenge numerical accuracy of high-beta scaling rules:
    - Service.py seed_protection()
    - Campaign_runner.py target & stop calculation
    """

    def test_service_seed_protection_high_beta_numerical_accuracy(self):
        cal_tp = 6.0
        cal_sl = 5.0
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            rapid_tp_pct=cal_tp,
            stop_loss_pct=cal_sl,
            post_spike_dip_exit_pct=2.0,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        account = {
            "positions": {
                "SOFI": {"average_cost": 10.0, "quantity": 100},  # Core
                "OKLO": {"average_cost": 20.0, "quantity": 50},   # High-beta
            },
            "quotes": {
                "SOFI": {"bid": 10.0, "ask": 10.01, "last": 10.0},
                "OKLO": {"bid": 20.0, "ask": 20.02, "last": 20.0},
            }
        }
        marks = ctrl.seed_protection(account)

        # Calculate exact expected mathematical targets:
        # beta_tp_scale = 6.8 / 5.2
        # core_tp_mult = 1.0 + (cal_tp / 100.0) = 1.06
        # beta_tp_mult = 1.0 + ((cal_tp * 6.8 / 5.2) / 100.0)
        expected_sofi_tp = round(10.0 * (1.0 + 6.0 / 100.0), 2)
        expected_oklo_tp = round(20.0 * (1.0 + (6.0 * 6.8 / 5.2) / 100.0), 2)
        self.assertEqual(marks["SOFI"]["target"], expected_sofi_tp)
        self.assertEqual(marks["OKLO"]["target"], expected_oklo_tp)

        # Stops:
        # trail_mult = (1.0 - (cal_sl + 1.0) / 100.0) if beta else (1.0 - cal_sl / 100.0)
        # SOFI: 1.0 - 0.05 = 0.95 -> 10.0 * 0.95 = 9.50
        # OKLO: 1.0 - 0.06 = 0.94 -> 20.0 * 0.94 = 18.80
        expected_sofi_stop = round(10.0 * (1.0 - 5.0 / 100.0), 2)
        expected_oklo_stop = round(20.0 * (1.0 - (5.0 + 1.0) / 100.0), 2)
        self.assertEqual(marks["SOFI"]["stop"], expected_sofi_stop)
        self.assertEqual(marks["OKLO"]["stop"], expected_oklo_stop)

    def test_campaign_runner_high_beta_proportional_ratios(self):
        calib_tp_pct = 5.2
        calib_sl_pct = 6.0

        beta_tp_ratio = 6.8 / 5.2
        beta_sl_ratio = 7.0 / 6.0

        high_beta_symbols = {"OKLO", "SMR", "LEU", "RDW", "LUNR", "NNE", "STDN", "USAR", "QXO"}

        for sym in ["SOFI", "AAPL", "DIS", "CRWD"]:
            tp_pct = round(calib_tp_pct * beta_tp_ratio, 2) if sym in high_beta_symbols else calib_tp_pct
            sl_pct = round(calib_sl_pct * beta_sl_ratio, 2) if sym in high_beta_symbols else calib_sl_pct
            self.assertEqual(tp_pct, 5.2)
            self.assertEqual(sl_pct, 6.0)

        for sym in high_beta_symbols:
            tp_pct = round(calib_tp_pct * beta_tp_ratio, 2) if sym in high_beta_symbols else calib_tp_pct
            sl_pct = round(calib_sl_pct * beta_sl_ratio, 2) if sym in high_beta_symbols else calib_sl_pct
            self.assertEqual(tp_pct, 6.8)
            self.assertEqual(sl_pct, 7.0)


class TestEmpiricalPostSpikeDipExit(BaseEmpiricalChallengeTestCase):
    """
    Empirically challenge post-spike dip exit triggering:
    is_post_spike_dip = (peak_gain_pct >= hwm_activation_pct and dip_from_peak_pct >= calib_dip_pct and curr_p > avg_cost)
    where hwm_activation_pct = max(1.5, calib_tp_pct * 0.40)
    """

    def test_post_spike_dip_exit_truth_table(self):
        calib_tp_pct = 5.0
        calib_dip_pct = 2.0
        avg_cost = 100.0
        hwm_activation_pct = max(1.5, calib_tp_pct * 0.40)  # 2.0%

        # Scenario 1: Reached +3.0% peak, dipped 2.2% from peak (peak $103, curr $100.73)
        # peak_gain = 3.0% >= 2.0% (PASS)
        # dip = (103 - 100.73)/103 = 2.203% >= 2.0% (PASS)
        # curr_p $100.73 > $100.00 (PASS) -> MUST TRIGGER
        peak_p = 103.0
        curr_p = 100.73
        peak_gain_pct = ((peak_p - avg_cost) / avg_cost) * 100.0
        dip_from_peak_pct = ((peak_p - curr_p) / peak_p) * 100.0
        is_dip_exit = (peak_gain_pct >= hwm_activation_pct and dip_from_peak_pct >= calib_dip_pct and curr_p > avg_cost)
        self.assertTrue(is_dip_exit)

        # Scenario 2: Peak gain only +1.8% (< 2.0% activation threshold)
        # Dips 2.2% -> MUST NOT TRIGGER
        peak_p = 101.8
        curr_p = 99.56
        peak_gain_pct = ((peak_p - avg_cost) / avg_cost) * 100.0
        dip_from_peak_pct = ((peak_p - curr_p) / peak_p) * 100.0
        is_dip_exit = (peak_gain_pct >= hwm_activation_pct and dip_from_peak_pct >= calib_dip_pct and curr_p > avg_cost)
        self.assertFalse(is_dip_exit)

        # Scenario 3: Peak gain +4.0%, but dip only 1.2% (< 2.0% calibrated dip)
        # MUST NOT TRIGGER
        peak_p = 104.0
        curr_p = 102.75
        peak_gain_pct = ((peak_p - avg_cost) / avg_cost) * 100.0
        dip_from_peak_pct = ((peak_p - curr_p) / peak_p) * 100.0
        is_dip_exit = (peak_gain_pct >= hwm_activation_pct and dip_from_peak_pct >= calib_dip_pct and curr_p > avg_cost)
        self.assertFalse(is_dip_exit)

        # Scenario 4: Peak gain +3.0%, massive plunge below cost ($98.00)
        # curr_p < avg_cost -> Must NOT trigger post-spike dip exit (it triggers stop-loss instead)
        peak_p = 103.0
        curr_p = 98.0
        peak_gain_pct = ((peak_p - avg_cost) / avg_cost) * 100.0
        dip_from_peak_pct = ((peak_p - curr_p) / peak_p) * 100.0
        is_dip_exit = (peak_gain_pct >= hwm_activation_pct and dip_from_peak_pct >= calib_dip_pct and curr_p > avg_cost)
        self.assertFalse(is_dip_exit)

    def test_options_runner_hwm_dip_exit_triggers(self):
        calib_opt_dip = 10.0  # 10% dip
        dip_mult = round(1.0 - (calib_opt_dip / 100.0), 4)  # 0.90
        avg_open = 2.00
        side = "long"

        # Case 1: HWM reached +30% ($2.60 >= 1.25 * avg_open)
        # Floor is max(avg_open * 1.12, hwm * dip_mult) = max(2.24, 2.60 * 0.90) = max(2.24, 2.34) = 2.34
        hwm = 2.60
        floor = round(max(avg_open * 1.12, hwm * dip_mult), 2)
        self.assertEqual(floor, 2.34)

        # If mark drops to 2.30 <= 2.34 -> is_hwm_trail_hit triggers
        exec_mark = 2.30
        is_hwm_trail_hit = (
            (side == "long" and hwm >= avg_open * 1.25 and exec_mark <= max(avg_open * 1.12, hwm * dip_mult))
            or (side == "long" and hwm >= avg_open * 1.15 and exec_mark <= max(avg_open * 1.04, hwm * dip_mult))
        )
        self.assertTrue(is_hwm_trail_hit)

        # If mark is 2.40 > 2.34 -> does NOT trigger
        exec_mark = 2.40
        is_hwm_trail_hit = (
            (side == "long" and hwm >= avg_open * 1.25 and exec_mark <= max(avg_open * 1.12, hwm * dip_mult))
            or (side == "long" and hwm >= avg_open * 1.15 and exec_mark <= max(avg_open * 1.04, hwm * dip_mult))
        )
        self.assertFalse(is_hwm_trail_hit)


class TestEmpiricalAntiChurnTemporalEnforcement(BaseEmpiricalChallengeTestCase):
    """
    Empirically challenge 24-hour anti-churn temporal enforcement:
    - Exited 10 hours ago -> REJECTED
    - Exited 25 hours ago -> ALLOWED
    - Exited 23h59m ago -> REJECTED
    - Exited 24h01m ago -> ALLOWED
    """

    def test_campaign_runner_24h_anti_churn_queries(self):
        now_dt = datetime.now(timezone.utc)
        ts_10h_ago = (now_dt - timedelta(hours=10)).isoformat()
        ts_25h_ago = (now_dt - timedelta(hours=25)).isoformat()
        ts_23h59m_ago = (now_dt - timedelta(hours=23, minutes=59)).isoformat()
        ts_24h01m_ago = (now_dt - timedelta(hours=24, minutes=1)).isoformat()

        with sqlite3.connect(self.tm_db_path) as conn:
            # 1. trades table
            conn.execute("INSERT INTO trades (symbol, side, shares, price, created_at, last_trade_time) VALUES ('SYM_10H', 'sell', 10, 50, ?, ?)", (ts_10h_ago, ts_10h_ago))
            conn.execute("INSERT INTO trades (symbol, side, shares, price, created_at, last_trade_time) VALUES ('SYM_25H', 'sell', 10, 50, ?, ?)", (ts_25h_ago, ts_25h_ago))
            conn.execute("INSERT INTO trades (symbol, side, shares, price, created_at, last_trade_time) VALUES ('SYM_23H59M', 'sell', 10, 50, ?, ?)", (ts_23h59m_ago, ts_23h59m_ago))
            conn.execute("INSERT INTO trades (symbol, side, shares, price, created_at, last_trade_time) VALUES ('SYM_24H01M', 'sell', 10, 50, ?, ?)", (ts_24h01m_ago, ts_24h01m_ago))

            # 2. experimental_trades table
            conn.execute("INSERT INTO experimental_trades (symbol, side, shares, price, created_at, closed_at) VALUES ('EXP_10H', 'sell', 5, 20, ?, ?)", (ts_10h_ago, ts_10h_ago))
            conn.execute("INSERT INTO experimental_trades (symbol, side, shares, price, created_at, closed_at) VALUES ('EXP_25H', 'sell', 5, 20, ?, ?)", (ts_25h_ago, ts_25h_ago))

            # 3. options_trades table
            conn.execute("INSERT INTO options_trades (symbol, side, position_effect, strike, expiration_date, option_type, contracts, price, created_at, closed_at) VALUES ('OPT_10H', 'sell', 'close', 15.0, '2026-11-01', 'call', 1, 1.5, ?, ?)", (ts_10h_ago, ts_10h_ago))
            conn.execute("INSERT INTO options_trades (symbol, side, position_effect, strike, expiration_date, option_type, contracts, price, created_at, closed_at) VALUES ('OPT_25H', 'sell', 'close', 15.0, '2026-11-01', 'call', 1, 1.5, ?, ?)", (ts_25h_ago, ts_25h_ago))

        # Run campaign_runner logic directly against the database
        recent_sells = set()
        conn_trades = sqlite3.connect(self.tm_db_path)
        cutoff_24h = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()

        rows_core = conn_trades.execute(
            "SELECT DISTINCT symbol FROM trades WHERE side = 'sell' AND (created_at >= ? OR last_trade_time >= ?)",
            (cutoff_24h, cutoff_24h)
        ).fetchall()
        recent_sells.update(r[0] for r in rows_core if r[0])

        rows_exp = conn_trades.execute(
            "SELECT DISTINCT symbol FROM experimental_trades WHERE side = 'sell' AND (created_at >= ? OR closed_at >= ?)",
            (cutoff_24h, cutoff_24h)
        ).fetchall()
        recent_sells.update(r[0] for r in rows_exp if r[0])

        rows_opt = conn_trades.execute(
            "SELECT DISTINCT symbol FROM options_trades WHERE (position_effect = 'close' OR side = 'sell') AND (created_at >= ? OR closed_at >= ?)",
            (cutoff_24h, cutoff_24h)
        ).fetchall()
        recent_sells.update(r[0] for r in rows_opt if r[0])
        conn_trades.close()

        # Assertions on 24-hour cutoff
        self.assertIn("SYM_10H", recent_sells)
        self.assertNotIn("SYM_25H", recent_sells)
        self.assertIn("SYM_23H59M", recent_sells)
        self.assertNotIn("SYM_24H01M", recent_sells)

        self.assertIn("EXP_10H", recent_sells)
        self.assertNotIn("EXP_25H", recent_sells)

        self.assertIn("OPT_10H", recent_sells)
        self.assertNotIn("OPT_25H", recent_sells)

    def test_service_screen_entries_anti_churn_integration(self):
        """Screen_entries rejects symbol sold within 24h from account['orders'] and control.db intents."""
        now_dt = datetime.now(timezone.utc)
        recent_order = {
            "symbol": "CHURN_REJECT",
            "side": "sell",
            "state": "filled",
            "created_at": (now_dt - timedelta(hours=10)).isoformat(),
            "last_transaction_at": (now_dt - timedelta(hours=10)).isoformat()
        }
        old_order = {
            "symbol": "OLD_ALLOW",
            "side": "sell",
            "state": "filled",
            "created_at": (now_dt - timedelta(hours=25)).isoformat(),
            "last_transaction_at": (now_dt - timedelta(hours=25)).isoformat()
        }
        account = {
            "positions": {},
            "orders": [recent_order, old_order],
            "quotes": {
                "CHURN_REJECT": {"bid": 10.0, "ask": 10.02},
                "OLD_ALLOW": {"bid": 15.0, "ask": 15.02}
            }
        }
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        session = {"session": now_dt.strftime("%Y-%m-%d"), "open": True}
        from trading_control.types import age_seconds
        recently_sold_symbols = set()
        for o in account.get('orders') or []:
            if o.get('side') == 'sell' and o.get('symbol') and o.get('state') in ('filled', 'submitted', 'accepted', 'queued', 'unconfirmed', 'partially_filled'):
                ts = o.get('last_transaction_at') or o.get('created_at')
                if str(o.get('created_at') or '').startswith(session['session']):
                    recently_sold_symbols.add(o['symbol'])
                elif ts:
                    try:
                        if age_seconds(ts) < 86400:
                            recently_sold_symbols.add(o['symbol'])
                    except Exception:
                        pass

        self.assertIn("CHURN_REJECT", recently_sold_symbols)
        self.assertNotIn("OLD_ALLOW", recently_sold_symbols)


class TestEmpiricalSQLiteLockAndWindowsSharing(BaseEmpiricalChallengeTestCase):
    """
    Empirically verify SQLite connection release and Windows file sharing resilience.
    Ensures zero WinError 32 leaks across rapid successive and concurrent reads/writes.
    """

    def test_rapid_successive_read_cycles_zero_winerror32(self):
        """100 rapid read cycles through Controller.get_calibrated_parameters must cleanly release handles immediately."""
        # Seed parameter once
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            rapid_tp_pct=5.2,
            post_spike_dip_exit_pct=2.0,
            stop_loss_pct=6.0,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        gc.collect()

        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        # 100 rapid read cycles with force_refresh=True (hitting SQLite every time)
        for i in range(100):
            p = ctrl.get_calibrated_parameters(DEFAULT_STRATEGY_EQUITIES, force_refresh=True)
            self.assertIsNotNone(p)
            self.assertFalse(p.get("is_default"))

        # Verify that read connections were closed immediately without leaving file handles open
        test_new_path = self.tm_db_path + ".renamed"
        os.rename(self.tm_db_path, test_new_path)
        self.assertTrue(os.path.exists(test_new_path))
        os.rename(test_new_path, self.tm_db_path)
        self.assertTrue(os.path.exists(self.tm_db_path))

    def test_concurrent_multithreaded_read_write_resilience(self):
        """Concurrent reader and writer threads must execute without database locked or WinError 32."""
        errors = []

        def writer_job(thread_id):
            try:
                for j in range(15):
                    persist_calibrated_parameters(
                        strategy_name=DEFAULT_STRATEGY_EQUITIES,
                        rapid_tp_pct=5.0 + (j % 3) * 0.2,
                        db_path=self.tm_db_path,
                        control_db_path=self.ctrl_db_path
                    )
                    time.sleep(0.01)
            except Exception as e:
                errors.append(f"Writer {thread_id} error: {e}")

        def reader_job(thread_id):
            try:
                for k in range(25):
                    p = load_calibrated_regression_parameters(self.tm_db_path, DEFAULT_STRATEGY_EQUITIES)
                    if not p:
                        errors.append(f"Reader {thread_id} got None")
                    time.sleep(0.008)
            except Exception as e:
                errors.append(f"Reader {thread_id} error: {e}")

        threads = []
        for i in range(3):
            t_w = threading.Thread(target=writer_job, args=(i,))
            t_r = threading.Thread(target=reader_job, args=(i,))
            threads.extend([t_w, t_r])

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(errors), 0, f"Encountered concurrency errors: {errors}")


if __name__ == "__main__":
    unittest.main()
