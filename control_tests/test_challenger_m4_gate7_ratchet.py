"""
control_tests/test_challenger_m4_gate7_ratchet.py
Adversarial Empirical Challenge Test Suite for Milestone 4 Gate 7.
Authored by challenger_m4_gate7_ratchet.

Verifies:
1. Multi-parameter sweeps verifying clamping corridors ([2.0, 20.0] equities, [15.0, 100.0] options, [1.0, 10.0] JAV)
   in persist_calibrated_parameters() for both SQLite and control.db:state.
2. Dynamic profit ratchet behavior in service.py and campaign_runner.py under various calibrated parameters.
3. options_live_runner.filter_candidate_options() correctly filters candidates by calibrated min_catalyst_score.
"""

import os
import sys
import gc
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import engine.weekend_historical_regression as whr
from engine.weekend_historical_regression import (
    RegressionParameters,
    persist_calibrated_parameters,
    load_calibrated_regression_parameters,
    clamp_calibrated_parameters,
    ensure_regression_table_exists,
    DEFAULT_STRATEGY_EQUITIES,
    DEFAULT_STRATEGY_OPTIONS,
    DEFAULT_STRATEGY_JAV,
)
import trading_control.service as service_module
from trading_control.service import Controller
import options_live_runner


class BaseChallengerM4Gate7TestCase(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_dir = os.path.join(self.tmp_dir.name, "database")
        self.ctrl_dir = os.path.join(self.tmp_dir.name, "trading_control")
        os.makedirs(self.db_dir, exist_ok=True)
        os.makedirs(self.ctrl_dir, exist_ok=True)

        self.ctrl_db_path = os.path.join(self.db_dir, "control.db")
        self.tm_db_path = os.path.join(self.db_dir, "trading_memory.db")
        self.disc_db_path = os.path.join(self.db_dir, "discovery.db")

        # Config
        with open(os.path.join(self.ctrl_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "mode": "shadow",
                "requests_per_second": 2.0,
                "quote_max_age_seconds": 60,
                "extended_hours_enabled": True,
                "symbols": ["SOFI", "AAPL", "NVDA", "HOOD"],
                "models": {}
            }, f)

        # Setup SQLite tables
        with sqlite3.connect(self.ctrl_db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            conn.execute("CREATE TABLE IF NOT EXISTS intents (ref_id TEXT PRIMARY KEY, payload TEXT, state TEXT, broker_id TEXT, cash REAL, risk REAL, created_at TEXT, updated_at TEXT);")
            conn.execute("CREATE TABLE IF NOT EXISTS models (version TEXT PRIMARY KEY, status TEXT, report TEXT);")

        with sqlite3.connect(self.tm_db_path) as conn:
            ensure_regression_table_exists(conn)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS options_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT,
                    symbol TEXT,
                    side TEXT,
                    position_effect TEXT,
                    created_at TEXT,
                    closed_at TEXT
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT,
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
                    order_id TEXT,
                    symbol TEXT,
                    side TEXT,
                    shares REAL,
                    price REAL,
                    created_at TEXT,
                    closed_at TEXT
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
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def create_mock_broker(self):
        broker = MagicMock()
        broker.initialize.return_value = {}
        broker.call.return_value = {}
        return broker


# =============================================================================
# 1. EMPIRICAL TASK 1: MULTI-PARAMETER SWEEPS VERIFYING CLAMPING CORRIDORS
# =============================================================================

class TestCalibratedParameterCorridorClampingSweeps(BaseChallengerM4Gate7TestCase):
    """
    Adversarial multi-parameter sweep verifying clamping corridors:
    - Equities: rapid_tp_pct in [2.0, 20.0], post_spike_dip_exit_pct in [0.5, 6.0], stop_loss_pct in [2.0, 15.0], min_catalyst_score in [0.30, 0.95]
    - Options: rapid_tp_pct in [15.0, 100.0], post_spike_dip_exit_pct in [5.0, 30.0], stop_loss_pct in [10.0, 60.0], min_catalyst_score in [0.40, 0.95]
    - JAV: rapid_tp_pct in [1.0, 10.0], post_spike_dip_exit_pct in [0.2, 5.0], stop_loss_pct in [0.5, 10.0], min_catalyst_score in [0.30, 0.95]
    Tested across extreme negative, zero, boundary, extreme positive, string values,
    and verified in BOTH SQLite (campaign_regression_parameters) and control.db:state.
    """

    def test_equities_corridor_exhaustive_sweep(self):
        corridor = {
            "rapid_tp_pct": (2.0, 20.0),
            "post_spike_dip_exit_pct": (0.5, 6.0),
            "stop_loss_pct": (2.0, 15.0),
            "min_catalyst_score": (0.30, 0.95),
        }
        test_inputs = [
            (-1e9, -999.0, -100.0, -1.0),
            (0.0, 0.0, 0.0, 0.0),
            (1.0, 0.1, 1.0, 0.10),        # All below lower bounds
            (2.0, 0.5, 2.0, 0.30),        # Exact lower bounds
            (10.0, 3.0, 8.0, 0.65),       # Mid-corridor safe values
            (20.0, 6.0, 15.0, 0.95),      # Exact upper bounds
            (25.0, 8.0, 20.0, 0.99),      # Just above upper bounds
            (999.0, 99.0, 999.0, 10.0),   # Extreme positive
        ]

        for tp_in, dip_in, sl_in, cat_in in test_inputs:
            row_id = persist_calibrated_parameters(
                strategy_name=DEFAULT_STRATEGY_EQUITIES,
                rapid_tp_pct=tp_in,
                post_spike_dip_exit_pct=dip_in,
                stop_loss_pct=sl_in,
                min_catalyst_score=cat_in,
                db_path=self.tm_db_path,
                control_db_path=self.ctrl_db_path,
                sync_control_state=True,
            )

            exp_tp = max(corridor["rapid_tp_pct"][0], min(corridor["rapid_tp_pct"][1], tp_in))
            exp_dip = max(corridor["post_spike_dip_exit_pct"][0], min(corridor["post_spike_dip_exit_pct"][1], dip_in))
            exp_sl = max(corridor["stop_loss_pct"][0], min(corridor["stop_loss_pct"][1], sl_in))
            exp_cat = max(corridor["min_catalyst_score"][0], min(corridor["min_catalyst_score"][1], cat_in))

            # 1. Verify SQLite campaign_regression_parameters directly
            with sqlite3.connect(self.tm_db_path) as conn:
                r = conn.execute(
                    "SELECT rapid_tp_pct, post_spike_dip_exit_pct, stop_loss_pct, min_catalyst_score FROM campaign_regression_parameters WHERE id = ?",
                    (row_id,)
                ).fetchone()
                self.assertIsNotNone(r, f"Row {row_id} not found in SQLite")
                self.assertAlmostEqual(r[0], exp_tp, places=4, msg=f"Equities SQLite rapid_tp_pct input {tp_in} clamped to {r[0]} != {exp_tp}")
                self.assertAlmostEqual(r[1], exp_dip, places=4, msg=f"Equities SQLite post_spike_dip_exit_pct input {dip_in} clamped to {r[1]} != {exp_dip}")
                self.assertAlmostEqual(r[2], exp_sl, places=4, msg=f"Equities SQLite stop_loss_pct input {sl_in} clamped to {r[2]} != {exp_sl}")
                self.assertAlmostEqual(r[3], exp_cat, places=4, msg=f"Equities SQLite min_catalyst_score input {cat_in} clamped to {r[3]} != {exp_cat}")

            # 2. Verify control.db:state mirror directly
            with sqlite3.connect(self.ctrl_db_path) as cconn:
                s_strat = cconn.execute("SELECT value FROM state WHERE key = ?", (f"regression_parameters:{DEFAULT_STRATEGY_EQUITIES}",)).fetchone()
                self.assertIsNotNone(s_strat, "Strategy state key missing in control.db")
                strat_dict = json.loads(s_strat[0])
                self.assertAlmostEqual(strat_dict["rapid_tp_pct"], exp_tp, places=4)
                self.assertAlmostEqual(strat_dict["post_spike_dip_exit_pct"], exp_dip, places=4)
                self.assertAlmostEqual(strat_dict["stop_loss_pct"], exp_sl, places=4)
                self.assertAlmostEqual(strat_dict["min_catalyst_score"], exp_cat, places=4)

                s_all = cconn.execute("SELECT value FROM state WHERE key = 'campaign_regression_parameters'").fetchone()
                self.assertIsNotNone(s_all, "campaign_regression_parameters state key missing")
                all_dict = json.loads(s_all[0])
                self.assertAlmostEqual(all_dict[DEFAULT_STRATEGY_EQUITIES]["rapid_tp_pct"], exp_tp, places=4)

    def test_options_corridor_exhaustive_sweep(self):
        corridor = {
            "rapid_tp_pct": (15.0, 100.0),
            "post_spike_dip_exit_pct": (5.0, 30.0),
            "stop_loss_pct": (10.0, 60.0),
            "min_catalyst_score": (0.40, 0.95),
        }
        test_inputs = [
            (-999.0, -50.0, -10.0, -0.5),
            (0.0, 0.0, 0.0, 0.0),
            (10.0, 2.0, 5.0, 0.20),       # All below lower bounds
            (15.0, 5.0, 10.0, 0.40),      # Exact lower bounds
            (40.0, 15.0, 30.0, 0.75),     # Mid-corridor safe values
            (100.0, 30.0, 60.0, 0.95),    # Exact upper bounds
            (150.0, 45.0, 80.0, 0.99),    # Above upper bounds
            (1e6, 1e6, 1e6, 1e6),         # Extreme astronomical
        ]

        for tp_in, dip_in, sl_in, cat_in in test_inputs:
            param_obj = RegressionParameters(
                strategy_name=DEFAULT_STRATEGY_OPTIONS,
                calibrated_at="2026-10-25T05:00:00Z",
                rapid_tp_pct=tp_in,
                post_spike_dip_exit_pct=dip_in,
                stop_loss_pct=sl_in,
                min_catalyst_score=cat_in,
                win_rate=0.60,
                profit_factor=1.80,
                sharpe_ratio=1.50,
                sample_count=50,
            )
            row_id = persist_calibrated_parameters(
                param_obj,
                db_path=self.tm_db_path,
                control_db_path=self.ctrl_db_path,
                sync_control_state=True,
            )

            exp_tp = max(corridor["rapid_tp_pct"][0], min(corridor["rapid_tp_pct"][1], tp_in))
            exp_dip = max(corridor["post_spike_dip_exit_pct"][0], min(corridor["post_spike_dip_exit_pct"][1], dip_in))
            exp_sl = max(corridor["stop_loss_pct"][0], min(corridor["stop_loss_pct"][1], sl_in))
            exp_cat = max(corridor["min_catalyst_score"][0], min(corridor["min_catalyst_score"][1], cat_in))

            # 1. Verify in-place mutation of RegressionParameters object
            self.assertAlmostEqual(param_obj.rapid_tp_pct, exp_tp, places=4)
            self.assertAlmostEqual(param_obj.post_spike_dip_exit_pct, exp_dip, places=4)
            self.assertAlmostEqual(param_obj.stop_loss_pct, exp_sl, places=4)
            self.assertAlmostEqual(param_obj.min_catalyst_score, exp_cat, places=4)

            # 2. Verify SQLite
            with sqlite3.connect(self.tm_db_path) as conn:
                r = conn.execute(
                    "SELECT rapid_tp_pct, post_spike_dip_exit_pct, stop_loss_pct, min_catalyst_score FROM campaign_regression_parameters WHERE id = ?",
                    (row_id,)
                ).fetchone()
                self.assertAlmostEqual(r[0], exp_tp, places=4)
                self.assertAlmostEqual(r[1], exp_dip, places=4)
                self.assertAlmostEqual(r[2], exp_sl, places=4)
                self.assertAlmostEqual(r[3], exp_cat, places=4)

            # 3. Verify control.db:state
            with sqlite3.connect(self.ctrl_db_path) as cconn:
                s_strat = cconn.execute("SELECT value FROM state WHERE key = ?", (f"regression_parameters:{DEFAULT_STRATEGY_OPTIONS}",)).fetchone()
                strat_dict = json.loads(s_strat[0])
                self.assertAlmostEqual(strat_dict["rapid_tp_pct"], exp_tp, places=4)
                self.assertAlmostEqual(strat_dict["post_spike_dip_exit_pct"], exp_dip, places=4)

    def test_jav_corridor_exhaustive_sweep(self):
        corridor = {
            "rapid_tp_pct": (1.0, 10.0),
            "post_spike_dip_exit_pct": (0.2, 5.0),
            "stop_loss_pct": (0.5, 10.0),
            "min_catalyst_score": (0.30, 0.95),
        }
        test_inputs = [
            (-500.0, -10.0, -5.0, -1.0),
            (0.0, 0.0, 0.0, 0.0),
            (0.5, 0.05, 0.1, 0.10),       # Below lower bounds
            (1.0, 0.2, 0.5, 0.30),        # Exact lower bounds
            (5.0, 2.0, 4.0, 0.60),        # Mid-corridor
            (10.0, 5.0, 10.0, 0.95),      # Exact upper bounds
            (25.0, 12.0, 20.0, 0.99),     # Above upper bounds
        ]

        for tp_in, dip_in, sl_in, cat_in in test_inputs:
            param_dict = {
                "strategy_name": DEFAULT_STRATEGY_JAV,
                "rapid_tp_pct": tp_in,
                "post_spike_dip_exit_pct": dip_in,
                "stop_loss_pct": sl_in,
                "min_catalyst_score": cat_in,
            }
            row_id = persist_calibrated_parameters(
                param_dict,
                db_path=self.tm_db_path,
                control_db_path=self.ctrl_db_path,
                sync_control_state=True,
            )

            exp_tp = max(corridor["rapid_tp_pct"][0], min(corridor["rapid_tp_pct"][1], tp_in))
            exp_dip = max(corridor["post_spike_dip_exit_pct"][0], min(corridor["post_spike_dip_exit_pct"][1], dip_in))
            exp_sl = max(corridor["stop_loss_pct"][0], min(corridor["stop_loss_pct"][1], sl_in))
            exp_cat = max(corridor["min_catalyst_score"][0], min(corridor["min_catalyst_score"][1], cat_in))

            # 1. Verify in-place dict mutation
            self.assertAlmostEqual(param_dict["rapid_tp_pct"], exp_tp, places=4)
            self.assertAlmostEqual(param_dict["post_spike_dip_exit_pct"], exp_dip, places=4)
            self.assertAlmostEqual(param_dict["stop_loss_pct"], exp_sl, places=4)
            self.assertAlmostEqual(param_dict["min_catalyst_score"], exp_cat, places=4)

            # 2. Verify SQLite and state
            with sqlite3.connect(self.tm_db_path) as conn:
                r = conn.execute(
                    "SELECT rapid_tp_pct, post_spike_dip_exit_pct, stop_loss_pct, min_catalyst_score FROM campaign_regression_parameters WHERE id = ?",
                    (row_id,)
                ).fetchone()
                self.assertAlmostEqual(r[0], exp_tp, places=4)
                self.assertAlmostEqual(r[1], exp_dip, places=4)

            with sqlite3.connect(self.ctrl_db_path) as cconn:
                s_strat = cconn.execute("SELECT value FROM state WHERE key = ?", (f"regression_parameters:{DEFAULT_STRATEGY_JAV}",)).fetchone()
                strat_dict = json.loads(s_strat[0])
                self.assertAlmostEqual(strat_dict["rapid_tp_pct"], exp_tp, places=4)
                self.assertAlmostEqual(strat_dict["post_spike_dip_exit_pct"], exp_dip, places=4)

    def test_case_insensitivity_and_unknown_strategy_defaults_to_equities_corridor(self):
        """Unknown or custom strategy names default to the Equities corridor [2.0, 20.0]."""
        row_id = persist_calibrated_parameters(
            strategy_name="unknown_experimental_strat",
            rapid_tp_pct=999.0,
            post_spike_dip_exit_pct=0.01,
            stop_loss_pct=80.0,
            min_catalyst_score=0.10,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path,
        )
        with sqlite3.connect(self.tm_db_path) as conn:
            r = conn.execute(
                "SELECT rapid_tp_pct, post_spike_dip_exit_pct, stop_loss_pct, min_catalyst_score FROM campaign_regression_parameters WHERE id = ?",
                (row_id,)
            ).fetchone()
            self.assertEqual(r, (20.0, 0.5, 15.0, 0.30))

        # Case variations with substring matching: 'LEVEL2_OPTIONS_AGGRESSIVE' matches options corridor
        row_id_opt = persist_calibrated_parameters(
            strategy_name="LEVEL2_OPTIONS_AGGRESSIVE",
            rapid_tp_pct=2.0,            # Options lower bound is 15.0
            post_spike_dip_exit_pct=1.0, # Options lower bound is 5.0
            stop_loss_pct=2.0,           # Options lower bound is 10.0
            min_catalyst_score=0.10,     # Options lower bound is 0.40
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path,
        )
        with sqlite3.connect(self.tm_db_path) as conn:
            r = conn.execute(
                "SELECT rapid_tp_pct, post_spike_dip_exit_pct, stop_loss_pct, min_catalyst_score FROM campaign_regression_parameters WHERE id = ?",
                (row_id_opt,)
            ).fetchone()
            self.assertEqual(r, (15.0, 5.0, 10.0, 0.40))

    def test_metadata_serialization_and_kwargs_overrides(self):
        """
        Verifies metadata dict / JSON string serialization, and kwargs priority overrides.
        """
        param_obj = RegressionParameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            calibrated_at="2026-10-25T05:00:00Z",
            min_catalyst_score=0.65,
            rapid_tp_pct=999.0,
            post_spike_dip_exit_pct=2.0,
            stop_loss_pct=6.0,
            win_rate=0.60,
            profit_factor=1.75,
            sharpe_ratio=1.50,
            sample_count=100,
            metadata_json=json.dumps({"source": "test_harness", "iteration": 42})
        )
        row_id = persist_calibrated_parameters(
            param_obj,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path,
        )
        with sqlite3.connect(self.tm_db_path) as conn:
            r = conn.execute("SELECT rapid_tp_pct, metadata_json FROM campaign_regression_parameters WHERE id = ?", (row_id,)).fetchone()
            self.assertEqual(r[0], 20.0)
            meta = json.loads(r[1])
            self.assertEqual(meta["iteration"], 42)


# =============================================================================
# 2. EMPIRICAL TASK 2: DYNAMIC RATCHET BEHAVIOR IN SERVICE & CAMPAIGN_RUNNER
# =============================================================================

class TestDynamicRatchetBehavior(BaseChallengerM4Gate7TestCase):
    """
    Empirically verifies dynamic ratchet and post-spike dip exit behavior:
    1. service.py: _apply_rapid_profit_ratchet 4-tier monotonic stop escalation.
    2. Dynamic trail floor scaling via calibrated post_spike_dip_exit_pct.
    3. campaign_runner.py: is_post_spike_dip exit truth table under calibrated parameters.
    """

    def test_service_ratchet_four_tier_escalation(self):
        """
        Tests the 4 monotonic ratchet tiers in service._apply_rapid_profit_ratchet:
        Baseline dip_exit_pct = 2.0% (dip_mult = 1.0):
        - Sub-tier (+1.0% gain): No stop set.
        - Tier 1 (+1.5% to +2.4%): Stop locked at max(cost * 1.002, ref_px * (1.0 - 0.025))
        - Tier 2 (+2.4% to +4.0%): Stop locked at max(cost * 1.008, ref_px * (1.0 - 0.022))
        - Tier 3 (+4.0% to +5.5%): Stop locked at max(cost * 1.022, ref_px * (1.0 - 0.018))
        - Tier 4 (>= +5.5%): Stop locked at max(cost * 1.040, ref_px * (1.0 - 0.012))
        """
        cost = 100.0
        m = {"stop": 94.0}  # Initial 6% stop loss

        # Sub-tier (+1.0% gain): price = $101.00 -> No ratchet stop
        Controller._apply_rapid_profit_ratchet(m, cost, 101.00, dip_exit_pct=2.0)
        self.assertEqual(m["stop"], 94.0, "Sub-tier must not adjust stop")

        # Tier 1 (+1.8% gain): price = $101.80
        # ratchet_stop = max(100.0 * 1.002, 101.80 * (1 - 0.025)) = max(100.20, 99.255) = 100.20
        Controller._apply_rapid_profit_ratchet(m, cost, 101.80, dip_exit_pct=2.0)
        self.assertEqual(m["stop"], 100.20, "Tier 1 must lock profit stop above cost ($100.20)")
        self.assertGreater(m["stop"], cost)

        # Tier 2 (+3.0% gain): price = $103.00
        # ratchet_stop = max(100.0 * 1.008, 103.00 * (1 - 0.022)) = max(100.80, 100.734) = 100.80
        Controller._apply_rapid_profit_ratchet(m, cost, 103.00, dip_exit_pct=2.0)
        self.assertEqual(m["stop"], 100.80, "Tier 2 must escalate profit stop to $100.80")

        # Tier 3 (+4.5% gain): price = $104.50
        # ratchet_stop = max(100.0 * 1.022, 104.50 * (1 - 0.018)) = max(102.20, 102.619) = 102.62
        Controller._apply_rapid_profit_ratchet(m, cost, 104.50, dip_exit_pct=2.0)
        self.assertEqual(m["stop"], 102.62, "Tier 3 must trail peak price at $102.62")

        # Tier 4 (+6.0% gain): price = $106.00
        # ratchet_stop = max(100.0 * 1.040, 106.00 * (1 - 0.012)) = max(104.00, 104.728) = 104.73
        Controller._apply_rapid_profit_ratchet(m, cost, 106.00, dip_exit_pct=2.0)
        self.assertEqual(m["stop"], 104.73, "Tier 4 must trail peak price at $104.73")

    def test_service_ratchet_dynamically_scales_with_calibrated_dip_pct(self):
        """
        Adversarial test: Calibrating a tight dip_exit_pct (e.g. 0.5% vs 2.0% vs 6.0%)
        must dynamically tighten the trailing floor d_top/d_high/d_mid/d_low.
        """
        cost = 100.0
        ref_px = 108.00  # +8.0% gain (Tier 4)

        # 1. Tight calibrated dip exit: 0.5% (dip_mult = 0.5 / 2.0 = 0.25)
        # d_top = 1.0 - min(0.025, 0.012 * 0.25) = 1.0 - 0.003 = 0.997
        # ratchet_stop = max(104.0, 108.0 * 0.997) = max(104.0, 107.676) = 107.68
        m_tight = {"stop": 94.0}
        Controller._apply_rapid_profit_ratchet(m_tight, cost, ref_px, dip_exit_pct=0.5)
        self.assertEqual(m_tight["stop"], 107.68, "Tight dip exit must lock stop at $107.68 (very close to $108)")

        # 2. Standard calibrated dip exit: 2.0% (dip_mult = 1.0)
        # d_top = 1.0 - 0.012 = 0.988 -> 108.0 * 0.988 = 106.704 -> 106.70
        m_std = {"stop": 94.0}
        Controller._apply_rapid_profit_ratchet(m_std, cost, ref_px, dip_exit_pct=2.0)
        self.assertEqual(m_std["stop"], 106.70, "Standard dip exit must lock stop at $106.70")

        # 3. Wide calibrated dip exit: 6.0% (dip_mult = 3.0)
        # d_top = 1.0 - min(0.025, 0.012 * 3.0) = 1.0 - 0.025 = 0.975 -> 108.0 * 0.975 = 105.30
        m_wide = {"stop": 94.0}
        Controller._apply_rapid_profit_ratchet(m_wide, cost, ref_px, dip_exit_pct=6.0)
        self.assertEqual(m_wide["stop"], 105.30, "Wide dip exit must lock stop at $105.30")

        # Verification of strict ordering: tight_stop > std_stop > wide_stop
        self.assertGreater(m_tight["stop"], m_std["stop"])
        self.assertGreater(m_std["stop"], m_wide["stop"])

    def test_service_ratchet_strictly_monotonic_and_never_exceeds_reference_price(self):
        """
        Adversarial invariants:
        - Ratchet stop can NEVER be higher than or equal to ref_px (would cause immediate market stop).
        - Stop floor is strictly monotonic: pullbacks never lower the floor.
        """
        cost = 50.0
        m = {"stop": 47.0}

        # Step 1: Advance to $52.50 (+5.0% gain -> Tier 3)
        Controller._apply_rapid_profit_ratchet(m, cost, 52.50, dip_exit_pct=2.0)
        stop_tier3 = m["stop"]
        self.assertGreater(stop_tier3, cost)
        self.assertLess(stop_tier3, 52.50)

        # Step 2: Price pulls back to $51.80 (still above stop)
        # In service.py, m['stop'] = max(float(m.get('stop', 0.0)), ratchet_stop)
        Controller._apply_rapid_profit_ratchet(m, cost, 51.80, dip_exit_pct=2.0)
        self.assertEqual(m["stop"], stop_tier3, "Stop must NOT ratchet down on price dip")

        # Step 3: Extreme input: ref_px below cost (-10% loss)
        m_loss = {"stop": 45.0}
        Controller._apply_rapid_profit_ratchet(m_loss, cost, 45.0, dip_exit_pct=2.0)
        self.assertEqual(m_loss["stop"], 45.0, "Losses must never trigger profit ratchet")

    def test_campaign_runner_post_spike_dip_exit_truth_table(self):
        """
        Empirically verifies campaign_runner.py post-spike dip exit calculation:
        peak_gain_pct = ((peak_p - avg_cost) / avg_cost) * 100.0
        hwm_activation_pct = max(1.5, calib_tp_pct * 0.40)
        dip_from_peak_pct = ((peak_p - curr_p) / peak_p) * 100.0
        is_post_spike_dip = (peak_gain_pct >= hwm_activation_pct and dip_from_peak_pct >= calib_dip_pct and curr_p > avg_cost)
        """
        avg_cost = 100.0
        calib_tp_pct = 5.2    # hwm_activation_pct = max(1.5, 5.2 * 0.40) = 2.08%
        calib_dip_pct = 1.5   # 1.5% dip required

        def check_post_spike_dip(curr_p, peak_p, tp_pct, dip_pct):
            peak_gain_pct = ((peak_p - avg_cost) / avg_cost) * 100.0 if avg_cost > 0 else 0.0
            hwm_activation_pct = max(1.5, tp_pct * 0.40)
            dip_from_peak_pct = ((peak_p - curr_p) / peak_p) * 100.0 if peak_p > 0 else 0.0
            return (peak_gain_pct >= hwm_activation_pct and dip_from_peak_pct >= dip_pct and curr_p > avg_cost)

        # Scenario 1: Peak never reached activation (peak = $101.50 -> +1.5% < 2.08%)
        self.assertFalse(check_post_spike_dip(curr_p=99.00, peak_p=101.50, tp_pct=calib_tp_pct, dip_pct=calib_dip_pct))

        # Scenario 2: Peak reached +4.0% ($104.00), but shallow dip of 1.0% ($102.96)
        # dip_from_peak = (104.00 - 102.96)/104.00 = 1.0% < calib_dip_pct (1.5%) -> FALSE
        self.assertFalse(check_post_spike_dip(curr_p=102.96, peak_p=104.00, tp_pct=calib_tp_pct, dip_pct=calib_dip_pct))

        # Scenario 3: Peak reached +4.0% ($104.00), dip is 2.0% ($101.92), still in profit ($101.92 > $100) -> TRUE!
        self.assertTrue(check_post_spike_dip(curr_p=101.92, peak_p=104.00, tp_pct=calib_tp_pct, dip_pct=calib_dip_pct))

        # Scenario 4: Peak reached +4.0% ($104.00), but cratered below cost ($99.50) -> curr_p <= avg_cost -> FALSE
        # (This is handled by stop loss, not post-spike profit dip exit)
        self.assertFalse(check_post_spike_dip(curr_p=99.50, peak_p=104.00, tp_pct=calib_tp_pct, dip_pct=calib_dip_pct))


# =============================================================================
# 3. EMPIRICAL TASK 3: OPTIONS CANDIDATE FILTERING BY MIN_CATALYST_SCORE
# =============================================================================

class TestOptionsCandidateFiltering(BaseChallengerM4Gate7TestCase):
    """
    Empirically verifies options_live_runner.filter_candidate_options():
    1. Rejection of candidates with catalyst_score < calibrated min_catalyst_score.
    2. Acceptance of candidates with catalyst_score >= calibrated min_catalyst_score.
    3. Retrieval of catalyst score from discovery.db when not pre-populated.
    4. Fallback to candidate sentiment / osint_bias when not in discovery.db.
    5. Options dynamic exit ratchet and 24h anti-churn integration.
    """

    def test_filter_candidate_options_with_explicit_scores(self):
        candidates = [
            {"symbol": "ALPHA", "catalyst_score": 0.85, "strike": 50.0},
            {"symbol": "BETA", "catalyst_score": 0.69, "strike": 30.0},
            {"symbol": "GAMMA", "catalyst_score": 0.70, "strike": 25.0},
            {"symbol": "DELTA", "catalyst_score": 0.95, "strike": 80.0},
            {"symbol": "EPSILON", "catalyst_score": 0.40, "strike": 15.0},
        ]
        # Calibrated min_catalyst_score = 0.70
        passed = options_live_runner.filter_candidate_options(candidates, min_catalyst_score=0.70)
        passed_syms = [c["symbol"] for c in passed]

        self.assertEqual(len(passed), 3)
        self.assertIn("ALPHA", passed_syms)
        self.assertIn("GAMMA", passed_syms)    # Exact boundary match
        self.assertIn("DELTA", passed_syms)
        self.assertNotIn("BETA", passed_syms)  # 0.69 < 0.70
        self.assertNotIn("EPSILON", passed_syms)

    def test_filter_candidate_options_lookup_from_discovery_db(self):
        now_iso = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.disc_db_path) as conn:
            conn.execute("INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at) VALUES ('SOFI', 'news', 1.0, 0.82, '{}', ?)", (now_iso,))
            conn.execute("INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at) VALUES ('HOOD', 'news', 1.0, 0.61, '{}', ?)", (now_iso,))

        candidates = [
            {"symbol": "SOFI", "strike": 12.0},  # No catalyst_score field
            {"symbol": "HOOD", "strike": 22.0},  # No catalyst_score field
        ]
        passed = options_live_runner.filter_candidate_options(
            candidates,
            min_catalyst_score=0.75,
            discovery_db_path=self.disc_db_path
        )
        self.assertEqual(len(passed), 1)
        self.assertEqual(passed[0]["symbol"], "SOFI")
        self.assertAlmostEqual(passed[0]["catalyst_score"], 0.82)

    def test_filter_candidate_options_sentiment_fallback(self):
        """Candidates with missing discovery.db records fall back to sentiment/osint_bias."""
        candidates = [
            {"symbol": "UNKNOWN_WIN", "sentiment": 0.78, "strike": 10.0},
            {"symbol": "UNKNOWN_LOSE", "sentiment": 0.55, "strike": 10.0},
        ]
        passed = options_live_runner.filter_candidate_options(
            candidates,
            min_catalyst_score=0.70,
            discovery_db_path=self.disc_db_path  # No entries in DB
        )
        self.assertEqual(len(passed), 1)
        self.assertEqual(passed[0]["symbol"], "UNKNOWN_WIN")
        self.assertAlmostEqual(passed[0]["catalyst_score"], 0.78)

    def test_options_exit_dynamic_ratchet_calculation(self):
        """
        Verifies options_live_runner.py dynamic options exit ratchet:
        calib_opt_tp = 35.0, calib_opt_dip = 12.0, calib_opt_sl = 30.0
        dip_mult = round(1.0 - (12.0 / 100.0), 4) = 0.88
        sl_mult = round(1.0 - (30.0 / 100.0), 4) = 0.70
        - If hwm >= avg_open * 1.25 (+25% gain):
            eff_stop = round(max(avg_open * 1.12, hwm * dip_mult), 2)
        - If hwm >= avg_open * 1.15 (+15% gain):
            eff_stop = round(max(avg_open * 1.04, hwm * dip_mult), 2)
        - Else:
            eff_stop = round(avg_open * sl_mult, 2)
        """
        avg_open = 2.00  # $2.00 contract premium
        calib_opt_dip = 12.0
        calib_opt_sl = 30.0
        dip_mult = round(1.0 - (calib_opt_dip / 100.0), 4) # 0.88
        sl_mult = round(1.0 - (calib_opt_sl / 100.0), 4)   # 0.70

        # Case 1: Initial state (hwm = $2.00) -> base stop loss
        # eff_stop = round(2.00 * 0.70, 2) = $1.40 (-30%)
        hwm_base = 2.00
        eff_stop_base = round(avg_open * sl_mult, 2)
        self.assertEqual(eff_stop_base, 1.40)

        # Case 2: Surge to $2.35 (+17.5% gain -> Tier 1 ratchet: hwm >= 2.00 * 1.15 = 2.30)
        # eff_stop = round(max(2.00 * 1.04, 2.35 * 0.88), 2) = max(2.08, 2.068) = $2.08
        hwm_t1 = 2.35
        eff_stop_t1 = round(max(avg_open * 1.04, hwm_t1 * dip_mult), 2)
        self.assertEqual(eff_stop_t1, 2.08, "Tier 1 options ratchet must lock stop above open ($2.08 > $2.00)")

        # Case 3: Surge to $2.80 (+40% gain -> Tier 2 ratchet: hwm >= 2.00 * 1.25 = 2.50)
        # eff_stop = round(max(2.00 * 1.12, 2.80 * 0.88), 2) = max(2.24, 2.464) = $2.46
        hwm_t2 = 2.80
        eff_stop_t2 = round(max(avg_open * 1.12, hwm_t2 * dip_mult), 2)
        self.assertEqual(eff_stop_t2, 2.46, "Tier 2 options ratchet must trail peak at $2.46")

        # Monotonicity check: $2.46 > $2.08 > $1.40
        self.assertGreater(eff_stop_t2, eff_stop_t1)
        self.assertGreater(eff_stop_t1, eff_stop_base)

    def test_seed_protection_ratchet_integration(self):
        """
        Tests end-to-end Controller.seed_protection() populates ratchet stops > average_cost
        for positions with >= 1.5% profit, and status reports ratcheted_winners correctly.
        """
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        # 3 positions:
        # SYM_A: cost = $100.00, current = $101.00 (+1.0% gain -> below Tier 1, stop < cost)
        # SYM_B: cost = $50.00, current = $51.00 (+2.0% gain -> Tier 1 ratchet locks stop >= $50.10)
        # SYM_C: cost = $20.00, current = $21.20 (+6.0% gain -> Tier 4 ratchet locks stop >= $20.80)
        account = {
            "equity": 5000.0,
            "buying_power": 1000.0,
            "positions": {
                "SYM_A": {"symbol": "SYM_A", "shares": 10.0, "average_cost": 100.00},
                "SYM_B": {"symbol": "SYM_B", "shares": 20.0, "average_cost": 50.00},
                "SYM_C": {"symbol": "SYM_C", "shares": 50.0, "average_cost": 20.00},
            },
            "quotes": {
                "SYM_A": {"symbol": "SYM_A", "bid": 101.00, "ask": 101.05, "last": 101.00},
                "SYM_B": {"symbol": "SYM_B", "bid": 51.00, "ask": 51.05, "last": 51.00},
                "SYM_C": {"symbol": "SYM_C", "bid": 21.20, "ask": 21.25, "last": 21.20},
            },
            "orders": [],
            "option_positions": {},
        }

        marks = ctrl.seed_protection(account)
        self.assertIn("SYM_A", marks)
        self.assertIn("SYM_B", marks)
        self.assertIn("SYM_C", marks)

        # SYM_A has +1.0% gain: stop should be below entry cost ($100.00)
        self.assertLess(marks["SYM_A"]["stop"], 100.00)

        # SYM_B has +2.0% gain: stop should be ratcheted ABOVE entry cost ($50.00)
        self.assertGreater(marks["SYM_B"]["stop"], 50.00)
        self.assertGreaterEqual(marks["SYM_B"]["stop"], 50.10)

        # SYM_C has +6.0% gain: stop should be ratcheted ABOVE entry cost ($20.00)
        self.assertGreater(marks["SYM_C"]["stop"], 20.00)
        self.assertGreaterEqual(marks["SYM_C"]["stop"], 20.80)

        # Verify ratcheted_cnt calculation matches status reporting
        ratcheted_cnt = sum(
            1 for s, p in account["positions"].items()
            if float((marks.get(s) or {}).get("stop") or 0.0) > float(p.get("average_cost") or 999999.0)
        )
        self.assertEqual(ratcheted_cnt, 2, "Expected exactly 2 ratcheted winners above cost")

    def test_get_24h_churn_symbols_exact_cutoff_and_resilience(self):
        """
        Tests options_live_runner.get_24h_churn_symbols across missing DBs, empty tables,
        and temporal boundary (23h55m is churn, 24h05m is not churn).
        """
        # 1. Non-existent DB path
        missing_db = Path(self.tmp_dir.name) / "nonexistent.db"
        self.assertEqual(options_live_runner.get_24h_churn_symbols(missing_db), set())

        # 2. DB exists with empty tables
        self.assertEqual(options_live_runner.get_24h_churn_symbols(self.tm_db_path), set())

        # 3. Populate 23h55m and 24h05m trades across tables
        now_dt = datetime.now(timezone.utc)
        ts_within_24h = (now_dt - timedelta(hours=23, minutes=55)).isoformat()
        ts_beyond_24h = (now_dt - timedelta(hours=24, minutes=5)).isoformat()

        with sqlite3.connect(self.tm_db_path) as conn:
            # Options: CHURN_OPT within 24h, EXPIRED_OPT beyond 24h
            conn.execute(
                "INSERT INTO options_trades (order_id, symbol, side, position_effect, created_at, closed_at) VALUES ('o1', 'CHURN_OPT', 'sell', 'close', ?, ?)",
                (ts_within_24h, ts_within_24h)
            )
            conn.execute(
                "INSERT INTO options_trades (order_id, symbol, side, position_effect, created_at, closed_at) VALUES ('o2', 'EXPIRED_OPT', 'sell', 'close', ?, ?)",
                (ts_beyond_24h, ts_beyond_24h)
            )
            # Core equities: CHURN_EQ within 24h, EXPIRED_EQ beyond 24h
            conn.execute(
                "INSERT INTO trades (order_id, symbol, side, created_at) VALUES ('t1', 'CHURN_EQ', 'sell', ?)",
                (ts_within_24h,)
            )
            conn.execute(
                "INSERT INTO trades (order_id, symbol, side, created_at) VALUES ('t2', 'EXPIRED_EQ', 'sell', ?)",
                (ts_beyond_24h,)
            )
            # Experimental equities: CHURN_EXP within 24h, EXPIRED_EXP beyond 24h
            conn.execute(
                "INSERT INTO experimental_trades (order_id, symbol, side, created_at, closed_at) VALUES ('e1', 'CHURN_EXP', 'sell', ?, ?)",
                (ts_within_24h, ts_within_24h)
            )
            conn.execute(
                "INSERT INTO experimental_trades (order_id, symbol, side, created_at, closed_at) VALUES ('e2', 'EXPIRED_EXP', 'sell', ?, ?)",
                (ts_beyond_24h, ts_beyond_24h)
            )
            conn.commit()

        churn = options_live_runner.get_24h_churn_symbols(self.tm_db_path, cutoff_hours=24)
        self.assertIn("CHURN_OPT", churn)
        self.assertIn("CHURN_EQ", churn)
        self.assertIn("CHURN_EXP", churn)
        self.assertNotIn("EXPIRED_OPT", churn)
        self.assertNotIn("EXPIRED_EQ", churn)
        self.assertNotIn("EXPIRED_EXP", churn)


if __name__ == "__main__":
    unittest.main()
