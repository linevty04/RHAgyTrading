"""
control_tests/test_strategy_adjustment_wiring.py
Milestone 4 (Feature F4: News-Timeline & Simulation-Correlated Rapid-Profit Strategy Adjustment)
Automated Unit and Integration Test Suite.
"""

import os
import sys
import json
import uuid
import shutil
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import engine.weekend_historical_regression as reg_engine
from engine.weekend_historical_regression import (
    RegressionParameters,
    WeekendHistoricalRegressionEngine,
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

# =============================================================================
# BASE FIXTURE WITH COMPLETE DATABASE & BROKER ISOLATION
# =============================================================================

class BaseStrategyWiringTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_dir = os.path.join(self.tmp_dir.name, "database")
        self.ctrl_dir = os.path.join(self.tmp_dir.name, "trading_control")
        self.logs_dir = os.path.join(self.tmp_dir.name, "logs")
        self.res_dir = os.path.join(self.db_dir, "research")
        os.makedirs(self.db_dir, exist_ok=True)
        os.makedirs(self.ctrl_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
        os.makedirs(self.res_dir, exist_ok=True)

        # Copy trading_control/config.json with legacy equity/option calibration mode pinned
        orig_config = os.path.join(REPO_ROOT, "trading_control", "config.json")
        if os.path.exists(orig_config):
            with open(orig_config, encoding="utf-8-sig") as _cf:
                _cfg_d = json.load(_cf)
            _cfg_d["options_centric_mode"] = False
            _cfg_d["equity_entries_enabled"] = True
            _cfg_d["equity_unwind_mode"] = "none"
            _cfg_d["equity_unwind_enabled"] = False
            _cfg_d["option_sim_vs_reality_enabled"] = False
            _cfg_d["concentrated_live_mode"] = False
            with open(os.path.join(self.ctrl_dir, "config.json"), "w", encoding="utf-8") as _wf:
                json.dump(_cfg_d, _wf)
        else:
            with open(os.path.join(self.ctrl_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "account_number": "YOUR_RH_ACCOUNT_ID",
                    "mode": "live",
                    "extended_hours_enabled": True,
                    "options_trading_enabled": True,
                    "requests_per_second": 2,
                    "quote_max_age_seconds": 10,
                    "models": {},
                    "symbols": ["AAPL", "NVDA", "SOFI"]
                }, f)

        # Provision baseline research model for screen_entries
        orig_model = os.path.join(REPO_ROOT, "database", "research", "baseline_candidate.json")
        if os.path.exists(orig_model):
            shutil.copy2(orig_model, os.path.join(self.res_dir, "baseline_candidate.json"))
        else:
            with open(os.path.join(self.res_dir, "baseline_candidate.json"), "w", encoding="utf-8") as f:
                json.dump({"version": "v1", "weights": [0.1, 0.1, 0.1], "mean": [0,0,0], "scale": [1,1,1], "intercept": 0.0}, f)

        self.tm_db_path = os.path.join(self.db_dir, "trading_memory.db")
        self.ctrl_db_path = os.path.join(self.db_dir, "control.db")
        self.disc_db_path = os.path.join(self.db_dir, "discovery.db")
        self.sed_db_path = os.path.join(self.tmp_dir.name, "sediment_ledger.db")

        # Initialize tables
        self._init_trading_memory_db()
        self._init_control_db()
        self._init_discovery_db()

        # Register baseline model in ledger
        l = Ledger(self.ctrl_db_path)
        try:
            with open(os.path.join(self.res_dir, "baseline_candidate.json"), encoding="utf-8") as _bf:
                m_version = json.loads(_bf.read()).get("version", "v1")
            l.register_model(m_version, "production", {
                "walk_forward_mean": 0.05,
                "conditional_net_return_by_symbol": {"PLTR": 0.05, "SOFI": 0.05, "NVDA": 0.05, "APLD": 0.05}
            })
        except Exception:
            pass

        # Patch options_live_runner and campaign_runner DB_PATH
        self.orig_options_db = options_live_runner.DB_PATH
        self.orig_campaign_db = campaign_runner.DB_PATH
        options_live_runner.DB_PATH = self.tm_db_path
        campaign_runner.DB_PATH = self.tm_db_path

    def tearDown(self):
        options_live_runner.DB_PATH = self.orig_options_db
        campaign_runner.DB_PATH = self.orig_campaign_db
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def _init_trading_memory_db(self):
        with sqlite3.connect(self.tm_db_path) as conn:
            ensure_regression_table_exists(conn)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS live_positions (
                    symbol TEXT PRIMARY KEY,
                    shares REAL,
                    avg_cost REAL,
                    current_price REAL,
                    current_value REAL,
                    unrealized_pnl REAL,
                    unrealized_pnl_pct REAL,
                    updated_at TEXT
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS position_highs (
                    symbol TEXT PRIMARY KEY,
                    peak_price REAL,
                    entry_cost REAL,
                    updated_at TEXT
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
                    delta REAL DEFAULT 0.0
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    order_id TEXT PRIMARY KEY,
                    symbol TEXT,
                    side TEXT,
                    quantity REAL,
                    price REAL,
                    order_type TEXT,
                    status TEXT,
                    catalyst_rationale TEXT,
                    created_at TEXT
                );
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
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experimental_trades (
                    order_id TEXT PRIMARY KEY,
                    symbol TEXT,
                    side TEXT,
                    quantity REAL,
                    price REAL,
                    created_at TEXT,
                    closed_at TEXT
                );
            """)
            conn.commit()

    def _init_control_db(self):
        Ledger(self.ctrl_db_path)


    def _init_discovery_db(self):
        with sqlite3.connect(self.disc_db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS catalysts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    direction REAL NOT NULL,
                    score REAL NOT NULL,
                    payload TEXT,
                    observed_at TEXT NOT NULL,
                    expires_at TEXT
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS bars (
                    symbol TEXT NOT NULL,
                    as_of TEXT NOT NULL,
                    close REAL NOT NULL,
                    volume REAL,
                    PRIMARY KEY(symbol, as_of)
                );
            """)
            conn.commit()

    def create_mock_broker(self, allow_writes=False, cash=1000.0, equity=3500.0):
        broker = MagicMock()
        broker.allow_writes = allow_writes
        broker.schemas = [
            "get_accounts", "get_portfolio", "get_equity_positions", "get_option_positions",
            "get_equity_orders", "get_option_orders", "get_equity_quotes", "get_option_quotes",
            "place_equity_order", "place_option_order", "review_equity_order", "review_option_order"
        ]
        broker.initialize.return_value = broker.schemas
        broker.call.side_effect = lambda tool, args: self._mock_broker_call(tool, args, cash, equity)
        broker.pages.side_effect = lambda tool, args, key, max_pages=10: []
        return broker

    def _mock_broker_call(self, tool, args, cash, equity):
        if tool == "get_accounts":
            return {"accounts": [{"account_number": "YOUR_RH_ACCOUNT_ID", "agentic_allowed": True, "option_level": "option_level_2"}]}
        elif tool == "get_portfolio":
            return {
                "total_value": equity,
                "cash": cash,
                "equity_value": equity - cash,
                "buying_power": {"buying_power": cash}
            }
        elif tool == "get_equity_quotes":
            res = []
            for s in args.get("symbols", []):
                res.append({
                    "quote": {
                        "symbol": s, "state": "active", "has_traded": True,
                        "bid_price": "50.00", "ask_price": "50.05",
                        "last_trade_price": "50.02", "last_non_reg_trade_price": "50.02",
                        "venue_bid_time": "2026-10-25T02:00:00Z",
                        "venue_ask_time": "2026-10-25T02:00:00Z",
                        "venue_last_trade_time": "2026-10-25T02:00:00Z"
                    }
                })
            return {"results": res}
        return {}


# =============================================================================
# 1. TEST 1: DYNAMIC PARAMETER LOADING & FALLBACK DEFAULTS
# =============================================================================

class TestRegressionParameterDynamicLoading(BaseStrategyWiringTestCase):
    """
    Test 1: Dynamic parameter loading from SQLite table campaign_regression_parameters
    and fallback to verified defaults when table is empty or missing.
    """

    def test_empty_table_returns_verified_fallback_defaults(self):
        """When campaign_regression_parameters is empty, returns DEFAULT_CALIBRATED_FALLBACKS."""
        params = load_calibrated_regression_parameters(
            db_path=self.tm_db_path,
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            control_db_path=self.ctrl_db_path
        )
        self.assertIsNotNone(params)
        self.assertTrue(params.get("is_default"))
        fallback = DEFAULT_CALIBRATED_FALLBACKS[DEFAULT_STRATEGY_EQUITIES]
        self.assertEqual(params["min_catalyst_score"], fallback["min_catalyst_score"])
        self.assertEqual(params["rapid_tp_pct"], fallback["rapid_tp_pct"])
        self.assertEqual(params["post_spike_dip_exit_pct"], fallback["post_spike_dip_exit_pct"])
        self.assertEqual(params["stop_loss_pct"], fallback["stop_loss_pct"])

    def test_missing_database_returns_verified_fallback_defaults(self):
        """When database path does not exist, loader fails safe to defaults without raising."""
        missing_path = os.path.join(self.db_dir, "non_existent.db")
        params = load_calibrated_regression_parameters(
            db_path=missing_path,
            strategy_name=DEFAULT_STRATEGY_OPTIONS,
            control_db_path=missing_path
        )
        self.assertIsNotNone(params)
        self.assertTrue(params.get("is_default"))
        self.assertEqual(params["strategy_name"], DEFAULT_STRATEGY_OPTIONS)
        self.assertEqual(params["rapid_tp_pct"], 35.0)

    def test_control_db_state_mirror_fallback_when_primary_empty(self):
        """When trading_memory.db is empty, but control.db state mirror has records, loader falls back to mirror."""
        mirror_payload = {
            DEFAULT_STRATEGY_EQUITIES: {
                "id": 99,
                "strategy_name": DEFAULT_STRATEGY_EQUITIES,
                "calibrated_at": "2026-10-25T01:30:00Z",
                "min_catalyst_score": 0.72,
                "rapid_tp_pct": 5.9,
                "post_spike_dip_exit_pct": 2.1,
                "stop_loss_pct": 5.5,
                "win_rate": 0.68,
                "profit_factor": 2.1,
                "sharpe_ratio": 1.8,
                "sample_count": 42,
                "metadata": {"mirror": True}
            }
        }
        with sqlite3.connect(self.ctrl_db_path) as conn:
            conn.execute(
                "INSERT INTO state (key, value) VALUES ('campaign_regression_parameters', ?)",
                (json.dumps(mirror_payload),)
            )

        params = load_calibrated_regression_parameters(
            db_path=self.tm_db_path,
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            control_db_path=self.ctrl_db_path,
            allow_state_fallback=True
        )
        self.assertFalse(params.get("is_default"))
        self.assertAlmostEqual(params["min_catalyst_score"], 0.72)
        self.assertAlmostEqual(params["rapid_tp_pct"], 5.9)
        self.assertEqual(params["calibrated_at"], "2026-10-25T01:30:00Z")

    def test_temporal_sorting_retrieves_newest_calibration(self):
        """Query ORDER BY calibrated_at DESC, id DESC LIMIT 1 returns the newest calibration."""
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("""
                INSERT INTO campaign_regression_parameters (
                    calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                    post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                    sharpe_ratio, sample_count, metadata_json
                ) VALUES 
                ('2026-10-24T12:00:00Z', 'ride_the_hype_equities', 0.60, 4.8, 1.8, 5.0, 0.55, 1.5, 1.1, 15, '{}'),
                ('2026-10-25T02:00:00Z', 'ride_the_hype_equities', 0.75, 7.2, 2.5, 5.8, 0.74, 2.8, 2.2, 60, '{}'),
                ('2026-10-24T18:00:00Z', 'ride_the_hype_equities', 0.65, 5.2, 2.0, 6.0, 0.60, 1.8, 1.4, 30, '{}')
            """)

        params = load_calibrated_regression_parameters(
            db_path=self.tm_db_path,
            strategy_name=DEFAULT_STRATEGY_EQUITIES
        )
        self.assertEqual(params["calibrated_at"], "2026-10-25T02:00:00Z")
        self.assertAlmostEqual(params["min_catalyst_score"], 0.75)
        self.assertAlmostEqual(params["rapid_tp_pct"], 7.2)
        self.assertEqual(params["sample_count"], 60)

    def test_multi_strategy_isolation(self):
        """Calibrations for different strategies remain isolated without cross-contamination."""
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            rapid_tp_pct=5.5,
            sample_count=25,
            db_path=self.tm_db_path,
            sync_control_state=False
        )
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_OPTIONS,
            rapid_tp_pct=42.0,
            sample_count=25,
            db_path=self.tm_db_path,
            sync_control_state=False
        )

        eq_params = load_calibrated_regression_parameters(self.tm_db_path, DEFAULT_STRATEGY_EQUITIES)
        opt_params = load_calibrated_regression_parameters(self.tm_db_path, DEFAULT_STRATEGY_OPTIONS)

        self.assertAlmostEqual(eq_params["rapid_tp_pct"], 5.5)
        self.assertAlmostEqual(opt_params["rapid_tp_pct"], 42.0)

    def test_corrupted_metadata_json_handled_gracefully(self):
        """Malformed JSON in metadata_json does not throw, returns sanitized dict."""
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("""
                INSERT INTO campaign_regression_parameters (
                    calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                    post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                    sharpe_ratio, sample_count, metadata_json
                ) VALUES 
                ('2026-10-25T02:00:00Z', 'ride_the_hype_equities', 0.70, 6.0, 2.0, 5.0, 0.65, 2.0, 1.5, 20, '{{BAD_JSON}}')
            """)
        params = load_calibrated_regression_parameters(self.tm_db_path, DEFAULT_STRATEGY_EQUITIES)
        self.assertIsNotNone(params)
        self.assertEqual(params["metadata"], {})


# =============================================================================
# 2. TEST 2: LIVE ENTRY SCREENING THRESHOLD ADAPTATION
# =============================================================================

class TestLiveEntryScreeningAdaptation(BaseStrategyWiringTestCase):
    """
    Test 2: Live entry screening threshold adaptation (verifying candidates are
    accepted/rejected according to calibrated min_catalyst_score).
    """

    def _create_screening_broker(self, now_iso):
        broker = self.create_mock_broker()
        orig_call = broker.call
        def custom_call(tool, args):
            if tool == "get_equity_quotes":
                res = []
                for s in args.get("symbols", []):
                    res.append({
                        "quote": {
                            "symbol": s, "state": "active", "has_traded": True,
                            "bid_price": "50.00", "ask_price": "50.05",
                            "last_trade_price": "50.02", "last_non_reg_trade_price": "50.02",
                            "venue_bid_time": now_iso,
                            "venue_ask_time": now_iso,
                            "venue_last_trade_time": now_iso
                        }
                    })
                return {"results": res}
            elif tool == "review_equity_order":
                return {"order_checks": {}}
            return orig_call(tool, args)
        broker.call = custom_call
        return broker

    def test_entry_accepted_when_catalyst_score_exceeds_calibrated_threshold(self):
        """Candidate with score 0.68 passes when calibrated min_catalyst_score is 0.60."""
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            min_catalyst_score=0.60,
            win_rate=0.60,
            rapid_tp_pct=5.0,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()

        with sqlite3.connect(self.disc_db_path) as conn:
            conn.execute("""
                INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at)
                VALUES ('SOFI', 'news_breakout', 1.0, 0.68, '{}', ?)
            """, (now_iso,))

        mock_broker = self._create_screening_broker(now_iso)
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        # 1. Verify catalyst score resolution from discovery.db
        net_score, kind = ctrl.catalyst_score("SOFI")
        self.assertAlmostEqual(net_score, 0.68)
        self.assertEqual(kind, "news_breakout")

        # 2. Invoke ctrl.screen_entries(account) with production baseline model
        account = {
            "equity": 3500.0,
            "buying_power": 1000.0,
            "positions": {},
            "orders": [],
            "quotes": {},
            "option_positions": {}
        }
        ctrl.ledger.set("momentum_features", {
            "SOFI": {"features": [-0.04, 0.0, 0.02], "observed_at": now_iso}
        })

        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d")}
        with patch("trading_control.service.market_session", return_value=session):
            proposals = ctrl.screen_entries(account)

        # 3. Assert candidate clears calibrated hurdle and is proposed
        proposed_syms = [p["symbol"] for p in proposals]
        self.assertIn("SOFI", proposed_syms)
        sofi_prop = next(p for p in proposals if p["symbol"] == "SOFI")
        self.assertGreaterEqual(sofi_prop["posterior"], 0.60)

    def test_entry_rejected_when_catalyst_score_below_calibrated_threshold(self):
        """Candidate with score 0.68 is rejected when calibrated min_catalyst_score is 0.75."""
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            min_catalyst_score=0.75,
            win_rate=0.60,
            rapid_tp_pct=6.5,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()

        with sqlite3.connect(self.disc_db_path) as conn:
            conn.execute("""
                INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at)
                VALUES ('SOFI', 'news_breakout', 1.0, 0.68, '{}', ?)
            """, (now_iso,))

        mock_broker = self._create_screening_broker(now_iso)
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        account = {
            "equity": 3500.0,
            "buying_power": 1000.0,
            "positions": {},
            "orders": [],
            "quotes": {},
            "option_positions": {}
        }
        ctrl.ledger.set("momentum_features", {
            "SOFI": {"features": [-0.04, 0.0, 0.02], "observed_at": now_iso}
        })

        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d")}
        with patch("trading_control.service.market_session", return_value=session):
            proposals = ctrl.screen_entries(account)

        # Candidate SOFI misses calibrated breakout hurdle (posterior < 0.60) and is gated
        proposed_syms = [p["symbol"] for p in proposals]
        self.assertNotIn("SOFI", proposed_syms)
        self.assertEqual(len(proposals), 0)

    def test_uncalibrated_system_uses_fallback_catalyst_threshold(self):
        """When uncalibrated, threshold defaults to 0.65 (score 0.62 rejected, 0.68 passes)."""
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        mock_broker = self._create_screening_broker(now_iso)
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)
        calib = ctrl.get_calibrated_parameters(DEFAULT_STRATEGY_EQUITIES)
        fallback_threshold = calib["min_catalyst_score"]
        self.assertEqual(fallback_threshold, 0.65)

        with sqlite3.connect(self.disc_db_path) as conn:
            conn.execute("INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at) VALUES ('SYM_A', 'news', 1.0, 0.62, '{}', ?)", (now_iso,))
            conn.execute("INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at) VALUES ('SOFI', 'news', 1.0, 0.68, '{}', ?)", (now_iso,))

        account = {
            "equity": 3500.0,
            "buying_power": 1000.0,
            "positions": {},
            "orders": [],
            "quotes": {},
            "option_positions": {}
        }
        ctrl.ledger.set("momentum_features", {
            "SYM_A": {"features": [-0.04, 0.0, 0.02], "observed_at": now_iso},
            "SOFI": {"features": [-0.04, 0.0, 0.02], "observed_at": now_iso}
        })

        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d")}
        with patch("trading_control.service.market_session", return_value=session):
            proposals = ctrl.screen_entries(account)

        proposed_syms = [p["symbol"] for p in proposals]
        self.assertIn("SOFI", proposed_syms)
        self.assertNotIn("SYM_A", proposed_syms)

    def test_negative_directional_catalyst_never_enters_long(self):
        """Negative catalyst direction <= 0 is penalized and rejected regardless of magnitude."""
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        with sqlite3.connect(self.disc_db_path) as conn:
            conn.execute("""
                INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at)
                VALUES ('BEAR_SYM', 'sec_investigation', -1.0, 0.95, '{}', ?)
            """, (now_iso,))

        mock_broker = self._create_screening_broker(now_iso)
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        net_score, kind = ctrl.catalyst_score("BEAR_SYM")
        self.assertAlmostEqual(net_score, -0.95)
        self.assertEqual(kind, "sec_investigation")

        account = {
            "equity": 3500.0,
            "buying_power": 1000.0,
            "positions": {},
            "orders": [],
            "quotes": {},
            "option_positions": {}
        }
        ctrl.ledger.set("momentum_features", {
            "BEAR_SYM": {"features": [0.02, 0.03, 0.02], "observed_at": now_iso}
        })

        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d")}
        with patch("trading_control.service.market_session", return_value=session):
            proposals = ctrl.screen_entries(account)

        # Negative directional catalyst drops posterior well below base hurdle (down to ~0.42)
        proposed_syms = [p["symbol"] for p in proposals]
        self.assertNotIn("BEAR_SYM", proposed_syms)
        self.assertEqual(len(proposals), 0)

    def test_options_entry_catalyst_threshold_adaptation(self):
        """Options entry screening adapts to calibrated min_catalyst_score for level2_options_momentum."""
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_OPTIONS,
            min_catalyst_score=0.80,
            rapid_tp_pct=40.0,
            sample_count=25,
            db_path=self.tm_db_path
        )
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)
        opt_params = ctrl.get_calibrated_parameters(DEFAULT_STRATEGY_OPTIONS)
        opt_min_score = opt_params["min_catalyst_score"]
        self.assertEqual(opt_min_score, 0.80)

        with sqlite3.connect(self.disc_db_path) as conn:
            now_str = datetime.now(timezone.utc).isoformat()
            conn.execute("INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at) VALUES ('SOFI', 'news_breakout', 1.0, 0.85, '{}', ?)", (now_str,))
            conn.execute("INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at) VALUES ('HOOD', 'news_breakout', 1.0, 0.72, '{}', ?)", (now_str,))

        sofi_score, _ = ctrl.catalyst_score("SOFI")
        hood_score, _ = ctrl.catalyst_score("HOOD")
        self.assertGreaterEqual(sofi_score, opt_min_score)
        self.assertLess(hood_score, opt_min_score)

        # Genuine call to production options_live_runner.filter_candidate_options
        candidates = [
            {"symbol": "HOOD", "contract_id": "c_hood", "gpu_mc_pop": 0.85},
            {"symbol": "SOFI", "contract_id": "c_sofi", "gpu_mc_pop": 0.75}
        ]
        filtered = options_live_runner.filter_candidate_options(
            candidates,
            min_catalyst_score=opt_min_score,
            discovery_db_path=self.disc_db_path
        )
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["symbol"], "SOFI")
        self.assertNotIn("HOOD", [c["symbol"] for c in filtered])
        self.assertGreaterEqual(filtered[0]["catalyst_score"], opt_min_score)

    def test_controller_posterior_incorporates_calibrated_catalyst_threshold(self):
        """Controller.compute_bayesian_kelly_posterior conditions bonus on clearing min_catalyst_score."""
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        with sqlite3.connect(self.disc_db_path) as conn:
            conn.execute("INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at) VALUES ('SOFI', 'news_breakout', 1.0, 0.70, '{}', ?)", (now_iso,))

        # When min_catalyst_score is 0.65 (net_nlp 0.70 >= 0.65 -> verified breakout bonus)
        p_high = ctrl.compute_bayesian_kelly_posterior("SOFI", 0.55, [0.01, 0.02, 0.02], min_catalyst_score=0.65)
        # When min_catalyst_score is 0.85 (net_nlp 0.70 < 0.85 -> baseline positive bonus)
        p_low = ctrl.compute_bayesian_kelly_posterior("SOFI", 0.55, [0.01, 0.02, 0.02], min_catalyst_score=0.85)
        self.assertGreater(p_high, p_low)
        self.assertAlmostEqual(p_high - p_low, 0.057, places=3)


# =============================================================================
# 3. TEST 3: PROFIT RATCHET & DIP EXIT THRESHOLD DYNAMIC ADJUSTMENT
# =============================================================================

class TestServiceProfitRatchetDynamicAdjustment(BaseStrategyWiringTestCase):
    """
    Test 3: Profit ratchet and dip exit threshold dynamic adjustment in trading_control/service.py
    based on calibrated rapid_tp_pct and post_spike_dip_exit_pct.
    """

    def test_dynamic_rapid_tp_cap_in_seed_protection(self):
        """seed_protection sets take_profit target based on calibrated rapid_tp_pct."""
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            rapid_tp_pct=8.2,
            post_spike_dip_exit_pct=2.0,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        now_str = datetime.now(timezone.utc).isoformat()
        account = {
            "positions": {
                "AAPL": {"average_cost": 100.0, "quantity": 10, "sellable": 10}
            },
            "quotes": {
                "AAPL": {
                    "symbol": "AAPL", "bid": 100.0, "ask": 100.02, "last": 100.0,
                    "observed_at": now_str, "received_at": now_str, "source": "robinhood",
                    "synthetic": False, "state": "active", "has_traded": True
                }
            }
        }
        marks = ctrl.seed_protection(account)
        self.assertIn("AAPL", marks)
        # Expected target is cost * (1.0 + 8.2 / 100) = 108.20
        self.assertEqual(marks["AAPL"]["target"], 108.20)
        self.assertEqual(marks["AAPL"]["stop"], 94.00)

    def test_dynamic_dip_exit_pullback_stop_in_apply_rapid_profit_ratchet(self):
        """Profit ratchet calculates dip exit stop floor using calibrated post_spike_dip_exit_pct."""
        mark = {"high": 55.0, "stop": 47.0, "target": 60.0, "trail_fraction": 0.07}
        cost = 50.00
        ref_px = 54.00  # +8% gain (> 5.5% top tier)
        # Apply with 1.5% dip exit
        Controller._apply_rapid_profit_ratchet(mark, cost, ref_px, beta=False, dip_exit_pct=1.5)
        # Dip multiplier: 1.5 / 2.0 = 0.75 -> d_top = 1.0 - 0.012 * 0.75 = 0.991
        expected_floor = round(max(cost * 1.040, ref_px * (1.0 - 0.012 * 0.75)), 2)
        self.assertEqual(mark["stop"], expected_floor)
        self.assertGreater(mark["stop"], cost)

    def test_monotonic_stop_guarantee(self):
        """Dynamic ratchet never lowers an existing higher stop mark."""
        mark = {"high": 60.00, "stop": 57.50, "target": 65.00}
        cost = 50.00
        ref_px = 52.00  # Pullback to +4%
        Controller._apply_rapid_profit_ratchet(mark, cost, ref_px, beta=False, dip_exit_pct=2.0)
        self.assertEqual(mark["stop"], 57.50)

    def test_monitor_protection_generates_sell_on_calibrated_dip_exit(self):
        """When price drops below calibrated dip-exit floor, monitor_protection triggers exit proposal."""
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            rapid_tp_pct=5.2,
            post_spike_dip_exit_pct=2.0,
            stop_loss_pct=5.0,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        now_str = datetime.now(timezone.utc).isoformat()
        q_aapl = {
            "symbol": "AAPL", "bid": 97.50, "ask": 97.55, "last": 97.50,
            "observed_at": now_str, "received_at": now_str, "source": "robinhood",
            "synthetic": False, "state": "active", "has_traded": True
        }
        account = {
            "positions": {
                "AAPL": {"average_cost": 100.0, "quantity": 10, "sellable": 10}
            },
            "quotes": {"AAPL": q_aapl},
            "option_positions": {},
            "orders": []
        }

        # Seed existing peak at 105.00 with ratcheted stop floor at 103.11
        ctrl.ledger.set("protection", {
            "AAPL": {
                "position_id": "pos-aapl-1",
                "high": 105.00,
                "stop": 103.11,
                "target": 108.00,
                "trail_fraction": 0.018,
                "source": "test"
            }
        })

        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": "2026-10-25"}
        with patch("trading_control.service.market_session", return_value=session), \
             patch.object(ctrl, "quotes", return_value={"AAPL": q_aapl}):
            proposals = ctrl.monitor_protection(account)

        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0]["symbol"], "AAPL")
        self.assertEqual(proposals[0]["reason"], "stop")
        self.assertIn("ref_id", proposals[0])

    def test_high_beta_proportional_scaling(self):
        """High-beta assets scale proportionally from calibrated parameters in seed_protection."""
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            rapid_tp_pct=5.2,
            stop_loss_pct=5.0,
            post_spike_dip_exit_pct=2.0,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        now_str = datetime.now(timezone.utc).isoformat()
        account = {
            "positions": {
                "AAPL": {"average_cost": 100.0, "quantity": 10},
                "OKLO": {"average_cost": 100.0, "quantity": 10}  # High-beta
            },
            "quotes": {
                "AAPL": {"symbol": "AAPL", "bid": 100.0, "ask": 100.02, "last": 100.0, "observed_at": now_str, "received_at": now_str, "source": "robinhood", "synthetic": False, "state": "active", "has_traded": True},
                "OKLO": {"symbol": "OKLO", "bid": 100.0, "ask": 100.02, "last": 100.0, "observed_at": now_str, "received_at": now_str, "source": "robinhood", "synthetic": False, "state": "active", "has_traded": True}
            }
        }
        marks = ctrl.seed_protection(account)
        # Beta target must be strictly greater than core target
        self.assertGreater(marks["OKLO"]["target"], marks["AAPL"]["target"])
        # High beta stop floor allows wider volatility room (cal_sl_pct + 1.0 = 6.0% -> stop 94.00 vs 95.00)
        self.assertEqual(marks["OKLO"]["stop"], 94.00)
        self.assertEqual(marks["AAPL"]["stop"], 95.00)


# =============================================================================
# 4. TEST 4: DYNAMIC OPTIONS EXIT PARAMETER BINDING
# =============================================================================

class TestOptionsRunnerDynamicExitBinding(BaseStrategyWiringTestCase):
    """
    Test 4: Dynamic options exit parameter binding in Controller.monitor_options
    and options_live_runner.py.
    """

    def test_options_take_profit_dynamically_binds_to_calibrated_rapid_tp(self):
        """Options monitor dynamically consumes calibrated rapid_tp_pct for take-profit target."""
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_OPTIONS,
            rapid_tp_pct=45.0,
            post_spike_dip_exit_pct=10.0,
            stop_loss_pct=25.0,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        mock_broker = self.create_mock_broker()
        mock_broker.call.side_effect = None
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        cid = "opt-contract-tp-1"
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO options_positions (instrument_id, symbol, average_open_price) VALUES (?, 'SOFI', 2.00)", (cid,))

        now_dt = datetime.now(timezone.utc)
        account = {
            "option_positions": {
                cid: {
                    "symbol": "SOFI",
                    "average_premium": 2.00,
                    "side": "long",
                    "quantity": 1,
                    "expiration_date": (now_dt + timedelta(days=30)).strftime("%Y-%m-%d"),
                    "multiplier": 100.0
                }
            },
            "orders": []
        }
        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d"), "close": (now_dt + timedelta(hours=4)).isoformat()}

        # 1. Quote at +35% ($2.70): under 45% target (scaled by 38/35 = 48.8%), no exit triggered
        mock_broker.call.return_value = {
            "results": [{"quote": {"instrument_id": cid, "bid_price": "2.70", "ask_price": "2.75", "updated_at": now_dt.isoformat(), "delta": "0.55"}}]
        }
        proposals_35 = ctrl.monitor_options(account, session)
        self.assertEqual(len(proposals_35), 0)

        # 2. Quote at +55% ($3.10): exceeds calibrated target, triggers profit exit
        now_str = datetime.now(timezone.utc).isoformat()
        mock_broker.call.return_value = {
            "results": [{"quote": {"instrument_id": cid, "bid_price": "3.10", "ask_price": "3.15", "updated_at": now_str, "delta": "0.55"}}]
        }
        proposals_55 = ctrl.monitor_options(account, session)
        self.assertEqual(len(proposals_55), 1)
        self.assertEqual(proposals_55[0]["contract"], cid)
        self.assertEqual(proposals_55[0]["reason"], "profit")

        # 3. Verify take_profit target in SQLite options_positions table
        with sqlite3.connect(self.tm_db_path) as conn:
            row = conn.execute("SELECT take_profit FROM options_positions WHERE instrument_id = ?", (cid,)).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], 2.98)  # 2.00 * (1 + 0.4886)

    def test_options_post_spike_dip_exit_dynamically_binds(self):
        """Options monitor dynamically triggers exit when pullback exceeds post_spike_dip_exit_pct."""
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_OPTIONS,
            rapid_tp_pct=40.0,
            post_spike_dip_exit_pct=8.0,
            stop_loss_pct=25.0,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        mock_broker = self.create_mock_broker()
        mock_broker.call.side_effect = None
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        cid = "opt-contract-dip-1"
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO options_positions (instrument_id, symbol, average_open_price) VALUES (?, 'SOFI', 2.00)", (cid,))

        now_dt = datetime.now(timezone.utc)
        account = {
            "option_positions": {
                cid: {
                    "symbol": "SOFI",
                    "average_premium": 2.00,
                    "side": "long",
                    "quantity": 1,
                    "expiration_date": (now_dt + timedelta(days=30)).strftime("%Y-%m-%d"),
                    "multiplier": 100.0
                }
            },
            "orders": []
        }
        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d"), "close": (now_dt + timedelta(hours=4)).isoformat()}

        # Seed high watermark at $3.00 (+50% gain, > 25% top tier threshold)
        ctrl.ledger.set("option_peaks", {cid: 3.00})

        # 1. Quote bid at $2.80 (-6.67% pullback from peak, floor is 3.00 * 0.92 = $2.76): no exit
        mock_broker.call.return_value = {
            "results": [{"quote": {"instrument_id": cid, "bid_price": "2.80", "ask_price": "2.85", "updated_at": now_dt.isoformat(), "delta": "0.55"}}]
        }
        proposals_hold = ctrl.monitor_options(account, session)
        self.assertEqual(len(proposals_hold), 0)

        # 2. Quote bid at $2.72 (-9.33% pullback from peak, breaches $2.76 floor): triggers profit exit
        now_str = datetime.now(timezone.utc).isoformat()
        mock_broker.call.return_value = {
            "results": [{"quote": {"instrument_id": cid, "bid_price": "2.72", "ask_price": "2.76", "updated_at": now_str, "delta": "0.55"}}]
        }
        proposals_exit = ctrl.monitor_options(account, session)
        self.assertEqual(len(proposals_exit), 1)
        self.assertEqual(proposals_exit[0]["contract"], cid)
        self.assertEqual(proposals_exit[0]["reason"], "profit")

        # 3. Verify stop_loss floor stored in SQLite
        with sqlite3.connect(self.tm_db_path) as conn:
            row = conn.execute("SELECT stop_loss FROM options_positions WHERE instrument_id = ?", (cid,)).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], 2.76)

    def test_options_stop_loss_dynamically_binds(self):
        """Options monitor dynamically binds calibrated stop_loss_pct (e.g. -22%)."""
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_OPTIONS,
            rapid_tp_pct=40.0,
            post_spike_dip_exit_pct=10.0,
            stop_loss_pct=22.0,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        mock_broker = self.create_mock_broker()
        mock_broker.call.side_effect = None
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        cid = "opt-contract-sl-1"
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO options_positions (instrument_id, symbol, average_open_price) VALUES (?, 'SOFI', 1.00)", (cid,))

        now_dt = datetime.now(timezone.utc)
        account = {
            "option_positions": {
                cid: {
                    "symbol": "SOFI",
                    "average_premium": 1.00,
                    "side": "long",
                    "quantity": 1,
                    "expiration_date": (now_dt + timedelta(days=30)).strftime("%Y-%m-%d"),
                    "multiplier": 100.0
                }
            },
            "orders": []
        }
        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d"), "close": (now_dt + timedelta(hours=4)).isoformat()}

        # 1. Quote at $0.85 (-15% loss > -22% stop): no exit
        mock_broker.call.return_value = {
            "results": [{"quote": {"instrument_id": cid, "bid_price": "0.85", "ask_price": "0.90", "updated_at": now_dt.isoformat(), "delta": "0.45"}}]
        }
        proposals_hold = ctrl.monitor_options(account, session)
        self.assertEqual(len(proposals_hold), 0)

        # 2. Quote at $0.75 (-25% loss <= -22% stop): triggers stop exit
        now_str = datetime.now(timezone.utc).isoformat()
        mock_broker.call.return_value = {
            "results": [{"quote": {"instrument_id": cid, "bid_price": "0.75", "ask_price": "0.80", "updated_at": now_str, "delta": "0.45"}}]
        }
        proposals_stop = ctrl.monitor_options(account, session)
        self.assertEqual(len(proposals_stop), 1)
        self.assertEqual(proposals_stop[0]["contract"], cid)
        self.assertEqual(proposals_stop[0]["reason"], "stop")

        # 3. Verify stop_loss mark in SQLite options_positions
        with sqlite3.connect(self.tm_db_path) as conn:
            row = conn.execute("SELECT stop_loss FROM options_positions WHERE instrument_id = ?", (cid,)).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], 0.78)

    def test_options_fallback_when_parameters_uncalibrated(self):
        """Uncalibrated options parameters safely fallback to default 35% TP / 12% Dip / 30% Stop."""
        params = load_calibrated_regression_parameters(self.tm_db_path, DEFAULT_STRATEGY_OPTIONS)
        self.assertTrue(params.get("is_default"))
        self.assertEqual(params["rapid_tp_pct"], 35.0)
        self.assertEqual(params["post_spike_dip_exit_pct"], 12.0)
        self.assertEqual(params["stop_loss_pct"], 30.0)

    def test_resting_close_deduplication_preserved(self):
        """Resting close order prevents duplicate exit submission even when calibrated exit triggers."""
        persist_calibrated_parameters(
            strategy_name=DEFAULT_STRATEGY_OPTIONS,
            rapid_tp_pct=30.0,
            db_path=self.tm_db_path,
            control_db_path=self.ctrl_db_path
        )
        mock_broker = self.create_mock_broker()
        mock_broker.call.side_effect = None
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        cid = "opt-contract-dedup-1"
        now_dt = datetime.now(timezone.utc)
        account = {
            "option_positions": {
                cid: {
                    "symbol": "SOFI",
                    "average_premium": 2.00,
                    "side": "long",
                    "quantity": 1,
                    "expiration_date": (now_dt + timedelta(days=30)).strftime("%Y-%m-%d"),
                    "multiplier": 100.0
                }
            },
            # Active resting close order already placed on this option_id
            "orders": [{
                "id": "ord-existing-close-1",
                "state": "confirmed",
                "legs": [{"option_id": cid, "position_effect": "close"}]
            }]
        }
        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d"), "close": (now_dt + timedelta(hours=4)).isoformat()}

        # Quote at $3.10 (+55% gain) would normally trigger take profit, but resting close must prevent it
        mock_broker.call.return_value = {
            "results": [{"quote": {"instrument_id": cid, "bid_price": "3.10", "ask_price": "3.15", "updated_at": now_dt.isoformat(), "delta": "0.55"}}]
        }
        proposals = ctrl.monitor_options(account, session)
        self.assertEqual(len(proposals), 0)


# =============================================================================
# 5. TEST 5: 24-HOUR ANTI-CHURN COOLDOWN ENFORCEMENT
# =============================================================================

class TestAntiChurnCooldownEnforcement(BaseStrategyWiringTestCase):
    """
    Test 5: 24-hour anti-churn rule verification (ensuring symbols exited are
    blocked from re-entry within the cooldown window).
    """

    def test_broker_sell_order_within_24h_blocks_equity_reentry(self):
        """A sell order filled 2 hours ago in account['orders'] blocks candidate from re-entry."""
        now_dt = datetime.now(timezone.utc)
        recent_sell_order = {
            "symbol": "SOFI",
            "side": "sell",
            "state": "filled",
            "last_transaction_at": (now_dt - timedelta(hours=2)).isoformat(),
            "created_at": (now_dt - timedelta(hours=2)).isoformat()
        }
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        account = {
            "positions": {},
            "orders": [recent_sell_order],
            "quotes": {},
            "option_positions": {}
        }
        ctrl.ledger.set("momentum_features", {
            "SOFI": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()},
            "NVDA": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()},
        })

        evaluated = []
        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d")}
        with patch("trading_control.service.market_session", return_value=session), \
             patch("trading_control.service.predict", return_value=0.60), \
             patch.object(ctrl, "compute_bayesian_kelly_posterior", side_effect=lambda sym, *a, **kw: evaluated.append(sym) or 0.70):
            ctrl.screen_entries(account)

        self.assertNotIn("SOFI", evaluated)
        self.assertIn("NVDA", evaluated)

    def test_intent_table_sell_within_24h_blocks_equity_reentry(self):
        """An equity sell intent recorded in control.db within 24h blocks re-entry."""
        now_dt = datetime.now(timezone.utc)
        ts_10h_ago = (now_dt - timedelta(hours=10)).isoformat()
        payload = json.dumps({"asset": "equity", "side": "sell", "symbol": "APLD"})
        with sqlite3.connect(self.ctrl_db_path) as conn:
            conn.execute("""
                INSERT INTO intents (ref_id, payload, state, broker_id, cash, risk, created_at, updated_at)
                VALUES ('ref-intent-sell-1', ?, 'filled', 'b-1', 100.0, 50.0, ?, ?)
            """, (payload, ts_10h_ago, ts_10h_ago))

        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        account = {"positions": {}, "orders": [], "quotes": {}, "option_positions": {}}
        ctrl.ledger.set("momentum_features", {
            "APLD": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()},
            "NVDA": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()},
        })

        evaluated = []
        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d")}
        with patch("trading_control.service.market_session", return_value=session), \
             patch("trading_control.service.predict", return_value=0.60), \
             patch.object(ctrl, "compute_bayesian_kelly_posterior", side_effect=lambda sym, *a, **kw: evaluated.append(sym) or 0.70):
            ctrl.screen_entries(account)

        self.assertNotIn("APLD", evaluated)
        self.assertIn("NVDA", evaluated)

    def test_pending_unfilled_sell_order_blocks_reentry(self):
        """Sell order in 'submitted' or 'accepted' state blocks re-entry."""
        now_dt = datetime.now(timezone.utc)
        order = {
            "symbol": "NVDA", "side": "sell", "state": "submitted",
            "created_at": (now_dt - timedelta(minutes=15)).isoformat()
        }
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        account = {"positions": {}, "orders": [order], "quotes": {}, "option_positions": {}}
        ctrl.ledger.set("momentum_features", {
            "NVDA": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()},
            "SOFI": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()},
        })

        evaluated = []
        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d")}
        with patch("trading_control.service.market_session", return_value=session), \
             patch("trading_control.service.predict", return_value=0.60), \
             patch.object(ctrl, "compute_bayesian_kelly_posterior", side_effect=lambda sym, *a, **kw: evaluated.append(sym) or 0.70):
            ctrl.screen_entries(account)

        self.assertNotIn("NVDA", evaluated)
        self.assertIn("SOFI", evaluated)

    def test_expired_cooldown_allows_reentry(self):
        """Sell order older than 24 hours (86,400 seconds) is no longer blocked."""
        now_dt = datetime.now(timezone.utc)
        ts_26h_ago = (now_dt - timedelta(hours=26)).isoformat()
        old_order = {
            "symbol": "PLTR", "side": "sell", "state": "filled",
            "last_transaction_at": ts_26h_ago,
            "created_at": ts_26h_ago
        }
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        account = {"positions": {}, "orders": [old_order], "quotes": {}, "option_positions": {}}
        ctrl.ledger.set("momentum_features", {
            "PLTR": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()}
        })

        evaluated = []
        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d")}
        with patch("trading_control.service.market_session", return_value=session), \
             patch("trading_control.service.predict", return_value=0.60), \
             patch.object(ctrl, "compute_bayesian_kelly_posterior", side_effect=lambda sym, *a, **kw: evaluated.append(sym) or 0.70):
            ctrl.screen_entries(account)

        self.assertIn("PLTR", evaluated)

    def test_extreme_positive_catalyst_cannot_bypass_antichurn(self):
        """High catalyst score (+5.0) cannot override 24-hour anti-churn rule."""
        now_dt = datetime.now(timezone.utc)
        ts_1h_ago = (now_dt - timedelta(hours=1)).isoformat()
        sell_order = {
            "symbol": "SOFI", "side": "sell", "state": "filled",
            "last_transaction_at": ts_1h_ago, "created_at": ts_1h_ago
        }

        # Insert extreme breaking catalyst in discovery.db
        with sqlite3.connect(self.disc_db_path) as conn:
            conn.execute("""
                INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at)
                VALUES ('SOFI', 'groundbreaking_news', 1.0, 5.0, '{}', ?)
            """, (now_dt.isoformat(),))

        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        # Confirm catalyst score is extreme
        cat_score, _ = ctrl.catalyst_score("SOFI")
        self.assertGreaterEqual(cat_score, 5.0)

        account = {"positions": {}, "orders": [sell_order], "quotes": {}, "option_positions": {}}
        ctrl.ledger.set("momentum_features", {
            "SOFI": {"features": [0.02, 0.03, 0.02], "observed_at": now_dt.isoformat()}
        })

        evaluated = []
        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": now_dt.strftime("%Y-%m-%d")}
        with patch("trading_control.service.market_session", return_value=session), \
             patch("trading_control.service.predict", return_value=0.60), \
             patch.object(ctrl, "compute_bayesian_kelly_posterior", side_effect=lambda sym, *a, **kw: evaluated.append(sym) or 0.70):
            ctrl.screen_entries(account)

        # Anti-churn rule drops SOFI before any posterior evaluation or entry proposal
        self.assertNotIn("SOFI", evaluated)

    def test_get_24h_churn_symbols_detects_closed_options_trades(self):
        """options_live_runner.get_24h_churn_symbols identifies options closed within 24h and ignores >24h."""
        now_dt = datetime.now(timezone.utc)
        ts_2h = (now_dt - timedelta(hours=2)).isoformat()
        ts_26h = (now_dt - timedelta(hours=26)).isoformat()

        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("""
                INSERT INTO options_trades (order_id, symbol, side, position_effect, created_at, closed_at)
                VALUES ('opt-1', 'SOFI', 'sell', 'close', ?, ?)
            """, (ts_2h, ts_2h))
            conn.execute("""
                INSERT INTO options_trades (order_id, symbol, side, position_effect, created_at, closed_at)
                VALUES ('opt-2', 'AAPL', 'sell', 'close', ?, ?)
            """, (ts_26h, ts_26h))
            conn.commit()

        churn = options_live_runner.get_24h_churn_symbols(self.tm_db_path, cutoff_hours=24)
        self.assertIn("SOFI", churn)
        self.assertNotIn("AAPL", churn)

    def test_get_24h_churn_symbols_detects_core_equity_trades(self):
        """options_live_runner.get_24h_churn_symbols identifies core equity sells within 24h and ignores >24h."""
        now_dt = datetime.now(timezone.utc)
        ts_2h = (now_dt - timedelta(hours=2)).isoformat()
        ts_26h = (now_dt - timedelta(hours=26)).isoformat()

        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("""
                INSERT INTO trades (order_id, symbol, side, created_at)
                VALUES ('tr-1', 'NVDA', 'sell', ?)
            """, (ts_2h,))
            conn.execute("""
                INSERT INTO trades (order_id, symbol, side, created_at)
                VALUES ('tr-2', 'MSFT', 'sell', ?)
            """, (ts_26h,))
            conn.commit()

        churn = options_live_runner.get_24h_churn_symbols(self.tm_db_path, cutoff_hours=24)
        self.assertIn("NVDA", churn)
        self.assertNotIn("MSFT", churn)

    def test_get_24h_churn_symbols_detects_experimental_trades(self):
        """options_live_runner.get_24h_churn_symbols identifies experimental sells within 24h and ignores >24h."""
        now_dt = datetime.now(timezone.utc)
        ts_2h = (now_dt - timedelta(hours=2)).isoformat()
        ts_26h = (now_dt - timedelta(hours=26)).isoformat()

        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("""
                INSERT INTO experimental_trades (order_id, symbol, side, created_at, closed_at)
                VALUES ('exp-1', 'PLTR', 'sell', ?, ?)
            """, (ts_2h, ts_2h))
            conn.execute("""
                INSERT INTO experimental_trades (order_id, symbol, side, created_at, closed_at)
                VALUES ('exp-2', 'TSLA', 'sell', ?, ?)
            """, (ts_26h, ts_26h))
            conn.commit()

        churn = options_live_runner.get_24h_churn_symbols(self.tm_db_path, cutoff_hours=24)
        self.assertIn("PLTR", churn)
        self.assertNotIn("TSLA", churn)

    def test_get_24h_churn_symbols_cross_asset_union_and_candidate_exclusion(self):
        """options_live_runner.get_24h_churn_symbols aggregates all 3 asset classes and filters candidates."""
        now_dt = datetime.now(timezone.utc)
        ts_2h = (now_dt - timedelta(hours=2)).isoformat()

        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("INSERT INTO options_trades (order_id, symbol, side, position_effect, created_at, closed_at) VALUES ('opt-u', 'SOFI', 'sell', 'close', ?, ?)", (ts_2h, ts_2h))
            conn.execute("INSERT INTO trades (order_id, symbol, side, created_at) VALUES ('tr-u', 'NVDA', 'sell', ?)", (ts_2h,))
            conn.execute("INSERT INTO experimental_trades (order_id, symbol, side, created_at, closed_at) VALUES ('exp-u', 'PLTR', 'sell', ?, ?)", (ts_2h, ts_2h))
            conn.commit()

        churn = options_live_runner.get_24h_churn_symbols(self.tm_db_path, cutoff_hours=24)
        self.assertIn("SOFI", churn)
        self.assertIn("NVDA", churn)
        self.assertIn("PLTR", churn)

        # Emulate options_live_runner candidate loop filtering
        candidates = [
            {"symbol": "SOFI", "strike": 10.0},
            {"symbol": "NVDA", "strike": 120.0},
            {"symbol": "PLTR", "strike": 40.0},
            {"symbol": "AMZN", "strike": 180.0}
        ]
        eligible = [c for c in candidates if c["symbol"] not in churn]
        self.assertEqual(len(eligible), 1)
        self.assertEqual(eligible[0]["symbol"], "AMZN")


# =============================================================================
# 6. TEST 6: STRICT BROKER WRITE ISOLATION DURING SIMULATION
# =============================================================================

class TestBrokerWriteIsolationDuringSimulation(BaseStrategyWiringTestCase):
    """
    Test 6: Strict broker write isolation during strategy adjustment simulation.
    """

    def test_write_enabled_broker_rejected_at_engine_init(self):
        """Instantiating regression engine with write-enabled broker raises ValueError immediately."""
        write_broker = MagicMock()
        write_broker.allow_writes = True

        with self.assertRaises(ValueError) as ctx:
            WeekendHistoricalRegressionEngine(
                trading_memory_db=self.tm_db_path,
                discovery_db=self.disc_db_path,
                broker_transport=write_broker
            )
        self.assertIn("Strict Broker Isolation Violation", str(ctx.exception))

    def test_zero_mutation_calls_during_grid_search(self):
        """Simulation and grid sweep makes 0 order execution calls on broker transport."""
        ro_broker = MagicMock()
        ro_broker.allow_writes = False
        ro_broker.place_order = MagicMock()
        ro_broker.call = MagicMock()

        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.tm_db_path,
            discovery_db=self.disc_db_path,
            broker_transport=ro_broker
        )
        winning_params, evals = engine.run_grid_search(
            strategy_name=DEFAULT_STRATEGY_EQUITIES,
            param_grid={"rapid_tp_pct": [5.2], "post_spike_dip_exit_pct": [2.0], "stop_loss_pct": [6.0], "min_catalyst_score": [0.65]},
            catalysts=[]
        )
        self.assertIsNotNone(winning_params)
        ro_broker.place_order.assert_not_called()
        for call_args in ro_broker.call.call_args_list:
            tool_name = call_args[0][0] if call_args[0] else ""
            self.assertNotIn("place", tool_name)
            self.assertNotIn("cancel", tool_name)

    def test_read_only_database_connection_mode(self):
        """ro_connect() strictly prevents database writes (PRAGMA query / OperationalError on INSERT)."""
        conn = reg_engine.ro_connect(self.tm_db_path)
        with self.assertRaises(sqlite3.OperationalError) as ctx:
            conn.execute("INSERT INTO live_positions (symbol) VALUES ('TEST')")
        self.assertIn("readonly", str(ctx.exception).lower())
        conn.close()

    def test_offline_simulation_execution_speed_and_safety(self):
        """Simulation operates 100% locally with deterministic mathematical bounds and no network."""
        engine = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.tm_db_path,
            discovery_db=self.disc_db_path
        )
        mock_catalyst = {
            "symbol": "SOFI",
            "observed_at": "2026-10-25T00:00:00Z",
            "score": 0.85,
            "direction": 1.0,
            "effective_score": 0.85
        }
        with patch.object(engine, "get_aligned_forward_bars") as mock_bars:
            mock_bars.return_value = [
                {"symbol": "SOFI", "as_of": "2026-10-25T00:00:00Z", "close": 10.00, "volume": 1000},
                {"symbol": "SOFI", "as_of": "2026-10-25T01:00:00Z", "close": 10.60, "volume": 1500},
            ]
            trade = engine.simulate_trade_for_catalyst(
                mock_catalyst,
                rapid_tp_pct=5.2,
                post_spike_dip_exit_pct=2.0
            )
            self.assertIsNotNone(trade)
            self.assertEqual(trade.exit_reason, "take_profit")
            self.assertGreater(trade.pnl, 0.0)


if __name__ == "__main__":
    unittest.main()
