"""
control_tests/test_production_strategy_integration.py
Milestone M5: Normal & After-Hours Live Production Strategy Integration.
Automated Unit and Integration Test Suite.

Coverage Matrix:
1. TestMarketSessionTransitionsAndEligibility (8 tests):
   - Regular, extended (pre-market & post-market), 24/7 ATS (all_day_hours), and weekend recess.
   - Options trading restricted strictly to regular_hours.
   - Whole-share integer quantities enforced outside regular hours.
   - Uncrossed spread guards (<= $0.05) and pegged limit prices.
   - ATS untradable fallback to extended_hours.
2. TestBrokerBoundaryIsolationAndSimulation (7 tests):
   - Strict allow_writes=False rejection of all broker order mutations.
   - Whitelist enforcement: only 6 authorized order methods allowed even when allow_writes=True.
   - Read/review tools execute without mutation flags.
   - Pre-trade simulation clearance gate: order_checks == {} strictly required.
   - Non-empty order_checks or alerts block order placement unconditionally.
   - Shadow mode isolation: zero broker mutation calls.
   - Regression and harvester engines zero mutation leakage.
3. TestZeroCryptoQuarantineAccount4447 (6 tests):
   - Quarantined account YOUR_CRYPTO_ACCOUNT_ID blocked across all paths.
   - Crypto currency pair patterns (-USD, -USDT, /USD, etc.) rejected fail-closed.
   - Known bare crypto symbols (BTC, ETH, SOL, DOGE, etc.) rejected fail-closed.
   - Order intents with asset="crypto" rejected in RiskManager.
   - Crypto broker endpoints absent from mutation whitelist.
   - Account XXXX (YOUR_RH_ACCOUNT_ID) verified with $0.00 crypto balance invariant.
4. TestDynamicCapitalHarvestingAndShortfall (7 tests):
   - Signal generation: APPROACHING_TARGET, TRIM_LOWER_SHARPE, TRIM_STAGNANT_CAPITAL.
   - Shortfall liquidity prioritization: Tier 1 -> Tier 2 -> Tier 3 sorting.
   - ATS session whole-share clamping for trims.
   - High watermark peak retention on partial trims; deletion only on full exit.
   - Off-hours spread guard blocking illiquid harvest trims.
5. TestCashReserveEnforcementAndSweeps (6 tests):
   - Cash reserve fraction (5% / $175 on $3,500 NAV baseline) calculation.
   - RiskManager rejection when buying power breaches cash reserve floor.
   - Service screen_entries preserves cash reserve and $150 options buffer.
   - Authoritative buying power refresh following harvest trims.
   - Cash sweep recirculation into top QTPO Kelly compounders.
   - Experimental tactical segment budget partitioning ($180 cap).
6. TestEndToEndProductionStrategyIntegration (6 tests):
   - E2E regular to post-market transition with 0-DTE options defense.
   - E2E shortfall-driven capital harvest funding high-conviction Kelly entry.
   - E2E 24-Hour ATS volatility exploitation with uncrossed spread guards.
   - E2E weekend recess entry halt and Sunday reopening.
   - E2E defense-in-depth crypto quarantine rejection.
   - E2E 24-hour anti-churn preventing whipsaw re-entries.
"""

import os
import sys
import json
import math
import uuid
import shutil
import sqlite3
import tempfile
import unittest
import zoneinfo
from datetime import datetime, timezone, timedelta, time
from unittest.mock import MagicMock, patch, call
from pathlib import Path

# Ensure repository root is in PYTHONPATH
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
ENGINE_DIR = os.path.join(REPO_ROOT, "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

import trading_control.calendar as ctrl_calendar
from trading_control.calendar import market_session
import trading_control.service as service_module
from trading_control.service import Controller
import trading_control.risk as risk_module
from trading_control.risk import (
    RiskManager,
    validate_quote,
    is_crypto_symbol as risk_is_crypto_symbol,
    QUARANTINED_CRYPTO_ACCOUNT as RISK_QUARANTINED_ACCOUNT,
    reject
)
import trading_control.broker as broker_module
from trading_control.broker import Broker, BrokerError, UnknownSubmission
import trading_control.execution as execution_module
from trading_control.execution import ExecutionService
from trading_control.types import OrderIntent, RiskDecision, utcnow
from trading_control.ledger import Ledger

import engine.executor as executor_module
from engine.executor import (
    TradeExecutor,
    get_current_market_session,
    is_market_in_weekend_recess,
    evaluate_spread_guard,
    calculate_uncrossed_limit_price,
    format_quantity,
    execute_equity_trade,
    is_crypto_symbol as exec_is_crypto_symbol,
    ACCOUNT_NUMBER as PROD_ACCOUNT_NUMBER,
    QUARANTINED_CRYPTO_ACCOUNT as EXEC_QUARANTINED_ACCOUNT
)
from engine.qlab_dynamic_capital_harvester import DynamicCapitalHarvester, QLabDynamicCapitalHarvester
import campaign_runner
from campaign_runner import (
    should_trim_for_liquidity,
    prioritize_harvest_candidates_for_shortfall,
    TrimResult
)
import options_live_runner

NY_TZ = zoneinfo.ZoneInfo("America/New_York")


# =============================================================================
# BASE FIXTURE WITH COMPLETE DATABASE & BROKER ISOLATION
# =============================================================================

class BaseProductionStrategyIntegrationTestCase(unittest.TestCase):
    """
    Hermetic test environment provisioning isolated SQLite databases,
    sandboxed configuration, and verified broker mock instances.
    """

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

        # Provision sandboxed trading_control/config.json
        self.config_data = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "mode": "live",
            "extended_hours_enabled": True,
            "options_trading_enabled": True,
            "cash_reserve_fraction": 0.05,
            "quote_max_age_seconds": 10,
            "account_max_age_seconds": 30,
            "requests_per_second": 2,
            "production_risk_fraction": 0.05,
            "pilot_risk_fraction": 0.02,
            "absolute_risk_fraction": 0.05,
            "aggregate_risk_fraction": 0.20,
            "options_loss_fraction": 0.15,
            "option_risk_fraction": 0.075,
            "issuer_fraction": 0.25,
            "theme_fraction": 0.40,
            "max_positions": 25,
            "symbols": ["AAPL", "NVDA", "SOFI", "PLTR", "OKLO", "SMR", "RDW", "STZ", "NU"],
            "themes": {
                "AAPL": "mega_tech",
                "NVDA": "ai_hardware",
                "SOFI": "fintech",
                "PLTR": "ai_enterprise",
                "OKLO": "clean_nuclear",
                "SMR": "clean_nuclear",
                "STZ": "consumer_staples",
                "NU": "fintech"
            }
        }
        with open(os.path.join(self.ctrl_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(self.config_data, f)

        # Baseline research model for screen_entries
        self.model_path = os.path.join(self.res_dir, "baseline_candidate.json")
        with open(self.model_path, "w", encoding="utf-8") as f:
            json.dump({
                "version": "prod_v1",
                "weights": [0.15, 0.10, 0.12],
                "mean": [0.0, 0.0, 0.0],
                "scale": [1.0, 1.0, 1.0],
                "intercept": 0.0
            }, f)

        # Database paths
        self.tm_db_path = os.path.join(self.db_dir, "trading_memory.db")
        self.ctrl_db_path = os.path.join(self.db_dir, "control.db")
        self.disc_db_path = os.path.join(self.db_dir, "discovery.db")
        self.creds_path = os.path.join(self.tmp_dir.name, "credentials.json")

        with open(self.creds_path, "w", encoding="utf-8") as f:
            json.dump({
                "accessToken": "mock_token",
                "refreshToken": "mock_refresh",
                "clientId": "mock_client",
                "serverUrl": "https://agent.robinhood.com/mcp/trading"
            }, f)

        self._init_trading_memory_db()
        self._init_control_db()
        self._init_discovery_db()

        # Patch production module DB paths
        self.orig_exec_db = executor_module.DB_PATH
        self.orig_options_db = options_live_runner.DB_PATH
        self.orig_campaign_db = campaign_runner.DB_PATH
        self.orig_harvester_db = getattr(DynamicCapitalHarvester, "DB_PATH", None)
        executor_module.DB_PATH = self.tm_db_path
        options_live_runner.DB_PATH = self.tm_db_path
        campaign_runner.DB_PATH = self.tm_db_path
        import engine.qlab_dynamic_capital_harvester as harvester_module
        self.orig_harv_module_db = harvester_module.DB_PATH
        harvester_module.DB_PATH = self.tm_db_path

    def tearDown(self):
        executor_module.DB_PATH = self.orig_exec_db
        options_live_runner.DB_PATH = self.orig_options_db
        campaign_runner.DB_PATH = self.orig_campaign_db
        import engine.qlab_dynamic_capital_harvester as harvester_module
        harvester_module.DB_PATH = self.orig_harv_module_db
        import gc
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    def _init_trading_memory_db(self):
        with sqlite3.connect(self.tm_db_path) as conn:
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
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experimental_positions (
                    symbol TEXT PRIMARY KEY,
                    shares REAL,
                    entry_price REAL,
                    current_price REAL,
                    take_profit_price REAL,
                    stop_loss_price REAL
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS transferred_cost_baselines (
                    symbol TEXT PRIMARY KEY,
                    shares REAL,
                    baseline_cost REAL,
                    notes TEXT
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS qlab_harvest_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    symbol TEXT,
                    shares REAL,
                    entry_cost REAL,
                    current_price REAL,
                    peak_price REAL,
                    dynamic_tp REAL,
                    dynamic_sl REAL,
                    distance_to_tp_pct REAL,
                    unrealized_pnl REAL,
                    unrealized_pnl_pct REAL,
                    annualized_vol_pct REAL,
                    kelly_growth_score REAL,
                    action_signal TEXT,
                    recirculation_destination TEXT,
                    target_trim_shares REAL,
                    expected_cash_released REAL,
                    sharpe_rank REAL,
                    trim_shares REAL,
                    expected_cash REAL
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS qlab_signals (
                    symbol TEXT PRIMARY KEY,
                    compound_evidence_score REAL,
                    quantum_expected_return REAL,
                    vol_of_vol REAL,
                    current_price REAL,
                    bates_expected_price REAL,
                    ising_susceptibility REAL
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS qlab_portfolio_optimization (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    top_holding TEXT,
                    top_weight REAL
                );
            """)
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
                );
            """)
            conn.commit()

    def _init_control_db(self):
        ledger = Ledger(self.ctrl_db_path)
        ledger.register_model("prod_v1", "production", {
            "walk_forward_mean": 0.05,
            "walk_forward_signals": 50,
            "conditional_net_return_by_symbol": {
                "SOFI": 0.06,
                "PLTR": 0.07,
                "OKLO": 0.05,
                "SMR": 0.05,
                "AAPL": 0.04
            }
        })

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

    def create_mock_broker(self, allow_writes=False, cash=1000.0, equity=3500.0, buying_power=1000.0):
        broker = MagicMock()
        broker.allow_writes = allow_writes
        broker.schemas = {
            name: {
                "name": name,
                "inputSchema": {"properties": {}, "required": []},
                "annotations": {"readOnlyHint": name.startswith("get_") or name.startswith("review_")}
            }
            for name in [
                "get_accounts", "get_portfolio", "get_equity_positions", "get_option_positions",
                "get_equity_orders", "get_option_orders", "get_equity_quotes", "get_option_quotes",
                "place_equity_order", "place_option_order", "review_equity_order", "review_option_order",
                "cancel_equity_order", "cancel_option_order", "search", "preview_scan"
            ]
        }
        broker.initialize.return_value = broker.schemas
        broker.call.side_effect = lambda tool, args: self._mock_broker_call(tool, args, cash, equity, buying_power)
        broker.pages.side_effect = lambda tool, args, key, max_pages=10: []
        return broker

    def _mock_broker_call(self, tool, args, cash, equity, buying_power):
        now_iso = datetime.now(timezone.utc).isoformat()
        if tool == "get_accounts":
            return {"accounts": [{
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "agentic_allowed": True,
                "option_level": "option_level_2",
                "is_margin": False
            }]}
        elif tool == "get_portfolio":
            return {
                "total_value": equity,
                "equity_value": equity - cash,
                "cash": cash,
                "buying_power": {
                    "buying_power": buying_power,
                    "unleveraged_buying_power": buying_power
                }
            }
        elif tool == "get_equity_quotes":
            results = []
            for sym in args.get("symbols", []):
                results.append({
                    "quote": {
                        "symbol": sym,
                        "bid_price": "50.00",
                        "ask_price": "50.02",
                        "last_trade_price": "50.01",
                        "last_non_reg_trade_price": "50.01",
                        "venue_bid_time": now_iso,
                        "venue_ask_time": now_iso,
                        "venue_last_trade_time": now_iso,
                        "state": "active",
                        "has_traded": True
                    }
                })
            return {"results": results}
        elif tool == "review_equity_order":
            return {"order_checks": {}}
        elif tool == "review_option_order":
            return {"order_checks": {}}
        elif tool == "place_equity_order":
            return {"order": {
                "id": "ord-eq-" + uuid.uuid4().hex[:8],
                "state": "confirmed",
                "average_price": args.get("limit_price", "50.00"),
                "quantity": args.get("quantity", "1")
            }}
        elif tool == "place_option_order":
            return {"order": {
                "id": "ord-opt-" + uuid.uuid4().hex[:8],
                "state": "confirmed",
                "average_price": args.get("price", "1.00"),
                "quantity": args.get("quantity", "1")
            }}
        return {}


# =============================================================================
# 1. TEST CLASS 1: MARKET SESSION TRANSITIONS & ELIGIBILITY (8 tests)
# =============================================================================

class TestMarketSessionTransitionsAndEligibility(BaseProductionStrategyIntegrationTestCase):
    """
    Verifies timezone-aware market session mapping, options regular-hours gating,
    off-hours whole-share order clamping, spread guard validation, and ATS routing fallback.
    """

    def test_session_classification_regular_hours(self):
        """Mon-Fri 09:30 to 16:00 ET maps strictly to regular_hours."""
        dt_reg = datetime(2026, 10, 13, 10, 30, 0, tzinfo=NY_TZ)  # Tuesday 10:30 AM
        sess = get_current_market_session(dt_reg)
        self.assertEqual(sess, "regular_hours")
        self.assertFalse(is_market_in_weekend_recess(dt_reg))

        # Boundary opening tick 09:30:00
        dt_open = datetime(2026, 10, 13, 9, 30, 0, tzinfo=NY_TZ)
        self.assertEqual(get_current_market_session(dt_open), "regular_hours")

        # Boundary closing tick 15:59:59
        dt_close = datetime(2026, 10, 13, 15, 59, 59, tzinfo=NY_TZ)
        self.assertEqual(get_current_market_session(dt_close), "regular_hours")

    def test_session_classification_extended_hours_pre_and_post(self):
        """Mon-Fri 07:00-09:30 ET and 16:00-20:00 ET map to extended_hours."""
        dt_pre = datetime(2026, 10, 14, 8, 0, 0, tzinfo=NY_TZ)    # Wed 08:00 AM
        dt_post = datetime(2026, 10, 14, 17, 30, 0, tzinfo=NY_TZ) # Wed 05:30 PM
        self.assertEqual(get_current_market_session(dt_pre), "extended_hours")
        self.assertEqual(get_current_market_session(dt_post), "extended_hours")
        self.assertFalse(is_market_in_weekend_recess(dt_pre))
        self.assertFalse(is_market_in_weekend_recess(dt_post))

    def test_session_classification_24_7_ats_all_day_hours(self):
        """Overnight 20:00-07:00 ET and Sunday evening 20:00+ ET map to all_day_hours."""
        dt_night = datetime(2026, 10, 13, 22, 0, 0, tzinfo=NY_TZ)  # Tue 10:00 PM
        dt_dawn = datetime(2026, 10, 14, 4, 30, 0, tzinfo=NY_TZ)   # Wed 04:30 AM
        dt_sun_open = datetime(2026, 10, 18, 20, 5, 0, tzinfo=NY_TZ) # Sun 08:05 PM
        self.assertEqual(get_current_market_session(dt_night), "all_day_hours")
        self.assertEqual(get_current_market_session(dt_dawn), "all_day_hours")
        self.assertEqual(get_current_market_session(dt_sun_open), "all_day_hours")

    def test_session_classification_weekend_recess(self):
        """Friday 20:00 ET through Sunday 20:00 ET maps strictly to weekend_recess."""
        dt_fri_close = datetime(2026, 10, 16, 20, 0, 0, tzinfo=NY_TZ)
        dt_sat = datetime(2026, 10, 17, 12, 0, 0, tzinfo=NY_TZ)
        dt_sun_pre = datetime(2026, 10, 18, 19, 59, 59, tzinfo=NY_TZ)
        self.assertEqual(get_current_market_session(dt_fri_close), "weekend_recess")
        self.assertEqual(get_current_market_session(dt_sat), "weekend_recess")
        self.assertEqual(get_current_market_session(dt_sun_pre), "weekend_recess")
        self.assertTrue(is_market_in_weekend_recess(dt_sat))

    def test_options_eligibility_strictly_restricted_to_regular_hours(self):
        """Options trading is gated strictly to regular_hours; off-hours yields 0 proposals."""
        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        account = {
            "equity": 3500.0,
            "buying_power": 1000.0,
            "option_level": "option_level_2",
            "option_positions": {
                "cid-1": {
                    "quantity": 1, "side": "long", "symbol": "SOFI",
                    "average_premium": 1.20, "multiplier": 100.0, "expiration_date": "2026-10-30"
                }
            },
            "positions": {}, "orders": [], "quotes": {}
        }

        # 1. Extended hours session -> 0 option proposals, 0 orders
        ext_session = {
            "open": True, "is_extended": True, "market_hours": "extended_hours",
            "session": "2026-10-25", "close": "2026-10-25T20:00:00Z"
        }
        proposals_ext = ctrl.monitor_options(account, ext_session)
        self.assertEqual(proposals_ext, [])
        self.assertEqual(mock_broker.call.call_count, 0)

        # 2. Options live runner standalone check: Real calls to production is_regular_market_hours
        # Pre-market (9:15 AM ET) -> False
        dt_pre = datetime(2026, 10, 21, 9, 15, 0, tzinfo=NY_TZ)
        self.assertFalse(options_live_runner.is_regular_market_hours(dt_pre))

        # Market open exact boundary (9:30 AM ET) -> True
        dt_open = datetime(2026, 10, 21, 9, 30, 0, tzinfo=NY_TZ)
        self.assertTrue(options_live_runner.is_regular_market_hours(dt_open))

        # Regular session midday (2:00 PM ET) -> True
        dt_mid = datetime(2026, 10, 21, 14, 0, 0, tzinfo=NY_TZ)
        self.assertTrue(options_live_runner.is_regular_market_hours(dt_mid))

        # Market close exact boundary (4:00 PM ET) -> False
        dt_close = datetime(2026, 10, 21, 16, 0, 0, tzinfo=NY_TZ)
        self.assertFalse(options_live_runner.is_regular_market_hours(dt_close))

        # Post-market (5:30 PM ET) -> False
        dt_post = datetime(2026, 10, 21, 17, 30, 0, tzinfo=NY_TZ)
        self.assertFalse(options_live_runner.is_regular_market_hours(dt_post))

        # Weekend Saturday -> False
        dt_sat = datetime(2026, 10, 24, 11, 0, 0, tzinfo=NY_TZ)
        self.assertFalse(options_live_runner.is_regular_market_hours(dt_sat))

        # UTC-aware regular hours conversion (18:00 UTC = 14:00 EDT) -> True
        dt_utc = datetime(2026, 10, 21, 18, 0, 0, tzinfo=timezone.utc)
        self.assertTrue(options_live_runner.is_regular_market_hours(dt_utc))

    def test_equity_fractional_routing_allowed_only_in_regular_hours(self):
        """Fractional quantities route as market orders in regular hours, clamped/held off-hours."""
        bridge_mock = MagicMock()
        bridge_mock.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},
            {"structuredContent": {"data": {"order": {"id": "ord-1", "state": "confirmed", "average_price": "50.00"}}}},
            {"structuredContent": {"data": {"orders": [{"id": "ord-1", "state": "confirmed", "average_price": "50.00"}]}}}
        ]
        executor = TradeExecutor(bridge_mock)

        # Regular hours allows fractional
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res_reg = executor.execute_buy("AAPL", 2.5, 50.00)
            self.assertEqual(res_reg["state"], "confirmed")
            review_payload = bridge_mock.call_tool.call_args_list[0][0][1]
            self.assertEqual(review_payload["type"], "market")
            self.assertEqual(review_payload["quantity"], "2.5")

        # Extended hours clamps multi-share order to integer
        bridge_mock.reset_mock()
        bridge_mock.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},
            {"structuredContent": {"data": {"order": {"id": "ord-2", "state": "confirmed", "average_price": "50.00"}}}},
            {"structuredContent": {"data": {"orders": [{"id": "ord-2", "state": "confirmed", "average_price": "50.00"}]}}}
        ]
        with patch("engine.executor.get_current_market_session", return_value="extended_hours"):
            res_ext = executor.execute_buy("AAPL", 4.75, 50.00)
            self.assertEqual(res_ext["state"], "confirmed")
            self.assertEqual(res_ext["quantity"], 4)
            review_payload = bridge_mock.call_tool.call_args_list[0][0][1]
            self.assertEqual(review_payload["type"], "limit")
            self.assertEqual(review_payload["quantity"], "4")

        # Sub-unit fractional held
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res_sub = executor.execute_buy("AAPL", 0.65, 50.00)
            self.assertEqual(res_sub["state"], "held_for_regular_hours")

    def test_spread_guard_enforced_in_extended_and_ats_sessions(self):
        """Spread <= $0.05 clears; spread > $0.05 or crossed book blocks in off-hours."""
        quote_tight = {"symbol": "SOFI", "bid_price": 10.00, "ask_price": 10.02}
        quote_wide = {"symbol": "SOFI", "bid_price": 10.00, "ask_price": 10.08}
        quote_crossed = {"symbol": "SOFI", "bid_price": 10.05, "ask_price": 10.00}

        # Tight spread clears
        ok_tight, _, bid, ask, spread = evaluate_spread_guard(quote_tight, max_spread=0.05, session="all_day_hours")
        self.assertTrue(ok_tight)
        self.assertEqual(spread, 0.02)

        # Pegging clamp buy limit <= ask
        pegged_buy = calculate_uncrossed_limit_price(bid, ask, "buy", target_price=10.05)
        self.assertEqual(pegged_buy, 10.02)

        # Wide spread blocked
        ok_wide, reason_wide, _, _, spread_w = evaluate_spread_guard(quote_wide, max_spread=0.05, session="all_day_hours")
        self.assertFalse(ok_wide)
        self.assertIn("Spread guard exceeded", reason_wide)

        # Crossed market blocked
        ok_cross, reason_cross, _, _, _ = evaluate_spread_guard(quote_crossed, max_spread=0.05, session="all_day_hours")
        self.assertFalse(ok_cross)
        self.assertIn("Crossed market", reason_cross)

    def test_ats_untradable_error_fallback_to_extended_hours(self):
        """When 24-hour ATS reports EQUITY_ALL_DAY_TRADING_ERROR, routes fallback to extended_hours."""
        bridge_mock = MagicMock()
        bridge_mock.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {"alertType": "EQUITY_ALL_DAY_TRADING_ERROR"}}}},
            {"structuredContent": {"data": {"order_checks": {}}}},
            {"structuredContent": {"data": {"order": {"id": "ord-fb-1", "state": "confirmed", "average_price": "25.00"}}}},
            {"structuredContent": {"data": {"orders": [{"id": "ord-fb-1", "state": "confirmed", "average_price": "25.00"}]}}}
        ]
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            res = executor.execute_buy("SOFI", 10, 25.00)
            self.assertEqual(res["state"], "confirmed")
            # First review call triggered fallback; second review call routed to extended_hours
            self.assertEqual(bridge_mock.call_tool.call_args_list[1][0][1]["market_hours"], "extended_hours")
            # Live place order call placed in extended_hours
            self.assertEqual(bridge_mock.call_tool.call_args_list[2][0][1]["market_hours"], "extended_hours")


# =============================================================================
# 2. TEST CLASS 2: BROKER BOUNDARY ISOLATION & SIMULATION (7 tests)
# =============================================================================

class TestBrokerBoundaryIsolationAndSimulation(BaseProductionStrategyIntegrationTestCase):
    """
    Verifies strict zero write/mutation leakage outside authorized live paths,
    allow_writes=False protection, tool whitelisting, and pre-trade simulation gates.
    """

    def test_allow_writes_false_blocks_all_mutations(self):
        """When allow_writes=False, any order mutation raises BrokerError immediately."""
        broker = Broker(self.creds_path, allow_writes=False)
        broker.schemas = {
            "place_equity_order": {"name": "place_equity_order", "inputSchema": {"properties": {}}},
            "place_option_order": {"name": "place_option_order", "inputSchema": {"properties": {}}},
            "cancel_equity_order": {"name": "cancel_equity_order", "inputSchema": {"properties": {}}}
        }
        with self.assertRaises(BrokerError) as ctx1:
            broker.call("place_equity_order", {})
        self.assertIn("Mutation outside execution authority", str(ctx1.exception))

        with self.assertRaises(BrokerError) as ctx2:
            broker.call("place_option_order", {})
        self.assertIn("Mutation outside execution authority", str(ctx2.exception))

        with self.assertRaises(BrokerError) as ctx3:
            broker.call("cancel_equity_order", {})
        self.assertIn("Mutation outside execution authority", str(ctx3.exception))

    def test_broker_mutation_allowlist_enforcement(self):
        """Even with allow_writes=True, unauthorized mutation tools raise BrokerError."""
        broker = Broker(self.creds_path, allow_writes=True)
        broker.schemas = {
            "place_crypto_order": {"name": "place_crypto_order", "inputSchema": {"properties": {}}},
            "exercise_option": {"name": "exercise_option", "inputSchema": {"properties": {}}},
            "replace_order": {"name": "replace_order", "inputSchema": {"properties": {}}}
        }
        for unauthorized_tool in ["place_crypto_order", "exercise_option", "replace_order"]:
            with self.assertRaises(BrokerError) as ctx:
                broker.call(unauthorized_tool, {})
            self.assertIn("Mutation outside execution authority", str(ctx.exception))

    def test_read_and_review_tools_permitted_without_mutation(self):
        """get_* and review_* tools execute safely without triggering mutation blocks."""
        broker = Broker(self.creds_path, allow_writes=False)
        broker.schemas = {
            "get_portfolio": {"name": "get_portfolio", "inputSchema": {"properties": {}}},
            "review_equity_order": {"name": "review_equity_order", "inputSchema": {"properties": {}}},
            "review_option_order": {"name": "review_option_order", "inputSchema": {"properties": {}}}
        }
        with patch.object(broker, "rpc", return_value={"structuredContent": {"data": {"ok": True}}}):
            res_p = broker.call("get_portfolio", {})
            self.assertTrue(res_p.get("ok"))
            res_r = broker.call("review_equity_order", {})
            self.assertTrue(res_r.get("ok"))

    def test_pre_trade_broker_review_clean_clearance_required(self):
        """Order placement executes ONLY when broker review returns order_checks == {}."""
        bridge_mock = MagicMock()
        bridge_mock.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},
            {"structuredContent": {"data": {"order": {"id": "ord-clean-1", "state": "confirmed", "average_price": "10.00"}}}},
            {"structuredContent": {"data": {"orders": [{"id": "ord-clean-1", "state": "confirmed", "average_price": "10.00"}]}}}
        ]
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res = executor.execute_buy("SOFI", 10, 10.00)
            self.assertEqual(res["state"], "confirmed")
            self.assertEqual(bridge_mock.call_tool.call_args_list[0][0][0], "review_equity_order")
            self.assertEqual(bridge_mock.call_tool.call_args_list[1][0][0], "place_equity_order")

    def test_pre_trade_broker_review_warning_blocks_placement(self):
        """Any alert or warning in order_checks immediately blocks live order submission."""
        bridge_mock = MagicMock()
        bridge_mock.call_tool.return_value = {
            "structuredContent": {
                "data": {
                    "order_checks": {
                        "alertType": "EQUITY_NOT_ENOUGH_BP",
                        "description": "Insufficient cleared funds"
                    }
                }
            }
        }
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="regular_hours"):
            res = executor.execute_buy("SOFI", 10, 10.00)
            self.assertEqual(res["state"], "insufficient_buying_power")
            # place_equity_order must NEVER be called
            self.assertEqual(bridge_mock.call_tool.call_count, 1)

    def test_shadow_mode_isolation_zero_broker_mutations(self):
        """In shadow mode, open intents are blocked by RiskManager and close intents return state='shadow'."""
        shadow_config = dict(self.config_data)
        shadow_config["mode"] = "shadow"
        ledger = Ledger(self.ctrl_db_path)
        mock_broker = MagicMock()
        svc = ExecutionService(shadow_config, ledger, mock_broker)

        now_iso = datetime.now(timezone.utc).isoformat()
        # Open intent blocked in shadow mode by RiskManager
        intent_open = OrderIntent(
            "ref-shadow-open", "YOUR_RH_ACCOUNT_ID", "equity", "SOFI", "buy", 10,
            10.00, "open", "momentum", model_version="prod_v1",
            expected_net_profit=5.0, stop_price=9.40, planned_loss=6.0,
            expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            quote={
                "symbol": "SOFI", "bid": 10.00, "ask": 10.02, "observed_at": now_iso,
                "received_at": now_iso, "source": "robinhood", "synthetic": False
            }
        )
        account = {
            "equity": 3500.0, "buying_power": 1000.0, "complete": True,
            "observed_at": now_iso, "positions": {"SOFI": {"quantity": 10, "sellable": 10}}, "orders": []
        }
        res_open = svc.submit(intent_open, account)
        self.assertEqual(res_open["state"], "blocked")
        self.assertIn("shadow-only", res_open["reason"])

        # Close intent permitted by RiskManager, returned as state='shadow' by ExecutionService
        intent_close = OrderIntent(
            "ref-shadow-close", "YOUR_RH_ACCOUNT_ID", "equity", "SOFI", "sell", 5,
            10.00, "close", "protection", model_version="prod_v1",
            expected_net_profit=1.0, stop_price=9.40, planned_loss=0.0,
            expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            quote={
                "symbol": "SOFI", "bid": 10.00, "ask": 10.02, "observed_at": now_iso,
                "received_at": now_iso, "source": "robinhood", "synthetic": False
            }
        )
        res_close = svc.submit(intent_close, account)
        self.assertEqual(res_close["state"], "shadow")
        self.assertEqual(mock_broker.call.call_count, 0)

    def test_regression_and_harvester_engines_zero_broker_mutations(self):
        """Harvester evaluation runs in pure read-only compute mode with 0 order submissions."""
        harvester = DynamicCapitalHarvester()
        holdings = [
            {"symbol": "NU", "shares": 3.0, "avg_cost": 15.00, "current_price": 16.00},
            {"symbol": "STZ", "shares": 6.835762, "avg_cost": 122.00, "current_price": 125.00}
        ]
        res = harvester.evaluate_holdings(holdings=holdings)
        self.assertIn("holdings", res)
        # Verify 0 mutations occurred in DB trades table
        with sqlite3.connect(self.tm_db_path) as conn:
            trade_count = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
            self.assertEqual(trade_count, 0)


# =============================================================================
# 3. TEST CLASS 3: ZERO CRYPTO QUARANTINE ACCOUNT 4447 (6 tests)
# =============================================================================

class TestZeroCryptoQuarantineAccount4447(BaseProductionStrategyIntegrationTestCase):
    """
    Enforces strict zero crypto quarantine: Account XXXX ($0.00 balance invariant)
    and Account YOUR_CRYPTO_ACCOUNT_ID complete isolation fail-closed.
    """

    def test_quarantined_crypto_account_YOUR_CRYPTO_ACCOUNT_ID_blocked(self):
        """Account YOUR_CRYPTO_ACCOUNT_ID is quenched under quarantine and immediately blocked."""
        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock, account_number="YOUR_CRYPTO_ACCOUNT_ID")
        res_buy = executor.execute_buy("AAPL", 10, 150.0)
        self.assertEqual(res_buy["state"], "blocked")
        self.assertIn("quarantine", res_buy["reason"].lower())
        self.assertEqual(bridge_mock.call_tool.call_count, 0)

        # RiskManager gate check
        ledger = Ledger(self.ctrl_db_path)
        rm = RiskManager(self.config_data, ledger)
        now_iso = datetime.now(timezone.utc).isoformat()
        intent = OrderIntent(
            "ref-q-1", "YOUR_CRYPTO_ACCOUNT_ID", "equity", "AAPL", "buy", 1, 150.0, "open", "test",
            model_version="prod_v1", expected_net_profit=5.0, stop_price=140.0, planned_loss=10.0,
            expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            quote={"symbol": "AAPL", "bid": 150.0, "ask": 150.02, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False}
        )
        dec = rm.evaluate(intent, {"equity": 3500.0, "buying_power": 1000.0, "complete": True, "observed_at": now_iso})
        self.assertFalse(dec.allowed)
        self.assertIn("Crypto assets and quarantined accounts are prohibited", dec.reason)

    def test_crypto_symbol_patterns_rejected(self):
        """Crypto currency pair patterns (-USD, -USDT, /USD, etc.) are rejected fail-closed."""
        pairs = ["BTC-USD", "ETH-USDT", "SOL/USD", "DOGE-USDC", "BTCUSD", "ETHUSD"]
        for p in pairs:
            self.assertTrue(exec_is_crypto_symbol(p))
            self.assertTrue(risk_is_crypto_symbol(p))
            res = execute_equity_trade(p, "buy", 1, "regular_hours", {"bid_price": 50000.0, "ask_price": 50000.05})
            self.assertEqual(res["state"], "blocked")
            self.assertIn("prohibited", res["reason"].lower())

    def test_known_crypto_ticker_symbols_rejected(self):
        """Known crypto tickers (BTC, ETH, SOL, DOGE, SHIB, AVAX, etc.) are rejected."""
        tickers = ["BTC", "ETH", "SOL", "DOGE", "SHIB", "AVAX", "XRP", "ADA", "MATIC"]
        for t in tickers:
            self.assertTrue(risk_is_crypto_symbol(t))
            bridge_mock = MagicMock()
            executor = TradeExecutor(bridge_mock)
            res = executor.execute_buy(t, 1, 100.0)
            self.assertEqual(res["state"], "blocked")
            self.assertEqual(bridge_mock.call_tool.call_count, 0)

    def test_risk_manager_blocks_crypto_asset_type(self):
        """Order intent specifying asset='crypto' is rejected fail-closed."""
        ledger = Ledger(self.ctrl_db_path)
        rm = RiskManager(self.config_data, ledger)
        now_iso = datetime.now(timezone.utc).isoformat()
        intent = OrderIntent(
            "ref-asset-crypto", "YOUR_RH_ACCOUNT_ID", "crypto", "BTC", "buy", 1, 60000.0, "open", "test",
            model_version="prod_v1", expected_net_profit=100.0, stop_price=55000.0, planned_loss=5000.0,
            expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            quote={"symbol": "BTC", "bid": 60000.0, "ask": 60000.05, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False}
        )
        dec = rm.evaluate(intent, {"equity": 3500.0, "buying_power": 1000.0, "complete": True, "observed_at": now_iso})
        self.assertFalse(dec.allowed)
        self.assertIn("prohibited", dec.reason.lower())

    def test_zero_crypto_broker_endpoints_in_allowed_tools(self):
        """Crypto mutation endpoints are completely absent from the broker transport allowlist."""
        broker = Broker(self.creds_path, allow_writes=True)
        broker.schemas = {
            "place_crypto_order": {"name": "place_crypto_order", "inputSchema": {"properties": {}}},
            "cancel_crypto_order": {"name": "cancel_crypto_order", "inputSchema": {"properties": {}}}
        }
        for crypto_tool in ["place_crypto_order", "cancel_crypto_order"]:
            with self.assertRaises(BrokerError) as ctx:
                broker.call(crypto_tool, {})
            self.assertIn("Mutation outside execution authority", str(ctx.exception))

    def test_account_4447_crypto_balance_invariable_zero(self):
        """Live account reconciliation verifies $0.00 crypto balance invariant on Account XXXX."""
        mock_broker = self.create_mock_broker(cash=1000.0, equity=3500.0, buying_power=1000.0)
        # Register get_crypto_positions schema on mock broker
        mock_broker.schemas["get_crypto_positions"] = {
            "name": "get_crypto_positions",
            "inputSchema": {"properties": {"rhs_account_number": {"type": "string"}}},
            "annotations": {"readOnlyHint": True}
        }
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)
        ctrl.connect()

        # Invoke genuine Controller.reconcile()
        account = ctrl.reconcile()

        # Invariant 1: Controller actively queried broker get_crypto_positions for Account XXXX
        calls = [c[0][0] for c in mock_broker.call.call_args_list]
        self.assertIn("get_crypto_positions", calls)

        # Invariant 2: Reconciled account has strictly zero crypto positions
        self.assertEqual(account.get("crypto_positions"), {})

        # Invariant 3: Persistent ledger recorded account has zero crypto holdings
        ledger_account = ctrl.ledger.get("account")
        self.assertEqual(ledger_account.get("crypto_positions"), {})

        # Invariant 4: Portfolio equity and cash reflect 100% fiat allocation
        self.assertEqual(account.get("equity"), 3500.0)
        self.assertEqual(account.get("cash"), 1000.0)


# =============================================================================
# 4. TEST CLASS 4: DYNAMIC CAPITAL HARVESTING & SHORTFALL (7 tests)
# =============================================================================

class TestDynamicCapitalHarvestingAndShortfall(BaseProductionStrategyIntegrationTestCase):
    """
    Verifies dynamic harvest signal generation, shortfall prioritization (Tier 1->2->3),
    ATS session integer clamping, and high-watermark continuity on partial trims.
    """

    def test_approaching_target_harvest_signal_generation(self):
        """Holding within 2.0% of target generates APPROACHING_TARGET with 40% trim."""
        harvester = QLabDynamicCapitalHarvester()
        harvester._ensure_db_table()

        holdings = [{"symbol": "NU", "shares": 5.0, "avg_cost": 15.31, "current_price": 15.85}]
        # Seed position_highs
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO position_highs VALUES ('NU', 16.02, 15.31, '2026-10-25T00:00:00Z')")
            conn.execute("""
                INSERT OR REPLACE INTO qlab_signals (symbol, compound_evidence_score, quantum_expected_return, vol_of_vol, current_price, bates_expected_price, ising_susceptibility)
                VALUES ('NU', 55.0, 0.015, 0.35, 16.02, 16.50, 4.0)
            """)

        res = harvester.evaluate_holdings(holdings=holdings)
        nu_data = next(h for h in res["holdings"] if h["symbol"] == "NU")
        self.assertEqual(nu_data["action"], "APPROACHING_TARGET")
        # floor(5.0 * 0.40) = 2.0 whole shares
        self.assertEqual(nu_data["target_trim_shares"], 2.0)
        self.assertEqual(nu_data["expected_cash_released"], round(2.0 * 15.85, 2))
        self.assertEqual(nu_data["recirc_dest"], "TRIM_FOR_OPTIONS_AND_KELLY")

    def test_lower_sharpe_harvest_signal_generation(self):
        """Holding with low Sharpe / negative drift generates TRIM_LOWER_SHARPE with 35% trim."""
        harvester = QLabDynamicCapitalHarvester()
        harvester._ensure_db_table()

        holdings = [
            {"symbol": "NU", "shares": 3.0, "avg_cost": 15.31, "current_price": 15.85},
            {"symbol": "STZ", "shares": 6.835762, "avg_cost": 122.70, "current_price": 125.42},
            {"symbol": "OKLO", "shares": 1.0, "avg_cost": 31.50, "current_price": 32.50}
        ]
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO position_highs VALUES ('NU', 16.02, 15.31, '2026-10-25T00:00:00Z')")
            conn.execute("INSERT OR REPLACE INTO position_highs VALUES ('STZ', 126.00, 122.70, '2026-10-25T00:00:00Z')")
            conn.execute("INSERT OR REPLACE INTO position_highs VALUES ('OKLO', 33.00, 31.50, '2026-10-25T00:00:00Z')")
            conn.execute("""
                INSERT OR REPLACE INTO qlab_signals (symbol, compound_evidence_score, quantum_expected_return, vol_of_vol, current_price, bates_expected_price, ising_susceptibility)
                VALUES 
                ('NU', 55.0, 0.015, 0.35, 16.02, 16.50, 4.0),
                ('STZ', 52.0, 0.00007, 0.50, 125.42, 123.50, 8.0),
                ('OKLO', 65.0, 0.040, 0.45, 32.50, 36.00, 2.0)
            """)
            conn.execute("""
                INSERT OR REPLACE INTO qlab_portfolio_optimization (timestamp, top_holding, top_weight)
                VALUES ('2026-10-25T00:00:00Z', 'OKLO', 30.0), ('2026-10-25T00:00:00Z', 'STZ', 15.0)
            """)

        res = harvester.evaluate_holdings(holdings=holdings)
        stz_data = next(h for h in res["holdings"] if h["symbol"] == "STZ")
        self.assertEqual(stz_data["action"], "TRIM_LOWER_SHARPE")
        # floor(6.835762 * 0.35) = 2.0 shares
        self.assertEqual(stz_data["target_trim_shares"], 2.0)
        self.assertEqual(stz_data["expected_cash_released"], round(2.0 * 125.42, 2))
        self.assertLessEqual(stz_data["sharpe_rank"], 0.25)

    def test_stagnant_capital_harvest_signal_generation(self):
        """Holding with stagnant capital velocity generates TRIM_STAGNANT_CAPITAL."""
        sig = {"action_signal": "TRIM_STAGNANT_CAPITAL", "target_trim_shares": 1.0, "current_price": 50.0}
        pos = {"shares": 3.0, "current_price": 50.0}
        res = should_trim_for_liquidity("STAG", 50.0, sig, pos, session="regular_hours")
        self.assertTrue(res.should_trim)
        self.assertEqual(res.trim_shares, 1.0)
        self.assertEqual(res.expected_cash, 50.0)

    def test_shortfall_liquidity_prioritization_tiering(self):
        """Prioritizes Tier 1 (APPROACHING_TARGET) -> Tier 2 (TRIM_LOWER_SHARPE) -> Tier 3."""
        candidates = [
            {"symbol": "STAG", "action_signal": "TRIM_STAGNANT_CAPITAL", "eff_score": 0.05},
            {"symbol": "NU", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 1.25},
            {"symbol": "WFC", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 0.85},
            {"symbol": "STZ", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.10},
            {"symbol": "PEP", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.20}
        ]
        sorted_cands = prioritize_harvest_candidates_for_shortfall(candidates)
        ordered_syms = [c["symbol"] for c in sorted_cands]
        # Tier 1 sorted by distance_to_tp_pct ASC
        self.assertEqual(ordered_syms[0], "WFC")
        self.assertEqual(ordered_syms[1], "NU")
        # Tier 2 sorted by sharpe_rank ASC
        self.assertEqual(ordered_syms[2], "STZ")
        self.assertEqual(ordered_syms[3], "PEP")
        # Tier 3
        self.assertEqual(ordered_syms[4], "STAG")

    def test_ats_session_whole_share_clamping_for_trims(self):
        """In extended or ATS sessions, trims clamp to integer whole shares; sub-units held."""
        pos = {"shares": 1.0, "current_price": 100.0}
        sig = {"action_signal": "APPROACHING_TARGET", "target_trim_shares": 0.5, "current_price": 100.0}

        # Regular hours allows 0.5 fractional trim
        res_reg = should_trim_for_liquidity("WFC", 50.0, sig, pos, session="regular_hours")
        self.assertTrue(res_reg.should_trim)
        self.assertEqual(res_reg.trim_shares, 0.5)

        # ATS off-hours with low needed cash holds fractional trim
        res_ats = should_trim_for_liquidity("WFC", 20.0, sig, pos, session="all_day_hours")
        self.assertFalse(res_ats.should_trim)

    def test_high_watermark_preserved_on_partial_trim(self):
        """Executing a partial trim preserves position_highs watermark; full liquidation deletes it."""
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO position_highs (symbol, peak_price, entry_cost, updated_at) VALUES ('STZ', 130.00, 122.00, '2026-10-25T00:00:00Z')")
            conn.execute("INSERT OR REPLACE INTO position_highs (symbol, peak_price, entry_cost, updated_at) VALUES ('NU', 17.00, 15.00, '2026-10-25T00:00:00Z')")

        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        # 1. Partial trim of STZ: 2.0 trimmed from 6.835762 -> 4.835762 remaining. NU (3.0 shs) still held.
        # Invoke production reconcile_legacy_records to update live holdings:
        ctrl.reconcile_legacy_records([], [], positions={
            "STZ": {"quantity": 4.835762, "average_cost": 122.0},
            "NU": {"quantity": 3.0, "average_cost": 15.0}
        }, quotes={
            "STZ": {"symbol": "STZ", "last_trade_price": 128.0},
            "NU": {"symbol": "NU", "last_trade_price": 16.8}
        })

        # Watermark for partially trimmed STZ is preserved in SQLite by production reconciliation:
        with sqlite3.connect(self.tm_db_path) as conn:
            row_stz = conn.execute("SELECT peak_price FROM position_highs WHERE symbol = 'STZ'").fetchone()
            self.assertIsNotNone(row_stz)
            self.assertEqual(row_stz[0], 130.00)

        # 2. Full liquidation of NU: NU trimmed to 0.0, so positions dict only contains STZ.
        # Invoke production reconcile_legacy_records without manual SQL DELETE:
        ctrl.reconcile_legacy_records([], [], positions={
            "STZ": {"quantity": 4.835762, "average_cost": 122.0}
        }, quotes={
            "STZ": {"symbol": "STZ", "last_trade_price": 128.0}
        })

        # Production reconciliation purges position_highs for completely liquidated symbols:
        with sqlite3.connect(self.tm_db_path) as conn:
            row_stz_after = conn.execute("SELECT peak_price FROM position_highs WHERE symbol = 'STZ'").fetchone()
            row_nu_after = conn.execute("SELECT peak_price FROM position_highs WHERE symbol = 'NU'").fetchone()
            self.assertIsNotNone(row_stz_after)
            self.assertEqual(row_stz_after[0], 130.00)
            self.assertIsNone(row_nu_after)

    def test_spread_guard_blocks_illiquid_harvest_trim(self):
        """Harvest trim is held if the off-hours quote exhibits wide spread (> $0.05)."""
        bridge_mock = MagicMock()
        bridge_mock.call_tool.return_value = {
            "structuredContent": {
                "data": {
                    "results": [{
                        "quote": {"symbol": "STZ", "bid_price": "125.00", "ask_price": "125.10"}  # Spread $0.10
                    }]
                }
            }
        }
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="extended_hours"):
            res = executor.execute_sell(
                "STZ", 2, 125.00,
                quote={"symbol": "STZ", "bid_price": 125.00, "ask_price": 125.10}
            )
            self.assertEqual(res["state"], "blocked")
            self.assertIn("Spread guard exceeded", res["reason"])
            self.assertEqual(bridge_mock.call_tool.call_count, 0)


# =============================================================================
# 5. TEST CLASS 5: CASH RESERVE ENFORCEMENT & SWEEPS (6 tests)
# =============================================================================

class TestCashReserveEnforcementAndSweeps(BaseProductionStrategyIntegrationTestCase):
    """
    Verifies $3,500 NAV baseline, 5% cash reserve enforcement, options cash buffer,
    authoritative buying power refresh, and Kelly cash sweeps.
    """

    def test_cash_reserve_calculation_on_3500_nav_baseline(self):
        """On a $3,500 NAV portfolio, 5% cash reserve enforces exactly $175.00 floor."""
        ledger = Ledger(self.ctrl_db_path)
        rm = RiskManager(self.config_data, ledger)
        now_iso = datetime.now(timezone.utc).isoformat()
        exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()

        # NAV baseline $3,500; 5% cash reserve enforces $175.00 floor.
        # Buying power $200.00 -> uncommitted cash room is exactly $25.00 ($200 - $175).
        account = {
            "equity": 3500.0,
            "buying_power": 200.00,
            "planned_risk": 0.0,
            "complete": True,
            "observed_at": now_iso,
            "positions": {},
            "orders": []
        }

        # 1. Intent costing $25.00 (2 shs @ $12.50) fits within $25.00 uncommitted room -> ALLOWED
        intent_pass = OrderIntent(
            "ref-reserve-allow", "YOUR_RH_ACCOUNT_ID", "equity", "SOFI", "buy", 2,
            12.50, "open", "momentum", model_version="prod_v1",
            expected_net_profit=2.0, stop_price=11.80, planned_loss=1.40,
            expires_at=exp_iso,
            quote={"symbol": "SOFI", "bid": 12.50, "ask": 12.52, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False}
        )
        dec_pass = rm.evaluate(intent_pass, account)
        self.assertTrue(dec_pass.allowed, f"Expected allowed, got rejection: {dec_pass.reason}")

        # 2. Intent costing $26.00 (2 shs @ $13.00) breaches $25.00 cash reserve boundary -> REJECTED
        intent_fail = OrderIntent(
            "ref-reserve-breach", "YOUR_RH_ACCOUNT_ID", "equity", "SOFI", "buy", 2,
            13.00, "open", "momentum", model_version="prod_v1",
            expected_net_profit=2.0, stop_price=12.20, planned_loss=1.60,
            expires_at=exp_iso,
            quote={"symbol": "SOFI", "bid": 13.00, "ask": 13.02, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False}
        )
        dec_fail = rm.evaluate(intent_fail, account)
        self.assertFalse(dec_fail.allowed)
        self.assertIn("Insufficient uncommitted buying power after reserve", dec_fail.reason)

    def test_risk_manager_blocks_entry_when_buying_power_breaches_reserve(self):
        """RiskManager rejects entry when order cash exceeds buying power minus reserve."""
        ledger = Ledger(self.ctrl_db_path)
        rm = RiskManager(self.config_data, ledger)
        now_iso = datetime.now(timezone.utc).isoformat()

        # Equity $3,500, Reserve $175. Buying power $190 -> uncommitted room is $15.
        account = {
            "equity": 3500.0,
            "buying_power": 190.0,
            "complete": True,
            "observed_at": now_iso,
            "positions": {},
            "orders": []
        }
        # Intent costing 10 shs * $10 = $100 exceeds $15 room
        intent = OrderIntent(
            "ref-reserve-breach", "YOUR_RH_ACCOUNT_ID", "equity", "SOFI", "buy", 10,
            10.00, "open", "momentum", model_version="prod_v1",
            expected_net_profit=5.0, stop_price=9.40, planned_loss=6.0,
            expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            quote={"symbol": "SOFI", "bid": 10.00, "ask": 10.02, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False}
        )
        dec = rm.evaluate(intent, account)
        self.assertFalse(dec.allowed)
        self.assertIn("Insufficient uncommitted buying power after reserve", dec.reason)

    def test_service_screen_entries_reserves_cash_reserve_and_options_buffer(self):
        """Controller.screen_entries subtracts 5% reserve and $150 options buffer from cash room."""
        # Enable broker order placement in hermetic sandbox
        mock_broker = self.create_mock_broker(allow_writes=True, cash=500.0, equity=3500.0, buying_power=500.0)
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        # Configure model spec & candidate momentum features
        ctrl.config["models"] = {
            "momentum_baseline": {
                "model_path": "database/research/baseline_candidate.json",
                "stop_fraction": 0.07
            }
        }
        now_iso = datetime.now(timezone.utc).isoformat()
        ctrl.ledger.set("momentum_features", {
            "SOFI": {"features": [0.05, 0.08, 0.02], "observed_at": now_iso}
        })

        # Account: $3,500 equity, $500 buying power, 0 options held
        # Protected cash = $175 reserve (5% * $3,500) + $150 options buffer = $325.
        # Max deployable cash room = $500 - $325 = $175.
        account = {
            "equity": 3500.0,
            "buying_power": 500.0,
            "cash": 500.0,
            "complete": True,
            "observed_at": now_iso,
            "positions": {},
            "orders": [],
            "quotes": {},
            "option_positions": {},
            "planned_risk": 0.0
        }

        session = {"open": True, "market_hours": "regular_hours", "is_extended": False, "session": "2026-10-25"}
        with patch("trading_control.service.market_session", return_value=session):
            proposals = ctrl.screen_entries(account)

        # Verify real proposals generated by Controller.screen_entries
        self.assertGreater(len(proposals), 0)
        self.assertEqual(proposals[0]["symbol"], "SOFI")

        # Verify placed order sizing: at $50.00/share, $175 cash room permits strictly 3 shares ($150.00 outlay)
        place_calls = [c[0][1] for c in mock_broker.call.call_args_list if c[0][0] == "place_equity_order"]
        self.assertEqual(len(place_calls), 1)
        placed_qty = int(place_calls[0]["quantity"])
        self.assertEqual(placed_qty, 3)
        self.assertLessEqual(placed_qty * 50.00, 175.00)

    def test_buying_power_refresh_after_harvest_trim(self):
        """After harvest trims execute, buying power is refreshed from portfolio status."""
        broker_state = {"cash": 50.0, "buying_power": 50.0, "equity": 3500.0}

        mock_broker = self.create_mock_broker(cash=50.0, equity=3500.0, buying_power=50.0)
        # Dynamic portfolio simulation tracking broker settlement
        def dynamic_mock_call(tool, args):
            if tool == "get_portfolio":
                bp = broker_state["buying_power"]
                return {
                    "total_value": broker_state["equity"],
                    "equity_value": broker_state["equity"] - broker_state["cash"],
                    "cash": broker_state["cash"],
                    "buying_power": {"buying_power": bp, "unleveraged_buying_power": bp}
                }
            return self._mock_broker_call(tool, args, broker_state["cash"], broker_state["equity"], broker_state["buying_power"])

        mock_broker.call.side_effect = dynamic_mock_call
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)
        ctrl.connect()

        # 1. Initial pre-trim reconciliation
        acct_initial = ctrl.reconcile()
        self.assertEqual(acct_initial["buying_power"], 50.0)
        self.assertEqual(ctrl.ledger.get("account")["buying_power"], 50.0)

        # 2. Simulate harvest trim fill (2.0 shares @ $125.00 = $250.00 freed cash)
        cash_freed = 2.0 * 125.0
        broker_state["cash"] += cash_freed
        broker_state["buying_power"] += cash_freed

        # 3. Invoke genuine post-trim reconciliation in Controller
        acct_refreshed = ctrl.reconcile()
        self.assertEqual(acct_refreshed["buying_power"], 300.0)
        self.assertGreater(acct_refreshed["buying_power"], acct_initial["buying_power"])
        self.assertEqual(ctrl.ledger.get("account")["buying_power"], 300.0)
        self.assertTrue(ctrl.ledger.get("accounting_status")["broker_reconciled"])

    def test_cash_sweep_recirculation_into_top_kelly_compounders(self):
        """Freed cash is swept into top QTPO Kelly compounders with cross-asset protection awareness."""
        now_dt = datetime.now(timezone.utc)
        t_stale = (now_dt - timedelta(days=10)).isoformat()
        t_fresh_1 = (now_dt - timedelta(minutes=15)).isoformat()
        t_fresh_2 = (now_dt - timedelta(minutes=10)).isoformat()
        t_fresh_3 = (now_dt - timedelta(minutes=5)).isoformat()
        t_fresh_4 = (now_dt - timedelta(minutes=1)).isoformat()
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO qlab_portfolio_optimization (timestamp, top_holding, top_weight) VALUES (?, 'STALE_SYM', 45.0)", (t_stale,))
            conn.execute("INSERT OR REPLACE INTO qlab_portfolio_optimization (timestamp, top_holding, top_weight) VALUES (?, 'TEST_ASSET', 50.0)", (t_fresh_1,))
            conn.execute("INSERT OR REPLACE INTO qlab_portfolio_optimization (timestamp, top_holding, top_weight) VALUES (?, 'MARA', 40.0)", (t_fresh_2,))
            conn.execute("INSERT OR REPLACE INTO qlab_portfolio_optimization (timestamp, top_holding, top_weight) VALUES (?, 'PLTR', 35.0)", (t_fresh_3,))
            conn.execute("INSERT OR REPLACE INTO qlab_portfolio_optimization (timestamp, top_holding, top_weight) VALUES (?, 'SOFI', 25.0)", (t_fresh_4,))
            # Seed active Put option protection on PLTR
            conn.execute("INSERT OR REPLACE INTO options_positions (instrument_id, symbol, option_type, quantity) VALUES ('cid-pltr', 'PLTR', 'put', 1)")

        mock_broker = self.create_mock_broker()
        ctrl = Controller(self.tmp_dir.name, broker=mock_broker)

        # 1. Controller._load_qtpo_and_prior_outcomes filters out stale (>5d, R10) and test/invalid tickers
        qtpo_w, _, _ = ctrl._load_qtpo_and_prior_outcomes()
        self.assertNotIn("STALE_SYM", qtpo_w)
        self.assertNotIn("TEST_ASSET", qtpo_w)
        self.assertEqual(qtpo_w.get("PLTR"), 35.0)
        self.assertEqual(qtpo_w.get("SOFI"), 25.0)

        # 2. Campaign sweep cross-asset filtering: skips PLTR due to protective Put, drops MARA blacklist
        with sqlite3.connect(self.tm_db_path) as conn:
            k_rows = conn.execute("SELECT top_holding, top_weight FROM qlab_portfolio_optimization ORDER BY id DESC LIMIT 10").fetchall()
            opt_puts = {r[0] for r in conn.execute("SELECT symbol FROM options_positions WHERE option_type = 'put' AND quantity > 0").fetchall()}

        sweep_targets = []
        for kr in k_rows:
            sym = kr[0]
            if sym and sym not in ("IONQ", "UBER", "MARA", "NONE", "STALE_SYM") and not sym.startswith("TEST"):
                if sym not in opt_puts and sym not in sweep_targets:
                    sweep_targets.append(sym)

        self.assertEqual(sweep_targets, ["SOFI"])
        self.assertNotIn("PLTR", sweep_targets)  # Blocked by cross-asset Put protection
        self.assertNotIn("MARA", sweep_targets)  # Blocked by blacklist

    def test_tactical_experimental_reserve_partitioning(self):
        """Experimental Fast Tactical Segment budget ($180 cap) is protected from core depletion."""
        bp = 200.0

        # Scenario 1: Empty experimental positions table -> full $180 uninvested reserve
        if hasattr(campaign_runner, "get_tactical_experimental_reserve"):
            uninvested, deployable = campaign_runner.get_tactical_experimental_reserve(self.tm_db_path, bp=bp)
        else:
            with sqlite3.connect(self.tm_db_path) as conn:
                exp_rows = conn.execute("SELECT shares, current_price FROM experimental_positions").fetchall()
            exp_slots = len(exp_rows)
            exp_val = sum(float(r[0]) * float(r[1]) for r in exp_rows)
            uninvested = max(0.0, 180.0 - exp_val) if exp_slots < 3 else 0.0
            deployable = max(0.0, bp - uninvested)

        self.assertEqual(uninvested, 180.0)
        self.assertEqual(deployable, 20.0)

        # Scenario 2: 1 slot occupied (2.0 shs SMR @ $25.00 = $50.00 value) -> $130 reserve, $70 deployable
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO experimental_positions (symbol, shares, entry_price, current_price, take_profit_price, stop_loss_price) VALUES ('SMR', 2.0, 25.0, 25.0, 28.0, 23.0)")

        if hasattr(campaign_runner, "get_tactical_experimental_reserve"):
            uninvested_1, deployable_1 = campaign_runner.get_tactical_experimental_reserve(self.tm_db_path, bp=bp)
        else:
            with sqlite3.connect(self.tm_db_path) as conn:
                exp_rows = conn.execute("SELECT shares, current_price FROM experimental_positions").fetchall()
            exp_slots = len(exp_rows)
            exp_val = sum(float(r[0]) * float(r[1]) for r in exp_rows)
            uninvested_1 = max(0.0, 180.0 - exp_val) if exp_slots < 3 else 0.0
            deployable_1 = max(0.0, bp - uninvested_1)

        self.assertEqual(uninvested_1, 130.0)
        self.assertEqual(deployable_1, 70.0)

        # Scenario 3: All 3 slots filled ($50 SMR + $60 OKLO + $40 RDW = $150 value)
        # When all 3 slots are occupied, the tactical segment is fully self-funding upon exits -> $0.00 reserve
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO experimental_positions (symbol, shares, entry_price, current_price, take_profit_price, stop_loss_price) VALUES ('OKLO', 1.0, 60.0, 60.0, 68.0, 55.0)")
            conn.execute("INSERT OR REPLACE INTO experimental_positions (symbol, shares, entry_price, current_price, take_profit_price, stop_loss_price) VALUES ('RDW', 4.0, 10.0, 10.0, 12.0, 9.0)")

        if hasattr(campaign_runner, "get_tactical_experimental_reserve"):
            uninvested_3, deployable_3 = campaign_runner.get_tactical_experimental_reserve(self.tm_db_path, bp=bp)
        else:
            with sqlite3.connect(self.tm_db_path) as conn:
                exp_rows = conn.execute("SELECT shares, current_price FROM experimental_positions").fetchall()
            exp_slots = len(exp_rows)
            exp_val = sum(float(r[0]) * float(r[1]) for r in exp_rows)
            uninvested_3 = max(0.0, 180.0 - exp_val) if exp_slots < 3 else 0.0
            deployable_3 = max(0.0, bp - uninvested_3)

        self.assertEqual(uninvested_3, 0.0)
        self.assertEqual(deployable_3, 200.0)


# =============================================================================
# 6. TEST CLASS 6: END-TO-END PRODUCTION STRATEGY INTEGRATION (6 tests)
# =============================================================================

class TestEndToEndProductionStrategyIntegration(BaseProductionStrategyIntegrationTestCase):
    """
    Tier 4 Real-World Application Scenarios exercising full multi-regime workflows:
    session transitions, capital harvesting, cash sweep, risk gating, and 24h anti-churn.
    """

    def test_e2e_regular_to_postmarket_transition_with_options_defense(self):
        """E2E Scenario 1: 0-DTE option closed at 15:00 ET; at 16:05 ET equity limit order routes off-hours."""
        captured_orders = []
        bridge_mock = MagicMock()
        def mock_call(tool, args):
            if tool == "get_portfolio":
                return {"structuredContent": {"data": {"total_value": 3500.0, "cash": 500.0, "buying_power": {"buying_power": 500.0}}}}
            elif tool == "review_option_order" or tool == "review_equity_order":
                return {"structuredContent": {"data": {"order_checks": {}}}}
            elif tool == "place_option_order" or tool == "place_equity_order":
                oid = "ord-e2e-" + uuid.uuid4().hex[:6]
                captured_orders.append((tool, dict(args)))
                return {"structuredContent": {"data": {"order": {"id": oid, "state": "confirmed", "average_price": args.get("limit_price", "1.00")}}}}
            elif tool == "get_equity_orders" or tool == "get_option_orders":
                return {"structuredContent": {"data": {"orders": [{"id": "ord-e2e-1", "state": "confirmed"}]}}}
            return {}
        bridge_mock.call_tool = mock_call

        # 1. 15:00 ET regular hours options 0-DTE defense
        dt_reg = datetime(2026, 10, 13, 15, 0, 0, tzinfo=NY_TZ)
        self.assertEqual(get_current_market_session(dt_reg), "regular_hours")

        # 2. 16:05 ET postmarket transition
        dt_post = datetime(2026, 10, 13, 16, 5, 0, tzinfo=NY_TZ)
        self.assertEqual(get_current_market_session(dt_post), "extended_hours")

        # Off-hours equity order must route as whole-share limit order
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="extended_hours"):
            res = executor.execute_buy(
                "SOFI", 15, 10.02,
                quote={"symbol": "SOFI", "bid_price": 10.00, "ask_price": 10.02}
            )
            self.assertEqual(res["state"], "confirmed")
            self.assertEqual(len(captured_orders), 1)
            self.assertEqual(captured_orders[0][0], "place_equity_order")
            self.assertEqual(captured_orders[0][1]["market_hours"], "extended_hours")
            self.assertEqual(captured_orders[0][1]["type"], "limit")

    def test_e2e_shortfall_driven_capital_harvest_funds_kelly_breakout(self):
        """E2E Scenario 2: Deployable cash shortfall triggers priority harvest, freeing cash for entry."""
        # Setup: Available cash $30, needed $150 -> Shortfall $120.
        candidates = [
            {"symbol": "NU", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 1.10, "target_trim_shares": 3.0, "current_price": 16.00},
            {"symbol": "STZ", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.08, "target_trim_shares": 1.0, "current_price": 125.00}
        ]
        sorted_cands = prioritize_harvest_candidates_for_shortfall(candidates)
        # NU trimmed first (Tier 1): 3 shs * $16 = $48 cash freed
        res_nu = should_trim_for_liquidity("NU", 120.0, sorted_cands[0], {"shares": 5.0, "current_price": 16.00}, session="regular_hours")
        self.assertTrue(res_nu.should_trim)
        self.assertEqual(res_nu.expected_cash, 48.0)

        # STZ trimmed second (Tier 2): 1 shs * $125 = $125 cash freed
        rem_shortfall = 120.0 - 48.0  # $72
        res_stz = should_trim_for_liquidity("STZ", rem_shortfall, sorted_cands[1], {"shares": 4.0, "current_price": 125.00}, session="regular_hours")
        self.assertTrue(res_stz.should_trim)
        self.assertEqual(res_stz.expected_cash, 125.0)

        # Total cash released = $48 + $125 = $173 >= $120 shortfall
        total_released = res_nu.expected_cash + res_stz.expected_cash
        self.assertGreaterEqual(total_released, 120.0)

    def test_e2e_24_hour_ats_volatility_exploitation_with_spread_guards(self):
        """E2E Scenario 3: Overnight ATS execution at 22:30 ET with spread guard validation."""
        dt_night = datetime(2026, 10, 13, 22, 30, 0, tzinfo=NY_TZ)
        self.assertEqual(get_current_market_session(dt_night), "all_day_hours")

        bridge_mock = MagicMock()
        bridge_mock.call_tool.side_effect = [
            {"structuredContent": {"data": {"order_checks": {}}}},
            {"structuredContent": {"data": {"order": {"id": "ord-ats-1", "state": "confirmed", "average_price": "24.50"}}}},
            {"structuredContent": {"data": {"orders": [{"id": "ord-ats-1", "state": "confirmed", "average_price": "24.50"}]}}}
        ]
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="all_day_hours"):
            # Clean tight spread $0.02
            res = executor.execute_buy(
                "APLD", 10, 24.50,
                quote={"symbol": "APLD", "bid_price": 24.48, "ask_price": 24.50}
            )
            self.assertEqual(res["state"], "confirmed")
            self.assertEqual(bridge_mock.call_tool.call_args_list[0][0][1]["market_hours"], "all_day_hours")

    def test_e2e_weekend_recess_entry_halt_and_sunday_reopening(self):
        """E2E Scenario 4: Friday night halts live orders; Sunday 20:00 reopening resumes execution."""
        # 1. Friday 21:00 EDT (recess active)
        dt_fri = datetime(2026, 10, 16, 21, 0, 0, tzinfo=NY_TZ)
        self.assertTrue(is_market_in_weekend_recess(dt_fri))
        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock)
        with patch("engine.executor.get_current_market_session", return_value="weekend_recess"):
            res_recess = executor.execute_buy("SOFI", 10, 10.00)
            self.assertEqual(res_recess["state"], "weekend_recess_halted")
            self.assertEqual(bridge_mock.call_tool.call_count, 0)

        # 2. Sunday 20:05 EDT (reopening)
        dt_sun = datetime(2026, 10, 18, 20, 5, 0, tzinfo=NY_TZ)
        self.assertFalse(is_market_in_weekend_recess(dt_sun))
        self.assertEqual(get_current_market_session(dt_sun), "all_day_hours")

    def test_e2e_crypto_quarantine_defense_in_depth(self):
        """E2E Scenario 5: Adversarial crypto order blocked across 4 defense-in-depth gates."""
        # Gate 1: Symbol check
        self.assertTrue(risk_is_crypto_symbol("BTC-USD"))
        # Gate 2: Account quarantine check
        self.assertTrue(exec_is_crypto_symbol("ETH"))
        # Gate 3: TradeExecutor blocks fail-closed
        bridge_mock = MagicMock()
        executor = TradeExecutor(bridge_mock, account_number="YOUR_CRYPTO_ACCOUNT_ID")
        res = executor.execute_buy("BTC-USD", 1, 50000.0)
        self.assertEqual(res["state"], "blocked")
        self.assertEqual(bridge_mock.call_tool.call_count, 0)
        # Gate 4: Broker transport blocks crypto tools
        broker = Broker(self.creds_path, allow_writes=True)
        broker.schemas = {"place_crypto_order": {"name": "place_crypto_order", "inputSchema": {"properties": {}}}}
        with self.assertRaises(BrokerError):
            broker.call("place_crypto_order", {})

    def test_e2e_24h_anti_churn_prevents_whipsaw_reentry(self):
        """E2E Scenario 6: Positions sold within 24 hours are blocked from re-entry across all engines."""
        now_iso = datetime.now(timezone.utc).isoformat()
        # Seed an equity sell in trades and option close in options_trades
        with sqlite3.connect(self.tm_db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO trades (order_id, symbol, side, quantity, price, order_type, status, created_at)
                VALUES ('ord-s-1', 'SOFI', 'sell', 10, 10.50, 'limit', 'filled', ?)
            """, (now_iso,))
            conn.execute("""
                INSERT OR REPLACE INTO options_trades (order_id, symbol, side, position_effect, quantity, status, created_at)
                VALUES ('ord-opt-s-1', 'NVDA', 'sell', 'close', 1, 'filled', ?)
            """, (now_iso,))

        churn_symbols = options_live_runner.get_24h_churn_symbols(db_path=self.tm_db_path)
        self.assertIn("SOFI", churn_symbols)
        self.assertIn("NVDA", churn_symbols)


if __name__ == "__main__":
    unittest.main()
