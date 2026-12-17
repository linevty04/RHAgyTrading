"""
Comprehensive End-to-End Verification Suite for the 5 SOTA Green-Line Pillars & Cross-System Homogeneity:
1. Pillar 1: Equity Payoff-Asymmetry Cure & 8s Sim-vs-Reality Optimal Stopping (`equity_sim_tracker.py` + `Controller.monitor_protection`)
2. Pillar 2: Calibrated Option Sweet-Spot Manifold (`8-28 DTE`, `0.38-0.72 |delta|`), Strict $100 Outlay Floor & `get_option_historicals`
3. Pillar 3: Avellaneda-Stoikov Two-Stage Smart Exit Pegging (`0-32s` Maker -> `>=32s` Taker) & HIFO Tax-Lot Alpha (`get_equity_tax_lots` + FIFO fallback)
4. Pillar 4: Gittins-Index Capital-Velocity Allocator (Pass-2 Winner Shield + Pass-2E Low-Beta Defensive Rotation)
5. Pillar 5: Full Robinhood MCP Sensor Fusion (`get_index_historicals`, `get_scans`/`run_scan`, `get_sec_filing_index`/`facts`/`filing`, `get_equity_technical_indicators`)
6. Cross-System Homogeneity: `OptionsRiskGuard` non-dict leg objects + Call Vertical credit/debit inference, DST-aware `parse_et_time_fraction`, and Glance/Monitor `7500s` research alignment.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import types
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CAMPAIGN_DIR = ROOT_DIR / "Options_Trading_Campaign"
if str(CAMPAIGN_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPAIGN_DIR))

from trading_control.discovery_store import DiscoveryStore
from trading_control.equity_sim_tracker import (
    analytical_equity_barrier_probs,
    backfill_equity_sim_anchors,
    close_equity_anchor,
    compute_gittins_index_bps_per_hr,
    ensure_equity_sim_tables,
    evaluate_held_equity_sim_vs_reality,
    fit_equity_sim_calibration,
    get_open_anchor_for_equity,
    persist_held_equity_evaluation,
    predict_calibrated_equity_return,
    record_pretrade_equity_anchor,
)
from trading_control.option_sim_tracker import ensure_option_sim_tables
from trading_control.options_worker import compute_option_historicals_metrics
from trading_control.osint_worker import OSINTWorker
from trading_control.quant_worker import QuantWorker
from trading_control.service import Controller, compute_stoikov_maker_exit_price
from trading_control.types import OrderIntent, utcnow
from trading_control.universe_worker import UniverseWorker, screen_definitions


def _init_memory_db(mem_db: Path) -> None:
    mem_db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(mem_db))) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS trades (
                order_id TEXT PRIMARY KEY,
                symbol TEXT,
                side TEXT,
                quantity REAL,
                price REAL,
                status TEXT,
                catalyst_rationale TEXT,
                created_at TEXT
            );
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
            """
        )
        ensure_option_sim_tables(conn)
        ensure_equity_sim_tables(conn)


class _HermeticBroker:
    def __init__(self, handlers=None):
        self.schemas = {
            "get_accounts": True,
            "get_portfolio": True,
            "get_equity_positions": True,
            "get_option_positions": True,
            "get_equity_orders": True,
            "get_option_orders": True,
            "get_advanced_orders": True,
            "get_crypto_positions": True,
            "get_equity_quotes": True,
            "get_option_quotes": True,
            "get_option_chains": True,
            "get_option_instruments": True,
            "get_option_historicals": True,
            "get_equity_tax_lots": True,
            "get_equity_technical_indicators": True,
            "get_indexes": True,
            "get_index_quotes": True,
            "get_index_historicals": True,
            "get_scans": True,
            "run_scan": True,
            "preview_scan": True,
            "get_sec_filing_index": True,
            "get_sec_filing_facts": True,
            "get_sec_filing": True,
            "review_equity_order": {"inputSchema": {"properties": {"tax_lots": {}}}},
            "place_equity_order": {"inputSchema": {"properties": {"tax_lots": {}}}},
            "cancel_equity_order": True,
            "review_option_order": True,
            "place_option_order": True,
            "cancel_option_order": True,
        }
        self.handlers = handlers or {}
        self.calls = []
        self._seq = 0

    def initialize(self):
        return self.schemas

    def call(self, tool, args):
        self.calls.append((tool, dict(args or {})))
        if tool in self.handlers:
            fn = self.handlers[tool]
            return fn(args) if callable(fn) else fn
        if tool == "get_accounts":
            return {
                "accounts": [
                    {
                        "account_number": "YOUR_RH_ACCOUNT_ID",
                        "rhs_account_number": "YOUR_RH_ACCOUNT_ID",
                        "type": "limited_margin",
                        "option_level": "option_level_2",
                        "agentic_allowed": True,
                    }
                ]
            }
        if tool in ("review_option_order", "review_equity_order"):
            return {"status": "ok", "alert": None, "order_checks": {}}
        if tool == "place_equity_order":
            self._seq += 1
            return {"order": {"id": f"eq-ord-{self._seq}", "state": "queued"}}
        if tool == "place_option_order":
            self._seq += 1
            return {"order": {"id": f"opt-ord-{self._seq}", "state": "queued"}}
        if tool in ("cancel_equity_order", "cancel_option_order"):
            return {"status": "canceled"}
        if tool == "get_equity_quotes":
            syms = (args or {}).get("symbols") or []
            if isinstance(syms, str):
                syms = [s.strip() for s in syms.split(",") if s.strip()]
            now_s = utcnow()
            return {
                "results": [
                    {
                        "quote": {
                            "symbol": s,
                            "state": "active",
                            "has_traded": True,
                            "bid_price": "100.00",
                            "ask_price": "100.10",
                            "last_trade_price": "100.05",
                            "venue_bid_time": now_s,
                            "venue_ask_time": now_s,
                            "updated_at": now_s,
                        }
                    }
                    for s in syms
                ]
            }
        return {}

    def pages(self, tool, args, key, max_pages=20):
        res = self.call(tool, args)
        return list((res or {}).get(key) or [])


def _make_controller(root: Path, broker: _HermeticBroker, concentrated_live: bool = True) -> Controller:
    (root / "database" / "research").mkdir(parents=True, exist_ok=True)
    (root / "trading_control").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    _init_memory_db(root / "database" / "trading_memory.db")

    model_payload = {
        "version": "test_v1",
        "kind": "logistic_baseline",
        "weights": [1.5, 1.0, -0.8],
        "intercept": -0.2,
        "mean": [0.0, 0.0, 0.02],
        "scale": [0.05, 0.10, 0.02],
    }
    (root / "database" / "research" / "baseline_candidate.json").write_text(
        json.dumps(model_payload), encoding="utf-8"
    )
    cfg = {
        "account_number": "YOUR_RH_ACCOUNT_ID",
        "mode": "live",
        "concentrated_live_mode": concentrated_live,
        "extended_hours_enabled": True,
        "options_trading_enabled": True,
        "crypto_trading_enabled": False,
        "poll_seconds": 8,
        "requests_per_second": 5,
        "quote_max_age_seconds": 60,
        "option_quote_max_age_seconds": 300,
        "option_max_spread_pct": 0.12,
        "account_max_age_seconds": 60,
        "max_positions": 35,
        "pilot_risk_fraction": 0.01,
        "production_risk_fraction": 0.015,
        "absolute_risk_fraction": 0.02,
        "option_risk_fraction": 0.08,
        "aggregate_risk_fraction": 0.15,
        "issuer_fraction": 0.25,
        "theme_fraction": 0.45,
        "options_loss_fraction": 0.20,
        "cash_reserve_fraction": 0.05,
        "daily_loss_fraction": 0.04,
        "weekly_loss_fraction": 0.08,
        "drawdown_fraction": 0.15,
        "adaptive_limit_pricing_enabled": False,
        "models": {
            "momentum_baseline": {
                "model_path": "database/research/baseline_candidate.json",
                "stop_fraction": 0.05,
            }
        },
        "themes": {"AAPL": "tech", "NFLX": "media", "NVDA": "ai", "VZ": "telecom"},
        "symbols": ["AAPL", "NFLX", "NVDA", "VZ", "SPY", "QQQ"],
    }
    (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    dcfg = {
        "version": 2,
        "account_number": "YOUR_RH_ACCOUNT_ID",
        "rss_workers": 2,
        "headlinefeed_symbols_per_cycle": 2,
        "headlinefeed_daily_cap": 920,
        "history_batch_symbols": 10,
        "max_ranked_symbols": 20,
        "osint_batch_symbols": 4,
        "option_batch_underlyings": 5,
        "option_contracts_per_underlying": 16,
        "option_min_dte": 0,
        "option_max_dte": 90,
        "option_min_open_interest": 25,
        "option_min_volume": 5,
        "option_max_spread_fraction": 0.12,
        "option_quote_max_age_seconds": 300,
        "sec_user_agent": "RHTradingResearch/2.0 test@example.com",
        "llm_model": "qwen2.5:7b-instruct",
        "llm_endpoint": "http://127.0.0.1:11435/api/generate",
        "llm_articles_per_cycle": 5,
        "gpu_memory_fraction": 0.35,
        "gpu_bootstrap_paths": 1000,
        "gpu_batch_symbols": 20,
        "crypto_symbols": ["BTC-USD", "ETH-USD"],
        "experimental_signals_live_enabled": False,
        "auto_recalibration_enabled": True,
        "recalibration_interval_seconds": 3600,
        "intervals": {"discover": 600, "news": 180, "osint": 450, "options": 120, "quant": 300, "intelligence": 240},
    }
    (root / "trading_control" / "discovery_config.json").write_text(json.dumps(dcfg), encoding="utf-8")
    ctrl = Controller(root, broker=broker)
    ctrl.connect()
    from trading_control.service import promote_options_policy
    promote_options_policy(ctrl.ledger, ctrl.config, operator_authorized=True)
    return ctrl


class TestSotaGreenLineFivePillars(unittest.TestCase):
    # =========================================================================
    # PILLAR 1: Equity Sim-vs-Reality & Payoff-Asymmetry Cure
    # =========================================================================
    def test_pillar1_equity_sim_anchor_optimal_stopping_and_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_db = root / "database" / "trading_memory.db"
            _init_memory_db(mem_db)

            # 1. Verify barrier hitting probability math responds monotonically to drift
            pos_barrier = analytical_equity_barrier_probs(
                spot=100.0, stop_price=97.5, target_price=104.5, mu_annual=0.45, sigma_annual=0.30, horizon_days=3.0
            )
            neg_barrier = analytical_equity_barrier_probs(
                spot=100.0, stop_price=97.5, target_price=104.5, mu_annual=-0.45, sigma_annual=0.30, horizon_days=3.0
            )
            self.assertGreater(pos_barrier["tp_first_prob"], neg_barrier["tp_first_prob"])
            self.assertLess(pos_barrier["sl_first_prob"], neg_barrier["sl_first_prob"])

            # 2. Record immutable pre-trade equity anchor
            opened_dt = datetime(2026, 11, 10, 14, 45, tzinfo=timezone.utc)
            anchor_id = record_pretrade_equity_anchor(
                mem_db,
                symbol="NVDA",
                quantity=4.0,
                limit_price=100.0,
                stop_price=97.5,
                target_price=104.5,
                posterior=0.68,
                features=[0.025, 0.06, 0.02],
                quant_sim={"mean_5d_return": 0.045, "q05": -0.02, "q50": 0.03, "q95": 0.09},
                physics={"fokker_planck_pinn_drift": 0.35, "optimal_stopping_bound": 0.055},
                quote={"bid": 99.97, "ask": 100.03, "mid": 100.0},
                nlp_score=0.45,
                order_id="ord-nvda-1",
            )
            self.assertTrue(anchor_id)
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute("UPDATE equity_sim_anchors SET entry_ts = ?, fill_price = 100.0 WHERE anchor_id = ?", (opened_dt.isoformat(), anchor_id))
            open_anc = get_open_anchor_for_equity(mem_db, "NVDA")
            self.assertIsNotNone(open_anc)
            self.assertAlmostEqual(float(open_anc["fill_price"]), 100.0, places=2)

            # 3A. Runner Extension: Price surges above cone with strong drift
            now_runner = opened_dt + timedelta(hours=2)
            eval_runner = evaluate_held_equity_sim_vs_reality(
                symbol="NVDA",
                entry_cost=100.0,
                quantity=4.0,
                bid=101.85,
                ask=101.90,
                stop_price=97.5,
                target_price=104.5,
                peak_price=101.90,
                vol20=0.018,
                live_nlp_score=0.35,
                fp_drift=0.45,
                vwap_deviation=0.004,
                anchor=open_anc,
                now_dt=now_runner,
            )
            self.assertEqual(eval_runner["recommended_action"], "sim_runner_extension")
            self.assertTrue(eval_runner["protect_from_recirc_trim"])
            self.assertGreater(eval_runner["runner_target_mult"], 1.15)

            # 3B. Peak Harvest: Winner hit +4.2% HWM (104.20) then pulled back to 102.30 with rollover
            now_harvest = opened_dt + timedelta(hours=3)
            eval_harvest = evaluate_held_equity_sim_vs_reality(
                symbol="NVDA",
                entry_cost=100.0,
                quantity=4.0,
                bid=102.30,
                ask=102.36,
                stop_price=97.5,
                target_price=104.5,
                peak_price=104.20,
                vol20=0.022,
                live_nlp_score=0.0,
                fp_drift=-0.55,
                vwap_deviation=-0.005,
                anchor=open_anc,
                recent_trajectory=[
                    {"observed_at": (now_harvest - timedelta(minutes=15)).isoformat(), "continuation_edge_usd": 6.50},
                    {"observed_at": (now_harvest - timedelta(minutes=5)).isoformat(), "continuation_edge_usd": 1.20},
                ],
                now_dt=now_harvest,
            )
            self.assertEqual(eval_harvest["recommended_action"], "sim_peak_harvest")
            persist_held_equity_evaluation(
                mem_db,
                symbol="NVDA",
                quantity=4.0,
                entry_cost=100.0,
                bid=102.30,
                ask=102.36,
                eval_result=eval_harvest,
            )

            # 3C. Divergence Stop: Loser breaks below lower cone after >= 15 regular-session minutes
            eval_div = evaluate_held_equity_sim_vs_reality(
                symbol="NVDA",
                entry_cost=100.0,
                quantity=4.0,
                bid=98.20,
                ask=98.26,
                stop_price=97.5,
                target_price=104.5,
                peak_price=100.05,
                vol20=0.015,
                live_nlp_score=-0.20,
                fp_drift=-0.65,
                vwap_deviation=-0.006,
                anchor=open_anc,
                now_dt=opened_dt + timedelta(hours=1, minutes=30),
            )
            self.assertEqual(eval_div["recommended_action"], "sim_divergence_stop")

            # 4. Close anchor & fit Ridge calibration over closed samples
            closed_ok = close_equity_anchor(
                mem_db,
                symbol="NVDA",
                exit_price=102.30,
                realized_pnl=9.20,
                exit_reason="sim_peak_harvest",
                exit_ts=(opened_dt + timedelta(hours=4)).isoformat(),
            )
            self.assertTrue(closed_ok)

            for idx in range(9):
                s_sym = f"SYM{idx}"
                record_pretrade_equity_anchor(
                    mem_db,
                    symbol=s_sym,
                    quantity=3.0,
                    limit_price=50.0,
                    stop_price=48.5,
                    target_price=52.5,
                    posterior=0.72 if idx % 2 == 0 else 0.52,
                    features=[0.02, 0.05, 0.018 if idx % 2 == 0 else 0.035],
                    quant_sim={"mean_5d_return": 0.05 if idx % 2 == 0 else 0.005},
                    physics={"optimal_stopping_bound": 0.06 if idx % 2 == 0 else 0.01},
                    quote={"bid": 49.98, "ask": 50.02 if idx % 2 == 0 else 50.25, "mid": 50.0},
                    nlp_score=0.55 if idx % 2 == 0 else -0.10,
                )
                close_equity_anchor(
                    mem_db,
                    symbol=s_sym,
                    exit_price=51.80 if idx % 2 == 0 else 49.10,
                    realized_pnl=5.40 if idx % 2 == 0 else -2.70,
                    exit_reason="tp" if idx % 2 == 0 else "sl",
                )

            cal = fit_equity_sim_calibration(mem_db)
            self.assertGreaterEqual(int(cal["sample_count"]), 9)
            hi_pred = predict_calibrated_equity_return(
                cal,
                posterior=0.75,
                mc_mean_ret=0.05,
                snell_opt_ret=0.06,
                nlp_score=0.60,
                spread_frac=0.0005,
                vol20=0.016,
            )
            lo_pred = predict_calibrated_equity_return(
                cal,
                posterior=0.50,
                mc_mean_ret=0.002,
                snell_opt_ret=0.008,
                nlp_score=-0.20,
                spread_frac=0.008,
                vol20=0.045,
            )
            self.assertGreater(hi_pred, lo_pred)

            # 5. Historical backfill from trades table
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute(
                    "INSERT INTO trades (order_id, symbol, side, quantity, price, status, catalyst_rationale, created_at) VALUES (?, ?, 'buy', 5.0, 40.0, 'filled', 'test', ?)",
                    ("b-1", "AMD", "2026-11-05T15:00:00+00:00"),
                )
                conn.execute(
                    "INSERT INTO trades (order_id, symbol, side, quantity, price, status, catalyst_rationale, created_at) VALUES (?, ?, 'sell', 5.0, 41.8, 'filled', 'test', ?)",
                    ("s-1", "AMD", "2026-11-06T16:00:00+00:00"),
                )
            bf = backfill_equity_sim_anchors(mem_db)
            self.assertGreaterEqual(int(bf["closed_backfilled"]), 1)

    # =========================================================================
    # PILLAR 2: Sweet-Spot Option Manifold, Strict $100 Outlay & Option Historicals
    # =========================================================================
    def test_pillar2_sweet_spot_option_manifold_100_dollar_floor_and_historicals(self):
        # 1. Option historicals bar metrics ignore interpolated=True bars
        bars = [
            {"begins_at": "2026-11-11T14:30:00Z", "open_price": "1.20", "high_price": "1.32", "low_price": "1.18", "close_price": "1.28", "volume": 40, "interpolated": False},
            {"begins_at": "2026-11-11T14:40:00Z", "open_price": "1.28", "high_price": "5.00", "low_price": "0.10", "close_price": "5.00", "volume": 0, "interpolated": True},
            {"begins_at": "2026-11-11T14:50:00Z", "open_price": "1.28", "high_price": "1.40", "low_price": "1.26", "close_price": "1.38", "volume": 55, "interpolated": False},
            {"begins_at": "2026-11-11T15:00:00Z", "open_price": "1.38", "high_price": "1.48", "low_price": "1.35", "close_price": "1.45", "volume": 62, "interpolated": False},
            {"begins_at": "2026-11-11T15:10:00Z", "open_price": "1.45", "high_price": "1.56", "low_price": "1.42", "close_price": "1.54", "volume": 75, "interpolated": False},
        ]
        h_metrics = compute_option_historicals_metrics(bars)
        self.assertIsNotNone(h_metrics)
        self.assertEqual(h_metrics["contract_bars_count"], 4)
        self.assertGreater(h_metrics["contract_realized_vol"], 0.0)
        self.assertGreater(h_metrics["contract_empirical_pop"], 0.50)

        # 2. Controller._screen_entries_impl enforces >= $100 outlay, rejects $0.45 dust, and prefers 8-28 DTE sweet-spot
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now_s = utcnow()
            exp_short = (datetime.now(timezone.utc) + timedelta(days=3)).strftime("%Y-%m-%d")
            exp_sweet = (datetime.now(timezone.utc) + timedelta(days=14)).strftime("%Y-%m-%d")

            def _opt_quotes(args):
                ids = (args or {}).get("instrument_ids") or (args or {}).get("ids") or []
                if isinstance(ids, str):
                    ids = [x.strip() for x in ids.split(",") if x.strip()]
                quotes_map = {
                    "opt-dust-045": {"id": "opt-dust-045", "instrument_id": "opt-dust-045", "bid_price": "0.42", "ask_price": "0.45", "mark_price": "0.435", "delta": "0.28", "implied_volatility": "0.45", "open_interest": 500, "volume": 120, "updated_at": now_s},
                    "opt-short-3d": {"id": "opt-short-3d", "instrument_id": "opt-short-3d", "bid_price": "0.72", "ask_price": "0.75", "mark_price": "0.735", "delta": "0.48", "implied_volatility": "0.35", "open_interest": 800, "volume": 200, "updated_at": now_s},
                    "opt-sweet-14d": {"id": "opt-sweet-14d", "instrument_id": "opt-sweet-14d", "bid_price": "0.72", "ask_price": "0.75", "mark_price": "0.735", "delta": "0.52", "implied_volatility": "0.32", "open_interest": 950, "volume": 260, "updated_at": now_s},
                }
                return {"results": [{"quote": quotes_map[i]} for i in ids if i in quotes_map]}

            broker = _HermeticBroker(handlers={"get_option_quotes": _opt_quotes})
            ctrl = _make_controller(root, broker)

            # Seed option_discovery via ctrl.ledger + discovery.db
            dstore = DiscoveryStore(root / "database" / "discovery.db")
            cands = [
                {
                    "contract_id": "opt-dust-045",
                    "symbol": "AAPL",
                    "type": "call",
                    "strike": 108.0,
                    "expiration": exp_sweet,
                    "dte_days": 14,
                    "bid": 0.42,
                    "ask": 0.45,
                    "mark": 0.435,
                    "multiplier": 100.0,
                    "spread_fraction": 0.068,
                    "open_interest": 500,
                    "volume": 120,
                    "delta": 0.45,
                    "iv": 0.45,
                    "implied_volatility": 0.45,
                    "greeks": {"delta": 0.45, "iv": 0.45, "gamma": 0.04, "theta": -0.02, "vega": 0.05},
                    "mc_pop": 0.68,
                    "gpu_mc_pop": 0.68,
                    "gpu_mc_ev": 35.0,
                    "mc_expected_pnl": 35.0,
                    "historical_replay_mean_pnl": 35.0,
                    "historical_replay_profit_fraction": 0.68,
                    "liquidity_qualified": True,
                    "execution_eligible": True,
                },
                {
                    "contract_id": "opt-short-3d",
                    "symbol": "NFLX",
                    "type": "call",
                    "strike": 101.0,
                    "expiration": exp_short,
                    "dte_days": 3,
                    "bid": 0.72,
                    "ask": 0.75,
                    "mark": 0.735,
                    "multiplier": 100.0,
                    "spread_fraction": 0.040,
                    "open_interest": 800,
                    "volume": 200,
                    "delta": 0.48,
                    "iv": 0.35,
                    "implied_volatility": 0.35,
                    "greeks": {"delta": 0.48, "iv": 0.35, "gamma": 0.05, "theta": -0.04, "vega": 0.04},
                    "mc_pop": 0.64,
                    "gpu_mc_pop": 0.64,
                    "gpu_mc_ev": 28.0,
                    "mc_expected_pnl": 28.0,
                    "historical_replay_mean_pnl": 28.0,
                    "historical_replay_profit_fraction": 0.64,
                    "is_short_lived": True,
                    "is_sweet_spot_manifold": False,
                    "liquidity_qualified": True,
                    "execution_eligible": True,
                },
                {
                    "contract_id": "opt-sweet-14d",
                    "symbol": "NVDA",
                    "type": "call",
                    "strike": 100.0,
                    "expiration": exp_sweet,
                    "dte_days": 14,
                    "bid": 0.72,
                    "ask": 0.75,
                    "mark": 0.735,
                    "multiplier": 100.0,
                    "spread_fraction": 0.040,
                    "open_interest": 950,
                    "volume": 260,
                    "delta": 0.52,
                    "iv": 0.32,
                    "implied_volatility": 0.32,
                    "greeks": {"delta": 0.52, "iv": 0.32, "gamma": 0.04, "theta": -0.02, "vega": 0.06},
                    "mc_pop": 0.65,
                    "gpu_mc_pop": 0.65,
                    "gpu_mc_ev": 34.0,
                    "mc_expected_pnl": 34.0,
                    "historical_replay_mean_pnl": 34.0,
                    "historical_replay_profit_fraction": 0.65,
                    "is_short_lived": False,
                    "is_sweet_spot_manifold": True,
                    "liquidity_qualified": True,
                    "execution_eligible": True,
                },
            ]
            for c in cands:
                dstore.research("option_research", c["contract_id"], c)
            dstore.catalyst("NVDA", "news", 0.75, 0.85, {"source": "reuters.com"}, (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat())
            dstore.catalyst("NFLX", "news", 0.75, 0.85, {"source": "reuters.com"}, (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat())
            dstore.catalyst("AAPL", "news", 0.75, 0.85, {"source": "reuters.com"}, (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat())
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "candidates": cands})
            ctrl.ledger.set("options_research", {"observed_at": now_s, "candidates": cands})

            quotes = {
                s: {
                    "symbol": s,
                    "bid": 100.0,
                    "ask": 100.10,
                    "mid": 100.05,
                    "spread_bps": 10.0,
                    "fresh": True,
                    "synthetic": False,
                    "source": "robinhood",
                    "observed_at": now_s,
                    "received_at": now_s,
                }
                for s in ("AAPL", "NFLX", "NVDA", "SPY", "QQQ")
            }
            account = {
                "complete": True,
                "exposure_complete": True,
                "planned_risk": 0.0,
                "observed_at": now_s,
                "received_at": now_s,
                "equity": 3500.0,
                "cash": 900.0,
                "buying_power": 900.0,
                "option_level": "option_level_2",
                "agentic_allowed": True,
                "enforce_sweet_spot_manifold": True,
                "positions": {},
                "option_positions": {},
                "quotes": quotes,
                "option_quotes": {
                    "opt-dust-045": {"instrument_id": "opt-dust-045", "symbol": "AAPL", "bid": 0.42, "ask": 0.45, "mark": 0.435, "delta": 0.45, "implied_volatility": 0.45, "synthetic": False, "source": "robinhood", "observed_at": now_s, "received_at": now_s},
                    "opt-short-3d": {"instrument_id": "opt-short-3d", "symbol": "NFLX", "bid": 0.72, "ask": 0.75, "mark": 0.735, "delta": 0.48, "implied_volatility": 0.35, "synthetic": False, "source": "robinhood", "observed_at": now_s, "received_at": now_s},
                    "opt-sweet-14d": {"instrument_id": "opt-sweet-14d", "symbol": "NVDA", "bid": 0.72, "ask": 0.75, "mark": 0.735, "delta": 0.52, "implied_volatility": 0.32, "synthetic": False, "source": "robinhood", "observed_at": now_s, "received_at": now_s},
                },
                "orders": [],
            }
            from unittest.mock import patch
            session_stub = {
                "open": True,
                "regular_open": True,
                "market_hours": "regular_hours",
                "options_open": True,
                "session": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            }
            with patch("trading_control.service.market_session", return_value=session_stub):
                ctrl.screen_entries(account)
            opt_calls = [args for tool, args in broker.calls if tool == "place_option_order"]
            self.assertGreaterEqual(len(opt_calls), 1)
            # Must reject $0.45 AAPL dust, reject 3-DTE $0.75 NFLX (<$0.90 short-DTE gate), and auto-size NVDA ($0.75 ask -> 2 contracts = $150 >= $100 outlay)!
            first_opt = opt_calls[0]
            self.assertGreaterEqual(int(first_opt["quantity"]), 2)
            outlay = float(first_opt["price"]) * 100.0 * int(first_opt["quantity"])
            self.assertGreaterEqual(outlay, 100.0)
            for oc in opt_calls:
                self.assertNotEqual(oc["legs"][0]["option_id"], "opt-dust-045")

    # =========================================================================
    # PILLAR 3: Avellaneda-Stoikov Two-Stage Smart Exit Pegging + HIFO Tax Lots
    # =========================================================================
    def test_pillar3_two_stage_stoikov_maker_exit_and_hifo_tax_lots(self):
        # 1. Stoikov reservation maker exit price stays strictly inside [bid + max(tick, 0.35*spread), ask - tick]
        peg_eq = compute_stoikov_maker_exit_price(100.00, 100.20, asset="equity")
        self.assertGreaterEqual(peg_eq, 100.07)
        self.assertLessEqual(peg_eq, 100.19)

        peg_opt = compute_stoikov_maker_exit_price(2.00, 2.20, asset="option")
        self.assertGreaterEqual(peg_opt, 2.07)
        self.assertLessEqual(peg_opt, 2.19)

        # Narrow 1-tick spread returns bid directly
        peg_narrow = compute_stoikov_maker_exit_price(2.00, 2.01, asset="option")
        self.assertAlmostEqual(peg_narrow, 2.00, places=2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = utcnow()

            def _get_lots(args):
                return {
                    "tax_lots": [
                        {"id": "lot-lt-gain", "cost_per_share": "80.00", "quantity_available": "3", "term": "long_term"},
                        {"id": "lot-st-loss", "cost_per_share": "112.00", "quantity_available": "2", "term": "short_term"},
                        {"id": "lot-st-high", "cost_per_share": "106.00", "quantity_available": "4", "term": "short_term"},
                    ]
                }

            broker = _HermeticBroker(handlers={"get_equity_tax_lots": _get_lots})
            ctrl = _make_controller(root, broker)

            # 2A. Verify HIFO / Short-Term Loss tax-lot selection for whole-share sell of 3 shares @ $102.00
            account_lots = {
                "complete": True,
                "observed_at": now_s,
                "received_at": now_s,
                "equity": 3500.0,
                "cash": 1000.0,
                "buying_power": 1000.0,
                "agentic_allowed": True,
                "enable_tax_lot_optimization": True,
                "positions": {"AAPL": {"symbol": "AAPL", "quantity": 9.0, "sellable": 9.0, "average_cost": 98.0, "market_value": 918.0}},
                "option_positions": {},
                "quotes": {"AAPL": {"symbol": "AAPL", "bid": 102.00, "ask": 102.05, "mid": 102.025, "spread_bps": 4.9, "fresh": True, "synthetic": False, "source": "robinhood", "observed_at": now_s, "received_at": now_s}},
                "orders": [],
            }
            lots = ctrl._select_hifo_tax_lots("AAPL", sell_qty=3.0, account=account_lots, current_bid=102.00)
            self.assertEqual(sum(int(float(x["quantity"])) for x in lots), 3)
            self.assertEqual(lots[0]["id"], "lot-st-loss")
            self.assertEqual(lots[0]["quantity"], "2")
            self.assertEqual(lots[1]["id"], "lot-st-high")
            self.assertEqual(lots[1]["quantity"], "1")

            # 2B. Verify ExecutionService FIFO fallback when review_equity_order flags order_checks on tax_lots
            review_attempts = []

            def _review_eq_with_lot_check(args):
                review_attempts.append(dict(args or {}))
                if args.get("tax_lots"):
                    return {"status": "rejected", "alert": "lot_mismatch", "order_checks": {"tax_lots": "unavailable"}}
                return {"status": "ok", "alert": None, "order_checks": {}}

            broker.handlers["review_equity_order"] = _review_eq_with_lot_check
            intent_lot = OrderIntent(
                "test-hifo-fallback",
                "YOUR_RH_ACCOUNT_ID",
                "equity",
                "AAPL",
                "sell",
                3.0,
                102.00,
                "close",
                "protection",
                quote=account_lots["quotes"]["AAPL"],
                tax_lots=lots,
            )
            sub_res = ctrl.executor.submit(intent_lot, account_lots)
            self.assertEqual(sub_res["state"], "queued")
            self.assertEqual(len(review_attempts), 2)
            self.assertIn("tax_lots", review_attempts[0])
            self.assertNotIn("tax_lots", review_attempts[1])

            # 3. Verify Two-Stage Option Exit Pegging (Stage 1 @ t=0 -> Stage 2 @ t>=32s)
            broker.handlers["get_option_quotes"] = lambda a: {
                "results": [
                    {
                        "quote": {
                            "id": "opt-win-1",
                            "instrument_id": "opt-win-1",
                            "bid_price": "2.40",
                            "ask_price": "2.60",
                            "mark_price": "2.50",
                            "delta": "0.65",
                            "implied_volatility": "0.35",
                            "updated_at": utcnow(),
                        }
                    }
                ]
            }
            exp_s = (now_dt + timedelta(days=14)).strftime("%Y-%m-%d")
            opt_pos = {
                "contract_id": "opt-win-1",
                "symbol": "NVDA",
                "type": "call",
                "option_type": "call",
                "strike": 100.0,
                "expiration_date": exp_s,
                "side": "long",
                "quantity": 1,
                "average_premium": 1.50,
                "average_price": 1.50,  # $1.50 entry -> $2.40 bid is +60% (> +38% TP)
            }
            opt_q = {
                "instrument_id": "opt-win-1",
                "symbol": "NVDA",
                "bid": 2.40,
                "ask": 2.60,
                "mark": 2.50,
                "delta": 0.65,
                "implied_volatility": 0.35,
                "synthetic": False,
                "source": "robinhood",
                "observed_at": now_s,
                "received_at": now_s,
            }
            session = {
                "open": True,
                "regular_open": True,
                "market_hours": "regular_hours",
                "options_open": True,
                "session": now_dt.strftime("%Y-%m-%d"),
                "close": (now_dt + timedelta(hours=3)).isoformat(),
            }
            acc_stage1 = {
                "complete": True,
                "observed_at": now_s,
                "received_at": now_s,
                "equity": 3500.0,
                "cash": 1000.0,
                "buying_power": 1000.0,
                "option_level": "option_level_2",
                "agentic_allowed": True,
                "enable_smart_exit_peg": True,
                "positions": {},
                "option_positions": {"opt-win-1": opt_pos},
                "quotes": {"NVDA": {"symbol": "NVDA", "bid": 100.0, "ask": 100.1, "mid": 100.05, "synthetic": False, "source": "robinhood", "observed_at": now_s, "received_at": now_s}},
                "option_quotes": {"opt-win-1": opt_q},
                "orders": [],
            }
            exits_s1 = ctrl.monitor_options(acc_stage1, session)
            self.assertEqual(len(exits_s1), 1)
            self.assertEqual(exits_s1[0]["peg_stage"], "maker_stage1")
            opt_place_1 = [args for tool, args in broker.calls if tool == "place_option_order"][-1]
            self.assertGreater(float(opt_place_1["price"]), 2.40)

            # Simulate resting maker-peg order aged 36s (>=32s) -> cancels Stage-1 peg and submits Stage-2 marketable bid ($2.50 mark / $2.40)
            stale_ts = (datetime.now(timezone.utc) - timedelta(seconds=36)).isoformat()
            acc_stage2 = dict(acc_stage1)
            acc_stage2["orders"] = [
                {
                    "id": exits_s1[0]["result"]["order_id"],
                    "state": "queued",
                    "price": float(opt_place_1["price"]) + 0.10,
                    "created_at": stale_ts,
                    "legs": [{"option_id": "opt-win-1", "position_effect": "close"}],
                }
            ]
            exits_s2 = ctrl.monitor_options(acc_stage2, session)
            self.assertEqual(len(exits_s2), 1)
            self.assertEqual(exits_s2[0]["peg_stage"], "taker_stage2")
            cancel_calls = [args for tool, args in broker.calls if tool == "cancel_option_order"]
            self.assertGreaterEqual(len(cancel_calls), 1)

    # =========================================================================
    # PILLAR 4: Gittins-Index Capital-Velocity Shield & Low-Beta Rotation
    # =========================================================================
    def test_pillar4_gittins_velocity_shield_and_low_beta_defensive_rotation(self):
        # 1. High-velocity position scores higher Gittins index than low-beta sleeping position
        g_fast = compute_gittins_index_bps_per_hr(mu_annual=0.55, sigma_annual=0.35, spread_frac=0.0006, tp_first_prob=0.68, catalyst_score=0.50, remaining_horizon_hrs=12.0)
        g_slow = compute_gittins_index_bps_per_hr(mu_annual=0.01, sigma_annual=0.14, spread_frac=0.0005, tp_first_prob=0.44, catalyst_score=0.0, remaining_horizon_hrs=12.0)
        self.assertGreater(g_fast, g_slow)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now_s = utcnow()
            broker = _HermeticBroker()
            ctrl = _make_controller(root, broker)

            # Seed high-velocity anchor protection on NFLX (+1.0% gain, normally clipped by Pass-2 +0.8%..+1.2%)
            ctrl.ledger.set(
                "held_equity_sim_monitor",
                {"observed_at": now_s, "equities": {"NFLX": {"protect_from_recirc_trim": True, "gittins_bps_per_hr": 8.5}}},
            )
            # VZ is >22% of $3,000 equity ($840 notional = 28% weight) and sleeping (+0.1% PnL, Gittins < 2.0)
            quotes = {
                "NFLX": {"bid": 100.00, "ask": 100.06, "mid": 100.03, "spread_bps": 6.0, "fresh": True, "synthetic": False, "source": "robinhood", "observed_at": now_s, "received_at": now_s},
                "VZ": {"bid": 40.00, "ask": 40.02, "mid": 40.01, "spread_bps": 5.0, "fresh": True, "synthetic": False, "source": "robinhood", "observed_at": now_s, "received_at": now_s},
            }
            account = {
                "observed_at": now_s,
                "received_at": now_s,
                "equity": 3000.0,
                "cash": 40.0,
                "buying_power": 40.0,
                "agentic_allowed": True,
                "enable_gittins_rotation": True,
                "positions": {
                    "NFLX": {"symbol": "NFLX", "quantity": 4.0, "sellable": 4.0, "average_cost": 99.00, "market_value": 400.0},
                    "VZ": {"symbol": "VZ", "quantity": 21.0, "sellable": 21.0, "average_cost": 39.96, "market_value": 840.0},
                },
                "option_positions": {},
                "quotes": quotes,
                "orders": [],
            }
            session = {"open": True, "regular_open": True, "market_hours": "regular_hours", "session": datetime.now(timezone.utc).strftime("%Y-%m-%d")}
            trim = ctrl._propose_recirculation_trim(
                account,
                needed_cash=110.0,
                candidate_symbol="AAPL",
                candidate_posterior=0.88,
                session=session,
                market_hours="regular_hours",
                is_extended=False,
                for_option=True,
            )
            self.assertIsNotNone(trim)
            # NFLX must be shielded from Pass-2 clipping, and VZ must be rotated via Pass-2E!
            self.assertEqual(trim["symbol"], "VZ")
            self.assertEqual(trim["rotation_mode"], "gittins_low_beta_velocity")

    # =========================================================================
    # PILLAR 5: Full Robinhood MCP Sensor Fusion Across Discovery & Controller
    # =========================================================================
    def test_pillar5_mcp_sensor_fusion_index_historicals_scans_sec_xbrl_and_technicals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            vix_bars = [
                {"begins_at": (now_dt - timedelta(minutes=65 - 5 * i)).isoformat(), "close_value": str(18.0 if i < 10 else 21.2), "interpolated": False}
                for i in range(13)
            ]
            spx_bars = [
                {"begins_at": (now_dt - timedelta(minutes=65 - 5 * i)).isoformat(), "close_value": str(5800.0 - 4.5 * i), "interpolated": False}
                for i in range(13)
            ]
            ndx_bars = [
                {"begins_at": (now_dt - timedelta(minutes=65 - 5 * i)).isoformat(), "close_value": str(20200.0 - 22.0 * i), "interpolated": False}
                for i in range(13)
            ]

            broker = _HermeticBroker(
                handlers={
                    "preview_scan": {"result": {"total_items": 1, "results": [{"ticker": "NVDA", "instrument_type": "EQUITY", "columns": {"Name": "NVIDIA Corp"}}]}},
                    "get_scans": {"scans": [{"id": "scan-saved-1", "name": "Momentum"}]},
                    "run_scan": {"result": {"total_items": 1, "results": [{"ticker": "AMD", "instrument_type": "EQUITY", "columns": {"Name": "Advanced Micro Devices"}}]}},
                    "get_popular_watchlists": {"results": []},
                    "get_watchlists": {"results": []},
                    "get_earnings_calendar": {"results": []},
                    "get_indexes": {
                        "results": [
                            {"symbol": "VIX", "id": "idx-vix"},
                            {"symbol": "SPX", "id": "idx-spx"},
                            {"symbol": "NDX", "id": "idx-ndx"},
                        ]
                    },
                    "get_index_quotes": {
                        "results": [
                            {"instrument_id": "idx-vix", "symbol": "VIX", "value": "21.2", "previous_close": "18.5"},
                            {"instrument_id": "idx-spx", "symbol": "SPX", "value": "5746.0", "previous_close": "5800.0"},
                            {"instrument_id": "idx-ndx", "symbol": "NDX", "value": "19936.0", "previous_close": "20200.0"},
                        ]
                    },
                    "get_index_historicals": {
                        "results": [
                            {"instrument_id": "idx-vix", "symbol": "VIX", "bars": vix_bars},
                            {"instrument_id": "idx-spx", "symbol": "SPX", "bars": spx_bars},
                            {"instrument_id": "idx-ndx", "symbol": "NDX", "bars": ndx_bars},
                        ]
                    },
                    "get_sec_filing_index": {
                        "filings": [
                            {"filing_id": "fil-10q-1", "form_type": "10-Q", "filing_date": now_dt.strftime("%Y-%m-%d"), "url": "https://sec.gov/10q"},
                            {"filing_id": "fil-8k-1", "form_type": "8-K", "filing_date": now_dt.strftime("%Y-%m-%d"), "url": "https://sec.gov/8k"},
                        ]
                    },
                    "get_sec_filing_facts": {
                        "facts": [
                            {"concept": "Revenues", "value": "14500000000", "end_date": "2026-09-30", "duration_days": 90},
                            {"concept": "Revenues", "value": "10000000000", "end_date": "2025-09-30", "duration_days": 90},
                            {"concept": "NetIncomeLoss", "value": "3200000000", "end_date": "2026-09-30", "duration_days": 90},
                        ]
                    },
                    "get_sec_filing": lambda a: (
                        {"sections": [{"id": "item_2_02", "title": "Item 2.02 Results of Operations"}]}
                        if not (a or {}).get("section")
                        else {"text": "Item 2.02 Results of Operations: Record data center GPU revenue accelerated 45% YoY with expanding operating margins."}
                    ),
                    "get_politician_trades": {"results": []},
                    "get_equity_technical_indicators": lambda a: {
                        "results": [
                            {
                                "symbol": "NVDA",
                                "value": 58.5 if (a or {}).get("type") == "rsi" else 3.40,
                                "macd": 1.25,
                                "signal": 0.90,
                                "histogram": 0.35,
                            }
                        ]
                    },
                }
            )
            ctrl = _make_controller(root, broker)

            # 1. UniverseWorker screen_definitions invariants + VIX velocity sensor fusion
            screens = screen_definitions()
            self.assertIn("intraday_momentum_options", screens)
            for _sc_name, sc_filters in screens.items():
                for f_item in sc_filters:
                    self.assertNotIn("symbol", json.dumps(f_item).lower())

            u_worker = UniverseWorker(root, broker=broker)
            u_summary = u_worker.cycle()
            self.assertIn(u_summary["status"], ("ok", "healthy", "partial", "degraded"))
            macro_idx = u_worker.store.get("macro_indices", {})
            self.assertTrue(macro_idx["vix_spike_alert"])
            self.assertGreater(float(macro_idx["vix_velocity_60m"]), 0.10)

            # Controller.compute_market_regime reacts to VIX velocity spike even though static VIX (21.2) < 26.5!
            regime = ctrl.compute_market_regime({})
            self.assertEqual(regime["regime"], "BEAR_DEFENSIVE")
            self.assertTrue(regime["vix_spike_alert"])

            # 2. OSINTWorker SEC XBRL Facts + 8-K Prose Extraction
            o_worker = OSINTWorker(root, broker=broker)
            o_worker.http = lambda *a, **kw: {}  # Hermetic offline HTTP stub
            o_worker.store.add_symbol("NVDA", "test", "NVIDIA Corp")
            o_worker.store.set("sec_directory", {"NVDA": {"cik": "0001045810", "title": "NVIDIA CORP"}})
            o_summary = o_worker.cycle()
            self.assertGreaterEqual(int(o_summary.get("sec_xbrl_facts") or 0), 1)
            self.assertGreaterEqual(int(o_summary.get("sec_prose_excerpts") or 0), 1)
            cats = o_worker.store.active_catalysts()
            self.assertTrue(any(c["kind"] == "sec_xbrl_facts" and float(c["direction"]) > 0 for c in cats))
            arts = o_worker.store.recent_articles(limit=10)
            self.assertTrue(any(a["source"] == "sec_edgar_mcp" and bool(a["symbols"]) for a in arts))

            # 3. QuantWorker MCP Technical Indicators -> Controller Bayesian Kelly Posterior
            q_worker = QuantWorker(root, broker=broker)
            base_day = datetime(2026, 9, 1, tzinfo=timezone.utc)
            q_worker.store.add_symbol("NVDA", "test", "NVIDIA Corp")
            q_worker.store.upsert_bars(
                [
                    {
                        "symbol": "NVDA",
                        "as_of": (base_day + timedelta(days=i)).strftime("%Y-%m-%d"),
                        "close": 100.0 + i * 0.6,
                        "open": 99.8 + i * 0.6,
                        "high": 101.0 + i * 0.6,
                        "low": 99.2 + i * 0.6,
                        "volume": 1000000.0,
                    }
                    for i in range(65)
                ]
            )
            q_worker.cycle()
            ti_calls = [t_args for tool_name, t_args in broker.calls if tool_name == "get_equity_technical_indicators"]
            self.assertGreaterEqual(len(ti_calls), 3)
            for t_args in ti_calls:
                self.assertNotIn("period", t_args)
                self.assertEqual(t_args.get("output"), "latest")

            p_bull = ctrl.compute_bayesian_kelly_posterior(
                "NVDA",
                0.58,
                [0.02, 0.05, 0.02],
                physics_map={"NVDA": {"rsi_14": 58.5, "macd_hist": 0.35}},
            )
            p_overbought = ctrl.compute_bayesian_kelly_posterior(
                "NVDA",
                0.58,
                [0.02, 0.05, 0.02],
                physics_map={"NVDA": {"rsi_14": 82.0, "macd_hist": -0.45}},
            )
            self.assertGreater(p_bull, p_overbought)

    # =========================================================================
    # HOMOGENEITY: OptionsRiskGuard Non-Dict Legs, Call Verticals & DST Time
    # =========================================================================
    def test_homogeneity_risk_guard_dataclass_legs_call_verticals_and_dst_time(self):
        from risk_guard import OptionsRiskGuard
        from options_strategies import parse_et_time_fraction

        # 1. DST-aware Eastern time conversion: Oct 7 is EDT (UTC-4), Nov 11 is EST (UTC-5)
        oct_hr = parse_et_time_fraction("2026-10-07T19:05:00Z")
        nov_hr = parse_et_time_fraction("2026-11-11T20:05:00Z")
        self.assertAlmostEqual(oct_hr, 15.0 + 5.0 / 60.0, places=3)
        self.assertAlmostEqual(nov_hr, 15.0 + 5.0 / 60.0, places=3)

        # 2. Non-dict SimpleNamespace leg objects must not raise AttributeError on .get()
        guard = OptionsRiskGuard(max_capital=2000.0, cash_balance=2000.0, max_debit_clamp=250.0)
        leg_obj = types.SimpleNamespace(side="buy", position_effect="open", option_type="call", strike_price=105.0)
        self.assertTrue(
            guard.validate_order({"symbol": "NVDA", "quantity": 1, "price": 1.80, "legs": [leg_obj]})
        )

        # 3. Call Vertical Spread collateral inference without explicit 'direction':
        # Bull Call Debit Spread (long 100C, short 105C -> k_short=105 > k_long=100) must lock debit ($180), NOT credit width ($320)!
        short_call_105 = types.SimpleNamespace(side="sell", position_effect="open", option_type="call", strike=105.0)
        long_call_100 = types.SimpleNamespace(side="buy", position_effect="open", option_type="call", strike=100.0)
        bull_call_order = {
            "ref_id": "bull-call-debit-1",
            "symbol": "NVDA",
            "quantity": 1,
            "price": 1.80,
            "legs": [long_call_100, short_call_105],
        }
        self.assertTrue(guard.lock_collateral_for_order(bull_call_order))
        self.assertAlmostEqual(guard.locked_cash, 180.0, places=2)

        # Bear Call Credit Spread (short 100C, long 105C -> k_short=100 < k_long=105) must lock max loss (width 5 - credit 1.80 = $320)!
        guard2 = OptionsRiskGuard(max_capital=2000.0, cash_balance=2000.0, max_debit_clamp=250.0)
        short_call_100 = types.SimpleNamespace(side="sell", position_effect="open", option_type="call", strike=100.0)
        long_call_105 = types.SimpleNamespace(side="buy", position_effect="open", option_type="call", strike=105.0)
        bear_call_order = {
            "ref_id": "bear-call-credit-1",
            "symbol": "NVDA",
            "quantity": 1,
            "price": 1.80,
            "legs": [short_call_100, long_call_105],
        }
        self.assertTrue(guard2.lock_collateral_for_order(bear_call_order))
        self.assertAlmostEqual(guard2.locked_cash, 320.0, places=2)


if __name__ == "__main__":
    unittest.main()
