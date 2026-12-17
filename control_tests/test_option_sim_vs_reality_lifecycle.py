"""
End-to-end hermetic verification suite for:
1. Immutable Pre-Trade Option Simulation Anchor (`option_sim_anchors`) & `'queued'` order POP preservation
2. Effective Trading-Session Time & Empirical-Bayes Posterior Drift Shrinkage (`compute_posterior_option_drift`)
3. `OptionsWorker` held-contract live drift conditioning & GPU/CPU research persistence
4. `Controller.monitor_options` Snell-Envelope Optimal Stopping:
   - `sim_peak_harvest` (green winner continuation edge negative + POP rollover)
   - `sim_runner_extension` (`1.18x` target boost when reality beats pre-trade cone)
   - `sim_divergence_stop` (early thesis-falsification stop before `-30%` mechanical SL)
5. Closed-Loop Bayesian-Ridge Simulator Calibrator (`fit_option_sim_calibrator` + `predict_calibrated_option_ev`)
   & Wide-Spread Negative-Pathwise-EV Trap Guard in `Controller.screen_entries`
6. Idempotent Historical Backfill (`backfill_option_sim_anchors`) with zero-Greek BS-delta spot recovery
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
from unittest.mock import patch

from trading_control.discovery_store import DiscoveryStore
from trading_control.ledger import Ledger
from trading_control.option_sim_tracker import (
    backfill_option_sim_anchors,
    close_option_anchor,
    compute_posterior_option_drift,
    effective_trading_hours_elapsed,
    ensure_option_sim_tables,
    evaluate_held_option_sim_vs_reality,
    fit_option_sim_calibrator,
    get_anchor_pretrade_pop,
    get_open_anchor_for_contract,
    implied_spot_from_bs_delta,
    persist_held_option_evaluation,
    predict_calibrated_option_ev,
    record_pretrade_option_anchor,
)
from trading_control.options_worker import OptionsWorker
from trading_control.service import Controller
from trading_control.types import utcnow


def _create_trading_memory_schema(mem_db: Path) -> None:
    mem_db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(mem_db))) as conn, conn:
        conn.executescript(
            """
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
            "review_equity_order": True,
            "place_equity_order": True,
            "review_option_order": True,
            "place_option_order": True,
            "cancel_option_order": True,
        }
        self.handlers = handlers or {}
        self.calls = []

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
        if tool == "place_option_order":
            return {"order": {"id": "opt-ord-1", "state": "queued"}}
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
    _create_trading_memory_schema(root / "database" / "trading_memory.db")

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
        "option_max_spread_pct": 0.08,
        "account_max_age_seconds": 60,
        "max_positions": 35,
        "pilot_risk_fraction": 0.01,
        "production_risk_fraction": 0.015,
        "absolute_risk_fraction": 0.02,
        "option_risk_fraction": 0.08,
        "aggregate_risk_fraction": 0.15,
        "issuer_fraction": 0.20,
        "theme_fraction": 0.40,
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
        "themes": {"AAPL": "tech", "NFLX": "media", "APLD": "ai", "PFE": "pharma"},
        "symbols": ["AAPL", "NFLX", "APLD", "PFE", "SPY", "QQQ"],
    }
    cfg_path = root / "trading_control" / "config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    DiscoveryStore(root / "database" / "discovery.db").set(
        "news_health", {"status": "healthy", "observed_at": utcnow()}
    )
    ctrl = Controller(root, broker=broker)
    ctrl.connect()
    # C08: connect() bootstraps missing options_breakout_v1 in 'shadow'; promote explicitly for live-entry test fixture
    from trading_control.service import promote_options_policy
    promote_options_policy(ctrl.ledger, ctrl.config, operator_authorized=True)
    return ctrl


class TestOptionSimVsRealityLifecycle(unittest.TestCase):
    def test_anchor_immutability_and_queued_order_pop_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cid = "cid-apld-18p"
            now_s = utcnow()
            exp_d = (datetime.now(timezone.utc).date() + timedelta(days=21)).isoformat()

            def _opt_quotes(_args):
                return {
                    "results": [
                        {
                            "quote": {
                                "instrument_id": cid,
                                "bid_price": "1.46",
                                "ask_price": "1.50",
                                "delta": "-0.48",
                                "gamma": "0.14",
                                "theta": "-0.03",
                                "vega": "0.04",
                                "implied_volatility": "0.62",
                                "updated_at": now_s,
                            }
                        }
                    ]
                }

            broker = _HermeticBroker(
                handlers={
                    "get_option_quotes": _opt_quotes,
                    "place_option_order": lambda _a: {"order": {"id": "ord-queued-777", "state": "queued"}},
                }
            )
            ctrl = _make_controller(root, broker)
            mem_db = root / "database" / "trading_memory.db"

            cand = {
                "contract_id": cid,
                "symbol": "APLD",
                "type": "put",
                "strike": 18.0,
                "strike_price": 18.0,
                "expiration": exp_d,
                "expiration_date": exp_d,
                "spot": 18.25,
                "bid": 1.46,
                "ask": 1.50,
                "iv": 0.62,
                "sim_iv_eff": 0.63,
                "sim_mu_eff": -0.18,
                "greeks": {"delta": -0.48, "gamma": 0.14, "theta": -0.03, "vega": 0.04, "iv": 0.62},
                "liquidity_qualified": True,
                "execution_eligible": True,
                "is_short_lived": True,
                "risk_guard_kelly_corridor": True,
                "long_maximum_loss_before_fees": 150.0,
                "historical_replay_profit_fraction": 0.58,
                "historical_replay_mean_pnl": 34.0,
                "gpu_mc_price": 1.62,
                "gpu_lsm_price": 1.64,
                "gpu_mc_pop": 0.642,
                "gpu_first_passage_tp_pop": 0.615,
                "gpu_stop_out_prob": 0.24,
                "gpu_optimal_tp_pct": 33.0,
                "gpu_pathwise_ev": 14.50,
                "gpu_mc_ev": 18.20,
                "gpu_mc_cvar99": -88.0,
                "gpu_priced_at": now_s,
                "sim_mc_fair_ev": 12.0,
            }
            ctrl.ledger.set(
                "option_discovery",
                {"observed_at": now_s, "execution_eligible": True, "candidates": [cand]},
            )
            account = {
                "complete": True,
                "exposure_complete": True,
                "option_level": "option_level_2",
                "observed_at": now_s,
                "equity": 3600.0,
                "cash": 2200.0,
                "buying_power": 2200.0,
                "unsettled_funds": 0.0,
                "unsettled_pending_bp_credit": 0.0,
                "sellable_equity_value": 1400.0,
                "real_liquidatable_assets": 3600.0,
                "options_continuation_padding": 1200.0,
                "hard_options_liquidation_cap": 2400.0,
                "positions": {},
                "option_positions": {},
                "quotes": {
                    "APLD": {
                        "symbol": "APLD",
                        "bid": 18.20,
                        "ask": 18.30,
                        "last_trade_price": 18.25,
                        "observed_at": now_s,
                        "received_at": now_s,
                        "source": "robinhood",
                        "synthetic": False,
                    }
                },
                "orders": [],
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "theme_exposure": {},
                "daily_loss": 0.0,
                "weekly_loss": 0.0,
                "drawdown": 0.0,
            }
            open_session = {
                "open": True,
                "is_open": True,
                "is_extended": False,
                "market_hours": "regular_hours",
                "session": datetime.now(timezone.utc).date().isoformat(),
                "mins_since_open": 60.0,
                "close": (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat(),
            }

            with patch("trading_control.service.market_session", return_value=open_session):
                proposals = ctrl.screen_entries(account)
            opt_props = [p for p in proposals if p.get("contract_id") or p.get("strategy") == "options_momentum_breakout"]
            self.assertEqual(len(opt_props), 1)
            self.assertEqual(opt_props[0]["result"]["state"], "queued")

            # Verify immutable anchor created with exact pre-trade metrics
            anchor = get_open_anchor_for_contract(mem_db, cid)
            self.assertIsNotNone(anchor)
            self.assertEqual(anchor["order_id"], "ord-queued-777")
            self.assertAlmostEqual(anchor["entry_spot"], 18.25, places=3)
            self.assertAlmostEqual(anchor["entry_mu_eff"], -0.18, places=4)
            self.assertAlmostEqual(anchor["pre_gpu_mc_pop"], 0.642, places=3)
            self.assertAlmostEqual(anchor["pre_gpu_pathwise_ev"], 14.50, places=2)

            # Simulate subsequent 2m option_research overwrite and duplicate anchor attempt
            mutated_cand = {**cand, "spot": 19.80, "gpu_mc_pop": 0.21, "gpu_pathwise_ev": -35.0, "sim_mu_eff": 0.15}
            record_pretrade_option_anchor(
                mem_db,
                contract_id=cid,
                symbol="APLD",
                option_type="put",
                strike=18.0,
                expiration_date=exp_d,
                quantity=1,
                limit_price=1.50,
                candidate=mutated_cand,
                order_id="ord-queued-777",
            )
            anchor_after = get_open_anchor_for_contract(mem_db, cid)
            self.assertAlmostEqual(anchor_after["entry_spot"], 18.25, places=3)
            self.assertAlmostEqual(anchor_after["pre_gpu_mc_pop"], 0.642, places=3)
            self.assertAlmostEqual(anchor_after["pre_gpu_pathwise_ev"], 14.50, places=2)

            # Verify options_trades recorded real pre-trade POP despite 'queued' initial broker state
            with closing(sqlite3.connect(str(mem_db))) as conn:
                ot_row = conn.execute(
                    "SELECT status, pop FROM options_trades WHERE order_id = 'ord-queued-777'"
                ).fetchone()
                self.assertIsNotNone(ot_row)
                self.assertEqual(ot_row[0], "queued")
                self.assertGreater(float(ot_row[1]), 0.625)
                self.assertNotAlmostEqual(float(ot_row[1]), 0.60, places=2)

                # Even if options_trades row were missing when reconcile_legacy_records runs, anchor_pop prevents 0.6 fallback
                conn.execute("DELETE FROM options_trades WHERE order_id = 'ord-queued-777'")
                conn.commit()

            ctrl.reconcile_legacy_records(
                [],
                [
                    {
                        "id": "ord-queued-777",
                        "chain_symbol": "APLD",
                        "state": "filled",
                        "price": "1.50",
                        "quantity": "1",
                        "direction": "debit",
                        "opening_strategy": "long_put",
                        "created_at": now_s,
                        "legs": [
                            {
                                "option_id": cid,
                                "side": "buy",
                                "position_effect": "open",
                                "expiration_date": exp_d,
                                "strike_price": "18.0",
                                "option_type": "put",
                                "executions": [{"price": "1.50"}],
                            }
                        ],
                    }
                ],
            )
            with closing(sqlite3.connect(str(mem_db))) as conn:
                rec_pop = conn.execute(
                    "SELECT pop, status FROM options_trades WHERE order_id = 'ord-queued-777'"
                ).fetchone()
                self.assertIsNotNone(rec_pop)
                self.assertEqual(rec_pop[1], "filled")
                self.assertAlmostEqual(float(rec_pop[0]), 0.642, places=3)

    def test_effective_trading_hours_and_empirical_bayes_drift_shrinkage(self):
        # 1. Overnight gap (15:45 ET Tue -> 09:45 ET Wed = 18h wall clock, but only 0.5h regular + 17.5h * 0.15 off-hours)
        t_entry = "2026-11-10T20:45:00+00:00"  # 15:45 EST
        t_next = datetime(2026, 11, 11, 14, 45, 0, tzinfo=timezone.utc)  # 09:45 EST
        wall_m, eff_h = effective_trading_hours_elapsed(t_entry, now_dt=t_next)
        self.assertAlmostEqual(wall_m, 1080.0, delta=1.0)
        self.assertAlmostEqual(eff_h, 0.5 + 17.5 * 0.15, places=2)
        self.assertLess(eff_h, 3.5)

        # 2. Adverse spot move on a Call shrinks stale +25% bullish headline drift downward
        anchor_call = {
            "entry_ts": "2026-11-11T14:45:00+00:00",  # 09:45 EST
            "entry_spot": 100.0,
            "entry_iv": 0.30,
            "entry_iv_eff": 0.30,
            "entry_mu_eff": 0.25,
            "option_type": "call",
        }
        now_intra = datetime(2026, 11, 11, 16, 45, 0, tzinfo=timezone.utc)  # 11:45 EST (2 trading hours later)
        adverse = compute_posterior_option_drift(
            anchor=anchor_call,
            current_spot=96.5,  # -3.5% drop against a 30%-IV call in 2 hours -> z_t << -2.0
            current_iv=0.32,
            live_prior_mu=0.25,
            option_type="call",
            now_dt=now_intra,
        )
        self.assertLess(adverse["directional_z"], -2.0)
        self.assertGreater(adverse["shrinkage_weight"], 0.45)
        self.assertLess(adverse["posterior_mu_eff"], 0.0)

        # 3. Favorable breakout move boosts posterior drift above baseline
        favorable = compute_posterior_option_drift(
            anchor=anchor_call,
            current_spot=103.5,  # +3.5% breakout in 2 hours
            current_iv=0.32,
            live_prior_mu=0.12,
            option_type="call",
            now_dt=now_intra,
        )
        self.assertGreater(favorable["directional_z"], 2.0)
        self.assertGreater(favorable["posterior_mu_eff"], 0.12)

    def test_options_worker_held_contract_posterior_drift_conditioning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            mem_db = root / "database" / "trading_memory.db"
            _create_trading_memory_schema(mem_db)

            cid = "cid-held-call"
            exp_d = (datetime.now(timezone.utc).date() + timedelta(days=14)).isoformat()
            entry_ts = (datetime.now(timezone.utc) - timedelta(minutes=45)).isoformat()
            record_pretrade_option_anchor(
                mem_db,
                contract_id=cid,
                symbol="AAPL",
                option_type="call",
                strike=200.0,
                expiration_date=exp_d,
                quantity=1,
                limit_price=3.50,
                candidate={"spot": 202.0, "iv": 0.28, "sim_mu_eff": 0.22, "greeks": {"delta": 0.55, "iv": 0.28}},
                entry_ts=entry_ts,
            )

            disc_cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "max_ranked_symbols": 100,
                "option_batch_underlyings": 4,
                "option_min_dte": 3,
                "option_max_dte": 45,
                "option_contracts_per_underlying": 4,
                "option_max_spread_fraction": 0.12,
                "option_min_open_interest": 10,
                "option_underlying_limit": 2,
            }
            ctrl_cfg = {"account_number": "YOUR_RH_ACCOUNT_ID", "quote_max_age_seconds": 300, "symbols": ["AAPL"]}
            (root / "trading_control" / "discovery_config.json").write_text(json.dumps(disc_cfg), encoding="utf-8")
            (root / "trading_control" / "config.json").write_text(json.dumps(ctrl_cfg), encoding="utf-8")

            now_s = utcnow()
            broker = _HermeticBroker(
                handlers={
                    "get_equity_quotes": lambda _a: {
                        "results": [
                            {
                                "quote": {
                                    "symbol": "AAPL",
                                    "state": "active",
                                    "has_traded": True,
                                    "bid_price": "195.90",
                                    "ask_price": "196.10",
                                    "last_trade_price": "196.00",  # -3% drop from $202 entry_spot!
                                    "venue_bid_time": now_s,
                                    "venue_ask_time": now_s,
                                    "updated_at": now_s,
                                }
                            }
                        ]
                    },
                    "get_option_chains": lambda _a: {
                        "chains": [{"id": "ch-aapl", "can_open_position": True, "expiration_dates": [exp_d]}]
                    },
                    "get_option_instruments": lambda _a: {
                        "instruments": [
                            {
                                "id": cid,
                                "chain_symbol": "AAPL",
                                "strike_price": "200.0",
                                "expiration_date": exp_d,
                                "type": "call",
                                "trade_value_multiplier": "100",
                                "state": "active",
                                "tradability": "tradable",
                            }
                        ]
                    },
                    "get_option_quotes": lambda _a: {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": cid,
                                    "bid_price": "1.95",
                                    "ask_price": "2.05",
                                    "delta": "0.38",
                                    "gamma": "0.04",
                                    "theta": "-0.06",
                                    "vega": "0.11",
                                    "implied_volatility": "0.30",
                                    "open_interest": 500,
                                    "volume": 120,
                                    "updated_at": now_s,
                                }
                            }
                        ]
                    },
                }
            )
            store = DiscoveryStore(root / "database" / "discovery.db")
            store.add_symbol("AAPL", "core", payload={"scanner": {"IV rank": 35.0}})
            ledger = Ledger(root / "database" / "control.db")
            ledger.set(
                "account",
                {
                    "equity": 3500.0,
                    "buying_power": 2000.0,
                    "cash": 2000.0,
                    "positions": {},
                    "option_positions": {
                        cid: {
                            "symbol": "AAPL",
                            "quantity": 1,
                            "average_premium": 3.50,
                            "mark_price": 2.00,
                            "bid": 1.95,
                            "ask": 2.05,
                            "strike_price": 200.0,
                            "expiration_date": exp_d,
                            "option_type": "call",
                            "iv": 0.30,
                            "delta": 0.38,
                        }
                    },
                    "quotes": {},
                },
            )
            worker = OptionsWorker(root, broker=broker)
            captured_specs = []

            class _FakePricer:
                def fit_iv_smile_manifold(self, _cands, risk_free_rate=0.045):
                    return {}

                def condition_parameters(self, base_mu=0.045, base_lambda=2.0, nlp_sentiment=0.0, ofi_norm=0.0):
                    return (0.20, 2.0, 0.0)  # Unshrunk prior is +20%/yr bullish

                def price_contracts_batched(self, specs, **_kw):
                    captured_specs.extend(specs)
                    return [
                        {
                            "mc_price": 1.98,
                            "lsm_price": 2.01,
                            "early_exercise_premium": 0.03,
                            "first_passage_tp_pop": 0.24,
                            "mc_pop": 0.26,
                            "stop_out_prob": 0.68,
                            "optimal_tp_pct": 28.0,
                            "pathwise_ev_dollars": -11.5,
                            "cvar_99": -95.0,
                            "vanna": 0.01,
                            "charm": -0.01,
                            "vomma": 0.0001,
                            "device": "fake_cuda",
                        }
                        for _ in specs
                    ]

            class _FakeRiskGuard:
                def __init__(self, **_kw):
                    self.daily_realized_pnl = 0.0
                    self.is_halted = False
                    self.halt_reason = ""

                def check_circuit_breakers(self):
                    return (False, "")

            fake_gpu_mod = types.ModuleType("gpu_options_pricer")
            fake_gpu_mod.GPUOptionsPricer = _FakePricer
            fake_rg_mod = types.ModuleType("risk_guard")
            fake_rg_mod.OptionsRiskGuard = _FakeRiskGuard

            with patch.dict(sys.modules, {"gpu_options_pricer": fake_gpu_mod, "risk_guard": fake_rg_mod}), patch(
                "trading_control.calendar.market_session",
                return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"},
            ):
                health = worker.cycle()

            self.assertEqual(health["gpu_enriched"], 1)
            self.assertEqual(len(captured_specs), 1)
            # Prior was +0.20, but -3% spot drop vs anchor must shrink mu_eff strongly downward!
            self.assertLess(captured_specs[0]["mu_eff"], 0.05)

            with store.connect() as dconn:
                raw_pl = dconn.execute("SELECT payload FROM option_research WHERE contract_id = ?", (cid,)).fetchone()[0]
                saved = json.loads(raw_pl)
                self.assertIn("sim_mu_eff", saved)
                self.assertIn("sim_mc_fair_ev", saved)
                self.assertLess(saved["sim_directional_z"], -1.0)

    def test_monitor_options_optimal_stopping_peak_harvest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cid = "cid-green-harvest"
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=10)).isoformat()

            broker = _HermeticBroker(
                handlers={
                    "get_option_quotes": lambda _a: {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": cid,
                                    "bid_price": "1.72",  # +14.7% (+$22 gain on $1.50 entry, below static +35% TP)
                                    "ask_price": "1.75",
                                    "delta": "0.42",
                                    "gamma": "0.03",
                                    "theta": "-0.08",
                                    "vega": "0.05",
                                    "implied_volatility": "0.40",
                                    "updated_at": now_s,
                                }
                            }
                        ]
                    },
                    "place_option_order": lambda _a: {"order": {"id": "ord-harvest-close", "state": "filled"}},
                }
            )
            ctrl = _make_controller(root, broker)
            ctrl._sim_anchors_bootstrapped = True
            mem_db = root / "database" / "trading_memory.db"

            # Anchor opened 90m ago with strong initial POP = 0.56 at spot $100
            record_pretrade_option_anchor(
                mem_db,
                contract_id=cid,
                symbol="PFE",
                option_type="call",
                strike=30.0,
                expiration_date=exp_d,
                quantity=1,
                limit_price=1.50,
                candidate={
                    "spot": 30.20,
                    "iv": 0.42,
                    "sim_mu_eff": 0.22,
                    "gpu_mc_pop": 0.56,
                    "gpu_first_passage_tp_pop": 0.56,
                    "gpu_pathwise_ev": 18.0,
                },
                entry_ts=(now_dt - timedelta(minutes=90)).isoformat(),
            )
            # Prior trajectory 15m ago had live_pop=0.52, directional_z=0.95 (now rolling over!)
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute(
                    """
                    INSERT INTO option_sim_trajectories (
                        contract_id, observed_at, elapsed_minutes, spot, bid, ask, mid_mark,
                        directional_z, live_pop, live_pathwise_ev, recommended_action
                    ) VALUES (?, ?, 75.0, 30.65, 1.80, 1.84, 1.82, 0.95, 0.52, 9.0, 'hold')
                    """,
                    (cid, (now_dt - timedelta(minutes=15)).isoformat()),
                )

            # Latest GPU research shows fair price stalled below bid ($1.58 < $1.72 bid) and negative forward pathwise EV
            ctrl.ledger.set(
                "option_discovery",
                {
                    "observed_at": now_s,
                    "candidates": [
                        {
                            "contract_id": cid,
                            "symbol": "PFE",
                            "spot": 30.10,
                            "ask": 1.76,
                            "iv": 0.40,
                            "sim_mu_eff": -0.05,
                            "gpu_mc_price": 1.58,
                            "gpu_mc_pop": 0.28,
                            "gpu_first_passage_tp_pop": 0.26,
                            "gpu_pathwise_ev": -12.0,
                            "gpu_mc_cvar99": -95.0,
                        }
                    ],
                },
            )

            account = {
                "complete": True,
                "exposure_complete": True,
                "observed_at": now_s,
                "equity": 3500.0,
                "cash": 2000.0,
                "buying_power": 2000.0,
                "positions": {},
                "option_positions": {
                    cid: {
                        "symbol": "PFE",
                        "side": "long",
                        "quantity": 1,
                        "average_premium": 1.50,
                        "expiration_date": exp_d,
                        "option_type": "call",
                        "strike_price": 30.0,
                        "is_overnight_exempt": True,
                    }
                },
                "quotes": {"PFE": {"bid": 30.08, "ask": 30.12, "last_trade_price": 30.10}},
                "orders": [],
            }
            session = {
                "is_open": True,
                "is_extended": False,
                "market_hours": "regular_hours",
                "session": now_dt.date().isoformat(),
                "open_time": (now_dt - timedelta(hours=2)).isoformat(),
                "close": (now_dt + timedelta(hours=3)).isoformat(),
            }

            exits = ctrl.monitor_options(account, session)
            self.assertEqual(len(exits), 1)
            self.assertEqual(exits[0]["reason"], "profit")
            self.assertEqual(exits[0]["sim_action"], "sim_peak_harvest")

            # C06/C07/L06: monitor_options records flat_ts without prematurely closing anchor before broker fill reconciliation
            pre_rec = get_open_anchor_for_contract(mem_db, cid)
            self.assertIsNotNone(pre_rec)
            self.assertIsNotNone(pre_rec.get("flat_ts"))

            # Reconcile authoritative broker open + close executions -> closes anchor with exact FIFO PnL (+$22.00) & updates calibration
            open_ts = (now_dt - timedelta(minutes=90)).isoformat()
            ctrl.reconcile_legacy_records(
                [],
                [
                    {
                        "id": "ord-harvest-open",
                        "chain_symbol": "PFE",
                        "state": "filled",
                        "direction": "debit",
                        "price": "1.50",
                        "quantity": "1",
                        "created_at": open_ts,
                        "updated_at": open_ts,
                        "legs": [{
                            "option_id": cid, "option_type": "call", "strike_price": "30.0",
                            "expiration_date": exp_d, "side": "buy", "position_effect": "open",
                            "ratio_quantity": 1,
                            "executions": [{"id": "exec-h-open-1", "price": "1.50", "quantity": "1", "timestamp": open_ts}],
                        }],
                    },
                    {
                        "id": "ord-harvest-close",
                        "chain_symbol": "PFE",
                        "state": "filled",
                        "direction": "credit",
                        "price": "1.72",
                        "quantity": "1",
                        "created_at": now_s,
                        "updated_at": now_s,
                        "legs": [{
                            "option_id": cid, "option_type": "call", "strike_price": "30.0",
                            "expiration_date": exp_d, "side": "sell", "position_effect": "close",
                            "ratio_quantity": 1,
                            "executions": [{"id": "exec-h-close-1", "price": "1.72", "quantity": "1", "timestamp": now_s}],
                        }],
                    },
                ],
                option_positions={},
            )
            self.assertIsNone(get_open_anchor_for_contract(mem_db, cid))
            with closing(sqlite3.connect(str(mem_db))) as conn:
                closed_row = conn.execute(
                    "SELECT status, exit_reason, realized_pnl FROM option_sim_anchors WHERE contract_id = ?",
                    (cid,),
                ).fetchone()
                self.assertEqual(closed_row[0], "closed")
                self.assertAlmostEqual(float(closed_row[2]), 22.0, places=2)
            self.assertIsNotNone(ctrl.ledger.get("option_sim_calibration"))

    def test_monitor_options_runner_extension_when_beating_sim_cone(self):
        # Verify evaluate_held_option_sim_vs_reality + monitor_options extends TP by 1.18x instead of exiting at +39%
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cid = "cid-runner-call"
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=14)).isoformat()

            # Base target for >7 DTE is 35% * (38/35) = +38.0% ($1.38 on $1.00 entry).
            # At bid=$1.40 (+40.0%), WITHOUT runner extension it would exit immediately; WITH 1.18x extension (44.84% -> $1.45), it holds!
            broker = _HermeticBroker(
                handlers={
                    "get_option_quotes": lambda _a: {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": cid,
                                    "bid_price": "1.40",
                                    "ask_price": "1.42",
                                    "delta": "0.66",
                                    "gamma": "0.08",
                                    "theta": "-0.03",
                                    "vega": "0.06",
                                    "implied_volatility": "0.35",
                                    "updated_at": now_s,
                                }
                            }
                        ]
                    }
                }
            )
            ctrl = _make_controller(root, broker)
            ctrl._sim_anchors_bootstrapped = True
            mem_db = root / "database" / "trading_memory.db"

            record_pretrade_option_anchor(
                mem_db,
                contract_id=cid,
                symbol="AAPL",
                option_type="call",
                strike=200.0,
                expiration_date=exp_d,
                quantity=1,
                limit_price=1.00,
                candidate={
                    "spot": 198.0,
                    "iv": 0.32,
                    "sim_mu_eff": 0.08,
                    "gpu_mc_pop": 0.50,
                    "gpu_first_passage_tp_pop": 0.50,
                },
                entry_ts=(now_dt - timedelta(minutes=45)).isoformat(),
            )
            ctrl.ledger.set(
                "option_discovery",
                {
                    "observed_at": now_s,
                    "candidates": [
                        {
                            "contract_id": cid,
                            "symbol": "AAPL",
                            "spot": 204.5,  # Strong +3.3% breakout above cone -> directional_z >> +1.5
                            "ask": 1.42,
                            "iv": 0.35,
                            "sim_mu_eff": 0.30,
                            "gpu_mc_price": 1.56,
                            "gpu_mc_pop": 0.72,
                            "gpu_first_passage_tp_pop": 0.70,
                            "gpu_pathwise_ev": 22.0,
                            "gpu_mc_cvar99": -40.0,
                        }
                    ],
                },
            )
            account = {
                "equity": 3500.0,
                "cash": 2000.0,
                "buying_power": 2000.0,
                "positions": {},
                "option_positions": {
                    cid: {
                        "symbol": "AAPL",
                        "side": "long",
                        "quantity": 1,
                        "average_premium": 1.00,
                        "expiration_date": exp_d,
                        "option_type": "call",
                        "strike_price": 200.0,
                    }
                },
                "quotes": {"AAPL": {"bid": 204.45, "ask": 204.55, "last_trade_price": 204.50}},
                "orders": [],
            }
            session = {
                "is_open": True,
                "is_extended": False,
                "market_hours": "regular_hours",
                "session": now_dt.date().isoformat(),
                "open_time": (now_dt - timedelta(hours=2)).isoformat(),
                "close": (now_dt + timedelta(hours=3)).isoformat(),
            }

            exits = ctrl.monitor_options(account, session)
            self.assertEqual(exits, [])
            mon = ctrl.ledger.get("held_option_sim_monitor")
            self.assertEqual(mon["contracts"][cid]["recommended_action"], "sim_runner_extension")

    def test_monitor_options_early_thesis_divergence_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cid = "cid-div-stop"
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=12)).isoformat()

            # Entry $2.00, current bid $1.68 (-16%, well before -30% mechanical stop at $1.40)
            broker = _HermeticBroker(
                handlers={
                    "get_option_quotes": lambda _a: {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": cid,
                                    "bid_price": "1.68",
                                    "ask_price": "1.72",
                                    "delta": "-0.34",
                                    "gamma": "0.03",
                                    "theta": "-0.06",
                                    "vega": "0.07",
                                    "implied_volatility": "0.38",
                                    "updated_at": now_s,
                                }
                            }
                        ]
                    },
                    "place_option_order": lambda _a: {"order": {"id": "ord-div-stop", "state": "filled"}},
                }
            )
            ctrl = _make_controller(root, broker)
            ctrl._sim_anchors_bootstrapped = True
            mem_db = root / "database" / "trading_memory.db"

            # Put opened 35m ago at spot=$65.00 expecting bearish drift (-0.22); spot rallied sharply to $67.80 (+4.3% against Put!)
            record_pretrade_option_anchor(
                mem_db,
                contract_id=cid,
                symbol="NFLX",
                option_type="put",
                strike=65.0,
                expiration_date=exp_d,
                quantity=1,
                limit_price=2.00,
                candidate={
                    "spot": 65.00,
                    "iv": 0.38,
                    "sim_mu_eff": -0.22,
                    "gpu_mc_pop": 0.48,
                    "gpu_first_passage_tp_pop": 0.45,
                },
                entry_ts=(now_dt - timedelta(minutes=35)).isoformat(),
            )
            ctrl.ledger.set(
                "option_discovery",
                {
                    "observed_at": now_s,
                    "candidates": [
                        {
                            "contract_id": cid,
                            "symbol": "NFLX",
                            "spot": 67.80,
                            "ask": 1.72,
                            "iv": 0.38,
                            "sim_mu_eff": 0.15,
                            "gpu_mc_price": 1.50,
                            "gpu_mc_pop": 0.16,
                            "gpu_first_passage_tp_pop": 0.15,
                            "gpu_stop_out_prob": 0.82,
                            "gpu_pathwise_ev": -22.0,
                            "gpu_mc_cvar99": -125.0,
                        }
                    ],
                },
            )
            account = {
                "complete": True,
                "exposure_complete": True,
                "observed_at": now_s,
                "equity": 3500.0,
                "cash": 2000.0,
                "buying_power": 2000.0,
                "positions": {},
                "option_positions": {
                    cid: {
                        "symbol": "NFLX",
                        "side": "long",
                        "quantity": 1,
                        "average_premium": 2.00,
                        "expiration_date": exp_d,
                        "option_type": "put",
                        "strike_price": 65.0,
                    }
                },
                "quotes": {"NFLX": {"bid": 67.75, "ask": 67.85, "last_trade_price": 67.80}},
                "orders": [],
            }
            session = {
                "is_open": True,
                "is_extended": False,
                "market_hours": "regular_hours",
                "session": now_dt.date().isoformat(),
                "open_time": (now_dt - timedelta(hours=2)).isoformat(),
                "close": (now_dt + timedelta(hours=3)).isoformat(),
            }

            exits = ctrl.monitor_options(account, session)
            self.assertEqual(len(exits), 1)
            self.assertEqual(exits[0]["reason"], "sim_divergence_stop")
            self.assertEqual(exits[0]["sim_action"], "sim_divergence_stop")
            self.assertEqual(exits[0]["result"]["state"], "filled")
            # C06/C07: monitor_options stamps flat_ts; anchor closes upon authoritative broker fill reconciliation
            pre_rec = get_open_anchor_for_contract(mem_db, cid)
            self.assertIsNotNone(pre_rec)
            self.assertIsNotNone(pre_rec.get("flat_ts"))
            open_ts = (now_dt - timedelta(minutes=35)).isoformat()
            ctrl.reconcile_legacy_records(
                [],
                [
                    {
                        "id": "ord-div-open",
                        "chain_symbol": "NFLX",
                        "state": "filled",
                        "direction": "debit",
                        "price": "2.00",
                        "quantity": "1",
                        "created_at": open_ts,
                        "updated_at": open_ts,
                        "legs": [{
                            "option_id": cid, "option_type": "put", "strike_price": "65.0",
                            "expiration_date": exp_d, "side": "buy", "position_effect": "open",
                            "ratio_quantity": 1,
                            "executions": [{"id": "exec-d-open-1", "price": "2.00", "quantity": "1", "timestamp": open_ts}],
                        }],
                    },
                    {
                        "id": "ord-div-stop",
                        "chain_symbol": "NFLX",
                        "state": "filled",
                        "direction": "credit",
                        "price": "1.70",
                        "quantity": "1",
                        "created_at": now_s,
                        "updated_at": now_s,
                        "legs": [{
                            "option_id": cid, "option_type": "put", "strike_price": "65.0",
                            "expiration_date": exp_d, "side": "sell", "position_effect": "close",
                            "ratio_quantity": 1,
                            "executions": [{"id": "exec-d-close-1", "price": "1.70", "quantity": "1", "timestamp": now_s}],
                        }],
                    },
                ],
                option_positions={},
            )
            self.assertIsNone(get_open_anchor_for_contract(mem_db, cid))

    def test_bayesian_ridge_calibrator_and_wide_spread_negative_pathwise_guard(self):
        # 1. Fit calibrator on closed anchors where high historical_replay_mean_pnl + negative gpu_pathwise_ev lost money,
        # while modest replay + positive gpu_pathwise_ev won money.
        closed = []
        for i in range(8):
            d1 = 10 + 2 * i
            d2 = 11 + 2 * i
            closed.append(
                {
                    "entry_ts": f"2026-11-{d1:02d}T15:00:00+00:00",
                    "exit_ts": f"2026-11-{d1:02d}T17:00:00+00:00",
                    "quantity": 1,
                    "entry_bid": 2.15,
                    "entry_ask": 2.30,
                    "pre_hist_mean_pnl": 95.0,
                    "pre_mc_fair_ev": -12.0,
                    "pre_gpu_pathwise_ev": -18.0,
                    "mfe_pct": 2.0,
                    "realized_pnl": -55.0,
                }
            )
            closed.append(
                {
                    "entry_ts": f"2026-11-{d2:02d}T15:00:00+00:00",
                    "exit_ts": f"2026-11-{d2:02d}T17:00:00+00:00",
                    "quantity": 1,
                    "entry_bid": 1.38,
                    "entry_ask": 1.42,
                    "pre_hist_mean_pnl": 24.0,
                    "pre_mc_fair_ev": 14.0,
                    "pre_gpu_pathwise_ev": 16.0,
                    "mfe_pct": 18.0,
                    "realized_pnl": 22.0,
                }
            )
        cal = fit_option_sim_calibrator(closed)
        self.assertEqual(cal["sample_count"], 16)
        # Posterior weight on hist_mean_pnl must shrink below prior 0.30, while gpu_pathwise_ev + mc_fair_ev dominate!
        self.assertLess(cal["weights"]["hist_mean_pnl"], 0.25)
        self.assertGreater(cal["weights"]["gpu_pathwise_ev"] + cal["weights"]["mc_fair_ev"], 0.75)

        trap_cand = {
            "bid": 2.15,
            "ask": 2.30,
            "historical_replay_mean_pnl": 90.0,
            "gpu_mc_price": 2.18,
            "gpu_pathwise_ev": -18.0,
        }
        good_cand = {
            "bid": 1.38,
            "ask": 1.42,
            "historical_replay_mean_pnl": 28.0,
            "gpu_mc_price": 1.54,
            "gpu_pathwise_ev": 14.0,
        }
        trap_ev = predict_calibrated_option_ev(trap_cand, cal)
        good_ev = predict_calibrated_option_ev(good_cand, cal)
        self.assertGreater(good_ev, trap_ev)
        self.assertLess(trap_ev, 5.0)

        # 2. Verify Controller.screen_entries rejects wide-spread (>5.5%) deeply negative pathwise EV (<=-$14) non-catalyst trap
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cid_trap = "cid-wide-trap"
            now_s = utcnow()
            exp_d = (datetime.now(timezone.utc).date() + timedelta(days=20)).isoformat()
            broker = _HermeticBroker(
                handlers={
                    "get_option_quotes": lambda _a: {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": cid_trap,
                                    "bid_price": "2.15",
                                    "ask_price": "2.30",  # 6.74% spread (> 5.5%)
                                    "delta": "-0.45",
                                    "implied_volatility": "0.45",
                                    "updated_at": now_s,
                                }
                            }
                        ]
                    }
                }
            )
            ctrl = _make_controller(root, broker)
            ctrl.ledger.set("option_sim_calibration", cal)
            ctrl.ledger.set(
                "option_discovery",
                {
                    "observed_at": now_s,
                    "execution_eligible": True,
                    "candidates": [
                        {
                            "contract_id": cid_trap,
                            "symbol": "NFLX",
                            "type": "put",
                            "strike": 65.0,
                            "strike_price": 65.0,
                            "expiration": exp_d,
                            "expiration_date": exp_d,
                            "spot": 66.0,
                            "bid": 2.15,
                            "ask": 2.30,
                            "iv": 0.45,
                            "greeks": {"delta": -0.45, "iv": 0.45},
                            "liquidity_qualified": True,
                            "execution_eligible": True,
                            "risk_guard_kelly_corridor": True,
                            "long_maximum_loss_before_fees": 230.0,
                            "historical_replay_profit_fraction": 0.56,
                            "historical_replay_mean_pnl": 90.0,
                            "gpu_mc_price": 2.18,
                            "gpu_mc_pop": 0.52,
                            "gpu_pathwise_ev": -18.0,
                        }
                    ],
                },
            )
            account = {
                "complete": True,
                "exposure_complete": True,
                "option_level": "option_level_2",
                "observed_at": now_s,
                "equity": 3600.0,
                "cash": 2200.0,
                "buying_power": 2200.0,
                "unsettled_funds": 0.0,
                "unsettled_pending_bp_credit": 0.0,
                "sellable_equity_value": 1400.0,
                "real_liquidatable_assets": 3600.0,
                "options_continuation_padding": 1200.0,
                "hard_options_liquidation_cap": 2400.0,
                "positions": {},
                "option_positions": {},
                "quotes": {
                    "NFLX": {
                        "symbol": "NFLX",
                        "bid": 65.95,
                        "ask": 66.05,
                        "last_trade_price": 66.0,
                        "observed_at": now_s,
                        "received_at": now_s,
                        "source": "robinhood",
                        "synthetic": False,
                    }
                },
                "orders": [],
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "theme_exposure": {},
                "daily_loss": 0.0,
                "weekly_loss": 0.0,
                "drawdown": 0.0,
            }
            open_session = {
                "open": True,
                "is_open": True,
                "is_extended": False,
                "market_hours": "regular_hours",
                "session": datetime.now(timezone.utc).date().isoformat(),
                "mins_since_open": 60.0,
                "close": (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat(),
            }
            with patch("trading_control.service.market_session", return_value=open_session):
                proposals = ctrl.screen_entries(account)
            self.assertEqual(
                [p for p in proposals if p.get("contract_id") or p.get("strategy") == "options_momentum_breakout"],
                [],
            )

    def test_backfill_option_sim_anchors_idempotency_and_zero_greek_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_db = root / "database" / "trading_memory.db"
            ctrl_db = root / "database" / "control.db"
            disc_db = root / "database" / "discovery.db"
            _create_trading_memory_schema(mem_db)
            ledger = Ledger(ctrl_db)
            store = DiscoveryStore(disc_db)

            exp_open = "2026-12-18"
            exp_closed = "2026-12-04"
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                # 1 open trade (with live options_positions high_watermark) + 1 closed trade (with delta=0.0, iv=0.0 fallback test!)
                conn.execute(
                    """
                    INSERT INTO options_trades (
                        order_id, ref_id, symbol, strategy, option_type, strike, expiration_date,
                        side, position_effect, quantity, limit_price, fill_price, direction,
                        premium_total, collateral_locked, pop, delta, iv, status, created_at, closed_at, realized_pnl
                    ) VALUES
                    ('ord-open-1', 'ref-open-1', 'O', 'options_momentum_breakout', 'put', 60.0, ?, 'buy', 'open', 1, 1.65, 1.65, 'debit', -165.0, 165.0, 0.60, -0.52, 0.24, 'filled', '2026-11-11T15:00:00+00:00', NULL, 0.0),
                    ('ord-cls-open', 'ref-cls-1', 'APLD', 'options_momentum_breakout', 'put', 18.0, ?, 'buy', 'open', 1, 1.40, 1.40, 'debit', -140.0, 140.0, 0.62, 0.0, 0.0, 'filled', '2026-11-10T15:00:00+00:00', '2026-11-10T18:00:00+00:00', 0.0),
                    ('ord-cls-exit', 'ref-cls-exit', 'APLD', 'protection_profit', 'put', 18.0, ?, 'sell', 'close', 1, 1.59, 1.59, 'credit', 159.0, 0.0, 1.0, 0.0, 0.0, 'filled', '2026-11-10T18:00:00+00:00', '2026-11-10T18:00:00+00:00', 19.0)
                    """,
                    (exp_open, exp_closed, exp_closed),
                )
                conn.execute(
                    """
                    INSERT INTO options_positions (
                        instrument_id, symbol, strategy, option_type, strike, expiration_date,
                        side, quantity, average_open_price, current_mark, unrealized_pnl, unrealized_pnl_pct,
                        collateral_locked, high_watermark, stop_loss, take_profit, created_at, updated_at, delta
                    ) VALUES ('cid-o-60p', 'O', 'level2_option', 'put', 60.0, ?, 'buy', 1, 1.65, 1.72, 7.0, 4.24, 165.0, 1.81, 1.16, 2.23, '2026-11-11T15:00:00+00:00', '2026-11-11T16:00:00+00:00', -0.52)
                    """,
                    (exp_open,),
                )

            res1 = backfill_option_sim_anchors(
                mem_db, control_db_path=ctrl_db, discovery_db_path=disc_db, ledger=ledger
            )
            self.assertEqual(res1["inserted_open"], 1)
            self.assertEqual(res1["inserted_closed"], 1)
            self.assertEqual(res1["closed_synced"], 1)

            # Verify open anchor synced HWM -> MFE% and closed anchor recovered valid spot near $18 despite 0.0 delta/iv
            open_a = get_open_anchor_for_contract(mem_db, "cid-o-60p")
            self.assertIsNotNone(open_a)
            self.assertAlmostEqual(open_a["peak_mark"], 1.81, places=2)
            self.assertGreater(open_a["mfe_pct"], 9.0)

            with closing(sqlite3.connect(str(mem_db))) as conn:
                cls_a = conn.execute(
                    "SELECT status, realized_pnl, entry_spot, entry_delta, entry_iv FROM option_sim_anchors WHERE order_id = 'ord-cls-open'"
                ).fetchone()
                self.assertEqual(cls_a[0], "closed")
                self.assertAlmostEqual(float(cls_a[1]), 19.0, places=2)
                self.assertTrue(14.0 <= float(cls_a[2]) <= 22.0)
                self.assertLess(float(cls_a[3]), -0.40)
                self.assertGreater(float(cls_a[4]), 0.20)

            # Second run must be 100% idempotent (no duplicate anchors)
            res2 = backfill_option_sim_anchors(
                mem_db, control_db_path=ctrl_db, discovery_db_path=disc_db, ledger=ledger
            )
            with closing(sqlite3.connect(str(mem_db))) as conn:
                total_anchors = conn.execute("SELECT COUNT(*) FROM option_sim_anchors").fetchone()[0]
                self.assertEqual(total_anchors, 2)

    def test_real_cuda_gpu_options_worker_shrinks_adverse_held_contract(self):
        try:
            import torch  # noqa: F401
            if not isinstance(getattr(torch, "__version__", None), str):
                self.skipTest("PyTorch/CUDA mocked in this venv")
        except ImportError:
            self.skipTest("PyTorch/CUDA not installed in this venv")

        repo_root = Path(__file__).resolve().parent.parent
        camp_dir = str(repo_root / "Options_Trading_Campaign")
        if camp_dir not in sys.path:
            sys.path.insert(0, camp_dir)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            mem_db = root / "database" / "trading_memory.db"
            _create_trading_memory_schema(mem_db)

            cid_held = "cid-cuda-held"
            cid_unheld = "cid-cuda-unheld"
            exp_d = (datetime.now(timezone.utc).date() + timedelta(days=14)).isoformat()
            record_pretrade_option_anchor(
                mem_db,
                contract_id=cid_held,
                symbol="AAPL",
                option_type="call",
                strike=200.0,
                expiration_date=exp_d,
                quantity=1,
                limit_price=3.60,
                candidate={"spot": 203.0, "iv": 0.30, "sim_mu_eff": 0.20, "greeks": {"delta": 0.56, "iv": 0.30}},
                entry_ts=(datetime.now(timezone.utc) - timedelta(minutes=60)).isoformat(),
            )
            disc_cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "max_ranked_symbols": 100,
                "option_batch_underlyings": 4,
                "option_min_dte": 3,
                "option_max_dte": 45,
                "option_contracts_per_underlying": 4,
                "option_max_spread_fraction": 0.12,
                "option_min_open_interest": 10,
                "option_underlying_limit": 2,
            }
            ctrl_cfg = {"account_number": "YOUR_RH_ACCOUNT_ID", "quote_max_age_seconds": 300, "symbols": ["AAPL"]}
            (root / "trading_control" / "discovery_config.json").write_text(json.dumps(disc_cfg), encoding="utf-8")
            (root / "trading_control" / "config.json").write_text(json.dumps(ctrl_cfg), encoding="utf-8")

            now_s = utcnow()
            broker = _HermeticBroker(
                handlers={
                    "get_equity_quotes": lambda _a: {
                        "results": [
                            {
                                "quote": {
                                    "symbol": "AAPL",
                                    "state": "active",
                                    "has_traded": True,
                                    "bid_price": "195.95",
                                    "ask_price": "196.05",
                                    "last_trade_price": "196.00",
                                    "venue_bid_time": now_s,
                                    "venue_ask_time": now_s,
                                    "updated_at": now_s,
                                }
                            }
                        ]
                    },
                    "get_option_chains": lambda _a: {
                        "chains": [{"id": "ch-aapl", "can_open_position": True, "expiration_dates": [exp_d]}]
                    },
                    "get_option_instruments": lambda _a: {
                        "instruments": [
                            {
                                "id": cid_held,
                                "chain_symbol": "AAPL",
                                "strike_price": "200.0",
                                "expiration_date": exp_d,
                                "type": "call",
                                "trade_value_multiplier": "100",
                                "state": "active",
                                "tradability": "tradable",
                            },
                            {
                                "id": cid_unheld,
                                "chain_symbol": "AAPL",
                                "strike_price": "200.0",
                                "expiration_date": exp_d,
                                "type": "call",
                                "trade_value_multiplier": "100",
                                "state": "active",
                                "tradability": "tradable",
                            },
                        ]
                    },
                    "get_option_quotes": lambda _a: {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": c_i,
                                    "bid_price": "2.00",
                                    "ask_price": "2.06",
                                    "delta": "0.39",
                                    "gamma": "0.04",
                                    "theta": "-0.06",
                                    "vega": "0.11",
                                    "implied_volatility": "0.30",
                                    "open_interest": 600,
                                    "volume": 200,
                                    "updated_at": now_s,
                                }
                            }
                            for c_i in (cid_held, cid_unheld)
                        ]
                    },
                }
            )
            store = DiscoveryStore(root / "database" / "discovery.db")
            store.add_symbol("AAPL", "core", payload={"scanner": {"IV rank": 35.0}})
            ledger = Ledger(root / "database" / "control.db")
            ledger.set(
                "account",
                {
                    "equity": 3500.0,
                    "buying_power": 2000.0,
                    "cash": 2000.0,
                    "positions": {},
                    "option_positions": {
                        cid_held: {
                            "symbol": "AAPL",
                            "quantity": 1,
                            "average_premium": 3.60,
                            "mark_price": 2.03,
                            "bid": 2.00,
                            "ask": 2.06,
                            "strike_price": 200.0,
                            "expiration_date": exp_d,
                            "option_type": "call",
                            "iv": 0.30,
                            "delta": 0.39,
                        }
                    },
                    "quotes": {},
                },
            )
            worker = OptionsWorker(root, broker=broker)
            with patch(
                "trading_control.calendar.market_session",
                return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"},
            ):
                health = worker.cycle()

            self.assertEqual(health["gpu_enriched"], 2)
            with store.connect() as dconn:
                p_held = json.loads(
                    dconn.execute("SELECT payload FROM option_research WHERE contract_id = ?", (cid_held,)).fetchone()[0]
                )
                p_unheld = json.loads(
                    dconn.execute("SELECT payload FROM option_research WHERE contract_id = ?", (cid_unheld,)).fetchone()[0]
                )
                # Identical contract specs, EXCEPT cid_held suffered a -3.45% spot drop since entry -> shrunk drift & lower CUDA POP!
                self.assertLess(p_held["sim_mu_eff"], p_unheld["sim_mu_eff"])
                self.assertLess(p_held["gpu_mc_pop"], p_unheld["gpu_mc_pop"])
                self.assertLess(p_held["gpu_mc_price"], p_unheld["gpu_mc_price"])

    def test_nov17_ci_horizon_vol_attenuation_and_sniper_weighted_fair_blend(self):
        from trading_control.option_sim_tracker import reprice_option_ci_quantiles
        from trading_control.options_worker import eval_option_eligibility

        ci_dip = {
            "spot": 268.5,
            "q10": 267.20,
            "q20": 267.55,
            "q30": 267.85,
            "q40": 268.05,
            "q50": 268.25,
            "q60": 268.45,
            "q70": 268.65,
            "q80": 268.98,
            "q90": 269.39,
            "vol_current": 0.20,
            "vol_q10": 0.17,
            "vol_q50": 0.17,
            "vol_q90": 0.17,
        }
        rep_dip = reprice_option_ci_quantiles(
            ci_dip,
            spot=268.5,
            strike=269.0,
            dte_days=7.0,
            iv=0.228,
            option_type="put",
            horizon_trading_hrs=1.0,
        )
        self.assertGreaterEqual(rep_dip["opt_mean_60m"], 3.48)

        ci_spike = {**ci_dip, "vol_q10": 0.25, "vol_q50": 0.27, "vol_q90": 0.29}
        rep_spike = reprice_option_ci_quantiles(
            ci_spike,
            spot=268.5,
            strike=269.0,
            dte_days=7.0,
            iv=0.228,
            option_type="put",
            horizon_trading_hrs=1.0,
        )
        self.assertGreater(rep_spike["opt_mean_60m"], rep_dip["opt_mean_60m"])

        sniper_cand = {
            "symbol": "IWM",
            "type": "put",
            "strike": 269.0,
            "spot": 268.5,
            "bid": 3.56,
            "ask": 3.61,
            "maker_entry_price": 3.57,
            "spread_fraction": 0.014,
            "dte_days": 7,
            "delta": -0.47,
            "underlying_r1": -0.0138,
            "gpu_mc_pop": 0.450,
            "gpu_mc_ev": 6.0,
            "gpu_pathwise_ev": 4.33,
            "gpu_mc_price": 3.6556,
            "ci_option_fair_value": 2.98,
            "ci_effective_weight": 0.1055,
            "long_maximum_loss_before_fees": 361.0,
            "min_ticks": {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00},
            "liquidity_qualified": True,
            "calibrated_ev_usd": 4.48,
        }
        self.assertTrue(eval_option_eligibility(dict(sniper_cand), sniper_mode=True))
        legacy_cand = {**sniper_cand, "calibrated_ev_usd": 12.0, "ask": 3.57}
        self.assertFalse(eval_option_eligibility(legacy_cand, sniper_mode=False))

    def test_nov17_high_omega_sub_150_put_sim_divergence_stop(self):
        now_dt = datetime(2026, 11, 17, 16, 20, 0, tzinfo=timezone.utc)
        entry_dt = datetime(2026, 11, 17, 14, 40, 0, tzinfo=timezone.utc)
        anchor = {
            "anchor_id": "anc-tlt-s2",
            "entry_ts": entry_dt.isoformat(),
            "entry_spot": 79.315,
            "entry_iv": 0.114,
            "entry_iv_eff": 0.118,
            "entry_mu_eff": 0.04,
            "pre_gpu_mc_pop": 0.459,
            "pre_fp_tp_pop": 0.459,
        }
        res = evaluate_held_option_sim_vs_reality(
            contract_id="734b0a15-c2e5-4aad-9d9c-c35af4125e23",
            symbol="TLT",
            option_type="put",
            strike=80.0,
            dte_days=8.0,
            entry_premium=0.93,
            quantity=2,
            bid=0.70,
            ask=0.72,
            spot=79.82,
            iv=0.118,
            delta=-0.54,
            gamma=0.25,
            theta=-0.025,
            vega=0.042,
            peak_mark=0.96,
            stop_loss_frac=0.30,
            anchor=anchor,
            now_dt=now_dt,
        )
        self.assertEqual(res["recommended_action"], "sim_divergence_stop")
        self.assertLessEqual(res["directional_z"], -1.25)

    def test_nov17_cancel_unfilled_option_anchor_excludes_from_close_and_calibration(self):
        from trading_control.option_sim_tracker import (
            cancel_unfilled_option_anchor,
            close_option_anchor,
            refresh_and_persist_sim_calibration,
        )

        with tempfile.TemporaryDirectory() as tmp:
            mem_db = Path(tmp) / "trading_memory.db"
            cid = "734b0a15-c2e5-4aad-9d9c-c35af4125e23"
            record_pretrade_option_anchor(
                mem_db,
                contract_id=cid,
                symbol="TLT",
                option_type="put",
                strike=80.0,
                expiration_date="2026-11-25",
                quantity=2,
                limit_price=0.92,
                order_id="ord-s1",
                ref_id="ref-tlt:maker_s1",
                entry_ts="2026-11-17T14:39:19+00:00",
            )
            record_pretrade_option_anchor(
                mem_db,
                contract_id=cid,
                symbol="TLT",
                option_type="put",
                strike=80.0,
                expiration_date="2026-11-25",
                quantity=2,
                limit_price=0.93,
                order_id="ord-s2",
                ref_id="ref-tlt:maker_s2",
                entry_ts="2026-11-17T14:39:40+00:00",
            )

            cancelled_n = cancel_unfilled_option_anchor(mem_db, order_id="ord-s1")
            self.assertEqual(cancelled_n, 1)
            self.assertEqual(cancel_unfilled_option_anchor(mem_db, ref_id="ref-tlt:maker_s1"), 0)

            self.assertTrue(
                close_option_anchor(
                    mem_db,
                    contract_id=cid,
                    exit_price=0.65,
                    realized_pnl=-56.0,
                    exit_reason="protection_stop",
                    closed_quantity=2.0,
                    close_order_id="ord-close-1",
                )
            )
            # Duplicate sync call without new fills must never grab the cancelled maker_s1 anchor
            close_option_anchor(
                mem_db,
                contract_id=cid,
                exit_price=0.65,
                realized_pnl=-56.0,
                exit_reason="protection_stop",
                close_order_id="ord-close-1",
            )

            with closing(sqlite3.connect(str(mem_db))) as conn:
                s1 = conn.execute("SELECT status, realized_pnl FROM option_sim_anchors WHERE order_id='ord-s1'").fetchone()
                s2 = conn.execute("SELECT status, realized_pnl FROM option_sim_anchors WHERE order_id='ord-s2'").fetchone()
                self.assertEqual(s1[0], "cancelled")
                self.assertIsNone(s1[1])
                self.assertEqual(s2[0], "closed")
                self.assertAlmostEqual(float(s2[1]), -56.0, places=2)

            cal = refresh_and_persist_sim_calibration(mem_db)
            # R8: cancelled ord-s1 excluded from total_closed_count (1 closed), while missing GPU EV on ord-s2 yields fit_sample_count == 0
            self.assertEqual(cal["total_closed_count"], 1)
            self.assertEqual(cal["fit_sample_count"], 0)
            self.assertEqual(cal["sample_count"], 0)
            self.assertEqual(cal["excluded_missing_gpu"], 1)


if __name__ == "__main__":
    unittest.main()
