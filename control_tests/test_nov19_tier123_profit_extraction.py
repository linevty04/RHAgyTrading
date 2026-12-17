"""Comprehensive End-to-End Verification Suite for Nov 19 Tier 1, Tier 2 & Tier 3 Profit-Extraction Upgrades.

Runs cleanly under BOTH `.venv-control` (Python 3.10) and `.venv-ci` (Python 3.12 + CUDA).
Zero live broker mutations (`allow_writes=False`); isolated temp SQLite stores throughout.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from trading_control.ci_foundation_engine import (
    _connect_mem_db_rw,
    compute_directional_weight,
    compute_effective_weight,
    demote_stale_calibration_horizons,
    ensure_ci_tables,
    load_ci_calibration_state,
    upsert_ci_calibration_state,
)
from trading_control.discovery_store import DiscoveryStore, normalize_headline_for_dedup
from trading_control.execution import ExecutionService
from trading_control.ledger import Ledger
from trading_control.locking import cuda_gpu_burst_lock
from trading_control.news_worker import article_mentions_symbol, article_symbols, classify
from trading_control.option_sim_tracker import (
    evaluate_compounded_rotation_opportunity,
    evaluate_held_option_sim_vs_reality,
    fit_option_sim_calibrator,
    get_open_anchor_for_contract,
    predict_calibrated_option_ev,
    record_pretrade_option_anchor,
    reprice_option_ci_quantiles,
)
from trading_control.options_worker import OptionsWorker, eval_option_eligibility
from trading_control.portfolio_greeks import DEFAULT_SYMBOL_CLUSTER_MAP, resolve_symbol_cluster
from trading_control.service import Controller
from trading_control.types import OrderIntent, utcnow
from trading_control.universe_worker import UniverseWorker
from engine.weekend_historical_regression import (
    DEFAULT_SEDIMENT_DB,
    DEFAULT_STRATEGY_OPTIONS,
    RegressionParameters,
    WeekendHistoricalRegressionEngine,
    persist_calibrated_parameters,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _override_sys_modules(**overrides):
    """Temporarily replace specific sys.modules keys without evicting unrelated modules imported inside the block."""
    sentinel = object()
    saved = {k: sys.modules.get(k, sentinel) for k in overrides}
    sys.modules.update(overrides)
    try:
        yield
    finally:
        for k, prev in saved.items():
            if prev is sentinel:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _make_isolated_controller(tmp_root: Path, broker=None, extra_cfg=None) -> Controller:
    (tmp_root / "database").mkdir(parents=True, exist_ok=True)
    (tmp_root / "logs").mkdir(parents=True, exist_ok=True)
    (tmp_root / "models").mkdir(parents=True, exist_ok=True)
    (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
    cfg = {
        "account_number": "YOUR_RH_ACCOUNT_ID",
        "mode": "live",
        "options_trading_enabled": True,
        "equity_entries_enabled": False,
        "options_centric_mode": True,
        "force_options_centric_in_tests": True,
        "sniper_options_calibration": True,
        "force_sniper_in_tests": True,
        "sniper_gpu_batch_cap": 48,
        "sniper_maker_max_spread_pct": 0.060,
        "sniper_catalyst_max_spread_pct": 0.065,
        "sniper_two_tick_max_spread_pct": 0.075,
        "sniper_min_abs_delta": 0.30,
        "sniper_max_abs_delta": 0.68,
        "sniper_min_pop": 0.440,
        "sniper_min_pathwise_ev_usd": 0.50,
        "sniper_min_calibrated_ev_usd": 3.00,
        "sniper_min_calibrated_ev_outlay_frac": 0.010,
        "sniper_countertrend_r1_block": 0.015,
        "cash_floor_usd": 1000.0,
        "cash_floor_nav_fraction": 0.30,
        "active_options_pool_nav_fraction": 0.70,
        "option_risk_base_fraction": 0.08,
        "option_risk_max_fraction": 0.12,
        "option_risk_fraction": 0.08,
        "max_daily_theta_burn_fraction": 0.0045,
        "max_cluster_fraction": 0.28,
        "tenor_min_dte": 7,
        "tenor_max_dte": 35,
        "tenor_prohibited_dte": 4,
        "delta_corridor_aligned_multiplier": 1.35,
        "delta_corridor_neutral_multiplier": 0.65,
        "cvar_kelly_fraction": 0.25,
        "cvar_kelly_min_f": 0.02,
        "cvar_kelly_max_f": 0.12,
        "cvar_kelly_max_contracts": 3,
        "option_max_spread_pct": 0.045,
        "option_catalyst_max_spread_pct": 0.055,
        "max_spread_pct": 0.045,
        "quote_max_age_seconds": 60,
        "option_quote_max_age_seconds": 300,
        "account_max_age_seconds": 60,
        "poll_seconds": 8,
        "requests_per_second": 3.0,
        "cash_reserve_fraction": 0.05,
        "dry_powder_reserve_fraction": 0.14,
        "pilot_risk_fraction": 0.01,
        "production_risk_fraction": 0.02,
        "absolute_risk_fraction": 0.04,
        "aggregate_risk_fraction": 0.25,
        "issuer_fraction": 0.20,
        "theme_fraction": 0.40,
        "options_loss_fraction": 0.20,
        "options_continuation_padding_usd": 1000.0,
        "options_continuation_padding_fraction": 0.30,
        "daily_loss_fraction": 0.05,
        "weekly_loss_fraction": 0.10,
        "drawdown_fraction": 0.20,
        "max_positions": 35,
        "symbols": ["SPY", "QQQ", "SLV", "XLF", "PFE", "O", "MARA", "INTC"],
        "options_core_universe": ["SLV", "XLF", "PFE", "O", "MARA", "INTC", "EEM", "EWZ"],
        "themes": {
            "SLV": "precious_metals",
            "XLF": "traditional_banking",
            "PFE": "healthcare_pharma",
            "O": "finance_reit",
            "MARA": "crypto_digital_assets",
            "INTC": "ai_semiconductors",
            "EEM": "emerging_markets_etf",
            "EWZ": "emerging_markets_etf",
        },
        "models": {},
    }
    if extra_cfg:
        cfg.update(extra_cfg)
    (tmp_root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_root / "trading_control" / "discovery_config.json").write_text(
        json.dumps(
            {
                "max_ranked_symbols": 50,
                "option_batch_underlyings": 8,
                "option_contracts_per_underlying": 20,
                "option_min_dte": 7,
                "option_max_dte": 35,
                "option_min_open_interest": 200,
                "option_max_spread_fraction": 0.06,
                "option_quote_max_age_seconds": 300,
                "option_chain_cache_ttl_seconds": 2700,
                "options_gpu_memory_fraction": 0.25,
                "gpu_memory_fraction": 0.25,
                "gpu_batch_symbols": 30,
                "gpu_bootstrap_paths": 1000,
                "history_batch_symbols": 10,
                "sec_user_agent": "TestAgent/1.0 test@example.com",
            }
        ),
        encoding="utf-8",
    )
    led_init = Ledger(tmp_root / "database" / "control.db")
    DiscoveryStore(tmp_root / "database" / "discovery.db").set(
        "news_health", {"status": "healthy", "observed_at": utcnow()}
    )
    led_init.register_model("baseline_candidate_v1", "production", {"walk_forward_mean": 0.04, "walk_forward_signals": 50})
    from trading_control.cli import authorize_policy
    authorize_policy(
        led_init,
        cfg,
        version="options_breakout_v1",
        asset="option",
        strategy_id="options_momentum_breakout",
        status="production",
        reference="nov19_isolated_controller",
    )
    if broker is None:
        broker = MagicMock()
        broker.schemas = {
            "get_option_quotes": {},
            "review_option_order": {},
            "place_option_order": {},
            "cancel_option_order": {},
        }
    ctrl = Controller(tmp_root, broker=broker)
    ctrl.metadata = {"type": "limited_margin", "option_level": "option_level_2"}
    return ctrl


class TestNov19Tier123ProfitExtraction(unittest.TestCase):
    # =========================================================================
    # TIER 1 — WDDM CUDA Lock, options_worker Speedup & Stale-Spot/Tick/Anchor
    # =========================================================================

    def test_01_cuda_gpu_burst_lock_serialization_and_graceful_timeout(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            entered = threading.Event()
            release = threading.Event()
            timings = {}

            def _holder():
                with cuda_gpu_burst_lock(root, timeout=2.0, caller="holder") as acq:
                    timings["holder_acq"] = acq
                    entered.set()
                    release.wait(timeout=2.0)

            t = threading.Thread(target=_holder, daemon=True)
            t.start()
            try:
                self.assertTrue(entered.wait(timeout=2.0))
                self.assertTrue((root / "logs" / "cuda_gpu.lock").exists())
                # Short timeout yields False cleanly rather than raising
                with cuda_gpu_burst_lock(root, timeout=0.05, caller="contender_timeout") as acq_to:
                    self.assertFalse(acq_to)
                # Release holder -> next caller acquires cleanly
                release.set()
                t.join(timeout=2.0)
                self.assertTrue(timings.get("holder_acq"))
                with cuda_gpu_burst_lock(root, timeout=1.0, caller="contender_ok") as acq_ok:
                    self.assertTrue(acq_ok)
            finally:
                release.set()
                t.join(timeout=2.0)

    def test_02_options_worker_vram_cap_pricer_singleton_batch48_cache_and_research_batch(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_isolated_controller(
                root,
                extra_cfg={
                    "options_core_universe": ["SLV", "XLF"],
                    "symbols": ["SPY", "QQQ"],
                    "sniper_gpu_batch_cap": 48,
                    "dynamic_discovery_option_slots": 0,
                },
            )
            store = DiscoveryStore(root / "database" / "discovery.db")
            ledger = Ledger(root / "database" / "control.db")
            now_s = utcnow()
            exp_d = (datetime.now(timezone.utc).date() + timedelta(days=23)).isoformat()
            cid_slv_held = "cid-slv-held-43p"
            cid_xlf_aff = "cid-xlf-aff-50p"
            cid_xlf_exp = "cid-xlf-unaff-50p"

            # Add a non-core high-catalyst symbol that MUST NOT hijack options_centric_mode scan slots
            store.add_symbol("BIDU", "unusual_options", name="Baidu")
            store.add_symbol("SLV", "core", name="iShares Silver Trust")
            store.add_symbol("XLF", "core", name="Financial Select Sector SPDR")
            store.catalyst("BIDU", "llm_earnings", -0.90, 0.95, {"article_id": "a-bidu"}, (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat(), key="llm:a-bidu:BIDU", observed_at=now_s)

            ledger.set(
                "account",
                {
                    "equity": 3415.48,
                    "cash": 2796.48,
                    "buying_power": 2796.48,
                    "positions": {},
                    "option_positions": {
                        cid_slv_held: {
                            "symbol": "SLV",
                            "quantity": 1,
                            "average_premium": 3.15,
                            "mark_price": 3.25,
                            "bid": 3.20,
                            "ask": 3.30,
                            "strike_price": 43.0,
                            "expiration_date": exp_d,
                            "option_type": "put",
                            "iv": 0.35,
                            "delta": -0.46,
                        }
                    },
                    "quotes": {},
                },
            )

            call_counts = {"eq_quotes": 0, "chains": {}, "instruments": {}}
            eq_batch_sizes = []

            class _StubBroker:
                schemas = {}

                def call(self, name, args):
                    if name == "get_equity_quotes":
                        call_counts["eq_quotes"] += 1
                        eq_batch_sizes.append(len(args.get("symbols") or []))
                        out = []
                        for s in args["symbols"]:
                            px = "43.20" if s == "SLV" else "50.50"
                            out.append({"quote": {"symbol": s, "bid_price": px, "ask_price": px, "last_trade_price": px, "previous_close": px, "venue_bid_time": now_s, "venue_ask_time": now_s, "state": "active", "has_traded": True}})
                        return {"results": out}
                    if name == "get_option_chains":
                        sym = args["underlying_symbol"]
                        call_counts["chains"][sym] = call_counts["chains"].get(sym, 0) + 1
                        return {
                            "chains": [
                                {
                                    "id": f"ch-{sym}",
                                    "can_open_position": True,
                                    "expiration_dates": [exp_d],
                                    "min_ticks": {"below_tick": "0.01", "above_tick": "0.05", "cutoff_price": "3.00"},
                                }
                            ]
                        }
                    if name == "get_option_quotes":
                        qmap = {
                            cid_slv_held: {"instrument_id": cid_slv_held, "bid_price": "3.20", "ask_price": "3.30", "delta": "-0.46", "gamma": "0.04", "theta": "-0.04", "vega": "0.05", "implied_volatility": "0.35", "open_interest": 1200, "volume": 300, "updated_at": now_s},
                            cid_xlf_aff: {"instrument_id": cid_xlf_aff, "bid_price": "1.60", "ask_price": "1.64", "delta": "-0.45", "gamma": "0.05", "theta": "-0.025", "vega": "0.04", "implied_volatility": "0.24", "open_interest": 5000, "volume": 900, "updated_at": now_s},
                            # Unaffordable ($620 > $410 12% NAV budget cap): MUST NOT consume GPU slot!
                            cid_xlf_exp: {"instrument_id": cid_xlf_exp, "bid_price": "6.10", "ask_price": "6.20", "delta": "-0.62", "gamma": "0.03", "theta": "-0.05", "vega": "0.06", "implied_volatility": "0.26", "open_interest": 2000, "volume": 400, "updated_at": now_s},
                        }
                        return {"results": [{"quote": qmap[i]} for i in args["instrument_ids"] if i in qmap]}
                    return {}

                def pages(self, name, args, field, max_pages=100):
                    if name == "get_option_instruments":
                        cid = args["chain_id"]
                        call_counts["instruments"][cid] = call_counts["instruments"].get(cid, 0) + 1
                        if cid == "ch-SLV":
                            return [{"id": cid_slv_held, "chain_symbol": "SLV", "type": "put", "strike_price": "43.0", "expiration_date": exp_d, "trade_value_multiplier": "100.0"}]
                        return [
                            {"id": cid_xlf_aff, "chain_symbol": "XLF", "type": "put", "strike_price": "50.0", "expiration_date": exp_d, "trade_value_multiplier": "100.0"},
                            {"id": cid_xlf_exp, "chain_symbol": "XLF", "type": "put", "strike_price": "55.0", "expiration_date": exp_d, "trade_value_multiplier": "100.0"},
                        ]
                    return []

            pricer_inits = []
            gpu_batches = []

            class _MockPricer:
                def __init__(self):
                    pricer_inits.append(1)

                def fit_iv_smile_manifold(self, _cands, risk_free_rate=0.045, dividend_yields=None):
                    return {}

                def condition_parameters(self, base_mu=0.045, base_lambda=2.0, nlp_sentiment=0.0, ofi_norm=0.0):
                    return (0.045, 2.0, 0.0)

                def price_contracts_batched(self, specs, **_kw):
                    gpu_batches.append(list(specs))
                    return [
                        {
                            "mc_price": s["ask"] + 0.08,
                            "lsm_price": s["ask"] + 0.09,
                            "early_exercise_premium": 0.01,
                            "first_passage_tp_pop": 0.52,
                            "mc_pop": 0.52,
                            "phys_pop": 0.52,
                            "stop_out_prob": 0.30,
                            "optimal_tp_pct": 35.0,
                            "pathwise_ev_dollars": 8.5,
                            "cvar_99": -180.0,
                            "stopped_cvar_99": -65.0,
                            "vanna": 0.01,
                            "charm": -0.01,
                            "vomma": 0.001,
                            "device": "mock_cuda",
                        }
                        for s in specs
                    ]

            worker = OptionsWorker(root, broker=_StubBroker())
            batch_spy_calls = []
            orig_batch = worker.store.research_batch

            def _spy_batch(tbl, items, updated_at=None):
                batch_spy_calls.append((tbl, len(items)))
                return orig_batch(tbl, items, updated_at=updated_at)

            worker.store.research_batch = _spy_batch

            # Ensure Options_Trading_Campaign (for risk_guard) is on sys.path while keeping GPUOptionsPricer hermetic without torch
            camp_dir_t = str(REPO_ROOT / "Options_Trading_Campaign")
            if camp_dir_t not in sys.path:
                sys.path.append(camp_dir_t)
            import types as _types
            fake_torch = MagicMock()
            fake_torch.__version__ = "2.7.0"
            fake_torch.Tensor = type("FakeTorchTensor", (), {})
            fake_torch.cuda.is_available.return_value = True
            fake_torch.cuda.memory_allocated.return_value = 64 * 1024 * 1024
            fake_torch.cuda.memory_reserved.return_value = 128 * 1024 * 1024
            fake_gop_mod = _types.ModuleType("gpu_options_pricer")
            fake_gop_mod.GPUOptionsPricer = _MockPricer

            with _override_sys_modules(torch=fake_torch, gpu_options_pricer=fake_gop_mod), \
                 patch("trading_control.calendar.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"}):
                h1 = worker.cycle()
                h2 = worker.cycle()

            # 1. VRAM cap called strictly ONCE with 0.25
            fake_torch.cuda.set_per_process_memory_fraction.assert_called_once_with(0.25)
            # 2. GPUOptionsPricer instantiated strictly ONCE across 2 cycles
            self.assertEqual(len(pricer_inits), 1)
            # 3. Non-core BIDU never hijacked scan slots
            self.assertNotIn("BIDU", h1["selected_underlyings"])
            self.assertEqual(set(h1["selected_underlyings"]), {"SLV", "XLF"})
            # 4. Equity quotes batched (2 symbols in 1 call per cycle)
            self.assertEqual(call_counts["eq_quotes"], 2)
            self.assertEqual(eq_batch_sizes, [2, 2])
            # 5. Chain & instrument caches hit across 2 cycles (for unheld XLF AND held SLV once held CID is cached),
            #    while live equity & option quotes refresh every cycle!
            self.assertEqual(call_counts["chains"]["XLF"], 1)
            self.assertEqual(call_counts["chains"]["SLV"], 1)
            self.assertEqual(call_counts["instruments"]["ch-XLF"], 1)
            self.assertEqual(call_counts["instruments"]["ch-SLV"], 1)
            # 6. Only held SLV + affordable XLF priced on GPU (unaffordable $620 XLF excluded!)
            self.assertEqual(len(gpu_batches[0]), 2)
            # 7. research_batch used and timing + VRAM telemetry populated
            self.assertGreaterEqual(len(batch_spy_calls), 2)
            self.assertIn("phase_timings_ms", h1)
            self.assertAlmostEqual(h1["cuda_vram_allocated_mb"], 64.0, places=1)
            # 8. SLV authoritative chain min_ticks ($0.05 >= $3.00) preserved, never overwritten to $0.01!
            with store.connect() as c:
                slv_row = json.loads(c.execute("SELECT payload FROM option_research WHERE contract_id=?", (cid_slv_held,)).fetchone()[0])
            self.assertEqual(slv_row["min_ticks"]["above_tick"], 0.05)

    def test_03_ci_foundation_engine_busy_timeout_30s(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            p = Path(tmp) / "trading_memory.db"
            with closing(_connect_mem_db_rw(p)) as conn:
                bt = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
                self.assertEqual(int(bt), 30000)

    def test_04_stale_spot_rejection_and_delta_gamma_live_adjustment(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=22)).isoformat()
            cid_stale_ts = "cid-stale-ts"
            cid_drift = "cid-spot-drift"
            cid_fresh = "cid-fresh-dg"

            def _broker_call(tool, args):
                if tool == "get_option_quotes":
                    cid = args["instrument_ids"][0]
                    return {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": cid,
                                    "bid_price": "1.90",
                                    "ask_price": "1.96",
                                    "delta": "0.50",
                                    "gamma": "0.05",
                                    "theta": "-0.025",
                                    "vega": "0.04",
                                    "implied_volatility": "0.28",
                                    "updated_at": now_s,
                                }
                            }
                        ]
                    }
                if tool == "review_option_order":
                    return {"order_checks": {}}
                if tool == "place_option_order":
                    return {"order": {"id": "ord-fresh-1", "state": "queued"}}
                return {}

            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = _broker_call
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set(
                "option_sim_calibration",
                {"sample_count": 0, "sniper_mode": True, "prior_fallback": True, "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.35, "gpu_pathwise_ev": 0.65, "spread_usd": -0.50}},
            )

            base_cand = {
                "symbol": "XLF",
                "type": "call",
                "strike": 50.0,
                "expiration": exp_d,
                "dte_days": 22,
                "bid": 1.90,
                "ask": 1.96,
                "maker_entry_price": 1.92,
                "spread_fraction": 0.031,
                "multiplier": 100.0,
                "greeks": {"delta": 0.50, "gamma": 0.05, "theta": -0.025, "iv": 0.28},
                "iv": 0.28,
                "gpu_mc_pop": 0.55,
                "gpu_pathwise_ev": 12.0,
                "gpu_mc_ev": 10.0,
                "calibrated_ev_usd": 10.0,
                "calibrated_position_ev_usd": 10.0,
                "historical_replay_mean_pnl": 15.0,
                "execution_eligible": True,
                "sniper_qualified": True,
                "is_sweet_spot_manifold": True,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00},
            }
            # 1) Stale GPU timestamp (> 180s) -> rejected
            c_stale_ts = {**base_cand, "contract_id": cid_stale_ts, "spot": 50.0, "gpu_ref_spot": 50.0, "gpu_mc_price": 2.10, "gpu_priced_at": (now_dt - timedelta(seconds=240)).isoformat()}
            # 2) Live spot drifted +1.0% (> 0.35%) from gpu_ref_spot -> rejected
            c_drift = {**base_cand, "contract_id": cid_drift, "spot": 50.0, "gpu_ref_spot": 50.0, "gpu_mc_price": 2.10, "gpu_priced_at": now_s}
            # 3) Fresh & small negative spot move (-0.25%, -0.125): delta-gamma reduces gpu_mc_price 1.98 -> 1.98 + 0.5*(-0.125) + 0.5*0.05*0.015625 = 1.9179;
            #    Wait: verify positive drift +0.30% (+0.15): gpu_fair_live = 1.86 + 0.5*(0.15) + 0.5*0.05*(0.0225) = 1.9356 -> passes fair_ceiling!
            c_fresh = {**base_cand, "contract_id": cid_fresh, "symbol": "PFE", "spot": 50.0, "gpu_ref_spot": 50.0, "gpu_mc_price": 1.86, "gpu_priced_at": now_s}

            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [c_stale_ts, c_drift, c_fresh]})
            account = {
                "complete": True,
                "exposure_complete": True,
                "observed_at": now_s,
                "equity": 3415.48,
                "cash": 2796.48,
                "buying_power": 2796.48,
                "option_level": "option_level_2",
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "positions": {},
                "option_positions": {},
                "orders": [],
                "quotes": {
                    "XLF": {"bid": 50.48, "ask": 50.52, "last_trade_price": 50.50},  # +1.0% drift vs 50.0!
                    "PFE": {"bid": 50.14, "ask": 50.16, "last_trade_price": 50.15},  # +0.30% drift (<= 0.35%) -> delta-gamma lifts 1.86 -> 1.9356!
                },
            }
            session = {"open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat()}
            with patch("trading_control.service.market_session", return_value=session):
                props = ctrl.screen_entries(account)

            # Both stale_ts and drift must be skipped; ONLY c_fresh passes because delta-gamma lifted gpu_fair_live above 1.92!
            self.assertEqual(len(props), 1)
            self.assertEqual(props[0]["contract_id"], cid_fresh)
            self.assertEqual(props[0]["result"]["state"], "queued")

    def test_05_macro_bear_cannot_admit_put_against_strong_bull_symbol_physics(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=23)).isoformat()
            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.return_value = {"results": []}
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False})
            ctrl.ledger.set(
                "econophysics_signals",
                {"observed_at": now_s, "signals": {"SLV": {"fokker_planck_pinn_drift": 0.194}}},
            )
            ctrl.ledger.set(
                "option_discovery",
                {
                    "observed_at": now_s,
                    "execution_eligible": True,
                    "candidates": [
                        {
                            "contract_id": "cid-slv-put-vs-bull-phys",
                            "symbol": "SLV",
                            "type": "put",
                            "strike": 43.0,
                            "spot": 43.20,
                            "gpu_ref_spot": 43.20,
                            "gpu_priced_at": now_s,
                            "expiration": exp_d,
                            "dte_days": 23,
                            "bid": 3.05,
                            "ask": 3.15,
                            "maker_entry_price": 3.05,
                            "spread_fraction": 0.032,
                            "multiplier": 100.0,
                            "greeks": {"delta": -0.45, "gamma": 0.04, "theta": -0.03, "iv": 0.35},
                            "iv": 0.35,
                            "sim_mu_eff": 0.1188,
                            "gpu_mc_price": 3.20,
                            "gpu_mc_pop": 0.52,
                            "gpu_pathwise_ev": 10.0,
                            "gpu_mc_ev": 8.0,
                            "calibrated_ev_usd": 8.0,
                            "calibrated_position_ev_usd": 8.0,
                            "execution_eligible": True,
                            "sniper_qualified": True,
                            "is_sweet_spot_manifold": True,
                        }
                    ],
                },
            )
            account = {
                "complete": True,
                "observed_at": now_s,
                "equity": 3415.48,
                "cash": 2796.48,
                "buying_power": 2796.48,
                "option_level": "option_level_2",
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "positions": {},
                "option_positions": {},
                "orders": [],
                "quotes": {"SLV": {"bid": 43.19, "ask": 43.21, "last_trade_price": 43.20}},
            }
            session = {"open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat()}
            with patch("trading_control.service.market_session", return_value=session):
                props = ctrl.screen_entries(account)
            self.assertEqual(props, [], "Macro bear must NOT admit a put when SLV physics are strongly bullish (+0.194 / +0.1188)")

    def test_06_execution_buy_snap_floor_returns_limit_price_and_reconcile_syncs_anchor_fill(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            led = Ledger(root / "database" / "control.db")
            DiscoveryStore(root / "database" / "discovery.db").set(
                "news_health", {"status": "healthy", "observed_at": utcnow()}
            )
            cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "mode": "live",
                "options_trading_enabled": True,
                "max_positions": 35,
                "quote_max_age_seconds": 60,
                "option_quote_max_age_seconds": 300,
                "account_max_age_seconds": 60,
                "pilot_risk_fraction": 0.05,
                "production_risk_fraction": 0.05,
                "absolute_risk_fraction": 0.08,
                "option_risk_fraction": 0.15,
                "aggregate_risk_fraction": 0.25,
                "issuer_fraction": 0.25,
                "theme_fraction": 0.40,
                "options_loss_fraction": 0.30,
                "cash_reserve_fraction": 0.05,
                "daily_loss_fraction": 0.05,
                "weekly_loss_fraction": 0.10,
                "drawdown_fraction": 0.20,
            }
            from trading_control.cli import authorize_policy
            authorize_policy(
                led,
                cfg,
                version="options_breakout_v1",
                asset="option",
                strategy_id="level2_options_momentum",
                status="production",
                reference="nov19_test_06",
            )
            bm = MagicMock()
            bm.schemas = {}
            bm.call.side_effect = [
                {"order_checks": {"tick": "Orders >= $3.00 must be in increments of $0.05"}},
                {"order_checks": {}},
                {"order": {"id": "ord-slv-floor", "state": "queued"}},
            ]
            svc = ExecutionService(cfg, led, bm)
            now_s = utcnow()
            intent = OrderIntent(
                ref_id="buy-slv-313",
                account_number="YOUR_RH_ACCOUNT_ID",
                asset="option",
                symbol="SLV",
                side="buy",
                quantity=1,
                limit_price=3.13,
                effect="open",
                strategy_id="level2_options_momentum",
                model_version="options_breakout_v1",
                planned_loss=313.0,
                maximum_loss=313.0,
                expected_net_profit=12.0,
                direction="debit",
                expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
                quote={
                    "symbol": "SLV",
                    "instrument_id": "cid-slv-43p",
                    "bid": 3.10,
                    "ask": 3.15,
                    "source": "robinhood",
                    "synthetic": False,
                    "observed_at": now_s,
                    "received_at": now_s,
                    "min_ticks": {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00},
                },
                legs=({"option_id": "cid-slv-43p", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            )
            acct = {
                "complete": True,
                "exposure_complete": True,
                "option_level": "option_level_2",
                "observed_at": now_s,
                "equity": 3415.48,
                "cash": 2796.48,
                "buying_power": 2796.48,
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "positions": {},
                "option_positions": {},
                "orders": [],
            }
            res = svc.submit(intent, acct)
            self.assertEqual(res["state"], "queued")
            # Buy snap MUST floor 3.13 -> 3.10 (NEVER chase up across 3.15 ask!) and return limit_price
            self.assertAlmostEqual(float(res["limit_price"]), 3.10, places=2)
            self.assertEqual(bm.call.call_args_list[-1][0][1]["price"], "3.10")

            # Verify reconcile_legacy_records syncs actual broker fill_price (3.15) into option_sim_anchors & options_trades
            ctrl = _make_isolated_controller(root, broker=bm)
            mem_db = root / "database" / "trading_memory.db"
            record_pretrade_option_anchor(
                mem_db,
                contract_id="cid-slv-43p",
                symbol="SLV",
                option_type="put",
                strike=43.0,
                expiration_date="2026-12-11",
                quantity=1,
                limit_price=3.13,
                order_id="ord-slv-315",
                ref_id="ref-slv-315",
            )
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute(
                    "UPDATE option_sim_anchors SET peak_mark = 3.375, trough_mark = 3.05, mfe_pct = 7.827, mae_pct = -2.556 WHERE order_id = ?",
                    ("ord-slv-315",),
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS options_trades (
                        order_id TEXT PRIMARY KEY, ref_id TEXT, symbol TEXT, strategy TEXT,
                        option_type TEXT, strike REAL, expiration_date TEXT, side TEXT,
                        position_effect TEXT, quantity INTEGER, limit_price REAL, fill_price REAL,
                        direction TEXT, premium_total REAL, collateral_locked REAL, pop REAL,
                        delta REAL, iv REAL, status TEXT, created_at TEXT, closed_at TEXT, realized_pnl REAL
                    )
                    """
                )
                conn.execute(
                    "INSERT INTO options_trades VALUES ('ord-slv-315','ref-slv-315','SLV','options_momentum_breakout','put',43.0,'2026-12-11','buy','open',1,3.13,3.13,'debit',-313.0,313.0,0.5,-0.45,0.35,'submitted',?,NULL,0.0)",
                    (now_s,),
                )
            ctrl.reconcile_legacy_records(
                [],
                [
                    {
                        "id": "ord-slv-315",
                        "ref_id": "ref-slv-315",
                        "chain_symbol": "SLV",
                        "state": "filled",
                        "price": "3.15",
                        "quantity": "1",
                        "processed_quantity": "1",
                        "direction": "debit",
                        "created_at": now_s,
                        "updated_at": now_s,
                        "legs": [
                            {
                                "option_id": "cid-slv-43p",
                                "side": "buy",
                                "position_effect": "open",
                                "strike_price": "43.0",
                                "expiration_date": "2026-12-11",
                                "option_type": "put",
                                "executions": [{"price": "3.15", "quantity": "1", "timestamp": now_s}],
                            }
                        ],
                    }
                ],
            )
            anc = get_open_anchor_for_contract(mem_db, "cid-slv-43p")
            self.assertAlmostEqual(float(anc["fill_price"]), 3.15, places=4)
            self.assertAlmostEqual(float(anc["entry_limit_price"]), 3.15, places=4)
            self.assertAlmostEqual(float(anc["mfe_pct"]), 7.143, places=3)
            self.assertAlmostEqual(float(anc["mae_pct"]), -3.175, places=3)

    # =========================================================================
    # TIER 2 — Universe, Zero-hEV Unification, Clean Calibrator, Theta/Cooldown
    # =========================================================================

    def test_07_zero_negative_hev_removes_1pct_cliff_and_cleans_calibrator(self) -> None:
        # 1. XLF put with r1 = -0.972% (just shy of old -1.0% cliff!) and negative 120d bull-market hEV = -$35
        cal_with_hist = {
            "sample_count": 20,
            "weights": {"intercept": 0.0, "hist_mean_pnl": 0.20, "mc_fair_ev": 0.30, "gpu_pathwise_ev": 0.50, "spread_usd": -0.50},
        }
        xlf_put = {
            "symbol": "XLF",
            "type": "put",
            "strike": 50.0,
            "spot": 50.20,
            "bid": 1.60,
            "ask": 1.64,
            "maker_entry_price": 1.61,
            "spread_fraction": 0.0247,
            "dte_days": 22,
            "delta": -0.46,
            "underlying_r1": -0.00972,
            "historical_replay_mean_pnl": -35.0,
            "gpu_mc_price": 1.68,
            "gpu_mc_pop": 0.50,
            "gpu_mc_ev": 5.0,
            "gpu_pathwise_ev": 8.0,
            "long_maximum_loss_before_fees": 164.0,
            "liquidity_qualified": True,
            "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00},
        }
        ok = eval_option_eligibility(
            dict(xlf_put),
            sym_name="XLF",
            cat_net=0.0,
            opt_cal=cal_with_hist,
            predict_calibrated_option_ev=predict_calibrated_option_ev,
            sniper_mode=True,
            macro_regime={"is_bearish": True, "regime": "BEAR_DEFENSIVE"},
        )
        self.assertTrue(ok, "Regime-aligned XLF put (-0.972% r1) must not be killed by negative 120d bull-market hEV")

        # 2. fit_option_sim_calibrator excludes legacy rows missing pre_gpu_pathwise_ev & uses Sniper prior (w_hist=0.0) when < 15 post-Sniper anchors
        legacy_missing_gpu = [{"entry_ts": "2026-11-05T15:00:00Z", "exit_ts": "2026-11-05T17:00:00Z", "realized_pnl": -40.0, "pre_hist_mean_pnl": 50.0, "entry_bid": 1.40, "entry_ask": 1.50} for _ in range(40)]
        pre_sniper_gpu = [
            {
                "entry_ts": "2026-11-10T15:00:00Z",
                "exit_ts": "2026-11-10T17:00:00Z",
                "realized_pnl": -20.0,
                "pre_hist_mean_pnl": 30.0,
                "pre_mc_fair_ev": -5.0,
                "pre_gpu_pathwise_ev": -8.0,
                "entry_bid": 1.45,
                "entry_ask": 1.50,
            }
            for _ in range(20)
        ]
        post_sniper_gpu = [
            {
                "entry_ts": "2026-11-17T15:00:00Z",
                "exit_ts": "2026-11-17T17:00:00Z",
                "realized_pnl": 25.0,
                "pre_hist_mean_pnl": -15.0,
                "pre_mc_fair_ev": 6.0,
                "pre_gpu_pathwise_ev": 8.0,
                "entry_bid": 1.50,
                "entry_ask": 1.54,
            }
            for _ in range(3)
        ]
        cal = fit_option_sim_calibrator(
            legacy_missing_gpu + pre_sniper_gpu + post_sniper_gpu,
            sniper_mode=True,
            min_samples=15,
            sniper_start_ts="2026-11-16",
        )
        self.assertEqual(cal["fit_sample_count"], 3)
        self.assertEqual(cal["sample_count"], 3)
        self.assertEqual(cal["total_closed_count"], 63)
        self.assertEqual(cal["excluded_missing_gpu"], 40)
        self.assertEqual(cal["excluded_pre_sniper"], 20)
        self.assertTrue(cal["prior_fallback"])
        self.assertEqual(cal["weights"]["hist_mean_pnl"], 0.0)
        self.assertAlmostEqual(cal["weights"]["gpu_pathwise_ev"], 0.90, places=4)
        self.assertAlmostEqual(cal["weights"]["mc_fair_ev"], 0.10, places=4)
        self.assertAlmostEqual(cal["weights"]["spread_usd"], 0.00, places=4)

    def test_08_theta_prefilter_before_top_and_blocked_cooldown(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=20)).isoformat()
            quoted_cids = []

            def _broker_call(tool, args):
                if tool == "get_option_quotes":
                    cid = args["instrument_ids"][0]
                    quoted_cids.append(cid)
                    return {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": cid,
                                    "bid_price": "1.60",
                                    "ask_price": "1.66",
                                    "delta": "-0.46",
                                    "gamma": "0.04",
                                    "theta": "-0.025",
                                    "vega": "0.04",
                                    "implied_volatility": "0.28",
                                    "updated_at": now_s,
                                }
                            }
                        ]
                    }
                if tool == "review_option_order":
                    return {"order_checks": {}}
                if tool == "place_option_order":
                    return {"order": {"id": "ord-low-theta", "state": "queued"}}
                return {}

            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = _broker_call
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True})

            # Portfolio NAV=$3415 -> max daily theta cap = $15.37/day; existing position burns -$11.50/day -> $3.87 headroom left
            high_theta_cand = {
                "contract_id": "cid-intc-high-theta",
                "symbol": "INTC",
                "type": "put",
                "strike": 25.0,
                "spot": 25.2,
                "gpu_ref_spot": 25.2,
                "gpu_priced_at": now_s,
                "expiration": exp_d,
                "dte_days": 14,
                "bid": 1.60,
                "ask": 1.66,
                "maker_entry_price": 1.62,
                "spread_fraction": 0.036,
                "multiplier": 100.0,
                "greeks": {"delta": -0.48, "gamma": 0.05, "theta": -0.060, "iv": 0.45},  # -$6.00/d > $3.87 headroom!
                "iv": 0.45,
                "gpu_mc_price": 1.75,
                "gpu_mc_pop": 0.62,  # Higher POP so it WOULD shadow low_theta_cand without pre-filter!
                "gpu_pathwise_ev": 18.0,
                "gpu_mc_ev": 14.0,
                "calibrated_ev_usd": 14.0,
                "calibrated_position_ev_usd": 14.0,
                "execution_eligible": True,
                "sniper_qualified": True,
                "is_sweet_spot_manifold": True,
            }
            low_theta_cand = {
                **high_theta_cand,
                "contract_id": "cid-xlf-low-theta",
                "symbol": "XLF",
                "strike": 50.0,
                "spot": 50.2,
                "gpu_ref_spot": 50.2,
                "greeks": {"delta": -0.46, "gamma": 0.04, "theta": -0.025, "iv": 0.28},  # -$2.50/d <= $3.87 headroom!
                "gpu_mc_pop": 0.54,
                "gpu_pathwise_ev": 10.0,
            }
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [high_theta_cand, low_theta_cand]})
            account = {
                "complete": True,
                "observed_at": now_s,
                "equity": 3415.48,
                "cash": 2796.48,
                "buying_power": 2796.48,
                "option_level": "option_level_2",
                "options_maximum_loss": 315.0,
                "positions": {},
                "option_positions": {
                    "cid-existing": {"symbol": "MARA", "quantity": 1, "side": "long", "theta": -0.115, "delta": -0.40, "spot": 15.0, "market_value": 200.0, "cluster": "crypto_digital_assets"}
                },
                "orders": [],
                "quotes": {
                    "INTC": {"bid": 25.19, "ask": 25.21, "last_trade_price": 25.20},
                    "XLF": {"bid": 50.19, "ask": 50.21, "last_trade_price": 50.20},
                },
            }
            session = {"open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat()}
            with patch("trading_control.service.market_session", return_value=session):
                props = ctrl.screen_entries(account)

            # High-theta INTC must NEVER even be quoted; compliant XLF selected & submitted immediately!
            self.assertNotIn("cid-intc-high-theta", quoted_cids)
            self.assertEqual(len(props), 1)
            self.assertEqual(props[0]["contract_id"], "cid-xlf-low-theta")

            # Verify 3-5m (contract_id, block_reason) cooldown after state == 'blocked' prevents retry spam
            ctrl2 = _make_isolated_controller(root, broker=broker)
            ctrl2.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl2.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True})
            ctrl2.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [low_theta_cand]})
            submit_calls = []

            def _blocked_submit(_intent, _acct):
                submit_calls.append(_intent.symbol)
                return {"state": "blocked", "reason": "Projected daily theta burn exceeds ceiling"}

            ctrl2.executor.submit = _blocked_submit
            with patch("trading_control.service.market_session", return_value=session):
                ctrl2.screen_entries(account)
                ctrl2.screen_entries(account)  # Second cycle immediately after block!
            self.assertEqual(len(submit_calls), 1, "Blocked contract must enter cooldown and skip immediate retries")
            self.assertTrue(any(cid_k == "cid-xlf-low-theta" for cid_k, _ in ctrl2._opt_block_cooldowns.keys()))

    # =========================================================================
    # TIER 3 — Exit Harvesting, CI-Proto Calibration & Catalyst/Earnings Integrity
    # =========================================================================

    def test_09_stop_aware_cvar99_restores_runner_extension_and_008_fee_and_theta_rotation(self) -> None:
        now_dt = datetime(2026, 11, 18, 16, 0, 0, tzinfo=timezone.utc)
        entry_dt = datetime(2026, 11, 18, 14, 30, 0, tzinfo=timezone.utc)
        anchor = {
            "anchor_id": "anc-runner",
            "entry_ts": entry_dt.isoformat(),
            "entry_spot": 50.0,
            "entry_iv": 0.30,
            "entry_iv_eff": 0.30,
            "entry_mu_eff": 0.05,
            "pre_gpu_mc_pop": 0.50,
            "strike": 50.0,
            "dte_at_entry": 20.0,
            "entry_delta": 0.50,
        }
        # Large unstopped gpu_mc_cvar99 = -$315 would previously drag cont_edge_usd by -$18;
        # With stop-aware gpu_stopped_cvar99 (or 0.45*entry*100 fallback), cont_edge stays positive & runner_extension fires!
        res = evaluate_held_option_sim_vs_reality(
            contract_id="cid-runner",
            symbol="XLF",
            option_type="call",
            strike=50.0,
            dte_days=20.0,
            entry_premium=2.00,
            quantity=1,
            bid=2.45,
            ask=2.51,
            spot=51.40,
            iv=0.30,
            delta=0.62,
            gamma=0.04,
            theta=-0.03,
            vega=0.05,
            peak_mark=2.48,
            gpu_research={
                "spot": 51.40,
                "gpu_ref_spot": 51.40,
                "gpu_mc_price": 2.65,
                "gpu_mc_pop": 0.60,
                "gpu_pathwise_ev": 18.0,
                "gpu_mc_cvar99": -315.0,
                "gpu_stopped_cvar99": -60.0,
            },
            anchor=anchor,
            now_dt=now_dt,
        )
        self.assertGreaterEqual(res["continuation_edge_usd"], 5.0)
        self.assertEqual(res["recommended_action"], "sim_runner_extension")

        # Verify fee_roundtrip = 0.08 (not 1.30) & theta_headroom triggers compounded rotation
        rot = evaluate_compounded_rotation_opportunity(
            held_symbol="O",
            held_contract_id="cid-held-o",
            held_mid=1.70,
            held_bid=1.68,
            held_ask=1.72,
            held_qty=1,
            held_dte_days=25.0,
            held_cont_edge_usd=-2.0,
            held_cluster="finance_reit",
            held_delta_usd=200.0,
            held_theta_usd=4.0,
            replacement_candidates=[
                {
                    "contract_id": "cid-rep-xlf",
                    "symbol": "XLF",
                    "theme": "traditional_banking",
                    "sniper_qualified": True,
                    "gpu_mc_pop": 0.58,
                    "bid": 1.50,
                    "ask": 1.54,
                    "maker_entry_price": 1.51,
                    "dte_days": 20.0,
                    "calibrated_ev_usd": 28.0,
                    "greeks": {"delta": -0.45, "theta": -0.035},
                }
            ],
            pool_headroom_usd=1500.0,  # Pool NOT binding
            theta_headroom_usd=1.0,    # Theta IS binding ($3.50 > $1.00 headroom, and freeing $4.00 makes it fit!)
        )
        self.assertTrue(rot["constraint_binding"])
        self.assertEqual(rot["binding_reason"], "theta_headroom")
        self.assertTrue(rot["dominates_held"])
        # exit_half_spread (2.0) + entry_slip (max(1.0, 0.35*4.0=1.4)) + fee_roundtrip (0.08) = 3.48 (was 4.70 with $1.30 fee!)
        self.assertAlmostEqual(rot["switch_cost_usd"], 3.48, places=2)

    def test_10_pdt_tiered_sim_peak_harvest_t1_vs_t0_and_stoikov_maker_peg(self) -> None:
        now_dt = datetime(2026, 11, 18, 16, 0, 0, tzinfo=timezone.utc)
        entry_dt = datetime(2026, 11, 17, 15, 0, 0, tzinfo=timezone.utc)
        anchor = {
            "anchor_id": "anc-pdt-tier",
            "entry_ts": entry_dt.isoformat(),
            "entry_spot": 50.0,
            "entry_iv": 0.30,
            "pre_gpu_mc_pop": 0.56,
            "strike": 50.0,
            "dte_at_entry": 20.0,
            "entry_delta": 0.50,
        }
        traj = [{"observed_at": (now_dt - timedelta(minutes=15)).isoformat(), "directional_z": 0.90, "live_pop": 0.52, "live_pathwise_ev": 8.0}]
        gpu_fade = {"spot": 50.10, "gpu_ref_spot": 50.10, "gpu_mc_price": 1.48, "gpu_mc_pop": 0.28, "gpu_pathwise_ev": -12.0, "gpu_stopped_cvar99": -45.0}

        # +9.3% bid ($1.64 vs $1.50 entry, +$14 profit): T+1 PDT-free HARVESTS (>= +8% bid), T+0 PDT-consuming HOLDS (< +18% & < $25)!
        eval_t1 = evaluate_held_option_sim_vs_reality(
            contract_id="cid-t1", symbol="PFE", option_type="call", strike=50.0, dte_days=19.0,
            entry_premium=1.50, quantity=1, bid=1.64, ask=1.70, spot=50.10, iv=0.30,
            delta=0.45, gamma=0.03, theta=-0.03, vega=0.04, peak_mark=1.66,
            gpu_research=gpu_fade, anchor=anchor, recent_trajectory=traj, now_dt=now_dt,
            is_overnight_exempt=True,
        )
        eval_t0 = evaluate_held_option_sim_vs_reality(
            contract_id="cid-t0", symbol="PFE", option_type="call", strike=50.0, dte_days=19.0,
            entry_premium=1.50, quantity=1, bid=1.64, ask=1.70, spot=50.10, iv=0.30,
            delta=0.45, gamma=0.03, theta=-0.03, vega=0.04, peak_mark=1.66,
            gpu_research=gpu_fade, anchor=anchor, recent_trajectory=traj, now_dt=now_dt,
            is_overnight_exempt=False,
        )
        self.assertEqual(eval_t1["recommended_action"], "sim_peak_harvest")
        self.assertEqual(eval_t1["pdt_tier"], "t1_pdt_free")
        self.assertEqual(eval_t0["recommended_action"], "hold")
        self.assertEqual(eval_t0["pdt_tier"], "t0_pdt_consuming")

        # T+0 DOES harvest once gain >= +18% ($1.78 vs $1.50 = +18.7% / +$28)!
        eval_t0_big = evaluate_held_option_sim_vs_reality(
            contract_id="cid-t0", symbol="PFE", option_type="call", strike=50.0, dte_days=19.0,
            entry_premium=1.50, quantity=1, bid=1.78, ask=1.82, spot=50.10, iv=0.30,
            delta=0.45, gamma=0.03, theta=-0.03, vega=0.04, peak_mark=1.80,
            gpu_research=gpu_fade, anchor=anchor, recent_trajectory=traj, now_dt=now_dt,
            is_overnight_exempt=False,
        )
        self.assertEqual(eval_t0_big["recommended_action"], "sim_peak_harvest")

        # Verify T+1 sim_peak_harvest uses Stoikov maker peg in monitor_options when smart exit peg is enabled
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cid_t1 = "cid-t1-stoikov"
            now_live_dt = datetime.now(timezone.utc)
            entry_live_dt = now_live_dt - timedelta(days=1, hours=1)
            now_iso = now_live_dt.isoformat()
            exp_d = (now_live_dt.date() + timedelta(days=20)).isoformat()
            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid_t1, "bid_price": "1.64", "ask_price": "1.74", "delta": "0.45", "gamma": "0.03", "theta": "-0.03", "vega": "0.04", "implied_volatility": "0.30", "updated_at": now_iso}}]}
                if tool == "get_option_quotes"
                else ({"order_checks": {}} if tool == "review_option_order" else {"order": {"id": "ord-t1-peg", "state": "queued"}})
            )
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl._sim_anchors_bootstrapped = True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.config["t0_harvest_min_bid_pnl_frac"] = 0.18
            ctrl.config["t0_harvest_min_profit_usd"] = 25.0
            mem_db = root / "database" / "trading_memory.db"
            record_pretrade_option_anchor(
                mem_db, contract_id=cid_t1, symbol="PFE", option_type="call", strike=50.0, expiration_date=exp_d,
                quantity=1, limit_price=1.50, candidate={"spot": 50.0, "iv": 0.30, "gpu_mc_pop": 0.56},
                entry_ts=entry_live_dt.isoformat(),
            )
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute(
                    "INSERT INTO option_sim_trajectories (contract_id, observed_at, elapsed_minutes, spot, bid, ask, mid_mark, directional_z, live_pop, live_pathwise_ev, recommended_action) VALUES (?, ?, 90.0, 50.3, 1.66, 1.76, 1.71, 0.90, 0.52, 8.0, 'hold')",
                    (cid_t1, (now_live_dt - timedelta(minutes=15)).isoformat()),
                )
            ctrl.ledger.set("option_discovery", {"observed_at": now_iso, "candidates": [{"contract_id": cid_t1, "symbol": "PFE", **gpu_fade}]})
            account = {
                "complete": True, "exposure_complete": True, "observed_at": now_iso,
                "equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "positions": {},
                "enable_smart_exit_peg": True,
                "option_positions": {
                    cid_t1: {
                        "symbol": "PFE", "side": "long", "quantity": 1, "average_premium": 1.50,
                        "expiration_date": exp_d, "option_type": "call", "strike_price": 50.0,
                        "created_at": entry_live_dt.isoformat(), "enable_sim_vs_reality": True,
                    }
                },
                "quotes": {"PFE": {"bid": 50.09, "ask": 50.11, "last_trade_price": 50.10}},
                "orders": [],
            }
            session = {"is_open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_live_dt.date().isoformat(), "open_time": (now_live_dt - timedelta(hours=2)).isoformat(), "close": (now_live_dt + timedelta(hours=3)).isoformat()}
            exits = ctrl.monitor_options(account, session)
            self.assertEqual(len(exits), 1)
            self.assertEqual(exits[0]["sim_action"], "sim_peak_harvest")
            self.assertEqual(exits[0]["peg_stage"], "maker_stage1")
            self.assertGreater(exits[0]["limit_price"], 1.64)  # Stoikov maker peg strictly improves above $1.64 bid!
            self.assertLess(exits[0]["limit_price"], 1.74)

    def test_11_ci_proto_symmetric_vol_shrinkage_brier_drift_gate_and_stale_horizon_demotion(self) -> None:
        # 1. Symmetric upside vol attenuation prevents huge fake ci_option_ev_usd on 30 DTE options
        ci_spike = {
            "spot": 50.0,
            "q10": 49.4, "q20": 49.6, "q30": 49.75, "q40": 49.88, "q50": 50.0,
            "q60": 50.12, "q70": 50.25, "q80": 50.4, "q90": 50.6,
            "vol_current": 0.20,
            "vol_q10": 0.26, "vol_q50": 0.29, "vol_q90": 0.35,  # +45% 1h vol spike!
        }
        ci_flat = {**ci_spike, "vol_q10": 0.20, "vol_q50": 0.20, "vol_q90": 0.20}
        rep_spike = reprice_option_ci_quantiles(ci_spike, spot=50.0, strike=50.0, dte_days=30.0, iv=0.35, option_type="call", horizon_trading_hrs=1.0)
        rep_flat = reprice_option_ci_quantiles(ci_flat, spot=50.0, strike=50.0, dte_days=30.0, iv=0.35, option_type="call", horizon_trading_hrs=1.0)
        # Upside inflation on 30 DTE must be symmetrically shrunk by w_h (~0.086), NOT +$40-$59 unattenuated!
        diff_usd = (rep_spike["opt_mean_60m"] - rep_flat["opt_mean_60m"]) * 100.0
        self.assertGreater(diff_usd, 0.0)
        self.assertLess(diff_usd, 12.0, f"Symmetric w_h shrinkage must prevent fake vol-inflation EV (got +${diff_usd:.2f})")

        # 2. Brier > 0 directional gate while keeping CRPS > 0.005 for quantile width
        self.assertGreater(compute_effective_weight(crps_skill=0.02, brier_skill=-0.04, coverage_80=0.80, resolved_n=60), 0.0)
        self.assertEqual(compute_directional_weight(crps_skill=0.02, brier_skill=-0.04, coverage_80=0.80, resolved_n=60), 0.0)
        self.assertGreater(compute_directional_weight(crps_skill=0.02, brier_skill=0.03, coverage_80=0.80, resolved_n=60), 0.0)

        # 3. Stale-horizon auto-demotion (> 24h old -> SHADOW, w_eff = 0.0)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mem_db = Path(tmp) / "trading_memory.db"
            ensure_ci_tables(mem_db)
            now_dt = datetime.now(timezone.utc)
            stale_ts = (now_dt - timedelta(days=5)).isoformat()
            fresh_ts = now_dt.isoformat()
            upsert_ci_calibration_state(
                mem_db,
                [
                    {"scope_key": "T2", "horizon_key": "intraday_15m", "updated_at": stale_ts, "resolved_n": 64, "crps_skill": 0.28, "brier_skill": -0.02, "empirical_coverage_80": 0.80, "effective_weight": 1.0, "promotion_mode": "CALIBRATED_LIVE"},
                    {"scope_key": "T2", "horizon_key": "intraday_1h", "updated_at": fresh_ts, "resolved_n": 60, "crps_skill": 0.02, "brier_skill": -0.04, "empirical_coverage_80": 0.80, "effective_weight": 0.23, "promotion_mode": "CALIBRATED_LIVE"},
                ],
            )
            loaded_ro = load_ci_calibration_state(mem_db, max_age_hours=24.0, now_utc=now_dt)
            self.assertEqual(loaded_ro[("T2", "intraday_15m")]["promotion_mode"], "SHADOW")
            self.assertEqual(loaded_ro[("T2", "intraday_15m")]["effective_weight"], 0.0)
            self.assertEqual(loaded_ro[("T2", "intraday_1h")]["promotion_mode"], "CALIBRATED_LIVE")

            demoted = demote_stale_calibration_horizons(mem_db, max_age_hours=24.0, now_utc=now_dt)
            self.assertEqual(demoted, 1)

    def test_12_catalyst_lexical_precedence_despite_single_letter_hygiene_and_syndication_dedup(self) -> None:
        # 1. Negative regulatory/legal & price-action run BEFORE record revenue / launches / expands
        self.assertEqual(classify({"title": "The SEC Is Investigating Nvidia", "body": "Nvidia posted record revenue last quarter and expands AI chips."})[1], -0.7)
        self.assertEqual(classify({"title": "Company faces CEO ouster as it launches new product", "body": ""})[1], -0.7)
        self.assertEqual(classify({"title": "Chipmaker hit with lawsuit and subpoena while expanding capacity", "body": ""})[1], -0.7)
        # 2. Explicit "despite" clause handling
        self.assertEqual(classify({"title": "Nvidia shares turn lower despite record revenue", "body": ""})[1], -0.55)
        self.assertEqual(classify({"title": "Despite record revenue, stock remains under pressure", "body": ""})[1], -0.55)
        self.assertEqual(classify({"title": "Apple beats estimates despite tariff headwinds", "body": ""})[1], 0.4)
        # 3. Single-letter ticker hygiene (O, F, T, C, D)
        self.assertFalse(article_mentions_symbol({"title": "Tech giant plans massive I.P.O. next quarter", "body": ""}, "O", "Realty Income Corporation"))
        self.assertFalse(article_mentions_symbol({"title": "Data I/O president buys $50,798 common stock", "body": ""}, "O", "Realty Income Corporation"))
        self.assertFalse(article_mentions_symbol({"title": "Agree Realty Corporation (ADC) Stock Price", "body": ""}, "O", "Realty Income Corporation"))
        self.assertFalse(article_mentions_symbol({"title": "Omeros (NASDAQ:O - kalkine.ca", "body": ""}, "O", "Realty Income Corporation"))
        self.assertTrue(article_mentions_symbol({"title": "Realty Income (NYSE:O) raises monthly dividend", "body": ""}, "O", "Realty Income Corporation"))
        self.assertTrue(article_mentions_symbol({"title": "Realty Income acquires industrial portfolio", "body": ""}, "O", "Realty Income Corporation"))
        self.assertTrue(article_mentions_symbol({"title": "$O reports strong Q3 AFFO", "body": ""}, "O", "Realty Income Corporation"))
        self.assertEqual(article_symbols({"title": "Omeros (NASDAQ:O - kalkine.ca", "body": ""}, [{"symbol": "O", "name": "Realty Income Corporation"}]), [])
        # 4. Syndication dedup strips TradingView & Stocktwits
        self.assertEqual(normalize_headline_for_dedup("Nvidia Q3 Earnings Preview - TradingView"), "nvidia q3 earnings preview")
        self.assertEqual(normalize_headline_for_dedup("Nvidia Q3 Earnings Preview - Stocktwits"), "nvidia q3 earnings preview")

    def test_13_earnings_risk_map_100pct_core_coverage_regression_clamp_and_ollama_hygiene(self) -> None:
        # 1. UniverseWorker covers single-stock equities in options_core_universe (including MARA) while skipping ETFs
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_isolated_controller(
                root,
                extra_cfg={
                    "options_core_universe": ["XLF", "SLV", "MARA", "O", "PFE"],
                    "symbols": ["SPY", "QQQ"],
                },
            )
            checked_syms = []

            class _EarnBroker:
                schemas = {"get_earnings_results": {}}

                def call(self, name, args):
                    if name == "get_earnings_results":
                        checked_syms.append(args["symbol"])
                        return {"results": []}
                    return {}

                def pages(self, *_a, **_kw):
                    return []

            uw = UniverseWorker(root, broker=_EarnBroker())
            uw.cycle()
            self.assertEqual(set(checked_syms), {"MARA", "O", "PFE"})
            erm = uw.ledger.get("earnings_risk_map") or {}
            self.assertTrue({"MARA", "O", "PFE"}.issubset(set(erm.keys())))
            self.assertNotIn("XLF", erm)
            self.assertNotIn("SLV", erm)

        # 2. service.py resets min_catalyst_score=0.70 and is_default=True on negative-Sharpe options regression
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            ctrl = _make_isolated_controller(root)
            mem_db = root / "database" / "trading_memory.db"
            persist_calibrated_parameters(
                RegressionParameters(
                    strategy_name=DEFAULT_STRATEGY_OPTIONS,
                    calibrated_at=utcnow(),
                    min_catalyst_score=0.75,
                    rapid_tp_pct=35.0,
                    post_spike_dip_exit_pct=8.0,
                    stop_loss_pct=25.0,
                    win_rate=0.32,
                    profit_factor=0.65,
                    sharpe_ratio=-2.55,
                    sample_count=231,
                ),
                db_path=mem_db,
                sync_control_state=False,
            )
            p_opt = ctrl.get_calibrated_parameters(DEFAULT_STRATEGY_OPTIONS, force_refresh=True)
            self.assertAlmostEqual(p_opt["min_catalyst_score"], 0.70, places=3)
            self.assertTrue(p_opt["is_default"])
            self.assertTrue(p_opt.get("rejected_negative_fit"))
            self.assertAlmostEqual(p_opt["stop_loss_pct"], 30.0, places=2)

            # Verify DEFAULT_SEDIMENT_DB resolves to database/sediment_ledger.db when present
            if (REPO_ROOT / "database" / "sediment_ledger.db").exists():
                self.assertEqual(DEFAULT_SEDIMENT_DB, REPO_ROOT / "database" / "sediment_ledger.db")

            # Verify negative-Sharpe regression run does NOT overwrite control.db state
            ctrl_db_p = root / "database" / "control.db"
            eng = WeekendHistoricalRegressionEngine(
                trading_memory_db=mem_db,
                discovery_db=root / "database" / "discovery.db",
                control_db=ctrl_db_p,
            )
            neg_win = RegressionParameters(
                strategy_name=DEFAULT_STRATEGY_OPTIONS,
                calibrated_at=utcnow(),
                min_catalyst_score=0.75,
                rapid_tp_pct=35.0,
                post_spike_dip_exit_pct=8.0,
                stop_loss_pct=25.0,
                win_rate=0.30,
                profit_factor=0.60,
                sharpe_ratio=-2.50,
                sample_count=100,
                metadata_json=json.dumps({"oos_profit_factor": 0.55}),
            )
            with patch.object(eng, "run_grid_search", return_value=(neg_win, [])):
                eng.run_regression_cycle(strategy_name=DEFAULT_STRATEGY_OPTIONS)
            self.assertIsNone(Ledger(ctrl_db_p).get("campaign_regression_parameters"))

        # 3. portfolio_greeks maps all 36 core chains + discovery_scheduler.ps1 quiets ollama stderr
        cfg_prod = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8"))
        for sym in cfg_prod["options_core_universe"]:
            self.assertIn(sym, DEFAULT_SYMBOL_CLUSTER_MAP, f"{sym} missing from DEFAULT_SYMBOL_CLUSTER_MAP")
            self.assertNotEqual(resolve_symbol_cluster(sym, cfg_prod), "unclassified")

        ps_text = (REPO_ROOT / "discovery_scheduler.ps1").read_text(encoding="utf-8")
        self.assertIn("$env:OLLAMA_DEBUG = '0'", ps_text)
        self.assertIn("$env:OLLAMA_LOG_LEVEL = 'ERROR'", ps_text)
        self.assertIn("$env:GIN_MODE = 'release'", ps_text)
        self.assertIn("'NUL'", ps_text)

    def test_14_adversarial_edge_cases_review_hardening(self) -> None:
        from trading_control.portfolio_greeks import PortfolioGreekEngine
        from engine.weekend_historical_regression import load_calibrated_regression_parameters
        import numpy as np

        # 1. Compound hyphenated "Despite ..." & severe regulatory precedence over PR launch/expansion verbs
        self.assertEqual(classify({"title": "Despite Post-Earnings Sell-Off, Analysts Upgrade Nvidia", "body": ""}), ("analyst", 0.50))
        self.assertEqual(classify({"title": "Nvidia Launches New AI Chip Despite SEC Investigation", "body": ""}), ("risk", -0.7))
        self.assertEqual(classify({"title": "Company Expands Store Footprint Despite DOJ Fraud Probe", "body": ""}), ("risk", -0.7))
        self.assertEqual(classify({"title": "Stock Surges Despite Soft Demand", "body": ""})[1], 0.45)

        # 2. Single-letter ticker apostrophe/preferred/surname false-positive rejection
        self.assertFalse(article_mentions_symbol({"title": "$O'Reilly Automotive beats Q3 estimates", "body": ""}, "O", "Realty Income Corporation"))
        self.assertFalse(article_mentions_symbol({"title": "Preferred Series A (NYSE:O-PR-A) dividend declared", "body": ""}, "O", "Realty Income Corporation"))
        self.assertFalse(article_mentions_symbol({"title": "Harrison Ford stars in new movie", "body": ""}, "F", "Ford Motor Company"))
        self.assertEqual(article_symbols({"title": "Harrison Ford stars in new movie", "body": ""}, [{"symbol": "F", "name": "Ford Motor Company"}]), [])
        self.assertTrue(article_mentions_symbol({"title": "Ford Motor reports Q3 deliveries", "body": ""}, "F", "Ford Motor Company"))

        # 3. PortfolioGreekEngine.evaluate_greek_admission enforces cluster cap via resolve_symbol_cluster without explicit themes
        eng_g = PortfolioGreekEngine({})
        intent_eem = OrderIntent(
            ref_id="r-eem", account_number="YOUR_RH_ACCOUNT_ID", asset="option", symbol="EEM", side="buy",
            quantity=1, limit_price=2.0, effect="open", strategy_id="s", model_version="v",
            theme=None, planned_loss=200.0, maximum_loss=200.0, expected_net_profit=20.0,
            quote={"dte": 20, "delta": 0.45, "theta": -0.02, "spot": 55.0, "delta_usd": 400.0},
        )
        acct_g = {
            "equity": 3415.0, "cash": 2500.0,
            "option_positions": {
                "c1": {"symbol": "EWZ", "quantity": 3, "side": "long", "average_premium": 2.0, "market_value": 600.0, "cost_basis": 600.0, "delta": 0.45, "theta": -0.01, "spot": 30.0, "delta_usd": 400.0}
            },
        }
        greeks_g = eng_g.calculate_portfolio_greeks(acct_g)
        ok_g, rsn_g, _ = eng_g.evaluate_greek_admission(greeks_g, intent_eem, acct_g, regime="BULL")
        self.assertFalse(ok_g)
        self.assertIn("emerging_markets_etf", rsn_g)

        # 4. evaluate_compounded_rotation_opportunity with explicit held_theta_usd=0.0 does NOT bind on theta_headroom
        rot_zero = evaluate_compounded_rotation_opportunity(
            held_symbol="O", held_contract_id="cid-o", held_mid=1.70, held_bid=1.68, held_ask=1.72,
            held_qty=1, held_dte_days=25.0, held_cont_edge_usd=-2.0, held_cluster="finance_reit",
            held_delta_usd=200.0, held_theta_usd=0.0,
            replacement_candidates=[{
                "contract_id": "cid-xlf", "symbol": "XLF", "theme": "traditional_banking",
                "sniper_qualified": True, "gpu_mc_pop": 0.58, "bid": 1.50, "ask": 1.54,
                "maker_entry_price": 1.51, "dte_days": 20.0, "calibrated_ev_usd": 28.0,
                "greeks": {"delta": -0.45, "theta": -0.050},
            }],
            pool_headroom_usd=1500.0, theta_headroom_usd=1.0,
        )
        self.assertFalse(rot_zero["constraint_binding"])
        self.assertFalse(rot_zero["dominates_held"])

        # 5. fit_option_sim_calibrator: missing entry_ts/exit_ts excluded as undated, and n==15 multi-session Sniper Ridge unaffected by correlated hist_ev
        missing_ts_rows = [{"realized_pnl": -80.0, "pre_gpu_pathwise_ev": 10.0, "pre_mc_fair_ev": 5.0, "entry_bid": 1.5, "entry_ask": 1.55} for _ in range(15)]
        cal_missing = fit_option_sim_calibrator(missing_ts_rows, sniper_mode=True, min_samples=15, sniper_start_ts="2026-11-16")
        self.assertEqual(cal_missing["fit_sample_count"], 0)
        self.assertEqual(cal_missing["excluded_undated"], 15)
        self.assertTrue(cal_missing["prior_fallback"])

        rng = np.random.default_rng(42)
        rows_corr = []
        for idx_c in range(15):
            day_c = 17 + (idx_c // 2)
            pw = float(rng.uniform(-20, 40))
            mc = float(rng.uniform(-10, 25))
            hist = -3.0 * pw + float(rng.normal(0, 5))
            y = 12.0 + 0.80 * pw + 0.20 * mc - 0.50 * 4.0 + float(rng.normal(0, 2))
            rows_corr.append({
                "entry_ts": f"2026-11-{day_c:02d}T15:00:00Z",
                "exit_ts": f"2026-11-{day_c:02d}T17:00:00Z",
                "realized_pnl": y,
                "pre_hist_mean_pnl": hist, "pre_mc_fair_ev": mc, "pre_gpu_pathwise_ev": pw,
                "entry_bid": 1.50, "entry_ask": 1.54,
            })
        cal_corr = fit_option_sim_calibrator(rows_corr, sniper_mode=True, min_samples=15, sniper_start_ts="2026-11-16")
        cal_zero = fit_option_sim_calibrator([{**r, "pre_hist_mean_pnl": 0.0} for r in rows_corr], sniper_mode=True, min_samples=15, sniper_start_ts="2026-11-16")
        self.assertFalse(cal_corr["prior_fallback"])
        self.assertEqual(cal_corr["weights"], cal_zero["weights"])

        # 6. Negative-Sharpe regression run preserves positive incumbent in trading_memory.db & control.db
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tp = Path(tmp)
            mem_db = tp / "trading_memory.db"
            ctrl_db = tp / "control.db"
            disc_db = tp / "discovery.db"
            persist_calibrated_parameters(
                RegressionParameters(
                    strategy_name=DEFAULT_STRATEGY_OPTIONS,
                    calibrated_at="2026-11-10T00:00:00+00:00",
                    min_catalyst_score=0.68, rapid_tp_pct=35.0, post_spike_dip_exit_pct=10.0, stop_loss_pct=28.0,
                    win_rate=0.62, profit_factor=1.85, sharpe_ratio=1.65, sample_count=120,
                ),
                db_path=mem_db, control_db_path=ctrl_db, sync_control_state=True,
            )
            eng_r = WeekendHistoricalRegressionEngine(trading_memory_db=mem_db, discovery_db=disc_db, control_db=ctrl_db)
            neg_win = RegressionParameters(
                strategy_name=DEFAULT_STRATEGY_OPTIONS,
                calibrated_at="2026-11-18T00:00:00+00:00",
                min_catalyst_score=0.75, rapid_tp_pct=35.0, post_spike_dip_exit_pct=8.0, stop_loss_pct=25.0,
                win_rate=0.30, profit_factor=0.60, sharpe_ratio=-2.50, sample_count=100,
                metadata_json=json.dumps({"oos_profit_factor": 0.55}),
            )
            with patch.object(eng_r, "run_grid_search", return_value=(neg_win, [])):
                eng_r.run_regression_cycle(strategy_name=DEFAULT_STRATEGY_OPTIONS)
            loaded = load_calibrated_regression_parameters(mem_db, DEFAULT_STRATEGY_OPTIONS, control_db_path=ctrl_db)
            self.assertAlmostEqual(loaded["sharpe_ratio"], 1.65, places=2)
            self.assertAlmostEqual(loaded["min_catalyst_score"], 0.68, places=2)

        # 7. Adverse spot move (-0.32% within 0.35% drift band) shifts gpu_pathwise_ev too, rejecting overpriced call
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=20)).isoformat()
            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": "cid-adv", "bid_price": "1.98", "ask_price": "2.02", "delta": "0.50", "gamma": "0.02", "theta": "-0.02", "vega": "0.04", "implied_volatility": "0.28", "updated_at": now_s}}]}
                if tool == "get_option_quotes"
                else ({"order_checks": {}} if tool == "review_option_order" else {"order": {"id": "ord-adv", "state": "queued"}})
            )
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set(
                "option_sim_calibration",
                {"sample_count": 0, "sniper_mode": True, "prior_fallback": True, "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.35, "gpu_pathwise_ev": 0.65, "spread_usd": -0.50}},
            )
            ctrl.ledger.set(
                "option_discovery",
                {
                    "observed_at": now_s,
                    "execution_eligible": True,
                    "candidates": [{
                        "contract_id": "cid-adv", "symbol": "PFE", "type": "call", "strike": 50.0,
                        "spot": 50.0, "gpu_ref_spot": 50.0, "gpu_priced_at": now_s,
                        "expiration": exp_d, "dte_days": 20, "bid": 1.98, "ask": 2.02, "maker_entry_price": 1.99,
                        "spread_fraction": 0.020, "multiplier": 100.0,
                        "greeks": {"delta": 0.50, "gamma": 0.02, "theta": -0.02, "iv": 0.28}, "iv": 0.28,
                        "gpu_mc_price": 2.04, "gpu_mc_pop": 0.55, "gpu_pathwise_ev": 8.0, "gpu_mc_ev": 8.0,
                        "calibrated_ev_usd": 8.0, "calibrated_position_ev_usd": 8.0,
                        "execution_eligible": True, "sniper_qualified": True, "is_sweet_spot_manifold": True,
                        "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00},
                    }],
                },
            )
            acct_adv = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "option_level": "option_level_2",
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "positions": {}, "option_positions": {}, "orders": [],
                "quotes": {"PFE": {"bid": 49.83, "ask": 49.85, "last_trade_price": 49.84}},  # -0.32% adverse spot move!
            }
            sess = {"open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat()}
            with patch("trading_control.service.market_session", return_value=sess):
                props_adv = ctrl.screen_entries(acct_adv)
            self.assertEqual(props_adv, [], "Adverse -0.32% spot move drops fair & pathwise EV below Sniper hurdle and must reject")

        # 8. OptionsWorker excludes non-core cached BIDU, skips stale 90m cached core quotes on GPU, and defers GPU on CUDA lock timeout
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_isolated_controller(root, extra_cfg={"options_core_universe": ["XLF", "PFE"], "symbols": ["SPY", "QQQ"], "sniper_gpu_batch_cap": 1})
            store = DiscoveryStore(root / "database" / "discovery.db")
            ledger = Ledger(root / "database" / "control.db")
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            old_90m_s = (now_dt - timedelta(minutes=90)).isoformat()
            exp_d = (now_dt.date() + timedelta(days=20)).isoformat()
            ledger.set("account", {"equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "positions": {}, "option_positions": {}, "quotes": {}})
            # Non-core BIDU + stale 90m-old PFE in discovery.db
            store.research("option_research", "cid-bidu-noncore", {
                "contract_id": "cid-bidu-noncore", "symbol": "BIDU", "type": "put", "strike": 90.0, "spot": 90.5,
                "bid": 2.00, "ask": 2.06, "spread_fraction": 0.0295, "open_interest": 1000, "expiration": exp_d,
                "dte_days": 20, "greeks": {"delta": -0.45, "gamma": 0.04, "theta": -0.03, "iv": 0.35}, "iv": 0.35,
                "liquidity_qualified": True, "observed_at": old_90m_s, "quote_at": old_90m_s, "underlying_r1": -0.08,
                "long_maximum_loss_before_fees": 206.0, "multiplier": 100.0,
            }, updated_at=now_s)
            store.research("option_research", "cid-pfe-stale90m", {
                "contract_id": "cid-pfe-stale90m", "symbol": "PFE", "type": "put", "strike": 28.0, "spot": 28.10,
                "bid": 1.40, "ask": 1.44, "spread_fraction": 0.028, "open_interest": 3000, "expiration": exp_d,
                "dte_days": 20, "greeks": {"delta": -0.45, "gamma": 0.05, "theta": -0.02, "iv": 0.28}, "iv": 0.28,
                "liquidity_qualified": True, "observed_at": old_90m_s, "quote_at": old_90m_s, "underlying_r1": -0.09,
                "long_maximum_loss_before_fees": 144.0, "multiplier": 100.0,
            }, updated_at=now_s)

            class _B8:
                schemas = {}
                def call(self, name, args):
                    if name == "get_equity_quotes":
                        return {"results": [{"quote": {"symbol": "XLF", "bid_price": "50.0", "ask_price": "50.02", "last_trade_price": "50.01", "previous_close": "49.80", "venue_bid_time": now_s, "venue_ask_time": now_s, "state": "active", "has_traded": True}}]}
                    if name == "get_option_chains":
                        if args["underlying_symbol"] == "PFE":
                            raise RuntimeError("PFE not fetched this cycle")
                        return {"chains": [{"id": "ch-XLF", "can_open_position": True, "expiration_dates": [exp_d], "min_ticks": {"below_tick": "0.01", "above_tick": "0.05", "cutoff_price": "3.00"}}]}
                    if name == "get_option_quotes":
                        return {"results": [{"quote": {"instrument_id": "cid-xlf-fresh", "bid_price": "1.60", "ask_price": "1.64", "delta": "-0.45", "gamma": "0.04", "theta": "-0.02", "vega": "0.04", "implied_volatility": "0.25", "open_interest": 3000, "volume": 500, "updated_at": now_s}}]}
                    return {}
                def pages(self, name, args, field, max_pages=100):
                    return [{"id": "cid-xlf-fresh", "chain_symbol": "XLF", "type": "put", "strike_price": "50.0", "expiration_date": exp_d, "trade_value_multiplier": "100.0"}]

            priced_spots = []
            class _P8:
                device = "cuda:0"
                def fit_iv_smile_manifold(self, *_a, **_k): return {}
                def condition_parameters(self, **_k): return (0.045, 2.0, 0.0)
                def price_contracts_batched(self, specs, **_k):
                    for s in specs:
                        priced_spots.append(s["spot"])
                    return [{"mc_price": s["ask"] + 0.1, "lsm_price": s["ask"] + 0.1, "early_exercise_premium": 0.0, "first_passage_tp_pop": 0.55, "mc_pop": 0.55, "phys_pop": 0.55, "stop_out_prob": 0.25, "optimal_tp_pct": 35.0, "pathwise_ev_dollars": 10.0, "cvar_99": -100.0, "stopped_cvar_99": -40.0, "vanna": 0.0, "charm": 0.0, "vomma": 0.0, "device": "cuda"} for s in specs]

            w8 = OptionsWorker(root, broker=_B8())
            w8._get_or_create_pricer = lambda: _P8()
            with patch("trading_control.calendar.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"}):
                w8.cycle()
            od8 = ledger.get("option_discovery") or {}
            syms8 = [c.get("symbol") for c in (od8.get("candidates") or [])]
            self.assertNotIn("BIDU", syms8)
            # Only fresh XLF (spot 50.01) priced on GPU, NOT stale 90m-old PFE (spot 28.10)!
            self.assertEqual([round(x, 2) for x in priced_spots], [50.01])

            # Verify CUDA burst is deferred (never launched concurrently!) when cuda_gpu_burst_lock times out on CUDA device
            @contextmanager
            def _fake_lock_timeout(*_a, **_kw):
                yield False

            priced_spots.clear()
            with patch("trading_control.options_worker.cuda_gpu_burst_lock", _fake_lock_timeout), \
                 patch("trading_control.calendar.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"}):
                h_def = w8.cycle()
            self.assertEqual(priced_spots, [], "CUDA burst must defer rather than run concurrently when cuda_gpu_burst_lock times out")
            self.assertIn("gpu_lock_deferred", h_def.get("errors") or {})

        # 9. OptionsWorker 4h exponential recency half-life does not let 9 stale 18h catalysts dilute 1 fresh breaking bearish catalyst
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_isolated_controller(root, extra_cfg={"options_core_universe": ["XLF", "PFE"], "symbols": ["SPY", "QQQ"]})
            store = DiscoveryStore(root / "database" / "discovery.db")
            ledger = Ledger(root / "database" / "control.db")
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            stale_18h = (now_dt - timedelta(hours=18)).isoformat()
            exp_cat = (now_dt + timedelta(hours=24)).isoformat()
            store.catalyst("XLF", "llm_risk", -0.80, 0.90, {"article_id": "fresh-0"}, exp_cat, key="llm:fresh-0:XLF", observed_at=now_s)
            for idx_old in range(9):
                store.catalyst("XLF", "llm_news", 0.20, 0.50, {"article_id": f"old-{idx_old}"}, exp_cat, key=f"llm:old-{idx_old}:XLF", observed_at=stale_18h)
            ledger.set("account", {"equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "positions": {}, "option_positions": {}, "quotes": {}})
            w_cat = OptionsWorker(root, broker=MagicMock(schemas={}))
            w_cat.broker.call.return_value = {"results": []}
            with patch("trading_control.calendar.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"}):
                h_cat = w_cat.cycle()
            # XLF must be prioritized first in selected_underlyings via bearish_cat_syms despite 9 stale 18h-old articles
            self.assertEqual(h_cat["selected_underlyings"][0], "XLF")

        # 10. monitor_options is_overnight_exempt uses session open_time (handles deterministic future-session test even when <8h wall-clock elapsed)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cid_fut = "cid-fut-ov"
            # Position opened at 15:00 ET today, evaluated against tomorrow's RTH session (open_time 09:30 ET tomorrow)
            import zoneinfo as _zi
            ny_tz = _zi.ZoneInfo("America/New_York")
            now_et = datetime.now(ny_tz)
            created_today_1500 = datetime(now_et.year, now_et.month, now_et.day, 15, 0, tzinfo=ny_tz).astimezone(timezone.utc)
            next_day = now_et.date() + timedelta(days=1)
            next_open = datetime(next_day.year, next_day.month, next_day.day, 9, 30, tzinfo=ny_tz).astimezone(timezone.utc)
            next_close = datetime(next_day.year, next_day.month, next_day.day, 16, 0, tzinfo=ny_tz).astimezone(timezone.utc)
            now_s = datetime.now(timezone.utc).isoformat()
            exp_d = (next_day + timedelta(days=20)).isoformat()
            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid_fut, "bid_price": "1.64", "ask_price": "1.74", "delta": "0.45", "gamma": "0.03", "theta": "-0.03", "vega": "0.04", "implied_volatility": "0.30", "updated_at": now_s}}]}
                if tool == "get_option_quotes"
                else ({"order_checks": {}} if tool == "review_option_order" else {"order": {"id": "ord-fut-peg", "state": "queued"}})
            )
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl._sim_anchors_bootstrapped = True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.config["t0_harvest_min_bid_pnl_frac"] = 0.18
            ctrl.config["t0_harvest_min_profit_usd"] = 25.0
            mem_db = root / "database" / "trading_memory.db"
            record_pretrade_option_anchor(
                mem_db, contract_id=cid_fut, symbol="PFE", option_type="call", strike=50.0, expiration_date=exp_d,
                quantity=1, limit_price=1.50, candidate={"spot": 50.0, "iv": 0.30, "gpu_mc_pop": 0.56},
                entry_ts=created_today_1500.isoformat(),
            )
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute(
                    "INSERT INTO option_sim_trajectories (contract_id, observed_at, elapsed_minutes, spot, bid, ask, mid_mark, directional_z, live_pop, live_pathwise_ev, recommended_action) VALUES (?, ?, 90.0, 50.3, 1.66, 1.76, 1.71, 0.90, 0.52, 8.0, 'hold')",
                    (cid_fut, (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat()),
                )
            gpu_fade = {"spot": 50.10, "gpu_ref_spot": 50.10, "gpu_mc_price": 1.48, "gpu_mc_pop": 0.28, "gpu_pathwise_ev": -12.0, "gpu_stopped_cvar99": -45.0}
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "candidates": [{"contract_id": cid_fut, "symbol": "PFE", **gpu_fade}]})
            acct_fut = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "positions": {},
                "enable_smart_exit_peg": True,
                "option_positions": {
                    cid_fut: {
                        "symbol": "PFE", "side": "long", "quantity": 1, "average_premium": 1.50,
                        "expiration_date": exp_d, "option_type": "call", "strike_price": 50.0,
                        "created_at": created_today_1500.isoformat(), "enable_sim_vs_reality": True,
                    }
                },
                "quotes": {"PFE": {"bid": 50.09, "ask": 50.11, "last_trade_price": 50.10}},
                "orders": [],
            }
            sess_fut = {"is_open": True, "is_extended": False, "market_hours": "regular_hours", "session": next_day.isoformat(), "open_time": next_open.isoformat(), "close": next_close.isoformat()}
            exits_fut = ctrl.monitor_options(acct_fut, sess_fut)
            self.assertEqual(len(exits_fut), 1, "Next-session RTH open_time must recognize prior-day 15:00 ET trade as T+1 overnight exempt")
            self.assertEqual(exits_fut[0]["sim_action"], "sim_peak_harvest")
            self.assertEqual(exits_fut[0]["peg_stage"], "maker_stage1")

    # =========================================================================
    # ROUND-2 P0-1..P0-4 & P1-1..P1-4 ADVERSARIAL REMEDIATION TESTS
    # =========================================================================

    def test_15_p01_stage2_stepup_ds0_pathwise_ev_and_ci_fair_delta_gamma(self) -> None:
        """P0-1: Unconditional entry-cost delta adjustment to gpu_pathwise_ev even at dS == 0 + delta-gamma ci_fair."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=20)).isoformat()
            cid = "cid-ds0-stepup"

            # Spot unchanged (dS == 0: 50.0 -> 50.0), BUT option quote jumped / Stage-2 limit stepped up from 1.92 -> 2.02 (+$10 entry cost!)
            def _broker_call(tool, args):
                if tool == "get_option_quotes":
                    return {
                        "results": [{
                            "quote": {
                                "instrument_id": cid,
                                "bid_price": "2.00",
                                "ask_price": "2.06",
                                "delta": "0.50",
                                "gamma": "0.04",
                                "theta": "-0.025",
                                "vega": "0.04",
                                "implied_volatility": "0.28",
                                "updated_at": now_s,
                            }
                        }]
                    }
                if tool == "review_option_order":
                    return {"order_checks": {}}
                if tool == "place_option_order":
                    return {"order": {"id": "ord-unexpected", "state": "queued"}}
                return {}

            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = _broker_call
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set(
                "option_sim_calibration",
                {"sample_count": 0, "sniper_mode": True, "prior_fallback": True, "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.35, "gpu_pathwise_ev": 0.65, "spread_usd": -0.50}},
            )
            # GPU priced at maker_entry_price=1.92 (gpu_ref_maker_px=1.92), gpu_mc_price=2.04, gpu_pathwise_ev=+8.0
            # Live bid=2.00, ask=2.06 -> limit_px=2.02 -> entry cost rose +$10 -> adj_pw_ev = 8.0 - 10.0 = -2.0!
            # Also attach negative-Brier ci_option_fair_value=2.50 which MUST be zero-weighted and NOT rescue EV!
            cand = {
                "contract_id": cid, "symbol": "PFE", "type": "call", "strike": 50.0,
                "spot": 50.0, "gpu_ref_spot": 50.0, "gpu_priced_at": now_s,
                "expiration": exp_d, "dte_days": 20, "bid": 1.90, "ask": 1.96,
                "maker_entry_price": 1.92, "gpu_ref_maker_px": 1.92,
                "spread_fraction": 0.030, "multiplier": 100.0,
                "greeks": {"delta": 0.50, "gamma": 0.04, "theta": -0.025, "iv": 0.28}, "iv": 0.28,
                "gpu_mc_price": 2.04, "gpu_mc_pop": 0.55, "gpu_pathwise_ev": 8.0, "gpu_mc_ev": 8.0,
                "ci_option_fair_value": 2.50, "ci_effective_weight": 0.80, "ci_brier_skill": -0.05, "ci_directional_weight": 0.0,
                "calibrated_ev_usd": 8.0, "calibrated_position_ev_usd": 8.0,
                "execution_eligible": True, "sniper_qualified": True, "is_sweet_spot_manifold": True,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00},
            }
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [cand]})
            acct = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "option_level": "option_level_2",
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "positions": {}, "option_positions": {}, "orders": [],
                "quotes": {"PFE": {"bid": 49.99, "ask": 50.01, "last_trade_price": 50.00}},  # dS == 0!
            }
            sess = {"open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat()}
            with patch("trading_control.service.market_session", return_value=sess):
                props = ctrl.screen_entries(acct)
            self.assertEqual(props, [], "dS == 0 entry-cost jump (+$10) must reduce adj_pw_ev & reject below Sniper hurdle")

            # Now test positive-Brier ci_fair delta-gamma live adjustment: spot moves -0.25% (-0.125),
            # shifting stale ci_option_fair_value=2.03 down by delta*dS (~-0.062 -> 1.968), below limit_px=2.02
            cand_ci_dg = {
                **cand,
                "contract_id": "cid-ci-dg",
                "gpu_ref_maker_px": 2.02,
                "maker_entry_price": 2.02,
                "gpu_mc_price": 1.99,
                "gpu_pathwise_ev": 3.5,
                "ci_option_fair_value": 2.06,
                "ci_ref_spot": 50.0,
                "ci_effective_weight": 0.90,
                "ci_brier_skill": 0.05,
                "ci_directional_weight": 0.90,
            }
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [cand_ci_dg]})
            acct_dn = {**acct, "quotes": {"PFE": {"bid": 49.85, "ask": 49.87, "last_trade_price": 49.86}}}
            with patch("trading_control.service.market_session", return_value=sess):
                props_dn = ctrl.screen_entries(acct_dn)
            self.assertEqual(props_dn, [], "Delta-gamma adjusted ci_fair + gpu_fair on adverse spot move must reject")

    def test_16_p02_gpu_priced_at_preservation_and_missing_ts_rejection(self) -> None:
        """P0-2: _extract_prev_gpu preserves gpu_priced_at from prior observed_at; service.py rejects gpu_priced_at=None."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_isolated_controller(root, extra_cfg={"options_core_universe": ["XLF"], "symbols": ["SPY", "QQQ"], "sniper_gpu_batch_cap": 1})
            store = DiscoveryStore(root / "database" / "discovery.db")
            ledger = Ledger(root / "database" / "control.db")
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            old_2h = (now_dt - timedelta(hours=2)).isoformat()
            exp_d = (now_dt.date() + timedelta(days=20)).isoformat()
            cid_old_gpu = "cid-xlf-old-gpu"
            # Pre-seed an option_research row with GPU fields from 2h ago and NO gpu_priced_at (legacy row)
            store.research(
                "option_research",
                cid_old_gpu,
                {
                    "contract_id": cid_old_gpu, "symbol": "XLF", "type": "put", "strike": 50.0, "spot": 50.0,
                    "bid": 1.60, "ask": 1.64, "spread_fraction": 0.025, "open_interest": 3000,
                    "expiration": exp_d, "dte_days": 20, "greeks": {"delta": -0.45, "gamma": 0.04, "theta": -0.02, "iv": 0.25},
                    "iv": 0.25, "gpu_mc_price": 1.72, "gpu_mc_pop": 0.55, "gpu_pathwise_ev": 9.0, "gpu_mc_ev": 8.0,
                    "observed_at": old_2h, "liquidity_qualified": True,
                },
                updated_at=old_2h,
            )
            ledger.set("account", {"equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "positions": {}, "option_positions": {}, "quotes": {}})

            class _B_NoGpu:
                schemas = {}
                def call(self, name, args):
                    if name == "get_equity_quotes":
                        return {"results": [{"quote": {"symbol": "XLF", "bid_price": "50.00", "ask_price": "50.02", "last_trade_price": "50.01", "previous_close": "50.00", "venue_bid_time": now_s, "venue_ask_time": now_s, "state": "active", "has_traded": True}}]}
                    if name == "get_option_chains":
                        return {"chains": [{"id": "ch-xlf", "can_open_position": True, "expiration_dates": [exp_d], "min_ticks": {"below_tick": "0.01", "above_tick": "0.05", "cutoff_price": "3.00"}}]}
                    if name == "get_option_quotes":
                        return {"results": [{"quote": {"instrument_id": cid_old_gpu, "bid_price": "1.60", "ask_price": "1.64", "delta": "-0.45", "gamma": "0.04", "theta": "-0.02", "vega": "0.04", "implied_volatility": "0.25", "open_interest": 3000, "volume": 500, "updated_at": now_s}}]}
                    return {}
                def pages(self, name, args, field, max_pages=100):
                    if name == "get_option_instruments":
                        return [{"id": cid_old_gpu, "chain_symbol": "XLF", "type": "put", "strike_price": "50.0", "expiration_date": exp_d, "trade_value_multiplier": "100.0"}]
                    return []

            worker = OptionsWorker(root, broker=_B_NoGpu())
            # Force GPU pricer defer so only _extract_prev_gpu runs (no fresh GPU pricing)
            class _CudaPricer:
                device = "cuda:0"
                def fit_iv_smile_manifold(self, *_a, **_kw): return {}
                def condition_parameters(self, **_kw): return (0.045, 2.0, 0.0)
            worker._get_or_create_pricer = lambda: _CudaPricer()
            from contextlib import contextmanager as _cm
            @_cm
            def _locked_out(*_a, **_kw):
                yield False
            with patch("trading_control.options_worker.cuda_gpu_burst_lock", side_effect=_locked_out), \
                 patch("trading_control.calendar.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"}):
                worker.cycle()
            with store.connect() as c:
                saved = json.loads(c.execute("SELECT payload FROM option_research WHERE contract_id=?", (cid_old_gpu,)).fetchone()[0])
            # Brand-new observed_at, BUT gpu_priced_at MUST still be old_2h (never None or overwritten to now_s!)
            self.assertEqual(saved.get("gpu_priced_at"), old_2h)

            # Verify service.py rejects candidate with gpu_priced_at=None (even when observed_at is fresh!)
            broker_s = MagicMock()
            broker_s.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker_s.call.side_effect = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": "cid-null-ts", "bid_price": "1.60", "ask_price": "1.64", "delta": "-0.45", "gamma": "0.04", "theta": "-0.02", "vega": "0.04", "implied_volatility": "0.25", "updated_at": now_s}}]}
                if tool == "get_option_quotes"
                else ({"order_checks": {}} if tool == "review_option_order" else {"order": {"id": "ord-bad", "state": "queued"}})
            )
            ctrl = _make_isolated_controller(root, broker=broker_s)
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set(
                "option_discovery",
                {
                    "observed_at": now_s,
                    "execution_eligible": True,
                    "candidates": [{
                        "contract_id": "cid-null-ts", "symbol": "XLF", "type": "put", "strike": 50.0,
                        "spot": 50.0, "gpu_ref_spot": 50.0, "observed_at": now_s, "gpu_priced_at": None,
                        "expiration": exp_d, "dte_days": 20, "bid": 1.60, "ask": 1.64, "maker_entry_price": 1.61,
                        "spread_fraction": 0.025, "multiplier": 100.0,
                        "greeks": {"delta": -0.45, "gamma": 0.04, "theta": -0.02, "iv": 0.25}, "iv": 0.25,
                        "gpu_mc_price": 1.75, "gpu_mc_pop": 0.58, "gpu_pathwise_ev": 12.0, "gpu_mc_ev": 10.0,
                        "calibrated_ev_usd": 10.0, "calibrated_position_ev_usd": 10.0,
                        "execution_eligible": True, "sniper_qualified": True, "is_sweet_spot_manifold": True,
                    }],
                },
            )
            acct = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "option_level": "option_level_2",
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "positions": {}, "option_positions": {}, "orders": [],
                "quotes": {"XLF": {"bid": 49.99, "ask": 50.01, "last_trade_price": 50.00}},
            }
            sess = {"open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat()}
            with patch("trading_control.service.market_session", return_value=sess):
                props = ctrl.screen_entries(acct)
            self.assertEqual(props, [], "Missing/None gpu_priced_at must be rejected as stale_gpu_timestamp")

    def test_17_p03_pre_gpu_spot_refresh_4per_sym_cap_and_vol_scaled_drift(self) -> None:
        """P0-3: Pre-GPU spot refresh, 2-pass <=4/symbol GPU batch cap, discovery_config=14, and vol-scaled drift."""
        disc_cfg = json.loads((REPO_ROOT / "trading_control" / "discovery_config.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(disc_cfg["option_batch_underlyings"], 14)
        self.assertEqual(disc_cfg["ci_max_symbols_per_cycle"], 40)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_isolated_controller(
                root,
                extra_cfg={"options_core_universe": ["MARA", "XLF"], "symbols": ["SPY", "QQQ"], "sniper_gpu_batch_cap": 6},
            )
            dcfg_p = root / "trading_control" / "discovery_config.json"
            dcfg = json.loads(dcfg_p.read_text(encoding="utf-8"))
            dcfg["pre_gpu_spot_refresh_min_age_seconds"] = 0.0  # Force pre-GPU spot refresh in test
            dcfg_p.write_text(json.dumps(dcfg), encoding="utf-8")

            ledger = Ledger(root / "database" / "control.db")
            ledger.set("account", {"equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "positions": {}, "option_positions": {}, "quotes": {}})
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=20)).isoformat()

            eq_call_idx = {"n": 0}
            mara_cids = [f"cid-mara-{i}" for i in range(6)]
            xlf_cids = [f"cid-xlf-{i}" for i in range(3)]

            class _B_P03:
                schemas = {}
                def call(self, name, args):
                    if name == "get_equity_quotes":
                        eq_call_idx["n"] += 1
                        # 1st call returns pre-loop spot 10.00; 2nd call (pre-GPU refresh!) returns 10.25!
                        m_px = "10.00" if eq_call_idx["n"] == 1 else "10.25"
                        out = []
                        for s in args["symbols"]:
                            px = m_px if s == "MARA" else "50.00"
                            out.append({"quote": {"symbol": s, "bid_price": px, "ask_price": px, "last_trade_price": px, "previous_close": "9.50" if s == "MARA" else "49.90", "venue_bid_time": now_s, "venue_ask_time": now_s, "state": "active", "has_traded": True}})
                        return {"results": out}
                    if name == "get_option_chains":
                        sym = args["underlying_symbol"]
                        return {"chains": [{"id": f"ch-{sym}", "can_open_position": True, "expiration_dates": [exp_d], "min_ticks": {"below_tick": "0.01", "above_tick": "0.05", "cutoff_price": "3.00"}}]}
                    if name == "get_option_quotes":
                        res = []
                        for cid in args["instrument_ids"]:
                            res.append({"quote": {"instrument_id": cid, "bid_price": "1.50", "ask_price": "1.54", "delta": "0.48", "gamma": "0.05", "theta": "-0.02", "vega": "0.04", "implied_volatility": "0.80" if "mara" in cid else "0.24", "open_interest": 3000, "volume": 600, "updated_at": now_s}})
                        return {"results": res}
                    return {}
                def pages(self, name, args, field, max_pages=100):
                    if name == "get_option_instruments":
                        if args["chain_id"] == "ch-MARA":
                            return [{"id": cid, "chain_symbol": "MARA", "type": "call", "strike_price": str(10.0 + 0.5 * i), "expiration_date": exp_d, "trade_value_multiplier": "100.0"} for i, cid in enumerate(mara_cids)]
                        return [{"id": cid, "chain_symbol": "XLF", "type": "call", "strike_price": str(50.0 + i), "expiration_date": exp_d, "trade_value_multiplier": "100.0"} for i, cid in enumerate(xlf_cids)]
                    return []

            captured_specs = []
            class _P_P03:
                device = "cpu"
                def fit_iv_smile_manifold(self, *_a, **_kw): return {}
                def condition_parameters(self, **_kw): return (0.045, 2.0, 0.0)
                def price_contracts_batched(self, specs, **_kw):
                    captured_specs.extend(specs)
                    return [{"mc_price": 1.65, "lsm_price": 1.66, "early_exercise_premium": 0.01, "first_passage_tp_pop": 0.55, "mc_pop": 0.55, "phys_pop": 0.55, "stop_out_prob": 0.25, "optimal_tp_pct": 35.0, "pathwise_ev_dollars": 9.0, "cvar_99": -100.0, "stopped_cvar_99": -45.0, "vanna": 0.01, "charm": -0.01, "vomma": 0.001, "device": "cpu"} for _ in specs]

            w = OptionsWorker(root, broker=_B_P03())
            w._get_or_create_pricer = lambda: _P_P03()
            with patch("trading_control.calendar.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"}):
                w.cycle()

            # 1) Pre-GPU spot refresh fired (eq_call_idx >= 2) & MARA specs used fresh spot 10.25 (NOT stale 10.00)!
            self.assertGreaterEqual(eq_call_idx["n"], 2)
            mara_specs = [s for s in captured_specs if abs(s["spot"] - 10.25) < 1e-3]
            xlf_specs = [s for s in captured_specs if abs(s["spot"] - 50.00) < 1e-3]
            self.assertEqual(len(captured_specs), 6)
            # 2) Pass-1 <=4/symbol cap prevented 6 MARA contracts from starving XLF!
            self.assertEqual(len(mara_specs), 4, "MARA must be capped at 4 in Pass 1")
            self.assertEqual(len(xlf_specs), 2, "XLF must receive the remaining 2 slots out of 6")

        # 3) Vol-scaled option_max_gpu_spot_drift_frac: high-vol MARA (cap 1.0%) passes +0.75% drift; low-vol TLT (floor 0.45%) rejects +0.60% drift
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=20)).isoformat()
            broker_d = MagicMock()
            broker_d.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker_d.call.side_effect = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": args["instrument_ids"][0], "bid_price": "1.80", "ask_price": "1.84", "delta": "0.50", "gamma": "0.02", "theta": "-0.02", "vega": "0.04", "implied_volatility": "0.95" if "mara" in args["instrument_ids"][0] else "0.14", "updated_at": now_s}}]}
                if tool == "get_option_quotes"
                else ({"order_checks": {}} if tool == "review_option_order" else {"order": {"id": "ord-vol-drift", "state": "queued"}})
            )
            ctrl = _make_isolated_controller(root, broker=broker_d, extra_cfg={"options_core_universe": ["MARA", "TLT"]})
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set(
                "option_sim_calibration",
                {"sample_count": 0, "sniper_mode": True, "prior_fallback": True, "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.35, "gpu_pathwise_ev": 0.65, "spread_usd": -0.50}},
            )
            base_d = {
                "type": "call", "expiration": exp_d, "dte_days": 20, "bid": 1.80, "ask": 1.84,
                "maker_entry_price": 1.81, "gpu_ref_maker_px": 1.81, "spread_fraction": 0.022, "multiplier": 100.0,
                "gpu_mc_price": 1.92, "gpu_mc_pop": 0.56, "gpu_pathwise_ev": 14.0, "gpu_mc_ev": 12.0,
                "calibrated_ev_usd": 12.0, "calibrated_position_ev_usd": 12.0, "gpu_priced_at": now_s,
                "execution_eligible": True, "sniper_qualified": True, "is_sweet_spot_manifold": True,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00},
            }
            c_tlt = {**base_d, "contract_id": "cid-tlt-drift", "symbol": "TLT", "strike": 90.0, "spot": 90.0, "gpu_ref_spot": 90.0, "iv": 0.14, "greeks": {"delta": 0.50, "gamma": 0.02, "theta": -0.02, "iv": 0.14}}
            c_mara = {**base_d, "contract_id": "cid-mara-drift", "symbol": "MARA", "strike": 10.0, "spot": 10.0, "gpu_ref_spot": 10.0, "iv": 0.95, "greeks": {"delta": 0.50, "gamma": 0.02, "theta": -0.02, "iv": 0.95}}
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [c_tlt, c_mara]})
            acct = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "option_level": "option_level_2",
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "positions": {}, "option_positions": {}, "orders": [],
                "quotes": {
                    "TLT": {"bid": 90.53, "ask": 90.55, "last_trade_price": 90.54},   # +0.60% drift > 0.45% floor -> REJECTED!
                    "MARA": {"bid": 10.07, "ask": 10.08, "last_trade_price": 10.075}, # +0.75% drift <= 1.00% cap -> ADMITTED!
                },
            }
            sess = {"open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat()}
            with patch("trading_control.service.market_session", return_value=sess):
                props = ctrl.screen_entries(acct)
            self.assertEqual([p["symbol"] for p in props], ["MARA"])

    def test_18_p04_weekend_ci_preservation_spy_qqq_analog_lock_and_brier_directional_gate(self) -> None:
        """P0-4: Weekend NYSE-RTH staleness preservation, SPY/QQQ priority, analog lock, and Brier>0 directional gate."""
        from trading_control.ci_foundation_engine import (
            nyse_rth_hours_elapsed,
            resolve_ci_directional_weight,
        )
        from trading_control.ci_foundation_worker import CIFoundationWorker
        from trading_control.equity_sim_tracker import evaluate_held_equity_sim_vs_reality
        import zoneinfo as _zi
        ny_tz = _zi.ZoneInfo("America/New_York")

        # 1) Weekend & 3-day holiday preservation vs multi-session dead horizon demotion
        fri_1555 = datetime(2026, 11, 20, 15, 55, tzinfo=ny_tz).astimezone(timezone.utc)
        sat_1601 = datetime(2026, 11, 21, 16, 1, tzinfo=ny_tz).astimezone(timezone.utc)
        mon_0930 = datetime(2026, 11, 23, 9, 30, tzinfo=ny_tz).astimezone(timezone.utc)
        wed_1600 = datetime(2026, 11, 25, 16, 0, tzinfo=ny_tz).astimezone(timezone.utc)
        self.assertLess(nyse_rth_hours_elapsed(fri_1555, sat_1601), 0.2)
        self.assertLess(nyse_rth_hours_elapsed(fri_1555, mon_0930), 0.2)
        self.assertGreaterEqual(nyse_rth_hours_elapsed(fri_1555, wed_1600), 19.5)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mem_db = Path(tmp) / "trading_memory.db"
            ensure_ci_tables(mem_db)
            dead_nov13 = datetime(2026, 11, 13, 15, 53, tzinfo=ny_tz).astimezone(timezone.utc)
            upsert_ci_calibration_state(
                mem_db,
                [
                    {"scope_key": "T2", "horizon_key": "intraday_1h", "updated_at": fri_1555.isoformat(), "resolved_n": 60, "crps_skill": 0.02, "brier_skill": 0.03, "empirical_coverage_80": 0.80, "effective_weight": 0.25, "promotion_mode": "CALIBRATED_LIVE"},
                    {"scope_key": "T2", "horizon_key": "intraday_15m", "updated_at": dead_nov13.isoformat(), "resolved_n": 64, "crps_skill": 0.28, "brier_skill": -0.02, "empirical_coverage_80": 0.80, "effective_weight": 1.0, "promotion_mode": "CALIBRATED_LIVE"},
                ],
            )
            # Saturday 16:01 ET (>24h wall-clock!): intraday_1h MUST remain CALIBRATED_LIVE, dead Nov 13 intraday_15m MUST demote!
            dem_sat = demote_stale_calibration_horizons(mem_db, now_utc=sat_1601)
            self.assertEqual(dem_sat, 1)
            st_sat = load_ci_calibration_state(mem_db, max_trading_hours=13.0, now_utc=sat_1601)
            self.assertEqual(st_sat[("T2", "intraday_1h")]["promotion_mode"], "CALIBRATED_LIVE")
            self.assertEqual(st_sat[("T2", "intraday_15m")]["promotion_mode"], "SHADOW")

        # 2) SPY & QQQ prioritized ahead of 36 core chains and never truncated (cap=40)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            core36 = [f"SYM{i:02d}" for i in range(36)]
            _make_isolated_controller(root, extra_cfg={"options_core_universe": core36, "symbols": ["SPY", "QQQ"]})
            dcfg_p = root / "trading_control" / "discovery_config.json"
            dcfg = json.loads(dcfg_p.read_text(encoding="utf-8"))
            dcfg["ci_max_symbols_per_cycle"] = 40
            dcfg_p.write_text(json.dumps(dcfg), encoding="utf-8")
            ci_w = CIFoundationWorker(root, broker=MagicMock(schemas={}))
            prios = ci_w.collect_priority_symbols()
            self.assertIn("SPY", prios[:5])
            self.assertIn("QQQ", prios[:5])
            self.assertEqual(len(prios), 38)

            # 3) _maybe_refresh_analog_bank acquires cuda_gpu_burst_lock(caller='ci_proto_analog') & defers on CUDA timeout
            lock_callers = []
            from contextlib import contextmanager as _cm
            @_cm
            def _spy_lock(_root, timeout=90.0, caller="", **_kw):
                lock_callers.append((caller, timeout))
                yield False
            mock_eng = MagicMock()
            mock_eng.device = "cuda:0"
            with patch("trading_control.ci_foundation_worker.cuda_gpu_burst_lock", side_effect=_spy_lock):
                refreshed = ci_w._maybe_refresh_analog_bank(mock_eng, None, {}, {}, device="cuda:0")
            self.assertFalse(refreshed)
            self.assertIn(("ci_proto_analog", 90.0), lock_callers)
            mock_eng.refresh_analog_bank.assert_not_called()

        # 4) Negative Brier skill (brier_skill <= 0) zero-weights ALL directional modifiers AND zero-drift-centers reprice_option_ci_quantiles
        neg_ci = {
            "spot": 100.0, "effective_weight": 0.90, "crps_skill": 0.08, "brier_skill": -0.04,
            "empirical_coverage_80": 0.80, "resolved_n": 60,
            "q10": 95.0, "q20": 95.5, "q30": 96.0, "q40": 96.5, "q50": 97.0,
            "q60": 97.5, "q70": 98.0, "q80": 98.5, "q90": 99.0,
            "continuation_prob": 0.15, "analog_win_rate": 0.15, "quantile_skew_ratio": 0.40,
            "short_dip_prob": 0.85, "q30_short": 98.0,
        }
        self.assertEqual(resolve_ci_directional_weight(neg_ci), 0.0)
        # reprice_option_ci_quantiles zero-drift-centers q50=97 -> 100 when brier_skill <= 0 (no -3pt directional drag!)
        rep_neg = reprice_option_ci_quantiles(neg_ci, spot=100.0, strike=100.0, dte_days=14.0, iv=0.30, option_type="call")
        rep_pos = reprice_option_ci_quantiles({**neg_ci, "brier_skill": 0.05}, spot=100.0, strike=100.0, dte_days=14.0, iv=0.30, option_type="call")
        self.assertGreater(rep_neg["opt_mean_60m"], rep_pos["opt_mean_60m"] + 0.80)

        # Equity & Option sim trackers ignore negative-Brier directional shifts
        eq_none = evaluate_held_equity_sim_vs_reality(symbol="XLF", entry_cost=100.0, quantity=5, bid=102.0, ask=102.06, stop_price=98.0, target_price=105.0, peak_price=102.2, vol20=0.02, ci_signal=None)
        eq_neg = evaluate_held_equity_sim_vs_reality(symbol="XLF", entry_cost=100.0, quantity=5, bid=102.0, ask=102.06, stop_price=98.0, target_price=105.0, peak_price=102.2, vol20=0.02, ci_signal=neg_ci)
        self.assertEqual(eq_none["live_tp_first_prob"], eq_neg["live_tp_first_prob"])
        self.assertEqual(eq_none["continuation_edge_usd"], eq_neg["continuation_edge_usd"])
        self.assertEqual(eq_none["recommended_action"], eq_neg["recommended_action"])

        opt_none = evaluate_held_option_sim_vs_reality(contract_id="c1", symbol="XLF", option_type="call", strike=100.0, dte_days=10.0, entry_premium=2.0, quantity=1, bid=2.36, ask=2.42, spot=100.8, iv=0.30, delta=0.55, peak_mark=2.38, ci_signal=None)
        opt_neg = evaluate_held_option_sim_vs_reality(contract_id="c1", symbol="XLF", option_type="call", strike=100.0, dte_days=10.0, entry_premium=2.0, quantity=1, bid=2.36, ask=2.42, spot=100.8, iv=0.30, delta=0.55, peak_mark=2.38, ci_signal=neg_ci)
        self.assertEqual(opt_none["continuation_edge_usd"], opt_neg["continuation_edge_usd"])
        self.assertEqual(opt_none["recommended_action"], opt_neg["recommended_action"])

        # 5) Locking default timeout=90.0 + eval_option_eligibility & compute_dynamic_options_risk_profile negative-Brier invariance
        import inspect as _insp
        self.assertEqual(_insp.signature(cuda_gpu_burst_lock).parameters["timeout"].default, 90.0)
        cand_base = {
            "symbol": "XLF", "type": "call", "strike": 50.0, "spot": 50.0, "dte_days": 18,
            "bid": 1.60, "ask": 1.64, "spread_fraction": 0.025, "open_interest": 2000, "volume": 500,
            "greeks": {"delta": 0.48, "gamma": 0.04, "theta": -0.02, "iv": 0.25}, "iv": 0.25,
            "gpu_mc_price": 1.72, "gpu_mc_pop": 0.54, "gpu_pathwise_ev": 10.0, "gpu_mc_ev": 9.0,
        }
        c_none = dict(cand_base)
        c_neg = {**cand_base, "ci_option_ev_usd": -25.0, "ci_effective_weight": 0.90, "ci_brier_skill": -0.04, "ci_directional_weight": 0.0}
        el_none = eval_option_eligibility(c_none, {"option_min_dte": 7, "option_max_dte": 35, "option_min_open_interest": 200, "option_max_spread_fraction": 0.06})
        el_neg = eval_option_eligibility(c_neg, {"option_min_dte": 7, "option_max_dte": 35, "option_min_open_interest": 200, "option_max_spread_fraction": 0.06})
        self.assertEqual(el_none, el_neg)
        self.assertEqual(c_none.get("calibrated_ev_usd"), c_neg.get("calibrated_ev_usd"))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_rp:
            ctrl_rp = _make_isolated_controller(Path(tmp_rp))
            acct_rp = {"equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "positions": {}, "option_positions": {}}
            rp_none = ctrl_rp.compute_dynamic_options_risk_profile(acct_rp, candidate=cand_base, physics_map={"XLF": {}})
            rp_neg = ctrl_rp.compute_dynamic_options_risk_profile(acct_rp, candidate=cand_base, physics_map={"XLF": {"ci_proto": neg_ci}})
            self.assertEqual(rp_none["conviction_mult"], rp_neg["conviction_mult"])
            self.assertEqual(rp_none["knowledge_mult"], rp_neg["knowledge_mult"])

    def test_19_p11_t0_pdt_guards_on_ci_and_morning_harvest_and_anchor_fallback(self) -> None:
        """P1-1: T+0 PDT floor enforced inside ci_opt_peak_harvest & morning_opt_spike_harvest + anchor fallback."""
        fan_collapse = {f"q{k}": 96.5 + 0.25 * i for i, k in enumerate(range(10, 100, 10))}
        ci_collapse = {**fan_collapse, "effective_weight": 0.95, "brier_skill": 0.05, "crps_skill": 0.12, "resolved_n": 60, "analog_win_rate": 0.22}

        # 1) ci_opt_peak_harvest: +14% bid (+$14 profit on $1.00 entry) -> T+1 harvests, T+0 HOLDS (< +18% & < $25)!
        ev_ci_t1 = evaluate_held_option_sim_vs_reality(
            contract_id="c-ci", symbol="PFE", option_type="call", strike=100.0, dte_days=10.0,
            entry_premium=1.00, quantity=1, bid=1.14, ask=1.18, spot=100.5, iv=0.30, delta=0.52,
            peak_mark=1.16, ci_signal=ci_collapse, is_overnight_exempt=True,
        )
        ev_ci_t0 = evaluate_held_option_sim_vs_reality(
            contract_id="c-ci", symbol="PFE", option_type="call", strike=100.0, dte_days=10.0,
            entry_premium=1.00, quantity=1, bid=1.14, ask=1.18, spot=100.5, iv=0.30, delta=0.52,
            peak_mark=1.16, ci_signal=ci_collapse, is_overnight_exempt=False,
        )
        self.assertEqual(ev_ci_t1["recommended_action"], "sim_peak_harvest")
        self.assertIn("ci_opt_peak_harvest", ev_ci_t1["reason_detail"])
        self.assertEqual(ev_ci_t0["recommended_action"], "hold", "T+0 must block ci_opt_peak_harvest below +18% / +$25")

        # 2) morning_opt_spike_harvest: +12% bid (+$12 profit) -> T+1 harvests, T+0 HOLDS!
        ev_morn_t1 = evaluate_held_option_sim_vs_reality(
            contract_id="c-morn", symbol="O", option_type="put", strike=60.0, dte_days=10.0,
            entry_premium=1.00, quantity=1, bid=1.12, ask=1.16, spot=59.5, iv=0.28, delta=-0.50,
            peak_mark=1.22, fp_drift=0.012, mins_since_open=12.0, is_overnight_exempt=True,
        )
        ev_morn_t0 = evaluate_held_option_sim_vs_reality(
            contract_id="c-morn", symbol="O", option_type="put", strike=60.0, dte_days=10.0,
            entry_premium=1.00, quantity=1, bid=1.12, ask=1.16, spot=59.5, iv=0.28, delta=-0.50,
            peak_mark=1.22, fp_drift=0.012, mins_since_open=12.0, is_overnight_exempt=False,
        )
        self.assertEqual(ev_morn_t1["recommended_action"], "sim_peak_harvest")
        self.assertIn("morning_opt_spike_harvest", ev_morn_t1["reason_detail"])
        self.assertEqual(ev_morn_t0["recommended_action"], "hold", "T+0 must block morning_opt_spike_harvest below +18% / +$25")

        # 3) monitor_options: missing p['created_at'] falls back to open_anchor['entry_ts'] -> T+0 sets is_overnight_exempt=False
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cid = "cid-t0-anc-fb"
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=15)).isoformat()
            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.return_value = {"results": [{"quote": {"instrument_id": cid, "bid_price": "1.72", "ask_price": "1.75", "delta": "0.45", "gamma": "0.03", "theta": "-0.04", "vega": "0.04", "implied_volatility": "0.35", "updated_at": now_s}}]}
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl._sim_anchors_bootstrapped = True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.config["t0_harvest_min_bid_pnl_frac"] = 0.18
            ctrl.config["t0_harvest_min_profit_usd"] = 25.0
            mem_db = root / "database" / "trading_memory.db"
            record_pretrade_option_anchor(
                mem_db, contract_id=cid, symbol="PFE", option_type="call", strike=30.0, expiration_date=exp_d,
                quantity=1, limit_price=1.50, candidate={"spot": 30.2, "iv": 0.35, "gpu_mc_pop": 0.56},
                entry_ts=(now_dt - timedelta(minutes=60)).isoformat(),
            )
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute("INSERT INTO option_sim_trajectories (contract_id, observed_at, elapsed_minutes, spot, bid, ask, mid_mark, directional_z, live_pop, live_pathwise_ev, recommended_action) VALUES (?, ?, 45.0, 30.6, 1.80, 1.84, 1.82, 0.95, 0.52, 9.0, 'hold')", (cid, (now_dt - timedelta(minutes=15)).isoformat()))
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "candidates": [{"contract_id": cid, "symbol": "PFE", "spot": 30.1, "gpu_ref_spot": 30.1, "gpu_mc_price": 1.58, "gpu_mc_pop": 0.28, "gpu_pathwise_ev": -12.0, "gpu_stopped_cvar99": -45.0}]})
            acct = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "positions": {},
                "option_positions": {cid: {"symbol": "PFE", "side": "long", "quantity": 1, "average_premium": 1.50, "expiration_date": exp_d, "option_type": "call", "strike_price": 30.0, "enable_sim_vs_reality": True}},
                "quotes": {"PFE": {"bid": 30.08, "ask": 30.12, "last_trade_price": 30.10}}, "orders": [],
            }
            sess = {"is_open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat(), "open_time": (now_dt - timedelta(hours=2)).isoformat(), "close": (now_dt + timedelta(hours=3)).isoformat()}
            exits = ctrl.monitor_options(acct, sess)
            self.assertEqual(exits, [], "T+0 entry detected via open_anchor['entry_ts'] must NOT harvest at +14.7% / +$22")

    def test_20_p12_36_symbol_beta_unification_tlt_neg_beta_and_quant_worker_corr_zip(self) -> None:
        """P1-2: Unified 36-symbol beta map (TLT=-0.25), abs(beta) cap safety, and QuantWorker beta_spy + corr_names zip."""
        from trading_control.service import DEFAULT_SYMBOL_BETAS
        from trading_control.quant_worker import QuantWorker
        import numpy as np

        cfg_prod = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
        for sym in cfg_prod["options_core_universe"]:
            self.assertIn(sym, DEFAULT_SYMBOL_BETAS, f"{sym} missing from DEFAULT_SYMBOL_BETAS")
        self.assertAlmostEqual(DEFAULT_SYMBOL_BETAS["TLT"], -0.25, places=3)
        self.assertAlmostEqual(DEFAULT_SYMBOL_BETAS["SLV"], 0.70, places=3)
        self.assertGreater(DEFAULT_SYMBOL_BETAS["MARA"], 2.0)
        self.assertLess(DEFAULT_SYMBOL_BETAS["O"], 1.0)

        # Verify QuantWorker exports emp_beta as beta_spy and matches corr_names length in inverse-vol weights
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_isolated_controller(root, extra_cfg={"symbols": ["SPY", "TLT", "SHORTY"], "options_core_universe": ["TLT"]})
            dstore = DiscoveryStore(root / "database" / "discovery.db")
            rng = np.random.default_rng(77)
            base_day = datetime(2026, 4, 1, tzinfo=timezone.utc)
            spy_r = rng.normal(0.0004, 0.010, size=140)
            tlt_r = -0.30 * spy_r + rng.normal(0.0, 0.005, size=140)
            short_r = rng.normal(0.0, 0.015, size=50)  # Short history (<120) -> excluded from corr_names!
            for sym_k, rets_k in (("SPY", spy_r), ("TLT", tlt_r), ("SHORTY", short_r)):
                px = 100.0
                bars = []
                start_off = 140 - len(rets_k)
                for i, r in enumerate(rets_k):
                    px *= float(np.exp(r))
                    d = base_day + timedelta(days=start_off + i)
                    bars.append({"symbol": sym_k, "as_of": d.strftime("%Y-%m-%dT00:00:00Z"), "open": px, "high": px, "low": px, "close": px, "volume": 1e6, "received_at": utcnow()})
                dstore.upsert_bars(bars)
            qw = QuantWorker(root, broker=MagicMock(schemas={}))
            qw.torch = None
            qw.device = "numpy_cpu"
            qw.cycle()
            qres = qw.ledger.get("quant_research") or {}
            econo = (qw.ledger.get("econophysics_signals") or {}).get("signals") or {}
            self.assertIn("beta_spy", econo.get("TLT", {}))
            self.assertLess(float(econo["TLT"]["beta_spy"]), 0.0)
            self.assertAlmostEqual(float(econo["SPY"]["beta_spy"]), 1.0, places=3)
            port = qres.get("portfolio") or {}
            self.assertEqual(set(port.get("symbols") or []), {"SPY", "TLT"})
            self.assertEqual(set((port.get("reference_inverse_volatility_weights") or {}).keys()), set(port.get("symbols") or []))

            # Verify Controller _load_physics_and_surrogates loads empirical TLT beta_spy < 0 and abs(beta) cap keeps delta bounded!
            ctrl_b = _make_isolated_controller(root, broker=MagicMock(schemas={}))
            pm_b = ctrl_b._load_physics_and_surrogates()
            self.assertLess(float((pm_b.get("TLT") or {}).get("beta_spy") or 0.0), 0.0)
            beta_tlt = float(DEFAULT_SYMBOL_BETAS["TLT"])
            raw_d_usd = 0.50 * 1.0 * 100.0 * 90.0 * beta_tlt  # -1125.0
            cap_d_usd = 200.0 * abs(beta_tlt) * (0.50 / 0.25)  # +100.0 (positive!)
            self.assertGreater(cap_d_usd, 0.0)
            capped = (1.0 if raw_d_usd >= 0 else -1.0) * min(abs(raw_d_usd), cap_d_usd)
            self.assertAlmostEqual(capped, -100.0, places=2)

    def test_21_p13_news_dilution_bankruptcy_fda_precedence_and_ticker_syndication_hardening(self) -> None:
        """P1-3: 7 dilution/bankruptcy/FDA headlines + preferred/suffix ticker hygiene + TradingView/Stocktwits dedup."""
        from trading_control.news_worker import is_non_equity_instrument

        # 7 adversarial dilution/bankruptcy/FDA headlines mixed with positive verbs MUST ALL classify negative!
        adversarial_headlines = [
            ("Biotech announces $150M secondary offering after record revenue", -0.7),
            ("Retailer files Chapter 11 bankruptcy as it expands restructuring", -0.7),
            ("Firm warns of going concern risk despite contract award", -0.7),
            ("Company faces shareholder dilution while launching new AI platform", -0.7),
            ("Pharma receives FDA warning letter on approved manufacturing facility", -0.7),
            ("FDA delays approval of breakthrough therapy drug", -0.7),
            ("Trading halted on shares after breakout rally", -0.55),
        ]
        for hl, expected_dir in adversarial_headlines:
            kind, score = classify({"title": hl, "body": ""})
            self.assertLess(score, 0.0, f"Headline misclassified positive/neutral: {hl!r} -> ({kind}, {score})")
            self.assertAlmostEqual(score, expected_dir, places=2, msg=f"Unexpected score for {hl!r}")

        # Single-letter $O.US / $O/USD / NYSE:O-PR-A hardening
        self.assertFalse(article_mentions_symbol({"title": "$O.US jumps in European trading", "body": ""}, "O", "Realty Income Corporation"))
        self.assertFalse(article_mentions_symbol({"title": "Crypto pair $O/USD breaks out", "body": ""}, "O", "Realty Income Corporation"))
        self.assertFalse(article_mentions_symbol({"title": "NYSE:O-PR-A preferred dividend announced", "body": ""}, "O", "Realty Income Corporation"))
        self.assertTrue(is_non_equity_instrument("", "O-PR-A"))
        self.assertTrue(is_non_equity_instrument("", "BAC-PR-K"))
        self.assertFalse(is_non_equity_instrument("Realty Income Corporation", "O"))

        # Syndication dedup for TradingView.com / TradingView News / Stocktwits.com
        self.assertEqual(normalize_headline_for_dedup("Nvidia Q3 Preview - TradingView News"), "nvidia q3 preview")
        self.assertEqual(normalize_headline_for_dedup("Nvidia Q3 Preview - TradingView.com"), "nvidia q3 preview")
        self.assertEqual(normalize_headline_for_dedup("Nvidia Q3 Preview - Stocktwits.com"), "nvidia q3 preview")

    def test_22_p14_bar_vol0_rejection_stale_core_defer_snap_propagation_and_regression_hygiene(self) -> None:
        """P1-4: research_service vol<=0 rejection, universe_worker stale_core defer + SPY/QQQ, snap propagation, regression hygiene."""
        from trading_control.research_service import ResearchService
        from engine.weekend_historical_regression import load_calibrated_regression_parameters

        # 1) ResearchService rejects volume <= 0 and interpolated=True synthetic bars
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_isolated_controller(root, extra_cfg={"symbols": ["SPY", "XLF"], "options_core_universe": ["SPY", "XLF"]})
            d_base = datetime.now(timezone.utc).date() - timedelta(days=260)
            def _mk_bars(base_px):
                return [
                    {
                        "begins_at": f"{(d_base + timedelta(days=i)).isoformat()}T05:00:00Z",
                        "open_price": f"{base_px + 0.08 * i + (1.2 if i % 3 == 0 else -0.6):.2f}",
                        "high_price": f"{base_px + 2.0 + 0.08 * i:.2f}",
                        "low_price": f"{base_px - 1.5 + 0.08 * i:.2f}",
                        "close_price": f"{base_px + 0.10 * i + (1.1 if i % 2 == 0 else -0.7):.2f}",
                        "volume": "5000000",
                    }
                    for i in range(250)
                ] + [
                    # Synthetic 0-volume duplicate bar -> MUST be rejected!
                    {"begins_at": f"{(d_base + timedelta(days=251)).isoformat()}T05:00:00Z", "open_price": f"{base_px + 25:.2f}", "high_price": f"{base_px + 25:.2f}", "low_price": f"{base_px + 25:.2f}", "close_price": f"{base_px + 25:.2f}", "volume": "0"},
                    {"begins_at": f"{(d_base + timedelta(days=252)).isoformat()}T05:00:00Z", "open_price": f"{base_px + 25:.2f}", "high_price": f"{base_px + 25:.2f}", "low_price": f"{base_px + 25:.2f}", "close_price": f"{base_px + 25:.2f}", "volume": "1000", "interpolated": True},
                ]
            rs_broker = MagicMock(schemas={})
            rs_broker.call.return_value = {"results": [{"symbol": "SPY", "bars": _mk_bars(500.0)}, {"symbol": "XLF", "bars": _mk_bars(50.0)}]}
            rs = ResearchService(root, broker=rs_broker)
            rs.cycle()
            wm = rs.ledger.get("bar_watermarks") or {}
            self.assertEqual(wm["SPY"][:10], (d_base + timedelta(days=249)).isoformat(), "vol<=0 & interpolated bars must be rejected")

        # 2) UniverseWorker includes SPY/QQQ in stale_core and defers interpolated/vol<=0 symbols so rot_syms isn't starved
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_isolated_controller(root, extra_cfg={"options_core_universe": ["XLF"], "symbols": ["SPY", "QQQ"]})
            dcfg_p = root / "trading_control" / "discovery_config.json"
            dcfg = json.loads(dcfg_p.read_text(encoding="utf-8"))
            dcfg["history_batch_symbols"] = 4
            dcfg_p.write_text(json.dumps(dcfg), encoding="utf-8")
            polled_batches = []

            class _UW_DeferBroker:
                schemas = {}
                def call(self, name, args):
                    if name == "get_equity_historicals":
                        polled_batches.append(list(args["symbols"]))
                        # Return interpolated/vol=0 bar for today/prev session so XLF/SPY/QQQ enter defer cooldown
                        today_s = datetime.now(timezone.utc).date().isoformat()
                        return {"results": [{"symbol": s, "bars": [{"begins_at": f"{today_s}T05:00:00Z", "close_price": "50.0", "volume": "0", "interpolated": True}]} for s in args["symbols"]]}
                    return {"results": []}
                def pages(self, *_a, **_kw): return []

            uw = UniverseWorker(root, broker=_UW_DeferBroker())
            uw.store.add_symbol("ROT1", "liquid_universe", name="Rotation One")
            uw.cycle()
            first_polled = [s for b in polled_batches for s in b]
            self.assertIn("SPY", first_polled)
            self.assertIn("QQQ", first_polled)
            self.assertIn("XLF", first_polled)
            defer_map = uw.store.get("stale_core_bar_defer") or {}
            self.assertTrue({"SPY", "QQQ", "XLF"}.issubset(set(defer_map.keys())))

        # 3) Option exit propagates sub_res['limit_price'] + entry anchor adjusts calibrated_ev for floor-snap delta
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=20)).isoformat()
            cid_ex = "cid-exit-snap"
            broker_ex = MagicMock()
            broker_ex.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker_ex.call.return_value = {"results": [{"quote": {"instrument_id": cid_ex, "bid_price": "3.13", "ask_price": "3.18", "delta": "0.50", "gamma": "0.03", "theta": "-0.02", "vega": "0.04", "implied_volatility": "0.30", "updated_at": now_s}}]}
            ctrl_ex = _make_isolated_controller(root, broker=broker_ex)
            ctrl_ex._sim_anchors_bootstrapped = True
            ctrl_ex.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            mem_db = root / "database" / "trading_memory.db"
            record_pretrade_option_anchor(mem_db, contract_id=cid_ex, symbol="SLV", option_type="put", strike=43.0, expiration_date=exp_d, quantity=1, limit_price=2.00, entry_ts=(now_dt - timedelta(days=2)).isoformat())
            # Mock executor returning tick-snapped limit_price=3.10 (instead of pre-snap 3.13)
            ctrl_ex.executor.submit = MagicMock(return_value={"order_id": "ord-ex-snap", "state": "filled", "limit_price": 3.10})
            acct_ex = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "positions": {},
                "option_positions": {cid_ex: {"symbol": "SLV", "side": "long", "quantity": 1, "average_premium": 2.00, "expiration_date": exp_d, "option_type": "put", "strike_price": 43.0, "is_overnight_exempt": True}},
                "quotes": {"SLV": {"bid": 42.0, "ask": 42.02, "last_trade_price": 42.01}}, "orders": [],
            }
            sess_ex = {"is_open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat(), "open_time": (now_dt - timedelta(hours=2)).isoformat(), "close": (now_dt + timedelta(hours=3)).isoformat()}
            exits = ctrl_ex.monitor_options(acct_ex, sess_ex)
            self.assertEqual(len(exits), 1)
            self.assertAlmostEqual(float(exits[0]["limit_price"]), 3.10, places=2)
            # C06/C07: monitor_options records flat_ts; reconcile_legacy_records closes anchor from broker execution
            with closing(sqlite3.connect(str(mem_db))) as conn_ot, conn_ot:
                conn_ot.execute(
                    "CREATE TABLE IF NOT EXISTS options_trades ("
                    "order_id TEXT PRIMARY KEY, ref_id TEXT, symbol TEXT, strategy TEXT, option_type TEXT, "
                    "strike REAL, expiration_date TEXT, side TEXT, position_effect TEXT, quantity INTEGER, "
                    "limit_price REAL, fill_price REAL, direction TEXT, premium_total REAL, collateral_locked REAL, "
                    "pop REAL, delta REAL, iv REAL, status TEXT, created_at TEXT, closed_at TEXT, realized_pnl REAL)"
                )
            open_ts_ex = (now_dt - timedelta(days=2)).isoformat()
            ctrl_ex.reconcile_legacy_records(
                [],
                [
                    {
                        "id": "ord-ex-open",
                        "chain_symbol": "SLV",
                        "state": "filled",
                        "direction": "debit",
                        "price": "2.00",
                        "quantity": "1",
                        "created_at": open_ts_ex,
                        "updated_at": open_ts_ex,
                        "legs": [{
                            "option_id": cid_ex, "option_type": "put", "strike_price": "43.0",
                            "expiration_date": exp_d, "side": "buy", "position_effect": "open",
                            "ratio_quantity": 1,
                            "executions": [{"id": "exec-ex-open", "price": "2.00", "quantity": "1", "timestamp": open_ts_ex}],
                        }],
                    },
                    {
                        "id": "ord-ex-snap",
                        "chain_symbol": "SLV",
                        "state": "filled",
                        "direction": "credit",
                        "price": "3.10",
                        "quantity": "1",
                        "created_at": now_s,
                        "updated_at": now_s,
                        "legs": [{
                            "option_id": cid_ex, "option_type": "put", "strike_price": "43.0",
                            "expiration_date": exp_d, "side": "sell", "position_effect": "close",
                            "ratio_quantity": 1,
                            "executions": [{"id": "exec-ex-close", "price": "3.10", "quantity": "1", "timestamp": now_s}],
                        }],
                    },
                ],
                option_positions={},
            )
            with closing(sqlite3.connect(str(mem_db))) as conn:
                r_ex = conn.execute("SELECT exit_price, realized_pnl FROM option_sim_anchors WHERE contract_id=?", (cid_ex,)).fetchone()
            self.assertAlmostEqual(float(r_ex[0]), 3.10, places=2)
            self.assertAlmostEqual(float(r_ex[1]), 110.0, places=2)

            # Entry floor-snap adjusts anchor calibrated_ev by EXACTLY +(limit_px - actual_limit_px) * 100 * qty
            def _run_entry_snap(cid_k, snap_px):
                sub_root = root / f"entry_{cid_k}"
                sub_mem = sub_root / "database" / "trading_memory.db"
                ctrl_k = _make_isolated_controller(sub_root, broker=MagicMock(schemas={"get_option_quotes": {}}))
                ctrl_k.catalyst_score = lambda _s, *a, **kw: (0.0, None)
                ctrl_k.broker.call.return_value = {"results": [{"quote": {"instrument_id": cid_k, "bid_price": "3.10", "ask_price": "3.20", "delta": "-0.48", "gamma": "0.04", "theta": "-0.025", "vega": "0.05", "implied_volatility": "0.32", "updated_at": now_s}}]}
                ctrl_k.ledger.set("option_sim_calibration", {"sample_count": 0, "sniper_mode": True, "prior_fallback": True, "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.35, "gpu_pathwise_ev": 0.65, "spread_usd": -0.50}})
                ctrl_k.executor.submit = MagicMock(return_value={"order_id": f"ord-{cid_k}", "state": "queued", "limit_price": snap_px})
                ctrl_k.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [{
                    "contract_id": cid_k, "symbol": "SLV", "type": "put", "strike": 43.0, "spot": 43.0, "gpu_ref_spot": 43.0, "gpu_priced_at": now_s,
                    "expiration": exp_d, "dte_days": 20, "bid": 3.10, "ask": 3.20, "maker_entry_price": 3.13, "gpu_ref_maker_px": 3.13,
                    "spread_fraction": 0.031, "multiplier": 100.0, "greeks": {"delta": -0.48, "gamma": 0.04, "theta": -0.025, "iv": 0.32}, "iv": 0.32,
                    "gpu_mc_price": 3.22, "gpu_mc_pop": 0.56, "gpu_pathwise_ev": 12.0, "gpu_mc_ev": 11.0,
                    "calibrated_ev_usd": 11.0, "calibrated_position_ev_usd": 11.0,
                    "execution_eligible": True, "sniper_qualified": True, "is_sweet_spot_manifold": True,
                    "min_ticks": {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00},
                }]})
                acct_k = {
                    "complete": True, "exposure_complete": True, "observed_at": now_s,
                    "equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "option_level": "option_level_2",
                    "planned_risk": 0.0, "options_maximum_loss": 0.0, "positions": {}, "option_positions": {}, "orders": [],
                    "quotes": {"SLV": {"bid": 42.99, "ask": 43.01, "last_trade_price": 43.00}},
                }
                with patch("trading_control.service.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat()}):
                    props_k = ctrl_k.screen_entries(acct_k)
                return props_k, get_open_anchor_for_contract(sub_mem, cid_k)

            props_nosnap, anc_nosnap = _run_entry_snap("cid-entry-nosnap", 3.13)
            props_en, anc_en = _run_entry_snap("cid-entry-snap", 3.10)
            self.assertEqual(len(props_nosnap), 1)
            self.assertEqual(len(props_en), 1)
            self.assertAlmostEqual(float(anc_en["entry_limit_price"]), 3.10, places=2)
            # Floor-snap 3.13 -> 3.10 adds EXACTLY +$3.00 to pre_calibrated_ev!
            self.assertAlmostEqual(float(anc_en["pre_calibrated_ev"]) - float(anc_nosnap["pre_calibrated_ev"]), 3.00, places=2)

        # 4) Regression SQL hygiene: skips pre-fix negative rows & under-sampled (<10) fits
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tp = Path(tmp)
            mem_db = tp / "trading_memory.db"
            ctrl_db = tp / "control.db"
            # Older valid positive incumbent (n=100) + newer negative row (n=231) + newer under-sampled row (n=4)
            persist_calibrated_parameters(
                RegressionParameters(strategy_name=DEFAULT_STRATEGY_OPTIONS, calibrated_at="2026-11-14T07:00:00+00:00", min_catalyst_score=0.70, rapid_tp_pct=35.0, post_spike_dip_exit_pct=12.0, stop_loss_pct=30.0, win_rate=0.55, profit_factor=1.40, sharpe_ratio=0.85, sample_count=100),
                db_path=mem_db, control_db_path=ctrl_db, sync_control_state=False,
            )
            persist_calibrated_parameters(
                RegressionParameters(strategy_name=DEFAULT_STRATEGY_OPTIONS, calibrated_at="2026-11-18T00:00:00+00:00", min_catalyst_score=0.75, rapid_tp_pct=35.0, post_spike_dip_exit_pct=8.0, stop_loss_pct=25.0, win_rate=0.08, profit_factor=0.10, sharpe_ratio=-2.50, sample_count=231),
                db_path=mem_db, control_db_path=ctrl_db, sync_control_state=False,
            )
            persist_calibrated_parameters(
                RegressionParameters(strategy_name=DEFAULT_STRATEGY_OPTIONS, calibrated_at="2026-11-19T00:00:00+00:00", min_catalyst_score=0.60, rapid_tp_pct=45.0, post_spike_dip_exit_pct=10.0, stop_loss_pct=20.0, win_rate=0.75, profit_factor=2.50, sharpe_ratio=1.50, sample_count=4),
                db_path=mem_db, control_db_path=ctrl_db, sync_control_state=False,
            )
            loaded = load_calibrated_regression_parameters(mem_db, DEFAULT_STRATEGY_OPTIONS, control_db_path=ctrl_db)
            self.assertAlmostEqual(loaded["sharpe_ratio"], 0.85, places=2)
            self.assertEqual(loaded["sample_count"], 100)

            # run_regression_cycle refuses to persist sample_count < 10 when param_grid is None
            eng = WeekendHistoricalRegressionEngine(trading_memory_db=mem_db, discovery_db=tp / "discovery.db", control_db=ctrl_db)
            small_win = RegressionParameters(strategy_name=DEFAULT_STRATEGY_OPTIONS, calibrated_at="2026-11-19T05:00:00+00:00", min_catalyst_score=0.55, rapid_tp_pct=40.0, post_spike_dip_exit_pct=10.0, stop_loss_pct=22.0, win_rate=0.80, profit_factor=3.0, sharpe_ratio=2.0, sample_count=5, metadata_json=json.dumps({"oos_profit_factor": 2.0}))
            with patch.object(eng, "run_grid_search", return_value=(small_win, [])):
                out_w = eng.run_regression_cycle(strategy_name=DEFAULT_STRATEGY_OPTIONS)
            self.assertTrue(json.loads(out_w.metadata_json).get("rejected_negative_fit"))
            self.assertIsNone(Ledger(ctrl_db).get("campaign_regression_parameters"))

    def test_23_round3_adversarial_edge_cases_ci_leak_anchor_snap_news_holiday_defer(self) -> None:
        """Adversarial review fixes: legacy CI row cross-check, anchor pre_gpu_pathwise_ev snap,
        news default/non-dilutive/ATM precision, holiday/early-close RTH window, overnight stale_core defer,
        per-row pre-GPU spot isolation, and zero-beta safety."""
        import zoneinfo as _zi
        from trading_control.ci_foundation_engine import (
            resolve_candidate_ci_directional_weight,
            nyse_rth_hours_elapsed,
            _is_nyse_rth_window_utc,
        )

        # 1) Legacy candidate row (ci_effective_weight=0.2324, no ci_brier_skill/ci_directional_weight)
        #    MUST be zero-weighted when cross-checked against live negative-Brier ci_signal!
        legacy_cand = {
            "ci_option_fair_value": 1.5499,
            "ci_effective_weight": 0.2324,
            "ci_directional_weight": None,
            "ci_brier_skill": None,
        }
        neg_sig = {"effective_weight": 0.2324, "crps_skill": 0.0186, "brier_skill": -0.0494, "empirical_coverage_80": 0.80, "resolved_n": 60}
        pos_sig = {**neg_sig, "brier_skill": 0.04}
        self.assertEqual(resolve_candidate_ci_directional_weight(legacy_cand, ci_signal=neg_sig), 0.0)
        self.assertGreater(resolve_candidate_ci_directional_weight(legacy_cand, ci_signal=pos_sig), 0.0)

        # Also verify reprice_option_ci_quantiles zero-drift-centers when directional_weight==0.0 (even without brier_skill)
        dw0_ci = {
            "spot": 100.0, "effective_weight": 0.80, "directional_weight": 0.0,
            "q10": 94.0, "q20": 94.5, "q30": 95.0, "q40": 95.5, "q50": 96.0,
            "q60": 96.5, "q70": 97.0, "q80": 97.5, "q90": 98.0,
        }
        rep_dw0 = reprice_option_ci_quantiles(dw0_ci, spot=100.0, strike=100.0, dte_days=14.0, iv=0.30, option_type="call")
        rep_dw1 = reprice_option_ci_quantiles({**dw0_ci, "directional_weight": 0.80}, spot=100.0, strike=100.0, dte_days=14.0, iv=0.30, option_type="call")
        self.assertGreater(rep_dw0["opt_mean_60m"], rep_dw1["opt_mean_60m"] + 1.0)

        # 2) News worker precision: no false positives on tech 'default' / biotech 'non-dilutive'; catch ATM & debt default
        self.assertGreaterEqual(classify({"title": "Alphabet sets Gemini as default AI assistant on Android", "body": ""})[1], 0.0)
        self.assertGreaterEqual(classify({"title": "Biotech awarded $20M non-dilutive grant for clinical research", "body": ""})[1], 0.0)
        self.assertAlmostEqual(classify({"title": "Company announces $100M at-the-market offering", "body": ""})[1], -0.7, places=2)
        self.assertAlmostEqual(classify({"title": "Firm announces ATM offering of common stock", "body": ""})[1], -0.7, places=2)
        self.assertAlmostEqual(classify({"title": "Borrower faces debt default after missed coupon", "body": ""})[1], -0.7, places=2)

        # 3) NYSE holiday & Black Friday half-day (13:00 ET) RTH window & exact hours
        ny_tz = _zi.ZoneInfo("America/New_York")
        thx_11 = datetime(2026, 11, 26, 11, 0, tzinfo=ny_tz).astimezone(timezone.utc)
        bf_11 = datetime(2026, 11, 27, 11, 0, tzinfo=ny_tz).astimezone(timezone.utc)
        bf_12 = datetime(2026, 11, 27, 12, 0, tzinfo=ny_tz).astimezone(timezone.utc)
        bf_14 = datetime(2026, 11, 27, 14, 0, tzinfo=ny_tz).astimezone(timezone.utc)
        self.assertFalse(_is_nyse_rth_window_utc(thx_11), "Thanksgiving holiday must NOT be RTH")
        self.assertTrue(_is_nyse_rth_window_utc(bf_11, bf_12), "Black Friday 11:00-12:00 ET IS RTH")
        self.assertFalse(_is_nyse_rth_window_utc(bf_14), "Black Friday 14:00 ET (after 13:00 early close) must NOT be RTH")
        wed_close = datetime(2026, 11, 25, 16, 0, tzinfo=ny_tz).astimezone(timezone.utc)
        mon_open = datetime(2026, 11, 30, 9, 30, tzinfo=ny_tz).astimezone(timezone.utc)
        self.assertAlmostEqual(nyse_rth_hours_elapsed(wed_close, mon_open), 3.5, places=2)

        # 4) Anchor pre_gpu_pathwise_ev reflects floor-snap + live cost delta; non-numeric sub_res limit_price doesn't crash; beta_spy=0.0 yields delta_usd=0.0
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=20)).isoformat()
            cid_s = "cid-snap-pw"
            ctrl = _make_isolated_controller(root, broker=MagicMock(schemas={"get_option_quotes": {}}))
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.broker.call.return_value = {"results": [{"quote": {"instrument_id": cid_s, "bid_price": "3.10", "ask_price": "3.20", "delta": "-0.48", "gamma": "0.04", "theta": "-0.025", "vega": "0.05", "implied_volatility": "0.32", "updated_at": now_s}}]}
            ctrl.ledger.set("option_sim_calibration", {"sample_count": 0, "sniper_mode": True, "prior_fallback": True, "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.35, "gpu_pathwise_ev": 0.65, "spread_usd": -0.50}})
            ctrl.executor.submit = MagicMock(return_value={"order_id": "ord-snap-pw", "state": "queued", "limit_price": 3.10})
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [{
                "contract_id": cid_s, "symbol": "SLV", "type": "put", "strike": 43.0, "spot": 43.0, "gpu_ref_spot": 43.0, "gpu_priced_at": now_s,
                "expiration": exp_d, "dte_days": 20, "bid": 3.10, "ask": 3.20, "maker_entry_price": 3.13, "gpu_ref_maker_px": 3.13,
                "spread_fraction": 0.031, "multiplier": 100.0, "greeks": {"delta": -0.48, "gamma": 0.04, "theta": -0.025, "iv": 0.32}, "iv": 0.32,
                "gpu_mc_price": 3.22, "gpu_mc_pop": 0.56, "gpu_pathwise_ev": 12.0, "gpu_mc_ev": 11.0,
                "beta_spy": 0.0,
                "calibrated_ev_usd": 11.0, "calibrated_position_ev_usd": 11.0,
                "execution_eligible": True, "sniper_qualified": True, "is_sweet_spot_manifold": True,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00},
            }]})
            acct = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "option_level": "option_level_2",
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "positions": {}, "option_positions": {}, "orders": [],
                "quotes": {"SLV": {"bid": 42.99, "ask": 43.01, "last_trade_price": 43.00}},
            }
            with patch("trading_control.service.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat()}):
                props = ctrl.screen_entries(acct)
            self.assertEqual(len(props), 1)
            anc = get_open_anchor_for_contract(root / "database" / "trading_memory.db", cid_s)
            # Immutable research pre_gpu_pathwise_ev preserved while pre_calibrated_ev reflects +$3.00 floor snap (3.13 -> 3.10)!
            self.assertAlmostEqual(float(anc["pre_gpu_pathwise_ev"]), 12.0, places=2)
            self.assertAlmostEqual(float(anc["entry_limit_price"]), 3.10, places=2)
            self.assertGreater(float(anc["pre_calibrated_ev"]), 13.0)
            # Verify beta_spy == 0.0 stayed 0.0 (not coerced to 1.0 by falsy `or 1.0`)!
            submitted_intent = ctrl.executor.submit.call_args[0][0]
            self.assertAlmostEqual(float(submitted_intent.quote["delta_usd"]), 0.0, places=2)

            # Malformed limit_price on exit falls back safely without raising ValueError
            cid_bad_px = "cid-bad-sub-px"
            ctrl._sim_anchors_bootstrapped = True
            ctrl.broker.call.return_value = {"results": [{"quote": {"instrument_id": cid_bad_px, "bid_price": "3.15", "ask_price": "3.20", "delta": "-0.50", "gamma": "0.03", "theta": "-0.02", "vega": "0.04", "implied_volatility": "0.30", "updated_at": now_s}}]}
            ctrl.executor.submit = MagicMock(return_value={"order_id": "ord-badpx", "state": "filled", "limit_price": "N/A"})
            acct_ex = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3415.48, "cash": 2796.48, "buying_power": 2796.48, "positions": {},
                "option_positions": {cid_bad_px: {"symbol": "SLV", "side": "long", "quantity": 1, "average_premium": 2.00, "expiration_date": exp_d, "option_type": "put", "strike_price": 43.0, "is_overnight_exempt": True}},
                "quotes": {"SLV": {"bid": 42.0, "ask": 42.02, "last_trade_price": 42.01}}, "orders": [],
            }
            exits = ctrl.monitor_options(acct_ex, {"is_open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat(), "open_time": (now_dt - timedelta(hours=2)).isoformat(), "close": (now_dt + timedelta(hours=3)).isoformat()})
            self.assertEqual(len(exits), 1)
            self.assertGreater(float(exits[0]["limit_price"]), 3.0)

            # End-to-end service.py check: legacy candidate with ci_effective_weight=0.2324 (NO ci_brier_skill) & inflated ci_option_fair_value=2.50
            # MUST be zero-weighted when live trading_memory.db ci_tactical_signals reports brier_skill = -0.0494!
            cid_leg = "cid-legacy-ci-leak"
            ctrl_leg = _make_isolated_controller(root, broker=MagicMock(schemas={"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}))
            ctrl_leg.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl_leg.broker.call.side_effect = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid_leg, "bid_price": "2.00", "ask_price": "2.06", "delta": "0.50", "gamma": "0.04", "theta": "-0.025", "vega": "0.04", "implied_volatility": "0.28", "updated_at": now_s}}]}
                if tool == "get_option_quotes"
                else ({"order_checks": {}} if tool == "review_option_order" else {"order": {"id": "ord-leg-bad", "state": "queued"}})
            )
            ctrl_leg.ledger.set("option_sim_calibration", {"sample_count": 0, "sniper_mode": True, "prior_fallback": True, "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.35, "gpu_pathwise_ev": 0.65, "spread_usd": -0.50}})
            ctrl_leg.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [{
                "contract_id": cid_leg, "symbol": "SLV", "type": "call", "strike": 50.0, "spot": 50.0, "gpu_ref_spot": 50.0, "gpu_priced_at": now_s,
                "expiration": exp_d, "dte_days": 20, "bid": 2.00, "ask": 2.06, "maker_entry_price": 2.02, "gpu_ref_maker_px": 2.02,
                "spread_fraction": 0.029, "multiplier": 100.0, "greeks": {"delta": 0.50, "gamma": 0.04, "theta": -0.025, "iv": 0.28}, "iv": 0.28,
                "gpu_mc_price": 1.90, "gpu_mc_pop": 0.55, "gpu_pathwise_ev": 1.0, "gpu_mc_ev": 1.0,
                "ci_option_fair_value": 2.80, "ci_effective_weight": 0.2324,
                "calibrated_ev_usd": 1.0, "calibrated_position_ev_usd": 1.0,
                "execution_eligible": True, "sniper_qualified": True, "is_sweet_spot_manifold": True,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00},
            }]})
            with patch.object(ctrl_leg, "_load_physics_and_surrogates", return_value={"SLV": {"ci_proto": neg_sig}}), \
                 patch("trading_control.service.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat()}):
                props_leg = ctrl_leg.screen_entries({**acct, "quotes": {"SLV": {"bid": 49.99, "ask": 50.01, "last_trade_price": 50.00}}})
            self.assertEqual(props_leg, [], "Legacy candidate with ci_effective_weight>0 must be zero-weighted against negative-Brier live ci_proto")

        # 5) Overnight UniverseWorker defers stale_core when exp_iso bar is completely unpublished so cycle 2 serves rot_syms!
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_isolated_controller(root, extra_cfg={"options_core_universe": ["XLF"], "symbols": ["SPY", "QQQ"]})
            dcfg_p = root / "trading_control" / "discovery_config.json"
            dcfg = json.loads(dcfg_p.read_text(encoding="utf-8"))
            dcfg["history_batch_symbols"] = 3
            dcfg_p.write_text(json.dumps(dcfg), encoding="utf-8")
            polled_cycles = []
            old_bar_day = (datetime.now(timezone.utc).date() - timedelta(days=5)).isoformat()

            class _UW_UnpubBroker:
                schemas = {}
                def call(self, name, args):
                    if name == "get_equity_historicals":
                        polled_cycles.append(list(args["symbols"]))
                        # Return only old T-5 bar (missing exp_iso completely, NOT interpolated!)
                        return {"results": [{"symbol": s, "bars": [{"begins_at": f"{old_bar_day}T05:00:00Z", "close_price": "50.0", "volume": "1000000"}]} for s in args["symbols"]]}
                    return {"results": []}
                def pages(self, *_a, **_kw): return []

            uw = UniverseWorker(root, broker=_UW_UnpubBroker())
            uw.store.add_symbol("ROT1", "liquid_universe", name="Rotation One")
            uw.cycle()
            c1_syms = list(polled_cycles)
            polled_cycles.clear()
            uw.cycle()
            c2_syms = [s for b in polled_cycles for s in b]
            self.assertTrue(len(c1_syms) >= 1)
            self.assertIn("ROT1", c2_syms, "Deferred unpublished stale_core symbols must allow rot_syms to run on cycle 2")


if __name__ == "__main__":
    unittest.main()
