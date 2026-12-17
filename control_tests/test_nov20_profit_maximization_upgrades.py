"""Comprehensive Regression Suite for Nov 20 High-Leverage Profit-Extraction Upgrades (Upgrades 1-4).

Covers:
  - Upgrade 1: Elimination of calEV double-spread tax (0.90 pwEV / 0.10 mc_fair / 0.0 spread_usd in Sniper mode,
               retaining -0.50 spread_usd ONLY on legacy fallback rows missing gpu_pathwise_ev),
               deep-ITM American intrinsic floor clamp & stale spot-drifted prev_gpu_map guard (MARA $8.50P / O $45C),
               and Stage-2 :maker_s2 relaxed EV hurdle ($2.00 / 0.8% outlay when adj_pw_ev >= $1.25).
  - Upgrade 2: Contract-scaled positive-edge sim_runner_extension, runner trailing ratchet widening
               (suppresses premature 10%/15% exits, arms at peak >= 1.25x with 16% trail floor,
               instant fallback to normal ratchets when contEdge <= 0 or live_pop < 0.48),
               and asymmetric -25% counter-trend stop protection preserving open cooldown & mid confirmation.
  - Upgrade 3: Safe-Haven / Inverse-Beta Treasury Regime Alignment (TLT/IEF/SHY/BND/AGG/TMF puts blocked
               in BEAR_DEFENSIVE without explicit bond-selloff confirmation; calls allowed & aligned as
               flight-to-safety hedges across options_worker, service entry, and monitor_options).
  - Upgrade 4: Empirical 36-chain tight-spread, Penny-Pilot, theta-feasible options_core_universe
               synchronized across config.json, portfolio_greeks, service, universe_worker, and news_worker.

Runs cleanly under BOTH .venv-control (Python 3.10) and .venv-ci (Python 3.12 + CUDA).
Zero live broker mutations (allow_writes=False); isolated temp SQLite stores throughout.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import types as _types
import unittest
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from trading_control.discovery_store import DiscoveryStore
from trading_control.ledger import Ledger
from trading_control.news_worker import CORE_OPTION_LIQUID_ETFS, KNOWN_TICKER_NAME_MAP
from trading_control.option_sim_tracker import (
    DEFAULT_SIM_PRIOR_WEIGHTS,
    SAFE_HAVEN_TREASURY_SYMBOLS,
    SNIPER_SIM_PRIOR_WEIGHTS,
    evaluate_held_option_sim_vs_reality,
    fit_option_sim_calibrator,
    predict_calibrated_option_ev,
    record_pretrade_option_anchor,
)
from trading_control.options_worker import (
    OptionsWorker,
    eval_option_eligibility,
    evaluate_safe_haven_regime_gate,
    resolve_safe_haven_symbols,
)
from trading_control.portfolio_greeks import DEFAULT_SYMBOL_CLUSTER_MAP, resolve_symbol_cluster
from trading_control.service import Controller, DEFAULT_SYMBOL_BETAS
from trading_control.types import utcnow

REPO_ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _override_sys_modules(**overrides):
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
        "sniper_s2_min_calibrated_ev_usd": 2.00,
        "sniper_s2_min_calibrated_ev_outlay_frac": 0.008,
        "sniper_s2_min_adj_pw_ev_usd": 1.25,
        "sniper_countertrend_r1_block": 0.015,
        "safe_haven_treasury_symbols": ["TLT", "IEF", "SHY", "BND", "AGG", "TMF"],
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
        "symbols": ["SPY", "QQQ", "SLV", "XLF", "TLT", "MARA", "NKE", "SOFI"],
        "options_core_universe": ["SLV", "XLF", "TLT", "MARA", "NKE", "SOFI", "IREN", "IBIT"],
        "themes": {
            "SLV": "precious_metals",
            "XLF": "traditional_banking",
            "TLT": "fixed_income_rates",
            "MARA": "crypto_digital_assets",
            "NKE": "consumer_discretionary",
            "SOFI": "fintech_banking",
            "IREN": "ai_infrastructure",
            "IBIT": "crypto_digital_assets",
        },
        "models": {},
    }
    if extra_cfg:
        cfg.update(extra_cfg)
    (tmp_root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    DiscoveryStore(tmp_root / "database" / "discovery.db").set(
        "news_health", {"status": "healthy", "observed_at": utcnow()}
    )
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
    led_init.register_model("baseline_candidate_v1", "production", {"walk_forward_mean": 0.04})
    led_init.register_model("options_breakout_v1", "production", {"walk_forward_mean": 0.05})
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


class TestNov20ProfitMaximizationUpgrades(unittest.TestCase):
    # =========================================================================
    # UPGRADE 1 — Clean Sniper calEV Prior, Deep-ITM Intrinsic Clamp, S2 Hurdle
    # =========================================================================

    def test_01_sniper_cal_ev_eliminates_double_spread_tax_and_retains_legacy_fallback(self) -> None:
        self.assertEqual(SNIPER_SIM_PRIOR_WEIGHTS, (0.0, 0.00, 0.10, 0.90, 0.00))
        self.assertEqual(DEFAULT_SIM_PRIOR_WEIGHTS, (0.0, 0.30, 0.30, 0.40, -0.50))

        # Low-N (< 15) Sniper calibrator returns clean 0.90/0.10/0.00 prior
        cal_sniper = fit_option_sim_calibrator(
            [
                {
                    "entry_ts": "2026-11-18T15:00:00Z",
                    "realized_pnl": 35.0,
                    "pre_hist_mean_pnl": -12.0,
                    "pre_mc_fair_ev": 2.0,
                    "pre_gpu_pathwise_ev": 6.0,
                    "entry_bid": 1.60,
                    "entry_ask": 1.65,
                }
                for _ in range(4)
            ],
            sniper_mode=True,
            min_samples=15,
            sniper_start_ts="2026-11-16",
        )
        self.assertTrue(cal_sniper["prior_fallback"])
        self.assertEqual(cal_sniper["weights"], {
            "intercept": 0.0,
            "hist_mean_pnl": 0.0,
            "mc_fair_ev": 0.10,
            "gpu_pathwise_ev": 0.90,
            "spread_usd": 0.0,
        })

        # SOFI $15.50P style setup (2.4% spread, pwEV=+$3.58, mc_fair=-$0.40):
        # Old 0.35/0.65/-0.50 crushed this below $3.00; new 0.90/0.10/0.00 passes cleanly!
        sofi_put = {
            "symbol": "SOFI",
            "type": "put",
            "strike": 15.5,
            "spot": 13.80,
            "bid": 2.05,
            "ask": 2.10,
            "maker_entry_price": 2.06,
            "spread_fraction": 0.024,
            "dte_days": 22,
            "greeks": {"delta": -0.52, "iv": 0.65},
            "underlying_r1": -0.025,
            "gpu_mc_price": 2.056,
            "gpu_mc_pop": 0.468,
            "gpu_pathwise_ev": 3.58,
            "gpu_mc_ev": 2.50,
            "historical_replay_mean_pnl": -10.0,
            "liquidity_qualified": True,
            "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00},
        }
        old_cal = {
            "sniper_mode": True,
            "prior_fallback": True,
            "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.35, "gpu_pathwise_ev": 0.65, "spread_usd": -0.50},
        }
        ok_old = eval_option_eligibility(
            dict(sofi_put), sym_name="SOFI", opt_cal=old_cal,
            predict_calibrated_option_ev=predict_calibrated_option_ev, sniper_mode=True,
            macro_regime={"regime": "BEAR_DEFENSIVE", "is_bearish": True},
        )
        c_new = dict(sofi_put)
        ok_new = eval_option_eligibility(
            c_new, sym_name="SOFI", opt_cal=cal_sniper,
            predict_calibrated_option_ev=predict_calibrated_option_ev, sniper_mode=True,
            macro_regime={"regime": "BEAR_DEFENSIVE", "is_bearish": True},
        )
        self.assertFalse(ok_old)
        self.assertTrue(ok_new)
        self.assertGreaterEqual(c_new["calibrated_position_ev_usd"], 3.00)

        # Negative-pwEV Q-measure trap (pwEV=-$2.72, mc_fair=+$19.34): rejected under clean Sniper weights!
        trap_cand = {
            "bid": 2.75, "ask": 2.90, "gpu_mc_price": 3.00, "gpu_pathwise_ev": -2.72,
            "historical_replay_mean_pnl": 0.0,
        }
        ev_trap_old = predict_calibrated_option_ev(trap_cand, old_cal, live_bid=2.78, live_ask=2.81, tp_mult=1.1133, quantity=1)
        ev_trap_new = predict_calibrated_option_ev(trap_cand, cal_sniper, live_bid=2.78, live_ask=2.81, tp_mult=1.1133, quantity=1)
        self.assertGreater(ev_trap_old, 3.0)
        self.assertLess(ev_trap_new, 0.0)

        # Legacy fallback row MISSING gpu_pathwise_ev STILL applies -0.50 * spread_usd penalty!
        legacy_no_pw = {"bid": 1.40, "ask": 1.60, "gpu_mc_price": 1.70, "historical_replay_mean_pnl": 10.0}
        ev_no_pw = predict_calibrated_option_ev(legacy_no_pw, cal_sniper, live_bid=1.40, live_ask=1.60, tp_mult=1.0, quantity=1)
        # mc_fair = (1.70 - 1.60)*100 = +10.0 -> 0.10*10.0 - 0.50*20.0 = -9.0
        self.assertAlmostEqual(ev_no_pw, -9.0, places=2)

        # Unenriched fallback (no GPU fields at all) preserves historical replay behavior
        no_gpu = {"bid": 1.40, "ask": 1.50, "historical_replay_mean_pnl": 12.5}
        self.assertAlmostEqual(predict_calibrated_option_ev(no_gpu, cal_sniper, quantity=2), 25.0, places=2)

    def test_02_deep_itm_american_intrinsic_clamp_and_stale_prev_gpu_guard(self) -> None:
        """MARA $8.50P / O $45C defect: gpu_mc_price never < intrinsic and spot-drifted prev_gpu_map never poisons quotes."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_isolated_controller(root, extra_cfg={"options_core_universe": ["MARA"], "symbols": ["SPY", "QQQ"], "sniper_gpu_batch_cap": 1})
            store = DiscoveryStore(root / "database" / "discovery.db")
            ledger = Ledger(root / "database" / "control.db")
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            stale_ts = (now_dt - timedelta(hours=4)).isoformat()
            exp_d = (now_dt.date() + timedelta(days=15)).isoformat()
            cid_stale_itm = "cid-mara-850p-stale"
            cid_fresh_itm = "cid-mara-900p-fresh"

            # Pre-seed stale morning MARA $8.50P priced when spot was $6.84 (gpu_mc_price=$1.7317)
            store.research(
                "option_research",
                cid_stale_itm,
                {
                    "contract_id": cid_stale_itm, "symbol": "MARA", "type": "put", "strike": 8.5, "spot": 6.84,
                    "gpu_ref_spot": 6.84, "bid": 1.64, "ask": 1.73, "spread_fraction": 0.053, "open_interest": 600,
                    "expiration": exp_d, "dte_days": 15, "greeks": {"delta": -0.62, "iv": 1.05}, "iv": 1.05,
                    "gpu_mc_price": 1.7317, "gpu_lsm_price": 1.7317, "gpu_mc_pop": 0.49, "gpu_pathwise_ev": 4.16,
                    "gpu_mc_ev": 3.0, "gpu_priced_at": stale_ts, "observed_at": stale_ts, "liquidity_qualified": True,
                },
                updated_at=stale_ts,
            )
            ledger.set("account", {"equity": 3391.25, "cash": 3263.25, "buying_power": 3263.25, "positions": {}, "option_positions": {}, "quotes": {}})

            class _StubBroker:
                schemas = {}
                def call(self, name, args):
                    if name == "get_equity_quotes":
                        return {"results": [{"quote": {"symbol": "MARA", "bid_price": "6.24", "ask_price": "6.25", "last_trade_price": "6.245", "previous_close": "6.80", "venue_bid_time": now_s, "venue_ask_time": now_s, "state": "active", "has_traded": True}}]}
                    if name == "get_option_chains":
                        return {"chains": [{"id": "ch-mara", "can_open_position": True, "expiration_dates": [exp_d], "min_ticks": {"below_tick": "0.01", "above_tick": "0.05", "cutoff_price": "3.00"}}]}
                    if name == "get_option_quotes":
                        return {"results": [
                            {"quote": {"instrument_id": cid_stale_itm, "bid_price": "2.25", "ask_price": "2.29", "delta": "-0.80", "gamma": "0.10", "theta": "-0.02", "vega": "0.01", "implied_volatility": "1.10", "open_interest": 600, "volume": 200, "updated_at": now_s}},
                            {"quote": {"instrument_id": cid_fresh_itm, "bid_price": "2.76", "ask_price": "2.80", "delta": "-0.65", "gamma": "0.08", "theta": "-0.02", "vega": "0.01", "implied_volatility": "1.10", "open_interest": 900, "volume": 500, "updated_at": now_s}},
                        ]}
                    return {}
                def pages(self, name, args, field, max_pages=100):
                    if name == "get_option_instruments":
                        return [
                            {"id": cid_stale_itm, "chain_symbol": "MARA", "type": "put", "strike_price": "8.5", "expiration_date": exp_d, "trade_value_multiplier": "100.0"},
                            {"id": cid_fresh_itm, "chain_symbol": "MARA", "type": "put", "strike_price": "9.0", "expiration_date": exp_d, "trade_value_multiplier": "100.0"},
                        ]
                    return []

            # Mock GPU pricer returning sub-intrinsic European mc_price (like deep-ITM put K*e^-rT - S < K - S)
            class _SubIntrinsicPricer:
                device = "cpu"
                def fit_iv_smile_manifold(self, *_a, **_kw): return {}
                def condition_parameters(self, **_kw): return (-0.08, 2.0, 0.0)
                def price_contracts_batched(self, specs, **_kw):
                    out = []
                    for s in specs:
                        intr = max(0.0, s["strike"] - s["spot"])
                        out.append({
                            "mc_price": max(0.01, intr - 0.12),   # European discounted below intrinsic!
                            "lsm_price": intr,
                            "early_exercise_premium": 0.12,
                            "first_passage_tp_pop": 0.50,
                            "mc_pop": 0.50,
                            "phys_pop": 0.50,
                            "stop_out_prob": 0.30,
                            "optimal_tp_pct": 35.0,
                            "pathwise_ev_dollars": 4.2,
                            "cvar_99": -120.0,
                            "stopped_cvar_99": -55.0,
                            "vanna": 0.0, "charm": 0.0, "vomma": 0.0, "device": "cpu",
                        })
                    return out

            worker = OptionsWorker(root, broker=_StubBroker())
            camp_dir_t = str(REPO_ROOT / "Options_Trading_Campaign")
            if camp_dir_t not in sys.path:
                sys.path.append(camp_dir_t)
            fake_gop = _types.ModuleType("gpu_options_pricer")
            fake_gop.GPUOptionsPricer = _SubIntrinsicPricer
            with _override_sys_modules(gpu_options_pricer=fake_gop), \
                 patch("trading_control.calendar.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"}):
                worker.cycle()

            with store.connect() as c:
                stale_row = json.loads(c.execute("SELECT payload FROM option_research WHERE contract_id=?", (cid_stale_itm,)).fetchone()[0])
                fresh_row = json.loads(c.execute("SELECT payload FROM option_research WHERE contract_id=?", (cid_fresh_itm,)).fetchone()[0])

            # 1) Stale spot-drifted (-8.7%) & sub-intrinsic ($1.73 < $2.255) prev_gpu_map MUST NOT be copied onto cid_stale_itm!
            self.assertIsNone(stale_row.get("gpu_mc_price"), "Spot-drifted sub-intrinsic prev_gpu_map must not poison fresh MARA $8.50P quote")
            # 2) Freshly GPU-priced deep-ITM put MUST be clamped >= American intrinsic (9.0 - 6.245 = 2.755)!
            expected_intr = round(9.0 - 6.245, 4)
            self.assertGreaterEqual(float(fresh_row["gpu_mc_price"]), expected_intr)
            self.assertGreaterEqual(float(fresh_row["gpu_lsm_price"]), expected_intr)

    def test_03_stage2_maker_s2_relaxed_ev_hurdle_rescues_nke_while_guarding_low_pw_ev(self) -> None:
        """Stage-2 :maker_s2 admits calEV >= max($2.00, 0.8% outlay) when adj_pw_ev >= $1.25; rejects adj_pw_ev < $1.25."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=22)).isoformat()
            cid_ok = "cid-nke-36p-ok"
            cid_thin = "cid-nke-35p-thin"

            def _broker_call(tool, args):
                if tool == "get_option_quotes":
                    cid = args["instrument_ids"][0]
                    if cid == cid_ok:
                        return {"results": [{"quote": {"instrument_id": cid, "bid_price": "2.23", "ask_price": "2.34", "delta": "-0.61", "gamma": "0.10", "theta": "-0.030", "vega": "0.032", "implied_volatility": "0.44", "updated_at": now_s}}]}
                    return {"results": [{"quote": {"instrument_id": cid, "bid_price": "1.62", "ask_price": "1.70", "delta": "-0.52", "gamma": "0.11", "theta": "-0.030", "vega": "0.033", "implied_volatility": "0.43", "updated_at": now_s}}]}
                if tool == "review_option_order":
                    return {"order_checks": {}}
                if tool == "place_option_order":
                    return {"order": {"id": f"ord-s2-{args.get('limit_price')}", "state": "queued"}}
                return {}

            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = _broker_call
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl._is_live_runtime = lambda: True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set("momentum_features", {
                "SPY": {"features": [-0.055, -0.04, 0.02]},
                "QQQ": {"features": [-0.063, -0.05, 0.025]},
                "NKE": {"features": [-0.04, -0.03, 0.022]},
            })
            ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False})
            ctrl.ledger.set(
                "option_sim_calibration",
                {"sample_count": 4, "fit_sample_count": 4, "sniper_mode": True, "prior_fallback": True, "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.10, "gpu_pathwise_ev": 0.90, "spread_usd": 0.0}},
            )

            import uuid as _uuid
            sess_d = now_dt.date().isoformat()
            # Pre-seed cancelled :maker_s1 intents for both contracts so controller enters :maker_s2 path
            for cid_s, s1_px, b_px in ((cid_ok, 2.26, 2.23), (cid_thin, 1.64, 1.62)):
                w_uuid = str(_uuid.uuid5(_uuid.NAMESPACE_URL, f"options_breakout_v1{cid_s}{sess_d}"))
                ref_s1 = f"{w_uuid}:maker_s1"
                with closing(sqlite3.connect(str(root / "database" / "control.db"), timeout=10.0)) as conn, conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO intents (ref_id, payload, state, broker_id, cash, risk, created_at, updated_at) VALUES (?, ?, 'cancelled', NULL, 0, 0, ?, ?)",
                        (ref_s1, json.dumps({"symbol": "NKE", "limit_price": s1_px, "quote": {"bid": b_px}}), now_s, now_s),
                    )

            c_ok = {
                "contract_id": cid_ok, "symbol": "NKE", "type": "put", "strike": 36.0, "spot": 34.60, "gpu_ref_spot": 34.60,
                "expiration": exp_d, "dte_days": 22, "bid": 2.23, "ask": 2.34, "maker_entry_price": 2.26, "gpu_ref_maker_px": 2.26,
                "spread_fraction": 0.048, "multiplier": 100.0, "greeks": {"delta": -0.61, "gamma": 0.10, "theta": -0.030, "iv": 0.44},
                "iv": 0.44, "underlying_r1": -0.025, "sim_mu_eff": -0.08,
                "gpu_mc_price": 2.324, "gpu_mc_pop": 0.50, "gpu_pathwise_ev": 5.30, "gpu_mc_ev": 5.0,
                "calibrated_ev_usd": 5.0, "calibrated_position_ev_usd": 5.0, "gpu_priced_at": now_s,
                "execution_eligible": True, "sniper_qualified": True, "is_sweet_spot_manifold": True,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00},
            }
            c_thin = {
                "contract_id": cid_thin, "symbol": "NKE", "type": "put", "strike": 35.0, "spot": 34.53, "gpu_ref_spot": 34.53,
                "expiration": exp_d, "dte_days": 22, "bid": 1.62, "ask": 1.70, "maker_entry_price": 1.64, "gpu_ref_maker_px": 1.64,
                "spread_fraction": 0.048, "multiplier": 100.0, "greeks": {"delta": -0.52, "gamma": 0.11, "theta": -0.030, "iv": 0.43},
                "iv": 0.43, "underlying_r1": -0.025, "sim_mu_eff": -0.08,
                "gpu_mc_price": 1.78, "gpu_mc_pop": 0.50, "gpu_pathwise_ev": 3.10, "gpu_mc_ev": 4.0,  # step +2c -> adj_pw=+1.10 (< $1.25!), cal_ev~+$2.20 (< $3.00)
                "calibrated_ev_usd": 4.0, "calibrated_position_ev_usd": 4.0, "gpu_priced_at": now_s,
                "execution_eligible": True, "sniper_qualified": True, "is_sweet_spot_manifold": True,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00},
            }
            acct = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3391.25, "cash": 3263.25, "buying_power": 3263.25, "option_level": "option_level_2",
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "positions": {}, "option_positions": {}, "orders": [],
                "quotes": {"NKE": {"bid": 34.59, "ask": 34.61, "last_trade_price": 34.60, "previous_close": 35.50}},
            }
            sess = {"open": True, "is_extended": False, "market_hours": "regular_hours", "session": sess_d}

            # 1) Thin adj_pw_ev = +$1.10 (< $1.25) -> MUST STILL be skipped on sniper_ev_hurdle!
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [c_thin]})
            with patch("trading_control.service.market_session", return_value=sess):
                props_thin = ctrl.screen_entries(acct)
            self.assertEqual(props_thin, [], "Stage-2 with adj_pw_ev < $1.25 and calEV < $3.00 must stay rejected")

            # 2) Solid adj_pw_ev = +$2.30 (>= $1.25) with calEV ~$2.40-$2.90 -> ADMITTED on relaxed Stage-2 hurdle!
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [c_ok]})
            with patch("trading_control.service.market_session", return_value=sess):
                props_ok = ctrl.screen_entries(acct)
            self.assertEqual(len(props_ok), 1)
            self.assertEqual(props_ok[0]["symbol"], "NKE")

    # =========================================================================
    # UPGRADE 2 — Positive-Edge sim_runner_extension & Asymmetric Risk/Reward
    # =========================================================================

    def test_04_positive_edge_sim_runner_extension_slv_mara_and_boundaries(self) -> None:
        now_dt = datetime(2026, 11, 19, 17, 21, 0, tzinfo=timezone.utc)
        slv_anchor = {
            "anchor_id": "anc-slv",
            "entry_ts": "2026-11-18T17:26:00+00:00",
            "entry_spot": 40.80,
            "entry_iv": 0.42,
            "entry_delta": -0.55,
            "entry_mu_eff": -0.10,
            "dte_at_entry": 23.0,
            "pre_gpu_mc_pop": 0.52,
        }
        # Exact SLV $43P @ 12:21 ET regime-aligned positive-edge runner (contEdge > $0.63, pop >= 0.48, dirZ >= 0, pnl >= 5%)
        ev_slv = evaluate_held_option_sim_vs_reality(
            contract_id="cid-slv", symbol="SLV", option_type="put", strike=43.0, dte_days=22.0,
            entry_premium=3.15, quantity=1, bid=3.45, ask=3.60, spot=40.15, iv=0.42, delta=-0.65,
            peak_mark=3.85, anchor=slv_anchor, now_dt=now_dt, is_overnight_exempt=True,
            macro_regime="BEAR_DEFENSIVE",
            gpu_research={"gpu_mc_price": 3.65, "gpu_ref_spot": 40.15, "gpu_ref_bid": 3.45, "gpu_ref_ask": 3.60, "gpu_mc_pop": 0.58, "gpu_pathwise_ev": 8.21, "gpu_stopped_cvar99": -40.0},
        )
        self.assertEqual(ev_slv["recommended_action"], "sim_runner_extension")
        self.assertTrue(ev_slv["positive_edge_runner"])
        self.assertTrue(ev_slv["macro_aligned"])

        # Counter-trend (same setup in BULL_EXPANSION) -> must NOT activate positive_edge_runner!
        ev_slv_bull = evaluate_held_option_sim_vs_reality(
            contract_id="cid-slv", symbol="SLV", option_type="put", strike=43.0, dte_days=22.0,
            entry_premium=3.15, quantity=1, bid=3.45, ask=3.60, spot=40.15, iv=0.42, delta=-0.65,
            peak_mark=3.85, anchor=slv_anchor, now_dt=now_dt, is_overnight_exempt=True,
            macro_regime="BULL_EXPANSION",
            gpu_research={"gpu_mc_price": 3.65, "gpu_ref_spot": 40.15, "gpu_ref_bid": 3.45, "gpu_ref_ask": 3.60, "gpu_mc_pop": 0.58, "gpu_pathwise_ev": 8.21, "gpu_stopped_cvar99": -40.0},
        )
        self.assertFalse(ev_slv_bull["positive_edge_runner"])
        self.assertEqual(ev_slv_bull["recommended_action"], "hold")

        # Safe-Haven TLT PUT in BEAR_DEFENSIVE -> NOT macro_aligned -> must NOT activate positive_edge_runner!
        ev_tlt_put = evaluate_held_option_sim_vs_reality(
            contract_id="cid-tlt-p", symbol="TLT", option_type="put", strike=79.5, dte_days=22.0,
            entry_premium=0.72, quantity=2, bid=0.78, ask=0.80, spot=79.20, iv=0.14, delta=-0.45,
            peak_mark=0.84, anchor={**slv_anchor, "entry_spot": 79.96, "entry_iv": 0.13}, now_dt=now_dt,
            macro_regime="BEAR_DEFENSIVE",
            gpu_research={"gpu_mc_price": 0.85, "gpu_ref_spot": 79.20, "gpu_ref_bid": 0.78, "gpu_ref_ask": 0.80, "gpu_mc_pop": 0.58, "gpu_pathwise_ev": 6.0},
        )
        self.assertFalse(ev_tlt_put["macro_aligned"])
        self.assertFalse(ev_tlt_put["positive_edge_runner"])

        # Safe-Haven TLT CALL in BEAR_DEFENSIVE -> IS macro_aligned (flight-to-safety)!
        ev_tlt_call = evaluate_held_option_sim_vs_reality(
            contract_id="cid-tlt-c", symbol="TLT", option_type="call", strike=80.0, dte_days=22.0,
            entry_premium=0.72, quantity=2, bid=0.79, ask=0.81, spot=80.65, iv=0.14, delta=0.52,
            peak_mark=0.82, anchor={**slv_anchor, "entry_spot": 79.96, "entry_iv": 0.13, "entry_mu_eff": 0.04}, now_dt=now_dt,
            macro_regime="BEAR_DEFENSIVE",
            gpu_research={"gpu_mc_price": 0.85, "gpu_ref_spot": 80.65, "gpu_ref_bid": 0.79, "gpu_ref_ask": 0.81, "gpu_mc_pop": 0.60, "gpu_pathwise_ev": 6.5},
        )
        self.assertTrue(ev_tlt_call["macro_aligned"])
        self.assertTrue(ev_tlt_call["positive_edge_runner"])
        self.assertEqual(ev_tlt_call["recommended_action"], "sim_runner_extension")

    def test_05_monitor_options_widens_runner_ratchet_and_reverts_when_edge_dies(self) -> None:
        """SLV $43P survives 12:21 ET bounce under active sim_runner_extension, locks floor >=1.25x, and reverts immediately when edge fades."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cid = "cid-slv-43p"
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=22)).isoformat()
            quote_state = {"bid": "3.45", "ask": "3.60", "spot": 40.15}

            def _bcall(tool, args):
                if tool == "get_option_quotes":
                    return {"results": [{"quote": {
                        "instrument_id": cid, "bid_price": quote_state["bid"], "ask_price": quote_state["ask"],
                        "delta": "-0.65", "gamma": "0.06", "theta": "-0.03", "vega": "0.04", "implied_volatility": "0.42", "updated_at": now_s,
                    }}]}
                if tool == "place_option_order":
                    return {"order": {"id": "ord-close-slv", "state": "filled"}}
                return {}

            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "place_option_order": {}}
            broker.call.side_effect = _bcall
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl._sim_anchors_bootstrapped = True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False})
            ctrl.ledger.set("option_peaks", {cid: 3.85})  # +22.2% peak (would normally trigger 1.15x ratchet @ 3.85*0.92=3.542 >= 3.45!)
            # Set calibrated dip exit = 8% (exact live Nov 19 calibration)
            ctrl.ledger.set("regression_parameters:level2_options_momentum", {
                "strategy_name": "level2_options_momentum",
                "min_catalyst_score": 0.70, "rapid_tp_pct": 35.0, "post_spike_dip_exit_pct": 8.0, "stop_loss_pct": 25.0,
            })
            mem_db = root / "database" / "trading_memory.db"
            record_pretrade_option_anchor(
                mem_db, contract_id=cid, symbol="SLV", option_type="put", strike=43.0, expiration_date=exp_d,
                quantity=1, limit_price=3.15,
                candidate={"spot": 40.80, "iv": 0.42, "greeks": {"delta": -0.55, "iv": 0.42}, "sim_mu_eff": -0.10, "gpu_mc_pop": 0.52},
                quote={"bid": 3.10, "ask": 3.20}, entry_ts=(now_dt - timedelta(hours=20)).isoformat(),
            )
            # Pre-seed a stale tight stop_loss=3.54 in options_positions to prove runner widening is not hijacked by stale cur_stop!
            with closing(sqlite3.connect(str(mem_db), timeout=10.0)) as conn, conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS options_positions (instrument_id TEXT PRIMARY KEY, symbol TEXT, option_type TEXT, strike REAL, high_watermark REAL, current_mark REAL, unrealized_pnl REAL, unrealized_pnl_pct REAL, stop_loss REAL, take_profit REAL, delta REAL, updated_at TEXT)"
                )
                conn.execute(
                    "INSERT INTO options_positions (instrument_id, symbol, option_type, strike, high_watermark, stop_loss) VALUES (?, 'SLV', 'put', 43.0, 3.85, 3.54)",
                    (cid,),
                )

            sess = {
                "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                "session": now_dt.date().isoformat(),
                "open_time": (now_dt - timedelta(hours=3)).isoformat(),
                "close": (now_dt + timedelta(hours=3)).isoformat(),
            }
            acct = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3391.25, "cash": 3263.25, "buying_power": 3263.25, "positions": {},
                "option_positions": {cid: {
                    "symbol": "SLV", "side": "long", "quantity": 1, "average_premium": 3.15,
                    "expiration_date": exp_d, "option_type": "put", "strike_price": 43.0,
                    "created_at": (now_dt - timedelta(hours=20)).isoformat(),
                    "enable_sim_vs_reality": True,
                }},
                "quotes": {"SLV": {"bid": 40.14, "ask": 40.16, "last_trade_price": 40.15}}, "orders": [],
            }

            # 1a) PFE Runner Floor QC invariant: armed prior stop floor ($3.54 at peak $3.85) MUST NEVER be loosened
            #     down to $2.36 by sim_runner_extension when bid=$3.45 <= $3.54!
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "candidates": [{
                "contract_id": cid, "symbol": "SLV", "spot": 40.15, "gpu_ref_spot": 40.15,
                "gpu_ref_bid": 3.45, "gpu_ref_ask": 3.60, "gpu_mc_price": 3.68, "gpu_mc_pop": 0.58,
                "gpu_pathwise_ev": 8.21, "gpu_stopped_cvar99": -40.0,
            }]})
            exits_floor = ctrl.monitor_options(acct, sess)
            self.assertEqual(len(exits_floor), 1, "Armed profit floor ($3.54) must NEVER be loosened by sim_runner_extension when bid=$3.45 <= $3.54")
            self.assertGreaterEqual(float(exits_floor[0]["effective_stop_floor"]), 3.54)
            self.assertTrue(exits_floor[0]["profit_stop_armed"])
            self.assertTrue(exits_floor[0]["runner_extension_applied"])
            mon = ctrl.ledger.get("held_option_sim_monitor")
            self.assertEqual(mon["contracts"][cid]["recommended_action"], "sim_runner_extension")

            # 1b) While bid stays ABOVE the armed profit floor ($3.60 > $3.54), active sim_runner_extension holds cleanly!
            quote_state["bid"], quote_state["ask"] = "3.60", "3.70"
            exits_hold = ctrl.monitor_options(acct, sess)
            self.assertEqual(exits_hold, [], "Active sim_runner_extension must hold while bid ($3.60) remains above armed stop floor ($3.54)")

            # 2) Runner reaches peak >= 1.25x ($4.10 = +30.2%) and pulls back > 16% to $3.40 (<= max(3.15*1.08, 4.10*0.84) = $3.444) -> locks profit!
            ctrl.ledger.set("option_peaks", {cid: 4.10})
            quote_state["bid"], quote_state["ask"] = "3.40", "3.55"
            exits_lock = ctrl.monitor_options(acct, sess)
            self.assertEqual(len(exits_lock), 1, "Runner >= 1.25x must lock profit floor when pullback exceeds 16% trail")

            # 3) Instant fallback: when contEdge turns negative and live_pop < 0.45 at peak=1.22x -> normal 1.15x ratchet fires!
            ctrl.ledger.set("option_peaks", {cid: 3.85})
            quote_state["bid"], quote_state["ask"] = "3.45", "3.60"
            acct["quotes"]["SLV"] = {"bid": 40.95, "ask": 40.97, "last_trade_price": 40.96}
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "candidates": [{
                "contract_id": cid, "symbol": "SLV", "spot": 40.96, "gpu_ref_spot": 40.96,
                "gpu_ref_bid": 3.45, "gpu_ref_ask": 3.60, "gpu_mc_price": 3.25, "gpu_mc_pop": 0.35,
                "gpu_pathwise_ev": -6.0, "gpu_stopped_cvar99": -60.0,
            }]})
            # Clear prior intent ref so monitor_options can place fresh exit
            with closing(sqlite3.connect(str(root / "database" / "control.db"), timeout=10.0)) as conn, conn:
                conn.execute("DELETE FROM intents")
            exits_fb = ctrl.monitor_options(acct, sess)
            self.assertEqual(len(exits_fb), 1, "Normal 1.15x ratchet must resume immediately once contEdge <= 0 / live_pop < 0.45")

    def test_06_asymmetric_countertrend_25pct_stop_preserves_open_cooldown(self) -> None:
        """Counter-trend option caps stop at -25% instead of -30% while honoring 09:30-09:35 ET opening cooldown."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cid = "cid-o-call-ct"
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=25)).isoformat()
            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid, "bid_price": "1.25", "ask_price": "1.29", "delta": "0.35", "gamma": "0.05", "theta": "-0.02", "vega": "0.04", "implied_volatility": "0.25", "updated_at": now_s}}]}
                if tool == "get_option_quotes"
                else ({"order_checks": {}} if tool == "review_option_order" else {"order": {"id": "ord-ct-stop", "state": "filled"}})
            )
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl._is_live_runtime = lambda: True
            ctrl._sim_anchors_bootstrapped = True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False})
            # Uncalibrated default would be 30% SL; counter-trend call in BEAR_DEFENSIVE at -26.5% ($1.70 -> $1.25) must stop at -25%!
            acct = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3391.25, "cash": 3263.25, "buying_power": 3263.25, "positions": {},
                "option_positions": {cid: {
                    "symbol": "NKE", "side": "long", "quantity": 1, "average_premium": 1.70,
                    "expiration_date": exp_d, "option_type": "call", "strike_price": 36.0,
                    "enable_sim_vs_reality": True,
                }},
                "quotes": {"NKE": {"bid": 34.00, "ask": 34.02, "last_trade_price": 34.01}}, "orders": [],
            }
            # During first 2 min after open (09:32 ET) -> opening cooldown MUST STILL block stop!
            sess_cool = {
                "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                "session": now_dt.date().isoformat(),
                "open_time": (now_dt - timedelta(seconds=120)).isoformat(),
                "close": (now_dt + timedelta(hours=6)).isoformat(),
            }
            exits_cool = ctrl.monitor_options(acct, sess_cool)
            self.assertEqual(exits_cool, [], "Opening 5-minute cooldown must still protect against 09:30-09:35 stop sweeps")

            # After opening cooldown -> -26.5% triggers -25% counter-trend stop cleanly!
            sess_live = {
                "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                "session": now_dt.date().isoformat(),
                "open_time": (now_dt - timedelta(hours=2)).isoformat(),
                "close": (now_dt + timedelta(hours=4)).isoformat(),
            }
            exits_stop = ctrl.monitor_options(acct, sess_live)
            self.assertEqual(len(exits_stop), 1)

    # =========================================================================
    # UPGRADE 3 — Safe-Haven / Inverse-Beta Treasury Regime Alignment
    # =========================================================================

    def test_07_safe_haven_treasury_blocks_bear_puts_and_aligns_flight_to_safety_calls(self) -> None:
        bear_reg = {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False}
        sniper_cal = {
            "sniper_mode": True, "prior_fallback": True,
            "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.10, "gpu_pathwise_ev": 0.90, "spread_usd": 0.0},
        }
        # 1) All default safe-haven treasury symbols blocked for PUTS in BEAR_DEFENSIVE without bond-selloff confirmation
        self.assertEqual(SAFE_HAVEN_TREASURY_SYMBOLS, frozenset({"TLT", "IEF", "SHY", "BND", "AGG", "TMF"}))
        for sym in SAFE_HAVEN_TREASURY_SYMBOLS:
            ok, reason, align = evaluate_safe_haven_regime_gate(
                sym, "put", bear_reg, underlying_r1=-0.0035, sim_mu_eff=0.0276, fp_drift=-0.02, require_sim_mu=True,
            )
            self.assertFalse(ok, f"{sym} put must be blocked in BEAR_DEFENSIVE without bond selloff")
            self.assertEqual(reason, "safe_haven_treasury_put_blocked_in_bear_regime")
            self.assertFalse(align)

        # 2) Exact 09:38 ET Nov 19 TLT $79.50P blocked in eval_option_eligibility
        tlt_put_0938 = {
            "symbol": "TLT", "type": "put", "strike": 79.5, "spot": 79.965,
            "bid": 0.71, "ask": 0.73, "maker_entry_price": 0.72, "spread_fraction": 0.0278,
            "dte_days": 22, "greeks": {"delta": -0.397, "iv": 0.13},
            "underlying_r1": -0.0035, "sim_mu_eff": 0.0276,
            "gpu_mc_price": 0.755, "gpu_mc_pop": 0.45, "gpu_pathwise_ev": 2.50, "gpu_mc_ev": 2.0,
            "liquidity_qualified": True, "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.0},
        }
        ok_p = eval_option_eligibility(
            tlt_put_0938, sym_name="TLT", opt_cal=sniper_cal,
            predict_calibrated_option_ev=predict_calibrated_option_ev, sniper_mode=True, macro_regime=bear_reg,
        )
        self.assertFalse(ok_p)
        self.assertFalse(tlt_put_0938["pre_gpu_qualified"])
        self.assertEqual(tlt_put_0938["rejection_reason"], "safe_haven_treasury_put_blocked_in_bear_regime")

        # 3) Explicit bond-selloff / rate-spike confirmation (r1 <= -0.005 AND sim_mu_eff <= -0.04 AND negative momentum) -> ALLOWED!
        tlt_put_selloff = {
            **{k: v for k, v in tlt_put_0938.items() if k not in ("rejection_reason", "calibrated_ev_usd", "calibrated_expected_ev_usd", "calibrated_position_ev_usd")},
            "underlying_r1": -0.0085, "sim_mu_eff": -0.065, "gpu_pathwise_ev": 3.20, "gpu_mc_pop": 0.49,
        }
        ok_selloff = eval_option_eligibility(
            tlt_put_selloff, sym_name="TLT", opt_cal=sniper_cal,
            predict_calibrated_option_ev=predict_calibrated_option_ev, sniper_mode=True, macro_regime=bear_reg,
        )
        self.assertTrue(ok_selloff)

        # 4) Flight-to-safety TLT CALL in BEAR_DEFENSIVE (r1 >= +0.002 & sim_mu_eff >= 0) -> ALLOWED & Call-aligned!
        tlt_call_fts = {
            "symbol": "TLT", "type": "call", "strike": 80.5, "spot": 80.25,
            "bid": 0.71, "ask": 0.73, "maker_entry_price": 0.72, "spread_fraction": 0.0278,
            "dte_days": 22, "greeks": {"delta": 0.45, "iv": 0.13},
            "underlying_r1": 0.0031, "sim_mu_eff": 0.045,
            "gpu_mc_price": 0.78, "gpu_mc_pop": 0.50, "gpu_pathwise_ev": 3.50, "gpu_mc_ev": 4.0,
            "historical_replay_mean_pnl": -15.0,  # Negative replay zeroed out because Call is flight-to-safety aligned!
            "liquidity_qualified": True, "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.0},
        }
        ok_c = eval_option_eligibility(
            tlt_call_fts, sym_name="TLT", opt_cal=sniper_cal,
            predict_calibrated_option_ev=predict_calibrated_option_ev, sniper_mode=True, macro_regime=bear_reg,
        )
        self.assertTrue(ok_c)

        # 5) Config override for safe_haven_treasury_symbols works
        custom = resolve_safe_haven_symbols({"safe_haven_treasury_symbols": ["TLT", "EDV"]})
        self.assertEqual(custom, frozenset({"TLT", "EDV"}))

    def test_08_service_screen_entries_blocks_tlt_put_and_admits_tlt_call_in_bear_defensive(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=22)).isoformat()
            cid_put = "cid-tlt-795p"
            cid_call = "cid-tlt-805c"

            def _bcall(tool, args):
                if tool == "get_option_quotes":
                    cid = args["instrument_ids"][0]
                    d_str = "-0.40" if cid == cid_put else "0.45"
                    return {"results": [{"quote": {
                        "instrument_id": cid, "bid_price": "0.71", "ask_price": "0.73",
                        "delta": d_str, "gamma": "0.14", "theta": "-0.018", "vega": "0.07", "implied_volatility": "0.13", "updated_at": now_s,
                    }}]}
                if tool == "review_option_order":
                    return {"order_checks": {}}
                if tool == "place_option_order":
                    return {"order": {"id": f"ord-{args.get('legs', [{}])[0].get('option_id', 'x')}", "state": "queued"}}
                return {}

            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = _bcall
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl._is_live_runtime = lambda: True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set("momentum_features", {
                "SPY": {"features": [-0.055, -0.04, 0.02]},
                "QQQ": {"features": [-0.063, -0.05, 0.025]},
                "NKE": {"features": [-0.04, -0.03, 0.022]},
            })
            ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False})
            ctrl.ledger.set(
                "option_sim_calibration",
                {"sample_count": 4, "fit_sample_count": 4, "sniper_mode": True, "prior_fallback": True, "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.10, "gpu_pathwise_ev": 0.90, "spread_usd": 0.0}},
            )
            c_put = {
                "contract_id": cid_put, "symbol": "TLT", "type": "put", "strike": 79.5, "spot": 79.96, "gpu_ref_spot": 79.96,
                "expiration": exp_d, "dte_days": 22, "bid": 0.71, "ask": 0.73, "maker_entry_price": 0.72, "gpu_ref_maker_px": 0.72,
                "spread_fraction": 0.0278, "multiplier": 100.0, "greeks": {"delta": -0.40, "gamma": 0.14, "theta": -0.018, "iv": 0.13},
                "iv": 0.13, "underlying_r1": -0.0035, "sim_mu_eff": 0.0276,
                "gpu_mc_price": 0.76, "gpu_mc_pop": 0.50, "gpu_pathwise_ev": 3.50, "gpu_mc_ev": 4.0,
                "calibrated_ev_usd": 3.5, "calibrated_position_ev_usd": 7.0, "gpu_priced_at": now_s,
                "execution_eligible": True, "sniper_qualified": True, "is_sweet_spot_manifold": True,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00},
            }
            c_call = {
                "contract_id": cid_call, "symbol": "TLT", "type": "call", "strike": 80.5, "spot": 80.25, "gpu_ref_spot": 80.25,
                "expiration": exp_d, "dte_days": 22, "bid": 0.71, "ask": 0.73, "maker_entry_price": 0.72, "gpu_ref_maker_px": 0.72,
                "spread_fraction": 0.0278, "multiplier": 100.0, "greeks": {"delta": 0.45, "gamma": 0.14, "theta": -0.018, "iv": 0.13},
                "iv": 0.13, "underlying_r1": 0.0031, "sim_mu_eff": 0.045,
                "gpu_mc_price": 0.78, "gpu_mc_pop": 0.52, "gpu_pathwise_ev": 3.80, "gpu_mc_ev": 4.5,
                "calibrated_ev_usd": 4.0, "calibrated_position_ev_usd": 8.0, "gpu_priced_at": now_s,
                "execution_eligible": True, "sniper_qualified": True, "is_sweet_spot_manifold": True,
                "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00},
            }
            sess = {"open": True, "is_extended": False, "market_hours": "regular_hours", "session": now_dt.date().isoformat()}

            # 1) TLT Put alone -> BLOCKED!
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [c_put]})
            acct_p = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3391.25, "cash": 3263.25, "buying_power": 3263.25, "option_level": "option_level_2",
                "planned_risk": 0.0, "options_maximum_loss": 0.0, "positions": {}, "option_positions": {}, "orders": [],
                "quotes": {"TLT": {"bid": 79.95, "ask": 79.97, "last_trade_price": 79.96, "previous_close": 80.24}},
            }
            with patch("trading_control.service.market_session", return_value=sess):
                props_p = ctrl.screen_entries(acct_p)
            self.assertEqual(props_p, [], "Controller must block TLT puts in BEAR_DEFENSIVE without explicit bond selloff")

            # 2) TLT Call with flight-to-safety bid (+0.31%) -> ADMITTED!
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "execution_eligible": True, "candidates": [c_call]})
            acct_c = {
                **acct_p,
                "quotes": {"TLT": {"bid": 80.24, "ask": 80.26, "last_trade_price": 80.25, "previous_close": 80.00}},
            }
            with patch("trading_control.service.market_session", return_value=sess):
                props_c = ctrl.screen_entries(acct_c)
            self.assertEqual(len(props_c), 1)
            self.assertEqual(props_c[0]["symbol"], "TLT")

    # =========================================================================
    # UPGRADE 4 — Synchronized 36-Chain Tight-Spread Core Options Universe
    # =========================================================================

    def test_09_synchronized_36_symbol_tight_spread_core_universe(self) -> None:
        cfg_prod = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
        core = cfg_prod["options_core_universe"]
        self.assertEqual(len(core), 36)
        self.assertEqual(len(set(core)), 36)

        # All 15 wide laggards + 4 theta-impossible megacaps + non-penny O rotated out
        removed = {
            "BMY", "FXI", "SLB", "EEM", "PYPL", "CMCSA", "NVO", "OXY", "VZ", "PFE",
            "CCL", "XLK", "XBI", "KRE", "ARKK",
            "AAPL", "AMZN", "GOOGL", "PLTR", "O",
        }
        self.assertEqual(set(core) & removed, set(), f"Wide/theta-impossible tickers still in core: {set(core) & removed}")

        # Safe-haven config synchronized
        self.assertTrue({"TLT", "IEF", "SHY", "BND", "AGG", "TMF"}.issubset(set(cfg_prod.get("safe_haven_treasury_symbols") or [])))

        # Every single one of the 36 core tickers synchronized across themes, cluster map, betas, and ticker names
        themes = cfg_prod.get("themes") or {}
        for sym in core:
            self.assertIn(sym, themes, f"{sym} missing from config.json['themes']")
            self.assertIn(sym, DEFAULT_SYMBOL_CLUSTER_MAP, f"{sym} missing from DEFAULT_SYMBOL_CLUSTER_MAP")
            self.assertNotEqual(resolve_symbol_cluster(sym, cfg_prod), "unclassified")
            self.assertIn(sym, DEFAULT_SYMBOL_BETAS, f"{sym} missing from DEFAULT_SYMBOL_BETAS")
            self.assertIn(sym, KNOWN_TICKER_NAME_MAP, f"{sym} missing from KNOWN_TICKER_NAME_MAP")

        # All 8 core ETFs registered in CORE_OPTION_LIQUID_ETFS & universe_worker._NON_EARNINGS_ETFS
        core_etfs = {"XLF", "XLE", "TLT", "SLV", "IBIT", "EWZ", "GDX", "UNG"}
        self.assertTrue(core_etfs.issubset(set(core)))
        self.assertTrue(core_etfs.issubset(CORE_OPTION_LIQUID_ETFS))
        uw_src = (REPO_ROOT / "trading_control" / "universe_worker.py").read_text(encoding="utf-8")
        for etf in core_etfs | {"IEF", "SHY", "BND", "AGG", "TMF"}:
            self.assertIn(f"'{etf}'", uw_src, f"{etf} missing from universe_worker._NON_EARNINGS_ETFS")

    # =========================================================================
    # ADVERSARIAL REVIEW REGRESSION GUARDS (Upgrades 1-4 Hardening)
    # =========================================================================

    def test_10_multi_cycle_runner_reconcile_handoff_scaleout_and_stop_hit_anti_spoof_guard(self) -> None:
        """
        Proves four multi-cycle live handoff invariants:
          1. MARA 16:55:25Z exact quote (prem=1.29, peak=1.42, bid=1.31, mid=1.315, dip=8% -> 1.42*0.92=1.3064)
             does NOT falsely fire reason='stop' via rounded eff_stop=1.31 when ratchet_triggered is False.
          2. Spoofed bid on a green winner where mid fails anti-spoof confirmation does NOT bypass ratchet via stop_hit.
          3. Multi-cycle reconcile_legacy_records <-> monitor_options toggle (sim_runner_extension -> hold -> runner)
             and scaleout_filled + active runner keep breakeven_floor without letting stale tight DB stop_loss hijack runner.
          4. CI-Proto sim_runner_extension with contEdge <= 0 or live_pop < 0.45 immediately reverts to normal ratchets.
        """
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cid = "cid-mara-75p-handoff"
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=22)).isoformat()
            q_state = {"bid": "1.31", "ask": "1.32"}

            def _bcall(tool, args):
                if tool == "get_option_quotes":
                    return {"results": [{"quote": {
                        "instrument_id": cid, "bid_price": q_state["bid"], "ask_price": q_state["ask"],
                        "delta": "-0.60", "gamma": "0.18", "theta": "-0.02", "vega": "0.01",
                        "implied_volatility": "0.95", "updated_at": now_s,
                    }}]}
                if tool == "place_option_order":
                    return {"order": {"id": "ord-close-mara", "state": "filled"}}
                return {}

            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "place_option_order": {}}
            broker.call.side_effect = _bcall
            ctrl = _make_isolated_controller(root, broker=broker)
            ctrl._is_live_runtime = lambda: True
            ctrl._sim_anchors_bootstrapped = True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False})
            ctrl.ledger.set("regression_parameters:level2_options_momentum", {
                "strategy_name": "level2_options_momentum",
                "min_catalyst_score": 0.70, "rapid_tp_pct": 35.0, "post_spike_dip_exit_pct": 8.0, "stop_loss_pct": 30.0,
            })
            mem_db = root / "database" / "trading_memory.db"
            record_pretrade_option_anchor(
                mem_db, contract_id=cid, symbol="MARA", option_type="put", strike=7.5, expiration_date=exp_d,
                quantity=2, limit_price=1.29,
                candidate={"spot": 6.60, "iv": 0.95, "greeks": {"delta": -0.58, "iv": 0.95}, "sim_mu_eff": -0.10, "gpu_mc_pop": 0.52},
                quote={"bid": 1.28, "ask": 1.30}, entry_ts=(now_dt - timedelta(hours=20)).isoformat(),
            )
            with closing(sqlite3.connect(str(mem_db), timeout=10.0)) as conn, conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS options_positions (
                        instrument_id TEXT PRIMARY KEY, symbol TEXT, strategy TEXT,
                        option_type TEXT, strike REAL, expiration_date TEXT, side TEXT,
                        quantity REAL, average_open_price REAL, current_mark REAL,
                        unrealized_pnl REAL, unrealized_pnl_pct REAL, collateral_locked REAL,
                        high_watermark REAL, stop_loss REAL, take_profit REAL,
                        created_at TEXT, updated_at TEXT, delta REAL
                    )
                    """
                )

            sess = {
                "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                "session": now_dt.date().isoformat(),
                "open_time": (now_dt - timedelta(hours=3)).isoformat(),
                "close": (now_dt + timedelta(hours=3)).isoformat(),
            }
            acct = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3391.25, "cash": 3263.25, "buying_power": 3263.25, "positions": {},
                "option_positions": {cid: {
                    "symbol": "MARA", "side": "long", "quantity": 1, "average_premium": 1.29,
                    "expiration_date": exp_d, "option_type": "put", "strike_price": 7.5,
                    "created_at": (now_dt - timedelta(hours=20)).isoformat(),
                    "enable_sim_vs_reality": True, "mark_price": 1.315, "bid_price": 1.31, "ask_price": 1.32,
                }},
                "quotes": {"MARA": {"bid": 6.38, "ask": 6.39, "last_trade_price": 6.385}}, "orders": [],
            }

            # 1) Exact MARA 16:55:25Z quote: non-runner (contEdge < hurdle), peak=1.42 (1.10x), 1.42*0.92=1.3064 < bid=1.31!
            #    Rounded eff_stop=1.31 must NOT trigger false stop_hit!
            ctrl.ledger.set("option_peaks", {cid: 1.42})
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "candidates": [{
                "contract_id": cid, "symbol": "MARA", "spot": 6.385, "gpu_ref_spot": 6.385,
                "gpu_ref_bid": 1.31, "gpu_ref_ask": 1.32, "gpu_mc_price": 1.31, "gpu_mc_pop": 0.451,
                "gpu_pathwise_ev": 0.10, "gpu_stopped_cvar99": -35.0,
            }]})
            exits_mara_round = ctrl.monitor_options(acct, sess)
            self.assertEqual(exits_mara_round, [], "Green option above unrounded ratchet (1.31 > 1.3064) must NOT falsely fire stop_hit")

            # 2) Spoofed bid tick below 1.15x ratchet while mid stays above anti-spoof ceiling (peak=1.55, floor(1.55*0.92)=1.42,
            #    bid=1.42, ask=1.72 -> mid=1.57 > max(1.42+0.12=1.54, 1.29*1.20=1.548) and > 1.55*0.96=1.488, spread=19.1% <= 25%)
            ctrl.ledger.set("option_peaks", {cid: 1.55})
            q_state["bid"], q_state["ask"] = "1.42", "1.72"
            exits_spoof = ctrl.monitor_options(acct, sess)
            self.assertEqual(exits_spoof, [], "Spoofed bid tick failing anti-spoof mid confirmation must NOT trigger stop_hit")

            # 3) Active runner + scaleout_filled + PFE Runner Floor non-loosening invariant + reconcile_legacy_records handoff:
            #    An armed prior stop_loss ($1.43) MUST NOT be loosened down to $1.35 (prior_stop_floor preserved >= $1.43),
            #    and reconcile_legacy_records preserves that armed floor rather than resetting to -25% base stop!
            ctrl.ledger.set("option_peaks", {cid: 1.55})  # 1.20x (< 1.25x runner arming)
            with closing(sqlite3.connect(str(mem_db), timeout=10.0)) as conn, conn:
                conn.execute("INSERT OR REPLACE INTO options_positions (instrument_id, symbol, option_type, strike, average_open_price, high_watermark, stop_loss) VALUES (?, 'MARA', 'put', 7.5, 1.29, 1.55, 1.43)", (cid,))
            q_state["bid"], q_state["ask"] = "1.46", "1.48"
            acct["option_positions"][cid]["scaled_out"] = True
            acct["quotes"]["MARA"] = {"bid": 6.22, "ask": 6.23, "last_trade_price": 6.225}
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "candidates": [{
                "contract_id": cid, "symbol": "MARA", "spot": 6.225, "gpu_ref_spot": 6.225,
                "gpu_ref_bid": 1.46, "gpu_ref_ask": 1.48, "gpu_mc_price": 1.54, "gpu_mc_pop": 0.60,
                "gpu_pathwise_ev": 6.50, "gpu_stopped_cvar99": -30.0,
            }]})
            exits_sc_runner = ctrl.monitor_options(acct, sess)
            self.assertEqual(exits_sc_runner, [], "Scaled-out active runner above armed stop floor ($1.46 > $1.43) must hold cleanly")
            with closing(sqlite3.connect(str(mem_db), timeout=10.0)) as conn:
                sl_after_runner = conn.execute("SELECT stop_loss FROM options_positions WHERE instrument_id=?", (cid,)).fetchone()[0]
            self.assertGreaterEqual(sl_after_runner, 1.43)  # PFE Runner Floor: armed prior floor $1.43 NEVER loosened!

            # Reconcile runs next cycle and preserves the armed stop floor (>= $1.43) without loosening!
            ctrl.reconcile_legacy_records(
                equity_orders=[], option_orders=[], positions={}, quotes={},
                option_positions=acct["option_positions"],
                portfolio_totals={"total_value": 3391.25, "equity_value": 0.0, "options_value": 147.0, "cash": 3244.25, "buying_power": 3244.25},
            )
            with closing(sqlite3.connect(str(mem_db), timeout=10.0)) as conn:
                sl_after_rec = conn.execute("SELECT stop_loss FROM options_positions WHERE instrument_id=?", (cid,)).fetchone()[0]
            self.assertGreaterEqual(sl_after_rec, 1.43)

            # 4) Even if sim_eval returns sim_runner_extension (e.g. CI-Proto Step 4) with contEdge <= 0,
            #    monitor_options MUST instantly revert to normal 1.15x ratchet!
            acct["option_positions"][cid]["scaled_out"] = False
            q_state["bid"], q_state["ask"] = "1.40", "1.42"
            with patch(
                "trading_control.option_sim_tracker.evaluate_held_option_sim_vs_reality",
                return_value={
                    "recommended_action": "sim_runner_extension",
                    "runner_target_mult": 1.18,
                    "continuation_edge_usd": -0.50,
                    "live_pop": 0.42,
                    "directional_z": 0.10,
                },
            ):
                exits_edge_dead = ctrl.monitor_options(acct, sess)
            self.assertEqual(len(exits_edge_dead), 1, "contEdge <= 0 / live_pop < 0.45 must immediately revert to normal ratchets")

    def test_11_safe_haven_momentum_enforcement_in_options_worker_and_sniper_null_cal_fallback(self) -> None:
        """
        Proves:
          1. options_worker.eval_option_eligibility enforces negative bond momentum (fp_drift / r5) on Safe-Haven puts
             in BEAR_DEFENSIVE, blocking TLT put when fp_drift > 0 & r5 > 0 even if r1 <= -0.005 & sim_mu_eff <= -0.04.
          2. TLT call in BEAR_DEFENSIVE with require_sim_mu=True and sim_mu_eff=None is NOT marked aligned.
          3. Sniper predict_calibrated_option_ev called from service/options_worker with calibration=None uses
             clean Sniper prior (0.90/0.10/0.00) with zero double-spread tax.
        """
        bear_reg = {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False}
        sniper_cal = {
            "sniper_mode": True, "prior_fallback": True,
            "weights": {"intercept": 0.0, "hist_mean_pnl": 0.0, "mc_fair_ev": 0.10, "gpu_pathwise_ev": 0.90, "spread_usd": 0.0},
        }
        tlt_put_pos_mom = {
            "symbol": "TLT", "type": "put", "strike": 79.5, "spot": 79.40,
            "bid": 0.90, "ask": 0.92, "maker_entry_price": 0.91, "spread_fraction": 0.022,
            "dte_days": 22, "greeks": {"delta": -0.50, "iv": 0.14},
            "underlying_r1": -0.008, "sim_mu_eff": -0.06,
            "gpu_mc_price": 0.96, "gpu_mc_pop": 0.50, "gpu_pathwise_ev": 3.50, "gpu_mc_ev": 4.0,
            "liquidity_qualified": True, "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.0},
        }
        # Positive bond momentum (fp_drift=+0.03, r5=+0.015) MUST block TLT put in eval_option_eligibility!
        ok_pos_mom = eval_option_eligibility(
            dict(tlt_put_pos_mom), sym_name="TLT", opt_cal=sniper_cal,
            predict_calibrated_option_ev=predict_calibrated_option_ev, sniper_mode=True,
            macro_regime=bear_reg, fp_drift=0.03, r5=0.015,
        )
        self.assertFalse(ok_pos_mom, "Safe-haven put with positive fp_drift and r5 must be blocked in eval_option_eligibility")

        # Negative bond momentum (fp_drift=-0.02, r5=-0.01) confirms bond selloff -> ALLOWED!
        ok_neg_mom = eval_option_eligibility(
            dict(tlt_put_pos_mom), sym_name="TLT", opt_cal=sniper_cal,
            predict_calibrated_option_ev=predict_calibrated_option_ev, sniper_mode=True,
            macro_regime=bear_reg, fp_drift=-0.02, r5=-0.01,
        )
        self.assertTrue(ok_neg_mom, "Safe-haven put with confirmed selloff + negative bond momentum must pass")

        # TLT call with require_sim_mu=True and sim_mu_eff=None must NOT report aligned=True
        _, _, call_align_none = evaluate_safe_haven_regime_gate(
            "TLT", "call", bear_reg, underlying_r1=0.004, sim_mu_eff=None, require_sim_mu=True,
        )
        self.assertFalse(call_align_none)

        # predict_calibrated_option_ev with calibration=None + sniper_mode=True uses 0.90/0.10/0.00 (no double-spread tax!)
        sofi_c = {"bid": 2.05, "ask": 2.10, "gpu_mc_price": 2.06, "gpu_pathwise_ev": 3.60, "historical_replay_mean_pnl": -20.0}
        ev_sniper_none = predict_calibrated_option_ev(sofi_c, None, live_bid=2.055, live_ask=2.06, tp_mult=1.1133, quantity=1, sniper_mode=True)
        self.assertAlmostEqual(ev_sniper_none, round(0.90 * 3.60 * 1.1133, 2), places=2)

    def test_12_monthly_opex_expiry_selection_and_held_deep_itm_no_double_count(self) -> None:
        """
        Proves:
          1. OptionsWorker prioritizes 3rd-Friday Monthly OpEx (2026-12-18) even when weekly expiries
             (2026-11-27, 2026-12-04, 2026-12-11) precede it in the 7-35 DTE corridor.
          2. Non-held TLT $79.50C sub-intrinsic by $0.007 (0.738 < 0.745) is NOT carried forward from prev_gpu_map.
          3. Held deep-ITM carry-forward syncs gpu_ref_spot when re-anchoring to live spot (zero Delta-Gamma double-count),
             and evaluate_held_option_sim_vs_reality clamps live_sim_px >= live_intrinsic.
        """
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            _make_isolated_controller(root, extra_cfg={"options_core_universe": ["TLT", "MARA"], "symbols": ["SPY", "QQQ"], "sniper_gpu_batch_cap": 1})
            store = DiscoveryStore(root / "database" / "discovery.db")
            ledger = Ledger(root / "database" / "control.db")
            fixed_today = datetime(2026, 11, 19, 16, 0, 0, tzinfo=timezone.utc)
            now_s = fixed_today.isoformat()
            cid_tlt_sub = "cid-tlt-795c-sub"
            cid_mara_held = "cid-mara-850p-held"
            queried_expiries = []

            # Pre-seed sub-intrinsic TLT $79.50C ($0.738 < $0.745 intrinsic at spot $80.245, only 0.33% spot drift)
            store.research(
                "option_research", cid_tlt_sub,
                {
                    "contract_id": cid_tlt_sub, "symbol": "TLT", "type": "call", "strike": 79.5, "spot": 79.985,
                    "gpu_ref_spot": 79.985, "bid": 0.73, "ask": 0.75, "spread_fraction": 0.027, "open_interest": 1000,
                    "expiration": "2026-12-18", "dte_days": 29, "greeks": {"delta": 0.55, "iv": 0.13}, "iv": 0.13,
                    "gpu_mc_price": 0.738, "gpu_lsm_price": 0.738, "gpu_mc_pop": 0.50, "gpu_pathwise_ev": 2.0,
                    "gpu_mc_ev": 1.5, "gpu_priced_at": now_s, "observed_at": now_s, "liquidity_qualified": True,
                },
                updated_at=now_s,
            )
            # Pre-seed spot-drifted held MARA $8.50P (gpu_ref_spot=6.84 -> live spot=6.245)
            store.research(
                "option_research", cid_mara_held,
                {
                    "contract_id": cid_mara_held, "symbol": "MARA", "type": "put", "strike": 8.5, "spot": 6.84,
                    "gpu_ref_spot": 6.84, "bid": 1.65, "ask": 1.72, "spread_fraction": 0.04, "open_interest": 800,
                    "expiration": "2026-12-18", "dte_days": 29, "greeks": {"delta": -0.80, "gamma": 0.10, "iv": 1.05}, "iv": 1.05,
                    "gpu_mc_price": 1.73, "gpu_lsm_price": 1.73, "gpu_mc_pop": 0.52, "gpu_pathwise_ev": 4.0,
                    "gpu_mc_ev": 3.0, "gpu_priced_at": now_s, "observed_at": now_s, "liquidity_qualified": True,
                },
                updated_at=now_s,
            )
            ledger.set("account", {
                "equity": 3391.25, "cash": 3263.25, "buying_power": 3263.25, "positions": {},
                "option_positions": {cid_mara_held: {"symbol": "MARA", "quantity": 1, "side": "long", "expiration_date": "2026-12-18", "strike_price": 8.5, "option_type": "put", "average_premium": 1.70}},
                "quotes": {},
            })

            class _StubBroker12:
                schemas = {}
                def call(self, name, args):
                    if name == "get_equity_quotes":
                        syms = args.get("symbols") or []
                        res = []
                        for s in syms:
                            if s == "TLT":
                                res.append({"quote": {"symbol": "TLT", "bid_price": "80.24", "ask_price": "80.25", "last_trade_price": "80.245", "previous_close": "80.00", "venue_bid_time": now_s, "venue_ask_time": now_s, "state": "active", "has_traded": True}})
                            elif s == "MARA":
                                res.append({"quote": {"symbol": "MARA", "bid_price": "6.24", "ask_price": "6.25", "last_trade_price": "6.245", "previous_close": "6.80", "venue_bid_time": now_s, "venue_ask_time": now_s, "state": "active", "has_traded": True}})
                        return {"results": res}
                    if name == "get_option_chains":
                        sym = args.get("underlying_symbol")
                        return {"chains": [{"id": f"ch-{sym}", "can_open_position": True, "expiration_dates": ["2026-11-27", "2026-12-04", "2026-12-11", "2026-12-18"], "min_ticks": {"below_tick": "0.01", "above_tick": "0.05", "cutoff_price": "3.00"}}]}
                    if name == "get_option_quotes":
                        ids = set(args.get("instrument_ids") or [])
                        out = []
                        if cid_tlt_sub in ids:
                            out.append({"quote": {"instrument_id": cid_tlt_sub, "bid_price": "0.95", "ask_price": "0.97", "delta": "0.60", "gamma": "0.10", "theta": "-0.01", "vega": "0.05", "implied_volatility": "0.13", "open_interest": 1000, "volume": 200, "updated_at": now_s}})
                        if cid_mara_held in ids:
                            out.append({"quote": {"instrument_id": cid_mara_held, "bid_price": "2.25", "ask_price": "2.29", "delta": "-0.85", "gamma": "0.08", "theta": "-0.02", "vega": "0.01", "implied_volatility": "1.05", "open_interest": 800, "volume": 200, "updated_at": now_s}})
                        return {"results": out}
                    return {}
                def pages(self, name, args, field, max_pages=100):
                    if name == "get_option_instruments":
                        queried_expiries.append((args.get("chain_id"), str(args.get("expiration_dates") or "").split(",")))
                        if args.get("chain_id") == "ch-TLT":
                            return [{"id": cid_tlt_sub, "chain_symbol": "TLT", "type": "call", "strike_price": "79.5", "expiration_date": "2026-12-18", "trade_value_multiplier": "100.0"}]
                        if args.get("chain_id") == "ch-MARA":
                            return [{"id": cid_mara_held, "chain_symbol": "MARA", "type": "put", "strike_price": "8.5", "expiration_date": "2026-12-18", "trade_value_multiplier": "100.0"}]
                    return []

            class _TimeoutPricer:
                device = "cuda:0"
                def fit_iv_smile_manifold(self, *_a, **_kw): return {}
                def condition_parameters(self, **_kw): return (-0.05, 2.0, 0.0)
                def price_contracts_batched(self, specs, **_kw): return []

            worker = OptionsWorker(root, broker=_StubBroker12())
            fake_gop = _types.ModuleType("gpu_options_pricer")
            fake_gop.GPUOptionsPricer = _TimeoutPricer

            # Explicitly add Options_Trading_Campaign to sys.path so risk_guard resolves cleanly in isolated workspaces
            camp_dir_12 = str(REPO_ROOT / "Options_Trading_Campaign")
            if camp_dir_12 not in sys.path:
                sys.path.append(camp_dir_12)

            @contextmanager
            def _lock_timeout(*_a, **_kw):
                yield False

            # 0) Neutral regime: TLT (non-held safe-haven without strong catalyst) MUST be suppressed,
            #    while held MARA still selects Monthly OpEx 2026-12-18.
            ledger.set("macro_regime", {"regime": "NEUTRAL_ROTATION", "is_bearish": False, "is_bullish": False})
            with _override_sys_modules(gpu_options_pricer=fake_gop), \
                 patch("trading_control.options_worker.cuda_gpu_burst_lock", side_effect=_lock_timeout), \
                 patch("trading_control.options_worker.datetime") as mock_dt_n, \
                 patch("trading_control.calendar.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"}):
                mock_dt_n.now.return_value = fixed_today
                mock_dt_n.fromisoformat.side_effect = datetime.fromisoformat
                worker.cycle()
            tlt_neutral_exps = [exps for cid_ch, exps in queried_expiries if cid_ch == "ch-TLT"]
            mara_neutral_exps = [exps for cid_ch, exps in queried_expiries if cid_ch == "ch-MARA"]
            self.assertEqual(tlt_neutral_exps, [], f"TLT must be suppressed in NEUTRAL_ROTATION, got: {tlt_neutral_exps}")
            self.assertTrue(mara_neutral_exps and "2026-12-18" in mara_neutral_exps[0], f"Held MARA monthly OpEx missing: {mara_neutral_exps}")

            # 1) Qualifying bearish regime: BOTH TLT and MARA scan Monthly OpEx 2026-12-18,
            #    and TLT sub-intrinsic / MARA held carry-forward invariants execute cleanly!
            queried_expiries.clear()
            ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False})
            with _override_sys_modules(gpu_options_pricer=fake_gop), \
                 patch("trading_control.options_worker.cuda_gpu_burst_lock", side_effect=_lock_timeout), \
                 patch("trading_control.options_worker.datetime") as mock_dt, \
                 patch("trading_control.calendar.market_session", return_value={"open": True, "is_extended": False, "market_hours": "regular_hours"}):
                mock_dt.now.return_value = fixed_today
                mock_dt.fromisoformat.side_effect = datetime.fromisoformat
                worker.cycle()

            # 1) Monthly OpEx 2026-12-18 MUST be queried for TLT even with 3 prior weeklies!
            tlt_exps = [exps for cid_ch, exps in queried_expiries if cid_ch == "ch-TLT"]
            self.assertTrue(tlt_exps and "2026-12-18" in tlt_exps[0], f"Monthly OpEx 2026-12-18 missing from queried expiries: {tlt_exps}")

            with store.connect() as c:
                tlt_row = json.loads(c.execute("SELECT payload FROM option_research WHERE contract_id=?", (cid_tlt_sub,)).fetchone()[0])
                mara_row = json.loads(c.execute("SELECT payload FROM option_research WHERE contract_id=?", (cid_mara_held,)).fetchone()[0])

            # 2) Sub-intrinsic TLT $79.50C ($0.738 < $0.745) MUST NOT be carried forward onto fresh quote!
            self.assertIsNone(tlt_row.get("gpu_mc_price"), "Non-held sub-intrinsic (< intrinsic - 1e-4) prev_gpu_map must not carry forward")

            # 3) Held MARA $8.50P fallback on GPU timeout re-anchored gpu_ref_spot to live spot (6.245) & clamped >= intrinsic (2.255),
            #    so evaluate_held_option_sim_vs_reality has ZERO double-counting!
            self.assertAlmostEqual(float(mara_row["gpu_ref_spot"]), 6.245, places=3)
            self.assertGreaterEqual(float(mara_row["gpu_mc_price"]), 2.255)
            self.assertLess(float(mara_row["gpu_mc_price"]), 2.40)

            ev_held = evaluate_held_option_sim_vs_reality(
                contract_id=cid_mara_held, symbol="MARA", option_type="put", strike=8.5, dte_days=29.0,
                entry_premium=1.70, quantity=1, bid=2.25, ask=2.29, spot=6.245, iv=1.05, delta=-0.85, gamma=0.08,
                gpu_research=mara_row, now_dt=fixed_today, macro_regime="BEAR_DEFENSIVE",
            )
            self.assertGreaterEqual(ev_held["live_sim_price"], 2.255)
            self.assertLess(ev_held["live_sim_price"], 2.40, "Must not double-count spot move on held deep-ITM carry-forward")


if __name__ == "__main__":
    unittest.main()
