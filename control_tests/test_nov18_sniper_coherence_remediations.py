"""Comprehensive regression suite for Nov 18 SOTA Options-Centric Sniper production remediations (P0.1, P0.2, P1.1, P1.2)."""
from __future__ import annotations

import json
import math
import shutil
import sqlite3
import sys
import tempfile
import time
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "Options_Trading_Campaign") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "Options_Trading_Campaign"))

from trading_control.broker_budget import wait_for_slot
from trading_control.ci_foundation_engine import (
    _is_nyse_rth_window_utc,
    ensure_ci_tables,
    grade_matured_forecasts,
    load_ci_calibration_state,
    upsert_ci_calibration_state,
)
from trading_control.discovery_store import DiscoveryStore
from trading_control.ledger import Ledger
from trading_control.news_worker import POLLUTED_ETF_OR_DERIVATIVE_TICKERS
from trading_control.option_sim_tracker import (
    analytical_first_passage_tp_prob,
    compute_posterior_option_drift,
    evaluate_compounded_rotation_opportunity,
    evaluate_held_option_sim_vs_reality,
    get_open_anchor_for_contract,
    record_pretrade_option_anchor,
)
from trading_control.osint_worker import OSINTWorker
from trading_control.portfolio_greeks import PortfolioGreekEngine, calculate_cvar_kelly_sizing
from trading_control.risk import check_discovery_veto
from trading_control.service import Controller, compute_stoikov_maker_exit_price
from trading_control.types import TERMINAL


def _make_isolated_controller(tmp_root: Path) -> Controller:
    (tmp_root / "database" / "research").mkdir(parents=True, exist_ok=True)
    (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
    (tmp_root / "logs").mkdir(parents=True, exist_ok=True)
    cfg = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
    cfg["mode"] = "live"
    cfg["force_sniper_in_tests"] = True
    (tmp_root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    disc_cfg = json.loads((REPO_ROOT / "trading_control" / "discovery_config.json").read_text(encoding="utf-8-sig"))
    (tmp_root / "trading_control" / "discovery_config.json").write_text(json.dumps(disc_cfg), encoding="utf-8")
    base_cand = REPO_ROOT / "database" / "research" / "baseline_candidate.json"
    if base_cand.exists():
        shutil.copy(base_cand, tmp_root / "database" / "research" / "baseline_candidate.json")
    broker = MagicMock()
    broker.schemas = {}
    ctrl = Controller(tmp_root, broker=broker)
    ctrl.executor.submit = MagicMock(
        side_effect=lambda intent, *a, **kw: {"state": "submitted", "order_id": "ord-test-1", "intent": intent}
    )
    return ctrl


class TestNov18SniperCoherenceRemediations(unittest.TestCase):
    """Verifies all P0.1, P0.2, P1.1, and P1.2 sniper options coherence fixes and edge cases."""

    def test_p01_stoikov_maker_exit_and_monitor_options_nickel_tick_snapping(self) -> None:
        nickel_ticks = {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}
        # 1. Standard 2-tick spread ($1.85 x $1.95) on $0.05-tick O $57.50C -> must land strictly on $0.05 grid in [1.85, 1.90]
        for g_val in (0.10, 0.35, 0.75, 1.50):
            px = compute_stoikov_maker_exit_price(1.85, 1.95, asset="option", gamma=g_val, min_ticks=nickel_ticks)
            self.assertIn(px, (1.85, 1.90), f"Invalid $0.01 off-tick price {px} emitted for $0.05 contract")

        # 2. Boundary 1-tick spread ($1.85 x $1.90) -> ask - tick == bid == $1.85 (never pegs ask $1.90)
        px_tight = compute_stoikov_maker_exit_price(1.85, 1.90, asset="option", gamma=0.35, min_ticks=nickel_ticks)
        self.assertAlmostEqual(px_tight, 1.85, places=4)

        # 3. Above $3.00 cutoff ($3.10 x $3.40) -> snaps strictly to $0.10 grid in [3.10, 3.30]
        px_above = compute_stoikov_maker_exit_price(3.10, 3.40, asset="option", gamma=0.35, min_ticks=nickel_ticks)
        self.assertIn(px_above, (3.10, 3.20, 3.30))

        # 4. Urgent stop in monitor_options on $0.05-tick O contract with odd broker bid ($1.17) -> floors to $1.15
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ctrl = _make_isolated_controller(Path(tmp))
            ctrl._is_live_runtime = lambda: True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            now_iso = datetime.now(timezone.utc).isoformat()
            cid = "cid-o-nickel"
            dstore = DiscoveryStore(Path(tmp) / "database" / "discovery.db")
            dstore.add_symbol("GLD", "options_core_universe", name="SPDR Gold Trust")
            dstore.add_symbol("GOOGL", "options_core_universe", name="Alphabet Inc.")
            dstore.add_symbol("ABCDW", "news", name="Polluted Warrant")
            dstore.add_symbol("NVDL", "news", name="Leveraged ETF")
            u_syms = {r["symbol"] for r in dstore.universe()}
            self.assertIn("GLD", u_syms)
            self.assertIn("GOOGL", u_syms)
            self.assertNotIn("ABCDW", u_syms)
            self.assertNotIn("NVDL", u_syms)
            dstore.research(
                "option_research",
                cid,
                {"contract_id": cid, "symbol": "O", "min_ticks": nickel_ticks, "penny_pilot": False},
                updated_at=now_iso,
            )
            acct = {
                "equity": 3405.56,
                "cash": 3240.56,
                "buying_power": 3240.56,
                "positions": {},
                "orders": [],
                "quotes": {"O": {"bid": 56.10, "ask": 56.14, "last_trade_price": 56.12, "observed_at": now_iso}},
                "option_positions": {
                    cid: {
                        "id": cid,
                        "symbol": "O",
                        "side": "long",
                        "option_type": "call",
                        "strike_price": 57.5,
                        "expiration_date": (datetime.now(timezone.utc) + timedelta(days=25)).strftime("%Y-%m-%d"),
                        "quantity": 1.0,
                        "average_premium": 1.70,
                        "bid": 1.17,
                        "ask": 1.23,
                        "mark_price": 1.17,
                        "delta": 0.48,
                        "iv": 0.22,
                        "quote_updated_at": now_iso,
                    }
                },
            }
            ctrl.broker.call = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid, "bid_price": 1.17, "ask_price": 1.23, "updated_at": now_iso}}]}
                if tool == "get_option_quotes"
                else {}
            )
            sess = {"open": True, "is_extended": False, "mins_since_open": 90.0}
            intents = ctrl.monitor_options(acct, session=sess)
            self.assertEqual(len(intents), 1)
            self.assertEqual(intents[0]["reason"], "stop")
            self.assertAlmostEqual(float(intents[0]["limit_price"]), 1.15, places=4)

    def test_p01_rapid_profit_ratchet_underwater_loss_guard_and_spread_widening_guard(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ctrl = _make_isolated_controller(Path(tmp))
            ctrl._is_live_runtime = lambda: True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            now_iso = datetime.now(timezone.utc).isoformat()
            cid = "cid-o-ratchet"
            nickel_ticks = {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}
            dstore = DiscoveryStore(Path(tmp) / "database" / "discovery.db")
            dstore.add_symbol("GLD", "options_core_universe", name="SPDR Gold Trust")
            dstore.add_symbol("GOOGL", "options_core_universe", name="Alphabet Inc.")
            dstore.add_symbol("ABCDW", "news", name="Polluted Warrant")
            dstore.add_symbol("NVDL", "news", name="Leveraged ETF")
            u_syms = {r["symbol"] for r in dstore.universe()}
            self.assertIn("GLD", u_syms)
            self.assertIn("GOOGL", u_syms)
            self.assertNotIn("ABCDW", u_syms)
            self.assertNotIn("NVDL", u_syms)
            dstore.research(
                "option_research",
                cid,
                {"contract_id": cid, "symbol": "O", "min_ticks": nickel_ticks, "penny_pilot": False},
                updated_at=now_iso,
            )
            # Pre-seed option_peaks = $1.87 (+10% crest on $1.70 fill), then drop underwater to $1.60 ($1.60 < $1.70)
            ctrl.ledger.set("option_peaks", {cid: 1.87})
            acct_underwater = {
                "equity": 3405.56,
                "cash": 3240.56,
                "buying_power": 3240.56,
                "positions": {},
                "orders": [],
                "quotes": {"O": {"bid": 57.10, "ask": 57.14, "last_trade_price": 57.12, "observed_at": now_iso}},
                "option_positions": {
                    cid: {
                        "id": cid,
                        "symbol": "O",
                        "side": "long",
                        "option_type": "call",
                        "strike_price": 57.5,
                        "expiration_date": (datetime.now(timezone.utc) + timedelta(days=25)).strftime("%Y-%m-%d"),
                        "quantity": 1.0,
                        "average_premium": 1.70,
                        "bid": 1.60,
                        "ask": 1.65,
                        "mark_price": 1.60,
                        "delta": 0.55,
                        "iv": 0.21,
                        "quote_updated_at": now_iso,
                    }
                },
            }
            def _mock_opt_q(acct_obj):
                op_item = acct_obj["option_positions"][cid]
                return lambda tool, args: (
                    {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": cid,
                                    "bid_price": op_item["bid"],
                                    "ask_price": op_item["ask"],
                                    "updated_at": now_iso,
                                }
                            }
                        ]
                    }
                    if tool == "get_option_quotes"
                    else {}
                )

            sess = {"open": True, "is_extended": False, "mins_since_open": 90.0}
            ctrl.broker.call = _mock_opt_q(acct_underwater)
            intents_uw = ctrl.monitor_options(acct_underwater, session=sess)
            for it in intents_uw:
                self.assertNotEqual(it["reason"], "profit", "Underwater position must NEVER trigger rapid_profit exit at a loss!")

            # Pure spread widening on tight 1.10x ratchet: peak = $1.87, bid = $1.75 while ask widens to $1.95 -> mid = $1.85 (> max(1.785, 1.87*0.95=1.7765)) -> hold!
            ctrl.ledger.set("option_peaks", {cid: 1.87})
            acct_wide = json.loads(json.dumps(acct_underwater))
            acct_wide["option_positions"][cid]["bid"] = 1.75
            acct_wide["option_positions"][cid]["ask"] = 1.95
            acct_wide["option_positions"][cid]["mark_price"] = 1.75
            ctrl.broker.call = _mock_opt_q(acct_wide)
            intents_wide = ctrl.monitor_options(acct_wide, session=sess)
            self.assertEqual(len(intents_wide), 0, "Pure spread widening with firm mid_mark must not fire tight-tier ratchet!")

            # Genuine crest + real pullback while green: peak = $2.05 (+20.6%), bid = $1.80, ask = $1.85 -> harvests profit on $0.05 tick!
            ctrl.ledger.set("option_peaks", {cid: 2.05})
            acct_green = json.loads(json.dumps(acct_underwater))
            acct_green["option_positions"][cid]["bid"] = 1.80
            acct_green["option_positions"][cid]["ask"] = 1.85
            acct_green["option_positions"][cid]["mark_price"] = 1.80
            ctrl.broker.call = _mock_opt_q(acct_green)
            intents_green = ctrl.monitor_options(acct_green, session=sess)
            self.assertEqual(len(intents_green), 1)
            self.assertEqual(intents_green[0]["reason"], "profit")
            self.assertIn(float(intents_green[0]["limit_price"]), (1.80, 1.85))

    def test_p01_iv_bid_spike_harvest_decimal_svi_and_profit_guards(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ctrl = _make_isolated_controller(Path(tmp))
            ctrl._is_live_runtime = lambda: True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            now_iso = datetime.now(timezone.utc).isoformat()
            cid = "cid-svi-spike"
            dstore = DiscoveryStore(Path(tmp) / "database" / "discovery.db")
            dstore.add_symbol("GLD", "options_core_universe", name="SPDR Gold Trust")
            dstore.add_symbol("GOOGL", "options_core_universe", name="Alphabet Inc.")
            dstore.add_symbol("ABCDW", "news", name="Polluted Warrant")
            dstore.add_symbol("NVDL", "news", name="Leveraged ETF")
            u_syms = {r["symbol"] for r in dstore.universe()}
            self.assertIn("GLD", u_syms)
            self.assertIn("GOOGL", u_syms)
            self.assertNotIn("ABCDW", u_syms)
            self.assertNotIn("NVDL", u_syms)
            # Decimal SVI residual = +0.045 (>= 0.035) with fitted_iv present
            dstore.research(
                "option_research",
                cid,
                {
                    "contract_id": cid,
                    "symbol": "SPY",
                    "fitted_iv": 0.18,
                    "iv_surface_residual": 0.045,
                    "skew_slope": -0.12,
                    "min_ticks": {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00},
                },
                updated_at=now_iso,
            )
            sess = {"open": True, "is_extended": False, "mins_since_open": 75.0}
            base_acct = {
                "equity": 3405.56,
                "cash": 3240.56,
                "buying_power": 3240.56,
                "positions": {},
                "orders": [],
                "quotes": {"SPY": {"bid": 604.95, "ask": 605.05, "last_trade_price": 605.00, "observed_at": now_iso}},
                "option_positions": {
                    cid: {
                        "id": cid,
                        "symbol": "SPY",
                        "side": "long",
                        "option_type": "call",
                        "strike_price": 605.0,
                        "expiration_date": (datetime.now(timezone.utc) + timedelta(days=14)).strftime("%Y-%m-%d"),
                        "quantity": 1.0,
                        "average_premium": 2.00,
                        "bid": 2.40,  # mid = 2.42 (+21% >= 18% mid_pnl, below +35% TP)
                        "ask": 2.44,
                        "mark_price": 2.40,
                        "delta": 0.52,
                        "iv": 0.225,
                        "quote_updated_at": now_iso,
                    }
                },
            }
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.85, "earnings")  # Healthy trend -> sim_peak_harvest stays 'hold'
            ctrl.broker.call = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid, "bid_price": 2.40, "ask_price": 2.44, "updated_at": now_iso}}]}
                if tool == "get_option_quotes"
                else {}
            )
            # 1. Underwater check: if average_premium = 2.45 (> bid 2.40), must NOT harvest at a loss
            acct_loss = json.loads(json.dumps(base_acct))
            acct_loss["option_positions"][cid]["average_premium"] = 2.45
            self.assertEqual(len(ctrl.monitor_options(acct_loss, session=sess)), 0)

            # 2. Small decimal residual (0.015 < 0.035) -> does NOT trigger spike harvest
            dstore.research(
                "option_research",
                cid,
                {"contract_id": cid, "symbol": "SPY", "fitted_iv": 0.18, "iv_surface_residual": 0.015, "skew_slope": -0.12},
                updated_at=now_iso,
            )
            ctrl._opt_research_cache_sig = None
            ctrl.ledger.set("option_peaks", {})
            self.assertEqual(len(ctrl.monitor_options(base_acct, session=sess)), 0)

            # 3. Profitable + tight spread + decimal SVI residual 0.045 >= 0.035 -> harvests spike!
            dstore.research(
                "option_research",
                cid,
                {"contract_id": cid, "symbol": "SPY", "fitted_iv": 0.18, "iv_surface_residual": 0.045, "skew_slope": -0.12},
                updated_at=now_iso,
            )
            ctrl._opt_research_cache_sig = None
            ctrl.ledger.set("option_peaks", {})
            intents_ok = ctrl.monitor_options(base_acct, session=sess)
            self.assertEqual(len(intents_ok), 1)
            self.assertIn(intents_ok[0]["reason"], ("profit", "iv_bid_spike_harvest"))

    def test_p01_overnight_held_option_catalyst_retention_prevents_935_false_divergence_stop(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mem_db = Path(tmp) / "trading_memory.db"
            # Opened yesterday 15:00 ET (20:00 UTC), evaluated today 09:36 ET (14:36 UTC -> 18.6h wall-clock, ~1.1h RTH!)
            entry_dt = datetime(2026, 11, 17, 20, 0, 0, tzinfo=timezone.utc)
            eval_dt = datetime(2026, 11, 18, 14, 36, 0, tzinfo=timezone.utc)
            cid = "d6ba14b3-1913-4316-924a-c895ce54f323"
            record_pretrade_option_anchor(
                mem_db_path=mem_db,
                contract_id=cid,
                symbol="O",
                option_type="call",
                strike=57.5,
                expiration_date="2026-12-18",
                quantity=1,
                limit_price=1.70,
                candidate={
                    "spot": 57.48,
                    "bid": 1.65,
                    "ask": 1.75,
                    "iv": 0.205,
                    "sim_mu_eff": 0.24,
                    "gpu_mc_pop": 0.56,
                    "gpu_mc_ev": 18.0,
                    "gpu_optimal_tp_pct": 35.0,
                    "greeks": {"iv": 0.205, "delta": 0.58},
                },
                nlp_score=1.31,
                entry_ts=entry_dt.isoformat(),
            )
            anchor = get_open_anchor_for_contract(mem_db, cid)
            self.assertIsNotNone(anchor)

            ev = evaluate_held_option_sim_vs_reality(
                contract_id=cid,
                symbol="O",
                option_type="call",
                strike=57.5,
                dte_days=30.0,
                entry_premium=1.70,
                quantity=1,
                bid=1.45,
                ask=1.55,
                spot=56.85,
                iv=0.21,
                delta=0.51,
                live_nlp_score=0.176,
                fp_drift=-0.01,
                aligned_conviction=False,
                anchor=anchor,
                dividend_yield=0.0554,
                now_dt=eval_dt,
            )
            self.assertTrue(bool(ev["aligned_conviction_effective"]))
            self.assertGreater(float(ev["posterior_mu_eff"]), 0.0)
            self.assertEqual(ev["recommended_action"], "hold")

    def test_p02_normal_normal_conjugate_drift_60m_floor_and_ex_dividend_drop(self) -> None:
        entry_dt = datetime(2026, 11, 18, 14, 35, 0, tzinfo=timezone.utc)
        now_10m = entry_dt + timedelta(minutes=10)
        anchor = {
            "entry_spot": 57.50,
            "entry_iv": 0.20,
            "entry_mu_eff": 0.22,
            "entry_ts": entry_dt.isoformat(),
        }
        # 1. 10-minute -1.0% opening noise on low-vol O -> 60m observation floor keeps posterior drift positive
        res_noise = compute_posterior_option_drift(
            anchor=anchor,
            current_spot=56.92,
            current_iv=0.20,
            live_prior_mu=0.22,
            option_type="call",
            dividend_yield=0.0554,
            now_dt=now_10m,
        )
        self.assertGreater(res_noise["posterior_mu_eff"], 0.0)

        # 2. Ex-dividend mechanical drop ($0.27/sh on ex_dividend_date = 2026-11-18) -> path_z_score near 0!
        res_exdiv = compute_posterior_option_drift(
            anchor={"entry_spot": 57.50, "entry_iv": 0.20, "entry_mu_eff": 0.0, "entry_ts": (entry_dt - timedelta(days=1)).isoformat()},
            current_spot=57.23,
            current_iv=0.20,
            live_prior_mu=0.18,
            option_type="call",
            dividend_yield=0.0554,
            ex_dividend_date="2026-11-18",
            dividend_per_share=0.27,
            now_dt=now_10m,
        )
        self.assertGreater(res_exdiv["path_z_score"], -0.15)

        # 3. Sustained 3-hour -4.5% breakdown -> conjugate update shifts posterior strongly negative
        res_crash = compute_posterior_option_drift(
            anchor=anchor,
            current_spot=54.91,
            current_iv=0.22,
            live_prior_mu=-0.10,
            option_type="call",
            now_dt=entry_dt + timedelta(hours=3),
        )
        self.assertLess(res_crash["posterior_mu_eff"], -0.40)

        # 4. Degenerate zero-spot boundary -> finite safe return
        res_zero = compute_posterior_option_drift(anchor={"entry_spot": 0.0}, current_spot=0.0, current_iv=0.0, live_prior_mu=0.05, now_dt=now_10m)
        self.assertTrue(math.isfinite(res_zero["posterior_mu_eff"]))

    def test_p02_two_barrier_first_passage_and_analyt_at_gpu_mid_unbiased(self) -> None:
        p_one_barrier = analytical_first_passage_tp_prob(
            spot=100.0, strike=102.0, dte_days=21.0, iv=0.28, mu_annual=0.08,
            option_type="call", current_mid=2.00, target_option_px=2.70, stop_option_px=None, dividend_yield=0.02,
        )
        p_two_barrier = analytical_first_passage_tp_prob(
            spot=100.0, strike=102.0, dte_days=21.0, iv=0.28, mu_annual=0.08,
            option_type="call", current_mid=2.00, target_option_px=2.70, stop_option_px=1.40, dividend_yield=0.02,
        )
        self.assertLess(p_two_barrier, p_one_barrier)
        self.assertGreater(p_two_barrier, 0.0)

        # At stop barrier (current_mid <= stop_option_px) -> clamped floor 0.01
        p_stopped = analytical_first_passage_tp_prob(
            spot=96.0, strike=102.0, dte_days=21.0, iv=0.28, mu_annual=0.08,
            option_type="call", current_mid=1.38, target_option_px=2.70, stop_option_px=1.40,
        )
        self.assertAlmostEqual(p_stopped, 0.01, places=4)

        # Verify analyt_at_gpu uses 0.5 * (bid + ask) instead of ask -> zero negative pop_shift bias when quotes unchanged!
        now_dt = datetime(2026, 11, 18, 15, 30, 0, tzinfo=timezone.utc)
        analyt_ref = analytical_first_passage_tp_prob(
            spot=600.0, strike=600.0, dte_days=30.0, iv=0.18, mu_annual=0.045,
            option_type="call", current_mid=5.00, target_option_px=6.75, stop_option_px=3.75, delta=0.52,
        )
        ev = evaluate_held_option_sim_vs_reality(
            contract_id="cid-mid-check",
            symbol="SPY",
            option_type="call",
            strike=600.0,
            dte_days=30.0,
            entry_premium=5.00,
            quantity=1,
            bid=4.90,
            ask=5.10,
            spot=600.0,
            iv=0.18,
            delta=0.52,
            gpu_research={
                "spot": 600.0,
                "bid": 4.90,
                "ask": 5.10,
                "iv": 0.18,
                "sim_mu_eff": 0.045,
                "gpu_mc_price": 5.05,
                "gpu_mc_pop": 0.48,
                "gpu_mc_ev": 12.0,
                "gpu_optimal_tp_pct": 35.0,
            },
            now_dt=now_dt,
        )
        expected_blend_zero_shift = 0.55 * 0.48 + 0.45 * analyt_ref
        self.assertAlmostEqual(float(ev["live_pop"]), expected_blend_zero_shift, delta=0.002)

    def test_p02_gpu_pricer_entry_anchor_spread0_pure_q_measure_merton_call_lsm_and_dividends(self) -> None:
        try:
            import torch  # noqa: F401
            if not isinstance(getattr(torch, "__version__", None), str):
                self.skipTest("PyTorch mocked in .venv-control; verified on real CUDA under .venv-ci")
            import gpu_options_pricer as _gop_mod
            if not isinstance(getattr(getattr(_gop_mod, "torch", None), "__version__", None), str):
                self.skipTest("gpu_options_pricer loaded with mocked torch in .venv-control; verified under .venv-ci")
            GPUOptionsPricer = _gop_mod.GPUOptionsPricer
        except ImportError:
            self.skipTest("PyTorch not installed in .venv-control; verified under .venv-ci")

        pricer = GPUOptionsPricer()
        base_spec = {
            "spot": 57.50,
            "strike": 57.50,
            "bid": 1.60,
            "ask": 1.80,
            "entry_price": 1.60,
            "dividend_yield": 0.0,
            "iv": 0.22,
            "iv_eff": 0.22,
            "dte_years": 30.0 / 365.0,
            "option_type": "call",
            "mu_eff": -0.30,
            "lambda_eff": 1.5,
            "mu_j_eff": 0.0,
            "sigma_j": 0.04,
        }
        bull_spec = {**base_spec, "mu_eff": 0.35}
        div_spec = {**bull_spec, "dividend_yield": 0.06}
        res_bear, res_bull, res_div = pricer.price_contracts_batched(
            [base_spec, bull_spec, div_spec], paths=16_384, steps=32, risk_free_rate=0.045, tp_pct=0.35, sl_pct=0.30
        )
        self.assertEqual(float(res_bull["early_exercise_premium"]), 0.0)
        self.assertAlmostEqual(float(res_bull["lsm_price"]), float(res_bull["mc_price"]), places=4)
        self.assertAlmostEqual(float(res_bear["mc_price"]), float(res_bull["mc_price"]), delta=0.03)
        self.assertGreater(float(res_bull["phys_pop"]), float(res_bear["phys_pop"]))
        self.assertLess(float(res_div["mc_price"]), float(res_bull["mc_price"]))

    def test_p02_compounded_lookahead_opportunity_cost_rotation(self) -> None:
        top_cand = {
            "contract_id": "cid-nvda-sniper",
            "symbol": "NVDA",
            "type": "call",
            "strike": 145.0,
            "expiration": "2026-12-18",
            "bid": 2.40,
            "ask": 2.48,
            "maker_entry_price": 2.42,
            "dte_days": 10.0,
            "execution_eligible": True,
            "sniper_qualified": True,
            "calibrated_ev_usd": 42.0,
            "gpu_mc_ev": 42.0,
            "gpu_mc_pop": 0.58,
        }
        # 1. Ample free pool headroom ($1,500) -> NO rotation needed
        no_bind = evaluate_compounded_rotation_opportunity(
            held_symbol="O",
            held_contract_id="cid-stagnant",
            held_mid=1.625,
            held_bid=1.60,
            held_ask=1.65,
            held_qty=1,
            held_dte_days=28.0,
            held_cont_edge_usd=-2.50,
            replacement_candidates=[top_cand],
            pool_headroom_usd=1500.0,
        )
        self.assertFalse(no_bind["dominates_held"])

        # 2. Pool headroom binds ($80 < $242 outlay) + strictly dominant g* net of switching friction -> ROTATE!
        bind_rot = evaluate_compounded_rotation_opportunity(
            held_symbol="O",
            held_contract_id="cid-stagnant",
            held_mid=1.625,
            held_bid=1.60,
            held_ask=1.65,
            held_qty=1,
            held_dte_days=28.0,
            held_cont_edge_usd=-2.50,
            replacement_candidates=[top_cand],
            pool_headroom_usd=80.0,
        )
        self.assertTrue(bind_rot["dominates_held"])
        self.assertEqual(bind_rot["best_candidate_symbol"], "NVDA")

        # 3. End-to-end evaluate_held_option_sim_vs_reality emits recommended_action == 'opportunity_cost_rotation'
        entry_dt = datetime(2026, 11, 17, 15, 0, 0, tzinfo=timezone.utc)
        eval_dt = datetime(2026, 11, 18, 16, 30, 0, tzinfo=timezone.utc)
        ev_rot = evaluate_held_option_sim_vs_reality(
            contract_id="cid-stagnant",
            symbol="O",
            option_type="call",
            strike=57.5,
            dte_days=28.0,
            entry_premium=1.70,
            quantity=1,
            bid=1.60,
            ask=1.65,
            spot=57.15,
            iv=0.20,
            delta=0.48,
            anchor={"entry_spot": 57.45, "entry_iv": 0.20, "entry_mu_eff": 0.045, "entry_ts": entry_dt.isoformat()},
            replacement_candidates=[top_cand],
            pool_headroom_usd=80.0,
            now_dt=eval_dt,
        )
        self.assertEqual(ev_rot["recommended_action"], "opportunity_cost_rotation")

    def test_p11_skipped_intent_terminal_and_broker_budget_priority_lane(self) -> None:
        self.assertIn("skipped", TERMINAL)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ledger = Ledger(Path(tmp) / "control.db")
            ledger.record_skipped_intent("opt_buy:cid_apld:2026-11-18:w0:maker_s2", "APLD", "option", "walk_away_spread")
            self.assertEqual(ledger.unresolved(), [])
            self.assertEqual(ledger.pending(), [])

            # High-priority lane (id=2) bypasses normal background discovery burst (id=1)
            budget_db = Path(tmp) / "broker_requests.db"
            with closing(sqlite3.connect(budget_db)) as bconn, bconn:
                bconn.execute("CREATE TABLE IF NOT EXISTS budget(id INTEGER PRIMARY KEY, next_at REAL NOT NULL)")
                bconn.execute("INSERT OR REPLACE INTO budget VALUES (1, ?)", (time.time() + 12.0,))
            t0 = time.perf_counter()
            wait_for_slot(budget_db, rate=3.0, priority="high")
            high_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(high_ms, 80.0)

    def test_p11_portfolio_greek_engine_counter_trend_corridor_and_stop_adjusted_cvar_kelly(self) -> None:
        cfg = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
        eng = PortfolioGreekEngine(cfg)
        acct_base = {
            "equity": 3400.0,
            "cash": 3400.0,
            "buying_power": 3400.0,
            "positions": {},
            "option_positions": {},
        }
        greeks_empty = eng.calculate_portfolio_greeks(acct_base)
        # 1. BULL regime: +$3,200 call delta (aligned <= 1.35*3400 = $4,590) admitted; -$2,500 put delta (counter-trend > 0.65*3400 = $2,210) blocked!
        bull_call_intent = SimpleNamespace(
            symbol="SPY", side="buy", direction="debit", quantity=1, limit_price=2.00, planned_loss=100.0, theme="broad_index_etf",
            quote={"dte": 14, "theta": -0.05, "delta_usd": 3200.0},
        )
        bull_put_intent = SimpleNamespace(
            symbol="SPY", side="buy", direction="debit", quantity=1, limit_price=2.00, planned_loss=100.0, theme="broad_index_etf",
            quote={"dte": 14, "theta": -0.05, "delta_usd": -2500.0},
        )
        ok_bull_call, _, _ = eng.evaluate_greek_admission(greeks_empty, bull_call_intent, acct_base, regime="BULL")
        bad_bull_put, reason_bp, _ = eng.evaluate_greek_admission(greeks_empty, bull_put_intent, acct_base, regime="BULL")
        self.assertTrue(ok_bull_call)
        self.assertFalse(bad_bull_put)
        self.assertIn("corridor", reason_bp)

        # 2. BEAR regime: -$3,200 put delta (aligned <= 1.35*3400) admitted; +$2,500 call delta (counter-trend > 0.65*3400) blocked!
        bear_put_intent = SimpleNamespace(
            symbol="SPY", side="buy", direction="debit", quantity=1, limit_price=2.00, planned_loss=100.0, theme="broad_index_etf",
            quote={"dte": 14, "theta": -0.05, "delta_usd": -3200.0},
        )
        bear_call_intent = SimpleNamespace(
            symbol="SPY", side="buy", direction="debit", quantity=1, limit_price=2.00, planned_loss=100.0, theme="broad_index_etf",
            quote={"dte": 14, "theta": -0.05, "delta_usd": 2500.0},
        )
        ok_bear_put, _, _ = eng.evaluate_greek_admission(greeks_empty, bear_put_intent, acct_base, regime="BEAR")
        bad_bear_call, _, _ = eng.evaluate_greek_admission(greeks_empty, bear_call_intent, acct_base, regime="BEAR")
        self.assertTrue(ok_bear_put)
        self.assertFalse(bad_bear_call)

        # 3. Stop-adjusted CVaR-Kelly sizing scales multi-contract high-conviction setup within 12% NAV ceiling
        q_high = calculate_cvar_kelly_sizing(
            ev_net=34.0,
            max_loss=150.0,
            cvar_99=0.45,
            confidence=0.64,
            nav=3405.56,
            stop_loss_frac=0.30,
        )
        self.assertGreaterEqual(q_high, 2)
        self.assertLessEqual(q_high * 150.0, 0.12 * 3405.56 + 1e-6)

    def test_p12_ci_proto_single_step_bucket_aci_60_bucket_rth_skill_and_iso_utc(self) -> None:
        # 1. _is_nyse_rth_window_utc accepts ISO strings without _parse_ts_utc NameError
        self.assertTrue(_is_nyse_rth_window_utc("2026-11-17T15:00:00Z", "2026-11-17T16:00:00Z"))
        self.assertFalse(_is_nyse_rth_window_utc("2026-11-17T13:00:00Z", "2026-11-17T14:00:00Z"))

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mem_db = Path(tmp) / "trading_memory.db"
            ensure_ci_tables(mem_db)
            upsert_ci_calibration_state(mem_db, {"scope_key": "T2", "horizon_key": "intraday_1h", "conformal_offset_log": 0.0, "resolved_n": 0})
            orig_1 = datetime(2026, 11, 17, 15, 0, 0, tzinfo=timezone.utc).isoformat()
            due_1 = datetime(2026, 11, 17, 16, 0, 0, tzinfo=timezone.utc).isoformat()
            now_1 = datetime(2026, 11, 17, 16, 15, 0, tzinfo=timezone.utc)
            q_narrow = [99.8, 99.85, 99.9, 99.95, 100.0, 100.05, 100.1, 100.15, 100.2]
            q_t0 = [97.0, 98.0, 98.8, 99.4, 100.0, 100.6, 101.2, 102.0, 103.0]

            # 2. 36 distinct symbols in ONE 5-minute bucket all missing coverage -> steps conformal_offset_log ONCE (+0.024), NOT 36x (+0.85)!
            syms_36 = [f"S{i:02d}" for i in range(36)]
            with closing(sqlite3.connect(mem_db)) as conn, conn:
                for s in syms_36:
                    conn.execute(
                        """INSERT INTO ci_forecasts (
                            forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                            origin_ts, target_due_ts, template_id, origin_spot, raw_quantiles_json, cal_quantiles_json, analog_summary_json
                        ) VALUES (?, ?, 'intraday_1h', 12, 300, ?, ?, 'T2', 100.0, ?, ?, ?)""",
                        (f"b1-{s}", s, orig_1, due_1, json.dumps(q_t0), json.dumps(q_narrow), json.dumps({"t0_cal_quantiles": q_t0})),
                    )
            spots_miss = {s: 101.50 for s in syms_36}
            intraday_bars_b1 = {s: [{"bar_end_ts": due_1, "as_of": due_1, "close": 101.50}] for s in syms_36}
            grade_matured_forecasts(
                mem_db_path=mem_db, spots=spots_miss, intraday_bars=intraday_bars_b1, now_utc=now_1, enforce_rth_intraday=True
            )
            st_b1 = load_ci_calibration_state(mem_db)[("T2", "intraday_1h")]
            self.assertAlmostEqual(float(st_b1["conformal_offset_log"]), 0.03 * (1.0 - 0.20), places=5)
            # Only 1 distinct time bucket (resolved_n = 1 < 30) -> stays SHADOW despite 36 panel rows!
            self.assertEqual(int(st_b1["resolved_n"]), 1)
            self.assertEqual(st_b1["promotion_mode"], "SHADOW")

            # 3. Add 39 more distinct 5-minute RTH buckets across 2 RTH days with 80% coverage & strong CRPS skill -> CALIBRATED_LIVE!
            q_good = [99.0, 99.3, 99.6, 99.8, 100.0, 100.2, 100.4, 100.7, 101.0]
            day_bases = (
                datetime(2026, 11, 16, 14, 35, 0, tzinfo=timezone.utc),
                datetime(2026, 11, 17, 15, 5, 0, tzinfo=timezone.utc),
            )
            now_dt = datetime(2026, 11, 17, 20, 30, 0, tzinfo=timezone.utc)
            with closing(sqlite3.connect(mem_db)) as conn, conn:
                for b_idx in range(39):
                    b_base = day_bases[b_idx // 20]
                    b_orig = (b_base + timedelta(minutes=5 * (b_idx % 20))).isoformat()
                    b_due = (b_base + timedelta(minutes=5 * (b_idx % 20) + 60)).isoformat()
                    for s_i, s in enumerate(syms_36[:10]):
                        q_use = q_good if s_i < 8 else [98.0, 98.2, 98.4, 98.5, 98.6, 98.7, 98.8, 98.9, 99.0]
                        conn.execute(
                            """INSERT INTO ci_forecasts (
                                forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                                origin_ts, target_due_ts, template_id, origin_spot, raw_quantiles_json, cal_quantiles_json, analog_summary_json
                            ) VALUES (?, ?, 'intraday_1h', 12, 300, ?, ?, 'T2', 100.0, ?, ?, ?)""",
                            (f"bm-{b_idx}-{s}", s, b_orig, b_due, json.dumps(q_t0), json.dumps(q_use), json.dumps({"t0_cal_quantiles": q_t0})),
                        )
            spots_hit = {s: 100.10 for s in syms_36}
            intraday_bars_hit = {
                s: [
                    {"as_of": (day_bases[d] + timedelta(minutes=60 + 5 * m)).isoformat(), "close": 100.10}
                    for d in (0, 1)
                    for m in range(20)
                ]
                for s in syms_36
            }
            grade_matured_forecasts(
                mem_db_path=mem_db, spots=spots_hit, intraday_bars=intraday_bars_hit, now_utc=now_dt, enforce_rth_intraday=True
            )
            st_40 = load_ci_calibration_state(mem_db)[("T2", "intraday_1h")]
            self.assertEqual(int(st_40["resolved_n"]), 40)
            self.assertEqual(st_40["promotion_mode"], "CALIBRATED_LIVE")
            self.assertGreater(float(st_40["effective_weight"]), 0.25)

    def test_p12_gld_unpolluted_catalyst_veto_llm_dedup_and_osint_502_precedence(self) -> None:
        self.assertNotIn("GLD", POLLUTED_ETF_OR_DERIVATIVE_TICKERS)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "database").mkdir(parents=True, exist_ok=True)
            (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
            (tmp_root / "logs").mkdir(parents=True, exist_ok=True)
            cfg = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
            (tmp_root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            disc_cfg = {"sec_user_agent": "TestAgent test@example.com", "osint_batch_symbols": 2, "headlinefeed_daily_cap": 100}
            (tmp_root / "trading_control" / "discovery_config.json").write_text(json.dumps(disc_cfg), encoding="utf-8")

            store = DiscoveryStore(tmp_root / "database" / "discovery.db")
            now_dt = datetime(2026, 11, 18, 1, 0, 0, tzinfo=timezone.utc)
            exp_iso = (now_dt + timedelta(hours=18)).isoformat()
            obs_iso = (now_dt - timedelta(minutes=25)).isoformat()

            # 1. NVDA: raw regex `news:` risk (-0.78) superseded by `llm:` earnings (+0.76) -> Call NOT vetoed!
            aid_nvda = "1dc3246317d5a0c4302dce18051bd17acdaad2da"
            store.catalyst("NVDA", "risk", -0.78, 0.85, {"article_id": aid_nvda}, exp_iso, key=f"news:{aid_nvda}:NVDA", observed_at=obs_iso)
            store.catalyst("NVDA", "llm_earnings", 0.76, 0.90, {"article_id": aid_nvda}, exp_iso, key=f"llm:{aid_nvda}:NVDA", observed_at=obs_iso)
            self.assertEqual(check_discovery_veto(tmp_root / "database" / "control.db", "NVDA", now=now_dt, option_type="call"), "")

            # 2. AAPL: raw regex `news:` upgrade (+0.80) superseded by `llm:` downgrade (-0.78) -> Put NOT vetoed!
            aid_aapl = "fb4f176639c23c4f2e1bcd66fa694bbca04b8278"
            store.catalyst("AAPL", "upgrade", 0.80, 0.85, {"article_id": aid_aapl}, exp_iso, key=f"news:{aid_aapl}:AAPL", observed_at=obs_iso)
            store.catalyst("AAPL", "downgrade", -0.78, 0.90, {"article_id": aid_aapl}, exp_iso, key=f"llm:{aid_aapl}:AAPL", observed_at=obs_iso)
            self.assertEqual(check_discovery_veto(tmp_root / "database" / "control.db", "AAPL", now=now_dt, option_type="put"), "")

            # 3. OSINTWorker: 8-K with items '5.02,7.01,9.01' (routine officer departure) -> direction 0.0; '2.02,5.02,7.01' -> +0.42
            from datetime import timezone as _tz
            from zoneinfo import ZoneInfo

            today_et_iso = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
            store.add_symbol("O", "configured_or_held", name="REALTY INCOME CORP")
            store.set("sec_directory", {"O": {"ticker": "O", "title": "REALTY INCOME CORP", "cik_str": 726728}})
            store.set("sec_directory_date", datetime.now(_tz.utc).date().isoformat())
            store.set("cisa_catalog", {"vulnerabilities": []})
            store.set("cisa_date", datetime.now(_tz.utc).date().isoformat())

            fake_sec = {
                "filings": {
                    "recent": {
                        "form": ["8-K", "8-K"],
                        "filingDate": [today_et_iso, today_et_iso],
                        "accessionNumber": ["0001104659-26-129070", "0001104659-26-129071"],
                        "primaryDocument": ["o-502.htm", "o-202.htm"],
                        "items": ["5.02,7.01,9.01", "2.02,5.02,7.01"],
                    }
                }
            }

            def _fake_fetch(url: str, *a, **kw) -> str:
                if "CIK0000726728.json" in url:
                    return json.dumps(fake_sec)
                return json.dumps({"results": []})

            with patch("trading_control.osint_worker.fetch", side_effect=_fake_fetch), patch("time.sleep", return_value=None):
                ow = OSINTWorker(tmp_root)
                ow._broker = MagicMock(schemas={})
                ow.cycle()

            with store.connect() as c:
                d_502 = c.execute("SELECT direction FROM catalysts WHERE id='sec:0001104659-26-129070:O'").fetchone()[0]
                d_202 = c.execute("SELECT direction FROM catalysts WHERE id='sec:0001104659-26-129071:O'").fetchone()[0]
            self.assertEqual(float(d_502), 0.0)
            self.assertAlmostEqual(float(d_202), 0.42, places=2)

    def test_r2_two_barrier_reflection_log_space_monotonicity_no_clamp_collapse(self) -> None:
        """Widening the stop-loss barrier must NEVER decrease TP-before-SL hitting probability."""
        p_single = analytical_first_passage_tp_prob(
            spot=100.0, strike=100.0, iv=0.08, dte_days=365.0, current_mid=3.0,
            target_option_px=3.20, mu_annual=-1.80, option_type="call", delta=0.50, gamma=0.0, stop_option_px=None,
        )
        p_tight_sl = analytical_first_passage_tp_prob(
            spot=100.0, strike=100.0, iv=0.08, dte_days=365.0, current_mid=3.0,
            target_option_px=3.20, mu_annual=-1.80, option_type="call", delta=0.50, gamma=0.0, stop_option_px=2.10,
        )
        p_wide_sl = analytical_first_passage_tp_prob(
            spot=100.0, strike=100.0, iv=0.08, dte_days=365.0, current_mid=3.0,
            target_option_px=3.20, mu_annual=-1.80, option_type="call", delta=0.50, gamma=0.0, stop_option_px=0.90,
        )
        self.assertGreater(p_single, 0.09)
        self.assertGreaterEqual(p_wide_sl, p_tight_sl)
        self.assertLessEqual(p_wide_sl, p_single)

    def test_r2_prod_limited_margin_pdt_not_bypassed_by_settled_cash_and_et_created_date(self) -> None:
        """On prod Limited Margin Account YOUR_RH_ACCOUNT_ID, settled cash must NOT bypass FINRA Rule 4210 PDT gates."""
        import zoneinfo
        from trading_control.pdt_and_settlement import PDTGovernor

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ctrl = _make_isolated_controller(Path(tmp))
            ctrl._is_live_runtime = lambda: True
            ctrl._is_prod_workspace_root = lambda: True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            quote_now_dt = datetime.now(timezone.utc)
            now_iso = quote_now_dt.isoformat()
            ny_tz = zoneinfo.ZoneInfo("America/New_York")
            t5 = sorted(PDTGovernor(config={}).get_trailing_sessions(count=5, as_of=quote_now_dt))
            pre_d1 = t5[1].isoformat()
            pre_d2 = t5[2].isoformat()
            act_d = t5[3].isoformat()
            post_d = t5[4].isoformat()
            cur_sess_d = (t5[4] + timedelta(days=1)).isoformat()
            ctrl.config["limited_margin_activation_date"] = act_d
            ctrl.config["finra_4210_mode"] = "legacy_pdt"
            ctrl.config["pdt_discretionary_tokens"] = 2
            ctrl.config["pdt_hard_limit_tokens"] = 3
            cid = "cid-pdt-prod-guard"

            def _mk_rt(sym: str, dt_str: str, tag: str) -> list:
                return [
                    {
                        "id": f"buy-{tag}",
                        "account_number": "YOUR_RH_ACCOUNT_ID",
                        "symbol": sym,
                        "side": "buy",
                        "state": "filled",
                        "quantity": "1",
                        "cumulative_quantity": "1",
                        "created_at": f"{dt_str}T14:40:00Z",
                        "last_transaction_at": f"{dt_str}T14:40:00Z",
                    },
                    {
                        "id": f"sell-{tag}",
                        "account_number": "YOUR_RH_ACCOUNT_ID",
                        "symbol": sym,
                        "side": "sell",
                        "state": "filled",
                        "quantity": "1",
                        "cumulative_quantity": "1",
                        "created_at": f"{dt_str}T15:10:00Z",
                        "last_transaction_at": f"{dt_str}T15:10:00Z",
                    },
                ]

            # 4 pre-Limited-Margin cash-account round-trips + 2 post-activation round-trips
            orders_hist = (
                _mk_rt("AAPL", pre_d1, "c1")
                + _mk_rt("MSFT", pre_d1, "c2")
                + _mk_rt("AMZN", pre_d2, "c3")
                + _mk_rt("GOOGL", pre_d2, "c4")
                + _mk_rt("TLT", post_d, "m1")
                + _mk_rt("QQQ", post_d, "m2")
            )
            gov = PDTGovernor(config=ctrl.config)
            st = gov.get_token_status(orders=orders_hist, as_of=quote_now_dt)
            self.assertEqual(st["rolling_5d_day_trades"], 2)

            sess = {"open": True, "is_extended": False, "session": cur_sess_d, "mins_since_open": 60.0}
            exp_future = (quote_now_dt.date() + timedelta(days=28)).isoformat()
            base_acct = {
                "equity": 3405.56,
                "cash": 3240.56,
                "buying_power": 3240.56,
                "unsettled_funds": 129.90,
                "unsettled_reinvested": 0.0,
                "account_type": "limited_margin",
                "limited_margin": True,
                "option_level": "option_level_2",
                "positions": {},
                "orders": orders_hist,
                "quotes": {"SPY": {"bid": 604.95, "ask": 605.05, "last_trade_price": 605.00, "observed_at": now_iso}},
                "option_positions": {
                    cid: {
                        "id": cid,
                        "symbol": "SPY",
                        "side": "long",
                        "option_type": "call",
                        "strike_price": 605.0,
                        "expiration_date": exp_future,
                        "quantity": 1.0,
                        "average_premium": 2.00,
                        "bid": 2.80,
                        "ask": 2.84,
                        "mark_price": 2.82,
                        "delta": 0.55,
                        "iv": 0.18,
                        "created_at": f"{cur_sess_d}T14:45:00Z",  # Same-day open on cur_sess_d ET!
                        "quote_updated_at": now_iso,
                    }
                },
            }
            ctrl.broker.call = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid, "bid_price": base_acct["option_positions"][cid]["bid"], "ask_price": base_acct["option_positions"][cid]["ask"], "updated_at": now_iso}}]}
                if tool == "get_option_quotes"
                else {}
            )
            # 1. Discretionary profit exit at rolling_dts == 2 -> MUST BE BLOCKED even though cash ($3,240.56) > unsettled ($129.90)!
            self.assertEqual(len(ctrl.monitor_options(base_acct, session=sess)), 0)

            # 2. Emergency stop at rolling_dts == 2 -> PERMITTED via reserved Token #3!
            ctrl.ledger.set("option_peaks", {})
            acct_stop = json.loads(json.dumps(base_acct))
            acct_stop["option_positions"][cid]["bid"] = 1.30
            acct_stop["option_positions"][cid]["ask"] = 1.34
            acct_stop["option_positions"][cid]["mark_price"] = 1.32
            ctrl.broker.call = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid, "bid_price": 1.30, "ask_price": 1.34, "updated_at": now_iso}}]}
                if tool == "get_option_quotes"
                else {}
            )
            props_t3 = ctrl.monitor_options(acct_stop, session=sess)
            self.assertEqual(len(props_t3), 1)
            self.assertEqual(props_t3[0]["reason"], "stop")

            # 2b. Emergency stop at rolling_dts == 3 (Token #4) -> HARD BLOCKED even on emergency stop!
            acct_t4 = json.loads(json.dumps(acct_stop))
            acct_t4["orders"] = orders_hist + _mk_rt("IWM", post_d, "m3")
            self.assertEqual(len(ctrl.monitor_options(acct_t4, session=sess)), 0)

            # 3. Overnight position with post-midnight UTC timestamp ('19:05 ET' on post_d == cur_sess_d in UTC) -> EXEMPT!
            ctrl.ledger.set("option_peaks", {})
            overnight_utc_iso = datetime(t5[4].year, t5[4].month, t5[4].day, 19, 5, tzinfo=ny_tz).astimezone(timezone.utc).isoformat()
            acct_overnight = json.loads(json.dumps(base_acct))
            acct_overnight["option_positions"][cid]["created_at"] = overnight_utc_iso
            ctrl.broker.call = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid, "bid_price": 2.80, "ask_price": 2.84, "updated_at": now_iso}}]}
                if tool == "get_option_quotes"
                else {}
            )
            props_ov = ctrl.monitor_options(acct_overnight, session=sess)
            self.assertEqual(len(props_ov), 1)
            self.assertEqual(props_ov[0]["reason"], "profit")

    def test_r2_multi_cycle_opportunity_cost_rotation_smart_peg_partial_fill_and_anchor_close(self) -> None:
        """Multi-cycle RTH test of opportunity_cost_rotation: Stage-1 maker peg -> 1/2 partial fill -> 32s Stage-2 step-down + anchor reason preservation."""
        from trading_control.option_sim_tracker import close_option_anchor

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ctrl = _make_isolated_controller(Path(tmp))
            ctrl._is_live_runtime = lambda: True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.broker.schemas = {"cancel_option_order": {}}
            now_dt = datetime.now(timezone.utc)
            now_iso = now_dt.isoformat()
            entry_dt = now_dt - timedelta(days=4, hours=2)
            cid = "cid-o-rot-multicycle"
            nickel_ticks = {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}
            mem_db = Path(tmp) / "database" / "trading_memory.db"

            record_pretrade_option_anchor(
                mem_db_path=mem_db,
                contract_id=cid,
                symbol="O",
                option_type="call",
                strike=57.5,
                expiration_date="2026-12-18",
                quantity=2,
                limit_price=1.70,
                candidate={"spot": 57.50, "bid": 1.65, "ask": 1.75, "iv": 0.20, "greeks": {"iv": 0.20, "delta": 0.50}},
                entry_ts=entry_dt.isoformat(),
            )
            top_cand = {
                "contract_id": "cid-nvda-dom",
                "symbol": "NVDA",
                "type": "call",
                "strike": 145.0,
                "expiration": "2026-12-18",
                "bid": 2.40,
                "ask": 2.48,
                "maker_entry_price": 2.42,
                "dte_days": 10.0,
                "execution_eligible": True,
                "sniper_qualified": True,
                "calibrated_ev_usd": 45.0,
                "gpu_mc_ev": 45.0,
                "gpu_mc_pop": 0.60,
            }
            ctrl.ledger.set("option_discovery", {"observed_at": now_iso, "candidates": [top_cand]})
            dstore = DiscoveryStore(Path(tmp) / "database" / "discovery.db")
            dstore.add_symbol("GLD", "options_core_universe", name="SPDR Gold Trust")
            dstore.add_symbol("GOOGL", "options_core_universe", name="Alphabet Inc.")
            dstore.add_symbol("ABCDW", "news", name="Polluted Warrant")
            dstore.add_symbol("NVDL", "news", name="Leveraged ETF")
            u_syms = {r["symbol"] for r in dstore.universe()}
            self.assertIn("GLD", u_syms)
            self.assertIn("GOOGL", u_syms)
            self.assertNotIn("ABCDW", u_syms)
            self.assertNotIn("NVDL", u_syms)
            dstore.research("option_research", cid, {"contract_id": cid, "symbol": "O", "min_ticks": nickel_ticks}, updated_at=now_iso)

            submitted_orders = []

            def _submit_track(intent, *a, **kw):
                oid = f"ord-rot-{len(submitted_orders) + 1}"
                ctrl.ledger.reserve(intent, SimpleNamespace(cash_reservation=0.0, risk_reservation=0.0))
                ctrl.ledger.update_intent(intent.ref_id, "submitted", oid)
                submitted_orders.append((oid, intent))
                return {"state": "submitted", "order_id": oid, "intent": intent}

            ctrl.executor.submit = _submit_track
            canceled_ids = []

            def _broker_call(tool, args):
                if tool == "get_option_quotes":
                    return {"results": [{"quote": {"instrument_id": cid, "bid_price": 1.60, "ask_price": 1.75, "delta": 0.48, "implied_volatility": 0.20, "updated_at": now_iso}}]}
                if tool == "cancel_option_order":
                    canceled_ids.append(args["order_id"])
                    return {"id": args["order_id"], "state": "cancelled"}
                return {}

            ctrl.broker.call = _broker_call
            sess = {"open": True, "is_extended": False, "session": "2026-11-18", "mins_since_open": 120.0}
            acct_c1 = {
                "equity": 3405.56,
                "cash": 1080.0,
                "buying_power": 1080.0,
                "options_liquidation_headroom": 60.0,
                "positions": {},
                "orders": [],
                "quotes": {"O": {"bid": 57.10, "ask": 57.14, "last_trade_price": 57.12, "observed_at": now_iso}},
                "option_positions": {
                    cid: {
                        "id": cid,
                        "symbol": "O",
                        "side": "long",
                        "option_type": "call",
                        "strike_price": 57.5,
                        "expiration_date": "2026-12-18",
                        "quantity": 2.0,
                        "average_premium": 1.70,
                        "bid": 1.60,
                        "ask": 1.75,
                        "mark_price": 1.675,
                        "delta": 0.48,
                        "iv": 0.20,
                        "created_at": entry_dt.isoformat(),
                        "pool_headroom_usd": 60.0,
                        "replacement_candidates": [top_cand],
                    }
                },
            }

            # Cycle 1: Emits Stage-1 Stoikov maker peg ($1.65 on $1.60 x $1.75 $0.05-tick spread) for 2 contracts
            props_c1 = ctrl.monitor_options(acct_c1, session=sess)
            self.assertEqual(len(props_c1), 1)
            self.assertEqual(props_c1[0]["reason"], "opportunity_cost_rotation")
            self.assertEqual(props_c1[0]["peg_stage"], "maker_stage1")
            self.assertEqual(int(props_c1[0]["quantity"]), 2)
            self.assertIn(float(props_c1[0]["limit_price"]), (1.65, 1.70))
            oid_s1 = submitted_orders[0][0]

            # Partial fill of 1/2 contracts at $1.65, then 35s elapses with 1 contract remaining open on order oid_s1
            close_option_anchor(
                mem_db_path=mem_db,
                contract_id=cid,
                exit_price=1.65,
                realized_pnl=-5.0,
                exit_reason="long_call",  # Generic broker label -> must infer 'opportunity_cost_rotation' from trajectory!
                closed_quantity=1.0,
                close_order_id=oid_s1,
            )
            anc_mid = get_open_anchor_for_contract(mem_db, cid)
            self.assertIsNotNone(anc_mid)
            self.assertEqual(anc_mid["exit_reason"], "opportunity_cost_rotation")
            self.assertAlmostEqual(float(anc_mid["closed_quantity"]), 1.0, places=4)

            # Cycle 2 (t + 35s): Cancels resting Stage-1 order and steps down to Stage-2 bid_snapped ($1.60) for remaining 1 contract!
            acct_c2 = json.loads(json.dumps(acct_c1))
            acct_c2["option_positions"][cid]["quantity"] = 1.0
            acct_c2["orders"] = [
                {
                    "id": oid_s1,
                    "state": "partially_filled",
                    "price": str(props_c1[0]["limit_price"]),
                    "created_at": (datetime.now(timezone.utc) - timedelta(seconds=36)).isoformat(),
                    "legs": [{"option_id": cid, "position_effect": "close", "side": "sell"}],
                }
            ]
            props_c2 = ctrl.monitor_options(acct_c2, session=sess)
            self.assertIn(oid_s1, canceled_ids)
            self.assertEqual(len(props_c2), 1)
            self.assertEqual(props_c2[0]["reason"], "opportunity_cost_rotation")
            self.assertEqual(props_c2[0]["peg_stage"], "taker_stage2")
            self.assertEqual(int(props_c2[0]["quantity"]), 1)
            self.assertAlmostEqual(float(props_c2[0]["limit_price"]), 1.60, places=4)

    def test_r2_spot_breakout_does_not_false_trigger_bid_dislocation_and_gld_instrument_allowed(self) -> None:
        from trading_control.news_worker import is_non_equity_instrument, resolve_company_to_symbol

        # 1. GLD ('SPDR Gold Trust') is allowed in news/universe resolution both with allow_etf=True and False
        self.assertFalse(is_non_equity_instrument("SPDR Gold Trust", "GLD", allow_etf=True))
        self.assertFalse(is_non_equity_instrument("SPDR Gold Trust", "GLD", allow_etf=False))
        resolved_gld = resolve_company_to_symbol("SPDR Gold Trust (NYSE: GLD)")
        self.assertIsNotNone(resolved_gld)
        self.assertEqual(resolved_gld[0], "GLD")

        # 2. Pure underlying spot breakout between 2m OptionsWorker cycles updates model_fv via live_sim_price (no premature +18% harvest)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ctrl = _make_isolated_controller(Path(tmp))
            ctrl._is_live_runtime = lambda: True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.85, "earnings")
            now_iso = datetime.now(timezone.utc).isoformat()
            cid = "cid-o-breakout-runner"
            dstore = DiscoveryStore(Path(tmp) / "database" / "discovery.db")
            dstore.add_symbol("GLD", "options_core_universe", name="SPDR Gold Trust")
            dstore.add_symbol("GOOGL", "options_core_universe", name="Alphabet Inc.")
            dstore.add_symbol("ABCDW", "news", name="Polluted Warrant")
            dstore.add_symbol("NVDL", "news", name="Leveraged ETF")
            u_syms = {r["symbol"] for r in dstore.universe()}
            self.assertIn("GLD", u_syms)
            self.assertIn("GOOGL", u_syms)
            self.assertNotIn("ABCDW", u_syms)
            self.assertNotIn("NVDL", u_syms)
            # Stale GPU snapshot from 75s ago at spot=$58.00 had gpu_mc_price=$1.60, zero SVI residual, normal IV rank 0.45
            dstore.research(
                "option_research",
                cid,
                {
                    "contract_id": cid,
                    "symbol": "O",
                    "spot": 58.00,
                    "bid": 1.55,
                    "ask": 1.65,
                    "iv": 0.19,
                    "iv_rank": 0.45,
                    "fitted_iv": 0.19,
                    "iv_surface_residual": 0.002,
                    "skew_slope": -0.05,
                    "gpu_mc_price": 1.60,
                    "gpu_mc_pop": 0.58,
                    "gpu_pathwise_ev": 14.0,
                    "min_ticks": {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00},
                },
                updated_at=now_iso,
            )
            # Underlying O breaks out +$1.10 to $59.10 -> delta 0.62 lifts call bid naturally to $2.05 (mid=$2.075, +22% < +35% TP)
            acct = {
                "equity": 3405.56,
                "cash": 3240.56,
                "buying_power": 3240.56,
                "positions": {},
                "orders": [],
                "quotes": {"O": {"bid": 59.08, "ask": 59.12, "last_trade_price": 59.10, "observed_at": now_iso}},
                "option_positions": {
                    cid: {
                        "id": cid,
                        "symbol": "O",
                        "side": "long",
                        "option_type": "call",
                        "strike_price": 57.5,
                        "expiration_date": "2026-12-18",
                        "quantity": 1.0,
                        "average_premium": 1.70,
                        "bid": 2.05,
                        "ask": 2.10,
                        "mark_price": 2.075,
                        "delta": 0.62,
                        "gamma": 0.11,
                        "iv": 0.19,
                        "created_at": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
                        "quote_updated_at": now_iso,
                    }
                },
            }
            ctrl.broker.call = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid, "bid_price": 2.05, "ask_price": 2.10, "delta": 0.62, "gamma": 0.11, "implied_volatility": 0.19, "updated_at": now_iso}}]}
                if tool == "get_option_quotes"
                else {}
            )
            sess = {"open": True, "is_extended": False, "session": "2026-11-18", "mins_since_open": 45.0}
            self.assertEqual(len(ctrl.monitor_options(acct, session=sess)), 0)

    def test_r2_opening_bell_930_to_935_transition_on_live_o_call_with_settlement(self) -> None:
        """Simulates overnight held O 2026-12-18 $57.50C across 09:31 ET opening auction -> 09:35:10 ET RTH transition."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ctrl = _make_isolated_controller(Path(tmp))
            ctrl._is_live_runtime = lambda: True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.17, "news")
            cid = "d6ba14b3-1913-4316-924a-c895ce54f323"
            mem_db = Path(tmp) / "database" / "trading_memory.db"
            entry_dt = datetime(2026, 11, 17, 20, 47, 6, tzinfo=timezone.utc)
            open_931_dt = datetime(2026, 11, 18, 14, 31, 0, tzinfo=timezone.utc)
            rth_935_dt = datetime(2026, 11, 18, 14, 35, 10, tzinfo=timezone.utc)
            nickel_ticks = {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}

            record_pretrade_option_anchor(
                mem_db_path=mem_db,
                contract_id=cid,
                symbol="O",
                option_type="call",
                strike=57.5,
                expiration_date="2026-12-18",
                quantity=1,
                limit_price=1.70,
                candidate={"spot": 58.185, "bid": 1.65, "ask": 1.75, "iv": 0.1796, "sim_mu_eff": 0.1858, "gpu_mc_pop": 0.4821, "greeks": {"iv": 0.1796, "delta": 0.625}},
                nlp_score=1.0484,
                entry_ts=entry_dt.isoformat(),
            )
            dstore = DiscoveryStore(Path(tmp) / "database" / "discovery.db")
            dstore.add_symbol("GLD", "options_core_universe", name="SPDR Gold Trust")
            dstore.add_symbol("GOOGL", "options_core_universe", name="Alphabet Inc.")
            dstore.add_symbol("ABCDW", "news", name="Polluted Warrant")
            dstore.add_symbol("NVDL", "news", name="Leveraged ETF")
            u_syms = {r["symbol"] for r in dstore.universe()}
            self.assertIn("GLD", u_syms)
            self.assertIn("GOOGL", u_syms)
            self.assertNotIn("ABCDW", u_syms)
            self.assertNotIn("NVDL", u_syms)
            dstore.research(
                "option_research",
                cid,
                {"contract_id": cid, "symbol": "O", "min_ticks": nickel_ticks, "dividend_yield": 0.055423, "ex_dividend_date": "2026-11-30"},
                updated_at=rth_935_dt.isoformat(),
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            acct = {
                "equity": 3405.56,
                "cash": 3240.56,
                "buying_power": 3240.56,
                "unsettled_funds": 129.90,
                "positions": {},
                "orders": [],
                "quotes": {"O": {"bid": 57.55, "ask": 57.61, "last_trade_price": 57.58, "observed_at": now_iso}},
                "option_positions": {
                    cid: {
                        "id": cid,
                        "symbol": "O",
                        "side": "long",
                        "option_type": "call",
                        "strike_price": 57.5,
                        "expiration_date": "2026-12-18",
                        "quantity": 1.0,
                        "average_premium": 1.70,
                        "bid": 1.45,
                        "ask": 1.85,
                        "mark_price": 1.65,
                        "delta": 0.56,
                        "iv": 0.19,
                        "created_at": entry_dt.isoformat(),
                        "quote_updated_at": now_iso,
                    }
                },
            }
            # 1. At 09:31 ET (wide $1.45 x $1.85 opening indication, open_time = 14:30 UTC): cooldown protects position
            ctrl.broker.call = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid, "bid_price": 1.45, "ask_price": 1.85, "delta": 0.56, "implied_volatility": 0.19, "updated_at": now_iso}}]}
                if tool == "get_option_quotes"
                else {}
            )
            sess_931 = {
                "open": True,
                "is_extended": False,
                "session": "2026-11-18",
                "open_time": (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat(),
                "mins_since_open": 1.0,
            }
            self.assertEqual(len(ctrl.monitor_options(acct, session=sess_931)), 0)

            # 2. At 09:35:10 ET: $129.90 settles into cash (unsettled_funds = 0.0), OPRA tightens to $1.50 x $1.60 (-1.0% opening dip) -> holds!
            acct["unsettled_funds"] = 0.0
            acct["option_positions"][cid]["bid"] = 1.50
            acct["option_positions"][cid]["ask"] = 1.60
            acct["option_positions"][cid]["mark_price"] = 1.55
            ctrl.broker.call = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid, "bid_price": 1.50, "ask_price": 1.60, "delta": 0.56, "implied_volatility": 0.19, "updated_at": now_iso}}]}
                if tool == "get_option_quotes"
                else {}
            )
            sess_935 = {
                "open": True,
                "is_extended": False,
                "session": "2026-11-18",
                "open_time": (datetime.now(timezone.utc) - timedelta(seconds=310)).isoformat(),
                "mins_since_open": 5.17,
            }
            self.assertEqual(len(ctrl.monitor_options(acct, session=sess_935)), 0)

    def test_r2_held_option_forward_pathwise_ev_rebasing_svi_surface_and_pure_q_mc_price(self) -> None:
        """Verifies held-contract gpu_pathwise_ev is rebased to forward mid (zero sunk-cost inflation), SVI fits off-hours wide chains, and Q-measure mc_price uses market iv."""
        try:
            import torch  # noqa: F401
            if not isinstance(getattr(torch, "__version__", None), str):
                self.skipTest("PyTorch mocked in .venv-control; verified on real CUDA under .venv-ci")
            import gpu_options_pricer as _gop_mod
            if not isinstance(getattr(getattr(_gop_mod, "torch", None), "__version__", None), str):
                self.skipTest("gpu_options_pricer loaded with mocked torch in .venv-control; verified under .venv-ci")
            GPUOptionsPricer = _gop_mod.GPUOptionsPricer
        except ImportError:
            self.skipTest("PyTorch not installed in .venv-control; verified under .venv-ci")

        from trading_control.options_worker import OptionsWorker

        pricer = GPUOptionsPricer()
        # 1. Q-measure mc_price must depend on market iv (0.20), NOT physical iv_eff (0.14 vs 0.30)!
        spec_low_iveff = {
            "spot": 58.0, "strike": 57.5, "bid": 1.45, "ask": 1.85, "entry_price": 1.70,
            "dividend_yield": 0.0554, "iv": 0.20, "iv_eff": 0.14, "dte_years": 31.0 / 365.0,
            "option_type": "call", "mu_eff": 0.08, "lambda_eff": 1.5, "mu_j_eff": 0.0, "sigma_j": 0.03,
        }
        spec_hi_iveff = {**spec_low_iveff, "iv_eff": 0.30}
        r_lo, r_hi = pricer.price_contracts_batched([spec_low_iveff, spec_hi_iveff], paths=16_384, steps=32)
        self.assertAlmostEqual(float(r_lo["mc_price"]), float(r_hi["mc_price"]), delta=0.025)

        # 2. End-to-end OptionsWorker: held winner (fill_price=$1.70, rallied to $2.10 x $2.30, mid=$2.20) + wide sibling strikes
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            cfg = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
            cfg["force_sniper_in_tests"] = True
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            disc_cfg = json.loads((REPO_ROOT / "trading_control" / "discovery_config.json").read_text(encoding="utf-8-sig"))
            disc_cfg["option_batch_underlyings"] = 1
            (root / "trading_control" / "discovery_config.json").write_text(json.dumps(disc_cfg), encoding="utf-8")

            exp_d = (datetime.now(timezone.utc) + timedelta(days=28)).strftime("%Y-%m-%d")
            now_s = datetime.now(timezone.utc).isoformat()
            cid_held = "cid-o-held-winner"
            mem_db = root / "database" / "trading_memory.db"
            record_pretrade_option_anchor(
                mem_db_path=mem_db,
                contract_id=cid_held,
                symbol="O",
                option_type="call",
                strike=57.5,
                expiration_date=exp_d,
                quantity=1,
                limit_price=1.70,
                candidate={"spot": 57.50, "bid": 1.65, "ask": 1.75, "iv": 0.19, "greeks": {"iv": 0.19, "delta": 0.52}},
                nlp_score=1.05,
                entry_ts=(datetime.now(timezone.utc) - timedelta(hours=18)).isoformat(),
            )
            store = DiscoveryStore(root / "database" / "discovery.db")
            store.add_symbol("O", "fundamentals", name="REALTY INCOME CORP", payload={"fundamentals": {"dividend_yield": 5.5423, "ex_dividend_date": "2026-11-30"}})
            ledger = Ledger(root / "database" / "control.db")
            ledger.set(
                "account",
                {
                    "equity": 3405.56,
                    "cash": 3240.56,
                    "buying_power": 3240.56,
                    "positions": {},
                    "option_positions": {
                        cid_held: {
                            "symbol": "O",
                            "quantity": 1,
                            "average_premium": 1.70,
                            "mark_price": 2.20,
                            "bid": 2.10,
                            "ask": 2.30,
                            "strike_price": 57.5,
                            "expiration_date": exp_d,
                            "option_type": "call",
                            "iv": 0.19,
                            "delta": 0.68,
                        }
                    },
                    "quotes": {},
                },
            )
            insts = [
                {"id": cid_held, "chain_symbol": "O", "type": "call", "strike_price": "57.50", "expiration_date": exp_d, "trade_value_multiplier": "100", "state": "active", "tradability": "tradable"},
                {"id": "cid-o-60c", "chain_symbol": "O", "type": "call", "strike_price": "60.00", "expiration_date": exp_d, "trade_value_multiplier": "100", "state": "active", "tradability": "tradable"},
                {"id": "cid-o-55p", "chain_symbol": "O", "type": "put", "strike_price": "55.00", "expiration_date": exp_d, "trade_value_multiplier": "100", "state": "active", "tradability": "tradable"},
                {"id": "cid-o-575p", "chain_symbol": "O", "type": "put", "strike_price": "57.50", "expiration_date": exp_d, "trade_value_multiplier": "100", "state": "active", "tradability": "tradable"},
            ]
            q_by_id = {
                cid_held: {"instrument_id": cid_held, "bid_price": "2.10", "ask_price": "2.30", "delta": "0.68", "gamma": "0.11", "theta": "-0.02", "vega": "0.06", "implied_volatility": "0.19", "open_interest": 900, "volume": 50, "updated_at": now_s},
                "cid-o-60c": {"instrument_id": "cid-o-60c", "bid_price": "0.75", "ask_price": "0.95", "delta": "0.35", "gamma": "0.10", "theta": "-0.02", "vega": "0.06", "implied_volatility": "0.185", "open_interest": 700, "volume": 30, "updated_at": now_s},
                "cid-o-55p": {"instrument_id": "cid-o-55p", "bid_price": "0.45", "ask_price": "0.65", "delta": "-0.24", "gamma": "0.08", "theta": "-0.02", "vega": "0.05", "implied_volatility": "0.21", "open_interest": 600, "volume": 20, "updated_at": now_s},
                "cid-o-575p": {"instrument_id": "cid-o-575p", "bid_price": "1.05", "ask_price": "1.25", "delta": "-0.38", "gamma": "0.11", "theta": "-0.02", "vega": "0.06", "implied_volatility": "0.198", "open_interest": 800, "volume": 40, "updated_at": now_s},
            }

            class _StubBroker:
                schemas = {}

                def call(self, name, args):
                    if name == "get_equity_quotes":
                        return {"results": [{"quote": {"symbol": "O", "bid_price": "58.95", "ask_price": "59.05", "last_trade_price": "59.00", "previous_close": "58.10", "venue_bid_time": now_s, "venue_ask_time": now_s, "state": "active", "has_traded": True}}]}
                    if name == "get_option_chains":
                        return {"chains": [{"id": "ch-o", "can_open_position": True, "expiration_dates": [exp_d], "min_ticks": {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}}]}
                    if name == "get_option_quotes":
                        return {"results": [{"quote": q_by_id[i]} for i in args["instrument_ids"] if i in q_by_id]}
                    return {}

                def pages(self, name, args, field, max_pages=100):
                    return insts if name == "get_option_instruments" else []

            worker = OptionsWorker(root, broker=_StubBroker())
            with patch("trading_control.calendar.market_session", return_value={"open": False, "is_extended": True, "market_hours": "extended_hours"}):
                worker.cycle()

            with store.connect() as dconn:
                p_held = json.loads(dconn.execute("SELECT payload FROM option_research WHERE contract_id = ?", (cid_held,)).fetchone()[0])
            # SVI manifold fitted even off-hours when all sibling strikes had >6% wide spreads!
            self.assertGreater(float(p_held.get("fitted_iv") or 0.0), 0.10)
            # Rebased forward gpu_pathwise_ev is strictly lower than gpu_total_trade_ev by ~$50 ((2.20 - 1.70) * 100)!
            self.assertAlmostEqual(float(p_held["gpu_total_trade_ev"]) - float(p_held["gpu_pathwise_ev"]), 50.0, delta=0.05)
            self.assertEqual(p_held.get("theme"), "finance_reit")

    def test_r2_opportunity_cost_rotation_cluster_enrichment_and_unconstrained_shadow_guard(self) -> None:
        """Unconstrained candidates in another cluster must never shadow a constrained dominating replacement, and option_discovery enriches theme."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ctrl = _make_isolated_controller(Path(tmp))
            ctrl._is_live_runtime = lambda: True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            now_dt = datetime.now(timezone.utc)
            now_iso = now_dt.isoformat()
            entry_dt = now_dt - timedelta(days=1, hours=3)
            exp_d = (now_dt.date() + timedelta(days=20)).isoformat()
            cid_nvda = "cid-nvda-stagnant"
            mem_db = Path(tmp) / "database" / "trading_memory.db"
            record_pretrade_option_anchor(
                mem_db_path=mem_db,
                contract_id=cid_nvda,
                symbol="NVDA",
                option_type="call",
                strike=145.0,
                expiration_date=exp_d,
                quantity=2,
                limit_price=2.60,
                candidate={
                    "spot": 144.0,
                    "bid": 2.58,
                    "ask": 2.62,
                    "iv": 0.38,
                    "greeks": {"iv": 0.38, "delta": 0.52, "gamma": 0.04, "theta": -0.09, "vega": 0.14},
                    "gpu_mc_ev": 18.0,
                    "gpu_pathwise_ev": 18.0,
                    "gpu_mc_pop": 0.54,
                    "sim_mu_eff": 0.04,
                },
                nlp_score=0.25,
                entry_ts=entry_dt.isoformat(),
            )
            # Store option_discovery WITHOUT 'theme' (matching legacy/raw kv payloads):
            # SPY has HIGHER g_star (~0.060) in 'broad_index_etf' (unconstrained, pool has $1800 room!),
            # while AMD in 'ai_semiconductors' (cluster-capped by 2x NVDA = $520 + $240 > $667.49!) dominates held NVDA!
            ctrl.ledger.set(
                "option_discovery",
                {
                    "candidates": [
                        {
                            "contract_id": "cid-spy-unconstrained",
                            "symbol": "SPY",
                            "sniper_qualified": True,
                            "execution_eligible": True,
                            "bid": 2.00,
                            "ask": 2.02,
                            "maker_entry_price": 2.01,
                            "dte_days": 10.0,
                            "gpu_mc_pop": 0.65,
                            "calibrated_ev_usd": 42.0,
                        },
                        {
                            "contract_id": "cid-amd-constrained",
                            "symbol": "AMD",
                            "sniper_qualified": True,
                            "execution_eligible": True,
                            "bid": 2.38,
                            "ask": 2.42,
                            "maker_entry_price": 2.40,
                            "dte_days": 10.0,
                            "gpu_mc_pop": 0.62,
                            "calibrated_ev_usd": 38.0,
                        },
                    ]
                },
            )
            acct = {
                "equity": 3405.56,
                "cash": 2885.56,
                "buying_power": 2885.56,
                "options_centric_mode": True,
                "account_type": "limited_margin",
                "limited_margin": True,
                "option_level": "option_level_2",
                "positions": {},
                "orders": [],
                "quotes": {"NVDA": {"bid": 143.95, "ask": 144.05, "last_trade_price": 144.00, "observed_at": now_iso}},
                "option_positions": {
                    cid_nvda: {
                        "id": cid_nvda,
                        "symbol": "NVDA",
                        "side": "long",
                        "option_type": "call",
                        "strike_price": 145.0,
                        "expiration_date": exp_d,
                        "quantity": 2.0,
                        "multiplier": 100.0,
                        "average_premium": 2.60,
                        "cost_basis": 520.0,
                        "bid": 2.56,
                        "ask": 2.60,
                        "mark_price": 2.58,
                        "market_value": 516.0,
                        "theme": "ai_semiconductors",
                        "cluster": "ai_semiconductors",
                        "delta": 0.49,
                        "gamma": 0.04,
                        "theta": -0.09,
                        "vega": 0.14,
                        "iv": 0.38,
                        "created_at": entry_dt.isoformat(),
                        "quote_updated_at": now_iso,
                    }
                },
            }
            ctrl.broker.call = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid_nvda, "bid_price": 2.56, "ask_price": 2.60, "delta": 0.49, "gamma": 0.04, "theta": -0.09, "vega": 0.14, "implied_volatility": 0.38, "updated_at": now_iso}}]}
                if tool == "get_option_quotes"
                else {}
            )
            sess = {"open": True, "is_extended": False, "session": now_dt.date().isoformat(), "mins_since_open": 95.0}
            props = ctrl.monitor_options(acct, session=sess)
            self.assertEqual(len(props), 1)
            self.assertEqual(props[0]["reason"], "opportunity_cost_rotation")
            rot_meta = ctrl.ledger.get("held_option_sim_monitor")["contracts"][cid_nvda]["opportunity_cost"]
            self.assertEqual(rot_meta["best_candidate_symbol"], "AMD")
            self.assertEqual(rot_meta["binding_reason"], "cluster_cap:ai_semiconductors")
            self.assertTrue(rot_meta["dominates_held"])

    def test_r3_p01_regime_startswith_hedge_sign_flip_guard_and_telemetry_corridor(self) -> None:
        eng = PortfolioGreekEngine({"sniper_options_calibration": True})
        acct = {"equity": 3405.56, "cash": 3240.56, "buying_power": 3240.56, "positions": {}, "option_positions": {}}
        greeks_o_call = {"net_spy_beta_delta_usd": 410.0, "daily_theta_usd": -2.25, "cluster_allocations": {"finance_reit": 170.0}, "current_options_val": 170.0}

        # 1. Live BEAR_DEFENSIVE regime admits aligned -$2,700 net Put delta (|-2700| <= 1.35 * 3405.56 = $4,597.51)
        put_aligned = SimpleNamespace(
            symbol="SPY", side="buy", direction="debit", quantity=1, limit_price=2.50, planned_loss=250.0, theme="broad_index_etf",
            quote={"dte": 14, "theta": -0.05, "delta_usd": -3110.0},
        )
        ok_bear, reason_bear, _ = eng.evaluate_greek_admission(greeks_o_call, put_aligned, acct, regime="BEAR_DEFENSIVE")
        self.assertTrue(ok_bear, f"Aligned BEAR_DEFENSIVE Put delta should be admitted: {reason_bear}")

        # 2. BULL_EXPANSION regime admits aligned +$3,200 net Call delta
        call_aligned = SimpleNamespace(
            symbol="QQQ", side="buy", direction="debit", quantity=1, limit_price=2.50, planned_loss=250.0, theme="broad_index_etf",
            quote={"dte": 14, "theta": -0.05, "delta_usd": 2790.0},
        )
        ok_bull, reason_bull, _ = eng.evaluate_greek_admission(greeks_o_call, call_aligned, acct, regime="BULL_EXPANSION")
        self.assertTrue(ok_bull, f"Aligned BULL_EXPANSION Call delta should be admitted: {reason_bull}")

        # 3. Sign-flip hedge bypass blocked: flipping -$3,500 -> +$3,000 in BEAR_DEFENSIVE must be rejected (> 0.65 * NAV = $2,213.61)
        greeks_short_3500 = {"net_spy_beta_delta_usd": -3500.0, "daily_theta_usd": -4.0, "cluster_allocations": {}, "current_options_val": 300.0}
        flip_counter_call = SimpleNamespace(
            symbol="SPY", side="buy", direction="debit", quantity=1, limit_price=2.50, planned_loss=250.0, theme="broad_index_etf",
            quote={"dte": 14, "theta": -0.05, "delta_usd": 6500.0},
        )
        ok_flip, reason_flip, _ = eng.evaluate_greek_admission(greeks_short_3500, flip_counter_call, acct, regime="BEAR_DEFENSIVE")
        self.assertFalse(ok_flip, "Counter-trend sign-flip -$3,500 -> +$3,000 must be blocked in BEAR_DEFENSIVE")
        self.assertIn("corridor", reason_flip)

        # Same-sign hedge reduction (-$3,500 -> -$2,500) remains permitted
        same_sign_reduce = SimpleNamespace(
            symbol="SPY", side="buy", direction="debit", quantity=1, limit_price=2.00, planned_loss=200.0, theme="broad_index_etf",
            quote={"dte": 14, "theta": -0.04, "delta_usd": 1000.0},
        )
        ok_red, _, _ = eng.evaluate_greek_admission(greeks_short_3500, same_sign_reduce, acct, regime="BEAR_DEFENSIVE")
        self.assertTrue(ok_red)

        # 4. Telemetry corridor display honors sign-aware alignment on +delta Call in BEAR_DEFENSIVE
        import glance.campaign_telemetry_server as cts
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td_p = Path(td)
            logs_d, db_d = td_p / "logs", td_p / "database"
            logs_d.mkdir()
            db_d.mkdir()
            with closing(sqlite3.connect(db_d / "trading_memory.db")) as mconn, mconn:
                mconn.execute("CREATE TABLE options_positions (symbol TEXT, quantity REAL, current_mark REAL, strike REAL, delta REAL, gamma REAL, theta REAL, vega REAL)")
                mconn.execute("INSERT INTO options_positions VALUES ('O', 1, 1.70, 57.5, 0.62, 0.12, -0.02, 0.06)")
            (logs_d / "control_health.json").write_text(
                json.dumps({"equity": 3400.0, "market_regime": {"regime": "BEAR_DEFENSIVE"}}),
                encoding="utf-8",
            )
            orig_root, orig_db, orig_logs = cts.ROOT, cts.DB_DIR, cts.LOGS
            try:
                cts.DB_DIR, cts.LOGS = db_d, logs_d
                # Active configured policy (neutral=0.55 -> 0.55 * 3400 = $1,870)
                html_bear_call_active = cts.render_options_greeks_widget()

                # Pinned explicit 0.55 neutral / 1.18 aligned (with sniper sign-aware regime alignment enabled)
                cfg_d = td_p / "trading_control"
                cfg_d.mkdir(exist_ok=True)
                (cfg_d / "config.json").write_text(
                    json.dumps({
                        "delta_corridor_aligned_multiplier": 1.18,
                        "delta_corridor_neutral_multiplier": 0.55,
                        "sniper_options_calibration": True,
                    }),
                    encoding="utf-8",
                )
                cts.ROOT = td_p
                html_bear_call_pinned = cts.render_options_greeks_widget()

                # Documented fallback (missing multipliers -> 0.65 neutral -> 0.65 * 3400 = $2,210, not $4,590)
                (cfg_d / "config.json").write_text(
                    json.dumps({"sniper_options_calibration": True}),
                    encoding="utf-8",
                )
                html_bear_call_fallback = cts.render_options_greeks_widget()
            finally:
                cts.ROOT, cts.DB_DIR, cts.LOGS = orig_root, orig_db, orig_logs
            self.assertIn("-$1,870 .. +$1,870", html_bear_call_active)
            self.assertIn("-$1,870 .. +$1,870", html_bear_call_pinned)
            self.assertNotIn("-$4,012 .. +$4,012", html_bear_call_active)
            self.assertIn("-$2,210 .. +$2,210", html_bear_call_fallback)
            self.assertNotIn("-$4,590 .. +$4,590", html_bear_call_fallback)

    def test_r3_p02_two_stage_stoikov_exit_peg_on_harvest_scaleout_and_dte_shield(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            ctrl = _make_isolated_controller(root)
            ctrl._is_live_runtime = lambda: True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.85, "news")
            now_iso = datetime.now(timezone.utc).isoformat()
            cid = "cid-spy-peg-harvest"
            dstore = DiscoveryStore(root / "database" / "discovery.db")
            dstore.research(
                "option_research",
                cid,
                {
                    "contract_id": cid,
                    "symbol": "SPY",
                    "fitted_iv": 0.18,
                    "iv_surface_residual": 0.050,
                    "skew_slope": -0.10,
                    "min_ticks": {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00},
                },
                updated_at=now_iso,
            )
            ctrl.broker.schemas = {"cancel_option_order": True}
            canceled_ids = []

            def _broker_call(tool, args):
                if tool == "get_option_quotes":
                    return {"results": [{"quote": {"instrument_id": cid, "bid_price": 2.40, "ask_price": 2.50, "delta": 0.52, "implied_volatility": 0.23, "updated_at": now_iso}}]}
                if tool == "cancel_option_order":
                    canceled_ids.append(args["order_id"])
                    return {"status": "cancelled"}
                return {}

            ctrl.broker.call = _broker_call
            def _reserve_submit(intent, *_a, **_kw):
                ctrl.ledger.reserve(intent, SimpleNamespace(allowed=True, reason="ok", cash_reservation=0.0, risk_reservation=0.0))
                ctrl.ledger.update_intent(intent.ref_id, "queued", "ord-peg-s1")
                return {"state": "queued", "order_id": "ord-peg-s1"}

            ctrl.executor.submit = _reserve_submit
            acct = {
                "equity": 3405.56,
                "cash": 3240.56,
                "buying_power": 3240.56,
                "enable_smart_exit_peg": True,
                "positions": {},
                "orders": [],
                "quotes": {"SPY": {"bid": 604.95, "ask": 605.05, "last_trade_price": 605.00, "observed_at": now_iso}},
                "option_positions": {
                    cid: {
                        "id": cid,
                        "symbol": "SPY",
                        "side": "long",
                        "option_type": "call",
                        "strike_price": 605.0,
                        "expiration_date": (datetime.now(timezone.utc) + timedelta(days=14)).strftime("%Y-%m-%d"),
                        "quantity": 1.0,
                        "average_premium": 2.00,
                        "bid": 2.40,
                        "ask": 2.50,
                        "mark_price": 2.45,
                        "delta": 0.52,
                        "iv": 0.23,
                        "created_at": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
                        "quote_updated_at": now_iso,
                    }
                },
            }
            sess = {"open": True, "is_extended": False, "session": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "mins_since_open": 60.0}
            # Stage 1: iv_bid_spike_harvest submits maker_stage1 strictly > bid ($2.40) and < ask ($2.50)
            p_s1 = ctrl.monitor_options(acct, session=sess)
            self.assertEqual(len(p_s1), 1)
            self.assertEqual(p_s1[0]["reason"], "iv_bid_spike_harvest")
            self.assertEqual(p_s1[0]["peg_stage"], "maker_stage1")
            s1_px = float(p_s1[0]["limit_price"])
            self.assertGreater(s1_px, 2.40)
            self.assertLess(s1_px, 2.50)

            # Stage 2: after 35s (>= 32s), resting Stage-1 order cancels and steps down to bid_snapped ($2.40)!
            acct["orders"] = [
                {
                    "id": "ord-peg-s1",
                    "state": "queued",
                    "price": s1_px,
                    "created_at": (datetime.now(timezone.utc) - timedelta(seconds=35)).isoformat(),
                    "legs": [{"option_id": cid, "position_effect": "close"}],
                }
            ]
            p_s2 = ctrl.monitor_options(acct, session=sess)
            self.assertEqual(canceled_ids, ["ord-peg-s1"])
            self.assertEqual(len(p_s2), 1)
            self.assertEqual(p_s2[0]["peg_stage"], "taker_stage2")
            self.assertAlmostEqual(float(p_s2[0]["limit_price"]), 2.40, places=4)

    def test_r3_p03_overnight_catalyst_retention_allows_sim_divergence_stop_on_falsified_breakdown(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mem_db = Path(tmp) / "trading_memory.db"
            entry_dt = datetime(2026, 11, 17, 20, 47, 6, tzinfo=timezone.utc)
            eval_dt = datetime(2026, 11, 18, 14, 35, 10, tzinfo=timezone.utc)
            cid = "d6ba14b3-1913-4316-924a-c895ce54f323"
            record_pretrade_option_anchor(
                mem_db_path=mem_db,
                contract_id=cid,
                symbol="O",
                option_type="call",
                strike=57.5,
                expiration_date="2026-12-18",
                quantity=1,
                limit_price=1.70,
                candidate={"spot": 58.185, "bid": 1.65, "ask": 1.75, "iv": 0.1796, "sim_mu_eff": 0.1858, "gpu_mc_pop": 0.4821, "greeks": {"iv": 0.1796, "delta": 0.625}},
                nlp_score=1.0484,
                entry_ts=entry_dt.isoformat(),
            )
            anchor = get_open_anchor_for_contract(mem_db, cid)
            # 1. Mild opening dip (-0.5% spot = $57.90 on 17%-IV O, bid=$1.55, ask=$1.65) -> shielded by retained overnight catalyst
            ev_noise = evaluate_held_option_sim_vs_reality(
                contract_id=cid, symbol="O", option_type="call", strike=57.5, dte_days=30.0, entry_premium=1.70,
                quantity=1, bid=1.55, ask=1.65, spot=57.90, iv=0.19, delta=0.58, live_nlp_score=0.15,
                aligned_conviction=False, anchor=anchor, dividend_yield=0.0554, now_dt=eval_dt,
            )
            self.assertTrue(ev_noise["aligned_conviction_effective"])
            self.assertEqual(ev_noise["recommended_action"], "hold")

            # 2. Statistically falsified breakdown (spot=$57.10, bid=$1.35, ask=$1.40 -> -20.6% bid PnL, dir_z <= -2.0) -> triggers sim_divergence_stop!
            ev_break = evaluate_held_option_sim_vs_reality(
                contract_id=cid, symbol="O", option_type="call", strike=57.5, dte_days=30.0, entry_premium=1.70,
                quantity=1, bid=1.35, ask=1.40, spot=57.10, iv=0.19, delta=0.44, theta=-0.03, live_nlp_score=0.15,
                aligned_conviction=False, anchor=anchor, dividend_yield=0.0554, now_dt=eval_dt,
            )
            self.assertFalse(ev_break["aligned_conviction_effective"])
            self.assertLessEqual(ev_break["directional_z"], -1.65)
            self.assertEqual(ev_break["recommended_action"], "sim_divergence_stop")

    def test_r3_p04_gpu_ref_spot_taylor_adjustment_and_options_worker_rate(self) -> None:
        from trading_control.options_worker import OptionsWorker
        from trading_control.universe_worker import UniverseWorker

        # 1. Verify evaluate_held_option_sim_vs_reality uses gpu_ref_spot (not overwritten spot) for Taylor delta*ds
        now_dt = datetime(2026, 11, 18, 15, 0, 0, tzinfo=timezone.utc)
        gpu_row = {
            "spot": 59.00,          # Even if outer 'spot' matched current spot 59.00,
            "gpu_ref_spot": 58.00,  # gpu_ref_spot remembers GPU pricing happened at $58.00!
            "gpu_ref_bid": 1.65,
            "gpu_ref_ask": 1.75,
            "gpu_ref_iv": 0.20,
            "gpu_mc_price": 1.70,
            "gpu_mc_pop": 0.48,
            "sim_mu_eff": 0.10,
        }
        ev_r = evaluate_held_option_sim_vs_reality(
            contract_id="cid-ref", symbol="O", option_type="call", strike=57.5, dte_days=28.0, entry_premium=1.70,
            quantity=1, bid=2.25, ask=2.35, spot=59.00, iv=0.20, delta=0.60, gamma=0.10, vega=0.06,
            gpu_research=gpu_row, now_dt=now_dt,
        )
        # Expected Taylor: 1.70 + 0.60*(1.0) + 0.5*0.10*(1.0)^2 = 2.35 (strictly > 1.70 stale gpu_mc_price!)
        self.assertAlmostEqual(float(ev_r["live_sim_price"]), 2.35, places=3)

        # 2. Verify OptionsWorker local RPS is 1.8 while UniverseWorker remains 0.8
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control" / "config.json").write_text(
                (REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"), encoding="utf-8"
            )
            (root / "trading_control" / "discovery_config.json").write_text(
                (REPO_ROOT / "trading_control" / "discovery_config.json").read_text(encoding="utf-8-sig"), encoding="utf-8"
            )
            (root / "rh_credentials.json").write_text(
                json.dumps({"accessToken": "tok", "serverUrl": "https://agent.robinhood.com/mcp/trading"}), encoding="utf-8"
            )
            with patch("trading_control.broker.Broker.initialize", return_value={}):
                ow = OptionsWorker(root)
                uw = UniverseWorker(root)
                self.assertAlmostEqual(ow.broker.rate, 1.8, places=4)
                self.assertAlmostEqual(uw.broker.rate, 0.8, places=4)

    def test_r3_p11_stopped_cvar99_kelly_zero_over_12pct_nav_and_held_forward_pop(self) -> None:
        # 1. Single-contract premium > 12% NAV ($450 > $408.67 on $3,405.56 NAV) returns 0 contracts (never forced to 1)
        q_expensive = calculate_cvar_kelly_sizing(
            ev_net=55.0, max_loss=450.0, cvar_99=0.45, confidence=0.65, nav=3405.56, stop_loss_frac=0.30
        )
        self.assertEqual(q_expensive, 0)

        # Affordable high-edge contract with realistic stopped_cvar_99 = 0.42 scales cleanly to 2 contracts within 12% NAV
        q_affordable = calculate_cvar_kelly_sizing(
            ev_net=32.0, max_loss=170.0, cvar_99=0.42, confidence=0.62, nav=3405.56, stop_loss_frac=0.30
        )
        self.assertEqual(q_affordable, 2)

        try:
            import torch  # noqa: F401
            if not isinstance(getattr(torch, "__version__", None), str):
                return
            import gpu_options_pricer as _gop_mod
            if not isinstance(getattr(getattr(_gop_mod, "torch", None), "__version__", None), str):
                return
            GPUOptionsPricer = _gop_mod.GPUOptionsPricer
        except ImportError:
            return

        pricer = GPUOptionsPricer()
        held_winner_spec = {
            "spot": 59.0, "strike": 57.5, "bid": 2.15, "ask": 2.25,
            "entry_price": 1.70, "is_held": True, "mark_mid": 2.20,
            "dividend_yield": 0.0554, "iv": 0.20, "iv_eff": 0.20,
            "dte_years": 25.0 / 365.0, "option_type": "call", "mu_eff": 0.045,
        }
        fresh_spec = {**held_winner_spec, "entry_price": 2.20, "is_held": False}
        r_held, r_fresh = pricer.price_contracts_batched([held_winner_spec, fresh_spec], paths=16_384, steps=32, tp_pct=0.35, sl_pct=0.30)
        # Held winner optimal_tp_pct floored above (2.20 - 1.70)/1.70 + 0.05 = 34.4%
        self.assertGreaterEqual(float(r_held["optimal_tp_pct"]), 34.0)
        # Forward phys_pop evaluated vs mid_0=2.20 (not inflated >0.85 by sunk gain)
        self.assertLess(float(r_held["phys_pop"]), 0.70)
        self.assertLessEqual(float(r_fresh["stopped_cvar_99"]), float(r_fresh["cvar_99"]) + 1e-3)

    def test_r3_p12_p13_p14_tick_snap_pdt_merge_ex_div_black_friday_trigger_and_handoff(self) -> None:
        from trading_control.execution import ExecutionService
        from trading_control.pdt_and_settlement import PDTGovernor
        from trading_control.types import OrderIntent
        import trading_control.discovery_cli as d_cli

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            # 1. ExecutionService.submit overrides inferred $0.01 min_ticks when order_checks specifies 0.05 and floors protective close
            ledger = Ledger(root / "database" / "control.db")
            cfg = {"account_number": "YOUR_RH_ACCOUNT_ID", "mode": "live", "options_trading_enabled": True, "max_positions": 35,
                   "quote_max_age_seconds": 60, "option_quote_max_age_seconds": 300, "account_max_age_seconds": 60,
                   "pilot_risk_fraction": 0.05, "production_risk_fraction": 0.05, "absolute_risk_fraction": 0.08,
                   "option_risk_fraction": 0.10, "aggregate_risk_fraction": 0.25, "issuer_fraction": 0.25,
                   "theme_fraction": 0.40, "options_loss_fraction": 0.30, "cash_reserve_fraction": 0.05,
                   "daily_loss_fraction": 0.05, "weekly_loss_fraction": 0.10, "drawdown_fraction": 0.20}
            broker_mock = MagicMock()
            broker_mock.schemas = {}
            broker_mock.call.side_effect = [
                {"order_checks": {"tick_warning": "Order price must be in increments of $0.05"}},
                {"order_checks": {}},
                {"order": {"id": "ord-close-snap", "state": "queued"}},
            ]
            exec_svc = ExecutionService(cfg, ledger, broker_mock)
            now_iso = datetime.now(timezone.utc).isoformat()
            close_intent = OrderIntent(
                ref_id="prot-close-1", account_number="YOUR_RH_ACCOUNT_ID", asset="option", symbol="O", side="sell", quantity=1,
                limit_price=1.17, effect="close", strategy_id="protection", direction="credit",
                quote={"symbol": "O", "instrument_id": "cid-o-1", "bid": 1.17, "ask": 1.23, "source": "robinhood", "synthetic": False,
                       "observed_at": now_iso, "received_at": now_iso,
                       "min_ticks": {"below_tick": 0.01, "above_tick": 0.05, "cutoff_price": 3.00}},
                legs=({"option_id": "cid-o-1", "side": "sell", "position_effect": "close", "ratio_quantity": 1},),
            )
            acct_exec = {"complete": True, "observed_at": now_iso, "equity": 3405.56, "cash": 3240.56, "buying_power": 3240.56,
                         "planned_risk": 0.0, "options_maximum_loss": 170.0, "positions": {},
                         "option_positions": {"cid-o-1": {"quantity": 1, "side": "long", "market_value": 120.0}}, "orders": []}
            sub_out = exec_svc.submit(close_intent, acct_exec)
            self.assertEqual(sub_out["state"], "queued")
            placed_args = broker_mock.call.call_args_list[-1][0][1]
            self.assertEqual(placed_args["price"], "1.15")

            # 2. PDTGovernor merges historical DB broker_orders with 1-page fast-tier orders
            ledger.broker_order("option", {"id": "db-b1", "account_number": "YOUR_RH_ACCOUNT_ID", "asset": "option", "symbol": "SPY",
                                           "state": "filled", "created_at": "2026-11-16T15:00:00Z",
                                           "legs": [{"option_id": "spy-1", "side": "buy", "position_effect": "open", "executions": [{"quantity": "1", "timestamp": "2026-11-16T15:00:00Z"}]}]})
            ledger.broker_order("option", {"id": "db-s1", "account_number": "YOUR_RH_ACCOUNT_ID", "asset": "option", "symbol": "SPY",
                                           "state": "filled", "created_at": "2026-11-16T16:00:00Z",
                                           "legs": [{"option_id": "spy-1", "side": "sell", "position_effect": "close", "executions": [{"quantity": "1", "timestamp": "2026-11-16T16:00:00Z"}]}]})
            fast_page = [
                {"id": "mem-b2", "account_number": "YOUR_RH_ACCOUNT_ID", "asset": "option", "symbol": "QQQ", "state": "filled",
                 "created_at": "2026-11-17T15:00:00Z", "legs": [{"option_id": "qqq-1", "side": "buy", "position_effect": "open", "executions": [{"quantity": "1", "timestamp": "2026-11-17T15:00:00Z"}]}]},
                {"id": "mem-s2", "account_number": "YOUR_RH_ACCOUNT_ID", "asset": "option", "symbol": "QQQ", "state": "filled",
                 "created_at": "2026-11-17T16:00:00Z", "legs": [{"option_id": "qqq-1", "side": "sell", "position_effect": "close", "executions": [{"quantity": "1", "timestamp": "2026-11-17T16:00:00Z"}]}]},
            ]
            gov = PDTGovernor(db_path=root / "database" / "control.db", account_number="YOUR_RH_ACCOUNT_ID")
            recon = gov.reconstruct_day_trades(orders=fast_page, as_of=datetime(2026, 11, 18, 15, 0, 0, tzinfo=timezone.utc))
            self.assertEqual(recon["total_day_trades"], 2)

            # 3. Black Friday 2026-11-27 (13:00 ET early close before O 2026-11-30 ex-dividend date) ITM Call extrinsic harvest
            ctrl = _make_isolated_controller(root / "ctrl_bf")
            ctrl._is_live_runtime = lambda: True
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            dstore_bf = DiscoveryStore(root / "ctrl_bf" / "database" / "discovery.db")
            dstore_bf.add_symbol(
                "O", "fundamentals", name="REALTY INCOME CORP",
                payload={"fundamentals": {"dividend_yield": "5.542272", "dividend_per_share": "0.274000", "ex_dividend_date": "2026-11-30"}},
            )
            # Verify second DiscoveryStore open executes 0 DROP TRIGGER statements
            from trading_control.discovery_store import DiscoveryConnection
            sql_seen = []
            orig_exec = DiscoveryConnection.execute

            def _spy_exec(conn_self, sql, parameters=()):
                sql_seen.append(str(sql))
                return orig_exec(conn_self, sql, parameters)

            with patch.object(DiscoveryConnection, "execute", _spy_exec):
                dstore_bf2 = DiscoveryStore(root / "ctrl_bf" / "database" / "discovery.db")
                with dstore_bf2.connect() as chk_c:
                    trig_s = chk_c.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name='universe_reject_polluted'").fetchone()[0]
                self.assertIn("'ARKK','GOOGL','GOOG')", trig_s)
            self.assertFalse(any("DROP TRIGGER" in s.upper() for s in sql_seen), f"Unexpected DROP TRIGGER churn: {sql_seen}")

            cid_o = "cid-o-bf"
            dstore_bf.research(
                "option_research", cid_o,
                {"contract_id": cid_o, "symbol": "O", "min_ticks": {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}},
                updated_at="2026-11-27T16:00:00+00:00",
            )
            # Spot = $59.00, Strike = $57.50 -> Intrinsic = $1.50; Bid = $1.60, Ask = $1.70 -> Mid = $1.65, Extrinsic = $0.15 < 0.85 * $0.274 ($0.2329)
            bf_quote_ts = datetime.now(timezone.utc).isoformat()
            ctrl.broker.call = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid_o, "bid_price": 1.60, "ask_price": 1.70, "delta": 0.86, "implied_volatility": 0.18, "updated_at": bf_quote_ts}}]}
                if tool == "get_option_quotes"
                else {}
            )
            acct_bf = {
                "equity": 3405.56, "cash": 3240.56, "buying_power": 3240.56, "positions": {}, "orders": [],
                "quotes": {"O": {"bid": 58.98, "ask": 59.02, "last_trade_price": 59.00, "observed_at": bf_quote_ts}},
                "option_positions": {
                    cid_o: {
                        "id": cid_o, "symbol": "O", "side": "long", "option_type": "call", "strike_price": 57.5,
                        "expiration_date": "2026-12-18", "quantity": 1.0, "average_premium": 1.70,
                        "bid": 1.60, "ask": 1.70, "mark_price": 1.65, "delta": 0.86, "iv": 0.18,
                        "created_at": "2026-11-17T20:47:06+00:00", "quote_updated_at": bf_quote_ts,
                    }
                },
            }
            # 10:30 ET (15:30 UTC -> 150m before 13:00 ET Black Friday early close) -> holds
            sess_1030 = {"open": True, "is_extended": False, "session": "2026-11-27", "now": "2026-11-27T15:30:00+00:00", "close": "2026-11-27T18:00:00+00:00", "mins_since_open": 60.0}
            self.assertEqual(len(ctrl.monitor_options(acct_bf, session=sess_1030)), 0)

            # 12:00 ET (17:00 UTC -> 60m <= 90m before 13:00 ET Black Friday early close) -> harvests ITM call before ex-div drop!
            sess_1200 = {"open": True, "is_extended": False, "session": "2026-11-27", "now": "2026-11-27T17:00:00+00:00", "close": "2026-11-27T18:00:00+00:00", "mins_since_open": 150.0}
            props_bf = ctrl.monitor_options(acct_bf, session=sess_1200)
            self.assertEqual(len(props_bf), 1)
            self.assertEqual(props_bf[0]["reason"], "pre_ex_div_extrinsic_harvest")

            # 4. Post-ex-div drift omits double-crediting q_eff when +div_ps already credited in s_t_adj
            d_ex = compute_posterior_option_drift(
                anchor={"entry_spot": 57.50, "entry_iv": 0.20, "entry_mu_eff": 0.0, "entry_ts": "2026-11-27T17:00:00+00:00"},
                current_spot=57.226, current_iv=0.20, live_prior_mu=0.0, option_type="call",
                dividend_yield=0.0554, ex_dividend_date="2026-11-30", dividend_per_share=0.274,
                now_dt=datetime(2026, 11, 30, 15, 30, 0, tzinfo=timezone.utc),
            )
            self.assertAlmostEqual(float(d_ex["path_z_score"]), 0.0, delta=0.05)
            self.assertLess(float(d_ex["realized_annual_drift"]), 0.03)

            # 5. discovery_cli safe synchronous -m handoff to .venv-ci
            fake_ci = root / ".venv-ci" / "Scripts"
            fake_ci.mkdir(parents=True, exist_ok=True)
            fake_py = fake_ci / "python.exe"
            fake_py.write_bytes(b"stub")
            env_clean = {k: v for k, v in __import__("os").environ.items() if k not in ("PYTEST_CURRENT_TEST", "TRADING_VENV_HANDOFF")}
            with patch.dict("os.environ", env_clean, clear=True), patch(
                "sys.argv", ["discovery_cli.py", "options", "--once", "--root", str(root)]
            ), patch("subprocess.call", return_value=0) as mock_sub:
                with self.assertRaises(SystemExit) as cm:
                    d_cli.main()
                self.assertEqual(cm.exception.code, 0)
                called_cmd = mock_sub.call_args[0][0]
                self.assertEqual(called_cmd[:4], [str(fake_py), "-u", "-m", "trading_control.discovery_cli"])
                self.assertEqual(mock_sub.call_args.kwargs["env"]["TRADING_VENV_HANDOFF"], "1")

    def test_r4_live_greeks_widget_delta_usd_harvester_badge_and_min_tick_snapper(self) -> None:
        import glance.campaign_telemetry_server as cts
        from trading_control.broker import BrokerError
        from trading_control.execution import ExecutionService
        from trading_control.option_strategies import snap_option_price
        from trading_control.options_worker import compute_stage1_maker_price
        from trading_control.types import OrderIntent

        # 1. snap_option_price honors {"min_tick": ...} and locked nickel quotes snap cleanly
        self.assertEqual(snap_option_price(2.47, {"min_tick": 0.05}), 2.45)
        self.assertEqual(snap_option_price(4.23, {"min_tick": 0.10}), 4.20)
        self.assertEqual(
            compute_stage1_maker_price(1.87, 1.87, {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}),
            1.85,
        )

        # 2. Live telemetry options-greeks & options-harvester widgets use control.db loss-bounded delta_usd/Greeks & stop>=entry check
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td_p = Path(td)
            logs_d, db_d = td_p / "logs", td_p / "database"
            logs_d.mkdir()
            db_d.mkdir()
            cid_o = "d6ba14b3-1913-4316-924a-c895ce54f323"
            with closing(sqlite3.connect(db_d / "control.db")) as cconn, cconn:
                cconn.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT)")
                cconn.execute(
                    "INSERT INTO state VALUES ('account', ?)",
                    (
                        json.dumps({
                            "equity": 3405.56,
                            "option_positions": {
                                cid_o: {
                                    "symbol": "O", "quantity": 1.0, "strike_price": 57.5, "spot": 57.87,
                                    "mark_price": 1.65, "delta": 0.603075, "gamma": 0.122335,
                                    "theta": -0.023614, "vega": 0.064796, "delta_usd": 410.09,
                                }
                            },
                        }),
                    ),
                )
            with closing(sqlite3.connect(db_d / "trading_memory.db")) as mconn, mconn:
                mconn.execute(
                    "CREATE TABLE options_positions (instrument_id TEXT, symbol TEXT, strategy TEXT, option_type TEXT, "
                    "strike REAL, expiration_date TEXT, side TEXT, quantity REAL, average_open_price REAL, current_mark REAL, "
                    "unrealized_pnl REAL, unrealized_pnl_pct REAL, high_watermark REAL, stop_loss REAL, take_profit REAL, delta REAL)"
                )
                mconn.execute(
                    "INSERT INTO options_positions VALUES (?, 'O', 'level2_option', 'call', 57.5, '2026-12-18', 'buy', "
                    "1.0, 1.70, 1.65, -5.0, -2.94, 1.70, 1.19, 2.44, 0.603075)",
                    (cid_o,),
                )
            (logs_d / "control_health.json").write_text(
                json.dumps({"equity": 3405.56, "market_regime": {"regime": "BEAR_DEFENSIVE"}}),
                encoding="utf-8",
            )
            orig_root, orig_db, orig_logs = cts.ROOT, cts.DB_DIR, cts.LOGS
            try:
                cts.DB_DIR, cts.LOGS = db_d, logs_d
                # Active configured policy (0.55 * 3405.56 = $1,873)
                greeks_html_active = cts.render_options_greeks_widget()

                # Documented fallback policy (0.65 * 3405.56 = $2,214 with sniper sign-aware regime alignment enabled)
                cfg_d = td_p / "trading_control"
                cfg_d.mkdir(exist_ok=True)
                (cfg_d / "config.json").write_text(
                    json.dumps({"sniper_options_calibration": True}),
                    encoding="utf-8",
                )
                cts.ROOT = td_p
                greeks_html_fallback = cts.render_options_greeks_widget()
                cts.ROOT = orig_root

                harv_uw_html = cts.render_options_harvester_widget()
                with closing(sqlite3.connect(db_d / "trading_memory.db")) as mconn, mconn:
                    mconn.execute("UPDATE options_positions SET stop_loss = 1.77, current_mark = 2.10, unrealized_pnl = 40.0")
                harv_ratchet_html = cts.render_options_harvester_widget()
            finally:
                cts.ROOT, cts.DB_DIR, cts.LOGS = orig_root, orig_db, orig_logs

            # Independent renderer arithmetic checks (loss-bounded delta_usd, theta, harvester badges)
            self.assertIn("$+410.09", greeks_html_active)
            self.assertNotIn("$+3,467", greeks_html_active)
            self.assertIn("$-2.36/day", greeks_html_active)
            self.assertIn("$+410.09", greeks_html_fallback)
            self.assertIn("$-2.36/day", greeks_html_fallback)
            # Policy-specific corridor assertions: active (0.55 -> ±$1,873) and documented fallback (0.65 -> ±$2,214)
            self.assertIn("-$1,873 .. +$1,873", greeks_html_active)
            self.assertIn("-$2,214 .. +$2,214", greeks_html_fallback)
            self.assertIn("SINGLE LOT (ACTIVE HARVESTER)", harv_uw_html)
            self.assertNotIn("RUNNER (STOP RATCHETED)", harv_uw_html)
            self.assertIn("RUNNER (STOP RATCHETED)", harv_ratchet_html)

        # 3. ExecutionService upgrades above_tick to 0.05 when orig_px >= cutoff and order_checks warns 0.05
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_e:
            led = Ledger(Path(tmp_e) / "control.db")
            cfg_e = {
                "account_number": "YOUR_RH_ACCOUNT_ID", "mode": "live", "options_trading_enabled": True, "max_positions": 35,
                "quote_max_age_seconds": 60, "option_quote_max_age_seconds": 300, "account_max_age_seconds": 60,
                "pilot_risk_fraction": 0.05, "production_risk_fraction": 0.05, "absolute_risk_fraction": 0.08,
                "option_risk_fraction": 0.15, "aggregate_risk_fraction": 0.25, "issuer_fraction": 0.25,
                "theme_fraction": 0.40, "options_loss_fraction": 0.30, "cash_reserve_fraction": 0.05,
                "daily_loss_fraction": 0.05, "weekly_loss_fraction": 0.10, "drawdown_fraction": 0.20,
            }
            bm = MagicMock()
            bm.schemas = {}
            bm.call.side_effect = [
                {"order_checks": {"tick": "Orders >= $3.00 must be in increments of $0.05"}},
                {"order_checks": {}},
                {"order": {"id": "ord-above-05", "state": "queued"}},
            ]
            svc_e = ExecutionService(cfg_e, led, bm)
            now_s = datetime.now(timezone.utc).isoformat()
            it_above = OrderIntent(
                ref_id="close-above-05", account_number="YOUR_RH_ACCOUNT_ID", asset="option", symbol="SPY", side="sell",
                quantity=1, limit_price=3.42, effect="close", strategy_id="protection", direction="credit",
                quote={
                    "symbol": "SPY", "instrument_id": "cid-spy-3", "bid": 3.42, "ask": 3.50,
                    "source": "robinhood", "synthetic": False, "observed_at": now_s, "received_at": now_s,
                    "min_ticks": {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00},
                },
                legs=({"option_id": "cid-spy-3", "side": "sell", "position_effect": "close", "ratio_quantity": 1},),
            )
            ac_e = {
                "complete": True, "observed_at": now_s, "equity": 3405.56, "cash": 3240.56, "buying_power": 3240.56,
                "planned_risk": 0.0, "options_maximum_loss": 340.0, "positions": {},
                "option_positions": {"cid-spy-3": {"quantity": 1, "side": "long", "market_value": 342.0}}, "orders": [],
            }
            res_e = svc_e.submit(it_above, ac_e)
            self.assertEqual(res_e["state"], "queued")
            self.assertEqual(bm.call.call_args_list[-1][0][1]["price"], "3.40")

        # 4. Stage-1 -> Stage-2 smart exit step-down under narrowed spread + transient cancel BrokerError resilience + Black Friday PDT check
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_s:
            root_s = Path(tmp_s)
            ctrl_s = _make_isolated_controller(root_s)
            ctrl_s._is_live_runtime = lambda: True
            ctrl_s.catalyst_score = lambda _s, *a, **kw: (0.85, "news")
            now_iso = datetime.now(timezone.utc).isoformat()
            cid_s = "cid-spy-narrow-peg"
            dstore_s = DiscoveryStore(root_s / "database" / "discovery.db")
            dstore_s.research(
                "option_research", cid_s,
                {
                    "contract_id": cid_s, "symbol": "SPY", "fitted_iv": 0.18, "iv_surface_residual": 0.050,
                    "skew_slope": -0.10, "min_ticks": {"below_tick": 0.01, "above_tick": 0.01, "cutoff_price": 3.00},
                },
                updated_at=now_iso,
            )
            ctrl_s.broker.schemas = {"cancel_option_order": True}
            q_state = {"bid": 2.40, "ask": 2.50, "fail_cancel": False}
            cancel_attempts = []

            def _b_call(tool, args):
                if tool == "get_option_quotes":
                    return {"results": [{"quote": {"instrument_id": cid_s, "bid_price": q_state["bid"], "ask_price": q_state["ask"], "delta": 0.52, "implied_volatility": 0.23, "updated_at": now_iso}}]}
                if tool == "cancel_option_order":
                    cancel_attempts.append(args["order_id"])
                    if q_state["fail_cancel"]:
                        raise BrokerError("Order cannot be cancelled right now")
                    return {"status": "cancelled"}
                return {}

            ctrl_s.broker.call = _b_call
            def _sub_s(intent, *_a, **_kw):
                ctrl_s.ledger.reserve(intent, SimpleNamespace(allowed=True, reason="ok", cash_reservation=0.0, risk_reservation=0.0))
                ctrl_s.ledger.update_intent(intent.ref_id, "queued", f"ord-{len(cancel_attempts)}")
                return {"state": "queued", "order_id": f"ord-{len(cancel_attempts)}"}

            ctrl_s.executor.submit = _sub_s
            acct_s = {
                "equity": 3405.56, "cash": 3240.56, "buying_power": 3240.56, "enable_smart_exit_peg": True,
                "positions": {}, "orders": [],
                "quotes": {"SPY": {"bid": 604.95, "ask": 605.05, "last_trade_price": 605.00, "observed_at": now_iso}},
                "option_positions": {
                    cid_s: {
                        "id": cid_s, "symbol": "SPY", "side": "long", "option_type": "call", "strike_price": 605.0,
                        "expiration_date": (datetime.now(timezone.utc) + timedelta(days=14)).strftime("%Y-%m-%d"),
                        "quantity": 1.0, "average_premium": 2.00, "bid": 2.40, "ask": 2.50, "mark_price": 2.45,
                        "delta": 0.52, "iv": 0.23, "created_at": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
                        "quote_updated_at": now_iso,
                    }
                },
            }
            sess_s = {"open": True, "is_extended": False, "session": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "mins_since_open": 60.0}
            p1 = ctrl_s.monitor_options(acct_s, session=sess_s)
            self.assertEqual(len(p1), 1)
            self.assertEqual(p1[0]["peg_stage"], "maker_stage1")
            s1_px = float(p1[0]["limit_price"])

            # Spread narrows to $2.40 x $2.42 (< $0.04) after 35s AND first cancel raises BrokerError -> withholds duplicate order!
            q_state.update({"bid": 2.40, "ask": 2.42, "fail_cancel": True})
            acct_s["orders"] = [{
                "id": "ord-0", "state": "queued", "price": s1_px,
                "created_at": (datetime.now(timezone.utc) - timedelta(seconds=35)).isoformat(),
                "legs": [{"option_id": cid_s, "position_effect": "close"}],
            }]
            p_err = ctrl_s.monitor_options(acct_s, session=sess_s)
            self.assertEqual(len(p_err), 0, "Must withhold Stage-2 submission when cancel_option_order raises BrokerError")

            # Next poll: cancel succeeds despite narrowed $0.02 spread -> steps down cleanly to $2.40!
            q_state["fail_cancel"] = False
            p2 = ctrl_s.monitor_options(acct_s, session=sess_s)
            self.assertEqual(len(p2), 1)
            self.assertEqual(p2[0]["peg_stage"], "taker_stage2")
            self.assertAlmostEqual(float(p2[0]["limit_price"]), 2.40, places=4)

        # 5. Post-opening-window (mins_since_open = 60 > 20) overnight catalyst requires dir_z > -0.75 so stagnant/adverse trade can rotate
        entry_dt = datetime(2026, 11, 17, 20, 0, 0, tzinfo=timezone.utc)
        eval_midday = datetime(2026, 11, 18, 15, 45, 0, tzinfo=timezone.utc)
        ev_midday = evaluate_held_option_sim_vs_reality(
            contract_id="cid-o-midday", symbol="O", option_type="call", strike=57.5, dte_days=28.0, entry_premium=1.70,
            quantity=1, bid=1.52, ask=1.56, spot=57.05, iv=0.20, delta=0.48, live_nlp_score=0.0,
            aligned_conviction=False,
            anchor={"anchor_id": "a1", "entry_spot": 57.60, "entry_iv": 0.20, "entry_mu_eff": 0.18, "entry_nlp_score": 1.10, "entry_ts": entry_dt.isoformat(), "pre_pop": 0.52},
            gpu_research={"spot": 57.05, "bid": 1.52, "ask": 1.56, "iv": 0.20, "gpu_mc_price": 1.50, "gpu_mc_pop": 0.38, "gpu_pathwise_ev": -4.0},
            mins_since_open=75.0,
            replacement_candidates=[{
                "contract_id": "cid-nvda-r4", "symbol": "NVDA", "type": "call", "strike": 145.0, "expiration": "2026-12-18",
                "bid": 2.40, "ask": 2.46, "maker_entry_price": 2.42, "dte_days": 14.0, "execution_eligible": True,
                "sniper_qualified": True, "calibrated_ev_usd": 48.0, "gpu_mc_ev": 48.0, "gpu_mc_pop": 0.60,
            }],
            pool_headroom_usd=60.0,
            now_dt=eval_midday,
        )
        self.assertLessEqual(float(ev_midday["directional_z"]), -0.75)
        self.assertFalse(bool(ev_midday["aligned_conviction_effective"]))
        self.assertEqual(ev_midday["recommended_action"], "opportunity_cost_rotation")

        # 6. GPUOptionsPricer preserves cost-basis -30% SL barrier on underwater held option (mark_mid=$1.40 on $1.70 entry)
        try:
            import torch  # noqa: F401
            if isinstance(getattr(torch, "__version__", None), str):
                import gpu_options_pricer as _gop_r4
                if isinstance(getattr(getattr(_gop_r4, "torch", None), "__version__", None), str):
                    pricer_r4 = _gop_r4.GPUOptionsPricer()
                    uw_held = {
                        "spot": 57.15, "strike": 57.5, "bid": 1.35, "ask": 1.45,
                        "entry_price": 1.70, "is_held": True, "mark_mid": 1.40,
                        "dividend_yield": 0.0554, "iv": 0.22, "iv_eff": 0.22,
                        "dte_years": 25.0 / 365.0, "option_type": "call", "mu_eff": -0.05,
                    }
                    uw_cost_ref = {**uw_held, "is_held": False}
                    r_uw_held, r_uw_ref = pricer_r4.price_contracts_batched([uw_held, uw_cost_ref], paths=16_384, steps=32, tp_pct=0.35, sl_pct=0.30)
                    self.assertAlmostEqual(float(r_uw_held["stop_out_prob"]), float(r_uw_ref["stop_out_prob"]), delta=0.05)
        except ImportError:
            pass

        # 7. Black Friday 13:00 ET early close overrides stale 16:00 ET session['close'] + PDT 0-discretionary-token check on same-day vs overnight ITM call
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_bf:
            root_bf = Path(tmp_bf)
            ctrl_bf = _make_isolated_controller(root_bf)
            ctrl_bf._is_live_runtime = lambda: True
            ctrl_bf.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl_bf.config["finra_4210_mode"] = "legacy_pdt"
            ctrl_bf.config["pdt_discretionary_tokens"] = 2
            ctrl_bf.config["pdt_hard_limit_tokens"] = 3
            dstore_bf = DiscoveryStore(root_bf / "database" / "discovery.db")
            dstore_bf.add_symbol(
                "O", "fundamentals", name="REALTY INCOME CORP",
                payload={"fundamentals": {"dividend_yield": "5.542272", "dividend_per_share": "0.274000", "ex_dividend_date": "2026-11-30"}},
            )
            cid_bf = "cid-o-bf-pdt"
            dstore_bf.research(
                "option_research", cid_bf,
                {"contract_id": cid_bf, "symbol": "O", "min_ticks": {"below_tick": 0.05, "above_tick": 0.10, "cutoff_price": 3.00}},
                updated_at="2026-11-27T17:00:00+00:00",
            )
            q_ts = datetime.now(timezone.utc).isoformat()
            ctrl_bf.broker.call = lambda tool, args: (
                {"results": [{"quote": {"instrument_id": cid_bf, "bid_price": 1.60, "ask_price": 1.70, "delta": 0.86, "implied_volatility": 0.18, "updated_at": q_ts}}]}
                if tool == "get_option_quotes"
                else {}
            )
            two_dts = [
                {"id": "dt-b1", "account_number": "YOUR_RH_ACCOUNT_ID", "asset": "option", "symbol": "SPY", "state": "filled",
                 "created_at": "2026-11-24T15:00:00Z", "legs": [{"option_id": "s1", "side": "buy", "position_effect": "open", "executions": [{"quantity": "1", "timestamp": "2026-11-24T15:00:00Z"}]}]},
                {"id": "dt-s1", "account_number": "YOUR_RH_ACCOUNT_ID", "asset": "option", "symbol": "SPY", "state": "filled",
                 "created_at": "2026-11-24T16:00:00Z", "legs": [{"option_id": "s1", "side": "sell", "position_effect": "close", "executions": [{"quantity": "1", "timestamp": "2026-11-24T16:00:00Z"}]}]},
                {"id": "dt-b2", "account_number": "YOUR_RH_ACCOUNT_ID", "asset": "option", "symbol": "QQQ", "state": "filled",
                 "created_at": "2026-11-25T15:00:00Z", "legs": [{"option_id": "q1", "side": "buy", "position_effect": "open", "executions": [{"quantity": "1", "timestamp": "2026-11-25T15:00:00Z"}]}]},
                {"id": "dt-s2", "account_number": "YOUR_RH_ACCOUNT_ID", "asset": "option", "symbol": "QQQ", "state": "filled",
                 "created_at": "2026-11-25T16:00:00Z", "legs": [{"option_id": "q1", "side": "sell", "position_effect": "close", "executions": [{"quantity": "1", "timestamp": "2026-11-25T16:00:00Z"}]}]},
            ]
            # Even if session['close'] erroneously says 21:00 UTC (16:00 ET), Black Friday 13:00 ET (18:00 UTC) triggers at 17:00 UTC (12:00 ET) for overnight position!
            sess_bf_err_cls = {"open": True, "is_extended": False, "session": "2026-11-27", "now": "2026-11-27T17:00:00+00:00", "close": "2026-11-27T21:00:00+00:00", "mins_since_open": 150.0}
            acct_bf_ov = {
                "equity": 3405.56, "cash": 3240.56, "buying_power": 3240.56, "account_type": "limited_margin", "limited_margin": True,
                "positions": {}, "orders": two_dts,
                "quotes": {"O": {"bid": 58.98, "ask": 59.02, "last_trade_price": 59.00, "observed_at": q_ts}},
                "option_positions": {
                    cid_bf: {
                        "id": cid_bf, "symbol": "O", "side": "long", "option_type": "call", "strike_price": 57.5,
                        "expiration_date": "2026-12-18", "quantity": 1.0, "average_premium": 1.70,
                        "bid": 1.60, "ask": 1.70, "mark_price": 1.65, "delta": 0.86, "iv": 0.18,
                        "created_at": "2026-11-17T20:47:06+00:00", "quote_updated_at": q_ts,
                    }
                },
            }
            p_ov_bf = ctrl_bf.monitor_options(acct_bf_ov, session=sess_bf_err_cls)
            self.assertEqual(len(p_ov_bf), 1)
            self.assertEqual(p_ov_bf[0]["reason"], "pre_ex_div_extrinsic_harvest")

            # Same-day open with 2 rolling day trades (0 discretionary tokens left) -> preserves emergency Token #3!
            from trading_control.pdt_and_settlement import PDTGovernor as _PDTGovBf
            _t5_bf = _PDTGovBf(config={}).get_trailing_sessions(count=5)
            now_d_iso = _t5_bf[0].isoformat()
            _d_prev1 = _t5_bf[1].isoformat()
            _d_prev2 = _t5_bf[2].isoformat()
            two_dts_recent = [
                {**two_dts[0], "created_at": f"{_d_prev2}T15:00:00Z",
                 "legs": [{**two_dts[0]["legs"][0], "executions": [{"quantity": "1", "timestamp": f"{_d_prev2}T15:00:00Z"}]}]},
                {**two_dts[1], "created_at": f"{_d_prev2}T16:00:00Z",
                 "legs": [{**two_dts[1]["legs"][0], "executions": [{"quantity": "1", "timestamp": f"{_d_prev2}T16:00:00Z"}]}]},
                {**two_dts[2], "created_at": f"{_d_prev1}T15:00:00Z",
                 "legs": [{**two_dts[2]["legs"][0], "executions": [{"quantity": "1", "timestamp": f"{_d_prev1}T15:00:00Z"}]}]},
                {**two_dts[3], "created_at": f"{_d_prev1}T16:00:00Z",
                 "legs": [{**two_dts[3]["legs"][0], "executions": [{"quantity": "1", "timestamp": f"{_d_prev1}T16:00:00Z"}]}]},
            ]
            dstore_bf.add_symbol(
                "O", "fundamentals", name="REALTY INCOME CORP",
                payload={"fundamentals": {"dividend_yield": "5.542272", "dividend_per_share": "0.274000", "ex_dividend_date": (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d")}},
            )
            acct_bf_sd = json.loads(json.dumps(acct_bf_ov))
            acct_bf_sd["orders"] = two_dts_recent
            acct_bf_sd["option_positions"][cid_bf]["created_at"] = f"{now_d_iso}T14:45:00+00:00"
            sess_sd = {"open": True, "is_extended": False, "session": now_d_iso, "now": f"{now_d_iso}T20:00:00+00:00", "close": f"{now_d_iso}T21:00:00+00:00", "mins_since_open": 330.0}
            # Note: if tomorrow is a weekend, ex_dividend_date = next NYSE session
            from trading_control.calendar import get_next_nyse_session_date
            next_ny = get_next_nyse_session_date(datetime.fromisoformat(now_d_iso).date()).isoformat()
            dstore_bf.add_symbol(
                "O", "fundamentals", name="REALTY INCOME CORP",
                payload={"fundamentals": {"dividend_yield": "5.542272", "dividend_per_share": "0.274000", "ex_dividend_date": next_ny}},
            )
            self.assertEqual(len(ctrl_bf.monitor_options(acct_bf_sd, session=sess_sd)), 0)


if __name__ == "__main__":
    unittest.main()
