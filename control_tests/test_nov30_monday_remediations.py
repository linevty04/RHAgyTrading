"""Regression test suite for all Monday 2026-11-30 forensic findings (BUG-MON-1..5).

Covers:
1. GPUOptionsPricer: term-structure damped rBergomi remaining-IV, causal live trailing-ratchets +
   Early-BE Shield, and absorbing hard-SL constraint on SOTA-1 GPU Snell-Envelope DP.
2. option_sim_tracker: monotonicity guard preventing 10x phantom live_pop jump once mid <= stop_px,
   plus wide-spread opening-bell stub quote guard on persist_held_option_evaluation peak_mark/mfe_pct.
3. service.monitor_options: opening-cooldown hard-stop bypass for clean <=10% spread >=25% losses
   (while still blocking wide 69% opening-bell stub quotes).
4. equity_sim_tracker: chronological exit_ts >= entry_ts close guard + buy order_id dedup in backfill.
5. service._screen_high_score_intraday_equities: negative NLP block, parabolic r5 block, vol-scaled
   stop + pre-trade tp_first_prob gate, and minimum expected net profit floor.
6. option_sim_tracker calibration: Sniper w_spread >= -0.15 cap + sniper_calibration_epoch_date.
"""
from __future__ import annotations

import json
import math
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from trading_control.equity_sim_tracker import (
    backfill_equity_sim_anchors,
    close_equity_anchor,
    ensure_equity_sim_tables,
    record_pretrade_equity_anchor,
)
from trading_control.ledger import Ledger
from trading_control.option_sim_tracker import (
    ensure_option_sim_tables,
    evaluate_held_option_sim_vs_reality,
    fit_option_sim_calibrator,
    persist_held_option_evaluation,
    record_pretrade_option_anchor,
    refresh_and_persist_sim_calibration,
)
from trading_control.service import Controller

ROOT_DIR = Path(__file__).resolve().parent.parent
LIVE_CFG_PATH = ROOT_DIR / "trading_control" / "config.json"


def _has_real_torch() -> bool:
    try:
        import torch  # type: ignore

        return isinstance(getattr(torch, "__version__", None), str)
    except Exception:
        return False


class TestNov30MondayRemediations(unittest.TestCase):
    def test_01_gpu_pricer_damped_rbergomi_ratchets_and_absorbing_sl_snell(self) -> None:
        if not _has_real_torch():
            self.skipTest("Real PyTorch required; verified in .venv-ci")
        import sys

        camp_dir = str(ROOT_DIR / "Options_Trading_Campaign")
        if camp_dir not in sys.path:
            sys.path.append(camp_dir)
        from gpu_options_pricer import GPUOptionsPricer

        import torch

        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        pricer = GPUOptionsPricer()
        specs = [
            # Strong-drift, tight-spread, moderate-IV UBER call with rough_vol_hurst=0.08
            {
                "symbol": "UBER",
                "contract_id": "test-uber-66c",
                "spot": 65.89,
                "strike": 66.0,
                "bid": 2.21,
                "ask": 2.25,
                "entry_price": 2.22,
                "is_held": False,
                "mark_mid": 2.23,
                "dividend_yield": 0.0,
                "iv": 0.38,
                "iv_eff": 0.38,
                "dte_years": 18.0 / 365.0,
                "option_type": "call",
                "mu_eff": 0.18,
                "lambda_eff": 2.0,
                "mu_j_eff": 0.01,
                "sigma_j": 0.07,
                "rough_vol_hurst": 0.08,
                "skew_slope": -0.15,
            },
            # Wide-spread, high-IV COIN trap with BS-consistent spot=105.45 and rough_vol_hurst=0.09
            {
                "symbol": "COIN",
                "contract_id": "test-coin-113c",
                "spot": 105.45,
                "strike": 113.0,
                "bid": 4.30,
                "ask": 4.55,
                "entry_price": 4.45,
                "is_held": False,
                "mark_mid": 4.425,
                "dividend_yield": 0.0,
                "iv": 0.77,
                "iv_eff": 0.77,
                "dte_years": 18.0 / 365.0,
                "option_type": "call",
                "mu_eff": 0.06,
                "lambda_eff": 2.0,
                "mu_j_eff": 0.0,
                "sigma_j": 0.12,
                "rough_vol_hurst": 0.09,
                "skew_slope": -0.20,
            },
        ]
        try:
            import torch as _t_seed
            if hasattr(_t_seed, "manual_seed"):
                _t_seed.manual_seed(20261201)
            if hasattr(_t_seed, "cuda") and _t_seed.cuda.is_available():
                _t_seed.cuda.manual_seed_all(20261201)
        except Exception:
            pass
        res = pricer.price_contracts_batched(specs, paths=32_768, steps=64, risk_free_rate=0.045, tp_pct=0.35, sl_pct=0.25)
        self.assertEqual(len(res), 2)
        uber, coin = res[0], res[1]

        # Strong-drift tight-spread UBER call clears honest executed-return POP & positive EV (without false trailing-stop gap wins)
        self.assertGreaterEqual(uber["phys_pop"], 0.41)
        self.assertGreater(uber["pathwise_ev_dollars"], 0.0)
        self.assertGreater(uber["gpu_snell_ev"], 1.50)
        self.assertLess(uber["stop_out_prob"], 0.60)
        self.assertLess(uber["stop_out_prob"], coin["stop_out_prob"])
        self.assertTrue(math.isfinite(uber["gpu_snell_ev"]))

        # Absorbing-SL Snell cannot explode into +$47 lottery EV on a negative-EV wide-spread COIN trap
        self.assertLess(coin["pathwise_ev_dollars"], 0.0)
        self.assertLess(coin["gpu_snell_ev"], 15.0)
        self.assertGreater(uber["pathwise_ev_dollars"], coin["pathwise_ev_dollars"])

    def test_02_option_sim_tracker_no_10x_pop_jump_below_stop_loss(self) -> None:
        # Replay exact IREN $15P (entry $3.10, SL -25% -> $2.325) across 09:31:12 -> 09:31:40 ET
        anchor = {
            "anchor_id": "anc-iren-test",
            "entry_ts": "2026-11-27T14:50:16+00:00",
            "entry_spot": 12.79,
            "entry_iv": 1.10,
            "entry_mu_eff": -0.10,
            "fill_price": 3.10,
            "pre_fp_tp_pop": 0.42,
            "pre_gpu_mc_pop": 0.48,
        }
        stale_gpu = {
            "gpu_mc_price": 2.40,
            "gpu_ref_spot": 13.70,
            "gpu_ref_bid": 2.34,
            "gpu_ref_ask": 2.46,
            "gpu_ref_iv": 1.08,
            "gpu_first_passage_tp_pop": 0.28,
            "gpu_mc_pop": 0.35,
            "gpu_stop_out_prob": 0.72,
            "gpu_pathwise_ev": -8.0,
        }
        now_t = datetime(2026, 11, 30, 14, 31, 40, tzinfo=timezone.utc)
        ev_breached = evaluate_held_option_sim_vs_reality(
            contract_id="cid-iren-15p",
            symbol="IREN",
            option_type="put",
            strike=15.0,
            dte_days=24.0,
            entry_premium=3.10,
            quantity=1,
            bid=2.22,
            ask=2.34,
            spot=13.97,
            iv=1.08,
            delta=-0.56,
            gamma=0.06,
            theta=-0.04,
            vega=0.015,
            peak_mark=3.15,
            target_pnl_frac=0.35,
            stop_loss_frac=0.25,
            gpu_research=stale_gpu,
            anchor=anchor,
            recent_trajectory=[],
            now_dt=now_t,
            macro_regime="BULL_EXPANSION",
        )
        # Must NEVER jump to 0.5213 or positive continuation edge once mid ($2.28) <= stop ($2.325)
        self.assertLessEqual(ev_breached["live_pop"], 0.05)
        self.assertLessEqual(ev_breached["live_phys_pop"], 0.05)
        self.assertGreaterEqual(ev_breached["live_stop_out_prob"], 0.95)
        self.assertLess(ev_breached["continuation_edge_usd"], 0.0)

    def test_03_persist_held_option_evaluation_blocks_wide_stub_peak_mark(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mem_db = Path(tmp) / "trading_memory.db"
            aid = record_pretrade_option_anchor(
                mem_db,
                contract_id="cid-xlf-575c",
                symbol="XLF",
                option_type="call",
                strike=57.5,
                expiration_date="2026-12-18",
                quantity=2,
                limit_price=0.97,
                candidate={"spot": 57.2, "iv": 0.19, "greeks": {"delta": 0.48, "iv": 0.19}},
                quote={"bid": 0.95, "ask": 0.99},
                order_id="ord-xlf-open",
            )
            self.assertIsNotNone(aid)
            # Replay XLF 09:30:07 ET opening stub quote: bid=$0.71, ask=$1.46 (69% spread, mid=$1.085)
            persist_held_option_evaluation(
                mem_db,
                contract_id="cid-xlf-575c",
                symbol="XLF",
                option_type="call",
                strike=57.5,
                expiration_date="2026-12-18",
                quantity=2,
                entry_premium=0.97,
                bid=0.71,
                ask=1.46,
                spot=57.235,
                iv=0.19,
                delta=0.48,
                eval_result={"anchor_id": aid, "recommended_action": "hold"},
            )
            with closing(sqlite3.connect(str(mem_db))) as conn:
                pk, mfe = conn.execute(
                    "SELECT peak_mark, mfe_pct FROM option_sim_anchors WHERE anchor_id=?", (aid,)
                ).fetchone()
            self.assertLessEqual(float(pk), 0.99)
            self.assertLess(float(mfe), 3.0)

            # Now feed a clean liquid 3% spread quote ($1.04 / $1.07) -> MUST update peak_mark cleanly
            persist_held_option_evaluation(
                mem_db,
                contract_id="cid-xlf-575c",
                symbol="XLF",
                option_type="call",
                strike=57.5,
                expiration_date="2026-12-18",
                quantity=2,
                entry_premium=0.97,
                bid=1.04,
                ask=1.07,
                spot=57.50,
                iv=0.19,
                delta=0.52,
                eval_result={"anchor_id": aid, "recommended_action": "hold"},
            )
            with closing(sqlite3.connect(str(mem_db))) as conn:
                pk2, mfe2 = conn.execute(
                    "SELECT peak_mark, mfe_pct FROM option_sim_anchors WHERE anchor_id=?", (aid,)
                ).fetchone()
            self.assertAlmostEqual(float(pk2), 1.055, places=3)
            self.assertGreater(float(mfe2), 8.0)

    def test_04_open_cooldown_stop_bypass_exits_clean_spread_25pct_sl_and_blocks_wide_stub(self) -> None:
        cfg = json.loads(LIVE_CFG_PATH.read_text(encoding="utf-8-sig"))
        self.assertTrue(cfg["open_cooldown_stop_bypass_enabled"])
        self.assertGreaterEqual(float(cfg["open_cooldown_stop_bypass_max_spread_pct"]), 0.08)
        self.assertLessEqual(float(cfg["open_cooldown_stop_bypass_min_loss_frac"]), 0.25)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            broker = MagicMock()
            broker.schemas = {"review_option_order": {}, "place_option_order": {}, "get_option_quotes": {}}
            now_utc = datetime.now(timezone.utc)
            active_opt_quote = {"bid_price": "0.71", "ask_price": "1.46"}

            def _opt_bcall(tool, args):
                if tool == "get_option_quotes":
                    return {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": "cid-iren-15p",
                                    "bid_price": active_opt_quote["bid_price"],
                                    "ask_price": active_opt_quote["ask_price"],
                                    "updated_at": now_utc.isoformat(),
                                    "delta": "-0.56",
                                    "implied_volatility": "1.08",
                                }
                            }
                        ]
                    }
                if tool == "review_option_order":
                    return {"order_checks": {}}
                if tool == "place_option_order":
                    return {"order": {"id": "ord-opt-stop-1", "state": "filled"}}
                return {}

            broker.call.side_effect = _opt_bcall
            ctrl = Controller(root, broker=broker)
            ctrl._is_live_runtime = lambda: True
            sess_open_1m = {
                "open": True,
                "is_open": True,
                "is_extended": False,
                "market_hours": "regular_hours",
                "session": now_utc.date().isoformat(),
                "open_time": (now_utc - timedelta(seconds=90)).isoformat(),
                "close": (now_utc + timedelta(hours=6)).isoformat(),
            }
            pos_iren = {
                "instrument_id": "cid-iren-15p",
                "symbol": "IREN",
                "side": "long",
                "quantity": 1,
                "average_premium": 3.10,
                "multiplier": 100.0,
                "option_type": "put",
                "strike_price": 15.0,
                "expiration_date": (now_utc + timedelta(days=24)).date().isoformat(),
                "delta": -0.56,
                "iv": 1.08,
            }
            acct_base = {
                "complete": True,
                "exposure_complete": True,
                "observed_at": now_utc.isoformat(),
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "equity": 3200.0,
                "cash": 2700.0,
                "buying_power": 2700.0,
                "positions": {},
                "option_positions": {"cid-iren-15p": pos_iren},
                "orders": [],
                "quotes": {"IREN": {"bid": 13.96, "ask": 13.98, "last_trade_price": 13.97}},
            }
            # (a) Wide 69% opening stub ($0.71 / $1.46) MUST NOT trigger open_cooldown bypass stop
            with patch("trading_control.service.market_session", return_value=sess_open_1m):
                acts_stub = ctrl.monitor_options(acct_base, sess_open_1m)
            self.assertEqual(acts_stub, [], "Wide 69% opening-bell stub must never trigger cooldown bypass stop")

            # (b) Clean 5.3% spread ($2.22 / $2.34, bid -28.4%, mid -26.5%) MUST exit immediately
            active_opt_quote["bid_price"] = "2.22"
            active_opt_quote["ask_price"] = "2.34"
            with patch("trading_control.service.market_session", return_value=sess_open_1m):
                acts_clean = ctrl.monitor_options(acct_base, sess_open_1m)
            self.assertEqual(len(acts_clean), 1)
            self.assertEqual(acts_clean[0].get("reason"), "stop")
            self.assertEqual(acts_clean[0].get("symbol"), "IREN")

    def test_05_equity_anchor_chronological_close_and_backfill_order_id_dedup(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mem_db = Path(tmp) / "trading_memory.db"
            aid = record_pretrade_equity_anchor(
                mem_db,
                symbol="VZ",
                quantity=2.0,
                limit_price=46.61,
                stop_price=46.03,
                posterior=0.76,
                quote={"bid": 46.59, "ask": 46.61},
                order_id="ord-vz-mon-buy",
                ref_id="ref-vz-mon-buy",
                entry_ts="2026-11-30T14:35:59+00:00",
                intent_expected_net_profit=2.10,
            )
            self.assertIsNotNone(aid)
            # Replay Friday's historical sell arriving 3 days BEFORE Monday's buy -> MUST NOT close Monday anchor!
            closed_tt = close_equity_anchor(
                mem_db,
                symbol="VZ",
                exit_price=47.9123,
                realized_pnl=2.716,
                exit_reason="reconciled_sell",
                exit_ts="2026-11-27T17:25:13Z",
                remaining_shares=0.0,
            )
            self.assertFalse(closed_tt, "Historical sell predating entry_ts must never time-travel close a newer buy!")

            # Seed live_positions + trades with the same buy order_id and verify backfill does NOT duplicate
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute(
                    "CREATE TABLE trades (order_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, quantity REAL, price REAL, status TEXT, created_at TEXT, average_cost REAL, realized_pnl REAL)"
                )
                conn.execute(
                    "CREATE TABLE live_positions (symbol TEXT PRIMARY KEY, shares REAL, avg_cost REAL, current_price REAL, updated_at TEXT)"
                )
                conn.execute(
                    "INSERT INTO trades VALUES ('ord-vz-mon-buy', 'VZ', 'buy', 2.0, 46.61, 'filled', '2026-11-30T14:35:59Z', NULL, NULL)"
                )
                conn.execute(
                    "INSERT INTO live_positions VALUES ('VZ', 2.0, 46.61, 46.70, '2026-11-30T14:40:00Z')"
                )
            backfill_equity_sim_anchors(mem_db)
            with closing(sqlite3.connect(str(mem_db))) as conn:
                rows = conn.execute(
                    "SELECT anchor_id, status, exit_ts FROM equity_sim_anchors WHERE symbol='VZ'"
                ).fetchall()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][1], "open")
            self.assertIsNone(rows[0][2])

            # Legitimate future sell AFTER entry_ts closes cleanly
            closed_ok = close_equity_anchor(
                mem_db,
                symbol="VZ",
                exit_price=47.50,
                realized_pnl=1.78,
                exit_reason="protection_profit",
                exit_ts="2026-11-30T15:30:00Z",
                remaining_shares=0.0,
            )
            self.assertTrue(closed_ok)

    def test_06_intraday_equity_sniper_filters_negative_nlp_parabolic_chase_and_tiny_ev(self) -> None:
        cfg = json.loads(LIVE_CFG_PATH.read_text(encoding="utf-8-sig"))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "database" / "research").mkdir(parents=True, exist_ok=True)
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            base_model_src = ROOT_DIR / "database" / "research" / "baseline_candidate.json"
            base_model_txt = base_model_src.read_text(encoding="utf-8")
            (root / "database" / "research" / "baseline_candidate.json").write_text(base_model_txt, encoding="utf-8")
            model_ver = str(json.loads(base_model_txt).get("version") or "v1")
            broker = MagicMock()
            broker.schemas = {"review_equity_order": {}, "place_equity_order": {}}
            broker.call.side_effect = lambda tool, args: (
                {"order_checks": {}}
                if tool == "review_equity_order"
                else ({"order": {"id": f"ord-{args.get('symbol')}", "state": "filled"}} if tool == "place_equity_order" else {})
            )
            ctrl = Controller(root, broker=broker)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            from trading_control.discovery_store import DiscoveryStore
            DiscoveryStore(root / "database" / "discovery.db").set(
                "news_health", {"status": "healthy", "observed_at": now_s}
            )
            ctrl.ledger.register_model(
                model_ver,
                "production",
                {
                    "walk_forward_mean": 0.032,
                    "conditional_net_return_by_symbol": {
                        "MDLN": 0.004,
                        "KSS": 0.003,
                        "TINY": 0.0035,
                        "GOOD": 0.035,
                    },
                },
            )
            ctrl.ledger.set(
                "momentum_features",
                {
                    # MDLN: negative NLP (-0.117) + high vol
                    "MDLN": {"features": [0.088, 0.12, 0.046], "observed_at": now_s},
                    # KSS: parabolic r5 (+20.8%) + extreme vol (5.7%)
                    "KSS": {"features": [0.208, 0.25, 0.057], "observed_at": now_s},
                    # TINY: clean features but tiny expected profit ($0.54 < $1.75)
                    "TINY": {"features": [0.03, 0.05, 0.015], "observed_at": now_s},
                    # GOOD: strong positive NLP, reasonable r5, vol20=2.2%, real EV > $1.75
                    "GOOD": {"features": [0.04, 0.07, 0.022], "observed_at": now_s},
                },
            )
            ctrl.ledger.set(
                "econophysics_signals",
                {
                    "signals": {
                        s: {"fokker_planck_pinn_drift": 0.03, "vwap_deviation": 0.01, "l2_obi": 0.20}
                        for s in ("MDLN", "KSS", "TINY", "GOOD")
                    }
                },
            )
            ctrl.ledger.set(
                "quant_simulations",
                {
                    "MDLN": {"snell_optimal_return": 0.02, "mean_return": 0.01},
                    "KSS": {"snell_optimal_return": 0.02, "mean_return": 0.01},
                    "TINY": {"snell_optimal_return": 0.0035, "mean_return": 0.005},
                    "GOOD": {"snell_optimal_return": 0.035, "mean_return": 0.018},
                },
            )
            ctrl.compute_bayesian_kelly_posterior = lambda sym, *a, **kw: 0.80
            ctrl.compute_market_regime = lambda *a, **kw: {
                "regime": "BULL_EXPANSION",
                "is_bullish": True,
                "is_bearish": False,
            }
            nlp_map = {"MDLN": -0.117, "KSS": 1.50, "TINY": 0.40, "GOOD": 0.85}
            ctrl.catalyst_score = lambda sym, *a, **kw: (nlp_map.get(sym, 0.0), None)

            def _mk_q(sym: str, px: float) -> dict:
                return {
                    "symbol": sym,
                    "bid": round(px - 0.01, 2),
                    "ask": round(px + 0.01, 2),
                    "last_trade_price": px,
                    "adjusted_previous_close": round(px * 0.975, 2),
                    "observed_at": now_s,
                    "received_at": now_s,
                    "source": "robinhood",
                    "synthetic": False,
                }

            acct = {
                "complete": True,
                "exposure_complete": True,
                "observed_at": now_s,
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "account_type": "limited_margin",
                "limited_margin": True,
                "equity": 3250.0,
                "cash": 2900.0,
                "buying_power": 2900.0,
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "options_value": 0.0,
                "positions": {},
                "option_positions": {},
                "orders": [],
                "quotes": {
                    "MDLN": _mk_q("MDLN", 40.90),
                    "KSS": _mk_q("KSS", 28.55),
                    "TINY": _mk_q("TINY", 46.60),
                    "GOOD": _mk_q("GOOD", 50.00),
                },
                "theme_exposure": {},
                "option_exposure": {},
            }
            sess = {
                "open": True,
                "is_open": True,
                "is_extended": False,
                "market_hours": "regular_hours",
                "session": now_dt.date().isoformat(),
                "open_time": (now_dt - timedelta(hours=1)).isoformat(),
                "close": (now_dt + timedelta(hours=5)).isoformat(),
                "mins_to_close": 240.0,
            }
            with patch("trading_control.service.market_session", return_value=sess):
                props = ctrl.screen_entries(acct)
            syms_entered = [p["symbol"] for p in props]
            self.assertNotIn("MDLN", syms_entered, "Negative NLP must be blocked")
            self.assertNotIn("KSS", syms_entered, "Parabolic r5 > 15% chase must be blocked")
            self.assertNotIn("TINY", syms_entered, "Sub-$1.75 expected net profit must be blocked")
            self.assertEqual(syms_entered, ["GOOD"])

    def test_07_sniper_calibration_spread_weight_cap_and_epoch_cutoff(self) -> None:
        # Build 18 synthetic closed anchors with wide spread losses; Sniper mode MUST cap w_spread >= -0.15
        closed = []
        for i in range(18):
            closed.append(
                {
                    "entry_ts": f"2026-11-{17 + (i % 10):02d}T15:00:00+00:00",
                    "exit_ts": f"2026-11-{17 + (i % 10):02d}T18:00:00+00:00",
                    "quantity": 1,
                    "fill_price": 2.00,
                    "entry_ask": 2.05,
                    "entry_bid": 1.85,
                    "pre_gpu_pathwise_ev": 3.0 + (i % 4),
                    "pre_mc_fair_ev": 2.0,
                    "realized_pnl": -25.0 if (i % 2 == 0) else 15.0,
                }
            )
        cal_fit = fit_option_sim_calibrator(closed, sniper_mode=True, min_samples=15)
        self.assertGreaterEqual(cal_fit["weights"]["spread_usd"], -0.15)

        # With epoch cutoff 2026-11-30, legacy pre-Bug-4 anchors are excluded -> clean prior fallback (0 bias)
        cal_epoch = fit_option_sim_calibrator(closed, sniper_mode=True, min_samples=15, sniper_start_ts="2026-11-30")
        self.assertTrue(cal_epoch["prior_fallback"])
        self.assertEqual(cal_epoch["fit_sample_count"], 0)
        self.assertEqual(cal_epoch["shrunk_ev_bias_frac"], 0.0)
        self.assertEqual(cal_epoch["weights"]["spread_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
