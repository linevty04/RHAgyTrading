"""Comprehensive offline unit & replay tests for ABTP service wiring, dynamic discovery slots,
intraday option exhaustion guard, and High-Score Regular Equity Intraday Sniper Mode with Daily Take-Profit.

All tests are 100% offline/mocked, target Account YOUR_RH_ACCOUNT_ID ONLY (never crypto YOUR_CRYPTO_ACCOUNT_ID),
and produce zero warnings under `python -W always` in both .venv-control (3.10) and .venv-ci (3.12).
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trading_control.option_sim_tracker import record_pretrade_option_anchor
from trading_control.risk import RiskManager
from trading_control.service import Controller
from trading_control.types import OrderIntent

LIVE_CONFIG_PATH = REPO_ROOT / "trading_control" / "config.json"
BASELINE_MODEL_PATH = REPO_ROOT / "database" / "research" / "baseline_candidate.json"


def _make_isolated_controller(tmp_root: Path, broker=None, extra_cfg=None) -> Controller:
    (tmp_root / "database" / "research").mkdir(parents=True, exist_ok=True)
    (tmp_root / "logs").mkdir(parents=True, exist_ok=True)
    (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)
    cfg = json.loads(LIVE_CONFIG_PATH.read_text(encoding="utf-8-sig"))
    cfg["force_options_centric_in_tests"] = True
    cfg["force_sniper_in_tests"] = True
    if extra_cfg:
        cfg.update(extra_cfg)
    (tmp_root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    shutil.copy(BASELINE_MODEL_PATH, tmp_root / "database" / "research" / "baseline_candidate.json")
    from trading_control.discovery_store import DiscoveryStore
    DiscoveryStore(tmp_root / "database" / "discovery.db").set(
        "news_health", {"status": "healthy", "observed_at": datetime.now(timezone.utc).isoformat()}
    )
    if broker is None:
        broker = MagicMock()
        broker.schemas = {
            "get_option_quotes": {},
            "review_option_order": {},
            "place_option_order": {},
            "review_equity_order": {},
            "place_equity_order": {},
        }
    ctrl = Controller(tmp_root, broker=broker)
    ctrl._sim_anchors_bootstrapped = True
    ctrl._eq_sim_anchors_bootstrapped = True
    return ctrl


class TestABTPConfigAndOptionRatchet(unittest.TestCase):
    def test_01_live_config_has_all_abtp_discovery_and_high_score_equity_keys(self) -> None:
        cfg = json.loads(LIVE_CONFIG_PATH.read_text(encoding="utf-8-sig"))
        self.assertEqual(cfg["account_number"], "YOUR_RH_ACCOUNT_ID")
        self.assertFalse(cfg["equity_entries_enabled"])
        self.assertEqual(cfg["equity_unwind_mode"], "disabled")
        self.assertTrue(cfg["pattern_shape_autonomy_enabled"])
        self.assertTrue(cfg["options_centric_mode"])
        self.assertFalse(cfg["crypto_trading_enabled"])
        self.assertAlmostEqual(float(cfg["intraday_margin_min_equity_usd"]), 2000.0, places=2)

        expected_keys = {
            "dynamic_discovery_option_slots": 3,
            "intraday_option_exhaustion_max_chg_pct": 0.30,
            "intraday_option_exhaustion_early_max_chg_pct": 0.40,
            "sniper_convexity_gate_enabled": True,
            "sniper_confluence_gate_enabled": True,
            "sniper_ev_debias_enabled": True,
            "sniper_t0_parity_gate_enabled": True,
            "mamba3_heavy_ci_enabled": True,
            "behavioral_tilt_governor_enabled": True,
            "pre_weekend_entry_cutoff_enabled": True,
            "abtp_enabled": True,
            "abtp_runner_min_edge_usd": 1.50,
            "abtp_runner_min_edge_outlay_frac": 0.010,
            "abtp_runner_min_pop_vel": -0.05,
            "abtp_intraday_peak_min_hwm_gain": 0.11,
            "abtp_intraday_peak_pullback_frac": 0.048,
            "abtp_intraday_max_profit_score_threshold": 0.76,
            "high_score_equity_intraday_enabled": True,
            "high_score_equity_step_runner_enabled": True,
            "high_score_equity_min_posterior": 0.72,
            "high_score_equity_min_composite_score": 0.75,
            "high_score_equity_max_positions": 2,
            "high_score_equity_max_nav_fraction": 0.16,
            "high_score_equity_rapid_tp_pct": 2.5,
            "high_score_equity_eod_lock_min_pnl_pct": 0.6,
            "high_score_equity_eod_lock_window_minutes": 10.0,
        }
        for k, v in expected_keys.items():
            self.assertIn(k, cfg, f"Missing required config key: {k}")
            if isinstance(v, float):
                self.assertAlmostEqual(float(cfg[k]), v, places=4)
            else:
                self.assertEqual(cfg[k], v)

    def test_02_iren_mid_peak_arms_ratchet_and_runner_decel_exits_green(self) -> None:
        """IREN $2.53 -> $2.77/$2.82 (+10.47% mid) arms 1.10x floor and exits green on decelerating rollover."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cid = "cid-iren-14p-abtp"
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=24)).isoformat()
            q_state = {"bid": "2.77", "ask": "2.82"}

            def _bcall(tool, args):
                if tool == "get_option_quotes":
                    return {"results": [{"quote": {
                        "instrument_id": cid,
                        "bid_price": q_state["bid"],
                        "ask_price": q_state["ask"],
                        "delta": "-0.55",
                        "gamma": "0.05",
                        "theta": "-0.04",
                        "vega": "0.03",
                        "implied_volatility": "0.88",
                        "updated_at": now_s,
                    }}]}
                if tool == "review_option_order":
                    return {"order_checks": {}}
                if tool == "place_option_order":
                    return {"order": {"id": "ord-iren-green-exit", "state": "filled"}}
                return {}

            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
            broker.call.side_effect = _bcall
            ctrl = _make_isolated_controller(
                root,
                broker=broker,
                extra_cfg={
                    "cash_floor_usd": 1000.0,
                    "cash_floor_nav_fraction": 0.30,
                    "hard_cash_floor_usd": 1000.0,
                    "hard_cash_floor_nav_fraction": 0.30,
                    "pattern_shape_autonomy_enabled": False,
                },
            )
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True, "is_bullish": False})
            ctrl.ledger.set("regression_parameters:level2_options_momentum", {
                "strategy_name": "level2_options_momentum",
                "min_catalyst_score": 0.70, "rapid_tp_pct": 35.0, "post_spike_dip_exit_pct": 8.0, "stop_loss_pct": 25.0,
            })

            sess = {
                "open": True, "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                "session": now_dt.date().isoformat(),
                "open_time": (now_dt - timedelta(hours=2)).isoformat(),
                "close": (now_dt + timedelta(hours=4)).isoformat(),
            }
            acct = {
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "account_type": "limited_margin", "limited_margin": True,
                "equity": 3350.0, "cash": 3000.0, "buying_power": 3000.0,
                "positions": {}, "orders": [],
                "quotes": {"IREN": {"bid": 13.80, "ask": 13.84, "last_trade_price": 13.82}},
                "option_positions": {cid: {
                    "symbol": "IREN", "side": "long", "quantity": 1, "average_premium": 2.53,
                    "expiration_date": exp_d, "option_type": "put", "strike_price": 14.0,
                    "created_at": (now_dt - timedelta(hours=1)).isoformat(),
                    "enable_sim_vs_reality": True,
                }},
            }

            # 1) Peak at $2.77/$2.82 (bid +9.49%, mid $2.795 = +10.47% >= 1.10x): holds at peak & records peak_mid!
            sim_peak_stub = {
                "recommended_action": "sim_runner_extension",
                "runner_target_mult": 1.18,
                "continuation_edge_usd": 2.20,
                "live_pop": 0.56,
                "pop_velocity_per_hr": 0.12,
                "intraday_max_profit_score": 0.45,
                "abtp_tightness_factor": 1.0,
            }
            with patch("trading_control.option_sim_tracker.evaluate_held_option_sim_vs_reality", return_value=sim_peak_stub), \
                 patch("trading_control.option_sim_tracker.persist_held_option_evaluation"):
                exits_peak = ctrl.monitor_options(acct, sess)
            self.assertEqual(exits_peak, [])
            mid_peaks = ctrl.ledger.get("option_mid_peaks") or {}
            self.assertAlmostEqual(float(mid_peaks[cid]), 2.795, places=3)

            # 2) Rollover with pop_vel = -0.44/hr while STILL in sim_runner_extension:
            #    bid drops to $2.58 / ask $2.62 (still +$5 green!). Must trigger 1.10x->1.02x protective floor ($2.5806)!
            q_state["bid"], q_state["ask"] = "2.58", "2.62"
            sim_decel_stub = {
                "recommended_action": "sim_runner_extension",
                "runner_target_mult": 1.18,
                "continuation_edge_usd": 1.60,
                "live_pop": 0.51,
                "pop_velocity_per_hr": -0.44,
                "intraday_max_profit_score": 0.62,
                "abtp_tightness_factor": 1.0,
            }
            with patch("trading_control.option_sim_tracker.evaluate_held_option_sim_vs_reality", return_value=sim_decel_stub), \
                 patch("trading_control.option_sim_tracker.persist_held_option_evaluation"):
                exits_roll = ctrl.monitor_options(acct, sess)
            self.assertEqual(len(exits_roll), 1, "IREN must lock green profit on rollover instead of bleeding red")
            self.assertEqual(exits_roll[0]["reason"], "profit")
            self.assertGreater(float(exits_roll[0]["limit_price"]), 2.53)

            # 3) Verify MARA +17.4% peak ($0.69 -> $0.81/$0.82) under active runner + pop_vel=-0.49 protects 1.15x->1.06x!
            cid_m = "cid-mara-55p-abtp"
            acct_m = {
                **acct,
                "quotes": {"MARA": {"bid": 5.30, "ask": 5.32, "last_trade_price": 5.31}},
                "option_positions": {cid_m: {
                    "symbol": "MARA", "side": "long", "quantity": 3, "average_premium": 0.69,
                    "expiration_date": exp_d, "option_type": "put", "strike_price": 5.5,
                    "created_at": (now_dt - timedelta(hours=1)).isoformat(),
                    "enable_sim_vs_reality": True,
                }},
            }
            ctrl.ledger.set("option_peaks", {cid_m: 0.81})
            ctrl.ledger.set("option_mid_peaks", {cid_m: 0.815})
            broker.call.side_effect = lambda tool, args: (
                {"results": [{"quote": {
                    "instrument_id": cid_m, "bid_price": "0.74", "ask_price": "0.75",
                    "delta": "-0.50", "gamma": "0.14", "theta": "-0.02", "vega": "0.01",
                    "implied_volatility": "0.95", "updated_at": now_s,
                }}]}
                if tool == "get_option_quotes"
                else ({"order_checks": {}} if tool == "review_option_order" else {"order": {"id": "ord-mara-exit", "state": "filled"}})
            )
            with patch("trading_control.option_sim_tracker.evaluate_held_option_sim_vs_reality", return_value={
                "recommended_action": "sim_runner_extension", "runner_target_mult": 1.18,
                "continuation_edge_usd": 1.65, "live_pop": 0.50, "pop_velocity_per_hr": -0.49,
            }), patch("trading_control.option_sim_tracker.persist_held_option_evaluation"):
                exits_mara = ctrl.monitor_options(acct_m, sess)
            self.assertEqual(len(exits_mara), 1)
            self.assertEqual(exits_mara[0]["reason"], "profit")
            self.assertGreaterEqual(float(exits_mara[0]["limit_price"]), 0.74)

    def test_03_abtp_tightness_scales_t0_floors_and_passes_safe_kwargs_with_early_close(self) -> None:
        """abtp_tightness_factor < 0.90 scales T+0 harvest floors safely and survives legacy signatures without TypeError."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cid = "cid-t0-abtp"
            # Black Friday 2026-11-27 early close (13:00 ET = 18:00 UTC); test at 12:30 ET (17:30 UTC) -> mins_to_close == 30.0
            now_dt = datetime(2026, 11, 27, 17, 30, 0, tzinfo=timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = "2026-12-18"

            broker = MagicMock()
            broker.schemas = {"get_option_quotes": {}}
            broker.call.side_effect = lambda tool, args: (
                {"results": [{"quote": {
                    "instrument_id": cid, "bid_price": "2.18", "ask_price": "2.22",
                    "delta": "-0.55", "gamma": "0.06", "theta": "-0.03", "vega": "0.02",
                    "implied_volatility": "0.55", "updated_at": datetime.now(timezone.utc).isoformat(),
                }}]}
                if tool == "get_option_quotes" else {}
            )
            ctrl = _make_isolated_controller(
                root,
                broker=broker,
                extra_cfg={
                    "cash_floor_usd": 1000.0,
                    "cash_floor_nav_fraction": 0.30,
                    "hard_cash_floor_usd": 1000.0,
                    "hard_cash_floor_nav_fraction": 0.30,
                    "pattern_shape_autonomy_enabled": False,
                },
            )
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            # Tightness = 0.80 -> T+0 floor scales from 0.10 / $12.00 to 0.08 / $9.60
            ctrl.ledger.set("option_sim_calibration", {
                "abtp_tightness_factor": 0.80,
                "mfe_profit_capture_ratio": 0.41,
                "mfe_giveback_events": 4,
            })

            sess = {
                "open": True, "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                "session": "2026-11-27",
                "now": now_s,
                "open_time": "2026-11-27T14:30:00+00:00",
                # Deliberately pass 16:00 ET close to verify early-close clamp to 13:00 ET (18:00 UTC)!
                "close": "2026-11-27T21:00:00+00:00",
            }
            acct = {
                "complete": True, "exposure_complete": True, "observed_at": datetime.now(timezone.utc).isoformat(),
                "account_type": "limited_margin", "limited_margin": True,
                "equity": 3400.0, "cash": 3100.0, "buying_power": 3100.0,
                "positions": {}, "orders": [],
                "quotes": {"SLV": {"bid": 39.98, "ask": 40.02, "last_trade_price": 40.00}},
                "option_positions": {cid: {
                    "symbol": "SLV", "side": "long", "quantity": 1, "average_premium": 2.00,
                    "expiration_date": exp_d, "option_type": "put", "strike_price": 41.0,
                    "created_at": "2026-11-27T15:00:00+00:00",
                    "enable_sim_vs_reality": True,
                }},
            }

            captured = {}

            def _modern_eval(**kwargs):
                captured.update(kwargs)
                return {
                    "recommended_action": "hold",
                    "continuation_edge_usd": 1.2,
                    "live_pop": 0.55,
                    "intraday_max_profit_score": 0.71,
                    "abtp_tightness_factor": kwargs.get("abtp_tightness_factor", 1.0),
                }

            with patch("trading_control.option_sim_tracker.evaluate_held_option_sim_vs_reality", side_effect=_modern_eval), \
                 patch("trading_control.option_sim_tracker.persist_held_option_evaluation"):
                ctrl.monitor_options(acct, sess)

            self.assertAlmostEqual(float(captured["t0_min_bid_pnl_frac"]), 0.08, places=4)
            self.assertAlmostEqual(float(captured["t0_min_profit_usd"]), 9.60, places=2)
            self.assertAlmostEqual(float(captured["abtp_tightness_factor"]), 0.80, places=4)
            self.assertAlmostEqual(float(captured["mins_to_close"]), 30.0, places=1)

            mon = ctrl.ledger.get("held_option_sim_monitor") or {}
            self.assertAlmostEqual(float(mon["contracts"][cid]["intraday_max_profit_score"]), 0.71, places=2)
            self.assertAlmostEqual(float(mon["contracts"][cid]["abtp_tightness_factor"]), 0.80, places=2)

            # Verify lower clamp at 0.65 -> T+0 floor clamps cleanly to 0.07 / $9.00
            ctrl.ledger.set("option_sim_calibration", {"abtp_tightness_factor": 0.40})
            captured.clear()
            with patch("trading_control.option_sim_tracker.evaluate_held_option_sim_vs_reality", side_effect=_modern_eval), \
                 patch("trading_control.option_sim_tracker.persist_held_option_evaluation"):
                ctrl.monitor_options(acct, sess)
            self.assertAlmostEqual(float(captured["abtp_tightness_factor"]), 0.65, places=4)
            self.assertAlmostEqual(float(captured["t0_min_bid_pnl_frac"]), 0.07, places=4)
            self.assertAlmostEqual(float(captured["t0_min_profit_usd"]), 9.00, places=2)

            # Verify legacy signature WITHOUT abtp_tightness_factor/mins_to_close NEVER throws TypeError
            called_legacy = []

            def _legacy_eval(
                *, contract_id, symbol, option_type, strike, dte_days, entry_premium, quantity, bid, ask, spot, iv,
                delta=None, gamma=None, theta=None, vega=None, peak_mark=None, target_pnl_frac=0.35, stop_loss_frac=0.3,
                live_nlp_score=0.0, fp_drift=0.0, is_perfect_storm=False, aligned_conviction=False, gpu_research=None,
                anchor=None, recent_trajectory=None, now_dt=None, ci_signal=None, mins_since_open=None, dividend_yield=0.0,
                ex_dividend_date=None, dividend_per_share=0.0, replacement_candidates=None, pool_headroom_usd=None,
                cluster_headroom_map=None, delta_corridor_headroom_usd=None, theta_headroom_usd=None,
                held_cluster="unclassified", held_delta_usd=0.0, held_theta_usd=None, is_overnight_exempt=None,
                macro_regime=None, safe_haven_symbols=None, t0_min_bid_pnl_frac=None, t0_min_profit_usd=None,
            ):
                called_legacy.append((contract_id, t0_min_bid_pnl_frac, t0_min_profit_usd))
                return {"recommended_action": "hold", "continuation_edge_usd": 0.5, "live_pop": 0.52}

            with patch("trading_control.option_sim_tracker.evaluate_held_option_sim_vs_reality", side_effect=_legacy_eval), \
                 patch("trading_control.option_sim_tracker.persist_held_option_evaluation"):
                ctrl.monitor_options(acct, sess)
            self.assertEqual(len(called_legacy), 1)


class TestDynamicDiscoveryAndExhaustionGuard(unittest.TestCase):
    def test_04_dynamic_discovery_option_admitted_and_exhausted_chase_blocked(self) -> None:
        """Non-core dynamic_discovery option flows end-to-end; WULF +57% afternoon chase is blocked as exhaustion."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            exp_d = (now_dt.date() + timedelta(days=18)).isoformat()
            # Symbol 'NET' is NOT in 36 options_core_universe and NOT in config['symbols'] or config['themes']
            cid_dyn = "cid-net-dyn-90c"
            cid_wulf = "cid-wulf-exhaust-11p"

            def _bcall(tool, args):
                if tool == "get_option_quotes":
                    cids = args.get("instrument_ids") or []
                    if cid_dyn in cids:
                        return {"results": [{"quote": {
                            "instrument_id": cid_dyn, "bid_price": "1.96", "ask_price": "2.04",
                            "previous_close_price": "1.82",
                            "delta": "0.52", "gamma": "0.04", "theta": "-0.05", "vega": "0.10",
                            "implied_volatility": "0.42", "updated_at": now_s,
                        }}]}
                    if cid_wulf in cids:
                        return {"results": [{"quote": {
                            "instrument_id": cid_wulf, "bid_price": "1.95", "ask_price": "2.01",
                            "previous_close_price": "1.28",
                            "delta": "-0.55", "gamma": "0.06", "theta": "-0.04", "vega": "0.05",
                            "implied_volatility": "0.95", "updated_at": now_s,
                        }}]}
                if tool == "get_equity_quotes":
                    return {"results": [{"quote": {
                        "symbol": "NET", "bid_price": "89.95", "ask_price": "90.05", "last_trade_price": "90.00",
                        "venue_bid_time": now_s, "venue_ask_time": now_s, "updated_at": now_s,
                        "state": "active", "has_traded": True,
                    }}]}
                if tool.startswith("review_"):
                    return {"order_checks": {}}
                if tool == "place_option_order":
                    return {"order": {"id": "ord-dyn-net-1", "state": "confirmed"}}
                return {}

            broker = MagicMock()
            broker.schemas = {
                "get_option_quotes": {}, "get_equity_quotes": {},
                "review_option_order": {}, "place_option_order": {},
            }
            broker.call.side_effect = _bcall
            ctrl = _make_isolated_controller(root, broker=broker, extra_cfg={"high_score_equity_intraday_enabled": False})
            from trading_control.cli import authorize_policy
            authorize_policy(
                ctrl.ledger,
                ctrl.config,
                version="options_breakout_v1",
                asset="option",
                strategy_id="options_momentum_breakout",
                status="production",
                reference="abtp_service_test_04",
            )
            ctrl.ledger.set("macro_regime", {"regime": "NEUTRAL_ROTATION", "is_bearish": False, "is_bullish": False})

            # Afternoon session (mins_since_open = 233 -> 13:23 ET)
            open_sess = {
                "open": True, "session": now_dt.date().isoformat(),
                "market_hours": "regular_hours", "is_extended": False,
                "mins_since_open": 233.0,
                "open_time": (now_dt - timedelta(minutes=233)).isoformat(),
                "close": (now_dt + timedelta(minutes=157)).isoformat(),
            }
            acct = {
                "account_number": "YOUR_RH_ACCOUNT_ID", "options_centric_mode": True,
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "option_level": "option_level_2",
                "equity": 3450.0, "equity_value": 0.0, "cash": 3450.0, "buying_power": 3450.0,
                "planned_risk": 0.0, "options_maximum_loss": 0.0,
                "positions": {}, "option_positions": {}, "orders": [],
                "quotes": {
                    "WULF": {"symbol": "WULF", "bid": 10.98, "ask": 11.02, "last_trade_price": 11.00, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False},
                },
            }

            # 1) Exhausted WULF (+57% intraday chase: $2.01 vs $1.28 prev close) alone -> BLOCKED!
            wulf_cand = {
                "contract_id": cid_wulf, "symbol": "WULF", "type": "put", "strike": 11.0,
                "expiration": exp_d, "dte_days": 18, "spot": 11.00, "gpu_ref_spot": 11.00,
                "gpu_priced_at": now_s, "bid": 1.95, "ask": 2.01, "spread_fraction": 0.030,
                "option_prev_close": 1.28, "option_intraday_chg_pct": 0.5703,
                "execution_eligible": True, "sniper_qualified": True,
                "historical_replay_mean_pnl": 40.0, "historical_replay_profit_fraction": 0.62,
                "gpu_mc_pop": 0.62, "gpu_mc_price": 2.20, "gpu_pathwise_ev": 16.0, "calibrated_position_ev_usd": 14.0,
                "greeks": {"delta": -0.55, "iv": 0.95, "theta": -0.04},
            }
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "candidates": [wulf_cand]})
            with patch("trading_control.service.market_session", return_value=open_sess), \
                 patch.object(ctrl, "catalyst_score", return_value=(0.0, [])):
                props_exhaust = ctrl.screen_entries(acct)
            self.assertEqual(props_exhaust, [], "WULF +57% afternoon chase must be rejected as intraday_option_exhaustion")

            # 2) Dynamic discovery NET candidate (+12% fresh, non-core symbol) alongside exhausted WULF -> NET ADMITTED!
            dyn_cand = {
                "contract_id": cid_dyn, "symbol": "NET", "type": "call", "strike": 90.0,
                "expiration": exp_d, "dte_days": 18, "spot": 90.00, "gpu_ref_spot": 90.00,
                "gpu_priced_at": now_s, "bid": 1.96, "ask": 2.04, "spread_fraction": 0.040,
                "option_prev_close": 1.82, "option_intraday_chg_pct": 0.1209,
                "discovery_source": "dynamic_discovery",
                "execution_eligible": True, "sniper_qualified": True,
                "historical_replay_mean_pnl": 44.0, "historical_replay_profit_fraction": 0.64,
                "gpu_mc_pop": 0.64, "gpu_mc_price": 2.25, "gpu_pathwise_ev": 18.0, "calibrated_position_ev_usd": 15.0,
                "greeks": {"delta": 0.52, "iv": 0.42, "theta": -0.05},
            }
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "candidates": [wulf_cand, dyn_cand]})
            with patch("trading_control.service.market_session", return_value=open_sess), \
                 patch.object(ctrl, "catalyst_score", return_value=(0.40, [])):
                props_dyn = ctrl.screen_entries(acct)
            self.assertEqual(len(props_dyn), 1)
            self.assertEqual(props_dyn[0]["symbol"], "NET")
            self.assertEqual(props_dyn[0]["discovery_source"], "dynamic_discovery")
            self.assertEqual(props_dyn[0]["result"]["state"], "confirmed")
            saved_int = ctrl.ledger.intent(props_dyn[0]["ref_id"])
            saved_p = json.loads(saved_int["payload"])
            self.assertEqual(saved_p["theme"], "dynamic:NET")
            self.assertEqual(saved_p["quote"]["discovery_source"], "dynamic_discovery")


class TestHighScoreRegularEquityIntradaySniper(unittest.TestCase):
    def _base_account(self, now_s: str, *, equity: float = 3400.0, cash: float = 3400.0, quotes=None, positions=None, orders=None):
        return {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "options_centric_mode": True,
            "account_type": "limited_margin",
            "limited_margin": True,
            "complete": True,
            "exposure_complete": True,
            "observed_at": now_s,
            "option_level": "option_level_2",
            "equity": equity,
            "equity_value": sum(float(p.get("market_value") or 0.0) for p in (positions or {}).values()),
            "cash": cash,
            "buying_power": cash,
            "planned_risk": 0.0,
            "options_maximum_loss": 0.0,
            "positions": positions or {},
            "option_positions": {},
            "orders": orders or [],
            "quotes": quotes or {},
        }

    def test_05_high_score_equity_entry_gates_regime_cash_floor_and_sleeve_cap(self) -> None:
        """Admits high-score regular equity ONLY on high score + aligned regime + cash-floor/sleeve/token headroom."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            broker = MagicMock()
            broker.schemas = {"review_equity_order": {}, "place_equity_order": {}}
            broker.call.side_effect = lambda tool, args: (
                {"order_checks": {}} if tool.startswith("review_") else {"order": {"id": "ord-hs-eq-1", "state": "filled"}}
            )
            ctrl = _make_isolated_controller(
                root,
                broker=broker,
                extra_cfg={
                    "cash_floor_usd": 1000.0,
                    "cash_floor_nav_fraction": 0.30,
                    "hard_cash_floor_usd": 1000.0,
                    "hard_cash_floor_nav_fraction": 0.30,
                    "pattern_shape_autonomy_enabled": False,
                },
            )
            base_model_ver = json.loads(BASELINE_MODEL_PATH.read_text(encoding="utf-8"))["version"]
            ctrl.ledger.register_model(base_model_ver, "production", {"walk_forward_mean": 0.035, "walk_forward_signals": 50})
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "candidates": []})

            open_sess = {
                "open": True, "session": now_dt.date().isoformat(),
                "market_hours": "regular_hours", "is_extended": False,
                "mins_since_open": 45.0,
                "mins_to_close": 240.0,
            }
            nvda_quote = {
                "symbol": "NVDA", "bid": 102.40, "ask": 102.50, "last_trade_price": 102.45,
                "adjusted_previous_close": 100.00,
                "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False,
            }
            ctrl.ledger.set("momentum_features", {
                "NVDA": {"observed_at": now_s, "features": [0.045, 0.08, 0.028]},
            })
            phys_bull = {"NVDA": {"fokker_planck_pinn_drift": 0.035, "vwap_deviation": 0.012, "l2_obi": 0.25}}

            # 1) Low posterior (0.64 < 0.72) -> BLOCKED!
            acct = self._base_account(now_s, quotes={"NVDA": nvda_quote})
            with patch("trading_control.service.market_session", return_value=open_sess), \
                 patch.object(ctrl, "_load_physics_and_surrogates", return_value=phys_bull), \
                 patch.object(ctrl, "compute_market_regime", return_value={"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False}), \
                 patch.object(ctrl, "compute_bayesian_kelly_posterior", return_value=0.64), \
                 patch.object(ctrl, "catalyst_score", return_value=(0.80, [])):
                props_low = ctrl.screen_entries(acct)
            self.assertEqual(props_low, [], "Low posterior (<0.72) must be rejected")

            # 2) BEAR_DEFENSIVE without strong idiosyncratic positive catalyst (nlp=0.25 < 0.70) -> BLOCKED!
            with patch("trading_control.service.market_session", return_value=open_sess), \
                 patch.object(ctrl, "_load_physics_and_surrogates", return_value=phys_bull), \
                 patch.object(ctrl, "compute_market_regime", return_value={"regime": "BEAR_DEFENSIVE", "is_bullish": False, "is_bearish": True}), \
                 patch.object(ctrl, "compute_bayesian_kelly_posterior", return_value=0.80), \
                 patch.object(ctrl, "catalyst_score", return_value=(0.25, [])):
                props_bear_nocat = ctrl.screen_entries(acct)
            self.assertEqual(props_bear_nocat, [], "BEAR_DEFENSIVE long equity without strong catalyst must be blocked")

            # 3) Cash floor breach (NAV=$3400 -> cash floor $1020; cash=$1050 leaves only $30 < $75 min) -> BLOCKED!
            acct_low_cash = self._base_account(now_s, equity=3400.0, cash=1050.0, quotes={"NVDA": nvda_quote})
            with patch("trading_control.service.market_session", return_value=open_sess), \
                 patch.object(ctrl, "_load_physics_and_surrogates", return_value=phys_bull), \
                 patch.object(ctrl, "compute_market_regime", return_value={"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False}), \
                 patch.object(ctrl, "compute_bayesian_kelly_posterior", return_value=0.82), \
                 patch.object(ctrl, "catalyst_score", return_value=(0.82, [])):
                props_cash = ctrl.screen_entries(acct_low_cash)
            self.assertEqual(props_cash, [], "Entry breaching max($1000, 30% NAV) cash floor must be blocked")

            # 4) High-score BULL_EXPANSION setup -> ADMITTED, tagged in intraday_sniper_equities, <= 16% NAV!
            with patch("trading_control.service.market_session", return_value=open_sess), \
                 patch.object(ctrl, "_load_physics_and_surrogates", return_value=phys_bull), \
                 patch.object(ctrl, "compute_market_regime", return_value={"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False}), \
                 patch.object(ctrl, "compute_bayesian_kelly_posterior", return_value=0.82), \
                 patch.object(ctrl, "catalyst_score", return_value=(0.82, [])):
                props_ok = ctrl.screen_entries(acct)
            self.assertEqual(len(props_ok), 1)
            self.assertEqual(props_ok[0]["symbol"], "NVDA")
            self.assertEqual(props_ok[0]["strategy"], "high_score_equity_intraday")
            self.assertGreaterEqual(float(props_ok[0]["composite_score"]), 0.75)
            notional = float(props_ok[0]["quantity"]) * float(props_ok[0]["limit_price"])
            self.assertLessEqual(notional, 3400.0 * 0.16 + 0.01)
            sniper_state = ctrl.ledger.get("intraday_sniper_equities") or {}
            self.assertIn("NVDA", sniper_state)

            # 5) BEAR_DEFENSIVE regime caps high-score equity sleeve at 1 position (blocks 2nd slot when NVDA held),
            #    while permitting 1st slot WITH strong idiosyncratic positive catalyst (nlp=0.82, r1=+2.45%, fp_drift=+0.035) on AMZN!
            amzn_quote = {
                "symbol": "AMZN", "bid": 153.60, "ask": 153.70, "last_trade_price": 153.65,
                "adjusted_previous_close": 150.00,
                "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False,
            }
            ctrl.ledger.set("momentum_features", {"AMZN": {"observed_at": now_s, "features": [0.04, 0.07, 0.026]}})
            acct_b_full = self._base_account(
                now_s,
                quotes={"AMZN": amzn_quote},
                positions={"NVDA": {"quantity": 2, "sellable": 2, "average_cost": 102.45, "market_value": 204.90}},
            )
            with patch("trading_control.service.market_session", return_value=open_sess), \
                 patch.object(ctrl, "_load_physics_and_surrogates", return_value={"AMZN": {"fokker_planck_pinn_drift": 0.035}}), \
                 patch.object(ctrl, "compute_market_regime", return_value={"regime": "BEAR_DEFENSIVE", "is_bullish": False, "is_bearish": True}), \
                 patch.object(ctrl, "compute_bayesian_kelly_posterior", return_value=0.82), \
                 patch.object(ctrl, "catalyst_score", return_value=(0.82, [])):
                props_bear_cap = ctrl.screen_entries(acct_b_full)
            self.assertEqual(props_bear_cap, [], "BEAR_DEFENSIVE must cap intraday sniper equities to 1 position")

            ctrl.ledger.set("intraday_sniper_equities", {})
            acct_b = self._base_account(
                now_s,
                quotes={"AMZN": amzn_quote},
                positions={},
            )
            with patch("trading_control.service.market_session", return_value=open_sess), \
                 patch.object(ctrl, "_load_physics_and_surrogates", return_value={"AMZN": {"fokker_planck_pinn_drift": 0.035}}), \
                 patch.object(ctrl, "compute_market_regime", return_value={"regime": "BEAR_DEFENSIVE", "is_bullish": False, "is_bearish": True}), \
                 patch.object(ctrl, "compute_bayesian_kelly_posterior", return_value=0.82), \
                 patch.object(ctrl, "catalyst_score", return_value=(0.82, [])):
                props_bear_cat = ctrl.screen_entries(acct_b)
            self.assertEqual(len(props_bear_cat), 1)
            self.assertEqual(props_bear_cat[0]["symbol"], "AMZN")
            self.assertEqual(props_bear_cat[0]["strategy"], "high_score_equity_intraday")

            # 6) RiskManager direct defense-in-depth rejects 3rd position & sleeve cap breach & cash floor breach
            ctrl.ledger.set("intraday_sniper_equities", {
                "NVDA": {"symbol": "NVDA", "entry_ts": now_s, "session": now_dt.date().isoformat(), "entry_price": 102.45},
                "AMZN": {"symbol": "AMZN", "entry_ts": now_s, "session": now_dt.date().isoformat(), "entry_price": 153.65},
            })
            rm = RiskManager(ctrl.config, ctrl.ledger)
            bad_intent = OrderIntent(
                ref_id="ref-3rd-sniper", account_number="YOUR_RH_ACCOUNT_ID", asset="equity", symbol="MSFT",
                side="buy", quantity=1, limit_price=100.0, effect="open",
                strategy_id="high_score_equity_intraday", model_version=base_model_ver,
                theme="cloud_megacap", expected_net_profit=3.0, stop_price=98.20, planned_loss=1.80,
                expires_at=(now_dt + timedelta(minutes=5)).isoformat(),
                quote={**amzn_quote, "symbol": "MSFT", "bid": 99.95, "ask": 100.00},
            )
            acct_2pos = self._base_account(
                now_s,
                positions={
                    "NVDA": {"quantity": 2, "sellable": 2, "average_cost": 102.45, "market_value": 204.90},
                    "AMZN": {"quantity": 1, "sellable": 1, "average_cost": 153.65, "market_value": 153.65},
                },
            )
            dec_max = rm.evaluate(bad_intent, acct_2pos)
            self.assertFalse(dec_max.allowed)
            self.assertIn("max positions", dec_max.reason.lower())

    def test_06_anti_unwind_shield_and_same_day_daily_tp_ratchet_and_early_close_eod_lock(self) -> None:
        """Sniper equity survives accelerated_two_wave unwind while legacy equity unwinds, and locks daily profit via TP, ratchet, stop, and EOD lock (incl. 13:00 early close)."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            q_live = {}

            def _bcall(tool, args):
                if tool == "get_equity_quotes":
                    syms = args.get("symbols") or []
                    return {"results": [
                        {
                            "quote": {
                                "symbol": s,
                                "bid_price": str(q_live[s]["bid"]),
                                "ask_price": str(q_live[s]["ask"]),
                                "last_trade_price": str(q_live[s]["bid"]),
                                "venue_bid_time": now_s,
                                "venue_ask_time": now_s,
                                "updated_at": now_s,
                                "state": "active",
                                "has_traded": True,
                            }
                        }
                        for s in syms if s in q_live
                    ]}
                if tool.startswith("review_"):
                    return {"order_checks": {}}
                if tool == "place_equity_order":
                    return {"order": {"id": f"ord-sell-{args.get('symbol')}", "state": "filled"}}
                return {}

            broker = MagicMock()
            broker.schemas = {"get_equity_quotes": {}, "review_equity_order": {}, "place_equity_order": {}}
            broker.call.side_effect = _bcall
            ctrl = _make_isolated_controller(
                root,
                broker=broker,
                extra_cfg={
                    "equity_unwind_mode": "accelerated_two_wave",
                    "high_score_equity_step_runner_enabled": False,
                    "high_score_equity_breakeven_mfe_pct": 0.65,
                    "high_score_equity_eod_lock_window_minutes": 35.0,
                },
            )
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set("intraday_sniper_equities", {
                "NVDA": {
                    "symbol": "NVDA", "entry_ts": now_s, "session": now_dt.date().isoformat(),
                    "entry_price": 100.00, "stop_price": 98.20, "target_price": 102.50,
                }
            })

            # 1) Anti-unwind shield: VZ (legacy) unwinds via Wave 1; NVDA (intraday sniper, flat at $100.20) MUST NOT unwind!
            q_live["VZ"] = {"symbol": "VZ", "bid": 40.00, "ask": 40.04, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False}
            q_live["NVDA"] = {"symbol": "NVDA", "bid": 100.20, "ask": 100.24, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False}
            acct_mix = {
                "account_number": "YOUR_RH_ACCOUNT_ID", "options_centric_mode": True, "enforce_equity_unwind": True,
                "account_type": "limited_margin", "limited_margin": True,
                "complete": True, "exposure_complete": True, "observed_at": now_s,
                "equity": 3400.0, "cash": 2900.0, "buying_power": 2900.0,
                "positions": {
                    "VZ": {"quantity": 5.0, "sellable": 5.0, "average_cost": 40.00, "market_value": 200.00},
                    "NVDA": {"quantity": 2.0, "sellable": 2.0, "average_cost": 100.00, "market_value": 200.40},
                },
                "option_positions": {}, "orders": [],
                "quotes": dict(q_live),
            }
            sess_mid = {
                "open": True, "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                "session": now_dt.date().isoformat(), "mins_since_open": 90.0, "mins_to_close": 240.0,
            }
            props_shield = ctrl.monitor_protection(acct_mix, quotes=dict(q_live), session=sess_mid)
            self.assertEqual([p["symbol"] for p in props_shield], ["VZ"])
            self.assertEqual(props_shield[0]["reason"], "unwind_wave1_maker")

            # 2) Tight intraday trailing profit ratchet (+1.2% peak -> locks >= +0.5% floor = $100.50 -> exits green on pullback!)
            acct_nvda = {
                **acct_mix,
                "positions": {"NVDA": {"quantity": 2.0, "sellable": 2.0, "average_cost": 100.00, "market_value": 202.60}},
            }
            q_live["NVDA"] = {"symbol": "NVDA", "bid": 101.30, "ask": 101.34, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False}
            props_peak = ctrl.monitor_protection(acct_nvda, quotes={"NVDA": q_live["NVDA"]}, session=sess_mid)
            self.assertEqual(props_peak, [])
            prot_after_peak = (ctrl.ledger.get("protection") or {}).get("NVDA") or {}
            self.assertGreaterEqual(float(prot_after_peak["stop"]), 100.50)

            q_live["NVDA"] = {"symbol": "NVDA", "bid": 100.50, "ask": 100.54, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False}
            props_ratchet = ctrl.monitor_protection(acct_nvda, quotes={"NVDA": q_live["NVDA"]}, session=sess_mid)
            self.assertEqual(len(props_ratchet), 1)
            self.assertEqual(props_ratchet[0]["symbol"], "NVDA")
            self.assertGreaterEqual(float(props_ratchet[0]["limit_price"]), 100.50)
            self.assertNotIn("NVDA", ctrl.ledger.get("intraday_sniper_equities") or {})

            # 3) Rapid Intraday TP (+2.5% -> $102.50)
            ctrl.ledger.set("intraday_sniper_equities", {
                "NVDA": {"symbol": "NVDA", "entry_ts": now_s, "session": now_dt.date().isoformat(), "entry_price": 100.00}
            })
            ctrl.ledger.set("protection", {})
            q_live["NVDA"] = {"symbol": "NVDA", "bid": 102.55, "ask": 102.59, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False}
            props_tp = ctrl.monitor_protection(acct_nvda, quotes={"NVDA": q_live["NVDA"]}, session=sess_mid)
            self.assertEqual(len(props_tp), 1)
            self.assertEqual(props_tp[0]["reason"], "target")
            self.assertGreaterEqual(float(props_tp[0]["limit_price"]), 102.50)

            # 4) Daily Pre-Close Profit Lock on 13:00 ET early-close day (Black Friday 2026-11-27 at 12:35 ET = 17:35 UTC!)
            bf_now_s = "2026-11-27T17:35:00+00:00"
            sess_early = {
                "open": True, "is_open": True, "is_extended": False, "market_hours": "regular_hours",
                "session": "2026-11-27", "now": bf_now_s,
                "open_time": "2026-11-27T14:30:00+00:00",
                # Pass 16:00 ET to prove early-close calendar clamps to 13:00 ET (25m left <= 35m window)!
                "close": "2026-11-27T21:00:00+00:00",
            }
            ctrl.ledger.set("intraday_sniper_equities", {
                "NVDA": {"symbol": "NVDA", "entry_ts": "2026-11-27T15:00:00+00:00", "session": "2026-11-27", "entry_price": 100.00}
            })
            ctrl.ledger.set("protection", {})
            # +0.30% (< +0.60%) triggers pre_weekend_sniper_flatten on Black Friday when enabled,
            # and does NOT trigger daily_eod_profit_lock when pre_weekend_flatten_stranded_sniper_equities is disabled
            q_live["NVDA"] = {"symbol": "NVDA", "bid": 100.30, "ask": 100.34, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False}
            ctrl.config["pre_weekend_flatten_stranded_sniper_equities"] = False
            props_eod_low = ctrl.monitor_protection(acct_nvda, quotes={"NVDA": q_live["NVDA"]}, session=sess_early)
            self.assertEqual(props_eod_low, [])
            ctrl.config["pre_weekend_flatten_stranded_sniper_equities"] = True
            props_pre_wknd = ctrl.monitor_protection(acct_nvda, quotes={"NVDA": q_live["NVDA"]}, session=sess_early)
            self.assertEqual(len(props_pre_wknd), 1)
            self.assertEqual(props_pre_wknd[0]["reason"], "pre_weekend_sniper_flatten")
            # Re-seed intraday sniper equity for the +0.75% daily_eod_profit_lock check
            ctrl.ledger.set("intraday_sniper_equities", {
                "NVDA": {"symbol": "NVDA", "entry_ts": "2026-11-27T15:00:00+00:00", "session": "2026-11-27", "entry_price": 100.00}
            })
            ctrl.ledger.set("protection", {})

            # +0.75% (>= +0.60%) at 12:35 ET on early-close day -> TRIGGERS daily_eod_profit_lock!
            q_live["NVDA"] = {"symbol": "NVDA", "bid": 100.75, "ask": 100.79, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False}
            props_eod_lock = ctrl.monitor_protection(acct_nvda, quotes={"NVDA": q_live["NVDA"]}, session=sess_early)
            self.assertEqual(len(props_eod_lock), 1)
            self.assertEqual(props_eod_lock[0]["reason"], "daily_eod_profit_lock")
            self.assertGreaterEqual(float(props_eod_lock[0]["limit_price"]), 100.75)

            # 5) Strict -1.8% stop loss on sniper equity
            ctrl.ledger.set("intraday_sniper_equities", {
                "NVDA": {"symbol": "NVDA", "entry_ts": now_s, "session": now_dt.date().isoformat(), "entry_price": 100.00}
            })
            ctrl.ledger.set("protection", {})
            q_live["NVDA"] = {"symbol": "NVDA", "bid": 98.15, "ask": 98.19, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False}
            props_sl = ctrl.monitor_protection(acct_nvda, quotes={"NVDA": q_live["NVDA"]}, session=sess_mid)
            self.assertEqual(len(props_sl), 1)
            self.assertEqual(props_sl[0]["reason"], "stop")

            # 6) Second trailing profit ratchet tier (+2.0% peak -> locks >= +1.2% floor = $101.20 -> exits green!)
            ctrl.ledger.set("intraday_sniper_equities", {
                "NVDA": {"symbol": "NVDA", "entry_ts": now_s, "session": now_dt.date().isoformat(), "entry_price": 100.00}
            })
            ctrl.ledger.set("protection", {})
            q_live["NVDA"] = {"symbol": "NVDA", "bid": 102.10, "ask": 102.14, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False}
            props_pk2 = ctrl.monitor_protection(acct_nvda, quotes={"NVDA": q_live["NVDA"]}, session=sess_mid)
            self.assertEqual(props_pk2, [])
            prot_pk2 = (ctrl.ledger.get("protection") or {}).get("NVDA") or {}
            self.assertGreaterEqual(float(prot_pk2["stop"]), 101.20)
            q_live["NVDA"] = {"symbol": "NVDA", "bid": 101.18, "ask": 101.22, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False}
            props_r2 = ctrl.monitor_protection(acct_nvda, quotes={"NVDA": q_live["NVDA"]}, session=sess_mid)
            self.assertEqual(len(props_r2), 1)
            self.assertGreaterEqual(float(props_r2[0]["limit_price"]), 101.18)

    def test_07_finra_4210_token_scarcity_blocks_high_score_equity_and_options_take_priority(self) -> None:
        """High-score equity sniper requires FINRA 4210 abundant intraday tokens and yields priority to ready options."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            broker = MagicMock()
            broker.schemas = {"review_equity_order": {}, "place_equity_order": {}}
            broker.call.side_effect = lambda tool, args: (
                {"order_checks": {}} if tool.startswith("review_") else {"order": {"id": "ord-eq", "state": "filled"}}
            )
            ctrl = _make_isolated_controller(
                root,
                broker=broker,
                extra_cfg={
                    "cash_floor_usd": 1000.0,
                    "cash_floor_nav_fraction": 0.30,
                    "hard_cash_floor_usd": 1000.0,
                    "hard_cash_floor_nav_fraction": 0.30,
                    "pattern_shape_autonomy_enabled": False,
                },
            )
            base_model_ver = json.loads(BASELINE_MODEL_PATH.read_text(encoding="utf-8"))["version"]
            ctrl.ledger.register_model(base_model_ver, "production", {"walk_forward_mean": 0.035, "walk_forward_signals": 50})
            ctrl.ledger.set("option_discovery", {"observed_at": now_s, "candidates": []})
            nvda_quote = {
                "symbol": "NVDA", "bid": 102.40, "ask": 102.50, "last_trade_price": 102.45,
                "adjusted_previous_close": 100.00,
                "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False,
            }
            ctrl.ledger.set("momentum_features", {"NVDA": {"observed_at": now_s, "features": [0.045, 0.08, 0.028]}})
            open_sess = {
                "open": True, "session": now_dt.date().isoformat(),
                "market_hours": "regular_hours", "is_extended": False,
                "mins_since_open": 45.0, "mins_to_close": 240.0,
            }
            # Equity below FINRA 4210 $2,000 floor -> BLOCKED!
            acct_low_eq = self._base_account(now_s, equity=1950.0, cash=1950.0, quotes={"NVDA": nvda_quote})
            with patch("trading_control.service.market_session", return_value=open_sess), \
                 patch.object(ctrl, "_load_physics_and_surrogates", return_value={"NVDA": {"fokker_planck_pinn_drift": 0.035}}), \
                 patch.object(ctrl, "compute_market_regime", return_value={"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False}), \
                 patch.object(ctrl, "compute_bayesian_kelly_posterior", return_value=0.84), \
                 patch.object(ctrl, "catalyst_score", return_value=(0.85, [])):
                props_low_eq = ctrl.screen_entries(acct_low_eq)
            self.assertEqual(props_low_eq, [], "Equity below FINRA 4210 $2,000 baseline must block intraday sniper equity")

            # Scarce intraday tokens (discretionary_tokens_remaining == 1) -> BLOCKED!
            acct_ok_eq = self._base_account(now_s, equity=3400.0, cash=3400.0, quotes={"NVDA": nvda_quote})
            with patch("trading_control.service.market_session", return_value=open_sess), \
                 patch("trading_control.pdt_and_settlement.PDTGovernor.get_token_status", return_value={"discretionary_tokens_remaining": 1, "intraday_equity_ok": True}), \
                 patch.object(ctrl, "_load_physics_and_surrogates", return_value={"NVDA": {"fokker_planck_pinn_drift": 0.035}}), \
                 patch.object(ctrl, "compute_market_regime", return_value={"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False}), \
                 patch.object(ctrl, "compute_bayesian_kelly_posterior", return_value=0.84), \
                 patch.object(ctrl, "catalyst_score", return_value=(0.85, [])):
                props_scarce = ctrl.screen_entries(acct_ok_eq)
            self.assertEqual(props_scarce, [], "Scarce FINRA 4210 intraday tokens must block new intraday sniper equity")

            # Live raw_q previous_close_price defense-in-depth exhaustion check (even if candidate omitted option_intraday_chg_pct)
            # Tightened live caps: 0.30 afternoon, 0.40 early morning (< 11:00 ET)
            self.assertTrue(
                ctrl._check_option_intraday_exhaustion(
                    {"symbol": "WULF"}, ask_px=2.01, raw_q={"previous_close_price": "1.28"}, net_nlp=0.10, mins_since_open=233.0
                )
            )
            self.assertTrue(
                ctrl._check_option_intraday_exhaustion(
                    {"symbol": "MARA"}, ask_px=0.90, raw_q={"previous_close_price": "0.69"}, net_nlp=0.10, mins_since_open=233.0
                )
            )
            self.assertFalse(
                ctrl._check_option_intraday_exhaustion(
                    {"symbol": "MARA"}, ask_px=0.86, raw_q={"previous_close_price": "0.69"}, net_nlp=0.10, mins_since_open=233.0
                )
            )
            # Early morning (< 11:00 ET, mins_since_open=40): +35% allowed under 0.40 early cap, +45% blocked
            self.assertFalse(
                ctrl._check_option_intraday_exhaustion(
                    {"symbol": "MARA"}, ask_px=1.35, raw_q={"previous_close_price": "1.00"}, net_nlp=0.10, mins_since_open=40.0
                )
            )
            self.assertTrue(
                ctrl._check_option_intraday_exhaustion(
                    {"symbol": "MARA"}, ask_px=1.45, raw_q={"previous_close_price": "1.00"}, net_nlp=0.10, mins_since_open=40.0
                )
            )

    def test_08_recirculation_trim_shields_active_intraday_sniper_equities(self) -> None:
        """_propose_recirculation_trim must NEVER trim active intraday sniper equities (even >30m old and up >=+0.8%)."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            buy_40m_ago = (now_dt - timedelta(minutes=40)).isoformat()
            broker = MagicMock()
            broker.schemas = {"review_equity_order": {}, "place_equity_order": {}}
            broker.call.side_effect = lambda tool, args: (
                {"order_checks": {}} if tool.startswith("review_") else {"order": {"id": "ord-recirc-1", "state": "filled"}}
            )
            ctrl = _make_isolated_controller(
                root,
                broker=broker,
                extra_cfg={
                    "cash_floor_usd": 1000.0,
                    "cash_floor_nav_fraction": 0.30,
                    "hard_cash_floor_usd": 1000.0,
                    "hard_cash_floor_nav_fraction": 0.30,
                    "pattern_shape_autonomy_enabled": False,
                },
            )
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            # AMZN is NOT in core_keep; opened 40m ago (past 30m buy cooldown) and up +1.5%
            ctrl.ledger.set("intraday_sniper_equities", {
                "AMZN": {"symbol": "AMZN", "entry_ts": buy_40m_ago, "session": now_dt.date().isoformat(), "entry_price": 150.00}
            })
            sess = {"open": True, "session": now_dt.date().isoformat(), "market_hours": "regular_hours", "is_extended": False}
            amzn_q = {"symbol": "AMZN", "bid": 152.25, "ask": 152.30, "last_trade_price": 152.28, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False}
            acct_sniper_only = self._base_account(
                now_s,
                equity=3400.0,
                cash=1100.0,
                quotes={"AMZN": amzn_q},
                positions={"AMZN": {"quantity": 2.0, "sellable": 2.0, "average_cost": 150.00, "market_value": 304.50}},
                orders=[{"symbol": "AMZN", "side": "buy", "state": "filled", "created_at": buy_40m_ago, "last_transaction_at": buy_40m_ago}],
            )
            recirc_none = ctrl._propose_recirculation_trim(
                acct_sniper_only, 120.0, "SLV", 0.85, sess, "regular_hours", False,
                for_option=True, dynamic_scale=1.25,
            )
            self.assertIsNone(recirc_none, "Active intraday sniper equity AMZN must be shielded from recirculation trims")

            # Also verify position-flag is_intraday_sniper shields even if ledger map were empty
            ctrl.ledger.set("intraday_sniper_equities", {})
            acct_flagged = self._base_account(
                now_s,
                equity=3400.0,
                cash=1100.0,
                quotes={"AMZN": amzn_q},
                positions={"AMZN": {"quantity": 2.0, "sellable": 2.0, "average_cost": 150.00, "market_value": 304.50, "is_intraday_sniper": True}},
            )
            recirc_flagged = ctrl._propose_recirculation_trim(
                acct_flagged, 120.0, "SLV", 0.85, sess, "regular_hours", False,
                for_option=True, dynamic_scale=1.25,
            )
            self.assertIsNone(recirc_flagged, "Position tagged is_intraday_sniper must be shielded from recirculation trims")

    def test_09_abtp_calibration_refreshes_legacy_dict_and_15m_cadence(self) -> None:
        """Legacy calibration dicts missing abtp_tightness_factor and 15m mid-session cadence both trigger refresh cleanly."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            ctrl = _make_isolated_controller(root, extra_cfg={"force_abtp_cal_refresh_in_tests": True, "abtp_calibration_refresh_seconds": 900.0})
            mem_db = root / "database" / "trading_memory.db"
            mem_db.parent.mkdir(parents=True, exist_ok=True)
            mem_db.write_bytes(b"")

            # Seed a legacy option_sim_calibration dict WITHOUT abtp_tightness_factor
            ctrl.ledger.set("option_sim_calibration", {"sample_count": 12, "weights": {"intercept": 0.0}})
            calls = []

            def _fake_refresh(path, ledger=None):
                calls.append(len(calls) + 1)
                new_cal = {
                    "sample_count": 12,
                    "abtp_tightness_factor": 0.78 if len(calls) == 1 else 0.72,
                    "mfe_profit_capture_ratio": 0.40,
                    "mfe_giveback_events": 3 + len(calls),
                }
                if ledger is not None:
                    ledger.set("option_sim_calibration", new_cal)
                return new_cal

            with patch("trading_control.option_sim_tracker.refresh_and_persist_sim_calibration", side_effect=_fake_refresh):
                # 1) Legacy dict missing abtp_tightness_factor -> immediate refresh to 0.78
                on1, tf1 = ctrl._resolve_abtp_tightness_factor(allow_refresh=True)
                self.assertTrue(on1)
                self.assertAlmostEqual(tf1, 0.78, places=4)
                self.assertEqual(len(calls), 1)

                # 2) Immediate second call within 15m -> throttled (no redundant DB scan)
                on2, tf2 = ctrl._resolve_abtp_tightness_factor(allow_refresh=True)
                self.assertTrue(on2)
                self.assertAlmostEqual(tf2, 0.78, places=4)
                self.assertEqual(len(calls), 1)

                # 3) After 15m elapsed -> refreshes mid-session to capture open-but-faded givebacks (0.72)
                ctrl._last_abtp_cal_refresh_mono -= 905.0
                on3, tf3 = ctrl._resolve_abtp_tightness_factor(allow_refresh=True)
                self.assertTrue(on3)
                self.assertAlmostEqual(tf3, 0.72, places=4)
                self.assertEqual(len(calls), 2)

            # 4) Richer fitted weights (sample_count=16) must NEVER be clobbered by a 0-sample DB fallback
            fitted_16 = {"sample_count": 16, "weights": {"intercept": -1.5, "gpu_pathwise_ev": 0.92}}
            ctrl.ledger.set("option_sim_calibration", fitted_16)
            ctrl._last_abtp_cal_refresh_mono = None
            with patch(
                "trading_control.option_sim_tracker.refresh_and_persist_sim_calibration",
                return_value={"sample_count": 0, "weights": {"intercept": 0.0}, "abtp_tightness_factor": 1.0, "mfe_evaluated_trades": 0},
            ):
                safe_cal = ctrl._refresh_option_sim_calibration_safe(mem_db, existing_cal=fitted_16)
            self.assertEqual(int(safe_cal["sample_count"]), 16)
            self.assertAlmostEqual(float(safe_cal["weights"]["gpu_pathwise_ev"]), 0.92, places=4)
            self.assertEqual(int((ctrl.ledger.get("option_sim_calibration") or {})["sample_count"]), 16)

    def test_10_intraday_equity_score_consumes_universe_worker_scanner_tags_and_sources(self) -> None:
        """compute_intraday_equity_max_profit_score applies disc_bonus on universe_worker scanner_tags/live_scanner_tags/sources/unusual_options."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            ctrl = _make_isolated_controller(root)
            q = {"symbol": "AMD", "bid": 152.00, "ask": 152.10, "last_trade_price": 152.05, "adjusted_previous_close": 149.00}
            reg = {"regime": "NEUTRAL_ROTATION", "is_bullish": False, "is_bearish": False}
            phys = {"fokker_planck_pinn_drift": 0.02}

            base_sc, base_meta = ctrl.compute_intraday_equity_max_profit_score(
                "AMD", 0.75, [0.02, 0.04, 0.025], q, physics=phys, net_nlp=0.10, market_regime=reg, discovery_item=None
            )
            # Real universe_worker shape: scanner is numeric columns dict, tags live in scanner_tags / live_scanner_tags / sources / unusual_options
            uw_item_tags = {
                "symbol": "AMD",
                "scanner": {"Last": 152.05, "% Change": 2.05},
                "scanner_tags": ["positive_movers"],
                "live_scanner_tags": ["unusual_volume"],
                "sources": ["positive_movers"],
                "unusual_options": False,
            }
            tag_sc, tag_meta = ctrl.compute_intraday_equity_max_profit_score(
                "AMD", 0.75, [0.02, 0.04, 0.025], q, physics=phys, net_nlp=0.10, market_regime=reg, discovery_item=uw_item_tags
            )
            self.assertGreater(tag_meta["catalyst_quant_score"], base_meta["catalyst_quant_score"] + 0.10)
            self.assertGreater(tag_sc, base_sc)

            uw_item_uo = {
                "symbol": "AMD",
                "scanner": {"Last": 152.05},
                "scanner_tags": [],
                "live_scanner_tags": [],
                "sources": [],
                "unusual_options": True,
            }
            uo_sc, uo_meta = ctrl.compute_intraday_equity_max_profit_score(
                "AMD", 0.75, [0.02, 0.04, 0.025], q, physics=phys, net_nlp=0.10, market_regime=reg, discovery_item=uw_item_uo
            )
            self.assertGreater(uo_meta["catalyst_quant_score"], base_meta["catalyst_quant_score"] + 0.10)
            self.assertGreater(uo_sc, base_sc)

    def test_11_equity_sniper_09pct_ratchet_locks_bip_peak_profit(self) -> None:
        """Intraday sniper equity peaking +1.07% (>= +0.9% tier, e.g. BIP $44.88 -> $45.36) locks >= +0.35% profit
        on pullback instead of bleeding 5 hours to a stop loss."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            now_dt = datetime.now(timezone.utc)
            now_s = now_dt.isoformat()
            broker = MagicMock()
            broker.schemas = {"review_equity_order": {}, "place_equity_order": {}}
            broker.call.side_effect = lambda tool, args: (
                {"order_checks": {}} if tool.startswith("review_") else {"order": {"id": "ord-bip-ratchet", "state": "filled"}}
            )
            ctrl = _make_isolated_controller(
                root,
                broker=broker,
                extra_cfg={
                    "high_score_equity_step_runner_enabled": False,
                    "high_score_equity_breakeven_mfe_pct": 0.65,
                },
            )
            ctrl.catalyst_score = lambda _s, *a, **kw: (0.0, None)
            ctrl.ledger.set("intraday_sniper_equities", {
                "BIP": {
                    "symbol": "BIP",
                    "entry_ts": (now_dt - timedelta(minutes=45)).isoformat(),
                    "session": now_dt.date().isoformat(),
                    "entry_price": 44.88,
                }
            })
            # Peak $45.36 (+1.07% >= +0.90%) already recorded in protection map; now pulls back to $45.08 (+0.45%)
            ctrl.ledger.set("protection", {
                "BIP": {
                    "symbol": "BIP",
                    "high": 45.36,
                    "stop": 44.07,
                    "target": 46.00,
                    "trail_fraction": 0.018,
                    "updated_at": now_s,
                }
            })
            bip_q = {
                "symbol": "BIP", "bid": 45.08, "ask": 45.12, "last_trade_price": 45.10,
                "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False,
            }
            ctrl.quotes = lambda syms: {"BIP": bip_q}
            acct = self._base_account(
                now_s,
                equity=3390.0,
                cash=2600.0,
                quotes={"BIP": bip_q},
                positions={"BIP": {"quantity": 6.0, "sellable": 6.0, "average_cost": 44.88, "market_value": 270.60}},
            )
            sess = {
                "open": True, "session": now_dt.date().isoformat(),
                "market_hours": "regular_hours", "is_extended": False,
                "open_time": (now_dt - timedelta(hours=2)).isoformat(),
                "close": (now_dt + timedelta(hours=3)).isoformat(),
            }
            with patch("trading_control.service.market_session", return_value=sess), \
                 patch.object(ctrl, "_load_physics_and_surrogates", return_value={}):
                props = ctrl.monitor_protection(acct)
            self.assertEqual(len(props), 1, f"BIP pullback from +1.07% peak to $45.08 must lock green profit; got {props}")
            self.assertEqual(props[0]["symbol"], "BIP")
            self.assertGreater(float(props[0]["limit_price"]), 44.88, "Ratchet exit must lock profit strictly above $44.88 cost")


if __name__ == "__main__":
    unittest.main()
