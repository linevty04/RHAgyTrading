"""Verification Suite for Always-Be-Taking-Profit (ABTP) Adaptive Exit, Rollover Protection,
Intraday Max-Profit Scoring, and Self-Adjusting Profit-Capture Calibration.

Covers:
1. `positive_edge_runner` momentum (`pop_vel >= -0.05`) & dollar-edge hurdle (`max($1.50, 1.0% outlay) / tightness`).
2. All-day intraday peak-rollover harvester (`abtp_intraday_peak_harvest`) alongside preserved
   `morning_opt_spike_harvest` (09:35-10:15 ET), T+0 FINRA 4210 floor, wide-spread anti-spoof guard,
   storm acceleration shield, and shadow/negative-Brier CI invariance.
3. `intraday_max_profit_score` in `[0.0, 1.0]` combining TP/CI q90 capture, POP exhaustion,
   IV/vega capture, and pre-close time-decay pressure, plus `intraday_max_profit_lock` trigger.
4. Self-adjusting fail-to-take-profit calibration (`compute_abtp_profit_capture_calibration` &
   `refresh_and_persist_sim_calibration`) across closed AND open-but-faded anchors (last 15 with MFE >= 8%),
   tightening `[0.65, 1.00]` and relaxing back toward `1.00` as capture improves.
5. Exact 2026-11-24 live replays of `MARA 12/11 $5.5P x3` ($0.69 -> $0.81 peak -> rollover) and
   `IREN 12/18 $14P x1` ($2.53 -> $2.77/$2.82 peak -> rollover) proving clean green profit capture.

Runs offline/mocked with 0 warnings under `python -W always` in `.venv-control` and `.venv-ci`.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from trading_control.ledger import Ledger
from trading_control.option_sim_tracker import (
    close_option_anchor,
    compute_abtp_profit_capture_calibration,
    ensure_option_sim_tables,
    evaluate_held_option_sim_vs_reality,
    record_pretrade_option_anchor,
    refresh_and_persist_sim_calibration,
)


class TestABTPSimHarvester(unittest.TestCase):
    # =========================================================================
    # 1. positive_edge_runner Momentum & Dollar-Edge Hurdle Fix
    # =========================================================================

    def test_01_positive_edge_runner_requires_non_collapsing_pop_vel_and_real_dollar_edge(self) -> None:
        now_dt = datetime(2026, 11, 24, 16, 22, 0, tzinfo=timezone.utc)
        entry_dt = datetime(2026, 11, 24, 15, 3, 0, tzinfo=timezone.utc)
        mara_anchor = {
            "anchor_id": "anc-mara-runner",
            "entry_ts": entry_dt.isoformat(),
            "entry_spot": 5.225,
            "entry_iv": 1.20,
            "entry_delta": -0.513,
            "entry_mu_eff": -0.064,
            "dte_at_entry": 17.0,
            "pre_gpu_mc_pop": 0.462,
        }

        # (a) Sub-$1.50 edge ($0.30..$1.00 on $0.69 MARA) MUST NOT stay positive_edge_runner even with flat pop_vel
        ev_thin = evaluate_held_option_sim_vs_reality(
            contract_id="cid-mara-thin",
            symbol="MARA",
            option_type="put",
            strike=5.5,
            dte_days=17.0,
            entry_premium=0.69,
            quantity=3,
            bid=0.77,
            ask=0.78,
            spot=5.07,
            iv=1.21,
            delta=-0.565,
            peak_mark=0.78,
            anchor=mara_anchor,
            gpu_research={
                "spot": 5.07,
                "gpu_ref_spot": 5.07,
                "gpu_ref_bid": 0.77,
                "gpu_ref_ask": 0.78,
                "gpu_mc_price": 0.778,
                "gpu_mc_pop": 0.59,
                "gpu_pathwise_ev": 0.80,
                "gpu_stopped_cvar99": -18.0,
            },
            now_dt=now_dt,
            is_overnight_exempt=False,
            macro_regime="BEAR_DEFENSIVE",
            t0_min_bid_pnl_frac=0.10,
            t0_min_profit_usd=12.0,
        )
        self.assertAlmostEqual(ev_thin["runner_edge_hurdle_usd"], 1.50, places=2)
        self.assertLess(ev_thin["continuation_edge_usd"], 1.50)
        self.assertFalse(ev_thin["positive_edge_runner"])
        self.assertNotEqual(ev_thin["recommended_action"], "sim_runner_extension")

        # (b) Collapsing pop_vel (-0.45/hr) MUST disable positive_edge_runner EVEN WHEN edge > $2.53 hurdle!
        iren_anchor = {
            "anchor_id": "anc-iren-runner",
            "entry_ts": "2026-11-24T15:25:56+00:00",
            "entry_spot": 12.705,
            "entry_iv": 1.345,
            "entry_delta": -0.537,
            "entry_mu_eff": -0.07,
            "dte_at_entry": 24.0,
            "pre_gpu_mc_pop": 0.466,
        }
        traj_collapsing = [
            {
                "observed_at": (now_dt - timedelta(minutes=8)).isoformat(),
                "directional_z": 1.06,
                "live_pop": 0.620,
                "live_pathwise_ev": 8.0,
            }
        ]
        ev_collapsing = evaluate_held_option_sim_vs_reality(
            contract_id="cid-iren-collapse",
            symbol="IREN",
            option_type="put",
            strike=14.0,
            dte_days=24.0,
            entry_premium=2.53,
            quantity=1,
            bid=2.73,
            ask=2.78,
            spot=12.35,
            iv=1.36,
            delta=-0.565,
            peak_mark=2.76,  # small pullback < 4% so we specifically isolate runner gate
            anchor=iren_anchor,
            recent_trajectory=traj_collapsing,
            gpu_research={
                "spot": 12.35,
                "gpu_ref_spot": 12.35,
                "gpu_ref_bid": 2.73,
                "gpu_ref_ask": 2.78,
                "gpu_mc_price": 2.83,
                "gpu_mc_pop": 0.54,
                "gpu_pathwise_ev": 6.50,
                "gpu_stopped_cvar99": -45.0,
            },
            now_dt=now_dt,
            is_overnight_exempt=False,
            macro_regime="BEAR_DEFENSIVE",
            t0_min_bid_pnl_frac=0.10,
            t0_min_profit_usd=12.0,
        )
        self.assertAlmostEqual(ev_collapsing["runner_edge_hurdle_usd"], 2.53, places=2)
        self.assertGreater(ev_collapsing["continuation_edge_usd"], 2.53)
        self.assertLess(ev_collapsing["pop_velocity_per_hr"], -0.05)
        self.assertFalse(ev_collapsing["positive_edge_runner"])
        self.assertNotEqual(ev_collapsing["recommended_action"], "sim_runner_extension")

        # (c) Same IREN setup with healthy non-collapsing pop_vel (+0.15/hr) -> activates positive_edge_runner!
        traj_healthy = [
            {
                "observed_at": (now_dt - timedelta(minutes=10)).isoformat(),
                "directional_z": 0.75,
                "live_pop": 0.510,
                "live_pathwise_ev": 4.0,
            }
        ]
        ev_healthy = evaluate_held_option_sim_vs_reality(
            contract_id="cid-iren-healthy",
            symbol="IREN",
            option_type="put",
            strike=14.0,
            dte_days=24.0,
            entry_premium=2.53,
            quantity=1,
            bid=2.77,
            ask=2.82,
            spot=12.27,
            iv=1.376,
            delta=-0.571,
            peak_mark=2.795,
            anchor=iren_anchor,
            recent_trajectory=traj_healthy,
            gpu_research={
                "spot": 12.27,
                "gpu_ref_spot": 12.27,
                "gpu_ref_bid": 2.77,
                "gpu_ref_ask": 2.82,
                "gpu_mc_price": 2.86,
                "gpu_mc_pop": 0.58,
                "gpu_pathwise_ev": 7.50,
                "gpu_stopped_cvar99": -45.0,
            },
            now_dt=now_dt,
            is_overnight_exempt=False,
            macro_regime="BEAR_DEFENSIVE",
            t0_min_bid_pnl_frac=0.10,
            t0_min_profit_usd=12.0,
        )
        self.assertTrue(ev_healthy["positive_edge_runner"])
        self.assertEqual(ev_healthy["recommended_action"], "sim_runner_extension")

        # (d) Tighter abtp_tightness_factor (0.75) raises runner_edge_hurdle from $2.53 -> $3.37
        ev_tight_hurdle = evaluate_held_option_sim_vs_reality(
            contract_id="cid-iren-tight",
            symbol="IREN",
            option_type="put",
            strike=14.0,
            dte_days=24.0,
            entry_premium=2.53,
            quantity=1,
            bid=2.77,
            ask=2.82,
            spot=12.27,
            iv=1.376,
            delta=-0.571,
            peak_mark=2.795,
            anchor=iren_anchor,
            recent_trajectory=traj_healthy,
            gpu_research={
                "spot": 12.27,
                "gpu_ref_spot": 12.27,
                "gpu_ref_bid": 2.77,
                "gpu_ref_ask": 2.82,
                "gpu_mc_price": 2.81,
                "gpu_mc_pop": 0.56,
                "gpu_pathwise_ev": 4.20,
                "gpu_stopped_cvar99": -45.0,
            },
            now_dt=now_dt,
            is_overnight_exempt=False,
            macro_regime="BEAR_DEFENSIVE",
            abtp_tightness_factor=0.75,
        )
        self.assertAlmostEqual(ev_tight_hurdle["runner_edge_hurdle_usd"], round(2.53 / 0.75, 2), places=2)
        self.assertAlmostEqual(ev_tight_hurdle["abtp_tightness_factor"], 0.75, places=4)

    # =========================================================================
    # 2. All-Day Peak-Rollover Harvester & Backward Compatibility Guards
    # =========================================================================

    def test_02_all_day_peak_rollover_harvester_preserves_morning_and_guards(self) -> None:
        now_dt = datetime(2026, 11, 24, 18, 30, 0, tzinfo=timezone.utc)  # 13:30 ET (afternoon!)
        anchor = {
            "anchor_id": "anc-allday",
            "entry_ts": "2026-11-24T15:00:00+00:00",
            "entry_spot": 50.0,
            "entry_iv": 0.45,
            "entry_delta": -0.50,
            "entry_mu_eff": -0.08,
            "pre_gpu_mc_pop": 0.50,
        }
        traj_roll = [
            {
                "observed_at": (now_dt - timedelta(minutes=10)).isoformat(),
                "directional_z": 0.95,
                "live_pop": 0.62,
                "live_pathwise_ev": 6.0,
            }
        ]

        # (a) Afternoon (mins_since_open=240m) peak rollover -> triggers abtp_intraday_peak_harvest!
        ev_aft = evaluate_held_option_sim_vs_reality(
            contract_id="cid-aft",
            symbol="XLF",
            option_type="put",
            strike=50.0,
            dte_days=18.0,
            entry_premium=2.00,
            quantity=1,
            bid=2.16,  # +8.0% bid, +$16 profit (>= $12 T+0 abundant floor)
            ask=2.20,
            spot=49.30,
            iv=0.45,
            delta=-0.52,
            peak_mark=2.28,  # +14.0% HWM, pullback = (2.28-2.16)/2.28 = 5.26% >= 4.0%
            anchor=anchor,
            recent_trajectory=traj_roll,
            gpu_research={
                "spot": 49.30,
                "gpu_ref_spot": 49.30,
                "gpu_ref_bid": 2.16,
                "gpu_ref_ask": 2.20,
                "gpu_mc_price": 2.18,
                "gpu_mc_pop": 0.52,
                "gpu_pathwise_ev": 1.00,
                "gpu_stopped_cvar99": -40.0,
            },
            now_dt=now_dt,
            mins_since_open=240.0,
            is_overnight_exempt=False,
            macro_regime="BEAR_DEFENSIVE",
            t0_min_bid_pnl_frac=0.10,
            t0_min_profit_usd=12.0,
        )
        self.assertEqual(ev_aft["recommended_action"], "sim_peak_harvest")
        self.assertIn("abtp_intraday_peak_harvest", ev_aft["reason_detail"])

        # (b) T+0 scarce PDT floor (0.18 / $25) blocks the same +8% / +$16 afternoon harvest!
        ev_scarce = evaluate_held_option_sim_vs_reality(
            contract_id="cid-aft-scarce",
            symbol="XLF",
            option_type="put",
            strike=50.0,
            dte_days=18.0,
            entry_premium=2.00,
            quantity=1,
            bid=2.16,
            ask=2.20,
            spot=49.30,
            iv=0.45,
            delta=-0.52,
            peak_mark=2.28,
            anchor=anchor,
            recent_trajectory=traj_roll,
            gpu_research={
                "spot": 49.30,
                "gpu_ref_spot": 49.30,
                "gpu_ref_bid": 2.16,
                "gpu_ref_ask": 2.20,
                "gpu_mc_price": 2.18,
                "gpu_mc_pop": 0.52,
                "gpu_pathwise_ev": 1.00,
                "gpu_stopped_cvar99": -40.0,
            },
            now_dt=now_dt,
            mins_since_open=240.0,
            is_overnight_exempt=False,
            macro_regime="BEAR_DEFENSIVE",
            t0_min_bid_pnl_frac=0.18,
            t0_min_profit_usd=25.0,
        )
        self.assertEqual(ev_scarce["recommended_action"], "hold")

        # (c) Storm accelerating shield prevents premature harvest during active surge
        ev_storm = evaluate_held_option_sim_vs_reality(
            contract_id="cid-storm",
            symbol="XLF",
            option_type="put",
            strike=50.0,
            dte_days=18.0,
            entry_premium=2.00,
            quantity=1,
            bid=2.16,
            ask=2.20,
            spot=48.90,
            iv=0.45,
            delta=-0.55,
            peak_mark=2.28,
            anchor=anchor,
            is_perfect_storm=True,
            fp_drift=0.01,
            now_dt=now_dt,
            mins_since_open=240.0,
            is_overnight_exempt=True,
        )
        self.assertNotEqual(ev_storm["recommended_action"], "sim_peak_harvest")

        # (d) Wide-spread spoofed bid (spread=19%, mid=2.36 > peak=2.28) MUST NOT falsely harvest
        ev_spoof = evaluate_held_option_sim_vs_reality(
            contract_id="cid-spoof",
            symbol="XLF",
            option_type="put",
            strike=50.0,
            dte_days=18.0,
            entry_premium=2.00,
            quantity=1,
            bid=2.14,
            ask=2.58,  # mid=2.36 >= peak=2.28, spread=18.6%
            spot=49.30,
            iv=0.45,
            delta=-0.52,
            peak_mark=2.28,
            anchor=anchor,
            recent_trajectory=traj_roll,
            now_dt=now_dt,
            mins_since_open=240.0,
            is_overnight_exempt=True,
        )
        self.assertNotEqual(ev_spoof["recommended_action"], "sim_peak_harvest")

        # (e) Morning window (09:35-10:15 ET) preserves exact morning_opt_spike_harvest reason
        ev_morn = evaluate_held_option_sim_vs_reality(
            contract_id="cid-morn",
            symbol="O",
            option_type="put",
            strike=60.0,
            dte_days=10.0,
            entry_premium=1.00,
            quantity=1,
            bid=1.12,
            ask=1.16,
            spot=59.5,
            iv=0.28,
            delta=-0.50,
            peak_mark=1.22,
            fp_drift=0.012,
            mins_since_open=12.0,
            is_overnight_exempt=True,
        )
        self.assertEqual(ev_morn["recommended_action"], "sim_peak_harvest")
        self.assertIn("morning_opt_spike_harvest", ev_morn["reason_detail"])

        # (f) abtp_enabled=False disables all-day peak harvest cleanly
        ev_off = evaluate_held_option_sim_vs_reality(
            contract_id="cid-aft-off",
            symbol="XLF",
            option_type="put",
            strike=50.0,
            dte_days=18.0,
            entry_premium=2.00,
            quantity=1,
            bid=2.16,
            ask=2.20,
            spot=49.30,
            iv=0.45,
            delta=-0.52,
            peak_mark=2.28,
            anchor=anchor,
            recent_trajectory=traj_roll,
            gpu_research={
                "spot": 49.30,
                "gpu_ref_spot": 49.30,
                "gpu_ref_bid": 2.16,
                "gpu_ref_ask": 2.20,
                "gpu_mc_price": 2.18,
                "gpu_mc_pop": 0.52,
                "gpu_pathwise_ev": 1.00,
                "gpu_stopped_cvar99": -40.0,
            },
            now_dt=now_dt,
            mins_since_open=240.0,
            is_overnight_exempt=False,
            macro_regime="BEAR_DEFENSIVE",
            t0_min_bid_pnl_frac=0.10,
            t0_min_profit_usd=12.0,
            abtp_enabled=False,
        )
        self.assertEqual(ev_off["recommended_action"], "hold")

        # (g) Shadow (effective_weight=0) & negative-Brier CI signals leave score & action invariant
        neg_ci = {
            "spot": 49.30,
            "q10": 48.0, "q20": 48.3, "q30": 48.6, "q40": 48.9, "q50": 49.2,
            "q60": 49.6, "q70": 50.0, "q80": 50.5, "q90": 51.0,
            "effective_weight": 0.90,
            "crps_skill": 0.08,
            "brier_skill": -0.05,
            "resolved_n": 60,
            "analog_win_rate": 0.85,
        }
        base_kw = dict(
            contract_id="cid-ci-inv",
            symbol="XLF",
            option_type="put",
            strike=50.0,
            dte_days=18.0,
            entry_premium=2.00,
            quantity=1,
            bid=2.20,
            ask=2.24,
            spot=49.30,
            iv=0.45,
            delta=-0.52,
            peak_mark=2.22,
            anchor=anchor,
            now_dt=now_dt,
        )
        ev_ci_none = evaluate_held_option_sim_vs_reality(**base_kw, ci_signal=None)
        ev_ci_neg = evaluate_held_option_sim_vs_reality(**base_kw, ci_signal=neg_ci)
        ev_ci_shad = evaluate_held_option_sim_vs_reality(**base_kw, ci_signal={**neg_ci, "brier_skill": 0.05, "effective_weight": 0.0})
        self.assertEqual(ev_ci_none["intraday_max_profit_score"], ev_ci_neg["intraday_max_profit_score"])
        self.assertEqual(ev_ci_none["intraday_max_profit_score"], ev_ci_shad["intraday_max_profit_score"])
        self.assertEqual(ev_ci_none["recommended_action"], ev_ci_neg["recommended_action"])
        self.assertEqual(ev_ci_none["recommended_action"], ev_ci_shad["recommended_action"])

    # =========================================================================
    # 3. Intraday Maximal-Profit Score & Lock Trigger
    # =========================================================================

    def test_03_intraday_max_profit_score_components_and_lock(self) -> None:
        now_dt = datetime(2026, 11, 24, 20, 40, 0, tzinfo=timezone.utc)  # 15:40 ET (20m to close)
        anchor = {
            "anchor_id": "anc-score",
            "entry_ts": "2026-11-24T15:00:00+00:00",
            "entry_spot": 50.0,
            "entry_iv": 0.40,
            "entry_delta": -0.50,
            "entry_mu_eff": -0.05,
            "pre_gpu_mc_pop": 0.48,
            "pre_optimal_tp_pct": 30.0,
        }
        traj_stalling = [
            {
                "observed_at": (now_dt - timedelta(minutes=12)).isoformat(),
                "directional_z": 1.25,
                "live_pop": 0.69,
                "live_pathwise_ev": 6.0,
            }
        ]

        # (a) Red position scores exactly 0.0
        ev_red = evaluate_held_option_sim_vs_reality(
            contract_id="cid-red",
            symbol="SLV",
            option_type="put",
            strike=50.0,
            dte_days=12.0,
            entry_premium=2.00,
            quantity=1,
            bid=1.80,
            ask=1.84,
            spot=50.40,
            iv=0.40,
            delta=-0.45,
            anchor=anchor,
            now_dt=now_dt,
            mins_to_close=20.0,
        )
        self.assertEqual(ev_red["intraday_max_profit_score"], 0.0)

        # (b) Monotonicity: late-day (20m to close) & IV expansion increase score strictly above midday flat-IV
        common_green = dict(
            contract_id="cid-score-green",
            symbol="SLV",
            option_type="put",
            strike=50.0,
            dte_days=12.0,
            entry_premium=2.00,
            quantity=1,
            bid=2.48,  # +24% bid, +$48 profit
            ask=2.52,  # +25% mid vs 30% optimal TP -> 83.3% of TP captured
            spot=48.70,
            delta=-0.62,
            vega=0.05,
            peak_mark=2.50,  # no pullback -> isolates intraday_max_profit_lock (not peak rollover!)
            anchor=anchor,
            recent_trajectory=traj_stalling,
            gpu_research={
                "spot": 48.70,
                "gpu_ref_spot": 48.70,
                "gpu_ref_bid": 2.48,
                "gpu_ref_ask": 2.52,
                "gpu_mc_price": 2.51,
                "gpu_mc_pop": 0.59,
                "gpu_pathwise_ev": 1.80,
                "gpu_optimal_tp_pct": 30.0,
                "gpu_stopped_cvar99": -40.0,
            },
            now_dt=now_dt,
            is_overnight_exempt=False,
            t0_min_bid_pnl_frac=0.10,
            t0_min_profit_usd=12.0,
        )
        ev_midday_flat_iv = evaluate_held_option_sim_vs_reality(**common_green, iv=0.40, mins_to_close=240.0)
        ev_midday_iv_exp = evaluate_held_option_sim_vs_reality(**common_green, iv=0.47, mins_to_close=240.0)
        ev_eod_iv_exp = evaluate_held_option_sim_vs_reality(**common_green, iv=0.47, mins_to_close=20.0)

        self.assertGreater(ev_midday_iv_exp["intraday_max_profit_score"], ev_midday_flat_iv["intraday_max_profit_score"])
        self.assertGreater(ev_eod_iv_exp["intraday_max_profit_score"], ev_midday_iv_exp["intraday_max_profit_score"])
        self.assertGreaterEqual(ev_eod_iv_exp["intraday_max_profit_score"], 0.78)
        self.assertLessEqual(ev_eod_iv_exp["intraday_max_profit_score"], 1.0)
        self.assertEqual(ev_eod_iv_exp["recommended_action"], "sim_peak_harvest")
        self.assertIn("intraday_max_profit_lock", ev_eod_iv_exp["reason_detail"])

        # (c) Tighter abtp_tightness_factor=0.75 lowers score lock threshold (0.78*0.75=0.585) -> locks midday too!
        ev_midday_tight = evaluate_held_option_sim_vs_reality(**common_green, iv=0.40, mins_to_close=240.0, abtp_tightness_factor=0.75)
        self.assertGreaterEqual(ev_midday_tight["intraday_max_profit_score"], 0.585)
        self.assertEqual(ev_midday_tight["recommended_action"], "sim_peak_harvest")
        self.assertIn("intraday_max_profit_lock", ev_midday_tight["reason_detail"])

        # (d) Actively accelerating runner (pop_vel > 0.05) MUST NOT be prematurely cut by intraday_max_profit_lock
        traj_accel = [
            {
                "observed_at": (now_dt - timedelta(minutes=10)).isoformat(),
                "directional_z": 0.40,
                "live_pop": 0.48,
                "live_pathwise_ev": 3.0,
            }
        ]
        ev_accel = evaluate_held_option_sim_vs_reality(
            **{**common_green, "recent_trajectory": traj_accel},
            iv=0.47,
            mins_to_close=20.0,
        )
        self.assertGreater(ev_accel["pop_velocity_per_hr"], 0.05)
        self.assertNotIn("intraday_max_profit_lock", ev_accel["reason_detail"])

    # =========================================================================
    # 4. Self-Adjusting Fail-to-Take-Profit Calibration
    # =========================================================================

    def test_04_self_adjusting_abtp_calibration_closed_open_faded_and_relaxation(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            mem_db = root / "database" / "trading_memory.db"
            ctrl_db = root / "database" / "control.db"
            ledger = Ledger(ctrl_db)

            # (a) Empty DB -> baseline defaults 1.0 / 1.0 / 0
            cal_empty = refresh_and_persist_sim_calibration(mem_db, ledger=ledger, sniper_mode=True)
            self.assertAlmostEqual(cal_empty["abtp_tightness_factor"], 1.0, places=4)
            self.assertAlmostEqual(cal_empty["mfe_profit_capture_ratio"], 1.0, places=4)
            self.assertEqual(cal_empty["mfe_giveback_events"], 0)
            self.assertAlmostEqual(ledger.get("option_sim_calibration")["abtp_tightness_factor"], 1.0, places=4)

            # (b) Seed 3 closed giveback trades + 1 open-but-faded IREN + 1 open-still-winning trade
            base_t = datetime(2026, 11, 20, 15, 0, 0, tzinfo=timezone.utc)
            mem_db.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                ensure_option_sim_tables(conn)

            # Closed #1: MARA peaked +19.57%, closed +8.70% (capture=44.4% < 50% -> giveback #1)
            record_pretrade_option_anchor(
                mem_db, contract_id="cid-gb-1", symbol="MARA", option_type="put", strike=5.5,
                expiration_date="2026-12-11", quantity=3, limit_price=0.69, order_id="o-gb-1",
                entry_ts=(base_t + timedelta(hours=1)).isoformat(),
            )
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute("UPDATE option_sim_anchors SET peak_mark=0.825, mfe_pct=19.565 WHERE order_id='o-gb-1'")
            close_option_anchor(
                mem_db, contract_id="cid-gb-1", exit_price=0.75, realized_pnl=18.0,
                exit_reason="protection_profit", exit_ts=(base_t + timedelta(hours=2)).isoformat(),
            )

            # Closed #2: WULF peaked +11.35%, closed -40.2% (giveback #2)
            record_pretrade_option_anchor(
                mem_db, contract_id="cid-gb-2", symbol="WULF", option_type="put", strike=11.0,
                expiration_date="2026-12-18", quantity=1, limit_price=2.51, order_id="o-gb-2",
                entry_ts=(base_t + timedelta(hours=3)).isoformat(),
            )
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute("UPDATE option_sim_anchors SET peak_mark=2.795, mfe_pct=11.355 WHERE order_id='o-gb-2'")
            close_option_anchor(
                mem_db, contract_id="cid-gb-2", exit_price=1.50, realized_pnl=-101.0,
                exit_reason="stop_loss", exit_ts=(base_t + timedelta(hours=4)).isoformat(),
            )

            # Closed #3: NKE peaked +39.08%, closed +23.95% (capture=61.3% >= 50% -> NOT a giveback)
            record_pretrade_option_anchor(
                mem_db, contract_id="cid-ok-1", symbol="NKE", option_type="put", strike=60.0,
                expiration_date="2026-12-18", quantity=1, limit_price=2.38, order_id="o-ok-1",
                entry_ts=(base_t + timedelta(hours=5)).isoformat(),
            )
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute("UPDATE option_sim_anchors SET peak_mark=3.31, mfe_pct=39.076 WHERE order_id='o-ok-1'")
            close_option_anchor(
                mem_db, contract_id="cid-ok-1", exit_price=2.95, realized_pnl=57.0,
                exit_reason="sim_peak_harvest", exit_ts=(base_t + timedelta(hours=6)).isoformat(),
            )

            # Open-but-faded #4: IREN peaked +10.47%, latest trajectory -8.89% -> counted as giveback #3!
            aid_iren = record_pretrade_option_anchor(
                mem_db, contract_id="cid-open-faded", symbol="IREN", option_type="put", strike=14.0,
                expiration_date="2026-12-18", quantity=1, limit_price=2.53, order_id="o-open-faded",
                entry_ts=(base_t + timedelta(hours=7)).isoformat(),
            )
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute("UPDATE option_sim_anchors SET peak_mark=2.795, mfe_pct=10.474, mae_pct=-11.858 WHERE anchor_id=?", (aid_iren,))
                conn.execute(
                    "INSERT INTO option_sim_trajectories (contract_id, anchor_id, observed_at, unrealized_pnl_pct) VALUES (?, ?, ?, ?)",
                    ("cid-open-faded", aid_iren, (base_t + timedelta(hours=8)).isoformat(), -8.893),
                )

            # Open-still-winning #5: SLV peaked +16.0%, currently at +15.0% -> NOT faded, MUST NOT penalize!
            aid_win = record_pretrade_option_anchor(
                mem_db, contract_id="cid-open-win", symbol="SLV", option_type="put", strike=43.0,
                expiration_date="2026-12-18", quantity=1, limit_price=3.00, order_id="o-open-win",
                entry_ts=(base_t + timedelta(hours=9)).isoformat(),
            )
            with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                conn.execute("UPDATE option_sim_anchors SET peak_mark=3.48, mfe_pct=16.0 WHERE anchor_id=?", (aid_win,))
                conn.execute(
                    "INSERT INTO option_sim_trajectories (contract_id, anchor_id, observed_at, unrealized_pnl_pct) VALUES (?, ?, ?, ?)",
                    ("cid-open-win", aid_win, (base_t + timedelta(hours=10)).isoformat(), 15.0),
                )

            cal_tight = refresh_and_persist_sim_calibration(mem_db, ledger=ledger, sniper_mode=True)
            self.assertEqual(cal_tight["mfe_evaluated_trades"], 5)  # 3 closed + 1 open-faded + 1 intact open winner (unbiased ABTP capture)
            self.assertEqual(cal_tight["mfe_giveback_events"], 3)
            self.assertLess(cal_tight["mfe_profit_capture_ratio"], 0.45)
            self.assertGreaterEqual(cal_tight["abtp_tightness_factor"], 0.65)
            self.assertLess(cal_tight["abtp_tightness_factor"], 0.90)

            # Verify persisted in BOTH SQLite option_sim_calibration AND Ledger
            led_cal = ledger.get("option_sim_calibration")
            self.assertAlmostEqual(led_cal["abtp_tightness_factor"], cal_tight["abtp_tightness_factor"], places=4)
            self.assertEqual(led_cal["mfe_giveback_events"], 3)
            with closing(sqlite3.connect(str(mem_db))) as conn:
                db_payload = json.loads(conn.execute("SELECT payload FROM option_sim_calibration WHERE id=1").fetchone()[0])
            self.assertAlmostEqual(db_payload["abtp_tightness_factor"], cal_tight["abtp_tightness_factor"], places=4)
            self.assertAlmostEqual(db_payload["mfe_profit_capture_ratio"], cal_tight["mfe_profit_capture_ratio"], places=4)
            self.assertEqual(db_payload["mfe_giveback_events"], 3)

            # (c) Extreme chronic givebacks clamp strictly at 0.65 floor
            extreme = compute_abtp_profit_capture_calibration(
                [{"status": "closed", "mfe_pct": 15.0, "realized_return_pct": -25.0} for _ in range(15)]
            )
            self.assertEqual(extreme["abtp_tightness_factor"], 0.65)
            self.assertEqual(extreme["mfe_giveback_events"], 15)
            self.assertEqual(extreme["mfe_profit_capture_ratio"], 0.0)

            # (d) Adding 15 consecutive strong-capture trades (>= 80% of MFE) relaxes tightness back to 1.00!
            for idx in range(15):
                cid_g = f"cid-good-{idx}"
                t_e = base_t + timedelta(days=1, hours=idx)
                record_pretrade_option_anchor(
                    mem_db, contract_id=cid_g, symbol="XLF", option_type="put", strike=50.0,
                    expiration_date="2026-12-18", quantity=1, limit_price=2.00, order_id=f"o-good-{idx}",
                    entry_ts=t_e.isoformat(),
                )
                with closing(sqlite3.connect(str(mem_db))) as conn, conn:
                    conn.execute("UPDATE option_sim_anchors SET peak_mark=2.40, mfe_pct=20.0 WHERE order_id=?", (f"o-good-{idx}",))
                close_option_anchor(
                    mem_db, contract_id=cid_g, exit_price=2.34, realized_pnl=34.0,
                    exit_reason="sim_peak_harvest", exit_ts=(t_e + timedelta(minutes=30)).isoformat(),
                )
            cal_relaxed = refresh_and_persist_sim_calibration(mem_db, ledger=ledger, sniper_mode=True)
            self.assertEqual(cal_relaxed["mfe_evaluated_trades"], 15)
            self.assertEqual(cal_relaxed["mfe_giveback_events"], 0)
            self.assertGreaterEqual(cal_relaxed["mfe_profit_capture_ratio"], 0.80)
            self.assertAlmostEqual(cal_relaxed["abtp_tightness_factor"], 1.00, places=4)

    # =========================================================================
    # 5. Live 2026-11-24 Replay: MARA 12/11 $5.5P x3 ($0.69 -> $0.81 -> Rollover)
    # =========================================================================

    def test_05_replay_2026_11_24_mara_peak_rollover_captures_more_profit(self) -> None:
        mara_anchor = {
            "anchor_id": "80157fb6-b048-5fb1-a990-4a1398ef1f4c",
            "entry_ts": "2026-11-24T15:03:16.411624+00:00",
            "entry_spot": 5.225,
            "entry_iv": 1.200214,
            "entry_delta": -0.513075,
            "entry_mu_eff": -0.06407,
            "dte_at_entry": 17.0,
            "pre_gpu_mc_pop": 0.462,
            "pre_gpu_pathwise_ev": 1.43,
        }
        # Real 2026-11-24 MARA trajectory ticks around peak (10:48 ET) and rollover (10:52-10:53 ET)
        mara_ticks = [
            # (iso_ts, spot, bid, ask, iv, delta, gpu_px, gpu_pop, gpu_pw_ev)
            ("2026-11-24T15:46:57+00:00", 5.040, 0.80, 0.81, 1.212, -0.579, 0.808, 0.650, 0.85),
            ("2026-11-24T15:48:37+00:00", 5.020, 0.81, 0.82, 1.229, -0.577, 0.820, 0.670, 1.15),  # PEAK (+17.4% bid / +$36)
            ("2026-11-24T15:49:26+00:00", 5.031, 0.81, 0.82, 1.242, -0.573, 0.818, 0.670, 1.10),
            ("2026-11-24T15:52:43+00:00", 5.060, 0.78, 0.79, 1.218, -0.566, 0.788, 0.611, 1.03),  # ROLLOVER #1 (+$27)
            ("2026-11-24T15:53:29+00:00", 5.090, 0.77, 0.78, 1.228, -0.558, 0.775, 0.592, 0.68),  # ROLLOVER #2 (+$24)
            ("2026-11-24T16:25:11+00:00", 5.095, 0.75, 0.76, 1.199, -0.563, 0.753, 0.574, 0.30),  # ACTUAL BLEED EXIT (+$18)
        ]

        peak_running = 0.69
        sim_traj = []
        harvest_event = None
        for ts_s, spot_v, bid_v, ask_v, iv_v, d_v, g_px, g_pop, g_pw in mara_ticks:
            obs_dt = datetime.fromisoformat(ts_s)
            mid_v = 0.5 * (bid_v + ask_v)
            peak_running = max(peak_running, mid_v)
            res = evaluate_held_option_sim_vs_reality(
                contract_id="799ab8e5-76f4-440a-9cf6-3f8ec45f1f94",
                symbol="MARA",
                option_type="put",
                strike=5.5,
                dte_days=17.0,
                entry_premium=0.69,
                quantity=3,
                bid=bid_v,
                ask=ask_v,
                spot=spot_v,
                iv=iv_v,
                delta=d_v,
                peak_mark=peak_running,
                anchor={**mara_anchor, "peak_mark": peak_running},
                recent_trajectory=list(reversed(sim_traj)),
                gpu_research={
                    "spot": spot_v,
                    "gpu_ref_spot": spot_v,
                    "gpu_ref_bid": bid_v,
                    "gpu_ref_ask": ask_v,
                    "gpu_mc_price": g_px,
                    "gpu_mc_pop": g_pop,
                    "gpu_pathwise_ev": g_pw,
                    "gpu_stopped_cvar99": -18.0,
                },
                now_dt=obs_dt,
                mins_since_open=(obs_dt - datetime(2026, 11, 24, 14, 30, tzinfo=timezone.utc)).total_seconds() / 60.0,
                is_overnight_exempt=False,
                macro_regime="BEAR_DEFENSIVE",
                t0_min_bid_pnl_frac=0.10,
                t0_min_profit_usd=12.0,
                abtp_tightness_factor=1.0,
            )
            sim_traj.append(
                {
                    "observed_at": ts_s,
                    "directional_z": res["directional_z"],
                    "live_pop": res["live_pop"],
                    "live_pathwise_ev": res["live_pathwise_ev"],
                }
            )
            # At peak 15:48:37Z ($0.81/$0.82), must NOT harvest prematurely while holding peak
            if ts_s == "2026-11-24T15:48:37+00:00":
                self.assertNotEqual(res["recommended_action"], "sim_peak_harvest")
            if harvest_event is None and res["recommended_action"] == "sim_peak_harvest":
                harvest_event = (ts_s, bid_v, round((bid_v - 0.69) * 300.0, 2), res)

        self.assertIsNotNone(harvest_event, "MARA rollover must trigger sim_peak_harvest before bleeding to $0.75 (+$18)")
        h_ts, h_bid, h_pnl, h_res = harvest_event
        self.assertFalse(h_res["positive_edge_runner"])
        self.assertGreaterEqual(h_bid, 0.77)
        self.assertGreaterEqual(h_pnl, 24.0, f"Expected MARA to lock >= +$24 (vs historical +$18), got +${h_pnl} @ {h_ts}")

    # =========================================================================
    # 6. Live 2026-11-24 Replay: IREN 12/18 $14P x1 ($2.53 -> $2.77/$2.82 -> Rollover)
    # =========================================================================

    def test_06_replay_2026_11_24_iren_peak_rollover_locks_green_instead_of_red_bleed(self) -> None:
        iren_anchor = {
            "anchor_id": "c9d32d67-2fac-5ebd-84e9-88f995d36370",
            "entry_ts": "2026-11-24T15:25:56.858755+00:00",
            "entry_spot": 12.705,
            "entry_iv": 1.345202,
            "entry_delta": -0.536689,
            "entry_mu_eff": -0.068,
            "dte_at_entry": 24.0,
            "pre_gpu_mc_pop": 0.4657,
            "pre_gpu_pathwise_ev": 4.36,
        }
        # Real 2026-11-24 IREN trajectory from peak (11:16 ET) through rollover (11:21 ET) to bleed ($2.42 = -$11)
        iren_ticks = [
            # (iso_ts, spot, bid, ask, iv, delta, gpu_px, gpu_pop, gpu_pw_ev)
            ("2026-11-24T16:12:00+00:00", 12.420, 2.67, 2.72, 1.360, -0.558, 2.74, 0.540, 4.80),
            ("2026-11-24T16:16:03+00:00", 12.270, 2.77, 2.82, 1.376, -0.571, 2.86, 0.579, 5.50),  # PEAK (+9.49% bid / +10.47% mid)
            ("2026-11-24T16:18:27+00:00", 12.357, 2.71, 2.76, 1.367, -0.565, 2.77, 0.543, 3.20),
            ("2026-11-24T16:21:34+00:00", 12.426, 2.68, 2.73, 1.368, -0.560, 2.72, 0.528, 1.54),  # ROLLOVER (+$15 bid / +$17.50 mid)
            ("2026-11-24T16:22:24+00:00", 12.430, 2.66, 2.71, 1.359, -0.560, 2.70, 0.522, 1.20),  # +$13 bid
            ("2026-11-24T16:35:00+00:00", 12.820, 2.42, 2.47, 1.340, -0.525, 2.43, 0.430, -2.50), # ACTUAL BLEED (-$11!)
        ]

        peak_running = 2.53
        sim_traj = []
        harvest_event = None
        saw_peak_runner = False
        for ts_s, spot_v, bid_v, ask_v, iv_v, d_v, g_px, g_pop, g_pw in iren_ticks:
            obs_dt = datetime.fromisoformat(ts_s)
            mid_v = 0.5 * (bid_v + ask_v)
            peak_running = max(peak_running, mid_v)
            res = evaluate_held_option_sim_vs_reality(
                contract_id="516d28f2-a50a-4bf5-9964-a9d73a9a0d51",
                symbol="IREN",
                option_type="put",
                strike=14.0,
                dte_days=24.0,
                entry_premium=2.53,
                quantity=1,
                bid=bid_v,
                ask=ask_v,
                spot=spot_v,
                iv=iv_v,
                delta=d_v,
                peak_mark=peak_running,
                anchor={**iren_anchor, "peak_mark": peak_running},
                recent_trajectory=list(reversed(sim_traj)),
                gpu_research={
                    "spot": spot_v,
                    "gpu_ref_spot": spot_v,
                    "gpu_ref_bid": bid_v,
                    "gpu_ref_ask": ask_v,
                    "gpu_mc_price": g_px,
                    "gpu_mc_pop": g_pop,
                    "gpu_pathwise_ev": g_pw,
                    "gpu_stopped_cvar99": -48.0,
                },
                now_dt=obs_dt,
                mins_since_open=(obs_dt - datetime(2026, 11, 24, 14, 30, tzinfo=timezone.utc)).total_seconds() / 60.0,
                is_overnight_exempt=False,
                macro_regime="BEAR_DEFENSIVE",
                t0_min_bid_pnl_frac=0.10,
                t0_min_profit_usd=12.0,
                abtp_tightness_factor=1.0,
            )
            sim_traj.append(
                {
                    "observed_at": ts_s,
                    "directional_z": res["directional_z"],
                    "live_pop": res["live_pop"],
                    "live_pathwise_ev": res["live_pathwise_ev"],
                }
            )
            if ts_s == "2026-11-24T16:16:03+00:00":
                saw_peak_runner = bool(res["positive_edge_runner"])
                self.assertEqual(res["recommended_action"], "sim_runner_extension")
            if harvest_event is None and res["recommended_action"] == "sim_peak_harvest":
                harvest_event = (ts_s, bid_v, round((bid_v - 2.53) * 100.0, 2), res)

        self.assertTrue(saw_peak_runner, "IREN should ride healthy positive_edge_runner at 11:16 ET peak")
        self.assertIsNotNone(harvest_event, "IREN must harvest green on 11:21 ET rollover instead of bleeding to -$11")
        h_ts, h_bid, h_pnl, h_res = harvest_event
        self.assertFalse(h_res["positive_edge_runner"])
        self.assertLess(h_res["pop_velocity_per_hr"], -0.08)
        self.assertGreaterEqual(h_bid, 2.66)
        self.assertGreaterEqual(h_pnl, 13.0, f"Expected IREN green lock >= +$13 (vs historical -$11), got +${h_pnl} @ {h_ts}")

        # Also prove pure bid-only HWM (peak_mark=2.77 without anchor mid peak) with tightened factor (0.80) locks green!
        ev_bid_only = evaluate_held_option_sim_vs_reality(
            contract_id="516d28f2-a50a-4bf5-9964-a9d73a9a0d51",
            symbol="IREN",
            option_type="put",
            strike=14.0,
            dte_days=24.0,
            entry_premium=2.53,
            quantity=1,
            bid=2.66,
            ask=2.71,
            spot=12.43,
            iv=1.359,
            delta=-0.560,
            peak_mark=2.77,
            anchor=iren_anchor,  # no peak_mark on anchor
            recent_trajectory=[
                {"observed_at": "2026-11-24T16:16:03+00:00", "directional_z": 1.06, "live_pop": 0.62, "live_pathwise_ev": 5.5}
            ],
            gpu_research={
                "spot": 12.43,
                "gpu_ref_spot": 12.43,
                "gpu_ref_bid": 2.66,
                "gpu_ref_ask": 2.71,
                "gpu_mc_price": 2.70,
                "gpu_mc_pop": 0.522,
                "gpu_pathwise_ev": 1.20,
                "gpu_stopped_cvar99": -48.0,
            },
            now_dt=datetime(2026, 11, 24, 16, 22, 24, tzinfo=timezone.utc),
            mins_since_open=112.4,
            is_overnight_exempt=False,
            macro_regime="BEAR_DEFENSIVE",
            t0_min_bid_pnl_frac=0.10,
            t0_min_profit_usd=12.0,
            abtp_tightness_factor=0.80,
        )
        self.assertEqual(ev_bid_only["recommended_action"], "sim_peak_harvest")
        self.assertGreaterEqual((2.66 - 2.53) * 100.0, 13.0)

    def test_07_dead_pop_bleed_divergence_stop_and_chronological_anchor_guard(self) -> None:
        """Dead <18% PoP bleeders (SLV/APLD 2026-11-25) cut early via dead_pop_bleed while healthy 32% PoP dips hold,
        and close_option_anchor never attaches a prior-day close to a next-day anchor of the same contract_id."""
        # Part A: Replay 2026-11-25 14:08:46 ET SLV 12/18 $37P dead-PoP bleed ($2.77 -> $2.20/$2.28, pop=16.5%, edge=-$3.03)
        slv_anchor = {
            "anchor_id": "anc-slv-1125",
            "entry_ts": "2026-11-25T17:15:11+00:00",
            "entry_spot": 35.745,
            "entry_iv": 0.59,
            "entry_delta": -0.54,
            "entry_mu_eff": -0.02,
            "pre_gpu_mc_pop": 0.4536,
            "strike": 37.0,
            "dte_at_entry": 23.0,
            "peak_mark": 2.785,
        }
        slv_traj = [
            {"observed_at": "2026-11-25T18:52:21+00:00", "directional_z": -1.21, "live_pop": 0.2247, "live_pathwise_ev": -4.36}
        ]
        ev_slv_bleed = evaluate_held_option_sim_vs_reality(
            contract_id="cid-slv-1125",
            symbol="SLV",
            option_type="put",
            strike=37.0,
            dte_days=23.0,
            entry_premium=2.77,
            quantity=1,
            bid=2.20,
            ask=2.28,
            spot=36.73,
            iv=0.59,
            delta=-0.46,
            peak_mark=2.785,
            anchor=slv_anchor,
            recent_trajectory=slv_traj,
            gpu_research={
                "spot": 36.73,
                "gpu_ref_spot": 36.73,
                "gpu_ref_bid": 2.20,
                "gpu_ref_ask": 2.28,
                "gpu_mc_price": 2.18,
                "gpu_mc_pop": 0.1654,
                "gpu_pathwise_ev": -3.03,
                "gpu_stopped_cvar99": -65.0,
            },
            now_dt=datetime(2026, 11, 25, 19, 8, 46, tzinfo=timezone.utc),
            mins_since_open=278.0,
            is_overnight_exempt=False,
            macro_regime="BEAR_DEFENSIVE",
        )
        self.assertEqual(ev_slv_bleed["recommended_action"], "sim_divergence_stop")
        self.assertIn("dead_pop_bleed", ev_slv_bleed["reason_detail"])

        # Part B: Healthy 32% PoP dip (WULF 2026-11-24 -12.9% MAE -> won +$37 next morning) MUST STILL HOLD!
        wulf_anchor = {
            "anchor_id": "anc-wulf-1124",
            "entry_ts": "2026-11-24T18:23:51+00:00",
            "entry_spot": 9.85,
            "entry_iv": 1.12,
            "entry_delta": -0.59,
            "pre_gpu_mc_pop": 0.4715,
            "strike": 11.0,
            "dte_at_entry": 24.0,
        }
        ev_wulf_ok = evaluate_held_option_sim_vs_reality(
            contract_id="cid-wulf-1124",
            symbol="WULF",
            option_type="put",
            strike=11.0,
            dte_days=24.0,
            entry_premium=2.01,
            quantity=1,
            bid=1.78,
            ask=1.83,
            spot=10.10,
            iv=1.12,
            delta=-0.55,
            peak_mark=2.01,
            anchor=wulf_anchor,
            recent_trajectory=[
                {"observed_at": "2026-11-24T20:15:00+00:00", "directional_z": -0.55, "live_pop": 0.34, "live_pathwise_ev": -1.20}
            ],
            gpu_research={
                "spot": 10.10,
                "gpu_ref_spot": 10.10,
                "gpu_ref_bid": 1.78,
                "gpu_ref_ask": 1.83,
                "gpu_mc_price": 1.80,
                "gpu_mc_pop": 0.3237,
                "gpu_pathwise_ev": -1.26,
                "gpu_stopped_cvar99": -50.0,
            },
            now_dt=datetime(2026, 11, 24, 20, 33, 0, tzinfo=timezone.utc),
            mins_since_open=363.0,
            is_overnight_exempt=False,
            macro_regime="BEAR_DEFENSIVE",
        )
        self.assertEqual(ev_wulf_ok["recommended_action"], "hold")

        # Part C: close_option_anchor must NEVER match a prior-day exit_ts to a later-day open anchor
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mem_db = Path(tmp) / "trading_memory.db"
            cid_mara = "cid-mara-chrono-guard"
            record_pretrade_option_anchor(
                mem_db,
                contract_id=cid_mara,
                symbol="MARA",
                option_type="put",
                strike=5.5,
                expiration_date="2026-12-11",
                quantity=2,
                limit_price=0.71,
                candidate={"spot": 5.30, "iv": 1.15, "gpu_mc_pop": 0.46},
                entry_ts="2026-11-25T16:54:13+00:00",
            )
            matched_old = close_option_anchor(
                mem_db,
                contract_id=cid_mara,
                symbol="MARA",
                strike=5.5,
                expiration_date="2026-12-11",
                exit_price=0.75,
                realized_pnl=18.0,
                exit_reason="protection_profit",
                exit_ts="2026-11-24T16:25:53+00:00",
                close_order_id="old-close-1124",
            )
            self.assertFalse(matched_old, "Prior-day 2026-11-24 close must NEVER close a 2026-11-25 anchor")
            with closing(sqlite3.connect(str(mem_db))) as conn:
                st = conn.execute("SELECT status, exit_reason FROM option_sim_anchors WHERE contract_id=?", (cid_mara,)).fetchone()
            self.assertEqual(st[0], "open")
            self.assertIsNone(st[1])


if __name__ == "__main__":
    unittest.main()
