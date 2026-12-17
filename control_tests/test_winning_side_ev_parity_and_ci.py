"""Tests for Pillars 3 & 5: Debiased Option EV, Zero-Latency t=0 Continuation Parity,
Exponential AdaptiveConformalCalibrator, Walk-Forward Platt Scaling, and Mamba-3 Rank-IC Promotion."""

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from trading_control.ci_foundation_engine import (
    AdaptiveConformalCalibrator,
    apply_platt_calibration,
    compute_rank_weight,
    ensure_ci_tables,
    evaluate_walkforward_platt_brier,
    fit_platt_calibrator,
    load_ci_signals_map,
    recalibrate_ci_state_from_history,
    upsert_ci_calibration_state,
)
from trading_control.option_sim_tracker import (
    check_pretrade_t0_continuation_parity,
    fit_option_sim_calibrator,
    predict_calibrated_option_ev,
)


class TestWinningSideEvParityAndCI(unittest.TestCase):
    def test_huber_shrunk_ev_debiasing_penalizes_systematic_optimism(self):
        # 16 synthetic closed anchors whose realized PnL systematically lags model pathwise EV by -$18
        anchors = []
        for i in range(16):
            anchors.append(
                {
                    "entry_ts": f"2026-11-{17 + (i % 9):02d}T15:00:00+00:00",
                    "exit_ts": f"2026-11-{17 + (i % 9):02d}T17:00:00+00:00",
                    "quantity": 1,
                    "entry_ask": 2.50,
                    "entry_bid": 2.42,
                    "pre_gpu_pathwise_ev": 6.0,
                    "pre_mc_fair_ev": 4.0,
                    "pre_hist_mean_pnl": 20.0,
                    "realized_pnl": -12.0 if i % 2 == 0 else -10.0,
                    "mfe_pct": 8.0,
                }
            )
        cal = fit_option_sim_calibrator(anchors, sniper_mode=True, min_samples=15)
        self.assertLess(cal["empirical_ev_bias_usd"], -10.0)
        self.assertLess(cal["shrunk_ev_bias_usd"], -5.0)
        cand = {"ask": 2.50, "bid": 2.42, "gpu_mc_price": 2.54, "gpu_pathwise_ev": 5.0, "historical_replay_mean_pnl": 20.0}
        raw_ev = predict_calibrated_option_ev(cand, cal, live_bid=2.42, live_ask=2.50, tp_mult=1.0, sniper_mode=True, apply_bias_correction=False)
        debiased_ev = predict_calibrated_option_ev(cand, cal, live_bid=2.42, live_ask=2.50, tp_mult=1.0, sniper_mode=True, apply_bias_correction=True)
        self.assertLess(debiased_ev, raw_ev - 2.0)

    def test_t0_continuation_parity_rejects_xlf_mirage_entry(self):
        # Exact Friday XLF $57.5C 11:42 ET fill: ask=$0.99, bid=$0.96, limit=$0.97, IV=19.3%, negative continuation edge
        res = check_pretrade_t0_continuation_parity(
            contract_id="xlf-575c-test",
            symbol="XLF",
            option_type="call",
            strike=57.5,
            dte_days=21.0,
            limit_price=0.97,
            quantity=2,
            bid=0.95,
            ask=0.98,
            spot=57.195,
            iv=0.193,
            delta=0.48,
            theta=-0.03,
            target_pnl_frac=0.35,
            stop_loss_frac=0.25,
            live_nlp_score=0.0,
            fp_drift=0.02,
            gpu_research={"gpu_mc_price": 0.96, "gpu_mc_pop": 0.43, "gpu_pathwise_ev": -1.5, "gpu_ref_spot": 57.195, "gpu_ref_iv": 0.193},
            macro_regime="BULL_EXPANSION",
            min_t0_edge_usd=0.0,
        )
        self.assertFalse(res["parity_ok"])
        self.assertLess(res["t0_cont_edge_usd"], 0.0)

    def test_exponential_conformal_calibrator_converges_under_dispersed_cones(self):
        # Simulate raw Mamba-3 cones that are 3x too narrow (previously pinned at 0.85 -> 1.85x!)
        rng = np.random.default_rng(42)
        aci = AdaptiveConformalCalibrator(target_coverage=0.80, gamma=0.06, conformal_offset_log=0.0)
        z_grid = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816])
        covs = []
        for _ in range(250):
            s0 = 100.0
            raw_q = s0 * np.exp(z_grid * 0.01)  # 1% predicted sigma
            cal_q = aci.apply(raw_q)
            realized = s0 * float(np.exp(rng.normal(0.0, 0.03)))  # 3% actual sigma (3x wider!)
            cov, _ = aci.update(realized, cal_q)
            covs.append(1.0 if cov else 0.0)
        self.assertGreater(aci.conformal_offset_log, 0.85)  # Exceeds old 0.85 ceiling cleanly!
        tail_cov = float(np.mean(covs[-100:]))
        self.assertGreaterEqual(tail_cov, 0.72)
        self.assertLessEqual(tail_cov, 0.88)

    def test_platt_calibration_fixes_overconfident_75pct_directional_model(self):
        # 75% accurate directional model outputting overconfident 0.96 / 0.04 raw probs -> raw Brier is negative, Platt turns positive!
        rng = np.random.default_rng(7)
        raw_probs, outcomes = [], []
        for _ in range(160):
            true_up = 1.0 if rng.random() < 0.50 else 0.0
            correct = rng.random() < 0.76
            pred_up = true_up if correct else (1.0 - true_up)
            raw_probs.append(0.96 if pred_up > 0.5 else 0.04)
            outcomes.append(true_up)
        raw_brier_skill = 1.0 - float(np.mean([(p - y) ** 2 for p, y in zip(raw_probs, outcomes)])) / 0.25
        pa, pb, oos_platt_bs = evaluate_walkforward_platt_brier(raw_probs, outcomes)
        self.assertGreater(oos_platt_bs, raw_brier_skill)
        self.assertGreater(oos_platt_bs, 0.10)
        self.assertLess(pa, 0.80)  # Temperature damped away from overconfident 1.0
        cal_p = apply_platt_calibration(0.96, pa, pb)
        self.assertGreater(cal_p, 0.65)
        self.assertLess(cal_p, 0.88)

    def test_decoupled_rank_ic_lane_and_cross_sectional_rank_score(self):
        now_utc = datetime.now(timezone.utc)
        rw = compute_rank_weight(0.2709, 60, updated_at=now_utc.isoformat(), now_utc=now_utc)
        self.assertGreater(rw, 0.20)
        self.assertLessEqual(rw, 0.45)
        self.assertEqual(compute_rank_weight(0.05, 60, updated_at=now_utc.isoformat(), now_utc=now_utc), 0.0)
        self.assertEqual(compute_rank_weight(0.30, 20, updated_at=now_utc.isoformat(), now_utc=now_utc), 0.0)

        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "tm.db"
            ensure_ci_tables(db_p)
            upsert_ci_calibration_state(
                db_p,
                {
                    "scope_key": "T4",
                    "horizon_key": "intraday_2h",
                    "updated_at": now_utc.isoformat(),
                    "conformal_offset_log": 0.40,
                    "resolved_n": 60,
                    "crps_skill": -0.02,
                    "brier_skill": -0.04,
                    "empirical_coverage_80": 0.78,
                    "rank_ic": 0.2709,
                    "effective_weight": 0.0,
                    "promotion_mode": "SHADOW",
                    "platt_a": 0.45,
                    "platt_b": 0.0,
                    "platt_brier_skill": 0.12,
                    "rank_weight": rw,
                },
            )
            with closing(sqlite3.connect(db_p)) as conn:
                for sym, q50_mult in (("WINR", 1.03), ("FLAT", 1.00), ("LOSR", 0.97)):
                    conn.execute(
                        """
                        INSERT INTO ci_tactical_signals (
                            symbol, horizon_key, as_of, template_id, spot,
                            q10, q20, q30, q40, q50, q60, q70, q80, q90,
                            vol_current, vol_q10, vol_q50, vol_q90,
                            quantile_skew_ratio, continuation_prob, short_dip_prob, q30_short, q50_short,
                            analog_n, analog_win_rate, analog_median_ret, analog_mfe_p75, analog_mae_p25,
                            analog_top_matches_json, crps_skill, brier_skill, empirical_coverage_80,
                            resolved_n, effective_weight, promotion_mode, latency_ms
                        ) VALUES (?, 'intraday_2h', ?, 'T4', 100.0,
                                  96, 97, 98, 99, ?, 101, 102, 103, 104,
                                  0.02, 0.01, 0.02, 0.03,
                                  1.0, 0.72, 0.30, 99.0, 100.0,
                                  20, 0.60, 0.01, 0.02, -0.01,
                                  '[]', -0.02, -0.04, 0.78, 60, 0.0, 'SHADOW', 12.0)
                        """,
                        (sym, now_utc.isoformat(), 100.0 * q50_mult),
                    )
                conn.commit()

            sig_map = load_ci_signals_map(db_p, max_age_intraday_s=600.0, now_utc=now_utc)
            self.assertIn("WINR", sig_map)
            self.assertGreater(sig_map["WINR"]["rank_weight"], 0.20)
            self.assertGreater(sig_map["WINR"]["ci_rank_score"], 0.8)
            self.assertLess(sig_map["LOSR"]["ci_rank_score"], -0.8)
            # Platt Brier skill lifted brier_skill > 0 and damped continuation_prob cleanly
            self.assertGreater(sig_map["WINR"]["brier_skill"], 0.0)

    def test_recalibrate_ci_state_from_history_upgrades_resolved_forecasts(self):
        now_utc = datetime.now(timezone.utc)
        rng = np.random.default_rng(123)
        z_grid = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816])
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "tm_recal.db"
            ensure_ci_tables(db_p)
            upsert_ci_calibration_state(
                db_p,
                {
                    "scope_key": "T4",
                    "horizon_key": "intraday_2h",
                    "updated_at": now_utc.isoformat(),
                    "conformal_offset_log": 0.85,
                    "resolved_n": 60,
                    "crps_skill": -0.05,
                    "brier_skill": -0.10,
                    "empirical_coverage_80": 0.65,
                    "rank_ic": 0.25,
                    "effective_weight": 0.0,
                    "promotion_mode": "SHADOW",
                },
            )
            with closing(sqlite3.connect(db_p)) as conn:
                for i in range(90):
                    true_ret = float(rng.normal(0.0, 0.025))
                    pred_mu = 0.65 * true_ret + float(rng.normal(0.0, 0.008))
                    raw_q = (100.0 * np.exp(pred_mu + z_grid * 0.008)).tolist()
                    realized = 100.0 * float(np.exp(true_ret))
                    conn.execute(
                        """
                        INSERT INTO ci_forecasts (
                            forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                            origin_ts, target_due_ts, template_id, origin_spot,
                            raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                            realized_spot, resolved_at, pinball_loss, rw_pinball_loss, covered_80,
                            outcome_status, matched_mark_ts, horizon_contract_version, checkpoint_sha256
                        ) VALUES (?, 'TEST', 'intraday_2h', 24, 300, ?, ?, 'T4', 100.0, ?, ?, '{}', ?, ?, 0.01, 0.015, 0,
                                  'scored', ?, 'v2_nyse_sessions_causal_mark', 'test_ckpt_sha')
                        """,
                        (f"fc-{i}", now_utc.isoformat(), now_utc.isoformat(), json.dumps(raw_q), json.dumps(raw_q), realized, now_utc.isoformat(), now_utc.isoformat()),
                    )
                conn.commit()
            res = recalibrate_ci_state_from_history(db_p, now_utc=now_utc)
            self.assertEqual(res["updated"], 1)
            hz_info = res["horizons"][0]
            self.assertGreater(hz_info["rank_ic"], 0.40)
            self.assertGreater(hz_info["rank_weight"], 0.25)
            self.assertGreater(hz_info["platt_brier_skill"], 0.15)


if __name__ == "__main__":
    unittest.main()
