"""Comprehensive Frontier SOTA Verification Suite (Part 2):
- Track A1: Apex Option/Equity Risk Unlock (BUG-APEX-1/2), Stop-Adjusted Risk-Per-Contract Vol-Parity,
  Gamma-Rent Theta Cap, All-In 1-Day Break-Even Convexity (fail-closed on 0 sigma), Full-Revaluation
  SPY Factor Delta & Unified Beta/Cluster Maps, PDT Partial-Fill & Overnight close->open Fix.
- Track A2: All 5 Mamba-3 CI Calibration Fixes (BUG-CI-1 15m/3d gap bound + purge_corrupted_gap_forecasts,
  BUG-CI-2 multi-session >=300-bucket window, BUG-CI-3 decoupled T0 benchmark, BUG-CI-4 composite utility,
  BUG-CI-5 T4 daily_5d RevIN anchor), Horizon-Matched Top-25 CMAR Analogs, 48-Symbol Core+Dynamic Coverage.
- Track A3 (Governor): OSINT clean veto-free Apex unlock (BUG-APEX-3), price_hurst_dfa vs rough_vol_hurst
  separation (BUG-APEX-5), IREN/WULF crypto_miners_beta anti-tilt unification.
- SOTA-2: Multi-Horizon Mamba-3 Hedge Ensemble, Multi-Horizon Coherence, Vol-Term Median, Dip-Intercept Pegging.
- SOTA-4: Analog-Conditioned Local Conformal Prediction (Kernel CQR-ACI).
- SOTA-5: Decorrelated Log-Likelihood Ratio (LLR) Evidence Fusion & Regime-Adaptive Discounted LinTS Bandit.
- SOTA-6: Marchenko-Pastur RMT Eigenvalue-Denoised Clusters & Full-BSM Correlated Portfolio Stress CVaR.

100% offline/mocked, Account YOUR_RH_ACCOUNT_ID ONLY (never crypto YOUR_CRYPTO_ACCOUNT_ID), zero live broker writes,
and zero warnings under `python -W always` in BOTH `.venv-control` (Python 3.10) and `.venv-ci` (Python 3.12 + CUDA).
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trading_control.behavioral_governor import (
    BANDIT_FEATURE_NAMES,
    ContextualLinTSBandit,
    compute_decorrelated_llr_confluence,
    compute_option_convexity_efficiency,
    evaluate_behavioral_tilt_state,
    evaluate_equity_apex_alignment,
    evaluate_option_confluence_and_apex,
)
from trading_control.ci_foundation_engine import (
    AdaptiveConformalCalibrator,
    CIFoundationEngine,
    CrossTickerAnalogIndex,
    LocalKernelConformalCalibrator,
    blend_hedge_quantile_paths,
    build_t4_analog_covariates,
    compute_hedge_template_weights,
    compute_local_conformal_scale,
    compute_multi_horizon_coherence,
    compute_template_composite_utility,
    ensure_ci_tables,
    grade_matured_forecasts,
    load_ci_calibration_state,
    load_ci_signals_map,
    prices_to_shifted_log_manifold,
    purge_corrupted_gap_forecasts,
    recalibrate_ci_state_from_history,
    slice_analog_for_horizon,
    upsert_ci_calibration_state,
)
from trading_control.ledger import Ledger
from trading_control.option_sim_tracker import ensure_option_sim_tables
from trading_control.pdt_and_settlement import PDTGovernor, SettlementLotClassifier
from trading_control.portfolio_greeks import (
    CRYPTO_MINERS_BETA_CLUSTER,
    DEFAULT_SYMBOL_BETAS,
    PortfolioGreekEngine,
    calculate_cvar_kelly_sizing,
    compute_gamma_rent_ratio,
    compute_option_spy_factor_delta_usd,
    compute_rmt_eigen_clusters,
    evaluate_portfolio_stress_cvar,
    load_rmt_clusters_from_db,
    resolve_symbol_beta,
    resolve_symbol_cluster,
)
from trading_control.risk import RiskManager
from trading_control.types import OrderIntent


class TestMamba3CalibrationAndSOTA2And4(unittest.TestCase):
    """Covers Track A2 (BUG-CI-1..5), SOTA-2 Hedge Ensemble + Multi-Horizon, and SOTA-4 Kernel CQR-ACI."""

    def test_01_bug_ci_1_strict_15m_intraday_bound_and_purge_corrupted_gap_forecasts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "tm_ci1.db"
            ensure_ci_tables(db_p)
            # 1) Holiday-gap test: Nov 25 14:30 UTC forecast due 15:30 UTC, ONLY Nov 27 bar available (48h later)
            orig_iso = "2026-11-25T14:30:00+00:00"
            due_iso = "2026-11-25T15:30:00+00:00"
            q9 = [11.8, 11.9, 12.0, 12.1, 12.2, 12.3, 12.4, 12.5, 12.6]
            with closing(sqlite3.connect(db_p)) as conn, conn:
                conn.execute(
                    """
                    INSERT INTO ci_forecasts (
                        forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                        origin_ts, target_due_ts, template_id, origin_spot,
                        raw_quantiles_json, cal_quantiles_json, analog_summary_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "fc-holiday-gap",
                        "AAL",
                        "intraday_1h",
                        12,
                        300,
                        orig_iso,
                        due_iso,
                        "T2",
                        12.20,
                        json.dumps(q9),
                        json.dumps(q9),
                        json.dumps({"t0_quantiles": q9}),
                    ),
                )
            # Supply ONLY a bar 48h later (Nov 27 14:30 UTC) — MUST NOT match!
            res_gap = grade_matured_forecasts(
                mem_db_path=db_p,
                intraday_bars={"AAL": [{"as_of": "2026-11-27T14:30:00+00:00", "close": 14.50}]},
                spots={"AAL": 14.50},
                now_utc=datetime(2026, 11, 27, 15, 0, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(res_gap["graded"], 0)
            with closing(sqlite3.connect(db_p)) as conn:
                row = conn.execute(
                    "SELECT realized_spot, pinball_loss FROM ci_forecasts WHERE forecast_id='fc-holiday-gap'"
                ).fetchone()
            self.assertIsNone(row[0])
            self.assertIsNone(row[1])

            # 2a) R5 strict causal tolerance: +5m future bar (15:35) MUST NOT grade a 15:30 maturity!
            res_future = grade_matured_forecasts(
                mem_db_path=db_p,
                intraday_bars={"AAL": [{"bar_end_ts": "2026-11-25T15:35:00+00:00", "as_of": "2026-11-25T15:35:00+00:00", "close": 12.99}]},
                now_utc=datetime(2026, 11, 25, 15, 45, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(res_future["graded"], 0)

            # 2b) Causal 5m bar closing exactly at target maturity (15:25->15:30) MUST match cleanly
            res_ok = grade_matured_forecasts(
                mem_db_path=db_p,
                intraday_bars={"AAL": [{"bar_start_ts": "2026-11-25T15:25:00+00:00", "bar_end_ts": "2026-11-25T15:30:00+00:00", "as_of": "2026-11-25T15:30:00+00:00", "close": 12.35}]},
                now_utc=datetime(2026, 11, 25, 15, 45, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(res_ok["graded"], 1)
            with closing(sqlite3.connect(db_p)) as conn:
                row = conn.execute(
                    "SELECT realized_spot, pinball_loss FROM ci_forecasts WHERE forecast_id='fc-holiday-gap'"
                ).fetchone()
            self.assertAlmostEqual(float(row[0]), 12.35, places=4)
            self.assertIsNotNone(row[1])

            # 3) Test purge_corrupted_gap_forecasts detects BOTH extreme >12% return AND collapsed-gap cluster
            # without touching clean Nov 27 rows
            with closing(sqlite3.connect(db_p)) as conn, conn:
                for i in range(10):
                    o_dt = datetime(2026, 11, 25, 14, 30, tzinfo=timezone.utc) + timedelta(minutes=5 * i)
                    d_dt = o_dt + timedelta(hours=1)
                    # All 10 rows collapsed to identical Nov 27 open bar 12.5992 (+3% ret) resolved 3 days later
                    conn.execute(
                        """
                        INSERT INTO ci_forecasts (
                            forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                            origin_ts, target_due_ts, template_id, origin_spot,
                            raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                            realized_spot, resolved_at, pinball_loss, rw_pinball_loss, covered_80
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"fc-coll-{i}",
                            "IREN",
                            "intraday_1h",
                            12,
                            300,
                            o_dt.isoformat(),
                            d_dt.isoformat(),
                            "T2",
                            12.10 + 0.02 * i,
                            json.dumps(q9),
                            json.dumps(q9),
                            json.dumps({"t0_quantiles": q9}),
                            12.5992,
                            "2026-11-29T01:08:00+00:00",
                            0.015,
                            0.012,
                            1,
                        ),
                    )
                # Extreme +18.8% intraday row
                conn.execute(
                    """
                    INSERT INTO ci_forecasts (
                        forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                        origin_ts, target_due_ts, template_id, origin_spot,
                        raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                        realized_spot, resolved_at, pinball_loss, rw_pinball_loss, covered_80
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "fc-extreme",
                        "MARA",
                        "intraday_1h",
                        12,
                        300,
                        "2026-11-25T14:30:00+00:00",
                        "2026-11-25T15:30:00+00:00",
                        "T2",
                        5.00,
                        json.dumps(q9),
                        json.dumps(q9),
                        json.dumps({"t0_quantiles": q9}),
                        5.94,
                        "2026-11-29T01:08:00+00:00",
                        0.09,
                        0.08,
                        0,
                    ),
                )
                # Clean Nov 27 rows with distinct realized spots
                for j in range(6):
                    o_dt = datetime(2026, 11, 27, 14, 30, tzinfo=timezone.utc) + timedelta(minutes=5 * j)
                    d_dt = o_dt + timedelta(hours=1)
                    conn.execute(
                        """
                        INSERT INTO ci_forecasts (
                            forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                            origin_ts, target_due_ts, template_id, origin_spot,
                            raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                            realized_spot, resolved_at, pinball_loss, rw_pinball_loss, covered_80
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"fc-clean-{j}",
                            "NVDA",
                            "intraday_1h",
                            12,
                            300,
                            o_dt.isoformat(),
                            d_dt.isoformat(),
                            "T2",
                            140.0 + 0.1 * j,
                            json.dumps(q9),
                            json.dumps(q9),
                            json.dumps({"t0_quantiles": q9}),
                            140.5 + 0.3 * j,
                            (d_dt + timedelta(minutes=5)).isoformat(),
                            0.004,
                            0.006,
                            1,
                        ),
                    )
            dry = purge_corrupted_gap_forecasts(db_p, dry_run=True)
            self.assertEqual(dry["purged"], 11)
            self.assertEqual(dry["affected_dates"], ["2026-11-25"])
            applied = purge_corrupted_gap_forecasts(db_p, dry_run=False)
            self.assertEqual(applied["purged"], 11)
            with closing(sqlite3.connect(db_p)) as conn:
                clean_rem = conn.execute(
                    "SELECT COUNT(*) FROM ci_forecasts WHERE symbol='NVDA' AND pinball_loss IS NOT NULL"
                ).fetchone()[0]
                purged_rem = conn.execute(
                    "SELECT COUNT(*) FROM ci_forecasts WHERE symbol IN ('IREN','MARA') AND pinball_loss IS NOT NULL"
                ).fetchone()[0]
            self.assertEqual(clean_rem, 6)
            self.assertEqual(purged_rem, 0)

    def test_02_bug_ci_2_multisession_window_and_bug_ci_3_decoupled_t0_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "tm_ci23.db"
            ensure_ci_tables(db_p)
            # Insert 8 trading sessions * 45 buckets/day = 360 buckets so multi-session window preserves >= 300 buckets
            # and verify T0 unshifted benchmark (`t0_quantiles`) is used even when template cal_q is wider/tighter.
            z9 = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816])
            rows_ins = []
            sessions = [
                "2026-11-16",
                "2026-11-17",
                "2026-11-18",
                "2026-11-19",
                "2026-11-20",
                "2026-11-23",
                "2026-11-24",
                "2026-11-25",
            ]
            for d_idx, ds in enumerate(sessions):
                base_dt = datetime.fromisoformat(f"{ds}T14:35:00+00:00")
                for b_idx in range(42):
                    odt = base_dt + timedelta(minutes=5 * b_idx)
                    ddt = odt + timedelta(hours=1)
                    s0 = 100.0
                    # Template accurately predicts +0.6% drift; unshifted T0 centered at 100.0
                    cal_q = (s0 * np.exp(0.006 + z9 * 0.008)).tolist()
                    t0_q = (s0 * np.exp(z9 * 0.012)).tolist()
                    realized = 100.65 if (b_idx % 5 != 0) else 99.90
                    rows_ins.append(
                        (
                            f"fc-{d_idx}-{b_idx}",
                            "AAPL",
                            "intraday_1h",
                            12,
                            300,
                            odt.isoformat(),
                            ddt.isoformat(),
                            "T2",
                            s0,
                            json.dumps(cal_q),
                            json.dumps(cal_q),
                            json.dumps({"t0_quantiles": t0_q}),
                            realized,
                            (ddt + timedelta(minutes=2)).isoformat(),
                            0.0025,
                            0.0050,
                            1,
                            "scored",
                            ddt.isoformat(),
                            "v2_nyse_sessions_causal_mark",
                            "test_ckpt_sha",
                        )
                    )
            # Add one brand-new ungraded row to trigger grade_matured_forecasts calibration update
            last_o = datetime(2026, 11, 25, 18, 30, tzinfo=timezone.utc)
            last_d = last_o + timedelta(hours=1)
            t0_last = (100.0 * np.exp(z9 * 0.012)).tolist()
            cal_last = (100.0 * np.exp(0.006 + z9 * 0.008)).tolist()
            rows_ins.append(
                (
                    "fc-live-trigger",
                    "AAPL",
                    "intraday_1h",
                    12,
                    300,
                    last_o.isoformat(),
                    last_d.isoformat(),
                    "T2",
                    100.0,
                    json.dumps(cal_last),
                    json.dumps(cal_last),
                    json.dumps({"t0_quantiles": t0_last}),
                    None,
                    None,
                    None,
                    None,
                    None,
                    "pending",
                    None,
                    "v2_nyse_sessions_causal_mark",
                    "test_ckpt_sha",
                )
            )
            with closing(sqlite3.connect(db_p)) as conn, conn:
                conn.executemany(
                    """
                    INSERT INTO ci_forecasts (
                        forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                        origin_ts, target_due_ts, template_id, origin_spot,
                        raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                        realized_spot, resolved_at, pinball_loss, rw_pinball_loss, covered_80,
                        outcome_status, matched_mark_ts, horizon_contract_version, checkpoint_sha256
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_ins,
                )
            res = grade_matured_forecasts(
                mem_db_path=db_p,
                intraday_bars={"AAPL": [{"as_of": last_d.isoformat(), "close": 100.62}]},
                now_utc=last_d + timedelta(minutes=3),
            )
            self.assertEqual(res["graded"], 1)
            cal = load_ci_calibration_state(db_p, now_utc=last_d + timedelta(minutes=3))
            t2_st = cal[("T2", "intraday_1h")]
            # Must retain balanced multi-session window >= 300 buckets (NOT truncated to 60!)
            self.assertGreaterEqual(int(t2_st["resolved_n"]), 300)
            self.assertGreater(float(t2_st["crps_skill"]), 0.0)
            # Confirm graded row evaluated against decoupled t0_quantiles
            with closing(sqlite3.connect(db_p)) as conn:
                pb, rw_pb = conn.execute(
                    "SELECT pinball_loss, rw_pinball_loss FROM ci_forecasts WHERE forecast_id='fc-live-trigger'"
                ).fetchone()
            self.assertLess(float(pb), float(rw_pb))

    def test_03_bug_ci_5_t4_revin_covariate_scale_anchor(self) -> None:
        # 120 daily closes trending smoothly around $13.61 (IREN-like volatile stock)
        rng = np.random.default_rng(11)
        closes = 12.0 * np.exp(np.cumsum(rng.normal(0.001, 0.04, size=120)))
        anchor_spot = float(closes[-1])
        y_man, _ = prices_to_shifted_log_manifold(closes, anchor_spot=anchor_spot)
        # Analog return envelope [3, 5] for daily_5d
        env_ret = np.array(
            [
                [-0.02, -0.04, -0.05, -0.06, -0.07],
                [0.01, 0.02, 0.03, 0.04, 0.05],
                [0.04, 0.07, 0.10, 0.12, 0.15],
            ],
            dtype=np.float64,
        )
        env_hist, env_fut = build_t4_analog_covariates(y_man, closes, env_ret, horizon=5)
        self.assertEqual(env_hist.shape, (3, 120))
        self.assertEqual(env_fut.shape, (3, 5))
        # Crucial RevIN invariant: std(env_hist[1]) must match std(y_man) closely (no 5x-15x scale explosion!)
        std_y = float(np.std(y_man))
        std_env = float(np.std(env_hist[1]))
        ratio = std_env / max(std_y, 1e-6)
        self.assertGreater(ratio, 0.70)
        self.assertLess(ratio, 1.35)
        # Future anchor continuity at horizon start: env_fut[1, 0] == y_man[-1] + 10*ln(1 + 0.01)
        expected_f0 = float(y_man[-1]) + 10.0 * math.log(1.01)
        self.assertAlmostEqual(float(env_fut[1, 0]), expected_f0, places=3)

    def test_04_bug_ci_4_and_sota2_hedge_ensemble_coherence_and_top25_analogs(self) -> None:
        now_utc = datetime.now(timezone.utc)
        t2_row = {
            "scope_key": "T2",
            "horizon_key": "daily_5d",
            "updated_at": now_utc.isoformat(),
            "resolved_n": 90,
            "crps_skill": 0.05,
            "brier_skill": 0.02,
            "platt_brier_skill": 0.04,
            "empirical_coverage_80": 0.80,
            "rank_ic": 0.12,
        }
        t4_row = {
            "scope_key": "T4",
            "horizon_key": "daily_5d",
            "updated_at": now_utc.isoformat(),
            "resolved_n": 90,
            "crps_skill": 0.06,
            "brier_skill": 0.18,
            "platt_brier_skill": 0.42,
            "empirical_coverage_80": 0.81,
            "rank_ic": 0.498,
        }
        t1_bad = {
            "scope_key": "T1",
            "horizon_key": "daily_5d",
            "updated_at": now_utc.isoformat(),
            "resolved_n": 90,
            "crps_skill": -0.35,
            "brier_skill": -0.15,
            "platt_brier_skill": -0.10,
            "empirical_coverage_80": 0.55,
            "rank_ic": -0.05,
        }
        u2, d2 = compute_template_composite_utility(t2_row)
        u4, d4 = compute_template_composite_utility(t4_row)
        u1, d1 = compute_template_composite_utility(t1_bad)
        self.assertTrue(d2 and d4)
        self.assertFalse(d1)
        self.assertGreater(u4, u2)

        hw = compute_hedge_template_weights({"T1": t1_bad, "T2": t2_row, "T4": t4_row}, now_utc=now_utc)
        self.assertAlmostEqual(sum(hw.values()), 1.0, places=3)
        self.assertIn("T4", hw)
        self.assertGreater(hw["T4"], hw.get("T2", 0.0))
        self.assertNotIn("T1", hw)

        # Log-quantile Wasserstein barycenter preserves monotonicity
        q_t2 = np.linspace(95.0, 105.0, 9)
        q_t4 = np.linspace(98.0, 112.0, 9)
        blended = blend_hedge_quantile_paths({"T2": q_t2, "T4": q_t4}, {"T2": 0.30, "T4": 0.70})
        self.assertEqual(blended.shape, (9,))
        self.assertTrue(np.all(np.diff(blended) >= 0.0))
        self.assertGreater(blended[4], q_t2[4])
        self.assertLess(blended[4], q_t4[4])

        # Multi-horizon coherence across 30m/1h/2h/5d
        bull_hz = {
            "intraday_30m": {"directional_weight": 0.4, "rank_ic": 0.25, "calibrated_continuation_prob": 0.65, "spot": 100.0, "q50": 100.8},
            "intraday_1h": {"directional_weight": 0.5, "rank_ic": 0.30, "calibrated_continuation_prob": 0.68, "spot": 100.0, "q50": 101.2},
            "intraday_2h": {"directional_weight": 0.5, "rank_ic": 0.32, "calibrated_continuation_prob": 0.70, "spot": 100.0, "q50": 101.6},
            "daily_5d": {"directional_weight": 0.6, "rank_ic": 0.45, "calibrated_continuation_prob": 0.72, "spot": 100.0, "q50": 104.5},
        }
        coh = compute_multi_horizon_coherence(bull_hz)
        self.assertGreater(coh, 0.35)
        self.assertLessEqual(coh, 1.0)
        # All-shadow returns 0.0
        shadow_hz = {
            "intraday_1h": {"directional_weight": 0.0, "rank_weight": 0.0, "effective_weight": 0.0, "rank_ic": 0.0, "continuation_prob": 0.90}
        }
        self.assertEqual(compute_multi_horizon_coherence(shadow_hz), 0.0)

        # Top-25 horizon-matched analog slicing (30m=6, 1h=12, 2h=24) preserves exact forward_return
        paths = np.linspace(0.002, 0.05, 24)[None, :] * np.linspace(0.5, 1.5, 25)[:, None]
        analog_raw = {
            "analog_n": 25,
            "_twin_paths_norm": paths.astype(np.float32),
            "_twin_weights": np.full(25, 1.0 / 25.0),
            "_twin_meta": [(f"SYM{i}", "2026-11-10T15:00:00+00:00", 0.9 - 0.01 * i, 0.85) for i in range(25)],
        }
        s30 = slice_analog_for_horizon(analog_raw, 6, top_twins=25)
        s2h = slice_analog_for_horizon(analog_raw, 24, top_twins=25)
        self.assertEqual(len(s30["analog_top_matches"]), 25)
        self.assertEqual(len(s2h["analog_top_matches"]), 25)
        self.assertIn("forward_return", s30["analog_top_matches"][0])
        self.assertGreater(s2h["analog_top_matches"][0]["forward_return"], s30["analog_top_matches"][0]["forward_return"])

    def test_05_sota4_local_kernel_cqr_aci_widens_high_dispersion_and_tightens_low_vol(self) -> None:
        base_q = np.array([98.0, 98.6, 99.1, 99.6, 100.0, 100.4, 100.9, 101.4, 102.0])
        cal_base = AdaptiveConformalCalibrator(conformal_offset_log=0.15)
        cal_loc = LocalKernelConformalCalibrator(conformal_offset_log=0.15)
        # Backward compatibility: with no local context, LocalKernelConformalCalibrator matches global ACI identically
        np.testing.assert_allclose(cal_loc.apply(base_q), cal_base.apply(base_q), rtol=1e-6)

        # High-dispersion momentum rocket (IREN 130% IV) gets wider cone than low-vol ETF (SPY 18% IV)
        m_high = compute_local_conformal_scale(
            analog_mfe_p75=0.09,
            analog_mae_p25=-0.07,
            realized_vol=0.012,
            baseline_vol=0.005,
            raw_quantiles_9=base_q,
            analog_n=25,
            analog_mean_cosine=0.82,
        )
        m_low = compute_local_conformal_scale(
            analog_mfe_p75=0.012,
            analog_mae_p25=-0.010,
            realized_vol=0.003,
            baseline_vol=0.005,
            raw_quantiles_9=base_q,
            analog_n=25,
            analog_mean_cosine=0.82,
        )
        self.assertGreater(m_high, 1.25)
        self.assertLess(m_low, 0.95)
        q_high = cal_loc.apply(base_q, local_scale_mult=m_high)
        q_low = cal_loc.apply(base_q, local_scale_mult=m_low)
        self.assertGreater(q_high[-1] - q_high[0], q_low[-1] - q_low[0])
        # Kernel CQR finite-sample margin widens interval when high-similarity twins missed outer cone
        cqr_q = cal_loc.apply_kernel_cqr(
            base_q,
            neighbor_nonconformity_logs=[0.015, 0.020, 0.025, 0.030, 0.035, 0.018, 0.022],
            neighbor_similarities=[0.92, 0.90, 0.88, 0.85, 0.83, 0.80, 0.78],
        )
        self.assertGreater(cqr_q[-1] - cqr_q[0], cal_base.apply(base_q)[-1] - cal_base.apply(base_q)[0])
        self.assertTrue(np.all(np.diff(cqr_q) >= 0.0))

    def test_06_load_ci_signals_map_exposes_sota2_coherence_vol_median_and_dip_fields(self) -> None:
        now_utc = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "tm_load.db"
            ensure_ci_tables(db_p)
            for hz in ("intraday_30m", "intraday_1h", "daily_5d"):
                upsert_ci_calibration_state(
                    db_p,
                    {
                        "scope_key": "T4",
                        "horizon_key": hz,
                        "updated_at": now_utc.isoformat(),
                        "conformal_offset_log": 0.05,
                        "resolved_n": 120,
                        "crps_skill": 0.05,
                        "brier_skill": 0.14,
                        "empirical_coverage_80": 0.80,
                        "rank_ic": 0.35,
                        "effective_weight": 0.55,
                        "promotion_mode": "CALIBRATED_LIVE",
                        "platt_a": 0.80,
                        "platt_b": 0.0,
                        "platt_brier_skill": 0.18,
                        "rank_weight": 0.30,
                    },
                )
            with closing(sqlite3.connect(db_p)) as conn, conn:
                for hz, v_cur, v_q50, sdp, q30s in (
                    ("intraday_30m", 0.0035, 0.0042, 0.68, 98.80),
                    ("intraday_1h", 0.0035, 0.0040, 0.44, 99.40),
                    ("daily_5d", 0.032, 0.038, 0.30, 96.50),
                ):
                    conn.execute(
                        """
                        INSERT INTO ci_tactical_signals (
                            symbol, horizon_key, as_of, template_id, spot,
                            q10, q20, q30, q40, q50, q60, q70, q80, q90,
                            vol_current, vol_q10, vol_q50, vol_q90,
                            quantile_skew_ratio, continuation_prob, short_dip_prob, q30_short, q50_short,
                            analog_n, analog_win_rate, analog_median_ret, analog_mfe_p75, analog_mae_p25,
                            analog_top_matches_json, crps_skill, brier_skill, empirical_coverage_80,
                            resolved_n, effective_weight, promotion_mode, latency_ms,
                            hedge_weights_json, local_conformal_mult
                        ) VALUES (
                            'NVDA', ?, ?, 'T4', 100.0,
                            97.0, 98.0, 99.0, 100.2, 101.5, 102.3, 103.1, 104.0, 105.5,
                            ?, ?, ?, ?,
                            1.3, 0.66, ?, ?, 100.1,
                            25, 0.64, 0.015, 0.04, -0.015,
                            '[{"symbol":"AMD","forward_return":0.025}]', 0.05, 0.14, 0.80,
                            120, 0.55, 'CALIBRATED_LIVE', 12.0,
                            '{"T4":0.65,"T2":0.35}', 1.12
                        )
                        """,
                        (hz, now_utc.isoformat(), v_cur, v_q50 * 0.8, v_q50, v_q50 * 1.2, sdp, q30s),
                    )
            sig_map = load_ci_signals_map(db_p, now_utc=now_utc)
            nv = sig_map["NVDA"]
            self.assertGreater(nv["ci_multi_horizon_coherence"], 0.25)
            # Annualized median vol_q50 around ~0.58 (58% IV)
            self.assertGreater(nv["ci_vol_q50_median"], 0.40)
            self.assertLess(nv["ci_vol_q50_median"], 0.80)
            # Dip-intercept prefers intraday_30m (short_dip_prob=0.68, q30_short=98.80)
            self.assertEqual(nv["ci_short_dip_horizon"], "intraday_30m")
            self.assertAlmostEqual(nv["ci_short_dip_prob"], 0.68, places=3)
            self.assertAlmostEqual(nv["ci_q30_short"], 98.80, places=2)
            self.assertEqual(nv["hedge_weights"], {"T4": 0.65, "T2": 0.35})
            self.assertAlmostEqual(nv["local_conformal_mult"], 1.12, places=3)


class TestTrackA1RiskGreeksPDTAndSOTA5And6(unittest.TestCase):
    """Covers Track A1 (Apex Risk, Vol-Parity, Gamma-Rent Theta, Full-Reval SPY Delta, PDT),
    Track A3 Governor (BUG-APEX-3/5), SOTA-5 (Decorrelated LLR & LinTS Bandit), and SOTA-6 (RMT & Stress CVaR)."""

    def test_07_bug_apex_1_and_2_risk_honors_14pct_apex_and_bull_3pos_28pct_equity(self) -> None:
        from trading_control.discovery_store import DiscoveryStore
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            DiscoveryStore(root / "discovery.db").set(
                "news_health", {"status": "healthy", "observed_at": "2026-11-30T15:30:00+00:00"}
            )
            ledger = Ledger(root / "control.db")
            cfg = {
                "mode": "live",
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "cash_reserve_fraction": 0.05,
                "cash_floor_usd": 1000.0,
                "cash_floor_nav_fraction": 0.30,
                "active_options_pool_nav_fraction": 0.70,
                "option_risk_fraction": 0.08,
                "option_risk_max_fraction": 0.12,
                "apex_option_risk_max_fraction": 0.14,
                "options_loss_fraction": 0.70,
                "options_continuation_padding_usd": 1000.0,
                "options_continuation_padding_fraction": 0.30,
                "production_risk_fraction": 0.03,
                "pilot_risk_fraction": 0.02,
                "absolute_risk_fraction": 0.04,
                "aggregate_risk_fraction": 0.25,
                "issuer_fraction": 0.20,
                "theme_fraction": 0.35,
                "max_positions": 25,
                "max_spread_pct": 0.05,
                "option_max_spread_pct": 0.08,
                "quote_max_age_seconds": 60,
                "option_quote_max_age_seconds": 300,
                "account_max_age_seconds": 60,
                "intraday_margin_min_equity_usd": 2000.0,
                "high_score_equity_max_positions": 2,
                "high_score_equity_max_nav_fraction": 0.16,
                "high_score_equity_bull_max_positions": 3,
                "high_score_equity_bull_max_nav_fraction": 0.28,
            }
            from trading_control.cli import authorize_policy
            authorize_policy(
                ledger,
                cfg,
                version="mom_v1",
                asset="option",
                strategy_id="level2_options_momentum",
                status="production",
                reference="mamba3_test_07_opt",
            )
            ledger.register_model("eq_mom_v1", "production", {"walk_forward_mean": 0.04, "walk_forward_signals": 50})
            rm = RiskManager(cfg, ledger)
            now_dt = datetime(2026, 11, 30, 15, 30, tzinfo=timezone.utc)
            now_s = now_dt.isoformat()
            exp_s = (now_dt + timedelta(minutes=5)).isoformat()
            # 1) Apex Option at 13.5% NAV ($448 on $3,319 NAV) MUST PASS when is_apex_aligned=True
            intent_apex = OrderIntent(
                ref_id="apex-opt-1",
                account_number="YOUR_RH_ACCOUNT_ID",
                strategy_id="level2_options_momentum",
                model_version="mom_v1",
                symbol="NVDA",
                asset="option",
                side="buy",
                effect="open",
                quantity=1,
                limit_price=4.48,
                planned_loss=448.0,
                maximum_loss=448.0,
                expected_net_profit=28.0,
                theme="semis",
                generated_at=now_s,
                expires_at=exp_s,
                quote={"symbol": "NVDA", "bid": 4.44, "ask": 4.50, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False, "dte": 21, "option_type": "call", "delta": 0.48, "theta": -0.04, "gamma": 0.03, "spot": 140.0, "iv": 0.55, "strike_price": 140.0},
                legs=({"option_id": "cid-nvda-140c", "side": "buy", "position_effect": "open", "ratio_quantity": 1, "option_type": "call"},),
            )
            acct_apex = {
                "equity": 3319.37,
                "cash": 2639.13,
                "buying_power": 2639.13,
                "observed_at": now_s,
                "complete": True,
                "exposure_complete": True,
                "options_centric_mode": True,
                "is_apex_aligned": True,
                "apex_option_risk_fraction": 0.14,
                "dynamic_option_risk_fraction": 0.14,
                "dynamic_options_loss_fraction": 0.70,
                "dynamic_aggregate_risk_fraction": 0.70,
                "market_regime": "BULL_EXPANSION",
                "planned_risk": 0.0,
                "positions": {},
                "option_positions": {},
            }
            dec_apex = rm.evaluate(intent_apex, acct_apex, now=now_dt)
            self.assertTrue(dec_apex.allowed, f"Expected Apex 13.5% option to pass, got: {dec_apex.reason}")

            # Non-Apex at 13.5% NAV MUST still be rejected!
            acct_std = {**acct_apex, "is_apex_aligned": False, "dynamic_option_risk_fraction": 0.12}
            dec_std = rm.evaluate(intent_apex, acct_std, now=now_dt)
            self.assertFalse(dec_std.allowed)

            # 2) BULL_EXPANSION high_score_equity_intraday honors 3rd position & 28% NAV sleeve
            ledger.set("intraday_sniper_equities", {"NVDA": {"opened_at": now_s}, "AMD": {"opened_at": now_s}})
            acct_bull_eq = {
                "equity": 3319.37,
                "cash": 2639.13,
                "buying_power": 2639.13,
                "observed_at": now_s,
                "complete": True,
                "exposure_complete": True,
                "market_regime": "BULL_EXPANSION",
                "is_apex_aligned": True,
                "apex_equity_size_mult": 1.30,
                "planned_risk": 0.0,
                "positions": {
                    "NVDA": {"quantity": 2, "market_value": 280.0, "sellable": 2},
                    "AMD": {"quantity": 2, "market_value": 280.0, "sellable": 2},
                },
                "option_positions": {},
            }
            intent_eq3 = OrderIntent(
                ref_id="eq-bull-3",
                account_number="YOUR_RH_ACCOUNT_ID",
                strategy_id="high_score_equity_intraday",
                model_version="eq_mom_v1",
                symbol="PLTR",
                asset="equity",
                side="buy",
                effect="open",
                quantity=4,
                limit_price=70.0,
                planned_loss=10.0,
                maximum_loss=280.0,
                expected_net_profit=8.0,
                stop_price=67.5,
                theme="software",
                generated_at=now_s,
                expires_at=exp_s,
                quote={"symbol": "PLTR", "bid": 69.95, "ask": 70.05, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False},
            )
            dec_eq_bull = rm.evaluate(intent_eq3, acct_bull_eq, now=now_dt)
            self.assertTrue(dec_eq_bull.allowed, f"Expected BULL 3rd equity within 28% sleeve to pass, got: {dec_eq_bull.reason}")

            # NEUTRAL_ROTATION keeps 2-position / 16% cap intact
            acct_neut_eq = {**acct_bull_eq, "market_regime": "NEUTRAL_ROTATION", "is_apex_aligned": False}
            dec_eq_neut = rm.evaluate(intent_eq3, acct_neut_eq, now=now_dt)
            self.assertFalse(dec_eq_neut.allowed)
            self.assertIn("max positions", dec_eq_neut.reason.lower())

    def test_08_vol_parity_zero_contract_fix_gamma_rent_theta_and_full_reval_spy_delta(self) -> None:
        nav = 3319.37
        # 1) High-IV winner (IREN $3.60, IV=1.29) under CAUTION (0.75) MUST admit q=1 (no 0-contract cliff!)
        q_iren = calculate_cvar_kelly_sizing(
            ev_net=18.0,
            max_loss=360.0,
            cvar_99=0.45,
            confidence=0.75,
            nav=nav,
            stop_loss_frac=0.25,
            option_iv=1.29,
            tilt_size_mult=0.75,
            apex_size_mult=1.0,
        )
        self.assertEqual(q_iren, 1)

        # Outlay above 12% NAV ($420) blocked for non-Apex, admitted for Apex (14% NAV = $464.71)
        q_non_apex = calculate_cvar_kelly_sizing(
            ev_net=24.0, max_loss=420.0, cvar_99=0.45, confidence=0.80, nav=nav,
            stop_loss_frac=0.25, option_iv=1.15, apex_size_mult=1.0,
        )
        q_apex = calculate_cvar_kelly_sizing(
            ev_net=24.0, max_loss=420.0, cvar_99=0.45, confidence=0.80, nav=nav,
            stop_loss_frac=0.25, option_iv=1.15, apex_size_mult=1.30,
        )
        self.assertEqual(q_non_apex, 0)
        self.assertEqual(q_apex, 1)

        # 2) Full-Revaluation SPY Factor Delta fixes IREN $15P (-$2,726 -> bounded <= 4x max loss)
        d_iren = compute_option_spy_factor_delta_usd(
            spot=12.86,
            strike=15.0,
            dte_days=27.0,
            iv=1.253,
            option_type="put",
            beta_spy=resolve_symbol_beta("IREN"),
            quantity=1.0,
            cost_basis=310.0,
            market_value=310.0,
            mark_price=3.10,
        )
        self.assertLess(d_iren, 0.0)
        self.assertLessEqual(abs(d_iren), 310.0 / 0.25 + 1e-2)  # <= $1,240 (NOT -$2,726!)
        self.assertIn("IREN", DEFAULT_SYMBOL_BETAS)
        self.assertEqual(resolve_symbol_cluster("IREN"), CRYPTO_MINERS_BETA_CLUSTER)
        self.assertEqual(resolve_symbol_cluster("WULF"), CRYPTO_MINERS_BETA_CLUSTER)

        # 3) Gamma-Rent Theta cap (0.0085 NAV) + Gamma-Rent ratio <= 1.40 + true gamma_1pct_pnl_usd
        gr_good = compute_gamma_rent_ratio(theta=-0.04, gamma=0.05, spot=100.0, iv=0.45)
        gr_bad = compute_gamma_rent_ratio(theta=-0.25, gamma=0.005, spot=100.0, iv=0.20)
        self.assertIsNotNone(gr_good)
        self.assertLess(gr_good, 1.40)
        self.assertIsNotNone(gr_bad)
        self.assertGreater(gr_bad, 1.40)

        eng = PortfolioGreekEngine({"theta_burn_pct_cap": 0.0085, "max_daily_theta_burn_fraction": 0.0045})
        g = eng.calculate_portfolio_greeks(
            {
                "option_positions": {
                    "c1": {
                        "symbol": "NVDA", "quantity": 1, "side": "long", "option_type": "call",
                        "strike_price": 140.0, "spot": 140.0, "iv": 0.55, "dte": 21,
                        "delta": 0.52, "gamma": 0.03, "theta": -0.08, "vega": 0.12,
                        "cost_basis": 300.0, "market_value": 300.0, "mark_price": 3.0,
                    }
                }
            }
        )
        self.assertGreater(g["gamma_1pct_pnl_usd"], 0.0)
        self.assertIn("gamma_1pct_usd", g)

    def test_09_pdt_partial_fill_quantity_and_overnight_close_then_open(self) -> None:
        # 1) Partial fill prefers cumulative_quantity (4) over ordered quantity (10)
        clf = SettlementLotClassifier(broker=None)
        lots = clf._reconstruct_lots_from_orders(
            "NVDA",
            account={},
            position_qty=4.0,
            session_date="2026-11-30",
            orders=[
                {
                    "id": "ord-pf-1",
                    "symbol": "NVDA",
                    "side": "buy",
                    "state": "partially_filled",
                    "quantity": "10",
                    "cumulative_quantity": "4",
                    "average_price": "140.00",
                    "created_at": "2026-11-30T14:40:00+00:00",
                }
            ],
        )
        self.assertEqual(len(lots), 1)
        self.assertAlmostEqual(lots[0].quantity, 4.0, places=4)

        # 2) Closing an overnight option position (`close`) then opening a new contract (`open`) is 0 FINRA day trades!
        pdt = PDTGovernor(db_path=None, account_number="YOUR_RH_ACCOUNT_ID")
        as_of_dt = datetime(2026, 11, 30, 19, 0, tzinfo=timezone.utc)
        orders_close_open = [
            {
                "id": "opt-close-overnight",
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "asset": "option",
                "chain_symbol": "IREN",
                "state": "filled",
                "created_at": "2026-11-30T14:35:00+00:00",
                "last_transaction_at": "2026-11-30T14:35:00+00:00",
                "processed_quantity": "1",
                "legs": [
                    {"option_id": "cid-iren-15p", "side": "sell", "position_effect": "close"}
                ],
            },
            {
                "id": "opt-open-fresh",
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "asset": "option",
                "chain_symbol": "IREN",
                "state": "filled",
                "created_at": "2026-11-30T16:10:00+00:00",
                "last_transaction_at": "2026-11-30T16:10:00+00:00",
                "processed_quantity": "1",
                "legs": [
                    {"option_id": "cid-iren-15p", "side": "buy", "position_effect": "open"}
                ],
            },
        ]
        rt = pdt.reconstruct_day_trades(orders=orders_close_open, as_of=as_of_dt)
        self.assertEqual(rt["total_day_trades"], 0)

        # Genuine open -> close same day STILL counts as 1 day trade!
        orders_open_close = [
            {
                "id": "opt-open-1",
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "asset": "option",
                "chain_symbol": "IREN",
                "state": "filled",
                "created_at": "2026-11-30T14:35:00+00:00",
                "last_transaction_at": "2026-11-30T14:35:00+00:00",
                "processed_quantity": "1",
                "legs": [{"option_id": "cid-iren-15p", "side": "buy", "position_effect": "open"}],
            },
            {
                "id": "opt-close-1",
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "asset": "option",
                "chain_symbol": "IREN",
                "state": "filled",
                "created_at": "2026-11-30T16:10:00+00:00",
                "last_transaction_at": "2026-11-30T16:10:00+00:00",
                "processed_quantity": "1",
                "legs": [{"option_id": "cid-iren-15p", "side": "sell", "position_effect": "close"}],
            },
        ]
        rt_true = pdt.reconstruct_day_trades(orders=orders_open_close, as_of=as_of_dt)
        self.assertEqual(rt_true["total_day_trades"], 1)

    def test_10_convexity_fail_closed_osint_apex_unlock_hurst_split_and_sota5_llr_bandit(self) -> None:
        # 1) Convexity strictly fails closed on opt_1d_sigma_usd <= 0
        zero_res = compute_option_convexity_efficiency(spot=0.0, iv=0.50, delta=0.50, bid=1.00, ask=1.02)
        self.assertFalse(zero_res["passed"])
        self.assertIn("invalid_zero_1d_sigma", zero_res["reason"])

        # Tight $0.01 safe-haven TLT call in BEAR_DEFENSIVE admitted when allow_tight_etf_convexity=True,
        # while TLT put stays strictly blocked!
        tlt_call = compute_option_convexity_efficiency(
            spot=88.0, iv=0.13, delta=0.50, gamma=0.06, theta=-0.015, bid=1.20, ask=1.21,
            allow_tight_etf_convexity=True, is_safe_haven_call_in_bear=True, option_type="call",
        )
        tlt_put = compute_option_convexity_efficiency(
            spot=88.0, iv=0.13, delta=-0.50, gamma=0.06, theta=-0.015, bid=1.20, ask=1.21,
            allow_tight_etf_convexity=True, is_safe_haven_call_in_bear=True, option_type="put",
        )
        self.assertTrue(tlt_call["passed"])
        self.assertFalse(tlt_put["passed"])

        # 2) BUG-APEX-3: Clean veto-free OSINT (bias=0.0, conf=0.55) satisfies osint_apex_ok & unlocks Apex!
        ci_strong = {
            "ci_rank_score": 1.10, "rank_weight": 0.35, "directional_weight": 0.45,
            "calibrated_continuation_prob": 0.66, "analog_win_rate": 0.62, "ci_multi_horizon_coherence": 0.65,
        }
        res_clean_osint = evaluate_option_confluence_and_apex(
            symbol="NVDA",
            option_type="call",
            macro_regime={"regime": "BULL_EXPANSION", "is_bullish": True, "is_bearish": False},
            l2_obi=0.22,
            fp_drift=0.06,
            price_hurst_dfa=0.63,
            rough_vol_hurst=0.14,  # Low rough_vol_hurst MUST NOT clobber price_hurst_dfa!
            net_nlp=0.72,
            osint_bias=0.0,
            osint_confidence=0.55,
            osint_risk_veto=False,
            ci_signal=ci_strong,
            bl_pq_edge_ratio=1.35,
            cmar_option_win_rate=0.68,
            snell_ev=7.5,
            gpu_mc_pop=0.54,
            gpu_pathwise_ev=6.2,
            t0_cont_edge=2.8,
            underlying_r1=0.015,
        )
        self.assertTrue(res_clean_osint["passed"])
        self.assertTrue(res_clean_osint["osint_apex_ok"])
        self.assertTrue(res_clean_osint["is_apex_aligned"])
        self.assertGreater(res_clean_osint["llr_total"], 1.0)
        self.assertGreater(res_clean_osint["llr_posterior_prob"], 0.70)
        self.assertEqual(len(res_clean_osint["llr_feature_vector"]), len(BANDIT_FEATURE_NAMES))

        # 3) SOTA-5 ContextualLinTSBandit persists to SQLite, learns regime rewards, and bounds kelly_mult in [0.75, 1.25]
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "tm_bandit.db"
            b1 = ContextualLinTSBandit(db_p, seed=42)
            # Cold-start credibility is neutral 1.0
            sc0 = b1.score_context("BULL_EXPANSION", res_clean_osint["llr_feature_vector"])
            self.assertAlmostEqual(sc0["bandit_kelly_mult"], 1.0, places=3)
            # Train positive payoff on mamba3_bl_pq + gpu_snell_ev in BULL_EXPANSION
            for _ in range(18):
                b1.update("BULL_EXPANSION", [1.5, 0.4, 0.2, 1.4, 0.5, 0.3], reward=1.8, persist=True)
                b1.update("BEAR_DEFENSIVE", [0.1, 1.6, 0.8, 0.3, 0.2, 0.4], reward=-1.5, persist=True)
            # Reload from SQLite in a fresh instance
            b2 = ContextualLinTSBandit(db_p, seed=42)
            sc_bull = b2.score_context("BULL_EXPANSION", [1.5, 0.4, 0.2, 1.4, 0.5, 0.3])
            sc_bear = b2.score_context("BEAR_DEFENSIVE", [0.1, 1.6, 0.8, 0.3, 0.2, 0.4])
            self.assertGreater(sc_bull["bandit_kelly_mult"], 1.05)
            self.assertLessEqual(sc_bull["bandit_kelly_mult"], 1.25)
            self.assertLess(sc_bear["bandit_kelly_mult"], 0.95)
            self.assertGreaterEqual(sc_bear["bandit_kelly_mult"], 0.75)

        # 4) Equity apex alignment respects brier_skill > 0 fallback & osint_risk_veto
        eq_ok = evaluate_equity_apex_alignment(
            probability=0.80,
            net_nlp=0.65,
            osint_bias=0.12,
            osint_confidence=0.75,
            ci_signal={"brier_skill": 0.12, "continuation_prob": 0.62},
            quant_mean_ret=0.02,
            l2_obi=0.10,
        )
        self.assertTrue(eq_ok["is_apex_aligned"])
        eq_veto = evaluate_equity_apex_alignment(
            probability=0.80, net_nlp=0.65, osint_risk_veto=True,
            ci_signal={"brier_skill": 0.12, "continuation_prob": 0.62}, quant_mean_ret=0.02,
        )
        self.assertFalse(eq_veto["is_apex_aligned"])
        self.assertTrue(eq_veto["osint_risk_veto"])

        # 5) Anti-tilt unifies WULF and IREN into crypto_miners_beta
        now_u = datetime(2026, 11, 30, 16, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            db_t = Path(td) / "tm_tilt_u.db"
            with closing(sqlite3.connect(db_t)) as conn, conn:
                ensure_option_sim_tables(conn)
                t_ex = (now_u - timedelta(minutes=5)).isoformat()
                conn.execute(
                    """
                    INSERT INTO option_sim_anchors (
                        anchor_id, contract_id, symbol, option_type, strike, expiration_date,
                        quantity, entry_ts, exit_ts, status, realized_pnl, exit_reason
                    ) VALUES ('a-wulf', 'c-wulf', 'WULF', 'put', 11.0, '2026-12-18', 1, ?, ?, 'closed', -65.0, 'protection_stop')
                    """,
                    (t_ex, t_ex),
                )
            st = evaluate_behavioral_tilt_state(db_t, account={"equity": 3300.0}, risk_marks={"day_start": 3320.0}, now_utc=now_u)
            self.assertIn(CRYPTO_MINERS_BETA_CLUSTER, st["blocked_clusters"])

    def test_11_sota6_marchenko_pastur_rmt_clusters_and_full_bsm_stress_cvar(self) -> None:
        rng = np.random.default_rng(42)
        t_obs = 200
        mkt = rng.normal(0.0, 0.018, t_obs)
        s_semi = rng.normal(0.0, 0.013, t_obs)
        s_ener = rng.normal(0.0, 0.013, t_obs)
        s_hlth = rng.normal(0.0, 0.013, t_obs)
        ret_mat = np.column_stack(
            [mkt + s_semi + rng.normal(0.0, 0.004, t_obs) for _ in range(4)]
            + [mkt + s_ener + rng.normal(0.0, 0.004, t_obs) for _ in range(4)]
            + [mkt + s_hlth + rng.normal(0.0, 0.004, t_obs) for _ in range(4)]
        )
        syms = ["NVDA", "AMD", "SMCI", "INTC", "XOM", "CVX", "COP", "SLB", "LLY", "NVO", "PFE", "MRK"]
        rmt = compute_rmt_eigen_clusters(ret_mat, syms)
        expected_lp = (1.0 + math.sqrt(len(syms) / float(t_obs))) ** 2
        self.assertAlmostEqual(rmt["lambda_plus"], expected_lp, places=4)
        self.assertGreaterEqual(rmt["signal_mode_count"], 2)
        self.assertAlmostEqual(sum(rmt["denoised_eigenvalues"]), float(len(syms)), places=3)
        # Distinct sectors MUST NOT collapse into one single mega-cluster under strong market factor!
        self.assertEqual(rmt["clusters"]["NVDA"], rmt["clusters"]["AMD"])
        self.assertEqual(rmt["clusters"]["XOM"], rmt["clusters"]["CVX"])
        self.assertNotEqual(rmt["clusters"]["NVDA"], rmt["clusters"]["XOM"])
        self.assertNotEqual(rmt["clusters"]["NVDA"], rmt["clusters"]["LLY"])

        # Stress CVaR < 5 ms (typically < 0.2 ms) passes safe portfolio and blocks survival-floor breach
        safe_acct = {
            "equity": 3319.37,
            "cash": 2639.13,
            "option_positions": {
                "p1": {
                    "symbol": "NVDA", "quantity": 1, "side": "long", "option_type": "call",
                    "strike_price": 140.0, "spot": 140.0, "iv": 0.55, "dte": 21,
                    "mark_price": 3.50, "market_value": 350.0,
                }
            },
            "positions": {},
        }
        st_safe = evaluate_portfolio_stress_cvar(safe_acct, nav=3319.37, rmt_clusters=rmt)
        self.assertTrue(st_safe["passed"])
        self.assertGreater(st_safe["stressed_nav_worst_usd"], st_safe["survival_floor_usd"])

        # Massively over-exposed portfolio breaching $1,000 / 30% NAV survival floor MUST fail closed
        toxic_acct = {
            "equity": 2200.0,
            "cash": 100.0,
            "option_positions": {
                f"p{i}": {
                    "symbol": "IREN", "quantity": 5, "side": "long", "option_type": "call",
                    "strike_price": 12.5, "spot": 13.0, "iv": 1.25, "dte": 10,
                    "mark_price": 1.40, "market_value": 700.0,
                }
                for i in range(4)
            },
            "positions": {},
        }
        st_toxic = evaluate_portfolio_stress_cvar(toxic_acct, nav=2200.0, rmt_clusters=rmt)
        self.assertFalse(st_toxic["passed"])
        self.assertLess(st_toxic["stressed_nav_worst_usd"], st_toxic["survival_floor_usd"])

        # DB loader handles persisted qlab_rmt_clusters cleanly
        with tempfile.TemporaryDirectory() as td:
            db_r = Path(td) / "tm_rmt.db"
            with closing(sqlite3.connect(db_r)) as conn, conn:
                conn.execute(
                    "CREATE TABLE qlab_rmt_clusters (updated_at TEXT, payload_json TEXT)"
                )
                conn.execute(
                    "INSERT INTO qlab_rmt_clusters VALUES (?, ?)",
                    (datetime.now(timezone.utc).isoformat(), json.dumps(rmt)),
                )
            loaded = load_rmt_clusters_from_db(db_r)
            self.assertEqual(loaded["clusters"]["NVDA"], rmt["clusters"]["NVDA"])

    def test_12_breeden_litzenberger_pq_dollar_quantiles_vega_edge_cmar_and_atm_delta_sweet_spot(self) -> None:
        from trading_control.option_sim_tracker import _bsm_option_price_pure
        from trading_control.options_worker import (
            compute_atm_delta_convexity_bonus,
            compute_breeden_litzenberger_pq_divergence,
            compute_cmar_option_replay,
        )

        # Build realistic BSM option chain slice around S=25.43 (live AMTM price scale!)
        spot = 25.43
        dte = 14.0
        iv = 0.45
        strikes = [22.0, 23.5, 25.0, 26.5, 28.0, 29.5]
        pool = []
        for idx, k in enumerate(strikes):
            for otype in ("call", "put"):
                px = _bsm_option_price_pure(spot=spot, strike=k, dte_days=dte, iv=iv, option_type=otype)
                pool.append({
                    "contract_id": f"cid_{otype}_{idx}",
                    "symbol": "AMTM",
                    "expiration_date": "2026-12-12",
                    "dte_days": dte,
                    "spot": spot,
                    "strike": k,
                    "type": otype,
                    "bid": max(0.02, round(px * 0.97, 4)),
                    "ask": max(0.05, round(px * 1.03, 4)),
                    "iv": iv,
                })

        # (a) Bearish live dollar-scale CI quantiles (spot=25.43, q10=24.44, q50=25.05, q90=25.71, cont=0.23)
        # MUST yield positive BL P/Q edge for PUT and negative BL P/Q edge for CALL (zero dollar-vs-return clamp bug!)
        ci_bear_live = {
            "AMTM": {
                "spot": 25.43,
                "q10": 24.4455,
                "q50": 25.0496,
                "q90": 25.7072,
                "continuation_prob": 0.2258,
                "calibrated_continuation_prob": 0.2258,
                "ci_vol_q50_median": 0.75,
                "ci_vol_q50_ratio": 1.35,
            }
        }
        res_bear = compute_breeden_litzenberger_pq_divergence(pool, ci_bear_live)
        self.assertGreater(res_bear["cid_put_2"]["bl_pq_edge_ratio"], 0.05)
        self.assertLess(res_bear["cid_call_2"]["bl_pq_edge_ratio"], -0.05)
        self.assertGreater(res_bear["cid_put_2"]["bl_w1_divergence"], 0.0)
        # ci_vega_edge = 0.75 - 0.45 = +0.30 (cheap option IV vs Mamba-3 expected vol)
        self.assertAlmostEqual(res_bear["cid_call_2"]["ci_vega_edge"], 0.30, places=3)

        # (b) Bullish live dollar-scale CI quantiles -> CALL positive, PUT negative
        ci_bull_live = {
            "AMTM": {
                "spot": 25.43,
                "q10": 25.10,
                "q50": 26.35,
                "q90": 27.80,
                "continuation_prob": 0.76,
                "calibrated_continuation_prob": 0.76,
                "vol_current": 0.025,
                "vol_q50": 0.035,  # Unannualized daily std with ratio 1.40 -> MUST NOT yield bogus -0.415 vega edge!
                "ci_vol_q50_ratio": 1.40,
            }
        }
        res_bull = compute_breeden_litzenberger_pq_divergence(pool, ci_bull_live)
        self.assertGreater(res_bull["cid_call_2"]["bl_pq_edge_ratio"], 0.05)
        self.assertLess(res_bull["cid_put_2"]["bl_pq_edge_ratio"], -0.05)
        self.assertGreater(res_bull["cid_call_2"]["ci_vega_edge"], 0.05)

        # (c) CMAR option replay reads 'forward_return' cleanly and separates Call vs Put MFE/MAE
        cmar_sig = {
            "analog_top_matches": [
                {"forward_return": 0.035, "mfe": 0.050, "mae": -0.005},
                {"forward_return": 0.025, "mfe": 0.040, "mae": -0.010},
                {"forward_return": 0.040, "mfe": 0.060, "mae": -0.004},
                {"forward_return": -0.005, "mfe": 0.015, "mae": -0.012},
            ]
        }
        entry_c = _bsm_option_price_pure(spot=100.0, strike=100.0, dte_days=14.0, iv=0.35, option_type="call")
        entry_p = _bsm_option_price_pure(spot=100.0, strike=100.0, dte_days=14.0, iv=0.35, option_type="put")
        rep_c = compute_cmar_option_replay(cmar_sig, spot=100.0, strike=100.0, dte_days=14.0, iv=0.35, option_type="call", entry_px=entry_c)
        rep_p = compute_cmar_option_replay(cmar_sig, spot=100.0, strike=100.0, dte_days=14.0, iv=0.35, option_type="put", entry_px=entry_p)
        self.assertGreaterEqual(rep_c["cmar_option_win_rate"], 0.70)
        self.assertLessEqual(rep_p["cmar_option_win_rate"], 0.30)
        self.assertGreater(rep_c["cmar_option_mfe_p75"], 0.25)
        self.assertLess(rep_p["cmar_option_mae_p25"], -0.25)

        # (d) ATM Delta 0.38-0.56 Gamma-Convexity Sweet-Spot bonus vs deep-ITM / far-OTM penalties
        b_atm, ss_atm = compute_atm_delta_convexity_bonus({"greeks": {"delta": 0.47}})
        b_itm, ss_itm = compute_atm_delta_convexity_bonus({"greeks": {"delta": 0.70}}, cat_net=0.20)
        b_otm, ss_otm = compute_atm_delta_convexity_bonus({"greeks": {"delta": -0.28}})
        self.assertTrue(ss_atm)
        self.assertGreaterEqual(b_atm, 0.035)
        self.assertFalse(ss_itm)
        self.assertLessEqual(b_itm, -0.030)
        self.assertFalse(ss_otm)
        self.assertLessEqual(b_otm, -0.015)


if __name__ == "__main__":
    unittest.main()
