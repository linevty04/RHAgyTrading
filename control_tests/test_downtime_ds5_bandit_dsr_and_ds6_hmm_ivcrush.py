"""Comprehensive offline/hermetic verification suite for DS-5 (Bailey-Lopez de Prado Deflated
Sharpe Ratio Gate, GPU Historical Option Mechanics Replay, Idempotent 0.25x Empirical-Bayes
`ContextualLinTSBandit` Warm-Start) and DS-6 (3-State Gaussian HMM Regime Transition Forecaster
with Non-Swapping Anchoring, `service.py` 20% Prior Blend, and Per-Symbol Empirical Earnings
IV-Crush Surface + Severe Veto).

100% offline/mocked, Robinhood Account YOUR_RH_ACCOUNT_ID ONLY (zero crypto touches, zero live broker writes),
all SQLite connections closed via `contextlib.closing(...)`, and 0 workspace warnings under
`python -W always` in BOTH `.venv-control` (Py 3.10) and `.venv-ci` (Py 3.12 + CUDA).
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
ENGINE_DIR = REPO_ROOT / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine.weekend_historical_regression import (
    _replay_bsm_option_trajectories,
    compute_deflated_sharpe_ratio,
    run_gpu_option_mechanics_replay,
)
from trading_control.behavioral_governor import (
    BANDIT_FEATURE_NAMES,
    BANDIT_REGIMES,
    ContextualLinTSBandit,
    ensure_bandit_table,
)
from trading_control.discovery_store import DiscoveryStore
from trading_control.downtime_regime_and_iv import (
    build_hmm_macro_observation_matrix,
    compute_earnings_iv_crush_surface,
    fit_hmm_regime_transitions,
)
from trading_control.service import Controller


class TestDowntimeDS5BanditDsrAndReplay(unittest.TestCase):
    """Verifies DS-5 Deflated Sharpe Ratio, Option Mechanics Replay, and Idempotent Bandit Warm-Start."""

    def test_01_deflated_sharpe_ratio_monotonicity_and_multiple_testing_penalty(self) -> None:
        # Bounds strictly in [0, 1]
        for sr in (-1.0, 0.0, 0.5, 1.5, 4.0):
            val = compute_deflated_sharpe_ratio(sr, n_obs=60, n_trials=20)
            self.assertTrue(0.0 <= val <= 1.0)

        # Higher Sharpe and larger N monotonically raise DSR
        d_lo = compute_deflated_sharpe_ratio(0.35, n_obs=50, n_trials=10)
        d_hi = compute_deflated_sharpe_ratio(1.10, n_obs=50, n_trials=10)
        self.assertGreater(d_hi, d_lo)

        d_small_n = compute_deflated_sharpe_ratio(0.45, n_obs=20, n_trials=25)
        d_big_n = compute_deflated_sharpe_ratio(0.45, n_obs=250, n_trials=25)
        self.assertGreater(d_big_n, d_small_n)

        # More tested parameter trials strictly deflate DSR (anti-overfitting multiple-testing penalty!)
        d_m1 = compute_deflated_sharpe_ratio(0.55, n_obs=40, n_trials=1)
        d_m200 = compute_deflated_sharpe_ratio(0.55, n_obs=40, n_trials=200)
        self.assertLess(d_m200, d_m1)

        # Negative skewness & fat tails (high excess kurtosis) deflate positive-Sharpe certainty
        d_norm = compute_deflated_sharpe_ratio(0.80, n_obs=40, n_trials=5, skewness=0.0, excess_kurtosis=0.0)
        d_fat = compute_deflated_sharpe_ratio(0.80, n_obs=40, n_trials=5, skewness=-2.0, excess_kurtosis=8.0)
        self.assertLess(d_fat, d_norm)

        # Edge cases fail safely to 0.0
        self.assertEqual(compute_deflated_sharpe_ratio(float("nan"), n_obs=50, n_trials=5), 0.0)
        self.assertEqual(compute_deflated_sharpe_ratio(1.0, n_obs=1, n_trials=5), 0.0)

    def test_02_bsm_option_mechanics_replay_enforces_sl_and_early_be_shield(self) -> None:
        # Trajectory 0: sharp drop -> must trigger SL <= -25% (capped at -30%)
        # Trajectory 1: modest rally (+0.9% spot -> ~+14% option MFE, above +7.5% BE arming and below +35% TP)
        #               then reverses -> must trigger Early BE Shield rather than -25% SL!
        # Trajectory 2: rallies strongly -> triggers rapid TP >= +35%
        spot_paths = np.array(
            [
                [100.0, 92.0, 88.0, 85.0, 84.0],
                [100.0, 100.9, 99.6, 95.0, 92.0],
                [100.0, 108.0, 112.0, 115.0, 116.0],
            ],
            dtype=np.float64,
        )
        strikes = np.array([100.0, 100.0, 100.0], dtype=np.float64)
        ivs = np.array([0.35, 0.35, 0.35], dtype=np.float64)
        dte_paths = np.broadcast_to(np.linspace(14.0, 10.0, 5) / 365.0, (3, 5)).copy()
        is_call = np.array([True, True, True], dtype=bool)
        half_sp = np.array([0.01, 0.01, 0.01], dtype=np.float64)

        rets, _backend = _replay_bsm_option_trajectories(
            spot_paths, strikes, ivs, dte_paths, is_call, half_sp, device="cpu"
        )
        self.assertLessEqual(rets[0], -0.25)
        self.assertGreaterEqual(rets[0], -0.301)
        # Early BE shield exits on reversal after >+7.5% MFE rather than holding all the way to -25% SL
        self.assertGreater(rets[1], -0.24)
        self.assertLessEqual(rets[1], 0.01)
        # Strong call rally triggers TP
        self.assertGreaterEqual(rets[2], 0.35)

    def test_03_gpu_option_replay_and_idempotent_bandit_warm_start_guards(self) -> None:
        rng = np.random.default_rng(2026)
        now_utc = datetime(2026, 11, 29, 18, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            disc_db = root / "discovery.db"
            mem_db = root / "trading_memory.db"
            store = DiscoveryStore(disc_db)

            # Seed 90 trading days of SPY, NVDA, AMD oscillating across Bull, Neutral, and Bear regimes
            base_day = datetime(2026, 6, 1, tzinfo=timezone.utc)
            with store.transaction() as c:
                cols = {r[1] for r in c.execute("PRAGMA table_info(bars)").fetchall()}
                for col in ("open", "high", "low"):
                    if col not in cols:
                        c.execute(f"ALTER TABLE bars ADD COLUMN {col} REAL")
                cur_d = base_day
                dates = []
                while len(dates) < 90:
                    if cur_d.weekday() < 5:
                        dates.append(cur_d.strftime("%Y-%m-%d"))
                    cur_d += timedelta(days=1)

                for sym, s0 in (("SPY", 580.0), ("NVDA", 135.0), ("AMD", 150.0)):
                    px = s0
                    for idx, d_s in enumerate(dates):
                        # First 30d bull, middle 30d neutral, last 30d bear
                        drift = 0.006 if idx < 30 else (0.0002 if idx < 60 else -0.006)
                        px = px * math.exp(drift + float(rng.normal(0.0, 0.010)))
                        c.execute(
                            "INSERT OR REPLACE INTO bars (symbol, as_of, open, high, low, close, volume, received_at) "
                            "VALUES (?,?,?,?,?,?,?,?)",
                            (sym, d_s, px * 0.998, px * 1.012, px * 0.988, px, 20_000_000, now_utc.isoformat()),
                        )

            # Seed 3 real closed option_sim_anchors in trading_memory.db
            with closing(sqlite3.connect(str(mem_db))) as conn:
                conn.executescript(
                    """
                    CREATE TABLE option_sim_anchors (
                        anchor_id TEXT PRIMARY KEY,
                        symbol TEXT,
                        option_type TEXT,
                        status TEXT,
                        entry_macro_regime TEXT,
                        entry_ci_rank_score REAL,
                        entry_nlp_score REAL,
                        entry_fp_drift REAL,
                        entry_l2_obi REAL,
                        pre_gpu_mc_pop REAL,
                        pre_gpu_pathwise_ev REAL,
                        entry_t0_cont_edge REAL,
                        entry_opt_intraday_chg REAL,
                        entry_confluence_score REAL,
                        realized_return_pct REAL,
                        realized_pnl REAL,
                        fill_price REAL,
                        exit_price REAL
                    );
                    """
                )
                conn.executemany(
                    "INSERT INTO option_sim_anchors VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [
                        ("a1", "NVDA", "call", "closed", "BULL_EXPANSION", 0.7, 0.8, 0.05, 0.20, 0.62, 18.0, 3.0, 0.05, 0.8, 28.0, 110.0, 4.0, 5.12),
                        ("a2", "AMD", "call", "closed", "NEUTRAL_ROTATION", 0.4, 0.5, 0.02, 0.10, 0.54, 10.0, 1.5, 0.02, 0.5, 12.0, 45.0, 3.5, 3.92),
                        ("a3", "NVDA", "put", "closed", "BEAR_DEFENSIVE", -0.6, -0.7, -0.05, -0.18, 0.60, 15.0, 2.5, 0.03, 0.7, 22.0, 88.0, 4.0, 4.88),
                    ],
                )
                conn.commit()

            replay = run_gpu_option_mechanics_replay(
                discovery_db=disc_db,
                trading_memory_db=mem_db,
                device="auto",
                max_synthetic_per_regime=30,
            )
            self.assertEqual(replay["feature_names"], list(BANDIT_FEATURE_NAMES))
            self.assertEqual(replay["real_anchors_used"], 3)
            self.assertGreater(replay["synthetic_replays_used"], 0)
            self.assertGreater(replay["total_trades"], 10)
            self.assertTrue(0.0 <= replay["overall_dsr"] <= 1.0)
            for reg in BANDIT_REGIMES:
                self.assertIn(reg, replay["regimes"])
                self.assertGreater(replay["regimes"][reg]["n_samples"], 0)

            # Warm-start ContextualLinTSBandit:
            # 1) Pre-populate BEAR_DEFENSIVE with 10 REAL live observations -> MUST be skipped!
            bandit = ContextualLinTSBandit(mem_db_path=mem_db)
            for i in range(10):
                bandit.update(
                    "BEAR_DEFENSIVE",
                    {"mamba3_bl_pq": 0.5, "news_nlp": 0.6, "osint_radar": 0.1, "gpu_snell_ev": 0.4, "l2_microstructure": 0.2, "tape_lead_lag": 0.3},
                    0.4 if i % 2 == 0 else -0.1,
                )
            bear_A_before = bandit._state["BEAR_DEFENSIVE"]["A"].copy()
            bear_b_before = bandit._state["BEAR_DEFENSIVE"]["b"].copy()

            ws1 = bandit.warm_start_from_empirical_prior(
                replay["regimes"],
                version_tag="ds5_test_week48",
                max_prior_n_eff=10.0,
                weight_scale=0.25,
                persist=True,
            )
            # BULL & NEUTRAL warmed; BEAR strictly protected (n_obs >= 10)!
            self.assertIn("BULL_EXPANSION", ws1["applied_regimes"])
            self.assertIn("NEUTRAL_ROTATION", ws1["applied_regimes"])
            self.assertEqual(ws1["skipped_regimes"].get("BEAR_DEFENSIVE"), "live_n_obs_sufficient")
            np.testing.assert_allclose(bandit._state["BEAR_DEFENSIVE"]["A"], bear_A_before)
            np.testing.assert_allclose(bandit._state["BEAR_DEFENSIVE"]["b"], bear_b_before)

            # Live n_obs MUST remain 0 for cold-warmed regimes & n_eff strictly capped <= 10.0 & A strictly SPD!
            for reg in ("BULL_EXPANSION", "NEUTRAL_ROTATION"):
                self.assertEqual(bandit._state[reg]["n_obs"], 0)
                self.assertLessEqual(bandit._state[reg]["n_eff"], 10.0 + 1e-6)
                self.assertGreater(bandit._state[reg]["n_eff"], 0.0)
                eigs = np.linalg.eigvalsh(bandit._state[reg]["A"])
                self.assertTrue(np.all(eigs > 0.0), f"Non-SPD bandit matrix A in {reg}")

            # Verify idempotency across restart (reload from SQLite): ZERO double-counting!
            bull_A_after = bandit._state["BULL_EXPANSION"]["A"].copy()
            bandit_reloaded = ContextualLinTSBandit(mem_db_path=mem_db)
            ws2 = bandit_reloaded.warm_start_from_empirical_prior(
                replay["regimes"],
                version_tag="ds5_test_week48",
                max_prior_n_eff=10.0,
                weight_scale=0.25,
                persist=True,
            )
            self.assertEqual(ws2["applied_regimes"], [])
            self.assertEqual(ws2["skipped_regimes"].get("BULL_EXPANSION"), "already_warm_started_with_tag")
            self.assertEqual(ws2["skipped_regimes"].get("NEUTRAL_ROTATION"), "already_warm_started_with_tag")
            np.testing.assert_allclose(bandit_reloaded._state["BULL_EXPANSION"]["A"], bull_A_after, rtol=1e-5, atol=1e-5)

            # Verify non-destructive warm_start_tag column exists in bandit_meta_state
            with closing(sqlite3.connect(str(mem_db))) as conn:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(bandit_meta_state)").fetchall()}
                self.assertIn("warm_start_tag", cols)


class TestDowntimeDS6HmmRegimeAndEarningsIvCrush(unittest.TestCase):
    """Verifies DS-6 3-State Gaussian HMM non-swapping anchoring, service.py 20% blend, and Earnings IV-Crush surface."""

    def test_01_hmm_converges_never_swaps_labels_and_satisfies_markov_forecast_identity(self) -> None:
        rng = np.random.default_rng(42)
        # Construct clear 3-regime switching sequence (240 sessions): Bear -> Neutral -> Bull -> Bear
        seg_bear = np.column_stack([rng.normal(-0.032, 0.008, 60), rng.normal(1.65, 0.15, 60), rng.normal(-0.65, 0.15, 60), rng.normal(0.12, 0.04, 60)])
        seg_neut = np.column_stack([rng.normal(0.001, 0.005, 60), rng.normal(1.00, 0.10, 60), rng.normal(0.02, 0.12, 60), rng.normal(0.00, 0.03, 60)])
        seg_bull = np.column_stack([rng.normal(0.030, 0.007, 60), rng.normal(0.75, 0.10, 60), rng.normal(0.68, 0.12, 60), rng.normal(-0.08, 0.03, 60)])
        seg_end_bull = np.column_stack([rng.normal(0.028, 0.006, 60), rng.normal(0.78, 0.10, 60), rng.normal(0.65, 0.10, 60), rng.normal(-0.07, 0.03, 60)])

        obs_bull_end = np.vstack([seg_bear, seg_neut, seg_bull, seg_end_bull])
        res_bull = fit_hmm_regime_transitions(obs_bull_end, max_iter=40)

        # Strict non-swapping state anchor: mu_bear < mu_neutral < mu_bull
        mus = res_bull["state_mean_returns"]
        self.assertLess(mus["BEAR_DEFENSIVE"], mus["NEUTRAL_ROTATION"])
        self.assertLess(mus["NEUTRAL_ROTATION"], mus["BULL_EXPANSION"])
        self.assertEqual(res_bull["current_state"], "BULL_EXPANSION")
        self.assertGreater(res_bull["state_probs"]["BULL_EXPANSION"], 0.80)

        # Row-stochastic transition matrix & exact pi_{t+1} = pi_t @ A identity
        A = np.asarray(res_bull["transition_matrix_rows"], dtype=np.float64)
        self.assertEqual(A.shape, (3, 3))
        np.testing.assert_allclose(np.sum(A, axis=1), np.ones(3), atol=1e-4)
        pi_t = np.array([res_bull["state_probs"][r] for r in res_bull["regime_order"]], dtype=np.float64)
        pi_next = np.array([res_bull["next_session_probs"][r] for r in res_bull["regime_order"]], dtype=np.float64)
        np.testing.assert_allclose(pi_next, pi_t @ A, atol=1e-4)
        cur_idx = res_bull["regime_order"].index(res_bull["current_state"])
        self.assertAlmostEqual(res_bull["early_regime_shift_prob"], 1.0 - float(pi_next[cur_idx]), places=4)

        # Flip order so sequence ends in BEAR -> labels still anchored ascending and current_state == BEAR_DEFENSIVE!
        obs_bear_end = np.vstack([seg_bull, seg_neut, seg_bear])
        res_bear = fit_hmm_regime_transitions(obs_bear_end, max_iter=40)
        self.assertLess(res_bear["state_mean_returns"]["BEAR_DEFENSIVE"], res_bear["state_mean_returns"]["NEUTRAL_ROTATION"])
        self.assertLess(res_bear["state_mean_returns"]["NEUTRAL_ROTATION"], res_bear["state_mean_returns"]["BULL_EXPANSION"])
        self.assertEqual(res_bear["current_state"], "BEAR_DEFENSIVE")

        # Also test build_hmm_macro_observation_matrix with multi-scale 20d/60d/120d RMT ratios
        dates = [(datetime(2025, 1, 2) + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(180)]
        dated_rets = {}
        for s_i, sym in enumerate(("SPY", "QQQ", "NVDA", "AMD", "XLF", "XLE")):
            dated_rets[sym] = {d: float(rng.normal(0.0005, 0.012 + 0.002 * s_i)) for d in dates}
        obs_mat, obs_dates, rmt_meta = build_hmm_macro_observation_matrix(dated_rets, window_sessions=120)
        self.assertEqual(obs_mat.shape[1], 4)
        self.assertEqual(len(obs_mat), len(obs_dates))
        self.assertIn("ar_20d", rmt_meta)
        self.assertIn("ar_60d", rmt_meta)
        self.assertIn("ar_120d", rmt_meta)

    def test_02_service_compute_market_regime_blends_20pct_hmm_prior_and_ignores_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "mode": "shadow",
                "crypto_trading_enabled": False,
                "hmm_regime_forecast_enabled": True,
                "symbols": ["SPY", "QQQ", "NVDA"],
            }
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (root / "trading_control" / "discovery_config.json").write_text("{}", encoding="utf-8")
            DiscoveryStore(root / "database" / "discovery.db")

            ctrl = Controller(root, broker=MagicMock())
            # Baseline neutral regime (no evidence -> 0.15, 0.70, 0.15)
            base_reg = ctrl.compute_market_regime(account={}, features={}, physics_map={})
            self.assertFalse(base_reg["hmm_prior_applied"])
            self.assertAlmostEqual(base_reg["p_bull"], 0.15, places=4)
            self.assertAlmostEqual(base_reg["p_neutral"], 0.70, places=4)
            self.assertAlmostEqual(base_reg["p_bear"], 0.15, places=4)

            # Fresh (<48h) strongly bearish HMM next-session forecast with D4 provenance -> blends smoothly at 20%!
            from trading_control.downtime_regime_and_iv import get_expected_latest_settled_nyse_session
            fresh_hmm_now = datetime.now(timezone.utc)
            settled_sess = get_expected_latest_settled_nyse_session(fresh_hmm_now)
            ctrl.ledger.set(
                "hmm_regime_forecast",
                {
                    "updated_at": fresh_hmm_now.isoformat(),
                    "fitted_at": fresh_hmm_now.isoformat(),
                    "last_input_session": settled_sess,
                    "current_state": "BEAR_DEFENSIVE",
                    "next_session_probs": {"BULL_EXPANSION": 0.05, "NEUTRAL_ROTATION": 0.10, "BEAR_DEFENSIVE": 0.85},
                    "early_regime_shift_prob": 0.45,
                },
            )
            blended = ctrl.compute_market_regime(account={}, features={}, physics_map={})
            self.assertTrue(blended["hmm_prior_applied"])
            self.assertAlmostEqual(blended["p_bull"], 0.80 * 0.15 + 0.20 * 0.05, places=3)
            self.assertAlmostEqual(blended["p_neutral"], 0.80 * 0.70 + 0.20 * 0.10, places=3)
            self.assertAlmostEqual(blended["p_bear"], 0.80 * 0.15 + 0.20 * 0.85, places=3)
            self.assertAlmostEqual(blended["hmm_early_shift_prob"], 0.45, places=4)
            self.assertTrue(blended["regime_transition_alert"])

            # Stale (>48h) HMM forecast -> strictly ignored!
            ctrl.ledger.set(
                "hmm_regime_forecast",
                {
                    "updated_at": (datetime.now(timezone.utc) - timedelta(hours=60)).isoformat(),
                    "next_session_probs": {"BULL_EXPANSION": 0.0, "NEUTRAL_ROTATION": 0.0, "BEAR_DEFENSIVE": 1.0},
                    "early_regime_shift_prob": 0.90,
                },
            )
            stale_reg = ctrl.compute_market_regime(account={}, features={}, physics_map={})
            self.assertFalse(stale_reg["hmm_prior_applied"])
            self.assertAlmostEqual(stale_reg["p_bear"], 0.15, places=4)

    def test_03_earnings_iv_crush_surface_distinguishes_severe_vs_low_and_shrinks_sparse(self) -> None:
        now_utc = datetime(2026, 11, 29, 18, 0, tzinfo=timezone.utc)
        rng = np.random.default_rng(314)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            disc_db = root / "discovery.db"
            store = DiscoveryStore(disc_db)

            # Create 220 weekdays of bars with 4 quarterly earnings dates for SMCI (huge ~18% jumps -> severe)
            # and PG (tiny ~1.2% jumps -> low), plus SPARSE (0 earnings prints -> Empirical-Bayes baseline)
            base_d = datetime(2026, 1, 5, tzinfo=timezone.utc)
            dates: list[str] = []
            cur_d = base_d
            while len(dates) < 220:
                if cur_d.weekday() < 5:
                    dates.append(cur_d.strftime("%Y-%m-%d"))
                cur_d += timedelta(days=1)
            event_indices = [35, 90, 145, 195]

            with store.transaction() as c:
                cols = {r[1] for r in c.execute("PRAGMA table_info(bars)").fetchall()}
                if "open" not in cols:
                    c.execute("ALTER TABLE bars ADD COLUMN open REAL")
                for sym, daily_vol, jump_mag in (("SMCI", 0.015, 0.18), ("PG", 0.008, 0.010), ("SPARSE", 0.012, 0.0)):
                    px = 100.0
                    for idx, d_s in enumerate(dates):
                        if idx in event_indices and jump_mag > 0.0:
                            sign = 1.0 if (idx % 2 == 0) else -1.0
                            open_p = px * (1.0 + sign * jump_mag)
                            close_p = open_p * (1.0 + float(rng.normal(0.0, 0.005)))
                        else:
                            open_p = px * (1.0 + float(rng.normal(0.0, daily_vol * 0.4)))
                            close_p = open_p * (1.0 + float(rng.normal(0.0, daily_vol)))
                        c.execute(
                            "INSERT OR REPLACE INTO bars (symbol, as_of, open, close, volume, received_at) "
                            "VALUES (?,?,?,?,?,?)",
                            (sym, d_s, open_p, close_p, 10_000_000, now_utc.isoformat()),
                        )
                        px = close_p

            for sym in ("SMCI", "PG"):
                for e_idx in event_indices:
                    ed = dates[e_idx]
                    store.catalyst(
                        sym,
                        "earnings_pead",
                        0.5,
                        0.8,
                        {"report_date": ed},
                        (now_utc + timedelta(days=30)).isoformat(),
                        key=f"earn:{sym}:{ed}",
                        observed_at=f"{ed}T16:30:00+00:00",
                    )

            surface = compute_earnings_iv_crush_surface(disc_db, symbols=["SMCI", "PG", "SPARSE"])
            self.assertEqual(set(surface.keys()), {"SMCI", "PG", "SPARSE"})
            self.assertEqual(surface["SMCI"]["sample_prints"], 4)
            self.assertEqual(surface["SMCI"]["crush_severity"], "severe")
            self.assertGreaterEqual(surface["SMCI"]["expected_iv_crush_pct"], 0.30)
            self.assertGreater(surface["SMCI"]["median_abs_earnings_gap_pct"], 0.10)

            self.assertEqual(surface["PG"]["sample_prints"], 4)
            self.assertLess(surface["PG"]["expected_iv_crush_pct"], surface["SMCI"]["expected_iv_crush_pct"])
            self.assertEqual(surface["SPARSE"]["sample_prints"], 0)
            self.assertGreater(surface["SPARSE"]["expected_iv_crush_pct"], 0.05)

    def test_04_ds5_unscaled_dsr_warm_start_gate_ds6_hmm_convergence_etf_iv_and_overnight_guards(self) -> None:
        """P0-1 / P0-2 / P2-13 / P2-15 hardening:
        - _metrics_from_return_pcts exposes unscaled per_trade_sharpe so noise SR=0.12 does NOT inflate DSR to 0.94.
        - ContextualLinTSBandit warm-start gate rejects negative/low-DSR priors & reset_warm_start_priors restores neutral 1.0 weights.
        - DS-6 HMM on 340 bars with fixed orthogonal basket slices warmup rows (0 exact zeros in ar_spread), converges non-degenerately,
          and service.compute_market_regime rejects converged=False or degenerate collapsed HMM forecasts.
        - compute_earnings_iv_crush_surface excludes ETF_SYMBOLS (SPY/QQQ/XLF/IBIT) and heavily shrinks single-print noise.
        - equity_sim_tracker resets spread_frac on quote_wide_contaminated, behavioral_governor uses NY date,
          and service._screen_entries_impl fast-returns overnight when equity_entries_enabled=False.
        """
        from unittest.mock import patch
        from engine.weekend_historical_regression import WeekendHistoricalRegressionEngine
        from trading_control.behavioral_governor import evaluate_behavioral_tilt_state
        from trading_control.downtime_regime_and_iv import DEFAULT_HMM_MACRO_BASKET, ETF_SYMBOLS
        from trading_control.equity_sim_tracker import evaluate_held_equity_sim_vs_reality

        # 1) P0-2: unscaled per_trade_sharpe prevents 2.5x DSR inflation
        rng = np.random.default_rng(777)
        noise_rets = list(rng.normal(0.012, 0.10, 60))  # true SR ~ 0.12
        met = WeekendHistoricalRegressionEngine._metrics_from_return_pcts(noise_rets)
        self.assertIn("per_trade_sharpe", met)
        self.assertLess(abs(met["per_trade_sharpe"]), 0.45)
        dsr_true = compute_deflated_sharpe_ratio(met["per_trade_sharpe"], n_obs=60, n_trials=20)
        self.assertLess(dsr_true, 0.70, "Unscaled per-trade noise Sharpe must NOT pass 0.70 DSR gate")

        # 2) P0-2: Bandit warm-start quality gate & neutral reset
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_db = root / "trading_memory.db"
            b = ContextualLinTSBandit(mem_db_path=mem_db)
            bad_priors = {
                "BEAR_DEFENSIVE": {
                    "n_samples": 100,
                    "total_weight": 50.0,
                    "win_rate": 0.19,
                    "profit_factor": 0.55,
                    "sharpe_ratio": -0.45,
                    "dsr": 0.0,
                    "theta_empirical": [-0.5, 0.0, 0.0, -0.5, -0.5, -0.5],
                }
            }
            ws_rej = b.warm_start_from_empirical_prior(
                bad_priors,
                version_tag="ds5_bad",
                min_dsr=0.70,
                min_sharpe=0.0,
                min_profit_factor=1.05,
                persist=True,
            )
            self.assertEqual(ws_rej["applied_regimes"], [])
            self.assertEqual(ws_rej["skipped_regimes"]["BEAR_DEFENSIVE"], "dsr_below_gate")
            # Force-pollute then reset back to exact clean neutral prior weights
            baseline_w = ContextualLinTSBandit(mem_db_path=None).get_regime_weights("BEAR_DEFENSIVE", sample=False)
            b.warm_start_from_empirical_prior(bad_priors, version_tag="ds5_pollute", persist=True)
            rst = b.reset_warm_start_priors(persist=True)
            self.assertIn("BEAR_DEFENSIVE", rst["reset_regimes"])
            self.assertEqual(float(b._state["BEAR_DEFENSIVE"]["n_eff"]), 0.0)
            self.assertEqual(str(b._state["BEAR_DEFENSIVE"].get("warm_start_tag", "")), "")
            reset_w = b.get_regime_weights("BEAR_DEFENSIVE", sample=False)
            for k_w, base_v in baseline_w.items():
                self.assertAlmostEqual(reset_w[k_w], base_v, places=5)

            # 3) P0-1: 340-bar fixed orthogonal basket HMM warmup slicing, convergence & service blend gate
            dates_340 = [(datetime(2025, 1, 2) + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(340)]
            dated_340 = {}
            common_fac = np.concatenate([
                rng.normal(-0.008, 0.012, 110),
                rng.normal(0.0002, 0.007, 115),
                rng.normal(0.007, 0.009, 115),
            ])
            for idx_s, sym in enumerate(DEFAULT_HMM_MACRO_BASKET):
                beta = 1.0 if sym != "TLT" else -0.4
                dated_340[sym] = {
                    d: float(beta * common_fac[i] + rng.normal(0.0, 0.006 + 0.0005 * idx_s))
                    for i, d in enumerate(dates_340)
                }
            obs_m, obs_d, rmt_m = build_hmm_macro_observation_matrix(dated_340, window_sessions=252)
            self.assertEqual(obs_m.shape, (252, 4))
            self.assertLessEqual(rmt_m["n_universe_symbols"], 12)
            self.assertEqual(int(np.sum(obs_m[:, 3] == 0.0)), 0, "Warmup i<60 exact-zero ar_spread rows must be sliced off")
            hmm_fit = fit_hmm_regime_transitions(obs_m, max_iter=150)
            self.assertTrue(hmm_fit["converged"])
            self.assertTrue(hmm_fit["non_degenerate"])
            self.assertGreaterEqual(hmm_fit["min_state_occupancy"], 0.05)

            # service.compute_market_regime MUST ignore converged=False or degenerate HMM forecasts
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "mode": "shadow",
                "crypto_trading_enabled": False,
                "hmm_regime_forecast_enabled": True,
                "equity_entries_enabled": False,
                "options_centric_mode": True,
                "force_options_centric_in_tests": True,
                "symbols": ["SPY"],
            }
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (root / "trading_control" / "discovery_config.json").write_text("{}", encoding="utf-8")
            disc_db = root / "database" / "discovery.db"
            store = DiscoveryStore(disc_db)
            ctrl = Controller(root, broker=MagicMock())
            now_iso = datetime.now(timezone.utc).isoformat()
            ctrl.ledger.set(
                "hmm_regime_forecast",
                {
                    "updated_at": now_iso,
                    "converged": False,
                    "non_degenerate": True,
                    "next_session_probs": {"BULL_EXPANSION": 0.90, "NEUTRAL_ROTATION": 0.05, "BEAR_DEFENSIVE": 0.05},
                },
            )
            self.assertFalse(ctrl.compute_market_regime(account={}, features={}, physics_map={})["hmm_prior_applied"])
            ctrl.ledger.set(
                "hmm_regime_forecast",
                {
                    "updated_at": now_iso,
                    "converged": True,
                    "non_degenerate": False,
                    "state_occupancies": {"BEAR_DEFENSIVE": 0.49, "NEUTRAL_ROTATION": 0.01, "BULL_EXPANSION": 0.50},
                    "next_session_probs": {"BULL_EXPANSION": 0.90, "NEUTRAL_ROTATION": 0.0, "BEAR_DEFENSIVE": 0.10},
                },
            )
            self.assertFalse(ctrl.compute_market_regime(account={}, features={}, physics_map={})["hmm_prior_applied"])
            # Converged non_degenerate=True 3-state HMM with D4 provenance MUST still blend even when terminal P(NEUT_T) < 0.001 in strong trend!
            from trading_control.downtime_regime_and_iv import get_expected_latest_settled_nyse_session
            settled_sess_04 = get_expected_latest_settled_nyse_session(datetime.now(timezone.utc))
            ctrl.ledger.set(
                "hmm_regime_forecast",
                {
                    "updated_at": now_iso,
                    "fitted_at": now_iso,
                    "last_input_session": settled_sess_04,
                    "converged": True,
                    "non_degenerate": True,
                    "state_occupancies": {"BEAR_DEFENSIVE": 0.28, "NEUTRAL_ROTATION": 0.37, "BULL_EXPANSION": 0.35},
                    "state_probs": {"BEAR_DEFENSIVE": 0.02, "NEUTRAL_ROTATION": 0.0002, "BULL_EXPANSION": 0.9798},
                    "transition_matrix": {
                        "BEAR_DEFENSIVE": {"BEAR_DEFENSIVE": 0.86, "NEUTRAL_ROTATION": 0.02, "BULL_EXPANSION": 0.12},
                        "NEUTRAL_ROTATION": {"BEAR_DEFENSIVE": 0.02, "NEUTRAL_ROTATION": 0.96, "BULL_EXPANSION": 0.02},
                        "BULL_EXPANSION": {"BEAR_DEFENSIVE": 0.10, "NEUTRAL_ROTATION": 0.02, "BULL_EXPANSION": 0.88},
                    },
                    "next_session_probs": {"BULL_EXPANSION": 0.87, "NEUTRAL_ROTATION": 0.004, "BEAR_DEFENSIVE": 0.126},
                },
            )
            self.assertTrue(ctrl.compute_market_regime(account={}, features={}, physics_map={})["hmm_prior_applied"])

            # 4) P2-13: ETFs strictly excluded from earnings_iv_crush_surface & single-print heavily shrunk
            with store.transaction() as c:
                for sym in ("SPY", "QQQ", "XLF", "IBIT", "ONEPRINT"):
                    px = 100.0
                    for i in range(60):
                        d_s = (datetime(2026, 8, 3, tzinfo=timezone.utc) + timedelta(days=i)).strftime("%Y-%m-%d")
                        if sym == "ONEPRINT" and i == 30:
                            px *= 1.30  # Single noisy 30% jump
                        else:
                            px *= 1.001
                        c.execute(
                            "INSERT OR REPLACE INTO bars (symbol, as_of, close, volume, received_at) VALUES (?,?,?,?,?)",
                            (sym, d_s, px, 10_000_000, now_iso),
                        )
            for sym in ("SPY", "QQQ", "XLF", "IBIT", "ONEPRINT"):
                store.catalyst(sym, "earnings", 0.5, 0.8, {}, now_iso, key=f"e:{sym}", observed_at="2026-09-02T16:30:00Z")
            surf = compute_earnings_iv_crush_surface(disc_db, symbols=["SPY", "QQQ", "XLF", "IBIT", "ONEPRINT"])
            for etf_s in ("SPY", "QQQ", "XLF", "IBIT"):
                self.assertIn(etf_s, ETF_SYMBOLS)
                self.assertNotIn(etf_s, surf)
            self.assertIn("ONEPRINT", surf)
            self.assertLess(surf["ONEPRINT"]["expected_iv_crush_pct"], 0.30, "Single-print noise must be heavily shrunk toward prior")

            # 5) P2-15: equity_sim_tracker resets spread_frac on contaminated wide quote, NY date in tilt, overnight fast-return
            eq_res = evaluate_held_equity_sim_vs_reality(
                symbol="CHD",
                entry_cost=100.0,
                quantity=1.0,
                bid=60.0,
                ask=140.0,  # bogus 80% extended-hours stub quote!
                stop_price=95.0,
                target_price=108.0,
                peak_price=100.5,
                last_trade_price=100.2,
                is_extended=True,
                macro_regime="BULL_EXPANSION",
            )
            self.assertGreater(eq_res["gittins_bps_per_hr"], -5.0, "Contaminated stub spread must not poison Gittins velocity")

            # NY date in evaluate_behavioral_tilt_state: stop-loss at 2026-11-29 15:00 ET (20:00 UTC) MUST still count as
            # today_stop_count=1 at 2026-11-30 01:00 UTC (2026-11-29 20:00 EST) and roll over to 0 at 2026-11-30 06:00 UTC (01:00 EST)!
            tilt_db = root / "tilt_ny.db"
            with closing(sqlite3.connect(str(tilt_db))) as tconn:
                tconn.execute(
                    "CREATE TABLE option_sim_anchors (symbol TEXT, status TEXT, realized_pnl REAL, exit_ts TEXT, exit_reason TEXT)"
                )
                tconn.execute(
                    "INSERT INTO option_sim_anchors VALUES ('NVDA', 'closed', -55.0, '2026-11-29T20:00:00+00:00', 'protection_stop')"
                )
                tconn.commit()
            tilt_same_ny = evaluate_behavioral_tilt_state(
                tilt_db,
                now_utc=datetime(2026, 11, 30, 1, 0, tzinfo=timezone.utc),  # 2026-11-29 20:00 EST
            )
            self.assertEqual(tilt_same_ny["today_stop_count"], 1)
            tilt_next_ny = evaluate_behavioral_tilt_state(
                tilt_db,
                now_utc=datetime(2026, 11, 30, 6, 0, tzinfo=timezone.utc),  # 2026-11-30 01:00 EST
            )
            self.assertEqual(tilt_next_ny["today_stop_count"], 0)

            # backfill_anchor_macro_regimes zero-lookahead on anchor predating earliest bar -> NEUTRAL_ROTATION
            from trading_control.equity_sim_tracker import backfill_anchor_macro_regimes, ensure_equity_sim_tables
            early_mem = root / "early_mem.db"
            with closing(sqlite3.connect(str(early_mem))) as econn:
                ensure_equity_sim_tables(econn)
                econn.execute(
                    "INSERT INTO equity_sim_anchors (anchor_id, symbol, entry_ts, status, entry_macro_regime) VALUES ('early-1', 'SPY', '2025-01-01T15:00:00Z', 'closed', NULL)"
                )
                econn.commit()
            backfill_anchor_macro_regimes(early_mem, disc_db, tables=("equity_sim_anchors",))
            with closing(sqlite3.connect(str(early_mem))) as econn:
                early_reg = econn.execute("SELECT entry_macro_regime FROM equity_sim_anchors WHERE anchor_id='early-1'").fetchone()[0]
            self.assertEqual(early_reg, "NEUTRAL_ROTATION")

            # Overnight fast-return in _screen_entries_impl when is_extended=True & equity_entries_enabled=False
            with patch(
                "trading_control.service.market_session",
                return_value={"open": True, "session": "2026-11-30", "market_hours": "all_day_hours", "is_extended": True},
            ), patch.object(ctrl, "compute_market_regime") as mock_cmr:
                res_ov = ctrl._screen_entries_impl({"equity": 3300.0, "options_centric_mode": True})
                self.assertEqual(res_ov, [])
                mock_cmr.assert_not_called()


if __name__ == "__main__":
    unittest.main()
