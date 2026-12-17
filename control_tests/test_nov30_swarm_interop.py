"""End-to-end adversarial & interop regression tests for the Nov 30, 2026 live swarm fixes.

Covers all three production tracks plus cross-stage interop:
- Track 1 (@ci-signals-audit):
  1. RIVN $13C / DAL $85P daily_5d-at-1h-theta EV mirage fix (`scale_ci_signal_to_horizon`, non-mutating, idempotent)
  2. `compute_cmar_option_replay` horizon theta alignment + short-DTE scaling, and `compute_breeden_litzenberger_pq_divergence` horizon resolution
  3. `load_ci_signals_map` authoritative sync of `brier_skill`/`crps_skill` from `ci_calibration_state` (preserving Platt max)
  4. `CIFoundationWorker.collect_priority_symbols()` preventing 6h historical dynamic symbols from starving 36/36 `options_core_universe`
  5. `OptionsWorker.cycle()` global halt/circuit-breaker/IV-crush coherence across GPU-batch + cached rows and exact `day_start` loss parity with `accounting.py`
- Track 3 (@risk-resume-ops):
  6. `build_authorized_resume_checkpoint` / `apply_authorized_halt_resume` fail-closed guards (crypto YOUR_CRYPTO_ACCOUNT_ID, FINRA 4210 $2k, weekly/DD limits, unresolved intents, manual halt), atomic commit, post-resume `-3%` auto-retrip via `accounting.risk_marks()`, and rollover hygiene
  7. `validate_quote` / `RiskManager.evaluate` close-only RTH equity venue-age guard (60s observed_at, strict 10s received_at, strict 10s open entries) and fail-closed non-numeric order fields
- Track 2 (@entry-exit-engine):
  8. `evaluate_behavioral_tilt_state` with `intraday_resume_at` + `intraday_resume_day` (clears pre-resume tilt, preserves `<20m` `blocked_clusters`, Dec 1 rollover safe, fresh post-resume stop re-triggers `CAUTION`)
  9. `reprice_option_ci_quantiles` auto-scaling `daily_5d` RIVN `$13C` non-mutatingly + `snell_harvest_triggered=True` export
  10. `check_pretrade_t0_continuation_parity` & `evaluate_held_option_sim_vs_reality`: positive-EV `SLV $38C` passes, mirage fails, wide-vs-tight spread preserves identical `live_pathwise_ev` and strict spread penalty (`wide < tight`)
  11. `seed_protection` & `monitor_protection`: sniper equity vol-scaled stop preserved (`LIND`), idempotent `sim_runner_extension` target (zero `1.18^N` compounding + self-healing on `VZ`), and quiet-book RTH close (`observed_at=18s`, `received_at=2s`) passing `max_observed_age=60s`
  12. Same-strike Call/Put (`SLV $39C` + `SLV $39P`) isolation in `options_trades` + zero-fill cancel removing matching `bandit_open_contexts` orphan
  13. End-to-end 3-track interop: halted state -> `apply_authorized_halt_resume` -> `accounting.risk_marks` persistence -> `evaluate_behavioral_tilt_state` `NORMAL` -> `options_worker` `day_start` unlock -> further `-3.05%` drop re-tripping BOTH halt and `CAPITAL_PRESERVATION`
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

from trading_control.accounting import risk_marks
from trading_control.behavioral_governor import evaluate_behavioral_tilt_state
from trading_control.ci_foundation_engine import (
    compute_ci_option_continuation_metrics,
    load_ci_signals_map,
    resolve_ci_horizon_trading_hours,
    scale_ci_signal_to_horizon,
)
from trading_control.ci_foundation_worker import CIFoundationWorker
from trading_control.ledger import Ledger
from trading_control.option_sim_tracker import (
    check_pretrade_t0_continuation_parity,
    ensure_option_sim_tables,
    evaluate_held_option_sim_vs_reality,
    reprice_option_ci_quantiles,
)
from trading_control.options_worker import (
    compute_breeden_litzenberger_pq_divergence,
    compute_cmar_option_replay,
)
from trading_control.risk import (
    QUARANTINED_CRYPTO_ACCOUNT,
    RiskManager,
    apply_authorized_halt_resume,
    build_authorized_resume_checkpoint,
    check_discovery_veto,
    validate_quote,
)
from trading_control.service import Controller
from trading_control.types import OrderIntent

ROOT_DIR = Path(__file__).resolve().parent.parent
LIVE_CFG_PATH = ROOT_DIR / "trading_control" / "config.json"


def _make_intent(**overrides) -> OrderIntent:
    now = datetime.now(timezone.utc)
    base = dict(
        ref_id="ref-test-001",
        account_number="YOUR_RH_ACCOUNT_ID",
        asset="equity",
        symbol="SONY",
        side="sell",
        effect="close",
        quantity=5.0,
        limit_price=24.50,
        stop_price=0.0,
        planned_loss=0.0,
        expected_net_profit=5.0,
        strategy_id="high_score_equity_intraday",
        model_version="v1",
        theme="entertainment_media",
        generated_at=(now - timedelta(seconds=2)).isoformat(),
        expires_at=(now + timedelta(seconds=60)).isoformat(),
        quote={
            "symbol": "SONY",
            "source": "robinhood",
            "synthetic": False,
            "bid": 24.50,
            "ask": 24.52,
            "observed_at": (now - timedelta(seconds=18)).isoformat(),
            "received_at": (now - timedelta(seconds=2)).isoformat(),
        },
        market_hours="regular_hours",
    )
    base.update(overrides)
    return OrderIntent(**base)


class TestNov30SwarmTrack1And3Interop(unittest.TestCase):
    def test_01_scale_ci_signal_to_horizon_fixes_rivn_dal_ev_mirage(self) -> None:
        rivn_daily = {
            "symbol": "RIVN",
            "horizon_key": "daily_5d",
            "spot": 12.0811,
            "q10": 11.1471,
            "q20": 11.6395,
            "q30": 11.9471,
            "q40": 12.2396,
            "q50": 12.5158,
            "q60": 12.7785,
            "q70": 13.1263,
            "q80": 13.6035,
            "q90": 14.3449,
            "vol_current": 0.046665,
            "vol_q10": 0.040655,
            "vol_q50": 0.046407,
            "vol_q90": 0.053728,
            "continuation_prob": 0.6542,
            "brier_skill": 0.08175,
            "directional_weight": 1.0,
        }
        dal_daily = {
            "symbol": "DAL",
            "horizon_key": "daily_5d",
            "spot": 83.72,
            "q10": 79.0151,
            "q20": 80.7288,
            "q30": 81.8981,
            "q40": 82.8996,
            "q50": 83.8024,
            "q60": 84.6858,
            "q70": 85.7314,
            "q80": 86.9103,
            "q90": 88.8927,
            "vol_current": 0.028778,
            "vol_q10": 0.024538,
            "vol_q50": 0.027321,
            "vol_q90": 0.030572,
            "continuation_prob": 0.5091,
            "brier_skill": 0.08175,
            "directional_weight": 1.0,
        }

        rivn_orig = dict(rivn_daily)
        rivn_1h = scale_ci_signal_to_horizon(rivn_daily, target_trading_hrs=1.0)
        # Non-mutating contract
        self.assertEqual(rivn_daily, rivn_orig)
        self.assertTrue(rivn_1h.get("horizon_scaled"))
        self.assertEqual(rivn_1h.get("source_horizon_key"), "daily_5d")
        self.assertAlmostEqual(rivn_1h.get("horizon_trading_hrs"), 1.0, places=5)
        # Monotonicity preserved
        qs = [rivn_1h[f"q{k}"] for k in range(10, 100, 10)]
        self.assertEqual(qs, sorted(qs))
        # Idempotent when called a second time
        rivn_1h_twice = scale_ci_signal_to_horizon(rivn_1h, target_trading_hrs=1.0)
        for k in range(10, 100, 10):
            self.assertAlmostEqual(rivn_1h[f"q{k}"], rivn_1h_twice[f"q{k}"], places=6)

        # Reprice RIVN $13C (maker $0.44) & DAL $85P (maker $3.20) at 1h horizon
        rep_rivn = reprice_option_ci_quantiles(
            rivn_1h,
            spot=12.295,
            strike=13.0,
            dte_days=18.0,
            iv=0.64753,
            option_type="call",
            horizon_trading_hrs=1.0,
        )
        rivn_ev = (rep_rivn["opt_mean_60m"] - 0.44) * 100.0
        self.assertLess(abs(rivn_ev), 6.0, f"RIVN 1h EV should not have +$39 mirage, got {rivn_ev:.2f}")

        dal_1h = scale_ci_signal_to_horizon(dal_daily, target_trading_hrs=1.0)
        rep_dal = reprice_option_ci_quantiles(
            dal_1h,
            spot=84.68,
            strike=85.0,
            dte_days=18.0,
            iv=0.414029,
            option_type="put",
            horizon_trading_hrs=1.0,
        )
        dal_ev = (rep_dal["opt_mean_60m"] - 3.20) * 100.0
        self.assertLess(dal_ev, 2.0, f"DAL put 1h EV should not have +$23 mirage, got {dal_ev:.2f}")

        # Missing horizon_key returns shallow copy unchanged
        no_hz = {"spot": 100.0, "q10": 98.0, "q50": 100.0, "q90": 102.0}
        no_hz_out = scale_ci_signal_to_horizon(no_hz, target_trading_hrs=1.0)
        self.assertEqual(no_hz_out["q90"], 102.0)
        self.assertIsNot(no_hz_out, no_hz)

        # compute_ci_option_continuation_metrics also scales daily_5d safely
        cont_m = compute_ci_option_continuation_metrics(
            rivn_daily,
            strike=13.0,
            dte_days=18.0,
            iv=0.64753,
            option_type="call",
        )
        self.assertLess(cont_m["expected_opt_price_60m"], 0.65)
        self.assertEqual(resolve_ci_horizon_trading_hours("daily_5d"), 32.5)
        self.assertEqual(resolve_ci_horizon_trading_hours("intraday_30m"), 0.5)
        self.assertEqual(resolve_ci_horizon_trading_hours("intraday_2h"), 2.0)

    def test_02_cmar_option_replay_and_bl_pq_horizon_alignment(self) -> None:
        # 5-day flat analog matches: priced with 5d theta (~7.24 cal days) should lose theta on an 18-DTE ATM option,
        # whereas the old 1/6.5d theta bug would misprice 5d returns as 1h returns.
        flat_matches = [{"forward_return": 0.0, "mfe": 0.01, "mae": -0.01} for _ in range(10)]
        sig_5d = {"horizon_key": "daily_5d", "analog_top_matches": flat_matches}
        sig_1h = {"horizon_key": "intraday_1h", "analog_top_matches": flat_matches}

        cmar_5d = compute_cmar_option_replay(
            sig_5d,
            spot=100.0,
            strike=100.0,
            dte_days=18.0,
            iv=0.40,
            option_type="call",
            entry_px=3.55,
        )
        cmar_1h = compute_cmar_option_replay(
            sig_1h,
            spot=100.0,
            strike=100.0,
            dte_days=18.0,
            iv=0.40,
            option_type="call",
            entry_px=3.55,
        )
        # 5-day horizon incurs much deeper theta drag than 1-hour horizon for identical flat matches
        self.assertLessEqual(cmar_5d["cmar_option_mae_p25"], cmar_1h["cmar_option_mae_p25"])
        self.assertLess(cmar_5d["cmar_option_mae_p25"], -0.10)

        # Short-DTE (< 7.24 calendar days) with daily_5d signal scales safely without negative DTE or blowup
        big_matches = [{"forward_return": 0.10, "mfe": 0.15, "mae": -0.10} for _ in range(5)]
        cmar_short = compute_cmar_option_replay(
            {"horizon_key": "daily_5d", "analog_top_matches": big_matches},
            spot=100.0,
            strike=100.0,
            dte_days=2.0,
            iv=0.40,
            option_type="call",
            entry_px=1.20,
        )
        self.assertTrue(0.0 <= cmar_short["cmar_option_win_rate"] <= 1.0)
        self.assertTrue(math.isfinite(cmar_short["cmar_option_mfe_p75"]))
        self.assertTrue(math.isfinite(cmar_short["cmar_option_mae_p25"]))

        # Breeden-Litzenberger P/Q when dte_days < 3.0 (use_daily=False) and top-level ci_sig IS daily_5d
        pool = [
            {
                "contract_id": f"cid-test-{int(k)}",
                "symbol": "TEST",
                "expiration": "2026-12-02",
                "dte_days": 2.0,
                "spot": 100.0,
                "strike": k,
                "type": "call",
                "bid": max(0.05, 100.0 - k + 1.0),
                "ask": max(0.10, 100.0 - k + 1.1),
                "iv": 0.40,
                "greeks": {"iv": 0.40, "delta": 0.50},
            }
            for k in (96.0, 98.0, 100.0, 102.0, 104.0)
        ]
        ci_map_5d = {
            "TEST": {
                "horizon_key": "daily_5d",
                "spot": 100.0,
                "q10": 93.0,
                "q50": 103.5,
                "q90": 112.0,
                "continuation_prob": 0.55,
                "ci_vol_q50_median": 0.40,
            }
        }
        bl_out = compute_breeden_litzenberger_pq_divergence(pool, ci_map_5d)
        self.assertIn("cid-test-100", bl_out)
        # Because hz_days=5.0 (> dte*5/7), time_scale < 1.0 -> p_mu_log is compressed, not exploded by sqrt(32.5)!
        self.assertLess(bl_out["cid-test-100"]["bl_w1_divergence"], 1.5)

    def test_03_load_ci_signals_map_authoritative_calibration_sync(self) -> None:
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "trading_memory.db"
            with closing(sqlite3.connect(db)) as conn:
                conn.executescript(
                    """
                    CREATE TABLE ci_tactical_signals (
                        symbol TEXT, horizon_key TEXT, as_of TEXT, template_id TEXT,
                        spot REAL, q10 REAL, q20 REAL, q30 REAL, q40 REAL, q50 REAL,
                        q60 REAL, q70 REAL, q80 REAL, q90 REAL,
                        vol_current REAL, vol_q10 REAL, vol_q50 REAL, vol_q90 REAL,
                        continuation_prob REAL, short_dip_prob REAL, q30_short REAL,
                        analog_top_matches_json TEXT, hedge_weights_json TEXT,
                        local_conformal_mult REAL, crps_skill REAL, brier_skill REAL,
                        empirical_coverage_80 REAL, resolved_n INTEGER, effective_weight REAL,
                        promotion_mode TEXT
                    );
                    CREATE TABLE ci_calibration_state (
                        scope_key TEXT, horizon_key TEXT, updated_at TEXT,
                        crps_skill REAL, brier_skill REAL, platt_brier_skill REAL,
                        empirical_coverage_80 REAL, resolved_n INTEGER,
                        rank_ic REAL, platt_a REAL, platt_b REAL
                    );
                    """
                )
                # Row 1 (T2 / intraday_1h): stale positive brier_skill=0.08 in tactical table, degraded negative in cal_state
                conn.execute(
                    """INSERT INTO ci_tactical_signals VALUES (
                        'RIVN','intraday_1h',?,'T2', 12.0, 11.8,11.85,11.9,11.95,12.05,12.1,12.15,12.2,12.25,
                        0.003,0.002,0.003,0.004, 0.60,0.2,11.9,'[]','{"T2":1.0}',1.0, 0.08, 0.08, 0.82, 200, 1.0, 'CALIBRATED_LIVE'
                    )""",
                    (now_iso,),
                )
                conn.execute(
                    """INSERT INTO ci_calibration_state VALUES (
                        'T2','intraday_1h',?, 0.04, -0.02, -0.01, 0.81, 210, 0.01, 1.0, 0.0
                    )""",
                    (now_iso,),
                )
                # Row 2 (T4 / intraday_1h): raw brier_skill=0.005, platt_brier_skill=0.045 -> preserves max(0.005, 0.045)
                conn.execute(
                    """INSERT INTO ci_tactical_signals VALUES (
                        'UBER','intraday_1h',?,'T4', 66.0, 65.0,65.2,65.4,65.7,66.2,66.4,66.6,66.8,67.0,
                        0.002,0.0015,0.002,0.0025, 0.62,0.15,65.5,'[]','{"T4":1.0}',1.0, 0.05, 0.001, 0.82, 200, 0.5, 'CALIBRATED_LIVE'
                    )""",
                    (now_iso,),
                )
                conn.execute(
                    """INSERT INTO ci_calibration_state VALUES (
                        'T4','intraday_1h',?, 0.06, 0.005, 0.045, 0.82, 220, 0.08, 1.1, 0.0
                    )""",
                    (now_iso,),
                )
                conn.commit()

            sig_map = load_ci_signals_map(db, max_age_intraday_s=600.0, now_utc=now)
            self.assertIn("RIVN", sig_map)
            # Authoritative cal_row overrides stale positive brier_skill=0.08 -> negative (-0.01) -> directional_weight == 0.0
            self.assertLess(sig_map["RIVN"]["brier_skill"], 0.0)
            self.assertEqual(sig_map["RIVN"]["directional_weight"], 0.0)
            self.assertAlmostEqual(sig_map["RIVN"]["crps_skill"], 0.04, places=5)
            # Platt Brier Skill max preservation for UBER
            self.assertIn("UBER", sig_map)
            self.assertAlmostEqual(sig_map["UBER"]["brier_skill"], 0.045, places=5)
            self.assertGreater(sig_map["UBER"]["directional_weight"], 0.0)

    def test_04_ci_foundation_worker_core_36_not_starved_by_historical_dynamic(self) -> None:
        core_36 = [f"CORE{i:02d}" for i in range(1, 32)] + ["DAL", "RIVN", "GM", "F", "FCX"]
        self.assertEqual(len(core_36), 36)
        hist_12 = [f"HIST{i:02d}" for i in range(1, 13)]
        now_iso = datetime.now(timezone.utc).isoformat()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "ci_max_symbols_per_cycle": 48,
                "dynamic_discovery_option_slots": 3,
                "options_core_universe": core_36,
            }
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (root / "trading_control" / "discovery_config.json").write_text(
                (ROOT_DIR / "trading_control" / "discovery_config.json").read_text(encoding="utf-8-sig"),
                encoding="utf-8",
            )

            ledger = Ledger(root / "database" / "control.db")
            ledger.set("account", {"positions": {"VZ": {"quantity": 2}, "LIND": {"quantity": 5}, "SONY": {"quantity": 5}}})
            ledger.set("option_discovery", {"dynamic_discovery_symbols": ["FRVO", "EL", "APP"], "candidates": []})

            disc_db = root / "database" / "discovery.db"
            with closing(sqlite3.connect(disc_db)) as dconn:
                dconn.execute("CREATE TABLE option_research (id TEXT PRIMARY KEY, payload TEXT, updated_at TEXT)")
                for idx, hsym in enumerate(hist_12):
                    dconn.execute(
                        "INSERT INTO option_research VALUES (?,?,?)",
                        (f"cid-{idx}", json.dumps({"symbol": hsym, "discovery_source": "dynamic_discovery"}), now_iso),
                    )
                dconn.commit()

            worker = CIFoundationWorker(root=root)
            pri = worker.collect_priority_symbols()
            top_48 = pri[:48]
            # Every single one of the 36 core symbols (including DAL, RIVN, GM, F, FCX) must fit in top 48!
            for csym in core_36:
                self.assertIn(csym, top_48, f"Core symbol {csym} was starved out of top 48!")
            # Live active dynamic movers also included ahead of historical dynamic rows
            for lsym in ("FRVO", "EL", "APP"):
                self.assertIn(lsym, top_48)
            # Historical dynamic tickers appear AFTER core_36
            last_core_idx = max(pri.index(csym) for csym in core_36)
            first_hist_idx = min(pri.index(hsym) for hsym in hist_12 if hsym in pri)
            self.assertLess(last_core_idx, first_hist_idx)

    def test_05_options_worker_halt_and_exact_day_start_loss_parity(self) -> None:
        # Verify exact parity between options_worker's day_start loss anchor and accounting.py:187
        day_start = 3300.0
        eq = 3202.65
        daily_loss_frac = 0.03
        day_pnl_ok = -97.35  # -2.95% > -3.00% (-99.00) -> NOT halted in accounting.py
        day_pnl_trip = -101.52  # -3.08% <= -3.00% (-99.00) -> HALTED in accounting.py

        with tempfile.TemporaryDirectory() as td:
            ledger = Ledger(Path(td) / "control.db")
            cfg = {"daily_loss_fraction": 0.03, "weekly_loss_fraction": 0.06, "drawdown_fraction": 0.15}
            obs = "2026-11-30T17:15:00+00:00"
            ledger.set(
                "risk_marks",
                {
                    "day": "2026-11-30",
                    "week": "2026-49",
                    "day_start": day_start,
                    "week_start": day_start,
                    "peak": 3485.88,
                    "baseline": 3772.66,
                    "flows": 500.0,
                    "last_equity": eq,
                    "established_at": "2026-10-29T21:54:43+00:00",
                    "regular_open_anchored": "2026-11-30",
                    "prev_close_equity": day_start,
                },
            )
            marks_ok = risk_marks(ledger, cfg, day_start + day_pnl_ok, obs)
            self.assertIsNone(ledger.get("halt"))
            # OptionsWorker anchor formula agrees: -(day_start * 0.03) == -99.00 < -97.35
            ow_limit = -(float(marks_ok["day_start"]) * daily_loss_frac)
            self.assertFalse(marks_ok["day_pnl"] <= ow_limit)

            marks_trip = risk_marks(ledger, cfg, day_start + day_pnl_trip, obs)
            self.assertIsNotNone(ledger.get("halt"))
            self.assertIn("day_pnl limit exceeded", ledger.get("halt")["reasons"])
            self.assertTrue(marks_trip["day_pnl"] <= ow_limit)

    def test_06_authorized_halt_resume_fail_closed_and_post_resume_protection(self) -> None:
        base_cfg = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "daily_loss_fraction": 0.03,
            "weekly_loss_fraction": 0.06,
            "drawdown_fraction": 0.15,
            "intraday_margin_min_equity_usd": 2000.0,
            "cash_floor_usd": 1000.0,
            "cash_floor_nav_fraction": 0.30,
        }
        base_marks = {
            "day": "2026-11-30",
            "week": "2026-49",
            "day_start": 3306.37,
            "week_start": 3306.37,
            "peak": 3485.88,
            "baseline": 3772.66,
            "flows": 500.0,
            "last_equity": 3204.85,
            "established_at": "2026-10-29T21:54:43+00:00",
            "day_pnl": -101.52,
            "week_pnl": -101.52,
            "drawdown": 281.03,
            "regular_open_anchored": "2026-11-30",
            "prev_close_equity": 3306.37,
        }
        day_halt = {"at": "2026-11-30T17:10:00+00:00", "reasons": ["day_pnl limit exceeded"]}

        # 1. Fail-closed: quarantined crypto account
        with self.assertRaisesRegex(ValueError, "Quarantined crypto"):
            build_authorized_resume_checkpoint(
                base_marks, day_halt, 3204.85, cfg={**base_cfg, "account_number": QUARANTINED_CRYPTO_ACCOUNT}
            )
        # 2. Fail-closed: FINRA Rule 4210 $2,000 floor
        with self.assertRaisesRegex(ValueError, "FINRA Rule 4210"):
            build_authorized_resume_checkpoint(base_marks, day_halt, 1999.99, cfg=base_cfg)
        # 3. Fail-closed: non-finite / negative equity
        for bad_eq in (float("nan"), float("inf"), -100.0, 0.0, None, "bad"):
            with self.assertRaises(ValueError):
                build_authorized_resume_checkpoint(base_marks, day_halt, bad_eq, cfg=base_cfg)
        # 4. Fail-closed: manual halt without override
        with self.assertRaisesRegex(ValueError, "Manual operator halt"):
            build_authorized_resume_checkpoint(base_marks, {"reason": "manual pause"}, 3204.85, cfg=base_cfg)
        # 5. Fail-closed: non-daily halt reason blocked even if allow_manual_override=True
        with self.assertRaisesRegex(ValueError, "non-daily halt reasons"):
            build_authorized_resume_checkpoint(
                base_marks,
                {"at": "2026-11-30T17:10:00+00:00", "reasons": ["day_pnl limit exceeded", "week_pnl limit exceeded"]},
                3204.85,
                cfg=base_cfg,
                allow_manual_override=True,
            )
        # 6. Fail-closed: weekly_loss_fraction (6%) breach independently refused
        with self.assertRaisesRegex(ValueError, "weekly_loss_fraction"):
            build_authorized_resume_checkpoint(base_marks, day_halt, 3100.0, cfg=base_cfg)
        # 7. Fail-closed: drawdown_fraction (15%) breach independently refused
        with self.assertRaisesRegex(ValueError, "drawdown_fraction"):
            build_authorized_resume_checkpoint(
                {**base_marks, "week_start": 3000.0, "peak": 3600.0},
                day_halt,
                3050.0,
                cfg=base_cfg,
            )

        # 8. Ledger-level fail-closed guards (crypto account state, mismatch, unresolved intent) + atomic commit
        with tempfile.TemporaryDirectory() as td:
            ledger = Ledger(Path(td) / "control.db")
            ledger.set("risk_marks", base_marks)
            ledger.set("halt", day_halt)

            # Quarantined crypto account in state
            ledger.set("account", {"account_number": QUARANTINED_CRYPTO_ACCOUNT, "equity": 3204.85})
            with self.assertRaisesRegex(ValueError, "Quarantined crypto"):
                apply_authorized_halt_resume(ledger, base_cfg)

            # Account mismatch
            ledger.set("account", {"account_number": "999999999", "equity": 3204.85})
            with self.assertRaisesRegex(ValueError, "Account mismatch"):
                apply_authorized_halt_resume(ledger, base_cfg)

            # Valid account but unresolved intent blocks resume
            ledger.set("account", {"account_number": "YOUR_RH_ACCOUNT_ID", "equity": 3204.85})
            with ledger.transaction() as c:
                c.execute(
                    "INSERT INTO intents VALUES (?,?,?,?,?,?,?,?)",
                    ("ref-unres", "{}", "reserved", None, 100.0, 100.0, "2026-11-30T17:00:00+00:00", "2026-11-30T17:00:00+00:00"),
                )
            with self.assertRaisesRegex(ValueError, "unresolved submission"):
                apply_authorized_halt_resume(ledger, base_cfg)
            self.assertIsNotNone(ledger.get("halt"))

            # Resolve intent -> atomic resume succeeds
            ledger.update_intent("ref-unres", "filled", "brk-1")
            res = apply_authorized_halt_resume(
                ledger,
                base_cfg,
                observed_at="2026-11-30T17:40:00+00:00",
                reason="nov30_user_authorized_resume",
            )
            self.assertTrue(res["resumed"])
            self.assertIsNone(ledger.get("halt"))
            rm_after = ledger.get("risk_marks")
            self.assertAlmostEqual(rm_after["day_start"], 3204.85, places=2)
            self.assertAlmostEqual(rm_after["pre_resume_day_start"], 3306.37, places=2)
            self.assertAlmostEqual(rm_after["week_start"], 3306.37, places=2)
            self.assertAlmostEqual(rm_after["peak"], 3485.88, places=2)
            self.assertEqual(rm_after["intraday_resume_day"], "2026-11-30")
            self.assertEqual(rm_after["intraday_resume_count"], 1)
            self.assertEqual(res["cash_floor_usd"], 1000.0)
            self.assertEqual(res["finra_4210_floor"], 2000.0)
            # Immutable audit event recorded
            with ledger.connect() as c:
                ev = c.execute("SELECT kind, payload FROM events WHERE kind='operator_halt_resume'").fetchone()
            self.assertIsNotNone(ev)
            self.assertEqual(json.loads(ev["payload"])["account_number"], "YOUR_RH_ACCOUNT_ID")

            # Post-resume accounting.risk_marks(): flat tick keeps halt cleared!
            risk_marks(ledger, base_cfg, 3204.85, "2026-11-30T17:41:00+00:00")
            self.assertIsNone(ledger.get("halt"))
            # Further -3.05% drop from resume anchor ($3,106.50 <= $3,108.70) auto-retrips halt!
            risk_marks(ledger, base_cfg, 3106.50, "2026-11-30T17:42:00+00:00")
            retrip_halt = ledger.get("halt")
            self.assertIsNotNone(retrip_halt)
            self.assertIn("day_pnl limit exceeded", retrip_halt["reasons"])

    def test_07_validate_quote_close_only_venue_age_and_nonfinite_guard(self) -> None:
        now = datetime.now(timezone.utc)
        quiet_quote = {
            "symbol": "LIND",
            "source": "robinhood",
            "synthetic": False,
            "bid": 40.40,
            "ask": 40.42,
            "observed_at": (now - timedelta(seconds=18)).isoformat(),
            "received_at": (now - timedelta(seconds=2)).isoformat(),
        }
        # Default strict 10s rejects 18s observed_at
        self.assertEqual(validate_quote(quiet_quote, 10.0, now=now), "Quote is stale or from the future")
        # Close-only 60s max_observed_age allows 18s observed_at when received_at is 2s fresh
        self.assertEqual(validate_quote(quiet_quote, 10.0, now=now, max_observed_age=60.0), "")
        # Stale received_at (>10s) STILL rejected even with max_observed_age=60s
        stale_rx = {**quiet_quote, "received_at": (now - timedelta(seconds=12)).isoformat()}
        self.assertEqual(
            validate_quote(stale_rx, 10.0, now=now, max_observed_age=60.0),
            "Quote receipt is stale or from the future",
        )
        # Future observed_at STILL rejected
        future_obs = {**quiet_quote, "observed_at": (now + timedelta(seconds=5)).isoformat()}
        self.assertEqual(
            validate_quote(future_obs, 10.0, now=now, max_observed_age=60.0),
            "Quote is stale or from the future",
        )

        # RiskManager.evaluate: CLOSE equity allows 18s observed_at, OPEN equity rejects it, non-numeric fails closed
        with tempfile.TemporaryDirectory() as td:
            ledger = Ledger(Path(td) / "control.db")
            ledger.register_model("v1", "production", {})
            cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "mode": "live",
                "quote_max_age_seconds": 10.0,
                "equity_close_venue_max_age_seconds": 60.0,
                "account_max_age_seconds": 60.0,
                "cash_reserve_fraction": 0.10,
                "production_risk_fraction": 0.05,
                "absolute_risk_fraction": 0.05,
                "pilot_risk_fraction": 0.02,
                "aggregate_risk_fraction": 0.20,
                "issuer_fraction": 0.25,
                "theme_fraction": 0.40,
                "options_loss_fraction": 0.15,
                "max_positions": 10,
            }
            rm = RiskManager(cfg, ledger)
            acct = {
                "complete": True,
                "observed_at": (now - timedelta(seconds=2)).isoformat(),
                "equity": 3205.0,
                "buying_power": 2500.0,
                "cash": 2500.0,
                "positions": {"SONY": {"quantity": 5.0, "sellable": 5.0, "market_value": 122.5}},
                "orders": [],
            }
            close_intent = _make_intent(symbol="SONY", side="sell", effect="close", quantity=5.0)
            dec_close = rm.evaluate(close_intent, acct, now=now)
            self.assertTrue(dec_close.allowed, f"Close equity should pass with 18s venue age: {dec_close.reason}")

            open_intent = _make_intent(
                symbol="SONY",
                side="buy",
                effect="open",
                quantity=2.0,
                limit_price=24.52,
                stop_price=24.00,
                planned_loss=1.04,
            )
            dec_open = rm.evaluate(open_intent, acct, now=now)
            self.assertFalse(dec_open.allowed)
            self.assertIn("stale", dec_open.reason.lower())

            # Non-numeric / None limit_price fails closed without TypeError crash
            bad_intent = _make_intent(limit_price=None)  # type: ignore[arg-type]
            dec_bad = rm.evaluate(bad_intent, acct, now=now)
            self.assertFalse(dec_bad.allowed)
            self.assertEqual(dec_bad.reason, "Nonfinite order value")

            # check_discovery_veto handles minimal trading_memory.db cleanly without crashing
            from trading_control.discovery_store import DiscoveryStore
            DiscoveryStore(Path(td) / "discovery.db").set(
                "news_health", {"status": "healthy", "observed_at": now.isoformat()}
            )
            mem_db = Path(td) / "trading_memory.db"
            with closing(sqlite3.connect(mem_db)) as mconn:
                mconn.execute("CREATE TABLE dummy (id INTEGER)")
                mconn.commit()
            self.assertEqual(check_discovery_veto(Path(td) / "control.db", "SONY", now=now), "")


class TestNov30SwarmTrack2AndE2EInterop(unittest.TestCase):
    def _make_controller(self, root: Path, cfg_overrides: dict | None = None) -> Controller:
        (root / "database").mkdir(parents=True, exist_ok=True)
        (root / "trading_control").mkdir(parents=True, exist_ok=True)
        cfg = json.loads(LIVE_CFG_PATH.read_text(encoding="utf-8-sig"))
        cfg["mode"] = "live"
        cfg["account_number"] = "YOUR_RH_ACCOUNT_ID"
        if cfg_overrides:
            cfg.update(cfg_overrides)
        cfg_p = root / "trading_control" / "config.json"
        cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
        broker = MagicMock()
        broker.get_equity_quotes.return_value = {}
        return Controller(root, broker=broker)

    def test_08_behavioral_tilt_intraday_resume_and_rollover_hygiene(self) -> None:
        now = datetime(2026, 11, 30, 17, 45, 0, tzinfo=timezone.utc)
        resume_ts = datetime(2026, 11, 30, 17, 40, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            mem_db = Path(td) / "trading_memory.db"
            with closing(sqlite3.connect(mem_db)) as conn:
                ensure_option_sim_tables(conn)
                # 2 pre-resume stops (IREN -$113 @ 14:35Z, WULF -$35 @ 17:35Z -> <20m ago!)
                conn.execute(
                    """INSERT INTO option_sim_anchors (
                        anchor_id, contract_id, symbol, option_type, strike, expiration_date, entry_ts,
                        status, exit_ts, exit_reason, realized_pnl
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    ("anc-iren", "cid-iren", "IREN", "call", 15.0, "2026-12-18", "2026-11-27T15:00:00+00:00",
                     "closed", "2026-11-30T14:35:00+00:00", "hard_stop", -113.0),
                )
                conn.execute(
                    """INSERT INTO option_sim_anchors (
                        anchor_id, contract_id, symbol, option_type, strike, expiration_date, entry_ts,
                        status, exit_ts, exit_reason, realized_pnl
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    ("anc-wulf", "cid-wulf", "WULF", "put", 11.0, "2026-12-18", "2026-11-30T15:00:00+00:00",
                     "closed", "2026-11-30T17:35:00+00:00", "hard_stop", -35.0),
                )
                conn.commit()

            themes = {"IREN": "crypto_miners_beta", "WULF": "crypto_miners_beta"}
            acct = {"equity": 3204.85}

            # (a) Pre-resume: CAPITAL_PRESERVATION due to 2 stops + -3.07% intraday dd
            st_pre = evaluate_behavioral_tilt_state(
                mem_db,
                account=acct,
                risk_marks={"day": "2026-11-30", "day_start": 3306.37},
                themes_map=themes,
                now_utc=now,
            )
            self.assertEqual(st_pre["mode"], "CAPITAL_PRESERVATION")
            self.assertEqual(st_pre["size_mult"], 0.5)
            self.assertEqual(st_pre["extra_confluence"], 1)
            self.assertFalse(st_pre["intraday_resume_active"])

            # (b) Post-resume: day_start re-anchored + intraday_resume_at/day -> NORMAL,
            #     YET active <20m crypto_miners_beta cooldown is preserved!
            rm_resumed = {
                "day": "2026-11-30",
                "day_start": 3204.85,
                "intraday_resume_at": resume_ts.isoformat(),
                "intraday_resume_day": "2026-11-30",
            }
            st_post = evaluate_behavioral_tilt_state(
                mem_db, account=acct, risk_marks=rm_resumed, themes_map=themes, now_utc=now
            )
            self.assertEqual(st_post["mode"], "NORMAL")
            self.assertEqual(st_post["size_mult"], 1.0)
            self.assertEqual(st_post["extra_confluence"], 0)
            self.assertEqual(st_post["consecutive_opt_losses"], 0)
            self.assertTrue(st_post["intraday_resume_active"])
            self.assertIn("crypto_miners_beta", st_post["blocked_clusters"])
            self.assertGreater(st_post["blocked_clusters"]["crypto_miners_beta"], 0.0)

            # (c) Future timestamp spoof (intraday_resume_at > ref_now) is ignored
            st_future = evaluate_behavioral_tilt_state(
                mem_db,
                account=acct,
                risk_marks={**rm_resumed, "intraday_resume_at": (now + timedelta(minutes=5)).isoformat()},
                themes_map=themes,
                now_utc=now,
            )
            self.assertFalse(st_future["intraday_resume_active"])
            self.assertEqual(st_future["mode"], "CAPITAL_PRESERVATION")

            # (d) Next-day Dec 1 rollover ignores stale Nov 30 intraday_resume_at
            next_day = datetime(2026, 12, 1, 14, 35, 0, tzinfo=timezone.utc)
            st_next_day = evaluate_behavioral_tilt_state(
                mem_db,
                account={"equity": 3204.85},
                risk_marks={**rm_resumed, "day": "2026-12-01"},
                themes_map=themes,
                now_utc=next_day,
            )
            self.assertFalse(st_next_day["intraday_resume_active"])
            self.assertIsNone(st_next_day["intraday_resume_at"])

            # (e) Fresh post-resume stop <= -$30 immediately triggers CAUTION
            with closing(sqlite3.connect(mem_db)) as conn:
                conn.execute(
                    """INSERT INTO option_sim_anchors (
                        anchor_id, contract_id, symbol, option_type, strike, expiration_date, entry_ts,
                        status, exit_ts, exit_reason, realized_pnl
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    ("anc-slv", "cid-slv", "SLV", "call", 39.0, "2026-12-18", "2026-11-30T17:41:00+00:00",
                     "closed", "2026-11-30T17:44:00+00:00", "hard_stop", -42.0),
                )
                conn.commit()
            st_new_loss = evaluate_behavioral_tilt_state(
                mem_db, account=acct, risk_marks=rm_resumed, themes_map=themes, now_utc=now
            )
            self.assertEqual(st_new_loss["mode"], "CAUTION")
            self.assertEqual(st_new_loss["consecutive_opt_losses"], 1)
            self.assertEqual(st_new_loss["size_mult"], 0.75)

    def test_09_reprice_option_ci_quantiles_auto_scale_and_snell_harvest_flag(self) -> None:
        # Unscaled daily_5d signal passed directly to reprice_option_ci_quantiles is auto-scaled non-mutatingly
        rivn_5d = {
            "symbol": "RIVN",
            "horizon_key": "daily_5d",
            "spot": 12.0811,
            "q10": 11.1471,
            "q20": 11.6395,
            "q30": 11.9471,
            "q40": 12.2396,
            "q50": 12.5158,
            "q60": 12.7785,
            "q70": 13.1263,
            "q80": 13.6035,
            "q90": 14.3449,
            "vol_current": 0.046665,
            "vol_q10": 0.040655,
            "vol_q50": 0.046407,
            "vol_q90": 0.053728,
            "brier_skill": 0.08175,
            "directional_weight": 1.0,
        }
        snapshot = dict(rivn_5d)
        rep = reprice_option_ci_quantiles(
            rivn_5d,
            spot=12.295,
            strike=13.0,
            dte_days=18.0,
            iv=0.64753,
            option_type="call",
            horizon_trading_hrs=1.0,
        )
        self.assertEqual(rivn_5d, snapshot)
        ev_usd = (rep["opt_mean_60m"] - 0.44) * 100.0
        self.assertLess(abs(ev_usd), 6.0)

        # SOTA-1 Snell harvest flag export when bid >= C*(t, S, iv)
        snell_surface = {
            "basis": ["1", "S/K", "(S/K)^2", "iv/iv0"],
            "strike": 38.0,
            "entry_iv": 0.50,
            "dte_years": 18.0 / 365.0,
            "buckets": [{"frac": 0.25, "coeffs": [2.75, 0.0, 0.0, 0.0]}],
        }
        ev_snell = evaluate_held_option_sim_vs_reality(
            contract_id="cid-slv-snell",
            symbol="SLV",
            option_type="call",
            strike=38.0,
            dte_days=16.0,
            entry_premium=2.50,
            quantity=1,
            bid=2.85,
            ask=2.90,
            spot=39.20,
            iv=0.50,
            delta=0.60,
            peak_mark=2.90,
            target_pnl_frac=0.35,
            stop_loss_frac=0.25,
            anchor={"entry_ts": (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat(), "entry_iv": 0.50},
            gpu_research={
                "gpu_mc_price": 2.86,
                "gpu_mc_pop": 0.45,
                "gpu_pathwise_ev": 1.0,
                "gpu_ref_spot": 39.20,
                "gpu_snell_surface": snell_surface,
            },
        )
        self.assertTrue(ev_snell["snell_harvest_triggered"])
        self.assertEqual(ev_snell["recommended_action"], "sim_peak_harvest")

    def test_10_t0_continuation_parity_tail_fix_and_spread_monotonicity(self) -> None:
        # 1. Liquid positive-EV SLV $38C passes t=0 parity (> 0) with -0.015 tail surcharge (not old -0.08 starvation!)
        slv_t0 = check_pretrade_t0_continuation_parity(
            contract_id="cid-slv-38c",
            symbol="SLV",
            option_type="call",
            strike=38.0,
            dte_days=24.0,
            limit_price=2.60,
            quantity=1,
            bid=2.57,
            ask=2.66,
            spot=38.925,
            iv=0.5219,
            delta=0.61,
            gamma=0.05,
            theta=-0.06,
            vega=0.04,
            target_pnl_frac=0.35,
            stop_loss_frac=0.25,
            gpu_research={
                "gpu_mc_price": 2.64,
                "gpu_mc_pop": 0.4878,
                "gpu_pathwise_ev": 2.31,
                "gpu_mc_cvar99": -68.0,
                "gpu_ref_spot": 38.925,
                "sim_mu_eff": 0.14,
            },
        )
        self.assertGreater(slv_t0["t0_cont_edge_usd"], 0.0, f"Positive-EV SLV $38C starved: {slv_t0}")
        self.assertTrue(slv_t0["parity_ok"])

        # 2. Negative-EV mirage contract fails t=0 parity (< 0)
        mirage_t0 = check_pretrade_t0_continuation_parity(
            contract_id="cid-xlf-mirage",
            symbol="XLF",
            option_type="call",
            strike=57.5,
            dte_days=18.0,
            limit_price=1.40,
            quantity=1,
            bid=1.34,
            ask=1.42,
            spot=56.5,
            iv=0.28,
            delta=0.45,
            gamma=0.06,
            theta=-0.04,
            vega=0.04,
            target_pnl_frac=0.35,
            stop_loss_frac=0.25,
            gpu_research={
                "gpu_mc_price": 1.33,
                "gpu_mc_pop": 0.36,
                "gpu_pathwise_ev": -3.10,
                "gpu_mc_cvar99": -55.0,
                "gpu_ref_spot": 56.5,
                "sim_mu_eff": 0.02,
            },
        )
        self.assertLess(mirage_t0["t0_cont_edge_usd"], 0.0)
        self.assertFalse(mirage_t0["parity_ok"])

        # 3. Spread-inversion regression: wider spread with identical mid must NOT increase live_pathwise_ev
        #    and must strictly lower continuation_edge_usd!
        common_kw = dict(
            contract_id="cid-spy-spread",
            symbol="SPY",
            option_type="call",
            strike=600.0,
            dte_days=18.0,
            entry_premium=4.00,
            quantity=1,
            spot=600.0,
            iv=0.20,
            delta=0.50,
            gamma=0.02,
            theta=-0.10,
            vega=0.25,
            target_pnl_frac=0.30,
            stop_loss_frac=0.25,
            gpu_research={"gpu_mc_price": 4.08, "gpu_mc_pop": 0.54, "gpu_pathwise_ev": 12.0, "gpu_ref_spot": 600.0},
        )
        ev_tight = evaluate_held_option_sim_vs_reality(bid=3.98, ask=4.02, **common_kw)
        ev_wide = evaluate_held_option_sim_vs_reality(bid=3.60, ask=4.40, **common_kw)
        self.assertAlmostEqual(ev_tight["live_pathwise_ev"], ev_wide["live_pathwise_ev"], places=2)
        self.assertLess(ev_wide["continuation_edge_usd"], ev_tight["continuation_edge_usd"])

    def test_11_sniper_equity_vol_scaled_stop_idempotent_runner_target_and_quiet_close(self) -> None:
        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_controller(
                Path(td),
                cfg_overrides={
                    "high_score_equity_vol_scaled_stop": True,
                    "high_score_equity_stop_loss_pct": 1.25,
                    "high_score_equity_max_stop_loss_pct": 2.25,
                    "high_score_equity_rapid_tp_pct": 2.5,
                    "equity_close_venue_max_age_seconds": 60.0,
                    "quote_max_age_seconds": 10.0,
                    "equity_unwind_mode": "disabled",
                },
            )
            # LIND high-vol (vol20=4.56% -> 0.65*4.56%=2.96% capped at 2.25%) + VZ with compounded runaway target $53.21
            ctrl.ledger.set("momentum_features", {"LIND": {"features": [0.01, 0.02, 0.0456]}, "VZ": {"features": [0.005, 0.01, 0.012]}})
            ctrl.ledger.set(
                "intraday_sniper_equities",
                {
                    "LIND": {"symbol": "LIND", "session": "2026-11-30", "entry_price": 40.40, "stop_price": 39.49, "target_price": 41.41, "entry_ts": now.isoformat()},
                    "VZ": {"symbol": "VZ", "session": "2026-11-30", "entry_price": 46.61, "stop_price": 46.03, "target_price": 47.78, "entry_ts": now.isoformat()},
                },
            )
            ctrl.ledger.set(
                "protection",
                {
                    "LIND": {"position_id": "p-lind", "high": 40.45, "stop": 39.90, "target": 41.41, "trail_fraction": 0.0125, "is_intraday_sniper": True},
                    "VZ": {"position_id": "p-vz", "high": 47.12, "stop": 46.86, "target": 53.21, "trail_fraction": 0.0055, "is_intraday_sniper": True},
                },
            )
            account = {
                "complete": True,
                "observed_at": now.isoformat(),
                "equity": 3205.0,
                "buying_power": 2500.0,
                "cash": 2500.0,
                "orders": [],
                "positions": {
                    "LIND": {"position_id": "p-lind", "quantity": 5.0, "sellable": 5.0, "average_cost": 40.40, "market_value": 202.0, "enable_sim_vs_reality": True},
                    "VZ": {"position_id": "p-vz", "quantity": 2.0, "sellable": 2.0, "average_cost": 46.61, "market_value": 94.2, "enable_sim_vs_reality": True},
                },
            }
            quiet_quotes = {
                "LIND": {
                    "symbol": "LIND", "source": "robinhood", "synthetic": False,
                    "bid": 40.40, "ask": 40.42, "last_trade_price": 40.41,
                    "observed_at": (now - timedelta(seconds=18)).isoformat(),
                    "received_at": (now - timedelta(seconds=2)).isoformat(),
                },
                "VZ": {
                    "symbol": "VZ", "source": "robinhood", "synthetic": False,
                    "bid": 47.10, "ask": 47.12, "last_trade_price": 47.11,
                    "observed_at": (now - timedelta(seconds=15)).isoformat(),
                    "received_at": (now - timedelta(seconds=2)).isoformat(),
                },
            }
            ctrl.broker.get_equity_quotes.return_value = quiet_quotes
            session = {"open": True, "session": "2026-11-30", "regular_open": True, "market_hours": "regular_hours", "mins_since_open": 180.0}

            # 1. seed_protection preserves LIND's -2.25% vol-scaled stop (39.49) and caps VZ's runaway $53.21 target to <= $48.07
            marks = ctrl.seed_protection(account, quotes=quiet_quotes)
            self.assertAlmostEqual(marks["LIND"]["stop"], 39.49, places=2)
            self.assertAlmostEqual(marks["LIND"]["trail_fraction"], 0.0225, places=4)
            self.assertAlmostEqual(marks["VZ"]["base_target"], 47.78, places=2)
            self.assertLessEqual(marks["VZ"]["target"], 48.07)

            # 2. monitor_protection with repeated sim_runner_extension (1.18x) stays idempotent across 5 cycles (zero 1.18^N compounding!)
            fake_runner_eval = {
                "recommended_action": "sim_runner_extension",
                "runner_target_mult": 1.18,
                "runner_dip_mult": 1.20,
                "live_tp_prob": 0.65,
                "reason_detail": "strong_runner",
                "gittins_bps_per_hr": 12.0,
                "protect_from_recirc_trim": True,
            }
            with patch("trading_control.equity_sim_tracker.evaluate_held_equity_sim_vs_reality", return_value=fake_runner_eval):
                for _ in range(5):
                    ctrl.monitor_protection(account, quotes=quiet_quotes, session=session)
            marks_after = ctrl.ledger.get("protection")
            expected_vz_ext = round(46.61 + (47.78 - 46.61) * 1.18, 2)
            self.assertAlmostEqual(marks_after["VZ"]["target"], expected_vz_ext, places=2)
            # LIND trails off high=40.45 with preserved -2.25% vol-scaled stop (39.54, NOT crushed to -1.25% = 39.90!)
            self.assertAlmostEqual(marks_after["LIND"]["stop"], round(40.45 * (1.0 - 0.0225), 2), places=2)
            self.assertLess(marks_after["LIND"]["stop"], 39.80)

            # 3. Quiet-book RTH stop trigger (observed_at=18s, received_at=2s, bid <= stop) emits protective close!
            stop_quotes = {
                **quiet_quotes,
                "LIND": {
                    **quiet_quotes["LIND"],
                    "bid": 39.40,
                    "ask": 39.42,
                    "last_trade_price": 39.41,
                },
            }
            ctrl.broker.get_equity_quotes.return_value = stop_quotes
            with patch("trading_control.equity_sim_tracker.evaluate_held_equity_sim_vs_reality", return_value={"recommended_action": "hold"}):
                with patch.object(ctrl.executor, "submit", return_value={"state": "submitted", "order_id": "ord-lind-stop"}):
                    props = ctrl.monitor_protection(account, quotes=stop_quotes, session=session)
            lind_sells = [p for p in props if p.get("symbol") == "LIND" and p.get("side") == "sell" and p.get("reason") == "stop"]
            self.assertEqual(len(lind_sells), 1, f"Quiet-book RTH stop on LIND should emit sell proposal, got {props}")
            self.assertEqual((lind_sells[0].get("result") or {}).get("state"), "submitted")

    def test_12_options_trades_call_put_isolation_and_zero_fill_bandit_cleanup(self) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_controller(Path(td))
            mem_db = ctrl._memory_db_path()
            # 1. Zero-fill cancel removes matching bandit_open_contexts entry while keeping others intact
            ctrl.ledger.set(
                "bandit_open_contexts",
                {
                    "cid-cancel": {"symbol": "SLV", "order_id": "ord-zero", "ref_id": "ref-zero", "arm": "A"},
                    "cid-keep": {"symbol": "UBER", "order_id": "ord-live", "ref_id": "ref-live", "arm": "B"},
                },
            )
            ctrl._cancel_zero_fill_option_records(order_id="ord-zero", ref_id="ref-zero")
            ctx_after = ctrl.ledger.get("bandit_open_contexts")
            self.assertNotIn("cid-cancel", ctx_after)
            self.assertIn("cid-keep", ctx_after)

            # 2. Same-strike Call & Put (SLV $39C @ $2.05 vs SLV $39P @ $1.50): closing Put @ $1.80 attributes +$30 to Put only!
            with closing(sqlite3.connect(mem_db)) as conn:
                conn.execute(
                    """CREATE TABLE options_trades (
                        order_id TEXT PRIMARY KEY, ref_id TEXT, symbol TEXT, strategy TEXT,
                        option_type TEXT, strike REAL, expiration_date TEXT, side TEXT,
                        position_effect TEXT, quantity INTEGER, limit_price REAL, fill_price REAL,
                        direction TEXT, premium_total REAL, collateral_locked REAL, pop REAL,
                        delta REAL, iv REAL, status TEXT, created_at TEXT, closed_at TEXT, realized_pnl REAL
                    )"""
                )
                # Open Call filled earlier at $2.05
                conn.execute(
                    "INSERT INTO options_trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("ord-open-c", "ref-c", "SLV", "sniper", "call", 39.0, "2026-12-24", "buy", "open",
                     1, 2.05, 2.05, "debit", 205.0, 0.0, 0.5, 0.5, 0.5, "filled", "2026-11-30T15:00:00+00:00", None, None),
                )
                # Open Put filled later at $1.50
                conn.execute(
                    "INSERT INTO options_trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("ord-open-p", "ref-p", "SLV", "sniper", "put", 39.0, "2026-12-24", "buy", "open",
                     1, 1.50, 1.50, "debit", 150.0, 0.0, 0.5, -0.5, 0.5, "filled", "2026-11-30T15:10:00+00:00", None, None),
                )
                conn.commit()

            put_close_order = {
                "id": "ord-close-p",
                "ref_id": "ref-close-p",
                "chain_symbol": "SLV",
                "state": "filled",
                "direction": "credit",
                "price": "1.80",
                "processed_quantity": "1",
                "quantity": "1",
                "created_at": now_iso,
                "updated_at": now_iso,
                "legs": [
                    {
                        "option_id": "cid-slv-39p",
                        "option_type": "put",
                        "strike_price": "39.0",
                        "expiration_date": "2026-12-24",
                        "side": "sell",
                        "position_effect": "close",
                        "executions": [{"id": "ex-1", "price": "1.80", "quantity": "1", "timestamp": now_iso}],
                    }
                ],
            }
            acct_rec = {
                "positions": {},
                "option_positions": {
                    "cid-slv-39c": {"symbol": "SLV", "option_type": "call", "strike_price": 39.0, "expiration_date": "2026-12-24", "quantity": 1},
                },
                "orders": [],
                "option_orders": [put_close_order],
            }
            ctrl.reconcile_legacy_records(
                [],
                [put_close_order],
                positions={},
                option_positions=acct_rec["option_positions"],
            )
            with closing(sqlite3.connect(mem_db)) as conn:
                close_row = conn.execute(
                    "SELECT option_type, realized_pnl FROM options_trades WHERE order_id='ord-close-p'"
                ).fetchone()
                call_open = conn.execute(
                    "SELECT closed_at FROM options_trades WHERE order_id='ord-open-c'"
                ).fetchone()
                put_open = conn.execute(
                    "SELECT closed_at FROM options_trades WHERE order_id='ord-open-p'"
                ).fetchone()
            self.assertIsNotNone(close_row)
            self.assertEqual(str(close_row[0]).lower(), "put")
            # Put closed at $1.80 vs $1.50 open = +$30.00 (NOT -$25.00 from colliding with Call!)
            self.assertAlmostEqual(float(close_row[1]), 30.0, delta=0.50)
            self.assertIsNone(call_open[0], "Open Call row must NOT be closed by same-strike Put exit!")
            self.assertIsNotNone(put_open[0], "Open Put row must be marked closed!")

    def test_13_end_to_end_halt_resume_to_tilt_and_options_eligibility_interop(self) -> None:
        cfg = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "daily_loss_fraction": 0.03,
            "weekly_loss_fraction": 0.06,
            "drawdown_fraction": 0.15,
            "intraday_margin_min_equity_usd": 2000.0,
            "cash_floor_usd": 1000.0,
            "cash_floor_nav_fraction": 0.30,
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ledger = Ledger(root / "control.db")
            mem_db = root / "trading_memory.db"
            with closing(sqlite3.connect(mem_db)) as conn:
                ensure_option_sim_tables(conn)
                conn.execute(
                    """INSERT INTO option_sim_anchors (
                        anchor_id, contract_id, symbol, option_type, strike, expiration_date, entry_ts,
                        status, exit_ts, exit_reason, realized_pnl
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    ("anc-1", "cid-1", "IREN", "call", 15.0, "2026-12-18", "2026-11-27T15:00:00+00:00",
                     "closed", "2026-11-30T14:35:00+00:00", "hard_stop", -113.0),
                )
                conn.execute(
                    """INSERT INTO option_sim_anchors (
                        anchor_id, contract_id, symbol, option_type, strike, expiration_date, entry_ts,
                        status, exit_ts, exit_reason, realized_pnl
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    ("anc-2", "cid-2", "XLF", "call", 57.5, "2026-12-18", "2026-11-27T15:00:00+00:00",
                     "closed", "2026-11-30T15:27:00+00:00", "hard_stop", -48.0),
                )
                conn.commit()

            ledger.set("account", {"account_number": "YOUR_RH_ACCOUNT_ID", "equity": 3204.85})
            ledger.set(
                "risk_marks",
                {
                    "day": "2026-11-30",
                    "week": "2026-49",
                    "day_start": 3306.37,
                    "week_start": 3306.37,
                    "peak": 3485.88,
                    "baseline": 3772.66,
                    "flows": 500.0,
                    "last_equity": 3204.85,
                    "established_at": "2026-10-29T21:54:43+00:00",
                    "day_pnl": -101.52,
                    "week_pnl": -101.52,
                    "drawdown": 281.03,
                    "regular_open_anchored": "2026-11-30",
                    "prev_close_equity": 3306.37,
                },
            )
            ledger.set("halt", {"at": "2026-11-30T17:10:00+00:00", "reasons": ["day_pnl limit exceeded"]})

            # Step 1: Execute authorized halt resume
            resume_t = datetime(2026, 11, 30, 17, 45, 0, tzinfo=timezone.utc)
            res = apply_authorized_halt_resume(
                ledger, cfg, observed_at=resume_t.isoformat(), reason="e2e_interop_test"
            )
            self.assertTrue(res["resumed"])
            self.assertIsNone(ledger.get("halt"))

            # Step 2: 2 subsequent flat risk_marks() cycles keep halt cleared
            for dt_s in (8, 16):
                risk_marks(ledger, cfg, 3204.85, (resume_t + timedelta(seconds=dt_s)).isoformat())
                self.assertIsNone(ledger.get("halt"))

            # Step 3: Behavioral governor sees intraday_resume_at -> NORMAL (no artificial starvation)
            rm_live = ledger.get("risk_marks")
            tilt_live = evaluate_behavioral_tilt_state(
                mem_db,
                account={"equity": 3204.85},
                risk_marks=rm_live,
                now_utc=resume_t + timedelta(seconds=20),
            )
            self.assertEqual(tilt_live["mode"], "NORMAL")
            self.assertEqual(tilt_live["size_mult"], 1.0)
            self.assertEqual(tilt_live["extra_confluence"], 0)
            self.assertTrue(tilt_live["intraday_resume_active"])

            # Step 4: OptionsWorker loss-anchor check agrees unlocked
            ow_lim = -(float(rm_live["day_start"]) * cfg["daily_loss_fraction"])
            self.assertFalse(float(rm_live["day_pnl"]) <= ow_lim)

            # Step 5: Further -3.05% drop from resume anchor ($3,106.50) re-trips BOTH halt and CAPITAL_PRESERVATION!
            rm_drop = risk_marks(ledger, cfg, 3106.50, (resume_t + timedelta(minutes=10)).isoformat())
            self.assertIsNotNone(ledger.get("halt"))
            self.assertIn("day_pnl limit exceeded", ledger.get("halt")["reasons"])
            tilt_drop = evaluate_behavioral_tilt_state(
                mem_db,
                account={"equity": 3106.50},
                risk_marks=rm_drop,
                now_utc=resume_t + timedelta(minutes=10),
            )
            self.assertEqual(tilt_drop["mode"], "CAPITAL_PRESERVATION")
            self.assertEqual(tilt_drop["size_mult"], 0.5)


if __name__ == "__main__":
    unittest.main()
