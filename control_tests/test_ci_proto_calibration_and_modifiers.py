"""Comprehensive Dual-Environment Test Suite for Mamba-3 (`ci-proto`) Calibration, CMAR Analogs, and Production Modifiers.

Passes cleanly under BOTH:
- `.venv-control` (Python 3.10, CPU-only, no `torch` / `continuousintelligence` installed; GPU tests skipped cleanly via `@unittest.skipUnless`)
- `.venv-ci` (Python 3.12 + CUDA `torch>=2.7` + `continuousintelligence==0.1.1`, executing all GPU & CPU tests on RTX 4080)
"""
from __future__ import annotations

import json
import math
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from trading_control.ci_foundation_engine import (
    AdaptiveConformalCalibrator,
    CIFoundationEngine,
    CrossTickerAnalogIndex,
    compute_effective_weight,
    ensure_ci_tables,
    grade_matured_forecasts,
    load_ci_calibration_state,
    load_ci_signals_map,
    mamba3_parallel_chunk_scan,
    prices_to_shifted_log_manifold,
    shifted_log_manifold_to_prices,
    upsert_ci_calibration_state,
)
from trading_control.equity_sim_tracker import evaluate_held_equity_sim_vs_reality
from trading_control.ledger import Ledger
from trading_control.option_sim_tracker import (
    evaluate_held_option_sim_vs_reality,
    reprice_option_ci_quantiles,
)
from trading_control.service import Controller

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "models" / "ci-proto"

_HAS_CI_GPU = False
try:
    import torch as _torch_probe
    import continuousintelligence as _ci_probe  # noqa: F401

    _HAS_CI_GPU = bool(
        isinstance(getattr(_torch_probe, "__version__", None), str)
        and _torch_probe.cuda.is_available()
        and (MODEL_DIR / "model.ckpt").is_file()
    )
except Exception:
    _HAS_CI_GPU = False


def _make_isolated_controller(tmp_root: Path, extra_config: dict | None = None) -> Controller:
    (tmp_root / "database").mkdir(parents=True, exist_ok=True)
    (tmp_root / "logs").mkdir(parents=True, exist_ok=True)
    (tmp_root / "models").mkdir(parents=True, exist_ok=True)
    (tmp_root / "trading_control").mkdir(parents=True, exist_ok=True)

    model_payload = {
        "version": "mom_v1",
        "intercept": 0.68,
        "weights": [2.0, 1.5, -1.0],
        "mean": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
    }
    (tmp_root / "models" / "mom_v1.json").write_text(json.dumps(model_payload), encoding="utf-8")

    cfg = {
        "mode": "live",
        "concentrated_live_mode": True,
        "account_number": "YOUR_RH_ACCOUNT_ID",
        "requests_per_second": 4.0,
        "poll_seconds": 15,
        "quote_max_age_seconds": 60,
        "option_quote_max_age_seconds": 300,
        "account_max_age_seconds": 60,
        "cash_reserve_fraction": 0.05,
        "dry_powder_reserve_fraction": 0.14,
        "limited_margin_unsettled_enabled": True,
        "limited_margin_high_confidence_posterior": 0.72,
        "options_trading_enabled": True,
        "options_continuation_padding_usd": 1000.0,
        "options_continuation_padding_fraction": 0.3333,
        "options_loss_fraction": 0.15,
        "option_risk_fraction": 0.075,
        "max_positions": 25,
        "target_core_positions": 10,
        "pilot_risk_fraction": 0.02,
        "production_risk_fraction": 0.03,
        "absolute_risk_fraction": 0.04,
        "aggregate_risk_fraction": 0.25,
        "issuer_fraction": 0.20,
        "theme_fraction": 0.35,
        "concentrated_stop_fraction": 0.022,
        "adaptive_limit_pricing_enabled": True,
        "min_equity_entry_notional_usd": 140.0,
        "daily_loss_fraction": 0.04,
        "weekly_loss_fraction": 0.08,
        "max_drawdown_fraction": 0.15,
        "max_spread_pct": 0.05,
        "option_max_spread_pct": 0.08,
        "extended_hours_enabled": True,
        "symbols": ["DIS", "VZ", "BRZE", "O", "AAPL"],
        "themes": {"DIS": "media", "VZ": "telecom", "BRZE": "saas", "O": "reit", "AAPL": "tech"},
        "models": {
            "momentum_v1": {
                "model_path": "models/mom_v1.json",
                "stop_fraction": 0.05,
            }
        },
    }
    if extra_config:
        cfg.update(extra_config)
    (tmp_root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    Ledger(tmp_root / "database" / "control.db")
    broker = MagicMock()
    broker.schemas = {
        "get_accounts": {},
        "get_portfolio": {},
        "get_equity_positions": {},
        "get_option_positions": {},
        "get_equity_orders": {},
        "get_option_orders": {},
        "get_equity_quotes": {},
        "get_option_quotes": {},
        "review_equity_order": {},
        "place_equity_order": {},
        "review_option_order": {},
        "place_option_order": {},
        "cancel_equity_order": {},
        "cancel_option_order": {},
    }
    ctrl = Controller(tmp_root, broker=broker)
    ctrl.metadata = {"type": "limited_margin", "option_level": "option_level_2"}
    ctrl.ledger.register_model(
        "mom_v1",
        "production",
        {"walk_forward_mean": 0.035, "conditional_net_return_by_symbol": {"DIS": 0.04, "BRZE": 0.04}},
    )
    return ctrl


class TestCIProtoCalibrationAndModifiers(unittest.TestCase):
    def test_01_import_safety_without_torch(self) -> None:
        """Verify `ci_foundation_engine` and `ci_foundation_worker` import cleanly when `torch` is blocked."""
        code = (
            "import sys; "
            "sys.modules['torch'] = None; "
            "sys.modules['continuousintelligence'] = None; "
            "import trading_control.ci_foundation_engine as eng; "
            "import trading_control.ci_foundation_worker as wrk; "
            "assert callable(eng.load_ci_signals_map); "
            "assert hasattr(wrk, 'CIFoundationWorker'); "
            "print('NO_TORCH_IMPORT_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Import failed without torch:\n{proc.stderr}")
        self.assertIn("NO_TORCH_IMPORT_OK", proc.stdout)

    @unittest.skipUnless(_HAS_CI_GPU, "Requires .venv-ci with CUDA torch + continuousintelligence + local models/ci-proto")
    def test_02_gpu_mamba3_parallel_scan_long_dispatch_hook_and_polarity(self) -> None:
        """Verify Mamba-3 SSD chunk scan exactness (<1e-4), L>=16500 model-long dispatch, 640-D hook, and polarity symmetry."""
        import torch
        from continuousintelligence.ci_proto._mamba import Mamba3

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_root = Path(tmp)
            eng = CIFoundationEngine(
                root=tmp_root,
                model_dir=MODEL_DIR,
                mem_db_path=tmp_root / "trading_memory.db",
                disc_db_path=tmp_root / "discovery.db",
                analog_bank_path=tmp_root / "ci_analog_bank.npz",
                device="cuda",
                gpu_memory_fraction=0.35,
                enable_parallel_scan=True,
            )
            self.assertTrue(eng.ensure_loaded())
            self.assertTrue(str(eng.device).startswith("cuda"))

            # 1. Parallel chunk scan vs FP32 Mamba3Reference (< 1e-4 max_abs_err across non-multiple & multiple lengths)
            mamba_cells = [m for m in eng.forecaster._model.modules() if isinstance(m, Mamba3)]
            self.assertGreater(len(mamba_cells), 0)
            cell = mamba_cells[0]
            d_model = int(eng.forecaster._model.config.embedding_dim)
            self.assertEqual(d_model, 640)

            torch.manual_seed(42)
            prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
            prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
            prev_prec = torch.get_float32_matmul_precision()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            try:
                for seq_len in (137, 256):
                    u = torch.randn((2, seq_len, d_model), device="cuda", dtype=cell.in_proj.weight.dtype) * 0.25
                    with torch.no_grad():
                        y_fast = mamba3_parallel_chunk_scan(cell, u, chunk_size=64).float()
                        y_ref = Mamba3.forward(cell, u).float()
                    max_err = float((y_fast - y_ref).abs().max().item())
                    self.assertLess(max_err, 1e-4, f"Parallel scan error {max_err:.2e} >= 1e-4 at L={seq_len}")
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
                torch.set_float32_matmul_precision(prev_prec)

            # 2. 640-D latent hook + polarity symmetry on shifted_log_manifold (zero integer rounding or >=0 clip distortion)
            rng = np.random.default_rng(7)
            steps_r = rng.normal(0.0, 0.004, size=128)
            cum_r = np.cumsum(steps_r) - steps_r[-1]  # anchored at 0 at origin
            anchor_low_px = 5.50  # low share price where raw integer_round would severely distort returns
            s_bull = anchor_low_px * np.exp(cum_r + np.linspace(-0.04, 0.0, 128))
            s_bear = anchor_low_px * np.exp(-cum_r - np.linspace(-0.04, 0.0, 128))
            y_bull, a_b = prices_to_shifted_log_manifold(s_bull, anchor_spot=anchor_low_px)
            y_bear, a_dn = prices_to_shifted_log_manifold(s_bear, anchor_spot=anchor_low_px)
            # Exact mirror around 100.0 on the shifted log-manifold
            np.testing.assert_allclose(y_bull + y_bear, 200.0, atol=1e-4)

            ctx_pair = np.stack([y_bull[None, :], y_bear[None, :]], axis=0)  # [2, 1, 128]
            preds_man, lats = eng.run_batched_manifold_predict(
                contexts=ctx_pair, futures=None, n_targets=1, horizon=6
            )
            self.assertEqual(lats.shape, (2, 640))
            np.testing.assert_allclose(np.linalg.norm(lats, axis=1), np.ones(2), atol=1e-4)

            p_bull = shifted_log_manifold_to_prices(preds_man[0, 0, :, -1], anchor_spot=a_b)
            p_bear = shifted_log_manifold_to_prices(preds_man[1, 0, :, -1], anchor_spot=a_dn)
            log_ret_bull_med = math.log(float(p_bull[4]) / anchor_low_px)
            log_ret_bear_med = math.log(float(p_bear[4]) / anchor_low_px)
            # With sign-flip TTA enabled and clip_nonnegative/integer_round disabled, mirror inputs produce exact mirror quantiles!
            self.assertAlmostEqual(log_ret_bull_med + log_ret_bear_med, 0.0, places=3)
            log_up_90 = math.log(float(p_bull[8]) / anchor_low_px)
            log_dn_10 = math.log(float(p_bear[0]) / anchor_low_px)
            self.assertAlmostEqual(log_up_90 + log_dn_10, 0.0, places=3)

            # 3. Long-context checkpoint dispatch (`L = 16640 > 16384` -> `model-long.ckpt`)
            long_len = 16640
            long_model, _ = eng._get_model_for_length(long_len)
            self.assertIsNotNone(eng._long_forecaster)
            self.assertIs(long_model, eng._long_forecaster._model)
            ctx_long = np.full((1, 1, long_len), 100.0, dtype=np.float32)
            ctx_long[0, 0, :] += np.sin(np.linspace(0.0, 20.0, long_len, dtype=np.float32)) * 0.5
            pred_long, lat_long = eng.run_batched_manifold_predict(
                contexts=ctx_long, futures=None, n_targets=1, horizon=4, single_pass_tta=True
            )
            self.assertEqual(pred_long.shape, (1, 1, 9, 4))
            self.assertEqual(lat_long.shape, (1, 640))
            self.assertTrue(np.all(np.isfinite(pred_long)))

            # Verify base model re-mounts cleanly when switching back to short context
            short_model, _ = eng._get_model_for_length(256)
            self.assertIs(short_model, eng.forecaster._model)

    def test_03_cmar_causal_zero_lookahead_weibull_and_vol_ratio(self) -> None:
        """Verify CrossTickerAnalogIndex blocks future & unmatured windows, excludes self-overlap, and scales by vol ratio."""
        rng = np.random.default_rng(123)
        n_causal = 30
        d_lat = 640
        q_lat = np.zeros(d_lat, dtype=np.float32)
        q_lat[0] = 1.0
        q_zp = np.zeros(16, dtype=np.float32)
        q_zp[0] = 1.0

        origin_ep = 1_760_000_000.0
        bar_sec = 300

        # 30 valid causal twins across other tickers (and 1 self-overlap + 2 lookahead traps)
        syms = [f"TWIN{i:02d}" for i in range(n_causal)] + ["DIS", "FUTURE_END", "UNMATURED_DUE"]
        hzs = ["intraday_1h"] * len(syms)
        end_eps = (
            [origin_ep - 7200.0 - i * 300.0 for i in range(n_causal)]
            + [origin_ep - 5 * bar_sec]  # same symbol within 20 bars -> must exclude!
            + [origin_ep + 600.0]  # future window end -> must exclude!
            + [origin_ep - 600.0]  # window ended before origin, BUT forward outcome matures in future -> must exclude!
        )
        due_eps = (
            [ep + 3600.0 for ep in end_eps[:n_causal]]
            + [origin_ep - 300.0]
            + [origin_ep + 4200.0]
            + [origin_ep + 3000.0]  # realized_due_epoch > query_origin_epoch!
        )
        end_isos = [datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") for ep in end_eps]

        lats = np.tile(q_lat, (len(syms), 1)) + rng.normal(0.0, 0.02, size=(len(syms), d_lat)).astype(np.float32)
        lats /= np.linalg.norm(lats, axis=1, keepdims=True)
        zps = np.tile(q_zp, (len(syms), 1))
        log_vols = np.full(len(syms), math.log(0.01), dtype=np.float32)

        fwd = np.zeros((len(syms), 12), dtype=np.float32)
        for i in range(n_causal):
            fwd[i, :] = np.linspace(0.002, 0.010 + 0.001 * (i % 7), 12, dtype=np.float32)
        # Poison non-causal / self-overlap rows with catastrophic -80% crash so any leak is unmistakable
        fwd[n_causal:, :] = -0.80

        idx = CrossTickerAnalogIndex(
            symbols=np.array(syms, dtype="<U16"),
            horizon_keys=np.array(hzs, dtype="<U16"),
            end_ts_epochs=np.array(end_eps, dtype=np.float64),
            realized_due_epochs=np.array(due_eps, dtype=np.float64),
            end_ts_isos=np.array(end_isos, dtype="<U32"),
            latents=lats,
            zpaths=zps,
            log_vols=log_vols,
            forward_paths=fwd,
            mfe_rets=np.max(fwd, axis=1),
            mae_rets=np.min(fwd, axis=1),
            device="cpu",
        )

        res_1x = idx.query(
            symbol="DIS",
            horizon_key="intraday_1h",
            query_origin_epoch=origin_ep,
            query_latent=q_lat,
            query_zpath=q_zp,
            query_vol=0.01,
            horizon_steps=12,
            bar_seconds=bar_sec,
        )
        self.assertEqual(res_1x["analog_n"], 25)
        self.assertAlmostEqual(res_1x["analog_win_rate"], 1.0, places=4)
        self.assertGreater(res_1x["analog_median_ret"], 0.009)
        matched_syms = {m["symbol"] for m in res_1x["analog_top_matches"]}
        self.assertTrue(matched_syms.isdisjoint({"DIS", "FUTURE_END", "UNMATURED_DUE"}))

        # Monotone Weibull quantiles across 0.1..0.9
        q9_1x = res_1x["q9_ret_path"][:, -1]
        self.assertTrue(np.all(np.diff(q9_1x) >= -1e-9))

        # Volatility-ratio normalization: doubling query_vol (0.02 vs bank 0.01) doubles normalized return quantiles
        res_2x = idx.query(
            symbol="DIS",
            horizon_key="intraday_1h",
            query_origin_epoch=origin_ep,
            query_latent=q_lat,
            query_zpath=q_zp,
            query_vol=0.02,
            horizon_steps=12,
            bar_seconds=bar_sec,
        )
        np.testing.assert_allclose(res_2x["q9_ret_path"][:, -1], q9_1x * 2.0, rtol=1e-4)

    def test_04_aci_conformal_convergence_promotion_gate_and_sqlite_roundtrip(self) -> None:
        """Verify ACI converges miscalibrated intervals toward 80%, promotion gate enforces SHADOW vs LIVE, and SQLite round-trips."""
        # 1. ACI convergence on under-dispersed raw quantiles (nominal ~45% coverage -> adapts to ~80%)
        rng = np.random.default_rng(2026)
        aci = AdaptiveConformalCalibrator(target_coverage=0.80, gamma=0.04, conformal_offset_log=0.0)
        z_narrow = np.array([-0.60, -0.42, -0.28, -0.14, 0.0, 0.14, 0.28, 0.42, 0.60]) * 0.02
        covered_tail = []
        for step in range(400):
            s0 = 100.0
            raw_q = s0 * np.exp(z_narrow)
            cal_q = aci.apply(raw_q)
            realized = s0 * math.exp(float(rng.normal(0.0, 0.02)))
            cov, _ = aci.update(realized, cal_q)
            if step >= 150:
                covered_tail.append(1.0 if cov else 0.0)
        emp_cov = float(np.mean(covered_tail))
        self.assertGreater(aci.conformal_offset_log, 0.25)
        self.assertTrue(0.73 <= emp_cov <= 0.87, f"ACI empirical coverage {emp_cov:.3f} did not converge near 0.80")

        # 2. Strict SHADOW vs CALIBRATED_LIVE gating
        self.assertEqual(compute_effective_weight(0.00225, 0.01, 0.793, 64), 0.0)  # daily_5d CRPS <= 0.005 -> SHADOW
        self.assertEqual(compute_effective_weight(0.1834, 0.06, 0.80, 19), 0.0)    # n < 30 -> SHADOW
        self.assertEqual(compute_effective_weight(0.20, 0.02, 0.65, 80), 0.0)      # |cov - 0.80| > 0.10 -> SHADOW
        self.assertEqual(compute_effective_weight(0.2886, -0.044, 0.7835, 64), 1.0)  # intraday_1h -> CALIBRATED_LIVE

        # 3. SQLite round-trip: ci_forecasts -> grade_matured_forecasts -> ci_calibration_state & load_ci_signals_map
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mem_db = Path(tmp) / "trading_memory.db"
            ensure_ci_tables(mem_db)
            now_dt = datetime(2026, 11, 13, 15, 0, 0, tzinfo=timezone.utc)
            origin_iso = (now_dt - timedelta(hours=2)).isoformat()
            due_iso = (now_dt - timedelta(hours=1)).isoformat()

            # Insert 35 matured forecasts (28/35 = 80.0% exact empirical coverage, tight pinball loss vs raw cone)
            with sqlite3.connect(mem_db) as conn:
                for i in range(35):
                    s0 = 100.0
                    raw_q = [round(s0 * math.exp(z * 0.05), 4) for z in (-1.28, -0.84, -0.52, -0.25, 0.0, 0.25, 0.52, 0.84, 1.28)]
                    if i < 28:
                        cal_q = [round(s0 * (1.002 + z * 0.008), 4) for z in (-1.28, -0.84, -0.52, -0.25, 0.0, 0.25, 0.52, 0.84, 1.28)]
                    else:
                        cal_q = [round(s0 * (0.988 + z * 0.006), 4) for z in (-1.28, -0.84, -0.52, -0.25, 0.0, 0.25, 0.52, 0.84, 1.28)]
                    conn.execute(
                        """
                        INSERT INTO ci_forecasts (
                            forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                            origin_ts, target_due_ts, template_id, origin_spot, raw_quantiles_json, cal_quantiles_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"fc-{i}",
                            "DIS",
                            "intraday_1h",
                            12,
                            300,
                            origin_iso,
                            due_iso,
                            "T2",
                            s0,
                            json.dumps(raw_q),
                            json.dumps(cal_q),
                        ),
                    )
                # Insert intraday_1h + daily_5d tactical signals
                for hz_k, w_eff, promo in (("intraday_1h", 0.95, "CALIBRATED_LIVE"), ("daily_5d", 0.0, "SHADOW")):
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
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "DIS", hz_k, now_dt.isoformat(), "T2", 100.20,
                            99.5, 99.8, 100.0, 100.1, 100.3, 100.5, 100.7, 101.0, 101.4,
                            0.008, 0.006, 0.008, 0.011,
                            1.57, 0.64, 0.61, 99.95, 100.10,
                            25, 0.68, 0.004, 0.012, -0.005,
                            json.dumps([{"symbol": "VZ", "cosine": 0.97}]),
                            0.28, 0.04, 0.80, 64, w_eff, promo, 14.5,
                        ),
                    )
                conn.commit()

            upsert_ci_calibration_state(mem_db, {"scope_key": "T2", "horizon_key": "intraday_1h", "resolved_n": 0})
            grade_out = grade_matured_forecasts(
                mem_db_path=mem_db,
                intraday_bars={"DIS": [{"bar_end_ts": due_iso, "as_of": due_iso, "close": 100.22}]},
                spots={"DIS": 100.22},
                now_utc=now_dt,
            )
            self.assertEqual(grade_out["graded"], 35)
            cal_map = load_ci_calibration_state(mem_db)
            st = cal_map[("T2", "intraday_1h")]
            self.assertEqual(st["promotion_mode"], "CALIBRATED_LIVE")
            self.assertGreater(st["effective_weight"], 0.0)

            sig_map = load_ci_signals_map(mem_db, now_utc=now_dt + timedelta(seconds=60))
            self.assertIn("DIS", sig_map)
            self.assertEqual(sig_map["DIS"]["horizon_key"], "intraday_1h")
            self.assertEqual(sig_map["DIS"]["daily_5d"]["promotion_mode"], "SHADOW")
            self.assertEqual(sig_map["DIS"]["analog_top_matches"][0]["symbol"], "VZ")

    def test_05_equity_and_option_sim_tracker_modifiers_and_bsm_monotonicity(self) -> None:
        """Verify shadow bit-for-bit invariance, equity q80 harvest & runner confirm, and option BSM monotonicity."""
        base_eq_kwargs = dict(
            symbol="BRZE",
            entry_cost=100.0,
            quantity=5.0,
            bid=102.10,
            ask=102.16,
            stop_price=97.80,
            target_price=105.00,
            peak_price=102.20,
            vol20=0.02,
            live_nlp_score=0.10,
            fp_drift=0.01,
            macro_regime="NEUTRAL_ROTATION",
        )
        res_none = evaluate_held_equity_sim_vs_reality(**base_eq_kwargs, ci_signal=None)
        res_shadow = evaluate_held_equity_sim_vs_reality(
            **base_eq_kwargs,
            ci_signal={"effective_weight": 0.0, "q80": 101.0, "q50": 99.0, "analog_win_rate": 0.10},
        )
        self.assertEqual(res_shadow["ci_effective_weight"], 0.0)
        self.assertEqual(
            {k: v for k, v in res_none.items() if not k.startswith("ci_")},
            {k: v for k, v in res_shadow.items() if not k.startswith("ci_")},
        )

        # Active q80 exhaustion -> sim_peak_harvest
        res_harv = evaluate_held_equity_sim_vs_reality(
            **base_eq_kwargs,
            ci_signal={
                "effective_weight": 0.90,
                "q30": 100.80,
                "q50": 101.40,
                "q80": 102.05,
                "quantile_skew_ratio": 0.65,
                "analog_win_rate": 0.30,
                "continuation_prob": 0.25,
            },
        )
        self.assertEqual(res_harv["recommended_action"], "sim_peak_harvest")
        self.assertIn("ci_q80_exhaustion", res_harv["reason_detail"])

        # Active runner confirmation -> boosts runner_target_mult
        now_run = datetime(2026, 11, 13, 16, 0, 0, tzinfo=timezone.utc)
        runner_kwargs = dict(
            symbol="DIS",
            entry_cost=100.0,
            quantity=5.0,
            bid=101.50,
            ask=101.54,
            stop_price=98.00,
            target_price=104.50,
            peak_price=101.55,
            vol20=0.018,
            live_nlp_score=0.75,
            fp_drift=0.35,
            vwap_deviation=0.004,
            macro_regime="BULL_EXPANSION",
            anchor={
                "entry_spot": 100.0,
                "entry_ts": (now_run - timedelta(hours=1)).isoformat(),
                "entry_mu_eff": 0.12,
                "pre_tp_first_prob": 0.55,
            },
            now_dt=now_run,
        )
        run_base = evaluate_held_equity_sim_vs_reality(**runner_kwargs, ci_signal=None)
        self.assertEqual(run_base["recommended_action"], "sim_runner_extension")
        run_ci = evaluate_held_equity_sim_vs_reality(
            **runner_kwargs,
            ci_signal={
                "effective_weight": 1.0,
                "q30": 101.30,
                "q50": 102.20,
                "q80": 103.80,
                "quantile_skew_ratio": 1.65,
                "analog_win_rate": 0.72,
                "continuation_prob": 0.74,
            },
        )
        self.assertEqual(run_ci["recommended_action"], "sim_runner_extension")
        self.assertGreater(run_ci["runner_target_mult"], run_base["runner_target_mult"])

        # Option BSM quantile repricing monotonicity (Call increases with underlying fan; Put decreases)
        fan_lo = {f"q{k}": 98.0 + 0.4 * i for i, k in enumerate(range(10, 100, 10))}
        fan_hi = {f"q{k}": 101.0 + 0.4 * i for i, k in enumerate(range(10, 100, 10))}
        c_lo = reprice_option_ci_quantiles(fan_lo, spot=100.0, strike=100.0, dte_days=10.0, iv=0.30, option_type="call")
        c_hi = reprice_option_ci_quantiles(fan_hi, spot=100.0, strike=100.0, dte_days=10.0, iv=0.30, option_type="call")
        p_lo = reprice_option_ci_quantiles(fan_lo, spot=100.0, strike=100.0, dte_days=10.0, iv=0.30, option_type="put")
        p_hi = reprice_option_ci_quantiles(fan_hi, spot=100.0, strike=100.0, dte_days=10.0, iv=0.30, option_type="put")
        self.assertGreater(c_hi["opt_q50_60m"], c_lo["opt_q50_60m"])
        self.assertGreater(p_lo["opt_q50_60m"], p_hi["opt_q50_60m"])

        # Held option sim-vs-reality shadow invariance + peak harvest reinforcement
        opt_kwargs = dict(
            contract_id="cid-1",
            symbol="DIS",
            option_type="call",
            strike=100.0,
            dte_days=7.0,
            entry_premium=2.00,
            quantity=2,
            bid=2.36,
            ask=2.42,
            spot=100.80,
            iv=0.30,
            delta=0.55,
            peak_mark=2.38,
            target_pnl_frac=0.35,
            stop_loss_frac=0.28,
        )
        opt_none = evaluate_held_option_sim_vs_reality(**opt_kwargs, ci_signal=None)
        opt_shad = evaluate_held_option_sim_vs_reality(**opt_kwargs, ci_signal={**fan_lo, "effective_weight": 0.0, "analog_win_rate": 0.20})
        self.assertEqual(
            {k: v for k, v in opt_none.items() if not k.startswith("ci_")},
            {k: v for k, v in opt_shad.items() if not k.startswith("ci_")},
        )

        opt_harv = evaluate_held_option_sim_vs_reality(
            **opt_kwargs,
            ci_signal={**fan_lo, "effective_weight": 0.90, "analog_win_rate": 0.25},
        )
        self.assertEqual(opt_harv["recommended_action"], "sim_peak_harvest")

    def test_06_service_load_physics_and_kelly_posterior_modifiers(self) -> None:
        """Verify Controller._load_physics_and_surrogates and compute_bayesian_kelly_posterior respect SHADOW vs LIVE bounds."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_root = Path(tmp)
            ctrl = _make_isolated_controller(tmp_root)

            # Empty / missing DB -> clean {} without ci_proto error
            phys_empty = ctrl._load_physics_and_surrogates()
            self.assertEqual(phys_empty, {})

            mem_db = tmp_root / "database" / "trading_memory.db"
            ensure_ci_tables(mem_db)
            now_iso = datetime.now(timezone.utc).isoformat()
            with sqlite3.connect(mem_db) as conn:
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
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "DIS", "intraday_1h", now_iso, "T2", 118.45,
                        118.1, 118.2, 118.3, 118.4, 118.6, 118.8, 119.0, 119.2, 119.5,
                        0.005, 0.004, 0.005, 0.007,
                        1.85, 0.72, 0.62, 118.25, 118.45,
                        25, 0.76, 0.005, 0.012, -0.004,
                        "[]", 0.2886, 0.04, 0.7835, 64, 1.0, "CALIBRATED_LIVE", 18.0,
                    ),
                )
                conn.commit()

            ctrl._physics_cache_sig = None
            phys_loaded = ctrl._load_physics_and_surrogates()
            self.assertIn("DIS", phys_loaded)
            self.assertIn("ci_proto", phys_loaded["DIS"])
            self.assertEqual(phys_loaded["DIS"]["ci_proto"]["effective_weight"], 1.0)

            feat = [0.015, 0.04, 0.02]
            p_base = ctrl.compute_bayesian_kelly_posterior("DIS", 0.62, feat, physics_map={})
            p_shadow = ctrl.compute_bayesian_kelly_posterior(
                "DIS", 0.62, feat,
                physics_map={"DIS": {"ci_proto": {"effective_weight": 0.0, "continuation_prob": 0.99, "analog_win_rate": 0.99, "quantile_skew_ratio": 5.0}}},
            )
            self.assertEqual(p_base, p_shadow)
            p_neg_brier = ctrl.compute_bayesian_kelly_posterior(
                "DIS", 0.62, feat,
                physics_map={"DIS": {"ci_proto": {**phys_loaded["DIS"]["ci_proto"], "brier_skill": -0.04}}},
            )
            self.assertEqual(p_base, p_neg_brier)

            p_bull = ctrl.compute_bayesian_kelly_posterior("DIS", 0.62, feat, physics_map=phys_loaded)
            self.assertGreater(p_bull, p_base)
            self.assertLessEqual(p_bull - p_base, 0.040 + 1e-9)

            p_bear = ctrl.compute_bayesian_kelly_posterior(
                "DIS", 0.62, feat,
                physics_map={"DIS": {"ci_proto": {"effective_weight": 0.80, "continuation_prob": 0.12, "analog_win_rate": 0.15, "quantile_skew_ratio": 0.35}}},
            )
            self.assertLess(p_bear, p_base)
            self.assertGreaterEqual(p_bear - p_base, -0.040 * 0.80 - 1e-9)

            # NaN/Inf resilience
            p_nan = ctrl.compute_bayesian_kelly_posterior(
                "DIS", 0.62, feat,
                physics_map={"DIS": {"ci_proto": {"effective_weight": float("nan"), "continuation_prob": float("inf")}}},
            )
            self.assertEqual(p_nan, p_base)

    def test_07_options_perfect_storm_veto_and_boost_call_and_put(self) -> None:
        """Verify False-Storm Trap Veto and Confirmed Storm Boost for both Call and Put directional orientations."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ctrl = _make_isolated_controller(Path(tmp))
            acct = {
                "equity": 3500.0,
                "cash": 1800.0,
                "buying_power": 1800.0,
                "positions": {},
                "option_positions": {},
                "orders": [],
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
            }

            # 1. CALL orientation
            ctrl.catalyst_score = lambda _s: (0.90, "earnings_beat")
            call_cand = {
                "symbol": "DIS",
                "type": "call",
                "gpu_mc_pop": 0.74,
                "gpu_pathwise_ev": 22.0,
                "historical_replay_profit_fraction": 0.62,
                "historical_replay_mean_pnl": 35.0,
                "iv_surface_residual": 0.005,
                "underlying_obi5": 0.20,
                "earnings_iv_crush_veto": False,
            }
            base_phys_call = {"rbergomi_vol_burst_prob": 0.24, "quantum_tunnel_prob": 0.18, "fokker_planck_pinn_drift": 0.025}

            prof_call_base = ctrl.compute_dynamic_options_risk_profile(acct, candidate=call_cand, physics_map={"DIS": dict(base_phys_call)})
            prof_call_shad = ctrl.compute_dynamic_options_risk_profile(
                acct, candidate=call_cand,
                physics_map={"DIS": {**base_phys_call, "ci_proto": {"effective_weight": 0.0, "continuation_prob": 0.10, "analog_win_rate": 0.10}}},
            )
            self.assertTrue(prof_call_base["is_perfect_storm"])
            self.assertEqual(prof_call_base, prof_call_shad)

            prof_call_veto = ctrl.compute_dynamic_options_risk_profile(
                acct, candidate=call_cand,
                physics_map={"DIS": {**base_phys_call, "ci_proto": {"effective_weight": 0.90, "continuation_prob": 0.25, "analog_win_rate": 0.30, "quantile_skew_ratio": 0.60}}},
            )
            self.assertFalse(prof_call_veto["is_perfect_storm"])
            self.assertLess(prof_call_veto["knowledge_mult"], prof_call_base["knowledge_mult"])
            self.assertLess(prof_call_veto["conviction_mult"], prof_call_base["conviction_mult"])

            prof_call_boost = ctrl.compute_dynamic_options_risk_profile(
                acct, candidate=call_cand,
                physics_map={"DIS": {**base_phys_call, "ci_proto": {"effective_weight": 1.0, "continuation_prob": 0.70, "analog_win_rate": 0.68, "quantile_skew_ratio": 1.55}}},
            )
            self.assertTrue(prof_call_boost["is_perfect_storm"])
            self.assertGreater(prof_call_boost["knowledge_mult"], prof_call_base["knowledge_mult"])
            self.assertGreater(prof_call_boost["conviction_mult"], prof_call_base["conviction_mult"])

            # 2. PUT orientation (inverted continuation_prob, analog_win_rate, and skew!)
            ctrl.catalyst_score = lambda _s: (-0.90, "guidance_cut")
            put_cand = {**call_cand, "symbol": "BRZE", "type": "put", "underlying_obi5": -0.20}
            base_phys_put = {"rbergomi_vol_burst_prob": 0.24, "quantum_tunnel_prob": 0.18, "fokker_planck_pinn_drift": -0.025}
            prof_put_base = ctrl.compute_dynamic_options_risk_profile(acct, candidate=put_cand, physics_map={"BRZE": dict(base_phys_put)})
            self.assertTrue(prof_put_base["is_perfect_storm"])

            # Bullish underlying ci_proto (raw cont_prob=0.75 -> dir_cont_prob=0.25 <= 0.35; raw awr=0.70 -> dir_awr=0.30 <= 0.40) VETOES a Put storm!
            prof_put_veto = ctrl.compute_dynamic_options_risk_profile(
                acct, candidate=put_cand,
                physics_map={"BRZE": {**base_phys_put, "ci_proto": {"effective_weight": 0.90, "continuation_prob": 0.75, "analog_win_rate": 0.70, "quantile_skew_ratio": 1.60}}},
            )
            self.assertFalse(prof_put_veto["is_perfect_storm"])
            self.assertLess(prof_put_veto["conviction_mult"], prof_put_base["conviction_mult"])

            # Bearish underlying ci_proto (raw cont_prob=0.28 -> dir_cont_prob=0.72 >= 0.62; raw awr=0.32 -> dir_awr=0.68 >= 0.56; raw skew=0.65 -> dir_skew=1.54 >= 1.25) BOOSTS a Put storm!
            prof_put_boost = ctrl.compute_dynamic_options_risk_profile(
                acct, candidate=put_cand,
                physics_map={"BRZE": {**base_phys_put, "ci_proto": {"effective_weight": 1.0, "continuation_prob": 0.28, "analog_win_rate": 0.32, "quantile_skew_ratio": 0.65}}},
            )
            self.assertTrue(prof_put_boost["is_perfect_storm"])
            self.assertGreater(prof_put_boost["knowledge_mult"], prof_put_base["knowledge_mult"])
            self.assertGreater(prof_put_boost["conviction_mult"], prof_put_base["conviction_mult"])

    def test_08_screen_entries_pegging_monitor_protection_and_monitor_options_e2e(self) -> None:
        """Verify end-to-end screen_entries pullback pegging, monitor_protection dip tightening, and monitor_options ci_signal."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_root = Path(tmp)
            ctrl = _make_isolated_controller(tmp_root)
            ctrl.executor.submit = MagicMock(
                side_effect=lambda intent, *a, **kw: {"state": "submitted", "order_id": "ord-sim-1", "intent": intent}
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            session = {
                "open": True,
                "session": "2026-11-13",
                "market_hours": "regular_hours",
                "is_extended": False,
                "open_time": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
                "close": (datetime.now(timezone.utc) + timedelta(hours=4)).isoformat(),
            }
            quote_dis = {
                "symbol": "DIS",
                "bid": 100.00,
                "ask": 100.20,
                "last": 100.10,
                "last_trade_price": 100.10,
                "observed_at": now_iso,
                "received_at": now_iso,
                "source": "robinhood",
                "synthetic": False,
            }
            acct_entry = {
                "equity": 3500.0,
                "cash": 2500.0,
                "buying_power": 2500.0,
                "positions": {},
                "option_positions": {},
                "orders": [],
                "quotes": {"DIS": quote_dis},
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "theme_exposure": {},
                "option_exposure": {},
            }
            features = {"DIS": {"features": [0.03, 0.06, 0.018], "price": 100.10, "observed_at": now_iso}}
            ctrl.ledger.set("momentum_features", features)
            ctrl.catalyst_score = lambda _s: (0.75, "catalyst")

            # 1. screen_entries: SHADOW vs CALIBRATED_LIVE pullback limit pegging
            with patch("trading_control.service.market_session", return_value=session):
                ctrl._load_physics_and_surrogates = lambda: {
                    "DIS": {"ci_proto": {"effective_weight": 0.0, "short_dip_prob": 0.75, "continuation_prob": 0.70, "analog_win_rate": 0.70, "q30_short": 100.03}}
                }
                props_shad = ctrl.screen_entries(acct_entry)
                self.assertEqual(len(props_shad), 1)
                px_shad = float(props_shad[0]["result"]["intent"].limit_price)
                self.assertAlmostEqual(px_shad, 100.15, places=2)  # mid 100.10 + 0.25 * 0.20 spread

                ctrl._load_physics_and_surrogates = lambda: {
                    "DIS": {"ci_proto": {"effective_weight": 0.90, "short_dip_prob": 0.68, "continuation_prob": 0.62, "analog_win_rate": 0.64, "q30_short": 100.04}}
                }
                props_live = ctrl.screen_entries(acct_entry)
                self.assertEqual(len(props_live), 1)
                px_live = float(props_live[0]["result"]["intent"].limit_price)
                self.assertAlmostEqual(px_live, 100.04, places=2)
                self.assertLess(px_live, px_shad)
                self.assertTrue(100.01 <= px_live <= 100.19)

                # Extreme deep q30_short clamps strictly to min_peg_ci = bid + 0.01 = 100.01
                ctrl._load_physics_and_surrogates = lambda: {
                    "DIS": {"ci_proto": {"effective_weight": 0.90, "short_dip_prob": 0.68, "continuation_prob": 0.62, "analog_win_rate": 0.64, "q30_short": 98.50}}
                }
                props_clamped = ctrl.screen_entries(acct_entry)
                self.assertEqual(len(props_clamped), 1)
                self.assertAlmostEqual(float(props_clamped[0]["result"]["intent"].limit_price), 100.01, places=2)

            # 2. monitor_protection: q80 exhaustion tightens trail_fraction & raises stop (at +1.6% gain)
            ctrl.catalyst_score = lambda _s: (0.05, "neutral")
            q_prot = {
                "symbol": "VZ",
                "bid": 101.60,
                "ask": 101.64,
                "last": 101.62,
                "last_trade_price": 101.62,
                "observed_at": now_iso,
                "received_at": now_iso,
                "source": "robinhood",
                "synthetic": False,
            }
            acct_prot = {
                "equity": 3500.0,
                "cash": 1500.0,
                "buying_power": 1500.0,
                "positions": {"VZ": {"symbol": "VZ", "quantity": 5.0, "sellable": 5.0, "average_cost": 100.00, "market_value": 508.0}},
                "option_positions": {},
                "orders": [],
                "quotes": {"VZ": q_prot},
            }
            ctrl._load_physics_and_surrogates = lambda: {"VZ": {"ci_proto": {"effective_weight": 0.0, "q80": 101.40, "q50": 100.50, "analog_win_rate": 0.25}}}
            ctrl.ledger.set("protection", {})
            ctrl.monitor_protection(acct_prot, quotes={"VZ": q_prot}, session=session)
            m_shad = dict(ctrl.ledger.get("protection")["VZ"])

            ctrl._load_physics_and_surrogates = lambda: {"VZ": {"ci_proto": {"effective_weight": 0.90, "q80": 101.40, "q50": 100.50, "analog_win_rate": 0.25}}}
            ctrl.ledger.set("protection", {})
            ctrl.monitor_protection(acct_prot, quotes={"VZ": q_prot}, session=session)
            m_tight = dict(ctrl.ledger.get("protection")["VZ"])
            self.assertLess(m_tight["trail_fraction"], m_shad["trail_fraction"])
            self.assertGreaterEqual(m_tight["stop"], m_shad["stop"])

            # 3. monitor_options: forwards ci_signal into evaluate_held_option_sim_vs_reality -> triggers sim_peak_harvest
            cid = "opt-dis-call-1"
            opt_pos = {
                cid: {
                    "contract_id": cid,
                    "symbol": "DIS",
                    "option_type": "call",
                    "strike_price": 100.0,
                    "expiration_date": "2026-11-23",
                    "quantity": 2.0,
                    "average_premium": 2.00,
                    "side": "long",
                    "multiplier": 100.0,
                }
            }
            ctrl.broker.call = MagicMock(
                return_value={
                    "results": [
                        {
                            "quote": {
                                "instrument_id": cid,
                                "bid_price": "2.36",
                                "ask_price": "2.42",
                                "updated_at": now_iso,
                                "delta": "0.55",
                                "implied_volatility": "0.30",
                            }
                        }
                    ]
                }
            )
            acct_opt = {
                "equity": 3500.0,
                "cash": 1500.0,
                "buying_power": 1500.0,
                "positions": {},
                "option_positions": opt_pos,
                "orders": [],
                "quotes": {
                    "DIS": {
                        "symbol": "DIS",
                        "bid": 100.80,
                        "ask": 100.84,
                        "last": 100.82,
                        "last_trade_price": 100.82,
                        "observed_at": now_iso,
                        "received_at": now_iso,
                        "source": "robinhood",
                        "synthetic": False,
                    }
                },
            }
            fan_collapse = {f"q{k}": 96.5 + 0.25 * i for i, k in enumerate(range(10, 100, 10))}
            ctrl._load_physics_and_surrogates = lambda: {"DIS": {"ci_proto": {**fan_collapse, "effective_weight": 0.0, "analog_win_rate": 0.22}}}
            out_opt_shad = ctrl.monitor_options(acct_opt, session=session)
            self.assertEqual(len(out_opt_shad), 0)

            ctrl._load_physics_and_surrogates = lambda: {"DIS": {"ci_proto": {**fan_collapse, "effective_weight": 0.95, "analog_win_rate": 0.22}}}
            out_opt_live = ctrl.monitor_options(acct_opt, session=session)
            self.assertEqual(len(out_opt_live), 1)
            self.assertEqual(out_opt_live[0].side, "sell")
            self.assertEqual(out_opt_live[0].get("sim_action"), "sim_peak_harvest")

    def test_09_stage_1_to_5_pollution_fixes_and_morning_spike_harvester(self) -> None:
        """Verify Stage 1-5 pollution fixes and Morning Spike Peak Harvester (09:32-10:15 ET)."""
        from engine.weekend_historical_regression import persist_calibrated_parameters
        from trading_control.ci_foundation_engine import _is_nyse_rth_window_utc

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_root = Path(tmp)
            ctrl = _make_isolated_controller(tmp_root)
            mem_db = ctrl._memory_db_path()
            mem_db.parent.mkdir(parents=True, exist_ok=True)
            ensure_ci_tables(mem_db)

            # 1. Stage 3 RTH window gate & t0_cal_quantiles baseline scoring
            pre_open_origin = datetime(2026, 11, 13, 13, 0, 0, tzinfo=timezone.utc)  # 08:00 ET
            pre_open_due = datetime(2026, 11, 13, 14, 0, 0, tzinfo=timezone.utc)     # 09:00 ET
            rth_origin = datetime(2026, 11, 13, 15, 0, 0, tzinfo=timezone.utc)       # 10:00 ET
            rth_due = datetime(2026, 11, 13, 16, 0, 0, tzinfo=timezone.utc)          # 11:00 ET
            self.assertFalse(_is_nyse_rth_window_utc(pre_open_origin, pre_open_due))
            self.assertTrue(_is_nyse_rth_window_utc(rth_origin, rth_due))

            with sqlite3.connect(mem_db) as c:
                q_t2 = [99.2, 99.5, 99.7, 99.9, 100.0, 100.1, 100.3, 100.5, 100.8]
                q_t0_wide = [96.0, 97.0, 98.0, 99.0, 100.0, 101.0, 102.0, 103.0, 104.0]
                c.execute(
                    """INSERT INTO ci_forecasts (
                        forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                        origin_ts, target_due_ts, template_id, origin_spot,
                        raw_quantiles_json, cal_quantiles_json, analog_summary_json
                    ) VALUES (?, ?, 'intraday_1h', 12, 300, ?, ?, 'T2', 100.0, ?, ?, ?)""",
                    ("fc-pre", "AAPL", pre_open_origin.isoformat(), pre_open_due.isoformat(), json.dumps(q_t2), json.dumps(q_t2), json.dumps({"t0_cal_quantiles": q_t0_wide})),
                )
                c.execute(
                    """INSERT INTO ci_forecasts (
                        forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                        origin_ts, target_due_ts, template_id, origin_spot,
                        raw_quantiles_json, cal_quantiles_json, analog_summary_json
                    ) VALUES (?, ?, 'intraday_1h', 12, 300, ?, ?, 'T2', 100.0, ?, ?, ?)""",
                    ("fc-rth", "AAPL", rth_origin.isoformat(), rth_due.isoformat(), json.dumps(q_t2), json.dumps(q_t2), json.dumps({"t0_cal_quantiles": q_t0_wide})),
                )
            grade_res = grade_matured_forecasts(
                mem_db_path=mem_db,
                intraday_bars={"AAPL": [{"bar_end_ts": rth_due.isoformat(), "as_of": rth_due.isoformat(), "close": 100.05}]},
                spots={"AAPL": 100.05},
                now_utc=datetime(2026, 11, 13, 16, 10, 0, tzinfo=timezone.utc),
                enforce_rth_intraday=True,
            )
            self.assertEqual(grade_res["graded"], 1)  # Only RTH row graded; pre-open resolved with NULL pinball_loss
            with sqlite3.connect(mem_db) as c:
                rows_fc = c.execute("SELECT forecast_id, resolved_at, pinball_loss, rw_pinball_loss FROM ci_forecasts ORDER BY rowid ASC").fetchall()
                self.assertIsNotNone(rows_fc[0][1])
                self.assertIsNone(rows_fc[0][2])  # Pre-open skipped from calibration pollution
                self.assertIsNotNone(rows_fc[1][2])
                self.assertGreater(float(rows_fc[1][3]), float(rows_fc[1][2]))  # T2 beats wide T0 baseline!

            # 2. Stage 4 -> 5 negative-Sharpe equity regression fit rejected
            persist_calibrated_parameters(
                strategy_name="ride_the_hype_equities",
                rapid_tp_pct=15.0,
                post_spike_dip_exit_pct=3.5,
                min_catalyst_score=0.25,
                win_rate=0.418,
                sharpe_ratio=-0.2931,
                profit_factor=0.7487,
                sample_count=244,
                db_path=str(mem_db),
                control_db_path=str(ctrl.ledger.path),
            )
            eq_cal = ctrl.get_calibrated_parameters("ride_the_hype_equities", force_refresh=True)
            self.assertTrue(eq_cal["is_default"])
            self.assertAlmostEqual(eq_cal["rapid_tp_pct"], 5.2, places=2)
            self.assertAlmostEqual(eq_cal["post_spike_dip_exit_pct"], 2.0, places=2)
            self.assertAlmostEqual(eq_cal["min_catalyst_score"], 0.65, places=2)

            # 3. Morning profit ratchet non-erasure across consecutive live cycles (+1.43% morning spike)
            ctrl.config["mode"] = "live"
            ctrl.config["fast_ratchet_activation_pct"] = 1.25
            ctrl._is_live_runtime = lambda: True
            ctrl.executor.submit = MagicMock(
                side_effect=lambda intent, *a, **kw: {"state": "submitted", "order_id": "ord-morn-1", "intent": intent}
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            sess_morn = {
                "open": True,
                "session": "2026-11-13",
                "market_hours": "regular_hours",
                "is_extended": False,
                "mins_since_open": 10.0,  # 09:40 AM ET!
                "close": (datetime.now(timezone.utc) + timedelta(hours=6)).isoformat(),
            }
            q_aapl_spike = {
                "symbol": "AAPL",
                "bid": 101.43,
                "ask": 101.46,
                "last": 101.45,
                "last_trade_price": 101.45,
                "observed_at": now_iso,
                "received_at": now_iso,
                "source": "robinhood",
                "synthetic": False,
            }
            acct_morn = {
                "equity": 3500.0,
                "cash": 1000.0,
                "buying_power": 1000.0,
                "positions": {"AAPL": {"symbol": "AAPL", "quantity": 2.0, "sellable": 2.0, "average_cost": 100.00, "market_value": 202.86}},
                "option_positions": {},
                "orders": [],
                "quotes": {"AAPL": q_aapl_spike},
            }
            ctrl._load_physics_and_surrogates = lambda: {"AAPL": {"fokker_planck_pinn_drift": 0.015}}
            ctrl.catalyst_score = lambda _s: (0.10, "neutral")
            ctrl.ledger.set("protection", {})
            ctrl.monitor_protection(acct_morn, quotes={"AAPL": q_aapl_spike}, session=sess_morn)
            stop_c1 = float(ctrl.ledger.get("protection")["AAPL"]["stop"])
            self.assertGreaterEqual(stop_c1, 100.20)  # Locked above cost on +1.43% spike!

            # Cycle 2: price pulls back slightly to 101.30 (+1.30%, still healthy drift) -> seed_protection MUST NOT erase green stop!
            q_aapl_c2 = {**q_aapl_spike, "bid": 101.30, "ask": 101.33}
            acct_morn["quotes"]["AAPL"] = q_aapl_c2
            ctrl.monitor_protection(acct_morn, quotes={"AAPL": q_aapl_c2}, session=sess_morn)
            stop_c2 = float(ctrl.ledger.get("protection")["AAPL"]["stop"])
            self.assertGreaterEqual(stop_c2, stop_c1)

            # 4. Morning Spike Exhaustion Peak Harvester at 09:40 AM ET (rollover from +1.60% crest to +1.05% with negative drift)
            ctrl._load_physics_and_surrogates = lambda: {"AAPL": {"fokker_planck_pinn_drift": -0.012, "l2_obi": -0.25}}
            m_cur = ctrl.ledger.get("protection")
            m_cur["AAPL"]["high"] = 101.60
            ctrl.ledger.set("protection", m_cur)
            q_aapl_roll = {**q_aapl_spike, "bid": 101.05, "ask": 101.09}
            acct_morn["quotes"]["AAPL"] = q_aapl_roll
            ctrl.quotes = lambda _syms: {"AAPL": q_aapl_roll}

            # With fresh bullish catalyst (nlp=0.72), morning spike exhaustion does NOT prematurely harvest
            ctrl.catalyst_score = lambda _s: (0.72, "earnings_upgrade")
            props_cat = ctrl.monitor_protection(acct_morn, quotes={"AAPL": q_aapl_roll}, session=sess_morn)
            self.assertEqual(len(props_cat), 0)

            # Without catalyst (nlp=0.05), morning spike exhaustion harvests peak via Stoikov maker peg!
            ctrl.catalyst_score = lambda _s: (0.05, "none")
            props_harv = ctrl.monitor_protection(acct_morn, quotes={"AAPL": q_aapl_roll}, session=sess_morn)
            self.assertEqual(len(props_harv), 1)
            self.assertEqual(props_harv[0]["reason"], "sim_peak_harvest")
            self.assertEqual(props_harv[0]["peg_stage"], "maker_stage1")
            self.assertGreater(float(props_harv[0]["limit_price"]), 101.05)

            # 5. Stage 1 quiet-quote (>quote_max_age_seconds, <=120s) keeps symbol in held_equity_sim_monitor without trading, and prunes when closed
            stale_75s_iso = (datetime.now(timezone.utc) - timedelta(seconds=75)).isoformat()
            q_quiet = {**q_aapl_spike, "symbol": "MBGL", "bid": 23.10, "ask": 23.14, "observed_at": stale_75s_iso, "received_at": stale_75s_iso}
            acct_quiet = {
                "equity": 3500.0,
                "cash": 1000.0,
                "buying_power": 1000.0,
                "positions": {"MBGL": {"symbol": "MBGL", "quantity": 7.0, "sellable": 7.0, "average_cost": 22.88, "market_value": 161.7}},
                "option_positions": {},
                "orders": [],
                "quotes": {"MBGL": q_quiet},
            }
            props_quiet = ctrl.monitor_protection(acct_quiet, quotes={"MBGL": q_quiet}, session=sess_morn)
            self.assertEqual(len(props_quiet), 0)
            sim_mon = ctrl.ledger.get("held_equity_sim_monitor")["equities"]
            self.assertIn("MBGL", sim_mon)
            self.assertNotIn("AAPL", sim_mon)  # Pruned because AAPL not in acct_quiet['positions']
            self.assertTrue(sim_mon["MBGL"].get("quote_age_carryover"))

            # 6. Option morning wide-ask mirage (O $60 Put bid=$1.40, ask=$3.40) vs genuine tight-spread morning bid spike
            mirage_eval = evaluate_held_option_sim_vs_reality(
                contract_id="opt-o-put",
                symbol="O",
                option_type="put",
                strike=60.0,
                dte_days=7,
                entry_premium=1.65,
                quantity=1,
                bid=1.40,
                ask=3.40,
                spot=60.20,
                iv=0.28,
                delta=-0.45,
                peak_mark=1.40,
                target_pnl_frac=0.35,
                stop_loss_frac=0.30,
                mins_since_open=6.0,
            )
            self.assertNotEqual(mirage_eval["recommended_action"], "sim_peak_harvest")

            real_opt_spike = evaluate_held_option_sim_vs_reality(
                contract_id="opt-o-put",
                symbol="O",
                option_type="put",
                strike=60.0,
                dte_days=7,
                entry_premium=1.65,
                quantity=1,
                bid=1.90,
                ask=1.98,
                spot=59.40,
                iv=0.28,
                delta=-0.52,
                peak_mark=2.10,
                target_pnl_frac=0.35,
                stop_loss_frac=0.30,
                fp_drift=0.012,  # Spot rebounding against put
                mins_since_open=12.0,
            )
            self.assertEqual(real_opt_spike["recommended_action"], "sim_peak_harvest")
            self.assertIn("morning_opt_spike_harvest", real_opt_spike["reason_detail"])

            # 7. Stage 5 directional anti-churn: closing a PUT ('O') allows long equity 'O' while blocking 'O' put churn
            with sqlite3.connect(mem_db) as c:
                c.execute(
                    """CREATE TABLE IF NOT EXISTS options_trades (
                        order_id TEXT PRIMARY KEY, ref_id TEXT, symbol TEXT, option_type TEXT,
                        side TEXT, position_effect TEXT, created_at TEXT, closed_at TEXT, realized_pnl REAL
                    )"""
                )
                c.execute(
                    "INSERT OR REPLACE INTO options_trades VALUES ('ot-put-1', 'ref-put-1', 'O', 'put', 'sell', 'close', ?, ?, -8.0)",
                    (now_iso, now_iso),
                )
            q_o = {
                "symbol": "O",
                "bid": 60.00,
                "ask": 60.04,
                "last": 60.02,
                "last_trade_price": 60.02,
                "observed_at": now_iso,
                "received_at": now_iso,
                "source": "robinhood",
                "synthetic": False,
            }
            acct_o = {
                "equity": 3500.0,
                "cash": 2000.0,
                "buying_power": 2000.0,
                "positions": {},
                "option_positions": {},
                "orders": [],
                "quotes": {"O": q_o},
                "planned_risk": 0.0,
                "options_maximum_loss": 0.0,
                "theme_exposure": {},
                "option_exposure": {},
            }
            ctrl.ledger.set("momentum_features", {"O": {"features": [0.035, 0.07, 0.015], "price": 60.02, "observed_at": now_iso}})
            ctrl._load_physics_and_surrogates = lambda: {"O": {"fokker_planck_pinn_drift": 0.02}}
            ctrl.catalyst_score = lambda _s: (0.80, "bull_catalyst")
            with patch("trading_control.service.market_session", return_value=sess_morn):
                props_o_eq = ctrl.screen_entries(acct_o)
                self.assertEqual(len(props_o_eq), 1)
                self.assertEqual(props_o_eq[0]["symbol"], "O")

    def test_10_nov17_phase2_ci_rolling_window_core_universe_ising_vix_and_catalyst_hygiene(self) -> None:
        """Verify Nov 17 Phase 2 fixes across ci_proto rolling calibration, GLOBAL shadow exclusion,
        options_core_universe union, intensive Ising chi, VIX/SPX/NDX change, and ETF/Form-4 catalyst hygiene."""
        from trading_control.ci_foundation_worker import CIFoundationWorker
        from trading_control.discovery_store import DiscoveryStore
        from trading_control.intelligence_worker import IntelligenceWorker, score_llm_extraction
        from trading_control.news_worker import (
            article_mentions_symbol,
            article_symbols,
            filter_analyst_and_exchange_symbols,
        )
        from trading_control.quant_worker import QuantWorker
        from trading_control.research_service import ResearchService
        from trading_control.universe_worker import UniverseWorker

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_root = Path(tmp)
            ctrl = _make_isolated_controller(
                tmp_root,
                extra_config={
                    "symbols": ["SPY", "QQQ"],
                    "options_core_universe": ["SPY", "QQQ", "TSLA", "GLD"],
                },
            )
            disc_cfg = json.loads((REPO_ROOT / "trading_control" / "discovery_config.json").read_text(encoding="utf-8-sig"))
            disc_cfg["gpu_bootstrap_paths"] = 512
            disc_cfg["history_batch_symbols"] = 4
            (tmp_root / "trading_control" / "discovery_config.json").write_text(json.dumps(disc_cfg), encoding="utf-8")

            # 1. ci_foundation_engine: resolved_n >= 30 tracks rolling window (no 5,267 snowball), while < 30 preserves prior
            mem_db = tmp_root / "database" / "trading_memory.db"
            ensure_ci_tables(mem_db)
            now_dt = datetime(2026, 11, 17, 19, 30, 0, tzinfo=timezone.utc)
            orig_iso = (now_dt - timedelta(hours=2)).isoformat()
            due_iso = (now_dt - timedelta(hours=1)).isoformat()

            upsert_ci_calibration_state(
                mem_db,
                {
                    "scope_key": "T2",
                    "horizon_key": "intraday_1h",
                    "resolved_n": 64,
                    "crps_skill": 0.25,
                    "brier_skill": 0.02,
                    "empirical_coverage_80": 0.80,
                    "effective_weight": 1.0,
                    "promotion_mode": "CALIBRATED_LIVE",
                },
            )
            with sqlite3.connect(mem_db) as conn:
                for i in range(5):
                    s0 = 100.0
                    q_t2 = [round(s0 * (1.0 + z * 0.008), 4) for z in (-1.28, -0.84, -0.52, -0.25, 0.0, 0.25, 0.52, 0.84, 1.28)]
                    q_t0 = [round(s0 * (1.0 + z * 0.025), 4) for z in (-1.28, -0.84, -0.52, -0.25, 0.0, 0.25, 0.52, 0.84, 1.28)]
                    conn.execute(
                        """INSERT INTO ci_forecasts (
                            forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                            origin_ts, target_due_ts, template_id, origin_spot, raw_quantiles_json, cal_quantiles_json, analog_summary_json
                        ) VALUES (?, 'SPY', 'intraday_1h', 12, 300, ?, ?, 'T2', ?, ?, ?, ?)""",
                        (f"fc-small-{i}", orig_iso, due_iso, s0, json.dumps(q_t0), json.dumps(q_t2), json.dumps({"t0_cal_quantiles": q_t0})),
                    )
                conn.commit()
            grade_matured_forecasts(
                mem_db_path=mem_db,
                intraday_bars={"SPY": [{"bar_end_ts": due_iso, "as_of": due_iso, "close": 100.20}]},
                spots={"SPY": 100.20},
                now_utc=now_dt,
            )
            st_small = load_ci_calibration_state(mem_db)[("T2", "intraday_1h")]
            self.assertEqual(st_small["resolved_n"], 64)  # < 30 live rows preserves walk-forward prior count without snowballing

            # Now simulate snowballed prev_n = 5267 and resolve 60 RTH rows (>= 30) -> must snap cleanly to 65 (5 + 60)
            upsert_ci_calibration_state(
                mem_db,
                {
                    "scope_key": "T2",
                    "horizon_key": "intraday_1h",
                    "resolved_n": 5267,
                    "crps_skill": -0.04,
                    "brier_skill": -0.08,
                    "empirical_coverage_80": 0.78,
                    "effective_weight": 0.0,
                    "promotion_mode": "SHADOW",
                },
            )
            with sqlite3.connect(mem_db) as conn:
                for i in range(60):
                    s0 = 100.0
                    q_t2 = [round(s0 * (1.001 + z * 0.008), 4) for z in (-1.28, -0.84, -0.52, -0.25, 0.0, 0.25, 0.52, 0.84, 1.28)] if i < 48 else [round(s0 * (0.985 + z * 0.006), 4) for z in (-1.28, -0.84, -0.52, -0.25, 0.0, 0.25, 0.52, 0.84, 1.28)]
                    q_t0 = [round(s0 * (1.0 + z * 0.035), 4) for z in (-1.28, -0.84, -0.52, -0.25, 0.0, 0.25, 0.52, 0.84, 1.28)]
                    conn.execute(
                        """INSERT INTO ci_forecasts (
                            forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                            origin_ts, target_due_ts, template_id, origin_spot, raw_quantiles_json, cal_quantiles_json, analog_summary_json
                        ) VALUES (?, 'SPY', 'intraday_1h', 12, 300, ?, ?, 'T2', ?, ?, ?, ?)""",
                        (f"fc-roll-{i}", orig_iso, due_iso, s0, json.dumps(q_t0), json.dumps(q_t2), json.dumps({"t0_cal_quantiles": q_t0})),
                    )
                conn.commit()
            grade_matured_forecasts(
                mem_db_path=mem_db,
                intraday_bars={"SPY": [{"bar_end_ts": due_iso, "as_of": due_iso, "close": 100.15}]},
                spots={"SPY": 100.15},
                now_utc=now_dt,
            )
            st_roll = load_ci_calibration_state(mem_db)[("T2", "intraday_1h")]
            self.assertEqual(st_roll["resolved_n"], 65)
            self.assertGreater(st_roll["effective_weight"], 0.50)
            self.assertEqual(st_roll["promotion_mode"], "CALIBRATED_LIVE")

            # 2. ci_foundation_worker: GLOBAL shadow row excluded when T2 template row exists for intraday_1h
            upsert_ci_calibration_state(
                mem_db,
                [
                    {"scope_key": "GLOBAL", "horizon_key": "intraday_1h", "resolved_n": 250, "crps_skill": -0.11, "effective_weight": 0.0, "promotion_mode": "SHADOW"},
                    {"scope_key": "T4", "horizon_key": "daily_5d", "resolved_n": 64, "crps_skill": 0.002, "effective_weight": 0.0, "promotion_mode": "SHADOW"},
                ],
            )
            ci_wrk = CIFoundationWorker(tmp_root, broker=MagicMock(schemas={}))
            mock_eng = MagicMock()
            mock_eng.device = "cpu"
            mock_eng.backend = "mock_scan"
            mock_eng.run_tactical_cycle.return_value = {"symbols_scored": 4, "active_template": "T2"}
            ci_wrk._get_or_create_engine = lambda device: (mock_eng, MagicMock())
            ci_wrk._maybe_refresh_analog_bank = lambda *a, **kw: False
            h_status = ci_wrk.cycle()
            self.assertIn("intraday_1h", h_status["calibrated_live_horizons"])
            self.assertNotIn("intraday_1h", h_status["shadow_horizons"])
            self.assertIn("daily_5d", h_status["shadow_horizons"])

            # 3. UniverseWorker VIX/SPX/NDX change + stale options_core_universe front-load, QuantWorker core union + Ising chi, & ResearchService core union
            dstore = DiscoveryStore(tmp_root / "database" / "discovery.db")
            rng = np.random.default_rng(99)
            n_days = 220
            base_day = datetime(2026, 11, 16, tzinfo=timezone.utc) - timedelta(days=n_days - 1)
            hist_bars_by_sym = {}
            for s_idx, sym_k in enumerate(("SPY", "QQQ", "TSLA", "GLD")):
                px = 100.0 + 25.0 * s_idx
                sym_bars = []
                # Make GLD stale inside discovery.db initially (stop 10 days early) to verify UniverseWorker front-loads it!
                for d_i in range(n_days):
                    d_dt = base_day + timedelta(days=d_i)
                    # Dispersed cross-sectional daily returns so Ising spin variance is realistic (~0.06), not degenerate
                    r_step = float(rng.normal(0.0005, 0.012))
                    px = max(10.0, px * math.exp(r_step))
                    sym_bars.append(
                        {
                            "symbol": sym_k,
                            "as_of": d_dt.strftime("%Y-%m-%dT00:00:00Z"),
                            "open": round(px * 0.998, 4),
                            "high": round(px * 1.005, 4),
                            "low": round(px * 0.995, 4),
                            "close": round(px, 4),
                            "volume": 5_000_000.0,
                            "received_at": now_dt.isoformat(),
                        }
                    )
                hist_bars_by_sym[sym_k] = sym_bars
                dstore.upsert_bars(sym_bars[:-10] if sym_k == "GLD" else sym_bars)
            # Push discover_cursor far away from index 0 and add 20 filler tickers so rotation alone wouldn't hit GLD
            for f_i in range(20):
                dstore.add_symbol(f"FILL{f_i:02d}", "liquid_universe", name=f"Filler {f_i} Corp")
            dstore.set("discover_cursor", 12)

            uw_broker = MagicMock()
            uw_broker.schemas = {"get_indexes": {}, "get_index_quotes": {}, "get_index_historicals": {}}

            def _uw_call(tool, args=None):
                args = args or {}
                if tool == "get_indexes":
                    return {"results": [{"symbol": "VIX", "id": "id-vix"}, {"symbol": "SPX", "id": "id-spx"}, {"symbol": "NDX", "id": "id-ndx"}]}
                if tool == "get_index_quotes":
                    # Simulate Robinhood omitting previous_close & open
                    return {
                        "results": [
                            {"instrument_id": "id-vix", "symbol": "VIX", "value": "26.40"},
                            {"instrument_id": "id-spx", "symbol": "SPX", "value": "7320.00"},
                            {"instrument_id": "id-ndx", "symbol": "NDX", "value": "26850.00"},
                        ]
                    }
                if tool == "get_index_historicals":
                    from zoneinfo import ZoneInfo
                    ny = ZoneInfo("America/New_York")
                    t_et = datetime.now(ny)
                    y_et = (t_et - timedelta(days=1)).replace(hour=15, minute=55, second=0, microsecond=0)
                    m_et = t_et.replace(hour=9, minute=35, second=0, microsecond=0)
                    return {
                        "results": [
                            {
                                "instrument_id": "id-vix",
                                "symbol": "VIX",
                                "bars": [
                                    {"begins_at": y_et.astimezone(timezone.utc).isoformat(), "close_value": "24.00"},
                                    {"begins_at": m_et.astimezone(timezone.utc).isoformat(), "close_value": "25.00"},
                                    {"begins_at": (m_et + timedelta(minutes=5)).astimezone(timezone.utc).isoformat(), "close_value": "25.50"},
                                    {"begins_at": (m_et + timedelta(minutes=10)).astimezone(timezone.utc).isoformat(), "close_value": "26.00"},
                                    {"begins_at": (m_et + timedelta(minutes=15)).astimezone(timezone.utc).isoformat(), "close_value": "26.40"},
                                ],
                            },
                            {
                                "instrument_id": "id-spx",
                                "symbol": "SPX",
                                "bars": [
                                    {"begins_at": y_et.astimezone(timezone.utc).isoformat(), "close_value": "7400.00"},
                                    {"begins_at": m_et.astimezone(timezone.utc).isoformat(), "close_value": "7350.00"},
                                    {"begins_at": (m_et + timedelta(minutes=5)).astimezone(timezone.utc).isoformat(), "close_value": "7340.00"},
                                    {"begins_at": (m_et + timedelta(minutes=10)).astimezone(timezone.utc).isoformat(), "close_value": "7330.00"},
                                    {"begins_at": (m_et + timedelta(minutes=15)).astimezone(timezone.utc).isoformat(), "close_value": "7320.00"},
                                ],
                            },
                        ]
                    }
                if tool == "get_equity_historicals":
                    out_res = []
                    for s_req in args.get("symbols", []):
                        if s_req in hist_bars_by_sym:
                            out_res.append(
                                {
                                    "symbol": s_req,
                                    "bars": [
                                        {
                                            "begins_at": b["as_of"],
                                            "open_price": str(b["open"]),
                                            "high_price": str(b["high"]),
                                            "low_price": str(b["low"]),
                                            "close_price": str(b["close"]),
                                            "volume": str(b["volume"]),
                                        }
                                        for b in hist_bars_by_sym[s_req]
                                    ],
                                }
                            )
                    return {"results": out_res}
                if tool == "preview_scan":
                    return {"result": {"total_items": 0, "results": []}}
                return {"results": []}

            uw_broker.call.side_effect = _uw_call
            uw = UniverseWorker(tmp_root, broker=uw_broker)
            uw.cycle()

            macro_idx = ctrl.ledger.get("macro_indices") or {}
            self.assertAlmostEqual(float(macro_idx.get("vix_change", 0.0)), (26.40 - 24.00) / 24.00, places=4)
            self.assertAlmostEqual(float(macro_idx.get("spx_change", 0.0)), (7320.0 - 7400.0) / 7400.0, places=4)
            self.assertEqual(dstore.history("GLD")[-1]["as_of"], hist_bars_by_sym["GLD"][-1]["as_of"])

            # QuantWorker unions options_core_universe (TSLA, GLD) & computes non-saturated intensive Ising chi (< 25.0)
            qw_broker = MagicMock(schemas={})
            qw_broker.call.return_value = {"results": []}
            qw = QuantWorker(tmp_root, broker=qw_broker)
            qw.torch = None
            qw.device = "numpy_cpu"
            qw.cycle()
            with sqlite3.connect(mem_db) as conn:
                ap_rows = {r[0]: r[1] for r in conn.execute("SELECT symbol, ising_susceptibility FROM qlab_advanced_physics").fetchall()}
            self.assertIn("TSLA", ap_rows)
            self.assertIn("GLD", ap_rows)
            self.assertGreater(float(ap_rows["TSLA"]), 0.05)
            self.assertLess(float(ap_rows["TSLA"]), 25.0)

            # ResearchService unions options_core_universe (TSLA, GLD) into momentum_features
            rs = ResearchService(tmp_root, broker=uw_broker)
            rs.cycle()
            mom_f = ctrl.ledger.get("momentum_features") or {}
            self.assertIn("TSLA", mom_f)
            self.assertIn("GLD", mom_f)

            # 4. Derivative/inverse ETF blocking & Form-4 / multi-quote scoring hygiene
            uni_etf = [
                {"symbol": "QQQ", "name": "Invesco QQQ Trust"},
                {"symbol": "TSLA", "name": "Tesla, Inc."},
                {"symbol": "NVDA", "name": "NVIDIA Corporation"},
                {"symbol": "REX", "name": "REX American Resources"},
            ]
            for deriv_title in (
                "In trading on Monday, shares of the ProShares Short QQQ ETF (Symbol: PSQ) crossed above their 200-day moving average",
                "YieldMax TSLA Performance & Distribution Target 25 ETF declares $0.1843 weekly dividend",
                "REX TSLA Growth & Income ETF declares $0.1579 dividend",
                "GraniteShares 2x Long NVDA Daily ETF (NVDL) surges in premarket trading",
            ):
                art_d = {"title": deriv_title, "body": ""}
                self.assertEqual(article_symbols(art_d, uni_etf), [], f"Derivative ETF leaked symbols: {deriv_title}")
                self.assertFalse(article_mentions_symbol(art_d, "TSLA", "Tesla, Inc."))
                self.assertFalse(article_mentions_symbol(art_d, "QQQ", "Invesco QQQ Trust"))
                self.assertEqual(filter_analyst_and_exchange_symbols(["TSLA", "QQQ", "NVDA", "REX"], art_d), [])

            # IntelligenceWorker.cycle must NOT fall back to orig_symbols when article/company is a derivative ETF
            dstore.add_article(
                {
                    "title": "YieldMax TSLA Performance & Distribution Target 25 ETF declares $0.1843 dividend",
                    "body": "YieldMax TSLA Performance & Distribution Target 25 ETF declared a weekly distribution.",
                    "source": "seekingalpha.com",
                    "url": "https://example.test/ym-tsla",
                    "published_at": now_dt.isoformat(),
                    "received_at": now_dt.isoformat(),
                    "symbols": ["TSLA"],
                }
            )
            iw = IntelligenceWorker(tmp_root, broker=MagicMock(schemas={}))
            iw.extract = lambda _art: {
                "event_type": "earnings",
                "companies": ["YieldMax TSLA Performance & Distribution Target 25 ETF"],
                "summary": "YieldMax TSLA Performance & Distribution Target 25 ETF declares $0.1843 dividend.",
                "supporting_quote": "YieldMax TSLA Performance & Distribution Target 25 ETF declares $0.1843 dividend",
                "direction": "positive",
                "uncertainty": "low",
            }
            iw.outcomes = lambda: 0
            iw.cycle()
            tsla_cats = [c for c in dstore.active_catalysts() if c["symbol"] == "TSLA"]
            self.assertEqual(tsla_cats, [])

            # Form 4 / charitable gift -> -0.25 (not -0.80); real SEC subpoena -> -0.80; generic multi-quote PR -> 0.68 (< 0.75)
            d_bezos, s_bezos, _, el_bezos = score_llm_extraction(
                {
                    "event_type": "capital",
                    "companies": ["Amazon"],
                    "summary": "Jeff Bezos Donates $198.9 Million In Amazon Shares, SEC Filing Shows",
                    "supporting_quote": "Jeff Bezos Donates $198.9 Million In Amazon Shares, SEC Filing Shows",
                    "direction": "negative",
                    "uncertainty": "low",
                }
            )
            self.assertEqual((d_bezos, s_bezos, el_bezos), (-0.25, 0.45, False))

            d_uber, s_uber, _, el_uber = score_llm_extraction(
                {
                    "event_type": "capital",
                    "companies": ["Uber Technologies"],
                    "summary": "An insider at Uber Technologies sold shares worth $2,482,448 according to a recent SEC filing.",
                    "supporting_quote": "An insider at Uber Technologies sold shares worth $2,482,448 according to a recent SEC filing.",
                    "direction": "negative",
                    "uncertainty": "low",
                }
            )
            self.assertEqual((d_uber, s_uber, el_uber), (-0.25, 0.45, False))

            d_sec, s_sec, _, el_sec = score_llm_extraction(
                {
                    "event_type": "legal",
                    "companies": ["Super Micro Computer"],
                    "summary": "Company disclosed an SEC subpoena and accounting restatement inquiry.",
                    "supporting_quote": "Company disclosed an SEC subpoena and accounting restatement inquiry.",
                    "direction": "negative",
                    "uncertainty": "low",
                }
            )
            self.assertEqual((d_sec, s_sec, el_sec), (-0.80, 0.88, True))

            d_nflx, s_nflx, _, _ = score_llm_extraction(
                {
                    "event_type": "contract",
                    "companies": ["Netflix"],
                    "summary": "Netflix viewers watch longer than YouTube viewers in four Latin American markets.",
                    "supporting_quote": "Netflix viewers watch longer than YouTube viewers in four Latin American markets. The US remains its largest market.",
                    "direction": "positive",
                    "uncertainty": "low",
                }
            )
            self.assertEqual((d_nflx, s_nflx), (0.68, 0.86))
            self.assertLess(d_nflx, 0.75)



if __name__ == "__main__":
    unittest.main()
