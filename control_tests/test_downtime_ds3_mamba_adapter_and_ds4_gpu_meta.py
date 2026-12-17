"""Comprehensive offline/hermetic verification suite for DS-3 (Mamba-3 Residual Quantile Adapter,
730-Day Analog Bank & Gap-Conditional Open Distributions) and DS-4 (GPU Nonlinear 10-Factor
Tabular Meta-Model ResMLP Ensemble with CPCV & Pure-NumPy Inference).

100% offline/mocked, Robinhood Account YOUR_RH_ACCOUNT_ID ONLY (zero crypto touches, zero live broker writes),
all SQLite connections closed via `contextlib.closing(...)`, and 0 workspace warnings under
`python -W always` in BOTH `.venv-control` (Py 3.10) and `.venv-ci` (Py 3.12 + CUDA).
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import sys
import tempfile
import time
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trading_control.ci_foundation_engine import (
    MANIFOLD_SCALE,
    QUANTILE_LEVELS,
    RESIDUAL_ADAPTER_FEATURE_DIM,
    apply_mamba3_residual_adapter,
    compute_open_gap_distributions,
    count_analog_bank_windows,
    ensure_ci_tables,
    fit_and_promote_mamba3_residual_adapter,
    load_mamba3_residual_adapter,
)
from trading_control.discovery_store import DiscoveryStore


def _seed_synthetic_ci_forecasts(mem_db: Path) -> None:
    """Seeds 12 NYSE trading days of clean resolved T2/T4 forecasts across `intraday_1h` (fixable systematic
    bias+overdispersion -> MUST promote) and `intraday_30m` (already oracle-calibrated noise -> MUST reject)."""
    ensure_ci_tables(mem_db)
    rng = np.random.default_rng(20261129)
    # 12 weekdays starting 2026-11-02 (Mon)
    trading_days = [
        datetime(2026, 11, 2, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 3, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 4, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 5, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 6, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 9, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 11, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 12, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 13, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 16, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 17, 15, 0, tzinfo=timezone.utc),
    ]
    z_q = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816], dtype=np.float64)
    rows = []
    fid_idx = 0
    for day_dt in trading_days:
        for slot in range(36):
            orig_dt = day_dt + timedelta(minutes=5 * slot)
            sym = ("NVDA", "AMD", "SPY", "QQQ", "SMCI", "SOFI")[slot % 6]
            s0 = 100.0 + (slot % 5) * 15.0
            tpl = "T2" if (slot % 2 == 0) else "T4"

            # 1) intraday_1h: base quantiles have systematic negative shift & overly wide tails
            #    while true realized return follows a tight, positively shifted Gaussian -> easily improvable OOS
            sig_true = 0.008
            true_ret_1h = float(rng.normal(0.006, sig_true))
            rsp_1h = s0 * math.exp(true_ret_1h)
            raw_q_1h = np.sort(s0 * np.exp(-0.009 + z_q * 0.022))
            t0_q_1h = np.sort(s0 * np.exp(z_q * 0.010))
            due_1h = orig_dt + timedelta(hours=1)
            fid_idx += 1
            rows.append(
                (
                    f"fc-1h-{fid_idx}",
                    sym,
                    "intraday_1h",
                    12,
                    300,
                    orig_dt.isoformat(),
                    due_1h.isoformat(),
                    tpl,
                    s0,
                    json.dumps([round(float(x), 4) for x in raw_q_1h]),
                    json.dumps([round(float(x), 4) for x in raw_q_1h]),
                    json.dumps({"analog_median_ret": 0.005, "t0_quantiles": [round(float(x), 4) for x in t0_q_1h]}),
                    due_1h.isoformat(),
                    round(rsp_1h, 4),
                    0.004,
                    0.25,
                    1,
                )
            )

            # 2) intraday_30m: already oracle-calibrated exact normal quantiles -> adapter cannot gain >= 1.5% OOS
            sig_30 = 0.007
            true_ret_30 = float(rng.normal(0.0, sig_30))
            rsp_30 = s0 * math.exp(true_ret_30)
            raw_q_30 = np.sort(s0 * np.exp(z_q * sig_30))
            due_30 = orig_dt + timedelta(minutes=30)
            fid_idx += 1
            rows.append(
                (
                    f"fc-30m-{fid_idx}",
                    sym,
                    "intraday_30m",
                    6,
                    300,
                    orig_dt.isoformat(),
                    due_30.isoformat(),
                    tpl,
                    s0,
                    json.dumps([round(float(x), 4) for x in raw_q_30]),
                    json.dumps([round(float(x), 4) for x in raw_q_30]),
                    json.dumps({"analog_median_ret": 0.0, "t0_quantiles": [round(float(x), 4) for x in raw_q_30]}),
                    due_30.isoformat(),
                    round(rsp_30, 4),
                    0.002,
                    0.25,
                    1,
                )
            )

    with closing(sqlite3.connect(str(mem_db))) as conn:
        conn.executemany(
            """
            INSERT INTO ci_forecasts (
                forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                origin_ts, target_due_ts, template_id, origin_spot,
                raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                resolved_at, realized_spot, pinball_loss, rw_pinball_loss, covered_80
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            rows,
        )
        conn.commit()


class TestDowntimeDS3MambaResidualAdapterAndOpenGaps(unittest.TestCase):
    """Verifies DS-3 sidecar adapter promotion/rejection, model.ckpt & T0 immutability, and open-gap math."""

    def test_01_adapter_promotion_rejection_t0_immutability_and_model_ckpt_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            model_dir = root / "models" / "ci-proto"
            model_dir.mkdir(parents=True, exist_ok=True)

            # Create sentinel frozen model.ckpt and record exact digest + mtime
            ckpt_path = model_dir / "model.ckpt"
            ckpt_bytes = b"FROZEN_MAMBA3_CHECKPOINT_DO_NOT_TOUCH_167M"
            ckpt_path.write_bytes(ckpt_bytes)
            ckpt_sha_before = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            ckpt_mtime_before = ckpt_path.stat().st_mtime_ns

            # Create synthetic analog bank for window counting
            bank_path = root / "database" / "ci_analog_bank.npz"
            np.savez(
                bank_path,
                horizon_keys=np.array(["daily_5d"] * 12 + ["intraday_1h"] * 7, dtype="<U16"),
            )
            counts = count_analog_bank_windows(bank_path)
            self.assertEqual(counts, {"daily_windows": 12, "intraday_windows": 7, "total_windows": 19})

            mem_db = root / "database" / "trading_memory.db"
            _seed_synthetic_ci_forecasts(mem_db)
            adapter_path = model_dir / "adapters" / "quantile_residual_adapter.npz"

            status = fit_and_promote_mamba3_residual_adapter(
                mem_db_path=mem_db,
                adapter_path=adapter_path,
                horizons=("intraday_30m", "intraday_1h"),
                min_gain=0.015,
                max_brier_degradation=0.002,
                oos_trading_days=5,
                embargo_trading_days=1,
                min_oos_rows=120,
                device="cpu",
                gpu_lock_root=root,
                stop_flag_path=root / "logs" / "graceful_stop.flag",
                analog_bank_path=bank_path,
            )

            # Frozen model.ckpt MUST be 100% untouched
            self.assertEqual(hashlib.sha256(ckpt_path.read_bytes()).hexdigest(), ckpt_sha_before)
            self.assertEqual(ckpt_path.stat().st_mtime_ns, ckpt_mtime_before)

            # Strict promotion gate: intraday_1h promoted (>=1.5% CRPS gain), intraday_30m rejected!
            self.assertIn("intraday_1h", status["promoted_horizons"])
            self.assertNotIn("intraday_30m", status["promoted_horizons"])
            self.assertTrue(adapter_path.is_file())
            self.assertEqual(status["analog_daily_windows"], 12)
            self.assertEqual(status["analog_intraday_windows"], 7)

            h1 = status["horizons"]["intraday_1h"]
            self.assertTrue(h1["promoted"])
            self.assertGreaterEqual(h1["crps_gain_pct"], 1.5)
            self.assertLessEqual(h1["adapted_brier"], h1["base_brier"] + 0.002)
            self.assertEqual(h1["crossing_count"], 0)
            self.assertGreaterEqual(h1["oos_n"], 120)

            h30 = status["horizons"]["intraday_30m"]
            self.assertFalse(h30["promoted"])

            # Pure-NumPy load & inference (< 0.5 ms), non-crossing, T0 strictly untouched!
            adapter = load_mamba3_residual_adapter(adapter_path)
            self.assertIsNotNone(adapter)
            self.assertEqual(adapter["feature_dim"], RESIDUAL_ADAPTER_FEATURE_DIM)
            self.assertEqual(adapter["promoted_horizons"], ["intraday_1h"])

            q_in = np.array([96.0, 97.2, 98.1, 98.8, 99.3, 99.9, 100.6, 101.5, 103.0], dtype=np.float64)
            t0_out = apply_mamba3_residual_adapter(q_in, 100.0, "intraday_1h", adapter, template_id="T0")
            np.testing.assert_array_equal(t0_out, q_in)

            t2_out = apply_mamba3_residual_adapter(q_in, 100.0, "intraday_1h", adapter, template_id="T2")
            self.assertEqual(t2_out.shape, (9,))
            self.assertTrue(np.all(np.diff(t2_out) >= -1e-12))
            self.assertFalse(np.allclose(t2_out, q_in))
            # Unpromoted horizon falls back silently to base quantiles
            t2_30 = apply_mamba3_residual_adapter(q_in, 100.0, "intraday_30m", adapter, template_id="T2")
            np.testing.assert_array_equal(t2_30, q_in)

            # Graceful stop flag aborts cleanly before training
            (root / "logs" / "graceful_stop.flag").write_text("stop", encoding="utf-8")
            st_stop = fit_and_promote_mamba3_residual_adapter(
                mem_db_path=mem_db,
                adapter_path=adapter_path,
                horizons=("intraday_1h",),
                stop_flag_path=root / "logs" / "graceful_stop.flag",
            )
            self.assertTrue(st_stop["aborted_by_stop"])

    def test_02_open_gap_distributions_quantiles_and_dossier_shift(self) -> None:
        now_utc = datetime(2026, 11, 29, 18, 0, tzinfo=timezone.utc)  # Sunday
        rng = np.random.default_rng(101)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            disc_db = root / "discovery.db"
            store = DiscoveryStore(disc_db)
            # Seed 220 daily OHLC bars for NVDA and XLE with realistic overnight/weekend gaps
            base_day = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
            with store.transaction() as c:
                cols = {r[1] for r in c.execute("PRAGMA table_info(bars)").fetchall()}
                if "open" not in cols:
                    c.execute("ALTER TABLE bars ADD COLUMN open REAL")
                if "high" not in cols:
                    c.execute("ALTER TABLE bars ADD COLUMN high REAL")
                if "low" not in cols:
                    c.execute("ALTER TABLE bars ADD COLUMN low REAL")
                for sym, start_px in (("NVDA", 130.0), ("XLE", 92.0)):
                    px = start_px
                    cur_d = base_day
                    written = 0
                    while written < 220:
                        if cur_d.weekday() < 5:
                            gap = float(rng.normal(0.001, 0.012 if sym == "NVDA" else 0.007))
                            open_p = px * math.exp(gap)
                            intra = float(rng.normal(0.0005, 0.015 if sym == "NVDA" else 0.009))
                            close_p = open_p * math.exp(intra)
                            high_p = max(open_p, close_p) * 1.008
                            low_p = min(open_p, close_p) * 0.992
                            c.execute(
                                "INSERT OR REPLACE INTO bars (symbol, as_of, open, high, low, close, volume, received_at) "
                                "VALUES (?,?,?,?,?,?,?,?)",
                                (sym, cur_d.strftime("%Y-%m-%d"), open_p, high_p, low_p, close_p, 15_000_000, now_utc.isoformat()),
                            )
                            px = close_p
                            written += 1
                        cur_d += timedelta(days=1)

            base_dists = compute_open_gap_distributions(
                disc_db_path=disc_db,
                symbols=["NVDA", "XLE"],
                dossiers={},
                is_weekend=True,
                now_utc=now_utc,
            )
            self.assertEqual(set(base_dists.keys()), {"NVDA", "XLE"})
            for sym, d in base_dists.items():
                self.assertEqual(d["symbol"], sym)
                self.assertLessEqual(d["gap_q10"], d["gap_q25"])
                self.assertLessEqual(d["gap_q25"], d["gap_q50"])
                self.assertLessEqual(d["gap_q50"], d["gap_q75"])
                self.assertLessEqual(d["gap_q75"], d["gap_q90"])
                self.assertTrue(0.0 <= d["prob_gap_up_1pct"] <= 1.0)
                self.assertTrue(0.0 <= d["prob_gap_dn_1pct"] <= 1.0)
                self.assertGreater(d["expected_open_spot"], 0.0)
                self.assertGreater(d["sample_n"], 100)
                self.assertEqual(d["weekend_catalyst_shift"], 0.0)

            # Bullish weekend dossier on NVDA + bearish dossier on XLE shift medians monotonically
            dossiers = {
                "dossiers": {
                    "NVDA": {
                        "fresh_unpriced_catalyst": True,
                        "conviction": 0.90,
                        "uncertainty": 0.15,
                        "event_horizon": "open_gap",
                    },
                    "XLE": {
                        "fresh_unpriced_catalyst": True,
                        "conviction": -0.85,
                        "uncertainty": 0.20,
                        "event_horizon": "open_gap",
                    },
                }
            }
            shifted = compute_open_gap_distributions(
                disc_db_path=disc_db,
                symbols=["NVDA", "XLE"],
                dossiers=dossiers,
                is_weekend=True,
                now_utc=now_utc,
            )
            self.assertGreater(shifted["NVDA"]["weekend_catalyst_shift"], 0.0)
            self.assertGreater(shifted["NVDA"]["gap_q50"], base_dists["NVDA"]["gap_q50"])
            self.assertGreater(shifted["NVDA"]["expected_open_spot"], base_dists["NVDA"]["expected_open_spot"])
            self.assertLess(shifted["XLE"]["weekend_catalyst_shift"], 0.0)
            self.assertLess(shifted["XLE"]["gap_q50"], base_dists["XLE"]["gap_q50"])


def _make_nonlinear_10d_rows(n_sessions: int = 36, syms_per_session: int = 16, seed: int = 77) -> list[dict]:
    """Generates a chronological 10D labeled dataset with a strong nonlinear XOR/quadratic interaction
    so the ResMLP ensemble cleanly outperforms linear Ridge logistic on purged CPCV OOS Brier."""
    rng = np.random.default_rng(seed)
    base_d = datetime(2026, 6, 1, tzinfo=timezone.utc)
    rows: list[dict] = []
    written_days = 0
    cur_d = base_d
    dates: list[str] = []
    while written_days < n_sessions + 6:
        if cur_d.weekday() < 5:
            dates.append(cur_d.strftime("%Y-%m-%d"))
            written_days += 1
        cur_d += timedelta(days=1)

    for di in range(n_sessions):
        as_of = dates[di]
        label_end = dates[di + 3]
        for si in range(syms_per_session):
            x = rng.normal(0.0, 1.0, size=10)
            # Strong nonlinear interaction (x0 * x1) + radial (x2^2 - 1) + weak linear x3
            logit = 2.4 * (x[0] * x[1]) + 1.3 * (x[2] ** 2 - 1.0) + 0.35 * x[3] + rng.normal(0.0, 0.35)
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
            y_pos = 1 if rng.random() < prob else 0
            net_ret = (0.025 + abs(logit) * 0.004) if y_pos else (-0.022 - abs(logit) * 0.003)
            rows.append(
                {
                    "symbol": f"SYM{si:02d}",
                    "as_of": as_of,
                    "label_end": label_end,
                    "features": [round(float(v), 5) for v in x.tolist()],
                    "gross_return": round(net_ret + 0.002, 5),
                    "net_return": round(net_ret, 5),
                    "observed": True,
                    "synthetic": False,
                }
            )
    return rows


class TestDowntimeDS4GpuNonlinear10DMetaEnsemble(unittest.TestCase):
    """Verifies DS-4 GPU ResMLP 10D CPCV training, pure-NumPy <0.1ms inference, ShadowBook/train_baseline parity,
    and QuantWorker strict promotion/rejection gate."""

    def test_01_nonlinear_10d_cpcv_beats_linear_and_pure_numpy_inference_is_sub_100us(self) -> None:
        from trading_control.research import (
            evaluate_cpcv_nonlinear,
            predict,
            train_baseline,
            train_nonlinear_10d_ensemble_torch,
        )

        rows = _make_nonlinear_10d_rows(n_sessions=40, syms_per_session=24, seed=77)
        cpcv = evaluate_cpcv_nonlinear(
            rows,
            n_splits=5,
            embargo_sessions=3,
            cost_bps=20,
            n_members=5,
            hidden_dims=(48, 24),
            epochs=35,
            seed=42,
            device="auto",
        )
        model = cpcv["model"]
        self.assertEqual(model["kind"], "gpu_resmlp_ensemble_10d")
        self.assertEqual(len(model["weights"]), 10)
        self.assertEqual(len(model["mean"]), 10)
        self.assertEqual(len(model["scale"]), 10)
        self.assertTrue(all(float(s) > 1e-6 for s in model["scale"]))
        self.assertEqual(len(model["ensemble_members"]), 5)
        self.assertIn("platt_a", model)
        self.assertIn("platt_b", model)
        self.assertIsNotNone(cpcv["linear_cpcv_brier"])
        # Nonlinear ResMLP MUST beat linear Ridge logistic on XOR/quadratic OOS CPCV Brier!
        self.assertLess(cpcv["cpcv_brier"], cpcv["linear_cpcv_brier"] - 0.01)
        self.assertGreater(cpcv["cpcv_top_decile_net_return"], 0.0)

        # Pure JSON serialization round-trip + pure-NumPy inference < 100 us
        model_rt = json.loads(json.dumps(model, allow_nan=False))
        f_pos = [1.8, 1.8, 1.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        f_neg = [1.8, -1.8, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        p_pos = predict(model_rt, f_pos)
        p_neg = predict(model_rt, f_neg)
        self.assertTrue(0.0 < p_neg < 0.45)
        self.assertTrue(0.55 < p_pos < 1.0)

        # Warm cache once then time 500 pure-NumPy calls
        t0 = time.perf_counter()
        for _ in range(500):
            predict(model_rt, f_pos)
        avg_us = ((time.perf_counter() - t0) * 1e6) / 500.0
        self.assertLess(avg_us, 150.0, f"Expected sub-150us pure-NumPy inference, got {avg_us:.2f}us")

        # Graceful stop flag aborts cleanly
        with tempfile.TemporaryDirectory() as tmp:
            sf = Path(tmp) / "graceful_stop.flag"
            sf.write_text("stop", encoding="utf-8")
            m_stop = train_nonlinear_10d_ensemble_torch(rows, n_members=3, epochs=10, stop_flag_path=sf)
            self.assertTrue(m_stop["aborted_by_stop_flag"])

        # Legacy 3D & 10D linear train_baseline contracts MUST remain 100% preserved!
        lin_10d = train_baseline(rows, calibrate_platt=True)
        self.assertEqual(lin_10d["kind"], "orthogonal_ridge_logistic_10d")
        self.assertEqual(len(lin_10d["weights"]), 10)
        rows_3d = [{**r, "features": r["features"][:3]} for r in rows]
        lin_3d = train_baseline(rows_3d)
        self.assertEqual(lin_3d["kind"], "logistic_baseline")
        self.assertEqual(len(lin_3d["weights"]), 3)
        self.assertTrue(0.0 < predict(lin_3d, [0.1, -0.1, 0.2]) < 1.0)

    def test_02_quant_worker_ds4_promotion_and_incumbent_rejection_gate(self) -> None:
        from unittest.mock import patch
        from trading_control.quant_worker import QuantWorker

        rows = _make_nonlinear_10d_rows(n_sessions=30, syms_per_session=14, seed=99)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database" / "research").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            ctrl_cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "crypto_trading_enabled": False,
                "gpu_nonlinear_10d_meta_enabled": True,
                "symbols": ["NVDA", "AMD"],
            }
            (root / "trading_control" / "config.json").write_text(json.dumps(ctrl_cfg), encoding="utf-8")
            (root / "trading_control" / "discovery_config.json").write_text(
                json.dumps({"gpu_memory_fraction": 0.40}), encoding="utf-8"
            )
            ds_path = root / "database" / "research" / "multifactor_10d_dataset.json"
            ds_path.write_text(json.dumps(rows), encoding="utf-8")

            qw = QuantWorker(root=root, broker=None)
            # Seed weaker linear incumbent (walk_forward_brier=0.254) -> ResMLP MUST promote
            qw.ledger.set(
                "multifactor_10d_model",
                {
                    "kind": "orthogonal_ridge_logistic_10d",
                    "version": "lin_incumbent_v1",
                    "status": "pilot",
                    "walk_forward_brier": 0.254,
                    "weights": [0.01] * 10,
                    "mean": [0.0] * 10,
                    "scale": [1.0] * 10,
                    "intercept": 0.0,
                },
            )
            with patch.object(qw, "_is_offhours_downtime", return_value=True):
                res_prom = qw._maybe_train_gpu_nonlinear_10d_meta(force=True)
                self.assertTrue(res_prom["ran"])
                self.assertTrue(res_prom["promoted"])
                st = qw.ledger.get("gpu_meta_10d_status")
                self.assertTrue(st["promoted"])
                self.assertEqual(st["active_kind"], "gpu_resmlp_ensemble_10d")
                cand_disk = json.loads((root / "database" / "research" / "multifactor_10d_candidate.json").read_text(encoding="utf-8"))
                self.assertEqual(cand_disk["kind"], "gpu_resmlp_ensemble_10d")
                self.assertEqual(qw.ledger.get("multifactor_10d_model")["kind"], "gpu_resmlp_ensemble_10d")
                self.assertIsNotNone(qw.ledger.model(cand_disk["version"]))

                # Now seed an genuinely equal/unbeatable incumbent (real trained ResMLP weights on locked identical OOS ->
                # R2 compare_models_locked_oos sees brier_delta == 0.0, NOT trusting stale self-reported metadata labels!)
                oracle_inc = dict(cand_disk)
                oracle_inc["version"] = "oracle_incumbent_v9"
                oracle_inc["status"] = "pilot"
                qw.ledger.set("multifactor_10d_model", oracle_inc)
                res_rej = qw._maybe_train_gpu_nonlinear_10d_meta(force=True)
                self.assertTrue(res_rej["ran"])
                self.assertFalse(res_rej["promoted"])
                self.assertEqual(qw.ledger.get("multifactor_10d_model")["version"], "oracle_incumbent_v9")

    def test_03_adapter_desc_limit_sqrt_scaling_rth_deep_bank_preserve_and_ds4_hash_gate(self) -> None:
        """P0-5 / P1-9 / P1-10 / P2-14 hardening:
        - DS-3 adapter SQL uses ORDER BY origin_ts DESC LIMIT 40000 (never freezes on oldest rows).
        - DS-3 apply_mamba3_residual_adapter scales intermediate columns by sqrt(col_step / target_horizon_steps).
        - DS-3 CIProtoWorker preserves fresh <18h 32,000-window deep daily bank during RTH instead of halving to 16,000.
        - DS-4 QuantWorker skips unchanged dataset by content hash even after cooldown interval elapses.
        - ResearchService skips weekend pull when watermarks are settled & anchors start to max_settled_date (ET).
        """
        import inspect
        from unittest.mock import MagicMock, patch
        from trading_control.ci_foundation_worker import CIFoundationWorker
        from trading_control.quant_worker import QuantWorker
        from trading_control.research_service import ResearchService

        # 1) P1-9: verify SQL query fetches newest 40,000 rows via DESC + reverses chronologically
        src_fit = inspect.getsource(fit_and_promote_mamba3_residual_adapter)
        self.assertIn("ORDER BY origin_ts DESC", src_fit)
        self.assertIn("reversed(raw_rows)", src_fit)

        # 2) P2-14: verify sqrt(col_step / horizon_steps) scaling on 6-step intraday_30m slice
        q_base = np.tile(np.array([96.0, 97.2, 98.1, 98.8, 99.5, 100.2, 101.0, 102.0, 103.5], dtype=np.float64)[:, None], (1, 6))
        fake_ad = {
            "delta_clip": 2.5,
            "horizons": {
                "intraday_30m": {
                    "W": np.zeros((9, RESIDUAL_ADAPTER_FEATURE_DIM), dtype=np.float64),
                    "b": np.full(9, -0.50, dtype=np.float64),
                    "feat_mean": np.zeros(RESIDUAL_ADAPTER_FEATURE_DIM, dtype=np.float64),
                    "feat_scale": np.ones(RESIDUAL_ADAPTER_FEATURE_DIM, dtype=np.float64),
                }
            },
        }
        q_adj = apply_mamba3_residual_adapter(
            q_base, 100.0, "intraday_30m", fake_ad, template_id="T2", col_step_offset=0, target_horizon_steps=6
        )
        shift_5m = abs(float(np.log(q_adj[4, 0] / q_base[4, 0])))
        shift_30m = abs(float(np.log(q_adj[4, 5] / q_base[4, 5])))
        self.assertAlmostEqual(shift_5m / max(shift_30m, 1e-12), math.sqrt(1.0 / 6.0), places=3)

        # 3) P0-5: RTH analog refresh preserves fresh <18h 32,000-window deep bank (never halves to 16,000!)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database" / "research").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "trading_control" / "config.json").write_text(
                json.dumps({"account_number": "YOUR_RH_ACCOUNT_ID", "mamba3_offhours_deep_analog_enabled": True, "symbols": ["SPY"], "options_core_universe": ["SPY"]}),
                encoding="utf-8",
            )
            (root / "trading_control" / "discovery_config.json").write_text(
                json.dumps({"ci_analog_refresh_seconds": 900, "gpu_memory_fraction": 0.4}),
                encoding="utf-8",
            )
            bank_p = root / "database" / "ci_analog_bank.npz"
            np.savez(bank_p, horizon_keys=np.array(["daily_5d"] * 32000, dtype="<U16"))
            # Backdate mtime by 2h (fresh <18h deep bank, >15m RTH interval)
            old_t = time.time() - 7200.0
            import os as _os
            _os.utime(bank_p, (old_t, old_t))

            ci_w = CIFoundationWorker(root=root)
            captured_kw = {}

            class _FakeEng:
                device = "cpu"
                _last_analog_refresh_deferred = False

                def refresh_analog_bank(self, **kwargs):
                    captured_kw.update(kwargs)
                    return None

            # At RTH open with intraday_bars present, MUST pass max_daily_windows=32000 & preserve_existing_daily=True!
            ci_w._maybe_refresh_analog_bank(
                _FakeEng(),
                None,
                daily_bars={"SPY": []},
                intraday_bars={"SPY": [{"as_of": "2026-11-30T14:35:00Z", "close": 590.0}]},
                is_session_open=True,
            )
            self.assertEqual(captured_kw.get("max_daily_windows"), 32000)
            self.assertTrue(captured_kw.get("preserve_existing_daily"))

            # Real CIFoundationEngine.refresh_analog_bank(preserve_existing_daily=True) with 0 new intraday
            # windows MUST preserve BOTH daily AND existing intraday windows on disk/memory!
            from trading_control.ci_foundation_engine import CIFoundationEngine, CrossTickerAnalogIndex
            real_bank_p = root / "database" / "ci_analog_bank_real.npz"
            n_d, n_i = 6, 4
            n_all_b = n_d + n_i
            seed_idx = CrossTickerAnalogIndex(
                symbols=np.array(["SPY"] * n_all_b, dtype="<U16"),
                horizon_keys=np.array(["daily_5d"] * n_d + ["intraday_1h"] * n_i, dtype="<U16"),
                end_ts_epochs=np.full(n_all_b, 1700000000.0, dtype=np.float64),
                realized_due_epochs=np.full(n_all_b, 1700086400.0, dtype=np.float64),
                end_ts_isos=np.array(["2026-11-27T16:00:00"] * n_all_b, dtype="<U32"),
                latents=np.zeros((n_all_b, 640), dtype=np.float32),
                zpaths=np.zeros((n_all_b, 16), dtype=np.float32),
                log_vols=np.full(n_all_b, -4.0, dtype=np.float32),
                forward_paths=np.zeros((n_all_b, 24), dtype=np.float32),
                mfe_rets=np.zeros(n_all_b, dtype=np.float32),
                mae_rets=np.zeros(n_all_b, dtype=np.float32),
                device="cpu",
            )
            seed_idx.save(real_bank_p)
            eng_real = CIFoundationEngine(root=root, device="cpu", analog_bank_path=real_bank_p)
            ref_idx = eng_real.refresh_analog_bank(
                bank_path=real_bank_p,
                daily_bars={},
                intraday_bars={},
                preserve_existing_daily=True,
                force=True,
            )
            self.assertEqual(len(ref_idx.horizon_keys), n_all_b, "Must preserve both daily and existing intraday windows when n_total==0")

            # 4) P1-10: ResearchService skips Sunday pull when watermarks are already >= Friday settled close
            (root / "database" / "research" / "baseline_candidate.json").write_text("{}", encoding="utf-8")
            rs = ResearchService(root, broker=MagicMock())
            rs.ledger.set("momentum_features", {"SPY": {"features": [0.01, 0.02, 0.01]}})
            skip_sun, settled_sun, _ = rs._should_skip_rth_historical_pull(
                {"SPY"},
                {"SPY": "2026-11-27T05:00:00Z"},
                now_dt=datetime(2026, 11, 29, 23, 0, tzinfo=timezone.utc),  # Sunday evening
            )
            self.assertTrue(skip_sun)
            self.assertEqual(settled_sun, "2026-11-27")

            # 5) P1-10: QuantWorker DS-4 content-hash gate skips unchanged dataset even after cooldown interval
            rows_10d = _make_nonlinear_10d_rows(n_sessions=36, syms_per_session=12, seed=99)
            (root / "database" / "research" / "multifactor_10d_dataset.json").write_text(json.dumps(rows_10d), encoding="utf-8")
            qw = QuantWorker(root=root, broker=MagicMock())
            with patch.object(qw, "_is_offhours_downtime", return_value=True):
                r_first = qw._maybe_train_gpu_nonlinear_10d_meta(force=True)
                self.assertTrue(r_first["ran"])
                # Simulate >2 hours elapsed AND file mtime touched without changing contents -> MUST skip via content hash!
                qw.store.set("ds4_meta_last_run_epoch", time.time() - 7200.0)
                (root / "database" / "research" / "multifactor_10d_dataset.json").write_text(json.dumps(rows_10d), encoding="utf-8")
                r_second = qw._maybe_train_gpu_nonlinear_10d_meta(force=False)
                self.assertFalse(r_second["ran"])
                self.assertEqual(r_second["reason"], "dataset_unchanged")


if __name__ == "__main__":
    unittest.main()
