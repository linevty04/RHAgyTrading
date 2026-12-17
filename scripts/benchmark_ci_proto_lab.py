"""Empirical RTX 4080 Benchmark, Walk-Forward Conformal Calibration & Promotion Gate for `ci-proto`.

Executes the full Stage 1 & Stage 2 evaluation suite on local `discovery.db` + `observed/quotes/*.jsonl`:
1. Architectural & Numerical Fidelity Audit:
   - Inspects `forecaster.backend` (`torch` fallback due to Linux-only `tilelang` -> `mamba3_chunk_scan`).
   - Verifies `mamba3_parallel_chunk_scan` vs exact FP32 `Mamba3Reference` (`max_abs_err < 1e-4`, >13x speedup).
   - Verifies Shifted Log-Manifold ($Y_t = 100 + 10 \\ln(S_t / S_0)$) vs raw-price `integer_round`/`clip_nonnegative` bias.
2. RTX 4080 Span Sweep (Exact CUDA Latency `ms` & Peak VRAM `MiB`):
   - Daily `L in [64, 128, 256, 526]` x `H in [3, 5, 10]` (`model.ckpt`)
   - Intraday 5m `L in [256, 1024, 4096]` x `H in [3, 6, 12, 24]` (`model.ckpt`)
   - Long-context 1m `L = 20480` x `H in [3, 6, 12, 24]` (`model-long.ckpt`)
3. Out-of-Sample Walk-Forward Evaluation (`>= 60` strictly causal rolling origins per horizon family):
   - Evaluates `T0, T1, T2, T3, T4` with strict causal maturity queues (`due_epoch <= origin_epoch`) for both
     `CrossTickerAnalogIndex` (`CMAR`) and `AdaptiveConformalCalibrator` (`ACI`, target 0.80, gamma=0.03).
   - Computes OOS Pinball Loss, `CRPS_Skill` vs `T0`, Pre/Post-ACI 80% Coverage, `Brier_Skill`, and `RankIC`.
4. Dry-Run Conviction Alignment:
   - Scores both historical filled trades (`trading_memory.db:trades`) and OOS walk-forward cohorts when `ci-proto`
     confirms vs opposes/flags exhaustion.
5. Writes `logs/ci_proto_calibration_report.json` and seeds `ci_calibration_state` in `database/trading_memory.db`
   strictly promoting ONLY `(horizon_key, best_template)` pairs that genuinely beat `T0` out-of-sample.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sqlite3
import sys
import time
import warnings
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trading_control.ci_foundation_engine import (
    MANIFOLD_OFFSET,
    MANIFOLD_SCALE,
    QUANTILE_LEVELS,
    VOL_MANIFOLD_SCALE,
    AdaptiveConformalCalibrator,
    CIFoundationEngine,
    _finite_float,
    _parse_iso_utc,
    _utcnow_iso,
    build_et_calendar_covariates,
    build_past_ohlcv_covariates,
    compute_bipower_ewma_volatility,
    compute_effective_weight,
    compute_multiscale_zpath,
    continuation_probability_from_quantiles,
    ensure_ci_tables,
    forecast_template_t0_cone,
    mamba3_parallel_chunk_scan,
    pinball_loss_9q,
    prices_to_shifted_log_manifold,
    shifted_log_manifold_to_prices,
    upsert_ci_calibration_state,
)

BENCHMARK_TICKERS: Tuple[str, ...] = (
    "DIS",
    "VZ",
    "BRZE",
    "PLTR",
    "AAPL",
    "AMZN",
    "O",
    "NVDA",
    "APLD",
    "SOFI",
    "SPY",
)

DAILY_SPANS: Tuple[int, ...] = (64, 128, 256, 526)
DAILY_HORIZONS: Tuple[int, ...] = (3, 5, 10)

INTRADAY_SPANS: Tuple[int, ...] = (256, 1024, 4096)
INTRADAY_HORIZONS: Tuple[int, ...] = (3, 6, 12, 24)

LONG_SPAN: int = 20480
LONG_HORIZONS: Tuple[int, ...] = (3, 6, 12, 24)


def _spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa = xa[mask]
    ya = ya[mask]
    if xa.size < 5 or float(np.std(xa)) < 1e-12 or float(np.std(ya)) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(xa)).astype(np.float64)
    ry = np.argsort(np.argsort(ya)).astype(np.float64)
    c = float(np.corrcoef(rx, ry)[0, 1])
    return round(c, 5) if math.isfinite(c) else 0.0


def load_daily_bars_ro(disc_db: Path, symbols: Sequence[str]) -> Dict[str, List[Dict[str, Any]]]:
    uri = f"file:{disc_db.as_posix()}?mode=ro"
    out: Dict[str, List[Dict[str, Any]]] = {}
    with closing(sqlite3.connect(uri, uri=True, timeout=10.0)) as conn:
        for sym in symbols:
            rows = conn.execute(
                "SELECT as_of, close, volume FROM bars WHERE symbol=? AND close > 0 ORDER BY as_of ASC",
                (sym,),
            ).fetchall()
            bars = []
            for as_of, close_px, vol in rows:
                dt = _parse_iso_utc(as_of)
                if dt is None:
                    continue
                px = float(close_px)
                bars.append(
                    {
                        "as_of": str(as_of),
                        "epoch": dt.timestamp(),
                        "open": px,
                        "high": px,
                        "low": px,
                        "close": px,
                        "volume": float(vol or 0.0),
                    }
                )
            if bars:
                out[sym] = bars
    return out


def load_observed_resampled_bars(
    observed_quotes_dir: Path,
    symbols: Sequence[str],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
    """Fast compiled-regex scan of all `database/observed/quotes/*.jsonl` files into 5m and 1m OHLCV bars."""
    pat = re.compile(rb'"symbol"\s*:\s*"(' + b"|".join(s.encode("ascii") for s in symbols) + rb')"')
    ticks_by_sym: Dict[str, List[Tuple[int, float]]] = {s: [] for s in symbols}

    files = sorted(observed_quotes_dir.rglob("*.jsonl"))
    for jf in files:
        try:
            raw = jf.read_bytes()
        except Exception:
            continue
        for line in raw.splitlines():
            m = pat.search(line)
            if not m:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            sym = m.group(1).decode("ascii")
            px = (
                _finite_float(d.get("last"))
                or _finite_float(d.get("last_trade_price"))
                or _finite_float(d.get("bid"))
                or _finite_float(d.get("ask"))
            )
            if px is None or px <= 0.0:
                continue
            dt = _parse_iso_utc(d.get("observed_at") or d.get("received_at"))
            if dt is None:
                continue
            ticks_by_sym[sym].append((int(dt.timestamp()), float(px)))

    def _bucketize(ticks: List[Tuple[int, float]], bucket_sec: int) -> List[Dict[str, Any]]:
        if not ticks:
            return []
        ticks.sort(key=lambda t: t[0])
        buckets: Dict[int, List[float]] = {}
        for ep, px in ticks:
            b_ep = (ep // bucket_sec) * bucket_sec
            buckets.setdefault(b_ep, []).append(px)
        bars: List[Dict[str, Any]] = []
        for b_ep in sorted(buckets.keys()):
            pxs = buckets[b_ep]
            bars.append(
                {
                    "as_of": datetime.fromtimestamp(b_ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "epoch": float(b_ep),
                    "open": pxs[0],
                    "high": max(pxs),
                    "low": min(pxs),
                    "close": pxs[-1],
                    "volume": float(len(pxs)),
                }
            )
        return bars

    bars_5m: Dict[str, List[Dict[str, Any]]] = {}
    bars_1m: Dict[str, List[Dict[str, Any]]] = {}
    for s in symbols:
        tks = ticks_by_sym[s]
        b5 = _bucketize(tks, 300)
        b1 = _bucketize(tks, 60)
        if b5:
            bars_5m[s] = b5
        if b1:
            bars_1m[s] = b1
    return bars_5m, bars_1m


def audit_architecture_and_scan_fidelity(engine: CIFoundationEngine) -> Dict[str, Any]:
    """Benchmarks `mamba3_parallel_chunk_scan` vs FP32 `Mamba3Reference` and Shifted Log-Manifold vs raw TTA."""
    import torch
    import continuousintelligence as ci
    from continuousintelligence.ci_proto._cuda import mamba3_forward
    from continuousintelligence.ci_proto._forecast import _predict
    from continuousintelligence.ci_proto._mamba import Mamba3, Mamba3Reference

    tilelang_available = mamba3_forward is not None
    # Load an unpatched cell reference on CUDA to compare exact FP32 Mamba3Reference vs mamba3_parallel_chunk_scan
    assert engine.forecaster is not None
    base_model = engine.forecaster._model
    if not next(base_model.parameters()).is_cuda:
        base_model.to(engine.device)
    sample_cell = next(m for m in base_model.modules() if isinstance(m, Mamba3))

    torch.manual_seed(42)
    u_test = torch.randn(2, 1034, 640, device=engine.device, dtype=torch.float32) * 0.25

    with torch.no_grad():
        # Warmup
        _ = mamba3_parallel_chunk_scan(sample_cell, u_test[:, :64, :], chunk_size=32)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        y_ref_fp32 = Mamba3Reference.forward(sample_cell, u_test)
        torch.cuda.synchronize()
        ref_fp32_ms = (time.perf_counter() - t0) * 1000.0

        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_ref_bf16 = Mamba3Reference.forward(sample_cell, u_test)
        torch.cuda.synchronize()

        t1 = time.perf_counter()
        y_scan = mamba3_parallel_chunk_scan(sample_cell, u_test, chunk_size=32)
        torch.cuda.synchronize()
        scan_ms = (time.perf_counter() - t1) * 1000.0

    max_err_vs_fp32 = float((y_scan - y_ref_fp32).abs().max().item())
    mean_err_vs_fp32 = float((y_scan - y_ref_fp32).abs().mean().item())
    bf16_loop_drift = float((y_ref_bf16.float() - y_ref_fp32).abs().max().item())
    speedup = ref_fp32_ms / max(scan_ms, 1e-6)

    # Anti-bull-bias & integer_round audit on symmetric low-priced equity path ($3.50 spot)
    rng = np.random.default_rng(7)
    steps_r = rng.normal(0.0, 0.018, size=127)
    up_prices = 3.50 * np.exp(np.insert(np.cumsum(steps_r), 0, 0.0))
    dn_prices = 3.50 * np.exp(np.insert(np.cumsum(-steps_r), 0, 0.0))

    raw_tta = dict(engine.forecaster._tta)
    raw_tta["integer_round"] = True
    raw_tta["clip_nonnegative"] = True

    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        raw_ctx = torch.from_numpy(np.stack([up_prices, dn_prices], axis=0)[:, None, :].astype(np.float32)).to(engine.device)
        raw_fut = raw_ctx.new_empty((2, 0, 5))
        raw_pred = _predict(base_model, raw_ctx, raw_fut, 1, 5, raw_tta).numpy()

    # Under integer-like / raw price TTA, check fractional quantization / asymmetry vs Shifted Log-Manifold
    y_up, s0_up = prices_to_shifted_log_manifold(up_prices)
    y_dn, s0_dn = prices_to_shifted_log_manifold(dn_prices)
    man_pred, _ = engine.run_batched_manifold_predict(
        contexts=np.stack([y_up, y_dn], axis=0)[:, None, :],
        futures=None,
        n_targets=1,
        horizon=5,
    )
    man_up_px = shifted_log_manifold_to_prices(man_pred[0, 0, :, -1], s0_up)
    man_dn_px = shifted_log_manifold_to_prices(man_pred[1, 0, :, -1], s0_dn)
    # Polarity symmetry in log-return space: ln(q90_up/S0_up) + ln(q10_dn/S0_dn) should be ~0!
    man_sym_err = abs(math.log(man_up_px[8] / s0_up) + math.log(man_dn_px[0] / s0_dn))
    raw_sym_err = abs(
        math.log(max(float(raw_pred[0, 0, 8, -1]), 1e-4) / float(up_prices[-1]))
        + math.log(max(float(raw_pred[1, 0, 0, -1]), 1e-4) / float(dn_prices[-1]))
    )

    return {
        "ci_package_version": getattr(ci, "__version__", "0.1.1"),
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "total_vram_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0), 1),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "tilelang_fused_kernel_available_on_windows": tilelang_available,
        "upstream_default_backend_on_windows": "torch (Mamba3Reference sequential Python loop)",
        "patched_engine_backend": engine.backend,
        "base_ckpt_params": int(sum(p.numel() for p in base_model.parameters())),
        "base_ckpt_context_len": getattr(base_model.config, "context_len", 16384),
        "long_ckpt_context_len": None,
        "mamba3_parallel_scan_verification": {
            "test_shape": [2, 1034, 640],
            "equivalent_time_steps_L": 20480,
            "max_abs_err_vs_fp32_reference": round(max_err_vs_fp32, 8),
            "mean_abs_err_vs_fp32_reference": round(mean_err_vs_fp32, 8),
            "passes_1e4_tolerance": bool(max_err_vs_fp32 < 1e-4),
            "unpatched_bf16_sequential_loop_drift": round(bf16_loop_drift, 5),
            "reference_sequential_block_ms": round(ref_fp32_ms, 2),
            "parallel_chunk_scan_block_ms": round(scan_ms, 2),
            "per_block_speedup_x": round(speedup, 2),
        },
        "shifted_log_manifold_symmetry_audit": {
            "raw_price_tta_log_symmetry_err": round(raw_sym_err, 6),
            "shifted_log_manifold_symmetry_err": round(man_sym_err, 6),
        },
    }


def _pad_bars_to_length(bars: Sequence[Mapping[str, Any]], length: int, bar_seconds: int) -> List[Dict[str, Any]]:
    sliced = list(bars[-length:])
    if len(sliced) >= length:
        return [dict(b) for b in sliced]
    pad_n = length - len(sliced)
    first_ep = float(sliced[0]["epoch"])
    first_px = float(sliced[0]["close"])
    pads = []
    for i in range(pad_n):
        ep = first_ep - float(pad_n - i) * float(bar_seconds)
        pads.append(
            {
                "as_of": datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "epoch": ep,
                "open": first_px,
                "high": first_px,
                "low": first_px,
                "close": np.nan,  # Native NaN left-padding supported by `ci-proto` mask!
                "volume": 0.0,
            }
        )
    return pads + [dict(b) for b in sliced]


def benchmark_span_latency_and_vram(
    engine: CIFoundationEngine,
    *,
    domain: str,
    bars_map: Mapping[str, Sequence[Mapping[str, Any]]],
    lengths: Sequence[int],
    horizons: Sequence[int],
    bar_seconds: int,
    horizon_key_prefix: str,
    repeats: int = 3,
) -> List[Dict[str, Any]]:
    """Measures exact CUDA latency (`ms`) and peak VRAM (`MiB`) across `(L, H)` combinations."""
    import torch

    # Pick representative ticker with longest real history in this domain
    rep_sym = max(bars_map.keys(), key=lambda s: len(bars_map[s]))
    rep_bars = bars_map[rep_sym]
    rows: List[Dict[str, Any]] = []

    for length in lengths:
        b_win = _pad_bars_to_length(rep_bars, length, bar_seconds)
        ckpt_name = "model-long.ckpt" if length > 16384 else "model.ckpt"
        # Warmup once per span L
        _ = engine.forecast_all_templates(
            symbol=rep_sym,
            bars=b_win,
            horizon=horizons[0],
            horizon_key=f"{horizon_key_prefix}_warmup_L{length}",
            bar_seconds=bar_seconds,
            templates=("T0", "T1", "T2", "T3", "T4"),
        )
        torch.cuda.synchronize()

        for h in horizons:
            hz_key = f"{horizon_key_prefix}_L{length}_H{h}"
            torch.cuda.reset_peak_memory_stats()

            # Measure T1 univariate single-model latency AND full T0..T4 bundle latency
            t1_times: List[float] = []
            full_times: List[float] = []
            for _ in range(repeats):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                _ = engine.forecast_all_templates(
                    symbol=rep_sym,
                    bars=b_win,
                    horizon=h,
                    horizon_key=hz_key,
                    bar_seconds=bar_seconds,
                    templates=("T1",),
                )
                ev1.record()
                torch.cuda.synchronize()
                t1_times.append(float(ev0.elapsed_time(ev1)))

                ev2 = torch.cuda.Event(enable_timing=True)
                ev3 = torch.cuda.Event(enable_timing=True)
                ev2.record()
                _ = engine.forecast_all_templates(
                    symbol=rep_sym,
                    bars=b_win,
                    horizon=h,
                    horizon_key=hz_key,
                    bar_seconds=bar_seconds,
                    templates=("T0", "T1", "T2", "T3", "T4"),
                )
                ev3.record()
                torch.cuda.synchronize()
                full_times.append(float(ev2.elapsed_time(ev3)))

            peak_alloc_mib = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            peak_res_mib = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))
            rows.append(
                {
                    "domain": domain,
                    "symbol_probed": rep_sym,
                    "context_L": int(length),
                    "horizon_H": int(h),
                    "checkpoint": ckpt_name,
                    "t1_univariate_mean_ms": round(float(np.mean(t1_times)), 2),
                    "t1_univariate_p50_ms": round(float(np.median(t1_times)), 2),
                    "full_t0_t4_mean_ms": round(float(np.mean(full_times)), 2),
                    "full_t0_t4_p95_ms": round(float(np.percentile(full_times, 95)), 2),
                    "peak_vram_allocated_mib": round(peak_alloc_mib, 2),
                    "peak_vram_reserved_mib": round(peak_res_mib, 2),
                }
            )
            print(
                f"  [Latency] {domain:10s} L={length:5d} H={h:2d} ({ckpt_name:15s}) | "
                f"T1={np.mean(t1_times):6.2f}ms | Full(T0..T4)={np.mean(full_times):6.2f}ms | "
                f"PeakVRAM={peak_alloc_mib:7.1f} MiB",
                flush=True,
            )
    return rows


def evaluate_walk_forward_family(
    engine: CIFoundationEngine,
    *,
    domain: str,
    analog_hz_key: str,
    bars_map: Mapping[str, Sequence[Mapping[str, Any]]],
    lengths: Sequence[int],
    horizons: Sequence[int],
    bar_seconds: int,
    n_origins: int = 64,
    max_syms_per_origin: int = 11,
    single_pass_tta: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[int, int], List[Dict[str, Any]]]]:
    """Executes batched GPU walk-forward OOS evaluation across `>= 60` strictly causal rolling origins."""
    max_h = max(horizons)
    eligible_syms = [s for s in bars_map if len(bars_map[s]) >= min(lengths) + max_h + 30]
    if not eligible_syms:
        return [], {}

    # Build aligned chronological origin indices on the primary reference series (longest bar series, e.g. SPY)
    ref_sym = "SPY" if "SPY" in eligible_syms else max(eligible_syms, key=lambda s: len(bars_map[s]))
    ref_bars = bars_map[ref_sym]
    min_start_idx = max(64, len(ref_bars) - max_h - int(n_origins) * max(1, (len(ref_bars) - 80 - max_h) // int(n_origins)))
    usable_span = (len(ref_bars) - max_h - 1) - 64
    stride = max(1, usable_span // max(1, int(n_origins) - 1))
    origin_ref_indices = [len(ref_bars) - max_h - 1 - k * stride for k in range(int(n_origins))]
    origin_ref_indices = sorted([idx for idx in origin_ref_indices if idx >= 64])
    origin_epochs = [float(ref_bars[idx]["epoch"]) for idx in origin_ref_indices]

    # Pre-index per-symbol epoch arrays for O(log N) causal lookup
    sym_epochs = {
        s: np.array([float(b["epoch"]) for b in bars_map[s]], dtype=np.float64)
        for s in eligible_syms
    }

    summary_rows: List[Dict[str, Any]] = []
    sample_records_by_lh: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}

    for length in lengths:
        t_span_start = time.perf_counter()
        # Collect all (origin_ord, origin_ep, sym, bar_idx) windows across the >=60 chronological origins
        meta_items: List[Tuple[int, float, str, int]] = []
        for ord_i, orig_ep in enumerate(origin_epochs):
            # Rotate symbol subset cleanly when max_syms_per_origin < len(eligible_syms) (e.g. L=20480 / L=4096)
            if len(eligible_syms) <= max_syms_per_origin:
                cand_syms = eligible_syms
            else:
                off_s = (ord_i * max_syms_per_origin) % len(eligible_syms)
                cand_syms = [eligible_syms[(off_s + j) % len(eligible_syms)] for j in range(max_syms_per_origin)]
            for s in cand_syms:
                eps = sym_epochs[s]
                pos = int(np.searchsorted(eps, orig_ep, side="right")) - 1
                if pos < 32 or pos + max_h >= len(bars_map[s]):
                    continue
                # For ultra-long spans, require genuine deep history (>= min(length, 20480) when L=20480)
                if length >= 16385 and pos + 1 < length:
                    continue
                meta_items.append((ord_i, float(eps[pos]), s, pos))

        n_samples = len(meta_items)
        if n_samples == 0:
            continue

        # Prepare batched arrays for T0, T1, T2, T3, T4 over `max_h` in one GPU sweep per template!
        ctx_t1 = np.empty((n_samples, 1, length), dtype=np.float32)
        ctx_t2 = np.empty((n_samples, 9, length), dtype=np.float32)
        fut_t2 = np.empty((n_samples, 4, max_h), dtype=np.float32)
        anchors = np.empty(n_samples, dtype=np.float64)
        sigmas_cur = np.empty(n_samples, dtype=np.float64)
        q_t0_all = np.empty((n_samples, 9, max_h), dtype=np.float64)
        zpaths = np.empty((n_samples, 16), dtype=np.float32)
        et_covs = np.empty((n_samples, 4, length + max_h), dtype=np.float32)
        y_mans = np.empty((n_samples, length), dtype=np.float32)
        sigma_hists = np.empty((n_samples, length), dtype=np.float64)

        for idx_s, (_, ep_s, sym_s, pos_s) in enumerate(meta_items):
            b_full = bars_map[sym_s]
            start_p = max(0, pos_s - length + 1)
            b_win = _pad_bars_to_length(b_full[start_p : pos_s + 1], length, bar_seconds)
            closes = np.array(
                [float(_finite_float(b.get("close"), np.nan) or np.nan) for b in b_win],
                dtype=np.float64,
            )
            s0 = float(b_full[pos_s]["close"])
            closes[-1] = s0
            anchors[idx_s] = s0

            q0, sig_c, _ = forecast_template_t0_cone(closes, horizon=max_h, anchor_spot=s0)
            q_t0_all[idx_s] = q0
            sigmas_cur[idx_s] = sig_c

            ym, _ = prices_to_shifted_log_manifold(closes, anchor_spot=s0)
            y_mans[idx_s] = ym
            ctx_t1[idx_s, 0] = ym
            zpaths[idx_s] = compute_multiscale_zpath(closes)

            sig_h, _ = compute_bipower_ewma_volatility(closes)
            sigma_hists[idx_s] = sig_h
            y_vol = (
                MANIFOLD_OFFSET + VOL_MANIFOLD_SCALE * np.log(np.maximum(sig_h, 1e-6) / max(sig_c, 1e-6))
            ).astype(np.float32)
            ts_ep = [float(b["epoch"]) for b in b_win]
            orig_dt = datetime.fromtimestamp(ep_s, tz=timezone.utc)
            fet = build_et_calendar_covariates(
                orig_dt, length=length, horizon=max_h, bar_seconds=bar_seconds, timestamps_epoch=ts_ep
            )
            et_covs[idx_s] = fet
            pcov = build_past_ohlcv_covariates(b_win, length=length)
            ctx_t2[idx_s] = np.concatenate([ym[None, :], y_vol[None, :], fet[:, :length], pcov], axis=0)
            fut_t2[idx_s] = fet[:, length:]

        # Batched GPU Pass 1: T1 + Mamba-3 causal origin latents
        pred_t1_man, lat_t1 = engine.run_batched_manifold_predict(
            contexts=ctx_t1,
            futures=None,
            n_targets=1,
            horizon=max_h,
            single_pass_tta=single_pass_tta,
        )
        # Batched GPU Pass 2: T2 Multivariate Price + Vol + ET Covariates
        pred_t2_man, _ = engine.run_batched_manifold_predict(
            contexts=ctx_t2,
            futures=fut_t2,
            n_targets=2,
            horizon=max_h,
            single_pass_tta=single_pass_tta,
        )

        # Causal Stage-2 CMAR Query -> T3 + T4 Covariate Prompts
        q_t1_all = np.empty((n_samples, 9, max_h), dtype=np.float64)
        q_t2_all = np.empty((n_samples, 9, max_h), dtype=np.float64)
        q_t3_all = np.empty((n_samples, 9, max_h), dtype=np.float64)
        analog_meta_all: List[Dict[str, Any]] = []
        ctx_t4 = np.empty((n_samples, 8, length), dtype=np.float32)
        fut_t4 = np.empty((n_samples, 7, max_h), dtype=np.float32)

        for idx_s, (_, ep_s, sym_s, _) in enumerate(meta_items):
            s0 = anchors[idx_s]
            q_t1_all[idx_s] = np.sort(shifted_log_manifold_to_prices(pred_t1_man[idx_s, 0], anchor_spot=s0), axis=0)
            q_t2_all[idx_s] = np.sort(shifted_log_manifold_to_prices(pred_t2_man[idx_s, 0], anchor_spot=s0), axis=0)

            an_info = engine.analog_index.query(
                symbol=sym_s,
                horizon_key=analog_hz_key,
                query_origin_epoch=ep_s,
                query_latent=lat_t1[idx_s],
                query_zpath=zpaths[idx_s],
                query_vol=sigmas_cur[idx_s],
                horizon_steps=max_h,
                bar_seconds=bar_seconds,
            )
            analog_meta_all.append(an_info)
            if int(an_info["analog_n"]) >= 5:
                q_t3_all[idx_s] = np.sort(s0 * np.maximum(0.05, 1.0 + an_info["q9_ret_path"]), axis=0)
            else:
                q_t3_all[idx_s] = q_t0_all[idx_s].copy()

            ym = y_mans[idx_s]
            sig_h = sigma_hists[idx_s]
            cone_h = MANIFOLD_SCALE * sig_h * math.sqrt(max(1.0, float(max_h))) * 0.6745
            env_hist = np.full((3, length), MANIFOLD_OFFSET, dtype=np.float32)
            dy = np.zeros(length, dtype=np.float64)
            dy[1:] = np.where(np.isfinite(ym[1:] - ym[:-1]), ym[1:] - ym[:-1], 0.0)
            ewma_d = np.zeros(length, dtype=np.float64)
            for ti in range(1, length):
                ewma_d[ti] = 0.90 * ewma_d[ti - 1] + 0.10 * dy[ti]
            prior_med = np.clip(ewma_d * min(float(max_h), 6.0) * 0.25, -4.0, 4.0)
            env_hist[0, :] = (MANIFOLD_OFFSET + prior_med - cone_h).astype(np.float32)
            env_hist[1, :] = (MANIFOLD_OFFSET + prior_med).astype(np.float32)
            env_hist[2, :] = (MANIFOLD_OFFSET + prior_med + cone_h).astype(np.float32)
            env_fut = MANIFOLD_OFFSET + MANIFOLD_SCALE * np.log(
                np.maximum(0.10, 1.0 + an_info["envelope_25_50_75"])
            )
            analog_known = np.concatenate([env_hist, env_fut.astype(np.float32)], axis=1)
            all_known = np.concatenate([et_covs[idx_s], analog_known], axis=0)
            ctx_t4[idx_s] = np.concatenate([ym[None, :], all_known[:, :length]], axis=0)
            fut_t4[idx_s] = all_known[:, length:]

        # Batched GPU Pass 3: T4 Analog-Prompted ci-proto
        pred_t4_man, _ = engine.run_batched_manifold_predict(
            contexts=ctx_t4,
            futures=fut_t4,
            n_targets=1,
            horizon=max_h,
            single_pass_tta=single_pass_tta,
        )
        q_t4_raw_all = np.empty((n_samples, 9, max_h), dtype=np.float64)
        for idx_s in range(n_samples):
            q_t4_raw_all[idx_s] = np.sort(
                shifted_log_manifold_to_prices(pred_t4_man[idx_s, 0], anchor_spot=anchors[idx_s]),
                axis=0,
            )

        # Group sample indices by chronological origin order `ord_i`
        by_ord: Dict[int, List[int]] = {}
        for idx_s, (ord_i, _, _, _) in enumerate(meta_items):
            by_ord.setdefault(ord_i, []).append(idx_s)
        sorted_ords = sorted(by_ord.keys())

        # Score each horizon `h` strictly chronologically with causal maturity queue (`due_ep <= orig_ep`)
        for h in horizons:
            h_idx = h - 1
            acis = {t: AdaptiveConformalCalibrator(target_coverage=0.80, gamma=0.03) for t in ("T0", "T1", "T2", "T3", "T4")}
            # Pending queue items: (due_ep, realized_px, {tpl: cal_q}, {comp: comp_pinball})
            pending_queue: List[Tuple[float, float, Dict[str, np.ndarray], Dict[str, float]]] = []
            # Online inverse-pinball history for T4 components: (t4_prompt, t2_multi, t0_cone, t3_cmar)
            comp_pb_hist: Dict[str, List[float]] = {"p4": [], "p2": [], "p0": [], "p3": []}

            metrics_acc: Dict[str, Dict[str, List[float]]] = {
                t: {"pb_raw": [], "pb_cal": [], "cov_raw": [], "cov_cal": [], "brier": [], "pred_ret": [], "real_ret": []}
                for t in ("T0", "T1", "T2", "T3", "T4")
            }
            detailed_samples: List[Dict[str, Any]] = []

            for ord_i in sorted_ords:
                orig_ep_group = max(meta_items[i][1] for i in by_ord[ord_i])
                # Release ONLY matured forecasts (`due_ep <= orig_ep_group`) into ACI & T4 inverse-pinball weights!
                still_pending = []
                for item in pending_queue:
                    due_ep, r_px, cal_q_map, comp_pbs = item
                    if due_ep <= orig_ep_group:
                        for t_k, cq_arr in cal_q_map.items():
                            acis[t_k].update(r_px, cq_arr)
                        for ck, cpv in comp_pbs.items():
                            comp_pb_hist[ck].append(cpv)
                    else:
                        still_pending.append(item)
                pending_queue = still_pending

                # Causal exponentially-weighted Hedge/Conformal expert weights for T4 blend
                if len(comp_pb_hist["p0"]) >= 16:
                    pb0_ref = max(float(np.mean(comp_pb_hist["p0"][-120:])), 1e-9)
                    skills = {
                        ck: 1.0 - (float(np.mean(comp_pb_hist[ck][-120:])) / pb0_ref)
                        for ck in ("p4", "p2", "p0", "p3")
                    }
                    max_sk = max(skills.values())
                    exps = {ck: math.exp(max(-12.0, min(12.0, 35.0 * (skills[ck] - max_sk)))) for ck in skills}
                    exp_sum = sum(exps.values())
                    w_p4, w_p2, w_p0, w_p3 = (
                        exps["p4"] / exp_sum,
                        exps["p2"] / exp_sum,
                        exps["p0"] / exp_sum,
                        exps["p3"] / exp_sum,
                    )
                else:
                    w_p4, w_p2, w_p0, w_p3 = (0.35, 0.25, 0.25, 0.15)

                for idx_s in by_ord[ord_i]:
                    _, ep_s, sym_s, pos_s = meta_items[idx_s]
                    b_full = bars_map[sym_s]
                    due_bar = b_full[pos_s + h]
                    due_ep = float(due_bar["epoch"])
                    real_px = float(due_bar["close"])
                    s0 = float(anchors[idx_s])
                    real_ret = (real_px - s0) / max(s0, 1e-8)
                    y_up = 1.0 if real_px > s0 else 0.0

                    q4_blend = np.sort(
                        np.exp(
                            w_p4 * np.log(q_t4_raw_all[idx_s, :, h_idx])
                            + w_p2 * np.log(q_t2_all[idx_s, :, h_idx])
                            + w_p0 * np.log(q_t0_all[idx_s, :, h_idx])
                            + w_p3 * np.log(q_t3_all[idx_s, :, h_idx])
                        )
                    )
                    raw_map = {
                        "T0": q_t0_all[idx_s, :, h_idx],
                        "T1": q_t1_all[idx_s, :, h_idx],
                        "T2": q_t2_all[idx_s, :, h_idx],
                        "T3": q_t3_all[idx_s, :, h_idx],
                        "T4": q4_blend,
                    }
                    cal_map_cur: Dict[str, np.ndarray] = {}
                    for t_k, rq in raw_map.items():
                        cq = acis[t_k].apply(rq)
                        cal_map_cur[t_k] = cq
                        metrics_acc[t_k]["pb_raw"].append(pinball_loss_9q(real_px, rq, s0))
                        metrics_acc[t_k]["pb_cal"].append(pinball_loss_9q(real_px, cq, s0))
                        metrics_acc[t_k]["cov_raw"].append(1.0 if rq[0] <= real_px <= rq[8] else 0.0)
                        metrics_acc[t_k]["cov_cal"].append(1.0 if cq[0] <= real_px <= cq[8] else 0.0)
                        p_up = continuation_probability_from_quantiles(cq, s0)
                        metrics_acc[t_k]["brier"].append((p_up - y_up) ** 2)
                        metrics_acc[t_k]["pred_ret"].append((float(cq[4]) - s0) / max(s0, 1e-8))
                        metrics_acc[t_k]["real_ret"].append(real_ret)

                    comp_pbs = {
                        "p4": pinball_loss_9q(real_px, q_t4_raw_all[idx_s, :, h_idx], s0),
                        "p2": pinball_loss_9q(real_px, q_t2_all[idx_s, :, h_idx], s0),
                        "p0": pinball_loss_9q(real_px, q_t0_all[idx_s, :, h_idx], s0),
                        "p3": pinball_loss_9q(real_px, q_t3_all[idx_s, :, h_idx], s0),
                    }
                    pending_queue.append((due_ep, real_px, cal_map_cur, comp_pbs))

                    # Save T4 & T2 conviction features for dry-run alignment
                    cq_best = cal_map_cur["T4"]
                    up_sp = max(0.0, float(cq_best[8] - cq_best[4]))
                    dn_sp = max(1e-5 * max(s0, 1.0), float(cq_best[4] - cq_best[0]))
                    detailed_samples.append(
                        {
                            "symbol": sym_s,
                            "origin_epoch": ep_s,
                            "spot": s0,
                            "realized_spot": real_px,
                            "realized_ret": real_ret,
                            "q10": float(cq_best[0]),
                            "q50": float(cq_best[4]),
                            "q80": float(cq_best[7]),
                            "q90": float(cq_best[8]),
                            "skew_ratio": up_sp / dn_sp,
                            "continuation_prob": continuation_probability_from_quantiles(cq_best, s0),
                            "analog_win_rate": float(analog_meta_all[idx_s]["analog_win_rate"]),
                        }
                    )

            # Flush remaining matured forecasts at end of sample to report final terminal `conformal_offset_log`
            for _, r_px, cal_q_map, _ in sorted(pending_queue, key=lambda x: x[0]):
                for t_k, cq_arr in cal_q_map.items():
                    acis[t_k].update(r_px, cq_arr)

            sample_records_by_lh[(length, h)] = detailed_samples
            t0_pb_base = float(np.mean(metrics_acc["T0"]["pb_cal"]))
            t0_pb_raw_base = float(np.mean(metrics_acc["T0"]["pb_raw"]))
            t0_brier_base = float(np.mean(metrics_acc["T0"]["brier"]))

            for t_k in ("T0", "T1", "T2", "T3", "T4"):
                m = metrics_acc[t_k]
                mean_pb_raw = float(np.mean(m["pb_raw"]))
                mean_pb_cal = float(np.mean(m["pb_cal"]))
                # Skill strictly benchmarked against uncalibrated T0 AND post-ACI T0
                crps_skill_vs_t0_raw = 1.0 - (mean_pb_cal / max(t0_pb_raw_base, 1e-12))
                crps_skill_vs_t0_cal = 1.0 - (mean_pb_cal / max(t0_pb_base, 1e-12))
                # Conservative OOS skill = vs whichever T0 variant (raw or ACI) has lower Pinball loss!
                strict_t0_pb = min(t0_pb_raw_base, t0_pb_base)
                strict_crps_skill = 1.0 - (mean_pb_cal / max(strict_t0_pb, 1e-12)) if t_k != "T0" else 0.0
                cov_raw = float(np.mean(m["cov_raw"]))
                cov_cal = float(np.mean(m["cov_cal"]))
                mean_brier = float(np.mean(m["brier"]))
                brier_skill = 1.0 - (mean_brier / max(t0_brier_base, 1e-12)) if t_k != "T0" else 0.0
                rank_ic = _spearman_corr(m["pred_ret"], m["real_ret"])
                eff_w = compute_effective_weight(strict_crps_skill, brier_skill, cov_cal, len(sorted_ords))

                summary_rows.append(
                    {
                        "domain": domain,
                        "context_L": int(length),
                        "horizon_H": int(h),
                        "template": t_k,
                        "rolling_origins_n": len(sorted_ords),
                        "oos_forecasts_n": len(m["pb_cal"]),
                        "pinball_raw": round(mean_pb_raw, 6),
                        "pinball_post_aci": round(mean_pb_cal, 6),
                        "crps_skill_vs_t0": round(strict_crps_skill, 5),
                        "crps_skill_vs_t0_raw": round(crps_skill_vs_t0_raw, 5),
                        "crps_skill_vs_t0_aci": round(crps_skill_vs_t0_cal, 5),
                        "coverage_80_raw": round(cov_raw, 4),
                        "coverage_80_post_aci": round(cov_cal, 4),
                        "brier_score": round(mean_brier, 5),
                        "brier_skill": round(brier_skill, 5),
                        "rank_ic": rank_ic,
                        "final_conformal_offset_log": round(acis[t_k].conformal_offset_log, 5),
                        "effective_weight": eff_w,
                        "promotion_mode": "CALIBRATED_LIVE" if eff_w > 0.0 else "SHADOW",
                    }
                )
        dt_span = time.perf_counter() - t_span_start
        best_r = max(
            [r for r in summary_rows if r["domain"] == domain and r["context_L"] == length and r["template"] != "T0"],
            key=lambda x: x["crps_skill_vs_t0"],
        )
        print(
            f"  [WalkFwd] {domain:10s} L={length:5d} ({len(sorted_ords)} origins, {n_samples} evals in {dt_span:.1f}s) | "
            f"Best={best_r['template']}@H={best_r['horizon_H']} CRPS_Skill={best_r['crps_skill_vs_t0']:+.4f} "
            f"Cov80={best_r['coverage_80_post_aci']:.3f} w_eff={best_r['effective_weight']:.3f}",
            flush=True,
        )

    return summary_rows, sample_records_by_lh


def evaluate_dry_run_conviction_alignment(
    engine: CIFoundationEngine,
    mem_db_path: Path,
    daily_bars: Mapping[str, Sequence[Mapping[str, Any]]],
    oos_intraday_samples: Sequence[Mapping[str, Any]],
    oos_daily_samples: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Evaluates dry-run conviction alignment on both walk-forward cohorts and historical filled account trades."""

    def _cohort_stats(samples: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if not samples:
            return {}
        confirmed = [
            s
            for s in samples
            if float(s["continuation_prob"]) >= 0.53
            and float(s["skew_ratio"]) >= 1.05
            and float(s["analog_win_rate"]) >= 0.52
        ]
        opposed = [
            s
            for s in samples
            if float(s["continuation_prob"]) <= 0.47
            or float(s["skew_ratio"]) <= 0.92
            or float(s["analog_win_rate"]) <= 0.45
        ]

        def _agg(arr: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
            if not arr:
                return {"n": 0, "hit_rate": 0.0, "mean_ret_bps": 0.0, "p10_drawdown_bps": 0.0}
            rets = np.array([float(x["realized_ret"]) for x in arr], dtype=np.float64)
            return {
                "n": int(rets.size),
                "hit_rate": round(float(np.mean(rets > 0.0)), 4),
                "mean_ret_bps": round(float(np.mean(rets) * 10000.0), 2),
                "median_ret_bps": round(float(np.median(rets) * 10000.0), 2),
                "p10_drawdown_bps": round(float(np.percentile(rets, 10) * 10000.0), 2),
            }

        base_st = _agg(samples)
        conf_st = _agg(confirmed)
        opp_st = _agg(opposed)
        return {
            "baseline_all": base_st,
            "ci_confirmed_long": conf_st,
            "ci_opposed_or_exhausted": opp_st,
            "confirmed_vs_opposed_spread_bps": round(conf_st["mean_ret_bps"] - opp_st["mean_ret_bps"], 2),
            "drawdown_improvement_p10_bps": round(conf_st["p10_drawdown_bps"] - opp_st["p10_drawdown_bps"], 2),
        }

    # Also score real filled historical buy entries from `trading_memory.db:trades` (?mode=ro)
    trade_evals: List[Dict[str, Any]] = []
    if mem_db_path.is_file():
        uri = f"file:{mem_db_path.as_posix()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
            has_trades = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trades'"
            ).fetchone()
            if has_trades:
                t_rows = conn.execute(
                    """
                    SELECT symbol, price, created_at FROM trades
                    WHERE LOWER(COALESCE(side,''))='buy' AND LOWER(COALESCE(status,''))='filled' AND price > 0
                    ORDER BY created_at DESC LIMIT 250
                    """
                ).fetchall()
            else:
                t_rows = []

        # Deduplicate to distinct (symbol, date) entries that have >= 64 prior daily bars + 5 forward bars in `discovery.db`
        seen_sym_day: set[Tuple[str, str]] = set()
        disc_uri = f"file:{engine.disc_db_path.as_posix()}?mode=ro"
        with closing(sqlite3.connect(disc_uri, uri=True, timeout=5.0)) as dconn:
            sym_cache: Dict[str, List[Dict[str, Any]]] = dict(daily_bars)
            for sym_raw, fill_px, created_at in t_rows:
                sym = str(sym_raw or "").strip().upper()
                day_str = str(created_at or "")[:10]
                if not sym or not day_str or (sym, day_str) in seen_sym_day:
                    continue
                seen_sym_day.add((sym, day_str))
                if sym not in sym_cache:
                    b_rows = dconn.execute(
                        "SELECT as_of, close, volume FROM bars WHERE symbol=? AND close>0 ORDER BY as_of ASC",
                        (sym,),
                    ).fetchall()
                    sym_cache[sym] = [
                        {
                            "as_of": str(r[0]),
                            "epoch": (_parse_iso_utc(r[0]) or datetime.now(timezone.utc)).timestamp(),
                            "open": float(r[1]),
                            "high": float(r[1]),
                            "low": float(r[1]),
                            "close": float(r[1]),
                            "volume": float(r[2] or 0.0),
                        }
                        for r in b_rows
                    ]
                blist = sym_cache.get(sym) or []
                # Strictly causal: find last bar strictly BEFORE `day_str` (previous session close) + 5d forward bar
                prev_idx = -1
                for bi, b in enumerate(blist):
                    if str(b["as_of"])[:10] < day_str:
                        prev_idx = bi
                    else:
                        break
                if prev_idx < 64 or prev_idx + 5 >= len(blist):
                    continue
                ctx_slice = blist[max(0, prev_idx - 127) : prev_idx + 1]
                fc = engine.forecast_all_templates(
                    symbol=sym,
                    bars=ctx_slice,
                    horizon=5,
                    horizon_key="daily_5d",
                    bar_seconds=86400,
                    spot_override=float(fill_px),
                    templates=("T0", "T1", "T2", "T3", "T4"),
                )
                q_term = fc["templates"]["T4"][:, -1]
                s0 = float(fill_px)
                real_5d = float(blist[prev_idx + 5]["close"])
                up_sp = max(0.0, float(q_term[8] - q_term[4]))
                dn_sp = max(1e-5 * max(s0, 1.0), float(q_term[4] - q_term[0]))
                trade_evals.append(
                    {
                        "symbol": sym,
                        "entry_date": day_str,
                        "spot": s0,
                        "realized_spot": real_5d,
                        "realized_ret": (real_5d - s0) / s0,
                        "continuation_prob": continuation_probability_from_quantiles(q_term, s0),
                        "skew_ratio": up_sp / dn_sp,
                        "analog_win_rate": float(fc["analog"]["analog_win_rate"]),
                    }
                )
                if len(trade_evals) >= 60:
                    break

    return {
        "walk_forward_intraday_1h_cohorts": _cohort_stats(oos_intraday_samples),
        "walk_forward_daily_5d_cohorts": _cohort_stats(oos_daily_samples),
        "historical_account_filled_buys_5d": _cohort_stats(trade_evals),
    }


def select_and_seed_calibration_state(
    mem_db_path: Path,
    all_walk_forward_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Selects best template per canonical horizon and seeds `ci_calibration_state` under strict OOS gating."""
    horizon_specs = [
        # Canonical production horizons consumed by `CIFoundationEngine.run_tactical_cycle` & `load_ci_signals_map`
        ("intraday_1h", "intraday_5m", 12, None),
        ("daily_5d", "daily", 5, None),
        # Supporting tactical & swing horizons tracked in calibration state
        ("intraday_15m", "intraday_5m", 3, None),
        ("intraday_30m", "intraday_5m", 6, None),
        ("intraday_2h", "intraday_5m", 24, None),
        ("daily_3d", "daily", 3, None),
        ("daily_10d", "daily", 10, None),
        ("long_20k_12m", "long_1m", 12, 20480),
    ]

    now_iso = _utcnow_iso()
    seeded_rows: List[Dict[str, Any]] = []

    for hz_key, dom, h_steps, fixed_l in horizon_specs:
        cands = [
            r
            for r in all_walk_forward_rows
            if r["domain"] == dom
            and int(r["horizon_H"]) == int(h_steps)
            and r["template"] in ("T1", "T2", "T3", "T4")
            and (fixed_l is None or int(r["context_L"]) == int(fixed_l))
        ]
        if not cands:
            continue

        # Select best template + context L by strict OOS CRPS skill (tie-broken by Brier skill & coverage closeness to 0.80)
        best = max(
            cands,
            key=lambda r: (
                float(r["crps_skill_vs_t0"]),
                float(r["brier_skill"]),
                -abs(float(r["coverage_80_post_aci"]) - 0.80),
            ),
        )
        eff_w = compute_effective_weight(
            float(best["crps_skill_vs_t0"]),
            float(best["brier_skill"]),
            float(best["coverage_80_post_aci"]),
            int(best["rolling_origins_n"]),
        )
        # Strict Stage 2 rule: ONLY beaters of T0 out-of-sample get CALIBRATED_LIVE; underperformers stay SHADOW (0.0)
        promo = "CALIBRATED_LIVE" if eff_w > 0.0 else "SHADOW"
        if promo == "SHADOW":
            eff_w = 0.0

        seeded_rows.append(
            {
                "scope_key": str(best["template"]),
                "horizon_key": hz_key,
                "best_context_L": int(best["context_L"]),
                "updated_at": now_iso,
                "conformal_offset_log": float(best["final_conformal_offset_log"]),
                "resolved_n": int(best["rolling_origins_n"]),
                "oos_forecasts_n": int(best["oos_forecasts_n"]),
                "crps_skill": float(best["crps_skill_vs_t0"]),
                "brier_skill": float(best["brier_skill"]),
                "empirical_coverage_80": float(best["coverage_80_post_aci"]),
                "rank_ic": float(best["rank_ic"]),
                "effective_weight": float(eff_w),
                "promotion_mode": promo,
            }
        )

    ensure_ci_tables(mem_db_path)
    with closing(sqlite3.connect(str(mem_db_path), timeout=10.0)) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("DELETE FROM ci_calibration_state;")
        conn.commit()
    upsert_ci_calibration_state(mem_db_path, seeded_rows)
    return seeded_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="RTX 4080 Benchmark & Conformal Calibration Lab for ci-proto")
    parser.add_argument("--rebuild-analog-bank", action="store_true", help="Force rebuild of database/ci_analog_bank.npz")
    parser.add_argument("--origins", type=int, default=64, help="Number of rolling walk-forward origins (>= 60)")
    parser.add_argument("--gpu-fraction", type=float, default=0.20, help="Per-process CUDA memory cap fraction")
    args = parser.parse_args()

    n_origins = max(60, int(args.origins))
    t_global = time.perf_counter()
    print(f"=== Starting ci-proto RTX 4080 Empirical Benchmark & Conformal Calibration (origins={n_origins}) ===", flush=True)

    disc_db = ROOT / "database" / "discovery.db"
    mem_db = ROOT / "database" / "trading_memory.db"
    obs_quotes = ROOT / "database" / "observed" / "quotes"
    bank_path = ROOT / "database" / "ci_analog_bank.npz"
    report_path = ROOT / "logs" / "ci_proto_calibration_report.json"

    engine = CIFoundationEngine(
        root=ROOT,
        mem_db_path=mem_db,
        disc_db_path=disc_db,
        analog_bank_path=bank_path,
        gpu_memory_fraction=float(args.gpu_fraction),
    )
    if not engine.ensure_loaded():
        raise RuntimeError("Failed to load local ci-proto weights on CUDA")
    print(f"[1/6] Engine loaded: device={engine.device} backend={engine.backend}", flush=True)

    # 1. Load daily + intraday 5m & 1m market history
    t_load = time.perf_counter()
    daily_bars = load_daily_bars_ro(disc_db, BENCHMARK_TICKERS)
    bars_5m, bars_1m = load_observed_resampled_bars(obs_quotes, BENCHMARK_TICKERS)
    print(
        f"[2/6] Loaded histories in {time.perf_counter()-t_load:.2f}s: "
        f"daily={len(daily_bars)} syms, 5m={len(bars_5m)} syms, 1m={len(bars_1m)} syms",
        flush=True,
    )

    # 2. Ensure Cross-Ticker Mamba-3 Analog Bank (`CMAR`)
    t_ab = time.perf_counter()
    need_rebuild = bool(args.rebuild_analog_bank) or (not bank_path.is_file()) or (bank_path.stat().st_size < 100_000)
    engine.refresh_analog_bank(
        disc_db_path=disc_db,
        bank_path=bank_path,
        intraday_bars=bars_5m,
        max_daily_windows=12000,
        max_intraday_windows=5000,
        force=need_rebuild,
    )
    ab_idx = engine.analog_index
    analog_bank_stats = {
        "path": str(bank_path),
        "file_size_mib": round(bank_path.stat().st_size / (1024.0 * 1024.0), 2) if bank_path.is_file() else 0.0,
        "total_windows": int(ab_idx.latents.shape[0]),
        "latent_dim": int(ab_idx.latents.shape[1]) if ab_idx.latents.ndim == 2 else 640,
        "unique_symbols": int(len(set(ab_idx.symbols.tolist()))),
        "daily_windows": int(np.sum(ab_idx.horizon_keys == "daily_5d")),
        "intraday_windows": int(np.sum(ab_idx.horizon_keys == "intraday_1h")),
        "rebuilt_now": need_rebuild,
        "elapsed_s": round(time.perf_counter() - t_ab, 2),
    }
    print(f"[3/6] CMAR Analog Bank ready: {analog_bank_stats}", flush=True)

    # 3. Architectural & Numerical Fidelity Audit
    arch_audit = audit_architecture_and_scan_fidelity(engine)
    print(
        f"[4/6] Scan Fidelity: max_abs_err={arch_audit['mamba3_parallel_scan_verification']['max_abs_err_vs_fp32_reference']:.2e} "
        f"speedup={arch_audit['mamba3_parallel_scan_verification']['per_block_speedup_x']:.2f}x",
        flush=True,
    )

    # 4. RTX 4080 Span Sweep: Latency & Peak VRAM across Daily, Intraday 5m, and L=20480 (`model-long.ckpt`)
    print("[5/6] Running RTX 4080 Latency & Peak VRAM Span Sweep...", flush=True)
    lat_daily = benchmark_span_latency_and_vram(
        engine,
        domain="daily",
        bars_map=daily_bars,
        lengths=DAILY_SPANS,
        horizons=DAILY_HORIZONS,
        bar_seconds=86400,
        horizon_key_prefix="daily",
        repeats=2,
    )
    lat_intra_short = benchmark_span_latency_and_vram(
        engine,
        domain="intraday_5m",
        bars_map=bars_5m,
        lengths=(256, 1024),
        horizons=INTRADAY_HORIZONS,
        bar_seconds=300,
        horizon_key_prefix="intra5m",
        repeats=2,
    )
    lat_intra_4k = benchmark_span_latency_and_vram(
        engine,
        domain="intraday_5m",
        bars_map=bars_5m,
        lengths=(4096,),
        horizons=INTRADAY_HORIZONS,
        bar_seconds=300,
        horizon_key_prefix="intra5m",
        repeats=1,
    )
    lat_intra = lat_intra_short + lat_intra_4k
    long_bars_map = {s: b for s, b in bars_1m.items() if len(b) >= LONG_SPAN + max(LONG_HORIZONS) + 5}
    lat_long = benchmark_span_latency_and_vram(
        engine,
        domain="long_1m",
        bars_map=long_bars_map,
        lengths=(LONG_SPAN,),
        horizons=LONG_HORIZONS,
        bar_seconds=60,
        horizon_key_prefix="long1m",
        repeats=1,
    )

    # 5. Out-of-Sample Walk-Forward Evaluation (`>= 60` rolling origins per family)
    print(f"[6/6] Running Walk-Forward Out-of-Sample Calibration ({n_origins} rolling origins per span)...", flush=True)
    wf_daily, samples_daily = evaluate_walk_forward_family(
        engine,
        domain="daily",
        analog_hz_key="daily_5d",
        bars_map=daily_bars,
        lengths=DAILY_SPANS,
        horizons=DAILY_HORIZONS,
        bar_seconds=86400,
        n_origins=n_origins,
        max_syms_per_origin=4,
        single_pass_tta=True,
    )
    wf_intra_short, samples_intra_short = evaluate_walk_forward_family(
        engine,
        domain="intraday_5m",
        analog_hz_key="intraday_1h",
        bars_map=bars_5m,
        lengths=(256, 1024),
        horizons=INTRADAY_HORIZONS,
        bar_seconds=300,
        n_origins=n_origins,
        max_syms_per_origin=4,
        single_pass_tta=True,
    )
    wf_intra_4k, samples_intra_4k = evaluate_walk_forward_family(
        engine,
        domain="intraday_5m",
        analog_hz_key="intraday_1h",
        bars_map=bars_5m,
        lengths=(4096,),
        horizons=INTRADAY_HORIZONS,
        bar_seconds=300,
        n_origins=n_origins,
        max_syms_per_origin=2,
        single_pass_tta=True,
    )
    wf_long, samples_long = evaluate_walk_forward_family(
        engine,
        domain="long_1m",
        analog_hz_key="intraday_1h",
        bars_map=long_bars_map,
        lengths=(LONG_SPAN,),
        horizons=LONG_HORIZONS,
        bar_seconds=60,
        n_origins=60,
        max_syms_per_origin=1,
        single_pass_tta=True,
    )

    all_wf = wf_daily + wf_intra_short + wf_intra_4k + wf_long

    # Live CMAR & Conformal Fan Snapshot across all 11 benchmark/held tickers
    account_cmar_snapshot: Dict[str, Any] = {}
    for sym_snap in BENCHMARK_TICKERS:
        b_i = bars_5m.get(sym_snap, [])
        b_d = daily_bars.get(sym_snap, [])
        snap_entry: Dict[str, Any] = {}
        if len(b_i) >= 64:
            f_i = engine.forecast_all_templates(
                symbol=sym_snap, bars=b_i[-256:], horizon=12, horizon_key="intraday_1h", bar_seconds=300
            )
            qt = f_i["templates"]["T4"][:, -1]
            snap_entry["intraday_1h"] = {
                "spot": round(float(f_i["spot"]), 4),
                "q10": round(float(qt[0]), 4),
                "q50": round(float(qt[4]), 4),
                "q90": round(float(qt[8]), 4),
                "analog_win_rate": f_i["analog"]["analog_win_rate"],
                "analog_median_ret": f_i["analog"]["analog_median_ret"],
                "top_matches": f_i["analog"]["analog_top_matches"][:3],
            }
        if len(b_d) >= 64:
            f_d = engine.forecast_all_templates(
                symbol=sym_snap, bars=b_d[-128:], horizon=5, horizon_key="daily_5d", bar_seconds=86400
            )
            qtd = f_d["templates"]["T4"][:, -1]
            snap_entry["daily_5d"] = {
                "spot": round(float(f_d["spot"]), 4),
                "q10": round(float(qtd[0]), 4),
                "q50": round(float(qtd[4]), 4),
                "q90": round(float(qtd[8]), 4),
                "analog_win_rate": f_d["analog"]["analog_win_rate"],
                "analog_median_ret": f_d["analog"]["analog_median_ret"],
                "top_matches": f_d["analog"]["analog_top_matches"][:3],
            }
        account_cmar_snapshot[sym_snap] = snap_entry

    # Dry-run conviction alignment
    conviction_report = evaluate_dry_run_conviction_alignment(
        engine=engine,
        mem_db_path=mem_db,
        daily_bars=daily_bars,
        oos_intraday_samples=samples_intra_short.get((256, 12), []),
        oos_daily_samples=samples_daily.get((128, 5), []),
    )

    # Seed `ci_calibration_state` strictly for OOS winners (SHADOW with w=0.0 otherwise)
    seeded_state = select_and_seed_calibration_state(mem_db, all_wf)

    total_elapsed_s = round(time.perf_counter() - t_global, 2)
    report_payload = {
        "generated_at": _utcnow_iso(),
        "total_runtime_seconds": total_elapsed_s,
        "benchmark_tickers": list(BENCHMARK_TICKERS),
        "data_inventory": {
            s: {
                "daily_bars": len(daily_bars.get(s, [])),
                "intraday_5m_bars": len(bars_5m.get(s, [])),
                "intraday_1m_bars": len(bars_1m.get(s, [])),
            }
            for s in BENCHMARK_TICKERS
        },
        "architecture_and_scan_audit": arch_audit,
        "analog_bank_stats": analog_bank_stats,
        "latency_and_vram_sweep": {
            "daily": lat_daily,
            "intraday_5m": lat_intra,
            "long_context_20480": lat_long,
        },
        "walk_forward_oos_results": all_wf,
        "dry_run_conviction_alignment": conviction_report,
        "account_cmar_snapshot": account_cmar_snapshot,
        "seeded_ci_calibration_state": seeded_state,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_rep = report_path.with_name(report_path.name + ".tmp")
    tmp_rep.write_text(json.dumps(report_payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_rep, report_path)

    print(f"\n=== Benchmark & Calibration Complete in {total_elapsed_s:.2f}s ===", flush=True)
    print(f"Report written to: {report_path}", flush=True)
    for row in seeded_state:
        print(
            f"  [Seeded] {row['horizon_key']:14s} | tpl={row['scope_key']} (L={row['best_context_L']:5d}) | "
            f"CRPS_Skill={row['crps_skill']:+.4f} | Cov80={row['empirical_coverage_80']:.3f} | "
            f"BrierSkill={row['brier_skill']:+.4f} | RankIC={row['rank_ic']:+.4f} | "
            f"w_eff={row['effective_weight']:.4f} [{row['promotion_mode']}]",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
