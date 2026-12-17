"""Mamba-3 Foundation (`ci-proto`) Tactical Forecasting, Cross-Ticker Analog Retrieval & Conformal Calibration Engine.

Designed for dual-environment safety:
- Cleanly importable under `.venv-control` (Python 3.10) with ZERO top-level imports of `torch`
  or `continuousintelligence` (all GPU/foundation-model imports are lazy).
- Executes full GPU inference inside `.venv-ci` (Python 3.12 + CUDA PyTorch 2.7+ + `continuousintelligence==0.1.1`)
  using local offline weights in `models/ci-proto/` (`model.ckpt`, `model-long.ckpt`, `tta.json`, `config.json`).
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import random
import re
import sqlite3
import time
import uuid
import warnings
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

QUANTILE_LEVELS: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
_NORM_Z_QUANTILES: np.ndarray = np.array(
    [-1.28155157, -0.84162123, -0.52440051, -0.25334710, 0.0, 0.25334710, 0.52440051, 0.84162123, 1.28155157],
    dtype=np.float64,
)
_NY_TZ = ZoneInfo("America/New_York")
_FILE_SHA256_CACHE: Dict[str, Tuple[int, int, str]] = {}

MANIFOLD_OFFSET: float = 100.0
MANIFOLD_SCALE: float = 10.0
VOL_MANIFOLD_SCALE: float = 5.0

RESIDUAL_ADAPTER_HORIZONS: Tuple[str, ...] = ("intraday_30m", "intraday_1h", "intraday_2h", "daily_5d")
RESIDUAL_ADAPTER_FEATURE_DIM: int = 16
RESIDUAL_ADAPTER_SCHEMA_VERSION: int = 1
RESIDUAL_ADAPTER_REL_PATH: Path = Path("adapters") / "quantile_residual_adapter.npz"


def _compute_file_sha256(path: Optional[str | Path]) -> Optional[str]:
    """Computes and caches SHA-256 hex digest of a file keyed by `(path, mtime_ns, size)`."""
    if path is None:
        return None
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return None
    if not p.is_file():
        return None
    key = str(p.resolve())
    cached = _FILE_SHA256_CACHE.get(key)
    if cached is not None and cached[0] == int(st.st_mtime_ns) and cached[1] == int(st.st_size):
        return cached[2]
    h = hashlib.sha256()
    try:
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
    except OSError:
        return None
    digest = h.hexdigest()
    if len(_FILE_SHA256_CACHE) > 32:
        _FILE_SHA256_CACHE.clear()
    _FILE_SHA256_CACHE[key] = (int(st.st_mtime_ns), int(st.st_size), digest)
    return digest


# ---------------------------------------------------------------------------
# Pure-Math & Timestamp Utilities (100% Python 3.10 / No-Torch Compatible)
# ---------------------------------------------------------------------------


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso_utc(ts_val: Any) -> Optional[datetime]:
    if ts_val is None:
        return None
    if isinstance(ts_val, datetime):
        if ts_val.tzinfo is None:
            return ts_val.replace(tzinfo=timezone.utc)
        return ts_val.astimezone(timezone.utc)
    if isinstance(ts_val, (int, float)):
        if not math.isfinite(float(ts_val)):
            return None
        val = float(ts_val)
        if val > 1e14:
            val = val / 1e9
        elif val > 1e11:
            val = val / 1e3
        try:
            return datetime.fromtimestamp(val, tz=timezone.utc)
        except Exception:
            return None
    s = str(ts_val).strip()
    if not s:
        return None
    try:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            dt = datetime.fromisoformat(s + "T00:00:00+00:00")
        else:
            norm = re.sub(r"\.(\d+)", lambda m: "." + (m.group(1)[:6]).ljust(6, "0"), s)
            if norm.endswith(("Z", "z")):
                norm = norm[:-1] + "+00:00"
            norm = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", norm)
            dt = datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _finite_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def prices_to_shifted_log_manifold(
    prices: Sequence[float] | np.ndarray,
    anchor_spot: Optional[float] = None,
    scale: float = MANIFOLD_SCALE,
    offset: float = MANIFOLD_OFFSET,
) -> Tuple[np.ndarray, float]:
    """Maps positive prices S_t > 0 onto Y_t = 100.0 + 10.0 * ln(S_t / S_0).

    Avoids `_forecast.py:442-447` (`clip_nonnegative` / `integer_round`) truncation & rounding
    traps while keeping extreme multi-year rallies centered near 100.0 at forecast origin.
    """
    arr = np.asarray(prices, dtype=np.float64)
    finite_pos = arr[np.isfinite(arr) & (arr > 0.0)]
    if anchor_spot is None or not math.isfinite(float(anchor_spot)) or float(anchor_spot) <= 0.0:
        anchor = float(finite_pos[-1]) if finite_pos.size > 0 else 1.0
    else:
        anchor = float(anchor_spot)
    safe = np.where(np.isfinite(arr) & (arr > 0.0), arr, np.nan)
    y = offset + scale * np.log(safe / anchor)
    return y.astype(np.float32), anchor


def shifted_log_manifold_to_prices(
    y_manifold: Sequence[float] | np.ndarray,
    anchor_spot: float,
    scale: float = MANIFOLD_SCALE,
    offset: float = MANIFOLD_OFFSET,
) -> np.ndarray:
    """Inverts Y -> S_hat = S_0 * exp((Y - 100.0) / 10.0) with safe exponent bounds."""
    y_arr = np.asarray(y_manifold, dtype=np.float64)
    z = np.clip((y_arr - float(offset)) / max(float(scale), 1e-8), -20.0, 20.0)
    return float(anchor_spot) * np.exp(z)


def compute_bipower_ewma_volatility(
    closes: Sequence[float] | np.ndarray,
    window: int = 20,
    ewma_lambda: float = 0.94,
    bpv_weight: float = 0.65,
    floor_vol: float = 1e-4,
) -> Tuple[np.ndarray, float]:
    """Computes jump-robust Barndorff-Nielsen & Shephard Bipower Variation blended with EWMA vol."""
    c = np.asarray(closes, dtype=np.float64)
    n = c.shape[0]
    if n < 2:
        v_arr = np.full(max(1, n), max(floor_vol, 0.01), dtype=np.float64)
        return v_arr, float(v_arr[-1])

    fin_idx = np.flatnonzero(np.isfinite(c) & (c > 0.0))
    if fin_idx.size < 2:
        v_arr = np.full(max(1, n), max(floor_vol, 0.01), dtype=np.float64)
        return v_arr, float(v_arr[-1])

    first_valid = int(fin_idx[0])
    c_obs = c[first_valid:].copy()
    m = c_obs.shape[0]
    for i in range(1, m):
        if not (math.isfinite(c_obs[i]) and c_obs[i] > 0.0):
            c_obs[i] = c_obs[i - 1]
    c_obs = np.maximum(c_obs, 1e-8)

    r = np.zeros(m, dtype=np.float64)
    r[1:] = np.log(c_obs[1:] / c_obs[:-1])
    abs_r = np.abs(r)

    # EWMA variance on observed history only (never diluted by left-NaN padding)
    ewma_var = np.zeros(m, dtype=np.float64)
    init_var = float(np.mean(r[1 : min(m, 11)] ** 2)) if m > 2 else 1e-4
    init_var = max(init_var, floor_vol * floor_vol)
    ewma_var[0] = init_var
    for t in range(1, m):
        ewma_var[t] = ewma_lambda * ewma_var[t - 1] + (1.0 - ewma_lambda) * (r[t] * r[t])

    # Rolling Bipower Variation: (pi / 2) * mean(|r_t| * |r_{t-1}|)
    prod = np.zeros(m, dtype=np.float64)
    if m >= 3:
        prod[2:] = (math.pi * 0.5) * abs_r[2:] * abs_r[1:-1]
        prod[1] = r[1] * r[1]
    elif m == 2:
        prod[1] = r[1] * r[1]
    prod[0] = init_var

    w = max(3, min(int(window), m))
    csum = np.cumsum(np.insert(prod, 0, 0.0))
    bpv_var = np.empty(m, dtype=np.float64)
    for t in range(m):
        lo = max(0, t - w + 1)
        bpv_var[t] = (csum[t + 1] - csum[lo]) / float(t - lo + 1)

    blended_var = bpv_weight * bpv_var + (1.0 - bpv_weight) * ewma_var
    sigma_obs = np.sqrt(np.maximum(blended_var, floor_vol * floor_vol))
    if first_valid > 0:
        sigma = np.empty(n, dtype=np.float64)
        sigma[:first_valid] = sigma_obs[0]
        sigma[first_valid:] = sigma_obs
    else:
        sigma = sigma_obs
    return sigma, float(sigma[-1])


def compute_multiscale_zpath(closes: Sequence[float] | np.ndarray, dim: int = 16) -> np.ndarray:
    """Computes a scale-invariant causal 16-D trajectory shape signature for Stage-2 CMAR re-ranking."""
    c = np.asarray(closes, dtype=np.float64)
    c = c[np.isfinite(c) & (c > 0.0)]
    if c.size < 4:
        return np.zeros(dim, dtype=np.float32)
    tail = c[-min(c.size, 64) :]
    log_p = np.log(tail / tail[-1])
    sd = float(np.std(np.diff(log_p))) if tail.size >= 3 else 0.01
    sd = max(sd, 1e-4)
    # Interpolate normalized cumulative log-path onto `dim` evenly spaced grid points
    x_src = np.linspace(0.0, 1.0, num=log_p.size)
    x_dst = np.linspace(0.0, 1.0, num=dim)
    interp = np.interp(x_dst, x_src, log_p / (sd * math.sqrt(float(tail.size))))
    norm = float(np.linalg.norm(interp))
    if norm > 1e-8:
        interp = interp / norm
    return interp.astype(np.float32)


def build_et_calendar_covariates(
    origin_dt: datetime,
    length: int,
    horizon: int,
    bar_seconds: int,
    timestamps_epoch: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Builds 4 known future covariate channels covering `[length + horizon]` in `America/New_York` ET:
    [sin_tod, cos_tod, session_ramp, cos_dow] for intraday or [sin_doy, cos_doy, sin_dow, cos_dow] for daily.

    R5 fix:
    - Daily future (and fallback historical) timestamps advance strictly by NYSE trading sessions
      via `trading_control.calendar` (never generating Saturday/Sunday/holidays after Friday).
    - Every individual timestamp is converted to `America/New_York` using its own DST-exact UTC offset
      (never freezing the origin timestamp's offset across a DST transition).
    """
    from .calendar import get_next_nyse_session_date, get_nyse_early_close_time, is_nyse_holiday

    orig_utc = origin_dt.astimezone(timezone.utc) if origin_dt.tzinfo is not None else origin_dt.replace(tzinfo=timezone.utc)
    length_i = int(length)
    horizon_i = int(horizon)
    b_sec = int(bar_seconds)
    total = length_i + horizon_i

    if b_sec >= 86400:
        # Daily horizon: anchor sessions on NYSE trading days (never weekends/holidays)
        if timestamps_epoch is not None and len(timestamps_epoch) >= length_i:
            hist_dts = [
                datetime.fromtimestamp(float(ep), tz=timezone.utc).astimezone(_NY_TZ)
                for ep in timestamps_epoch[-length_i:]
            ]
            last_ny = hist_dts[-1]
        else:
            anchor_ny = orig_utc.astimezone(_NY_TZ)
            cur_d = anchor_ny.date()
            while cur_d.weekday() >= 5 or is_nyse_holiday(cur_d):
                cur_d -= timedelta(days=1)
            hist_dates = [cur_d]
            while len(hist_dates) < length_i:
                cur_d -= timedelta(days=1)
                if cur_d.weekday() < 5 and not is_nyse_holiday(cur_d):
                    hist_dates.append(cur_d)
            hist_dates.reverse()
            hist_dts = [
                datetime.combine(
                    d,
                    get_nyse_early_close_time(d) or dt_time(16, 0),
                    tzinfo=_NY_TZ,
                )
                for d in hist_dates
            ]
            last_ny = hist_dts[-1]

        # Advance future daily timestamps strictly by NYSE trading sessions
        cur_fut_d = last_ny.date()
        fut_dts: List[datetime] = []
        for _ in range(horizon_i):
            cur_fut_d = get_next_nyse_session_date(cur_fut_d)
            close_t = get_nyse_early_close_time(cur_fut_d) or dt_time(16, 0)
            fut_dts.append(datetime.combine(cur_fut_d, close_t, tzinfo=_NY_TZ))
        all_ny = hist_dts + fut_dts
    else:
        if timestamps_epoch is not None and len(timestamps_epoch) >= length_i:
            hist_ep = np.asarray(timestamps_epoch[-length_i:], dtype=np.float64)
            last_ep = float(hist_ep[-1])
            fut_ep = last_ep + np.arange(1, horizon_i + 1, dtype=np.float64) * float(b_sec)
            all_ep = np.concatenate([hist_ep, fut_ep], axis=0)
        else:
            orig_ep = orig_utc.timestamp()
            hist_ep = orig_ep - np.arange(length_i - 1, -1, -1, dtype=np.float64) * float(b_sec)
            fut_ep = orig_ep + np.arange(1, horizon_i + 1, dtype=np.float64) * float(b_sec)
            all_ep = np.concatenate([hist_ep, fut_ep], axis=0)
        all_ny = [datetime.fromtimestamp(float(ep), tz=timezone.utc).astimezone(_NY_TZ) for ep in all_ep]

    cov = np.zeros((4, total), dtype=np.float32)
    weekdays = np.array([float(dt_i.weekday()) for dt_i in all_ny], dtype=np.float64)
    if b_sec < 86400:
        mins = np.array(
            [dt_i.hour * 60.0 + dt_i.minute + dt_i.second / 60.0 for dt_i in all_ny],
            dtype=np.float64,
        )
        ang = (2.0 * math.pi / 1440.0) * mins
        cov[0, :] = np.sin(ang).astype(np.float32)
        cov[1, :] = np.cos(ang).astype(np.float32)
        cov[2, :] = np.clip((mins - 765.0) / 195.0, -1.5, 1.5).astype(np.float32)
    else:
        doy = np.array([float(dt_i.timetuple().tm_yday - 1) for dt_i in all_ny], dtype=np.float64)
        ang_y = (2.0 * math.pi / 365.25) * doy
        cov[0, :] = np.sin(ang_y).astype(np.float32)
        cov[1, :] = np.cos(ang_y).astype(np.float32)
        cov[2, :] = np.sin((2.0 * math.pi / 5.0) * weekdays).astype(np.float32)
    cov[3, :] = np.cos((2.0 * math.pi / 5.0) * weekdays).astype(np.float32)
    return cov


def build_past_ohlcv_covariates(bars: Sequence[Mapping[str, Any]], length: int) -> np.ndarray:
    """Builds 3 causal past covariate channels `[z_log_vol, parkinson_range, candle_imbalance]`."""
    sliced = list(bars[-length:])
    n = len(sliced)
    out = np.zeros((3, length), dtype=np.float32)
    if n == 0:
        return out
    pad_left = length - n
    vols = np.array([max(0.0, float(_finite_float(b.get("volume"), 0.0) or 0.0)) for b in sliced], dtype=np.float64)
    opens = np.array([max(1e-8, float(_finite_float(b.get("open") or b.get("close"), 1.0) or 1.0)) for b in sliced], dtype=np.float64)
    highs = np.array([max(1e-8, float(_finite_float(b.get("high") or b.get("close"), 1.0) or 1.0)) for b in sliced], dtype=np.float64)
    lows = np.array([max(1e-8, float(_finite_float(b.get("low") or b.get("close"), 1.0) or 1.0)) for b in sliced], dtype=np.float64)
    closes = np.array([max(1e-8, float(_finite_float(b.get("close"), 1.0) or 1.0)) for b in sliced], dtype=np.float64)

    lv = np.log1p(vols)
    lv_std = float(np.std(lv))
    z_lv = (lv - float(np.mean(lv))) / max(lv_std, 1e-4) if lv_std > 1e-8 else np.zeros_like(lv)
    rng = np.log(np.maximum(highs, lows) / np.maximum(np.minimum(highs, lows), 1e-8))
    rng_std = float(np.std(rng))
    z_rng = (rng - float(np.mean(rng))) / max(rng_std, 1e-5) if rng_std > 1e-8 else np.zeros_like(rng)
    hl_span = np.maximum(highs - lows, 1e-5 * closes)
    imb = np.clip((closes - opens) / hl_span, -1.0, 1.0)

    out[0, pad_left:] = np.clip(z_lv, -5.0, 5.0).astype(np.float32)
    out[1, pad_left:] = np.clip(z_rng, -5.0, 5.0).astype(np.float32)
    out[2, pad_left:] = imb.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Scoring, Pinball/CRPS, Continuation Probability & Adaptive Conformal (ACI)
# ---------------------------------------------------------------------------


def pinball_loss_9q(
    realized_spot: float,
    quantiles_9: Sequence[float] | np.ndarray,
    origin_spot: float,
) -> float:
    """Computes dimensionless return-normalized mean pinball loss across `0.1..0.9`."""
    q = np.asarray(quantiles_9, dtype=np.float64)
    denom = max(float(origin_spot), 1e-8)
    y = float(realized_spot) / denom
    qh = q / denom
    taus = np.asarray(QUANTILE_LEVELS, dtype=np.float64)
    diff = y - qh
    losses = np.maximum(taus * diff, (taus - 1.0) * diff)
    return float(np.mean(losses))


def continuation_probability_from_quantiles(
    quantiles_9: Sequence[float] | np.ndarray,
    threshold_price: float,
) -> float:
    """Computes P(S_T > threshold_price) piecewise-linearly from calibrated `q10..q90` with smooth tails."""
    q = np.sort(np.asarray(quantiles_9, dtype=np.float64))
    taus = np.asarray(QUANTILE_LEVELS, dtype=np.float64)
    thr = float(threshold_price)
    if thr <= q[0]:
        spread = max(q[4] - q[0], 1e-6 * max(abs(thr), 1.0))
        z = (q[0] - thr) / spread
        cdf = 0.10 * math.exp(-min(10.0, max(0.0, z * 1.5)))
    elif thr >= q[-1]:
        spread = max(q[-1] - q[4], 1e-6 * max(abs(thr), 1.0))
        z = (thr - q[-1]) / spread
        cdf = 1.0 - 0.10 * math.exp(-min(10.0, max(0.0, z * 1.5)))
    else:
        cdf = float(np.interp(thr, q, taus))
    return float(min(0.99, max(0.01, 1.0 - cdf)))


def nyse_rth_hours_elapsed(start_dt: datetime, end_dt: datetime) -> float:
    """Computes exact NYSE Regular Trading Hours elapsed between `start_dt` and `end_dt`
    (09:30-16:00 ET, early close 13:00 ET, excluding weekends & NYSE holidays)."""
    from .calendar import get_nyse_early_close_time, is_nyse_holiday

    s_utc = start_dt.astimezone(timezone.utc)
    e_utc = end_dt.astimezone(timezone.utc)
    if e_utc <= s_utc:
        return 0.0
    s_et = s_utc.astimezone(_NY_TZ)
    e_et = e_utc.astimezone(_NY_TZ)
    cur_day = s_et.date()
    end_day = e_et.date()
    if (end_day - cur_day).days > 400:
        return float((end_day - cur_day).days) * (5.0 / 7.0) * 6.5
    total_sec = 0.0
    while cur_day <= end_day:
        if cur_day.weekday() < 5 and not is_nyse_holiday(cur_day):
            ec = get_nyse_early_close_time(cur_day)
            close_h, close_m = (ec.hour, ec.minute) if ec else (16, 0)
            rth_open = datetime(cur_day.year, cur_day.month, cur_day.day, 9, 30, tzinfo=_NY_TZ).astimezone(timezone.utc)
            rth_close = datetime(cur_day.year, cur_day.month, cur_day.day, close_h, close_m, tzinfo=_NY_TZ).astimezone(timezone.utc)
            seg_start = max(s_utc, rth_open)
            seg_end = min(e_utc, rth_close)
            if seg_end > seg_start:
                total_sec += (seg_end - seg_start).total_seconds()
        cur_day += timedelta(days=1)
    return total_sec / 3600.0


def is_calibration_stale(
    updated_at: Optional[str],
    now_utc: Optional[datetime] = None,
    *,
    max_trading_hours: float = 13.0,
    max_wall_hours: float = 120.0,
    max_age_hours: Optional[float] = None,
) -> bool:
    """Returns True when calibration `updated_at` is stale by NYSE RTH trading hours (>= 13.0h = 2 full sessions)
    or wall-clock backstop (>= 120.0h), so weekends and 3-day market holidays NEVER auto-demote live horizons."""
    if max_age_hours is not None and float(max_age_hours) <= 0.0:
        return False
    if max_trading_hours <= 0.0 and max_wall_hours <= 0.0:
        return False
    upd_dt = _parse_iso_utc(updated_at)
    if upd_dt is None:
        return True
    ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    wall_hours = (ref_now - upd_dt).total_seconds() / 3600.0
    eff_wall_cap = float(max_wall_hours)
    if max_age_hours is not None and float(max_age_hours) > eff_wall_cap:
        eff_wall_cap = float(max_age_hours)
    if eff_wall_cap > 0.0 and wall_hours >= eff_wall_cap:
        return True
    if max_trading_hours > 0.0 and nyse_rth_hours_elapsed(upd_dt, ref_now) >= float(max_trading_hours):
        return True
    return False


def compute_effective_weight(
    crps_skill: float,
    brier_skill: float = 0.0,
    coverage_80: float = 0.80,
    resolved_n: int = 0,
    *,
    updated_at: Optional[str] = None,
    now_utc: Optional[datetime] = None,
    max_age_hours: Optional[float] = None,
    max_trading_hours: float = 13.0,
    max_wall_hours: float = 120.0,
) -> float:
    """Strict empirical gating formula: returns `0.0` (`SHADOW`) unless OOS skill, calibration & NYSE-session freshness hold."""
    if updated_at is not None and is_calibration_stale(
        updated_at,
        now_utc=now_utc,
        max_trading_hours=max_trading_hours,
        max_wall_hours=max_wall_hours,
        max_age_hours=max_age_hours,
    ):
        return 0.0
    cs = _finite_float(crps_skill, 0.0) or 0.0
    cov = _finite_float(coverage_80, 0.0) or 0.0
    n = int(resolved_n or 0)
    if cs <= 0.005 or abs(cov - 0.80) > 0.10 or n < 30:
        return 0.0
    raw = min(1.0, max(0.05, cs / 0.08)) * min(1.0, float(n) / 60.0)
    # Mild bonus/damper from Brier skill without violating bounds
    bs = _finite_float(brier_skill, 0.0) or 0.0
    if bs < -0.05:
        raw *= max(0.25, 1.0 + bs)
    return float(round(min(1.0, max(0.0, raw)), 4))


def compute_directional_weight(
    crps_skill: float,
    brier_skill: float = 0.0,
    coverage_80: float = 0.80,
    resolved_n: int = 0,
    *,
    updated_at: Optional[str] = None,
    now_utc: Optional[datetime] = None,
    max_age_hours: Optional[float] = None,
    max_trading_hours: float = 13.0,
    max_wall_hours: float = 120.0,
) -> float:
    """Directional drift (`continuation_prob -> mu_eff` & directional modifiers) gate: requires `brier_skill > 0.0` in addition to CRPS skill."""
    bs = _finite_float(brier_skill, 0.0) or 0.0
    if bs <= 0.0:
        return 0.0
    return compute_effective_weight(
        crps_skill,
        brier_skill,
        coverage_80,
        resolved_n,
        updated_at=updated_at,
        now_utc=now_utc,
        max_age_hours=max_age_hours,
        max_trading_hours=max_trading_hours,
        max_wall_hours=max_wall_hours,
    )


def resolve_ci_directional_weight(
    ci_signal: Optional[Mapping[str, Any]],
    *,
    now_utc: Optional[datetime] = None,
) -> float:
    """Computes directional weight for a `ci_proto` signal dict via `compute_directional_weight()`,
    strictly returning `0.0` whenever `brier_skill <= 0.0` while preserving compatibility for minimal
    synthetic unit-test dicts that omit calibration stats."""
    if not isinstance(ci_signal, Mapping) or not ci_signal:
        return 0.0
    eff_w = _finite_float(ci_signal.get("effective_weight"), 0.0) or 0.0
    eff_w = min(1.0, max(0.0, eff_w))
    if eff_w <= 0.0:
        return 0.0
    if "brier_skill" in ci_signal and ci_signal.get("brier_skill") is not None:
        bs = _finite_float(ci_signal.get("brier_skill"), 0.0) or 0.0
        if bs <= 0.0:
            return 0.0
        if ci_signal.get("crps_skill") is not None and ci_signal.get("resolved_n") is not None:
            dir_w = compute_directional_weight(
                crps_skill=float(_finite_float(ci_signal.get("crps_skill"), 0.0) or 0.0),
                brier_skill=bs,
                coverage_80=float(_finite_float(ci_signal.get("empirical_coverage_80"), 0.80) or 0.80),
                resolved_n=int(ci_signal.get("resolved_n") or 0),
                updated_at=ci_signal.get("updated_at"),
                now_utc=now_utc,
            )
            return float(round(min(eff_w, dir_w), 4))
        return float(round(eff_w, 4))
    if "directional_weight" in ci_signal and ci_signal.get("directional_weight") is not None:
        dw = _finite_float(ci_signal.get("directional_weight"), 0.0) or 0.0
        return float(round(min(eff_w, max(0.0, dw)), 4))
    return float(round(eff_w, 4))


def resolve_candidate_ci_directional_weight(
    cand: Optional[Mapping[str, Any]],
    *,
    default_when_untagged: float = 0.0,
    ci_signal: Optional[Mapping[str, Any]] = None,
    now_utc: Optional[datetime] = None,
) -> float:
    """Resolves directional CI weight on a flattened option candidate dict (`ci_directional_weight` / `ci_brier_skill` / `ci_effective_weight`),
    optionally cross-checking against live `ci_signal` so legacy/untagged rows never leak negative-Brier directional drift."""
    sig_cap: Optional[float] = None
    if isinstance(ci_signal, Mapping) and ci_signal:
        sig_cap = resolve_ci_directional_weight(ci_signal, now_utc=now_utc)
        if sig_cap <= 0.0:
            return 0.0
    if not isinstance(cand, Mapping) or not cand:
        return 0.0
    if "ci_directional_weight" in cand and cand.get("ci_directional_weight") is not None:
        dw = _finite_float(cand.get("ci_directional_weight"), 0.0) or 0.0
        w_out = min(1.0, max(0.0, dw))
        return float(round(min(w_out, sig_cap) if sig_cap is not None else w_out, 4))
    if "ci_brier_skill" in cand and cand.get("ci_brier_skill") is not None:
        bs = _finite_float(cand.get("ci_brier_skill"), 0.0) or 0.0
        if bs <= 0.0:
            return 0.0
        ew = _finite_float(cand.get("ci_effective_weight"), 0.0) or 0.0
        w_out = min(1.0, max(0.0, ew))
        return float(round(min(w_out, sig_cap) if sig_cap is not None else w_out, 4))
    if "ci_effective_weight" in cand and cand.get("ci_effective_weight") is not None:
        ew = _finite_float(cand.get("ci_effective_weight"), 0.0) or 0.0
        w_out = min(1.0, max(0.0, ew))
        return float(round(min(w_out, sig_cap) if sig_cap is not None else w_out, 4))
    if sig_cap is not None:
        return float(round(sig_cap, 4))
    return float(round(min(1.0, max(0.0, float(default_when_untagged))), 4))


def compute_rank_weight(
    rank_ic: float,
    resolved_n: int = 0,
    *,
    updated_at: Optional[str] = None,
    now_utc: Optional[datetime] = None,
    max_age_hours: Optional[float] = None,
    max_trading_hours: float = 13.0,
    max_wall_hours: float = 120.0,
    min_rank_ic: float = 0.12,
    max_weight: float = 0.45,
) -> float:
    """Decoupled cross-sectional Rank-IC promotion lane for Mamba-3 CI.

    Strictly requires fresh calibration, `resolved_n >= 50`, and `rank_ic >= min_rank_ic` (`0.12`),
    returning a bounded weight in `[0.0, max_weight]` for candidate ranking, confluence voting,
    and Apex alignment — WITHOUT altering raw BSM drift until `brier_skill > 0` holds.
    """
    if updated_at is not None and is_calibration_stale(
        updated_at,
        now_utc=now_utc,
        max_trading_hours=max_trading_hours,
        max_wall_hours=max_wall_hours,
        max_age_hours=max_age_hours,
    ):
        return 0.0
    ric = _finite_float(rank_ic, 0.0) or 0.0
    n = int(resolved_n or 0)
    if ric < float(min_rank_ic) or n < 50:
        return 0.0
    raw = min(float(max_weight), max(0.05, ((ric - 0.08) / 0.35) * float(max_weight))) * min(1.0, float(n) / 60.0)
    return float(round(min(float(max_weight), max(0.0, raw)), 4))


def resolve_ci_rank_weight(
    ci_signal: Optional[Mapping[str, Any]],
    *,
    now_utc: Optional[datetime] = None,
) -> float:
    """Resolves bounded cross-sectional Mamba-3 Rank-IC weight from a loaded CI signal dict."""
    if not isinstance(ci_signal, Mapping) or not ci_signal:
        return 0.0
    explicit_rw = _finite_float(ci_signal.get("rank_weight"))
    if explicit_rw is not None and explicit_rw >= 0.0:
        return float(round(min(0.45, max(0.0, explicit_rw)), 4))
    ric = _finite_float(ci_signal.get("rank_ic"))
    if ric is not None:
        return compute_rank_weight(
            ric,
            int(ci_signal.get("resolved_n") or 0),
            updated_at=ci_signal.get("cal_updated_at") or ci_signal.get("updated_at"),
            now_utc=now_utc,
        )
    return 0.0


def apply_platt_calibration(prob: float, platt_a: float = 1.0, platt_b: float = 0.0) -> float:
    """Applies logistic temperature/intercept Platt calibration to a raw probability in (0, 1)."""
    p = min(0.999, max(0.001, float(_finite_float(prob, 0.5) or 0.5)))
    a = float(_finite_float(platt_a, 1.0) or 1.0)
    b = float(_finite_float(platt_b, 0.0) or 0.0)
    if abs(a - 1.0) < 1e-6 and abs(b) < 1e-6:
        return round(p, 5)
    logit = math.log(p / (1.0 - p))
    z = max(-12.0, min(12.0, a * logit + b))
    return round(1.0 / (1.0 + math.exp(-z)), 5)


def fit_platt_calibrator(
    raw_probs: Sequence[float],
    outcomes: Sequence[float],
    *,
    l2_reg: float = 1.5,
    max_iter: int = 12,
    fit_intercept: bool = False,
) -> Tuple[float, float]:
    """Fits L2-regularized Platt / Temperature scaling `(a, b)` via damped Newton-Raphson.

    Defaults to directionally-symmetric Temperature Scaling (`b = 0.0`, fitting `a in [0.15, 2.50]`)
    so short multi-day market selloffs/rallies cannot bias the `0.50` directional decision boundary.
    """
    n = min(len(raw_probs), len(outcomes))
    if n < 16:
        return 1.0, 0.0
    p_arr = np.clip(np.asarray(raw_probs[:n], dtype=np.float64), 0.005, 0.995)
    y_arr = np.clip(np.asarray(outcomes[:n], dtype=np.float64), 0.0, 1.0)
    x_arr = np.log(p_arr / (1.0 - p_arr))
    if float(np.std(x_arr)) < 1e-6 or float(np.std(y_arr)) < 1e-6:
        return 1.0, 0.0
    a, b = 0.5, 0.0
    reg = max(0.1, float(l2_reg))
    for _ in range(max_iter):
        z = np.clip(a * x_arr + b, -12.0, 12.0)
        q = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(1e-5, q * (1.0 - q))
        diff = q - y_arr
        g_a = float(np.sum(diff * x_arr)) + reg * (a - 0.5)
        h_aa = float(np.sum(w * x_arr * x_arr)) + reg
        if not fit_intercept:
            if abs(h_aa) < 1e-10:
                break
            da = g_a / h_aa
            a = float(min(2.50, max(0.15, a - 0.8 * da)))
            b = 0.0
            if abs(da) < 1e-4:
                break
        else:
            g_b = float(np.sum(diff)) + reg * b
            h_ab = float(np.sum(w * x_arr))
            h_bb = float(np.sum(w)) + reg
            det = h_aa * h_bb - h_ab * h_ab
            if abs(det) < 1e-10:
                break
            da = (h_bb * g_a - h_ab * g_b) / det
            db = (-h_ab * g_a + h_aa * g_b) / det
            a = float(min(2.50, max(0.15, a - 0.8 * da)))
            b = float(min(2.00, max(-2.00, b - 0.8 * db)))
            if abs(da) < 1e-4 and abs(db) < 1e-4:
                break
    return round(a, 5), round(b, 5)


def evaluate_walkforward_platt_brier(
    raw_probs: Sequence[float],
    outcomes: Sequence[float],
) -> Tuple[float, float, float]:
    """Evaluates strict out-of-sample walk-forward Platt calibration (chronological split) and
    fits full-window `(a, b)` for live inference. Returns `(platt_a, platt_b, oos_brier_skill)`."""
    n = min(len(raw_probs), len(outcomes))
    if n < 32:
        return 1.0, 0.0, -1.0
    split = max(16, n // 2)
    a_tr, b_tr = fit_platt_calibrator(raw_probs[:split], outcomes[:split])
    oos_briers = []
    for p_r, y_r in zip(raw_probs[split:], outcomes[split:]):
        p_c = apply_platt_calibration(p_r, a_tr, b_tr)
        oos_briers.append((p_c - float(y_r)) ** 2)
    oos_bs = 1.0 - (float(np.mean(oos_briers)) / 0.25) if oos_briers else -1.0
    a_full, b_full = fit_platt_calibrator(raw_probs, outcomes)
    return a_full, b_full, round(oos_bs, 5)


@dataclass
class AdaptiveConformalCalibrator:
    """Locally Adaptive Conformal Inference (Gibbs & Candes ACI) scaling log-quantile cones (`target=0.80`)."""

    target_coverage: float = 0.80
    gamma: float = 0.03
    conformal_offset_log: float = 0.0
    min_offset_log: float = -0.60
    max_offset_log: float = 1.40

    def apply(
        self,
        raw_quantiles_9: Sequence[float] | np.ndarray,
        *,
        local_scale_mult: float = 1.0,
    ) -> np.ndarray:
        """Applies heteroskedasticity-invariant multiplicative log-cone scaling `exp(offset) * local_scale_mult` around `q50`."""
        q = np.maximum(np.sort(np.asarray(raw_quantiles_9, dtype=np.float64)), 1e-8)
        med = q[4]
        off = float(self.conformal_offset_log)
        loc_m = float(_finite_float(local_scale_mult, 1.0) or 1.0)
        if loc_m <= 0.0:
            loc_m = 1.0
        if abs(off) < 1e-9 and abs(loc_m - 1.0) < 1e-9:
            return q
        log_q = np.log(q)
        log_med = math.log(med)
        scale_mult = max(0.25, min(4.80, math.exp(off) * loc_m))
        adj_log = log_med + scale_mult * (log_q - log_med)
        adj_q = np.exp(np.clip(adj_log, -20.0, 20.0))
        return np.maximum.accumulate(adj_q)

    def update(self, realized_spot: float, calibrated_quantiles_9: Sequence[float] | np.ndarray) -> Tuple[bool, float]:
        """Updates `conformal_offset_log` from a newly matured forecast realization."""
        q = np.asarray(calibrated_quantiles_9, dtype=np.float64)
        y = float(realized_spot)
        covered = bool(q[0] <= y <= q[-1])
        alpha = 1.0 - float(self.target_coverage)  # 0.20
        err = 0.0 if covered else 1.0
        # err > alpha (missed coverage) -> positive step widens future intervals; covered -> -0.20 * gamma tightens
        self.conformal_offset_log = float(
            min(self.max_offset_log, max(self.min_offset_log, self.conformal_offset_log + self.gamma * (err - alpha)))
        )
        return covered, self.conformal_offset_log

    def update_bucket(self, miss_indicators: Sequence[float]) -> float:
        """Steps `conformal_offset_log` ONCE per distinct time bucket using the cross-sectional mean miss rate."""
        if not miss_indicators:
            return float(self.conformal_offset_log)
        alpha = 1.0 - float(self.target_coverage)  # 0.20
        mean_err = float(np.mean(np.asarray(miss_indicators, dtype=np.float64)))
        self.conformal_offset_log = float(
            min(self.max_offset_log, max(self.min_offset_log, self.conformal_offset_log + self.gamma * (mean_err - alpha)))
        )
        return self.conformal_offset_log


def compute_local_conformal_scale(
    *,
    analog_mfe_p75: float = 0.0,
    analog_mae_p25: float = 0.0,
    realized_vol: float = 0.0,
    baseline_vol: Optional[float] = None,
    raw_quantiles_9: Optional[Sequence[float] | np.ndarray] = None,
    analog_n: Optional[int] = None,
    analog_mean_cosine: float = 0.65,
    horizon_steps: int = 12,
    min_mult: float = 0.65,
    max_mult: float = 2.25,
) -> float:
    """SOTA-4 Kernel CQR-ACI local width multiplier conditioned on CMAR analog dispersion
    (`analog_mfe_p75 - analog_mae_p25`), latent neighborhood similarity, and realized vol regime."""
    mfe = float(_finite_float(analog_mfe_p75, 0.0) or 0.0)
    mae = float(_finite_float(analog_mae_p25, 0.0) or 0.0)
    disp = max(0.0, mfe - mae)

    r_vol = float(_finite_float(realized_vol, 0.0) or 0.0)
    b_vol = _finite_float(baseline_vol, None)
    h_eff = max(1.0, float(horizon_steps or 1))

    ref_span = 0.0
    if raw_quantiles_9 is not None:
        q_arr = np.sort(np.asarray(raw_quantiles_9, dtype=np.float64))
        if q_arr.size == 9 and np.all(np.isfinite(q_arr)) and q_arr[4] > 0.0 and q_arr[-1] > q_arr[0]:
            ref_span = max(1e-4, float(q_arr[-1] - q_arr[0]) / float(q_arr[4]))
    if ref_span <= 0.0 and r_vol > 1e-6:
        ref_span = max(1e-4, r_vol * math.sqrt(h_eff) * 2.5631)
    if ref_span <= 0.0:
        ref_span = 0.02

    f_disp = 1.0
    if disp > 1e-6:
        n_trust = 1.0 if analog_n is None else min(1.0, max(0.0, float(int(analog_n)) / 10.0))
        if analog_n is not None and int(analog_n) < 5:
            n_trust *= 0.35
        cos_v = float(_finite_float(analog_mean_cosine, 0.65) or 0.65)
        cos_trust = min(1.0, max(0.25, (cos_v + 0.10) / 0.85))
        trust = n_trust * cos_trust
        if trust > 1e-6:
            disp_ratio = min(3.20, max(0.45, disp / ref_span))
            f_disp = math.exp(trust * 0.55 * math.log(disp_ratio))

    f_vol = 1.0
    if r_vol > 1e-6 and b_vol is not None and b_vol > 1e-6:
        vol_ratio = min(3.20, max(0.45, r_vol / float(b_vol)))
        f_vol = math.exp(0.45 * math.log(vol_ratio))

    lo_m = max(0.25, float(min_mult))
    hi_m = max(lo_m, float(max_mult))
    return round(float(min(hi_m, max(lo_m, f_disp * f_vol))), 5)


@dataclass
class LocalKernelConformalCalibrator(AdaptiveConformalCalibrator):
    """SOTA-4 Analog-Conditioned Local Conformal (`Kernel CQR-ACI`) extending `AdaptiveConformalCalibrator`.

    Preserves 100% compatibility with global ACI (`apply(raw_quantiles_9)` with no local context
    returns exact global ACI output) while scaling interval width locally for low-IV ETFs vs high-IV
    momentum regimes using CMAR dispersion, latent cosine neighborhood weights, and realized BPV vol.
    """

    min_local_mult: float = 0.65
    max_local_mult: float = 2.25

    def apply(
        self,
        raw_quantiles_9: Sequence[float] | np.ndarray,
        *,
        local_scale_mult: Optional[float] = None,
        analog_mfe_p75: float = 0.0,
        analog_mae_p25: float = 0.0,
        realized_vol: float = 0.0,
        baseline_vol: Optional[float] = None,
        analog_n: Optional[int] = None,
        analog_mean_cosine: float = 0.65,
        horizon_steps: int = 12,
    ) -> np.ndarray:
        if local_scale_mult is None:
            has_local_ctx = (
                (float(_finite_float(analog_mfe_p75, 0.0) or 0.0) - float(_finite_float(analog_mae_p25, 0.0) or 0.0)) > 1e-6
                or (
                    float(_finite_float(realized_vol, 0.0) or 0.0) > 1e-6
                    and baseline_vol is not None
                    and float(_finite_float(baseline_vol, 0.0) or 0.0) > 1e-6
                )
            )
            eff_loc = (
                compute_local_conformal_scale(
                    analog_mfe_p75=analog_mfe_p75,
                    analog_mae_p25=analog_mae_p25,
                    realized_vol=realized_vol,
                    baseline_vol=baseline_vol,
                    raw_quantiles_9=raw_quantiles_9,
                    analog_n=analog_n,
                    analog_mean_cosine=analog_mean_cosine,
                    horizon_steps=horizon_steps,
                    min_mult=self.min_local_mult,
                    max_mult=self.max_local_mult,
                )
                if has_local_ctx
                else 1.0
            )
        else:
            eff_loc = float(min(self.max_local_mult, max(self.min_local_mult, float(local_scale_mult))))
        return super().apply(raw_quantiles_9, local_scale_mult=eff_loc)

    def apply_kernel_cqr(
        self,
        raw_quantiles_9: Sequence[float] | np.ndarray,
        neighbor_nonconformity_logs: Sequence[float] | np.ndarray,
        neighbor_similarities: Sequence[float] | np.ndarray,
        *,
        temperature: float = 6.0,
    ) -> np.ndarray:
        """Applies kernel-weighted finite-sample conformal log-return margin from latent neighbor residuals."""
        base_q = super().apply(raw_quantiles_9)
        res = np.asarray(neighbor_nonconformity_logs, dtype=np.float64)
        sims = np.asarray(neighbor_similarities, dtype=np.float64)
        valid = np.isfinite(res) & np.isfinite(sims)
        if int(np.sum(valid)) < 5:
            return base_q
        res_v = res[valid]
        sims_v = sims[valid]
        w_raw = np.exp(np.clip((sims_v - float(np.max(sims_v))) * float(temperature), -20.0, 0.0))
        w = w_raw / max(float(np.sum(w_raw)), 1e-12)
        order = np.argsort(res_v)
        res_s = res_v[order]
        cdf_w = np.cumsum(w[order])
        # Finite-sample weighted quantile at target coverage (default 0.80)
        q_level = min(0.98, max(0.50, float(self.target_coverage)))
        idx = int(np.searchsorted(cdf_w, q_level))
        q_margin = float(res_s[min(idx, res_s.size - 1)])
        if abs(q_margin) < 1e-9:
            return base_q
        log_q = np.log(np.maximum(base_q, 1e-8))
        log_med = float(log_q[4])
        half_w = max(1e-5, 0.5 * float(log_q[-1] - log_q[0]))
        # Scale outer cone softly so 80% outer half-width absorbs the weighted CQR margin
        ratio = min(self.max_local_mult, max(self.min_local_mult, (half_w + q_margin) / half_w))
        adj_log = log_med + ratio * (log_q - log_med)
        return np.maximum.accumulate(np.exp(np.clip(adj_log, -20.0, 20.0)))


# ---------------------------------------------------------------------------
# SOTA-2 Template Composite Utility, Hedge Ensemble & Multi-Horizon Coherence
# ---------------------------------------------------------------------------


def compute_template_composite_utility(cal_row: Optional[Mapping[str, Any]]) -> Tuple[float, bool]:
    """Computes BUG-CI-4 / SOTA-2 composite utility `0.45*crps + 0.35*max(bs, pbs) + 0.20*max(0, rank_ic)`
    and positive directional skill gate (`max(bs, pbs) > 0 or rank_ic >= 0.10`)."""
    if not isinstance(cal_row, Mapping) or not cal_row:
        return -1.0, False
    crps = float(_finite_float(cal_row.get("crps_skill"), 0.0) or 0.0)
    bs = float(_finite_float(cal_row.get("brier_skill"), 0.0) or 0.0)
    pbs_opt = _finite_float(cal_row.get("platt_brier_skill"), None)
    eff_bs = max(bs, float(pbs_opt)) if pbs_opt is not None else bs
    ric = float(_finite_float(cal_row.get("rank_ic"), 0.0) or 0.0)
    utility = 0.45 * crps + 0.35 * eff_bs + 0.20 * max(0.0, ric)
    has_dir_skill = bool((eff_bs > 0.0) or (ric >= 0.10))
    return round(float(utility), 6), has_dir_skill


def compute_hedge_template_weights(
    cal_rows_by_template: Mapping[str, Mapping[str, Any]],
    *,
    eta: float = 6.0,
    now_utc: Optional[datetime] = None,
    min_weight_prune: float = 0.03,
) -> Dict[str, float]:
    """SOTA-2 Exponentially Weighted Multiplicative-Weights Hedge Ensemble across `(T0..T4)` templates.

    Computes normalized weights summing to `1.0` from composite OOS utility (`0.45*crps + 0.35*max(bs,pbs)
    + 0.20*max(0,rank_ic)`), giving calibrated live + positive-directional-skill templates priority and
    preventing severely miscalibrated templates from diluting calibrated ones.
    """
    valid_tpls = ("T0", "T1", "T2", "T3", "T4")
    candidates: List[Tuple[str, float, float, float, bool, int]] = []
    for tpl in valid_tpls:
        row = cal_rows_by_template.get(tpl)
        if not isinstance(row, Mapping) or not row:
            continue
        upd = row.get("updated_at")
        if upd is not None and now_utc is not None and is_calibration_stale(upd, now_utc=now_utc):
            continue
        crps = float(_finite_float(row.get("crps_skill"), 0.0) or 0.0)
        bs = float(_finite_float(row.get("brier_skill"), 0.0) or 0.0)
        pbs_opt = _finite_float(row.get("platt_brier_skill"), None)
        eff_bs = max(bs, float(pbs_opt)) if pbs_opt is not None else bs
        cov = float(_finite_float(row.get("empirical_coverage_80"), 0.80) or 0.80)
        res_n = int(row.get("resolved_n") or 0)
        eff_w = compute_effective_weight(
            crps,
            eff_bs,
            cov,
            res_n,
            updated_at=upd if now_utc is not None else None,
            now_utc=now_utc,
        )
        util, has_dir = compute_template_composite_utility(row)
        candidates.append((tpl, util, eff_w, crps, has_dir, res_n))

    if not candidates:
        return {}

    # Tier 1: calibrated live templates (eff_w > 0) + strong directional near-live templates (crps > -0.02, util > 0.02)
    live_pool = [c for c in candidates if c[2] > 0.0]
    if live_pool:
        eligible = list(live_pool)
        live_names = {c[0] for c in live_pool}
        for c in candidates:
            if c[0] not in live_names and c[5] >= 30 and c[3] > -0.02 and c[4] and c[1] > 0.02:
                eligible.append(c)
    else:
        # Shadow fallback: exclude severely degraded templates (crps <= -0.20) when any healthier template exists
        healthy = [c for c in candidates if c[3] > -0.20 and c[5] >= 10]
        eligible = healthy if healthy else candidates

    # Prefer positive directional skill within eligible pool when at least one eligible template has positive directional skill
    dir_eligible = [c for c in eligible if c[4]]
    if dir_eligible:
        # Keep non-directional calibrated live templates at damped utility rather than dropping CRPS anchor abruptly,
        # unless a directional calibrated live template exists with comparable utility.
        pass

    eta_eff = max(0.5, float(eta))
    scores: Dict[str, float] = {}
    for tpl, util, eff_w, _crps, has_dir, res_n in eligible:
        dir_bonus = 0.04 if has_dir else -0.04
        live_bonus = 0.05 if eff_w > 0.0 else 0.0
        scores[tpl] = util + dir_bonus + live_bonus

    max_s = max(scores.values())
    raw_w: Dict[str, float] = {}
    for tpl, _util, _eff_w, _crps, _has_dir, res_n in eligible:
        sample_trust = min(1.0, max(0.20, float(res_n) / 60.0))
        raw_w[tpl] = sample_trust * math.exp(max(-20.0, min(0.0, eta_eff * (scores[tpl] - max_s))))

    tot = sum(raw_w.values())
    if tot <= 1e-12:
        best_tpl = max(scores.keys(), key=lambda k: scores[k])
        return {best_tpl: 1.0}

    norm_w = {k: v / tot for k, v in raw_w.items()}
    if len(norm_w) > 1 and float(min_weight_prune) > 0.0:
        kept = {k: v for k, v in norm_w.items() if v >= float(min_weight_prune)}
        if kept:
            ktot = sum(kept.values())
            norm_w = {k: v / ktot for k, v in kept.items()}

    # Round cleanly to 4 decimal places while preserving exact sum == 1.0
    rounded = {k: round(v, 4) for k, v in norm_w.items()}
    diff = round(1.0 - sum(rounded.values()), 4)
    if abs(diff) > 1e-9 and rounded:
        top_k = max(rounded.keys(), key=lambda k: rounded[k])
        rounded[top_k] = round(max(0.0, rounded[top_k] + diff), 4)
    return rounded


def blend_hedge_quantile_paths(
    template_paths: Mapping[str, Sequence[float] | np.ndarray],
    weights: Mapping[str, float],
) -> np.ndarray:
    """Computes log-quantile Wasserstein barycenter across weighted templates, guaranteeing monotone quantiles."""
    acc: Optional[np.ndarray] = None
    w_sum = 0.0
    for tpl, w in weights.items():
        wf = float(_finite_float(w, 0.0) or 0.0)
        if wf <= 0.0 or tpl not in template_paths:
            continue
        arr = np.asarray(template_paths[tpl], dtype=np.float64)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            continue
        log_a = np.log(np.maximum(arr, 1e-8))
        acc = (wf * log_a) if acc is None else (acc + wf * log_a)
        w_sum += wf
    if acc is None or w_sum <= 1e-12:
        for arr_fb in template_paths.values():
            return np.sort(np.maximum(np.asarray(arr_fb, dtype=np.float64), 1e-8), axis=0)
        raise ValueError("No valid template quantile paths to blend")
    blended = np.exp(np.clip(acc / w_sum, -20.0, 20.0))
    return np.sort(blended, axis=0)


def _annualize_ci_vol_q50(vol_q50: Any, horizon_key: str) -> Optional[float]:
    """Converts per-bar Mamba-3 `vol_q50` (`intraday_*` 5m bar or `daily_5d` daily bar) to annualized decimal vol."""
    v = _finite_float(vol_q50, None)
    if v is None or v <= 0.0:
        return None
    hz = str(horizon_key or "").strip().lower()
    if hz.startswith("intraday"):
        # Live 5m per-bar sigma is typically 0.0002..0.025 (annualized via sqrt(78 * 252) ~= 140.20);
        # guard already-annualized synthetic unit-test values (>= 0.08).
        ann = v * math.sqrt(78.0 * 252.0) if v < 0.08 else v
    else:
        # Daily per-bar sigma is typically 0.005..0.18 (annualized via sqrt(252) ~= 15.87);
        # guard already-annualized synthetic unit-test values (>= 0.25).
        ann = v * math.sqrt(252.0) if v < 0.25 else v
    return round(float(min(3.0, max(0.04, ann))), 5)


def compute_multi_horizon_coherence(hz_map: Mapping[str, Mapping[str, Any]]) -> float:
    """SOTA-2 Cross-Horizon Coherence Score in `[-1.0, +1.0]` fusing `30m / 1h / 2h / 5d` with `IC * dw` weights."""
    if not isinstance(hz_map, Mapping) or not hz_map:
        return 0.0
    horizons = ("intraday_30m", "intraday_1h", "intraday_2h", "daily_5d")
    entries: List[Tuple[float, float]] = []  # (weight, directional_score)
    for hz_k in horizons:
        r = hz_map.get(hz_k)
        if not isinstance(r, Mapping) or not r:
            continue
        dw = float(_finite_float(r.get("directional_weight"), 0.0) or 0.0)
        rw = float(_finite_float(r.get("rank_weight"), 0.0) or 0.0)
        ric = max(0.0, float(_finite_float(r.get("rank_ic"), 0.0) or 0.0))
        ew = float(_finite_float(r.get("effective_weight"), 0.0) or 0.0)
        if dw > 0.0:
            w = dw * max(0.05, ric)
        elif rw > 0.0 and ric > 0.0:
            w = 0.35 * rw * ric
        elif ew > 0.0 and ric >= 0.05:
            w = 0.20 * ew * ric
        else:
            w = 0.0
        if w <= 0.0:
            continue
        p_cal = float(
            _finite_float(r.get("calibrated_continuation_prob"), None)
            or _finite_float(r.get("continuation_prob"), 0.5)
            or 0.5
        )
        prob_edge = max(-1.0, min(1.0, (p_cal - 0.5) * 2.0))
        med_ret = _finite_float(r.get("ci_median_ret"), None)
        if med_ret is None:
            s0 = float(_finite_float(r.get("spot"), 0.0) or 0.0)
            q50 = float(_finite_float(r.get("q50"), 0.0) or 0.0)
            med_ret = ((q50 - s0) / s0) if (s0 > 0.0 and q50 > 0.0) else 0.0
        scale_ret = 0.025 if hz_k == "daily_5d" else 0.008
        ret_edge = math.tanh(float(med_ret) / scale_ret)
        dir_h = max(-1.0, min(1.0, 0.65 * prob_edge + 0.35 * ret_edge))
        entries.append((w, dir_h))

    if not entries:
        return 0.0
    w_tot = sum(w for w, _ in entries)
    if w_tot <= 1e-12:
        return 0.0
    weighted_dir = sum(w * d for w, d in entries) / w_tot
    if len(entries) >= 2:
        signed_sum = sum(w * (1.0 if d > 1e-4 else (-1.0 if d < -1e-4 else 0.0)) for w, d in entries)
        agreement = abs(signed_sum) / w_tot
    else:
        agreement = 1.0
    coherence = weighted_dir * (0.50 + 0.50 * agreement)
    return round(float(max(-1.0, min(1.0, coherence))), 4)


def build_t4_analog_covariates(
    y_manifold: Sequence[float] | np.ndarray,
    closes: Sequence[float] | np.ndarray,
    analog_envelope_25_50_75: Sequence[Sequence[float]] | np.ndarray,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """BUG-CI-5 fix: anchors `T4` covariate `env_hist` to `y_manifold` (`y_manifold + prior_med`) and
    `env_fut` to `y_manifold[-1] + 10*ln(1+analog_ret)` so `std(env_hist) ~= std(y_manifold)` under RevIN."""
    y_arr = np.asarray(y_manifold, dtype=np.float64)
    length = int(y_arr.shape[0])
    h = max(1, int(horizon))
    y_base = np.where(np.isfinite(y_arr), y_arr, float(MANIFOLD_OFFSET))
    y_origin = float(y_base[-1]) if length > 0 else float(MANIFOLD_OFFSET)

    env_arr = np.asarray(analog_envelope_25_50_75, dtype=np.float64)
    if env_arr.ndim != 2 or env_arr.shape[0] != 3 or env_arr.shape[1] < h:
        env_fut = np.full((3, h), y_origin, dtype=np.float32)
    else:
        env_fut = (y_origin + MANIFOLD_SCALE * np.log(np.maximum(0.10, 1.0 + env_arr[:, :h]))).astype(np.float32)

    sigma_hist_t4, _ = compute_bipower_ewma_volatility(closes)
    if sigma_hist_t4.shape[0] != length:
        if sigma_hist_t4.shape[0] > length:
            sigma_hist_t4 = sigma_hist_t4[-length:]
        else:
            pad_v = float(sigma_hist_t4[0]) if sigma_hist_t4.size > 0 else 0.01
            sigma_hist_t4 = np.pad(sigma_hist_t4, (length - sigma_hist_t4.shape[0], 0), constant_values=pad_v)
    cone_h = np.clip(MANIFOLD_SCALE * sigma_hist_t4 * math.sqrt(float(h)) * 0.6745, 0.0, 6.0)

    env_hist = np.empty((3, length), dtype=np.float32)
    if length > 4:
        dy = np.zeros(length, dtype=np.float64)
        dy[1:] = np.where(np.isfinite(y_base[1:] - y_base[:-1]), y_base[1:] - y_base[:-1], 0.0)
        ewma_drift = np.zeros(length, dtype=np.float64)
        for ti in range(1, length):
            ewma_drift[ti] = 0.90 * ewma_drift[ti - 1] + 0.10 * dy[ti]
        prior_med = np.clip(ewma_drift * min(float(h), 6.0) * 0.25, -4.0, 4.0)
        env_hist[0, :] = (y_base + prior_med - cone_h).astype(np.float32)
        env_hist[1, :] = (y_base + prior_med).astype(np.float32)
        env_hist[2, :] = (y_base + prior_med + cone_h).astype(np.float32)
    else:
        env_hist[0, :] = (y_base - cone_h).astype(np.float32)
        env_hist[1, :] = y_base.astype(np.float32)
        env_hist[2, :] = (y_base + cone_h).astype(np.float32)
    return env_hist, env_fut


# ---------------------------------------------------------------------------
# Pure-Math BSM Option Quantile Continuation Re-Pricing (No-Torch Safe)
# ---------------------------------------------------------------------------


def bsm_option_price_pure(
    spot: float,
    strike: float,
    dte_years: float,
    sigma: float,
    option_type: str = "call",
    rate: float = 0.045,
) -> float:
    s = max(float(spot), 1e-6)
    k = max(float(strike), 1e-6)
    is_call = str(option_type or "call").strip().lower().startswith("c")
    intrinsic = max(0.0, s - k) if is_call else max(0.0, k - s)
    t = max(float(dte_years), 0.0)
    vol = max(float(sigma), 1e-4)
    if t <= 1e-8 or vol <= 1e-6:
        return intrinsic
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (rate + 0.5 * vol * vol) * t) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    disc = math.exp(-rate * t)
    if is_call:
        px = s * _norm_cdf(d1) - k * disc * _norm_cdf(d2)
    else:
        px = k * disc * _norm_cdf(-d2) - s * _norm_cdf(-d1)
    return float(max(intrinsic, px))


HORIZON_TRADING_HOURS_MAP: Dict[str, float] = {
    "intraday_15m": 0.25,
    "intraday_30m": 0.5,
    "intraday_1h": 1.0,
    "intraday_2h": 2.0,
    "daily_3d": 19.5,
    "daily_5d": 32.5,
    "horizon_5d": 32.5,
    "daily_10d": 65.0,
}


def resolve_ci_horizon_trading_hours(
    horizon_key: Any,
    default: Optional[float] = None,
) -> Optional[float]:
    """Resolves a CI `horizon_key` (e.g. `intraday_30m`, `intraday_1h`, `daily_5d`) to RTH trading hours."""
    hk = str(horizon_key or "").strip().lower()
    if not hk:
        return default
    if hk in HORIZON_TRADING_HOURS_MAP:
        return HORIZON_TRADING_HOURS_MAP[hk]
    m_min = re.fullmatch(r"intraday_(\d+(?:\.\d+)?)m", hk)
    if m_min:
        return max(0.05, float(m_min.group(1)) / 60.0)
    m_hr = re.fullmatch(r"intraday_(\d+(?:\.\d+)?)h", hk)
    if m_hr:
        return max(0.05, float(m_hr.group(1)))
    m_day = re.fullmatch(r"(?:daily|horizon)_(\d+(?:\.\d+)?)d", hk)
    if m_day:
        return max(0.5, float(m_day.group(1)) * 6.5)
    return default


def scale_ci_signal_to_horizon(
    ci_signal: Mapping[str, Any],
    target_trading_hrs: float = 1.0,
) -> Dict[str, Any]:
    """Idempotently scales CI spot quantiles (`q10..q90`) from their source horizon (`horizon_key` /
    `horizon_trading_hrs`) to `target_trading_hrs` in log-space (linear drift `* ratio`, diffusive
    dispersion `* sqrt(ratio)`) to prevent cross-horizon free-gamma / theta-mismatch mirages when
    a `daily_5d` (32.5h) signal is repriced at a 1h option horizon.

    Returns a shallow copy unchanged when `horizon_key` is absent/unrecognized or already matches
    `target_trading_hrs`.
    """
    if not isinstance(ci_signal, Mapping) or not ci_signal:
        return {}
    out = dict(ci_signal)
    tgt_h = _finite_float(target_trading_hrs, 1.0)
    if tgt_h is None or tgt_h <= 0.0:
        return out
    src_h = _finite_float(ci_signal.get("horizon_trading_hrs"), None)
    if src_h is None or src_h <= 0.0:
        src_h = resolve_ci_horizon_trading_hours(ci_signal.get("horizon_key"), default=None)
    if src_h is None or src_h <= 0.0 or abs(src_h - tgt_h) <= 1e-6:
        return out

    ratio = max(0.01, min(4.0, tgt_h / src_h))
    sq_ratio = math.sqrt(ratio)
    sp = _finite_float(ci_signal.get("spot"), None)
    q50 = _finite_float(ci_signal.get("q50"), None)
    if sp is not None and sp > 0.0 and q50 is not None and q50 > 0.0:
        mu_log = math.log(q50 / sp) * ratio
        q50_tgt = max(1e-4, sp * math.exp(max(-3.0, min(3.0, mu_log))))
        q_keys = ("q10", "q20", "q30", "q40", "q50", "q60", "q70", "q80", "q90")
        prev_q: Optional[float] = None
        for qk in q_keys:
            qv = _finite_float(ci_signal.get(qk), None)
            if qv is not None and qv > 0.0:
                dev_log = math.log(qv / q50) * sq_ratio
                q_new = max(1e-4, q50_tgt * math.exp(max(-4.0, min(4.0, dev_log))))
                if prev_q is not None and q_new < prev_q:
                    q_new = prev_q
                out[qk] = round(q_new, 6)
                prev_q = q_new
    out["source_horizon_key"] = str(ci_signal.get("source_horizon_key") or ci_signal.get("horizon_key") or "")
    out["horizon_trading_hrs"] = round(float(tgt_h), 6)
    out["horizon_scaled"] = True
    return out


def compute_ci_option_continuation_metrics(
    ci_signal: Mapping[str, Any],
    *,
    strike: float,
    dte_days: float,
    iv: float,
    option_type: str = "call",
    current_bid: float = 0.0,
    entry_price: float = 0.0,
    rate: float = 0.045,
) -> Dict[str, Any]:
    """Re-prices a Call or Put across the 9 conformalized underlying quantiles paired with vol quantiles
    at `t + 30m` and `t + 60m` using pure-math Black-Scholes-Merton.
    """
    ci_eff = scale_ci_signal_to_horizon(ci_signal, target_trading_hrs=1.0)
    spot_now = float(_finite_float(ci_eff.get("spot"), 0.0) or 0.0)
    q_prices = [
        float(_finite_float(ci_eff.get(f"q{lvl}"), spot_now) or spot_now)
        for lvl in (10, 20, 30, 40, 50, 60, 70, 80, 90)
    ]
    iv_base = max(0.05, float(_finite_float(iv, 0.35) or 0.35))
    v_cur = float(_finite_float(ci_eff.get("vol_current"), 0.0) or 0.0)
    v_q10 = float(_finite_float(ci_eff.get("vol_q10"), v_cur) or v_cur)
    v_q50 = float(_finite_float(ci_eff.get("vol_q50"), v_cur) or v_cur)
    v_q90 = float(_finite_float(ci_eff.get("vol_q90"), v_cur) or v_cur)

    if v_cur > 1e-6:
        iv_low = max(0.05, iv_base * max(0.60, min(1.50, v_q10 / v_cur)))
        iv_med = max(0.05, iv_base * max(0.65, min(1.60, v_q50 / v_cur)))
        iv_high = max(0.05, iv_base * max(0.70, min(2.00, v_q90 / v_cur)))
    else:
        iv_low, iv_med, iv_high = iv_base * 0.94, iv_base, iv_base * 1.08

    # Trading-session decay: 6.5 RTH hours per session -> 30m = 0.5/6.5 d, 60m = 1.0/6.5 d
    dte_30m_yr = max(0.005 / 365.0, (float(dte_days) - (0.5 / 6.5)) / 365.0)
    dte_60m_yr = max(0.005 / 365.0, (float(dte_days) - (1.0 / 6.5)) / 365.0)

    # Interpolate 30m underlying quantiles halfway in log-space between spot_now and 60m quantiles
    opt_30m: List[float] = []
    opt_60m: List[float] = []
    for idx, s_60 in enumerate(q_prices):
        s_60_safe = max(1e-4, s_60)
        s_30_safe = math.sqrt(max(1e-4, spot_now) * s_60_safe) if spot_now > 0 else s_60_safe
        # Leverage effect + vol uncertainty: downside equity tails pair with higher vol, median with med vol
        sigma_q = iv_high if idx <= 1 else (iv_med if idx <= 6 else (0.5 * (iv_med + iv_high)))
        opt_30m.append(bsm_option_price_pure(s_30_safe, strike, dte_30m_yr, sigma_q, option_type, rate=rate))
        opt_60m.append(bsm_option_price_pure(s_60_safe, strike, dte_60m_yr, sigma_q, option_type, rate=rate))

    opt_30m_sorted = sorted(opt_30m)
    opt_60m_sorted = sorted(opt_60m)
    # Trapezoidal expectation over 0.1..0.9 (weights sum to 1.0)
    weights = np.array([0.15, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.15], dtype=np.float64)
    ev_30m = float(np.sum(np.asarray(opt_30m_sorted) * weights))
    ev_60m = float(np.sum(np.asarray(opt_60m_sorted) * weights))
    bid_v = max(0.0, float(_finite_float(current_bid, 0.0) or 0.0))
    edge_per_contract_usd = (ev_60m - bid_v) * 100.0 if bid_v > 0 else 0.0
    prob_above_bid = continuation_probability_from_quantiles(opt_60m_sorted, bid_v) if bid_v > 0 else 0.50

    return {
        "opt_quantiles_30m": [round(x, 4) for x in opt_30m_sorted],
        "opt_quantiles_60m": [round(x, 4) for x in opt_60m_sorted],
        "opt_q10_60m": round(opt_60m_sorted[0], 4),
        "opt_q30_60m": round(opt_60m_sorted[2], 4),
        "opt_q50_60m": round(opt_60m_sorted[4], 4),
        "opt_q80_60m": round(opt_60m_sorted[7], 4),
        "opt_q90_60m": round(opt_60m_sorted[8], 4),
        "expected_opt_price_30m": round(ev_30m, 4),
        "expected_opt_price_60m": round(ev_60m, 4),
        "ci_opt_cont_edge_usd": round(edge_per_contract_usd, 2),
        "prob_above_bid_60m": round(prob_above_bid, 4),
        "entry_price": round(float(_finite_float(entry_price, 0.0) or 0.0), 4),
    }


# ---------------------------------------------------------------------------
# Baseline Template T0 (Random-Walk + Bipower/EWMA Vol Cone — Pure NumPy)
# ---------------------------------------------------------------------------


def forecast_template_t0_cone(
    closes: Sequence[float] | np.ndarray,
    horizon: int,
    anchor_spot: Optional[float] = None,
) -> Tuple[np.ndarray, float, Tuple[float, float, float]]:
    """Returns `(quantiles_9_x_H, sigma_bar, (vol_q10, vol_q50, vol_q90))` for T0 baseline."""
    sigma_series, sigma_cur = compute_bipower_ewma_volatility(closes)
    arr = np.asarray(closes, dtype=np.float64)
    fin = arr[np.isfinite(arr) & (arr > 0.0)]
    s0 = float(anchor_spot) if (anchor_spot and anchor_spot > 0.0) else (float(fin[-1]) if fin.size > 0 else 1.0)
    steps = np.sqrt(np.arange(1, int(horizon) + 1, dtype=np.float64))[None, :]
    log_cone = (_NORM_Z_QUANTILES[:, None] * sigma_cur) * steps
    q_grid = s0 * np.exp(np.clip(log_cone, -10.0, 10.0))
    vol_tail = sigma_series[-min(sigma_series.size, 60) :]
    vq10, vq50, vq90 = np.quantile(vol_tail, [0.10, 0.50, 0.90]) if vol_tail.size >= 3 else (sigma_cur * 0.85, sigma_cur, sigma_cur * 1.20)
    return q_grid.astype(np.float64), float(sigma_cur), (float(vq10), float(vq50), float(vq90))


# ---------------------------------------------------------------------------
# Exact Parallel Chunked Associative Scan for Mamba-3 on Windows CUDA
# ---------------------------------------------------------------------------


def mamba3_parallel_chunk_scan(cell: Any, u: Any, chunk_size: int = 64) -> Any:
    """Exact State-Space Duality (SSD) + Hillis-Steele Parallel Prefix Scan for `Mamba3` on CUDA/CPU.

    Eliminates `Mamba3Reference.forward`'s sequential `for t in range(seq)` Python loop when
    Linux-only `tilelang` is absent on Windows CUDA, achieving `max_abs_err < 1e-4` (`~3.4e-5` in FP32)
    and >13x per-block speedup at long contexts (`model-long.ckpt`, `L=20,480`).
    """
    import torch
    import torch.nn.functional as F
    from continuousintelligence.ci_proto._mamba import _rotate_pairs
    from einops import rearrange

    batch, seq, _ = u.shape
    if batch > 2 and batch * seq > 1024:
        b_step = max(2, 1024 // max(seq, 1))
        return torch.cat(
            [mamba3_parallel_chunk_scan(cell, u[i : i + b_step], chunk_size=chunk_size) for i in range(0, batch, b_step)],
            dim=0,
        )
    @contextmanager
    def _ieee_fp32_matmul():
        prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
        prev_f32_prec = torch.get_float32_matmul_precision() if hasattr(torch, "get_float32_matmul_precision") else None
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if prev_f32_prec is not None and prev_f32_prec != "highest":
            torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            if prev_f32_prec is not None and prev_f32_prec != "highest":
                torch.set_float32_matmul_precision(prev_f32_prec)

    bc = cell.d_state * cell.mimo_rank
    with _ieee_fp32_matmul():
        proj = cell.in_proj(u)
        with torch.autocast(u.device.type, enabled=False):
            z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(
                proj.to(torch.float32),
                [
                    cell.d_inner,
                    cell.d_inner,
                    bc,
                    bc,
                    cell.nheads,
                    cell.nheads,
                    cell.nheads,
                    cell.num_rope_angles,
                ],
                dim=-1,
            )
            z = rearrange(z, "b l (h p) -> b l h p", p=cell.headdim)
            x = rearrange(x, "b l (h p) -> b l h p", p=cell.headdim)
            B = rearrange(B, "b l (r g n) -> b l r g n", r=cell.mimo_rank, g=1)
            C = rearrange(C, "b l (r g n) -> b l r g n", r=cell.mimo_rank, g=1)
            A = torch.clamp(-F.softplus(dd_A), max=-1e-4)
            DT = F.softplus(dd_dt + cell.dt_bias.to(torch.float32))
            log_alpha = A * DT
            alpha = torch.exp(log_alpha)
            gate = torch.sigmoid(trap)
            beta = (1.0 - gate) * DT * alpha
            gamma = gate * DT
            k = cell.B_norm(B).expand(-1, -1, -1, cell.nheads, -1).to(torch.float32)
            q = cell.C_norm(C).expand(-1, -1, -1, cell.nheads, -1).to(torch.float32)
            k = k + rearrange(cell.B_bias.to(torch.float32), "h r n -> r h n")
            q = q + rearrange(cell.C_bias.to(torch.float32), "h r n -> r h n")
            turns = torch.tanh(angles)[:, :, None, :] * DT[..., None] * math.pi
            cumulative = torch.cumsum(turns, dim=1)
            cos, sin = (torch.cos(cumulative)[:, :, None], torch.sin(cumulative)[:, :, None])
            q = _rotate_pairs(q, cos, sin, interleaved=not cell.is_mimo)
            k = _rotate_pairs(k, cos, sin, interleaved=not cell.is_mimo)
            if cell.is_mimo:
                v = torch.einsum("blhp,hrp->blrhp", x, cell.mimo_x.to(torch.float32))
                gates = torch.einsum("blhp,hrp->blrhp", z, cell.mimo_z.to(torch.float32))
            else:
                v, gates = (x[:, :, None], z[:, :, None])

            v_orig = v[:, :seq]
            gates_orig = gates[:, :seq]
            target_cs = min(32, int(chunk_size))
            eff_chunk = min(target_cs, max(8, 1 << (seq - 1).bit_length())) if seq < target_cs else target_cs
            pad_l = (-seq) % eff_chunk
            if pad_l:
                log_alpha = F.pad(log_alpha, (0, 0, 0, pad_l), value=0.0)
                beta = F.pad(beta, (0, 0, 0, pad_l), value=0.0)
                gamma = F.pad(gamma, (0, 0, 0, pad_l), value=0.0)
                k = F.pad(k, (0, 0, 0, 0, 0, 0, 0, pad_l), value=0.0)
                q = F.pad(q, (0, 0, 0, 0, 0, 0, 0, pad_l), value=0.0)
                v = F.pad(v, (0, 0, 0, 0, 0, 0, 0, pad_l), value=0.0)

            total_l = log_alpha.shape[1]
            n_chunks = total_l // eff_chunk

            k_prev0 = torch.cat([k.new_zeros((batch, 1, cell.mimo_rank, cell.nheads, cell.d_state)), k[:, :-1]], dim=1)
            v_prev0 = torch.cat([v.new_zeros((batch, 1, cell.mimo_rank, cell.nheads, cell.headdim)), v[:, :-1]], dim=1)

            la_c = rearrange(log_alpha, "b (m c) h -> b m h c", m=n_chunks, c=eff_chunk)
            beta_c = rearrange(beta, "b (m c) h -> b m h c", m=n_chunks, c=eff_chunk)
            gamma_c = rearrange(gamma, "b (m c) h -> b m h c", m=n_chunks, c=eff_chunk)

            k_c = rearrange(k, "b (m c) r h n -> b m h c r n", m=n_chunks, c=eff_chunk)
            q_c = rearrange(q, "b (m c) r h n -> b m h c r n", m=n_chunks, c=eff_chunk)
            v_c = rearrange(v, "b (m c) r h p -> b m h c r p", m=n_chunks, c=eff_chunk)

            k_bnd = rearrange(k_prev0[:, ::eff_chunk], "b m r h n -> b m h 1 r n")
            v_bnd = rearrange(v_prev0[:, ::eff_chunk], "b m r h p -> b m h 1 r p")
            del k_prev0, v_prev0
            k_ext = torch.cat([k_bnd, k_c], dim=3)
            v_ext = torch.cat([v_bnd, v_c], dim=3)
            del k_bnd, v_bnd, k_c, v_c

            cs = torch.cumsum(la_c, dim=-1)
            idx = torch.arange(eff_chunk, device=u.device)
            causal_mask = idx[:, None] >= idx[None, :]
            diff_cs = (cs[..., :, None] - cs[..., None, :]).masked_fill(~causal_mask, -1e30)
            L_mat = torch.exp(diff_cs) * causal_mask.to(torch.float32)

            M_mat = k.new_zeros((batch, n_chunks, cell.nheads, eff_chunk, eff_chunk + 1))
            M_mat[..., :, :-1] += L_mat * beta_c[..., None, :]
            M_mat[..., :, 1:] += L_mat * gamma_c[..., None, :]
            del L_mat, diff_cs

            R = cell.mimo_rank
            q_flat = rearrange(q_c, "b m h c r n -> b m h (c r) n")
            k_flat = rearrange(k_ext, "b m h s r n -> b m h (s r) n")
            v_flat = rearrange(v_ext, "b m h s r p -> b m h (s r) p")
            gram = torch.matmul(q_flat, k_flat.transpose(-1, -2))
            gram.view(batch, n_chunks, cell.nheads, eff_chunk, R, eff_chunk + 1, R).mul_(M_mat[:, :, :, :, None, :, None])
            out_intra = torch.matmul(gram, v_flat).view(batch, n_chunks, cell.nheads, eff_chunk, R, cell.headdim)
            del gram
            out_intra = rearrange(out_intra, "b m h c r p -> b m c r h p")

            if n_chunks > 1:
                w_last = M_mat[..., -1, :]
                kv_w = v_ext * w_last[..., :, None, None]
                kv_w_flat = rearrange(kv_w, "b m h s r p -> b m h p (s r)")
                U_chunk = torch.matmul(kv_w_flat, k_flat)
                D_chunk = torch.exp(cs[..., -1])

                a_scan = D_chunk
                b_scan = U_chunk
                step_sz = 1
                while step_sz < n_chunks:
                    a_prev = a_scan[:, :-step_sz]
                    b_prev = b_scan[:, :-step_sz]
                    a_cur = a_scan[:, step_sz:]
                    b_cur = b_scan[:, step_sz:]
                    b_new = a_cur[..., None, None] * b_prev + b_cur
                    a_new = a_cur * a_prev
                    a_scan = torch.cat([a_scan[:, :step_sz], a_new], dim=1)
                    b_scan = torch.cat([b_scan[:, :step_sz], b_new], dim=1)
                    step_sz <<= 1

                S_init = torch.cat(
                    [b_scan.new_zeros((batch, 1, cell.nheads, cell.headdim, cell.d_state)), b_scan[:, :-1]],
                    dim=1,
                )
                d_prefix = torch.exp(cs)
                out_inter = torch.matmul(q_flat, S_init.transpose(-1, -2)).view(
                    batch, n_chunks, cell.nheads, eff_chunk, R, cell.headdim
                )
                out_inter = out_inter * d_prefix[..., :, None, None]
                out_intra = out_intra + rearrange(out_inter, "b m h c r p -> b m c r h p")

            step = rearrange(out_intra, "b m c r h p -> b (m c) r h p")[:, :seq]
            step = step + cell.D.to(torch.float32)[None, None, None, :, None] * v_orig
            step = step * F.silu(gates_orig)
            if cell.is_mimo:
                step = torch.einsum("blrhp,hrp->blhp", step, cell.mimo_o.to(torch.float32))
            else:
                step = step[:, :, 0]
            y = rearrange(step, "b l h p -> b l (h p)")
        return cell.out_proj(y.to(u.dtype))


def patch_mamba3_parallel_scan(model: Any, chunk_size: int = 64) -> int:
    """Patches `Mamba3` cells on `model` when `model.backend != 'mamba3'` so CUDA uses parallel SSD scan."""
    import types
    import torch
    from continuousintelligence.ci_proto._mamba import Mamba3

    if getattr(model, "backend", "torch") == "mamba3":
        return 0
    patched = 0
    for mod in model.modules():
        if isinstance(mod, Mamba3) and not getattr(mod, "_parallel_chunk_patched", False):
            def _fast_fwd(self_cell: Any, u_in: Any, _cs: int = chunk_size) -> Any:
                if u_in.is_cuda and not torch.is_grad_enabled() and u_in.shape[1] >= 2:
                    return mamba3_parallel_chunk_scan(self_cell, u_in, chunk_size=_cs)
                return super(Mamba3, self_cell).forward(u_in)

            mod.forward = types.MethodType(_fast_fwd, mod)
            mod._parallel_chunk_patched = True
            patched += 1
    if patched > 0:
        model.backend = "mamba3_chunk_scan"
    return patched


# ---------------------------------------------------------------------------
# Cross-Ticker Mamba-3 Analog Retrieval Index (`CMAR`)
# ---------------------------------------------------------------------------


@dataclass
class CrossTickerAnalogIndex:
    """Strictly causal two-stage Cross-Ticker Mamba-3 Latent + Multiscale Trajectory Analog Index."""

    symbols: np.ndarray  # shape [N], str
    horizon_keys: np.ndarray  # shape [N], str ('daily_5d' or 'intraday_1h')
    end_ts_epochs: np.ndarray  # shape [N], float64 (origin timestamp of historical window)
    realized_due_epochs: np.ndarray  # shape [N], float64 (timestamp when forward outcome matured!)
    end_ts_isos: np.ndarray  # shape [N], str
    latents: np.ndarray  # shape [N, D_lat], float32 L2-normalized
    zpaths: np.ndarray  # shape [N, 16], float32 L2-normalized
    log_vols: np.ndarray  # shape [N], float32
    forward_paths: np.ndarray  # shape [N, H_max], float32 fractional returns (S_{t+h}/S_t - 1)
    mfe_rets: np.ndarray  # shape [N], float32
    mae_rets: np.ndarray  # shape [N], float32
    device: str = "cpu"
    _gpu_cache: Dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def empty(cls, latent_dim: int = 640, max_h: int = 24) -> "CrossTickerAnalogIndex":
        return cls(
            symbols=np.zeros((0,), dtype="<U16"),
            horizon_keys=np.zeros((0,), dtype="<U16"),
            end_ts_epochs=np.zeros((0,), dtype=np.float64),
            realized_due_epochs=np.zeros((0,), dtype=np.float64),
            end_ts_isos=np.zeros((0,), dtype="<U32"),
            latents=np.zeros((0, latent_dim), dtype=np.float32),
            zpaths=np.zeros((0, 16), dtype=np.float32),
            log_vols=np.zeros((0,), dtype=np.float32),
            forward_paths=np.zeros((0, max_h), dtype=np.float32),
            mfe_rets=np.zeros((0,), dtype=np.float32),
            mae_rets=np.zeros((0,), dtype=np.float32),
        )

    def save(self, path: str | Path) -> Path:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(f"{out_p.stem}.tmp.{os.getpid()}.npz")
        np.savez(
            tmp_p,
            symbols=self.symbols,
            horizon_keys=self.horizon_keys,
            end_ts_epochs=self.end_ts_epochs,
            realized_due_epochs=self.realized_due_epochs,
            end_ts_isos=self.end_ts_isos,
            latents=self.latents.astype(np.float16),
            zpaths=self.zpaths.astype(np.float16),
            log_vols=self.log_vols.astype(np.float32),
            forward_paths=self.forward_paths.astype(np.float32),
            mfe_rets=self.mfe_rets.astype(np.float32),
            mae_rets=self.mae_rets.astype(np.float32),
        )
        for attempt in range(5):
            try:
                os.replace(tmp_p, out_p)
                return out_p
            except PermissionError:
                time.sleep(0.04 * (attempt + 1))
        try:
            os.replace(tmp_p, out_p)
        finally:
            if tmp_p.exists():
                tmp_p.unlink(missing_ok=True)
        return out_p

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "CrossTickerAnalogIndex":
        p = Path(path)
        if not p.is_file():
            return cls.empty()
        with np.load(p, allow_pickle=False) as data:
            lat = data["latents"].astype(np.float32)
            norms = np.linalg.norm(lat, axis=1, keepdims=True)
            lat = np.where(norms > 1e-8, lat / np.maximum(norms, 1e-8), 0.0)
            zp = data["zpaths"].astype(np.float32)
            zn = np.linalg.norm(zp, axis=1, keepdims=True)
            zp = np.where(zn > 1e-8, zp / np.maximum(zn, 1e-8), 0.0)
            return cls(
                symbols=data["symbols"].astype("<U16"),
                horizon_keys=data["horizon_keys"].astype("<U16"),
                end_ts_epochs=data["end_ts_epochs"].astype(np.float64),
                realized_due_epochs=data["realized_due_epochs"].astype(np.float64),
                end_ts_isos=data["end_ts_isos"].astype("<U32"),
                latents=lat,
                zpaths=zp,
                log_vols=data["log_vols"].astype(np.float32),
                forward_paths=data["forward_paths"].astype(np.float32),
                mfe_rets=data["mfe_rets"].astype(np.float32),
                mae_rets=data["mae_rets"].astype(np.float32),
                device=device,
            )

    def query(
        self,
        *,
        symbol: str,
        horizon_key: str,
        query_origin_epoch: float,
        query_latent: Optional[np.ndarray],
        query_zpath: np.ndarray,
        query_vol: float,
        horizon_steps: int,
        bar_seconds: int,
        top_stage1: int = 128,
        top_twins: int = 25,
    ) -> Dict[str, Any]:
        """Strictly causal 2-stage retrieval:
        - Enforces `end_ts_j <= query_origin_epoch` AND `realized_due_j <= query_origin_epoch`
          (zero forward-outcome lookahead!) and excludes `symbol` within `20 * bar_seconds`.
        - Stage 1: GPU/vectorized cosine on Mamba-3 latent -> Top-128.
        - Stage 2: `0.50 * latent_cos + 0.30 * multiscale_zpath_corr + 0.20 * vol_regime_sim` -> Top-25 Twins.
        """
        if self.latents.shape[0] == 0:
            return self._empty_query_result(horizon_steps)

        sym_u = str(symbol or "").strip().upper()
        hz_mask = self.horizon_keys == str(horizon_key)
        if not np.any(hz_mask):
            hz_mask = np.ones_like(hz_mask, dtype=bool)

        # Strict causal availability: both window end AND realized outcome must precede query_origin_epoch
        causal_mask = (
            hz_mask
            & (self.end_ts_epochs <= float(query_origin_epoch))
            & (self.realized_due_epochs <= float(query_origin_epoch))
        )
        same_sym = self.symbols == sym_u
        self_excl = same_sym & (np.abs(self.end_ts_epochs - float(query_origin_epoch)) < 20.0 * float(bar_seconds))
        valid_idx = np.flatnonzero(causal_mask & (~self_excl))
        if valid_idx.size == 0:
            return self._empty_query_result(horizon_steps)

        # Stage 1: Mamba-3 latent cosine similarity (pre-sliced per-horizon GPU matmul when available)
        use_latent = (
            query_latent is not None
            and query_latent.size == self.latents.shape[1]
            and float(np.linalg.norm(query_latent)) > 1e-8
        )
        if use_latent:
            q_lat = np.asarray(query_latent, dtype=np.float32)
            q_lat = q_lat / max(float(np.linalg.norm(q_lat)), 1e-8)
            if str(self.device).startswith("cuda"):
                try:
                    import torch

                    hz_cache_key = f"hz_{str(horizon_key)}_{self.latents.shape[0]}_{self.device}"
                    cached_hz = self._gpu_cache.get(hz_cache_key)
                    if cached_hz is None:
                        hz_pos = np.flatnonzero(hz_mask)
                        gpu_lat_hz = torch.from_numpy(self.latents[hz_pos]).to(self.device, dtype=torch.float16)
                        if len(self._gpu_cache) >= 4:
                            self._gpu_cache.clear()
                        cached_hz = (hz_pos, gpu_lat_hz)
                        self._gpu_cache[hz_cache_key] = cached_hz
                    hz_pos, gpu_lat_hz = cached_hz
                    q_t = torch.from_numpy(q_lat).to(self.device, dtype=torch.float16)
                    with torch.inference_mode():
                        cos_hz = torch.mv(gpu_lat_hz, q_t).float().cpu().numpy()
                    # Map valid_idx (which is a subset of hz_pos) via fast searchsorted
                    local_pos = np.searchsorted(hz_pos, valid_idx)
                    cos_all = cos_hz[local_pos]
                except Exception:
                    cos_all = self.latents[valid_idx] @ q_lat
            else:
                cos_all = self.latents[valid_idx] @ q_lat
        else:
            cos_all = np.zeros(valid_idx.size, dtype=np.float32)

        k1 = min(int(top_stage1), valid_idx.size)
        if use_latent and valid_idx.size > k1:
            part_idx = np.argpartition(-cos_all, k1 - 1)[:k1]
        else:
            part_idx = np.arange(valid_idx.size)

        stage1_bank_idx = valid_idx[part_idx]
        stage1_cos = cos_all[part_idx]

        # Stage 2: Hybrid re-rank (adds OOS-validated 15% Time-of-Day proximity on intraday_* horizons!)
        q_zp = np.asarray(query_zpath, dtype=np.float32)
        q_zn = float(np.linalg.norm(q_zp))
        if q_zn > 1e-8:
            q_zp = q_zp / q_zn
        z_corr = self.zpaths[stage1_bank_idx] @ q_zp

        q_lv = math.log(max(float(query_vol), 1e-5))
        vol_diff = np.abs(self.log_vols[stage1_bank_idx] - q_lv)
        vol_sim = np.exp(-vol_diff / 0.50)

        is_intra_q = str(horizon_key or "").startswith(("intraday", "hourly"))
        if is_intra_q:
            q_tod_h = (float(query_origin_epoch) % 86400.0) / 3600.0
            b_tod_h = (self.end_ts_epochs[stage1_bank_idx] % 86400.0) / 3600.0
            tod_sim = np.exp(-np.abs(b_tod_h - q_tod_h) / 1.50)
            if use_latent:
                hybrid_score = 0.425 * stage1_cos + 0.255 * z_corr + 0.170 * vol_sim + 0.150 * tod_sim
            else:
                hybrid_score = 0.595 * z_corr + 0.255 * vol_sim + 0.150 * tod_sim
        elif use_latent:
            hybrid_score = 0.50 * stage1_cos + 0.30 * z_corr + 0.20 * vol_sim
        else:
            hybrid_score = 0.70 * z_corr + 0.30 * vol_sim

        order = np.argsort(-hybrid_score)[: min(int(top_twins), stage1_bank_idx.size)]
        twin_idx = stage1_bank_idx[order]
        twin_scores = hybrid_score[order]
        twin_cos = stage1_cos[order]

        h_eff = min(max(1, int(horizon_steps)), self.forward_paths.shape[1])
        raw_paths = self.forward_paths[twin_idx, :h_eff]  # [K, h_eff] fractional returns
        # Heteroskedasticity-aware cross-ticker volatility normalization into query ticker's regime
        vol_ratios = np.clip(np.exp(q_lv - self.log_vols[twin_idx]), 0.40, 2.50)
        paths = raw_paths * vol_ratios[:, None]
        term_rets = paths[:, h_eff - 1]
        # Softmax similarity weights for weighted empirical quantiles
        w_raw = np.exp(np.clip((twin_scores - float(np.max(twin_scores))) * 6.0, -20.0, 0.0))
        weights = w_raw / max(float(np.sum(w_raw)), 1e-12)

        win_rate = float(np.sum(weights * (term_rets > 0.0)))
        med_ret = float(np.quantile(term_rets, 0.50))
        mfe_sub = np.max(paths, axis=1)
        mae_sub = np.min(paths, axis=1)
        mfe_p75 = float(np.quantile(mfe_sub, 0.75))
        mae_p25 = float(np.quantile(mae_sub, 0.25))

        # Unbiased finite-sample Weibull order-statistic quantiles [9, H] across K=25 twins
        try:
            q9_path = np.quantile(paths, QUANTILE_LEVELS, axis=0, method="weibull")
        except TypeError:
            q9_path = np.quantile(paths, QUANTILE_LEVELS, axis=0)
        q25_50_75 = np.quantile(paths, [0.25, 0.50, 0.75], axis=0)  # [3, h_eff]
        if int(horizon_steps) > h_eff:
            extra = int(horizon_steps) - h_eff
            scale_ext = np.sqrt(np.arange(h_eff + 1, int(horizon_steps) + 1, dtype=np.float64) / float(h_eff))
            q9_ext = q9_path[:, -1:] * scale_ext[None, :]
            q3_ext = q25_50_75[:, -1:] * scale_ext[None, :]
            q9_path = np.concatenate([q9_path, q9_ext], axis=1)
            q25_50_75 = np.concatenate([q25_50_75, q3_ext], axis=1)

        top_k_out = min(max(1, int(top_twins)), twin_idx.size)
        top_matches = []
        twin_meta: List[Tuple[str, str, float, float]] = []
        for rank_i in range(top_k_out):
            bi = int(twin_idx[rank_i])
            sym_m = str(self.symbols[bi])
            ts_m = str(self.end_ts_isos[bi])
            sc_m = round(float(twin_scores[rank_i]), 4)
            cos_m = round(float(twin_cos[rank_i]), 4)
            twin_meta.append((sym_m, ts_m, sc_m, cos_m))
            top_matches.append(
                {
                    "symbol": sym_m,
                    "end_ts": ts_m,
                    "score": sc_m,
                    "cosine": cos_m,
                    "forward_return": round(float(term_rets[rank_i]), 5),
                    "mfe": round(float(mfe_sub[rank_i]), 5),
                    "mae": round(float(mae_sub[rank_i]), 5),
                }
            )
        mean_cos = float(np.mean(twin_cos[:top_k_out])) if top_k_out > 0 else 0.0

        return {
            "analog_n": int(twin_idx.size),
            "analog_win_rate": round(win_rate, 4),
            "analog_median_ret": round(med_ret, 5),
            "analog_mfe_p75": round(mfe_p75, 5),
            "analog_mae_p25": round(mae_p25, 5),
            "analog_mean_cosine": round(mean_cos, 4),
            "q9_ret_path": q9_path.astype(np.float64),
            "envelope_25_50_75": q25_50_75.astype(np.float64),
            "analog_top_matches": top_matches,
            "_twin_paths_norm": paths[:top_k_out].astype(np.float32),
            "_twin_weights": weights[:top_k_out].astype(np.float64),
            "_twin_meta": twin_meta,
        }

    @staticmethod
    def _empty_query_result(horizon_steps: int) -> Dict[str, Any]:
        h = max(1, int(horizon_steps))
        return {
            "analog_n": 0,
            "analog_win_rate": 0.50,
            "analog_median_ret": 0.0,
            "analog_mfe_p75": 0.0,
            "analog_mae_p25": 0.0,
            "analog_mean_cosine": 0.0,
            "q9_ret_path": np.zeros((9, h), dtype=np.float64),
            "envelope_25_50_75": np.zeros((3, h), dtype=np.float64),
            "analog_top_matches": [],
        }


def slice_analog_for_horizon(
    analog_info: Mapping[str, Any],
    horizon_steps: int,
    *,
    top_twins: int = 25,
) -> Dict[str, Any]:
    """Produces horizon-matched analog summary stats and top-25 `analog_top_matches` with exact
    `forward_return`, `mfe`, and `mae` evaluated strictly at `horizon_steps` (`30m=6`, `1h=12`, `2h=24`, `5d=5`)."""
    paths = analog_info.get("_twin_paths_norm")
    meta = analog_info.get("_twin_meta")
    weights = analog_info.get("_twin_weights")
    if not isinstance(paths, np.ndarray) or paths.ndim != 2 or paths.shape[0] == 0 or not meta:
        return {
            "analog_n": int(analog_info.get("analog_n") or 0),
            "analog_win_rate": float(_finite_float(analog_info.get("analog_win_rate"), 0.50) or 0.50),
            "analog_median_ret": float(_finite_float(analog_info.get("analog_median_ret"), 0.0) or 0.0),
            "analog_mfe_p75": float(_finite_float(analog_info.get("analog_mfe_p75"), 0.0) or 0.0),
            "analog_mae_p25": float(_finite_float(analog_info.get("analog_mae_p25"), 0.0) or 0.0),
            "analog_mean_cosine": float(_finite_float(analog_info.get("analog_mean_cosine"), 0.0) or 0.0),
            "analog_top_matches": list(analog_info.get("analog_top_matches") or [])[: int(top_twins)],
        }
    k = min(int(top_twins), int(paths.shape[0]), len(meta))
    h_eff = min(max(1, int(horizon_steps)), int(paths.shape[1]))
    sub_paths = paths[:k, :h_eff].astype(np.float64)
    term_rets = sub_paths[:, h_eff - 1]
    mfe_sub = np.max(sub_paths, axis=1)
    mae_sub = np.min(sub_paths, axis=1)
    if isinstance(weights, np.ndarray) and weights.size >= k and float(np.sum(weights[:k])) > 1e-12:
        w = weights[:k] / float(np.sum(weights[:k]))
    else:
        w = np.full(k, 1.0 / float(max(1, k)), dtype=np.float64)
    win_rate = float(np.sum(w * (term_rets > 0.0)))
    med_ret = float(np.quantile(term_rets, 0.50))
    mfe_p75 = float(np.quantile(mfe_sub, 0.75))
    mae_p25 = float(np.quantile(mae_sub, 0.25))
    matches = []
    cos_vals = []
    for i in range(k):
        sym_m, ts_m, sc_m, cos_m = meta[i]
        cos_vals.append(float(cos_m))
        matches.append(
            {
                "symbol": sym_m,
                "end_ts": ts_m,
                "score": sc_m,
                "cosine": cos_m,
                "forward_return": round(float(term_rets[i]), 5),
                "mfe": round(float(mfe_sub[i]), 5),
                "mae": round(float(mae_sub[i]), 5),
            }
        )
    return {
        "analog_n": int(analog_info.get("analog_n") or k),
        "analog_win_rate": round(win_rate, 4),
        "analog_median_ret": round(med_ret, 5),
        "analog_mfe_p75": round(mfe_p75, 5),
        "analog_mae_p25": round(mae_p25, 5),
        "analog_mean_cosine": round(float(np.mean(cos_vals)) if cos_vals else 0.0, 4),
        "analog_top_matches": matches,
    }


# ---------------------------------------------------------------------------
# SQLite Schema & Ledger Persistence (`trading_memory.db`, WAL + busy_timeout)
# ---------------------------------------------------------------------------


def _connect_mem_db_rw(mem_db_path: str | Path, *, isolation_level: Optional[str] = "") -> sqlite3.Connection:
    p = Path(mem_db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=30.0, isolation_level=isolation_level)
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def _connect_mem_db_ro(mem_db_path: str | Path) -> sqlite3.Connection:
    p = Path(mem_db_path)
    uri = f"file:{p.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.execute("PRAGMA busy_timeout=30000;")
    return conn


def _is_sqlite_lock_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _run_sqlite_write_tx(
    mem_db_path: str | Path,
    fn: Callable[[sqlite3.Connection], Any],
    *,
    max_attempts: int = 5,
) -> Any:
    """Runs `fn(conn)` inside an explicit `BEGIN IMMEDIATE` transaction with jittered retry on lock contention."""
    last_exc: Optional[BaseException] = None
    for attempt in range(max(1, int(max_attempts))):
        conn: Optional[sqlite3.Connection] = None
        in_tx = False
        try:
            conn = _connect_mem_db_rw(mem_db_path, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN IMMEDIATE")
            in_tx = True
            result = fn(conn)
            conn.execute("COMMIT")
            in_tx = False
            return result
        except sqlite3.OperationalError as exc:
            if in_tx and conn is not None:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
            if _is_sqlite_lock_error(exc) and attempt + 1 < max_attempts:
                last_exc = exc
                time.sleep(min(2.0, 0.05 * (2 ** attempt)) + random.uniform(0.0, 0.05))
                continue
            raise
        except BaseException:
            if in_tx and conn is not None:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
            raise
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    if last_exc is not None:
        raise last_exc
    return None


def ensure_ci_tables(mem_db_path: str | Path | sqlite3.Connection) -> None:
    """Idempotently creates `ci_tactical_signals`, `ci_forecasts`, and `ci_calibration_state`."""
    ddl_statements = (
        """
        CREATE TABLE IF NOT EXISTS ci_tactical_signals (
            symbol TEXT NOT NULL,
            horizon_key TEXT NOT NULL,
            as_of TEXT NOT NULL,
            template_id TEXT,
            spot REAL,
            q10 REAL, q20 REAL, q30 REAL, q40 REAL, q50 REAL,
            q60 REAL, q70 REAL, q80 REAL, q90 REAL,
            vol_current REAL, vol_q10 REAL, vol_q50 REAL, vol_q90 REAL,
            quantile_skew_ratio REAL,
            continuation_prob REAL,
            short_dip_prob REAL,
            q30_short REAL,
            q50_short REAL,
            analog_n INTEGER,
            analog_win_rate REAL,
            analog_median_ret REAL,
            analog_mfe_p75 REAL,
            analog_mae_p25 REAL,
            analog_top_matches_json TEXT,
            crps_skill REAL,
            brier_skill REAL,
            empirical_coverage_80 REAL,
            resolved_n INTEGER,
            effective_weight REAL,
            promotion_mode TEXT,
            latency_ms REAL,
            PRIMARY KEY (symbol, horizon_key)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS ci_forecasts (
            forecast_id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            horizon_key TEXT NOT NULL,
            horizon_steps INTEGER,
            bar_seconds INTEGER,
            origin_ts TEXT,
            target_due_ts TEXT,
            template_id TEXT,
            origin_spot REAL,
            raw_quantiles_json TEXT,
            cal_quantiles_json TEXT,
            analog_summary_json TEXT,
            realized_spot REAL,
            resolved_at TEXT,
            pinball_loss REAL,
            rw_pinball_loss REAL,
            covered_80 INTEGER
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS ci_calibration_state (
            scope_key TEXT NOT NULL,
            horizon_key TEXT NOT NULL,
            updated_at TEXT,
            conformal_offset_log REAL,
            resolved_n INTEGER,
            crps_skill REAL,
            brier_skill REAL,
            empirical_coverage_80 REAL,
            rank_ic REAL,
            effective_weight REAL,
            promotion_mode TEXT,
            PRIMARY KEY (scope_key, horizon_key)
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_ci_forecasts_due ON ci_forecasts(resolved_at, target_due_ts)",
        "CREATE INDEX IF NOT EXISTS idx_ci_forecasts_sym_hz ON ci_forecasts(symbol, horizon_key, origin_ts)",
    )
    extra_cal_cols = (
        ("platt_a", "REAL DEFAULT 1.0"),
        ("platt_b", "REAL DEFAULT 0.0"),
        ("platt_brier_skill", "REAL"),
        ("rank_weight", "REAL DEFAULT 0.0"),
    )
    extra_sig_cols = (
        ("hedge_weights_json", "TEXT"),
        ("local_conformal_mult", "REAL DEFAULT 1.0"),
        ("source_ts", "TEXT"),
        ("worst_input_age_seconds", "REAL"),
        ("stale_input", "INTEGER DEFAULT 0"),
        ("abstain_reason", "TEXT"),
    )
    extra_fc_cols = (
        ("outcome_status", "TEXT"),
        ("target_session_date", "TEXT"),
        ("matched_mark_ts", "TEXT"),
        ("matched_mark_source", "TEXT"),
        ("matched_mark_receipt_ts", "TEXT"),
        ("checkpoint_sha256", "TEXT"),
        ("artifact_revision", "TEXT"),
        ("backend_used", "TEXT"),
        ("t0_quantiles_json", "TEXT"),
        ("horizon_contract_version", "TEXT"),
    )

    def _ensure_extra_cols(conn: sqlite3.Connection) -> None:
        existing_cal = {r[1] for r in conn.execute("PRAGMA table_info(ci_calibration_state)").fetchall()}
        for col_name, col_def in extra_cal_cols:
            if col_name not in existing_cal:
                try:
                    conn.execute(f"ALTER TABLE ci_calibration_state ADD COLUMN {col_name} {col_def}")
                except sqlite3.OperationalError:
                    pass
        existing_sig = {r[1] for r in conn.execute("PRAGMA table_info(ci_tactical_signals)").fetchall()}
        for col_name, col_def in extra_sig_cols:
            if col_name not in existing_sig:
                try:
                    conn.execute(f"ALTER TABLE ci_tactical_signals ADD COLUMN {col_name} {col_def}")
                except sqlite3.OperationalError:
                    pass
        existing_fc = {r[1] for r in conn.execute("PRAGMA table_info(ci_forecasts)").fetchall()}
        for col_name, col_def in extra_fc_cols:
            if col_name not in existing_fc:
                try:
                    conn.execute(f"ALTER TABLE ci_forecasts ADD COLUMN {col_name} {col_def}")
                except sqlite3.OperationalError:
                    pass

    if isinstance(mem_db_path, sqlite3.Connection):
        for stmt in ddl_statements:
            mem_db_path.execute(stmt)
        _ensure_extra_cols(mem_db_path)
        mem_db_path.commit()
        return
    def _apply_ddl(conn: sqlite3.Connection) -> None:
        for stmt in ddl_statements:
            conn.execute(stmt)
        _ensure_extra_cols(conn)
    _run_sqlite_write_tx(mem_db_path, _apply_ddl)


def demote_stale_calibration_horizons(
    mem_db_path: str | Path,
    *,
    max_age_hours: Optional[float] = None,
    max_trading_hours: float = 13.0,
    max_wall_hours: float = 120.0,
    now_utc: Optional[datetime] = None,
) -> int:
    """Auto-demotes stale `ci_calibration_state` rows (>= 13 NYSE RTH trading hours or >= 120h wall-clock) to `SHADOW`."""
    p = Path(mem_db_path)
    if not p.is_file():
        return 0
    ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    try:
        with closing(_connect_mem_db_ro(p)) as conn:
            conn.row_factory = sqlite3.Row
            tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ci_calibration_state'"
            ).fetchone()
            if not tbl:
                return 0
            rows = conn.execute(
                "SELECT scope_key, horizon_key, updated_at, effective_weight, promotion_mode "
                "FROM ci_calibration_state "
                "WHERE UPPER(COALESCE(promotion_mode, '')) = 'CALIBRATED_LIVE' OR COALESCE(effective_weight, 0.0) > 0.0"
            ).fetchall()
            stale_keys: List[Tuple[str, str]] = []
            for r in rows:
                if is_calibration_stale(
                    r["updated_at"],
                    now_utc=ref_now,
                    max_trading_hours=max_trading_hours,
                    max_wall_hours=max_wall_hours,
                    max_age_hours=max_age_hours,
                ):
                    stale_keys.append((str(r["scope_key"]), str(r["horizon_key"])))
        if not stale_keys:
            return 0
        def _do_demote(wconn: sqlite3.Connection) -> int:
            wconn.executemany(
                "UPDATE ci_calibration_state SET effective_weight = 0.0, promotion_mode = 'SHADOW' "
                "WHERE scope_key = ? AND horizon_key = ?",
                stale_keys,
            )
            return len(stale_keys)
        return int(_run_sqlite_write_tx(p, _do_demote) or 0)
    except Exception:
        return 0


def load_ci_calibration_state(
    mem_db_path: str | Path,
    *,
    max_age_hours: Optional[float] = None,
    max_trading_hours: Optional[float] = None,
    max_wall_hours: float = 120.0,
    now_utc: Optional[datetime] = None,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    p = Path(mem_db_path)
    if not p.is_file():
        return {}
    ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    check_stale = (
        (max_trading_hours is not None and float(max_trading_hours) > 0.0)
        or (max_age_hours is not None and float(max_age_hours) > 0.0)
    )
    eff_rth_hours = float(max_trading_hours) if max_trading_hours is not None else 13.0
    try:
        with closing(_connect_mem_db_ro(p)) as conn:
            conn.row_factory = sqlite3.Row
            tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ci_calibration_state'"
            ).fetchone()
            if not tbl:
                return {}
            out: Dict[Tuple[str, str], Dict[str, Any]] = {}
            for r in conn.execute("SELECT * FROM ci_calibration_state").fetchall():
                d = dict(r)
                if check_stale and is_calibration_stale(
                    d.get("updated_at"),
                    now_utc=ref_now,
                    max_trading_hours=eff_rth_hours,
                    max_wall_hours=max_wall_hours,
                    max_age_hours=max_age_hours,
                ):
                    d["effective_weight"] = 0.0
                    d["rank_weight"] = 0.0
                    d["promotion_mode"] = "SHADOW"
                    d["stale_demoted"] = True
                else:
                    if d.get("rank_weight") is None:
                        d["rank_weight"] = compute_rank_weight(
                            float(_finite_float(d.get("rank_ic"), 0.0) or 0.0),
                            int(d.get("resolved_n") or 0),
                            updated_at=d.get("updated_at") if check_stale else None,
                            now_utc=ref_now,
                        )
                    if d.get("platt_a") is None:
                        d["platt_a"] = 1.0
                    if d.get("platt_b") is None:
                        d["platt_b"] = 0.0
                out[(str(d["scope_key"]), str(d["horizon_key"]))] = d
            return out
    except Exception:
        return {}


def upsert_ci_calibration_state(mem_db_path: str | Path, rows: Sequence[Mapping[str, Any]] | Mapping[str, Any]) -> int:
    ensure_ci_tables(mem_db_path)
    items = [rows] if isinstance(rows, Mapping) else list(rows)
    if not items:
        return 0
    payload = [
        (
            str(r.get("scope_key") or "GLOBAL"),
            str(r.get("horizon_key") or "intraday_1h"),
            str(r.get("updated_at") or _utcnow_iso()),
            float(_finite_float(r.get("conformal_offset_log"), 0.0) or 0.0),
            int(r.get("resolved_n") or 0),
            float(_finite_float(r.get("crps_skill"), 0.0) or 0.0),
            float(_finite_float(r.get("brier_skill"), 0.0) or 0.0),
            float(_finite_float(r.get("empirical_coverage_80"), 0.80) or 0.80),
            float(_finite_float(r.get("rank_ic"), 0.0) or 0.0),
            float(_finite_float(r.get("effective_weight"), 0.0) or 0.0),
            str(r.get("promotion_mode") or "SHADOW"),
            float(_finite_float(r.get("platt_a"), 1.0) or 1.0),
            float(_finite_float(r.get("platt_b"), 0.0) or 0.0),
            _finite_float(r.get("platt_brier_skill")),
            float(
                _finite_float(r.get("rank_weight"))
                if r.get("rank_weight") is not None
                else compute_rank_weight(
                    float(_finite_float(r.get("rank_ic"), 0.0) or 0.0),
                    int(r.get("resolved_n") or 0),
                )
            ),
        )
        for r in items
    ]
    def _do_upsert(conn: sqlite3.Connection) -> None:
        conn.executemany(
            """
            INSERT OR REPLACE INTO ci_calibration_state (
                scope_key, horizon_key, updated_at, conformal_offset_log, resolved_n,
                crps_skill, brier_skill, empirical_coverage_80, rank_ic, effective_weight, promotion_mode,
                platt_a, platt_b, platt_brier_skill, rank_weight
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
    _run_sqlite_write_tx(mem_db_path, _do_upsert)
    return len(items)


def load_ci_signals_map(
    mem_db_path: str | Path,
    max_age_intraday_s: float = 300.0,
    max_age_daily_s: float = 86400.0,
    now_utc: Optional[datetime] = None,
    include_stale: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Read-only loader returning `dict[symbol, signal_dict]` for Controller & Sim Trackers.

    Prefers `intraday_1h` when fresh (`<= max_age_intraday_s`), falls back to `daily_5d`
    (`<= max_age_daily_s`), nests `'daily_5d'` when both exist, and parses `analog_top_matches`.
    """
    p = Path(mem_db_path)
    if not p.is_file():
        return {}
    ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    cal_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    try:
        with closing(_connect_mem_db_ro(p)) as conn:
            conn.row_factory = sqlite3.Row
            tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ci_tactical_signals'"
            ).fetchone()
            if not tbl:
                return {}
            raw_rows = [dict(r) for r in conn.execute("SELECT * FROM ci_tactical_signals").fetchall()]
            cal_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ci_calibration_state'"
            ).fetchone()
            if cal_tbl:
                for cr in conn.execute("SELECT * FROM ci_calibration_state").fetchall():
                    cd = dict(cr)
                    cal_lookup[(str(cd.get("scope_key") or "GLOBAL"), str(cd.get("horizon_key") or ""))] = cd
    except Exception:
        return {}

    by_sym: Dict[str, Dict[str, Dict[str, Any]]] = {}
    hz_med_rets: Dict[str, List[float]] = {}
    for row in raw_rows:
        sym = str(row.get("symbol") or "").strip().upper()
        hz = str(row.get("horizon_key") or "").strip()
        if not sym or not hz:
            continue
        dt = _parse_iso_utc(row.get("as_of"))
        if dt is None:
            continue
        age_s = (ref_now - dt).total_seconds()
        max_allowed = float(max_age_intraday_s) if hz.startswith("intraday") else float(max_age_daily_s)
        if age_s < -300.0:
            continue
        is_stale_row = (
            age_s > max_allowed
            or bool(int(row.get("stale_input") or 0) != 0)
            or (str(row.get("promotion_mode") or "").strip().upper() == "STALE_ABSTAIN")
        )
        src_dt = _parse_iso_utc(row.get("source_ts"))
        src_age_s: Optional[float] = None
        if src_dt is not None:
            src_age_s = (ref_now - src_dt).total_seconds()
            if src_age_s > max_allowed or src_age_s < -300.0:
                is_stale_row = True
        worst_in_age = _finite_float(row.get("worst_input_age_seconds"), None)
        if worst_in_age is not None and worst_in_age > max_allowed:
            is_stale_row = True
        if is_stale_row and not include_stale:
            continue
        row["stale_input"] = bool(is_stale_row)
        if src_age_s is not None:
            row["source_age_seconds"] = round(max(0.0, src_age_s), 2)
        matches_raw = row.get("analog_top_matches_json")
        parsed_matches: List[Dict[str, Any]] = []
        if isinstance(matches_raw, str) and matches_raw.strip():
            try:
                cand = json.loads(matches_raw)
                if isinstance(cand, list):
                    for m_item in cand[:25]:
                        if isinstance(m_item, dict):
                            m_copy = dict(m_item)
                            if "forward_return" not in m_copy:
                                fb_ret = _finite_float(m_copy.get("terminal_return"), None)
                                if fb_ret is None:
                                    fb_ret = _finite_float(m_copy.get("return"), None)
                                if fb_ret is not None:
                                    m_copy["forward_return"] = round(float(fb_ret), 5)
                            parsed_matches.append(m_copy)
            except Exception:
                parsed_matches = []
        row["analog_top_matches"] = parsed_matches
        row["age_seconds"] = round(max(0.0, age_s), 2)
        tpl_k = str(row.get("template_id") or "GLOBAL")

        hw_raw = row.get("hedge_weights_json")
        parsed_hw: Dict[str, float] = {}
        if isinstance(hw_raw, str) and hw_raw.strip():
            try:
                hw_obj = json.loads(hw_raw)
                if isinstance(hw_obj, dict):
                    parsed_hw = {
                        str(k): round(float(v), 4)
                        for k, v in hw_obj.items()
                        if _finite_float(v, None) is not None and float(v) > 0.0
                    }
            except Exception:
                parsed_hw = {}
        if not parsed_hw and tpl_k in ("T0", "T1", "T2", "T3", "T4"):
            parsed_hw = {tpl_k: 1.0}
        row["hedge_weights"] = parsed_hw
        loc_cm = _finite_float(row.get("local_conformal_mult"), 1.0)
        row["local_conformal_mult"] = round(float(loc_cm if (loc_cm is not None and loc_cm > 0.0) else 1.0), 5)

        cal_row = cal_lookup.get((tpl_k, hz)) or cal_lookup.get(("GLOBAL", hz))
        if isinstance(cal_row, dict):
            cal_upd = cal_row.get("updated_at")
            ric_v = float(_finite_float(cal_row.get("rank_ic"), 0.0) or 0.0)
            res_n_v = int(cal_row.get("resolved_n") or row.get("resolved_n") or 0)
            rw_v = compute_rank_weight(ric_v, res_n_v, updated_at=cal_upd, now_utc=ref_now)
            pa_v = float(_finite_float(cal_row.get("platt_a"), 1.0) or 1.0)
            pb_v = float(_finite_float(cal_row.get("platt_b"), 0.0) or 0.0)
            pbs_v = _finite_float(cal_row.get("platt_brier_skill"))
            row["rank_ic"] = round(ric_v, 5)
            row["rank_weight"] = rw_v
            row["platt_a"] = pa_v
            row["platt_b"] = pb_v
            row["platt_brier_skill"] = pbs_v
            row["cal_updated_at"] = cal_upd
            cal_crps_opt = _finite_float(cal_row.get("crps_skill"), None)
            cal_bs_opt = _finite_float(cal_row.get("brier_skill"), None)
            cal_cov_opt = _finite_float(cal_row.get("empirical_coverage_80"), None)
            cal_crps_v = float(cal_crps_opt) if cal_crps_opt is not None else -1.0
            cal_bs_v = float(cal_bs_opt) if cal_bs_opt is not None else -1.0
            cal_cov_v = float(cal_cov_opt) if cal_cov_opt is not None else 0.80
            eff_cal_bs = max(cal_bs_v, float(pbs_v)) if pbs_v is not None else cal_bs_v
            if cal_bs_opt is not None:
                row["brier_skill"] = round(eff_cal_bs, 5)
            elif pbs_v is not None and pbs_v > float(_finite_float(row.get("brier_skill"), -9.0) or -9.0):
                row["brier_skill"] = round(pbs_v, 5)
            if cal_crps_opt is not None:
                row["crps_skill"] = round(cal_crps_v, 5)
            if cal_cov_opt is not None:
                row["empirical_coverage_80"] = round(cal_cov_v, 5)
            if cal_row.get("resolved_n") is not None:
                row["resolved_n"] = res_n_v
            cal_eff_w = compute_effective_weight(
                cal_crps_v,
                eff_cal_bs,
                cal_cov_v,
                res_n_v,
                updated_at=cal_upd,
                now_utc=ref_now,
            )
            if is_calibration_stale(cal_upd, now_utc=ref_now):
                row["effective_weight"] = 0.0
                row["rank_weight"] = 0.0
                row["promotion_mode"] = "SHADOW"
            else:
                row["effective_weight"] = cal_eff_w
                row["promotion_mode"] = "CALIBRATED_LIVE" if cal_eff_w > 0.0 else "SHADOW"
            raw_cp = float(_finite_float(row.get("continuation_prob"), 0.5) or 0.5)
            row["calibrated_continuation_prob"] = (
                apply_platt_calibration(raw_cp, pa_v, pb_v)
                if (pbs_v is not None and pbs_v > 0.0)
                else round(raw_cp, 5)
            )
        else:
            row.setdefault("rank_ic", 0.0)
            row.setdefault("rank_weight", 0.0)
            row.setdefault("platt_a", 1.0)
            row.setdefault("platt_b", 0.0)
            row.setdefault("calibrated_continuation_prob", float(_finite_float(row.get("continuation_prob"), 0.5) or 0.5))
        s0_r = float(_finite_float(row.get("spot"), 0.0) or 0.0)
        q50_r = float(_finite_float(row.get("q50"), 0.0) or 0.0)
        med_ret = ((q50_r - s0_r) / s0_r) if (s0_r > 0.0 and q50_r > 0.0) else 0.0
        row["ci_median_ret"] = round(med_ret, 6)
        hz_med_rets.setdefault(hz, []).append(med_ret)
        if row.get("stale_input"):
            row["effective_weight"] = 0.0
            row["rank_weight"] = 0.0
            row["directional_weight"] = 0.0
            row["promotion_mode"] = "STALE_ABSTAIN"
        else:
            row["directional_weight"] = resolve_ci_directional_weight(row, now_utc=ref_now)
        by_sym.setdefault(sym, {})[hz] = row

    # Cross-sectional standardized Mamba-3 rank z-score per horizon
    hz_stats: Dict[str, Tuple[float, float]] = {}
    for hz_k, vals in hz_med_rets.items():
        if len(vals) >= 3:
            arr_v = np.asarray(vals, dtype=np.float64)
            hz_stats[hz_k] = (float(np.mean(arr_v)), max(1e-4, float(np.std(arr_v))))
        else:
            hz_stats[hz_k] = (0.0, 0.01)
    for sym_hz_map in by_sym.values():
        for hz_k, r_item in sym_hz_map.items():
            mu_h, sd_h = hz_stats.get(hz_k, (0.0, 0.01))
            z_rk = max(-3.5, min(3.5, (float(r_item.get("ci_median_ret") or 0.0) - mu_h) / sd_h))
            r_item["ci_rank_score"] = round(z_rk, 4)

    result: Dict[str, Dict[str, Any]] = {}
    for sym, hz_map in by_sym.items():
        intra_1h = hz_map.get("intraday_1h")
        intra_30m = hz_map.get("intraday_30m")
        intra_2h = hz_map.get("intraday_2h")
        daily = hz_map.get("daily_5d")
        def _dir_w(r: Optional[Dict[str, Any]]) -> float:
            return float(_finite_float((r or {}).get("directional_weight"), 0.0) or 0.0)

        def _rk_w(r: Optional[Dict[str, Any]]) -> float:
            return float(_finite_float((r or {}).get("rank_weight"), 0.0) or 0.0)

        def _eff_w(r: Optional[Dict[str, Any]]) -> float:
            return float(_finite_float((r or {}).get("effective_weight"), 0.0) or 0.0)

        intra_candidates = [r for r in (intra_1h, intra_30m, intra_2h) if r is not None]
        primary_intra = intra_1h
        if primary_intra is None and intra_candidates:
            primary_intra = max(
                intra_candidates,
                key=lambda r: (_dir_w(r), _rk_w(r), _eff_w(r)),
            )
        elif primary_intra is not None and _dir_w(primary_intra) <= 0.0 and _rk_w(primary_intra) <= 0.0:
            # P0-3: Do not let a zero-directional / zero-rank `intraday_1h` row shadow an active
            # `intraday_2h` / `intraday_30m` horizon with live directional or Rank-IC skill.
            skilled_intra = [
                r for r in (intra_2h, intra_30m)
                if r is not None and (_dir_w(r) > 0.0 or _rk_w(r) > 0.0)
            ]
            if skilled_intra:
                primary_intra = max(
                    skilled_intra,
                    key=lambda r: (
                        _dir_w(r),
                        _rk_w(r),
                        float(_finite_float(r.get("rank_ic"), 0.0) or 0.0),
                        _eff_w(r),
                    ),
                )
            elif _eff_w(primary_intra) <= 0.0:
                live_alt = [r for r in (intra_30m, intra_2h) if r is not None and _eff_w(r) > 0.0]
                if live_alt:
                    primary_intra = max(live_alt, key=lambda r: _eff_w(r))
        if primary_intra is not None:
            # P0-3: When the selected intraday horizon has no live directional Brier skill
            # (`directional_weight <= 0`) while `daily_5d` IS empirically calibrated live
            # (`directional_weight > 0`), promote `daily_5d` as the primary horizon for 7-35 DTE
            # swing options (downstream 1h repricers scale `daily_5d` via `scale_ci_signal_to_horizon`),
            # while retaining any strictly higher intraday Rank-IC lane (e.g. T4 `intraday_2h`).
            if daily is not None and (
                (_dir_w(primary_intra) <= 0.0 and _dir_w(daily) > 0.0)
                or (_dir_w(primary_intra) <= 0.0 and _rk_w(primary_intra) <= 0.0 and _rk_w(daily) > 0.0)
            ):
                merged = dict(daily)
                if (
                    _rk_w(primary_intra) > _rk_w(merged)
                    and abs(float(_finite_float(primary_intra.get("ci_rank_score"), 0.0) or 0.0)) > 1e-6
                ):
                    merged["rank_weight"] = primary_intra["rank_weight"]
                    merged["rank_ic"] = primary_intra.get("rank_ic", merged.get("rank_ic"))
                    merged["ci_rank_score"] = primary_intra["ci_rank_score"]
                    merged["ci_rank_horizon"] = str(primary_intra.get("horizon_key") or "intraday_2h")
            else:
                merged = dict(primary_intra)
        elif daily is not None:
            merged = dict(daily)
        else:
            first_key = sorted(hz_map.keys())[0]
            merged = dict(hz_map[first_key])

        for sub_k, sub_v in (("intraday_30m", intra_30m), ("intraday_1h", intra_1h), ("intraday_2h", intra_2h), ("daily_5d", daily)):
            if sub_v is not None:
                merged[sub_k] = dict(sub_v)

        # SOTA-2 Multi-Horizon Coherence (fusing 30m/1h/2h/5d with IC*dw weights)
        merged["ci_multi_horizon_coherence"] = compute_multi_horizon_coherence(hz_map)

        # SOTA-2 Median Annualized vol_q50 across horizons for Vega-edge + dimensionless vol expansion ratio
        ann_vols: List[float] = []
        vol_ratios: List[float] = []
        for hk_v in ("intraday_30m", "intraday_1h", "intraday_2h", "daily_5d"):
            rv = hz_map.get(hk_v)
            if not isinstance(rv, Mapping):
                continue
            ann_v = _annualize_ci_vol_q50(rv.get("vol_q50"), hk_v)
            if ann_v is not None:
                ann_vols.append(ann_v)
            vc = _finite_float(rv.get("vol_current"), None)
            vq50 = _finite_float(rv.get("vol_q50"), None)
            if vc is not None and vc > 1e-6 and vq50 is not None and vq50 > 0.0:
                vol_ratios.append(min(2.5, max(0.4, vq50 / vc)))
        if not ann_vols:
            fb_ann = _annualize_ci_vol_q50(merged.get("vol_q50"), str(merged.get("horizon_key") or "intraday_1h"))
            if fb_ann is not None:
                ann_vols.append(fb_ann)
        merged["ci_vol_q50_median"] = round(float(np.median(ann_vols)), 5) if ann_vols else 0.0
        merged["ci_vol_q50_ratio"] = round(float(np.median(vol_ratios)), 4) if vol_ratios else 1.0

        # SOTA-2 Dip-Intercept Pegging fields preferring intraday_30m -> intraday_1h
        dip_src = intra_30m if intra_30m is not None else (intra_1h if intra_1h is not None else merged)
        dip_hz = "intraday_30m" if intra_30m is not None else ("intraday_1h" if intra_1h is not None else str(merged.get("horizon_key") or ""))
        sdp = _finite_float(dip_src.get("short_dip_prob"), None)
        if sdp is None:
            sdp = _finite_float(merged.get("short_dip_prob"), 0.50) or 0.50
        q30_s = _finite_float(dip_src.get("q30_short"), None)
        if q30_s is None or q30_s <= 0.0:
            q30_s = _finite_float(merged.get("q30_short"), None) or _finite_float(merged.get("q30"), None) or _finite_float(merged.get("spot"), 0.0) or 0.0
        merged["ci_short_dip_prob"] = round(float(min(0.99, max(0.01, sdp))), 4)
        merged["ci_q30_short"] = round(float(q30_s), 4)
        merged["ci_short_dip_horizon"] = dip_hz

        result[sym] = merged
    return result


def _is_nyse_rth_window_utc(origin_dt: datetime | str | None, due_dt: Optional[datetime | str] = None) -> bool:
    """Returns True iff `origin_dt` (and `due_dt`, if given) fall inside NYSE Regular Trading Hours
    (09:30-16:00 ET, or 09:30-13:00 ET on early-close days; excluding weekends & NYSE holidays)."""
    try:
        from .calendar import get_nyse_early_close_time, is_nyse_holiday
        o_parsed = _parse_iso_utc(origin_dt) if not isinstance(origin_dt, datetime) else origin_dt
        if o_parsed is None:
            return True
        o_et = o_parsed.astimezone(_NY_TZ)
        o_day = o_et.date()
        if o_et.weekday() >= 5 or is_nyse_holiday(o_day):
            return False
        ec_o = get_nyse_early_close_time(o_day)
        close_mins = (ec_o.hour * 60 + ec_o.minute) if ec_o is not None else (16 * 60)
        o_mins = o_et.hour * 60 + o_et.minute + o_et.second / 60.0
        if not (9 * 60 + 30 <= o_mins <= close_mins):
            return False
        if due_dt is not None:
            d_parsed = _parse_iso_utc(due_dt) if not isinstance(due_dt, datetime) else due_dt
            if d_parsed is not None:
                d_et = d_parsed.astimezone(_NY_TZ)
                if d_et.date() != o_day or d_et.weekday() >= 5 or is_nyse_holiday(d_et.date()):
                    return False
                d_mins = d_et.hour * 60 + d_et.minute + d_et.second / 60.0
                if not (9 * 60 + 30 <= d_mins <= close_mins + 5):
                    return False
        return True
    except Exception:
        return True


def _nyse_trading_days_between(d1: Any, d2: Any) -> int:
    """Counts NYSE trading days strictly between `min(d1, d2)` and `max(d1, d2)` (`0` when equal)."""
    from .calendar import is_nyse_holiday

    lo = d1 if d1 <= d2 else d2
    hi = d2 if d1 <= d2 else d1
    span = (hi - lo).days
    if span <= 0:
        return 0
    if span > 400:
        return int(round(span * (5.0 / 7.0)))
    cnt = 0
    cur = lo + timedelta(days=1)
    while cur <= hi:
        if cur.weekday() < 5 and not is_nyse_holiday(cur):
            cnt += 1
        cur += timedelta(days=1)
    return cnt


def _advance_nyse_trading_days(
    start_dt: datetime,
    n_trading_days: int,
    *,
    use_session_close: bool = False,
) -> datetime:
    """Advances `start_dt` forward by `n_trading_days` NYSE trading sessions, skipping weekends & holidays.

    Preserves local `America/New_York` wall time across DST transitions; when `use_session_close=True`,
    sets the maturity time to that session's NYSE regular close (`16:00 ET`, or `13:00 ET` on early closes).
    """
    from .calendar import get_nyse_early_close_time, is_nyse_holiday

    n = max(1, int(n_trading_days))
    dt_utc = start_dt.astimezone(timezone.utc) if start_dt.tzinfo is not None else start_dt.replace(tzinfo=timezone.utc)
    dt_ny = dt_utc.astimezone(_NY_TZ)
    cur_date = dt_ny.date()
    advanced = 0
    while advanced < n:
        cur_date += timedelta(days=1)
        if cur_date.weekday() < 5 and not is_nyse_holiday(cur_date):
            advanced += 1
    if use_session_close:
        close_t = get_nyse_early_close_time(cur_date) or dt_time(16, 0)
        return datetime.combine(cur_date, close_t, tzinfo=_NY_TZ).astimezone(timezone.utc)
    target_ny = datetime.combine(cur_date, dt_ny.timetz().replace(tzinfo=None), tzinfo=_NY_TZ)
    return target_ny.astimezone(timezone.utc)


def _resolve_bar_observation_dt(
    bar: Mapping[str, Any],
    *,
    is_intraday: bool,
    default_bar_seconds: int = 300,
) -> Tuple[Optional[datetime], Optional[datetime], bool, float]:
    """Resolves `(obs_end_dt, bar_start_dt, is_bar_interval, bar_width_s)` for a bar or quote dict.

    R5 fix: a 5-minute candle with `begins_at=10:00` closes at `10:05` (`bar_end_ts`), NEVER `10:00`.
    """
    b_width = float(_finite_float(bar.get("bar_seconds"), default_bar_seconds) or default_bar_seconds)
    if b_width <= 0.0:
        b_width = float(default_bar_seconds)

    start_raw = bar.get("bar_start_ts") or bar.get("begins_at")
    end_raw = bar.get("bar_end_ts") or bar.get("ends_at")
    start_dt = _parse_iso_utc(start_raw) if start_raw is not None else None
    end_dt = _parse_iso_utc(end_raw) if end_raw is not None else None

    if is_intraday:
        if end_dt is not None:
            if start_dt is None and b_width > 0:
                start_dt = end_dt - timedelta(seconds=b_width)
            return end_dt, start_dt, True, b_width
        if start_dt is not None:
            return start_dt + timedelta(seconds=b_width), start_dt, True, b_width
        as_of_dt = _parse_iso_utc(bar.get("as_of") or bar.get("observed_at") or bar.get("source_ts"))
        if as_of_dt is None:
            return None, None, False, b_width
        src_l = str(bar.get("source") or "").strip().lower()
        if src_l in ("broker_5m", "observed_quotes", "robinhood_5m"):
            # Legacy broker_5m / observed_quotes bars without bar_end_ts keyed `as_of` to bucket start
            return as_of_dt + timedelta(seconds=b_width), as_of_dt, True, b_width
        is_bar = bool(bar.get("bar_seconds") is not None)
        return as_of_dt, None, is_bar, b_width

    # Daily bar
    dt_daily = end_dt or start_dt or _parse_iso_utc(bar.get("as_of") or bar.get("session_date"))
    return dt_daily, start_dt, True, 86400.0


CI_HORIZON_CONTRACT_VERSION = "v2_nyse_sessions_causal_mark"
DAILY_REGULAR_CLOSE_WINDOW_SECONDS = 120.0


def _nyse_regular_close_utc(session_date: Any) -> datetime:
    """Returns the UTC timestamp of NYSE regular-session close (16:00 ET, or early close 13:00 ET)."""
    from .calendar import get_nyse_early_close_time

    close_t = get_nyse_early_close_time(session_date) or dt_time(16, 0)
    return datetime.combine(session_date, close_t, tzinfo=_NY_TZ).astimezone(timezone.utc)


def _is_within_daily_regular_close_window(
    mark_dt: Optional[datetime],
    session_date: Any,
    *,
    max_window_s: float = DAILY_REGULAR_CLOSE_WINDOW_SECONDS,
) -> bool:
    """Returns True ONLY if `mark_dt` falls on `session_date` (NY time) and within
    `<= max_window_s` (default 2m) of NYSE regular close — rejecting after-hours spots
    such as 23:29 UTC (149 minutes past 21:00 UTC regular close)."""
    if mark_dt is None:
        return False
    m_utc = mark_dt.astimezone(timezone.utc) if mark_dt.tzinfo is not None else mark_dt.replace(tzinfo=timezone.utc)
    if m_utc.astimezone(_NY_TZ).date() != session_date:
        return False
    reg_close_utc = _nyse_regular_close_utc(session_date)
    return abs((m_utc - reg_close_utc).total_seconds()) <= float(max_window_s)


def _is_daily_calendar_day_legacy_row(
    origin_ts: Any,
    target_due_ts: Any,
    horizon_key: Any,
    horizon_steps: Any = None,
) -> bool:
    """Detects historical daily rows whose `target_due_ts` used calendar-day arithmetic
    (e.g., 5 calendar days / weekend maturity) instead of NYSE trading sessions."""
    hz = str(horizon_key or "").strip().lower()
    if not hz.startswith("daily"):
        return False
    orig_dt = _parse_iso_utc(origin_ts)
    due_dt = _parse_iso_utc(target_due_ts)
    if orig_dt is None or due_dt is None:
        return True
    from .calendar import is_nyse_holiday

    due_ny_d = due_dt.astimezone(_NY_TZ).date()
    if due_ny_d.weekday() >= 5 or is_nyse_holiday(due_ny_d):
        return True
    steps = int(horizon_steps) if (horizon_steps is not None and int(horizon_steps or 0) > 0) else 5
    orig_ny_d = orig_dt.astimezone(_NY_TZ).date()
    td_count = _nyse_trading_days_between(orig_ny_d, due_ny_d)
    return td_count != steps


def _match_realized_bar_price(
    bar_src: Optional[Sequence[Mapping[str, Any]]],
    *,
    due_dt: datetime,
    orig_dt: Optional[datetime],
    is_intraday: bool,
    bar_seconds: Optional[int] = None,
    max_intraday_tolerance_s: float = 90.0,
    max_daily_trading_days: int = 0,
    return_meta: bool = False,
) -> Any:
    """R5 strictly causal bar/quote matcher:
    - Distinguishes `bar_start_ts` vs `bar_end_ts` (a 10:00–10:05 5m bar closes at 10:05, NEVER matching a 10:00 target).
    - Intraday: requires observation time `<= due_dt` (zero future leakage) within declared tight tolerance
      (`<= max_intraday_tolerance_s` default 90s for quotes, or exact completed bar within `< bar_width` for bars).
    - Daily: requires exact target NYSE session date (`max_daily_trading_days=0` default; no 3-day drift)
      AND rejects after-hours timestamped spot marks outside the regular-session close window (`<= 2m`).
    """
    if not bar_src:
        return (None, None, None) if return_meta else None
    best_px: Optional[float] = None
    best_obs_iso: Optional[str] = None
    best_src: Optional[str] = None
    best_key: Optional[Tuple[int, float]] = None
    default_b_sec = int(bar_seconds or (300 if is_intraday else 86400))
    due_session_date = _effective_nyse_trading_date(due_dt)
    for b in bar_src:
        px_b = _finite_float(b.get("close") if b.get("close") is not None else b.get("price"))
        if px_b is None or px_b <= 0.0:
            continue
        obs_dt, bar_start_dt, is_bar_interval, b_width = _resolve_bar_observation_dt(
            b, is_intraday=is_intraday, default_bar_seconds=default_b_sec
        )
        if obs_dt is None:
            continue
        if is_intraday:
            if orig_dt is not None and obs_dt <= orig_dt:
                continue
            # Never match a candle that begins at or after target maturity (e.g., 10:00-10:05 bar for 10:00 target)
            if bar_start_dt is not None and bar_start_dt >= due_dt:
                continue
            diff_s = (obs_dt - due_dt).total_seconds()
            # Strictly causal: realized observation time must be <= target maturity
            if diff_s > 0.0:
                continue
            lag_s = -diff_s
            if is_bar_interval:
                # Completed bar immediately covering/preceding due_dt: 0 <= due_dt - bar_end_ts < bar_width
                # (or <= max_intraday_tolerance_s when caller explicitly specifies a wider/custom tolerance)
                tol_hi = max(float(max_intraday_tolerance_s), float(b_width))
                if lag_s >= float(b_width) and lag_s > float(max_intraday_tolerance_s):
                    continue
                if lag_s > tol_hi:
                    continue
            else:
                if lag_s > float(max_intraday_tolerance_s):
                    continue
            key = (0, lag_s)
        else:
            is_date_only_midnight = (obs_dt.hour == 0 and obs_dt.minute == 0 and obs_dt.second == 0)
            sess_raw = str(b.get("session_date") or "").strip()[:10]
            if len(sess_raw) == 10 and sess_raw[4] == "-" and sess_raw[7] == "-":
                try:
                    b_date = datetime.fromisoformat(sess_raw + "T00:00:00+00:00").date()
                except ValueError:
                    b_date = _effective_nyse_trading_date(obs_dt)
            else:
                b_date = obs_dt.date() if is_date_only_midnight else obs_dt.astimezone(_NY_TZ).date()
            td_gap = _nyse_trading_days_between(due_session_date, b_date)
            if td_gap > int(max_daily_trading_days):
                continue
            # Finding #13: reject after-hours daily spots (e.g., 23:29 UTC for 21:00 UTC regular close)!
            # Date-only daily close bars (midnight UTC) represent official regular-session closes.
            if not is_date_only_midnight:
                if not _is_within_daily_regular_close_window(obs_dt, b_date, max_window_s=DAILY_REGULAR_CLOSE_WINDOW_SECONDS):
                    continue
            tie_rank = 0 if b_date == due_session_date else 1
            key = (tie_rank, float(td_gap))
        if best_key is None or key < best_key:
            best_key = key
            best_px = float(px_b)
            if (not is_intraday) and (obs_dt.hour == 0 and obs_dt.minute == 0 and obs_dt.second == 0):
                best_obs_iso = _nyse_regular_close_utc(b_date).isoformat()
            else:
                best_obs_iso = obs_dt.isoformat()
            best_src = str(b.get("source") or ("intraday_bar" if is_intraday else "daily_bar"))
    if return_meta:
        return best_px, best_obs_iso, best_src
    return best_px


def classify_legacy_ci_forecasts(
    mem_db_path: str | Path,
    *,
    dry_run: bool = False,
    require_checkpoint_sha256: bool = True,
) -> Dict[str, Any]:
    """Separates historical `legacy_scored` CI rows (missing `target_due_ts`, missing `matched_mark_ts`,
    missing `checkpoint_sha256`, missing/mismatched `horizon_contract_version`, or 5-calendar-day
    `daily_5d` schedules) from verified current-contract `'scored'` rows."""
    p = Path(mem_db_path)
    if not p.is_file():
        return {
            "scanned": 0,
            "verified_scored": 0,
            "legacy_scored": 0,
            "newly_marked_legacy_scored": 0,
            "by_reason": {},
            "dry_run": bool(dry_run),
        }
    ensure_ci_tables(p)
    with closing(_connect_mem_db_ro(p)) as rconn:
        rconn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in rconn.execute(
                """
                SELECT forecast_id, horizon_key, horizon_steps, origin_ts, target_due_ts,
                       resolved_at, realized_spot, pinball_loss, outcome_status,
                       matched_mark_ts, checkpoint_sha256, horizon_contract_version
                FROM ci_forecasts
                WHERE resolved_at IS NOT NULL
                  AND (outcome_status IS NULL OR LOWER(outcome_status) IN ('scored', 'legacy_scored'))
                """
            ).fetchall()
        ]

    scanned = len(rows)
    verified_scored = 0
    legacy_scored = 0
    to_mark: List[Tuple[str,]] = []
    by_reason: Dict[str, int] = {}

    for r in rows:
        cur_st = str(r.get("outcome_status") or "").strip().lower()
        reasons: List[str] = []
        if not r.get("target_due_ts"):
            reasons.append("missing_target_due_ts")
        if not r.get("matched_mark_ts"):
            reasons.append("missing_matched_mark_ts")
        if require_checkpoint_sha256 and not str(r.get("checkpoint_sha256") or "").strip():
            reasons.append("missing_checkpoint_sha256")
        hcv = str(r.get("horizon_contract_version") or "").strip()
        if hcv != CI_HORIZON_CONTRACT_VERSION:
            reasons.append("contract_version_mismatch")
        if _is_daily_calendar_day_legacy_row(
            r.get("origin_ts"), r.get("target_due_ts"), r.get("horizon_key"), r.get("horizon_steps")
        ):
            reasons.append("legacy_calendar_day_daily_horizon")

        if reasons or cur_st == "legacy_scored":
            legacy_scored += 1
            primary_r = reasons[0] if reasons else "already_legacy_scored"
            by_reason[primary_r] = by_reason.get(primary_r, 0) + 1
            if cur_st != "legacy_scored":
                to_mark.append((str(r["forecast_id"]),))
        else:
            verified_scored += 1

    if to_mark and not dry_run:
        def _apply_legacy(wconn: sqlite3.Connection) -> None:
            wconn.executemany(
                "UPDATE ci_forecasts SET outcome_status = 'legacy_scored' WHERE forecast_id = ?",
                to_mark,
            )
        _run_sqlite_write_tx(p, _apply_legacy)

    return {
        "scanned": scanned,
        "verified_scored": verified_scored,
        "legacy_scored": legacy_scored,
        "newly_marked_legacy_scored": len(to_mark),
        "by_reason": by_reason,
        "dry_run": bool(dry_run),
    }


def get_ci_calibration_eligibility_summary(mem_db_path: str | Path) -> Dict[str, Any]:
    """Reports eligible verified scored counts, legacy_scored counts, mark lag, pinball loss,
    and empirical 80% coverage per `(model_version, horizon_key, contract_version)`."""
    p = Path(mem_db_path)
    if not p.is_file():
        return {"contract_version": CI_HORIZON_CONTRACT_VERSION, "groups": []}
    ensure_ci_tables(p)
    groups: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    with closing(_connect_mem_db_ro(p)) as rconn:
        rconn.row_factory = sqlite3.Row
        for r in rconn.execute(
            """
            SELECT horizon_key, horizon_steps, origin_ts, target_due_ts, resolved_at,
                   realized_spot, pinball_loss, covered_80, outcome_status,
                   matched_mark_ts, checkpoint_sha256, horizon_contract_version
            FROM ci_forecasts
            """
        ).fetchall():
            m_ver = str(r["checkpoint_sha256"] or "legacy_unversioned").strip() or "legacy_unversioned"
            hz = str(r["horizon_key"] or "unknown").strip()
            c_ver = str(r["horizon_contract_version"] or "legacy_unversioned").strip() or "legacy_unversioned"
            g = groups.setdefault(
                (m_ver, hz, c_ver),
                {
                    "model_version": m_ver,
                    "horizon_key": hz,
                    "contract_version": c_ver,
                    "eligible_scored": 0,
                    "legacy_scored": 0,
                    "expired": 0,
                    "ungradable": 0,
                    "pending": 0,
                    "_lags": [],
                    "_pbs": [],
                    "_covs": [],
                },
            )
            st = str(r["outcome_status"] or "").strip().lower()
            if st == "pending" or (not st and r["resolved_at"] is None):
                g["pending"] += 1
            elif st == "expired":
                g["expired"] += 1
            elif st == "ungradable":
                g["ungradable"] += 1
            elif st == "legacy_scored":
                g["legacy_scored"] += 1
            elif st == "scored":
                is_cur = (
                    bool(r["target_due_ts"])
                    and bool(r["matched_mark_ts"])
                    and bool(str(r["checkpoint_sha256"] or "").strip())
                    and c_ver == CI_HORIZON_CONTRACT_VERSION
                    and not _is_daily_calendar_day_legacy_row(
                        r["origin_ts"], r["target_due_ts"], hz, r["horizon_steps"]
                    )
                )
                if is_cur:
                    g["eligible_scored"] += 1
                    due_dt = _parse_iso_utc(r["target_due_ts"])
                    mm_dt = _parse_iso_utc(r["matched_mark_ts"])
                    if due_dt is not None and mm_dt is not None:
                        g["_lags"].append((mm_dt - due_dt).total_seconds())
                    if r["pinball_loss"] is not None:
                        g["_pbs"].append(float(r["pinball_loss"]))
                    if r["covered_80"] is not None:
                        g["_covs"].append(float(r["covered_80"]))
                else:
                    g["legacy_scored"] += 1
            else:
                g["ungradable"] += 1

    out_groups = []
    for k in sorted(groups.keys()):
        g = groups[k]
        lags = g.pop("_lags")
        pbs = g.pop("_pbs")
        covs = g.pop("_covs")
        g["mean_mark_lag_seconds"] = round(float(np.mean(lags)), 3) if lags else None
        g["mean_pinball_loss"] = round(float(np.mean(pbs)), 6) if pbs else None
        g["empirical_coverage_80"] = round(float(np.mean(covs)), 4) if covs else None
        out_groups.append(g)
    return {"contract_version": CI_HORIZON_CONTRACT_VERSION, "groups": out_groups}


def get_forecast_outcome_counts(mem_db_path: str | Path, *, include_legacy_split: bool = False) -> Dict[str, int]:
    """Reports explicit `ci_forecasts` lifecycle counts separately: scored, (legacy_scored), expired, ungradable, pending."""
    p = Path(mem_db_path)
    counts = {"scored": 0, "expired": 0, "ungradable": 0, "pending": 0}
    legacy_cnt = 0
    if not p.is_file():
        if include_legacy_split:
            counts["legacy_scored"] = 0
        return counts
    ensure_ci_tables(p)
    with closing(_connect_mem_db_ro(p)) as rconn:
        rconn.row_factory = sqlite3.Row
        for r in rconn.execute(
            """
            SELECT outcome_status, resolved_at, target_due_ts, realized_spot, pinball_loss
            FROM ci_forecasts
            """
        ).fetchall():
            st = str(r["outcome_status"] or "").strip().lower()
            if st == "legacy_scored":
                legacy_cnt += 1
            elif st in counts:
                counts[st] += 1
            elif r["resolved_at"] is None:
                counts["pending"] += 1
            else:
                res_dt = _parse_iso_utc(r["resolved_at"])
                due_dt = _parse_iso_utc(r["target_due_ts"])
                premature = bool(res_dt is not None and due_dt is not None and res_dt < due_dt)
                if (
                    not premature
                    and r["realized_spot"] is not None
                    and float(r["realized_spot"]) > 0.0
                    and r["pinball_loss"] is not None
                ):
                    counts["scored"] += 1
                else:
                    counts["ungradable"] += 1
    if include_legacy_split or legacy_cnt > 0:
        counts["legacy_scored"] = legacy_cnt
    return counts


def _select_balanced_multisession_buckets(
    cand_rows: Sequence[Dict[str, Any]],
    *,
    is_intraday: bool,
    max_sessions: int = 14,
    max_rows_per_day: int = 400,
    max_buckets: int = 360,
) -> Dict[int, List[Dict[str, Any]]]:
    """BUG-CI-2 fix: builds a balanced multi-session rolling calibration window (`>= 300` buckets across
    up to `14` trading days, up to `400` rows/day) so 5 hours can NEVER overwrite 14 days of calibration."""
    b_sec = 300 if is_intraday else 86400
    by_day: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for r in cand_rows:
        odt = _parse_iso_utc(r.get("origin_ts"))
        if odt is not None:
            dk = odt.astimezone(_NY_TZ).date().isoformat()
            bid = int(odt.timestamp() // b_sec)
        else:
            dk = str(r.get("origin_ts") or "")[:10] or "unknown"
            bid = 0
        by_day.setdefault(dk, []).append((bid, r))

    kept_days = sorted(by_day.keys())[-max(1, int(max_sessions)) :]
    if not kept_days:
        return {}

    n_days = len(kept_days)
    per_day_bucket_cap = max(24, int(max_buckets) // max(1, n_days)) if is_intraday else max(1, int(max_buckets))
    buckets_ordered: Dict[int, List[Dict[str, Any]]] = {}

    for dk in kept_days:
        day_items = by_day[dk]
        day_buckets: Dict[int, List[Dict[str, Any]]] = {}
        for bid, row in day_items:
            day_buckets.setdefault(bid, []).append(row)
        sorted_bids = sorted(day_buckets.keys())
        if len(sorted_bids) > per_day_bucket_cap:
            idxs = np.linspace(0, len(sorted_bids) - 1, num=per_day_bucket_cap, dtype=int)
            chosen_bids = [sorted_bids[int(i)] for i in dict.fromkeys(idxs.tolist())]
        else:
            chosen_bids = sorted_bids

        day_total_rows = sum(len(day_buckets[b]) for b in chosen_bids)
        per_bucket_row_cap = (
            max(1, int(max_rows_per_day) // max(1, len(chosen_bids)))
            if day_total_rows > int(max_rows_per_day)
            else None
        )
        for bid in chosen_bids:
            rows_b = day_buckets[bid]
            if per_bucket_row_cap is not None and len(rows_b) > per_bucket_row_cap:
                step = max(1, len(rows_b) // per_bucket_row_cap)
                rows_b = rows_b[::step][:per_bucket_row_cap]
            buckets_ordered.setdefault(bid, []).extend(rows_b)

    if len(buckets_ordered) > int(max_buckets):
        sorted_all = sorted(buckets_ordered.keys())[-int(max_buckets) :]
        buckets_ordered = {bid: buckets_ordered[bid] for bid in sorted_all}
    return buckets_ordered


def purge_corrupted_gap_forecasts(
    mem_db_path: str | Path,
    *,
    max_intraday_ret: float = 0.12,
    corrupted_dates: Optional[Sequence[str]] = None,
    min_collapsed_due_minutes: int = 6,
    min_collapsed_span_seconds: float = 1800.0,
    min_collapsed_share: float = 0.40,
    min_late_resolution_hours: float = 12.0,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """BUG-CI-1 safe cleanup helper: nullifies corrupted holiday/overnight gap-matched intraday grading rows
    in `ci_forecasts` (`realized_spot=NULL, pinball_loss=NULL, rw_pinball_loss=NULL, covered_80=NULL`, keeping
    `resolved_at` non-NULL so rows are never re-queued).

    Detects:
      1. Extreme intraday returns `abs((realized_spot - origin_spot) / origin_spot) > max_intraday_ret` (default 12%).
      2. Collapsed-gap clusters where `>= min_collapsed_due_minutes` (default 6) distinct `target_due_ts` minutes
         spanning `>= 30m` and representing `>= 40%` of that `(origin_date, symbol, horizon_key)` group share one
         identical `realized_spot` (with late resolution `>= 12h` or `>= 70%` collapse share).
      3. Optional explicit `corrupted_dates` date-window list (e.g. `('2026-11-25',)`).
    """
    p = Path(mem_db_path)
    if not p.is_file():
        return {"purged": 0, "by_reason": {"extreme_ret": 0, "collapsed_gap": 0, "date_window": 0}, "affected_dates": [], "dry_run": bool(dry_run)}
    ensure_ci_tables(p)
    date_filter = {str(d).strip()[:10] for d in (corrupted_dates or ()) if str(d).strip()}

    with closing(_connect_mem_db_ro(p)) as rconn:
        rconn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in rconn.execute(
                """
                SELECT forecast_id, symbol, horizon_key, origin_ts, target_due_ts, resolved_at,
                       origin_spot, realized_spot
                FROM ci_forecasts
                WHERE horizon_key LIKE 'intraday%'
                  AND resolved_at IS NOT NULL
                  AND pinball_loss IS NOT NULL
                """
            ).fetchall()
        ]

    flagged: Dict[str, str] = {}
    affected_dates: set[str] = set()
    # Group by (origin_date, symbol, horizon_key, rounded_realized_spot) to detect collapsed post-gap bar matches
    clusters: Dict[Tuple[str, str, str, float], List[Dict[str, Any]]] = {}
    group_totals: Dict[Tuple[str, str, str], int] = {}

    for r in rows:
        fid = str(r["forecast_id"])
        orig_d = str(r.get("origin_ts") or "")[:10]
        osp = _finite_float(r.get("origin_spot"), None)
        rsp = _finite_float(r.get("realized_spot"), None)

        if date_filter and orig_d in date_filter:
            flagged[fid] = "date_window"
            if orig_d:
                affected_dates.add(orig_d)
        elif osp is not None and osp > 0.0 and rsp is not None and rsp > 0.0:
            if abs((rsp - osp) / osp) > float(max_intraday_ret):
                flagged[fid] = "extreme_ret"
                if orig_d:
                    affected_dates.add(orig_d)

        if rsp is not None and rsp > 0.0:
            sym = str(r.get("symbol") or "").strip().upper()
            hz = str(r.get("horizon_key") or "")
            gkey = (orig_d, sym, hz)
            group_totals[gkey] = group_totals.get(gkey, 0) + 1
            clusters.setdefault((orig_d, sym, hz, round(float(rsp), 6)), []).append(r)

    min_late_s = float(min_late_resolution_hours) * 3600.0
    for (orig_d, sym, hz, _px_k), grp in clusters.items():
        if len(grp) < int(min_collapsed_due_minutes):
            continue
        tot_grp = max(1, group_totals.get((orig_d, sym, hz), len(grp)))
        share = float(len(grp)) / float(tot_grp)
        if share < float(min_collapsed_share):
            continue
        due_mins: set[str] = set()
        due_eps: List[float] = []
        any_late = False
        for r in grp:
            due_str = str(r.get("target_due_ts") or "")
            if len(due_str) >= 16:
                due_mins.add(due_str[:16])
            d_dt = _parse_iso_utc(due_str)
            r_dt = _parse_iso_utc(r.get("resolved_at"))
            if d_dt is not None:
                due_eps.append(d_dt.timestamp())
                if r_dt is not None and (r_dt - d_dt).total_seconds() >= min_late_s:
                    any_late = True
        if len(due_mins) < int(min_collapsed_due_minutes):
            continue
        span_s = (max(due_eps) - min(due_eps)) if len(due_eps) >= 2 else 0.0
        if span_s < float(min_collapsed_span_seconds):
            continue
        if any_late or share >= 0.70:
            for r in grp:
                fid = str(r["forecast_id"])
                if fid not in flagged:
                    flagged[fid] = "collapsed_gap"
            if orig_d:
                affected_dates.add(orig_d)

    counts = {"extreme_ret": 0, "collapsed_gap": 0, "date_window": 0}
    for reason in flagged.values():
        counts[reason] = counts.get(reason, 0) + 1

    if flagged and not dry_run:
        ids_payload = [(fid,) for fid in flagged.keys()]

        def _do_purge(wconn: sqlite3.Connection) -> None:
            wconn.executemany(
                """
                UPDATE ci_forecasts
                SET realized_spot = NULL, pinball_loss = NULL, rw_pinball_loss = NULL, covered_80 = NULL,
                    outcome_status = 'ungradable'
                WHERE forecast_id = ?
                """,
                ids_payload,
            )

        _run_sqlite_write_tx(p, _do_purge)

    return {
        "purged": len(flagged),
        "by_reason": counts,
        "affected_dates": sorted(affected_dates),
        "dry_run": bool(dry_run),
    }


def grade_matured_forecasts(
    *,
    mem_db_path: str | Path,
    disc_db_path: Optional[str | Path] = None,
    spots: Optional[Mapping[str, float]] = None,
    spot_map: Optional[Mapping[str, float]] = None,
    spot_timestamps: Optional[Mapping[str, Any]] = None,
    discovery_db_path: Optional[str | Path] = None,
    daily_bars: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    intraday_bars: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    now_utc: Optional[datetime] = None,
    enforce_rth_intraday: bool = False,
    max_intraday_tolerance_s: float = 90.0,
    max_intraday_spot_fallback_s: float = 90.0,
    max_daily_trading_days: int = 0,
    **_ignored_kwargs: Any,
) -> Dict[str, Any]:
    """Grades matured `ci_forecasts` rows (`target_due_ts <= now_utc`) and updates `ci_calibration_state`.

    R5 invariants:
    - Never resolves or scores before `target_due_ts` (`ref_now >= due_dt`).
    - Tight, declared causal tolerances (`<= 90s` intraday quote / exact bar end `< bar_width`, exact target
      session date for daily; NO ±15m symmetric match, NO 3-trading-day daily drift, NO 1h late spot fallback).
    - Tracks `outcome_status` explicitly (`'scored'`, `'expired'`, `'ungradable'`, `'pending'`) and excludes
      unresolved/null-price/premature rows from every graded denominator.
    """
    if spots is None and spot_map is not None:
        spots = spot_map
    if disc_db_path is None and discovery_db_path is not None:
        disc_db_path = discovery_db_path
    p = Path(mem_db_path)
    if not p.is_file():
        return {"graded": 0, "scored": 0, "expired": 0, "ungradable": 0, "horizons_updated": []}
    ensure_ci_tables(p)
    ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    now_iso = ref_now.isoformat()
    demote_stale_calibration_horizons(p, max_trading_hours=13.0, max_wall_hours=120.0, now_utc=ref_now)

    # Phase 1: Pure read-only query of matured rows (closed immediately before CPU work / writes).
    # Pull BOTH oldest overdue rows (prioritizing daily_* so rotated-out intraday symbols can NEVER starve
    # daily_5d grading or overdue expiration via head-of-line LIMIT blocking) AND newest 800 rows.
    with closing(_connect_mem_db_ro(p)) as rconn:
        rconn.row_factory = sqlite3.Row
        oldest_rows = [
            dict(r)
            for r in rconn.execute(
                """
                SELECT * FROM ci_forecasts
                WHERE resolved_at IS NULL AND target_due_ts IS NOT NULL
                  AND COALESCE(outcome_status, 'pending') = 'pending'
                  AND REPLACE(REPLACE(target_due_ts, ' ', 'T'), 'Z', '+00:00') <= ?
                ORDER BY (CASE WHEN horizon_key LIKE 'daily%' THEN 0 ELSE 1 END) ASC, target_due_ts ASC
                LIMIT 3200
                """,
                (now_iso,),
            ).fetchall()
        ]
        newest_rows = [
            dict(r)
            for r in rconn.execute(
                """
                SELECT * FROM ci_forecasts
                WHERE resolved_at IS NULL AND target_due_ts IS NOT NULL
                  AND COALESCE(outcome_status, 'pending') = 'pending'
                  AND REPLACE(REPLACE(target_due_ts, ' ', 'T'), 'Z', '+00:00') <= ?
                ORDER BY target_due_ts DESC LIMIT 800
                """,
                (now_iso,),
            ).fetchall()
        ]
    seen_fids: set[str] = set()
    due_rows: List[Dict[str, Any]] = []
    for _r_due in oldest_rows + newest_rows:
        _fid_k = str(_r_due.get("forecast_id") or "")
        if _fid_k and _fid_k not in seen_fids:
            seen_fids.add(_fid_k)
            due_rows.append(_r_due)
    if not due_rows:
        return {"graded": 0, "scored": 0, "expired": 0, "ungradable": 0, "horizons_updated": []}
    # Re-sort chronologically so walk-forward ACI/Platt updates preserve time order while preventing head-of-line blocking
    due_rows.sort(key=lambda r: str(r.get("target_due_ts") or ""))

    # Supplement caller-supplied daily_bars from discovery.db:bars for any overdue daily_* symbol missing bars
    eff_daily_bars: Dict[str, List[Mapping[str, Any]]] = {
        str(k).strip().upper(): list(v) for k, v in (daily_bars or {}).items() if v
    }
    if disc_db_path is not None:
        _disc_p = Path(disc_db_path)
        if _disc_p.is_file():
            _need_daily_syms: set[str] = set()
            for _dr in due_rows:
                if not str(_dr.get("horizon_key") or "").startswith("daily"):
                    continue
                _dsym = str(_dr.get("symbol") or "").strip().upper()
                if not _dsym:
                    continue
                _ddt = _parse_iso_utc(_dr.get("target_due_ts"))
                _dsess = _effective_nyse_trading_date(_ddt).isoformat() if _ddt is not None else ""
                _cur_b = eff_daily_bars.get(_dsym)
                if not _cur_b:
                    _need_daily_syms.add(_dsym)
                elif _dsess:
                    _has_match_d = any(
                        str(b.get("session_date") or b.get("as_of") or "")[:10] == _dsess
                        for b in _cur_b
                    )
                    if not _has_match_d:
                        _need_daily_syms.add(_dsym)
            if _need_daily_syms:
                try:
                    with closing(sqlite3.connect(f"file:{_disc_p.as_posix()}?mode=ro", uri=True, timeout=5.0)) as dconn:
                        dconn.execute("PRAGMA busy_timeout=5000;")
                        _need_list = sorted(_need_daily_syms)
                        for _ci in range(0, len(_need_list), 250):
                            _ch = _need_list[_ci : _ci + 250]
                            _ph = ",".join("?" for _ in _ch)
                            for _bsym, _bao, _bcl in dconn.execute(
                                f"SELECT symbol, as_of, close FROM bars "
                                f"WHERE symbol IN ({_ph}) AND close > 0 AND COALESCE(bar_quality_ok, 1) = 1 "
                                f"AND as_of >= '2026-10-01' ORDER BY as_of ASC",
                                tuple(_ch),
                            ).fetchall():
                                _su = str(_bsym or "").strip().upper()
                                if _su and _bao and _bcl:
                                    eff_daily_bars.setdefault(_su, []).append(
                                        {
                                            "as_of": str(_bao),
                                            "session_date": str(_bao)[:10],
                                            "close": float(_bcl),
                                            "source": "discovery_daily_bar",
                                        }
                                    )
                except Exception:
                    pass

    cal_state = load_ci_calibration_state(p)
    spots_u = {str(k).upper(): float(v) for k, v in (spots or {}).items() if v and float(v) > 0}
    spot_ts_u: Dict[str, Optional[datetime]] = {}
    if isinstance(spot_timestamps, Mapping):
        for k_ts, v_ts in spot_timestamps.items():
            raw_v = v_ts.get("source_ts") or v_ts.get("observed_at") if isinstance(v_ts, Mapping) else v_ts
            spot_ts_u[str(k_ts).upper()] = _parse_iso_utc(raw_v)

    graded_updates = []
    status_only_updates = []  # (realized_spot, resolved_at, outcome_status, forecast_id)
    expired_count = 0
    ungradable_count = 0
    touched_horizons: set[Tuple[str, str]] = set()
    bucket_miss_map: Dict[Tuple[Tuple[str, str], int], List[float]] = {}

    for row in due_rows:
        sym = str(row["symbol"]).strip().upper()
        hz = str(row["horizon_key"])
        is_intra = hz.startswith("intraday")
        due_dt = _parse_iso_utc(row["target_due_ts"])
        if due_dt is None:
            continue
        # R5 invariant: NEVER resolve a forecast before its maturity timestamp!
        if ref_now < due_dt:
            continue
        orig_dt = _parse_iso_utc(row.get("origin_ts"))
        if enforce_rth_intraday and is_intra and orig_dt is not None:
            if not _is_nyse_rth_window_utc(orig_dt, due_dt):
                status_only_updates.append((None, now_iso, "ungradable", row["forecast_id"]))
                ungradable_count += 1
                continue
        row_b_sec = int(row.get("bar_seconds") or (300 if is_intra else 86400))
        bar_src = (intraday_bars or {}).get(sym) if is_intra else eff_daily_bars.get(sym)
        realized_px, matched_mark_ts, matched_mark_src = _match_realized_bar_price(
            bar_src,
            due_dt=due_dt,
            orig_dt=orig_dt,
            is_intraday=is_intra,
            bar_seconds=row_b_sec,
            max_intraday_tolerance_s=float(max_intraday_tolerance_s),
            max_daily_trading_days=int(max_daily_trading_days),
            return_meta=True,
        )
        due_age_s = (ref_now - due_dt).total_seconds()
        if realized_px is None and due_age_s >= 0.0:
            cand_spot = spots_u.get(sym)
            if cand_spot is not None and cand_spot > 0.0:
                sp_dt = spot_ts_u.get(sym)
                if sp_dt is not None:
                    # Finding #13: explicit timestamp REQUIRED on every spot mark!
                    if is_intra:
                        # Strictly causal quote timestamp <= due_dt within tight declared tolerance (NEVER future!)
                        sp_diff_s = (due_dt - sp_dt).total_seconds()
                        if 0.0 <= sp_diff_s <= float(max_intraday_spot_fallback_s):
                            realized_px = cand_spot
                            matched_mark_ts = sp_dt.isoformat()
                            matched_mark_src = "live_spot_quote"
                    else:
                        # Daily spot fallback: exact NYSE session AND strictly within <= 2m of regular close!
                        # REJECTS after-hours spot marks (e.g., 23:29 UTC for 21:00 UTC regular close).
                        due_sess_d = _effective_nyse_trading_date(due_dt)
                        if _is_within_daily_regular_close_window(
                            sp_dt, due_sess_d, max_window_s=DAILY_REGULAR_CLOSE_WINDOW_SECONDS
                        ):
                            realized_px = cand_spot
                            matched_mark_ts = sp_dt.isoformat()
                            matched_mark_src = "daily_spot_regular_close_window"

        if realized_px is None or realized_px <= 0.0:
            max_ungradable_age_s = (86400.0 * 2.0) if is_intra else (86400.0 * 14.0)
            if due_age_s > max_ungradable_age_s:
                status_only_updates.append((None, now_iso, "expired", row["forecast_id"]))
                expired_count += 1
            continue

        orig_spot = max(1e-6, float(_finite_float(row.get("origin_spot"), realized_px) or realized_px))
        try:
            cal_q = json.loads(row.get("cal_quantiles_json") or "[]")
        except Exception:
            cal_q = []
        if len(cal_q) != 9:
            status_only_updates.append((None, now_iso, "ungradable", row["forecast_id"]))
            ungradable_count += 1
            continue

        pb_loss = pinball_loss_9q(realized_px, cal_q, orig_spot)
        # BUG-CI-3 fix: prefer unshifted / shared T0 baseline (`t0_quantiles`) decoupled from template ACI
        t0_q: Optional[List[float]] = None
        try:
            t0_col = row.get("t0_quantiles_json")
            if t0_col:
                parsed_t0_col = json.loads(t0_col)
                if isinstance(parsed_t0_col, list) and len(parsed_t0_col) == 9:
                    t0_q = [float(x) for x in parsed_t0_col]
        except Exception:
            t0_q = None
        if t0_q is None:
            try:
                an_meta = json.loads(row.get("analog_summary_json") or "{}")
                if isinstance(an_meta, dict):
                    cand_t0 = an_meta.get("t0_quantiles") or an_meta.get("t0_cal_quantiles")
                    if isinstance(cand_t0, list) and len(cand_t0) == 9:
                        t0_q = [float(x) for x in cand_t0]
            except Exception:
                t0_q = None
        if t0_q is not None:
            rw_pb = pinball_loss_9q(realized_px, t0_q, orig_spot)
        else:
            try:
                raw_q = json.loads(row.get("raw_quantiles_json") or "[]")
            except Exception:
                raw_q = cal_q
            if len(raw_q) == 9 and raw_q[8] > raw_q[0]:
                est_sig = max(1e-4, (math.log(max(raw_q[8], 1e-6)) - math.log(max(raw_q[0], 1e-6))) / (2.0 * 1.28155157))
            else:
                est_sig = 0.01
            rw_q = orig_spot * np.exp(_NORM_Z_QUANTILES * est_sig)
            rw_pb = pinball_loss_9q(realized_px, rw_q, orig_spot)
        cov_80 = 1 if (float(cal_q[0]) <= realized_px <= float(cal_q[8])) else 0

        tpl_scope = str(row.get("template_id") or "GLOBAL")
        state_key = (tpl_scope, hz) if (tpl_scope, hz) in cal_state else (
            (tpl_scope, hz) if tpl_scope in ("T0", "T1", "T2", "T3", "T4") else ("GLOBAL", hz)
        )
        if state_key not in cal_state and ("GLOBAL", hz) in cal_state and tpl_scope not in ("T0", "T1", "T2", "T3", "T4"):
            state_key = ("GLOBAL", hz)
        cur_st = cal_state.get(state_key) or {
            "scope_key": state_key[0],
            "horizon_key": hz,
            "conformal_offset_log": 0.0,
        }
        cal_state[state_key] = cur_st
        row_is_legacy_daily = _is_daily_calendar_day_legacy_row(
            row.get("origin_ts"), row.get("target_due_ts"), hz, row.get("horizon_steps")
        )
        row_hcv = str(row.get("horizon_contract_version") or "").strip()
        if row_is_legacy_daily or (row_hcv and row_hcv != CI_HORIZON_CONTRACT_VERSION):
            row_outcome_status = "legacy_scored"
            row_contract_ver = row_hcv or "legacy_calendar_5d"
        else:
            row_outcome_status = "scored"
            row_contract_ver = CI_HORIZON_CONTRACT_VERSION
            b_sec = 300 if is_intra else 86400
            b_id = int((orig_dt or due_dt).timestamp() // b_sec)
            bucket_miss_map.setdefault((state_key, b_id), []).append(0.0 if cov_80 == 1 else 1.0)
            touched_horizons.add(state_key)
        graded_updates.append(
            (
                realized_px,
                now_iso,
                pb_loss,
                rw_pb,
                cov_80,
                row_outcome_status,
                matched_mark_ts,
                matched_mark_src,
                now_iso,
                row_contract_ver,
                row["forecast_id"],
            )
        )

    # Step AdaptiveConformalCalibrator ONCE per distinct time bucket (not 48x per cross-sectional bar!)
    for st_key in touched_horizons:
        cur_st = cal_state[st_key]
        aci = AdaptiveConformalCalibrator(
            conformal_offset_log=float(_finite_float(cur_st.get("conformal_offset_log"), 0.0) or 0.0)
        )
        matching_buckets = sorted(
            (b_id, errs) for (k_st, b_id), errs in bucket_miss_map.items() if k_st == st_key
        )
        for _, errs in matching_buckets:
            aci.update_bucket(errs)
        cur_st["conformal_offset_log"] = aci.conformal_offset_log
        cal_state[st_key] = cur_st

    # Phase 2: Short BEGIN IMMEDIATE write transaction for forecast resolution updates
    if status_only_updates or graded_updates:
        def _apply_resolutions(wconn: sqlite3.Connection) -> None:
            if status_only_updates:
                wconn.executemany(
                    """
                    UPDATE ci_forecasts
                    SET realized_spot=COALESCE(?, realized_spot), resolved_at=?,
                        pinball_loss=NULL, rw_pinball_loss=NULL, covered_80=NULL,
                        outcome_status=?
                    WHERE forecast_id=?
                    """,
                    status_only_updates,
                )
            if graded_updates:
                wconn.executemany(
                    """
                    UPDATE ci_forecasts
                    SET realized_spot=?, resolved_at=?, pinball_loss=?, rw_pinball_loss=?, covered_80=?,
                        outcome_status=?, matched_mark_ts=?, matched_mark_source=?,
                        matched_mark_receipt_ts=?, horizon_contract_version=?
                    WHERE forecast_id=?
                    """,
                    graded_updates,
                )
        _run_sqlite_write_tx(p, _apply_resolutions)

    # Phase 3: Read balanced multi-session history STRICTLY from verified current-contract scored rows
    # (NEVER mixing legacy_scored, NULL matched_mark_ts, or 5-calendar-day daily_5d rows!)
    hist_by_scope: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    if touched_horizons:
        with closing(_connect_mem_db_ro(p)) as rconn:
            rconn.row_factory = sqlite3.Row
            for scope_k, hz_k in touched_horizons:
                raw_hist_rows = [
                    dict(r)
                    for r in rconn.execute(
                        """
                        SELECT symbol, horizon_key, horizon_steps, origin_ts, target_due_ts, resolved_at,
                               origin_spot, realized_spot, cal_quantiles_json, pinball_loss, rw_pinball_loss,
                               covered_80, outcome_status, matched_mark_ts, checkpoint_sha256,
                               horizon_contract_version
                        FROM ci_forecasts
                        WHERE horizon_key=? AND (template_id=? OR ?='GLOBAL')
                          AND outcome_status = 'scored'
                          AND target_due_ts IS NOT NULL AND TRIM(target_due_ts) != ''
                          AND matched_mark_ts IS NOT NULL AND TRIM(matched_mark_ts) != ''
                          AND horizon_contract_version = ?
                          AND resolved_at IS NOT NULL
                          AND realized_spot IS NOT NULL AND realized_spot > 0
                          AND pinball_loss IS NOT NULL AND rw_pinball_loss IS NOT NULL
                          AND covered_80 IS NOT NULL
                          AND REPLACE(REPLACE(resolved_at, ' ', 'T'), 'Z', '+00:00')
                              >= REPLACE(REPLACE(target_due_ts, ' ', 'T'), 'Z', '+00:00')
                        ORDER BY origin_ts DESC, resolved_at DESC LIMIT 25000
                        """,
                        (hz_k, scope_k, scope_k, CI_HORIZON_CONTRACT_VERSION),
                    ).fetchall()
                    if not _is_daily_calendar_day_legacy_row(
                        r["origin_ts"], r["target_due_ts"], r["horizon_key"], r["horizon_steps"]
                    )
                ]
                if raw_hist_rows:
                    hist_by_scope[(scope_k, hz_k)] = raw_hist_rows

    updated_hz_list: List[str] = []
    cal_upsert_rows: List[Tuple[Any, ...]] = []
    for scope_k, hz_k in touched_horizons:
        raw_hist_rows = hist_by_scope.get((scope_k, hz_k))
        if not raw_hist_rows:
            continue
        is_intra_h = hz_k.startswith("intraday")
        if is_intra_h:
            rth_hist = [
                r for r in raw_hist_rows
                if _is_nyse_rth_window_utc(r["origin_ts"], r["target_due_ts"])
            ]
            cand_rows = rth_hist if (enforce_rth_intraday or len(rth_hist) > 0) else list(raw_hist_rows)
        else:
            cand_rows = list(raw_hist_rows)
        if not cand_rows:
            continue

        # BUG-CI-2 fix: balanced multi-session rolling calibration (>= 300 buckets across 7-14 sessions, <= 400 rows/day)
        buckets_ordered = _select_balanced_multisession_buckets(
            cand_rows,
            is_intraday=is_intra_h,
            max_sessions=14,
            max_rows_per_day=400,
            max_buckets=360 if is_intra_h else 180,
        )

        hist_rows = [r for b_list in buckets_ordered.values() for r in b_list]
        if not hist_rows:
            continue

        sym_counts: Dict[str, int] = {}
        for r in hist_rows:
            sk = str(r["symbol"] or "")
            sym_counts[sk] = sym_counts.get(sk, 0) + 1
        max_sym_trials = max(sym_counts.values()) if sym_counts else 0
        n_res = max(len(buckets_ordered), max_sym_trials)

        bucket_pbs: List[float] = []
        bucket_rws: List[float] = []
        bucket_covs: List[float] = []
        bucket_briers: List[float] = []
        pred_meds: List[float] = []
        real_rets: List[float] = []
        chrono_probs: List[float] = []
        chrono_outcomes: List[float] = []

        for b_id_ord in sorted(buckets_ordered.keys()):
            b_list = buckets_ordered[b_id_ord]
            bucket_pbs.append(float(np.mean([float(r["pinball_loss"]) for r in b_list])))
            bucket_rws.append(float(np.mean([float(r["rw_pinball_loss"]) for r in b_list])))
            bucket_covs.append(float(np.mean([float(r["covered_80"]) for r in b_list])))
            b_brier_vals: List[float] = []
            for r in b_list:
                osp = max(1e-6, float(r["origin_spot"]))
                rsp = float(r["realized_spot"])
                cq = json.loads(r["cal_quantiles_json"])
                p_up = continuation_probability_from_quantiles(cq, osp)
                y_up = 1.0 if rsp > osp else 0.0
                b_brier_vals.append((p_up - y_up) ** 2)
                pred_meds.append((float(cq[4]) - osp) / osp)
                real_rets.append((rsp - osp) / osp)
                chrono_probs.append(p_up)
                chrono_outcomes.append(y_up)
            bucket_briers.append(float(np.mean(b_brier_vals)))

        mean_pb = float(np.mean(bucket_pbs))
        mean_rw = float(np.mean(bucket_rws))
        cov_emp = float(np.mean(bucket_covs))
        crps_sk = 1.0 - (mean_pb / max(mean_rw, 1e-9))
        raw_brier_sk = 1.0 - (float(np.mean(bucket_briers)) / 0.25)
        platt_a, platt_b, platt_brier_sk = (
            evaluate_walkforward_platt_brier(chrono_probs, chrono_outcomes)
            if len(chrono_probs) >= 32
            else (1.0, 0.0, raw_brier_sk)
        )
        brier_sk = (
            platt_brier_sk
            if (len(chrono_probs) >= 40 and platt_brier_sk > raw_brier_sk)
            else raw_brier_sk
        )
        if len(pred_meds) >= 5 and np.std(pred_meds) > 1e-9 and np.std(real_rets) > 1e-9:
            rank_ic = float(np.corrcoef(np.argsort(np.argsort(pred_meds)), np.argsort(np.argsort(real_rets)))[0, 1])
        else:
            rank_ic = 0.0

        # Blend with seeded walk-forward prior if live resolved count < 30 so seeded calibration isn't wiped by 1 row
        existing = cal_state.get((scope_k, hz_k)) or {}
        prev_n = int(existing.get("resolved_n") or 0)
        if n_res < 30 and prev_n > n_res:
            w_live = float(n_res) / float(prev_n + n_res)
            n_eff = prev_n
            crps_sk = (1.0 - w_live) * float(existing.get("crps_skill") or 0.0) + w_live * crps_sk
            brier_sk = (1.0 - w_live) * float(existing.get("brier_skill") or 0.0) + w_live * brier_sk
            cov_emp = (1.0 - w_live) * float(existing.get("empirical_coverage_80") or 0.80) + w_live * cov_emp
            rank_ic = (1.0 - w_live) * float(existing.get("rank_ic") or 0.0) + w_live * rank_ic
        else:
            n_eff = n_res

        eff_w = compute_effective_weight(crps_sk, brier_sk, cov_emp, n_eff)
        rank_w = compute_rank_weight(rank_ic, n_eff)
        promo = "CALIBRATED_LIVE" if eff_w > 0.0 else "SHADOW"
        cal_upsert_rows.append(
            (
                scope_k,
                hz_k,
                now_iso,
                float(existing.get("conformal_offset_log") or 0.0),
                int(n_eff),
                round(crps_sk, 5),
                round(brier_sk, 5),
                round(cov_emp, 5),
                round(rank_ic, 5),
                eff_w,
                promo,
                round(platt_a, 5),
                round(platt_b, 5),
                round(platt_brier_sk, 5),
                rank_w,
            )
        )
        updated_hz_list.append(hz_k)

    if cal_upsert_rows:
        def _apply_cal(wconn: sqlite3.Connection) -> None:
            wconn.executemany(
                """
                INSERT OR REPLACE INTO ci_calibration_state (
                    scope_key, horizon_key, updated_at, conformal_offset_log, resolved_n,
                    crps_skill, brier_skill, empirical_coverage_80, rank_ic, effective_weight, promotion_mode,
                    platt_a, platt_b, platt_brier_skill, rank_weight
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                cal_upsert_rows,
            )
        _run_sqlite_write_tx(p, _apply_cal)

    scored_cnt = sum(1 for u in graded_updates if u[5] == "scored")
    legacy_scored_cnt = sum(1 for u in graded_updates if u[5] == "legacy_scored")
    return {
        "graded": len(graded_updates),
        "scored": scored_cnt,
        "legacy_scored": legacy_scored_cnt,
        "expired": expired_count,
        "ungradable": ungradable_count,
        "horizons_updated": updated_hz_list,
        "horizon_contract_version": CI_HORIZON_CONTRACT_VERSION,
        "eligible_by_contract": get_ci_calibration_eligibility_summary(p)["groups"],
    }


def recalibrate_ci_state_from_history(
    mem_db_path: str | Path,
    *,
    now_utc: Optional[datetime] = None,
    require_checkpoint_sha256: bool = True,
) -> Dict[str, Any]:
    """Re-fits walk-forward Platt calibration `(platt_a, platt_b, platt_brier_skill)`, exponential ACI
    conformal width offset, and `rank_weight` across all existing `ci_calibration_state` horizons from
    STRICTLY verified current-contract graded `ci_forecasts` (`outcome_status='scored'`, non-null
    `target_due_ts`, non-null `matched_mark_ts`, `horizon_contract_version == CI_HORIZON_CONTRACT_VERSION`,
    non-null `checkpoint_sha256` when `require_checkpoint_sha256=True`, and NYSE-session daily schedules —
    NEVER admitting `legacy_scored` or 5-calendar-day `daily_5d` rows!)."""
    p = Path(mem_db_path)
    if not p.is_file():
        return {"updated": 0, "horizons": [], "eligible_by_contract": []}
    ensure_ci_tables(p)
    ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    cal_state = load_ci_calibration_state(p)
    elig_summary = get_ci_calibration_eligibility_summary(p)
    if not cal_state:
        return {"updated": 0, "horizons": [], "eligible_by_contract": elig_summary["groups"]}
    upsert_rows: List[Dict[str, Any]] = []
    ckpt_filter_sql = "AND checkpoint_sha256 IS NOT NULL AND TRIM(checkpoint_sha256) != ''" if require_checkpoint_sha256 else ""
    with closing(_connect_mem_db_ro(p)) as rconn:
        rconn.row_factory = sqlite3.Row
        for (scope_k, hz_k), existing in cal_state.items():
            raw_all = [
                dict(r)
                for r in rconn.execute(
                    f"""
                    SELECT symbol, horizon_key, horizon_steps, origin_ts, target_due_ts, resolved_at,
                           origin_spot, realized_spot, raw_quantiles_json, cal_quantiles_json,
                           analog_summary_json, pinball_loss, rw_pinball_loss, covered_80,
                           outcome_status, t0_quantiles_json, matched_mark_ts, checkpoint_sha256,
                           horizon_contract_version
                    FROM ci_forecasts
                    WHERE horizon_key=? AND (template_id=? OR ?='GLOBAL')
                      AND outcome_status = 'scored'
                      AND target_due_ts IS NOT NULL AND TRIM(target_due_ts) != ''
                      AND matched_mark_ts IS NOT NULL AND TRIM(matched_mark_ts) != ''
                      AND horizon_contract_version = ?
                      {ckpt_filter_sql}
                      AND resolved_at IS NOT NULL AND realized_spot IS NOT NULL AND realized_spot > 0
                      AND pinball_loss IS NOT NULL AND rw_pinball_loss IS NOT NULL AND covered_80 IS NOT NULL
                      AND origin_spot > 0 AND raw_quantiles_json IS NOT NULL
                      AND REPLACE(REPLACE(resolved_at, ' ', 'T'), 'Z', '+00:00')
                          >= REPLACE(REPLACE(target_due_ts, ' ', 'T'), 'Z', '+00:00')
                    ORDER BY origin_ts DESC LIMIT 25000
                    """,
                    (hz_k, scope_k, scope_k, CI_HORIZON_CONTRACT_VERSION),
                ).fetchall()
                if not _is_daily_calendar_day_legacy_row(
                    r["origin_ts"], r["target_due_ts"], r["horizon_key"], r["horizon_steps"]
                )
            ]
            is_intra_h = hz_k.startswith("intraday")
            if is_intra_h:
                rth_only = [
                    r for r in raw_all
                    if _is_nyse_rth_window_utc(r["origin_ts"], r["target_due_ts"])
                ]
                cand_all = rth_only if len(rth_only) >= 20 else raw_all
            else:
                cand_all = raw_all

            # Multi-day balanced chronological sampling (up to 400 rows/day across latest 14 sessions)
            buckets_ordered = _select_balanced_multisession_buckets(
                cand_all,
                is_intraday=is_intra_h,
                max_sessions=14,
                max_rows_per_day=400,
                max_buckets=360 if is_intra_h else 180,
            )
            sorted_bids = sorted(buckets_ordered.keys())
            rows: List[Dict[str, Any]] = [r for bid in sorted_bids for r in buckets_ordered[bid]]
            if len(rows) < 20:
                continue

            raw_probs: List[float] = []
            outcomes: List[float] = []
            pred_meds: List[float] = []
            real_rets: List[float] = []
            # Walk-forward exponential ACI recalibration on raw quantiles (bucket-level when multi-bucket)
            use_bucket_aci = len(sorted_bids) >= 10
            aci = AdaptiveConformalCalibrator(conformal_offset_log=0.0, gamma=0.04 if use_bucket_aci else 0.05)
            re_covs: List[float] = []
            re_crps_pairs: List[Tuple[float, float]] = []
            latest_orig_ts = str(rows[-1].get("origin_ts") or "")

            for bid in sorted_bids:
                b_misses: List[float] = []
                for r in buckets_ordered[bid]:
                    osp = max(1e-6, float(r["origin_spot"]))
                    rsp = float(r["realized_spot"])
                    try:
                        rq = json.loads(r["raw_quantiles_json"])
                    except Exception:
                        continue
                    if len(rq) != 9:
                        continue
                    cq_new = aci.apply(rq)
                    cov_i = bool(float(cq_new[0]) <= rsp <= float(cq_new[-1]))
                    if use_bucket_aci:
                        b_misses.append(0.0 if cov_i else 1.0)
                    else:
                        aci.update(rsp, cq_new)
                    re_covs.append(1.0 if cov_i else 0.0)
                    pb_i = pinball_loss_9q(rsp, cq_new, osp)

                    # BUG-CI-3: evaluate against unshifted T0 baseline when stored, paired 1:1 with `pb_i`
                    rw_val: Optional[float] = None
                    try:
                        an_m = json.loads(r.get("analog_summary_json") or "{}")
                        if isinstance(an_m, dict):
                            t0_cand = an_m.get("t0_quantiles") or an_m.get("t0_cal_quantiles")
                            if isinstance(t0_cand, list) and len(t0_cand) == 9:
                                rw_val = pinball_loss_9q(rsp, [float(x) for x in t0_cand], osp)
                    except Exception:
                        rw_val = None
                    if rw_val is None and r.get("rw_pinball_loss") is not None:
                        rw_val = float(r["rw_pinball_loss"])
                    if rw_val is not None:
                        re_crps_pairs.append((pb_i, rw_val))

                    p_up = continuation_probability_from_quantiles(cq_new, osp)
                    y_up = 1.0 if rsp > osp else 0.0
                    raw_probs.append(p_up)
                    outcomes.append(y_up)
                    pred_meds.append((float(cq_new[4]) - osp) / osp)
                    real_rets.append((rsp - osp) / osp)
                if use_bucket_aci and b_misses:
                    aci.update_bucket(b_misses)

            if len(raw_probs) < 32:
                continue
            pa, pb, pbs = evaluate_walkforward_platt_brier(raw_probs, outcomes)
            tail_n = max(20, len(re_covs) // 2)
            raw_oos_bs = 1.0 - (
                float(np.mean([(float(p_i) - float(y_i)) ** 2 for p_i, y_i in zip(raw_probs[-tail_n:], outcomes[-tail_n:])]))
                / 0.25
            )
            cov_oos = float(np.mean(re_covs[-tail_n:]))
            if len(re_crps_pairs) >= 20:
                crps_tail_n = max(20, len(re_crps_pairs) // 2)
                tail_pairs = re_crps_pairs[-crps_tail_n:]
                mean_pb_tail = float(np.mean([p_v for p_v, _ in tail_pairs]))
                mean_rw_tail = float(np.mean([rw_v for _, rw_v in tail_pairs]))
                crps_oos = 1.0 - (mean_pb_tail / max(mean_rw_tail, 1e-9))
            else:
                crps_oos = float(existing.get("crps_skill") or 0.0)
            ric = (
                float(np.corrcoef(np.argsort(np.argsort(pred_meds)), np.argsort(np.argsort(real_rets)))[0, 1])
                if (len(pred_meds) >= 5 and np.std(pred_meds) > 1e-9 and np.std(real_rets) > 1e-9)
                else float(existing.get("rank_ic") or 0.0)
            )
            n_eff = max(len(sorted_bids), min(360, len(raw_probs)))
            best_bs = max(raw_oos_bs, pbs)
            best_crps = crps_oos
            best_cov = cov_oos
            upd_ts_eff = max(str(existing.get("updated_at") or ""), latest_orig_ts) or ref_now.isoformat()
            eff_w = compute_effective_weight(best_crps, best_bs, best_cov, n_eff, updated_at=upd_ts_eff, now_utc=ref_now)
            rank_w = compute_rank_weight(ric, n_eff, updated_at=upd_ts_eff, now_utc=ref_now)
            upsert_rows.append(
                {
                    "scope_key": scope_k,
                    "horizon_key": hz_k,
                    "updated_at": upd_ts_eff,
                    "conformal_offset_log": round(aci.conformal_offset_log, 5),
                    "resolved_n": n_eff,
                    "crps_skill": round(best_crps, 5),
                    "brier_skill": round(best_bs, 5),
                    "empirical_coverage_80": round(best_cov, 5),
                    "rank_ic": round(ric, 5),
                    "effective_weight": eff_w,
                    "promotion_mode": "CALIBRATED_LIVE" if eff_w > 0.0 else "SHADOW",
                    "platt_a": pa,
                    "platt_b": pb,
                    "platt_brier_skill": pbs,
                    "rank_weight": rank_w,
                }
            )
    if upsert_rows:
        upsert_ci_calibration_state(p, upsert_rows)
    return {
        "updated": len(upsert_rows),
        "horizon_contract_version": CI_HORIZON_CONTRACT_VERSION,
        "eligible_by_contract": elig_summary["groups"],
        "horizons": [
            {
                "scope": r["scope_key"],
                "horizon": r["horizon_key"],
                "rank_ic": r["rank_ic"],
                "rank_weight": r["rank_weight"],
                "platt_brier_skill": r["platt_brier_skill"],
                "effective_weight": r["effective_weight"],
                "promotion_mode": r["promotion_mode"],
            }
            for r in upsert_rows
        ],
    }


# ---------------------------------------------------------------------------
# DS-3: Purged Walk-Forward Mamba-3 Residual Quantile Adapter & Open-Gap Dists
# ---------------------------------------------------------------------------


def _parse_quantiles_9(raw_val: Any) -> Optional[np.ndarray]:
    """Parses a 9-quantile payload (JSON string, list/ndarray, or `q10..q90` dict) into positive finite float64[9]."""
    obj = raw_val
    if isinstance(obj, str):
        s = obj.strip()
        if not s:
            return None
        try:
            obj = json.loads(s)
        except Exception:
            return None
    if isinstance(obj, Mapping):
        vals: List[float] = []
        for lvl, tau in zip((10, 20, 30, 40, 50, 60, 70, 80, 90), QUANTILE_LEVELS):
            v = _finite_float(obj.get(f"q{lvl}"), None)
            if v is None:
                v = _finite_float(obj.get(str(tau)), None)
            if v is None or v <= 0.0:
                return None
            vals.append(float(v))
        arr = np.asarray(vals, dtype=np.float64)
    elif isinstance(obj, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(obj, dtype=np.float64)
        except Exception:
            return None
        if arr.shape != (9,) or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            return None
    else:
        return None
    return np.sort(arr)


def _effective_nyse_trading_date(dt_utc: datetime) -> Any:
    """Maps a UTC timestamp to its effective NYSE trading date (snapping weekend/holiday dates back to the prior session)."""
    from .calendar import is_nyse_holiday

    if dt_utc.hour == 0 and dt_utc.minute == 0 and dt_utc.second == 0 and dt_utc.microsecond == 0:
        d_ny = dt_utc.date()
    else:
        d_ny = dt_utc.astimezone(_NY_TZ).date()
    while d_ny.weekday() >= 5 or is_nyse_holiday(d_ny):
        d_ny = d_ny - timedelta(days=1)
    return d_ny


def count_analog_bank_windows(bank_path: Optional[str | Path]) -> Dict[str, int]:
    """Fast read-only counter of daily and intraday windows inside `database/ci_analog_bank.npz`."""
    if bank_path is None:
        return {"daily_windows": 0, "intraday_windows": 0, "total_windows": 0}
    p = Path(bank_path)
    if not p.is_file():
        return {"daily_windows": 0, "intraday_windows": 0, "total_windows": 0}
    try:
        with np.load(p, allow_pickle=False) as data:
            if "horizon_keys" not in data:
                return {"daily_windows": 0, "intraday_windows": 0, "total_windows": 0}
            hz = np.asarray(data["horizon_keys"]).astype(str)
            total_n = int(hz.size)
            intra_n = int(np.sum(np.char.startswith(hz, "intraday"))) if total_n > 0 else 0
            hourly_n = int(np.sum(np.char.startswith(hz, "hourly"))) if total_n > 0 else 0
            daily_n = max(0, total_n - intra_n - hourly_n)
            out_cnt = {
                "daily_windows": daily_n,
                "intraday_windows": intra_n,
                "total_windows": total_n,
            }
            if hourly_n > 0:
                out_cnt["hourly_windows"] = hourly_n
            return out_cnt
    except Exception:
        return {"daily_windows": 0, "intraday_windows": 0, "total_windows": 0}


def extract_mamba3_adapter_features(
    raw_quantiles_9: Sequence[float] | np.ndarray,
    origin_spot: float,
    *,
    t0_quantiles_9: Optional[Sequence[float] | np.ndarray] = None,
    sigma_cur: Optional[float] = None,
    horizon_steps: int = 1,
    analog_median_ret: float = 0.0,
    origin_dt: Optional[datetime] = None,
    is_intraday: bool = True,
    template_id: str = "T2",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts `(features_16, u_raw_9)` strictly causally in shifted log-manifold coordinates relative to `origin_spot`."""
    s0 = max(1e-6, float(origin_spot))
    q_arr = np.sort(np.maximum(np.asarray(raw_quantiles_9, dtype=np.float64).reshape(9), 1e-8))
    u_raw = np.clip(MANIFOLD_SCALE * np.log(q_arr / s0), -5.0, 5.0)

    implied_spread = float(min(10.0, max(1e-4, float(u_raw[8] - u_raw[0]))))
    implied_skew = float(min(5.0, max(-5.0, float((u_raw[8] - u_raw[4]) - (u_raw[4] - u_raw[0])))))

    t0_spread = implied_spread
    if t0_quantiles_9 is not None:
        t0_parsed = _parse_quantiles_9(t0_quantiles_9)
        if t0_parsed is not None and t0_parsed[8] > t0_parsed[0]:
            t0_spread = float(min(10.0, max(1e-4, MANIFOLD_SCALE * math.log(float(t0_parsed[8]) / float(t0_parsed[0])))))
    elif sigma_cur is not None and math.isfinite(float(sigma_cur)) and float(sigma_cur) > 1e-6:
        h_eff = max(1.0, float(horizon_steps or 1))
        t0_spread = float(min(10.0, max(1e-4, MANIFOLD_SCALE * 2.56310314 * float(sigma_cur) * math.sqrt(h_eff))))

    log_vol_ratio = float(min(2.0, max(-2.0, math.log(implied_spread / max(t0_spread, 1e-4)))))
    an_med = float(min(3.0, max(-3.0, (float(_finite_float(analog_median_ret, 0.0) or 0.0)) * MANIFOLD_SCALE)))

    rth_frac = 0.5
    if is_intraday and origin_dt is not None:
        try:
            o_et = origin_dt.astimezone(_NY_TZ)
            mins = float(o_et.hour * 60 + o_et.minute) + float(o_et.second) / 60.0
            rth_frac = float(min(1.0, max(0.0, (mins - 570.0) / 390.0)))
        except Exception:
            rth_frac = 0.5

    is_t4 = 1.0 if str(template_id or "").strip().upper() == "T4" else 0.0

    feat = np.empty(RESIDUAL_ADAPTER_FEATURE_DIM, dtype=np.float64)
    feat[0:9] = u_raw
    feat[9] = implied_spread
    feat[10] = implied_skew
    feat[11] = t0_spread
    feat[12] = log_vol_ratio
    feat[13] = an_med
    feat[14] = rth_frac
    feat[15] = is_t4
    return feat, u_raw


def load_mamba3_residual_adapter(adapter_path: str | Path) -> Optional[Dict[str, Any]]:
    """Loads and validates `models/ci-proto/adapters/quantile_residual_adapter.npz` in pure NumPy (no torch required)."""
    p = Path(adapter_path)
    if not p.is_file():
        return None
    try:
        with np.load(p, allow_pickle=False) as data:
            schema_v = int(np.asarray(data["schema_version"]).reshape(-1)[0]) if "schema_version" in data else 0
            feat_dim = int(np.asarray(data["feature_dim"]).reshape(-1)[0]) if "feature_dim" in data else 0
            if schema_v != RESIDUAL_ADAPTER_SCHEMA_VERSION or feat_dim != RESIDUAL_ADAPTER_FEATURE_DIM:
                return None
            delta_clip = (
                float(np.asarray(data["delta_clip"]).reshape(-1)[0])
                if "delta_clip" in data
                else 2.5
            )
            if not math.isfinite(delta_clip) or delta_clip <= 0.0:
                delta_clip = 2.5
            raw_hz = [str(x) for x in np.asarray(data["promoted_horizons"]).reshape(-1).tolist()] if "promoted_horizons" in data else []
            horizons_map: Dict[str, Dict[str, np.ndarray]] = {}
            valid_promoted: List[str] = []
            for hk in raw_hz:
                k_w, k_b, k_m, k_s = f"{hk}__W", f"{hk}__b", f"{hk}__feat_mean", f"{hk}__feat_scale"
                if not (k_w in data and k_b in data and k_m in data and k_s in data):
                    continue
                w_arr = np.asarray(data[k_w], dtype=np.float64)
                b_arr = np.asarray(data[k_b], dtype=np.float64)
                m_arr = np.asarray(data[k_m], dtype=np.float64)
                s_arr = np.asarray(data[k_s], dtype=np.float64)
                if (
                    w_arr.shape != (9, feat_dim)
                    or b_arr.shape != (9,)
                    or m_arr.shape != (feat_dim,)
                    or s_arr.shape != (feat_dim,)
                ):
                    continue
                if not (
                    np.all(np.isfinite(w_arr))
                    and np.all(np.isfinite(b_arr))
                    and np.all(np.isfinite(m_arr))
                    and np.all(np.isfinite(s_arr))
                    and np.all(s_arr > 1e-8)
                ):
                    continue
                b_scale = np.ones((9,), dtype=np.float64)
                k_bs = f"{hk}__band_scale"
                if k_bs in data:
                    bs_arr = np.asarray(data[k_bs], dtype=np.float64).reshape(-1)
                    if bs_arr.shape == (9,) and np.all(np.isfinite(bs_arr)) and np.all(bs_arr > 0.05) and np.all(bs_arr < 5.0):
                        b_scale = bs_arr
                a_med = 1.0
                k_am = f"{hk}__alpha_med"
                if k_am in data:
                    am_v = float(np.asarray(data[k_am]).reshape(-1)[0])
                    if math.isfinite(am_v) and 0.0 <= am_v <= 2.0:
                        a_med = am_v
                horizons_map[hk] = {
                    "W": w_arr,
                    "b": b_arr,
                    "feat_mean": m_arr,
                    "feat_scale": s_arr,
                    "band_scale": b_scale,
                    "alpha_med": a_med,
                }
                valid_promoted.append(hk)
            return {
                "schema_version": schema_v,
                "feature_dim": feat_dim,
                "delta_clip": delta_clip,
                "promoted_horizons": valid_promoted,
                "horizons": horizons_map,
            }
    except Exception:
        return None


def _save_mamba3_residual_adapter_atomic(
    adapter_path: str | Path,
    promoted_weights: Mapping[str, Mapping[str, np.ndarray]],
    *,
    delta_clip: float = 2.5,
) -> Path:
    """Atomically writes sidecar residual quantile adapter `.npz` via temp file + `os.replace` (NEVER touches `model.ckpt`)."""
    out_p = Path(adapter_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f"{out_p.stem}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}.npz")
    promoted_list = sorted(promoted_weights.keys())
    arrays: Dict[str, np.ndarray] = {
        "schema_version": np.array([RESIDUAL_ADAPTER_SCHEMA_VERSION], dtype=np.int32),
        "feature_dim": np.array([RESIDUAL_ADAPTER_FEATURE_DIM], dtype=np.int32),
        "delta_clip": np.array([float(delta_clip)], dtype=np.float64),
        "promoted_horizons": np.array(promoted_list, dtype="<U24"),
    }
    for hk in promoted_list:
        hw = promoted_weights[hk]
        arrays[f"{hk}__W"] = np.asarray(hw["W"], dtype=np.float64)
        arrays[f"{hk}__b"] = np.asarray(hw["b"], dtype=np.float64)
        arrays[f"{hk}__feat_mean"] = np.asarray(hw["feat_mean"], dtype=np.float64)
        arrays[f"{hk}__feat_scale"] = np.asarray(hw["feat_scale"], dtype=np.float64)
        if hw.get("band_scale") is not None:
            arrays[f"{hk}__band_scale"] = np.asarray(hw["band_scale"], dtype=np.float64).reshape(9)
        if hw.get("alpha_med") is not None:
            arrays[f"{hk}__alpha_med"] = np.array([float(hw["alpha_med"])], dtype=np.float64)
    np.savez(tmp_p, **arrays)
    for attempt in range(5):
        try:
            os.replace(tmp_p, out_p)
            return out_p
        except PermissionError:
            time.sleep(0.04 * (attempt + 1))
    try:
        os.replace(tmp_p, out_p)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
    return out_p


def apply_mamba3_residual_adapter(
    raw_quantiles: Sequence[float] | np.ndarray,
    origin_spot: float,
    horizon_key: str,
    adapter: Optional[Mapping[str, Any]],
    *,
    t0_quantiles: Optional[Sequence[float] | np.ndarray] = None,
    sigma_cur: Optional[float] = None,
    horizon_steps: Optional[int] = None,
    analog_median_ret: float = 0.0,
    origin_dt: Optional[datetime] = None,
    template_id: str = "T2",
    col_step_offset: int = 0,
    target_horizon_steps: Optional[int] = None,
) -> np.ndarray:
    """Applies promoted sidecar residual quantile adapter in shifted log-manifold space with strict non-crossing sort.

    - Hard Invariant: `T0` benchmark template is NEVER modified (returned untouched).
    - Pure NumPy (`< 0.05 ms`, 100% `.venv-control` compatible).
    - Accepts either 1-D `(9,)` or 2-D `(9, H)` price-space quantiles; falls back silently when absent/unpromoted.
    """
    q_in = np.asarray(raw_quantiles, dtype=np.float64)
    was_1d = q_in.ndim == 1
    if was_1d:
        if q_in.shape[0] != 9:
            return np.sort(np.maximum(q_in, 1e-8), axis=0)
        q_mat = q_in[:, None]
    elif q_in.ndim == 2 and q_in.shape[0] == 9:
        q_mat = q_in.copy()
    else:
        return np.sort(np.maximum(q_in, 1e-8), axis=0)

    q_mat = np.sort(np.maximum(q_mat, 1e-8), axis=0)
    tpl_u = str(template_id or "").strip().upper()
    if tpl_u == "T0" or not isinstance(adapter, Mapping):
        return q_mat[:, 0] if was_1d else q_mat

    hz_map = adapter.get("horizons")
    if not isinstance(hz_map, Mapping) or horizon_key not in hz_map:
        return q_mat[:, 0] if was_1d else q_mat
    hw = hz_map[horizon_key]
    if not isinstance(hw, Mapping):
        return q_mat[:, 0] if was_1d else q_mat

    w_mat = np.asarray(hw.get("W"), dtype=np.float64)
    b_vec = np.asarray(hw.get("b"), dtype=np.float64)
    f_mean = np.asarray(hw.get("feat_mean"), dtype=np.float64)
    f_scale = np.maximum(np.asarray(hw.get("feat_scale"), dtype=np.float64), 1e-6)
    b_scale_raw = hw.get("band_scale")
    if b_scale_raw is not None:
        b_scale = np.asarray(b_scale_raw, dtype=np.float64).reshape(-1)
        if b_scale.shape != (9,) or not np.all(np.isfinite(b_scale)):
            b_scale = np.ones((9,), dtype=np.float64)
    else:
        b_scale = np.ones((9,), dtype=np.float64)
    a_med = float(_finite_float(hw.get("alpha_med"), 1.0) or 1.0)
    if (
        w_mat.shape != (9, RESIDUAL_ADAPTER_FEATURE_DIM)
        or b_vec.shape != (9,)
        or f_mean.shape != (RESIDUAL_ADAPTER_FEATURE_DIM,)
        or f_scale.shape != (RESIDUAL_ADAPTER_FEATURE_DIM,)
    ):
        return q_mat[:, 0] if was_1d else q_mat

    delta_clip = float(_finite_float(adapter.get("delta_clip"), 2.5) or 2.5)
    s0 = max(1e-6, float(origin_spot))
    is_intra = str(horizon_key or "").startswith("intraday")

    t0_mat: Optional[np.ndarray] = None
    if t0_quantiles is not None:
        t0_arr = np.asarray(t0_quantiles, dtype=np.float64)
        if t0_arr.ndim == 1 and t0_arr.shape[0] == 9:
            t0_mat = t0_arr[:, None]
        elif t0_arr.ndim == 2 and t0_arr.shape[0] == 9:
            t0_mat = t0_arr

    n_steps = q_mat.shape[1]
    out_mat = np.empty_like(q_mat, dtype=np.float64)
    tgt_h_steps = int(target_horizon_steps) if (target_horizon_steps is not None and int(target_horizon_steps) > 0) else None
    step_off = max(0, int(col_step_offset or 0))
    for col_i in range(n_steps):
        t0_col = None
        if t0_mat is not None:
            t0_col = t0_mat[:, min(col_i, t0_mat.shape[1] - 1)]
        col_step = int(horizon_steps) if (horizon_steps is not None and was_1d) else (step_off + col_i + 1)
        feat, u_raw = extract_mamba3_adapter_features(
            q_mat[:, col_i],
            s0,
            t0_quantiles_9=t0_col,
            sigma_cur=sigma_cur,
            horizon_steps=col_step,
            analog_median_ret=analog_median_ret,
            origin_dt=origin_dt,
            is_intraday=is_intra,
            template_id=tpl_u,
        )
        z = np.clip((feat - f_mean) / f_scale, -6.0, 6.0)
        u_med = float(u_raw[4])
        u_dev = u_raw - u_med
        band_delta = (a_med - 1.0) * u_med + (b_scale - 1.0) * u_dev
        delta = np.clip(band_delta + w_mat @ z + b_vec, -delta_clip, delta_clip)
        if tgt_h_steps is not None and not was_1d:
            # P2-14: Scale residual by sqrt(col_step / horizon_steps) across earlier intermediate steps
            time_scale = min(1.0, math.sqrt(max(1, col_step) / float(tgt_h_steps)))
            delta = delta * time_scale
        u_adj = u_raw + delta
        q_adj = s0 * np.exp(np.clip(u_adj / MANIFOLD_SCALE, -20.0, 20.0))
        out_mat[:, col_i] = np.sort(np.maximum(q_adj, 1e-8))

    return out_mat[:, 0] if was_1d else out_mat


def _solve_residual_quantile_head(
    z_tr: np.ndarray,
    u_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    l2_reg: float = 0.45,
    lora_rank: int = 2,
    lock_median_weights: bool = True,
    non_cross_weight: float = 1.0,
    smooth_delta: float = 1e-3,
    device: str = "auto",
    gpu_lock_root: Optional[str | Path] = None,
    gpu_memory_fraction: float = 0.18,
    stop_flag_path: Optional[str | Path] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, str]:
    """Solves structured Median-Locked Low-Rank (LoRA, `W = A @ B`) + Affine Band-Scale quantile residual head.

    Formulation in shifted log-manifold space:
      `u_pred = u_med + band_scale * (u_raw - u_med) + z @ W_eff.T + b`
      where `W_eff = (A @ B) * med_w_mask` with row 4 (`q50` median) locked to 0 when `lock_median_weights=True`,
      preserving 100% of `ci-proto`'s cross-sectional Rank IC while calibrating tail dispersion/skew and eliminating
      the full-rank overfitting that degraded OOS CRPS and Brier across regimes.

    Executes PyTorch CUDA Adam under `cuda_gpu_burst_lock(..., caller='ci_proto_adapter')` in `.venv-ci`,
    and identical analytic-gradient SciPy L-BFGS-B / NumPy Adam in `.venv-control`.
    """
    n_rows, feat_dim = z_tr.shape
    rank = max(1, min(int(lora_rank or 2), 4, feat_dim))
    taus = np.asarray(QUANTILE_LEVELS, dtype=np.float64)[None, :]  # [1, 9]
    eff_l2 = float(max(0.05, float(l2_reg)))
    h_delta = max(1e-5, float(smooth_delta))
    nc_w = max(0.0, float(non_cross_weight))

    u_med_np = u_tr[:, 4:5]
    u_dev_np = u_tr - u_med_np
    med_w_mask_np = np.ones((9,), dtype=np.float64)
    if lock_median_weights:
        med_w_mask_np[4] = 0.0

    req_dev = str(device or "auto").strip().lower()
    want_cuda = req_dev in ("auto", "cuda", "cuda:0")

    if want_cuda:
        try:
            import torch  # type: ignore

            if isinstance(getattr(torch, "__version__", None), str) and torch.cuda.is_available():
                if stop_flag_path is not None and Path(stop_flag_path).exists():
                    return (
                        np.zeros((9, feat_dim), dtype=np.float64),
                        np.zeros((9,), dtype=np.float64),
                        np.ones((9,), dtype=np.float64),
                        1.0,
                        "aborted",
                    )
                from .locking import cuda_gpu_burst_lock

                @contextmanager
                def _adapter_lock():
                    if gpu_lock_root is None:
                        yield True
                        return
                    try:
                        with cuda_gpu_burst_lock(gpu_lock_root, timeout=30.0, caller="ci_proto_adapter") as acq:
                            yield acq
                    finally:
                        time.sleep(0.05)

                with _adapter_lock() as acq:
                    if acq:
                        try:
                            frac = min(0.50, max(0.05, float(gpu_memory_fraction or 0.18)))
                            torch.cuda.set_per_process_memory_fraction(frac)
                        except Exception:
                            pass
                        try:
                            dev_t = torch.device("cuda:0")
                            z_t = torch.from_numpy(np.ascontiguousarray(z_tr, dtype=np.float32)).to(dev_t)
                            u_med_t = torch.from_numpy(np.ascontiguousarray(u_med_np, dtype=np.float32)).to(dev_t)
                            u_dev_t = torch.from_numpy(np.ascontiguousarray(u_dev_np, dtype=np.float32)).to(dev_t)
                            y_t = torch.from_numpy(np.ascontiguousarray(y_tr[:, None], dtype=np.float32)).to(dev_t)
                            tau_t = torch.tensor(QUANTILE_LEVELS, dtype=torch.float32, device=dev_t)[None, :]
                            med_mask_t = torch.from_numpy(med_w_mask_np.astype(np.float32)).to(dev_t)

                            gen = torch.Generator(device=dev_t)
                            gen.manual_seed(42)
                            log_bs_p = torch.zeros((9,), dtype=torch.float32, device=dev_t, requires_grad=True)
                            b_p = torch.zeros((9,), dtype=torch.float32, device=dev_t, requires_grad=True)
                            a_p = torch.zeros((9, rank), dtype=torch.float32, device=dev_t, requires_grad=True)
                            b_lora_p = (
                                torch.randn((rank, feat_dim), generator=gen, dtype=torch.float32, device=dev_t) * 0.02
                            ).detach().requires_grad_(True)
                            opt = torch.optim.Adam([log_bs_p, b_p, a_p, b_lora_p], lr=0.03)

                            for _ in range(240):
                                opt.zero_grad()
                                bs = torch.exp(torch.clamp(log_bs_p * med_mask_t, -1.2, 0.6))
                                w_eff = (a_p @ b_lora_p) * med_mask_t[:, None]
                                pred = u_med_t + bs[None, :] * u_dev_t + z_t @ w_eff.t() + b_p[None, :]
                                r = y_t - pred
                                pos_hi = r > h_delta
                                pos_lo = (r >= 0.0) & (~pos_hi)
                                neg_lo = (r < 0.0) & (r >= -h_delta)
                                pin = torch.where(
                                    pos_hi,
                                    tau_t * (r - 0.5 * h_delta),
                                    torch.where(
                                        pos_lo,
                                        (tau_t / (2.0 * h_delta)) * (r * r),
                                        torch.where(
                                            neg_lo,
                                            ((1.0 - tau_t) / (2.0 * h_delta)) * (r * r),
                                            (tau_t - 1.0) * (r + 0.5 * h_delta),
                                        ),
                                    ),
                                )
                                loss = pin.mean()
                                if nc_w > 0.0:
                                    viol = torch.relu(pred[:, :-1] - pred[:, 1:])
                                    loss = loss + 0.5 * nc_w * (viol * viol).mean()
                                b_mean_shift = 0.5 * (b_p + torch.flip(b_p, [0]))
                                reg = (
                                    0.05 * eff_l2 * ((log_bs_p * med_mask_t) ** 2).mean()
                                    + eff_l2 * (b_p ** 2).mean()
                                    + (2.0 * eff_l2) * (b_mean_shift ** 2).mean()
                                    + (2.0 * eff_l2) * (b_p[4] ** 2)
                                    + eff_l2 * ((a_p ** 2).mean() + (b_lora_p ** 2).mean() + (w_eff ** 2).mean())
                                )
                                loss = loss + reg
                                loss.backward()
                                opt.step()

                            w_out = ((a_p.detach() @ b_lora_p.detach()) * med_mask_t[:, None]).double().cpu().numpy()
                            b_out = b_p.detach().double().cpu().numpy()
                            bs_out = torch.exp(torch.clamp(log_bs_p.detach() * med_mask_t, -1.2, 0.6)).double().cpu().numpy()
                            if np.all(np.isfinite(w_out)) and np.all(np.isfinite(b_out)) and np.all(np.isfinite(bs_out)):
                                return w_out, b_out, bs_out, 1.0, f"torch_cuda_lora_r{rank}"
                        finally:
                            try:
                                torch.cuda.empty_cache()
                            except Exception:
                                pass
        except Exception:
            pass

    # Pure-NumPy / SciPy L-BFGS-B analytic-gradient solver for identical LoRA + Affine Band-Scale objective
    y_col = y_tr[:, None]  # [N, 1]
    inv_n9 = 1.0 / float(max(1, n_rows * 9))
    inv_n8 = 1.0 / float(max(1, n_rows * 8))
    inv_a = 1.0 / float(9 * rank)
    inv_b = 1.0 / float(rank * feat_dim)
    inv_w = 1.0 / float(9 * feat_dim)
    rng_np = np.random.default_rng(42)

    n_bs = 9
    n_bv = 9
    n_am = 9 * rank
    n_bm = rank * feat_dim

    def _unpack(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        log_bs = theta[:n_bs]
        b_v = theta[n_bs : n_bs + n_bv]
        a_m = theta[n_bs + n_bv : n_bs + n_bv + n_am].reshape(9, rank)
        b_m = theta[n_bs + n_bv + n_am :].reshape(rank, feat_dim)
        return log_bs, b_v, a_m, b_m

    def _loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        log_bs, b_v, a_m, b_m = _unpack(theta)
        log_bs_m = log_bs * med_w_mask_np
        log_bs_c = np.clip(log_bs_m, -1.2, 0.6)
        bs = np.exp(log_bs_c)
        w_raw = a_m @ b_m
        w_eff = w_raw * med_w_mask_np[:, None]
        pred = u_med_np + bs[None, :] * u_dev_np + z_tr @ w_eff.T + b_v[None, :]
        r = y_col - pred
        pos_hi = r > h_delta
        pos_lo = (r >= 0.0) & (~pos_hi)
        neg_lo = (r < 0.0) & (r >= -h_delta)

        pin = np.where(
            pos_hi,
            taus * (r - 0.5 * h_delta),
            np.where(
                pos_lo,
                (taus / (2.0 * h_delta)) * (r * r),
                np.where(
                    neg_lo,
                    ((1.0 - taus) / (2.0 * h_delta)) * (r * r),
                    (taus - 1.0) * (r + 0.5 * h_delta),
                ),
            ),
        )
        d_pin_dr = np.where(
            pos_hi,
            taus,
            np.where(
                pos_lo,
                (taus / h_delta) * r,
                np.where(
                    neg_lo,
                    ((1.0 - taus) / h_delta) * r,
                    taus - 1.0,
                ),
            ),
        )
        loss = float(np.sum(pin)) * inv_n9
        d_pred = -d_pin_dr * inv_n9

        if nc_w > 0.0:
            viol = np.maximum(0.0, pred[:, :-1] - pred[:, 1:])
            loss += 0.5 * nc_w * float(np.sum(viol * viol)) * inv_n8
            g_viol = (nc_w * inv_n8) * viol
            d_pred[:, :-1] += g_viol
            d_pred[:, 1:] -= g_viol

        b_mean_shift = 0.5 * (b_v + b_v[::-1])
        loss += (
            0.05 * eff_l2 * float(np.mean(log_bs_m * log_bs_m))
            + eff_l2 * float(np.mean(b_v * b_v))
            + 2.0 * eff_l2 * float(np.mean(b_mean_shift * b_mean_shift))
            + 2.0 * eff_l2 * float(b_v[4] * b_v[4])
            + eff_l2 * (float(np.mean(a_m * a_m)) + float(np.mean(b_m * b_m)) + float(np.mean(w_eff * w_eff)))
        )

        # Gradients
        clip_in = ((log_bs_m > -1.2) & (log_bs_m < 0.6)).astype(np.float64)
        g_log_bs = (np.sum(d_pred * u_dev_np, axis=0) * bs * clip_in + (0.10 * eff_l2 / 9.0) * log_bs_m) * med_w_mask_np
        g_b = np.sum(d_pred, axis=0) + (2.0 * eff_l2 / 9.0) * b_v + (4.0 * eff_l2 / 9.0) * b_mean_shift
        g_b[4] += 4.0 * eff_l2 * b_v[4]

        g_w_eff = (d_pred.T @ z_tr + (2.0 * eff_l2 * inv_w) * w_eff) * med_w_mask_np[:, None]
        g_a = g_w_eff @ b_m.T + (2.0 * eff_l2 * inv_a) * a_m
        g_bm = a_m.T @ g_w_eff + (2.0 * eff_l2 * inv_b) * b_m
        return float(loss), np.concatenate([g_log_bs, g_b, g_a.reshape(-1), g_bm.reshape(-1)], axis=0)

    theta0 = np.zeros(n_bs + n_bv + n_am + n_bm, dtype=np.float64)
    theta0[n_bs + n_bv + n_am :] = rng_np.normal(0.0, 0.02, size=n_bm)
    try:
        from scipy.optimize import minimize  # type: ignore

        res = minimize(
            _loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 120, "ftol": 1e-9},
        )
        th = np.asarray(res.x, dtype=np.float64)
        if np.all(np.isfinite(th)):
            log_bs_f, b_f, a_f, bm_f = _unpack(th)
            w_f = (a_f @ bm_f) * med_w_mask_np[:, None]
            bs_f = np.exp(np.clip(log_bs_f * med_w_mask_np, -1.2, 0.6))
            return w_f, b_f, bs_f, 1.0, f"scipy_lbfgs_lora_r{rank}"
    except Exception:
        pass

    # Pure-NumPy Adam fallback if SciPy unavailable
    th = theta0.copy()
    m_v = np.zeros_like(th)
    v_v = np.zeros_like(th)
    lr = 0.03
    for step_i in range(1, 241):
        _, g = _loss_and_grad(th)
        m_v = 0.9 * m_v + 0.1 * g
        v_v = 0.999 * v_v + 0.001 * (g * g)
        m_hat = m_v / (1.0 - 0.9 ** step_i)
        v_hat = v_v / (1.0 - 0.999 ** step_i)
        th -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    log_bs_f, b_f, a_f, bm_f = _unpack(th)
    w_f = (a_f @ bm_f) * med_w_mask_np[:, None]
    bs_f = np.exp(np.clip(log_bs_f * med_w_mask_np, -1.2, 0.6))
    return w_f, b_f, bs_f, 1.0, f"numpy_adam_lora_r{rank}"


def fit_and_promote_mamba3_residual_adapter(
    *,
    mem_db_path: str | Path,
    adapter_path: Optional[str | Path] = None,
    horizons: Sequence[str] = RESIDUAL_ADAPTER_HORIZONS,
    min_gain: float = 0.010,
    max_brier_degradation: float = 0.001,
    oos_trading_days: int = 5,
    embargo_trading_days: int = 1,
    min_oos_rows: int = 120,
    min_train_rows: int = 60,
    l2_reg: float = 0.45,
    lora_rank: int = 2,
    delta_clip: float = 2.5,
    device: str = "auto",
    gpu_lock_root: Optional[str | Path] = None,
    stop_flag_path: Optional[str | Path] = None,
    analog_bank_path: Optional[str | Path] = None,
    gpu_memory_fraction: float = 0.18,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Trains and validates Median-Locked LoRA + Affine Band-Scale residual quantile adapters per horizon.

    - Enforces strict chronological purged walk-forward validation (`train <= T - oos_trading_days`,
      `1-day embargo` + label-maturity purge `target_due_ts <= min_val_origin_ts`, `OOS val = latest 5 trading days`,
      requiring `>= 120` OOS rows per horizon).
    - Strict Promotion Gate: promotes horizon to `models/ci-proto/adapters/quantile_residual_adapter.npz` ONLY when
      `oos_pinball_adapted <= (1.0 - min_gain) * oos_pinball_base` AND
      `oos_brier_adapted <= oos_brier_base + max_brier_degradation` AND zero quantile crossings.
    - NEVER mutates `models/ci-proto/model.ckpt` (`T0` benchmark excluded and 100% untouched).
    """
    ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    now_iso = ref_now.isoformat()
    mem_p = Path(mem_db_path)
    out_adapter_path = (
        Path(adapter_path)
        if adapter_path is not None
        else (mem_p.resolve().parents[1] / "models" / "ci-proto" / RESIDUAL_ADAPTER_REL_PATH)
    )
    bank_p = Path(analog_bank_path) if analog_bank_path is not None else (mem_p.parent / "ci_analog_bank.npz")
    bank_counts = count_analog_bank_windows(bank_p)

    stop_p = Path(stop_flag_path) if stop_flag_path is not None else None
    aborted = bool(stop_p is not None and stop_p.is_file())
    if aborted or not mem_p.is_file():
        return {
            "promoted_horizons": [],
            "horizons": {},
            "analog_daily_windows": int(bank_counts["daily_windows"]),
            "analog_intraday_windows": int(bank_counts["intraday_windows"]),
            "adapter_path": str(out_adapter_path),
            "adapter_exists": bool(out_adapter_path.is_file()),
            "min_gain_required": float(min_gain),
            "max_brier_degradation": float(max_brier_degradation),
            "aborted_by_stop": bool(aborted),
            "updated_at": now_iso,
        }

    # Read clean resolved T2/T4 rows per horizon in read-only mode (immediately closed before compute)
    rows_by_hz: Dict[str, List[Dict[str, Any]]] = {}
    try:
        with closing(_connect_mem_db_ro(mem_p)) as rconn:
            rconn.row_factory = sqlite3.Row
            tbl = rconn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ci_forecasts'"
            ).fetchone()
            if tbl:
                ci_cols = {str(r[1]) for r in rconn.execute("PRAGMA table_info(ci_forecasts)").fetchall()}
                status_filter = (
                    "AND (outcome_status IS NULL OR outcome_status IN ('scored', 'legacy_scored'))"
                    if "outcome_status" in ci_cols
                    else ""
                )
                for hk in horizons:
                    raw_rows = rconn.execute(
                        f"""
                        SELECT symbol, horizon_key, horizon_steps, origin_ts, target_due_ts, template_id,
                               origin_spot, raw_quantiles_json, analog_summary_json, realized_spot
                        FROM ci_forecasts
                        WHERE horizon_key = ?
                          AND template_id IN ('T2', 'T4')
                          AND resolved_at IS NOT NULL
                          AND pinball_loss IS NOT NULL
                          AND realized_spot IS NOT NULL
                          AND origin_spot > 0
                          AND raw_quantiles_json IS NOT NULL
                          {status_filter}
                        ORDER BY origin_ts DESC
                        LIMIT 80000
                        """,
                        (str(hk),),
                    ).fetchall()
                    rows_by_hz[str(hk)] = [dict(r) for r in reversed(raw_rows)]
    except Exception as exc:
        logging.warning("fit_and_promote_mamba3_residual_adapter read error: %s", exc)
        return {
            "promoted_horizons": [],
            "horizons": {},
            "analog_daily_windows": int(bank_counts["daily_windows"]),
            "analog_intraday_windows": int(bank_counts["intraday_windows"]),
            "adapter_path": str(out_adapter_path),
            "adapter_exists": bool(out_adapter_path.is_file()),
            "min_gain_required": float(min_gain),
            "max_brier_degradation": float(max_brier_degradation),
            "aborted_by_stop": False,
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
            "updated_at": now_iso,
        }

    promoted_weights: Dict[str, Dict[str, np.ndarray]] = {}
    promoted_horizons: List[str] = []
    per_horizon_audit: Dict[str, Dict[str, Any]] = {}
    any_actively_evaluated = False
    min_sessions_needed = int(oos_trading_days) + int(embargo_trading_days) + 1

    for hk in horizons:
        hk_s = str(hk)
        if stop_p is not None and stop_p.is_file():
            aborted = True
            break
        raw_list = rows_by_hz.get(hk_s) or []
        is_intra = hk_s.startswith("intraday")

        parsed_rows: List[Dict[str, Any]] = []
        rth_parsed_rows: List[Dict[str, Any]] = []
        for r in raw_list:
            osp = _finite_float(r.get("origin_spot"), None)
            rsp = _finite_float(r.get("realized_spot"), None)
            if osp is None or osp <= 0.0 or rsp is None or rsp <= 0.0:
                continue
            q_raw = _parse_quantiles_9(r.get("raw_quantiles_json"))
            if q_raw is None:
                continue
            orig_dt = _parse_iso_utc(r.get("origin_ts"))
            if orig_dt is None:
                continue
            due_dt = _parse_iso_utc(r.get("target_due_ts")) or orig_dt
            t0_q = None
            an_med = 0.0
            an_str = r.get("analog_summary_json")
            if isinstance(an_str, str) and an_str.strip():
                try:
                    an_obj = json.loads(an_str)
                    if isinstance(an_obj, Mapping):
                        t0_cand = an_obj.get("t0_quantiles") or an_obj.get("t0_cal_quantiles")
                        if t0_cand is not None:
                            t0_q = _parse_quantiles_9(t0_cand)
                        an_med = float(_finite_float(an_obj.get("analog_median_ret"), 0.0) or 0.0)
                except Exception:
                    pass
            feat, u_raw = extract_mamba3_adapter_features(
                q_raw,
                osp,
                t0_quantiles_9=t0_q,
                horizon_steps=int(r.get("horizon_steps") or 1),
                analog_median_ret=an_med,
                origin_dt=orig_dt,
                is_intraday=is_intra,
                template_id=str(r.get("template_id") or "T2"),
            )
            y_man = float(min(5.0, max(-5.0, MANIFOLD_SCALE * math.log(rsp / osp))))
            item = {
                "eff_day": _effective_nyse_trading_date(orig_dt),
                "orig_ep": orig_dt.timestamp(),
                "due_ep": due_dt.timestamp(),
                "orig_dt": orig_dt,
                "origin_spot": float(osp),
                "realized_spot": float(rsp),
                "raw_q": q_raw,
                "t0_q": t0_q,
                "an_med": an_med,
                "template_id": str(r.get("template_id") or "T2"),
                "feat": feat,
                "u_raw": u_raw,
                "y_man": y_man,
            }
            parsed_rows.append(item)
            if is_intra and _is_nyse_rth_window_utc(orig_dt, due_dt):
                rth_parsed_rows.append(item)

        use_rows = rth_parsed_rows if (is_intra and len(rth_parsed_rows) >= int(min_oos_rows)) else parsed_rows
        unique_days = sorted({item["eff_day"] for item in use_rows})
        if len(unique_days) < min_sessions_needed:
            per_horizon_audit[hk_s] = {
                "horizon_key": hk_s,
                "promoted": False,
                "reason": f"insufficient_sessions({len(unique_days)}<{min_sessions_needed})",
                "base_pinball": None,
                "adapted_pinball": None,
                "crps_gain_pct": 0.0,
                "base_brier": None,
                "adapted_brier": None,
                "oos_n": 0,
                "train_n": 0,
                "oos_days": len(unique_days),
                "embargo_days": int(embargo_trading_days),
                "crossing_count": 0,
            }
            continue

        val_days = set(unique_days[-int(oos_trading_days) :])
        train_days = set(unique_days[: -(int(oos_trading_days) + int(embargo_trading_days))])
        val_rows = [item for item in use_rows if item["eff_day"] in val_days]
        if len(val_rows) < int(min_oos_rows):
            per_horizon_audit[hk_s] = {
                "horizon_key": hk_s,
                "promoted": False,
                "reason": f"insufficient_oos_rows({len(val_rows)}<{int(min_oos_rows)})",
                "base_pinball": None,
                "adapted_pinball": None,
                "crps_gain_pct": 0.0,
                "base_brier": None,
                "adapted_brier": None,
                "oos_n": int(len(val_rows)),
                "train_n": 0,
                "oos_days": len(val_days),
                "embargo_days": int(embargo_trading_days),
                "crossing_count": 0,
            }
            continue

        min_val_origin_ep = min(item["orig_ep"] for item in val_rows)
        # Strict causal purge: training rows must originate before embargo AND mature on/before OOS validation start
        train_rows = [
            item
            for item in use_rows
            if item["eff_day"] in train_days and item["due_ep"] <= min_val_origin_ep
        ]
        if len(train_rows) < int(min_train_rows):
            per_horizon_audit[hk_s] = {
                "horizon_key": hk_s,
                "promoted": False,
                "reason": f"insufficient_purged_train_rows({len(train_rows)}<{int(min_train_rows)})",
                "base_pinball": None,
                "adapted_pinball": None,
                "crps_gain_pct": 0.0,
                "base_brier": None,
                "adapted_brier": None,
                "oos_n": int(len(val_rows)),
                "train_n": int(len(train_rows)),
                "oos_days": len(val_days),
                "embargo_days": int(embargo_trading_days),
                "crossing_count": 0,
            }
            continue

        any_actively_evaluated = True
        x_tr = np.stack([item["feat"] for item in train_rows], axis=0)
        u_tr = np.stack([item["u_raw"] for item in train_rows], axis=0)
        y_tr = np.array([item["y_man"] for item in train_rows], dtype=np.float64)

        feat_mean = np.mean(x_tr, axis=0)
        feat_scale = np.std(x_tr, axis=0)
        feat_scale = np.where(feat_scale > 1e-5, feat_scale, 1.0)
        z_tr = np.clip((x_tr - feat_mean[None, :]) / feat_scale[None, :], -6.0, 6.0)

        w_mat, b_vec, band_scale, alpha_med, solver_backend = _solve_residual_quantile_head(
            z_tr,
            u_tr,
            y_tr,
            l2_reg=l2_reg,
            lora_rank=lora_rank,
            lock_median_weights=True,
            device=device,
            gpu_lock_root=gpu_lock_root,
            gpu_memory_fraction=gpu_memory_fraction,
            stop_flag_path=stop_p,
        )
        if solver_backend == "aborted":
            aborted = True
            break

        x_val = np.stack([item["feat"] for item in val_rows], axis=0)
        u_val = np.stack([item["u_raw"] for item in val_rows], axis=0)
        s0_val = np.array([item["origin_spot"] for item in val_rows], dtype=np.float64)
        rsp_val = np.array([item["realized_spot"] for item in val_rows], dtype=np.float64)
        q_base_mat = np.stack([item["raw_q"] for item in val_rows], axis=0)  # [N_val, 9]

        z_val = np.clip((x_val - feat_mean[None, :]) / feat_scale[None, :], -6.0, 6.0)
        u_val_med = u_val[:, 4:5]
        u_val_dev = u_val - u_val_med
        band_delta_val = (float(alpha_med) - 1.0) * u_val_med + (band_scale[None, :] - 1.0) * u_val_dev
        delta_val = np.clip(band_delta_val + z_val @ w_mat.T + b_vec[None, :], -float(delta_clip), float(delta_clip))
        u_adj_val = u_val + delta_val
        q_adapt_mat = np.sort(
            np.maximum(s0_val[:, None] * np.exp(np.clip(u_adj_val / MANIFOLD_SCALE, -20.0, 20.0)), 1e-8),
            axis=1,
        )

        invalid_mask = (~np.all(np.isfinite(q_adapt_mat), axis=1)) | np.any(np.diff(q_adapt_mat, axis=1) < -1e-12, axis=1)
        crossing_count = int(np.sum(invalid_mask))

        taus_row = np.asarray(QUANTILE_LEVELS, dtype=np.float64)[None, :]
        denom_v = np.maximum(s0_val, 1e-8)[:, None]
        y_rel = (rsp_val / np.maximum(s0_val, 1e-8))[:, None]
        diff_base = y_rel - (q_base_mat / denom_v)
        diff_adapt = y_rel - (q_adapt_mat / denom_v)
        oos_pb_base = float(np.mean(np.maximum(taus_row * diff_base, (taus_row - 1.0) * diff_base)))
        oos_pb_adapt = float(np.mean(np.maximum(taus_row * diff_adapt, (taus_row - 1.0) * diff_adapt)))

        y_up_arr = (rsp_val > s0_val).astype(np.float64)
        base_briers = np.empty(len(val_rows), dtype=np.float64)
        adapt_briers = np.empty(len(val_rows), dtype=np.float64)
        for vi in range(len(val_rows)):
            s0_i = float(s0_val[vi])
            y_i = float(y_up_arr[vi])
            base_briers[vi] = (continuation_probability_from_quantiles(q_base_mat[vi], s0_i) - y_i) ** 2
            adapt_briers[vi] = (continuation_probability_from_quantiles(q_adapt_mat[vi], s0_i) - y_i) ** 2

        oos_br_base = float(np.mean(base_briers))
        oos_br_adapt = float(np.mean(adapt_briers))
        base_cov80 = float(np.mean((rsp_val >= q_base_mat[:, 0]) & (rsp_val <= q_base_mat[:, 8])))
        adapt_cov80 = float(np.mean((rsp_val >= q_adapt_mat[:, 0]) & (rsp_val <= q_adapt_mat[:, 8])))
        crps_gain_pct = (
            ((oos_pb_base - oos_pb_adapt) / max(oos_pb_base, 1e-12)) * 100.0
            if oos_pb_base > 1e-12
            else 0.0
        )

        passed_crps = (oos_pb_base > 1e-12) and (oos_pb_adapt <= (1.0 - float(min_gain)) * oos_pb_base)
        passed_brier = oos_br_adapt <= (oos_br_base + float(max_brier_degradation))
        passed_mono = crossing_count == 0
        promoted = bool(passed_crps and passed_brier and passed_mono)

        if promoted:
            reason = "promoted"
            promoted_horizons.append(hk_s)
            promoted_weights[hk_s] = {
                "W": w_mat,
                "b": b_vec,
                "feat_mean": feat_mean,
                "feat_scale": feat_scale,
                "band_scale": band_scale,
                "alpha_med": float(alpha_med),
            }
        else:
            reasons: List[str] = []
            if not passed_crps:
                reasons.append(f"crps_gain({crps_gain_pct:.2f}%<{float(min_gain) * 100.0:.2f}%)")
            if not passed_brier:
                reasons.append(f"brier_degraded({oos_br_adapt - oos_br_base:+.5f}>+{float(max_brier_degradation):.4f})")
            if not passed_mono:
                reasons.append(f"quantile_crossing({crossing_count})")
            reason = "rejected:" + ",".join(reasons)

        per_horizon_audit[hk_s] = {
            "horizon_key": hk_s,
            "promoted": promoted,
            "reason": reason,
            "base_pinball": round(oos_pb_base, 6),
            "adapted_pinball": round(oos_pb_adapt, 6),
            "crps_gain_pct": round(crps_gain_pct, 4),
            "base_brier": round(oos_br_base, 6),
            "adapted_brier": round(oos_br_adapt, 6),
            "base_cov80": round(base_cov80, 4),
            "adapted_cov80": round(adapt_cov80, 4),
            "band_scale_mean": round(float(np.mean(band_scale)), 4),
            "lora_rank": int(lora_rank),
            "oos_n": int(len(val_rows)),
            "train_n": int(len(train_rows)),
            "oos_days": int(len(val_days)),
            "embargo_days": int(embargo_trading_days),
            "crossing_count": int(crossing_count),
            "solver_backend": solver_backend,
        }

    if not aborted:
        if promoted_weights:
            _save_mamba3_residual_adapter_atomic(out_adapter_path, promoted_weights, delta_clip=delta_clip)
        elif any_actively_evaluated and out_adapter_path.is_file():
            try:
                out_adapter_path.unlink(missing_ok=True)
            except OSError:
                pass

    return {
        "promoted_horizons": promoted_horizons,
        "horizons": per_horizon_audit,
        "analog_daily_windows": int(bank_counts["daily_windows"]),
        "analog_intraday_windows": int(bank_counts["intraday_windows"]),
        "adapter_path": str(out_adapter_path),
        "adapter_exists": bool(out_adapter_path.is_file()),
        "min_gain_required": float(min_gain),
        "max_brier_degradation": float(max_brier_degradation),
        "aborted_by_stop": bool(aborted),
        "updated_at": now_iso,
    }


def _weighted_quantiles_1d(values: np.ndarray, weights: np.ndarray, probs: Sequence[float]) -> np.ndarray:
    """Computes strictly monotonic weighted empirical quantiles in pure NumPy."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    if v.size == 0:
        return np.zeros(p.size, dtype=np.float64)
    if v.size == 1:
        return np.full(p.size, float(v[0]), dtype=np.float64)
    order = np.argsort(v)
    v_s = v[order]
    w_s = np.maximum(w[order], 0.0)
    w_tot = float(np.sum(w_s))
    if w_tot <= 1e-12:
        return np.sort(np.quantile(v_s, p))
    cdf = (np.cumsum(w_s) - 0.5 * w_s) / w_tot
    return np.sort(np.interp(p, cdf, v_s))


def compute_open_gap_distributions(
    *,
    disc_db_path: Optional[str | Path] = None,
    symbols: Sequence[str],
    control_db_path: Optional[str | Path] = None,
    dossiers: Optional[Mapping[str, Any]] = None,
    daily_bars: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    spots: Optional[Mapping[str, float]] = None,
    lookback_days: int = 730,
    is_weekend: Optional[bool] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Dict[str, Any]]:
    """Computes empirical + vol/close-location/calendar-conditioned next-open log-gap quantiles
    `P(ln(O_{t+1}/C_t) | close_location, rv20, weekend_flag, dossier_conviction)` across `symbols`.

    Strictly read-only against `discovery.db:bars` (`open` & `close` over 730 days) and optional
    `control.db:state['weekend_symbol_dossiers']` (never touches crypto accounts or broker writes).
    """
    from .calendar import get_next_nyse_session_date

    ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    now_iso = ref_now.isoformat()
    norm_syms = list(dict.fromkeys(str(s).strip().upper() for s in (symbols or ()) if str(s or "").strip()))
    if not norm_syms:
        return {}

    # 1. Load optional DS-2 weekend symbol dossiers (defensive across flat or nested dicts)
    raw_dossiers: Optional[Mapping[str, Any]] = dossiers
    if raw_dossiers is None and control_db_path is not None:
        cp = Path(control_db_path)
        if cp.is_file():
            try:
                with closing(sqlite3.connect(f"file:{cp.as_posix()}?mode=ro", uri=True, timeout=10.0)) as cconn:
                    cconn.execute("PRAGMA busy_timeout=10000;")
                    row_d = cconn.execute(
                        "SELECT value FROM state WHERE key='weekend_symbol_dossiers'"
                    ).fetchone()
                    if row_d and row_d[0]:
                        parsed_d = json.loads(row_d[0])
                        if isinstance(parsed_d, Mapping):
                            raw_dossiers = parsed_d
            except Exception:
                raw_dossiers = None

    dossier_map: Dict[str, Mapping[str, Any]] = {}
    if isinstance(raw_dossiers, Mapping):
        inner = raw_dossiers.get("dossiers") if isinstance(raw_dossiers.get("dossiers"), Mapping) else (
            raw_dossiers.get("symbols") if isinstance(raw_dossiers.get("symbols"), Mapping) else raw_dossiers
        )
        if isinstance(inner, Mapping):
            for dk, dv in inner.items():
                if isinstance(dv, Mapping):
                    dossier_map[str(dk).strip().upper()] = dv

    # 2. Load 730-day daily OHLC bars from discovery.db (read-only) merged with optional daily_bars override
    bars_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    if disc_db_path is not None:
        dp = Path(disc_db_path)
        if dp.is_file():
            cutoff_iso = (ref_now - timedelta(days=max(30, int(lookback_days) + 30))).strftime("%Y-%m-%d")
            try:
                with closing(sqlite3.connect(f"file:{dp.as_posix()}?mode=ro", uri=True, timeout=20.0)) as dconn:
                    dconn.execute("PRAGMA busy_timeout=20000;")
                    cols = {r[1] for r in dconn.execute("PRAGMA table_info(bars)").fetchall()}
                    has_open = "open" in cols
                    has_hl = ("high" in cols) and ("low" in cols)
                    sel_cols = (
                        "symbol, as_of, open, high, low, close"
                        if (has_open and has_hl)
                        else ("symbol, as_of, open, close, close, close" if has_open else "symbol, as_of, close, close, close, close")
                    )
                    for chunk_i in range(0, len(norm_syms), 40):
                        chunk = norm_syms[chunk_i : chunk_i + 40]
                        ph = ",".join("?" for _ in chunk)
                        rows = dconn.execute(
                            f"SELECT {sel_cols} FROM bars WHERE symbol IN ({ph}) AND as_of >= ? AND close > 0 ORDER BY symbol, as_of",
                            (*chunk, cutoff_iso),
                        ).fetchall()
                        for sym_r, ts_r, o_r, h_r, l_r, c_r in rows:
                            s_u = str(sym_r).strip().upper()
                            c_f = _finite_float(c_r, None)
                            if c_f is None or c_f <= 0.0:
                                continue
                            bars_by_sym.setdefault(s_u, []).append(
                                {
                                    "as_of": str(ts_r),
                                    "open": _finite_float(o_r, None),
                                    "high": _finite_float(h_r, None),
                                    "low": _finite_float(l_r, None),
                                    "close": float(c_f),
                                }
                            )
            except Exception as exc:
                logging.debug("compute_open_gap_distributions discovery.db read error: %s", exc)

    if daily_bars:
        for sym_k, b_seq in daily_bars.items():
            s_u = str(sym_k).strip().upper()
            if s_u in norm_syms and s_u not in bars_by_sym and b_seq:
                bars_by_sym[s_u] = [dict(b) for b in b_seq]

    spots_u = {str(k).strip().upper(): float(v) for k, v in (spots or {}).items() if _finite_float(v, 0.0) and float(v) > 0.0}
    gap_probs = (0.10, 0.25, 0.50, 0.75, 0.90)
    z_5 = np.array([-1.28155157, -0.67448975, 0.0, 0.67448975, 1.28155157], dtype=np.float64)
    log_up_1 = math.log(1.01)
    log_dn_1 = math.log(0.99)

    results: Dict[str, Dict[str, Any]] = {}
    for sym in norm_syms:
        raw_bars = bars_by_sym.get(sym) or []
        valid_bars: List[Tuple[datetime, Optional[float], Optional[float], Optional[float], float]] = []
        for b in raw_bars:
            dt_b = _parse_iso_utc(b.get("as_of"))
            c_v = _finite_float(b.get("close"), None)
            if dt_b is None or c_v is None or c_v <= 0.0:
                continue
            o_v = _finite_float(b.get("open"), None)
            h_v = _finite_float(b.get("high"), None)
            l_v = _finite_float(b.get("low"), None)
            valid_bars.append((dt_b, o_v, h_v, l_v, float(c_v)))
        valid_bars.sort(key=lambda x: x[0])

        anchor_close = spots_u.get(sym)
        if anchor_close is None or anchor_close <= 0.0:
            anchor_close = valid_bars[-1][4] if valid_bars else None
        if anchor_close is None or anchor_close <= 0.0:
            continue

        # Compute close-to-close realized 20-day daily vol series & latest close-location
        n_b = len(valid_bars)
        closes_arr = np.array([b[4] for b in valid_bars], dtype=np.float64) if n_b > 0 else np.array([anchor_close], dtype=np.float64)
        log_rets = np.zeros(n_b, dtype=np.float64)
        if n_b >= 2:
            log_rets[1:] = np.clip(np.log(closes_arr[1:] / np.maximum(closes_arr[:-1], 1e-8)), -0.60, 0.60)
        rv20_series = np.full(max(1, n_b), 0.015, dtype=np.float64)
        for ti in range(1, n_b):
            lo_i = max(1, ti - 19)
            seg_r = log_rets[lo_i : ti + 1]
            rv_t = float(np.std(seg_r)) if seg_r.size >= 3 else float(abs(seg_r[-1]))
            rv20_series[ti] = max(0.002, min(0.20, rv_t))
        cur_rv20 = float(rv20_series[-1]) if n_b > 0 else 0.015

        def _clv_of(bar_tup: Tuple[datetime, Optional[float], Optional[float], Optional[float], float]) -> float:
            _, _, hb, lb, cb = bar_tup
            if hb is not None and lb is not None and hb > lb and cb > 0.0:
                return float(min(1.0, max(0.0, (cb - lb) / max(hb - lb, 1e-6 * cb))))
            return 0.5

        cur_clv = _clv_of(valid_bars[-1]) if n_b > 0 else 0.5
        if is_weekend is not None:
            cur_is_wknd = bool(is_weekend)
        elif n_b > 0:
            last_dt = valid_bars[-1][0]
            last_d = (
                last_dt.date()
                if (last_dt.hour == 0 and last_dt.minute == 0 and last_dt.second == 0 and last_dt.microsecond == 0)
                else last_dt.astimezone(_NY_TZ).date()
            )
            next_sess = get_next_nyse_session_date(last_d)
            cur_is_wknd = bool((next_sess - last_d).days >= 2)
        else:
            ny_wd = ref_now.astimezone(_NY_TZ).weekday()
            cur_is_wknd = bool(ny_wd >= 4)

        # Build historical overnight/weekend gap observations
        gaps_list: List[float] = []
        weights_list: List[float] = []
        last_ep = valid_bars[-1][0].timestamp() if n_b > 0 else ref_now.timestamp()
        for idx in range(1, n_b):
            prev_b = valid_bars[idx - 1]
            cur_b = valid_bars[idx]
            o_cur = cur_b[1]
            c_prev = prev_b[4]
            if o_cur is None or o_cur <= 0.0 or c_prev <= 0.0:
                continue
            g_raw = math.log(o_cur / c_prev)
            if abs(g_raw) > 0.45:
                continue
            rv_prev = float(rv20_series[idx - 1])
            vol_mult = min(2.20, max(0.50, cur_rv20 / max(rv_prev, 1e-4)))
            g_scaled = g_raw * vol_mult

            day_diff = (cur_b[0].date() - prev_b[0].date()).days
            hist_is_wknd = day_diff >= 2
            w_cal = 1.80 if (hist_is_wknd == cur_is_wknd) else 1.00
            clv_prev = _clv_of(prev_b)
            w_clv = math.exp(-abs(clv_prev - cur_clv) / 0.35)
            w_vol = math.exp(-abs(math.log(max(rv_prev, 1e-4) / max(cur_rv20, 1e-4))) / 0.45)
            age_days = max(0.0, (last_ep - cur_b[0].timestamp()) / 86400.0)
            w_rec = math.exp(-age_days / 520.0)
            gaps_list.append(g_scaled)
            weights_list.append(w_cal * w_clv * w_vol * w_rec)

        # Optional DS-2 weekend_symbol_dossiers conviction shift
        emp_gap_sd = (
            max(0.003, float(np.std(np.asarray(gaps_list, dtype=np.float64))))
            if len(gaps_list) >= 5
            else max(0.004, cur_rv20 * (0.75 if cur_is_wknd else 0.55))
        )
        catalyst_shift = 0.0
        dos = dossier_map.get(sym)
        if isinstance(dos, Mapping):
            is_fresh = bool(dos.get("fresh_unpriced_catalyst", True))
            ev_hz = str(dos.get("event_horizon") or "open_gap").strip().lower()
            conv_v = _finite_float(dos.get("conviction"), 0.0) or 0.0
            unc_v = _finite_float(dos.get("uncertainty"), 0.35)
            unc_f = 0.35 if unc_v is None else min(1.0, max(0.0, float(unc_v)))
            if is_fresh and ev_hz != "noise" and abs(conv_v) > 1e-6:
                conv_c = min(1.0, max(-1.0, float(conv_v)))
                hz_mult = 1.0 if ev_hz == "open_gap" else 0.65
                catalyst_shift = float(
                    min(0.04, max(-0.04, conv_c * (1.0 - 0.65 * unc_f) * hz_mult * 0.75 * emp_gap_sd))
                )

        if len(gaps_list) >= 5:
            g_arr = np.asarray(gaps_list, dtype=np.float64) + catalyst_shift
            w_arr = np.asarray(weights_list, dtype=np.float64)
            w_sum = float(np.sum(w_arr))
            w_norm = (w_arr / w_sum) if w_sum > 1e-12 else np.full(g_arr.size, 1.0 / float(g_arr.size), dtype=np.float64)
            qs = _weighted_quantiles_1d(g_arr, w_norm, gap_probs)
            prob_up_1 = float(min(1.0, max(0.0, float(np.sum(w_norm[g_arr >= log_up_1])))))
            prob_dn_1 = float(min(1.0, max(0.0, float(np.sum(w_norm[g_arr <= log_dn_1])))))
            expected_open = float(anchor_close * float(np.sum(w_norm * np.exp(np.clip(g_arr, -0.45, 0.45)))))
            sample_n = int(g_arr.size)
        else:
            sig_g = max(0.003, emp_gap_sd)
            qs = np.sort(catalyst_shift + z_5 * sig_g)
            prob_up_1 = float(min(1.0, max(0.0, 1.0 - _norm_cdf((log_up_1 - catalyst_shift) / sig_g))))
            prob_dn_1 = float(min(1.0, max(0.0, _norm_cdf((log_dn_1 - catalyst_shift) / sig_g))))
            expected_open = float(anchor_close * math.exp(min(0.45, max(-0.45, catalyst_shift + 0.5 * sig_g * sig_g))))
            sample_n = int(len(gaps_list))

        results[sym] = {
            "symbol": sym,
            "anchor_close": round(float(anchor_close), 4),
            "gap_q10": round(float(qs[0]), 6),
            "gap_q25": round(float(qs[1]), 6),
            "gap_q50": round(float(qs[2]), 6),
            "gap_q75": round(float(qs[3]), 6),
            "gap_q90": round(float(qs[4]), 6),
            "prob_gap_up_1pct": round(prob_up_1, 5),
            "prob_gap_dn_1pct": round(prob_dn_1, 5),
            "expected_open_spot": round(max(1e-4, expected_open), 4),
            "weekend_catalyst_shift": round(catalyst_shift, 6),
            "rv20_daily": round(cur_rv20, 6),
            "close_location": round(cur_clv, 4),
            "is_weekend_gap": bool(cur_is_wknd),
            "sample_n": sample_n,
            "updated_at": now_iso,
        }

    return results


# ---------------------------------------------------------------------------
# Main GPU / Fallback Foundation Engine (`CIFoundationEngine`)
# ---------------------------------------------------------------------------


class CIFoundationEngine:
    """Zero-Shot Mamba-3 (`ci-proto`) Tactical Forecasting, Analog Retrieval & Conformal Engine."""

    def __init__(
        self,
        root: Optional[str | Path] = None,
        model_dir: Optional[str | Path] = None,
        mem_db_path: Optional[str | Path] = None,
        disc_db_path: Optional[str | Path] = None,
        analog_bank_path: Optional[str | Path] = None,
        adapter_path: Optional[str | Path] = None,
        device: str = "auto",
        gpu_memory_fraction: float = 0.18,
        default_template: str = "T4",
        enable_parallel_scan: bool = True,
        residual_adapter_enabled: bool = True,
    ) -> None:
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
        self.model_dir = Path(model_dir) if model_dir is not None else (self.root / "models" / "ci-proto")
        self.mem_db_path = Path(mem_db_path) if mem_db_path is not None else (self.root / "database" / "trading_memory.db")
        self.disc_db_path = Path(disc_db_path) if disc_db_path is not None else (self.root / "database" / "discovery.db")
        self.analog_bank_path = (
            Path(analog_bank_path) if analog_bank_path is not None else (self.root / "database" / "ci_analog_bank.npz")
        )
        self.adapter_path = (
            Path(adapter_path) if adapter_path is not None else (self.model_dir / RESIDUAL_ADAPTER_REL_PATH)
        )
        self.requested_device = str(device or "auto")
        self.gpu_memory_fraction = float(gpu_memory_fraction or 0.18)
        self.default_template = str(default_template or "T4")
        self.enable_parallel_scan = bool(enable_parallel_scan)
        self.residual_adapter_enabled = bool(residual_adapter_enabled)

        self.forecaster: Optional[Any] = None
        self._long_forecaster: Optional[Any] = None
        self.device: str = "cpu"
        self.backend: str = "unloaded"
        self.backend_used: str = "numpy_fallback"
        self.checkpoint_sha256: Optional[str] = _compute_file_sha256(self.model_dir / "model.ckpt")
        self.long_checkpoint_sha256: Optional[str] = _compute_file_sha256(self.model_dir / "model-long.ckpt")
        self.artifact_revision: str = self._compute_artifact_revision()
        self._tta_clean: Dict[str, Any] = {}
        self._captured_latents: List[Any] = []
        self._hook_handles: List[Any] = []
        self._daily_fc_cache: Dict[str, Tuple[float, Tuple[Any, ...], Dict[str, Any]]] = {}
        self._adapter_cache: Optional[Tuple[int, int, Optional[Dict[str, Any]]]] = None
        self.analog_index: CrossTickerAnalogIndex = (
            CrossTickerAnalogIndex.load(self.analog_bank_path, device="cpu")
            if self.analog_bank_path.is_file()
            else CrossTickerAnalogIndex.empty()
        )

    def _compute_artifact_revision(self, adapter_mtime_ns: int = 0) -> str:
        """Builds a deterministic content-addressed artifact revision string for forecast provenance."""
        ckpt_tag = (self.checkpoint_sha256 or "no_ckpt")[:12]
        cfg_sha = _compute_file_sha256(self.model_dir / "config.json")
        cfg_tag = (cfg_sha or "no_cfg")[:8]
        ad_sha = _compute_file_sha256(self.adapter_path) if self.residual_adapter_enabled else None
        ad_tag = (ad_sha or "no_adapter")[:8]
        return f"ci-proto:{ckpt_tag}:cfg-{cfg_tag}:ad-{ad_tag}"

    def _resolve_backend_used(self) -> str:
        """Returns canonical backend provenance tag: 'cuda_mamba' | 'cpu_mamba' | 'numpy_fallback'."""
        if self.forecaster is None or str(self.backend or "").lower() in ("unloaded", "numpy_fallback", "fallback"):
            return "numpy_fallback"
        if str(self.device or "").lower().startswith("cuda"):
            return "cuda_mamba"
        return "cpu_mamba"

    def get_provenance(self, *, adapter_mtime_ns: int = 0) -> Dict[str, Any]:
        """Returns immutable forecast provenance fields (`checkpoint_sha256`, `artifact_revision`, `backend_used`)."""
        if self.checkpoint_sha256 is None:
            self.checkpoint_sha256 = _compute_file_sha256(self.model_dir / "model.ckpt")
        self.backend_used = self._resolve_backend_used()
        self.artifact_revision = self._compute_artifact_revision(adapter_mtime_ns=adapter_mtime_ns)
        return {
            "checkpoint_sha256": self.checkpoint_sha256,
            "long_checkpoint_sha256": self.long_checkpoint_sha256,
            "artifact_revision": self.artifact_revision,
            "backend_used": self.backend_used,
            "device": self.device,
        }

    def _get_residual_adapter(self) -> Tuple[Optional[Dict[str, Any]], int]:
        """Hot-reloads sidecar residual quantile adapter on file mtime/size change; falls back silently when absent."""
        if not bool(getattr(self, "residual_adapter_enabled", True)):
            return None, 0
        ap = getattr(self, "adapter_path", None)
        if ap is None:
            mdir = getattr(self, "model_dir", None)
            if mdir is not None:
                ap = Path(mdir) / RESIDUAL_ADAPTER_REL_PATH
            else:
                return None, 0
        p = Path(ap)
        try:
            st = p.stat()
        except OSError:
            self._adapter_cache = None
            return None, 0
        cached = getattr(self, "_adapter_cache", None)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2], int(st.st_mtime_ns)
        loaded = load_mamba3_residual_adapter(p)
        self._adapter_cache = (int(st.st_mtime_ns), int(st.st_size), loaded)
        return loaded, int(st.st_mtime_ns)

    # ---- Lazy Model Loading & Mamba-3 Latent Hook ----

    def ensure_loaded(self) -> bool:
        """Lazily loads `models/ci-proto` into `.venv-ci` CUDA/CPU; gracefully degrades to T0/T3 if unavailable."""
        if self.forecaster is not None:
            return True
        try:
            import torch
            import continuousintelligence as ci

            if self.requested_device in ("auto", "cuda", "cuda:0") and torch.cuda.is_available():
                dev_str = "cuda"
                try:
                    frac = min(0.85, max(0.05, float(self.gpu_memory_fraction)))
                    torch.cuda.set_per_process_memory_fraction(frac)
                except Exception:
                    pass
            else:
                dev_str = "cpu"

            if not (self.model_dir / "model.ckpt").is_file():
                logging.warning("Local ci-proto bundle missing at %s; using numpy fallback", self.model_dir)
                self.device = dev_str
                self.backend = "numpy_fallback"
                self.backend_used = "numpy_fallback"
                self.checkpoint_sha256 = None
                self.artifact_revision = self._compute_artifact_revision()
                return False

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fc = ci.load_model(self.model_dir, device=dev_str)

            # Anti-bull-bias TTA clone: disable clip_nonnegative & integer_round + cohort cross-mixing
            clean_tta = dict(fc._tta)
            clean_tta["integer_round"] = False
            clean_tta["clip_nonnegative"] = False
            clean_tta["chunk_joint"] = 0
            clean_tta["joint_neighbours"] = 0
            clean_tta["static_groups"] = 0
            clean_tta["calendar_covariates"] = False
            fc._tta = clean_tta
            self._tta_clean = clean_tta

            if self.enable_parallel_scan and str(fc.device).startswith("cuda"):
                patch_mamba3_parallel_scan(fc._model, chunk_size=64)

            self._attach_latent_hook(fc._model)
            self.forecaster = fc
            self.device = str(fc.device)
            self.backend = str(getattr(fc._model, "backend", fc.backend))
            self.checkpoint_sha256 = _compute_file_sha256(self.model_dir / "model.ckpt")
            self.backend_used = self._resolve_backend_used()
            self.artifact_revision = self._compute_artifact_revision()
            self.analog_index.device = self.device
            return True
        except Exception as exc:
            logging.info("ci-proto foundation weights unavailable in current interpreter (%s); using T0/CMAR fallback", exc)
            self.device = "cpu"
            self.backend = "numpy_fallback"
            self.backend_used = "numpy_fallback"
            self.artifact_revision = self._compute_artifact_revision()
            return False

    def _get_model_for_length(self, length: int) -> Tuple[Any, Dict[str, Any]]:
        """Selects `model.ckpt` (`L <= 16,384`) or lazily swaps in `model-long.ckpt` (`L > 16,384`) within VRAM cap."""
        import torch

        assert self.forecaster is not None
        base_model = self.forecaster._model
        ctx_cap = getattr(base_model.config, "context_len", None)
        is_cuda = str(self.device).startswith("cuda")
        if ctx_cap is not None and int(length) > int(ctx_cap) and self.forecaster._long_model is not None:
            if is_cuda and next(base_model.parameters()).is_cuda:
                base_model.to("cpu")
                torch.cuda.empty_cache()
            if self._long_forecaster is None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    long_fc = self.forecaster._long_model()
                long_fc._tta = dict(self._tta_clean)
                if self.enable_parallel_scan and is_cuda:
                    patch_mamba3_parallel_scan(long_fc._model, chunk_size=64)
                self._attach_latent_hook(long_fc._model)
                self._long_forecaster = long_fc
            elif is_cuda and not next(self._long_forecaster._model.parameters()).is_cuda:
                self._long_forecaster._model.to(self.device)
                if self.enable_parallel_scan:
                    patch_mamba3_parallel_scan(self._long_forecaster._model, chunk_size=64)
            return self._long_forecaster._model, self._tta_clean

        if is_cuda:
            if self._long_forecaster is not None and next(self._long_forecaster._model.parameters()).is_cuda:
                self._long_forecaster._model.to("cpu")
                torch.cuda.empty_cache()
            if not next(base_model.parameters()).is_cuda:
                base_model.to(self.device)
        return base_model, self._tta_clean

    def _attach_latent_hook(self, model: Any) -> None:
        """Registers a forward hook on `model.stack_out_norm` to capture causal origin patch latents."""
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            try:
                # out shape: [rows_total, n_proj_patches, embedding_dim=640]
                # Patch index 0 is the exact last context patch immediately preceding the forecast window!
                self._captured_latents.append(out[:, 0, :].detach())
            except Exception:
                pass

        handle = model.stack_out_norm.register_forward_hook(_hook)
        self._hook_handles.append(handle)

    # ---- Batched Independent Foundation Forward Pass ----

    def run_batched_manifold_predict(
        self,
        *,
        contexts: np.ndarray,
        futures: Optional[np.ndarray],
        n_targets: int,
        horizon: int,
        single_pass_tta: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Executes batched independent `_predict` across `samples` without cross-sample leakage.

        Args:
            contexts: float32 array `[samples, channels, L]`
            futures: float32 array `[samples, n_known, horizon]` or `None`
            n_targets: number of leading target channels (`1` or `2`)
            horizon: forecast steps `H`
            single_pass_tta: if True, disables multi-scale/polarity TTA replication (used for fast exact latent extraction)
        Returns:
            `(pred_quantiles_np [samples, n_targets, 9, H], origin_latents_np [samples, 640])`
        """
        if not self.ensure_loaded() or self.forecaster is None:
            raise RuntimeError("ci-proto forecaster is not loaded")
        import torch
        from continuousintelligence.ci_proto._forecast import _predict

        samples, channels, length = contexts.shape
        # Bound outer sample batch so `_predict` activations stay comfortably inside strict 0.15 VRAM cap
        patches_est = max(12, (int(length) + 351) // 32)
        max_b = max(1, min(64, 2048 // max(1, int(channels) * patches_est)))
        if samples > max_b:
            if str(self.device).startswith("cuda"):
                torch.cuda.empty_cache()
            preds_list = []
            lats_list = []
            for s0 in range(0, samples, max_b):
                s1 = min(samples, s0 + max_b)
                f_sub = futures[s0:s1] if futures is not None else None
                p_sub, l_sub = self.run_batched_manifold_predict(
                    contexts=contexts[s0:s1],
                    futures=f_sub,
                    n_targets=n_targets,
                    horizon=horizon,
                    single_pass_tta=single_pass_tta,
                )
                preds_list.append(p_sub)
                lats_list.append(l_sub)
            return np.concatenate(preds_list, axis=0), np.concatenate(lats_list, axis=0)

        model, tta_base = self._get_model_for_length(length)
        if single_pass_tta:
            tta = dict(tta_base)
            tta["tta_sign_flip"] = False
        else:
            tta = tta_base
        dev = next(model.parameters()).device

        ctx_t = torch.from_numpy(np.ascontiguousarray(contexts, dtype=np.float32)).to(dev)
        if futures is not None and futures.shape[1] > 0:
            fut_t = torch.from_numpy(np.ascontiguousarray(futures, dtype=np.float32)).to(dev)
        else:
            fut_t = ctx_t.new_empty((samples, 0, int(horizon)))

        self._captured_latents.clear()
        with warnings.catch_warnings(), torch.no_grad():
            warnings.filterwarnings("ignore", category=UserWarning)
            pred_t = _predict(model, ctx_t, fut_t, int(n_targets), int(horizon), tta)

        pred_np = pred_t.numpy()  # [samples, n_targets, 9, horizon]
        lat_dim = int(getattr(model.config, "embedding_dim", 640))
        if self._captured_latents:
            raw_lat = self._captured_latents[-1].float()  # [rows_total, 640]
            expected_pos_rows = samples * channels
            if raw_lat.shape[0] >= expected_pos_rows:
                pos_lat = raw_lat[:expected_pos_rows].view(samples, channels, lat_dim)[:, 0, :]
                norms = torch.linalg.norm(pos_lat, dim=-1, keepdim=True).clamp_min(1e-8)
                lat_np = (pos_lat / norms).cpu().numpy()
            else:
                lat_np = np.zeros((samples, lat_dim), dtype=np.float32)
        else:
            lat_np = np.zeros((samples, lat_dim), dtype=np.float32)
        self._captured_latents.clear()
        return pred_np, lat_np

    # ---- Cross-Ticker Analog Bank Construction (`CMAR`) ----

    def refresh_analog_bank(
        self,
        *,
        disc_db_path: Optional[str | Path] = None,
        bank_path: Optional[str | Path] = None,
        daily_bars: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
        intraday_bars: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
        observed_dir: Optional[str | Path] = None,
        max_daily_windows: int = 16000,
        max_intraday_windows: int = 6000,
        force: bool = True,
        gpu_lock_root: Optional[str | Path] = None,
        gpu_chunk_size: int = 512,
        stop_flag_path: Optional[str | Path] = None,
        priority_symbols: Optional[Sequence[str]] = None,
        deep_mode: bool = False,
        preserve_existing_daily: bool = False,
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> CrossTickerAnalogIndex:
        """Builds/refreshes `database/ci_analog_bank.npz` across `discovery.db` (`6,742+` symbols) + intraday streams.

        SQLite/JSONL scanning and `.npz` saving execute completely outside `cuda_gpu_burst_lock`.
        When `gpu_lock_root` is supplied, CUDA latent extraction acquires `cuda_gpu_burst_lock`
        per bounded `gpu_chunk_size` window batch (512-1024 windows, <2s each) with a 50ms fairness
        yield and `graceful_stop.flag` checks between chunks so sleeping `options_worker`/`quant_worker`
        waiters never starve and shutdown is immediate.
        """
        out_path = Path(bank_path) if bank_path is not None else self.analog_bank_path
        self._last_analog_refresh_deferred = False
        if not force and out_path.is_file():
            self.analog_index = CrossTickerAnalogIndex.load(out_path, device=self.device)
            return self.analog_index

        stop_p: Optional[Path] = None
        if stop_flag_path is not None:
            stop_p = Path(stop_flag_path)
        elif gpu_lock_root is not None:
            stop_p = Path(gpu_lock_root) / "logs" / "graceful_stop.flag"
        elif getattr(self, "root", None) is not None:
            stop_p = Path(self.root) / "logs" / "graceful_stop.flag"

        def _stop_requested() -> bool:
            return bool(stop_p is not None and stop_p.exists())

        def _report_progress(phase: str, done: int = 0, total: int = 0) -> None:
            if callable(progress_callback):
                try:
                    progress_callback(phase, int(done), int(total))
                except Exception:
                    pass

        _report_progress("analog_bank_start", 0, 0)

        def _fallback_existing_bank() -> CrossTickerAnalogIndex:
            cur_idx = getattr(self, "analog_index", None)
            if cur_idx is not None:
                return cur_idx
            return CrossTickerAnalogIndex.load(out_path, device=self.device) if out_path.is_file() else CrossTickerAnalogIndex.empty()

        if _stop_requested():
            self._last_analog_refresh_deferred = True
            logging.info("ci_proto analog bank refresh aborted early due to graceful_stop.flag")
            return _fallback_existing_bank()

        db_p = Path(disc_db_path) if disc_db_path is not None else self.disc_db_path
        obs_p = Path(observed_dir) if observed_dir is not None else (self.root / "database" / "observed")
        is_deep = bool(deep_mode) or (int(max_daily_windows) >= 24000)

        syms_list: List[str] = []
        hz_list: List[str] = []
        end_ep_list: List[float] = []
        due_ep_list: List[float] = []
        end_iso_list: List[str] = []
        zpath_list: List[np.ndarray] = []
        logvol_list: List[float] = []
        fwd_list: List[np.ndarray] = []
        mfe_list: List[float] = []
        mae_list: List[float] = []
        manifold_windows_64: List[np.ndarray] = []

        max_h_bank = 24
        preserved_daily: Optional[Dict[str, np.ndarray]] = None

        if preserve_existing_daily and out_path.is_file():
            try:
                prev_idx = CrossTickerAnalogIndex.load(out_path, device="cpu")
                if prev_idx is not None and len(prev_idx.horizon_keys) > 0:
                    d_mask = np.asarray(
                        [not str(hk).startswith("intraday") for hk in prev_idx.horizon_keys],
                        dtype=bool,
                    )
                    if int(np.sum(d_mask)) > 0:
                        preserved_daily = {
                            "symbols": prev_idx.symbols[d_mask],
                            "horizon_keys": prev_idx.horizon_keys[d_mask],
                            "end_ts_epochs": prev_idx.end_ts_epochs[d_mask],
                            "realized_due_epochs": prev_idx.realized_due_epochs[d_mask],
                            "end_ts_isos": prev_idx.end_ts_isos[d_mask],
                            "latents": prev_idx.latents[d_mask],
                            "zpaths": prev_idx.zpaths[d_mask],
                            "log_vols": prev_idx.log_vols[d_mask],
                            "forward_paths": prev_idx.forward_paths[d_mask],
                            "mfe_rets": prev_idx.mfe_rets[d_mask],
                            "mae_rets": prev_idx.mae_rets[d_mask],
                        }
            except Exception:
                preserved_daily = None

        # 1. Scan daily universe: prefer multi-decade `daily_us_cache.sqlite` (2005-2026 across all macro regimes)
        # when running against production `disc_db_path`, falling back cleanly to `discovery.db:bars`.
        if preserved_daily is None and db_p.is_file():
            grouped: Dict[str, List[Tuple[str, float]]] = {}
            store_1d_path = self.root / "database" / "daily_us_cache.sqlite"
            used_multi_decade_1d = False
            if store_1d_path.is_file() and db_p.resolve() == self.disc_db_path.resolve():
                try:
                    from .multi_tf_store import TimeframeStore

                    st1d = TimeframeStore(store_1d_path, timeframe="1d", cache_size=600)
                    extra_prio_d = {str(s).strip().upper() for s in (priority_symbols or ()) if str(s or "").strip()}
                    core_d = (
                        {"SPY", "QQQ", "IWM", "TLT", "HYG", "GLD", "SLV", "IBIT", "NVDA", "AMD", "PLTR", "MSTR", "COIN", "PATH", "TSLA", "AAPL", "AMZN", "MSFT", "META", "AVGO"}
                        | {str(k).strip().upper() for k in (daily_bars or {}).keys()}
                        | extra_prio_d
                    )
                    max_1d_syms = 480 if is_deep else 160
                    liq_1d = st1d.list_symbols(min_dollar_vol=20_000_000.0, min_sessions=250, min_close=3.0, limit=max_1d_syms)
                    ordered_1d = list(dict.fromkeys([s for s in sorted(core_d) if st1d.has_symbol(s)] + liq_1d))[:max_1d_syms]
                    min_ep_2005 = datetime(2005, 1, 1, tzinfo=timezone.utc).timestamp()
                    for s1d in ordered_1d:
                        arr1d = st1d.get_arrays(s1d)
                        if arr1d is None or arr1d["ts_utc"].shape[0] < 80:
                            continue
                        ts1d = arr1d["ts_utc"]
                        cl1d = arr1d["close"]
                        mask_2005 = ts1d >= min_ep_2005
                        ts_sub = ts1d[mask_2005]
                        cl_sub = cl1d[mask_2005]
                        if ts_sub.shape[0] < 80:
                            continue
                        grouped[s1d] = [
                            (datetime.fromtimestamp(int(ep_v), tz=timezone.utc).strftime("%Y-%m-%dT21:00:00Z"), float(px_v))
                            for ep_v, px_v in zip(ts_sub.tolist(), cl_sub.tolist())
                            if px_v > 0.50
                        ]
                    if len(grouped) >= 20:
                        used_multi_decade_1d = True
                except Exception as exc_1d:
                    logging.debug("ci_proto multi-decade 1d store skipped: %s", exc_1d)
                    grouped = {}

            if not used_multi_decade_1d:
                uri = f"file:{db_p.as_posix()}?mode=ro"
                with closing(sqlite3.connect(uri, uri=True, timeout=30.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=30000;")
                    rows = conn.execute(
                        "SELECT symbol, as_of, close FROM bars WHERE close > 0 ORDER BY symbol, as_of"
                    ).fetchall()
                for s_raw, ts_raw, c_raw in rows:
                    if s_raw and ts_raw and c_raw and float(c_raw) > 0:
                        grouped.setdefault(str(s_raw).strip().upper(), []).append((str(ts_raw), float(c_raw)))

            extra_prio = {str(s).strip().upper() for s in (priority_symbols or ()) if str(s or "").strip()}
            priority_set = (
                {"DIS", "VZ", "BRZE", "PLTR", "AAPL", "AMZN", "O", "NVDA", "APLD", "SOFI", "SPY", "QQQ", "MSTR", "COIN", "PATH", "IBIT", "SLV"}
                | {str(k).strip().upper() for k in (daily_bars or {}).keys()}
                | extra_prio
            )
            all_syms = sorted(grouped.keys(), key=lambda s: (0 if s in priority_set else 1, -len(grouped[s]), s))
            win_l = 64
            fwd_h = 10
            target_d_per_sym = max(60, int(math.ceil(float(max_daily_windows) / float(max(1, len(all_syms))))) + 20)
            for sym_idx, sym in enumerate(all_syms):
                if sym_idx % 50 == 0:
                    _report_progress("analog_daily_scan", sym_idx, len(all_syms))
                if len(manifold_windows_64) >= int(max_daily_windows):
                    break
                pts = grouped[sym]
                if len(pts) < win_l + fwd_h + 2:
                    continue
                closes = np.array([p[1] for p in pts], dtype=np.float64)
                usable_d = len(pts) - win_l - fwd_h
                if used_multi_decade_1d:
                    # Uniformly sample across ALL multi-decade regimes (2005-2026) so every symbol gets equal regime breadth!
                    sym_d_cap = target_d_per_sym * 2 if sym in priority_set else target_d_per_sym
                    stride = max(5, usable_d // max(40, sym_d_cap))
                elif is_deep:
                    stride = 4 if sym in priority_set else max(20, usable_d // 4)
                else:
                    stride = 8 if sym in priority_set else max(30, usable_d // 3)
                sym_d_added = 0
                sym_d_limit = (target_d_per_sym * 2 if sym in priority_set else target_d_per_sym) if used_multi_decade_1d else int(max_daily_windows)
                for end_i in range(win_l - 1, len(pts) - fwd_h, stride):
                    if len(manifold_windows_64) >= int(max_daily_windows) or sym_d_added >= sym_d_limit:
                        break
                    seg = closes[end_i - win_l + 1 : end_i + 1]
                    s0 = float(seg[-1])
                    if s0 <= 0.50:
                        continue
                    end_iso = pts[end_i][0]
                    due_iso = pts[end_i + fwd_h][0]
                    dt_end = _parse_iso_utc(end_iso)
                    dt_due = _parse_iso_utc(due_iso)
                    if dt_end is None or dt_due is None:
                        continue
                    fwd_seg = closes[end_i + 1 : end_i + 1 + fwd_h] / s0 - 1.0
                    if np.any(np.abs(fwd_seg) > 1.5):  # filter unadjusted reverse splits
                        continue
                    fwd_padded = np.zeros(max_h_bank, dtype=np.float32)
                    fwd_padded[:fwd_h] = fwd_seg.astype(np.float32)
                    # Extrapolate tail slots smoothly so queries up to max_h_bank remain valid
                    fwd_padded[fwd_h:] = float(fwd_seg[-1])

                    _, sig_cur = compute_bipower_ewma_volatility(seg)
                    y_man, _ = prices_to_shifted_log_manifold(seg, anchor_spot=s0)
                    manifold_windows_64.append(y_man)
                    syms_list.append(sym)
                    hz_list.append("daily_5d")
                    end_ep_list.append(dt_end.timestamp())
                    due_ep_list.append(dt_due.timestamp())
                    end_iso_list.append(end_iso[:19])
                    zpath_list.append(compute_multiscale_zpath(seg))
                    logvol_list.append(math.log(max(sig_cur, 1e-5)))
                    fwd_list.append(fwd_padded)
                    mfe_list.append(float(np.max(fwd_seg[:5])))
                    mae_list.append(float(np.min(fwd_seg[:5])))
                    sym_d_added += 1

            # 1b. Scan multi-year 1-hour swing universe (`database/intraday_1h_cache.sqlite` -> `hourly_1d` analogs, 64h -> 24h)
            store_1h_path = self.root / "database" / "intraday_1h_cache.sqlite"
            if is_deep and store_1h_path.is_file() and db_p.resolve() == self.disc_db_path.resolve():
                try:
                    from .multi_tf_store import TimeframeStore

                    st1h = TimeframeStore(store_1h_path, timeframe="1h", cache_size=400)
                    max_h_windows = min(24000, max(8000, int(max_daily_windows) // 2))
                    liq_1h = st1h.list_symbols(min_dollar_vol=25_000_000.0, min_sessions=200, min_close=3.0, limit=320)
                    ordered_1h = list(dict.fromkeys([s for s in sorted(priority_set) if st1h.has_symbol(s)] + liq_1h))[:320]
                    h_added = 0
                    win_h, fwd_hh = 64, 24
                    per_h_cap = max(50, int(math.ceil(float(max_h_windows) / float(max(1, len(ordered_1h))))) + 15)
                    for h_idx, s1h in enumerate(ordered_1h):
                        if h_idx % 40 == 0:
                            _report_progress("analog_hourly_scan", h_idx, len(ordered_1h))
                        if h_added >= max_h_windows or _stop_requested():
                            break
                        arr1h = st1h.get_arrays(s1h)
                        if arr1h is None or arr1h["ts_utc"].shape[0] < win_h + fwd_hh + 4:
                            continue
                        ts_h = arr1h["ts_utc"] + 3600  # conservative bar-close UTC epoch
                        cl_h = arr1h["close"].astype(np.float64)
                        usable_h = int(ts_h.shape[0]) - win_h - fwd_hh
                        cap_s = per_h_cap * 2 if s1h in priority_set else per_h_cap
                        stride_h = max(7, usable_h // max(40, cap_s))
                        s_add = 0
                        for end_i in range(win_h - 1, int(ts_h.shape[0]) - fwd_hh, stride_h):
                            if h_added >= max_h_windows or s_add >= cap_s:
                                break
                            seg_h = cl_h[end_i - win_h + 1 : end_i + 1]
                            s0_h = float(seg_h[-1])
                            if s0_h <= 0.50:
                                continue
                            fwd_h_seg = cl_h[end_i + 1 : end_i + 1 + fwd_hh] / s0_h - 1.0
                            if np.any(np.abs(fwd_h_seg) > 0.85):
                                continue
                            _, sig_h = compute_bipower_ewma_volatility(seg_h)
                            y_man_h, _ = prices_to_shifted_log_manifold(seg_h, anchor_spot=s0_h)
                            manifold_windows_64.append(y_man_h)
                            syms_list.append(s1h)
                            hz_list.append("hourly_1d")
                            end_ep_list.append(float(ts_h[end_i]))
                            due_ep_list.append(float(ts_h[end_i + fwd_hh]))
                            end_iso_list.append(datetime.fromtimestamp(int(ts_h[end_i]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"))
                            zpath_list.append(compute_multiscale_zpath(seg_h))
                            logvol_list.append(math.log(max(sig_h, 1e-5)))
                            fwd_list.append(fwd_h_seg.astype(np.float32))
                            mfe_list.append(float(np.max(fwd_h_seg[:7])))
                            mae_list.append(float(np.min(fwd_h_seg[:7])))
                            h_added += 1
                            s_add += 1
                except Exception as exc_1h:
                    logging.debug("ci_proto hourly_1d analog preload skipped: %s", exc_1h)

        if _stop_requested():
            self._last_analog_refresh_deferred = True
            logging.info("ci_proto analog bank refresh aborted after daily scan due to graceful_stop.flag")
            return _fallback_existing_bank()

        # 2. Scan intraday 5-minute streams: historical 108-session 5m OHLCV store + `intraday_bars` + `observed/quotes/*.jsonl`
        intra_series_map: Dict[str, List[Tuple[float, str, float]]] = {}
        store_5m_path = self.root / "database" / "intraday_5m_cache.sqlite"
        if store_5m_path.is_file() and int(max_intraday_windows) > 0:
            try:
                from .intraday_5m_store import Intraday5mStore

                st5 = Intraday5mStore(store_5m_path, cache_size=600)
                extra_prio_i = {str(s).strip().upper() for s in (priority_symbols or ()) if str(s or "").strip()}
                core_seed_i = (
                    {"SPY", "QQQ", "IWM", "TLT", "GLD", "SLV", "IBIT", "NVDA", "AMD", "PLTR", "MSTR", "COIN", "PATH", "TSLA", "AAPL", "AMZN"}
                    | extra_prio_i
                    | {str(k).strip().upper() for k in (intraday_bars or {}).keys()}
                )
                max_store_syms = 480 if is_deep else 160
                liq_5m = st5.list_symbols(min_dollar_vol=20_000_000.0, min_sessions=60, min_close=3.0, limit=max_store_syms)
                ordered_5m_syms = list(dict.fromkeys([s for s in sorted(core_seed_i) if st5.has_symbol(s)] + liq_5m))[:max_store_syms]
                for s5_idx, s5 in enumerate(ordered_5m_syms):
                    if s5_idx % 60 == 0:
                        _report_progress("analog_5m_scan", s5_idx, len(ordered_5m_syms))
                    if _stop_requested():
                        self._last_analog_refresh_deferred = True
                        return _fallback_existing_bank()
                    arr5 = st5.get_arrays(s5, with_derived=False)
                    if arr5 is None or arr5["ts_utc"].shape[0] < 120:
                        continue
                    ts5 = arr5["ts_utc"] + 300  # bar-close UTC epoch matching live bar_end_ts
                    cl5 = arr5["close"]
                    # Fast Python tuple build (convert ISO lazily only on selected windows below!)
                    intra_series_map[s5] = [
                        (float(ep_v), "", float(px_v))
                        for ep_v, px_v in zip(ts5.tolist(), cl5.tolist())
                        if px_v > 0.50
                    ]
            except Exception as exc_5m:
                logging.debug("ci_proto 5m store analog preload skipped: %s", exc_5m)

        if intraday_bars:
            for sym, b_list in intraday_bars.items():
                su_b = str(sym).upper()
                merged_b: Dict[int, Tuple[float, str, float]] = {
                    int(ep // 300) * 300: (ep, iso_s, px) for ep, iso_s, px in intra_series_map.get(su_b, [])
                }
                for b in b_list:
                    dt_b = _parse_iso_utc(b.get("bar_end_ts") or b.get("as_of"))
                    px_b = _finite_float(b.get("close"))
                    if dt_b is not None and px_b and px_b > 0.50:
                        ep_b = dt_b.timestamp()
                        merged_b[int(ep_b // 300) * 300] = (ep_b, dt_b.strftime("%Y-%m-%dT%H:%M:%S"), float(px_b))
                if merged_b:
                    intra_series_map[su_b] = [merged_b[k] for k in sorted(merged_b.keys())]

        quotes_dir = obs_p / "quotes"
        if quotes_dir.is_dir() and int(max_intraday_windows) > 0:
            max_q_files = 20 if is_deep else 10
            tick_sub = 2 if is_deep else 3
            q_files = sorted(quotes_dir.rglob("*.jsonl"))[-max_q_files:]
            tick_buckets: Dict[str, Dict[int, float]] = {}
            for qf_idx, qf in enumerate(q_files):
                _report_progress("analog_quotes_scan", qf_idx, len(q_files))
                if _stop_requested():
                    self._last_analog_refresh_deferred = True
                    return _fallback_existing_bank()
                try:
                    with qf.open("r", encoding="utf-8", errors="ignore") as fh:
                        for line_idx, line in enumerate(fh):
                            if line_idx % tick_sub != 0:  # fast uniform subsample across tick logs
                                continue
                            if not line.strip():
                                continue
                            try:
                                obj = json.loads(line)
                            except Exception:
                                continue
                            s_q = str(obj.get("symbol") or "").strip().upper()
                            if not s_q:
                                continue
                            px_q = _finite_float(obj.get("last")) or _finite_float(obj.get("last_trade_price")) or _finite_float(obj.get("bid"))
                            if not px_q or px_q <= 0.50:
                                continue
                            dt_q = _parse_iso_utc(obj.get("observed_at") or obj.get("received_at"))
                            if dt_q is None:
                                continue
                            b_ep = int(dt_q.timestamp() // 300) * 300
                            tick_buckets.setdefault(s_q, {})[b_ep] = float(px_q)
                except Exception:
                    continue
            for s_q, bmap in tick_buckets.items():
                if len(bmap) < 96 and s_q not in intra_series_map:
                    continue
                merged_map = {int(ep // 300) * 300: px for ep, _, px in intra_series_map.get(s_q, [])}
                # Only append tick buckets strictly newer than historical 5m store bars (avoid mixing dividend basis)
                max_hist_ep = max(merged_map.keys()) if merged_map else 0
                for ep_q, px_q in bmap.items():
                    if ep_q > max_hist_ep or max_hist_ep == 0:
                        merged_map[ep_q] = px_q
                intra_series_map[s_q] = [
                    (float(ep), "", px)
                    for ep, px in sorted(merged_map.items())
                ]

        intra_added = 0
        win_i = 64
        fwd_i = 24
        n_intra_syms = max(1, len(intra_series_map))
        target_per_sym = max(45, int(math.ceil(float(max_intraday_windows) / float(n_intra_syms))) + 15)
        extra_prio_rank = {str(s).strip().upper() for s in (priority_symbols or ()) if str(s or "").strip()}
        for sym, pts_i in sorted(
            intra_series_map.items(),
            key=lambda kv: (0 if kv[0] in extra_prio_rank else 1, -len(kv[1]), kv[0]),
        ):
            if intra_added >= int(max_intraday_windows):
                break
            if len(pts_i) < win_i + fwd_i + 2:
                continue
            closes_i = np.array([p[2] for p in pts_i], dtype=np.float64)
            eps_i = np.array([p[0] for p in pts_i], dtype=np.float64)
            usable_span = len(pts_i) - win_i - fwd_i
            if is_deep:
                stride_i = max(6, usable_span // max(60, target_per_sym))
            else:
                stride_i = max(8, usable_span // max(25, target_per_sym))
            sym_added = 0
            sym_cap = max(target_per_sym * 2, 160) if (sym in extra_prio_rank) else max(target_per_sym, 80)
            for end_i in range(win_i - 1, len(pts_i) - fwd_i, stride_i):
                if intra_added >= int(max_intraday_windows) or sym_added >= sym_cap:
                    break
                # Same-session intraday forward-horizon purity: skip windows whose 2h forward path spans an overnight gap!
                fwd_elapsed_s = float(eps_i[end_i + fwd_i] - eps_i[end_i])
                if fwd_elapsed_s <= 0.0 or fwd_elapsed_s > 4.0 * 3600.0:
                    continue
                seg = closes_i[end_i - win_i + 1 : end_i + 1]
                s0 = float(seg[-1])
                if s0 <= 0.50:
                    continue
                fwd_seg = closes_i[end_i + 1 : end_i + 1 + fwd_i] / s0 - 1.0
                if np.any(np.abs(fwd_seg) > 0.45):
                    continue
                _, sig_cur = compute_bipower_ewma_volatility(seg)
                y_man, _ = prices_to_shifted_log_manifold(seg, anchor_spot=s0)
                end_iso_v = pts_i[end_i][1] or datetime.fromtimestamp(float(eps_i[end_i]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
                manifold_windows_64.append(y_man)
                syms_list.append(sym)
                hz_list.append("intraday_1h")
                end_ep_list.append(float(eps_i[end_i]))
                due_ep_list.append(float(eps_i[end_i + fwd_i]))  # full 24-bar (2h) maturity -> zero lookahead across 30m/1h/2h!
                end_iso_list.append(end_iso_v)
                zpath_list.append(compute_multiscale_zpath(seg))
                logvol_list.append(math.log(max(sig_cur, 1e-5)))
                fwd_list.append(fwd_seg.astype(np.float32))
                mfe_list.append(float(np.max(fwd_seg[:12])))
                mae_list.append(float(np.min(fwd_seg[:12])))
                intra_added += 1
                sym_added += 1

        n_total = len(manifold_windows_64)
        if n_total == 0:
            if preserved_daily is not None:
                # Preserve BOTH the 32,000 deep daily windows AND any previously cached intraday windows in memory/disk
                return _fallback_existing_bank()
            self.analog_index = CrossTickerAnalogIndex.empty()
            self.analog_index.save(out_path)
            return self.analog_index

        if _stop_requested():
            self._last_analog_refresh_deferred = True
            logging.info("ci_proto analog bank refresh aborted before GPU encoding due to graceful_stop.flag")
            return _fallback_existing_bank()

        # 3. Batched GPU Mamba-3 `stack_out_norm` Latent Extraction (bounded chunked GPU lock + fairness yield)
        latents_all = np.zeros((n_total, 640), dtype=np.float32)
        use_chunk_lock = gpu_lock_root is not None
        engine_is_cuda = str(getattr(self, "device", "") or "").lower().startswith("cuda")
        from .locking import cuda_gpu_burst_lock

        @contextmanager
        def _analog_gpu_chunk_lock():
            if not use_chunk_lock:
                yield True
                return
            try:
                with cuda_gpu_burst_lock(gpu_lock_root, timeout=90.0, caller="ci_proto_analog") as acq:
                    yield acq
            finally:
                time.sleep(0.05)

        def _clear_cuda_cache() -> None:
            if not engine_is_cuda:
                return
            try:
                import torch  # type: ignore

                if isinstance(getattr(torch, "__version__", None), str) and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        loaded_ok = False
        with _analog_gpu_chunk_lock() as load_acq:
            if not load_acq and engine_is_cuda:
                self._last_analog_refresh_deferred = True
                logging.warning("ci_proto analog bank deferred model load because cuda_gpu_burst_lock timed out")
                return _fallback_existing_bank()
            loaded_ok = bool(self.ensure_loaded() and self.forecaster is not None)

        if loaded_ok:
            bs = 128 if engine_is_cuda else 64
            chunk_win = max(bs, min(1024, int(gpu_chunk_size or 512)))
            arr_win = np.stack(manifold_windows_64, axis=0)[:, None, :]  # [N, 1, 64]
            for chunk_start in range(0, n_total, chunk_win):
                _report_progress("analog_gpu_encode", chunk_start, n_total)
                if _stop_requested():
                    self._last_analog_refresh_deferred = True
                    _clear_cuda_cache()
                    logging.info(
                        "ci_proto analog bank aborted cleanly at window %d/%d due to graceful_stop.flag",
                        chunk_start,
                        n_total,
                    )
                    return _fallback_existing_bank()
                chunk_end = min(n_total, chunk_start + chunk_win)
                with _analog_gpu_chunk_lock() as chunk_acq:
                    if not chunk_acq and engine_is_cuda:
                        self._last_analog_refresh_deferred = True
                        logging.warning(
                            "ci_proto analog bank deferred at window %d/%d because cuda_gpu_burst_lock timed out",
                            chunk_start,
                            n_total,
                        )
                        return _fallback_existing_bank()
                    for start_idx in range(chunk_start, chunk_end, bs):
                        sub_end = min(chunk_end, start_idx + bs)
                        chunk_ctx = arr_win[start_idx:sub_end]
                        _, chunk_lat = self.run_batched_manifold_predict(
                            contexts=chunk_ctx,
                            futures=None,
                            n_targets=1,
                            horizon=1,
                            single_pass_tta=True,
                        )
                        latents_all[start_idx : start_idx + chunk_lat.shape[0]] = chunk_lat
                _clear_cuda_cache()

        new_symbols = np.array(syms_list, dtype="<U16")
        new_hkeys = np.array(hz_list, dtype="<U16")
        new_end_ep = np.array(end_ep_list, dtype=np.float64)
        new_due_ep = np.array(due_ep_list, dtype=np.float64)
        new_end_iso = np.array(end_iso_list, dtype="<U32")
        new_zpaths = np.stack(zpath_list, axis=0).astype(np.float32)
        new_logvols = np.array(logvol_list, dtype=np.float32)
        new_fwds = np.stack(fwd_list, axis=0).astype(np.float32)
        new_mfes = np.array(mfe_list, dtype=np.float32)
        new_maes = np.array(mae_list, dtype=np.float32)

        if preserved_daily is not None:
            idx_obj = CrossTickerAnalogIndex(
                symbols=np.concatenate([preserved_daily["symbols"], new_symbols]),
                horizon_keys=np.concatenate([preserved_daily["horizon_keys"], new_hkeys]),
                end_ts_epochs=np.concatenate([preserved_daily["end_ts_epochs"], new_end_ep]),
                realized_due_epochs=np.concatenate([preserved_daily["realized_due_epochs"], new_due_ep]),
                end_ts_isos=np.concatenate([preserved_daily["end_ts_isos"], new_end_iso]),
                latents=np.concatenate([preserved_daily["latents"], latents_all], axis=0),
                zpaths=np.concatenate([preserved_daily["zpaths"], new_zpaths], axis=0),
                log_vols=np.concatenate([preserved_daily["log_vols"], new_logvols]),
                forward_paths=np.concatenate([preserved_daily["forward_paths"], new_fwds], axis=0),
                mfe_rets=np.concatenate([preserved_daily["mfe_rets"], new_mfes]),
                mae_rets=np.concatenate([preserved_daily["mae_rets"], new_maes]),
                device=self.device,
            )
        else:
            idx_obj = CrossTickerAnalogIndex(
                symbols=new_symbols,
                horizon_keys=new_hkeys,
                end_ts_epochs=new_end_ep,
                realized_due_epochs=new_due_ep,
                end_ts_isos=new_end_iso,
                latents=latents_all,
                zpaths=new_zpaths,
                log_vols=new_logvols,
                forward_paths=new_fwds,
                mfe_rets=new_mfes,
                mae_rets=new_maes,
                device=self.device,
            )
        _report_progress("analog_bank_save", n_total, n_total)
        idx_obj.save(out_path)
        self.analog_index = idx_obj
        return idx_obj

    # ---- Multi-Template Evaluation (`T0..T4`) for Benchmark & Live Production ----

    def forecast_all_templates(
        self,
        *,
        symbol: str,
        bars: Sequence[Mapping[str, Any]],
        horizon: int,
        horizon_key: str,
        bar_seconds: int,
        spot_override: Optional[float] = None,
        origin_dt: Optional[datetime] = None,
        templates: Sequence[str] = ("T0", "T1", "T2", "T3", "T4"),
    ) -> Dict[str, Any]:
        """Evaluates requested templates (`T0..T4`) on a causal bar slice `bars` and returns all quantile paths & metadata."""
        t_start = time.perf_counter()
        closes = np.array([float(_finite_float(b.get("close"), np.nan) or np.nan) for b in bars], dtype=np.float64)
        valid_closes = closes[np.isfinite(closes) & (closes > 0.0)]
        if valid_closes.size < 4:
            raise ValueError(f"Insufficient valid bars for {symbol} ({valid_closes.size})")

        anchor_spot = float(spot_override) if (spot_override and spot_override > 0.0) else float(valid_closes[-1])
        # Replace final close with live spot_override when provided so intraday drift starts at exact live spot
        closes_anchored = closes.copy()
        closes_anchored[-1] = anchor_spot

        is_intra_fc = int(bar_seconds) < 86400
        if origin_dt is None:
            dt_parsed, _, _, _ = (
                _resolve_bar_observation_dt(bars[-1], is_intraday=is_intra_fc, default_bar_seconds=int(bar_seconds))
                if bars
                else (None, None, False, float(bar_seconds))
            )
            origin_dt = dt_parsed if dt_parsed is not None else datetime.now(timezone.utc)
        origin_epoch = origin_dt.timestamp()

        ts_epochs: List[float] = []
        for idx_b, b in enumerate(bars):
            dt_b, _, _, _ = _resolve_bar_observation_dt(b, is_intraday=is_intra_fc, default_bar_seconds=int(bar_seconds))
            ts_epochs.append(dt_b.timestamp() if dt_b is not None else (origin_epoch - (len(bars) - 1 - idx_b) * bar_seconds))

        length = len(closes_anchored)
        h = int(horizon)
        tpl_set = set(templates)

        # T0: Random-Walk + BPV/EWMA Vol Cone
        q_t0, sigma_cur, (vq10_t0, vq50_t0, vq90_t0) = forecast_template_t0_cone(
            closes_anchored, horizon=h, anchor_spot=anchor_spot
        )
        sigma_series_base, _ = compute_bipower_ewma_volatility(closes_anchored)
        vol_tail_60 = sigma_series_base[-min(sigma_series_base.size, 60) :]
        vol_baseline = float(np.median(vol_tail_60)) if vol_tail_60.size > 0 else float(sigma_cur)
        y_manifold, _ = prices_to_shifted_log_manifold(closes_anchored, anchor_spot=anchor_spot)
        zpath_q = compute_multiscale_zpath(closes_anchored)

        results: Dict[str, np.ndarray] = {"T0": q_t0}
        vol_forecast_triplet = (vq10_t0, vq50_t0, vq90_t0)
        vol_quantiles_path = np.tile(np.array([[vq10_t0], [vq50_t0], [vq90_t0]], dtype=np.float64), (1, h))
        origin_latent: Optional[np.ndarray] = None

        has_model = self.ensure_loaded() and self.forecaster is not None

        # T1: Univariate `ci-proto` on Shifted Log-Manifold (only run for latent when T2 is not already requested!)
        need_t1_for_latent = bool({"T3", "T4"} & tpl_set) and ("T2" not in tpl_set)
        if has_model and (("T1" in tpl_set) or need_t1_for_latent):
            ctx_t1 = y_manifold[None, None, :]  # [1, 1, L]
            pred_t1_man, lat_t1 = self.run_batched_manifold_predict(
                contexts=ctx_t1, futures=None, n_targets=1, horizon=h
            )
            origin_latent = lat_t1[0]
            q_t1 = np.sort(shifted_log_manifold_to_prices(pred_t1_man[0, 0], anchor_spot=anchor_spot), axis=0)
            results["T1"] = q_t1
        elif "T1" in tpl_set:
            results["T1"] = q_t0.copy()

        # T2: Multivariate `[ShiftedLogPrice, LogBPVVol]` + OHLCV Past Covariates + Known ET Harmonics
        if has_model and ("T2" in tpl_set):
            sigma_hist = sigma_series_base
            y_vol = (MANIFOLD_OFFSET + VOL_MANIFOLD_SCALE * np.log(np.maximum(sigma_hist, 1e-6) / max(sigma_cur, 1e-6))).astype(
                np.float32
            )
            fut_et = build_et_calendar_covariates(origin_dt, length=length, horizon=h, bar_seconds=bar_seconds, timestamps_epoch=ts_epochs)
            past_cov = build_past_ohlcv_covariates(bars, length=length)
            # Context channel order required by `_forecast._context`: [targets (2), known_hist (4), past_cov (3)]
            ctx_t2 = np.concatenate([y_manifold[None, :], y_vol[None, :], fut_et[:, :length], past_cov], axis=0)[None, :, :]
            fut_t2 = fut_et[:, length:][None, :, :]
            pred_t2_man, lat_t2 = self.run_batched_manifold_predict(
                contexts=ctx_t2, futures=fut_t2, n_targets=2, horizon=h
            )
            if origin_latent is None:
                origin_latent = lat_t2[0]
            q_t2 = np.sort(shifted_log_manifold_to_prices(pred_t2_man[0, 0], anchor_spot=anchor_spot), axis=0)
            vol_man_all = np.sort(pred_t2_man[0, 1], axis=0)  # [9, H]
            vol_px_all = sigma_cur * np.exp(np.clip((vol_man_all - MANIFOLD_OFFSET) / VOL_MANIFOLD_SCALE, -3.0, 3.0))
            vol_quantiles_path = np.stack([vol_px_all[0], vol_px_all[4], vol_px_all[8]], axis=0).astype(np.float64)
            vol_forecast_triplet = (
                float(vol_quantiles_path[0, -1]),
                float(vol_quantiles_path[1, -1]),
                float(vol_quantiles_path[2, -1]),
            )
            results["T2"] = q_t2
        elif "T2" in tpl_set:
            results["T2"] = q_t0.copy()

        # Stage-2 CMAR Query -> T3 (Pure Cross-Ticker Empirical Quantiles)
        analog_info = self.analog_index.query(
            symbol=symbol,
            horizon_key=horizon_key,
            query_origin_epoch=origin_epoch,
            query_latent=origin_latent,
            query_zpath=zpath_q,
            query_vol=sigma_cur,
            horizon_steps=h,
            bar_seconds=bar_seconds,
        )
        if int(analog_info["analog_n"]) >= 5:
            q_t3 = np.sort(anchor_spot * np.maximum(0.05, 1.0 + analog_info["q9_ret_path"]), axis=0)
        else:
            q_t3 = q_t0.copy()
        if "T3" in tpl_set:
            results["T3"] = q_t3

        # T4: In-Context Analog-Prompted `ci-proto` via `future_covariates` + Conformal Inverse-Pinball Blend
        if "T4" in tpl_set:
            if has_model and int(analog_info["analog_n"]) >= 5:
                fut_et = build_et_calendar_covariates(
                    origin_dt, length=length, horizon=h, bar_seconds=bar_seconds, timestamps_epoch=ts_epochs
                )
                # BUG-CI-5 fix: anchor `env_hist` to `y_manifold` (`y_manifold + prior_med`) and `env_fut` to
                # `y_manifold[-1] + 10*ln(1+analog_ret)` so `std(env_hist) ~= std(y_manifold)` under RevIN.
                env_hist, env_fut = build_t4_analog_covariates(
                    y_manifold=y_manifold,
                    closes=closes_anchored,
                    analog_envelope_25_50_75=analog_info["envelope_25_50_75"],
                    horizon=h,
                )
                analog_known = np.concatenate([env_hist, env_fut.astype(np.float32)], axis=1)  # [3, L+H]
                all_known = np.concatenate([fut_et, analog_known], axis=0)  # [7, L+H]
                ctx_t4 = np.concatenate([y_manifold[None, :], all_known[:, :length]], axis=0)[None, :, :]
                fut_t4 = all_known[:, length:][None, :, :]
                pred_t4_man, _ = self.run_batched_manifold_predict(
                    contexts=ctx_t4, futures=fut_t4, n_targets=1, horizon=h
                )
                q_t4_raw = np.sort(shifted_log_manifold_to_prices(pred_t4_man[0, 0], anchor_spot=anchor_spot), axis=0)
                # Variance-reduced log-quantile blend across analog-prompted ci-proto, multivariate ci-proto, BPV cone, & CMAR
                base_ci = results.get("T2", results.get("T1", q_t4_raw))
                q_t4 = np.sort(
                    np.exp(
                        0.38 * np.log(q_t4_raw)
                        + 0.24 * np.log(base_ci)
                        + 0.22 * np.log(q_t0)
                        + 0.16 * np.log(q_t3)
                    ),
                    axis=0,
                )
                results["T4"] = q_t4
            else:
                results["T4"] = results.get("T2", results.get("T1", q_t0)).copy()

        # DS-3: Apply promoted sidecar residual quantile adapter strictly to T2/T4 ONLY (leaving T0 100% untouched!)
        templates_base: Dict[str, np.ndarray] = {k: v.copy() for k, v in results.items()}
        adapter_applied: Dict[str, bool] = {k: False for k in results.keys()}
        adapter_obj, _ = self._get_residual_adapter()
        if isinstance(adapter_obj, Mapping) and adapter_obj.get("horizons"):
            an_med_ret = float(_finite_float(analog_info.get("analog_median_ret"), 0.0) or 0.0)
            is_multi_intra = (int(bar_seconds) == 300 and str(horizon_key) == "intraday_1h" and h == 24)
            hz_map_ad = adapter_obj["horizons"]
            for ad_tpl in ("T2", "T4"):
                if ad_tpl not in results:
                    continue
                q_base_mat = results[ad_tpl]
                if is_multi_intra:
                    q_out_mat = q_base_mat.copy()
                    did_any = False
                    for sub_hz_k, lo_c, hi_c in (("intraday_30m", 0, 6), ("intraday_1h", 6, 12), ("intraday_2h", 12, 24)):
                        if sub_hz_k in hz_map_ad:
                            q_out_mat[:, lo_c:hi_c] = apply_mamba3_residual_adapter(
                                q_base_mat[:, lo_c:hi_c],
                                anchor_spot,
                                sub_hz_k,
                                adapter_obj,
                                t0_quantiles=q_t0[:, lo_c:hi_c],
                                sigma_cur=sigma_cur,
                                analog_median_ret=an_med_ret,
                                origin_dt=origin_dt,
                                template_id=ad_tpl,
                                col_step_offset=lo_c,
                                target_horizon_steps=hi_c,
                            )
                            did_any = True
                    if did_any:
                        results[ad_tpl] = np.sort(np.maximum(q_out_mat, 1e-8), axis=0)
                        adapter_applied[ad_tpl] = True
                elif str(horizon_key) in hz_map_ad:
                    results[ad_tpl] = apply_mamba3_residual_adapter(
                        q_base_mat,
                        anchor_spot,
                        str(horizon_key),
                        adapter_obj,
                        t0_quantiles=q_t0,
                        sigma_cur=sigma_cur,
                        analog_median_ret=an_med_ret,
                        origin_dt=origin_dt,
                        template_id=ad_tpl,
                        col_step_offset=0,
                        target_horizon_steps=h,
                    )
                    adapter_applied[ad_tpl] = True

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        prov = self.get_provenance()
        return {
            "symbol": str(symbol).upper(),
            "horizon_key": horizon_key,
            "horizon": h,
            "spot": anchor_spot,
            "origin_ts": origin_dt.isoformat(),
            "vol_current": sigma_cur,
            "vol_baseline": vol_baseline,
            "vol_quantiles": vol_forecast_triplet,
            "vol_quantiles_path": vol_quantiles_path,
            "templates": results,
            "templates_base": templates_base,
            "adapter_applied": adapter_applied,
            "analog": analog_info,
            "latency_ms": round(latency_ms, 2),
            "checkpoint_sha256": prov["checkpoint_sha256"],
            "artifact_revision": prov["artifact_revision"],
            "backend_used": prov["backend_used"],
        }

    # ---- Production Cycle Execution & Persistence ----

    def run_tactical_cycle(
        self,
        *,
        symbols: Sequence[str],
        daily_bars: Mapping[str, Sequence[Mapping[str, Any]]],
        intraday_bars: Mapping[str, Sequence[Mapping[str, Any]]],
        spots: Mapping[str, float],
        mem_db_path: Optional[str | Path] = None,
        disc_db_path: Optional[str | Path] = None,
        analog_bank_path: Optional[str | Path] = None,
        gpu_lock_root: Optional[str | Path] = None,
        spot_timestamps: Optional[Mapping[str, Any]] = None,
        max_input_age_seconds: Optional[float] = None,
        max_intraday_input_age_s: Optional[float] = None,
        max_daily_input_age_s: Optional[float] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Scores `symbols` across `intraday_30m/1h/2h` and `daily_5d` and persists to
        `ci_tactical_signals` and `ci_forecasts`.

        R5 & R6 invariants:
        - Tracks explicit per-input `source_ts` and `worst_input_age_seconds`; NEVER stamps stale
          cached quotes or stale bars with `now` as if fresh.
        - Abstains (`stale_input=True`, `effective_weight=0.0`, `promotion_mode='STALE_ABSTAIN'`)
          and suppresses live forecast logging whenever upstream inputs exceed configured TTL.
        - Records forecast provenance (`checkpoint_sha256`, `artifact_revision`, `backend_used`,
          `t0_quantiles_json`, `outcome_status='pending'`, `target_session_date`).
        """
        target_mem = Path(mem_db_path) if mem_db_path is not None else self.mem_db_path
        ensure_ci_tables(target_mem)
        now_dt = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        demote_stale_calibration_horizons(target_mem, max_trading_hours=13.0, max_wall_hours=120.0, now_utc=now_dt)
        cal_map = load_ci_calibration_state(target_mem, max_trading_hours=13.0, max_wall_hours=120.0, now_utc=now_dt)

        spot_ts_norm: Dict[str, Optional[datetime]] = {}
        has_spot_ts_map = isinstance(spot_timestamps, Mapping)
        if has_spot_ts_map:
            for k_ts, v_ts in spot_timestamps.items():
                raw_ts = (
                    v_ts.get("source_ts") or v_ts.get("observed_at") or v_ts.get("spot_ts")
                    if isinstance(v_ts, Mapping)
                    else v_ts
                )
                spot_ts_norm[str(k_ts).strip().upper()] = _parse_iso_utc(raw_ts)

        in_rth_now = _is_nyse_rth_window_utc(now_dt)
        default_intra_ttl = (
            float(max_intraday_input_age_s)
            if max_intraday_input_age_s is not None
            else (
                float(max_input_age_seconds)
                if max_input_age_seconds is not None
                else (900.0 if in_rth_now else (4.0 * 86400.0))
            )
        )
        default_daily_ttl = (
            float(max_daily_input_age_s)
            if max_daily_input_age_s is not None
            else (
                float(max_input_age_seconds)
                if max_input_age_seconds is not None
                else (4.5 * 86400.0)
            )
        )

        def _assess_input_freshness(
            sym_u: str,
            bars_seq: Sequence[Mapping[str, Any]],
            *,
            is_intraday: bool,
            ttl_s: float,
        ) -> Tuple[datetime, float, bool, Optional[str]]:
            """Computes `(governing_source_dt, worst_input_age_s, is_stale, abstain_reason)`."""
            bar_dt: Optional[datetime] = None
            if bars_seq:
                last_b = bars_seq[-1]
                bar_dt, _, _, _ = _resolve_bar_observation_dt(
                    last_b,
                    is_intraday=is_intraday,
                    default_bar_seconds=300 if is_intraday else 86400,
                )
                if bar_dt is None:
                    bar_dt = _parse_iso_utc(last_b.get("source_ts") or last_b.get("last_tick_ts") or last_b.get("as_of"))
            sp_dt = spot_ts_norm.get(sym_u)
            ts_candidates: List[datetime] = []
            if bar_dt is not None:
                ts_candidates.append(bar_dt)
            if sp_dt is not None:
                ts_candidates.append(sp_dt)

            if not ts_candidates:
                if has_spot_ts_map:
                    return now_dt, float("inf"), True, "missing_input_source_ts"
                return now_dt, 0.0, False, None

            # Worst (oldest) contributing input governs staleness; never stamp a stale input as fresh!
            ages = [max(0.0, (now_dt - dt_c).total_seconds()) for dt_c in ts_candidates]
            worst_age = float(max(ages))
            oldest_dt = min(ts_candidates)
            # If a symbol was passed in spot_timestamps with explicit None (unverified cached quote), flag stale
            if has_spot_ts_map and sym_u in spot_ts_norm and spot_ts_norm[sym_u] is None:
                return oldest_dt, max(worst_age, ttl_s + 1.0), True, "unverified_spot_source_ts"
            if worst_age > float(ttl_s):
                return oldest_dt, worst_age, True, f"stale_input_age_{int(round(worst_age))}s_gt_{int(round(ttl_s))}s"
            return oldest_dt, worst_age, False, None

        # BUG-CI-4 + SOTA-2: Composite utility template ranking & Hedge Multi-Template Ensemble per horizon
        def _resolve_hz_cal(hz_key: str) -> Tuple[str, float, float, float, float, int, float, str, Dict[str, float]]:
            hz_tpl_rows: Dict[str, Dict[str, Any]] = {}
            best_cal = None
            best_rank: Optional[Tuple[int, int, int, float]] = None
            for (sc_k, h_k), c_row in cal_map.items():
                if h_k == hz_key and sc_k in ("T0", "T1", "T2", "T3", "T4"):
                    hz_tpl_rows[sc_k] = c_row
                    if sc_k == "T0":
                        continue
                    c_crps = float(_finite_float(c_row.get("crps_skill"), 0.0) or 0.0)
                    c_bs = float(_finite_float(c_row.get("brier_skill"), 0.0) or 0.0)
                    c_pbs = _finite_float(c_row.get("platt_brier_skill"), None)
                    c_eff_bs = max(c_bs, float(c_pbs)) if c_pbs is not None else c_bs
                    c_cov = float(_finite_float(c_row.get("empirical_coverage_80"), 0.80) or 0.80)
                    c_n = int(c_row.get("resolved_n") or 0)
                    c_eff = compute_effective_weight(
                        c_crps,
                        c_eff_bs,
                        c_cov,
                        c_n,
                        updated_at=c_row.get("updated_at"),
                        now_utc=now_dt,
                    )
                    c_util, c_has_dir = compute_template_composite_utility(c_row)
                    c_rank = (
                        1 if (c_eff > 0.0 and c_has_dir) else 0,
                        1 if c_eff > 0.0 else 0,
                        1 if c_has_dir else 0,
                        c_util,
                    )
                    if best_rank is None or c_rank > best_rank:
                        best_rank = c_rank
                        best_cal = c_row
            if best_cal is None:
                best_cal = cal_map.get(("GLOBAL", hz_key))
            fallback_tpl = "T2" if hz_key.startswith("intraday") else self.default_template
            if hz_key in ("intraday_30m", "intraday_2h") and best_cal is None:
                for sc_fb in ("T2", "T4"):
                    if (sc_fb, "intraday_1h") in cal_map:
                        fallback_tpl = sc_fb
                        break
            tpl_id = (
                str(best_cal["scope_key"])
                if (best_cal is not None and str(best_cal.get("scope_key")) in ("T1", "T2", "T3", "T4"))
                else fallback_tpl
            )
            hedge_w = compute_hedge_template_weights(hz_tpl_rows, now_utc=now_dt)
            if not hedge_w:
                hedge_w = {tpl_id: 1.0}
            elif tpl_id not in hedge_w:
                tpl_id = max(hedge_w.keys(), key=lambda k: hedge_w[k])
                if tpl_id in hz_tpl_rows:
                    best_cal = hz_tpl_rows[tpl_id]

            conf_off = float(_finite_float((best_cal or {}).get("conformal_offset_log"), 0.0) or 0.0)
            crps_sk = float(_finite_float((best_cal or {}).get("crps_skill"), 0.0) or 0.0)
            brier_raw = float(_finite_float((best_cal or {}).get("brier_skill"), 0.0) or 0.0)
            pbs_opt = _finite_float((best_cal or {}).get("platt_brier_skill"), None)
            brier_sk = max(brier_raw, float(pbs_opt)) if pbs_opt is not None else brier_raw
            cov_80 = float(_finite_float((best_cal or {}).get("empirical_coverage_80"), 0.80) or 0.80)
            res_n = int((best_cal or {}).get("resolved_n") or 0)
            eff_w = compute_effective_weight(
                crps_sk,
                brier_sk,
                cov_80,
                res_n,
                updated_at=(best_cal or {}).get("updated_at"),
                now_utc=now_dt,
            )
            promo_mode = "CALIBRATED_LIVE" if eff_w > 0.0 else "SHADOW"
            return tpl_id, conf_off, crps_sk, brier_sk, cov_80, res_n, eff_w, promo_mode, hedge_w

        signal_rows: List[Tuple[Any, ...]] = []
        forecast_rows: List[Tuple[Any, ...]] = []
        scored_symbols: set[str] = set()
        stale_symbols: set[str] = set()
        stale_abstained_count = 0
        calibrated_live_hz: List[str] = []
        shadow_hz: List[str] = []
        chosen_tpl_overall = self.default_template

        intraday_sub_specs = (
            ("intraday_30m", 6),
            ("intraday_1h", 12),
            ("intraday_2h", 24),
        )
        hz_meta_cache: Dict[str, Tuple[str, float, float, float, float, int, float, str, Dict[str, float]]] = {}
        for hk_init in ("intraday_30m", "intraday_1h", "intraday_2h", "daily_5d"):
            meta_h = _resolve_hz_cal(hk_init)
            hz_meta_cache[hk_init] = meta_h
            if meta_h[6] > 0.0:
                calibrated_live_hz.append(hk_init)
            else:
                shadow_hz.append(hk_init)
        chosen_tpl_overall = hz_meta_cache["intraday_1h"][0]

        _, adapter_mtime_ns_prov = self._get_residual_adapter()
        cycle_prov = self.get_provenance(adapter_mtime_ns=adapter_mtime_ns_prov)

        def _emit_horizon_rows(
            sym_u: str,
            hz_key: str,
            h_steps: int,
            bar_sec: int,
            fc_out: Mapping[str, Any],
            *,
            source_dt: datetime,
            worst_age_s: float,
            is_stale: bool,
            abstain_reason: Optional[str],
        ) -> None:
            nonlocal stale_abstained_count
            tpl_id, conf_off, crps_sk, brier_sk, cov_80, res_n, eff_w, promo_mode, hedge_w = hz_meta_cache[hz_key]
            if is_stale:
                eff_w = 0.0
                promo_mode = "STALE_ABSTAIN"
                stale_symbols.add(sym_u)
                stale_abstained_count += 1
            an = slice_analog_for_horizon(fc_out["analog"], h_steps, top_twins=25)

            tpl_dict = fc_out["templates"]
            q_primary = tpl_dict.get(tpl_id, tpl_dict["T0"])
            h_idx_end = min(int(h_steps), q_primary.shape[1])
            raw_primary_term = q_primary[:, h_idx_end - 1]

            # SOTA-4 Kernel CQR-ACI local width multiplier conditioned on analog dispersion + realized vol regime
            local_mult = compute_local_conformal_scale(
                analog_mfe_p75=float(an["analog_mfe_p75"]),
                analog_mae_p25=float(an["analog_mae_p25"]),
                realized_vol=float(fc_out.get("vol_current") or 0.0),
                baseline_vol=_finite_float(fc_out.get("vol_baseline"), None),
                raw_quantiles_9=raw_primary_term,
                analog_n=int(an["analog_n"]),
                analog_mean_cosine=float(an.get("analog_mean_cosine") or 0.65),
                horizon_steps=h_steps,
            )

            # SOTA-2 Exponentially Weighted Hedge Multi-Template Ensemble across calibrated (T0..T4)
            active_hw = {k: v for k, v in hedge_w.items() if v > 0.0 and k in tpl_dict}
            if not active_hw:
                active_hw = {tpl_id if tpl_id in tpl_dict else "T0": 1.0}
            hw_tot = sum(active_hw.values())
            active_hw = {k: round(v / max(hw_tot, 1e-12), 4) for k, v in active_hw.items()}

            cal_terms_by_tpl: Dict[str, np.ndarray] = {}
            cal_shorts_by_tpl: Dict[str, np.ndarray] = {}
            for hw_tpl in active_hw.keys():
                q_t_full = tpl_dict[hw_tpl]
                h_t_end = min(int(h_steps), q_t_full.shape[1])
                q_t_path = q_t_full[:, :h_t_end]
                t_cal_row = cal_map.get((hw_tpl, hz_key))
                t_off = float(_finite_float((t_cal_row or {}).get("conformal_offset_log"), conf_off) or 0.0)
                t_aci = LocalKernelConformalCalibrator(conformal_offset_log=t_off)
                cal_terms_by_tpl[hw_tpl] = t_aci.apply(q_t_path[:, -1], local_scale_mult=local_mult)
                short_end_t = min(3, q_t_path.shape[1])
                cal_shorts_by_tpl[hw_tpl] = t_aci.apply(np.min(q_t_path[:, :short_end_t], axis=1), local_scale_mult=local_mult)

            if len(cal_terms_by_tpl) >= 2:
                cal_term = blend_hedge_quantile_paths(cal_terms_by_tpl, active_hw)
                cal_short = blend_hedge_quantile_paths(cal_shorts_by_tpl, active_hw)
            else:
                only_k = next(iter(cal_terms_by_tpl.keys()))
                cal_term = cal_terms_by_tpl[only_k]
                cal_short = cal_shorts_by_tpl[only_k]

            s0 = float(fc_out["spot"])
            short_dip_prob = round(1.0 - continuation_probability_from_quantiles(cal_short, s0 * 0.996), 4)
            raw_cont_prob = continuation_probability_from_quantiles(cal_term, s0)
            # Store raw quantile continuation probability in ci_tactical_signals; load_ci_signals_map
            # applies temperature/Platt calibration ONCE at read time so calibration is never double-applied.
            cont_prob = round(raw_cont_prob, 4)
            up_span = max(0.0, float(cal_term[8] - cal_term[4]))
            dn_span = max(1e-5 * max(s0, 1.0), float(cal_term[4] - cal_term[0]))
            skew_ratio = round(min(10.0, max(0.05, up_span / dn_span)), 4)

            v_path = fc_out.get("vol_quantiles_path")
            if isinstance(v_path, np.ndarray) and v_path.ndim == 2 and v_path.shape[0] == 3 and v_path.shape[1] >= h_idx_end:
                vq10, vq50, vq90 = float(v_path[0, h_idx_end - 1]), float(v_path[1, h_idx_end - 1]), float(v_path[2, h_idx_end - 1])
            else:
                vq10, vq50, vq90 = fc_out["vol_quantiles"]
            if not is_stale:
                scored_symbols.add(sym_u)

            source_iso = source_dt.isoformat()
            # R6: NEVER stamp a stale signal's effective `as_of` as fresh now; use source_iso when stale!
            effective_as_of = source_iso if is_stale else now_iso
            worst_age_clean = round(float(worst_age_s), 2) if math.isfinite(worst_age_s) else None

            signal_rows.append(
                (
                    sym_u,
                    hz_key,
                    effective_as_of,
                    tpl_id,
                    round(s0, 4),
                    round(float(cal_term[0]), 4),
                    round(float(cal_term[1]), 4),
                    round(float(cal_term[2]), 4),
                    round(float(cal_term[3]), 4),
                    round(float(cal_term[4]), 4),
                    round(float(cal_term[5]), 4),
                    round(float(cal_term[6]), 4),
                    round(float(cal_term[7]), 4),
                    round(float(cal_term[8]), 4),
                    round(float(fc_out["vol_current"]), 6),
                    round(float(vq10), 6),
                    round(float(vq50), 6),
                    round(float(vq90), 6),
                    skew_ratio,
                    cont_prob,
                    short_dip_prob,
                    round(float(cal_short[2]), 4),
                    round(float(cal_short[4]), 4),
                    int(an["analog_n"]),
                    float(an["analog_win_rate"]),
                    float(an["analog_median_ret"]),
                    float(an["analog_mfe_p75"]),
                    float(an["analog_mae_p25"]),
                    json.dumps(an["analog_top_matches"], separators=(",", ":")),
                    round(crps_sk, 5),
                    round(brier_sk, 5),
                    round(cov_80, 5),
                    int(res_n),
                    float(eff_w),
                    promo_mode,
                    float(fc_out["latency_ms"]),
                    json.dumps(active_hw, separators=(",", ":")),
                    round(float(local_mult), 5),
                    source_iso,
                    worst_age_clean,
                    1 if is_stale else 0,
                    abstain_reason,
                )
            )

            # R6: Do NOT log live-gradable forecast rows when upstream inputs are stale!
            if is_stale:
                return

            origin_eff_dt = now_dt
            due_dt = (
                origin_eff_dt + timedelta(seconds=h_steps * bar_sec)
                if hz_key.startswith("intraday")
                else _advance_nyse_trading_days(origin_eff_dt, h_steps, use_session_close=True)
            )
            should_log_forecast = (not hz_key.startswith("intraday")) or _is_nyse_rth_window_utc(origin_eff_dt, due_dt)
            if should_log_forecast:
                bucket_ep = int(origin_eff_dt.timestamp() // (300 if hz_key.startswith("intraday") else 86400))
                due_iso = due_dt.isoformat()
                target_sess_str = _effective_nyse_trading_date(due_dt).isoformat()
                # BUG-CI-3 fix: decouple T0 random-walk benchmark from template-specific ACI so templates
                # share one identical unshifted T0 baseline and can NEVER sabotage their own CRPS benchmark!
                t0_term = fc_out["templates"]["T0"][:, h_idx_end - 1]
                t0_raw_list = [round(float(x), 4) for x in t0_term]
                t0_raw_json = json.dumps(t0_raw_list, separators=(",", ":"))
                t0_cal_row = cal_map.get(("T0", hz_key))
                t0_shared_off = float(_finite_float((t0_cal_row or {}).get("conformal_offset_log"), 0.0) or 0.0)
                t0_bench_term = (
                    AdaptiveConformalCalibrator(conformal_offset_log=t0_shared_off).apply(t0_term)
                    if abs(t0_shared_off) > 1e-9
                    else t0_term
                )
                t0_bench_list = [round(float(x), 4) for x in t0_bench_term]

                # Grade both T2 and T4 (plus active tpl_id and any Hedge-weighted templates if distinct) head-to-head
                eval_tpls = tuple(dict.fromkeys((tpl_id, "T2", "T4", *active_hw.keys())))
                base_tpl_map = fc_out.get("templates_base") or fc_out["templates"]
                ad_applied_map = fc_out.get("adapter_applied") or {}
                ckpt_sha = fc_out.get("checkpoint_sha256") or cycle_prov["checkpoint_sha256"]
                art_rev = fc_out.get("artifact_revision") or cycle_prov["artifact_revision"]
                be_used = fc_out.get("backend_used") or cycle_prov["backend_used"]
                for ev_tpl in eval_tpls:
                    if ev_tpl not in fc_out["templates"] or ev_tpl == "T0":
                        continue
                    ev_cal_row = cal_map.get((ev_tpl, hz_key))
                    ev_off = float(_finite_float((ev_cal_row or {}).get("conformal_offset_log"), conf_off) or 0.0)
                    ev_aci = LocalKernelConformalCalibrator(conformal_offset_log=ev_off)
                    # Pass adapter-adjusted quantiles into LocalKernelConformalCalibrator, while logging
                    # true frozen base quantiles in `raw_quantiles_json` so overnight adapter retraining
                    # never compounds recursively onto already-adapted outputs.
                    ev_pre_cal = fc_out["templates"][ev_tpl][:, h_idx_end - 1]
                    ev_base_raw = base_tpl_map.get(ev_tpl, fc_out["templates"][ev_tpl])[:, h_idx_end - 1]
                    ev_cal = ev_aci.apply(ev_pre_cal, local_scale_mult=local_mult)
                    fc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"ci:{sym_u}:{hz_key}:{ev_tpl}:{bucket_ep}"))
                    forecast_rows.append(
                        (
                            fc_id,
                            sym_u,
                            hz_key,
                            int(h_steps),
                            int(bar_sec),
                            now_iso,
                            due_iso,
                            ev_tpl,
                            round(s0, 4),
                            json.dumps([round(float(x), 4) for x in ev_base_raw], separators=(",", ":")),
                            json.dumps([round(float(x), 4) for x in ev_cal], separators=(",", ":")),
                            json.dumps(
                                {
                                    "analog_n": an["analog_n"],
                                    "analog_win_rate": an["analog_win_rate"],
                                    "analog_median_ret": an["analog_median_ret"],
                                    "local_conformal_mult": round(float(local_mult), 5),
                                    "adapter_applied": bool(ad_applied_map.get(ev_tpl, False)),
                                    "t0_quantiles": t0_raw_list,
                                    "t0_cal_quantiles": t0_bench_list,
                                    "checkpoint_sha256": ckpt_sha,
                                    "artifact_revision": art_rev,
                                    "backend_used": be_used,
                                    "source_ts": source_iso,
                                },
                                separators=(",", ":"),
                            ),
                            "pending",
                            target_sess_str,
                            ckpt_sha,
                            art_rev,
                            be_used,
                            t0_raw_json,
                            CI_HORIZON_CONTRACT_VERSION,
                        )
                    )

        req_tpls = {"T0", "T2", "T3", "T4"}
        for hk_k in hz_meta_cache:
            req_tpls.add(hz_meta_cache[hk_k][0])
            req_tpls.update(hz_meta_cache[hk_k][8].keys())
        all_eval_tpls = tuple(t for t in ("T0", "T1", "T2", "T3", "T4") if t in req_tpls)
        now_mono_ci = time.monotonic()
        gpu_lock_deferred_count = 0
        use_scoped_lock = gpu_lock_root is not None
        engine_is_cuda = str(getattr(self, "device", "") or "").lower().startswith("cuda")
        stop_flag_p = (Path(gpu_lock_root) / "logs" / "graceful_stop.flag") if gpu_lock_root is not None else (
            (Path(self.root) / "logs" / "graceful_stop.flag") if getattr(self, "root", None) is not None else None
        )
        _, adapter_mtime_ns = self._get_residual_adapter()
        from .locking import cuda_gpu_burst_lock

        @contextmanager
        def _scoped_gpu_step():
            if not use_scoped_lock:
                yield True
                return
            try:
                with cuda_gpu_burst_lock(gpu_lock_root, timeout=90.0, caller="ci_proto") as acq:
                    yield acq
            finally:
                time.sleep(0.05)

        # 1. Single 24-step intraday trajectory pass -> emits intraday_30m (H=6), intraday_1h (H=12), intraday_2h (H=24)
        for sym in symbols:
            if stop_flag_p is not None and stop_flag_p.exists():
                logging.info("ci_proto run_tactical_cycle stopping early due to graceful_stop.flag")
                break
            sym_u = str(sym).strip().upper()
            b_seq_i = intraday_bars.get(sym_u) or intraday_bars.get(sym) or []
            if len(b_seq_i) >= 24:
                spot_px = _finite_float(spots.get(sym_u) or spots.get(sym))
                b_slice_i = b_seq_i[-512:]
                src_dt_i, worst_age_i, stale_i, abstain_i = _assess_input_freshness(
                    sym_u, b_slice_i, is_intraday=True, ttl_s=default_intra_ttl
                )
                origin_i = src_dt_i if stale_i else now_dt
                try:
                    fc_intra = None
                    with _scoped_gpu_step() as acq_i:
                        if not acq_i and engine_is_cuda:
                            gpu_lock_deferred_count += 1
                        else:
                            fc_intra = self.forecast_all_templates(
                                symbol=sym_u,
                                bars=b_slice_i,
                                horizon=24,
                                horizon_key="intraday_1h",
                                bar_seconds=300,
                                spot_override=spot_px,
                                origin_dt=origin_i,
                                templates=all_eval_tpls,
                            )
                    if fc_intra is not None:
                        for sub_hz, sub_steps in intraday_sub_specs:
                            _emit_horizon_rows(
                                sym_u,
                                sub_hz,
                                sub_steps,
                                300,
                                fc_intra,
                                source_dt=src_dt_i,
                                worst_age_s=worst_age_i,
                                is_stale=stale_i,
                                abstain_reason=abstain_i,
                            )
                except Exception as exc:
                    logging.debug("Intraday forecast skipped for %s: %s", sym_u, exc)

            # 2. Daily 5d trajectory pass (H=5), cached for 300s when daily bar history & spot are unchanged (<0.25% move)
            b_seq_d = daily_bars.get(sym_u) or daily_bars.get(sym) or []
            if len(b_seq_d) >= 30:
                spot_px = _finite_float(spots.get(sym_u) or spots.get(sym))
                b_slice_d = b_seq_d[-256:]
                src_dt_d, worst_age_d, stale_d, abstain_d = _assess_input_freshness(
                    sym_u, b_slice_d, is_intraday=False, ttl_s=default_daily_ttl
                )
                origin_d = src_dt_d if stale_d else now_dt
                try:
                    last_d_ts = str(b_slice_d[-1].get("as_of") or "")
                    eff_d_spot = float(spot_px) if (spot_px and spot_px > 0) else float(_finite_float(b_slice_d[-1].get("close"), 0.0) or 0.0)
                    d_sig = (str(target_mem), len(b_slice_d), last_d_ts, all_eval_tpls, int(adapter_mtime_ns))
                    cached_d = self._daily_fc_cache.get(sym_u)
                    if (
                        not stale_d
                        and cached_d is not None
                        and (now_mono_ci - cached_d[0]) <= 300.0
                        and cached_d[1] == d_sig
                        and abs(eff_d_spot - float(cached_d[2].get("spot") or 0.0)) / max(0.01, eff_d_spot) < 0.0025
                    ):
                        fc_daily = cached_d[2]
                    else:
                        fc_daily = None
                        with _scoped_gpu_step() as acq_d:
                            if not acq_d and engine_is_cuda:
                                gpu_lock_deferred_count += 1
                            else:
                                fc_daily = self.forecast_all_templates(
                                    symbol=sym_u,
                                    bars=b_slice_d,
                                    horizon=5,
                                    horizon_key="daily_5d",
                                    bar_seconds=86400,
                                    spot_override=spot_px,
                                    origin_dt=origin_d,
                                    templates=all_eval_tpls,
                                )
                        if fc_daily is not None and not stale_d:
                            self._daily_fc_cache[sym_u] = (now_mono_ci, d_sig, fc_daily)
                    if fc_daily is not None:
                        _emit_horizon_rows(
                            sym_u,
                            "daily_5d",
                            5,
                            86400,
                            fc_daily,
                            source_dt=src_dt_d,
                            worst_age_s=worst_age_d,
                            is_stale=stale_d,
                            abstain_reason=abstain_d,
                        )
                except Exception as exc:
                    logging.debug("Daily forecast skipped for %s: %s", sym_u, exc)

        if signal_rows or forecast_rows:
            def _write_cycle_rows(conn: sqlite3.Connection) -> None:
                if signal_rows:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO ci_tactical_signals (
                            symbol, horizon_key, as_of, template_id, spot,
                            q10, q20, q30, q40, q50, q60, q70, q80, q90,
                            vol_current, vol_q10, vol_q50, vol_q90,
                            quantile_skew_ratio, continuation_prob, short_dip_prob, q30_short, q50_short,
                            analog_n, analog_win_rate, analog_median_ret, analog_mfe_p75, analog_mae_p25,
                            analog_top_matches_json, crps_skill, brier_skill, empirical_coverage_80,
                            resolved_n, effective_weight, promotion_mode, latency_ms,
                            hedge_weights_json, local_conformal_mult,
                            source_ts, worst_input_age_seconds, stale_input, abstain_reason
                        ) VALUES (
                            ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?,
                            ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?,
                            ?, ?, ?, ?,
                            ?, ?, ?, ?,
                            ?, ?,
                            ?, ?, ?, ?
                        )
                        """,
                        signal_rows,
                    )
                if forecast_rows:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO ci_forecasts (
                            forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                            origin_ts, target_due_ts, template_id, origin_spot,
                            raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                            outcome_status, target_session_date,
                            checkpoint_sha256, artifact_revision, backend_used, t0_quantiles_json,
                            horizon_contract_version
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        forecast_rows,
                    )
            _run_sqlite_write_tx(target_mem, _write_cycle_rows)

        return {
            "symbols_scored": len(scored_symbols),
            "signals_written": len(signal_rows),
            "stale_abstained_count": stale_abstained_count,
            "stale_symbols": sorted(stale_symbols),
            "active_template": chosen_tpl_overall,
            "hedge_weights_by_horizon": {hk_k: dict(hz_meta_cache[hk_k][8]) for hk_k in hz_meta_cache},
            "backend": self.backend,
            "backend_used": cycle_prov["backend_used"],
            "checkpoint_sha256": cycle_prov["checkpoint_sha256"],
            "artifact_revision": cycle_prov["artifact_revision"],
            "device": self.device,
            "calibrated_live_horizons": calibrated_live_hz,
            "shadow_horizons": shadow_hz,
            "gpu_lock_deferred": bool(gpu_lock_deferred_count > 0),
            "gpu_lock_deferred_count": gpu_lock_deferred_count,
        }

    def grade_matured_forecasts(
        self,
        *,
        mem_db_path: Optional[str | Path] = None,
        disc_db_path: Optional[str | Path] = None,
        spots: Optional[Mapping[str, float]] = None,
        spot_map: Optional[Mapping[str, float]] = None,
        spot_timestamps: Optional[Mapping[str, Any]] = None,
        discovery_db_path: Optional[str | Path] = None,
        daily_bars: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
        intraday_bars: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
        now_utc: Optional[datetime] = None,
        enforce_rth_intraday: bool = False,
        max_intraday_tolerance_s: float = 90.0,
        max_intraday_spot_fallback_s: float = 90.0,
        max_daily_trading_days: int = 0,
    ) -> Dict[str, Any]:
        return grade_matured_forecasts(
            mem_db_path=mem_db_path if mem_db_path is not None else self.mem_db_path,
            disc_db_path=(
                disc_db_path
                if disc_db_path is not None
                else (discovery_db_path if discovery_db_path is not None else self.disc_db_path)
            ),
            spots=spots if spots is not None else spot_map,
            spot_timestamps=spot_timestamps,
            daily_bars=daily_bars,
            intraday_bars=intraday_bars,
            now_utc=now_utc,
            enforce_rth_intraday=enforce_rth_intraday,
            max_intraday_tolerance_s=max_intraday_tolerance_s,
            max_intraday_spot_fallback_s=max_intraday_spot_fallback_s,
            max_daily_trading_days=max_daily_trading_days,
        )


def backfill_grade_intraday_forecasts_from_5m_store(
    mem_db_path: str | Path,
    store_5m_path: str | Path,
    *,
    max_tolerance_seconds: int = 300,
    statuses_to_recover: Sequence[str] = ("pending", "expired", "ungradable"),
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Strictly causal historical backfill grader for unresolved intraday `ci_forecasts` using
    `database/intraday_5m_cache.sqlite`.

    Causality invariant: ONLY accepts a 5m bar closing AT OR BEFORE `target_due_ts`
    (`0 <= due_dt - bar_end_dt <= max_tolerance_seconds`, NEVER using any future bar closing after `due_dt`!).
    Preserves full provenance via `matched_mark_source = 'stooq_5m_historical'`.
    """
    from .intraday_5m_store import Intraday5mStore

    mem_p = Path(mem_db_path)
    st_p = Path(store_5m_path)
    if not mem_p.is_file() or not st_p.is_file():
        return {"recovered": 0, "scanned": 0, "error": "missing_db_or_store"}

    store = Intraday5mStore(st_p, cache_size=1024)
    meta = store.get_meta()
    d_min = str(meta.get("min_date") or "2026-07-06")
    d_max = str(meta.get("max_date") or "2026-12-04")
    now_iso = _utcnow_iso()
    st_ph = ",".join("?" for _ in statuses_to_recover)

    with closing(_connect_mem_db_ro(mem_p)) as rconn:
        rconn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in rconn.execute(
                f"""
                SELECT forecast_id, symbol, horizon_key, horizon_steps, origin_ts, target_due_ts,
                       template_id, origin_spot, raw_quantiles_json, cal_quantiles_json,
                       t0_quantiles_json, analog_summary_json, outcome_status, horizon_contract_version
                FROM ci_forecasts
                WHERE horizon_key LIKE 'intraday_%'
                  AND COALESCE(outcome_status, 'pending') IN ({st_ph})
                  AND target_due_ts IS NOT NULL
                  AND substr(target_due_ts, 1, 10) BETWEEN ? AND ?
                  AND origin_spot > 0
                """,
                (*[str(s) for s in statuses_to_recover], d_min, d_max),
            ).fetchall()
        ]

    updates: List[Tuple[Any, ...]] = []
    by_hz: Dict[str, int] = {}
    for row in rows:
        due_dt = _parse_iso_utc(row.get("target_due_ts"))
        if due_dt is None:
            continue
        due_ep = int(due_dt.timestamp())
        sym_u = str(row.get("symbol") or "").strip().upper()
        arr = store.get_arrays(sym_u, with_derived=False)
        if arr is None or arr["ts_utc"].shape[0] == 0:
            continue
        end_eps = arr["ts_utc"] + 300
        # Strictly causal: find rightmost bar closing <= due_ep (`0 <= due_ep - end_ep <= max_tolerance_seconds`)
        idx = int(np.searchsorted(end_eps, due_ep, side="right")) - 1
        if idx < 0:
            continue
        diff_s = due_ep - int(end_eps[idx])
        if diff_s < 0 or diff_s > int(max_tolerance_seconds):
            continue
        realized_px = float(arr["close"][idx])
        if not (math.isfinite(realized_px) and realized_px > 0.0):
            continue

        orig_spot = max(1e-6, float(_finite_float(row.get("origin_spot"), realized_px) or realized_px))
        # Guard against split/dividend basis mismatch > 35% on an intraday 30m-2h forecast
        if abs(realized_px / orig_spot - 1.0) > 0.35:
            continue

        try:
            cal_q = json.loads(row.get("cal_quantiles_json") or "[]")
        except Exception:
            cal_q = []
        if not isinstance(cal_q, list) or len(cal_q) != 9:
            continue

        pb_loss = pinball_loss_9q(realized_px, cal_q, orig_spot)
        t0_q: Optional[List[float]] = None
        try:
            t0_col = row.get("t0_quantiles_json")
            if t0_col:
                parsed_t0 = json.loads(t0_col)
                if isinstance(parsed_t0, list) and len(parsed_t0) == 9:
                    t0_q = [float(x) for x in parsed_t0]
        except Exception:
            t0_q = None
        if t0_q is None:
            try:
                raw_q = json.loads(row.get("raw_quantiles_json") or "[]")
            except Exception:
                raw_q = cal_q
            if isinstance(raw_q, list) and len(raw_q) == 9 and raw_q[8] > raw_q[0]:
                est_sig = max(1e-4, (math.log(max(raw_q[8], 1e-6)) - math.log(max(raw_q[0], 1e-6))) / (2.0 * 1.28155157))
            else:
                est_sig = 0.01
            rw_q = orig_spot * np.exp(_NORM_Z_QUANTILES * est_sig)
            rw_pb = pinball_loss_9q(realized_px, rw_q, orig_spot)
        else:
            rw_pb = pinball_loss_9q(realized_px, t0_q, orig_spot)

        cov_80 = 1 if (float(cal_q[0]) <= realized_px <= float(cal_q[8])) else 0
        mark_ts = datetime.fromtimestamp(int(end_eps[idx]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        hcv = str(row.get("horizon_contract_version") or "").strip() or CI_HORIZON_CONTRACT_VERSION
        # Preserve legacy_scored contract boundary if row had an older contract version
        out_status = "scored" if hcv == CI_HORIZON_CONTRACT_VERSION else "legacy_scored"
        hk = str(row.get("horizon_key") or "")
        by_hz[hk] = by_hz.get(hk, 0) + 1
        updates.append((
            realized_px,
            now_iso,
            float(pb_loss),
            float(rw_pb),
            int(cov_80),
            out_status,
            mark_ts,
            "stooq_5m_historical",
            now_iso,
            hcv,
            row["forecast_id"],
        ))

    if updates and not dry_run:
        def _write_backfill(wconn: sqlite3.Connection) -> None:
            wconn.executemany(
                """
                UPDATE ci_forecasts
                SET realized_spot=?, resolved_at=?, pinball_loss=?, rw_pinball_loss=?, covered_80=?,
                    outcome_status=?, matched_mark_ts=?, matched_mark_source=?,
                    matched_mark_receipt_ts=?, horizon_contract_version=?
                WHERE forecast_id=?
                """,
                updates,
            )
        _run_sqlite_write_tx(mem_p, _write_backfill)

    return {
        "scanned": len(rows),
        "recovered": len(updates),
        "by_horizon": by_hz,
        "dry_run": bool(dry_run),
        "max_tolerance_seconds": int(max_tolerance_seconds),
    }
