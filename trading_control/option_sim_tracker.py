"""Pre-trade option simulation anchoring, live held sim-vs-reality calculus, and closed-loop Bayesian Ridge calibration."""
from __future__ import annotations

import json
import math
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zoneinfo

import numpy as np

from .calendar import get_nyse_early_close_time, is_nyse_holiday
from .types import parse_timestamp, utcnow

_NY_TZ = zoneinfo.ZoneInfo("America/New_York")
_TRADING_HOURS_PER_YEAR = 252.0 * 6.5  # 1,638 regular-session hours/year
# Exact variance-clock annualizer matching effective_trading_hours_elapsed:
# 252 trading days * (6.5h RTH * 1.0 + 17.5h weekday off-hours * 0.15) = 2,299.5 eff hrs/yr (Sat/Sun = 0.0x)
_VARIANCE_HOURS_PER_YEAR = 252.0 * (6.5 + 17.5 * 0.15)
_LAST_PRUNE_MONO: float = 0.0
SAFE_HAVEN_TREASURY_SYMBOLS = frozenset({"TLT", "IEF", "SHY", "BND", "AGG", "TMF"})
_NON_REASON_STRATEGY_LABELS = frozenset({
    "long_call",
    "long_put",
    "short_call",
    "short_put",
    "call",
    "put",
    "level2_option",
    "option",
    "options_momentum_breakout",
    "close",
    "closed",
    "filled",
    "executed",
    "partially_filled",
    "cancelled",
    "canceled",
    "none",
    "null",
    "",
})


def _is_meaningful_exit_reason(val: Optional[str]) -> bool:
    if val is None:
        return False
    cleaned = str(val).strip().lower()
    if not cleaned or cleaned in _NON_REASON_STRATEGY_LABELS:
        return False
    stripped = cleaned.replace("protection_", "").strip()
    return bool(stripped) and stripped not in _NON_REASON_STRATEGY_LABELS


def normalize_exit_reason(
    raw_reason: Optional[str],
    *,
    existing_reason: Optional[str] = None,
    trajectory_action: Optional[str] = None,
    realized_pnl: Optional[float] = None,
    entry_price: Optional[float] = None,
    exit_price: Optional[float] = None,
    mfe_pct: Optional[float] = None,
) -> str:
    """
    Preserves true lifecycle exit reasons (e.g. sim_peak_harvest, sim_divergence_stop,
    stop_loss, trailing_take_profit, expiration_defense) and prevents broker strategy
    labels ('long_call', 'long_put') or generic 'closed' from overwriting exit_reason.
    """
    if _is_meaningful_exit_reason(raw_reason):
        return str(raw_reason).strip()
    if _is_meaningful_exit_reason(existing_reason):
        return str(existing_reason).strip()
    traj_act = str(trajectory_action or "").strip()
    if traj_act in ("sim_peak_harvest", "sim_divergence_stop", "opportunity_cost_rotation"):
        return traj_act
    pnl_v = _finite_opt(realized_pnl)
    en_px = _finite_opt(entry_price)
    ex_px = _finite_opt(exit_price)
    if (pnl_v is not None and pnl_v > 0.0) or (
        pnl_v is None and en_px is not None and ex_px is not None and ex_px > en_px
    ):
        if mfe_pct is not None and _finite(mfe_pct, 0.0) >= 30.0:
            return "trailing_take_profit"
        return "profit_harvest"
    if (pnl_v is not None and pnl_v < 0.0) or (
        pnl_v is None and en_px is not None and ex_px is not None and ex_px < en_px
    ):
        return "stop_loss"
    return "position_closed"


def _finite(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _finite_opt(val: Any) -> Optional[float]:
    try:
        if val is None or val == "":
            return None
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Acklam rational approximation for standard normal inverse CDF (max error < 1.15e-9)."""
    q_in = min(1.0 - 1e-12, max(1e-12, float(p)))
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if q_in < p_low:
        q = math.sqrt(-2.0 * math.log(q_in))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    if q_in <= p_high:
        q = q_in - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - q_in))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    )


def implied_spot_from_bs_delta(
    strike: float,
    iv: float,
    dte_days: float,
    delta: float,
    option_type: str = "call",
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.0,
) -> float:
    """Recovers implied underlying spot price from Black-Scholes-Merton delta when historical spot wasn't persisted."""
    k = max(0.01, _finite(strike, 10.0))
    sigma = max(0.05, _finite(iv, 0.35))
    t_yrs = max(1.0 / 365.0, _finite(dte_days, 14.0) / 365.0)
    q_eff = max(0.0, min(0.15, _finite(dividend_yield, 0.0)))
    exp_q = math.exp(q_eff * t_yrs)
    opt_t = str(option_type or "call").lower()
    raw_d = _finite(delta, 0.0)
    if abs(raw_d) < 1e-4:
        raw_d = 0.50 if opt_t.startswith("c") else -0.50
    prob = (raw_d * exp_q) if opt_t.startswith("c") else (raw_d * exp_q + 1.0)
    prob = min(0.995, max(0.005, prob))
    d1 = norm_ppf(prob)
    ln_sk = d1 * sigma * math.sqrt(t_yrs) - (float(risk_free_rate) - q_eff + 0.5 * sigma * sigma) * t_yrs
    ln_sk = min(1.25, max(-1.25, ln_sk))
    return round(k * math.exp(ln_sk), 4)


def get_anchor_exposure_start_ts(anchor: Optional[Dict[str, Any]]) -> Optional[str]:
    """Returns exposure holding-clock start timestamp: strictly prefers `first_fill_ts`
    over `entry_ts`/`submitted_ts` so order submission/resting wait time is never counted as exposure."""
    if not isinstance(anchor, dict):
        return None
    for k in ("first_fill_ts", "entry_ts", "submitted_ts"):
        v = str(anchor.get(k) or "").strip()
        if v:
            return v
    return None


def regular_trading_hours_elapsed(entry_ts: str, now_dt: Optional[datetime] = None) -> float:
    """R12 calendar-aware pure regular trading hours elapsed between `entry_ts` and `now_dt`.

    Uses `trading_control.calendar` (`is_nyse_holiday`, `get_nyse_early_close_time`):
    - Weekends and full NYSE holidays (e.g. Thanksgiving 2026) contribute 0.0 regular hours.
    - Early-close sessions (e.g. Black Friday Nov 27, 2026; Dec 24, 2026) close at 13:00 ET (3.5h, NOT 6.5h).
    - Keeps calendar time-to-expiry and overnight variance on explicitly distinct clocks.
    """
    if not entry_ts:
        return 0.0
    if now_dt is not None:
        now_utc = now_dt.replace(tzinfo=timezone.utc) if now_dt.tzinfo is None else now_dt.astimezone(timezone.utc)
    else:
        now_utc = datetime.now(timezone.utc)
    try:
        start_utc = parse_timestamp(str(entry_ts))
    except Exception:
        return 0.0
    if now_utc <= start_utc:
        return 0.0

    cur_ny = start_utc.astimezone(_NY_TZ)
    end_ny = now_utc.astimezone(_NY_TZ)
    if cur_ny.date() == end_ny.date():
        d_cur = cur_ny.date()
        if d_cur.weekday() >= 5 or is_nyse_holiday(d_cur):
            return 0.0
        ec_t = get_nyse_early_close_time(d_cur)
        close_h, close_m = (ec_t.hour, ec_t.minute) if ec_t is not None else (16, 0)
        r_open = cur_ny.replace(hour=9, minute=30, second=0, microsecond=0)
        r_close = cur_ny.replace(hour=close_h, minute=close_m, second=0, microsecond=0)
        ov_start = max(cur_ny, r_open)
        ov_end = min(end_ny, r_close)
        return max(0.0, (ov_end - ov_start).total_seconds()) / 3600.0

    reg_sec_total = 0.0
    day_cursor = cur_ny.date()
    end_date = end_ny.date()
    steps = 0
    while day_cursor <= end_date and steps < 180:
        next_day = day_cursor + timedelta(days=1)
        if day_cursor.weekday() < 5 and not is_nyse_holiday(day_cursor):
            d_start = max(cur_ny, datetime(day_cursor.year, day_cursor.month, day_cursor.day, 0, 0, tzinfo=_NY_TZ))
            d_end = min(end_ny, datetime(next_day.year, next_day.month, next_day.day, 0, 0, tzinfo=_NY_TZ))
            if d_end > d_start:
                ec_t = get_nyse_early_close_time(day_cursor)
                close_h, close_m = (ec_t.hour, ec_t.minute) if ec_t is not None else (16, 0)
                r_open = datetime(day_cursor.year, day_cursor.month, day_cursor.day, 9, 30, tzinfo=_NY_TZ)
                r_close = datetime(day_cursor.year, day_cursor.month, day_cursor.day, close_h, close_m, tzinfo=_NY_TZ)
                a = max(d_start, r_open)
                b = min(d_end, r_close)
                if b > a:
                    reg_sec_total += (b - a).total_seconds()
        day_cursor = next_day
        steps += 1
    return reg_sec_total / 3600.0


def effective_trading_hours_elapsed(entry_ts: str, now_dt: Optional[datetime] = None) -> Tuple[float, float]:
    """
    Returns (wall_minutes, effective_trading_hours) between entry_ts and now_dt.
    Uses `trading_control.calendar` (`is_nyse_holiday`, `get_nyse_early_close_time`):
    - Regular session hours (09:30-16:00 ET, or 09:30-13:00 ET on NYSE early-close days) receive weight 1.0.
    - Active trading-day off-hours receive weight 0.15.
    - Weekends and full NYSE holidays (e.g. Thanksgiving 2026) receive weight 0.0.
    """
    if now_dt is not None:
        now_utc = now_dt.replace(tzinfo=timezone.utc) if now_dt.tzinfo is None else now_dt.astimezone(timezone.utc)
    else:
        now_utc = datetime.now(timezone.utc)
    try:
        start_utc = parse_timestamp(str(entry_ts))
    except Exception:
        return 5.0, 5.0 / 60.0
    total_sec = max(0.0, (now_utc - start_utc).total_seconds())
    wall_mins = total_sec / 60.0
    if total_sec <= 3600.0 * 4.0:
        # Fast exact check within same calendar day
        s_ny = start_utc.astimezone(_NY_TZ)
        e_ny = now_utc.astimezone(_NY_TZ)
        if s_ny.date() == e_ny.date():
            d_cur = s_ny.date()
            if d_cur.weekday() >= 5 or is_nyse_holiday(d_cur):
                return round(wall_mins, 3), round(1.0 / 60.0, 5)
            ec_t = get_nyse_early_close_time(d_cur)
            close_h, close_m = (ec_t.hour, ec_t.minute) if ec_t is not None else (16, 0)
            reg_open = s_ny.replace(hour=9, minute=30, second=0, microsecond=0)
            reg_close = s_ny.replace(hour=close_h, minute=close_m, second=0, microsecond=0)
            ov_start = max(s_ny, reg_open)
            ov_end = min(e_ny, reg_close)
            reg_sec = max(0.0, (ov_end - ov_start).total_seconds())
            off_sec = max(0.0, total_sec - reg_sec)
            eff_hrs = (reg_sec + 0.15 * off_sec) / 3600.0
            return round(wall_mins, 3), max(1.0 / 60.0, round(eff_hrs, 5))

    # Multi-session integration day by day (NYSE trading day RTH=1.0, off-hours=0.15; Sat/Sun/Holiday=0.0)
    cur_ny = start_utc.astimezone(_NY_TZ)
    end_ny = now_utc.astimezone(_NY_TZ)
    reg_sec_total = 0.0
    wkday_off_sec_total = 0.0
    day_cursor = cur_ny.date()
    end_date = end_ny.date()
    max_days = 180
    steps = 0
    while day_cursor <= end_date and steps < max_days:
        next_day = day_cursor + timedelta(days=1)
        if day_cursor.weekday() < 5 and not is_nyse_holiday(day_cursor):
            d_start = max(cur_ny, datetime(day_cursor.year, day_cursor.month, day_cursor.day, 0, 0, tzinfo=_NY_TZ))
            d_end = min(end_ny, datetime(next_day.year, next_day.month, next_day.day, 0, 0, tzinfo=_NY_TZ))
            day_sec = max(0.0, (d_end - d_start).total_seconds())
            if day_sec > 0.0:
                ec_t = get_nyse_early_close_time(day_cursor)
                close_h, close_m = (ec_t.hour, ec_t.minute) if ec_t is not None else (16, 0)
                r_open = datetime(day_cursor.year, day_cursor.month, day_cursor.day, 9, 30, tzinfo=_NY_TZ)
                r_close = datetime(day_cursor.year, day_cursor.month, day_cursor.day, close_h, close_m, tzinfo=_NY_TZ)
                a = max(d_start, r_open)
                b = min(d_end, r_close)
                reg_s = max(0.0, (b - a).total_seconds()) if b > a else 0.0
                reg_sec_total += reg_s
                wkday_off_sec_total += max(0.0, day_sec - reg_s)
        day_cursor = next_day
        steps += 1
    eff_hrs = (reg_sec_total + 0.15 * wkday_off_sec_total) / 3600.0
    return round(wall_mins, 3), max(1.0 / 60.0, round(eff_hrs, 5))


def _bsm_price_and_delta_pure(
    spot: float,
    strike: float,
    t_yrs: float,
    iv: float,
    is_call: bool,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.0,
) -> Tuple[float, float]:
    """Fast scalar BSM price & delta helper for Theta-adjusted barrier inversion."""
    s = max(1e-4, float(spot))
    k = max(1e-4, float(strike))
    tau = max(1e-6, float(t_yrs))
    sig = max(0.05, min(5.0, float(iv)))
    q_eff = max(0.0, min(0.15, float(dividend_yield)))
    sqrt_t = math.sqrt(tau)
    d1 = (math.log(s / k) + (risk_free_rate - q_eff + 0.5 * sig * sig) * tau) / max(1e-6, sig * sqrt_t)
    d2 = d1 - sig * sqrt_t
    disc = math.exp(-risk_free_rate * tau)
    disc_q = math.exp(-q_eff * tau)
    if is_call:
        nd1 = norm_cdf(d1)
        px = max(0.0, s * disc_q * nd1 - k * disc * norm_cdf(d2))
        dlt = disc_q * nd1
    else:
        nd1 = norm_cdf(d1)
        px = max(0.0, k * disc * norm_cdf(-d2) - s * disc_q * norm_cdf(-d1))
        dlt = disc_q * (nd1 - 1.0)
    return px, dlt


def _analytical_two_barrier_probs(
    spot: float,
    strike: float,
    iv: float,
    dte_days: float,
    current_mid: float,
    target_option_px: float,
    mu_annual: float,
    option_type: str = "call",
    delta: Optional[float] = None,
    gamma: Optional[float] = None,
    stop_option_px: Optional[float] = None,
    dividend_yield: float = 0.0,
) -> Tuple[float, float]:
    """
    Exact Inverse-Gaussian / Girsanov two-barrier reflection-principle first-passage probabilities
    (p_hit_tp_before_sl, p_hit_sl_before_tp) using:
      1. Theta-adjusted relative-basis BSM barrier inversion over expected hitting time tau_hit, and
      2. Dynamic 30-term log-space reflection series (`range(30)`, early exit < 1e-8) eliminating
         truncation error on tight-barrier long-dated contracts.
    """
    s = max(0.01, _finite(spot, 0.0))
    v_cur = max(0.01, _finite(current_mid, 0.0))
    v_tp = max(0.01, _finite(target_option_px, v_cur * 1.30))
    if v_cur >= v_tp:
        return 0.99, 0.01
    has_sl = stop_option_px is not None and _finite(stop_option_px, 0.0) > 0.0
    v_sl = _finite(stop_option_px, 0.0) if has_sl else 0.0
    if has_sl and v_cur <= v_sl:
        return 0.01, 0.99

    sigma = max(0.08, min(3.50, _finite(iv, 0.35)))
    t_yrs = max(1.0 / (365.0 * 6.5), _finite(dte_days, 7.0) / 365.0)
    q_eff = max(0.0, min(0.15, _finite(dividend_yield, 0.0)))
    exp_neg_q = math.exp(-q_eff * t_yrs)
    opt_t = str(option_type or "call").lower()
    is_call = opt_t.startswith("c")
    dir_sign = 1.0 if is_call else -1.0

    k = max(0.01, _finite(strike, s))
    sqrt_t = math.sqrt(t_yrs)
    d1 = (math.log(s / k) + (0.045 - q_eff + 0.5 * sigma * sigma) * t_yrs) / max(1e-6, sigma * sqrt_t)
    bs_delta = exp_neg_q * (norm_cdf(d1) if is_call else (norm_cdf(d1) - 1.0))
    pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    bs_gamma = (exp_neg_q * pdf_d1) / max(1e-6, s * sigma * sqrt_t)

    abs_delta = max(0.08, abs(_finite(delta, bs_delta)))
    g_eff = max(0.0, _finite(gamma, bs_gamma))
    dv_req = max(0.0, v_tp - v_cur)

    # Log-spot Brownian drift (net of continuous dividend yield q_eff) with directional sign toward TP barrier
    mu_clamped = max(-2.0, min(2.0, _finite(mu_annual, 0.045)))
    nu_dir = dir_sign * (mu_clamped - q_eff - 0.5 * sigma * sigma)
    denom = max(1e-6, sigma * sqrt_t)
    sig2 = max(1e-6, sigma * sigma)

    # Initial Delta-Gamma estimate for expected hitting time scaling
    if g_eff > 1e-6:
        disc = abs_delta * abs_delta + 2.0 * g_eff * dv_req
        ds_req0 = (math.sqrt(max(0.0, disc)) - abs_delta) / g_eff
    else:
        ds_req0 = dv_req / abs_delta

    explicit_linear = (delta is not None and gamma is not None and abs(_finite(gamma, 1.0)) < 1e-9)
    bsm_0, _ = _bsm_price_and_delta_pure(s, k, t_yrs, sigma, is_call, 0.045, q_eff)

    # Expected conditional hitting time for TP move (bounded <= 35% of remaining maturity)
    bar0_tp = (s + ds_req0) if is_call else max(0.05 * s, s - ds_req0)
    x_b0 = abs(math.log(max(0.05, bar0_tp / s)))
    t_hit_tp = min(0.35 * t_yrs, (x_b0 * x_b0) / max(1e-4, 2.0 * sig2 + abs(nu_dir) * x_b0))
    t_rem_tp = max(1e-5, t_yrs - t_hit_tp)

    if explicit_linear:
        # Caller explicitly requested linear Delta-only (gamma=0) inversion: add Theta decay over t_hit_tp
        bsm_0_tp, _ = _bsm_price_and_delta_pure(s, k, t_rem_tp, sigma, is_call, 0.045, q_eff)
        theta_loss_tp = max(0.0, bsm_0 - bsm_0_tp)
        ds_req = (dv_req + theta_loss_tp) / abs_delta
        barrier_s = (s + ds_req) if is_call else max(0.05 * s, s - ds_req)
    else:
        # Safeguarded Newton-Bisection inverting: BSM(S_bar, K, t_rem_tp) - BSM(S_0, K, T) == dv_req
        # Preserves exact full nonlinear Delta + Gamma + Speed + finite-time Theta decay
        target_bsm = bsm_0 + dv_req
        if is_call:
            lo_s = s
            hi_s = max(s + max(ds_req0 * 1.6, 0.02 * s), s * 1.01)
            for _ in range(8):
                px_hi, _ = _bsm_price_and_delta_pure(hi_s, k, t_rem_tp, sigma, True, 0.045, q_eff)
                if px_hi >= target_bsm or hi_s >= s * 6.0:
                    break
                hi_s *= 1.5
            s_cur = min(hi_s, max(lo_s, s + ds_req0))
            for _ in range(7):
                px_c, dlt_c = _bsm_price_and_delta_pure(s_cur, k, t_rem_tp, sigma, True, 0.045, q_eff)
                err = px_c - target_bsm
                if abs(err) < 1e-5:
                    break
                if err < 0.0:
                    lo_s = max(lo_s, s_cur)
                else:
                    hi_s = min(hi_s, s_cur)
                s_new = s_cur - err / max(0.02, abs(dlt_c))
                if lo_s < s_new < hi_s:
                    s_cur = s_new
                else:
                    s_cur = 0.5 * (lo_s + hi_s)
            barrier_s = max(s * 1.0001, s_cur)
        else:
            hi_s = s
            lo_s = max(0.05 * s, s - max(ds_req0 * 1.6, 0.02 * s))
            for _ in range(8):
                px_lo, _ = _bsm_price_and_delta_pure(lo_s, k, t_rem_tp, sigma, False, 0.045, q_eff)
                if px_lo >= target_bsm or lo_s <= 0.05 * s:
                    break
                lo_s = max(0.05 * s, lo_s * 0.65)
            s_cur = max(lo_s, min(hi_s, s - ds_req0))
            for _ in range(7):
                px_c, dlt_c = _bsm_price_and_delta_pure(s_cur, k, t_rem_tp, sigma, False, 0.045, q_eff)
                err = px_c - target_bsm
                if abs(err) < 1e-5:
                    break
                if err < 0.0:
                    hi_s = min(hi_s, s_cur)
                else:
                    lo_s = max(lo_s, s_cur)
                # For puts, d(price)/dS = dlt_c < 0
                s_new = s_cur - err / min(-0.02, dlt_c)
                if lo_s < s_new < hi_s:
                    s_cur = s_new
                else:
                    s_cur = 0.5 * (lo_s + hi_s)
            barrier_s = min(s * 0.9999, max(0.05 * s, s_cur))

    x_b = math.log(max(1.0001, barrier_s / s)) if is_call else abs(math.log(min(0.9999, barrier_s / s)))

    def _log_norm_cdf(z_val: float) -> float:
        if z_val >= -6.0:
            return math.log(max(1e-300, norm_cdf(z_val)))
        u = -z_val
        u2 = u * u
        series = max(0.5, 1.0 - (1.0 / u2) + (3.0 / (u2 * u2)) - (15.0 / (u2 * u2 * u2)))
        return -0.5 * u2 - 0.9189385332046727 - math.log(u) + math.log(series)

    def _weighted_barrier_hit(y_dist: float, nu_eff: float, log_weight: float = 0.0) -> float:
        if y_dist <= 0.0:
            return math.exp(min(0.0, log_weight)) if log_weight > -700.0 else 0.0
        z1_y = (-y_dist + nu_eff * t_yrs) / denom
        z2_y = (-y_dist - nu_eff * t_yrs) / denom
        log_a = log_weight + _log_norm_cdf(z1_y)
        log_b = log_weight + ((2.0 * nu_eff * y_dist) / sig2) + _log_norm_cdf(z2_y)
        term_a = math.exp(min(0.0, log_a)) if log_a > -700.0 else 0.0
        term_b = math.exp(min(0.0, log_b)) if log_b > -700.0 else 0.0
        return term_a + term_b

    single_tp_cap = _weighted_barrier_hit(x_b, nu_dir, 0.0)
    if not has_sl:
        p_tp_only = min(0.99, max(0.01, single_tp_cap))
        return p_tp_only, min(0.99, max(0.01, 1.0 - p_tp_only))

    dv_sl = max(1e-4, v_cur - v_sl)
    if g_eff > 1e-6:
        disc_sl = abs_delta * abs_delta - 2.0 * g_eff * dv_sl
        if disc_sl > 0.0:
            ds_sl0 = (abs_delta - math.sqrt(disc_sl)) / g_eff
        else:
            ds_sl0 = dv_sl / max(0.05, 0.65 * abs_delta)
    else:
        ds_sl0 = dv_sl / abs_delta

    sl0_spot = max(0.05 * s, s - ds_sl0) if is_call else (s + ds_sl0)
    x_a0 = abs(math.log(max(0.05, sl0_spot / s)))
    # Cap SL Theta clock cleanly so wider SL barriers remain strictly monotone in dv_sl
    t_hit_sl = min(0.20 * t_yrs, (x_a0 * x_a0) / max(1e-4, 2.0 * sig2 + abs(nu_dir) * x_a0))
    t_rem_sl = max(1e-5, t_yrs - t_hit_sl)

    if explicit_linear:
        sl_spot = sl0_spot
    else:
        # Solve BSM(S_0, T) - BSM(S_sl, t_rem_sl) == dv_sl (i.e. BSM(S_sl, t_rem_sl) == bsm_0 - dv_sl)
        # Note: Theta lowers BSM(S_0, t_rem_sl), so a smaller adverse spot move triggers stop-loss!
        target_sl_bsm = bsm_0 - dv_sl
        bsm_at_s0_sl, _ = _bsm_price_and_delta_pure(s, k, t_rem_sl, sigma, is_call, 0.045, q_eff)
        if target_sl_bsm <= 0.0:
            # Deep stop (stop distance exceeds full BSM time value): use strictly monotone Taylor/deep spot
            sl_spot = max(0.05 * s, s - ds_sl0) if is_call else min(s * 4.0, s + ds_sl0)
        elif bsm_at_s0_sl <= target_sl_bsm:
            # Pure Theta decay over t_hit_sl already eats dv_sl: small monotone floor scaled by x_a0
            x_floor = max(0.001, 0.25 * x_a0)
            sl_spot = (s * math.exp(-x_floor)) if is_call else (s * math.exp(x_floor))
        elif is_call:
            hi_s = s
            lo_s = max(0.05 * s, s - max(ds_sl0 * 1.5, 0.02 * s))
            for _ in range(6):
                px_lo, _ = _bsm_price_and_delta_pure(lo_s, k, t_rem_sl, sigma, True, 0.045, q_eff)
                if px_lo <= target_sl_bsm or lo_s <= 0.05 * s:
                    break
                lo_s = max(0.05 * s, lo_s * 0.65)
            s_cur = max(lo_s, min(hi_s, s - 0.85 * ds_sl0))
            for _ in range(7):
                px_c, dlt_c = _bsm_price_and_delta_pure(s_cur, k, t_rem_sl, sigma, True, 0.045, q_eff)
                err = px_c - target_sl_bsm
                if abs(err) < 1e-5:
                    break
                if err > 0.0:
                    hi_s = min(hi_s, s_cur)
                else:
                    lo_s = max(lo_s, s_cur)
                s_new = s_cur - err / max(0.02, abs(dlt_c))
                if lo_s < s_new < hi_s:
                    s_cur = s_new
                else:
                    s_cur = 0.5 * (lo_s + hi_s)
            sl_spot = min(s * 0.9999, max(0.05 * s, s_cur))
        else:
            lo_s = s
            hi_s = min(s * 4.0, s + max(ds_sl0 * 1.5, 0.02 * s))
            for _ in range(6):
                px_hi, _ = _bsm_price_and_delta_pure(hi_s, k, t_rem_sl, sigma, False, 0.045, q_eff)
                if px_hi <= target_sl_bsm or hi_s >= s * 4.0:
                    break
                hi_s = min(s * 4.0, hi_s * 1.45)
            s_cur = min(hi_s, max(lo_s, s + 0.85 * ds_sl0))
            for _ in range(7):
                px_c, dlt_c = _bsm_price_and_delta_pure(s_cur, k, t_rem_sl, sigma, False, 0.045, q_eff)
                err = px_c - target_sl_bsm
                if abs(err) < 1e-5:
                    break
                if err > 0.0:
                    lo_s = max(lo_s, s_cur)
                else:
                    hi_s = min(hi_s, s_cur)
                s_new = s_cur - err / min(-0.02, dlt_c)
                if lo_s < s_new < hi_s:
                    s_cur = s_new
                else:
                    s_cur = 0.5 * (lo_s + hi_s)
            sl_spot = max(s * 1.0001, s_cur)

    x_a = abs(math.log(min(0.9999, sl_spot / s))) if is_call else math.log(max(1.0001, sl_spot / s))

    # Dynamic Girsanov-reflected Two-Barrier First-Passage series (up to 30 terms, < 1e-8 convergence)
    span_ab = max(1e-5, x_a + x_b)

    def _two_barrier_series(target_dist: float, other_dist: float, nu_eff: float) -> float:
        total = 0.0
        for k_ref in range(30):
            y_pos = 2.0 * k_ref * span_ab + target_dist
            y_neg = 2.0 * k_ref * span_ab + 2.0 * other_dist + target_dist
            log_w_pos = (-2.0 * nu_eff * k_ref * span_ab) / sig2
            log_w_neg = (-2.0 * nu_eff * (k_ref * span_ab + other_dist)) / sig2
            term_k = _weighted_barrier_hit(y_pos, nu_eff, log_w_pos) - _weighted_barrier_hit(y_neg, nu_eff, log_w_neg)
            total += term_k
            if k_ref >= 2 and abs(term_k) < 1e-8:
                break
        return total

    hit_tp = min(single_tp_cap, max(0.0, _two_barrier_series(x_b, x_a, nu_dir)))
    single_sl_cap = _weighted_barrier_hit(x_a, -nu_dir, 0.0)
    hit_sl = min(single_sl_cap, max(0.0, 1.0 - hit_tp), max(0.0, _two_barrier_series(x_a, x_b, -nu_dir)))
    p_tp_out = min(0.99, max(0.01, hit_tp))
    p_sl_out = min(0.99, max(0.01, min(hit_sl, 1.0 - p_tp_out + 0.01)))
    return p_tp_out, p_sl_out


def analytical_first_passage_tp_prob(
    spot: float,
    strike: float,
    iv: float,
    dte_days: float,
    current_mid: float,
    target_option_px: float,
    mu_annual: float,
    option_type: str = "call",
    delta: Optional[float] = None,
    gamma: Optional[float] = None,
    stop_option_px: Optional[float] = None,
    dividend_yield: float = 0.0,
) -> float:
    """
    Inverse-Gaussian / Girsanov two-barrier reflection-principle first-passage probability of option value
    reaching `target_option_px` before hitting lower absorbing `stop_option_px` (if provided) and before
    expiration under annualized physical drift `mu_annual`, continuous dividend yield `dividend_yield`, and `iv`.
    Uses Theta-adjusted BSM barrier inversion over expected hitting time and a dynamic 30-term reflection series.
    """
    p_tp, _ = _analytical_two_barrier_probs(
        spot=spot,
        strike=strike,
        iv=iv,
        dte_days=dte_days,
        current_mid=current_mid,
        target_option_px=target_option_px,
        mu_annual=mu_annual,
        option_type=option_type,
        delta=delta,
        gamma=gamma,
        stop_option_px=stop_option_px,
        dividend_yield=dividend_yield,
    )
    return round(min(0.99, max(0.01, p_tp)), 4)


def compute_posterior_option_drift(
    anchor: Optional[Dict[str, Any]],
    current_spot: float,
    current_iv: float,
    live_prior_mu: float,
    option_type: str = "call",
    now_dt: Optional[datetime] = None,
    dividend_yield: float = 0.0,
    ex_dividend_date: Optional[str] = None,
    dividend_per_share: float = 0.0,
) -> Dict[str, float]:
    """
    Computes standardized path residual z_t against the pre-trade simulation cone (S_0, mu_0, sigma_0)
    and updates live_prior_mu via exact time-scaled Normal-Normal conjugate precision
        w = dt_eff / (dt_eff + (sigma_0 / tau_mu_eff)^2)
    using the exact `_VARIANCE_HOURS_PER_YEAR` (2,299.5) variance clock (zero 1.677x off-hours/weekend
    variance inflation), a >= 60-minute observation floor, and ex-dividend drop adjustment.
    """
    mu_prior = max(-1.50, min(1.50, _finite(live_prior_mu, 0.045)))
    s_t = _finite(current_spot, 0.0)
    if not isinstance(anchor, dict) or s_t <= 0.0:
        return {
            "wall_minutes": 0.0,
            "trading_hours": 0.0,
            "path_z_score": 0.0,
            "directional_z": 0.0,
            "realized_annual_drift": mu_prior,
            "shrinkage_weight": 0.0,
            "posterior_mu_eff": round(mu_prior, 5),
        }

    q_eff = max(0.0, min(0.15, _finite(dividend_yield, _finite(anchor.get("dividend_yield"), 0.0))))
    s_0 = _finite(anchor.get("entry_spot"), 0.0)
    if s_0 <= 0.0:
        s_0 = implied_spot_from_bs_delta(
            strike=_finite(anchor.get("strike"), s_t),
            iv=_finite(anchor.get("entry_iv"), current_iv or 0.35),
            dte_days=_finite(anchor.get("dte_at_entry"), 14.0),
            delta=_finite(anchor.get("entry_delta"), 0.50 if str(option_type).lower().startswith("c") else -0.50),
            option_type=option_type,
            dividend_yield=q_eff,
        )
    if s_0 <= 0.0:
        return {
            "wall_minutes": 0.0,
            "trading_hours": 0.0,
            "path_z_score": 0.0,
            "directional_z": 0.0,
            "realized_annual_drift": mu_prior,
            "shrinkage_weight": 0.0,
            "posterior_mu_eff": round(mu_prior, 5),
        }

    entry_ts_str = get_anchor_exposure_start_ts(anchor) or utcnow()
    wall_mins, mkt_hrs = effective_trading_hours_elapsed(entry_ts_str, now_dt=now_dt)

    # Adjust spot for mechanical overnight ex-dividend drop if ex_dividend_date crossed since entry
    s_t_adj = s_t
    ex_div_credited = False
    ex_div_str = str(ex_dividend_date or anchor.get("ex_dividend_date") or "").strip()[:10]
    if ex_div_str:
        try:
            now_dt_norm = (
                (now_dt.replace(tzinfo=timezone.utc) if now_dt.tzinfo is None else now_dt)
                if now_dt is not None
                else datetime.now(timezone.utc)
            )
            now_ref = now_dt_norm.astimezone(_NY_TZ).date()
            ent_ref = parse_timestamp(entry_ts_str).astimezone(_NY_TZ).date()
            ex_d = datetime.fromisoformat(ex_div_str).date()
            if ent_ref < ex_d <= now_ref:
                div_ps = _finite(dividend_per_share, _finite(anchor.get("dividend_per_share"), 0.0))
                if div_ps <= 0.0 and q_eff > 0.0:
                    div_ps = s_0 * (q_eff / 12.0 if q_eff >= 0.045 else q_eff / 4.0)
                if div_ps > 0.0:
                    s_t_adj = s_t + min(div_ps, 0.05 * s_0)
                    ex_div_credited = True
        except Exception:
            s_t_adj = s_t
            ex_div_credited = False

    # Path z-score standardized over exact variance clock (_VARIANCE_HOURS_PER_YEAR = 2,299.5)
    # with a 15-trading-minute daily-variance floor (0.0001526 yrs) so t~0 / BSM-delta anchors
    # never spike dir_z past +1.10 on sub-1% noise, while all real holds (>= 21m) use exact variance time.
    tau_z_yrs = max(15.0 / (60.0 * _TRADING_HOURS_PER_YEAR), mkt_hrs / _VARIANCE_HOURS_PER_YEAR)
    # >= 60-trading-minute effective observation variance & drift floor
    tau_obs_yrs = max(1.0 / _VARIANCE_HOURS_PER_YEAR, mkt_hrs / _VARIANCE_HOURS_PER_YEAR)
    anchor_iv = _finite(anchor.get("entry_iv_eff"), 0.0) or _finite(anchor.get("entry_iv"), 0.0) or _finite(current_iv, 0.35)
    sigma_0 = max(0.10, anchor_iv if anchor_iv > 1e-4 else 0.35)
    mu_0 = _finite(anchor.get("entry_mu_eff"), mu_prior)

    # Omit continuous q_eff over intervals already credited via discrete +div_ps in s_t_adj
    q_drift_adj = 0.0 if ex_div_credited else q_eff
    log_ret = math.log(s_t_adj / s_0)
    expected_log_ret = (mu_0 - q_drift_adj - 0.5 * sigma_0 * sigma_0) * tau_z_yrs
    std_log_ret = max(1e-5, sigma_0 * math.sqrt(tau_z_yrs))
    z_t = max(-6.0, min(6.0, (log_ret - expected_log_ret) / std_log_ret))

    expected_obs_ret = (mu_0 - q_drift_adj - 0.5 * sigma_0 * sigma_0) * tau_obs_yrs
    std_obs_ret = max(1e-5, sigma_0 * math.sqrt(tau_obs_yrs))
    z_obs = max(-6.0, min(6.0, (log_ret - expected_obs_ret) / std_obs_ret))

    is_call = str(option_type or anchor.get("option_type") or "call").lower().startswith("c")
    dir_sign = 1.0 if is_call else -1.0
    directional_z = dir_sign * z_t

    # Annualized realized drift stabilized by >= 60m observation floor
    raw_realized_mu = (log_ret / tau_obs_yrs) + q_drift_adj + 0.5 * sigma_0 * sigma_0
    mu_cap = 0.65 if abs(z_obs) <= 1.75 else 1.25
    realized_mu = max(-mu_cap, min(mu_cap, raw_realized_mu))

    # Exact time-scaled Normal-Normal conjugate precision w = dt / (dt + (sigma_0 / tau_mu)^2)
    is_short_offhours = (wall_mins <= 180.0 and mkt_hrs <= 0.16 * (wall_mins / 60.0) + 1e-3)
    eff_hrs = (wall_mins / 60.0) if is_short_offhours else mkt_hrs
    dt_conj = max(0.05 / _VARIANCE_HOURS_PER_YEAR, eff_hrs / _VARIANCE_HOURS_PER_YEAR)
    obs_maturity = min(1.0, max(0.05, eff_hrs / 0.75))
    surprise_excess = max(0.0, abs(z_obs) - 1.35) * obs_maturity
    tau_mu_eff = 1.35 * (1.0 + 4.2 * (surprise_excess ** 2))
    obs_to_prior_ratio = (sigma_0 / max(0.10, tau_mu_eff)) ** 2
    w_conj = dt_conj / (dt_conj + obs_to_prior_ratio)
    maturity_ramp = min(1.0, max(eff_hrs / 0.25, wall_mins / 25.0))

    if directional_z < 0.0:
        w_shrink = min(0.80, w_conj * maturity_ramp)
    elif directional_z > 0.0:
        w_shrink = min(0.40, 0.65 * w_conj * maturity_ramp)
    else:
        w_shrink = 0.0

    mu_post = max(-1.50, min(1.50, (1.0 - w_shrink) * mu_prior + w_shrink * realized_mu))
    return {
        "wall_minutes": round(wall_mins, 2),
        "trading_hours": round(mkt_hrs, 4),
        "path_z_score": round(z_t, 4),
        "directional_z": round(directional_z, 4),
        "realized_annual_drift": round(realized_mu, 4),
        "shrinkage_weight": round(w_shrink, 4),
        "posterior_mu_eff": round(mu_post, 5),
    }


# ---------------------------------------------------------------------------
# SQLite Schema & Persistence Helpers (trading_memory.db)
# ---------------------------------------------------------------------------

def _connect_mem_db(mem_db_path: Path, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        conn = sqlite3.connect(f"file:{Path(mem_db_path).as_posix()}?mode=ro", uri=True, timeout=30.0)
        conn.execute("PRAGMA busy_timeout=30000")
    else:
        Path(mem_db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(mem_db_path), timeout=30.0)
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA journal_mode=WAL")
    conn.row_factory = sqlite3.Row
    return conn


def ensure_option_sim_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS option_sim_anchors (
            anchor_id TEXT PRIMARY KEY,
            order_id TEXT,
            ref_id TEXT,
            contract_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            option_type TEXT NOT NULL,
            strike REAL NOT NULL,
            expiration_date TEXT NOT NULL,
            quantity INTEGER NOT NULL DEFAULT 1,
            entry_ts TEXT NOT NULL,
            entry_spot REAL,
            entry_bid REAL,
            entry_ask REAL,
            entry_limit_price REAL,
            fill_price REAL,
            entry_spread_frac REAL,
            entry_iv REAL,
            entry_iv_eff REAL,
            entry_delta REAL,
            entry_gamma REAL,
            entry_theta REAL,
            entry_vega REAL,
            dte_at_entry REAL,
            entry_mu_eff REAL,
            entry_nlp_score REAL,
            entry_fp_drift REAL,
            entry_l2_obi REAL,
            pre_hist_pop REAL,
            pre_hist_mean_pnl REAL,
            pre_gpu_mc_price REAL,
            pre_gpu_lsm_price REAL,
            pre_gpu_mc_pop REAL,
            pre_fp_tp_pop REAL,
            pre_stop_out_prob REAL,
            pre_optimal_tp_pct REAL,
            pre_mc_fair_ev REAL,
            pre_gpu_pathwise_ev REAL,
            pre_gpu_mc_ev REAL,
            pre_cvar99 REAL,
            pre_calibrated_ev REAL,
            intent_expected_net_profit REAL,
            status TEXT NOT NULL DEFAULT 'open',
            peak_mark REAL,
            trough_mark REAL,
            mfe_pct REAL DEFAULT 0.0,
            mae_pct REAL DEFAULT 0.0,
            exit_ts TEXT,
            exit_price REAL,
            exit_reason TEXT,
            realized_pnl REAL,
            realized_return_pct REAL
        );
        CREATE INDEX IF NOT EXISTS idx_opt_sim_anchors_cid_status
            ON option_sim_anchors(contract_id, status, entry_ts DESC);
        CREATE INDEX IF NOT EXISTS idx_opt_sim_anchors_order
            ON option_sim_anchors(order_id);

        CREATE TABLE IF NOT EXISTS option_sim_trajectories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            contract_id TEXT NOT NULL,
            anchor_id TEXT,
            observed_at TEXT NOT NULL,
            elapsed_minutes REAL,
            spot REAL,
            bid REAL,
            ask REAL,
            mid_mark REAL,
            iv REAL,
            delta REAL,
            unrealized_pnl REAL,
            unrealized_pnl_pct REAL,
            path_z_score REAL,
            directional_z REAL,
            posterior_mu_eff REAL,
            live_sim_price REAL,
            live_pop REAL,
            live_fp_tp_pop REAL,
            live_stop_out_prob REAL,
            live_pathwise_ev REAL,
            delta_pop_from_entry REAL,
            pop_velocity_per_hr REAL,
            ev_velocity_per_hr REAL,
            continuation_edge_usd REAL,
            recommended_action TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_opt_sim_traj_cid_time
            ON option_sim_trajectories(contract_id, observed_at DESC);

        CREATE TABLE IF NOT EXISTS option_sim_calibration (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            updated_at TEXT NOT NULL,
            sample_count INTEGER NOT NULL,
            payload TEXT NOT NULL
        );
        """
    )
    anchor_cols = {r[1] for r in conn.execute("PRAGMA table_info(option_sim_anchors)").fetchall()}
    if "closed_quantity" not in anchor_cols:
        conn.execute("ALTER TABLE option_sim_anchors ADD COLUMN closed_quantity REAL DEFAULT 0.0")
    if "close_order_ids" not in anchor_cols:
        conn.execute("ALTER TABLE option_sim_anchors ADD COLUMN close_order_ids TEXT DEFAULT '[]'")
    for _col_n, _col_def in (
        ("entry_macro_regime", "TEXT"),
        ("entry_opt_intraday_chg", "REAL"),
        ("entry_confluence_score", "REAL"),
        ("entry_ci_rank_score", "REAL"),
        ("entry_t0_cont_edge", "REAL"),
        ("snell_surface_json", "TEXT"),
        ("decision_ts", "TEXT"),
        ("submitted_ts", "TEXT"),
        ("acked_ts", "TEXT"),
        ("first_fill_ts", "TEXT"),
        ("last_fill_ts", "TEXT"),
        ("flat_ts", "TEXT"),
        ("clock_provenance_json", "TEXT"),
    ):
        if _col_n not in anchor_cols:
            conn.execute(f"ALTER TABLE option_sim_anchors ADD COLUMN {_col_n} {_col_def}")
    traj_cols = {r[1] for r in conn.execute("PRAGMA table_info(option_sim_trajectories)").fetchall()}
    for _tcol_n, _tcol_def in (
        ("marked_pnl", "REAL"),
        ("marked_pnl_pct", "REAL"),
        ("liquidatable_pnl", "REAL"),
        ("liquidatable_pnl_pct", "REAL"),
        ("position_side", "TEXT DEFAULT 'long'"),
    ):
        if _tcol_n not in traj_cols:
            conn.execute(f"ALTER TABLE option_sim_trajectories ADD COLUMN {_tcol_n} {_tcol_def}")


def evaluate_snell_continuation_value(
    snell_surface: Any,
    frac_elapsed: float,
    spot: float,
    strike: float,
    iv: float,
    entry_iv: float,
) -> Optional[float]:
    """
    SOTA-1 < 10us live evaluator for the GPU-fitted Physical-Measure Snell-Envelope optimal
    continuation value C*(t, S_t, sigma_t) in dollars per share over basis [1, S/K, (S/K)^2, iv/iv0].
    Accepts either a parsed dict or a JSON string (from `option_sim_anchors.snell_surface_json`).
    Linearly interpolates continuation values between adjacent time buckets in `frac_elapsed in [0, 1]`.
    Returns None if no valid Snell surface is available.
    """
    if snell_surface is None:
        return None
    if isinstance(snell_surface, str):
        s_raw = snell_surface.strip()
        if not s_raw:
            return None
        try:
            surf = json.loads(s_raw)
        except Exception:
            return None
    elif isinstance(snell_surface, dict):
        surf = snell_surface
    else:
        return None
    buckets = surf.get("buckets")
    if not isinstance(buckets, list) or not buckets:
        return None

    k_val = float(strike) if (strike is not None and float(strike) > 1e-4) else float(surf.get("strike") or 0.0)
    if k_val <= 1e-4 or spot is None or float(spot) <= 0.0:
        return None
    e_iv = float(entry_iv) if (entry_iv is not None and float(entry_iv) > 0.02) else float(surf.get("entry_iv") or 0.35)
    c_iv = float(iv) if (iv is not None and float(iv) > 0.02) else e_iv

    x = float(spot) / k_val
    if x < 0.25:
        x = 0.25
    elif x > 3.0:
        x = 3.0
    x2 = x * x
    u = c_iv / (e_iv if e_iv > 0.05 else 0.05)
    if u < 0.25:
        u = 0.25
    elif u > 3.5:
        u = 3.5

    f_el = float(frac_elapsed)
    if f_el < 0.0:
        f_el = 0.0
    elif f_el > 1.0:
        f_el = 1.0

    def _eval_bucket(b_obj: Dict[str, Any]) -> Optional[float]:
        cs = b_obj.get("coeffs")
        if not isinstance(cs, (list, tuple)) or len(cs) < 4:
            return None
        val = float(cs[0]) + float(cs[1]) * x + float(cs[2]) * x2 + float(cs[3]) * u
        return val if val > 0.0 else 0.0

    n_b = len(buckets)
    if n_b == 1:
        res = _eval_bucket(buckets[0])
        return round(res, 5) if res is not None else None

    first_f = float(buckets[0].get("frac") or 0.0)
    last_f = float(buckets[-1].get("frac") or 1.0)
    if f_el <= first_f:
        res = _eval_bucket(buckets[0])
        return round(res, 5) if res is not None else None
    if f_el >= last_f:
        res = _eval_bucket(buckets[-1])
        return round(res, 5) if res is not None else None

    # Locate bracketing buckets (n_b <= 12 -> linear scan takes ~1 microsecond)
    for i in range(n_b - 1):
        f0 = float(buckets[i].get("frac") or 0.0)
        f1 = float(buckets[i + 1].get("frac") or 1.0)
        if f0 <= f_el <= f1:
            v0 = _eval_bucket(buckets[i])
            v1 = _eval_bucket(buckets[i + 1])
            if v0 is None:
                return round(v1, 5) if v1 is not None else None
            if v1 is None:
                return round(v0, 5)
            span = f1 - f0
            w = ((f_el - f0) / span) if span > 1e-9 else 0.0
            c_interp = v0 + w * (v1 - v0)
            return round(c_interp if c_interp > 0.0 else 0.0, 5)

    res = _eval_bucket(buckets[-1])
    return round(res, 5) if res is not None else None


def record_pretrade_option_anchor(
    mem_db_path: Path,
    *,
    contract_id: str,
    symbol: str,
    option_type: str,
    strike: float,
    expiration_date: str,
    quantity: int,
    limit_price: float,
    candidate: Optional[Dict[str, Any]] = None,
    quote: Optional[Dict[str, Any]] = None,
    order_id: Optional[str] = None,
    ref_id: Optional[str] = None,
    nlp_score: float = 0.0,
    fp_drift: float = 0.0,
    calibrated_ev: Optional[float] = None,
    intent_expected_net_profit: Optional[float] = None,
    entry_ts: Optional[str] = None,
    macro_regime: Optional[str] = None,
    confluence_score: Optional[float] = None,
    ci_rank_score: Optional[float] = None,
    t0_cont_edge: Optional[float] = None,
    snell_surface: Optional[Any] = None,
    decision_ts: Optional[str] = None,
    submitted_ts: Optional[str] = None,
    acked_ts: Optional[str] = None,
    first_fill_ts: Optional[str] = None,
    last_fill_ts: Optional[str] = None,
    flat_ts: Optional[str] = None,
    clock_provenance: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """
    Persists an immutable pre-trade simulation anchor at order placement.
    Uses INSERT OR IGNORE on anchor_id so subsequent 2m option_research overwrites
    can never erase the pre-trade baseline.
    """
    if not contract_id or not symbol:
        return None
    cand = dict(candidate or {})
    q = dict(quote or {})
    greeks = dict(cand.get("greeks") or {})
    ts_str = str(entry_ts or submitted_ts or utcnow())
    anchor_seed = f"{contract_id}:{order_id or ref_id or ts_str[:16]}"
    anchor_id = str(uuid.uuid5(uuid.NAMESPACE_URL, anchor_seed))

    bid_v = _finite(q.get("bid") if q.get("bid") is not None else cand.get("bid"), limit_price)
    ask_v = _finite(q.get("ask") if q.get("ask") is not None else cand.get("ask"), limit_price)
    mid_v = 0.5 * (bid_v + ask_v) if (bid_v > 0 and ask_v > 0) else max(0.01, _finite(limit_price, 1.0))
    spread_frac = max(0.0, ask_v - bid_v) / max(0.01, mid_v)

    raw_iv = _finite(greeks.get("iv"), 0.0) or _finite(cand.get("iv"), 0.0)
    iv_v = raw_iv if raw_iv > 1e-4 else 0.35
    raw_iv_eff = _finite(cand.get("sim_iv_eff"), 0.0)
    iv_eff_v = raw_iv_eff if raw_iv_eff > 1e-4 else iv_v
    raw_delta = _finite(greeks.get("delta"), 0.0)
    delta_v = raw_delta if abs(raw_delta) > 1e-4 else (0.50 if str(option_type).lower().startswith("c") else -0.50)
    gamma_v = _finite_opt(greeks.get("gamma"))
    theta_v = _finite_opt(greeks.get("theta"))
    vega_v = _finite_opt(greeks.get("vega"))

    try:
        dte_v = float(
            max(
                0,
                (
                    datetime.fromisoformat(str(expiration_date)[:10]).date()
                    - parse_timestamp(ts_str).astimezone(_NY_TZ).date()
                ).days,
            )
        )
    except Exception:
        dte_v = 14.0

    spot_v = _finite(cand.get("spot"), 0.0)
    if spot_v <= 0.0:
        spot_v = implied_spot_from_bs_delta(strike, iv_v, dte_v, delta_v, option_type)

    mu_eff_v = _finite_opt(cand.get("sim_mu_eff"))
    if mu_eff_v is None:
        l2_obi_tmp = _finite(cand.get("underlying_obi5") if cand.get("underlying_obi5") is not None else cand.get("l2_obi"), 0.0)
        ofi_proxy = 0.65 * l2_obi_tmp + 0.35 * max(-1.0, min(1.0, float(fp_drift) * 5.0))
        mu_eff_v = round(0.045 + 0.15 * max(-1.0, min(1.0, float(nlp_score))) + 0.10 * max(-1.0, min(1.0, ofi_proxy)), 5)

    gpu_px = _finite_opt(cand.get("gpu_mc_price"))
    mc_fair_ev = _finite_opt(cand.get("sim_mc_fair_ev"))
    if mc_fair_ev is None and gpu_px is not None and ask_v > 0:
        mc_fair_ev = round((gpu_px - ask_v) * 100.0, 2)

    raw_snell = (
        snell_surface
        if snell_surface is not None
        else (
            cand.get("gpu_snell_surface")
            if cand.get("gpu_snell_surface") is not None
            else (cand.get("snell_surface") if cand.get("snell_surface") is not None else cand.get("snell_surface_json"))
        )
    )
    snell_json_str: Optional[str] = None
    if isinstance(raw_snell, dict) and raw_snell.get("buckets"):
        try:
            snell_json_str = json.dumps(raw_snell, separators=(",", ":"), allow_nan=False)
        except Exception:
            snell_json_str = None
    elif isinstance(raw_snell, str) and raw_snell.strip():
        snell_json_str = raw_snell.strip()

    try:
        with closing(_connect_mem_db(Path(mem_db_path), readonly=False)) as conn, conn:
            ensure_option_sim_tables(conn)
            # Check if an open anchor already exists for this order_id or ref_id
            if order_id:
                ex = conn.execute(
                    "SELECT anchor_id FROM option_sim_anchors WHERE order_id = ? LIMIT 1",
                    (str(order_id),),
                ).fetchone()
                if ex:
                    return str(ex[0])
            if ref_id:
                ex = conn.execute(
                    "SELECT anchor_id FROM option_sim_anchors WHERE ref_id = ? LIMIT 1",
                    (str(ref_id),),
                ).fetchone()
                if ex:
                    if order_id:
                        conn.execute(
                            "UPDATE option_sim_anchors SET order_id = COALESCE(order_id, ?) WHERE anchor_id = ?",
                            (str(order_id), str(ex[0])),
                        )
                    return str(ex[0])

            eff_submitted_ts = str(submitted_ts or ts_str)
            eff_decision_ts = str(decision_ts) if decision_ts else None
            eff_first_fill_ts = str(first_fill_ts) if first_fill_ts else None
            eff_last_fill_ts = str(last_fill_ts or eff_first_fill_ts) if (last_fill_ts or eff_first_fill_ts) else None
            eff_flat_ts = str(flat_ts) if flat_ts else None

            def _parse_clk(val: Optional[str]) -> Optional[datetime]:
                s = str(val or "").strip()
                if not s:
                    return None
                try:
                    dt = parse_timestamp(s)
                    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
                except Exception:
                    return None

            init_prov: Dict[str, Any] = {
                "decision_ts": {"source": "actual", "derived": False} if eff_decision_ts else {"source": "unknown", "derived": False},
                "submitted_ts": {"source": "actual", "derived": False} if submitted_ts else {"source": "derived_proxy", "derived": True, "proxy_from": "entry_ts"},
                "acked_ts": {"source": "unknown", "derived": False},
                "first_fill_ts": {"source": "actual", "derived": False} if eff_first_fill_ts else {"source": "unknown", "derived": False},
                "last_fill_ts": {"source": "actual", "derived": False} if eff_last_fill_ts else {"source": "unknown", "derived": False},
                "flat_ts": {"source": "actual", "derived": False} if eff_flat_ts else {"source": "unknown", "derived": False},
            }
            if isinstance(clock_provenance, dict):
                for k_p, v_p in clock_provenance.items():
                    if isinstance(v_p, dict):
                        init_prov[str(k_p)] = dict(v_p)
                    elif isinstance(v_p, str):
                        v_lc = v_p.strip().lower()
                        init_prov[str(k_p)] = {
                            "source": v_p.strip(),
                            "derived": bool("derived" in v_lc or "proxy" in v_lc),
                        }

            eff_acked_ts: Optional[str] = None
            if acked_ts:
                ack_dt = _parse_clk(acked_ts)
                ff_dt = _parse_clk(eff_first_fill_ts)
                ack_meta = init_prov.get("acked_ts") or {}
                ack_is_derived = bool(ack_meta.get("derived"))
                if ack_dt is not None and ff_dt is not None and ack_dt > ff_dt:
                    eff_acked_ts = None
                    init_prov["acked_ts"] = {
                        "source": "derived_proxy",
                        "derived": True,
                        "status": "rejected_post_fill",
                        "rejected_ts": str(acked_ts),
                    }
                elif ack_is_derived:
                    eff_acked_ts = None
                    init_prov["acked_ts"] = {
                        "source": str(ack_meta.get("source") or "derived_proxy"),
                        "derived": True,
                        "status": "proxy_not_persisted",
                        "proxy_ts": str(acked_ts),
                    }
                elif ack_dt is not None:
                    eff_acked_ts = str(acked_ts)
                    ack_src = str(ack_meta.get("source") or "").strip()
                    init_prov["acked_ts"] = {
                        "source": ack_src if (ack_src and ack_src.lower() not in ("unknown", "unknown_legacy")) else "actual",
                        "derived": False,
                    }

            clock_prov_str = json.dumps(init_prov, separators=(",", ":"), sort_keys=True)

            conn.execute(
                """
                INSERT OR IGNORE INTO option_sim_anchors (
                    anchor_id, order_id, ref_id, contract_id, symbol, option_type, strike, expiration_date,
                    quantity, entry_ts, entry_spot, entry_bid, entry_ask, entry_limit_price, fill_price,
                    entry_spread_frac, entry_iv, entry_iv_eff, entry_delta, entry_gamma, entry_theta, entry_vega,
                    dte_at_entry, entry_mu_eff, entry_nlp_score, entry_fp_drift, entry_l2_obi,
                    pre_hist_pop, pre_hist_mean_pnl, pre_gpu_mc_price, pre_gpu_lsm_price,
                    pre_gpu_mc_pop, pre_fp_tp_pop, pre_stop_out_prob, pre_optimal_tp_pct,
                    pre_mc_fair_ev, pre_gpu_pathwise_ev, pre_gpu_mc_ev, pre_cvar99,
                    pre_calibrated_ev, intent_expected_net_profit, status, peak_mark, trough_mark, mfe_pct, mae_pct,
                    entry_macro_regime, entry_opt_intraday_chg, entry_confluence_score, entry_ci_rank_score, entry_t0_cont_edge,
                    snell_surface_json,
                    decision_ts, submitted_ts, acked_ts, first_fill_ts, last_fill_ts, flat_ts, clock_provenance_json
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, 'open', ?, ?, 0.0, 0.0,
                    ?, ?, ?, ?, ?,
                    ?,
                    ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    anchor_id,
                    str(order_id) if order_id else None,
                    str(ref_id) if ref_id else None,
                    str(contract_id),
                    str(symbol).upper(),
                    str(option_type).lower(),
                    float(strike),
                    str(expiration_date),
                    max(1, int(quantity or 1)),
                    ts_str,
                    round(spot_v, 4),
                    round(bid_v, 4),
                    round(ask_v, 4),
                    round(_finite(limit_price, ask_v), 4),
                    round(_finite(limit_price, ask_v), 4),
                    round(spread_frac, 5),
                    round(iv_v, 6),
                    round(iv_eff_v, 6),
                    round(delta_v, 6),
                    gamma_v,
                    theta_v,
                    vega_v,
                    round(dte_v, 2),
                    round(float(mu_eff_v), 5),
                    round(_finite(nlp_score, 0.0), 4),
                    round(_finite(fp_drift, 0.0), 5),
                    _finite_opt(cand.get("underlying_obi5") if cand.get("underlying_obi5") is not None else cand.get("l2_obi")),
                    _finite_opt(cand.get("historical_replay_profit_fraction")),
                    _finite_opt(cand.get("historical_replay_mean_pnl")),
                    gpu_px,
                    _finite_opt(cand.get("gpu_lsm_price")),
                    _finite_opt(cand.get("gpu_mc_pop")),
                    _finite_opt(cand.get("gpu_first_passage_tp_pop")),
                    _finite_opt(cand.get("gpu_stop_out_prob")),
                    _finite_opt(cand.get("gpu_optimal_tp_pct")),
                    mc_fair_ev,
                    _finite_opt(cand.get("gpu_pathwise_ev")),
                    _finite_opt(cand.get("gpu_mc_ev")),
                    _finite_opt(cand.get("gpu_mc_cvar99")),
                    _finite_opt(calibrated_ev),
                    _finite_opt(intent_expected_net_profit),
                    round(mid_v, 4),
                    round(mid_v, 4),
                    str(macro_regime) if macro_regime else (str(cand.get("entry_macro_regime")) if cand.get("entry_macro_regime") else None),
                    _finite_opt(cand.get("option_intraday_chg_pct")),
                    _finite_opt(confluence_score if confluence_score is not None else cand.get("confluence_score")),
                    _finite_opt(ci_rank_score if ci_rank_score is not None else cand.get("ci_rank_score")),
                    _finite_opt(t0_cont_edge if t0_cont_edge is not None else cand.get("t0_cont_edge_usd")),
                    snell_json_str,
                    eff_decision_ts,
                    eff_submitted_ts,
                    eff_acked_ts,
                    eff_first_fill_ts,
                    eff_last_fill_ts,
                    eff_flat_ts,
                    clock_prov_str,
                ),
            )
        return anchor_id
    except sqlite3.Error:
        return None


def _parse_lifecycle_clock_utc(ts_val: Optional[str]) -> Optional[datetime]:
    s = str(ts_val or "").strip()
    if not s:
        return None
    try:
        dt = parse_timestamp(s)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except Exception:
        return None


def _normalize_clock_prov_entry(raw_entry: Any, *, default_derived: Optional[bool] = None) -> Dict[str, Any]:
    if isinstance(raw_entry, dict):
        src = str(raw_entry.get("source") or ("derived_proxy" if raw_entry.get("derived") else "actual")).strip()
        src_lc = src.lower()
        is_der = bool(raw_entry.get("derived")) if "derived" in raw_entry else bool(
            "derived" in src_lc or "proxy" in src_lc or "updated_at" in src_lc
        )
        out = dict(raw_entry)
        out["source"] = src
        out["derived"] = is_der
        return out
    if isinstance(raw_entry, str) and raw_entry.strip():
        src = raw_entry.strip()
        src_lc = src.lower()
        is_der = bool("derived" in src_lc or "proxy" in src_lc or "updated_at" in src_lc)
        if default_derived is not None:
            is_der = bool(default_derived)
        return {"source": src, "derived": is_der}
    if default_derived is True:
        return {"source": "derived_proxy", "derived": True}
    return {"source": "actual", "derived": False}


def update_option_anchor_clocks(
    mem_db_path: Path,
    *,
    anchor_id: Optional[str] = None,
    order_id: Optional[str] = None,
    ref_id: Optional[str] = None,
    contract_id: Optional[str] = None,
    decision_ts: Optional[str] = None,
    submitted_ts: Optional[str] = None,
    acked_ts: Optional[str] = None,
    first_fill_ts: Optional[str] = None,
    last_fill_ts: Optional[str] = None,
    flat_ts: Optional[str] = None,
    fill_price: Optional[float] = None,
    derived: Optional[bool] = None,
    acked_derived: Optional[bool] = None,
    clock_provenance: Optional[Dict[str, Any]] = None,
) -> bool:
    """Updates lifecycle timestamps (`decision_ts`, `submitted_ts`, `acked_ts`, `first_fill_ts`,
    `last_fill_ts`, `flat_ts`), `clock_provenance_json`, and optional `fill_price` on an existing
    option anchor.

    C06 Provenance & Causal Clock Invariants:
      - NEVER allows a post-fill `acked_ts` (`acked_ts > first_fill_ts`) to be persisted or to
        survive once `first_fill_ts` arrives; any post-fill proxy is rejected/nulled and tagged
        in `clock_provenance_json`.
      - Derived/proxy venue acknowledgments leave `acked_ts` NULL (preserving unknown rather than
        fabricating an acknowledgment timestamp) and record `'derived_proxy'` in `clock_provenance_json`.
      - Handles out-of-order event arrival cleanly (`first_fill_ts` arriving before `decision_ts`,
        `submitted_ts`, or true pre-fill `acked_ts`; earliest fill wins `first_fill_ts`, latest fill
        wins `last_fill_ts`; actual source timestamps upgrade prior derived proxies).
    """
    p = Path(mem_db_path)
    if not p.exists():
        return False
    try:
        with closing(_connect_mem_db(p, readonly=False)) as conn, conn:
            ensure_option_sim_tables(conn)
            sel_cols = (
                "anchor_id, order_id, entry_ts, decision_ts, submitted_ts, acked_ts, first_fill_ts, "
                "last_fill_ts, flat_ts, clock_provenance_json"
            )
            explicit_id_supplied = bool(anchor_id or order_id or ref_id)
            matched_by_explicit_id = False
            row = None
            if anchor_id:
                row = conn.execute(
                    f"SELECT {sel_cols} FROM option_sim_anchors WHERE anchor_id = ? LIMIT 1",
                    (str(anchor_id),),
                ).fetchone()
                if row:
                    matched_by_explicit_id = True
            if not row and order_id:
                row = conn.execute(
                    f"SELECT {sel_cols} FROM option_sim_anchors WHERE order_id = ? LIMIT 1",
                    (str(order_id),),
                ).fetchone()
                if row:
                    matched_by_explicit_id = True
            if not row and ref_id:
                row = conn.execute(
                    f"SELECT {sel_cols} FROM option_sim_anchors WHERE ref_id = ? LIMIT 1",
                    (str(ref_id),),
                ).fetchone()
                if row:
                    matched_by_explicit_id = True
            if not row and contract_id:
                if explicit_id_supplied:
                    row = conn.execute(
                        f"SELECT {sel_cols} FROM option_sim_anchors "
                        "WHERE contract_id = ? AND status = 'open' AND (order_id IS NULL OR order_id = '') "
                        "ORDER BY entry_ts ASC LIMIT 1",
                        (str(contract_id),),
                    ).fetchone()
                else:
                    row = conn.execute(
                        f"SELECT {sel_cols} FROM option_sim_anchors WHERE contract_id = ? AND status = 'open' ORDER BY entry_ts ASC LIMIT 1",
                        (str(contract_id),),
                    ).fetchone()
            if not row:
                return False

            if not matched_by_explicit_id:
                entry_dt = _parse_lifecycle_clock_utc(row["entry_ts"])
                if entry_dt is not None:
                    entry_ep = entry_dt.timestamp()
                    for chk_ts in (first_fill_ts, last_fill_ts, flat_ts):
                        chk_dt = _parse_lifecycle_clock_utc(chk_ts)
                        if chk_dt is not None and chk_dt.timestamp() < entry_ep - 120.0:
                            return False

            cur_dec = row["decision_ts"]
            cur_sub = row["submitted_ts"]
            cur_ack = row["acked_ts"]
            cur_ff = row["first_fill_ts"]
            cur_lf = row["last_fill_ts"]
            cur_flat = row["flat_ts"]

            prov: Dict[str, Dict[str, Any]] = {}
            raw_prov = row["clock_provenance_json"]
            if raw_prov:
                try:
                    parsed_p = json.loads(raw_prov)
                    if isinstance(parsed_p, dict):
                        prov = {str(k): (dict(v) if isinstance(v, dict) else {"source": str(v)}) for k, v in parsed_p.items()}
                except Exception:
                    prov = {}

            for clk_k, clk_v in (
                ("decision_ts", cur_dec),
                ("submitted_ts", cur_sub),
                ("acked_ts", cur_ack),
                ("first_fill_ts", cur_ff),
                ("last_fill_ts", cur_lf),
                ("flat_ts", cur_flat),
            ):
                if clk_k not in prov:
                    prov[clk_k] = (
                        {"source": "unknown_legacy", "derived": None}
                        if clk_v
                        else {"source": "unknown", "derived": False}
                    )

            in_prov_map = clock_provenance if isinstance(clock_provenance, dict) else {}

            def _in_meta(field_name: str, extra_derived: Optional[bool] = None) -> Dict[str, Any]:
                eff_d = extra_derived if extra_derived is not None else derived
                if field_name in in_prov_map:
                    return _normalize_clock_prov_entry(in_prov_map[field_name], default_derived=eff_d)
                return _normalize_clock_prov_entry(None, default_derived=eff_d)

            def _cur_is_actual(field_name: str, cur_val: Optional[str]) -> bool:
                if not cur_val:
                    return False
                m = prov.get(field_name) or {}
                return (m.get("derived") is False) and str(m.get("source") or "").lower() not in ("unknown", "unknown_legacy", "derived_proxy")

            new_dec, new_sub, new_ack = cur_dec, cur_sub, cur_ack
            new_ff, new_lf, new_flat = cur_ff, cur_lf, cur_flat
            changed = False

            # 1. Resolve first_fill_ts & last_fill_ts (earliest fill wins first_fill_ts, latest wins last_fill_ts)
            if first_fill_ts:
                inc_ff_dt = _parse_lifecycle_clock_utc(first_fill_ts)
                cur_ff_dt = _parse_lifecycle_clock_utc(cur_ff)
                ff_meta = _in_meta("first_fill_ts")
                if inc_ff_dt is not None:
                    cur_ff_act = _cur_is_actual("first_fill_ts", cur_ff)
                    take_ff = False
                    if cur_ff_dt is None:
                        take_ff = True
                    elif (not ff_meta["derived"]) and (not cur_ff_act):
                        take_ff = True
                    elif (not ff_meta["derived"] or not cur_ff_act) and inc_ff_dt < cur_ff_dt:
                        take_ff = True
                    if take_ff:
                        new_ff = str(first_fill_ts)
                        prov["first_fill_ts"] = ff_meta
                        changed = True

            # Update last_fill_ts monotonically to the latest fill timestamp
            cand_lf_inputs: List[Tuple[str, Dict[str, Any]]] = []
            if last_fill_ts:
                cand_lf_inputs.append((str(last_fill_ts), _in_meta("last_fill_ts")))
            elif first_fill_ts:
                cand_lf_inputs.append((str(first_fill_ts), _in_meta("first_fill_ts")))
            for cand_lf_val, cand_lf_meta in cand_lf_inputs:
                inc_lf_dt = _parse_lifecycle_clock_utc(cand_lf_val)
                cur_lf_dt = _parse_lifecycle_clock_utc(new_lf)
                if inc_lf_dt is not None:
                    if cur_lf_dt is None or inc_lf_dt > cur_lf_dt or (
                        inc_lf_dt == cur_lf_dt and (not cand_lf_meta["derived"]) and (not _cur_is_actual("last_fill_ts", new_lf))
                    ):
                        new_lf = cand_lf_val
                        prov["last_fill_ts"] = cand_lf_meta
                        changed = True

            eff_ff_dt = _parse_lifecycle_clock_utc(new_ff)

            # 2. Resolve decision_ts (out-of-order arrival safe; actual upgrades derived/unknown)
            if decision_ts:
                inc_dec_dt = _parse_lifecycle_clock_utc(decision_ts)
                cur_dec_dt = _parse_lifecycle_clock_utc(cur_dec)
                dec_meta = _in_meta("decision_ts")
                if inc_dec_dt is not None:
                    cur_dec_act = _cur_is_actual("decision_ts", cur_dec)
                    if dec_meta["derived"]:
                        if cur_dec is None:
                            prov["decision_ts"] = {**dec_meta, "status": "proxy_not_persisted", "proxy_ts": str(decision_ts)}
                            changed = True
                    else:
                        if cur_dec_dt is None or (not cur_dec_act) or inc_dec_dt < cur_dec_dt:
                            new_dec = str(decision_ts)
                            prov["decision_ts"] = dec_meta
                            changed = True

            # 3. Resolve submitted_ts (out-of-order arrival safe; actual upgrades derived/unknown)
            if submitted_ts:
                inc_sub_dt = _parse_lifecycle_clock_utc(submitted_ts)
                cur_sub_dt = _parse_lifecycle_clock_utc(cur_sub)
                sub_meta = _in_meta("submitted_ts")
                if inc_sub_dt is not None:
                    cur_sub_act = _cur_is_actual("submitted_ts", cur_sub)
                    if sub_meta["derived"]:
                        if cur_sub is None and (eff_ff_dt is None or inc_sub_dt <= eff_ff_dt):
                            new_sub = str(submitted_ts)
                            prov["submitted_ts"] = sub_meta
                            changed = True
                    else:
                        if cur_sub_dt is None or (not cur_sub_act) or inc_sub_dt < cur_sub_dt:
                            new_sub = str(submitted_ts)
                            prov["submitted_ts"] = sub_meta
                            changed = True

            # 4. Enforce strict pre-fill & non-proxy guard on acked_ts!
            # First: purge any previously persisted post-fill acked_ts now that eff_ff_dt is known.
            cur_ack_dt = _parse_lifecycle_clock_utc(new_ack)
            if cur_ack_dt is not None and eff_ff_dt is not None and cur_ack_dt > eff_ff_dt:
                prov["acked_ts"] = {
                    "source": "derived_proxy",
                    "derived": True,
                    "status": "rejected_post_fill",
                    "rejected_ts": str(new_ack),
                }
                new_ack = None
                cur_ack_dt = None
                changed = True

            if acked_ts:
                inc_ack_dt = _parse_lifecycle_clock_utc(acked_ts)
                ack_meta = _in_meta("acked_ts", extra_derived=acked_derived)
                if inc_ack_dt is not None:
                    is_post_fill = bool(eff_ff_dt is not None and inc_ack_dt > eff_ff_dt)
                    cur_ack_act = _cur_is_actual("acked_ts", new_ack)
                    if is_post_fill:
                        # NEVER persist post-fill acked_ts (e.g., broker updated_at after execution)!
                        if not cur_ack_act:
                            new_ack = None
                            prov["acked_ts"] = {
                                "source": "derived_proxy",
                                "derived": True,
                                "status": "rejected_post_fill",
                                "rejected_ts": str(acked_ts),
                            }
                            changed = True
                    elif ack_meta["derived"]:
                        # Leave unavailable venue acks NULL while tagging the proxy in provenance
                        if not cur_ack_act:
                            new_ack = None
                            prov["acked_ts"] = {
                                **ack_meta,
                                "status": "proxy_not_persisted",
                                "proxy_ts": str(acked_ts),
                            }
                            changed = True
                    else:
                        if cur_ack_dt is None or (not cur_ack_act) or inc_ack_dt < cur_ack_dt:
                            new_ack = str(acked_ts)
                            prov["acked_ts"] = ack_meta
                            changed = True

            # 5. Resolve flat_ts
            if flat_ts:
                inc_flat_dt = _parse_lifecycle_clock_utc(flat_ts)
                cur_flat_dt = _parse_lifecycle_clock_utc(cur_flat)
                flat_meta = _in_meta("flat_ts")
                if inc_flat_dt is not None:
                    cur_flat_act = _cur_is_actual("flat_ts", cur_flat)
                    if cur_flat_dt is None or ((not flat_meta["derived"]) and (not cur_flat_act)) or inc_flat_dt > cur_flat_dt:
                        new_flat = str(flat_ts)
                        prov["flat_ts"] = flat_meta
                        changed = True

            sets: List[str] = []
            vals: List[Any] = []
            if new_dec != cur_dec:
                sets.append("decision_ts = ?")
                vals.append(new_dec)
            if new_sub != cur_sub:
                sets.append("submitted_ts = ?")
                vals.append(new_sub)
            if new_ack != cur_ack:
                sets.append("acked_ts = ?")
                vals.append(new_ack)
            if new_ff != cur_ff:
                sets.append("first_fill_ts = ?")
                vals.append(new_ff)
            if new_lf != cur_lf:
                sets.append("last_fill_ts = ?")
                vals.append(new_lf)
            if new_flat != cur_flat:
                sets.append("flat_ts = ?")
                vals.append(new_flat)
            if fill_price is not None and _finite(fill_price, 0.0) > 0.0:
                sets.append("fill_price = ?")
                vals.append(round(float(fill_price), 4))
                changed = True

            new_prov_json = json.dumps(prov, separators=(",", ":"), sort_keys=True)
            if changed or new_prov_json != (raw_prov or ""):
                sets.append("clock_provenance_json = ?")
                vals.append(new_prov_json)
            if not sets:
                return False
            vals.append(str(row["anchor_id"]))
            conn.execute(f"UPDATE option_sim_anchors SET {', '.join(sets)} WHERE anchor_id = ?", tuple(vals))
            return True
    except sqlite3.Error:
        return False


def audit_anchor_clock_provenance(db_path: Path | str) -> Dict[str, Any]:
    """Audits `option_sim_anchors` and reports the exact proportion of `decision_ts`,
    `submitted_ts`, `acked_ts`, and `first_fill_ts` backed by actual source timestamps
    vs derived/proxy or unknown/missing entries."""
    p = Path(db_path)
    clock_fields = ("decision_ts", "submitted_ts", "acked_ts", "first_fill_ts")
    empty_clocks = {
        k: {
            "total": 0,
            "actual_count": 0,
            "derived_count": 0,
            "unknown_count": 0,
            "null_count": 0,
            "untagged_legacy_count": 0,
            "actual_ratio": 0.0,
            "derived_ratio": 0.0,
            "unknown_ratio": 0.0,
        }
        for k in clock_fields
    }
    if not p.exists():
        return {
            "total_anchors": 0,
            "post_fill_ack_count": 0,
            "clocks": empty_clocks,
            **{f"{k}_actual_ratio": 0.0 for k in clock_fields},
        }
    try:
        with closing(_connect_mem_db(p, readonly=True)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "option_sim_anchors" not in tables:
                return {
                    "total_anchors": 0,
                    "post_fill_ack_count": 0,
                    "clocks": empty_clocks,
                    **{f"{k}_actual_ratio": 0.0 for k in clock_fields},
                }
            cols = {r[1] for r in conn.execute("PRAGMA table_info(option_sim_anchors)").fetchall()}
            sel_exprs = [
                f"{c}" if c in cols else f"NULL AS {c}"
                for c in ("decision_ts", "submitted_ts", "acked_ts", "first_fill_ts", "clock_provenance_json")
            ]
            rows = conn.execute(f"SELECT {', '.join(sel_exprs)} FROM option_sim_anchors").fetchall()
    except sqlite3.Error:
        return {
            "total_anchors": 0,
            "post_fill_ack_count": 0,
            "clocks": empty_clocks,
            **{f"{k}_actual_ratio": 0.0 for k in clock_fields},
        }

    total = len(rows)
    stats = {
        k: {
            "total": total,
            "actual_count": 0,
            "derived_count": 0,
            "unknown_count": 0,
            "null_count": 0,
            "untagged_legacy_count": 0,
        }
        for k in clock_fields
    }
    post_fill_ack_count = 0

    for r in rows:
        prov: Dict[str, Any] = {}
        raw_p = r["clock_provenance_json"]
        if raw_p:
            try:
                parsed = json.loads(raw_p)
                if isinstance(parsed, dict):
                    prov = parsed
            except Exception:
                prov = {}
        ack_dt = _parse_lifecycle_clock_utc(r["acked_ts"])
        ff_dt = _parse_lifecycle_clock_utc(r["first_fill_ts"])
        is_post_fill_ack = bool(ack_dt is not None and ff_dt is not None and ack_dt > ff_dt)
        if is_post_fill_ack:
            post_fill_ack_count += 1

        for k in clock_fields:
            val = r[k]
            meta = prov.get(k) if isinstance(prov.get(k), dict) else None
            src_lc = str((meta or {}).get("source") or "").strip().lower()
            der_flag = (meta or {}).get("derived")
            if k == "acked_ts" and is_post_fill_ack:
                stats[k]["derived_count"] += 1
            elif val is None or not str(val).strip():
                stats[k]["null_count"] += 1
                if der_flag is True or "derived" in src_lc or "proxy" in src_lc:
                    stats[k]["derived_count"] += 1
                else:
                    stats[k]["unknown_count"] += 1
            else:
                if meta is None or src_lc in ("", "unknown", "unknown_legacy") or der_flag is None:
                    stats[k]["untagged_legacy_count"] += 1
                    stats[k]["unknown_count"] += 1
                elif der_flag is True or "derived" in src_lc or "proxy" in src_lc:
                    stats[k]["derived_count"] += 1
                else:
                    stats[k]["actual_count"] += 1

    for k in clock_fields:
        s = stats[k]
        denom = float(total) if total > 0 else 1.0
        s["actual_ratio"] = round(s["actual_count"] / denom, 6) if total > 0 else 0.0
        s["derived_ratio"] = round(s["derived_count"] / denom, 6) if total > 0 else 0.0
        s["unknown_ratio"] = round(s["unknown_count"] / denom, 6) if total > 0 else 0.0

    return {
        "total_anchors": total,
        "post_fill_ack_count": post_fill_ack_count,
        "clocks": stats,
        **{f"{k}_actual_ratio": stats[k]["actual_ratio"] for k in clock_fields},
    }


def get_open_anchor_for_contract(mem_db_path: Path, contract_id: str) -> Optional[Dict[str, Any]]:
    p = Path(mem_db_path)
    if not p.exists() or not contract_id:
        return None
    try:
        with closing(_connect_mem_db(p, readonly=True)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "option_sim_anchors" not in tables:
                return None
            row = conn.execute(
                "SELECT * FROM option_sim_anchors WHERE contract_id = ? AND status = 'open' ORDER BY entry_ts DESC LIMIT 1",
                (str(contract_id),),
            ).fetchone()
            return dict(row) if row else None
    except sqlite3.Error:
        return None


def get_anchor_pretrade_pop(
    mem_db_path: Path,
    *,
    order_id: Optional[str] = None,
    ref_id: Optional[str] = None,
    contract_id: Optional[str] = None,
    conn: Optional[sqlite3.Connection] = None,
) -> Optional[float]:
    """Looks up immutable pre-trade POP so reconciliation never overwrites real POP with 0.6."""
    def _query(c_in: sqlite3.Connection) -> Optional[float]:
        tables = {r[0] for r in c_in.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "option_sim_anchors" not in tables:
            return None
        row = None
        if order_id:
            row = c_in.execute(
                "SELECT pre_gpu_mc_pop, pre_fp_tp_pop, pre_hist_pop FROM option_sim_anchors WHERE order_id = ? LIMIT 1",
                (str(order_id),),
            ).fetchone()
        if not row and ref_id:
            row = c_in.execute(
                "SELECT pre_gpu_mc_pop, pre_fp_tp_pop, pre_hist_pop FROM option_sim_anchors WHERE ref_id = ? LIMIT 1",
                (str(ref_id),),
            ).fetchone()
        if not row and contract_id:
            row = c_in.execute(
                "SELECT pre_gpu_mc_pop, pre_fp_tp_pop, pre_hist_pop FROM option_sim_anchors WHERE contract_id = ? ORDER BY entry_ts DESC LIMIT 1",
                (str(contract_id),),
            ).fetchone()
        if not row:
            return None
        for v in (row[0], row[1], row[2]):
            fv = _finite_opt(v)
            if fv is not None and 0.0 < fv <= 1.0:
                return round(fv, 4)
        return None

    try:
        if conn is not None:
            return _query(conn)
        p = Path(mem_db_path)
        if not p.exists():
            return None
        with closing(_connect_mem_db(p, readonly=True)) as c_ro:
            return _query(c_ro)
    except sqlite3.Error:
        return None


def cancel_unfilled_option_anchor(
    mem_db_path: Path | str,
    *,
    order_id: Optional[str] = None,
    open_order_id: Optional[str] = None,
    ref_id: Optional[str] = None,
) -> int:
    """
    Marks unfilled `status='open'` anchors (where exit/close price is NULL and closed_quantity <= 0)
    matching `order_id` (`open_order_id`) or `ref_id` as `status='cancelled'`, returning rowcount.
    """
    p = Path(mem_db_path)
    if not p.exists():
        return 0
    oid = str(order_id or open_order_id or "").strip() or None
    rid = str(ref_id or "").strip() or None
    if not oid and not rid:
        return 0

    try:
        with closing(sqlite3.connect(str(p), timeout=30.0)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=30000")
            tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "option_sim_anchors" not in tables:
                return 0
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(option_sim_anchors)").fetchall()}
            match_clauses: List[str] = []
            params: List[Any] = []
            if oid:
                if "order_id" in cols and "open_order_id" in cols:
                    match_clauses.append("(order_id = ? OR open_order_id = ?)")
                    params.extend([oid, oid])
                elif "open_order_id" in cols:
                    match_clauses.append("open_order_id = ?")
                    params.append(oid)
                elif "order_id" in cols:
                    match_clauses.append("order_id = ?")
                    params.append(oid)
            if rid and "ref_id" in cols:
                match_clauses.append("ref_id = ?")
                params.append(rid)
            if not match_clauses:
                return 0

            guards = ["LOWER(COALESCE(status, '')) = 'open'"]
            if "exit_price" in cols:
                guards.append("exit_price IS NULL")
            if "close_price" in cols:
                guards.append("close_price IS NULL")
            if "closed_quantity" in cols:
                guards.append("COALESCE(closed_quantity, 0) <= 0")

            set_parts = ["status = 'cancelled'"]
            if "exit_reason" in cols:
                set_parts.append("exit_reason = COALESCE(exit_reason, 'unfilled_cancelled')")
            if "realized_pnl" in cols:
                set_parts.append("realized_pnl = NULL")
            if "realized_return_pct" in cols:
                set_parts.append("realized_return_pct = NULL")

            sql = (
                f"UPDATE option_sim_anchors SET {', '.join(set_parts)} "
                f"WHERE ({' OR '.join(match_clauses)}) AND {' AND '.join(guards)}"
            )
            cur = conn.execute(sql, tuple(params))
            return int(cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else 0)
    except sqlite3.Error:
        return 0


def _normalize_option_type_strict(raw_type: Any, strategy_hint: Any = None) -> str:
    s = str(raw_type or "").strip().lower().replace("long_", "").replace("short_", "")
    if s in ("call", "c"):
        return "call"
    if s in ("put", "p"):
        return "put"
    st = str(strategy_hint or "").strip().lower()
    if "put" in st and "call" not in st:
        return "put"
    if "call" in st and "put" not in st:
        return "call"
    return ""


def _extract_broker_option_id(rec: Dict[str, Any]) -> str:
    for k in ("broker_option_id", "option_id", "contract_id", "instrument_id"):
        v = str(rec.get(k) or "").strip()
        if v and not v.startswith("synthetic_cid:"):
            return v
    return ""


def _parse_utc_ts_strict(val: Any) -> Optional[datetime]:
    if not val:
        return None
    if isinstance(val, datetime):
        return val.astimezone(timezone.utc) if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
    try:
        return parse_timestamp(str(val))
    except Exception:
        return None


def allocate_option_lots_fifo(
    open_lots: Sequence[Dict[str, Any]],
    close_lots: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """C06 strict chronological FIFO option close allocation.

    Invariants:
    - Matches strictly by `broker_option_id` (when present on both open & close) OR full
      `(symbol, expiration_date, strike, option_type)` — NEVER dropping `option_type` (call/put)!
    - Strictly chronological FIFO (`close_ts >= open_ts`): NEVER matches an opening lot dated after the close!
    - Tracks remaining quantity on BOTH open lots and close lots so a partial match NEVER consumes an
      entire multi-contract close order ID (allowing a 2-contract close to cover two 1-contract opens!).
    """
    norm_opens: List[Dict[str, Any]] = []
    for idx, ol in enumerate(open_lots or []):
        if not isinstance(ol, dict):
            continue
        qty = _finite(ol.get("quantity"), 0.0)
        if qty <= 1e-6:
            continue
        ts_raw = ol.get("first_fill_ts") or ol.get("fill_ts") or ol.get("created_at") or ol.get("entry_ts")
        dt_o = _parse_utc_ts_strict(ts_raw)
        if dt_o is None:
            continue
        boid = _extract_broker_option_id(ol)
        sym = str(ol.get("symbol") or "").strip().upper()
        exp_d = str(ol.get("expiration_date") or ol.get("expiration") or "").strip()[:10]
        strike = round(_finite(ol.get("strike") if ol.get("strike") is not None else ol.get("strike_price"), 0.0), 4)
        otype = _normalize_option_type_strict(ol.get("option_type") or ol.get("type"), ol.get("strategy"))
        px = _finite(ol.get("fill_price") if ol.get("fill_price") is not None else ol.get("price"), 0.0)
        mult = max(1.0, _finite(ol.get("multiplier"), 100.0))
        norm_opens.append({
            "idx": idx,
            "lot_id": str(ol.get("lot_id") or ol.get("order_id") or ol.get("anchor_id") or f"open_{idx}"),
            "broker_option_id": boid,
            "symbol": sym,
            "expiration_date": exp_d,
            "strike": strike,
            "option_type": otype,
            "price": px,
            "multiplier": mult,
            "qty_total": float(qty),
            "qty_rem": float(qty),
            "ts": dt_o,
            "ts_str": str(ts_raw),
            "raw": ol,
        })

    norm_closes: List[Dict[str, Any]] = []
    for idx, cl in enumerate(close_lots or []):
        if not isinstance(cl, dict):
            continue
        qty = _finite(cl.get("processed_quantity") if cl.get("processed_quantity") is not None else cl.get("quantity"), 0.0)
        if qty <= 1e-6:
            continue
        ts_raw = cl.get("fill_ts") or cl.get("closed_at") or cl.get("created_at") or cl.get("exit_ts")
        dt_c = _parse_utc_ts_strict(ts_raw)
        if dt_c is None:
            continue
        boid = _extract_broker_option_id(cl)
        sym = str(cl.get("symbol") or "").strip().upper()
        exp_d = str(cl.get("expiration_date") or cl.get("expiration") or "").strip()[:10]
        strike = round(_finite(cl.get("strike") if cl.get("strike") is not None else cl.get("strike_price"), 0.0), 4)
        otype = _normalize_option_type_strict(cl.get("option_type") or cl.get("type"), cl.get("strategy"))
        px = _finite(cl.get("fill_price") if cl.get("fill_price") is not None else cl.get("price"), 0.0)
        mult = max(1.0, _finite(cl.get("multiplier"), 100.0))
        norm_closes.append({
            "idx": idx,
            "close_id": str(cl.get("close_id") or cl.get("order_id") or f"close_{idx}"),
            "broker_option_id": boid,
            "symbol": sym,
            "expiration_date": exp_d,
            "strike": strike,
            "option_type": otype,
            "price": px,
            "multiplier": mult,
            "qty_total": float(qty),
            "qty_rem": float(qty),
            "ts": dt_c,
            "ts_str": str(ts_raw),
            "raw": cl,
        })

    # Strictly chronological FIFO order
    norm_opens.sort(key=lambda x: (x["ts"], x["idx"]))
    norm_closes.sort(key=lambda x: (x["ts"], x["idx"]))

    def _same_contract(o_rec: Dict[str, Any], c_rec: Dict[str, Any]) -> bool:
        if o_rec["broker_option_id"] and c_rec["broker_option_id"]:
            return o_rec["broker_option_id"] == c_rec["broker_option_id"]
        if not (o_rec["symbol"] and c_rec["symbol"] and o_rec["expiration_date"] and c_rec["expiration_date"]):
            return False
        if not (o_rec["option_type"] in ("call", "put") and c_rec["option_type"] in ("call", "put")):
            return False
        return (
            o_rec["symbol"] == c_rec["symbol"]
            and o_rec["expiration_date"] == c_rec["expiration_date"]
            and abs(o_rec["strike"] - c_rec["strike"]) < 0.005
            and o_rec["option_type"] == c_rec["option_type"]
        )

    allocations: List[Dict[str, Any]] = []
    by_open_id: Dict[str, List[Dict[str, Any]]] = {o["lot_id"]: [] for o in norm_opens}

    for c_rec in norm_closes:
        for o_rec in norm_opens:
            if c_rec["qty_rem"] <= 1e-6:
                break
            if o_rec["qty_rem"] <= 1e-6:
                continue
            # Strict causality: NEVER match an opening lot dated after the close!
            if o_rec["ts"] > c_rec["ts"]:
                continue
            if not _same_contract(o_rec, c_rec):
                continue
            take_q = min(o_rec["qty_rem"], c_rec["qty_rem"])
            if take_q <= 1e-6:
                continue
            pnl_usd = round((c_rec["price"] - o_rec["price"]) * o_rec["multiplier"] * take_q, 4)
            alloc = {
                "open_lot_id": o_rec["lot_id"],
                "close_id": c_rec["close_id"],
                "broker_option_id": o_rec["broker_option_id"] or c_rec["broker_option_id"],
                "symbol": o_rec["symbol"],
                "expiration_date": o_rec["expiration_date"],
                "strike": o_rec["strike"],
                "option_type": o_rec["option_type"],
                "quantity": round(take_q, 6),
                "open_price": o_rec["price"],
                "close_price": c_rec["price"],
                "realized_pnl": pnl_usd,
                "open_ts": o_rec["ts_str"],
                "close_ts": c_rec["ts_str"],
            }
            allocations.append(alloc)
            by_open_id[o_rec["lot_id"]].append(alloc)
            o_rec["qty_rem"] = max(0.0, o_rec["qty_rem"] - take_q)
            c_rec["qty_rem"] = max(0.0, c_rec["qty_rem"] - take_q)

    return {
        "allocations": allocations,
        "by_open_id": by_open_id,
        "unmatched_open_lots": [o for o in norm_opens if o["qty_rem"] > 1e-6],
        "unmatched_close_lots": [c for c in norm_closes if c["qty_rem"] > 1e-6],
        "total_realized_pnl": round(sum(a["realized_pnl"] for a in allocations), 4),
    }


def close_option_anchor(
    mem_db_path: Path,
    *,
    anchor_id: Optional[str] = None,
    contract_id: Optional[str] = None,
    symbol: Optional[str] = None,
    option_type: Optional[str] = None,
    strike: Optional[float] = None,
    expiration_date: Optional[str] = None,
    exit_price: float,
    realized_pnl: float,
    exit_reason: str = "close",
    exit_ts: Optional[str] = None,
    closed_quantity: Optional[float] = None,
    processed_quantity: Optional[float] = None,
    close_order_id: Optional[str] = None,
    close_order_ids: Optional[Sequence[str]] = None,
    allow_closed_update: bool = False,
    is_aggregate: bool = False,
) -> bool:
    """
    Marks or incrementally updates option simulation anchor(s) across partial fills and multi-order
    closes using strict C06 chronological FIFO (`broker_option_id` or full `(symbol, expiry, strike,
    option_type)`), NEVER matching an opening lot dated after the close and NEVER dropping call/put.
    """
    p = Path(mem_db_path)
    if not p.exists():
        return False
    raw_q_in = closed_quantity if closed_quantity is not None else processed_quantity
    if raw_q_in is not None and _finite(raw_q_in, 0.0) <= 0.0:
        return False
    ts_s = str(exit_ts or utcnow())
    norm_ot = _normalize_option_type_strict(option_type) if option_type is not None else ""
    try:
        with closing(_connect_mem_db(p, readonly=False)) as conn, conn:
            ensure_option_sim_tables(conn)
            select_cols = (
                "anchor_id, contract_id, status, entry_ts, first_fill_ts, fill_price, entry_limit_price, quantity, "
                "peak_mark, trough_mark, exit_price, exit_reason, realized_pnl, closed_quantity, close_order_ids"
            )
            exit_dt_cmp = _parse_utc_ts_strict(ts_s)

            def _filter_chronological_anchors(candidates: Sequence[sqlite3.Row]) -> List[sqlite3.Row]:
                out_c: List[sqlite3.Row] = []
                for cand_r in candidates:
                    e_ts = cand_r["first_fill_ts"] or cand_r["entry_ts"]
                    if exit_dt_cmp is not None and e_ts:
                        e_dt = _parse_utc_ts_strict(str(e_ts))
                        # Strict causality: NEVER match an opening lot dated strictly after the close!
                        if e_dt is not None and e_dt > exit_dt_cmp:
                            continue
                    out_c.append(cand_r)
                return out_c

            matched_rows: List[sqlite3.Row] = []
            if anchor_id:
                matched_rows = _filter_chronological_anchors(
                    conn.execute(
                        f"SELECT {select_cols} FROM option_sim_anchors WHERE anchor_id = ? LIMIT 1",
                        (str(anchor_id),),
                    ).fetchall()
                )
            if not matched_rows and contract_id:
                matched_rows = _filter_chronological_anchors(
                    conn.execute(
                        f"SELECT {select_cols} FROM option_sim_anchors "
                        "WHERE contract_id = ? AND status = 'open' "
                        "ORDER BY COALESCE(first_fill_ts, entry_ts) ASC LIMIT 20",
                        (str(contract_id),),
                    ).fetchall()
                )
            if not matched_rows and symbol and expiration_date and strike is not None:
                if norm_ot in ("call", "put"):
                    matched_rows = _filter_chronological_anchors(
                        conn.execute(
                            f"SELECT {select_cols} FROM option_sim_anchors "
                            "WHERE symbol = ? AND expiration_date = ? AND ABS(strike - ?) < 0.001 "
                            "AND LOWER(option_type) = ? AND status = 'open' "
                            "ORDER BY COALESCE(first_fill_ts, entry_ts) ASC LIMIT 20",
                            (str(symbol).upper(), str(expiration_date), float(strike), norm_ot),
                        ).fetchall()
                    )
                elif not contract_id:
                    # Legacy callers omitting contract_id & option_type: match only when unambiguous
                    cand_all = _filter_chronological_anchors(
                        conn.execute(
                            f"SELECT {select_cols}, option_type FROM option_sim_anchors "
                            "WHERE symbol = ? AND expiration_date = ? AND ABS(strike - ?) < 0.001 AND status = 'open' "
                            "ORDER BY COALESCE(first_fill_ts, entry_ts) ASC LIMIT 20",
                            (str(symbol).upper(), str(expiration_date), float(strike)),
                        ).fetchall()
                    )
                    distinct_types = {str(r["option_type"] or "").lower() for r in cand_all if r["option_type"]}
                    if len(distinct_types) <= 1:
                        matched_rows = cand_all

            if not matched_rows and (allow_closed_update or close_order_id):
                if contract_id:
                    matched_rows = _filter_chronological_anchors(
                        conn.execute(
                            f"SELECT {select_cols} FROM option_sim_anchors "
                            "WHERE contract_id = ? AND LOWER(COALESCE(status, '')) != 'cancelled' "
                            "ORDER BY COALESCE(first_fill_ts, entry_ts) DESC LIMIT 10",
                            (str(contract_id),),
                        ).fetchall()
                    )
                if not matched_rows and symbol and expiration_date and strike is not None and norm_ot in ("call", "put"):
                    matched_rows = _filter_chronological_anchors(
                        conn.execute(
                            f"SELECT {select_cols} FROM option_sim_anchors "
                            "WHERE symbol = ? AND expiration_date = ? AND ABS(strike - ?) < 0.001 "
                            "AND LOWER(option_type) = ? AND LOWER(COALESCE(status, '')) != 'cancelled' "
                            "ORDER BY COALESCE(first_fill_ts, entry_ts) DESC LIMIT 10",
                            (str(symbol).upper(), str(expiration_date), float(strike), norm_ot),
                        ).fetchall()
                    )
            if not matched_rows:
                return False

            incoming_oids = [str(x) for x in (close_order_ids or []) if x]
            if close_order_id and str(close_order_id) not in incoming_oids:
                incoming_oids.append(str(close_order_id))

            ex_px_in = max(0.0, _finite(exit_price, 0.0))
            rem_incoming_q: Optional[float] = float(_finite(raw_q_in, 0.0)) if raw_q_in is not None else None
            total_incoming_q = float(rem_incoming_q) if (rem_incoming_q is not None and rem_incoming_q > 1e-6) else None
            any_updated = False

            # Allocate chronologically across FIFO matched_rows (single row when is_aggregate or anchor_id specified)
            rows_to_process = matched_rows[:1] if (is_aggregate or anchor_id or rem_incoming_q is None) else matched_rows
            for row in rows_to_process:
                if rem_incoming_q is not None and rem_incoming_q <= 1e-6 and any_updated:
                    break

                entry_px = max(0.01, _finite(row["fill_price"] or row["entry_limit_price"], exit_price))
                total_qty = max(1.0, float(int(row["quantity"] or 1)))
                prev_status = str(row["status"] or "open")
                prev_closed_q = max(0.0, _finite(row["closed_quantity"], total_qty if (prev_status == "closed" and not is_aggregate) else 0.0))
                prev_ex_px = max(0.0, _finite(row["exit_price"], 0.0))
                prev_rpnl = _finite(row["realized_pnl"], 0.0)
                existing_reason = row["exit_reason"]
                try:
                    seen_oids = list(json.loads(row["close_order_ids"] or "[]"))
                    if not isinstance(seen_oids, list):
                        seen_oids = []
                except Exception:
                    seen_oids = []

                traj_action = None
                cid_lookup = str(row["contract_id"] or contract_id or "")
                if cid_lookup and not _is_meaningful_exit_reason(exit_reason) and not _is_meaningful_exit_reason(existing_reason):
                    t_row = conn.execute(
                        "SELECT recommended_action FROM option_sim_trajectories "
                        "WHERE contract_id = ? AND recommended_action IN ('sim_peak_harvest', 'sim_divergence_stop', 'opportunity_cost_rotation') "
                        "ORDER BY observed_at DESC LIMIT 1",
                        (cid_lookup,),
                    ).fetchone()
                    if t_row and t_row[0]:
                        traj_action = str(t_row[0])

                # Idempotent guard when close_order_id was already folded into this anchor
                if close_order_id and str(close_order_id) in seen_oids and not is_aggregate:
                    healed_reason = normalize_exit_reason(
                        exit_reason,
                        existing_reason=existing_reason,
                        trajectory_action=traj_action,
                        realized_pnl=prev_rpnl,
                        entry_price=entry_px,
                        exit_price=prev_ex_px,
                        mfe_pct=_finite_opt(row["peak_mark"] and ((float(row["peak_mark"]) - entry_px) / entry_px * 100.0)),
                    )
                    if healed_reason != str(existing_reason or ""):
                        conn.execute(
                            "UPDATE option_sim_anchors SET exit_reason = ? WHERE anchor_id = ?",
                            (healed_reason, str(row["anchor_id"])),
                        )
                    any_updated = True
                    continue

                if is_aggregate:
                    eff_closed_q = min(total_qty, max(0.0, _finite(raw_q_in, total_qty)))
                    agg_ex_px = ex_px_in
                    agg_rpnl = _finite(realized_pnl, (agg_ex_px - entry_px) * 100.0 * max(1.0, eff_closed_q))
                    merged_oids = list(dict.fromkeys(seen_oids + incoming_oids))
                    consumed_q = eff_closed_q
                else:
                    rem_q = max(0.0, total_qty - prev_closed_q)
                    leg_q = max(0.0, float(rem_incoming_q)) if rem_incoming_q is not None else (rem_q if rem_q > 1e-6 else total_qty)
                    if prev_status == "closed" and rem_q <= 1e-6 and not incoming_oids:
                        peak_cur = max(_finite(row["peak_mark"], entry_px), prev_ex_px)
                        mfe_cur = round((peak_cur - entry_px) / entry_px * 100.0, 3)
                        healed_reason = normalize_exit_reason(
                            exit_reason,
                            existing_reason=existing_reason,
                            trajectory_action=traj_action,
                            realized_pnl=prev_rpnl,
                            entry_price=entry_px,
                            exit_price=prev_ex_px,
                            mfe_pct=mfe_cur,
                        )
                        if healed_reason != str(existing_reason or ""):
                            conn.execute(
                                "UPDATE option_sim_anchors SET exit_reason = ? WHERE anchor_id = ?",
                                (healed_reason, str(row["anchor_id"])),
                            )
                            return True
                        return False
                    eff_add_q = min(leg_q, rem_q) if rem_q > 1e-6 else leg_q
                    if total_incoming_q is not None and eff_add_q < total_incoming_q - 1e-6:
                        leg_rpnl = (ex_px_in - entry_px) * 100.0 * eff_add_q
                    else:
                        leg_rpnl = _finite(realized_pnl, (ex_px_in - entry_px) * 100.0 * eff_add_q)
                    eff_closed_q = min(total_qty, prev_closed_q + eff_add_q)
                    denom_q = max(1e-6, prev_closed_q + eff_add_q)
                    agg_ex_px = ((prev_closed_q * prev_ex_px) + (eff_add_q * ex_px_in)) / denom_q if prev_closed_q > 1e-6 else ex_px_in
                    agg_rpnl = (prev_rpnl + leg_rpnl) if prev_closed_q > 1e-6 else leg_rpnl
                    merged_oids = list(dict.fromkeys(seen_oids + incoming_oids))
                    consumed_q = eff_add_q

                if rem_incoming_q is not None:
                    rem_incoming_q = max(0.0, rem_incoming_q - consumed_q)

                new_status = "closed" if (eff_closed_q >= total_qty - 1e-6 or raw_q_in is None) else "open"
                peak_m = max(_finite(row["peak_mark"], entry_px), ex_px_in, agg_ex_px)
                trough_candidates = [x for x in (_finite(row["trough_mark"], entry_px), ex_px_in, agg_ex_px) if x > 0]
                trough_m = min(trough_candidates) if trough_candidates else _finite(row["trough_mark"], entry_px)
                mfe_pct = round((peak_m - entry_px) / entry_px * 100.0, 3)
                mae_pct = round((trough_m - entry_px) / entry_px * 100.0, 3)
                basis_qty = total_qty if new_status == "closed" else max(1.0, eff_closed_q)
                ret_pct = round(agg_rpnl / max(1.0, entry_px * 100.0 * basis_qty) * 100.0, 3)
                norm_reason = normalize_exit_reason(
                    exit_reason,
                    existing_reason=existing_reason,
                    trajectory_action=traj_action,
                    realized_pnl=agg_rpnl,
                    entry_price=entry_px,
                    exit_price=agg_ex_px,
                    mfe_pct=mfe_pct,
                )
                flat_ts_val = ts_s if new_status == "closed" else None
                conn.execute(
                    """
                    UPDATE option_sim_anchors
                    SET status = ?,
                        peak_mark = ?,
                        trough_mark = ?,
                        mfe_pct = ?,
                        mae_pct = ?,
                        exit_ts = ?,
                        exit_price = ?,
                        exit_reason = ?,
                        realized_pnl = ?,
                        realized_return_pct = ?,
                        closed_quantity = ?,
                        close_order_ids = ?,
                        last_fill_ts = ?,
                        flat_ts = COALESCE(flat_ts, ?)
                    WHERE anchor_id = ?
                    """,
                    (
                        new_status,
                        round(peak_m, 4),
                        round(trough_m, 4),
                        mfe_pct,
                        mae_pct,
                        ts_s,
                        round(agg_ex_px, 4),
                        norm_reason,
                        round(agg_rpnl, 2),
                        ret_pct,
                        round(eff_closed_q, 4),
                        json.dumps(merged_oids),
                        ts_s,
                        flat_ts_val,
                        str(row["anchor_id"]),
                    ),
                )
                any_updated = True
            return any_updated
    except sqlite3.Error:
        return False


# ---------------------------------------------------------------------------
# Live Held Option Sim-vs-Reality Calculus & Optimal Stopping Evaluator
# ---------------------------------------------------------------------------

def _bsm_option_price_pure(
    spot: float,
    strike: float,
    dte_days: float,
    iv: float,
    option_type: str = "call",
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.0,
) -> float:
    """Pure-math Black-Scholes-Merton European/intrinsic floor valuation using `norm_cdf` (zero external deps)."""
    s = max(1e-4, _finite(spot, 0.0))
    k = max(1e-4, _finite(strike, s))
    sigma = max(0.05, min(5.0, _finite(iv, 0.35)))
    t_yrs = max(1e-6, _finite(dte_days, 0.01) / 365.0)
    q_eff = max(0.0, min(0.15, _finite(dividend_yield, 0.0)))
    is_call = str(option_type or "call").lower().startswith("c")
    sqrt_t = math.sqrt(t_yrs)
    d1 = (math.log(s / k) + (float(risk_free_rate) - q_eff + 0.5 * sigma * sigma) * t_yrs) / max(1e-6, sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = math.exp(-float(risk_free_rate) * t_yrs)
    disc_q = math.exp(-q_eff * t_yrs)
    if is_call:
        px = s * disc_q * norm_cdf(d1) - k * disc * norm_cdf(d2)
        intr = max(0.0, s - k)
    else:
        px = k * disc * norm_cdf(-d2) - s * disc_q * norm_cdf(-d1)
        intr = max(0.0, k - s)
    return max(intr, px)


def reprice_option_ci_quantiles(
    ci_signal: Dict[str, Any],
    *,
    spot: float,
    strike: float,
    dte_days: float,
    iv: float,
    option_type: str = "call",
    horizon_trading_hrs: float = 1.0,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.0,
    spot_vol_rho: Optional[float] = None,
) -> Dict[str, float]:
    """
    SOTA-2 Correlated Spot-Vol Copula Option Repricing:
    Reprices a call or put across the 9 conformalized underlying price quantiles (`q10..q90`)
    plus outer 5% ES wings coupled to volatility quantiles (`vol_q10, vol_q50, vol_q90`, fallback `iv`)
    via an exact Bivariate Gaussian Copula with smile-implied correlation `spot_vol_rho` (default `-0.45`),
    at exact calendar-day-adjusted horizon `dte_next`.
    """
    s_ref = max(0.01, _finite(spot, 1.0))
    iv_ref = max(0.08, _finite(iv, 0.35))
    q_eff = max(0.0, min(0.15, _finite(dividend_yield, 0.0)))
    h_hrs = max(0.0, _finite(horizon_trading_hrs, 1.0))
    # Idempotently align CI spot quantiles to `h_hrs` so daily_5d (32.5h) or 2h/30m signals are
    # never repriced at a mismatched 1h theta horizon (non-mutating; no-op when horizon_key absent).
    if isinstance(ci_signal, dict) and h_hrs > 0.0 and (ci_signal.get("horizon_key") or ci_signal.get("horizon_trading_hrs")):
        try:
            from .ci_foundation_engine import scale_ci_signal_to_horizon
            ci_signal = scale_ci_signal_to_horizon(ci_signal, target_trading_hrs=h_hrs)
        except Exception:
            pass
    # Calendar-day unit conversion: intraday horizons (<= 6.5h) advance wall-clock calendar days by h / 24.0;
    # multi-day trading horizons convert full 6.5h trading days via 365/252 calendar scaling.
    if h_hrs <= 6.5:
        delta_cal_days = h_hrs / 24.0
    else:
        full_td = math.floor(h_hrs / 6.5)
        rem_h = h_hrs - full_td * 6.5
        delta_cal_days = full_td * (365.0 / 252.0) + (rem_h / 24.0)
    dte_next = max(0.01, _finite(dte_days, 7.0) - delta_cal_days)

    ci_spot_opt = _finite_opt(ci_signal.get("spot"))
    spot_scale = (
        min(1.50, max(0.65, s_ref / ci_spot_opt))
        if (ci_spot_opt is not None and ci_spot_opt > 0.0)
        else 1.0
    )

    q50_raw = _finite(ci_signal.get("q50"), 0.0)
    q50_s = (q50_raw * spot_scale) if q50_raw > 0.0 else s_ref

    q_keys = ("q10", "q20", "q30", "q40", "q50", "q60", "q70", "q80", "q90")
    raw_qs: List[Optional[float]] = []
    for qk in q_keys:
        v_opt = _finite_opt(ci_signal.get(qk))
        raw_qs.append((v_opt * spot_scale) if (v_opt is not None and v_opt > 0.0) else None)
    if raw_qs[4] is None:
        raw_qs[4] = q50_s

    # Fill missing interior/boundary quantiles conservatively around q50
    for idx in range(3, -1, -1):
        if raw_qs[idx] is None:
            raw_qs[idx] = raw_qs[idx + 1]
    for idx in range(5, 9):
        if raw_qs[idx] is None:
            raw_qs[idx] = raw_qs[idx - 1]
    s_quantiles = sorted(float(v or q50_s) for v in raw_qs)
    # Zero-drift-center median shift when OOS brier_skill <= 0 (or directional_weight <= 0) so negative-Brier
    # directional noise never leaks into option fair value while preserving calibrated conformal log-width and vol quantiles.
    bs_ci_opt = _finite_opt(ci_signal.get("brier_skill"))
    dw_ci_opt = _finite_opt(ci_signal.get("directional_weight"))
    if ((bs_ci_opt is not None and bs_ci_opt <= 0.0) or (dw_ci_opt is not None and dw_ci_opt <= 0.0)) and s_quantiles[4] > 0.0:
        center_scale = s_ref / s_quantiles[4]
        s_quantiles = [max(0.01, sq * center_scale) for sq in s_quantiles]
    q10_s = max(0.01, s_quantiles[0])
    q50_mid = max(0.01, s_quantiles[4])
    q90_s = max(0.01, s_quantiles[-1])
    # Gaussian Expected-Shortfall outer 5% wings (z_ES(0.95) / z_0.90 = 2.0627 / 1.28155 = 1.6095)
    s_tail_lo = max(0.01, q50_mid * ((q10_s / q50_mid) ** 1.6095)) if q10_s < q50_mid else q10_s
    s_tail_hi = max(0.01, q50_mid * ((q90_s / q50_mid) ** 1.6095)) if q90_s > q50_mid else q90_s
    # Exact 1.00 total probability mass with exact Gaussian normal scores z_S for Copula coupling
    z_scores = (-2.06271, -1.28155, -0.84162, -0.52440, -0.25335, 0.0, 0.25335, 0.52440, 0.84162, 1.28155, 2.06271)
    quad_nodes = (
        [(s_tail_lo, 0.05, z_scores[0])]
        + [(sq, 0.10, z_scores[i + 1]) for i, sq in enumerate(s_quantiles)]
        + [(s_tail_hi, 0.05, z_scores[-1])]
    )

    vol_cur = _finite(ci_signal.get("vol_current"), 0.0)
    dte_in = _finite(dte_days, 7.0)
    h_eff_vol = max(0.01, h_hrs)
    iv_vols: List[float] = []
    for vk in ("vol_q10", "vol_q50", "vol_q90"):
        vq_opt = _finite_opt(ci_signal.get(vk))
        if vq_opt is None or vq_opt <= 0.0:
            iv_vols.append(iv_ref)
        elif vol_cur > 1e-6:
            raw_ratio = min(1.45, max(0.70, vq_opt / vol_cur))
            if dte_in >= 3.0 and h_eff_vol <= 2.0:
                w_h = min(1.0, math.sqrt((h_eff_vol / 6.5) / max(dte_in * (252.0 / 365.0), h_eff_vol / 6.5)))
                if raw_ratio < 1.0:
                    ratio = max(0.96, 1.0 + (raw_ratio - 1.0) * w_h)
                else:
                    ratio = min(1.45, 1.0 + (raw_ratio - 1.0) * w_h)
            else:
                ratio = raw_ratio
            iv_vols.append(max(0.05, min(5.0, iv_ref * ratio)))
        elif vq_opt >= 0.05:
            iv_vols.append(max(0.05, min(5.0, vq_opt)))
        else:
            iv_vols.append(iv_ref)
    iv_vols.sort()

    # Gaussian Copula coupling: Z_V | (Z_S = z_s) ~ N(rho * z_s, 1 - rho^2)
    # Marginal vol bucket weights (0.25, 0.50, 0.25) correspond to exact normal cutpoints +/- 0.67448975
    raw_rho_in = spot_vol_rho if spot_vol_rho is not None else ci_signal.get("spot_vol_rho", ci_signal.get("rho"))
    rho_val = max(-0.90, min(0.90, _finite(raw_rho_in, -0.45))) if raw_rho_in is not None else -0.45
    sigma_perp = math.sqrt(max(1e-4, 1.0 - rho_val * rho_val))
    c_lo_z = -0.6744897501960817
    c_hi_z = 0.6744897501960817

    weighted_samples: List[Tuple[float, float]] = []
    for s_q, s_wt, z_s in quad_nodes:
        if abs(rho_val) < 1e-6:
            cond_v_weights = (0.25, 0.50, 0.25)
        else:
            w_lo = norm_cdf((c_lo_z - rho_val * z_s) / sigma_perp)
            w_hi = 1.0 - norm_cdf((c_hi_z - rho_val * z_s) / sigma_perp)
            w_mid = max(0.0, 1.0 - w_lo - w_hi)
            w_sum = max(1e-9, w_lo + w_mid + w_hi)
            cond_v_weights = (w_lo / w_sum, w_mid / w_sum, w_hi / w_sum)
        for iv_q, vw in zip(iv_vols, cond_v_weights):
            px_q = _bsm_option_price_pure(
                spot=s_q,
                strike=strike,
                dte_days=dte_next,
                iv=iv_q,
                option_type=option_type,
                risk_free_rate=risk_free_rate,
                dividend_yield=q_eff,
            )
            weighted_samples.append((px_q, vw * s_wt))

    weighted_samples.sort(key=lambda item: item[0])

    def _weighted_quantile(prob: float) -> float:
        cum = 0.0
        target = min(1.0, max(0.0, prob))
        for val, wt in weighted_samples:
            cum += wt
            if cum >= target - 1e-9:
                return val
        return weighted_samples[-1][0]

    opt_mean = sum(val * wt for val, wt in weighted_samples)
    return {
        "dte_next": round(dte_next, 5),
        "spot_vol_rho": round(rho_val, 4),
        "opt_q10_60m": round(_weighted_quantile(0.10), 4),
        "opt_q30_60m": round(_weighted_quantile(0.30), 4),
        "opt_q50_60m": round(_weighted_quantile(0.50), 4),
        "opt_q70_60m": round(_weighted_quantile(0.70), 4),
        "opt_q90_60m": round(_weighted_quantile(0.90), 4),
        "opt_mean_60m": round(opt_mean, 4),
    }


def evaluate_compounded_rotation_opportunity(
    *,
    held_symbol: str,
    held_contract_id: str,
    held_mid: float,
    held_bid: float,
    held_ask: float,
    held_qty: int,
    held_dte_days: float,
    held_cont_edge_usd: float,
    held_cluster: str = "unclassified",
    held_delta_usd: float = 0.0,
    replacement_candidates: Optional[Sequence[Dict[str, Any]]] = None,
    pool_headroom_usd: Optional[float] = None,
    cluster_headroom_map: Optional[Dict[str, float]] = None,
    delta_corridor_headroom_usd: Optional[float] = None,
    theta_headroom_usd: Optional[float] = None,
    held_theta_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compounded Look-Ahead Opportunity-Cost Evaluator:
      g_held = cont_edge_usd / (max(25, held_mid * 100) * tau_held)
      g*     = (EV_cand - switch_cost) / (Outlay_cand * tau_cand)
    Evaluates whether a binding portfolio constraint (pool headroom, cluster cap, or delta corridor)
    blocks a top `sniper_qualified` candidate that strictly dominates the held position net of
    bid-ask + maker + fee switching costs.
    """
    tau_held = max(0.75, min(5.0, max(1.0, _finite(held_dte_days, 14.0)) * 0.30))
    held_capital_1c = max(25.0, _finite(held_mid, 1.0) * 100.0)
    g_held = _finite(held_cont_edge_usd, 0.0) / (held_capital_1c * tau_held)
    exit_half_spread_1c = 0.5 * max(0.0, _finite(held_ask, 0.0) - _finite(held_bid, 0.0)) * 100.0

    best: Dict[str, Any] = {
        "g_held_daily": round(g_held, 5),
        "tau_held_days": round(tau_held, 3),
        "constraint_binding": False,
        "binding_reason": "",
        "best_candidate_symbol": None,
        "best_candidate_contract_id": None,
        "best_candidate_g_net": None,
        "best_candidate_net_ev_usd": None,
        "dominates_held": False,
    }
    if not replacement_candidates:
        return best

    best_rank = (-1, -1, -1e9)
    for cand in replacement_candidates:
        if not isinstance(cand, dict):
            continue
        c_cid = str(cand.get("contract_id") or "")
        c_sym = str(cand.get("symbol") or "").strip().upper()
        if not c_sym or c_cid == str(held_contract_id) or c_sym == str(held_symbol or "").strip().upper():
            continue
        if not (cand.get("sniper_qualified") or cand.get("execution_eligible")):
            continue
        if cand.get("cooldown_or_veto_blocked") or cand.get("earnings_iv_crush_veto"):
            continue
        c_pop = max(_finite(cand.get("gpu_mc_pop"), 0.0), _finite(cand.get("gpu_first_passage_tp_pop"), 0.0))
        if c_pop < 0.48:
            continue
        c_bid = _finite(cand.get("bid"), 0.0)
        c_ask = _finite(cand.get("ask"), 0.0)
        if c_bid <= 0.0 or c_ask < c_bid:
            continue
        c_sp_frac = (c_ask - c_bid) / max(0.01, 0.5 * (c_bid + c_ask))
        if c_sp_frac > 0.065:
            continue
        maker_px = _finite(cand.get("maker_entry_price"), 0.0)
        entry_px = maker_px if (0.0 < maker_px <= c_ask) else c_ask
        outlay_cand = max(50.0, entry_px * 100.0)
        c_ev = _finite_opt(cand.get("calibrated_ev_usd"))
        if c_ev is None:
            c_ev = _finite_opt(cand.get("calibrated_expected_ev_usd"))
        if c_ev is None:
            c_ev = _finite(cand.get("gpu_pathwise_ev"), _finite(cand.get("gpu_mc_ev"), 0.0))
        if c_ev <= 0.0:
            continue

        # Check whether a portfolio constraint actually binds against opening this candidate without rotating
        c_cluster = str(cand.get("theme") or cand.get("cluster") or "unclassified")
        binds = False
        bind_tag = ""
        if pool_headroom_usd is not None and float(pool_headroom_usd) < outlay_cand:
            binds = True
            bind_tag = "pool_headroom"
        elif (
            isinstance(cluster_headroom_map, dict)
            and c_cluster == str(held_cluster or "unclassified")
            and c_cluster in cluster_headroom_map
            and float(cluster_headroom_map[c_cluster]) < outlay_cand
        ):
            binds = True
            bind_tag = f"cluster_cap:{c_cluster}"
        elif delta_corridor_headroom_usd is not None:
            c_delta_raw = _finite((cand.get("greeks") or {}).get("delta"), _finite(cand.get("delta"), 0.0))
            c_spot = _finite(cand.get("spot"), _finite(cand.get("strike"), 50.0))
            c_d_usd = 100.0 * c_delta_raw * c_spot
            if (held_delta_usd * c_d_usd > 0.0) and abs(c_d_usd) > max(0.0, float(delta_corridor_headroom_usd)):
                binds = True
                bind_tag = "delta_corridor"
        if not binds and theta_headroom_usd is not None:
            c_theta_raw = _finite((cand.get("greeks") or {}).get("theta"), _finite(cand.get("theta"), 0.0))
            c_theta_burn = abs(min(0.0, c_theta_raw)) * 100.0
            if c_theta_burn > max(0.0, float(theta_headroom_usd)) + 1e-6:
                if held_theta_usd is None:
                    binds = True
                    bind_tag = "theta_headroom"
                else:
                    freed_th = abs(float(held_theta_usd))
                    if freed_th > 1e-6 and (max(0.0, float(theta_headroom_usd)) + freed_th) >= c_theta_burn - 1e-6:
                        binds = True
                        bind_tag = "theta_headroom"

        c_dte = max(5.0, _finite(cand.get("dte_days"), 14.0))
        tau_cand = max(1.0, min(5.0, c_dte * 0.30))
        entry_slip_1c = max(1.0, max(0.0, entry_px - 0.5 * (c_bid + c_ask)) * 100.0 + 0.35 * (c_ask - c_bid) * 100.0)
        fee_roundtrip = 0.08
        switch_cost = exit_half_spread_1c + entry_slip_1c + fee_roundtrip
        net_ev = float(c_ev) - switch_cost
        g_star = net_ev / (outlay_cand * tau_cand)
        dominates = bool(
            binds
            and net_ev >= max(8.0, 1.75 * max(0.0, _finite(held_cont_edge_usd, 0.0)))
            and g_star >= max(g_held + 0.025, 0.030)
        )
        cand_rank = (1 if dominates else 0, 1 if binds else 0, g_star)

        if cand_rank > best_rank:
            best_rank = cand_rank
            best = {
                "g_held_daily": round(g_held, 5),
                "tau_held_days": round(tau_held, 3),
                "constraint_binding": binds,
                "binding_reason": bind_tag,
                "best_candidate_symbol": c_sym,
                "best_candidate_contract_id": c_cid,
                "best_candidate_g_net": round(g_star, 5),
                "best_candidate_net_ev_usd": round(net_ev, 2),
                "switch_cost_usd": round(switch_cost, 2),
                "dominates_held": dominates,
            }
    return best


def compute_armed_trailing_stop_floor(
    entry_premium: float,
    peak_mark: Optional[float],
    *,
    stop_loss_frac: float = 0.25,
    abtp_tightness_factor: float = 1.0,
    prior_stop_floor: Optional[float] = None,
    early_be_mfe_frac: float = 0.075,
    early_be_floor_frac: float = 0.005,
) -> Tuple[float, bool]:
    """Computes the armed profit-protection trailing stop floor (and whether a profit stop is armed).

    Matches `monitor_options` ratchet schedule so `evaluate_held_option_sim_vs_reality` never
    proposes loosening an already-armed profit-protection floor below `prior_stop_floor`.
    Returns `(armed_stop_floor, is_profit_stop_armed)`.
    """
    prem = max(0.01, _finite(entry_premium, 1.0))
    peak = max(prem, _finite(peak_mark, prem))
    base_stop = round(prem * max(0.05, 1.0 - max(0.05, float(stop_loss_frac))), 2)
    tight = min(1.0, max(0.65, _finite(abtp_tightness_factor, 1.0)))
    opt_dip = round(1.0 - 0.12 * tight, 4)

    def _fl_c(val: float) -> float:
        return math.floor(float(val) * 100.0 + 1e-9) / 100.0

    low15_mult = 1.06 if tight < 0.92 else 1.04
    low10_mult = 1.02 if tight < 0.92 else 1.01
    early_mfe_mult = 1.0 + max(0.01, float(early_be_mfe_frac))
    early_fl_mult = 1.0 + max(0.0, float(early_be_floor_frac))

    profit_armed = False
    if peak >= prem * 2.50:
        floor_px = _fl_c(max(prem * 2.10, peak * opt_dip))
        profit_armed = True
    elif peak >= prem * 2.00:
        floor_px = _fl_c(max(prem * 1.72, peak * opt_dip))
        profit_armed = True
    elif peak >= prem * 1.75:
        floor_px = _fl_c(max(prem * 1.52, peak * opt_dip))
        profit_armed = True
    elif peak >= prem * 1.50:
        floor_px = _fl_c(max(prem * 1.32, peak * opt_dip))
        profit_armed = True
    elif peak >= prem * 1.35:
        floor_px = _fl_c(max(prem * 1.22, peak * opt_dip))
        profit_armed = True
    elif peak >= prem * 1.25:
        floor_px = _fl_c(max(prem * 1.12, peak * opt_dip))
        profit_armed = True
    elif peak >= prem * 1.15:
        floor_px = _fl_c(max(prem * low15_mult, peak * opt_dip))
        profit_armed = True
    elif peak >= prem * 1.10:
        floor_px = _fl_c(max(prem * low10_mult, peak * opt_dip))
        profit_armed = True
    elif peak >= prem * early_mfe_mult:
        floor_px = _fl_c(max(prem * early_fl_mult, peak * opt_dip))
        profit_armed = True
    else:
        floor_px = base_stop

    if prior_stop_floor is not None:
        psf = _finite(prior_stop_floor, 0.0)
        if psf > 0.0:
            floor_px = max(floor_px, round(psf, 4))
            if psf >= prem:
                profit_armed = True
    return round(floor_px, 4), bool(profit_armed)


def evaluate_held_option_sim_vs_reality(
    *,
    contract_id: str,
    symbol: str,
    option_type: str,
    strike: float,
    dte_days: float,
    entry_premium: float,
    quantity: int,
    bid: float,
    ask: float,
    spot: float,
    iv: float,
    delta: Optional[float] = None,
    gamma: Optional[float] = None,
    theta: Optional[float] = None,
    vega: Optional[float] = None,
    peak_mark: Optional[float] = None,
    target_pnl_frac: float = 0.35,
    stop_loss_frac: float = 0.25,
    live_nlp_score: float = 0.0,
    fp_drift: float = 0.0,
    l2_obi: Optional[float] = None,
    is_perfect_storm: bool = False,
    aligned_conviction: bool = False,
    gpu_research: Optional[Dict[str, Any]] = None,
    anchor: Optional[Dict[str, Any]] = None,
    recent_trajectory: Optional[Sequence[Dict[str, Any]]] = None,
    now_dt: Optional[datetime] = None,
    ci_signal: Optional[Dict[str, Any]] = None,
    mins_since_open: Optional[float] = None,
    dividend_yield: float = 0.0,
    ex_dividend_date: Optional[str] = None,
    dividend_per_share: float = 0.0,
    replacement_candidates: Optional[Sequence[Dict[str, Any]]] = None,
    pool_headroom_usd: Optional[float] = None,
    cluster_headroom_map: Optional[Dict[str, float]] = None,
    delta_corridor_headroom_usd: Optional[float] = None,
    theta_headroom_usd: Optional[float] = None,
    held_cluster: str = "unclassified",
    held_delta_usd: float = 0.0,
    held_theta_usd: Optional[float] = None,
    is_overnight_exempt: Optional[bool] = None,
    macro_regime: Optional[str] = None,
    safe_haven_symbols: Optional[Sequence[str]] = None,
    t0_min_bid_pnl_frac: Optional[float] = None,
    t0_min_profit_usd: Optional[float] = None,
    abtp_tightness_factor: Optional[float] = None,
    mins_to_close: Optional[float] = None,
    abtp_enabled: bool = True,
    min_runner_pop_vel: float = -0.05,
    runner_min_edge_usd: float = 1.50,
    runner_min_edge_outlay_frac: float = 0.010,
    abtp_peak_min_hwm_gain: float = 0.095,
    abtp_peak_pullback_frac: float = 0.04,
    abtp_max_profit_score_threshold: float = 0.78,
    in_pre_weekend_audit: bool = False,
    price_hurst_dfa: Optional[float] = None,
    rough_vol_hurst: Optional[float] = None,
    rough_hurst_h: Optional[float] = None,
    snell_surface: Optional[Any] = None,
    prior_stop_floor: Optional[float] = None,
    side: str = "long",
) -> Dict[str, Any]:
    """
    Performs continuous-time Simulation-vs-Reality divergence analysis and Snell-envelope
    optimal stopping on a held option position:
      1. Standardized path residual z_t & Normal-Normal conjugate posterior drift mu_post(t)
         with exact pre-trade parity (`l2_obi` + `ci_signal` directional drift in `live_prior_mu`,
         unified `stop_loss_frac=0.25`, and exact `_VARIANCE_HOURS_PER_YEAR` variance clock)
      2. Separated `phys_pop` (P(>0%)) vs `fp_tp_pop` (P(hit TP before SL)) — eliminating phantom
         `t=0` `delta_pop_from_entry` jumps — plus exact three-outcome barrier EV (no full-SL tax on winners)
      3. SOTA-1 Physical-Measure GPU Snell-Envelope live stopping evaluation `C*(t, S, iv)` (< 10us)
      4. SOTA-2 Correlated Spot-Vol Gaussian Copula repricing of Mamba-3 CI quantiles
      5. Action classification:
         - 'sim_peak_harvest': green winner whose continuation edge turned negative / Snell `bid >= C*`
         - 'sim_runner_extension': reality beating pre-trade simulation cone -> extend target 1.18x
         - 'sim_divergence_stop': statistically falsified drift cone / Snell collapse / collapsing POP
         - 'opportunity_cost_rotation': stagnant trade strictly dominated net of switching costs under binding constraint
         - 'hold': thesis intact
    """
    prem = max(0.01, _finite(entry_premium, 1.0))
    qty = max(1, int(_finite(quantity, 1)))
    bid_v = max(0.0, _finite(bid, 0.0))
    ask_v = max(bid_v, _finite(ask, bid_v))
    mid_v = 0.5 * (bid_v + ask_v) if ask_v > 0 else prem
    iv_v = max(0.08, _finite(iv, 0.35))
    opt_t = str(option_type or "call").lower()
    is_call = opt_t.startswith("c")
    gpu = dict(gpu_research or {})
    q_div = max(
        0.0,
        min(
            0.15,
            _finite(
                dividend_yield,
                _finite(gpu.get("dividend_yield"), _finite((anchor or {}).get("dividend_yield"), 0.0)),
            ),
        ),
    )
    ex_div_dt = ex_dividend_date or gpu.get("ex_dividend_date") or (anchor or {}).get("ex_dividend_date")
    s_v = _finite(spot, 0.0)
    if s_v <= 0.0:
        s_v = implied_spot_from_bs_delta(
            strike=strike,
            iv=iv_v,
            dte_days=dte_days,
            delta=_finite(delta, 0.50 if is_call else -0.50),
            option_type=opt_t,
            dividend_yield=q_div,
        )

    # Resolve Mamba-3 CI weights early so live_prior_mu shares exact pre-trade parity with options_worker
    has_ci = isinstance(ci_signal, dict)
    w_ci = min(1.0, max(0.0, _finite(ci_signal.get("effective_weight"), 0.0))) if has_ci else 0.0
    w_ci_dir = 0.0
    if has_ci and w_ci > 0.0:
        from .ci_foundation_engine import resolve_ci_directional_weight
        w_ci_dir = resolve_ci_directional_weight(ci_signal, now_utc=now_dt)

    # Smooth overnight catalyst retention in trading-session time so 6h wall-clock Hawkes decay
    # does not strip entry catalyst conviction at 09:35 ET when no opposing news has arrived.
    eff_nlp = _finite(live_nlp_score, 0.0)
    eff_aligned_conviction = bool(aligned_conviction)
    retained_catalyst_aligned = False
    if isinstance(anchor, dict):
        anchor_nlp = _finite(anchor.get("entry_nlp_score"), 0.0)
        if abs(anchor_nlp) >= 0.65 and (eff_nlp * anchor_nlp) >= -0.05:
            exp_ts_eval = get_anchor_exposure_start_ts(anchor) or utcnow()
            _, anchor_mkt_hrs = effective_trading_hours_elapsed(exp_ts_eval, now_dt=now_dt)
            session_decayed_nlp = anchor_nlp * math.exp(-0.693147 * max(0.0, anchor_mkt_hrs) / 6.5)
            if anchor_nlp > 0.0 and session_decayed_nlp > eff_nlp:
                eff_nlp = session_decayed_nlp
            elif anchor_nlp < 0.0 and session_decayed_nlp < eff_nlp:
                eff_nlp = session_decayed_nlp
            if (is_call and eff_nlp >= 0.70) or ((not is_call) and eff_nlp <= -0.70):
                retained_catalyst_aligned = True

    # Prior drift before reality update: exact parity with options_worker (L2 OBI-5 + FP drift + Mamba-3 CI drift)
    fp_ofi_proxy = max(-1.0, min(1.0, _finite(fp_drift, 0.0) * 5.0))
    eff_l2_obi = _finite_opt(l2_obi)
    if eff_l2_obi is None:
        eff_l2_obi = _finite_opt(gpu.get("underlying_obi5"))
    if eff_l2_obi is None:
        eff_l2_obi = _finite_opt(gpu.get("l2_obi"))
    if eff_l2_obi is not None:
        clamped_obi = max(-1.0, min(1.0, eff_l2_obi))
        ofi_proxy = max(-1.0, min(1.0, 0.65 * clamped_obi + 0.35 * fp_ofi_proxy))
    else:
        ofi_proxy = fp_ofi_proxy
    live_prior_mu = 0.045 + 0.15 * max(-1.0, min(1.0, eff_nlp)) + 0.10 * ofi_proxy
    if has_ci and w_ci_dir > 0.0:
        ci_cont_p = min(
            1.0,
            max(
                0.0,
                _finite(
                    ci_signal.get("calibrated_continuation_prob"),
                    _finite(ci_signal.get("continuation_prob"), 0.50),
                ),
            ),
        )
        live_prior_mu += max(-0.22, min(0.22, (ci_cont_p - 0.50) * 0.45 * w_ci_dir))

    drift_res = compute_posterior_option_drift(
        anchor=anchor,
        current_spot=s_v,
        current_iv=iv_v,
        live_prior_mu=live_prior_mu,
        option_type=opt_t,
        now_dt=now_dt,
        dividend_yield=q_div,
        ex_dividend_date=str(ex_div_dt) if ex_div_dt else None,
        dividend_per_share=dividend_per_share,
    )
    mu_post = drift_res["posterior_mu_eff"]
    z_t = drift_res["path_z_score"]
    dir_z = drift_res["directional_z"]
    wall_mins = drift_res["wall_minutes"]
    mkt_hrs = drift_res["trading_hours"]
    # Only allow overnight session_decayed_nlp to shield eff_aligned_conviction when dir_z > -0.75 in regular trading
    # (or dir_z > -1.25 during the initial 20m opening-bell auction noise window when mid drawdown > -18%),
    # so genuine breakdowns trigger sim_divergence_stop and stagnant post-open drifts allow rotation / theta defense.
    now_dt_norm = (
        (now_dt.replace(tzinfo=timezone.utc) if now_dt.tzinfo is None else now_dt)
        if now_dt is not None
        else datetime.now(timezone.utc)
    )
    now_et_chk = now_dt_norm.astimezone(_NY_TZ)
    in_opening_noise_window = (
        (mins_since_open is not None and 0.0 <= _finite(mins_since_open, -1.0) <= 20.0)
        or (mins_since_open is None and now_et_chk.weekday() < 5 and now_et_chk.hour == 9 and 30 <= now_et_chk.minute <= 50)
    )
    retained_z_floor = -1.45 if in_opening_noise_window else -0.85
    if retained_catalyst_aligned and dir_z > retained_z_floor and ((mid_v - prem) / prem) > -0.18:
        eff_aligned_conviction = True

    # Instantaneous two-barrier analytical hitting probabilities for TP-before-SL and SL-before-TP
    eff_target_px = max(prem * (1.0 + max(0.15, float(target_pnl_frac))), mid_v * 1.15)
    stop_px_abs = max(0.01, prem * (1.0 - max(0.10, float(stop_loss_frac))))
    if mid_v <= stop_px_abs:
        # Stop-loss barrier is already breached: NEVER pass stop_option_px=None (which disables the barrier
        # and caused a 10x phantom live_pop jump from 0.049 -> 0.521 on IREN at 09:31:40 ET!).
        analyt_tp_raw, analyt_sl_raw = 0.01, 0.98
    else:
        analyt_tp_raw, analyt_sl_raw = _analytical_two_barrier_probs(
            spot=s_v,
            strike=strike,
            iv=iv_v,
            dte_days=dte_days,
            current_mid=mid_v,
            target_option_px=eff_target_px,
            mu_annual=mu_post,
            option_type=opt_t,
            delta=delta,
            gamma=gamma,
            stop_option_px=stop_px_abs,
            dividend_yield=q_div,
        )
    analyt_tp_pop = round(min(0.99, max(0.01, analyt_tp_raw)), 4)
    analyt_sl_prob = round(min(0.98, max(0.02, analyt_sl_raw)), 4)

    # Fuse with latest RTX 4080 GPU snapshot adjusted via Taylor expansion for spot/IV movement since GPU cycle
    gpu_px_raw = _finite_opt(gpu.get("gpu_mc_price"))
    gpu_spot = _finite(gpu.get("gpu_ref_spot"), 0.0) or _finite(gpu.get("spot"), s_v)
    gpu_iv_raw = (
        _finite(gpu.get("gpu_ref_iv"), 0.0)
        or _finite((gpu.get("greeks") or {}).get("iv"), 0.0)
        or _finite(gpu.get("iv"), 0.0)
    )
    gpu_iv = gpu_iv_raw if gpu_iv_raw > 1e-4 else iv_v
    d_raw = _finite(delta, 0.0)
    d_val = d_raw if abs(d_raw) > 1e-4 else (0.50 if is_call else -0.50)
    g_val = max(0.0, _finite(gamma, 0.0))
    v_val = max(0.0, _finite(vega, 0.0))
    th_val = _finite(theta, 0.0)

    live_intr_eval = (
        (max(0.0, s_v - float(strike)) if is_call else max(0.0, float(strike) - s_v))
        if (s_v > 0.0 and _finite(strike, 0.0) > 0.0)
        else 0.0
    )

    # Strictly separate fp_tp_pop (P(hit TP before SL)) vs phys_pop (P(>0%)) — never take max(phys, fp_tp)!
    gpu_fp_tp = _finite_opt(gpu.get("gpu_first_passage_tp_pop"))
    gpu_phys = _finite_opt(gpu.get("gpu_mc_pop"))
    used_fp_tp_metric = True
    sl_shift = 0.0
    if gpu_px_raw is not None and gpu_px_raw > 0:
        ds = s_v - gpu_spot
        div_pts = (iv_v - gpu_iv) * 100.0
        live_sim_px = max(0.01, live_intr_eval, gpu_px_raw + d_val * ds + 0.5 * g_val * ds * ds + v_val * div_pts)
        has_gpu_fp = gpu_fp_tp is not None and gpu_fp_tp > 0.0
        has_gpu_phys = gpu_phys is not None and gpu_phys > 0.0
        if has_gpu_fp or has_gpu_phys:
            gpu_b = _finite(gpu.get("gpu_ref_bid"), 0.0) or _finite(gpu.get("bid"), 0.0)
            gpu_a = _finite(gpu.get("gpu_ref_ask"), 0.0) or _finite(gpu.get("ask"), 0.0)
            if gpu_b > 0.0 and gpu_a >= gpu_b:
                gpu_mid_ref = 0.5 * (gpu_b + gpu_a)
            elif gpu_a > 0.0:
                gpu_mid_ref = min(gpu_a, mid_v)
            else:
                gpu_mid_ref = mid_v
            if gpu_mid_ref <= stop_px_abs:
                analyt_gpu_tp_raw, analyt_gpu_sl_raw = 0.01, 0.98
            else:
                analyt_gpu_tp_raw, analyt_gpu_sl_raw = _analytical_two_barrier_probs(
                    spot=gpu_spot if gpu_spot > 0 else s_v,
                    strike=strike,
                    iv=gpu_iv if gpu_iv > 0 else iv_v,
                    dte_days=dte_days,
                    current_mid=max(0.01, gpu_mid_ref),
                    target_option_px=eff_target_px,
                    mu_annual=_finite(gpu.get("sim_mu_eff"), live_prior_mu),
                    option_type=opt_t,
                    delta=delta,
                    gamma=gamma,
                    stop_option_px=stop_px_abs,
                    dividend_yield=q_div,
                )
            pop_shift = analyt_tp_pop - round(min(0.99, max(0.01, analyt_gpu_tp_raw)), 4)
            sl_shift = analyt_sl_prob - round(min(0.98, max(0.02, analyt_gpu_sl_raw)), 4)
            if has_gpu_fp:
                used_fp_tp_metric = True
                live_pop = min(0.99, max(0.01, 0.55 * (float(gpu_fp_tp) + pop_shift) + 0.45 * analyt_tp_pop))
                live_phys_pop = (
                    min(0.99, max(0.01, float(gpu_phys) + pop_shift))
                    if has_gpu_phys
                    else live_pop
                )
            else:
                # Fallback when legacy mock/snapshot supplies only gpu_mc_pop without gpu_first_passage_tp_pop
                used_fp_tp_metric = False
                live_pop = min(0.99, max(0.01, 0.55 * (float(gpu_phys) + pop_shift) + 0.45 * analyt_tp_pop))
                live_phys_pop = min(0.99, max(0.01, float(gpu_phys) + pop_shift))
        else:
            live_pop = analyt_tp_pop
            live_phys_pop = analyt_tp_pop
    else:
        # Pure analytical BSM + posterior drift fallback when no GPU row exists yet
        t_yrs = max(1.0 / 365.0, float(dte_days or 7.0) / 365.0)
        drift_adj = (mu_post - (0.045 - q_div)) * s_v * d_val * min(t_yrs, 5.0 / 252.0)
        live_sim_px = max(0.01, live_intr_eval, mid_v + drift_adj)
        live_pop = analyt_tp_pop
        live_phys_pop = analyt_tp_pop

    raw_gpu_sl_prob = _finite_opt(gpu.get("gpu_stop_out_prob"))
    if raw_gpu_sl_prob is None:
        live_stop_prob = analyt_sl_prob
    else:
        # Shift GPU stop-out probability cleanly with analytical barrier shift & reality surprise
        live_stop_prob = round(
            min(0.98, max(0.02, raw_gpu_sl_prob + 0.45 * sl_shift - 0.06 * max(-2.0, min(2.0, dir_z)))),
            4,
        )
    if mid_v <= stop_px_abs:
        # Hard monotonicity clamp once current mid has breached stop-loss: stale GPU snapshots cannot resurrect POP
        live_pop = min(live_pop, 0.05)
        live_phys_pop = min(live_phys_pop, 0.05)
        live_stop_prob = max(live_stop_prob, 0.95)

    # Reality-adjusted three-outcome pathwise EV (per 1 contract in USD) from current mark forward:
    # Eliminates false 100% full-SL penalty on non-TP / non-SL intermediate winners!
    # Both upside and downside are measured consistently from mid_v (matching _analytical_two_barrier_probs
    # and preventing bid-ask spread widening from artificially shrinking downside and inflating EV).
    upside_usd = max(5.0, (eff_target_px - mid_v) * 100.0)
    rem_downside_usd = max(4.0, (mid_v - stop_px_abs) * 100.0) if mid_v > stop_px_abs else max(4.0, 0.12 * mid_v * 100.0)
    p_tp_ev = live_pop
    p_sl_ev = min(max(0.0, 1.0 - p_tp_ev), live_stop_prob)
    p_mid_ev = max(0.0, 1.0 - p_tp_ev - p_sl_ev)
    mid_drift_tilt = max(-0.20, min(0.25, 0.12 * dir_z))
    mid_ev_usd = mid_drift_tilt * (upside_usd if mid_drift_tilt > 0.0 else rem_downside_usd)
    analyt_pw_ev = (
        p_tp_ev * upside_usd
        - p_sl_ev * rem_downside_usd
        + p_mid_ev * mid_ev_usd
        + min(0.0, th_val * 100.0 * 1.0)
    )
    raw_gpu_pw = _finite_opt(gpu.get("gpu_pathwise_ev"))
    if raw_gpu_pw is not None:
        # Blend GPU pathwise EV with reality-adjusted forward barrier EV
        live_pw_ev = round(0.45 * raw_gpu_pw + 0.55 * analyt_pw_ev + (live_sim_px - mid_v) * 35.0, 2)
    else:
        live_pw_ev = round(analyt_pw_ev, 2)

    # Apples-to-apples Pre-trade baseline POP (strictly matching fp_tp_pop vs phys_pop — zero +14.9% phantom t=0 jump!)
    anc_fp_tp = _finite_opt(anchor.get("pre_fp_tp_pop")) if isinstance(anchor, dict) else None
    anc_phys = _finite_opt(anchor.get("pre_gpu_mc_pop")) if isinstance(anchor, dict) else None
    anc_hist = _finite_opt(anchor.get("pre_hist_pop")) if isinstance(anchor, dict) else None
    pre_phys_pop = anc_phys if (anc_phys is not None and anc_phys > 0.0) else live_phys_pop
    delta_phys_pop_entry = round(live_phys_pop - pre_phys_pop, 4)

    if used_fp_tp_metric:
        if anc_fp_tp is not None and anc_fp_tp > 0.0:
            pre_pop = anc_fp_tp
            delta_pop_entry = round(live_pop - pre_pop, 4)
        elif anc_phys is not None and anc_phys > 0.0:
            # Anchor recorded only phys_pop -> compare apples-to-apples against live_phys_pop
            pre_pop = anc_phys
            delta_pop_entry = round(live_phys_pop - pre_pop, 4)
        elif anc_hist is not None and anc_hist > 0.0:
            pre_pop = anc_hist
            delta_pop_entry = round(live_pop - pre_pop, 4)
        else:
            pre_pop = live_pop
            delta_pop_entry = 0.0
    else:
        if anc_phys is not None and anc_phys > 0.0:
            pre_pop = anc_phys
            delta_pop_entry = round(live_pop - pre_pop, 4)
        elif anc_fp_tp is not None and anc_fp_tp > 0.0:
            pre_pop = anc_fp_tp
            delta_pop_entry = round(live_pop - pre_pop, 4)
        elif anc_hist is not None and anc_hist > 0.0:
            pre_pop = anc_hist
            delta_pop_entry = round(live_pop - pre_pop, 4)
        else:
            pre_pop = live_pop
            delta_pop_entry = 0.0

    # Finite-difference calculus derivatives over trajectory window (prefer 6-30m baseline to suppress 1-tick noise)
    traj = list(recent_trajectory or [])
    pop_vel = 0.0
    ev_vel = 0.0
    peak_dir_z = dir_z
    now_utc = now_dt_norm.astimezone(timezone.utc)
    preferred_ref = None
    fallback_ref = None
    for pt in traj:
        z_hist = _finite_opt(pt.get("directional_z"))
        if z_hist is not None and z_hist > peak_dir_z:
            peak_dir_z = z_hist
        obs_s = pt.get("observed_at")
        if obs_s:
            try:
                dt_hrs = (now_utc - parse_timestamp(str(obs_s))).total_seconds() / 3600.0
                if 0.10 <= dt_hrs <= 0.50 and preferred_ref is None:
                    preferred_ref = (pt, dt_hrs)
                elif 0.033 <= dt_hrs <= 1.50:
                    # Keep the widest valid short-term baseline (< 6m) or nearest post-30m baseline
                    if fallback_ref is None or (dt_hrs < 0.10 and dt_hrs > fallback_ref[1]):
                        fallback_ref = (pt, dt_hrs)
            except Exception:
                pass
    ref_pt = preferred_ref or fallback_ref
    if ref_pt is None and traj:
        try:
            pt0 = traj[-1]
            dt_hrs = max(0.10, (now_utc - parse_timestamp(str(pt0.get("observed_at") or utcnow()))).total_seconds() / 3600.0)
            if dt_hrs <= 4.0:
                ref_pt = (pt0, dt_hrs)
        except Exception:
            pass
    if ref_pt is not None:
        pt_prev, dt_h = ref_pt
        prev_pop = _finite(pt_prev.get("live_pop"), live_pop)
        prev_ev = _finite(pt_prev.get("live_pathwise_ev"), live_pw_ev)
        eff_dt_h = max(0.10, dt_h)
        pop_vel = round(max(-5.0, min(5.0, (live_pop - prev_pop) / eff_dt_h)), 4)
        ev_vel = round(max(-500.0, min(500.0, (live_pw_ev - prev_ev) / eff_dt_h)), 2)

    # Snell-envelope risk-adjusted continuation edge (USD per 1 contract) vs immediate cash at bid
    raw_stopped_cvar = _finite_opt(gpu.get("gpu_stopped_cvar99"))
    if raw_stopped_cvar is not None:
        cvar_abs = abs(raw_stopped_cvar)
    else:
        raw_unstopped_cvar = _finite_opt(gpu.get("gpu_mc_cvar99"))
        if raw_unstopped_cvar is not None:
            cvar_abs = min(abs(raw_unstopped_cvar), prem * 100.0 * 0.45)
        else:
            cvar_abs = rem_downside_usd * 1.25
    tail_excess = max(0.0, cvar_abs - rem_downside_usd)
    # Fix algebraic spread cancellation: compare fair-vs-mid minus explicit exit half-spread friction
    # (previous `(live_sim_px - bid_v) - half_spread_usd` cancelled identically to `live_sim_px - mid_v`!)
    half_spread_usd = 0.5 * max(0.0, ask_v - bid_v) * 100.0
    fair_vs_mid_usd = (live_sim_px - mid_v) * 100.0
    net_val_gap_usd = fair_vs_mid_usd - 0.50 * half_spread_usd
    # 99% CVaR gap excess is a 1% tail already integrated inside gpu_pathwise_ev; apply a 1.5% risk-aversion
    # surcharge (not 8%, which previously starved every liquid $2-$3.50 positive-EV contract at t=0!).
    cont_edge_usd = round(0.70 * live_pw_ev + 0.30 * net_val_gap_usd - 0.015 * tail_excess, 2)

    # SOTA-2 Correlated Spot-Vol Copula CI repricing
    ci_opt_metrics: Optional[Dict[str, float]] = None
    dir_analog_wr: Optional[float] = None
    if has_ci and w_ci > 0.0:
        gpu_rho_opt = _finite_opt(gpu.get("symbol_rho"))
        ci_opt_metrics = reprice_option_ci_quantiles(
            ci_signal,
            spot=s_v,
            strike=strike,
            dte_days=dte_days,
            iv=iv_v,
            option_type=opt_t,
            horizon_trading_hrs=1.0,
            dividend_yield=q_div,
            spot_vol_rho=gpu_rho_opt,
        )
        if w_ci_dir > 0.0:
            raw_ci_opt_edge = (ci_opt_metrics["opt_mean_60m"] - mid_v) * 100.0 - 0.50 * half_spread_usd
            opt_edge_cap_lo = -max(60.0, prem * 100.0)
            opt_edge_cap_hi = max(90.0, prem * 150.0)
            ci_opt_cont_edge_usd = max(opt_edge_cap_lo, min(opt_edge_cap_hi, raw_ci_opt_edge))
            blend_w = 0.35 * w_ci_dir
            cont_edge_usd = round((1.0 - blend_w) * cont_edge_usd + blend_w * ci_opt_cont_edge_usd, 2)
            raw_awr = min(1.0, max(0.0, _finite(ci_signal.get("analog_win_rate"), 0.50)))
            dir_analog_wr = round(raw_awr if is_call else (1.0 - raw_awr), 4)

    is_short_pos = str(side or "long").strip().lower() in ("short", "sell")
    if is_short_pos:
        marked_pnl = round((prem - mid_v) * 100.0 * qty, 2)
        marked_pnl_pct = round((prem - mid_v) / prem * 100.0, 3)
        liq_exit_px = ask_v if ask_v > 0.0 else mid_v
        liquidatable_pnl = round((prem - liq_exit_px) * 100.0 * qty, 2)
        liquidatable_pnl_pct = round((prem - liq_exit_px) / prem * 100.0, 3)
    else:
        marked_pnl = round((mid_v - prem) * 100.0 * qty, 2)
        marked_pnl_pct = round((mid_v - prem) / prem * 100.0, 3)
        liq_exit_px = bid_v
        liquidatable_pnl = round((liq_exit_px - prem) * 100.0 * qty, 2)
        liquidatable_pnl_pct = round((liq_exit_px - prem) / prem * 100.0, 3)
    spread_px = round(max(0.0, ask_v - bid_v), 4)

    pnl_bid_frac = (bid_v - prem) / prem
    pnl_mid_frac = (mid_v - prem) / prem
    bid_profit_usd = (bid_v - prem) * 100.0 * qty
    hwm = max(prem, _finite(peak_mark, bid_v), bid_v)
    hwm_gain_frac = (hwm - prem) / prem

    # SOTA-1 Live < 10us GPU Snell-Envelope Continuation Value C*(t, S, iv)
    eff_snell_surf = (
        snell_surface
        if snell_surface is not None
        else (
            gpu.get("gpu_snell_surface")
            if gpu.get("gpu_snell_surface") is not None
            else ((anchor or {}).get("snell_surface_json") if isinstance(anchor, dict) else None)
        )
    )
    eff_snell_dict: Optional[Dict[str, Any]] = None
    if isinstance(eff_snell_surf, dict):
        eff_snell_dict = eff_snell_surf
    elif isinstance(eff_snell_surf, str) and eff_snell_surf.strip():
        try:
            _parsed_sn = json.loads(eff_snell_surf)
            if isinstance(_parsed_sn, dict):
                eff_snell_dict = _parsed_sn
        except Exception:
            eff_snell_dict = None
    # Prefer the surface's own (dte_years, entry_iv) coordinate frame first so fresh live GPU Snell surfaces
    # evaluate at t=now (frac~0) while entry-time anchor surfaces evaluate at elapsed time since entry.
    surf_entry_iv = _finite((eff_snell_dict or {}).get("entry_iv"), 0.0)
    anchor_entry_iv_snell = (
        surf_entry_iv
        if surf_entry_iv > 0.02
        else (_finite((anchor or {}).get("entry_iv"), iv_v) if isinstance(anchor, dict) else iv_v)
    )
    if isinstance(eff_snell_dict, dict) and _finite(eff_snell_dict.get("dte_years"), 0.0) > 0.0:
        snell_frac_elapsed = min(0.99, max(0.0, 1.0 - ((_finite(dte_days, 7.0) / 365.0) / float(eff_snell_dict["dte_years"]))))
    elif isinstance(anchor, dict) and _finite(anchor.get("dte_at_entry"), 0.0) > 0.0:
        snell_frac_elapsed = min(0.99, max(0.0, 1.0 - (_finite(dte_days, 7.0) / max(0.05, _finite(anchor.get("dte_at_entry"), 14.0)))))
    else:
        snell_frac_elapsed = 0.50
    snell_c_star = evaluate_snell_continuation_value(
        eff_snell_dict if eff_snell_dict is not None else eff_snell_surf,
        snell_frac_elapsed,
        s_v,
        strike,
        iv_v,
        anchor_entry_iv_snell if anchor_entry_iv_snell > 0.02 else iv_v,
    )
    snell_edge_usd = round((snell_c_star - bid_v) * 100.0, 2) if snell_c_star is not None else None
    snell_collapsed = bool(snell_c_star is not None and snell_c_star < bid_v * 0.92 and pnl_bid_frac <= -0.09)

    recommended_action = "hold"
    runner_target_mult = 1.0
    reason_detail = "thesis_intact"

    # 1. Optimal-Stopping Peak Harvest (Intraday-Budget Tiered):
    eff_t0_bid_frac = max(0.05, float(t0_min_bid_pnl_frac)) if t0_min_bid_pnl_frac is not None else 0.18
    eff_t0_profit_usd = max(5.0, float(t0_min_profit_usd)) if t0_min_profit_usd is not None else 25.0
    storm_accelerating = bool(is_perfect_storm and pop_vel >= 0.0 and dir_z >= 0.35)
    if is_overnight_exempt is True:
        meaningful_green = (
            ((pnl_bid_frac >= 0.08 or pnl_mid_frac >= 0.10) and bid_v > prem)
            or (hwm_gain_frac >= 0.14 and pnl_bid_frac >= 0.04 and bid_profit_usd >= 6.0)
        )
    elif is_overnight_exempt is False:
        meaningful_green = (pnl_bid_frac >= eff_t0_bid_frac or bid_profit_usd >= eff_t0_profit_usd) and bid_v > prem
    else:
        meaningful_green = (pnl_bid_frac >= 0.10 and bid_profit_usd >= 10.0) or (
            hwm_gain_frac >= 0.14 and pnl_bid_frac >= 0.04 and bid_profit_usd >= 6.0
        )
    momentum_rolling_over = (
        pop_vel <= -0.04
        or delta_pop_entry <= -0.06
        or (peak_dir_z >= 0.60 and (peak_dir_z - dir_z) >= 0.55)
        or (dir_z <= -0.50 and live_pop <= 0.34)
    )
    # Macro-regime directional alignment (respecting inverse-beta Safe-Haven Treasury symbols:
    # calls are flight-to-safety aligned in BEAR_DEFENSIVE; puts are counter-trend in BEAR_DEFENSIVE).
    reg_u = str(macro_regime or "").strip().upper()
    sym_u_eval = str(symbol or "").strip().upper()
    sh_set = {
        str(s_x).strip().upper()
        for s_x in (safe_haven_symbols if safe_haven_symbols is not None else SAFE_HAVEN_TREASURY_SYMBOLS)
        if str(s_x).strip()
    }
    is_safe_haven_sym = sym_u_eval in sh_set
    if reg_u.startswith("BEAR"):
        macro_aligned = is_call if is_safe_haven_sym else (not is_call)
    elif reg_u.startswith("BULL"):
        macro_aligned = (not is_call) if is_safe_haven_sym else is_call
    else:
        macro_aligned = False

    eff_abtp_tightness = (
        round(min(1.00, max(0.65, _finite(abtp_tightness_factor, 1.00))), 4)
        if abtp_tightness_factor is not None
        else 1.00
    )
    base_runner_hurdle = max(
        max(0.25, _finite(runner_min_edge_usd, 1.50)),
        round(max(0.002, _finite(runner_min_edge_outlay_frac, 0.010)) * prem * 100.0, 2),
    )
    # Tighter ABTP calibration (< 1.0) demands stronger continuation edge to stay in runner extension
    runner_edge_hurdle = round(base_runner_hurdle / max(0.65, eff_abtp_tightness), 2)
    eff_min_runner_pop_vel = _finite(min_runner_pop_vel, -0.05)
    eff_prior_stop_floor, profit_stop_armed = compute_armed_trailing_stop_floor(
        prem,
        hwm,
        stop_loss_frac=stop_loss_frac,
        abtp_tightness_factor=eff_abtp_tightness,
        prior_stop_floor=prior_stop_floor,
    )
    armed_stop_breached_at_bid = bool(
        (not is_short_pos)
        and profit_stop_armed
        and bid_v > 0.0
        and bid_v <= eff_prior_stop_floor + 1e-9
    )
    # Proposed stop floor NEVER loosens an already-armed profit-protection / ratchet stop floor
    proposed_stop_floor = eff_prior_stop_floor

    positive_edge_runner = bool(
        macro_aligned
        and pnl_mid_frac >= 0.05
        and cont_edge_usd > runner_edge_hurdle
        and live_pop >= 0.48
        and dir_z >= 0.0
        and pop_vel >= eff_min_runner_pop_vel
        and not armed_stop_breached_at_bid
    )

    if meaningful_green and not storm_accelerating and cont_edge_usd <= -2.50 and momentum_rolling_over:
        recommended_action = "sim_peak_harvest"
        reason_detail = (
            f"green_harvest:cont_edge=${cont_edge_usd:+.2f},pop={live_pop:.1%}"
            f"(d0={delta_pop_entry:+.1%},vel={pop_vel:+.2f}/h),dir_z={dir_z:+.2f}"
        )
    # 2. Reality-Beating-Simulation & Contract-Scaled Positive-Edge Aligned Runner Extension
    # NEVER recommend runner extension to override/loosen an already-breached armed profit stop floor!
    elif (not armed_stop_breached_at_bid) and (
        (dir_z >= 1.10 and pop_vel >= -0.01 and cont_edge_usd >= 5.0 and live_pop >= 0.45) or positive_edge_runner
    ):
        recommended_action = "sim_runner_extension"
        runner_target_mult = 1.18
        # Runner widens upside target while strictly preserving `proposed_stop_floor >= prior_stop_floor`
        proposed_stop_floor = max(eff_prior_stop_floor, round(prem * (1.0 - float(stop_loss_frac)), 2))
        if positive_edge_runner and not (dir_z >= 1.10 and cont_edge_usd >= 5.0):
            reason_detail = (
                f"pos_edge_runner:cont_edge=${cont_edge_usd:+.2f}>${runner_edge_hurdle:.2f},"
                f"pop={live_pop:.1%},vel={pop_vel:+.2f}/h,dir_z={dir_z:+.2f},pnl={pnl_mid_frac*100:+.1f}%,"
                f"floor=${eff_prior_stop_floor:.2f},bid=${bid_v:.2f},sp=${spread_px:.2f},regime={reg_u}"
            )
        else:
            reason_detail = (
                f"runner_boost:dir_z={dir_z:+.2f},cont_edge=${cont_edge_usd:+.2f},pop={live_pop:.1%},"
                f"floor=${eff_prior_stop_floor:.2f},bid=${bid_v:.2f},sp=${spread_px:.2f}"
            )
    # 3. Early Pre-Stop Thesis Divergence Exit (saves ~50% of mechanical stop when drift cone is statistically falsified)
    opt_outlay_usd = max(1.0, prem * 100.0 * qty)
    opt_spread_frac = max(0.0, ask_v - bid_v) / max(0.01, mid_v)
    div_edge_hurdle = -max(3.00, min(24.00, 0.045 * opt_outlay_usd))
    high_omega_div = (
        pnl_mid_frac <= -0.18
        and dir_z <= -1.25
        and live_pop <= 0.30
        and (delta_pop_entry <= -0.08 or live_stop_prob >= 0.70)
        and pop_vel <= 0.015
    )
    std_cone_div = (
        dir_z <= -1.65
        and live_pop <= 0.26
        and (delta_pop_entry <= -0.09 or live_stop_prob >= 0.76)
        and (pop_vel <= -0.01 or (pop_vel <= 0.015 and delta_pop_entry <= -0.12))
    )
    is_counter_regime = (
        (reg_u.startswith("BULL") and ((not is_call) if not is_safe_haven_sym else is_call))
        or (reg_u.startswith("BEAR") and (is_call if not is_safe_haven_sym else (not is_call)))
    )
    # Strictly use price_hurst_dfa (< 0.43 mean-reverting price regime), NEVER rough_vol_hurst!
    price_hurst_val = _finite_opt(price_hurst_dfa)
    if price_hurst_val is not None and price_hurst_val < 0.43:
        abtp_peak_pullback_frac = round(max(0.025, float(abtp_peak_pullback_frac) * 0.82), 4)
    counter_regime_inv_div = (
        is_counter_regime
        and (mkt_hrs >= 0.50 or wall_mins >= 30.0)
        and pnl_mid_frac <= -0.10
        and pnl_bid_frac <= -0.11
        and dir_z <= -1.00
        and live_pop <= 0.28
        and (cont_edge_usd <= -1.50 or (delta_pop_entry <= -0.15 and dir_z <= -1.15))
    )
    pre_wknd_counter_div = (
        bool(in_pre_weekend_audit)
        and is_counter_regime
        and pnl_mid_frac <= -0.08
        and pnl_bid_frac <= -0.09
        and live_pop <= 0.32
        and (cont_edge_usd < 0.0 or delta_pop_entry <= -0.12)
    )
    dead_pop_bleed_div = (
        (mkt_hrs >= 0.75 or wall_mins >= 45.0)
        and pnl_mid_frac <= -0.16
        and pnl_bid_frac <= -0.17
        and dir_z <= -1.20
        and live_pop <= 0.20
        and delta_pop_entry <= -0.22
        and pop_vel <= -0.05
        and cont_edge_usd <= -1.50
    )
    snell_collapse_div = bool(
        snell_collapsed
        and dir_z <= -0.95
        and pnl_bid_frac <= -0.10
        and pnl_mid_frac <= -0.085
        and cont_edge_usd < 0.0
    )
    option_doa_div = bool(
        (mkt_hrs >= (35.0 / 60.0) or wall_mins >= 35.0)
        and hwm_gain_frac < 0.03
        and pnl_bid_frac <= -0.10
        and pnl_mid_frac <= -0.085
        and opt_spread_frac <= 0.15
        and cont_edge_usd <= 0.0
        and live_pop <= 0.42
        and not storm_accelerating
    )
    if recommended_action == "hold" and (
        (mkt_hrs >= 0.20 or wall_mins >= 12.0 or pre_wknd_counter_div)
        and -float(stop_loss_frac) < pnl_bid_frac <= -0.09
        and pnl_mid_frac <= -0.08
        and (
            option_doa_div
            or (
                not eff_aligned_conviction
                and (
                    ((std_cone_div or high_omega_div) and pnl_bid_frac <= -0.10 and pnl_mid_frac <= -0.085 and cont_edge_usd <= div_edge_hurdle)
                    or dead_pop_bleed_div
                    or counter_regime_inv_div
                    or pre_wknd_counter_div
                    or snell_collapse_div
                )
            )
        )
    ):
        recommended_action = "sim_divergence_stop"
        if option_doa_div and not (dead_pop_bleed_div or counter_regime_inv_div or pre_wknd_counter_div or snell_collapse_div):
            div_tag = "option_doa_35m_cut"
        elif pre_wknd_counter_div and not (dead_pop_bleed_div or counter_regime_inv_div):
            div_tag = "pre_weekend_counter_regime_flatten"
        elif counter_regime_inv_div and not dead_pop_bleed_div:
            div_tag = "counter_regime_invalidation"
        elif dead_pop_bleed_div and not ((std_cone_div or high_omega_div) and cont_edge_usd <= div_edge_hurdle):
            div_tag = "dead_pop_bleed"
        elif snell_collapse_div and not ((std_cone_div or high_omega_div) and cont_edge_usd <= div_edge_hurdle):
            div_tag = "snell_continuation_collapse"
        else:
            div_tag = "thesis_falsified"
        reason_detail = (
            f"{div_tag}:dir_z={dir_z:+.2f},pop={live_pop:.1%}"
            f"(d0={delta_pop_entry:+.1%}),cont_edge=${cont_edge_usd:+.2f}"
        )

    # 4. CI-Proto Conformal BSM Quantile Reinforcement (active only when directional weight > 0, i.e. brier_skill > 0)
    t0_pdt_floor_ok = (is_overnight_exempt is not False) or (
        (pnl_bid_frac >= eff_t0_bid_frac or bid_profit_usd >= eff_t0_profit_usd) and bid_v > prem
    )
    if has_ci and w_ci_dir > 0.0 and ci_opt_metrics is not None and dir_analog_wr is not None:
        opt_q30_60m = ci_opt_metrics["opt_q30_60m"]
        opt_q50_60m = ci_opt_metrics["opt_q50_60m"]
        if (
            t0_pdt_floor_ok
            and bid_v > prem * 1.10
            and w_ci_dir >= 0.25
            and opt_q50_60m < bid_v * 0.94
            and dir_analog_wr < 0.45
        ):
            recommended_action = "sim_peak_harvest"
            runner_target_mult = 1.0
            reason_detail = (
                f"ci_opt_peak_harvest:bid={bid_v:.2f},q50_60m={opt_q50_60m:.2f},"
                f"dir_awr={dir_analog_wr:.2f},w={w_ci_dir:.2f}"
            )
        elif (
            bid_v > prem * 1.10
            and w_ci_dir >= 0.25
            and opt_q30_60m >= eff_target_px
        ):
            recommended_action = "sim_runner_extension"
            base_mult = max(runner_target_mult, 1.18)
            runner_target_mult = round(min(1.25, base_mult + 0.06 * w_ci_dir), 3)
            reason_detail = (
                f"ci_opt_runner_ext:bid={bid_v:.2f},q30_60m={opt_q30_60m:.2f}>=tgt={eff_target_px:.2f},w={w_ci_dir:.2f}"
            )

    # 5. Morning Opening IV/Bid-Spike Peak Harvester (09:35-10:15 AM ET):
    opt_spread_frac = max(0.0, ask_v - bid_v) / max(0.01, mid_v)
    if (
        t0_pdt_floor_ok
        and mins_since_open is not None
        and 5.0 <= _finite(mins_since_open, -1.0) <= 45.0
        and recommended_action != "sim_peak_harvest"
        and not positive_edge_runner
        and opt_spread_frac <= 0.25
        and not storm_accelerating
        and not eff_aligned_conviction
        and hwm_gain_frac >= 0.16
        and pnl_bid_frac >= 0.08
        and bid_profit_usd >= 8.0
        and ((hwm - bid_v) / max(0.01, hwm)) >= 0.06
    ):
        ci_opt_morn_fade = bool(
            has_ci and w_ci_dir >= 0.35 and ci_opt_metrics is not None and ci_opt_metrics["opt_q50_60m"] < bid_v * 0.96
        )
        adverse_opt_fp = (is_call and _finite(fp_drift, 0.0) <= -0.005) or (not is_call and _finite(fp_drift, 0.0) >= 0.005)
        if pop_vel <= -0.02 or delta_pop_entry <= -0.03 or adverse_opt_fp or ci_opt_morn_fade:
            recommended_action = "sim_peak_harvest"
            runner_target_mult = 1.0
            reason_detail = (
                f"morning_opt_spike_harvest:hwm_gain={hwm_gain_frac*100:+.1f}%,"
                f"bid_pnl={pnl_bid_frac*100:+.1f}%,t={_finite(mins_since_open, 0.0):.1f}m"
            )

    # 5b. Intraday Maximal-Profit Score in [0.0, 1.0] (strictly invariant to shadow / negative-Brier CI signals)
    opt_tp_gpu = _finite_opt(gpu.get("gpu_optimal_tp_pct"))
    if opt_tp_gpu is None and isinstance(anchor, dict):
        opt_tp_gpu = _finite_opt(anchor.get("pre_optimal_tp_pct"))
    sim_tp_frac = (opt_tp_gpu / 100.0) if (opt_tp_gpu is not None and 5.0 <= opt_tp_gpu <= 150.0) else float(target_pnl_frac)
    eff_tp_frac = max(0.15, min(max(0.15, float(target_pnl_frac)), sim_tp_frac))
    tp_capture_base = min(1.0, max(0.0, pnl_mid_frac / max(0.15, eff_tp_frac)))
    if has_ci and w_ci_dir > 0.0 and ci_opt_metrics is not None:
        ci_q90_gain_frac = (ci_opt_metrics["opt_q90_60m"] - prem) / prem
        if ci_q90_gain_frac > 0.05:
            ci_q90_capture = min(1.0, max(0.0, pnl_mid_frac / max(0.15, ci_q90_gain_frac)))
            comp_tp_capture = min(1.0, (1.0 - 0.35 * w_ci_dir) * tp_capture_base + (0.35 * w_ci_dir) * ci_q90_capture)
        else:
            comp_tp_capture = tp_capture_base
    else:
        comp_tp_capture = tp_capture_base

    # (b) Live POP exhaustion after favorable surge
    pop_surge_strength = max(
        min(1.0, max(0.0, (delta_pop_entry - 0.04) / 0.12)),
        min(1.0, max(0.0, (peak_dir_z - 0.50) / 0.85)) if pnl_mid_frac > 0.05 else 0.0,
    )
    if pop_vel >= 0.10 or (not traj and cont_edge_usd >= 5.0 and pop_vel >= 0.0):
        vel_decel = 0.0
    elif pop_vel >= 0.0:
        vel_decel = 0.35 * (1.0 - pop_vel / 0.10)
    else:
        vel_decel = min(1.0, 0.35 + 0.65 * min(1.0, (-pop_vel) / 0.25))
    edge_exhaust = min(1.0, max(0.0, (3.0 - cont_edge_usd) / 6.0)) if pnl_mid_frac > 0.05 else 0.0
    if delta_pop_entry >= 0.08:
        comp_pop_exhaust = min(1.0, max(pop_surge_strength * vel_decel, 0.55 * vel_decel + 0.45 * edge_exhaust))
    else:
        comp_pop_exhaust = min(1.0, 0.50 * pop_surge_strength * vel_decel + 0.30 * edge_exhaust * (1.0 if pop_vel <= -0.05 else 0.3))

    # (c) IV expansion / vega capture relative to entry anchor IV
    anchor_entry_iv = _finite_opt((anchor or {}).get("entry_iv"))
    if anchor_entry_iv is not None and anchor_entry_iv > 0.05:
        iv_rel_expansion = (iv_v - anchor_entry_iv) / anchor_entry_iv
        iv_abs_expansion = iv_v - anchor_entry_iv
        vega_capture_frac = ((v_val * max(0.0, iv_abs_expansion) * 100.0) / prem) if v_val > 0.0 else 0.0
        comp_iv_vega = min(1.0, max(0.0, max(iv_rel_expansion / 0.15, vega_capture_frac / 0.08)))
    else:
        comp_iv_vega = 0.0

    # (d) Late-day / pre-close time-decay pressure when <= 90m to session close
    mins_close_v = _finite_opt(mins_to_close)
    if mins_close_v is not None and mins_close_v <= 90.0:
        base_close_pressure = min(1.0, max(0.0, (90.0 - max(0.0, mins_close_v)) / 75.0))
        dte_theta_boost = 1.20 if _finite(dte_days, 14.0) <= 14.0 else 1.0
        comp_close_decay = min(1.0, base_close_pressure * dte_theta_boost)
    else:
        comp_close_decay = 0.0

    green_presence = min(1.0, max(0.0, pnl_mid_frac / 0.06))
    if green_presence <= 0.0:
        intraday_max_profit_score = 0.0
    else:
        raw_max_profit_score = (
            0.48 * comp_tp_capture
            + 0.34 * comp_pop_exhaust
            + 0.16 * comp_iv_vega
            + 0.22 * comp_close_decay
        )
        intraday_max_profit_score = round(min(1.0, max(0.0, green_presence * raw_max_profit_score)), 4)

    # 5c. All-Day ABTP Intraday Peak-Rollover Harvester (captures mid-morning & afternoon peak rollovers)
    # Outlay-scaled dollar thresholds ensure larger high-conviction bets ($450-$750+) are never prematurely
    # harvested on 2-3% spread noise while preserving exact $18/$10/$12 behavior on $150-$250 tickets.
    abtp_accel_edge_usd = max(5.0, round(0.015 * opt_outlay_usd, 2))
    strong_accel_runner = bool(
        recommended_action == "sim_runner_extension"
        and cont_edge_usd >= abtp_accel_edge_usd
        and pop_vel >= -0.01
    )
    if abtp_enabled and recommended_action != "sim_peak_harvest":
        anchor_peak_m = _finite((anchor or {}).get("peak_mark"), 0.0)
        eff_hwm_abtp = max(hwm, (mid_v if opt_spread_frac <= 0.15 else bid_v), anchor_peak_m)
        hwm_mid_gain_frac = (eff_hwm_abtp - prem) / prem
        hwm_profit_usd = (eff_hwm_abtp - prem) * 100.0 * qty
        abtp_pullback_frac = (eff_hwm_abtp - bid_v) / max(0.01, eff_hwm_abtp)
        # Anti-spoof wide-spread guard: on wide (>10%) spreads, require midpoint itself to confirm pullback from peak
        mid_pullback_confirmed = (opt_spread_frac <= 0.10) or (mid_v <= eff_hwm_abtp * 0.985)
        abtp_hwm_usd_floor = max(18.0, round(0.08 * opt_outlay_usd, 2))
        abtp_green_usd_lo = max(10.0, round(0.04 * opt_outlay_usd, 2))
        abtp_green_usd_hi = max(12.0, round(0.05 * opt_outlay_usd, 2))
        abtp_hwm_reached = (
            hwm_gain_frac >= max(0.05, _finite(abtp_peak_min_hwm_gain, 0.095)) * eff_abtp_tightness
            or hwm_mid_gain_frac >= 0.10 * eff_abtp_tightness
            or hwm_profit_usd >= abtp_hwm_usd_floor * eff_abtp_tightness
        )
        abtp_min_pullback = max(0.02, _finite(abtp_peak_pullback_frac, 0.04)) * eff_abtp_tightness
        abtp_still_green = (
            bid_v > prem
            and bid_profit_usd >= abtp_green_usd_lo
            and (
                pnl_bid_frac >= 0.055 * eff_abtp_tightness
                or (bid_profit_usd >= abtp_green_usd_hi and pnl_bid_frac >= 0.045 * eff_abtp_tightness)
            )
        )
        ci_opt_abtp_fade = bool(
            has_ci
            and w_ci_dir >= 0.35
            and ci_opt_metrics is not None
            and ci_opt_metrics["opt_q50_60m"] < bid_v * 0.96
        )
        adverse_opt_fp_abtp = (
            (is_call and _finite(fp_drift, 0.0) <= -0.005)
            or ((not is_call) and _finite(fp_drift, 0.0) >= 0.005)
        )
        abtp_momentum_decay = (
            pop_vel <= -0.08
            or (cont_edge_usd <= 1.00 and pop_vel <= 0.02)
            or (adverse_opt_fp_abtp and pop_vel <= 0.10)
            or (ci_opt_abtp_fade and pop_vel <= 0.10)
        )
        # Never shield a deep giveback (>= max(1.5 * min_pb, 7.5%)) from ABTP profit preservation
        abtp_deep_giveback = abtp_pullback_frac >= max(abtp_min_pullback * 1.5, 0.075)
        conviction_shielded = bool(
            eff_aligned_conviction
            and not abtp_deep_giveback
            and pop_vel > -0.15
            and cont_edge_usd > -2.50
        )
        if (
            t0_pdt_floor_ok
            and not positive_edge_runner
            and not strong_accel_runner
            and not storm_accelerating
            and not conviction_shielded
            and opt_spread_frac <= 0.25
            and abtp_hwm_reached
            and abtp_pullback_frac >= abtp_min_pullback
            and mid_pullback_confirmed
            and abtp_still_green
            and abtp_momentum_decay
        ):
            recommended_action = "sim_peak_harvest"
            runner_target_mult = 1.0
            reason_detail = (
                f"abtp_intraday_peak_harvest:hwm_gain={hwm_mid_gain_frac*100:+.1f}%,"
                f"pb={abtp_pullback_frac*100:.1f}%,bid_pnl={pnl_bid_frac*100:+.1f}%,"
                f"vel={pop_vel:+.2f}/h,edge=${cont_edge_usd:+.2f},tight={eff_abtp_tightness:.2f}"
            )

    # 5d. Intraday Maximal-Profit Score Lock (harvests when intraday upside is largely realized & momentum is stalling)
    if abtp_enabled and recommended_action != "sim_peak_harvest":
        score_thresh = round(max(0.50, _finite(abtp_max_profit_score_threshold, 0.78)) * eff_abtp_tightness, 4)
        min_score_bid_frac = min(eff_t0_bid_frac, 0.08) if is_overnight_exempt is True else eff_t0_bid_frac
        min_score_profit_usd = min(eff_t0_profit_usd, 10.0) if is_overnight_exempt is True else eff_t0_profit_usd
        if (
            intraday_max_profit_score >= score_thresh
            and t0_pdt_floor_ok
            and bid_v > prem
            and pnl_bid_frac >= min_score_bid_frac
            and bid_profit_usd >= min_score_profit_usd
            and opt_spread_frac <= 0.25
            and pop_vel <= 0.05
            and not storm_accelerating
            and not strong_accel_runner
        ):
            recommended_action = "sim_peak_harvest"
            runner_target_mult = 1.0
            reason_detail = (
                f"intraday_max_profit_lock:score={intraday_max_profit_score:.3f}>={score_thresh:.3f},"
                f"tp_cap={comp_tp_capture:.2f},pop_ex={comp_pop_exhaust:.2f},"
                f"iv_cap={comp_iv_vega:.2f},eod={comp_close_decay:.2f},bid_pnl={pnl_bid_frac*100:+.1f}%"
            )

    # 5e. SOTA-1 Physical-Measure GPU Snell-Envelope Optimal Stopping Harvest (bid >= C*(t, S, iv))
    snell_harvest_triggered = False
    if (
        snell_c_star is not None
        and recommended_action != "sim_peak_harvest"
        and bid_v >= snell_c_star
        and bid_v > prem
        and t0_pdt_floor_ok
        and pnl_bid_frac >= 0.06
        and bid_profit_usd >= 8.0
        and opt_spread_frac <= 0.25
        and not storm_accelerating
        and not strong_accel_runner
    ):
        recommended_action = "sim_peak_harvest"
        snell_harvest_triggered = True
        runner_target_mult = 1.0
        reason_detail = (
            f"snell_optimal_harvest:bid={bid_v:.2f}>=C*={snell_c_star:.2f},"
            f"frac={snell_frac_elapsed:.2f},pnl={pnl_bid_frac*100:+.1f}%"
        )

    # 6. Compounded Look-Ahead Opportunity-Cost Rotation (when portfolio constraint binds & stagnant trade is dominated)
    if held_theta_usd is not None:
        eff_held_theta: Optional[float] = abs(float(held_theta_usd))
    elif theta is not None:
        eff_held_theta = abs(min(0.0, th_val)) * 100.0 * qty
    else:
        eff_held_theta = None
    rot_eval = evaluate_compounded_rotation_opportunity(
        held_symbol=symbol,
        held_contract_id=contract_id,
        held_mid=mid_v,
        held_bid=bid_v,
        held_ask=ask_v,
        held_qty=qty,
        held_dte_days=dte_days,
        held_cont_edge_usd=cont_edge_usd,
        held_cluster=held_cluster,
        held_delta_usd=held_delta_usd,
        replacement_candidates=replacement_candidates,
        pool_headroom_usd=pool_headroom_usd,
        cluster_headroom_map=cluster_headroom_map,
        delta_corridor_headroom_usd=delta_corridor_headroom_usd,
        theta_headroom_usd=theta_headroom_usd,
        held_theta_usd=eff_held_theta,
    )
    if (
        recommended_action == "hold"
        and bool(rot_eval.get("dominates_held"))
        and (mkt_hrs >= 1.0 or wall_mins >= 1440.0)
        and opt_spread_frac <= 0.25
        and not is_perfect_storm
        and not eff_aligned_conviction
        and -0.15 <= pnl_bid_frac <= 0.12
        and cont_edge_usd <= 1.50
        and dir_z <= 0.25
    ):
        recommended_action = "opportunity_cost_rotation"
        reason_detail = (
            f"opp_cost_rotate->{rot_eval.get('best_candidate_symbol')}:"
            f"g*={float(rot_eval.get('best_candidate_g_net') or 0.0):+.4f}>"
            f"g_held={float(rot_eval.get('g_held_daily') or 0.0):+.4f}({rot_eval.get('binding_reason')})"
        )

    return {
        "contract_id": str(contract_id),
        "anchor_id": anchor.get("anchor_id") if isinstance(anchor, dict) else None,
        "has_anchor": bool(isinstance(anchor, dict)),
        "elapsed_minutes": round(wall_mins, 2),
        "trading_hours": round(mkt_hrs, 4),
        "path_z_score": z_t,
        "directional_z": dir_z,
        "peak_directional_z": round(peak_dir_z, 4),
        "posterior_mu_eff": mu_post,
        "pre_pop": round(pre_pop, 4),
        "pre_phys_pop": round(pre_phys_pop, 4),
        "live_pop": round(live_pop, 4),
        "live_phys_pop": round(live_phys_pop, 4),
        "live_fp_tp_pop": round(analyt_tp_pop, 4),
        "live_stop_out_prob": live_stop_prob,
        "delta_pop_from_entry": delta_pop_entry,
        "delta_phys_pop_from_entry": delta_phys_pop_entry,
        "pop_velocity_per_hr": pop_vel,
        "ev_velocity_per_hr": ev_vel,
        "live_sim_price": round(live_sim_px, 4),
        "live_pathwise_ev": live_pw_ev,
        "continuation_edge_usd": cont_edge_usd,
        "snell_continuation_value": snell_c_star,
        "snell_harvest_triggered": snell_harvest_triggered,
        "snell_edge_usd": snell_edge_usd,
        "snell_collapsed": snell_collapsed,
        "compounding_rate_daily": rot_eval["g_held_daily"],
        "best_replacement_symbol": rot_eval["best_candidate_symbol"],
        "best_replacement_g_net": rot_eval["best_candidate_g_net"],
        "constraint_binding": rot_eval["constraint_binding"],
        "binding_reason": rot_eval["binding_reason"],
        "opportunity_cost": rot_eval,
        "aligned_conviction_effective": eff_aligned_conviction,
        "dividend_yield": round(q_div, 5),
        "recommended_action": recommended_action,
        "runner_target_mult": runner_target_mult,
        "positive_edge_runner": positive_edge_runner,
        "runner_edge_hurdle_usd": runner_edge_hurdle,
        "prior_stop_floor": round(eff_prior_stop_floor, 4),
        "proposed_stop_floor": round(proposed_stop_floor, 4),
        "stop_floor_loosened": bool(proposed_stop_floor < eff_prior_stop_floor - 1e-9),
        "profit_stop_armed": bool(profit_stop_armed),
        "armed_stop_breached_at_bid": bool(armed_stop_breached_at_bid),
        "bid": round(bid_v, 4),
        "ask": round(ask_v, 4),
        "mid_mark": round(mid_v, 4),
        "spread": spread_px,
        "marked_pnl": marked_pnl,
        "marked_pnl_pct": marked_pnl_pct,
        "liquidatable_pnl": liquidatable_pnl,
        "liquidatable_pnl_pct": liquidatable_pnl_pct,
        "liquidatable_profitable": bool(liquidatable_pnl > 0.0),
        "macro_aligned": macro_aligned,
        "reason_detail": reason_detail,
        "is_overnight_exempt": is_overnight_exempt,
        "pdt_tier": "t1_pdt_free" if is_overnight_exempt is True else ("t0_pdt_consuming" if is_overnight_exempt is False else "unspecified"),
        "t0_harvest_floor_pct": round(eff_t0_bid_frac * 100.0, 2),
        "t0_harvest_floor_usd": round(eff_t0_profit_usd, 2),
        "intraday_max_profit_score": intraday_max_profit_score,
        "abtp_tightness_factor": eff_abtp_tightness,
        "ci_effective_weight": round(w_ci, 4),
        "ci_opt_q30_60m": ci_opt_metrics["opt_q30_60m"] if ci_opt_metrics is not None else None,
        "ci_opt_q50_60m": ci_opt_metrics["opt_q50_60m"] if ci_opt_metrics is not None else None,
        "ci_dir_analog_wr": dir_analog_wr,
    }


def persist_held_option_evaluation(
    mem_db_path: Path,
    *,
    contract_id: str,
    symbol: str,
    option_type: str,
    strike: float,
    expiration_date: str,
    quantity: int,
    entry_premium: float,
    bid: float,
    ask: float,
    spot: float,
    iv: float,
    delta: Optional[float],
    eval_result: Dict[str, Any],
    min_interval_seconds: float = 45.0,
    side: str = "long",
) -> None:
    """
    Updates MFE/MAE watermarks on the open anchor every cycle and appends a trajectory
    checkpoint when >= min_interval_seconds elapsed, mark moved >= 1.5%, or an action triggered.
    Persists BOTH `marked_pnl` (midpoint) AND `liquidatable_pnl` (bid for long, ask for short).
    """
    global _LAST_PRUNE_MONO
    p = Path(mem_db_path)
    now_iso = utcnow()
    bid_v = max(0.0, _finite(bid, 0.0))
    ask_v = max(0.0, _finite(ask, 0.0))
    mid_v = 0.5 * (bid_v + ask_v)
    if mid_v <= 0:
        mid_v = max(0.01, _finite(entry_premium, 1.0))
    prem = max(0.01, _finite(entry_premium, mid_v))
    qty = max(1, int(_finite(quantity, 1)))
    side_norm = "short" if str(side or "long").strip().lower() in ("short", "sell") else "long"
    if side_norm == "short":
        marked_pnl = round((prem - mid_v) * 100.0 * qty, 2)
        marked_pnl_pct = round((prem - mid_v) / prem * 100.0, 3)
        liq_px = ask_v if ask_v > 0.0 else mid_v
        liquidatable_pnl = round((prem - liq_px) * 100.0 * qty, 2)
        liquidatable_pnl_pct = round((prem - liq_px) / prem * 100.0, 3)
    else:
        marked_pnl = round((mid_v - prem) * 100.0 * qty, 2)
        marked_pnl_pct = round((mid_v - prem) / prem * 100.0, 3)
        liq_px = bid_v
        liquidatable_pnl = round((liq_px - prem) * 100.0 * qty, 2)
        liquidatable_pnl_pct = round((liq_px - prem) / prem * 100.0, 3)
    upnl = marked_pnl
    upnl_pct = marked_pnl_pct
    quote_spread_frac = ((ask_v - bid_v) / max(0.01, mid_v)) if (bid_v > 0.0 and ask_v >= bid_v) else 1.0
    # Guard anchor MFE/MAE watermarks against wide opening-bell stub quotes (e.g. $0.71/$1.46 = 69% spread!)
    # so phantom midpoint spikes never poison peak_mark, mfe_pct, or downstream ABTP calibration.
    watermark_quote_clean = bool(bid_v > 0.0 and ask_v >= bid_v and quote_spread_frac <= 0.15)
    wm_peak_ref = bid_v if quote_spread_frac > 0.10 else mid_v

    try:
        with closing(_connect_mem_db(p, readonly=False)) as conn, conn:
            ensure_option_sim_tables(conn)
            anchor_id = eval_result.get("anchor_id")
            if not anchor_id:
                row_a = conn.execute(
                    "SELECT anchor_id FROM option_sim_anchors WHERE contract_id = ? AND status = 'open' ORDER BY entry_ts DESC LIMIT 1",
                    (str(contract_id),),
                ).fetchone()
                if row_a:
                    anchor_id = str(row_a[0])

            if anchor_id and watermark_quote_clean:
                conn.execute(
                    """
                    UPDATE option_sim_anchors
                    SET peak_mark = MAX(COALESCE(peak_mark, ?), ?),
                        trough_mark = CASE
                            WHEN trough_mark IS NULL OR trough_mark <= 0 THEN ?
                            ELSE MIN(trough_mark, ?)
                        END,
                        mfe_pct = ROUND((MAX(COALESCE(peak_mark, ?), ?) - COALESCE(fill_price, entry_limit_price, ?)) / MAX(0.01, COALESCE(fill_price, entry_limit_price, ?)) * 100.0, 3),
                        mae_pct = ROUND((MIN(COALESCE(NULLIF(trough_mark, 0), ?), ?) - COALESCE(fill_price, entry_limit_price, ?)) / MAX(0.01, COALESCE(fill_price, entry_limit_price, ?)) * 100.0, 3)
                    WHERE anchor_id = ?
                    """,
                    (
                        wm_peak_ref, wm_peak_ref,
                        mid_v, mid_v,
                        wm_peak_ref, wm_peak_ref, prem, prem,
                        mid_v, mid_v, prem, prem,
                        str(anchor_id),
                    ),
                )

            last_t = conn.execute(
                "SELECT observed_at, mid_mark, recommended_action FROM option_sim_trajectories WHERE contract_id = ? ORDER BY id DESC LIMIT 1",
                (str(contract_id),),
            ).fetchone()
            should_append = True
            if last_t:
                try:
                    dt_s = (parse_timestamp(now_iso) - parse_timestamp(str(last_t["observed_at"]))).total_seconds()
                    prev_mid = max(0.01, _finite(last_t["mid_mark"], mid_v))
                    rel_move = abs(mid_v - prev_mid) / prev_mid
                    action_changed = (
                        eval_result.get("recommended_action", "hold") != "hold"
                        and str(last_t["recommended_action"] or "hold") != eval_result.get("recommended_action")
                    )
                    if dt_s < float(min_interval_seconds) and rel_move < 0.015 and not action_changed:
                        should_append = False
                except Exception:
                    should_append = True

            if should_append:
                conn.execute(
                    """
                    INSERT INTO option_sim_trajectories (
                        contract_id, anchor_id, observed_at, elapsed_minutes,
                        spot, bid, ask, mid_mark, iv, delta,
                        unrealized_pnl, unrealized_pnl_pct,
                        marked_pnl, marked_pnl_pct, liquidatable_pnl, liquidatable_pnl_pct, position_side,
                        path_z_score, directional_z, posterior_mu_eff,
                        live_sim_price, live_pop, live_fp_tp_pop, live_stop_out_prob, live_pathwise_ev,
                        delta_pop_from_entry, pop_velocity_per_hr, ev_velocity_per_hr,
                        continuation_edge_usd, recommended_action
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(contract_id),
                        str(anchor_id) if anchor_id else None,
                        now_iso,
                        _finite(eval_result.get("elapsed_minutes"), 0.0),
                        round(_finite(spot, 0.0), 4),
                        round(_finite(bid, 0.0), 4),
                        round(_finite(ask, 0.0), 4),
                        round(mid_v, 4),
                        round(_finite(iv, 0.0), 6),
                        _finite_opt(delta),
                        upnl,
                        upnl_pct,
                        marked_pnl,
                        marked_pnl_pct,
                        liquidatable_pnl,
                        liquidatable_pnl_pct,
                        side_norm,
                        _finite(eval_result.get("path_z_score"), 0.0),
                        _finite(eval_result.get("directional_z"), 0.0),
                        _finite(eval_result.get("posterior_mu_eff"), 0.045),
                        _finite(eval_result.get("live_sim_price"), mid_v),
                        _finite(eval_result.get("live_pop"), 0.5),
                        _finite(eval_result.get("live_fp_tp_pop"), 0.5),
                        _finite(eval_result.get("live_stop_out_prob"), 0.5),
                        _finite(eval_result.get("live_pathwise_ev"), 0.0),
                        _finite(eval_result.get("delta_pop_from_entry"), 0.0),
                        _finite(eval_result.get("pop_velocity_per_hr"), 0.0),
                        _finite(eval_result.get("ev_velocity_per_hr"), 0.0),
                        _finite(eval_result.get("continuation_edge_usd"), 0.0),
                        str(eval_result.get("recommended_action") or "hold"),
                    ),
                )

            import time as _time
            now_mono = _time.monotonic()
            if now_mono - _LAST_PRUNE_MONO > 3600.0:
                _LAST_PRUNE_MONO = now_mono
                cutoff_30d = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
                conn.execute("DELETE FROM option_sim_trajectories WHERE observed_at < ?", (cutoff_30d,))
    except sqlite3.Error:
        pass


def load_recent_trajectory(mem_db_path: Path, contract_id: str, limit: int = 24) -> List[Dict[str, Any]]:
    p = Path(mem_db_path)
    if not p.exists() or not contract_id:
        return []
    try:
        with closing(_connect_mem_db(p, readonly=True)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "option_sim_trajectories" not in tables:
                return []
            rows = conn.execute(
                "SELECT * FROM option_sim_trajectories WHERE contract_id = ? ORDER BY id DESC LIMIT ?",
                (str(contract_id), int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]
    except sqlite3.Error:
        return []


# ---------------------------------------------------------------------------
# Closed-Loop Bayesian Ridge Simulator Weight Calibration
# ---------------------------------------------------------------------------

# Structural prior weights on [intercept, hist_mean_pnl, mc_fair_ev, gpu_pathwise_ev, spread_usd]:
# Legacy non-Sniper prior retains -0.50 spread tax for fallback rows without GPU pathwise EV.
# Sniper prior eliminates the double-spread tax (gpu_pathwise_ev ALREADY models maker entry + bid exit)
# and weights physical pathwise EV (0.90) vs risk-neutral Q-measure fair value gap (0.10).
DEFAULT_SIM_PRIOR_WEIGHTS = (0.0, 0.30, 0.30, 0.40, -0.50)
SNIPER_SIM_PRIOR_WEIGHTS = (0.0, 0.00, 0.10, 0.90, 0.00)


def _weighted_conformal_quantile(
    values: Sequence[float],
    weights: Sequence[float],
    alpha: float = 0.20,
    inf_cap: float = 1.0,
) -> float:
    """
    Tibshirani et al. (2019) Weighted Split-Conformal (1 - alpha) quantile with
    exact finite-sample point mass 1 / (n + 1) placed at `inf_cap`.
    """
    n = len(values)
    if n <= 0:
        return float(inf_cap)
    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w_arr))
    if w_sum <= 1e-12:
        w_norm = np.full(n, 1.0 / float(n), dtype=np.float64)
    else:
        w_norm = w_arr / w_sum
    scale_n = float(n) / float(n + 1)
    pairs = sorted((float(v), float(w) * scale_n) for v, w in zip(values, w_norm))
    pairs.append((float(inf_cap), 1.0 / float(n + 1)))
    target = min(1.0, max(0.0, 1.0 - float(alpha)))
    cum = 0.0
    for val, wt in pairs:
        cum += wt
        if cum >= target - 1e-12:
            return val
    return float(inf_cap)


def fit_option_sim_calibrator(
    closed_anchors: Sequence[Dict[str, Any]],
    *,
    sniper_mode: bool = False,
    min_samples: int = 15,
    sniper_start_ts: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Fits an Empirical-Bayes Variance-Scaled Ridge regression model centered on prior weights:
        w_post = (X^T X + Lambda_scaled)^(-1) (X^T y + Lambda_scaled w_prior)

    R8 Hardening (Finding #15):
      1. REJECTS undated rows (missing parseable `entry_ts` OR `exit_ts`, or `exit_ts < entry_ts`)
         from chronological fit/calibration — NEVER fabricates ordinal fallback timestamps!
      2. Requires `fit_sample_count >= max(8, min_samples)`, `oos_residual_count >= 4`, AND
         `distinct_oos_sessions >= 2` before setting `empirical_ready = True` and
         `calibration_mode = 'empirical_calibrated'`. Undated or 1-session OOS evidence MUST
         remain in `'prior_fallback'` (`empirical_ready = False`).
      3. Preserves UNCLIPPED single-contract realized dollar P&L (no arbitrary `[-500, +600]` clip)
         before computing 99% tail CVaR and risk quantiles.
      4. Computes split-conformal residuals strictly out-of-sample on chronologically held-out
         sessions (`w_split` fitted only on strictly earlier train sessions -> evaluated on
         strictly later OOS sessions) and keeps the deployed predictor **frozen** to `w_split`
         (`predictor_frozen_to_calibration_split = True`, zero full-data refit mismatch),
         reporting realized coverage by session (`coverage_by_session`).
    """
    prior_tuple = SNIPER_SIM_PRIOR_WEIGHTS if sniper_mode else DEFAULT_SIM_PRIOR_WEIGHTS
    w_prior = np.array(prior_tuple, dtype=np.float64)

    start_cut = str(sniper_start_ts or "").strip()
    # Tuple: (x_vec, rpnl_per_contract_unclipped, hist_ev, mfe_usd_approx, outlay_usd, sort_key_iso, session_date)
    valid_rows: List[Tuple[np.ndarray, float, float, float, float, Tuple[str, str], str]] = []
    closed_total_n = 0
    excluded_missing_gpu = 0
    excluded_pre_sniper = 0
    excluded_undated = 0
    for row in closed_anchors or []:
        if not isinstance(row, dict):
            continue
        rpnl = _finite_opt(row.get("realized_pnl"))
        if rpnl is None:
            continue
        closed_total_n += 1
        pw_ev_raw = _finite_opt(row.get("pre_gpu_pathwise_ev"))
        if pw_ev_raw is None:
            excluded_missing_gpu += 1
            continue

        ent_raw = str(row.get("entry_ts") or "").strip()
        ext_raw = str(row.get("exit_ts") or "").strip()
        ent_dt = _parse_lifecycle_clock_utc(ent_raw)
        ext_dt = _parse_lifecycle_clock_utc(ext_raw)
        if ent_dt is None or ext_dt is None or ext_dt < ent_dt:
            excluded_undated += 1
            continue

        if start_cut:
            if ent_dt.isoformat()[:10] < start_cut[:10]:
                excluded_pre_sniper += 1
                continue

        qty = max(1.0, _finite(row.get("quantity"), 1.0))
        # R8: Preserve unclipped realized per-contract P&L (no [-500, +600] truncation!)
        rpnl_per_contract = float(rpnl / qty)

        hist_ev = max(-100.0, min(180.0, _finite(row.get("pre_hist_mean_pnl"), _finite(row.get("intent_expected_net_profit"), 0.0))))
        entry_px_ref = max(
            0.05,
            _finite(row.get("fill_price"), 0.0)
            or _finite(row.get("entry_limit_price"), 0.0)
            or _finite(row.get("entry_ask"), 1.50),
        )
        ask_px = max(0.05, _finite(row.get("entry_ask") or row.get("fill_price") or row.get("entry_limit_price"), entry_px_ref))
        bid_px = max(0.01, _finite(row.get("entry_bid"), ask_px * 0.96))
        spread_usd = max(0.0, min(40.0, (ask_px - bid_px) * 100.0))
        outlay_usd = max(25.0, entry_px_ref * 100.0)

        mc_fair = _finite_opt(row.get("pre_mc_fair_ev"))
        if mc_fair is None:
            gpu_px = _finite_opt(row.get("pre_gpu_mc_price"))
            mc_fair = (gpu_px - ask_px) * 100.0 if gpu_px is not None else 0.0
        mc_fair = max(-100.0, min(180.0, mc_fair))

        pw_ev = max(-100.0, min(180.0, pw_ev_raw))

        mfe_pct = max(0.0, _finite(row.get("mfe_pct"), 0.0))
        # In Sniper mode w_hist is constrained to 0.0; zero hist_ev in X before solving
        x_hist = 0.0 if sniper_mode else hist_ev
        x_vec = np.array([1.0, x_hist, mc_fair, pw_ev, spread_usd], dtype=np.float64)
        sort_key = (ext_dt.isoformat(), ent_dt.isoformat())
        sess_d = ext_dt.astimezone(_NY_TZ).date().isoformat()
        valid_rows.append((x_vec, rpnl_per_contract, hist_ev, mfe_pct * ask_px, outlay_usd, sort_key, sess_d))

    # Chronological order (oldest -> newest) strictly by validated UTC (exit_ts, entry_ts)
    valid_rows.sort(key=lambda item: item[5])
    n = len(valid_rows)
    min_req = max(8, int(min_samples or 15))

    def _fit_ridge_weights_subset(
        rows_sub: Sequence[Tuple[np.ndarray, float, float, float, float, Tuple[str, str], str]]
    ) -> np.ndarray:
        if not rows_sub:
            return w_prior.copy()
        X_s = np.vstack([r[0] for r in rows_sub])
        y_s = np.array([r[1] for r in rows_sub], dtype=np.float64)
        col_var = np.maximum(np.var(X_s, axis=0), np.array([1.0, 400.0, 400.0, 400.0, 100.0], dtype=np.float64))
        y_var_floor = max(300.0, 12.0 * float(np.var(y_s)))
        prior_ess = np.array([y_var_floor, 25.0, 20.0, 20.0, 18.0], dtype=np.float64)
        diag_reg = np.diag(prior_ess * col_var)
        A_m = X_s.T @ X_s + diag_reg
        b_v = X_s.T @ y_s + diag_reg @ w_prior
        try:
            w_p = np.linalg.solve(A_m, b_v)
        except np.linalg.LinAlgError:
            w_p = w_prior.copy()

        w_i = float(np.clip(w_p[0], -15.0, 15.0))
        w_h = 0.0 if sniper_mode else float(np.clip(w_p[1], 0.0, 0.65))
        if sniper_mode:
            w_f = float(np.clip(w_p[2], 0.05, 0.50))
            w_pw_v = float(np.clip(w_p[3], 0.50, 0.95))
        else:
            w_f = float(np.clip(w_p[2], 0.10, 0.70))
            w_pw_v = float(np.clip(w_p[3], 0.15, 0.85))
        pos_s = w_h + w_f + w_pw_v
        if pos_s > 1e-6:
            w_h /= pos_s
            w_f /= pos_s
            w_pw_v /= pos_s
        w_sp = float(np.clip(w_p[4], -0.15, 0.0)) if sniper_mode else float(np.clip(w_p[4], -1.25, -0.15))
        return np.array([w_i, w_h, w_f, w_pw_v, w_sp], dtype=np.float64)

    def _partition_chronological_holdout(
        rows_all: Sequence[Tuple[np.ndarray, float, float, float, float, Tuple[str, str], str]]
    ) -> Tuple[List[Any], List[Any], int]:
        """Partitions strictly dated rows by chronological session boundary such that
        train sessions strictly precede calibration sessions and calibration spans >= 2
        distinct sessions with >= 4 OOS residuals. Never uses ordinal fallback splits."""
        n_all = len(rows_all)
        dated_sessions = sorted({r[6] for r in rows_all if r[6]})
        if len(dated_sessions) < 3:
            # Cannot form strictly earlier train session + >= 2 strictly later OOS sessions
            return [], [], 0
        target_train = max(4, int(round(0.60 * n_all)))
        best_split_idx: Optional[int] = None
        best_dist = float("inf")
        cum = 0
        # Stop at len(dated_sessions) - 2 so cal_sess always contains >= 2 distinct sessions
        for s_i, sd in enumerate(dated_sessions[:-2], start=1):
            cum += sum(1 for r in rows_all if r[6] == sd)
            rem = n_all - cum
            if cum >= 4 and rem >= 4:
                dist = abs(cum - target_train)
                if dist < best_dist:
                    best_dist = dist
                    best_split_idx = s_i
        if best_split_idx is None:
            return [], [], 0
        train_sess = set(dated_sessions[:best_split_idx])
        cal_sess = set(dated_sessions[best_split_idx:])
        tr = [r for r in rows_all if r[6] in train_sess]
        ca = [r for r in rows_all if r[6] in cal_sess]
        if len(tr) < 4 or len(ca) < 4 or len(cal_sess) < 2:
            return [], [], len(cal_sess) if (tr and ca) else 0
        return tr, ca, len(cal_sess)

    def _compute_debias_and_conformal(
        w_eval_in: np.ndarray,
        cal_rows_in: Sequence[Tuple[np.ndarray, float, float, float, float, Tuple[str, str], str]],
        all_rows_in: Sequence[Tuple[np.ndarray, float, float, float, float, Tuple[str, str], str]],
        *,
        oos_sessions_count: int = 0,
        method_label: str = "chronological_session_split_conformal",
    ) -> Dict[str, Any]:
        n_cal = len(cal_rows_in)
        n_all = len(all_rows_in)
        if n_all == 0 or n_cal == 0:
            return {
                "empirical_ev_bias_usd": 0.0,
                "shrunk_ev_bias_usd": 0.0,
                "empirical_ev_bias_frac": 0.0,
                "shrunk_ev_bias_frac": 0.0,
                "conformal_ev_margin_frac": 0.25,
                "conformal_ev_lower_usd": 0.0,
                "conformal_cvar99_frac": 0.45,
                "empirical_cvar99_usd": 0.0,
                "empirical_cvar99_frac": 0.0,
                "empirical_q99_loss_usd": 0.0,
                "empirical_q99_loss_frac": 0.0,
                "max_observed_loss_usd": 0.0,
                "tail_sample_count": 0,
                "tail_sample_uncertainty": 1.0,
                "conformal_tail_sufficient": False,
                "oos_residual_count": 0,
                "distinct_oos_sessions": int(oos_sessions_count),
                "oos_conformal_sample_count": 0,
                "oos_conformal_session_count": int(oos_sessions_count),
                "realized_oos_coverage_80": None,
                "coverage_by_session": {},
                "in_sample_leakage": False,
                "conformal_method": "prior_fallback",
            }

        # 1. Strictly out-of-sample split-conformal residuals on held-out calibration block
        raw_resids = []
        frac_resids = []
        shortfalls = []
        pred_evs = []
        outlays_cal = []
        rec_weights_cal = []
        row_evals: List[Tuple[str, float, float, float, float, float]] = []
        for idx_i, (xv, rp_i, _hev, _mfe_u, out_i, _ts, sd_i) in enumerate(cal_rows_in):
            pred_i = float(np.dot(xv, w_eval_in))
            resid_i = float(rp_i - pred_i)
            frac_r_i = resid_i / out_i
            sf_i = max(-2.50, min(2.00, -frac_r_i))
            raw_resids.append(resid_i)
            frac_resids.append(frac_r_i)
            shortfalls.append(sf_i)
            pred_evs.append(pred_i)
            outlays_cal.append(out_i)
            rec_weights_cal.append(0.94 ** float(n_cal - 1 - idx_i))
            row_evals.append((str(sd_i), rp_i, pred_i, out_i, resid_i, sf_i))

        mean_raw_bias_usd = float(np.mean(raw_resids))
        mean_bias_frac = float(np.mean(frac_resids))
        mean_outlay = float(np.mean(outlays_cal))
        mean_pred_ev = float(np.mean(pred_evs))
        shrink_k = float(n_cal) / (float(n_cal) + 12.0)
        shrunk_bias_frac = max(-0.25, min(0.05, shrink_k * mean_bias_frac))
        shrunk_bias_usd = max(-max(25.0, 0.25 * mean_outlay), min(6.0, shrunk_bias_frac * mean_outlay))

        # SOTA-4 Weighted Split-Conformal Lower EV Margin (80% finite-sample lower bound on OOS residuals)
        q_shortfall_80 = _weighted_conformal_quantile(shortfalls, rec_weights_cal, alpha=0.20, inf_cap=1.0)
        conf_margin_frac = max(0.0, min(0.75, q_shortfall_80))
        conf_ev_lower_usd = mean_pred_ev - conf_margin_frac * mean_outlay

        # Realized OOS lower-bound coverage broken down by session
        cov_by_sess_acc: Dict[str, Dict[str, Any]] = {}
        total_cov_hits = 0
        for sd_i, rp_i, pred_i, out_i, resid_i, sf_i in row_evals:
            lb_i = pred_i - conf_margin_frac * out_i
            hit_i = 1 if rp_i >= lb_i - 1e-9 else 0
            total_cov_hits += hit_i
            acc = cov_by_sess_acc.setdefault(
                sd_i, {"samples": 0, "covered_80_count": 0, "resids": [], "shortfalls": []}
            )
            acc["samples"] += 1
            acc["covered_80_count"] += hit_i
            acc["resids"].append(resid_i)
            acc["shortfalls"].append(sf_i)

        coverage_by_session: Dict[str, Dict[str, Any]] = {}
        for sd_k in sorted(cov_by_sess_acc.keys()):
            acc = cov_by_sess_acc[sd_k]
            s_n = int(acc["samples"])
            coverage_by_session[sd_k] = {
                "samples": s_n,
                "covered_80_count": int(acc["covered_80_count"]),
                "realized_coverage_80": round(float(acc["covered_80_count"]) / float(max(1, s_n)), 4),
                "mean_residual_usd": round(float(np.mean(acc["resids"])), 2),
                "mean_shortfall_frac": round(float(np.mean(acc["shortfalls"])), 5),
            }
        realized_oos_cov_80 = round(float(total_cov_hits) / float(max(1, n_cal)), 4)

        # 2. Unclipped empirical 99% tail loss / CVaR across all unclipped fit rows (captures >$500 & 1% tail!)
        loss_usd_all = np.asarray([max(0.0, -float(r[1])) for r in all_rows_in], dtype=np.float64)
        loss_frac_all = np.asarray([max(0.0, -float(r[1]) / float(r[4])) for r in all_rows_in], dtype=np.float64)
        loss_frac_capped = np.minimum(1.0, loss_frac_all)

        k_tail_99 = max(1, int(math.ceil(0.01 * float(n_all))))
        sorted_usd_desc = np.sort(loss_usd_all)[::-1]
        sorted_frac_desc = np.sort(loss_frac_capped)[::-1]
        emp_cvar99_usd = float(np.mean(sorted_usd_desc[:k_tail_99]))
        emp_cvar99_frac_eq = float(np.mean(sorted_frac_desc[:k_tail_99]))

        # Also check held-out calibration block worst tail (never weaker than full cohort)
        loss_frac_cal = np.asarray([min(1.0, max(0.0, -float(r[1]) / float(r[4]))) for r in cal_rows_in], dtype=np.float64)
        k_tail_cal = max(1, int(math.ceil(0.01 * float(n_cal))))
        emp_cvar99_frac_oos = float(np.mean(np.sort(loss_frac_cal)[::-1][:k_tail_cal]))
        emp_cvar99_frac = max(emp_cvar99_frac_eq, emp_cvar99_frac_oos)

        emp_q99_usd = float(np.quantile(loss_usd_all, 0.99))
        emp_q99_frac = float(np.quantile(loss_frac_capped, 0.99))
        max_loss_usd = float(np.max(loss_usd_all))

        tail_unc = round(1.0 / math.sqrt(float(k_tail_99) + 1.0), 4)
        finite_sample_uplift = min(0.25, 0.50 / math.sqrt(float(n_all) + 4.0))
        conf_cvar99_frac = min(1.0, max(emp_cvar99_frac, emp_cvar99_frac + finite_sample_uplift))

        return {
            "empirical_ev_bias_usd": round(mean_raw_bias_usd, 2),
            "shrunk_ev_bias_usd": round(shrunk_bias_usd, 2),
            "empirical_ev_bias_frac": round(mean_bias_frac, 5),
            "shrunk_ev_bias_frac": round(shrunk_bias_frac, 5),
            "conformal_ev_margin_frac": round(conf_margin_frac, 5),
            "conformal_ev_lower_usd": round(conf_ev_lower_usd, 2),
            "conformal_cvar99_frac": round(conf_cvar99_frac, 4),
            "empirical_cvar99_usd": round(emp_cvar99_usd, 2),
            "empirical_cvar99_frac": round(emp_cvar99_frac, 4),
            "empirical_q99_loss_usd": round(emp_q99_usd, 2),
            "empirical_q99_loss_frac": round(emp_q99_frac, 4),
            "max_observed_loss_usd": round(max_loss_usd, 2),
            "tail_sample_count": int(k_tail_99),
            "tail_sample_uncertainty": tail_unc,
            "conformal_tail_sufficient": bool(n_all >= 100),
            "oos_residual_count": int(n_cal),
            "distinct_oos_sessions": int(oos_sessions_count),
            "oos_conformal_sample_count": int(n_cal),
            "oos_conformal_session_count": int(oos_sessions_count),
            "realized_oos_coverage_80": realized_oos_cov_80,
            "coverage_by_session": coverage_by_session,
            "in_sample_leakage": False,
            "conformal_method": method_label,
        }

    # Attempt strict chronological multi-session partition before checking empirical eligibility
    train_rows: List[Any] = []
    cal_rows: List[Any] = []
    oos_sess_cnt = 0
    if n >= min_req:
        train_rows, cal_rows, oos_sess_cnt = _partition_chronological_holdout(valid_rows)

    eligible_empirical = bool(
        n >= min_req
        and len(train_rows) >= 4
        and len(cal_rows) >= 4
        and oos_sess_cnt >= 2
    )

    if not eligible_empirical:
        y_vals = [r[1] for r in valid_rows]
        replay_resids = [r[1] - r[2] for r in valid_rows]
        green_mfes = [(r[1], r[3]) for r in valid_rows if r[3] >= 5.0]
        mfe_capture = (
            sum(max(0.0, rp) for rp, _ in green_mfes) / max(1.0, sum(mf for _, mf in green_mfes))
            if green_mfes
            else 1.0
        )
        wins = sum(1 for r in valid_rows if r[1] > 0.0)
        distinct_all_sessions = len({r[6] for r in valid_rows if r[6]})
        if n == 0 and excluded_undated > 0:
            rej_reason = "undated_rows_rejected"
        elif n < min_req:
            rej_reason = f"insufficient_dated_samples:{n}<{min_req}"
        elif oos_sess_cnt < 2:
            rej_reason = f"insufficient_oos_sessions:{oos_sess_cnt}<2"
        elif len(cal_rows) < 4:
            rej_reason = f"insufficient_oos_residuals:{len(cal_rows)}<4"
        else:
            rej_reason = "insufficient_chronological_split"

        # Prior weights were NOT fitted to valid_rows -> evaluating w_prior has zero in-sample leakage
        debias_conf = _compute_debias_and_conformal(
            w_prior,
            valid_rows if distinct_all_sessions >= 2 else [],
            valid_rows,
            oos_sessions_count=oos_sess_cnt,
            method_label="prior_fallback",
        )
        debias_conf["oos_residual_count"] = 0
        debias_conf["distinct_oos_sessions"] = int(oos_sess_cnt)
        debias_conf["oos_conformal_sample_count"] = 0
        debias_conf["oos_conformal_session_count"] = int(oos_sess_cnt)
        debias_conf["conformal_method"] = "prior_fallback"
        return {
            "updated_at": utcnow(),
            "sample_count": n,
            "fit_sample_count": n,
            "fit_train_sample_count": 0,
            "total_closed_count": closed_total_n,
            "distinct_dated_sessions": distinct_all_sessions,
            "calibration_mode": "prior_fallback",
            "empirical_ready": False,
            "predictor_frozen_to_calibration_split": False,
            "rejection_reason": rej_reason,
            "sniper_mode": bool(sniper_mode),
            "prior_fallback": True,
            "excluded_missing_gpu": excluded_missing_gpu,
            "excluded_pre_sniper": excluded_pre_sniper,
            "excluded_undated": excluded_undated,
            "weights": {
                "intercept": round(float(w_prior[0]), 4),
                "hist_mean_pnl": round(float(w_prior[1]), 4),
                "mc_fair_ev": round(float(w_prior[2]), 4),
                "gpu_pathwise_ev": round(float(w_prior[3]), 4),
                "spread_usd": round(float(w_prior[4]), 4),
            },
            "replay_optimism_bias_usd": round(float(np.mean(replay_resids)), 2) if replay_resids else 0.0,
            "mean_realized_pnl_usd": round(float(np.mean(y_vals)), 2) if y_vals else 0.0,
            "win_rate": round(wins / n, 4) if n > 0 else 0.0,
            "mfe_capture_ratio": round(min(1.5, max(0.0, mfe_capture)), 4),
            **debias_conf,
        }

    # Chronological session split: fit w_split ONLY on strictly older train sessions,
    # score residuals on strictly later held-out sessions, and FREEZE deployed predictor to w_split!
    w_split = _fit_ridge_weights_subset(train_rows)
    debias_conf = _compute_debias_and_conformal(
        w_split,
        cal_rows,
        valid_rows,
        oos_sessions_count=oos_sess_cnt,
        method_label="chronological_session_split_conformal",
    )

    # Deployed predictor remains FROZEN to w_split (zero mismatch between conformal residuals and deployed weights!)
    w_intercept, w_hist, w_fair, w_pw, w_spread = [float(x) for x in w_split]
    y = np.array([r[1] for r in valid_rows], dtype=np.float64)

    replay_resids = [r[1] - r[2] for r in valid_rows]
    green_mfes = [(r[1], r[3]) for r in valid_rows if r[3] >= 5.0]
    mfe_capture = (
        sum(max(0.0, rp) for rp, _ in green_mfes) / max(1.0, sum(mf for _, mf in green_mfes))
        if green_mfes
        else 1.0
    )
    wins = sum(1 for r in valid_rows if r[1] > 0.0)
    win_vals = [float(r[1]) for r in valid_rows if r[1] > 0.0]
    loss_vals = [float(r[1]) for r in valid_rows if r[1] <= 0.0]
    avg_win_usd = round(float(np.mean(win_vals)), 2) if win_vals else 0.0
    avg_loss_usd = round(float(np.mean(loss_vals)), 2) if loss_vals else 0.0
    payoff_ratio = round(avg_win_usd / abs(avg_loss_usd), 4) if (avg_win_usd > 0.0 and avg_loss_usd < 0.0) else 0.0
    distinct_all_sessions = len({r[6] for r in valid_rows if r[6]})

    return {
        "updated_at": utcnow(),
        "sample_count": n,
        "fit_sample_count": n,
        "fit_train_sample_count": len(train_rows),
        "total_closed_count": closed_total_n,
        "distinct_dated_sessions": distinct_all_sessions,
        "calibration_mode": "empirical_calibrated",
        "empirical_ready": True,
        "predictor_frozen_to_calibration_split": True,
        "rejection_reason": None,
        "sniper_mode": bool(sniper_mode),
        "prior_fallback": False,
        "excluded_missing_gpu": excluded_missing_gpu,
        "excluded_pre_sniper": excluded_pre_sniper,
        "excluded_undated": excluded_undated,
        "weights": {
            "intercept": round(w_intercept, 4),
            "hist_mean_pnl": round(w_hist, 4),
            "mc_fair_ev": round(w_fair, 4),
            "gpu_pathwise_ev": round(w_pw, 4),
            "spread_usd": round(w_spread, 4),
        },
        "replay_optimism_bias_usd": round(float(np.mean(replay_resids)), 2),
        "mean_realized_pnl_usd": round(float(np.mean(y)), 2),
        "avg_win_usd": avg_win_usd,
        "avg_loss_usd": avg_loss_usd,
        "payoff_ratio": payoff_ratio,
        "win_rate": round(wins / n, 4),
        "mfe_capture_ratio": round(min(1.5, max(0.0, mfe_capture)), 4),
        **debias_conf,
    }


fit_option_sim_calibration = fit_option_sim_calibrator


def compute_conformal_ev_and_cvar_bounds(
    candidate: Dict[str, Any],
    calibration: Optional[Dict[str, Any]] = None,
    *,
    live_bid: Optional[float] = None,
    live_ask: Optional[float] = None,
    tp_mult: float = 1.0,
    quantity: int = 1,
    sniper_mode: Optional[bool] = None,
) -> Dict[str, float]:
    """
    SOTA-4 Weighted Split-Conformal per-candidate Lower EV and Upper 99% CVaR safety bounds.
    Scales calibration-fitted `conformal_ev_margin_frac` and `conformal_cvar99_frac` by the
    candidate's actual contract outlay so Kelly sizing carries finite-sample risk guarantees.
    """
    cal_dict = calibration if isinstance(calibration, dict) else {}
    qty = max(1, int(quantity or 1))
    ask_px = _finite(live_ask if live_ask is not None else candidate.get("ask"), 0.0)
    if ask_px <= 0.0:
        ask_px = max(0.10, _finite(candidate.get("maker_entry_price"), 1.50))
    outlay_total = max(25.0, ask_px * 100.0 * qty)

    point_ev = predict_calibrated_option_ev(
        candidate,
        cal_dict,
        live_bid=live_bid,
        live_ask=live_ask,
        tp_mult=tp_mult,
        quantity=qty,
        sniper_mode=sniper_mode,
        apply_bias_correction=True,
    )
    margin_frac = max(0.0, min(0.75, _finite(cal_dict.get("conformal_ev_margin_frac"), 0.20)))
    cvar99_frac = max(0.10, min(1.0, _finite(cal_dict.get("conformal_cvar99_frac"), 0.45)))
    ev_lower_usd = round(point_ev - margin_frac * outlay_total, 2)
    cvar99_usd = round(cvar99_frac * outlay_total, 2)
    fit_n = int(cal_dict.get("fit_sample_count") if cal_dict.get("fit_sample_count") is not None else (cal_dict.get("sample_count") or 0))
    prior_fb = bool(cal_dict.get("prior_fallback", fit_n == 0))
    cal_mode = str(cal_dict.get("calibration_mode") or ("prior_fallback" if fit_n == 0 else ("model_stress" if prior_fb else "empirical_calibrated")))
    emp_ready = bool(cal_dict.get("empirical_ready")) if "empirical_ready" in cal_dict else bool(fit_n >= 8 and not prior_fb)
    tail_unc = _finite(cal_dict.get("tail_sample_uncertainty"), 1.0)
    tail_suff = bool(cal_dict.get("conformal_tail_sufficient", False))
    return {
        "point_calibrated_ev_usd": round(point_ev, 2),
        "conformal_ev_lower_usd": ev_lower_usd,
        "conformal_ev_margin_frac": round(margin_frac, 5),
        "conformal_cvar99_frac": round(cvar99_frac, 4),
        "conformal_cvar99_usd": cvar99_usd,
        "fit_sample_count": fit_n,
        "calibration_mode": cal_mode,
        "empirical_ready": emp_ready,
        "tail_sample_uncertainty": round(tail_unc, 4),
        "conformal_tail_sufficient": tail_suff,
    }


def compute_effective_stopping_ev(
    pw_ev: float,
    snell_ev: Optional[float] = None,
) -> float:
    """Combines rigid-ratchet pathwise EV with the zero-bias, 2-fold OOS cross-fitted Snell-Envelope
    optimal stopping EV (`0.35 * pw + 0.65 * snell`) when `gpu_snell_ev` is available.

    Passes strict zero-edge martingale audit (`+$0.06` at zero spread, `-$1.50..-7.14` with spread)
    while aligning pre-trade valuation with the live Snell-Envelope ABTP stopping surface instead of
    the legacy `+7.5%/-12%` fixed ratchet. Falls back identically to `pw_ev` when `snell_ev` is absent.
    """
    pw_f = _finite(pw_ev, 0.0)
    sn_f = _finite_opt(snell_ev)
    if sn_f is None:
        return round(pw_f, 2)
    return round(0.35 * pw_f + 0.65 * sn_f, 2)


def predict_calibrated_option_ev(
    candidate: Dict[str, Any],
    calibration: Optional[Dict[str, Any]] = None,
    *,
    live_bid: Optional[float] = None,
    live_ask: Optional[float] = None,
    tp_mult: float = 1.0,
    quantity: int = 1,
    sniper_mode: Optional[bool] = None,
    apply_bias_correction: bool = False,
) -> float:
    """
    Computes calibrated pre-trade expected net profit (USD) combining 120d historical replay,
    GPU Monte Carlo fair-value edge, GPU barrier pathwise / Snell optimal stopping EV, and live
    bid-ask spread slippage.
    When `apply_bias_correction=True`, applies Outlay-Normalized Empirical-Bayes residual debiasing
    (`shrunk_ev_bias_frac * outlay`, falling back to `shrunk_ev_bias_usd`) to prevent systematically
    over-optimistic marginal entries without truncating true stop-loss tails.
    """
    cal_dict = calibration if isinstance(calibration, dict) else {}
    weights = (cal_dict.get("weights") or {}) if cal_dict else {}
    eff_sniper = bool(cal_dict.get("sniper_mode")) if sniper_mode is None else bool(sniper_mode)
    prior = SNIPER_SIM_PRIOR_WEIGHTS if eff_sniper else DEFAULT_SIM_PRIOR_WEIGHTS

    w0 = _finite(weights.get("intercept"), prior[0])
    w_hist = _finite(weights.get("hist_mean_pnl"), prior[1])
    w_fair = _finite(weights.get("mc_fair_ev"), prior[2])
    w_pw = _finite(weights.get("gpu_pathwise_ev"), prior[3])
    w_sp = _finite(weights.get("spread_usd"), prior[4])

    ask_px = _finite(live_ask if live_ask is not None else candidate.get("ask"), 0.0)
    bid_px = _finite(live_bid if live_bid is not None else candidate.get("bid"), ask_px)
    spread_usd = max(0.0, (ask_px - bid_px) * 100.0) if ask_px > 0 else 0.0

    hist_ev = _finite(candidate.get("historical_replay_mean_pnl"), max(5.0, ask_px * 30.0))
    gpu_px = _finite_opt(candidate.get("gpu_mc_price"))
    pw_ev = _finite_opt(candidate.get("gpu_pathwise_ev"))
    snell_ev = _finite_opt(candidate.get("gpu_snell_ev"))

    if gpu_px is None and pw_ev is None:
        # Unenriched fallback (e.g. CPU/synthetic tests without GPU fields): preserve historical replay behavior
        return round(hist_ev * max(1, int(quantity or 1)) * max(0.5, float(tp_mult or 1.0)), 2)

    mc_fair_ev = (gpu_px - ask_px) * 100.0 if (gpu_px is not None and ask_px > 0) else 0.0
    if pw_ev is not None:
        pw_ev_val = (
            compute_effective_stopping_ev(pw_ev, snell_ev)
            if (eff_sniper and snell_ev is not None)
            else pw_ev
        )
    else:
        pw_ev_val = 0.0
    # Retain -0.50 spread penalty ONLY on legacy fallback rows missing gpu_pathwise_ev
    eff_w_sp = w_sp if (pw_ev is not None) else min(w_sp, -0.50)

    bias_adj = 0.0
    if apply_bias_correction:
        outlay_1c = max(25.0, (ask_px if ask_px > 0.0 else 1.50) * 100.0)
        if cal_dict.get("shrunk_ev_bias_frac") is not None:
            raw_bias = _finite(cal_dict.get("shrunk_ev_bias_frac"), 0.0) * outlay_1c
            if raw_bias < 0.0:
                bias_adj = max(-max(8.0, 0.15 * outlay_1c), 0.65 * raw_bias)
        elif cal_dict.get("shrunk_ev_bias_usd") is not None:
            raw_bias = _finite(cal_dict.get("shrunk_ev_bias_usd"), 0.0)
            if raw_bias < 0.0:
                bias_adj = max(-max(8.0, 0.15 * outlay_1c), 0.50 * raw_bias)

    per_contract_ev = w0 + w_hist * hist_ev + w_fair * mc_fair_ev + w_pw * pw_ev_val + eff_w_sp * spread_usd + bias_adj
    scaled = per_contract_ev * max(1, int(quantity or 1)) * max(0.75, min(1.60, float(tp_mult or 1.0)))
    return round(scaled, 2)


def check_pretrade_t0_continuation_parity(
    *,
    contract_id: str,
    symbol: str,
    option_type: str,
    strike: float,
    dte_days: float,
    limit_price: float,
    quantity: int,
    bid: float,
    ask: float,
    spot: float,
    iv: float,
    delta: Optional[float] = None,
    gamma: Optional[float] = None,
    theta: Optional[float] = None,
    vega: Optional[float] = None,
    target_pnl_frac: float = 0.35,
    stop_loss_frac: float = 0.25,
    live_nlp_score: float = 0.0,
    fp_drift: float = 0.0,
    l2_obi: Optional[float] = None,
    price_hurst_dfa: Optional[float] = None,
    snell_surface: Optional[Any] = None,
    gpu_research: Optional[Dict[str, Any]] = None,
    ci_signal: Optional[Dict[str, Any]] = None,
    macro_regime: Optional[str] = None,
    min_t0_edge_usd: float = 0.0,
) -> Dict[str, Any]:
    """Zero-latency `t = 0` shadow dry-run of `evaluate_held_option_sim_vs_reality` at proposed fill price.

    Rejects mirage pre-trade candidates (such as `XLF $57.5C` showing `+$6.97` pre-trade EV yet
    `-$1.90` live continuation edge 36 seconds after fill). Shares identical L2 OBI + CI drift parity.
    """
    ev_t0 = evaluate_held_option_sim_vs_reality(
        contract_id=str(contract_id or "t0_dryrun"),
        symbol=str(symbol or ""),
        option_type=str(option_type or "call"),
        strike=float(strike or 0.0),
        dte_days=float(dte_days or 14.0),
        entry_premium=float(limit_price),
        quantity=max(1, int(quantity or 1)),
        bid=float(bid),
        ask=float(ask),
        spot=float(spot),
        iv=float(iv or 0.35),
        delta=delta,
        gamma=gamma,
        theta=theta,
        vega=vega,
        peak_mark=float(limit_price),
        target_pnl_frac=float(target_pnl_frac),
        stop_loss_frac=float(stop_loss_frac),
        live_nlp_score=float(live_nlp_score or 0.0),
        fp_drift=float(fp_drift or 0.0),
        l2_obi=l2_obi,
        price_hurst_dfa=price_hurst_dfa,
        snell_surface=snell_surface,
        gpu_research=gpu_research,
        anchor=None,
        recent_trajectory=[],
        ci_signal=ci_signal,
        macro_regime=macro_regime,
    )
    t0_edge = float(ev_t0.get("continuation_edge_usd") or 0.0)
    t0_pop = float(ev_t0.get("live_pop") or 0.0)
    return {
        "t0_cont_edge_usd": round(t0_edge, 2),
        "t0_live_pop": round(t0_pop, 4),
        "t0_live_phys_pop": round(float(ev_t0.get("live_phys_pop") or t0_pop), 4),
        "parity_ok": bool(t0_edge >= float(min_t0_edge_usd)),
    }


def compute_abtp_profit_capture_calibration(
    recent_anchors: Sequence[Dict[str, Any]],
    *,
    min_mfe_pct: float = 8.0,
    window: int = 15,
) -> Dict[str, Any]:
    """
    Self-Adjusting "Fail-to-Take-Profit" (ABTP) Calibration (Unbiased):
    Inspects the last `window` (default 15) closed AND open option anchors (including BOTH
    open-faded AND intact open winners so profit-capture is statistically unbiased!) that
    reached `mfe_pct >= min_mfe_pct` (default 8.0%), computes:
      - `mfe_giveback_events`: count of winners (>= 8% MFE) that closed red/breakeven or captured < 50% of MFE
      - `mfe_profit_capture_ratio`: mean clipped realized/current return-to-MFE ratio in [0.0, 1.0]
      - `abtp_tightness_factor`: adaptive multiplier in [0.65, 1.00] that tightens toward 0.65 when
        capture_ratio < 0.55 or giveback_events >= 2, and relaxes toward 1.00 when capture_ratio >= 0.70.
    """
    mfe_floor = max(1.0, _finite(min_mfe_pct, 8.0))
    win_lim = max(1, int(window or 15))
    evaluated: List[Tuple[float, bool]] = []

    for row in recent_anchors or []:
        if not isinstance(row, dict):
            continue
        mfe_v = _finite_opt(row.get("mfe_pct"))
        if mfe_v is None or mfe_v < mfe_floor:
            continue
        st = str(row.get("status") or "").strip().lower()
        if st == "closed":
            ret_pct = _finite_opt(row.get("realized_return_pct"))
            if ret_pct is None:
                rpnl_v = _finite_opt(row.get("realized_pnl"))
                epx_v = _finite_opt(row.get("fill_price")) or _finite_opt(row.get("entry_limit_price"))
                qty_v = max(1.0, _finite(row.get("quantity"), 1.0))
                if rpnl_v is not None and epx_v is not None and epx_v > 0.0:
                    ret_pct = (rpnl_v / (epx_v * 100.0 * qty_v)) * 100.0
                else:
                    expx_v = _finite_opt(row.get("exit_price"))
                    if expx_v is not None and epx_v is not None and epx_v > 0.0:
                        ret_pct = ((expx_v - epx_v) / epx_v) * 100.0
            if ret_pct is None:
                continue
            cap_v = min(1.0, max(0.0, ret_pct / mfe_v))
            is_gb = bool(ret_pct <= 0.0 or cap_v < 0.50)
            evaluated.append((cap_v, is_gb))
        elif st == "open":
            cur_ret = _finite_opt(row.get("latest_upnl_pct"))
            if cur_ret is None:
                cur_ret = _finite_opt(row.get("current_return_pct"))
            if cur_ret is None:
                cur_ret = _finite_opt(row.get("unrealized_pnl_pct"))
            if cur_ret is None:
                mae_v = _finite_opt(row.get("mae_pct"))
                if mae_v is not None and mae_v <= -5.0:
                    cur_ret = mae_v
            if cur_ret is None:
                continue
            cap_open = min(1.0, max(0.0, cur_ret / mfe_v))
            is_gb_open = bool(cur_ret <= 0.0 or cap_open < 0.50)
            # Unbiased capture: include ALL open anchors >= min_mfe_pct (both faded givebacks AND intact open winners!)
            evaluated.append((cap_open, is_gb_open))
        if len(evaluated) >= win_lim:
            break

    if not evaluated:
        return {
            "abtp_tightness_factor": 1.0,
            "mfe_profit_capture_ratio": 1.0,
            "mfe_giveback_events": 0,
            "mfe_evaluated_trades": 0,
        }

    capture_ratio = sum(c for c, _ in evaluated) / len(evaluated)
    giveback_events = sum(1 for _, gb in evaluated if gb)

    capture_penalty = (0.22 * ((0.55 - capture_ratio) / 0.55)) if capture_ratio < 0.55 else 0.0
    if giveback_events >= 2 and capture_ratio < 0.70:
        giveback_penalty = min(0.18, 0.06 + 0.02 * (giveback_events - 2))
    elif giveback_events >= 2 and capture_ratio >= 0.70:
        relax_rem = max(0.0, (0.80 - capture_ratio) / 0.10)
        giveback_penalty = min(0.05, 0.03 * relax_rem)
    else:
        giveback_penalty = 0.0
    band_penalty = (
        0.03 * ((0.70 - capture_ratio) / 0.15)
        if (0.55 <= capture_ratio < 0.70 and giveback_events == 1)
        else 0.0
    )
    tightness = round(min(1.00, max(0.65, 1.00 - (capture_penalty + giveback_penalty + band_penalty))), 4)
    return {
        "abtp_tightness_factor": tightness,
        "mfe_profit_capture_ratio": round(min(1.0, max(0.0, capture_ratio)), 4),
        "mfe_giveback_events": int(giveback_events),
        "mfe_evaluated_trades": len(evaluated),
    }


def refresh_and_persist_sim_calibration(
    mem_db_path: Path,
    ledger: Any = None,
    *,
    sniper_mode: Optional[bool] = None,
    sniper_start_ts: Optional[str] = None,
    min_samples: int = 15,
) -> Dict[str, Any]:
    """Fits Bayesian-Ridge simulator calibration and ABTP profit-capture tightness from anchors and mirrors to SQLite + Ledger."""
    p = Path(mem_db_path)
    eff_sniper = sniper_mode
    eff_start = sniper_start_ts
    if eff_sniper is None:
        try:
            cfg_p = p.resolve().parent.parent / "trading_control" / "config.json"
            if cfg_p.is_file():
                cfg_obj = json.loads(cfg_p.read_text(encoding="utf-8-sig"))
                eff_sniper = bool(cfg_obj.get("sniper_options_calibration"))
                if eff_sniper and eff_start is None:
                    eff_start = (
                        str(cfg_obj.get("sniper_calibration_epoch_date") or "").strip()
                        or str(cfg_obj.get("limited_margin_activation_date") or "").strip()
                        or None
                    )
        except Exception:
            eff_sniper = False
    eff_sniper = bool(eff_sniper)
    closed_rows: List[Dict[str, Any]] = []
    abtp_cal: Dict[str, Any] = {
        "abtp_tightness_factor": 1.0,
        "mfe_profit_capture_ratio": 1.0,
        "mfe_giveback_events": 0,
        "mfe_evaluated_trades": 0,
    }
    try:
        if p.exists():
            with closing(_connect_mem_db(p, readonly=False)) as conn, conn:
                ensure_option_sim_tables(conn)
                closed_rows = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM option_sim_anchors WHERE status = 'closed' AND realized_pnl IS NOT NULL ORDER BY exit_ts DESC LIMIT 500"
                    ).fetchall()
                ]
                db_tables = {
                    str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                has_traj_tbl = "option_sim_trajectories" in db_tables
                has_pos_tbl = "options_positions" in db_tables
                pos_cols = (
                    {str(r[1]) for r in conn.execute("PRAGMA table_info(options_positions)").fetchall()}
                    if has_pos_tbl
                    else set()
                )
                mfe_anchor_rows = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM option_sim_anchors "
                        "WHERE LOWER(COALESCE(status, '')) IN ('closed', 'open') "
                        "AND COALESCE(mfe_pct, 0) >= 8.0 "
                        "ORDER BY COALESCE(exit_ts, entry_ts) DESC LIMIT 60"
                    ).fetchall()
                ]
                for mr in mfe_anchor_rows:
                    if str(mr.get("status") or "").strip().lower() == "open":
                        latest_u = None
                        if has_traj_tbl:
                            t_r = None
                            aid_m = mr.get("anchor_id")
                            cid_m = mr.get("contract_id")
                            if aid_m:
                                t_r = conn.execute(
                                    "SELECT unrealized_pnl_pct FROM option_sim_trajectories "
                                    "WHERE anchor_id = ? AND unrealized_pnl_pct IS NOT NULL "
                                    "ORDER BY id DESC LIMIT 1",
                                    (str(aid_m),),
                                ).fetchone()
                            if not t_r and cid_m:
                                t_r = conn.execute(
                                    "SELECT unrealized_pnl_pct FROM option_sim_trajectories "
                                    "WHERE contract_id = ? AND observed_at >= COALESCE(?, '') "
                                    "AND unrealized_pnl_pct IS NOT NULL ORDER BY id DESC LIMIT 1",
                                    (str(cid_m), str(mr.get("entry_ts") or "")),
                                ).fetchone()
                            if t_r and t_r[0] is not None:
                                latest_u = _finite_opt(t_r[0])
                        if (
                            latest_u is None
                            and has_pos_tbl
                            and mr.get("contract_id")
                            and "instrument_id" in pos_cols
                            and "unrealized_pnl_pct" in pos_cols
                        ):
                            p_r = conn.execute(
                                "SELECT unrealized_pnl_pct FROM options_positions WHERE instrument_id = ? LIMIT 1",
                                (str(mr.get("contract_id")),),
                            ).fetchone()
                            if p_r and p_r[0] is not None:
                                latest_u = _finite_opt(p_r[0])
                        if latest_u is not None:
                            mr["latest_upnl_pct"] = latest_u
                abtp_cal = compute_abtp_profit_capture_calibration(mfe_anchor_rows, min_mfe_pct=8.0, window=15)
                cal = fit_option_sim_calibrator(
                    closed_rows,
                    sniper_mode=eff_sniper,
                    min_samples=min_samples,
                    sniper_start_ts=eff_start,
                )
                cal.update(abtp_cal)
                conn.execute(
                    "INSERT OR REPLACE INTO option_sim_calibration (id, updated_at, sample_count, payload) VALUES (1, ?, ?, ?)",
                    (cal["updated_at"], int(cal["sample_count"]), json.dumps(cal, allow_nan=False)),
                )
        else:
            cal = fit_option_sim_calibrator([], sniper_mode=eff_sniper, min_samples=min_samples, sniper_start_ts=eff_start)
            cal.update(abtp_cal)
    except sqlite3.Error:
        cal = fit_option_sim_calibrator(closed_rows, sniper_mode=eff_sniper, min_samples=min_samples, sniper_start_ts=eff_start)
        cal.update(abtp_cal)

    if ledger is not None and hasattr(ledger, "set"):
        try:
            ledger.set("option_sim_calibration", cal)
        except Exception:
            pass
    return cal


def backfill_option_sim_anchors(
    mem_db_path: Path,
    control_db_path: Optional[Path] = None,
    discovery_db_path: Optional[Path] = None,
    ledger: Any = None,
) -> Dict[str, int]:
    """
    Idempotently backfills option_sim_anchors for any open or closed options_trades / intents
    missing an anchor (including currently held options and historical closed trades), then refreshes calibration.
    """
    mem_p = Path(mem_db_path)
    if not mem_p.exists():
        return {"inserted_open": 0, "inserted_closed": 0, "closed_synced": 0}

    intents_by_sym_px: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    if control_db_path and Path(control_db_path).exists():
        try:
            with closing(sqlite3.connect(f"file:{Path(control_db_path).as_posix()}?mode=ro", uri=True, timeout=30.0)) as cconn:
                cconn.execute("PRAGMA busy_timeout=30000;")
                for ref_id, payload_s, broker_id, st, created_at in cconn.execute(
                    "SELECT ref_id, payload, broker_id, state, created_at FROM intents"
                ).fetchall():
                    try:
                        pl = json.loads(payload_s)
                    except Exception:
                        continue
                    if pl.get("asset") == "option" and pl.get("effect") == "open":
                        sym = str(pl.get("symbol") or "").upper()
                        lpx = round(_finite(pl.get("limit_price"), 0.0), 2)
                        pl["_ref_id"] = ref_id
                        pl["_broker_id"] = broker_id
                        pl["_state"] = st
                        pl["_created_at"] = created_at
                        intents_by_sym_px.setdefault((sym, lpx), []).append(pl)
        except sqlite3.Error:
            pass

    disc_by_cid: Dict[str, Dict[str, Any]] = {}
    disc_by_spec: Dict[Tuple[str, str, float, str], Dict[str, Any]] = {}
    if discovery_db_path and Path(discovery_db_path).exists():
        try:
            with closing(sqlite3.connect(f"file:{Path(discovery_db_path).as_posix()}?mode=ro", uri=True, timeout=30.0)) as dconn:
                dconn.execute("PRAGMA busy_timeout=30000;")
                dtables = {r[0] for r in dconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "option_research" in dtables:
                    for cid_r, pl_s in dconn.execute("SELECT contract_id, payload FROM option_research WHERE payload IS NOT NULL").fetchall():
                        try:
                            po = json.loads(pl_s)
                        except Exception:
                            continue
                        if isinstance(po, dict) and cid_r:
                            disc_by_cid[str(cid_r)] = po
                            sp_key = (
                                str(po.get("symbol") or "").upper(),
                                str(po.get("type") or po.get("option_type") or "").lower(),
                                round(_finite(po.get("strike"), 0.0), 2),
                                str(po.get("expiration_date") or po.get("expiration") or ""),
                            )
                            disc_by_spec[sp_key] = po
        except sqlite3.Error:
            pass

    ins_open = 0
    ins_closed = 0
    synced_closed = 0

    try:
        with closing(_connect_mem_db(mem_p, readonly=False)) as conn, conn:
            ensure_option_sim_tables(conn)
            mtables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "options_trades" not in mtables:
                return {"inserted_open": 0, "inserted_closed": 0, "closed_synced": 0}

            pos_cid_map: Dict[Tuple[str, str, float, str], Tuple[str, float]] = {}
            if "options_positions" in mtables:
                pos_cols = {r[1] for r in conn.execute("PRAGMA table_info(options_positions)").fetchall()}
                sel_ot = "option_type" if "option_type" in pos_cols else "''"
                for r_p in conn.execute(
                    f"SELECT instrument_id, symbol, {sel_ot}, strike, expiration_date, high_watermark FROM options_positions"
                ).fetchall():
                    p_ot = _normalize_option_type_strict(r_p[2])
                    pos_cid_map[(str(r_p[1] or "").upper(), p_ot, round(_finite(r_p[3], 0.0), 2), str(r_p[4] or ""))] = (
                        str(r_p[0]),
                        _finite(r_p[5], 0.0),
                    )

            open_trades = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM options_trades WHERE position_effect = 'open' "
                    "AND (LOWER(COALESCE(status, '')) IN ('filled', 'executed', 'closed', 'partially_filled') "
                    "OR (LOWER(COALESCE(status, '')) IN ('cancelled', 'canceled') AND COALESCE(fill_price, 0) > 0 AND COALESCE(premium_total, 0) > 0)) "
                    "ORDER BY created_at ASC"
                ).fetchall()
            ]
            close_trades = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM options_trades WHERE position_effect = 'close' "
                    "AND (LOWER(COALESCE(status, '')) IN ('filled', 'executed', 'closed', 'partially_filled') "
                    "OR (LOWER(COALESCE(status, '')) IN ('cancelled', 'canceled') "
                    "AND COALESCE(fill_price, 0) > 0 "
                    "AND (ABS(COALESCE(realized_pnl, 0)) > 1e-6 OR COALESCE(premium_total, 0) > 0))) "
                    "ORDER BY created_at ASC"
                ).fetchall()
            ]

        # Build strict C06 remaining-quantity tracker for every closing fill (NEVER discard remainder on partial match!)
        close_pool: List[Dict[str, Any]] = []
        for ct_idx, ct in enumerate(close_trades):
            ct_key = str(ct.get("order_id") or f"idx:{ct_idx}")
            c_st = str(ct.get("status") or "filled").lower()
            c_px = _finite(ct.get("fill_price") or ct.get("limit_price"), 0.0)
            if c_px <= 0.0 and c_st in ("cancelled", "canceled"):
                continue
            proc_q = _finite_opt(ct.get("processed_quantity"))
            if proc_q is not None and proc_q > 0:
                leg_q = float(proc_q)
            elif c_st in ("cancelled", "canceled", "partially_filled"):
                prem_tot = _finite(ct.get("premium_total"), 0.0)
                if prem_tot > 0 and c_px > 0:
                    leg_q = max(0.0, round(prem_tot / (c_px * 100.0), 4))
                else:
                    leg_q = max(0.0, _finite(ct.get("quantity"), 0.0))
            else:
                leg_q = max(1.0, _finite(ct.get("quantity"), 1.0))
            if leg_q <= 1e-6:
                continue
            ct_ts_raw = str(ct.get("closed_at") or ct.get("created_at") or "")
            ct_dt = _parse_utc_ts_strict(ct_ts_raw)
            ct_otype = _normalize_option_type_strict(ct.get("option_type"), ct.get("strategy"))
            ct_boid = _extract_broker_option_id(ct)
            close_pool.append({
                "key": ct_key,
                "raw": ct,
                "broker_option_id": ct_boid,
                "symbol": str(ct.get("symbol") or "").upper(),
                "option_type": ct_otype,
                "strike": round(_finite(ct.get("strike"), 0.0), 2),
                "expiration_date": str(ct.get("expiration_date") or ""),
                "price": c_px,
                "total_qty": leg_q,
                "rem_qty": leg_q,
                "dt": ct_dt,
                "ts_str": ct_ts_raw,
            })
        close_pool.sort(key=lambda x: (x["dt"] or datetime.max.replace(tzinfo=timezone.utc), x["key"]))

        for ot in open_trades:
            oid = str(ot.get("order_id") or "")
            sym = str(ot.get("symbol") or "").upper()
            otype = _normalize_option_type_strict(ot.get("option_type"), ot.get("strategy"))
            if otype not in ("call", "put"):
                otype = "put" if "put" in str(ot.get("strategy") or "").lower() else "call"
            strike = round(_finite(ot.get("strike"), 0.0), 2)
            exp_d = str(ot.get("expiration_date") or "")
            fill_px = _finite(ot.get("fill_price") or ot.get("limit_price"), 0.0)
            raw_open_st = str(ot.get("status") or "filled").lower()
            if raw_open_st in ("cancelled", "canceled", "partially_filled"):
                proc_open_q = _finite_opt(ot.get("processed_quantity"))
                if proc_open_q is not None and proc_open_q > 0:
                    qty = max(1, int(round(proc_open_q)))
                elif _finite(ot.get("premium_total"), 0.0) > 0 and fill_px > 0:
                    qty = max(1, int(round(_finite(ot.get("premium_total"), 0.0) / (fill_px * 100.0))))
                else:
                    continue
            else:
                qty = max(1, int(_finite(ot.get("quantity"), 1)))
            created_ts = str(ot.get("created_at") or utcnow())
            open_dt = _parse_utc_ts_strict(created_ts)
            if strike <= 0 or fill_px <= 0 or not sym or not exp_d:
                continue

            # Match intent for exact contract_id, entry quote, and intent expected_net_profit
            matched_intent = None
            cand_intents = intents_by_sym_px.get((sym, round(fill_px, 2)), [])
            for it in cand_intents:
                if it.get("_broker_id") == oid or abs(
                    (parse_timestamp(str(it.get("_created_at") or created_ts)) - parse_timestamp(created_ts)).total_seconds()
                ) <= 120.0:
                    matched_intent = it
                    break

            cid = _extract_broker_option_id(ot) or None
            if not cid and matched_intent:
                legs = matched_intent.get("legs") or []
                if legs and isinstance(legs[0], dict):
                    cid = legs[0].get("option_id")
            if not cid and (sym, otype, strike, exp_d) in pos_cid_map:
                cid = pos_cid_map[(sym, otype, strike, exp_d)][0]
            if not cid and (sym, otype, strike, exp_d) in disc_by_spec:
                cid = disc_by_spec[(sym, otype, strike, exp_d)].get("contract_id")
            if not cid:
                cid = f"synthetic_cid:{sym}:{exp_d}:{strike}:{otype}"
            open_boid = "" if str(cid).startswith("synthetic_cid:") else str(cid)

            disc_cand = dict(disc_by_cid.get(str(cid)) or disc_by_spec.get((sym, otype, strike, exp_d)) or {})
            ot_delta = _finite(ot.get("delta"), 0.0)
            disc_delta = _finite((disc_cand.get("greeks") or {}).get("delta"), 0.0)
            entry_delta = ot_delta if abs(ot_delta) > 1e-4 else (disc_delta if abs(disc_delta) > 1e-4 else (0.55 if otype == "call" else -0.55))
            ot_iv = _finite(ot.get("iv"), 0.0)
            disc_iv = _finite((disc_cand.get("greeks") or {}).get("iv"), 0.0) or _finite(disc_cand.get("iv"), 0.0)
            entry_iv = ot_iv if ot_iv > 1e-4 else (disc_iv if disc_iv > 1e-4 else 0.35)
            try:
                dte_e = max(
                    0.5,
                    float(
                        (
                            datetime.fromisoformat(exp_d[:10]).date()
                            - parse_timestamp(created_ts).astimezone(_NY_TZ).date()
                        ).days
                    ),
                )
            except Exception:
                dte_e = 14.0
            entry_spot = implied_spot_from_bs_delta(strike, entry_iv, dte_e, entry_delta, otype)
            disc_cand["spot"] = entry_spot
            disc_cand["iv"] = entry_iv
            disc_cand["greeks"] = {**(disc_cand.get("greeks") or {}), "delta": entry_delta, "iv": entry_iv}

            q_in = (matched_intent or {}).get("quote") or {"bid": round(fill_px * 0.96, 2), "ask": fill_px}
            intent_exp = _finite_opt((matched_intent or {}).get("expected_net_profit"))
            if disc_cand.get("historical_replay_mean_pnl") is None and intent_exp is not None:
                disc_cand["historical_replay_mean_pnl"] = round(intent_exp / max(1, qty), 2)

            aid = record_pretrade_option_anchor(
                mem_p,
                contract_id=str(cid),
                symbol=sym,
                option_type=otype,
                strike=strike,
                expiration_date=exp_d,
                quantity=qty,
                limit_price=fill_px,
                candidate=disc_cand,
                quote=q_in,
                order_id=oid or None,
                ref_id=str((matched_intent or {}).get("_ref_id") or ot.get("ref_id") or "") or None,
                intent_expected_net_profit=intent_exp,
                entry_ts=created_ts,
                first_fill_ts=created_ts,
            )
            if aid:
                # C06: Strict chronological FIFO allocation by broker_option_id or full (sym, exp, strike, option_type)
                # with remaining-quantity tracking across multi-contract closes!
                matched_closes: List[Tuple[Dict[str, Any], float, float, float]] = []
                acc_close_q = 0.0
                for cp in close_pool:
                    if cp["rem_qty"] <= 1e-6:
                        continue
                    if acc_close_q >= float(qty) - 1e-6:
                        break
                    # Strict causality: close timestamp MUST be >= open timestamp!
                    if open_dt is not None and cp["dt"] is not None and cp["dt"] < open_dt:
                        continue
                    # Strict contract match: broker_option_id when both present, else full 4-tuple WITH option_type
                    if open_boid and cp["broker_option_id"]:
                        if open_boid != cp["broker_option_id"]:
                            continue
                    else:
                        if not (
                            cp["symbol"] == sym
                            and cp["expiration_date"] == exp_d
                            and abs(cp["strike"] - strike) < 0.01
                            and cp["option_type"] == otype
                        ):
                            continue
                    take_q = min(cp["rem_qty"], max(0.0, float(qty) - acc_close_q))
                    if take_q <= 1e-6:
                        break
                    ct_raw = cp["raw"]
                    c_px = float(cp["price"])
                    raw_leg_pnl = _finite_opt(ct_raw.get("realized_pnl"))
                    if (
                        raw_leg_pnl is not None
                        and abs(raw_leg_pnl) > 1e-6
                        and abs(take_q - cp["total_qty"]) <= 1e-6
                        and abs(cp["rem_qty"] - cp["total_qty"]) <= 1e-6
                    ):
                        leg_pnl = raw_leg_pnl
                    else:
                        leg_pnl = (c_px - fill_px) * 100.0 * take_q
                    matched_closes.append((ct_raw, take_q, c_px, leg_pnl))
                    cp["rem_qty"] = max(0.0, cp["rem_qty"] - take_q)
                    acc_close_q += take_q

                is_closed_ot = bool(ot.get("closed_at")) or (acc_close_q >= float(qty) - 1e-6)
                if is_closed_ot or matched_closes:
                    if matched_closes:
                        tot_q = max(1e-6, sum(x[1] for x in matched_closes))
                        ex_px = sum(x[1] * x[2] for x in matched_closes) / tot_q
                        rpnl = sum(x[3] for x in matched_closes)
                        close_oids = [str(x[0].get("order_id")) for x in matched_closes if x[0].get("order_id")]
                        last_ct = matched_closes[-1][0]
                        raw_strat = str(last_ct.get("strategy") or "")
                        close_ts = str(last_ct.get("closed_at") or last_ct.get("created_at") or ot.get("closed_at") or utcnow())
                        eff_q_arg = min(float(qty), tot_q) if not ot.get("closed_at") else float(qty)
                    else:
                        ex_px = fill_px
                        rpnl = _finite(ot.get("realized_pnl"), 0.0)
                        if abs(rpnl) > 1e-6:
                            ex_px = max(0.0, fill_px + rpnl / (100.0 * max(1, qty)))
                        close_oids = []
                        raw_strat = str(ot.get("exit_reason") or ot.get("strategy") or "")
                        close_ts = str(ot.get("closed_at") or utcnow())
                        eff_q_arg = float(qty)

                    ex_reason = normalize_exit_reason(
                        raw_strat,
                        realized_pnl=rpnl,
                        entry_price=fill_px,
                        exit_price=ex_px,
                    )
                    if close_option_anchor(
                        mem_p,
                        anchor_id=str(aid),
                        contract_id=str(cid),
                        symbol=sym,
                        option_type=otype,
                        strike=strike,
                        expiration_date=exp_d,
                        exit_price=ex_px,
                        realized_pnl=rpnl,
                        exit_reason=ex_reason,
                        exit_ts=close_ts,
                        closed_quantity=eff_q_arg,
                        close_order_ids=close_oids,
                        allow_closed_update=True,
                        is_aggregate=True,
                    ):
                        synced_closed += 1
                    if eff_q_arg >= float(qty) - 1e-6:
                        ins_closed += 1
                    else:
                        ins_open += 1
                else:
                    # Sync high watermark from options_positions if present (matching WITH option_type!)
                    hwm_existing = pos_cid_map.get((sym, otype, strike, exp_d), ("", 0.0))[1]
                    if hwm_existing > 0:
                        with closing(_connect_mem_db(mem_p, readonly=False)) as conn, conn:
                            conn.execute(
                                "UPDATE option_sim_anchors SET peak_mark = MAX(COALESCE(peak_mark, 0), ?), "
                                "mfe_pct = ROUND((MAX(COALESCE(peak_mark, 0), ?) - fill_price) / MAX(0.01, fill_price) * 100.0, 3) "
                                "WHERE anchor_id = ?",
                                (hwm_existing, hwm_existing, aid),
                            )
                    ins_open += 1

        # Final pass: auto-heal any remaining closed anchors whose exit_reason is still a raw strategy label
        with closing(_connect_mem_db(mem_p, readonly=False)) as conn, conn:
            stale_rows = conn.execute(
                "SELECT anchor_id, contract_id, fill_price, exit_price, exit_reason, realized_pnl, mfe_pct "
                "FROM option_sim_anchors WHERE status = 'closed'"
            ).fetchall()
            for sr in stale_rows:
                if not _is_meaningful_exit_reason(sr["exit_reason"]):
                    t_row = conn.execute(
                        "SELECT recommended_action FROM option_sim_trajectories "
                        "WHERE contract_id = ? AND recommended_action IN ('sim_peak_harvest', 'sim_divergence_stop', 'opportunity_cost_rotation') "
                        "ORDER BY observed_at DESC LIMIT 1",
                        (str(sr["contract_id"] or ""),),
                    ).fetchone()
                    healed = normalize_exit_reason(
                        sr["exit_reason"],
                        trajectory_action=str(t_row[0]) if (t_row and t_row[0]) else None,
                        realized_pnl=sr["realized_pnl"],
                        entry_price=sr["fill_price"],
                        exit_price=sr["exit_price"],
                        mfe_pct=sr["mfe_pct"],
                    )
                    conn.execute(
                        "UPDATE option_sim_anchors SET exit_reason = ? WHERE anchor_id = ?",
                        (healed, str(sr["anchor_id"])),
                    )
    except sqlite3.Error:
        pass

    reg_bf_opt = 0
    if discovery_db_path is not None and Path(discovery_db_path).exists():
        try:
            from .equity_sim_tracker import backfill_anchor_macro_regimes
            reg_res = backfill_anchor_macro_regimes(mem_p, Path(discovery_db_path), tables=("option_sim_anchors",))
            reg_bf_opt = int(reg_res.get("option_sim_anchors", 0))
        except Exception:
            reg_bf_opt = 0

    refresh_and_persist_sim_calibration(mem_p, ledger=ledger)
    return {"inserted_open": ins_open, "inserted_closed": ins_closed, "closed_synced": synced_closed, "regimes_backfilled": reg_bf_opt}
