"""
Operation Fast and Hard — Strictly Causal Pattern & Candlestick Shape Autonomy Engine.
======================================================================================
Empirical triple-split chronological regression (2025-01-02 -> 2026-12-04, 450+ liquid equities,
20 bps RT equity / 4.5-5% option spread, strictly PDT-free T+1..T+3 holds) discovered a 10-sigma
structural regime law separating profitable pattern shapes from idiosyncratic traps:

1. SYSTEMIC MARKET-FLUSH CAPITULATION SPRING (`CAP_SPRING`: `DOUBLE_FLUSH`, `HB_SPRING`, `CLEAN_SPRING`):
   - Triggered ONLY during a verified Systemic Market Flush (`SPY <= -0.5%` OR `QQQ <= -0.8%`).
   - Eliminates idiosyncratic single-stock implosions (which lost -1.40% OOS when `SPY > -0.5%`).
   - Triple-split full-bankroll ($1,182.29 start, $0 floor, 2 slots, 3D Step-Floor Runner):
       TRN: +141.1% (MDD -7.8%, PF 3.22)
       VAL: +46.7%  (MDD -6.1%, PF 4.28)
       OOS: +17.6%  (MDD -7.6%, PF 2.14, identical ex-Nov20!)
       23-Month Continuous: $1,182.29 -> $4,766 (+303.1%, MDD -7.8%).
   - Exact-BSM ITM/ATM 21-30 DTE Calls on Systemic Flush:
       S14 Double-Flush 30DTE: TRN +6.8% (PF 1.46) | VAL +9.5% (PF 1.64) | OOS +19.8% (PF 2.52).

2. CALM-REGIME BULLISH ENGULFING REVERSAL (`BULL_ENGULF`):
   - True bullish engulfing candlestick after >=4% 5-day pullback (`O <= prev_C`, `C > prev_O`,
     `CLV >= 0.72`, `vol_ratio >= 1.25`).
   - Combined `A1 + BULL_ENGULF` (85% 1-slot calm sleeve):
       TRN: +145.0% (PF 2.30) | VAL: +32.0% (PF 2.27) | OOS: +22.0% (PF 2.89, identical ex-Nov20!).

3. BEAR-REGIME DEAD-CAT BOUNCE PUT (`BEAR_DEADCAT_PUT` — Options Overlay ONLY):
   - Strictly gated on `SPY < SMA20`, `C < SMA50`, `r20 <= -5%`, `r3 >= +5.5%`, `RSI(2) >= 82`.
   - VAL +1.89% (PF 1.92), OOS +4.46% (PF 4.39, Open[T+1]->C3 +3.50%).

Zero look-ahead bias: all indicators use strictly causal completed daily bars up to `T` plus
optional real-time synthetic current-day bar built solely from live observed Robinhood quotes.
"""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import logging
import math
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import zoneinfo

LOG = logging.getLogger("trading_control.pattern_shape")
_NY_TZ = zoneinfo.ZoneInfo("America/New_York")
_BAR_CACHE: Dict[Tuple[Any, ...], Dict[str, List[Tuple[str, float, float, float, float, float]]]] = {}
_BAR_CACHE_MAX_ENTRIES = 6


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or isinstance(val, bool):
            return default
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def compute_rsi(closes: Sequence[float], period: int = 2) -> float:
    """Wilder-smoothed RSI at the final bar of `closes` (strictly causal)."""
    n = len(closes)
    if n <= period:
        return 50.0
    diffs = [float(closes[i]) - float(closes[i - 1]) for i in range(1, n)]
    gains = [max(0.0, d) for d in diffs]
    losses = [max(0.0, -d) for d in diffs]
    avg_g = sum(gains[:period]) / float(period)
    avg_l = sum(losses[:period]) / float(period)
    for i in range(period, len(diffs)):
        avg_g = (avg_g * (period - 1) + gains[i]) / float(period)
        avg_l = (avg_l * (period - 1) + losses[i]) / float(period)
    if avg_l <= 1e-12:
        return 100.0 if avg_g > 1e-12 else 50.0
    rs = avg_g / avg_l
    return round(100.0 - (100.0 / (1.0 + rs)), 4)


def _extract_live_bar(
    quote: Mapping[str, Any],
    last_hist_date: str,
    last_hist_close: float,
    today_et_str: str,
) -> Optional[Tuple[str, float, float, float, float, float]]:
    """Synthesizes a causal current-day OHLCV bar from a fresh live Robinhood quote."""
    if not isinstance(quote, Mapping):
        return None
    bid = _safe_float(quote.get("bid") or quote.get("bid_price"), 0.0)
    ask = _safe_float(quote.get("ask") or quote.get("ask_price"), 0.0)
    last_px = _safe_float(
        quote.get("last")
        or quote.get("last_non_reg_trade_price")
        or quote.get("last_trade_price"),
        0.0,
    )
    if bid > 0.0 and ask >= bid:
        c_live = 0.5 * (bid + ask)
    elif last_px > 0.0:
        c_live = last_px
    else:
        return None
    if c_live <= 0.0:
        return None
    prev_c = _safe_float(
        quote.get("previous_close")
        or quote.get("adjusted_previous_close")
        or last_hist_close,
        last_hist_close,
    )
    o_live = _safe_float(quote.get("open") or quote.get("open_price"), 0.0)
    if o_live <= 0.0:
        o_live = prev_c if prev_c > 0.0 else c_live
    h_live = _safe_float(quote.get("high") or quote.get("high_price"), max(o_live, c_live))
    l_live = _safe_float(quote.get("low") or quote.get("low_price"), min(o_live, c_live))
    h_live = max(h_live, o_live, c_live)
    l_live = min(l_live, o_live, c_live) if l_live > 0.0 else min(o_live, c_live)
    v_live = _safe_float(quote.get("volume"), 0.0)
    if today_et_str <= last_hist_date:
        # Update today's bar in-place rather than duplicating it
        return (last_hist_date, o_live, h_live, l_live, c_live, v_live)
    return (today_et_str, o_live, h_live, l_live, c_live, v_live)


def _merge_bars_with_live(
    bars: List[Tuple[str, float, float, float, float, float]],
    quote: Optional[Mapping[str, Any]],
    today_et_str: str,
    use_live_bar: bool,
    avg_v20_fallback: Optional[float] = None,
    hist_last_date: str = "",
) -> Tuple[List[Tuple[str, float, float, float, float, float]], bool]:
    """Returns `(merged_bars, has_observed_volume_on_final_bar)`."""
    if not bars:
        return [], True
    out = list(bars)
    if not use_live_bar or not isinstance(quote, Mapping):
        return out, True
    last_dt, last_o, last_h, last_l, last_c, last_v = out[-1]
    lb = _extract_live_bar(quote, last_dt, last_c, today_et_str)
    if lb is None:
        return out, True
    dt_l, o_l, h_l, l_l, c_l, v_l = lb
    has_obs_vol = bool(v_l > 0.0)
    if not has_obs_vol:
        v_l = float(avg_v20_fallback or last_v or 0.0)
    if dt_l == last_dt:
        out[-1] = (
            dt_l,
            last_o if last_o > 0 else o_l,
            max(last_h, h_l),
            min(last_l, l_l) if last_l > 0 else l_l,
            c_l,
            max(last_v, v_l),
        )
        return out, bool(has_obs_vol or last_v > 0.0)
    # If discovery.db missed the immediately prior session bar for this ticker, bridge it cleanly
    # using the broker's official previous_close so intraday r1 is exact instead of a multi-day return.
    prev_c_q = _safe_float(quote.get("previous_close") or quote.get("adjusted_previous_close"), 0.0)
    if hist_last_date and last_dt < hist_last_date < dt_l and prev_c_q > 0.0:
        bridge_v = float(avg_v20_fallback or last_v or 0.0)
        out.append((hist_last_date, prev_c_q, prev_c_q, prev_c_q, prev_c_q, bridge_v))
    out.append((dt_l, o_l, h_l, l_l, c_l, v_l))
    return out, has_obs_vol


def compute_market_flush_context(
    spy_bars: Sequence[Tuple[str, float, float, float, float, float]],
    qqq_bars: Sequence[Tuple[str, float, float, float, float, float]],
    *,
    spy_quote: Optional[Mapping[str, Any]] = None,
    qqq_quote: Optional[Mapping[str, Any]] = None,
    today_et_str: str = "",
    use_live_bar: bool = False,
    spy_mod_flush_thr: float = -0.005,
    qqq_mod_flush_thr: float = -0.008,
    spy_deep_flush_thr: float = -0.010,
    qqq_deep_flush_thr: float = -0.013,
) -> Dict[str, Any]:
    """Computes strictly causal systemic market flush & trend regime from SPY and QQQ."""

    def _calc_index(
        raw_bars: Sequence[Tuple[str, float, float, float, float, float]],
        live_q: Optional[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        if len(raw_bars) < 25:
            return {
                "ready": False,
                "last_date": "",
                "r1": 0.0,
                "prev_r1": 0.0,
                "r3": 0.0,
                "close": 0.0,
                "sma20": 0.0,
                "sma50": 0.0,
                "below_sma20": False,
                "below_sma50": False,
                "live_r1": None,
            }
        # Completed daily bars only (for carryover yesterday check)
        hist_c = [float(b[4]) for b in raw_bars]
        hist_r1 = (hist_c[-1] / hist_c[-2] - 1.0) if hist_c[-2] > 0 else 0.0

        eff, _ = _merge_bars_with_live(list(raw_bars), live_q, today_et_str, use_live_bar)
        cs = [float(b[4]) for b in eff]
        c_now = cs[-1]
        c_prev = cs[-2] if len(cs) >= 2 else c_now
        c_3 = cs[-4] if len(cs) >= 4 else cs[0]
        r1 = (c_now / c_prev - 1.0) if c_prev > 0 else 0.0
        r3 = (c_now / c_3 - 1.0) if c_3 > 0 else 0.0
        sma20 = sum(cs[-20:]) / min(20, len(cs))
        sma50 = sum(cs[-50:]) / min(50, len(cs))
        live_r1 = None
        if isinstance(live_q, Mapping):
            lb_bid = _safe_float(live_q.get("bid") or live_q.get("bid_price"), 0.0)
            lb_ask = _safe_float(live_q.get("ask") or live_q.get("ask_price"), 0.0)
            lb_last = _safe_float(
                live_q.get("last")
                or live_q.get("last_non_reg_trade_price")
                or live_q.get("last_trade_price"),
                0.0,
            )
            lb_px = 0.5 * (lb_bid + lb_ask) if (lb_bid > 0 and lb_ask >= lb_bid) else lb_last
            lb_pc = _safe_float(live_q.get("previous_close") or live_q.get("adjusted_previous_close"), hist_c[-1])
            if lb_px > 0 and lb_pc > 0:
                live_r1 = round(lb_px / lb_pc - 1.0, 6)
        return {
            "ready": True,
            "last_date": str(eff[-1][0]),
            "hist_last_date": str(raw_bars[-1][0]),
            "r1": round(r1, 6),
            "hist_r1": round(hist_r1, 6),
            "r3": round(r3, 6),
            "close": round(c_now, 4),
            "sma20": round(sma20, 4),
            "sma50": round(sma50, 4),
            "below_sma20": bool(c_now < sma20),
            "below_sma50": bool(c_now < sma50),
            "live_r1": live_r1,
        }

    spy = _calc_index(spy_bars, spy_quote)
    qqq = _calc_index(qqq_bars, qqq_quote)

    # Current-bar flush (live intraday/late-day when use_live_bar=True, else latest completed daily bar)
    spy_r1 = float(spy["r1"])
    qqq_r1 = float(qqq["r1"])
    is_mod_flush = bool(
        (spy["ready"] and spy_r1 <= spy_mod_flush_thr)
        or (qqq["ready"] and qqq_r1 <= qqq_mod_flush_thr)
    )
    is_deep_flush = bool(
        (spy["ready"] and spy_r1 <= spy_deep_flush_thr)
        or (qqq["ready"] and qqq_r1 <= qqq_deep_flush_thr)
    )

    # Completed prior-session flush (e.g., Friday Dec 4 close -> Monday Dec 7 morning carryover!)
    hist_spy_r1 = float(spy.get("hist_r1", 0.0))
    hist_qqq_r1 = float(qqq.get("hist_r1", 0.0))
    prev_session_mod_flush = bool(
        (spy["ready"] and hist_spy_r1 <= spy_mod_flush_thr)
        or (qqq["ready"] and hist_qqq_r1 <= qqq_mod_flush_thr)
    )
    prev_session_deep_flush = bool(
        (spy["ready"] and hist_spy_r1 <= spy_deep_flush_thr)
        or (qqq["ready"] and hist_qqq_r1 <= qqq_deep_flush_thr)
    )

    return {
        "spy_ready": spy["ready"],
        "qqq_ready": qqq["ready"],
        "spy_r1": spy_r1,
        "qqq_r1": qqq_r1,
        "hist_spy_r1": hist_spy_r1,
        "hist_qqq_r1": hist_qqq_r1,
        "spy_below_sma20": bool(spy["below_sma20"]),
        "spy_below_sma50": bool(spy["below_sma50"]),
        "is_moderate_flush": is_mod_flush,
        "is_deep_flush": is_deep_flush,
        "prev_session_moderate_flush": prev_session_mod_flush,
        "prev_session_deep_flush": prev_session_deep_flush,
        "as_of_date": spy.get("last_date") or qqq.get("last_date") or today_et_str,
        "hist_last_date": spy.get("hist_last_date") or qqq.get("hist_last_date") or "",
        "use_live_bar": bool(use_live_bar),
    }


def evaluate_symbol_pattern_shapes(
    symbol: str,
    bars: Sequence[Tuple[str, float, float, float, float, float]],
    market_ctx: Mapping[str, Any],
    *,
    min_price: float = 5.0,
    max_price: float = 500.0,
    min_dollar_volume: float = 20_000_000.0,
    min_vol20: float = 0.012,
    use_prev_flush_gate: bool = False,
    has_observed_volume: bool = True,
    require_above_sma200: bool = False,
) -> Optional[Dict[str, Any]]:
    """Evaluates all OOS-certified pattern/candlestick shapes for a single symbol at the final bar."""
    n = len(bars)
    if n < 125:
        return None
    O = [float(b[1]) for b in bars]
    H = [float(b[2]) for b in bars]
    L = [float(b[3]) for b in bars]
    C = [float(b[4]) for b in bars]
    V = [float(b[5]) for b in bars]

    c_now = C[-1]
    if c_now < min_price or c_now > max_price:
        return None
    if C[-2] <= 0 or C[-3] <= 0 or C[-6] <= 0 or C[-21] <= 0 or C[-61] <= 0:
        return None

    avg_v20 = sum(V[-21:-1]) / 20.0
    if avg_v20 <= 0.0:
        return None
    dollar_vol = avg_v20 * c_now
    if dollar_vol < min_dollar_volume:
        return None
    vr = V[-1] / avg_v20

    ret_win = [C[k] / C[k - 1] - 1.0 for k in range(n - 20, n)]
    mean_ret = sum(ret_win) / len(ret_win)
    vol20 = math.sqrt(sum((r - mean_ret) ** 2 for r in ret_win) / len(ret_win))
    if vol20 < min_vol20:
        return None

    r1 = C[-1] / C[-2] - 1.0
    r1_prev = C[-2] / C[-3] - 1.0
    r3 = C[-1] / C[-4] - 1.0
    r5 = C[-1] / C[-6] - 1.0
    r5_prev = C[-2] / C[-6] - 1.0
    r20 = C[-1] / C[-21] - 1.0
    r60 = C[-1] / C[-61] - 1.0

    sma20 = sum(C[-20:]) / 20.0
    sma50 = sum(C[-50:]) / 50.0
    sma120 = sum(C[-120:]) / 120.0
    std20 = math.sqrt(sum((x - sma20) ** 2 for x in C[-20:]) / 20.0)
    z_bb = (c_now - sma20) / max(std20, 1e-6)

    rng_now = max(H[-1] - L[-1], 1e-6)
    rng_prev = max(H[-2] - L[-2], 1e-6)
    clv_now = (C[-1] - L[-1]) / rng_now
    clv_prev = (C[-2] - L[-2]) / rng_prev
    body_now = C[-1] - O[-1]
    body_prev = C[-2] - O[-2]
    rsi2 = compute_rsi(C[-20:], period=2)

    is_flush_active = bool(
        market_ctx.get("prev_session_moderate_flush")
        if use_prev_flush_gate
        else market_ctx.get("is_moderate_flush")
    )
    is_deep_flush = bool(
        market_ctx.get("prev_session_deep_flush")
        if use_prev_flush_gate
        else market_ctx.get("is_deep_flush")
    )
    spy_bear = bool(market_ctx.get("spy_below_sma20"))

    # --- 1. CAPITULATION SPRING SHAPES (STRICTLY GATED BY SYSTEMIC MARKET FLUSH!) ---
    # When live quote feed omits cumulative volume (`has_observed_volume=False`), tighten price extension
    # requirements instead of silently rejecting genuine systemic flush signals.
    vr_ok_14 = (vr >= 1.40) if has_observed_volume else (r1 <= -0.038)
    vr_ok_15 = (vr >= 1.50) if has_observed_volume else (r1 <= -0.042 and z_bb <= -2.05)
    vr_ok_125 = (vr >= 1.25) if has_observed_volume else (r1 >= 0.025)
    s14_double_flush = (
        (r1_prev <= -0.03)
        and (r1 <= -0.03)
        and (clv_prev <= 0.35)
        and (clv_now <= 0.35)
        and vr_ok_14
        and (r1 >= -0.16)
    )
    s09_hb_spring = (
        (vol20 >= 0.025)
        and (r5 <= -0.09)
        and (z_bb <= -1.90)
        and (clv_now <= 0.30)
        and vr_ok_14
        and (r1 >= -0.16)
    )
    s03_clean_spring = (
        (r60 > -0.25)
        and (-0.16 <= r1 <= -0.035)
        and (z_bb <= -2.0)
        and (clv_now <= 0.30)
        and vr_ok_15
    )

    if (s14_double_flush or s09_hb_spring or s03_clean_spring) and is_flush_active:
        if require_above_sma200:
            sma_long_ref = (sum(C[-200:]) / 200.0) if n >= 200 else sma120
            if c_now <= sma_long_ref:
                return None
        confluence = int(s14_double_flush) + int(s09_hb_spring) + int(s03_clean_spring)
        health = 0.80 if c_now > sma120 else (0.35 if r60 > -0.15 else -0.50)
        score = (
            (1.20 if s14_double_flush else 0.0)
            + (1.00 if s09_hb_spring else 0.0)
            + (0.80 if s03_clean_spring else 0.0)
            + 0.40 * (confluence - 1)
            + min(1.0, abs(z_bb) * 0.35)
            + min(0.60, max(0.0, vr - 1.0) * 0.25)
            + health
            + min(0.60, vol20 * 12.0)
        )
        kind = "DOUBLE_FLUSH" if s14_double_flush else ("HB_SPRING" if s09_hb_spring else "CLEAN_SPRING")
        return {
            "symbol": str(symbol).upper(),
            "family": "CAP_SPRING",
            "pattern_kind": kind,
            "side": "long",
            "score": round(score, 4),
            "confluence": confluence,
            "is_deep_flush": is_deep_flush,
            "is_carryover": bool(use_prev_flush_gate),
            "bar_date": str(bars[-1][0]),
            "spot": round(c_now, 4),
            "vol20": round(vol20, 5),
            "r1": round(r1, 5),
            "r3": round(r3, 5),
            "r5": round(r5, 5),
            "r20": round(r20, 5),
            "r60": round(r60, 5),
            "z_bb": round(z_bb, 4),
            "vol_ratio": round(vr, 4),
            "clv": round(clv_now, 4),
            "rsi2": round(rsi2, 2),
            "above_sma120": bool(c_now > sma120),
            "dollar_volume": round(dollar_vol, 2),
            "recommended_stop_frac": 0.075,
            "recommended_max_hold_days": 3,
            "expected_net_return": 0.032 if s14_double_flush else 0.024,
        }

    # --- 2. CALM-REGIME BULLISH ENGULFING REVERSAL (LONG EQUITY / CALL) ---
    s06_bull_engulf = (
        (body_prev < 0.0)
        and (body_now > 0.0)
        and (O[-1] <= C[-2] * 1.002)
        and (C[-1] > O[-2])
        and (r5_prev <= -0.04)
        and (clv_now >= 0.72)
        and vr_ok_125
    )
    if s06_bull_engulf:
        score = (
            1.15
            + min(0.60, max(0.0, vr - 1.0) * 0.25)
            + (0.45 if c_now > sma120 else 0.0)
            + min(0.40, vol20 * 8.0)
        )
        return {
            "symbol": str(symbol).upper(),
            "family": "BULL_ENGULF",
            "pattern_kind": "BULL_ENGULF",
            "side": "long",
            "score": round(score, 4),
            "confluence": 1,
            "is_deep_flush": False,
            "is_carryover": bool(use_prev_flush_gate),
            "bar_date": str(bars[-1][0]),
            "spot": round(c_now, 4),
            "vol20": round(vol20, 5),
            "r1": round(r1, 5),
            "r3": round(r3, 5),
            "r5": round(r5, 5),
            "r20": round(r20, 5),
            "r60": round(r60, 5),
            "z_bb": round(z_bb, 4),
            "vol_ratio": round(vr, 4),
            "clv": round(clv_now, 4),
            "rsi2": round(rsi2, 2),
            "above_sma120": bool(c_now > sma120),
            "dollar_volume": round(dollar_vol, 2),
            "recommended_stop_frac": 0.055,
            "recommended_max_hold_days": 3,
            "expected_net_return": 0.015,
        }

    # --- 3. BEAR-REGIME DEAD-CAT BOUNCE PUT (OPTIONS OVERLAY ONLY!) ---
    if spy_bear and (c_now < sma50) and (r20 <= -0.05) and (r3 >= 0.055) and (rsi2 >= 82.0):
        put_score = (
            1.40
            + min(0.80, r3 * 6.0)
            + max(0.0, (rsi2 - 80.0) / 25.0)
            + min(0.50, abs(r20) * 2.0)
        )
        return {
            "symbol": str(symbol).upper(),
            "family": "BEAR_PUT",
            "pattern_kind": "BEAR_DEADCAT_PUT",
            "side": "put",
            "score": round(put_score, 4),
            "confluence": 1,
            "is_deep_flush": is_deep_flush,
            "is_carryover": bool(use_prev_flush_gate),
            "bar_date": str(bars[-1][0]),
            "spot": round(c_now, 4),
            "vol20": round(vol20, 5),
            "r1": round(r1, 5),
            "r3": round(r3, 5),
            "r5": round(r5, 5),
            "r20": round(r20, 5),
            "r60": round(r60, 5),
            "z_bb": round(z_bb, 4),
            "vol_ratio": round(vr, 4),
            "clv": round(clv_now, 4),
            "rsi2": round(rsi2, 2),
            "above_sma120": bool(c_now > sma120),
            "dollar_volume": round(dollar_vol, 2),
            "recommended_stop_frac": 0.06,
            "recommended_max_hold_days": 3,
            "expected_net_return": 0.025,
        }

    return None


def evaluate_osint_pattern_modifier(
    disc_db_path: Path | str,
    symbol: str,
    side: str,
    *,
    as_of_date: str = "",
    lookback_days: int = 5,
) -> Dict[str, Any]:
    """OOS-validated Dual-Clock OSINT modifier for pattern/shape signals:
    - Hard SEC Dilution / Negative 8-K Veto (`sec_424B5`, `sec_S-3`, `sec_8-K` with dir < -0.05):
      5-minute event study proved `-2.43%` (PF 2.08, t=+2.75) to `-4.78%` (PF 2.47, t=+2.17) 3D post-filing
      bleed -> vetoes long mean-reversion (`hard_sec_dilution_veto=True`) and boosts `BEAR_DEADCAT_PUT`.
    - Positive High-Signal OSINT Confluence (`sec_form4_cluster`, `federal_award_match`, `sec_8-K` POS,
      `llm_earnings` POS, `analyst` POS): boosts oversold long springs (`R2_MICRO_SPRING` + OSINT boosted
      equity PF from `3.56 -> 9.83` and 28DTE Call return from `+4.6% -> +12.4%`).
    """
    out: Dict[str, Any] = {
        "hard_sec_dilution_veto": False,
        "hard_negative_earnings_veto": False,
        "score_delta": 0.0,
        "osint_tags": [],
    }
    db_p = Path(disc_db_path)
    sym_u = str(symbol or "").strip().upper()
    if not sym_u or not db_p.is_file():
        return out
    try:
        ref_d = datetime.fromisoformat(as_of_date[:10]).date() if as_of_date else datetime.now(_NY_TZ).date()
        lo_d = (ref_d - timedelta(days=max(1, int(lookback_days)))).isoformat()
        hi_d = ref_d.isoformat()
        with closing(sqlite3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True, timeout=5.0)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='catalysts'").fetchone():
                return out
            rows = conn.execute(
                """
                SELECT kind, direction, score
                FROM catalysts
                WHERE symbol = ?
                  AND substr(observed_at, 1, 10) BETWEEN ? AND ?
                  AND kind IN (
                      'sec_424B5', 'sec_S-3', 'sec_8-K', 'sec_form4_cluster',
                      'federal_award_match', 'llm_earnings', 'analyst'
                  )
                """,
                (sym_u, lo_d, hi_d),
            ).fetchall()
    except Exception:
        return out

    has_sec_neg = False
    has_neg_earnings = False
    has_form4 = False
    has_pos_cat = False
    tags: List[str] = []
    for kind_r, dir_r, _sc_r in rows:
        k = str(kind_r or "")
        df = _safe_float(dir_r, 0.0)
        if k in ("sec_424B5", "sec_S-3") or (k == "sec_8-K" and df < -0.05):
            has_sec_neg = True
            if k not in tags:
                tags.append(f"neg:{k}")
        elif k == "llm_earnings" and df <= -0.50:
            has_neg_earnings = True
            if "neg:llm_earnings" not in tags:
                tags.append("neg:llm_earnings")
        elif k == "sec_form4_cluster" and df > 0.0:
            has_form4 = True
            if "pos:sec_form4_cluster" not in tags:
                tags.append("pos:sec_form4_cluster")
        elif (k == "federal_award_match" and df > 0.0) or (k in ("sec_8-K", "llm_earnings", "analyst") and df >= 0.25):
            has_pos_cat = True
            if f"pos:{k}" not in tags:
                tags.append(f"pos:{k}")

    side_l = str(side or "long").lower()
    if side_l == "long":
        if has_sec_neg or has_neg_earnings:
            out["hard_sec_dilution_veto"] = has_sec_neg
            out["hard_negative_earnings_veto"] = has_neg_earnings
            out["score_delta"] = -1.50
        else:
            boost = (0.35 if has_form4 else 0.0) + (0.20 if has_pos_cat else 0.0)
            out["score_delta"] = round(min(0.45, boost), 4)
    elif side_l == "short":
        if has_sec_neg or has_neg_earnings:
            out["score_delta"] = 0.30
    out["osint_tags"] = tags
    return out


def compute_pattern_shape_option_overlay(
    signal: Optional[Mapping[str, Any]],
    option_type: str,
) -> Dict[str, Any]:
    """Maps a causal pattern/shape signal to bounded drift/conviction adjustments for option pricing."""
    otype = str(option_type or "").strip().lower()
    if not isinstance(signal, Mapping) or otype not in ("call", "put"):
        return {
            "aligned": False,
            "pattern_kind": "",
            "pattern_family": "",
            "pattern_score": 0.0,
            "mu_boost": 0.0,
            "allow_countertrend_override": False,
            "conviction_mult": 1.0,
        }
    fam = str(signal.get("family") or "").upper()
    kind = str(signal.get("pattern_kind") or "").upper()
    score = _safe_float(signal.get("score"), 0.0)
    is_deep = bool(signal.get("is_deep_flush"))
    if otype == "call" and fam == "CAP_SPRING":
        # Empirically verified rubber-band spring drift (OOS +15%..+20% 3D option edge)
        base_mu = 0.24 if kind == "DOUBLE_FLUSH" else (0.20 if kind == "HB_SPRING" else 0.16)
        if is_deep:
            base_mu += 0.04
        mu_boost = round(min(0.28, base_mu + min(0.04, max(0.0, score - 2.0) * 0.02)), 5)
        return {
            "aligned": True,
            "pattern_kind": kind,
            "pattern_family": fam,
            "pattern_score": round(score, 4),
            "mu_boost": mu_boost,
            "allow_countertrend_override": True,
            "conviction_mult": round(min(1.45, 1.15 + max(0.0, score - 2.0) * 0.10), 4),
        }
    if otype == "call" and fam == "BULL_ENGULF":
        mu_boost = round(min(0.16, 0.10 + max(0.0, score - 1.2) * 0.04), 5)
        return {
            "aligned": True,
            "pattern_kind": kind,
            "pattern_family": fam,
            "pattern_score": round(score, 4),
            "mu_boost": mu_boost,
            "allow_countertrend_override": False,
            "conviction_mult": 1.15,
        }
    if otype == "put" and fam == "BEAR_PUT":
        mu_boost = round(-min(0.22, 0.14 + max(0.0, score - 1.5) * 0.05), 5)
        return {
            "aligned": True,
            "pattern_kind": kind,
            "pattern_family": fam,
            "pattern_score": round(score, 4),
            "mu_boost": mu_boost,
            "allow_countertrend_override": True,
            "conviction_mult": round(min(1.35, 1.12 + max(0.0, score - 1.5) * 0.08), 4),
        }
    return {
        "aligned": False,
        "pattern_kind": kind,
        "pattern_family": fam,
        "pattern_score": round(score, 4),
        "mu_boost": 0.0,
        "allow_countertrend_override": False,
        "conviction_mult": 1.0,
    }


def _load_pattern_shape_bars_cached(
    db_p: Path,
    *,
    symbols: Optional[Iterable[str]] = None,
    cfg: Optional[Mapping[str, Any]] = None,
    min_dol_vol: float = 20_000_000.0,
    max_liquid_symbols: int = 450,
    lookback_bars: int = 160,
) -> Dict[str, List[Tuple[str, float, float, float, float, float]]]:
    """Shared mtime/size-keyed bar loader for `scan_pattern_shape_signals` and `select_live_flush_probe_symbols`."""
    if not db_p.is_file():
        return {}
    cfg_d = dict(cfg or {})
    st_db = db_p.stat()
    sym_key = (
        tuple(sorted({str(s).strip().upper() for s in symbols if str(s).strip()} | {"SPY", "QQQ"}))
        if symbols is not None
        else None
    )
    cfg_syms_key = (
        tuple(sorted(str(s).strip().upper() for s in (cfg_d.get("symbols") or ()) if s)),
        tuple(sorted(str(s).strip().upper() for s in (cfg_d.get("options_core_universe") or ()) if s)),
    )
    cache_key = (
        str(db_p.resolve()),
        int(st_db.st_mtime_ns),
        int(st_db.st_size),
        sym_key,
        cfg_syms_key if sym_key is None else (),
        round(float(min_dol_vol), 2),
        int(max_liquid_symbols),
        int(lookback_bars),
    )
    cached_bars = _BAR_CACHE.get(cache_key)
    if cached_bars is not None:
        return cached_bars

    with closing(sqlite3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True, timeout=15.0)) as conn:
        conn.execute("PRAGMA busy_timeout=15000;")
        cur = conn.cursor()
        if not cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='bars'").fetchone():
            return {}
        target_syms: List[str]
        if sym_key is not None:
            target_syms = list(sym_key)
        else:
            recent_rows = cur.execute(
                """
                SELECT symbol FROM bars
                WHERE as_of >= date('now', '-220 day') AND close >= 5.0 AND volume > 0
                GROUP BY symbol
                HAVING COUNT(*) >= 120 AND AVG(close * volume) >= ?
                ORDER BY AVG(close * volume) DESC
                LIMIT ?
                """,
                (float(min_dol_vol), int(max_liquid_symbols)),
            ).fetchall()
            seed_set = {str(r[0]).strip().upper() for r in recent_rows if r and r[0]}
            for s_k in ("symbols", "options_core_universe"):
                for s_v in (cfg_d.get(s_k) or ()):
                    if s_v:
                        seed_set.add(str(s_v).strip().upper())
            seed_set |= {"SPY", "QQQ"}
            target_syms = sorted(seed_set)
        if not target_syms:
            return {}
        by_sym: Dict[str, List[Tuple[str, float, float, float, float, float]]] = {}
        chunk_sz = 400
        for off in range(0, len(target_syms), chunk_sz):
            chunk = target_syms[off: off + chunk_sz]
            ph = ",".join("?" for _ in chunk)
            q_rows = cur.execute(
                f"""
                SELECT symbol, substr(as_of, 1, 10), open, high, low, close, volume
                FROM bars
                WHERE symbol IN ({ph})
                  AND as_of >= date('now', '-270 day')
                  AND open > 0 AND high > 0 AND low > 0 AND close > 0
                ORDER BY symbol, as_of ASC
                """,
                chunk,
            ).fetchall()
            for sym_r, dt_r, o_r, h_r, l_r, c_r, v_r in q_rows:
                su = str(sym_r).upper()
                by_sym.setdefault(su, []).append(
                    (str(dt_r), float(o_r), float(h_r), float(l_r), float(c_r), float(v_r or 0.0))
                )
    for su in list(by_sym.keys()):
        if len(by_sym[su]) > lookback_bars:
            by_sym[su] = by_sym[su][-lookback_bars:]
    if len(_BAR_CACHE) >= _BAR_CACHE_MAX_ENTRIES:
        _BAR_CACHE.clear()
    _BAR_CACHE[cache_key] = by_sym
    return by_sym


_HIGH_BETA_LIQUID_PROBE_CORE = frozenset({
    "MSTR", "COIN", "PATH", "AMD", "TSLA", "SOXX", "AVGO", "MU",
    "ARM", "TSM", "SNOW", "NET", "SHOP", "CRWD", "PANW", "META", "GOOG",
})


def select_live_flush_probe_symbols(
    disc_db_path: Path | str,
    *,
    existing_quotes: Optional[Iterable[str]] = None,
    exclude_symbols: Optional[Iterable[str]] = None,
    config: Optional[Mapping[str, Any]] = None,
    max_probe: int = 20,
    lookback_bars: int = 160,
    max_liquid_symbols: int = 450,
) -> List[str]:
    """Selects up to `max_probe` (default 20 = 1 batched Robinhood quote call) unquoted liquid equities
    closest to triggering `CAP_SPRING` / `BULL_ENGULF` / `ORACLE_BULL_BREAKOUT` during live-bar windows."""
    db_p = Path(disc_db_path)
    if not db_p.is_file() or max_probe <= 0:
        return []
    cfg = dict(config or {})
    min_dol_vol = _safe_float(cfg.get("pattern_shape_min_dollar_volume"), 20_000_000.0)
    try:
        by_sym = _load_pattern_shape_bars_cached(
            db_p,
            cfg=cfg,
            min_dol_vol=min_dol_vol,
            max_liquid_symbols=max_liquid_symbols,
            lookback_bars=lookback_bars,
        )
    except Exception as exc:
        LOG.debug("select_live_flush_probe_symbols DB load failed: %s", exc)
        return []
    if not by_sym:
        return []

    skip_set = {"SPY", "QQQ"}
    for s in (existing_quotes or ()):
        if s:
            skip_set.add(str(s).strip().upper())
    for s in (exclude_symbols or ()):
        if s:
            skip_set.add(str(s).strip().upper())

    spy_b = by_sym.get("SPY") or by_sym.get("QQQ") or []
    hist_last_dt_obj: Optional[date] = None
    if spy_b:
        try:
            hist_last_dt_obj = date.fromisoformat(str(spy_b[-1][0])[:10])
        except ValueError:
            hist_last_dt_obj = None

    # Pull latest pending Clairvoyant Oracle symbols so top Oracle calls/equities stay live-quoted too
    oracle_conv_map: Dict[str, float] = {}
    ora_p = db_p.parent / "clairvoyant_oracle.sqlite"
    if ora_p.is_file():
        try:
            with closing(sqlite3.connect(f"file:{ora_p.as_posix()}?mode=ro", uri=True, timeout=2.0)) as oconn:
                for osym, oconv in oconn.execute(
                    """
                    SELECT symbol, MAX(oracle_conviction)
                    FROM oracle_live_matches
                    WHERE outcome_status = 'pending'
                      AND as_of_date = (
                          SELECT MAX(as_of_date) FROM oracle_live_matches WHERE outcome_status = 'pending'
                      )
                      AND oracle_conviction >= 1.2
                    GROUP BY symbol
                    """
                ).fetchall():
                    if osym:
                        oracle_conv_map[str(osym).strip().upper()] = float(oconv or 0.0)
        except Exception:
            oracle_conv_map = {}

    scored: List[Tuple[float, str]] = []
    for sym_u, raw_b in by_sym.items():
        if sym_u in skip_set or len(raw_b) < 125:
            continue
        if hist_last_dt_obj is not None:
            try:
                if (hist_last_dt_obj - date.fromisoformat(str(raw_b[-1][0])[:10])).days > 5:
                    continue
            except ValueError:
                continue
        c_now = float(raw_b[-1][4])
        c_prev = float(raw_b[-2][4])
        c_6 = float(raw_b[-6][4])
        if not (5.0 <= c_now <= 500.0) or c_prev <= 0.0 or c_6 <= 0.0:
            continue
        avg_v20 = sum(float(b[5]) for b in raw_b[-21:-1]) / 20.0
        dol_vol = avg_v20 * c_now
        if dol_vol < min_dol_vol:
            continue
        closes20 = [float(b[4]) for b in raw_b[-20:]]
        rets20 = [float(raw_b[k][4]) / max(float(raw_b[k - 1][4]), 1e-6) - 1.0 for k in range(len(raw_b) - 20, len(raw_b))]
        mr = sum(rets20) / len(rets20)
        vol20 = math.sqrt(sum((x - mr) ** 2 for x in rets20) / len(rets20))
        if vol20 < 0.018:
            continue
        sma20 = sum(closes20) / 20.0
        std20 = math.sqrt(sum((x - sma20) ** 2 for x in closes20) / 20.0)
        z_bb = (c_now - sma20) / max(std20, 1e-6)
        r1 = c_now / c_prev - 1.0
        r5 = c_now / c_6 - 1.0
        rng = max(float(raw_b[-1][2]) - float(raw_b[-1][3]), 1e-6)
        clv = (c_now - float(raw_b[-1][3])) / rng

        pri = 0.0
        if z_bb <= -0.75:
            pri += min(2.0, abs(z_bb) * 0.90)
        if r5 <= -0.05:
            pri += min(1.8, abs(r5) * 10.0)
        if r1 <= -0.025 and clv <= 0.40:
            pri += 1.10
        if vol20 >= 0.025 and dol_vol >= 100_000_000.0:
            pri += 0.45
        if sym_u in _HIGH_BETA_LIQUID_PROBE_CORE:
            pri += 0.45
        oconv = oracle_conv_map.get(sym_u, 0.0)
        if oconv >= 1.2:
            pri += 0.50 + min(0.50, (oconv - 1.2) * 0.35)
        if pri >= 0.45:
            scored.append((round(pri, 5), sym_u))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return [sym for _, sym in scored[: int(max_probe)]]


def scan_pattern_shape_signals(
    disc_db_path: Path | str,
    *,
    symbols: Optional[Iterable[str]] = None,
    live_quotes: Optional[Mapping[str, Mapping[str, Any]]] = None,
    now_et: Optional[datetime] = None,
    config: Optional[Mapping[str, Any]] = None,
    lookback_bars: int = 160,
    max_liquid_symbols: int = 450,
) -> Dict[str, Any]:
    """
    Scans `discovery.db:bars` + optional fresh live quotes for strictly causal Operation Fast & Hard
    pattern/shape signals (`CAP_SPRING`, `BULL_ENGULF`, `BEAR_DEADCAT_PUT`).

    Window semantics:
      - Late-day / after-hours (`>= 14:15 ET` through `19:55 ET`): synthesizes today's live bar from
        `live_quotes` and evaluates live systemic flush & candlestick reversals directly on Day T!
      - Morning carryover (`09:30–11:30 ET`): evaluates yesterday's completed bar (`T-1`) for
        unfilled systemic flush / engulfing signals (e.g., Monday morning after Friday's flush),
        strictly gating `CAP_SPRING` carryover so we NEVER chase an already-snapped-back open!
      - Midday (`11:30–14:15 ET`): evaluates live intraday flush if `SPY/QQQ` are already deeply
        red (`is_deep_flush`) so options & equities stay responsive during mid-session panics.
    """
    db_p = Path(disc_db_path)
    cfg = dict(config or {})
    if now_et is None:
        now_et = datetime.now(_NY_TZ)
    elif now_et.tzinfo is None:
        now_et = now_et.replace(tzinfo=_NY_TZ)
    else:
        now_et = now_et.astimezone(_NY_TZ)
    today_et_str = now_et.date().isoformat()
    et_mins = now_et.hour * 60 + now_et.minute

    spy_mod_thr = _safe_float(cfg.get("pattern_shape_spy_flush_threshold"), -0.005)
    qqq_mod_thr = _safe_float(cfg.get("pattern_shape_qqq_flush_threshold"), -0.008)
    spy_deep_thr = _safe_float(cfg.get("pattern_shape_spy_deep_flush_threshold"), -0.010)
    qqq_deep_thr = _safe_float(cfg.get("pattern_shape_qqq_deep_flush_threshold"), -0.013)
    min_dol_vol = _safe_float(cfg.get("pattern_shape_min_dollar_volume"), 20_000_000.0)
    allow_engulf = bool(cfg.get("pattern_shape_calm_engulf_enabled", True))
    late_start_min = int(cfg.get("pattern_shape_live_bar_start_et_minutes", 14 * 60 + 15))
    carryover_end_min = int(cfg.get("pattern_shape_carryover_end_et_minutes", 11 * 60 + 30))
    allow_midday_panic = bool(cfg.get("pattern_shape_allow_midday_panic_override", True))
    req_above_sma200 = bool(cfg.get("pattern_shape_require_above_sma200", False))
    eff_lookback = max(int(lookback_bars), 220) if req_above_sma200 else int(lookback_bars)

    empty_res: Dict[str, Any] = {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "today_et": today_et_str,
        "market_context": {
            "spy_ready": False,
            "qqq_ready": False,
            "is_moderate_flush": False,
            "is_deep_flush": False,
            "prev_session_moderate_flush": False,
            "prev_session_deep_flush": False,
        },
        "equity_candidates": [],
        "option_signals_by_symbol": {},
        "total_scanned": 0,
    }
    if not db_p.is_file():
        return empty_res

    quotes_u = {
        str(k).strip().upper(): v
        for k, v in (live_quotes or {}).items()
        if isinstance(v, Mapping)
    }

    try:
        by_sym = _load_pattern_shape_bars_cached(
            db_p,
            symbols=symbols,
            cfg=cfg,
            min_dol_vol=min_dol_vol,
            max_liquid_symbols=max_liquid_symbols,
            lookback_bars=eff_lookback,
        )
        if not by_sym:
            return empty_res
    except Exception as exc:
        LOG.warning("pattern_shape_engine DB read failed: %s", exc)
        return empty_res

    spy_bars = by_sym.get("SPY") or []
    qqq_bars = by_sym.get("QQQ") or []

    # Decide live-bar vs morning-carryover mode strictly on NYSE trading weekdays!
    # Never synthesize a phantom flat bar on weekends, NYSE holidays, or overnight after 20:00 ET.
    _is_nyse_trading_day = now_et.weekday() < 5
    if _is_nyse_trading_day:
        try:
            from .calendar import is_nyse_holiday as _ps_is_holiday
            if _ps_is_holiday(now_et.date()):
                _is_nyse_trading_day = False
        except Exception:
            pass
    use_live_bar = bool(_is_nyse_trading_day and quotes_u and late_start_min <= et_mins <= 20 * 60)
    in_carryover_window = bool(_is_nyse_trading_day and (9 * 60 + 30) <= et_mins <= carryover_end_min)
    # Midday panic override (disabled in OMNI-APEX live config because 5m proof showed 6/6 assets bleed 11:30->15:50 ET)
    if allow_midday_panic and _is_nyse_trading_day and not use_live_bar and quotes_u and (9 * 60 + 40) <= et_mins < late_start_min:
        probe_ctx = compute_market_flush_context(
            spy_bars,
            qqq_bars,
            spy_quote=quotes_u.get("SPY"),
            qqq_quote=quotes_u.get("QQQ"),
            today_et_str=today_et_str,
            use_live_bar=True,
            spy_mod_flush_thr=spy_mod_thr,
            qqq_mod_flush_thr=qqq_mod_thr,
            spy_deep_flush_thr=spy_deep_thr,
            qqq_deep_flush_thr=qqq_deep_thr,
        )
        if probe_ctx.get("is_deep_flush"):
            use_live_bar = True

    market_ctx = compute_market_flush_context(
        spy_bars,
        qqq_bars,
        spy_quote=quotes_u.get("SPY"),
        qqq_quote=quotes_u.get("QQQ"),
        today_et_str=today_et_str,
        use_live_bar=use_live_bar,
        spy_mod_flush_thr=spy_mod_thr,
        qqq_mod_flush_thr=qqq_mod_thr,
        spy_deep_flush_thr=spy_deep_thr,
        qqq_deep_flush_thr=qqq_deep_thr,
    )

    # Also support off-hours / weekend preview scan cleanly when quotes_u is empty (uses completed latest daily bars!)
    use_prev_gate = bool(in_carryover_window and not use_live_bar)

    # Preload top active Clairvoyant Oracle directional convictions once per scan for all-weather BULL_BREAKOUT matching
    oracle_db_p = db_p.parent / "clairvoyant_oracle.sqlite"
    oracle_live_map: Dict[str, Dict[str, Any]] = {}
    if oracle_db_p.is_file():
        try:
            with closing(sqlite3.connect(f"file:{oracle_db_p.as_posix()}?mode=ro", uri=True, timeout=3.0)) as _oconn:
                _orows = _oconn.execute(
                    """
                    SELECT symbol, side, MAX(oracle_conviction), MAX(expected_3d_pct)
                    FROM oracle_live_matches
                    WHERE outcome_status = 'pending'
                      AND as_of_date = (
                          SELECT MAX(as_of_date) FROM oracle_live_matches WHERE outcome_status = 'pending'
                      )
                      AND oracle_conviction >= 2.5
                    GROUP BY symbol, side
                    """
                ).fetchall()
            for _os, _oside, _oconv, _oe3 in _orows:
                _osu = str(_os or "").strip().upper()
                _ocf = float(_oconv or 0.0)
                if _osu and (_osu not in oracle_live_map or _ocf > float(oracle_live_map[_osu]["conviction"])):
                    oracle_live_map[_osu] = {
                        "side": str(_oside or "long").strip().lower(),
                        "conviction": _ocf,
                        "expected_3d_pct": float(_oe3 or 0.0),
                    }
        except Exception:
            oracle_live_map = {}

    eq_cands: List[Dict[str, Any]] = []
    opt_map: Dict[str, Dict[str, Any]] = {}
    scanned = 0
    hist_last_date = str(market_ctx.get("hist_last_date") or "")
    hist_last_dt_obj: Optional[date] = None
    if len(hist_last_date) >= 10:
        try:
            hist_last_dt_obj = date.fromisoformat(hist_last_date[:10])
        except ValueError:
            hist_last_dt_obj = None

    for sym_u, raw_b in by_sym.items():
        if len(raw_b) < 125:
            continue
        raw_last_d = str(raw_b[-1][0])[:10]
        # Bar-freshness integrity gate: never score multi-day stale bars (e.g. a 3-day-old Monday flush)
        # as if they occurred during today's live session!
        if hist_last_dt_obj is not None and len(raw_last_d) == 10:
            try:
                raw_dt_obj = date.fromisoformat(raw_last_d)
                lag_days = (hist_last_dt_obj - raw_dt_obj).days
                if lag_days > 5:
                    continue
                if not use_live_bar and raw_last_d < hist_last_date:
                    continue
            except ValueError:
                pass
        scanned += 1
        avg_v20_hint = sum(b[5] for b in raw_b[-21:-1]) / 20.0 if len(raw_b) >= 21 else None
        eff_b, has_obs_v = _merge_bars_with_live(
            raw_b,
            quotes_u.get(sym_u),
            today_et_str,
            use_live_bar=use_live_bar,
            avg_v20_fallback=avg_v20_hint,
            hist_last_date=hist_last_date,
        )
        # In live-bar mode on a new trading session, require the symbol to actually have today's live bar
        # so unquoted stale historical bars never mix with today's live SPY/QQQ flush context.
        if use_live_bar and hist_last_date and today_et_str > hist_last_date:
            if str(eff_b[-1][0])[:10] != today_et_str:
                continue
        sig = evaluate_symbol_pattern_shapes(
            sym_u,
            eff_b,
            market_ctx,
            min_dollar_volume=min_dol_vol,
            use_prev_flush_gate=use_prev_gate,
            has_observed_volume=has_obs_v,
            require_above_sma200=req_above_sma200,
        )
        # All-Weather Bull/Recovery Oracle Breakout Continuation (Dec 9, 2026):
        # On calm/green/recovery sessions without a systemic flush, capture non-exhausted
        # bullish continuation breakouts backed by top Clairvoyant Oracle conviction (>= 2.85).
        if (
            sig is None
            and allow_engulf
            and (not market_ctx.get("is_moderate_flush"))
            and (sym_u in oracle_live_map)
            and oracle_live_map[sym_u]["side"] == "long"
            and float(oracle_live_map[sym_u]["conviction"]) >= 2.85
            and len(eff_b) >= 125
        ):
            _O_b = [float(b[1]) for b in eff_b]
            _H_b = [float(b[2]) for b in eff_b]
            _L_b = [float(b[3]) for b in eff_b]
            _C_b = [float(b[4]) for b in eff_b]
            _V_b = [float(b[5]) for b in eff_b]
            _c_now = _C_b[-1]
            _avg_v20 = sum(_V_b[-21:-1]) / 20.0
            _dol_v = _avg_v20 * _c_now
            if 5.0 <= _c_now <= 500.0 and _C_b[-2] > 0 and _avg_v20 > 0 and _dol_v >= min_dol_vol:
                _r1 = _C_b[-1] / _C_b[-2] - 1.0
                _r3 = (_C_b[-1] / _C_b[-4] - 1.0) if _C_b[-4] > 0 else 0.0
                _r5 = (_C_b[-1] / _C_b[-6] - 1.0) if _C_b[-6] > 0 else 0.0
                _r20 = (_C_b[-1] / _C_b[-21] - 1.0) if _C_b[-21] > 0 else 0.0
                _r60 = (_C_b[-1] / _C_b[-61] - 1.0) if _C_b[-61] > 0 else 0.0
                _sma20 = sum(_C_b[-20:]) / 20.0
                _sma120 = sum(_C_b[-120:]) / 120.0
                _rng = max(_H_b[-1] - _L_b[-1], 1e-6)
                _clv = (_C_b[-1] - _L_b[-1]) / _rng
                _vr = _V_b[-1] / _avg_v20
                _ret_w = [_C_b[k] / _C_b[k - 1] - 1.0 for k in range(len(_C_b) - 20, len(_C_b))]
                _mr = sum(_ret_w) / len(_ret_w)
                _vol20 = math.sqrt(sum((x - _mr) ** 2 for x in _ret_w) / len(_ret_w))
                _rsi2 = compute_rsi(_C_b[-20:], period=2)
                _vr_ok = (_vr >= 1.15) if has_obs_v else (_r1 >= 0.020)
                if (
                    _vol20 >= 0.018
                    and 0.012 <= _r1 <= 0.065
                    and _clv >= 0.65
                    and _c_now >= _sma20 * 0.96
                    and _rsi2 < 92.0
                    and _vr_ok
                ):
                    _oc = float(oracle_live_map[sym_u]["conviction"])
                    _brk_score = (
                        1.10
                        + min(0.85, max(0.0, (_oc - 2.5) * 0.65))
                        + min(0.45, max(0.0, _vr - 1.0) * 0.20)
                        + (0.35 if _c_now > _sma120 else 0.0)
                        + min(0.35, _vol20 * 6.0)
                    )
                    sig = {
                        "symbol": sym_u,
                        "family": "BULL_BREAKOUT",
                        "pattern_kind": "ORACLE_BULL_BREAKOUT",
                        "side": "long",
                        "score": round(_brk_score, 4),
                        "confluence": 2,
                        "is_deep_flush": False,
                        "is_carryover": bool(use_prev_gate),
                        "bar_date": str(eff_b[-1][0]),
                        "spot": round(_c_now, 4),
                        "vol20": round(_vol20, 5),
                        "r1": round(_r1, 5),
                        "r3": round(_r3, 5),
                        "r5": round(_r5, 5),
                        "r20": round(_r20, 5),
                        "r60": round(_r60, 5),
                        "z_bb": 0.0,
                        "vol_ratio": round(_vr, 4),
                        "clv": round(_clv, 4),
                        "rsi2": round(_rsi2, 2),
                        "above_sma120": bool(_c_now > _sma120),
                        "dollar_volume": round(_dol_v, 2),
                        "recommended_stop_frac": 0.055,
                        "recommended_max_hold_days": 3,
                        "expected_net_return": 0.022,
                    }
        if sig is None:
            continue
        # Morning carryover anti-chase guard: if yesterday flashed CAP_SPRING/BULL_ENGULF/BULL_BREAKOUT,
        # require live_mid to NOT have already gapped away above close[T-1]!
        if use_prev_gate and sym_u in quotes_u:
            q_live = quotes_u[sym_u]
            q_bid = _safe_float(q_live.get("bid") or q_live.get("bid_price"), 0.0)
            q_ask = _safe_float(q_live.get("ask") or q_live.get("ask_price"), 0.0)
            q_mid = 0.5 * (q_bid + q_ask) if (q_bid > 0 and q_ask >= q_bid) else _safe_float(q_live.get("last_trade_price"), 0.0)
            ref_c = float(sig["spot"])
            if q_mid > 0.0 and ref_c > 0.0:
                gap_ratio = q_mid / ref_c - 1.0
                if sig["family"] == "CAP_SPRING" and (gap_ratio > 0.015 or gap_ratio < -0.065):
                    continue
                if sig["family"] in ("BULL_ENGULF", "BULL_BREAKOUT") and (gap_ratio > 0.022 or gap_ratio < -0.045):
                    continue
                sig["live_gap_from_signal_close"] = round(gap_ratio, 5)
        osint_mod = evaluate_osint_pattern_modifier(
            db_p,
            sym_u,
            sig["side"],
            as_of_date=today_et_str,
            lookback_days=5,
        )
        sig["osint_modifier"] = osint_mod
        if (osint_mod.get("hard_sec_dilution_veto") or osint_mod.get("hard_negative_earnings_veto")) and sig["side"] == "long":
            # Skip fresh SEC dilution / negative-8-K / post-earnings crash traps (e.g. PATH -1.00 earnings dump)
            continue
        if abs(float(osint_mod.get("score_delta") or 0.0)) > 0.0:
            sig["score"] = round(float(sig["score"]) + float(osint_mod["score_delta"]), 4)
        if oracle_db_p.is_file():
            try:
                from .clairvoyant_oracle import get_live_oracle_modifier
                ora_mod = get_live_oracle_modifier(sym_u, sig["side"], oracle_db_path=oracle_db_p)
                sig["oracle_modifier"] = ora_mod
                if abs(float(ora_mod.get("score_delta") or 0.0)) > 0.0:
                    sig["score"] = round(float(sig["score"]) + float(ora_mod["score_delta"]), 4)
            except Exception:
                pass
        opt_map[sym_u] = sig
        if sig["side"] == "long":
            if sig["family"] == "CAP_SPRING":
                eq_cands.append(sig)
            elif sig["family"] in ("BULL_ENGULF", "BULL_BREAKOUT") and allow_engulf and not market_ctx.get("is_moderate_flush"):
                eq_cands.append(sig)

    # Prioritize CAP_SPRING over BULL_ENGULF, then highest composite quality-elasticity score
    eq_cands.sort(
        key=lambda x: (
            1 if x["family"] == "CAP_SPRING" else 0,
            float(x["score"]),
            float(x["dollar_volume"]),
        ),
        reverse=True,
    )

    return {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "today_et": today_et_str,
        "market_context": market_ctx,
        "equity_candidates": eq_cands,
        "option_signals_by_symbol": opt_map,
        "total_scanned": scanned,
    }
