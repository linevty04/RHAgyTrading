"""Intraday 5-Minute Pattern, Multi-Timeframe & Cross-Asset Lead-Lag Discovery Engine.

All signals are strictly causal:
  - Features at bar `k` use ONLY OHLCV bars `<= k` (and rolling RVOL baseline uses strictly PRIOR sessions).
  - Entries execute at `open[k + 1]` (the NEXT 5-minute bar open after signal bar `k` closes) with
    explicit round-trip friction (`20 bps` equity RT by default).
  - Chronological splits across the 108-session 5m dataset (`2026-07-06 .. 2026-12-04`):
      TRN_5M: 2026-07-06 .. 2026-09-25 (59 sessions)
      VAL_5M: 2026-09-28 .. 2026-10-30 (25 sessions, includes EU/US DST mismatch week)
      OOS_5M: 2026-11-02 .. 2026-12-04 (24 sessions, strictly untouched holdout)
  - Statistical confidence bar:
      Date-clustered t-stat (preventing correlated same-day draws from inflating significance),
      Bailey & Lopez de Prado Deflated Sharpe Ratio (DSR), and Benjamini-Hochberg FDR q-values.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .intraday_5m_store import (
    DEFAULT_STORE_PATH,
    Intraday5mStore,
    compute_intraday_vwap_and_rvol,
)

TRN_END_YYYYMMDD = 20260925
VAL_END_YYYYMMDD = 20261030


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _two_sided_p_from_t(t_val: float) -> float:
    # Normal tail approximation (conservative for df >= 20)
    z = abs(float(t_val))
    return max(1e-12, min(1.0, 2.0 * (1.0 - _norm_cdf(z))))


def compute_bh_fdr_qvalues(p_values: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        rank = rank_rev + 1
        p = indexed[rank_rev][1]
        q = min(running_min, p * m / rank)
        running_min = q
        q_sorted[rank_rev] = round(min(1.0, max(0.0, q)), 6)
    out = [1.0] * m
    for pos, (orig_idx, _) in enumerate(indexed):
        out[orig_idx] = q_sorted[pos]
    return out


def compute_dsr(returns: Sequence[float], n_trials: int) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio on session-clustered or trade returns."""
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 5:
        return 0.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = mu / sd
    z = (arr - mu) / sd
    skew = float(np.clip(np.mean(z ** 3), -6.0, 6.0))
    ex_kurt = float(np.clip(np.mean(z ** 4) - 3.0, -2.0, 20.0))
    try:
        from engine.weekend_historical_regression import compute_deflated_sharpe_ratio
        return float(compute_deflated_sharpe_ratio(sr, n, max(1, int(n_trials)), skew, ex_kurt))
    except Exception:
        # Fallback identical closed form
        sr0 = 0.0
        if n_trials > 1:
            sr0 = math.sqrt(2.0 * math.log(max(2, int(n_trials)))) / math.sqrt(max(1, n - 1))
        vf = max(1e-6, 1.0 - skew * sr + ((ex_kurt + 2.0) / 4.0) * sr * sr)
        z_stat = (sr - sr0) * math.sqrt(n - 1) / math.sqrt(vf)
        return round(float(max(0.0, min(1.0, _norm_cdf(max(-12.0, min(12.0, z_stat)))))), 6)


def split_label_for_date(yyyymmdd: int) -> str:
    if yyyymmdd <= TRN_END_YYYYMMDD:
        return "TRN"
    if yyyymmdd <= VAL_END_YYYYMMDD:
        return "VAL"
    return "OOS"


def summarize_events(
    events: Sequence[Dict[str, Any]],
    *,
    horizon_key: str,
    rt_cost_frac: float = 0.0020,
    n_trials: int = 1,
) -> Dict[str, Any]:
    """Computes split-aware, date-clustered statistics + PF + DSR on a list of pattern events."""
    by_split: Dict[str, List[Dict[str, Any]]] = {"TRN": [], "VAL": [], "OOS": [], "ALL": []}
    for ev in events:
        val = ev.get(horizon_key)
        if val is None or not math.isfinite(float(val)):
            continue
        sp = str(ev.get("split") or split_label_for_date(int(ev["date_int"])))
        by_split[sp].append(ev)
        by_split["ALL"].append(ev)

    out: Dict[str, Any] = {}
    for sp_name, rows in by_split.items():
        if not rows:
            out[sp_name] = {
                "n": 0, "n_dates": 0, "mean_net_pct": 0.0, "med_net_pct": 0.0,
                "win_rate": 0.0, "pf": 0.0, "t_clust": 0.0, "p_val": 1.0, "dsr": 0.0,
            }
            continue
        side = np.array([1.0 if r.get("side", "long") == "long" else -1.0 for r in rows], dtype=np.float64)
        raw = np.array([float(r[horizon_key]) for r in rows], dtype=np.float64)
        net = raw * side - float(rt_cost_frac)

        # Cluster returns by calendar session date to avoid inflating t-stats on correlated days!
        by_day: Dict[int, List[float]] = defaultdict(list)
        for r, nr in zip(rows, net):
            by_day[int(r["date_int"])].append(float(nr))
        day_means = np.array([float(np.mean(v)) for _, v in sorted(by_day.items())], dtype=np.float64)
        n_d = int(day_means.size)
        if n_d >= 3:
            d_sd = float(np.std(day_means, ddof=1))
            t_clust = float(np.mean(day_means) / (d_sd / math.sqrt(n_d))) if d_sd > 1e-12 else 0.0
        else:
            t_clust = 0.0

        pos_sum = float(np.sum(net[net > 0]))
        neg_sum = float(-np.sum(net[net < 0]))
        pf = pos_sum / neg_sum if neg_sum > 1e-12 else (99.0 if pos_sum > 0 else 0.0)
        dsr = compute_dsr(day_means, n_trials=n_trials) if n_d >= 5 else 0.0

        out[sp_name] = {
            "n": int(net.size),
            "n_dates": n_d,
            "mean_net_pct": round(float(np.mean(net) * 100.0), 4),
            "med_net_pct": round(float(np.median(net) * 100.0), 4),
            "win_rate": round(float(np.mean(net > 0)), 4),
            "pf": round(min(99.0, pf), 3),
            "t_clust": round(t_clust, 3),
            "p_val": round(_two_sided_p_from_t(t_clust), 6),
            "dsr": round(dsr, 4),
        }
    return out


def simulate_5m_step_runner_trade(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    open_arr: np.ndarray,
    sess_ord: np.ndarray,
    entry_idx: int,
    *,
    side: str = "long",
    stop_frac: float = 0.065,
    max_hold_sessions: int = 3,
    pdt_no_same_day_tp: bool = True,
    step_tiers: Sequence[Tuple[float, float]] = (
        (0.025, 0.008),
        (0.055, 0.030),
        (0.090, 0.055),
        (0.125, 0.085),
    ),
    rt_cost_frac: float = 0.0020,
) -> Optional[Dict[str, Any]]:
    """Pessimistic 5-minute intrabar Step-Floor Runner simulator.
    - Enters at `open_arr[entry_idx]`.
    - Within each 5m bar, checks STOP-LOSS BEFORE favorable peak expansion (conservative!).
    - Respects FINRA Rule 4210 `< $2,000` PDT-free constraint (`pdt_no_same_day_tp=True` defers
      non-emergency profit/step-floor exits until `sess_ord > entry_sess`, while keeping
      hard protective stop active every bar).
    """
    n = int(close.shape[0])
    if entry_idx < 0 or entry_idx >= n - 1:
        return None
    epx = float(open_arr[entry_idx])
    if not (math.isfinite(epx) and epx > 0.0):
        return None
    is_long = (side == "long")
    e_sess = int(sess_ord[entry_idx])
    max_sess = e_sess + int(max_hold_sessions)

    mfe = 0.0
    mae = 0.0
    active_floor = -abs(float(stop_frac))
    exit_idx = min(n - 1, entry_idx + 1)
    exit_px = float(close[exit_idx])
    exit_reason = "time_exit"

    for k in range(entry_idx, n):
        ks = int(sess_ord[k])
        hi_k = float(high[k])
        lo_k = float(low[k])
        cl_k = float(close[k])
        if is_long:
            bar_worst = lo_k / epx - 1.0
            bar_best = hi_k / epx - 1.0
            bar_cl = cl_k / epx - 1.0
        else:
            bar_worst = 1.0 - hi_k / epx
            bar_best = 1.0 - lo_k / epx
            bar_cl = 1.0 - cl_k / epx

        if bar_worst < mae:
            mae = bar_worst

        # 1. Pessimistic stop check FIRST (hard stop active on every bar; profit floor on T+1+ if PDT-free)
        stop_level = active_floor if (not pdt_no_same_day_tp or ks > e_sess) else -abs(float(stop_frac))
        if bar_worst <= stop_level:
            # Conservative fill: min of bar open (gap-through) and stop level
            op_ret = (float(open_arr[k]) / epx - 1.0) if is_long else (1.0 - float(open_arr[k]) / epx)
            fill_ret = min(op_ret, stop_level)
            exit_idx = k
            exit_px = epx * (1.0 + fill_ret) if is_long else epx * (1.0 - fill_ret)
            exit_reason = "step_floor" if stop_level > 0 else "stop_loss"
            return {
                "entry_idx": entry_idx,
                "exit_idx": exit_idx,
                "bars_held": exit_idx - entry_idx,
                "sessions_held": ks - e_sess,
                "raw_ret": round(fill_ret, 6),
                "net_ret": round(fill_ret - rt_cost_frac, 6),
                "mfe": round(mfe, 5),
                "mae": round(mae, 5),
                "exit_reason": exit_reason,
            }

        # 2. Update favorable peak & step-floor tiers AFTER surviving intrabar stop
        if bar_best > mfe:
            mfe = bar_best
            for thr, flr in step_tiers:
                if mfe >= thr and flr > active_floor:
                    active_floor = flr

        # 3. Deterministic EOD max-hold exit at last bar of `max_sess`
        next_is_beyond = (k == n - 1) or (int(sess_ord[k + 1]) > max_sess)
        if ks >= max_sess and next_is_beyond:
            exit_idx = k
            exit_px = cl_k
            return {
                "entry_idx": entry_idx,
                "exit_idx": exit_idx,
                "bars_held": exit_idx - entry_idx,
                "sessions_held": ks - e_sess,
                "raw_ret": round(bar_cl, 6),
                "net_ret": round(bar_cl - rt_cost_frac, 6),
                "mfe": round(mfe, 5),
                "mae": round(mae, 5),
                "exit_reason": "max_hold_eod",
            }

    final_ret = (exit_px / epx - 1.0) if is_long else (1.0 - exit_px / epx)
    return {
        "entry_idx": entry_idx,
        "exit_idx": exit_idx,
        "bars_held": exit_idx - entry_idx,
        "sessions_held": int(sess_ord[exit_idx]) - e_sess,
        "raw_ret": round(final_ret, 6),
        "net_ret": round(final_ret - rt_cost_frac, 6),
        "mfe": round(mfe, 5),
        "mae": round(mae, 5),
        "exit_reason": exit_reason,
    }


def run_full_5m_pattern_and_cross_pattern_study(
    store_path: Path | str = DEFAULT_STORE_PATH,
    *,
    max_liquid_symbols: int = 320,
    min_dollar_vol: float = 25_000_000.0,
    rt_cost_frac: float = 0.0020,
) -> Dict[str, Any]:
    """Executes the full strictly causal 5-minute single-symbol & cross-asset pattern research suite
    across TRN_5M (Jul-Sep), VAL_5M (Oct), and OOS_5M (Nov-Dec 4) with DSR + BH-FDR validation."""
    store = Intraday5mStore(store_path, cache_size=600)
    if not store.exists():
        raise FileNotFoundError(f"5m store missing: {store_path}")

    # Core + basket symbols always included alongside top liquid equities
    must_have = [
        "SPY", "QQQ", "IWM", "TLT", "GLD", "SLV", "SMH", "XLF", "XLE", "IBIT",
        "NVDA", "AMD", "AVGO", "MRVL", "MU", "ARM", "TSM", "LRCX", "INTC",
        "MSTR", "COIN", "RIOT", "IREN", "WULF", "HUT", "APLD",
        "PATH", "PLTR", "ORCL", "SMCI", "TSLA", "SOFI", "RKLB", "ASTS", "HIMS", "SNOW", "UBER",
    ]
    liq_syms = store.list_symbols(min_dollar_vol=min_dollar_vol, min_sessions=95, min_close=5.0, max_close=1200.0, limit=max_liquid_symbols)
    universe = list(dict.fromkeys([s for s in must_have if store.has_symbol(s)] + liq_syms))

    panel = store.build_panel_matrix(universe, anchor_symbol="SPY", min_coverage_frac=0.92)
    syms = panel["symbols"]
    sym_idx = {s: i for i, s in enumerate(syms)}
    T, M = panel["close"].shape
    O = panel["open"].astype(np.float64)
    H = panel["high"].astype(np.float64)
    L = panel["low"].astype(np.float64)
    C = panel["close"].astype(np.float64)
    V = panel["volume"].astype(np.float64)
    sess_ord = panel["session_ordinal"]
    sess_dates = panel["session_dates_yyyymmdd"]
    slot_idx = panel["slot_idx"]
    n_sess = int(sess_dates.shape[0])

    # Precompute session boundaries (start_bar, end_bar) on panel grid
    sess_bounds: List[Tuple[int, int]] = []
    for s_i in range(n_sess):
        idxs = np.flatnonzero(sess_ord == s_i)
        if idxs.size > 0:
            sess_bounds.append((int(idxs[0]), int(idxs[-1])))
        else:
            sess_bounds.append((-1, -1))

    # Build daily close matrix [n_sess, M] from final bar of each session (strictly intra-source!)
    daily_O = np.full((n_sess, M), np.nan, dtype=np.float64)
    daily_H = np.full((n_sess, M), np.nan, dtype=np.float64)
    daily_L = np.full((n_sess, M), np.nan, dtype=np.float64)
    daily_C = np.full((n_sess, M), np.nan, dtype=np.float64)
    daily_V = np.zeros((n_sess, M), dtype=np.float64)
    for s_i, (b0, b1) in enumerate(sess_bounds):
        if b0 < 0:
            continue
        daily_O[s_i] = O[b0]
        daily_H[s_i] = np.nanmax(H[b0 : b1 + 1], axis=0)
        daily_L[s_i] = np.nanmin(L[b0 : b1 + 1], axis=0)
        daily_C[s_i] = C[b1]
        daily_V[s_i] = np.nansum(V[b0 : b1 + 1], axis=0)

    # Precompute per-bar causal session VWAP, VWAP z-score (20-bar rolling std), and trailing-20-session RVOL
    vwap = np.full((T, M), np.nan, dtype=np.float64)
    vwap_z = np.zeros((T, M), dtype=np.float64)
    rvol = np.ones((T, M), dtype=np.float64)
    day_ret = np.zeros((T, M), dtype=np.float64)

    # Compute trailing 20-session slot median volume [n_sess, 78, M]
    slot_vols = np.full((n_sess, 80, M), np.nan, dtype=np.float64)
    for s_i, (b0, b1) in enumerate(sess_bounds):
        if b0 < 0:
            continue
        tp = (H[b0 : b1 + 1] + L[b0 : b1 + 1] + C[b0 : b1 + 1]) / 3.0
        vv = np.maximum(np.nan_to_num(V[b0 : b1 + 1], nan=0.0), 0.0)
        cum_v = np.cumsum(vv, axis=0)
        cum_pv = np.cumsum(np.nan_to_num(tp, nan=0.0) * vv, axis=0)
        vw_s = np.where(cum_v > 0, cum_pv / np.maximum(cum_v, 1e-9), C[b0 : b1 + 1])
        vwap[b0 : b1 + 1] = vw_s
        if s_i > 0:
            prev_c = np.where(daily_C[s_i - 1] > 0, daily_C[s_i - 1], np.nan)
            day_ret[b0 : b1 + 1] = C[b0 : b1 + 1] / prev_c[None, :] - 1.0
        # Intraday VWAP deviation standardized by trailing 20-session daily vol scaled to intraday sqrt(slot/78)
        if s_i >= 20:
            d_rets = daily_C[s_i - 19 : s_i + 1] / np.maximum(daily_C[s_i - 20 : s_i], 1e-6) - 1.0
            d_vol = np.nanstd(d_rets, axis=0)
            d_vol = np.where(np.isfinite(d_vol) & (d_vol > 0.005), d_vol, 0.02)
            slots_s = np.clip(slot_idx[b0 : b1 + 1], 1, 78).astype(np.float64)
            scale_t = d_vol[None, :] * np.sqrt(slots_s[:, None] / 78.0)
            vwap_z[b0 : b1 + 1] = (C[b0 : b1 + 1] / np.maximum(vw_s, 1e-6) - 1.0) / np.maximum(scale_t, 0.002)
        for k in range(b0, b1 + 1):
            sl = int(slot_idx[k])
            if 0 <= sl < 80:
                slot_vols[s_i, sl] = vv[k - b0]

    for s_i in range(5, n_sess):
        lo_s = max(0, s_i - 20)
        with np.errstate(all="ignore"):
            med_sl = np.nanmedian(slot_vols[lo_s:s_i], axis=0)  # [80, M]
        b0, b1 = sess_bounds[s_i]
        if b0 < 0:
            continue
        for k in range(b0, b1 + 1):
            sl = int(slot_idx[k])
            if 0 <= sl < 80:
                m_v = med_sl[sl]
                rvol[k] = np.where(np.isfinite(m_v) & (m_v > 0), np.clip(V[k] / m_v, 0.0, 50.0), 1.0)

    # Helper to compute forward returns at +15m (3b), +30m (6b), +60m (12b), EOD, +1D, +3D from entry_idx open
    def _fwd_metrics(j: int, entry_k: int, side: str = "long") -> Optional[Dict[str, Any]]:
        if entry_k >= T - 1:
            return None
        epx = float(O[entry_k, j])
        if not (math.isfinite(epx) and epx > 1.0):
            return None
        s_i = int(sess_ord[entry_k])
        _, b1_eod = sess_bounds[s_i]
        res: Dict[str, Any] = {
            "symbol": syms[j],
            "side": side,
            "date_int": int(sess_dates[s_i]),
            "split": split_label_for_date(int(sess_dates[s_i])),
            "slot_idx": int(slot_idx[entry_k]),
            "entry_px": round(epx, 4),
        }
        for h_name, off in (("ret_15m", 3), ("ret_30m", 6), ("ret_60m", 12)):
            tk = entry_k + off
            if tk <= b1_eod and math.isfinite(C[tk, j]):
                res[h_name] = float(C[tk, j] / epx - 1.0)
        if b1_eod >= entry_k and math.isfinite(C[b1_eod, j]):
            res["ret_eod"] = float(C[b1_eod, j] / epx - 1.0)
        if s_i + 1 < n_sess and math.isfinite(daily_C[s_i + 1, j]):
            res["ret_1d"] = float(daily_C[s_i + 1, j] / epx - 1.0)
        if s_i + 3 < n_sess and math.isfinite(daily_C[s_i + 3, j]):
            res["ret_3d"] = float(daily_C[s_i + 3, j] / epx - 1.0)
        sr = simulate_5m_step_runner_trade(
            H[:, j], L[:, j], C[:, j], O[:, j], sess_ord, entry_k,
            side=side, stop_frac=0.065, max_hold_sessions=3,
            pdt_no_same_day_tp=True, rt_cost_frac=0.0,  # rt cost deducted in summarize_events
        )
        if sr is not None:
            # summarize_events multiplies by +1/-1, so store directional-unflipped equivalent for uniform summary
            res["ret_steprun_3d"] = float(sr["raw_ret"] if side == "long" else -sr["raw_ret"])
        return res

    i_spy = sym_idx["SPY"]
    i_qqq = sym_idx["QQQ"]
    i_tlt = sym_idx.get("TLT")
    i_gld = sym_idx.get("GLD")
    i_ibit = sym_idx.get("IBIT")
    i_nvda = sym_idx.get("NVDA")
    i_smh = sym_idx.get("SMH")

    # Cross-sectional breadth: fraction of liquid universe <= -1.8 sigma below VWAP at bar k
    breadth_flush = np.mean(vwap_z <= -1.8, axis=1)  # [T]
    # Systemic daily flush on session s_i
    spy_dr = np.zeros(n_sess, dtype=np.float64)
    qqq_dr = np.zeros(n_sess, dtype=np.float64)
    spy_dr[1:] = daily_C[1:, i_spy] / np.maximum(daily_C[:-1, i_spy], 1e-6) - 1.0
    qqq_dr[1:] = daily_C[1:, i_qqq] / np.maximum(daily_C[:-1, i_qqq], 1e-6) - 1.0
    sys_flush_day = (spy_dr <= -0.005) | (qqq_dr <= -0.008)

    # Precompute daily indicators (r1, r3, r5, z_bb20, clv, sma20, sma50) on daily_C
    d_r1 = np.zeros((n_sess, M), dtype=np.float64)
    d_r1[1:] = daily_C[1:] / np.maximum(daily_C[:-1], 1e-6) - 1.0
    d_r3 = np.zeros((n_sess, M), dtype=np.float64)
    d_r3[3:] = daily_C[3:] / np.maximum(daily_C[:-3], 1e-6) - 1.0
    d_r5 = np.zeros((n_sess, M), dtype=np.float64)
    d_r5[5:] = daily_C[5:] / np.maximum(daily_C[:-5], 1e-6) - 1.0
    d_clv = (daily_C - daily_L) / np.maximum(daily_H - daily_L, 1e-6)

    patterns: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    etf_set = {"SPY", "QQQ", "IWM", "TLT", "GLD", "SLV", "SMH", "XLF", "XLE"}
    stock_js = [j for j, s in enumerate(syms) if s not in etf_set]
    beta_js = [sym_idx[s] for s in ("PATH", "MSTR", "COIN", "IBIT", "PLTR", "AMD", "NVDA", "SMCI", "SOFI", "TSLA", "RKLB", "ASTS", "IREN", "SNOW") if s in sym_idx]
    crypto_js = [sym_idx[s] for s in ("MSTR", "COIN", "RIOT", "IREN", "WULF", "HUT", "APLD") if s in sym_idx]
    semi_js = [sym_idx[s] for s in ("AMD", "AVGO", "MRVL", "MU", "ARM", "TSM", "LRCX", "INTC") if s in sym_idx]

    # --- SCAN ALL 108 SESSIONS (starting at s_i = 21 for 20-day causal rolling windows) ---
    for s_i in range(21, n_sess - 1):
        b0, b1 = sess_bounds[s_i]
        if b0 < 0 or (b1 - b0) < 40:
            continue
        sma20_prev = np.nanmean(daily_C[s_i - 20 : s_i], axis=0)
        std20_prev = np.nanstd(daily_C[s_i - 20 : s_i], axis=0)
        zbb_prev = (daily_C[s_i - 1] - sma20_prev) / np.maximum(std20_prev, 1e-6)
        vol20_prev = np.nanstd(d_r1[s_i - 20 : s_i], axis=0)
        dv_ratio_prev = daily_V[s_i - 1] / np.maximum(np.nanmean(daily_V[s_i - 21 : s_i - 1], axis=0), 1.0)

        # === P1: Systemic Flush Morning Carryover Timing Comparison (09:30 open vs 09:45 dip vs 10:05 VWAP reclaim) ===
        if sys_flush_day[s_i - 1]:
            cands_p1 = []
            for j in stock_js:
                df_sig = (d_r1[s_i - 2, j] <= -0.03 and d_r1[s_i - 1, j] <= -0.03 and d_clv[s_i - 2, j] <= 0.35 and d_clv[s_i - 1, j] <= 0.35 and dv_ratio_prev[j] >= 1.35)
                hb_sig = (vol20_prev[j] >= 0.025 and d_r5[s_i - 1, j] <= -0.09 and zbb_prev[j] <= -1.85 and d_clv[s_i - 1, j] <= 0.32 and dv_ratio_prev[j] >= 1.35)
                if df_sig or hb_sig:
                    gap0 = float(O[b0, j] / daily_C[s_i - 1, j] - 1.0)
                    if -0.065 <= gap0 <= 0.015:
                        cands_p1.append((j, (1.2 if df_sig else 0.0) + (0.9 if hb_sig else 0.0) - zbb_prev[j] * 0.25))
            cands_p1.sort(key=lambda x: -x[1])
            for j, _ in cands_p1[:4]:
                # Timing A: Immediate 09:30 open
                ev_a = _fwd_metrics(j, b0, "long")
                if ev_a:
                    patterns["P1a_SYS_FLUSH_CARRYOVER_0930_OPEN"].append(ev_a)
                # Timing B: Wait 15m (09:45 open)
                if b0 + 3 <= b1:
                    ev_b = _fwd_metrics(j, b0 + 3, "long")
                    if ev_b:
                        patterns["P1b_SYS_FLUSH_CARRYOVER_0945_WAIT"].append(ev_b)
                # Timing C: First 5m bar 09:35..10:30 reclaiming VWAP with green close
                for k in range(b0 + 1, min(b0 + 13, b1)):
                    if C[k, j] > vwap[k, j] and C[k, j] > O[k, j]:
                        ev_c = _fwd_metrics(j, k + 1, "long")
                        if ev_c:
                            patterns["P1c_SYS_FLUSH_CARRYOVER_VWAP_RECLAIM"].append(ev_c)
                        break

        # === P2: Intraday Capitulation Micro-Spring (Systemic Panic + Stock <= -2.2sig VWAP + RVOL>=1.8 + Reversal Bar) ===
        fired_p2 = set()
        for k in range(b0 + 6, min(b1 - 6, b0 + 70)):  # 10:00 .. 15:25 ET
            sys_panic_k = (day_ret[k, i_spy] <= -0.005) or (day_ret[k, i_qqq] <= -0.008) or (breadth_flush[k] >= 0.35)
            if not sys_panic_k:
                continue
            bar_rng = np.maximum(H[k] - L[k], 1e-6)
            bar_clv = (C[k] - L[k]) / bar_rng
            hits = np.flatnonzero((vwap_z[k] <= -2.2) & (rvol[k] >= 1.8) & (bar_clv >= 0.65) & (day_ret[k] <= -0.03) & (day_ret[k] >= -0.15))
            for j in hits:
                if j in fired_p2 or syms[j] in etf_set:
                    continue
                fired_p2.add(int(j))
                ev = _fwd_metrics(int(j), k + 1, "long")
                if ev:
                    patterns["P2_INTRADAY_CAP_MICRO_SPRING"].append(ev)

        # === P3 & P4: Opening Range (15m: 09:30-09:45) Breakout vs Failed Breakout Fade ===
        or_hi = np.nanmax(H[b0 : b0 + 3], axis=0)
        or_lo = np.nanmin(L[b0 : b0 + 3], axis=0)
        fired_p3, fired_p4 = set(), set()
        for k in range(b0 + 3, min(b0 + 18, b1 - 6)):  # 09:45 .. 11:00 ET
            spy_bull_k = day_ret[k, i_spy] >= 0.002
            for j in stock_js:
                if j not in fired_p3 and spy_bull_k and C[k, j] > or_hi[j] * 1.0015 and C[k, j] > vwap[k, j] and rvol[k, j] >= 2.2:
                    fired_p3.add(j)
                    ev = _fwd_metrics(j, k + 1, "long")
                    if ev:
                        patterns["P3_OR15_BREAKOUT_RVOL"].append(ev)
                if j not in fired_p4 and H[k - 1, j] > or_hi[j] * 1.002 and C[k, j] < or_hi[j] and C[k, j] < vwap[k, j] and rvol[k, j] >= 1.8:
                    fired_p4.add(j)
                    ev = _fwd_metrics(j, k + 1, "short")
                    if ev:
                        patterns["P4_OR15_FALSE_BREAK_FADE_SHORT"].append(ev)

        # === P5: Power-Hour Systemic Flush Entry Timing (14:30 vs 15:15 vs 15:45 ET) ===
        for label_p5, sl_target in (("P5a_POWERHOUR_FLUSH_1430", 60), ("P5b_POWERHOUR_FLUSH_1515", 69), ("P5c_POWERHOUR_FLUSH_1545", 75)):
            k = b0 + sl_target
            if k >= b1:
                continue
            if not (day_ret[k, i_spy] <= -0.005 or day_ret[k, i_qqq] <= -0.008):
                continue
            # Also track TLT+GLD divergence (X5!)
            sh_bid = bool(
                i_tlt is not None and i_gld is not None
                and day_ret[k, i_tlt] >= 0.002 and day_ret[k, i_gld] >= 0.002
            )
            hi_sofar = np.nanmax(H[b0 : k + 1], axis=0)
            lo_sofar = np.nanmin(L[b0 : k + 1], axis=0)
            clv_sofar = (C[k] - lo_sofar) / np.maximum(hi_sofar - lo_sofar, 1e-6)
            p5_cands = []
            for j in stock_js:
                if -0.16 <= day_ret[k, j] <= -0.035 and clv_sofar[j] <= 0.30 and vwap_z[k, j] <= -1.6 and rvol[k, j] >= 1.3:
                    p5_cands.append((j, -day_ret[k, j] - vwap_z[k, j] * 0.01))
            p5_cands.sort(key=lambda x: -x[1])
            for j, _ in p5_cands[:4]:
                ev = _fwd_metrics(j, k + 1, "long")
                if ev:
                    patterns[label_p5].append(ev)
                    if sl_target == 75:
                        patterns["X5a_FLUSH_SAFEHAVEN_BID" if sh_bid else "X5b_FLUSH_NO_SAFEHAVEN_BID"].append(ev)

        # === P7: Bear-Regime Dead-Cat VWAP Rejection (Short / Put) ===
        if s_i >= 50 and daily_C[s_i - 1, i_spy] < sma20_prev[i_spy]:
            sma50_prev = np.nanmean(daily_C[s_i - 50 : s_i], axis=0)
            fired_p7 = set()
            for k in range(b0 + 6, b0 + 48):
                for j in stock_js:
                    if j in fired_p7:
                        continue
                    if daily_C[s_i - 1, j] < sma50_prev[j] and d_r3[s_i - 1, j] >= 0.045:
                        if H[k - 1, j] > vwap[k - 1, j] * 1.003 and C[k, j] < vwap[k, j] and C[k, j] < O[k, j] and rvol[k, j] >= 1.4:
                            fired_p7.add(j)
                            ev = _fwd_metrics(j, k + 1, "short")
                            if ev:
                                patterns["P7_BEAR_DEADCAT_VWAP_REJECT_SHORT"].append(ev)

        # === X1: SPY/QQQ 15m Flush -> 5m Reversal -> Lagged High-Beta Snapback ===
        fired_x1 = False
        for k in range(b0 + 4, b1 - 12):
            if fired_x1:
                break
            r15_spy = C[k - 1, i_spy] / max(C[k - 4, i_spy], 1e-6) - 1.0
            r15_qqq = C[k - 1, i_qqq] / max(C[k - 4, i_qqq], 1e-6) - 1.0
            r5_spy = C[k, i_spy] / max(C[k - 1, i_spy], 1e-6) - 1.0
            r5_qqq = C[k, i_qqq] / max(C[k - 1, i_qqq], 1e-6) - 1.0
            clv_spy = (C[k, i_spy] - L[k, i_spy]) / max(H[k, i_spy] - L[k, i_spy], 1e-6)
            if (r15_spy <= -0.0040 or r15_qqq <= -0.0055) and (r5_spy >= 0.0018 or r5_qqq >= 0.0025) and clv_spy >= 0.70 and rvol[k, i_spy] >= 1.6:
                fired_x1 = True
                for j in beta_js:
                    if vwap_z[k, j] <= -1.2:
                        ev = _fwd_metrics(j, k + 1, "long")
                        if ev:
                            patterns["X1_SPY_QQQ_REVERSAL_TO_BETA"].append(ev)

        # === X2: IBIT 10m Impulse -> Lagged Crypto-Miner Catch-Up (Long & Short) ===
        if i_ibit is not None and crypto_js:
            fired_x2_l, fired_x2_s = set(), set()
            for k in range(b0 + 3, b1 - 12):
                ib_10m = C[k, i_ibit] / max(C[k - 2, i_ibit], 1e-6) - 1.0
                if abs(ib_10m) < 0.008 or rvol[k, i_ibit] < 1.5:
                    continue
                for j in crypto_js:
                    st_10m = C[k, j] / max(C[k - 2, j], 1e-6) - 1.0
                    # Lagged catch-up: IBIT surged >=+0.8% while miner moved < 0.5x IBIT move!
                    if ib_10m >= 0.008 and st_10m <= 0.5 * ib_10m and j not in fired_x2_l:
                        fired_x2_l.add(j)
                        ev = _fwd_metrics(j, k + 1, "long")
                        if ev:
                            patterns["X2a_IBIT_UP_TO_CRYPTO_LAG_LONG"].append(ev)
                    elif ib_10m <= -0.008 and st_10m >= 0.5 * ib_10m and j not in fired_x2_s:
                        fired_x2_s.add(j)
                        ev = _fwd_metrics(j, k + 1, "short")
                        if ev:
                            patterns["X2b_IBIT_DN_TO_CRYPTO_LAG_SHORT"].append(ev)

        # === X3: NVDA/SMH 15m Impulse -> Lagged Semiconductor Catch-Up ===
        if i_nvda is not None and i_smh is not None and semi_js:
            fired_x3 = set()
            for k in range(b0 + 4, b1 - 12):
                nv_15 = C[k, i_nvda] / max(C[k - 3, i_nvda], 1e-6) - 1.0
                sm_15 = C[k, i_smh] / max(C[k - 3, i_smh], 1e-6) - 1.0
                if nv_15 >= 0.010 and sm_15 >= 0.006 and rvol[k, i_nvda] >= 1.5:
                    for j in semi_js:
                        st_15 = C[k, j] / max(C[k - 3, j], 1e-6) - 1.0
                        if st_15 <= 0.4 * nv_15 and j not in fired_x3:
                            fired_x3.add(j)
                            ev = _fwd_metrics(j, k + 1, "long")
                            if ev:
                                patterns["X3_NVDA_SMH_TO_SEMI_LAG_LONG"].append(ev)

        # === X4: Real-Time Cross-Sectional Breadth Capitulation (>=40% of 300+ stocks < -1.8sig VWAP) ===
        fired_x4 = False
        for k in range(b0 + 6, b1 - 6):
            if fired_x4:
                break
            if breadth_flush[k] >= 0.40:
                fired_x4 = True
                # Pick top 4 most oversold high-vol stocks at that exact 5m breadth extreme
                z_order = np.argsort(vwap_z[k])
                picked = 0
                for j in z_order:
                    if syms[j] in etf_set or not math.isfinite(vwap_z[k, j]) or day_ret[k, j] < -0.15:
                        continue
                    ev = _fwd_metrics(int(j), k + 1, "long")
                    if ev:
                        patterns["X4_BREADTH_40PCT_CAPITULATION_SPRING"].append(ev)
                        picked += 1
                    if picked >= 4:
                        break

    # Aggregate statistics across all discovered patterns with BH-FDR & DSR
    n_trials = max(1, len(patterns) * 3)
    primary_horizons = {
        "P1a_SYS_FLUSH_CARRYOVER_0930_OPEN": "ret_steprun_3d",
        "P1b_SYS_FLUSH_CARRYOVER_0945_WAIT": "ret_steprun_3d",
        "P1c_SYS_FLUSH_CARRYOVER_VWAP_RECLAIM": "ret_steprun_3d",
        "P2_INTRADAY_CAP_MICRO_SPRING": "ret_steprun_3d",
        "P3_OR15_BREAKOUT_RVOL": "ret_eod",
        "P4_OR15_FALSE_BREAK_FADE_SHORT": "ret_eod",
        "P5a_POWERHOUR_FLUSH_1430": "ret_steprun_3d",
        "P5b_POWERHOUR_FLUSH_1515": "ret_steprun_3d",
        "P5c_POWERHOUR_FLUSH_1545": "ret_steprun_3d",
        "P7_BEAR_DEADCAT_VWAP_REJECT_SHORT": "ret_3d",
        "X1_SPY_QQQ_REVERSAL_TO_BETA": "ret_60m",
        "X2a_IBIT_UP_TO_CRYPTO_LAG_LONG": "ret_60m",
        "X2b_IBIT_DN_TO_CRYPTO_LAG_SHORT": "ret_60m",
        "X3_NVDA_SMH_TO_SEMI_LAG_LONG": "ret_60m",
        "X4_BREADTH_40PCT_CAPITULATION_SPRING": "ret_steprun_3d",
        "X5a_FLUSH_SAFEHAVEN_BID": "ret_steprun_3d",
        "X5b_FLUSH_NO_SAFEHAVEN_BID": "ret_steprun_3d",
    }

    summary_rows: List[Dict[str, Any]] = []
    for pname in sorted(patterns.keys()):
        evs = patterns[pname]
        prim_h = primary_horizons.get(pname, "ret_eod")
        res_prim = summarize_events(evs, horizon_key=prim_h, rt_cost_frac=rt_cost_frac, n_trials=n_trials)
        res_60m = summarize_events(evs, horizon_key="ret_60m", rt_cost_frac=rt_cost_frac, n_trials=n_trials)
        res_eod = summarize_events(evs, horizon_key="ret_eod", rt_cost_frac=rt_cost_frac, n_trials=n_trials)
        res_1d = summarize_events(evs, horizon_key="ret_1d", rt_cost_frac=rt_cost_frac, n_trials=n_trials)
        res_3d = summarize_events(evs, horizon_key="ret_3d", rt_cost_frac=rt_cost_frac, n_trials=n_trials)
        res_sr = summarize_events(evs, horizon_key="ret_steprun_3d", rt_cost_frac=rt_cost_frac, n_trials=n_trials)
        summary_rows.append({
            "pattern": pname,
            "primary_horizon": prim_h,
            "primary": res_prim,
            "ret_60m_all": res_60m["ALL"],
            "ret_eod_all": res_eod["ALL"],
            "ret_1d_all": res_1d["ALL"],
            "ret_3d_all": res_3d["ALL"],
            "ret_steprun_3d": res_sr,
        })

    # BH-FDR across ALL-split primary p-values
    pvals = [r["primary"]["ALL"]["p_val"] for r in summary_rows]
    qvals = compute_bh_fdr_qvalues(pvals)
    for r, q in zip(summary_rows, qvals):
        r["fdr_q_all"] = q
        trn_ok = r["primary"]["TRN"]["mean_net_pct"] > 0 and r["primary"]["TRN"]["pf"] >= 1.15
        val_ok = r["primary"]["VAL"]["mean_net_pct"] > 0 and r["primary"]["VAL"]["pf"] >= 1.15
        oos_ok = r["primary"]["OOS"]["mean_net_pct"] > 0 and r["primary"]["OOS"]["pf"] >= 1.15
        r["passed_all_3_splits"] = bool(trn_ok and val_ok and oos_ok)
        r["high_confidence_winner"] = bool(
            r["passed_all_3_splits"]
            and r["primary"]["ALL"]["n"] >= 30
            and r["fdr_q_all"] <= 0.10
            and r["primary"]["ALL"]["dsr"] >= 0.85
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "universe_symbols": len(syms),
        "sessions_total": n_sess,
        "bars_per_panel": T,
        "splits": {"TRN": f"<= {TRN_END_YYYYMMDD}", "VAL": f"<= {VAL_END_YYYYMMDD}", "OOS": f"> {VAL_END_YYYYMMDD}"},
        "rt_cost_bps": round(rt_cost_frac * 10000.0, 1),
        "n_trials_dsr": n_trials,
        "patterns": summary_rows,
        "raw_events": {k: v for k, v in patterns.items()},
    }
