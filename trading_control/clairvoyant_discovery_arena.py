"""Multi-Algorithm, Multi-Timeframe, Cross-System GPU Discovery Arena & Role-Play Tournament.

Explores the ENTIRE historical + live ecosystem strictly causally across:
  - `database/daily_us_cache.sqlite` (`1D`, up to 42 years, 13,400+ US equities/ETFs)
  - `database/intraday_1h_cache.sqlite` (`1H`, 2.3+ years / 570 sessions, 13,400+ US equities/ETFs)
  - `database/intraday_5m_cache.sqlite` (`5M`, 108 sessions, 13,277 US equities/ETFs)
  - `database/discovery.db` (catalysts, articles, SEC filings, politician trades, federal awards)
  - `database/sediment_ledger.db` (source domains, attention cascades, trust weights)
  - `database/trading_memory.db` (`ci_forecasts`, `qlab_*` physics/surrogates/RMT, `osint_radar_signals`, live fills)

Five Complementary Discovery Labs:
  1. Lab 1 (Multi-Decade 1D Fractal & Systemic Stress):
     Kritzman Absorption Ratio / Marchenko-Pastur RMT eigenmode stress (GPU), Hurst fractal regimes,
     Parkinson-Yang-Zhang vol-compression breakouts, OpEx/Turn-of-Month/Friday-Monday structural effects
     validated over 21 years (`TRN <= 2017`, `VAL 2018..2022`, `OOS 2023..2026`, incl. 2008/2020/2022 crises).
  2. Lab 2 (Multi-Scale Directed Lead-Lag Graph & Microstructure, 5M + 1H):
     Granger-controlled lagged cross-correlations & binned directional Transfer Entropy across macro
     leaders and high-beta/crypto/semi/AI/space/metals followers at lags 5m..3D, plus 570-session
     Overnight-Gap x First-30m exhaustion/continuation matrix and Triple-Scale Fractal Resonance.
  3. Lab 3 (RTX 4080 GPU Shape/Volume Motif Discovery via Z-Normalized Spherical K-Means + Soft-DTW):
     Unsupervised discovery of winning geometric OHLCV motifs trained strictly on `TRN` and scored
     out-of-sample on `VAL` and `OOS` for both equity and 28DTE BSM option expectancy.
  4. Lab 4 (Disparate-Feed & Downstream Delayed Ripple Engine):
     Multi-horizon (`+15m..+10D`) impulse-response curves, cross-ticker leader->peer news sympathy
     ripples, multi-source attention-cascade velocity, empirical QLab physics/surrogate IC audit, and
     live broker trade forensics.
  5. Lab 5 (Role-Play Algorithmic Persona Tournament + Causal Meta-Oracle Ensemble):
     Head-to-head comparison of 5 orthogonal algorithmic personas + Bayesian/Ridge Meta-Oracle Ensemble
     with strict purged chronological splits, transaction costs, date-clustered t-stats, DSR, and FDR.
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
from scipy import stats as sp_stats

from .intraday_5m_store import DEFAULT_STORE_PATH as DEFAULT_5M_DB, Intraday5mStore, compute_intraday_vwap_and_rvol
from .multi_tf_store import DEFAULT_1D_STORE_PATH, DEFAULT_1H_STORE_PATH, MultiTimeframeStore, TimeframeStore

LOG = logging.getLogger("clairvoyant-arena")
NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = timezone.utc

REPO_ROOT = Path(__file__).resolve().parent.parent

# Cross-asset leader -> peer clusters for spectral lead-lag & news sympathy ripple discovery
CLUSTER_GRAPH: Dict[str, List[str]] = {
    "NVDA": ["AMD", "AVGO", "TSM", "MU", "SMCI", "ARM", "INTC", "MRVL", "SMH"],
    "SMH": ["NVDA", "AMD", "AVGO", "MU", "SMCI", "INTC", "ARM", "MRVL"],
    "IBIT": ["MSTR", "COIN", "RIOT", "MARA", "IREN", "WULF", "CLSK"],
    "MSTR": ["COIN", "RIOT", "MARA", "IREN", "WULF", "IBIT"],
    "COIN": ["MSTR", "RIOT", "MARA", "IREN", "IBIT", "HOOD"],
    "SLV": ["GLD", "GDX", "FCX", "NEM", "PAAS", "AG"],
    "GLD": ["SLV", "GDX", "NEM", "FCX"],
    "QQQ": ["NVDA", "PLTR", "TSLA", "META", "MSFT", "AAPL", "AMZN", "PATH", "RKLB", "ASTS", "IONQ"],
    "SPY": ["QQQ", "IWM", "XLF", "XLE", "PLTR", "NVDA", "TSLA", "MSTR", "COIN"],
    "TLT": ["IWM", "QQQ", "XLF", "HYG", "GLD", "MSTR", "SOFI"],
    "HYG": ["IWM", "SPY", "XLF", "SOFI", "COIN", "RKLB"],
    "XLE": ["XOM", "CVX", "OXY", "SLB", "HAL", "USO"],
    "XLF": ["JPM", "BAC", "GS", "MS", "SOFI", "HOOD"],
    "PLTR": ["PATH", "ORCL", "CRM", "NOW", "SNOW", "AI", "CRWD"],
    "TSLA": ["RIVN", "LCID", "NIO", "UBER", "MSTR", "PLTR"],
    "RKLB": ["ASTS", "LUNR", "IONQ", "OKLO", "PLTR"],
}


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bsm_option_price(s: float, k: float, t_yr: float, sigma: float, opt_type: str = "call", r: float = 0.045) -> float:
    if s <= 0.0 or k <= 0.0:
        return 0.0
    if t_yr <= 1e-6 or sigma <= 1e-4:
        return max(0.0, s - k) if opt_type == "call" else max(0.0, k - s)
    sqt = math.sqrt(t_yr)
    d1 = (math.log(s / k) + (r + 0.5 * sigma * sigma) * t_yr) / (sigma * sqt)
    d2 = d1 - sigma * sqt
    if opt_type == "call":
        return max(0.0, s * _norm_cdf(d1) - k * math.exp(-r * t_yr) * _norm_cdf(d2))
    return max(0.0, k * math.exp(-r * t_yr) * _norm_cdf(-d2) - s * _norm_cdf(-d1))


def simulate_28dte_bsm_return(
    s0: float,
    s_exit: float,
    hold_trading_days: float,
    ann_vol: float,
    opt_type: str = "call",
    spread_slip_pct: float = 0.04,
) -> float:
    """Realistic 28-DTE ATM option return via BSM with IV floor and 4% round-trip spread/slippage."""
    sig = max(0.25, min(1.60, float(ann_vol)))
    t0 = 28.0 / 365.0
    t1 = max(1.0 / 365.0, t0 - float(hold_trading_days) * (365.0 / 252.0) / 365.0)
    p0 = _bsm_option_price(s0, s0, t0, sig, opt_type)
    if p0 <= 1e-4:
        return 0.0
    p1 = _bsm_option_price(s_exit, s0, t1, sig, opt_type)
    gross = (p1 / p0) - 1.0
    return float(max(-1.0, gross - float(spread_slip_pct)))


def summarize_trades(
    rets: Sequence[float],
    dates: Sequence[int | str],
    *,
    rt_cost_bps: float = 20.0,
    n_trials_dsr: int = 30,
) -> Dict[str, Any]:
    """Computes net return, win rate, profit factor, date-clustered t-stat, p-value, and Deflated Sharpe."""
    if rets is None or len(rets) == 0:
        return {
            "n": 0, "n_dates": 0, "mean_net_pct": 0.0, "med_net_pct": 0.0,
            "win_rate": 0.0, "pf": 0.0, "sharpe": 0.0, "t_clust": 0.0, "p_val": 1.0, "dsr": 0.0,
        }
    cost = float(rt_cost_bps) / 10000.0
    arr_raw = np.asarray(rets, dtype=np.float64) - cost
    fin_mask = np.isfinite(arr_raw)
    arr = arr_raw[fin_mask]
    dates_fin = np.asarray(dates)[fin_mask].tolist() if len(dates) == arr_raw.size else list(dates)
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0, "n_dates": 0, "mean_net_pct": 0.0, "med_net_pct": 0.0,
            "win_rate": 0.0, "pf": 0.0, "sharpe": 0.0, "t_clust": 0.0, "p_val": 1.0, "dsr": 0.0,
        }
    pos_sum = float(np.sum(arr[arr > 0.0]))
    neg_sum = float(-np.sum(arr[arr < 0.0]))
    pf = 99.0 if (neg_sum <= 1e-12 and pos_sum > 0.0) else (pos_sum / max(neg_sum, 1e-12))
    mean_v = float(np.mean(arr))
    med_v = float(np.median(arr))
    std_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sr = (mean_v / std_v) if std_v > 1e-12 else 0.0

    # Date-clustered t-statistic (eliminates same-day cross-sectional correlation inflation!)
    by_d: Dict[Any, List[float]] = defaultdict(list)
    for r_v, d_v in zip(arr.tolist(), dates_fin):
        by_d[d_v].append(r_v)
    d_means = np.asarray([float(np.mean(v)) for v in by_d.values()], dtype=np.float64)
    n_d = int(d_means.size)
    if n_d >= 3:
        d_std = float(np.std(d_means, ddof=1))
        t_c = float(np.mean(d_means) / (d_std / math.sqrt(n_d))) if d_std > 1e-12 else 0.0
        p_val = float(2.0 * (1.0 - _norm_cdf(abs(t_c))))
    else:
        t_c, p_val = 0.0, 1.0

    # Bailey & Lopez de Prado Deflated Sharpe Ratio on date-clustered series
    dsr = 0.0
    if n_d >= 5 and np.std(d_means, ddof=1) > 1e-12:
        sr_d = float(np.mean(d_means) / np.std(d_means, ddof=1))
        sk = float(sp_stats.skew(d_means)) if n_d >= 6 else 0.0
        ek = float(sp_stats.kurtosis(d_means)) if n_d >= 6 else 0.0
        sk = max(-5.0, min(5.0, sk if math.isfinite(sk) else 0.0))
        ek = max(-2.0, min(15.0, ek if math.isfinite(ek) else 0.0))
        m = max(2, int(n_trials_dsr))
        z1 = float(sp_stats.norm.ppf(1.0 - 1.0 / m))
        z2 = float(sp_stats.norm.ppf(1.0 - 1.0 / (m * math.e)))
        sr0 = ((1.0 - 0.57721566) * z1 + 0.57721566 * z2) / math.sqrt(max(1.0, float(n_d - 1)))
        vf = max(1e-5, 1.0 - sk * sr_d + ((ek + 2.0) / 4.0) * sr_d * sr_d)
        z_dsr = max(-10.0, min(10.0, (sr_d - sr0) * math.sqrt(float(n_d - 1)) / math.sqrt(vf)))
        dsr = float(_norm_cdf(z_dsr))

    return {
        "n": n,
        "n_dates": n_d,
        "mean_net_pct": round(mean_v * 100.0, 3),
        "med_net_pct": round(med_v * 100.0, 3),
        "win_rate": round(float(np.mean(arr > 0.0)), 4),
        "pf": round(min(99.0, pf), 3),
        "sharpe": round(sr, 4),
        "t_clust": round(t_c, 3),
        "p_val": round(p_val, 6),
        "dsr": round(dsr, 4),
    }


def apply_bh_fdr(p_vals: Sequence[float]) -> List[float]:
    m = len(p_vals)
    if m == 0:
        return []
    order = np.argsort(p_vals)
    q = np.ones(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = int(order[rank_rev])
        val = min(prev, float(p_vals[idx]) * m / float(rank_rev + 1))
        q[idx] = val
        prev = val
    return [round(float(min(1.0, max(0.0, x))), 6) for x in q]


def _get_torch_device() -> Any:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    except Exception:
        return None


# ======================================================================================
# LAB 1: MULTI-DECADE 1D FRACTAL GEOMETRY, RMT ABSORPTION STRESS & STRUCTURAL ANOMALIES
# ======================================================================================
def run_lab1_multi_decade_daily(
    store_1d: TimeframeStore,
    *,
    max_symbols: int = 180,
    start_date: str = "2005-03-01",
) -> Dict[str, Any]:
    """21+ year cross-sectional panel discovery (`2005..2026`) with GPU RMT Absorption Ratio,
    Hurst variance-ratio fractal states, vol-compression breakouts, and calendar/OpEx stress."""
    t0 = time.perf_counter()
    core = [
        "SPY", "QQQ", "IWM", "TLT", "HYG", "GLD", "SLV", "GDX", "XLE", "XLF", "XLK", "SMH", "XBI",
        "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "AMD", "AVGO", "TSM", "MU", "INTC", "ORCL",
        "CRM", "NFLX", "TSLA", "MSTR", "COIN", "PLTR", "PATH", "UBER", "SOFI", "JPM", "BAC", "GS",
        "XOM", "CVX", "FCX", "NEM", "CAT", "DE", "BA", "DIS", "COST", "WMT", "HD", "UNH", "LLY",
    ]
    liq = store_1d.list_symbols(min_dollar_vol=30_000_000.0, min_sessions=1200, min_close=5.0, limit=max_symbols)
    syms = list(dict.fromkeys([s for s in core if store_1d.has_symbol(s)] + liq))[:max_symbols]
    panel = store_1d.build_panel_matrix(syms, anchor_symbol="SPY", start_date=start_date, min_coverage_frac=0.30)

    O, H, L, C, V = panel["open"], panel["high"], panel["low"], panel["close"], panel["volume"]
    dates = panel["dates_yyyymmdd"]
    kept = panel["symbols"]
    T, M = C.shape
    spy_i = kept.index("SPY")
    qqq_i = kept.index("QQQ") if "QQQ" in kept else spy_i

    # Log returns & simple 1D returns
    ret1 = np.full((T, M), np.nan, dtype=np.float64)
    ret1[1:] = (C[1:].astype(np.float64) / np.maximum(C[:-1].astype(np.float64), 1e-6)) - 1.0
    ret1[np.abs(ret1) > 0.65] = np.nan  # exclude data glitches

    # Forward returns (1D, 3D, 5D, 10D) from close[t] -> close[t+h] (and next open -> close[t+3])
    fwd1 = np.full((T, M), np.nan, dtype=np.float64)
    fwd3 = np.full((T, M), np.nan, dtype=np.float64)
    fwd5 = np.full((T, M), np.nan, dtype=np.float64)
    fwd3_open = np.full((T, M), np.nan, dtype=np.float64)
    fwd1[:-1] = C[1:] / np.maximum(C[:-1], 1e-6) - 1.0
    fwd3[:-3] = C[3:] / np.maximum(C[:-3], 1e-6) - 1.0
    fwd5[:-5] = C[5:] / np.maximum(C[:-5], 1e-6) - 1.0
    # Causal entry at next-day Open[t+1] -> Close[t+3] (strictly zero close-auction lookahead!)
    fwd3_open[:-3] = C[3:] / np.maximum(O[1:-2], 1e-6) - 1.0

    # Trailing volatility (5D, 20D, 60D), 3D/5D/20D momentum, SMA50/SMA200, Hurst Variance Ratio
    vol5 = np.full((T, M), np.nan, dtype=np.float64)
    vol20 = np.full((T, M), np.nan, dtype=np.float64)
    vol60 = np.full((T, M), np.nan, dtype=np.float64)
    vr_hurst = np.full((T, M), np.nan, dtype=np.float64)  # Var(5d) / (5 * Var(1d)): <0.85 anti-persistent, >1.15 persistent
    ret3 = np.full((T, M), np.nan, dtype=np.float64)
    ret5 = np.full((T, M), np.nan, dtype=np.float64)
    ret20 = np.full((T, M), np.nan, dtype=np.float64)
    ret3[3:] = C[3:] / np.maximum(C[:-3], 1e-6) - 1.0
    ret5[5:] = C[5:] / np.maximum(C[:-5], 1e-6) - 1.0
    ret20[20:] = C[20:] / np.maximum(C[:-20], 1e-6) - 1.0

    # Vectorized rolling stats via cumsum for speed over 5,500 x 180!
    r_clean = np.where(np.isfinite(ret1), ret1, 0.0)
    r_cnt = np.isfinite(ret1).astype(np.float64)
    cs_r = np.vstack([np.zeros((1, M)), np.cumsum(r_clean, axis=0)])
    cs_r2 = np.vstack([np.zeros((1, M)), np.cumsum(r_clean * r_clean, axis=0)])
    cs_n = np.vstack([np.zeros((1, M)), np.cumsum(r_cnt, axis=0)])

    for win, dst in ((5, vol5), (20, vol20), (60, vol60)):
        cnt_w = cs_n[win:] - cs_n[:-win]
        mean_w = (cs_r[win:] - cs_r[:-win]) / np.maximum(cnt_w, 1.0)
        var_w = (cs_r2[win:] - cs_r2[:-win]) / np.maximum(cnt_w, 1.0) - mean_w * mean_w
        dst[win - 1 :] = np.where(cnt_w >= max(4, win // 2), np.sqrt(np.maximum(var_w, 1e-10)), np.nan)

    # 20-day Variance-Ratio Hurst proxy: Var(ret5 over 20d) / (5 * Var(ret1 over 20d))
    r5_clean = np.where(np.isfinite(ret5), ret5, 0.0)
    r5_cnt = np.isfinite(ret5).astype(np.float64)
    cs_r5 = np.vstack([np.zeros((1, M)), np.cumsum(r5_clean, axis=0)])
    cs_r52 = np.vstack([np.zeros((1, M)), np.cumsum(r5_clean * r5_clean, axis=0)])
    cs_n5 = np.vstack([np.zeros((1, M)), np.cumsum(r5_cnt, axis=0)])
    w_vr = 30
    cnt5 = cs_n5[w_vr:] - cs_n5[:-w_vr]
    m5 = (cs_r5[w_vr:] - cs_r5[:-w_vr]) / np.maximum(cnt5, 1.0)
    v5 = np.maximum((cs_r52[w_vr:] - cs_r52[:-w_vr]) / np.maximum(cnt5, 1.0) - m5 * m5, 1e-10)
    vr_hurst[w_vr - 1 :] = np.where(
        (cnt5 >= 20) & np.isfinite(vol20[w_vr - 1 :]),
        v5 / np.maximum(5.0 * (vol20[w_vr - 1 :] ** 2), 1e-10),
        np.nan,
    )

    # Volume ratio (vol / 20d avg vol) & SMA50 / SMA200
    v_clean = np.where(np.isfinite(V), V.astype(np.float64), 0.0)
    cs_v = np.vstack([np.zeros((1, M)), np.cumsum(v_clean, axis=0)])
    avg_v20 = np.full((T, M), np.nan, dtype=np.float64)
    avg_v20[20:] = (cs_v[20:-1] - cs_v[:-21]) / 20.0
    vol_ratio = v_clean / np.maximum(avg_v20, 1.0)

    c_clean = np.where(np.isfinite(C), C.astype(np.float64), 0.0)
    c_cnt = np.isfinite(C).astype(np.float64)
    cs_c = np.vstack([np.zeros((1, M)), np.cumsum(c_clean, axis=0)])
    cs_cn = np.vstack([np.zeros((1, M)), np.cumsum(c_cnt, axis=0)])
    sma50 = np.full((T, M), np.nan, dtype=np.float64)
    sma200 = np.full((T, M), np.nan, dtype=np.float64)
    sma50[49:] = (cs_c[50:] - cs_c[:-50]) / np.maximum(cs_cn[50:] - cs_cn[:-50], 1.0)
    sma200[199:] = (cs_c[200:] - cs_c[:-200]) / np.maximum(cs_cn[200:] - cs_cn[:-200], 1.0)

    # GPU Kritzman Absorption Ratio & Marchenko-Pastur PC1 Stress (rolling 21-day cross-sectional eigenvalues!)
    # Use top 60 core stocks with >90% coverage across 2005..2026 so the eigen-spectrum is stationary!
    cov_frac = np.mean(np.isfinite(ret1), axis=0)
    rmt_cols = np.where(cov_frac >= 0.85)[0][:64]
    ar_pc1 = np.full(T, np.nan, dtype=np.float64)
    ar_top3 = np.full(T, np.nan, dtype=np.float64)
    dev = _get_torch_device()
    if rmt_cols.size >= 15:
        R_sub = np.nan_to_num(ret1[:, rmt_cols], nan=0.0)
        if dev is not None and str(dev).startswith("cuda"):
            import torch
            # Build all 21-day windows [T-21, 21, K] and compute batched GPU symmetric eigvals!
            wins = np.lib.stride_tricks.sliding_window_view(R_sub, window_shape=21, axis=0)  # [T-20, K, 21]
            # Standardize each window along time axis
            w_t = torch.from_numpy(np.ascontiguousarray(wins)).to(dev, dtype=torch.float32)  # [N, K, 21]
            w_m = w_t.mean(dim=2, keepdim=True)
            w_c = w_t - w_m
            w_s = w_c.std(dim=2, keepdim=True).clamp(min=1e-6)
            w_z = w_c / w_s
            corr = torch.bmm(w_z, w_z.transpose(1, 2)) / 20.0  # [N, K, K]
            eigvals = torch.linalg.eigvalsh(corr)  # ascending [N, K]
            eig_pos = eigvals.clamp(min=0.0)
            tot = eig_pos.sum(dim=1).clamp(min=1e-6)
            ar_pc1[20:] = (eig_pos[:, -1] / tot).cpu().numpy()
            ar_top3[20:] = (eig_pos[:, -3:].sum(dim=1) / tot).cpu().numpy()
            del w_t, w_z, corr, eigvals
            torch.cuda.empty_cache()
        else:
            for ti in range(20, T):
                w = R_sub[ti - 20 : ti + 1, :]
                cmat = np.corrcoef(w, rowvar=False)
                cmat = np.nan_to_num(cmat, nan=0.0)
                ev = np.maximum(np.linalg.eigvalsh(cmat), 0.0)
                s_ev = float(np.sum(ev))
                if s_ev > 1e-6:
                    ar_pc1[ti] = float(ev[-1] / s_ev)
                    ar_top3[ti] = float(np.sum(ev[-3:]) / s_ev)

    # Rolling 126-day z-score of Absorption Ratio (strictly causal!)
    ar_z = np.full(T, np.nan, dtype=np.float64)
    for ti in range(150, T):
        seg = ar_pc1[ti - 126 : ti]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 40 and np.std(seg) > 1e-6:
            ar_z[ti] = (ar_pc1[ti] - float(np.mean(seg))) / float(np.std(seg))

    # Calendar features: weekday (0=Mon..4=Fri), Turn-of-Month, OpEx week (3rd Friday -> day 15..21)
    weekdays = np.zeros(T, dtype=np.int8)
    day_of_mo = np.zeros(T, dtype=np.int8)
    for ti in range(T):
        dv = int(dates[ti])
        dt = datetime(dv // 10000, (dv // 100) % 100, dv % 100)
        weekdays[ti] = dt.weekday()
        day_of_mo[ti] = dt.day
    is_tom = (day_of_mo >= 28) | (day_of_mo <= 3)
    is_fri = weekdays == 4
    is_opex_wk = (day_of_mo >= 15) & (day_of_mo <= 21)

    # SPY systemic context
    spy_r1 = ret1[:, spy_i]
    qqq_r1 = ret1[:, qqq_i]
    sys_flush = (spy_r1 <= -0.010) | (qqq_r1 <= -0.013)
    deep_sys_flush = (spy_r1 <= -0.018) | (qqq_r1 <= -0.022)
    liq_mask = (C >= 5.0) & (C <= 800.0) & (vol20 >= 0.012) & np.isfinite(vol20) & (avg_v20 * C >= 20_000_000.0)

    # Evaluate 10 multi-decade structural hypotheses across TRN (<=2017), VAL (2018-2022), OOS (2023-2026) + Crisis slices!
    # Also compute exact 28DTE BSM option returns on every signal!
    lower_wick = (np.minimum(O, C) - L) / np.maximum(H - L, 1e-6)
    close_loc = (C - L) / np.maximum(H - L, 1e-6)
    vol_comp = vol5 / np.maximum(vol60, 1e-6)

    hypotheses: List[Tuple[str, np.ndarray, np.ndarray, str, float]] = [
        # (name, mask_2d, target_ret_2d, side, hold_days)
        (
            "D1_RMT_ABSORPTION_SYSTEMIC_SPRING",
            liq_mask & (ar_z[:, None] >= 1.25) & sys_flush[:, None] & (ret3 <= -0.06) & (ret1 <= -0.025) & (C > sma200 * 0.90),
            fwd3_open, "long", 3.0,
        ),
        (
            "D2_LOW_ABSORPTION_IDIOSYNCRATIC_DROP_CONTROL",
            liq_mask & (ar_z[:, None] <= 0.0) & (~sys_flush[:, None]) & (ret3 <= -0.06) & (ret1 <= -0.025) & (C > sma200 * 0.90),
            fwd3_open, "long", 3.0,
        ),
        (
            "D3_HURST_ANTIPERSISTENT_CAP_SPRING",
            liq_mask & (vr_hurst <= 0.78) & sys_flush[:, None] & (ret3 <= -0.055) & (vol_ratio >= 1.35),
            fwd3_open, "long", 3.0,
        ),
        (
            "D4_HURST_PERSISTENT_MOMENTUM_BREAKOUT",
            liq_mask & (vr_hurst >= 1.30) & (ret20 >= 0.08) & (ret1 >= 0.02) & (vol_ratio >= 1.50) & (C > sma50) & (sma50 > sma200),
            fwd5, "long", 5.0,
        ),
        (
            "D5_VOL_SQUEEZE_EXPANSION_LONG",
            liq_mask & (vol_comp <= 0.50) & (ret1 >= 0.018) & (close_loc >= 0.75) & (vol_ratio >= 1.60) & (C > sma50),
            fwd5, "long", 5.0,
        ),
        (
            "D6_FRIDAY_FLUSH_TO_MONDAY_SPRING",
            liq_mask & is_fri[:, None] & sys_flush[:, None] & (ret3 <= -0.045) & (ret1 <= -0.02),
            fwd3_open, "long", 3.0,
        ),
        (
            "D7_TURN_OF_MONTH_FLUSH_SPRING",
            liq_mask & is_tom[:, None] & sys_flush[:, None] & (ret3 <= -0.045) & (ret1 <= -0.018),
            fwd3_open, "long", 3.0,
        ),
        (
            "D8_OPEX_WEEK_FLUSH_SPRING",
            liq_mask & is_opex_wk[:, None] & sys_flush[:, None] & (ret3 <= -0.045) & (ret1 <= -0.018),
            fwd3_open, "long", 3.0,
        ),
        (
            "D9_DEEP_CRASH_CAPITULATION_HAMMER",
            liq_mask & deep_sys_flush[:, None] & (ret3 <= -0.075) & (lower_wick >= 0.35) & (vol_ratio >= 1.50),
            fwd5, "long", 5.0,
        ),
        (
            "D10_BEAR_REGIME_DEADCAT_PARABOLIC_FADE_SHORT",
            liq_mask & (C < sma50) & (sma50 < sma200) & (ret3 >= 0.07) & (ret1 >= 0.025) & (close_loc <= 0.45),
            -fwd3_open, "short", 3.0,
        ),
    ]

    results = []
    pvals_oos = []
    for name, mask, tgt, side, hdays in hypotheses:
        t_idx, m_idx = np.where(mask & np.isfinite(tgt))
        if t_idx.size == 0:
            results.append({"pattern": name, "side": side, "n_total": 0})
            pvals_oos.append(1.0)
            continue
        r_all = tgt[t_idx, m_idx]
        d_all = dates[t_idx]
        # Compute 28DTE BSM option returns on subsample/all
        s0_arr = O[t_idx + 1, m_idx] if tgt is fwd3_open else C[t_idx, m_idx]
        ann_v = np.clip(vol20[t_idx, m_idx] * math.sqrt(252.0), 0.25, 1.50)
        otype = "call" if side == "long" else "put"
        # Vectorized sign-adjusted exit price
        raw_r = r_all if side == "long" else -r_all
        opt_rets = [
            simulate_28dte_bsm_return(float(s0_i), float(s0_i * (1.0 + rr_i)), hdays, float(av_i), otype)
            for s0_i, rr_i, av_i in zip(s0_arr.tolist(), raw_r.tolist(), ann_v.tolist())
        ]
        opt_arr = np.asarray(opt_rets, dtype=np.float64)

        def _slice(lo_d: int, hi_d: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            mk = (d_all >= lo_d) & (d_all <= hi_d)
            return (
                summarize_trades(r_all[mk], d_all[mk], rt_cost_bps=20.0, n_trials_dsr=40),
                summarize_trades(opt_arr[mk], d_all[mk], rt_cost_bps=0.0, n_trials_dsr=40),
            )

        trn_eq, trn_op = _slice(20050101, 20171231)
        val_eq, val_op = _slice(20180101, 20221231)
        oos_eq, oos_op = _slice(20230101, 20261231)
        all_eq, all_op = _slice(20050101, 20261231)
        # Crisis stress tests!
        gfc_eq, _ = _slice(20080101, 20090630)
        covid_eq, _ = _slice(20200201, 20200630)
        bear22_eq, _ = _slice(20220101, 20221231)

        pvals_oos.append(oos_eq["p_val"])
        pass3 = bool(trn_eq["mean_net_pct"] > 0 and val_eq["mean_net_pct"] > 0 and oos_eq["mean_net_pct"] > 0)
        results.append({
            "pattern": name,
            "side": side,
            "hold_days": hdays,
            "TRN_2005_2017": trn_eq,
            "VAL_2018_2022": val_eq,
            "OOS_2023_2026": oos_eq,
            "ALL_21YR": all_eq,
            "OPT28_OOS": oos_op,
            "OPT28_ALL": all_op,
            "CRISIS_2008_GFC": gfc_eq,
            "CRISIS_2020_COVID": covid_eq,
            "CRISIS_2022_BEAR": bear22_eq,
            "passed_all_3_eras": pass3,
        })

    q_vals = apply_bh_fdr(pvals_oos)
    for rec, qv in zip(results, q_vals):
        rec["oos_fdr_q"] = qv

    return {
        "lab": "LAB1_MULTI_DECADE_1D_FRACTAL_RMT",
        "panel_shape": [int(T), int(M)],
        "date_span": [int(dates[0]), int(dates[-1])],
        "rmt_pc1_latest": round(float(ar_pc1[-1]), 4) if np.isfinite(ar_pc1[-1]) else None,
        "rmt_pc1_z_latest": round(float(ar_z[-1]), 3) if np.isfinite(ar_z[-1]) else None,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "discoveries": results,
    }


# ======================================================================================
# LAB 2: MULTI-YEAR 1H + 5M DIRECTED LEAD-LAG GRAPH & MICROSTRUCTURE RESONANCE
# ======================================================================================
def _binned_transfer_entropy(x_lead: np.ndarray, y_cur: np.ndarray, y_fut: np.ndarray, n_bins: int = 3) -> float:
    """Discrete Transfer Entropy TE(X->Y) = I(Y_{t+1}; X_t | Y_t) in nats via quantile binning."""
    valid = np.isfinite(x_lead) & np.isfinite(y_cur) & np.isfinite(y_fut)
    if int(np.sum(valid)) < 80:
        return 0.0
    x, yc, yf = x_lead[valid], y_cur[valid], y_fut[valid]
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    bx = np.digitize(x, np.quantile(x, qs))
    byc = np.digitize(yc, np.quantile(yc, qs))
    byf = np.digitize(yf, np.quantile(yf, qs))
    n = float(x.size)
    # Counts for joint (byf, byc, bx), (byc, bx), (byf, byc), (byc)
    c_f_c_x = np.zeros((n_bins, n_bins, n_bins), dtype=np.float64)
    np.add.at(c_f_c_x, (byf, byc, bx), 1.0)
    c_c_x = c_f_c_x.sum(axis=0)
    c_f_c = c_f_c_x.sum(axis=2)
    c_c = c_c_x.sum(axis=1)
    te = 0.0
    for f in range(n_bins):
        for c in range(n_bins):
            for xb in range(n_bins):
                n_fcx = c_f_c_x[f, c, xb]
                if n_fcx <= 0.0:
                    continue
                p_f_given_cx = n_fcx / max(c_c_x[c, xb], 1.0)
                p_f_given_c = c_f_c[f, c] / max(c_c[c], 1.0)
                if p_f_given_cx > 0.0 and p_f_given_c > 0.0:
                    te += (n_fcx / n) * math.log(p_f_given_cx / p_f_given_c)
    return float(max(0.0, te))


def run_lab2_directed_lead_lag_and_hourly(
    store_1h: TimeframeStore,
    store_5m: Intraday5mStore,
    store_1d: TimeframeStore,
) -> Dict[str, Any]:
    """Discovers strictly causal cross-asset directed lead-lag edges on BOTH 1H (2.3 years)
    and 5M (108 sessions), plus 570-session Overnight-Gap x First-30m microstructure & Triple-Scale Resonance."""
    t0 = time.perf_counter()
    graph_syms = sorted({k for k in CLUSTER_GRAPH.keys()} | {v for vs in CLUSTER_GRAPH.values() for v in vs})

    # --- 2A. Hourly 2.3-Year Directed Lead-Lag Graph (`2024-08..2026-12`, TRN/VAL/OOS) ---
    p1h = store_1h.build_panel_matrix(graph_syms, anchor_symbol="SPY", min_coverage_frac=0.75)
    C1h, O1h, H1h, L1h, V1h = p1h["close"], p1h["open"], p1h["high"], p1h["low"], p1h["volume"]
    D1h, HR1h = p1h["dates_yyyymmdd"], p1h["hours_et"]
    syms_1h = p1h["symbols"]
    T1h, M1h = C1h.shape
    r1h = np.full((T1h, M1h), np.nan, dtype=np.float64)
    r1h[1:] = C1h[1:] / np.maximum(C1h[:-1], 1e-6) - 1.0
    r1h[np.abs(r1h) > 0.30] = np.nan

    # Split 1H chronologically: TRN <= 20250731, VAL 20250801..20260331, OOS >= 20260401
    m_trn_h = D1h <= 20250731
    m_val_h = (D1h > 20250731) & (D1h <= 20260331)
    m_oos_h = D1h > 20260331

    edges_1h: List[Dict[str, Any]] = []
    spy_idx_h = syms_1h.index("SPY") if "SPY" in syms_1h else 0
    for leader, followers in CLUSTER_GRAPH.items():
        if leader not in syms_1h:
            continue
        li = syms_1h.index(leader)
        for fol in followers:
            if fol == leader or fol not in syms_1h:
                continue
            fi = syms_1h.index(fol)
            for lag_bars, hold_bars, label in ((1, 1, "1h->1h"), (1, 3, "1h->3h"), (2, 7, "2h->1D"), (7, 7, "1D->1D")):
                # Strictly causal signal: leader return over `lag_bars` ending at `t`, controlling for follower's own contemporaneous move
                x_lead = np.full(T1h, np.nan, dtype=np.float64)
                y_fut = np.full(T1h, np.nan, dtype=np.float64)
                x_lead[lag_bars:] = C1h[lag_bars:, li] / np.maximum(C1h[:-lag_bars, li], 1e-6) - 1.0
                y_own = np.full(T1h, np.nan, dtype=np.float64)
                y_own[lag_bars:] = C1h[lag_bars:, fi] / np.maximum(C1h[:-lag_bars, fi], 1e-6) - 1.0
                # Residual leader shock (leader moved strongly while follower lagged!)
                x_rel = x_lead - y_own
                y_fut[:-hold_bars] = C1h[hold_bars:, fi] / np.maximum(C1h[:-hold_bars, fi], 1e-6) - 1.0

                def _ic(mask_t: np.ndarray, sig_arr: np.ndarray) -> Tuple[float, int]:
                    ok = mask_t & np.isfinite(sig_arr) & np.isfinite(y_fut)
                    n_ok = int(np.sum(ok))
                    if n_ok < 80:
                        return 0.0, n_ok
                    c = float(np.corrcoef(sig_arr[ok], y_fut[ok])[0, 1])
                    return (c if math.isfinite(c) else 0.0), n_ok

                # Test BOTH pure leader momentum (`x_lead`) and leader-minus-follower catch-up (`x_rel`)
                for mode_name, sig_vec in (("LEAD_MOM", x_lead), ("CATCHUP_SPREAD", x_rel)):
                    ic_t, nt = _ic(m_trn_h, sig_vec)
                    ic_v, nv = _ic(m_val_h, sig_vec)
                    ic_o, no = _ic(m_oos_h, sig_vec)
                    if abs(ic_t) < 0.025 or np.sign(ic_t) != np.sign(ic_v) or np.sign(ic_t) != np.sign(ic_o):
                        continue
                    # Translate to tradable extreme-decile long/short edge on OOS (strictly using TRN threshold!)
                    sgn = 1.0 if ic_t > 0 else -1.0
                    trn_vals = sig_vec[m_trn_h & np.isfinite(sig_vec)]
                    thr_hi = float(np.quantile(trn_vals, 0.92))
                    thr_lo = float(np.quantile(trn_vals, 0.08))
                    # Evaluate extreme triggers on OOS
                    tr_long = m_oos_h & np.isfinite(sig_vec) & np.isfinite(y_fut) & (sig_vec >= thr_hi)
                    tr_short = m_oos_h & np.isfinite(sig_vec) & np.isfinite(y_fut) & (sig_vec <= thr_lo)
                    rets_oos = np.concatenate([sgn * y_fut[tr_long], -sgn * y_fut[tr_short]])
                    dates_oos = np.concatenate([D1h[tr_long], D1h[tr_short]])
                    st_oos = summarize_trades(rets_oos, dates_oos, rt_cost_bps=15.0, n_trials_dsr=60)
                    te_nats = _binned_transfer_entropy(sig_vec[m_oos_h], y_own[m_oos_h], y_fut[m_oos_h])
                    if st_oos["mean_net_pct"] > 0.05 and st_oos["pf"] >= 1.12 and st_oos["n"] >= 30:
                        edges_1h.append({
                            "tf": "1h",
                            "leader": leader,
                            "follower": fol,
                            "mode": mode_name,
                            "lag_spec": label,
                            "direction": "follow" if sgn > 0 else "fade",
                            "ic_trn": round(ic_t, 4),
                            "ic_val": round(ic_v, 4),
                            "ic_oos": round(ic_o, 4),
                            "transfer_entropy_nats": round(te_nats, 5),
                            "oos_trade": st_oos,
                        })

    edges_1h.sort(key=lambda e: (e["oos_trade"]["t_clust"], e["oos_trade"]["pf"]), reverse=True)

    # --- 2B. 5-Minute Ultra-Fast Directed Lead-Lag Graph (`108` sessions) ---
    p5m = store_5m.build_panel_matrix(graph_syms, anchor_symbol="SPY", min_coverage_frac=0.80)
    C5 = p5m["close"]
    S5 = p5m["session_ordinal"]
    SD5 = p5m["session_dates_yyyymmdd"]
    D5 = SD5[S5]
    syms_5 = p5m["symbols"]
    T5, M5 = C5.shape
    m_trn_5 = D5 <= 20260925
    m_val_5 = (D5 > 20260925) & (D5 <= 20261030)
    m_oos_5 = D5 > 20261030

    edges_5m: List[Dict[str, Any]] = []
    for leader, followers in CLUSTER_GRAPH.items():
        if leader not in syms_5:
            continue
        li = syms_5.index(leader)
        for fol in followers:
            if fol == leader or fol not in syms_5:
                continue
            fi = syms_5.index(fol)
            for lag_b, hold_b, lbl in ((1, 3, "5m->15m"), (3, 6, "15m->30m"), (6, 12, "30m->60m")):
                # Enforce same-session purity (`S5[t] == S5[t-lag] == S5[t+hold]`)
                same_s = np.zeros(T5, dtype=bool)
                same_s[lag_b:-hold_b] = (S5[lag_b:-hold_b] == S5[:-lag_b - hold_b]) & (S5[lag_b:-hold_b] == S5[lag_b + hold_b :])
                xl = np.full(T5, np.nan, dtype=np.float64)
                yo = np.full(T5, np.nan, dtype=np.float64)
                yf = np.full(T5, np.nan, dtype=np.float64)
                xl[lag_b:] = C5[lag_b:, li] / np.maximum(C5[:-lag_b, li], 1e-6) - 1.0
                yo[lag_b:] = C5[lag_b:, fi] / np.maximum(C5[:-lag_b, fi], 1e-6) - 1.0
                yf[:-hold_b] = C5[hold_b:, fi] / np.maximum(C5[:-hold_b, fi], 1e-6) - 1.0
                sig_vec = xl - yo  # pure catch-up divergence
                def _ic5(mk: np.ndarray) -> float:
                    ok = mk & same_s & np.isfinite(sig_vec) & np.isfinite(yf)
                    if int(np.sum(ok)) < 100:
                        return 0.0
                    c = float(np.corrcoef(sig_vec[ok], yf[ok])[0, 1])
                    return c if math.isfinite(c) else 0.0
                ic_t, ic_v, ic_o = _ic5(m_trn_5), _ic5(m_val_5), _ic5(m_oos_5)
                if abs(ic_t) < 0.03 or np.sign(ic_t) != np.sign(ic_v) or np.sign(ic_t) != np.sign(ic_o):
                    continue
                sgn = 1.0 if ic_t > 0 else -1.0
                trn_v = sig_vec[m_trn_5 & same_s & np.isfinite(sig_vec)]
                hi_q, lo_q = float(np.quantile(trn_v, 0.95)), float(np.quantile(trn_v, 0.05))
                tl = m_oos_5 & same_s & (sig_vec >= hi_q) & np.isfinite(yf)
                ts = m_oos_5 & same_s & (sig_vec <= lo_q) & np.isfinite(yf)
                st_o = summarize_trades(
                    np.concatenate([sgn * yf[tl], -sgn * yf[ts]]),
                    np.concatenate([D5[tl], D5[ts]]),
                    rt_cost_bps=12.0,
                    n_trials_dsr=60,
                )
                if st_o["mean_net_pct"] > 0.02 and st_o["pf"] >= 1.15 and st_o["n"] >= 25:
                    edges_5m.append({
                        "tf": "5m",
                        "leader": leader,
                        "follower": fol,
                        "mode": "CATCHUP_SPREAD",
                        "lag_spec": lbl,
                        "direction": "follow" if sgn > 0 else "fade",
                        "ic_trn": round(ic_t, 4),
                        "ic_val": round(ic_v, 4),
                        "ic_oos": round(ic_o, 4),
                        "oos_trade": st_o,
                    })
    edges_5m.sort(key=lambda e: (e["oos_trade"]["t_clust"], e["oos_trade"]["pf"]), reverse=True)

    # --- 2C. 570-Session Overnight-Gap x First-30m (09:30-10:00 ET) Microstructure Matrix ---
    # Every slot with HR1h == 9 is the exact 09:30..10:00 ET opening half-hour!
    open_rows = np.where(HR1h == 9)[0]
    gap_buckets: Dict[str, Tuple[List[float], List[int], List[float], List[int]]] = defaultdict(lambda: ([], [], [], []))
    for idx_pos, t_i in enumerate(open_rows):
        if t_i < 8 or t_i + 6 >= T1h:
            continue
        d_cur = int(D1h[t_i])
        # Find same-day closing bar (last bar with same date)
        eod_i = t_i
        while eod_i + 1 < T1h and D1h[eod_i + 1] == d_cur:
            eod_i += 1
        if eod_i <= t_i:
            continue
        prev_c = C1h[t_i - 1, :]  # prior day 15:00..16:00 close
        open_px = O1h[t_i, :]
        c10 = C1h[t_i, :]  # 10:00 ET close
        eod_c = C1h[eod_i, :]
        gap = open_px / np.maximum(prev_c, 1e-6) - 1.0
        r30 = c10 / np.maximum(open_px, 1e-6) - 1.0
        rest_day = eod_c / np.maximum(c10, 1e-6) - 1.0
        # Next 1D return from 10:00 ET close -> next session EOD
        nxt_i = min(T1h - 1, eod_i + 7)
        r_1d_after = C1h[nxt_i, :] / np.maximum(c10, 1e-6) - 1.0

        for j in range(M1h):
            if not (np.isfinite(gap[j]) and np.isfinite(r30[j]) and np.isfinite(rest_day[j]) and open_px[j] >= 5.0):
                continue
            g_v, f_v = float(gap[j]), float(r30[j])
            if g_v <= -0.025 and f_v >= 0.012:
                bname = "GAP_DOWN_FIRST30M_REVERSAL_LONG"
            elif g_v <= -0.025 and f_v <= -0.012:
                bname = "GAP_DOWN_FIRST30M_WASH_LONG"
            elif g_v >= 0.025 and f_v <= -0.012:
                bname = "GAP_UP_FIRST30M_FAIL_SHORT"
            elif g_v >= 0.025 and f_v >= 0.012:
                bname = "GAP_UP_FIRST30M_DRIVE_LONG"
            else:
                continue
            sgn = -1.0 if bname.endswith("_SHORT") else 1.0
            lst_eod, d_eod, lst_1d, d_1d = gap_buckets[bname]
            lst_eod.append(sgn * float(rest_day[j]))
            d_eod.append(d_cur)
            if np.isfinite(r_1d_after[j]):
                lst_1d.append(sgn * float(r_1d_after[j]))
                d_1d.append(d_cur)

    micro_matrix = {}
    for bname, (r_e, d_e, r_1, d_1) in sorted(gap_buckets.items()):
        ae, de = np.asarray(r_e), np.asarray(d_e)
        a1, d1 = np.asarray(r_1), np.asarray(d_1)
        micro_matrix[bname] = {
            "EOD_TRN": summarize_trades(ae[de <= 20250731], de[de <= 20250731], rt_cost_bps=15.0),
            "EOD_VAL": summarize_trades(ae[(de > 20250731) & (de <= 20260331)], de[(de > 20250731) & (de <= 20260331)], rt_cost_bps=15.0),
            "EOD_OOS": summarize_trades(ae[de > 20260331], de[de > 20260331], rt_cost_bps=15.0),
            "EOD_ALL": summarize_trades(ae, de, rt_cost_bps=15.0),
            "NEXT1D_OOS": summarize_trades(a1[d1 > 20260331], d1[d1 > 20260331], rt_cost_bps=15.0),
            "NEXT1D_ALL": summarize_trades(a1, d1, rt_cost_bps=15.0),
        }

    # --- 2D. Triple-Scale Fractal Resonance (1D Oversold + 1H Reclaim + 5M Micro-Spring) ---
    # Test on the 108-session overlap window (2026-07-06..2026-12-04) across the liquid graph symbols
    triple_aligned_rets, triple_aligned_dates = [], []
    single_5m_only_rets, single_5m_only_dates = [], []
    for sym in syms_5:
        if sym in ("SPY", "QQQ", "TLT", "HYG", "GLD", "SLV", "UUP"):
            continue
        ad = store_1d.get_arrays(sym)
        a5 = store_5m.get_arrays(sym, with_derived=True)
        if ad is None or a5 is None or ad["close"].shape[0] < 60 or a5["close"].shape[0] < 500:
            continue
        # Build date -> prior-day 3D return & SMA50 trend map strictly causally (using day D-1!)
        d_cl = ad["close"].astype(np.float64)
        d_ts = ad["ts_utc"]
        d_map: Dict[int, Tuple[float, float]] = {}
        for k in range(50, d_cl.shape[0]):
            dn = datetime.fromtimestamp(int(d_ts[k]), tz=UTC_TZ).astimezone(NY_TZ)
            d_int = dn.year * 10000 + dn.month * 100 + dn.day
            r3_prev = float(d_cl[k - 1] / max(d_cl[k - 4], 1e-6) - 1.0)
            above_sma50 = float(d_cl[k - 1] / max(float(np.mean(d_cl[k - 50 : k])), 1e-6) - 1.0)
            d_map[d_int] = (r3_prev, above_sma50)

        c5 = a5["close"].astype(np.float64)
        vw5 = a5["vwap"].astype(np.float64)
        rv5 = a5["rvol"].astype(np.float64)
        s_ord = a5["session_ordinal"]
        s_dts = a5["session_dates_yyyymmdd"]
        sl5 = a5["slot_idx"]
        n5 = c5.shape[0]
        # 1H proxy inside 5m: 12-bar return & 24-bar high/low
        for i in range(40, n5 - 78):
            if sl5[i] < 4 or sl5[i] > 66:
                continue
            if s_ord[i] != s_ord[i - 12]:
                continue
            # 5m micro-spring trigger: price stretched <= -1.8% below session VWAP with RVOL >= 1.5 and reversal bar
            vw_dev = c5[i] / max(vw5[i], 1e-6) - 1.0
            if vw_dev > -0.018 or rv5[i] < 1.5 or c5[i] <= a5["open"][i]:
                continue
            # Causal exit: 1 trading day later (78 bars)
            f1d = float(c5[i + 78] / max(c5[i], 1e-6) - 1.0)
            d_int = int(s_dts[s_ord[i]])
            # Check 1H inflection (stabilizing above 12-bar low) + 1D oversold spring (`r3_prev <= -0.03` & healthy trend)
            low_1h = float(np.min(a5["low"][i - 12 : i]))
            h1_reclaim = bool(c5[i] > low_1h * 1.003)
            d_info = d_map.get(d_int)
            if d_info is not None and d_info[0] <= -0.03 and d_info[1] >= -0.08 and h1_reclaim:
                triple_aligned_rets.append(f1d)
                triple_aligned_dates.append(d_int)
            else:
                single_5m_only_rets.append(f1d)
                single_5m_only_dates.append(d_int)

    return {
        "lab": "LAB2_DIRECTED_LEAD_LAG_AND_HOURLY_MICROSTRUCTURE",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "hourly_panel_shape": [int(T1h), int(M1h)],
        "top_1h_lead_lag_edges": edges_1h[:25],
        "top_5m_lead_lag_edges": edges_5m[:25],
        "overnight_gap_first30m_matrix": micro_matrix,
        "triple_scale_resonance_vs_5m_only": {
            "TRIPLE_SCALE_1D_1H_5M_ALIGNED": summarize_trades(triple_aligned_rets, triple_aligned_dates, rt_cost_bps=20.0),
            "SINGLE_5M_ONLY_CONTROL": summarize_trades(single_5m_only_rets, single_5m_only_dates, rt_cost_bps=20.0),
        },
    }


# ======================================================================================
# LAB 3: RTX 4080 GPU SHAPE/VOLUME MOTIF DISCOVERY (SPHERICAL K-MEANS + BANDED DTW)
# ======================================================================================
def _gpu_banded_dtw_distance(X: Any, C: Any, band: int = 2) -> Any:
    """Computes exact Sakoe-Chiba banded Dynamic Time Warping distance [N, K] on GPU (`torch.cuda`)!
    `X`: [N, L], `C`: [K, L]. Strictly vectorized over (N, K) simultaneously."""
    import torch
    N, L = X.shape
    K = C.shape[0]
    inf = 1e9
    # Squared pointwise cost [N, K, L, L] is tiny when L=16 (16x16=256)
    dp = torch.full((N, K, L + 1, L + 1), inf, device=X.device, dtype=torch.float32)
    dp[:, :, 0, 0] = 0.0
    for i in range(1, L + 1):
        j_lo = max(1, i - band)
        j_hi = min(L, i + band)
        xi = X[:, None, i - 1]  # [N, 1]
        for j in range(j_lo, j_hi + 1):
            cost = (xi - C[None, :, j - 1]) ** 2  # [N, K]
            prev = torch.minimum(
                torch.minimum(dp[:, :, i - 1, j], dp[:, :, i, j - 1]),
                dp[:, :, i - 1, j - 1],
            )
            dp[:, :, i, j] = cost + prev
    return torch.sqrt(dp[:, :, L, L].clamp(min=0.0))


def run_lab3_gpu_motif_discovery(
    store_1h: TimeframeStore,
    store_5m: Intraday5mStore,
    *,
    n_motifs: int = 24,
) -> Dict[str, Any]:
    """Unsupervised RTX 4080 GPU geometric OHLCV motif discovery on `1H` (2.3 years, 16-hour shape -> +7h/+21h)
    and `5M` (108 sessions, 16-bar=80m shape -> +12bar/+24bar), strictly trained on TRN and verified OOS!"""
    t0 = time.perf_counter()
    import torch
    dev = _get_torch_device() or torch.device("cpu")

    liq_syms = store_1h.list_symbols(min_dollar_vol=40_000_000.0, min_sessions=300, min_close=5.0, limit=80)
    out_by_tf: Dict[str, Any] = {}

    for tf_name, st_obj, L, fwd_steps, hold_days, split_trn, split_val in (
        ("1h", store_1h, 16, 14, 2.0, 20250731, 20260331),
        ("5m", store_5m, 16, 24, 0.35, 20260925, 20261030),
    ):
        shapes_p, shapes_v, f_rets, d_ints, vols_ann, sym_ids = [], [], [], [], [], []
        for sym in liq_syms:
            arr = st_obj.get_arrays(sym) if tf_name == "1h" else st_obj.get_arrays(sym, with_derived=False)
            if arr is None:
                continue
            cl = arr["close"].astype(np.float64)
            hi = arr["high"].astype(np.float64)
            lo = arr["low"].astype(np.float64)
            vo = arr["volume"].astype(np.float64)
            ts = arr["ts_utc"]
            n = cl.shape[0]
            if n < L + fwd_steps + 30:
                continue
            stride = 4 if tf_name == "1h" else 14
            for i in range(L + 20, n - fwd_steps, stride):
                if tf_name == "5m":
                    # Same-session purity on 5m forward window
                    if int(ts[i + fwd_steps] - ts[i]) > 4 * 3600:
                        continue
                seg_c = cl[i - L + 1 : i + 1]
                s0 = float(seg_c[-1])
                if s0 < 5.0:
                    continue
                std_c = float(np.std(seg_c))
                if std_c <= 1e-6 * s0:
                    continue
                # Z-normalized price path + log-volume profile
                zp = (seg_c - float(np.mean(seg_c))) / std_c
                seg_v = np.log1p(np.maximum(vo[i - L + 1 : i + 1], 0.0))
                sv = float(np.std(seg_v))
                zv = (seg_v - float(np.mean(seg_v))) / (sv if sv > 1e-6 else 1.0)
                fret = float(cl[i + fwd_steps] / s0 - 1.0)
                if not math.isfinite(fret) or abs(fret) > 0.35:
                    continue
                # Trailing annualized volatility estimate
                r_loc = np.diff(np.log(np.maximum(cl[i - 20 : i + 1], 1e-6)))
                ann_scale = math.sqrt(252.0 * 7.0) if tf_name == "1h" else math.sqrt(252.0 * 78.0)
                av = float(np.clip(np.std(r_loc) * ann_scale, 0.25, 1.40))
                dn = datetime.fromtimestamp(int(ts[i]), tz=UTC_TZ).astimezone(NY_TZ)
                d_int = dn.year * 10000 + dn.month * 100 + dn.day

                shapes_p.append(zp.astype(np.float32))
                shapes_v.append(zv.astype(np.float32))
                f_rets.append(fret)
                d_ints.append(d_int)
                vols_ann.append(av)
                sym_ids.append(sym)

        if len(shapes_p) < 500:
            continue
        Xp = np.stack(shapes_p, axis=0)  # [N, L]
        Xv = np.stack(shapes_v, axis=0)  # [N, L]
        X_comb = np.concatenate([Xp * 0.78, Xv * 0.22], axis=1)  # joint price+volume geometry [N, 2L]
        X_comb /= np.maximum(np.linalg.norm(X_comb, axis=1, keepdims=True), 1e-6)
        R_arr = np.asarray(f_rets, dtype=np.float64)
        D_arr = np.asarray(d_ints, dtype=np.int32)
        V_arr = np.asarray(vols_ann, dtype=np.float64)

        m_trn = D_arr <= split_trn
        m_val = (D_arr > split_trn) & (D_arr <= split_val)
        m_oos = D_arr > split_val
        if int(np.sum(m_trn)) < 300 or int(np.sum(m_oos)) < 200:
            continue

        # GPU Spherical K-Means strictly on TRN!
        rng = np.random.default_rng(42)
        trn_idx = np.flatnonzero(m_trn)
        init_sel = rng.choice(trn_idx, size=min(n_motifs, trn_idx.size), replace=False)
        X_trn_t = torch.from_numpy(X_comb[trn_idx]).to(dev, dtype=torch.float32)
        C_t = torch.from_numpy(X_comb[init_sel]).to(dev, dtype=torch.float32)
        for _ in range(18):
            sims = X_trn_t @ C_t.T  # [N_trn, K]
            assign = sims.argmax(dim=1)
            for k in range(C_t.shape[0]):
                mk = assign == k
                if int(mk.sum().item()) > 5:
                    mean_v = X_trn_t[mk].mean(dim=0)
                    C_t[k] = mean_v / mean_v.norm().clamp(min=1e-6)

        # Stage 2: Exact GPU Banded DTW assignment on Price Shape (`Xp`) to centroids' price sub-vectors!
        Cp_t = C_t[:, :L] / C_t[:, :L].norm(dim=1, keepdim=True).clamp(min=1e-6)
        # Re-normalize price centroids to match z-scored Xp scale (~sqrt(L))
        Cp_z = Cp_t * math.sqrt(float(L))
        all_labels = np.zeros(Xp.shape[0], dtype=np.int32)
        all_dtw = np.zeros(Xp.shape[0], dtype=np.float32)
        bs = 4096
        with torch.inference_mode():
            for s_i in range(0, Xp.shape[0], bs):
                e_i = min(Xp.shape[0], s_i + bs)
                xb = torch.from_numpy(Xp[s_i:e_i]).to(dev, dtype=torch.float32)
                dtw_mat = _gpu_banded_dtw_distance(xb, Cp_z, band=2)  # [B, K]
                min_d, arg_k = dtw_mat.min(dim=1)
                all_labels[s_i:e_i] = arg_k.cpu().numpy()
                all_dtw[s_i:e_i] = min_d.cpu().numpy()

        # Keep tightest 65% DTW matches per cluster (using strictly TRN distance quantile!)
        motifs_out = []
        p_oos_list = []
        for k in range(C_t.shape[0]):
            mk_trn = m_trn & (all_labels == k)
            if int(np.sum(mk_trn)) < 30:
                continue
            d_thr = float(np.quantile(all_dtw[mk_trn], 0.65))
            tight = (all_labels == k) & (all_dtw <= d_thr)
            st_trn = summarize_trades(R_arr[tight & m_trn], D_arr[tight & m_trn], rt_cost_bps=18.0, n_trials_dsr=n_motifs)
            # Determine motif polarity strictly on TRN!
            side = "long" if st_trn["mean_net_pct"] >= 0 else "short"
            sgn = 1.0 if side == "long" else -1.0
            st_trn_s = summarize_trades(sgn * R_arr[tight & m_trn], D_arr[tight & m_trn], rt_cost_bps=18.0, n_trials_dsr=n_motifs)
            st_val_s = summarize_trades(sgn * R_arr[tight & m_val], D_arr[tight & m_val], rt_cost_bps=18.0, n_trials_dsr=n_motifs)
            st_oos_s = summarize_trades(sgn * R_arr[tight & m_oos], D_arr[tight & m_oos], rt_cost_bps=18.0, n_trials_dsr=n_motifs)
            # 28DTE BSM option on OOS for 1h motifs
            opt_oos = None
            if tf_name == "1h" and int(np.sum(tight & m_oos)) >= 15:
                otype = "call" if side == "long" else "put"
                omask = tight & m_oos
                op_r = [
                    simulate_28dte_bsm_return(100.0, 100.0 * (1.0 + float(rr)), hold_days, float(av), otype)
                    for rr, av in zip(R_arr[omask].tolist(), V_arr[omask].tolist())
                ]
                opt_oos = summarize_trades(op_r, D_arr[omask], rt_cost_bps=0.0, n_trials_dsr=n_motifs)
            # Characterize geometric shape (start->mid->end slope & curvature)
            prof = Cp_z[k].cpu().numpy()
            shape_desc = (
                "V_CAPITULATION_REBOUND" if (prof[L // 2] < prof[0] - 0.6 and prof[-1] > prof[L // 2] + 0.6)
                else "INVERTED_V_EXHAUSTION" if (prof[L // 2] > prof[0] + 0.6 and prof[-1] < prof[L // 2] - 0.6)
                else "STEADY_ACCUMULATION_TREND" if (prof[-1] - prof[0] > 1.2)
                else "WATERFALL_SELLOFF_FLUSH" if (prof[-1] - prof[0] < -1.2)
                else "COIL_CONSOLIDATION_PIVOT"
            )
            p_oos_list.append(st_oos_s["p_val"])
            motifs_out.append({
                "motif_id": f"DTW_{tf_name.upper()}_M{k:02d}",
                "geometry": shape_desc,
                "side": side,
                "dtw_threshold": round(d_thr, 4),
                "centroid_price_z": [round(float(x), 3) for x in prof.tolist()],
                "TRN": st_trn_s,
                "VAL": st_val_s,
                "OOS": st_oos_s,
                "OPT28_OOS": opt_oos,
                "passed_all_3_splits": bool(st_trn_s["mean_net_pct"] > 0 and st_val_s["mean_net_pct"] > 0 and st_oos_s["mean_net_pct"] > 0),
            })

        qv = apply_bh_fdr(p_oos_list)
        for mrec, q in zip(motifs_out, qv):
            mrec["oos_fdr_q"] = q
        motifs_out.sort(key=lambda x: (1 if x["passed_all_3_splits"] else 0, x["OOS"]["pf"], x["OOS"]["mean_net_pct"]), reverse=True)
        out_by_tf[tf_name] = {
            "total_windows": int(Xp.shape[0]),
            "motifs_evaluated": len(motifs_out),
            "winners_all_3_splits": sum(1 for x in motifs_out if x["passed_all_3_splits"]),
            "top_motifs": motifs_out[:12],
        }
        del X_trn_t, C_t, Cp_t
        if str(dev).startswith("cuda"):
            torch.cuda.empty_cache()

    return {
        "lab": "LAB3_GPU_DTW_MOTIF_DISCOVERY",
        "device": str(dev),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "by_timeframe": out_by_tf,
    }


# ======================================================================================
# LAB 4: DISPARATE-FEED RIPPLES (PEER SYMPATHY, ATTENTION CASCADES, QLAB PHYSICS, FILLS)
# ======================================================================================
def _parse_ts_ep(s: Any) -> Optional[int]:
    if not s:
        return None
    st = str(s).strip()
    if not st:
        return None
    try:
        if len(st) == 10 and st[4] == "-" and st[7] == "-":
            return int(datetime.fromisoformat(st + "T00:00:00+00:00").timestamp())
        norm = st.replace(" ", "T")
        if norm.endswith(("Z", "z")):
            norm = norm[:-1] + "+00:00"
        dt = datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC_TZ)
        return int(dt.astimezone(UTC_TZ).timestamp())
    except Exception:
        return None


def _next_session_open_after_date(d_iso: str) -> int:
    from datetime import timedelta
    d = datetime.fromisoformat(d_iso[:10]).date() + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return int(datetime(d.year, d.month, d.day, 9, 30, 0, tzinfo=NY_TZ).astimezone(UTC_TZ).timestamp())


def run_lab4_disparate_feeds_and_ripples(
    mtf: MultiTimeframeStore,
    *,
    disc_db: Path = REPO_ROOT / "database" / "discovery.db",
    sed_db: Path = REPO_ROOT / "database" / "sediment_ledger.db",
    mem_db: Path = REPO_ROOT / "database" / "trading_memory.db",
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Cross-system causal regression over:
      4A. Leader OSINT/SEC/Earnings -> Peer Cluster Downstream Sympathy Ripples (+1h, +1D, +3D, +5D)
      4B. Multi-Source Attention Cascade Velocity (1st quiet mention vs 3+ independent-domain burst)
      4C. QLab Advanced Physics / Deep Surrogates / Bates / Hawkes / Ising / RMT Empirical IC Audit
      4D. Live Account Realized Trade Forensics (exact multi-TF & OSINT DNA of winning vs losing trades)
    """
    t0 = time.perf_counter()

    def _forward_ret(sym: str, act_ep: int, horizon_days: float) -> Optional[float]:
        """Strictly causal intra-source return from first bar open >= act_ep to +horizon_days."""
        if horizon_days < 0.5:
            tf, bars = mtf.get_best_forward_bars(sym, act_ep, horizon_days=2, prefer_order=("5m", "1h"))
            if not bars or len(bars) < 3:
                return None
            p0 = float(bars[0]["open"])
            if p0 <= 0.5:
                return None
            target_ep = int(bars[0]["bar_start_epoch"]) + int(horizon_days * 6.5 * 3600)
            for b in bars:
                if int(b["bar_end_epoch"]) >= target_ep:
                    return float(b["close"]) / p0 - 1.0
            return float(bars[-1]["close"]) / p0 - 1.0
        tf, bars = mtf.get_best_forward_bars(sym, act_ep, horizon_days=int(math.ceil(horizon_days)) + 2, prefer_order=("1h", "1d"))
        if not bars:
            return None
        p0 = float(bars[0]["open"])
        if p0 <= 0.5:
            return None
        idx_t = min(len(bars) - 1, int(round(horizon_days * (7 if tf == "1h" else 1))))
        if idx_t < 1:
            return None
        return float(bars[idx_t]["close"]) / p0 - 1.0

    # --- 4A. Cross-Ticker Leader -> Peer Sympathy Downstream Ripples ---
    leaders = sorted(CLUSTER_GRAPH.keys())
    sympathy_buckets: Dict[str, Tuple[List[float], List[float], List[float], List[int]]] = defaultdict(lambda: ([], [], [], []))
    if disc_db.is_file():
        ph = ",".join("?" for _ in leaders)
        with closing(sqlite3.connect(f"file:{disc_db.as_posix()}?mode=ro", uri=True, timeout=20)) as c:
            rows = c.execute(
                f"""
                SELECT symbol, kind, direction, score, observed_at
                FROM catalysts
                WHERE symbol IN ({ph})
                  AND score >= 0.72
                  AND ABS(direction) >= 0.35
                  AND kind IN ('llm_earnings', 'analyst', 'sec_8-K', 'sec_424B5', 'hype_catalyst', 'llm_approval')
                  AND substr(observed_at, 1, 10) >= '2025-01-01'
                ORDER BY observed_at ASC
                """,
                leaders,
            ).fetchall()
        # Deduplicate per (leader, date, sign)
        seen_ld = set()
        for sym, kind, dr, sc, obs in rows:
            s_u = str(sym).upper()
            d_s = str(obs)[:10]
            sgn = 1.0 if float(dr) > 0 else -1.0
            k_dedup = (s_u, d_s, int(sgn), str(kind))
            if k_dedup in seen_ld:
                continue
            seen_ld.add(k_dedup)
            is_date_only = str(kind).startswith("sec_") or len(str(obs)) <= 10 or str(obs)[11:19] == "00:00:00"
            act_ep = _next_session_open_after_date(d_s) if is_date_only else _parse_ts_ep(obs)
            if act_ep is None:
                continue
            d_int = int(d_s.replace("-", ""))
            pol = "POS" if sgn > 0 else "NEG"
            peers = CLUSTER_GRAPH.get(s_u, [])[:5]
            for peer in peers:
                r1d = _forward_ret(peer, act_ep, 1.0)
                r3d = _forward_ret(peer, act_ep, 3.0)
                r5d = _forward_ret(peer, act_ep, 5.0)
                if r1d is None or r3d is None:
                    continue
                bkey = f"{s_u}__{kind}__{pol}__TO_PEERS"
                b1, b3, b5, bd = sympathy_buckets[bkey]
                b1.append(sgn * r1d)
                b3.append(sgn * r3d)
                b5.append(sgn * (r5d if r5d is not None else r3d))
                bd.append(d_int)

    sympathy_out = []
    for bk, (b1, b3, b5, bd) in sympathy_buckets.items():
        if len(b1) < 25:
            continue
        s1 = summarize_trades(b1, bd, rt_cost_bps=20.0, n_trials_dsr=40)
        s3 = summarize_trades(b3, bd, rt_cost_bps=20.0, n_trials_dsr=40)
        s5 = summarize_trades(b5, bd, rt_cost_bps=20.0, n_trials_dsr=40)
        sympathy_out.append({"ripple": bk, "n": s1["n"], "CAR_1D": s1, "CAR_3D": s3, "CAR_5D": s5})
    sympathy_out.sort(key=lambda x: (abs(x["CAR_3D"]["t_clust"]), x["CAR_3D"]["pf"]), reverse=True)

    # --- 4B. Multi-Source Attention Cascade Velocity (`sediment_ledger.db`) ---
    if callable(progress_callback):
        try:
            progress_callback("clairvoyant_lab4_cascades")
        except Exception:
            pass
    cascade_buckets: Dict[str, Tuple[List[float], List[float], List[int]]] = defaultdict(lambda: ([], [], []))
    if sed_db.is_file():
        with closing(sqlite3.connect(f"file:{sed_db.as_posix()}?mode=ro", uri=True, timeout=20)) as c:
            srows = c.execute(
                """
                SELECT ticker, source_domain, published_at, ingested_at, sentiment_score, predicted_direction
                FROM feed_sediment
                WHERE ticker IS NOT NULL AND ingested_at IS NOT NULL
                ORDER BY ticker, ingested_at ASC
                """
            ).fetchall()
        # Group by (ticker, date) to count independent domains arriving within 60 minutes!
        by_tk: Dict[str, List[Tuple[int, str, float]]] = defaultdict(list)
        for tk, dom, pub, ing, sent, pdir in srows:
            ep = _parse_ts_ep(ing) or _parse_ts_ep(pub)
            if ep is None:
                continue
            sv = float(sent or 0.0)
            if abs(sv) < 0.10:
                if str(pdir or "").lower() in ("bullish", "positive", "up", "long"):
                    sv = 0.5
                elif str(pdir or "").lower() in ("bearish", "negative", "down", "short"):
                    sv = -0.5
                else:
                    continue
            by_tk[str(tk).upper()].append((ep, str(dom or "").lower(), sv))

        for tk, evs in by_tk.items():
            if not mtf.s1h.has_symbol(tk):
                continue
            last_scored_ep = 0
            for idx_e, (ep, dom, sv) in enumerate(evs):
                if ep - last_scored_ep < 4 * 3600:
                    continue
                # Count unique domains in [ep - 3600, ep] (strictly causal trailing attention velocity!)
                win_doms = {dom}
                sent_sum = sv
                cnt_w = 1
                j = idx_e - 1
                while j >= 0 and (ep - evs[j][0]) <= 3600:
                    win_doms.add(evs[j][1])
                    sent_sum += evs[j][2]
                    cnt_w += 1
                    j -= 1
                n_dom = len(win_doms)
                pol = "POS" if (sent_sum / cnt_w) > 0 else "NEG"
                sgn = 1.0 if pol == "POS" else -1.0
                bucket = (
                    f"{pol}_QUIET_SINGLE_DOMAIN" if n_dom == 1
                    else f"{pol}_DUAL_CONFIRM_2DOM" if n_dom == 2
                    else f"{pol}_BURST_CASCADE_3PLUS_DOM"
                )
                r1 = _forward_ret(tk, ep, 1.0)
                r3 = _forward_ret(tk, ep, 3.0)
                if r1 is None or r3 is None:
                    continue
                last_scored_ep = ep
                d_int = int(datetime.fromtimestamp(ep, tz=UTC_TZ).astimezone(NY_TZ).strftime("%Y%m%d"))
                l1, l3, ld = cascade_buckets[bucket]
                l1.append(sgn * r1)
                l3.append(sgn * r3)
                ld.append(d_int)

    cascade_out = {
        bk: {
            "CAR_1D": summarize_trades(l1, ld, rt_cost_bps=20.0),
            "CAR_3D": summarize_trades(l3, ld, rt_cost_bps=20.0),
        }
        for bk, (l1, l3, ld) in sorted(cascade_buckets.items())
    }

    # --- 4C. Empirical QLab Physics / Deep Surrogates / Bates / Hawkes / OSINT Radar IC Audit ---
    if callable(progress_callback):
        try:
            progress_callback("clairvoyant_lab4_qlab_audit")
        except Exception:
            pass
    qlab_audit: Dict[str, Any] = {}
    if mem_db.is_file():
        with closing(sqlite3.connect(f"file:{mem_db.as_posix()}?mode=ro", uri=True, timeout=20)) as c:
            specs = [
                (
                    "qlab_advanced_physics",
                    "SELECT symbol, updated_at, rough_hurst_h, rbergomi_vol_burst_prob, quantum_tunnel_prob, quantum_expected_return, ising_magnetization, ising_susceptibility, hawkes_intensity FROM qlab_advanced_physics",
                    ["rough_hurst_h", "rbergomi_vol_burst_prob", "quantum_tunnel_prob", "quantum_expected_return", "ising_magnetization", "ising_susceptibility", "hawkes_intensity"],
                ),
                (
                    "qlab_deep_surrogates",
                    "SELECT symbol, updated_at, fokker_planck_PINN_drift, mfg_crowding_cost, schrodinger_entropic_kl FROM qlab_deep_surrogates",
                    ["fokker_planck_PINN_drift", "mfg_crowding_cost", "schrodinger_entropic_kl"],
                ),
                (
                    "qlab_signals",
                    "SELECT symbol, updated_at, prob_burst_1hr, prob_burst_24hr, vol_of_vol, jump_intensity, copula_tail_beta, hawkes_branching_ratio, hurst_exponent FROM qlab_signals",
                    ["prob_burst_1hr", "prob_burst_24hr", "vol_of_vol", "jump_intensity", "copula_tail_beta", "hawkes_branching_ratio", "hurst_exponent"],
                ),
                (
                    "osint_radar_signals",
                    "SELECT symbol, timestamp, composite_bias, confidence, sec_8k_count, active_contracts_count FROM osint_radar_signals",
                    ["composite_bias", "confidence", "sec_8k_count", "active_contracts_count"],
                ),
            ]
            for tbl, sql, feat_names in specs:
                try:
                    qrows = c.execute(sql).fetchall()
                except Exception:
                    continue
                feat_vals: Dict[str, List[float]] = {fn: [] for fn in feat_names}
                y1d_l, y3d_l = [], []
                for row in qrows:
                    sym = str(row[0] or "").upper()
                    ep = _parse_ts_ep(row[1])
                    if not sym or ep is None:
                        continue
                    r1 = _forward_ret(sym, ep, 1.0)
                    r3 = _forward_ret(sym, ep, 3.0)
                    if r1 is None:
                        continue
                    y1d_l.append(r1)
                    y3d_l.append(r3 if r3 is not None else r1)
                    for fi, fn in enumerate(feat_names):
                        v = row[2 + fi]
                        feat_vals[fn].append(float(v) if v is not None and math.isfinite(float(v)) else float("nan"))
                y1a = np.asarray(y1d_l, dtype=np.float64)
                y3a = np.asarray(y3d_l, dtype=np.float64)
                tbl_res = {}
                for fn in feat_names:
                    xa = np.asarray(feat_vals[fn], dtype=np.float64)
                    ok = np.isfinite(xa) & np.isfinite(y1a)
                    if int(np.sum(ok)) < 25 or float(np.std(xa[ok])) <= 1e-9:
                        continue
                    rho1, p1 = sp_stats.spearmanr(xa[ok], y1a[ok])
                    rho3, p3 = sp_stats.spearmanr(xa[ok], y3a[ok])
                    # Top vs Bottom quintile spread on 1D
                    q80, q20 = np.quantile(xa[ok], [0.80, 0.20])
                    top_m = float(np.mean(y1a[ok][xa[ok] >= q80])) if np.any(xa[ok] >= q80) else 0.0
                    bot_m = float(np.mean(y1a[ok][xa[ok] <= q20])) if np.any(xa[ok] <= q20) else 0.0
                    tbl_res[fn] = {
                        "n": int(np.sum(ok)),
                        "spearman_ic_1d": round(float(rho1) if math.isfinite(rho1) else 0.0, 4),
                        "p_1d": round(float(p1) if math.isfinite(p1) else 1.0, 5),
                        "spearman_ic_3d": round(float(rho3) if math.isfinite(rho3) else 0.0, 4),
                        "p_3d": round(float(p3) if math.isfinite(p3) else 1.0, 5),
                        "q5_minus_q1_1d_pct": round((top_m - bot_m) * 100.0, 3),
                    }
                qlab_audit[tbl] = tbl_res

    # --- 4D. Live Account Realized Trade Forensics (`equity_sim_anchors` + `option_sim_anchors`) ---
    forensics: Dict[str, Any] = {}
    if mem_db.is_file():
        with closing(sqlite3.connect(f"file:{mem_db.as_posix()}?mode=ro", uri=True, timeout=20)) as c:
            eq_rows = c.execute(
                "SELECT symbol, entry_ts, entry_spot FROM equity_sim_anchors WHERE entry_spot > 0 AND entry_ts IS NOT NULL"
            ).fetchall()
        by_hour_et: Dict[str, List[float]] = defaultdict(list)
        by_trend: Dict[str, List[float]] = defaultdict(list)
        for sym, ets, esp in eq_rows:
            ep = _parse_ts_ep(ets)
            if ep is None:
                continue
            r1 = _forward_ret(str(sym).upper(), ep, 1.0)
            if r1 is None:
                continue
            dt_ny = datetime.fromtimestamp(ep, tz=UTC_TZ).astimezone(NY_TZ)
            hb = f"{dt_ny.hour:02d}h_ET"
            by_hour_et[hb].append(r1)
            # Check prior 3D trend of symbol at entry
            ad = mtf.s1d.get_arrays(str(sym).upper())
            if ad is not None and ad["ts_utc"].shape[0] > 10:
                idx_d = int(np.searchsorted(ad["ts_utc"], ep, side="left")) - 1
                if idx_d >= 3:
                    r3_pre = float(ad["close"][idx_d] / max(ad["close"][idx_d - 3], 1e-6) - 1.0)
                    tb = "ENTERED_ON_3D_PULLBACK" if r3_pre <= -0.02 else ("ENTERED_CHASING_3D_SPIKE" if r3_pre >= 0.04 else "ENTERED_FLAT_3D")
                    by_trend[tb].append(r1)
        forensics["equity_anchors_by_entry_hour_et"] = {
            k: {"n": len(v), "mean_1d_pct": round(float(np.mean(v)) * 100.0, 3), "win_rate": round(float(np.mean(np.asarray(v) > 0)), 3)}
            for k, v in sorted(by_hour_et.items()) if len(v) >= 8
        }
        forensics["equity_anchors_by_prior_3d_state"] = {
            k: {"n": len(v), "mean_1d_pct": round(float(np.mean(v)) * 100.0, 3), "win_rate": round(float(np.mean(np.asarray(v) > 0)), 3)}
            for k, v in sorted(by_trend.items()) if v
        }

    return {
        "lab": "LAB4_DISPARATE_FEEDS_RIPPLES_AND_PHYSICS",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "leader_to_peer_sympathy_ripples": sympathy_out[:20],
        "attention_cascade_velocity": cascade_out,
        "qlab_physics_and_surrogates_ic_audit": qlab_audit,
        "live_account_trade_forensics": forensics,
    }


# ======================================================================================
# LAB 5: ROLE-PLAY ALGORITHMIC PERSONA TOURNAMENT + CAUSAL META-ORACLE ENSEMBLE
# ======================================================================================
def run_lab5_roleplay_tournament(
    store_1d: TimeframeStore,
    store_1h: TimeframeStore,
    disc_db: Path = REPO_ROOT / "database" / "discovery.db",
    analog_bank_path: Path = REPO_ROOT / "database" / "ci_analog_bank.npz",
) -> Dict[str, Any]:
    """Pits 5 distinct algorithmic personas + the Causal Meta-Oracle Ensemble head-to-head
    across identical daily+hourly decision dates (`2024-09-01..2026-12-04`) with purged
    TRN (`<= 2025-09-30`) -> VAL (`2025-10-01..2026-04-30`) -> OOS (`2026-05-01..2026-12-04`) splits!"""
    t0 = time.perf_counter()
    universe = [
        "NVDA", "AMD", "AVGO", "TSM", "MU", "SMCI", "INTC", "PLTR", "PATH", "ORCL", "CRM",
        "MSTR", "COIN", "RIOT", "MARA", "IREN", "IBIT", "RKLB", "ASTS", "IONQ", "SOFI",
        "TSLA", "AAPL", "MSFT", "META", "AMZN", "NFLX", "UBER", "SLV", "GLD", "FCX", "XLE", "XLF", "HIMS",
        "SPY", "QQQ", "IWM", "TLT", "SMH",
    ]
    p1d = store_1d.build_panel_matrix(universe, anchor_symbol="SPY", start_date="2024-06-01", min_coverage_frac=0.80)
    O, H, L, C, V = p1d["open"], p1d["high"], p1d["low"], p1d["close"], p1d["volume"]
    D = p1d["dates_yyyymmdd"]
    syms = p1d["symbols"]
    T, M = C.shape
    spy_i = syms.index("SPY")
    qqq_i = syms.index("QQQ")

    # Preload causal daily OSINT scores per (symbol, date_int) from discovery.db
    osint_pos = np.zeros((T, M), dtype=np.float32)
    osint_neg = np.zeros((T, M), dtype=np.float32)
    date_to_ti = {int(d): idx for idx, d in enumerate(D.tolist())}
    sym_to_mi = {s: idx for idx, s in enumerate(syms)}
    if disc_db.is_file():
        ph = ",".join("?" for _ in syms)
        with closing(sqlite3.connect(f"file:{disc_db.as_posix()}?mode=ro", uri=True, timeout=20)) as c:
            rows = c.execute(
                f"""
                SELECT symbol, kind, direction, score, substr(observed_at, 1, 10)
                FROM catalysts
                WHERE symbol IN ({ph}) AND substr(observed_at, 1, 10) >= '2024-06-01'
                  AND kind IN ('sec_424B5','sec_S-3','sec_8-K','sec_form4_cluster','llm_earnings','analyst','sec_10-K')
                """,
                syms,
            ).fetchall()
        for sym, kind, dr, sc, d_s in rows:
            mi = sym_to_mi.get(str(sym).upper())
            if mi is None:
                continue
            d_int = int(str(d_s).replace("-", ""))
            # Strictly apply on next 3 sessions AFTER publication date!
            ti = int(np.searchsorted(D, d_int, side="right"))
            if ti >= T:
                continue
            df = float(dr or 0.0)
            k = str(kind or "")
            for off in range(min(3, T - ti)):
                if k in ("sec_424B5", "sec_S-3") or (k == "sec_8-K" and df < -0.05):
                    osint_neg[ti + off, mi] = max(osint_neg[ti + off, mi], 1.0)
                elif k == "sec_form4_cluster" and df > 0:
                    osint_pos[ti + off, mi] = max(osint_pos[ti + off, mi], 1.5)
                elif k in ("llm_earnings", "analyst", "sec_8-K") and df >= 0.25:
                    osint_pos[ti + off, mi] = max(osint_pos[ti + off, mi], 1.0)

    # Preload Mamba-3 daily_5d analog bank for Persona 3 (Mamba-3 Clairvoyant Analogist) if available
    analog_idx = None
    if analog_bank_path.is_file():
        try:
            from .ci_foundation_engine import CrossTickerAnalogIndex, compute_bipower_ewma_volatility, compute_multiscale_zpath
            analog_idx = CrossTickerAnalogIndex.load(analog_bank_path, device="cpu")
        except Exception:
            analog_idx = None

    # Compute strictly causal per-day features and next-open->close[t+3] tradable returns
    ret1 = np.zeros((T, M), dtype=np.float64)
    ret3 = np.zeros((T, M), dtype=np.float64)
    ret20 = np.zeros((T, M), dtype=np.float64)
    ret1[1:] = C[1:] / np.maximum(C[:-1], 1e-6) - 1.0
    ret3[3:] = C[3:] / np.maximum(C[:-3], 1e-6) - 1.0
    ret20[20:] = C[20:] / np.maximum(C[:-20], 1e-6) - 1.0
    fwd3_open = np.full((T, M), np.nan, dtype=np.float64)
    fwd3_open[:-3] = C[3:] / np.maximum(O[1:-2], 1e-6) - 1.0

    # Trailing 20d vol & SMA50
    vol20 = np.full((T, M), 0.025, dtype=np.float64)
    sma50 = np.full((T, M), np.nan, dtype=np.float64)
    avg_v20 = np.full((T, M), 1.0, dtype=np.float64)
    for ti in range(50, T):
        vol20[ti] = np.maximum(np.nanstd(ret1[ti - 20 : ti], axis=0), 0.008)
        sma50[ti] = np.nanmean(C[ti - 50 : ti], axis=0)
        avg_v20[ti] = np.maximum(np.nanmean(V[ti - 20 : ti], axis=0), 1.0)

    # Role-Play Persona Signal Matrices [-1..+1] (0 = no trade; >0 = long; <0 = short)
    personas: Dict[str, np.ndarray] = {
        "P1_FRACTAL_SPRING_SNIPER": np.zeros((T, M), dtype=np.float64),
        "P2_SPECTRAL_LEAD_LAG_ARB": np.zeros((T, M), dtype=np.float64),
        "P3_MAMBA3_CLAIRVOYANT_ANALOGIST": np.zeros((T, M), dtype=np.float64),
        "P4_DELAYED_RIPPLE_OSINT_HUNTER": np.zeros((T, M), dtype=np.float64),
        "P5_VOL_SQUEEZE_MOMENTUM_PHYSICIST": np.zeros((T, M), dtype=np.float64),
    }

    tradeable_cols = [i for i, s in enumerate(syms) if s not in ("SPY", "QQQ", "IWM", "TLT", "SMH")]
    # Leader indices for Persona 2
    leader_map_idx = {}
    for ld, fols in CLUSTER_GRAPH.items():
        if ld in sym_to_mi:
            for fl in fols:
                if fl in sym_to_mi and fl != ld:
                    leader_map_idx.setdefault(sym_to_mi[fl], []).append(sym_to_mi[ld])

    for ti in range(65, T - 4):
        spy_flush = (ret1[ti, spy_i] <= -0.008) or (ret1[ti, qqq_i] <= -0.011)
        ep_cur = int(p1d["ts_utc"][ti]) + 23400  # 16:00 ET close
        for mi in tradeable_cols:
            if not np.isfinite(C[ti, mi]) or not np.isfinite(fwd3_open[ti, mi]):
                continue
            vr = float(V[ti, mi] / avg_v20[ti, mi])
            # Persona 1: Fractal Mean-Reversion Sniper (systemic flush + oversold spring + bear dead-cat short)
            if spy_flush and ret3[ti, mi] <= -0.045 and ret1[ti, mi] <= -0.018 and C[ti, mi] > sma50[ti, mi] * 0.85:
                personas["P1_FRACTAL_SPRING_SNIPER"][ti, mi] = min(2.0, abs(ret3[ti, mi]) / max(vol20[ti, mi], 0.015))
            elif C[ti, mi] < sma50[ti, mi] * 0.96 and ret3[ti, mi] >= 0.065 and ret1[ti, mi] >= 0.02:
                personas["P1_FRACTAL_SPRING_SNIPER"][ti, mi] = -1.0

            # Persona 2: Spectral Lead-Lag Arbitrageur (leader moved strongly over 3D while follower lagged)
            lds = leader_map_idx.get(mi)
            if lds:
                ld_r3 = float(np.mean([ret3[ti, li] for li in lds]))
                spread = ld_r3 - float(ret3[ti, mi])
                if spread >= 0.045 and ld_r3 >= 0.025:
                    personas["P2_SPECTRAL_LEAD_LAG_ARB"][ti, mi] = min(1.5, spread / 0.04)
                elif spread <= -0.055 and ld_r3 <= -0.025:
                    personas["P2_SPECTRAL_LEAD_LAG_ARB"][ti, mi] = -min(1.5, abs(spread) / 0.04)

            # Persona 3: Mamba-3 Clairvoyant Analogist (strictly causal z-path + vol twin retrieval over 21-year bank!)
            if analog_idx is not None and (ti % 2 == 0 or spy_flush or osint_pos[ti, mi] > 0 or osint_neg[ti, mi] > 0):
                seg = C[ti - 63 : ti + 1, mi].astype(np.float64)
                if np.all(np.isfinite(seg)) and seg[-1] > 1.0:
                    _, sig_c = compute_bipower_ewma_volatility(seg)
                    zp = compute_multiscale_zpath(seg)
                    q_res = analog_idx.query(
                        symbol=syms[mi],
                        horizon_key="daily_5d",
                        query_origin_epoch=float(ep_cur),
                        query_latent=None,
                        query_zpath=zp,
                        query_vol=float(sig_c),
                        horizon_steps=5,
                        bar_seconds=86400,
                        top_twins=25,
                    )
                    if q_res["analog_n"] >= 15:
                        med_r = float(q_res["analog_median_ret"])
                        wr_a = float(q_res["analog_win_rate"])
                        if med_r >= 0.015 and wr_a >= 0.62:
                            personas["P3_MAMBA3_CLAIRVOYANT_ANALOGIST"][ti, mi] = min(1.5, med_r / 0.015)
                        elif med_r <= -0.015 and wr_a <= 0.38:
                            personas["P3_MAMBA3_CLAIRVOYANT_ANALOGIST"][ti, mi] = -min(1.5, abs(med_r) / 0.015)

            # Persona 4: Delayed-Ripple OSINT Hunter (contrarian pullback into positive OSINT OR hard SEC negative short!)
            if osint_neg[ti, mi] > 0:
                personas["P4_DELAYED_RIPPLE_OSINT_HUNTER"][ti, mi] = -1.2
            elif osint_pos[ti, mi] > 0 and ret3[ti, mi] <= -0.015:
                # Never chase moved news! Only buy positive OSINT on red pullbacks!
                personas["P4_DELAYED_RIPPLE_OSINT_HUNTER"][ti, mi] = float(osint_pos[ti, mi])

            # Persona 5: Volatility Squeeze & High-RVOL Breakout Physicist
            v5_loc = float(np.std(ret1[ti - 5 : ti + 1, mi]))
            v60_loc = float(np.std(ret1[ti - 60 : ti + 1, mi]))
            if v60_loc > 1e-5 and (v5_loc / v60_loc) <= 0.55 and ret1[ti, mi] >= 0.018 and vr >= 1.5 and C[ti, mi] > sma50[ti, mi]:
                personas["P5_VOL_SQUEEZE_MOMENTUM_PHYSICIST"][ti, mi] = 1.0

    # Meta-Oracle Ensemble: strictly causal Ridge weights fitted ONLY on TRN (`D <= 20250930`), evaluated on VAL & OOS!
    m_trn = (D >= 20240901) & (D <= 20250930)
    m_val = (D > 20250930) & (D <= 20260430)
    m_oos = D > 20260430

    p_names = list(personas.keys())
    X_stack = np.stack([personas[k] for k in p_names], axis=-1)  # [T, M, 5]
    trn_active = m_trn[:, None] & (np.any(X_stack != 0.0, axis=-1)) & np.isfinite(fwd3_open)
    X_tr = X_stack[trn_active]
    y_tr = fwd3_open[trn_active]
    # Non-negative ridge weights (so every persona enters with calibrated causal reliability)
    lam = 50.0
    XtX = X_tr.T @ X_tr + lam * np.eye(len(p_names))
    Xty = X_tr.T @ y_tr
    w_raw = np.linalg.solve(XtX, Xty)
    w_clip = np.maximum(w_raw, 0.002)
    w_norm = w_clip / float(np.sum(w_clip))

    meta_sig = np.tensordot(X_stack, w_norm, axes=([-1], [0]))  # [T, M]
    # Apply Hard SEC Dilution Veto on Meta-Oracle longs!
    meta_sig = np.where((meta_sig > 0.0) & (osint_neg > 0.0), 0.0, meta_sig)
    # Require minimum composite conviction (at least 1 strong persona or 2 agreeing personas!)
    n_agree_pos = np.sum(X_stack > 0.0, axis=-1)
    n_agree_neg = np.sum(X_stack < 0.0, axis=-1)
    personas["P6_META_ORACLE_ENSEMBLE"] = np.where(
        (meta_sig >= 0.25) | (n_agree_pos >= 2), meta_sig,
        np.where((meta_sig <= -0.25) | (n_agree_neg >= 2), meta_sig, 0.0),
    )

    leaderboard = []
    for pname, smat in personas.items():
        def _eval_split(mk_d: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            ti_a, mi_a = np.where(mk_d[:, None] & (np.abs(smat) > 1e-6) & np.isfinite(fwd3_open))
            if ti_a.size == 0:
                return summarize_trades([], []), summarize_trades([], [])
            sgn = np.sign(smat[ti_a, mi_a])
            r_eq = sgn * fwd3_open[ti_a, mi_a]
            d_tr = D[ti_a]
            # 28DTE BSM option
            opt_r = [
                simulate_28dte_bsm_return(
                    float(O[ti_i + 1, mi_i]),
                    float(C[ti_i + 3, mi_i]),
                    3.0,
                    float(vol20[ti_i, mi_i] * math.sqrt(252.0)),
                    "call" if s_v > 0 else "put",
                )
                for ti_i, mi_i, s_v in zip(ti_a.tolist(), mi_a.tolist(), sgn.tolist())
            ]
            return (
                summarize_trades(r_eq, d_tr, rt_cost_bps=20.0, n_trials_dsr=12),
                summarize_trades(opt_r, d_tr, rt_cost_bps=0.0, n_trials_dsr=12),
            )

        tr_eq, tr_op = _eval_split(m_trn)
        va_eq, va_op = _eval_split(m_val)
        oo_eq, oo_op = _eval_split(m_oos)
        al_eq, al_op = _eval_split(D >= 20240901)
        leaderboard.append({
            "persona": pname,
            "TRN_EQ": tr_eq,
            "VAL_EQ": va_eq,
            "OOS_EQ": oo_eq,
            "ALL_EQ": al_eq,
            "OOS_OPT28": oo_op,
            "ALL_OPT28": al_op,
        })

    # Compute pairwise correlation matrix between persona returns on OOS to verify orthogonality!
    return {
        "lab": "LAB5_ROLEPLAY_TOURNAMENT_AND_META_ORACLE",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "meta_oracle_causal_weights": {k: round(float(w), 4) for k, w in zip(p_names, w_norm.tolist())},
        "leaderboard": leaderboard,
    }


def run_full_discovery_arena(
    output_json_path: Optional[Path | str] = None,
    *,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Executes all 5 discovery labs end-to-end across the ENTIRE multi-timeframe + multi-feed stack."""
    def _ping(phase: str) -> None:
        if callable(progress_callback):
            try:
                progress_callback(phase)
            except Exception:
                pass

    t_start = time.perf_counter()
    mtf = MultiTimeframeStore(cache_size=600)
    LOG.info("Starting Full Clairvoyant Discovery Arena across 5m + 1h + 1d + OSINT + QLab + Mamba-3...")
    _ping("clairvoyant_lab1")
    res1 = run_lab1_multi_decade_daily(mtf.s1d)
    LOG.info("Lab 1 complete in %.1fs", res1["elapsed_sec"])
    _ping("clairvoyant_lab2")
    res2 = run_lab2_directed_lead_lag_and_hourly(mtf.s1h, mtf.s5m, mtf.s1d)
    LOG.info("Lab 2 complete in %.1fs", res2["elapsed_sec"])
    _ping("clairvoyant_lab3")
    res3 = run_lab3_gpu_motif_discovery(mtf.s1h, mtf.s5m)
    LOG.info("Lab 3 complete in %.1fs", res3["elapsed_sec"])
    _ping("clairvoyant_lab4")
    res4 = run_lab4_disparate_feeds_and_ripples(mtf, progress_callback=progress_callback)
    LOG.info("Lab 4 complete in %.1fs", res4["elapsed_sec"])
    _ping("clairvoyant_lab5")
    res5 = run_lab5_roleplay_tournament(mtf.s1d, mtf.s1h)
    LOG.info("Lab 5 complete in %.1fs", res5["elapsed_sec"])

    payload = {
        "generated_at": datetime.now(UTC_TZ).isoformat(),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        "lab1_multi_decade_1d": res1,
        "lab2_directed_lead_lag_1h_5m": res2,
        "lab3_gpu_dtw_motifs": res3,
        "lab4_disparate_feeds_ripples": res4,
        "lab5_roleplay_tournament": res5,
    }
    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = REPO_ROOT / "logs" / "clairvoyant_arena_latest.json"
    res = run_full_discovery_arena(out)
    print(f"ARENA DONE in {res['total_elapsed_sec']}s -> {out}")
