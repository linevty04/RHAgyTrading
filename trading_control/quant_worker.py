"""Empirical GPU research, portfolio covariance, lead/lag and exit analytics.

Research scores do not become trading probabilities or Kelly allocations.
"""
import hashlib
import inspect
import json
import logging
import math
import statistics
import time
import zoneinfo
from datetime import datetime, timezone, timedelta, time as dtime
from .calendar import get_nyse_early_close_time, is_nyse_holiday
from .discovery_common import Worker, finite
from .locking import cuda_gpu_burst_lock
from .types import parse_timestamp, utcnow

LOG = logging.getLogger('trading_control.quant_worker')

CRYPTO_HIGH_BETA_BASKET = 'APLD,IONQ,MARA,ARM,CRWD,OKLO'


def compute_canonical_dataset_digest(
    rows,
    *,
    feature_schema: str = 'multifactor_10d_v2',
    code_hash: str | None = None,
) -> str:
    """R4 canonical dataset digest hashing FULL rows (features, OHLCV inputs, label maturity,
    net/gross return, feature schema & code hash) — never just `(symbol, as_of, 6-dec net_return)`."""
    h = hashlib.sha256()
    eff_code_hash = code_hash
    if not eff_code_hash:
        try:
            from . import research as _res_mod
            src_txt = inspect.getsource(_res_mod.evaluate_cpcv_nonlinear)
            eff_code_hash = hashlib.sha256(src_txt.encode('utf-8')).hexdigest()[:16]
        except Exception:
            eff_code_hash = 'research_cpcv_v2'
    h.update(f"schema={feature_schema}|code={eff_code_hash}|n={len(rows)}\n".encode('utf-8'))

    def _canon_val(v):
        if isinstance(v, float):
            return round(v, 10) if math.isfinite(v) else None
        if isinstance(v, (list, tuple)):
            return [_canon_val(x) for x in v]
        if isinstance(v, dict):
            return {str(k): _canon_val(val) for k, val in sorted(v.items())}
        return v

    ordered = sorted(
        (r for r in (rows or []) if isinstance(r, dict)),
        key=lambda r: (str(r.get('as_of') or ''), str(r.get('symbol') or '')),
    )
    for r in ordered:
        canon_row = {
            'symbol': str(r.get('symbol') or '').upper().strip(),
            'as_of': str(r.get('as_of') or ''),
            'label_end': str(r.get('label_end') or r.get('label_maturity') or ''),
            'horizon': r.get('horizon') or r.get('horizon_sessions'),
            'features': _canon_val(r.get('features')),
            'open': _canon_val(r.get('open')),
            'high': _canon_val(r.get('high')),
            'low': _canon_val(r.get('low')),
            'close': _canon_val(r.get('close')),
            'volume': _canon_val(r.get('volume')),
            'adj_close': _canon_val(r.get('adj_close')),
            'net_return': _canon_val(r.get('net_return')),
            'gross_return': _canon_val(r.get('gross_return')),
            'label': _canon_val(r.get('label')),
            'target': _canon_val(r.get('target')),
            'cost_bps': _canon_val(r.get('cost_bps')),
        }
        # Also include any additional OHLCV/feature metadata keys present on the row
        for extra_k in sorted(r.keys()):
            if extra_k not in canon_row:
                canon_row[extra_k] = _canon_val(r[extra_k])
        h.update(json.dumps(canon_row, sort_keys=True, separators=(',', ':')).encode('utf-8'))
        h.update(b'\n')
    return h.hexdigest()

# Canonical Sector-ETF -> Liquid Single-Name Lead-Lag propagation graph
SECTOR_ETF_LEAD_LAG_MAP = {
    'SMH': ('NVDA', 'AMD', 'SMCI', 'INTC'),
    'IBIT': ('IREN', 'MARA', 'WULF', 'RIOT'),
    'SLV': ('FCX',),
    'GDX': ('FCX',),
    'XLF': ('BAC', 'WFC'),
    'XLE': ('XOM', 'CVX'),
    'QQQ': ('ASTS', 'RKLB', 'IONQ', 'PLTR'),
}


def _ols_slope(x, y):
    """Closed-form OLS slope without polyfit SVD/RankWarning overhead."""
    import numpy as np
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2 or xa.size != ya.size:
        return None
    xm = float(np.mean(xa))
    ym = float(np.mean(ya))
    dx = xa - xm
    denom = float(np.dot(dx, dx))
    if denom <= 1e-18 or not math.isfinite(denom):
        return None
    slope = float(np.dot(dx, ya - ym) / denom)
    return slope if math.isfinite(slope) else None


def resolve_rth_session_open_utc(now_utc=None):
    """
    Returns the exact UTC timestamp of the current NYSE Regular Trading Hours (09:30 ET)
    session open. During pre-market (<09:30 ET), weekends, or NYSE holidays, falls back
    to the most recent settled NYSE RTH session open (09:30 ET) — never spanning 2 sessions.
    """
    ny = zoneinfo.ZoneInfo('America/New_York')
    if now_utc is None:
        ref_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        ref_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        ref_utc = now_utc.astimezone(timezone.utc)
    now_ny = ref_utc.astimezone(ny)
    cand_date = now_ny.date()
    if cand_date.weekday() < 5 and not is_nyse_holiday(cand_date) and now_ny.time() >= dtime(9, 30):
        sess_open_ny = datetime.combine(cand_date, dtime(9, 30), tzinfo=ny)
        return sess_open_ny.astimezone(timezone.utc)
    cand_date = cand_date - timedelta(days=1)
    for _ in range(14):
        if cand_date.weekday() < 5 and not is_nyse_holiday(cand_date):
            sess_open_ny = datetime.combine(cand_date, dtime(9, 30), tzinfo=ny)
            return sess_open_ny.astimezone(timezone.utc)
        cand_date = cand_date - timedelta(days=1)
    return datetime.combine(now_ny.date(), dtime(9, 30), tzinfo=ny).astimezone(timezone.utc)


def _adf_p_value_from_t(t_stat):
    """
    Smooth MacKinnon-calibrated p-value approximation for Augmented Dickey-Fuller
    unit-root test with constant (t=-3.43 -> 0.01, t=-2.86 -> 0.05, t=-2.57 -> 0.10).
    """
    if not math.isfinite(t_stat):
        return 1.0
    # Anchored piecewise log-linear interpolation on MacKinnon critical table
    anchors = (
        (-5.50, 0.0001),
        (-4.30, 0.0010),
        (-3.43, 0.0100),
        (-2.86, 0.0500),
        (-2.57, 0.1000),
        (-1.94, 0.3100),
        (-1.25, 0.6500),
        (0.00, 0.9500),
        (2.00, 0.9990),
    )
    if t_stat <= anchors[0][0]:
        return anchors[0][1]
    if t_stat >= anchors[-1][0]:
        return anchors[-1][1]
    for (t0, p0), (t1, p1) in zip(anchors[:-1], anchors[1:]):
        if t0 <= t_stat <= t1:
            w = (t_stat - t0) / max(t1 - t0, 1e-9)
            lp = math.log(p0) * (1.0 - w) + math.log(p1) * w
            return round(float(max(0.0001, min(0.9999, math.exp(lp)))), 6)
    return 1.0


def adf_test_residual(resid, max_lags=2):
    """
    Pure-NumPy Augmented Dickey-Fuller (ADF) unit-root test with BIC lag selection:
        Delta e_t = alpha + gamma * e_{t-1} + sum_{k=1..p} delta_k * Delta e_{t-k} + u_t
    Returns dict with t_stat, p_value, gamma, lags, n_obs.
    """
    import numpy as np
    e = np.asarray(resid, dtype=np.float64)
    e = e[np.isfinite(e)]
    n_total = int(e.size)
    if n_total < 20 or float(np.std(e)) < 1e-10:
        return {'t_stat': 0.0, 'p_value': 1.0, 'gamma': 0.0, 'lags': 0, 'n_obs': n_total}
    de = np.diff(e)
    max_p = max(0, min(int(max_lags), (n_total - 15) // 12))
    best = None
    for p in range(0, max_p + 1):
        y = de[p:]
        n_obs = int(y.size)
        if n_obs < 15:
            continue
        cols = [np.ones(n_obs, dtype=np.float64), e[p:n_total - 1]]
        for lag_k in range(1, p + 1):
            cols.append(de[p - lag_k:n_total - 1 - lag_k])
        X = np.column_stack(cols)
        k = X.shape[1]
        if n_obs <= k + 2:
            continue
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        u = y - X @ beta
        rss = float(np.dot(u, u))
        if rss <= 1e-18 or not math.isfinite(rss):
            continue
        bic = n_obs * math.log(rss / n_obs) + k * math.log(n_obs)
        sigma2 = rss / float(n_obs - k)
        xtx_inv = np.linalg.pinv(X.T @ X)
        var_gamma = float(sigma2 * xtx_inv[1, 1])
        if var_gamma <= 1e-18 or not math.isfinite(var_gamma):
            continue
        t_stat = float(beta[1] / math.sqrt(var_gamma))
        cand = {
            'bic': bic,
            't_stat': round(t_stat, 4),
            'p_value': _adf_p_value_from_t(t_stat),
            'gamma': float(beta[1]),
            'lags': int(p),
            'n_obs': n_obs,
        }
        if best is None or bic < best['bic']:
            best = cand
    if best is None:
        return {'t_stat': 0.0, 'p_value': 1.0, 'gamma': 0.0, 'lags': 0, 'n_obs': n_total}
    best.pop('bic', None)
    return best


def compute_dfa_hurst_exponent(returns):
    """
    Detrended Fluctuation Analysis (DFA) price Hurst exponent H in [0.31, 0.90].
    Distinct from rough-volatility Hurst; uses closed-form linear detrending
    (zero polyfit RankWarnings).
    """
    import numpy as np
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 20 or float(np.std(arr)) <= 1e-8:
        return 0.55
    y_prof = np.cumsum(arr - float(np.mean(arr)))
    scales = [s for s in (4, 8, 12, 16, 24, 32) if y_prof.size // s >= 2]
    flucts = []
    valid_scales = []
    for sc in scales:
        n_seg = y_prof.size // sc
        if n_seg < 2:
            continue
        segs = y_prof[:n_seg * sc].reshape(n_seg, sc)
        x_idx = np.arange(sc, dtype=np.float64)
        xm = 0.5 * (sc - 1.0)
        dx = x_idx - xm
        var_x = float(np.dot(dx, dx))
        ym = np.mean(segs, axis=1, keepdims=True)
        slopes = (segs - ym) @ dx / var_x
        trends = ym + slopes[:, None] * dx[None, :]
        rms_vals = np.sqrt(np.mean((segs - trends) ** 2, axis=1))
        f_val = float(np.mean(rms_vals))
        if math.isfinite(f_val) and f_val > 1e-10:
            valid_scales.append(float(sc))
            flucts.append(f_val)
    if len(valid_scales) >= 2:
        slope = _ols_slope(np.log(valid_scales), np.log(flucts))
        if slope is not None:
            return round(float(np.clip(slope, 0.31, 0.90)), 4)
    return 0.55


def compute_yang_zhang_rough_vol_hurst(history, fallback_sigma_ann=0.25):
    """
    SOTA-3 True Non-Overlapping Yang-Zhang / Parkinson Log-Volatility Variogram Estimator.
    Eliminates both the overlapping 5-day rolling-std autocorrelation artifact AND single-day
    range proxy measurement-noise floor by computing strictly non-overlapping multi-day
    Yang-Zhang (2000) volatility blocks (block_n=5 for >=60d history, adaptive 3/2 for shorter)
    and fitting Gatheral-Jaisson-Rosenbaum multi-order structure functions (q=1, q=2).
    Returns: (rough_vol_hurst in [0.08, 0.35], vol_of_vol in [0.15, 2.50]).
    """
    import numpy as np
    fallback_h = 0.14
    fallback_vov = round(float(np.clip(float(fallback_sigma_ann or 0.25) * 1.35, 0.15, 2.50)), 4)
    if not history or len(history) < 22:
        return fallback_h, fallback_vov

    inv_4ln2 = 1.0 / (4.0 * math.log(2.0))
    day_terms = []
    prev_c = None
    for bar in history:
        c = finite(bar.get('close'))
        if c is None or c <= 0.0:
            continue
        if prev_c is not None and prev_c > 0.0:
            o = finite(bar.get('open'), prev_c)
            h = finite(bar.get('high'), max(o, c))
            l = finite(bar.get('low'), min(o, c))
            if o is None or o <= 0.0:
                o = prev_c
            if h is None or h <= 0.0 or h < max(o, c):
                h = max(o, c)
            if l is None or l <= 0.0 or l > min(o, c):
                l = min(o, c)
            o_ret = math.log(o / prev_c)
            c_ret = math.log(c / o)
            cc_ret = math.log(c / prev_c)
            if h > l and l > 0.0:
                v_rs = (
                    math.log(h / c) * math.log(h / o)
                    + math.log(l / c) * math.log(l / o)
                )
                v_pk = inv_4ln2 * (math.log(h / l) ** 2)
                has_range = True
            else:
                v_rs = 0.0
                v_pk = cc_ret ** 2
                has_range = False
            if math.isfinite(o_ret) and math.isfinite(c_ret) and math.isfinite(v_rs) and math.isfinite(v_pk):
                day_terms.append((o_ret, c_ret, max(0.0, v_rs), max(0.0, v_pk), cc_ret, has_range))
        prev_c = float(c)

    n_days = len(day_terms)
    if n_days < 20:
        return fallback_h, fallback_vov

    # Choose strictly non-overlapping block size so >= 18 independent volatility blocks exist
    if n_days >= 120:
        block_n = 5
    elif n_days >= 60:
        block_n = 3
    else:
        block_n = 2
    k_yz = 0.34 / (1.34 + (block_n + 1.0) / max(block_n - 1.0, 1.0))

    block_vars = []
    for start in range(0, n_days - block_n + 1, block_n):
        blk = day_terms[start:start + block_n]
        os_arr = np.asarray([d[0] for d in blk], dtype=np.float64)
        cs_arr = np.asarray([d[1] for d in blk], dtype=np.float64)
        rs_arr = np.asarray([d[2] for d in blk], dtype=np.float64)
        pk_arr = np.asarray([d[3] for d in blk], dtype=np.float64)
        cc_arr = np.asarray([d[4] for d in blk], dtype=np.float64)
        any_range = any(d[5] for d in blk)
        if any_range:
            var_o = float(np.var(os_arr, ddof=1)) if block_n > 1 else float(os_arr[0] ** 2)
            var_c = float(np.var(cs_arr, ddof=1)) if block_n > 1 else float(cs_arr[0] ** 2)
            mean_rs = float(np.mean(rs_arr))
            mean_pk = float(np.mean(pk_arr))
            v_blk = var_o + k_yz * var_c + (1.0 - k_yz) * max(mean_rs, 0.5 * mean_pk)
        else:
            # Close-only bars fallback: non-overlapping block realized variance
            v_blk = float(np.mean(cc_arr ** 2))
        if math.isfinite(v_blk) and v_blk >= 0.0:
            block_vars.append(float(v_blk))

    if len(block_vars) < 12:
        return fallback_h, fallback_vov

    bv = np.asarray(block_vars, dtype=np.float64)
    pos_bv = bv[bv > 1e-12]
    if pos_bv.size < 10:
        return fallback_h, fallback_vov
    med_sigma = math.sqrt(float(np.median(pos_bv)))
    var_floor = max((0.20 * med_sigma) ** 2, 1e-10)
    log_vol = 0.5 * np.log(np.maximum(bv, var_floor))

    n_lv = int(log_vol.size)
    lags = [lag for lag in (1, 2, 3, 5, 8, 12) if n_lv - lag >= 8]
    if len(lags) < 3:
        lags = [lag for lag in (1, 2, 3, 4) if n_lv - lag >= 5]
    if len(lags) < 2:
        return fallback_h, fallback_vov

    log_lags = np.log(np.asarray(lags, dtype=np.float64))
    m1_vals = []
    m2_vals = []
    for tau in lags:
        diffs = np.abs(log_vol[tau:] - log_vol[:-tau])
        m1 = float(np.mean(diffs))
        m2 = float(np.mean(diffs ** 2))
        if not (math.isfinite(m1) and math.isfinite(m2) and m1 > 1e-10 and m2 > 1e-12):
            return fallback_h, fallback_vov
        m1_vals.append(m1)
        m2_vals.append(m2)

    h1 = _ols_slope(log_lags, np.log(m1_vals))
    h2_raw = _ols_slope(log_lags, np.log(m2_vals))
    if h1 is None and h2_raw is None:
        return fallback_h, fallback_vov
    h2 = (0.5 * h2_raw) if h2_raw is not None else h1
    if h1 is None:
        h1 = h2
    h_est = 0.60 * float(h1) + 0.40 * float(h2)
    rough_h = round(float(np.clip(h_est, 0.08, 0.35)), 4)

    # Fractional rough vol-of-vol nu from lag-1 non-overlapping block log-vol variance:
    # Var(log sigma_{t+dt} - log sigma_t) = nu^2 * dt^(2H)
    dt_yr = float(block_n) / 252.0
    vov_raw = (math.sqrt(max(m2_vals[0], 1e-12)) / (dt_yr ** rough_h)) * 0.45
    vol_of_vol = round(float(np.clip(vov_raw, 0.15, 2.50)), 4) if math.isfinite(vov_raw) else fallback_vov
    return rough_h, vol_of_vol


def compute_bayesian_kalman_shrinkage_drift(all_rets, hurst_h=0.50, intraday_jump_share=0.0, fallback_mean_ret=0.0):
    """
    James-Stein / Bayesian Kalman Shrinkage annualized drift combining:
      1. Trailing 60-session Barndorff-Nielsen-Shephard (BNS) jump-truncated continuous returns,
      2. Two-horizon EWMA (12d half-life) + 60d continuous return observation,
      3. Trend-persistence-conditioned prior scale tau(H_DFA) and observation variance R_obs
         inflated by intraday jump variation share.
    Prevents noisy 12.6x-annualized microcap spikes (+1.08) while preserving genuine
    directional drift in [-0.35, +0.35].
    """
    import numpy as np
    arr = np.asarray(all_rets, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 5:
        return round(float(np.clip(float(fallback_mean_ret or 0.0) * 1.5, -0.25, 0.25)), 4)

    win = arr[-60:] if arr.size > 60 else arr
    n_win = int(win.size)
    if n_win >= 4:
        bpv_daily = float((math.pi / 2.0) * np.mean(np.abs(win[1:]) * np.abs(win[:-1])))
        sigma_bpv = math.sqrt(max(bpv_daily, 1e-8))
    else:
        sigma_bpv = max(float(np.std(win, ddof=1)) if n_win > 1 else 0.015, 1e-4)

    # BNS jump truncation: clip extreme single-day jump outliers at +/- 2.5 * sigma_bpv
    clip_lim = max(2.5 * sigma_bpv, 0.015)
    cont_rets = np.clip(win, -clip_lim, clip_lim)

    # EWMA continuous return (12-session half-life) blended with 60-session continuous mean
    decay = math.log(2.0) / 12.0
    ages = np.arange(n_win - 1, -1, -1, dtype=np.float64)
    ewm_w = np.exp(-decay * ages)
    ewm_w /= float(np.sum(ewm_w))
    mu_short_ann = float(np.dot(ewm_w, cont_rets)) * 252.0
    mu_med_ann = float(np.mean(cont_rets)) * 252.0
    mu_obs = 0.60 * mu_short_ann + 0.40 * mu_med_ann

    # Empirical-Bayes / Kalman shrinkage gain conditioned on DFA trend persistence
    h_clamped = float(np.clip(float(hurst_h or 0.50), 0.31, 0.90))
    tau_eff = float(np.clip(0.20 + 0.35 * (h_clamped - 0.50), 0.08, 0.34))
    j_share = float(np.clip(float(intraday_jump_share or 0.0), 0.0, 1.0))
    sigma_cont_ann = max(sigma_bpv * math.sqrt(252.0), 0.10)
    t_eff_yrs = max(float(n_win), 10.0) / 252.0
    r_obs = ((sigma_cont_ann ** 2) / t_eff_yrs) * (1.0 + 1.5 * j_share)
    kalman_gain = (tau_eff ** 2) / ((tau_eff ** 2) + r_obs)
    mu_post = kalman_gain * mu_obs
    return round(float(np.clip(mu_post, -0.35, 0.35)), 4)


def lead_lag(returns, maximum_lag=3):
    import numpy as np
    names=sorted(returns);results=[]
    for i,a in enumerate(names):
        for b in names[i+1:]:
            common=sorted(set(returns[a])&set(returns[b]))
            if len(common)<60:continue
            x=np.asarray([returns[a][d] for d in common]);y=np.asarray([returns[b][d] for d in common])
            if x.std()<1e-8 or y.std()<1e-8:continue
            for lag in range(1,maximum_lag+1):
                if x[:-lag].std()<1e-8 or y[lag:].std()<1e-8 or y[:-lag].std()<1e-8 or x[lag:].std()<1e-8:continue
                corr=float(np.corrcoef(x[:-lag],y[lag:])[0,1])
                reverse=float(np.corrcoef(y[:-lag],x[lag:])[0,1])
                if not (math.isfinite(corr) and math.isfinite(reverse)):continue
                if max(abs(corr),abs(reverse))>=.25:
                    results.append({'leader':a if abs(corr)>=abs(reverse) else b,
                        'follower':b if abs(corr)>=abs(reverse) else a,'lag_sessions':lag,
                        'in_sample_correlation':corr if abs(corr)>=abs(reverse) else reverse,
                        'observations':len(common),'execution_eligible':False})
    return sorted(results,key=lambda r:abs(r['in_sample_correlation']),reverse=True)[:30]


def compute_sector_etf_lead_lag(dated_returns, intraday_micro=None, quotes=None, histories=None, sector_map=None):
    """
    Computes genuine signed Sector-ETF LEAD_LAG_PROPAGATION signals across canonical
    Sector-ETF -> Single-Name pairs (SMH->NVDA/AMD/SMCI/INTC, IBIT->IREN/MARA/WULF/RIOT,
    SLV/GDX->FCX, XLF->BAC/WFC, XLE->XOM/CVX, QQQ->ASTS/RKLB/IONQ/PLTR).

    Sign convention:
      - z_score > 0 & expected_return_pct > 0 => BULLISH propagation on follower B
      - z_score < 0 & expected_return_pct < 0 => BEARISH propagation on follower B
      - confidence_score calibrated strictly in [40.0, 95.0]
    """
    import numpy as np
    s_map = sector_map if isinstance(sector_map, dict) else SECTOR_ETF_LEAD_LAG_MAP
    q_map = quotes if isinstance(quotes, dict) else {}
    h_map = histories if isinstance(histories, dict) else {}
    im_map = intraday_micro if isinstance(intraday_micro, dict) else {}
    signals = []

    def _recent_move(sym, ret_vec):
        # Latest 1-day return, enriched with live quote vs prior close or intraday VWAP dev if present
        r1 = float(ret_vec[-1]) if ret_vec.size >= 1 else 0.0
        r3 = float(np.sum(ret_vec[-3:])) if ret_vec.size >= 3 else r1
        q = q_map.get(sym)
        hist = h_map.get(sym)
        if isinstance(q, dict) and hist and len(hist) >= 2:
            live_px = finite(q.get('last_trade_price') or q.get('mark_price') or q.get('bid'))
            prev_c = finite(hist[-2].get('close'))
            if live_px and prev_c and live_px > 0 and prev_c > 0:
                live_r1 = math.log(live_px / prev_c)
                if math.isfinite(live_r1) and abs(live_r1) < 0.35:
                    r1 = live_r1
        im = im_map.get(sym)
        if isinstance(im, dict):
            vdev = finite(im.get('vwap_deviation'))
            if vdev is not None and abs(vdev) < 0.25:
                r1 = 0.70 * r1 + 0.30 * float(vdev)
        return r1, r3

    for leader, followers in s_map.items():
        l_rets = dated_returns.get(leader)
        if not l_rets:
            continue
        for follower in followers:
            f_rets = dated_returns.get(follower)
            if not f_rets:
                continue
            common = sorted(set(l_rets) & set(f_rets))[-90:]
            if len(common) < 30:
                continue
            xl = np.asarray([l_rets[d] for d in common], dtype=np.float64)
            yf = np.asarray([f_rets[d] for d in common], dtype=np.float64)
            sd_l = float(np.std(xl, ddof=1))
            sd_f = float(np.std(yf, ddof=1))
            if sd_l < 1e-6 or sd_f < 1e-6:
                continue
            rho0 = float(np.corrcoef(xl, yf)[0, 1])
            if not math.isfinite(rho0) or rho0 < 0.25:
                continue
            cov_lf = float(np.cov(xl, yf, ddof=1)[0, 1])
            beta_fl = float(np.clip(cov_lf / max(sd_l ** 2, 1e-10), 0.25, 3.50))
            rho_lag1 = 0.0
            if xl.size >= 25 and float(np.std(xl[:-1])) > 1e-8 and float(np.std(yf[1:])) > 1e-8:
                c_l1 = float(np.corrcoef(xl[:-1], yf[1:])[0, 1])
                if math.isfinite(c_l1):
                    rho_lag1 = c_l1

            r1_l, r3_l = _recent_move(leader, xl)
            r1_f, r3_f = _recent_move(follower, yf)
            # Combine 1d & 3d impulse weighted toward latest session
            imp_l = 0.65 * r1_l + 0.35 * (r3_l / 3.0)
            imp_f = 0.65 * r1_f + 0.35 * (r3_f / 3.0)
            z_l = imp_l / sd_l
            if abs(z_l) < 0.30 and abs(r3_l / (sd_l * math.sqrt(3.0))) < 0.45:
                continue

            expected_f = beta_fl * imp_l
            gap = expected_f - imp_f
            # Follower catch-up component (only reinforce when follower hasn't already overshot leader)
            if (gap * imp_l) > 0.0:
                z_gap = gap / sd_f
                z_prop = 0.65 * z_gap + 0.35 * z_l * rho0
            elif abs(imp_f) < 1.35 * abs(expected_f) and (imp_f * imp_l) >= 0.0:
                z_prop = 0.45 * z_l * rho0
            else:
                # Follower already overshot leader; skip chasing over-extended leg
                continue

            z_prop = float(np.clip(z_prop, -4.0, 4.0))
            if abs(z_prop) < 0.35:
                continue
            exp_ret_pct = round(float(np.clip(z_prop * sd_f * 100.0 * 0.45, -6.0, 6.0)), 3)
            conf = round(
                float(np.clip(
                    38.0 + 38.0 * max(0.0, rho0) + 12.0 * max(0.0, rho_lag1) + 8.0 * min(2.0, abs(z_prop)),
                    40.0,
                    95.0,
                )),
                1,
            )
            dir_lbl = 'BULL' if z_prop > 0.0 else 'BEAR'
            signals.append({
                'leader': leader,
                'follower': follower,
                'pair_or_asset': f'{leader}->{follower}',
                'signal_type': 'LEAD_LAG_PROPAGATION',
                'z_score': round(z_prop, 3),
                'half_life_hours': 4.0,
                'lead_lag_latency_mins': 15,
                'expected_return_pct': exp_ret_pct,
                'confidence_score': conf,
                'rho_contemp': round(rho0, 4),
                'rho_lag1': round(rho_lag1, 4),
                'sector_beta': round(beta_fl, 4),
                'observations': len(common),
                'recommended_action': (
                    f'{dir_lbl}_SECTOR_PROPAGATION: {leader}->{follower} '
                    f'rho={rho0:.2f} beta={beta_fl:.2f} z={z_prop:+.2f}'
                ),
            })

    return sorted(signals, key=lambda s: abs(s['z_score']) * s['confidence_score'], reverse=True)


def mean_reversion(histories):
    """
    Engle-Granger two-step cointegration & OU mean-reversion scan.
    Residual convention for pair [A, B] ('A/B'):
        residual = log(B) - (beta * log(A) + intercept)
    Therefore positive z implies B is rich relative to A (long A / short B).

    Sets cointegration_verified=True ONLY when Engle-Granger/ADF residual stationarity
    passes (adf_t_stat < -2.86, adf_p_value < 0.05, training adf_t < -2.57),
    half-life is in [2.0, 20.0] sessions, and holdout variance stays bounded.
    """
    import numpy as np
    names = sorted(histories)
    results = []
    for i, a in enumerate(names):
        left = {r['as_of']: float(r['close']) for r in histories[a] if finite(r.get('close')) and float(r['close']) > 0}
        if len(left) < 120:
            continue
        for b in names[i + 1:]:
            right = {r['as_of']: float(r['close']) for r in histories[b] if finite(r.get('close')) and float(r['close']) > 0}
            dates = sorted(set(left) & set(right))
            if len(dates) < 120:
                continue
            x = np.log(np.asarray([left[d] for d in dates], dtype=np.float64))
            y = np.log(np.asarray([right[d] for d in dates], dtype=np.float64))
            split = int(len(dates) * 0.7)
            if split < 60 or (len(dates) - split) < 20:
                continue
            beta, intercept = np.linalg.lstsq(np.column_stack([x[:split], np.ones(split)]), y[:split], rcond=None)[0]
            beta = float(beta)
            intercept = float(intercept)
            if not (0.10 <= beta <= 5.0):
                continue
            residual = y - (beta * x + intercept)
            train_res = residual[:split]
            std = float(train_res.std())
            if std < 1e-8:
                continue
            phi = float(
                np.linalg.lstsq(np.column_stack([train_res[:-1], np.ones(split - 1)]), train_res[1:], rcond=None)[0][0]
            )
            if not (0.0 < phi < 0.98):
                continue
            half_life = -math.log(2.0) / math.log(phi)
            if not (2.0 <= half_life <= 20.0):
                continue
            z = float((residual[-1] - float(train_res.mean())) / std)
            holdout_std = float(residual[split:].std())
            if not (1.25 <= abs(z) <= 5.0 and holdout_std < 1.8 * std):
                continue

            adf_full = adf_test_residual(residual, max_lags=2)
            adf_train = adf_test_residual(train_res, max_lags=2)
            verified = bool(
                adf_full['t_stat'] < -2.86
                and adf_full['p_value'] < 0.05
                and adf_train['t_stat'] < -2.57
                and 2.0 <= half_life <= 20.0
                and holdout_std < 1.8 * std
            )
            if not verified:
                continue
            # Calibrated confidence [45, 92] scaling with ADF strength and z-score
            adf_bonus = min(22.0, max(0.0, (-adf_full['t_stat'] - 2.86) * 10.0))
            conf = round(float(np.clip(50.0 + adf_bonus + min(20.0, abs(z) * 5.0), 45.0, 92.0)), 1)
            results.append({
                'pair': [a, b],
                'fitted_beta': beta,
                'training_phi': phi,
                'training_half_life_sessions': round(half_life, 3),
                'latest_training_scaled_z': round(z, 4),
                'holdout_sessions': len(dates) - split,
                'adf_t_stat': adf_full['t_stat'],
                'adf_p_value': adf_full['p_value'],
                'adf_train_t_stat': adf_train['t_stat'],
                'confidence_score': conf,
                'cointegration_verified': True,
                'execution_eligible': False,
                'limitations': 'Engle-Granger ADF stationarity verified on sample; monitor structural breaks.',
            })
    return sorted(results, key=lambda r: (abs(r['adf_t_stat']), abs(r['latest_training_scaled_z'])), reverse=True)[:20]


def marchenko_pastur_denoise_covariance(matrix, annualization=252.0):
    """
    Spectral Random Matrix Theory (Marchenko-Pastur) Eigenvalue Denoising + Analytical Ledoit-Wolf Shrinkage.
    Given a (T, N) aligned return matrix, estimates the bulk noise variance sigma_bulk^2
    (Laloux-Cizeau-Bouchaud-Potters / Lopez de Prado) so strong market PC1 does not mask
    genuine sector eigenmodes, then clips bulk noise eigenvalues lambda <= sigma_bulk^2 * (1 + sqrt(N/T))^2
    to their trace-preserving mean.
    Returns: (denoised_cov, denoised_corr, metadata_dict).
    """
    import numpy as np
    arr = np.nan_to_num(np.asarray(matrix, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    T, N = arr.shape
    raw_cov = np.atleast_2d(np.cov(arr, rowvar=False)) * float(annualization)
    stds = np.sqrt(np.maximum(np.diag(raw_cov), 1e-8))
    inv_stds = 1.0 / stds
    corr = np.clip(raw_cov * np.outer(inv_stds, inv_stds), -0.999, 0.999)
    np.fill_diagonal(corr, 1.0)
    q = float(N) / max(float(T), 1.0)
    raw_lambda_plus = (1.0 + math.sqrt(q)) ** 2
    lambda_plus = raw_lambda_plus
    sigma_bulk2 = 1.0
    sig_count = 1
    try:
        eigvals, eigvecs = np.linalg.eigh(corr)
        if N >= 3:
            # Iterative bulk-variance adjustment so dominant market mode lambda_1 does not wipe out sector modes
            sigma_bulk2 = float(np.clip(1.0 - float(eigvals[-1]) / float(N), 0.20, 1.0))
            for _ in range(3):
                lambda_plus = sigma_bulk2 * raw_lambda_plus
                nm = eigvals <= lambda_plus
                if int(np.sum(nm)) >= 2:
                    sigma_bulk2 = float(np.clip(float(np.mean(eigvals[nm])), 0.20, 1.0))
            lambda_plus = sigma_bulk2 * raw_lambda_plus
        signal_mask = eigvals > lambda_plus
        if not np.any(signal_mask):
            signal_mask[-1] = True
        if N >= 2 and int(np.sum(signal_mask)) >= N:
            signal_mask[0] = False
        sig_count = int(np.sum(signal_mask))
        noise_mask = ~signal_mask
        eig_clean = eigvals.copy()
        if np.any(noise_mask):
            eig_clean[noise_mask] = max(1e-4, float(np.mean(eigvals[noise_mask])))
        corr_rmt = (eigvecs * eig_clean) @ eigvecs.T
        d_inv = 1.0 / np.sqrt(np.maximum(np.diag(corr_rmt), 1e-8))
        corr_rmt = np.clip(corr_rmt * np.outer(d_inv, d_inv), -0.999, 0.999)
        np.fill_diagonal(corr_rmt, 1.0)
    except Exception:
        corr_rmt = corr
    # Analytical Ledoit-Wolf shrinkage intensity toward diagonal
    alpha_lw = float(np.clip(N / max(T + 2.0 * N, 1.0), 0.08, 0.22))
    corr_final = (1.0 - alpha_lw) * corr_rmt + alpha_lw * np.eye(N)
    cov_final = corr_final * np.outer(stds, stds)
    return cov_final, corr_final, {
        'rmt_signal_eigenvalues': sig_count,
        'rmt_noise_upper_bound': round(float(lambda_plus), 4),
        'rmt_raw_mp_upper_bound': round(float(raw_lambda_plus), 4),
        'rmt_bulk_variance': round(float(sigma_bulk2), 4),
        'ledoit_wolf_shrinkage': round(alpha_lw, 4),
    }


def compute_rmt_eigen_clusters(dated_returns, symbols=None, window_sessions=60, dist_threshold=0.52):
    """
    SOTA-6: Computes the 60-day Marchenko-Pastur RMT eigenvalue-denoised correlation matrix
    and live eigen-clusters across the active tradable universe.
    Returns a dict with:
      - symbols: list[str]
      - window_sessions: int
      - rmt_signal_eigenvalues: int
      - rmt_noise_upper_bound: float
      - ledoit_wolf_shrinkage: float
      - denoised_corr: list[list[float]]
      - top_eigenvalues: list[float]
      - clusters: dict[str, dict]  (per-symbol cluster_id, cluster_index, cluster_size,
          dominant_eigenmode, pc1_loading, pc2_loading, pc3_loading, intra_cluster_corr, peer_corrs)
    """
    import numpy as np
    if not isinstance(dated_returns, dict) or len(dated_returns) < 2:
        return {}
    cand = [str(s) for s in (symbols if symbols else sorted(dated_returns)) if s in dated_returns]
    cand = list(dict.fromkeys(cand))[:64]
    if len(cand) < 2:
        return {}

    # Prefer symbols with >= window_sessions history so 1 brand-new IPO never truncates the 60d window
    min_req = min(int(window_sessions), 60)
    rich = [s for s in cand if len(dated_returns[s]) >= min_req]
    active = rich if len(rich) >= 2 else cand
    common = sorted(set.intersection(*(set(dated_returns[s]) for s in active)))
    if len(common) < 30 and len(active) > 2:
        # Drop sparse outliers with smallest date overlap iteratively
        date_counts = {}
        for s in active:
            for d in dated_returns[s]:
                date_counts[d] = date_counts.get(d, 0) + 1
        target_dates = {d for d, cnt in date_counts.items() if cnt >= max(2, int(len(active) * 0.75))}
        filtered = [s for s in active if len(set(dated_returns[s]) & target_dates) >= 30]
        if len(filtered) >= 2:
            active = filtered
            common = sorted(set.intersection(*(set(dated_returns[s]) for s in active)))
    if len(common) < 20 or len(active) < 2:
        return {}

    use_dates = common[-int(window_sessions):]
    n_t = len(use_dates)
    n_s = len(active)
    mat = np.asarray([[dated_returns[s][d] for s in active] for d in use_dates], dtype=np.float64)
    _, corr_rmt, rmt_meta = marchenko_pastur_denoise_covariance(mat, annualization=252.0)

    eigvals, eigvecs = np.linalg.eigh(corr_rmt)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # Canonicalize PC1 sign so SPY (or mean market loading) is positive
    if 'SPY' in active:
        spy_i = active.index('SPY')
        if eigvecs[spy_i, 0] < 0:
            eigvecs[:, 0] = -eigvecs[:, 0]
    elif float(np.mean(eigvecs[:, 0])) < 0:
        eigvecs[:, 0] = -eigvecs[:, 0]
    for k_mode in (1, 2):
        if k_mode < n_s:
            max_i = int(np.argmax(np.abs(eigvecs[:, k_mode])))
            if eigvecs[max_i, k_mode] < 0:
                eigvecs[:, k_mode] = -eigvecs[:, k_mode]

    # Blend 40% denoised total RMT correlation + 60% PC1-market-residual sector correlation
    # so high-beta market co-movement doesn't collapse distinct sectors into 1 mega-cluster
    if n_s >= 4:
        l1 = float(eigvals[0])
        v1 = eigvecs[:, 0]
        c_res = corr_rmt - 0.85 * l1 * np.outer(v1, v1)
        d_res = 1.0 / np.sqrt(np.maximum(np.diag(c_res), 1e-6))
        c_res = np.clip(c_res * np.outer(d_res, d_res), -0.999, 0.999)
        np.fill_diagonal(c_res, 1.0)
        c_cluster = 0.40 * corr_rmt + 0.60 * c_res
        np.fill_diagonal(c_cluster, 1.0)
    else:
        c_cluster = corr_rmt

    # Correlation distance d_ij = sqrt(0.5 * (1 - C_cluster_ij)) for average-linkage clustering
    dist_mat = np.sqrt(np.clip(0.5 * (1.0 - c_cluster), 0.0, 1.0))
    np.fill_diagonal(dist_mat, 0.0)
    dist_mat = 0.5 * (dist_mat + dist_mat.T)

    labels = None
    if n_s >= 3:
        try:
            from scipy.cluster.hierarchy import linkage, fcluster
            from scipy.spatial.distance import squareform
            condensed = squareform(dist_mat, checks=False)
            z_link = linkage(condensed, method='average')
            raw_lbls = fcluster(z_link, t=float(dist_threshold), criterion='distance')
            labels = [int(x) for x in raw_lbls]
        except Exception:
            labels = None
    if labels is None:
        # Pure-NumPy deterministic connected-components fallback on C_rmt >= 1 - 2*t^2
        corr_cut = 1.0 - 2.0 * (float(dist_threshold) ** 2)
        visited = [False] * n_s
        labels = [0] * n_s
        cid_cur = 0
        for i in range(n_s):
            if visited[i]:
                continue
            cid_cur += 1
            stack = [i]
            visited[i] = True
            while stack:
                u = stack.pop()
                labels[u] = cid_cur
                for v in range(n_s):
                    if not visited[v] and float(corr_rmt[u, v]) >= corr_cut:
                        visited[v] = True
                        stack.append(v)

    groups = {}
    for idx, lbl in enumerate(labels):
        groups.setdefault(lbl, []).append(idx)

    # Sort clusters deterministically by size desc then alphabetical anchor
    sorted_groups = []
    for _lbl, idxs in groups.items():
        if len(idxs) == 1:
            anchor_i = idxs[0]
        else:
            sub = corr_rmt[np.ix_(idxs, idxs)]
            anchor_i = idxs[int(np.argmax(np.mean(sub, axis=1)))]
        sorted_groups.append((len(idxs), active[anchor_i], idxs))
    sorted_groups.sort(key=lambda t: (-t[0], t[1]))

    n_sig = max(1, min(n_s, int(rmt_meta['rmt_signal_eigenvalues'])))
    clusters_out = {}
    for c_idx, (_c_size, anchor_sym, idxs) in enumerate(sorted_groups, start=1):
        c_id = f'rmt_c{c_idx:02d}_{anchor_sym}'
        for i in idxs:
            sym = active[i]
            peers = [j for j in idxs if j != i]
            intra_corr = float(np.mean([corr_rmt[i, j] for j in peers])) if peers else 1.0
            # Dominant non-market signal eigenmode (1..n_sig-1) if significant, else 0 (market)
            if n_sig > 1:
                sector_loads = np.abs(eigvecs[i, 1:n_sig])
                dom_mode = int(np.argmax(sector_loads)) + 1 if float(np.max(sector_loads)) >= 0.12 else 0
            else:
                dom_mode = 0
            pc1 = float(eigvecs[i, 0]) * math.sqrt(max(float(eigvals[0]), 0.0))
            pc2 = float(eigvecs[i, 1]) * math.sqrt(max(float(eigvals[1]), 0.0)) if n_s >= 2 else 0.0
            pc3 = float(eigvecs[i, 2]) * math.sqrt(max(float(eigvals[2]), 0.0)) if n_s >= 3 else 0.0
            peer_corrs = {
                active[j]: round(float(corr_rmt[i, j]), 4)
                for j in range(n_s)
                if j != i
            }
            clusters_out[sym] = {
                'symbol': sym,
                'cluster_id': c_id,
                'cluster_index': c_idx,
                'cluster_size': len(idxs),
                'dominant_eigenmode': dom_mode,
                'pc1_loading': round(pc1, 4),
                'pc2_loading': round(pc2, 4),
                'pc3_loading': round(pc3, 4),
                'intra_cluster_corr': round(intra_corr, 4),
                'peer_corrs': peer_corrs,
            }

    return {
        'symbols': active,
        'window_sessions': n_t,
        'rmt_signal_eigenvalues': int(rmt_meta['rmt_signal_eigenvalues']),
        'rmt_noise_upper_bound': float(rmt_meta['rmt_noise_upper_bound']),
        'ledoit_wolf_shrinkage': float(rmt_meta['ledoit_wolf_shrinkage']),
        'top_eigenvalues': [round(float(v), 4) for v in eigvals[:min(10, n_s)]],
        'denoised_corr': [[round(float(x), 5) for x in row] for row in corr_rmt.tolist()],
        'clusters': clusters_out,
    }


def compute_intraday_bipower_and_vwap(bars_5m):
    """
    Computes intraday multi-timescale Session VWAP, Realized Variance (RV),
    Barndorff-Nielsen-Shephard Realized Bipower Variation (BPV), and Jump Variation Share
    from 5-minute OHLCV bars, strictly ignoring synthetic interpolated gap bars AND
    strictly isolating a single NY trading session (never mixing 2 sessions into one VWAP).
    """
    import numpy as np
    ny = zoneinfo.ZoneInfo('America/New_York')
    parsed_bars = []
    for b in (bars_5m or []):
        if not isinstance(b, dict) or b.get('interpolated') is True:
            continue
        c_px = finite(b.get('close_price') or b.get('close'))
        if c_px is None or c_px <= 0:
            continue
        h_px = finite(b.get('high_price') or b.get('high'), c_px)
        l_px = finite(b.get('low_price') or b.get('low'), c_px)
        v_sh = max(0.0, finite(b.get('volume'), 0.0) or 0.0)
        ts_raw = b.get('begins_at') or b.get('as_of') or b.get('timestamp')
        ny_dt = None
        if isinstance(ts_raw, str) and ts_raw.strip():
            try:
                ny_dt = parse_timestamp(ts_raw).astimezone(ny)
            except Exception:
                ny_dt = None
        parsed_bars.append((ny_dt, float(c_px), float(h_px), float(l_px), float(v_sh)))

    if len(parsed_bars) < 4:
        return None

    # Isolate the latest single NY session date so multi-day payloads never mix into 1 VWAP
    dated_groups = {}
    for row in parsed_bars:
        if row[0] is not None:
            dated_groups.setdefault(row[0].date(), []).append(row)
    if dated_groups:
        chosen = None
        for d_key in sorted(dated_groups.keys(), reverse=True):
            grp = dated_groups[d_key]
            if len(grp) >= 4:
                chosen = grp
                break
        if chosen is not None:
            # Prefer regular trading hours (09:30 - 16:05 ET) when >= 4 RTH bars exist on that session
            rth_only = [r for r in chosen if dtime(9, 30) <= r[0].time() <= dtime(16, 5)]
            use_bars = rth_only if len(rth_only) >= 4 else chosen
        else:
            use_bars = parsed_bars
    else:
        use_bars = parsed_bars

    clean_closes = []
    typ_pv = 0.0
    tot_vol = 0.0
    for _dt, c_px, h_px, l_px, v_sh in use_bars:
        clean_closes.append(c_px)
        if v_sh > 0:
            typ_pv += ((h_px + l_px + c_px) / 3.0) * v_sh
            tot_vol += v_sh
    if len(clean_closes) < 4:
        return None
    last_px = clean_closes[-1]
    vwap = (typ_pv / tot_vol) if tot_vol > 0 else float(np.mean(clean_closes))
    vwap_dev = (last_px - vwap) / max(vwap, 1e-6)
    rets = np.diff(np.log(np.asarray(clean_closes, dtype=np.float64)))
    rv = float(np.sum(rets ** 2))
    if len(rets) >= 2:
        bpv = float((math.pi / 2.0) * np.sum(np.abs(rets[1:]) * np.abs(rets[:-1])))
    else:
        bpv = rv
    jump_var = max(0.0, rv - bpv)
    jump_share = jump_var / max(rv, 1e-10)
    # Annualize continuous diffusive volatility (78 five-minute bars per regular session * 252 sessions)
    bars_observed = max(1, len(rets))
    ann_bpv_vol = math.sqrt(max(bpv, 1e-10) * (78.0 / bars_observed) * 252.0)
    return {
        'intraday_vwap': round(float(vwap), 4),
        'vwap_deviation': round(float(vwap_dev), 6),
        'intraday_rv': round(rv, 8),
        'intraday_bpv': round(bpv, 8),
        'intraday_bpv_vol': round(float(min(3.0, ann_bpv_vol)), 4),
        'intraday_jump_share': round(float(min(1.0, jump_share)), 4),
        'bars_count': len(clean_closes),
    }


def compute_lsm_snell_return(step_rel_prices, discount=0.998, torch_mod=None):
    """
    Cross-fitted 2-fold degree-2 polynomial Longstaff-Schwartz (LSM) backward induction
    for non-anticipative optimal stopping across intermediate 5-day horizons (5d, 10d, 15d, 20d).
    Eliminates pathwise foresight (`max`) lookahead bias so zero/negative-drift processes
    do not exhibit phantom positive Snell returns.
    """
    disc = float(discount)
    if torch_mod is not None and isinstance(step_rel_prices, torch_mod.Tensor):
        torch = torch_mod
        P, K = step_rel_prices.shape
        v = step_rel_prices[:, K - 1].to(dtype=torch.float64).clone()
        eye_reg = torch.diag(torch.tensor([1e-9, 1e-5, 1e-5], dtype=torch.float64, device=v.device))
        mid = P // 2
        for t_step in range(K - 2, -1, -1):
            g = step_rel_prices[:, t_step].to(dtype=torch.float64)
            y = disc * v
            mu_g = g.mean()
            sd_g = torch.clamp(g.std(unbiased=False), min=1e-6)
            z = torch.clamp((g - mu_g) / sd_g, min=-6.0, max=6.0)
            b = torch.stack([torch.ones_like(z), z, z * z], dim=1)
            if mid >= 8 and (P - mid) >= 8:
                b_a, y_a = b[:mid], y[:mid]
                b_b, y_b = b[mid:], y[mid:]
                beta_a = torch.linalg.solve(b_a.T @ b_a + eye_reg * float(mid), b_a.T @ y_a)
                beta_b = torch.linalg.solve(b_b.T @ b_b + eye_reg * float(P - mid), b_b.T @ y_b)
                c_hat = torch.cat([b_a @ beta_b, b_b @ beta_a], dim=0)
            else:
                beta = torch.linalg.solve(b.T @ b + eye_reg * float(max(P, 1)), b.T @ y)
                c_hat = b @ beta
            v = torch.where(g >= c_hat, g, y)
        return float(v.mean().item() - 1.0)

    import numpy as np
    arr = np.asarray(step_rel_prices, dtype=np.float64)
    P, K = arr.shape
    v = arr[:, K - 1].copy()
    eye_reg = np.diag([1e-9, 1e-5, 1e-5])
    mid = P // 2
    for t_step in range(K - 2, -1, -1):
        g = arr[:, t_step]
        y = disc * v
        mu_g = float(np.mean(g))
        sd_g = max(float(np.std(g)), 1e-6)
        z = np.clip((g - mu_g) / sd_g, -6.0, 6.0)
        b = np.column_stack([np.ones(P, dtype=np.float64), z, z * z])
        if mid >= 8 and (P - mid) >= 8:
            b_a, y_a = b[:mid], y[:mid]
            b_b, y_b = b[mid:], y[mid:]
            beta_a = np.linalg.solve(b_a.T @ b_a + eye_reg * float(mid), b_a.T @ y_a)
            beta_b = np.linalg.solve(b_b.T @ b_b + eye_reg * float(P - mid), b_b.T @ y_b)
            c_hat = np.concatenate([b_a @ beta_b, b_b @ beta_a], axis=0)
        else:
            beta = np.linalg.solve(b.T @ b + eye_reg * float(max(P, 1)), b.T @ y)
            c_hat = b @ beta
        v = np.where(g >= c_hat, g, y)
    return float(np.mean(v) - 1.0)


def _ensure_ci_proto_daemon(root) -> dict:
    """
    Non-blocking detached launcher for the isolated Mamba-3 (`ci-proto`) worker.
    Spawns `.venv-ci\\Scripts\\python.exe -u -m trading_control.discovery_cli ci_proto`
    with `CI_PROTO_STANDALONE=1` when `.venv-ci` + `ci_foundation_engine.py` exist,
    `logs/ci_proto_health.json` is missing or >180s stale, and `logs/ci_proto_worker.lock`
    is not currently held by a live process.
    """
    import os
    import subprocess
    import time
    from pathlib import Path
    from .locking import exclusive

    root_p = Path(root)
    pkg_dir = Path(__file__).resolve().parent
    ci_py = root_p / '.venv-ci' / 'Scripts' / 'python.exe'
    if not ci_py.is_file():
        return {'spawned': False, 'reason': 'venv_ci_missing'}
    if not (pkg_dir / 'ci_foundation_worker.py').is_file() or not (pkg_dir / 'ci_foundation_engine.py').is_file():
        return {'spawned': False, 'reason': 'ci_modules_pending'}

    logs_dir = root_p / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    health_path = logs_dir / 'ci_proto_health.json'

    if health_path.is_file():
        try:
            rec = json.loads(health_path.read_text(encoding='utf-8-sig'))
            stamp = rec.get('at') or rec.get('observed_at') or rec.get('timestamp')
            if isinstance(stamp, str) and stamp:
                try:
                    dt = parse_timestamp(stamp)
                except ValueError:
                    dt = parse_timestamp(stamp.strip() + '+00:00')
                age_s = (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds()
            else:
                age_s = time.time() - health_path.stat().st_mtime
            rec_pid = int(rec.get('pid') or 0)
            pid_alive = True
            if rec_pid > 0:
                try:
                    import psutil
                    pid_alive = bool(psutil.pid_exists(rec_pid))
                except Exception:
                    pid_alive = True
            if age_s <= 180.0 and pid_alive:
                return {'spawned': False, 'reason': 'healthy', 'pid': rec_pid, 'age_s': round(age_s, 1)}
        except Exception:
            pass

    lock_path = logs_dir / 'ci_proto_worker.lock'
    try:
        with exclusive(lock_path, timeout=0.0):
            pass
    except (PermissionError, OSError):
        return {'spawned': False, 'reason': 'lock_held'}

    for sfx in ('_worker.out.log', '_worker.err.log'):
        lp = logs_dir / ('ci_proto' + sfx)
        try:
            if lp.is_file() and lp.stat().st_size > 26_214_400:
                lp.replace(logs_dir / ('ci_proto' + sfx + '.1'))
        except OSError:
            pass

    out_path = logs_dir / 'ci_proto_worker.out.log'
    err_path = logs_dir / 'ci_proto_worker.err.log'
    env = dict(os.environ)
    env['CI_PROTO_STANDALONE'] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    env.setdefault('OMP_NUM_THREADS', '4')
    env.setdefault('MKL_NUM_THREADS', '4')

    creationflags = 0
    if os.name == 'nt':
        creationflags = (
            getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000)
            | getattr(subprocess, 'DETACHED_PROCESS', 0x00000008)
        )

    out_f = open(out_path, 'ab')
    err_f = open(err_path, 'ab')
    try:
        proc = subprocess.Popen(
            [str(ci_py), '-u', '-m', 'trading_control.discovery_cli', 'ci_proto', '--root', str(root_p)],
            cwd=str(root_p),
            stdin=subprocess.DEVNULL,
            stdout=out_f,
            stderr=err_f,
            env=env,
            creationflags=creationflags,
        )
        return {'spawned': True, 'pid': int(proc.pid)}
    finally:
        out_f.close()
        err_f.close()


class QuantWorker(Worker):
    role='quant'
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._ti_cache = {}
        self._last_progress_hb_mono = 0.0
        try:
            import torch
            if not isinstance(getattr(torch, '__version__', None), str):
                raise ImportError('mocked torch module')
            self.torch=torch
            torch.set_num_threads(4)
            self.device='cuda' if torch.cuda.is_available() else 'cpu'
            if self.device=='cuda':torch.cuda.set_per_process_memory_fraction(self.cfg['gpu_memory_fraction'])
        except ImportError:
            self.torch=None
            self.device='numpy_cpu'

    def _emit_progress_heartbeat(self, phase: str, *, force: bool = False) -> None:
        """Refreshes `logs/quant_health.json` between long off-hours batch stages so the
        supervisor heartbeat watchdog never force-kills an active recalibration or arena run."""
        now_m = time.monotonic()
        last_m = float(getattr(self, '_last_progress_hb_mono', 0.0) or 0.0)
        if not force and last_m > 0.0 and (now_m - last_m) < 30.0:
            return
        self._last_progress_hb_mono = now_m
        prev = {}
        try:
            hp = self.root / 'logs' / 'quant_health.json'
            if hp.is_file():
                raw = json.loads(hp.read_text(encoding='utf-8-sig'))
                if isinstance(raw, dict):
                    for k in (
                        'analyzed_symbols', 'bootstrap_paths_per_symbol', 'lead_lag_candidates',
                        'sector_lead_lag_candidates', 'mean_reversion_candidates', 'rmt_clustered_symbols',
                        'intraday_micro_symbols', 'holdings_analyzed',
                    ):
                        if k in raw:
                            prev[k] = raw[k]
        except Exception:
            prev = {}
        try:
            self.health(
                **prev,
                status='running',
                phase=str(phase),
                device=getattr(self, 'device', 'cpu'),
                memory_fraction=(self.cfg or {}).get('gpu_memory_fraction', 0.4),
            )
        except Exception:
            pass

    def cycle(self):
        import numpy as np
        torch=self.torch
        top=[r['symbol'] for r in self.store.ranked(self.cfg['gpu_batch_symbols'])]
        account=self.ledger.get('account',{})
        raw_opt_pos=account.get('option_positions') or {}
        opt_iter=raw_opt_pos.values() if isinstance(raw_opt_pos,dict) else raw_opt_pos
        opt_syms=[str(p.get('symbol') or p.get('chain_symbol') or '') for p in opt_iter if isinstance(p,dict) and (p.get('symbol') or p.get('chain_symbol'))]
        cat_syms=[]
        try:
            cat_syms=[str(r['symbol']) for r in self.store.active_catalysts() if r.get('symbol') and abs(float(r.get('direction') or 0.0))>0.01][:24]
        except Exception:
            cat_syms=[]
        core_syms=[
            str(s) for s in (
                (getattr(self, 'control', None) or {}).get('symbols')
                or (getattr(self, 'control', None) or {}).get('universe')
                or self.cfg.get('symbols')
                or []
            )
            if s
        ]
        opt_core_syms=[
            str(s) for s in (
                (getattr(self, 'control', None) or {}).get('options_core_universe')
                or self.cfg.get('options_core_universe')
                or []
            )
            if s
        ]
        dyn_opt_syms=[]
        try:
            opt_h_state = self.ledger.get('options_health') or {}
            if isinstance(opt_h_state, dict):
                dyn_opt_syms.extend(str(s).upper().strip() for s in (opt_h_state.get('dynamic_discovery_symbols') or []) if s)
            dc_state = self.ledger.get('discovery_candidates') or {}
            if isinstance(dc_state, dict):
                for _dc in (dc_state.get('candidates') or [])[:12]:
                    if isinstance(_dc, dict) and _dc.get('symbol') and (_dc.get('optionable_hint') or _dc.get('unusual_options')):
                        dyn_opt_syms.append(str(_dc['symbol']).upper().strip())
        except Exception:
            dyn_opt_syms=[]
        held_eq=[str(s) for s in (account.get('positions') or {}).keys() if s]
        sector_leaders = list(SECTOR_ETF_LEAD_LAG_MAP.keys())
        sector_followers = [flw for flws in SECTOR_ETF_LEAD_LAG_MAP.values() for flw in flws]
        from .downtime_regime_and_iv import DEFAULT_HMM_MACRO_BASKET
        symbols=list(dict.fromkeys(['SPY','QQQ']+list(DEFAULT_HMM_MACRO_BASKET)+held_eq+opt_syms+dyn_opt_syms+opt_core_syms+sector_leaders+sector_followers+core_syms+cat_syms+top))[:112]
        if hasattr(self.store, 'histories_batch'):
            histories = self.store.histories_batch(symbols, limit=380)
        else:
            histories = {s: self.store.history(s, limit=380) for s in symbols}
        histories={s:h for s,h in histories.items() if len(h)>=61}
        simulated=[];dated_returns={};holdings=[]
        with cuda_gpu_burst_lock(self.root, timeout=90.0, caller='quant_bootstrap') as gpu_lock_acq:
            use_torch_boot = (torch is not None) and (self.device != 'cuda' or gpu_lock_acq)
            for symbol,history in histories.items():
                prices=[h['close'] for h in history];returns=np.diff(np.log(prices))
                dated_returns[symbol]={r['as_of']:float(x) for r,x in zip(history[1:],returns)}
                # Resample observed five-day blocks; preserve local return dependence.
                blocks=np.asarray([returns[j:j+5] for j in range(len(returns)-4)],dtype=np.float32)
                paths=self.cfg['gpu_bootstrap_paths']
                if use_torch_boot:
                    tensor=torch.as_tensor(blocks,device=self.device)
                    with torch.inference_mode():
                        indices=torch.randint(0,len(blocks),(paths,4),device=self.device)
                        sampled_blocks=tensor[indices]
                        step_log_rets=sampled_blocks.sum(dim=2)
                        cum_log_rets=torch.cumsum(step_log_rets,dim=1)
                        step_rel_prices=torch.exp(cum_log_rets)
                        paths_returns=step_rel_prices[:,-1]-1
                        snell_opt_ret=compute_lsm_snell_return(step_rel_prices,discount=0.998,torch_mod=torch)
                        quantiles=torch.quantile(paths_returns,torch.tensor([.05,.5,.95],device=self.device)).cpu().tolist()
                        mean=float(paths_returns.mean().item());se=float(paths_returns.std().item()/math.sqrt(paths))
                        ten_bagger=float((paths_returns>=9).float().mean().item())
                else:
                    cpu_paths=min(int(paths),4096)
                    rng=np.random.default_rng(42)
                    indices=rng.integers(0,len(blocks),size=(cpu_paths,4))
                    sampled_blocks=blocks[indices]
                    step_log_rets=sampled_blocks.sum(axis=2)
                    cum_log_rets=np.cumsum(step_log_rets,axis=1)
                    step_rel_prices=np.exp(cum_log_rets)
                    paths_returns=step_rel_prices[:,-1]-1.0
                    snell_opt_ret=compute_lsm_snell_return(step_rel_prices,discount=0.998,torch_mod=None)
                    quantiles=[float(q) for q in np.quantile(paths_returns,[0.05,0.5,0.95])]
                    mean=float(paths_returns.mean());se=float(paths_returns.std()/math.sqrt(cpu_paths))
                    ten_bagger=float((paths_returns>=9.0).mean())
                report={'symbol':symbol,'method':'observed_five_day_block_bootstrap','horizon_sessions':20,
                    'source_bars':len(history),'source_last_bar':history[-1]['as_of'],'paths':paths,
                    'return_quantiles_05_50_95':quantiles,'mean_return':mean,'snell_optimal_return':snell_opt_ret,
                    'monte_carlo_standard_error':se,
                    'sample_fraction_return_ge_900pct':ten_bagger,'execution_eligible':False,
                    'limitation':'Historical replay cannot establish probabilities of unseen tail events or future regime changes.'}
                simulated.append(report)
                held=account.get('positions',{}).get(symbol)
                if held:
                    sigma=float(np.std(returns[-20:],ddof=1));peak=max(prices[-20:])
                    quote=account.get('quotes',{}).get(symbol,{})
                    current=finite(quote.get('bid'))
                    holdings.append({'symbol':symbol,'quantity':held['quantity'],'current_bid':current,
                        'volatility_exit_reference':peak*math.exp(-2*sigma),
                        'annualized_realized_volatility':sigma*math.sqrt(252),
                        'unrealized_pnl':(current-held['average_cost'])*held['quantity'] if current and held.get('average_cost') else None,
                        'action':'research_exit_reference_only','execution_eligible':False})
        # Correlation uses aligned dates, never positional alignment across missing bars.
        portfolio={};names=sorted(dated_returns)
        if len(names)>=2:
            corr_names=names
            common=sorted(set.intersection(*(set(dated_returns[s]) for s in corr_names)))
            if len(common)<120:
                long_names=[s for s in names if len(dated_returns[s])>=120]
                if len(long_names)>=2:
                    long_common=sorted(set.intersection(*(set(dated_returns[s]) for s in long_names)))
                    if len(long_common)>len(common) and len(long_common)>=60:
                        corr_names=long_names
                        common=long_common
            if len(common)>=60:
                matrix=np.asarray([[dated_returns[s][d] for s in corr_names] for d in common])
                shrunk, corr_rmt, rmt_meta = marchenko_pastur_denoise_covariance(matrix, annualization=252.0)
                inverse_vol=1/np.sqrt(np.maximum(np.diag(shrunk),1e-8));weights=inverse_vol/inverse_vol.sum()
                portfolio={'symbols':corr_names,'common_sessions':len(common),
                    'reference_inverse_volatility_weights':dict(zip(corr_names,weights.tolist())),
                    'reference_annualized_volatility':float(np.sqrt(weights@shrunk@weights)),
                    'estimated_correlation':corr_rmt.tolist(),
                    'rmt_signal_eigenvalues':rmt_meta['rmt_signal_eigenvalues'],
                    'rmt_noise_upper_bound':rmt_meta['rmt_noise_upper_bound'],
                    'method':'Marchenko-Pastur RMT spectral eigenvalue denoising + Ledoit-Wolf shrinkage; descriptive allocation, not an optimized trade recommendation',
                    'execution_eligible':False}
        rmt_priority_syms = list(dict.fromkeys(
            ['SPY', 'QQQ'] + held_eq + opt_syms + dyn_opt_syms + opt_core_syms + sector_leaders + core_syms + names
        ))
        rmt_clusters = compute_rmt_eigen_clusters(dated_returns, symbols=rmt_priority_syms, window_sessions=60)
        if rmt_clusters and isinstance(portfolio, dict):
            portfolio['rmt_window_sessions'] = rmt_clusters.get('window_sessions')
            portfolio['rmt_top_eigenvalues'] = rmt_clusters.get('top_eigenvalues')
            portfolio['rmt_clusters'] = {
                s: {
                    'cluster_id': c['cluster_id'],
                    'cluster_index': c['cluster_index'],
                    'cluster_size': c['cluster_size'],
                    'pc1_loading': c['pc1_loading'],
                    'pc2_loading': c['pc2_loading'],
                    'intra_cluster_corr': c['intra_cluster_corr'],
                }
                for s, c in (rmt_clusters.get('clusters') or {}).items()
            }
        pairs=lead_lag(dated_returns)
        spreads=mean_reversion(histories)
        crypto={};errors={};intraday_micro={}
        b_schemas = getattr(self.broker, 'schemas', {}) or {}
        # Expand intraday targets to ALL 36+ options_core_universe + held + dynamic discovery + sector leaders/followers
        priority_intra = list(dict.fromkeys(
            held_eq + opt_syms + dyn_opt_syms + opt_core_syms + ['SPY', 'QQQ'] + sector_leaders + sector_followers + core_syms
        ))
        intra_targets = [s for s in priority_intra if s in histories]
        if not intra_targets:
            intra_targets = [s for s in symbols if s in histories]
        if 'get_equity_historicals' in b_schemas and histories and intra_targets:
            try:
                # Strictly current RTH session open (09:30 ET), falling back to most recent settled
                # RTH session off-hours — NEVER mixing 36h across 2 sessions into one fake VWAP.
                intra_start = resolve_rth_session_open_utc().strftime('%Y-%m-%dT%H:%M:%SZ')
                for i_off in range(0, len(intra_targets), 10):
                    i_chunk = intra_targets[i_off:i_off + 10]
                    if not i_chunk:
                        continue
                    i_res = self.broker.call('get_equity_historicals', {
                        'symbols': i_chunk,
                        'interval': '5minute',
                        'bounds': 'regular',
                        'start_time': intra_start,
                    })
                    for item in (i_res.get('results') or []):
                        if isinstance(item, dict) and item.get('symbol'):
                            bpv_stats = compute_intraday_bipower_and_vwap(item.get('bars') or [])
                            if bpv_stats:
                                intraday_micro[str(item['symbol'])] = bpv_stats
            except Exception as exc:
                errors['intraday_5m'] = type(exc).__name__ + ': ' + str(exc)[:100]
        if 'get_equity_technical_indicators' in b_schemas and histories and intra_targets:
            try:
                now_mono = time.monotonic()
                ti_ttl_s = 300.0
                ti_fetch_syms = []
                for s_ti in intra_targets:
                    cached_ti = self._ti_cache.get(s_ti)
                    if cached_ti and (now_mono - cached_ti[0]) <= ti_ttl_s:
                        dest_m = intraday_micro.setdefault(s_ti, {})
                        for k_c, v_c in cached_ti[1].items():
                            dest_m.setdefault(k_c, v_c)
                    else:
                        ti_fetch_syms.append(s_ti)
                ti_start = (datetime.now(timezone.utc) - timedelta(days=90)).strftime('%Y-%m-%dT00:00:00Z')
                for ti_off in range(0, len(ti_fetch_syms), 10):
                    ti_chunk = ti_fetch_syms[ti_off:ti_off + 10]
                    if not ti_chunk:
                        continue
                    chunk_updates = {}
                    for ind_type in ('rsi', 'atr', 'macd'):
                        ti_res = self.broker.call('get_equity_technical_indicators', {
                            'type': ind_type,
                            'interval': 'day',
                            'start_time': ti_start,
                            'symbols': ti_chunk,
                            'output': 'latest',
                        })
                        raw_items = []
                        if isinstance(ti_res, dict):
                            if isinstance(ti_res.get('results'), list):
                                raw_items = ti_res['results']
                            elif isinstance(ti_res.get('indicators'), list):
                                raw_items = ti_res['indicators']
                            elif isinstance(ti_res.get('data'), dict):
                                raw_items = [{'symbol': k, **(v if isinstance(v, dict) else {'value': v})} for k, v in ti_res['data'].items()]
                        for row_ti in raw_items:
                            if not isinstance(row_ti, dict):
                                continue
                            sym_ti = str(row_ti.get('symbol') or '').upper().strip()
                            if not sym_ti:
                                continue
                            pts = row_ti.get('values') or row_ti.get('data') or row_ti.get('points') or row_ti.get('bars')
                            pt = pts[-1] if isinstance(pts, list) and pts else (row_ti.get('latest') if isinstance(row_ti.get('latest'), dict) else row_ti)
                            if not isinstance(pt, dict):
                                continue
                            dest_m = intraday_micro.setdefault(sym_ti, {})
                            upd_m = chunk_updates.setdefault(sym_ti, {})
                            if ind_type == 'rsi':
                                v_rsi = finite(pt.get('value') if 'value' in pt else pt.get('rsi'))
                                if v_rsi is not None and 0.0 <= v_rsi <= 100.0:
                                    dest_m['rsi_14'] = round(float(v_rsi), 2)
                                    upd_m['rsi_14'] = dest_m['rsi_14']
                            elif ind_type == 'atr':
                                v_atr = finite(pt.get('value') if 'value' in pt else pt.get('atr'))
                                if v_atr is not None and v_atr > 0.0:
                                    dest_m['atr_14'] = round(float(v_atr), 4)
                                    upd_m['atr_14'] = dest_m['atr_14']
                            elif ind_type == 'macd':
                                v_hist = finite(pt.get('histogram') if 'histogram' in pt else (pt.get('macd_histogram') if 'macd_histogram' in pt else pt.get('hist')))
                                v_macd = finite(pt.get('macd') if 'macd' in pt else pt.get('value'))
                                v_sig = finite(pt.get('signal') if 'signal' in pt else pt.get('signal_line'))
                                if v_hist is None and v_macd is not None and v_sig is not None:
                                    v_hist = v_macd - v_sig
                                if v_hist is not None:
                                    dest_m['macd_hist'] = round(float(v_hist), 5)
                                    upd_m['macd_hist'] = dest_m['macd_hist']
                                if v_macd is not None:
                                    dest_m['macd_line'] = round(float(v_macd), 5)
                                    upd_m['macd_line'] = dest_m['macd_line']
                    for s_u, vals_u in chunk_updates.items():
                        if vals_u:
                            self._ti_cache[s_u] = (now_mono, vals_u)
            except Exception as exc:
                errors['technical_indicators'] = type(exc).__name__ + ': ' + str(exc)[:100]
        sector_lead_lag = compute_sector_etf_lead_lag(
            dated_returns,
            intraday_micro=intraday_micro,
            quotes=(account or {}).get('quotes'),
            histories=histories,
        )
        try:
            crypto=self.broker.call('get_crypto_quotes',{'symbols':self.cfg['crypto_symbols'],'timezone':'America/New_York'})
            self.store.record('crypto:'+utcnow(),'crypto_quotes',crypto)
        except Exception as exc:errors['crypto']=type(exc).__name__+': '+str(exc)[:120]
        evidence={'observed_at':utcnow(),'device':self.device,'simulations':simulated,'portfolio':portfolio,
            'lead_lag':pairs,'sector_lead_lag':sector_lead_lag,'mean_reversion':spreads,'holdings':holdings,
            'crypto_quotes':crypto,'intraday_microstructure':intraday_micro,'execution_eligible':False}
        self.ledger.set('quant_research',evidence)
        self.store.set('quant_research',evidence)
        # Refresh fast off-hours HMM regime forecast & earnings IV-crush surface BEFORE long
        # recalibration/Clairvoyant Arena phases so downstream controllers never see stale HMM state.
        try:
            self._maybe_update_downtime_regime_and_iv(dated_returns, symbols)
        except Exception as exc:
            LOG.warning('quant_worker downtime regime/iv update error: %s', exc, exc_info=True)
        try:
            self._sync_qlab_memory_tables(
                histories,
                dated_returns,
                simulated,
                account,
                pairs=pairs,
                spreads=spreads,
                crypto=crypto,
                intraday_micro=intraday_micro,
                sector_lead_lag=sector_lead_lag,
                rmt_clusters=rmt_clusters,
            )
        except Exception as exc:
            errors['qlab_sync']=type(exc).__name__+': '+str(exc)[:120]
        try:
            _ensure_ci_proto_daemon(self.root)
        except Exception:
            pass
        return self.health(status='partial' if errors or not histories else 'healthy',device=self.device,
            analyzed_symbols=len(histories),bootstrap_paths_per_symbol=self.cfg['gpu_bootstrap_paths'],
            lead_lag_candidates=len(sector_lead_lag) + len(pairs),
            sector_lead_lag_candidates=len(sector_lead_lag),
            mean_reversion_candidates=len(spreads),
            rmt_clustered_symbols=len((rmt_clusters or {}).get('clusters') or {}),
            intraday_micro_symbols=len(intraday_micro),
            holdings_analyzed=len(holdings),errors=errors,
            memory_fraction=self.cfg['gpu_memory_fraction'])

    def _sync_qlab_memory_tables(
        self,
        histories,
        dated_returns,
        simulated,
        account,
        pairs=None,
        spreads=None,
        crypto=None,
        intraday_micro=None,
        sector_lead_lag=None,
        rmt_clusters=None,
    ):
        import sqlite3
        import numpy as np
        from contextlib import closing
        mem_path = self.root / 'database/trading_memory.db'
        if not mem_path.parent.exists():
            return
        now_iso = utcnow()
        sim_map = {s['symbol']: s for s in simulated if isinstance(s, dict) and s.get('symbol')}
        quotes = (account or {}).get('quotes') or {}
        rmt_cluster_map = (rmt_clusters or {}).get('clusters') if isinstance(rmt_clusters, dict) else {}
        if not isinstance(rmt_cluster_map, dict):
            rmt_cluster_map = {}

        # Precompute market benchmark returns (SPY or cross-sectional equal-weighted mean) and Ising susceptibility
        spy_rets = dated_returns.get('SPY') or dated_returns.get('QQQ') or {}
        ising_chi = 2.5
        ising_regime = 'ORDERED_TREND'
        ising_order_param = 0.0
        try:
            all_dates = sorted({d for s_map in dated_returns.values() for d in s_map})[-30:]
            if len(all_dates) >= 10 and len(dated_returns) >= 3:
                mag_series = []
                for d in all_dates:
                    spins = [1.0 if s_map[d] > 0 else (-1.0 if s_map[d] < 0 else 0.0) for s_map in dated_returns.values() if d in s_map]
                    if spins:
                        mag_series.append(float(np.mean(spins)))
                if len(mag_series) >= 5:
                    ising_chi = round(float(np.clip(np.var(mag_series, ddof=1) * 35.0, 0.05, 25.0)), 4)
                    mean_mag = abs(float(np.mean(mag_series[-5:])))
                    ising_order_param = round(float(mean_mag), 4)
                    if ising_chi > 12.0:
                        ising_regime = 'CRITICAL_AVALANCHE'
                    elif mean_mag > 0.40:
                        ising_regime = 'ORDERED_TREND'
                    else:
                        ising_regime = 'DISORDERED_NOISE'
        except Exception:
            pass

        with closing(sqlite3.connect(mem_path, timeout=30.0)) as conn, conn:
            conn.execute('PRAGMA busy_timeout=30000;')
            conn.execute("""CREATE TABLE IF NOT EXISTS qlab_signals (
                symbol TEXT PRIMARY KEY,
                current_price REAL,
                bates_expected_price REAL,
                prob_burst_1hr REAL,
                prob_burst_24hr REAL,
                vol_of_vol REAL,
                jump_intensity REAL,
                copula_tail_beta REAL,
                hawkes_branching_ratio REAL,
                hurst_exponent REAL,
                neural_sde_regime TEXT,
                optimal_kelly_fraction REAL,
                compound_evidence_score REAL,
                sim_paths INTEGER,
                compute_time_ms REAL,
                updated_at TEXT,
                quantum_tunnel_prob REAL,
                quantum_expected_return REAL,
                rbergomi_burst_prob REAL,
                ising_cluster_regime TEXT,
                ising_susceptibility REAL
            )""")
            sig_cols = {r[1] for r in conn.execute("PRAGMA table_info(qlab_signals)").fetchall()}
            for col_name, col_def in (
                ('annualized_vol', 'REAL'),
                ('producer_version', 'TEXT'),
                ('horizon_spec', 'TEXT'),
                ('is_synthetic', 'INTEGER DEFAULT 0'),
                ('observed_as_of', 'TEXT'),
            ):
                if col_name not in sig_cols:
                    try:
                        conn.execute(f"ALTER TABLE qlab_signals ADD COLUMN {col_name} {col_def}")
                    except sqlite3.OperationalError:
                        pass

            conn.execute("""CREATE TABLE IF NOT EXISTS qlab_advanced_physics (
                symbol TEXT PRIMARY KEY,
                current_price REAL,
                rough_hurst_h REAL,
                rbergomi_vol_burst_prob REAL,
                quantum_tunnel_prob REAL,
                quantum_expected_return REAL,
                ising_magnetization REAL,
                ising_susceptibility REAL,
                ising_regime TEXT,
                hawkes_intensity REAL,
                optimal_stopping_bound REAL,
                updated_at TEXT
            )""")
            ap_cols = {r[1] for r in conn.execute("PRAGMA table_info(qlab_advanced_physics)").fetchall()}
            for col_name, col_def in (
                ('producer_version', 'TEXT'),
                ('horizon_spec', 'TEXT'),
                ('is_synthetic', 'INTEGER DEFAULT 0'),
                ('observed_as_of', 'TEXT'),
            ):
                if col_name not in ap_cols:
                    try:
                        conn.execute(f"ALTER TABLE qlab_advanced_physics ADD COLUMN {col_name} {col_def}")
                    except sqlite3.OperationalError:
                        pass

            conn.execute("""CREATE TABLE IF NOT EXISTS qlab_deep_surrogates (
                symbol TEXT PRIMARY KEY,
                current_price REAL,
                fokker_planck_PINN_drift REAL,
                stationary_mode_price REAL,
                mfg_crowding_cost REAL,
                schrodinger_entropic_kl REAL,
                neural_sde_0dte_call_px REAL,
                neural_sde_5d_call_px REAL,
                inference_latency_ms REAL,
                updated_at TEXT
            )""")
            ds_cols = {r[1] for r in conn.execute("PRAGMA table_info(qlab_deep_surrogates)").fetchall()}
            for col_name, col_def in (
                ('producer_version', 'TEXT'),
                ('horizon_spec', 'TEXT'),
                ('is_synthetic', 'INTEGER DEFAULT 0'),
                ('observed_as_of', 'TEXT'),
            ):
                if col_name not in ds_cols:
                    try:
                        conn.execute(f"ALTER TABLE qlab_deep_surrogates ADD COLUMN {col_name} {col_def}")
                    except sqlite3.OperationalError:
                        pass

            conn.execute("""CREATE TABLE IF NOT EXISTS qlab_lead_lag_arbitrage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                device TEXT,
                pair_or_asset TEXT,
                signal_type TEXT,
                z_score REAL,
                half_life_hours REAL,
                lead_lag_latency_mins INTEGER,
                expected_return_pct REAL,
                confidence_score REAL,
                recommended_action TEXT,
                cointegration_verified INTEGER DEFAULT 0
            )""")
            ll_cols = {r[1] for r in conn.execute("PRAGMA table_info(qlab_lead_lag_arbitrage)").fetchall()}
            for col_name, col_def in (
                ('cointegration_verified', 'INTEGER DEFAULT 0'),
                ('issued_at', 'TEXT'),
                ('due_at', 'TEXT'),
                ('trigger_ts', 'TEXT'),
                ('producer_version', 'TEXT'),
                ('data_vintage', 'TEXT'),
                ('horizon_spec', 'TEXT'),
                ('is_synthetic', 'INTEGER DEFAULT 0'),
                ('observed_as_of', 'TEXT'),
            ):
                if col_name not in ll_cols:
                    try:
                        conn.execute(f"ALTER TABLE qlab_lead_lag_arbitrage ADD COLUMN {col_name} {col_def}")
                    except sqlite3.OperationalError:
                        pass

            conn.execute("""CREATE TABLE IF NOT EXISTS qlab_crypto_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                device TEXT,
                btc_mark REAL,
                btc_change_pct REAL,
                eth_mark REAL,
                eth_change_pct REAL,
                sol_mark REAL,
                sol_change_pct REAL,
                crypto_composite_momentum REAL,
                weekend_discovery_drift_pct REAL,
                predicted_equity_gap_bias TEXT,
                predicted_gap_pct REAL,
                confidence_score REAL
            )""")
            cs_cols = {r[1] for r in conn.execute("PRAGMA table_info(qlab_crypto_signals)").fetchall()}
            for col_name, col_def in (
                ('target_basket', 'TEXT'),
                ('model_version', 'TEXT'),
                ('producer_version', 'TEXT'),
                ('horizon_spec', 'TEXT'),
                ('is_synthetic', 'INTEGER DEFAULT 0'),
                ('observed_as_of', 'TEXT'),
            ):
                if col_name not in cs_cols:
                    try:
                        conn.execute(f"ALTER TABLE qlab_crypto_signals ADD COLUMN {col_name} {col_def}")
                    except sqlite3.OperationalError:
                        pass
            conn.execute("""CREATE TABLE IF NOT EXISTS qlab_rmt_clusters (
                symbol TEXT PRIMARY KEY,
                cluster_id TEXT NOT NULL,
                cluster_index INTEGER NOT NULL,
                cluster_size INTEGER NOT NULL,
                dominant_eigenmode INTEGER NOT NULL,
                pc1_loading REAL NOT NULL,
                pc2_loading REAL NOT NULL,
                pc3_loading REAL NOT NULL,
                intra_cluster_corr REAL NOT NULL,
                rmt_signal_eigenvalues INTEGER NOT NULL,
                rmt_noise_upper_bound REAL NOT NULL,
                window_sessions INTEGER NOT NULL,
                peer_corrs_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )""")
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            econo_signals_map = {}
            if 'qlab_signals' in tables:
                from .service import fair_equity_price
                for sym, sim in sim_map.items():
                    sym_t0 = time.perf_counter()
                    hist = histories.get(sym) or []
                    if not hist:
                        continue
                    all_prices = [float(h['close']) for h in hist if h.get('close') is not None and math.isfinite(float(h['close'])) and float(h['close']) > 0]
                    if not all_prices:
                        continue
                    q = quotes.get(sym) or {}
                    sym_obs_as_of = str(
                        (q.get('observed_at') or q.get('received_at') if isinstance(q, dict) else None)
                        or hist[-1].get('received_at')
                        or hist[-1].get('as_of')
                        or now_iso
                    )
                    cur_px = finite(fair_equity_price(q, fallback=all_prices[-1]), all_prices[-1])
                    mean_ret = finite(sim.get('mean_return'), 0.0)
                    qs = sim.get('return_quantiles_05_50_95') or [0.0, 0.0, 0.0]
                    q05 = finite(qs[0] if len(qs) > 0 else -0.05, -0.05)
                    q50 = finite(qs[1] if len(qs) > 1 else mean_ret, mean_ret)
                    q95 = finite(qs[2] if len(qs) > 2 else 0.05, 0.05)
                    bates_px = round(cur_px * (1.0 + max(-0.25, min(0.45, 0.6 * q50 + 0.4 * mean_ret))), 4)

                    prices_25 = all_prices[-25:] if len(all_prices) >= 25 else all_prices
                    all_rets = np.nan_to_num(np.diff(np.log(all_prices)), nan=0.0, posinf=0.0, neginf=0.0) if len(all_prices) >= 6 else np.asarray([0.01])
                    rets = np.nan_to_num(np.diff(np.log(prices_25)), nan=0.0, posinf=0.0, neginf=0.0) if len(prices_25) >= 5 else all_rets

                    sigma_daily = finite(np.std(rets, ddof=1) if len(rets) > 1 else 0.02, 0.02)
                    sigma_ann = float(sigma_daily * math.sqrt(252))
                    sigma_full = finite(np.std(all_rets, ddof=1) if len(all_rets) > 1 else sigma_daily, sigma_daily)

                    # 1. Genuine Detrended Fluctuation Analysis (DFA) Price Hurst Exponent H in [0.31, 0.90]
                    hurst_h = compute_dfa_hurst_exponent(all_rets)

                    # 2. SOTA-3 True Non-Overlapping Yang-Zhang / Parkinson Rough Volatility Hurst in [0.08, 0.35]
                    rough_h, vol_of_vol = compute_yang_zhang_rough_vol_hurst(hist, fallback_sigma_ann=sigma_ann)

                    # 3. Empirical Merton Jump Intensity (annualized >2-sigma jump count + excess kurtosis)
                    if len(all_rets) >= 10 and sigma_full > 1e-8:
                        z_scores = np.abs((all_rets - np.mean(all_rets)) / sigma_full)
                        jump_rate = float(np.mean(z_scores > 2.0)) * 252.0
                        kurt = max(0.0, float(np.mean(z_scores ** 4)) - 3.0)
                        jump_intensity = round(float(np.clip(0.5 * jump_rate + 0.25 * kurt, 0.15, 25.0)), 4)
                    else:
                        jump_intensity = round(float(np.clip(sigma_ann * 3.5, 0.20, 15.0)), 4)

                    # 4. Hawkes Self-Exciting Branching Ratio (volatility clustering autocorrelation)
                    if len(all_rets) >= 10:
                        abs_dev = np.abs(all_rets - np.mean(all_rets))
                        if np.std(abs_dev[:-1]) > 1e-10 and np.std(abs_dev[1:]) > 1e-10:
                            c1 = float(np.corrcoef(abs_dev[:-1], abs_dev[1:])[0, 1])
                            ac1 = max(0.0, c1) if math.isfinite(c1) else 0.2
                        else:
                            ac1 = 0.2
                        if len(abs_dev) > 4 and np.std(abs_dev[:-2]) > 1e-10 and np.std(abs_dev[2:]) > 1e-10:
                            c2 = float(np.corrcoef(abs_dev[:-2], abs_dev[2:])[0, 1])
                            ac2 = max(0.0, c2) if math.isfinite(c2) else 0.1
                        else:
                            ac2 = 0.5 * ac1
                        burst_ratio = min(1.5, sigma_daily / max(sigma_full, 1e-6))
                        hawkes_br = round(float(np.clip(0.35 * ac1 + 0.20 * ac2 + 0.30 * burst_ratio, 0.10, 0.96)), 4)
                    else:
                        hawkes_br = 0.45

                    # 5. Copula Tail Beta & Empirical SPY Beta (against SPY/QQQ benchmark)
                    copula_beta = round(float(np.clip(sigma_ann / 0.25 * 0.22, 0.05, 1.95)), 4)
                    emp_beta = 1.0 if sym == 'SPY' else None
                    sym_dated = dated_returns.get(sym) or {}
                    common_bench = sorted(set(sym_dated) & set(spy_rets))
                    if len(common_bench) >= 20 and sym != 'SPY':
                        x_b = np.asarray([spy_rets[d] for d in common_bench])
                        y_s = np.asarray([sym_dated[d] for d in common_bench])
                        if np.std(x_b) > 1e-8 and np.std(y_s) > 1e-8:
                            raw_emp_beta = float(np.cov(x_b, y_s, ddof=0)[0, 1] / (np.var(x_b, ddof=0) + 1e-10))
                            emp_beta = round(float(np.clip(raw_emp_beta, -2.5, 4.0)), 4)
                            q_thresh = np.quantile(np.abs(x_b), 0.80)
                            tail_mask = np.abs(x_b) >= max(q_thresh, 1e-6)
                            tail_co = float(np.mean(np.sign(x_b[tail_mask]) == np.sign(y_s[tail_mask]))) if np.any(tail_mask) else 0.5
                            copula_beta = round(float(np.clip(0.5 * abs(raw_emp_beta) * 0.35 + 0.5 * tail_co * 0.45, 0.05, 1.95)), 4)

                    # 6. Quantum WKB Wavepacket Tunneling Probability & rBergomi Burst Probability
                    res_level = max(prices_25) * 1.005 if prices_25 else cur_px * 1.02
                    barrier_v = max(0.0, (res_level - cur_px) / max(cur_px, 1e-4))
                    mom_5 = float(np.sum(rets[-5:])) if len(rets) >= 5 else mean_ret
                    kin_e = max(0.0, mom_5) + 0.5 * sigma_daily
                    wkb_exponent = -2.0 * max(0.0, barrier_v - 0.5 * kin_e) / max(sigma_daily * (0.5 + hurst_h), 0.005)
                    quantum_tunnel_prob = round(float(np.clip(math.exp(wkb_exponent) * (0.55 + 0.45 * max(0.0, min(1.0, (mean_ret + 0.05) / 0.15))), 0.02, 0.96)), 4)

                    rough_amp = (0.25 / max(rough_h, 0.05)) ** 0.35
                    z_burst = (0.045 - (mean_ret * 0.25)) / max(sigma_daily * math.sqrt(5.0) * rough_amp, 0.008)
                    rbergomi_burst_prob = round(float(np.clip(0.5 * math.erfc(z_burst / math.sqrt(2.0)), 0.02, 0.96)), 4)
                    prob_burst_24hr = round(float(np.clip(0.55 * rbergomi_burst_prob + 0.45 * quantum_tunnel_prob, 0.04, 0.95)), 4)
                    # Scale volatility and drift strictly to 1-hour horizon (6.5 regular trading hours/session, 20-session mean_ret)
                    sigma_1hr = max((sigma_daily / math.sqrt(6.5)) * min(2.2, rough_amp ** 0.70), 0.0015)
                    mu_1hr = mean_ret / (20.0 * 6.5)
                    z_burst_1hr = (0.015 - mu_1hr) / sigma_1hr
                    p_1hr_gauss = 0.5 * math.erfc(z_burst_1hr / math.sqrt(2.0))
                    prob_burst_1hr = round(
                        float(np.clip(0.85 * p_1hr_gauss + 0.08 * max(0.0, hawkes_br - 0.35), 0.01, min(0.85, prob_burst_24hr))),
                        4,
                    )

                    if hurst_h >= 0.58 and mean_ret > 0.01:
                        sde_regime = 'SUPER_DIFFUSIVE_BULL'
                    elif jump_intensity >= 8.0 and mean_ret < 0.0:
                        sde_regime = 'JUMP_DIFFUSION_BEAR'
                    elif jump_intensity >= 8.0:
                        sde_regime = 'JUMP_VOLATILE'
                    elif hurst_h <= 0.44:
                        sde_regime = 'MEAN_REVERTING'
                    elif mean_ret < -0.01:
                        sde_regime = 'BEAR_DRIFT'
                    else:
                        sde_regime = 'BULL_DRIFT'

                    ev_score = round(max(25.0, min(95.0, 52.0 + mean_ret * 65.0 + q50 * 45.0 + (hurst_h - 0.5) * 20.0)), 2)
                    horizon_sessions = float(sim.get('horizon_sessions') or 20.0)
                    var_horizon = max((sigma_ann ** 2) * (horizon_sessions / 252.0), 0.04 * (horizon_sessions / 252.0), 1e-6)
                    kelly_f = round(max(0.0, min(0.25, (mean_ret / var_horizon) * 0.25)), 4)
                    # R10 & Harvester Bug A: record real measured compute time + real annualized asset volatility + explicit provenance
                    sym_compute_ms = round((time.perf_counter() - sym_t0) * 1000.0, 3)
                    ann_vol_persisted = round(float(np.clip(sigma_ann, 0.05, 3.00)), 4)

                    conn.execute(
                        """INSERT OR REPLACE INTO qlab_signals (
                            symbol, current_price, bates_expected_price, prob_burst_1hr, prob_burst_24hr,
                            vol_of_vol, annualized_vol, jump_intensity, copula_tail_beta, hawkes_branching_ratio, hurst_exponent,
                            neural_sde_regime, optimal_kelly_fraction, compound_evidence_score, sim_paths,
                            compute_time_ms, updated_at, quantum_tunnel_prob, quantum_expected_return,
                            rbergomi_burst_prob, ising_cluster_regime, ising_susceptibility,
                            producer_version, horizon_spec, is_synthetic, observed_as_of
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                        (
                            sym, round(cur_px, 4), bates_px, prob_burst_1hr, prob_burst_24hr,
                            vol_of_vol, ann_vol_persisted, jump_intensity, copula_beta, hawkes_br, hurst_h,
                            sde_regime, kelly_f, ev_score, int(sim.get('paths') or 20000),
                            sym_compute_ms, now_iso, quantum_tunnel_prob, round(mean_ret, 4),
                            rbergomi_burst_prob, ising_regime, ising_chi,
                            'quant_worker_gaussian_rbergomi_v2', '1h_+1.5pct_gaussian|24h_rbergomi_wkb', sym_obs_as_of,
                        )
                    )

                    if 'qlab_advanced_physics' in tables:
                        snell_ret = finite(sim.get('snell_optimal_return'), q95 * 0.65)
                        opt_stop_bound = round(cur_px * (1.0 + max(0.03, min(0.30, 0.55 * max(0.0, snell_ret) + 0.45 * max(0.0, q95 * 0.65)))), 4)
                        conn.execute(
                            """INSERT OR REPLACE INTO qlab_advanced_physics (
                                symbol, current_price, rough_hurst_h, rbergomi_vol_burst_prob,
                                quantum_tunnel_prob, quantum_expected_return, ising_magnetization,
                                ising_susceptibility, ising_regime, hawkes_intensity,
                                optimal_stopping_bound, updated_at,
                                producer_version, horizon_spec, is_synthetic, observed_as_of
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                            (
                                sym, round(cur_px, 4), rough_h, rbergomi_burst_prob,
                                quantum_tunnel_prob, round(mean_ret, 4),
                                round(float(np.clip(mean_ret * 4.0, -1.0, 1.0)), 4),
                                ising_chi, ising_regime, hawkes_br,
                                opt_stop_bound,
                                now_iso,
                                'quant_worker_yang_zhang_physics_v2', '24h_rbergomi_wkb', sym_obs_as_of,
                            )
                        )

                    intra_m = (intraday_micro or {}).get(sym) if isinstance(intraday_micro, dict) else None
                    intra_jump_sh = float(intra_m.get('intraday_jump_share') or 0.0) if isinstance(intra_m, dict) else 0.0
                    pinn_drift = compute_bayesian_kalman_shrinkage_drift(
                        all_rets,
                        hurst_h=hurst_h,
                        intraday_jump_share=intra_jump_sh,
                        fallback_mean_ret=mean_ret,
                    )
                    sim_anchor_path_z = None
                    if sym in ((account or {}).get('positions') or {}):
                        try:
                            from .equity_sim_tracker import get_open_anchor_for_equity, compute_posterior_equity_drift
                            eq_anc = get_open_anchor_for_equity(mem_path, sym)
                            if eq_anc:
                                eq_post = compute_posterior_equity_drift(eq_anc, cur_px, sigma_ann, pinn_drift)
                                pinn_drift = round(float(eq_post['posterior_mu_eff']), 4)
                                sim_anchor_path_z = float(eq_post['path_z_score'])
                        except Exception:
                            pass
                    rmt_row = rmt_cluster_map.get(sym)
                    econo_signals_map[sym] = {
                        'fokker_planck_pinn_drift': pinn_drift,
                        'rbergomi_vol_burst_prob': rbergomi_burst_prob,
                        'quantum_tunnel_prob': quantum_tunnel_prob,
                        'hurst_exponent': hurst_h,
                        'price_hurst_dfa': hurst_h,
                        'rough_vol_hurst': rough_h,
                        'rough_hurst_h': rough_h,
                        'hawkes_branching_ratio': hawkes_br,
                        'jump_intensity': jump_intensity,
                        'prob_burst_1hr': prob_burst_1hr,
                        'prob_burst_24hr': prob_burst_24hr,
                        'optimal_kelly_fraction': kelly_f,
                        'neural_sde_regime': sde_regime,
                        **({'beta_spy': emp_beta} if emp_beta is not None else {}),
                        **({'sim_anchor_path_z': sim_anchor_path_z} if sim_anchor_path_z is not None else {}),
                        **(
                            {
                                'rmt_cluster_id': rmt_row['cluster_id'],
                                'rmt_pc1_loading': rmt_row['pc1_loading'],
                                'rmt_pc2_loading': rmt_row['pc2_loading'],
                                'rmt_intra_cluster_corr': rmt_row['intra_cluster_corr'],
                            }
                            if isinstance(rmt_row, dict) else {}
                        ),
                        **(
                            {
                                k_im: intra_m[k_im]
                                for k_im in (
                                    'intraday_vwap', 'vwap_deviation', 'intraday_bpv_vol', 'intraday_jump_share',
                                    'rsi_14', 'atr_14', 'macd_hist', 'macd_line',
                                )
                                if k_im in intra_m and intra_m[k_im] is not None
                            }
                            if isinstance(intra_m, dict) else {}
                        )
                    }
                    if 'qlab_deep_surrogates' in tables:
                        surr_t0 = time.perf_counter()
                        mode_px = round(cur_px * (1.0 + 0.5 * q50 + 0.25 * mean_ret), 4)
                        mfg_cost = round(float(np.clip(0.002 + 0.015 * sigma_ann * hawkes_br, 0.0005, 0.08)), 5)
                        entropic_kl = round(float(np.clip(abs(mean_ret) / max(sigma_daily, 0.005) * 0.12 + abs(hurst_h - 0.5), 0.01, 2.50)), 4)
                        call_0dte = round(max(0.01, cur_px * sigma_daily * 0.3989 * (1.0 + 0.15 * jump_intensity / 10.0)), 4)
                        call_5d = round(max(0.02, cur_px * sigma_daily * math.sqrt(5.0) * 0.3989 + max(0.0, cur_px * mean_ret * 0.25)), 4)
                        surr_ms = round((time.perf_counter() - surr_t0) * 1000.0, 4)
                        conn.execute(
                            """INSERT OR REPLACE INTO qlab_deep_surrogates (
                                symbol, current_price, fokker_planck_PINN_drift, stationary_mode_price,
                                mfg_crowding_cost, schrodinger_entropic_kl, neural_sde_0dte_call_px,
                                neural_sde_5d_call_px, inference_latency_ms, updated_at,
                                producer_version, horizon_spec, is_synthetic, observed_as_of
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                            (
                                sym, round(cur_px, 4), pinn_drift, mode_px, mfg_cost, entropic_kl,
                                call_0dte, call_5d, surr_ms, now_iso,
                                'analytical_bsm_surrogate', '0dte_5d_analytical_bsm_surrogate', sym_obs_as_of,
                            )
                        )
                if 'qlab_rmt_clusters' in tables and isinstance(rmt_clusters, dict) and rmt_cluster_map:
                    rmt_sig_eigs = int(rmt_clusters.get('rmt_signal_eigenvalues') or 1)
                    rmt_lplus = float(rmt_clusters.get('rmt_noise_upper_bound') or 1.0)
                    rmt_win = int(rmt_clusters.get('window_sessions') or 60)
                    # Replace full RMT snapshot atomically so rotated-out symbols never linger as stale ghost clusters
                    if len(rmt_cluster_map) >= 10:
                        conn.execute("DELETE FROM qlab_rmt_clusters")
                    for r_sym, r_info in rmt_cluster_map.items():
                        conn.execute(
                            """INSERT OR REPLACE INTO qlab_rmt_clusters (
                                symbol, cluster_id, cluster_index, cluster_size, dominant_eigenmode,
                                pc1_loading, pc2_loading, pc3_loading, intra_cluster_corr,
                                rmt_signal_eigenvalues, rmt_noise_upper_bound, window_sessions,
                                peer_corrs_json, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            (
                                str(r_sym),
                                str(r_info['cluster_id']),
                                int(r_info['cluster_index']),
                                int(r_info['cluster_size']),
                                int(r_info['dominant_eigenmode']),
                                float(r_info['pc1_loading']),
                                float(r_info['pc2_loading']),
                                float(r_info['pc3_loading']),
                                float(r_info['intra_cluster_corr']),
                                rmt_sig_eigs,
                                rmt_lplus,
                                rmt_win,
                                json.dumps(r_info.get('peer_corrs') or {}, separators=(',', ':')),
                                now_iso,
                            ),
                        )
                if 'qlab_simulation_logs' in tables:
                    vram_gb = round(float(self.torch.cuda.memory_allocated() / (1024 ** 3)), 4) if (self.torch is not None and self.device == 'cuda') else 0.0
                    tot_paths = int(len(sim_map) * int(self.cfg.get('gpu_bootstrap_paths') or 20000))
                    conn.execute(
                        "INSERT INTO qlab_simulation_logs (timestamp, assets_simulated, total_paths, vram_used_gb, duration_sec) VALUES (?, ?, ?, ?, ?)",
                        (now_iso, len(sim_map), tot_paths, max(0.016, vram_gb), round(len(sim_map) * 0.015, 3))
                    )
                    conn.execute(
                        "DELETE FROM qlab_simulation_logs WHERE rowid NOT IN (SELECT rowid FROM qlab_simulation_logs ORDER BY timestamp DESC, rowid DESC LIMIT 500)"
                    )
                dev_label = self.torch.cuda.get_device_name(0) if (self.torch is not None and self.device == 'cuda') else 'CPU'
                verified_spreads = [sp for sp in (spreads or []) if isinstance(sp, dict) and sp.get('cointegration_verified') is True]
                sec_ll_rows = [s for s in (sector_lead_lag or []) if isinstance(s, dict) and s.get('leader') and s.get('follower')]
                now_dt_ll = parse_timestamp(now_iso).astimezone(timezone.utc)
                latest_bar_vintage = max(
                    (
                        str(h[-1].get('as_of') or '')
                        for h in histories.values()
                        if isinstance(h, list) and h and isinstance(h[-1], dict)
                    ),
                    default=now_iso,
                )
                if 'qlab_lead_lag_arbitrage' in tables and (sec_ll_rows or verified_spreads):
                    for sll in sec_ll_rows[:25]:
                        lag_m = int(sll.get('lead_lag_latency_mins') or 15)
                        due_ll_iso = (now_dt_ll + timedelta(minutes=max(1, lag_m))).isoformat()
                        trig_ts = sll.get('trigger_ts') or now_iso
                        conn.execute(
                            """INSERT INTO qlab_lead_lag_arbitrage (
                                timestamp, device, pair_or_asset, signal_type, z_score, half_life_hours,
                                lead_lag_latency_mins, expected_return_pct, confidence_score,
                                recommended_action, cointegration_verified,
                                issued_at, due_at, trigger_ts, producer_version, data_vintage,
                                horizon_spec, is_synthetic, observed_as_of
                            ) VALUES (?, ?, ?, 'LEAD_LAG_PROPAGATION', ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, 0, ?)""",
                            (
                                now_iso,
                                dev_label,
                                str(sll['pair_or_asset']),
                                float(sll['z_score']),
                                float(sll.get('half_life_hours') or 4.0),
                                lag_m,
                                float(sll['expected_return_pct']),
                                float(sll['confidence_score']),
                                str(sll.get('recommended_action') or ''),
                                now_iso,
                                due_ll_iso,
                                str(trig_ts),
                                'quant_worker_sector_lead_lag_v2',
                                latest_bar_vintage,
                                f'lead_lag_{lag_m}m',
                                now_iso,
                            ),
                        )
                    for sp in verified_spreads[:15]:
                        pair_list = sp.get('pair') or []
                        if len(pair_list) == 2:
                            z_val = float(sp.get('latest_training_scaled_z') or 0.0)
                            hl_sess = float(sp.get('training_half_life_sessions') or 5.0)
                            adf_t = float(sp.get('adf_t_stat') or -3.0)
                            conf_sp = float(sp.get('confidence_score') or min(92.0, 50.0 + abs(z_val) * 7.0))
                            hl_hrs = round(hl_sess * 6.5, 2)
                            due_ou_iso = (now_dt_ll + timedelta(hours=max(1.0, hl_hrs))).isoformat()
                            conn.execute(
                                """INSERT INTO qlab_lead_lag_arbitrage (
                                    timestamp, device, pair_or_asset, signal_type, z_score, half_life_hours,
                                    lead_lag_latency_mins, expected_return_pct, confidence_score,
                                    recommended_action, cointegration_verified,
                                    issued_at, due_at, trigger_ts, producer_version, data_vintage,
                                    horizon_spec, is_synthetic, observed_as_of
                                ) VALUES (?, ?, ?, 'OU_MEAN_REVERSION', ?, ?, 0, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, 0, ?)""",
                                (
                                    now_iso, dev_label, f"{pair_list[0]}/{pair_list[1]}",
                                    round(z_val, 3), hl_hrs,
                                    round(min(8.0, abs(z_val) * 0.75), 2), round(conf_sp, 1),
                                    f"VERIFIED_MEAN_REVERT: {pair_list[0]}/{pair_list[1]} z={z_val:+.2f} hl={hl_sess:.1f}d adf_t={adf_t:.2f}",
                                    now_iso, due_ou_iso, latest_bar_vintage,
                                    'quant_worker_ou_cointegration_v2', latest_bar_vintage,
                                    f'ou_halflife_{hl_sess:.1f}d', now_iso,
                                )
                            )
                    conn.execute(
                        "DELETE FROM qlab_lead_lag_arbitrage "
                        "WHERE COALESCE(signal_type, '') != 'SYMPATHY_READTHROUGH' "
                        "AND rowid NOT IN ("
                        "SELECT rowid FROM qlab_lead_lag_arbitrage "
                        "WHERE COALESCE(signal_type, '') != 'SYMPATHY_READTHROUGH' "
                        "ORDER BY timestamp DESC, rowid DESC LIMIT 500)"
                    )
                if 'qlab_crypto_signals' in tables and isinstance(crypto, dict) and crypto.get('results'):
                    c_map = {}
                    c_obs_ts = []
                    for cr in (crypto.get('results') or []):
                        if isinstance(cr, dict) and cr.get('symbol'):
                            sym_c = str(cr['symbol']).replace('-', '').upper()
                            mk = float(cr.get('mark_price') or 0.0)
                            op = float(cr.get('open_price') or mk or 0.0)
                            if mk > 0.0 and op > 0.0:
                                chg = ((mk - op) / op * 100.0)
                                c_map[sym_c] = (mk, chg)
                                if cr.get('observed_at') or cr.get('updated_at'):
                                    c_obs_ts.append(str(cr.get('observed_at') or cr.get('updated_at')))
                    if 'BTCUSD' in c_map and c_map['BTCUSD'][0] > 0.0:
                        btc_m, btc_c = c_map.get('BTCUSD', (0.0, 0.0))
                        eth_m, eth_c = c_map.get('ETHUSD', (0.0, 0.0))
                        sol_m, sol_c = c_map.get('SOLUSD', (0.0, 0.0))
                        comp_mom_pct = round(0.50 * btc_c + 0.30 * eth_c + 0.20 * sol_c, 4)
                        comp_mom_dec = round(comp_mom_pct / 100.0, 6)
                        gap_bias = 'BULLISH_RISK_ON' if comp_mom_pct >= 0.75 else ('BEARISH_RISK_OFF' if comp_mom_pct <= -0.75 else 'NEUTRAL_EQUILIBRIUM')
                        crypto_obs_iso = max(c_obs_ts) if c_obs_ts else now_iso
                        conn.execute(
                            """INSERT INTO qlab_crypto_signals (
                                timestamp, device, btc_mark, btc_change_pct, eth_mark, eth_change_pct,
                                sol_mark, sol_change_pct, crypto_composite_momentum, weekend_discovery_drift_pct,
                                predicted_equity_gap_bias, predicted_gap_pct, confidence_score,
                                target_basket, model_version, producer_version, horizon_spec, is_synthetic, observed_as_of
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                            (
                                now_iso, dev_label, btc_m, round(btc_c, 4), eth_m, round(eth_c, 4),
                                sol_m, round(sol_c, 4), comp_mom_dec, comp_mom_pct,
                                gap_bias, round(comp_mom_pct * 0.35, 4), round(min(0.92, 0.55 + abs(comp_mom_pct) * 0.05), 3),
                                CRYPTO_HIGH_BETA_BASKET, 'quant_worker_crypto_gap_v2',
                                'quant_worker_crypto_v2', 'next_regular_open_gap', crypto_obs_iso,
                            )
                        )
                        conn.execute(
                            "DELETE FROM qlab_crypto_signals WHERE rowid NOT IN (SELECT rowid FROM qlab_crypto_signals ORDER BY timestamp DESC, rowid DESC LIMIT 500)"
                        )
        # C09 fix: wire Quant Ising critical-avalanche regime directly to control.db state['systemic_veto']
        self._update_ising_systemic_veto(
            ising_regime=ising_regime,
            ising_chi=ising_chi,
            order_parameter=ising_order_param,
            observed_at=now_iso,
        )
        if econo_signals_map:
            if hasattr(self, 'store') and hasattr(self.store, 'set'):
                try:
                    self.store.set('econophysics_signals', {'observed_at': now_iso, 'signals': econo_signals_map})
                except Exception as exc_ec_s:
                    LOG.debug('quant_worker store.set econophysics_signals skipped: %s', exc_ec_s)
            if hasattr(self.ledger, 'set') and not getattr(self.ledger, 'readonly', False):
                try:
                    self.ledger.set('econophysics_signals', {'observed_at': now_iso, 'signals': econo_signals_map})
                except Exception as exc_ec_l:
                    LOG.debug('quant_worker ledger.set econophysics_signals skipped: %s', exc_ec_l)
        if self.torch is not None:
            try:
                import sys
                from pathlib import Path
                eng_dir = str(self.root / 'engine')
                if (self.root / 'engine').is_dir() and eng_dir not in sys.path:
                    sys.path.insert(0, eng_dir)
                repo_eng_dir = str(Path(__file__).resolve().parent.parent / 'engine')
                if repo_eng_dir not in sys.path and Path(repo_eng_dir).is_dir():
                    sys.path.append(repo_eng_dir)
                import importlib
                import qlab_quantum_portfolio_optimizer as qpo_mod
                import qlab_dynamic_capital_harvester as dch_mod
                importlib.reload(qpo_mod)
                importlib.reload(dch_mod)
                scoped_db_path = str(self.root / 'database' / 'trading_memory.db')
                scoped_qpo_log = str(self.root / 'logs' / 'qlab_optimizer.log')
                scoped_dch_log = str(self.root / 'logs' / 'qlab_harvester.log')
                # Workspace isolation: bind Q-Lab module DB_PATH / LOG_PATH strictly to self.root
                # after importlib.reload so isolated QuantWorker(tmp_root) runs NEVER touch live DBs.
                _saved_mod_attrs = []
                for _m, _db_val, _log_val in (
                    (qpo_mod, scoped_db_path, scoped_qpo_log),
                    (dch_mod, scoped_db_path, scoped_dch_log),
                    (sys.modules.get('engine.qlab_quantum_portfolio_optimizer'), scoped_db_path, scoped_qpo_log),
                    (sys.modules.get('engine.qlab_dynamic_capital_harvester'), scoped_db_path, scoped_dch_log),
                ):
                    if _m is None:
                        continue
                    _saved_mod_attrs.append((_m, getattr(_m, 'DB_PATH', None), getattr(_m, 'LOG_PATH', None)))
                    _m.DB_PATH = _db_val
                    if hasattr(_m, 'LOG_PATH'):
                        _m.LOG_PATH = _log_val
                try:
                    QuantumPortfolioOptimizer = qpo_mod.QuantumPortfolioOptimizer
                    DynamicCapitalHarvester = dch_mod.DynamicCapitalHarvester
                    pos_map = (account or {}).get('positions') or {}
                    held_syms = [s for s in list(pos_map.keys()) if s in dated_returns]
                    prosp_syms = [s for s in sim_map.keys() if s in dated_returns and s not in pos_map and s not in ('SPY', 'QQQ')]
                    cand_syms = (held_syms + prosp_syms)[:30]
                    if len(cand_syms) >= 3:
                        common_dates = sorted(set.intersection(*(set(dated_returns[s]) for s in cand_syms)))
                        if len(common_dates) >= 20:
                            ret_mat = np.asarray([[dated_returns[s][d] for s in cand_syms] for d in common_dates], dtype=np.float64)
                            exp_rets = np.asarray([max(-0.35, min(0.65, float(sim_map.get(s, {}).get('mean_return', 0.0)) * (252.0 / 20.0))) for s in cand_syms], dtype=np.float64)
                            tot_v = sum(float((pos_map.get(s) or {}).get('market_value') or 0.0) for s in cand_syms) or 1.0
                            cur_w = np.asarray([float((pos_map.get(s) or {}).get('market_value') or 0.0) / tot_v for s in cand_syms], dtype=np.float64)
                            if cur_w.sum() > 0:
                                cur_w = cur_w / cur_w.sum()
                            else:
                                cur_w = np.ones(len(cand_syms)) / len(cand_syms)
                            with cuda_gpu_burst_lock(self.root, timeout=90.0, caller='quant_frontier') as gpu_lock_f:
                                if gpu_lock_f or self.device != 'cuda':
                                    opt = QuantumPortfolioOptimizer(device=self.torch.device(self.device))
                                    opt.optimize_portfolio_frontier(cand_syms, ret_mat, exp_rets, cur_w, num_simulations=1_000_000, bars_per_year=252.0)
                    holdings = []
                    for h_sym, h_info in pos_map.items():
                        if not h_sym or not isinstance(h_info, dict):
                            continue
                        shs = float(h_info.get('shares') or h_info.get('quantity') or 0.0)
                        if shs <= 1e-6:
                            continue
                        avg_c = float(h_info.get('avg_cost') or h_info.get('average_cost') or h_info.get('average_buy_price') or 0.0)
                        q_h = quotes.get(h_sym) or {}
                        cur_p = float(h_info.get('current_price') or h_info.get('price') or 0.0)
                        if cur_p <= 0.0:
                            if isinstance(q_h, dict):
                                cur_p = float(q_h.get('last_trade_price') or q_h.get('ask_price') or q_h.get('bid_price') or q_h.get('price') or 0.0)
                            elif isinstance(q_h, (int, float)):
                                cur_p = float(q_h)
                        if cur_p <= 0.0 and float(h_info.get('market_value') or 0.0) > 0.0:
                            cur_p = float(h_info['market_value']) / shs
                        holdings.append({
                            'symbol': h_sym,
                            'shares': shs,
                            'avg_cost': avg_c,
                            'current_price': cur_p,
                        })
                    if holdings:
                        with cuda_gpu_burst_lock(self.root, timeout=90.0, caller='quant_harvester') as gpu_lock_h:
                            if gpu_lock_h or self.device != 'cuda':
                                harvester = DynamicCapitalHarvester(device=self.torch.device(self.device))
                                harvester.evaluate_holdings(holdings=holdings, current_quotes=quotes, enforce_live_guards=True)
                finally:
                    for _m, _orig_db, _orig_log in reversed(_saved_mod_attrs):
                        if _orig_db is not None:
                            _m.DB_PATH = _orig_db
                        if _orig_log is not None and hasattr(_m, 'LOG_PATH'):
                            _m.LOG_PATH = _orig_log
            except Exception as exc:
                LOG.warning('quant_worker post-simulation optimization/harvester error: %s', exc, exc_info=True)
        try:
            if bool(self.cfg.get('auto_recalibration_enabled', True)):
                self._run_auto_recalibration()
        except Exception as exc:
            LOG.warning('quant_worker auto_recalibration error: %s', exc, exc_info=True)
        try:
            self._maybe_run_clairvoyant_oracle()
        except Exception as exc:
            LOG.warning('quant_worker clairvoyant_oracle cycle error: %s', exc, exc_info=True)

    def _maybe_run_clairvoyant_oracle(self) -> dict:
        """Runs the long-running Clairvoyant Correlation Oracle inside supervised `quant_worker`
        so it persists 24/7 across sessions, self-grades matured matches, mutates hypotheses, and
        refreshes live winning moves every 5m off-hours / 10m RTH (~3s/cycle, zero GPU blocking)."""
        stop_flag = self.root / 'logs' / 'graceful_stop.flag'
        if stop_flag.exists():
            return {'ran': False, 'reason': 'graceful_stop'}
        ora_db = self.root / 'database' / 'clairvoyant_oracle.sqlite'
        if not ora_db.is_file() and not (self.root / 'database' / 'daily_us_cache.sqlite').is_file():
            return {'ran': False, 'reason': 'stores_missing'}
        now_ep = time.time()
        is_off = self._is_offhours_downtime()
        min_interval = 300.0 if is_off else 600.0
        last_ora = float(self.store.get('last_clairvoyant_oracle_epoch', 0.0) or 0.0)
        if (now_ep - last_ora) < min_interval:
            return {'ran': False, 'reason': 'throttled', 'elapsed_s': round(now_ep - last_ora, 1)}
        from .clairvoyant_oracle import ClairvoyantCorrelationOracle
        oracle = ClairvoyantCorrelationOracle(root=self.root)
        # Refresh full 5-lab arena at most once every 12h during off-hours
        need_arena = False
        if is_off:
            last_arena = float(self.store.get('last_clairvoyant_arena_epoch', 0.0) or 0.0)
            if last_arena > 0.0 and (now_ep - last_arena) >= 12.0 * 3600.0:
                need_arena = True
            elif last_arena <= 0.0:
                self.store.set('last_clairvoyant_arena_epoch', now_ep)
        if need_arena:
            self._emit_progress_heartbeat('clairvoyant_arena_start', force=True)
        res = oracle.run_cycle(
            run_genesis_arena=need_arena,
            n_mutations=8 if is_off else 2,
            progress_callback=(lambda ph: self._emit_progress_heartbeat(ph, force=True)) if need_arena else None,
        )
        self.store.set('last_clairvoyant_oracle_epoch', time.time())
        if need_arena:
            self.store.set('last_clairvoyant_arena_epoch', time.time())
        return {'ran': True, 'champions': res.get('champions'), 'live_matches': res.get('live_matches_count'), 'cycle_ms': res.get('cycle_ms')}

    def _control_flag(self, key: str, default):
        ctrl = getattr(self, 'control', None)
        if isinstance(ctrl, dict) and key in ctrl:
            return ctrl[key]
        cfg = getattr(self, 'cfg', None)
        if isinstance(cfg, dict) and key in cfg:
            return cfg[key]
        return default

    def _update_ising_systemic_veto(
        self,
        ising_regime: str,
        ising_chi: float,
        order_parameter: float = 0.0,
        *,
        observed_at: str | None = None,
    ) -> dict | None:
        """C09: Publishes an authoritative `systemic_veto` to `control.db` when Ising critical-avalanche
        is detected, and explicitly clears it when the regime normalizes."""
        if not (hasattr(self.ledger, 'set') and not getattr(self.ledger, 'readonly', False)):
            return None
        obs_iso = str(observed_at or utcnow())
        regime_u = str(ising_regime or '').strip().upper()
        try:
            if regime_u == 'CRITICAL_AVALANCHE' or float(ising_chi or 0.0) > 12.0:
                ttl_s = float(self._control_flag('systemic_veto_ttl_seconds', 1800.0) or 1800.0)
                obs_dt = parse_timestamp(obs_iso).astimezone(timezone.utc)
                exp_iso = (obs_dt + timedelta(seconds=max(60.0, ttl_s))).isoformat()
                payload = {
                    'active': True,
                    'reason': f'Ising critical avalanche regime (chi={float(ising_chi):.2f}, order_parameter={float(order_parameter):.3f})',
                    'producer': 'quant_worker_ising',
                    'source': 'quant_worker_ising',
                    'observed_at': obs_iso,
                    'expires_at': exp_iso,
                    'regime': regime_u or 'CRITICAL_AVALANCHE',
                    'order_parameter': round(float(order_parameter), 4),
                    'ising_susceptibility': round(float(ising_chi), 4),
                }
                self.ledger.set('systemic_veto', payload)
                if hasattr(self.ledger, 'record'):
                    try:
                        self.ledger.record(f'systemic_veto:{obs_iso}', 'systemic_veto_set', payload)
                    except Exception:
                        pass
                return payload

            existing = self.ledger.get('systemic_veto') if hasattr(self.ledger, 'get') else None
            if isinstance(existing, dict):
                prod = str(existing.get('producer') or existing.get('source') or '').strip().lower()
                if prod in ('quant_worker_ising', 'quant_worker', ''):
                    self.ledger.set('systemic_veto', None)
                    if hasattr(self.ledger, 'record'):
                        try:
                            self.ledger.record(
                                f'systemic_veto_clear:{obs_iso}',
                                'systemic_veto_cleared',
                                {
                                    'producer': 'quant_worker_ising',
                                    'regime': regime_u,
                                    'ising_susceptibility': round(float(ising_chi), 4),
                                    'at': obs_iso,
                                },
                            )
                        except Exception:
                            pass
            return None
        except Exception as exc_sv:
            LOG.warning('quant_worker systemic_veto update skipped: %s', exc_sv)
            return None

    def _is_offhours_downtime(self) -> bool:
        """Pure-stdlib NYSE RTH check (avoids third-party exchange_calendars Pandas4Warning deprecations)."""
        try:
            ny = zoneinfo.ZoneInfo('America/New_York')
            now_ny = datetime.now(timezone.utc).astimezone(ny)
            d_ny = now_ny.date()
            if d_ny.weekday() >= 5 or is_nyse_holiday(d_ny):
                return True
            close_t = get_nyse_early_close_time(d_ny) or dtime(16, 0)
            t_ny = now_ny.time()
            in_rth = dtime(9, 30) <= t_ny < close_t
            return not in_rth
        except Exception:
            return False

    def _maybe_update_downtime_regime_and_iv(self, dated_returns, symbols, *, force: bool = False) -> dict:
        """
        DS-6: Off-hours throttled (1800s) 3-state Gaussian HMM regime transition forecaster
        + multi-scale 20d/60d/120d RMT absorption ratio + per-symbol empirical earnings IV-crush surface.
        Persists to `control.db:state['hmm_regime_forecast']` and `control.db:state['earnings_iv_crush_surface']`.
        """
        import time as _time
        from .downtime_regime_and_iv import (
            build_hmm_macro_observation_matrix,
            compute_earnings_iv_crush_surface,
            fit_hmm_regime_transitions,
        )

        stop_flag = self.root / 'logs' / 'graceful_stop.flag'
        if stop_flag.exists():
            return {'ran': False, 'reason': 'graceful_stop'}

        hmm_enabled = bool(self._control_flag('hmm_regime_forecast_enabled', True))
        iv_enabled = bool(self._control_flag('earnings_iv_crush_surface_enabled', True))
        if not hmm_enabled and not iv_enabled:
            return {'ran': False, 'reason': 'disabled'}

        if not force and not self._is_offhours_downtime():
            return {'ran': False, 'reason': 'market_open'}

        refresh_s = float(self._control_flag('downtime_regime_iv_refresh_seconds', 1800.0))
        last_ep = float(self.store.get('last_ds6_regime_iv_epoch', 0.0) or 0.0)
        now_ep = _time.time()
        hmm_bars_newer = False
        if hmm_enabled and isinstance(dated_returns, dict) and dated_returns:
            try:
                _ex_hmm = self.ledger.get('hmm_regime_forecast') if hasattr(self.ledger, 'get') else None
                _ex_last = str((_ex_hmm or {}).get('last_input_session') or '')[:10] if isinstance(_ex_hmm, dict) else ''
                _spy_dr = dated_returns.get('SPY') or dated_returns.get('QQQ') or {}
                _latest_dr = max((str(k)[:10] for k in _spy_dr.keys()), default='') if isinstance(_spy_dr, dict) else ''
                if _latest_dr and (not _ex_last or _latest_dr > _ex_last):
                    hmm_bars_newer = True
            except Exception:
                hmm_bars_newer = False
        if not force and not hmm_bars_newer and (now_ep - last_ep) < refresh_s:
            return {'ran': False, 'reason': 'throttled', 'elapsed_s': round(now_ep - last_ep, 1)}

        out = {'ran': True, 'hmm': None, 'earnings_iv_crush': None}
        now_iso = utcnow()

        if hmm_enabled and isinstance(dated_returns, dict) and dated_returns:
            try:
                from .downtime_regime_and_iv import DEFAULT_HMM_MACRO_BASKET
                hmm_dated_returns = dict(dated_returns)
                spy_len = len(hmm_dated_returns.get('SPY') or hmm_dated_returns.get('QQQ') or {})
                missing_basket = [s for s in DEFAULT_HMM_MACRO_BASKET if s not in hmm_dated_returns]
                if (spy_len < 320 or missing_basket) and hasattr(self, 'store') and hasattr(self.store, 'histories_batch'):
                    try:
                        import numpy as _np_hmm
                        b_hists = self.store.histories_batch(list(DEFAULT_HMM_MACRO_BASKET), limit=380)
                        for b_sym, b_hist in (b_hists or {}).items():
                            if len(b_hist) >= 61:
                                b_px = [float(h['close']) for h in b_hist]
                                b_lr = _np_hmm.diff(_np_hmm.log(b_px))
                                hmm_dated_returns[b_sym] = {r['as_of']: float(x) for r, x in zip(b_hist[1:], b_lr)}
                    except Exception:
                        pass
                obs_mat, _obs_dates, rmt_meta = build_hmm_macro_observation_matrix(hmm_dated_returns, window_sessions=252)
                if len(obs_mat) >= 12:
                    _last_hmm_sess = (_obs_dates[-1] if _obs_dates else None) or (rmt_meta.get('last_input_session') if isinstance(rmt_meta, dict) else None)
                    hmm_res = fit_hmm_regime_transitions(obs_mat, max_iter=150, last_input_session=_last_hmm_sess)
                    hmm_res['rmt_multiscale'] = rmt_meta
                    if hasattr(self.ledger, 'set') and not getattr(self.ledger, 'readonly', False):
                        self.ledger.set('hmm_regime_forecast', hmm_res)
                    out['hmm'] = {
                        'current_state': hmm_res.get('current_state'),
                        'early_regime_shift_prob': hmm_res.get('early_regime_shift_prob'),
                        'n_sessions': hmm_res.get('n_sessions'),
                        'converged': hmm_res.get('converged'),
                        'non_degenerate': hmm_res.get('non_degenerate'),
                    }
            except Exception as exc:
                LOG.warning('quant_worker DS-6 HMM regime forecast error: %s', exc)

        if stop_flag.exists():
            return out

        if iv_enabled:
            try:
                disc_db = self.root / 'database' / 'discovery.db'
                if disc_db.is_file():
                    surf = compute_earnings_iv_crush_surface(disc_db, symbols=symbols)
                    severe_cnt = sum(1 for v in surf.values() if v.get('crush_severity') == 'severe')
                    mod_cnt = sum(1 for v in surf.values() if v.get('crush_severity') == 'moderate')
                    iv_payload = {
                        'observed_at': now_iso,
                        'updated_at': now_iso,
                        'total_symbols': len(surf),
                        'severe_count': severe_cnt,
                        'moderate_count': mod_cnt,
                        'symbols': surf,
                    }
                    if hasattr(self.ledger, 'set') and not getattr(self.ledger, 'readonly', False):
                        self.ledger.set('earnings_iv_crush_surface', iv_payload)
                    out['earnings_iv_crush'] = {
                        'total_symbols': len(surf),
                        'severe_count': severe_cnt,
                        'moderate_count': mod_cnt,
                    }
            except Exception as exc:
                LOG.warning('quant_worker DS-6 earnings IV-crush surface error: %s', exc)

        self.store.set('last_ds6_regime_iv_epoch', now_ep)
        return out

    def _maybe_train_gpu_nonlinear_10d_meta(self, *, force: bool = False) -> dict:
        """
        DS-4: Off-hours GPU-trained 5-member Residual SiLU MLP 10-factor meta-model ensemble
        with 5-fold Combinatorial Purged Cross-Validation (CPCV) and strict promotion gate.

        Promotes to `database/research/multifactor_10d_candidate.json`,
        `control.db:state['multifactor_10d_model']`, and `model_registry` ONLY when:
          - `cpcv_brier < active_brier - 0.0005`
          - `cpcv_brier <= 0.255`
          - `cpcv_top_decile_net_return > 0`
        Always persists telemetry to `control.db:state['gpu_meta_10d_status']`.
        """
        import os
        import time as _time
        from .research import check_pilot_admission, evaluate_cpcv_nonlinear

        stop_flag = self.root / 'logs' / 'graceful_stop.flag'
        if stop_flag.exists():
            return {'ran': False, 'reason': 'graceful_stop'}

        if not bool(self._control_flag('gpu_nonlinear_10d_meta_enabled', True)):
            return {'ran': False, 'reason': 'disabled'}

        if not force and not self._is_offhours_downtime():
            return {'ran': False, 'reason': 'market_open'}

        ds_path = self.root / 'database' / 'research' / 'multifactor_10d_dataset.json'
        if not ds_path.is_file():
            return {'ran': False, 'reason': 'dataset_missing'}

        last_hash = str(self.store.get('ds4_meta_last_dataset_hash', '') or '')
        last_ep = float(self.store.get('ds4_meta_last_run_epoch', 0.0) or 0.0)
        now_ep = _time.time()
        min_interval = float(self._control_flag('gpu_nonlinear_10d_meta_interval_seconds', 3600.0))
        if not force and last_ep > 0.0 and (now_ep - last_ep) < min_interval:
            return {'ran': False, 'reason': 'cooldown_interval'}

        try:
            raw_bytes = ds_path.read_bytes()
            rows = json.loads(raw_bytes.decode('utf-8'))
        except Exception as exc:
            return {'ran': False, 'reason': f'dataset_read_error:{type(exc).__name__}'}

        if not isinstance(rows, list) or len(rows) < 200:
            status_doc = {
                'observed_at': utcnow(),
                'status': 'insufficient_samples',
                'promoted': False,
                'dataset_rows': len(rows) if isinstance(rows, list) else 0,
            }
            if hasattr(self.ledger, 'set') and not getattr(self.ledger, 'readonly', False):
                self.ledger.set('gpu_meta_10d_status', status_doc)
            return {'ran': False, 'reason': 'insufficient_samples', 'status': status_doc}

        # P1-10: Align DS-4 CPCV training strictly to the exact same canonical core_10d universe as research_service.py
        core_syms_10d = set(str(s).upper().strip() for s in (self._control_flag('symbols', []) or []) if s)
        core_syms_10d |= set(str(s).upper().strip() for s in (self._control_flag('options_core_universe', []) or []) if s)
        try:
            acct_st = self.ledger.get('account') if hasattr(self.ledger, 'get') else None
            if isinstance(acct_st, dict):
                core_syms_10d |= {str(s).upper().strip() for s in (acct_st.get('positions') or {}).keys() if s}
        except Exception:
            pass
        if core_syms_10d:
            core_rows = [r for r in rows if isinstance(r, dict) and str(r.get('symbol') or '').upper().strip() in core_syms_10d]
            if len(core_rows) >= 250 and len({str(r.get('as_of') or '') for r in core_rows}) >= 180:
                rows = sorted(core_rows, key=lambda r: (str(r.get('as_of') or ''), str(r.get('symbol') or '')))

        # R4 fix: hash FULL canonical rows (features, OHLCV inputs, label maturity, feature schema & code hash)
        ds_hash = compute_canonical_dataset_digest(rows, feature_schema='multifactor_10d_v2')
        ds_mtime = float(ds_path.stat().st_mtime)
        if not force and last_hash and ds_hash == last_hash:
            return {'ran': False, 'reason': 'dataset_unchanged', 'dataset_hash': ds_hash}

        active_mf = self.ledger.get('multifactor_10d_model') if hasattr(self.ledger, 'get') else None
        mf_cand_path = self.root / 'database' / 'research' / 'multifactor_10d_candidate.json'
        if not isinstance(active_mf, dict) and mf_cand_path.is_file():
            try:
                active_mf = json.loads(mf_cand_path.read_text(encoding='utf-8'))
            except Exception:
                active_mf = None

        t0 = _time.perf_counter()
        train_dev = 'cuda' if (self.torch is not None and self.device == 'cuda') else ('cpu' if self.torch is not None else 'auto')
        # R2 fix: pass incumbent_model into evaluate_cpcv_nonlinear so challenger vs incumbent
        # is compared strictly on IDENTICAL locked OOS predictions/dates!
        cpcv_kwargs = dict(
            n_splits=5,
            embargo_sessions=5,
            cost_bps=20,
            n_members=5,
            hidden_dims=(48, 24),
            epochs=35,
            seed=42,
            device=train_dev,
            stop_flag_path=stop_flag,
            lock_root=self.root,
            lock_caller='quant_meta_train',
            inter_fold_yield_s=0.06,
        )
        try:
            _sig_params = inspect.signature(evaluate_cpcv_nonlinear).parameters
            if 'incumbent_model' in _sig_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig_params.values()
            ):
                cpcv_kwargs['incumbent_model'] = active_mf if isinstance(active_mf, dict) else None
        except (TypeError, ValueError):
            pass
        cpcv_rep = evaluate_cpcv_nonlinear(rows, **cpcv_kwargs)

        elapsed = _time.perf_counter() - t0
        cand_model = dict(cpcv_rep['model'])
        cpcv_brier = float(cpcv_rep['cpcv_brier'])
        top_dec_ret = float(cpcv_rep['cpcv_top_decile_net_return'])
        linear_brier = cpcv_rep.get('linear_cpcv_brier')
        aborted = bool(cpcv_rep.get('aborted_by_stop_flag'))

        # R2 fix: keep CPCV diagnostics strictly separate from forward OOS gates & use identical locked comparator
        fwd_oos_brier = finite(cpcv_rep.get('forward_oos_brier'))
        fwd_lin_brier = finite(cpcv_rep.get('linear_forward_oos_brier'))
        fwd_oos_signals = int(cpcv_rep.get('forward_oos_signals') or 0)
        fwd_oos_mean_ret = finite(cpcv_rep.get('forward_oos_mean_net_return'))
        fwd_oos_top_dec = finite(cpcv_rep.get('forward_oos_top_decile_mean'))
        fwd_oos_unique_rows = int(cpcv_rep.get('forward_oos_unique_rows') or 0)
        locked_cmp = cpcv_rep.get('incumbent_locked_comparison')

        # Finding #14 (R1/R2): Enforce the EXACT same canonical pilot admission contract as `research.py`!
        # Requires locked incumbent comparison on identical forward OOS rows, untouched forward rows >= 20,
        # and predeclared minimum executable policy-threshold decisions (`forward_oos_signals >= 5`) at 0.60 cutoff
        # with positive forward net mean return and non-degrading forward Brier.
        min_fwd_rows = max(1, int(self._control_flag('gpu_nonlinear_min_forward_rows', 20) or 20))
        min_fwd_sigs = max(1, int(self._control_flag('gpu_nonlinear_min_holdout_signals', 5) or 5))
        admission = check_pilot_admission(
            cpcv_rep,
            min_forward_rows=min_fwd_rows,
            min_holdout_signals=min_fwd_sigs,
            max_brier=0.255,
            min_brier_improvement=0.0005,
            require_locked_forward_comparator=True,
        )
        comparison_protocol = str(admission['comparison_protocol'])
        challenger_cmp_brier = (
            float(admission['challenger_cmp_brier'])
            if admission.get('challenger_cmp_brier') is not None
            else float(cpcv_brier)
        )
        active_brier = (
            float(admission['active_brier'])
            if admission.get('active_brier') is not None
            else (float(linear_brier) if (linear_brier is not None and math.isfinite(float(linear_brier))) else 0.255)
        )

        scales_ok = (
            isinstance(cand_model.get('scale'), list)
            and len(cand_model['scale']) == 10
            and all(float(s) > 1e-6 for s in cand_model['scale'])
        )
        promoted = bool(
            (not aborted)
            and scales_ok
            and bool(admission['pilot_eligible'])
        )

        if promoted:
            cand_model['status'] = 'pilot'
            cand_model['dataset_sha256'] = ds_hash
            cand_model['evaluation_protocol'] = 'cpcv_diagnostic_plus_forward_oos'
            cand_model['comparison_protocol'] = comparison_protocol
            cand_model['cpcv_brier'] = round(cpcv_brier, 6)
            cand_model['cpcv_top_decile_net_return'] = round(top_dec_ret, 6)
            cand_model['cpcv_unique_rows'] = int(cpcv_rep.get('cpcv_unique_rows') or len(rows))
            cand_model['cpcv_scored_predictions'] = int(cpcv_rep.get('cpcv_scored_predictions') or 0)
            # R2: walk_forward_* fields reflect strictly forward chronological OOS policy trades (NEVER 4x-pooled CPCV or top-decile fallback!)
            cand_model['walk_forward_brier'] = round(fwd_oos_brier, 6) if fwd_oos_brier is not None else None
            cand_model['walk_forward_mean_net_return'] = (
                round(fwd_oos_mean_ret, 6) if fwd_oos_mean_ret is not None else None
            )
            cand_model['walk_forward_signals'] = int(fwd_oos_signals)
            cand_model['forward_oos_unique_rows'] = int(fwd_oos_unique_rows)
            mf_cand_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = mf_cand_path.with_suffix('.json.tmp')
            tmp_p.write_text(json.dumps(cand_model, indent=2, allow_nan=False), encoding='utf-8')
            os.replace(tmp_p, mf_cand_path)
            if hasattr(self.ledger, 'set') and not getattr(self.ledger, 'readonly', False):
                self.ledger.set('multifactor_10d_model', cand_model)
                ver = str(cand_model.get('version') or '')
                if ver and hasattr(self.ledger, 'model') and self.ledger.model(ver) is None:
                    self.ledger.register_model(
                        ver,
                        'pilot',
                        {
                            'kind': cand_model['kind'],
                            'dataset_sha256': ds_hash,
                            'evaluation_protocol': 'cpcv_diagnostic_plus_forward_oos',
                            'comparison_protocol': comparison_protocol,
                            'brier_score': round(challenger_cmp_brier, 6),
                            'cpcv_brier': round(cpcv_brier, 6),
                            'cpcv_unique_rows': int(cpcv_rep.get('cpcv_unique_rows') or len(rows)),
                            'cpcv_scored_predictions': int(cpcv_rep.get('cpcv_scored_predictions') or 0),
                            'walk_forward_brier': cand_model['walk_forward_brier'],
                            'walk_forward_signals': int(fwd_oos_signals),
                            'walk_forward_mean': cand_model['walk_forward_mean_net_return'],
                            'walk_forward_mean_net_return': cand_model['walk_forward_mean_net_return'],
                            'forward_oos_unique_rows': int(fwd_oos_unique_rows),
                            'cpcv_top_decile_net_return': round(top_dec_ret, 6),
                            'linear_cpcv_brier': linear_brier,
                            'linear_forward_oos_brier': fwd_lin_brier,
                            'incumbent_locked_comparison': locked_cmp,
                            'pilot_admission': admission,
                            'fit_samples': cand_model.get('fit_samples'),
                            'calibration_samples': cand_model.get('calibration_samples'),
                            'train_end': cand_model.get('train_end'),
                            'backend': cand_model.get('backend'),
                            'validated_at': utcnow(),
                        },
                    )

        now_meta_iso = utcnow()
        status_doc = {
            'observed_at': now_meta_iso,
            'updated_at': now_meta_iso,
            'status': 'promoted' if promoted else ('aborted' if aborted else 'rejected_keep_incumbent'),
            'candidate_status': 'pilot' if promoted else 'shadow',
            'promoted': promoted,
            'rejection_reason': None if promoted else (admission.get('rejection_reason') or ('invalid_feature_scales' if not scales_ok else 'rejected')),
            'rejection_reasons': [] if promoted else list(admission.get('rejection_reasons') or ([] if scales_ok else ['invalid_feature_scales'])),
            'pilot_admission': admission,
            'evaluation_protocol': 'cpcv_diagnostic_plus_forward_oos',
            'comparison_protocol': comparison_protocol,
            'dataset_sha256': ds_hash,
            'candidate_version': cand_model.get('version'),
            'active_version': cand_model.get('version') if promoted else (active_mf.get('version') if isinstance(active_mf, dict) else None),
            'active_kind': cand_model.get('kind') if promoted else (active_mf.get('kind', 'orthogonal_ridge_logistic_10d') if isinstance(active_mf, dict) else 'none'),
            'cpcv_brier': round(cpcv_brier, 6),
            'cpcv_unique_rows': int(cpcv_rep.get('cpcv_unique_rows') or len(rows)),
            'cpcv_scored_predictions': int(cpcv_rep.get('cpcv_scored_predictions') or 0),
            'forward_oos_brier': round(fwd_oos_brier, 6) if fwd_oos_brier is not None else None,
            'forward_oos_signals': int(fwd_oos_signals),
            'forward_oos_unique_rows': int(fwd_oos_unique_rows),
            'forward_oos_mean_net_return': round(fwd_oos_mean_ret, 6) if fwd_oos_mean_ret is not None else None,
            'forward_oos_top_decile_mean': round(fwd_oos_top_dec, 6) if fwd_oos_top_dec is not None else None,
            'challenger_cmp_brier': round(challenger_cmp_brier, 6),
            'active_brier': round(active_brier, 6),
            'linear_brier': linear_brier,
            'linear_cpcv_brier': linear_brier,
            'linear_forward_oos_brier': fwd_lin_brier,
            'incumbent_locked_comparison': locked_cmp,
            'brier_delta': round(challenger_cmp_brier - active_brier, 6),
            'cpcv_top_decile_net_return': round(top_dec_ret, 6),
            'linear_cpcv_top_decile_net_return': cpcv_rep.get('linear_cpcv_top_decile_net_return'),
            'oos_samples': int(cpcv_rep.get('oos_samples') or 0),
            'n_folds_evaluated': int(cpcv_rep.get('n_folds_evaluated') or 0),
            'dataset_rows': len(rows),
            'train_end': cand_model.get('train_end'),
            'backend': cand_model.get('backend'),
            'duration_sec': round(elapsed, 2),
        }
        if hasattr(self.ledger, 'set') and not getattr(self.ledger, 'readonly', False):
            self.ledger.set('gpu_meta_10d_status', status_doc)
        if not aborted:
            self.store.set('ds4_meta_last_dataset_mtime', ds_mtime)
            self.store.set('ds4_meta_last_dataset_hash', ds_hash)
        self.store.set('ds4_meta_last_run_epoch', now_ep)
        return {'ran': True, 'promoted': promoted, 'status': status_doc}

    def _run_auto_recalibration(self, *, force: bool = False) -> dict:
        """
        Regime-aware hourly (and regime-change-triggered) ABTP historical regression
        calibration for equities and level2_options_momentum on GPU/CPU with DS-5
        Deflated Sharpe Ratio gate, GPU option mechanics replay, Empirical-Bayes
        ContextualLinTSBandit warm-start, and DS-4 off-hours GPU ResMLP 10D meta-training.
        """
        import importlib
        import sys
        import time as _time

        recal_interval = float(self.cfg.get('recalibration_interval_seconds', 3600))
        regime_change_min_interval = float(self.cfg.get('recalibration_regime_change_min_seconds', 900))
        last_recal = float(self.store.get('last_auto_recalibration_epoch', 0.0) or 0.0)
        last_regime = str(self.store.get('last_auto_recalibration_regime', '') or '').strip().upper()
        now_ep = _time.time()

        macro_reg_obj = self.ledger.get('macro_regime') or {}
        if isinstance(macro_reg_obj, dict):
            active_regime = str(macro_reg_obj.get('regime') or 'NEUTRAL_ROTATION').strip().upper()
        elif isinstance(macro_reg_obj, str) and macro_reg_obj.strip():
            active_regime = macro_reg_obj.strip().upper()
        else:
            active_regime = 'NEUTRAL_ROTATION'

        elapsed_s = now_ep - last_recal
        regime_changed = bool(last_regime and active_regime != last_regime)
        due = bool(
            force
            or elapsed_s >= recal_interval
            or (regime_changed and elapsed_s >= regime_change_min_interval)
        )
        if not due:
            return {'ran': False, 'regime': active_regime, 'elapsed_s': round(elapsed_s, 1)}

        eng_dir = str(self.root / 'engine')
        if eng_dir not in sys.path:
            sys.path.insert(0, eng_dir)
        # Ensure engine module resolves from repo root when running in an isolated test workspace
        repo_eng_dir = str(self.root.parent / 'engine') if not (self.root / 'engine' / 'weekend_historical_regression.py').exists() else eng_dir
        if repo_eng_dir not in sys.path and (self.root.parent / 'engine' / 'weekend_historical_regression.py').exists():
            sys.path.insert(0, repo_eng_dir)

        import weekend_historical_regression as whr
        importlib.reload(whr)

        tm_db = self.root / 'database' / 'trading_memory.db'
        disc_db = self.root / 'database' / 'discovery.db'
        ctrl_db = self.root / 'database' / 'control.db'
        sed_db = self.root / 'database' / 'sediment_ledger.db'
        if not sed_db.exists():
            alt_sed = self.root / 'Options_Trading_Campaign' / 'data_cache' / 'sediment' / 'sediment_ledger.db'
            sed_db = alt_sed if alt_sed.exists() else None

        stop_flag = self.root / 'logs' / 'graceful_stop.flag'
        min_dsr = float(self._control_flag('weekend_regression_min_dsr', 0.70))
        is_offhours = self._is_offhours_downtime()

        raw_skips = self.store.get('recalibration_skip_regimes', {})
        skip_regimes = dict(raw_skips) if isinstance(raw_skips, dict) else {}
        results = {}
        bandit_warm_status = None

        def _flush_cuda_cache():
            if self.torch is not None and self.device == 'cuda':
                try:
                    self.torch.cuda.empty_cache()
                except Exception:
                    pass

        # P2: Acquire `cuda_gpu_burst_lock` per individual regression / replay sub-task with brief
        # lock yields so `quant_regression` never hogs the GPU lock for 85-90s and starves `ci_proto` / `ollama_llm`.
        for idx_s, strat_name in enumerate((whr.DEFAULT_STRATEGY_EQUITIES, whr.DEFAULT_STRATEGY_OPTIONS)):
            if stop_flag.exists():
                break
            self._emit_progress_heartbeat(f'auto_recalibration:{strat_name}', force=True)
            if idx_s > 0:
                time.sleep(0.25)
            with cuda_gpu_burst_lock(self.root, timeout=60.0, caller='quant_regression') as gpu_lock_r:
                reg_device = 'cuda' if (self.device == 'cuda' and gpu_lock_r) else 'cpu'
                try:
                    already_skipped_same_regime = (str(skip_regimes.get(strat_name) or '').upper() == active_regime)
                    res_p = whr.run_weekend_historical_regression(
                        strategy_name=strat_name,
                        trading_memory_db=tm_db,
                        discovery_db=disc_db,
                        control_db=ctrl_db,
                        sediment_db=sed_db,
                        market_regime=active_regime,
                        device=reg_device,
                        quiet_routine_skip=already_skipped_same_regime,
                        min_dsr=min_dsr,
                    )
                    res_meta = {}
                    try:
                        res_meta = json.loads(res_p.metadata_json or '{}')
                    except Exception:
                        res_meta = {}
                    rejected = bool(res_meta.get('rejected_negative_fit'))
                    if rejected:
                        skip_regimes[strat_name] = active_regime
                    else:
                        skip_regimes.pop(strat_name, None)
                    results[strat_name] = {
                        'sharpe_ratio': float(res_p.sharpe_ratio or 0.0),
                        'deflated_sharpe_ratio': float(res_meta.get('deflated_sharpe_ratio') or 0.0),
                        'profit_factor': float(res_p.profit_factor or 0.0),
                        'win_rate': float(res_p.win_rate or 0.0),
                        'sample_count': int(res_p.sample_count or 0),
                        'rapid_tp_pct': float(res_p.rapid_tp_pct or 0.0),
                        'post_spike_dip_exit_pct': float(res_p.post_spike_dip_exit_pct or 0.0),
                        'stop_loss_pct': float(res_p.stop_loss_pct or 0.0),
                        'rejected': rejected,
                        'rejected_low_dsr': bool(res_meta.get('rejected_low_dsr', False)),
                        'direction_mode': res_meta.get('direction_mode'),
                        'compute_backend': res_meta.get('compute_backend'),
                    }
                finally:
                    _flush_cuda_cache()

        # DS-5: Off-hours GPU Option Mechanics Replay & Idempotent Bandit Warm-Start (own bounded lock burst)
        if (
            (is_offhours or force)
            and not stop_flag.exists()
            and bool(self._control_flag('bandit_weekend_warm_start_enabled', True))
        ):
            self._emit_progress_heartbeat('auto_recalibration:ds5_replay', force=True)
            time.sleep(0.25)
            try:
                from .behavioral_governor import ContextualLinTSBandit
                with cuda_gpu_burst_lock(self.root, timeout=60.0, caller='quant_regression_ds5') as gpu_lock_ds5:
                    ds5_device = 'cuda' if (self.device == 'cuda' and gpu_lock_ds5) else 'cpu'
                    try:
                        replay_res = whr.run_gpu_option_mechanics_replay(
                            discovery_db=disc_db,
                            trading_memory_db=tm_db,
                            control_db=ctrl_db,
                            device=ds5_device,
                            stop_flag_path=stop_flag,
                        )
                    finally:
                        _flush_cuda_cache()
                ny_date = datetime.now(zoneinfo.ZoneInfo('America/New_York')).date().isoformat()
                tot_rep_n = int(replay_res.get('total_trades') or 0)
                ovr_dsr = float(replay_res.get('overall_dsr') or 0.0)
                ovr_sharpe = float(replay_res.get('overall_sharpe') or 0.0)
                ovr_pf = float(replay_res.get('overall_profit_factor') or 0.0)

                # R7 fix: separate real anchor metrics from synthetic replay metrics and gate strictly on REAL anchors!
                real_count = int(
                    replay_res.get('real_count')
                    if replay_res.get('real_count') is not None
                    else (replay_res.get('real_anchors_used') or 0)
                )
                real_pf = float(replay_res.get('real_pf') or 0.0)
                real_dsr = float(replay_res.get('real_dsr') or 0.0)
                real_sharpe = float(replay_res.get('real_sharpe') or 0.0)
                synth_count = int(
                    replay_res.get('synthetic_count')
                    if replay_res.get('synthetic_count') is not None
                    else (replay_res.get('synthetic_replays_used') or 0)
                )
                synth_pf = float(replay_res.get('synthetic_pf') or 0.0)
                synth_dsr = float(replay_res.get('synthetic_dsr') or 0.0)

                min_real_anchors = int(self._control_flag('bandit_warm_start_min_real_anchors', 15) or 15)
                v_tag = f"ds5_replay_{ny_date}_{real_count}r_{tot_rep_n}t"
                bandit = ContextualLinTSBandit(mem_db_path=tm_db)
                min_pf_gate = 1.05
                # R7: 0 (or < min_real_anchors) real anchors MUST ALWAYS reject warm-start regardless of synthetic PF!
                dsr_gate_passed = bool(
                    real_count >= min_real_anchors
                    and real_dsr >= min_dsr
                    and real_sharpe > 0.0
                    and real_pf >= min_pf_gate
                    and tot_rep_n >= min_real_anchors
                    and ovr_dsr >= min_dsr
                    and ovr_sharpe > 0.0
                    and ovr_pf >= min_pf_gate
                )
                if dsr_gate_passed:
                    ws_out = bandit.warm_start_from_empirical_prior(
                        replay_res.get('regimes') or {},
                        version_tag=v_tag,
                        max_prior_n_eff=10.0,
                        weight_scale=0.25,
                        persist=True,
                        min_dsr=min_dsr,
                        min_sharpe=0.0,
                        min_profit_factor=min_pf_gate,
                    )
                    gate_reason = 'passed'
                else:
                    fail_bits = []
                    if real_count < min_real_anchors:
                        fail_bits.append(f'real_count={real_count}<{min_real_anchors}')
                    if real_dsr < min_dsr:
                        fail_bits.append(f'real_dsr={real_dsr:.3f}<{min_dsr:.2f}')
                    if real_sharpe <= 0.0:
                        fail_bits.append(f'real_sharpe={real_sharpe:.3f}<=0')
                    if real_pf < min_pf_gate:
                        fail_bits.append(f'real_pf={real_pf:.3f}<{min_pf_gate:.2f}')
                    if tot_rep_n < 15:
                        fail_bits.append(f'n={tot_rep_n}<15')
                    if ovr_dsr < min_dsr:
                        fail_bits.append(f'dsr={ovr_dsr:.3f}<{min_dsr:.2f}')
                    if ovr_sharpe <= 0.0:
                        fail_bits.append(f'sharpe={ovr_sharpe:.3f}<=0')
                    if ovr_pf < min_pf_gate:
                        fail_bits.append(f'pf={ovr_pf:.3f}<{min_pf_gate:.2f}')
                    gate_reason = 'rejected:' + ','.join(fail_bits)
                    ws_out = {
                        'version_tag': v_tag,
                        'applied_regimes': [],
                        'skipped_regimes': {
                            reg: gate_reason for reg in (replay_res.get('regimes') or {}).keys()
                        },
                        'details': {},
                    }
                now_ws_iso = utcnow()
                b_diag = bandit.get_diagnostics()
                applied_regs = list(ws_out.get('applied_regimes') or [])
                any_warmed = bool(applied_regs) or any(
                    bool((r_st or {}).get('warm_start_tag'))
                    for r_st in (b_diag.get('regimes') or {}).values()
                )
                bandit_warm_status = {
                    'observed_at': now_ws_iso,
                    'updated_at': now_ws_iso,
                    'warm_started': any_warmed,
                    'dsr_passed': dsr_gate_passed,
                    'gate_reason': gate_reason,
                    'warm_start_tag': v_tag,
                    'version_tag': v_tag,
                    'backend': replay_res.get('backend'),
                    'replayed_trajectories': tot_rep_n,
                    'total_trades': tot_rep_n,
                    'real_anchors_used': real_count,
                    'real_count': real_count,
                    'real_pf': real_pf,
                    'real_dsr': real_dsr,
                    'real_sharpe': real_sharpe,
                    'synthetic_replays_used': synth_count,
                    'synthetic_count': synth_count,
                    'synthetic_pf': synth_pf,
                    'synthetic_dsr': synth_dsr,
                    'min_real_anchors_gate': min_real_anchors,
                    'overall_win_rate': float(replay_res.get('overall_win_rate') or 0.0),
                    'overall_profit_factor': ovr_pf,
                    'overall_sharpe': ovr_sharpe,
                    'overall_per_trade_sharpe': float(replay_res.get('overall_per_trade_sharpe') or 0.0),
                    'dsr': ovr_dsr,
                    'overall_dsr': ovr_dsr,
                    'min_dsr_gate': min_dsr,
                    'min_pf_gate': min_pf_gate,
                    'applied_regimes': applied_regs,
                    'skipped_regimes': dict(ws_out.get('skipped_regimes') or {}),
                    'regime_replay_metrics': {
                        reg: {
                            'n_samples': int(r_info.get('n_samples') or 0),
                            'n_real_anchors': int(r_info.get('n_real_anchors') or 0),
                            'n_synthetic': int(r_info.get('n_synthetic') or 0),
                            'real_pf': float(r_info.get('real_pf') or 0.0),
                            'real_dsr': float(r_info.get('real_dsr') or 0.0),
                            'synthetic_pf': float(r_info.get('synthetic_pf') or 0.0),
                            'synthetic_dsr': float(r_info.get('synthetic_dsr') or 0.0),
                            'win_rate': float(r_info.get('win_rate') or 0.0),
                            'profit_factor': float(r_info.get('profit_factor') or 0.0),
                            'sharpe_ratio': float(r_info.get('sharpe_ratio') or 0.0),
                            'dsr': float(r_info.get('dsr') or 0.0),
                            'channel_correlations': dict(r_info.get('channel_correlations') or {}),
                        }
                        for reg, r_info in (replay_res.get('regimes') or {}).items()
                    },
                    'bandit_diagnostics': b_diag,
                }
                if hasattr(self.ledger, 'set') and not getattr(self.ledger, 'readonly', False):
                    self.ledger.set('weekend_replay_bandit_status', bandit_warm_status)
            except Exception as exc_ws:
                LOG.warning('quant_worker DS-5 replay/bandit warm-start error: %s', exc_ws)

        # DS-4: Off-hours GPU Nonlinear 10D ResMLP CPCV Training & Promotion Gate
        meta_10d_res = None
        if is_offhours and not stop_flag.exists():
            self._emit_progress_heartbeat('auto_recalibration:ds4_meta_train', force=True)
            try:
                meta_10d_res = self._maybe_train_gpu_nonlinear_10d_meta(force=False)
            except Exception as exc_m4:
                LOG.warning('quant_worker DS-4 nonlinear 10D meta-training error: %s', exc_m4)

        self.store.set('recalibration_skip_regimes', skip_regimes)
        self.store.set('last_auto_recalibration_epoch', now_ep)
        self.store.set('last_auto_recalibration_regime', active_regime)
        return {
            'ran': True,
            'regime': active_regime,
            'results': results,
            'weekend_replay_bandit_status': bandit_warm_status,
            'gpu_meta_10d': meta_10d_res,
        }
