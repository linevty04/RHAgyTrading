"""
DS-6: Pure-NumPy 3-State Gaussian HMM Regime Transition Forecaster, Multi-Scale
20d/60d/120d RMT Absorption Ratio Builder, and Per-Symbol Empirical Earnings
IV-Crush Surface Estimator.

Design invariants:
- Pure Python + NumPy ONLY (zero `torch`, `sklearn`, or `scipy` imports) so both
  `.venv-control` (Python 3.10) and `.venv-ci` (Python 3.12) execute identically
  with zero warnings under `python -W always`.
- Strictly read-only SQLite access (`?mode=ro`, `contextlib.closing`).
- Robinhood Equities & Options Account YOUR_RH_ACCOUNT_ID ONLY — never reads or queries
  crypto tables (`qlab_crypto_signals`) or places broker orders.
"""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import zoneinfo

import numpy as np

from .calendar import get_nyse_early_close_time, is_nyse_holiday
from .types import parse_timestamp, utcnow

_NY_TZ = zoneinfo.ZoneInfo("America/New_York")

DEFAULT_HMM_REGIME_ORDER: Tuple[str, str, str] = (
    "BEAR_DEFENSIVE",
    "NEUTRAL_ROTATION",
    "BULL_EXPANSION",
)

# Fixed orthogonal macro / sector / cross-asset ETF basket (N=12 < T=20) so 20d RMT correlation
# matrices stay strictly full-rank and immune to dynamic discovery universe alphabetical rotation.
DEFAULT_HMM_MACRO_BASKET: Tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "XLF",
    "XLE",
    "XLK",
    "SMH",
    "TLT",
    "GLD",
    "SLV",
    "GDX",
    "IBIT",
)

# Broad/sector/commodity/crypto/treasury/leveraged ETFs & trusts that do NOT report corporate quarterly earnings.
ETF_SYMBOLS: frozenset[str] = frozenset(
    {
        "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "IVV", "QQQM", "MDY", "RSP",
        "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
        "SMH", "SOXX", "XBI", "XOP", "KRE", "XRT", "ITB", "XHB", "ARKK", "ARKW", "ARKG",
        "IBIT", "FBTC", "GBTC", "BITO", "ETHE", "ETHA",
        "GLD", "IAU", "SLV", "GDX", "GDXJ", "USO", "UNG", "DBC", "PDBC", "COPX", "URA",
        "TLT", "IEF", "SHY", "BND", "AGG", "HYG", "LQD", "JNK", "TIP", "TMF", "TBT",
        "EEM", "EFA", "EWZ", "FXI", "KWEB", "EWJ", "EWY", "INDA", "ASHR",
        "VXX", "UVXY", "SVXY", "VIXY",
        "SQQQ", "TQQQ", "SPXU", "SPXL", "UPRO", "SDS", "SSO", "QID", "QLD",
        "SOXS", "SOXL", "TZA", "TNA", "LABU", "LABD", "YINN", "YANG", "NVDL", "NVDX", "TSLL", "CONL",
    }
)


def _logsumexp_vec(a: np.ndarray) -> float:
    m = float(np.max(a))
    if not math.isfinite(m):
        return -1e30
    return m + math.log(max(float(np.sum(np.exp(a - m))), 1e-300))


def _logsumexp_rows(mat: np.ndarray) -> np.ndarray:
    m = np.max(mat, axis=1, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, -1e30)
    s = np.sum(np.exp(mat - m_safe), axis=1, keepdims=True)
    return (m_safe + np.log(np.maximum(s, 1e-300))).reshape(-1)


def get_expected_latest_settled_nyse_session(
    now_utc: Optional[datetime] = None,
    *,
    settle_buffer_minutes: int = 30,
) -> str:
    """Returns ISO YYYY-MM-DD of the latest NYSE trading session whose regular close has settled.

    Accounts for NYSE holidays and 13:00 ET early closes via `trading_control.calendar`.
    """
    if now_utc is None:
        now_dt = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_dt = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_dt = now_utc.astimezone(timezone.utc)
    now_ny = now_dt.astimezone(_NY_TZ)
    cur_d = now_ny.date()
    buf = timedelta(minutes=max(0, int(settle_buffer_minutes)))

    for _ in range(16):
        if cur_d.weekday() < 5 and not is_nyse_holiday(cur_d):
            if cur_d < now_ny.date():
                return cur_d.isoformat()
            ec_t = get_nyse_early_close_time(cur_d)
            close_t = ec_t if ec_t is not None else time(16, 0)
            close_dt = datetime.combine(cur_d, close_t, tzinfo=_NY_TZ)
            if now_ny >= close_dt + buf:
                return cur_d.isoformat()
        cur_d -= timedelta(days=1)
    return cur_d.isoformat()


def count_nyse_sessions_between(
    start_session: Union[str, date],
    end_session: Union[str, date],
) -> int:
    """Counts settled NYSE trading sessions strictly in `(start_session, end_session]`."""
    s_d = start_session if isinstance(start_session, date) else date.fromisoformat(str(start_session).strip()[:10])
    e_d = end_session if isinstance(end_session, date) else date.fromisoformat(str(end_session).strip()[:10])
    if s_d >= e_d:
        return 0
    cnt = 0
    cur = s_d + timedelta(days=1)
    while cur <= e_d:
        if cur.weekday() < 5 and not is_nyse_holiday(cur):
            cnt += 1
        cur += timedelta(days=1)
    return cnt


def validate_hmm_freshness(
    hmm_payload: Optional[Mapping[str, Any]],
    now_utc: Optional[datetime] = None,
    *,
    max_age_hours: float = 48.0,
    grace_sessions: int = 0,
    settle_buffer_minutes: int = 30,
    max_future_skew_seconds: float = 0.0,
) -> Dict[str, Any]:
    """D4 validator for HMM regime model freshness (withholds 20% macro prior on failure).

    Checks:
    1. `fitted_at` (or fallback `updated_at`/`observed_at`) is present, valid, nonnegative age
       (`age >= -max_future_skew_seconds`, rejecting future timestamps!), and within `max_age_hours`.
    2. `last_input_session` (top-level or nested `rmt_meta`) is present, valid, not in the future,
       and within `grace_sessions` settled NYSE sessions of `expected_latest_session`.
    """
    if now_utc is None:
        now_dt = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_dt = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_dt = now_utc.astimezone(timezone.utc)
    expected_latest = get_expected_latest_settled_nyse_session(now_dt, settle_buffer_minutes=settle_buffer_minutes)

    def _fail(reason: str, *, age_hours: Optional[float] = None, last_sess: Optional[str] = None, lag: Optional[int] = None) -> Dict[str, Any]:
        return {
            "fresh": False,
            "reason": reason,
            "age_hours": round(age_hours, 4) if age_hours is not None else None,
            "last_input_session": last_sess,
            "expected_latest_session": expected_latest,
            "session_lag": lag,
        }

    if not isinstance(hmm_payload, Mapping) or not hmm_payload:
        return _fail("missing_payload")

    fitted_raw = hmm_payload.get("fitted_at") or hmm_payload.get("updated_at") or hmm_payload.get("observed_at")
    if not fitted_raw:
        return _fail("missing_fitted_at")
    try:
        fitted_dt = parse_timestamp(str(fitted_raw))
    except Exception:
        return _fail("invalid_fitted_at")

    age_sec = (now_dt - fitted_dt).total_seconds()
    age_hrs = age_sec / 3600.0
    if age_sec < -max(0.0, float(max_future_skew_seconds)):
        return _fail("future_fitted_at", age_hours=age_hrs)
    if age_sec > float(max_age_hours) * 3600.0:
        return _fail("stale_fitted_at", age_hours=age_hrs)

    rmt_nested = hmm_payload.get("rmt_meta") if isinstance(hmm_payload.get("rmt_meta"), Mapping) else {}
    rmt_multi = hmm_payload.get("rmt_multiscale") if isinstance(hmm_payload.get("rmt_multiscale"), Mapping) else {}
    last_sess_raw = (
        hmm_payload.get("last_input_session")
        or hmm_payload.get("last_session_date")
        or rmt_nested.get("last_input_session")
        or rmt_nested.get("last_session_date")
        or rmt_multi.get("last_input_session")
        or rmt_multi.get("last_session_date")
    )
    if not last_sess_raw:
        return _fail("missing_last_input_session", age_hours=age_hrs)
    last_sess_str = str(last_sess_raw).strip()[:10]
    try:
        last_sess_d = date.fromisoformat(last_sess_str)
    except ValueError:
        return _fail("invalid_last_input_session", age_hours=age_hrs, last_sess=last_sess_str)

    now_ny_d = now_dt.astimezone(_NY_TZ).date()
    if last_sess_d > now_ny_d:
        return _fail("future_last_input_session", age_hours=age_hrs, last_sess=last_sess_str)

    exp_d = date.fromisoformat(expected_latest)
    session_lag = count_nyse_sessions_between(last_sess_d, exp_d)
    if session_lag > max(0, int(grace_sessions)):
        return _fail("stale_input_session", age_hours=age_hrs, last_sess=last_sess_str, lag=session_lag)

    return {
        "fresh": True,
        "reason": "ok",
        "age_hours": round(age_hrs, 4),
        "last_input_session": last_sess_str,
        "expected_latest_session": expected_latest,
        "session_lag": int(session_lag),
    }


def fit_hmm_regime_transitions(
    obs_matrix: Any,
    regime_order: Sequence[str] = DEFAULT_HMM_REGIME_ORDER,
    max_iter: int = 150,
    *,
    min_var: float = 0.05,
    stay_prior: float = 2.0,
    switch_prior: float = 0.30,
    tol: float = 1e-5,
    last_input_session: Optional[str] = None,
    obs_dates: Optional[Sequence[str]] = None,
    now_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Fits a regularized 3-state diagonal Gaussian Hidden Markov Model via log-space
    Baum-Welch EM anchored strictly by ascending state mean return on feature column 0
    (`mu_bear < mu_neutral < mu_bull`) so regime labels can NEVER swap.

    Parameters
    ----------
    obs_matrix : array-like of shape (T, D) or (T,)
        Chronological macro observation series where column 0 is directional return
        (e.g. `SPY_ret_5d`), optionally followed by `[SPY_rv5_over_rv20,
        cross_sectional_breadth, rmt_absorption_ratio_20d_vs_60d]`.
    regime_order : sequence of 3 regime labels
        Ordered from most bearish to most bullish (default:
        `('BEAR_DEFENSIVE', 'NEUTRAL_ROTATION', 'BULL_EXPANSION')`).
    max_iter : int
        Maximum Baum-Welch EM iterations (default 40).

    Returns
    -------
    dict with JSON-serializable `current_state`, `state_probs`, `transition_matrix`,
    `transition_matrix_rows`, `next_session_probs`, `early_regime_shift_prob`,
    `state_mean_returns`, `log_likelihood`, `n_sessions`, `n_features`, `iterations`,
    `converged`, `regime_order`, and `observed_at`.
    """
    reg_ord = tuple(str(r) for r in regime_order)
    if len(reg_ord) != 3:
        raise ValueError("regime_order must contain exactly 3 regime labels")
    k_states = 3

    arr_raw = np.asarray(obs_matrix, dtype=np.float64)
    if arr_raw.ndim == 1:
        arr_raw = arr_raw[:, None]
    if arr_raw.ndim != 2 or arr_raw.shape[1] < 1:
        raise ValueError("obs_matrix must be a 1D or 2D numeric array with >= 1 feature")

    finite_mask = np.all(np.isfinite(arr_raw), axis=1)
    X_raw = arr_raw[finite_mask]
    n_t, n_d = X_raw.shape
    if now_dt is not None:
        now_utc_dt = now_dt.replace(tzinfo=timezone.utc) if now_dt.tzinfo is None else now_dt.astimezone(timezone.utc)
        now_iso = now_utc_dt.isoformat()
    else:
        now_utc_dt = datetime.now(timezone.utc)
        now_iso = utcnow()
    eff_last_session: Optional[str] = None
    if last_input_session:
        eff_last_session = str(last_input_session).strip()[:10] or None
    elif obs_dates:
        valid_dates = [str(d).strip()[:10] for d in obs_dates if str(d or "").strip()]
        if valid_dates:
            eff_last_session = valid_dates[-1]
    expected_latest_session = get_expected_latest_settled_nyse_session(now_utc_dt)

    if n_t < 12:
        unif = 1.0 / 3.0
        a_def = np.array(
            [[0.80, 0.15, 0.05], [0.10, 0.80, 0.10], [0.05, 0.15, 0.80]],
            dtype=np.float64,
        )
        return {
            "observed_at": now_iso,
            "updated_at": now_iso,
            "fitted_at": now_iso,
            "last_input_session": eff_last_session,
            "expected_latest_session": expected_latest_session,
            "regime_order": list(reg_ord),
            "current_state": reg_ord[1],
            "state_probs": {r: round(unif, 6) for r in reg_ord},
            "next_session_probs": {r: round(unif, 6) for r in reg_ord},
            "transition_matrix": {
                reg_ord[i]: {reg_ord[j]: round(float(a_def[i, j]), 6) for j in range(k_states)}
                for i in range(k_states)
            },
            "transition_matrix_rows": [[round(float(v), 6) for v in row] for row in a_def.tolist()],
            "state_mean_returns": {r: 0.0 for r in reg_ord},
            "state_occupancies": {r: round(unif, 6) for r in reg_ord},
            "min_state_occupancy": round(unif, 6),
            "non_degenerate": False,
            "early_regime_shift_prob": round(1.0 - unif, 6),
            "log_likelihood": 0.0,
            "n_sessions": int(n_t),
            "n_features": int(n_d),
            "iterations": 0,
            "converged": False,
        }

    # Standardize features internally while preserving raw column 0 for strict return anchoring
    raw_ret = X_raw[:, 0].copy()
    feat_mean = np.mean(X_raw, axis=0)
    feat_std = np.maximum(np.std(X_raw, axis=0), 1e-6)
    X = np.clip((X_raw - feat_mean) / feat_std, -6.0, 6.0)

    var_floor = max(1e-4, float(min_var))
    # Deterministic tertile initialization strictly ordered by column-0 return (never random!)
    q33, q67 = np.quantile(raw_ret, [1.0 / 3.0, 2.0 / 3.0])
    if q67 <= q33 + 1e-12:
        order_idx = np.argsort(raw_ret, kind="mergesort")
        c1 = n_t // 3
        c2 = (2 * n_t) // 3
        idx_groups = [order_idx[:c1], order_idx[c1:c2], order_idx[c2:]]
    else:
        g0 = np.where(raw_ret <= q33)[0]
        g1 = np.where((raw_ret > q33) & (raw_ret < q67))[0]
        g2 = np.where(raw_ret >= q67)[0]
        if len(g0) < 2 or len(g1) < 2 or len(g2) < 2:
            order_idx = np.argsort(raw_ret, kind="mergesort")
            c1 = n_t // 3
            c2 = (2 * n_t) // 3
            idx_groups = [order_idx[:c1], order_idx[c1:c2], order_idx[c2:]]
        else:
            idx_groups = [g0, g1, g2]

    means = np.zeros((k_states, n_d), dtype=np.float64)
    variances = np.ones((k_states, n_d), dtype=np.float64)
    for k in range(k_states):
        sub = X[idx_groups[k]]
        means[k] = np.mean(sub, axis=0)
        variances[k] = np.maximum(np.var(sub, axis=0), var_floor)

    pi = np.full(k_states, 1.0 / k_states, dtype=np.float64)
    A = np.array(
        [
            [0.85, 0.12, 0.03],
            [0.08, 0.84, 0.08],
            [0.03, 0.12, 0.85],
        ],
        dtype=np.float64,
    )

    prior_A = np.full((k_states, k_states), max(0.05, float(switch_prior)), dtype=np.float64)
    np.fill_diagonal(prior_A, max(0.5, float(stay_prior)))
    log_2pi = math.log(2.0 * math.pi)

    def _log_emissions(mu_k: np.ndarray, var_k: np.ndarray) -> np.ndarray:
        # Returns (T, K) diagonal Gaussian log-likelihoods
        out = np.empty((n_t, k_states), dtype=np.float64)
        for k in range(k_states):
            v_k = np.maximum(var_k[k], var_floor)
            diff = X - mu_k[k]
            out[:, k] = -0.5 * (n_d * log_2pi + float(np.sum(np.log(v_k))) + np.sum((diff * diff) / v_k, axis=1))
        return out

    def _forward_backward(log_B: np.ndarray, pi_v: np.ndarray, a_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        log_pi = np.log(np.maximum(pi_v, 1e-12))
        log_A = np.log(np.maximum(a_mat, 1e-12))

        log_alpha = np.empty((n_t, k_states), dtype=np.float64)
        log_alpha[0] = log_pi + log_B[0]
        for t in range(1, n_t):
            # (K_prev, K_cur) = log_alpha[t-1, :, None] + log_A
            scores = log_alpha[t - 1, :, None] + log_A
            m = np.max(scores, axis=0)
            log_alpha[t] = m + np.log(np.maximum(np.sum(np.exp(scores - m), axis=0), 1e-300)) + log_B[t]

        log_lik_v = _logsumexp_vec(log_alpha[-1])

        log_beta = np.zeros((n_t, k_states), dtype=np.float64)
        for t in range(n_t - 2, -1, -1):
            # (K_cur, K_next) = log_A + log_B[t+1, None, :] + log_beta[t+1, None, :]
            scores = log_A + (log_B[t + 1] + log_beta[t + 1])[None, :]
            m = np.max(scores, axis=1, keepdims=True)
            log_beta[t] = (m + np.log(np.maximum(np.sum(np.exp(scores - m), axis=1, keepdims=True), 1e-300))).reshape(-1)
        return log_alpha, log_beta, log_lik_v

    prev_ll = -float("inf")
    converged = False
    iters_run = 0
    log_alpha = np.zeros((n_t, k_states), dtype=np.float64)
    gamma = np.full((n_t, k_states), 1.0 / k_states, dtype=np.float64)
    log_lik = 0.0

    for it in range(max(1, int(max_iter))):
        iters_run = it + 1
        log_B = _log_emissions(means, variances)
        log_alpha, log_beta, log_lik = _forward_backward(log_B, pi, A)

        log_gamma = log_alpha + log_beta
        log_gamma -= _logsumexp_rows(log_gamma)[:, None]
        gamma = np.exp(np.clip(log_gamma, -50.0, 0.0))
        gamma /= np.maximum(np.sum(gamma, axis=1, keepdims=True), 1e-12)

        # Pairwise transition sufficient statistics xi_sum (K, K)
        log_A = np.log(np.maximum(A, 1e-12))
        xi_sum = np.zeros((k_states, k_states), dtype=np.float64)
        for t in range(n_t - 1):
            log_xi_t = log_alpha[t, :, None] + log_A + log_B[t + 1, None, :] + log_beta[t + 1, None, :] - log_lik
            xi_sum += np.exp(np.clip(log_xi_t, -50.0, 0.0))

        # Regularized MAP M-step (prevents state collapse & variance singularities)
        pi_new = (gamma[0] + 0.1)
        pi_new /= float(np.sum(pi_new))

        A_new = xi_sum + prior_A
        A_new /= np.maximum(np.sum(A_new, axis=1, keepdims=True), 1e-12)

        w_sum = np.sum(gamma, axis=0)
        means_new = np.empty_like(means)
        vars_new = np.empty_like(variances)
        prior_n = 0.5
        for k in range(k_states):
            nk = float(w_sum[k])
            if nk < 1e-4:
                means_new[k] = means[k]
                vars_new[k] = np.maximum(variances[k], var_floor)
                continue
            mu_k = (gamma[:, k] @ X) / (nk + prior_n)  # Shrinks gently toward standardized 0
            diff = X - mu_k[None, :]
            var_k = (gamma[:, k] @ (diff * diff) + prior_n * 1.0) / (nk + prior_n)
            means_new[k] = mu_k
            vars_new[k] = np.maximum(var_k, var_floor)

        pi, A, means, variances = pi_new, A_new, means_new, vars_new
        if abs(log_lik - prev_ll) < float(tol):
            converged = True
            break
        prev_ll = log_lik

    # Final forward pass with converged parameters to obtain exact filtered state probs pi_T
    log_B_fin = _log_emissions(means, variances)
    log_alpha_fin, log_beta_fin, log_lik = _forward_backward(log_B_fin, pi, A)
    log_gamma_fin = log_alpha_fin + log_beta_fin
    log_gamma_fin -= _logsumexp_rows(log_gamma_fin)[:, None]
    gamma_fin = np.exp(np.clip(log_gamma_fin, -50.0, 0.0))
    gamma_fin /= np.maximum(np.sum(gamma_fin, axis=1, keepdims=True), 1e-12)

    # Strict non-swapping state anchor: sort ascending by posterior weighted mean raw return (col 0)
    mu_ret_raw = np.zeros(k_states, dtype=np.float64)
    for k in range(k_states):
        wk = float(np.sum(gamma_fin[:, k]))
        if wk > 1e-9:
            mu_ret_raw[k] = float(np.dot(gamma_fin[:, k], raw_ret) / wk)
        else:
            mu_ret_raw[k] = float(means[k, 0] * feat_std[0] + feat_mean[0])

    # Tie-break deterministically by mean col-0 in standardized space then original index
    sort_keys = [(round(float(mu_ret_raw[k]), 10), float(means[k, 0]), k) for k in range(k_states)]
    order = [item[2] for item in sorted(sort_keys)]

    A_ord = A[np.ix_(order, order)]
    A_ord /= np.maximum(np.sum(A_ord, axis=1, keepdims=True), 1e-12)
    mu_ret_ord = mu_ret_raw[order]

    # Filtered terminal state distribution pi_T = P(S_T = k | X_{1:T})
    la_last = log_alpha_fin[-1][order]
    lse_last = _logsumexp_vec(la_last)
    pi_t = np.exp(np.clip(la_last - lse_last, -50.0, 0.0))
    pi_t /= max(float(np.sum(pi_t)), 1e-12)

    # One-step ahead next-session regime forecast: pi_{T+1} = pi_T @ A
    pi_next = pi_t @ A_ord
    pi_next /= max(float(np.sum(pi_next)), 1e-12)

    # Posterior state occupancies across the fitted window (detects degenerate state collapse)
    occ_ord = np.mean(gamma_fin[:, order], axis=0)
    min_occ = float(np.min(occ_ord)) if occ_ord.size > 0 else 0.0
    non_degenerate = bool(min_occ >= 0.05)

    cur_idx = int(np.argmax(pi_t))
    current_state = reg_ord[cur_idx]
    early_shift_prob = float(max(0.0, min(1.0, 1.0 - float(pi_next[cur_idx]))))

    return {
        "observed_at": now_iso,
        "updated_at": now_iso,
        "fitted_at": now_iso,
        "last_input_session": eff_last_session,
        "expected_latest_session": expected_latest_session,
        "regime_order": list(reg_ord),
        "current_state": current_state,
        "state_probs": {reg_ord[i]: round(float(pi_t[i]), 6) for i in range(k_states)},
        "next_session_probs": {reg_ord[i]: round(float(pi_next[i]), 6) for i in range(k_states)},
        "transition_matrix": {
            reg_ord[i]: {reg_ord[j]: round(float(A_ord[i, j]), 6) for j in range(k_states)}
            for i in range(k_states)
        },
        "transition_matrix_rows": [[round(float(v), 6) for v in row] for row in A_ord.tolist()],
        "state_mean_returns": {reg_ord[i]: round(float(mu_ret_ord[i]), 6) for i in range(k_states)},
        "state_occupancies": {reg_ord[i]: round(float(occ_ord[i]), 6) for i in range(k_states)},
        "min_state_occupancy": round(min_occ, 6),
        "non_degenerate": non_degenerate,
        "early_regime_shift_prob": round(early_shift_prob, 6),
        "log_likelihood": round(float(log_lik), 4),
        "n_sessions": int(n_t),
        "n_features": int(n_d),
        "iterations": int(iters_run),
        "converged": bool(converged),
    }


def _absorption_ratio_from_window(mat: np.ndarray, top_frac: float = 0.20) -> float:
    """Computes Ledoit-Wolf shrunk Kritzman-Li-Page-Rigobon RMT absorption ratio (share of variance in top eigenmodes)."""
    t_len, n_s = mat.shape
    if t_len < 10 or n_s < 3:
        return 0.50
    stds = np.std(mat, axis=0)
    keep = stds > 1e-8
    if int(np.sum(keep)) < 3:
        return 0.50
    sub = mat[:, keep]
    n_eff = int(sub.shape[1])
    m_z = (sub - np.mean(sub, axis=0)) / np.std(sub, axis=0)
    s_corr = (m_z.T @ m_z) / float(max(t_len, 1))
    s_corr = 0.5 * (s_corr + s_corr.T)
    # Analytical Ledoit-Wolf shrinkage toward identity I_N eliminates finite-sample rank-deficiency inflation
    eye = np.eye(n_eff, dtype=np.float64)
    gamma = float(np.sum((s_corr - eye) ** 2))
    if gamma > 1e-12:
        sq_norms = np.sum(m_z * m_z, axis=1)
        z_s_z = np.einsum("ti,ij,tj->t", m_z, s_corr, m_z)
        s_frob2 = float(np.sum(s_corr * s_corr))
        phi = max(0.0, float(np.sum(sq_norms * sq_norms - 2.0 * z_s_z + s_frob2)) / float(t_len * t_len))
        delta = float(np.clip(phi / gamma, 0.05, 0.85))
    else:
        delta = 0.85
    corr = (1.0 - delta) * s_corr + delta * eye
    corr = 0.5 * (corr + corr.T)
    try:
        eigvals = np.linalg.eigvalsh(corr)
        eigvals = np.maximum(eigvals, 0.0)
        tot = float(np.sum(eigvals))
        if tot <= 1e-9:
            return 0.50
        k_top = max(1, min(n_eff - 1, int(math.ceil(n_eff * float(top_frac)))))
        return float(np.clip(float(np.sum(eigvals[-k_top:])) / tot, 0.0, 1.0))
    except Exception:
        return 0.50


def build_hmm_macro_observation_matrix(
    dated_returns: Mapping[str, Mapping[str, float]],
    window_sessions: int = 252,
) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    """
    Constructs the 4-feature macro-structure observation matrix over the trailing `window_sessions`
    sessions from `dated_returns`:
      [0] SPY_ret_5d                      (benchmark 5-session cumulative return)
      [1] SPY_rv5_over_rv20               (5d / 20d realized volatility ratio)
      [2] cross_sectional_breadth         (frac(r5 > 0) - frac(r5 < 0) in [-1, 1])
      [3] rmt_absorption_ratio_20d_vs_60d (20d Ledoit-Wolf RMT absorption ratio minus 60d baseline)

    Uses a fixed orthogonal sector ETF/core basket (N <= 12 so T=20 > N strictly full-rank)
    and slices off the 60-session RMT warmup rows before EM so NEUTRAL_ROTATION never collapses
    onto artificial `ar_spread == 0.0` warmup rows.
    """
    if not isinstance(dated_returns, Mapping) or not dated_returns:
        return np.zeros((0, 4), dtype=np.float64), [], {}

    # Choose benchmark series (SPY -> QQQ -> widest-coverage symbol)
    if "SPY" in dated_returns and len(dated_returns["SPY"]) >= 30:
        bench_sym = "SPY"
    elif "QQQ" in dated_returns and len(dated_returns["QQQ"]) >= 30:
        bench_sym = "QQQ"
    else:
        bench_sym = max(dated_returns.keys(), key=lambda s: len(dated_returns[s]))

    bench_map = dated_returns[bench_sym]
    all_dates = sorted(str(d) for d in bench_map.keys())
    if len(all_dates) < 25:
        return np.zeros((0, 4), dtype=np.float64), [], {}

    # Keep enough warmup before window_sessions for 60d/120d RMT absorption ratios
    max_take = int(window_sessions) + 125
    use_dates = all_dates[-max_take:]
    n_all = len(use_dates)

    # Prefer fixed orthogonal macro/sector ETF basket (N <= 12 < T=20); fall back deterministically if absent
    date_set = set(use_dates)
    min_cov = max(25, int(0.60 * n_all))
    basket_syms = [
        s for s in DEFAULT_HMM_MACRO_BASKET
        if isinstance(dated_returns.get(s), Mapping) and len(set(dated_returns[s].keys()) & date_set) >= min_cov
    ]
    if len(basket_syms) >= 6:
        univ_syms = basket_syms[:12]
    else:
        sym_cov = [
            (s, len(set(m.keys()) & date_set))
            for s, m in dated_returns.items()
            if isinstance(m, Mapping)
        ]
        sym_cov.sort(key=lambda kv: (-kv[1], kv[0]))
        fallback = [s for s, cnt in sym_cov if cnt >= min_cov and s not in basket_syms]
        univ_syms = (basket_syms + fallback)[:12]
    if not univ_syms:
        univ_syms = [bench_sym]

    n_u = len(univ_syms)
    ret_mat = np.zeros((n_all, n_u), dtype=np.float64)
    present_mat = np.zeros((n_all, n_u), dtype=bool)
    for j, sym in enumerate(univ_syms):
        s_map = dated_returns[sym]
        for i, d in enumerate(use_dates):
            if d in s_map:
                v = float(s_map[d])
                if math.isfinite(v):
                    ret_mat[i, j] = v
                    present_mat[i, j] = True

    bench_vec = np.asarray([float(bench_map[d]) for d in use_dates], dtype=np.float64)
    bench_vec = np.nan_to_num(bench_vec, nan=0.0, posinf=0.0, neginf=0.0)

    # Precompute rolling 5d return matrix for cross-sectional breadth
    cs_5d = np.cumsum(ret_mat, axis=0)
    r5_mat = np.zeros_like(ret_mat)
    r5_mat[5:] = cs_5d[5:] - cs_5d[:-5]

    # Slice off i < 60 warmup rows whenever >= 80 sessions exist so ar_spread is never pinned to exact 0.0
    min_start = 60 if n_all >= 80 else 20
    start_i = max(min_start, n_all - int(window_sessions))
    obs_rows: List[List[float]] = []
    obs_dates: List[str] = []

    last_ar20 = 0.50
    last_ar60 = 0.50
    for i in range(start_i, n_all):
        spy_r5 = float(np.sum(bench_vec[i - 4: i + 1]))
        rv5 = float(np.std(bench_vec[i - 4: i + 1], ddof=1)) if i >= 5 else 0.01
        rv20 = float(np.std(bench_vec[i - 19: i + 1], ddof=1)) if i >= 20 else 0.01
        rv_ratio = float(np.clip(rv5 / max(rv20, 1e-5), 0.30, 3.50))

        row_p = present_mat[i]
        if int(np.sum(row_p)) >= 3:
            r5_vals = r5_mat[i, row_p]
            breadth = float(np.mean(r5_vals > 0.001) - np.mean(r5_vals < -0.001))
        else:
            breadth = 1.0 if spy_r5 > 0.0 else (-1.0 if spy_r5 < 0.0 else 0.0)

        # Update 20d & 60d Ledoit-Wolf RMT absorption ratio every 5 sessions (and on start & final sessions)
        if n_u >= 3 and (((i - start_i) % 5 == 0) or (i == n_all - 1)):
            if i >= 20:
                last_ar20 = _absorption_ratio_from_window(ret_mat[i - 19: i + 1])
            if i >= 60:
                last_ar60 = _absorption_ratio_from_window(ret_mat[i - 59: i + 1])
            else:
                last_ar60 = last_ar20
        ar_spread = float(np.clip(last_ar20 - last_ar60, -0.50, 0.50))

        obs_rows.append([spy_r5, rv_ratio, breadth, ar_spread])
        obs_dates.append(use_dates[i])

    ar_120 = _absorption_ratio_from_window(ret_mat[-120:]) if (n_all >= 120 and n_u >= 3) else last_ar60
    rmt_meta = {
        "benchmark": bench_sym,
        "basket_symbols": list(univ_syms),
        "ar_20d": round(float(last_ar20), 4),
        "ar_60d": round(float(last_ar60), 4),
        "ar_120d": round(float(ar_120), 4),
        "rmt_absorption_spread_20_60": round(float(last_ar20 - last_ar60), 4),
        "n_universe_symbols": int(n_u),
        "last_session_date": obs_dates[-1] if obs_dates else None,
        "last_input_session": obs_dates[-1] if obs_dates else None,
    }
    return np.asarray(obs_rows, dtype=np.float64), obs_dates, rmt_meta


def _normalize_earnings_timing(raw_timing: Any) -> str:
    s = str(raw_timing or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("bmo", "before_market_open", "before_open", "premarket", "pre_market", "am", "morning"):
        return "bmo"
    if s in ("amc", "after_market_close", "after_close", "afterhours", "after_hours", "postmarket", "post_market", "pm", "evening"):
        return "amc"
    if s in ("intraday", "during_market", "rth", "midday"):
        return "intraday"
    return "unknown"


def _infer_timing_from_timestamp(ts_raw: Any, event_date_iso: Optional[str] = None) -> str:
    if not ts_raw:
        return "unknown"
    s = str(ts_raw).strip()
    if len(s) <= 10:
        return "unknown"
    # Ignore synthetic midnight UTC date-only stamps
    if "T00:00:00" in s or " 00:00:00" in s:
        return "unknown"
    try:
        dt_utc = parse_timestamp(s)
        dt_ny = dt_utc.astimezone(_NY_TZ)
    except Exception:
        return "unknown"
    if event_date_iso and dt_ny.date().isoformat() != event_date_iso:
        # If timestamp falls on the morning of the next day vs evening of event day, don't misalign
        return "unknown"
    t_ny = dt_ny.time()
    if t_ny < time(9, 30):
        return "bmo"
    if t_ny >= time(16, 0):
        return "amc"
    return "intraday"


def _extract_earnings_event_info(
    kind: str,
    observed_at: str,
    payload_raw: Any,
) -> Tuple[Optional[str], int, str, Optional[Tuple[float, float]]]:
    """Extracts `(event_date_iso, priority, timing, pit_iv_pair)` from an earnings catalyst row.

    `timing` is one of `'bmo' | 'amc' | 'intraday' | 'unknown'`.
    `pit_iv_pair` is `(iv_pre, iv_post)` ONLY when true point-in-time historical IV archive fields
    are explicitly supplied on the payload.
    """
    k_l = str(kind or "").strip().lower()
    p_obj: Dict[str, Any] = {}
    if isinstance(payload_raw, dict):
        p_obj = payload_raw
    elif isinstance(payload_raw, str) and payload_raw.strip():
        try:
            parsed = json.loads(payload_raw)
            if isinstance(parsed, dict):
                p_obj = parsed
        except Exception:
            p_obj = {}

    ev = p_obj.get("event") if isinstance(p_obj.get("event"), dict) else {}
    rep = ev.get("report") if isinstance(ev.get("report"), dict) else {}

    ev_date: Optional[str] = None
    prio = 0
    if k_l == "earnings_pead":
        rd = str(p_obj.get("report_date") or "").strip()[:10]
        if len(rd) == 10 and rd[4] == "-" and rd[7] == "-":
            ev_date, prio = rd, 3
    if ev_date is None and k_l == "earnings_calendar":
        rd = str(rep.get("date") or p_obj.get("report_date") or "").strip()[:10]
        if len(rd) == 10 and rd[4] == "-" and rd[7] == "-":
            ev_date, prio = rd, 2
    if ev_date is None:
        obs = str(observed_at or "").strip()[:10]
        if len(obs) == 10 and obs[4] == "-" and obs[7] == "-":
            ev_date, prio = obs, 1

    # Resolve dissemination timing: explicit BMO/AMC field -> explicit announcement timestamp -> observed_at
    timing = "unknown"
    for cand_t in (
        p_obj.get("timing"),
        p_obj.get("release_timing"),
        p_obj.get("report_timing"),
        p_obj.get("when"),
        p_obj.get("session"),
        ev.get("timing"),
        rep.get("timing"),
    ):
        norm_t = _normalize_earnings_timing(cand_t)
        if norm_t != "unknown":
            timing = norm_t
            break

    if timing == "unknown":
        for ts_cand in (
            p_obj.get("announcement_ts"),
            p_obj.get("released_at"),
            p_obj.get("disseminated_at"),
            rep.get("timestamp"),
            rep.get("time"),
            observed_at,
        ):
            inferred = _infer_timing_from_timestamp(ts_cand, event_date_iso=ev_date)
            if inferred != "unknown":
                timing = inferred
                break

    # Optional point-in-time pre/post IV archive fields
    pit_pair: Optional[Tuple[float, float]] = None
    pre_iv_raw = p_obj.get("point_in_time_iv_pre")
    post_iv_raw = p_obj.get("point_in_time_iv_post")
    if pre_iv_raw is None and str(p_obj.get("iv_source") or "").strip().lower() == "point_in_time_archive":
        pre_iv_raw = p_obj.get("pre_event_iv") if p_obj.get("pre_event_iv") is not None else p_obj.get("pre_iv")
        post_iv_raw = p_obj.get("post_event_iv") if p_obj.get("post_event_iv") is not None else p_obj.get("post_iv")
    if pre_iv_raw is not None and post_iv_raw is not None:
        try:
            iv_pre_f = float(pre_iv_raw)
            iv_post_f = float(post_iv_raw)
            if 0.05 <= iv_pre_f <= 5.0 and 0.05 <= iv_post_f <= 5.0:
                pit_pair = (iv_pre_f, iv_post_f)
        except (TypeError, ValueError):
            pit_pair = None

    return ev_date, prio, timing, pit_pair


def _extract_earnings_date_from_catalyst(kind: str, observed_at: str, payload_raw: Any) -> Tuple[Optional[str], int]:
    """
    Returns (event_date_iso_yyyy_mm_dd, priority) where higher priority prefers
    official earnings_pead/earnings_calendar report dates over generic news timestamps.
    """
    ev_date, prio, _timing, _pit = _extract_earnings_event_info(kind, observed_at, payload_raw)
    return ev_date, prio


def _deduplicate_quarterly_events(
    dated_events: Sequence[Tuple[str, int, str, Optional[Tuple[float, float]]]],
    min_gap_days: int = 25,
) -> List[Tuple[str, str, Optional[Tuple[float, float]]]]:
    """Clusters multiple catalysts around one quarterly print into a single `(date, timing, pit_iv_pair)`."""
    if not dated_events:
        return []
    parsed: List[Tuple[datetime, str, int, str, Optional[Tuple[float, float]]]] = []
    for item in dated_events:
        d_s, prio, timing, pit_pair = item
        try:
            dt = datetime.strptime(d_s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            parsed.append((dt, d_s, int(prio), str(timing or "unknown"), pit_pair))
        except ValueError:
            continue
    if not parsed:
        return []
    parsed.sort(key=lambda x: x[0])

    clusters: List[List[Tuple[datetime, str, int, str, Optional[Tuple[float, float]]]]] = [[parsed[0]]]
    for item in parsed[1:]:
        if (item[0] - clusters[-1][-1][0]).days <= int(min_gap_days):
            clusters[-1].append(item)
        else:
            clusters.append([item])

    out: List[Tuple[str, str, Optional[Tuple[float, float]]]] = []
    seen_dates: set[str] = set()
    for cl in clusters:
        # Prefer explicit BMO/AMC timing & highest-priority official report date, then earliest date
        cl.sort(key=lambda x: (-x[2], 0 if x[3] in ("bmo", "amc") else (1 if x[3] == "intraday" else 2), x[0]))
        best_d = cl[0][1]
        best_t = next((x[3] for x in cl if x[3] in ("bmo", "amc")), cl[0][3])
        best_pit = next((x[4] for x in cl if x[4] is not None), None)
        if best_d not in seen_dates:
            seen_dates.add(best_d)
            out.append((best_d, best_t, best_pit))
    out.sort(key=lambda x: x[0])
    return out


def _deduplicate_quarterly_event_dates(dated_events: Sequence[Tuple[str, int]], min_gap_days: int = 25) -> List[str]:
    """Clusters multiple articles/catalysts around one quarterly earnings print into a single event date."""
    expanded = [(d_s, prio, "unknown", None) for d_s, prio in (dated_events or [])]
    return [d for d, _t, _p in _deduplicate_quarterly_events(expanded, min_gap_days=min_gap_days)]


def compute_earnings_iv_crush_surface(
    discovery_db_path: Union[str, Path],
    symbols: Optional[Iterable[str]] = None,
    *,
    lookback_days: int = 730,
    prior_strength: float = 3.0,
    front_dte_sessions: float = 7.0,
) -> Dict[str, Dict[str, Any]]:
    """
    DS-6: Estimates per-symbol empirical historical pre-/post-earnings realized move and
    front-dated IV-crush collapse curve from `discovery.db:bars` + `catalysts` (`earnings*`)
    + `option_research` with Empirical-Bayes shrinkage to the empirical universe baseline.

    Strictly read-only on `discovery.db`; zero `torch`/`sklearn` dependencies.

    Returns
    -------
    dict mapping `symbol -> {
        expected_iv_crush_pct,
        median_abs_earnings_gap_pct,
        implied_vs_realized_move_ratio,
        crush_severity,        # 'low' | 'moderate' | 'severe' (>= 0.30)
        sample_prints,
        updated_at,
    }`
    """
    db_p = Path(discovery_db_path)
    now_iso = utcnow()
    req_syms: List[str] = []
    if symbols is not None:
        req_syms = [
            s for s in dict.fromkeys(str(x).upper().strip() for x in symbols if str(x or "").strip())
            if s not in ETF_SYMBOLS
        ]

    # Institutional fallback priors if DB is empty/missing
    base_crush = 0.22
    base_gap = 0.055
    base_ratio = 1.15

    if not db_p.is_file():
        return {
            sym: {
                "expected_iv_crush_pct": round(base_crush, 4),
                "median_abs_earnings_gap_pct": round(base_gap, 4),
                "implied_vs_realized_move_ratio": round(base_ratio, 4),
                "crush_severity": "moderate",
                "sample_prints": 0,
                "historical_event_count": 0,
                "aligned_event_count": 0,
                "sample_uncertainty": 1.0,
                "sufficient_sample": False,
                "iv_source": "prior_fallback",
                "updated_at": now_iso,
            }
            for sym in req_syms
        }

    cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=max(90, int(lookback_days)))).strftime("%Y-%m-%d")
    t_front_yr = max(2.0, float(front_dte_sessions)) / 252.0
    eff_prior_n = max(0.5, float(prior_strength))

    raw_stats: Dict[str, Dict[str, Any]] = {}
    opt_iv_by_sym: Dict[str, List[Tuple[float, float]]] = {}
    etf_from_db: set[str] = set(ETF_SYMBOLS)

    try:
        with closing(sqlite3.connect(f"file:{db_p.resolve().as_posix()}?mode=ro", uri=True, timeout=15.0)) as conn:
            conn.execute("PRAGMA busy_timeout=15000;")
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "universe" in tables:
                u_cols = {r[1] for r in conn.execute("PRAGMA table_info(universe)").fetchall()}
                if "symbol" in u_cols and "name" in u_cols:
                    for u_sym, u_name in conn.execute("SELECT symbol, name FROM universe").fetchall():
                        su = str(u_sym or "").upper().strip()
                        nm = " " + str(u_name or "").lower() + " "
                        if su and any(tok in nm for tok in (" etf ", " etn ", " trust ", " index fund", " shares ", " ishares ", " spdr ", " invesco ", " vanguard ", " proshares ", " direxion ", " yieldmax ")):
                            etf_from_db.add(su)
            if req_syms:
                req_syms = [s for s in req_syms if s not in etf_from_db]
            if "bars" not in tables:
                tables = set()

            if "bars" in tables:
                # 1. Load front-dated ATM IV snapshots from option_research when present
                if "option_research" in tables:
                    for (p_raw,) in conn.execute(
                        "SELECT payload FROM option_research ORDER BY updated_at DESC LIMIT 6000"
                    ).fetchall():
                        try:
                            p_obj = json.loads(p_raw)
                        except Exception:
                            continue
                        s_k = str(p_obj.get("symbol") or "").upper().strip()
                        if not s_k:
                            continue
                        greeks = p_obj.get("greeks") if isinstance(p_obj.get("greeks"), dict) else {}
                        iv_v = p_obj.get("iv") if p_obj.get("iv") is not None else greeks.get("iv")
                        delta_v = greeks.get("delta") if greeks.get("delta") is not None else p_obj.get("delta")
                        if iv_v is None:
                            continue
                        try:
                            iv_f = float(iv_v)
                            abs_d = abs(float(delta_v)) if delta_v is not None else 0.50
                        except (TypeError, ValueError):
                            continue
                        if not (0.08 <= iv_f <= 4.0) or not (0.25 <= abs_d <= 0.75):
                            continue
                        # Estimate DTE if expiration & quote_at/observed_at present
                        dte_f = 14.0
                        exp_s = str(p_obj.get("expiration") or p_obj.get("expiration_date") or "")[:10]
                        obs_s = str(p_obj.get("quote_at") or p_obj.get("observed_at") or "")[:10]
                        if len(exp_s) == 10 and len(obs_s) == 10:
                            try:
                                dte_f = float((datetime.strptime(exp_s, "%Y-%m-%d") - datetime.strptime(obs_s, "%Y-%m-%d")).days)
                            except ValueError:
                                dte_f = 14.0
                        opt_iv_by_sym.setdefault(s_k, []).append((iv_f, max(1.0, dte_f)))

                # 2. Resolve target symbol universe (excluding ETFs/trusts that have no corporate earnings)
                if not req_syms:
                    sym_set = {s for s in opt_iv_by_sym.keys() if s not in etf_from_db}
                    if "catalysts" in tables:
                        for (s_row,) in conn.execute(
                            """
                            SELECT DISTINCT symbol FROM catalysts
                            WHERE lower(kind) IN ('earnings', 'earnings_calendar', 'earnings_pead', 'llm_earnings')
                            LIMIT 200
                            """
                        ).fetchall():
                            if s_row:
                                su = str(s_row).upper().strip()
                                if su and su not in etf_from_db:
                                    sym_set.add(su)
                    req_syms = sorted(sym_set)[:150]

                # 3. Collect historical earnings event dates + dissemination timing for target symbols
                events_by_sym: Dict[str, List[Tuple[str, int, str, Optional[Tuple[float, float]]]]] = {}
                if "catalysts" in tables and req_syms:
                    for off in range(0, len(req_syms), 80):
                        chunk = req_syms[off: off + 80]
                        ph = ",".join("?" for _ in chunk)
                        rows = conn.execute(
                            f"""
                            SELECT symbol, kind, observed_at, payload
                            FROM catalysts
                            WHERE symbol IN ({ph})
                              AND lower(kind) IN ('earnings', 'earnings_calendar', 'earnings_pead', 'llm_earnings')
                              AND SUBSTR(observed_at, 1, 10) >= ?
                            """,
                            (*chunk, cutoff_iso),
                        ).fetchall()
                        for sym_r, kind_r, obs_r, pay_r in rows:
                            s_k = str(sym_r or "").upper().strip()
                            d_ev, prio, ev_timing, pit_pair = _extract_earnings_event_info(kind_r, obs_r, pay_r)
                            if s_k and d_ev:
                                events_by_sym.setdefault(s_k, []).append((d_ev, prio, ev_timing, pit_pair))

                # 4. Compute per-symbol timing-aligned realized earnings gaps & IV crush
                bar_cols = {r[1] for r in conn.execute("PRAGMA table_info(bars)").fetchall()}
                has_open = "open" in bar_cols
                bar_sql = (
                    "SELECT SUBSTR(as_of, 1, 10) AS d, close, COALESCE(open, close) FROM bars WHERE symbol = ? AND volume > 0 AND SUBSTR(as_of, 1, 10) >= ? ORDER BY as_of ASC"
                    if has_open
                    else "SELECT SUBSTR(as_of, 1, 10) AS d, close, close FROM bars WHERE symbol = ? AND volume > 0 AND SUBSTR(as_of, 1, 10) >= ? ORDER BY as_of ASC"
                )

                for sym in req_syms:
                    raw_evs = events_by_sym.get(sym) or []
                    events_aligned = _deduplicate_quarterly_events(raw_evs, min_gap_days=25)
                    if not events_aligned:
                        continue
                    b_rows = conn.execute(bar_sql, (sym, cutoff_iso)).fetchall()
                    if len(b_rows) < 16:
                        continue
                    # Deduplicate by date preserving latest bar per date
                    by_date: Dict[str, Tuple[float, float]] = {}
                    for d_s, c_v, o_v in b_rows:
                        c_f = float(c_v or 0.0)
                        if c_f > 0.0 and math.isfinite(c_f):
                            o_f = float(o_v or c_f)
                            by_date[str(d_s)] = (c_f, o_f if (o_f > 0.0 and math.isfinite(o_f)) else c_f)
                    dates_sorted = sorted(by_date.keys())
                    if len(dates_sorted) < 16:
                        continue
                    closes = np.asarray([by_date[d][0] for d in dates_sorted], dtype=np.float64)
                    opens = np.asarray([by_date[d][1] for d in dates_sorted], dtype=np.float64)
                    log_rets = np.diff(np.log(np.maximum(closes, 1e-6)))

                    # Contemporary option chain front-dated ATM IV median (explicitly labeled as proxy!)
                    iv_snaps = opt_iv_by_sym.get(sym) or []
                    front_ivs = [iv_v for iv_v, dte_v in iv_snaps if dte_v <= 21.0]
                    sym_iv_opt = float(np.median(front_ivs)) if front_ivs else (float(np.median([x[0] for x in iv_snaps])) if iv_snaps else None)

                    gaps: List[float] = []
                    crushes: List[float] = []
                    ratios: List[float] = []
                    aligned_n = 0
                    pit_n = 0
                    chain_proxy_used = False
                    last_bar_date = dates_sorted[-1]

                    for ev_d, ev_timing, pit_pair in events_aligned:
                        if ev_d > last_bar_date:
                            continue
                        # Find first bar index >= ev_d
                        idx = int(np.searchsorted(dates_sorted, ev_d, side="left"))
                        if idx < 10 or idx >= len(dates_sorted):
                            continue

                        # D3: Align realized earnings reaction strictly to dissemination timing (BMO vs AMC):
                        # - AMC release after close of `idx` reacts ONLY on `idx -> idx+1` (never pre-release `idx-1 -> idx`!)
                        # - BMO / intraday release on `idx` reacts ONLY on `idx-1 -> idx` (never unrelated `idx -> idx+1`!)
                        if ev_timing == "amc":
                            if (idx + 1) >= len(closes):
                                continue
                            m_c = abs(closes[idx + 1] / closes[idx] - 1.0)
                            m_o = abs(opens[idx + 1] / closes[idx] - 1.0)
                            abs_gap = max(m_c, m_o)
                            pre_end = idx
                            post_start = min(len(log_rets), idx + 2)
                            post_end = min(len(log_rets), idx + 8)
                            aligned_n += 1
                        else:
                            # BMO, intraday, or date-only fallback -> strictly same-session reaction `[idx-1 -> idx]`
                            m_c = abs(closes[idx] / closes[idx - 1] - 1.0)
                            m_o = abs(opens[idx] / closes[idx - 1] - 1.0)
                            abs_gap = max(m_c, m_o)
                            pre_end = max(1, idx - 1)
                            post_start = min(len(log_rets), idx + 1)
                            post_end = min(len(log_rets), idx + 7)
                            if ev_timing in ("bmo", "intraday"):
                                aligned_n += 1

                        if not math.isfinite(abs_gap) or abs_gap <= 1e-6:
                            continue

                        pre_win = log_rets[max(0, pre_end - 20): pre_end]
                        if len(pre_win) < 5:
                            continue
                        rv_pre_daily = max(0.005, float(np.std(pre_win, ddof=1)))
                        rv_pre_ann = max(0.12, min(2.50, rv_pre_daily * math.sqrt(252.0)))

                        if post_end - post_start >= 3:
                            rv_post_daily = max(0.004, float(np.std(log_rets[post_start:post_end], ddof=1)))
                            sigma_diff_ann = max(0.10, (0.70 * rv_pre_daily + 0.30 * rv_post_daily) * math.sqrt(252.0))
                        else:
                            sigma_diff_ann = rv_pre_ann

                        # Derman/Taleb forward-variance decomposition across front-week maturity T_front:
                        # sigma_pre^2 * T = sigma_diff^2 * T + sigma_event^2
                        diff_var_t = (sigma_diff_ann ** 2) * t_front_yr
                        event_var = abs_gap ** 2
                        var_ratio = event_var / max(diff_var_t, 1e-6)
                        crush_vd = 1.0 - (1.0 / math.sqrt(1.0 + var_ratio))

                        if pit_pair is not None:
                            iv_pre_pit, iv_post_pit = pit_pair
                            crush_est = max(0.0, min(0.85, (iv_pre_pit - iv_post_pit) / max(iv_pre_pit, 1e-6)))
                            implied_ev_move = max(0.010, iv_pre_pit * math.sqrt(t_front_yr) * 0.80)
                            pit_n += 1
                        elif sym_iv_opt is not None and sym_iv_opt > 0.08:
                            chain_proxy_used = True
                            chain_premium_crush = max(0.0, min(0.70, 1.0 - (sigma_diff_ann / max(sym_iv_opt, sigma_diff_ann))))
                            crush_est = 0.65 * crush_vd + 0.35 * max(chain_premium_crush, crush_vd * 0.50)
                            # Implied event move from contemporary chain proxy vs realized earnings gap
                            implied_ev_move = max(0.010, sym_iv_opt * math.sqrt(t_front_yr) * 0.80)
                        else:
                            crush_est = crush_vd
                            sigma_pre_ann = math.sqrt((sigma_diff_ann ** 2) + (event_var / t_front_yr))
                            implied_ev_move = max(0.010, sigma_pre_ann * math.sqrt(t_front_yr) * 0.80)

                        iv_rv_ratio = float(np.clip(implied_ev_move / max(abs_gap, 0.005), 0.35, 3.50))
                        gaps.append(min(0.45, abs_gap))
                        crushes.append(float(np.clip(crush_est, 0.04, 0.78)))
                        ratios.append(iv_rv_ratio)

                    if gaps:
                        n_g = len(gaps)
                        if pit_n == n_g:
                            iv_src = "point_in_time_archive"
                        elif chain_proxy_used:
                            iv_src = "contemporary_chain_proxy"
                        else:
                            iv_src = "realized_gap_proxy"
                        se_crush = (float(np.std(crushes, ddof=1)) / math.sqrt(float(n_g))) if n_g >= 2 else 0.50
                        raw_stats[sym] = {
                            "n": n_g,
                            "aligned_n": aligned_n,
                            "crush": float(np.median(crushes)),
                            "gap": float(np.median(gaps)),
                            "ratio": float(np.median(ratios)),
                            "se_crush": se_crush,
                            "iv_source": iv_src,
                        }
    except Exception:
        pass

    # 5. Compute universe Empirical-Bayes baseline from corporate symbols with >= 2 historical prints
    rich_vals = [st for st in raw_stats.values() if st["n"] >= 2]
    if rich_vals:
        base_crush = float(np.clip(np.median([st["crush"] for st in rich_vals]), 0.10, 0.55))
        base_gap = float(np.clip(np.median([st["gap"] for st in rich_vals]), 0.02, 0.20))
        base_ratio = float(np.clip(np.median([st["ratio"] for st in rich_vals]), 0.65, 2.00))
    elif raw_stats:
        # Shrink single-print-only universe medians tightly toward institutional priors
        # so noisy 1-print news matches cannot unilaterally push the baseline or single-print symbols into 'severe' (>= 0.30).
        s_crush = float(np.clip(np.median([st["crush"] for st in raw_stats.values()]), 0.12, 0.32))
        s_gap = float(np.clip(np.median([st["gap"] for st in raw_stats.values()]), 0.02, 0.12))
        s_ratio = float(np.clip(np.median([st["ratio"] for st in raw_stats.values()]), 0.80, 1.50))
        base_crush = 0.90 * base_crush + 0.10 * s_crush
        base_gap = 0.90 * base_gap + 0.10 * s_gap
        base_ratio = 0.90 * base_ratio + 0.10 * s_ratio

    # 6. Empirical-Bayes shrinkage per symbol (heavy shrinkage on single-print noise)
    surface: Dict[str, Dict[str, Any]] = {}
    for sym in req_syms:
        if sym in etf_from_db:
            continue
        st = raw_stats.get(sym)
        if st is not None:
            n_p = int(st["n"])
            aligned_n = int(st.get("aligned_n") or 0)
            iv_src = str(st.get("iv_source") or "realized_gap_proxy")
            if n_p <= 1:
                w_emp = 1.0 / (1.0 + max(eff_prior_n * 3.0, 9.0))
            else:
                w_emp = float(n_p) / (float(n_p) + eff_prior_n)
            exp_crush = float(np.clip(w_emp * st["crush"] + (1.0 - w_emp) * base_crush, 0.05, 0.75))
            med_gap = float(np.clip(w_emp * st["gap"] + (1.0 - w_emp) * base_gap, 0.005, 0.40))
            iv_ratio = float(np.clip(w_emp * st["ratio"] + (1.0 - w_emp) * base_ratio, 0.35, 3.50))
            proxy_pen = 0.0 if iv_src == "point_in_time_archive" else 0.10
            sample_unc = min(1.0, max(float(st.get("se_crush") or 0.0), 1.0 / math.sqrt(float(n_p) + 1.0)) + proxy_pen)
            suff_sample = bool(n_p >= 3 or (iv_src == "point_in_time_archive" and n_p >= 2 and sample_unc <= 0.35))
        else:
            n_p = 0
            aligned_n = 0
            iv_src = "prior_fallback"
            exp_crush = base_crush
            med_gap = base_gap
            iv_ratio = base_ratio
            sample_unc = 1.0
            suff_sample = False

        if exp_crush >= 0.30:
            sev = "severe"
        elif exp_crush >= 0.18:
            sev = "moderate"
        else:
            sev = "low"

        surface[sym] = {
            "expected_iv_crush_pct": round(exp_crush, 4),
            "median_abs_earnings_gap_pct": round(med_gap, 4),
            "implied_vs_realized_move_ratio": round(iv_ratio, 4),
            "crush_severity": sev,
            "sample_prints": n_p,
            "historical_event_count": n_p,
            "aligned_event_count": aligned_n,
            "sample_uncertainty": round(sample_unc, 4),
            "sufficient_sample": suff_sample,
            "iv_source": iv_src,
            "updated_at": now_iso,
        }

    return surface
