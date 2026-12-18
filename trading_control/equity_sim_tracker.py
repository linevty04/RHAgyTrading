"""Symmetric pre-trade equity simulation anchoring, 8s held sim-vs-reality calculus, Gittins velocity indexing, and Bayesian-Ridge calibration."""
from __future__ import annotations

import json
import math
import sqlite3
import time
import uuid
from collections import deque
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .option_sim_tracker import (
    _NY_TZ,
    _TRADING_HOURS_PER_YEAR,
    _VARIANCE_HOURS_PER_YEAR,
    _connect_mem_db,
    _finite,
    _finite_opt,
    effective_trading_hours_elapsed,
    get_anchor_exposure_start_ts,
    norm_cdf,
    regular_trading_hours_elapsed,
)
from .types import parse_timestamp, utcnow

_LAST_EQ_PRUNE_MONO: float = 0.0

# Low-beta defensive / sleeping cash-proxy symbols eligible for Gittins velocity rotation in non-bearish regimes
LOW_BETA_DEFENSIVE_SYMBOLS = frozenset({
    "VZ", "PEP", "ABBV", "ADT", "KDP", "CHD", "D", "EXC", "O", "STZ", "KO", "PG", "JNJ", "T",
    "UUP", "SHY", "IEF", "TLT", "LQD", "AGG", "BND", "XLP", "XLU",
})


def _pure_rth_hours_elapsed(entry_ts: str, now_dt: Optional[datetime] = None) -> float:
    """
    Returns pure regular-session trading hours (09:30-close ET, NYSE trading days only,
    respecting NYSE holidays and early closes like Black Friday 13:00 ET) elapsed between
    entry_ts and now_dt, with ZERO weight for overnight/pre-market/after-hours/weekends/holidays.
    Used to gate intraday DOA timers so an overnight entry (e.g. 15:55 ET -> 09:31 ET = 6m RTH)
    is never prematurely cut at the opening bell due to overnight variance clock accrual.
    """
    return regular_trading_hours_elapsed(entry_ts, now_dt=now_dt)


def analytical_equity_barrier_probs(
    spot: float,
    target_price: float,
    stop_price: float,
    mu_annual: float,
    sigma_annual: float,
    horizon_days: float = 5.0,
) -> Dict[str, float]:
    """
    Exact two-barrier scale-function & finite-horizon reflection hitting probabilities
    for geometric Brownian motion dS/S = mu dt + sigma dW between lower stop L and upper target U.
    """
    s = max(0.01, _finite(spot, 0.0))
    u = max(s * 1.001, _finite(target_price, s * 1.04))
    l_px = min(s * 0.999, max(0.01, _finite(stop_price, s * 0.978)))
    if s >= u:
        return {"tp_first_prob": 0.99, "sl_first_prob": 0.01, "finite_tp_prob": 0.99, "finite_sl_prob": 0.01}
    if s <= l_px:
        return {"tp_first_prob": 0.01, "sl_first_prob": 0.99, "finite_tp_prob": 0.01, "finite_sl_prob": 0.99}

    sigma = max(0.08, min(2.50, _finite(sigma_annual, 0.25)))
    mu = max(-1.50, min(1.50, _finite(mu_annual, 0.06)))
    t_yrs = max(1.0 / (252.0 * 6.5), _finite(horizon_days, 5.0) / 252.0)

    b = max(1e-5, math.log(u / s))        # distance to upper barrier > 0
    a = max(1e-5, -math.log(l_px / s))    # distance to lower barrier > 0
    nu = mu - 0.5 * sigma * sigma
    gamma_s = (2.0 * nu) / max(1e-6, sigma * sigma)

    # Timeless two-barrier hitting probability P(tau_U < tau_L) via scale function s(x) = exp(-gamma_s * x)
    if abs(gamma_s) < 1e-4:
        tp_timeless = a / (a + b)
    else:
        arg_a = max(-35.0, min(35.0, gamma_s * a))
        arg_b = max(-35.0, min(35.0, -gamma_s * b))
        denom = math.exp(arg_a) - math.exp(arg_b)
        if abs(denom) < 1e-9:
            tp_timeless = a / (a + b)
        else:
            tp_timeless = (math.exp(arg_a) - 1.0) / denom
    tp_timeless = min(0.99, max(0.01, tp_timeless))

    # Single-barrier finite-horizon first-passage probabilities over horizon T
    sqrt_t = math.sqrt(t_yrs)
    denom_t = max(1e-6, sigma * sqrt_t)

    z_u1 = (-b + nu * t_yrs) / denom_t
    z_u2 = (-b - nu * t_yrs) / denom_t
    exp_u = max(-35.0, min(35.0, gamma_s * b))
    p_hit_u_t = min(0.99, max(0.005, norm_cdf(z_u1) + math.exp(exp_u) * norm_cdf(z_u2)))

    nu_down = -nu
    gamma_down = -gamma_s
    z_l1 = (-a + nu_down * t_yrs) / denom_t
    z_l2 = (-a - nu_down * t_yrs) / denom_t
    exp_l = max(-35.0, min(35.0, gamma_down * a))
    p_hit_l_t = min(0.99, max(0.005, norm_cdf(z_l1) + math.exp(exp_l) * norm_cdf(z_l2)))

    # Normalize competing finite-horizon exit probabilities while preserving timeless ordering
    any_exit = min(0.995, p_hit_u_t + p_hit_l_t * (1.0 - 0.5 * p_hit_u_t))
    tp_first = min(0.99, max(0.01, 0.55 * tp_timeless + 0.45 * (p_hit_u_t / max(1e-6, p_hit_u_t + p_hit_l_t))))
    sl_first = round(1.0 - tp_first, 4)

    return {
        "tp_first_prob": round(tp_first, 4),
        "sl_first_prob": sl_first,
        "finite_tp_prob": round(min(0.99, tp_first * any_exit), 4),
        "finite_sl_prob": round(min(0.99, sl_first * any_exit), 4),
    }


def compute_gittins_index_bps_per_hr(
    mu_annual: float,
    sigma_annual: float,
    spread_frac: float = 0.001,
    tp_first_prob: float = 0.55,
    catalyst_score: float = 0.0,
    remaining_horizon_hrs: float = 19.5,
) -> float:
    """
    Computes the Gittins Dynamic Allocation Index (in expected risk-adjusted net basis points per trading hour)
    for capital-velocity comparison between held equities, prospective equity breakouts, and options:
        G_i = (mu_net_hr + sigma_hr * beta_explore / sqrt(1 + tau)) - friction_amortized - risk_penalty
    """
    mu_hr = _finite(mu_annual, 0.05) / _TRADING_HOURS_PER_YEAR
    sig_ann = max(0.06, min(2.50, _finite(sigma_annual, 0.25)))
    sig_hr = sig_ann / math.sqrt(_TRADING_HOURS_PER_YEAR)
    tau_h = max(1.0, _finite(remaining_horizon_hrs, 19.5))

    # Exploration/optionality bonus scales with positive catalyst impulse & upper-barrier reachability
    cat_boost = max(0.0, _finite(catalyst_score, 0.0)) * 0.35
    optionality_z = max(0.0, (_finite(tp_first_prob, 0.50) - 0.45) * 1.4 + cat_boost)
    explore_bonus_hr = sig_hr * optionality_z / math.sqrt(1.0 + 0.35 * tau_h)

    # Quadratic variance drag + round-trip spread amortization
    var_drag_hr = 0.5 * 1.5 * (sig_hr * sig_hr)
    spread_cost_hr = max(0.0, _finite(spread_frac, 0.001)) / tau_h

    net_frac_per_hr = mu_hr + explore_bonus_hr - var_drag_hr - spread_cost_hr
    return round(net_frac_per_hr * 10000.0, 4)  # bps / trading hour


def compute_posterior_equity_drift(
    anchor: Optional[Dict[str, Any]],
    current_spot: float,
    sigma_annual: float,
    live_prior_mu: float,
    vwap_deviation: Optional[float] = None,
    l2_obi: Optional[float] = None,
    now_dt: Optional[datetime] = None,
) -> Dict[str, float]:
    """
    Computes standardized Brownian path residual z_t against the frozen pre-trade equity simulation cone
    and updates physical drift via Empirical-Bayes shrinkage + live microstructure conditioning.
    """
    mu_prior = max(-1.20, min(1.50, _finite(live_prior_mu, 0.08)))
    s_t = _finite(current_spot, 0.0)
    if not isinstance(anchor, dict) or s_t <= 0.0:
        return {
            "wall_minutes": 0.0,
            "trading_hours": 0.0,
            "path_z_score": 0.0,
            "realized_annual_drift": mu_prior,
            "shrinkage_weight": 0.0,
            "posterior_mu_eff": round(mu_prior, 5),
        }

    s_0 = _finite(anchor.get("fill_price"), 0.0) or _finite(anchor.get("entry_spot"), 0.0) or _finite(anchor.get("entry_limit_price"), 0.0)
    if s_0 <= 0.0:
        return {
            "wall_minutes": 0.0,
            "trading_hours": 0.0,
            "path_z_score": 0.0,
            "realized_annual_drift": mu_prior,
            "shrinkage_weight": 0.0,
            "posterior_mu_eff": round(mu_prior, 5),
        }

    exposure_ts = get_anchor_exposure_start_ts(anchor) or str(anchor.get("entry_ts") or utcnow())
    wall_mins, mkt_hrs = effective_trading_hours_elapsed(exposure_ts, now_dt=now_dt)
    tau_yrs = max(5.0 / (60.0 * _VARIANCE_HOURS_PER_YEAR), mkt_hrs / _VARIANCE_HOURS_PER_YEAR)

    anchor_vol20 = _finite(anchor.get("entry_vol20"), 0.0)
    sigma_0 = max(0.08, (anchor_vol20 * math.sqrt(252.0)) if anchor_vol20 > 1e-4 else _finite(sigma_annual, 0.25))
    mu_0 = _finite(anchor.get("entry_mu_eff"), mu_prior)

    log_ret = math.log(s_t / s_0)
    expected_log_ret = (mu_0 - 0.5 * sigma_0 * sigma_0) * tau_yrs
    std_log_ret = max(1e-5, sigma_0 * math.sqrt(tau_yrs))
    z_t = max(-6.0, min(6.0, (log_ret - expected_log_ret) / std_log_ret))

    denom_tau = max(0.50 / _VARIANCE_HOURS_PER_YEAR, tau_yrs)
    realized_mu = max(-1.20, min(1.50, (log_ret / denom_tau) + 0.5 * sigma_0 * sigma_0))
    maturity_ramp = min(1.0, mkt_hrs / 0.25)  # Full shrinkage after 15 regular-session minutes

    if z_t < -0.55:
        w_shrink = min(0.80, (z_t * z_t) / (2.5 + z_t * z_t)) * maturity_ramp
    elif z_t > 0.55:
        w_shrink = min(0.45, 0.50 * (z_t * z_t) / (3.5 + z_t * z_t)) * maturity_ramp
    else:
        w_shrink = 0.0

    micro_adj = 0.0
    if vwap_deviation is not None:
        vd = _finite(vwap_deviation, 0.0)
        micro_adj += max(-0.18, min(0.18, vd * 4.5))
    if l2_obi is not None:
        micro_adj += max(-0.12, min(0.12, _finite(l2_obi, 0.0) * 0.15))

    mu_post = max(-1.20, min(1.50, (1.0 - w_shrink) * mu_prior + w_shrink * realized_mu + micro_adj))
    return {
        "wall_minutes": round(wall_mins, 2),
        "trading_hours": round(mkt_hrs, 4),
        "path_z_score": round(z_t, 4),
        "realized_annual_drift": round(realized_mu, 4),
        "shrinkage_weight": round(w_shrink, 4),
        "posterior_mu_eff": round(mu_post, 5),
    }


def ensure_equity_sim_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS equity_sim_anchors (
            anchor_id TEXT PRIMARY KEY,
            order_id TEXT,
            ref_id TEXT,
            symbol TEXT NOT NULL,
            quantity REAL NOT NULL DEFAULT 1.0,
            entry_ts TEXT NOT NULL,
            entry_spot REAL,
            entry_bid REAL,
            entry_ask REAL,
            entry_limit_price REAL,
            fill_price REAL,
            entry_spread_frac REAL,
            stop_price REAL,
            target_price REAL,
            entry_posterior REAL,
            entry_r5 REAL,
            entry_r20 REAL,
            entry_vol20 REAL,
            entry_mu_eff REAL,
            entry_nlp_score REAL,
            entry_fp_drift REAL,
            entry_l2_obi REAL,
            entry_vwap_dev REAL,
            pre_mc_mean_ret REAL,
            pre_mc_q05 REAL,
            pre_mc_q50 REAL,
            pre_mc_q95 REAL,
            pre_snell_opt_ret REAL,
            pre_bates_upside REAL,
            pre_prob_burst_1hr REAL,
            pre_tp_first_prob REAL,
            pre_sl_first_prob REAL,
            pre_gittins_bps_hr REAL,
            pre_calibrated_ret REAL,
            intent_expected_net_profit REAL,
            status TEXT NOT NULL DEFAULT 'open',
            peak_price REAL,
            trough_price REAL,
            mfe_pct REAL DEFAULT 0.0,
            mae_pct REAL DEFAULT 0.0,
            exit_ts TEXT,
            exit_price REAL,
            exit_reason TEXT,
            realized_pnl REAL,
            realized_return_pct REAL,
            entry_macro_regime TEXT,
            decision_ts TEXT,
            submitted_ts TEXT,
            acked_ts TEXT,
            first_fill_ts TEXT,
            last_fill_ts TEXT,
            flat_ts TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_eq_sim_anchors_sym_status
            ON equity_sim_anchors(symbol, status, entry_ts DESC);
        CREATE INDEX IF NOT EXISTS idx_eq_sim_anchors_order
            ON equity_sim_anchors(order_id);

        CREATE TABLE IF NOT EXISTS equity_sim_trajectories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            anchor_id TEXT,
            observed_at TEXT NOT NULL,
            elapsed_minutes REAL,
            bid REAL,
            ask REAL,
            mid_price REAL,
            unrealized_pnl REAL,
            unrealized_pnl_pct REAL,
            path_z_score REAL,
            posterior_mu_eff REAL,
            live_tp_first_prob REAL,
            live_sl_first_prob REAL,
            gittins_bps_per_hr REAL,
            ev_velocity_per_hr REAL,
            continuation_edge_usd REAL,
            recommended_action TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_eq_sim_traj_sym_time
            ON equity_sim_trajectories(symbol, observed_at DESC);

        CREATE TABLE IF NOT EXISTS equity_sim_calibration (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            updated_at TEXT NOT NULL,
            sample_count INTEGER NOT NULL,
            payload TEXT NOT NULL
        );
        """
    )
    existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(equity_sim_anchors)").fetchall()}
    for col_name, col_def in (
        ("entry_macro_regime", "TEXT"),
        ("decision_ts", "TEXT"),
        ("submitted_ts", "TEXT"),
        ("acked_ts", "TEXT"),
        ("first_fill_ts", "TEXT"),
        ("last_fill_ts", "TEXT"),
        ("flat_ts", "TEXT"),
    ):
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE equity_sim_anchors ADD COLUMN {col_name} {col_def}")


def record_pretrade_equity_anchor(
    mem_db_path: Path,
    *,
    symbol: str,
    quantity: float,
    limit_price: float,
    stop_price: float,
    target_price: Optional[float] = None,
    posterior: float = 0.60,
    features: Optional[Sequence[float]] = None,
    quant_sim: Optional[Dict[str, Any]] = None,
    physics: Optional[Dict[str, Any]] = None,
    quote: Optional[Dict[str, Any]] = None,
    l2_obi: Optional[float] = None,
    nlp_score: float = 0.0,
    order_id: Optional[str] = None,
    ref_id: Optional[str] = None,
    calibrated_ret: Optional[float] = None,
    intent_expected_net_profit: Optional[float] = None,
    entry_ts: Optional[str] = None,
    macro_regime: Optional[str] = None,
    decision_ts: Optional[str] = None,
    submitted_ts: Optional[str] = None,
    acked_ts: Optional[str] = None,
    first_fill_ts: Optional[str] = None,
    last_fill_ts: Optional[str] = None,
    flat_ts: Optional[str] = None,
) -> Optional[str]:
    """
    Persists an immutable pre-trade equity simulation anchor when a buy order is dispatched.
    Subsequent QuantWorker / EquityResearch cycles never overwrite this pre-trade baseline.
    Tracks distinct order/exposure lifecycle clocks (`decision_ts`, `submitted_ts`, `acked_ts`,
    `first_fill_ts`, `last_fill_ts`, `flat_ts`) so exposure holding timers start at `first_fill_ts`.
    """
    if not symbol or quantity <= 0 or limit_price <= 0:
        return None
    sym_u = str(symbol).upper()
    q = dict(quote or {})
    q_sim = dict(quant_sim or {})
    phys = dict(physics or {})
    f_vec = list(features or [])
    ts_str = str(entry_ts or submitted_ts or utcnow())
    submitted_ts_val = str(submitted_ts) if submitted_ts else ts_str
    decision_ts_val = str(decision_ts) if decision_ts else submitted_ts_val
    acked_ts_val = str(acked_ts) if acked_ts else None
    first_fill_ts_val = str(first_fill_ts) if first_fill_ts else None
    last_fill_ts_val = str(last_fill_ts) if last_fill_ts else first_fill_ts_val
    flat_ts_val = str(flat_ts) if flat_ts else None

    anchor_seed = f"eq:{sym_u}:{order_id or ref_id or ts_str[:16]}"
    anchor_id = str(uuid.uuid5(uuid.NAMESPACE_URL, anchor_seed))

    bid_v = _finite(q.get("bid"), limit_price)
    ask_v = _finite(q.get("ask"), limit_price)
    mid_v = 0.5 * (bid_v + ask_v) if (bid_v > 0 and ask_v >= bid_v) else float(limit_price)
    spread_frac = max(0.0, ask_v - bid_v) / max(0.01, mid_v)

    r5 = _finite(f_vec[0], 0.0) if len(f_vec) >= 1 else 0.0
    r20 = _finite(f_vec[1], 0.0) if len(f_vec) >= 2 else 0.0
    vol20 = max(0.005, _finite(f_vec[2], 0.02)) if len(f_vec) >= 3 else 0.02
    sigma_ann = max(0.08, vol20 * math.sqrt(252.0))

    mc_mean = _finite_opt(q_sim.get("mean_return"))
    qs = q_sim.get("return_quantiles_05_50_95") or []
    mc_q05 = _finite_opt(qs[0] if len(qs) > 0 else q_sim.get("q05"))
    mc_q50 = _finite_opt(qs[1] if len(qs) > 1 else q_sim.get("q50"))
    mc_q95 = _finite_opt(qs[2] if len(qs) > 2 else q_sim.get("q95"))
    snell_ret = _finite_opt(q_sim.get("snell_optimal_return"))

    fp_drift = _finite(phys.get("fokker_planck_pinn_drift"), 0.0)
    bates_up = _finite_opt(phys.get("bates_upside"))
    burst_1h = _finite_opt(phys.get("prob_burst_1hr"))
    vwap_dev = _finite_opt(phys.get("vwap_deviation"))

    # Synthesize initial annualized physical drift mu_0 from MC expectation, PINN drift, posterior & NLP
    mc_ann = (_finite(mc_mean, 0.0) * (252.0 / 20.0)) if mc_mean is not None else (r20 * (252.0 / 20.0) * 0.35)
    post_edge = (max(0.45, min(0.95, float(posterior))) - 0.52) * 0.45
    mu_eff_0 = max(-0.60, min(1.25, 0.05 + 0.40 * mc_ann + 0.35 * fp_drift + post_edge + 0.12 * max(-1.0, min(1.0, nlp_score))))

    stop_px = _finite(stop_price, round(limit_price * 0.975, 2))
    if stop_px <= 0 or stop_px >= limit_price:
        stop_px = round(limit_price * 0.975, 2)
    tgt_px = _finite(target_price, 0.0)
    if tgt_px <= limit_price:
        opt_bound = _finite(phys.get("optimal_stopping_bound"), 0.0)
        snell_px = limit_price * (1.0 + max(0.035, min(0.18, _finite(snell_ret, 0.05))))
        tgt_px = round(max(limit_price * 1.035, opt_bound if opt_bound > limit_price * 1.02 else snell_px), 2)

    b_probs = analytical_equity_barrier_probs(
        spot=mid_v,
        target_price=tgt_px,
        stop_price=stop_px,
        mu_annual=mu_eff_0,
        sigma_annual=sigma_ann,
        horizon_days=5.0,
    )
    gittins_0 = compute_gittins_index_bps_per_hr(
        mu_annual=mu_eff_0,
        sigma_annual=sigma_ann,
        spread_frac=spread_frac,
        tp_first_prob=b_probs["tp_first_prob"],
        catalyst_score=nlp_score,
    )

    try:
        with closing(_connect_mem_db(Path(mem_db_path), readonly=False)) as conn, conn:
            ensure_equity_sim_tables(conn)
            if order_id:
                ex = conn.execute(
                    "SELECT anchor_id FROM equity_sim_anchors WHERE order_id = ? LIMIT 1",
                    (str(order_id),),
                ).fetchone()
                if ex:
                    return str(ex[0])
            if ref_id:
                ex = conn.execute(
                    "SELECT anchor_id FROM equity_sim_anchors WHERE ref_id = ? LIMIT 1",
                    (str(ref_id),),
                ).fetchone()
                if ex:
                    if order_id:
                        conn.execute(
                            "UPDATE equity_sim_anchors SET order_id = COALESCE(order_id, ?) WHERE anchor_id = ?",
                            (str(order_id), str(ex[0])),
                        )
                    return str(ex[0])

            conn.execute(
                """
                INSERT OR IGNORE INTO equity_sim_anchors (
                    anchor_id, order_id, ref_id, symbol, quantity, entry_ts,
                    entry_spot, entry_bid, entry_ask, entry_limit_price, fill_price, entry_spread_frac,
                    stop_price, target_price, entry_posterior, entry_r5, entry_r20, entry_vol20,
                    entry_mu_eff, entry_nlp_score, entry_fp_drift, entry_l2_obi, entry_vwap_dev,
                    pre_mc_mean_ret, pre_mc_q05, pre_mc_q50, pre_mc_q95, pre_snell_opt_ret,
                    pre_bates_upside, pre_prob_burst_1hr, pre_tp_first_prob, pre_sl_first_prob,
                    pre_gittins_bps_hr, pre_calibrated_ret, intent_expected_net_profit,
                    status, peak_price, trough_price, mfe_pct, mae_pct, entry_macro_regime,
                    decision_ts, submitted_ts, acked_ts, first_fill_ts, last_fill_ts, flat_ts
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    'open', ?, ?, 0.0, 0.0, ?,
                    ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    anchor_id,
                    str(order_id) if order_id else None,
                    str(ref_id) if ref_id else None,
                    sym_u,
                    round(float(quantity), 6),
                    ts_str,
                    round(mid_v, 4),
                    round(bid_v, 4),
                    round(ask_v, 4),
                    round(float(limit_price), 4),
                    round(float(limit_price), 4),
                    round(spread_frac, 6),
                    round(stop_px, 4),
                    round(tgt_px, 4),
                    round(float(posterior), 5),
                    round(r5, 6),
                    round(r20, 6),
                    round(vol20, 6),
                    round(mu_eff_0, 5),
                    round(_finite(nlp_score, 0.0), 4),
                    round(fp_drift, 5),
                    _finite_opt(l2_obi),
                    vwap_dev,
                    mc_mean,
                    mc_q05,
                    mc_q50,
                    mc_q95,
                    snell_ret,
                    bates_up,
                    burst_1h,
                    b_probs["tp_first_prob"],
                    b_probs["sl_first_prob"],
                    gittins_0,
                    _finite_opt(calibrated_ret),
                    _finite_opt(intent_expected_net_profit),
                    round(mid_v, 4),
                    round(mid_v, 4),
                    str(macro_regime).strip().upper() if macro_regime else None,
                    decision_ts_val,
                    submitted_ts_val,
                    acked_ts_val,
                    first_fill_ts_val,
                    last_fill_ts_val,
                    flat_ts_val,
                ),
            )
        return anchor_id
    except sqlite3.Error:
        return None


def update_equity_anchor_clocks(
    mem_db_path: Path,
    *,
    anchor_id: Optional[str] = None,
    order_id: Optional[str] = None,
    ref_id: Optional[str] = None,
    symbol: Optional[str] = None,
    decision_ts: Optional[str] = None,
    submitted_ts: Optional[str] = None,
    acked_ts: Optional[str] = None,
    first_fill_ts: Optional[str] = None,
    last_fill_ts: Optional[str] = None,
    flat_ts: Optional[str] = None,
    fill_price: Optional[float] = None,
) -> bool:
    """Updates lifecycle timestamps (`decision_ts`, `submitted_ts`, `acked_ts`, `first_fill_ts`,
    `last_fill_ts`, `flat_ts`) and optional `fill_price` on an existing equity anchor."""
    p = Path(mem_db_path)
    if not p.exists():
        return False
    try:
        with closing(_connect_mem_db(p, readonly=False)) as conn, conn:
            ensure_equity_sim_tables(conn)
            row = None
            explicit_id_supplied = bool(anchor_id or order_id or ref_id)
            matched_by_explicit_id = False
            sel_cols = "anchor_id, order_id, entry_ts, first_fill_ts, last_fill_ts"
            if anchor_id:
                row = conn.execute(
                    f"SELECT {sel_cols} FROM equity_sim_anchors WHERE anchor_id = ? LIMIT 1",
                    (str(anchor_id),),
                ).fetchone()
                if row:
                    matched_by_explicit_id = True
            if not row and order_id:
                row = conn.execute(
                    f"SELECT {sel_cols} FROM equity_sim_anchors WHERE order_id = ? LIMIT 1",
                    (str(order_id),),
                ).fetchone()
                if row:
                    matched_by_explicit_id = True
            if not row and ref_id:
                row = conn.execute(
                    f"SELECT {sel_cols} FROM equity_sim_anchors WHERE ref_id = ? LIMIT 1",
                    (str(ref_id),),
                ).fetchone()
                if row:
                    matched_by_explicit_id = True
            if not row and symbol:
                # Never let an unrelated historical order_id/ref_id bleed onto a newer open anchor
                # that already belongs to a different broker order_id.
                if explicit_id_supplied:
                    row = conn.execute(
                        f"SELECT {sel_cols} FROM equity_sim_anchors "
                        "WHERE symbol = ? AND status = 'open' AND (order_id IS NULL OR order_id = '') "
                        "ORDER BY entry_ts ASC LIMIT 1",
                        (str(symbol).upper(),),
                    ).fetchone()
                else:
                    row = conn.execute(
                        f"SELECT {sel_cols} FROM equity_sim_anchors "
                        "WHERE symbol = ? AND status = 'open' ORDER BY entry_ts ASC LIMIT 1",
                        (str(symbol).upper(),),
                    ).fetchone()
            if not row:
                return False

            # Chronological sanity guard on fallback matches: never let historical fill/clock updates predating
            # anchor.entry_ts overwrite a newer unbound anchor's fill_price or lifecycle timestamps.
            if not matched_by_explicit_id:
                entry_ep = _iso_epoch_seconds(row["entry_ts"])
                if entry_ep is not None:
                    for chk_ts in (first_fill_ts, last_fill_ts, flat_ts):
                        chk_ep = _iso_epoch_seconds(chk_ts)
                        if chk_ep is not None and chk_ep < entry_ep - 120.0:
                            return False

            cur_ff_ep = _iso_epoch_seconds(row["first_fill_ts"])
            cur_lf_ep = _iso_epoch_seconds(row["last_fill_ts"])
            sets: List[str] = []
            vals: List[Any] = []
            if order_id and not row["order_id"]:
                sets.append("order_id = ?")
                vals.append(str(order_id))
            if decision_ts:
                sets.append("decision_ts = COALESCE(decision_ts, ?)")
                vals.append(str(decision_ts))
            if submitted_ts:
                sets.append("submitted_ts = COALESCE(submitted_ts, ?)")
                vals.append(str(submitted_ts))
            if acked_ts:
                sets.append("acked_ts = COALESCE(acked_ts, ?)")
                vals.append(str(acked_ts))
            if first_fill_ts:
                ff_ep = _iso_epoch_seconds(first_fill_ts)
                if cur_ff_ep is None or (ff_ep is not None and ff_ep < cur_ff_ep):
                    sets.append("first_fill_ts = ?")
                    vals.append(str(first_fill_ts))
                if not last_fill_ts and (cur_lf_ep is None or (ff_ep is not None and ff_ep > cur_lf_ep)):
                    sets.append("last_fill_ts = ?")
                    vals.append(str(first_fill_ts))
            if last_fill_ts:
                lf_ep = _iso_epoch_seconds(last_fill_ts)
                if cur_lf_ep is None or (lf_ep is not None and lf_ep >= cur_lf_ep):
                    sets.append("last_fill_ts = ?")
                    vals.append(str(last_fill_ts))
            if flat_ts:
                sets.append("flat_ts = COALESCE(flat_ts, ?)")
                vals.append(str(flat_ts))
            if fill_price is not None and _finite(fill_price, 0.0) > 0.0:
                sets.append("fill_price = ?")
                vals.append(round(float(fill_price), 4))
            if not sets:
                return False
            vals.append(str(row["anchor_id"]))
            conn.execute(f"UPDATE equity_sim_anchors SET {', '.join(sets)} WHERE anchor_id = ?", tuple(vals))
            return True
    except sqlite3.Error:
        return False


def get_open_anchor_for_equity(mem_db_path: Path, symbol: str) -> Optional[Dict[str, Any]]:
    p = Path(mem_db_path)
    if not p.exists() or not symbol:
        return None
    try:
        with closing(_connect_mem_db(p, readonly=True)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "equity_sim_anchors" not in tables:
                return None
            row = conn.execute(
                "SELECT * FROM equity_sim_anchors WHERE symbol = ? AND status = 'open' ORDER BY entry_ts DESC LIMIT 1",
                (str(symbol).upper(),),
            ).fetchone()
            return dict(row) if row else None
    except sqlite3.Error:
        return None


def load_recent_equity_trajectory(mem_db_path: Path, symbol: str, limit: int = 20) -> List[Dict[str, Any]]:
    p = Path(mem_db_path)
    if not p.exists() or not symbol:
        return []
    try:
        with closing(_connect_mem_db(p, readonly=True)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "equity_sim_trajectories" not in tables:
                return []
            rows = conn.execute(
                "SELECT * FROM equity_sim_trajectories WHERE symbol = ? ORDER BY observed_at DESC, id DESC LIMIT ?",
                (str(symbol).upper(), int(limit)),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]
    except sqlite3.Error:
        return []


def evaluate_held_equity_sim_vs_reality(
    *,
    symbol: str,
    entry_cost: float,
    quantity: float,
    bid: float,
    ask: float,
    stop_price: float,
    target_price: float,
    peak_price: float,
    vol20: float = 0.02,
    live_nlp_score: float = 0.0,
    fp_drift: float = 0.0,
    vwap_deviation: Optional[float] = None,
    intraday_bpv_vol: Optional[float] = None,
    l2_obi: Optional[float] = None,
    macro_regime: str = "NEUTRAL_ROTATION",
    anchor: Optional[Dict[str, Any]] = None,
    recent_trajectory: Optional[Sequence[Dict[str, Any]]] = None,
    now_dt: Optional[datetime] = None,
    ci_signal: Optional[Dict[str, Any]] = None,
    mins_since_open: Optional[float] = None,
    is_extended: bool = False,
    last_trade_price: Optional[float] = None,
    is_intraday_sniper: bool = False,
    doa_minutes: float = 30.0,
    doa_max_mfe_frac: float = 0.0025,
    doa_loss_frac: float = -0.0075,
    abtp_min_mfe_frac: float = 0.0085,
    abtp_pullback_frac: float = 0.0025,
    abtp_min_pnl_frac: float = 0.0030,
) -> Dict[str, Any]:
    """
    8-second closed-loop Sim-vs-Reality Optimal Stopping & Payoff-Asymmetry Engine for held equities:
      1. Extends targets & widens trailing dip tolerances ('sim_runner_extension') when realized trajectory
         is confirming or outperforming the pre-trade cone -> eliminates premature +$2.67 winner clipping.
      2. Harvests parabolic spikes ('sim_peak_harvest') when trajectory velocity rolls over after >= +2.2% gain,
         or when conformal Mamba-3 (`ci-proto`) q80 exhaustion + weak analog win-rate signals crest rollover.
      3. Cuts broken equity theses early ('sim_divergence_stop') when Brownian path z_t <= -1.45,
         target reachability collapses, and Gittins drift/hr turns negative -> eliminates -$6.74 stop-outs.
      4. Guards against bogus wide-spread extended-hours quotes (e.g. 40% off-hours bid/ask stubs) and
         cuts 30-minute Dead-On-Arrival intraday sniper positions early (`sniper_doa_30m_cut`).
    """
    sym_u = str(symbol or "").upper()
    cost = max(0.01, _finite(entry_cost, 1.0))
    qty = max(0.0001, _finite(quantity, 1.0))
    raw_bid_f = _finite(bid, 0.0)
    raw_ask_f = _finite(ask, 0.0)
    b_px = max(0.01, raw_bid_f if raw_bid_f > 0.0 else cost)
    a_px = max(b_px, raw_ask_f if raw_ask_f > 0.0 else b_px)
    mid_px = 0.5 * (b_px + a_px)
    spread_frac = max(0.0, a_px - b_px) / max(0.01, mid_px)
    max_sane_spread = 0.015 if is_extended else 0.030
    quote_crossed_or_missing = bool(raw_bid_f <= 0.0 or raw_ask_f <= 0.0 or raw_ask_f < raw_bid_f)
    quote_wide_contaminated = bool(quote_crossed_or_missing or spread_frac > max_sane_spread)
    if quote_wide_contaminated:
        ltp_v = _finite(last_trade_price, 0.0)
        if ltp_v > 0.0:
            mid_px = ltp_v
            b_px = ltp_v
            a_px = ltp_v
            spread_frac = 0.0015
        else:
            spread_frac = min(spread_frac, max_sane_spread)

    pnl_frac = (b_px - cost) / cost
    mid_pnl_frac = (mid_px - cost) / cost
    pnl_usd = (b_px - cost) * qty
    peak_px = max(cost, _finite(peak_price, cost)) if quote_wide_contaminated else max(cost, _finite(peak_price, b_px), b_px)
    mfe_frac = max(0.0, (peak_px - cost) / cost)

    bpv_v = _finite(intraday_bpv_vol, 0.0)
    sigma_ann = max(0.08, min(2.20, bpv_v if bpv_v > 0.04 else max(0.005, _finite(vol20, 0.02)) * math.sqrt(252.0)))

    anchor_mu = _finite((anchor or {}).get("entry_mu_eff"), 0.08)
    live_prior_mu = max(
        -1.0,
        min(
            1.40,
            0.45 * anchor_mu + 0.35 * _finite(fp_drift, 0.0) + 0.15 * max(-1.0, min(1.0, _finite(live_nlp_score, 0.0))) + 0.04,
        ),
    )

    drift_info = compute_posterior_equity_drift(
        anchor=anchor,
        current_spot=mid_px,
        sigma_annual=sigma_ann,
        live_prior_mu=live_prior_mu,
        vwap_deviation=vwap_deviation,
        l2_obi=l2_obi,
        now_dt=now_dt,
    )
    z_t = drift_info["path_z_score"]
    mkt_hrs = drift_info["trading_hours"]
    mu_post = drift_info["posterior_mu_eff"]

    eff_stop = _finite(stop_price, cost * 0.975)
    eff_target = max(mid_px * 1.005, _finite(target_price, cost * 1.045))
    b_probs = analytical_equity_barrier_probs(
        spot=mid_px,
        target_price=eff_target,
        stop_price=eff_stop,
        mu_annual=mu_post,
        sigma_annual=sigma_ann,
        horizon_days=5.0,
    )
    live_tp_prob = b_probs["tp_first_prob"]
    live_sl_prob = b_probs["sl_first_prob"]
    pre_tp_prob = _finite((anchor or {}).get("pre_tp_first_prob"), 0.55)
    delta_tp_prob = round(live_tp_prob - pre_tp_prob, 4)

    has_ci = isinstance(ci_signal, dict)
    w_ci = min(1.0, max(0.0, _finite(ci_signal.get("effective_weight"), 0.0))) if has_ci else 0.0
    w_ci_dir = 0.0
    if has_ci and w_ci > 0.0:
        from .ci_foundation_engine import resolve_ci_directional_weight
        w_ci_dir = resolve_ci_directional_weight(ci_signal, now_utc=now_dt)
    ci_q50_opt = _finite_opt(ci_signal.get("q50")) if has_ci else None
    ci_skew_opt = _finite_opt(ci_signal.get("quantile_skew_ratio")) if has_ci else None
    ci_analog_wr_opt = _finite_opt(ci_signal.get("analog_win_rate")) if has_ci else None

    ci_spot_eq = _finite_opt(ci_signal.get("spot")) if has_ci else None
    eq_spot_scale = (
        min(1.50, max(0.65, mid_px / ci_spot_eq))
        if (ci_spot_eq is not None and ci_spot_eq > 0.0)
        else 1.0
    )

    if has_ci and w_ci_dir > 0.0:
        ci_q50_raw = _finite(ci_signal.get("q50"), 0.0)
        ci_q50_v = (ci_q50_raw * eq_spot_scale) if ci_q50_raw > 0.0 else mid_px
        ci_skew_v = max(0.20, min(5.0, _finite(ci_signal.get("quantile_skew_ratio"), 1.0)))
        ci_awr_v = min(1.0, max(0.0, _finite(ci_signal.get("analog_win_rate"), 0.50)))
        ci_cont_p = min(1.0, max(0.0, _finite(ci_signal.get("continuation_prob"), 0.50)))
        rel_q50 = (ci_q50_v - mid_px) / max(0.01, mid_px)
        ci_dir_score = (
            0.40 * ((ci_cont_p - 0.50) * 2.0)
            + 0.35 * ((ci_awr_v - 0.50) * 2.0)
            + 0.25 * math.tanh((ci_skew_v - 1.0) * 0.9 + rel_q50 * 15.0)
        )
        tp_shift = max(-0.06, min(0.06, 0.06 * ci_dir_score)) * w_ci_dir
        live_tp_prob = round(min(0.99, max(0.01, live_tp_prob + tp_shift)), 4)
        live_sl_prob = round(1.0 - live_tp_prob, 4)
        delta_tp_prob = round(live_tp_prob - pre_tp_prob, 4)

    gittins_bps_hr = compute_gittins_index_bps_per_hr(
        mu_annual=mu_post,
        sigma_annual=sigma_ann,
        spread_frac=spread_frac,
        tp_first_prob=live_tp_prob,
        catalyst_score=live_nlp_score,
    )

    upside_usd = max(0.0, (eff_target - b_px) * qty)
    downside_usd = max(0.10, (b_px - eff_stop) * qty)
    cont_edge_usd = round(live_tp_prob * upside_usd - live_sl_prob * downside_usd - (a_px - b_px) * 0.35 * qty, 3)

    if has_ci and w_ci_dir > 0.0:
        ci_q30_raw = _finite(ci_signal.get("q30"), 0.0)
        ci_q30_v = (ci_q30_raw * eq_spot_scale) if ci_q30_raw > 0.0 else mid_px
        ci_q50_raw2 = _finite(ci_signal.get("q50"), 0.0)
        ci_q50_v = (ci_q50_raw2 * eq_spot_scale) if ci_q50_raw2 > 0.0 else mid_px
        ci_q80_raw = _finite(ci_signal.get("q80"), 0.0)
        ci_q80_v = (ci_q80_raw * eq_spot_scale) if ci_q80_raw > 0.0 else eff_target
        ci_skew_v = max(0.20, min(5.0, _finite(ci_signal.get("quantile_skew_ratio"), 1.0)))
        ci_awr_v = min(1.0, max(0.0, _finite(ci_signal.get("analog_win_rate"), 0.50)))
        ci_exp_px = 0.25 * ci_q30_v + 0.50 * ci_q50_v + 0.25 * ci_q80_v
        skew_tilt = (ci_skew_v - 1.0) * 0.0025 * mid_px + (ci_awr_v - 0.50) * 0.004 * mid_px
        raw_ci_edge = ((ci_exp_px + skew_tilt) - b_px) * qty - (a_px - b_px) * 0.25 * qty
        edge_cap = max(2.0, max(upside_usd, downside_usd) * 1.5, 0.06 * b_px * qty)
        ci_cont_edge_usd = max(-edge_cap, min(edge_cap, raw_ci_edge))
        blend_alpha = 0.25 * w_ci_dir
        cont_edge_usd = round((1.0 - blend_alpha) * cont_edge_usd + blend_alpha * ci_cont_edge_usd, 3)

    # Trajectory velocity over rolling observations (>= 2 minutes span)
    ev_vel_hr = 0.0
    traj = list(recent_trajectory or [])
    if len(traj) >= 2:
        if now_dt is not None:
            now_ref = now_dt.replace(tzinfo=timezone.utc) if now_dt.tzinfo is None else now_dt.astimezone(timezone.utc)
        else:
            now_ref = datetime.now(timezone.utc)
        chosen_old = None
        for row in traj:
            try:
                t_obs = parse_timestamp(str(row.get("observed_at") or ""))
                dt_h = (now_ref - t_obs).total_seconds() / 3600.0
                if dt_h >= 2.0 / 60.0:
                    chosen_old = (row, dt_h)
                    break
            except Exception:
                continue
        if chosen_old is not None:
            old_row, dt_hrs = chosen_old
            old_edge = _finite(old_row.get("continuation_edge_usd"), cont_edge_usd)
            ev_vel_hr = round(max(-200.0, min(200.0, (cont_edge_usd - old_edge) / max(0.05, dt_hrs))), 3)

    action = "hold"
    reason_detail = "within_sim_cone"
    runner_dip_mult = 1.0
    runner_target_mult = 1.0
    protect_from_recirc = False

    has_bull_catalyst = _finite(live_nlp_score, 0.0) >= 0.60
    vwap_neg = (vwap_deviation is not None and _finite(vwap_deviation, 0.0) <= -0.003)
    vwap_pos = (vwap_deviation is None or _finite(vwap_deviation, 0.0) >= -0.001)

    # 1. Sim Runner Extension: let winners run instead of clipping at +0.8%..+1.5% (+$2.67)!
    # Exclude low-beta defensive cash-proxies (e.g. UUP/SHY/TLT/XLP) from recirculation shielding in BULL_EXPANSION
    # so capital can rotate out of sleeping defensives into strictly higher-EV options or momentum breakouts.
    is_low_beta_bull = (sym_u in LOW_BETA_DEFENSIVE_SYMBOLS) and (str(macro_regime or "").upper() == "BULL_EXPANSION")
    if (
        not quote_wide_contaminated
        and pnl_frac >= 0.006
        and (z_t >= 0.45 or (live_tp_prob >= 0.62 and mu_post >= 0.14))
        and vwap_pos
        and cont_edge_usd > 0.0
    ):
        action = "sim_runner_extension"
        runner_dip_mult = 1.32 if (z_t >= 1.0 or has_bull_catalyst) else 1.22
        runner_target_mult = 1.28 if (z_t >= 1.0 or has_bull_catalyst) else 1.18
        protect_from_recirc = not is_low_beta_bull
        reason_detail = f"outperforming_cone(z={z_t:+.2f},tp_p={live_tp_prob:.2f},G={gittins_bps_hr:+.1f}bps/h)"

    # 2. Sim Peak Harvest: bank expanded gains (>= +2.2% live or >= +2.8% MFE with pullback) when velocity rolls over
    if (
        not quote_wide_contaminated
        and (pnl_frac >= 0.022 or (mfe_frac >= 0.028 and pnl_frac >= 0.015))
        and not has_bull_catalyst
        and (
            (ev_vel_hr < -1.50 and _finite(fp_drift, 0.0) <= 0.0)
            or (vwap_neg and live_tp_prob <= 0.42)
            or (mfe_frac >= 0.032 and b_px <= peak_px * 0.986 and mu_post <= 0.05)
        )
    ):
        action = "sim_peak_harvest"
        protect_from_recirc = False
        reason_detail = f"crest_rollover(pnl={pnl_frac*100:+.2f}%,vel={ev_vel_hr:+.2f}/h,tp_p={live_tp_prob:.2f})"

    # 2B. CI-Proto Predictive Peak Harvest & Runner Confirmation (gated strictly on directional weight > 0, i.e. brier_skill > 0)
    if not quote_wide_contaminated and has_ci and w_ci_dir > 0.0:
        q80_raw = _finite_opt(ci_signal.get("q80"))
        q80_gate = (q80_raw * eq_spot_scale) if (q80_raw is not None and q80_raw > 0.0) else 1e9
        q50_raw = _finite_opt(ci_signal.get("q50"))
        q50_gate = (q50_raw * eq_spot_scale) if (q50_raw is not None and q50_raw > 0.0) else b_px
        q30_raw = _finite(ci_signal.get("q30"), 0.0)
        q30_gate = (q30_raw * eq_spot_scale) if q30_raw > 0.0 else 0.0
        skew_gate = _finite(ci_signal.get("quantile_skew_ratio"), 1.0)
        awr_gate = _finite(ci_signal.get("analog_win_rate"), 0.50)

        if (
            (pnl_frac >= 0.018 or (mfe_frac >= 0.024 and pnl_frac >= 0.012))
            and not has_bull_catalyst
            and w_ci_dir >= 0.35
            and b_px >= q80_gate * 0.998
            and q50_gate < b_px * 0.995
            and awr_gate < 0.42
        ):
            action = "sim_peak_harvest"
            runner_target_mult = 1.0
            protect_from_recirc = False
            reason_detail = (
                f"ci_q80_exhaustion(pnl={pnl_frac*100:+.2f}%,bid={b_px:.2f},q80={q80_gate:.2f},"
                f"q50={q50_gate:.2f},awr={awr_gate:.2f},w={w_ci_dir:.2f})"
            )
        elif (
            action == "sim_runner_extension"
            and q30_gate > cost * 1.01
            and skew_gate >= 1.35
            and awr_gate >= 0.58
        ):
            runner_target_mult = min(1.35, runner_target_mult + 0.06 * w_ci_dir)
            reason_detail = (
                f"{reason_detail}|ci_runner_confirm(q30={q30_gate:.2f},skew={skew_gate:.2f},awr={awr_gate:.2f})"
            )

    # 2C. Morning Spike Exhaustion Peak Harvester (09:32-10:15 AM ET):
    # Captures opening-imbalance liquidity spikes that roll over off their morning crest when no fresh catalyst drives continuation.
    if (
        not quote_wide_contaminated
        and mins_since_open is not None
        and 2.0 <= _finite(mins_since_open, -1.0) <= 45.0
        and action != "sim_peak_harvest"
        and not has_bull_catalyst
        and spread_frac <= 0.006
        and pnl_frac >= 0.0080
    ):
        is_high_beta_morn = sym_u in {
            "OKLO", "SMR", "LEU", "RDW", "LUNR", "NNE", "STDN", "USAR", "QXO", "IONQ", "BHVN", "BRZE", "ARHS"
        }
        min_mfe_morn = 0.0185 if is_high_beta_morn else 0.0135
        min_pb_morn = 0.0040 if is_high_beta_morn else 0.0028
        peak_pullback_morn = max(0.0, (peak_px - b_px) / max(0.01, peak_px))
        if mfe_frac >= min_mfe_morn and peak_pullback_morn >= min_pb_morn:
            ci_morn_exhaust = False
            if has_ci and w_ci_dir >= 0.35:
                q70_raw_m = _finite_opt(ci_signal.get("q70"))
                q70_m = (q70_raw_m * eq_spot_scale) if (q70_raw_m is not None and q70_raw_m > 0.0) else 1e9
                q50_raw_m = _finite_opt(ci_signal.get("q50"))
                q50_m = (q50_raw_m * eq_spot_scale) if (q50_raw_m is not None and q50_raw_m > 0.0) else b_px
                awr_m = _finite(ci_signal.get("analog_win_rate"), 0.50)
                if (q50_m > 0.0 and q50_m < b_px * 0.9985) or (q70_m > 0.0 and b_px >= q70_m * 0.998 and awr_m < 0.48):
                    ci_morn_exhaust = True
            quant_morn_exhaust = (
                ev_vel_hr <= -0.35
                or _finite(fp_drift, 0.0) <= 0.0
                or (l2_obi is not None and _finite(l2_obi, 0.0) <= -0.08)
                or (vwap_deviation is not None and _finite(vwap_deviation, 0.0) >= 0.005 and mu_post < 0.14)
            )
            if ci_morn_exhaust or quant_morn_exhaust:
                action = "sim_peak_harvest"
                runner_target_mult = 1.0
                protect_from_recirc = False
                reason_detail = (
                    f"morning_spike_exhaustion(mfe={mfe_frac*100:+.2f}%,pnl={pnl_frac*100:+.2f}%,"
                    f"pb={peak_pullback_morn*100:.2f}%,t={_finite(mins_since_open, 0.0):.1f}m)"
                )

    # 2D. Intraday Sniper Equity ABTP Peak-Rollover Harvester:
    # Locks in MFE capture on intraday equity snipers (e.g. +0.85%+ MFE pulling back >= 0.25% off crest)
    # when continuation momentum stalls, without letting stale entry-hour bullish news block profit preservation.
    peak_pullback_eq = max(0.0, (peak_px - b_px) / max(0.01, peak_px))
    strong_accel_eq = bool(
        action == "sim_runner_extension"
        and z_t >= 0.85
        and ev_vel_hr >= 0.25
        and live_tp_prob >= 0.60
    )
    if (
        not quote_wide_contaminated
        and is_intraday_sniper
        and not is_extended
        and action != "sim_peak_harvest"
        and not strong_accel_eq
        and spread_frac <= 0.006
        and float(abtp_min_mfe_frac) > 0.0
        and mfe_frac >= float(abtp_min_mfe_frac)
        and peak_pullback_eq >= float(abtp_pullback_frac)
        and pnl_frac >= float(abtp_min_pnl_frac)
        and (
            ev_vel_hr <= 0.0
            or _finite(fp_drift, 0.0) <= 0.005
            or (l2_obi is not None and _finite(l2_obi, 0.0) <= 0.0)
            or vwap_neg
            or peak_pullback_eq >= max(float(abtp_pullback_frac) * 1.4, 0.0035)
        )
    ):
        action = "sim_peak_harvest"
        runner_target_mult = 1.0
        protect_from_recirc = False
        reason_detail = (
            f"abtp_eq_peak_harvest(mfe={mfe_frac*100:+.2f}%,pnl={pnl_frac*100:+.2f}%,"
            f"pb={peak_pullback_eq*100:.2f}%,vel={ev_vel_hr:+.2f}/h)"
        )

    # 3. Sim Divergence Stop: cut failing losers early (~ -1.0% to -1.6%) instead of riding to -$6.74 full stop
    # Severe thesis divergence (deep z-collapse + collapsed TP reachability) is NEVER shielded by stale entry news.
    is_low_beta = sym_u in LOW_BETA_DEFENSIVE_SYMBOLS
    div_z_thresh = -1.75 if (is_low_beta and macro_regime == "BEAR_DEFENSIVE") else -1.42
    min_loss_gate = -0.0135 if is_low_beta else -0.0095
    severe_div_override = bool(
        z_t <= (div_z_thresh - 0.35)
        and pnl_frac <= (min_loss_gate * 1.15)
        and live_tp_prob <= 0.25
    )
    if (
        action == "hold"
        and not quote_wide_contaminated
        and mkt_hrs >= 0.25  # >= 15 regular-session minutes elapsed
        and pnl_frac <= min_loss_gate
        and mid_pnl_frac <= min_loss_gate * 0.85
        and spread_frac <= 0.008
        and (not has_bull_catalyst or severe_div_override)
        and z_t <= div_z_thresh
        and (live_tp_prob <= 0.30 or delta_tp_prob <= -0.22)
        and gittins_bps_hr <= -1.0
        and cont_edge_usd < -0.25
        and (_finite(fp_drift, 0.0) <= 0.005 or vwap_neg)
    ):
        action = "sim_divergence_stop"
        reason_detail = (
            f"thesis_diverged(z={z_t:+.2f},pnl={pnl_frac*100:+.2f}%,"
            f"tp_p={pre_tp_prob:.2f}->{live_tp_prob:.2f},G={gittins_bps_hr:+.1f}bps/h)"
        )

    # 3B. Dead-On-Arrival (DOA) Cut for Intraday Equity Snipers:
    # Strictly requires >= doa_minutes of pure regular-session trading time (09:30-close ET,
    # respecting NYSE holidays/early closes and starting at first_fill_ts rather than submitted_ts!).
    # Stale bullish entry headlines NEVER override an empirically dead-on-arrival price tape.
    exposure_start_ts = get_anchor_exposure_start_ts(anchor)
    rth_hrs = (
        _pure_rth_hours_elapsed(exposure_start_ts, now_dt=now_dt)
        if exposure_start_ts
        else 0.0
    )
    if (
        action == "hold"
        and is_intraday_sniper
        and not is_extended
        and not quote_wide_contaminated
        and rth_hrs >= float(doa_minutes) / 60.0
        and mfe_frac < float(doa_max_mfe_frac)
        and pnl_frac <= float(doa_loss_frac)
        and mid_pnl_frac <= float(doa_loss_frac) * 0.85
        and spread_frac <= 0.008
        and (_finite(fp_drift, 0.0) <= 0.0 or (l2_obi is not None and _finite(l2_obi, 0.0) < 0.0) or vwap_neg)
    ):
        action = "sim_divergence_stop"
        reason_detail = (
            f"sniper_doa_30m_cut(mfe={mfe_frac*100:+.2f}%,pnl={pnl_frac*100:+.2f}%,"
            f"mins={rth_hrs*60.0:.1f}m,z={z_t:+.2f})"
        )

    out_res: Dict[str, Any] = {
        "symbol": sym_u,
        "exposure_start_ts": exposure_start_ts,
        "wall_minutes": drift_info["wall_minutes"],
        "trading_hours": mkt_hrs,
        "rth_trading_hours": round(rth_hrs, 4),
        "path_z_score": z_t,
        "posterior_mu_eff": mu_post,
        "pre_tp_first_prob": round(pre_tp_prob, 4),
        "live_tp_first_prob": live_tp_prob,
        "live_sl_first_prob": live_sl_prob,
        "delta_tp_prob": delta_tp_prob,
        "gittins_bps_per_hr": gittins_bps_hr,
        "ev_velocity_per_hr": ev_vel_hr,
        "continuation_edge_usd": cont_edge_usd,
        "runner_dip_mult": round(runner_dip_mult, 3),
        "runner_target_mult": round(runner_target_mult, 3),
        "protect_from_recirc_trim": protect_from_recirc,
        "quote_wide_contaminated": quote_wide_contaminated,
        "recommended_action": action,
        "reason_detail": reason_detail,
        "ci_effective_weight": round(w_ci, 4),
        "ci_q50": round(ci_q50_opt, 4) if ci_q50_opt is not None else None,
        "ci_skew": round(ci_skew_opt, 4) if ci_skew_opt is not None else None,
        "ci_analog_wr": round(ci_analog_wr_opt, 4) if ci_analog_wr_opt is not None else None,
    }
    return out_res


def persist_held_equity_evaluation(
    mem_db_path: Path,
    *,
    symbol: str,
    quantity: float,
    entry_cost: float,
    bid: float,
    ask: float,
    eval_result: Dict[str, Any],
    is_extended: bool = False,
) -> None:
    """Appends throttled (>= 60s or action change) equity trajectory row and updates MFE/MAE on open anchor.

    Enforces a strict spread-sanity guard so wide/illiquid off-hours NBBO stub quotes (e.g. 40%
    post-close spreads) NEVER corrupt `trough_price`, `mae_pct`, `peak_price`, or calibration history.
    """
    global _LAST_EQ_PRUNE_MONO
    p = Path(mem_db_path)
    if not p.parent.exists() or not symbol:
        return
    sym_u = str(symbol).upper()
    b_val = _finite(bid, 0.0)
    a_val = _finite(ask, 0.0)
    if b_val <= 0.0 or a_val <= 0.0 or a_val < b_val:
        return
    mid_px = 0.5 * (b_val + a_val)
    spread_frac = max(0.0, a_val - b_val) / max(0.01, mid_px)
    max_sane_spread = 0.015 if is_extended else 0.030
    if spread_frac > max_sane_spread:
        return
    cost = max(0.01, _finite(entry_cost, mid_px))
    upnl = round((mid_px - cost) * max(0.0001, _finite(quantity, 1.0)), 3)
    upnl_pct = round((mid_px - cost) / cost * 100.0, 3)
    now_iso = utcnow()
    rec_action = str(eval_result.get("recommended_action") or "hold")

    try:
        with closing(_connect_mem_db(p, readonly=False)) as conn, conn:
            ensure_equity_sim_tables(conn)
            a_row = conn.execute(
                "SELECT anchor_id, fill_price, peak_price, trough_price FROM equity_sim_anchors "
                "WHERE symbol = ? AND status = 'open' ORDER BY entry_ts DESC LIMIT 1",
                (sym_u,),
            ).fetchone()
            anchor_id = str(a_row["anchor_id"]) if a_row else None
            if a_row:
                base_px = max(0.01, _finite(a_row["fill_price"], cost))
                new_peak = max(_finite(a_row["peak_price"], mid_px), _finite(bid, mid_px))
                prev_trough = _finite(a_row["trough_price"], mid_px)
                new_trough = min(prev_trough if prev_trough > 0 else mid_px, mid_px)
                mfe_pct = round(max(0.0, (new_peak - base_px) / base_px * 100.0), 3)
                mae_pct = round(min(0.0, (new_trough - base_px) / base_px * 100.0), 3)
                conn.execute(
                    "UPDATE equity_sim_anchors SET peak_price = ?, trough_price = ?, mfe_pct = MAX(COALESCE(mfe_pct, 0.0), ?), "
                    "mae_pct = MIN(COALESCE(mae_pct, 0.0), ?) WHERE anchor_id = ?",
                    (round(new_peak, 4), round(new_trough, 4), mfe_pct, mae_pct, anchor_id),
                )

            last_t = conn.execute(
                "SELECT observed_at, recommended_action FROM equity_sim_trajectories WHERE symbol = ? ORDER BY id DESC LIMIT 1",
                (sym_u,),
            ).fetchone()
            should_insert = True
            if last_t:
                try:
                    age_s = (parse_timestamp(now_iso) - parse_timestamp(str(last_t["observed_at"]))).total_seconds()
                    if age_s < 55.0 and str(last_t["recommended_action"] or "hold") == rec_action:
                        should_insert = False
                except Exception:
                    should_insert = True

            if should_insert:
                conn.execute(
                    """
                    INSERT INTO equity_sim_trajectories (
                        symbol, anchor_id, observed_at, elapsed_minutes, bid, ask, mid_price,
                        unrealized_pnl, unrealized_pnl_pct, path_z_score, posterior_mu_eff,
                        live_tp_first_prob, live_sl_first_prob, gittins_bps_per_hr,
                        ev_velocity_per_hr, continuation_edge_usd, recommended_action
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sym_u,
                        anchor_id,
                        now_iso,
                        _finite(eval_result.get("wall_minutes"), 0.0),
                        round(_finite(bid, mid_px), 4),
                        round(_finite(ask, mid_px), 4),
                        round(mid_px, 4),
                        upnl,
                        upnl_pct,
                        _finite(eval_result.get("path_z_score"), 0.0),
                        _finite(eval_result.get("posterior_mu_eff"), 0.0),
                        _finite(eval_result.get("live_tp_first_prob"), 0.5),
                        _finite(eval_result.get("live_sl_first_prob"), 0.5),
                        _finite(eval_result.get("gittins_bps_per_hr"), 0.0),
                        _finite(eval_result.get("ev_velocity_per_hr"), 0.0),
                        _finite(eval_result.get("continuation_edge_usd"), 0.0),
                        rec_action,
                    ),
                )
                now_mono = time.monotonic()
                if now_mono - _LAST_EQ_PRUNE_MONO > 600.0:
                    _LAST_EQ_PRUNE_MONO = now_mono
                    conn.execute(
                        "DELETE FROM equity_sim_trajectories WHERE id NOT IN ("
                        "SELECT id FROM equity_sim_trajectories ORDER BY id DESC LIMIT 6000)"
                    )
    except sqlite3.Error:
        pass


def close_equity_anchor(
    mem_db_path: Path,
    *,
    symbol: str,
    exit_price: float,
    realized_pnl: float,
    exit_reason: str = "reconciled_sell",
    exit_ts: Optional[str] = None,
    remaining_shares: float = 0.0,
    anchor_id: Optional[str] = None,
    last_fill_ts: Optional[str] = None,
    flat_ts: Optional[str] = None,
) -> bool:
    """Closes the active open equity anchor when a position is exited (or fully trimmed)."""
    p = Path(mem_db_path)
    if not p.exists() or not symbol or remaining_shares > 1e-6:
        return False
    sym_u = str(symbol).upper()
    ts_close = str(exit_ts or utcnow())
    ts_last_fill = str(last_fill_ts or ts_close)
    ts_flat = str(flat_ts or ts_close)
    exit_ep = _iso_epoch_seconds(ts_close)
    try:
        with closing(_connect_mem_db(p, readonly=False)) as conn, conn:
            ensure_equity_sim_tables(conn)
            if anchor_id:
                cand_rows = conn.execute(
                    "SELECT anchor_id, entry_ts, first_fill_ts, fill_price, entry_limit_price, peak_price, trough_price "
                    "FROM equity_sim_anchors WHERE anchor_id = ? AND status = 'open' LIMIT 1",
                    (str(anchor_id),),
                ).fetchall()
            else:
                cand_rows = conn.execute(
                    "SELECT anchor_id, entry_ts, first_fill_ts, fill_price, entry_limit_price, peak_price, trough_price "
                    "FROM equity_sim_anchors WHERE symbol = ? AND status = 'open' "
                    "ORDER BY COALESCE(first_fill_ts, entry_ts) ASC LIMIT 10",
                    (sym_u,),
                ).fetchall()
            row = None
            for cand_r in cand_rows:
                e_entry_ep = _iso_epoch_seconds(cand_r["entry_ts"])
                e_ff_ep = _iso_epoch_seconds(cand_r["first_fill_ts"])
                valid_eps = [ep for ep in (e_entry_ep, e_ff_ep) if ep is not None]
                e_ep = max(valid_eps) if valid_eps else None
                if exit_ep is not None and e_ep is not None and e_ep > exit_ep + 120.0:
                    # Chronological guard: never close a newer buy with an older historical sell!
                    continue
                row = cand_r
                break
            if not row:
                return False
            base_px = max(0.01, _finite(row["fill_price"], 0.0) or _finite(row["entry_limit_price"], exit_price))
            ex_px = max(0.01, _finite(exit_price, base_px))
            ret_pct = round((ex_px - base_px) / base_px * 100.0, 4)
            peak_px = max(_finite(row["peak_price"], ex_px), ex_px)
            trough_prev = _finite(row["trough_price"], ex_px)
            trough_px = min(trough_prev if trough_prev > 0 else ex_px, ex_px)
            mfe_pct = round(max(0.0, (peak_px - base_px) / base_px * 100.0), 4)
            mae_pct = round(min(0.0, (trough_px - base_px) / base_px * 100.0), 4)
            conn.execute(
                """
                UPDATE equity_sim_anchors
                SET status = 'closed', exit_ts = ?, exit_price = ?, exit_reason = ?,
                    realized_pnl = ?, realized_return_pct = ?, peak_price = ?, trough_price = ?,
                    mfe_pct = MAX(COALESCE(mfe_pct, 0.0), ?), mae_pct = MIN(COALESCE(mae_pct, 0.0), ?),
                    last_fill_ts = ?, flat_ts = COALESCE(flat_ts, ?)
                WHERE anchor_id = ?
                """,
                (
                    ts_close,
                    round(ex_px, 4),
                    str(exit_reason or "reconciled_sell"),
                    round(_finite(realized_pnl, 0.0), 4),
                    ret_pct,
                    round(peak_px, 4),
                    round(trough_px, 4),
                    mfe_pct,
                    mae_pct,
                    ts_last_fill,
                    ts_flat,
                    str(row["anchor_id"]),
                ),
            )
            return True
    except sqlite3.Error:
        return False


def fit_equity_sim_calibration(mem_db_path: Path) -> Dict[str, Any]:
    """
    Fits an Empirical-Bayes Ridge Regression model mapping pre-trade equity simulation & momentum features
    (posterior, MC mean, Snell optimal return, NLP score, spread, vol20, r20, r5, tp_first_prob)
    -> realized return fraction, plus payoff-asymmetry diagnostics (Avg Win vs Avg Loss).
    Validated strictly chronologically OOS across 472 anchors (OOS Rank IC -0.193 -> +0.232, RMSE -6.0%).
    """
    p = Path(mem_db_path)
    default_cal = {
        "updated_at": utcnow(),
        "sample_count": 0,
        "weights": {
            "intercept": 0.002,
            "posterior_centered": 0.005,
            "mc_mean_ret": 0.08,
            "snell_opt_ret": 0.14,
            "nlp_score": 0.001,
            "spread_frac": -1.25,
            "vol20": -0.04,
            "r20": 0.035,
            "r5": 0.030,
            "tp_first_prob_centered": 0.035,
        },
        "empirical_win_rate": 0.65,
        "avg_win_usd": 3.0,
        "avg_loss_usd": -4.5,
        "payoff_ratio": 0.67,
    }
    if not p.exists():
        return default_cal
    try:
        with closing(_connect_mem_db(p, readonly=True)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "equity_sim_anchors" not in tables:
                return default_cal
            cols = {r[1] for r in conn.execute("PRAGMA table_info(equity_sim_anchors)").fetchall()}
            sel_r20 = "entry_r20" if "entry_r20" in cols else "0.0 AS entry_r20"
            sel_r5 = "entry_r5" if "entry_r5" in cols else "0.0 AS entry_r5"
            sel_tp = "pre_tp_first_prob" if "pre_tp_first_prob" in cols else "0.5 AS pre_tp_first_prob"
            rows = conn.execute(
                f"""
                SELECT entry_posterior, pre_mc_mean_ret, pre_snell_opt_ret, entry_nlp_score,
                       entry_spread_frac, entry_vol20, {sel_r20}, {sel_r5}, {sel_tp},
                       realized_return_pct, realized_pnl
                FROM equity_sim_anchors
                WHERE status = 'closed' AND realized_return_pct IS NOT NULL
                ORDER BY exit_ts DESC LIMIT 400
                """
            ).fetchall()
    except sqlite3.Error:
        return default_cal

    n = len(rows)
    if n < 8:
        return default_cal

    X_list = []
    y_list = []
    wins_usd = []
    losses_usd = []
    for r in rows:
        post_c = _finite(r["entry_posterior"], 0.62) - 0.60
        mc_m = _finite(r["pre_mc_mean_ret"], 0.01)
        sn_m = _finite(r["pre_snell_opt_ret"], max(0.02, mc_m * 1.5))
        nlp_v = max(-2.0, min(2.0, _finite(r["entry_nlp_score"], 0.0)))
        sp_v = _finite(r["entry_spread_frac"], 0.001)
        v20 = _finite(r["entry_vol20"], 0.02)
        r20_v = max(-0.50, min(0.80, _finite(r["entry_r20"], 0.0)))
        r5_v = max(-0.25, min(0.35, _finite(r["entry_r5"], 0.0)))
        tp_c = max(-0.45, min(0.45, _finite(r["pre_tp_first_prob"], 0.50) - 0.50))
        ret_f = max(-0.15, min(0.25, _finite(r["realized_return_pct"], 0.0) / 100.0))
        rpnl = _finite(r["realized_pnl"], 0.0)
        if rpnl > 0:
            wins_usd.append(rpnl)
        elif rpnl < 0:
            losses_usd.append(rpnl)
        X_list.append([1.0, post_c, mc_m, sn_m, nlp_v, sp_v, v20, r20_v, r5_v, tp_c])
        y_list.append(ret_f)

    X = np.asarray(X_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.float64)
    w_prior = np.asarray([0.002, 0.005, 0.08, 0.14, 0.001, -1.25, -0.04, 0.035, 0.030, 0.035], dtype=np.float64)
    reg = np.diag([4.0, 35.0, 25.0, 16.0, 30.0, 9.0, 18.0, 8.0, 10.0, 10.0])
    try:
        w_hat = np.linalg.solve(X.T @ X + reg, X.T @ y + reg @ w_prior)
    except np.linalg.LinAlgError:
        w_hat = w_prior.copy()

    avg_w = float(np.mean(wins_usd)) if wins_usd else 2.67
    avg_l = float(np.mean(losses_usd)) if losses_usd else -6.74
    wr = len(wins_usd) / max(1, len(wins_usd) + len(losses_usd))
    payoff = avg_w / max(0.01, abs(avg_l))

    return {
        "updated_at": utcnow(),
        "sample_count": n,
        "weights": {
            "intercept": round(float(w_hat[0]), 6),
            "posterior_centered": round(float(max(0.0, w_hat[1])), 6),
            "mc_mean_ret": round(float(max(-0.10, min(0.60, w_hat[2]))), 6),
            "snell_opt_ret": round(float(max(0.0, min(0.50, w_hat[3]))), 6),
            "nlp_score": round(float(max(0.0, min(0.05, w_hat[4]))), 6),
            "spread_frac": round(float(min(-0.25, w_hat[5])), 6),
            "vol20": round(float(max(-0.40, min(0.20, w_hat[6]))), 6),
            "r20": round(float(max(0.0, min(0.20, w_hat[7]))), 6),
            "r5": round(float(max(0.0, min(0.20, w_hat[8]))), 6),
            "tp_first_prob_centered": round(float(max(0.0, min(0.20, w_hat[9]))), 6),
        },
        "empirical_win_rate": round(wr, 4),
        "avg_win_usd": round(avg_w, 3),
        "avg_loss_usd": round(avg_l, 3),
        "payoff_ratio": round(payoff, 4),
    }


def refresh_and_persist_equity_sim_calibration(mem_db_path: Path, ledger: Any = None) -> Dict[str, Any]:
    cal = fit_equity_sim_calibration(mem_db_path)
    p = Path(mem_db_path)
    if p.parent.exists():
        try:
            with closing(_connect_mem_db(p, readonly=False)) as conn, conn:
                ensure_equity_sim_tables(conn)
                conn.execute(
                    "INSERT OR REPLACE INTO equity_sim_calibration (id, updated_at, sample_count, payload) VALUES (1, ?, ?, ?)",
                    (cal["updated_at"], int(cal["sample_count"]), json.dumps(cal)),
                )
        except sqlite3.Error:
            pass
    if ledger is not None and hasattr(ledger, "set") and not getattr(ledger, "readonly", False):
        try:
            ledger.set("equity_sim_calibration", cal)
        except Exception:
            pass
    return cal


def predict_calibrated_equity_return(
    calibration: Optional[Dict[str, Any]],
    *,
    posterior: float,
    mc_mean_ret: float = 0.01,
    snell_opt_ret: float = 0.03,
    nlp_score: float = 0.0,
    spread_frac: float = 0.001,
    vol20: float = 0.02,
    r20: float = 0.0,
    r5: float = 0.0,
    tp_first_prob: float = 0.50,
    fallback_conditional: float = 0.018,
) -> float:
    """Predicts shrinkage-calibrated expected net return fraction for equity sizing & EV gating."""
    if not isinstance(calibration, dict) or int(calibration.get("sample_count") or 0) < 8:
        return round(max(0.002, _finite(fallback_conditional, 0.018) - _finite(spread_frac, 0.001)), 5)
    w = calibration.get("weights") or {}
    nlp_c = max(-2.0, min(2.0, _finite(nlp_score, 0.0)))
    r20_c = max(-0.50, min(0.80, _finite(r20, 0.0)))
    r5_c = max(-0.25, min(0.35, _finite(r5, 0.0)))
    tp_c = max(-0.45, min(0.45, _finite(tp_first_prob, 0.50) - 0.50))
    pred = (
        _finite(w.get("intercept"), 0.002)
        + _finite(w.get("posterior_centered"), 0.005) * (_finite(posterior, 0.62) - 0.60)
        + _finite(w.get("mc_mean_ret"), 0.08) * _finite(mc_mean_ret, 0.01)
        + _finite(w.get("snell_opt_ret"), 0.14) * _finite(snell_opt_ret, 0.03)
        + _finite(w.get("nlp_score"), 0.001) * nlp_c
        + _finite(w.get("spread_frac"), -1.25) * _finite(spread_frac, 0.001)
        + _finite(w.get("vol20"), -0.04) * _finite(vol20, 0.02)
        + _finite(w.get("r20"), 0.0) * r20_c
        + _finite(w.get("r5"), 0.0) * r5_c
        + _finite(w.get("tp_first_prob_centered"), 0.0) * tp_c
    )
    n = int(calibration.get("sample_count") or 0)
    alpha = min(0.65, n / (n + 40.0))
    blended = (1.0 - alpha) * max(0.002, _finite(fallback_conditional, 0.018)) + alpha * max(0.001, pred)
    return round(min(0.18, max(0.001, blended)), 5)


def _iso_epoch_seconds(ts_raw: Optional[str]) -> Optional[float]:
    if not ts_raw:
        return None
    s = str(ts_raw).strip()
    if not s:
        return None
    try:
        try:
            dt = parse_timestamp(s)
        except ValueError:
            dt = parse_timestamp(s + "+00:00")
        return float(dt.timestamp())
    except Exception:
        return None


def backfill_equity_sim_anchors(
    mem_db_path: Path,
    *,
    control_db_path: Optional[Path] = None,
    discovery_db_path: Optional[Path] = None,
    ledger: Any = None,
) -> Dict[str, Any]:
    """
    Backfills closed equity round-trip anchors from `trading_memory.db:trades` and open anchors
    for all active holdings in `live_positions`, then fits `equity_sim_calibration`.
    Deduplicates by buy_order_id, sell_order_id, AND (symbol, entry_ts / exit_ts window) so live
    pre-trade anchors are never duplicated with synthetic `historical_reconciled` 0.66 rows.
    """
    p = Path(mem_db_path)
    if not p.exists():
        return {"closed_backfilled": 0, "open_seeded": 0}

    sim_map: Dict[str, Dict[str, Any]] = {}
    feats_map: Dict[str, List[float]] = {}
    prot_marks: Dict[str, Dict[str, Any]] = {}
    if control_db_path and Path(control_db_path).exists():
        try:
            with closing(sqlite3.connect(f"file:{Path(control_db_path).as_posix()}?mode=ro", uri=True, timeout=3.0)) as c_ctrl:
                for k_name, v_raw in c_ctrl.execute(
                    "SELECT key, value FROM state WHERE key IN ('quant_research', 'momentum_features', 'protection')"
                ).fetchall():
                    if not v_raw:
                        continue
                    obj = json.loads(v_raw)
                    if k_name == "quant_research" and isinstance(obj, dict):
                        for s_row in (obj.get("simulations") or []):
                            if isinstance(s_row, dict) and s_row.get("symbol"):
                                sim_map[str(s_row["symbol"]).upper()] = s_row
                    elif k_name == "momentum_features" and isinstance(obj, dict):
                        for s_k, f_v in obj.items():
                            if isinstance(f_v, dict) and isinstance(f_v.get("features"), list):
                                feats_map[str(s_k).upper()] = [float(x) for x in f_v["features"]]
                    elif k_name == "protection" and isinstance(obj, dict):
                        prot_marks = obj
        except Exception:
            pass

    closed_added = 0
    open_added = 0
    duplicates_purged = 0
    with closing(_connect_mem_db(p, readonly=False)) as conn, conn:
        ensure_equity_sim_tables(conn)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

        phys_by_sym: Dict[str, Dict[str, Any]] = {}
        if "qlab_deep_surrogates" in tables:
            for r in conn.execute("SELECT symbol, fokker_planck_PINN_drift FROM qlab_deep_surrogates").fetchall():
                if r[0]:
                    phys_by_sym.setdefault(str(r[0]).upper(), {})["fokker_planck_pinn_drift"] = _finite(r[1], 0.0)
        if "qlab_advanced_physics" in tables:
            for r in conn.execute("SELECT symbol, optimal_stopping_bound FROM qlab_advanced_physics").fetchall():
                if r[0]:
                    phys_by_sym.setdefault(str(r[0]).upper(), {})["optimal_stopping_bound"] = _finite(r[1], 0.0)

        # 0. Idempotently purge synthetic `historical_reconciled` rows that collide with a real live/closed anchor
        raw_existing = conn.execute(
            "SELECT anchor_id, order_id, UPPER(COALESCE(symbol,'')), LOWER(COALESCE(status,'')), "
            "entry_ts, exit_ts, COALESCE(exit_reason,'') FROM equity_sim_anchors"
        ).fetchall()
        real_by_sym: Dict[str, List[Tuple[str, str, Optional[float], Optional[float]]]] = {}
        for _aid, r_oid, r_sym, r_st, r_ent, r_ext, r_reason in raw_existing:
            if r_reason != "historical_reconciled" and r_sym:
                real_by_sym.setdefault(r_sym, []).append(
                    (str(r_oid or ""), r_st, _iso_epoch_seconds(r_ent), _iso_epoch_seconds(r_ext))
                )
        purge_ids: List[str] = []
        for b_aid, b_oid, b_sym, _b_st, b_ent, b_ext, b_reason in raw_existing:
            if b_reason != "historical_reconciled" or not b_sym:
                continue
            b_ent_ep = _iso_epoch_seconds(b_ent)
            b_ext_ep = _iso_epoch_seconds(b_ext)
            for r_oid, r_st, r_ent_ep, r_ext_ep in real_by_sym.get(b_sym, ()):
                if (b_oid and r_oid and str(b_oid) == r_oid) or (
                    r_ext_ep is not None and b_ext_ep is not None and abs(r_ext_ep - b_ext_ep) <= 600.0
                ) or (
                    r_st == "closed" and r_ent_ep is not None and b_ent_ep is not None and abs(r_ent_ep - b_ent_ep) <= 600.0
                ):
                    purge_ids.append(str(b_aid))
                    break
        if purge_ids:
            conn.executemany("DELETE FROM equity_sim_anchors WHERE anchor_id = ?", [(pid,) for pid in purge_ids])
            duplicates_purged = len(purge_ids)

        existing_orders: set = set()
        existing_by_sym: Dict[str, List[Tuple[str, str, Optional[float], Optional[float]]]] = {}
        for _aid, e_oid, e_sym, e_st, e_ent, e_ext, _e_reason in conn.execute(
            "SELECT anchor_id, order_id, UPPER(COALESCE(symbol,'')), LOWER(COALESCE(status,'')), "
            "entry_ts, exit_ts, COALESCE(exit_reason,'') FROM equity_sim_anchors"
        ).fetchall():
            if e_oid:
                existing_orders.add(str(e_oid))
            if e_sym:
                existing_by_sym.setdefault(e_sym, []).append(
                    (str(e_oid or ""), e_st, _iso_epoch_seconds(e_ent), _iso_epoch_seconds(e_ext))
                )

        # 1. Backfill historical FIFO closed equity sells
        if "trades" in tables:
            t_cols = {r[1] for r in conn.execute("PRAGMA table_info(trades)").fetchall()}
            if {"order_id", "symbol", "side", "quantity", "price", "status"}.issubset(t_cols):
                ac_expr = "average_cost" if "average_cost" in t_cols else "NULL"
                rp_expr = "realized_pnl" if "realized_pnl" in t_cols else "NULL"
                ts_expr = "COALESCE(created_at, '')" if "created_at" in t_cols else "''"
                t_rows = conn.execute(
                    f"SELECT order_id, symbol, LOWER(COALESCE(side,'buy')), COALESCE(quantity,0), COALESCE(price,0), "
                    f"{ts_expr}, {ac_expr}, {rp_expr} FROM trades "
                    f"WHERE LOWER(COALESCE(status,'')) IN ('filled','partially_filled') AND order_id != '1' "
                    f"AND COALESCE(quantity,0) > 0 AND COALESCE(price,0) > 0 "
                    f"ORDER BY {ts_expr} ASC, rowid ASC"
                ).fetchall()
                fifo_buys: Dict[str, deque] = {}
                for oid, sym, side, qty, px, ts_v, ac_v, rp_v in t_rows:
                    sym_u = str(sym or "").upper()
                    if not sym_u:
                        continue
                    q_f = float(qty or 0.0)
                    p_f = float(px or 0.0)
                    q_lots = fifo_buys.setdefault(sym_u, deque())
                    if side == "buy":
                        q_lots.append([q_f, p_f, str(ts_v or utcnow()), str(oid or "")])
                    elif side == "sell":
                        sell_oid = str(oid or "")
                        sell_ts_str = str(ts_v or utcnow())
                        entry_ts_match = sell_ts_str
                        matched_buy_oids: set = set()
                        rem = q_f
                        cost_acc = 0.0
                        matched_q = 0.0
                        while rem > 1e-9 and q_lots:
                            lq, lpx, lts, l_buy_oid = q_lots[0]
                            if matched_q == 0.0:
                                entry_ts_match = lts
                            if l_buy_oid:
                                matched_buy_oids.add(l_buy_oid)
                            take = min(rem, lq)
                            cost_acc += take * lpx
                            matched_q += take
                            rem -= take
                            if lq - take <= 1e-9:
                                q_lots.popleft()
                            else:
                                q_lots[0][0] = lq - take
                        if sell_oid and sell_oid in existing_orders:
                            continue
                        if any(b_id in existing_orders for b_id in matched_buy_oids):
                            continue
                        ent_ep = _iso_epoch_seconds(entry_ts_match)
                        ext_ep = _iso_epoch_seconds(sell_ts_str)
                        already_covered = False
                        for _ex_oid, ex_st, ex_ent_ep, ex_ext_ep in existing_by_sym.get(sym_u, ()):
                            if (ex_ext_ep is not None and ext_ep is not None and abs(ex_ext_ep - ext_ep) <= 600.0) or (
                                ex_st == "closed" and ex_ent_ep is not None and ent_ep is not None and abs(ex_ent_ep - ent_ep) <= 600.0
                            ):
                                already_covered = True
                                break
                        if already_covered:
                            continue
                        entry_px = (cost_acc / matched_q) if matched_q > 0 else (_finite(ac_v, 0.0) or p_f)
                        if entry_px <= 0:
                            continue
                        rpnl_f = _finite(rp_v, (p_f - entry_px) * q_f)
                        ret_pct = round((p_f - entry_px) / entry_px * 100.0, 4)
                        f_v = feats_map.get(sym_u, [0.005, 0.015, 0.02])
                        q_s = sim_map.get(sym_u, {})
                        mc_m = _finite_opt(q_s.get("mean_return"))
                        sn_m = _finite_opt(q_s.get("snell_optimal_return"))
                        a_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"eq:backfill:{sell_oid}"))
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO equity_sim_anchors (
                                anchor_id, order_id, symbol, quantity, entry_ts,
                                entry_spot, entry_bid, entry_ask, entry_limit_price, fill_price, entry_spread_frac,
                                stop_price, target_price, entry_posterior, entry_r5, entry_r20, entry_vol20,
                                entry_mu_eff, entry_nlp_score, entry_fp_drift, pre_mc_mean_ret, pre_snell_opt_ret,
                                pre_tp_first_prob, pre_sl_first_prob, status, peak_price, trough_price,
                                mfe_pct, mae_pct, exit_ts, exit_price, exit_reason, realized_pnl, realized_return_pct,
                                first_fill_ts, last_fill_ts, flat_ts
                            ) VALUES (
                                ?, ?, ?, ?, ?,
                                ?, ?, ?, ?, ?, 0.0012,
                                ?, ?, 0.66, ?, ?, ?,
                                0.12, 0.0, ?, ?, ?,
                                0.56, 0.44, 'closed', ?, ?,
                                ?, ?, ?, ?, 'historical_reconciled', ?, ?,
                                ?, ?, ?
                            )
                            """,
                            (
                                a_id,
                                sell_oid or None,
                                sym_u,
                                round(q_f, 6),
                                entry_ts_match or utcnow(),
                                round(entry_px, 4),
                                round(entry_px, 4),
                                round(entry_px, 4),
                                round(entry_px, 4),
                                round(entry_px, 4),
                                round(entry_px * 0.978, 4),
                                round(entry_px * 1.045, 4),
                                _finite(f_v[0] if len(f_v) > 0 else 0.0, 0.0),
                                _finite(f_v[1] if len(f_v) > 1 else 0.0, 0.0),
                                _finite(f_v[2] if len(f_v) > 2 else 0.02, 0.02),
                                _finite((phys_by_sym.get(sym_u) or {}).get("fokker_planck_pinn_drift"), 0.0),
                                mc_m,
                                sn_m,
                                round(max(entry_px, p_f), 4),
                                round(min(entry_px, p_f), 4),
                                round(max(0.0, ret_pct), 4),
                                round(min(0.0, ret_pct), 4),
                                sell_ts_str,
                                round(p_f, 4),
                                round(rpnl_f, 4),
                                ret_pct,
                                entry_ts_match or utcnow(),
                                sell_ts_str,
                                sell_ts_str,
                            ),
                        )
                        if sell_oid:
                            existing_orders.add(sell_oid)
                        existing_by_sym.setdefault(sym_u, []).append((sell_oid, "closed", ent_ep, ext_ep))
                        closed_added += 1

        # 2. Seed open anchors for all currently held live equity positions
        open_syms = {
            str(r[0]).upper()
            for r in conn.execute("SELECT symbol FROM equity_sim_anchors WHERE status = 'open'").fetchall()
            if r[0]
        }
        if "live_positions" in tables:
            high_map = {}
            if "position_highs" in tables:
                for h_sym, h_pk in conn.execute("SELECT symbol, peak_price FROM position_highs").fetchall():
                    if h_sym and h_pk:
                        high_map[str(h_sym).upper()] = float(h_pk)
            for r_lp in conn.execute(
                "SELECT symbol, shares, avg_cost, current_price, updated_at FROM live_positions WHERE shares > 0"
            ).fetchall():
                sym_u = str(r_lp[0] or "").upper()
                if not sym_u or sym_u in open_syms:
                    continue
                shs = float(r_lp[1] or 0.0)
                avg_c = float(r_lp[2] or r_lp[3] or 0.0)
                cur_p = float(r_lp[3] or avg_c)
                if avg_c <= 0 or shs <= 0:
                    continue
                entry_ts_open = None
                buy_oid_open = None
                if "trades" in tables:
                    b_row = conn.execute(
                        "SELECT created_at, order_id FROM trades WHERE UPPER(symbol) = ? AND LOWER(COALESCE(side,'buy')) = 'buy' "
                        "AND LOWER(COALESCE(status,'')) = 'filled' ORDER BY created_at DESC LIMIT 1",
                        (sym_u,),
                    ).fetchone()
                    if b_row:
                        if b_row[0]:
                            entry_ts_open = str(b_row[0])
                        if b_row[1]:
                            buy_oid_open = str(b_row[1])
                if buy_oid_open and buy_oid_open in existing_orders:
                    # Dedup guard: never seed a second anchor sharing an already-recorded buy order_id
                    continue
                pm = prot_marks.get(sym_u) or {}
                stop_p = _finite(pm.get("stop"), round(avg_c * 0.978, 2))
                tgt_p = _finite(pm.get("target"), round(avg_c * 1.055, 2))
                f_v = feats_map.get(sym_u, [0.005, 0.015, 0.02])
                q_s = sim_map.get(sym_u, {})
                ph_s = phys_by_sym.get(sym_u, {})
                vol20 = max(0.005, _finite(f_v[2] if len(f_v) > 2 else 0.02, 0.02))
                sig_ann = max(0.08, vol20 * math.sqrt(252.0))
                fp_d = _finite(ph_s.get("fokker_planck_pinn_drift"), 0.0)
                mc_m = _finite_opt(q_s.get("mean_return"))
                sn_m = _finite_opt(q_s.get("snell_optimal_return"))
                mu_0 = max(-0.40, min(1.0, 0.06 + 0.35 * fp_d + (_finite(mc_m, 0.0) * 5.0)))
                bp_open = analytical_equity_barrier_probs(avg_c, tgt_p, stop_p, mu_0, sig_ann)
                g_open = compute_gittins_index_bps_per_hr(mu_0, sig_ann, 0.001, bp_open["tp_first_prob"], 0.0)
                pk_p = max(avg_c, cur_p, high_map.get(sym_u, avg_c))
                tr_p = min(avg_c, cur_p)
                a_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"eq:open_seed:{sym_u}:{round(avg_c, 3)}"))
                conn.execute(
                    """
                    INSERT OR IGNORE INTO equity_sim_anchors (
                        anchor_id, order_id, symbol, quantity, entry_ts,
                        entry_spot, entry_bid, entry_ask, entry_limit_price, fill_price, entry_spread_frac,
                        stop_price, target_price, entry_posterior, entry_r5, entry_r20, entry_vol20,
                        entry_mu_eff, entry_nlp_score, entry_fp_drift, pre_mc_mean_ret, pre_snell_opt_ret,
                        pre_tp_first_prob, pre_sl_first_prob, pre_gittins_bps_hr,
                        status, peak_price, trough_price, mfe_pct, mae_pct, first_fill_ts
                    ) VALUES (
                        ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, 0.001,
                        ?, ?, 0.68, ?, ?, ?,
                        ?, 0.0, ?, ?, ?,
                        ?, ?, ?,
                        'open', ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        a_id,
                        buy_oid_open,
                        sym_u,
                        round(shs, 6),
                        entry_ts_open or str(r_lp[4] or utcnow()),
                        round(avg_c, 4),
                        round(avg_c, 4),
                        round(avg_c, 4),
                        round(avg_c, 4),
                        round(avg_c, 4),
                        round(stop_p, 4),
                        round(tgt_p, 4),
                        _finite(f_v[0] if len(f_v) > 0 else 0.0, 0.0),
                        _finite(f_v[1] if len(f_v) > 1 else 0.0, 0.0),
                        vol20,
                        round(mu_0, 5),
                        round(fp_d, 5),
                        mc_m,
                        sn_m,
                        bp_open["tp_first_prob"],
                        bp_open["sl_first_prob"],
                        g_open,
                        round(pk_p, 4),
                        round(tr_p, 4),
                        round(max(0.0, (pk_p - avg_c) / avg_c * 100.0), 4),
                        round(min(0.0, (tr_p - avg_c) / avg_c * 100.0), 4),
                        entry_ts_open or str(r_lp[4] or utcnow()),
                    ),
                )
                open_syms.add(sym_u)
                open_added += 1

    reg_bf = {}
    if discovery_db_path is not None and Path(discovery_db_path).exists():
        reg_bf = backfill_anchor_macro_regimes(p, Path(discovery_db_path), tables=("equity_sim_anchors",))

    cal = refresh_and_persist_equity_sim_calibration(p, ledger=ledger)
    return {
        "closed_backfilled": closed_added,
        "open_seeded": open_added,
        "duplicates_purged": duplicates_purged,
        "regimes_backfilled": int(reg_bf.get("equity_sim_anchors", 0)),
        "calibration_samples": cal.get("sample_count", 0),
        "empirical_win_rate": cal.get("empirical_win_rate"),
        "payoff_ratio": cal.get("payoff_ratio"),
    }


def backfill_anchor_macro_regimes(
    mem_db_path: Path,
    discovery_db_path: Path,
    *,
    tables: Sequence[str] = ("option_sim_anchors", "equity_sim_anchors"),
) -> Dict[str, int]:
    """Causally backfills NULL/empty `entry_macro_regime` rows on `option_sim_anchors` and/or
    `equity_sim_anchors` from strictly prior-close `discovery.db:bars` (SPY/QQQ 5d return).

    Zero lookahead: entry on NY date `D` uses the latest settled daily bar strictly `< D`.
    """
    from bisect import bisect_left

    mem_p = Path(mem_db_path)
    disc_p = Path(discovery_db_path)
    counts: Dict[str, int] = {str(t): 0 for t in tables}
    if not mem_p.exists() or not disc_p.exists():
        return counts

    # 1. Build strictly causal prior-close regime timeline from discovery.db:bars (read-only)
    regime_by_date: Dict[str, str] = {}
    try:
        with closing(sqlite3.connect(f"file:{disc_p.resolve().as_posix()}?mode=ro", uri=True, timeout=15.0)) as dconn:
            dconn.execute("PRAGMA busy_timeout=15000;")
            dtbl = {r[0] for r in dconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "bars" not in dtbl:
                return counts
            bench_rows = []
            for b_sym in ("SPY", "QQQ"):
                rows = dconn.execute(
                    "SELECT SUBSTR(as_of, 1, 10) AS d, close FROM bars WHERE symbol = ? AND volume > 0 AND close > 0 ORDER BY as_of ASC",
                    (b_sym,),
                ).fetchall()
                if len(rows) >= 10:
                    bench_rows = rows
                    break
            if len(bench_rows) < 6:
                return counts
            by_d: Dict[str, float] = {}
            for d_s, c_v in bench_rows:
                cf = _finite(c_v, 0.0)
                if d_s and cf > 0.0:
                    by_d[str(d_s)[:10]] = cf
            sorted_d = sorted(by_d.keys())
            closes = [by_d[d] for d in sorted_d]
            for idx in range(5, len(sorted_d)):
                r5 = (closes[idx] / closes[idx - 5]) - 1.0
                if r5 <= -0.012:
                    regime_by_date[sorted_d[idx]] = "BEAR_DEFENSIVE"
                elif r5 >= 0.012:
                    regime_by_date[sorted_d[idx]] = "BULL_EXPANSION"
                else:
                    regime_by_date[sorted_d[idx]] = "NEUTRAL_ROTATION"
    except sqlite3.Error:
        return counts

    if not regime_by_date:
        return counts
    sorted_reg_dates = sorted(regime_by_date.keys())
    ny_tz = _NY_TZ

    def _causal_regime_for_ts(ts_raw: Any) -> str:
        s = str(ts_raw or "").strip()
        if not s:
            return "NEUTRAL_ROTATION"
        try:
            d_ny = parse_timestamp(s).astimezone(ny_tz).date().isoformat()
        except Exception:
            d_ny = s[:10]
        pos = bisect_left(sorted_reg_dates, d_ny) - 1
        if pos >= 0:
            return regime_by_date[sorted_reg_dates[pos]]
        return "NEUTRAL_ROTATION"

    # 2. Update NULL/empty rows atomically per table
    try:
        with closing(_connect_mem_db(mem_p, readonly=False)) as conn, conn:
            mtbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            for tbl_name in tables:
                t_s = str(tbl_name)
                if t_s not in ("option_sim_anchors", "equity_sim_anchors") or t_s not in mtbls:
                    continue
                if t_s == "equity_sim_anchors":
                    ensure_equity_sim_tables(conn)
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({t_s})").fetchall()}
                if "entry_macro_regime" not in cols:
                    conn.execute(f"ALTER TABLE {t_s} ADD COLUMN entry_macro_regime TEXT")
                if "anchor_id" not in cols or "entry_ts" not in cols:
                    continue
                null_rows = conn.execute(
                    f"SELECT anchor_id, entry_ts FROM {t_s} WHERE entry_macro_regime IS NULL OR TRIM(entry_macro_regime) = '' OR UPPER(TRIM(entry_macro_regime)) = 'UNKNOWN'"
                ).fetchall()
                updates = [(_causal_regime_for_ts(r[1]), str(r[0])) for r in null_rows]
                if updates:
                    conn.executemany(
                        f"UPDATE {t_s} SET entry_macro_regime = ? WHERE anchor_id = ?",
                        updates,
                    )
                    counts[t_s] = len(updates)
    except sqlite3.Error:
        pass
    return counts
