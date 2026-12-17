"""DS-1 Pre-Open Conditional Opening-Gap Matrix / Snell Playbook & DS-7 Next-Session Battle Plan.

Pure Python / NumPy module (ZERO PyTorch imports) guaranteeing dual-venv parity across
`.venv-control` (Python 3.10) and `.venv-ci` (Python 3.12 + CUDA) with < 10 us opening-bell
interpolation latency and strict fail-closed session/gap boundary guards.

Strictly scoped to Robinhood Equities & Options Account `YOUR_RH_ACCOUNT_ID` ONLY.
"""
from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
import json
import logging
import math
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import zoneinfo

from .calendar import (
    get_next_nyse_session_date,
    get_nyse_early_close_time,
    is_nyse_holiday,
)
from .types import parse_timestamp, utcnow

LOG = logging.getLogger(__name__)
_NY_TZ = zoneinfo.ZoneInfo("America/New_York")
_SQRT2 = math.sqrt(2.0)

DEFAULT_GAP_NODES: Tuple[float, ...] = (-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03)
PLAYBOOK_SCHEMA_VERSION = "ds1_opening_gap_playbook_v1"
BATTLE_PLAN_SCHEMA_VERSION = "ds7_battle_plan_v1"


# ---------------------------------------------------------------------------
# Pure-Math Utilities (zero torch / scipy dependency)
# ---------------------------------------------------------------------------

def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return float(default)
    try:
        out = float(val)
        return out if math.isfinite(out) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-float(x) / _SQRT2)


def _bs_option_price(
    spot: float,
    strike: float,
    tau: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    q: float = 0.0,
) -> float:
    """Closed-form Black-Scholes European price in pure Python math (< 1 us)."""
    s = max(1e-6, float(spot))
    k = max(1e-6, float(strike))
    is_call = str(option_type or "call").strip().lower().startswith("c")
    intr = max(0.0, s - k) if is_call else max(0.0, k - s)
    t = float(tau)
    if t <= 1e-7:
        return intr
    sig = max(1e-4, float(sigma))
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (float(r) - float(q) + 0.5 * sig * sig) * t) / (sig * sqrt_t)
    d2 = d1 - sig * sqrt_t
    dr = math.exp(-float(r) * t)
    dq = math.exp(-float(q) * t)
    if is_call:
        px = s * dq * _norm_cdf(d1) - k * dr * _norm_cdf(d2)
    else:
        px = k * dr * _norm_cdf(-d2) - s * dq * _norm_cdf(-d1)
    return max(intr, float(px))


def resolve_target_session_date(now_dt: Optional[datetime] = None) -> str:
    """Resolves the upcoming (or current pre-close) NYSE regular session date in YYYY-MM-DD."""
    if now_dt is None:
        now_utc = datetime.now(timezone.utc)
    elif now_dt.tzinfo is None:
        now_utc = now_dt.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_dt.astimezone(timezone.utc)
    now_ny = now_utc.astimezone(_NY_TZ)
    d_ny = now_ny.date()
    is_trading_day = (d_ny.weekday() < 5) and (not is_nyse_holiday(d_ny))
    if is_trading_day:
        close_t = get_nyse_early_close_time(d_ny) or time(16, 0)
        if now_ny.time() < close_t:
            return d_ny.isoformat()
    return get_next_nyse_session_date(d_ny).isoformat()


def _unwrap_symbol_map(raw: Any, nested_keys: Tuple[str, ...] = ("symbols", "dossiers", "by_symbol")) -> Dict[str, Dict[str, Any]]:
    """Defensively normalizes either `{sym: {...}}` or `{'symbols': {sym: {...}}, ...}` state payloads."""
    if not isinstance(raw, dict):
        return {}
    for nk in nested_keys:
        sub = raw.get(nk)
        if isinstance(sub, dict):
            return {str(k).strip().upper(): v for k, v in sub.items() if isinstance(v, dict) and str(k).strip()}
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in raw.items():
        if isinstance(v, dict) and str(k).strip() and str(k) not in (
            "meta", "metadata", "summary", "updated_at", "generated_at", "schema_version",
        ):
            out[str(k).strip().upper()] = v
    return out


def _ledger_get(ledger: Any, key: str, default: Any = None) -> Any:
    if ledger is None:
        return default
    try:
        if hasattr(ledger, "get"):
            val = ledger.get(key)
            return default if val is None else val
        if isinstance(ledger, dict):
            val = ledger.get(key)
            return default if val is None else val
    except Exception:
        return default
    return default


def _infer_dte_years(
    cand: Dict[str, Any],
    now_dt: Optional[datetime] = None,
    target_session_date: Optional[str] = None,
) -> float:
    exp_s = str(cand.get("expiration") or cand.get("expiration_date") or "").strip()[:10]
    if exp_s and target_session_date:
        try:
            ref_d = date.fromisoformat(str(target_session_date)[:10])
            exp_d = date.fromisoformat(exp_s)
            return max(1.0 / 365.0, min(5.0, max(1, (exp_d - ref_d).days) / 365.0))
        except Exception:
            pass
    raw_t = cand.get("dte_years") if cand.get("dte_years") is not None else cand.get("T")
    t_val = _safe_float(raw_t, 0.0)
    if t_val > 0.0:
        return max(1.0 / 365.0, min(5.0, t_val))
    raw_dte = cand.get("dte_days") if cand.get("dte_days") is not None else cand.get("dte")
    if raw_dte is not None and raw_dte != "":
        d_val = _safe_float(raw_dte, -1.0)
        if d_val >= 0.0:
            return max(1.0 / 365.0, d_val / 365.0)
    if exp_s:
        try:
            ref_d = (now_dt.astimezone(_NY_TZ) if (now_dt and now_dt.tzinfo) else datetime.now(_NY_TZ)).date()
            exp_d = date.fromisoformat(exp_s)
            return max(1.0 / 365.0, max(1, (exp_d - ref_d).days) / 365.0)
        except Exception:
            pass
    return 14.0 / 365.0


def _infer_symbol_rho(cand: Dict[str, Any], anchor_iv: float) -> float:
    """Resolves signed spot-vol correlation rho in [-0.85, +0.35] (negative for equity leverage)."""
    for rk in ("symbol_rho", "rho", "cos_heston_rho"):
        raw = cand.get(rk)
        if raw is not None and raw != "":
            val = _safe_float(raw, -0.45)
            return max(-0.85, min(0.35, val))
    skew_raw = cand.get("skew_slope")
    if skew_raw is not None and skew_raw != "":
        sk = _safe_float(skew_raw, 0.0)
        if abs(sk) > 1e-6:
            xi_est = max(0.15, min(0.55, anchor_iv * 0.45))
            return max(-0.85, min(0.35, (4.0 * anchor_iv * sk) / xi_est))
    return -0.45


def _gap_node_weights(gap_nodes: Sequence[float], gap_dist: Optional[Dict[str, Any]]) -> List[float]:
    """Computes exact Voronoi probability weights over sorted gap nodes summing to 1.0."""
    n = len(gap_nodes)
    if n == 0:
        return []
    if n == 1:
        return [1.0]
    mu_g = 0.0
    sig_g = 0.012
    if isinstance(gap_dist, dict):
        q50 = gap_dist.get("gap_q50")
        q10 = gap_dist.get("gap_q10")
        q90 = gap_dist.get("gap_q90")
        q25 = gap_dist.get("gap_q25")
        q75 = gap_dist.get("gap_q75")
        if q50 is not None:
            mu_g = max(-0.08, min(0.08, _safe_float(q50, 0.0)))
        if q10 is not None and q90 is not None:
            span = _safe_float(q90, 0.015) - _safe_float(q10, -0.015)
            if span > 1e-4:
                sig_g = max(0.004, min(0.10, span / 2.563103))
        elif q25 is not None and q75 is not None:
            iqr = _safe_float(q75, 0.008) - _safe_float(q25, -0.008)
            if iqr > 1e-4:
                sig_g = max(0.004, min(0.10, iqr / 1.34898))

    weights: List[float] = []
    prev_cdf = 0.0
    for i in range(n - 1):
        mid_g = 0.5 * (float(gap_nodes[i]) + float(gap_nodes[i + 1]))
        cur_cdf = _norm_cdf((mid_g - mu_g) / sig_g)
        weights.append(max(0.0, cur_cdf - prev_cdf))
        prev_cdf = cur_cdf
    weights.append(max(0.0, 1.0 - prev_cdf))
    total = sum(weights)
    if total <= 1e-12:
        return [1.0 / float(n)] * n
    return [w / total for w in weights]


# ---------------------------------------------------------------------------
# DS-1: Conditional Opening-Gap Grid Spec Builder
# ---------------------------------------------------------------------------

def build_opening_gap_grid_specs(
    candidates: Sequence[Dict[str, Any]],
    gap_nodes: Sequence[float] = DEFAULT_GAP_NODES,
    max_contracts: int = 16,
    *,
    held_contract_ids: Optional[Set[str]] = None,
    dossiers: Optional[Dict[str, Any]] = None,
    ci_signals_map: Optional[Dict[str, Any]] = None,
    macro_regime: Optional[Dict[str, Any]] = None,
    behavioral_tilt_state: Optional[Dict[str, Any]] = None,
    osint_map: Optional[Dict[str, Any]] = None,
    risk_free_rate: float = 0.045,
    now_dt: Optional[datetime] = None,
    target_session_date: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Selects up to `max_contracts` (held first + top ATM 0.38-0.56 liquid core/dynamic setups
    ranked by DS-2 dossier conviction + Mamba-3 Rank IC + OSINT + macro-regime alignment + liquidity)
    and expands each across `gap_nodes` into leverage-coupled `(spot_g, iv_g)` batch specs for
    `GPUOptionsPricer`.

    Leverage coupling uses exact signed spot-vol correlation physics:
        `iv_g = clamp(iv * (1.0 + 1.5 * rho * g), 0.08, 4.0)`
    where equity `rho < 0` (default `-0.45`) raises IV on down-gaps (`g < 0`) and compresses IV
    on up-gaps (`g > 0`), while positive-skew assets (`rho > 0`) expand IV on upside squeezes.
    Reprices non-held opening-bell `(bid, ask, mark_mid, entry_price)` analytically at `(spot_g, iv_g)`
    via Black-Scholes so gap-node EV reflects realistic opening-bell fill prices rather than stale
    prior-close quotes, while preserving exact `'symbol'` and `'contract_id'`.
    """
    max_n = max(0, int(max_contracts))
    if max_n == 0 or not candidates:
        return []
    clean_gaps = sorted({round(float(g), 6) for g in gap_nodes if math.isfinite(float(g))})
    if not clean_gaps:
        clean_gaps = list(DEFAULT_GAP_NODES)

    held_set = {str(cid) for cid in (held_contract_ids or set()) if cid}
    dossier_map = _unwrap_symbol_map(dossiers)
    ci_map = _unwrap_symbol_map(ci_signals_map, nested_keys=("symbols", "signals"))
    osint_sym_map = _unwrap_symbol_map(osint_map, nested_keys=("symbols", "signals"))

    macro_d = macro_regime if isinstance(macro_regime, dict) else {}
    reg_name = str(macro_d.get("regime") or "").strip().upper()
    p_bull_reg = _safe_float(macro_d.get("p_bull"), 0.0)
    p_bear_reg = _safe_float(macro_d.get("p_bear"), 0.0)
    if reg_name == "BULL_EXPANSION" or p_bull_reg >= 0.60:
        reg_dir = 1.0
        reg_conf = max(0.60, min(1.0, p_bull_reg if p_bull_reg > 0.0 else 0.75))
    elif reg_name == "BEAR_DEFENSIVE" or p_bear_reg >= 0.60:
        reg_dir = -1.0
        reg_conf = max(0.60, min(1.0, p_bear_reg if p_bear_reg > 0.0 else 0.75))
    else:
        reg_dir = 0.0
        reg_conf = 0.0
    tilt_d = behavioral_tilt_state if isinstance(behavioral_tilt_state, dict) else {}
    require_reg_aligned = bool(tilt_d.get("require_regime_aligned"))

    deduped: Dict[str, Dict[str, Any]] = {}
    for raw_c in candidates:
        if not isinstance(raw_c, dict):
            continue
        cid = str(raw_c.get("contract_id") or "").strip()
        sym = str(raw_c.get("symbol") or "").strip().upper()
        if not cid or not sym:
            continue
        spot = _safe_float(raw_c.get("spot") or raw_c.get("S0") or raw_c.get("gpu_ref_spot"), 0.0)
        strike = _safe_float(raw_c.get("strike") or raw_c.get("strike_price") or raw_c.get("K"), 0.0)
        ask_v = _safe_float(raw_c.get("ask") or raw_c.get("ask_price") or raw_c.get("mark_mid"), 0.0)
        if spot <= 0.0 or strike <= 0.0 or ask_v <= 0.0:
            continue
        if cid not in deduped:
            deduped[cid] = raw_c

    def _cand_rank_key(cand: Dict[str, Any]) -> Tuple[Any, ...]:
        cid = str(cand.get("contract_id") or "")
        sym = str(cand.get("symbol") or "").strip().upper()
        is_held = bool(cand.get("is_held")) or (cid in held_set)
        opt_type = str(cand.get("type") or cand.get("option_type") or "call").strip().lower()
        dir_sign = 1.0 if opt_type.startswith("c") else -1.0

        greeks = cand.get("greeks") if isinstance(cand.get("greeks"), dict) else {}
        delta_abs = abs(_safe_float(greeks.get("delta") if greeks.get("delta") is not None else cand.get("delta"), 0.45))
        in_atm_band = 0.38 <= delta_abs <= 0.56
        atm_proximity = -abs(delta_abs - 0.47)

        doss = dossier_map.get(sym) or {}
        doss_conv = _safe_float(doss.get("conviction"), 0.0)
        doss_veto = bool(doss.get("risk_veto"))
        doss_align = (dir_sign * doss_conv) if not doss_veto else -1.0

        os_ent = osint_sym_map.get(sym) or {}
        osint_veto = bool(cand.get("osint_risk_veto") or os_ent.get("osint_risk_veto"))
        osint_bias = _safe_float(
            cand.get("osint_bias") if cand.get("osint_bias") is not None else os_ent.get("osint_bias"),
            0.0,
        )
        osint_conf = max(
            0.35,
            min(
                1.0,
                _safe_float(
                    cand.get("osint_confidence") if cand.get("osint_confidence") is not None else os_ent.get("osint_confidence"),
                    0.5,
                ),
            ),
        )
        osint_align = (dir_sign * osint_bias * osint_conf) if not osint_veto else -1.0

        ci_s = ci_map.get(sym) or {}
        ci_rw = _safe_float(cand.get("ci_rank_weight") if cand.get("ci_rank_weight") is not None else ci_s.get("rank_weight"), 0.0)
        ci_rs = _safe_float(cand.get("ci_rank_score") if cand.get("ci_rank_score") is not None else ci_s.get("ci_rank_score"), 0.0)
        ci_align = (max(0.25, ci_rw) if abs(ci_rs) > 1e-6 else 0.0) * (dir_sign * ci_rs)

        oi = max(0.0, _safe_float(cand.get("open_interest"), 0.0))
        sp_frac = _safe_float(cand.get("spread_fraction"), 0.0)
        if sp_frac <= 0.0:
            b_v = _safe_float(cand.get("bid") or cand.get("bid_price"), 0.0)
            a_v = _safe_float(cand.get("ask") or cand.get("ask_price"), 0.0)
            m_v = 0.5 * (b_v + a_v) if (b_v > 0.0 and a_v >= b_v) else a_v
            sp_frac = max(0.0, (a_v - b_v) / max(m_v, 0.01)) if m_v > 0.0 else 0.05
        liq_score = math.log1p(min(oi, 50_000.0)) / 10.0 - 2.5 * min(0.25, sp_frac)

        src = str(cand.get("discovery_source") or "core").strip().lower()
        is_core_or_dyn = src in ("core", "dynamic_discovery", "held")
        # Homogeneity with live confluence, OSINT, regime & falling-knife hard vetoes: do not burn non-held
        # opening-playbook GPU slots on bottom-decile Mamba-3 contradictions, OSINT vetoes, crashing options,
        # or counter-regime bets when CAPITAL_PRESERVATION requires regime alignment.
        ci_rank_veto = (not is_held) and (abs(ci_rs) > 1e-6) and ((dir_sign * ci_rs) <= -0.60)
        opt_chg_pb = cand.get("option_intraday_chg_pct")
        falling_knife_veto = (not is_held) and (opt_chg_pb is not None) and (_safe_float(opt_chg_pb, 0.0) <= -0.12)
        is_reg_aligned = (reg_dir == 0.0) or ((dir_sign * reg_dir) > 0.0)
        regime_counter_veto = (not is_held) and (reg_dir != 0.0) and require_reg_aligned and (not is_reg_aligned)
        blocked = (
            bool(cand.get("cooldown_or_veto_blocked"))
            or bool(cand.get("earnings_iv_crush_veto"))
            or doss_veto
            or (osint_veto and not is_held)
            or ci_rank_veto
            or falling_knife_veto
            or regime_counter_veto
        )
        eligible = bool(cand.get("execution_eligible", True)) and not bool(cand.get("held_only_monitor"))
        snell_or_pw = _safe_float(
            cand.get("gpu_snell_ev") if cand.get("gpu_snell_ev") is not None else (
                cand.get("gpu_pathwise_ev") if cand.get("gpu_pathwise_ev") is not None else cand.get("gpu_mc_ev")
            ),
            0.0,
        )
        has_strong_counter_cat = (dir_sign * doss_conv >= 0.60) or (dir_sign * osint_bias >= 0.50)
        if reg_dir != 0.0:
            regime_term = (
                (0.35 * reg_conf)
                if is_reg_aligned
                else ((-0.05 * reg_conf) if has_strong_counter_cat else (-0.30 * reg_conf))
            )
        else:
            regime_term = 0.0
        composite = (
            0.35 * doss_align
            + 0.25 * max(-1.0, min(1.0, ci_align))
            + 0.20 * max(-1.0, min(1.0, osint_align))
            + 0.20 * liq_score
            + 0.12 * atm_proximity
            + regime_term
        )
        return (
            1 if is_held else 0,
            0 if blocked else 1,
            1 if eligible else 0,
            1 if in_atm_band else 0,
            1 if is_core_or_dyn else 0,
            round(composite, 6),
            round(snell_or_pw, 4),
            cid,
        )

    sorted_cands = sorted(deduped.values(), key=_cand_rank_key, reverse=True)
    # Enforce per-symbol diversity (max 2 non-held strikes per symbol) AND strong-regime directional cap
    # (at most 25% counter-regime slots when reg_conf >= 0.75, or 0% when require_regime_aligned is active)
    # so counter-regime puts cannot dominate a 97% BULL_EXPANSION opening playbook; backfill if universe is tiny.
    ranked_cands: List[Dict[str, Any]] = []
    deferred_cands: List[Dict[str, Any]] = []
    blocked_deferred: List[Dict[str, Any]] = []
    non_held_sym_counts: Dict[str, int] = {}
    counter_regime_count = 0
    max_counter_regime = 0 if (reg_dir != 0.0 and require_reg_aligned) else (max(1, max_n // 4) if (reg_dir != 0.0 and reg_conf >= 0.75) else max_n)
    for _rc in sorted_cands:
        _rc_cid = str(_rc.get("contract_id") or "")
        _rc_sym = str(_rc.get("symbol") or "").strip().upper()
        _rc_held = bool(_rc.get("is_held")) or (_rc_cid in held_set)
        _rc_type = str(_rc.get("type") or _rc.get("option_type") or "call").strip().lower()
        _rc_dir = 1.0 if _rc_type.startswith("c") else -1.0
        _rc_counter = (not _rc_held) and (reg_dir != 0.0) and ((_rc_dir * reg_dir) < 0.0)
        _rc_key = _cand_rank_key(_rc)
        _rc_blocked = (not _rc_held) and (_rc_key[1] == 0)
        if _rc_held:
            ranked_cands.append(_rc)
        elif _rc_blocked:
            blocked_deferred.append(_rc)
        elif non_held_sym_counts.get(_rc_sym, 0) < 2 and (not _rc_counter or counter_regime_count < max_counter_regime):
            ranked_cands.append(_rc)
            non_held_sym_counts[_rc_sym] = non_held_sym_counts.get(_rc_sym, 0) + 1
            if _rc_counter:
                counter_regime_count += 1
        else:
            deferred_cands.append(_rc)
        if len(ranked_cands) >= max_n:
            break
    if len(ranked_cands) < max_n and deferred_cands:
        ranked_cands.extend(deferred_cands[: max_n - len(ranked_cands)])
    if len(ranked_cands) < max_n and blocked_deferred:
        ranked_cands.extend(blocked_deferred[: max_n - len(ranked_cands)])
    ranked_cands = ranked_cands[:max_n]
    resolved_target_date = (
        str(target_session_date)[:10]
        if target_session_date
        else resolve_target_session_date(now_dt)
    )

    specs_out: List[Dict[str, Any]] = []
    for cand in ranked_cands:
        cid = str(cand["contract_id"]).strip()
        sym = str(cand["symbol"]).strip().upper()
        is_held = bool(cand.get("is_held")) or (cid in held_set)
        anchor_spot = _safe_float(cand.get("spot") or cand.get("S0") or cand.get("gpu_ref_spot"), 0.0)
        strike = _safe_float(cand.get("strike") or cand.get("strike_price") or cand.get("K"), 0.0)
        opt_type = str(cand.get("type") or cand.get("option_type") or "call").strip().lower()
        opt_type = "put" if opt_type.startswith("p") else "call"
        is_call = (opt_type == "call")

        greeks = cand.get("greeks") if isinstance(cand.get("greeks"), dict) else {}
        raw_iv = greeks.get("iv") if greeks.get("iv") is not None else (cand.get("iv") or cand.get("implied_volatility") or cand.get("sigma") or 0.35)
        anchor_iv = max(0.08, min(4.0, _safe_float(raw_iv, 0.35)))
        anchor_iv_eff = max(0.08, min(4.0, _safe_float(cand.get("sim_iv_eff") or cand.get("iv_eff"), anchor_iv)))
        anchor_rho = _infer_symbol_rho(cand, anchor_iv)
        q_div = max(0.0, min(0.15, _safe_float(cand.get("dividend_yield") if cand.get("dividend_yield") is not None else cand.get("q"), 0.0)))
        dte_yrs = _infer_dte_years(cand, now_dt=now_dt, target_session_date=resolved_target_date)
        exp_str = str(cand.get("expiration") or cand.get("expiration_date") or "").strip()[:10]

        anchor_ask = max(0.01, _safe_float(cand.get("ask") or cand.get("ask_price") or cand.get("mark_mid"), 1.0))
        raw_bid = _safe_float(cand.get("bid") or cand.get("bid_price"), 0.0)
        anchor_bid = min(anchor_ask, raw_bid) if raw_bid > 0.0 else anchor_ask
        anchor_mid = round(0.5 * (anchor_bid + anchor_ask), 4)
        anchor_half_sp = max(0.0, 0.5 * (anchor_ask - anchor_bid))
        raw_entry = _safe_float(cand.get("entry_price") or cand.get("maker_entry_price"), 0.0)
        if raw_entry > 0.0:
            anchor_entry = raw_entry
        else:
            anchor_entry = round(anchor_bid + 0.35 * (anchor_ask - anchor_bid), 4)
        if anchor_ask > anchor_bid + 1e-6:
            anchor_peg = max(0.0, min(1.0, (anchor_entry - anchor_bid) / (anchor_ask - anchor_bid)))
        else:
            anchor_peg = 0.35

        bs_anchor = _bs_option_price(anchor_spot, strike, dte_yrs, risk_free_rate, anchor_iv, opt_type, q_div)

        mu_eff = _safe_float(cand.get("sim_mu_eff") if cand.get("sim_mu_eff") is not None else cand.get("mu_eff"), risk_free_rate)
        lam_eff = max(0.0, _safe_float(cand.get("lambda_eff"), 2.0))
        muj_eff = _safe_float(cand.get("mu_j_eff"), 0.0)
        sig_j = max(0.02, _safe_float(cand.get("sigma_j"), min(0.14, anchor_iv_eff * 0.18)))
        rough_h = cand.get("rough_vol_hurst") if cand.get("rough_vol_hurst") is not None else cand.get("rough_hurst_h")
        skew_slope = cand.get("skew_slope")
        anchor_delta = _safe_float(greeks.get("delta") if greeks.get("delta") is not None else cand.get("delta"), 0.45 if is_call else -0.45)

        for g in clean_gaps:
            spot_g = round(max(0.01, anchor_spot * (1.0 + g)), 4)
            # Signed spot-vol leverage coupling: negative equity rho raises IV on down-gaps (g < 0)
            iv_g = round(max(0.08, min(4.0, anchor_iv * (1.0 + 1.5 * anchor_rho * g))), 6)
            iv_eff_g = round(max(0.08, min(4.0, anchor_iv_eff * (iv_g / max(anchor_iv, 1e-4)))), 6)

            if abs(g) < 1e-9:
                bid_g, ask_g, mid_g, entry_g = anchor_bid, anchor_ask, anchor_mid, anchor_entry
            else:
                bs_g = _bs_option_price(spot_g, strike, dte_yrs, risk_free_rate, iv_g, opt_type, q_div)
                intr_g = max(0.0, spot_g - strike) if is_call else max(0.0, strike - spot_g)
                # Additive BS delta/gamma/vega shift from exact anchor_mid eliminates g=0 price kink
                mid_g = round(max(0.01, intr_g, anchor_mid + (bs_g - bs_anchor)), 4)
                half_sp = max(0.005, anchor_half_sp * (mid_g / max(anchor_mid, 0.01))) if anchor_half_sp > 0.0 else 0.0
                if half_sp > 0.0:
                    bid_g = round(max(0.01, mid_g - half_sp), 4)
                    ask_g = round(max(bid_g + 0.01, mid_g + half_sp), 4)
                    mid_g = round(0.5 * (bid_g + ask_g), 4)
                else:
                    bid_g = mid_g
                    ask_g = mid_g
                entry_g = anchor_entry if is_held else round(bid_g + anchor_peg * (ask_g - bid_g), 4)

            spec: Dict[str, Any] = {
                "symbol": sym,
                "contract_id": cid,
                "gap": round(float(g), 6),
                "anchor_spot": round(anchor_spot, 4),
                "anchor_iv": round(anchor_iv, 6),
                "anchor_rho": round(anchor_rho, 4),
                "anchor_delta": round(anchor_delta, 4),
                "spot": spot_g,
                "strike": round(strike, 4),
                "bid": bid_g,
                "ask": ask_g,
                "mark_mid": mid_g,
                "entry_price": entry_g,
                "is_held": is_held,
                "dividend_yield": round(q_div, 6),
                "iv": iv_g,
                "iv_eff": iv_eff_g,
                "dte_years": round(dte_yrs, 6),
                "expiration": exp_str,
                "option_type": opt_type,
                "mu_eff": round(mu_eff, 5),
                "lambda_eff": round(lam_eff, 4),
                "mu_j_eff": round(muj_eff, 5),
                "sigma_j": round(sig_j, 5),
                "rho": round(anchor_rho, 4),
                "bl_pq_edge_ratio": round(_safe_float(cand.get("bl_pq_edge_ratio"), 0.0), 4),
                "cos_smile_edge_usd": round(_safe_float(cand.get("cos_smile_edge_usd"), 0.0), 2),
                "ci_rank_score": round(_safe_float(cand.get("ci_rank_score"), 0.0), 4),
                "osint_bias": round(
                    _safe_float(
                        cand.get("osint_bias")
                        if cand.get("osint_bias") is not None
                        else (osint_sym_map.get(sym) or {}).get("osint_bias"),
                        0.0,
                    ),
                    4,
                ),
                "discovery_source": str(cand.get("discovery_source") or "core"),
            }
            if rough_h is not None:
                rh_f = _safe_float(rough_h, -1.0)
                if 0.05 <= rh_f <= 0.45:
                    spec["rough_vol_hurst"] = round(rh_f, 4)
            if skew_slope is not None:
                spec["skew_slope"] = round(_safe_float(skew_slope, 0.0), 5)
            specs_out.append(spec)

    return specs_out


# ---------------------------------------------------------------------------
# DS-1: Opening-Gap Playbook Assembler
# ---------------------------------------------------------------------------

def assemble_opening_gap_playbook(
    grid_specs: Sequence[Dict[str, Any]],
    batch_results: Sequence[Dict[str, Any]],
    target_session_date: str,
    open_gap_dists: Optional[Dict[str, Any]] = None,
    dossiers: Optional[Dict[str, Any]] = None,
    *,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Assembles GPU batched grid results into a compact per-contract 7-node Snell Playbook
    weighted by DS-3 `open_gap_dists` with conditional trigger bands for < 10 us bell lookup."""
    gen_ts = str(generated_at or utcnow())
    sess_str = str(target_session_date or resolve_target_session_date())[:10]
    gap_dist_map = _unwrap_symbol_map(open_gap_dists, nested_keys=("symbols", "distributions"))
    dossier_map = _unwrap_symbol_map(dossiers)

    grouped: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for spec, res in zip(grid_specs or (), batch_results or ()):
        if not isinstance(spec, dict) or not isinstance(res, dict):
            continue
        cid = str(spec.get("contract_id") or "").strip()
        if not cid:
            continue
        grouped.setdefault(cid, []).append((spec, res))

    contracts_out: Dict[str, Dict[str, Any]] = {}
    all_gaps_seen: Set[float] = set()

    for cid, pairs in grouped.items():
        pairs_sorted = sorted(pairs, key=lambda pr: _safe_float(pr[0].get("gap"), 0.0))
        first_spec = pairs_sorted[0][0]
        sym = str(first_spec.get("symbol") or "").strip().upper()
        opt_type = str(first_spec.get("option_type") or first_spec.get("type") or "call").strip().lower()
        is_call = opt_type.startswith("c")
        strike = _safe_float(first_spec.get("strike"), 0.0)
        anchor_spot = _safe_float(first_spec.get("anchor_spot") or first_spec.get("spot"), 0.0)
        anchor_iv = _safe_float(first_spec.get("anchor_iv") or first_spec.get("iv"), 0.35)
        anchor_rho = _safe_float(first_spec.get("anchor_rho") if first_spec.get("anchor_rho") is not None else first_spec.get("rho"), -0.45)

        nodes: List[Dict[str, Any]] = []
        node_gaps: List[float] = []
        for spec, res in pairs_sorted:
            g_val = round(_safe_float(spec.get("gap"), 0.0), 6)
            sp_val = round(_safe_float(spec.get("spot"), anchor_spot * (1.0 + g_val)), 4)
            iv_val = round(_safe_float(spec.get("iv"), anchor_iv), 6)
            intr = max(0.0, sp_val - strike) if is_call else max(0.0, strike - sp_val)

            raw_mc = _safe_float(res.get("gpu_mc_price") if res.get("gpu_mc_price") is not None else res.get("mc_price"), 0.0)
            raw_lsm = _safe_float(res.get("gpu_lsm_price") if res.get("gpu_lsm_price") is not None else res.get("lsm_price"), 0.0)
            if raw_mc > 0.0 and raw_lsm > 0.0:
                mc_px = max(intr, 0.65 * raw_mc + 0.35 * raw_lsm)
            else:
                mc_px = max(intr, raw_mc if raw_mc > 0.0 else raw_lsm)

            pw_ev = _safe_float(
                res.get("gpu_pathwise_ev") if res.get("gpu_pathwise_ev") is not None else res.get("pathwise_ev_dollars"),
                0.0,
            )
            mc_pop = max(
                0.0,
                min(
                    1.0,
                    _safe_float(
                        res.get("gpu_mc_pop")
                        if res.get("gpu_mc_pop") is not None
                        else (res.get("phys_pop") if res.get("phys_pop") is not None else res.get("mc_pop")),
                        0.0,
                    ),
                ),
            )
            snell_ev = _safe_float(
                res.get("gpu_snell_ev") if res.get("gpu_snell_ev") is not None else pw_ev,
                pw_ev,
            )
            stopped_cvar99 = max(
                0.0,
                _safe_float(
                    res.get("gpu_stopped_cvar99")
                    if res.get("gpu_stopped_cvar99") is not None
                    else (res.get("stopped_cvar_99") if res.get("stopped_cvar_99") is not None else res.get("cvar_99")),
                    0.0,
                ),
            )
            snell_surf = res.get("gpu_snell_surface") if isinstance(res.get("gpu_snell_surface"), dict) else None

            node_bid = round(_safe_float(spec.get("bid"), 0.0), 4)
            node_ask = round(_safe_float(spec.get("ask"), 0.0), 4)
            node_entry = round(_safe_float(spec.get("entry_price"), 0.0), 4)
            node_outlay_usd = max(1e-6, (node_entry if node_entry > 0.0 else (node_ask if node_ask > 0.0 else max(0.01, mc_px))) * 100.0)
            node_cvar_usd = round(stopped_cvar99, 2)
            node_cvar_frac = round(min(1.0, max(0.0, node_cvar_usd / node_outlay_usd)), 6)

            nodes.append({
                "gap": g_val,
                "spot": sp_val,
                "iv": iv_val,
                "bid": node_bid,
                "ask": node_ask,
                "playbook_bid": node_bid if node_bid > 0.0 else None,
                "playbook_ask": node_ask if node_ask > 0.0 else None,
                "quote_source": "playbook_model",
                "is_modeled": True,
                "playbook_generated_at": gen_ts,
                "entry_price": node_entry,
                "gpu_mc_price": round(mc_px, 4),
                "gpu_pathwise_ev": round(pw_ev, 2),
                "gpu_mc_pop": round(mc_pop, 4),
                "gpu_snell_ev": round(snell_ev, 2),
                "gpu_snell_surface": snell_surf,
                "gpu_stopped_cvar99": node_cvar_usd,
                "pathwise_cvar99": node_cvar_usd,
                "pathwise_cvar99_usd": node_cvar_usd,
                "pathwise_cvar99_outlay_frac": node_cvar_frac,
                "cvar_unit": "usd_per_contract",
            })
            node_gaps.append(g_val)
            all_gaps_seen.add(g_val)

        if not nodes:
            continue

        gap_dist = gap_dist_map.get(sym)
        weights = _gap_node_weights(node_gaps, gap_dist)
        exp_snell_ev = round(sum(w * n["gpu_snell_ev"] for w, n in zip(weights, nodes)), 2)
        exp_pw_ev = round(sum(w * n["gpu_pathwise_ev"] for w, n in zip(weights, nodes)), 2)
        exp_pop = round(sum(w * n["gpu_mc_pop"] for w, n in zip(weights, nodes)), 4)

        pos_nodes = [n for n in nodes if n["gpu_snell_ev"] > 0.0]
        if not pos_nodes:
            pos_nodes = [n for n in nodes if n["gpu_pathwise_ev"] > 0.0]
        if pos_nodes:
            trig_min = round(min(n["spot"] for n in pos_nodes), 4)
            trig_max = round(max(n["spot"] for n in pos_nodes), 4)
            max_entry_iv = round(max(n["iv"] for n in pos_nodes), 6)
            dip_candidates = [n["entry_price"] for n in pos_nodes if n["entry_price"] > 0.0]
            target_dip_px = round(min(dip_candidates), 4) if dip_candidates else round(_safe_float(first_spec.get("bid"), 0.0), 4)
        else:
            best_node = max(nodes, key=lambda n: n["gpu_snell_ev"])
            trig_min = round(best_node["spot"], 4)
            trig_max = round(best_node["spot"], 4)
            max_entry_iv = round(best_node["iv"], 6)
            target_dip_px = round(best_node["entry_price"] or _safe_float(first_spec.get("bid"), 0.0), 4)

        doss = dossier_map.get(sym) or {}
        contracts_out[cid] = {
            "contract_id": cid,
            "symbol": sym,
            "type": opt_type,
            "option_type": opt_type,
            "strike": round(strike, 4),
            "expiration": str(first_spec.get("expiration") or "")[:10],
            "is_held": bool(first_spec.get("is_held")),
            "anchor_spot": round(anchor_spot, 4),
            "anchor_iv": round(anchor_iv, 6),
            "anchor_rho": round(anchor_rho, 4),
            "anchor_delta": round(_safe_float(first_spec.get("anchor_delta"), 0.45 if is_call else -0.45), 4),
            "target_session_date": sess_str,
            "generated_at": gen_ts,
            "playbook_generated_at": gen_ts,
            "quote_source": "playbook_model",
            "is_modeled": True,
            "expected_open_snell_ev": exp_snell_ev,
            "expected_open_pathwise_ev": exp_pw_ev,
            "expected_open_pop": exp_pop,
            "trigger_spot_min": trig_min,
            "trigger_spot_max": trig_max,
            "max_entry_iv": max_entry_iv,
            "target_dip_intercept_px": target_dip_px,
            "bl_pq_edge_ratio": round(_safe_float(first_spec.get("bl_pq_edge_ratio"), 0.0), 4),
            "cos_smile_edge_usd": round(_safe_float(first_spec.get("cos_smile_edge_usd"), 0.0), 2),
            "ci_rank_score": round(_safe_float(first_spec.get("ci_rank_score"), 0.0), 4),
            "osint_bias": round(_safe_float(first_spec.get("osint_bias"), 0.0), 4),
            "mu_eff": round(_safe_float(first_spec.get("mu_eff"), 0.045), 5),
            "dossier_conviction": round(_safe_float(doss.get("conviction"), 0.0), 4),
            "dossier_risk_veto": bool(doss.get("risk_veto")),
            "dossier_thesis": str(doss.get("thesis") or "")[:240],
            "open_gap_q10": round(_safe_float(gap_dist.get("gap_q10"), 0.0), 5) if isinstance(gap_dist, dict) and gap_dist.get("gap_q10") is not None else None,
            "open_gap_q50": round(_safe_float(gap_dist.get("gap_q50"), 0.0), 5) if isinstance(gap_dist, dict) and gap_dist.get("gap_q50") is not None else None,
            "open_gap_q90": round(_safe_float(gap_dist.get("gap_q90"), 0.0), 5) if isinstance(gap_dist, dict) and gap_dist.get("gap_q90") is not None else None,
            "nodes": nodes,
        }

    return {
        "schema_version": PLAYBOOK_SCHEMA_VERSION,
        "target_session_date": sess_str,
        "generated_at": gen_ts,
        "gap_nodes": sorted(all_gaps_seen) if all_gaps_seen else list(DEFAULT_GAP_NODES),
        "contract_count": len(contracts_out),
        "total_grid_nodes": sum(len(v["nodes"]) for v in contracts_out.values()),
        "contracts": contracts_out,
    }


# ---------------------------------------------------------------------------
# DS-1: O(1) < 10 us Opening-Bell Playbook Interpolation (Fail-Closed)
# ---------------------------------------------------------------------------

def _parse_optional_ts(val: Any) -> Optional[datetime]:
    if not val:
        return None
    if isinstance(val, datetime):
        return val.astimezone(timezone.utc) if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
    try:
        return parse_timestamp(str(val))
    except Exception:
        return None


def interpolate_opening_gap_playbook(
    playbook: Optional[Dict[str, Any]],
    contract_id: str,
    live_spot: Optional[float],
    live_iv: Optional[float],
    session_date: str,
    max_abs_gap: float = 0.035,
    *,
    max_abs_iv_shock: Optional[float] = None,
    enforce_max_entry_iv: bool = False,
    live_spot_ts: Optional[str] = None,
    live_iv_ts: Optional[str] = None,
    now_dt: Optional[datetime] = None,
    max_quote_age_seconds: Optional[float] = None,
    require_independent_live_timestamps: bool = False,
) -> Optional[Dict[str, Any]]:
    """O(1) (< 10 us) opening-bell gap interpolation over the pre-computed Snell Playbook.

    Fail-closed guarantees (DS-1 + D2):
    - Returns `None` if `playbook` or `contract_id` is missing.
    - Returns `None` if `session_date` does not strictly match `target_session_date`.
    - Returns `None` if `live_spot` is None / <= 0 / NaN, `anchor_spot <= 0`, or `|g_real| > max_abs_gap`.
    - NEVER skips `max_abs_iv_shock` or `enforce_max_entry_iv` when `live_iv` is None/missing/invalid:
      returns `None` (fails closed) when either IV guard is active without a valid observed `live_iv`
      or when live quotes are stale.
    - Tags every modeled grid output with `quote_source='playbook_model'`, `is_modeled=True`,
      `playbook_generated_at`, `playbook_bid`, `playbook_ask` so consumers never confuse modeled
      grid values with live observed NBBO quotes.
    - Flags `anchored_to_self=True` and `eligible=False` if inputs merely echo the playbook's own
      anchor or lack independent `live_spot_ts` / `live_iv_ts` distinct from `playbook_generated_at`.
    """
    if not playbook or not contract_id or (type(playbook) is not dict and not isinstance(playbook, dict)):
        return None
    contracts = playbook.get("contracts")
    entry = contracts.get(contract_id) if isinstance(contracts, dict) else playbook.get(contract_id)
    if entry is None or not isinstance(entry, dict):
        return None

    req_date = session_date if (type(session_date) is str and len(session_date) == 10) else str(session_date or "")[:10]
    pb_date = entry.get("target_session_date") or playbook.get("target_session_date") or ""
    if type(pb_date) is not str or len(pb_date) != 10:
        pb_date = str(pb_date)[:10]
    if not req_date or pb_date != req_date:
        return None

    if live_spot is None:
        return None
    try:
        sp_live = live_spot if type(live_spot) is float else float(live_spot)
        anchor_sp = entry["anchor_spot"]
        if type(anchor_sp) is not float:
            anchor_sp = float(anchor_sp)
    except (KeyError, TypeError, ValueError):
        return None
    # IEEE-754: comparisons with NaN/Inf fail closed automatically below
    if not (sp_live > 0.0 and anchor_sp > 0.0):
        return None

    g_real = (sp_live - anchor_sp) / anchor_sp
    if not (-max_abs_gap <= g_real <= max_abs_gap):
        return None

    nodes = entry.get("nodes")
    if not nodes:
        return None

    n_len = len(nodes)
    first_node = nodes[0]
    last_node = nodes[-1]
    g0 = first_node["gap"]
    gn = last_node["gap"]

    if n_len == 1 or g_real <= g0:
        lo = hi = nearest = first_node
        w = 0.0
    elif g_real >= gn:
        lo = hi = nearest = last_node
        w = 0.0
    else:
        span = gn - g0
        idx = int((g_real - g0) * (n_len - 1) / span) if span > 1e-12 else 0
        if idx >= n_len - 1:
            idx = n_len - 2
        elif idx < 0:
            idx = 0
        while idx > 0 and nodes[idx]["gap"] > g_real:
            idx -= 1
        while idx < n_len - 2 and nodes[idx + 1]["gap"] < g_real:
            idx += 1
        lo = nodes[idx]
        hi = nodes[idx + 1]
        lo_g = lo["gap"]
        dg = hi["gap"] - lo_g
        w = ((g_real - lo_g) / dg) if dg > 1e-12 else 0.0
        nearest = lo if w <= 0.5 else hi

    if w == 0.0:
        mc_px = lo["gpu_mc_price"]
        pw_ev = lo["gpu_pathwise_ev"]
        mc_pop = lo["gpu_mc_pop"]
        snell_ev = lo["gpu_snell_ev"]
        stopped_cvar99 = lo["gpu_stopped_cvar99"]
        interp_iv = lo["iv"]
        interp_entry = lo.get("entry_price")
        interp_bid = lo.get("bid")
        interp_ask = lo.get("ask")
        # Outer cushion (|g_real| in (0.03, 0.035]): bounded linear spot continuation on price only
        if n_len >= 2 and g_real < g0:
            s_b = nodes[1]
            ext_dg = s_b["gap"] - g0
            if ext_dg > 1e-12:
                mc_px = mc_px + ((g_real - g0) / ext_dg) * (s_b["gpu_mc_price"] - mc_px)
        elif n_len >= 2 and g_real > gn:
            s_a = nodes[-2]
            ext_dg = gn - s_a["gap"]
            if ext_dg > 1e-12:
                mc_px = mc_px + ((g_real - gn) / ext_dg) * (mc_px - s_a["gpu_mc_price"])
    else:
        omw = 1.0 - w
        mc_px = omw * lo["gpu_mc_price"] + w * hi["gpu_mc_price"]
        pw_ev = omw * lo["gpu_pathwise_ev"] + w * hi["gpu_pathwise_ev"]
        mc_pop = omw * lo["gpu_mc_pop"] + w * hi["gpu_mc_pop"]
        snell_ev = omw * lo["gpu_snell_ev"] + w * hi["gpu_snell_ev"]
        stopped_cvar99 = omw * lo["gpu_stopped_cvar99"] + w * hi["gpu_stopped_cvar99"]
        interp_iv = omw * lo["iv"] + w * hi["iv"]
        lo_ent = lo.get("entry_price")
        hi_ent = hi.get("entry_price")
        interp_entry = (omw * lo_ent + w * hi_ent) if (lo_ent and hi_ent) else (lo_ent or hi_ent)
        lo_bid = lo.get("bid")
        hi_bid = hi.get("bid")
        interp_bid = (omw * lo_bid + w * hi_bid) if (lo_bid and hi_bid) else (lo_bid or hi_bid)
        lo_ask = lo.get("ask")
        hi_ask = hi.get("ask")
        interp_ask = (omw * lo_ask + w * hi_ask) if (lo_ask and hi_ask) else (lo_ask or hi_ask)

    if mc_px < 0.01:
        mc_px = 0.01
    if mc_pop < 0.0:
        mc_pop = 0.0
    elif mc_pop > 1.0:
        mc_pop = 1.0
    if stopped_cvar99 < 0.0:
        stopped_cvar99 = 0.0

    iv_shock_vs_grid = None
    liv_f = None
    if live_iv is not None:
        try:
            cand_iv_f = live_iv if type(live_iv) is float else float(live_iv)
            if cand_iv_f > 0.0 and cand_iv_f < 100.0:
                liv_f = cand_iv_f
                iv_shock_vs_grid = liv_f - interp_iv
        except (TypeError, ValueError):
            liv_f = None
            iv_shock_vs_grid = None

    max_entry_iv_val = entry.get("max_entry_iv")
    try:
        max_entry_iv_f = float(max_entry_iv_val) if max_entry_iv_val is not None else None
        if max_entry_iv_f is not None and not (max_entry_iv_f > 0.0 and max_entry_iv_f < 100.0):
            max_entry_iv_f = None
    except (TypeError, ValueError):
        max_entry_iv_f = None

    # D2 Fail-Closed IV Guards: NEVER skip shock or max_entry_iv checks when live_iv is missing!
    if max_abs_iv_shock is not None:
        if liv_f is None or iv_shock_vs_grid is None:
            return None
        if abs(iv_shock_vs_grid) > float(max_abs_iv_shock):
            return None
    if enforce_max_entry_iv:
        if liv_f is None:
            return None
        if max_entry_iv_f is not None and liv_f > max_entry_iv_f + 1e-9:
            return None

    pb_gen_at = playbook.get("generated_at") or entry.get("playbook_generated_at") or entry.get("generated_at")
    pb_gen_str = str(pb_gen_at).strip() if pb_gen_at else None

    anchor_iv_raw = entry.get("anchor_iv")
    anchor_iv_f = None
    if anchor_iv_raw is not None:
        try:
            anchor_iv_f = float(anchor_iv_raw)
        except (TypeError, ValueError):
            anchor_iv_f = None
    echoes_spot = abs(sp_live - anchor_sp) <= 1e-9
    echoes_iv = (liv_f is None) or (anchor_iv_f is not None and abs(liv_f - anchor_iv_f) <= 1e-9)

    has_independent_live_ts = False
    stale_live = False
    ts_echoes_pb = False
    if live_spot_ts is not None or live_iv_ts is not None:
        sp_dt = _parse_optional_ts(live_spot_ts)
        iv_dt = _parse_optional_ts(live_iv_ts)
        pb_dt = _parse_optional_ts(pb_gen_str) if pb_gen_str else None
        if pb_gen_str:
            if (live_spot_ts is not None and str(live_spot_ts).strip() == pb_gen_str) or (
                live_iv_ts is not None and str(live_iv_ts).strip() == pb_gen_str
            ):
                ts_echoes_pb = True
        if pb_dt is not None:
            if (sp_dt is not None and sp_dt <= pb_dt) or (iv_dt is not None and iv_dt <= pb_dt):
                ts_echoes_pb = True
        if max_quote_age_seconds is not None:
            ref_now = _parse_optional_ts(now_dt) if now_dt is not None else datetime.now(timezone.utc)
            max_age_s = float(max_quote_age_seconds)
            if sp_dt is None or iv_dt is None:
                stale_live = True
            else:
                sp_age = (ref_now - sp_dt).total_seconds()
                iv_age = (ref_now - iv_dt).total_seconds()
                if sp_age < -60.0 or iv_age < -60.0 or sp_age > max_age_s or iv_age > max_age_s:
                    stale_live = True
        if sp_dt is not None and iv_dt is not None and not ts_echoes_pb and not stale_live:
            has_independent_live_ts = True

    anchored_to_self = bool(ts_echoes_pb or (not has_independent_live_ts and echoes_spot and echoes_iv))

    if liv_f is None or stale_live:
        eligible = False
        reason = "missing_live_spot_or_iv"
    elif anchored_to_self:
        eligible = False
        reason = "anchored_to_self"
    elif not has_independent_live_ts:
        eligible = False
        reason = "missing_live_timestamps"
    else:
        eligible = True
        reason = "ok"

    if stale_live and (max_abs_iv_shock is not None or enforce_max_entry_iv):
        return None
    if require_independent_live_timestamps and not eligible:
        return None

    pb_bid_out = interp_bid if (interp_bid and interp_bid > 0.0) else None
    pb_ask_out = interp_ask if (interp_ask and interp_ask > 0.0) else None
    pb_ent_out = interp_entry if (interp_entry and interp_entry > 0.0) else None
    outlay_ref = max(1e-6, float(pb_ent_out or pb_ask_out or mc_px) * 100.0)

    return {
        "gpu_mc_price": mc_px,
        "gpu_pathwise_ev": pw_ev,
        "gpu_mc_pop": mc_pop,
        "gpu_snell_ev": snell_ev,
        "gpu_snell_surface": nearest.get("gpu_snell_surface"),
        "gpu_stopped_cvar99": stopped_cvar99,
        "pathwise_cvar99": round(stopped_cvar99, 2),
        "pathwise_cvar99_usd": round(stopped_cvar99, 2),
        "pathwise_cvar99_outlay_frac": round(min(1.0, max(0.0, stopped_cvar99 / outlay_ref)), 6),
        "cvar_unit": "usd_per_contract",
        # Exact interpolated reference spot so live screening clears stale_gpu_spot_drift without double-counting Delta
        "gpu_ref_spot": sp_live,
        "nearest_node_spot": nearest["spot"],
        "nearest_node_gap": nearest["gap"],
        "gpu_ref_entry_px": pb_ent_out,
        "gpu_ref_bid": pb_bid_out,
        "gpu_ref_ask": pb_ask_out,
        # D2 Explicit Modeled-Quote Provenance (distinct from live NBBO)
        "quote_source": "playbook_model",
        "is_modeled": True,
        "playbook_generated_at": pb_gen_str,
        "playbook_bid": pb_bid_out,
        "playbook_ask": pb_ask_out,
        "anchored_to_self": anchored_to_self,
        "has_independent_live_timestamps": has_independent_live_ts,
        "eligible": eligible,
        "reason": reason,
        "interp_iv": interp_iv,
        "max_entry_iv": max_entry_iv_f,
        "iv_shock_vs_grid": iv_shock_vs_grid,
        "anchor_spot": anchor_sp,
        "target_session_date": pb_date,
        "gap_real": g_real,
        "playbook_hydrated": True,
    }


def evaluate_opening_gap_playbook_eligibility(
    playbook: Optional[Dict[str, Any]],
    contract_id: str,
    live_spot: Optional[float],
    live_iv: Optional[float],
    session_date: str,
    max_abs_gap: float = 0.035,
    *,
    max_abs_iv_shock: float = 0.25,
    enforce_max_entry_iv: bool = True,
    live_spot_ts: Optional[str] = None,
    live_iv_ts: Optional[str] = None,
    now_dt: Optional[datetime] = None,
    max_quote_age_seconds: Optional[float] = 120.0,
) -> Dict[str, Any]:
    """Fail-closed opening-session playbook gate returning structured eligibility + explicit reason.

    Guarantees (D2):
    - Missing, invalid, or stale `live_spot` / `live_iv` ALWAYS yields
      `eligible=False`, `reason='missing_live_spot_or_iv'` (NEVER skips shock or entry-IV guards).
    - Inputs echoing the playbook's own anchor or timestamp yield `eligible=False`, `anchored_to_self=True`.
    - Always tags modeled output with `quote_source='playbook_model'`, `is_modeled=True`,
      `playbook_generated_at`, `playbook_bid`, `playbook_ask`.
    """
    pb_gen_str = None
    entry = None
    if isinstance(playbook, dict):
        pb_gen_raw = playbook.get("generated_at")
        pb_gen_str = str(pb_gen_raw).strip() if pb_gen_raw else None
        contracts = playbook.get("contracts")
        entry = contracts.get(contract_id) if isinstance(contracts, dict) else playbook.get(contract_id)
        if isinstance(entry, dict) and not pb_gen_str:
            e_gen = entry.get("playbook_generated_at") or entry.get("generated_at")
            pb_gen_str = str(e_gen).strip() if e_gen else None

    def _deny(reason_str: str, *, anchored: bool = False) -> Dict[str, Any]:
        return {
            "eligible": False,
            "reason": reason_str,
            "anchored_to_self": anchored,
            "quote_source": "playbook_model",
            "is_modeled": True,
            "playbook_generated_at": pb_gen_str,
            "playbook_bid": None,
            "playbook_ask": None,
            "playbook_hydrated": False,
        }

    if not isinstance(playbook, dict) or not isinstance(entry, dict):
        return _deny("missing_playbook_contract")

    req_date = str(session_date or "")[:10]
    pb_date = str(entry.get("target_session_date") or playbook.get("target_session_date") or "")[:10]
    if not req_date or pb_date != req_date:
        return _deny("session_date_mismatch")

    try:
        sp_f = float(live_spot) if live_spot is not None else float("nan")
        iv_f = float(live_iv) if live_iv is not None else float("nan")
    except (TypeError, ValueError):
        return _deny("missing_live_spot_or_iv")
    if not (math.isfinite(sp_f) and sp_f > 0.0 and math.isfinite(iv_f) and 0.0 < iv_f < 100.0):
        return _deny("missing_live_spot_or_iv")

    # Validate timestamp presence/freshness before trusting anchor match
    sp_dt = _parse_optional_ts(live_spot_ts)
    iv_dt = _parse_optional_ts(live_iv_ts)
    pb_dt = _parse_optional_ts(pb_gen_str) if pb_gen_str else None
    if max_quote_age_seconds is not None and (sp_dt is not None or iv_dt is not None):
        ref_now = _parse_optional_ts(now_dt) if now_dt is not None else datetime.now(timezone.utc)
        if sp_dt is None or iv_dt is None:
            return _deny("missing_live_spot_or_iv")
        sp_age = (ref_now - sp_dt).total_seconds()
        iv_age = (ref_now - iv_dt).total_seconds()
        if sp_age < -60.0 or iv_age < -60.0 or sp_age > float(max_quote_age_seconds) or iv_age > float(max_quote_age_seconds):
            return _deny("missing_live_spot_or_iv")

    if pb_gen_str and (
        (live_spot_ts is not None and str(live_spot_ts).strip() == pb_gen_str)
        or (live_iv_ts is not None and str(live_iv_ts).strip() == pb_gen_str)
    ):
        return _deny("anchored_to_self", anchored=True)
    if pb_dt is not None and ((sp_dt is not None and sp_dt <= pb_dt) or (iv_dt is not None and iv_dt <= pb_dt)):
        return _deny("anchored_to_self", anchored=True)

    anchor_sp = _safe_float(entry.get("anchor_spot"), 0.0)
    if anchor_sp <= 0.0:
        return _deny("invalid_anchor_spot")
    g_real = (sp_f - anchor_sp) / anchor_sp
    if abs(g_real) > float(max_abs_gap):
        return _deny("gap_exceeds_max_abs_gap")

    hyd = interpolate_opening_gap_playbook(
        playbook,
        contract_id=contract_id,
        live_spot=sp_f,
        live_iv=iv_f,
        session_date=session_date,
        max_abs_gap=max_abs_gap,
        max_abs_iv_shock=max_abs_iv_shock,
        enforce_max_entry_iv=enforce_max_entry_iv,
        live_spot_ts=live_spot_ts,
        live_iv_ts=live_iv_ts,
        now_dt=now_dt,
        max_quote_age_seconds=max_quote_age_seconds,
        require_independent_live_timestamps=False,
    )
    if hyd is None:
        # Distinguish IV shock vs entry IV breach for explicit audit diagnostics
        base_hyd = interpolate_opening_gap_playbook(
            playbook, contract_id, sp_f, iv_f, session_date, max_abs_gap=max_abs_gap
        )
        if isinstance(base_hyd, dict):
            iv_sh = base_hyd.get("iv_shock_vs_grid")
            if iv_sh is not None and abs(float(iv_sh)) > float(max_abs_iv_shock):
                return _deny("iv_shock_exceeds_max")
            max_eiv = base_hyd.get("max_entry_iv")
            if enforce_max_entry_iv and max_eiv is not None and iv_f > float(max_eiv) + 1e-9:
                return _deny("live_iv_exceeds_max_entry_iv")
        return _deny("playbook_guard_rejected")
    return hyd


# ---------------------------------------------------------------------------
# DS-7: Next-Session Sniper Battle Plan Compiler
# ---------------------------------------------------------------------------

def _read_recent_form4_clusters(discovery_db_path: Any, now_utc: datetime, limit: int = 8) -> List[Dict[str, Any]]:
    """Read-only lookup of fresh SEC Form 4 insider buying clusters from discovery.db:catalysts."""
    if not discovery_db_path:
        return []
    db_p = Path(discovery_db_path)
    if not db_p.exists():
        return []
    out: List[Dict[str, Any]] = []
    cutoff_iso = (now_utc - timedelta(days=14)).isoformat()
    try:
        with closing(sqlite3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True, timeout=3.0)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "catalysts" not in tables:
                return []
            cols = {r[1] for r in conn.execute("PRAGMA table_info(catalysts)").fetchall()}
            has_payload = "payload" in cols
            sel_p = "payload" if has_payload else "''"
            rows = conn.execute(
                f"SELECT symbol, direction, score, observed_at, {sel_p} "
                "FROM catalysts WHERE kind = 'sec_form4_cluster' AND observed_at >= ? "
                "ORDER BY score DESC, observed_at DESC LIMIT ?",
                (cutoff_iso, int(limit) * 2),
            ).fetchall()
            seen_syms: Set[str] = set()
            for sym, direction, score, obs_at, payload_raw in rows:
                s_u = str(sym or "").strip().upper()
                if not s_u or s_u in seen_syms:
                    continue
                seen_syms.add(s_u)
                headline = ""
                if payload_raw:
                    try:
                        p_obj = json.loads(payload_raw) if isinstance(payload_raw, str) else payload_raw
                        if isinstance(p_obj, dict):
                            headline = str(p_obj.get("headline") or p_obj.get("summary") or p_obj.get("title") or "")[:160]
                    except Exception:
                        headline = ""
                out.append({
                    "symbol": s_u,
                    "direction": round(_safe_float(direction, 1.0), 3),
                    "score": round(_safe_float(score, 0.0), 4),
                    "observed_at": str(obs_at or ""),
                    "headline": headline,
                })
                if len(out) >= limit:
                    break
    except Exception as exc:
        LOG.debug("compile_next_session_battle_plan Form 4 read skipped: %s", exc)
    return out


def _read_sympathy_edges_fallback(mem_db_path: Any, now_utc: datetime, limit: int = 10) -> List[Dict[str, Any]]:
    """Read-only fallback lookup of DS-2 SYMPATHY_READTHROUGH rows from trading_memory.db."""
    if not mem_db_path:
        return []
    db_p = Path(mem_db_path)
    if not db_p.exists():
        return []
    out: List[Dict[str, Any]] = []
    try:
        with closing(sqlite3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True, timeout=3.0)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "qlab_lead_lag_arbitrage" not in tables:
                return []
            cols = {r[1] for r in conn.execute("PRAGMA table_info(qlab_lead_lag_arbitrage)").fetchall()}
            st_col = "signal_type" if "signal_type" in cols else ("strategy_type" if "strategy_type" in cols else None)
            if not st_col:
                return []
            act_sel = "recommended_action" if "recommended_action" in cols else "''"
            rows = conn.execute(
                f"SELECT pair_or_asset, z_score, confidence_score, {act_sel}, timestamp "
                f"FROM qlab_lead_lag_arbitrage WHERE UPPER({st_col}) = 'SYMPATHY_READTHROUGH' "
                "ORDER BY id DESC LIMIT ?",
                (int(limit) * 3,),
            ).fetchall()
            seen_pairs: Set[str] = set()
            for pair_s, z_v, conf_v, act_s, ts_s in rows:
                if not pair_s or "->" not in str(pair_s):
                    continue
                if ts_s:
                    try:
                        if (now_utc - parse_timestamp(str(ts_s).replace(" ", "T"))).total_seconds() > 72.0 * 3600.0:
                            continue
                    except Exception:
                        pass
                parts = [p.strip().upper() for p in str(pair_s).split("->", 1) if p.strip()]
                if len(parts) != 2:
                    continue
                pk = f"{parts[0]}->{parts[1]}"
                if pk in seen_pairs:
                    continue
                seen_pairs.add(pk)
                zf = _safe_float(z_v, 0.0)
                out.append({
                    "leader": parts[0],
                    "peer": parts[1],
                    "readthrough_z": round(zf, 3),
                    "confidence": round(_safe_float(conf_v, 0.0), 1),
                    "direction": "bullish" if zf >= 0.0 else "bearish",
                    "rationale": str(act_s or "")[:140],
                })
                if len(out) >= limit:
                    break
    except Exception as exc:
        LOG.debug("compile_next_session_battle_plan sympathy fallback read skipped: %s", exc)
    return out


def _extract_sympathy_peers(sympathy_state: Any, mem_db_path: Any, now_utc: datetime, limit: int = 10) -> Tuple[List[Dict[str, Any]], int]:
    """Normalizes DS-2 `sympathy_readthrough_graph` state (supporting multiple dict/list shapes)."""
    raw_edges: List[Dict[str, Any]] = []
    if isinstance(sympathy_state, dict):
        if isinstance(sympathy_state.get("edges"), list):
            raw_edges = [e for e in sympathy_state["edges"] if isinstance(e, dict)]
        elif isinstance(sympathy_state.get("signals"), list):
            raw_edges = [e for e in sympathy_state["signals"] if isinstance(e, dict)]
        elif isinstance(sympathy_state.get("peers"), dict):
            for peer_sym, info in sympathy_state["peers"].items():
                if isinstance(info, dict):
                    raw_edges.append({"peer": peer_sym, **info})
    elif isinstance(sympathy_state, list):
        raw_edges = [e for e in sympathy_state if isinstance(e, dict)]

    norm: List[Dict[str, Any]] = []
    for e in raw_edges:
        peer = str(e.get("peer") or e.get("target") or e.get("symbol") or "").strip().upper()
        leader = str(e.get("leader") or e.get("source") or "").strip().upper()
        if not peer and "->" in str(e.get("pair_or_asset") or ""):
            parts = [p.strip().upper() for p in str(e["pair_or_asset"]).split("->", 1)]
            if len(parts) == 2:
                leader, peer = parts[0], parts[1]
        if not peer:
            continue
        rz = _safe_float(e.get("readthrough_z") if e.get("readthrough_z") is not None else e.get("z_score"), 0.0)
        norm.append({
            "leader": leader,
            "peer": peer,
            "readthrough_z": round(rz, 3),
            "weight": round(_safe_float(e.get("edge_weight") if e.get("edge_weight") is not None else e.get("weight"), 0.0), 3),
            "direction": str(e.get("direction") or ("bullish" if rz >= 0.0 else "bearish")).lower(),
            "rationale": str(e.get("rationale") or e.get("reason") or "")[:140],
        })

    if not norm:
        norm = _read_sympathy_edges_fallback(mem_db_path, now_utc, limit=limit)
    total_cnt = len(norm)
    norm.sort(key=lambda item: abs(_safe_float(item.get("readthrough_z"), 0.0)), reverse=True)
    return norm[:limit], total_cnt


def _normalize_hmm_probs(hmm_fc: Any) -> Optional[Dict[str, float]]:
    """Extracts next-session probabilities as {'BULL_EXPANSION', 'NEUTRAL_ROTATION', 'BEAR_DEFENSIVE'}."""
    if not isinstance(hmm_fc, dict):
        return None
    raw_p = hmm_fc.get("next_session_probs")
    if isinstance(raw_p, dict):
        p_bull = _safe_float(raw_p.get("BULL_EXPANSION") if raw_p.get("BULL_EXPANSION") is not None else raw_p.get("bull"), -1.0)
        p_neut = _safe_float(raw_p.get("NEUTRAL_ROTATION") if raw_p.get("NEUTRAL_ROTATION") is not None else raw_p.get("neutral"), -1.0)
        p_bear = _safe_float(raw_p.get("BEAR_DEFENSIVE") if raw_p.get("BEAR_DEFENSIVE") is not None else raw_p.get("bear"), -1.0)
    elif isinstance(raw_p, (list, tuple)) and len(raw_p) == 3:
        order = hmm_fc.get("regime_order") or ("BEAR_DEFENSIVE", "NEUTRAL_ROTATION", "BULL_EXPANSION")
        mapped = {str(k).strip().upper(): _safe_float(v, -1.0) for k, v in zip(order, raw_p)}
        p_bull = mapped.get("BULL_EXPANSION", mapped.get("BULL", -1.0))
        p_neut = mapped.get("NEUTRAL_ROTATION", mapped.get("NEUTRAL", -1.0))
        p_bear = mapped.get("BEAR_DEFENSIVE", mapped.get("BEAR", -1.0))
    else:
        return None
    if p_bull < 0.0 or p_neut < 0.0 or p_bear < 0.0:
        return None
    s = p_bull + p_neut + p_bear
    if s <= 1e-9:
        return None
    return {
        "BULL_EXPANSION": round(p_bull / s, 4),
        "NEUTRAL_ROTATION": round(p_neut / s, 4),
        "BEAR_DEFENSIVE": round(p_bear / s, 4),
    }


def compile_next_session_battle_plan(
    ledger: Any,
    mem_db_path: Any,
    discovery_db_path: Any,
    cfg: Optional[Dict[str, Any]] = None,
    now_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Compiles DS-1..DS-6 downtime artifacts into the unified `next_session_battle_plan` dossier.

    Tolerates missing/partial state keys gracefully so any subset of active engines yields a clean,
    valid JSON artifact for `control.db:state['next_session_battle_plan']` and `/widget/battle-plan`.
    """
    cfg_d = cfg if isinstance(cfg, dict) else {}
    if now_dt is None:
        now_utc = datetime.now(timezone.utc)
    elif now_dt.tzinfo is None:
        now_utc = now_dt.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_dt.astimezone(timezone.utc)
    now_ny = now_utc.astimezone(_NY_TZ)
    gen_ts = now_utc.isoformat()
    target_session_date = resolve_target_session_date(now_utc)
    # `premarket_ready` is True ONLY during the 06:45-09:30 ET pre-market window on target_session_date (clears once RTH opens!)
    premarket_ready = bool(
        now_ny.date().isoformat() == target_session_date
        and time(6, 45) <= now_ny.time() < time(9, 30)
    )

    # Read all DS-1..DS-6 & core control.db state keys defensively
    playbook = _ledger_get(ledger, "opening_gap_playbook", {}) or {}
    dossiers_raw = _ledger_get(ledger, "weekend_symbol_dossiers", {}) or {}
    sympathy_raw = _ledger_get(ledger, "sympathy_readthrough_graph", {}) or {}
    postmortem = _ledger_get(ledger, "weekly_trade_postmortem", {}) or {}
    open_gap_raw = _ledger_get(ledger, "ci_open_gap_distributions", {}) or {}
    mamba_status = _ledger_get(ledger, "mamba3_adapter_status", {}) or {}
    gpu_meta_status = _ledger_get(ledger, "gpu_meta_10d_status", {}) or {}
    bandit_status = _ledger_get(ledger, "weekend_replay_bandit_status", {}) or {}
    hmm_forecast = _ledger_get(ledger, "hmm_regime_forecast", {}) or {}
    iv_crush_raw = _ledger_get(ledger, "earnings_iv_crush_surface", {}) or {}
    opt_discovery = _ledger_get(ledger, "option_discovery", {}) or {}
    account = _ledger_get(ledger, "account", {}) or {}
    macro_regime = _ledger_get(ledger, "macro_regime", {}) or {}
    earnings_risk_map = _ledger_get(ledger, "earnings_risk_map", {}) or {}

    dossiers_map = _unwrap_symbol_map(dossiers_raw)
    open_gap_map = _unwrap_symbol_map(open_gap_raw, nested_keys=("symbols", "distributions"))
    iv_crush_map = _unwrap_symbol_map(iv_crush_raw, nested_keys=("symbols", "surface"))

    # Account financials & hard cash survival floor (Account YOUR_RH_ACCOUNT_ID ONLY)
    nav = round(max(0.0, _safe_float(account.get("equity"), 0.0)), 2)
    raw_cash = account.get("cash") if account.get("cash") is not None else account.get("buying_power")
    cash = round(max(0.0, _safe_float(raw_cash, 0.0)), 2)
    cash_floor_usd = _safe_float(cfg_d.get("cash_floor_usd"), 1000.0)
    cash_floor_frac = _safe_float(cfg_d.get("cash_floor_nav_fraction"), 0.30)
    survival_floor = round(max(cash_floor_usd, nav * cash_floor_frac), 2)

    # Assemble candidate pool for Top 5-8 Armed Setups (prefer DS-1 playbook contracts, supplement with option_discovery)
    pb_contracts = playbook.get("contracts") if isinstance(playbook, dict) and isinstance(playbook.get("contracts"), dict) else {}
    od_cands = opt_discovery.get("candidates") if isinstance(opt_discovery, dict) and isinstance(opt_discovery.get("candidates"), list) else []
    od_by_cid: Dict[str, Dict[str, Any]] = {
        str(c["contract_id"]): c for c in od_cands if isinstance(c, dict) and c.get("contract_id")
    }

    sniper_min_pop = _safe_float(cfg_d.get("sniper_min_pop"), 0.440)
    sniper_min_cal_ev = _safe_float(cfg_d.get("sniper_min_calibrated_ev_usd"), 3.00)
    armed_rows: List[Dict[str, Any]] = []
    seen_cids: Set[str] = set()

    def _build_armed_row(cid: str, pb_e: Optional[Dict[str, Any]], od_e: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        base = pb_e if isinstance(pb_e, dict) else (od_e if isinstance(od_e, dict) else None)
        if not isinstance(base, dict):
            return None
        sym = str(base.get("symbol") or (od_e or {}).get("symbol") or "").strip().upper()
        if not sym:
            return None
        doss = dossiers_map.get(sym) or {}
        if bool(doss.get("risk_veto")) or bool((od_e or {}).get("earnings_iv_crush_veto")):
            return None
        opt_type = str(base.get("type") or base.get("option_type") or (od_e or {}).get("type") or "call").strip().lower()
        strike = _safe_float(base.get("strike") or (od_e or {}).get("strike"), 0.0)
        exp_s = str(base.get("expiration") or (od_e or {}).get("expiration") or "")[:10]
        anchor_spot = _safe_float(base.get("anchor_spot") or base.get("spot") or (od_e or {}).get("spot"), 0.0)
        if pb_e is not None:
            exp_snell = _safe_float(pb_e.get("expected_open_snell_ev"), 0.0)
            trig_min = _safe_float(pb_e.get("trigger_spot_min"), anchor_spot)
            trig_max = _safe_float(pb_e.get("trigger_spot_max"), anchor_spot)
            max_iv = _safe_float(pb_e.get("max_entry_iv"), _safe_float(pb_e.get("anchor_iv"), 0.0))
            dip_px = _safe_float(pb_e.get("target_dip_intercept_px"), 0.0)
            mc_pop = _safe_float(pb_e.get("expected_open_pop"), _safe_float((od_e or {}).get("gpu_mc_pop"), 0.0))
        else:
            exp_snell = _safe_float(
                (od_e or {}).get("gpu_snell_ev")
                if (od_e or {}).get("gpu_snell_ev") is not None
                else (od_e or {}).get("gpu_pathwise_ev"),
                0.0,
            )
            trig_min = round(anchor_spot * 0.99, 4) if anchor_spot > 0.0 else 0.0
            trig_max = round(anchor_spot * 1.01, 4) if anchor_spot > 0.0 else 0.0
            max_iv = _safe_float(((od_e or {}).get("greeks") or {}).get("iv") or (od_e or {}).get("iv"), 0.0)
            dip_px = _safe_float((od_e or {}).get("maker_entry_price") or (od_e or {}).get("bid"), 0.0)
            mc_pop = _safe_float((od_e or {}).get("gpu_mc_pop"), 0.0)

        bl_pq = _safe_float((od_e or {}).get("bl_pq_edge_ratio") if (od_e or {}).get("bl_pq_edge_ratio") is not None else base.get("bl_pq_edge_ratio"), 0.0)
        cos_edge = _safe_float((od_e or {}).get("cos_smile_edge_usd") if (od_e or {}).get("cos_smile_edge_usd") is not None else base.get("cos_smile_edge_usd"), 0.0)
        doss_conv = _safe_float(doss.get("conviction") if doss.get("conviction") is not None else base.get("dossier_conviction"), 0.0)
        doss_thesis = str(doss.get("thesis") or base.get("dossier_thesis") or "")[:240]

        g_dist = open_gap_map.get(sym) or {}
        gq10 = g_dist.get("gap_q10") if g_dist.get("gap_q10") is not None else base.get("open_gap_q10")
        gq90 = g_dist.get("gap_q90") if g_dist.get("gap_q90") is not None else base.get("open_gap_q90")
        gap_band = [round(_safe_float(gq10, 0.0), 4), round(_safe_float(gq90, 0.0), 4)] if (gq10 is not None and gq90 is not None) else None
        pop_meets_floor = bool(mc_pop >= sniper_min_pop)
        exec_elig = bool(
            (od_e or {}).get("execution_eligible", False)
            or (pop_meets_floor and exp_snell >= sniper_min_cal_ev)
        )

        return {
            "contract_id": cid,
            "symbol": sym,
            "type": opt_type,
            "option_type": opt_type,
            "strike": round(strike, 4),
            "expiration": exp_s,
            "is_held": bool(base.get("is_held")),
            "in_playbook": bool(pb_e is not None),
            "pop_meets_floor": pop_meets_floor,
            "execution_eligible": exec_elig,
            "anchor_spot": round(anchor_spot, 4),
            "expected_open_snell_ev": round(exp_snell, 2),
            "trigger_spot_min": round(trig_min, 4),
            "trigger_spot_max": round(trig_max, 4),
            "trigger_spot_band": [round(trig_min, 4), round(trig_max, 4)],
            "max_entry_iv": round(max_iv, 4),
            "target_dip_intercept_px": round(dip_px, 4),
            "bl_pq_edge_ratio": round(bl_pq, 4),
            "cos_smile_edge_usd": round(cos_edge, 2),
            "gpu_mc_pop": round(mc_pop, 4),
            "dossier_conviction": round(doss_conv, 4),
            "dossier_thesis": doss_thesis,
            "open_gap_q10_q90": gap_band,
        }

    for cid, pb_e in pb_contracts.items():
        if not isinstance(pb_e, dict):
            continue
        seen_cids.add(str(cid))
        row = _build_armed_row(str(cid), pb_e, od_by_cid.get(str(cid)))
        if row is not None:
            armed_rows.append(row)

    for od_e in od_cands:
        if not isinstance(od_e, dict) or not od_e.get("contract_id"):
            continue
        cid = str(od_e["contract_id"])
        if cid in seen_cids or bool(od_e.get("cooldown_or_veto_blocked")) or bool(od_e.get("held_only_monitor")):
            continue
        seen_cids.add(cid)
        row = _build_armed_row(cid, None, od_e)
        if row is not None:
            armed_rows.append(row)

    armed_rows.sort(
        key=lambda r: (
            1 if r["in_playbook"] else 0,
            0 if r["is_held"] else 1,
            1 if r.get("pop_meets_floor") else 0,
            float(r["expected_open_snell_ev"]),
            float(r["gpu_mc_pop"]),
            abs(float(r["dossier_conviction"])),
        ),
        reverse=True,
    )
    top_armed_setups = armed_rows[:8]

    # Event Vetoes & Alerts
    imminent_earnings: List[Dict[str, Any]] = []
    if isinstance(earnings_risk_map, dict):
        for sym_e, info_e in earnings_risk_map.items():
            if not isinstance(info_e, dict):
                continue
            su = str(sym_e).strip().upper()
            days_to = info_e.get("days_to_earnings")
            days_f = _safe_float(days_to, 99.0) if days_to is not None else 99.0
            is_imm = bool(info_e.get("binary_earnings_imminent")) or (0.0 <= days_f <= 5.0)
            if not is_imm:
                continue
            ivc = iv_crush_map.get(su) or {}
            ecp = _safe_float(ivc.get("expected_iv_crush_pct"), 0.0) if ivc.get("expected_iv_crush_pct") is not None else None
            sev = str(ivc.get("crush_severity") or ("severe" if (ecp is not None and ecp >= 0.30) else ("moderate" if (ecp is not None and ecp >= 0.18) else "low"))).lower() if ivc else "unknown"
            imminent_earnings.append({
                "symbol": su,
                "earnings_date": str(info_e.get("earnings_date") or info_e.get("date") or info_e.get("latest_report_date") or "")[:10],
                "days_to_earnings": round(days_f, 1) if days_to is not None else None,
                "binary_earnings_imminent": bool(info_e.get("binary_earnings_imminent")),
                "expected_iv_crush_pct": round(ecp, 4) if ecp is not None else None,
                "crush_severity": sev,
            })
        imminent_earnings.sort(key=lambda x: (0 if x["binary_earnings_imminent"] else 1, x["days_to_earnings"] if x["days_to_earnings"] is not None else 99.0))

    dossier_risk_vetoes: List[Dict[str, Any]] = []
    fresh_dossier_count = 0
    for sym_d, d_obj in dossiers_map.items():
        if bool(d_obj.get("fresh_unpriced_catalyst")):
            fresh_dossier_count += 1
        if bool(d_obj.get("risk_veto")):
            dossier_risk_vetoes.append({
                "symbol": sym_d,
                "conviction": round(_safe_float(d_obj.get("conviction"), 0.0), 3),
                "uncertainty": round(_safe_float(d_obj.get("uncertainty"), 0.0), 3),
                "event_horizon": str(d_obj.get("event_horizon") or ""),
                "thesis": str(d_obj.get("thesis") or "")[:200],
            })
    dossier_risk_vetoes.sort(key=lambda x: abs(float(x["conviction"])), reverse=True)

    sec_form4_clusters = _read_recent_form4_clusters(discovery_db_path, now_utc, limit=8)
    top_sympathy_peers, sympathy_edge_count = _extract_sympathy_peers(sympathy_raw, mem_db_path, now_utc, limit=10)

    event_vetoes_and_alerts = {
        "imminent_earnings": imminent_earnings[:12],
        "dossier_risk_vetoes": dossier_risk_vetoes[:10],
        "sec_form4_clusters": sec_form4_clusters,
        "top_sympathy_peers": top_sympathy_peers,
    }

    # Downtime Training Status (DS-1 through DS-6)
    pb_count = int(playbook.get("contract_count") or len(pb_contracts)) if isinstance(playbook, dict) else 0
    pb_nodes = int(playbook.get("total_grid_nodes") or sum(len(v.get("nodes") or []) for v in pb_contracts.values() if isinstance(v, dict))) if isinstance(playbook, dict) else 0

    pm_dict = postmortem if isinstance(postmortem, dict) else {}
    pm_wins = [str(x)[:160] for x in (pm_dict.get("winning_patterns") or [])[:3]]
    pm_traps = [str(x)[:160] for x in (pm_dict.get("losing_traps") or [])[:3]]
    pm_lessons = [str(x)[:160] for x in (pm_dict.get("regime_lessons") or [])[:3]]
    pm_summary = pm_lessons[0] if pm_lessons else (pm_wins[0] if pm_wins else "")

    mamba_d = mamba_status if isinstance(mamba_status, dict) else {}
    promoted_horizons = list(mamba_d.get("promoted_horizons") or [])
    best_crps_gain_pct = None
    if mamba_d.get("best_crps_gain_pct") is not None:
        best_crps_gain_pct = round(_safe_float(mamba_d.get("best_crps_gain_pct"), 0.0), 3)
    else:
        horiz_map = mamba_d.get("horizons") if isinstance(mamba_d.get("horizons"), dict) else {}
        gains = [
            _safe_float(h.get("crps_gain_pct"), 0.0)
            for h in horiz_map.values()
            if isinstance(h, dict) and h.get("crps_gain_pct") is not None
        ]
        if gains:
            best_crps_gain_pct = round(max(gains), 3)

    gpu_meta_d = gpu_meta_status if isinstance(gpu_meta_status, dict) else {}
    bandit_d = bandit_status if isinstance(bandit_status, dict) else {}
    hmm_d = hmm_forecast if isinstance(hmm_forecast, dict) else {}
    hmm_next_probs = _normalize_hmm_probs(hmm_d)
    hmm_shift_prob = (
        round(max(0.0, min(1.0, _safe_float(hmm_d.get("early_regime_shift_prob"), 0.0))), 4)
        if hmm_d.get("early_regime_shift_prob") is not None
        else None
    )
    severe_iv_syms = sorted([
        s_iv for s_iv, v_iv in iv_crush_map.items()
        if str(v_iv.get("crush_severity") or "").lower() == "severe"
        or _safe_float(v_iv.get("expected_iv_crush_pct"), 0.0) >= 0.30
    ])

    downtime_training_status = {
        "ds1_gap_playbook": {
            "ready": pb_count > 0,
            "target_session_date": str(playbook.get("target_session_date") or "")[:10] if isinstance(playbook, dict) else "",
            "contract_count": pb_count,
            "total_grid_nodes": pb_nodes,
            "generated_at": playbook.get("generated_at") if isinstance(playbook, dict) else None,
        },
        "ds2_llm_intelligence": {
            "ready": len(dossiers_map) > 0 or bool(pm_dict),
            "dossier_count": len(dossiers_map),
            "fresh_catalyst_count": fresh_dossier_count,
            "sympathy_edge_count": sympathy_edge_count,
            "postmortem_week": pm_dict.get("week_key") or pm_dict.get("last_postmortem_week_key"),
            "postmortem_summary": pm_summary,
            "updated_at": (dossiers_raw.get("updated_at") if isinstance(dossiers_raw, dict) else None) or pm_dict.get("updated_at"),
        },
        "ds3_mamba3_adapter": {
            "ready": bool(mamba_d) or len(open_gap_map) > 0,
            "promoted_horizons": promoted_horizons,
            "best_crps_gain_pct": best_crps_gain_pct,
            "analog_daily_windows": int(_safe_float(mamba_d.get("analog_daily_windows"), 0)),
            "analog_intraday_windows": int(_safe_float(mamba_d.get("analog_intraday_windows"), 0)),
            "open_gap_symbol_count": len(open_gap_map),
            "updated_at": mamba_d.get("updated_at") or (open_gap_raw.get("updated_at") if isinstance(open_gap_raw, dict) else None),
        },
        "ds4_gpu_meta_10d": {
            "ready": bool(gpu_meta_d),
            "promoted": bool(gpu_meta_d.get("promoted")),
            "active_kind": str(gpu_meta_d.get("active_kind") or gpu_meta_d.get("kind") or "linear_10d"),
            "cpcv_brier": round(_safe_float(gpu_meta_d.get("cpcv_brier"), 0.0), 5) if gpu_meta_d.get("cpcv_brier") is not None else None,
            "linear_brier": round(_safe_float(gpu_meta_d.get("linear_brier") or gpu_meta_d.get("active_brier"), 0.0), 5) if (gpu_meta_d.get("linear_brier") is not None or gpu_meta_d.get("active_brier") is not None) else None,
            "cpcv_top_decile_net_return": round(_safe_float(gpu_meta_d.get("cpcv_top_decile_net_return"), 0.0), 5) if gpu_meta_d.get("cpcv_top_decile_net_return") is not None else None,
            "updated_at": gpu_meta_d.get("updated_at"),
        },
        "ds5_bandit_replay": {
            "ready": bool(bandit_d),
            "warm_started": bool(bandit_d.get("warm_started") or bandit_d.get("warm_start_applied")),
            "dsr_passed": bool(bandit_d["dsr_passed"]) if ("dsr_passed" in bandit_d and bandit_d["dsr_passed"] is not None) else None,
            "gate_reason": str(bandit_d.get("gate_reason") or ""),
            "warm_start_tag": bandit_d.get("warm_start_tag") or bandit_d.get("version_tag"),
            "dsr": round(_safe_float(bandit_d.get("dsr") if bandit_d.get("dsr") is not None else bandit_d.get("deflated_sharpe_ratio"), 0.0), 4) if (bandit_d.get("dsr") is not None or bandit_d.get("deflated_sharpe_ratio") is not None) else None,
            "replayed_trajectories": int(_safe_float(bandit_d.get("replayed_trajectories") or bandit_d.get("n_trajectories"), 0)),
            "updated_at": bandit_d.get("updated_at"),
        },
        "ds6_hmm_and_iv_crush": {
            "ready": bool(hmm_d) or len(iv_crush_map) > 0,
            "current_state": str(hmm_d.get("current_state") or ""),
            "converged": bool(hmm_d["converged"]) if ("converged" in hmm_d and hmm_d["converged"] is not None) else None,
            "non_degenerate": bool(hmm_d["non_degenerate"]) if ("non_degenerate" in hmm_d and hmm_d["non_degenerate"] is not None) else None,
            "next_session_probs": hmm_next_probs,
            "early_regime_shift_prob": hmm_shift_prob,
            "iv_crush_symbol_count": len(iv_crush_map),
            "severe_iv_crush_symbols": severe_iv_syms[:12],
            "updated_at": hmm_d.get("updated_at") or (iv_crush_raw.get("updated_at") if isinstance(iv_crush_raw, dict) else None),
        },
    }

    macro_d = macro_regime if isinstance(macro_regime, dict) else {}
    return {
        "schema_version": BATTLE_PLAN_SCHEMA_VERSION,
        "account_number": str(cfg_d.get("account_number") or "YOUR_RH_ACCOUNT_ID"),
        "target_session_date": target_session_date,
        "generated_at": gen_ts,
        "premarket_ready": premarket_ready,
        "premarket_brief_ready": premarket_ready,
        "nav": nav,
        "cash": cash,
        "survival_floor": survival_floor,
        "macro_regime": {
            "regime": str(macro_d.get("regime") or "NEUTRAL_ROTATION"),
            "p_bull": round(_safe_float(macro_d.get("p_bull"), 0.0), 4),
            "p_neutral": round(_safe_float(macro_d.get("p_neutral"), 0.0), 4),
            "p_bear": round(_safe_float(macro_d.get("p_bear"), 0.0), 4),
            "hmm_early_shift_prob": round(
                _safe_float(
                    macro_d.get("hmm_early_shift_prob") if macro_d.get("hmm_early_shift_prob") is not None else hmm_shift_prob,
                    0.0,
                ),
                4,
            ),
        },
        "top_armed_setups": top_armed_setups,
        "event_vetoes_and_alerts": event_vetoes_and_alerts,
        "weekly_postmortem": {
            "week_key": pm_dict.get("week_key") or pm_dict.get("last_postmortem_week_key"),
            "winning_patterns": pm_wins,
            "losing_traps": pm_traps,
            "regime_lessons": pm_lessons,
        },
        "downtime_training_status": downtime_training_status,
    }
