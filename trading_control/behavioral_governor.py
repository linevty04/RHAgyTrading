"""
Behavioral Anti-Tilt Discipline, 6-Factor Confluence Matrix, SOTA-5 Decorrelated LLR Fusion,
Regime-Adaptive Discounted Contextual LinTS Bandit, and Apex Super-Confluence Engine.

Provides pure, deterministic, institutional-grade entry confluence and behavioral risk
throttling grounded in live execution history:
1. Anti-Tilt Governor: detects intraday loss streaks / drawdowns and enforces cluster
   cooling-off periods (unifying IREN/WULF/all peers under `crypto_miners_beta`) and
   progressive risk step-downs (`NORMAL` -> `CAUTION` -> `CAPITAL_PRESERVATION`).
2. All-In 1-Day Break-Even Move Convexity Efficiency Gate (fail-closed on zero 1d sigma).
3. 6-Factor Option Confluence Matrix + SOTA-5 Mutual-Information-Decorrelated Log-Likelihood
   Ratio (LLR) Evidence Fusion across 6 orthogonal channels:
   (`mamba3_bl_pq`, `news_nlp`, `osint_radar`, `gpu_snell_ev`, `l2_microstructure`, `tape_lead_lag`).
4. SOTA-5 Regime-Conditioned Discounted Ridge Contextual Thompson-Sampling Bandit (`ContextualLinTSBandit`)
   persisted in `trading_memory.db:bandit_meta_state`, producing regime-adaptive signal weights
   and epistemic-uncertainty-shrunk `bandit_kelly_mult` in `[0.75, 1.25]`.
5. Apex Super-Confluence Boost: when News/NLP + OSINT + GPU Simulations + Mamba-3 CI
   all align in the same direction with zero contradictions, unlocks bigger safe sizing
   (`apex_size_mult` up to `1.35x`, strictly bounded inside cash floor / FINRA 4210 limits)
   and faster Stage-1 maker execution (`bid + 0.45 * spread`, `15s` TTL).
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from zoneinfo import ZoneInfo

from .portfolio_greeks import CRYPTO_MINERS_BETA_CLUSTER, CRYPTO_MINERS_BETA_SYMBOLS
from .types import parse_timestamp, utcnow

BANDIT_FEATURE_NAMES: Tuple[str, ...] = (
    "mamba3_bl_pq",
    "news_nlp",
    "osint_radar",
    "gpu_snell_ev",
    "l2_microstructure",
    "tape_lead_lag",
)

BANDIT_REGIMES: Tuple[str, ...] = (
    "BULL_EXPANSION",
    "NEUTRAL_ROTATION",
    "BEAR_DEFENSIVE",
)

# Mild shrinkage cross-channel correlation matrix for MI-decorrelated LLR evidence fusion.
# Order matches BANDIT_FEATURE_NAMES:
#   0: mamba3_bl_pq, 1: news_nlp, 2: osint_radar, 3: gpu_snell_ev, 4: l2_microstructure, 5: tape_lead_lag
_LLR_CHANNEL_CORR: Tuple[Tuple[float, ...], ...] = (
    (1.00, 0.10, 0.05, 0.25, 0.12, 0.20),
    (0.10, 1.00, 0.18, 0.15, 0.15, 0.22),
    (0.05, 0.18, 1.00, 0.08, 0.05, 0.10),
    (0.25, 0.15, 0.08, 1.00, 0.15, 0.18),
    (0.12, 0.15, 0.05, 0.15, 1.00, 0.28),
    (0.20, 0.22, 0.10, 0.18, 0.28, 1.00),
)

_DEFAULT_CHANNEL_PRIORS: Dict[str, Tuple[float, ...]] = {
    "BULL_EXPANSION": (0.45, 0.35, 0.25, 0.40, 0.35, 0.35),
    "NEUTRAL_ROTATION": (0.50, 0.40, 0.30, 0.45, 0.35, 0.25),
    "BEAR_DEFENSIVE": (0.45, 0.45, 0.30, 0.45, 0.40, 0.35),
}


def _finite(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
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


def _normalize_bandit_regime(regime: Optional[Any]) -> str:
    if isinstance(regime, Mapping):
        raw = str(regime.get("regime") or "").strip().upper()
        if not raw:
            if bool(regime.get("is_bullish")):
                return "BULL_EXPANSION"
            if bool(regime.get("is_bearish")):
                return "BEAR_DEFENSIVE"
            return "NEUTRAL_ROTATION"
    else:
        raw = str(regime or "").strip().upper()
    if raw.startswith("BULL"):
        return "BULL_EXPANSION"
    if raw.startswith("BEAR"):
        return "BEAR_DEFENSIVE"
    return "NEUTRAL_ROTATION"


def _safe_logit(p: float, lo: float = 0.05, hi: float = 0.95) -> float:
    pc = max(lo, min(hi, float(p)))
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    xc = max(-12.0, min(12.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def compute_option_convexity_efficiency(
    *,
    spot: float,
    iv: float,
    delta: float,
    bid: float,
    ask: float,
    gamma: float = 0.0,
    theta: float = 0.0,
    net_nlp: float = 0.0,
    min_iv: float = 0.25,
    catalyst_min_iv: float = 0.20,
    max_spread_to_1d_sigma: float = 0.35,
    max_all_in_be_ratio: float = 0.45,
    allow_tight_etf_convexity: bool = False,
    is_safe_haven_call_in_bear: bool = False,
    option_type: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluates All-In 1-Day Break-Even Move Convexity Efficiency so spread + daily theta drag
    cannot structurally overwhelm realistic 1-day Delta + Gamma option movement:

        all_in_be_ratio = (spread_$ + |theta_daily|) / (|delta|*S*sigma_1d*100 + 0.5*gamma*(S*sigma_1d)^2*100) <= 0.45

    Fail-closed: returns `passed=False` whenever `opt_1d_sigma_usd <= 0` (missing/zero spot, IV, or delta).
    When `allow_tight_etf_convexity=True`, admits ultra-tight `$0.01`-wide high-liquidity ETFs and
    `BEAR_DEFENSIVE` safe-haven `TLT` calls when their all-in break-even ratio is clean, while
    strictly blocking `TLT` puts, `O`, and `XLF` spread/low-IV traps.
    """
    s_v = max(0.0, _finite(spot, 0.0))
    iv_v = max(0.0, _finite(iv, 0.0))
    raw_d = _finite(delta, 0.0)
    abs_d = abs(raw_d)
    g_v = max(0.0, _finite(gamma, 0.0))
    th_raw = _finite(theta, 0.0)
    theta_daily_usd = abs(min(0.0, th_raw)) * 100.0
    b_v = max(0.0, _finite(bid, 0.0))
    a_v = max(b_v, _finite(ask, b_v))
    mid_v = 0.5 * (b_v + a_v) if a_v > 0 else 0.0
    spread_px = max(0.0, a_v - b_v)
    spread_usd = spread_px * 100.0
    spread_frac = (spread_px / max(mid_v, 0.01)) if mid_v > 0 else 1.0

    sigma_1d_px = (s_v * (iv_v / math.sqrt(252.0))) if (s_v > 0.0 and iv_v > 0.0) else 0.0
    opt_1d_sigma_usd = (abs_d * sigma_1d_px * 100.0) if (sigma_1d_px > 0.0 and abs_d > 0.0) else 0.0
    gamma_1d_usd = (0.5 * g_v * (sigma_1d_px ** 2) * 100.0) if (sigma_1d_px > 0.0 and g_v > 0.0) else 0.0
    opt_1d_move_usd = opt_1d_sigma_usd + gamma_1d_usd

    spread_to_sigma = (spread_usd / opt_1d_sigma_usd) if opt_1d_sigma_usd > 1e-4 else 9.99
    all_in_cost_usd = spread_usd + theta_daily_usd
    all_in_be_ratio = (all_in_cost_usd / opt_1d_move_usd) if opt_1d_move_usd > 1e-4 else 9.99

    ot_l = str(option_type or "").strip().lower()
    is_put = ot_l.startswith("p") or (not ot_l and raw_d < 0.0)

    eff_min_iv = float(catalyst_min_iv) if (abs(_finite(net_nlp, 0.0)) >= 0.70 and spread_frac <= 0.025) else float(min_iv)
    iv_ok = iv_v >= eff_min_iv

    # Tight $0.01 high-liquidity ETF / BEAR_DEFENSIVE safe-haven TLT call relief
    tight_etf_relief = False
    if bool(allow_tight_etf_convexity) and not iv_ok and opt_1d_sigma_usd > 1e-4:
        if bool(is_safe_haven_call_in_bear) and not is_put:
            if iv_v >= 0.10 and spread_px <= 0.02 + 1e-6 and spread_frac <= 0.025 and all_in_be_ratio <= float(max_all_in_be_ratio):
                tight_etf_relief = True
        elif spread_px <= 0.015 + 1e-6 and spread_frac <= 0.015 and iv_v >= 0.14:
            if all_in_be_ratio <= float(max_all_in_be_ratio) and spread_to_sigma <= 0.15:
                tight_etf_relief = True
    if tight_etf_relief:
        iv_ok = True

    # Strictly fail-closed when opt_1d_sigma_usd <= 0 (fixes L76 fail-open defect)
    sigma_valid = opt_1d_sigma_usd > 1e-4
    has_second_order_or_theta = (theta_daily_usd > 0.0) or (g_v > 0.0)
    if not sigma_valid:
        ratio_ok = False
    elif has_second_order_or_theta:
        ratio_ok = (all_in_be_ratio <= float(max_all_in_be_ratio)) and (spread_to_sigma <= float(max_spread_to_1d_sigma))
    else:
        ratio_ok = spread_to_sigma <= float(max_spread_to_1d_sigma)

    passed = bool(iv_ok and sigma_valid and ratio_ok)
    reason = "ok"
    if not sigma_valid:
        reason = f"invalid_zero_1d_sigma(spot={s_v:.2f},iv={iv_v:.2f},delta={abs_d:.2f})"
    elif not iv_ok:
        reason = f"low_iv_convexity_trap(iv={iv_v:.2f}<{eff_min_iv:.2f})"
    elif not ratio_ok:
        if has_second_order_or_theta and all_in_be_ratio > float(max_all_in_be_ratio):
            reason = (
                f"all_in_be_exceeds_1d_move(cost=${all_in_cost_usd:.2f}/move1d=${opt_1d_move_usd:.2f}="
                f"{all_in_be_ratio:.2f}>{float(max_all_in_be_ratio):.2f})"
            )
        else:
            reason = f"spread_exceeds_1d_sigma(spr=${spread_usd:.2f}/sig1d=${opt_1d_sigma_usd:.2f}={spread_to_sigma:.2f})"

    return {
        "passed": passed,
        "reason": reason,
        "iv": round(iv_v, 4),
        "opt_1d_sigma_usd": round(opt_1d_sigma_usd, 2),
        "opt_1d_move_usd": round(opt_1d_move_usd, 2),
        "spread_usd": round(spread_usd, 2),
        "theta_daily_usd": round(theta_daily_usd, 2),
        "all_in_cost_usd": round(all_in_cost_usd, 2),
        "spread_to_1d_sigma": round(spread_to_sigma, 4),
        "all_in_be_ratio": round(all_in_be_ratio, 4),
        "tight_etf_relief": tight_etf_relief,
    }


def compute_decorrelated_llr_confluence(
    *,
    option_type: str,
    macro_regime: Optional[Mapping[str, Any]] = None,
    l2_obi: Optional[float] = None,
    vpin: Optional[float] = None,
    fp_drift: Optional[float] = None,
    price_hurst_dfa: Optional[float] = None,
    net_nlp: float = 0.0,
    osint_bias: Optional[float] = None,
    osint_confidence: Optional[float] = None,
    osint_risk_veto: bool = False,
    ci_signal: Optional[Mapping[str, Any]] = None,
    bl_pq_edge_ratio: Optional[float] = None,
    ci_multi_horizon_coherence: Optional[float] = None,
    cmar_option_win_rate: Optional[float] = None,
    snell_ev: Optional[float] = None,
    gpu_mc_pop: Optional[float] = None,
    gpu_pathwise_ev: Optional[float] = None,
    t0_cont_edge: Optional[float] = None,
    underlying_r1: Optional[float] = None,
    vwap_deviation: Optional[float] = None,
    lead_lag_bias: Optional[float] = None,
    is_safe_haven: bool = False,
    channel_weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """
    SOTA-5 Mutual-Information-Decorrelated Log-Likelihood Ratio (LLR) Cross-Modal Evidence Fusion.

    Fuses 6 orthogonal alpha channels:
      1. `mamba3_bl_pq`: Mamba-3 Multi-Horizon Coherence + Rank-IC + Calibrated Prob + Breeden-Litzenberger P/Q + CMAR WR
      2. `news_nlp`: LLM/Wire Catalyst Surprise
      3. `osint_radar`: SEC Form 4 / 8-K / XBRL / Federal Award / CISA
      4. `gpu_snell_ev`: GPU Snell-Envelope EV / Pathwise EV / POP / t=0 Continuation Edge / FP Drift + DFA Hurst
      5. `l2_microstructure`: Live Level-2 OBI-5 / OFI / VPIN toxicity adjustment
      6. `tape_lead_lag`: Intraday r1 / VWAP Deviation / Sector ETF Lead-Lag Propagation / Macro Regime

    Applies intra-channel redundancy dampening and cross-channel correlation decorrelation
    so correlated signals cannot double-count while independent confirmations compound log-odds.
    """
    ot = str(option_type or "call").strip().lower()
    is_call = not ot.startswith("p")
    side = 1.0 if is_call else -1.0
    eff_macro_side = -side if is_safe_haven else side

    # Channel 1: Mamba-3 Multi-Horizon + Breeden-Litzenberger P/Q + CMAR Option Win Rate
    ch1_parts: List[float] = []
    if isinstance(ci_signal, Mapping) and ci_signal:
        rk = _finite(ci_signal.get("ci_rank_score"), 0.0)
        rw = max(0.0, min(0.45, _finite(ci_signal.get("rank_weight"), 0.0)))
        dw = max(0.0, min(1.0, _finite(ci_signal.get("directional_weight"), 0.0)))
        if dw <= 0.0 and (
            _finite(ci_signal.get("brier_skill"), -1.0) > 0.0
            or _finite(ci_signal.get("platt_brier_skill"), -1.0) > 0.0
        ):
            eff_w = _finite(ci_signal.get("effective_weight"), 0.0)
            dw = max(0.0, min(1.0, eff_w if eff_w > 0.0 else 0.25))
        if rw > 0.0 and abs(rk) > 1e-6:
            ch1_parts.append(1.4 * math.tanh((rk * side) / 0.85) * min(1.0, rw / 0.25))
        cal_p = _finite_opt(
            ci_signal.get("calibrated_continuation_prob")
            if ci_signal.get("calibrated_continuation_prob") is not None
            else ci_signal.get("continuation_prob")
        )
        if dw > 0.0 and cal_p is not None:
            ch1_parts.append(max(-1.8, min(1.8, _safe_logit(cal_p) * side * min(1.0, dw / 0.30))))
        if ci_multi_horizon_coherence is None and ci_signal.get("ci_multi_horizon_coherence") is not None:
            ci_multi_horizon_coherence = _finite_opt(ci_signal.get("ci_multi_horizon_coherence"))

    mhc_v = _finite_opt(ci_multi_horizon_coherence)
    if mhc_v is not None and abs(mhc_v) > 1e-6:
        ch1_parts.append(1.45 * math.tanh((mhc_v * side) / 0.55))

    bl_v = _finite_opt(bl_pq_edge_ratio)
    if bl_v is not None and abs(bl_v) > 1e-6:
        if bl_v > 1.0:
            # Legacy P/Q density-ratio convention (> 1.0 implies positive physical edge, e.g., 1.35)
            ch1_parts.append(max(-1.8, min(1.8, 1.35 * math.log(min(3.0, bl_v)))))
        else:
            # Live options_worker signed excess-edge convention in [-1.0, +1.0] centered at 0.0
            ch1_parts.append(max(-1.8, min(1.8, 1.65 * math.tanh(bl_v / 0.35))))

    cmar_wr_v = _finite_opt(cmar_option_win_rate)
    if cmar_wr_v is not None and 0.0 < cmar_wr_v < 1.0:
        ch1_parts.append(max(-1.4, min(1.4, 0.85 * _safe_logit(cmar_wr_v, lo=0.15, hi=0.85))))

    if ch1_parts:
        llr_mamba = sum(ch1_parts) / math.sqrt(1.0 + 0.45 * max(0, len(ch1_parts) - 1))
    else:
        llr_mamba = 0.0
    llr_mamba = max(-2.5, min(2.5, llr_mamba))

    # Channel 2: News / NLP Surprise
    nlp_v = _finite(net_nlp, 0.0)
    llr_nlp = 1.80 * math.tanh((nlp_v * side) / 0.65) if abs(nlp_v) > 1e-6 else 0.0
    llr_nlp = max(-2.2, min(2.2, llr_nlp))

    # Channel 3: OSINT Radar (Form 4 / SEC / CISA / Federal Award)
    osint_v = _finite_opt(osint_bias)
    osint_conf = max(0.35, min(1.0, _finite(osint_confidence, 0.50)))
    if bool(osint_risk_veto):
        llr_osint = -2.50
    elif osint_v is not None and abs(osint_v) > 1e-6:
        llr_osint = 1.55 * math.tanh((osint_v * side) / 0.20) * osint_conf
    else:
        llr_osint = 0.0
    llr_osint = max(-2.5, min(2.0, llr_osint))

    # Channel 4: GPU Snell-Envelope EV / Pathwise EV / POP / t=0 Continuation / FP Drift + DFA Hurst
    ch4_parts: List[float] = []
    snell_v = _finite_opt(snell_ev)
    pw_v = _finite_opt(gpu_pathwise_ev)
    if snell_v is not None:
        ch4_parts.append(1.50 * math.tanh(snell_v / 8.0))
    elif pw_v is not None:
        ch4_parts.append(1.30 * math.tanh(pw_v / 7.5))
    pop_v = _finite_opt(gpu_mc_pop)
    if pop_v is not None and 0.0 < pop_v < 1.0:
        ch4_parts.append(max(-1.5, min(1.5, 1.15 * _safe_logit(pop_v, lo=0.10, hi=0.90))))
    t0_v = _finite_opt(t0_cont_edge)
    if t0_v is not None:
        ch4_parts.append(1.10 * math.tanh(t0_v / 4.0))
    fp_v = _finite_opt(fp_drift)
    if fp_v is not None and abs(fp_v) > 1e-6:
        ch4_parts.append(0.90 * math.tanh((fp_v * side) / 0.08))
    if ch4_parts:
        llr_gpu = sum(ch4_parts) / math.sqrt(1.0 + 0.45 * max(0, len(ch4_parts) - 1))
        dfa_h = _finite_opt(price_hurst_dfa)
        if dfa_h is not None and dfa_h >= 0.56 and llr_gpu > 0.0:
            llr_gpu *= 1.12
    else:
        llr_gpu = 0.0
    llr_gpu = max(-2.5, min(2.5, llr_gpu))

    # Channel 5: L2 Orderbook Microstructure (OBI-5 + VPIN toxicity)
    l2_v = _finite_opt(l2_obi)
    vpin_v = _finite_opt(vpin)
    if l2_v is not None and abs(l2_v) > 1e-6:
        llr_l2 = 1.60 * math.tanh((l2_v * side) / 0.25)
        if vpin_v is not None and vpin_v > 0.70 and llr_l2 > 0.0:
            # High order-flow toxicity dampens optimistic L2 imbalance
            llr_l2 *= max(0.45, 1.0 - 1.5 * (vpin_v - 0.70))
    else:
        llr_l2 = 0.0
    llr_l2 = max(-2.0, min(2.0, llr_l2))

    # Channel 6: Intraday Tape + Sector ETF Lead-Lag Propagation + Macro Regime
    ch6_parts: List[float] = []
    r1_v = _finite_opt(underlying_r1)
    if r1_v is not None and abs(r1_v) > 1e-6:
        ch6_parts.append(1.15 * math.tanh((r1_v * side) / 0.015))
    vwap_v = _finite_opt(vwap_deviation)
    if vwap_v is not None and abs(vwap_v) > 1e-6:
        ch6_parts.append(0.95 * math.tanh((vwap_v * side) / 0.010))
    ll_v = _finite_opt(lead_lag_bias)
    if ll_v is not None and abs(ll_v) > 1e-6:
        ch6_parts.append(1.25 * math.tanh((ll_v * side) / 0.35))
    reg_dict = macro_regime if isinstance(macro_regime, Mapping) else {}
    reg_name = str(reg_dict.get("regime") or "").upper()
    if bool(reg_dict.get("is_bullish")) or reg_name.startswith("BULL"):
        ch6_parts.append(0.75 if eff_macro_side > 0 else -0.75)
    elif bool(reg_dict.get("is_bearish")) or reg_name.startswith("BEAR"):
        ch6_parts.append(0.75 if eff_macro_side < 0 else -0.75)
    if ch6_parts:
        llr_tape = sum(ch6_parts) / math.sqrt(1.0 + 0.40 * max(0, len(ch6_parts) - 1))
    else:
        llr_tape = 0.0
    llr_tape = max(-2.2, min(2.2, llr_tape))

    raw_vec = [llr_mamba, llr_nlp, llr_osint, llr_gpu, llr_l2, llr_tape]
    channel_llrs = {name: round(val, 4) for name, val in zip(BANDIT_FEATURE_NAMES, raw_vec)}

    # Cross-channel MI decorrelation using shrinkage correlation matrix across active channels
    weights_used: Dict[str, float] = {}
    active_idxs = [i for i, v in enumerate(raw_vec) if abs(v) > 1e-6]
    llr_total = 0.0
    corr_sum = 0.0
    for i, name in enumerate(BANDIT_FEATURE_NAMES):
        base_w = max(0.25, min(2.0, _finite((channel_weights or {}).get(name), 1.0))) if channel_weights else 1.0
        if i in active_idxs:
            # Effective independent weight inversely proportional to total cross-channel correlation load
            redundancy = sum(abs(_LLR_CHANNEL_CORR[i][j]) for j in active_idxs)
            eff_w = base_w / math.sqrt(max(1.0, redundancy))
            llr_total += eff_w * raw_vec[i]
            corr_sum += redundancy
            weights_used[name] = round(eff_w, 4)
        else:
            weights_used[name] = round(base_w, 4)

    n_act = len(active_idxs)
    effective_dof = (float(n_act * n_act) / corr_sum) if (n_act > 0 and corr_sum > 1e-9) else 0.0
    posterior_prob = _sigmoid(llr_total)
    ortho_conf = sum(1 for v in raw_vec if v >= 0.25)
    ortho_contra = sum(1 for v in raw_vec if v <= -0.35)

    return {
        "llr_total": round(llr_total, 4),
        "posterior_prob": round(posterior_prob, 4),
        "channel_llrs": channel_llrs,
        "feature_vector": [round(v, 4) for v in raw_vec],
        "effective_dof": round(effective_dof, 3),
        "orthogonal_confirmations": ortho_conf,
        "orthogonal_contradictions": ortho_contra,
        "channel_weights_used": weights_used,
    }


# ==============================================================================
# SOTA-5: Regime-Adaptive Discounted Ridge Contextual Thompson-Sampling Bandit
# ==============================================================================

def ensure_bandit_table(conn: sqlite3.Connection) -> None:
    """Non-destructively ensures `bandit_meta_state` exists in `trading_memory.db`."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS bandit_meta_state (
            regime TEXT PRIMARY KEY,
            dim INTEGER NOT NULL,
            feature_names_json TEXT NOT NULL,
            a_matrix_json TEXT NOT NULL,
            b_vector_json TEXT NOT NULL,
            n_obs INTEGER NOT NULL DEFAULT 0,
            n_eff REAL NOT NULL DEFAULT 0.0,
            discount_gamma REAL NOT NULL DEFAULT 0.97,
            ridge_lambda REAL NOT NULL DEFAULT 2.0,
            reward_mean REAL NOT NULL DEFAULT 0.0,
            reward_var REAL NOT NULL DEFAULT 1.0,
            warm_start_tag TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL
        )
        """
    )
    cols = {r[1] for r in conn.execute("PRAGMA table_info(bandit_meta_state)").fetchall()}
    if "warm_start_tag" not in cols:
        conn.execute("ALTER TABLE bandit_meta_state ADD COLUMN warm_start_tag TEXT NOT NULL DEFAULT ''")


class ContextualLinTSBandit:
    """
    Regime-Conditioned Discounted Ridge Contextual Thompson-Sampling Bandit (`LinTS`).

    Persists sufficient statistics `(A_r, b_r, n_obs, n_eff, reward_mean, reward_var)` per
    macro regime (`BULL_EXPANSION`, `NEUTRAL_ROTATION`, `BEAR_DEFENSIVE`) into
    `trading_memory.db:bandit_meta_state`.

    - Learns which orthogonal signal channels deliver the highest net risk-adjusted payoff
      within each market regime.
    - Exponentially discounts older observations (`discount_gamma = 0.97`) while anchoring
      towards the SPD Ridge prior (`ridge_lambda * I_d`) so `A_r` never degrades or becomes singular.
    - Returns regime-adaptive normalized signal weights (`get_regime_weights`) and an
      epistemic-uncertainty-shrunk Kelly multiplier (`bandit_kelly_mult` strictly in `[0.75, 1.25]`).
    """

    def __init__(
        self,
        mem_db_path: Optional[Union[str, Path]] = None,
        *,
        discount_gamma: float = 0.97,
        ridge_lambda: float = 2.0,
        exploration_alpha: float = 0.35,
        seed: Optional[int] = None,
    ):
        import numpy as np

        self.mem_db_path = Path(mem_db_path) if mem_db_path is not None else None
        self.dim = len(BANDIT_FEATURE_NAMES)
        self.feature_names = BANDIT_FEATURE_NAMES
        self.discount_gamma = max(0.80, min(0.999, float(discount_gamma)))
        self.ridge_lambda = max(0.25, float(ridge_lambda))
        self.exploration_alpha = max(0.05, min(2.0, float(exploration_alpha)))
        self._rng = np.random.default_rng(seed)
        self._state: Dict[str, Dict[str, Any]] = {}
        for reg in BANDIT_REGIMES:
            self._state[reg] = self._init_regime_state(reg)
        if self.mem_db_path is not None:
            self.reload()

    def _init_regime_state(self, regime: str) -> Dict[str, Any]:
        import numpy as np

        reg = _normalize_bandit_regime(regime)
        prior_theta = np.asarray(_DEFAULT_CHANNEL_PRIORS.get(reg, (0.40,) * self.dim), dtype=np.float64)
        a_mat = self.ridge_lambda * np.eye(self.dim, dtype=np.float64)
        b_vec = self.ridge_lambda * prior_theta
        return {
            "A": a_mat,
            "b": b_vec,
            "n_obs": 0,
            "n_eff": 0.0,
            "reward_mean": 0.0,
            "reward_var": 1.0,
            "warm_start_tag": "",
            "updated_at": utcnow(),
        }

    def _context_to_vec(self, context: Union[Mapping[str, Any], Sequence[float]]) -> Any:
        import numpy as np

        if isinstance(context, Mapping):
            if "channel_llrs" in context and isinstance(context["channel_llrs"], Mapping):
                src = context["channel_llrs"]
                vals = [_finite(src.get(name), 0.0) for name in self.feature_names]
            elif "feature_vector" in context and isinstance(context["feature_vector"], (list, tuple)):
                fv = list(context["feature_vector"])[: self.dim]
                vals = [_finite(v, 0.0) for v in fv] + [0.0] * max(0, self.dim - len(fv))
            else:
                vals = [_finite(context.get(name), 0.0) for name in self.feature_names]
        else:
            seq = list(context or ())[: self.dim]
            vals = [_finite(v, 0.0) for v in seq] + [0.0] * max(0, self.dim - len(seq))
        arr = np.asarray(vals, dtype=np.float64)
        return np.clip(arr, -3.0, 3.0)

    def reload(self) -> None:
        """Loads persisted regime states from `trading_memory.db:bandit_meta_state` if present."""
        import numpy as np

        if self.mem_db_path is None or not self.mem_db_path.is_file():
            return
        try:
            with closing(sqlite3.connect(f"file:{self.mem_db_path.as_posix()}?mode=ro", uri=True, timeout=15.0)) as conn:
                conn.execute("PRAGMA busy_timeout=15000;")
                tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bandit_meta_state'"
                ).fetchone()
                if not tbl:
                    return
                cols = {r[1] for r in conn.execute("PRAGMA table_info(bandit_meta_state)").fetchall()}
                has_ws_tag = "warm_start_tag" in cols
                sel_cols = (
                    "regime, dim, a_matrix_json, b_vector_json, n_obs, n_eff, "
                    "reward_mean, reward_var, warm_start_tag, updated_at"
                    if has_ws_tag
                    else "regime, dim, a_matrix_json, b_vector_json, n_obs, n_eff, "
                    "reward_mean, reward_var, '' AS warm_start_tag, updated_at"
                )
                rows = conn.execute(f"SELECT {sel_cols} FROM bandit_meta_state").fetchall()
                for reg_s, dim_i, a_j, b_j, n_obs, n_eff, r_mean, r_var, ws_tag, upd in rows:
                    if int(dim_i or 0) != self.dim:
                        continue
                    reg_k = _normalize_bandit_regime(reg_s)
                    a_arr = np.asarray(json.loads(a_j), dtype=np.float64)
                    b_arr = np.asarray(json.loads(b_j), dtype=np.float64)
                    if a_arr.shape != (self.dim, self.dim) or b_arr.shape != (self.dim,):
                        continue
                    if not (np.all(np.isfinite(a_arr)) and np.all(np.isfinite(b_arr))):
                        continue
                    a_sym = 0.5 * (a_arr + a_arr.T)
                    self._state[reg_k] = {
                        "A": a_sym,
                        "b": b_arr,
                        "n_obs": max(0, int(n_obs or 0)),
                        "n_eff": max(0.0, _finite(n_eff, 0.0)),
                        "reward_mean": _finite(r_mean, 0.0),
                        "reward_var": max(0.15, _finite(r_var, 1.0)),
                        "warm_start_tag": str(ws_tag or ""),
                        "updated_at": str(upd or utcnow()),
                    }
        except Exception:
            return

    def _persist_regime(self, regime: str) -> None:
        if self.mem_db_path is None:
            return
        self.mem_db_path.parent.mkdir(parents=True, exist_ok=True)
        st = self._state[regime]
        with closing(sqlite3.connect(str(self.mem_db_path), timeout=15.0)) as conn, conn:
            conn.execute("PRAGMA busy_timeout=15000;")
            ensure_bandit_table(conn)
            conn.execute(
                """
                INSERT INTO bandit_meta_state (
                    regime, dim, feature_names_json, a_matrix_json, b_vector_json,
                    n_obs, n_eff, discount_gamma, ridge_lambda, reward_mean, reward_var,
                    warm_start_tag, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(regime) DO UPDATE SET
                    dim = excluded.dim,
                    feature_names_json = excluded.feature_names_json,
                    a_matrix_json = excluded.a_matrix_json,
                    b_vector_json = excluded.b_vector_json,
                    n_obs = excluded.n_obs,
                    n_eff = excluded.n_eff,
                    discount_gamma = excluded.discount_gamma,
                    ridge_lambda = excluded.ridge_lambda,
                    reward_mean = excluded.reward_mean,
                    reward_var = excluded.reward_var,
                    warm_start_tag = excluded.warm_start_tag,
                    updated_at = excluded.updated_at
                """,
                (
                    regime,
                    self.dim,
                    json.dumps(list(self.feature_names)),
                    json.dumps(st["A"].tolist()),
                    json.dumps(st["b"].tolist()),
                    int(st["n_obs"]),
                    round(float(st["n_eff"]), 6),
                    float(self.discount_gamma),
                    float(self.ridge_lambda),
                    round(float(st["reward_mean"]), 6),
                    round(float(st["reward_var"]), 6),
                    str(st.get("warm_start_tag") or ""),
                    str(st["updated_at"]),
                ),
            )

    def _posterior(self, regime: str) -> Tuple[Any, Any, Dict[str, Any]]:
        import numpy as np

        reg = _normalize_bandit_regime(regime)
        st = self._state.setdefault(reg, self._init_regime_state(reg))
        a_reg = st["A"] + 1e-6 * np.eye(self.dim, dtype=np.float64)
        theta_hat = np.linalg.solve(a_reg, st["b"])
        a_inv = np.linalg.inv(a_reg)
        a_inv = 0.5 * (a_inv + a_inv.T)
        return theta_hat, a_inv, st

    def get_regime_weights(self, regime: Any, *, sample: bool = False) -> Dict[str, float]:
        """Returns normalized positive signal weights in [0.40, 1.80] (mean ~1.0) for the given regime."""
        import numpy as np

        theta_hat, a_inv, st = self._posterior(regime)
        theta_use = theta_hat
        if sample:
            noise_scale = self.exploration_alpha * math.sqrt(max(0.15, float(st["reward_var"])))
            cov = (noise_scale * noise_scale) * a_inv + 1e-8 * np.eye(self.dim, dtype=np.float64)
            try:
                chol = np.linalg.cholesky(cov)
                theta_use = theta_hat + chol @ self._rng.standard_normal(self.dim)
            except np.linalg.LinAlgError:
                theta_use = theta_hat

        # Soft-positive mapping centered around 1.0 so strong learned channels amplify and weak channels shrink smoothly
        raw_w = np.array([max(0.40, min(1.80, 0.70 + 0.75 * float(v))) for v in theta_use], dtype=np.float64)
        mean_w = float(np.mean(raw_w))
        if mean_w > 1e-6:
            raw_w = np.clip(raw_w / mean_w, 0.40, 1.80)
        return {name: round(float(raw_w[i]), 4) for i, name in enumerate(self.feature_names)}

    def score_context(
        self,
        regime: Any,
        context: Union[Mapping[str, Any], Sequence[float]],
        *,
        sample: bool = False,
    ) -> Dict[str, Any]:
        """
        Evaluates contextual posterior expected payoff, epistemic uncertainty, regime signal
        weights, and uncertainty-shrunk `bandit_kelly_mult` strictly clamped in `[0.75, 1.25]`.
        """
        import numpy as np

        reg = _normalize_bandit_regime(regime)
        x = self._context_to_vec(context)
        theta_hat, a_inv, st = self._posterior(reg)
        mu_hat = float(x @ theta_hat)
        quad = max(0.0, float(x @ a_inv @ x))
        r_var = max(0.15, float(st["reward_var"]))
        epistemic_std = math.sqrt(quad * r_var)

        mu_sampled = mu_hat
        if sample:
            noise_scale = self.exploration_alpha * math.sqrt(r_var)
            cov = (noise_scale * noise_scale) * a_inv + 1e-8 * np.eye(self.dim, dtype=np.float64)
            try:
                chol = np.linalg.cholesky(cov)
                theta_s = theta_hat + chol @ self._rng.standard_normal(self.dim)
                mu_sampled = float(x @ theta_s)
            except np.linalg.LinAlgError:
                mu_sampled = mu_hat

        n_eff = max(0.0, float(st["n_eff"]))
        # Empirical-Bayes credibility: neutral 1.0 at cold start (n_eff=0), scales up smoothly with live evidence
        cred = n_eff / (n_eff + 8.0)
        epistemic_shrink = 1.0 / (1.0 + 0.50 * epistemic_std)
        score_ref = mu_sampled if sample else mu_hat
        edge_signal = math.tanh(score_ref * epistemic_shrink)
        uncertainty_drag = 0.14 * max(0.0, epistemic_std - 0.55)
        raw_kelly_mult = 1.0 + cred * (0.25 * edge_signal - uncertainty_drag)
        bandit_kelly_mult = round(max(0.75, min(1.25, raw_kelly_mult)), 4)

        return {
            "regime": reg,
            "bandit_kelly_mult": bandit_kelly_mult,
            "expected_reward": round(mu_hat, 4),
            "sampled_reward": round(mu_sampled, 4),
            "epistemic_std": round(epistemic_std, 4),
            "credibility": round(cred, 4),
            "n_obs": int(st["n_obs"]),
            "n_eff": round(n_eff, 4),
            "regime_weights": self.get_regime_weights(reg, sample=sample),
        }

    def update(
        self,
        regime: Any,
        context: Union[Mapping[str, Any], Sequence[float]],
        reward: float,
        *,
        weight: float = 1.0,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """
        Incrementally updates the discounted Ridge sufficient statistics for `regime`
        with observed net trade / shadow-graded reward (clipped robustly to `[-3.0, +3.0]`).
        """
        import numpy as np

        reg = _normalize_bandit_regime(regime)
        st = self._state.setdefault(reg, self._init_regime_state(reg))
        x = self._context_to_vec(context)
        r_val = max(-3.0, min(3.0, _finite(reward, 0.0)))
        w = max(0.1, min(3.0, _finite(weight, 1.0)))
        g = self.discount_gamma

        prior_theta = np.asarray(_DEFAULT_CHANNEL_PRIORS.get(reg, (0.40,) * self.dim), dtype=np.float64)
        a_prior = self.ridge_lambda * np.eye(self.dim, dtype=np.float64)
        b_prior = self.ridge_lambda * prior_theta

        # Anchor discounted decay toward prior so A stays strictly SPD forever
        st["A"] = g * st["A"] + (1.0 - g) * a_prior + w * np.outer(x, x)
        st["b"] = g * st["b"] + (1.0 - g) * b_prior + (w * r_val) * x
        st["n_obs"] = int(st["n_obs"]) + 1
        old_neff = float(st["n_eff"])
        new_neff = g * old_neff + w
        old_mean = float(st["reward_mean"])
        alpha_r = w / max(new_neff, 1e-6)
        new_mean = (1.0 - alpha_r) * old_mean + alpha_r * r_val
        diff_sq = (r_val - old_mean) * (r_val - new_mean)
        new_var = max(0.15, min(4.0, (1.0 - alpha_r) * float(st["reward_var"]) + alpha_r * diff_sq))
        st["n_eff"] = new_neff
        st["reward_mean"] = new_mean
        st["reward_var"] = new_var
        st["updated_at"] = utcnow()

        if persist and self.mem_db_path is not None:
            self._persist_regime(reg)

        return {
            "regime": reg,
            "n_obs": int(st["n_obs"]),
            "n_eff": round(new_neff, 4),
            "reward_mean": round(new_mean, 4),
            "reward_var": round(new_var, 4),
            "regime_weights": self.get_regime_weights(reg, sample=False),
        }

    def warm_start_from_empirical_prior(
        self,
        regime_priors: Mapping[str, Any],
        version_tag: str,
        max_prior_n_eff: float = 10.0,
        weight_scale: float = 0.25,
        *,
        persist: bool = True,
        min_dsr: Optional[float] = None,
        min_sharpe: Optional[float] = None,
        min_profit_factor: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        DS-5: Idempotent Empirical-Bayes warm-start from offline weekend option mechanics replay.

        Safety invariants:
        - ONLY warms regimes with `n_obs < 10` (never overwrites or perturbs mature live fills!).
        - ONLY applies when `warm_start_tag != version_tag` (zero double-counting across restarts!).
        - Strictly caps pseudo-observation effective sample size to `<= max_prior_n_eff` (`10.0`)
          and shrinks replay weight by `weight_scale` (`0.25`) so real live fills dominate rapidly.
        - Preserves `n_obs` strictly as real live trade count (never inflated by synthetic replays).
        - Guarantees `A` remains strictly symmetric positive definite (SPD).
        """
        import numpy as np

        tag = str(version_tag or "").strip()
        if not tag:
            return {
                "version_tag": "",
                "applied_regimes": [],
                "skipped_regimes": {reg: "empty_version_tag" for reg in BANDIT_REGIMES},
                "details": {},
            }

        raw_map = regime_priors.get("regimes") if (isinstance(regime_priors, Mapping) and isinstance(regime_priors.get("regimes"), Mapping)) else regime_priors
        if not isinstance(raw_map, Mapping):
            return {
                "version_tag": tag,
                "applied_regimes": [],
                "skipped_regimes": {reg: "invalid_regime_priors" for reg in BANDIT_REGIMES},
                "details": {},
            }

        max_neff = max(0.5, min(25.0, float(max_prior_n_eff)))
        w_scale = max(0.05, min(1.0, float(weight_scale)))
        applied: List[str] = []
        skipped: Dict[str, str] = {}
        details: Dict[str, Dict[str, Any]] = {}

        for reg_raw, prior in raw_map.items():
            if not isinstance(prior, Mapping):
                continue
            reg = _normalize_bandit_regime(reg_raw)
            st = self._state.setdefault(reg, self._init_regime_state(reg))

            live_n_obs = int(st.get("n_obs") or 0)
            if live_n_obs >= 10:
                skipped[reg] = "live_n_obs_sufficient"
                continue
            if str(st.get("warm_start_tag") or "").strip() == tag:
                skipped[reg] = "already_warm_started_with_tag"
                continue

            if min_dsr is not None:
                p_dsr = _finite(prior.get("dsr"), -1.0)
                if p_dsr < float(min_dsr):
                    skipped[reg] = "dsr_below_gate"
                    continue
            if min_sharpe is not None:
                p_sr = _finite(
                    prior.get("per_trade_sharpe")
                    if prior.get("per_trade_sharpe") is not None
                    else prior.get("sharpe_ratio"),
                    -1.0,
                )
                if p_sr <= float(min_sharpe):
                    skipped[reg] = "sharpe_below_gate"
                    continue
            if min_profit_factor is not None:
                p_pf = _finite(prior.get("profit_factor"), 0.0)
                if p_pf < float(min_profit_factor):
                    skipped[reg] = "profit_factor_below_gate"
                    continue

            raw_n = _finite(
                prior.get("total_weight")
                if prior.get("total_weight") is not None
                else (prior.get("n_samples") if prior.get("n_samples") is not None else prior.get("sample_count")),
                0.0,
            )
            if raw_n <= 0.0:
                skipped[reg] = "empty_prior"
                continue

            target_neff = min(max_neff, raw_n * w_scale)
            if target_neff <= 1e-6:
                skipped[reg] = "zero_effective_prior"
                continue

            a_add = None
            b_add = None
            if prior.get("xtx") is not None and prior.get("xty") is not None:
                try:
                    xtx = np.asarray(prior["xtx"], dtype=np.float64)
                    xty = np.asarray(prior["xty"], dtype=np.float64).reshape(-1)
                    if (
                        xtx.shape == (self.dim, self.dim)
                        and xty.shape == (self.dim,)
                        and np.all(np.isfinite(xtx))
                        and np.all(np.isfinite(xty))
                    ):
                        xtx_sym = 0.5 * (xtx + xtx.T)
                        eigvals, eigvecs = np.linalg.eigh(xtx_sym)
                        eigvals_psd = np.maximum(eigvals, 0.0)
                        xtx_psd = (eigvecs * eigvals_psd) @ eigvecs.T
                        xtx_psd = 0.5 * (xtx_psd + xtx_psd.T)
                        mult = target_neff / max(raw_n, 1e-6)
                        a_add = mult * xtx_psd
                        b_add = mult * np.clip(xty, -3.0 * raw_n, 3.0 * raw_n)
                except Exception:
                    a_add = None
                    b_add = None

            if a_add is None or b_add is None:
                theta_e = None
                if prior.get("theta_empirical") is not None:
                    try:
                        t_arr = np.asarray(prior["theta_empirical"], dtype=np.float64).reshape(-1)
                        if t_arr.shape == (self.dim,) and np.all(np.isfinite(t_arr)):
                            theta_e = np.clip(t_arr, -1.5, 1.5)
                    except Exception:
                        theta_e = None
                elif isinstance(prior.get("channel_correlations"), Mapping):
                    cc = prior["channel_correlations"]
                    theta_e = np.asarray(
                        [max(-1.5, min(1.5, _finite(cc.get(name), 0.0))) for name in self.feature_names],
                        dtype=np.float64,
                    )
                if theta_e is None:
                    skipped[reg] = "missing_prior_stats"
                    continue
                a_add = target_neff * np.eye(self.dim, dtype=np.float64)
                b_add = target_neff * theta_e

            if live_n_obs == 0:
                # Pure cold-start regime: replace any older weekend prior cleanly so zero cross-week stacking occurs
                base_st = self._init_regime_state(reg)
                st["A"] = 0.5 * ((base_st["A"] + a_add) + (base_st["A"] + a_add).T)
                st["b"] = base_st["b"] + b_add
                st["n_eff"] = float(target_neff)
                added_eff = float(target_neff)
                if prior.get("reward_mean") is not None:
                    st["reward_mean"] = max(-3.0, min(3.0, _finite(prior.get("reward_mean"), 0.0)))
                if prior.get("reward_var") is not None:
                    st["reward_var"] = max(0.15, min(4.0, _finite(prior.get("reward_var"), 1.0)))
            else:
                # Partially warm regime (0 < live_n_obs < 10): preserve live fills and bound added pseudo-n_eff
                prior_used = max(0.0, float(st.get("n_eff") or 0.0) - float(live_n_obs))
                rem_budget = max(0.0, max_neff - prior_used)
                if rem_budget <= 1e-6:
                    skipped[reg] = "prior_budget_saturated"
                    continue
                ratio = min(1.0, rem_budget / max(target_neff, 1e-6))
                added_eff = float(target_neff * ratio)
                st["A"] = 0.5 * ((st["A"] + ratio * a_add) + (st["A"] + ratio * a_add).T)
                st["b"] = st["b"] + ratio * b_add
                st["n_eff"] = float(st["n_eff"]) + added_eff
                if prior.get("reward_mean") is not None:
                    blend_w = added_eff / max(float(live_n_obs) + added_eff, 1e-6)
                    pm = max(-3.0, min(3.0, _finite(prior.get("reward_mean"), 0.0)))
                    st["reward_mean"] = (1.0 - blend_w) * float(st["reward_mean"]) + blend_w * pm
                if prior.get("reward_var") is not None:
                    blend_w = added_eff / max(float(live_n_obs) + added_eff, 1e-6)
                    pv = max(0.15, min(4.0, _finite(prior.get("reward_var"), 1.0)))
                    st["reward_var"] = max(0.15, min(4.0, (1.0 - blend_w) * float(st["reward_var"]) + blend_w * pv))

            st["warm_start_tag"] = tag
            st["updated_at"] = utcnow()
            if persist and self.mem_db_path is not None:
                self._persist_regime(reg)
            applied.append(reg)
            details[reg] = {
                "n_obs": int(st["n_obs"]),
                "n_eff": round(float(st["n_eff"]), 4),
                "added_n_eff": round(float(added_eff), 4),
                "warm_start_tag": tag,
                "weights": self.get_regime_weights(reg, sample=False),
            }

        return {
            "version_tag": tag,
            "applied_regimes": applied,
            "skipped_regimes": skipped,
            "details": details,
        }

    def reset_warm_start_priors(
        self,
        regimes: Optional[Sequence[str]] = None,
        *,
        only_if_no_live_obs: bool = True,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Resets cold-start warm-started regimes cleanly back to neutral identity priors (weights == 1.0)."""
        target_regs = [
            _normalize_bandit_regime(r) for r in (regimes if regimes is not None else BANDIT_REGIMES)
        ]
        reset_list: List[str] = []
        skipped: Dict[str, str] = {}
        for reg in dict.fromkeys(target_regs):
            st = self._state.get(reg)
            if st is None:
                self._state[reg] = self._init_regime_state(reg)
                if persist and self.mem_db_path is not None:
                    self._persist_regime(reg)
                reset_list.append(reg)
                continue
            live_n = int(st.get("n_obs") or 0)
            if only_if_no_live_obs and live_n > 0:
                skipped[reg] = f"preserved_live_n_obs_{live_n}"
                continue
            self._state[reg] = self._init_regime_state(reg)
            self._state[reg]["updated_at"] = utcnow()
            if persist and self.mem_db_path is not None:
                self._persist_regime(reg)
            reset_list.append(reg)
        return {"reset_regimes": reset_list, "skipped_regimes": skipped}

    def get_diagnostics(self) -> Dict[str, Any]:
        """Returns compact per-regime bandit state for Glance telemetry & verification."""
        out: Dict[str, Any] = {
            "feature_names": list(self.feature_names),
            "discount_gamma": self.discount_gamma,
            "ridge_lambda": self.ridge_lambda,
            "regimes": {},
        }
        for reg in BANDIT_REGIMES:
            st = self._state.get(reg) or self._init_regime_state(reg)
            out["regimes"][reg] = {
                "n_obs": int(st["n_obs"]),
                "n_eff": round(float(st["n_eff"]), 3),
                "reward_mean": round(float(st["reward_mean"]), 4),
                "reward_var": round(float(st["reward_var"]), 4),
                "warm_start_tag": str(st.get("warm_start_tag") or ""),
                "weights": self.get_regime_weights(reg, sample=False),
                "updated_at": str(st.get("updated_at") or ""),
            }
        return out


def evaluate_option_confluence_and_apex(
    *,
    symbol: str,
    option_type: str,
    macro_regime: Optional[Mapping[str, Any]] = None,
    l2_obi: Optional[float] = None,
    vpin: Optional[float] = None,
    fp_drift: Optional[float] = None,
    rough_hurst_h: Optional[float] = None,
    price_hurst_dfa: Optional[float] = None,
    rough_vol_hurst: Optional[float] = None,
    net_nlp: float = 0.0,
    osint_bias: Optional[float] = None,
    osint_confidence: Optional[float] = None,
    osint_risk_veto: bool = False,
    ci_signal: Optional[Mapping[str, Any]] = None,
    bl_pq_edge_ratio: Optional[float] = None,
    ci_multi_horizon_coherence: Optional[float] = None,
    cmar_option_win_rate: Optional[float] = None,
    snell_ev: Optional[float] = None,
    underlying_r1: Optional[float] = None,
    vwap_deviation: Optional[float] = None,
    lead_lag_bias: Optional[float] = None,
    gpu_mc_pop: Optional[float] = None,
    gpu_pathwise_ev: Optional[float] = None,
    t0_cont_edge: Optional[float] = None,
    is_safe_haven: bool = False,
    min_aligned_signals: int = 3,
    l2_contradiction_threshold: float = 0.10,
    nlp_contradiction_threshold: float = 0.15,
    extra_confluence_required: int = 0,
    bandit: Optional[ContextualLinTSBandit] = None,
    bandit_weights: Optional[Mapping[str, float]] = None,
    bandit_sample: bool = False,
    oracle_conviction: Optional[float] = None,
    oracle_side: Optional[str] = None,
    pattern_shape_override: bool = False,
) -> Dict[str, Any]:
    """Computes the 6-Factor Confluence Matrix + SOTA-5 Decorrelated LLR + OSINT + Apex boost.

    Key fixes:
    - BUG-APEX-3: clean veto-free OSINT (`not risk_veto and abs(bias) < 0.15 and conf >= 0.50`)
      satisfies `osint_apex_ok`, with extra conviction boost when confirming (`bias * side >= 0.08`).
    - BUG-APEX-5: accepts `price_hurst_dfa` (`>= 0.56`) separately from `rough_vol_hurst`
      (preserving legacy `rough_hurst_h` fallback ONLY when neither new param is supplied).
    - SOTA-5: computes decorrelated LLR evidence fusion across 6 orthogonal channels and queries
      `ContextualLinTSBandit` (when supplied) for regime-adaptive weights and `bandit_kelly_mult`
      strictly in `[0.75, 1.25]`.
    """
    ot = str(option_type or "").strip().lower()
    is_call = ot.startswith("c")
    side = 1.0 if is_call else -1.0
    eff_macro_side = -side if is_safe_haven else side

    signals: Dict[str, int] = {}
    hard_vetoes: List[str] = []

    # 0. OSINT hard regulatory / security veto
    if bool(osint_risk_veto):
        hard_vetoes.append("osint_risk_veto")

    # 1. Macro Regime Signal (All-Weather V-Recovery aware: intraday_bull_reversal lifts stale bear veto on calls)
    reg_dict = macro_regime if isinstance(macro_regime, Mapping) else {}
    reg_name = str(reg_dict.get("regime") or "").upper()
    is_bull_rev_reg = bool(reg_dict.get("intraday_bull_reversal"))
    is_bull_reg = bool(reg_dict.get("is_bullish")) or reg_name.startswith("BULL")
    is_bear_reg = (not is_bull_rev_reg) and (bool(reg_dict.get("is_bearish")) or reg_name.startswith("BEAR"))
    if is_bull_reg:
        signals["macro_regime"] = 1 if eff_macro_side > 0 else -1
    elif is_bull_rev_reg:
        signals["macro_regime"] = 1 if eff_macro_side > 0 else 0
    elif is_bear_reg:
        signals["macro_regime"] = 1 if eff_macro_side < 0 else -1
    else:
        signals["macro_regime"] = 0

    # 2. Live L2 Orderbook Microstructure (OBI-5)
    # Pre-resolve fp_drift and underlying_r1 so an inflated NLP sum alone CANNOT bypass L2 contradictions
    # unless live tape and physics actually confirm the catalyst (preserving real breakout wins while blocking
    # afternoon adverse-flow traps like INTC l2=-0.214 / fp=-0.016).
    nlp_v = _finite(net_nlp, 0.0)
    fp_v = _finite_opt(fp_drift)
    r1_v = _finite_opt(underlying_r1)
    extreme_aligned_nlp = (nlp_v * side) >= 1.00
    extreme_confirmed_catalyst = bool(
        extreme_aligned_nlp
        and (fp_v is None or (fp_v * side) >= 0.0)
        and (r1_v is not None and (r1_v * side) >= 0.005)
    )
    l2_v = _finite_opt(l2_obi)
    if l2_v is None:
        signals["l2_obi"] = 0
    else:
        l2_dir = l2_v * side
        if l2_dir >= 0.04:
            signals["l2_obi"] = 1
        elif l2_dir <= -abs(float(l2_contradiction_threshold)):
            signals["l2_obi"] = -1
            if not extreme_confirmed_catalyst:
                hard_vetoes.append(f"l2_obi_contradiction({l2_v:+.3f})")
        else:
            signals["l2_obi"] = 0

    # Dual-negative microstructure veto: never buy options when BOTH Fokker-Planck physics drift AND live L2 OBI
    # actively point against our direction (catches UBER/INTC/MARA afternoon dumps regardless of headline volume).
    if fp_v is not None and l2_v is not None and (fp_v * side) <= -0.010 and (l2_v * side) <= -0.04:
        hard_vetoes.append(f"dual_negative_microstructure(fp={fp_v:+.4f},l2={l2_v:+.3f})")

    # 3. Econophysics & GPU Simulations (Fokker-Planck PINN drift + DFA Price Hurst + GPU MC / Snell)
    pop_v = _finite_opt(gpu_mc_pop)
    pw_v = _finite_opt(gpu_pathwise_ev)
    snell_v = _finite_opt(snell_ev)
    t0_v = _finite_opt(t0_cont_edge)
    # BUG-APEX-5: keep DFA price persistence Hurst strictly distinct from rough volatility Hurst
    dfa_hurst_v = _finite_opt(price_hurst_dfa)
    if dfa_hurst_v is None and rough_vol_hurst is None:
        dfa_hurst_v = _finite_opt(rough_hurst_h)
    sim_score_pts = 0
    if fp_v is not None:
        if fp_v * side >= 0.015:
            sim_score_pts += 1
        elif fp_v * side <= -0.015:
            sim_score_pts -= 1
    eff_ev_v = snell_v if snell_v is not None else pw_v
    if pop_v is not None and eff_ev_v is not None:
        if pop_v >= 0.46 and eff_ev_v >= 1.5 and (t0_v is None or t0_v >= 0.0):
            sim_score_pts += 1
        elif pop_v < 0.42 or eff_ev_v < 0.0:
            sim_score_pts -= 1
    elif snell_v is not None:
        if snell_v >= 2.0:
            sim_score_pts += 1
        elif snell_v < 0.0:
            sim_score_pts -= 1
    if dfa_hurst_v is not None and dfa_hurst_v >= 0.56:
        sim_score_pts += 1
    signals["physics_sim"] = 1 if sim_score_pts >= 1 else (-1 if sim_score_pts <= -1 else 0)

    # 4. News / NLP Catalyst
    nlp_dir = nlp_v * side
    if nlp_dir >= 0.25:
        signals["news_nlp"] = 1
    elif nlp_dir <= -abs(float(nlp_contradiction_threshold)):
        signals["news_nlp"] = -1
        hard_vetoes.append(f"opposing_nlp_catalyst({nlp_v:+.3f})")
    else:
        signals["news_nlp"] = 0

    # 5. Mamba-3 CI Foundation Engine (Rank-IC + Platt-Calibrated Directional Prob + Multi-Horizon Coherence + Analogs)
    ci_rank_score = 0.0
    ci_rank_w = 0.0
    ci_dir_w = 0.0
    ci_cal_prob = 0.50
    ci_dir_awr = 0.50
    ci_aligned_strong = False
    if isinstance(ci_signal, Mapping) and ci_signal:
        ci_rank_score = _finite(ci_signal.get("ci_rank_score"), 0.0)
        ci_rank_w = max(0.0, min(0.45, _finite(ci_signal.get("rank_weight"), 0.0)))
        ci_dir_w = max(0.0, min(1.0, _finite(ci_signal.get("directional_weight"), 0.0)))
        if ci_dir_w <= 0.0 and (
            _finite(ci_signal.get("brier_skill"), -1.0) > 0.0
            or _finite(ci_signal.get("platt_brier_skill"), -1.0) > 0.0
        ):
            eff_w = _finite(ci_signal.get("effective_weight"), 0.0)
            ci_dir_w = max(0.0, min(1.0, eff_w if eff_w > 0.0 else 0.25))
        ci_cal_prob = _finite(
            ci_signal.get("calibrated_continuation_prob")
            if ci_signal.get("calibrated_continuation_prob") is not None
            else ci_signal.get("continuation_prob"),
            0.50,
        )
        raw_awr = _finite(ci_signal.get("analog_win_rate"), 0.50)
        ci_dir_awr = raw_awr if is_call else (1.0 - raw_awr)
        mhc_opt = _finite_opt(
            ci_multi_horizon_coherence
            if ci_multi_horizon_coherence is not None
            else ci_signal.get("ci_multi_horizon_coherence")
        )
        has_active_ci = (ci_rank_w > 0.0) or (ci_dir_w > 0.0)
        if has_active_ci:
            rank_dir = ci_rank_score * side
            prob_dir = (ci_cal_prob - 0.50) * side
            mhc_ok = (mhc_opt is not None) and ((mhc_opt * side) >= 0.35)
            if rank_dir >= 0.30 or (ci_dir_w > 0.0 and prob_dir >= 0.04 and ci_dir_awr >= 0.50) or mhc_ok:
                signals["mamba3_ci"] = 1
                if rank_dir >= 0.40 or (prob_dir >= 0.05 and ci_dir_awr >= 0.52) or (mhc_opt is not None and (mhc_opt * side) >= 0.50):
                    ci_aligned_strong = True
            elif rank_dir <= -0.55 or (ci_dir_w > 0.0 and prob_dir <= -0.08):
                signals["mamba3_ci"] = -1
                if abs(ci_rank_score) > 1e-6 and rank_dir <= -0.60:
                    hard_vetoes.append(f"mamba3_ci_rank_contradiction({ci_rank_score:+.3f})")
            else:
                signals["mamba3_ci"] = 0
        else:
            signals["mamba3_ci"] = 0
    else:
        signals["mamba3_ci"] = 0

    # 6. Live Underlying Tape (r1 + VWAP + Lead-Lag)
    vwap_v = _finite_opt(vwap_deviation)
    ll_v = _finite_opt(lead_lag_bias)
    tape_pts = 0
    if r1_v is not None:
        if r1_v * side >= 0.003:
            tape_pts += 1
        elif r1_v * side <= -0.012:
            tape_pts -= 1
    if vwap_v is not None:
        if vwap_v * side >= 0.002:
            tape_pts += 1
        elif vwap_v * side <= -0.006:
            tape_pts -= 1
    if ll_v is not None:
        if ll_v * side >= 0.15:
            tape_pts += 1
        elif ll_v * side <= -0.35:
            tape_pts -= 1
    signals["intraday_tape"] = 1 if tape_pts >= 1 else (-1 if tape_pts <= -1 else 0)

    # 7. OSINT Radar Alignment (BUG-APEX-3 fix)
    osint_v = _finite_opt(osint_bias)
    osint_conf_v = _finite(osint_confidence, 0.50)
    osint_aligned = False
    if osint_v is not None and not bool(osint_risk_veto):
        if osint_v * side >= 0.08:
            signals["osint_radar"] = 1
            osint_aligned = True
        elif osint_v * side <= -0.25 and osint_conf_v >= 0.65:
            signals["osint_radar"] = -1
        else:
            signals["osint_radar"] = 0
    else:
        signals["osint_radar"] = -1 if osint_risk_veto else 0

    # 8. Clairvoyant Correlation Oracle Directional Alignment (optional SOTA channel)
    ora_conv_v = _finite_opt(oracle_conviction)
    ora_side_s = str(oracle_side or "").strip().lower()
    ora_aligned = bool(
        ora_conv_v is not None
        and ora_conv_v >= 2.75
        and ((is_call and ora_side_s in ("long", "call", "bull")) or ((not is_call) and ora_side_s in ("short", "put", "bear")))
    )
    if ora_conv_v is not None and ora_conv_v >= 2.75 and ora_side_s:
        signals["clairvoyant_oracle"] = 1 if ora_aligned else 0

    # SOTA-5: Decorrelated LLR Cross-Modal Fusion & Regime-Adaptive LinTS Bandit
    bandit_reg = _normalize_bandit_regime(reg_dict)
    eff_bandit_weights: Optional[Mapping[str, float]] = bandit_weights
    if eff_bandit_weights is None and bandit is not None:
        eff_bandit_weights = bandit.get_regime_weights(bandit_reg, sample=bandit_sample)
    llr_info = compute_decorrelated_llr_confluence(
        option_type=ot,
        macro_regime=reg_dict,
        l2_obi=l2_v,
        vpin=vpin,
        fp_drift=fp_v,
        price_hurst_dfa=dfa_hurst_v,
        net_nlp=nlp_v,
        osint_bias=osint_v,
        osint_confidence=osint_conf_v,
        osint_risk_veto=bool(osint_risk_veto),
        ci_signal=ci_signal,
        bl_pq_edge_ratio=bl_pq_edge_ratio,
        ci_multi_horizon_coherence=ci_multi_horizon_coherence,
        cmar_option_win_rate=cmar_option_win_rate,
        snell_ev=snell_v,
        gpu_mc_pop=pop_v,
        gpu_pathwise_ev=pw_v,
        t0_cont_edge=t0_v,
        underlying_r1=r1_v,
        vwap_deviation=vwap_v,
        lead_lag_bias=ll_v,
        is_safe_haven=is_safe_haven,
        channel_weights=eff_bandit_weights,
    )
    bandit_score_info: Optional[Dict[str, Any]] = None
    bandit_kelly_mult = 1.0
    if bandit is not None:
        bandit_score_info = bandit.score_context(bandit_reg, llr_info["feature_vector"], sample=bandit_sample)
        bandit_kelly_mult = float(bandit_score_info["bandit_kelly_mult"])
        eff_bandit_weights = bandit_score_info["regime_weights"]

    aligned_count = sum(1 for v in signals.values() if v > 0)
    contradiction_count = sum(1 for v in signals.values() if v < 0)
    active_signals = max(1, sum(1 for v in signals.values() if v != 0))
    weights_map = {
        "macro_regime": 1.30,
        "l2_obi": 1.25,
        "physics_sim": 1.40,
        "news_nlp": 1.15,
        "mamba3_ci": 1.60 if (ci_rank_w > 0.0 or ci_dir_w > 0.0) else 0.0,
        "intraday_tape": 1.00,
        "osint_radar": 0.90 if osint_v is not None else 0.0,
        "clairvoyant_oracle": 1.35 if "clairvoyant_oracle" in signals else 0.0,
    }
    w_sum = max(1.0, sum(w for k, w in weights_map.items() if signals.get(k, 0) != 0))
    weighted_sum = sum(weights_map[k] * signals.get(k, 0) for k in weights_map)
    confluence_score = round(max(-1.0, min(1.0, weighted_sum / w_sum)), 4)

    # Counter-regime hard gate: require extreme aligned catalyst, top Clairvoyant Oracle + live surge,
    # or verified pattern-shape reversal override with confirming L2 to trade against a lagging macro regime.
    if signals["macro_regime"] < 0:
        l2_counter_ok = (l2_v is None or (l2_v * side) >= -0.05)
        nlp_counter_ok = bool(
            (nlp_v * side) >= 0.80
            and (r1_v is not None and (r1_v * side) >= 0.015)
            and l2_counter_ok
        )
        oracle_counter_ok = bool(
            ora_aligned
            and (ora_conv_v is not None and ora_conv_v >= 2.75)
            and (r1_v is not None and (r1_v * side) >= 0.012)
            and l2_counter_ok
            and (not is_call or not bool(reg_dict.get("vix_spike_alert")))
        )
        ps_counter_ok = bool(pattern_shape_override and l2_counter_ok and (not is_call or not bool(reg_dict.get("vix_spike_alert"))))
        counter_override_ok = bool(nlp_counter_ok or oracle_counter_ok or ps_counter_ok)
        if not counter_override_ok:
            hard_vetoes.append("counter_macro_regime_unconfirmed")

    # Apex All-Systems-Aligned Super-Confluence:
    # News/NLP + OSINT (clean veto-free or confirming) + GPU Simulations + Mamba-3 CI all aligned with ZERO contradictions
    sims_apex_ok = bool(
        (pop_v is None or pop_v >= 0.46)
        and (pw_v is None or pw_v >= 2.0)
        and (snell_v is None or snell_v >= 1.5)
        and (t0_v is None or t0_v >= 0.5)
        and (fp_v is None or (fp_v * side) >= -0.005)
        and signals["physics_sim"] >= 1
    )
    nlp_apex_ok = bool((nlp_v * side) >= 0.55)
    # BUG-APEX-3 FIX: allow clean veto-free OSINT (not risk_veto, abs(bias) < 0.15, conf >= 0.50) to satisfy osint_apex_ok;
    # confirming OSINT (bias * side >= 0.08) satisfies osint_apex_ok AND unlocks an extra conviction boost!
    osint_neutral_clean = (
        not bool(osint_risk_veto)
        and (osint_v is None or abs(osint_v) < 0.15)
        and osint_conf_v >= 0.50
    )
    osint_apex_ok = bool(osint_aligned or osint_neutral_clean)
    ci_apex_ok = bool(ci_aligned_strong)
    is_apex_aligned = bool(
        not hard_vetoes
        and contradiction_count == 0
        and signals["macro_regime"] >= 0
        and nlp_apex_ok
        and osint_apex_ok
        and sims_apex_ok
        and ci_apex_ok
    )
    # Tier-2 CI + Sims + Regime strong sniper (even if no breaking headline yet, Mamba-3 CI + Sims + Regime + L2 align)
    is_ci_sniper_boost = bool(
        not is_apex_aligned
        and not hard_vetoes
        and contradiction_count == 0
        and signals["macro_regime"] >= 1
        and sims_apex_ok
        and ci_aligned_strong
        and signals["l2_obi"] >= 0
    )

    if is_apex_aligned:
        # Full 4-pillar lock: bet bigger (up to 1.35x) & execute faster (0.45 peg / 15s S1 TTL)
        # Confirming OSINT unlocks extra boost (+0.04 base, +0.07 full lock)
        if osint_aligned and (ci_rank_score * side) >= 0.85 and (nlp_v * side) >= 0.75:
            extra_boost = 0.07
        elif osint_aligned:
            extra_boost = 0.04
        else:
            extra_boost = 0.0
        apex_size_mult = round(min(1.35, 1.28 + extra_boost), 3)
        apex_fast_peg = 0.45
        apex_s1_ttl = 15.0
    elif is_ci_sniper_boost:
        apex_size_mult = 1.15
        apex_fast_peg = 0.40
        apex_s1_ttl = 18.0
    else:
        apex_size_mult = 1.0
        apex_fast_peg = 0.35
        apex_s1_ttl = 25.0

    req_aligned = max(2, int(min_aligned_signals) + max(0, int(extra_confluence_required)))
    passed = True
    rejection_reason: Optional[str] = None
    if hard_vetoes:
        passed = False
        rejection_reason = hard_vetoes[0]
    else:
        # Never allow headline volume alone to bypass CAPITAL_PRESERVATION (extra_confluence_required > 0)
        # or permit multiple contradicting pillars; only a tape+physics confirmed extreme catalyst may
        # relax req_aligned by 1 when extra_confluence_required == 0.
        eff_req_aligned = (
            max(2, req_aligned - 1)
            if (extreme_confirmed_catalyst and int(extra_confluence_required) <= 0 and contradiction_count == 0)
            else req_aligned
        )
        req_for_single_contra = (
            req_aligned
            if (extreme_confirmed_catalyst and int(extra_confluence_required) <= 0)
            else (req_aligned + 1)
        )
        if aligned_count < eff_req_aligned and not (
            int(extra_confluence_required) <= 0
            and aligned_count >= max(2, eff_req_aligned - 1)
            and active_signals <= 3
            and contradiction_count == 0
        ):
            passed = False
            rejection_reason = f"insufficient_confluence({aligned_count}/{req_aligned},contra={contradiction_count})"
        elif contradiction_count >= 2 or (contradiction_count == 1 and aligned_count < req_for_single_contra):
            passed = False
            rejection_reason = f"conflicting_signals(aligned={aligned_count},contra={contradiction_count})"

    return {
        "symbol": str(symbol or "").upper(),
        "option_type": ot,
        "passed": passed,
        "rejection_reason": rejection_reason,
        "aligned_count": aligned_count,
        "contradiction_count": contradiction_count,
        "confluence_score": confluence_score,
        "signals": signals,
        "ci_rank_score": round(ci_rank_score, 4),
        "ci_rank_weight": round(ci_rank_w, 4),
        "ci_directional_weight": round(ci_dir_w, 4),
        "ci_cal_prob": round(ci_cal_prob, 4),
        "osint_apex_ok": osint_apex_ok,
        "osint_aligned": osint_aligned,
        "is_apex_aligned": is_apex_aligned,
        "is_ci_sniper_boost": is_ci_sniper_boost,
        "apex_size_mult": apex_size_mult,
        "apex_fast_maker_peg_frac": apex_fast_peg,
        "apex_s1_ttl_seconds": apex_s1_ttl,
        "llr_total": llr_info["llr_total"],
        "llr_posterior_prob": llr_info["posterior_prob"],
        "llr_channels": llr_info["channel_llrs"],
        "llr_feature_vector": llr_info["feature_vector"],
        "llr_effective_dof": llr_info["effective_dof"],
        "bandit_kelly_mult": bandit_kelly_mult,
        "bandit_regime_weights": dict(eff_bandit_weights) if eff_bandit_weights else None,
        "bandit_score": bandit_score_info,
    }


def evaluate_equity_apex_alignment(
    *,
    probability: float,
    net_nlp: float = 0.0,
    osint_bias: Optional[float] = None,
    osint_confidence: Optional[float] = None,
    osint_risk_veto: bool = False,
    ci_signal: Optional[Mapping[str, Any]] = None,
    quant_mean_ret: Optional[float] = None,
    fp_drift: Optional[float] = None,
    l2_obi: Optional[float] = None,
) -> Dict[str, Any]:
    """Computes Mamba-3 CI + News/NLP + OSINT + Quant MC Apex Alignment for High-Score Intraday Equities."""
    if bool(osint_risk_veto):
        return {
            "is_apex_aligned": False,
            "size_mult": 1.0,
            "ci_rank_score": 0.0,
            "ci_rank_weight": 0.0,
            "ci_directional_weight": 0.0,
            "score_bonus": 0.0,
            "osint_risk_veto": True,
        }
    ci_rk = 0.0
    ci_rw = 0.0
    ci_dw = 0.0
    ci_prob = 0.50
    if isinstance(ci_signal, Mapping) and ci_signal:
        ci_rk = _finite(ci_signal.get("ci_rank_score"), 0.0)
        ci_rw = max(0.0, min(0.45, _finite(ci_signal.get("rank_weight"), 0.0)))
        ci_dw = max(0.0, min(1.0, _finite(ci_signal.get("directional_weight"), 0.0)))
        # BUG-APEX-5 FIX: mirror option_confluence brier_skill > 0 fallback when directional_weight is 0/omitted
        if ci_dw <= 0.0 and (
            _finite(ci_signal.get("brier_skill"), -1.0) > 0.0
            or _finite(ci_signal.get("platt_brier_skill"), -1.0) > 0.0
        ):
            eff_w = _finite(ci_signal.get("effective_weight"), 0.0)
            ci_dw = max(0.0, min(1.0, eff_w if eff_w > 0.0 else 0.25))
        ci_prob = _finite(
            ci_signal.get("calibrated_continuation_prob")
            if ci_signal.get("calibrated_continuation_prob") is not None
            else ci_signal.get("continuation_prob"),
            0.50,
        )
    has_ci = (ci_rw > 0.0) or (ci_dw > 0.0)
    ci_bull = has_ci and (ci_rk >= 0.35 or (ci_dw > 0.0 and ci_prob >= 0.55))
    ci_bear = has_ci and (ci_rk <= -0.60 or (ci_dw > 0.0 and ci_prob <= 0.42))
    nlp_bull = _finite(net_nlp, 0.0) >= 0.50
    osint_v = _finite_opt(osint_bias)
    osint_conf_v = _finite(osint_confidence, 0.50)
    osint_bull = (osint_v is not None) and (osint_v >= 0.08)
    osint_ok = osint_bull or ((osint_v is None or osint_v > -0.15) and osint_conf_v >= 0.50)
    sim_bull = (
        (_finite(quant_mean_ret, 0.0) > 0.005 or _finite(fp_drift, 0.0) > 0.01)
        and _finite(probability, 0.0) >= 0.72
    )
    l2_ok = (l2_obi is None) or (_finite(l2_obi, 0.0) >= -0.05)

    is_apex = bool(ci_bull and nlp_bull and osint_ok and sim_bull and l2_ok)
    size_mult = 1.0
    score_bonus = 0.0
    if is_apex:
        size_mult = 1.30 if osint_bull else 1.22
        score_bonus = round(min(0.12, 0.06 + 0.04 * max(0.0, ci_rk) + (0.02 if osint_bull else 0.0)), 4)
    elif ci_bull and sim_bull and l2_ok and osint_ok:
        size_mult = 1.12
        score_bonus = round(min(0.07, 0.03 + 0.03 * max(0.0, ci_rk)), 4)
    elif ci_bear:
        size_mult = 0.85
        score_bonus = round(max(-0.08, -0.03 * abs(ci_rk)), 4)
    return {
        "is_apex_aligned": is_apex,
        "size_mult": round(size_mult, 3),
        "ci_rank_score": round(ci_rk, 4),
        "ci_rank_weight": round(ci_rw, 4),
        "ci_directional_weight": round(ci_dw, 4),
        "score_bonus": score_bonus,
        "osint_risk_veto": False,
    }


def evaluate_behavioral_tilt_state(
    mem_db_path: Optional[str | Path],
    *,
    account: Optional[Mapping[str, Any]] = None,
    risk_marks: Optional[Mapping[str, Any]] = None,
    themes_map: Optional[Mapping[str, str]] = None,
    now_utc: Optional[datetime] = None,
    caution_loss_usd: float = -30.0,
    caution_dd_frac: float = -0.008,
    preservation_dd_frac: float = -0.015,
    cluster_cooldown_minutes: float = 20.0,
) -> Dict[str, Any]:
    """Evaluates live behavioral / drawdown tilt state from rolling 24h closed fills and session NAV.

    Strictly read-only on `trading_memory.db` (`mode=ro`, `busy_timeout=15000`); never queries crypto tables.
    Unifies IREN/WULF/all crypto-miner peers under `crypto_miners_beta` in anti-tilt cluster cooldowns.
    """
    ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    ny_tz = ZoneInfo("America/New_York")
    cutoff_24h = (ref_now - timedelta(hours=24)).isoformat()
    today_str = ref_now.astimezone(ny_tz).date().isoformat()

    rm = risk_marks or {}
    intraday_dd = 0.0
    eq_now = _finite((account or {}).get("equity"), 0.0)
    day_start = _finite(rm.get("day_start"), 0.0)
    if eq_now > 0.0 and day_start > 0.0:
        intraday_dd = (eq_now - day_start) / day_start

    # Same-NY-day authorized intraday halt-resume anchor (rollover-safe: ignored on future trading days or future timestamps)
    resume_dt: Optional[datetime] = None
    resume_active = False
    raw_resume_at = rm.get("intraday_resume_at")
    if raw_resume_at:
        try:
            cand_resume_dt = parse_timestamp(str(raw_resume_at)).astimezone(timezone.utc)
            raw_resume_day = str(rm.get("intraday_resume_day") or "").strip()
            cand_resume_day = raw_resume_day or cand_resume_dt.astimezone(ny_tz).date().isoformat()
            if cand_resume_day == today_str and cand_resume_dt <= ref_now:
                resume_dt = cand_resume_dt
                resume_active = True
        except Exception:
            resume_dt = None
            resume_active = False

    # Operator-authorized post-fix resume epoch (optional, set ONLY on explicit audited weekly/epoch reset):
    # suppresses pre-epoch closed losses across the next-morning 24h boundary without mutating intraday_resume_active.
    resume_epoch_dt: Optional[datetime] = None
    raw_epoch_at = rm.get("resume_epoch_at")
    if raw_epoch_at:
        try:
            cand_epoch_dt = parse_timestamp(str(raw_epoch_at)).astimezone(timezone.utc)
            if cand_epoch_dt <= ref_now:
                resume_epoch_dt = cand_epoch_dt
        except Exception:
            resume_epoch_dt = None

    recent_opt_closes: List[Tuple[str, str, float, str]] = []
    if mem_db_path is not None:
        p = Path(mem_db_path)
        if p.is_file():
            try:
                with closing(sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, timeout=15.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=15000;")
                    tbl = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='option_sim_anchors'"
                    ).fetchone()
                    if tbl:
                        for sym, rpnl, ex_ts, ex_rsn in conn.execute(
                            """
                            SELECT symbol, realized_pnl, exit_ts, exit_reason
                            FROM option_sim_anchors
                            WHERE status = 'closed' AND realized_pnl IS NOT NULL AND exit_ts IS NOT NULL
                              AND REPLACE(REPLACE(exit_ts, ' ', 'T'), 'Z', '+00:00') >= ?
                            ORDER BY REPLACE(REPLACE(exit_ts, ' ', 'T'), 'Z', '+00:00') DESC
                            LIMIT 12
                            """,
                            (cutoff_24h,),
                        ).fetchall():
                            recent_opt_closes.append(
                                (str(sym or "").upper(), str(ex_ts or ""), _finite(rpnl, 0.0), str(ex_rsn or ""))
                            )
            except Exception:
                recent_opt_closes = []

    consecutive_opt_losses = 0
    today_stop_count = 0
    streak_broken = False
    blocked_clusters: Dict[str, float] = {}
    tmap = {str(k).upper(): str(v) for k, v in (themes_map or {}).items()}
    for sym, ex_ts, rpnl, ex_rsn in recent_opt_closes:
        ex_dt: Optional[datetime] = None
        try:
            ex_dt = parse_timestamp(ex_ts).astimezone(timezone.utc)
            ex_day_ny = ex_dt.astimezone(ny_tz).date().isoformat()
        except Exception:
            ex_day_ny = ex_ts[:10]

        # Preserve active <20m anti-tilt cluster cooldowns even across an authorized intraday resume
        if rpnl <= float(caution_loss_usd) and ex_dt is not None:
            try:
                mins_ago = (ref_now - ex_dt).total_seconds() / 60.0
                if 0.0 <= mins_ago < float(cluster_cooldown_minutes):
                    if sym in CRYPTO_MINERS_BETA_SYMBOLS:
                        cl = CRYPTO_MINERS_BETA_CLUSTER
                    else:
                        cl = tmap.get(sym, f"sym:{sym}")
                    rem_m = round(float(cluster_cooldown_minutes) - mins_ago, 1)
                    blocked_clusters[cl] = max(blocked_clusters.get(cl, 0.0), rem_m)
            except Exception:
                pass

        if streak_broken:
            continue
        eff_filter_dt = resume_dt if (resume_active and resume_dt is not None) else None
        if resume_epoch_dt is not None and (eff_filter_dt is None or resume_epoch_dt > eff_filter_dt):
            eff_filter_dt = resume_epoch_dt
        if eff_filter_dt is not None:
            if ex_dt is not None:
                if ex_dt < eff_filter_dt:
                    continue
            else:
                norm_ex_ts = ex_ts.replace(" ", "T").replace("Z", "+00:00")
                if norm_ex_ts < eff_filter_dt.isoformat():
                    continue

        if rpnl <= float(caution_loss_usd):
            consecutive_opt_losses += 1
            if ex_day_ny == today_str:
                today_stop_count += 1
        elif rpnl >= 10.0:
            streak_broken = True  # Verified winner breaks consecutive loss streak

    if consecutive_opt_losses >= 2 or intraday_dd <= float(preservation_dd_frac):
        mode = "CAPITAL_PRESERVATION"
        size_mult = 0.50
        extra_confluence = 1
        require_regime_aligned = True
    elif consecutive_opt_losses >= 1 or today_stop_count >= 1 or intraday_dd <= float(caution_dd_frac):
        mode = "CAUTION"
        size_mult = 0.75
        extra_confluence = 1
        require_regime_aligned = False
    else:
        mode = "NORMAL"
        size_mult = 1.00
        extra_confluence = 0
        require_regime_aligned = False

    return {
        "observed_at": utcnow(),
        "mode": mode,
        "size_mult": size_mult,
        "extra_confluence": extra_confluence,
        "require_regime_aligned": require_regime_aligned,
        "consecutive_opt_losses": consecutive_opt_losses,
        "today_stop_count": today_stop_count,
        "intraday_drawdown_frac": round(intraday_dd, 5),
        "blocked_clusters": blocked_clusters,
        "intraday_resume_active": resume_active,
        "intraday_resume_at": resume_dt.isoformat() if (resume_active and resume_dt is not None) else None,
    }
