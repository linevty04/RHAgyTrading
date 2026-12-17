"""
Portfolio Greek & Barbell Treasury Risk Engine (Milestone 3 + SOTA-6 RMT Stress CVaR).

Implements institutional barbell treasury management, SPY beta-weighted delta corridor
with Full-Revaluation 1% SPY factor sensitivity, Gamma-Rent-aware daily theta burn ceiling,
Marchenko-Pastur RMT eigen-cluster concentration cap, tenor corridors (7-35 DTE),
stop-adjusted Vol-Parity CVaR-Kelly sizing, and exact Full-BSM correlated Stress CVaR.

Features:
- F13: Treasury Barbell Reserve Floor max($1,000, 0.30 * NAV) & 70% Options Pool Cap.
- F14: SPY Beta-Weighted Dollar Delta Corridor (|Delta_port| <= 1.35*NAV aligned, <= 0.65*NAV neutral).
- F15: Configurable Daily Theta Burn Ceiling (default 0.45% NAV / day, 0.85% in options-centric mode)
       + per-trade Gamma-Rent Efficiency check (|theta| / (0.5 * gamma * S^2 * sigma_1d^2 * 100) <= 1.40).
- F16: Marchenko-Pastur Cluster Concentration Cap (cluster capital <= 28% of active options pool)
       with signed cluster-hedge netting and dynamic RMT eigen-clusters.
- F17: Stop-Adjusted Risk-Per-Contract Vol-Parity Fractional CVaR-Kelly Options Sizing (q in {1..max_contracts}).
- SOTA-6: Marchenko-Pastur eigenvalue-denoised RMT clusters & Full-BSM correlated Stress CVaR.
- Tenor Corridor: Strictly 7-35 DTE, hard rejection of <= 4 DTE entries.
"""

from __future__ import annotations

from contextlib import closing
import copy
from datetime import date
import json
import math
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .types import OrderIntent, compute_config_hash, validate_control_config

# Unified high-beta crypto & AI-miner peer group (prevent correlated miners from saturating the delta corridor)
CRYPTO_MINERS_BETA_CLUSTER = "crypto_miners_beta"
CRYPTO_MINERS_BETA_SYMBOLS = frozenset({
    "IREN", "WULF", "MARA", "RIOT", "CLSK", "CIFR", "BITF", "HUT", "COIN", "MSTR", "IBIT",
})

# Canonical SPY beta table shared across portfolio_greeks.py, service.py, and option_sim_tracker.py (83 symbols)
DEFAULT_SYMBOL_BETAS: Dict[str, float] = {
    "SPY": 1.00, "QQQ": 1.18, "IWM": 1.25, "SMH": 1.45, "XLK": 1.18, "XLF": 1.05, "XLE": 0.95,
    "TLT": -0.25, "SLV": 0.70, "GLD": 0.15, "IBIT": 1.85, "XBI": 1.25, "KRE": 1.20, "ARKK": 1.75,
    "EEM": 0.85, "EWZ": 1.05, "FXI": 0.90,
    "NVDA": 1.75, "AAPL": 1.05, "MSFT": 1.12, "AMZN": 1.28, "META": 1.35, "GOOGL": 1.10,
    "TSLA": 2.05, "AMD": 1.82, "NFLX": 1.25, "PLTR": 1.95, "SOFI": 1.65, "INTC": 1.25,
    "SMCI": 2.15, "BAC": 1.18, "UBER": 1.35, "MARA": 2.45, "O": 0.65, "CCL": 1.65,
    "WFC": 1.10, "NKE": 1.05, "BMY": 0.55, "NVO": 0.75, "PFE": 0.60, "PYPL": 1.35,
    "VZ": 0.45, "CMCSA": 0.90, "IONQ": 2.20, "OXY": 1.15, "SLB": 1.20,
    "COIN": 2.35, "MU": 1.55, "AVGO": 1.48, "HOOD": 1.85, "DIS": 1.10, "F": 1.30,
    "GDX": 0.75, "UNG": 0.45, "IEF": -0.18, "SHY": -0.05, "BND": -0.10, "AGG": -0.10, "TMF": -0.75,
    "IREN": 2.35, "WULF": 2.30, "CLSK": 2.35, "CIFR": 2.30, "BITF": 2.30, "HUT": 2.30, "MSTR": 2.50,
    "APLD": 2.25, "NU": 1.45, "RIOT": 2.45,
    "ASTS": 2.10, "RKLB": 2.05, "OKLO": 2.15, "HIMS": 1.75, "BABA": 1.20,
    "RBLX": 1.60, "AAL": 1.55, "DAL": 1.35, "RIVN": 1.90, "GM": 1.30, "FCX": 1.45,
    "ARM": 1.85, "XOM": 0.85, "CVX": 0.90,
}
# Backward-compatibility alias
DEFAULT_PORTFOLIO_SYMBOL_BETAS: Dict[str, float] = DEFAULT_SYMBOL_BETAS
DEFAULT_DYNAMIC_SYMBOL_BETA = 1.25

# Canonical cluster mapping for the 36-chain NAV- & theta-matched options_core_universe + macro benchmarks + crypto miners
DEFAULT_SYMBOL_CLUSTER_MAP: Dict[str, str] = {
    "SPY": "broad_index_etf",
    "QQQ": "broad_index_etf",
    "IWM": "broad_index_etf",
    "XLF": "traditional_banking",
    "KRE": "traditional_banking",
    "BAC": "traditional_banking",
    "WFC": "traditional_banking",
    "XLE": "energy_commodities",
    "XOM": "energy_commodities",
    "CVX": "energy_commodities",
    "OXY": "energy_commodities",
    "SLB": "energy_commodities",
    "XLK": "cloud_megacap",
    "AAPL": "cloud_megacap",
    "MSFT": "cloud_megacap",
    "META": "cloud_megacap",
    "GOOGL": "cloud_megacap",
    "AMZN": "cloud_ecommerce",
    "TLT": "fixed_income_rates",
    "IEF": "fixed_income_rates",
    "SHY": "fixed_income_rates",
    "BND": "fixed_income_rates",
    "AGG": "fixed_income_rates",
    "TMF": "fixed_income_rates",
    "SLV": "precious_metals",
    "GLD": "precious_metals",
    "IBIT": CRYPTO_MINERS_BETA_CLUSTER,
    "MARA": CRYPTO_MINERS_BETA_CLUSTER,
    "RIOT": CRYPTO_MINERS_BETA_CLUSTER,
    "IREN": CRYPTO_MINERS_BETA_CLUSTER,
    "WULF": CRYPTO_MINERS_BETA_CLUSTER,
    "CLSK": CRYPTO_MINERS_BETA_CLUSTER,
    "CIFR": CRYPTO_MINERS_BETA_CLUSTER,
    "BITF": CRYPTO_MINERS_BETA_CLUSTER,
    "HUT": CRYPTO_MINERS_BETA_CLUSTER,
    "COIN": CRYPTO_MINERS_BETA_CLUSTER,
    "MSTR": CRYPTO_MINERS_BETA_CLUSTER,
    "XBI": "biotech_healthcare",
    "ARKK": "growth_innovation_etf",
    "EEM": "emerging_markets_etf",
    "EWZ": "emerging_markets_etf",
    "FXI": "emerging_markets_etf",
    "NFLX": "digital_streaming",
    "PLTR": "ai_enterprise",
    "SOFI": "fintech_banking",
    "PYPL": "fintech_payments",
    "SMH": "ai_semiconductors",
    "NVDA": "ai_semiconductors",
    "AMD": "ai_semiconductors",
    "MU": "ai_semiconductors",
    "AVGO": "ai_semiconductors",
    "ARM": "ai_semiconductors",
    "INTC": "ai_semiconductors",
    "SMCI": "ai_infrastructure",
    "UBER": "mobility_tech",
    "O": "finance_reit",
    "CCL": "travel_hospitality",
    "NKE": "consumer_discretionary",
    "BMY": "healthcare_pharma",
    "NVO": "healthcare_pharma",
    "PFE": "healthcare_pharma",
    "VZ": "telecom_infrastructure",
    "CMCSA": "telecom_media",
    "IONQ": "quantum_computing",
    "GDX": "precious_metals",
    "UNG": "energy_commodities",
    "APLD": "ai_infrastructure",
    "HOOD": "fintech_brokerage",
    "NU": "fintech_banking",
    "ASTS": "aerospace_defense",
    "RKLB": "aerospace_defense",
    "OKLO": "nuclear_clean_energy",
    "HIMS": "healthcare_pharma",
    "BABA": "china_ecommerce",
    "RBLX": "entertainment_media",
    "AAL": "travel_hospitality",
    "DAL": "travel_hospitality",
    "RIVN": "automotive_mobility",
    "GM": "automotive_mobility",
    "F": "automotive_mobility",
    "TSLA": "automotive_ai",
    "FCX": "industrial_materials",
}

_SQRT_2 = math.sqrt(2.0)
_SQRT_252 = math.sqrt(252.0)


def _norm_cdf(x: float) -> float:
    """Fast standard normal CDF using math.erf (zero external dependencies)."""
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def bsm_option_price(
    spot: float,
    strike: float,
    t_years: float,
    r: float = 0.045,
    q: float = 0.0,
    sigma: float = 0.50,
    option_type: str = "call",
) -> float:
    """Exact Black-Scholes-Merton option valuation with American intrinsic floor (< 1 us)."""
    s = float(spot or 0.0)
    k = float(strike or 0.0)
    if s <= 0.0 or k <= 0.0 or not (math.isfinite(s) and math.isfinite(k)):
        return 0.0
    is_call = not str(option_type or "call").strip().lower().startswith("p")
    intrinsic = max(0.0, s - k) if is_call else max(0.0, k - s)
    t = float(t_years or 0.0)
    vol = float(sigma or 0.0)
    if t <= 1e-6 or vol <= 1e-6 or not (math.isfinite(t) and math.isfinite(vol)):
        return intrinsic
    sqrt_t = math.sqrt(t)
    vol_sqrt_t = vol * sqrt_t
    d1 = (math.log(s / k) + (r - q + 0.5 * vol * vol) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    df_r = math.exp(-r * t)
    df_q = math.exp(-q * t)
    if is_call:
        px = s * df_q * _norm_cdf(d1) - k * df_r * _norm_cdf(d2)
    else:
        px = k * df_r * _norm_cdf(-d2) - s * df_q * _norm_cdf(-d1)
    return max(intrinsic, px) if math.isfinite(px) else intrinsic


def _extract_dte_days(obj: Mapping[str, Any], default: float = 14.0) -> Optional[float]:
    """Extracts finite DTE in days from a position or quote mapping."""
    for key in ("dte", "dte_days"):
        if obj.get(key) is not None:
            try:
                v = float(obj[key])
                if math.isfinite(v) and v > 0.0:
                    return v
            except (TypeError, ValueError):
                pass
    exp_raw = str(obj.get("expiration_date") or obj.get("expiration") or "").strip()[:10]
    if exp_raw:
        try:
            exp_d = date.fromisoformat(exp_raw)
            ref_raw = str(obj.get("session_date") or "").strip()[:10]
            ref_d = date.fromisoformat(ref_raw) if ref_raw else date.today()
            return float(max(1, (exp_d - ref_d).days))
        except ValueError:
            pass
    return default


def compute_option_spy_factor_delta_usd(
    *,
    spot: float,
    strike: float,
    dte_days: float,
    iv: float,
    option_type: str,
    beta_spy: float,
    quantity: float = 1.0,
    side: str = "long",
    delta: Optional[float] = None,
    cost_basis: Optional[float] = None,
    market_value: Optional[float] = None,
    mark_price: Optional[float] = None,
    multiplier: float = 100.0,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.0,
    stress_spy_shock: float = 0.25,
) -> float:
    """
    Full-Revaluation 1% SPY Factor Sensitivity bounded by option economics.

    Replaces the asymmetric `_cap_d_usd = cap_base * |beta| * (|delta|/0.25)` formula that
    produced -$2,726 dollar-delta on a $310 max-loss IREN put:
    1. Reprices the option via exact BSM under ±1% SPY moves (`S * exp(±0.01 * beta)`),
       converting 1% SPY P&L sensitivity to dollar-delta units (`100 * dV_1pct`).
    2. For long options (defined maximum loss = premium outlay), caps dollar-delta
       symmetrically by the exact adverse-side BSM loss under a `stress_spy_shock` (25%)
       SPY move divided by `stress_spy_shock`, strictly <= `max_loss / stress_spy_shock`
       (never inflated by `|beta|`, since higher beta hits zero premium faster without
       increasing maximum loss).
    """
    q_n = float(quantity or 0.0)
    if q_n <= 0.0:
        return 0.0
    mult = float(multiplier or 100.0)
    side_sign = -1.0 if str(side or "long").strip().lower() == "short" else 1.0
    s = float(spot or 0.0)
    k = float(strike or 0.0)
    b = float(beta_spy if beta_spy is not None else 1.0)
    if not math.isfinite(b):
        b = 1.0
    sig = float(iv or 0.0)
    t = max(1.0 / 3650.0, float(dte_days or 14.0) / 365.0)

    if s > 0.0 and k > 0.0 and sig > 1e-4:
        v0 = bsm_option_price(s, k, t, risk_free_rate, dividend_yield, sig, option_type)
        s_up = max(1e-4, s * math.exp(0.01 * b))
        s_dn = max(1e-4, s * math.exp(-0.01 * b))
        v_up = bsm_option_price(s_up, k, t, risk_free_rate, dividend_yield, sig, option_type)
        v_dn = bsm_option_price(s_dn, k, t, risk_free_rate, dividend_yield, sig, option_type)
        reval_1pct_pnl = 0.5 * (v_up - v_dn) * mult * q_n * side_sign
        reval_delta_usd = 100.0 * reval_1pct_pnl
    elif delta is not None and s > 0.0:
        v0 = max(0.0, float(mark_price or 0.0))
        reval_delta_usd = q_n * mult * (float(delta) * side_sign) * b * s
    else:
        return 0.0

    if abs(reval_delta_usd) <= 1e-9 or not math.isfinite(reval_delta_usd):
        return 0.0

    if side_sign < 0.0:
        # Short options carry uncapped tail exposure; do not cap by premium received
        return round(reval_delta_usd, 2)

    # Anchor defined max-loss strictly to ACTUAL option outlay (cost_basis / market_value / mark_price),
    # falling back to theoretical BSM v0 ONLY when actual premium/cost/value is absent.
    actual_outlay = max(float(cost_basis or 0.0), float(market_value or 0.0))
    if actual_outlay <= 0.0 and mark_price is not None and float(mark_price or 0.0) > 0.0:
        actual_outlay = float(mark_price) * mult * q_n
    max_loss_usd = actual_outlay if actual_outlay > 0.0 else (v0 * mult * q_n)
    if max_loss_usd <= 0.0:
        return round(reval_delta_usd, 2)

    h = max(0.10, min(0.50, float(stress_spy_shock or 0.25)))
    if s > 0.0 and k > 0.0 and sig > 1e-4:
        s_p = max(1e-4, s * math.exp(h * b))
        s_m = max(1e-4, s * math.exp(-h * b))
        loss_p = max(0.0, v0 - bsm_option_price(s_p, k, t, risk_free_rate, dividend_yield, sig, option_type)) * mult * q_n
        loss_m = max(0.0, v0 - bsm_option_price(s_m, k, t, risk_free_rate, dividend_yield, sig, option_type)) * mult * q_n
        adverse_loss = min(max_loss_usd, max(loss_p, loss_m))
        econ_cap = min(max_loss_usd / h, max(max_loss_usd, adverse_loss / h))
    else:
        econ_cap = max_loss_usd / h

    bounded = math.copysign(min(abs(reval_delta_usd), econ_cap), reval_delta_usd)
    return round(bounded, 2)


def compute_gamma_rent_ratio(
    theta: Any,
    gamma: Any,
    spot: Any,
    iv: Any,
) -> Optional[float]:
    """
    Computes the Gamma-Rent Efficiency ratio for long-gamma option positions:
        |theta_daily_usd| / (0.5 * gamma * S^2 * sigma_1d^2 * 100)
    where theta_daily_usd = |theta_per_share| * 100 and sigma_1d = iv / sqrt(252).
    Returns None when theta >= 0 (positive carry) or when gamma/spot/iv are unavailable.
    """
    try:
        th = float(theta) if theta is not None else 0.0
        gm = float(gamma) if gamma is not None else 0.0
        sp = float(spot) if spot is not None else 0.0
        vol = float(iv) if iv is not None else 0.0
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(th) and math.isfinite(gm) and math.isfinite(sp) and math.isfinite(vol)):
        return None
    if th >= 0.0 or gm <= 0.0 or sp <= 0.0 or vol <= 0.0:
        return None
    sigma_1d = vol / _SQRT_252
    gamma_rent_usd = 0.5 * gm * (sp * sp) * (sigma_1d * sigma_1d) * 100.0
    if gamma_rent_usd <= 1e-8:
        return None
    return abs(th) * 100.0 / gamma_rent_usd


def resolve_symbol_cluster(
    symbol: str,
    config: Optional[dict] = None,
    sector: Optional[str] = None,
    rmt_clusters: Optional[Mapping[str, Any]] = None,
) -> str:
    """
    Resolves a symbol into its canonical risk cluster:
    - Empty/missing symbol -> "unclassified"
    - All high-beta crypto & AI-miner peers -> unified "crypto_miners_beta"
    - Live Marchenko-Pastur RMT eigen-cluster override when supplied
    - Configured themes or canonical DEFAULT_SYMBOL_CLUSTER_MAP entries -> mapped cluster
    - Unknown / dynamic discovery symbols -> non-colliding sector or "dynamic:<SYMBOL>"
    """
    sym_u = str(symbol or "").strip().upper()
    if not sym_u:
        return "unclassified"
    if sym_u in CRYPTO_MINERS_BETA_SYMBOLS:
        return CRYPTO_MINERS_BETA_CLUSTER
    if isinstance(rmt_clusters, Mapping):
        rmt_map = rmt_clusters.get("clusters") if isinstance(rmt_clusters.get("clusters"), Mapping) else rmt_clusters
        rmt_cl = rmt_map.get(sym_u)
        if isinstance(rmt_cl, str) and rmt_cl.strip() and rmt_cl.strip() != "unclassified":
            return rmt_cl.strip()
    themes = (config or {}).get("themes") or {}
    if sym_u in themes and themes[sym_u]:
        t_val = str(themes[sym_u]).strip()
        if t_val and t_val != "unclassified":
            return t_val
    if sym_u in DEFAULT_SYMBOL_CLUSTER_MAP:
        return DEFAULT_SYMBOL_CLUSTER_MAP[sym_u]
    sec_clean = str(sector or "").strip().lower().replace(" ", "_")
    if sec_clean and sec_clean != "unclassified":
        return f"sector:{sec_clean}"
    return f"dynamic:{sym_u}"


def resolve_symbol_beta(
    symbol: str,
    beta_override: Any = None,
    *,
    cluster: Optional[str] = None,
) -> float:
    """
    Resolves a finite SPY beta for portfolio delta-corridor calculations without errors on
    unknown dynamic discovery symbols or missing/NaN overrides.
    """
    if beta_override is not None:
        try:
            b_val = float(beta_override)
            if math.isfinite(b_val) and b_val != 0.0:
                return max(-5.0, min(5.0, b_val))
        except (TypeError, ValueError):
            pass
    sym_u = str(symbol or "").strip().upper()
    if not sym_u:
        return 1.0
    if sym_u in DEFAULT_SYMBOL_BETAS:
        return DEFAULT_SYMBOL_BETAS[sym_u]
    if cluster == CRYPTO_MINERS_BETA_CLUSTER or sym_u in CRYPTO_MINERS_BETA_SYMBOLS:
        return 2.30
    if sym_u in DEFAULT_SYMBOL_CLUSTER_MAP:
        return 1.0
    return DEFAULT_DYNAMIC_SYMBOL_BETA


class PortfolioGreekEngine:
    """
    Evaluates institutional barbell treasury and portfolio Greeks admission for option orders.
    """

    def __init__(self, config: Optional[dict] = None, config_hash: Optional[str] = None):
        self._config: Dict[str, Any] = {}
        self.config_hash: str = ""
        self.reload_config(config or {}, config_hash=config_hash)

    @property
    def config(self) -> Dict[str, Any]:
        return self._config

    @config.setter
    def config(self, new_cfg: Optional[dict]) -> None:
        self.reload_config(new_cfg)

    def reload_config(self, new_cfg: Optional[dict], config_hash: Optional[str] = None) -> str:
        """Two-phase atomic config reload: validate and parse all thresholds BEFORE mutating state (C04/L04)."""
        if new_cfg is not None and not isinstance(new_cfg, dict):
            raise ValueError("PortfolioGreekEngine config must be a dict or None")
        cfg = copy.deepcopy(new_cfg or {})
        validate_control_config(cfg, require_core_keys=False)

        def _req_float(key: str, default: float) -> float:
            raw = cfg.get(key, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"PortfolioGreekEngine config {key} must be a finite real number (got {raw!r})")
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(f"PortfolioGreekEngine config {key} must be finite (got {raw!r})")
            return val

        def _opt_float(key: str) -> Optional[float]:
            if key not in cfg:
                return None
            raw = cfg[key]
            if raw is None:
                raise ValueError(f"PortfolioGreekEngine config {key} must be a finite real number (got None)")
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"PortfolioGreekEngine config {key} must be a finite real number (got {raw!r})")
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(f"PortfolioGreekEngine config {key} must be finite (got {raw!r})")
            return val

        def _req_int(key: str, default: int) -> int:
            raw = cfg.get(key, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"PortfolioGreekEngine config {key} must be an integer (got {raw!r})")
            f = float(raw)
            if not math.isfinite(f) or f != int(f):
                raise ValueError(f"PortfolioGreekEngine config {key} must be an integer (got {raw!r})")
            return int(f)

        # Phase 1: Evaluate and validate EVERY scalar attribute into a local staging dict before publishing
        new_hash = str(config_hash) if config_hash else compute_config_hash(cfg)
        base_theta = _req_float("max_daily_theta_burn_fraction", 0.0045)
        theta_cap = _req_float("theta_burn_pct_cap", base_theta) if "theta_burn_pct_cap" in cfg else base_theta
        staged = {
            "cash_floor_usd": _req_float("cash_floor_usd", 1000.0),
            "cash_floor_fraction": _req_float("cash_floor_nav_fraction", 0.30),
            "hard_cash_floor_usd": _opt_float("hard_cash_floor_usd"),
            "hard_cash_floor_fraction": _opt_float("hard_cash_floor_nav_fraction"),
            "active_options_pool_fraction": _req_float("active_options_pool_nav_fraction", 0.70),
            "hard_options_loss_ceiling": _opt_float("hard_options_loss_ceiling"),
            "hard_aggregate_risk_ceiling": _opt_float("hard_aggregate_risk_ceiling"),
            "hard_theme_ceiling": _opt_float("hard_theme_ceiling"),
            "base_risk_fraction": _req_float("option_risk_base_fraction", 0.08),
            "max_risk_fraction": _req_float("option_risk_max_fraction", 0.12),
            "base_theta_burn_pct_cap": base_theta,
            "theta_burn_pct_cap": theta_cap,
            "max_gamma_rent_ratio": _req_float("max_gamma_rent_ratio", 1.40),
            "cluster_cap_pct": _req_float("max_cluster_fraction", 0.28),
            "crypto_miners_cluster_cap_pct": _req_float("crypto_miners_max_cluster_fraction", 0.18),
            "crypto_miners_max_positions": max(1, _req_int("crypto_miners_max_positions", 1)),
            "crypto_miners_delta_corridor_pct": _req_float("crypto_miners_max_delta_corridor_fraction", 0.45),
            "min_dte": _req_int("tenor_min_dte", 7),
            "max_dte": _req_int("tenor_max_dte", 35),
            "prohibited_dte": _req_int("tenor_prohibited_dte", 4),
            "delta_corridor_aligned": _req_float("delta_corridor_aligned_multiplier", 1.35),
            "delta_corridor_neutral": _req_float("delta_corridor_neutral_multiplier", 0.65),
            "enforce_regime_sign": bool(cfg.get("sniper_options_calibration", False)),
            "rmt_stress_cvar_enabled": bool(cfg.get("rmt_stress_cvar_enabled", False)),
        }
        if staged["min_dte"] > staged["max_dte"]:
            raise ValueError(f"tenor_min_dte ({staged['min_dte']}) must be <= tenor_max_dte ({staged['max_dte']})")

        # Phase 2: Atomic commit (cannot raise)
        self._config = cfg
        self.config_hash = new_hash
        for attr_name, attr_val in staged.items():
            setattr(self, attr_name, attr_val)
        return self.config_hash

    def calculate_portfolio_greeks(self, account: dict, spy_price: float = 590.0) -> dict:
        """
        Calculates aggregate portfolio Greeks across all active option positions.

        Returns dict containing:
        - net_spy_beta_delta_usd: float (beta-weighted dollar delta)
        - daily_theta_usd: float (aggregate daily dollar theta decay)
        - cluster_allocations: Dict[str, float] (capital allocated per cluster/theme)
        - cluster_counts: Dict[str, int] (active position count per cluster/theme)
        - cluster_delta_usd: Dict[str, float] (beta-weighted dollar delta per cluster/theme)
        - gamma_1pct_usd: float (dollar-delta change per 1% spot move)
        - gamma_1pct_pnl_usd: float (true 1% SPY gamma P&L = 0.5 * q * 100 * gamma * (0.01 * beta * S)^2)
        - vega_1pct_usd: float
        - current_options_val: float
        """
        raw_positions = account.get("option_positions") or {}
        if isinstance(raw_positions, dict):
            positions_iter = raw_positions.values()
        elif isinstance(raw_positions, list):
            positions_iter = raw_positions
        else:
            positions_iter = []

        rmt_clusters = account.get("rmt_clusters") if isinstance(account.get("rmt_clusters"), Mapping) else None

        net_spy_delta_usd = 0.0
        daily_theta_usd = 0.0
        net_gamma_usd = 0.0
        net_gamma_pnl_usd = 0.0
        net_vega_usd = 0.0
        current_options_val = 0.0
        cluster_allocations: Dict[str, float] = {}
        cluster_counts: Dict[str, int] = {}
        cluster_delta_usd: Dict[str, float] = {}

        for pos in positions_iter:
            if not isinstance(pos, dict):
                continue
            qty = float(pos.get("quantity", 0) or 0)
            if qty <= 0:
                continue
            pos_sym_u = str(pos.get("symbol") or "").strip().upper()
            side_str = str(pos.get("side") or "long").lower()
            side_sign = -1.0 if side_str == "short" else 1.0
            delta = float(pos.get("delta", 0.0) or 0.0) * side_sign
            theta = float(pos.get("theta", 0.0) or 0.0) * side_sign
            gamma = float(pos.get("gamma", 0.0) or 0.0) * side_sign
            vega = float(pos.get("vega", 0.0) or 0.0) * side_sign
            spot = float(pos.get("spot") or pos.get("strike_price") or spy_price or 100.0)
            raw_cl = pos.get("cluster") or pos.get("theme")
            if pos_sym_u in CRYPTO_MINERS_BETA_SYMBOLS:
                cluster = CRYPTO_MINERS_BETA_CLUSTER
            elif raw_cl and str(raw_cl) != "unclassified":
                cluster = str(raw_cl)
            else:
                cluster = resolve_symbol_cluster(pos_sym_u, self.config, sector=pos.get("sector"), rmt_clusters=rmt_clusters)
            beta = resolve_symbol_beta(pos_sym_u, beta_override=pos.get("beta_spy"), cluster=cluster)
            mult = float(pos.get("multiplier", 100.0) or 100.0)
            default_cost = float(pos.get("average_premium", 0.0) or 0.0) * mult * qty
            cost_basis = float(pos.get("cost_basis") if pos.get("cost_basis") is not None else (default_cost if default_cost > 0 else 100.0))
            default_mv = float(pos.get("mark_price", 0.0) or 0.0) * mult * qty
            market_val = float(pos.get("market_value") if pos.get("market_value") is not None else (default_mv if default_mv > 0 else cost_basis))

            # Full-Revaluation 1% SPY Factor Sensitivity when explicit delta_usd is absent & full option contract specs exist;
            # preserves exact linear dollar-delta for synthetic/minimal dicts missing strike/iv/option_type.
            if pos.get("delta_usd") is not None:
                delta_usd = float(pos["delta_usd"])
            else:
                pos_strike = pos.get("strike_price") if pos.get("strike_price") is not None else pos.get("strike")
                pos_iv = pos.get("iv") if pos.get("iv") is not None else pos.get("implied_volatility")
                pos_ot = pos.get("option_type") or pos.get("type")
                if pos_strike is not None and pos_iv is not None and pos_ot and float(pos_iv or 0.0) > 1e-4:
                    pos_dte = _extract_dte_days(pos, default=14.0) or 14.0
                    delta_usd = compute_option_spy_factor_delta_usd(
                        spot=spot,
                        strike=float(pos_strike),
                        dte_days=pos_dte,
                        iv=float(pos_iv),
                        option_type=str(pos_ot),
                        beta_spy=beta,
                        quantity=qty,
                        side=side_str,
                        delta=pos.get("delta"),
                        cost_basis=cost_basis,
                        market_value=market_val,
                        mark_price=pos.get("mark_price") or pos.get("average_premium"),
                        multiplier=mult,
                    )
                else:
                    delta_usd = qty * mult * delta * beta * spot

            net_spy_delta_usd += delta_usd
            daily_theta_usd += qty * mult * theta
            net_gamma_usd += qty * mult * gamma * (spot * 0.01) * spot
            net_gamma_pnl_usd += 0.5 * qty * mult * gamma * ((0.01 * beta * spot) ** 2)
            net_vega_usd += qty * mult * vega
            current_options_val += market_val
            cluster_allocations[cluster] = cluster_allocations.get(cluster, 0.0) + cost_basis
            cluster_counts[cluster] = cluster_counts.get(cluster, 0) + 1
            cluster_delta_usd[cluster] = round(cluster_delta_usd.get(cluster, 0.0) + delta_usd, 2)

        return {
            "net_spy_beta_delta_usd": round(net_spy_delta_usd, 2),
            "daily_theta_usd": round(daily_theta_usd, 2),
            "gamma_1pct_usd": round(net_gamma_usd, 2),
            "gamma_1pct_pnl_usd": round(net_gamma_pnl_usd, 4),
            "vega_1pct_usd": round(net_vega_usd, 2),
            "current_options_val": round(current_options_val, 2),
            "cluster_allocations": cluster_allocations,
            "cluster_counts": cluster_counts,
            "cluster_delta_usd": cluster_delta_usd,
        }

    def evaluate_greek_admission(
        self,
        greeks: dict,
        candidate_intent: OrderIntent,
        account: dict,
        regime: str = "BULL",
        enforce_regime_sign: Optional[bool] = None,
    ) -> Tuple[bool, str, int]:
        """
        Evaluates barbell treasury constraints and portfolio Greek corridors for a candidate OrderIntent.

        Checks:
        1. Tenor Corridor: strictly 7-35 DTE, hard rejection of <= 4 DTE.
        2. Untouchable Cash Floor: max($1,000, 0.30 * NAV).
        3. Active Options Pool: <= 70% of NAV.
        4. Per-Trade Risk Ceiling: planned loss <= 12% of NAV (14% Apex).
        5. Daily Theta Burn & Gamma-Rent Efficiency.
        6. Marchenko-Pastur Cluster Cap: <= 28% of active options pool (with signed cluster-hedge netting).
        7. SPY Beta-Weighted Delta Corridor: |DollarDelta_port| <= 1.35*NAV (BULL/BEAR) or <= 0.65*NAV (neutral).
        8. Optional SOTA-6 Full-BSM Correlated Stress CVaR survival floor check when enabled.

        Returns:
            Tuple[bool, str, int]: (allowed, reason, max_contracts)
        """
        nav = float(account.get("equity", 3474.0))
        if account.get("liquidatable_reserve") is not None:
            uncommitted_cash = float(account["liquidatable_reserve"])
        else:
            uncommitted_cash = float(
                account.get("cash") if account.get("cash") is not None else account.get("buying_power", 1300.0)
            )
            if bool(account.get("allow_equity_backed_cash_floor") or account.get("is_perfect_storm")) and account.get("equity_value") is not None:
                uncommitted_cash += max(0.0, float(account.get("equity_value") or 0.0))
        if bool(account.get("is_perfect_storm")):
            if account.get("liquidatable_reserve") is None and account.get("equity_value") is None:
                uncommitted_cash += float(account.get("equity_value", 0.0) or 0.0)
            cash_floor = round(max(min(self.cash_floor_usd, 750.0), nav * min(self.cash_floor_fraction, 0.20)), 2)
            if account.get("dynamic_continuation_padding_usd") is not None:
                cash_floor = round(max(cash_floor, float(account["dynamic_continuation_padding_usd"])), 2)
        else:
            cash_floor = max(self.cash_floor_usd, self.cash_floor_fraction * nav)

        # L05: Recompute hard cash floor strictly from trusted config; never weakened by account hints or storm mode
        hard_floor_usd = float(self.hard_cash_floor_usd) if getattr(self, "hard_cash_floor_usd", None) is not None else 0.0
        hard_floor_frac = float(self.hard_cash_floor_fraction) if getattr(self, "hard_cash_floor_fraction", None) is not None else 0.0
        hard_cash_floor = round(max(hard_floor_usd, nav * hard_floor_frac), 2)
        if hard_cash_floor > cash_floor:
            cash_floor = hard_cash_floor

        eff_pool_frac = (
            min(self.active_options_pool_fraction, self.hard_options_loss_ceiling)
            if self.hard_options_loss_ceiling is not None
            else self.active_options_pool_fraction
        )
        active_options_pool_cap = eff_pool_frac * nav
        if isinstance(account.get("option_positions"), dict):
            current_options_val = sum(
                float(p.get("market_value") if p.get("market_value") is not None else (float(p.get("mark_price") or p.get("average_premium") or 0.0) * float(p.get("multiplier") or 100.0) * float(p.get("quantity") or 0.0)))
                for p in account.get("option_positions", {}).values()
                if isinstance(p, dict)
            )
        elif isinstance(account.get("option_positions"), list):
            current_options_val = sum(
                float(p.get("market_value") if p.get("market_value") is not None else (float(p.get("mark_price") or p.get("average_premium") or 0.0) * float(p.get("multiplier") or 100.0) * float(p.get("quantity") or 0.0)))
                for p in account.get("option_positions", [])
                if isinstance(p, dict)
            )
        else:
            current_options_val = greeks.get("current_options_val", 0.0)

        quote = getattr(candidate_intent, "quote", None) or {}

        # 1. Tenor Corridor: Strictly min_dte-35 DTE (hard rejection of <= 4 DTE; auto holiday-week floor)
        from .calendar import get_effective_min_dte
        dte = quote.get("dte", 14)
        allow_legacy_short_dte = bool(quote.get("allow_legacy_short_dte"))
        sess_ref_raw = str(quote.get("session_date") or account.get("session_date") or "").strip()[:10]
        try:
            pg_ref_date = date.fromisoformat(sess_ref_raw) if sess_ref_raw else None
        except ValueError:
            pg_ref_date = None
        eff_min_dte = get_effective_min_dte(self.min_dte, config=self.config, ref_date=pg_ref_date)
        if dte <= self.prohibited_dte and not (allow_legacy_short_dte and dte >= 2):
            return False, f"DTE {dte} rejected: contracts <= 4 DTE are strictly prohibited from entry", 0
        if (dte < eff_min_dte and not (allow_legacy_short_dte and dte >= 2)) or dte > self.max_dte:
            return False, f"DTE {dte} rejected: outside {eff_min_dte}-{self.max_dte} DTE corridor", 0

        # Determine trade cost / cash outflow
        qty = float(getattr(candidate_intent, "quantity", 1.0) or 1.0)
        px = float(getattr(candidate_intent, "limit_price", 0.0) or 0.0)
        direction = getattr(candidate_intent, "direction", "debit")
        if direction == "debit":
            cost = px * 100.0 * qty
        else:
            cost = 0.0

        # 2. Untouchable Cash Floor & Hard Cash Floor: max($1,000, 0.30 * NAV, hard_cash_floor)
        if hard_cash_floor > 0.0:
            raw_acct_cash = float(
                account.get("cash") if account.get("cash") is not None else account.get("buying_power", 0.0)
            )
            acct_cash_res = float(account.get("cash_reserved", 0.0) or 0.0)
            if (raw_acct_cash - acct_cash_res - cost) < hard_cash_floor - 1e-6:
                return (
                    False,
                    f"Breaches hard cash floor (${hard_cash_floor:.2f}): remaining cash ${raw_acct_cash - acct_cash_res - cost:.2f}",
                    0,
                )
        if uncommitted_cash - cost < cash_floor - 1e-6:
            return False, f"Breaches untouchable cash floor (${cash_floor:.2f}): remaining cash ${uncommitted_cash - cost:.2f}", 0

        # 3. Active Options Pool Capped at 70% NAV
        if current_options_val + cost > active_options_pool_cap:
            return False, f"Exceeds 70% active options pool allocation (${active_options_pool_cap:.2f})", 0

        # 4. Per-Trade Risk Ceiling: 8% base, 12% max (up to 14% on verified Apex/Storm; NEVER breaches 30%/$1,000 cash floor)
        planned_loss = float(getattr(candidate_intent, "planned_loss", cost) or cost)
        if bool(account.get("is_perfect_storm") or allow_legacy_short_dte):
            eff_max_risk_frac = max(self.max_risk_fraction, float(account.get("dynamic_option_risk_fraction") or 0.0))
        elif bool(account.get("is_apex_aligned")):
            apex_cfg_ceil = max(0.14, float(self.config.get("apex_option_risk_max_fraction") or 0.14))
            apex_cap_f = min(apex_cfg_ceil, float(account.get("apex_option_risk_fraction") or apex_cfg_ceil))
            eff_max_risk_frac = max(self.max_risk_fraction, apex_cap_f)
        else:
            eff_max_risk_frac = self.max_risk_fraction
        if self.hard_aggregate_risk_ceiling is not None:
            eff_max_risk_frac = min(eff_max_risk_frac, self.hard_aggregate_risk_ceiling)
        max_risk_allowed = eff_max_risk_frac * nav
        if planned_loss > max_risk_allowed:
            return False, f"Planned loss ${planned_loss:.2f} exceeds {eff_max_risk_frac * 100.0:g}% max NAV risk ceiling (${max_risk_allowed:.2f})", 0

        # 5. Daily Theta Burn Cap + Gamma-Rent Efficiency Check
        cand_side_sign = -1.0 if str(getattr(candidate_intent, "side", "buy")).lower() == "sell" and direction == "credit" else 1.0
        cand_theta = float(quote.get("theta", 0.0) or 0.0) * cand_side_sign
        cand_theta_usd = qty * 100.0 * cand_theta
        proj_theta_usd = greeks.get("daily_theta_usd", 0.0) + cand_theta_usd
        eff_theta_cap = (
            self.theta_burn_pct_cap
            if (
                bool(account.get("options_centric_mode"))
                or bool(account.get("gamma_rent_theta_enabled"))
                or ("max_daily_theta_burn_fraction" not in self.config)
                or (self.base_theta_burn_pct_cap >= self.theta_burn_pct_cap - 1e-9)
            )
            else self.base_theta_burn_pct_cap
        )
        max_daily_burn = eff_theta_cap * nav
        if proj_theta_usd < 0 and abs(proj_theta_usd) > max_daily_burn:
            return (
                False,
                f"Projected daily theta burn -${abs(proj_theta_usd):.2f} exceeds {eff_theta_cap * 100.0:.2f}% NAV ceiling (${max_daily_burn:.2f}/day)",
                0,
            )

        # Per-trade Gamma-Rent Efficiency check when candidate pays theta and provides real option specs
        # (enforced whenever total burn exceeds base 0.45% NAV cap, or on real contracts with strike_price/explicit toggle)
        has_real_contract_strike = (quote.get("strike_price") is not None) or (quote.get("strike") is not None)
        enforce_gamma_rent = (
            (proj_theta_usd < 0.0 and abs(proj_theta_usd) > self.base_theta_burn_pct_cap * nav)
            or has_real_contract_strike
            or ("max_gamma_rent_ratio" in self.config)
            or bool(self.config.get("gamma_rent_check_enabled"))
            or bool(account.get("gamma_rent_theta_enabled"))
        )
        if cand_theta < 0.0 and enforce_gamma_rent:
            q_gamma = quote.get("gamma")
            q_iv = quote.get("iv") if quote.get("iv") is not None else quote.get("implied_volatility")
            q_spot = quote.get("spot")
            gr_ratio = compute_gamma_rent_ratio(cand_theta, q_gamma, q_spot, q_iv)
            if gr_ratio is not None and gr_ratio > self.max_gamma_rent_ratio:
                return (
                    False,
                    f"Gamma-rent inefficiency: theta/gamma_rent ratio {gr_ratio:.2f} exceeds {self.max_gamma_rent_ratio:.2f} ceiling",
                    0,
                )

        # 6. Marchenko-Pastur Cluster Cap: <= 28% of active options pool
        #    + Unified Crypto-Miner Cluster Normalization, RMT Eigen-Clusters & Signed Hedge Netting
        raw_intent_cl = getattr(candidate_intent, "theme", None)
        cfg_themes = (self.config.get("themes") or {}) if isinstance(self.config, dict) else {}
        cand_sym_u = str(getattr(candidate_intent, "symbol", "") or "").strip().upper()
        alloc_map = greeks.get("cluster_allocations") or {}
        count_map = greeks.get("cluster_counts") or {}
        cluster_delta_map = greeks.get("cluster_delta_usd") or {}
        rmt_clusters = account.get("rmt_clusters") if isinstance(account.get("rmt_clusters"), Mapping) else None

        if cand_sym_u in CRYPTO_MINERS_BETA_SYMBOLS:
            # Always unify all high-beta crypto/AI-miner peers regardless of legacy theme strings
            cluster = CRYPTO_MINERS_BETA_CLUSTER
        elif raw_intent_cl and str(raw_intent_cl) != "unclassified":
            cluster = str(raw_intent_cl)
        elif cand_sym_u and cfg_themes.get(cand_sym_u):
            cluster = str(cfg_themes[cand_sym_u])
        else:
            default_cl = (
                resolve_symbol_cluster(cand_sym_u, self.config, sector=quote.get("sector"), rmt_clusters=rmt_clusters)
                if cand_sym_u else "unclassified"
            )
            # Only fall back to "unclassified" when a legacy caller explicitly omits theme=None on an empty
            # default engine with a synthetic {"unclassified": ...}-only greeks map (eliminates L404-405 prod trap)
            if (
                raw_intent_cl is None
                and not self.config
                and not (account.get("option_positions") or {})
                and set(alloc_map.keys()) == {"unclassified"}
            ):
                cluster = "unclassified"
            else:
                cluster = default_cl

        # Compute candidate beta-weighted dollar delta early so cluster hedge checks can inspect it
        if "delta_usd" in quote and quote["delta_usd"] is not None:
            cand_delta_usd = float(quote["delta_usd"])
        elif quote.get("delta") is not None:
            cand_delta = float(quote["delta"]) * cand_side_sign
            cand_spot = float(quote.get("spot") or quote.get("strike_price") or 20.0)
            cand_beta = resolve_symbol_beta(cand_sym_u, beta_override=quote.get("beta_spy"), cluster=cluster)
            q_strike = quote.get("strike_price") if quote.get("strike_price") is not None else quote.get("strike")
            q_iv = quote.get("iv") if quote.get("iv") is not None else quote.get("implied_volatility")
            q_ot = quote.get("option_type") or quote.get("type")
            if q_strike is not None and q_iv is not None and q_ot and float(q_iv or 0.0) > 1e-4:
                cand_delta_usd = compute_option_spy_factor_delta_usd(
                    spot=cand_spot,
                    strike=float(q_strike),
                    dte_days=float(dte or 14.0),
                    iv=float(q_iv),
                    option_type=str(q_ot),
                    beta_spy=cand_beta,
                    quantity=qty,
                    side="short" if cand_side_sign < 0 else "long",
                    delta=quote.get("delta"),
                    cost_basis=cost if cost > 0 else planned_loss,
                    market_value=cost if cost > 0 else planned_loss,
                    mark_price=px if px > 0 else None,
                    multiplier=100.0,
                )
            else:
                cand_delta_usd = qty * 100.0 * cand_delta * cand_beta * cand_spot
        else:
            cand_delta_usd = 0.0

        curr_clust = float(alloc_map.get(cluster, 0.0) or 0.0)
        curr_clust_count = int(count_map.get(cluster, 0) or 0)
        curr_clust_delta = float(cluster_delta_map.get(cluster, 0.0) or 0.0)
        proj_clust_delta = curr_clust_delta + cand_delta_usd
        is_cluster_hedge = (
            curr_clust > 0.0
            and abs(curr_clust_delta) > 1e-6
            and abs(proj_clust_delta) < abs(curr_clust_delta) - 1e-6
        )
        # Signed cluster-hedge netting: hedges that strictly reduce directional cluster delta net against gross capital
        eff_clust_alloc = abs(curr_clust - cost) if is_cluster_hedge else (curr_clust + cost)
        max_cluster_alloc = self.cluster_cap_pct * active_options_pool_cap
        if cluster == CRYPTO_MINERS_BETA_CLUSTER:
            eff_crypto_cap = min(max_cluster_alloc, self.crypto_miners_cluster_cap_pct * active_options_pool_cap)
            if not is_cluster_hedge and curr_clust_count >= self.crypto_miners_max_positions:
                return (
                    False,
                    f"Cluster '{cluster}' already holds {curr_clust_count} correlated crypto-miner position(s) (max {self.crypto_miners_max_positions}); diversify into another sector",
                    0,
                )
            if eff_clust_alloc > eff_crypto_cap:
                return (
                    False,
                    f"Cluster '{cluster}' allocation (${eff_clust_alloc:.2f}) exceeds {self.crypto_miners_cluster_cap_pct * 100.0:.0f}% crypto-miner pool cap (${eff_crypto_cap:.2f})",
                    0,
                )
        if eff_clust_alloc > max_cluster_alloc:
            pct_label = "28%" if abs(self.cluster_cap_pct - 0.28) < 1e-6 else f"{self.cluster_cap_pct * 100.0:g}%"
            return False, f"Cluster '{cluster}' allocation (${eff_clust_alloc:.2f}) exceeds {pct_label} pool cap (${max_cluster_alloc:.2f})", 0

        # 7. SPY Beta-Weighted Delta Corridor
        curr_delta_usd = float(greeks.get("net_spy_beta_delta_usd", 0.0) or 0.0)
        proj_delta_usd = curr_delta_usd + cand_delta_usd
        regime_upper = str(regime).strip().upper() if regime is not None else "NEUTRAL"
        is_bull_regime = regime_upper.startswith("BULL")
        is_bear_regime = regime_upper.startswith("BEAR")
        sign_strict = self.enforce_regime_sign if enforce_regime_sign is None else bool(enforce_regime_sign)
        is_hedge_reduction = (
            abs(proj_delta_usd) < abs(curr_delta_usd) - 1e-6
            and (
                proj_delta_usd * curr_delta_usd >= 0.0
                or abs(proj_delta_usd) <= self.delta_corridor_neutral * nav
            )
        )
        if sign_strict and not is_hedge_reduction:
            is_aligned_regime = (
                (is_bull_regime and proj_delta_usd >= 0.0)
                or (is_bear_regime and proj_delta_usd <= 0.0)
            )
        else:
            is_aligned_regime = is_bull_regime or is_bear_regime
        delta_cap = (self.delta_corridor_aligned * nav) if is_aligned_regime else (self.delta_corridor_neutral * nav)
        if abs(proj_delta_usd) > delta_cap:
            return False, f"Projected dollar delta ${proj_delta_usd:.2f} breaches {regime} corridor (${delta_cap:.2f})", 0
        if (
            cluster == CRYPTO_MINERS_BETA_CLUSTER
            and curr_clust > 0.0
            and not is_cluster_hedge
            and abs(proj_clust_delta) > self.crypto_miners_delta_corridor_pct * delta_cap
        ):
            cm_delta_cap = self.crypto_miners_delta_corridor_pct * delta_cap
            return (
                False,
                f"Cluster '{cluster}' projected dollar delta ${proj_clust_delta:.2f} exceeds correlated miner corridor cap (${cm_delta_cap:.2f})",
                0,
            )

        # 8. Optional SOTA-6 Full-BSM Correlated Stress CVaR survival check
        if self.rmt_stress_cvar_enabled or bool(account.get("rmt_stress_cvar_enabled")):
            stress_res = evaluate_portfolio_stress_cvar(
                account=account,
                candidate_intent=candidate_intent,
                quote=quote,
                nav=nav,
                rmt_clusters=rmt_clusters,
                config=self.config,
            )
            if not stress_res["passed"]:
                return False, str(stress_res["reason"]), 0

        return True, "Greek admission passed", int(qty)


def calculate_cvar_kelly_sizing(
    ev_net: float,
    max_loss: float,
    cvar_99: float,
    confidence: float,
    nav: float,
    *,
    stop_loss_frac: Optional[float] = None,
    kelly_fraction: float = 0.25,
    min_f: float = 0.02,
    max_f: float = 0.12,
    max_contracts: int = 3,
    option_iv: Optional[float] = None,
    tilt_size_mult: float = 1.0,
    apex_size_mult: float = 1.0,
    bandit_kelly_mult: float = 1.0,
) -> int:
    """
    Downside-adjusted fractional CVaR-Kelly contract count with Stop-Adjusted Risk-Per-Contract
    Volatility-Parity, Behavioral Anti-Tilt step-down, Contextual LinTS Bandit uncertainty scaling,
    and Apex Super-Confluence scaling (aligned to 14.0% NAV ceiling).

    When `stop_loss_frac` is supplied (live Sniper / Options-Centric sizing):
    - Multi-contract scaling strictly respects `vol_parity * tilt * apex * bandit` outlay & risk budgets.
    - Eliminates the high-IV 0-contract cliff: when a valid 1-contract trade (`$2.50-$3.50`, `IV >= 1.10`)
      fits inside the hard NAV outlay ceiling (`<= 12% NAV`, or `<= 14% NAV` when Apex) AND its
      stop-adjusted planned risk (`sl_frac * max_loss`) fits inside the vol-parity/tilt-scaled risk
      budget, cleanly admits `q = 1` instead of locking out to `0`.
    Returns contract count q in {1, ..., max_contracts}, or 0 if EV/MaxLoss non-positive or outlay exceeds hard cap.
    """
    if ev_net <= 0 or max_loss <= 0 or nav <= 0:
        return 0
    k_frac = max(0.05, min(1.0, float(kelly_fraction or 0.25)))
    f_lo = max(0.005, float(min_f or 0.02))
    base_f_hi = max(f_lo, float(max_f or 0.12))
    vol_parity_mult = 1.0
    if option_iv is not None and float(option_iv) > 0.25:
        vol_parity_mult = min(1.15, max(0.55, 0.65 / max(float(option_iv), 0.45)))
    eff_tilt = max(0.35, min(1.0, float(tilt_size_mult or 1.0)))
    eff_apex = max(1.0, min(1.35, float(apex_size_mult or 1.0)))
    eff_bandit = max(0.75, min(1.25, float(bandit_kelly_mult or 1.0)))

    # Align Apex hard ceiling to 14.0% NAV (matching evaluate_greek_admission apex_cap_f = 0.14)
    hard_cap = 0.14 if eff_apex > 1.05 else max(base_f_hi, 0.12)
    outlay_f_cap = (
        min(hard_cap, max(base_f_hi, base_f_hi * eff_apex))
        if eff_apex > 1.05
        else min(hard_cap, base_f_hi)
    )
    if (
        option_iv is None
        and abs(eff_tilt - 1.0) < 1e-6
        and abs(eff_apex - 1.0) < 1e-6
        and abs(eff_bandit - 1.0) < 1e-6
    ):
        f_hi = base_f_hi
    else:
        f_hi = min(hard_cap, max(f_lo, base_f_hi * vol_parity_mult * eff_tilt * eff_apex * eff_bandit))

    q_cap = max(1, int(max_contracts or 3))
    cvar_clamped = max(0.01, float(cvar_99))

    if stop_loss_frac is not None and 0.05 <= float(stop_loss_frac) < 1.0:
        sl_f = float(stop_loss_frac)
        tail_gap = max(0.0, min(1.0, cvar_clamped) - sl_f)
        eff_risk_frac = min(1.0, max(0.30, sl_f + 0.25 * tail_gap))
        risk_per_contract = max(0.30 * max_loss, eff_risk_frac * max_loss)
        raw_kelly = (ev_net / risk_per_contract) * confidence * eff_apex * eff_tilt * eff_bandit
        cvar_dampener = 1.0 / (1.0 + 1.25 * max(0.01, cvar_clamped - sl_f))
        f_eff = min(f_hi, max(f_lo, k_frac * raw_kelly * cvar_dampener))
        q_risk = max(1, int(math.floor((f_eff * nav) / risk_per_contract)))

        # Hard premium ceiling (never breach 12% NAV, or 14% NAV on verified Apex)
        hard_outlay_q = int(math.floor((outlay_f_cap * nav + 1e-6) / max_loss))
        if hard_outlay_q <= 0:
            return 0

        # Vol-parity/tilt-scaled multi-contract ceiling
        vol_parity_outlay_q = int(math.floor((f_hi * nav + 1e-6) / max_loss))
        if vol_parity_outlay_q >= 1:
            return min(q_cap, hard_outlay_q, vol_parity_outlay_q, q_risk)

        # Stop-Adjusted Risk-Per-Contract Vol-Parity rescue for q=1:
        # Admits 1 contract on valid high-IV ($2.50-$3.50) setups when max_loss <= 12%/14% NAV
        # AND stop-adjusted planned risk fits inside the vol-parity/tilt risk budget!
        if (sl_f * max_loss) <= (f_hi * nav + 1e-6):
            return 1
        return 0

    raw_kelly = (ev_net / max_loss) * confidence * eff_apex * eff_tilt * eff_bandit
    cvar_dampener = 1.0 / (1.0 + 2.0 * cvar_clamped)
    f_eff = min(f_hi, max(f_lo, k_frac * raw_kelly * cvar_dampener))
    q = max(1, int(math.floor((f_eff * nav) / max_loss)))
    return min(q_cap, q)


# ==============================================================================
# SOTA-6: Marchenko-Pastur RMT Eigen-Clusters & Full-BSM Correlated Stress CVaR
# ==============================================================================

def compute_rmt_eigen_clusters(
    returns_matrix: Any,
    symbols: Sequence[str],
    *,
    corr_threshold: float = 0.55,
    min_obs: int = 15,
) -> Dict[str, Any]:
    """
    Computes Marchenko-Pastur Random Matrix Theory (RMT) eigenvalue-denoised correlation
    matrix and dynamic eigen-clusters from a 2D return matrix `(T, N)` (auto-transposes
    `(N, T)` when unambiguous).

    Eigenvalues at or below the exact Marchenko-Pastur upper edge:
        lambda_+ = (1 + sqrt(N / T))^2
    are replaced by their trace-preserving average (constant-residual clipping), isolating
    genuine market & sector factor modes while suppressing finite-sample noise.
    """
    import numpy as np

    syms = [str(s or "").strip().upper() for s in (symbols or ())]
    n_syms = len(syms)
    if n_syms == 0:
        return {
            "symbols": [],
            "n_assets": 0,
            "n_obs": 0,
            "lambda_plus": 1.0,
            "lambda_minus": 1.0,
            "raw_eigenvalues": [],
            "denoised_eigenvalues": [],
            "signal_mode_count": 0,
            "noise_mode_count": 0,
            "denoised_correlation": [],
            "clusters": {},
            "cluster_members": {},
            "factor_loadings": {},
        }

    arr = np.asarray(returns_matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        arr = np.zeros((0, n_syms), dtype=np.float64)
    if arr.shape[1] != n_syms and arr.shape[0] == n_syms:
        arr = arr.T

    t_obs = int(arr.shape[0])
    if arr.shape[1] != n_syms or n_syms == 1 or t_obs < max(2, int(min_obs)):
        q_r = float(n_syms) / float(max(t_obs, 1))
        lp = (1.0 + math.sqrt(q_r)) ** 2
        lm = (max(0.0, 1.0 - math.sqrt(q_r))) ** 2
        eye_list = np.eye(n_syms, dtype=np.float64).tolist()
        fb_clusters = {s: resolve_symbol_cluster(s) for s in syms}
        fb_members: Dict[str, List[str]] = {}
        for s, cl in fb_clusters.items():
            fb_members.setdefault(cl, []).append(s)
        return {
            "symbols": syms,
            "n_assets": n_syms,
            "n_obs": t_obs,
            "lambda_plus": round(lp, 6),
            "lambda_minus": round(lm, 6),
            "raw_eigenvalues": [1.0] * n_syms,
            "denoised_eigenvalues": [1.0] * n_syms,
            "signal_mode_count": 0,
            "noise_mode_count": n_syms,
            "denoised_correlation": eye_list,
            "clusters": fb_clusters,
            "cluster_members": fb_members,
            "factor_loadings": {s: [0.0, 0.0] for s in syms},
        }

    # Clean non-finite values and compute empirical correlation matrix C (N x N)
    clean = np.where(np.isfinite(arr), arr, 0.0)
    means = np.mean(clean, axis=0, keepdims=True)
    centered = clean - means
    stds = np.std(centered, axis=0, ddof=1)
    valid_mask = stds > 1e-12
    z = np.zeros_like(centered)
    if np.any(valid_mask):
        z[:, valid_mask] = centered[:, valid_mask] / stds[valid_mask]
    corr = (z.T @ z) / float(max(t_obs - 1, 1))
    corr = 0.5 * (corr + corr.T)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    # Exact Marchenko-Pastur upper & lower spectral edges
    q_ratio = float(n_syms) / float(t_obs)
    lambda_plus = (1.0 + math.sqrt(q_ratio)) ** 2
    lambda_minus = (max(0.0, 1.0 - math.sqrt(q_ratio))) ** 2

    eigvals_asc, eigvecs_asc = np.linalg.eigh(corr)
    order = np.argsort(eigvals_asc)[::-1]
    eigvals = np.maximum(0.0, eigvals_asc[order])
    eigvecs = eigvecs_asc[:, order]

    # Constant-residual trace-preserving eigenvalue clipping below lambda_plus
    signal_mask = eigvals > lambda_plus
    n_signal = int(np.sum(signal_mask))
    denoised_vals = eigvals.copy()
    if n_signal < n_syms:
        noise_mean = float(np.mean(eigvals[~signal_mask]))
        denoised_vals[~signal_mask] = max(1e-6, noise_mean)
    # Preserve trace == N
    val_sum = float(np.sum(denoised_vals))
    if val_sum > 1e-9:
        denoised_vals = denoised_vals * (float(n_syms) / val_sum)

    c_raw_den = (eigvecs * denoised_vals[None, :]) @ eigvecs.T
    c_raw_den = 0.5 * (c_raw_den + c_raw_den.T)
    diag_d = np.sqrt(np.clip(np.diag(c_raw_den), 1e-12, None))
    c_denoised = np.clip(c_raw_den / np.outer(diag_d, diag_d), -1.0, 1.0)
    np.fill_diagonal(c_denoised, 1.0)

    # Bulk-variance-adjusted Marchenko-Pastur sector modes beyond the rank-1 market mode (Laloux-Potters-Bouchaud):
    # When lambda_1 absorbs a large fraction of total variance, residual variance per non-market mode is (N - ev[0]) / (N - 1).
    rem_var = max(1e-6, (float(n_syms) - float(eigvals[0])) / max(1.0, float(n_syms - 1)))
    lambda_plus_sector = rem_var * lambda_plus
    non_mkt_vals = eigvals[1:].copy()
    sec_mask = non_mkt_vals > lambda_plus_sector
    n_sector_modes = int(np.sum(sec_mask))

    if n_sector_modes >= 1:
        ev_sec = non_mkt_vals.copy()
        if n_sector_modes < len(ev_sec):
            ev_sec[~sec_mask] = max(1e-6, float(np.mean(ev_sec[~sec_mask])))
        c_res = (eigvecs[:, 1:] * ev_sec[None, :]) @ eigvecs[:, 1:].T
        c_res = 0.5 * (c_res + c_res.T)
        diag_res = np.sqrt(np.clip(np.diag(c_res), 1e-9, None))
        c_sector = np.clip(c_res / np.outer(diag_res, diag_res), -1.0, 1.0)
        np.fill_diagonal(c_sector, 1.0)
    else:
        c_sector = None

    # Union-Find connected components above corr_threshold
    # When genuine sector eigenmodes exist (n_sector_modes >= 1), require positive residual sector co-movement
    # so a high-beta common market mode can never collapse unrelated sectors into one mega-cluster.
    parent = list(range(n_syms))

    def _find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    thr = float(corr_threshold)
    for i in range(n_syms):
        for j in range(i + 1, n_syms):
            if c_sector is not None:
                c_s_ij = float(c_sector[i, j])
                c_d_ij = float(c_denoised[i, j])
                if (c_s_ij >= thr) or (c_d_ij >= thr and c_s_ij >= 0.25):
                    _union(i, j)
            else:
                if float(c_denoised[i, j]) >= thr:
                    _union(i, j)

    comp_groups: Dict[int, List[int]] = {}
    for i in range(n_syms):
        comp_groups.setdefault(_find(i), []).append(i)

    clusters: Dict[str, str] = {}
    cluster_members: Dict[str, List[str]] = {}
    rmt_idx = 0
    for root_i in sorted(comp_groups.keys()):
        idxs = comp_groups[root_i]
        mem_syms = [syms[i] for i in idxs]
        if len(mem_syms) >= 2:
            if all(s in CRYPTO_MINERS_BETA_SYMBOLS for s in mem_syms):
                cname = CRYPTO_MINERS_BETA_CLUSTER
            else:
                cname = f"rmt_cluster_{rmt_idx}"
                rmt_idx += 1
            for s in mem_syms:
                clusters[s] = cname
                cluster_members.setdefault(cname, []).append(s)
        else:
            s = mem_syms[0]
            cname = resolve_symbol_cluster(s)
            clusters[s] = cname
            cluster_members.setdefault(cname, []).append(s)

    # Extract top 2 factor loadings per symbol for correlated Sector PC stress shocks
    k_load = min(2, n_syms)
    loadings_mat = eigvecs[:, :k_load] * np.sqrt(np.maximum(0.0, denoised_vals[:k_load]))[None, :]
    # Orient PC1 so positive average loading represents market-aligned direction
    if k_load >= 1 and float(np.mean(loadings_mat[:, 0])) < 0.0:
        loadings_mat[:, 0] = -loadings_mat[:, 0]
    factor_loadings: Dict[str, List[float]] = {}
    for i, s in enumerate(syms):
        l_row = [round(float(loadings_mat[i, j]), 6) for j in range(k_load)]
        while len(l_row) < 2:
            l_row.append(0.0)
        factor_loadings[s] = l_row

    return {
        "symbols": syms,
        "n_assets": n_syms,
        "n_obs": t_obs,
        "lambda_plus": round(lambda_plus, 6),
        "lambda_plus_sector": round(lambda_plus_sector, 6),
        "lambda_minus": round(lambda_minus, 6),
        "raw_eigenvalues": [round(float(x), 6) for x in eigvals],
        "denoised_eigenvalues": [round(float(x), 6) for x in denoised_vals],
        "signal_mode_count": n_signal,
        "sector_mode_count": n_sector_modes,
        "noise_mode_count": n_syms - n_signal,
        "denoised_correlation": [[round(float(c_denoised[i, j]), 6) for j in range(n_syms)] for i in range(n_syms)],
        "clusters": clusters,
        "cluster_members": cluster_members,
        "factor_loadings": factor_loadings,
    }


def load_rmt_clusters_from_db(mem_db_path: Optional[Union[str, Path]]) -> Dict[str, Any]:
    """Safely reads persisted Marchenko-Pastur RMT clusters from `trading_memory.db:qlab_rmt_clusters`."""
    if mem_db_path is None:
        return {}
    p = Path(mem_db_path)
    if not p.is_file():
        return {}
    try:
        with closing(sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, timeout=15.0)) as conn:
            conn.execute("PRAGMA busy_timeout=15000;")
            tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='qlab_rmt_clusters'"
            ).fetchone()
            if not tbl:
                return {}
            cols = {r[1] for r in conn.execute("PRAGMA table_info(qlab_rmt_clusters)").fetchall()}
            if "payload_json" in cols:
                order_col = "updated_at" if "updated_at" in cols else ("timestamp" if "timestamp" in cols else "rowid")
                row = conn.execute(f"SELECT payload_json FROM qlab_rmt_clusters ORDER BY {order_col} DESC LIMIT 1").fetchone()
                if row and row[0]:
                    parsed = json.loads(row[0])
                    return parsed if isinstance(parsed, dict) else {}
            if "symbol" in cols and ("cluster_id" in cols or "cluster" in cols):
                cl_col = "cluster_id" if "cluster_id" in cols else "cluster"
                sel_cols = ["symbol", cl_col]
                if "pc1_loading" in cols:
                    sel_cols.append("pc1_loading")
                if "pc2_loading" in cols:
                    sel_cols.append("pc2_loading")
                rows = conn.execute(f"SELECT {', '.join(sel_cols)} FROM qlab_rmt_clusters").fetchall()
                clusters_map: Dict[str, str] = {}
                loadings_map: Dict[str, List[float]] = {}
                for r in rows:
                    s_u = str(r[0] or "").strip().upper()
                    c_s = str(r[1] or "").strip()
                    if s_u and c_s:
                        clusters_map[s_u] = c_s
                        pc1 = float(r[2]) if len(r) > 2 and r[2] is not None else 0.0
                        pc2 = float(r[3]) if len(r) > 3 and r[3] is not None else 0.0
                        loadings_map[s_u] = [pc1, pc2]
                return {"clusters": clusters_map, "factor_loadings": loadings_map}
    except Exception:
        return {}
    return {}


def evaluate_portfolio_stress_cvar(
    account: Mapping[str, Any],
    candidate_intent: Any = None,
    quote: Optional[Mapping[str, Any]] = None,
    nav: Optional[float] = None,
    *,
    rmt_clusters: Optional[Mapping[str, Any]] = None,
    config: Optional[Mapping[str, Any]] = None,
    spy_1d_sigma: float = 0.012,
    risk_free_rate: float = 0.045,
) -> Dict[str, Any]:
    """
    SOTA-6 Exact Full-BSM Correlated Portfolio Stress CVaR Engine (< 0.1 ms).

    Reprices ALL held option positions + held equity positions + candidate option intent
    across correlated `(SPY ±2σ/±3σ, VIX ±30%, Sector PC)` shock scenarios using exact
    closed-form BSM full revaluation (including 1-day theta decay and non-linear gamma/vega/vanna).

    Ensures stressed portfolio NAV NEVER breaches the untouchable `max($1,000, 30% NAV)`
    survival floor.
    """
    t_start = time.perf_counter()
    acct = account if isinstance(account, Mapping) else {}
    cfg = config if isinstance(config, Mapping) else {}
    eff_nav = float(nav if nav is not None else acct.get("equity", 3474.0) or 3474.0)
    cash_floor_usd = float(cfg.get("cash_floor_usd", 1000.0))
    cash_floor_frac = float(cfg.get("cash_floor_nav_fraction", 0.30))
    hard_floor_usd = float(cfg["hard_cash_floor_usd"]) if cfg.get("hard_cash_floor_usd") is not None else 0.0
    hard_floor_frac = float(cfg["hard_cash_floor_nav_fraction"]) if cfg.get("hard_cash_floor_nav_fraction") is not None else 0.0
    survival_floor = max(cash_floor_usd, cash_floor_frac * eff_nav, hard_floor_usd, hard_floor_frac * eff_nav)

    rmt_info = rmt_clusters if isinstance(rmt_clusters, Mapping) else (
        acct.get("rmt_clusters") if isinstance(acct.get("rmt_clusters"), Mapping) else {}
    )
    factor_loadings = rmt_info.get("factor_loadings") if isinstance(rmt_info.get("factor_loadings"), Mapping) else {}

    def _pc_loading(sym_u: str, beta: float) -> float:
        fl = factor_loadings.get(sym_u)
        if isinstance(fl, (list, tuple)) and len(fl) >= 2:
            val = float(fl[1])
            if math.isfinite(val) and abs(val) > 1e-6:
                return max(-2.0, min(2.0, val))
        if sym_u in CRYPTO_MINERS_BETA_SYMBOLS:
            return 1.35
        if beta < 0.0:
            return -0.35
        return max(0.5, min(1.5, abs(beta) * 0.65))

    # Gather option specs (held + candidate) into compact tuples for < 0.1ms full-BSM sweep
    # Tuple: (sym_u, side_sign, qty, mult, spot, strike, t0, t1, iv, option_type, v0_ref, v0_bsm, beta, pc_load)
    opt_book: List[Tuple[str, float, float, float, float, float, float, float, float, str, float, float, float, float]] = []

    raw_opt_pos = acct.get("option_positions") or {}
    pos_iter = raw_opt_pos.values() if isinstance(raw_opt_pos, Mapping) else (raw_opt_pos if isinstance(raw_opt_pos, list) else ())
    for p in pos_iter:
        if not isinstance(p, Mapping):
            continue
        q_n = float(p.get("quantity", 0.0) or 0.0)
        if q_n <= 0.0:
            continue
        sym_u = str(p.get("symbol") or "").strip().upper()
        side_sign = -1.0 if str(p.get("side") or "long").strip().lower() == "short" else 1.0
        mult = float(p.get("multiplier", 100.0) or 100.0)
        beta = resolve_symbol_beta(sym_u, beta_override=p.get("beta_spy"))
        ot = str(p.get("option_type") or p.get("type") or ("put" if float(p.get("delta") or 0.0) < 0.0 else "call")).lower()
        sp = float(p.get("spot") or p.get("strike_price") or p.get("strike") or 50.0)
        sk = float(p.get("strike_price") or p.get("strike") or sp)
        dte_d = _extract_dte_days(p, default=14.0) or 14.0
        iv_v = float(p.get("iv") or p.get("implied_volatility") or 0.50)
        iv_v = max(0.08, min(4.0, iv_v))
        t0 = max(1.0 / 365.0, dte_d / 365.0)
        t1 = max(1.0 / 3650.0, max(0.25, dte_d - 1.0) / 365.0)
        v0_bsm = bsm_option_price(sp, sk, t0, risk_free_rate, 0.0, iv_v, ot)
        mv = float(p.get("market_value") or 0.0)
        mp = float(p.get("mark_price") or p.get("average_premium") or (mv / (mult * q_n) if mv > 0 else v0_bsm))
        v0_ref = mp if mp > 0.0 else v0_bsm
        opt_book.append((sym_u, side_sign, q_n, mult, sp, sk, t0, t1, iv_v, ot, v0_ref, v0_bsm, beta, _pc_loading(sym_u, beta)))

    # Add candidate option intent if provided
    cand_q = quote if isinstance(quote, Mapping) else (getattr(candidate_intent, "quote", None) or {})
    if candidate_intent is not None:
        c_sym = str(getattr(candidate_intent, "symbol", None) or (candidate_intent.get("symbol") if isinstance(candidate_intent, Mapping) else "") or "").strip().upper()
        c_qty = float(getattr(candidate_intent, "quantity", None) or (candidate_intent.get("quantity") if isinstance(candidate_intent, Mapping) else 1.0) or 1.0)
        c_px = float(getattr(candidate_intent, "limit_price", None) or (candidate_intent.get("limit_price") if isinstance(candidate_intent, Mapping) else 0.0) or 0.0)
        c_dir = str(getattr(candidate_intent, "direction", None) or (candidate_intent.get("direction") if isinstance(candidate_intent, Mapping) else "debit") or "debit").lower()
        c_side_str = str(getattr(candidate_intent, "side", None) or (candidate_intent.get("side") if isinstance(candidate_intent, Mapping) else "buy") or "buy").lower()
        c_side_sign = -1.0 if (c_side_str == "sell" and c_dir == "credit") else 1.0
        if c_qty > 0.0:
            c_beta = resolve_symbol_beta(c_sym, beta_override=cand_q.get("beta_spy"))
            c_ot = str(cand_q.get("option_type") or cand_q.get("type") or ("put" if float(cand_q.get("delta") or 0.0) < 0.0 else "call")).lower()
            c_sp = float(cand_q.get("spot") or cand_q.get("strike_price") or cand_q.get("strike") or 50.0)
            c_sk = float(cand_q.get("strike_price") or cand_q.get("strike") or c_sp)
            c_dte = _extract_dte_days(cand_q, default=14.0) or 14.0
            c_iv = float(cand_q.get("iv") or cand_q.get("implied_volatility") or 0.50)
            c_iv = max(0.08, min(4.0, c_iv))
            c_t0 = max(1.0 / 365.0, c_dte / 365.0)
            c_t1 = max(1.0 / 3650.0, max(0.25, c_dte - 1.0) / 365.0)
            c_v0_bsm = bsm_option_price(c_sp, c_sk, c_t0, risk_free_rate, 0.0, c_iv, c_ot)
            c_v0_ref = c_px if c_px > 0.0 else c_v0_bsm
            opt_book.append((c_sym, c_side_sign, c_qty, 100.0, c_sp, c_sk, c_t0, c_t1, c_iv, c_ot, c_v0_ref, c_v0_bsm, c_beta, _pc_loading(c_sym, c_beta)))

    # Gather equity holdings
    eq_book: List[Tuple[float, float, float]] = []
    raw_eq_pos = acct.get("positions") or {}
    if isinstance(raw_eq_pos, Mapping):
        for eq_sym, eq_p in raw_eq_pos.items():
            if not isinstance(eq_p, Mapping):
                continue
            eq_qty = float(eq_p.get("quantity", 0.0) or 0.0)
            if eq_qty <= 0.0:
                continue
            eq_mv = float(eq_p.get("market_value") or 0.0)
            if eq_mv <= 0.0:
                eq_mv = eq_qty * float(eq_p.get("last_trade_price") or eq_p.get("average_cost") or 0.0)
            if eq_mv > 0.0:
                sym_u = str(eq_sym or "").strip().upper()
                eb = resolve_symbol_beta(sym_u, beta_override=eq_p.get("beta_spy"))
                eq_book.append((eq_mv, eb, _pc_loading(sym_u, eb)))

    s2 = 2.0 * max(0.005, float(spy_1d_sigma or 0.012))
    s3 = 3.0 * max(0.005, float(spy_1d_sigma or 0.012))
    scenarios = (
        ("spy_crash_2s_vix_up", -s2, 1.30, -0.025),
        ("spy_crash_2s_vix_dn", -s2, 0.85, -0.020),
        ("spy_rally_2s_vix_crush", +s2, 0.70, +0.025),
        ("spy_rally_2s_vix_up", +s2, 1.30, +0.020),
        ("sector_pc_dn_iv_crush", 0.0, 0.70, -0.040),
        ("sector_pc_up_iv_crush", 0.0, 0.70, +0.040),
        ("tail_crash_3s_vix_spike", -s3, 1.40, -0.035),
        ("tail_crash_3s_vix_crush", -s3, 0.75, -0.035),
        ("tail_rally_3s_vix_crush", +s3, 0.70, +0.035),
        ("flat_iv_crush_1d_theta", 0.0, 0.70, 0.0),
    )

    scenario_pnls: Dict[str, float] = {}
    worst_scenario = "none"
    worst_loss = 0.0
    losses: List[float] = []

    for sc_name, d_spy, vix_mult, pc_shock in scenarios:
        tot_pnl = 0.0
        for eq_mv, eb, epc in eq_book:
            tot_pnl += eq_mv * (math.exp(eb * d_spy + 0.5 * epc * pc_shock) - 1.0)
        for (_sym, side_sign, q_n, mult, sp, sk, _t0, t1, iv_v, ot, v0_ref, v0_bsm, beta, pcl) in opt_book:
            s_shk = max(0.01, sp * math.exp(beta * d_spy + pcl * pc_shock))
            iv_shk = max(0.05, min(4.0, iv_v * vix_mult))
            v1_bsm = bsm_option_price(s_shk, sk, t1, risk_free_rate, 0.0, iv_shk, ot)
            dv = v1_bsm - v0_bsm
            if side_sign > 0.0:
                v1_eff = max(0.0, v0_ref + dv)
                tot_pnl += (v1_eff - v0_ref) * mult * q_n
            else:
                v1_eff = max(0.0, v0_ref + dv)
                tot_pnl += (v0_ref - v1_eff) * mult * q_n
        scenario_pnls[sc_name] = round(tot_pnl, 2)
        sc_loss = max(0.0, -tot_pnl)
        losses.append(sc_loss)
        if sc_loss > worst_loss:
            worst_loss = sc_loss
            worst_scenario = sc_name

    losses_sorted = sorted(losses, reverse=True)
    top_k = losses_sorted[:2] if len(losses_sorted) >= 2 else losses_sorted
    stress_cvar_usd = (sum(top_k) / float(len(top_k))) if top_k else 0.0
    stressed_nav_worst = eff_nav - worst_loss
    stressed_nav_cvar = eff_nav - stress_cvar_usd
    survival_buffer = stressed_nav_worst - survival_floor
    passed = bool(stressed_nav_worst >= survival_floor - 1e-6)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    reason = (
        "stress_cvar_passed"
        if passed
        else (
            f"Stress CVaR breach: stressed NAV ${stressed_nav_worst:.2f} < survival floor "
            f"${survival_floor:.2f} in {worst_scenario} (loss=${worst_loss:.2f})"
        )
    )
    return {
        "passed": passed,
        "reason": reason,
        "nav": round(eff_nav, 2),
        "survival_floor_usd": round(survival_floor, 2),
        "worst_scenario": worst_scenario,
        "worst_loss_usd": round(worst_loss, 2),
        "stress_cvar_usd": round(stress_cvar_usd, 2),
        "stressed_nav_worst_usd": round(stressed_nav_worst, 2),
        "stressed_nav_cvar_usd": round(stressed_nav_cvar, 2),
        "survival_buffer_usd": round(survival_buffer, 2),
        "scenario_pnls": scenario_pnls,
        "elapsed_ms": round(elapsed_ms, 4),
    }
