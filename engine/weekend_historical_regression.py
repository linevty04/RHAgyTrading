"""
engine/weekend_historical_regression.py - Weekend/After-Hours Historical Campaign Regression
and "Ride the Hype" Post-Spike Dip Exit Optimization Engine.

Milestone 3 (Feature F3):
Simulates the end-to-end campaign workflow against historic ticker bars and timestamped
catalyst feeds to calibrate optimal rapid profit parameters for live trading:
1. Strict Boundary Isolation: 100% offline simulation; zero broker mutation calls (allow_writes=False).
2. Historical Ingestion: bars from discovery.db:bars, catalysts from discovery.db:catalysts,
   articles, and Bayesian source trust from sediment_ledger.db:source_trust_registry.
3. "Ride the Hype" Rapid Entry: models rapid entry on positive breaking news catalysts with
   realistic market microstructure friction (half-spread + slippage).
4. Running Peak Tracking & Post-Spike Dip Exit: dynamic HWM tracking, rapid take profit,
   dip exit harvest on post-spike exhaustion, protective stop-loss, and timeout closures.
5. Multidimensional Grid Search & Pareto Optimization: sweeps (min_score, rapid_tp, dip_exit, stop_loss)
   to maximize composite score of Sharpe ratio, win rate, and profit factor.
6. Parameter Persistence & State Mirroring: writes to campaign_regression_parameters in
   database/trading_memory.db and mirrors to database/control.db:state['campaign_regression_parameters'].
7. Public Helper APIs: run_weekend_historical_regression(), persist_calibrated_parameters(),
   load_calibrated_regression_parameters(), and get_regression_summary_telemetry().
"""

from __future__ import annotations

import os
import re
import sys
import json
import math
import html
import sqlite3
import logging
from contextlib import closing
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

LOG = logging.getLogger("historical-regression")

# Tracks (strategy_name, regime_key) -> last logged signature so hourly daemons
# do not spam identical WARNING lines while preserving a valid prior incumbent.
_REJECTION_LOG_STATE: Dict[Tuple[str, str], str] = {}


_EULER_GAMMA = 0.5772156649015329
_BANDIT_FEATURE_NAMES: Tuple[str, ...] = (
    "mamba3_bl_pq",
    "news_nlp",
    "osint_radar",
    "gpu_snell_ev",
    "l2_microstructure",
    "tape_lead_lag",
)
_BANDIT_REGIMES: Tuple[str, ...] = (
    "BULL_EXPANSION",
    "NEUTRAL_ROTATION",
    "BEAR_DEFENSIVE",
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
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


def compute_deflated_sharpe_ratio(
    sharpe_est: float,
    n_obs: int,
    n_trials: int,
    skewness: float = 0.0,
    excess_kurtosis: float = 0.0,
) -> float:
    """
    DS-5: Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) in [0.0, 1.0].

    Adjusts observed Sharpe ratio for multiple-testing selection bias across `n_trials`
    tested parameter configurations, finite sample length `n_obs`, return `skewness`
    (gamma_3), and return `excess_kurtosis` (gamma_4 - 3).
    """
    try:
        sr = float(sharpe_est)
        t_obs = int(n_obs)
        m_trials = max(1, int(n_trials))
        sk = float(skewness)
        ek = float(excess_kurtosis)
    except (TypeError, ValueError):
        return 0.0
    if not (math.isfinite(sr) and math.isfinite(sk) and math.isfinite(ek)) or t_obs < 2:
        return 0.0

    # Clamp higher moments defensively so extreme finite-sample outliers never invert variance
    sk = max(-6.0, min(6.0, sk))
    ek = max(-2.0, min(20.0, ek))
    dof_sqrt = math.sqrt(float(t_obs - 1))

    if m_trials > 1:
        p1 = min(1.0 - 1e-12, max(1e-12, 1.0 - 1.0 / float(m_trials)))
        p2 = min(1.0 - 1e-12, max(1e-12, 1.0 - 1.0 / (float(m_trials) * math.e)))
        e_max_z = (1.0 - _EULER_GAMMA) * _norm_ppf(p1) + _EULER_GAMMA * _norm_ppf(p2)
        sr0 = max(0.0, e_max_z / dof_sqrt)
    else:
        sr0 = 0.0

    # Opdyke (2007) / Bailey-LdP (2014) non-normal Sharpe variance denominator:
    # 1 - gamma_3 * SR + ((gamma_4 - 1) / 4) * SR^2  where gamma_4 = 3 + excess_kurtosis
    var_factor = max(1e-6, 1.0 - sk * sr + ((ek + 2.0) / 4.0) * (sr * sr))
    z_stat = (sr - sr0) * dof_sqrt / math.sqrt(var_factor)
    z_clamped = max(-12.0, min(12.0, z_stat))
    return round(float(max(0.0, min(1.0, _norm_cdf(z_clamped)))), 6)


def _sample_higher_moments(returns: List[float], mean_ret: float, std_dev: float) -> Tuple[float, float]:
    """Computes sample skewness and excess kurtosis defensively for DSR calculation."""
    n = len(returns)
    if n < 4 or std_dev <= 1e-6:
        return 0.0, 0.0
    m3 = sum(((r - mean_ret) / std_dev) ** 3 for r in returns) / float(n)
    m4 = sum(((r - mean_ret) / std_dev) ** 4 for r in returns) / float(n)
    sk = max(-6.0, min(6.0, m3)) if math.isfinite(m3) else 0.0
    ek = max(-2.0, min(20.0, m4 - 3.0)) if math.isfinite(m4) else 0.0
    return round(sk, 4), round(ek, 4)


def _parse_iso_utc(ts_val: Any) -> datetime:
    """Py3.10-safe UTC parser accepting 'Z', variable fractional seconds, and naive ISO strings."""
    if isinstance(ts_val, datetime):
        return ts_val.astimezone(timezone.utc) if ts_val.tzinfo is not None else ts_val.replace(tzinfo=timezone.utc)
    s = str(ts_val or "").strip()
    norm = re.sub(r"\.(\d+)", lambda m: "." + (m.group(1)[:6]).ljust(6, "0"), s)
    if norm.endswith(("Z", "z")):
        norm = norm[:-1] + "+00:00"
    norm = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", norm)
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_utc_iso(ts_val: Any) -> str:
    try:
        return _parse_iso_utc(ts_val).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
    except Exception:
        return str(ts_val or "")


def _extract_catalyst_payload(cat: Dict[str, Any]) -> Dict[str, Any]:
    """Safely parses catalyst JSON payload into a dict without raising."""
    raw = cat.get("payload")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def _extract_catalyst_article_id(cat: Dict[str, Any]) -> Optional[str]:
    """Extracts the canonical underlying article/origin ID for a catalyst row."""
    payload = _extract_catalyst_payload(cat)
    for k in ("article_id", "origin_id"):
        v = cat.get(k) or payload.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    cid = str(cat.get("id") or "").strip()
    if cid and ":" in cid:
        parts = cid.split(":")
        pfx = parts[0].lower()
        if pfx in ("news", "llm", "kw", "cat", "article"):
            if len(parts) >= 3:
                mid = ":".join(parts[1:-1]).strip()
                if mid:
                    return mid
            elif len(parts) == 2 and parts[1].strip():
                return parts[1].strip()
    return None


def _resolve_catalyst_usable_at(
    cat: Dict[str, Any],
    article_received_map: Optional[Dict[str, str]] = None,
) -> str:
    """
    R3 causal decision-availability clock for historical replay:
      usable_at = max(usable_at, received_at, first_received_at, extracted_at, articles.received_at)
    NEVER trusts a backdated `published_at` when receipt or extraction occurred later.
    Falls back to `observed_at` ONLY when no receipt/extraction/usable clock exists (legacy rows).
    """
    payload = _extract_catalyst_payload(cat)
    cand_raws: List[Any] = []
    for k in ("usable_at", "received_at", "first_received_at", "ingested_at", "extracted_at", "completed_at", "llm_completed_at"):
        v_top = cat.get(k)
        if v_top:
            cand_raws.append(v_top)
        v_pay = payload.get(k)
        if v_pay:
            cand_raws.append(v_pay)
    if article_received_map:
        aid = _extract_catalyst_article_id(cat)
        if aid and article_received_map.get(aid):
            cand_raws.append(article_received_map[aid])

    parsed_pairs: List[Tuple[datetime, str]] = []
    for raw_ts in cand_raws:
        try:
            dt = _parse_iso_utc(raw_ts)
            parsed_pairs.append((dt, str(raw_ts)))
        except Exception:
            continue

    if parsed_pairs:
        best_dt, _ = max(parsed_pairs, key=lambda p: p[0])
        return best_dt.isoformat()

    # Legacy fallback when only observed_at is present
    obs = cat.get("observed_at")
    if obs:
        return str(obs)
    return ""


def _is_llm_catalyst_row(cat: Dict[str, Any]) -> bool:
    cid = str(cat.get("id") or "").lower()
    kind = str(cat.get("kind") or "").lower()
    payload = _extract_catalyst_payload(cat)
    pk = str(cat.get("producer_kind") or payload.get("producer_kind") or "").lower()
    return cid.startswith("llm:") or kind.startswith("llm") or pk == "llm"


def deduplicate_catalysts_by_article(cats: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    R3 deduplication: collapse keyword (`news:*`) + LLM (`llm:*`) rows that refer to the
    same `(symbol, article_id)` so a single article/market move gets at most ONE vote.
    Prefers LLM-derived rows while keeping each row's true causal `usable_at` timestamp.
    """
    if not cats:
        return []
    grouped: Dict[Tuple[str, str], List[Tuple[int, Dict[str, Any]]]] = {}
    order_keys: List[Tuple[str, str]] = []
    for idx, c in enumerate(cats):
        sym = str(c.get("symbol") or "").upper().strip()
        aid = _extract_catalyst_article_id(c)
        key = (sym, f"art:{aid}") if aid else (sym, f"row:{idx}:{c.get('id') or idx}")
        if key not in grouped:
            grouped[key] = []
            order_keys.append(key)
        grouped[key].append((idx, c))

    deduped: List[Dict[str, Any]] = []
    for key in order_keys:
        bucket = grouped[key]
        if len(bucket) == 1:
            deduped.append(bucket[0][1])
            continue

        def _rank_item(pair: Tuple[int, Dict[str, Any]]) -> Tuple[int, float, float, int]:
            _, item = pair
            is_llm = 1 if _is_llm_catalyst_row(item) else 0
            eff_sc = float(item.get("effective_score", item.get("score", 0.0)) or 0.0)
            u_str = item.get("usable_at") or _resolve_catalyst_usable_at(item)
            try:
                u_ep = _parse_iso_utc(u_str).timestamp()
            except Exception:
                u_ep = 0.0
            return (is_llm, eff_sc, u_ep, -pair[0])

        _, winner = max(bucket, key=_rank_item)
        winner_copy = dict(winner)
        winner_copy["dedup_merged_count"] = len(bucket)
        deduped.append(winner_copy)
    return deduped


def _nyse_session_close_utc(date_iso: str) -> datetime:
    """
    Computes the NYSE regular session close timestamp in UTC for a YYYY-MM-DD date
    (16:00 America/New_York, or 13:00 on NYSE early-close sessions, DST-aware).
    """
    from datetime import date as _date
    import zoneinfo

    ny_tz = zoneinfo.ZoneInfo("America/New_York")
    d = _date.fromisoformat(str(date_iso)[:10])
    close_h, close_m = 16, 0
    try:
        from trading_control.calendar import get_nyse_early_close_time
        ec = get_nyse_early_close_time(d)
        if ec is not None:
            close_h, close_m = int(ec.hour), int(ec.minute)
    except Exception:
        pass
    return datetime(d.year, d.month, d.day, close_h, close_m, 0, tzinfo=ny_tz).astimezone(timezone.utc)


def evaluate_bandit_warm_start_gate(
    replay_res: Dict[str, Any],
    *,
    min_real_anchors: int = 15,
    min_dsr: float = 0.70,
    min_pf: float = 1.05,
    min_sharpe: float = 0.0,
) -> Tuple[bool, str]:
    """
    R7 admission gate for contextual bandit warm-start:
    Evaluates ONLY independent REAL closed episodes (`real_count`, `real_pf`, `real_dsr`, `real_sharpe`)
    and NEVER allows synthetic replay performance to substitute for missing real episodes.
    """
    if not isinstance(replay_res, dict):
        return False, "invalid_replay_payload"
    real_cnt = int(
        replay_res.get("real_count")
        if replay_res.get("real_count") is not None
        else (replay_res.get("real_anchors_used") or 0)
    )
    real_pf = float(
        replay_res.get("real_pf")
        if replay_res.get("real_pf") is not None
        else (replay_res.get("real_profit_factor") or 0.0)
    )
    real_dsr = float(replay_res.get("real_dsr") or 0.0)
    real_sharpe = float(replay_res.get("real_sharpe") or 0.0)
    reasons: List[str] = []
    if real_cnt < int(min_real_anchors):
        reasons.append(f"insufficient_real_anchors:{real_cnt}<{int(min_real_anchors)}")
    if not math.isfinite(real_pf) or real_pf < float(min_pf):
        reasons.append(f"real_pf:{real_pf:.4f}<{float(min_pf):.2f}")
    if not math.isfinite(real_dsr) or real_dsr < float(min_dsr):
        reasons.append(f"real_dsr:{real_dsr:.4f}<{float(min_dsr):.2f}")
    if not math.isfinite(real_sharpe) or real_sharpe <= float(min_sharpe):
        reasons.append(f"real_sharpe:{real_sharpe:.4f}<={float(min_sharpe):.2f}")
    if reasons:
        return False, "; ".join(reasons)
    return True, "approved"

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "database"
DEFAULT_TRADING_MEMORY_DB = DB_DIR / "trading_memory.db"
DEFAULT_DISCOVERY_DB = DB_DIR / "discovery.db"
DEFAULT_CONTROL_DB = DB_DIR / "control.db"
DEFAULT_SEDIMENT_DB = (
    DB_DIR / "sediment_ledger.db"
    if (DB_DIR / "sediment_ledger.db").exists()
    else (ROOT / "Options_Trading_Campaign" / "data_cache" / "sediment" / "sediment_ledger.db")
)

DEFAULT_STRATEGY_EQUITIES = "ride_the_hype_equities"
DEFAULT_STRATEGY_OPTIONS = "level2_options_momentum"
DEFAULT_STRATEGY_JAV = "fast_tactical_jav"

# Safe fallback defaults if database is uncalibrated, empty, or inaccessible
DEFAULT_CALIBRATED_FALLBACKS: Dict[str, Dict[str, Any]] = {
    "ride_the_hype_equities": {
        "id": None,
        "strategy_name": "ride_the_hype_equities",
        "calibrated_at": "1970-01-01T00:00:00Z",
        "min_catalyst_score": 0.65,
        "rapid_tp_pct": 5.2,
        "post_spike_dip_exit_pct": 2.0,
        "stop_loss_pct": 6.0,
        "win_rate": 0.60,
        "profit_factor": 1.75,
        "sharpe_ratio": 1.50,
        "sample_count": 0,
        "metadata_json": '{"status":"default_fallback","fallback":true,"source":"default_heuristics"}',
        "metadata": {"status": "default_fallback", "fallback": True, "source": "default_heuristics"},
        "is_default": True,
    },
    "level2_options_momentum": {
        "id": None,
        "strategy_name": "level2_options_momentum",
        "calibrated_at": "1970-01-01T00:00:00Z",
        "min_catalyst_score": 0.70,
        "rapid_tp_pct": 35.0,
        "post_spike_dip_exit_pct": 12.0,
        "stop_loss_pct": 30.0,
        "win_rate": 0.58,
        "profit_factor": 1.80,
        "sharpe_ratio": 1.60,
        "sample_count": 0,
        "metadata_json": '{"status":"default_fallback","fallback":true,"source":"default_heuristics"}',
        "metadata": {"status": "default_fallback", "fallback": True, "source": "default_heuristics"},
        "is_default": True,
    },
    "fast_tactical_jav": {
        "id": None,
        "strategy_name": "fast_tactical_jav",
        "calibrated_at": "1970-01-01T00:00:00Z",
        "min_catalyst_score": 0.60,
        "rapid_tp_pct": 2.5,
        "post_spike_dip_exit_pct": 1.0,
        "stop_loss_pct": 1.8,
        "win_rate": 0.62,
        "profit_factor": 1.90,
        "sharpe_ratio": 1.60,
        "sample_count": 0,
        "metadata_json": '{"status":"default_fallback","fallback":true,"source":"default_heuristics"}',
        "metadata": {"status": "default_fallback", "fallback": True, "source": "default_heuristics"},
        "is_default": True,
    },
}

REGRESSION_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS campaign_regression_parameters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    calibrated_at TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    min_catalyst_score REAL NOT NULL,
    rapid_tp_pct REAL NOT NULL,
    post_spike_dip_exit_pct REAL NOT NULL,
    stop_loss_pct REAL NOT NULL,
    win_rate REAL NOT NULL,
    profit_factor REAL NOT NULL,
    sharpe_ratio REAL NOT NULL,
    sample_count INTEGER NOT NULL,
    metadata_json TEXT
);
"""

REGRESSION_INDEX_DDL = """
CREATE INDEX IF NOT EXISTS idx_reg_param_strat_calib 
ON campaign_regression_parameters(strategy_name, calibrated_at DESC);
"""


@dataclass
class RegressionParameters:
    strategy_name: str
    calibrated_at: str
    min_catalyst_score: float
    rapid_tp_pct: float
    post_spike_dip_exit_pct: float
    stop_loss_pct: float
    win_rate: float
    profit_factor: float
    sharpe_ratio: float
    sample_count: int
    metadata_json: str = "{}"
    id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.id is None:
            d.pop("id", None)
        return d


@dataclass
class SimulatedTrade:
    symbol: str
    entry_time: str
    entry_price: float
    exit_time: str
    exit_price: float
    exit_reason: str  # "take_profit", "dip_exit", "stop_loss", "timeout"
    peak_price: float
    pnl: float
    return_pct: float
    holding_hours: float
    catalyst_score: float
    source_domain: str = ""


class _AutoClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            return super().__exit__(exc_type, exc_val, exc_tb)
        finally:
            self.close()


def ro_connect(db_path: Union[str, Path], timeout: float = 30.0) -> sqlite3.Connection:
    """Connect to SQLite in read-only mode using URI to prevent locks during live cycles."""
    p = Path(db_path).resolve().as_posix()
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=timeout, factory=_AutoClosingConnection)
    try:
        conn.execute("PRAGMA busy_timeout=30000;")
    except Exception:
        pass
    return conn


def ensure_regression_table_exists(conn_or_path: Union[sqlite3.Connection, str, Path]) -> None:
    """Ensure campaign_regression_parameters table and performance index exist."""
    if isinstance(conn_or_path, (str, Path)):
        with closing(sqlite3.connect(str(conn_or_path), timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute(REGRESSION_TABLE_DDL)
            conn.execute(REGRESSION_INDEX_DDL)
            conn.commit()
        return

    conn = conn_or_path
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute(REGRESSION_TABLE_DDL)
    conn.execute(REGRESSION_INDEX_DDL)
    conn.commit()


def persist_calibrated_parameters(
    params_or_strategy: Union[RegressionParameters, Dict[str, Any], str] = DEFAULT_STRATEGY_EQUITIES,
    min_catalyst_score: float = 0.65,
    rapid_tp_pct: float = 5.2,
    post_spike_dip_exit_pct: float = 2.0,
    stop_loss_pct: float = 6.0,
    win_rate: float = 0.60,
    profit_factor: float = 1.75,
    sharpe_ratio: float = 1.50,
    sample_count: int = 0,
    calibrated_at: Optional[str] = None,
    metadata_json: Optional[Union[str, Dict[str, Any]]] = None,
    db_path: Optional[Union[str, Path]] = None,
    control_db_path: Optional[Union[str, Path]] = None,
    sync_control_state: bool = True,
    **kwargs: Any,
) -> int:
    """
    Persist calibrated parameters into database/trading_memory.db and sync/mirror
    into database/control.db:state['campaign_regression_parameters'].

    Accepts either a RegressionParameters instance, a dictionary, or keyword arguments.
    Returns the inserted primary key ID.
    """
    # 1. Resolve candidate parameter object or strategy identifier
    candidate = params_or_strategy
    if candidate == DEFAULT_STRATEGY_EQUITIES and ("params" in kwargs or "parameters" in kwargs):
        candidate = kwargs.get("params") or kwargs.get("parameters")

    extracted_strategy: Optional[str] = None

    if isinstance(candidate, RegressionParameters):
        extracted_strategy = candidate.strategy_name
        min_catalyst_score = candidate.min_catalyst_score
        rapid_tp_pct = candidate.rapid_tp_pct
        post_spike_dip_exit_pct = candidate.post_spike_dip_exit_pct
        stop_loss_pct = candidate.stop_loss_pct
        win_rate = candidate.win_rate
        profit_factor = candidate.profit_factor
        sharpe_ratio = candidate.sharpe_ratio
        sample_count = candidate.sample_count
        calibrated_at = candidate.calibrated_at
        metadata_json = candidate.metadata_json
    elif isinstance(candidate, dict):
        p = candidate
        extracted_strategy = p.get("strategy_name") or p.get("strategy")
        min_catalyst_score = float(p.get("min_catalyst_score", min_catalyst_score))
        rapid_tp_pct = float(p.get("rapid_tp_pct", rapid_tp_pct))
        post_spike_dip_exit_pct = float(p.get("post_spike_dip_exit_pct", post_spike_dip_exit_pct))
        stop_loss_pct = float(p.get("stop_loss_pct", stop_loss_pct))
        win_rate = float(p.get("win_rate", win_rate))
        profit_factor = float(p.get("profit_factor", profit_factor))
        sharpe_ratio = float(p.get("sharpe_ratio", sharpe_ratio))
        sample_count = int(p.get("sample_count", p.get("sample_trades", sample_count)))
        calibrated_at = p.get("calibrated_at", calibrated_at)
        metadata_json = p.get("metadata_json", p.get("metadata", metadata_json))
    elif isinstance(candidate, str):
        extracted_strategy = candidate
    elif candidate is not None:
        extracted_strategy = str(candidate)

    # 2. Strategy name resolution with precedence:
    # 1st priority: explicit keyword argument `strategy_name` or `strategy`
    # 2nd priority: strategy extracted from RegressionParameters or dict
    # 3rd priority: positional string candidate
    # 4th priority: DEFAULT_STRATEGY_EQUITIES fallback
    kw_strategy = kwargs.get("strategy_name") or kwargs.get("strategy")
    if kw_strategy:
        strategy_name = str(kw_strategy)
    elif extracted_strategy:
        strategy_name = str(extracted_strategy)
    else:
        strategy_name = DEFAULT_STRATEGY_EQUITIES

    # 3. Explicit kwargs overrides for numerical and metadata fields
    if "min_catalyst_score" in kwargs:
        min_catalyst_score = float(kwargs["min_catalyst_score"])
    if "rapid_tp_pct" in kwargs:
        rapid_tp_pct = float(kwargs["rapid_tp_pct"])
    if "post_spike_dip_exit_pct" in kwargs:
        post_spike_dip_exit_pct = float(kwargs["post_spike_dip_exit_pct"])
    if "stop_loss_pct" in kwargs:
        stop_loss_pct = float(kwargs["stop_loss_pct"])
    if "win_rate" in kwargs:
        win_rate = float(kwargs["win_rate"])
    if "profit_factor" in kwargs:
        profit_factor = float(kwargs["profit_factor"])
    if "sharpe_ratio" in kwargs:
        sharpe_ratio = float(kwargs["sharpe_ratio"])
    if "sample_count" in kwargs:
        sample_count = int(kwargs["sample_count"])
    elif "sample_trades" in kwargs:
        sample_count = int(kwargs["sample_trades"])
    if "calibrated_at" in kwargs:
        calibrated_at = kwargs["calibrated_at"]

    # 4. Enforce institutional safety corridor clamping prior to persistence and state mirroring
    raw_params = {
        "strategy_name": strategy_name,
        "min_catalyst_score": min_catalyst_score,
        "rapid_tp_pct": rapid_tp_pct,
        "post_spike_dip_exit_pct": post_spike_dip_exit_pct,
        "stop_loss_pct": stop_loss_pct,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "sharpe_ratio": sharpe_ratio,
        "sample_count": sample_count,
    }
    clamped_params = clamp_calibrated_parameters(raw_params, strategy_name=strategy_name)
    min_catalyst_score = float(clamped_params["min_catalyst_score"])
    rapid_tp_pct = float(clamped_params["rapid_tp_pct"])
    post_spike_dip_exit_pct = float(clamped_params["post_spike_dip_exit_pct"])
    stop_loss_pct = float(clamped_params["stop_loss_pct"])

    if isinstance(candidate, RegressionParameters):
        candidate.min_catalyst_score = min_catalyst_score
        candidate.rapid_tp_pct = rapid_tp_pct
        candidate.post_spike_dip_exit_pct = post_spike_dip_exit_pct
        candidate.stop_loss_pct = stop_loss_pct
    elif isinstance(candidate, dict):
        candidate["min_catalyst_score"] = min_catalyst_score
        candidate["rapid_tp_pct"] = rapid_tp_pct
        candidate["post_spike_dip_exit_pct"] = post_spike_dip_exit_pct
        candidate["stop_loss_pct"] = stop_loss_pct

    ts = str(calibrated_at) if calibrated_at else _normalize_utc_iso(datetime.now(timezone.utc))
    raw_meta = metadata_json or kwargs.get("metadata_json") or kwargs.get("metadata")
    if isinstance(raw_meta, dict):
        meta_str = json.dumps(raw_meta)
    elif isinstance(raw_meta, str):
        meta_str = raw_meta
    else:
        meta_str = "{}"

    resolved_db_path = (
        db_path
        if db_path is not None
        else (
            kwargs.get("tm_db_path")
            or kwargs.get("trading_memory_db")
            or kwargs.get("trading_memory_db_path")
        )
    )
    resolved_ctrl_db_path = (
        control_db_path
        if control_db_path is not None
        else (
            kwargs.get("ctrl_db_path")
            or kwargs.get("control_db")
        )
    )

    target_tm_db = Path(resolved_db_path) if resolved_db_path else DEFAULT_TRADING_MEMORY_DB
    target_ctrl_db = (
        Path(resolved_ctrl_db_path)
        if resolved_ctrl_db_path
        else (
            DEFAULT_CONTROL_DB
            if resolved_db_path is None or Path(resolved_db_path) == DEFAULT_TRADING_MEMORY_DB
            else None
        )
    )

    target_tm_db.parent.mkdir(parents=True, exist_ok=True)
    row_id = 0
    with closing(sqlite3.connect(str(target_tm_db), timeout=30.0)) as conn:
        conn.execute("PRAGMA busy_timeout=30000;")
        ensure_regression_table_exists(conn)
        cur = conn.execute(
            """
            INSERT INTO campaign_regression_parameters (
                calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                sharpe_ratio, sample_count, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                str(strategy_name),
                float(min_catalyst_score),
                float(rapid_tp_pct),
                float(post_spike_dip_exit_pct),
                float(stop_loss_pct),
                float(win_rate),
                float(profit_factor),
                float(sharpe_ratio),
                int(sample_count),
                meta_str,
            ),
        )
        row_id = int(cur.lastrowid or 0)
        try:
            max_ts_row = conn.execute(
                "SELECT MAX(REPLACE(REPLACE(calibrated_at, ' ', 'T'), 'Z', '+00:00')) FROM campaign_regression_parameters"
            ).fetchone()
            max_ts_str = str(max_ts_row[0]) if (max_ts_row and max_ts_row[0]) else ts
            ref_dt = _parse_iso_utc(max_ts_str)
            prune_cutoff = _normalize_utc_iso(ref_dt - timedelta(days=7))
            conn.execute(
                """DELETE FROM campaign_regression_parameters
                   WHERE id NOT IN (
                       SELECT c2.id FROM campaign_regression_parameters c2
                       WHERE c2.id = (
                           SELECT c3.id FROM campaign_regression_parameters c3
                           WHERE c3.strategy_name = c2.strategy_name
                           ORDER BY REPLACE(REPLACE(COALESCE(c3.calibrated_at, ''), ' ', 'T'), 'Z', '+00:00') DESC, c3.id DESC LIMIT 1
                       )
                   )
                   AND (REPLACE(REPLACE(COALESCE(calibrated_at, ''), ' ', 'T'), 'Z', '+00:00') < ? OR id NOT IN (SELECT id FROM campaign_regression_parameters ORDER BY REPLACE(REPLACE(COALESCE(calibrated_at, ''), ' ', 'T'), 'Z', '+00:00') DESC, id DESC LIMIT 2000))""",
                (prune_cutoff,)
            )
        except Exception:
            pass
        conn.commit()

    # Mirror to control.db state
    if sync_control_state and target_ctrl_db and target_ctrl_db.exists():
        try:
            target_ctrl_db.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(str(target_ctrl_db), timeout=30.0)) as cconn:
                cconn.execute("PRAGMA busy_timeout=30000;")
                cconn.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
                
                # Dynamic check for columns in table state (e.g. updated_at)
                state_cols = [c[1] for c in cconn.execute("PRAGMA table_info(state)").fetchall()]
                has_updated_at = "updated_at" in state_cols

                srow = cconn.execute(
                    "SELECT value FROM state WHERE key = 'campaign_regression_parameters'"
                ).fetchone()
                state_data: Dict[str, Any] = {}
                if srow and srow[0]:
                    try:
                        state_data = json.loads(srow[0])
                    except Exception:
                        state_data = {}

                parsed_meta: Dict[str, Any] = {}
                if meta_str:
                    try:
                        parsed_meta = json.loads(meta_str) if isinstance(meta_str, str) else dict(meta_str)
                    except Exception:
                        parsed_meta = {"raw": str(meta_str)}

                record = {
                    "id": row_id,
                    "calibrated_at": ts,
                    "strategy_name": str(strategy_name),
                    "min_catalyst_score": float(min_catalyst_score),
                    "rapid_tp_pct": float(rapid_tp_pct),
                    "post_spike_dip_exit_pct": float(post_spike_dip_exit_pct),
                    "stop_loss_pct": float(stop_loss_pct),
                    "win_rate": float(win_rate),
                    "profit_factor": float(profit_factor),
                    "sharpe_ratio": float(sharpe_ratio),
                    "sample_count": int(sample_count),
                    "metadata": parsed_meta,
                }
                state_data[str(strategy_name)] = record
                state_data["latest"] = record
                state_data["updated_at"] = ts

                val_json = json.dumps(state_data)
                strat_val_json = json.dumps(record)

                if has_updated_at:
                    cconn.execute(
                        "INSERT OR REPLACE INTO state (key, value, updated_at) VALUES ('campaign_regression_parameters', ?, ?)",
                        (val_json, ts),
                    )
                    cconn.execute(
                        "INSERT OR REPLACE INTO state (key, value, updated_at) VALUES (?, ?, ?)",
                        (f"regression_parameters:{strategy_name}", strat_val_json, ts),
                    )
                else:
                    cconn.execute(
                        "INSERT OR REPLACE INTO state (key, value) VALUES ('campaign_regression_parameters', ?)",
                        (val_json,),
                    )
                    cconn.execute(
                        "INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)",
                        (f"regression_parameters:{strategy_name}", strat_val_json),
                    )
                cconn.commit()
        except Exception as e:
            LOG.warning(f"Could not sync regression parameters to control.db state: {e}")

    return row_id


def clamp_calibrated_parameters(
    params: Dict[str, Any],
    strategy_name: str = DEFAULT_STRATEGY_EQUITIES
) -> Dict[str, Any]:
    """
    Applies safety clamps to ensure parameters stay within institutional corridors:
    - DEFAULT_STRATEGY_OPTIONS ('level2_options_momentum'):
        rapid_tp_pct in [15.0, 100.0]
        post_spike_dip_exit_pct in [5.0, 30.0]
        stop_loss_pct in [10.0, 60.0]
        min_catalyst_score in [0.40, 0.95]
    - DEFAULT_STRATEGY_JAV ('fast_tactical_jav'):
        rapid_tp_pct in [1.0, 10.0]
        post_spike_dip_exit_pct in [0.2, 5.0]
        stop_loss_pct in [0.5, 10.0]
        min_catalyst_score in [0.30, 0.95]
    - DEFAULT_STRATEGY_EQUITIES ('ride_the_hype_equities') and all others:
        rapid_tp_pct in [2.0, 20.0]
        post_spike_dip_exit_pct in [0.5, 6.0]
        stop_loss_pct in [2.0, 15.0]
        min_catalyst_score in [0.30, 0.95]
    """
    clamped = dict(params)
    strat = strategy_name or clamped.get("strategy_name") or DEFAULT_STRATEGY_EQUITIES
    strat_lower = str(strat).lower()
    if strat == DEFAULT_STRATEGY_OPTIONS or "option" in strat_lower:
        clamped["rapid_tp_pct"] = max(15.0, min(100.0, float(clamped.get("rapid_tp_pct", 35.0))))
        clamped["post_spike_dip_exit_pct"] = max(5.0, min(30.0, float(clamped.get("post_spike_dip_exit_pct", 12.0))))
        clamped["stop_loss_pct"] = max(10.0, min(60.0, float(clamped.get("stop_loss_pct", 30.0))))
        clamped["min_catalyst_score"] = max(0.40, min(0.95, float(clamped.get("min_catalyst_score", 0.70))))
    elif strat == DEFAULT_STRATEGY_JAV or "jav" in strat_lower:
        clamped["rapid_tp_pct"] = max(1.0, min(10.0, float(clamped.get("rapid_tp_pct", 2.5))))
        clamped["post_spike_dip_exit_pct"] = max(0.2, min(5.0, float(clamped.get("post_spike_dip_exit_pct", 1.0))))
        clamped["stop_loss_pct"] = max(0.5, min(10.0, float(clamped.get("stop_loss_pct", 1.8))))
        clamped["min_catalyst_score"] = max(0.30, min(0.95, float(clamped.get("min_catalyst_score", 0.60))))
    else:
        clamped["rapid_tp_pct"] = max(2.0, min(20.0, float(clamped.get("rapid_tp_pct", 5.2))))
        clamped["post_spike_dip_exit_pct"] = max(0.5, min(6.0, float(clamped.get("post_spike_dip_exit_pct", 2.0))))
        clamped["stop_loss_pct"] = max(2.0, min(15.0, float(clamped.get("stop_loss_pct", 6.0))))
        clamped["min_catalyst_score"] = max(0.30, min(0.95, float(clamped.get("min_catalyst_score", 0.65))))
    return clamped


def load_calibrated_regression_parameters(
    db_path: Optional[Union[str, Path]] = None,
    strategy_name: str = DEFAULT_STRATEGY_EQUITIES,
    control_db_path: Optional[Union[str, Path]] = None,
    allow_state_fallback: bool = True,
    min_sample_count: Optional[int] = None,
    allow_synthetic_small_n: bool = False,
) -> Dict[str, Any]:
    """
    Loads the latest calibrated parameter set from SQLite.
    Enforces `sharpe_ratio > 0 AND profit_factor >= 1.0 AND COALESCE(sample_count, 0) >= 10`
    so negative or under-sampled historical rows never surface as live incumbents.
    Never raises an unhandled exception in live production.
    """
    target_tm_db = Path(db_path) if db_path else DEFAULT_TRADING_MEMORY_DB
    target_ctrl_db = Path(control_db_path) if control_db_path else (DEFAULT_CONTROL_DB if db_path is None or Path(db_path) == DEFAULT_TRADING_MEMORY_DB else None)
    try:
        is_prod_db = target_tm_db.resolve() == DEFAULT_TRADING_MEMORY_DB.resolve()
    except Exception:
        is_prod_db = (db_path is None)
    eff_min_samples = int(min_sample_count) if min_sample_count is not None else 10
    allow_small_n = bool(allow_synthetic_small_n) and (min_sample_count is None) and (not is_prod_db)

    saw_rejected_fit = False

    # 1. Attempt reading from primary table in trading_memory.db
    if target_tm_db.exists():
        try:
            with ro_connect(target_tm_db, timeout=5.0) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    """
                    SELECT id, calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                           post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                           sharpe_ratio, sample_count, metadata_json
                    FROM campaign_regression_parameters
                    WHERE strategy_name = ?
                      AND sharpe_ratio > 0
                      AND profit_factor >= 1.0
                      AND COALESCE(sample_count, 0) >= ?
                    ORDER BY REPLACE(REPLACE(COALESCE(calibrated_at, ''), ' ', 'T'), 'Z', '+00:00') DESC, id DESC
                    LIMIT 1
                    """,
                    (strategy_name, eff_min_samples),
                ).fetchone()
                if row is None and allow_small_n:
                    # Synthetic isolated-test fallback when unit-test helpers omit sample_count (default 0) or use tiny grids
                    row = conn.execute(
                        """
                        SELECT id, calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                               post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                               sharpe_ratio, sample_count, metadata_json
                        FROM campaign_regression_parameters
                        WHERE strategy_name = ?
                          AND sharpe_ratio > 0
                          AND profit_factor >= 1.0
                        ORDER BY REPLACE(REPLACE(COALESCE(calibrated_at, ''), ' ', 'T'), 'Z', '+00:00') DESC, id DESC
                        LIMIT 1
                        """,
                        (strategy_name,),
                    ).fetchone()

                if row:
                    meta_dict = {}
                    if row["metadata_json"]:
                        try:
                            meta_dict = json.loads(row["metadata_json"])
                        except Exception:
                            meta_dict = {}
                    res = dict(row)
                    res["min_catalyst_score"] = float(res["min_catalyst_score"])
                    res["rapid_tp_pct"] = float(res["rapid_tp_pct"])
                    res["post_spike_dip_exit_pct"] = float(res["post_spike_dip_exit_pct"])
                    res["stop_loss_pct"] = float(res["stop_loss_pct"])
                    res["win_rate"] = float(res["win_rate"])
                    res["profit_factor"] = float(res["profit_factor"])
                    res["sharpe_ratio"] = float(res["sharpe_ratio"])
                    res["sample_count"] = int(res["sample_count"])
                    res["metadata"] = meta_dict
                    res["is_default"] = False
                    return clamp_calibrated_parameters(res, strategy_name)
                any_row = conn.execute(
                    "SELECT 1 FROM campaign_regression_parameters WHERE strategy_name = ? LIMIT 1",
                    (strategy_name,),
                ).fetchone()
                if any_row is not None:
                    saw_rejected_fit = True
        except Exception as e:
            LOG.debug(f"Could not load regression parameters from trading_memory.db: {e}")

    # 2. Attempt fallback to control.db state
    if allow_state_fallback and target_ctrl_db and target_ctrl_db.exists():
        try:
            with ro_connect(target_ctrl_db, timeout=3.0) as cconn:
                srow = cconn.execute(
                    "SELECT value FROM state WHERE key = 'campaign_regression_parameters' OR key = ?",
                    (f"regression_parameters:{strategy_name}",),
                ).fetchone()
                if srow and srow[0]:
                    sdata = json.loads(srow[0])
                    strat_data = sdata.get(strategy_name) if isinstance(sdata, dict) and strategy_name in sdata else sdata
                    if strat_data and isinstance(strat_data, dict):
                        state_params = {
                            "id": strat_data.get("id"),
                            "calibrated_at": strat_data.get("calibrated_at"),
                            "strategy_name": strat_data.get("strategy_name", strategy_name),
                            "min_catalyst_score": float(strat_data.get("min_catalyst_score", 0.65)),
                            "rapid_tp_pct": float(strat_data.get("rapid_tp_pct", 5.2)),
                            "post_spike_dip_exit_pct": float(strat_data.get("post_spike_dip_exit_pct", 2.0)),
                            "stop_loss_pct": float(strat_data.get("stop_loss_pct", 6.0)),
                            "win_rate": float(strat_data.get("win_rate", 0.60)),
                            "profit_factor": float(strat_data.get("profit_factor", 1.75)),
                            "sharpe_ratio": float(strat_data.get("sharpe_ratio", 1.50)),
                            "sample_count": int(strat_data.get("sample_count", 0)),
                            "metadata_json": json.dumps(strat_data.get("metadata", {})),
                            "metadata": strat_data.get("metadata", {}),
                            "is_default": False,
                        }
                        if (
                            state_params["sharpe_ratio"] > 0.0
                            and state_params["profit_factor"] >= 1.0
                            and (state_params["sample_count"] >= eff_min_samples or allow_small_n)
                        ):
                            return clamp_calibrated_parameters(state_params, strategy_name)
                        saw_rejected_fit = True
        except Exception as e:
            LOG.debug(f"Could not load regression parameters from control.db state: {e}")

    # 3. Safe fallback to verified defaults
    fallback = DEFAULT_CALIBRATED_FALLBACKS.get(strategy_name)
    if fallback:
        fb_out = clamp_calibrated_parameters(dict(fallback), strategy_name)
        if saw_rejected_fit:
            fb_out["rejected_negative_fit"] = True
        return fb_out

    gen_out = clamp_calibrated_parameters({
        "id": None,
        "calibrated_at": None,
        "strategy_name": strategy_name,
        "min_catalyst_score": 0.65,
        "rapid_tp_pct": 5.0,
        "post_spike_dip_exit_pct": 1.5,
        "stop_loss_pct": 5.0,
        "win_rate": 0.50,
        "profit_factor": 1.00,
        "sharpe_ratio": 1.00,
        "sample_count": 0,
        "metadata_json": '{"fallback": true, "source": "generic_default"}',
        "metadata": {"fallback": True, "source": "generic_default"},
        "is_default": True,
    }, strategy_name)
    if saw_rejected_fit:
        gen_out["rejected_negative_fit"] = True
    return gen_out


def get_regression_summary_telemetry(
    db_path: Optional[Union[str, Path]] = None,
    control_db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Produce a consolidated telemetry metrics dictionary for Glance telemetry server
    and /widget/historical-regression.
    """
    target_tm_db = Path(db_path) if db_path else DEFAULT_TRADING_MEMORY_DB
    target_ctrl_db = Path(control_db_path) if control_db_path else DEFAULT_CONTROL_DB

    total_records = 0
    strategies: Dict[str, Dict[str, Any]] = {
        name: {
            **d,
            "win_rate_pct": round(d["win_rate"] * 100.0, 1),
        }
        for name, d in DEFAULT_CALIBRATED_FALLBACKS.items()
    }
    latest_record: Optional[Dict[str, Any]] = None

    if target_tm_db.exists():
        try:
            with ro_connect(target_tm_db, timeout=5.0) as conn:
                count_row = conn.execute("SELECT COUNT(*) FROM campaign_regression_parameters").fetchone()
                total_records = count_row[0] if count_row else 0

                if total_records > 0:
                    rows = conn.execute(
                        """
                        SELECT id, calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                               post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                               sharpe_ratio, sample_count, metadata_json
                        FROM campaign_regression_parameters
                        WHERE id IN (
                            SELECT MAX(id) FROM campaign_regression_parameters GROUP BY strategy_name
                        )
                        ORDER BY calibrated_at DESC
                        """
                    ).fetchall()

                    for r in rows:
                        strat_rec = {
                            "id": r[0],
                            "calibrated_at": r[1],
                            "strategy_name": r[2],
                            "min_catalyst_score": float(r[3]),
                            "rapid_tp_pct": float(r[4]),
                            "post_spike_dip_exit_pct": float(r[5]),
                            "stop_loss_pct": float(r[6]),
                            "win_rate": float(r[7]),
                            "win_rate_pct": round(float(r[7]) * 100.0, 1),
                            "profit_factor": float(r[8]),
                            "sharpe_ratio": float(r[9]),
                            "sample_count": int(r[10]),
                        }
                        strategies[r[2]] = strat_rec
                        if latest_record is None:
                            latest_record = strat_rec
        except Exception as e:
            LOG.debug(f"Telemetry query error on trading_memory.db: {e}")

    # Fallback to defaults if no records found
    if latest_record is None:
        eq_def = DEFAULT_CALIBRATED_FALLBACKS[DEFAULT_STRATEGY_EQUITIES]
        return {
            "status": "STANDBY (DEFAULT DEFAULTS)",
            "is_default": True,
            "total_calibrations": 0,
            "latest_calibrated_at": None,
            "age_seconds": None,
            "primary_strategy": DEFAULT_STRATEGY_EQUITIES,
            "min_catalyst_score": eq_def["min_catalyst_score"],
            "rapid_tp_pct": eq_def["rapid_tp_pct"],
            "post_spike_dip_exit_pct": eq_def["post_spike_dip_exit_pct"],
            "stop_loss_pct": eq_def["stop_loss_pct"],
            "win_rate": eq_def["win_rate"],
            "win_rate_pct": round(eq_def["win_rate"] * 100.0, 1),
            "profit_factor": eq_def["profit_factor"],
            "sharpe_ratio": eq_def["sharpe_ratio"],
            "sample_count": eq_def["sample_count"],
            "strategies": {
                name: {
                    **d,
                    "win_rate_pct": round(d["win_rate"] * 100.0, 1),
                }
                for name, d in DEFAULT_CALIBRATED_FALLBACKS.items()
            },
        }

    # Calculate age
    age_sec = None
    cal_ts = latest_record.get("calibrated_at")
    if cal_ts:
        try:
            dt = _parse_iso_utc(cal_ts)
            age_sec = round((datetime.now(timezone.utc) - dt).total_seconds(), 1)
        except Exception:
            age_sec = None

    return {
        "status": "CALIBRATED (ACTIVE)",
        "is_default": False,
        "total_calibrations": total_records,
        "latest_calibrated_at": cal_ts,
        "age_seconds": age_sec,
        "primary_strategy": latest_record.get("strategy_name", DEFAULT_STRATEGY_EQUITIES),
        "min_catalyst_score": latest_record.get("min_catalyst_score", 0.65),
        "rapid_tp_pct": latest_record.get("rapid_tp_pct", 5.2),
        "post_spike_dip_exit_pct": latest_record.get("post_spike_dip_exit_pct", 2.0),
        "stop_loss_pct": latest_record.get("stop_loss_pct", 6.0),
        "win_rate": latest_record.get("win_rate", 0.60),
        "win_rate_pct": latest_record.get("win_rate_pct", 60.0),
        "profit_factor": latest_record.get("profit_factor", 1.75),
        "sharpe_ratio": latest_record.get("sharpe_ratio", 1.50),
        "sample_count": latest_record.get("sample_count", 0),
        "strategies": strategies,
    }


class WeekendHistoricalRegressionEngine:
    """
    Dedicated weekend and after-hours historical regression engine.
    Calibrates "ride the hype" rapid entry and post-spike dip exit thresholds.
    Enforces strict zero-mutation broker write isolation.
    """

    def __init__(
        self,
        trading_memory_db: Optional[Union[str, Path]] = None,
        discovery_db: Optional[Union[str, Path]] = None,
        control_db: Optional[Union[str, Path]] = None,
        sediment_db: Optional[Union[str, Path]] = None,
        broker_transport: Optional[Any] = None,
        intraday_5m_db: Optional[Union[str, Path]] = None,
        use_intraday_5m: Optional[bool] = None,
        intraday_1h_db: Optional[Union[str, Path]] = None,
        daily_1d_db: Optional[Union[str, Path]] = None,
    ):
        self.tm_db = Path(trading_memory_db or DEFAULT_TRADING_MEMORY_DB)
        self.disc_db = Path(discovery_db or DEFAULT_DISCOVERY_DB)
        self.ctrl_db = Path(control_db) if control_db else (DEFAULT_CONTROL_DB if trading_memory_db is None or Path(trading_memory_db) == DEFAULT_TRADING_MEMORY_DB else None)
        self.sed_db = Path(sediment_db) if sediment_db else (DEFAULT_SEDIMENT_DB if trading_memory_db is None or Path(trading_memory_db) == DEFAULT_TRADING_MEMORY_DB else None)

        # Optional multi-timeframe OHLCV stores (`5m` -> `1h` -> `1d`) for true intrabar stop/TP fidelity.
        # Auto-enabled only when running against production `DEFAULT_DISCOVERY_DB` (never contaminates isolated unit tests!).
        self._store_5m = None
        self._store_1h = None
        self._store_1d = None
        _auto_prod_mtf = (use_intraday_5m is True) or (use_intraday_5m is None and self.disc_db == DEFAULT_DISCOVERY_DB)
        if intraday_5m_db is not None:
            _p5 = Path(intraday_5m_db)
            if _p5.is_file() and (use_intraday_5m is not False):
                try:
                    from trading_control.intraday_5m_store import Intraday5mStore
                    self._store_5m = Intraday5mStore(_p5)
                except Exception:
                    self._store_5m = None
        elif _auto_prod_mtf:
            _def5 = self.disc_db.parent / "intraday_5m_cache.sqlite"
            if _def5.is_file():
                try:
                    from trading_control.intraday_5m_store import Intraday5mStore
                    self._store_5m = Intraday5mStore(_def5)
                except Exception:
                    self._store_5m = None

        if intraday_1h_db is not None or (_auto_prod_mtf and use_intraday_5m is not False):
            _p1h = Path(intraday_1h_db) if intraday_1h_db is not None else (self.disc_db.parent / "intraday_1h_cache.sqlite")
            if _p1h.is_file():
                try:
                    from trading_control.multi_tf_store import TimeframeStore
                    self._store_1h = TimeframeStore(_p1h, timeframe="1h")
                except Exception:
                    self._store_1h = None

        if daily_1d_db is not None or (_auto_prod_mtf and use_intraday_5m is not False):
            _p1d = Path(daily_1d_db) if daily_1d_db is not None else (self.disc_db.parent / "daily_us_cache.sqlite")
            if _p1d.is_file():
                try:
                    from trading_control.multi_tf_store import TimeframeStore
                    self._store_1d = TimeframeStore(_p1d, timeframe="1d")
                except Exception:
                    self._store_1d = None

        # STRICT BROKER WRITE ISOLATION:
        # Enforce that no write-enabled broker can ever be attached to the regression engine.
        if broker_transport is not None:
            if getattr(broker_transport, "allow_writes", False):
                raise ValueError("Strict Broker Isolation Violation: Regression engine cannot accept write-enabled broker transport.")
        self.broker = broker_transport

    def load_source_trust_weights(self) -> Dict[str, float]:
        """Loads domain trust weights from source_trust_registry in sediment_ledger.db."""
        weights = {}
        if not self.sed_db or not self.sed_db.exists():
            return weights
        try:
            with ro_connect(self.sed_db) as conn:
                rows = conn.execute("SELECT source_domain, calibrated_weight FROM source_trust_registry").fetchall()
                for dom, wt in rows:
                    if dom and wt is not None:
                        weights[dom.lower().strip()] = float(wt)
        except Exception as e:
            LOG.warning(f"Error reading source trust weights: {e}")
        return weights

    def detect_market_regime(self) -> str:
        """Reads current macro_regime from control.db:state (read-only), defaulting to NEUTRAL_ROTATION."""
        if not self.ctrl_db or not self.ctrl_db.exists():
            return "NEUTRAL_ROTATION"
        try:
            with ro_connect(self.ctrl_db, timeout=3.0) as conn:
                row = conn.execute("SELECT value FROM state WHERE key = 'macro_regime'").fetchone()
                if row and row[0]:
                    data = json.loads(row[0])
                    if isinstance(data, dict):
                        reg = str(data.get("regime") or "").strip().upper()
                        if reg:
                            return reg
                    elif isinstance(data, str) and data.strip():
                        return data.strip().upper()
        except Exception as e:
            LOG.debug(f"Could not read macro_regime from control.db: {e}")
        return "NEUTRAL_ROTATION"

    @staticmethod
    def _load_article_received_map(
        conn: sqlite3.Connection,
        rows: List[Any],
        tables: set,
    ) -> Dict[str, str]:
        """Batch-loads `articles.received_at` for all referenced catalyst article IDs (R3)."""
        if "articles" not in tables or not rows:
            return {}
        aids: List[str] = []
        seen = set()
        for r in rows:
            rd = dict(r) if not isinstance(r, dict) else r
            aid = _extract_catalyst_article_id(rd)
            if aid and aid not in seen:
                seen.add(aid)
                aids.append(aid)
        if not aids:
            return {}
        out: Dict[str, str] = {}
        try:
            for i in range(0, len(aids), 400):
                chunk = aids[i : i + 400]
                ph = ",".join("?" for _ in chunk)
                for ar in conn.execute(
                    f"SELECT id, received_at FROM articles WHERE id IN ({ph})",
                    tuple(chunk),
                ).fetchall():
                    if ar[0] and ar[1]:
                        out[str(ar[0])] = str(ar[1])
        except Exception:
            pass
        return out

    def _load_catalysts_single_direction(
        self,
        conn: sqlite3.Connection,
        dir_clause: str,
        min_score: float,
        symbol: Optional[str],
        apply_trust_weights: bool,
        limit: int,
        trust_weights: Dict[str, float],
        tables: set,
        *,
        allow_retroactive_trust: bool = False,
        deduplicate_articles: bool = True,
    ) -> List[Dict[str, Any]]:
        """Loads catalysts for a single direction SQL filter using causal `usable_at` alignment (R3)."""
        base_where = f"{dir_clause} AND score >= ?"
        base_params: List[Any] = [min_score * 0.5 if (apply_trust_weights and allow_retroactive_trust) else min_score]
        if symbol:
            base_where += " AND symbol = ?"
            base_params.append(symbol)

        rows: List[Dict[str, Any]] = []
        article_received_map: Dict[str, str] = {}
        if "bars" in tables:
            try:
                max_bar_row = conn.execute(
                    "SELECT MAX(REPLACE(REPLACE(as_of, ' ', 'T'), 'Z', '+00:00')) FROM bars WHERE volume > 0"
                ).fetchone()
                max_bar_str = max_bar_row[0] if max_bar_row else None
                if max_bar_str:
                    max_dt = _parse_iso_utc(max_bar_str)
                    cutoff_str = (max_dt - timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%S.999999+00:00")
                    earliest_str = (max_dt - timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%S+00:00")
                    fetch_limit = max(limit * (3 if deduplicate_articles else 2), 1)
                    # Fast set of symbols with >= 3 active bars in the calibration window
                    valid_syms_rows = conn.execute(
                        "SELECT symbol FROM bars WHERE volume > 0 AND as_of >= ? GROUP BY symbol HAVING COUNT(*) >= 3",
                        (earliest_str[:10],),
                    ).fetchall()
                    valid_syms = {str(r[0]) for r in valid_syms_rows if r and r[0]}
                    if valid_syms:
                        cand_rows = conn.execute(
                            f"""
                            SELECT id, symbol, kind, direction, score, payload, observed_at, expires_at
                            FROM catalysts
                            WHERE {base_where}
                              AND REPLACE(REPLACE(observed_at, ' ', 'T'), 'Z', '+00:00') <= ?
                              AND REPLACE(REPLACE(observed_at, ' ', 'T'), 'Z', '+00:00') >= ?
                            ORDER BY REPLACE(REPLACE(observed_at, ' ', 'T'), 'Z', '+00:00') DESC LIMIT ?
                            """,
                            base_params + [cutoff_str, earliest_str, fetch_limit * 8],
                        ).fetchall()
                        # Preload bar timestamps & articles.received_at for candidate rows
                        cand_filtered = [dict(r) for r in cand_rows if str(r["symbol"]) in valid_syms]
                        article_received_map = self._load_article_received_map(conn, cand_filtered, tables)
                        sym_bar_dts: Dict[str, List[datetime]] = {}
                        for rd in cand_filtered:
                            s_k = str(rd["symbol"])
                            if s_k not in sym_bar_dts:
                                b_rows = conn.execute(
                                    "SELECT as_of FROM bars WHERE symbol = ? AND volume > 0 AND as_of >= ? ORDER BY as_of ASC",
                                    (s_k, earliest_str[:10]),
                                ).fetchall()
                                parsed_dts = []
                                for br in b_rows:
                                    try:
                                        parsed_dts.append(_parse_iso_utc(br[0]))
                                    except Exception:
                                        pass
                                parsed_dts.sort()
                                sym_bar_dts[s_k] = parsed_dts
                            usable_str = _resolve_catalyst_usable_at(rd, article_received_map)
                            rd["usable_at"] = usable_str
                            try:
                                c_dt = _parse_iso_utc(usable_str)
                            except Exception:
                                continue
                            fwd_cnt = sum(1 for bd in sym_bar_dts[s_k] if bd >= c_dt)
                            if fwd_cnt >= 3:
                                rows.append(rd)
                                if len(rows) >= fetch_limit:
                                    break
                    if not rows:
                        aligned_query_2 = f"""
                            SELECT id, symbol, kind, direction, score, payload, observed_at, expires_at
                            FROM catalysts
                            WHERE {base_where}
                              AND REPLACE(REPLACE(observed_at, ' ', 'T'), 'Z', '+00:00') <= ?
                              AND (SELECT COUNT(*) FROM bars b WHERE b.symbol = catalysts.symbol AND b.volume > 0 AND SUBSTR(REPLACE(REPLACE(b.as_of, ' ', 'T'), 'Z', '+00:00'), 1, 19) >= SUBSTR(REPLACE(REPLACE(catalysts.observed_at, ' ', 'T'), 'Z', '+00:00'), 1, 19)) >= 2
                            ORDER BY REPLACE(REPLACE(observed_at, ' ', 'T'), 'Z', '+00:00') DESC LIMIT ?
                        """
                        cand2 = [dict(r) for r in conn.execute(aligned_query_2, base_params + [cutoff_str, fetch_limit]).fetchall()]
                        if cand2:
                            article_received_map.update(self._load_article_received_map(conn, cand2, tables))
                            for rd in cand2:
                                rd["usable_at"] = _resolve_catalyst_usable_at(rd, article_received_map)
                                rows.append(rd)
            except Exception:
                rows = []
        if not rows:
            seen_ids = {r["id"] for r in rows}
            fb_limit = max(limit * (2 if deduplicate_articles else 1), limit)
            fallback_query = f"""
                SELECT id, symbol, kind, direction, score, payload, observed_at, expires_at
                FROM catalysts
                WHERE {base_where}
                ORDER BY observed_at DESC LIMIT ?
            """
            fb_rows = [dict(r) for r in conn.execute(fallback_query, base_params + [fb_limit]).fetchall()]
            if fb_rows:
                article_received_map.update(self._load_article_received_map(conn, fb_rows, tables))
            for rd in fb_rows:
                if rd["id"] not in seen_ids:
                    rd["usable_at"] = _resolve_catalyst_usable_at(rd, article_received_map)
                    rows.append(rd)
                    seen_ids.add(rd["id"])
                    if len(rows) >= fb_limit:
                        break

        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            if not item.get("usable_at"):
                item["usable_at"] = _resolve_catalyst_usable_at(item, article_received_map)
            aid = _extract_catalyst_article_id(item)
            if aid and "article_id" not in item:
                item["article_id"] = aid
            domain = ""
            raw_src = ""
            payload_data = _extract_catalyst_payload(item)
            try:
                from urllib.parse import urlparse
                raw_src = str(
                    payload_data.get("source_domain")
                    or payload_data.get("domain")
                    or payload_data.get("source")
                    or payload_data.get("url")
                    or ""
                ).strip().lower()
                url_str = str(payload_data.get("url") or "").strip()
                if raw_src in ("headlinefeed", "unknown", "news.google.com", "google.com", "") and "://" in url_str:
                    url_host = (urlparse(url_str).hostname or "").lower()
                    if url_host and "news.google.com" not in url_host:
                        raw_src = url_host
                domain = raw_src
                if "://" in domain:
                    domain = (urlparse(domain).hostname or domain).lower()
                else:
                    domain = domain.split("/")[0].split("?")[0].split("#")[0].split(":")[0]
                changed = True
                while changed:
                    changed = False
                    for pfx in ("www.", "feeds.", "rss.", "news.", "finance.", "moxie.", "ir.", "investors.", "press."):
                        if domain.startswith(pfx) and domain != "news.google.com":
                            domain = domain[len(pfx):]
                            changed = True
            except Exception:
                pass
            item["source_domain"] = domain
            effective_score = float(item["score"])
            if apply_trust_weights and domain:
                matched_weight = None
                cand_keys = [domain, raw_src, f"{domain}.com", f"{domain}.gov"]
                parts = [p for p in domain.split(".") if p]
                for i in range(1, len(parts) - 1):
                    suffix = ".".join(parts[i:])
                    if suffix not in cand_keys:
                        cand_keys.append(suffix)
                for cand_key in cand_keys:
                    if cand_key and cand_key in trust_weights:
                        matched_weight = trust_weights[cand_key]
                        if "." in cand_key:
                            item["source_domain"] = cand_key
                        break
                already_weighted = isinstance(payload_data, dict) and payload_data.get("w_source") is not None
                vintage = payload_data.get("trust_weight_vintage") if isinstance(payload_data, dict) else None
                if already_weighted:
                    item["trust_weight_source"] = "preweighted_w_source"
                elif isinstance(vintage, dict) and vintage.get("w_source") is not None and vintage.get("applied") is False:
                    # Point-in-time weight vintage strictly <= usable_at
                    try:
                        v_as_of = vintage.get("as_of")
                        if not v_as_of or _parse_iso_utc(v_as_of) <= _parse_iso_utc(item["usable_at"]):
                            effective_score *= float(vintage["w_source"])
                            item["trust_weight_source"] = "vintage_point_in_time"
                    except Exception:
                        pass
                elif allow_retroactive_trust and matched_weight is not None:
                    effective_score *= matched_weight
                    item["trust_weight_source"] = "retroactive_opt_in"
                elif matched_weight is not None:
                    # R3: NEVER apply current source trust retroactively to non-preweighted historical rows!
                    item["trust_weight_retroactive_skipped"] = True
                    item["trust_weight_source"] = "skipped_retroactive"
            item["effective_score"] = effective_score

            if effective_score >= min_score:
                out.append(item)

        if deduplicate_articles:
            out = deduplicate_catalysts_by_article(out)

        def _usable_sort_key(c: Dict[str, Any]) -> float:
            try:
                return _parse_iso_utc(c.get("usable_at") or c.get("observed_at")).timestamp()
            except Exception:
                return 0.0

        out.sort(key=_usable_sort_key, reverse=True)
        return out[:limit]

    def load_catalysts(
        self,
        min_score: float = 0.5,
        symbol: Optional[str] = None,
        apply_trust_weights: bool = True,
        limit: int = 1000,
        direction_mode: str = "long",
        *,
        allow_retroactive_trust: bool = False,
        deduplicate_articles: bool = True,
    ) -> List[Dict[str, Any]]:
        """Queries discovery.db:catalysts with causal `usable_at` resolution, article deduplication,
        and strict non-retroactive source trust handling (R3).

        direction_mode:
          - 'long' (default): positive bullish catalysts (`direction > 0.0`)
          - 'short' / 'bear': negative bearish catalysts (`direction < 0.0`)
          - 'both' / 'bidirectional': balanced pool of bullish and bearish catalysts (`direction != 0.0`)
        """
        if not self.disc_db or not self.disc_db.exists():
            return []

        trust_weights = self.load_source_trust_weights() if apply_trust_weights else {}
        mode_norm = str(direction_mode or "long").strip().lower()

        try:
            with ro_connect(self.disc_db) as conn:
                conn.row_factory = sqlite3.Row
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if mode_norm in ("short", "bear", "put", "bearish"):
                    return self._load_catalysts_single_direction(
                        conn, "direction < 0.0", min_score, symbol, apply_trust_weights, limit, trust_weights, tables,
                        allow_retroactive_trust=allow_retroactive_trust,
                        deduplicate_articles=deduplicate_articles,
                    )
                if mode_norm in ("both", "bidirectional", "all", "regime_both"):
                    half = max(1, limit // 2)
                    pos_list = self._load_catalysts_single_direction(
                        conn, "direction > 0.0", min_score, symbol, apply_trust_weights, half, trust_weights, tables,
                        allow_retroactive_trust=allow_retroactive_trust,
                        deduplicate_articles=deduplicate_articles,
                    )
                    neg_list = self._load_catalysts_single_direction(
                        conn, "direction < 0.0", min_score, symbol, apply_trust_weights, limit - half, trust_weights, tables,
                        allow_retroactive_trust=allow_retroactive_trust,
                        deduplicate_articles=deduplicate_articles,
                    )
                    # Backfill if one side had fewer than half
                    if len(pos_list) < half and len(neg_list) >= (limit - half):
                        extra_neg = self._load_catalysts_single_direction(
                            conn, "direction < 0.0", min_score, symbol, apply_trust_weights, limit - len(pos_list), trust_weights, tables,
                            allow_retroactive_trust=allow_retroactive_trust,
                            deduplicate_articles=deduplicate_articles,
                        )
                        neg_list = extra_neg
                    elif len(neg_list) < (limit - half) and len(pos_list) >= half:
                        extra_pos = self._load_catalysts_single_direction(
                            conn, "direction > 0.0", min_score, symbol, apply_trust_weights, limit - len(neg_list), trust_weights, tables,
                            allow_retroactive_trust=allow_retroactive_trust,
                            deduplicate_articles=deduplicate_articles,
                        )
                        pos_list = extra_pos
                    combined = pos_list + neg_list
                    if deduplicate_articles:
                        combined = deduplicate_catalysts_by_article(combined)

                    def _usable_key(c: Dict[str, Any]) -> float:
                        try:
                            return _parse_iso_utc(c.get("usable_at") or c.get("observed_at")).timestamp()
                        except Exception:
                            return 0.0

                    combined.sort(key=_usable_key, reverse=True)
                    return combined[:limit]
                return self._load_catalysts_single_direction(
                    conn, "direction > 0.0", min_score, symbol, apply_trust_weights, limit, trust_weights, tables,
                    allow_retroactive_trust=allow_retroactive_trust,
                    deduplicate_articles=deduplicate_articles,
                )
        except Exception as e:
            LOG.warning(f"Error loading catalysts: {e}")
            return []

    def load_bars(self, symbol: Optional[str] = None, limit: int = 50000) -> List[Dict[str, Any]]:
        """Loads historic bars sorted ascending by timestamp."""
        if not self.disc_db or not self.disc_db.exists():
            return []
        query = "SELECT symbol, as_of, close, volume FROM bars WHERE volume > 0"
        params: List[Any] = []
        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)
        query += " ORDER BY as_of ASC LIMIT ?"
        params.append(limit)

        try:
            with ro_connect(self.disc_db) as conn:
                conn.row_factory = sqlite3.Row
                return [dict(r) for r in conn.execute(query, params).fetchall()]
        except Exception as e:
            LOG.warning(f"Error loading bars: {e}")
            return []

    def get_aligned_forward_bars(self, symbol: str, catalyst_time: str, *, max_5m_bars: int = 420) -> List[Dict[str, Any]]:
        """
        Retrieves chronological price bars for a symbol strictly occurring AT OR AFTER
        the catalyst timestamp (absolute prevention of look-ahead bias).
        Cascades `5m -> 1h -> 1d` intra-source OHLCV stores (verifying first bar falls within
        4-5 calendar days of `catalyst_time` so pre-5m catalysts cleanly drop to 1h or 1d
        without ever mixing dividend-adjusted Stooq bars with raw `discovery.db` bars).
        """
        if not self.disc_db or not self.disc_db.exists():
            if self._store_5m is None and self._store_1h is None and self._store_1d is None:
                return []
        try:
            cat_dt = _parse_iso_utc(catalyst_time)
            cat_ep = int(cat_dt.timestamp())
            for st_obj, max_b, max_gap_s in (
                (self._store_5m, int(max_5m_bars), 4 * 86400),
                (self._store_1h, 120, 4 * 86400),
                (self._store_1d, 30, 5 * 86400),
            ):
                if st_obj is None:
                    continue
                bars_tf = st_obj.get_forward_bars_after(
                    symbol,
                    cat_dt,
                    max_bars=max_b,
                    strict_after_open=False,
                    as_dicts=True,
                )
                if bars_tf:
                    f_ep = int(bars_tf[0].get("bar_start_epoch") or 0)
                    if f_ep >= cat_ep and (f_ep - cat_ep) <= max_gap_s:
                        return bars_tf
            if not self.disc_db or not self.disc_db.exists():
                return []
            # 19-char second-precision SQL lower bound avoids both ASCII '.' > '+' and naive-vs-suffixed length mismatch
            sql_lb = cat_dt.strftime("%Y-%m-%dT%H:%M:%S")
            with ro_connect(self.disc_db) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """
                    SELECT symbol, as_of, close, volume
                    FROM bars
                    WHERE symbol = ? AND REPLACE(REPLACE(as_of, ' ', 'T'), 'Z', '+00:00') >= ? AND volume > 0
                    ORDER BY REPLACE(REPLACE(as_of, ' ', 'T'), 'Z', '+00:00') ASC
                    """,
                    (symbol, sql_lb),
                ).fetchall()
                bars_list = []
                for r in rows:
                    bd = dict(r)
                    try:
                        if _parse_iso_utc(bd["as_of"]) >= cat_dt:
                            bars_list.append(bd)
                    except Exception:
                        bars_list.append(bd)
                bars_list.sort(key=lambda x: _parse_iso_utc(x["as_of"]))
            obs_dir = self.disc_db.parent / "observed" / "bars"
            if obs_dir.is_dir() and self.disc_db == DEFAULT_DISCOVERY_DB:
                if not hasattr(self, "_intraday_bars_cache"):
                    self._intraday_bars_cache: Dict[str, List[Dict[str, Any]]] = {}
                    try:
                        for jf in sorted(obs_dir.rglob("*.jsonl"))[-5:]:
                            for line in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
                                if not line.strip():
                                    continue
                                obj = json.loads(line)
                                b_sym = obj.get("symbol")
                                b_asof = obj.get("as_of") or obj.get("begins_at") or obj.get("observed_at")
                                b_close = float(obj.get("close_price") or obj.get("close") or 0.0)
                                b_vol = float(obj.get("volume") or 1.0)
                                if b_sym and b_asof and b_close > 0 and b_vol > 0:
                                    self._intraday_bars_cache.setdefault(str(b_sym), []).append({
                                        "symbol": str(b_sym),
                                        "as_of": _normalize_utc_iso(b_asof),
                                        "close": b_close,
                                        "volume": b_vol,
                                    })
                    except Exception:
                        pass
                extra = [b for b in self._intraday_bars_cache.get(symbol, []) if _parse_iso_utc(b["as_of"]) >= cat_dt]
                if extra:
                    seen_asof = {_parse_iso_utc(b["as_of"]) for b in bars_list}
                    for eb in extra:
                        eb_dt = _parse_iso_utc(eb["as_of"])
                        if eb_dt not in seen_asof:
                            bars_list.append(eb)
                            seen_asof.add(eb_dt)
                    bars_list.sort(key=lambda x: _parse_iso_utc(x["as_of"]))
            return bars_list
        except Exception as e:
            LOG.warning(f"Error retrieving aligned bars for {symbol}: {e}")
            return []

    def _preload_forward_bars_batch(self, cats: List[Dict[str, Any]]) -> None:
        """Batch-loads aligned forward bars per unique symbol strictly >= causal `usable_at` (R3)."""
        need = [
            c for c in cats
            if "_forward_bars" not in c and c.get("symbol") and (c.get("usable_at") or c.get("observed_at"))
        ]
        if not need or not self.disc_db or not self.disc_db.exists():
            return
        article_received_map: Dict[str, str] = {}
        try:
            with ro_connect(self.disc_db) as conn_a:
                tables_a = {r[0] for r in conn_a.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                article_received_map = self._load_article_received_map(conn_a, need, tables_a)
        except Exception:
            article_received_map = {}

        sym_min_dt: Dict[str, datetime] = {}
        for c in need:
            sym = str(c["symbol"])
            u_ts = _resolve_catalyst_usable_at(c, article_received_map)
            c["usable_at"] = u_ts
            try:
                cdt = _parse_iso_utc(u_ts)
            except Exception:
                continue
            if sym not in sym_min_dt or cdt < sym_min_dt[sym]:
                sym_min_dt[sym] = cdt

        bars_by_sym: Dict[str, List[Tuple[datetime, Dict[str, Any]]]] = {}
        bars_5m_by_sym: Dict[str, Tuple[List[int], List[Dict[str, Any]]]] = {}
        bars_1h_by_sym: Dict[str, Tuple[List[int], List[Dict[str, Any]]]] = {}
        bars_1d_by_sym: Dict[str, Tuple[List[int], List[Dict[str, Any]]]] = {}
        if self._store_5m is not None:
            for sym, min_dt in sym_min_dt.items():
                b5 = self._store_5m.get_bars(
                    sym,
                    start_ts=int(min_dt.timestamp()),
                    as_dicts=True,
                    bar_timestamp_mode="bar_start",
                )
                if b5:
                    bars_5m_by_sym[sym] = ([int(b["bar_start_epoch"]) for b in b5], b5)
        if self._store_1h is not None:
            for sym, min_dt in sym_min_dt.items():
                b1h = self._store_1h.get_bars(
                    sym,
                    start_ts=int(min_dt.timestamp()),
                    as_dicts=True,
                    bar_timestamp_mode="bar_start",
                )
                if b1h:
                    bars_1h_by_sym[sym] = ([int(b["bar_start_epoch"]) for b in b1h], b1h)
        if self._store_1d is not None:
            for sym, min_dt in sym_min_dt.items():
                b1d = self._store_1d.get_bars(
                    sym,
                    start_ts=int(min_dt.timestamp()),
                    as_dicts=True,
                    bar_timestamp_mode="bar_start",
                )
                if b1d:
                    bars_1d_by_sym[sym] = ([int(b["bar_start_epoch"]) for b in b1d], b1d)
        try:
            missing_5m_syms = {
                s: d for s, d in sym_min_dt.items()
                if s not in bars_5m_by_sym and s not in bars_1h_by_sym and s not in bars_1d_by_sym
            }
            if missing_5m_syms and self.disc_db and self.disc_db.exists():
                with ro_connect(self.disc_db) as conn:
                    conn.row_factory = sqlite3.Row
                    for sym, min_dt in missing_5m_syms.items():
                        sql_lb = min_dt.strftime("%Y-%m-%dT%H:%M:%S")
                        rows = conn.execute(
                            """
                            SELECT symbol, as_of, close, volume
                            FROM bars
                            WHERE symbol = ? AND REPLACE(REPLACE(as_of, ' ', 'T'), 'Z', '+00:00') >= ? AND volume > 0
                            ORDER BY REPLACE(REPLACE(as_of, ' ', 'T'), 'Z', '+00:00') ASC
                            """,
                            (sym, sql_lb),
                        ).fetchall()
                        parsed_list: List[Tuple[datetime, Dict[str, Any]]] = []
                        seen_dts = set()
                        for r in rows:
                            bd = dict(r)
                            try:
                                bdt = _parse_iso_utc(bd["as_of"])
                            except Exception:
                                continue
                            if bdt >= min_dt and bdt not in seen_dts:
                                seen_dts.add(bdt)
                                parsed_list.append((bdt, bd))
                        # Merge recent intraday JSONL bars when using production discovery.db
                        obs_dir = self.disc_db.parent / "observed" / "bars"
                        if obs_dir.is_dir() and self.disc_db == DEFAULT_DISCOVERY_DB:
                            if not hasattr(self, "_intraday_bars_cache"):
                                self._intraday_bars_cache = {}
                                try:
                                    for jf in sorted(obs_dir.rglob("*.jsonl"))[-5:]:
                                        for line in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
                                            if not line.strip():
                                                continue
                                            obj = json.loads(line)
                                            b_sym = obj.get("symbol")
                                            b_asof = obj.get("as_of") or obj.get("begins_at") or obj.get("observed_at")
                                            b_close = float(obj.get("close_price") or obj.get("close") or 0.0)
                                            b_vol = float(obj.get("volume") or 1.0)
                                            if b_sym and b_asof and b_close > 0 and b_vol > 0:
                                                self._intraday_bars_cache.setdefault(str(b_sym), []).append({
                                                    "symbol": str(b_sym),
                                                    "as_of": _normalize_utc_iso(b_asof),
                                                    "close": b_close,
                                                    "volume": b_vol,
                                                })
                                except Exception:
                                    pass
                            for eb in self._intraday_bars_cache.get(sym, []):
                                try:
                                    eb_dt = _parse_iso_utc(eb["as_of"])
                                except Exception:
                                    continue
                                if eb_dt >= min_dt and eb_dt not in seen_dts:
                                    seen_dts.add(eb_dt)
                                    parsed_list.append((eb_dt, eb))
                        parsed_list.sort(key=lambda x: x[0])
                        bars_by_sym[sym] = parsed_list
        except Exception as e:
            LOG.warning(f"Error batch-preloading forward bars: {e}")
            return

        import bisect
        for c in need:
            sym = str(c["symbol"])
            try:
                cdt = _parse_iso_utc(c.get("usable_at") or c["observed_at"])
            except Exception:
                c["_forward_bars"] = []
                continue
            cdt_ep = int(cdt.timestamp())
            matched_mtf = False
            for store_map, max_b, max_gap_s in (
                (bars_5m_by_sym, 420, 4 * 86400),
                (bars_1h_by_sym, 120, 4 * 86400),
                (bars_1d_by_sym, 30, 5 * 86400),
            ):
                if sym in store_map:
                    eps_tf, list_tf = store_map[sym]
                    lo_i = bisect.bisect_left(eps_tf, cdt_ep)
                    if lo_i < len(list_tf) and (eps_tf[lo_i] - cdt_ep) <= max_gap_s:
                        c["_forward_bars"] = list_tf[lo_i : lo_i + max_b]
                        matched_mtf = True
                        break
            if matched_mtf:
                continue
            sym_bars = bars_by_sym.get(sym) or []
            c["_forward_bars"] = [bd for bdt, bd in sym_bars if bdt >= cdt]

    def simulate_trade_for_catalyst(
        self,
        catalyst: Dict[str, Any],
        rapid_tp_pct: float = 5.2,
        post_spike_dip_exit_pct: float = 2.0,
        hwm_activation_pct: float = 2.0,
        stop_loss_pct: float = 6.0,
        max_holding_hours: float = 240.0,
        slippage_pct: float = 0.0005,
        min_catalyst_score: float = 0.65,
        clamp_to_threshold: bool = False,
        allow_short: bool = False,
    ) -> Optional[SimulatedTrade]:
        """
        Simulates "ride the hype" rapid entry and post-spike dip exit calculation
        on chronological forward bars strictly at or after causal `usable_at` (R3).
        When allow_short=True (e.g., level2_options_momentum put evaluation in bear/neutral regimes),
        negative-direction catalysts (`direction < 0`) are evaluated symmetrically as short/put trades.
        """
        score = catalyst.get("effective_score", catalyst.get("score", 0.0))
        direction = float(catalyst.get("direction", 1.0) or 0.0)
        if score < min_catalyst_score:
            return None
        if allow_short:
            if direction == 0.0:
                return None
        else:
            if direction <= 0.0:
                return None

        sym = catalyst["symbol"]
        cat_time = _resolve_catalyst_usable_at(catalyst)
        if not cat_time:
            return None
        entry_dt = _parse_iso_utc(cat_time)
        if "_forward_bars" in catalyst:
            raw_fbars = catalyst.get("_forward_bars") or []
            forward_bars = []
            for b in raw_fbars:
                try:
                    if _parse_iso_utc(b["as_of"]) >= entry_dt:
                        forward_bars.append(b)
                except Exception:
                    continue
        else:
            forward_bars = self.get_aligned_forward_bars(sym, cat_time)
        if not forward_bars:
            return None

        # Entry at first bar on/after causal usable_at timestamp + adverse slippage friction
        t0_bar = forward_bars[0]
        is_intraday_5m = bool(int(t0_bar.get("bar_seconds") or 0) == 300 and float(t0_bar.get("open") or 0.0) > 0.0)
        base_entry = float(t0_bar["open"]) if is_intraday_5m else float(t0_bar["close"])
        if base_entry <= 0:
            return None

        is_long = direction > 0.0
        entry_price = round(base_entry * (1.0 + slippage_pct), 4) if is_long else round(base_entry * (1.0 - slippage_pct), 4)
        if entry_price <= 0:
            return None

        peak_price = entry_price  # Most favorable price (max for long, min/trough for short/put)

        for i, bar in enumerate(forward_bars):
            curr_p = float(bar["close"])
            has_hl = (
                is_intraday_5m
                and bar.get("high") is not None
                and bar.get("low") is not None
                and float(bar["high"]) > 0.0
                and float(bar["low"]) > 0.0
            )
            bar_open = float(bar.get("open") or curr_p)
            bar_hi = float(bar["high"]) if has_hl else curr_p
            bar_lo = float(bar["low"]) if has_hl else curr_p
            bar_dt = _parse_iso_utc(bar["as_of"])
            elapsed_hours = (bar_dt - entry_dt).total_seconds() / 3600.0
            use_clamp = (not is_intraday_5m) and clamp_to_threshold and (elapsed_hours >= 20.0)

            if has_hl:
                # Strictly pessimistic intrabar ordering for 5-minute OHLCV bars:
                # 1) Protective Stop-Loss checked FIRST against worst intrabar extreme (low for long / high for short)
                worst_p = bar_lo if is_long else bar_hi
                best_p = bar_hi if is_long else bar_lo
                worst_ret_pct = (((worst_p - entry_price) / entry_price) * 100.0) if is_long else (((entry_price - worst_p) / entry_price) * 100.0)
                if worst_ret_pct <= -stop_loss_pct:
                    stop_px = entry_price * (1.0 - stop_loss_pct / 100.0) if is_long else entry_price * (1.0 + stop_loss_pct / 100.0)
                    raw_fill = min(bar_open, stop_px) if is_long else max(bar_open, stop_px)
                    fill_p = round(raw_fill * (1.0 - slippage_pct), 4) if is_long else round(raw_fill * (1.0 + slippage_pct), 4)
                    fill_ret = (((fill_p - entry_price) / entry_price) * 100.0) if is_long else (((entry_price - fill_p) / entry_price) * 100.0)
                    pnl_val = round((fill_p - entry_price) if is_long else (entry_price - fill_p), 4)
                    return SimulatedTrade(
                        symbol=sym,
                        entry_time=cat_time,
                        entry_price=entry_price,
                        exit_time=bar.get("bar_end_ts") or bar["as_of"],
                        exit_price=fill_p,
                        exit_reason="stop_loss",
                        peak_price=peak_price,
                        pnl=pnl_val,
                        return_pct=round(fill_ret, 4),
                        holding_hours=round(elapsed_hours, 2),
                        catalyst_score=score,
                        source_domain=catalyst.get("source_domain", ""),
                    )

                # 2) Post-Spike Dip Exit checked against prior-bar armed HWM BEFORE updating peak with current bar's best!
                prior_peak_gain_pct = (((peak_price - entry_price) / entry_price) * 100.0) if is_long else (((entry_price - peak_price) / entry_price) * 100.0)
                if prior_peak_gain_pct >= hwm_activation_pct:
                    dip_worst_pct = (((peak_price - worst_p) / peak_price) * 100.0) if is_long else (((worst_p - peak_price) / entry_price) * 100.0)
                    if dip_worst_pct >= post_spike_dip_exit_pct:
                        trig_px = (peak_price * (1.0 - post_spike_dip_exit_pct / 100.0)) if is_long else (peak_price + entry_price * (post_spike_dip_exit_pct / 100.0))
                        raw_fill = min(bar_open, trig_px) if is_long else max(bar_open, trig_px)
                        fill_p = round(raw_fill * (1.0 - slippage_pct), 4) if is_long else round(raw_fill * (1.0 + slippage_pct), 4)
                        fill_ret = (((fill_p - entry_price) / entry_price) * 100.0) if is_long else (((entry_price - fill_p) / entry_price) * 100.0)
                        pnl_val = round((fill_p - entry_price) if is_long else (entry_price - fill_p), 4)
                        return SimulatedTrade(
                            symbol=sym,
                            entry_time=cat_time,
                            entry_price=entry_price,
                            exit_time=bar.get("bar_end_ts") or bar["as_of"],
                            exit_price=fill_p,
                            exit_reason="dip_exit",
                            peak_price=peak_price,
                            pnl=pnl_val,
                            return_pct=round(fill_ret, 4),
                            holding_hours=round(elapsed_hours, 2),
                            catalyst_score=score,
                            source_domain=catalyst.get("source_domain", ""),
                        )

                # 3) Update peak with bar's favorable extreme & check Take Profit
                if (is_long and best_p > peak_price) or ((not is_long) and best_p < peak_price):
                    peak_price = best_p
                best_ret_pct = (((best_p - entry_price) / entry_price) * 100.0) if is_long else (((entry_price - best_p) / entry_price) * 100.0)
                if best_ret_pct >= rapid_tp_pct:
                    tp_px = entry_price * (1.0 + rapid_tp_pct / 100.0) if is_long else entry_price * (1.0 - rapid_tp_pct / 100.0)
                    raw_fill = max(bar_open, tp_px) if is_long else min(bar_open, tp_px)
                    fill_p = round(raw_fill * (1.0 - slippage_pct), 4) if is_long else round(raw_fill * (1.0 + slippage_pct), 4)
                    fill_ret = (((fill_p - entry_price) / entry_price) * 100.0) if is_long else (((entry_price - fill_p) / entry_price) * 100.0)
                    pnl_val = round((fill_p - entry_price) if is_long else (entry_price - fill_p), 4)
                    return SimulatedTrade(
                        symbol=sym,
                        entry_time=cat_time,
                        entry_price=entry_price,
                        exit_time=bar.get("bar_end_ts") or bar["as_of"],
                        exit_price=fill_p,
                        exit_reason="take_profit",
                        peak_price=peak_price,
                        pnl=pnl_val,
                        return_pct=round(fill_ret, 4),
                        holding_hours=round(elapsed_hours, 2),
                        catalyst_score=score,
                        source_domain=catalyst.get("source_domain", ""),
                    )
                ret_pct = (((curr_p - entry_price) / entry_price) * 100.0) if is_long else (((entry_price - curr_p) / entry_price) * 100.0)
                if elapsed_hours >= max_holding_hours or i == len(forward_bars) - 1:
                    fill_p = round(curr_p * (1.0 - slippage_pct), 4) if is_long else round(curr_p * (1.0 + slippage_pct), 4)
                    fill_ret = (((fill_p - entry_price) / entry_price) * 100.0) if is_long else (((entry_price - fill_p) / entry_price) * 100.0)
                    pnl_val = round((fill_p - entry_price) if is_long else (entry_price - fill_p), 4)
                    return SimulatedTrade(
                        symbol=sym,
                        entry_time=cat_time,
                        entry_price=entry_price,
                        exit_time=bar.get("bar_end_ts") or bar["as_of"],
                        exit_price=fill_p,
                        exit_reason="timeout",
                        peak_price=peak_price,
                        pnl=pnl_val,
                        return_pct=round(fill_ret, 4),
                        holding_hours=round(elapsed_hours, 2),
                        catalyst_score=score,
                        source_domain=catalyst.get("source_domain", ""),
                    )
                continue

            if is_long:
                if curr_p > peak_price:
                    peak_price = curr_p
                ret_pct = ((curr_p - entry_price) / entry_price) * 100.0
                peak_gain_pct = ((peak_price - entry_price) / entry_price) * 100.0
            else:
                if curr_p < peak_price:
                    peak_price = curr_p
                ret_pct = ((entry_price - curr_p) / entry_price) * 100.0
                peak_gain_pct = ((entry_price - peak_price) / entry_price) * 100.0

            # 1. Take Profit Trigger
            if ret_pct >= rapid_tp_pct:
                if use_clamp:
                    if is_long:
                        fill_p = round(min(curr_p, entry_price * (1.0 + rapid_tp_pct / 100.0)) * (1.0 - slippage_pct), 4)
                        fill_ret = ((fill_p - entry_price) / entry_price) * 100.0
                    else:
                        fill_p = round(max(curr_p, entry_price * (1.0 - rapid_tp_pct / 100.0)) * (1.0 + slippage_pct), 4)
                        fill_ret = ((entry_price - fill_p) / entry_price) * 100.0
                else:
                    fill_p = curr_p
                    fill_ret = ret_pct
                pnl_val = round((fill_p - entry_price) if is_long else (entry_price - fill_p), 4)
                return SimulatedTrade(
                    symbol=sym,
                    entry_time=cat_time,
                    entry_price=entry_price,
                    exit_time=bar["as_of"],
                    exit_price=fill_p,
                    exit_reason="take_profit",
                    peak_price=peak_price,
                    pnl=pnl_val,
                    return_pct=round(fill_ret, 4),
                    holding_hours=round(elapsed_hours, 2),
                    catalyst_score=score,
                    source_domain=catalyst.get("source_domain", ""),
                )

            # 2. Post-Spike Dip Exit Trigger
            # If favorable extreme exceeded HWM activation threshold, and price has retraced by post_spike_dip_exit_pct
            if peak_gain_pct >= hwm_activation_pct:
                if is_long:
                    dip_from_peak_pct = ((peak_price - curr_p) / peak_price) * 100.0
                else:
                    dip_from_peak_pct = ((curr_p - peak_price) / entry_price) * 100.0
                if dip_from_peak_pct >= post_spike_dip_exit_pct:
                    if use_clamp:
                        if is_long:
                            clamped_peak = min(peak_price, entry_price * (1.0 + rapid_tp_pct / 100.0))
                            fill_p = round(max(curr_p, clamped_peak * (1.0 - post_spike_dip_exit_pct / 100.0)) * (1.0 - slippage_pct), 4)
                            fill_ret = ((fill_p - entry_price) / entry_price) * 100.0
                        else:
                            clamped_trough = max(peak_price, entry_price * (1.0 - rapid_tp_pct / 100.0))
                            fill_p = round(min(curr_p, clamped_trough + entry_price * (post_spike_dip_exit_pct / 100.0)) * (1.0 + slippage_pct), 4)
                            fill_ret = ((entry_price - fill_p) / entry_price) * 100.0
                    else:
                        fill_p = curr_p
                        fill_ret = ret_pct
                    pnl_val = round((fill_p - entry_price) if is_long else (entry_price - fill_p), 4)
                    return SimulatedTrade(
                        symbol=sym,
                        entry_time=cat_time,
                        entry_price=entry_price,
                        exit_time=bar["as_of"],
                        exit_price=fill_p,
                        exit_reason="dip_exit",
                        peak_price=peak_price,
                        pnl=pnl_val,
                        return_pct=round(fill_ret, 4),
                        holding_hours=round(elapsed_hours, 2),
                        catalyst_score=score,
                        source_domain=catalyst.get("source_domain", ""),
                    )

            # 3. Protective Stop Loss Trigger
            if ret_pct <= -stop_loss_pct:
                if use_clamp:
                    if is_long:
                        stop_px = entry_price * (1.0 - stop_loss_pct / 100.0)
                        fill_p = round((0.70 * max(curr_p, stop_px) + 0.30 * curr_p) * (1.0 - slippage_pct), 4)
                        fill_ret = ((fill_p - entry_price) / entry_price) * 100.0
                    else:
                        stop_px = entry_price * (1.0 + stop_loss_pct / 100.0)
                        fill_p = round((0.70 * min(curr_p, stop_px) + 0.30 * curr_p) * (1.0 + slippage_pct), 4)
                        fill_ret = ((entry_price - fill_p) / entry_price) * 100.0
                else:
                    fill_p = curr_p
                    fill_ret = ret_pct
                pnl_val = round((fill_p - entry_price) if is_long else (entry_price - fill_p), 4)
                return SimulatedTrade(
                    symbol=sym,
                    entry_time=cat_time,
                    entry_price=entry_price,
                    exit_time=bar["as_of"],
                    exit_price=fill_p,
                    exit_reason="stop_loss",
                    peak_price=peak_price,
                    pnl=pnl_val,
                    return_pct=round(fill_ret, 4),
                    holding_hours=round(elapsed_hours, 2),
                    catalyst_score=score,
                    source_domain=catalyst.get("source_domain", ""),
                )

            # 4. Max Holding Timeout Closure
            if elapsed_hours >= max_holding_hours or i == len(forward_bars) - 1:
                pnl_val = round((curr_p - entry_price) if is_long else (entry_price - curr_p), 4)
                return SimulatedTrade(
                    symbol=sym,
                    entry_time=cat_time,
                    entry_price=entry_price,
                    exit_time=bar["as_of"],
                    exit_price=curr_p,
                    exit_reason="timeout",
                    peak_price=peak_price,
                    pnl=pnl_val,
                    return_pct=round(ret_pct, 4),
                    holding_hours=round(elapsed_hours, 2),
                    catalyst_score=score,
                    source_domain=catalyst.get("source_domain", ""),
                )

        return None

    def calculate_performance_metrics(self, trades: List[SimulatedTrade], use_return_pct: bool = False) -> Dict[str, float]:
        """Calculates win rate, profit factor, Sharpe ratio, and sample count."""
        n = len(trades)
        if n == 0:
            return {
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "return_profit_factor": 0.0,
                "sharpe_ratio": 0.0,
                "expectancy_sharpe": 0.0,
                "per_trade_sharpe": 0.0,
                "sample_count": 0,
                "avg_return": 0.0,
                "max_drawdown": 0.0,
            }

        returns = [t.return_pct for t in trades]
        pnls = [t.pnl for t in trades]
        wins = [r for r in returns if r > 0.0]
        losses = [r for r in returns if r < 0.0]

        win_rate = len(wins) / n
        gross_gains = sum(p for p in pnls if p > 0.0)
        gross_losses = abs(sum(p for p in pnls if p < 0.0))

        if gross_losses > 0:
            dollar_pf = round(gross_gains / gross_losses, 4)
        else:
            dollar_pf = 99.0 if gross_gains > 0 else 0.0

        ret_gains = sum(wins)
        ret_losses = abs(sum(losses))
        if ret_losses > 0:
            return_pf = round(ret_gains / ret_losses, 4)
        else:
            return_pf = 99.0 if ret_gains > 0 else 0.0

        mean_ret = sum(returns) / n
        variance = sum((r - mean_ret) ** 2 for r in returns) / n if n > 1 else 0.0
        std_dev = math.sqrt(variance)

        if std_dev > 1e-6:
            per_trade_sharpe = round(mean_ret / std_dev, 6)
            raw_sharpe = round((mean_ret / std_dev) * math.sqrt(min(n, 252)), 4)
            # Sample-confidence-shrunk per-trade Sharpe without sqrt(N) overtrading bias
            expectancy_sharpe = round((mean_ret / std_dev) * (n / (n + 5.0)) * 2.5, 4)
        else:
            per_trade_sharpe = 1.0 if mean_ret > 0 else 0.0
            raw_sharpe = 1.0 if mean_ret > 0 else 0.0
            expectancy_sharpe = 1.0 if mean_ret > 0 else 0.0

        profit_factor = return_pf if use_return_pct else dollar_pf
        sharpe_ratio = expectancy_sharpe if use_return_pct else raw_sharpe

        cum_ret = 0.0
        peak_cum = 0.0
        max_dd = 0.0
        for r in returns:
            cum_ret += r
            if cum_ret > peak_cum:
                peak_cum = cum_ret
            dd = peak_cum - cum_ret
            if dd > max_dd:
                max_dd = dd

        return {
            "win_rate": round(win_rate, 4),
            "profit_factor": round(profit_factor, 4),
            "return_profit_factor": round(return_pf, 4),
            "sharpe_ratio": round(sharpe_ratio, 4),
            "expectancy_sharpe": round(expectancy_sharpe, 4),
            "per_trade_sharpe": per_trade_sharpe,
            "sample_count": n,
            "avg_return": round(mean_ret, 4),
            "max_drawdown": round(max_dd, 4),
        }

    @staticmethod
    def _metrics_from_return_pcts(returns: List[float]) -> Dict[str, float]:
        """Exact parity with calculate_performance_metrics(..., use_return_pct=True)."""
        n = len(returns)
        if n == 0:
            return {
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "return_profit_factor": 0.0,
                "sharpe_ratio": 0.0,
                "expectancy_sharpe": 0.0,
                "per_trade_sharpe": 0.0,
                "sample_count": 0,
                "avg_return": 0.0,
                "max_drawdown": 0.0,
                "skewness": 0.0,
                "excess_kurtosis": 0.0,
            }
        wins = [r for r in returns if r > 0.0]
        losses = [r for r in returns if r < 0.0]
        win_rate = len(wins) / n
        ret_gains = sum(wins)
        ret_losses = abs(sum(losses))
        if ret_losses > 0.0:
            return_pf = round(ret_gains / ret_losses, 4)
        else:
            return_pf = 99.0 if ret_gains > 0.0 else 0.0
        mean_ret = sum(returns) / n
        variance = sum((r - mean_ret) ** 2 for r in returns) / n if n > 1 else 0.0
        std_dev = math.sqrt(variance)
        skew_v, ekurt_v = _sample_higher_moments(returns, mean_ret, std_dev)
        if std_dev > 1e-6:
            # Unscaled per-trade Sharpe (mean / std) for statistically exact Bailey-LdP DSR
            per_trade_sharpe = round(mean_ret / std_dev, 6)
            expectancy_sharpe = round((mean_ret / std_dev) * (n / (n + 5.0)) * 2.5, 4)
        else:
            per_trade_sharpe = 1.0 if mean_ret > 0.0 else 0.0
            expectancy_sharpe = 1.0 if mean_ret > 0.0 else 0.0
        cum_ret = 0.0
        peak_cum = 0.0
        max_dd = 0.0
        for r in returns:
            cum_ret += r
            if cum_ret > peak_cum:
                peak_cum = cum_ret
            dd = peak_cum - cum_ret
            if dd > max_dd:
                max_dd = dd
        return {
            "win_rate": round(win_rate, 4),
            "profit_factor": round(return_pf, 4),
            "return_profit_factor": round(return_pf, 4),
            "sharpe_ratio": round(expectancy_sharpe, 4),
            "expectancy_sharpe": round(expectancy_sharpe, 4),
            "per_trade_sharpe": per_trade_sharpe,
            "sample_count": n,
            "avg_return": round(mean_ret, 4),
            "max_drawdown": round(max_dd, 4),
            "skewness": skew_v,
            "excess_kurtosis": ekurt_v,
        }

    def _simulate_abtp_grid_tensor(
        self,
        cats: List[Dict[str, Any]],
        param_tuples: List[Tuple[float, float, float, float]],
        *,
        allow_short: bool = False,
        slippage_pct: float = 0.0005,
        max_holding_hours: float = 240.0,
        device: str = "cpu",
    ) -> Tuple[Any, Any, Any, str]:
        """Vectorized GPU (PyTorch CUDA) / CPU (NumPy) evaluation of all (sim_tp, sim_dip, sim_sl, hwm_act)
        parameter tuples across all catalyst bar trajectories simultaneously.
        Returns (returns_matrix [G, N], valid_entry_mask [N], scores_arr [N], backend_label)."""
        import numpy as np

        n_cats = len(cats)
        g_cnt = len(param_tuples)
        if n_cats == 0 or g_cnt == 0:
            return np.zeros((g_cnt, n_cats), dtype=np.float64), np.zeros(n_cats, dtype=bool), np.zeros(n_cats, dtype=np.float64), "empty"

        # Pre-extract padded trajectories (N, T_max)
        valid_entry = np.zeros(n_cats, dtype=bool)
        is_long_arr = np.ones(n_cats, dtype=bool)
        scores_arr = np.zeros(n_cats, dtype=np.float64)
        entry_arr = np.ones(n_cats, dtype=np.float64)
        seq_lens = np.zeros(n_cats, dtype=np.int64)
        parsed_seqs: List[Tuple[List[float], List[float]]] = []
        t_max = 0

        for idx, cat in enumerate(cats):
            sc = float(cat.get("effective_score", cat.get("score", 0.0)) or 0.0)
            dr = float(cat.get("direction", 1.0) or 0.0)
            scores_arr[idx] = sc
            dir_ok = (dr != 0.0) if allow_short else (dr > 0.0)
            raw_fbars = cat.get("_forward_bars") or []
            if not dir_ok or not raw_fbars:
                parsed_seqs.append(([], []))
                continue
            try:
                entry_dt = _parse_iso_utc(_resolve_catalyst_usable_at(cat))
            except Exception:
                parsed_seqs.append(([], []))
                continue
            # R3: enforce strictly causal bar alignment (>= usable_at) even for caller-attached _forward_bars
            ps: List[float] = []
            hrs: List[float] = []
            for b in raw_fbars:
                cp = float(b.get("close") or 0.0)
                try:
                    bdt = _parse_iso_utc(b["as_of"])
                except Exception:
                    continue
                if bdt < entry_dt:
                    continue
                eh = (bdt - entry_dt).total_seconds() / 3600.0
                ps.append(cp)
                hrs.append(eh)
            if not ps or ps[0] <= 0.0:
                parsed_seqs.append(([], []))
                continue
            is_l = dr > 0.0
            ep = round(ps[0] * (1.0 + slippage_pct), 4) if is_l else round(ps[0] * (1.0 - slippage_pct), 4)
            if ep <= 0.0:
                parsed_seqs.append(([], []))
                continue
            valid_entry[idx] = True
            is_long_arr[idx] = is_l
            entry_arr[idx] = ep
            seq_lens[idx] = len(ps)
            if len(ps) > t_max:
                t_max = len(ps)
            parsed_seqs.append((ps, hrs))

        if t_max == 0 or not np.any(valid_entry):
            return np.zeros((g_cnt, n_cats), dtype=np.float64), valid_entry, scores_arr, "numpy_cpu"

        prices_np = np.ones((n_cats, t_max), dtype=np.float64)
        hours_np = np.zeros((n_cats, t_max), dtype=np.float64)
        valid_bar_np = np.zeros((n_cats, t_max), dtype=bool)
        for idx, (ps, hrs) in enumerate(parsed_seqs):
            ln = len(ps)
            if ln > 0:
                prices_np[idx, :ln] = ps
                hours_np[idx, :ln] = hrs
                valid_bar_np[idx, :ln] = True
        last_idx_np = np.maximum(seq_lens - 1, 0)

        tp_vec = np.asarray([p[0] for p in param_tuples], dtype=np.float64)[:, None]
        dip_vec = np.asarray([p[1] for p in param_tuples], dtype=np.float64)[:, None]
        sl_vec = np.asarray([p[2] for p in param_tuples], dtype=np.float64)[:, None]
        hwm_vec = np.asarray([p[3] for p in param_tuples], dtype=np.float64)[:, None]

        # Attempt PyTorch CUDA acceleration when explicitly requested & CUDA is available
        use_cuda_torch = False
        torch_mod = None
        if str(device).lower().startswith("cuda"):
            try:
                import torch as _torch
                if isinstance(getattr(_torch, "__version__", None), str) and _torch.cuda.is_available():
                    torch_mod = _torch
                    use_cuda_torch = True
            except Exception:
                use_cuda_torch = False

        if use_cuda_torch and torch_mod is not None:
            dev = torch_mod.device("cuda")
            with torch_mod.inference_mode():
                prices_t = torch_mod.as_tensor(prices_np, dtype=torch_mod.float64, device=dev)
                hours_t = torch_mod.as_tensor(hours_np, dtype=torch_mod.float64, device=dev)
                valid_bar_t = torch_mod.as_tensor(valid_bar_np, dtype=torch_mod.bool, device=dev)
                is_long_t = torch_mod.as_tensor(is_long_arr, dtype=torch_mod.bool, device=dev)[None, :]
                entry_t = torch_mod.as_tensor(entry_arr, dtype=torch_mod.float64, device=dev)[None, :]
                last_idx_t = torch_mod.as_tensor(last_idx_np, dtype=torch_mod.int64, device=dev)[None, :]
                tp_t = torch_mod.as_tensor(tp_vec, dtype=torch_mod.float64, device=dev)
                dip_t = torch_mod.as_tensor(dip_vec, dtype=torch_mod.float64, device=dev)
                sl_t = torch_mod.as_tensor(sl_vec, dtype=torch_mod.float64, device=dev)
                hwm_t = torch_mod.as_tensor(hwm_vec, dtype=torch_mod.float64, device=dev)

                active_t = torch_mod.as_tensor(valid_entry, dtype=torch_mod.bool, device=dev)[None, :].expand(g_cnt, n_cats).clone()
                peak_t = entry_t.expand(g_cnt, n_cats).clone()
                out_ret_t = torch_mod.zeros((g_cnt, n_cats), dtype=torch_mod.float64, device=dev)

                for t in range(t_max):
                    if not bool(active_t.any().item()):
                        break
                    cp_t = prices_t[:, t][None, :]
                    eh_t = hours_t[:, t][None, :]
                    vb_t = valid_bar_t[:, t][None, :]
                    step_act = active_t & vb_t

                    peak_long = torch_mod.maximum(peak_t, cp_t)
                    peak_short = torch_mod.minimum(peak_t, cp_t)
                    peak_t = torch_mod.where(step_act, torch_mod.where(is_long_t, peak_long, peak_short), peak_t)

                    ret_t = torch_mod.where(
                        is_long_t,
                        ((cp_t - entry_t) / entry_t) * 100.0,
                        ((entry_t - cp_t) / entry_t) * 100.0,
                    )
                    peak_gain_t = torch_mod.where(
                        is_long_t,
                        ((peak_t - entry_t) / entry_t) * 100.0,
                        ((entry_t - peak_t) / entry_t) * 100.0,
                    )
                    dip_from_pk_t = torch_mod.where(
                        is_long_t,
                        ((peak_t - cp_t) / torch_mod.clamp(peak_t, min=1e-9)) * 100.0,
                        ((cp_t - peak_t) / entry_t) * 100.0,
                    )
                    use_clamp_t = eh_t >= 20.0

                    hit_tp = step_act & (ret_t >= tp_t)
                    hit_dip = step_act & (~hit_tp) & (peak_gain_t >= hwm_t) & (dip_from_pk_t >= dip_t)
                    hit_sl = step_act & (~hit_tp) & (~hit_dip) & (ret_t <= -sl_t)
                    hit_to = step_act & (~hit_tp) & (~hit_dip) & (~hit_sl) & ((eh_t >= max_holding_hours) | (t == last_idx_t))

                    # Clamped fills
                    tp_fill_l = torch_mod.round(torch_mod.minimum(cp_t, entry_t * (1.0 + tp_t / 100.0)) * (1.0 - slippage_pct) * 10000.0) / 10000.0
                    tp_fill_s = torch_mod.round(torch_mod.maximum(cp_t, entry_t * (1.0 - tp_t / 100.0)) * (1.0 + slippage_pct) * 10000.0) / 10000.0
                    tp_fill = torch_mod.where(use_clamp_t, torch_mod.where(is_long_t, tp_fill_l, tp_fill_s), cp_t)
                    tp_ret = torch_mod.where(is_long_t, ((tp_fill - entry_t) / entry_t) * 100.0, ((entry_t - tp_fill) / entry_t) * 100.0)

                    cpk_l = torch_mod.minimum(peak_t, entry_t * (1.0 + tp_t / 100.0))
                    dip_fill_l = torch_mod.round(torch_mod.maximum(cp_t, cpk_l * (1.0 - dip_t / 100.0)) * (1.0 - slippage_pct) * 10000.0) / 10000.0
                    ctr_s = torch_mod.maximum(peak_t, entry_t * (1.0 - tp_t / 100.0))
                    dip_fill_s = torch_mod.round(torch_mod.minimum(cp_t, ctr_s + entry_t * (dip_t / 100.0)) * (1.0 + slippage_pct) * 10000.0) / 10000.0
                    dip_fill = torch_mod.where(use_clamp_t, torch_mod.where(is_long_t, dip_fill_l, dip_fill_s), cp_t)
                    dip_ret = torch_mod.where(is_long_t, ((dip_fill - entry_t) / entry_t) * 100.0, ((entry_t - dip_fill) / entry_t) * 100.0)

                    sl_px_l = entry_t * (1.0 - sl_t / 100.0)
                    sl_fill_l = torch_mod.round((0.70 * torch_mod.maximum(cp_t, sl_px_l) + 0.30 * cp_t) * (1.0 - slippage_pct) * 10000.0) / 10000.0
                    sl_px_s = entry_t * (1.0 + sl_t / 100.0)
                    sl_fill_s = torch_mod.round((0.70 * torch_mod.minimum(cp_t, sl_px_s) + 0.30 * cp_t) * (1.0 + slippage_pct) * 10000.0) / 10000.0
                    sl_fill = torch_mod.where(use_clamp_t, torch_mod.where(is_long_t, sl_fill_l, sl_fill_s), cp_t)
                    sl_ret = torch_mod.where(is_long_t, ((sl_fill - entry_t) / entry_t) * 100.0, ((entry_t - sl_fill) / entry_t) * 100.0)

                    out_ret_t = torch_mod.where(hit_tp, tp_ret, out_ret_t)
                    out_ret_t = torch_mod.where(hit_dip, dip_ret, out_ret_t)
                    out_ret_t = torch_mod.where(hit_sl, sl_ret, out_ret_t)
                    out_ret_t = torch_mod.where(hit_to, ret_t, out_ret_t)
                    active_t = active_t & (~(hit_tp | hit_dip | hit_sl | hit_to))

                out_np = np.round(out_ret_t.detach().cpu().numpy(), 4)
            return out_np, valid_entry, scores_arr, "torch_cuda"

        # Vectorized NumPy float64 fallback on CPU
        is_long_m = is_long_arr[None, :]
        entry_m = entry_arr[None, :]
        last_idx_m = last_idx_np[None, :]
        active_m = np.broadcast_to(valid_entry[None, :], (g_cnt, n_cats)).copy()
        peak_m = np.broadcast_to(entry_m, (g_cnt, n_cats)).copy()
        out_ret = np.zeros((g_cnt, n_cats), dtype=np.float64)

        for t in range(t_max):
            if not np.any(active_m):
                break
            cp_m = prices_np[:, t][None, :]
            eh_m = hours_np[:, t][None, :]
            vb_m = valid_bar_np[:, t][None, :]
            step_act = active_m & vb_m

            peak_upd = np.where(is_long_m, np.maximum(peak_m, cp_m), np.minimum(peak_m, cp_m))
            peak_m = np.where(step_act, peak_upd, peak_m)

            ret_m = np.where(
                is_long_m,
                ((cp_m - entry_m) / entry_m) * 100.0,
                ((entry_m - cp_m) / entry_m) * 100.0,
            )
            peak_gain_m = np.where(
                is_long_m,
                ((peak_m - entry_m) / entry_m) * 100.0,
                ((entry_m - peak_m) / entry_m) * 100.0,
            )
            dip_from_pk_m = np.where(
                is_long_m,
                ((peak_m - cp_m) / np.maximum(peak_m, 1e-9)) * 100.0,
                ((cp_m - peak_m) / entry_m) * 100.0,
            )
            use_clamp_m = eh_m >= 20.0

            hit_tp = step_act & (ret_m >= tp_vec)
            hit_dip = step_act & (~hit_tp) & (peak_gain_m >= hwm_vec) & (dip_from_pk_m >= dip_vec)
            hit_sl = step_act & (~hit_tp) & (~hit_dip) & (ret_m <= -sl_vec)
            hit_to = step_act & (~hit_tp) & (~hit_dip) & (~hit_sl) & ((eh_m >= max_holding_hours) | (t == last_idx_m))

            if np.any(hit_tp):
                tp_fill_l = np.round(np.minimum(cp_m, entry_m * (1.0 + tp_vec / 100.0)) * (1.0 - slippage_pct), 4)
                tp_fill_s = np.round(np.maximum(cp_m, entry_m * (1.0 - tp_vec / 100.0)) * (1.0 + slippage_pct), 4)
                tp_fill = np.where(use_clamp_m, np.where(is_long_m, tp_fill_l, tp_fill_s), cp_m)
                tp_ret = np.where(is_long_m, ((tp_fill - entry_m) / entry_m) * 100.0, ((entry_m - tp_fill) / entry_m) * 100.0)
                out_ret = np.where(hit_tp, tp_ret, out_ret)
            if np.any(hit_dip):
                cpk_l = np.minimum(peak_m, entry_m * (1.0 + tp_vec / 100.0))
                dip_fill_l = np.round(np.maximum(cp_m, cpk_l * (1.0 - dip_vec / 100.0)) * (1.0 - slippage_pct), 4)
                ctr_s = np.maximum(peak_m, entry_m * (1.0 - tp_vec / 100.0))
                dip_fill_s = np.round(np.minimum(cp_m, ctr_s + entry_m * (dip_vec / 100.0)) * (1.0 + slippage_pct), 4)
                dip_fill = np.where(use_clamp_m, np.where(is_long_m, dip_fill_l, dip_fill_s), cp_m)
                dip_ret = np.where(is_long_m, ((dip_fill - entry_m) / entry_m) * 100.0, ((entry_m - dip_fill) / entry_m) * 100.0)
                out_ret = np.where(hit_dip, dip_ret, out_ret)
            if np.any(hit_sl):
                sl_px_l = entry_m * (1.0 - sl_vec / 100.0)
                sl_fill_l = np.round((0.70 * np.maximum(cp_m, sl_px_l) + 0.30 * cp_m) * (1.0 - slippage_pct), 4)
                sl_px_s = entry_m * (1.0 + sl_vec / 100.0)
                sl_fill_s = np.round((0.70 * np.minimum(cp_m, sl_px_s) + 0.30 * cp_m) * (1.0 + slippage_pct), 4)
                sl_fill = np.where(use_clamp_m, np.where(is_long_m, sl_fill_l, sl_fill_s), cp_m)
                sl_ret = np.where(is_long_m, ((sl_fill - entry_m) / entry_m) * 100.0, ((entry_m - sl_fill) / entry_m) * 100.0)
                out_ret = np.where(hit_sl, sl_ret, out_ret)
            if np.any(hit_to):
                out_ret = np.where(hit_to, ret_m, out_ret)

            active_m = active_m & (~(hit_tp | hit_dip | hit_sl | hit_to))

        return np.round(out_ret, 4), valid_entry, scores_arr, "numpy_cpu"

    def run_grid_search(
        self,
        strategy_name: str = DEFAULT_STRATEGY_EQUITIES,
        param_grid: Optional[Dict[str, List[float]]] = None,
        catalysts: Optional[List[Dict[str, Any]]] = None,
        market_regime: Optional[str] = None,
        direction_mode: Optional[str] = None,
        allow_short: Optional[bool] = None,
        device: str = "cpu",
    ) -> Tuple[RegressionParameters, List[Dict[str, Any]]]:
        """
        Executes multidimensional grid sweep across parameter combinations,
        evaluates metrics using percentage-return profit factor and chronological
        70/30 walk-forward validation, and selects Pareto-optimal calibration.
        For options strategies (`level2_options_momentum`), automatically performs
        regime-directional evaluation (CALL in bull / PUT in bear / BOTH in neutral)
        over the expanded ABTP faster-harvest TP/dip/SL grid on GPU/CPU.
        """
        strat_lower = str(strategy_name).lower()
        is_options_strategy = (strategy_name == DEFAULT_STRATEGY_OPTIONS or "option" in strat_lower)
        is_jav_strategy = (strategy_name == DEFAULT_STRATEGY_JAV or "jav" in strat_lower)

        if param_grid is not None:
            grid = param_grid
        elif is_options_strategy:
            # Expanded ABTP faster-harvest grid within institutional clamp corridor
            # (rapid_tp_pct >= 15.0, post_spike_dip_exit_pct >= 5.0, stop_loss_pct >= 10.0)
            grid = {
                "rapid_tp_pct": [15.0, 18.0, 22.0, 28.0, 35.0],
                "post_spike_dip_exit_pct": [5.0, 6.5, 8.0, 10.0],
                "stop_loss_pct": [15.0, 20.0, 25.0, 30.0],
                "min_catalyst_score": [0.65, 0.70, 0.75],
            }
        elif is_jav_strategy:
            grid = {
                "rapid_tp_pct": [2.5, 3.0, 3.5],
                "post_spike_dip_exit_pct": [1.5, 1.8, 2.0],
                "stop_loss_pct": [1.8, 2.0, 2.2, 2.5],
                "min_catalyst_score": [0.65, 0.70],
            }
        else:
            # Expanded ABTP intraday-to-swing equities grid within [2.0, 20.0] / [0.5, 6.0]
            grid = {
                "rapid_tp_pct": [2.5, 3.5, 4.5, 5.2, 6.0, 7.0],
                "post_spike_dip_exit_pct": [1.0, 1.5, 2.0, 2.5],
                "stop_loss_pct": [2.0, 2.5, 3.0, 4.0],
                "min_catalyst_score": [0.65, 0.70, 0.75],
            }

        tp_vals = grid.get("rapid_tp_pct") or [5.2]
        dip_vals = grid.get("post_spike_dip_exit_pct") or [2.0]
        sl_vals = grid.get("stop_loss_pct") or [6.0]
        score_vals = grid.get("min_catalyst_score") or [0.65]

        active_regime = str(market_regime or self.detect_market_regime() or "NEUTRAL_ROTATION").strip().upper()

        # Resolve regime-aware direction mode
        if direction_mode is not None:
            eff_direction_mode = str(direction_mode).strip().lower()
        elif is_options_strategy:
            if active_regime.startswith("BEAR"):
                eff_direction_mode = "short"
            elif active_regime.startswith("BULL"):
                eff_direction_mode = "long"
            else:
                eff_direction_mode = "both"
        else:
            eff_direction_mode = "long"

        if catalysts is not None:
            cats = list(catalysts)
            if allow_short is None:
                eff_allow_short = bool(is_options_strategy or eff_direction_mode != "long")
            else:
                eff_allow_short = bool(allow_short)
            if is_options_strategy and eff_direction_mode == "short" and any(float(c.get("direction") or 0.0) < 0.0 for c in cats):
                neg_only = [c for c in cats if float(c.get("direction") or 0.0) < 0.0]
                if len(neg_only) >= 10:
                    cats = neg_only
            elif is_options_strategy and eff_direction_mode == "long" and any(float(c.get("direction") or 0.0) > 0.0 for c in cats):
                pos_only = [c for c in cats if float(c.get("direction") or 0.0) > 0.0]
                if len(pos_only) >= 10:
                    cats = pos_only
        else:
            cats = self.load_catalysts(min_score=min(score_vals), limit=250, direction_mode=eff_direction_mode)
            if is_options_strategy and eff_direction_mode in ("short", "long") and len(cats) < 15:
                # Fallback to bidirectional pool if single-side history is sparse
                both_cats = self.load_catalysts(min_score=min(score_vals), limit=250, direction_mode="both")
                if len(both_cats) > len(cats):
                    cats = both_cats
                    eff_direction_mode = "both"
            eff_allow_short = bool(allow_short) if allow_short is not None else (eff_direction_mode != "long")

        # R3: Resolve causal `usable_at`, deduplicate (symbol, article_id) so each article gets 1 vote,
        # and preload strictly causal forward bars (>= usable_at).
        cats = deduplicate_catalysts_by_article([dict(c) for c in cats])
        self._preload_forward_bars_batch(cats)
        for cat in cats:
            u_ts = _resolve_catalyst_usable_at(cat)
            cat["usable_at"] = u_ts
            if "_forward_bars" not in cat and cat.get("symbol") and u_ts:
                cat["_forward_bars"] = self.get_aligned_forward_bars(cat["symbol"], u_ts)

        # R3 & R7: Order strictly chronologically by causal `usable_at`.
        def _cat_chrono_key(c: Dict[str, Any]) -> Tuple[float, str, str]:
            try:
                ep = _parse_iso_utc(c.get("usable_at") or c.get("observed_at")).timestamp()
            except Exception:
                ep = 0.0
            return (ep, str(c.get("symbol") or ""), str(c.get("id") or ""))

        ordered_cats = sorted(cats, key=_cat_chrono_key)

        # R7: Strict 3-way chronological split when sufficient history exists (>= 20 catalysts):
        #   - Inner tuning pool: [0 : outer_split_idx] (70% -> split into inner_train + inner_val)
        #   - UNTOUCHED outer chronological OOS block: [outer_split_idx :] (final 30%)
        # Parameter selection NEVER reads or touches the outer 30% OOS block!
        use_walk_forward = (len(ordered_cats) >= 20)
        if use_walk_forward:
            outer_split_idx = max(1, int(len(ordered_cats) * 0.70))
            inner_cats = ordered_cats[:outer_split_idx]
            outer_oos_cats = ordered_cats[outer_split_idx:]
            inner_train_end = max(1, int(len(inner_cats) * 0.70))
        else:
            outer_split_idx = len(ordered_cats)
            inner_cats = ordered_cats
            outer_oos_cats = []
            inner_train_end = len(inner_cats)

        is_options_grid = param_grid is None and is_options_strategy
        all_evaluations: List[Dict[str, Any]] = []
        best_viable_candidate: Optional[Dict[str, Any]] = None
        best_viable_score = -1e9
        best_fallback_candidate: Optional[Dict[str, Any]] = None
        best_fallback_score = -1e9
        best_viable_meta: Optional[Tuple[int, float, List[float]]] = None
        best_fallback_meta: Optional[Tuple[int, float, List[float]]] = None

        # Build (tp, dip, sl) parameter triples & scaled simulation thresholds
        grid_triples: List[Tuple[float, float, float]] = []
        sim_param_tuples: List[Tuple[float, float, float, float]] = []
        for tp in tp_vals:
            for dip in dip_vals:
                for sl in sl_vals:
                    sim_tp = (tp / 6.5) if is_options_grid else tp
                    sim_dip = (dip / 6.0) if is_options_grid else dip
                    sim_sl = (sl / 5.0) if is_options_grid else sl
                    if is_options_grid:
                        sim_hwm = min(2.0, max(0.8, sim_tp * 0.45))
                    elif param_grid is None and not is_jav_strategy:
                        sim_hwm = min(2.0, max(0.8, sim_tp * 0.45))
                    else:
                        sim_hwm = 2.0
                    grid_triples.append((float(tp), float(dip), float(sl)))
                    sim_param_tuples.append((float(sim_tp), float(sim_dip), float(sim_sl), float(sim_hwm)))

        # R7: Vectorized GPU/CPU parameter search runs EXCLUSIVELY on inner_cats (NEVER outer_oos_cats!)
        ret_mat, valid_entry, scores_arr, compute_backend = self._simulate_abtp_grid_tensor(
            inner_cats,
            sim_param_tuples,
            allow_short=eff_allow_short,
            device=device,
        )

        for g_idx, (tp, dip, sl) in enumerate(grid_triples):
            row_rets = ret_mat[g_idx] if len(inner_cats) > 0 else []
            for score_cut in score_vals:
                sc_f = float(score_cut)
                inner_train_rets: List[float] = []
                inner_val_rets: List[float] = []
                for c_idx in range(len(inner_cats)):
                    if valid_entry[c_idx] and scores_arr[c_idx] >= sc_f:
                        rv = float(row_rets[c_idx])
                        if c_idx < inner_train_end:
                            inner_train_rets.append(rv)
                        else:
                            inner_val_rets.append(rv)

                train_metrics = self._metrics_from_return_pcts(inner_train_rets)
                val_metrics = (
                    self._metrics_from_return_pcts(inner_val_rets)
                    if (use_walk_forward and inner_train_end < len(inner_cats))
                    else {}
                )
                inner_all_rets = inner_train_rets + inner_val_rets
                inner_metrics = self._metrics_from_return_pcts(inner_all_rets)

                val_wr = val_metrics.get("win_rate") if val_metrics else None
                val_pf = val_metrics.get("profit_factor") if val_metrics else None
                val_cnt = int(val_metrics.get("sample_count", 0)) if val_metrics else 0

                eval_record = {
                    "rapid_tp_pct": tp,
                    "post_spike_dip_exit_pct": dip,
                    "stop_loss_pct": sl,
                    "min_catalyst_score": sc_f,
                    "train_win_rate": train_metrics["win_rate"],
                    "train_profit_factor": train_metrics["profit_factor"],
                    "inner_val_win_rate": val_wr,
                    "inner_val_profit_factor": val_pf,
                    "inner_val_sample_count": val_cnt,
                    **inner_metrics,
                }
                all_evaluations.append(eval_record)

                # R7: Selection objective uses ONLY inner_train + inner_val (ZERO leakage from outer 30% OOS!)
                if train_metrics["sample_count"] >= 1:
                    in_sample_comp = (
                        train_metrics["sharpe_ratio"]
                        + (train_metrics["win_rate"] * 2.0)
                        + (min(train_metrics["profit_factor"], 10.0) * 0.5)
                        - (train_metrics["max_drawdown"] * 0.02)
                    )
                    if use_walk_forward and val_cnt >= 2:
                        val_comp = (
                            val_metrics["sharpe_ratio"]
                            + (val_metrics["win_rate"] * 2.0)
                            + (min(val_metrics["profit_factor"], 10.0) * 0.5)
                            - (val_metrics["max_drawdown"] * 0.02)
                        )
                        composite = (0.65 * in_sample_comp) + (0.35 * val_comp)
                    else:
                        composite = in_sample_comp

                    is_viable = (
                        inner_metrics["sharpe_ratio"] > 0.0
                        and inner_metrics["profit_factor"] >= 1.0
                        and (not use_walk_forward or val_cnt < 2 or (val_pf is not None and val_pf >= 1.0))
                    )
                    if is_viable:
                        if composite > best_viable_score:
                            best_viable_score = composite
                            best_viable_candidate = eval_record
                            best_viable_meta = (g_idx, sc_f, list(inner_all_rets))
                    if composite > best_fallback_score:
                        best_fallback_score = composite
                        best_fallback_candidate = eval_record
                        best_fallback_meta = (g_idx, sc_f, list(inner_all_rets))

        if best_viable_candidate is not None:
            best_candidate = dict(best_viable_candidate)
            best_sel_meta = best_viable_meta
        elif best_fallback_candidate is not None:
            best_candidate = dict(best_fallback_candidate)
            best_sel_meta = best_fallback_meta
        else:
            best_candidate = {
                "rapid_tp_pct": tp_vals[0],
                "post_spike_dip_exit_pct": dip_vals[0],
                "stop_loss_pct": sl_vals[0],
                "min_catalyst_score": score_vals[0],
                "win_rate": 0.50,
                "profit_factor": 1.50,
                "sharpe_ratio": 1.00,
                "sample_count": 0,
                "max_drawdown": 0.0,
            }
            best_sel_meta = None

        # R7: Evaluate the SINGLE frozen winning configuration ONCE on the UNTOUCHED outer 30% OOS block!
        outer_oos_available = False
        oos_win_rate: Optional[float] = None
        oos_profit_factor: Optional[float] = None
        oos_sharpe_ratio: Optional[float] = None
        oos_per_trade_sharpe: Optional[float] = None
        oos_sample_count = 0
        oos_rets: List[float] = []
        oos_metrics_final: Dict[str, Any] = {}
        final_metrics: Dict[str, Any] = dict(best_candidate)

        if use_walk_forward and outer_oos_cats and best_sel_meta is not None:
            win_g_idx, win_sc_f, best_inner_rets = best_sel_meta
            oos_mat, oos_valid, oos_scores, _ = self._simulate_abtp_grid_tensor(
                outer_oos_cats,
                [sim_param_tuples[win_g_idx]],
                allow_short=eff_allow_short,
                device=device,
            )
            oos_row = oos_mat[0] if len(outer_oos_cats) > 0 else []
            for o_idx in range(len(outer_oos_cats)):
                if oos_valid[o_idx] and oos_scores[o_idx] >= win_sc_f:
                    oos_rets.append(float(oos_row[o_idx]))
            oos_metrics_final = self._metrics_from_return_pcts(oos_rets)
            oos_sample_count = int(oos_metrics_final.get("sample_count", 0))
            if oos_sample_count >= 1:
                oos_win_rate = float(oos_metrics_final["win_rate"])
                oos_profit_factor = float(oos_metrics_final["profit_factor"])
                oos_sharpe_ratio = float(oos_metrics_final["sharpe_ratio"])
                oos_per_trade_sharpe = float(oos_metrics_final["per_trade_sharpe"])
            outer_oos_available = (oos_sample_count >= 3)
            combined_rets = list(best_inner_rets) + list(oos_rets)
            if combined_rets:
                final_metrics = self._metrics_from_return_pcts(combined_rets)

        now_str = datetime.now(timezone.utc).isoformat()
        raw_eval_count = max(1, len(all_evaluations))
        unique_outcome_profiles = {
            (
                int(ev.get("sample_count", 0) or 0),
                round(float(ev.get("win_rate", 0.0) or 0.0), 4),
                round(float(ev.get("profit_factor", 0.0) or 0.0), 4),
                round(float(ev.get("sharpe_ratio", 0.0) or 0.0), 4),
            )
            for ev in all_evaluations
        }
        n_trials_eff = max(1, len(unique_outcome_profiles))
        cand_skew = float(final_metrics.get("skewness", 0.0) or 0.0)
        cand_ekurt = float(final_metrics.get("excess_kurtosis", 0.0) or 0.0)
        cand_pt_sr = float(
            final_metrics["per_trade_sharpe"]
            if final_metrics.get("per_trade_sharpe") is not None
            else (float(final_metrics.get("sharpe_ratio", 0.0) or 0.0) / 2.5)
        )
        cand_dsr = compute_deflated_sharpe_ratio(
            sharpe_est=cand_pt_sr,
            n_obs=int(final_metrics.get("sample_count", 0) or 0),
            n_trials=n_trials_eff,
            skewness=cand_skew,
            excess_kurtosis=cand_ekurt,
        )
        oos_dsr = (
            compute_deflated_sharpe_ratio(
                sharpe_est=float(oos_per_trade_sharpe or 0.0),
                n_obs=oos_sample_count,
                n_trials=n_trials_eff,
                skewness=float(oos_metrics_final.get("skewness", 0.0) or 0.0),
                excess_kurtosis=float(oos_metrics_final.get("excess_kurtosis", 0.0) or 0.0),
            )
            if oos_sample_count >= 2
            else 0.0
        )
        winning_params = RegressionParameters(
            strategy_name=strategy_name,
            calibrated_at=now_str,
            min_catalyst_score=best_candidate["min_catalyst_score"],
            rapid_tp_pct=best_candidate["rapid_tp_pct"],
            post_spike_dip_exit_pct=best_candidate["post_spike_dip_exit_pct"],
            stop_loss_pct=best_candidate["stop_loss_pct"],
            win_rate=float(final_metrics.get("win_rate", best_candidate["win_rate"])),
            profit_factor=float(final_metrics.get("profit_factor", best_candidate["profit_factor"])),
            sharpe_ratio=float(final_metrics.get("sharpe_ratio", best_candidate["sharpe_ratio"])),
            sample_count=int(final_metrics.get("sample_count", best_candidate["sample_count"])),
            metadata_json=json.dumps({
                "evaluations_count": raw_eval_count,
                "effective_trials_count": n_trials_eff,
                "max_drawdown": final_metrics.get("max_drawdown", best_candidate.get("max_drawdown", 0.0)),
                "avg_return": final_metrics.get("avg_return", best_candidate.get("avg_return", 0.0)),
                "per_trade_sharpe": round(cand_pt_sr, 6),
                "return_skewness": cand_skew,
                "return_excess_kurtosis": cand_ekurt,
                "deflated_sharpe_ratio": cand_dsr,
                "inner_sample_count": int(best_candidate.get("sample_count", 0)),
                "inner_win_rate": best_candidate.get("win_rate"),
                "inner_profit_factor": best_candidate.get("profit_factor"),
                "inner_val_win_rate": best_candidate.get("inner_val_win_rate"),
                "inner_val_profit_factor": best_candidate.get("inner_val_profit_factor"),
                "inner_val_sample_count": int(best_candidate.get("inner_val_sample_count", 0) or 0),
                "oos_win_rate": oos_win_rate,
                "oos_profit_factor": oos_profit_factor,
                "oos_sharpe_ratio": oos_sharpe_ratio,
                "oos_dsr": oos_dsr,
                "oos_sample_count": oos_sample_count,
                "outer_oos_available": bool(outer_oos_available),
                "outer_oos_untouched": bool(use_walk_forward),
                "walk_forward_enabled": use_walk_forward,
                "market_regime": active_regime,
                "direction_mode": eff_direction_mode,
                "abtp_grid": bool(param_grid is None),
                "compute_backend": compute_backend,
            }),
        )

        return winning_params, all_evaluations

    def persist_calibrated_parameters(
        self,
        params_or_strategy: Union[RegressionParameters, Dict[str, Any], str] = DEFAULT_STRATEGY_EQUITIES,
        **kwargs: Any,
    ) -> int:
        """Writes calibrated parameters to trading_memory.db and mirrors to control.db state."""
        kwargs.setdefault("db_path", self.tm_db)
        kwargs.setdefault("control_db_path", self.ctrl_db)
        kwargs.setdefault("sync_control_state", bool(self.ctrl_db is not None))
        return persist_calibrated_parameters(params_or_strategy, **kwargs)

    def get_telemetry_payload(self, strategy_name: str = DEFAULT_STRATEGY_EQUITIES) -> Dict[str, Any]:
        """Exposes formatted telemetry payload for /widget/historical-regression."""
        params = load_calibrated_regression_parameters(self.tm_db, strategy_name, control_db_path=self.ctrl_db)
        return {
            "status": "calibrated" if params.get("sample_count", 0) > 0 else "standby",
            "strategy_name": strategy_name,
            "calibrated_at": params.get("calibrated_at"),
            "rapid_tp_pct": params.get("rapid_tp_pct"),
            "post_spike_dip_exit_pct": params.get("post_spike_dip_exit_pct"),
            "stop_loss_pct": params.get("stop_loss_pct"),
            "min_catalyst_score": params.get("min_catalyst_score"),
            "win_rate": params.get("win_rate"),
            "profit_factor": params.get("profit_factor"),
            "sharpe_ratio": params.get("sharpe_ratio"),
            "sample_count": params.get("sample_count"),
            "metadata": json.loads(params.get("metadata_json") or "{}"),
        }

    def render_widget_html(self, strategy_name: str = DEFAULT_STRATEGY_EQUITIES) -> str:
        """Renders responsive HTML card for Glance dashboard."""
        data = self.get_telemetry_payload(strategy_name)
        status = data["status"]
        if status != "calibrated":
            return (
                '<div class="card p-3">'
                '  <h4 class="text-sm font-semibold text-gray-400">Weekend Historical Regression</h4>'
                '  <p class="text-xs text-yellow-500 mt-2">Standby — Engine awaiting next weekend/after-hours calibration run.</p>'
                '</div>'
            )

        cal_time = html.escape(str(data["calibrated_at"])[:19].replace("T", " "))
        tp = f"{data['rapid_tp_pct']:.1f}%"
        dip = f"{data['post_spike_dip_exit_pct']:.1f}%"
        sl = f"{data['stop_loss_pct']:.1f}%"
        wr = f"{data['win_rate'] * 100.0:.1f}%"
        pf = f"{data['profit_factor']:.2f}"
        sharpe = f"{data['sharpe_ratio']:.2f}"
        samples = str(data["sample_count"])

        return f"""
        <div class="card p-3">
          <div class="flex justify-between items-center mb-2">
            <h4 class="text-sm font-semibold text-white">Historical Regression & News-Dip Calibration</h4>
            <span class="text-xs text-emerald-400 font-mono">ACTIVE</span>
          </div>
          <div class="text-xs text-gray-400 mb-3">Calibrated: {cal_time} UTC | Evaluated {samples} Catalyst Events</div>
          <div class="grid grid-cols-3 gap-2 text-center text-xs">
            <div class="bg-gray-800 p-2 rounded">
              <div class="text-gray-400">Rapid Take-Profit</div>
              <div class="text-emerald-400 font-bold text-sm">+{tp}</div>
            </div>
            <div class="bg-gray-800 p-2 rounded">
              <div class="text-gray-400">Post-Spike Dip Exit</div>
              <div class="text-cyan-400 font-bold text-sm">-{dip}</div>
            </div>
            <div class="bg-gray-800 p-2 rounded">
              <div class="text-gray-400">Protective Stop</div>
              <div class="text-rose-400 font-bold text-sm">-{sl}</div>
            </div>
          </div>
          <div class="grid grid-cols-3 gap-2 text-center text-xs mt-2">
            <div class="bg-gray-800 p-2 rounded">
              <div class="text-gray-400">Win Rate</div>
              <div class="text-white font-semibold">{wr}</div>
            </div>
            <div class="bg-gray-800 p-2 rounded">
              <div class="text-gray-400">Profit Factor</div>
              <div class="text-white font-semibold">{pf}</div>
            </div>
            <div class="bg-gray-800 p-2 rounded">
              <div class="text-gray-400">Sharpe Ratio</div>
              <div class="text-white font-semibold">{sharpe}</div>
            </div>
          </div>
        </div>
        """

    def run_regression_cycle(
        self,
        strategy_name: str = DEFAULT_STRATEGY_EQUITIES,
        param_grid: Optional[Dict[str, List[float]]] = None,
        market_regime: Optional[str] = None,
        direction_mode: Optional[str] = None,
        device: str = "cpu",
        quiet_routine_skip: bool = False,
        min_dsr: float = 0.70,
        enforce_gates: Optional[bool] = None,
    ) -> RegressionParameters:
        """Executes full regression cycle: grid search, Pareto selection, Deflated Sharpe Ratio & OOS incumbent check, persistence, return."""
        incumbent = load_calibrated_regression_parameters(self.tm_db, strategy_name, control_db_path=self.ctrl_db)
        gs_kwargs: Dict[str, Any] = {"strategy_name": strategy_name, "param_grid": param_grid}
        if market_regime is not None:
            gs_kwargs["market_regime"] = market_regime
        if direction_mode is not None:
            gs_kwargs["direction_mode"] = direction_mode
        if device and device != "cpu":
            gs_kwargs["device"] = device
        winning_params, _ = self.run_grid_search(**gs_kwargs)
        meta = json.loads(winning_params.metadata_json or "{}")
        raw_oos_pf = meta.get("oos_profit_factor")
        oos_cnt = int(meta.get("oos_sample_count") or 0)
        walk_forward_enabled = bool(meta.get("walk_forward_enabled", False))
        outer_oos_available = bool(
            meta.get(
                "outer_oos_available",
                walk_forward_enabled and raw_oos_pf is not None and oos_cnt >= 3,
            )
        )
        # R7: NEVER fall back to in-sample overall profit factor when outer OOS split is unavailable (e.g. 15-19 catalysts)!
        missing_outer_oos = (not outer_oos_available) or (raw_oos_pf is None) or (oos_cnt < 3)
        oos_pf = float(raw_oos_pf) if (not missing_outer_oos) else 0.0
        inc_pf = float(incumbent.get("profit_factor", 0.0) or 0.0)
        active_regime = str(meta.get("market_regime") or market_regime or self.detect_market_regime() or "NEUTRAL_ROTATION").upper()
        n_trials_eff = max(1, int(meta.get("effective_trials_count") or meta.get("evaluations_count") or 1))
        pt_sr_fallback = float(
            meta["per_trade_sharpe"]
            if meta.get("per_trade_sharpe") is not None
            else (float(winning_params.sharpe_ratio or 0.0) / 2.5)
        )
        dsr_val = float(
            meta.get(
                "deflated_sharpe_ratio",
                compute_deflated_sharpe_ratio(
                    sharpe_est=pt_sr_fallback,
                    n_obs=int(winning_params.sample_count or 0),
                    n_trials=n_trials_eff,
                    skewness=float(meta.get("return_skewness", 0.0) or 0.0),
                    excess_kurtosis=float(meta.get("return_excess_kurtosis", 0.0) or 0.0),
                ),
            )
        )
        eff_min_dsr = float(min_dsr)
        meta["deflated_sharpe_ratio"] = round(dsr_val, 6)
        meta["min_dsr_threshold"] = round(eff_min_dsr, 4)

        # DS-5 / R7: Guard negative-Sharpe / sub-1.0 outer OOS PF / missing outer OOS split / <15 samples / sub-threshold DSR
        low_dsr = dsr_val < eff_min_dsr
        is_negative_or_unprofitable = (
            float(winning_params.sharpe_ratio or 0.0) <= 0.0
            or float(winning_params.profit_factor or 0.0) < 1.0
            or missing_outer_oos
            or oos_pf < 1.0
        )
        under_sampled = int(winning_params.sample_count or 0) < 15
        is_positive_fit = (not under_sampled) and (not missing_outer_oos) and (not is_negative_or_unprofitable) and (not low_dsr)
        should_enforce = (param_grid is None) if enforce_gates is None else bool(enforce_gates)
        should_sync_live = (
            (not should_enforce)
            or (
                is_positive_fit
                and (
                    bool(incumbent.get("is_default", True))
                    or float(winning_params.profit_factor or 0.0) >= inc_pf * 0.90
                )
            )
        )
        if should_enforce and (is_negative_or_unprofitable or under_sampled or low_dsr or missing_outer_oos):
            meta["rejected_negative_fit"] = True
            meta["rejected_low_dsr"] = bool(low_dsr)
            meta["rejected_no_outer_oos"] = bool(missing_outer_oos)
            meta.setdefault("market_regime", active_regime)
            winning_params.metadata_json = json.dumps(meta)
            has_valid_incumbent = not bool(incumbent.get("is_default", True))
            log_key = (str(strategy_name), active_regime)
            prev_sig = _REJECTION_LOG_STATE.get(log_key)
            cur_sig = f"{active_regime}:{not under_sampled}:{low_dsr}:{missing_outer_oos}"
            log_msg = (
                "Rejecting negative/unprofitable/under-sampled/no-outer-oos/low-DSR regression fit for %s "
                "(regime=%s, dir=%s, sharpe=%.3f, dsr=%.3f<%.2f, pf=%.3f, oos_pf=%.3f, oos_n=%d, n=%d); preserving incumbent thresholds."
            )
            log_args = (
                strategy_name,
                active_regime,
                str(meta.get("direction_mode") or "long"),
                float(winning_params.sharpe_ratio or 0.0),
                dsr_val,
                eff_min_dsr,
                float(winning_params.profit_factor or 0.0),
                oos_pf,
                oos_cnt,
                int(winning_params.sample_count or 0),
            )
            # Suppress routine WARNING spam when keeping a valid incumbent or during OOS-positive regime transitions
            if has_valid_incumbent and (quiet_routine_skip or prev_sig == cur_sig or (not missing_outer_oos and oos_pf >= 1.0)):
                LOG.info(log_msg, *log_args)
            else:
                _REJECTION_LOG_STATE[log_key] = cur_sig
                LOG.warning(log_msg, *log_args)
            return winning_params
        # Clear any prior rejection-suppression entry once a healthy fit succeeds in this regime
        meta["rejected_low_dsr"] = False
        meta["rejected_no_outer_oos"] = False
        winning_params.metadata_json = json.dumps(meta)
        _REJECTION_LOG_STATE.pop((str(strategy_name), active_regime), None)
        self.persist_calibrated_parameters(winning_params, sync_control_state=bool(self.ctrl_db is not None and should_sync_live))
        return winning_params


def _normalize_replay_regime(raw_regime: Any) -> str:
    s = str(raw_regime or "").strip().upper()
    if s.startswith("BULL"):
        return "BULL_EXPANSION"
    if s.startswith("BEAR"):
        return "BEAR_DEFENSIVE"
    return "NEUTRAL_ROTATION"


def _np_norm_cdf(x_arr: Any) -> Any:
    """Fast vectorized Abramowitz-Stegun normal CDF in pure NumPy (max error < 1.5e-7, zero scipy)."""
    import numpy as np
    x = np.asarray(x_arr, dtype=np.float64)
    ax = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf_abs = 1.0 - poly * np.exp(-(ax * ax))
    erf_signed = np.where(x >= 0.0, erf_abs, -erf_abs)
    return 0.5 * (1.0 + erf_signed)


def _bsm_price_np(spot: Any, strike: Any, t_yrs: Any, iv: Any, is_call: Any, r: float = 0.045) -> Any:
    import numpy as np
    s = np.maximum(spot, 1e-4)
    k = np.maximum(strike, 1e-4)
    tau = np.maximum(t_yrs, 1e-6)
    sig = np.clip(iv, 0.08, 4.0)
    sqrt_t = np.sqrt(tau)
    d1 = (np.log(s / k) + (r + 0.5 * sig * sig) * tau) / np.maximum(sig * sqrt_t, 1e-6)
    d2 = d1 - sig * sqrt_t
    disc = np.exp(-r * tau)
    call_px = np.maximum(0.0, s * _np_norm_cdf(d1) - k * disc * _np_norm_cdf(d2))
    put_px = np.maximum(0.0, k * disc * _np_norm_cdf(-d2) - s * _np_norm_cdf(-d1))
    return np.where(is_call, call_px, put_px)


def _replay_bsm_option_trajectories(
    spot_paths: Any,
    strikes: Any,
    ivs: Any,
    dte_paths: Any,
    is_call: Any,
    half_spreads: Any,
    *,
    risk_free_rate: float = 0.045,
    sl_frac: float = 0.25,
    early_be_mfe: float = 0.075,
    early_be_floor: float = 0.005,
    rapid_tp_frac: float = 0.35,
    peak_harvest_mfe: float = 0.18,
    peak_pullback_ratio: float = 0.35,
    device: str = "auto",
) -> Tuple[Any, str]:
    """
    Vectorized GPU (PyTorch CUDA) / CPU (NumPy) full-mechanics option trajectory replay
    enforcing live rules: SL=25%, Early BE Shield (+7.5% MFE -> +0.5% floor),
    Snell-style peak harvest, and half-spread + 1-tick ($0.01) entry/exit friction.
    """
    import numpy as np

    n_trades, n_steps = spot_paths.shape
    if n_trades == 0 or n_steps < 2:
        return np.zeros(n_trades, dtype=np.float64), "empty"

    dev_req = str(device or "auto").strip().lower()
    use_cuda = False
    torch_mod = None
    if dev_req in ("auto", "cuda"):
        try:
            import torch as _t
            if isinstance(getattr(_t, "__version__", None), str) and _t.cuda.is_available():
                torch_mod = _t
                use_cuda = True
        except ImportError:
            use_cuda = False

    if use_cuda and torch_mod is not None:
        torch = torch_mod
        dev = torch.device("cuda")
        sp_t = k_t = iv_t = dt_t = ic_t = hs_t = None
        try:
            with torch.inference_mode():
                sp_t = torch.as_tensor(spot_paths, dtype=torch.float64, device=dev)
                k_t = torch.as_tensor(strikes, dtype=torch.float64, device=dev)[:, None]
                iv_t = torch.as_tensor(ivs, dtype=torch.float64, device=dev)[:, None]
                dt_t = torch.clamp(torch.as_tensor(dte_paths, dtype=torch.float64, device=dev), min=1e-6)
                ic_t = torch.as_tensor(is_call, dtype=torch.bool, device=dev)[:, None]
                hs_t = torch.as_tensor(half_spreads, dtype=torch.float64, device=dev)

                inv_sqrt2 = 1.0 / math.sqrt(2.0)
                sqrt_t = torch.sqrt(dt_t)
                d1 = (torch.log(torch.clamp(sp_t, min=1e-4) / torch.clamp(k_t, min=1e-4)) + (risk_free_rate + 0.5 * iv_t * iv_t) * dt_t) / torch.clamp(iv_t * sqrt_t, min=1e-6)
                d2 = d1 - iv_t * sqrt_t
                nd1 = 0.5 * (1.0 + torch.erf(d1 * inv_sqrt2))
                nd2 = 0.5 * (1.0 + torch.erf(d2 * inv_sqrt2))
                disc = torch.exp(-risk_free_rate * dt_t)
                c_px = torch.clamp(sp_t * nd1 - k_t * disc * nd2, min=0.0)
                p_px = torch.clamp(k_t * disc * (1.0 - nd2) - sp_t * (1.0 - nd1), min=0.0)
                marks = torch.where(ic_t, c_px, p_px)

                entry_px = torch.clamp(marks[:, 0] * (1.0 + hs_t) + 0.01, min=0.05)
                active = torch.ones(n_trades, dtype=torch.bool, device=dev)
                peak_ret = torch.zeros(n_trades, dtype=torch.float64, device=dev)
                out_ret = torch.zeros(n_trades, dtype=torch.float64, device=dev)

                for t in range(1, n_steps):
                    if not bool(active.any().item()):
                        break
                    exit_px = torch.clamp(marks[:, t] * (1.0 - hs_t) - 0.01, min=0.01)
                    ret_t = (exit_px - entry_px) / entry_px
                    peak_ret = torch.where(active, torch.maximum(peak_ret, ret_t), peak_ret)

                    hit_sl = active & (ret_t <= -sl_frac)
                    hit_be = active & (~hit_sl) & (peak_ret >= early_be_mfe) & (ret_t <= early_be_floor)
                    hit_tp = active & (~hit_sl) & (~hit_be) & (
                        (ret_t >= rapid_tp_frac)
                        | ((peak_ret >= peak_harvest_mfe) & ((peak_ret - ret_t) >= peak_pullback_ratio * peak_ret))
                    )
                    hit_end = active & (~hit_sl) & (~hit_be) & (~hit_tp) & (t == (n_steps - 1))

                    out_ret = torch.where(hit_sl, torch.clamp(ret_t, min=-0.30, max=-sl_frac), out_ret)
                    out_ret = torch.where(hit_be, torch.minimum(ret_t, torch.full_like(ret_t, early_be_floor)), out_ret)
                    out_ret = torch.where(hit_tp, ret_t, out_ret)
                    out_ret = torch.where(hit_end, ret_t, out_ret)
                    active = active & (~(hit_sl | hit_be | hit_tp | hit_end))

                res_np = out_ret.detach().cpu().numpy()
            return res_np, "torch_cuda"
        finally:
            del sp_t, k_t, iv_t, dt_t, ic_t, hs_t
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    # Pure-NumPy exact parity path
    marks = _bsm_price_np(
        spot_paths,
        strikes[:, None],
        dte_paths,
        ivs[:, None],
        is_call[:, None],
        r=risk_free_rate,
    )
    entry_px = np.maximum(marks[:, 0] * (1.0 + half_spreads) + 0.01, 0.05)
    active = np.ones(n_trades, dtype=bool)
    peak_ret = np.zeros(n_trades, dtype=np.float64)
    out_ret = np.zeros(n_trades, dtype=np.float64)

    for t in range(1, n_steps):
        if not np.any(active):
            break
        exit_px = np.maximum(marks[:, t] * (1.0 - half_spreads) - 0.01, 0.01)
        ret_t = (exit_px - entry_px) / entry_px
        peak_ret = np.where(active, np.maximum(peak_ret, ret_t), peak_ret)

        hit_sl = active & (ret_t <= -sl_frac)
        hit_be = active & (~hit_sl) & (peak_ret >= early_be_mfe) & (ret_t <= early_be_floor)
        hit_tp = active & (~hit_sl) & (~hit_be) & (
            (ret_t >= rapid_tp_frac)
            | ((peak_ret >= peak_harvest_mfe) & ((peak_ret - ret_t) >= peak_pullback_ratio * peak_ret))
        )
        hit_end = active & (~hit_sl) & (~hit_be) & (~hit_tp) & (t == (n_steps - 1))

        if np.any(hit_sl):
            out_ret = np.where(hit_sl, np.clip(ret_t, -0.30, -sl_frac), out_ret)
        if np.any(hit_be):
            out_ret = np.where(hit_be, np.minimum(ret_t, early_be_floor), out_ret)
        if np.any(hit_tp):
            out_ret = np.where(hit_tp, ret_t, out_ret)
        if np.any(hit_end):
            out_ret = np.where(hit_end, ret_t, out_ret)
        active = active & (~(hit_sl | hit_be | hit_tp | hit_end))

    return out_ret, "numpy_cpu"


def _lookup_causal_catalyst_score(
    events: Optional[List[Tuple[datetime, float]]],
    decision_dt: datetime,
    *,
    lookback_hours: float = 24.0,
) -> float:
    """Returns the strongest signed catalyst score strictly within [decision_dt - lookback, decision_dt] (R7)."""
    if not events:
        return 0.0
    from bisect import bisect_right

    lo_dt = decision_dt - timedelta(hours=float(lookback_hours))
    # events is sorted ascending by usable_dt
    hi_idx = bisect_right(events, (decision_dt, float("inf")))
    best_val = 0.0
    for idx in range(hi_idx - 1, -1, -1):
        ev_dt, ev_score = events[idx]
        if ev_dt < lo_dt:
            break
        if abs(ev_score) > abs(best_val):
            best_val = ev_score
    return best_val


def run_gpu_option_mechanics_replay(
    discovery_db: Optional[Union[str, Path]] = None,
    trading_memory_db: Optional[Union[str, Path]] = None,
    control_db: Optional[Union[str, Path]] = None,
    device: str = "auto",
    stop_flag_path: Optional[Union[str, Path]] = None,
    *,
    max_synthetic_per_regime: int = 90,
    risk_free_rate: float = 0.045,
    min_real_anchors: int = 15,
    min_dsr: float = 0.70,
    min_pf: float = 1.05,
) -> Dict[str, Any]:
    """
    DS-5 / R3 / R7: GPU-Batched Full-Mechanics Option Replay across all 3 macro regimes.

    Replays BOTH real closed `option_sim_anchors` (from `trading_memory.db`) AND synthetic
    ATM (`|delta| ~ 0.47`, inside `0.38-0.56` sweet spot) BSM-repriced option trajectories
    from `discovery.db:bars` + `catalysts` under exact live mechanics (`SL = 25%`,
    `+7.5% MFE -> +0.5%` Early BE Shield, Snell peak harvest, half-spread + 1-tick friction).

    R3/R7 guarantees:
      - Enforces strict causal catalyst gating `usable_at <= entry_decision_ts` (NEVER aggregates
        full UTC-date after-close news into a same-date closing entry).
      - Deduplicates `(symbol, article_id)` catalyst rows.
      - Reports synthetic replay metrics (`synthetic_*`), real anchor metrics (`real_*`), and
        combined diagnostic metrics separately, gating bandit warm-start strictly on independent
        real closed episodes (`real_count >= min_real_anchors`).
    """
    import numpy as np

    disc_path = Path(discovery_db) if discovery_db is not None else DEFAULT_DISCOVERY_DB
    tm_path = Path(trading_memory_db) if trading_memory_db is not None else DEFAULT_TRADING_MEMORY_DB
    _ = control_db  # Reserved for caller signature symmetry; read-only invariant preserved

    stop_p = Path(stop_flag_path) if stop_flag_path is not None else None
    aborted = False
    backend_used = "numpy_cpu"

    # Per-regime accumulators: list of (feature_vec_6d, reward, weight, return_pct, is_real)
    regime_obs: Dict[str, List[Tuple[List[float], float, float, float, bool]]] = {
        reg: [] for reg in _BANDIT_REGIMES
    }

    # Pre-loaded strictly causal historical maps from discovery.db (reused for anchor fallback & synthetic replay)
    bench_r5_by_date: Dict[str, float] = {}
    regime_by_date: Dict[str, str] = {}
    sorted_regime_dates: List[str] = []
    news_events_by_sym: Dict[str, List[Tuple[datetime, float]]] = {}
    osint_events_by_sym: Dict[str, List[Tuple[datetime, float]]] = {}
    synthetic_causal_catalyst_hits = 0
    excluded_after_close_same_date_hits = 0
    _OSINT_KIND_PREFIXES = ("sec_", "osint", "form4", "cisa", "fed_", "federal_award", "politician_trade", "congress", "insider", "gov_")

    # 1. GPU-batched synthetic ATM (|delta|=0.47 inside 0.38-0.56) BSM replay from discovery.db
    #    (strictly causal point-in-time IV from trailing 20d RV, causal usable_at<=entry_decision_ts catalysts, zero daily-CLV->L2 pollution)
    if disc_path.is_file() and not (stop_p is not None and stop_p.exists()):
        try:
            with ro_connect(disc_path, timeout=15.0) as dconn:
                dconn.row_factory = sqlite3.Row
                dtables = {r[0] for r in dconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "bars" in dtables:
                    bar_cols = {r[1] for r in dconn.execute("PRAGMA table_info(bars)").fetchall()}
                    has_ohlc = {"open", "high", "low"}.issubset(bar_cols)

                    # Select SPY + up to 36 liquid symbols with rich bar history
                    sym_rows = dconn.execute(
                        """
                        SELECT symbol, COUNT(*) AS cnt, AVG(volume) AS avg_v
                        FROM bars
                        WHERE volume > 0
                        GROUP BY symbol
                        HAVING cnt >= 35
                        ORDER BY (CASE WHEN symbol IN ('SPY','QQQ') THEN 1 ELSE 0 END) DESC, avg_v DESC
                        LIMIT 40
                        """
                    ).fetchall()
                    replay_syms = [str(r["symbol"]).upper() for r in sym_rows if r["symbol"]]
                    if not replay_syms:
                        # Fallback for smaller test DBs with >= 12 bars
                        sym_rows = dconn.execute(
                            "SELECT symbol, COUNT(*) AS cnt FROM bars WHERE volume > 0 GROUP BY symbol HAVING cnt >= 12 LIMIT 40"
                        ).fetchall()
                        replay_syms = [str(r["symbol"]).upper() for r in sym_rows if r["symbol"]]

                    bars_by_sym: Dict[str, List[Tuple[str, float, float, float, str]]] = {}
                    sel_sql = (
                        "SELECT as_of, close, COALESCE(high, close), COALESCE(low, close) FROM bars WHERE symbol = ? AND volume > 0 ORDER BY as_of ASC"
                        if has_ohlc
                        else "SELECT as_of, close, close, close FROM bars WHERE symbol = ? AND volume > 0 ORDER BY as_of ASC"
                    )
                    min_bar_date = ""
                    for s_k in replay_syms:
                        b_rows = dconn.execute(sel_sql, (s_k,)).fetchall()
                        clean_b = []
                        for br in b_rows:
                            c_px = float(br[1] or 0.0)
                            if c_px > 0.0 and math.isfinite(c_px):
                                h_px = max(c_px, float(br[2] or c_px))
                                l_px = min(c_px, float(br[3] or c_px))
                                raw_asof = str(br[0] or "")
                                clean_b.append((raw_asof[:10], c_px, h_px, l_px, raw_asof))
                        if len(clean_b) >= 12:
                            tail_b = clean_b[-260:]
                            bars_by_sym[s_k] = tail_b
                            if not min_bar_date or tail_b[0][0] < min_bar_date:
                                min_bar_date = tail_b[0][0]

                    # Build point-in-time SPY 5d return & regime map by calendar date
                    bench_bars = bars_by_sym.get("SPY") or bars_by_sym.get("QQQ") or (next(iter(bars_by_sym.values())) if bars_by_sym else [])
                    for bi in range(5, len(bench_bars)):
                        c_now = bench_bars[bi][1]
                        c_prev = bench_bars[bi - 5][1]
                        if c_prev > 0.0:
                            r5_b = (c_now / c_prev) - 1.0
                            d_iso = bench_bars[bi][0]
                            bench_r5_by_date[d_iso] = r5_b
                            if r5_b <= -0.012:
                                regime_by_date[d_iso] = "BEAR_DEFENSIVE"
                            elif r5_b >= 0.012:
                                regime_by_date[d_iso] = "BULL_EXPANSION"
                            else:
                                regime_by_date[d_iso] = "NEUTRAL_ROTATION"
                    sorted_regime_dates = sorted(regime_by_date.keys())

                    # R3 / R7: Preload individual historical catalysts with true causal `usable_at` timestamps
                    # (joining articles.received_at and deduplicating (symbol, article_id)); NEVER aggregate full UTC date!
                    if "catalysts" in dtables and bars_by_sym:
                        ph = ",".join("?" for _ in bars_by_sym)
                        params_c: List[Any] = list(bars_by_sym.keys())
                        date_clause = ""
                        if min_bar_date:
                            try:
                                lb_dt = _parse_iso_utc(min_bar_date) - timedelta(days=3)
                                date_clause = "AND SUBSTR(observed_at, 1, 10) >= ?"
                                params_c.append(lb_dt.strftime("%Y-%m-%d"))
                            except Exception:
                                date_clause = "AND SUBSTR(observed_at, 1, 10) >= ?"
                                params_c.append(min_bar_date)
                        raw_c_rows = [
                            dict(r)
                            for r in dconn.execute(
                                f"""
                                SELECT id, symbol, kind, direction, score, payload, observed_at
                                FROM catalysts
                                WHERE symbol IN ({ph})
                                  {date_clause}
                                """,
                                tuple(params_c),
                            ).fetchall()
                        ]
                        art_rec_map = WeekendHistoricalRegressionEngine._load_article_received_map(dconn, raw_c_rows, dtables)
                        for cr in raw_c_rows:
                            cr["usable_at"] = _resolve_catalyst_usable_at(cr, art_rec_map)
                        dedup_c_rows = deduplicate_catalysts_by_article(raw_c_rows)
                        for cr in dedup_c_rows:
                            s_c = str(cr.get("symbol") or "").upper()
                            k_c = str(cr.get("kind") or "").lower()
                            signed = float(cr.get("direction") or 0.0) * float(cr.get("score") or 0.0)
                            u_str = cr.get("usable_at") or ""
                            if not s_c or not u_str or not math.isfinite(signed) or abs(signed) <= 1e-9:
                                continue
                            try:
                                u_dt = _parse_iso_utc(u_str)
                            except Exception:
                                continue
                            if k_c.startswith(_OSINT_KIND_PREFIXES):
                                osint_events_by_sym.setdefault(s_c, []).append((u_dt, signed))
                            else:
                                news_events_by_sym.setdefault(s_c, []).append((u_dt, signed))
                        for ev_list in news_events_by_sym.values():
                            ev_list.sort(key=lambda x: x[0])
                        for ev_list in osint_events_by_sym.values():
                            ev_list.sort(key=lambda x: x[0])

                    # Build candidate synthetic ATM option entries across all 3 regimes
                    # Forward horizon: 10 trading sessions (with 14 calendar DTE entry -> 1-day steps)
                    horizon_days = 10
                    dte0_days = 14.0
                    d1_call_target = _norm_ppf(0.47)  # |delta| = 0.47 (right inside 0.38-0.56)
                    d1_put_target = _norm_ppf(0.53)   # put delta = N(d1) - 1 = -0.47

                    # Each entry: (d_iso, has_catalyst, feat_6d, path_spots, strike_k, iv0, is_call_entry, half_sp)
                    reg_buckets: Dict[str, List[Tuple[str, int, List[float], List[float], float, float, bool, float]]] = {
                        reg: [] for reg in _BANDIT_REGIMES
                    }

                    for s_k, blist in bars_by_sym.items():
                        n_b = len(blist)
                        if n_b < horizon_days + 12:
                            continue
                        closes = np.asarray([b[1] for b in blist], dtype=np.float64)
                        log_rets = np.diff(np.log(np.maximum(closes, 1e-6)))
                        step_stride = max(2, (n_b - horizon_days - 10) // 18)
                        sym_news_ev = news_events_by_sym.get(s_k)
                        sym_osint_ev = osint_events_by_sym.get(s_k)
                        for idx in range(10, n_b - horizon_days, step_stride):
                            d_iso = blist[idx][0]
                            raw_asof = blist[idx][4]
                            try:
                                b_dt = _parse_iso_utc(raw_asof)
                                if len(raw_asof.strip()) <= 10 or (b_dt.hour == 0 and b_dt.minute == 0 and b_dt.second == 0):
                                    entry_decision_dt = _nyse_session_close_utc(d_iso)
                                else:
                                    entry_decision_dt = b_dt
                            except Exception:
                                entry_decision_dt = _nyse_session_close_utc(d_iso)

                            reg = regime_by_date.get(d_iso, "NEUTRAL_ROTATION")
                            s0 = float(closes[idx])
                            r5_sym = (s0 / float(closes[idx - 5])) - 1.0
                            w_lr = log_rets[max(0, idx - 20):idx]
                            rv_daily = float(np.std(w_lr, ddof=1)) if len(w_lr) >= 5 else 0.02
                            rv_ann = max(0.15, min(2.50, rv_daily * math.sqrt(252.0)))
                            # Strictly causal point-in-time IV from trailing 20d RV (never lookahead option_research IV!)
                            iv0 = max(0.18, min(2.50, rv_ann * 1.12))
                            half_sp = 0.015

                            # R7: Strict causal lookup usable_at <= entry_decision_dt (excludes after-close same-UTC-date news!)
                            nlp_raw = _lookup_causal_catalyst_score(sym_news_ev, entry_decision_dt, lookback_hours=24.0)
                            osint_raw = _lookup_causal_catalyst_score(sym_osint_ev, entry_decision_dt, lookback_hours=48.0)
                            if sym_news_ev:
                                for ev_dt, _ in sym_news_ev:
                                    if ev_dt > entry_decision_dt and ev_dt.strftime("%Y-%m-%d") == d_iso:
                                        excluded_after_close_same_date_hits += 1
                            r5_spy = bench_r5_by_date.get(d_iso, 0.0)

                            if reg == "BULL_EXPANSION":
                                is_call_entry = True
                            elif reg == "BEAR_DEFENSIVE":
                                is_call_entry = False
                            else:
                                # Neutral rotation: align with catalyst or 5-day momentum
                                sig_dir = nlp_raw if abs(nlp_raw) >= 0.25 else r5_sym
                                is_call_entry = (sig_dir >= 0.0)
                            side = 1.0 if is_call_entry else -1.0

                            t0_yr = dte0_days / 365.0
                            d1_tgt = d1_call_target if is_call_entry else d1_put_target
                            strike_k = s0 * math.exp((risk_free_rate + 0.5 * iv0 * iv0) * t0_yr - d1_tgt * iv0 * math.sqrt(t0_yr))

                            # 6-D point-in-time BANDIT_FEATURE_NAMES context vector (strictly <= entry_decision_dt)
                            mu_20 = float(np.mean(w_lr)) * 252.0 if len(w_lr) >= 5 else 0.0
                            f_mamba = max(-3.0, min(3.0, 1.5 * math.tanh((r5_sym * side) / max(rv_daily * math.sqrt(5.0), 0.01))))
                            f_nlp = max(-3.0, min(3.0, 1.8 * math.tanh((nlp_raw * side) / 0.65)))
                            f_osint = max(-3.0, min(3.0, 1.5 * math.tanh((osint_raw * side) / 0.35)))
                            f_gpu = max(-3.0, min(3.0, 1.3 * math.tanh(((mu_20 * side) - 0.35 * iv0) / 0.45)))
                            # Daily-bar CLV is NOT Level-2 order-book imbalance; keep f_l2=0.0 on synthetic daily replays
                            f_l2 = 0.0
                            f_tape = max(-3.0, min(3.0, 1.4 * math.tanh(((r5_sym - r5_spy) * side) / 0.04)))

                            # Construct uniform-length trajectory (2 points/day when OHLC exists, else 1 point/day)
                            path_spots = [s0]
                            for fwd in range(1, horizon_days + 1):
                                _, cf, hf, lf, _ = blist[idx + fwd]
                                if has_ohlc:
                                    if hf > lf + 1e-6:
                                        fav_px = hf if is_call_entry else lf
                                        adv_px = lf if is_call_entry else hf
                                        path_spots.append(fav_px if (cf - s0) * side >= 0.0 else adv_px)
                                    else:
                                        path_spots.append(cf)
                                path_spots.append(cf)

                            has_cat = 1 if (abs(nlp_raw) > 1e-6 or abs(osint_raw) > 1e-6) else 0
                            if has_cat:
                                synthetic_causal_catalyst_hits += 1
                            reg_buckets[reg].append((d_iso, has_cat, [f_mamba, f_nlp, f_osint, f_gpu, f_l2, f_tape], path_spots, strike_k, iv0, is_call_entry, half_sp))

                    # Batch-evaluate each regime's synthetic trajectories on GPU/CPU (prioritizing recent & catalyst-overlapping dates)
                    for reg in _BANDIT_REGIMES:
                        if stop_p is not None and stop_p.exists():
                            aborted = True
                            break
                        raw_bkt = reg_buckets[reg]
                        if not raw_bkt:
                            continue
                        raw_bkt.sort(key=lambda item: (item[1], item[0]), reverse=True)
                        bucket = raw_bkt[: int(max_synthetic_per_regime)]
                        n_bkt = len(bucket)
                        path_len = len(bucket[0][3])
                        spot_mat = np.asarray([b[3] for b in bucket], dtype=np.float64)
                        strike_vec = np.asarray([b[4] for b in bucket], dtype=np.float64)
                        iv_vec = np.asarray([b[5] for b in bucket], dtype=np.float64)
                        ic_vec = np.asarray([b[6] for b in bucket], dtype=bool)
                        hs_vec = np.asarray([b[7] for b in bucket], dtype=np.float64)
                        # Calendar time decay across path steps
                        step_days = np.linspace(dte0_days, max(1.0, dte0_days - float(horizon_days) * 1.4), path_len)
                        dte_mat = np.broadcast_to((step_days / 365.0)[None, :], (n_bkt, path_len)).copy()

                        ret_fracs, b_lbl = _replay_bsm_option_trajectories(
                            spot_mat, strike_vec, iv_vec, dte_mat, ic_vec, hs_vec,
                            risk_free_rate=risk_free_rate,
                            sl_frac=0.25,
                            early_be_mfe=0.075,
                            early_be_floor=0.005,
                            device=device,
                        )
                        if b_lbl == "torch_cuda":
                            backend_used = "torch_cuda"
                        for b_item, r_f in zip(bucket, ret_fracs.tolist()):
                            if not math.isfinite(r_f):
                                continue
                            ret_pct_v = float(r_f) * 100.0
                            reward_v = max(-3.0, min(3.0, float(r_f) / 0.25))
                            # Synthetic replays receive 0.50 relative weight vs 1.0 for real option_sim_anchors
                            regime_obs[reg].append((b_item[2], reward_v, 0.50, ret_pct_v, False))
        except Exception as exc:
            LOG.debug("run_gpu_option_mechanics_replay synthetic replay error: %s", exc)

    # 2. Replay real closed option_sim_anchors (weight = 1.0)
    #    Causally resolves legacy NULL entry_macro_regime from prior-close SPY bars & uses genuine point-in-time OSINT
    if tm_path.is_file():
        try:
            from bisect import bisect_left
            with ro_connect(tm_path, timeout=10.0) as conn:
                conn.row_factory = sqlite3.Row
                tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='option_sim_anchors'"
                ).fetchone()
                if tbl:
                    cols = {r[1] for r in conn.execute("PRAGMA table_info(option_sim_anchors)").fetchall()}
                    sel_fields = [
                        c for c in (
                            "symbol", "option_type", "entry_ts", "entry_macro_regime", "entry_ci_rank_score",
                            "entry_nlp_score", "entry_fp_drift", "entry_l2_obi", "pre_gpu_mc_pop",
                            "pre_gpu_pathwise_ev", "entry_t0_cont_edge", "entry_opt_intraday_chg",
                            "entry_confluence_score", "realized_return_pct", "realized_pnl",
                            "fill_price", "exit_price",
                        )
                        if c in cols
                    ]
                    if sel_fields and "status" in cols:
                        rows = conn.execute(
                            f"SELECT {', '.join(sel_fields)} FROM option_sim_anchors WHERE status = 'closed'"
                        ).fetchall()
                        for r in rows:
                            rd = dict(r)
                            ret_pct = rd.get("realized_return_pct")
                            if ret_pct is None:
                                fp = float(rd.get("fill_price") or 0.0)
                                ep = float(rd.get("exit_price") or 0.0)
                                if fp > 0.0 and ep > 0.0:
                                    ret_pct = ((ep - fp) / fp) * 100.0
                                else:
                                    continue
                            ret_pct_f = float(ret_pct)
                            if not math.isfinite(ret_pct_f):
                                continue
                            sym_a = str(rd.get("symbol") or "").upper().strip()
                            raw_ent_ts = str(rd.get("entry_ts") or "")
                            ent_d = raw_ent_ts[:10]
                            ot = str(rd.get("option_type") or "call").strip().lower()
                            side = -1.0 if ot.startswith("p") else 1.0
                            raw_reg_a = rd.get("entry_macro_regime")
                            if raw_reg_a and str(raw_reg_a).strip():
                                reg = _normalize_replay_regime(raw_reg_a)
                            elif ent_d and sorted_regime_dates:
                                # Strictly causal prior-close regime (< entry_date)
                                pos = bisect_left(sorted_regime_dates, ent_d) - 1
                                reg = regime_by_date[sorted_regime_dates[pos]] if pos >= 0 else "NEUTRAL_ROTATION"
                            else:
                                reg = "NEUTRAL_ROTATION"

                            ci_rk = float(rd.get("entry_ci_rank_score") or 0.0)
                            nlp_v = float(rd.get("entry_nlp_score") or 0.0)
                            pw_ev = float(rd.get("pre_gpu_pathwise_ev") or 0.0)
                            pop_v = rd.get("pre_gpu_mc_pop")
                            t0_e = float(rd.get("entry_t0_cont_edge") or 0.0)
                            l2_v = float(rd.get("entry_l2_obi") or 0.0)
                            fp_v = float(rd.get("entry_fp_drift") or 0.0)
                            intra_chg = float(rd.get("entry_opt_intraday_chg") or 0.0)

                            f_mamba = max(-3.0, min(3.0, 1.4 * math.tanh((ci_rk * side) / 0.85)))
                            f_nlp = max(-3.0, min(3.0, 1.8 * math.tanh((nlp_v * side) / 0.65)))
                            # Use genuine point-in-time OSINT catalyst strictly <= anchor entry_ts!
                            osint_a = 0.0
                            if sym_a and raw_ent_ts:
                                try:
                                    ent_dt = _parse_iso_utc(raw_ent_ts)
                                    if len(raw_ent_ts.strip()) <= 10 or (ent_dt.hour == 0 and ent_dt.minute == 0 and ent_dt.second == 0):
                                        ent_dt = _nyse_session_close_utc(ent_d)
                                    osint_a = _lookup_causal_catalyst_score(osint_events_by_sym.get(sym_a), ent_dt, lookback_hours=48.0)
                                except Exception:
                                    osint_a = 0.0
                            f_osint = max(-3.0, min(3.0, 1.5 * math.tanh((osint_a * side) / 0.35)))
                            gpu_parts = [1.3 * math.tanh(pw_ev / 7.5)] if abs(pw_ev) > 1e-6 else []
                            if pop_v is not None and 0.05 < float(pop_v) < 0.95:
                                pc = max(0.10, min(0.90, float(pop_v)))
                                gpu_parts.append(1.15 * math.log(pc / (1.0 - pc)))
                            if abs(t0_e) > 1e-6:
                                gpu_parts.append(1.10 * math.tanh(t0_e / 4.0))
                            f_gpu = max(-3.0, min(3.0, sum(gpu_parts) / math.sqrt(max(1.0, len(gpu_parts))))) if gpu_parts else 0.0
                            f_l2 = max(-3.0, min(3.0, 1.6 * math.tanh((l2_v * side) / 0.25)))
                            f_tape = max(-3.0, min(3.0, math.tanh((fp_v * side) / 0.08) + 0.5 * math.tanh(intra_chg / 0.15)))

                            reward = max(-3.0, min(3.0, ret_pct_f / 25.0))
                            regime_obs[reg].append(([f_mamba, f_nlp, f_osint, f_gpu, f_l2, f_tape], reward, 1.0, ret_pct_f, True))
        except Exception as exc:
            LOG.debug("run_gpu_option_mechanics_replay option_sim_anchors read skipped: %s", exc)

    # 3. Aggregate per-regime empirical 6-D BANDIT_FEATURE_NAMES priors & DSR
    #    R7: Report real-anchor metrics, synthetic-replay metrics, and combined metrics SEPARATELY!
    regimes_out: Dict[str, Dict[str, Any]] = {}
    all_rets_pct: List[float] = []
    real_rets_pct: List[float] = []
    synth_rets_pct: List[float] = []
    total_real = 0
    total_synth = 0
    dim = len(_BANDIT_FEATURE_NAMES)

    for reg in _BANDIT_REGIMES:
        obs_list = regime_obs[reg]
        n_samp = len(obs_list)
        reg_real_rets = [o[3] for o in obs_list if o[4]]
        reg_syn_rets = [o[3] for o in obs_list if not o[4]]
        n_real = len(reg_real_rets)
        n_syn = len(reg_syn_rets)
        total_real += n_real
        total_synth += n_syn
        real_rets_pct.extend(reg_real_rets)
        synth_rets_pct.extend(reg_syn_rets)

        if n_samp == 0:
            regimes_out[reg] = {
                "n_samples": 0,
                "n_real_anchors": 0,
                "n_synthetic": 0,
                "real_count": 0,
                "real_win_rate": 0.0,
                "real_profit_factor": 0.0,
                "real_sharpe_ratio": 0.0,
                "real_dsr": 0.0,
                "synthetic_count": 0,
                "synthetic_win_rate": 0.0,
                "synthetic_profit_factor": 0.0,
                "synthetic_sharpe_ratio": 0.0,
                "synthetic_dsr": 0.0,
                "win_rate": 0.0,
                "avg_return_pct": 0.0,
                "profit_factor": 0.0,
                "sharpe_ratio": 0.0,
                "skewness": 0.0,
                "excess_kurtosis": 0.0,
                "dsr": 0.0,
                "reward_mean": 0.0,
                "reward_var": 1.0,
                "channel_correlations": {name: 0.0 for name in _BANDIT_FEATURE_NAMES},
                "theta_empirical": [0.0] * dim,
                "xtx": np.zeros((dim, dim), dtype=np.float64).tolist(),
                "xty": [0.0] * dim,
                "total_weight": 0.0,
            }
            continue

        X = np.asarray([o[0] for o in obs_list], dtype=np.float64)
        R = np.asarray([o[1] for o in obs_list], dtype=np.float64)
        W = np.asarray([o[2] for o in obs_list], dtype=np.float64)
        ret_pcts = [o[3] for o in obs_list]
        all_rets_pct.extend(ret_pcts)

        met = WeekendHistoricalRegressionEngine._metrics_from_return_pcts(ret_pcts)
        dsr_reg = compute_deflated_sharpe_ratio(
            sharpe_est=met["per_trade_sharpe"],
            n_obs=n_samp,
            n_trials=3,
            skewness=met["skewness"],
            excess_kurtosis=met["excess_kurtosis"],
        )
        real_met_reg = WeekendHistoricalRegressionEngine._metrics_from_return_pcts(reg_real_rets)
        real_dsr_reg = (
            compute_deflated_sharpe_ratio(
                sharpe_est=real_met_reg["per_trade_sharpe"],
                n_obs=n_real,
                n_trials=3,
                skewness=real_met_reg["skewness"],
                excess_kurtosis=real_met_reg["excess_kurtosis"],
            )
            if n_real >= 2
            else 0.0
        )
        syn_met_reg = WeekendHistoricalRegressionEngine._metrics_from_return_pcts(reg_syn_rets)
        syn_dsr_reg = (
            compute_deflated_sharpe_ratio(
                sharpe_est=syn_met_reg["per_trade_sharpe"],
                n_obs=n_syn,
                n_trials=3,
                skewness=syn_met_reg["skewness"],
                excess_kurtosis=syn_met_reg["excess_kurtosis"],
            )
            if n_syn >= 2
            else 0.0
        )

        # Weighted sufficient statistics X^T W X and X^T W R
        Xw = X * W[:, None]
        xtx = Xw.T @ X
        xtx = 0.5 * (xtx + xtx.T)
        xty = Xw.T @ R
        tot_w = float(np.sum(W))
        r_mean = float(np.dot(W, R) / max(tot_w, 1e-6))
        r_var = float(np.dot(W, (R - r_mean) ** 2) / max(tot_w, 1e-6))
        r_var = max(0.15, min(4.0, r_var))

        theta_emp = np.linalg.solve(xtx + 2.0 * np.eye(dim, dtype=np.float64), xty)
        theta_emp = np.clip(theta_emp, -1.5, 1.5)

        ch_corrs: Dict[str, float] = {}
        r_std = float(np.std(R))
        for j, name in enumerate(_BANDIT_FEATURE_NAMES):
            xj = X[:, j]
            x_std = float(np.std(xj))
            if n_samp >= 4 and x_std > 1e-6 and r_std > 1e-6:
                c_val = float(np.corrcoef(xj, R)[0, 1])
                ch_corrs[name] = round(c_val, 4) if math.isfinite(c_val) else 0.0
            else:
                ch_corrs[name] = 0.0

        regimes_out[reg] = {
            "n_samples": n_samp,
            "n_real_anchors": n_real,
            "n_synthetic": n_syn,
            "real_count": n_real,
            "real_win_rate": real_met_reg["win_rate"],
            "real_profit_factor": real_met_reg["profit_factor"],
            "real_sharpe_ratio": real_met_reg["sharpe_ratio"],
            "real_dsr": real_dsr_reg,
            "synthetic_count": n_syn,
            "synthetic_win_rate": syn_met_reg["win_rate"],
            "synthetic_profit_factor": syn_met_reg["profit_factor"],
            "synthetic_sharpe_ratio": syn_met_reg["sharpe_ratio"],
            "synthetic_dsr": syn_dsr_reg,
            "win_rate": met["win_rate"],
            "avg_return_pct": met["avg_return"],
            "profit_factor": met["profit_factor"],
            "sharpe_ratio": met["sharpe_ratio"],
            "per_trade_sharpe": met["per_trade_sharpe"],
            "skewness": met["skewness"],
            "excess_kurtosis": met["excess_kurtosis"],
            "dsr": dsr_reg,
            "reward_mean": round(r_mean, 4),
            "reward_var": round(r_var, 4),
            "channel_correlations": ch_corrs,
            "theta_empirical": [round(float(v), 6) for v in theta_emp.tolist()],
            "xtx": np.round(xtx, 6).tolist(),
            "xty": [round(float(v), 6) for v in xty.tolist()],
            "total_weight": round(tot_w, 4),
        }

    overall_met = WeekendHistoricalRegressionEngine._metrics_from_return_pcts(all_rets_pct)
    overall_dsr = compute_deflated_sharpe_ratio(
        sharpe_est=overall_met["per_trade_sharpe"],
        n_obs=len(all_rets_pct),
        n_trials=3,
        skewness=overall_met["skewness"],
        excess_kurtosis=overall_met["excess_kurtosis"],
    )
    real_overall_met = WeekendHistoricalRegressionEngine._metrics_from_return_pcts(real_rets_pct)
    real_overall_dsr = (
        compute_deflated_sharpe_ratio(
            sharpe_est=real_overall_met["per_trade_sharpe"],
            n_obs=len(real_rets_pct),
            n_trials=3,
            skewness=real_overall_met["skewness"],
            excess_kurtosis=real_overall_met["excess_kurtosis"],
        )
        if len(real_rets_pct) >= 2
        else 0.0
    )
    synth_overall_met = WeekendHistoricalRegressionEngine._metrics_from_return_pcts(synth_rets_pct)
    synth_overall_dsr = (
        compute_deflated_sharpe_ratio(
            sharpe_est=synth_overall_met["per_trade_sharpe"],
            n_obs=len(synth_rets_pct),
            n_trials=3,
            skewness=synth_overall_met["skewness"],
            excess_kurtosis=synth_overall_met["excess_kurtosis"],
        )
        if len(synth_rets_pct) >= 2
        else 0.0
    )

    result_doc: Dict[str, Any] = {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "backend": backend_used,
        "feature_names": list(_BANDIT_FEATURE_NAMES),
        "causal_catalyst_alignment": "usable_at<=entry_decision_ts",
        "synthetic_causal_catalyst_hits": int(synthetic_causal_catalyst_hits),
        "excluded_after_close_same_date_catalysts": int(excluded_after_close_same_date_hits),
        "total_trades": len(all_rets_pct),
        "real_anchors_used": total_real,
        "synthetic_replays_used": total_synth,
        "real_count": total_real,
        "real_win_rate": real_overall_met["win_rate"],
        "real_pf": real_overall_met["profit_factor"],
        "real_profit_factor": real_overall_met["profit_factor"],
        "real_sharpe": real_overall_met["sharpe_ratio"],
        "real_per_trade_sharpe": real_overall_met["per_trade_sharpe"],
        "real_dsr": real_overall_dsr,
        "synthetic_count": total_synth,
        "synthetic_win_rate": synth_overall_met["win_rate"],
        "synthetic_pf": synth_overall_met["profit_factor"],
        "synthetic_profit_factor": synth_overall_met["profit_factor"],
        "synthetic_sharpe": synth_overall_met["sharpe_ratio"],
        "synthetic_per_trade_sharpe": synth_overall_met["per_trade_sharpe"],
        "synthetic_dsr": synth_overall_dsr,
        "overall_win_rate": overall_met["win_rate"],
        "overall_profit_factor": overall_met["profit_factor"],
        "overall_sharpe": overall_met["sharpe_ratio"],
        "overall_per_trade_sharpe": overall_met["per_trade_sharpe"],
        "overall_dsr": overall_dsr,
        "min_real_anchors_required": int(min_real_anchors),
        "aborted_by_stop_flag": bool(aborted),
        "regimes": regimes_out,
    }
    ws_ok, ws_reason = evaluate_bandit_warm_start_gate(
        result_doc,
        min_real_anchors=min_real_anchors,
        min_dsr=min_dsr,
        min_pf=min_pf,
    )
    result_doc["warm_start_eligible"] = bool(ws_ok)
    result_doc["warm_start_rejection_reason"] = ws_reason
    return result_doc


def run_weekend_historical_regression(
    strategy_name: str = DEFAULT_STRATEGY_EQUITIES,
    param_grid: Optional[Dict[str, List[float]]] = None,
    trading_memory_db: Optional[Union[str, Path]] = None,
    discovery_db: Optional[Union[str, Path]] = None,
    control_db: Optional[Union[str, Path]] = None,
    sediment_db: Optional[Union[str, Path]] = None,
    market_regime: Optional[str] = None,
    direction_mode: Optional[str] = None,
    device: str = "cpu",
    quiet_routine_skip: bool = False,
    min_dsr: float = 0.70,
    enforce_gates: Optional[bool] = None,
) -> RegressionParameters:
    """
    Public top-level helper to execute a complete weekend historical regression cycle
    and persist results.
    """
    engine = WeekendHistoricalRegressionEngine(
        trading_memory_db=trading_memory_db,
        discovery_db=discovery_db,
        control_db=control_db,
        sediment_db=sediment_db,
    )
    return engine.run_regression_cycle(
        strategy_name=strategy_name,
        param_grid=param_grid,
        market_regime=market_regime,
        direction_mode=direction_mode,
        device=device,
        quiet_routine_skip=quiet_routine_skip,
        min_dsr=min_dsr,
        enforce_gates=enforce_gates,
    )
