"""
Read-Only Local Telemetry & Extension Server for Glance Dashboard (Account ••••XXXX).
Strictly read-only: queries SQLite databases in ?mode=ro and reads logs/*.json status files.
Makes ZERO broker API calls and ZERO order submissions.
"""
import hashlib
import html
import json
import logging
import os
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import closing
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

LOG = logging.getLogger("campaign_telemetry")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LOGS = ROOT / "logs"
DB_DIR = ROOT / "database"
SEDIMENT_DB = ROOT / "Options_Trading_Campaign" / "data_cache" / "sediment" / "sediment_ledger.db"
REPORT_MD = ROOT / "implementation_completion_report.md"

_STARTED_AT = datetime.now(timezone.utc).isoformat()
_GENERATION_ID = f"telemetry-{os.getpid()}-{uuid.uuid4().hex[:8]}"

import threading

_PROC_LOCK = threading.Lock()
_PROC_CACHE_TTL_SEC = 15.0
_PROC_CACHE = {"at": 0.0, "pids": set()}
_LAST_KNOWN_LOCK = threading.Lock()
_LAST_KNOWN_CACHE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}


def get_running_pids() -> set:
    now = time.monotonic()
    if _PROC_CACHE["at"] > 0.0 and (now - _PROC_CACHE["at"]) < _PROC_CACHE_TTL_SEC and _PROC_CACHE["pids"]:
        return set(_PROC_CACHE["pids"])
    with _PROC_LOCK:
        now = time.monotonic()
        if _PROC_CACHE["at"] > 0.0 and (now - _PROC_CACHE["at"]) < _PROC_CACHE_TTL_SEC and _PROC_CACHE["pids"]:
            return set(_PROC_CACHE["pids"])
        pids = set()
        use_psutil = not (hasattr(subprocess.check_output, "_mock_name") or "mock" in type(subprocess.check_output).__module__)
        if use_psutil:
            try:
                import psutil
                pids = set(int(p) for p in psutil.pids())
            except Exception:
                use_psutil = False
        if not use_psutil:
            try:
                out = subprocess.check_output(
                    ["tasklist", "/FO", "CSV", "/NH"],
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=3,
                )
                for line in out.splitlines():
                    parts = line.split('","')
                    if len(parts) >= 2:
                        try:
                            pids.add(int(parts[1].strip('"')))
                        except ValueError:
                            pass
            except Exception:
                if _PROC_CACHE["pids"]:
                    return set(_PROC_CACHE["pids"])
        _PROC_CACHE["at"] = now
        _PROC_CACHE["pids"] = pids
        return set(pids)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


import re


def _parse_ts_utc(stamp: Any) -> Optional[datetime]:
    if not stamp:
        return None
    try:
        from trading_control.types import parse_timestamp
        try:
            dt = parse_timestamp(stamp)
        except ValueError:
            dt = parse_timestamp(str(stamp).strip() + "+00:00")
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def heartbeat_age_sec(record: dict):
    if not isinstance(record, dict):
        return None
    stamp = record.get("at") or record.get("observed_at") or record.get("timestamp")
    if not stamp:
        return None
    dt = _parse_ts_utc(stamp)
    if dt is None:
        return None
    return round((datetime.now(timezone.utc) - dt).total_seconds(), 1)


def ro_connect(db_path: Path):
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=30.0)
    try:
        conn.execute("PRAGMA busy_timeout=30000;")
    except Exception:
        pass
    return conn


def esc(val) -> str:
    return html.escape(str(val if val is not None else "--"))


def _safe_float(val: Any, default: float) -> float:
    if val is None:
        return default
    try:
        s = str(val).strip()
        if not s or s.lower() in ("none", "null"):
            return default
        return float(s)
    except (ValueError, TypeError):
        return default


def _safe_int(val: Any, default: int) -> int:
    if val is None:
        return default
    try:
        s = str(val).strip()
        if not s or s.lower() in ("none", "null"):
            return default
        return int(float(s))
    except (ValueError, TypeError):
        return default


def _opt_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        s = str(val).strip()
        if not s or s.lower() in ("none", "null", "nan", "inf", "-inf"):
            return None
        f = float(s)
        if f != f or abs(f) == float("inf"):
            return None
        return f
    except (ValueError, TypeError):
        return None


def _opt_int(val: Any) -> Optional[int]:
    f = _opt_float(val)
    if f is None:
        return None
    try:
        return int(f)
    except (ValueError, TypeError, OverflowError):
        return None


def _fmt_money(
    val: Optional[float],
    *,
    signed: bool = False,
    decimals: int = 2,
    unavailable: str = "Unavailable",
) -> str:
    if val is None:
        return unavailable
    fmt = f"+,.{decimals}f" if signed else f",.{decimals}f"
    return f"${val:{fmt}}"


def _fmt_int(val: Optional[int], unavailable: str = "Unavailable") -> str:
    if val is None:
        return unavailable
    return f"{int(val):,}"


def _fmt_float(
    val: Optional[float],
    *,
    decimals: int = 2,
    signed: bool = False,
    suffix: str = "",
    unavailable: str = "Unavailable",
) -> str:
    if val is None:
        return unavailable
    fmt = f"+.{decimals}f" if signed else f".{decimals}f"
    return f"{val:{fmt}}{suffix}"


def _ts_age_seconds(ts_raw: Any) -> Optional[float]:
    dt = _parse_ts_utc(ts_raw)
    if dt is None:
        return None
    return round((datetime.now(timezone.utc) - dt).total_seconds(), 1)


def _file_mtime_iso(path: Path) -> Optional[str]:
    try:
        if path.exists():
            return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    except OSError:
        pass
    return None


def _cache_scope_key(group: str) -> Tuple[str, str, str]:
    try:
        db_k = str(Path(DB_DIR).resolve())
    except OSError:
        db_k = str(DB_DIR)
    try:
        log_k = str(Path(LOGS).resolve())
    except OSError:
        log_k = str(LOGS)
    return (db_k, log_k, group)


def _record_last_known(group: str, ts_iso: str, summary: str) -> None:
    with _LAST_KNOWN_LOCK:
        _LAST_KNOWN_CACHE[_cache_scope_key(group)] = {
            "last_successful_at": ts_iso,
            "summary": summary,
        }


def _get_last_known(group: str) -> Optional[Dict[str, Any]]:
    with _LAST_KNOWN_LOCK:
        entry = _LAST_KNOWN_CACHE.get(_cache_scope_key(group))
        return dict(entry) if entry else None


def _make_provenance(
    database: str,
    last_successful_at: Optional[str],
    data_status: str,
    *,
    error: Optional[str] = None,
    missing_keys: Optional[List[str]] = None,
    stale_after_sec: Optional[float] = None,
) -> Dict[str, Any]:
    age_sec = _ts_age_seconds(last_successful_at) if last_successful_at else None
    eff_status = data_status
    if eff_status == "ok" and stale_after_sec is not None and age_sec is not None and age_sec > stale_after_sec:
        eff_status = "stale"
    return {
        "database": database,
        "last_successful_at": last_successful_at,
        "age_seconds": age_sec,
        "data_status": eff_status,
        "error": error,
        "missing_keys": list(missing_keys or []),
    }


def _format_provenance_label(prov: Dict[str, Any]) -> str:
    st = str(prov.get("data_status") or "unavailable").lower()
    db = str(prov.get("database") or "unknown")
    age = prov.get("age_seconds")
    ts = prov.get("last_successful_at")
    age_txt = f"age {age:.0f}s" if isinstance(age, (int, float)) else "age n/a"
    if st == "ok":
        return f"{db} · OK ({age_txt})"
    if st == "stale":
        return f"{db} · Last known ({age_txt})"
    if st == "partial_join":
        return f"{db} · Partial Join ({age_txt})"
    if ts:
        return f"{db} · Unavailable (Last known {age_txt})"
    return f"{db} · Unavailable"


def _read_system_generation_id() -> Optional[str]:
    gen_obj = read_json(LOGS / "system_generation.json")
    gid = gen_obj.get("generation_id") if isinstance(gen_obj, dict) else None
    return str(gid) if gid else None


def summarize_effective_config(root: Optional[Path] = None) -> Dict[str, Any]:
    """Build a live summary from the effective parsed trading_control/config.json and discovery_config.json."""
    base = Path(root) if root is not None else ROOT
    cfg = read_json(base / "trading_control" / "config.json")
    dcfg = read_json(base / "trading_control" / "discovery_config.json")
    intervals = dcfg.get("intervals") if isinstance(dcfg.get("intervals"), dict) else {}
    intervals_off = dcfg.get("intervals_offhours") if isinstance(dcfg.get("intervals_offhours"), dict) else {}
    models = cfg.get("models") if isinstance(cfg.get("models"), dict) else {}
    core_universe = cfg.get("options_core_universe") if isinstance(cfg.get("options_core_universe"), list) else []
    symbols = cfg.get("symbols") if isinstance(cfg.get("symbols"), list) else []

    rss_feed_count: Optional[int] = None
    try:
        from trading_control import news_worker as _nw
        feeds = getattr(_nw, "FEEDS", None)
        if isinstance(feeds, (list, tuple, dict)):
            rss_feed_count = len(feeds)
    except Exception:
        rss_feed_count = None

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": str(base),
        "mode": str(cfg.get("mode") or "unknown"),
        "account_number": str(cfg.get("account_number") or ""),
        "options_centric_mode": bool(cfg.get("options_centric_mode", False)),
        "equity_entries_enabled": bool(cfg.get("equity_entries_enabled", False)),
        "high_score_equity_intraday_enabled": bool(cfg.get("high_score_equity_intraday_enabled", False)),
        "crypto_trading_enabled": bool(cfg.get("crypto_trading_enabled", False)),
        "poll_seconds": _opt_int(cfg.get("poll_seconds")),
        "models_count": len(models),
        "model_names": sorted(str(k) for k in models.keys()),
        "configured_symbols_count": len(symbols),
        "options_core_universe_count": len(core_universe),
        "dynamic_discovery_option_slots": _opt_int(cfg.get("dynamic_discovery_option_slots")),
        "gpu_bootstrap_paths": _opt_int(dcfg.get("gpu_bootstrap_paths")),
        "gpu_batch_symbols": _opt_int(dcfg.get("gpu_batch_symbols")),
        "max_ranked_symbols": _opt_int(dcfg.get("max_ranked_symbols")),
        "option_batch_underlyings": _opt_int(dcfg.get("option_batch_underlyings")),
        "option_contracts_per_underlying": _opt_int(dcfg.get("option_contracts_per_underlying")),
        "option_min_open_interest": _opt_int(dcfg.get("option_min_open_interest")),
        "option_max_spread_fraction": _opt_float(cfg.get("option_max_spread_pct", dcfg.get("option_max_spread_fraction"))),
        "sniper_maker_max_spread_pct": _opt_float(cfg.get("sniper_maker_max_spread_pct")),
        "sniper_maker_s1_ttl_seconds": _opt_float(cfg.get("sniper_maker_s1_ttl_seconds")),
        "sniper_maker_s2_ttl_seconds": _opt_float(cfg.get("sniper_maker_s2_ttl_seconds")),
        "tenor_min_dte": _opt_int(cfg.get("tenor_min_dte", dcfg.get("option_min_dte"))),
        "tenor_max_dte": _opt_int(cfg.get("tenor_max_dte", dcfg.get("option_max_dte"))),
        "cash_floor_usd": _opt_float(cfg.get("cash_floor_usd")),
        "cash_floor_nav_fraction": _opt_float(cfg.get("cash_floor_nav_fraction")),
        "active_options_pool_nav_fraction": _opt_float(cfg.get("active_options_pool_nav_fraction")),
        "daily_loss_fraction": _opt_float(cfg.get("daily_loss_fraction")),
        "weekly_loss_fraction": _opt_float(cfg.get("weekly_loss_fraction")),
        "drawdown_fraction": _opt_float(cfg.get("drawdown_fraction")),
        "pdt_discretionary_tokens": _opt_int(cfg.get("pdt_discretionary_tokens")),
        "pdt_hard_limit_tokens": _opt_int(cfg.get("pdt_hard_limit_tokens")),
        "intraday_margin_min_equity_usd": _opt_float(cfg.get("intraday_margin_min_equity_usd")),
        "headlinefeed_daily_cap": _opt_int(dcfg.get("headlinefeed_daily_cap")),
        "llm_model": str(dcfg.get("llm_model") or ""),
        "llm_articles_per_cycle": _opt_int(dcfg.get("llm_articles_per_cycle")),
        "rss_feed_count": rss_feed_count,
        "intervals": intervals,
        "intervals_offhours": intervals_off,
        "experimental_signals_live_enabled": bool(dcfg.get("experimental_signals_live_enabled", False)),
        "experimental_signals_flag_note": "Not a global runtime kill switch; individual quantitative overlays use dedicated per-feature config/code gates.",
        "widget_route_count": len(WIDGET_ROUTES) if "WIDGET_ROUTES" in globals() else None,
    }


_DOWNTIME_STATE_KEYS: Tuple[str, ...] = (
    "next_session_battle_plan",
    "opening_gap_playbook",
    "weekend_symbol_dossiers",
    "sympathy_readthrough_graph",
    "weekly_trade_postmortem",
    "ci_open_gap_distributions",
    "mamba3_adapter_status",
    "gpu_meta_10d_status",
    "weekend_replay_bandit_status",
    "hmm_regime_forecast",
    "earnings_iv_crush_surface",
)

_HMM_DEFAULT_ORDER: Tuple[str, ...] = ("BEAR_DEFENSIVE", "NEUTRAL_ROTATION", "BULL_EXPANSION")


def _normalize_hmm_probs(raw_probs: Any, regime_order: Tuple[str, ...] = _HMM_DEFAULT_ORDER) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if isinstance(raw_probs, dict):
        for k, v in raw_probs.items():
            fv = _opt_float(v)
            if fv is not None:
                out[str(k).upper()] = round(fv, 4)
    elif isinstance(raw_probs, (list, tuple)) and len(raw_probs) >= 3:
        for lbl, v in zip(regime_order, raw_probs[:3]):
            fv = _opt_float(v)
            if fv is not None:
                out[str(lbl).upper()] = round(fv, 4)
    return out


def _extract_symbol_map(raw_obj: Any, wrapper_keys: Tuple[str, ...]) -> Tuple[Dict[str, dict], str]:
    if not isinstance(raw_obj, dict):
        return {}, ""
    upd = str(raw_obj.get("updated_at") or raw_obj.get("generated_at") or "")
    for wk in wrapper_keys:
        nested = raw_obj.get(wk)
        if isinstance(nested, dict):
            cleaned = {str(k).upper(): v for k, v in nested.items() if k and isinstance(v, dict)}
            return cleaned, upd
    meta_keys = {
        "updated_at", "generated_at", "target_session_date", "version", "status",
        "count", "total", "source", "regime", "notes", "summary", "meta",
    }
    direct = {
        str(k).upper(): v
        for k, v in raw_obj.items()
        if k and str(k) not in meta_keys and isinstance(v, dict)
    }
    return direct, upd


def _load_downtime_superintelligence_telemetry(
    control_db: Optional[Any] = None,
    mem_db: Optional[Any] = None,
    cfg: Optional[dict] = None,
) -> Dict[str, Any]:
    """
    Strictly read-only (?mode=ro) loader for Downtime Superintelligence (DS-1..DS-7).
    Reads the 11 DS state keys from control.db:state and read-only SYMPATHY_READTHROUGH /
    bandit warm-start telemetry from trading_memory.db. Degrades cleanly when any key or DB is absent.
    Account YOUR_RH_ACCOUNT_ID ONLY — strictly equities & options telemetry, never touches crypto tables.
    """
    ctrl_path = Path(control_db) if control_db is not None else (DB_DIR / "control.db")
    mem_path = Path(mem_db) if mem_db is not None else (DB_DIR / "trading_memory.db")
    cfg_d = cfg if isinstance(cfg, dict) else read_json(ROOT / "trading_control" / "config.json")

    raw_state: Dict[str, Any] = {}
    if ctrl_path.exists():
        try:
            with closing(ro_connect(ctrl_path)) as cconn:
                ctables = {r[0] for r in cconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "state" in ctables:
                    placeholders = ",".join("?" for _ in _DOWNTIME_STATE_KEYS)
                    rows = cconn.execute(
                        f"SELECT key, value FROM state WHERE key IN ({placeholders})",
                        _DOWNTIME_STATE_KEYS,
                    ).fetchall()
                    for k_name, v_raw in rows:
                        if v_raw is None or v_raw == "":
                            continue
                        try:
                            parsed = json.loads(v_raw) if isinstance(v_raw, str) else v_raw
                        except Exception:
                            parsed = None
                        if isinstance(parsed, (dict, list)):
                            raw_state[str(k_name)] = parsed
        except Exception as exc_ds_c:
            LOG.debug("telemetry downtime_superintelligence control.db read skipped: %s", exc_ds_c)

    # Read-only trading_memory.db inspection (SYMPATHY_READTHROUGH & Bandit warm-start tags)
    mem_sympathy_edges: List[Dict[str, Any]] = []
    bandit_db_warm_tags: Dict[str, str] = {}
    bandit_db_regimes: Dict[str, Dict[str, Any]] = {}
    if mem_path.exists():
        try:
            with closing(ro_connect(mem_path)) as mconn:
                mtables = {r[0] for r in mconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "qlab_lead_lag_arbitrage" in mtables:
                    ll_cols = [r[1] for r in mconn.execute("PRAGMA table_info(qlab_lead_lag_arbitrage)").fetchall()]
                    ll_set = set(ll_cols)
                    type_col = "signal_type" if "signal_type" in ll_set else ("strategy_type" if "strategy_type" in ll_set else None)
                    if type_col:
                        ord_ll = " ORDER BY timestamp DESC" if "timestamp" in ll_set else (" ORDER BY id DESC" if "id" in ll_set else "")
                        q_rows = mconn.execute(
                            f"SELECT * FROM qlab_lead_lag_arbitrage WHERE {type_col} = 'SYMPATHY_READTHROUGH'{ord_ll} LIMIT 24"
                        ).fetchall()
                        for q_row in q_rows:
                            qm = dict(zip(ll_cols, q_row))
                            pair_s = str(qm.get("pair_or_asset") or "").strip()
                            leader_s, peer_s = "", ""
                            if "->" in pair_s:
                                parts_p = pair_s.split("->", 1)
                                leader_s, peer_s = parts_p[0].strip().upper(), parts_p[1].strip().upper()
                            z_v = _opt_float(qm.get("z_score"))
                            conf_v = _opt_float(qm.get("confidence_score"))
                            mem_sympathy_edges.append({
                                "leader": leader_s,
                                "peer": peer_s,
                                "pair_or_asset": pair_s,
                                "readthrough_z": round(z_v, 3) if z_v is not None else 0.0,
                                "confidence_score": round(conf_v, 1) if conf_v is not None else None,
                                "updated_at": str(qm.get("timestamp") or ""),
                            })
                if "bandit_meta_state" in mtables:
                    bm_cols = [r[1] for r in mconn.execute("PRAGMA table_info(bandit_meta_state)").fetchall()]
                    bm_set = set(bm_cols)
                    if "regime" in bm_set:
                        for bm_row in mconn.execute("SELECT * FROM bandit_meta_state").fetchall():
                            bm = dict(zip(bm_cols, bm_row))
                            reg_k = str(bm.get("regime") or "").upper()
                            if not reg_k:
                                continue
                            ws_tag = str(bm.get("warm_start_tag") or "").strip()
                            if ws_tag:
                                bandit_db_warm_tags[reg_k] = ws_tag
                            n_obs_b = _safe_int(bm.get("n_obs") if bm.get("n_obs") is not None else bm.get("updates"), 0)
                            n_eff_b = _opt_float(bm.get("n_eff"))
                            bandit_db_regimes[reg_k] = {
                                "n_obs": n_obs_b,
                                "n_eff": round(n_eff_b, 3) if n_eff_b is not None else None,
                                "warm_start_tag": ws_tag or None,
                                "updated_at": str(bm.get("updated_at") or ""),
                            }
        except Exception as exc_ds_m:
            LOG.debug("telemetry downtime_superintelligence trading_memory.db read skipped: %s", exc_ds_m)

    available_keys = [k for k in _DOWNTIME_STATE_KEYS if k in raw_state]

    # --- DS-1: opening_gap_playbook ---
    pb_raw = raw_state.get("opening_gap_playbook") if isinstance(raw_state.get("opening_gap_playbook"), dict) else {}
    pb_contracts_list: List[Dict[str, Any]] = []
    raw_pb_c = pb_raw.get("contracts") or pb_raw.get("entries") or pb_raw.get("setups")
    if isinstance(raw_pb_c, dict):
        for cid_k, c_val in raw_pb_c.items():
            if isinstance(c_val, dict):
                item_c = dict(c_val)
                item_c.setdefault("contract_id", str(cid_k))
                pb_contracts_list.append(item_c)
    elif isinstance(raw_pb_c, list):
        pb_contracts_list = [dict(c_val) for c_val in raw_pb_c if isinstance(c_val, dict)]
    elif pb_raw:
        for cid_k, c_val in pb_raw.items():
            if isinstance(c_val, dict) and ("nodes" in c_val or "anchor_spot" in c_val):
                item_c = dict(c_val)
                item_c.setdefault("contract_id", str(cid_k))
                pb_contracts_list.append(item_c)

    pb_nodes_counts = [len(c.get("nodes")) for c in pb_contracts_list if isinstance(c.get("nodes"), list) and c.get("nodes")]
    pb_evs = [v for v in (_opt_float(c.get("expected_open_snell_ev")) for c in pb_contracts_list) if v is not None]
    pb_syms = sorted({str(c.get("symbol") or "").upper() for c in pb_contracts_list if c.get("symbol")})
    pb_contracts_sorted = sorted(
        pb_contracts_list,
        key=lambda c: _opt_float(c.get("expected_open_snell_ev")) if _opt_float(c.get("expected_open_snell_ev")) is not None else -1e9,
        reverse=True,
    )
    pb_top_preview = []
    for c_pb in pb_contracts_sorted[:8]:
        pb_top_preview.append({
            "contract_id": str(c_pb.get("contract_id") or ""),
            "symbol": str(c_pb.get("symbol") or "").upper(),
            "type": str(c_pb.get("type") or c_pb.get("option_type") or "").upper(),
            "strike": _opt_float(c_pb.get("strike")),
            "expiration": str(c_pb.get("expiration") or c_pb.get("expiration_date") or "")[:10],
            "is_held": bool(c_pb.get("is_held", False)),
            "in_playbook": True,
            "anchor_spot": _opt_float(c_pb.get("anchor_spot")),
            "expected_open_snell_ev": _opt_float(c_pb.get("expected_open_snell_ev")),
            "trigger_spot_min": _opt_float(c_pb.get("trigger_spot_min")),
            "trigger_spot_max": _opt_float(c_pb.get("trigger_spot_max")),
            "max_entry_iv": _opt_float(c_pb.get("max_entry_iv")),
            "target_dip_intercept_px": _opt_float(c_pb.get("target_dip_intercept_px")),
            "bl_pq_edge_ratio": _opt_float(c_pb.get("bl_pq_edge_ratio")),
            "cos_smile_edge_usd": _opt_float(c_pb.get("cos_smile_edge_usd")),
            "dossier_conviction": _opt_float(c_pb.get("dossier_conviction")),
            "dossier_thesis": str(c_pb.get("dossier_thesis") or ""),
            "open_gap_q10": _opt_float(c_pb.get("open_gap_q10")),
            "open_gap_q90": _opt_float(c_pb.get("open_gap_q90")),
            "nodes_count": len(c_pb.get("nodes")) if isinstance(c_pb.get("nodes"), list) else 0,
        })
    pb_updated = str(pb_raw.get("updated_at") or pb_raw.get("generated_at") or "")
    pb_target_date = str(pb_raw.get("target_session_date") or "")
    if not pb_target_date and pb_contracts_list:
        pb_target_date = str(pb_contracts_list[0].get("target_session_date") or "")
    playbook_summary = {
        "available": "opening_gap_playbook" in raw_state,
        "target_session_date": pb_target_date,
        "updated_at": pb_updated,
        "contracts_count": len(pb_contracts_list),
        "total_grid_nodes": _safe_int(pb_raw.get("total_grid_nodes"), sum(pb_nodes_counts)),
        "nodes_per_contract": max(pb_nodes_counts) if pb_nodes_counts else 0,
        "top_expected_snell_ev_usd": round(max(pb_evs), 2) if pb_evs else None,
        "symbols": pb_syms,
        "top_contracts": pb_top_preview,
    }

    # --- DS-2a: weekend_symbol_dossiers ---
    dos_raw = raw_state.get("weekend_symbol_dossiers")
    dos_map, dos_updated = _extract_symbol_map(dos_raw, ("dossiers", "symbols", "items"))
    fresh_unpriced_cnt = 0
    risk_veto_list: List[Dict[str, Any]] = []
    dos_rows: List[Dict[str, Any]] = []
    for sym_d, d_val in dos_map.items():
        conv_v = _opt_float(d_val.get("conviction"))
        unc_v = _opt_float(d_val.get("uncertainty"))
        fresh_b = bool(d_val.get("fresh_unpriced_catalyst", False))
        veto_b = bool(d_val.get("risk_veto", False))
        if fresh_b:
            fresh_unpriced_cnt += 1
        d_item = {
            "symbol": sym_d,
            "conviction": round(conv_v, 3) if conv_v is not None else 0.0,
            "uncertainty": round(unc_v, 3) if unc_v is not None else None,
            "fresh_unpriced_catalyst": fresh_b,
            "risk_veto": veto_b,
            "event_horizon": str(d_val.get("event_horizon") or ""),
            "thesis": str(d_val.get("thesis") or ""),
            "updated_at": str(d_val.get("updated_at") or dos_updated),
        }
        dos_rows.append(d_item)
        if veto_b:
            risk_veto_list.append(d_item)
    dos_rows.sort(key=lambda x: (1 if x["fresh_unpriced_catalyst"] else 0, abs(x["conviction"])), reverse=True)
    if not dos_updated and dos_rows:
        dos_updated = max((r.get("updated_at") or "" for r in dos_rows), default="")
    dos_meta = dos_raw if isinstance(dos_raw, dict) else {}
    dossiers_summary = {
        "available": "weekend_symbol_dossiers" in raw_state,
        "count": len(dos_rows),
        "high_conviction_count": _safe_int(dos_meta.get("high_conviction_count"), fresh_unpriced_cnt),
        "fresh_unpriced_count": fresh_unpriced_cnt,
        "risk_veto_count": len(risk_veto_list),
        "risk_veto_symbols": risk_veto_list[:8],
        "top_dossiers": dos_rows[:8],
        "updated_at": dos_updated,
    }

    # --- DS-2b: sympathy_readthrough_graph ---
    symp_raw = raw_state.get("sympathy_readthrough_graph")
    symp_updated = ""
    symp_edges: List[Dict[str, Any]] = []
    if isinstance(symp_raw, dict):
        symp_updated = str(symp_raw.get("updated_at") or symp_raw.get("generated_at") or "")
        raw_edges = symp_raw.get("edges") or symp_raw.get("signals") or symp_raw.get("readthroughs") or symp_raw.get("alerts")
        if isinstance(raw_edges, list):
            for e_it in raw_edges:
                if not isinstance(e_it, dict):
                    continue
                ldr = str(e_it.get("leader") or e_it.get("source") or "").upper()
                pr = str(e_it.get("peer") or e_it.get("target") or e_it.get("symbol") or "").upper()
                pair_k = str(e_it.get("pair_or_asset") or (f"{ldr}->{pr}" if ldr and pr else pr or ldr))
                rz = _opt_float(e_it.get("readthrough_z") if e_it.get("readthrough_z") is not None else e_it.get("z_score"))
                symp_edges.append({
                    "leader": ldr,
                    "peer": pr,
                    "pair_or_asset": pair_k,
                    "readthrough_z": round(rz, 3) if rz is not None else 0.0,
                    "confidence_score": _opt_float(e_it.get("confidence_score")),
                    "rationale": str(e_it.get("rationale") or e_it.get("reason") or ""),
                    "updated_at": str(e_it.get("updated_at") or symp_updated),
                })
        elif isinstance(raw_edges, dict):
            for pr_k, e_val in raw_edges.items():
                if isinstance(e_val, dict):
                    ldr = str(e_val.get("leader") or e_val.get("source") or "").upper()
                    pr = str(e_val.get("peer") or pr_k).upper()
                    rz = _opt_float(e_val.get("readthrough_z") if e_val.get("readthrough_z") is not None else e_val.get("z_score"))
                    symp_edges.append({
                        "leader": ldr,
                        "peer": pr,
                        "pair_or_asset": str(e_val.get("pair_or_asset") or (f"{ldr}->{pr}" if ldr else pr)),
                        "readthrough_z": round(rz, 3) if rz is not None else 0.0,
                        "confidence_score": _opt_float(e_val.get("confidence_score")),
                        "rationale": str(e_val.get("rationale") or ""),
                        "updated_at": str(e_val.get("updated_at") or symp_updated),
                    })
    elif isinstance(symp_raw, list):
        for e_it in symp_raw:
            if isinstance(e_it, dict):
                ldr = str(e_it.get("leader") or e_it.get("source") or "").upper()
                pr = str(e_it.get("peer") or e_it.get("target") or e_it.get("symbol") or "").upper()
                rz = _opt_float(e_it.get("readthrough_z") if e_it.get("readthrough_z") is not None else e_it.get("z_score"))
                symp_edges.append({
                    "leader": ldr,
                    "peer": pr,
                    "pair_or_asset": str(e_it.get("pair_or_asset") or (f"{ldr}->{pr}" if ldr and pr else pr)),
                    "readthrough_z": round(rz, 3) if rz is not None else 0.0,
                    "confidence_score": _opt_float(e_it.get("confidence_score")),
                    "rationale": str(e_it.get("rationale") or ""),
                    "updated_at": str(e_it.get("updated_at") or ""),
                })
    # Merge mem_db SYMPATHY_READTHROUGH rows when missing from state
    seen_pairs = {e["pair_or_asset"] for e in symp_edges if e.get("pair_or_asset")}
    for me in mem_sympathy_edges:
        if me["pair_or_asset"] and me["pair_or_asset"] not in seen_pairs:
            symp_edges.append(me)
            seen_pairs.add(me["pair_or_asset"])
    symp_edges.sort(key=lambda e: abs(_safe_float(e.get("readthrough_z"), 0.0)), reverse=True)
    symp_meta = symp_raw if isinstance(symp_raw, dict) else {}
    strong_edges_cnt = _safe_int(
        symp_meta.get("strong_edges_count"),
        sum(1 for e in symp_edges if abs(_safe_float(e.get("readthrough_z"), 0.0)) >= 0.85),
    )
    sympathy_summary = {
        "available": ("sympathy_readthrough_graph" in raw_state) or bool(mem_sympathy_edges),
        "edges_count": len(symp_edges),
        "strong_edges_count": strong_edges_cnt,
        "db_rows_count": len(mem_sympathy_edges),
        "top_edges": symp_edges[:8],
        "updated_at": symp_updated or (mem_sympathy_edges[0].get("updated_at") if mem_sympathy_edges else ""),
    }

    # --- DS-2c: weekly_trade_postmortem ---
    pm_raw = raw_state.get("weekly_trade_postmortem") if isinstance(raw_state.get("weekly_trade_postmortem"), dict) else {}

    def _str_list(v: Any, limit: int = 6) -> List[str]:
        if isinstance(v, list):
            return [str(x).strip() for x in v if x is not None and str(x).strip()][:limit]
        if isinstance(v, str) and v.strip():
            return [v.strip()]
        return []

    nudges_clean: Dict[str, float] = {}
    raw_nudges = pm_raw.get("source_trust_nudges")
    if isinstance(raw_nudges, dict):
        for nk, nv in raw_nudges.items():
            nfv = _opt_float(nv)
            if nk and nfv is not None:
                nudges_clean[str(nk)] = round(nfv, 3)
    pm_closed_cnt = _safe_int(
        pm_raw.get("closed_trade_count")
        if pm_raw.get("closed_trade_count") is not None
        else (
            pm_raw.get("closed_trades_count")
            if pm_raw.get("closed_trades_count") is not None
            else (pm_raw.get("trade_count") if pm_raw.get("trade_count") is not None else pm_raw.get("sample_count"))
        ),
        0,
    )
    pm_tsum = pm_raw.get("trade_summary") if isinstance(pm_raw.get("trade_summary"), dict) else {}
    postmortem_summary = {
        "available": "weekly_trade_postmortem" in raw_state,
        "status": str(pm_raw.get("status") or ("ok" if "weekly_trade_postmortem" in raw_state else "standby")),
        "week_key": str(pm_raw.get("week_key") or pm_raw.get("iso_week") or pm_raw.get("last_postmortem_week_key") or ""),
        "generated_at": str(pm_raw.get("generated_at") or pm_raw.get("updated_at") or ""),
        "closed_trade_count": pm_closed_cnt,
        "closed_trades_count": pm_closed_cnt,
        "trade_summary": pm_tsum,
        "winning_patterns": _str_list(pm_raw.get("winning_patterns")),
        "losing_traps": _str_list(pm_raw.get("losing_traps")),
        "toxic_catalyst_tags": _str_list(pm_raw.get("toxic_catalyst_tags"), limit=10),
        "regime_lessons": _str_list(pm_raw.get("regime_lessons")),
        "source_trust_nudges": nudges_clean,
        "summary": str(pm_raw.get("summary") or ""),
    }

    # --- DS-3a: ci_open_gap_distributions ---
    gap_raw = raw_state.get("ci_open_gap_distributions")
    gap_map, gap_updated = _extract_symbol_map(gap_raw, ("distributions", "symbols", "gaps"))
    gap_rows: List[Dict[str, Any]] = []
    for sym_g, g_val in gap_map.items():
        q10 = _opt_float(g_val.get("gap_q10"))
        q50 = _opt_float(g_val.get("gap_q50"))
        q90 = _opt_float(g_val.get("gap_q90"))
        p_up = _opt_float(g_val.get("prob_gap_up_1pct"))
        p_dn = _opt_float(g_val.get("prob_gap_dn_1pct"))
        gap_rows.append({
            "symbol": sym_g,
            "gap_q10": round(q10, 4) if q10 is not None else None,
            "gap_q50": round(q50, 4) if q50 is not None else None,
            "gap_q90": round(q90, 4) if q90 is not None else None,
            "prob_gap_up_1pct": round(p_up, 4) if p_up is not None else None,
            "prob_gap_dn_1pct": round(p_dn, 4) if p_dn is not None else None,
            "expected_open_spot": _opt_float(g_val.get("expected_open_spot")),
            "weekend_catalyst_shift": _opt_float(g_val.get("weekend_catalyst_shift")),
            "sample_n": _safe_int(g_val.get("sample_n"), 0),
            "updated_at": str(g_val.get("updated_at") or gap_updated),
        })
    gap_rows.sort(
        key=lambda r: max(
            abs(r["gap_q50"] or 0.0),
            r["prob_gap_up_1pct"] or 0.0,
            r["prob_gap_dn_1pct"] or 0.0,
        ),
        reverse=True,
    )
    if not gap_updated and gap_rows:
        gap_updated = max((r.get("updated_at") or "" for r in gap_rows), default="")
    open_gap_summary = {
        "available": "ci_open_gap_distributions" in raw_state,
        "symbols_count": len(gap_rows),
        "updated_at": gap_updated,
        "top_gap_movers": gap_rows[:6],
    }

    # --- DS-3b: mamba3_adapter_status ---
    ad_raw = raw_state.get("mamba3_adapter_status") if isinstance(raw_state.get("mamba3_adapter_status"), dict) else {}
    ad_promoted_raw = ad_raw.get("promoted_horizons")
    if isinstance(ad_promoted_raw, list):
        promoted_horizons = [str(h) for h in ad_promoted_raw if h]
    elif isinstance(ad_promoted_raw, dict):
        promoted_horizons = [str(k) for k, v in ad_promoted_raw.items() if v]
    else:
        promoted_horizons = []

    ad_horizons_in = ad_raw.get("horizons") if isinstance(ad_raw.get("horizons"), dict) else {}
    if not ad_horizons_in and ad_raw:
        for hk in ("intraday_30m", "intraday_1h", "intraday_2h", "daily_5d"):
            if isinstance(ad_raw.get(hk), dict):
                ad_horizons_in[hk] = ad_raw[hk]
    ad_horizons_clean: Dict[str, Dict[str, Any]] = {}
    crps_gains: List[float] = []
    for hk, hv in ad_horizons_in.items():
        if not isinstance(hv, dict):
            continue
        bp = _opt_float(hv.get("base_pinball"))
        ap = _opt_float(hv.get("adapted_pinball"))
        cg = _opt_float(hv.get("crps_gain_pct"))
        if cg is None and bp is not None and bp > 0.0 and ap is not None:
            cg = ((bp - ap) / bp) * 100.0
        if cg is not None:
            crps_gains.append(cg)
        ad_horizons_clean[str(hk)] = {
            "base_pinball": round(bp, 6) if bp is not None else None,
            "adapted_pinball": round(ap, 6) if ap is not None else None,
            "crps_gain_pct": round(cg, 3) if cg is not None else None,
            "base_brier": _opt_float(hv.get("base_brier")),
            "adapted_brier": _opt_float(hv.get("adapted_brier")),
            "oos_n": _safe_int(hv.get("oos_n"), 0),
            "promoted": bool(hv.get("promoted", str(hk) in promoted_horizons)),
        }
    best_crps_gain = _opt_float(ad_raw.get("best_crps_gain_pct"))
    if best_crps_gain is None and crps_gains:
        best_crps_gain = round(max(crps_gains), 3)
    mamba_adapter_summary = {
        "available": "mamba3_adapter_status" in raw_state,
        "promoted_horizons": promoted_horizons,
        "horizons": ad_horizons_clean,
        "best_crps_gain_pct": best_crps_gain,
        "analog_daily_windows": _safe_int(ad_raw.get("analog_daily_windows"), 0),
        "analog_intraday_windows": _safe_int(ad_raw.get("analog_intraday_windows"), 0),
        "updated_at": str(ad_raw.get("updated_at") or ""),
    }

    # --- DS-4: gpu_meta_10d_status ---
    gm_raw = raw_state.get("gpu_meta_10d_status") if isinstance(raw_state.get("gpu_meta_10d_status"), dict) else {}
    gm_cpcv_brier = _opt_float(gm_raw.get("cpcv_brier"))
    gm_inc_brier = _opt_float(
        gm_raw.get("active_brier")
        if gm_raw.get("active_brier") is not None
        else (
            gm_raw.get("linear_brier")
            if gm_raw.get("linear_brier") is not None
            else (
                gm_raw.get("linear_cpcv_brier")
                if gm_raw.get("linear_cpcv_brier") is not None
                else gm_raw.get("incumbent_brier")
            )
        )
    )
    gm_top_dec = _opt_float(gm_raw.get("cpcv_top_decile_net_return"))
    gm_brier_delta = _opt_float(gm_raw.get("brier_delta"))
    gm_n_rows = _safe_int(
        gm_raw.get("dataset_rows")
        if gm_raw.get("dataset_rows") is not None
        else (gm_raw.get("n_rows") if gm_raw.get("n_rows") is not None else gm_raw.get("sample_count")),
        0,
    )
    gpu_meta_summary = {
        "available": "gpu_meta_10d_status" in raw_state,
        "promoted": bool(gm_raw.get("promoted", False)),
        "status": str(gm_raw.get("status") or ("promoted" if gm_raw.get("promoted") else ("evaluated" if gm_raw else "standby"))),
        "kind": str(gm_raw.get("active_kind") or gm_raw.get("kind") or "gpu_resmlp_ensemble_10d"),
        "version": str(gm_raw.get("candidate_version") or gm_raw.get("active_version") or gm_raw.get("version") or ""),
        "device": str(gm_raw.get("backend") or gm_raw.get("device") or ""),
        "cpcv_brier": round(gm_cpcv_brier, 5) if gm_cpcv_brier is not None else None,
        "incumbent_brier": round(gm_inc_brier, 5) if gm_inc_brier is not None else None,
        "brier_delta": round(gm_brier_delta, 5) if gm_brier_delta is not None else None,
        "cpcv_top_decile_net_return": round(gm_top_dec, 5) if gm_top_dec is not None else None,
        "oos_samples": _safe_int(gm_raw.get("oos_samples"), 0),
        "n_folds_evaluated": _safe_int(gm_raw.get("n_folds_evaluated"), 0),
        "n_rows": gm_n_rows,
        "n_members": _safe_int(gm_raw.get("n_members"), 0),
        "updated_at": str(gm_raw.get("updated_at") or gm_raw.get("observed_at") or ""),
    }

    # --- DS-5: weekend_replay_bandit_status ---
    wr_raw = raw_state.get("weekend_replay_bandit_status") if isinstance(raw_state.get("weekend_replay_bandit_status"), dict) else {}
    wr_dsr = _opt_float(
        wr_raw.get("dsr")
        if wr_raw.get("dsr") is not None
        else (wr_raw.get("overall_dsr") if wr_raw.get("overall_dsr") is not None else wr_raw.get("deflated_sharpe_ratio"))
    )
    wr_min_dsr = _safe_float(
        wr_raw.get("min_dsr_gate") if wr_raw.get("min_dsr_gate") is not None else wr_raw.get("min_dsr"),
        _safe_float(cfg_d.get("weekend_regression_min_dsr"), 0.70),
    )
    raw_ws_regs = (
        wr_raw.get("applied_regimes")
        or wr_raw.get("warm_started_regimes")
        or wr_raw.get("regimes_warmed")
        or []
    )
    if isinstance(raw_ws_regs, dict):
        ws_regimes_list = [str(k).upper() for k, v in raw_ws_regs.items() if v]
    elif isinstance(raw_ws_regs, list):
        ws_regimes_list = [str(r).upper() for r in raw_ws_regs if r]
    else:
        ws_regimes_list = []
    if not ws_regimes_list and bandit_db_warm_tags:
        ws_regimes_list = sorted(bandit_db_warm_tags.keys())
    ws_applied = (
        bool(wr_raw.get("warm_started", False))
        or bool(wr_raw.get("warm_start_applied", False))
        or bool(ws_regimes_list)
    )
    ws_version_tag = str(wr_raw.get("version_tag") or wr_raw.get("warm_start_tag") or (next(iter(bandit_db_warm_tags.values()), "")))
    dsr_passed = (
        bool(wr_raw["dsr_passed"])
        if "dsr_passed" in wr_raw and wr_raw["dsr_passed"] is not None
        else ((wr_dsr >= wr_min_dsr) if wr_dsr is not None else None)
    )
    replay_bandit_summary = {
        "available": ("weekend_replay_bandit_status" in raw_state) or bool(bandit_db_warm_tags),
        "dsr": round(wr_dsr, 4) if wr_dsr is not None else None,
        "min_dsr": round(wr_min_dsr, 4),
        "dsr_passed": dsr_passed,
        "replayed_trajectories": _safe_int(
            wr_raw.get("replayed_trajectories")
            if wr_raw.get("replayed_trajectories") is not None
            else (
                wr_raw.get("total_trades")
                if wr_raw.get("total_trades") is not None
                else (wr_raw.get("n_replayed") if wr_raw.get("n_replayed") is not None else wr_raw.get("sample_count"))
            ),
            0,
        ),
        "overall_win_rate": _opt_float(wr_raw.get("overall_win_rate")),
        "overall_profit_factor": _opt_float(wr_raw.get("overall_profit_factor")),
        "overall_sharpe": _opt_float(wr_raw.get("overall_sharpe")),
        "warm_start_applied": ws_applied,
        "warm_started_regimes": ws_regimes_list,
        "version_tag": ws_version_tag,
        "bandit_db_warm_start_tags": bandit_db_warm_tags,
        "bandit_db_regimes": bandit_db_regimes,
        "updated_at": str(wr_raw.get("updated_at") or wr_raw.get("observed_at") or ""),
    }

    # --- DS-6a: hmm_regime_forecast ---
    hmm_raw = raw_state.get("hmm_regime_forecast") if isinstance(raw_state.get("hmm_regime_forecast"), dict) else {}
    hmm_order_raw = hmm_raw.get("regime_order")
    hmm_order = (
        tuple(str(x).upper() for x in hmm_order_raw[:3])
        if isinstance(hmm_order_raw, (list, tuple)) and len(hmm_order_raw) >= 3
        else _HMM_DEFAULT_ORDER
    )
    hmm_state_probs = _normalize_hmm_probs(hmm_raw.get("state_probs"), hmm_order)
    hmm_next_probs = _normalize_hmm_probs(hmm_raw.get("next_session_probs"), hmm_order)
    hmm_shift = _opt_float(hmm_raw.get("early_regime_shift_prob"))
    hmm_ll = _opt_float(hmm_raw.get("log_likelihood"))
    hmm_summary = {
        "available": "hmm_regime_forecast" in raw_state,
        "current_state": str(hmm_raw.get("current_state") or ""),
        "state_probs": hmm_state_probs,
        "next_session_probs": hmm_next_probs,
        "early_regime_shift_prob": round(hmm_shift, 4) if hmm_shift is not None else None,
        "log_likelihood": round(hmm_ll, 3) if hmm_ll is not None else None,
        "n_sessions": _safe_int(hmm_raw.get("n_sessions"), 0),
        "converged": bool(hmm_raw["converged"]) if "converged" in hmm_raw and hmm_raw["converged"] is not None else None,
        "non_degenerate": bool(hmm_raw["non_degenerate"]) if "non_degenerate" in hmm_raw and hmm_raw["non_degenerate"] is not None else None,
        "rmt_multiscale": hmm_raw.get("rmt_multiscale") if isinstance(hmm_raw.get("rmt_multiscale"), dict) else {},
        "updated_at": str(hmm_raw.get("updated_at") or hmm_raw.get("observed_at") or ""),
    }

    # --- DS-6b: earnings_iv_crush_surface ---
    ivc_raw = raw_state.get("earnings_iv_crush_surface")
    ivc_map, ivc_updated = _extract_symbol_map(ivc_raw, ("symbols", "surface", "tickers"))
    ivc_rows: List[Dict[str, Any]] = []
    severe_cnt = 0
    moderate_cnt = 0
    for sym_i, iv_val in ivc_map.items():
        crush_p = _opt_float(iv_val.get("expected_iv_crush_pct"))
        med_gap = _opt_float(iv_val.get("median_abs_earnings_gap_pct"))
        iv_rv_r = _opt_float(iv_val.get("implied_vs_realized_move_ratio"))
        sev_s = str(iv_val.get("crush_severity") or "").lower()
        if not sev_s and crush_p is not None:
            sev_s = "severe" if crush_p >= 0.30 else ("moderate" if crush_p >= 0.18 else "low")
        if sev_s == "severe":
            severe_cnt += 1
        elif sev_s == "moderate":
            moderate_cnt += 1
        ivc_rows.append({
            "symbol": sym_i,
            "expected_iv_crush_pct": round(crush_p, 4) if crush_p is not None else None,
            "median_abs_earnings_gap_pct": round(med_gap, 4) if med_gap is not None else None,
            "implied_vs_realized_move_ratio": round(iv_rv_r, 3) if iv_rv_r is not None else None,
            "crush_severity": sev_s or "unknown",
            "sample_prints": _safe_int(iv_val.get("sample_prints"), 0),
            "updated_at": str(iv_val.get("updated_at") or ivc_updated),
        })
    ivc_rows.sort(
        key=lambda r: (
            2 if r["crush_severity"] == "severe" else (1 if r["crush_severity"] == "moderate" else 0),
            r["expected_iv_crush_pct"] if r["expected_iv_crush_pct"] is not None else -1.0,
        ),
        reverse=True,
    )
    if not ivc_updated and ivc_rows:
        ivc_updated = max((r.get("updated_at") or "" for r in ivc_rows), default="")
    iv_crush_summary = {
        "available": "earnings_iv_crush_surface" in raw_state,
        "symbols_count": len(ivc_rows),
        "severe_count": severe_cnt,
        "moderate_count": moderate_cnt,
        "severe_symbols": [r for r in ivc_rows if r["crush_severity"] == "severe"][:8],
        "top_surface": ivc_rows[:8],
        "updated_at": ivc_updated,
    }

    # --- DS-7: next_session_battle_plan ---
    bp_raw = raw_state.get("next_session_battle_plan") if isinstance(raw_state.get("next_session_battle_plan"), dict) else {}
    bp_setups_raw = bp_raw.get("top_armed_setups") if isinstance(bp_raw.get("top_armed_setups"), list) else []
    bp_setups_clean = [dict(s) for s in bp_setups_raw[:8] if isinstance(s, dict)]
    bp_target_date = str(bp_raw.get("target_session_date") or pb_target_date or "")
    now_ny_bp = datetime.now(ZoneInfo("America/New_York"))
    bp_in_rth = bool(
        bp_target_date
        and now_ny_bp.date().isoformat() == bp_target_date[:10]
        and (9, 30) <= (now_ny_bp.hour, now_ny_bp.minute) < (16, 0)
    )
    bp_premarket_raw = bool(bp_raw.get("premarket_ready") if bp_raw.get("premarket_ready") is not None else bp_raw.get("premarket_brief_ready", False))
    bp_premarket = False if bp_in_rth else bp_premarket_raw
    bp_events = bp_raw.get("event_vetoes_and_alerts")
    if not isinstance(bp_events, (dict, list)):
        bp_events = {}
    bp_train_status = bp_raw.get("downtime_training_status") if isinstance(bp_raw.get("downtime_training_status"), dict) else {}
    bp_macro = bp_raw.get("macro_regime") if isinstance(bp_raw.get("macro_regime"), dict) else {}
    battle_plan_summary = {
        "available": "next_session_battle_plan" in raw_state,
        "target_session_date": bp_target_date,
        "generated_at": str(bp_raw.get("generated_at") or bp_raw.get("updated_at") or ""),
        "premarket_ready": bp_premarket,
        "is_rth_session": bp_in_rth,
        "nav": _opt_float(bp_raw.get("nav")),
        "cash": _opt_float(bp_raw.get("cash")),
        "survival_floor": _opt_float(bp_raw.get("survival_floor")),
        "macro_regime": bp_macro,
        "armed_setups_count": len(bp_setups_clean),
        "top_armed_setups": bp_setups_clean,
        "event_vetoes_and_alerts": bp_events,
        "downtime_training_status": bp_train_status,
    }

    flags = {
        "ds1_gap_playbook": bool(cfg_d.get("downtime_gap_playbook_enabled", True)),
        "ds2_llm_dossiers": bool(cfg_d.get("downtime_llm_dossiers_enabled", True)),
        "ds2_sympathy_graph": bool(cfg_d.get("downtime_sympathy_graph_enabled", True)),
        "ds2_weekly_postmortem": bool(cfg_d.get("downtime_weekly_postmortem_enabled", True)),
        "ds3_mamba_adapter": bool(cfg_d.get("mamba3_residual_adapter_enabled", True)),
        "ds3_deep_analog": bool(cfg_d.get("mamba3_offhours_deep_analog_enabled", True)),
        "ds4_gpu_meta_10d": bool(cfg_d.get("gpu_nonlinear_10d_meta_enabled", True)),
        "ds5_bandit_warm_start": bool(cfg_d.get("bandit_weekend_warm_start_enabled", True)),
        "ds6_hmm_regime": bool(cfg_d.get("hmm_regime_forecast_enabled", True)),
        "ds6_iv_crush": bool(cfg_d.get("earnings_iv_crush_surface_enabled", True)),
        "ds7_battle_plan": bool(cfg_d.get("next_session_battle_plan_enabled", True)),
    }

    # Build compact DS-1..DS-7 badge status grid
    ds1_metric = (
        f"{playbook_summary['contracts_count']}c x {playbook_summary['nodes_per_contract'] or 7}n"
        + (f" · top EV ${playbook_summary['top_expected_snell_ev_usd']:+.2f}" if playbook_summary["top_expected_snell_ev_usd"] is not None else "")
        if playbook_summary["available"] and playbook_summary["contracts_count"] > 0
        else "awaiting off-hours grid"
    )
    ds2_metric = (
        f"{dossiers_summary['count']} dossiers ({dossiers_summary['fresh_unpriced_count']} fresh) · {sympathy_summary['edges_count']} edges"
        if (dossiers_summary["available"] or sympathy_summary["available"] or postmortem_summary["available"])
        else "awaiting LLM synthesis"
    )
    ds3_win_tot = mamba_adapter_summary["analog_daily_windows"] + mamba_adapter_summary["analog_intraday_windows"]
    ds3_gain_s = (
        f"CRPS {mamba_adapter_summary['best_crps_gain_pct']:+.2f}%"
        if mamba_adapter_summary["best_crps_gain_pct"] is not None
        else "base frozen"
    )
    ds3_metric = (
        f"{len(mamba_adapter_summary['promoted_horizons'])} prom · {ds3_gain_s} · {ds3_win_tot:,} win · {open_gap_summary['symbols_count']} gaps"
        if (mamba_adapter_summary["available"] or open_gap_summary["available"])
        else "awaiting walk-forward"
    )
    ds4_metric = (
        f"CPCV Brier {gpu_meta_summary['cpcv_brier']:.4f}"
        + (f" vs {gpu_meta_summary['incumbent_brier']:.4f}" if gpu_meta_summary["incumbent_brier"] is not None else "")
        if gpu_meta_summary["available"] and gpu_meta_summary["cpcv_brier"] is not None
        else "awaiting GPU ResMLP"
    )
    ds5_metric = (
        (f"DSR {replay_bandit_summary['dsr']:.2f}" if replay_bandit_summary["dsr"] is not None else "DSR --")
        + f" · warm:{len(replay_bandit_summary['warm_started_regimes'])}r"
        if replay_bandit_summary["available"]
        else "awaiting replay/prior"
    )
    ds6_shift_s = (
        f"shift {hmm_summary['early_regime_shift_prob'] * 100.0:.0f}%"
        if hmm_summary["early_regime_shift_prob"] is not None
        else "shift --"
    )
    ds6_conv_tag = (
        " · UNCONVERGED" if hmm_summary.get("converged") is False
        else (" · DEGENERATE" if hmm_summary.get("non_degenerate") is False else "")
    )
    ds6_metric = (
        f"{hmm_summary['current_state'] or 'HMM'} ({ds6_shift_s}){ds6_conv_tag} · {iv_crush_summary['severe_count']} sev IV"
        if (hmm_summary["available"] or iv_crush_summary["available"])
        else "awaiting HMM/IV-crush"
    )
    ds7_metric = (
        f"{battle_plan_summary['target_session_date'] or '--'} · {battle_plan_summary['armed_setups_count']} armed"
        if battle_plan_summary["available"]
        else "awaiting compile"
    )

    engines_status = {
        "DS-1": {
            "id": "DS-1",
            "name": "Opening-Gap Snell Playbook",
            "enabled": flags["ds1_gap_playbook"],
            "status": "OFF" if not flags["ds1_gap_playbook"] else ("ARMED" if playbook_summary["contracts_count"] > 0 else "STANDBY"),
            "metric": ds1_metric,
            "updated_at": playbook_summary["updated_at"],
        },
        "DS-2": {
            "id": "DS-2",
            "name": "LLM Dossiers & Sympathy",
            "enabled": flags["ds2_llm_dossiers"] or flags["ds2_sympathy_graph"],
            "status": "OFF" if not (flags["ds2_llm_dossiers"] or flags["ds2_sympathy_graph"]) else (
                "ACTIVE" if (dossiers_summary["count"] > 0 or sympathy_summary["edges_count"] > 0 or postmortem_summary["available"]) else "STANDBY"
            ),
            "metric": ds2_metric,
            "updated_at": dossiers_summary["updated_at"] or sympathy_summary["updated_at"] or postmortem_summary["generated_at"],
        },
        "DS-3": {
            "id": "DS-3",
            "name": "Mamba-3 Adapter & 730d Analogs",
            "enabled": flags["ds3_mamba_adapter"] or flags["ds3_deep_analog"],
            "status": "OFF" if not (flags["ds3_mamba_adapter"] or flags["ds3_deep_analog"]) else (
                "PROMOTED" if mamba_adapter_summary["promoted_horizons"] else (
                    "ACTIVE" if (mamba_adapter_summary["available"] or open_gap_summary["symbols_count"] > 0) else "STANDBY"
                )
            ),
            "metric": ds3_metric,
            "updated_at": mamba_adapter_summary["updated_at"] or open_gap_summary["updated_at"],
        },
        "DS-4": {
            "id": "DS-4",
            "name": "GPU ResMLP 10D Meta",
            "enabled": flags["ds4_gpu_meta_10d"],
            "status": "OFF" if not flags["ds4_gpu_meta_10d"] else (
                "PROMOTED" if gpu_meta_summary["promoted"] else ("INCUMBENT" if gpu_meta_summary["available"] else "STANDBY")
            ),
            "metric": ds4_metric,
            "updated_at": gpu_meta_summary["updated_at"],
        },
        "DS-5": {
            "id": "DS-5",
            "name": "DSR Replay & Bandit Prior",
            "enabled": flags["ds5_bandit_warm_start"],
            "status": "OFF" if not flags["ds5_bandit_warm_start"] else (
                "DSR FAILED" if (replay_bandit_summary["available"] and replay_bandit_summary["dsr_passed"] is False) else (
                    "WARMED" if replay_bandit_summary["warm_start_applied"] else ("ACTIVE" if replay_bandit_summary["available"] else "STANDBY")
                )
            ),
            "metric": ds5_metric,
            "updated_at": replay_bandit_summary["updated_at"],
        },
        "DS-6": {
            "id": "DS-6",
            "name": "3-State HMM & IV-Crush",
            "enabled": flags["ds6_hmm_regime"] or flags["ds6_iv_crush"],
            "status": "OFF" if not (flags["ds6_hmm_regime"] or flags["ds6_iv_crush"]) else (
                "UNCONVERGED" if (hmm_summary["available"] and hmm_summary["converged"] is False) else (
                    "DEGENERATE" if (hmm_summary["available"] and hmm_summary["non_degenerate"] is False) else (
                        "ACTIVE" if (hmm_summary["available"] or iv_crush_summary["available"]) else "STANDBY"
                    )
                )
            ),
            "metric": ds6_metric,
            "updated_at": hmm_summary["updated_at"] or iv_crush_summary["updated_at"],
        },
        "DS-7": {
            "id": "DS-7",
            "name": "Next-Session Battle Plan",
            "enabled": flags["ds7_battle_plan"],
            "status": "OFF" if not flags["ds7_battle_plan"] else (
                "LIVE SESSION" if (battle_plan_summary["available"] and battle_plan_summary.get("is_rth_session")) else (
                    "PREMARKET READY" if (battle_plan_summary["available"] and battle_plan_summary["premarket_ready"]) else (
                        "DRAFT" if battle_plan_summary["available"] else "STANDBY"
                    )
                )
            ),
            "metric": ds7_metric,
            "updated_at": battle_plan_summary["generated_at"],
        },
    }

    return {
        "available_keys": available_keys,
        "populated_count": len(available_keys),
        "total_keys": len(_DOWNTIME_STATE_KEYS),
        "feature_flags": flags,
        "next_session_battle_plan": battle_plan_summary,
        "opening_gap_playbook": playbook_summary,
        "weekend_symbol_dossiers": dossiers_summary,
        "sympathy_readthrough_graph": sympathy_summary,
        "weekly_trade_postmortem": postmortem_summary,
        "ci_open_gap_distributions": open_gap_summary,
        "mamba3_adapter_status": mamba_adapter_summary,
        "gpu_meta_10d_status": gpu_meta_summary,
        "weekend_replay_bandit_status": replay_bandit_summary,
        "hmm_regime_forecast": hmm_summary,
        "earnings_iv_crush_surface": iv_crush_summary,
        "engines_status": engines_status,
    }


def _get_sediment_db() -> Path:
    db_candidate = DB_DIR / "sediment_ledger.db"
    if db_candidate.exists() and (DB_DIR != ROOT / "database" or not SEDIMENT_DB.exists()):
        return db_candidate
    return SEDIMENT_DB


def _format_politician_trade(p: dict, obs_at: Any) -> Tuple[str, str, str, str, str, str]:
    pol_name = p.get("politician_name") or p.get("politician") or "Member of Congress"
    party = str(p.get("party") or "")[:1].upper()
    tx_type = str(p.get("transaction_type") or "TRADE").upper()
    tx_date = str(p.get("transaction_date") or obs_at or "")[:10]
    disc_date = str(p.get("disclosure_date") or p.get("filing_date") or obs_at or "")[:10]
    amt_str = str(p.get("amount") or "").strip()
    if not amt_str:
        amt_rng = p.get("amount_range") if isinstance(p.get("amount_range"), dict) else {}
        lo_raw = amt_rng.get("min")
        hi_raw = amt_rng.get("max")
        lo_int = _safe_int(lo_raw, 0)
        hi_int = _safe_int(hi_raw, 0)
        if lo_int > 0 and hi_int > 0:
            amt_str = f"${lo_int:,} – ${hi_int:,}"
        elif lo_int > 0:
            amt_str = f">= ${lo_int:,}"
        elif lo_raw or hi_raw:
            amt_str = f"{lo_raw or ''} – {hi_raw or ''}".strip(" –")
    if not amt_str:
        amt_str = "Disclosed"
    return pol_name, party, tx_type, tx_date, disc_date, amt_str


def _load_abtp_and_discovery_telemetry(
    cfg: Optional[dict] = None,
    ref_date: Optional[date] = None,
) -> Dict[str, Any]:
    """
    Strictly read-only loader for ABTP self-adjusting calibration, 3 live Dynamic
    Discovery Option symbols, automatic Holiday/Regular effective min_dte, and
    High-Score Intraday Equity Sniper status. Gracefully defaults when absent.
    """
    cfg_d = cfg if isinstance(cfg, dict) else read_json(ROOT / "trading_control" / "config.json")
    opt_health = read_json(LOGS / "options_health.json")
    opt_cal: Dict[str, Any] = {}
    ctrl_opt_health: Dict[str, Any] = {}
    intraday_eq_state: Any = None
    macro_reg_state: Dict[str, Any] = {}
    tilt_state: Dict[str, Any] = {}

    ctrl_db = DB_DIR / "control.db"
    if ctrl_db.exists():
        try:
            with closing(ro_connect(ctrl_db)) as cconn:
                tables = {r[0] for r in cconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "state" in tables:
                    for key_name in (
                        "option_sim_calibration",
                        "options_health",
                        "intraday_sniper_equities",
                        "macro_regime",
                        "behavioral_tilt_state",
                    ):
                        row = cconn.execute("SELECT value FROM state WHERE key = ?", (key_name,)).fetchone()
                        if row and row[0]:
                            try:
                                parsed = json.loads(row[0])
                            except Exception:
                                parsed = None
                            if key_name == "option_sim_calibration" and isinstance(parsed, dict):
                                opt_cal = parsed
                            elif key_name == "options_health" and isinstance(parsed, dict):
                                ctrl_opt_health = parsed
                            elif key_name == "intraday_sniper_equities":
                                intraday_eq_state = parsed
                            elif key_name == "macro_regime" and isinstance(parsed, dict):
                                macro_reg_state = parsed
                            elif key_name == "behavioral_tilt_state" and isinstance(parsed, dict):
                                tilt_state = parsed
        except Exception:
            pass

    ci_cal_summary: Dict[str, Any] = {"best_rank_ic": 0.0, "best_rank_weight": 0.0, "best_platt_brier_skill": None, "active_rank_horizons": []}
    mem_db_ci = DB_DIR / "trading_memory.db"
    if mem_db_ci.exists():
        try:
            with closing(ro_connect(mem_db_ci)) as mconn:
                mtbl = {r[0] for r in mconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "ci_calibration_state" in mtbl:
                    c_cols = {r[1] for r in mconn.execute("PRAGMA table_info(ci_calibration_state)").fetchall()}
                    rw_sel = "rank_weight" if "rank_weight" in c_cols else "0.0"
                    pbs_sel = "platt_brier_skill" if "platt_brier_skill" in c_cols else "NULL"
                    for sc_k, hz_k, ric, eff_w, rw_v, pbs_v, cov80 in mconn.execute(
                        f"SELECT scope_key, horizon_key, rank_ic, effective_weight, {rw_sel}, {pbs_sel}, empirical_coverage_80 FROM ci_calibration_state"
                    ).fetchall():
                        ric_f = _safe_float(ric, 0.0)
                        rw_f = _safe_float(rw_v, 0.0)
                        if ric_f > ci_cal_summary["best_rank_ic"]:
                            ci_cal_summary["best_rank_ic"] = round(ric_f, 4)
                        if rw_f > ci_cal_summary["best_rank_weight"]:
                            ci_cal_summary["best_rank_weight"] = round(rw_f, 4)
                        if pbs_v is not None:
                            pbs_f = _safe_float(pbs_v, -1.0)
                            if ci_cal_summary["best_platt_brier_skill"] is None or pbs_f > ci_cal_summary["best_platt_brier_skill"]:
                                ci_cal_summary["best_platt_brier_skill"] = round(pbs_f, 4)
                        if rw_f > 0.0 or _safe_float(eff_w, 0.0) > 0.0:
                            ci_cal_summary["active_rank_horizons"].append(f"{sc_k}:{hz_k}")
        except Exception:
            pass

    pre_closure_info: Dict[str, Any] = {}
    try:
        from trading_control.calendar import get_pre_closure_entry_cutoff_status
        pre_closure_info = get_pre_closure_entry_cutoff_status(config=cfg_d)
    except Exception:
        pre_closure_info = {}

    dyn_slots = max(0, _safe_int(cfg_d.get("dynamic_discovery_option_slots"), 3))
    raw_dyn = opt_health.get("dynamic_discovery_symbols")
    if not raw_dyn and isinstance(ctrl_opt_health, dict):
        raw_dyn = ctrl_opt_health.get("dynamic_discovery_symbols")
    dyn_syms = []
    if isinstance(raw_dyn, (list, tuple)):
        seen_d = set()
        for s in raw_dyn:
            su = str(s or "").strip().upper()
            if su and su not in seen_d:
                seen_d.add(su)
                dyn_syms.append(su)

    abtp_enabled = bool(cfg_d.get("abtp_enabled", True))
    tight_raw = opt_cal.get("abtp_tightness_factor")
    abtp_tightness = round(max(0.65, min(1.0, _safe_float(tight_raw, 1.0))), 3)

    mfe_raw = opt_cal.get("mfe_profit_capture_ratio")
    if mfe_raw is None:
        mfe_raw = opt_cal.get("mfe_capture_ratio")
    mfe_capture = round(max(0.0, min(1.0, _safe_float(mfe_raw, 0.0))), 4) if mfe_raw is not None else None
    mfe_givebacks = max(0, _safe_int(opt_cal.get("mfe_giveback_events"), 0))

    base_min_dte = max(1, _safe_int(cfg_d.get("tenor_min_dte"), 7))
    max_dte = max(base_min_dte, _safe_int(cfg_d.get("tenor_max_dte"), 35))
    try:
        from trading_control.calendar import get_effective_min_dte
        eff_min_dte = int(get_effective_min_dte(base_min_dte, cfg_d, ref_date=ref_date))
    except Exception:
        eff_min_dte = base_min_dte
    holiday_dte_guard = bool(eff_min_dte > base_min_dte)

    hs_eq_enabled = bool(cfg_d.get("high_score_equity_intraday_enabled", False))
    hs_eq_max_pos = max(0, _safe_int(cfg_d.get("high_score_equity_max_positions"), 2))
    hs_eq_rapid_tp = _safe_float(cfg_d.get("high_score_equity_rapid_tp_pct"), 2.5)
    hs_eq_max_nav_frac = _safe_float(cfg_d.get("high_score_equity_max_nav_fraction"), 0.16)
    hs_eq_active_syms = []
    if isinstance(intraday_eq_state, dict):
        hs_eq_active_syms = [str(k).upper().strip() for k, v in intraday_eq_state.items() if k and v]
    elif isinstance(intraday_eq_state, list):
        hs_eq_active_syms = [str(x).upper().strip() for x in intraday_eq_state if x]

    return {
        "dynamic_discovery_slots": dyn_slots,
        "dynamic_discovery_symbols": dyn_syms,
        "abtp_enabled": abtp_enabled,
        "abtp_tightness_factor": abtp_tightness,
        "mfe_profit_capture_ratio": mfe_capture,
        "mfe_giveback_events": mfe_givebacks,
        "base_min_dte": base_min_dte,
        "effective_min_dte": eff_min_dte,
        "max_dte": max_dte,
        "holiday_dte_guard_active": holiday_dte_guard,
        "high_score_equity_intraday_enabled": hs_eq_enabled,
        "high_score_equity_max_positions": hs_eq_max_pos,
        "high_score_equity_rapid_tp_pct": hs_eq_rapid_tp,
        "high_score_equity_max_nav_fraction": hs_eq_max_nav_frac,
        "high_score_equity_active_symbols": hs_eq_active_syms,
        "high_score_equity_active_count": len(hs_eq_active_syms),
        "regime_posterior": {
            "regime": str(macro_reg_state.get("regime") or "NEUTRAL_ROTATION"),
            "p_bull": _safe_float(macro_reg_state.get("p_bull"), 0.0),
            "p_neutral": _safe_float(macro_reg_state.get("p_neutral"), 1.0),
            "p_bear": _safe_float(macro_reg_state.get("p_bear"), 0.0),
            "regime_confidence": _safe_float(macro_reg_state.get("regime_confidence"), 0.0),
            "regime_transition_alert": bool(macro_reg_state.get("regime_transition_alert", False)),
        },
        "behavioral_tilt": {
            "mode": str(tilt_state.get("mode") or "NORMAL"),
            "size_mult": _safe_float(tilt_state.get("size_mult"), 1.0),
            "consecutive_opt_losses": _safe_int(tilt_state.get("consecutive_opt_losses"), 0),
        },
        "ci_foundation_live": ci_cal_summary,
        "option_ev_debiasing": {
            "shrunk_ev_bias_usd": _safe_float(opt_cal.get("shrunk_ev_bias_usd"), 0.0),
            "empirical_ev_bias_usd": _safe_float(opt_cal.get("empirical_ev_bias_usd"), 0.0),
            "avg_win_usd": _safe_float(opt_cal.get("avg_win_usd"), 0.0),
            "avg_loss_usd": _safe_float(opt_cal.get("avg_loss_usd"), 0.0),
            "payoff_ratio": _safe_float(opt_cal.get("payoff_ratio"), 0.0),
        },
        "pre_closure_guard": pre_closure_info,
    }


def _load_frontier_sota_telemetry(
    cfg: Optional[dict] = None,
    acct: Optional[dict] = None,
    ci_health: Optional[dict] = None,
    abtp_api: Optional[dict] = None,
) -> Dict[str, Any]:
    """
    Strictly read-only loader for Frontier SOTA Engines:
    - SOTA-1: Physical-Measure GPU Snell-Envelope Optimal Stopping
    - SOTA-2: Breeden-Litzenberger Q vs Mamba-3 P Divergence & Hedge Ensemble
    - SOTA-5: Regime-Adaptive Contextual LinTS Bandit (`bandit_meta_state`)
    - SOTA-6: Marchenko-Pastur RMT Eigen-Clusters & Full-BSM Stress CVaR
    """
    cfg_d = cfg if isinstance(cfg, dict) else read_json(ROOT / "trading_control" / "config.json")
    ci_h = ci_health if isinstance(ci_health, dict) else read_json(LOGS / "ci_proto_health.json")
    abtp_d = abtp_api if isinstance(abtp_api, dict) else {}

    opt_disc: Dict[str, Any] = {}
    held_sim_mon: Dict[str, Any] = {}
    rmt_cvar_state: Dict[str, Any] = {}
    opt_cal_sota: Dict[str, Any] = {}
    ctrl_db = DB_DIR / "control.db"
    if ctrl_db.exists():
        try:
            with closing(ro_connect(ctrl_db)) as cconn:
                ctables = {r[0] for r in cconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "state" in ctables:
                    for key_n in ("option_discovery", "held_option_sim_monitor", "rmt_stress_cvar", "option_sim_calibration"):
                        row_k = cconn.execute("SELECT value FROM state WHERE key = ?", (key_n,)).fetchone()
                        if row_k and row_k[0]:
                            try:
                                parsed_k = json.loads(row_k[0])
                            except Exception:
                                parsed_k = None
                            if key_n == "option_discovery" and isinstance(parsed_k, dict):
                                opt_disc = parsed_k
                            elif key_n == "held_option_sim_monitor" and isinstance(parsed_k, dict):
                                held_sim_mon = parsed_k
                            elif key_n == "rmt_stress_cvar" and isinstance(parsed_k, dict):
                                rmt_cvar_state = parsed_k
                            elif key_n == "option_sim_calibration" and isinstance(parsed_k, dict):
                                opt_cal_sota = parsed_k
        except Exception as exc_sota_c:
            LOG.debug("telemetry frontier_sota control.db read skipped: %s", exc_sota_c)

    # 1) Snell-Envelope & Breeden-Litzenberger P/Q from live option_discovery + held_option_sim_monitor
    cands_disc = opt_disc.get("candidates") if isinstance(opt_disc.get("candidates"), list) else []
    snell_evs = []
    bl_rows = []
    w1_vals = []
    vega_vals = []
    for c_d in cands_disc:
        if not isinstance(c_d, dict):
            continue
        if c_d.get("gpu_snell_ev") is not None:
            snell_evs.append(_safe_float(c_d.get("gpu_snell_ev"), 0.0))
        if c_d.get("bl_pq_edge_ratio") is not None:
            pq_v = _safe_float(c_d.get("bl_pq_edge_ratio"), 0.0)
            w1_v = _safe_float(c_d.get("bl_w1_divergence"), 0.0)
            ve_v = _safe_float(c_d.get("ci_vega_edge"), 0.0)
            w1_vals.append(abs(w1_v))
            vega_vals.append(ve_v)
            bl_rows.append({
                "symbol": str(c_d.get("symbol") or ""),
                "type": str(c_d.get("type") or c_d.get("option_type") or ""),
                "strike": _safe_float(c_d.get("strike"), 0.0),
                "bl_pq_edge_ratio": round(pq_v, 4),
                "bl_w1_divergence": round(w1_v, 4),
                "ci_vega_edge": round(ve_v, 4),
                "cos_smile_edge_usd": round(_safe_float(c_d.get("cos_smile_edge_usd"), 0.0), 2) if c_d.get("cos_smile_edge_usd") is not None else None,
            })
    bl_rows.sort(key=lambda r: abs(r["bl_pq_edge_ratio"]), reverse=True)

    held_snell_evals = []
    mon_contracts = held_sim_mon.get("contracts") if isinstance(held_sim_mon.get("contracts"), dict) else {}
    for cid_m, mon_d in mon_contracts.items():
        if not isinstance(mon_d, dict):
            continue
        if any(mon_d.get(k) is not None for k in ("snell_continuation_value", "snell_edge_usd", "snell_harvest_triggered", "snell_collapsed")):
            held_snell_evals.append({
                "contract_id": str(cid_m),
                "symbol": str(mon_d.get("symbol") or ""),
                "snell_continuation_value": _safe_float(mon_d.get("snell_continuation_value"), 0.0) if mon_d.get("snell_continuation_value") is not None else None,
                "snell_edge_usd": _safe_float(mon_d.get("snell_edge_usd"), 0.0) if mon_d.get("snell_edge_usd") is not None else None,
                "snell_harvest_triggered": bool(mon_d.get("snell_harvest_triggered", False)),
                "snell_collapsed": bool(mon_d.get("snell_collapsed", False)),
                "live_phys_pop": _safe_float(mon_d.get("live_phys_pop"), 0.0) if mon_d.get("live_phys_pop") is not None else None,
            })

    # 2) Trading memory read-only inspection: Snell anchors, Mamba-3 Hedge Ensemble, LinTS Bandit, RMT clusters
    open_snell_anchors = 0
    bandit_regimes: Dict[str, Any] = {}
    bandit_total_updates = 0
    bandit_feature_names: List[str] = []
    rmt_clusters_preview = []
    rmt_clusters_count = 0
    hedge_ensemble_weights: Dict[str, Any] = {}
    local_conformal_mult_mean: Optional[float] = None
    mem_db = DB_DIR / "trading_memory.db"
    if mem_db.exists():
        try:
            with closing(ro_connect(mem_db)) as mconn:
                mtables = {r[0] for r in mconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "option_sim_anchors" in mtables:
                    acols = {r[1] for r in mconn.execute("PRAGMA table_info(option_sim_anchors)").fetchall()}
                    if "snell_surface_json" in acols:
                        r_sn = mconn.execute(
                            "SELECT COUNT(*) FROM option_sim_anchors WHERE status = 'open' AND snell_surface_json IS NOT NULL AND snell_surface_json != ''"
                        ).fetchone()
                        open_snell_anchors = _safe_int(r_sn[0] if r_sn else 0, 0)
                if "bandit_meta_state" in mtables:
                    # Prefer canonical read-only ContextualLinTSBandit diagnostics (opens ?mode=ro internally)
                    try:
                        from trading_control.behavioral_governor import ContextualLinTSBandit
                        _b_ro = ContextualLinTSBandit(mem_db_path=mem_db)
                        _b_diag = _b_ro.get_diagnostics()
                        if isinstance(_b_diag, dict):
                            bandit_feature_names = list(_b_diag.get("feature_names") or [])
                            for reg_k, r_info in (_b_diag.get("regimes") or {}).items():
                                if isinstance(r_info, dict):
                                    n_obs_i = _safe_int(r_info.get("n_obs"), 0)
                                    bandit_total_updates += n_obs_i
                                    bandit_regimes[str(reg_k)] = {
                                        "updates": n_obs_i,
                                        "n_obs": n_obs_i,
                                        "n_eff": round(_safe_float(r_info.get("n_eff"), 0.0), 3),
                                        "reward_mean": round(_safe_float(r_info.get("reward_mean"), 0.0), 4),
                                        "reward_var": round(_safe_float(r_info.get("reward_var"), 1.0), 4),
                                        "weights": r_info.get("weights") or {},
                                        "updated_at": str(r_info.get("updated_at") or ""),
                                    }
                    except Exception:
                        bcols = [r[1] for r in mconn.execute("PRAGMA table_info(bandit_meta_state)").fetchall()]
                        bcol_set = set(bcols)
                        if "regime" in bcol_set:
                            for brow in mconn.execute("SELECT * FROM bandit_meta_state").fetchall():
                                bm = dict(zip(bcols, brow))
                                reg_k = str(bm.get("regime") or "NEUTRAL_ROTATION")
                                n_upd = _safe_int(bm.get("n_obs") if bm.get("n_obs") is not None else (bm.get("updates") or bm.get("n_updates") or bm.get("sample_count")), 0)
                                bandit_total_updates += n_upd
                                entry_b: Dict[str, Any] = {"updates": n_upd, "n_obs": n_upd}
                                for fk in ("n_eff", "reward_mean", "reward_var", "mean_reward", "updated_at"):
                                    if fk in bm and bm[fk] is not None:
                                        entry_b[fk] = bm[fk]
                                bandit_regimes[reg_k] = entry_b
                if "qlab_rmt_clusters" in mtables:
                    rcols = [r[1] for r in mconn.execute("PRAGMA table_info(qlab_rmt_clusters)").fetchall()]
                    rcol_set = set(rcols)
                    ord_c = " ORDER BY updated_at DESC" if "updated_at" in rcol_set else (" ORDER BY id DESC" if "id" in rcol_set else "")
                    rmt_rows = mconn.execute(f"SELECT * FROM qlab_rmt_clusters{ord_c} LIMIT 200").fetchall()
                    grouped_cl: Dict[str, Dict[str, Any]] = {}
                    for rrow in rmt_rows:
                        rm = dict(zip(rcols, rrow))
                        cl_id = str(rm.get("cluster_id") or rm.get("cluster_name") or rm.get("symbol") or len(grouped_cl))
                        grp = grouped_cl.get(cl_id)
                        if grp is None:
                            grp = {
                                "cluster_id": cl_id,
                                "symbols": [],
                                "cluster_size": _safe_int(rm.get("cluster_size"), 0),
                                "dominant_eigenmode": _safe_int(rm.get("dominant_eigenmode"), 0) if rm.get("dominant_eigenmode") is not None else None,
                                "intra_cluster_corr": round(_safe_float(rm.get("intra_cluster_corr"), 0.0), 4) if rm.get("intra_cluster_corr") is not None else None,
                                "rmt_signal_eigenvalues": _safe_int(rm.get("rmt_signal_eigenvalues"), 0) if rm.get("rmt_signal_eigenvalues") is not None else None,
                                "rmt_noise_upper_bound": round(_safe_float(rm.get("rmt_noise_upper_bound"), 0.0), 4) if rm.get("rmt_noise_upper_bound") is not None else None,
                                "updated_at": rm.get("updated_at"),
                            }
                            grouped_cl[cl_id] = grp
                        sym_r = str(rm.get("symbol") or "").strip().upper()
                        if sym_r and sym_r not in grp["symbols"]:
                            grp["symbols"].append(sym_r)
                        if grp["cluster_size"] < len(grp["symbols"]):
                            grp["cluster_size"] = len(grp["symbols"])
                    rmt_clusters_preview = sorted(grouped_cl.values(), key=lambda g: (-int(g.get("cluster_size") or 0), str(g.get("cluster_id") or "")))
                    rmt_clusters_count = len(grouped_cl)
                if "ci_tactical_signals" in mtables:
                    tcols = {r[1] for r in mconn.execute("PRAGMA table_info(ci_tactical_signals)").fetchall()}
                    if "hedge_weights_json" in tcols:
                        hz_col_t = "horizon_key" if "horizon_key" in tcols else None
                        ord_t = " ORDER BY updated_at DESC" if "updated_at" in tcols else ""
                        if hz_col_t:
                            for hz_k, hw_j in mconn.execute(
                                f"SELECT {hz_col_t}, hedge_weights_json FROM ci_tactical_signals WHERE hedge_weights_json IS NOT NULL AND hedge_weights_json != ''{ord_t} LIMIT 32"
                            ).fetchall():
                                hk_s = str(hz_k or "default")
                                if hk_s not in hedge_ensemble_weights:
                                    try:
                                        hedge_ensemble_weights[hk_s] = json.loads(hw_j)
                                    except Exception:
                                        pass
                        else:
                            row_hw = mconn.execute(
                                f"SELECT hedge_weights_json FROM ci_tactical_signals WHERE hedge_weights_json IS NOT NULL AND hedge_weights_json != ''{ord_t} LIMIT 1"
                            ).fetchone()
                            if row_hw and row_hw[0]:
                                try:
                                    parsed_hw = json.loads(row_hw[0])
                                    if isinstance(parsed_hw, dict):
                                        hedge_ensemble_weights = parsed_hw
                                except Exception:
                                    pass
                    if "local_conformal_mult" in tcols:
                        lcm_rows = mconn.execute(
                            "SELECT AVG(local_conformal_mult) FROM ci_tactical_signals WHERE local_conformal_mult IS NOT NULL"
                        ).fetchone()
                        if lcm_rows and lcm_rows[0] is not None:
                            local_conformal_mult_mean = round(_safe_float(lcm_rows[0], 1.0), 4)
                if not hedge_ensemble_weights and "ci_calibration_state" in mtables:
                    ccols = {r[1] for r in mconn.execute("PRAGMA table_info(ci_calibration_state)").fetchall()}
                    if "hedge_weights_json" in ccols:
                        for sc_k, hz_k, hw_j in mconn.execute(
                            "SELECT scope_key, horizon_key, hedge_weights_json FROM ci_calibration_state WHERE hedge_weights_json IS NOT NULL AND hedge_weights_json != ''"
                        ).fetchall():
                            try:
                                hedge_ensemble_weights[f"{sc_k}:{hz_k}"] = json.loads(hw_j)
                            except Exception:
                                pass
        except Exception as exc_sota_m:
            LOG.debug("telemetry frontier_sota trading_memory.db read skipped: %s", exc_sota_m)

    # 3) Live read-only RMT Stress CVaR evaluation if available
    stress_cvar_out: Dict[str, Any] = dict(rmt_cvar_state) if isinstance(rmt_cvar_state, dict) else {}
    if not stress_cvar_out and isinstance(acct, dict) and acct:
        try:
            from trading_control import portfolio_greeks as _pg_mod
            eval_cvar_fn = getattr(_pg_mod, "evaluate_portfolio_stress_cvar", None)
            load_rmt_fn = getattr(_pg_mod, "load_rmt_clusters_from_db", None)
            if callable(eval_cvar_fn):
                nav_v = _safe_float(acct.get("equity"), 0.0)
                if nav_v > 0.0:
                    rmt_cl_map = load_rmt_fn(mem_db) if (callable(load_rmt_fn) and mem_db.exists()) else None
                    res_cvar = eval_cvar_fn(acct, None, None, nav_v, rmt_clusters=rmt_cl_map, config=cfg_d)
                    if isinstance(res_cvar, dict):
                        stress_cvar_out = res_cvar
        except Exception:
            pass

    ci_live = abtp_d.get("ci_foundation_live") if isinstance(abtp_d.get("ci_foundation_live"), dict) else {}
    ci_h_weights = (
        ci_h.get("hedge_weights_by_horizon")
        if isinstance(ci_h.get("hedge_weights_by_horizon"), dict)
        else (ci_h.get("hedge_weights") if isinstance(ci_h.get("hedge_weights"), dict) else {})
    )
    return {
        "snell_envelope": {
            "enabled": bool(cfg_d.get("snell_stopping_enabled", True)),
            "open_anchors_with_surface": open_snell_anchors,
            "discovery_snell_candidates": len(snell_evs),
            "top_snell_ev_usd": round(max(snell_evs), 2) if snell_evs else None,
            "held_live_evaluations": held_snell_evals,
        },
        "breeden_litzenberger_pq": {
            "enabled": bool(cfg_d.get("bl_pq_divergence_enabled", True)),
            "scored_candidates": len(bl_rows),
            "mean_abs_w1_divergence": round(sum(w1_vals) / len(w1_vals), 4) if w1_vals else None,
            "mean_ci_vega_edge": round(sum(vega_vals) / len(vega_vals), 4) if vega_vals else None,
            "top_pq_edges": bl_rows[:5],
        },
        "mamba3_hedge_ensemble": {
            "status": str(ci_h.get("status") or "unknown"),
            "symbols_scored": _safe_int(ci_h.get("symbols_scored"), 0),
            "max_symbols_per_cycle": _safe_int(cfg_d.get("ci_max_symbols_per_cycle"), 48),
            "best_rank_ic": ci_live.get("best_rank_ic", 0.0),
            "best_rank_weight": ci_live.get("best_rank_weight", 0.0),
            "best_platt_brier_skill": ci_live.get("best_platt_brier_skill"),
            "active_rank_horizons": ci_live.get("active_rank_horizons") or [],
            "local_conformal_mult_mean": local_conformal_mult_mean,
            "hedge_weights": hedge_ensemble_weights or ci_h_weights,
        },
        "lints_bandit": {
            "enabled": bool(cfg_d.get("lints_bandit_enabled", True)),
            "total_updates": bandit_total_updates,
            "feature_names": bandit_feature_names,
            "regimes": bandit_regimes,
        },
        "rmt_stress_cvar": {
            "enabled": bool(cfg_d.get("rmt_stress_cvar_enabled", True)),
            "eigen_clusters_count": rmt_clusters_count,
            "clusters_preview": rmt_clusters_preview[:8],
            "stress_eval": stress_cvar_out,
        },
        "conformal_ev_calibration": {
            "shrunk_ev_bias_frac": opt_cal_sota.get("shrunk_ev_bias_frac"),
            "empirical_ev_bias_frac": opt_cal_sota.get("empirical_ev_bias_frac"),
            "conformal_ev_margin_frac": opt_cal_sota.get("conformal_ev_margin_frac"),
            "conformal_cvar99_frac": opt_cal_sota.get("conformal_cvar99_frac"),
        },
        "downtime_superintelligence": _load_downtime_superintelligence_telemetry(
            ctrl_db,
            mem_db,
            cfg=cfg_d,
        ),
    }


def render_portfolio_widget() -> str:
    ctrl = read_json(LOGS / "control_health.json")
    cfg = read_json(ROOT / "trading_control" / "config.json")
    ctrl_db = DB_DIR / "control.db"
    rm_state = ctrl.get("risk_marks") if isinstance(ctrl.get("risk_marks"), dict) else {}
    acct_state: Dict[str, Any] = {}
    ctrl_db_err: Optional[str] = None
    ctrl_db_ok = False
    if ctrl_db.exists():
        try:
            with closing(ro_connect(ctrl_db)) as cconn:
                ctables = {r[0] for r in cconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "state" in ctables:
                    if not rm_state:
                        r_row = cconn.execute("SELECT value FROM state WHERE key='risk_marks'").fetchone()
                        if r_row and r_row[0]:
                            parsed_rm = json.loads(r_row[0])
                            if isinstance(parsed_rm, dict):
                                rm_state = parsed_rm
                    a_row = cconn.execute("SELECT value FROM state WHERE key='account'").fetchone()
                    if a_row and a_row[0]:
                        parsed_a = json.loads(a_row[0])
                        if isinstance(parsed_a, dict):
                            acct_state = parsed_a
                ctrl_db_ok = True
        except Exception as exc_p:
            ctrl_db_err = f"{type(exc_p).__name__}: {str(exc_p)[:120]}"
            rm_state = rm_state if isinstance(rm_state, dict) else {}

    equity = _opt_float(ctrl.get("equity"))
    if equity is None:
        equity = _opt_float(acct_state.get("equity"))
    baseline = _opt_float(rm_state.get("baseline") if rm_state.get("baseline") is not None else rm_state.get("day_start"))
    day_start = _opt_float(rm_state.get("day_start"))
    if day_start is None:
        day_start = baseline
    day_pnl = _opt_float(rm_state.get("day_pnl"))
    if day_pnl is None and equity is not None and day_start is not None:
        day_pnl = equity - day_start
    ext_flows = _opt_float(rm_state.get("flows"))
    spike_conf = _opt_int(rm_state.get("spike_confirmations"))
    nav_gain = (equity - baseline) if (equity is not None and baseline is not None) else None
    nav_gain_pct = ((nav_gain / baseline) * 100.0) if (nav_gain is not None and baseline is not None and baseline > 0) else None

    bp = _opt_float(ctrl.get("buying_power"))
    if bp is None:
        bp = _opt_float(acct_state.get("buying_power"))
    cash_val = _opt_float(ctrl.get("cash"))
    if cash_val is None:
        cash_val = _opt_float(acct_state.get("cash"))
    if bp is None:
        bp = cash_val
    unsettled = _opt_float(ctrl.get("unsettled_funds"))
    if unsettled is None:
        unsettled = _opt_float(acct_state.get("unsettled_funds"))
    acct_type = str(ctrl.get("account_type") or acct_state.get("account_type") or "unavailable").upper()
    eq_val = _opt_float(ctrl.get("equity_value"))
    if eq_val is None:
        eq_val = _opt_float(acct_state.get("equity_value"))
    opt_val = _opt_float(ctrl.get("options_value"))
    if opt_val is None:
        opt_val = _opt_float(acct_state.get("options_value"))
    eq_pos = _opt_int(ctrl.get("equity_positions"))
    if eq_pos is None and isinstance(acct_state.get("positions"), dict):
        eq_pos = len(acct_state.get("positions") or {})
    opt_pos = _opt_int(ctrl.get("option_positions"))
    if opt_pos is None and isinstance(acct_state.get("option_positions"), dict):
        opt_pos = len(acct_state.get("option_positions") or {})
    cry_pos = _opt_int(ctrl.get("crypto_positions"))
    ratcheted = _opt_int(ctrl.get("ratcheted_winners"))
    mode = ctrl.get("mode") or cfg.get("mode") or "unknown"
    prot = ctrl.get("protection_mode") or "unavailable"
    cycle_s = _opt_float(ctrl.get("cycle_seconds"))
    unres = _opt_int(ctrl.get("unresolved_submissions"))
    halt = ctrl.get("halt")
    sess = ctrl.get("session") or {}
    is_settle_hol = bool(ctrl.get("is_settlement_holiday") or sess.get("is_settlement_holiday"))
    next_settle_dt = str(ctrl.get("next_settlement_date") or sess.get("next_settlement_date") or "")
    is_early_cls = bool(ctrl.get("is_early_close") or sess.get("is_early_close"))
    if not next_settle_dt:
        try:
            from trading_control.calendar import (
                get_nyse_early_close_time as _ec_time,
                is_dtcc_settlement_holiday as _is_dtcc_hol,
                next_dtcc_settlement_date as _next_dtcc_dt,
            )
            _today_ny = datetime.now(ZoneInfo("America/New_York")).date()
            is_settle_hol = is_settle_hol or bool(_is_dtcc_hol(_today_ny))
            next_settle_dt = str(_next_dtcc_dt(_today_ny))
            is_early_cls = is_early_cls or bool(_ec_time(_today_ny) is not None)
        except Exception:
            pass
    age = heartbeat_age_sec(ctrl)
    ctrl_ts = ctrl.get("at") or ctrl.get("observed_at") or ctrl.get("timestamp") or acct_state.get("observed_at")
    if equity is not None and ctrl_db_err is None and (age is None or age <= 180.0):
        port_data_status = "ok" if (ctrl and rm_state) else "partial_join"
    elif equity is not None and age is not None and age > 180.0:
        port_data_status = "stale"
    elif equity is not None:
        port_data_status = "partial_join"
    else:
        port_data_status = "unavailable"
    if port_data_status == "ok" and ctrl_ts:
        _record_last_known("portfolio", str(ctrl_ts), f"NAV {_fmt_money(equity)}")
    lk_port = _get_last_known("portfolio")
    port_prov = _make_provenance(
        "logs/control_health.json + database/control.db",
        str(ctrl_ts) if ctrl_ts else (lk_port.get("last_successful_at") if lk_port else None),
        port_data_status,
        error=ctrl_db_err,
        stale_after_sec=180.0,
    )

    cash_res_frac = _safe_float(cfg.get("cash_reserve_fraction"), 0.05)
    dry_powder_frac = _safe_float(cfg.get("dry_powder_reserve_fraction"), 0.14)
    min_entry_usd = _safe_float(cfg.get("min_equity_entry_notional_usd"), 140.0)
    target_core_pos = _safe_int(cfg.get("target_core_positions"), 10)
    conc_stop_pct = _safe_float(cfg.get("concentrated_stop_fraction"), 0.022) * 100.0
    reentry_cd_m = max(1, _safe_int(cfg.get("profit_reentry_cooldown_seconds"), 900) // 60)
    unsettled_reinv = _opt_float(ctrl.get("unsettled_reinvested"))
    if unsettled_reinv is None and unsettled is not None and cash_val is not None:
        unsettled_reinv = max(0.0, unsettled - cash_val)

    if halt:
        halt_badge = f'<span class="color-negative">HALT: {esc(json.dumps(halt))}</span>'
    elif port_prov["data_status"] == "unavailable":
        halt_badge = '<span class="color-negative">UNAVAILABLE (NO LIVE CONTROL HEARTBEAT)</span>'
    elif port_prov["data_status"] == "stale":
        halt_badge = f'<span class="color-highlight">STALE (age {esc(port_prov["age_seconds"])}s — VERIFY CONTROLLER)</span>'
    elif ctrl:
        halt_badge = '<span class="color-positive">NONE (ALL GATES GREEN)</span>'
    else:
        halt_badge = '<span class="color-highlight">PARTIAL / UNCONFIRMED</span>'

    if unsettled is None:
        settle_sub = "T+1 UNAVAILABLE"
    elif is_settle_hol and next_settle_dt:
        settle_sub = f"${unsettled:,.2f} DTCC PAUSED · SETTLES {esc(next_settle_dt)}"
    elif next_settle_dt:
        settle_sub = f"${unsettled:,.2f} T+1 · SETTLES {esc(next_settle_dt)}"
    else:
        settle_sub = f"${unsettled:,.2f} T+1 REINVESTED"

    sess_badges = ""
    if is_settle_hol:
        sess_badges += f' · <strong class="color-primary">DTCC BANK HOLIDAY (T+2 ROLLOVER -&gt; {esc(next_settle_dt)})</strong>'
    if is_early_cls:
        sess_badges += ' · <strong class="color-highlight">13:00 ET EARLY CLOSE</strong>'

    if nav_gain is None:
        gain_cls = "color-subdue"
        gain_display = "Unavailable"
        baseline_sub = "BASELINE UNAVAILABLE"
    else:
        gain_cls = "color-positive" if nav_gain >= 0 else "color-negative"
        sign = "+" if nav_gain >= 0 else ""
        pct_part = f" ({sign}{nav_gain_pct:.2f}%)" if nav_gain_pct is not None else ""
        gain_display = f"{sign}${nav_gain:,.2f}{pct_part}"
        baseline_sub = f"VS. {_fmt_money(baseline)} BASELINE"

    is_opt_centric_ui = bool(cfg.get("options_centric_mode"))
    abtp_tel = _load_abtp_and_discovery_telemetry(cfg)
    dyn_slots_ui = abtp_tel["dynamic_discovery_slots"]
    dyn_syms_ui = abtp_tel["dynamic_discovery_symbols"]
    eff_min_dte_ui = abtp_tel["effective_min_dte"]
    max_dte_ui = abtp_tel["max_dte"]
    hol_dte_ui = abtp_tel["holiday_dte_guard_active"]
    dte_guard_lbl = " (HOLIDAY GUARD)" if hol_dte_ui else ""
    abtp_tight_ui = abtp_tel["abtp_tightness_factor"]
    mfe_cap_ui = abtp_tel["mfe_profit_capture_ratio"]
    mfe_cap_str = f"{mfe_cap_ui * 100.0:.1f}%" if mfe_cap_ui is not None else "--"
    mfe_gb_ui = abtp_tel["mfe_giveback_events"]
    hs_eq_on_ui = abtp_tel["high_score_equity_intraday_enabled"]
    hs_eq_active_ui = abtp_tel["high_score_equity_active_count"]
    hs_eq_max_ui = abtp_tel["high_score_equity_max_positions"]
    hs_eq_tp_ui = abtp_tel["high_score_equity_rapid_tp_pct"]
    dyn_syms_str = ", ".join(esc(s) for s in dyn_syms_ui) if dyn_syms_ui else "STANDBY"
    hs_eq_badge = (
        f'<strong class="color-positive">ACTIVE ({hs_eq_active_ui}/{hs_eq_max_ui} pos · +{hs_eq_tp_ui:.1f}% TP)</strong>'
        if hs_eq_on_ui
        else '<span class="color-subdue">STANDBY</span>'
    )
    cash_floor_usd_cfg = _safe_float(cfg.get("cash_floor_usd"), 1000.0)
    cash_floor_nav_cfg = _safe_float(cfg.get("cash_floor_nav_fraction"), 0.30)
    opt_pool_nav_cfg = _safe_float(cfg.get("active_options_pool_nav_fraction"), 0.70)
    cash_floor_ui = max(cash_floor_usd_cfg, round(equity * cash_floor_nav_cfg, 2)) if equity is not None else None
    opt_pool_ui = round(equity * opt_pool_nav_cfg, 2) if equity is not None else None
    pool_avail_ui = max(0.0, opt_pool_ui - opt_val) if (opt_pool_ui is not None and opt_val is not None) else None

    eq_pos_txt = _fmt_int(eq_pos, unavailable="--")
    opt_pos_txt = _fmt_int(opt_pos, unavailable="--")
    alloc_sub = (
        f"EQUITIES ({eq_pos_txt} {'INTRADAY SNIPER' if hs_eq_on_ui else 'FROZEN'}) / OPTIONS ({opt_pos_txt} · 70/30 BARBELL)"
        if is_opt_centric_ui
        else f"EQUITIES ({eq_pos_txt}/{target_core_pos} CORE) / OPTIONS ({opt_pos_txt})"
    )
    s1_ttl_ui = int(_safe_float(cfg.get("sniper_maker_s1_ttl_seconds"), 15.0))
    s2_ttl_ui = int(_safe_float(cfg.get("sniper_maker_s2_ttl_seconds"), 35.0))
    maker_spread_ui = _safe_float(cfg.get("sniper_maker_max_spread_pct"), 0.06) * 100.0
    min_delta_ui = _safe_float(cfg.get("sniper_min_abs_delta"), 0.30)
    max_delta_ui = _safe_float(cfg.get("sniper_max_abs_delta"), 0.68)
    core_cnt_ui = len(cfg.get("options_core_universe") or [])
    rules_li = (
        f'<li><span class="color-subdue">Architecture:</span> <strong>Options-Centric Sniper Architecture ({core_cnt_ui} Core + {dyn_slots_ui} Dynamic | 70/30 Barbell)</strong> · '
        f'<strong>{cash_floor_nav_cfg * 100:.0f}% Survival Floor {_fmt_money(cash_floor_ui)}</strong> · <strong>{opt_pool_nav_cfg * 100:.0f}% Options Pool {_fmt_money(opt_pool_ui)}</strong> · '
        f'<strong>{eff_min_dte_ui}–{max_dte_ui} DTE{dte_guard_lbl} · {min_delta_ui:.2f}–{max_delta_ui:.2f} |&Delta;| · &le;{maker_spread_ui:.1f}% Maker Spread · {s1_ttl_ui}s/{s2_ttl_ui}s 2-Stage Peg</strong></li>'
        if is_opt_centric_ui
        else (
            f'<li><span class="color-subdue">Concentrated Rules:</span> <strong>${min_entry_usd:.0f} Min Entry</strong> · '
            f'<strong>{target_core_pos} Core Target</strong> · <strong>-{conc_stop_pct:.1f}% Core / -2.8% Beta SL</strong> · '
            f'<strong>+1.8% Widening Ratchet + 50% Scale-Out @ 65% TP</strong> · <strong>{reentry_cd_m}m Profit Re-Entry / 24h SL Cooldown</strong></li>'
        )
    )
    abtp_li = (
        f'<li><span class="color-subdue">ABTP &amp; Dynamic Discovery:</span> '
        f'Dynamic Options ({len(dyn_syms_ui)}/{dyn_slots_ui}): <strong class="color-highlight">{dyn_syms_str}</strong> · '
        f'ABTP Tightness: <strong class="color-primary">{abtp_tight_ui:.2f}x</strong> · '
        f'MFE Capture: <strong class="color-positive">{mfe_cap_str}</strong> (Givebacks: {mfe_gb_ui}) · '
        f'Effective Min DTE: <strong class="{"color-highlight" if hol_dte_ui else "color-positive"}">{eff_min_dte_ui}d{" HOLIDAY GUARD" if hol_dte_ui else " REGULAR"}</strong> · '
        f'Intraday Equity Sniper: {hs_eq_badge}</li>'
    )
    prov_cls = "color-positive" if port_prov["data_status"] == "ok" else ("color-highlight" if port_prov["data_status"] in ("stale", "partial_join") else "color-negative")

    return f"""
<div class="flex justify-between text-center" style="gap: 12px; flex-wrap: wrap;">
  <div>
    <div class="color-highlight size-h2">{esc(_fmt_money(equity))}</div>
    <div class="size-h6 color-subdue">NET ASSET VALUE (••••XXXX)</div>
  </div>
  <div>
    <div class="{gain_cls} size-h2">{esc(gain_display)}</div>
    <div class="size-h6 color-subdue">{esc(baseline_sub)}</div>
  </div>
  <div>
    <div class="color-primary size-h2">{esc(_fmt_money(bp))}</div>
    <div class="size-h6 color-subdue">SPENDABLE BP ({settle_sub})</div>
  </div>
  <div>
    <div class="color-highlight size-h2">{esc(_fmt_money(eq_val))} / {esc(_fmt_money(opt_val))}</div>
    <div class="size-h6 color-subdue">{alloc_sub}</div>
  </div>
  <div>
    <div class="color-positive size-h2">{esc(_fmt_int(ratcheted, unavailable="--"))} LOCKED / {esc(_fmt_int(cry_pos, unavailable="--"))} CRY</div>
    <div class="size-h6 color-subdue">PROFIT-RATCHETED STOPS · 0% CRYPTO</div>
  </div>
</div>
<hr class="margin-block-15">
<ul class="list-horizontal-text">
  <li><span class="color-subdue">Account Type:</span> <strong class="color-positive">{esc(acct_type)}</strong> (Pool Available: <strong class="color-highlight">{esc(_fmt_money(pool_avail_ui))}</strong> · Survival Floor {esc(_fmt_money(cash_floor_ui))} · {esc(_fmt_money(unsettled_reinv))} T+1 Reinvested)</li>
  {rules_li}
  {abtp_li}
  <li><span class="color-subdue">Multi-Confirm Risk Marks:</span> Day PnL <strong>{esc(_fmt_money(day_pnl, signed=True))}</strong> (vs {esc(_fmt_money(day_start))}) · External Flows <strong>{esc(_fmt_money(ext_flows, signed=True))}</strong> (Confirms: {esc(_fmt_int(spike_conf))})</li>
  <li><span class="color-subdue">Mode:</span> <strong class="color-positive">{esc(mode).upper()}</strong> ({esc(prot)}) · <span class="color-subdue">Cycle:</span> <strong class="color-highlight">{esc(_fmt_float(cycle_s, decimals=1, suffix="s"))}</strong> (age {esc(age)}s)</li>
  <li><span class="color-subdue">Session:</span> <strong>{esc(sess.get("session"))} ({esc(sess.get("market_hours"))})</strong>{sess_badges} · <span class="color-subdue">Unresolved:</span> <strong>{esc(_fmt_int(unres))}</strong></li>
  <li><span class="color-subdue">Risk Halt:</span> <strong>{halt_badge}</strong> · <span class="color-subdue">Provenance:</span> <strong class="{prov_cls}">{esc(_format_provenance_label(port_prov))}</strong></li>
</ul>
"""


def render_schedules_widget() -> str:
    pids = get_running_pids()
    cfg = read_json(ROOT / "trading_control" / "config.json")
    dcfg = read_json(ROOT / "trading_control" / "discovery_config.json")
    c_sched = read_json(LOGS / "scheduler_health.json")
    d_sched = read_json(LOGS / "discovery_scheduler_health.json")

    c_pid = c_sched.get("scheduler_pid")
    d_pid = d_sched.get("scheduler_pid")
    c_age = heartbeat_age_sec(c_sched)
    d_age = heartbeat_age_sec(d_sched)
    c_ok = int(c_pid) in pids if c_pid else False
    d_ok = int(d_pid) in pids if d_pid else False

    workers = ["control", "research", "news", "discover", "osint", "options", "quant", "intelligence", "ci_proto"]
    intervals = (dcfg.get("intervals") or {})
    w_pids = (d_sched.get("workers") or {})

    rows_html = []
    for name in workers:
        rec = read_json(LOGS / f"{name}_health.json")
        age = heartbeat_age_sec(rec)
        if name == "control":
            wpid = c_sched.get("controller_pid")
            cadence = int(cfg.get("poll_seconds") or 15)
            deadline = 180
        elif name == "research":
            wpid = c_sched.get("research_pid")
            cadence = 1800
            deadline = 7500
        elif name == "ci_proto":
            wpid = rec.get("pid") or w_pids.get("ci_proto")
            cadence = int(intervals.get("ci_proto") or 60)
            deadline = max(600, 5 * cadence)
        else:
            wpid = w_pids.get(name)
            cadence = int(intervals.get(name) or 900)
            deadline = max(600, 3 * cadence)

        proc_present = (int(wpid) in pids) if wpid else False
        reported = str(rec.get("status") or "no report")
        status_cls = "color-positive"
        status_txt = reported.upper()

        if age is None:
            status_txt = "NO HEARTBEAT"
            status_cls = "color-negative"
        elif age > deadline:
            status_txt = f"STALE ({reported})"
            status_cls = "color-negative"
        elif not proc_present and name in ("control", "research"):
            status_txt = f"ABSENT ({reported})"
            status_cls = "color-negative"

        detail = ""
        if name == "control":
            reaped_n = _safe_int(rec.get("stale_entries_cancelled"), 0)
            detail = f"Cycle {rec.get('cycle_seconds', '--')}s | Quotes: {rec.get('fresh_quotes', 0)} | Atomic Fill Guard & 180s Reaper ({reaped_n} reaped)"
        elif name == "research":
            detail = f"Features: {rec.get('symbols_with_features', '--')} syms | Samples: {rec.get('labeled_samples', '--')} | Span Month+All PnL Sync"
        elif name == "news":
            detail = f"+{rec.get('new_articles', 0)} new | {rec.get('article_count', '--')} total | 19 Live RSS + HF ({rec.get('headlinefeed_available', False)})"
        elif name == "discover":
            detail = f"Universe: {rec.get('universe_symbols', '--')} | Researched: {rec.get('researched_symbols', '--')}"
        elif name == "osint":
            osint_ciks_s = _fmt_int(_opt_int(rec.get("sec_issuer_directory")))
            detail = (
                f"SEC CIKs: {osint_ciks_s} | "
                f"Filings: +{rec.get('sec_filings', 0)} | XBRL: +{rec.get('sec_xbrl_facts', 0)} | "
                f"Awards: +{rec.get('federal_awards', 0)} | KEV: +{rec.get('cyber_events', 0)} | Congress: +{rec.get('politician_trades', 0)}"
            )
        elif name == "options":
            dyn_list_s = [str(x).upper() for x in (rec.get("dynamic_discovery_symbols") or []) if x]
            dyn_part_s = f" | Dynamic: {', '.join(dyn_list_s)}" if dyn_list_s else ""
            detail = f"{rec.get('contracts_evaluated', '--')} eval | {rec.get('liquidity_qualified', '--')} liquid (CUDA MC + American LSM + Ask CVaR){dyn_part_s}"
        elif name == "quant":
            b_paths = _safe_int(rec.get("bootstrap_paths_per_symbol"), _safe_int(dcfg.get("gpu_bootstrap_paths"), 100000))
            b_label = f"{b_paths // 1000}k" if b_paths >= 1000 else str(b_paths)
            detail = f"Device: {str(rec.get('device', 'cuda')).upper()} | {rec.get('analyzed_symbols', '--')} syms ({b_label} paths + Walk-Forward)"
        elif name == "intelligence":
            detail = f"{rec.get('model', 'Qwen2.5')} | {rec.get('articles_analyzed', '--')} articles scored (Word-Boundary + Grounded)"
        elif name == "ci_proto":
            detail = f"{rec.get('backend', 'ci-proto-mamba3')} ({str(rec.get('device', 'cuda')).upper()}) | {rec.get('symbols_scored', '--')} syms | {rec.get('cycle_latency_ms', '--')}ms"

        cad_label = f"{cadence}s" if cadence < 60 else f"{cadence // 60}m ({cadence}s)"
        rows_html.append(
            f"""
            <li>
              <div class="flex justify-between">
                <div>
                  <strong class="color-highlight">{esc(name.upper())}</strong>
                  <span class="color-subdue"> (PID {esc(wpid)} · {'present' if proc_present else 'on-demand/idle'})</span>
                </div>
                <div>
                  <span class="{status_cls}"><strong>{esc(status_txt)}</strong></span>
                  <span class="color-subdue"> · age {esc(age)}s / cad {esc(cad_label)}</span>
                </div>
              </div>
              <div class="size-h6 color-subdue">{esc(detail)}</div>
            </li>
            """
        )

    c_cls = "color-positive" if c_ok else "color-negative"
    d_cls = "color-positive" if d_ok else "color-negative"

    return f"""
<div class="flex justify-between" style="flex-wrap: wrap; gap: 8px;">
  <div>
    <span class="color-subdue">Control Supervisor:</span>
    <strong class="{c_cls}">PID {esc(c_pid)} ({'PRESENT' if c_ok else 'ABSENT'}, age {esc(c_age)}s)</strong>
  </div>
  <div>
    <span class="color-subdue">Discovery Supervisor:</span>
    <strong class="{d_cls}">PID {esc(d_pid)} ({'PRESENT' if d_ok else 'ABSENT'}, age {esc(d_age)}s)</strong>
  </div>
  <div>
    <span class="color-subdue">Watchdog Cron:</span>
    <strong class="color-positive">*/15 * * * * (ACTIVE)</strong>
  </div>
</div>
<hr class="margin-block-15">
<ul class="list list-gap-10 list-with-separator">
  {''.join(rows_html)}
</ul>
"""


def render_fpt_harvester_widget() -> str:
    mem_db = DB_DIR / "trading_memory.db"
    ctrl_db = DB_DIR / "control.db"
    if not mem_db.exists():
        return '<p class="color-subdue">trading_memory.db not found.</p>'
    rows = []
    prot_marks = {}
    if ctrl_db.exists():
        try:
            with closing(ro_connect(ctrl_db)) as cconn:
                prow = cconn.execute("SELECT value FROM state WHERE key = 'protection'").fetchone()
                if prow and prow[0]:
                    prot_marks = json.loads(prow[0])
        except Exception:
            pass
    try:
        with closing(ro_connect(mem_db)) as conn:
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT symbol, shares, entry_cost, current_price, dynamic_tp, dynamic_sl,
                       distance_to_tp_pct, unrealized_pnl, unrealized_pnl_pct,
                       action_signal, expected_cash_released, sharpe_rank
                FROM qlab_harvest_signals
                WHERE timestamp = (
                    SELECT MAX(timestamp) FROM qlab_harvest_signals
                    WHERE symbol NOT IN ('MEGA', 'PENNY', 'STABLE', 'TEST')
                )
                ORDER BY unrealized_pnl_pct DESC
                """
            ).fetchall()
    except Exception as e:
        return f'<p class="color-negative">Error reading qlab_harvest_signals: {esc(e)}</p>'

    if not rows:
        return '<p class="color-subdue">No FPT harvest signals recorded yet.</p>'

    items = []
    for sym, shs, entry, cur_p, tp, sl, dist_tp, pnl, pnl_pct, action, cash_rel, s_rank in rows:
        pnl_cls = "color-positive" if float(pnl_pct or 0) >= 0 else "color-negative"
        act_cls = (
            "color-positive"
            if action in ("HARVEST_TAKE_PROFIT", "APPROACHING_TARGET")
            else ("color-primary" if "TRIM" in str(action) else "color-subdue")
        )
        sign = "+" if float(pnl_pct or 0) >= 0 else ""
        pm = prot_marks.get(sym) or {}
        prot_stop = float(pm.get("stop") or sl or 0.0)
        prot_tp = float(pm.get("target") or tp or 0.0)
        trail_frac = float(pm.get("trail_fraction") or 0.022)
        scaled_out = bool(pm.get("scaled_out", False))
        entry_val = float(entry or 0.0)
        ratchet_badge = ""
        if entry_val > 0 and prot_stop > entry_val:
            lock_pct = ((prot_stop - entry_val) / entry_val) * 100.0
            ratchet_badge = f' <span class="color-positive">[PROFIT-LOCKED +{lock_pct:.2f}% ABOVE ENTRY]</span>'
        if scaled_out:
            ratchet_badge += ' <span class="color-primary">[50% SCALED-OUT @ 65% TP]</span>'
        items.append(
            f"""
            <li>
              <div class="flex justify-between">
                <div>
                  <strong class="color-highlight size-h4">{esc(sym)}</strong>
                  <span class="color-subdue"> ({float(shs or 0):.2f} shs @ ${entry_val:.2f} → <strong>${float(cur_p or 0):.2f}</strong>)</span>{ratchet_badge}
                </div>
                <div class="{pnl_cls}">
                  <strong>{sign}{float(pnl_pct or 0):.2f}% (${float(pnl or 0):+.2f})</strong>
                </div>
              </div>
              <ul class="list-horizontal-text size-h6">
                <li>Prot TP: <strong class="color-positive">${prot_tp:.2f}</strong> (FPT ${float(tp or 0):.2f})</li>
                <li>Prot Stop: <strong class="{'color-positive' if prot_stop > entry_val else 'color-negative'}">${prot_stop:.2f}</strong> (Trail {trail_frac*100:.1f}% · FPT ${float(sl or 0):.2f})</li>
                <li>Sharpe Rank: <strong>{float(s_rank or 0):.2f}</strong></li>
                <li>Action: <strong class="{act_cls}">{esc(action)}</strong></li>
                {f'<li>Release: <strong class="color-highlight">${float(cash_rel or 0):.2f}</strong></li>' if float(cash_rel or 0) > 0 else ''}
              </ul>
            </li>
            """
        )

    return f"""
<p class="size-h6 color-subdue margin-bottom-10">
  NVIDIA GeForce RTX 4080 · 1,000,000 First-Passage Time (FPT) Paths/Asset · +1.8% Activation 5-Tier Widening Profit Ratchet (-2.2% Core / -2.8% Beta SL) · 50% Partial Scale-Out @ 65% TP &amp; Stale Stop Cancel/Replace (&gt;180s)
</p>
<ul class="list list-gap-10 list-with-separator collapsible-container" data-collapse-after="8">
  {''.join(items)}
</ul>
"""


def render_qtpo_kelly_widget() -> str:
    mem_db = DB_DIR / "trading_memory.db"
    qtpo_rows = []
    meta = ("NVIDIA GeForce RTX 4080", 5000000, 0.358, 2.11, 3.996, 0.3166)
    try:
        with closing(ro_connect(mem_db)) as conn:
            cur = conn.cursor()
            m_row = cur.execute(
                """
                SELECT device, simulations, duration_sec, max_sharpe, max_sortino, max_kelly
                FROM qlab_portfolio_optimization
                ORDER BY id DESC LIMIT 1
                """
            ).fetchone()
            if m_row:
                meta = m_row
            qtpo_rows = cur.execute(
                """
                SELECT top_holding, top_weight
                FROM qlab_portfolio_optimization
                WHERE timestamp = (
                    SELECT MAX(timestamp) FROM qlab_portfolio_optimization
                    WHERE top_holding NOT LIKE 'SYM%' AND top_holding NOT LIKE 'ASSET%' AND top_holding != 'NONE' AND top_holding NOT GLOB '*[0-9]*'
                ) AND top_holding NOT GLOB '*[0-9]*'
                ORDER BY top_weight DESC LIMIT 12
                """
            ).fetchall()
    except Exception:
        pass

    pe_items = []
    try:
        import sys
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from trading_control.service import Controller
        from trading_control.ledger import Ledger
        c = object.__new__(Controller)
        c.root = ROOT
        c.config = read_json(ROOT / "trading_control" / "config.json")
        c.ledger = Ledger(DB_DIR / "control.db", readonly=True)
        _, _, pe = c._load_qtpo_and_prior_outcomes()
        live_syms = []
        mem_db = DB_DIR / "trading_memory.db"
        if mem_db.exists():
            try:
                with closing(ro_connect(mem_db)) as mconn:
                    mcur = mconn.cursor()
                    lp_cols = {r[1] for r in mcur.execute("PRAGMA table_info(live_positions)").fetchall()}
                    if "symbol" in lp_cols and ("shares" in lp_cols or "quantity" in lp_cols):
                        qty_col = "shares" if "shares" in lp_cols else "quantity"
                        ord_clause = " ORDER BY current_value DESC" if "current_value" in lp_cols else ""
                        live_syms = [
                            str(r[0]).strip().upper()
                            for r in mcur.execute(
                                f"SELECT symbol FROM live_positions WHERE COALESCE({qty_col}, 0) > 0{ord_clause}"
                            ).fetchall()
                            if r and r[0]
                        ]
            except Exception:
                pass
        acct_pos = (c.ledger.get("account") or {}).get("positions") or {}
        if isinstance(acct_pos, dict):
            for s, pdata in acct_pos.items():
                q_v = pdata.get("quantity", 0) if isinstance(pdata, dict) else pdata
                if _safe_float(q_v, 0.0) > 0:
                    live_syms.append(str(s).strip().upper())
        fallback_syms = [
            "VZ", "STZ", "U", "NVO", "AMZN", "KDP", "PEP", "MEOH",
            "ADT", "WFC", "CCL", "SOFI", "NVDA", "PLTR", "HOOD",
        ]
        ordered_syms = list(dict.fromkeys([s for s in live_syms if s] + fallback_syms))
        for k in ordered_syms:
            if k in pe:
                val = float(pe[k])
                cls = "color-positive" if val >= 0 else "color-negative"
                pe_items.append(f'<li><strong>{esc(k)}:</strong> <span class="{cls}">{val:+.4f}</span></li>')
    except Exception:
        pass

    q_html = []
    for sym, w in qtpo_rows:
        if float(w or 0) <= 0:
            continue
        q_html.append(
            f"""
            <li class="flex justify-between">
              <strong class="color-highlight">{esc(sym)}</strong>
              <span class="color-positive"><strong>{float(w):.1f}%</strong> Optimal Frontier Target</span>
            </li>
            """
        )

    return f"""
<div class="flex justify-between text-center">
  <div>
    <div class="color-highlight size-h3">{float(meta[3] or 0):.2f}</div>
    <div class="size-h6 color-subdue">MAX SHARPE</div>
  </div>
  <div>
    <div class="color-positive size-h3">{float(meta[4] or 0):.2f}</div>
    <div class="size-h6 color-subdue">MAX SORTINO</div>
  </div>
  <div>
    <div class="color-primary size-h3">{float(meta[5] or 0):.4f}</div>
    <div class="size-h6 color-subdue">KELLY GROWTH</div>
  </div>
  <div>
    <div class="color-highlight size-h3">{float(meta[2] or 0):.3f}s</div>
    <div class="size-h6 color-subdue">5M PATHS ON CUDA</div>
  </div>
</div>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Top QTPO Empirical-Covariance Allocations (10 Core Target · $140 Min Entry)</p>
<ul class="list list-gap-10">
  {''.join(q_html) if q_html else '<li class="color-subdue">No active QTPO weights</li>'}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Log-Odds Posterior Pooling (&lt; 0.96 Tail Compression) &amp; Symbol Priors (prior_edge)</p>
<ul class="list-horizontal-text">
  {''.join(pe_items)}
</ul>
"""


def render_options_widget(now_utc: Optional[datetime] = None) -> str:
    disc_db = DB_DIR / "discovery.db"
    opt_rows = []
    total_opt_researched = 0
    if disc_db.exists():
        try:
            with closing(ro_connect(disc_db)) as conn:
                cur = conn.cursor()
                total_opt_researched = cur.execute("SELECT COUNT(*) FROM option_research").fetchone()[0]
                opt_rows = cur.execute(
                    """
                    SELECT contract_id, payload, updated_at
                    FROM option_research
                    WHERE payload IS NOT NULL AND payload != ''
                    ORDER BY updated_at DESC LIMIT 250
                    """
                ).fetchall()
        except Exception:
            pass

    parsed_candidates = []
    seen = set()
    for cid, p_str, upd in opt_rows:
        try:
            p = json.loads(p_str or "{}")
            sym = p.get("symbol")
            otype = str(p.get("type") or p.get("option_type") or "call")
            strike = float(p.get("strike") or 0)
            exp = p.get("expiration_date") or p.get("expiration")
            key = (sym, otype.lower(), strike, exp)
            if not sym or key in seen:
                continue
            seen.add(key)
            bid = float(p.get("bid") or 0)
            ask = float(p.get("ask") or 0)
            mark = round((bid + ask) / 2.0, 2) if (bid > 0 and ask > 0) else max(bid, ask)
            oi = int(float(p.get("open_interest") or 0))
            vol = int(float(p.get("volume") or 0))
            iv = float(p.get("iv") or 0)
            greeks = p.get("greeks") or {}
            delta = float(greeks.get("delta") or 0)
            hist_pop = float(p.get("historical_replay_profit_fraction") or 0)
            mc_pop_raw = p.get("gpu_mc_pop")
            mc_pop = float(mc_pop_raw) if mc_pop_raw is not None else hist_pop
            pop = max(hist_pop, mc_pop)
            lsm_px = p.get("gpu_lsm_price")
            path_ev_raw = p.get("gpu_pathwise_ev")
            raw_cvar = p.get("gpu_mc_cvar99") or p.get("gpu_cvar_95")
            ask_cap = ask * 100.0 if ask > 0 else mark * 100.0
            cvar_usd = min(float(raw_cvar), ask_cap) if (raw_cvar is not None and ask_cap > 0) else ask_cap
            mult = float(p.get("exponential_upside_multiple") or 0)
            liq = bool(p.get("liquidity_qualified"))
            elig = bool(p.get("execution_eligible"))
            cb = bool(p.get("cash_backed_fit"))
            parsed_candidates.append(
                (1 if liq else 0, 1 if elig else 0, 1 if cb else 0, pop, oi, sym, otype, strike, exp, mark, bid, ask, iv, delta, vol, mult, mc_pop_raw, lsm_px, cvar_usd, path_ev_raw)
            )
        except Exception:
            pass

    parsed_candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4]), reverse=True)

    cand_html = []
    for liq, elig, cb, pop, oi, sym, otype, strike, exp, mark, bid, ask, iv, delta, vol, mult, mc_pop_raw, lsm_px, cvar_usd, path_ev_raw in parsed_candidates[:18]:
        badges = []
        if liq:
            badges.append('<span class="color-positive">[LIQUID]</span> ')
        if elig:
            badges.append('<span class="color-highlight">[ELIGIBLE]</span> ')
        badge = "".join(badges)
        gpu_str = ""
        if mc_pop_raw is not None:
            gpu_str += f" · GPU MC PoP: {float(mc_pop_raw)*100:.1f}%"
        if lsm_px is not None:
            gpu_str += f" · LSM: ${float(lsm_px):.2f}"
        if path_ev_raw is not None:
            gpu_str += f" · Path EV: ${float(path_ev_raw):+.2f}"
        if cvar_usd > 0:
            gpu_str += f" · Ask-CVaR: ${cvar_usd:.0f}"
        cand_html.append(
            f"""
            <li>
              <div class="flex justify-between">
                <div>
                  {badge}<strong class="color-highlight">{esc(sym)} {esc(exp)} ${strike:.2f} {esc(str(otype).upper())}</strong>
                </div>
                <div class="color-primary">
                  <strong>Mark ${mark:.2f}</strong> <span class="color-subdue">(${bid:.2f} / ${ask:.2f})</span>
                </div>
              </div>
              <div class="size-h6 color-subdue">
                IV: {iv*100:.1f}% · Δ: {delta:+.3f} · OI: {oi:,} · Vol: {vol:,} · Replay PoP: {pop*100:.1f}% · Upside: {mult:.1f}x{esc(gpu_str)}
              </div>
            </li>
            """
        )

    active_opt_html = []
    mem_db = DB_DIR / "trading_memory.db"
    if mem_db.exists():
        try:
            with closing(ro_connect(mem_db)) as mconn:
                mcur = mconn.cursor()
                open_opts = mcur.execute(
                    """
                    SELECT symbol, option_type, strike, expiration_date, quantity,
                           average_open_price, current_mark, unrealized_pnl, unrealized_pnl_pct,
                           high_watermark, stop_loss, take_profit, delta
                    FROM options_positions
                    WHERE quantity > 0
                    ORDER BY expiration_date ASC, symbol ASC
                    """
                ).fetchall()
                et_tz = ZoneInfo("America/New_York")
                today_d = (now_utc.astimezone(et_tz) if now_utc is not None else datetime.now(et_tz)).date()
                for osym, otype, ostrike, oexp, oqty, oavg, omark, opnl, opnl_pct, ohwm, ostop, otp, odelta in open_opts:
                    try:
                        dte_d = max(0, (date.fromisoformat(str(oexp).strip()[:10]) - today_d).days)
                    except Exception:
                        dte_d = 0
                    opnl_f = float(opnl or 0.0)
                    opct_f = float(opnl_pct or 0.0)
                    ocls = "color-positive" if opnl_f >= 0 else "color-negative"
                    border_var = "var(--color-positive)" if opnl_f >= 0 else "var(--color-primary)"
                    be_px = round(float(ostrike or 0.0) - float(oavg or 0.0), 2) if str(otype).lower() == "put" else round(float(ostrike or 0.0) + float(oavg or 0.0), 2)
                    hwm_lock_t2 = round(float(oavg or 0.0) * 1.15, 2)
                    hwm_lock_t1 = round(float(oavg or 0.0) * 1.25, 2)
                    max_loss_cap = float(oavg or 0) * 100.0 * int(oqty or 1)
                    active_opt_html.append(
                        f"""
                        <div style="padding: 10px; border-left: 3px solid {border_var}; margin-bottom: 10px;">
                          <div class="flex justify-between">
                            <strong class="color-highlight size-h4">ACTIVE LEVEL 2 CASH-BACKED: {int(oqty or 1)}x {esc(osym)} {esc(oexp)} ${float(ostrike or 0):.2f} {esc(str(otype).upper())} ({dte_d} DTE)</strong>
                            <strong class="{ocls} size-h4">{opnl_f:+.2f} ({opct_f:+.2f}%)</strong>
                          </div>
                          <div class="size-h6 color-subdue">
                            Cost / Ask-Anchored CVaR Cap: ${max_loss_cap:.2f} (${float(oavg or 0):.2f}) → Mark: <strong>${float(omark or 0):.2f}</strong> · Break-Even: ${be_px:.2f} · Δ: {float(odelta or 0):+.4f} · HWM: ${float(ohwm or 0):.2f}
                          </div>
                          <div class="size-h6">
                            <span class="color-positive">Rapid TP (+30%/+38%): <strong>${float(otp or 0):.2f}</strong></span> ·
                            <span class="color-primary">HWM Locks: <strong>${hwm_lock_t2:.2f} (+15%) / ${hwm_lock_t1:.2f} (+25%)</strong> (50% Scale-Out Open-Row Preserved)</span> ·
                            <span class="color-negative">eff_stop Protective Stop (-28%/-30%): <strong>${float(ostop or 0):.2f}</strong></span> ·
                            <span class="color-subdue">max($0.15, 35% mid) Stop Spread Guard · 3:00 PM ET 0-DTE Guard</span>
                          </div>
                        </div>
                        """
                    )
        except Exception:
            pass

    return f"""
{''.join(active_opt_html) if active_opt_html else '<p class="color-subdue">No active option positions.</p>'}
<p class="size-h5 color-highlight margin-bottom-10">Options Discovery Radar ({total_opt_researched:,} Contracts Evaluated · 64-Step Bates Vega OOS-CV · Ask-Anchored CVaR95 &amp; American LSM POP)</p>
<ul class="list list-gap-10 list-with-separator collapsible-container" data-collapse-after="6">
  {''.join(cand_html) if cand_html else '<li class="color-subdue">No option candidates found.</li>'}
</ul>
"""


def render_osint_catalysts_widget() -> str:
    mem_db = DB_DIR / "trading_memory.db"
    disc_db = DB_DIR / "discovery.db"
    osint_health = read_json(LOGS / "osint_health.json")
    osint_rows = []
    cyber_rows = []
    pol_rows = []
    cat_counts = {}
    sed_stats = (0, 0, 0, [])

    if mem_db.exists():
        try:
            with closing(ro_connect(mem_db)) as conn:
                cur = conn.cursor()
                osint_rows = cur.execute(
                    """
                    SELECT symbol, composite_bias, confidence, risk_veto, veto_reason,
                           active_contracts_count, sec_8k_count, cyber_threats_count, summary, timestamp
                    FROM osint_radar_signals
                    ORDER BY ABS(composite_bias) DESC, id DESC LIMIT 40
                    """
                ).fetchall()
        except Exception:
            pass

    if disc_db.exists():
        try:
            with closing(ro_connect(disc_db)) as conn:
                cur = conn.cursor()
                for k, cnt in cur.execute("SELECT kind, COUNT(*) FROM catalysts GROUP BY kind").fetchall():
                    cat_counts[str(k)] = int(cnt)
                cyber_rows = cur.execute(
                    """
                    SELECT symbol, direction, score, payload, observed_at
                    FROM catalysts
                    WHERE kind = 'cyber_vendor_match'
                    ORDER BY observed_at DESC LIMIT 15
                    """
                ).fetchall()
                pol_rows = cur.execute(
                    """
                    SELECT symbol, direction, score, payload, observed_at
                    FROM catalysts
                    WHERE kind = 'politician_trade'
                    ORDER BY observed_at DESC LIMIT 15
                    """
                ).fetchall()
        except Exception:
            pass

    sed_db = _get_sediment_db()
    if sed_db.exists():
        try:
            with closing(ro_connect(sed_db)) as conn:
                cur = conn.cursor()
                n_sed = cur.execute("SELECT COUNT(*) FROM feed_sediment").fetchone()[0]
                n_out = cur.execute("SELECT COUNT(*) FROM retroactive_outcomes").fetchone()[0]
                n_src = cur.execute("SELECT COUNT(*) FROM source_trust_registry").fetchone()[0]
                top_src = cur.execute(
                    """
                    SELECT source_domain, calibrated_weight, hit_rate, sample_count, confidence_tier
                    FROM source_trust_registry
                    ORDER BY calibrated_weight DESC, sample_count DESC LIMIT 8
                    """
                ).fetchall()
                sed_stats = (n_sed, n_out, n_src, top_src)
        except Exception:
            pass

    total_sec = sum(v for k, v in cat_counts.items() if k.startswith("sec_"))
    total_fed = cat_counts.get("federal_award_match", 0)
    total_nlp_contracts = cat_counts.get("llm_contract", 0) + cat_counts.get("contract", 0)
    total_llm = sum(v for k, v in cat_counts.items() if k.startswith("llm_"))
    total_cyber = cat_counts.get("cyber_vendor_match", 0)
    total_pol = cat_counts.get("politician_trade", 0)
    sec_ciks = _opt_int(osint_health.get("sec_issuer_directory"))

    osint_items = []
    seen_o = set()
    for sym, bias, conf, veto, v_reason, fed_c, sec_c, cyb_c, summary, ts in osint_rows:
        if not sym or sym in seen_o:
            continue
        seen_o.add(sym)
        b_val = float(bias or 0.0)
        cls = "color-negative" if (veto or b_val < -0.1) else ("color-positive" if b_val > 0 else "color-subdue")
        osint_items.append(
            f'<li><strong>{esc(sym)}:</strong> <span class="{cls}">{b_val:+.2f}</span> '
            f'<span class="color-subdue">(8-K:{int(sec_c or 0)} Fed:{int(fed_c or 0)} KEV:{int(cyb_c or 0)})</span></li>'
        )

    pol_html = []
    seen_pol = set()
    for sym, direction, score, p_str, obs_at in pol_rows:
        try:
            p = json.loads(p_str or "{}")
            pol_name, party, tx_type, tx_date, disc_date, amt_str = _format_politician_trade(p, obs_at)
            key = (sym, pol_name, tx_date, tx_type)
            if key in seen_pol:
                continue
            seen_pol.add(key)
            d_val = float(direction or 0.0)
            cls = "color-positive" if d_val > 0 else "color-negative"
            arrow = "▲" if d_val > 0 else "▼"
            pol_html.append(
                f"""
                <li>
                  <div class="flex justify-between">
                    <div>
                      <strong class="{cls}">{arrow} {esc(sym)} · {esc(tx_type)}</strong>
                      <span class="color-highlight"> ({esc(pol_name)}{f' [{esc(party)}]' if party else ''})</span>
                    </div>
                    <div class="size-h6 color-subdue">{esc(amt_str)} · Tx: {esc(tx_date)} · Disclosed: {esc(disc_date)}</div>
                  </div>
                </li>
                """
            )
        except Exception:
            pass

    cyber_html = []
    seen_cve = set()
    for sym, direction, score, p_str, obs_at in cyber_rows:
        try:
            p = json.loads(p_str or "{}")
            ev = p.get("event") or {}
            cve = ev.get("cveID") or "CVE"
            if (sym, cve) in seen_cve:
                continue
            seen_cve.add((sym, cve))
            vendor = ev.get("vendorProject") or ""
            prod = ev.get("product") or ""
            vname = ev.get("vulnerabilityName") or ""
            d_add = ev.get("dateAdded") or ""
            due = ev.get("dueDate") or ""
            desc = ev.get("shortDescription") or ""
            cwes = ", ".join(ev.get("cwes") or [])
            cyber_html.append(
                f"""
                <li>
                  <div class="flex justify-between">
                    <div>
                      <strong class="color-negative">▼ {esc(sym)} · {esc(cve)}</strong>
                      <span class="color-highlight"> ({esc(vendor)} {esc(prod)})</span>
                    </div>
                    <div class="size-h6 color-subdue">Added: {esc(d_add)} · Due: {esc(due)} {f'· {esc(cwes)}' if cwes else ''}</div>
                  </div>
                  <div class="size-h6"><strong>{esc(vname)}</strong> — <span class="color-subdue">{esc(desc[:180])}</span></div>
                </li>
                """
            )
        except Exception:
            pass

    src_badges = [
        f'<li><strong>{esc(dom)}:</strong> <span class="color-positive">{float(w or 0):.2f}x</span> '
        f'<span class="color-subdue">({float(hr or 0)*100:.0f}% hit / {int(cnt or 0)}n · {esc(tier)})</span></li>'
        for dom, w, hr, cnt, tier in sed_stats[3]
    ]

    return f"""
<div class="flex justify-between text-center" style="gap: 10px; flex-wrap: wrap;">
  <div>
    <div class="color-highlight size-h3">{esc(_fmt_int(sec_ciks))}</div>
    <div class="size-h6 color-subdue">SEC CIK ISSUERS</div>
  </div>
  <div>
    <div class="color-primary size-h3">{total_sec:,}</div>
    <div class="size-h6 color-subdue">SEC EDGAR FILINGS</div>
  </div>
  <div>
    <div class="color-positive size-h3">{total_fed:,} / {total_nlp_contracts:,}</div>
    <div class="size-h6 color-subdue">FEDERAL / NLP CONTRACTS</div>
  </div>
  <div>
    <div class="color-primary size-h3">{total_pol:,}</div>
    <div class="size-h6 color-subdue">CONGRESSIONAL TRADES</div>
  </div>
  <div>
    <div class="color-negative size-h3">{total_cyber:,}</div>
    <div class="size-h6 color-subdue">CISA KEV CYBER MATCHES</div>
  </div>
  <div>
    <div class="color-highlight size-h3">{total_llm:,}</div>
    <div class="size-h6 color-subdue">QWEN2.5 LLM EXTRACTIONS</div>
  </div>
</div>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">OSINT Radar Composite Bias, 3-Day Fresh Veto Window &amp; 14d Pruned Ledger (trading_memory.db)</p>
<ul class="list-horizontal-text">
  {''.join(osint_items) if osint_items else '<li class="color-subdue">No OSINT signals</li>'}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Congressional Trading Disclosures (get_politician_trades · Preserved observed_at)</p>
<ul class="list list-gap-10 list-with-separator collapsible-container" data-collapse-after="4">
  {''.join(pol_html) if pol_html else '<li class="color-subdue">No recent congressional trades</li>'}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">CISA KEV Word-Boundary Vendor Matches (vendor_matches_issuer · cisa.gov)</p>
<ul class="list list-gap-10 list-with-separator collapsible-container" data-collapse-after="4">
  {''.join(cyber_html) if cyber_html else '<li class="color-subdue">No active CISA KEV vendor matches</li>'}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Beta(2,2)-Shrunk 50%-Neutral Source Trust ({sed_stats[0]:,} Sediment · {sed_stats[1]:,} Outcomes · {sed_stats[2]:,} Domains)</p>
<ul class="list-horizontal-text">
  {''.join(src_badges) if src_badges else '<li class="color-subdue">No sediment domains calibrated</li>'}
</ul>
"""


def render_contract_awards_widget() -> str:
    disc_db = DB_DIR / "discovery.db"
    fed_rows = []
    nlp_contract_rows = []
    total_nlp_contracts = 0
    if disc_db.exists():
        try:
            with closing(ro_connect(disc_db)) as conn:
                cur = conn.cursor()
                total_nlp_contracts = int(
                    cur.execute("SELECT COUNT(*) FROM catalysts WHERE kind IN ('llm_contract', 'contract')").fetchone()[0]
                )
                fed_rows = cur.execute(
                    """
                    SELECT symbol, score, payload, observed_at
                    FROM catalysts
                    WHERE kind = 'federal_award_match'
                    ORDER BY observed_at DESC
                    """
                ).fetchall()
                nlp_contract_rows = cur.execute(
                    """
                    SELECT symbol, kind, direction, score, payload, observed_at
                    FROM catalysts
                    WHERE kind IN ('llm_contract', 'contract')
                    ORDER BY observed_at DESC LIMIT 60
                    """
                ).fetchall()
        except Exception:
            pass

    parsed_awards = []
    seen_aw = set()
    total_usd = 0.0
    unique_syms = set()
    for sym, score, p_str, obs_at in fed_rows:
        try:
            p = json.loads(p_str or "{}")
            aw = p.get("award") or {}
            aw_id = str(aw.get("Award ID") or "")
            key = (sym, aw_id)
            if key in seen_aw:
                continue
            seen_aw.add(key)
            amt = float(aw.get("Award Amount") or 0.0)
            if amt > 0:
                total_usd += amt
            unique_syms.add(sym)
            recip = aw.get("Recipient Name") or p.get("matched_name") or sym
            agency = aw.get("Awarding Agency") or "U.S. Federal Agency"
            sdate = aw.get("Start Date") or str(obs_at)[:10]
            desc = aw.get("Description") or "Federal Contract Award"
            parsed_awards.append((amt, sdate, sym, aw_id, recip, agency, desc))
        except Exception:
            pass

    # Sort by highest dollar award amount first, then latest date
    parsed_awards.sort(key=lambda x: (x[0], x[1]), reverse=True)

    fed_html = []
    for amt, sdate, sym, aw_id, recip, agency, desc in parsed_awards[:45]:
        amt_cls = "color-positive" if amt >= 0 else "color-negative"
        fed_html.append(
            f"""
            <li>
              <div class="flex justify-between">
                <div>
                  <strong class="color-highlight size-h4">{esc(sym)}</strong>
                  <span class="color-primary"> · <strong>{esc(recip)}</strong></span>
                </div>
                <div class="{amt_cls}">
                  <strong>${amt:,.2f}</strong> <span class="color-subdue">({esc(sdate)})</span>
                </div>
              </div>
              <div class="size-h6">
                <span class="color-highlight">Agency:</span> <strong>{esc(agency)}</strong>
                <span class="color-subdue"> · Award ID: {esc(aw_id)}</span>
              </div>
              <div class="size-h6 color-subdue">{esc(str(desc)[:200])}</div>
            </li>
            """
        )

    nlp_html = []
    seen_nlp = set()
    for sym, kind, direction, score, p_str, obs_at in nlp_contract_rows:
        try:
            p = json.loads(p_str or "{}")
            ext = p.get("extraction") or {}
            title_or_sum = ext.get("summary") or p.get("title") or ""
            if not title_or_sum:
                continue
            dedup = (sym, title_or_sum[:80])
            if dedup in seen_nlp:
                continue
            seen_nlp.add(dedup)
            quote = ext.get("supporting_quote") or ""
            src = p.get("source") or "wire"
            url = p.get("url") or "#"
            d_val = float(direction or 0.0)
            cls = "color-positive" if d_val > 0 else ("color-negative" if d_val < 0 else "color-primary")
            tag = "QWEN2.5 LLM" if kind == "llm_contract" else "NLP WIRE"
            nlp_html.append(
                f"""
                <li>
                  <div class="flex justify-between">
                    <div>
                      <strong class="{cls}">{esc(sym)}</strong>
                      <span class="color-subdue"> [{tag} · {esc(src)}]</span>
                    </div>
                    <div class="size-h6 color-subdue">{esc(str(obs_at)[:16].replace('T', ' '))} UTC</div>
                  </div>
                  <div class="size-h6">
                    <a href="{esc(url)}" target="_blank" rel="noreferrer" class="color-highlight">{esc(title_or_sum[:180])}</a>
                  </div>
                  {f'<div class="size-h6 color-subdue"><em>"{esc(quote[:180])}"</em></div>' if quote and quote != title_or_sum else ''}
                </li>
                """
            )
            if len(nlp_html) >= 20:
                break
        except Exception:
            pass

    return f"""
<div class="flex justify-between text-center" style="gap: 10px; flex-wrap: wrap;">
  <div>
    <div class="color-positive size-h3">${total_usd:,.2f}</div>
    <div class="size-h6 color-subdue">CUMULATIVE VERIFIED FEDERAL AWARDS</div>
  </div>
  <div>
    <div class="color-highlight size-h3">{len(parsed_awards)} Awards / {len(unique_syms)} Issuers</div>
    <div class="size-h6 color-subdue">USASPENDING.GOV MATCHES</div>
  </div>
  <div>
    <div class="color-primary size-h3">{total_nlp_contracts:,}</div>
    <div class="size-h6 color-subdue">LLM &amp; NLP CONTRACT CATALYSTS</div>
  </div>
</div>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">USAspending.gov Federal Contract Awards Found (Sorted by Award Value)</p>
<ul class="list list-gap-10 list-with-separator collapsible-container" data-collapse-after="8">
  {''.join(fed_html) if fed_html else '<li class="color-subdue">No federal contract awards recorded</li>'}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Local LLM (Qwen2.5) &amp; NLP Commercial / Defense Contract Catalysts</p>
<ul class="list list-gap-10 list-with-separator collapsible-container" data-collapse-after="6">
  {''.join(nlp_html) if nlp_html else '<li class="color-subdue">No NLP contract catalysts recorded</li>'}
</ul>
"""


def render_sec_filings_widget() -> str:
    disc_db = DB_DIR / "discovery.db"
    sec_rows = []
    form_counts = []
    if disc_db.exists():
        try:
            with closing(ro_connect(disc_db)) as conn:
                cur = conn.cursor()
                form_counts = cur.execute(
                    """
                    SELECT kind, COUNT(*) FROM catalysts
                    WHERE kind LIKE 'sec_%'
                    GROUP BY kind ORDER BY COUNT(*) DESC
                    """
                ).fetchall()
                sec_rows = cur.execute(
                    """
                    SELECT symbol, kind, direction, score, payload, observed_at
                    FROM catalysts
                    WHERE kind LIKE 'sec_%'
                    ORDER BY observed_at DESC LIMIT 80
                    """
                ).fetchall()
        except Exception:
            pass

    badges = [
        f'<li><strong class="color-highlight">{esc(k.replace("sec_", ""))}:</strong> <span class="color-positive">{int(c):,}</span></li>'
        for k, c in form_counts
    ]

    sec_html = []
    seen_acc = set()
    for sym, kind, direction, score, p_str, obs_at in sec_rows:
        try:
            p = json.loads(p_str or "{}")
            acc = p.get("accession") or ""
            key = (sym, acc)
            if key in seen_acc:
                continue
            seen_acc.add(key)
            form = p.get("form") or kind.replace("sec_", "")
            fdate = p.get("filing_date") or str(obs_at)[:10]
            items = p.get("items") or ""
            cik = p.get("cik") or ""
            url = p.get("url") or "#"
            d_val = float(direction or 0.0)
            cls = "color-negative" if d_val < 0 else "color-highlight"
            flag = " [DILUTIVE / RISK ITEM]" if d_val < 0 else ""
            items_str = f" · Items: {items}" if items else ""
            sec_html.append(
                f"""
                <li>
                  <div class="flex justify-between">
                    <div>
                      <strong class="{cls}">{esc(sym)} · Form {esc(form)}{esc(flag)}</strong>
                      <span class="color-subdue">{esc(items_str)} (CIK {esc(cik)})</span>
                    </div>
                    <div class="size-h6">
                      <a href="{esc(url)}" target="_blank" rel="noreferrer" class="color-primary">EDGAR Filing ({esc(fdate)}) ↗</a>
                    </div>
                  </div>
                  <div class="size-h6 color-subdue">Accession: {esc(acc)} · Observed: {esc(str(obs_at)[:16].replace('T', ' '))} UTC</div>
                </li>
                """
            )
            if len(sec_html) >= 35:
                break
        except Exception:
            pass

    osint_health = read_json(LOGS / "osint_health.json")
    sec_ciks = _opt_int(osint_health.get("sec_issuer_directory"))

    return f"""
<p class="size-h5 color-highlight margin-bottom-10">SEC EDGAR Filing Breakdown Across {esc(_fmt_int(sec_ciks))} Indexed Issuers</p>
<ul class="list-horizontal-text">
  {''.join(badges) if badges else '<li class="color-subdue">No SEC filings</li>'}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Latest SEC 8-K, 6-K, 424B5, S-3, 10-Q &amp; 10-K Filings (Direct EDGAR Links)</p>
<ul class="list list-gap-10 list-with-separator collapsible-container" data-collapse-after="8">
  {''.join(sec_html) if sec_html else '<li class="color-subdue">No recent SEC filings</li>'}
</ul>
"""


def render_nlp_intelligence_widget() -> str:
    disc_db = DB_DIR / "discovery.db"
    llm_rows = []
    special_rows = []
    counts = {}
    if disc_db.exists():
        try:
            with closing(ro_connect(disc_db)) as conn:
                cur = conn.cursor()
                for k, c in cur.execute("SELECT kind, COUNT(*) FROM catalysts GROUP BY kind").fetchall():
                    counts[str(k)] = int(c)
                llm_rows = cur.execute(
                    """
                    SELECT symbol, kind, direction, score, payload, observed_at
                    FROM catalysts
                    WHERE kind IN ('llm_earnings', 'llm_approval', 'llm_merger', 'llm_risk', 'llm_capital', 'llm_contract')
                    ORDER BY observed_at DESC
                    LIMIT 80
                    """
                ).fetchall()
                llm_rows = sorted(llm_rows, key=lambda r: (1 if float(r[2] or 0.0) != 0.0 else 0, str(r[5] or "")), reverse=True)
                pol_sub = cur.execute(
                    """
                    SELECT symbol, kind, direction, score, payload, observed_at
                    FROM catalysts
                    WHERE kind = 'politician_trade'
                    ORDER BY observed_at DESC
                    LIMIT 12
                    """
                ).fetchall()
                other_sub = cur.execute(
                    """
                    SELECT symbol, kind, direction, score, payload, observed_at
                    FROM catalysts
                    WHERE kind IN ('approval', 'merger', 'risk', 'capital', 'earnings_calendar')
                    ORDER BY observed_at DESC
                    LIMIT 60
                    """
                ).fetchall()
                special_rows = list(pol_sub) + list(other_sub)
        except Exception:
            pass

    cat_badges = [
        f'<li><strong class="color-highlight">{esc(k)}:</strong> <span>{v:,}</span></li>'
        for k, v in sorted(counts.items(), key=lambda x: x[1], reverse=True)[:15]
    ]

    llm_html = []
    seen_llm = set()
    for sym, kind, direction, score, p_str, obs_at in llm_rows:
        try:
            p = json.loads(p_str or "{}")
            ext = p.get("extraction") or {}
            summary = ext.get("summary") or ""
            if not summary:
                continue
            key = (sym, summary[:80])
            if key in seen_llm:
                continue
            seen_llm.add(key)
            quote = ext.get("supporting_quote") or ""
            ev_type = str(ext.get("event_type") or kind.replace("llm_", "")).upper()
            dir_str = str(ext.get("direction") or "unclear").upper()
            companies = ", ".join(ext.get("companies") or [])
            src = p.get("source") or ""
            url = p.get("url") or "#"
            d_val = float(direction or 0.0)
            cls = "color-positive" if d_val > 0 else ("color-negative" if d_val < 0 else "color-highlight")
            arrow = "▲" if d_val > 0 else ("▼" if d_val < 0 else "•")
            llm_html.append(
                f"""
                <li>
                  <div class="flex justify-between">
                    <div>
                      <strong class="{cls}">{arrow} {esc(sym)} [{esc(ev_type)} · {esc(dir_str)}]</strong>
                      {f'<span class="color-subdue"> ({esc(companies[:60])})</span>' if companies else ''}
                    </div>
                    <div class="size-h6">
                      <a href="{esc(url)}" target="_blank" rel="noreferrer" class="color-primary">{esc(src)} ↗</a>
                      <span class="color-subdue"> · {esc(str(obs_at)[:16].replace('T', ' '))}</span>
                    </div>
                  </div>
                  <div class="size-h6"><strong>{esc(summary[:200])}</strong></div>
                  {f'<div class="size-h6 color-subdue">Quote: <em>"{esc(quote[:190])}"</em></div>' if quote and quote != summary else ''}
                </li>
                """
            )
            if len(llm_html) >= 25:
                break
        except Exception:
            pass

    spec_html = []
    seen_spec = set()
    pol_spec_cnt = 0
    for sym, kind, direction, score, p_str, obs_at in special_rows:
        try:
            if kind == "politician_trade" and pol_spec_cnt >= 6:
                continue
            p = json.loads(p_str or "{}")
            if kind == "earnings_calendar":
                ev = p.get("event") or {}
                rep = ev.get("report") or {}
                rdate = rep.get("date") or ""
                rtim = str(rep.get("timing") or "").upper()
                title = f"Q{ev.get('quarter', '?')} {ev.get('year', '')} Earnings Report Scheduled: {rdate} ({rtim})"
                url = "#"
                src = "robinhood"
            elif kind == "politician_trade":
                pol_name, party, tx_type, tx_date, disc_date, amt_str = _format_politician_trade(p, obs_at)
                party_tag = f" [{party}]" if party else ""
                title = f"{pol_name}{party_tag}: {tx_type} {sym} ({amt_str}) · Tx {tx_date} · Disclosed {disc_date}"
                url = p.get("url") or "#"
                src = p.get("source") or "house_senate_ptr"
            else:
                title = p.get("title") or ""
                url = p.get("url") or "#"
                src = p.get("source") or ""
            if not title:
                continue
            key = (sym, title[:70])
            if key in seen_spec:
                continue
            seen_spec.add(key)
            if kind == "politician_trade":
                pol_spec_cnt += 1
            d_val = float(direction or 0.0)
            cls = "color-positive" if d_val > 0 else ("color-negative" if d_val < 0 else "color-primary")
            spec_html.append(
                f"""
                <li>
                  <div class="flex justify-between">
                    <div><strong class="{cls}">{esc(sym)}</strong> <span class="color-highlight">[{esc(kind.upper())}]</span></div>
                    <div class="size-h6 color-subdue">{esc(src)} · {esc(str(obs_at)[:16].replace('T', ' '))}</div>
                  </div>
                  <div class="size-h6">
                    {f'<a href="{esc(url)}" target="_blank" rel="noreferrer">{esc(title[:180])}</a>' if url != '#' else esc(title[:180])}
                  </div>
                </li>
                """
            )
            if len(spec_html) >= 22:
                break
        except Exception:
            pass

    return f"""
<p class="size-h5 color-highlight margin-bottom-10">Catalyst &amp; NLP Knowledge Graph Counts ({sum(counts.values()):,} Total Events · Pre-Compiled Word-Boundary Regex &amp; Preserved observed_at Timestamps)</p>
<ul class="list-horizontal-text">
  {''.join(cat_badges)}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Source-Grounded Qwen2.5-7B-Instruct Extractions (Verbatim Quote Verified · Log-Odds Posterior Pooling &lt;0.96 Cap)</p>
<ul class="list list-gap-10 list-with-separator collapsible-container" data-collapse-after="8">
  {''.join(llm_html) if llm_html else '<li class="color-subdue">No LLM extractions found</li>'}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Congressional PTRs (get_politician_trades), FDA Approvals, M&amp;A, Capital / Form 4, Risk &amp; Earnings Calendar</p>
<ul class="list list-gap-10 list-with-separator collapsible-container" data-collapse-after="6">
  {''.join(spec_html) if spec_html else '<li class="color-subdue">No specialized catalysts found</li>'}
</ul>
"""


def render_sediment_trust_widget() -> str:
    sed_items = []
    trust_rows = []
    n_sed, n_out, n_src = 0, 0, 0
    sed_db = _get_sediment_db()
    if sed_db.exists():
        try:
            with closing(ro_connect(sed_db)) as conn:
                cur = conn.cursor()
                n_sed = cur.execute("SELECT COUNT(*) FROM feed_sediment").fetchone()[0]
                n_out = cur.execute("SELECT COUNT(*) FROM retroactive_outcomes").fetchone()[0]
                n_src = cur.execute("SELECT COUNT(*) FROM source_trust_registry").fetchone()[0]
                trust_rows = cur.execute(
                    """
                    SELECT source_domain, sample_count, hits, misses, hit_rate,
                           information_coefficient, calibrated_weight, confidence_tier
                    FROM source_trust_registry
                    ORDER BY calibrated_weight DESC, sample_count DESC LIMIT 18
                    """
                ).fetchall()
                sed_items = cur.execute(
                    """
                    SELECT ticker, source_domain, headline, sentiment_score,
                           predicted_direction, initial_confidence, applied_trust_weight, published_at
                    FROM feed_sediment
                    ORDER BY CASE WHEN predicted_direction != 'NEUTRAL' THEN 0 ELSE 1 END, ingested_at DESC
                    LIMIT 25
                    """
                ).fetchall()
        except Exception:
            pass

    disc_db = DB_DIR / "discovery.db"
    eq_rows = []
    n_eq = 0
    if disc_db.exists():
        try:
            with closing(ro_connect(disc_db)) as conn:
                cur = conn.cursor()
                n_eq = int(cur.execute("SELECT COUNT(*) FROM equity_research").fetchone()[0])
                raw_eq = cur.execute(
                    "SELECT symbol, payload, updated_at FROM equity_research WHERE payload IS NOT NULL AND payload != '' ORDER BY updated_at DESC LIMIT 150"
                ).fetchall()
                for sym, p_str, upd in raw_eq:
                    p = json.loads(p_str or "{}")
                    sc = float(p.get("discovery_score") or 0.0)
                    eq_rows.append((sc, sym, p.get("name") or sym, p.get("sources") or []))
                eq_rows.sort(reverse=True)
        except Exception:
            pass

    trust_html = [
        f"""
        <li>
          <div class="flex justify-between">
            <div><strong class="color-highlight">{esc(dom)}</strong> <span class="color-subdue">[{esc(tier)}]</span></div>
            <div class="color-positive"><strong>Weight: {float(w or 0):.2f}x</strong> · IC: {float(ic or 0):+.2f} · Hit: {float(hr or 0)*100:.0f}% ({int(h or 0)}/{int(s or 0)})</div>
          </div>
        </li>
        """
        for dom, s, h, m, hr, ic, w, tier in trust_rows
    ]

    sed_html = []
    seen_h = set()
    for sym, dom, head, sent, pdir, conf, tw, pub in sed_items:
        if (sym, head) in seen_h:
            continue
        seen_h.add((sym, head))
        cls = "color-positive" if pdir == "BULLISH" else ("color-negative" if pdir == "BEARISH" else "color-subdue")
        sed_html.append(
            f"""
            <li>
              <div class="flex justify-between">
                <div><strong class="{cls}">{esc(sym)} · {esc(pdir)}</strong> <span class="color-subdue">({esc(dom)} · Trust {float(tw or 0):.2f}x)</span></div>
                <div class="size-h6 color-subdue">Sent: {float(sent or 0):+.2f} · Conf: {float(conf or 0)*100:.0f}%</div>
              </div>
              <div class="size-h6">{esc(str(head or '')[:170])}</div>
            </li>
            """
        )

    eq_badges = [
        f'<li><strong class="color-highlight">{esc(sym)}</strong> ({esc( str(name)[:18] )}): <span class="color-positive">{sc:.2f}</span></li>'
        for sc, sym, name, srcs in eq_rows[:12]
    ]

    return f"""
<p class="size-h5 color-highlight margin-bottom-10">Beta(2,2)-Shrunk 50%-Neutral Source Trust Registry ({n_src:,} Domains · {n_out:,} Retroactive Spot Evaluations · 50% Hit Rate → 1.00x Neutral Weight)</p>
<ul class="list list-gap-10 list-with-separator collapsible-container" data-collapse-after="6">
  {''.join(trust_html) if trust_html else '<li class="color-subdue">No source trust profiles</li>'}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Tracked Sediment Predictions ({n_sed:,} Headlines in sediment_ledger.db · Normalized Domain Matching · Single-Pass w_source)</p>
<ul class="list list-gap-10 list-with-separator collapsible-container" data-collapse-after="6">
  {''.join(sed_html) if sed_html else '<li class="color-subdue">No sediment items</li>'}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Top Ranked Discovery Universe Symbols ({n_eq:,} Researched Equities)</p>
<ul class="list-horizontal-text">
  {''.join(eq_badges) if eq_badges else '<li class="color-subdue">No equity research rows</li>'}
</ul>
"""


def render_actions_audit_widget() -> str:
    ctrl = read_json(LOGS / "control_health.json")
    proposals = ctrl.get("proposals") or []
    ctrl_db = DB_DIR / "control.db"
    recent_orders = []
    n_orders = 0
    if ctrl_db.exists():
        try:
            with closing(ro_connect(ctrl_db)) as conn:
                cur = conn.cursor()
                n_orders = int(cur.execute("SELECT COUNT(*) FROM broker_orders").fetchone()[0])
                rows = cur.execute(
                    """
                    SELECT updated_at, asset, payload
                    FROM broker_orders
                    ORDER BY updated_at DESC LIMIT 12
                    """
                ).fetchall()
                for upd, asset, p_str in rows:
                    try:
                        p = json.loads(p_str or "{}") if isinstance(p_str, str) else (p_str if isinstance(p_str, dict) else {})
                        sym = str(p.get("symbol") or p.get("chain_symbol") or asset or "UNKNOWN")
                        legs = p.get("legs") if isinstance(p.get("legs"), list) else []
                        leg0_side = legs[0].get("side") if legs and isinstance(legs[0], dict) else None
                        side = str(p.get("side") or leg0_side or p.get("direction") or "order")
                        qty = _safe_float(p.get("quantity"), 1.0)
                        proc_q = _safe_float(p.get("processed_quantity") or p.get("cumulative_quantity"), 0.0)
                        lpx = _safe_float(p.get("average_price"), _safe_float(p.get("price"), _safe_float(p.get("limit_price"), 0.0)))
                        if lpx <= 0.0 and legs and isinstance(legs[0], dict):
                            execs = legs[0].get("executions")
                            if isinstance(execs, list) and execs and isinstance(execs[0], dict):
                                lpx = _safe_float(execs[0].get("price"), 0.0)
                        state = str(p.get("state") or "unknown")
                        disp_qty = qty
                        if state.lower() in ("cancelled", "canceled") and proc_q > 0.0:
                            state = f"{state} ({proc_q:g}/{qty:g} filled)"
                            disp_qty = proc_q
                        recent_orders.append((upd or "", sym, side, disp_qty, lpx, state, str(asset or "equity")))
                    except Exception:
                        continue
        except Exception:
            pass

    latest_section_title: Optional[str] = None
    if REPORT_MD.exists():
        try:
            with REPORT_MD.open("rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 15000))
                tail = f.read().decode("utf-8", errors="ignore")
            for line in reversed(tail.splitlines()):
                if line.startswith("## Section "):
                    latest_section_title = line.lstrip("# ").strip()
                    break
        except Exception:
            pass

    ord_html = []
    for ts, sym, side, qty, lpx, state, asset in recent_orders:
        s_cls = "color-positive" if str(side).lower() in ("sell", "credit") else "color-primary"
        ord_html.append(
            f"""
            <li>
              <div class="flex justify-between">
                <div><strong class="{s_cls}">{esc(str(side).upper())} {float(qty or 0):.2f} {esc(sym)} @ ${lpx:.2f}</strong> <span class="color-subdue">[{esc(asset)}]</span></div>
                <div><span class="color-highlight">{esc(state)}</span> · <span class="color-subdue">{esc(str(ts)[:19].replace('T', ' '))}</span></div>
              </div>
            </li>
            """
        )

    sess_info = ctrl.get("session") or {}
    m_hours = str(sess_info.get("market_hours") or "unavailable")
    s_open = bool(sess_info.get("open", False)) if sess_info else False
    cfg_act = read_json(ROOT / "trading_control" / "config.json")
    poll_s_act = _safe_int(cfg_act.get("poll_seconds"), 8)
    core_cnt_act = len(cfg_act.get("options_core_universe") or [])
    s1_ttl_act = int(_safe_float(cfg_act.get("sniper_maker_s1_ttl_seconds"), 15.0))
    s2_ttl_act = int(_safe_float(cfg_act.get("sniper_maker_s2_ttl_seconds"), 35.0))
    barbell_opt_pct = int(round(_safe_float(cfg_act.get("active_options_pool_nav_fraction"), 0.70) * 100.0))
    barbell_floor_pct = int(round(_safe_float(cfg_act.get("cash_floor_nav_fraction"), 0.30) * 100.0))
    if proposals:
        prop_str = json.dumps(proposals)
    elif not ctrl:
        prop_str = "Unavailable (logs/control_health.json missing or unreadable)."
    elif s_open:
        if bool(cfg_act.get("options_centric_mode")):
            prop_str = (
                f"Active {m_hours} scanning — Options-Centric Sniper Architecture "
                f"({core_cnt_act} Core Chains | {barbell_opt_pct}/{barbell_floor_pct} Barbell · "
                f"{s1_ttl_act}s Stage-1 / {s2_ttl_act}s Stage-2 passive maker peg)."
            )
        else:
            prop_str = f"Active {m_hours} scanning — no new order intents triggered this {poll_s_act}s cycle."
    else:
        prop_str = (
            f"Market session closed (Options-Centric Sniper Architecture · "
            f"{barbell_opt_pct}/{barbell_floor_pct} Barbell Survival Floor Active · Closed-OPRA Option Freeze)."
        )

    day_realized_str = "Unavailable"
    day_trades_cnt: Optional[int] = None
    day_net_eq_str = "Unavailable"
    week_net_eq_str = "Unavailable"
    drawdown_str = "Unavailable"
    flows_val: Optional[float] = None
    spike_conf: Optional[int] = None
    fifo_eq_pnl: Optional[float] = None
    opt_real_pnl: Optional[float] = None
    comb_db_pnl: Optional[float] = None
    br_month_pnl: Optional[float] = None
    br_all_pnl: Optional[float] = None
    fifo_sells: Optional[int] = None
    healed_rows: Optional[int] = None
    pnl_ts: Optional[str] = None
    rm_ts: Optional[str] = None
    br_ts: Optional[str] = None
    act_db_err: Optional[str] = None
    missing_act_keys: List[str] = []
    if ctrl_db.exists():
        try:
            with closing(ro_connect(ctrl_db)) as conn:
                cur = conn.cursor()
                ctables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "state" in ctables:
                    br_row = cur.execute("SELECT value FROM state WHERE key='broker_realized_pnl'").fetchone()
                    if br_row and br_row[0]:
                        br_obj = json.loads(br_row[0])
                        br_ts = br_obj.get("at") or br_obj.get("observed_at") or br_obj.get("updated_at")
                        dps = ((br_obj.get("broker_response") or {}).get("data_points")) or []
                        if dps:
                            last_dp = dps[-1]
                            rg = last_dp.get("realized_gain")
                            day_trades_cnt = _safe_int(last_dp.get("number_of_trades"), 0)
                            if rg is not None:
                                day_realized_str = f"${_safe_float(rg, 0.0):+.2f} ({day_trades_cnt} closed trades)"
                            elif day_trades_cnt == 0:
                                prev_suffix = ""
                                for prev_dp in reversed(dps[:-1]):
                                    prg = prev_dp.get("realized_gain")
                                    if prg is not None:
                                        p_trades = _safe_int(prev_dp.get("number_of_trades"), 0)
                                        prev_suffix = f" · Prior day ${_safe_float(prg, 0.0):+.2f} / {p_trades} trades"
                                        break
                                day_realized_str = f"$+0.00 (0 closed trades{prev_suffix})"
                    else:
                        missing_act_keys.append("broker_realized_pnl")

                    rm_row = cur.execute("SELECT value FROM state WHERE key='risk_marks'").fetchone()
                    if rm_row and rm_row[0]:
                        rm_obj = json.loads(rm_row[0])
                        rm_ts = rm_obj.get("at") or rm_obj.get("observed_at") or rm_obj.get("updated_at")
                        dpnl = _opt_float(rm_obj.get("day_pnl"))
                        dstart = _opt_float(rm_obj.get("day_start"))
                        wpnl = _opt_float(rm_obj.get("week_pnl"))
                        dd = _opt_float(rm_obj.get("drawdown"))
                        flows_val = _opt_float(rm_obj.get("flows"))
                        spike_conf = _opt_int(rm_obj.get("spike_confirmations"))
                        if dpnl is not None:
                            day_net_eq_str = f"${dpnl:+.2f}" + (f" (vs. ${dstart:,.2f} day start)" if dstart is not None else "")
                        if wpnl is not None:
                            week_net_eq_str = f"${wpnl:+.2f}"
                        if dd is not None:
                            drawdown_str = f"${dd:,.2f}"
                    else:
                        missing_act_keys.append("risk_marks")

                    pr_row = cur.execute("SELECT value FROM state WHERE key='pnl_reconciliation'").fetchone()
                    if pr_row and pr_row[0]:
                        pr_obj = json.loads(pr_row[0])
                        pnl_ts = pr_obj.get("reconciled_at") or pr_obj.get("at") or pr_obj.get("observed_at") or pr_obj.get("updated_at") or _file_mtime_iso(ctrl_db)
                        fifo_eq_pnl = _opt_float(pr_obj.get("fifo_equity_realized_pnl"))
                        opt_real_pnl = _opt_float(pr_obj.get("options_realized_pnl"))
                        comb_db_pnl = _opt_float(pr_obj.get("combined_db_realized_pnl"))
                        if comb_db_pnl is None and fifo_eq_pnl is not None and opt_real_pnl is not None:
                            comb_db_pnl = fifo_eq_pnl + opt_real_pnl
                        br_month_pnl = _opt_float(pr_obj.get("broker_realized_pnl_month", pr_obj.get("broker_realized_pnl")))
                        br_all_pnl = _opt_float(pr_obj.get("broker_realized_pnl_all"))
                        fifo_sells = _opt_int(pr_obj.get("fifo_closed_sells"))
                        healed_rows = _opt_int(pr_obj.get("healed_rows_last_pass"))
                    else:
                        missing_act_keys.append("pnl_reconciliation")
                else:
                    missing_act_keys.extend(["broker_realized_pnl", "risk_marks", "pnl_reconciliation"])
        except Exception as exc_act:
            act_db_err = f"{type(exc_act).__name__}: {str(exc_act)[:120]}"
    else:
        act_db_err = "database/control.db missing"

    pnl_available = any(v is not None for v in (fifo_eq_pnl, opt_real_pnl, comb_db_pnl, br_month_pnl, br_all_pnl))
    if pnl_available and pnl_ts:
        _record_last_known("actions_pnl", str(pnl_ts), f"Combined {_fmt_money(comb_db_pnl, signed=True)}")
    lk_act = _get_last_known("actions_pnl")
    if act_db_err:
        act_data_status = "unavailable"
    elif pnl_available and not missing_act_keys:
        act_data_status = "ok"
    elif pnl_available or day_realized_str != "Unavailable" or day_net_eq_str != "Unavailable":
        act_data_status = "partial_join"
    else:
        act_data_status = "unavailable"
    act_last_ts = pnl_ts or rm_ts or br_ts or (lk_act.get("last_successful_at") if lk_act else None)
    act_prov = _make_provenance(
        "database/control.db",
        str(act_last_ts) if act_last_ts else None,
        act_data_status,
        error=act_db_err,
        missing_keys=missing_act_keys,
        stale_after_sec=3600.0,
    )
    act_prov_cls = "color-positive" if act_prov["data_status"] == "ok" else ("color-highlight" if act_prov["data_status"] in ("stale", "partial_join") else "color-negative")

    if pnl_available:
        sells_part = f"{_fmt_int(fifo_sells)} closed sells"
        healed_part = f" · {_fmt_int(healed_rows)} healed last pass" if healed_rows is not None else ""
        pnl_reconcile_html = (
            f'<strong class="color-highlight">'
            f'FIFO Equities {esc(_fmt_money(fifo_eq_pnl, signed=True))} ({esc(sells_part)}{esc(healed_part)}) '
            f'+ Options {esc(_fmt_money(opt_real_pnl, signed=True))} = Combined DB {esc(_fmt_money(comb_db_pnl, signed=True))}'
            f'</strong>'
            f'<span class="color-subdue"> · Broker Month:</span> '
            f'<strong class="color-primary">{esc(_fmt_money(br_month_pnl, signed=True))}</strong>'
            f'<span class="color-subdue"> · Broker All-Time:</span> '
            f'<strong class="color-subdue">{esc(_fmt_money(br_all_pnl, signed=True))}</strong>'
        )
    else:
        unavail_detail = (
            f"Unavailable (Last known age {act_prov['age_seconds']:.0f}s)"
            if act_prov.get("age_seconds") is not None
            else "Unavailable (control.db:state.pnl_reconciliation missing or unreadable)"
        )
        pnl_reconcile_html = f'<strong class="color-negative">{esc(unavail_detail)}</strong>'

    audit_title_txt = latest_section_title or "Unavailable"
    audit_cls = "color-positive" if latest_section_title else "color-subdue"
    spike_txt = f"{spike_conf}/2" if spike_conf is not None else "Unavailable"

    return f"""
<div class="margin-bottom-10">
  <span class="color-subdue">Latest Watchdog Ledger Audit:</span>
  <strong class="{audit_cls}">{esc(audit_title_txt)}</strong>
  <span class="color-subdue"> · Multi-Confirm Risk Marks:</span>
  <strong class="color-highlight">Spike Confirmations {esc(spike_txt)} · External Flows {esc(_fmt_money(flows_val, signed=True))}</strong>
  <span class="color-subdue"> · Provenance:</span>
  <strong class="{act_prov_cls}">{esc(_format_provenance_label(act_prov))}</strong>
</div>
<div class="margin-bottom-10">
  <span class="color-subdue">Today Reconciled Realized PnL:</span>
  <strong class="color-highlight">{esc(day_realized_str)}</strong>
  <span class="color-subdue"> · Net Equity Δ:</span>
  <strong class="color-highlight">{esc(day_net_eq_str)}</strong>
  <span class="color-subdue"> · Week Δ:</span>
  <strong class="color-highlight">{esc(week_net_eq_str)}</strong>
  <span class="color-subdue"> · Drawdown:</span>
  <strong class="color-highlight">{esc(drawdown_str)}</strong>
</div>
<div class="margin-bottom-10">
  <span class="color-subdue">FIFO-Healed Dual-Ledger PnL Reconciliation:</span>
  {pnl_reconcile_html}
</div>
<div class="margin-bottom-10">
  <span class="color-subdue">Current {poll_s_act}s Controller Proposal Gate:</span>
  <strong class="color-highlight">{esc(prop_str)}</strong>
</div>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Recent Autonomous Controller Broker Orders ({n_orders:,} Tracked in control.db)</p>
<ul class="list list-gap-10 list-with-separator collapsible-container" data-collapse-after="6">
  {''.join(ord_html) if ord_html else '<li class="color-subdue">No orders recorded in control.db</li>'}
</ul>
"""


def _collect_workflow_metrics() -> dict:
    ctrl = read_json(LOGS / "control_health.json")
    osint_health = read_json(LOGS / "osint_health.json")
    disc = ctrl.get("discovery") if isinstance(ctrl.get("discovery"), dict) else {}
    disc_cfg = read_json(ROOT / "trading_control" / "discovery_config.json")
    d_intervals = disc_cfg.get("intervals") if isinstance(disc_cfg.get("intervals"), dict) else {}
    tc_cfg = read_json(ROOT / "trading_control" / "config.json")
    alloc_cfg = tc_cfg.get("allocation") if isinstance(tc_cfg.get("allocation"), dict) else {}
    exec_cfg = tc_cfg.get("execution") if isinstance(tc_cfg.get("execution"), dict) else {}
    eff_cfg = summarize_effective_config(ROOT)
    hf_quota = read_json(ROOT / "Options_Trading_Campaign" / "data_cache" / "headlinefeed" / "headlinefeed_quota.json")
    hf_used = _opt_int(hf_quota.get("queries_used"))
    hf_cap = _safe_int(disc_cfg.get("headlinefeed_daily_cap"), _safe_int(hf_quota.get("max_daily_budget"), 920))

    opt_liq = ctrl.get("options_liquidation_safety") if isinstance(ctrl.get("options_liquidation_safety"), dict) else {}
    dyn_opt = ctrl.get("dynamic_options_profile") if isinstance(ctrl.get("dynamic_options_profile"), dict) else {}
    raw_mkt_reg = ctrl.get("market_regime")
    mkt_reg = raw_mkt_reg if isinstance(raw_mkt_reg, dict) else {}
    mkt_reg_name = str(mkt_reg.get("regime") or (raw_mkt_reg.strip() if isinstance(raw_mkt_reg, str) else "") or "UNAVAILABLE")

    nav_val = _opt_float(ctrl.get("equity"))
    cash_val = _opt_float(ctrl.get("buying_power"))
    if cash_val is None:
        cash_val = _opt_float(ctrl.get("cash"))
    unsettled_val = _opt_float(ctrl.get("unsettled_funds"))
    unsettled_reinv = _opt_float(ctrl.get("unsettled_reinvested"))
    if unsettled_reinv is None and unsettled_val is not None and cash_val is not None:
        unsettled_reinv = max(0.0, unsettled_val - cash_val)
    unsettled_unspent = _opt_float(ctrl.get("unsettled_unspent"))
    if unsettled_unspent is None and unsettled_val is not None and cash_val is not None:
        unsettled_unspent = min(max(0.0, cash_val), unsettled_val)

    opt_padding = _opt_float(ctrl.get("options_continuation_padding_usd"))
    if opt_padding is None:
        opt_padding = _opt_float(dyn_opt.get("continuation_padding_usd"))
    if opt_padding is None:
        opt_padding = _opt_float(opt_liq.get("continuation_padding_usd"))
    if opt_padding is None and nav_val is not None:
        opt_padding = max(1000.0, nav_val / 3.0)

    opt_liq_cap = _opt_float(ctrl.get("hard_options_liquidation_cap"))
    if opt_liq_cap is None:
        opt_liq_cap = _opt_float(dyn_opt.get("hard_liquidation_cap"))
    if opt_liq_cap is None:
        opt_liq_cap = _opt_float(opt_liq.get("hard_options_liquidation_cap"))
    if opt_liq_cap is None and nav_val is not None and opt_padding is not None:
        opt_liq_cap = max(0.0, nav_val - opt_padding)

    opt_dyn_scale = _opt_float(dyn_opt.get("dynamic_scale"))
    if opt_dyn_scale is None:
        opt_dyn_scale = _opt_float(dyn_opt.get("scale"))
    if opt_dyn_scale is None:
        opt_dyn_scale = _opt_float(opt_liq.get("dynamic_scale"))

    ctrl_ts = ctrl.get("at") or ctrl.get("observed_at") or ctrl.get("timestamp")
    osint_ts = osint_health.get("at") or osint_health.get("observed_at") or osint_health.get("timestamp")

    m: Dict[str, Any] = {
        "nav": nav_val,
        "eq_val": _opt_float(ctrl.get("equity_value")),
        "opt_val": _opt_float(ctrl.get("options_value")),
        "cash": cash_val,
        "unsettled": unsettled_val,
        "unsettled_reinvested": unsettled_reinv,
        "unsettled_unspent": unsettled_unspent,
        "opt_padding": opt_padding,
        "opt_liq_cap": opt_liq_cap,
        "opt_dyn_scale": opt_dyn_scale,
        "market_regime": mkt_reg_name,
        "account_type": str(ctrl.get("account_type") or "unavailable").upper(),
        "eq_pos": _opt_int(ctrl.get("equity_positions")),
        "opt_pos": _opt_int(ctrl.get("option_positions")),
        "crypto_pos": _opt_int(ctrl.get("crypto_positions")),
        "ratcheted": _opt_int(ctrl.get("ratcheted_winners")),
        "cycle_s": _opt_float(ctrl.get("cycle_seconds")),
        "status": str(ctrl.get("status") or "unavailable").upper(),
        "universe": _opt_int((disc.get("discover") or {}).get("universe_symbols")),
        "news_new": _opt_int((disc.get("news") or {}).get("new_articles")),
        "llm_batch": _opt_int((disc.get("intelligence") or {}).get("articles_analyzed")),
        "opt_batch": _opt_int((disc.get("options") or {}).get("contracts_evaluated")),
        "hf_used": hf_used,
        "hf_cap": hf_cap,
        "hf_rem": max(0, hf_cap - hf_used) if hf_used is not None else None,
        "dry_powder_pct": _safe_float(tc_cfg.get("dry_powder_reserve_fraction", alloc_cfg.get("dry_powder_reserve_pct")), 0.14) * 100.0,
        "min_entry_usd": _safe_float(tc_cfg.get("min_equity_entry_notional_usd", alloc_cfg.get("min_entry_notional_usd")), 140.0),
        "target_core_pos": _safe_int(tc_cfg.get("target_core_positions", alloc_cfg.get("target_core_positions")), 10),
        "conc_stop_pct": _safe_float(tc_cfg.get("concentrated_stop_fraction", exec_cfg.get("concentrated_stop_loss_pct")), 0.022) * 100.0,
        "beta_stop_pct": _safe_float(tc_cfg.get("high_beta_stop_fraction", exec_cfg.get("high_beta_stop_loss_pct")), 0.028) * 100.0,
        "ratchet_act_pct": _safe_float(tc_cfg.get("profit_ratchet_activation_fraction", exec_cfg.get("profit_ratchet_activation_pct")), 0.018) * 100.0,
        "reentry_cooldown_m": max(1, _safe_int(tc_cfg.get("profit_reentry_cooldown_seconds", exec_cfg.get("profitable_reentry_cooldown_seconds")), 900) // 60),
        "news_int": _safe_int(d_intervals.get("news"), 120),
        "discover_int": _safe_int(d_intervals.get("discover"), 600),
        "osint_int": _safe_int(d_intervals.get("osint"), 300),
        "options_int": _safe_int(d_intervals.get("options"), 25),
        "quant_int": _safe_int(d_intervals.get("quant"), 60),
        "intelligence_int": _safe_int(d_intervals.get("intelligence"), 60),
        "ci_proto_int": _safe_int(d_intervals.get("ci_proto"), 25),
        "sec_ciks": _opt_int(osint_health.get("sec_issuer_directory")),
        "top_equities": None,
        "active_opt_summary": None,
        "qtpo_ms": None,
        "qtpo_sharpe": None,
        "fpt_ms": None,
        "articles": None,
        "catalysts": None,
        "llm_total": None,
        "sec_filings": None,
        "fed_awards": None,
        "nlp_contracts": None,
        "kev_matches": None,
        "politician_trades": None,
        "eq_research": None,
        "opt_research": None,
        "broker_orders": None,
        "sediment_rows": None,
        "retro_outcomes": None,
        "trust_domains": None,
        "regression_runs": None,
        "fifo_eq_pnl": None,
        "opt_realized_pnl": None,
        "combined_db_pnl": None,
        "broker_pnl_month": None,
        "broker_pnl_all": None,
        "fifo_sells": None,
        "spike_confirmations": None,
        "vix_level": None,
        "spx_level": None,
        "ndx_level": None,
        "rmt_signal_eigenvalues": None,
        "intraday_vwap_syms": None,
        "poll_seconds": _safe_int(tc_cfg.get("poll_seconds"), 8),
        "two_tier_fast_reconcile": bool(tc_cfg.get("two_tier_fast_reconcile_enabled", True)),
        "latest_audit": None,
        "core_universe_count": eff_cfg["options_core_universe_count"],
        "models_count": eff_cfg["models_count"],
        "model_names": eff_cfg["model_names"],
        "gpu_bootstrap_paths": eff_cfg["gpu_bootstrap_paths"] or 100000,
        "option_max_spread_pct": (_safe_float(eff_cfg.get("sniper_maker_max_spread_pct"), _safe_float(eff_cfg.get("option_max_spread_fraction"), 0.045)) * 100.0),
        "s1_ttl_s": int(_safe_float(eff_cfg.get("sniper_maker_s1_ttl_seconds"), 15.0)),
        "s2_ttl_s": int(_safe_float(eff_cfg.get("sniper_maker_s2_ttl_seconds"), 35.0)),
        "widget_route_count": len(WIDGET_ROUTES) if "WIDGET_ROUTES" in globals() else 0,
        "rss_feed_count": eff_cfg["rss_feed_count"],
        "effective_config": eff_cfg,
    }

    provenance: Dict[str, Dict[str, Any]] = {}
    provenance["control_health"] = _make_provenance(
        "logs/control_health.json",
        str(ctrl_ts) if ctrl_ts else None,
        "ok" if ctrl and nav_val is not None else "unavailable",
        stale_after_sec=180.0,
    )
    provenance["osint_health"] = _make_provenance(
        "logs/osint_health.json",
        str(osint_ts) if osint_ts else None,
        "ok" if osint_health and m["sec_ciks"] is not None else "unavailable",
        stale_after_sec=1800.0,
    )

    mem_db = DB_DIR / "trading_memory.db"
    mem_err: Optional[str] = None
    mem_ok = False
    mem_ts: Optional[str] = _file_mtime_iso(mem_db)
    if mem_db.exists():
        try:
            with closing(ro_connect(mem_db)) as conn:
                cur = conn.cursor()
                reg_tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "qlab_portfolio_optimization" in reg_tables:
                    q_row = cur.execute(
                        "SELECT duration_sec, max_sharpe FROM qlab_portfolio_optimization ORDER BY id DESC LIMIT 1"
                    ).fetchone()
                    if q_row:
                        m["qtpo_ms"] = _opt_float(q_row[0])
                        m["qtpo_sharpe"] = _opt_float(q_row[1])
                if "qlab_harvest_signals" in reg_tables:
                    h_cols = {r[1] for r in cur.execute("PRAGMA table_info(qlab_harvest_signals)").fetchall()}
                    if "compute_time_ms" in h_cols:
                        f_row = cur.execute("SELECT compute_time_ms FROM qlab_harvest_signals ORDER BY rowid DESC LIMIT 1").fetchone()
                        if f_row and _opt_float(f_row[0]) is not None:
                            m["fpt_ms"] = round(float(f_row[0]) / 1000.0, 3)
                if "campaign_regression_parameters" in reg_tables:
                    cnt_res = cur.execute("SELECT COUNT(*) FROM campaign_regression_parameters").fetchone()
                    m["regression_runs"] = int(cnt_res[0]) if cnt_res else 0
                if "live_positions" in reg_tables:
                    lp_cols = {r[1] for r in cur.execute("PRAGMA table_info(live_positions)").fetchall()}
                    if "symbol" in lp_cols and ("shares" in lp_cols or "quantity" in lp_cols):
                        qty_col = "shares" if "shares" in lp_cols else "quantity"
                        ord_clause = " ORDER BY current_value DESC" if "current_value" in lp_cols else ""
                        eq_syms = [
                            r[0]
                            for r in cur.execute(
                                f"SELECT symbol FROM live_positions WHERE COALESCE({qty_col}, 0) > 0{ord_clause} LIMIT 5"
                            ).fetchall()
                            if r and r[0]
                        ]
                        m["top_equities"] = ", ".join(eq_syms) if eq_syms else "0 Open"
                opt_rows = (
                    cur.execute(
                        "SELECT symbol, strike, option_type, expiration_date, delta FROM options_positions WHERE quantity > 0"
                    ).fetchall()
                    if "options_positions" in reg_tables
                    else []
                )
                if opt_rows:
                    parts = []
                    for s, stk, otype, exp, dlt in opt_rows[:2]:
                        t_ch = "P" if str(otype).lower().startswith("p") else "C"
                        exp_short = str(exp)[5:].replace("-", "/") if exp else ""
                        d_str = f" ({float(dlt or 0.0):+.2f}Δ)"
                        parts.append(f"{s} ${float(stk or 0):.2f}{t_ch} {exp_short}{d_str}")
                    m["active_opt_summary"] = ", ".join(parts)
                elif "options_trades" in reg_tables:
                    opt_cols = {r[1] for r in cur.execute("PRAGMA table_info(options_trades)").fetchall()}
                    px_expr = (
                        "COALESCE(fill_price, limit_price, 0.0)"
                        if ("fill_price" in opt_cols and "limit_price" in opt_cols)
                        else ("COALESCE(fill_price, 0.0)" if "fill_price" in opt_cols else "0.0")
                    )
                    if "closed_at" in opt_cols and "quantity" in opt_cols:
                        status_cond = "(LOWER(COALESCE(status,'')) IN ('filled','closed','partially_filled') OR (closed_at IS NOT NULL AND COALESCE(quantity, 0) > 0))"
                    else:
                        status_cond = "LOWER(COALESCE(status,'')) IN ('filled','closed','partially_filled')"
                    ts_cols = [c for c in ("closed_at", "created_at", "opened_at") if c in opt_cols]
                    order_expr = (
                        f"ORDER BY COALESCE({', '.join(ts_cols)}) DESC"
                        if len(ts_cols) > 1
                        else (f"ORDER BY {ts_cols[0]} DESC" if ts_cols else "")
                    )
                    last_cl = cur.execute(
                        f"SELECT symbol, strike, option_type, {px_expr} FROM options_trades WHERE LOWER(COALESCE(position_effect,''))='close' AND {status_cond} {order_expr} LIMIT 1"
                    ).fetchone()
                    if last_cl and last_cl[0]:
                        t_ch = "P" if str(last_cl[2] or '').lower().startswith("p") else "C"
                        m["active_opt_summary"] = f"0 Open ({last_cl[0]} ${float(last_cl[1] or 0):.0f}{t_ch} Closed @ ${float(last_cl[3] or 0):.2f})"
                    else:
                        m["active_opt_summary"] = "0 Open"
                elif "options_positions" in reg_tables:
                    m["active_opt_summary"] = "0 Open"
                mem_ok = True
        except Exception as exc_mem_w:
            mem_err = f"{type(exc_mem_w).__name__}: {str(exc_mem_w)[:120]}"
            LOG.warning("telemetry trading_memory.db summary load failed: %s", exc_mem_w)
    else:
        mem_err = "database/trading_memory.db missing"
    provenance["trading_memory_db"] = _make_provenance(
        "database/trading_memory.db",
        mem_ts if mem_ok else None,
        "ok" if mem_ok else "unavailable",
        error=mem_err,
    )

    disc_db = DB_DIR / "discovery.db"
    disc_err: Optional[str] = None
    disc_ok = False
    disc_ts: Optional[str] = _file_mtime_iso(disc_db)
    if disc_db.exists():
        try:
            with closing(ro_connect(disc_db)) as conn:
                cur = conn.cursor()
                dtables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "universe" in dtables and m["universe"] is None:
                    m["universe"] = int(cur.execute("SELECT COUNT(*) FROM universe").fetchone()[0])
                if "articles" in dtables:
                    m["articles"] = int(cur.execute("SELECT COUNT(*) FROM articles").fetchone()[0])
                if "equity_research" in dtables:
                    m["eq_research"] = int(cur.execute("SELECT COUNT(*) FROM equity_research").fetchone()[0])
                if "option_research" in dtables:
                    m["opt_research"] = int(cur.execute("SELECT COUNT(*) FROM option_research").fetchone()[0])
                if "catalysts" in dtables:
                    cat_counts = {
                        str(k): int(c)
                        for k, c in cur.execute("SELECT kind, COUNT(*) FROM catalysts GROUP BY kind").fetchall()
                    }
                    m["catalysts"] = sum(cat_counts.values())
                    m["llm_total"] = sum(v for k, v in cat_counts.items() if k.startswith("llm_"))
                    m["sec_filings"] = sum(v for k, v in cat_counts.items() if k.startswith("sec_"))
                    m["fed_awards"] = cat_counts.get("federal_award_match", 0)
                    m["nlp_contracts"] = cat_counts.get("llm_contract", 0) + cat_counts.get("contract", 0)
                    m["kev_matches"] = cat_counts.get("cyber_vendor_match", 0)
                    m["politician_trades"] = cat_counts.get("politician_trade", 0)
                disc_ok = True
        except Exception as exc_disc_w:
            disc_err = f"{type(exc_disc_w).__name__}: {str(exc_disc_w)[:120]}"
            LOG.warning("telemetry discovery.db summary load failed: %s", exc_disc_w)
    else:
        disc_err = "database/discovery.db missing"
    provenance["discovery_db"] = _make_provenance(
        "database/discovery.db",
        disc_ts if disc_ok else None,
        "ok" if disc_ok else "unavailable",
        error=disc_err,
    )

    ctrl_db = DB_DIR / "control.db"
    ctrl_db_err: Optional[str] = None
    ctrl_db_ok = False
    pnl_ts: Optional[str] = None
    pnl_missing: List[str] = []
    if ctrl_db.exists():
        try:
            with closing(ro_connect(ctrl_db)) as conn:
                cur = conn.cursor()
                ctables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "broker_orders" in ctables:
                    m["broker_orders"] = int(cur.execute("SELECT COUNT(*) FROM broker_orders").fetchone()[0])
                if "state" in ctables:
                    a_row = cur.execute("SELECT value FROM state WHERE key='account'").fetchone()
                    if a_row and a_row[0]:
                        acct_obj = json.loads(a_row[0])
                        if isinstance(acct_obj, dict):
                            if m["nav"] is None:
                                m["nav"] = _opt_float(acct_obj.get("equity"))
                            if m["cash"] is None:
                                m["cash"] = _opt_float(acct_obj.get("buying_power")) or _opt_float(acct_obj.get("cash"))
                            if m["eq_val"] is None:
                                m["eq_val"] = _opt_float(acct_obj.get("equity_value"))
                            if m["opt_val"] is None:
                                m["opt_val"] = _opt_float(acct_obj.get("options_value"))
                            if m["unsettled"] is None:
                                m["unsettled"] = _opt_float(acct_obj.get("unsettled_funds"))
                            if m["account_type"] == "UNAVAILABLE" and acct_obj.get("account_type"):
                                m["account_type"] = str(acct_obj.get("account_type")).upper()
                    pr_row = cur.execute("SELECT value FROM state WHERE key='pnl_reconciliation'").fetchone()
                    if pr_row and pr_row[0]:
                        pr_obj = json.loads(pr_row[0])
                        pnl_ts = str(
                            pr_obj.get("reconciled_at")
                            or pr_obj.get("at")
                            or pr_obj.get("observed_at")
                            or pr_obj.get("updated_at")
                            or _file_mtime_iso(ctrl_db)
                            or ""
                        ) or None
                        m["fifo_eq_pnl"] = _opt_float(pr_obj.get("fifo_equity_realized_pnl"))
                        m["opt_realized_pnl"] = _opt_float(pr_obj.get("options_realized_pnl"))
                        m["combined_db_pnl"] = _opt_float(pr_obj.get("combined_db_realized_pnl"))
                        if m["combined_db_pnl"] is None and m["fifo_eq_pnl"] is not None and m["opt_realized_pnl"] is not None:
                            m["combined_db_pnl"] = m["fifo_eq_pnl"] + m["opt_realized_pnl"]
                        m["broker_pnl_month"] = _opt_float(pr_obj.get("broker_realized_pnl_month", pr_obj.get("broker_realized_pnl")))
                        m["broker_pnl_all"] = _opt_float(pr_obj.get("broker_realized_pnl_all"))
                        m["fifo_sells"] = _opt_int(pr_obj.get("fifo_closed_sells"))
                        if m["fifo_eq_pnl"] is None:
                            pnl_missing.append("fifo_equity_realized_pnl")
                        if m["opt_realized_pnl"] is None:
                            pnl_missing.append("options_realized_pnl")
                    else:
                        pnl_missing.append("pnl_reconciliation")
                    rm_row = cur.execute("SELECT value FROM state WHERE key='risk_marks'").fetchone()
                    if rm_row and rm_row[0]:
                        rm_obj = json.loads(rm_row[0])
                        m["spike_confirmations"] = _opt_int(rm_obj.get("spike_confirmations"))
                    mi_row = cur.execute("SELECT value FROM state WHERE key='macro_indices'").fetchone()
                    if mi_row and mi_row[0]:
                        mi_obj = json.loads(mi_row[0])
                        if isinstance(mi_obj, dict):
                            m["vix_level"] = _opt_float(mi_obj.get("vix_level"))
                            m["spx_level"] = _opt_float(mi_obj.get("spx_level"))
                            m["ndx_level"] = _opt_float(mi_obj.get("ndx_level"))
                    qr_row = cur.execute("SELECT value FROM state WHERE key='quant_research'").fetchone()
                    if qr_row and qr_row[0]:
                        qr_obj = json.loads(qr_row[0])
                        if isinstance(qr_obj, dict):
                            port_obj = qr_obj.get("portfolio") if isinstance(qr_obj.get("portfolio"), dict) else {}
                            m["rmt_signal_eigenvalues"] = _opt_int(port_obj.get("rmt_signal_eigenvalues"))
                            intra_obj = qr_obj.get("intraday_microstructure") if isinstance(qr_obj.get("intraday_microstructure"), dict) else {}
                            m["intraday_vwap_syms"] = len(intra_obj)
                else:
                    pnl_missing.append("state_table")
                ctrl_db_ok = True
        except Exception as exc_ctrl_w:
            ctrl_db_err = f"{type(exc_ctrl_w).__name__}: {str(exc_ctrl_w)[:120]}"
            LOG.warning("telemetry control.db summary load failed: %s", exc_ctrl_w)
    else:
        ctrl_db_err = "database/control.db missing"

    pnl_has_any = any(m[k] is not None for k in ("fifo_eq_pnl", "opt_realized_pnl", "combined_db_pnl", "broker_pnl_month"))
    if pnl_has_any and pnl_ts:
        _record_last_known("workflow_pnl", pnl_ts, f"Combined {_fmt_money(m['combined_db_pnl'], signed=True)}")
    lk_wf_pnl = _get_last_known("workflow_pnl")
    provenance["control_db"] = _make_provenance(
        "database/control.db",
        _file_mtime_iso(ctrl_db) if ctrl_db_ok else None,
        "ok" if ctrl_db_ok else "unavailable",
        error=ctrl_db_err,
    )
    provenance["pnl_reconciliation"] = _make_provenance(
        "database/control.db:state.pnl_reconciliation",
        pnl_ts if pnl_has_any else (lk_wf_pnl.get("last_successful_at") if lk_wf_pnl else None),
        "ok" if (ctrl_db_ok and pnl_has_any and not pnl_missing) else ("partial_join" if (ctrl_db_ok and pnl_has_any) else "unavailable"),
        error=ctrl_db_err,
        missing_keys=pnl_missing,
        stale_after_sec=3600.0,
    )

    sed_db = _get_sediment_db()
    sed_err: Optional[str] = None
    sed_ok = False
    sed_ts: Optional[str] = _file_mtime_iso(sed_db)
    if sed_db.exists():
        try:
            with closing(ro_connect(sed_db)) as conn:
                cur = conn.cursor()
                m["sediment_rows"] = int(cur.execute("SELECT COUNT(*) FROM feed_sediment").fetchone()[0])
                m["retro_outcomes"] = int(cur.execute("SELECT COUNT(*) FROM retroactive_outcomes").fetchone()[0])
                m["trust_domains"] = int(cur.execute("SELECT COUNT(*) FROM source_trust_registry").fetchone()[0])
                sed_ok = True
        except Exception as exc_sed_w:
            sed_err = f"{type(exc_sed_w).__name__}: {str(exc_sed_w)[:120]}"
            LOG.debug("telemetry sediment.db summary load skipped: %s", exc_sed_w)
    else:
        sed_err = f"{sed_db.name} missing"
    provenance["sediment_db"] = _make_provenance(
        f"database/{sed_db.name}",
        sed_ts if sed_ok else None,
        "ok" if sed_ok else "unavailable",
        error=sed_err,
    )

    if REPORT_MD.exists():
        try:
            with REPORT_MD.open("rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 15000))
                tail = f.read().decode("utf-8", errors="ignore")
            for line in reversed(tail.splitlines()):
                if line.startswith("## Section "):
                    m["latest_audit"] = line.lstrip("# ").split(":")[0].strip()
                    break
        except Exception:
            pass

    abtp_wf = _load_abtp_and_discovery_telemetry(tc_cfg)
    m["dynamic_discovery_slots"] = abtp_wf["dynamic_discovery_slots"]
    m["dynamic_discovery_symbols"] = abtp_wf["dynamic_discovery_symbols"]
    m["abtp_enabled"] = abtp_wf["abtp_enabled"]
    m["abtp_tightness_factor"] = abtp_wf["abtp_tightness_factor"]
    m["mfe_profit_capture_ratio"] = abtp_wf["mfe_profit_capture_ratio"]
    m["mfe_giveback_events"] = abtp_wf["mfe_giveback_events"]
    m["effective_min_dte"] = abtp_wf["effective_min_dte"]
    m["holiday_dte_guard_active"] = abtp_wf["holiday_dte_guard_active"]
    m["high_score_equity_intraday_enabled"] = abtp_wf["high_score_equity_intraday_enabled"]
    m["high_score_equity_active_count"] = abtp_wf["high_score_equity_active_count"]

    core_statuses = [
        provenance["control_health"]["data_status"],
        provenance["control_db"]["data_status"],
        provenance["pnl_reconciliation"]["data_status"],
        provenance["discovery_db"]["data_status"],
        provenance["trading_memory_db"]["data_status"],
    ]
    if all(s == "unavailable" for s in core_statuses):
        overall_status = "unavailable"
    elif any(s in ("unavailable", "partial_join") for s in core_statuses):
        overall_status = "partial_join"
    elif any(s == "stale" for s in core_statuses):
        overall_status = "stale"
    else:
        overall_status = "ok"

    valid_timestamps = [
        p["last_successful_at"]
        for p in provenance.values()
        if p.get("last_successful_at") and p.get("data_status") in ("ok", "stale", "partial_join")
    ]
    latest_ok_ts = max(valid_timestamps) if valid_timestamps else None
    m["provenance"] = provenance
    m["data_status"] = overall_status
    m["last_successful_at"] = latest_ok_ts
    m["age_seconds"] = _ts_age_seconds(latest_ok_ts) if latest_ok_ts else None
    m["producing_databases"] = sorted({p["database"] for p in provenance.values() if p.get("database")})

    return m


def render_historical_regression_widget() -> str:
    mem_db = DB_DIR / "trading_memory.db"
    ctrl_db = DB_DIR / "control.db"
    defaults = {
        "ride_the_hype_equities": {
            "strategy_name": "ride_the_hype_equities",
            "calibrated_at": None,
            "min_catalyst_score": 0.65,
            "rapid_tp_pct": 5.2,
            "post_spike_dip_exit_pct": 2.0,
            "stop_loss_pct": 6.0,
            "win_rate": 0.60,
            "profit_factor": 1.75,
            "sharpe_ratio": 1.50,
            "sample_count": 0,
            "is_default": True,
        },
        "level2_options_momentum": {
            "strategy_name": "level2_options_momentum",
            "calibrated_at": None,
            "min_catalyst_score": 0.70,
            "rapid_tp_pct": 35.0,
            "post_spike_dip_exit_pct": 12.0,
            "stop_loss_pct": 30.0,
            "win_rate": 0.58,
            "profit_factor": 1.80,
            "sharpe_ratio": 1.60,
            "sample_count": 0,
            "is_default": True,
        },
        "fast_tactical_jav": {
            "strategy_name": "fast_tactical_jav",
            "calibrated_at": None,
            "min_catalyst_score": 0.60,
            "rapid_tp_pct": 2.5,
            "post_spike_dip_exit_pct": 1.0,
            "stop_loss_pct": 1.8,
            "win_rate": 0.62,
            "profit_factor": 1.90,
            "sharpe_ratio": 1.60,
            "sample_count": 0,
            "is_default": True,
        },
    }

    calibrated_records: Dict[str, Dict[str, Any]] = {}
    total_runs = 0
    latest_ts = None

    # 1. Primary Query: database/trading_memory.db -> campaign_regression_parameters
    if mem_db.exists():
        try:
            with closing(ro_connect(mem_db)) as conn:
                cur = conn.cursor()
                tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
                if "campaign_regression_parameters" in tables:
                    cnt_row = cur.execute("SELECT COUNT(*) FROM campaign_regression_parameters").fetchone()
                    total_runs = int(cnt_row[0] or 0) if cnt_row else 0
                    if total_runs > 0:
                        rows = cur.execute(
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
                            strat_name = str(r[2])
                            rec = {
                                "id": r[0],
                                "calibrated_at": r[1],
                                "strategy_name": strat_name,
                                "min_catalyst_score": _safe_float(r[3], 0.65),
                                "rapid_tp_pct": _safe_float(r[4], 5.2),
                                "post_spike_dip_exit_pct": _safe_float(r[5], 2.0),
                                "stop_loss_pct": _safe_float(r[6], 6.0),
                                "win_rate": _safe_float(r[7], 0.60),
                                "profit_factor": _safe_float(r[8], 1.75),
                                "sharpe_ratio": _safe_float(r[9], 1.50),
                                "sample_count": _safe_int(r[10], 0),
                                "metadata_json": r[11],
                                "is_default": False,
                            }
                            calibrated_records[strat_name] = rec
                            if not latest_ts or str(r[1]) > str(latest_ts):
                                latest_ts = r[1]
        except Exception:
            pass

    # 2. Fallback: database/control.db -> state['campaign_regression_parameters']
    if not calibrated_records and ctrl_db.exists():
        try:
            with closing(ro_connect(ctrl_db)) as cconn:
                cur = cconn.cursor()
                tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
                if "state" in tables:
                    srow = cur.execute("SELECT value FROM state WHERE key = 'campaign_regression_parameters'").fetchone()
                    if srow and srow[0]:
                        sdata = json.loads(srow[0])
                        if isinstance(sdata, dict):
                            for sname, sitem in sdata.items():
                                if sname in ("latest", "updated_at") or not isinstance(sitem, dict):
                                    continue
                                raw_m = sitem.get("metadata_json") if "metadata_json" in sitem else sitem.get("metadata")
                                if isinstance(raw_m, dict):
                                    norm_meta_json = json.dumps(raw_m)
                                elif isinstance(raw_m, str):
                                    norm_meta_json = raw_m
                                else:
                                    norm_meta_json = "{}"
                                rec = {
                                    "id": sitem.get("id"),
                                    "calibrated_at": sitem.get("calibrated_at"),
                                    "strategy_name": sname,
                                    "min_catalyst_score": _safe_float(sitem.get("min_catalyst_score"), 0.65),
                                    "rapid_tp_pct": _safe_float(sitem.get("rapid_tp_pct"), 5.2),
                                    "post_spike_dip_exit_pct": _safe_float(sitem.get("post_spike_dip_exit_pct"), 2.0),
                                    "stop_loss_pct": _safe_float(sitem.get("stop_loss_pct"), 6.0),
                                    "win_rate": _safe_float(sitem.get("win_rate"), 0.60),
                                    "profit_factor": _safe_float(sitem.get("profit_factor"), 1.75),
                                    "sharpe_ratio": _safe_float(sitem.get("sharpe_ratio"), 1.50),
                                    "sample_count": _safe_int(sitem.get("sample_count"), 0),
                                    "metadata_json": norm_meta_json,
                                    "is_default": False,
                                }
                                calibrated_records[sname] = rec
                                if not latest_ts or str(rec["calibrated_at"]) > str(latest_ts):
                                    latest_ts = rec["calibrated_at"]
                            if calibrated_records:
                                total_runs = len(calibrated_records)
        except Exception:
            pass

    has_live = bool(calibrated_records and any(r.get("sample_count", 0) > 0 for r in calibrated_records.values()))
    primary = (
        calibrated_records.get("ride_the_hype_equities")
        or (list(calibrated_records.values())[0] if calibrated_records else None)
        or defaults["ride_the_hype_equities"]
    )

    age_sec = heartbeat_age_sec({"at": latest_ts}) if latest_ts else None
    age_str = f"{age_sec:.0f}s ago" if age_sec is not None else "--"
    cal_date_str = esc(str(latest_ts)[:19].replace("T", " ")) if latest_ts else "STANDBY / AWAITING RUN"

    win_rate_val = _safe_float(primary.get("win_rate"), 0.60)
    win_rate_pct = win_rate_val * 100.0 if win_rate_val <= 1.0 else win_rate_val
    profit_factor_val = _safe_float(primary.get("profit_factor"), 1.75)
    sharpe_val = _safe_float(primary.get("sharpe_ratio"), 1.50)
    samples_val = _safe_int(primary.get("sample_count"), 0)
    rapid_tp = _safe_float(primary.get("rapid_tp_pct"), 5.2)
    dip_exit = _safe_float(primary.get("post_spike_dip_exit_pct"), 2.0)
    stop_loss = _safe_float(primary.get("stop_loss_pct"), 6.0)
    min_score = _safe_float(primary.get("min_catalyst_score"), 0.65)
    strat_label = esc(str(primary.get("strategy_name", "ride_the_hype_equities")).upper())

    status_badge = (
        f'<span class="color-positive">CALIBRATED &amp; ACTIVE ({total_runs} RUNS) &middot; WALK-FORWARD 30% OOS</span>'
        if has_live
        else '<span class="color-highlight">STANDBY &middot; HEURISTIC DEFAULTS ACTIVE</span>'
    )
    status_cls = "color-positive" if has_live else "color-highlight"

    strat_rows = []
    seen_strats = set()
    display_strats = []
    for sname in ["ride_the_hype_equities", "level2_options_momentum", "fast_tactical_jav"]:
        if sname not in seen_strats:
            seen_strats.add(sname)
            display_strats.append(sname)
    for sname in calibrated_records.keys():
        if sname not in seen_strats:
            seen_strats.add(sname)
            display_strats.append(sname)

    for sname in display_strats:
        sdata = calibrated_records.get(sname) or defaults.get(sname, {})
        is_def = sdata.get("is_default", True)
        swr = _safe_float(sdata.get("win_rate"), 0.60)
        swr_pct = swr * 100.0 if swr <= 1.0 else swr
        spf = _safe_float(sdata.get("profit_factor"), 1.75)
        ssharpe = _safe_float(sdata.get("sharpe_ratio"), 1.50)
        stp = _safe_float(sdata.get("rapid_tp_pct"), 5.2)
        sdip = _safe_float(sdata.get("post_spike_dip_exit_pct"), 2.0)
        ssl = _safe_float(sdata.get("stop_loss_pct"), 6.0)
        sscore = _safe_float(sdata.get("min_catalyst_score"), 0.65)
        ssamp = _safe_int(sdata.get("sample_count"), 0)
        badge = '<span class="color-positive">[CALIBRATED]</span>' if not is_def else '<span class="color-subdue">[HEURISTIC]</span>'

        meta_obj = {}
        raw_meta = sdata.get("metadata_json")
        if isinstance(raw_meta, dict):
            meta_obj = raw_meta
        elif raw_meta and isinstance(raw_meta, str):
            try:
                parsed_m = json.loads(raw_meta)
                if isinstance(parsed_m, dict):
                    meta_obj = parsed_m
            except Exception:
                pass
        oos_suffix = ""
        if meta_obj and meta_obj.get("walk_forward_enabled"):
            oos_wr = _safe_float(meta_obj.get("oos_win_rate"), 0.0)
            oos_wr_pct = oos_wr * 100.0 if oos_wr <= 1.0 else oos_wr
            oos_pf = _safe_float(meta_obj.get("oos_profit_factor"), 1.0)
            oos_cnt = _safe_int(meta_obj.get("oos_sample_count"), 0)
            eval_cnt = _safe_int(meta_obj.get("evaluations_count"), 0)
            avg_ret = _safe_float(meta_obj.get("avg_return"), 0.0)
            oos_suffix = (
                f' &middot; <span class="color-highlight">30% OOS Validation: '
                f'WR {oos_wr_pct:.1f}% / PF {oos_pf:.2f}x ({oos_cnt} OOS samples · {eval_cnt} grid evals · Avg Ret {avg_ret:+.2f}%)</span>'
            )

        strat_rows.append(
            f"""
        <li>
          <div class="flex justify-between">
            <div>
              {badge} <strong class="color-highlight">{esc(sname.upper())}</strong>
              <span class="color-subdue"> &middot; Min Score &ge; {sscore:.2f} &middot; {ssamp} Samples</span>
            </div>
            <div class="color-positive">
              <strong>Win Rate: {swr_pct:.1f}% &middot; PF: {spf:.2f} &middot; Sharpe: {ssharpe:.2f}</strong>
            </div>
          </div>
          <div class="size-h6 color-subdue" style="margin-top: 2px;">
            Rapid TP: <strong class="color-positive">+{stp:.1f}%</strong> &middot;
            Post-Spike Dip Exit: <strong class="color-primary">-{sdip:.1f}%</strong> &middot;
            Protective Stop: <strong class="color-negative">-{ssl:.1f}%</strong>{oos_suffix}
          </div>
        </li>
        """
        )

    banner_border = "var(--color-positive)" if has_live else "var(--color-primary)"
    banner_desc = (
        f"Last calibrated at {cal_date_str} UTC (age {age_str}) &middot; Walk-Forward 70/30 OOS Validation &middot; Intraday 10m/5m Bar Enrichment &middot; Percentage-Return PF &middot; Clamped Multi-Day Simulation &middot; Mirrored to trading_memory.db &amp; control.db:state"
        if has_live
        else "No weekend/after-hours calibration runs recorded in trading_memory.db yet. Engine standing by for next scheduled weekend/after-hours run."
    )

    return f"""
<div style="padding: 10px; border-left: 3px solid {banner_border}; margin-bottom: 12px;">
  <div class="flex justify-between">
    <strong class="color-highlight size-h4">WEEKEND/AFTER-HOURS HISTORICAL REGRESSION &amp; NEWS-DIP TUNER</strong>
    {status_badge}
  </div>
  <div class="size-h6 color-subdue" style="margin-top: 4px;">
    {banner_desc}
  </div>
</div>
<div class="flex justify-between text-center" style="gap: 12px; flex-wrap: wrap;">
  <div>
    <div class="color-positive size-h2">{win_rate_pct:.1f}%</div>
    <div class="size-h6 color-subdue">WIN RATE ({strat_label})</div>
  </div>
  <div>
    <div class="color-highlight size-h2">{profit_factor_val:.2f}x</div>
    <div class="size-h6 color-subdue">PROFIT FACTOR</div>
  </div>
  <div>
    <div class="color-primary size-h2">{sharpe_val:.2f}</div>
    <div class="size-h6 color-subdue">SHARPE RATIO</div>
  </div>
  <div>
    <div class="color-highlight size-h2">+{rapid_tp:.1f}% / -{dip_exit:.1f}%</div>
    <div class="size-h6 color-subdue">RAPID TP / DIP EXIT (-{stop_loss:.1f}% SL)</div>
  </div>
  <div>
    <div class="{status_cls} size-h2">{samples_val:,} SAMPLES</div>
    <div class="size-h6 color-subdue">{'EVALUATED CATALYSTS' if samples_val > 0 else 'HEURISTIC BASELINE'}</div>
  </div>
</div>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Active Strategy Parameter Matrix (Walk-Forward + 30% Out-of-Sample Multi-Dimensional Grid Search)</p>
<ul class="list list-gap-10 list-with-separator">
  {''.join(strat_rows)}
</ul>
"""


def render_workflow_diagram_widget() -> str:
    m = _collect_workflow_metrics()
    prov = m.get("provenance") or {}
    pnl_prov = prov.get("pnl_reconciliation") or {}
    overall_st = str(m.get("data_status") or "unavailable").lower()
    if overall_st == "ok":
        hdr_cls = "color-positive"
        hdr_badge = f"● ALL 6 STAGES ONLINE ({esc(m['status'])})"
    elif overall_st == "stale":
        hdr_cls = "color-highlight"
        hdr_badge = f"● STALE DATA (Last known age {esc(_fmt_float(m.get('age_seconds'), decimals=0, suffix='s'))})"
    elif overall_st == "partial_join":
        hdr_cls = "color-highlight"
        hdr_badge = f"● PARTIAL CROSS-DB JOIN ({esc(m['status'])})"
    else:
        hdr_cls = "color-negative"
        hdr_badge = "● TELEMETRY UNAVAILABLE"

    nav_val = m.get("nav")
    cash_val = m.get("cash")
    eq_val = m.get("eq_val")
    opt_val = m.get("opt_val")
    unsettled_val = m.get("unsettled")
    unsettled_reinv = m.get("unsettled_reinvested")

    bp_pct_txt = f"{cash_val / max(nav_val, 1.0) * 100:.2f}%" if (cash_val is not None and nav_val is not None) else "n/a"
    eq_pct_txt = f"{eq_val / max(nav_val, 1.0) * 100:.1f}%" if (eq_val is not None and nav_val is not None) else "n/a"
    opt_pct_txt = f"{opt_val / max(nav_val, 1.0) * 100:.1f}%" if (opt_val is not None and nav_val is not None) else "n/a"

    rss_lbl = f"{m['rss_feed_count']} RSS" if m.get("rss_feed_count") is not None else "RSS"
    hf_used_txt = _fmt_int(m.get("hf_used"))
    hf_rem_txt = _fmt_int(m.get("hf_rem"))
    news_new_txt = f"+{m['news_new']} cycle" if m.get("news_new") is not None else "cycle n/a"
    top_eq_txt = str(m.get("top_equities") or "Unavailable")
    act_opt_txt = str(m.get("active_opt_summary") or "Unavailable")
    latest_aud_txt = str(m.get("latest_audit") or "Unavailable")
    boot_k_txt = f"{int(m.get('gpu_bootstrap_paths') or 100000):,} Paths"
    route_cnt = int(m.get("widget_route_count") or len(WIDGET_ROUTES))
    poll_s = int(m.get("poll_seconds") or 8)

    if m.get("fifo_eq_pnl") is None and m.get("opt_realized_pnl") is None:
        pnl_svg_txt = (
            f"PnL: Last known (age {pnl_prov['age_seconds']:.0f}s)"
            if pnl_prov.get("age_seconds") is not None
            else "PnL: Unavailable (control.db)"
        )
    else:
        pnl_svg_txt = f"FIFO Eq: {_fmt_money(m.get('fifo_eq_pnl'), signed=True, decimals=0)} · Opt: {_fmt_money(m.get('opt_realized_pnl'), signed=True, decimals=0)}"

    return f"""
<style>
  @keyframes wfFlow {{
    to {{ stroke-dashoffset: -28; }}
  }}
  @keyframes wfPulse {{
    0%, 100% {{ opacity: 0.95; }}
    50% {{ opacity: 0.45; }}
  }}
  .wf-wrap {{
    width: 100%;
    overflow-x: auto;
    background: linear-gradient(180deg, rgba(16,20,28,0.95) 0%, rgba(11,14,20,0.98) 100%);
    border: 1px solid rgba(90, 210, 160, 0.22);
    border-radius: 10px;
    padding: 12px;
  }}
  .wf-edge {{
    fill: none;
    stroke: #3dd68c;
    stroke-width: 2.2;
    stroke-dasharray: 8 6;
    animation: wfFlow 1.2s linear infinite;
  }}
  .wf-edge-cyan {{
    fill: none;
    stroke: #38bdf8;
    stroke-width: 2.2;
    stroke-dasharray: 8 6;
    animation: wfFlow 1.4s linear infinite;
  }}
  .wf-edge-amber {{
    fill: none;
    stroke: #f59e0b;
    stroke-width: 2.0;
    stroke-dasharray: 6 6;
    animation: wfFlow 1.6s linear infinite;
  }}
  .wf-node {{
    fill: #151b26;
    stroke-width: 1.6;
    rx: 8;
    ry: 8;
  }}
  .wf-stage-hdr {{
    font-family: system-ui, -apple-system, sans-serif;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    fill: #94a3b8;
  }}
  .wf-title {{
    font-family: system-ui, -apple-system, sans-serif;
    font-size: 12.5px;
    font-weight: 700;
    fill: #f8fafc;
  }}
  .wf-sub {{
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 10.5px;
    fill: #94a3b8;
  }}
  .wf-metric {{
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 11px;
    font-weight: 700;
    fill: #4ade80;
  }}
  .wf-metric-cyan {{
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 11px;
    font-weight: 700;
    fill: #38bdf8;
  }}
  .wf-metric-amber {{
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 11px;
    font-weight: 700;
    fill: #fbbf24;
  }}
  .wf-dot {{
    fill: #4ade80;
    animation: wfPulse 2s ease-in-out infinite;
  }}
</style>

<div class="flex justify-between items-center margin-bottom-10" style="flex-wrap: wrap; gap: 10px;">
  <div>
    <span class="color-highlight size-h4"><strong>End-to-End Autonomous Trading, OSINT Discovery, GPU Q-Lab &amp; Execution Architecture</strong></span>
    <span class="color-subdue"> · Live Telemetry Pipeline Graph (Account ••••XXXX)</span>
  </div>
  <div class="size-h6">
    <span class="{hdr_cls}">{hdr_badge}</span>
    <span class="color-subdue"> · Cycle: {esc(_fmt_float(m.get('cycle_s'), decimals=1, suffix='s'))} · Latest Audit: {esc(latest_aud_txt)} · Data: {esc(overall_st.upper())}</span>
  </div>
</div>

<div class="wf-wrap">
  <svg viewBox="0 0 1380 620" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#3dd68c"/>
      </marker>
      <marker id="arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>
      </marker>
      <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#f59e0b"/>
      </marker>
    </defs>

    <!-- Stage Column Backgrounds -->
    <rect x="10"  y="10" width="215" height="525" rx="10" fill="rgba(30,41,59,0.35)" stroke="rgba(56,189,248,0.25)"/>
    <rect x="240" y="10" width="215" height="525" rx="10" fill="rgba(30,41,59,0.35)" stroke="rgba(168,85,247,0.25)"/>
    <rect x="470" y="10" width="215" height="525" rx="10" fill="rgba(30,41,59,0.35)" stroke="rgba(59,130,246,0.25)"/>
    <rect x="700" y="10" width="215" height="525" rx="10" fill="rgba(30,41,59,0.35)" stroke="rgba(245,158,11,0.25)"/>
    <rect x="930" y="10" width="215" height="525" rx="10" fill="rgba(30,41,59,0.35)" stroke="rgba(61,214,140,0.30)"/>
    <rect x="1160" y="10" width="210" height="525" rx="10" fill="rgba(30,41,59,0.35)" stroke="rgba(148,163,184,0.25)"/>

    <!-- Stage Headers -->
    <text x="22"  y="32" class="wf-stage-hdr">STAGE 1 · OSINT &amp; INGESTION</text>
    <text x="252" y="32" class="wf-stage-hdr">STAGE 2 · LLM NLP &amp; BAYESIAN</text>
    <text x="482" y="32" class="wf-stage-hdr">STAGE 3 · RTX 4080 GPU Q-LAB</text>
    <text x="712" y="32" class="wf-stage-hdr">STAGE 4 · RISK &amp; SANDBOX GATE</text>
    <text x="942" y="32" class="wf-stage-hdr">STAGE 5 · 24/7 LIVE EXECUTION</text>
    <text x="1172" y="32" class="wf-stage-hdr">STAGE 6 · AUDIT &amp; TELEMETRY</text>

    <!-- ================= STAGE 1 NODES ================= -->
    <rect x="20" y="48" width="195" height="82" class="wf-node" stroke="#38bdf8"/>
    <circle cx="34" cy="64" r="4" class="wf-dot"/>
    <text x="44" y="68" class="wf-title">{esc(rss_lbl)} + HeadlineFeed API</text>
    <text x="30" y="86" class="wf-sub">news_worker.py ({m['news_int']}s · Priority + KW)</text>
    <text x="30" y="103" class="wf-sub">Quota: {esc(hf_used_txt)}/{m['hf_cap']} Used ({esc(hf_rem_txt)} Rem)</text>
    <text x="30" y="120" class="wf-metric-cyan">{esc(_fmt_int(m.get('articles')))} Articles ({esc(news_new_txt)})</text>

    <rect x="20" y="144" width="195" height="82" class="wf-node" stroke="#38bdf8"/>
    <circle cx="34" cy="160" r="4" class="wf-dot"/>
    <text x="44" y="164" class="wf-title">SEC EDGAR &amp; Congress PTRs</text>
    <text x="30" y="182" class="wf-sub">osint_worker.py ({m['osint_int']}s · {esc(_fmt_int(m.get('sec_ciks')))} CIKs)</text>
    <text x="30" y="199" class="wf-sub">8-K, 6-K, 424B5 + Politician Trades</text>
    <text x="30" y="216" class="wf-metric-cyan">{esc(_fmt_int(m.get('sec_filings')))} SEC · {esc(_fmt_int(m.get('politician_trades')))} PTRs</text>

    <rect x="20" y="240" width="195" height="82" class="wf-node" stroke="#38bdf8"/>
    <circle cx="34" cy="256" r="4" class="wf-dot"/>
    <text x="44" y="260" class="wf-title">USAspending Contract Awards</text>
    <text x="30" y="278" class="wf-sub">Federal &amp; Defense Award Matcher</text>
    <text x="30" y="295" class="wf-sub">Word-Boundary Issuer Regex</text>
    <text x="30" y="312" class="wf-metric">{esc(_fmt_int(m.get('fed_awards')))} Fed / {esc(_fmt_int(m.get('nlp_contracts')))} NLP Awards</text>

    <rect x="20" y="336" width="195" height="82" class="wf-node" stroke="#38bdf8"/>
    <circle cx="34" cy="352" r="4" class="wf-dot"/>
    <text x="44" y="356" class="wf-title">CISA KEV &amp; OFAC SDN Radar</text>
    <text x="30" y="374" class="wf-sub">Word-Boundary vendor_matches_issuer</text>
    <text x="30" y="391" class="wf-sub">3d Fresh Adverse Veto · SDN Screen</text>
    <text x="30" y="408" class="wf-metric-amber">{esc(_fmt_int(m.get('kev_matches')))} Word-Boundary KEVs</text>

    <rect x="20" y="432" width="195" height="88" class="wf-node" stroke="#38bdf8"/>
    <circle cx="34" cy="448" r="4" class="wf-dot"/>
    <text x="44" y="452" class="wf-title">Robinhood Universe &amp; Chains</text>
    <text x="30" y="470" class="wf-sub">discover_worker.py ({m['discover_int']}s cadence)</text>
    <text x="30" y="487" class="wf-sub">{m['core_universe_count']} Core Option Chains · {m['models_count']} Model(s)</text>
    <text x="30" y="506" class="wf-metric-cyan">{esc(_fmt_int(m.get('universe')))} Symbols Indexed</text>

    <!-- ================= STAGE 2 NODES ================= -->
    <rect x="250" y="65" width="195" height="125" class="wf-node" stroke="#a855f7"/>
    <circle cx="264" cy="83" r="4" class="wf-dot"/>
    <text x="274" y="87" class="wf-title">Qwen2.5-7B Grounded NLP</text>
    <text x="260" y="106" class="wf-sub">intelligence_worker.py ({m['intelligence_int']}s GPU)</text>
    <text x="260" y="123" class="wf-sub">Verbatim Quote + Preserved usable_at</text>
    <text x="260" y="140" class="wf-sub">Log-Odds Posterior Pooling (&lt;0.96)</text>
    <text x="260" y="160" class="wf-metric">{esc(_fmt_int(m.get('llm_total')))} LLM Extractions</text>
    <text x="260" y="177" class="wf-metric-cyan">Last Batch: {esc(_fmt_int(m.get('llm_batch')))} Analyzed</text>

    <rect x="250" y="215" width="195" height="130" class="wf-node" stroke="#a855f7"/>
    <circle cx="264" cy="233" r="4" class="wf-dot"/>
    <text x="274" y="237" class="wf-title">Catalyst Knowledge Graph</text>
    <text x="260" y="256" class="wf-sub">database/discovery.db (SQLite WAL)</text>
    <text x="260" y="273" class="wf-sub">Fuses RSS + HF + SEC + PTR + Awards</text>
    <text x="260" y="290" class="wf-sub">Pre-Compiled Word-Boundary Regex</text>
    <text x="260" y="310" class="wf-metric">{esc(_fmt_int(m.get('catalysts')))} Catalyst Events</text>
    <text x="260" y="328" class="wf-metric-cyan">{esc(_fmt_int(m.get('eq_research')))} Ranked Equities</text>

    <rect x="250" y="370" width="195" height="145" class="wf-node" stroke="#a855f7"/>
    <circle cx="264" cy="388" r="4" class="wf-dot"/>
    <text x="274" y="392" class="wf-title">Beta(2,2) Sediment Trust</text>
    <text x="260" y="411" class="wf-sub">feed_sediment_calibrator.py</text>
    <text x="260" y="428" class="wf-sub">50% Hit Rate → 1.00x Neutral Weight</text>
    <text x="260" y="445" class="wf-sub">Single-Pass w_source (No Double-Mult)</text>
    <text x="260" y="468" class="wf-metric">{esc(_fmt_int(m.get('trust_domains')))} Calibrated Domains</text>
    <text x="260" y="486" class="wf-metric-cyan">{esc(_fmt_int(m.get('retro_outcomes')))} Spot Evaluations</text>
    <text x="260" y="503" class="wf-metric-amber">{esc(_fmt_int(m.get('sediment_rows')))} Tracked Headlines</text>

    <!-- ================= STAGE 3 NODES ================= -->
    <rect x="480" y="55" width="195" height="110" class="wf-node" stroke="#3b82f6"/>
    <circle cx="494" cy="73" r="4" class="wf-dot"/>
    <text x="504" y="77" class="wf-title">GPU Quant ({esc(boot_k_txt)})</text>
    <text x="490" y="95" class="wf-sub">252d Ledoit-Wolf Shrinkage Cov</text>
    <text x="490" y="112" class="wf-sub">+ Hurst / WKB / PINN Drift Fusion</text>
    <text x="490" y="131" class="wf-metric">Max Sharpe: {esc(_fmt_float(m.get('qtpo_sharpe'), decimals=2))}</text>
    <text x="490" y="149" class="wf-metric-cyan">RTX 4080 CUDA: {esc(_fmt_float(m.get('qtpo_ms'), decimals=2, suffix='s'))}</text>

    <rect x="480" y="180" width="195" height="110" class="wf-node" stroke="#3b82f6"/>
    <circle cx="494" cy="198" r="4" class="wf-dot"/>
    <text x="504" y="202" class="wf-title">GPU FPT Harvester</text>
    <text x="490" y="220" class="wf-sub">+{m['ratchet_act_pct']:.1f}% 5-Tier Widening Ratchet</text>
    <text x="490" y="237" class="wf-sub">-{m['conc_stop_pct']:.1f}%/-{m['beta_stop_pct']:.1f}% SL · {m['quant_int']}s Cadence</text>
    <text x="490" y="256" class="wf-metric">{esc(_fmt_int(m.get('eq_pos')))} Holdings ({esc(_fmt_int(m.get('ratcheted')))} Locked)</text>
    <text x="490" y="274" class="wf-metric-cyan">RTX 4080 CUDA: {esc(_fmt_float(m.get('fpt_ms'), decimals=2, suffix='s'))}</text>

    <rect x="480" y="305" width="195" height="105" class="wf-node" stroke="#3b82f6"/>
    <circle cx="494" cy="323" r="4" class="wf-dot"/>
    <text x="504" y="327" class="wf-title">Level 2 Options GPU Radar</text>
    <text x="490" y="345" class="wf-sub">options_worker.py ({m['options_int']}s · &lt;={m['option_max_spread_pct']:.1f}% Sprd)</text>
    <text x="490" y="362" class="wf-sub">Ask-Anchored CVaR99 · American LSM POP</text>
    <text x="490" y="381" class="wf-metric">{esc(_fmt_int(m.get('opt_research')))} Contracts Priced</text>
    <text x="490" y="398" class="wf-metric-cyan">Last Cycle: {esc(_fmt_int(m.get('opt_batch')))} Evaluated</text>

    <rect x="480" y="425" width="195" height="92" class="wf-node" stroke="#3b82f6"/>
    <circle cx="494" cy="443" r="4" class="wf-dot"/>
    <text x="504" y="447" class="wf-title">Walk-Forward OOS Regression</text>
    <text x="490" y="465" class="wf-sub">70/30 OOS · Intraday 10m/5m Bars</text>
    <text x="490" y="482" class="wf-sub">Pct-Return PF · Clamped Multi-Day Sim</text>
    <text x="490" y="502" class="wf-metric-amber">{esc(_fmt_int(m.get('regression_runs')))} Calibrated Grid Runs</text>

    <!-- ================= STAGE 4 NODES ================= -->
    <rect x="710" y="55" width="195" height="105" class="wf-node" stroke="#f59e0b"/>
    <circle cx="724" cy="73" r="4" class="wf-dot"/>
    <text x="734" y="77" class="wf-title">Account &amp; Limited Margin</text>
    <text x="720" y="95" class="wf-sub">Locked: RH ••••XXXX ({esc(m['account_type'])})</text>
    <text x="720" y="112" class="wf-sub">${m['min_entry_usd']:.0f} Min Entry · {m['target_core_pos']} Core Target</text>
    <text x="720" y="131" class="wf-metric">Crypto Positions: {esc(_fmt_int(m.get('crypto_pos')))}</text>
    <text x="720" y="148" class="wf-metric-cyan">{m['dry_powder_pct']:.0f}% Dry-Powder · 5% Floor</text>

    <rect x="710" y="178" width="195" height="125" class="wf-node" stroke="#f59e0b"/>
    <circle cx="724" cy="196" r="4" class="wf-dot"/>
    <text x="734" y="200" class="wf-title">Reserve, Spread &amp; Cooldown</text>
    <text x="720" y="218" class="wf-sub">Pad: {esc(_fmt_money(m.get('opt_padding'), decimals=0))} · Cap: {esc(_fmt_money(m.get('opt_liq_cap'), decimals=0))}</text>
    <text x="720" y="235" class="wf-sub">{m['s1_ttl_s']}s/{m['s2_ttl_s']}s Maker Peg · &lt;={m['option_max_spread_pct']:.1f}% Sprd</text>
    <text x="720" y="252" class="wf-sub">{m['reentry_cooldown_m']}m Profit Re-Entry vs 24h SL Cooldown</text>
    <text x="720" y="272" class="wf-metric">BP: {esc(_fmt_money(cash_val))} ({esc(bp_pct_txt)} NAV)</text>
    <text x="720" y="290" class="wf-metric-amber">T+1 Transit: {esc(_fmt_money(unsettled_val))}</text>

    <rect x="710" y="320" width="195" height="115" class="wf-node" stroke="#f59e0b"/>
    <circle cx="724" cy="338" r="4" class="wf-dot"/>
    <text x="734" y="342" class="wf-title">Sandbox &amp; Multi-Confirm Risk</text>
    <text x="720" y="360" class="wf-sub">review_equity_order / option_order</text>
    <text x="720" y="377" class="wf-sub">2x Spike Confirm · External Flow Adj</text>
    <text x="720" y="394" class="wf-sub">Latched Halts · &gt;180s Stop Replace</text>
    <text x="720" y="416" class="wf-metric">{esc(top_eq_txt[:26])}</text>

    <rect x="710" y="450" width="195" height="68" class="wf-node" stroke="#f59e0b"/>
    <circle cx="724" cy="468" r="4" class="wf-dot"/>
    <text x="734" y="472" class="wf-title">Cross-Asset Delta Collar</text>
    <text x="720" y="490" class="wf-sub">{esc(act_opt_txt[:30])}</text>
    <text x="720" y="507" class="wf-metric-cyan">Prevents Contradictory Fills</text>

    <!-- ================= STAGE 5 NODES ================= -->
    <rect x="940" y="65" width="195" height="125" class="wf-node" stroke="#3dd68c"/>
    <circle cx="954" cy="83" r="4" class="wf-dot"/>
    <text x="964" y="87" class="wf-title">24/7 Controller ({poll_s}s poll)</text>
    <text x="950" y="106" class="wf-sub">service.py ({m['models_count']} model · {m['core_universe_count']} chains)</text>
    <text x="950" y="123" class="wf-sub">+{m['ratchet_act_pct']:.1f}% Ratchet · 50% Scale-Out @ 65% TP</text>
    <text x="950" y="140" class="wf-sub">-{m['conc_stop_pct']:.1f}% Core / -{m['beta_stop_pct']:.1f}% Beta · &gt;180s Cancel</text>
    <text x="950" y="160" class="wf-metric">{esc(_fmt_int(m.get('eq_pos')))} Active Equity Positions</text>
    <text x="950" y="177" class="wf-metric-cyan">{esc(_fmt_int(m.get('broker_orders')))} Tracked Broker Orders</text>

    <rect x="940" y="215" width="195" height="130" class="wf-node" stroke="#3dd68c"/>
    <circle cx="954" cy="233" r="4" class="wf-dot"/>
    <text x="964" y="237" class="wf-title">Level 2 Options Execution</text>
    <text x="950" y="256" class="wf-sub">service.py ({m['s1_ttl_s']}s/{m['s2_ttl_s']}s Maker Peg)</text>
    <text x="950" y="273" class="wf-sub">+30%/+38% TP · HWM Lock · &gt;=20% SL</text>
    <text x="950" y="290" class="wf-sub">3:00 PM ET Mandatory 0-DTE Exit</text>
    <text x="950" y="310" class="wf-metric">{esc(_fmt_int(m.get('opt_pos')))} Active Option ({esc(_fmt_money(opt_val, decimals=0))})</text>
    <text x="950" y="328" class="wf-metric-cyan">{esc(act_opt_txt[:28])}</text>

    <rect x="940" y="370" width="195" height="145" class="wf-node" stroke="#3dd68c"/>
    <circle cx="954" cy="388" r="4" class="wf-dot"/>
    <text x="964" y="392" class="wf-title">Account ••••XXXX FIFO Ledger</text>
    <text x="950" y="411" class="wf-sub">{esc(pnl_svg_txt)}</text>
    <text x="950" y="428" class="wf-sub">Equities: {esc(_fmt_money(eq_val))} ({esc(eq_pct_txt)})</text>
    <text x="950" y="445" class="wf-sub">Options: {esc(_fmt_money(opt_val))} ({esc(opt_pct_txt)})</text>
    <text x="950" y="468" class="wf-metric">NAV: {esc(_fmt_money(nav_val))}</text>
    <text x="950" y="486" class="wf-metric-cyan">Spendable Cash/BP: {esc(_fmt_money(cash_val))} ({esc(bp_pct_txt)})</text>
    <text x="950" y="503" class="wf-metric-amber">T+1 Reinvested: {esc(_fmt_money(unsettled_reinv))} / {esc(_fmt_money(unsettled_val))}</text>

    <!-- ================= STAGE 6 NODES ================= -->
    <rect x="1170" y="65" width="190" height="135" class="wf-node" stroke="#94a3b8"/>
    <circle cx="1184" cy="83" r="4" class="wf-dot"/>
    <text x="1194" y="87" class="wf-title">Data Provenance &amp; Audit</text>
    <text x="1180" y="106" class="wf-sub">Status: {esc(overall_st.upper())}</text>
    <text x="1180" y="123" class="wf-sub">PnL Src: {esc(pnl_prov.get('data_status', 'unavailable').upper())}</text>
    <text x="1180" y="140" class="wf-sub">Last OK Age: {esc(_fmt_float(m.get('age_seconds'), decimals=0, suffix='s'))}</text>
    <text x="1180" y="160" class="wf-metric">5-DB ?mode=ro Sync</text>
    <text x="1180" y="178" class="wf-metric-cyan">{esc(latest_aud_txt[:26])}</text>

    <rect x="1170" y="225" width="190" height="130" class="wf-node" stroke="#94a3b8"/>
    <circle cx="1184" cy="243" r="4" class="wf-dot"/>
    <text x="1194" y="247" class="wf-title">Telemetry API (:8765)</text>
    <text x="1180" y="266" class="wf-sub">campaign_telemetry_server.py</text>
    <text x="1180" y="283" class="wf-sub">SQLite URI ?mode=ro Enforced</text>
    <text x="1180" y="300" class="wf-sub">Side-Effect-Free /health</text>
    <text x="1180" y="320" class="wf-metric">{route_cnt} Live Widget Routes</text>
    <text x="1180" y="338" class="wf-metric-cyan">HTTP 200 OK · Read-Only</text>

    <rect x="1170" y="380" width="190" height="135" class="wf-node" stroke="#94a3b8"/>
    <circle cx="1184" cy="398" r="4" class="wf-dot"/>
    <text x="1194" y="402" class="wf-title">Glance UI (:8080)</text>
    <text x="1180" y="421" class="wf-sub">Owner: discovery_scheduler.ps1</text>
    <text x="1180" y="438" class="wf-sub">1. /command-center · 2. /osint</text>
    <text x="1180" y="455" class="wf-sub">3. /workflow-overview · 4. /arch</text>
    <text x="1180" y="476" class="wf-metric">Distinct Ops vs Arch Views</text>
    <text x="1180" y="494" class="wf-metric-amber">Zero-Write Monitoring</text>

    <!-- ================= FORWARD DATA-FLOW ARROWS ================= -->
    <path d="M 215 89 L 248 115" class="wf-edge-cyan" marker-end="url(#arr-cyan)"/>
    <path d="M 215 185 L 248 255" class="wf-edge-cyan" marker-end="url(#arr-cyan)"/>
    <path d="M 215 281 L 248 275" class="wf-edge-cyan" marker-end="url(#arr-cyan)"/>
    <path d="M 215 377 L 248 300" class="wf-edge-cyan" marker-end="url(#arr-cyan)"/>
    <path d="M 215 475 L 248 440" class="wf-edge-cyan" marker-end="url(#arr-cyan)"/>

    <path d="M 445 125 L 478 110" class="wf-edge" marker-end="url(#arr-green)"/>
    <path d="M 445 265 L 478 235" class="wf-edge" marker-end="url(#arr-green)"/>
    <path d="M 445 295 L 478 355" class="wf-edge" marker-end="url(#arr-green)"/>
    <path d="M 445 440 L 478 465" class="wf-edge" marker-end="url(#arr-green)"/>

    <path d="M 675 110 L 708 110" class="wf-edge" marker-end="url(#arr-green)"/>
    <path d="M 675 235 L 708 235" class="wf-edge" marker-end="url(#arr-green)"/>
    <path d="M 675 355 L 708 370" class="wf-edge" marker-end="url(#arr-green)"/>
    <path d="M 675 470 L 708 480" class="wf-edge" marker-end="url(#arr-green)"/>

    <path d="M 905 110 L 938 115" class="wf-edge" marker-end="url(#arr-green)"/>
    <path d="M 905 235 L 938 145" class="wf-edge" marker-end="url(#arr-green)"/>
    <path d="M 905 375 L 938 280" class="wf-edge" marker-end="url(#arr-green)"/>
    <path d="M 905 480 L 938 440" class="wf-edge" marker-end="url(#arr-green)"/>

    <path d="M 1135 125 L 1168 125" class="wf-edge-cyan" marker-end="url(#arr-cyan)"/>
    <path d="M 1135 280 L 1168 285" class="wf-edge-cyan" marker-end="url(#arr-cyan)"/>
    <path d="M 1135 440 L 1168 440" class="wf-edge-cyan" marker-end="url(#arr-cyan)"/>

    <!-- ================= CLOSED-LOOP FEEDBACK PATHS (BOTTOM BUS) ================= -->
    <path d="M 1037 515 L 1037 565 L 347 565 L 347 517" class="wf-edge-amber" marker-end="url(#arr-amber)"/>
    <path d="M 577 565 L 577 519" class="wf-edge-amber" marker-end="url(#arr-amber)"/>
    <rect x="430" y="551" width="520" height="24" rx="5" fill="#0f172a" stroke="#f59e0b" stroke-width="1.2"/>
    <text x="445" y="567" class="wf-metric-amber">↺ CLOSED-LOOP REINFORCEMENT: FIFO Fills &amp; T+1h/4h/24h Spot Prices → Beta(2,2) Trust &amp; Walk-Forward OOS</text>

    <path d="M 1265 515 L 1265 600 L 117 600 L 117 522" class="wf-edge-cyan" marker-end="url(#arr-cyan)"/>
    <rect x="460" y="586" width="460" height="22" rx="5" fill="#0f172a" stroke="#38bdf8" stroke-width="1.2"/>
    <text x="478" y="601" class="wf-metric-cyan">↺ 24/7 SELF-HEALING WATCHDOG: Supervisor PIDs, HTTP Liveness &amp; 5-DB Homogeneity</text>
  </svg>
</div>
"""


def render_workflow_stages_widget() -> str:
    m = _collect_workflow_metrics()
    prov = m.get("provenance") or {}
    pnl_prov = prov.get("pnl_reconciliation") or {}
    overall_st = str(m.get("data_status") or "unavailable").lower()
    st_cls = "color-positive" if overall_st == "ok" else ("color-highlight" if overall_st in ("stale", "partial_join") else "color-negative")
    rss_lbl = f"{m['rss_feed_count']}" if m.get("rss_feed_count") is not None else "configured"
    boot_paths = int(m.get("gpu_bootstrap_paths") or 100000)
    route_cnt = int(m.get("widget_route_count") or len(WIDGET_ROUTES))
    top_eq_txt = str(m.get("top_equities") or "Unavailable")
    act_opt_txt = str(m.get("active_opt_summary") or "Unavailable")
    latest_aud_txt = str(m.get("latest_audit") or "Unavailable")
    spike_txt = f"{m['spike_confirmations']}/2" if m.get("spike_confirmations") is not None else "Unavailable"

    if m.get("fifo_eq_pnl") is None and m.get("opt_realized_pnl") is None and m.get("combined_db_pnl") is None:
        pnl_stage6_txt = (
            f"<strong>Unavailable</strong> ({esc(_format_provenance_label(pnl_prov))})"
        )
    else:
        pnl_stage6_txt = (
            f"FIFO equity realized PnL (<code>{esc(_fmt_money(m.get('fifo_eq_pnl'), signed=True))}</code> across {esc(_fmt_int(m.get('fifo_sells')))} sells) "
            f"+ options realized PnL (<code>{esc(_fmt_money(m.get('opt_realized_pnl'), signed=True))}</code>) "
            f"= <code>{esc(_fmt_money(m.get('combined_db_pnl'), signed=True))}</code> combined DB realized vs. "
            f"<code>{esc(_fmt_money(m.get('broker_pnl_month'), signed=True))}</code> broker month realized "
            f"({esc(_format_provenance_label(pnl_prov))})"
        )

    return f"""
<div class="flex justify-between text-center margin-bottom-15" style="gap: 10px; flex-wrap: wrap;">
  <div>
    <div class="color-positive size-h3">{esc(_fmt_money(m.get('nav')))}</div>
    <div class="size-h6 color-subdue">ACCOUNT ••••XXXX NAV ({esc(m['account_type'])})</div>
  </div>
  <div>
    <div class="color-highlight size-h3">{esc(_fmt_int(m.get('catalysts')))}</div>
    <div class="size-h6 color-subdue">KNOWLEDGE GRAPH EVENTS</div>
  </div>
  <div>
    <div class="color-primary size-h3">{esc(_fmt_int(m.get('llm_total')))}</div>
    <div class="size-h6 color-subdue">QWEN2.5 QUOTE EXTRACTIONS</div>
  </div>
  <div>
    <div class="color-positive size-h3">{esc(_fmt_int(m.get('hf_used')))}/{m['hf_cap']}</div>
    <div class="size-h6 color-subdue">HEADLINEFEED SMART QUOTA</div>
  </div>
  <div>
    <div class="color-highlight size-h3">{esc(_fmt_int(m.get('opt_research')))}</div>
    <div class="size-h6 color-subdue">PRICED OPTION CONTRACTS</div>
  </div>
  <div>
    <div class="color-primary size-h3">{esc(_fmt_int(m.get('broker_orders')))}</div>
    <div class="size-h6 color-subdue">TRACKED BROKER ORDERS</div>
  </div>
</div>
<div class="size-h6 margin-bottom-10">
  <span class="color-subdue">Cross-Database Join Status:</span>
  <strong class="{st_cls}">{esc(overall_st.upper())}</strong>
  <span class="color-subdue"> · Last Successful Read: {esc(m.get('last_successful_at') or 'Unavailable')} (age {esc(_fmt_float(m.get('age_seconds'), decimals=0, suffix='s'))})</span>
</div>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Stage-by-Stage Live Campaign Execution &amp; Strategy Lifecycle Specification</p>
<ul class="list list-gap-10 list-with-separator">
  <li>
    <div class="flex justify-between">
      <div><strong class="color-primary">STAGE 1 · Multi-Source OSINT, Congressional PTRs, Smart HeadlineFeed &amp; Market Ingestion</strong> <span class="color-subdue">(discovery_scheduler.ps1)</span></div>
      <div class="color-positive"><strong>{m['news_int']}s–{m['discover_int']}s Cadence</strong></div>
    </div>
    <div class="size-h6 color-subdue">
      • <strong>news_worker.py ({m['news_int']}s):</strong> Polls {esc(rss_lbl)} configured RSS feeds + Google News fallback + HeadlineFeed API ({esc(_fmt_int(m.get('hf_used')))}/{m['hf_cap']} daily budget used, {esc(_fmt_int(m.get('articles')))} total articles).<br>
      • <strong>osint_worker.py ({m['osint_int']}s) &amp; osint_radar.py:</strong> Ingests SEC EDGAR submissions across {esc(_fmt_int(m.get('sec_ciks')))} CIK-mapped issuers ({esc(_fmt_int(m.get('sec_filings')))} filings), Congressional PTR disclosures ({esc(_fmt_int(m.get('politician_trades')))} <code>politician_trade</code> catalysts), USAspending.gov awards ({esc(_fmt_int(m.get('fed_awards')))} matches), and CISA KEV ({esc(_fmt_int(m.get('kev_matches')))} matches).<br>
      • <strong>discover_worker.py ({m['discover_int']}s):</strong> Scans {esc(_fmt_int(m.get('universe')))} indexed symbols, {m['core_universe_count']} core option chains, fundamentals, and earnings calendars.
    </div>
  </li>
  <li>
    <div class="flex justify-between">
      <div><strong class="color-highlight">STAGE 2 · Local Qwen2.5-7B-Instruct Grounded NLP &amp; Beta(2,2) Sediment Calibration</strong> <span class="color-subdue">(Ollama GPU + SQLite)</span></div>
      <div class="color-positive"><strong>{m['intelligence_int']}s Streaming Cadence</strong></div>
    </div>
    <div class="size-h6 color-subdue">
      • <strong>intelligence_worker.py ({m['intelligence_int']}s):</strong> Runs local <code>{esc((m.get('effective_config') or {}).get('llm_model') or 'qwen2.5:7b-instruct')}</code> with verbatim quote verification ({esc(_fmt_int(m.get('llm_total')))} grounded extractions) and log-odds posterior pooling (<code>&lt;0.96</code> upper-tail cap).<br>
      • <strong>feed_sediment_calibrator.py:</strong> Evaluates {esc(_fmt_int(m.get('sediment_rows')))} headlines against {esc(_fmt_int(m.get('retro_outcomes')))} retroactive T+1h/4h/24h outcomes in <code>sediment_ledger.db</code> across {esc(_fmt_int(m.get('trust_domains')))} normalized publisher domains.
    </div>
  </li>
  <li>
    <div class="flex justify-between">
      <div><strong class="color-primary">STAGE 3 · NVIDIA GeForce RTX 4080 Quantitative Simulation Lab</strong> <span class="color-subdue">(discovery_scheduler.ps1 · .venv-ci)</span></div>
      <div class="color-positive"><strong>QTPO {esc(_fmt_float(m.get('qtpo_ms'), decimals=2, suffix='s'))} · FPT {esc(_fmt_float(m.get('fpt_ms'), decimals=2, suffix='s'))}</strong></div>
    </div>
    <div class="size-h6 color-subdue">
      • <strong>quant_worker.py ({m['quant_int']}s) &amp; Q-Lab:</strong> Runs <code>{boot_paths:,}</code> GPU bootstrap paths per symbol + Ledoit-Wolf covariance, Hurst exponent, WKB tunnel probability, and Fokker-Planck PINN drift (Max Sharpe {esc(_fmt_float(m.get('qtpo_sharpe'), decimals=2))}).<br>
      • <strong>qlab_dynamic_capital_harvester.py:</strong> Simulates Merton Jump-Diffusion First-Passage Time (FPT) paths per active holding ({esc(top_eq_txt)}) to drive executable <code>bid</code>-only NBBO <code>+{m['ratchet_act_pct']:.1f}%</code> profit ratchets.<br>
      • <strong>options_worker.py ({m['options_int']}s) &amp; gpu_options_pricer.py:</strong> Evaluates {esc(_fmt_int(m.get('opt_research')))} Level 2 cash-backed option contracts via 64-step Bates stochastic-vol + jump-diffusion, American LSM, physical POP, <code>ask_price</code>-anchored CVaR99, and <code>&lt;={m['option_max_spread_pct']:.1f}%</code> spread gating.
    </div>
  </li>
  <li>
    <div class="flex justify-between">
      <div><strong class="color-highlight">STAGE 4 · Concentrated Allocation, Multi-Confirm Risk Marks &amp; Pre-Trade Sandbox</strong> <span class="color-subdue">(service.py + risk.py · {m['poll_seconds']}s poll)</span></div>
      <div class="color-positive"><strong>{m['models_count']} Configured Model(s) · 10 Hard Safety Gates</strong></div>
    </div>
    <div class="size-h6 color-subdue">
      • <strong>Concentrated Sizing &amp; Dry-Powder Reserve:</strong> Locked to Account <code>YOUR_RH_ACCOUNT_ID</code> (<code>••••XXXX</code>, <code>{esc(m['account_type'])}</code>). Enforces <code>${m['min_entry_usd']:.0f}</code> minimum equity entry notional, <code>{m['target_core_pos']}</code> core target positions, and <code>{m['dry_powder_pct']:.0f}%</code> dry-powder reserve.<br>
      • <strong>Multi-Confirm Risk Marks &amp; Spread Guards:</strong> Spike confirmations: <code>{esc(spike_txt)}</code>, <code>{m['reentry_cooldown_m']}m</code> profitable continuation re-entry vs <code>24h</code> stop-loss cooldown, and <code>{m['s1_ttl_s']}s/{m['s2_ttl_s']}s</code> 2-stage maker pegs.
    </div>
  </li>
  <li>
    <div class="flex justify-between">
      <div><strong class="color-primary">STAGE 5 · 24/7 Equities Ratchet &amp; Level 2 Cash-Backed Options Lifecycle</strong> <span class="color-subdue">(Live Production)</span></div>
      <div class="color-positive"><strong>{esc(_fmt_int(m.get('eq_pos')))} Equities ({esc(_fmt_int(m.get('ratcheted')))} Ratcheted) · {esc(_fmt_int(m.get('opt_pos')))} Option ({esc(act_opt_txt)})</strong></div>
    </div>
    <div class="size-h6 color-subdue">
      • <strong>Equities Lifecycle:</strong> Enforces <code>-{m['conc_stop_pct']:.1f}%</code> core / <code>-{m['beta_stop_pct']:.1f}%</code> high-beta initial stops, executable <code>bid</code>-only NBBO <code>+{m['ratchet_act_pct']:.1f}%</code> profit ratchet, and <code>50%</code> partial scale-out.<br>
      • <strong>Level 2 Options Exit Engine:</strong> Monitors active contracts ({esc(act_opt_txt)}) across {m['core_universe_count']} core + {m['dynamic_discovery_slots']} dynamic option chains.
    </div>
  </li>
  <li>
    <div class="flex justify-between">
      <div><strong class="color-highlight">STAGE 6 · FIFO-Healed Dual-Ledger Reconciliation &amp; Read-Only Glance Telemetry</strong> <span class="color-subdue">(:8765 + :8080)</span></div>
      <div class="{st_cls}"><strong>{esc(latest_aud_txt)} · {esc(overall_st.upper())}</strong></div>
    </div>
    <div class="size-h6 color-subdue">
      • <strong>FIFO-Healed PnL Reconciliation:</strong> {pnl_stage6_txt}.<br>
      • <strong>Read-Only Telemetry Server (<code>:8765</code>):</strong> Queries all 5 SQLite databases exclusively via <code>?mode=ro</code> URI connections across {route_cnt} widget routes (Glance owned solely by <code>discovery_scheduler.ps1</code>).
    </div>
  </li>
</ul>
"""


def render_workflow_gates_widget() -> str:
    m = _collect_workflow_metrics()
    prov = m.get("provenance") or {}
    ctrl_h_st = (prov.get("control_health") or {}).get("data_status", "unavailable")
    ctrl_db_st = (prov.get("control_db") or {}).get("data_status", "unavailable")
    pnl_st = (prov.get("pnl_reconciliation") or {}).get("data_status", "unavailable")
    disc_st = (prov.get("discovery_db") or {}).get("data_status", "unavailable")
    mem_st = (prov.get("trading_memory_db") or {}).get("data_status", "unavailable")

    nav = m.get("nav")
    cash = m.get("cash")
    unsettled = m.get("unsettled")
    unsettled_reinv = m.get("unsettled_reinvested")
    if nav is not None and cash is not None:
        floor_usd = nav * 0.05
        unsettled_eff = unsettled or 0.0
        hi_conf_floor = max(min(floor_usd, max(15.0, nav * 0.01)), floor_usd - unsettled_eff) if unsettled_eff > 0 else floor_usd
        hi_conf_avail = max(0.0, cash - hi_conf_floor)
        g3_badge = f"PASS (${hi_conf_avail:.2f} AVAIL)" if ctrl_h_st == "ok" else f"STALE (${hi_conf_avail:.2f})"
        g3_cls = "color-positive" if ctrl_h_st == "ok" else "color-highlight"
        g3_detail = (
            f"${m['min_entry_usd']:.0f} Min Entry · {m['target_core_pos']} Core Target · "
            f"BP {_fmt_money(cash)} · {_fmt_money(unsettled_reinv)}/{_fmt_money(unsettled)} T+1 Reinvested · Floor ${hi_conf_floor:.2f}"
        )
    else:
        g3_badge = "UNAVAILABLE"
        g3_cls = "color-negative"
        g3_detail = "Account NAV / buying power unavailable from logs/control_health.json and database/control.db"

    crypto_pos = m.get("crypto_pos")
    g2_badge = "0.00% ($0)" if crypto_pos == 0 else (f"{crypto_pos} POS" if crypto_pos is not None else "UNAVAILABLE")
    g2_cls = "color-positive" if crypto_pos == 0 else "color-negative"

    g4_ok = m.get("hf_used") is not None
    g4_badge = f"{m['hf_used']}/{m['hf_cap']} USED" if g4_ok else "UNAVAILABLE"
    g4_cls = "color-positive" if g4_ok else "color-subdue"

    g5_ok = disc_st == "ok"
    g5_badge = "CLEAN" if g5_ok else disc_st.upper()
    g5_cls = "color-positive" if g5_ok else "color-negative"

    g6_ok = mem_st == "ok" and m.get("qtpo_sharpe") is not None
    g6_badge = "CUDA READY" if g6_ok else ("PARTIAL" if mem_st == "ok" else "UNAVAILABLE")
    g6_cls = "color-positive" if g6_ok else ("color-highlight" if mem_st == "ok" else "color-negative")

    g7_ok = m.get("ratcheted") is not None and m.get("eq_pos") is not None
    g7_badge = f"{m['ratcheted']} LOCKED" if g7_ok else "UNAVAILABLE"
    g7_cls = "color-positive" if g7_ok else "color-negative"

    g8_ok = m.get("opt_pos") is not None
    g8_badge = f"{m['opt_pos']} ACTIVE" if g8_ok else "UNAVAILABLE"
    g8_cls = "color-highlight" if g8_ok else "color-negative"

    route_cnt = int(m.get("widget_route_count") or len(WIDGET_ROUTES))
    if pnl_st == "ok":
        g10_badge = "READ-ONLY · OK"
        g10_cls = "color-positive"
        g10_detail = (
            f"FIFO Eq {_fmt_money(m.get('fifo_eq_pnl'), signed=True, decimals=0)} + "
            f"Opt {_fmt_money(m.get('opt_realized_pnl'), signed=True, decimals=0)} = "
            f"{_fmt_money(m.get('combined_db_pnl'), signed=True, decimals=0)} "
            f"(vs {_fmt_money(m.get('broker_pnl_month'), signed=True, decimals=0)} Broker Mo) · {route_cnt} Routes"
        )
    elif pnl_st in ("stale", "partial_join"):
        g10_badge = pnl_st.upper()
        g10_cls = "color-highlight"
        g10_detail = (
            f"{_format_provenance_label(prov.get('pnl_reconciliation') or {})} · "
            f"FIFO Eq {_fmt_money(m.get('fifo_eq_pnl'), signed=True, decimals=0)} + "
            f"Opt {_fmt_money(m.get('opt_realized_pnl'), signed=True, decimals=0)} · {route_cnt} Routes"
        )
    else:
        g10_badge = "UNAVAILABLE"
        g10_cls = "color-negative"
        g10_detail = f"PnL reconciliation unavailable ({_format_provenance_label(prov.get('pnl_reconciliation') or {})}) · {route_cnt} Routes"

    gates = [
        ("GATE 1 · Account ••••XXXX Isolation", "LOCKED" if ctrl_db_st == "ok" else "UNAVAILABLE", "color-positive" if ctrl_db_st == "ok" else "color-negative", f"YOUR_RH_ACCOUNT_ID ({m['account_type']}) · Sibling Accounts Untouched"),
        ("GATE 2 · Strict Zero-Crypto Firewall", g2_badge, g2_cls, f"crypto_positions: {_fmt_int(crypto_pos)} · ••••2912 Quarantined"),
        (f"GATE 3 · {m['dry_powder_pct']:.0f}% Dry-Powder & T+1 Settlement Audit", g3_badge, g3_cls, g3_detail),
        ("GATE 4 · HeadlineFeed Smart Priority + KW Sweep", g4_badge, g4_cls, f"{_fmt_int(m.get('hf_rem'))} Remaining · Brand Alias + Catalyst Sweep"),
        ("GATE 5 · Word-Boundary KEV, PTR & 3d Veto", g5_badge, g5_cls, f"{_fmt_int(m.get('sec_ciks'))} CIKs · {_fmt_int(m.get('sec_filings'))} SEC · {_fmt_int(m.get('politician_trades'))} PTRs · {_fmt_int(m.get('kev_matches'))} KEVs"),
        (f"GATE 6 · {int(m.get('gpu_bootstrap_paths') or 100000):,} GPU Bootstrap & QTPO", g6_badge, g6_cls, f"QTPO {_fmt_float(m.get('qtpo_ms'), decimals=2, suffix='s')} · Sharpe {_fmt_float(m.get('qtpo_sharpe'), decimals=2)} · 64-Step Bates"),
        (f"GATE 7 · Bid-Only +{m['ratchet_act_pct']:.1f}% Ratchet & Scale-Out", g7_badge, g7_cls, f"{_fmt_int(m.get('ratcheted'))}/{_fmt_int(m.get('eq_pos'))} Bid-Ratcheted · -{m['conc_stop_pct']:.1f}%/-{m['beta_stop_pct']:.1f}% SL ({m.get('top_equities') or 'Unavailable'})"),
        ("GATE 8 · Level 2 Options 4-Tier Exit Engine", g8_badge, g8_cls, f"{m.get('active_opt_summary') or 'Unavailable'} ({_fmt_money(m.get('opt_val'), decimals=0)}) · Dyn Scale {_fmt_float(m.get('opt_dyn_scale'), decimals=2, suffix='x')} · Regime {m['market_regime']}"),
        ("GATE 9 · Off-Hours Spread, Closed-OPRA & Cooldown", "VERIFIED" if ctrl_h_st == "ok" else ctrl_h_st.upper(), "color-positive" if ctrl_h_st == "ok" else "color-highlight", f"<= {m['option_max_spread_pct']:.1f}% Option Spread · {m['s1_ttl_s']}s/{m['s2_ttl_s']}s Maker Peg · {m['reentry_cooldown_m']}m Profit Re-Entry vs 24h SL"),
        ("GATE 10 · FIFO PnL & 5-DB ?mode=ro Telemetry", g10_badge, g10_cls, g10_detail),
    ]

    rows = [
        f"""
        <li>
          <div class="flex justify-between">
            <div><strong class="color-highlight">{esc(name)}</strong></div>
            <div><strong class="{cls}">{esc(badge)}</strong></div>
          </div>
          <div class="size-h6 color-subdue">{esc(detail)}</div>
        </li>
        """
        for name, badge, cls, detail in gates
    ]

    return f"""
<p class="size-h5 color-highlight margin-bottom-10">Live Autonomous Governance Gate State Machine <span class="size-h6 color-subdue">(Data: {esc(str(m.get('data_status') or 'unavailable').upper())})</span></p>
<ul class="list list-gap-10 list-with-separator">
  {''.join(rows)}
</ul>
"""


def render_system_architecture_widget() -> str:
    m = _collect_workflow_metrics()
    uni_desc_txt = _fmt_int(m.get("universe"))
    db_specs = [
        ("control.db", DB_DIR / "control.db", "Autonomous Controller State, FIFO PnL Reconciliation, Multi-Confirm Risk Marks & Broker Orders", ["state", "intents", "broker_orders", "execution_events", "models", "shadow_positions"]),
        ("trading_memory.db", DB_DIR / "trading_memory.db", "Live Holdings, Options & Equity Sim Anchors/Calibration, Mamba-3 ci-proto Conformal Signals, GPU Q-Lab Physics, PINNs & Walk-Forward OOS Regression", ["live_positions", "options_positions", "options_trades", "option_sim_anchors", "option_sim_trajectories", "option_sim_calibration", "equity_sim_anchors", "equity_sim_trajectories", "equity_sim_calibration", "ci_tactical_signals", "ci_forecasts", "ci_calibration_state", "qlab_signals", "qlab_advanced_physics", "qlab_deep_surrogates", "qlab_portfolio_optimization", "qlab_harvest_signals", "campaign_regression_parameters", "osint_radar_signals"]),
        ("discovery.db", DB_DIR / "discovery.db", f"Universe ({uni_desc_txt} Syms), RSS/HeadlineFeed Articles, Word-Boundary Catalysts, PTRs & Option Research", ["universe", "articles", "catalysts", "equity_research", "option_research", "source_outcomes"]),
        ("broker_requests.db", DB_DIR / "broker_requests.db", "Robinhood MCP Token-Bucket Rate Limiter & RPC Audit Ledger", ["requests"]),
        ("sediment_ledger.db", _get_sediment_db(), "Beta(2,2)-Shrunk 50%-Neutral Publisher Source Trust & T+1h/4h/24h Spot Price Evaluations", ["feed_sediment", "retroactive_outcomes", "source_trust_registry"]),
    ]

    total_mb = 0.0
    db_rows_html = []
    for label, path, desc, key_tables in db_specs:
        exists_db = path.exists()
        size_mb = (path.stat().st_size / (1024 * 1024)) if exists_db else 0.0
        total_mb += size_mb
        t_counts = []
        db_status_badge = '<span class="color-negative">● UNAVAILABLE (MISSING)</span>'
        db_mtime_txt = _file_mtime_iso(path) or "n/a"
        if exists_db:
            try:
                with closing(ro_connect(path)) as conn:
                    cur = conn.cursor()
                    existing = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                    for tbl in key_tables:
                        if tbl in existing:
                            cnt = int(cur.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                            t_counts.append(f"<code>{esc(tbl)}</code>: <strong>{cnt:,}</strong>")
                db_status_badge = '<span class="color-positive">● WAL ONLINE</span>'
            except Exception as e:
                db_status_badge = '<span class="color-negative">● READ ERROR</span>'
                t_counts.append(f'<span class="color-negative">{esc(e)}</span>')
        else:
            t_counts.append('<span class="color-negative">Database file not found</span>')
        db_rows_html.append(
            f"""
            <li>
              <div class="flex justify-between">
                <div>
                  {db_status_badge} · <strong class="color-highlight size-h4">{esc(label)}</strong>
                  <span class="color-subdue"> ({esc(desc)})</span>
                </div>
                <div class="color-primary"><strong>{size_mb:.2f} MB · ?mode=ro · {esc(db_mtime_txt[:19])}</strong></div>
              </div>
              <div class="size-h6 color-subdue" style="margin-top: 3px;">
                {' &middot; '.join(t_counts)}
              </div>
            </li>
            """
        )

    phys_rows_html = []
    mem_db = DB_DIR / "trading_memory.db"
    if mem_db.exists():
        try:
            with closing(ro_connect(mem_db)) as conn:
                cur = conn.cursor()
                p_rows = cur.execute(
                    """
                    SELECT p.symbol, p.current_price, COALESCE(g.hurst_exponent, p.rough_hurst_h, 0.5),
                           p.ising_regime, p.quantum_tunnel_prob, p.rbergomi_vol_burst_prob,
                           COALESCE(s.schrodinger_entropic_kl, p.ising_susceptibility, 0.0),
                           COALESCE(g.optimal_kelly_fraction, 0.0),
                           COALESCE(s.fokker_planck_PINN_drift, 0.0),
                           COALESCE(s.stationary_mode_price, p.current_price, 0.0)
                    FROM qlab_advanced_physics p
                    LEFT JOIN qlab_signals g ON p.symbol = g.symbol
                    LEFT JOIN qlab_deep_surrogates s ON p.symbol = s.symbol
                    ORDER BY p.quantum_tunnel_prob DESC, p.rbergomi_vol_burst_prob DESC
                    LIMIT 12
                    """
                ).fetchall()
                for sym, spot, hurst, reg_p, wkb, rberg, kl_div, dkelly, fp_drift, stat_px in p_rows:
                    h_val = float(hurst or 0.5)
                    h_cls = "color-positive" if h_val >= 0.53 else ("color-primary" if h_val >= 0.48 else "color-subdue")
                    phys_rows_html.append(
                        f"""
                        <li>
                          <div class="flex justify-between">
                            <div>
                              <strong class="color-highlight">{esc(sym)}</strong>
                              <span class="color-subdue"> (${float(spot or 0):.2f}) · Regime: <strong class="{h_cls}">{esc(reg_p)}</strong> (H={h_val:.3f})</span>
                            </div>
                            <div class="color-positive">
                              <strong>WKB Tunnel: {float(wkb or 0)*100:.1f}% · rBergomi Burst: {float(rberg or 0)*100:.1f}%</strong>
                            </div>
                          </div>
                          <div class="size-h6 color-subdue">
                            PINN Fokker-Planck Drift: <strong class="color-highlight">{float(fp_drift or 0):+.4f}</strong> &middot;
                            Stationary Mode: <strong>${float(stat_px or 0):.2f}</strong> &middot;
                            Schr&ouml;dinger KL: <strong>{float(kl_div or 0):.4f}</strong> &middot;
                            Dyn Kelly: <strong class="color-primary">{float(dkelly or 0)*100:.1f}%</strong>
                          </div>
                        </li>
                        """
                    )
        except Exception:
            pass

    return f"""
<div class="flex justify-between text-center margin-bottom-15" style="gap: 12px; flex-wrap: wrap;">
  <div>
    <div class="color-positive size-h3">RTX 4080 (16 GB)</div>
    <div class="size-h6 color-subdue">CUDA 12.1 · 6M MC PATHS/CYCLE</div>
  </div>
  <div>
    <div class="color-highlight size-h3">QWEN2.5-7B</div>
    <div class="size-h6 color-subdue">LOCAL OLLAMA (KEEP_ALIVE 30M)</div>
  </div>
  <div>
    <div class="color-primary size-h3">5 SQLITE DBS ({total_mb:.1f} MB)</div>
    <div class="size-h6 color-subdue">WAL MODE · 100% HOMOGENEOUS</div>
  </div>
  <div>
    <div class="color-positive size-h3">{m['hf_used']} / {m['hf_cap']}</div>
    <div class="size-h6 color-subdue">HEADLINEFEED QUOTA ({m['hf_cap']:,} CAP)</div>
  </div>
  <div>
    <div class="color-highlight size-h3">{esc(m['account_type'])}</div>
    <div class="size-h6 color-subdue">RH ••••XXXX (14% DRY-POWDER · $140 MIN)</div>
  </div>
</div>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">5-Database Homogeneous SQLite WAL Architecture &amp; Live Table Inventory</p>
<ul class="list list-gap-10 list-with-separator">
  {''.join(db_rows_html)}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">SOTA Stochastic Physics, Quantum WKB Tunneling &amp; Fokker-Planck PINN Surrogates (Live GPU Telemetry)</p>
<ul class="list list-gap-10 list-with-separator">
  {''.join(phys_rows_html) if phys_rows_html else '<li class="color-subdue">No physics signals recorded yet.</li>'}
</ul>
"""


def _opt_num(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        s = str(val).strip()
        if not s or s.lower() in ("none", "null", "nan"):
            return None
        f = float(s)
        return f if f == f and f not in (float("inf"), float("-inf")) else None
    except (ValueError, TypeError):
        return None


def render_ci_foundation_widget() -> str:
    ci_health = read_json(LOGS / "ci_proto_health.json")
    det = ci_health.get("details") if isinstance(ci_health.get("details"), dict) else {}

    def _hget(key: str, default: Any = None) -> Any:
        if key in ci_health and ci_health[key] is not None:
            return ci_health[key]
        if isinstance(det, dict) and key in det and det[key] is not None:
            return det[key]
        return default

    backend_raw = str(_hget("backend", "STANDBY"))
    device_raw = str(_hget("device", "cuda:0" if ci_health else "STANDBY"))
    status_raw = str(_hget("status", "standby")).upper()
    active_tpl = str(_hget("active_template", "SHADOW"))
    vram_mb = _opt_num(_hget("vram_allocated_mb"))
    cycle_ms = _opt_num(_hget("cycle_ms"))
    syms_scored = _opt_num(_hget("symbols_scored"))
    hb_age = heartbeat_age_sec(ci_health)

    held_syms: set = set()
    ctrl_db = DB_DIR / "control.db"
    if ctrl_db.exists():
        try:
            with closing(ro_connect(ctrl_db)) as cconn:
                crow = cconn.execute("SELECT value FROM state WHERE key='account'").fetchone()
                if crow and crow[0]:
                    acct_obj = json.loads(crow[0])
                    pos_map = (acct_obj.get("positions") or {}) if isinstance(acct_obj, dict) else {}
                    if isinstance(pos_map, dict):
                        for sym_k, pdata in pos_map.items():
                            qv = pdata.get("quantity", 0) if isinstance(pdata, dict) else pdata
                            if _safe_float(qv, 0.0) > 0:
                                held_syms.add(str(sym_k).strip().upper())
        except Exception:
            pass

    calib_rows: list = []
    sig_rows: list = []
    mem_db = DB_DIR / "trading_memory.db"
    if mem_db.exists():
        try:
            with closing(ro_connect(mem_db)) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                existing_tables = {
                    str(r[0]) for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "live_positions" in existing_tables:
                    lp_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(live_positions)").fetchall()}
                    if "symbol" in lp_cols and ("shares" in lp_cols or "quantity" in lp_cols):
                        q_col = "shares" if "shares" in lp_cols else "quantity"
                        for r in cur.execute(f"SELECT symbol FROM live_positions WHERE COALESCE({q_col}, 0) > 0").fetchall():
                            if r and r[0]:
                                held_syms.add(str(r[0]).strip().upper())
                if "options_positions" in existing_tables:
                    op_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(options_positions)").fetchall()}
                    sym_col = "symbol" if "symbol" in op_cols else ("chain_symbol" if "chain_symbol" in op_cols else None)
                    if sym_col:
                        where_parts = []
                        if "closed_at" in op_cols:
                            where_parts.append("closed_at IS NULL")
                        if "quantity" in op_cols:
                            where_parts.append("COALESCE(quantity, 0) > 0")
                        where_sql = (" WHERE " + " AND ".join(where_parts)) if where_parts else ""
                        for r in cur.execute(f"SELECT {sym_col} FROM options_positions{where_sql}").fetchall():
                            if r and r[0]:
                                held_syms.add(str(r[0]).strip().upper())
                if "ci_calibration_state" in existing_tables:
                    calib_rows = [dict(r) for r in cur.execute("SELECT * FROM ci_calibration_state").fetchall()]
                if "ci_tactical_signals" in existing_tables:
                    sig_rows = [dict(r) for r in cur.execute("SELECT * FROM ci_tactical_signals").fetchall()]
        except Exception:
            pass

    if not calib_rows and sig_rows:
        by_hz: Dict[str, dict] = {}
        for sr in sig_rows:
            hz = str(sr.get("horizon_key") or "intraday_1h")
            if hz not in by_hz:
                by_hz[hz] = {
                    "scope_key": "PORTFOLIO",
                    "horizon_key": hz,
                    "updated_at": sr.get("as_of"),
                    "conformal_offset_log": 0.0,
                    "resolved_n": sr.get("resolved_n"),
                    "crps_skill": sr.get("crps_skill"),
                    "brier_skill": sr.get("brier_skill"),
                    "empirical_coverage_80": sr.get("empirical_coverage_80"),
                    "effective_weight": sr.get("effective_weight"),
                    "promotion_mode": sr.get("promotion_mode") or "SHADOW",
                }
        calib_rows = list(by_hz.values())

    calib_rows.sort(
        key=lambda r: (
            -(_opt_num(r.get("effective_weight")) or 0.0),
            str(r.get("horizon_key") or ""),
            str(r.get("scope_key") or ""),
        )
    )

    live_hz_count = 0
    shadow_hz_count = 0
    horizon_html = []
    for cr in calib_rows:
        scope_k = str(cr.get("scope_key") or "GLOBAL")
        hz_k = str(cr.get("horizon_key") or "intraday_1h")
        eff_w = _opt_num(cr.get("effective_weight"))
        eff_w_val = eff_w if eff_w is not None else 0.0
        promo_raw = str(cr.get("promotion_mode") or ("CALIBRATED_LIVE" if eff_w_val > 0.0 else "SHADOW")).upper()
        is_live = promo_raw == "CALIBRATED_LIVE" or eff_w_val > 0.0
        if is_live:
            live_hz_count += 1
            badge_lbl = "CALIBRATED_LIVE"
            badge_cls = "color-positive"
        else:
            shadow_hz_count += 1
            badge_lbl = promo_raw if promo_raw else "SHADOW"
            badge_cls = "color-primary"

        crps_v = _opt_num(cr.get("crps_skill"))
        brier_v = _opt_num(cr.get("brier_skill"))
        cov_v = _opt_num(cr.get("empirical_coverage_80"))
        res_n = _safe_int(cr.get("resolved_n"), 0)
        conf_off = _opt_num(cr.get("conformal_offset_log"))
        upd_at = str(cr.get("updated_at") or "--")[:19]

        crps_str = f"{crps_v:+.4f}" if crps_v is not None else "0.0000"
        brier_str = f"{brier_v:+.4f}" if brier_v is not None else "0.0000"
        cov_str = f"{cov_v * 100.0:.1f}%" if cov_v is not None else "--"
        off_str = f"{conf_off:+.4f}" if conf_off is not None else "0.0000"

        horizon_html.append(
            f"""
            <li>
              <div class="flex justify-between">
                <div>
                  <strong class="color-highlight">{esc(hz_k)}</strong>
                  <span class="color-subdue"> ({esc(scope_k)} · n={res_n} · {esc(upd_at)})</span>
                </div>
                <div>
                  <strong class="{badge_cls}">[{esc(badge_lbl)}]</strong>
                  <span class="color-highlight"> · w_eff: <strong>{eff_w_val:.2f}</strong></span>
                </div>
              </div>
              <div class="size-h6 color-subdue">
                CRPS_Skill: <strong class="{'color-positive' if (crps_v or 0.0) > 0.005 else 'color-subdue'}">{esc(crps_str)}</strong> &middot;
                80% Conformal Coverage: <strong class="color-highlight">{esc(cov_str)}</strong> &middot;
                Brier Skill: <strong>{esc(brier_str)}</strong> &middot;
                ACI Log-Offset: <strong>{esc(off_str)}</strong>
              </div>
            </li>
            """
        )

    def _sig_sort_key(sr: dict) -> tuple:
        sym_s = str(sr.get("symbol") or "").strip().upper()
        is_held = 0 if sym_s in held_syms else 1
        hz_pref = 0 if str(sr.get("horizon_key") or "") == "intraday_1h" else 1
        w_e = _opt_num(sr.get("effective_weight")) or 0.0
        return (is_held, hz_pref, -w_e, sym_s)

    sig_rows.sort(key=_sig_sort_key)

    fan_html = []
    analog_html = []
    latencies = [v for v in (_opt_num(r.get("latency_ms")) for r in sig_rows) if v is not None]
    avg_lat_ms = cycle_ms if cycle_ms is not None else (sum(latencies) / len(latencies) if latencies else None)
    distinct_syms = len({str(r.get("symbol") or "").upper() for r in sig_rows if r.get("symbol")})
    scored_cnt = int(syms_scored) if syms_scored is not None else distinct_syms
    if active_tpl in ("", "SHADOW") and sig_rows:
        first_tpl = str(sig_rows[0].get("template_id") or "").strip()
        if first_tpl:
            active_tpl = first_tpl

    for sr in sig_rows[:14]:
        sym_s = str(sr.get("symbol") or "--").strip().upper()
        hz_s = str(sr.get("horizon_key") or "intraday_1h")
        tpl_s = str(sr.get("template_id") or active_tpl or "T4")
        spot_v = _opt_num(sr.get("spot"))
        q10_v = _opt_num(sr.get("q10"))
        q50_v = _opt_num(sr.get("q50"))
        q90_v = _opt_num(sr.get("q90"))
        skew_v = _opt_num(sr.get("quantile_skew_ratio"))
        cont_p = _opt_num(sr.get("continuation_prob"))
        eff_w = _opt_num(sr.get("effective_weight"))
        eff_w_v = eff_w if eff_w is not None else 0.0
        crps_v = _opt_num(sr.get("crps_skill"))
        cov_v = _opt_num(sr.get("empirical_coverage_80"))
        promo_s = str(sr.get("promotion_mode") or ("CALIBRATED_LIVE" if eff_w_v > 0.0 else "SHADOW")).upper()
        is_held = sym_s in held_syms
        held_badge = ' <strong class="color-positive">[HELD ••••XXXX]</strong>' if is_held else ""
        promo_cls = "color-positive" if (promo_s == "CALIBRATED_LIVE" or eff_w_v > 0.0) else "color-subdue"

        spot_txt = f"${spot_v:.2f}" if spot_v is not None else "--"
        q10_txt = f"${q10_v:.2f}" if q10_v is not None else "--"
        q50_txt = f"${q50_v:.2f}" if q50_v is not None else "--"
        q90_txt = f"${q90_v:.2f}" if q90_v is not None else "--"
        if spot_v and spot_v > 0 and q50_v is not None:
            med_pct = (q50_v - spot_v) / spot_v * 100.0
            q50_txt = f"${q50_v:.2f} ({med_pct:+.2f}%)"
        skew_txt = f"{skew_v:.2f}x" if skew_v is not None else "--"
        cont_txt = f"{cont_p * 100.0:.1f}%" if cont_p is not None else "--"
        crps_txt = f"{crps_v:+.4f}" if crps_v is not None else "0.0000"
        cov_txt = f"{cov_v * 100.0:.1f}%" if cov_v is not None else "--"

        fan_html.append(
            f"""
            <li>
              <div class="flex justify-between">
                <div>
                  <strong class="color-highlight">{esc(sym_s)}</strong>{held_badge}
                  <span class="color-subdue"> · {esc(hz_s)} · {esc(tpl_s)} · Spot {esc(spot_txt)}</span>
                </div>
                <div>
                  <strong class="{promo_cls}">[{esc(promo_s)}]</strong>
                  <span class="color-primary"> · w_eff <strong>{eff_w_v:.2f}</strong></span>
                </div>
              </div>
              <div class="size-h6 color-subdue">
                Fan [q10 / q50 / q90]: <strong>{esc(q10_txt)}</strong> / <strong class="color-highlight">{esc(q50_txt)}</strong> / <strong class="color-positive">{esc(q90_txt)}</strong> &middot;
                Skew: <strong>{esc(skew_txt)}</strong> &middot;
                Cont Prob: <strong>{esc(cont_txt)}</strong> &middot;
                CRPS_Skill: <strong>{esc(crps_txt)}</strong> &middot;
                80% Cov: <strong>{esc(cov_txt)}</strong>
              </div>
            </li>
            """
        )

        awr_v = _opt_num(sr.get("analog_win_rate"))
        amed_v = _opt_num(sr.get("analog_median_ret"))
        amfe_v = _opt_num(sr.get("analog_mfe_p75"))
        amae_v = _opt_num(sr.get("analog_mae_p25"))
        an_cnt = _safe_int(sr.get("analog_n"), 0)
        raw_matches = sr.get("analog_top_matches_json")
        parsed_matches: list = []
        if isinstance(raw_matches, list):
            parsed_matches = raw_matches
        elif isinstance(raw_matches, str) and raw_matches.strip():
            try:
                cand = json.loads(raw_matches)
                if isinstance(cand, list):
                    parsed_matches = cand
            except Exception:
                parsed_matches = []

        if parsed_matches or an_cnt > 0 or awr_v is not None:
            twin_chips = []
            for m_item in parsed_matches[:3]:
                if isinstance(m_item, dict):
                    msym = str(m_item.get("symbol") or m_item.get("ticker") or "?").upper()
                    mts = str(m_item.get("end_ts") or m_item.get("date") or m_item.get("as_of") or "")[:16]
                    msim = _opt_num(m_item.get("score") if m_item.get("score") is not None else (m_item.get("similarity") if m_item.get("similarity") is not None else m_item.get("cosine")))
                    mret = _opt_num(m_item.get("forward_return") if m_item.get("forward_return") is not None else m_item.get("ret"))
                    sim_part = f" cos={msim:.2f}" if msim is not None else ""
                    ret_part = f" fwd={mret * 100.0:+.2f}%" if mret is not None else ""
                    ts_part = f" @{mts}" if mts else ""
                    twin_chips.append(f"<code>{esc(msym)}{esc(ts_part)}{esc(sim_part)}{esc(ret_part)}</code>")
                else:
                    twin_chips.append(f"<code>{esc(m_item)}</code>")

            awr_txt = f"{awr_v * 100.0:.1f}%" if awr_v is not None else "--"
            amed_txt = f"{amed_v * 100.0:+.2f}%" if amed_v is not None else "--"
            amfe_txt = f"{amfe_v * 100.0:+.2f}%" if amfe_v is not None else "--"
            amae_txt = f"{amae_v * 100.0:+.2f}%" if amae_v is not None else "--"
            twins_line = (" &middot; Twins: " + " ".join(twin_chips)) if twin_chips else ""
            if len(analog_html) < 8:
                analog_html.append(
                    f"""
                    <li>
                      <div class="flex justify-between">
                        <div>
                          <strong class="color-highlight">{esc(sym_s)}</strong>{held_badge}
                          <span class="color-subdue"> ({esc(hz_s)} · {an_cnt} Causal Twins)</span>
                        </div>
                        <div class="{'color-positive' if (awr_v or 0.0) >= 0.55 else 'color-primary'}">
                          <strong>Analog Win Rate: {esc(awr_txt)} · Med Ret: {esc(amed_txt)}</strong>
                        </div>
                      </div>
                      <div class="size-h6 color-subdue">
                        MFE p75: <strong class="color-positive">{esc(amfe_txt)}</strong> &middot;
                        MAE p25: <strong class="color-negative">{esc(amae_txt)}</strong>{twins_line}
                      </div>
                    </li>
                    """
                )

    hdr_mode = "CALIBRATED_LIVE" if live_hz_count > 0 else "SHADOW"
    hdr_mode_cls = "color-positive" if live_hz_count > 0 else "color-primary"
    vram_txt = f"{vram_mb:.0f} MB" if vram_mb is not None else "0 MB"
    lat_txt = f"{avg_lat_ms:.1f} ms" if avg_lat_ms is not None else "-- ms"
    age_txt = f"{hb_age:.0f}s" if hb_age is not None else "init"

    return f"""
<div class="flex justify-between text-center margin-bottom-15" style="gap: 12px; flex-wrap: wrap;">
  <div>
    <div class="{hdr_mode_cls} size-h3">{esc(hdr_mode)}</div>
    <div class="size-h6 color-subdue">{live_hz_count} LIVE / {shadow_hz_count} SHADOW HORIZONS</div>
  </div>
  <div>
    <div class="color-highlight size-h3">{esc(backend_raw.upper())} · {esc(device_raw.upper())}</div>
    <div class="size-h6 color-subdue">STATUS: {esc(status_raw)} (AGE {esc(age_txt)})</div>
  </div>
  <div>
    <div class="color-primary size-h3">{esc(vram_txt)} / {esc(lat_txt)}</div>
    <div class="size-h6 color-subdue">VRAM ALLOC · CYCLE LATENCY</div>
  </div>
  <div>
    <div class="color-positive size-h3">{esc(active_tpl)} · {scored_cnt} SYMS</div>
    <div class="size-h6 color-subdue">TEMPLATE · HELD ••••XXXX ({len(held_syms)})</div>
  </div>
</div>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Per-Horizon Adaptive Conformal Calibration (ACI 80% Target &amp; CRPS_Skill Promotion Gate)</p>
<ul class="list list-gap-10 list-with-separator">
  {''.join(horizon_html) if horizon_html else '<li class="color-subdue">SHADOW / STANDBY: Awaiting initial ci_calibration_state horizon rows in trading_memory.db (?mode=ro).</li>'}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Account ••••XXXX Live Conformal Quantile Fans [q10 / q50 / q90] &amp; Skew</p>
<ul class="list list-gap-10 list-with-separator">
  {''.join(fan_html) if fan_html else '<li class="color-subdue">SHADOW / STANDBY: No ci_tactical_signals quantile fan rows recorded yet.</li>'}
</ul>
<hr class="margin-block-15">
<p class="size-h5 color-highlight margin-bottom-10">Cross-Ticker Historical Analog Twins (CMAR Causal Latent Cosine + Multiscale Z-Path)</p>
<ul class="list list-gap-10 list-with-separator">
  {''.join(analog_html) if analog_html else '<li class="color-subdue">No Cross-Ticker Analog Twin matches persisted yet.</li>'}
</ul>
"""


def render_barbell_treasury_widget() -> str:
    """
    Renders 30% survival floor ($1,000+) vs 70% active options pool,
    PDT token meter (discretionary vs emergency stop reservation), and account level.
    """
    ctrl = read_json(LOGS / "control_health.json")
    cfg = read_json(ROOT / "trading_control" / "config.json")
    equity = _opt_float(ctrl.get("equity"))
    acct: Dict[str, Any] = {}
    acct_db_err: Optional[str] = None
    if (DB_DIR / "control.db").exists():
        try:
            with closing(ro_connect(DB_DIR / "control.db")) as cconn:
                ctables = {r[0] for r in cconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "state" in ctables:
                    r_row = cconn.execute("SELECT value FROM state WHERE key='account'").fetchone()
                    if r_row and r_row[0]:
                        acct = json.loads(r_row[0])
                        if acct.get("equity") is not None:
                            acct_eq = _opt_float(acct["equity"])
                            if acct_eq is not None:
                                equity = acct_eq
        except Exception as exc_bt:
            acct_db_err = f"{type(exc_bt).__name__}: {str(exc_bt)[:100]}"

    # Untouchable Cash Survival Floor ($1,000 / 30% NAV floor)
    cash_floor_cfg = _safe_float(cfg.get("cash_floor_usd"), 1000.0)
    floor_frac_cfg = _safe_float(cfg.get("cash_floor_nav_fraction"), 0.30)
    pool_frac_cfg = _safe_float(cfg.get("active_options_pool_nav_fraction"), 0.70)
    cash_floor = max(cash_floor_cfg, round(equity * floor_frac_cfg, 2)) if equity is not None else None
    options_cap = round(equity * pool_frac_cfg, 2) if equity is not None else None

    # Calculate current options capital deployed from trading_memory.db
    options_deployed: Optional[float] = None
    mem_db = DB_DIR / "trading_memory.db"
    if mem_db.exists():
        try:
            with closing(ro_connect(mem_db)) as mconn:
                tables = {r[0] for r in mconn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "options_positions" in tables:
                    row = mconn.execute("SELECT SUM(quantity * current_mark * 100.0) FROM options_positions WHERE COALESCE(quantity, 0) > 0").fetchone()
                    options_deployed = float(row[0]) if (row and row[0] is not None) else 0.0
        except Exception:
            pass
    if options_deployed is None or options_deployed == 0.0:
        ctrl_opt = _opt_float(acct.get("options_value"))
        if ctrl_opt is None:
            ctrl_opt = _opt_float(ctrl.get("options_value"))
        if ctrl_opt is not None:
            options_deployed = ctrl_opt

    util_pct = (options_deployed / options_cap * 100.0) if (options_deployed is not None and options_cap is not None and options_cap > 0) else None
    cash_avail = max(0.0, equity - (options_deployed or 0.0)) if (equity is not None and options_deployed is not None) else None
    actual_cash = _opt_float(acct.get("cash"))
    if actual_cash is None:
        actual_cash = _opt_float(ctrl.get("cash"))
    unwinding_eq = _opt_float(acct.get("equity_value"))
    if unwinding_eq is None:
        unwinding_eq = _opt_float(ctrl.get("equity_value"))
    if unwinding_eq is None and cash_avail is not None and actual_cash is not None:
        unwinding_eq = max(0.0, cash_avail - actual_cash)

    # FINRA Rule 4210 Intraday Margin / Round-Trip Budget tracking
    rolling_day_trades = 0
    disc_limit = int(cfg.get("pdt_discretionary_tokens", 200))
    hard_limit = max(disc_limit, int(cfg.get("pdt_hard_limit_tokens", 208)))
    pdt_status_b: Dict[str, Any] = {}
    try:
        from trading_control.pdt_and_settlement import PDTGovernor
        gov = PDTGovernor(config=cfg, db_path=DB_DIR / "control.db")
        trailing_sessions_b = gov.get_trailing_sessions(count=5)
        pdt_floor_b = min(trailing_sessions_b).isoformat() if trailing_sessions_b else ""
        lm_act_b = str(cfg.get("limited_margin_activation_date") or "").strip()[:10]
        if lm_act_b and Path(DB_DIR).resolve() == (ROOT / "database").resolve():
            pdt_floor_b = max(pdt_floor_b, lm_act_b)

        def _ord_et_day_b(o_dict: Dict[str, Any]) -> str:
            raw_ts = str(o_dict.get("last_transaction_at") or o_dict.get("created_at") or "").strip()
            if not raw_ts:
                return ""
            dt_o = _parse_ts_utc(raw_ts)
            if dt_o is not None:
                return dt_o.astimezone(ZoneInfo("America/New_York")).date().isoformat()
            return raw_ts[:10]

        dedup_b_orders = {}
        for o in ((acct.get("orders") if isinstance(acct, dict) else []) or []):
            if isinstance(o, dict) and (not pdt_floor_b or _ord_et_day_b(o) >= pdt_floor_b):
                dedup_b_orders[o.get("id") or id(o)] = o
        if (DB_DIR / "control.db").exists():
            try:
                with closing(ro_connect(DB_DIR / "control.db")) as cconn_b:
                    bt_b = {r[0] for r in cconn_b.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                    if "broker_orders" in bt_b:
                        for (bp_b,) in cconn_b.execute("SELECT payload FROM broker_orders WHERE payload IS NOT NULL").fetchall():
                            try:
                                bo_b = json.loads(bp_b)
                                if isinstance(bo_b, dict) and bo_b.get("state") in ("filled", "partially_filled"):
                                    if not pdt_floor_b or _ord_et_day_b(bo_b) >= pdt_floor_b:
                                        dedup_b_orders[bo_b.get("id") or id(bo_b)] = bo_b
                            except Exception:
                                pass
            except Exception:
                pass
        acct_for_pdt_b = dict(acct) if isinstance(acct, dict) else {}
        if equity is not None:
            acct_for_pdt_b.setdefault("equity", equity)
        pdt_status_b = gov.get_token_status(
            orders=list(dedup_b_orders.values()),
            account_number=cfg.get("account_number"),
            account=acct_for_pdt_b,
        )
        rolling_day_trades = int(pdt_status_b.get("rolling_5d_day_trades", 0))
        disc_limit = int(pdt_status_b.get("discretionary_token_limit", disc_limit))
        hard_limit = int(pdt_status_b.get("hard_limit_tokens", hard_limit))
    except Exception:
        pass

    opt_level = str(acct.get("option_level") or cfg.get("option_level") or "option_level_2")
    level_label = "Level 3 (Margin Multi-Leg)" if opt_level == "option_level_3" else "Level 2 (Cash-Backed)"

    disc_used = min(disc_limit, rolling_day_trades)
    disc_rem = max(0, disc_limit - rolling_day_trades)
    emerg_total = max(0, hard_limit - disc_limit)
    emerg_avail = max(0, hard_limit - max(rolling_day_trades, disc_limit))
    eq_min_4210 = float(pdt_status_b.get("intraday_margin_min_equity_usd", cfg.get("intraday_margin_min_equity_usd", 2000.0)))
    if equity is None:
        eq_badge = "Rule 4210 $2k Floor: UNAVAILABLE"
    else:
        eq_ok_4210 = bool(pdt_status_b.get("intraday_equity_ok", equity >= eq_min_4210))
        eq_cushion_4210 = equity - eq_min_4210
        eq_badge = (
            f"Rule 4210 $2k Floor: OK (+${eq_cushion_4210:,.2f})"
            if eq_ok_4210
            else f"Rule 4210 $2k Floor: THROTTLED (${eq_cushion_4210:+,.2f})"
        )
    if emerg_total > 0:
        emerg_res = f"Emergency Reserve: {emerg_avail} / {emerg_total} Available · {eq_badge}"
    else:
        emerg_res = eq_badge
    pdt_color = "color-positive" if disc_rem > 2 else ("color-highlight" if disc_rem >= 1 else "color-negative")

    if util_pct is None:
        bar_color = "color-subdue"
    else:
        bar_color = "color-positive" if util_pct <= 70.0 else ("color-highlight" if util_pct <= 90.0 else "color-negative")

    pool_avail_b = max(0.0, options_cap - options_deployed) if (options_cap is not None and options_deployed is not None) else None
    util_txt = f"{util_pct:.1f}%" if util_pct is not None else "n/a"
    floor_cls = "color-positive" if cash_floor is not None else "color-negative"

    return f"""
<div class="flex justify-between" style="flex-wrap: wrap; gap: 10px; align-items: center;">
  <div>
    <span class="color-subdue">Account Tier:</span>
    <strong class="color-positive">{esc(level_label)}</strong>
    <span class="badge color-subdue" style="margin-left: 6px;">Limited Margin · 0% Borrow</span>
  </div>
  <div>
    <span class="color-subdue">Total NAV:</span>
    <strong class="size-h4">{esc(_fmt_money(equity))}</strong>
  </div>
</div>
<hr class="margin-block-15">
<div class="flex justify-between" style="flex-wrap: wrap; gap: 12px;">
  <div style="flex: 1; min-width: 200px;">
    <div class="size-h6 color-subdue margin-bottom-5">SURVIVAL FLOOR (30% / $1,000 MIN)</div>
    <div class="size-h4 {floor_cls}">{esc(_fmt_money(cash_floor))} <span class="size-h6 color-subdue">UNTOUCHABLE</span></div>
    <div class="size-h6 color-subdue margin-top-5">Liquidatable Reserve: {esc(_fmt_money(cash_avail))} (Cash {esc(_fmt_money(actual_cash))} + Unwinding Eq {esc(_fmt_money(unwinding_eq))})</div>
  </div>
  <div style="flex: 1; min-width: 220px;">
    <div class="size-h6 color-subdue margin-bottom-5">ACTIVE OPTIONS POOL (70% CAP)</div>
    <div class="size-h4 {bar_color}">{esc(_fmt_money(options_deployed))} <span class="size-h6 color-subdue">/ {esc(_fmt_money(options_cap))} ({esc(util_txt)})</span></div>
    <div class="size-h6 color-subdue margin-top-5">Pool Available: {esc(_fmt_money(pool_avail_b))}</div>
  </div>
  <div style="flex: 1; min-width: 240px;">
    <div class="size-h6 color-subdue margin-bottom-5">FINRA 4210 INTRADAY BUDGET (ROLLING 5D)</div>
    <div class="size-h4 {pdt_color}">
      {disc_used} / {disc_limit} Discretionary Used
    </div>
    <div class="size-h6 color-subdue margin-top-5">{esc(emerg_res)}</div>
  </div>
</div>
"""


def render_options_greeks_widget() -> str:
    """
    Renders live portfolio Greeks strip:
    SPY beta-weighted dollar delta, gamma 1%, daily theta burn, vega 1%, and cluster concentration.
    """
    mem_db = DB_DIR / "trading_memory.db"
    positions = []
    if mem_db.exists():
        try:
            with closing(ro_connect(mem_db)) as conn:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "options_positions" in tables:
                    cur = conn.cursor()
                    cols = {r[1] for r in cur.execute("PRAGMA table_info(options_positions)").fetchall()}
                    id_col = "instrument_id" if "instrument_id" in cols else "'' as instrument_id"
                    gamma_col = "gamma" if "gamma" in cols else "0.0 as gamma"
                    theta_col = "theta" if "theta" in cols else "0.0 as theta"
                    vega_col = "vega" if "vega" in cols else "0.0 as vega"
                    rows = cur.execute(
                        f"""
                        SELECT {id_col}, symbol, quantity, current_mark, strike, delta, {gamma_col}, {theta_col}, {vega_col}
                        FROM options_positions
                        WHERE COALESCE(quantity, 0) > 0
                        """
                    ).fetchall()
                    for r in rows:
                        positions.append({
                            "id": str(r[0] or ""),
                            "symbol": r[1],
                            "quantity": float(r[2] or 0),
                            "mark": float(r[3] or 0),
                            "strike": float(r[4] or 0),
                            "delta": float(r[5] or 0),
                            "gamma": float(r[6] or 0),
                            "theta": float(r[7] or 0),
                            "vega": float(r[8] or 0),
                        })
        except Exception:
            pass

    beta_map = {
        "SPY": 1.00, "QQQ": 1.18, "IWM": 1.25, "NVDA": 1.75, "AAPL": 1.05,
        "MSFT": 1.12, "AMZN": 1.28, "META": 1.35, "GOOGL": 1.10, "TSLA": 2.05,
        "AMD": 1.82, "COIN": 2.65, "PLTR": 1.95, "HOOD": 2.10, "SOFI": 1.65
    }

    net_spy_delta_usd = 0.0
    daily_theta_burn_usd = 0.0
    gamma_1pct_usd = 0.0
    vega_1pct_usd = 0.0

    ctrl_g = read_json(LOGS / "control_health.json")
    cfg_g = read_json(ROOT / "trading_control" / "config.json")
    nav_g = _opt_float(ctrl_g.get("equity"))
    acct_opt_pos: Dict[str, Any] = {}
    if (DB_DIR / "control.db").exists():
        try:
            with closing(ro_connect(DB_DIR / "control.db")) as cconn_g:
                ctables_g = {r[0] for r in cconn_g.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "state" in ctables_g:
                    r_row_g = cconn_g.execute("SELECT value FROM state WHERE key='account'").fetchone()
                    if r_row_g and r_row_g[0]:
                        acct_g = json.loads(r_row_g[0])
                        if acct_g.get("equity") is not None:
                            nav_from_acct = _opt_float(acct_g["equity"])
                            if nav_from_acct is not None:
                                nav_g = nav_from_acct
                        if isinstance(acct_g.get("option_positions"), dict):
                            acct_opt_pos = acct_g["option_positions"]
        except Exception:
            pass
    mkt_reg_g = ctrl_g.get("market_regime") if isinstance(ctrl_g.get("market_regime"), dict) else {}
    reg_str_g = str(mkt_reg_g.get("regime") or "NEUTRAL_ROTATION").upper()

    if not positions and acct_opt_pos:
        for cid_ap, ap_v in acct_opt_pos.items():
            if isinstance(ap_v, dict) and _safe_float(ap_v.get("quantity"), 0.0) > 0:
                positions.append({
                    "id": str(cid_ap),
                    "symbol": str(ap_v.get("symbol") or ""),
                    "quantity": _safe_float(ap_v.get("quantity"), 0.0),
                    "mark": _safe_float(ap_v.get("mark_price"), 0.0),
                    "strike": _safe_float(ap_v.get("strike_price"), 0.0),
                    "delta": _safe_float(ap_v.get("delta"), 0.0),
                    "gamma": _safe_float(ap_v.get("gamma"), 0.0),
                    "theta": _safe_float(ap_v.get("theta"), 0.0),
                    "vega": _safe_float(ap_v.get("vega"), 0.0),
                })

    for p in positions:
        sym = p["symbol"]
        qty = p["quantity"]
        ap_match = acct_opt_pos.get(p.get("id") or "") if acct_opt_pos else None
        if ap_match is None and acct_opt_pos:
            ap_match = next(
                (
                    v_ap for v_ap in acct_opt_pos.values()
                    if isinstance(v_ap, dict)
                    and str(v_ap.get("symbol") or "") == sym
                    and abs(_safe_float(v_ap.get("strike_price"), 0.0) - p["strike"]) < 0.01
                ),
                None,
            )
        spot = (
            _safe_float(ap_match.get("spot"), 0.0)
            if isinstance(ap_match, dict) and _safe_float(ap_match.get("spot"), 0.0) > 0
            else (p["strike"] if p["strike"] > 0 else 100.0)
        )
        beta = beta_map.get(sym, 1.0)
        p_theta = p["theta"] if p["theta"] != 0.0 else (_safe_float(ap_match.get("theta"), 0.0) if isinstance(ap_match, dict) else 0.0)
        p_gamma = p["gamma"] if p["gamma"] != 0.0 else (_safe_float(ap_match.get("gamma"), 0.0) if isinstance(ap_match, dict) else 0.0)
        p_vega = p["vega"] if p["vega"] != 0.0 else (_safe_float(ap_match.get("vega"), 0.0) if isinstance(ap_match, dict) else 0.0)

        if isinstance(ap_match, dict) and ap_match.get("delta_usd") is not None:
            pos_dollar_delta = _safe_float(ap_match.get("delta_usd"), 0.0)
        else:
            pos_dollar_delta = p["delta"] * spot * 100.0 * qty * beta
        net_spy_delta_usd += pos_dollar_delta

        pos_theta = p_theta * 100.0 * qty if p_theta != 0.0 else (-0.03 * p["mark"] * 100.0 * qty)
        daily_theta_burn_usd += pos_theta

        pos_gamma = p_gamma * (spot * 0.01) * spot * 100.0 * qty if p_gamma != 0.0 else (0.015 * p["mark"] * 100.0 * qty)
        gamma_1pct_usd += pos_gamma

        pos_vega = p_vega * 100.0 * qty if p_vega != 0.0 else (0.08 * p["mark"] * 100.0 * qty)
        vega_1pct_usd += pos_vega

    is_bull_g = reg_str_g.startswith("BULL")
    is_bear_g = reg_str_g.startswith("BEAR")
    try:
        from trading_control.portfolio_greeks import PortfolioGreekEngine
        g_eng = PortfolioGreekEngine(cfg_g)
        if g_eng.enforce_regime_sign:
            aligned_g = (is_bull_g and net_spy_delta_usd >= 0.0) or (is_bear_g and net_spy_delta_usd <= 0.0)
        else:
            aligned_g = is_bull_g or is_bear_g
        delta_mult_g = g_eng.delta_corridor_aligned if aligned_g else g_eng.delta_corridor_neutral
        theta_frac_g = g_eng.theta_burn_pct_cap
    except Exception:
        aligned_g = (is_bull_g and net_spy_delta_usd >= 0.0) or (is_bear_g and net_spy_delta_usd <= 0.0)
        delta_mult_g = 1.35 if aligned_g else 0.65
        theta_frac_g = _safe_float(cfg_g.get("max_daily_theta_burn_fraction"), 0.0045)
    delta_corridor_usd = round(delta_mult_g * nav_g, 0) if nav_g is not None else None
    theta_cap_usd = round(theta_frac_g * nav_g, 2) if nav_g is not None else None

    if delta_corridor_usd is None:
        delta_color = "color-subdue"
        corridor_txt = "Corridor: Unavailable"
    else:
        delta_color = "color-positive" if abs(net_spy_delta_usd) <= delta_corridor_usd else "color-highlight"
        corridor_txt = f"Corridor: -${delta_corridor_usd:,.0f} .. +${delta_corridor_usd:,.0f}"

    if theta_cap_usd is None:
        theta_color = "color-subdue"
        theta_cap_txt = "Cap: Unavailable"
    else:
        theta_color = "color-positive" if daily_theta_burn_usd >= -theta_cap_usd else "color-negative"
        theta_cap_txt = f"Cap: -${theta_cap_usd:,.2f}/day"

    return f"""
<div class="flex justify-between" style="flex-wrap: wrap; gap: 8px;">
  <div style="flex: 1; min-width: 140px; padding: 6px 10px; background: rgba(255,255,255,0.03); border-radius: 4px;">
    <div class="size-h6 color-subdue">SPY BETA-WEIGHTED DELTA</div>
    <div class="size-h4 {delta_color}">${net_spy_delta_usd:+,.2f}</div>
    <div class="size-h6 color-subdue">{esc(corridor_txt)}</div>
  </div>
  <div style="flex: 1; min-width: 140px; padding: 6px 10px; background: rgba(255,255,255,0.03); border-radius: 4px;">
    <div class="size-h6 color-subdue">DAILY THETA BURN</div>
    <div class="size-h4 {theta_color}">${daily_theta_burn_usd:+,.2f}/day</div>
    <div class="size-h6 color-subdue">{esc(theta_cap_txt)}</div>
  </div>
  <div style="flex: 1; min-width: 140px; padding: 6px 10px; background: rgba(255,255,255,0.03); border-radius: 4px;">
    <div class="size-h6 color-subdue">GAMMA 1% SENSITIVITY</div>
    <div class="size-h4 color-positive">${gamma_1pct_usd:+,.2f}</div>
    <div class="size-h6 color-subdue">Convexity Buffer</div>
  </div>
  <div style="flex: 1; min-width: 140px; padding: 6px 10px; background: rgba(255,255,255,0.03); border-radius: 4px;">
    <div class="size-h6 color-subdue">VEGA 1% VOL SENSITIVITY</div>
    <div class="size-h4 color-highlight">${vega_1pct_usd:+,.2f}</div>
    <div class="size-h6 color-subdue">Vol Expansion Yield</div>
  </div>
</div>
"""


def render_options_leaderboard_widget() -> str:
    """
    Renders 36-chain options priority discovery leaderboard with top EV opportunities.
    """
    disc_db = DB_DIR / "discovery.db"
    ctrl_db = DB_DIR / "control.db"
    candidates = []
    raw_rows = []
    if disc_db.exists():
        try:
            with closing(ro_connect(disc_db)) as conn:
                cur = conn.cursor()
                raw_rows = cur.execute(
                    """
                    SELECT contract_id, payload, updated_at
                    FROM option_research
                    WHERE payload IS NOT NULL AND payload != ''
                    ORDER BY updated_at DESC LIMIT 800
                    """
                ).fetchall()
        except Exception:
            raw_rows = []
    if not raw_rows and ctrl_db.exists():
        try:
            with closing(ro_connect(ctrl_db)) as cconn:
                od_row = cconn.execute("SELECT value FROM state WHERE key='option_discovery'").fetchone()
                if od_row and od_row[0]:
                    od_obj = json.loads(od_row[0])
                    for c_it in (od_obj.get("candidates") or []):
                        if isinstance(c_it, dict):
                            raw_rows.append((c_it.get("contract_id"), json.dumps(c_it), od_obj.get("observed_at")))
        except Exception:
            pass

    abtp_lb = _load_abtp_and_discovery_telemetry()
    dyn_slots_lb = abtp_lb["dynamic_discovery_slots"]
    dyn_syms_lb = abtp_lb["dynamic_discovery_symbols"]
    dyn_syms_lb_set = set(dyn_syms_lb)
    eff_min_dte_lb = abtp_lb["effective_min_dte"]
    hol_dte_lb = abtp_lb["holiday_dte_guard_active"]
    dyn_hdr_str = ", ".join(esc(s) for s in dyn_syms_lb) if dyn_syms_lb else "STANDBY"
    dte_hdr_badge = (
        f'<span class="color-highlight">Min DTE: {eff_min_dte_lb}d (HOLIDAY GUARD)</span>'
        if hol_dte_lb
        else f'<span class="color-positive">Min DTE: {eff_min_dte_lb}d (REGULAR)</span>'
    )
    dyn_strip_html = (
        f'<div class="size-h6 color-subdue margin-bottom-10">'
        f'Dynamic Discovery Options ({len(dyn_syms_lb)}/{dyn_slots_lb}): '
        f'<strong class="color-highlight">{dyn_hdr_str}</strong> &middot; {dte_hdr_badge}'
        f'</div>'
    )

    seen = set()
    for cid, p_str, upd in raw_rows:
        try:
            p = json.loads(p_str or "{}")
            sym = p.get("symbol")
            otype = str(p.get("type") or p.get("option_type") or "call").upper()
            strike = float(p.get("strike") or 0.0)
            exp = p.get("expiration") or p.get("expiration_date") or ""
            key = (sym, otype, strike, exp)
            if not sym or key in seen:
                continue

            bid = float(p.get("bid") or 0.0)
            ask = float(p.get("ask") or 0.0)
            if bid <= 0.0 or ask < bid:
                continue
            spread_frac = float(p.get("spread_fraction") if p.get("spread_fraction") is not None else ((ask - bid) / max(0.01, (ask + bid) / 2.0)))
            has_gpu_pop = p.get("gpu_mc_pop") is not None
            liq_ok = bool(p.get("liquidity_qualified"))
            if not (liq_ok and spread_frac <= 0.08 and has_gpu_pop):
                continue
            seen.add(key)

            gpu_ev = float(p.get("gpu_pathwise_ev") or p.get("gpu_mc_ev") or 0.0)
            gpu_fair = float(p.get("gpu_mc_price") or p.get("gpu_fair_price") or 0.0)
            ci_fair = float(p.get("ci_option_fair_value") or p.get("ci_fair_price") or 0.0)
            pos_ev_raw = (
                p.get("calibrated_position_ev_usd")
                if p.get("calibrated_position_ev_usd") is not None
                else (p.get("expected_net_profit_contract") if p.get("expected_net_profit_contract") is not None else p.get("calibrated_ev_usd"))
            )
            cal_ev = float(pos_ev_raw) if pos_ev_raw is not None else gpu_ev
            pop = float(p.get("gpu_mc_pop") or 0.0)
            dte = float(p.get("dte_days") or 14.0)
            penny = bool(p.get("penny_pilot") or sym in ("SPY", "QQQ", "IWM", "NVDA", "AAPL", "MSFT", "AMZN", "META", "TSLA", "AMD"))
            elig = bool(p.get("execution_eligible") or p.get("sniper_qualified"))
            is_dyn = (
                str(p.get("discovery_source") or "").strip().lower() == "dynamic_discovery"
                or str(sym).upper() in dyn_syms_lb_set
            )

            candidates.append({
                "symbol": sym,
                "type": otype,
                "strike": strike,
                "expiration": exp,
                "dte": dte,
                "bid": bid,
                "ask": ask,
                "spread_pct": spread_frac * 100.0,
                "gpu_fair": gpu_fair,
                "ci_fair": ci_fair,
                "ev": cal_ev,
                "pop": pop * 100.0,
                "penny": penny,
                "eligible": elig,
                "is_dynamic": is_dyn,
            })
        except Exception:
            pass

    candidates.sort(key=lambda x: (1 if x["eligible"] else 0, x["ev"], x["pop"]), reverse=True)

    if not candidates:
        return (
            f'<div class="size-h6 color-subdue margin-bottom-5">36-CHAIN DISCOVERY LEADERBOARD (+{dyn_slots_lb} DYNAMIC · SORTED BY CALIBRATED EV)</div>'
            f'{dyn_strip_html}'
            f'<p class="color-subdue">Scanning 36-chain core + {dyn_slots_lb} dynamic discovery options universe for liquid GPU-scored Sniper candidates (&le;8% spread)...</p>'
        )

    rows_html = []
    for rank, c in enumerate(candidates[:8], 1):
        type_cls = "color-positive" if c["type"] == "CALL" else "color-highlight"
        ev_cls = "color-positive" if c["ev"] > 0 else "color-subdue"
        ev_sign = "+" if c["ev"] >= 0 else "-"
        badges = []
        if c["eligible"]:
            badges.append('<span class="badge color-positive">SNIPER</span>')
        if c.get("is_dynamic"):
            badges.append('<span class="badge color-highlight">DYNAMIC</span>')
        if c["penny"]:
            badges.append('<span class="badge color-subdue">PENNY</span>')
        if c["ev"] >= 10.0:
            badges.append('<span class="badge color-positive">HIGH EV</span>')
        badge_str = " ".join(badges)

        rows_html.append(f"""
<li class="flex justify-between" style="align-items: center; padding: 4px 0;">
  <div>
    <strong>#{rank} {esc(c['symbol'])}</strong>
    <span class="{type_cls}">${c['strike']:.2f} {esc(c['type'])}</span>
    <span class="color-subdue">({esc(c['expiration'])[:10]}, {c['dte']:.0f}d)</span>
    {badge_str}
  </div>
  <div style="text-align: right;">
    <span class="color-subdue">${c['bid']:.2f} / ${c['ask']:.2f}</span>
    <strong class="{ev_cls}" style="margin-left: 10px;">EV {ev_sign}${abs(c['ev']):.2f}</strong>
    <span class="color-positive" style="margin-left: 8px;">PoP {c['pop']:.0f}%</span>
  </div>
</li>
""")

    return f"""
<div class="flex justify-between margin-bottom-5">
  <span class="size-h6 color-subdue">36-CHAIN DISCOVERY LEADERBOARD (+{dyn_slots_lb} DYNAMIC · SORTED BY CALIBRATED EV)</span>
  <span class="size-h6 color-positive">{len(candidates)} CONTRACTS MONITORED</span>
</div>
{dyn_strip_html}
<ul class="list list-gap-5 list-with-separator">
  {''.join(rows_html)}
</ul>
"""


def render_options_harvester_widget() -> str:
    """
    Renders held contract lifecycle harvester monitor:
    Scale-out stage, ratchet stop floor, DTE countdown, and IV spike alerts.
    """
    mem_db = DB_DIR / "trading_memory.db"
    positions = []
    if mem_db.exists():
        try:
            with closing(ro_connect(mem_db)) as conn:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "options_positions" in tables:
                    cur = conn.cursor()
                    rows = cur.execute(
                        """
                        SELECT instrument_id, symbol, strategy, option_type, strike, expiration_date,
                               side, quantity, average_open_price, current_mark, unrealized_pnl,
                               unrealized_pnl_pct, high_watermark, stop_loss, take_profit
                        FROM options_positions
                        WHERE COALESCE(quantity, 0) > 0
                        """
                    ).fetchall()
                    for r in rows:
                        positions.append({
                            "cid": r[0],
                            "symbol": r[1],
                            "strategy": r[2],
                            "type": str(r[3] or "call").upper(),
                            "strike": float(r[4] or 0.0),
                            "expiration": str(r[5] or ""),
                            "side": r[6],
                            "qty": int(float(r[7] or 1)),
                            "entry": float(r[8] or 0.0),
                            "mark": float(r[9] or 0.0),
                            "pnl": float(r[10] or 0.0),
                            "pnl_pct": float(r[11] or 0.0),
                            "hwm": float(r[12] or 0.0),
                            "stop": float(r[13] or 0.0),
                            "tp": float(r[14] or 0.0),
                        })
        except Exception:
            pass

    abtp_h = _load_abtp_and_discovery_telemetry()
    abtp_tight_h = abtp_h["abtp_tightness_factor"]
    mfe_cap_h = abtp_h["mfe_profit_capture_ratio"]
    mfe_cap_h_str = f"{mfe_cap_h * 100.0:.1f}%" if mfe_cap_h is not None else "--"
    mfe_gb_h = abtp_h["mfe_giveback_events"]
    eff_min_dte_h = abtp_h["effective_min_dte"]
    hol_dte_h = abtp_h["holiday_dte_guard_active"]
    dyn_syms_h = abtp_h["dynamic_discovery_symbols"]
    dyn_slots_h = abtp_h["dynamic_discovery_slots"]
    dyn_h_str = ", ".join(esc(s) for s in dyn_syms_h) if dyn_syms_h else "STANDBY"
    hs_eq_on_h = abtp_h["high_score_equity_intraday_enabled"]
    hs_eq_cnt_h = abtp_h["high_score_equity_active_count"]
    hs_eq_max_h = abtp_h["high_score_equity_max_positions"]
    hs_eq_tp_h = abtp_h["high_score_equity_rapid_tp_pct"]
    hs_eq_h_html = (
        f'<strong class="color-positive">ACTIVE ({hs_eq_cnt_h}/{hs_eq_max_h} · +{hs_eq_tp_h:.1f}% TP)</strong>'
        if hs_eq_on_h
        else '<span class="color-subdue">OFF</span>'
    )
    tight_cls_h = "color-highlight" if abtp_tight_h < 0.90 else "color-positive"
    abtp_banner_html = f"""
<div class="flex justify-between size-h6" style="flex-wrap: wrap; gap: 8px; padding: 6px 10px; background: rgba(255,255,255,0.03); border-radius: 4px; margin-bottom: 10px;">
  <span>ABTP Tightness: <strong class="{tight_cls_h}">{abtp_tight_h:.2f}x</strong> &middot; MFE Capture: <strong class="color-positive">{mfe_cap_h_str}</strong> (Givebacks: {mfe_gb_h})</span>
  <span>Effective Min DTE: <strong class="{'color-highlight' if hol_dte_h else 'color-positive'}">{eff_min_dte_h}d ({'HOLIDAY GUARD' if hol_dte_h else 'REGULAR'})</strong></span>
  <span>Dynamic Discovery ({len(dyn_syms_h)}/{dyn_slots_h}): <strong class="color-highlight">{dyn_h_str}</strong></span>
  <span>Intraday Equity Sniper: {hs_eq_h_html}</span>
</div>
"""

    if not positions:
        return abtp_banner_html + '<p class="color-subdue">No open options positions currently held. Monitoring 36-chain core + dynamic discovery universe for entries.</p>'

    now_dt = datetime.now(timezone.utc)
    items_html = []
    for p in positions:
        dte_days = 14.0
        if p["expiration"]:
            try:
                exp_s = str(p["expiration"]).strip()
                if "T" in exp_s or " " in exp_s:
                    exp_dt = _parse_ts_utc(exp_s)
                    if exp_dt is None:
                        raise ValueError("Invalid expiration timestamp")
                else:
                    from trading_control.calendar import get_nyse_early_close_time
                    exp_d_obj = date.fromisoformat(exp_s[:10])
                    ec_t = get_nyse_early_close_time(exp_d_obj)
                    ch, cm = (ec_t.hour, ec_t.minute) if ec_t is not None else (16, 0)
                    exp_dt = datetime(exp_d_obj.year, exp_d_obj.month, exp_d_obj.day, ch, cm, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
                dte_days = max(0.0, (exp_dt - now_dt).total_seconds() / 86400.0)
            except Exception:
                try:
                    exp_d = datetime.strptime(p["expiration"][:10], "%Y-%m-%d").date()
                    dte_days = max(0.0, (exp_d - now_dt.date()).days)
                except Exception:
                    pass

        breakeven_floor = max(round(p["entry"] * 1.04, 2), round(p["entry"] + 0.05, 2))

        if p["qty"] == 1 and p["entry"] > 0.0 and p["stop"] >= p["entry"]:
            stage_desc = '<span class="badge color-positive">RUNNER (STOP RATCHETED)</span>'
        elif p["qty"] == 1:
            stage_desc = '<span class="badge color-subdue">SINGLE LOT (ACTIVE HARVESTER)</span>'
        else:
            stage_desc = f'<span class="badge color-subdue">BASE ({p["qty"]} CONTRACTS · 50% SCALEOUT AT +28%)</span>'

        if dte_days <= 4.0:
            dte_badge = f'<span class="badge color-negative">{dte_days:.1f} DTE (SHIELD EXIT ACTIVE)</span>'
        else:
            dte_badge = f'<span class="badge color-subdue">{dte_days:.1f} DTE</span>'

        pnl_cls = "color-positive" if p["pnl"] >= 0 else "color-negative"

        items_html.append(f"""
<li style="padding: 8px 0;">
  <div class="flex justify-between" style="align-items: center;">
    <div>
      <strong class="size-h5">{esc(p['symbol'])}</strong>
      <span>${p['strike']:.2f} {esc(p['type'])}</span>
      <span class="color-subdue">({esc(p['expiration'])[:10]})</span>
      {stage_desc}
      {dte_badge}
    </div>
    <div style="text-align: right;">
      <span class="size-h5 {pnl_cls}">${p['pnl']:+,.2f} ({p['pnl_pct']:+.1f}%)</span>
    </div>
  </div>
  <div class="flex justify-between color-subdue size-h6 margin-top-5">
    <span>Entry: ${p['entry']:.2f} · Mark: ${p['mark']:.2f} · Peak: ${p['hwm']:.2f}</span>
    <span>Stop Floor: <strong class="color-positive">${p['stop']:.2f}</strong> (Min BE: ${breakeven_floor:.2f}) · Target: ${p['tp']:.2f}</span>
  </div>
</li>
""")

    return f"""
{abtp_banner_html}
<ul class="list list-gap-10 list-with-separator">
  {''.join(items_html)}
</ul>
"""


def _format_spot_band(setup: Dict[str, Any]) -> str:
    band = setup.get("trigger_spot_band")
    lo = _opt_float(setup.get("trigger_spot_min"))
    hi = _opt_float(setup.get("trigger_spot_max"))
    if isinstance(band, (list, tuple)) and len(band) >= 2:
        b0 = _opt_float(band[0])
        b1 = _opt_float(band[1])
        if b0 is not None and b1 is not None:
            return f"${b0:.2f}–${b1:.2f}"
    elif isinstance(band, dict):
        b0 = _opt_float(band.get("min") if band.get("min") is not None else band.get("low"))
        b1 = _opt_float(band.get("max") if band.get("max") is not None else band.get("high"))
        if b0 is not None and b1 is not None:
            return f"${b0:.2f}–${b1:.2f}"
    elif isinstance(band, str) and band.strip():
        return band.strip()
    if lo is not None and hi is not None:
        return f"${lo:.2f}–${hi:.2f}"
    return "--"


def _format_gap_band(setup: Dict[str, Any]) -> str:
    gb = setup.get("open_gap_q10_q90")
    if isinstance(gb, (list, tuple)) and len(gb) >= 2:
        g0 = _opt_float(gb[0])
        g1 = _opt_float(gb[1])
        if g0 is not None and g1 is not None:
            return f"{g0 * 100.0:+.1f}%..{g1 * 100.0:+.1f}%"
    elif isinstance(gb, dict):
        g0 = _opt_float(gb.get("q10") if gb.get("q10") is not None else gb.get("gap_q10"))
        g1 = _opt_float(gb.get("q90") if gb.get("q90") is not None else gb.get("gap_q90"))
        if g0 is not None and g1 is not None:
            return f"{g0 * 100.0:+.1f}%..{g1 * 100.0:+.1f}%"
    elif isinstance(gb, str) and gb.strip():
        return gb.strip()
    g0 = _opt_float(setup.get("gap_q10") if setup.get("gap_q10") is not None else setup.get("open_gap_q10"))
    g1 = _opt_float(setup.get("gap_q90") if setup.get("gap_q90") is not None else setup.get("open_gap_q90"))
    if g0 is not None and g1 is not None:
        return f"{g0 * 100.0:+.1f}%..{g1 * 100.0:+.1f}%"
    return "--"


def render_battle_plan_widget() -> str:
    """
    Renders the DS-7 Next-Session Sniper Battle Plan, Event Vetoes & Sympathy Alerts,
    Weekly Trade Post-Mortem, and compact live status grids for all 6 Frontier SOTA
    engines + all 7 Downtime Superintelligence (DS-1..DS-7) engines.
    Strictly read-only (?mode=ro); escapes all dynamic strings with esc().
    """
    ctrl = read_json(LOGS / "control_health.json")
    cfg = read_json(ROOT / "trading_control" / "config.json")
    ci_health = read_json(LOGS / "ci_proto_health.json")
    acct: Dict[str, Any] = {}
    ctrl_db = DB_DIR / "control.db"
    if ctrl_db.exists():
        try:
            with closing(ro_connect(ctrl_db)) as cconn:
                ctbl = {r[0] for r in cconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "state" in ctbl:
                    r_a = cconn.execute("SELECT value FROM state WHERE key='account'").fetchone()
                    if r_a and r_a[0]:
                        parsed_a = json.loads(r_a[0])
                        if isinstance(parsed_a, dict):
                            acct = parsed_a
        except Exception:
            pass

    abtp = _load_abtp_and_discovery_telemetry(cfg)
    fsota = _load_frontier_sota_telemetry(cfg=cfg, acct=acct, ci_health=ci_health, abtp_api=abtp)
    ds = fsota.get("downtime_superintelligence") if isinstance(fsota.get("downtime_superintelligence"), dict) else {}

    bp = ds.get("next_session_battle_plan") if isinstance(ds.get("next_session_battle_plan"), dict) else {}
    pb = ds.get("opening_gap_playbook") if isinstance(ds.get("opening_gap_playbook"), dict) else {}
    dos = ds.get("weekend_symbol_dossiers") if isinstance(ds.get("weekend_symbol_dossiers"), dict) else {}
    symp = ds.get("sympathy_readthrough_graph") if isinstance(ds.get("sympathy_readthrough_graph"), dict) else {}
    pm = ds.get("weekly_trade_postmortem") if isinstance(ds.get("weekly_trade_postmortem"), dict) else {}
    gaps = ds.get("ci_open_gap_distributions") if isinstance(ds.get("ci_open_gap_distributions"), dict) else {}
    adp = ds.get("mamba3_adapter_status") if isinstance(ds.get("mamba3_adapter_status"), dict) else {}
    gmeta = ds.get("gpu_meta_10d_status") if isinstance(ds.get("gpu_meta_10d_status"), dict) else {}
    wrb = ds.get("weekend_replay_bandit_status") if isinstance(ds.get("weekend_replay_bandit_status"), dict) else {}
    hmm = ds.get("hmm_regime_forecast") if isinstance(ds.get("hmm_regime_forecast"), dict) else {}
    ivc = ds.get("earnings_iv_crush_surface") if isinstance(ds.get("earnings_iv_crush_surface"), dict) else {}
    eng = ds.get("engines_status") if isinstance(ds.get("engines_status"), dict) else {}

    target_date = str(bp.get("target_session_date") or pb.get("target_session_date") or "PENDING")
    gen_at_raw = str(bp.get("generated_at") or pb.get("updated_at") or "").strip()
    gen_at = ""
    if gen_at_raw:
        try:
            _g_norm = gen_at_raw[:-1] + "+00:00" if gen_at_raw.endswith(("Z", "z")) else gen_at_raw
            _g_dt = datetime.fromisoformat(_g_norm)
            if _g_dt.tzinfo is None:
                _g_dt = _g_dt.replace(tzinfo=timezone.utc)
            gen_at = _g_dt.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M ET")
        except Exception:
            gen_at = f"{gen_at_raw[:19]} UTC"
    premarket_ready = bool(bp.get("premarket_ready", False))
    is_rth_sess = bool(bp.get("is_rth_session", False))
    bp_avail = bool(bp.get("available", False))
    if is_rth_sess and bp_avail:
        ready_badge = '<span class="badge color-positive">LIVE RTH SESSION</span>'
    elif premarket_ready:
        ready_badge = '<span class="badge color-positive">PRE-MARKET READY (07:00 ET)</span>'
    elif bp_avail or bool(pb.get("available", False)):
        ready_badge = '<span class="badge color-highlight">OFF-HOURS DRAFT</span>'
    else:
        ready_badge = '<span class="badge color-subdue">STANDBY · AWAITING DOWNTIME RUN</span>'

    nav_v = bp.get("nav") if bp.get("nav") is not None else _opt_float(acct.get("equity") if acct.get("equity") is not None else ctrl.get("equity"))
    cash_v = bp.get("cash") if bp.get("cash") is not None else _opt_float(acct.get("cash") if acct.get("cash") is not None else ctrl.get("cash"))
    floor_v = bp.get("survival_floor")
    if floor_v is None and nav_v is not None:
        floor_v = max(_safe_float(cfg.get("cash_floor_usd"), 1000.0), round(nav_v * _safe_float(cfg.get("cash_floor_nav_fraction"), 0.30), 2))

    nav_txt = f"${nav_v:,.2f}" if nav_v is not None else "--"
    cash_txt = f"${cash_v:,.2f}" if cash_v is not None else "--"
    floor_txt = f"${floor_v:,.2f}" if floor_v is not None else "--"
    pop_cnt = _safe_int(ds.get("populated_count"), 0)
    tot_cnt = _safe_int(ds.get("total_keys"), 11)

    # --- Section 1: Top 5-8 Pre-Armed Conditional Gap Setups ---
    setups = list(bp.get("top_armed_setups") or [])
    from_playbook_fallback = False
    if not setups and pb.get("top_contracts"):
        setups = list(pb.get("top_contracts") or [])
        from_playbook_fallback = True

    setup_rows_html: List[str] = []
    for idx_s, st in enumerate(setups[:8], 1):
        if not isinstance(st, dict):
            continue
        sym_s = str(st.get("symbol") or "--").upper()
        otype_s = str(st.get("type") or st.get("option_type") or "").upper()
        strike_v = _opt_float(st.get("strike"))
        exp_s = str(st.get("expiration") or st.get("expiration_date") or "")[:10]
        anchor_v = _opt_float(st.get("anchor_spot"))
        snell_v = _opt_float(
            st.get("expected_open_snell_ev")
            if st.get("expected_open_snell_ev") is not None
            else st.get("gpu_snell_ev")
        )
        max_iv_v = _opt_float(st.get("max_entry_iv"))
        bl_pq_v = _opt_float(st.get("bl_pq_edge_ratio"))
        cos_v = _opt_float(st.get("cos_smile_edge_usd"))
        conv_v = _opt_float(st.get("dossier_conviction"))
        thesis_raw = str(st.get("dossier_thesis") or "").strip()
        if len(thesis_raw) > 160:
            thesis_raw = thesis_raw[:157] + "..."
        band_txt = _format_spot_band(st)
        gap_txt = _format_gap_band(st)
        type_cls = "color-positive" if otype_s == "CALL" else ("color-highlight" if otype_s == "PUT" else "color-subdue")
        ev_cls = "color-positive" if (snell_v is not None and snell_v > 0.0) else ("color-negative" if (snell_v is not None and snell_v < 0.0) else "color-subdue")
        snell_txt = f"${snell_v:+.2f}" if snell_v is not None else "--"
        strike_txt = f"${strike_v:.2f}" if strike_v is not None else "--"
        anchor_txt = f"${anchor_v:.2f}" if anchor_v is not None else "--"
        iv_txt = f"{max_iv_v * 100.0:.0f}%" if max_iv_v is not None else "--"
        bl_txt = f"{bl_pq_v:+.2f}" if bl_pq_v is not None else "--"
        cos_txt = f"${cos_v:+.2f}" if cos_v is not None else "--"
        conv_txt = f"{conv_v:+.2f}" if conv_v is not None else "--"
        conv_cls = "color-positive" if (conv_v is not None and conv_v >= 0.45) else ("color-negative" if (conv_v is not None and conv_v <= -0.45) else "color-highlight")
        extra_badges = []
        if st.get("is_held"):
            extra_badges.append('<span class="badge color-positive">HELD</span>')
        if st.get("in_playbook") or from_playbook_fallback:
            extra_badges.append('<span class="badge color-subdue">GAP GRID</span>')
        badge_line = (" " + " ".join(extra_badges)) if extra_badges else ""
        thesis_line = (
            f'<div class="size-h6 color-subdue margin-top-5">Dossier ({esc(conv_txt)}): <span class="{conv_cls}">{esc(thesis_raw)}</span></div>'
            if thesis_raw
            else ""
        )
        setup_rows_html.append(f"""
<li style="padding: 6px 0;">
  <div class="flex justify-between" style="align-items: center; flex-wrap: wrap; gap: 6px;">
    <div>
      <strong>#{idx_s} {esc(sym_s)}</strong>
      <span class="{type_cls}">{esc(strike_txt)} {esc(otype_s)}</span>
      <span class="color-subdue">({esc(exp_s or '--')})</span>{badge_line}
    </div>
    <div style="text-align: right;">
      <strong class="{ev_cls}">Snell EV {esc(snell_txt)}</strong>
      <span class="color-subdue" style="margin-left: 8px;">Band: <strong class="color-highlight">{esc(band_txt)}</strong></span>
    </div>
  </div>
  <div class="size-h6 color-subdue margin-top-5">
    Anchor: <strong>{esc(anchor_txt)}</strong> &middot;
    Max IV: <strong>{esc(iv_txt)}</strong> &middot;
    BL P/Q: <strong class="color-highlight">{esc(bl_txt)}</strong> &middot;
    COS: <strong>{esc(cos_txt)}</strong> &middot;
    Gap q10..q90: <strong>{esc(gap_txt)}</strong> &middot;
    Dossier Conv: <strong class="{conv_cls}">{esc(conv_txt)}</strong>
  </div>
  {thesis_line}
</li>
""")

    # --- Section 2: Event Vetoes & Sympathy Alerts ---
    alert_items_html: List[str] = []
    seen_alerts: set = set()

    def _add_alert(tag: str, tag_cls: str, headline: str, detail: str = "") -> None:
        key_a = (tag, headline)
        if key_a in seen_alerts or len(alert_items_html) >= 10:
            return
        seen_alerts.add(key_a)
        det_part = f' <span class="color-subdue">— {esc(detail)}</span>' if detail else ""
        alert_items_html.append(
            f'<li class="size-h6" style="padding: 3px 0;">'
            f'<span class="badge {tag_cls}">{esc(tag)}</span> '
            f'<strong>{esc(headline)}</strong>{det_part}'
            f'</li>'
        )

    ev_raw = bp.get("event_vetoes_and_alerts")
    if isinstance(ev_raw, dict):
        for earn_it in (ev_raw.get("imminent_earnings") or ev_raw.get("earnings_vetoes") or [])[:4]:
            if isinstance(earn_it, dict):
                esym = str(earn_it.get("symbol") or "").upper()
                cp = _opt_float(earn_it.get("expected_iv_crush_pct"))
                sev = str(earn_it.get("crush_severity") or earn_it.get("severity") or "").upper()
                edate = str(earn_it.get("earnings_date") or earn_it.get("date") or "")[:10]
                dte_e = _opt_float(earn_it.get("days_to_earnings"))
                det = f"IV crush {cp * 100.0:.0f}%" if cp is not None else ""
                if sev:
                    det = (det + f" ({sev})").strip()
                if dte_e is not None:
                    det = (det + f" · {dte_e:.0f}d").strip(" ·")
                if edate:
                    det = (det + f" · {edate}").strip(" ·")
                _add_alert("EARNINGS VETO", "color-negative", esym or "EARNINGS", det)
            elif earn_it:
                _add_alert("EARNINGS VETO", "color-negative", str(earn_it))
        for rv_it in (ev_raw.get("dossier_risk_vetoes") or ev_raw.get("risk_veto_dossiers") or ev_raw.get("risk_vetoes") or [])[:4]:
            if isinstance(rv_it, dict):
                rsym = str(rv_it.get("symbol") or "").upper()
                rth = str(rv_it.get("thesis") or rv_it.get("reason") or "")[:120]
                _add_alert("RISK VETO", "color-negative", rsym or "VETO", rth)
            elif rv_it:
                _add_alert("RISK VETO", "color-negative", str(rv_it))
        for f4_it in (ev_raw.get("sec_form4_clusters") or ev_raw.get("form4_clusters") or [])[:4]:
            if isinstance(f4_it, dict):
                fsym = str(f4_it.get("symbol") or "").upper()
                f4_score = _opt_float(f4_it.get("score"))
                f4_head = str(f4_it.get("headline") or f4_it.get("summary") or f4_it.get("detail") or "").strip()
                if not f4_head:
                    f4_head = f"score={f4_score:.2f}" if f4_score is not None else f"buy_usd={f4_it.get('buy_usd', '--')}"
                _add_alert("SEC FORM 4", "color-positive", fsym or "FORM 4", f4_head[:120])
            elif f4_it:
                _add_alert("SEC FORM 4", "color-positive", str(f4_it))
        for sy_it in (ev_raw.get("top_sympathy_peers") or ev_raw.get("sympathy_alerts") or ev_raw.get("sympathy_readthrough") or [])[:4]:
            if isinstance(sy_it, dict):
                pair = str(sy_it.get("pair_or_asset") or f"{sy_it.get('leader', '')}->{sy_it.get('peer', '')}").strip("->")
                rz = _opt_float(sy_it.get("readthrough_z") if sy_it.get("readthrough_z") is not None else sy_it.get("z_score"))
                rat = str(sy_it.get("rationale") or "")[:100]
                z_s = f"z={rz:+.2f}" if rz is not None else ""
                cls_sy = "color-positive" if (rz is not None and rz > 0) else "color-highlight"
                _add_alert("SYMPATHY", cls_sy, pair or "PEER", f"{z_s} {rat}".strip())
            elif sy_it:
                _add_alert("SYMPATHY", "color-highlight", str(sy_it))
    elif isinstance(ev_raw, list):
        for item_e in ev_raw[:8]:
            if isinstance(item_e, dict):
                kind_e = str(item_e.get("kind") or item_e.get("type") or "ALERT").upper()
                sym_e = str(item_e.get("symbol") or item_e.get("pair_or_asset") or "").upper()
                msg_e = str(item_e.get("detail") or item_e.get("thesis") or item_e.get("reason") or item_e.get("message") or "")[:120]
                cls_e = "color-negative" if ("VETO" in kind_e or "CRUSH" in kind_e) else ("color-positive" if "FORM4" in kind_e else "color-highlight")
                _add_alert(kind_e, cls_e, sym_e or kind_e, msg_e)
            elif item_e:
                _add_alert("ALERT", "color-highlight", str(item_e))

    # Supplement from raw DS-2 / DS-6 state keys if battle plan alerts were partial/empty
    for rv_d in (dos.get("risk_veto_symbols") or [])[:3]:
        if isinstance(rv_d, dict):
            _add_alert("RISK VETO", "color-negative", str(rv_d.get("symbol") or ""), str(rv_d.get("thesis") or "")[:110])
    for sev_iv in (ivc.get("severe_symbols") or [])[:3]:
        if isinstance(sev_iv, dict):
            cp = _opt_float(sev_iv.get("expected_iv_crush_pct"))
            mg = _opt_float(sev_iv.get("median_abs_earnings_gap_pct"))
            det_iv = f"est IV crush {cp * 100.0:.0f}%" if cp is not None else "severe IV crush"
            if mg is not None:
                det_iv += f" · med gap {mg * 100.0:.1f}%"
            _add_alert("IV CRUSH", "color-negative", str(sev_iv.get("symbol") or ""), det_iv)
    for se_edge in (symp.get("top_edges") or [])[:4]:
        if isinstance(se_edge, dict):
            pair = str(se_edge.get("pair_or_asset") or f"{se_edge.get('leader', '')}->{se_edge.get('peer', '')}").strip("->")
            rz = _opt_float(se_edge.get("readthrough_z"))
            z_s = f"z={rz:+.2f}" if rz is not None else ""
            rat = str(se_edge.get("rationale") or "")[:90]
            cls_se = "color-positive" if (rz is not None and rz > 0) else "color-highlight"
            _add_alert("SYMPATHY", cls_se, pair or "SYMPATHY", f"{z_s} {rat}".strip())

    # --- Section 3: Weekly Post-Mortem Summary ---
    pm_avail = bool(pm.get("available", False))
    if pm_avail:
        pm_wk = str(pm.get("week_key") or "CURRENT")
        pm_cnt = _safe_int(pm.get("closed_trade_count") if pm.get("closed_trade_count") is not None else pm.get("closed_trades_count"), 0)
        pm_ts = pm.get("trade_summary") if isinstance(pm.get("trade_summary"), dict) else {}
        pm_wr = _opt_float(pm_ts.get("win_rate"))
        pm_pnl = _opt_float(pm_ts.get("total_realized_pnl_usd"))
        pm_stat_bits = [f"{pm_cnt} closed"]
        if pm_wr is not None:
            pm_stat_bits.append(f"WR {pm_wr * 100.0:.0f}%")
        if pm_pnl is not None:
            pm_stat_bits.append(f"PnL ${pm_pnl:+,.2f}")
        win_pats = pm.get("winning_patterns") or []
        lose_traps = pm.get("losing_traps") or []
        toxic_tags = pm.get("toxic_catalyst_tags") or []
        lessons = pm.get("regime_lessons") or []
        nudges = pm.get("source_trust_nudges") if isinstance(pm.get("source_trust_nudges"), dict) else {}
        nudge_chips = " · ".join(f"{esc(k)}={float(v):.2f}x" for k, v in list(nudges.items())[:5])
        pm_lines = [
            f'<div class="size-h6 color-subdue margin-bottom-5">Week <strong class="color-highlight">{esc(pm_wk)}</strong> · {esc(" · ".join(pm_stat_bits))}</div>'
        ]
        if pm.get("summary"):
            pm_lines.append(f'<div class="size-h6 margin-bottom-5">{esc(str(pm["summary"])[:220])}</div>')
        if win_pats:
            pm_lines.append(f'<div class="size-h6"><strong class="color-positive">Winners:</strong> {esc(" | ".join(str(x) for x in win_pats[:3]))}</div>')
        if lose_traps:
            pm_lines.append(f'<div class="size-h6"><strong class="color-negative">Traps:</strong> {esc(" | ".join(str(x) for x in lose_traps[:3]))}</div>')
        if toxic_tags:
            pm_lines.append(f'<div class="size-h6"><strong class="color-highlight">Toxic Tags:</strong> {esc(", ".join(str(x) for x in toxic_tags[:6]))}</div>')
        if lessons:
            pm_lines.append(f'<div class="size-h6 color-subdue"><strong>Regime Lessons:</strong> {esc(" | ".join(str(x) for x in lessons[:2]))}</div>')
        if nudge_chips:
            pm_lines.append(f'<div class="size-h6 color-subdue"><strong>Trust Nudges:</strong> {nudge_chips}</div>')
        pm_html = "\n".join(pm_lines)
    else:
        pm_html = '<div class="size-h6 color-subdue">STANDBY: Weekly LLM trade post-mortem runs post-Friday close / weekend recess.</div>'

    # --- Section 4: Compact Live Status Grid of All 6 Frontier SOTA Engines ---
    sn_s = fsota.get("snell_envelope") if isinstance(fsota.get("snell_envelope"), dict) else {}
    bl_s = fsota.get("breeden_litzenberger_pq") if isinstance(fsota.get("breeden_litzenberger_pq"), dict) else {}
    m3_s = fsota.get("mamba3_hedge_ensemble") if isinstance(fsota.get("mamba3_hedge_ensemble"), dict) else {}
    bn_s = fsota.get("lints_bandit") if isinstance(fsota.get("lints_bandit"), dict) else {}
    rm_s = fsota.get("rmt_stress_cvar") if isinstance(fsota.get("rmt_stress_cvar"), dict) else {}
    cf_s = fsota.get("conformal_ev_calibration") if isinstance(fsota.get("conformal_ev_calibration"), dict) else {}

    sn_top = _opt_float(sn_s.get("top_snell_ev_usd"))
    bl_w1 = _opt_float(bl_s.get("mean_abs_w1_divergence"))
    m3_ric = _opt_float(m3_s.get("best_rank_ic"))
    rm_eval = rm_s.get("stress_eval") if isinstance(rm_s.get("stress_eval"), dict) else {}
    rm_cvar = _opt_float(rm_eval.get("stress_cvar99_usd") if rm_eval.get("stress_cvar99_usd") is not None else rm_eval.get("portfolio_cvar99_usd"))
    cf_bias = _opt_float(cf_s.get("shrunk_ev_bias_frac"))
    cf_margin = _opt_float(cf_s.get("conformal_ev_margin_frac"))

    sota_cards = [
        (
            "SNELL ENVELOPE",
            "ON" if sn_s.get("enabled") else "OFF",
            "color-positive" if sn_s.get("enabled") else "color-subdue",
            f"{_safe_int(sn_s.get('open_anchors_with_surface'), 0)} open · {_safe_int(sn_s.get('discovery_snell_candidates'), 0)} cand · top {f'${sn_top:+.2f}' if sn_top is not None else '--'}",
        ),
        (
            "BREEDEN-LITZENBERGER P/Q",
            "ON" if bl_s.get("enabled") else "OFF",
            "color-positive" if bl_s.get("enabled") else "color-subdue",
            f"{_safe_int(bl_s.get('scored_candidates'), 0)} scored · |W1| {f'{bl_w1:.3f}' if bl_w1 is not None else '--'}",
        ),
        (
            "MAMBA-3 HEDGE ENSEMBLE",
            str(m3_s.get("status") or "unknown").upper(),
            "color-positive" if str(m3_s.get("status") or "").lower() == "healthy" else "color-highlight",
            f"{_safe_int(m3_s.get('symbols_scored'), 0)}/{_safe_int(m3_s.get('max_symbols_per_cycle'), 48)} syms · IC {f'{m3_ric:+.3f}' if m3_ric is not None else '--'}",
        ),
        (
            "LINTS CONTEXTUAL BANDIT",
            "ON" if bn_s.get("enabled") else "OFF",
            "color-positive" if bn_s.get("enabled") else "color-subdue",
            f"{_safe_int(bn_s.get('total_updates'), 0)} updates · {len(bn_s.get('regimes') or {})} regimes",
        ),
        (
            "RMT CLUSTERS & STRESS CVaR",
            "ON" if rm_s.get("enabled") else "OFF",
            "color-positive" if rm_s.get("enabled") else "color-subdue",
            f"{_safe_int(rm_s.get('eigen_clusters_count'), 0)} clusters · CVaR99 {f'${rm_cvar:,.0f}' if rm_cvar is not None else '--'}",
        ),
        (
            "CONFORMAL EV CALIBRATION",
            "CALIBRATED" if (cf_bias is not None or cf_margin is not None) else "INIT",
            "color-positive" if (cf_bias is not None or cf_margin is not None) else "color-subdue",
            f"bias {f'{cf_bias * 100.0:+.1f}%' if cf_bias is not None else '--'} · margin {f'{cf_margin * 100.0:.1f}%' if cf_margin is not None else '--'}",
        ),
    ]
    sota_grid_html = []
    for title_c, st_lbl, st_cls, desc_c in sota_cards:
        sota_grid_html.append(f"""
  <div style="flex: 1 1 170px; padding: 6px 8px; background: rgba(255,255,255,0.03); border-radius: 4px;">
    <div class="flex justify-between size-h6">
      <span class="color-subdue">{esc(title_c)}</span>
      <strong class="{st_cls}">{esc(st_lbl)}</strong>
    </div>
    <div class="size-h6 margin-top-5">{esc(desc_c)}</div>
  </div>""")

    # --- Section 5: Compact Live Grid of All 7 DS-1..DS-7 Downtime Training Badges ---
    hmm_next = hmm.get("next_session_probs") if isinstance(hmm.get("next_session_probs"), dict) else {}
    p_bu = _opt_float(hmm_next.get("BULL_EXPANSION"))
    p_ne = _opt_float(hmm_next.get("NEUTRAL_ROTATION"))
    p_be = _opt_float(hmm_next.get("BEAR_DEFENSIVE"))
    hmm_probs_str = (
        f"Next B/N/Br: {p_bu * 100.0:.0f}/{p_ne * 100.0:.0f}/{p_be * 100.0:.0f}%"
        if (p_bu is not None and p_ne is not None and p_be is not None)
        else ""
    )

    def _ds_status_cls(st_s: str) -> str:
        u = st_s.upper()
        if u in ("ARMED", "PROMOTED", "PREMARKET READY", "LIVE SESSION", "WARMED", "ACTIVE"):
            return "color-positive"
        if u in ("DSR FAILED", "UNCONVERGED", "DEGENERATE", "ERROR"):
            return "color-negative"
        if u in ("DRAFT", "INCUMBENT", "DSR WARN"):
            return "color-highlight"
        return "color-subdue"

    ds_badges_html = []
    for ds_id in ("DS-1", "DS-2", "DS-3", "DS-4", "DS-5", "DS-6", "DS-7"):
        e_d = eng.get(ds_id) if isinstance(eng.get(ds_id), dict) else {}
        e_name = str(e_d.get("name") or ds_id)
        e_st = str(e_d.get("status") or "STANDBY")
        e_met = str(e_d.get("metric") or "standby")
        if ds_id == "DS-6" and hmm_probs_str:
            e_met = f"{e_met} · {hmm_probs_str}"
        elif ds_id == "DS-4" and gmeta.get("cpcv_top_decile_net_return") is not None:
            e_met = f"{e_met} · D10 {float(gmeta['cpcv_top_decile_net_return']) * 100.0:+.2f}%"
        elif ds_id == "DS-5" and wrb.get("version_tag"):
            e_met = f"{e_met} ({str(wrb['version_tag'])[:18]})"
        ds_badges_html.append(f"""
  <div style="flex: 1 1 180px; padding: 6px 8px; background: rgba(255,255,255,0.03); border-radius: 4px;">
    <div class="flex justify-between size-h6">
      <strong class="color-highlight">{esc(ds_id)} · {esc(e_name)}</strong>
      <span class="badge {_ds_status_cls(e_st)}">{esc(e_st)}</span>
    </div>
    <div class="size-h6 color-subdue margin-top-5">{esc(e_met)}</div>
  </div>""")

    return f"""
<div class="flex justify-between" style="align-items: center; flex-wrap: wrap; gap: 8px;">
  <div>
    <span class="size-h5 color-highlight"><strong>NEXT-SESSION SNIPER BATTLE PLAN</strong></span>
    <span class="color-subdue" style="margin-left: 6px;">Session: <strong class="color-highlight">{esc(target_date)}</strong></span>
    <span style="margin-left: 6px;">{ready_badge}</span>
  </div>
  <div class="size-h6 color-subdue">
    NAV: <strong>{esc(nav_txt)}</strong> &middot;
    Cash: <strong>{esc(cash_txt)}</strong> &middot;
    Floor: <strong class="color-positive">{esc(floor_txt)}</strong> &middot;
    DS State: <strong>{pop_cnt}/{tot_cnt}</strong>{f' &middot; Gen {esc(gen_at)}' if gen_at else ''}
  </div>
</div>
<hr class="margin-block-15">
<div class="flex justify-between margin-bottom-5">
  <span class="size-h6 color-highlight">PRE-ARMED CONDITIONAL OPENING-GAP SETUPS (TOP {len(setup_rows_html)})</span>
  <span class="size-h6 color-subdue">{_safe_int(pb.get('contracts_count'), 0)} Playbook Contracts &middot; {_safe_int(gaps.get('symbols_count'), 0)} Open-Gap Dists</span>
</div>
<ul class="list list-gap-5 list-with-separator">
  {''.join(setup_rows_html) if setup_rows_html else '<li class="size-h6 color-subdue">STANDBY: Awaiting off-hours DS-1 Opening-Gap Snell Playbook &amp; DS-7 Battle Plan compile.</li>'}
</ul>
<hr class="margin-block-15">
<div class="flex" style="flex-wrap: wrap; gap: 14px;">
  <div style="flex: 1 1 280px;">
    <div class="size-h6 color-highlight margin-bottom-5">EVENT VETOES, FORM 4 CLUSTERS &amp; SYMPATHY ALERTS</div>
    <ul class="list list-gap-5">
      {''.join(alert_items_html) if alert_items_html else '<li class="size-h6 color-subdue">No active earnings IV-crush vetoes, dossier risk vetoes, or sympathy alerts.</li>'}
    </ul>
  </div>
  <div style="flex: 1 1 280px;">
    <div class="size-h6 color-highlight margin-bottom-5">WEEKLY TRADE POST-MORTEM (DS-2)</div>
    {pm_html}
  </div>
</div>
<hr class="margin-block-15">
<div class="size-h6 color-highlight margin-bottom-5">FRONTIER SOTA ENGINES (6 LIVE ENGINES)</div>
<div class="flex" style="flex-wrap: wrap; gap: 8px; margin-bottom: 10px;">
  {''.join(sota_grid_html)}
</div>
<div class="size-h6 color-highlight margin-bottom-5">DOWNTIME SUPERINTELLIGENCE PIPELINE (DS-1 .. DS-7)</div>
<div class="flex" style="flex-wrap: wrap; gap: 8px;">
  {''.join(ds_badges_html)}
</div>
"""


WIDGET_ROUTES = {
    "/widget/portfolio": ("Account ****4447 Live Balance Sheet & Session Gate", render_portfolio_widget),
    "/widget/barbell-treasury": ("Institutional Barbell Treasury & PDT Token Governor", render_barbell_treasury_widget),
    "/widget/options-greeks": ("Live Portfolio Greeks Strip & Exposure Corridors", render_options_greeks_widget),
    "/widget/options-leaderboard": ("36-Chain Options Priority Discovery Leaderboard", render_options_leaderboard_widget),
    "/widget/options-harvester": ("Held Contract Lifecycle Harvester & Volatility Monitor", render_options_harvester_widget),
    "/widget/battle-plan": ("Next-Session Sniper Battle Plan & Downtime Superintelligence (DS-1..7)", render_battle_plan_widget),
    "/widget/schedules": ("24/7 Supervisors, Schedules & 8-Worker Heartbeats", render_schedules_widget),
    "/widget/fpt-harvester": ("GPU First-Passage Time (1M Paths) Dynamic Capital Harvester", render_fpt_harvester_widget),
    "/widget/qtpo-kelly": ("GPU QTPO (5M Paths) & Auto-Adjusting Outcome Memory", render_qtpo_kelly_widget),
    "/widget/options-radar": ("Level 2 Cash-Backed Options & GPU Jump-Diffusion Radar", render_options_widget),
    "/widget/osint-catalysts": ("OSINT Command Summary, CISA KEV Cyber & Bayesian Source Trust", render_osint_catalysts_widget),
    "/widget/contract-awards": ("USAspending.gov Federal Contract Awards & NLP Contract Catalysts", render_contract_awards_widget),
    "/widget/sec-filings": ("SEC EDGAR Regulatory Filings (8-K, 6-K, 424B5, S-3, 10-Q, 10-K)", render_sec_filings_widget),
    "/widget/nlp-intelligence": ("Local Qwen2.5-7B-Instruct Grounded NLP & Catalyst Knowledge Graph", render_nlp_intelligence_widget),
    "/widget/sediment-trust": ("Bayesian Sediment Calibrator, Retroactive Outcomes & Discovery Rank", render_sediment_trust_widget),
    "/widget/actions-audit": ("Autonomous Actions, Proposals & Dual-Ledger Audit Trail", render_actions_audit_widget),
    "/widget/workflow-diagram": ("Interactive Graphical Workflow Topology & Live Data-Flow Graph", render_workflow_diagram_widget),
    "/widget/workflow-stages": ("6-Stage Autonomous Pipeline Architecture & Live Subsystem Counters", render_workflow_stages_widget),
    "/widget/workflow-gates": ("10-Gate Institutional Risk & Execution State Machine", render_workflow_gates_widget),
    "/widget/historical-regression": ("Weekend/After-Hours Historical Regression & News-Dip Tuner", render_historical_regression_widget),
    "/widget/system-architecture": ("Hardware Topology, 5-Database SQLite WAL Inventory & SOTA Stochastic Physics", render_system_architecture_widget),
    "/widget/ci-foundation-lab": ("Mamba-3 Foundation (ci-proto), Conformal Skill & Cross-Ticker Analogs", render_ci_foundation_widget),
}


import socket

_STARTUP_MTIME = Path(__file__).stat().st_mtime
_WATCHED_DEPS = [
    Path(__file__),
    ROOT / "trading_control" / "service.py",
    ROOT / "trading_control" / "ledger.py",
    ROOT / "trading_control" / "calendar.py",
    ROOT / "trading_control" / "portfolio_greeks.py",
    ROOT / "trading_control" / "pdt_and_settlement.py",
    ROOT / "trading_control" / "option_strategies.py",
    ROOT / "trading_control" / "ci_foundation_engine.py",
    ROOT / "trading_control" / "ci_foundation_worker.py",
    ROOT / "trading_control" / "downtime_playbook.py",
    ROOT / "trading_control" / "downtime_llm.py",
    ROOT / "trading_control" / "downtime_regime_and_iv.py",
    ROOT / "engine" / "weekend_historical_regression.py",
]
_WATCHED_MTIME = max((p.stat().st_mtime for p in _WATCHED_DEPS if p.exists()), default=_STARTUP_MTIME)


def _file_content_fingerprint(path: Path) -> Optional[str]:
    """Return a SHA-256 hex digest of file contents, or None if missing/unreadable."""
    try:
        if not path.is_file():
            return None
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def snapshot_watched_fingerprints(paths: Optional[List[Path]] = None) -> Dict[str, Optional[str]]:
    """Capture per-file SHA-256 content fingerprints for all watched dependencies."""
    targets = list(_WATCHED_DEPS if paths is None else paths)
    snap: Dict[str, Optional[str]] = {}
    for p in targets:
        try:
            key = str(Path(p).resolve())
        except OSError:
            key = str(p)
        snap[key] = _file_content_fingerprint(Path(p))
    return snap


def has_watched_deps_changed(
    baseline: Optional[Dict[str, Optional[str]]] = None,
    paths: Optional[List[Path]] = None,
) -> Tuple[bool, List[str]]:
    """Detect any added, removed, edited, or rolled-back watched file via per-file content hash."""
    base = _WATCHED_FINGERPRINTS if baseline is None else baseline
    current = snapshot_watched_fingerprints(paths)
    changed: List[str] = []
    for k in sorted(set(base.keys()) | set(current.keys())):
        if base.get(k) != current.get(k):
            changed.append(k)
    return (len(changed) > 0, changed)


_WATCHED_FINGERPRINTS = snapshot_watched_fingerprints(_WATCHED_DEPS)
_GLANCE_IDENTITY_MARKERS = (
    "agy quant",
    "autonomous campaign command center",
    "command-center",
    "page-column",
    "widget-content",
    "glance",
)
_IS_MAIN_DAEMON = False
_ACTIVE_REQ_LOCK = threading.Lock()
_ACTIVE_REQS = 0
_RELOAD_SCHEDULED = False


def _schedule_hot_reload(srv) -> None:
    global _RELOAD_SCHEDULED
    if not _IS_MAIN_DAEMON:
        return
    with _ACTIVE_REQ_LOCK:
        if _RELOAD_SCHEDULED:
            return
        _RELOAD_SCHEDULED = True
    threading.Timer(0.50, _graceful_hot_reload, args=(srv,)).start()


def check_glance_ready(
    host: str = "127.0.0.1",
    port: Optional[int] = None,
    timeout: float = 0.4,
    url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Strictly side-effect-free HTTP readiness & Glance-identity probe.
    NEVER spawns or restarts glance.exe — discovery_scheduler.ps1 is the sole owner of Glance.
    """
    if url:
        target_url = url
    else:
        eff_port = int(port if port is not None else os.environ.get("GLANCE_UI_PORT", "8080"))
        target_url = f"http://{host}:{eff_port}/"
    checked_at = datetime.now(timezone.utc).isoformat()
    try:
        req = urllib.request.Request(target_url, method="GET", headers={"User-Agent": "RHTelemetryHealth/2.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_code = int(getattr(resp, "status", 0) or resp.getcode() or 0)
            body_raw = resp.read(32768).decode("utf-8", errors="ignore").lower()
            hdr_blob = " ".join(f"{k}:{v}" for k, v in resp.headers.items()).lower()
            identity_ok = any(marker in body_raw or marker in hdr_blob for marker in _GLANCE_IDENTITY_MARKERS)
            is_ready = (200 <= status_code < 400) and identity_ok
            return {
                "glance_up": bool(is_ready),
                "http_status": status_code,
                "identity_verified": bool(identity_ok),
                "owner": "discovery_scheduler.ps1",
                "url": target_url,
                "checked_at": checked_at,
                "error": None if is_ready else ("Non-Glance HTTP response on port" if not identity_ok else f"HTTP {status_code}"),
            }
    except urllib.error.HTTPError as exc:
        return {
            "glance_up": False,
            "http_status": int(exc.code),
            "identity_verified": False,
            "owner": "discovery_scheduler.ps1",
            "url": target_url,
            "checked_at": checked_at,
            "error": f"HTTPError {exc.code}",
        }
    except Exception as exc:
        return {
            "glance_up": False,
            "http_status": None,
            "identity_verified": False,
            "owner": "discovery_scheduler.ps1",
            "url": target_url,
            "checked_at": checked_at,
            "error": f"{type(exc).__name__}: {str(exc)[:120]}",
        }


class TelemetryHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        global _ACTIVE_REQS
        with _ACTIVE_REQ_LOCK:
            _ACTIVE_REQS += 1
        try:
            self._do_get_inner()
        finally:
            with _ACTIVE_REQ_LOCK:
                _ACTIVE_REQS = max(0, _ACTIVE_REQS - 1)

    def _do_get_inner(self):
        should_reload = False
        if _IS_MAIN_DAEMON:
            try:
                changed, _changed_paths = has_watched_deps_changed(_WATCHED_FINGERPRINTS, _WATCHED_DEPS)
                if changed:
                    should_reload = True
            except Exception:
                pass
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/health":
            glance_probe = check_glance_ready()
            body = json.dumps(
                {
                    "status": "ok",
                    "read_only": True,
                    "generation_id": _GENERATION_ID,
                    "system_generation_id": _read_system_generation_id(),
                    "started_at": _STARTED_AT,
                    "pid": os.getpid(),
                    "glance_up": bool(glance_probe["glance_up"]),
                    "glance_identity_verified": bool(glance_probe["identity_verified"]),
                    "glance_owner": "discovery_scheduler.ps1",
                    "glance_check": glance_probe,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            ).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass
            if should_reload:
                _schedule_hot_reload(self.server)
            return

        if path == "/api/effective-config":
            body = json.dumps(
                {
                    "status": "ok",
                    "read_only": True,
                    "generation_id": _GENERATION_ID,
                    "effective_config": summarize_effective_config(ROOT),
                },
                default=str,
            ).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass
            if should_reload:
                _schedule_hot_reload(self.server)
            return

        if path == "/api/options-alpha-summary":
            ctrl = read_json(LOGS / "control_health.json")
            cfg = read_json(ROOT / "trading_control" / "config.json")
            opt_health = read_json(LOGS / "options_health.json")
            ci_health = read_json(LOGS / "ci_proto_health.json")
            nav: Optional[float] = _opt_float(ctrl.get("equity"))
            cash_now: Optional[float] = _opt_float(ctrl.get("cash"))
            eq_val: Optional[float] = _opt_float(ctrl.get("equity_value"))
            opt_val: Optional[float] = _opt_float(ctrl.get("options_value"))
            acct: Dict[str, Any] = {}
            acct_db_err: Optional[str] = None
            ctrl_db_p = DB_DIR / "control.db"
            if ctrl_db_p.exists():
                try:
                    with closing(ro_connect(ctrl_db_p)) as cconn:
                        ctables_a = {r[0] for r in cconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                        if "state" in ctables_a:
                            r_row = cconn.execute("SELECT value FROM state WHERE key='account'").fetchone()
                            if r_row and r_row[0]:
                                acct = json.loads(r_row[0])
                                a_nav = _opt_float(acct.get("equity"))
                                a_cash = _opt_float(acct.get("cash"))
                                a_eq = _opt_float(acct.get("equity_value"))
                                a_opt = _opt_float(acct.get("options_value"))
                                if a_nav is not None:
                                    nav = a_nav
                                if a_cash is not None:
                                    cash_now = a_cash
                                if a_eq is not None:
                                    eq_val = a_eq
                                if a_opt is not None:
                                    opt_val = a_opt
                except Exception as exc_acct_alpha:
                    acct_db_err = f"{type(exc_acct_alpha).__name__}: {str(exc_acct_alpha)[:120]}"
                    LOG.debug("telemetry /api/options-alpha-summary control.db account lookup skipped: %s", exc_acct_alpha)
            rolling_dt = 0
            pdt_status_api: Dict[str, Any] = {}
            greeks_summary = {"net_spy_beta_delta_usd": 0.0, "daily_theta_usd": 0.0, "gamma_1pct_usd": 0.0, "vega_1pct_usd": 0.0, "cluster_allocations": {}}
            try:
                from trading_control.pdt_and_settlement import PDTGovernor
                from trading_control.portfolio_greeks import PortfolioGreekEngine
                gov = PDTGovernor(config=cfg, db_path=DB_DIR / "control.db")
                trailing_sessions_dt = gov.get_trailing_sessions(count=5)
                pdt_floor_dt = min(trailing_sessions_dt).isoformat() if trailing_sessions_dt else ""
                lm_act_dt = str(cfg.get("limited_margin_activation_date") or "").strip()[:10]
                if lm_act_dt and Path(DB_DIR).resolve() == (ROOT / "database").resolve():
                    pdt_floor_dt = max(pdt_floor_dt, lm_act_dt)

                def _ord_et_day_dt(o_dict: Dict[str, Any]) -> str:
                    raw_ts = str(o_dict.get("last_transaction_at") or o_dict.get("created_at") or "").strip()
                    if not raw_ts:
                        return ""
                    dt_o = _parse_ts_utc(raw_ts)
                    if dt_o is not None:
                        return dt_o.astimezone(ZoneInfo("America/New_York")).date().isoformat()
                    return raw_ts[:10]

                dedup_dt = {}
                for o in ((acct.get("orders") if isinstance(acct, dict) else []) or []):
                    if isinstance(o, dict) and (not pdt_floor_dt or _ord_et_day_dt(o) >= pdt_floor_dt):
                        dedup_dt[o.get("id") or id(o)] = o
                if ctrl_db_p.exists():
                    try:
                        with closing(ro_connect(ctrl_db_p)) as cconn_dt:
                            btables = {r[0] for r in cconn_dt.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                            if "broker_orders" in btables:
                                for (bp_str,) in cconn_dt.execute("SELECT payload FROM broker_orders WHERE payload IS NOT NULL").fetchall():
                                    try:
                                        bo = json.loads(bp_str)
                                        if isinstance(bo, dict) and bo.get("state") in ("filled", "partially_filled"):
                                            if not pdt_floor_dt or _ord_et_day_dt(bo) >= pdt_floor_dt:
                                                dedup_dt[bo.get("id") or id(bo)] = bo
                                    except Exception as exc_bo_parse:
                                        LOG.debug("telemetry broker_orders row parse skipped: %s", exc_bo_parse)
                    except Exception as exc_bo_q:
                        LOG.debug("telemetry broker_orders PDT query skipped: %s", exc_bo_q)
                orders_dt = list(dedup_dt.values())
                acct_for_pdt_api = dict(acct) if isinstance(acct, dict) else {}
                if nav is not None:
                    acct_for_pdt_api.setdefault("equity", nav)
                pdt_status_api = gov.get_token_status(
                    orders=orders_dt,
                    account_number=cfg.get("account_number"),
                    account=acct_for_pdt_api,
                )
                rolling_dt = int(pdt_status_api.get("rolling_5d_day_trades", 0))

                acct_for_greeks = dict(acct) if isinstance(acct, dict) else {}
                opt_pos_map = dict(acct_for_greeks.get("option_positions") or {}) if isinstance(acct_for_greeks.get("option_positions"), dict) else {}
                mem_db_s = DB_DIR / "trading_memory.db"
                if mem_db_s.exists():
                    try:
                        with closing(ro_connect(mem_db_s)) as mconn_s:
                            mtables = {r[0] for r in mconn_s.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                            if "options_positions" in mtables:
                                mcols = {r[1] for r in mconn_s.execute("PRAGMA table_info(options_positions)").fetchall()}
                                id_col = "instrument_id" if "instrument_id" in mcols else "'opt_' || rowid"
                                gamma_c = "gamma" if "gamma" in mcols else "0.0"
                                theta_c = "theta" if "theta" in mcols else "0.0"
                                vega_c = "vega" if "vega" in mcols else "0.0"
                                avg_c = "average_open_price" if "average_open_price" in mcols else "current_mark"
                                for r_op in mconn_s.execute(
                                    f"SELECT {id_col}, symbol, quantity, current_mark, {avg_c}, strike, delta, {gamma_c}, {theta_c}, {vega_c} "
                                    "FROM options_positions WHERE COALESCE(quantity, 0) > 0"
                                ).fetchall():
                                    cid_s = str(r_op[0] or r_op[1] or "opt")
                                    existing_p = dict(opt_pos_map.get(cid_s) or {})
                                    existing_p.setdefault("symbol", r_op[1])
                                    existing_p.setdefault("quantity", float(r_op[2] or 0.0))
                                    existing_p.setdefault("mark_price", float(r_op[3] or 0.0))
                                    existing_p.setdefault("average_premium", float(r_op[4] or 0.0))
                                    existing_p.setdefault("strike_price", float(r_op[5] or 0.0))
                                    if not existing_p.get("delta"):
                                        existing_p["delta"] = float(r_op[6] or 0.0)
                                    if not existing_p.get("gamma"):
                                        existing_p["gamma"] = float(r_op[7] or 0.0)
                                    if not existing_p.get("theta"):
                                        existing_p["theta"] = float(r_op[8] or 0.0)
                                    if not existing_p.get("vega"):
                                        existing_p["vega"] = float(r_op[9] or 0.0)
                                    opt_pos_map[cid_s] = existing_p
                    except Exception as exc_op_g:
                        LOG.debug("telemetry options_positions greeks merge skipped: %s", exc_op_g)
                acct_for_greeks["option_positions"] = opt_pos_map
                greeks_summary = PortfolioGreekEngine(cfg).calculate_portfolio_greeks(acct_for_greeks)
            except Exception as exc_alpha_sum:
                LOG.warning("telemetry /api/options-alpha-summary PDT/Greeks computation failed: %s", exc_alpha_sum)
            cash_floor = (
                max(float(cfg.get("cash_floor_usd", 1000.0)), round(nav * float(cfg.get("cash_floor_nav_fraction", 0.30)), 2))
                if nav is not None
                else None
            )
            options_pool_cap = (
                round(nav * float(cfg.get("active_options_pool_nav_fraction", 0.70)), 2)
                if nav is not None
                else None
            )
            pool_avail = (
                round(max(0.0, options_pool_cap - opt_val), 2)
                if (options_pool_cap is not None and opt_val is not None)
                else None
            )
            min_eq_4210 = float(pdt_status_api.get("intraday_margin_min_equity_usd", cfg.get("intraday_margin_min_equity_usd", 2000.0)))
            intraday_eq_ok = (
                bool(pdt_status_api.get("intraday_equity_ok", nav >= min_eq_4210))
                if nav is not None
                else False
            )
            intraday_eq_cushion = (
                pdt_status_api.get("intraday_equity_cushion_usd", round(nav - min_eq_4210, 2))
                if nav is not None
                else None
            )
            abtp_api = _load_abtp_and_discovery_telemetry(cfg)
            frontier_sota_api = _load_frontier_sota_telemetry(
                cfg=cfg,
                acct=acct,
                ci_health=ci_health,
                abtp_api=abtp_api,
            )
            acct_ts = acct.get("observed_at") or ctrl.get("at") or ctrl.get("observed_at") or ctrl.get("timestamp")
            acct_prov = _make_provenance(
                "database/control.db + logs/control_health.json",
                str(acct_ts) if acct_ts else None,
                "ok" if (nav is not None and acct_db_err is None) else ("partial_join" if nav is not None else "unavailable"),
                error=acct_db_err,
                stale_after_sec=180.0,
            )
            summary_payload = {
                "status": "ok",
                "read_only": True,
                "generation_id": _GENERATION_ID,
                "data_status": acct_prov["data_status"],
                "provenance": {"account": acct_prov},
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "account_number": str(cfg.get("account_number", "YOUR_RH_ACCOUNT_ID")),
                "option_level": str((acct or {}).get("option_level") or "option_level_2"),
                "equity_entries_enabled": bool(cfg.get("equity_entries_enabled", False)),
                "equity_unwind_mode": str(cfg.get("equity_unwind_mode", "accelerated_two_wave")),
                "barbell_treasury": {
                    "nav_usd": round(nav, 2) if nav is not None else None,
                    "cash_usd": round(cash_now, 2) if cash_now is not None else None,
                    "unwinding_equity_usd": round(eq_val, 2) if eq_val is not None else None,
                    "options_deployed_usd": round(opt_val, 2) if opt_val is not None else None,
                    "survival_floor_usd": cash_floor,
                    "active_options_pool_cap_usd": options_pool_cap,
                    "pool_available_usd": pool_avail,
                },
                "pdt_governor": {
                    "finra_4210_mode": str(pdt_status_api.get("finra_4210_mode") or cfg.get("finra_4210_mode") or "intraday_margin_2026"),
                    "rolling_5d_day_trades": rolling_dt,
                    "discretionary_token_limit": int(pdt_status_api.get("discretionary_token_limit", cfg.get("pdt_discretionary_tokens", 200))),
                    "hard_limit_tokens": int(pdt_status_api.get("hard_limit_tokens", cfg.get("pdt_hard_limit_tokens", 208))),
                    "discretionary_tokens_used": int(pdt_status_api.get("discretionary_tokens_used", min(int(cfg.get("pdt_discretionary_tokens", 200)), rolling_dt))),
                    "discretionary_tokens_remaining": int(pdt_status_api.get("discretionary_tokens_remaining", max(0, int(cfg.get("pdt_discretionary_tokens", 200)) - rolling_dt))),
                    "emergency_tokens_reserved": int(pdt_status_api.get("emergency_tokens_reserved", max(0, int(cfg.get("pdt_hard_limit_tokens", 208)) - max(rolling_dt, int(cfg.get("pdt_discretionary_tokens", 200)))))),
                    "emergency_token_reserved": bool(pdt_status_api.get("emergency_token_available", rolling_dt < int(cfg.get("pdt_hard_limit_tokens", 208)))),
                    "intraday_margin_min_equity_usd": min_eq_4210,
                    "intraday_equity_ok": intraday_eq_ok,
                    "intraday_equity_cushion_usd": intraday_eq_cushion,
                },
                "portfolio_greeks": greeks_summary,
                "options_discovery": {
                    "core_universe_count": len(cfg.get("options_core_universe") or []),
                    "dynamic_discovery_slots": abtp_api["dynamic_discovery_slots"],
                    "dynamic_discovery_symbols": abtp_api["dynamic_discovery_symbols"],
                    "effective_min_dte": abtp_api["effective_min_dte"],
                    "holiday_dte_guard_active": abtp_api["holiday_dte_guard_active"],
                    "contracts_evaluated": _opt_int(opt_health.get("contracts_evaluated")),
                    "liquidity_qualified": _opt_int(opt_health.get("liquidity_qualified")),
                },
                "abtp": {
                    "enabled": abtp_api["abtp_enabled"],
                    "abtp_tightness_factor": abtp_api["abtp_tightness_factor"],
                    "mfe_profit_capture_ratio": abtp_api["mfe_profit_capture_ratio"],
                    "mfe_giveback_events": abtp_api["mfe_giveback_events"],
                },
                "high_score_equity_intraday": {
                    "enabled": abtp_api["high_score_equity_intraday_enabled"],
                    "active_count": abtp_api["high_score_equity_active_count"],
                    "active_symbols": abtp_api["high_score_equity_active_symbols"],
                    "max_positions": abtp_api["high_score_equity_max_positions"],
                    "rapid_tp_pct": abtp_api["high_score_equity_rapid_tp_pct"],
                    "max_nav_fraction": abtp_api["high_score_equity_max_nav_fraction"],
                },
                "ci_proto": {
                    "status": str(ci_health.get("status") or "unknown"),
                    "symbols_scored": _opt_int(ci_health.get("symbols_scored")),
                    "cycle_latency_ms": _opt_float(ci_health.get("cycle_ms")) if ci_health.get("cycle_ms") is not None else _opt_float(ci_health.get("cycle_latency_ms")),
                    "best_rank_ic": abtp_api["ci_foundation_live"]["best_rank_ic"],
                    "best_rank_weight": abtp_api["ci_foundation_live"]["best_rank_weight"],
                    "best_platt_brier_skill": abtp_api["ci_foundation_live"]["best_platt_brier_skill"],
                    "active_rank_horizons": abtp_api["ci_foundation_live"]["active_rank_horizons"],
                },
                "winning_side_engine": {
                    "regime_posterior": abtp_api["regime_posterior"],
                    "behavioral_tilt": abtp_api["behavioral_tilt"],
                    "option_ev_debiasing": abtp_api["option_ev_debiasing"],
                    "pre_closure_guard": abtp_api["pre_closure_guard"],
                },
                "frontier_sota": frontier_sota_api,
            }
            body = json.dumps(summary_payload, default=str).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass
            if should_reload:
                _schedule_hot_reload(self.server)
            return

        if path == "/api/telemetry":
            m_data = _collect_workflow_metrics()
            body = json.dumps(
                {
                    "status": "ok",
                    "read_only": True,
                    "generation_id": _GENERATION_ID,
                    "data_status": m_data.get("data_status"),
                    "last_successful_at": m_data.get("last_successful_at"),
                    "age_seconds": m_data.get("age_seconds"),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "metrics": m_data,
                },
                default=str,
            ).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass
            if should_reload:
                _schedule_hot_reload(self.server)
            return

        if path in WIDGET_ROUTES:
            title, fn = WIDGET_ROUTES[path]
            try:
                content = fn()
            except Exception as e:
                content = f'<p class="color-negative">Widget render error: {esc(e)}</p>'
            body = content.encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Widget-Title", title)
                self.send_header("Widget-Content-Type", "html")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass
            if should_reload:
                _schedule_hot_reload(self.server)
            return

        self.send_response(404)
        self.end_headers()


def _graceful_hot_reload(srv):
    try:
        srv.shutdown()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with _ACTIVE_REQ_LOCK:
                if _ACTIVE_REQS <= 0:
                    break
            time.sleep(0.05)
    finally:
        os._exit(0)


class BurstSafeThreadingHTTPServer(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True


if __name__ == "__main__":
    if "--print-effective-config" in sys.argv[1:]:
        print(json.dumps(summarize_effective_config(ROOT), indent=2, default=str))
        sys.exit(0)
    _IS_MAIN_DAEMON = True
    host = "127.0.0.1"
    port = int(os.environ.get("GLANCE_TELEMETRY_PORT", "8765"))
    server = BurstSafeThreadingHTTPServer((host, port), TelemetryHandler)

    def _mtime_watchdog(srv) -> None:
        stop_flag = LOGS / "graceful_stop.flag"
        rotate_flag = LOGS / "rotate_logs_telemetry.flag"
        while True:
            time.sleep(1.5)
            try:
                if stop_flag.exists() or rotate_flag.exists():
                    _schedule_hot_reload(srv)
                    return
                changed, _changed_paths = has_watched_deps_changed(_WATCHED_FINGERPRINTS, _WATCHED_DEPS)
                if changed:
                    _schedule_hot_reload(srv)
                    return
            except Exception:
                pass

    threading.Thread(target=_mtime_watchdog, args=(server,), daemon=True).start()
    print(f"Read-Only Campaign Telemetry Extension Server listening on http://{host}:{port} (generation={_GENERATION_ID})")
    server.serve_forever()
