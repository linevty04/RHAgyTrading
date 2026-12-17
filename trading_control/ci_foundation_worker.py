"""Mamba-3 Foundation (`ci-proto`) Tactical Forecast, Conformal Calibration & Analog Worker.

Runs on a 45s cadence inside isolated `.venv-ci` (Python 3.12 + CUDA + `continuousintelligence`),
while remaining 100% import-safe and testable under `.venv-control` (Python 3.10) via lazy imports.
Strictly read-only with respect to broker APIs; writes calibrated/shadow forecasts and signals to
`database/trading_memory.db` (`ci_tactical_signals`, `ci_forecasts`, `ci_calibration_state`) and
health telemetry to `logs/ci_proto_health.json`.
"""
from __future__ import annotations

import inspect
import json
import logging
import math
import os
import sqlite3
import subprocess
import time
from contextlib import closing
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from .discovery_common import Worker, finite
from .locking import cuda_gpu_burst_lock, exclusive
from .types import parse_timestamp, utcnow

_NY_TZ = ZoneInfo('America/New_York')


def _advance_nyse_sessions_utc(start_dt: datetime, n_sessions: int) -> Tuple[datetime, str]:
    """Advances `start_dt` forward by `n_sessions` NYSE trading sessions to that session's regular close
    (16:00 ET, or 13:00 ET on NYSE early-close dates), never landing on a weekend or holiday."""
    from .calendar import get_nyse_early_close_time, is_nyse_holiday

    n = max(1, int(n_sessions))
    dt_utc = start_dt.astimezone(timezone.utc) if start_dt.tzinfo is not None else start_dt.replace(tzinfo=timezone.utc)
    cur_date = dt_utc.astimezone(_NY_TZ).date()
    advanced = 0
    while advanced < n:
        cur_date += timedelta(days=1)
        if cur_date.weekday() < 5 and not is_nyse_holiday(cur_date):
            advanced += 1
    close_t = get_nyse_early_close_time(cur_date) or dt_time(16, 0)
    due_utc = datetime.combine(cur_date, close_t, tzinfo=_NY_TZ).astimezone(timezone.utc)
    return due_utc, cur_date.isoformat()


def _parse_iso_utc(ts_val: Any) -> Optional[datetime]:
    if not ts_val or not isinstance(ts_val, str):
        return None
    s = ts_val.strip()
    if not s:
        return None
    try:
        try:
            dt = parse_timestamp(s)
        except ValueError:
            dt = parse_timestamp(s + '+00:00')
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _call_compatible(
    fn,
    /,
    _aliases: Optional[Dict[str, Tuple[str, ...]]] = None,
    **kwargs,
):
    """Calls `fn` passing only canonical keyword arguments accepted by its signature.

    When `_aliases` maps a canonical key (e.g. `'spots'`) to fallback parameter names
    (e.g. `('spot_map',)`), a fallback name is substituted ONLY when the canonical key
    is absent from `sig.parameters` AND that fallback name is explicitly declared in
    `sig.parameters`. Duplicate alias kwargs are never forwarded into `**kwargs`.
    """
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    alias_map = _aliases or {}
    call_kwargs: Dict[str, Any] = {}
    for key, val in kwargs.items():
        if key in params:
            call_kwargs[key] = val
            continue
        matched_alias = None
        for alt_key in alias_map.get(key, ()):
            if alt_key in params:
                matched_alias = alt_key
                break
        if matched_alias is not None:
            call_kwargs[matched_alias] = val
        elif accepts_var_kw:
            call_kwargs[key] = val
    return fn(**call_kwargs)


def _pid_exists(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        import psutil  # type: ignore

        return bool(psutil.pid_exists(int(pid)))
    except Exception:
        pass
    if os.name == 'nt':
        try:
            import ctypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == STILL_ACTIVE
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


class CIFoundationWorker(Worker):
    role = 'ci_proto'

    def __init__(self, root, broker=None):
        super().__init__(root, broker=broker)
        self._engine = None
        self._engine_mod = None
        self._cuda_cap_applied = False
        self._intraday_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
        self._quote_cache: Tuple[float, Dict[str, Dict[str, Any]]] = (0.0, {})
        self._last_spot_timestamps: Dict[str, Optional[str]] = {}
        self._observed_file_cache: Dict[str, Tuple[int, int, Dict[str, List[Tuple[float, float]]]]] = {}
        self._last_analog_refresh_mono: float = 0.0
        self._last_deep_analog_refresh_mono: float = 0.0
        self._last_adapter_train_mono: float = 0.0
        self._last_open_gap_refresh_mono: float = 0.0
        self._last_open_gap_dossier_ts: str = ''
        self._last_progress_hb_mono: float = 0.0

    def _emit_progress_heartbeat(self, phase: str, *, force: bool = False, detail: Optional[str] = None) -> None:
        """Refreshes `logs/ci_proto_health.json` during long off-hours batch builds so the
        supervisor heartbeat watchdog distinguishes active GPU work from a hung process."""
        now_m = time.monotonic()
        last_m = float(getattr(self, '_last_progress_hb_mono', 0.0) or 0.0)
        if not force and last_m > 0.0 and (now_m - last_m) < 30.0:
            return
        self._last_progress_hb_mono = now_m
        prev: Dict[str, Any] = {}
        try:
            hp = self.root / 'logs' / 'ci_proto_health.json'
            if hp.is_file():
                raw = json.loads(hp.read_text(encoding='utf-8-sig'))
                if isinstance(raw, dict):
                    for k in (
                        'device', 'backend', 'vram_allocated_mb', 'symbols_scored', 'priority_symbols',
                        'active_template', 'hedge_weights_by_horizon', 'calibrated_live_horizons',
                        'shadow_horizons', 'mamba3_adapter_promoted_horizons', 'open_gap_symbols_count',
                        'offhours_mode',
                    ):
                        if k in raw:
                            prev[k] = raw[k]
        except Exception:
            prev = {}
        payload: Dict[str, Any] = {
            **prev,
            'status': 'running',
            'phase': str(phase),
            'pid': os.getpid(),
        }
        if detail:
            payload['phase_detail'] = str(detail)
        try:
            self.health(**payload)
        except Exception:
            pass

    def _get_flag(self, key: str, default: Any = None) -> Any:
        ctrl = getattr(self, 'control', None)
        if isinstance(ctrl, dict) and key in ctrl and ctrl[key] is not None:
            return ctrl[key]
        cfg = getattr(self, 'cfg', None)
        if isinstance(cfg, dict) and key in cfg and cfg[key] is not None:
            return cfg[key]
        return default

    def _collect_deep_analog_priority_symbols(self, daily_bars: Optional[Dict[str, Any]] = None) -> List[str]:
        """Returns the expanded 111+ quant + core + held symbol set prioritized during off-hours deep analog rebuilds."""
        ctrl = getattr(self, 'control', None) or {}
        cfg = getattr(self, 'cfg', None) or {}
        syms: List[str] = []
        for src in (
            ctrl.get('options_core_universe') or cfg.get('options_core_universe') or (),
            ctrl.get('symbols') or (),
            (ctrl.get('themes') or {}).keys() if isinstance(ctrl.get('themes'), dict) else (),
            (daily_bars or {}).keys(),
        ):
            for s in src:
                su = str(s or '').strip().upper()
                if su:
                    syms.append(su)
        return list(dict.fromkeys(syms))

    def health(self, **status):
        status.setdefault('pid', os.getpid())
        return super().health(**status)

    def _apply_cuda_memory_cap(self) -> Tuple[str, Optional[Any]]:
        """Applies `ci_gpu_memory_fraction` cap when running inside CUDA-enabled `.venv-ci`."""
        try:
            import torch  # type: ignore

            if not isinstance(getattr(torch, '__version__', None), str):
                return 'cpu', None
            if torch.cuda.is_available():
                if not self._cuda_cap_applied:
                    frac = float(self.cfg.get('ci_gpu_memory_fraction', 0.18) or 0.18)
                    frac = min(0.50, max(0.05, frac))
                    try:
                        torch.cuda.set_per_process_memory_fraction(frac)
                    except Exception as exc:
                        logging.debug('CUDA memory fraction cap skipped: %s', exc)
                    self._cuda_cap_applied = True
                return 'cuda:0', torch
            return 'cpu', torch
        except Exception:
            return 'cpu', None

    def _lazy_load_engine_module(self):
        if self._engine_mod is None:
            from . import ci_foundation_engine as eng_mod

            self._engine_mod = eng_mod
        return self._engine_mod

    def _get_or_create_engine(self, device: str):
        eng_mod = self._lazy_load_engine_module()
        if self._engine is not None:
            return self._engine, eng_mod

        model_dir = self.root / 'models' / 'ci-proto'
        mem_db_path = self.root / 'database' / 'trading_memory.db'
        disc_db_path = self.root / 'database' / 'discovery.db'
        analog_bank_path = self.root / 'database' / 'ci_analog_bank.npz'

        for cls_name in (
            'CIFoundationEngine',
            'CIProtoFoundationEngine',
            'CIProtoEngine',
            'ContinuousIntelligenceEngine',
        ):
            cls_obj = getattr(eng_mod, cls_name, None)
            if isinstance(cls_obj, type):
                self._engine = _call_compatible(
                    cls_obj,
                    root=self.root,
                    model_dir=model_dir,
                    mem_db_path=mem_db_path,
                    disc_db_path=disc_db_path,
                    analog_bank_path=analog_bank_path,
                    device=device,
                    gpu_memory_fraction=float(self.cfg.get('ci_gpu_memory_fraction', 0.18) or 0.18),
                    residual_adapter_enabled=bool(self._get_flag('mamba3_residual_adapter_enabled', True)),
                )
                break
        return self._engine, eng_mod

    def _ensure_fallback_schema(self, mem_db_path: Path, eng_mod: Any) -> None:
        """Ensures the 3 CI SQLite tables exist in `trading_memory.db` (WAL + busy_timeout=10000)."""
        mem_db_path.parent.mkdir(parents=True, exist_ok=True)
        for fn_name in ('ensure_ci_tables', 'init_ci_tables', 'ensure_ci_schema', 'init_ci_db'):
            fn = getattr(eng_mod, fn_name, None)
            if callable(fn):
                try:
                    fn(mem_db_path)
                    return
                except TypeError:
                    with closing(sqlite3.connect(str(mem_db_path), timeout=30.0)) as conn:
                        conn.execute('PRAGMA busy_timeout=30000;')
                        fn(conn)
                    return

        with closing(sqlite3.connect(str(mem_db_path), timeout=10.0)) as conn:
            conn.execute('PRAGMA journal_mode=WAL;')
            conn.execute('PRAGMA busy_timeout=10000;')
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ci_tactical_signals (
                    symbol TEXT NOT NULL,
                    horizon_key TEXT NOT NULL,
                    as_of TEXT NOT NULL,
                    template_id TEXT,
                    spot REAL,
                    q10 REAL, q20 REAL, q30 REAL, q40 REAL, q50 REAL,
                    q60 REAL, q70 REAL, q80 REAL, q90 REAL,
                    vol_current REAL, vol_q10 REAL, vol_q50 REAL, vol_q90 REAL,
                    quantile_skew_ratio REAL,
                    continuation_prob REAL,
                    short_dip_prob REAL,
                    q30_short REAL,
                    q50_short REAL,
                    analog_n INTEGER,
                    analog_win_rate REAL,
                    analog_median_ret REAL,
                    analog_mfe_p75 REAL,
                    analog_mae_p25 REAL,
                    analog_top_matches_json TEXT,
                    crps_skill REAL,
                    brier_skill REAL,
                    empirical_coverage_80 REAL,
                    resolved_n INTEGER,
                    effective_weight REAL,
                    promotion_mode TEXT,
                    latency_ms REAL,
                    hedge_weights_json TEXT,
                    local_conformal_mult REAL DEFAULT 1.0,
                    source_ts TEXT,
                    worst_input_age_seconds REAL,
                    stale_input INTEGER DEFAULT 0,
                    abstain_reason TEXT,
                    PRIMARY KEY (symbol, horizon_key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ci_forecasts (
                    forecast_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    horizon_key TEXT NOT NULL,
                    horizon_steps INTEGER,
                    bar_seconds INTEGER,
                    origin_ts TEXT,
                    target_due_ts TEXT,
                    template_id TEXT,
                    origin_spot REAL,
                    raw_quantiles_json TEXT,
                    cal_quantiles_json TEXT,
                    analog_summary_json TEXT,
                    realized_spot REAL,
                    resolved_at TEXT,
                    pinball_loss REAL,
                    rw_pinball_loss REAL,
                    covered_80 INTEGER,
                    outcome_status TEXT,
                    target_session_date TEXT,
                    matched_mark_ts TEXT,
                    matched_mark_source TEXT,
                    matched_mark_receipt_ts TEXT,
                    checkpoint_sha256 TEXT,
                    artifact_revision TEXT,
                    backend_used TEXT,
                    t0_quantiles_json TEXT,
                    horizon_contract_version TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ci_calibration_state (
                    scope_key TEXT NOT NULL,
                    horizon_key TEXT NOT NULL,
                    updated_at TEXT,
                    conformal_offset_log REAL,
                    resolved_n INTEGER,
                    crps_skill REAL,
                    brier_skill REAL,
                    empirical_coverage_80 REAL,
                    rank_ic REAL,
                    effective_weight REAL,
                    promotion_mode TEXT,
                    PRIMARY KEY (scope_key, horizon_key)
                )
                """
            )
            conn.commit()

    def _collect_dynamic_discovery_tiers(self) -> Tuple[List[str], List[str]]:
        """Splits dynamic discovery option symbols into:
        1. `live_active`: currently active dynamic movers published by `options_worker`
           (`option_discovery.dynamic_discovery_symbols`, `options_health.dynamic_discovery_symbols`,
           and active `discovery_source='dynamic_discovery'` candidates), capped so live dynamic slots
           never crowd out `options_core_universe`.
        2. `historical`: recent 6h `discovery.db:option_research` dynamic tickers and
           `discovery_candidates` fallbacks that fill remaining capacity AFTER `options_core_universe`.
        """
        live_active: List[str] = []
        historical: List[str] = []
        seen_live: set[str] = set()
        seen_all: set[str] = set()

        dyn_slots_cfg = int(self._get_flag('dynamic_discovery_option_slots', 3) or 3)
        live_cap = max(3, min(6, dyn_slots_cfg + 2))

        def _add_live(raw_s: Any) -> None:
            s = str(raw_s or '').strip().upper()
            if not s or s in seen_all:
                return
            seen_all.add(s)
            if len(live_active) < live_cap:
                seen_live.add(s)
                live_active.append(s)
            else:
                historical.append(s)

        def _add_hist(raw_s: Any) -> None:
            s = str(raw_s or '').strip().upper()
            if not s or s in seen_all:
                return
            seen_all.add(s)
            historical.append(s)

        try:
            opt_disc = self.ledger.get('option_discovery') or {}
            if isinstance(opt_disc, dict):
                for s in opt_disc.get('dynamic_discovery_symbols') or []:
                    _add_live(s)
                for c in opt_disc.get('candidates') or []:
                    if isinstance(c, dict) and str(c.get('discovery_source') or '').strip().lower() == 'dynamic_discovery':
                        _add_live(c.get('symbol'))
        except Exception:
            pass

        try:
            opt_h = self.ledger.get('options_health') or {}
            if isinstance(opt_h, dict):
                for s in opt_h.get('dynamic_discovery_symbols') or []:
                    _add_live(s)
        except Exception:
            pass

        try:
            disc_db = self.root / 'database' / 'discovery.db'
            if disc_db.is_file():
                cutoff_dyn = (datetime.now(timezone.utc) - timedelta(hours=6)).isoformat()
                with closing(sqlite3.connect(f'file:{disc_db.as_posix()}?mode=ro', uri=True, timeout=10.0)) as dconn:
                    dconn.execute('PRAGMA busy_timeout=10000;')
                    has_tbl = dconn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='option_research'"
                    ).fetchone()
                    if has_tbl:
                        for (sym_d,) in dconn.execute(
                            "SELECT json_extract(payload, '$.symbol') AS sym "
                            "FROM option_research "
                            "WHERE updated_at >= ? "
                            "  AND LOWER(COALESCE(json_extract(payload, '$.discovery_source'), '')) = 'dynamic_discovery' "
                            "GROUP BY sym "
                            "ORDER BY MAX(updated_at) DESC "
                            "LIMIT 12",
                            (cutoff_dyn,),
                        ).fetchall():
                            _add_hist(sym_d)
        except Exception:
            pass

        if len(seen_all) < 6:
            try:
                dc_state = self.ledger.get('discovery_candidates') or {}
                if isinstance(dc_state, dict):
                    for dc in (dc_state.get('candidates') or [])[:12]:
                        if isinstance(dc, dict) and (dc.get('unusual_options') or dc.get('optionable_hint')):
                            _add_hist(dc.get('symbol'))
                            if len(seen_all) >= 6:
                                break
            except Exception:
                pass

        return live_active, historical

    def _collect_dynamic_discovery_symbols(self) -> List[str]:
        """Reads active + recent dynamic discovery option movers from `control.db` and `discovery.db`."""
        live_dyn, hist_dyn = self._collect_dynamic_discovery_tiers()
        return live_dyn + hist_dyn

    def collect_priority_symbols(self) -> List[str]:
        """
        Collects priority symbols in strict priority order (default cap = 48):
        1. Held option underlyings (`trading_memory.db:options_positions` + `account.option_positions`)
        2. Core benchmarks (`SPY`, `QQQ`)
        3. Held equities (`trading_memory.db:live_positions` + `control.db:protection` + `account.positions`)
        4. Live active dynamic discovery option movers (`control.db:option_discovery` / `options_health`)
        5. Full 36-symbol `options_core_universe` (never starved by stale 6h historical dynamic tickers)
        6. Recent 6h historical dynamic discovery tickers + Top-10 ranked discovery & active catalyst symbols
        """
        held_eq: List[str] = []
        opt_underlyings: List[str] = []
        mem_db = self.root / 'database' / 'trading_memory.db'

        if mem_db.is_file():
            try:
                uri = f"file:{mem_db.as_posix()}?mode=ro"
                with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
                    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                    if 'live_positions' in tables:
                        lp_cols = {r[1] for r in conn.execute('PRAGMA table_info(live_positions)').fetchall()}
                        if 'symbol' in lp_cols and ('shares' in lp_cols or 'quantity' in lp_cols):
                            q_col = 'shares' if 'shares' in lp_cols else 'quantity'
                            ord_sql = ' ORDER BY current_value DESC' if 'current_value' in lp_cols else ''
                            for (sym,) in conn.execute(
                                f'SELECT symbol FROM live_positions WHERE COALESCE({q_col}, 0) > 0{ord_sql}'
                            ).fetchall():
                                if sym:
                                    held_eq.append(str(sym).strip().upper())
                    if 'options_positions' in tables:
                        op_cols = {r[1] for r in conn.execute('PRAGMA table_info(options_positions)').fetchall()}
                        if 'symbol' in op_cols and 'quantity' in op_cols:
                            for (sym,) in conn.execute(
                                'SELECT symbol FROM options_positions WHERE COALESCE(quantity, 0) > 0'
                            ).fetchall():
                                if sym:
                                    opt_underlyings.append(str(sym).strip().upper())
            except Exception:
                pass

        try:
            prot = self.ledger.get('protection') or {}
            if isinstance(prot, dict):
                for sym in prot.keys():
                    if sym:
                        held_eq.append(str(sym).strip().upper())
        except Exception:
            pass

        try:
            acct = self.ledger.get('account') or {}
            if isinstance(acct, dict):
                pos_map = acct.get('positions') or {}
                if isinstance(pos_map, dict):
                    for sym, pdata in pos_map.items():
                        qty = pdata.get('quantity', 0.0) if isinstance(pdata, dict) else pdata
                        if (finite(qty, 0.0) or 0.0) > 0.0 and sym:
                            held_eq.append(str(sym).strip().upper())
                raw_opt = acct.get('option_positions') or {}
                opt_iter = raw_opt.values() if isinstance(raw_opt, dict) else raw_opt
                for p in opt_iter or []:
                    if isinstance(p, dict):
                        osym = p.get('symbol') or p.get('chain_symbol')
                        if osym and (finite(p.get('quantity'), 1.0) or 0.0) > 0.0:
                            opt_underlyings.append(str(osym).strip().upper())
        except Exception:
            pass

        live_dyn_discovery, hist_dyn_discovery = self._collect_dynamic_discovery_tiers()

        tactical_top: List[str] = []
        try:
            for r in self.store.ranked(20):
                s = str(r.get('symbol') or '').strip().upper()
                if s and s not in tactical_top:
                    tactical_top.append(s)
                    if len(tactical_top) >= 10:
                        break
        except Exception:
            pass
        if len(tactical_top) < 10:
            try:
                for c in self.store.active_catalysts():
                    s = str(c.get('symbol') or '').strip().upper()
                    if s and abs(float(c.get('direction') or 0.0)) > 0.05 and s not in tactical_top:
                        tactical_top.append(s)
                        if len(tactical_top) >= 10:
                            break
            except Exception:
                pass

        options_core: List[str] = [
            str(s).strip().upper()
            for s in (self.control.get('options_core_universe') or self.cfg.get('options_core_universe') or [])
            if s
        ]

        ordered = list(
            dict.fromkeys(
                [s for s in opt_underlyings if s]
                + ['SPY', 'QQQ']
                + [s for s in held_eq if s]
                + [s for s in live_dyn_discovery if s]
                + [s for s in options_core if s]
                + [s for s in hist_dyn_discovery if s]
                + tactical_top[:10]
            )
        )
        ctrl_max = int(self.control.get('ci_max_symbols_per_cycle') or 0)
        cfg_max = int(self.cfg.get('ci_max_symbols_per_cycle') or 0)
        if ctrl_max > 0:
            max_syms = max(ctrl_max, cfg_max)
        elif cfg_max > 0 and cfg_max != 40:
            max_syms = cfg_max
        else:
            max_syms = 48
        return ordered[:max_syms]

    def _load_observed_intraday_bars(self, symbols: List[str]) -> Dict[str, List[Dict[str, Any]]]:
        """Resamples local `database/observed/quotes/*.jsonl` ticks into 5-minute OHLCV bars."""
        quotes_root = self.root / 'database' / 'observed' / 'quotes'
        if not quotes_root.is_dir():
            return {}
        sym_set = set(symbols)
        jsonl_files = sorted(quotes_root.rglob('*.jsonl'))[-4:]
        per_sym_ticks: Dict[str, List[Tuple[float, float]]] = {s: [] for s in sym_set}

        for jf in jsonl_files:
            try:
                st = jf.stat()
                key = str(jf)
                cached = self._observed_file_cache.get(key)
                if cached is None or cached[0] != st.st_mtime_ns or cached[1] != st.st_size:
                    parsed_map: Dict[str, List[Tuple[float, float]]] = {}
                    with jf.open('r', encoding='utf-8', errors='ignore') as fh:
                        for line in fh:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                row = json.loads(line)
                            except Exception:
                                continue
                            s = str(row.get('symbol') or '').strip().upper()
                            if not s:
                                continue
                            px = finite(row.get('last')) or finite(row.get('bid')) or finite(row.get('ask'))
                            if px is None or px <= 0.0:
                                continue
                            dt = _parse_iso_utc(row.get('observed_at') or row.get('received_at'))
                            if dt is None:
                                continue
                            parsed_map.setdefault(s, []).append((dt.timestamp(), float(px)))
                    if len(self._observed_file_cache) > 12:
                        self._observed_file_cache.clear()
                    self._observed_file_cache[key] = (st.st_mtime_ns, st.st_size, parsed_map)
                else:
                    parsed_map = cached[2]
                for s in sym_set:
                    if s in parsed_map:
                        per_sym_ticks[s].extend(parsed_map[s])
            except Exception:
                continue

        out: Dict[str, List[Dict[str, Any]]] = {}
        for s, ticks in per_sym_ticks.items():
            if not ticks:
                continue
            ticks.sort(key=lambda t: t[0])
            buckets: Dict[int, List[Tuple[float, float]]] = {}
            for ep, px in ticks:
                b_ep = int(ep // 300) * 300
                buckets.setdefault(b_ep, []).append((ep, px))
            bars = []
            for b_ep in sorted(buckets.keys()):
                items = buckets[b_ep]
                pxs = [p for _, p in items]
                bar_start_iso = datetime.fromtimestamp(b_ep, tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
                bar_end_iso = datetime.fromtimestamp(b_ep + 300, tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
                last_tick_iso = datetime.fromtimestamp(items[-1][0], tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
                bars.append(
                    {
                        'as_of': bar_end_iso,
                        'bar_start_ts': bar_start_iso,
                        'bar_end_ts': bar_end_iso,
                        'last_tick_ts': last_tick_iso,
                        'source_ts': last_tick_iso,
                        'bar_seconds': 300,
                        'open': pxs[0],
                        'high': max(pxs),
                        'low': min(pxs),
                        'close': pxs[-1],
                        'volume': float(len(pxs)),
                        'source': 'observed_quotes',
                    }
                )
            if bars:
                out[s] = bars
        return out

    def _collect_market_inputs_with_meta(
        self, symbols: List[str]
    ) -> Tuple[
        Dict[str, List[Dict[str, Any]]],
        Dict[str, List[Dict[str, Any]]],
        Dict[str, float],
        Dict[str, Optional[str]],
    ]:
        """Loads daily bars, 180s-cached 5m intraday bars (+ observed stream), fresh spot quotes,
        and per-symbol explicit `source_ts` timestamps (R5 & R6)."""
        daily_bars: Dict[str, List[Dict[str, Any]]] = {}
        for s in symbols:
            try:
                hist = self.store.history(s)
                if hist:
                    daily_bars[s] = hist
            except Exception:
                continue

        now_mono = time.monotonic()
        now_utc_dt = datetime.now(timezone.utc)
        now_utc_iso = now_utc_dt.isoformat()
        stale_intra = [
            s for s in symbols if s not in self._intraday_cache or (now_mono - self._intraday_cache[s][0]) > 180.0
        ]
        if stale_intra:
            try:
                b_schemas = getattr(self.broker, 'schemas', {}) or {}
                if 'get_equity_historicals' in b_schemas:
                    intra_start = (now_utc_dt - timedelta(days=7)).strftime('%Y-%m-%dT%H:%M:%SZ')
                    for idx in range(0, len(stale_intra), 10):
                        chunk = stale_intra[idx : idx + 10]
                        res = self.broker.call(
                            'get_equity_historicals',
                            {
                                'symbols': chunk,
                                'interval': '5minute',
                                'bounds': 'extended',
                                'start_time': intra_start,
                            },
                        )
                        fetched_at = time.monotonic()
                        for item in (res.get('results') or []) if isinstance(res, dict) else []:
                            if not isinstance(item, dict) or not item.get('symbol'):
                                continue
                            sym_i = str(item['symbol']).strip().upper()
                            norm_bars = []
                            for b in item.get('bars') or []:
                                if not isinstance(b, dict) or b.get('interpolated') is True:
                                    continue
                                c_px = finite(b.get('close_price') or b.get('close'))
                                if c_px is None or c_px <= 0.0:
                                    continue
                                o_px = finite(b.get('open_price') or b.get('open'), c_px)
                                h_px = finite(b.get('high_price') or b.get('high'), c_px)
                                l_px = finite(b.get('low_price') or b.get('low'), c_px)
                                vol = max(0.0, finite(b.get('volume'), 0.0) or 0.0)
                                raw_start = str(b.get('begins_at') or b.get('bar_start_ts') or b.get('as_of') or '')
                                dt_start = _parse_iso_utc(raw_start)
                                raw_end = b.get('ends_at') or b.get('bar_end_ts')
                                dt_end = _parse_iso_utc(raw_end) if raw_end else (
                                    (dt_start + timedelta(seconds=300)) if dt_start is not None else None
                                )
                                start_iso = dt_start.strftime('%Y-%m-%dT%H:%M:%SZ') if dt_start is not None else raw_start
                                end_iso = dt_end.strftime('%Y-%m-%dT%H:%M:%SZ') if dt_end is not None else raw_start
                                norm_bars.append(
                                    {
                                        'as_of': end_iso,
                                        'begins_at': start_iso,
                                        'bar_start_ts': start_iso,
                                        'bar_end_ts': end_iso,
                                        'source_ts': end_iso,
                                        'bar_seconds': 300,
                                        'open': float(o_px),
                                        'high': float(h_px),
                                        'low': float(l_px),
                                        'close': float(c_px),
                                        'volume': float(vol),
                                        'source': 'broker_5m',
                                    }
                                )
                            if norm_bars:
                                self._intraday_cache[sym_i] = (fetched_at, norm_bars)
            except Exception as exc:
                logging.debug('ci_proto intraday historical fetch skipped: %s', exc)

        obs_intra = self._load_observed_intraday_bars(symbols)
        # Seed continuous 108-session 5-minute OHLCV context underneath live observed/broker bars
        # when `database/intraday_5m_cache.sqlite` is present under `self.root`.
        store_5m_bars: Dict[str, List[Dict[str, Any]]] = {}
        store_5m_p = self.root / 'database' / 'intraday_5m_cache.sqlite'
        if store_5m_p.is_file():
            try:
                st5 = getattr(self, '_intraday_5m_store', None)
                if st5 is None or getattr(st5, 'db_path', None) != store_5m_p:
                    from .intraday_5m_store import Intraday5mStore
                    st5 = Intraday5mStore(store_5m_p, cache_size=512)
                    self._intraday_5m_store = st5
                for s in symbols:
                    b5 = st5.get_bars(s, max_bars=1024, tail=True, as_dicts=True, bar_timestamp_mode='bar_end')
                    if b5:
                        store_5m_bars[s] = b5
            except Exception as exc_5m:
                logging.debug('ci_proto 5m historical context preload skipped: %s', exc_5m)

        intraday_bars: Dict[str, List[Dict[str, Any]]] = {}
        for s in symbols:
            merged_by_ep: Dict[int, Dict[str, Any]] = {}
            for src_bars in (store_5m_bars.get(s, []), obs_intra.get(s, []), (self._intraday_cache.get(s) or (0.0, []))[1]):
                for b in src_bars:
                    dt_end = _parse_iso_utc(b.get('bar_end_ts'))
                    dt_start = _parse_iso_utc(b.get('bar_start_ts') or b.get('begins_at'))
                    if dt_end is None and dt_start is not None:
                        dt_end = dt_start + timedelta(seconds=int(b.get('bar_seconds') or 300))
                    if dt_end is None:
                        dt_end = _parse_iso_utc(b.get('as_of'))
                    if dt_end is None:
                        continue
                    b_ep = int(dt_end.timestamp())
                    norm_b = dict(b)
                    end_iso = dt_end.strftime('%Y-%m-%dT%H:%M:%SZ')
                    norm_b['as_of'] = end_iso
                    norm_b['bar_end_ts'] = end_iso
                    if dt_start is not None:
                        norm_b['bar_start_ts'] = dt_start.strftime('%Y-%m-%dT%H:%M:%SZ')
                    norm_b.setdefault('source_ts', norm_b.get('last_tick_ts') or end_iso)
                    norm_b.setdefault('bar_seconds', 300)
                    merged_by_ep[b_ep] = norm_b
            if merged_by_ep:
                intraday_bars[s] = [merged_by_ep[k] for k in sorted(merged_by_ep.keys())]

        try:
            from .calendar import market_session
            sess_now = market_session()
            is_reg_open = bool(sess_now.get('open')) and not bool(sess_now.get('is_extended'))
        except Exception:
            is_reg_open = True

        spots: Dict[str, float] = {}
        spot_timestamps: Dict[str, Optional[str]] = {}
        cached_acct_spots: Dict[str, Tuple[float, Optional[str]]] = {}
        acct_max_age_s = 120.0 if is_reg_open else 1800.0
        try:
            acct = self.ledger.get('account') or {}
            acct_ts_raw = acct.get('observed_at') or acct.get('as_of') or acct.get('updated_at') if isinstance(acct, dict) else None
            q_map = acct.get('quotes') if isinstance(acct, dict) else {}
            if isinstance(q_map, dict):
                for s in symbols:
                    q = q_map.get(s)
                    if isinstance(q, dict):
                        bid = finite(q.get('bid'))
                        ask = finite(q.get('ask'))
                        last = finite(q.get('last'))
                        px_c = None
                        if bid and ask and bid > 0 and ask >= bid:
                            px_c = float(min(max(last, bid), ask)) if (last and last > 0) else float(0.5 * (bid + ask))
                        elif last and last > 0:
                            px_c = float(last)
                        elif bid and bid > 0:
                            px_c = float(bid)
                        if px_c is not None and px_c > 0.0:
                            q_ts_raw = q.get('observed_at') or q.get('received_at') or q.get('updated_at') or acct_ts_raw
                            q_dt = _parse_iso_utc(q_ts_raw)
                            q_ts_iso = q_dt.isoformat() if q_dt is not None else None
                            cached_acct_spots[s] = (px_c, q_ts_iso)
                            # R6: only accept cached account quote directly when verified fresh!
                            if q_dt is not None and (now_utc_dt - q_dt).total_seconds() <= acct_max_age_s:
                                spots[s] = px_c
                                spot_timestamps[s] = q_ts_iso
        except Exception:
            pass

        missing_q = [s for s in symbols if s not in spots]
        if missing_q:
            q_age = time.monotonic() - self._quote_cache[0]
            if q_age <= 45.0 and self._quote_cache[1]:
                for s in list(missing_q):
                    if s in self._quote_cache[1]:
                        entry = self._quote_cache[1][s]
                        spots[s] = float(entry['spot'])
                        spot_timestamps[s] = entry.get('source_ts')
                        missing_q.remove(s)
            if missing_q:
                try:
                    b_schemas = getattr(self.broker, 'schemas', {}) or {}
                    if 'get_equity_quotes' in b_schemas:
                        fresh_q_cache = dict(self._quote_cache[1])
                        req_list = list(missing_q[:60])
                        for q_off in range(0, len(req_list), 25):
                            q_chunk = req_list[q_off : q_off + 25]
                            q_res = self.broker.call('get_equity_quotes', {'symbols': q_chunk})
                            call_iso = datetime.now(timezone.utc).isoformat()
                            for q_item in (q_res.get('results') or []) if isinstance(q_res, dict) else []:
                                if not isinstance(q_item, dict):
                                    continue
                                q_obj = q_item.get('quote') if isinstance(q_item.get('quote'), dict) else q_item
                                sym_raw = q_obj.get('symbol') or q_item.get('symbol')
                                if sym_raw:
                                    sq = str(sym_raw).strip().upper()
                                    bid_q = finite(q_obj.get('bid_price'))
                                    ask_q = finite(q_obj.get('ask_price'))
                                    mid_q = (0.5 * (bid_q + ask_q)) if (bid_q and ask_q and bid_q > 0 and ask_q >= bid_q) else None
                                    reg_q = finite(q_obj.get('last_trade_price')) or mid_q or bid_q
                                    ext_q = finite(q_obj.get('last_extended_hours_trade_price')) or finite(q_obj.get('last_non_reg_trade_price'))
                                    px_q = (reg_q or ext_q) if is_reg_open else (ext_q or reg_q)
                                    if px_q and px_q > 0.0:
                                        q_obs_raw = (
                                            q_obj.get('updated_at')
                                            or q_obj.get('observed_at')
                                            or q_item.get('observed_at')
                                            or call_iso
                                        )
                                        q_obs_dt = _parse_iso_utc(q_obs_raw)
                                        q_obs_iso = q_obs_dt.isoformat() if q_obs_dt is not None else call_iso
                                        spots[sq] = float(px_q)
                                        spot_timestamps[sq] = q_obs_iso
                                        fresh_q_cache[sq] = {'spot': float(px_q), 'source_ts': q_obs_iso}
                                        if sq in missing_q:
                                            missing_q.remove(sq)
                        self._quote_cache = (time.monotonic(), fresh_q_cache)
                except Exception:
                    pass
            if missing_q:
                try:
                    disc_db_q = self.root / 'database' / 'discovery.db'
                    if disc_db_q.exists():
                        cutoff_sp = (now_utc_dt - timedelta(minutes=20)).isoformat()
                        with closing(sqlite3.connect(f'file:{disc_db_q.as_posix()}?mode=ro', uri=True, timeout=2.0)) as dconn:
                            placeholders = ','.join('?' for _ in missing_q)
                            rows_sp = dconn.execute(
                                f"SELECT json_extract(payload, '$.symbol'), AVG(CAST(json_extract(payload, '$.spot') AS REAL)), MAX(updated_at) "
                                f"FROM option_research WHERE updated_at >= ? AND json_extract(payload, '$.symbol') IN ({placeholders}) "
                                f"GROUP BY json_extract(payload, '$.symbol')",
                                (cutoff_sp, *missing_q),
                            ).fetchall()
                            for sym_sp, avg_sp, max_upd_sp in rows_sp:
                                if sym_sp and avg_sp and float(avg_sp) > 0.0:
                                    s_up = str(sym_sp).strip().upper()
                                    spots[s_up] = float(avg_sp)
                                    upd_dt = _parse_iso_utc(max_upd_sp)
                                    spot_timestamps[s_up] = upd_dt.isoformat() if upd_dt is not None else None
                except Exception:
                    pass

        for s in symbols:
            if s not in spots:
                if s in cached_acct_spots:
                    # Preserve stale cached quote with its TRUE (possibly stale/None) source_ts so engine flags stale_input!
                    spots[s] = cached_acct_spots[s][0]
                    spot_timestamps[s] = cached_acct_spots[s][1]
                elif s in intraday_bars and intraday_bars[s]:
                    last_ib = intraday_bars[s][-1]
                    spots[s] = float(last_ib['close'])
                    spot_timestamps[s] = str(
                        last_ib.get('source_ts') or last_ib.get('last_tick_ts') or last_ib.get('bar_end_ts') or last_ib.get('as_of') or ''
                    ) or None
                elif s in daily_bars and daily_bars[s]:
                    last_db = daily_bars[s][-1]
                    spots[s] = float(last_db['close'])
                    spot_timestamps[s] = str(
                        last_db.get('received_at') or last_db.get('as_of') or ''
                    ) or None

        self._last_spot_timestamps = spot_timestamps
        return daily_bars, intraday_bars, spots, spot_timestamps

    def _collect_market_inputs(
        self, symbols: List[str]
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], Dict[str, float]]:
        """Backward-compatible wrapper returning `(daily_bars, intraday_bars, spots)` while populating `self._last_spot_timestamps`."""
        daily_bars, intraday_bars, spots, _ = self._collect_market_inputs_with_meta(symbols)
        return daily_bars, intraday_bars, spots

    def _maybe_refresh_analog_bank(
        self,
        engine: Any,
        eng_mod: Any,
        daily_bars: Dict[str, List[Dict[str, Any]]],
        intraday_bars: Dict[str, List[Dict[str, Any]]],
        device: str = '',
        is_session_open: Optional[bool] = None,
    ) -> bool:
        stop_flag = self.root / 'logs' / 'graceful_stop.flag'
        if stop_flag.exists():
            return False

        analog_path = self.root / 'database' / 'ci_analog_bank.npz'
        now_mono = time.monotonic()

        if is_session_open is None:
            try:
                from .calendar import market_session

                is_session_open = bool(market_session().get('open', False))
            except Exception:
                is_session_open = True

        deep_enabled = bool(self._get_flag('mamba3_offhours_deep_analog_enabled', True))
        is_deep_offhours = (not bool(is_session_open)) and deep_enabled

        needs_refresh = False
        preserve_daily_rth = False
        _default_deep_daily = 48000 if (self.root / 'database' / 'daily_us_cache.sqlite').is_file() else 32000
        deep_daily_cap = int(self._get_flag('mamba3_offhours_deep_analog_daily_windows', _default_deep_daily) or _default_deep_daily)
        deep_intra_cap = int(self._get_flag('mamba3_offhours_deep_analog_intraday_windows', 48000) or 48000)

        def _count_disk_daily_windows() -> int:
            try:
                cnt_fn = getattr(eng_mod, 'count_analog_bank_windows', None)
                if not (callable(cnt_fn) and inspect.isfunction(cnt_fn)):
                    from .ci_foundation_engine import count_analog_bank_windows as cnt_fn
                return int((cnt_fn(analog_path) or {}).get('daily_windows') or 0)
            except Exception:
                return 0

        if is_deep_offhours:
            deep_interval_sec = float(self._get_flag('mamba3_offhours_deep_analog_interval_seconds', 21600.0) or 21600.0)
            last_deep_mono = float(getattr(self, '_last_deep_analog_refresh_mono', 0.0) or 0.0)
            max_daily_win = deep_daily_cap
            max_intra_win = deep_intra_cap
            if not analog_path.is_file():
                needs_refresh = True
            elif last_deep_mono <= 0.0:
                age_disk = time.time() - analog_path.stat().st_mtime
                disk_daily_n = _count_disk_daily_windows()
                if age_disk >= deep_interval_sec or disk_daily_n < 24000:
                    needs_refresh = True
                else:
                    self._last_deep_analog_refresh_mono = now_mono - max(0.0, age_disk)
                    self._last_analog_refresh_mono = self._last_deep_analog_refresh_mono
            elif (now_mono - last_deep_mono) >= deep_interval_sec:
                needs_refresh = True
        else:
            # P0-5: NEVER overwrite or halve an overnight 32,000-window deep daily bank or 48,000-window 5m intraday bank at 09:30:01 ET!
            refresh_sec = float((getattr(self, 'cfg', None) or {}).get('ci_analog_refresh_seconds', 900.0) or 900.0)
            max_daily_win = deep_daily_cap if deep_enabled else 16000
            max_intra_win = deep_intra_cap if deep_enabled else 6000
            last_mono = float(getattr(self, '_last_analog_refresh_mono', 0.0) or 0.0)
            if not analog_path.is_file():
                needs_refresh = True
            else:
                age_disk = max(0.0, time.time() - analog_path.stat().st_mtime)
                disk_daily_n = _count_disk_daily_windows()
                has_fresh_deep_daily = bool(deep_enabled and disk_daily_n >= 24000 and age_disk < 18.0 * 3600.0)
                if has_fresh_deep_daily:
                    preserve_daily_rth = True
                if last_mono <= 0.0:
                    if age_disk >= refresh_sec:
                        # If a fresh overnight deep bank exists and no intraday bars are ready yet, defer 15m without bell stall
                        if has_fresh_deep_daily and not intraday_bars:
                            self._last_analog_refresh_mono = now_mono
                        else:
                            needs_refresh = True
                    else:
                        self._last_analog_refresh_mono = now_mono - age_disk
                elif (now_mono - last_mono) >= refresh_sec:
                    needs_refresh = True

        if not needs_refresh:
            return False

        disc_db = self.root / 'database' / 'discovery.db'
        engine_on_cuda = str(getattr(engine, 'device', '') or device or '').lower().startswith('cuda')
        deep_priority_syms = self._collect_deep_analog_priority_symbols(daily_bars) if is_deep_offhours else None

        chosen_fn = None
        chosen_supports_scoped_lock = False
        for target in (engine, eng_mod):
            if target is None:
                continue
            for fn_name in (
                'refresh_analog_bank',
                'build_or_refresh_analog_bank',
                'refresh_analog_index',
                'build_analog_bank',
            ):
                fn = getattr(target, fn_name, None)
                if callable(fn):
                    chosen_fn = fn
                    try:
                        chosen_supports_scoped_lock = 'gpu_lock_root' in inspect.signature(fn).parameters
                    except (TypeError, ValueError):
                        chosen_supports_scoped_lock = False
                    break
            if chosen_fn is not None:
                break

        if chosen_fn is not None and chosen_supports_scoped_lock:
            self._emit_progress_heartbeat('analog_bank_refresh', force=True)
            _call_compatible(
                chosen_fn,
                _aliases={
                    'disc_db_path': ('discovery_db_path',),
                    'bank_path': ('analog_bank_path', 'output_path'),
                },
                disc_db_path=disc_db,
                bank_path=analog_path,
                daily_bars=daily_bars,
                intraday_bars=intraday_bars,
                observed_dir=self.root / 'database' / 'observed',
                max_daily_windows=max_daily_win,
                max_intraday_windows=max_intra_win,
                force=True,
                gpu_lock_root=self.root,
                stop_flag_path=stop_flag,
                priority_symbols=deep_priority_syms,
                deep_mode=is_deep_offhours,
                preserve_existing_daily=preserve_daily_rth,
                progress_callback=lambda ph, dn, tot: self._emit_progress_heartbeat(ph, detail=f'{dn}/{tot}'),
            )
            if bool(getattr(engine, '_last_analog_refresh_deferred', False)):
                return False
            refreshed_mono = time.monotonic()
            self._last_analog_refresh_mono = refreshed_mono
            if is_deep_offhours:
                self._last_deep_analog_refresh_mono = refreshed_mono
            return True

        with cuda_gpu_burst_lock(self.root, timeout=90.0, caller='ci_proto_analog') as analog_lock_acq:
            if not analog_lock_acq and engine_on_cuda:
                logging.warning('ci_proto deferred analog bank GPU refresh because cuda_gpu_burst_lock timed out')
                return False
            if chosen_fn is not None:
                _call_compatible(
                    chosen_fn,
                    _aliases={
                        'disc_db_path': ('discovery_db_path',),
                        'bank_path': ('analog_bank_path', 'output_path'),
                    },
                    disc_db_path=disc_db,
                    bank_path=analog_path,
                    daily_bars=daily_bars,
                    intraday_bars=intraday_bars,
                    observed_dir=self.root / 'database' / 'observed',
                    max_daily_windows=max_daily_win,
                    max_intraday_windows=max_intra_win,
                    force=True,
                    stop_flag_path=stop_flag,
                    priority_symbols=deep_priority_syms,
                    deep_mode=is_deep_offhours,
                    preserve_existing_daily=preserve_daily_rth,
                )
                refreshed_mono = time.monotonic()
                self._last_analog_refresh_mono = refreshed_mono
                if is_deep_offhours:
                    self._last_deep_analog_refresh_mono = refreshed_mono
                return True

            idx_cls = getattr(eng_mod, 'CrossTickerAnalogIndex', None)
            if isinstance(idx_cls, type):
                for build_m in ('from_databases', 'build_from_discovery_db', 'build'):
                    bm = getattr(idx_cls, build_m, None)
                    if callable(bm):
                        idx_inst = _call_compatible(
                            bm,
                            _aliases={
                                'disc_db_path': ('discovery_db_path',),
                                'bank_path': ('analog_bank_path', 'output_path'),
                            },
                            disc_db_path=disc_db,
                            bank_path=analog_path,
                            daily_bars=daily_bars,
                            intraday_bars=intraday_bars,
                            observed_dir=self.root / 'database' / 'observed',
                        )
                        save_fn = getattr(idx_inst, 'save', None)
                        if callable(save_fn):
                            save_fn(analog_path)
                        if engine is not None and hasattr(engine, 'analog_index'):
                            engine.analog_index = idx_inst
                        refreshed_mono = time.monotonic()
                        self._last_analog_refresh_mono = refreshed_mono
                        if is_deep_offhours:
                            self._last_deep_analog_refresh_mono = refreshed_mono
                        return True
        return False

    def _maybe_train_mamba3_residual_adapter(
        self,
        eng_mod: Any,
        mem_db_path: Path,
        device: str = '',
        is_session_open: bool = False,
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Off-hours DS-3 hook: trains and walk-forward validates sidecar Mamba-3 residual quantile adapters,
        persisting audit telemetry to `control.db:state['mamba3_adapter_status']` (throttled every 3600s)."""
        if is_session_open:
            return None
        if not bool(self._get_flag('mamba3_residual_adapter_enabled', True)):
            return None
        stop_flag = self.root / 'logs' / 'graceful_stop.flag'
        if stop_flag.exists():
            return None

        refresh_sec = float(self._get_flag('mamba3_adapter_refresh_seconds', 3600.0) or 3600.0)
        now_mono = time.monotonic()
        last_mono = float(getattr(self, '_last_adapter_train_mono', 0.0) or 0.0)
        if not force:
            if last_mono > 0.0 and (now_mono - last_mono) < refresh_sec:
                return None
            if last_mono <= 0.0:
                try:
                    existing_st = self.ledger.get('mamba3_adapter_status')
                    if isinstance(existing_st, dict) and existing_st.get('updated_at'):
                        upd_dt = _parse_iso_utc(existing_st.get('updated_at'))
                        if upd_dt is not None:
                            age_s = (datetime.now(timezone.utc) - upd_dt).total_seconds()
                            if 0.0 <= age_s < refresh_sec:
                                self._last_adapter_train_mono = now_mono - age_s
                                return None
                except Exception:
                    pass

        fit_fn = getattr(eng_mod, 'fit_and_promote_mamba3_residual_adapter', None)
        if not (callable(fit_fn) and inspect.isfunction(fit_fn)):
            return None

        adapter_path = self.root / 'models' / 'ci-proto' / 'adapters' / 'quantile_residual_adapter.npz'
        analog_bank_path = self.root / 'database' / 'ci_analog_bank.npz'
        min_gain = float(self._get_flag('mamba3_adapter_min_oos_crps_gain', 0.010) or 0.010)
        gpu_frac = float((getattr(self, 'cfg', None) or {}).get('ci_gpu_memory_fraction', 0.18) or 0.18)

        status = fit_fn(
            mem_db_path=mem_db_path,
            adapter_path=adapter_path,
            min_gain=min_gain,
            max_brier_degradation=0.001,
            min_oos_rows=120,
            device=device or 'auto',
            gpu_lock_root=self.root,
            stop_flag_path=stop_flag,
            analog_bank_path=analog_bank_path,
            gpu_memory_fraction=gpu_frac,
        )
        if isinstance(status, dict) and not status.get('aborted_by_stop'):
            try:
                self.ledger.set('mamba3_adapter_status', status)
            except Exception as exc:
                logging.warning('ci_proto failed to persist mamba3_adapter_status: %s', exc)
            self._last_adapter_train_mono = time.monotonic()
            return status
        return None

    def _maybe_compute_open_gap_distributions(
        self,
        eng_mod: Any,
        disc_db_path: Path,
        symbols: List[str],
        spots: Dict[str, float],
        daily_bars: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        is_session_open: bool = False,
        force: bool = False,
    ) -> Optional[Dict[str, Dict[str, Any]]]:
        """Off-hours DS-3 hook: computes gap-conditional next-open distributions for priority symbols and
        persists to `control.db:state['ci_open_gap_distributions']` (throttled to every 1800s)."""
        if is_session_open or not symbols:
            return None
        stop_flag = self.root / 'logs' / 'graceful_stop.flag'
        if stop_flag.exists():
            return None

        gap_fn = getattr(eng_mod, 'compute_open_gap_distributions', None)
        if not (callable(gap_fn) and inspect.isfunction(gap_fn)):
            return None

        refresh_sec = float(self._get_flag('ci_open_gap_refresh_seconds', 1800.0) or 1800.0)
        now_mono = time.monotonic()
        last_mono = float(getattr(self, '_last_open_gap_refresh_mono', 0.0) or 0.0)

        dossier_ts = ''
        dossiers_obj: Optional[Dict[str, Any]] = None
        try:
            raw_dos = self.ledger.get('weekend_symbol_dossiers')
            if isinstance(raw_dos, dict):
                dossiers_obj = raw_dos
                # P2-11: Use last_content_changed_at when present so no-op LLM cycles do not trigger 2m open-gap churn
                if 'last_content_changed_at' in raw_dos:
                    dossier_ts = str(raw_dos.get('last_content_changed_at') or '')
                else:
                    dossier_ts = str(raw_dos.get('updated_at') or '')
                if not dossier_ts and 'last_content_changed_at' not in raw_dos:
                    inner = raw_dos.get('dossiers') if isinstance(raw_dos.get('dossiers'), dict) else raw_dos
                    ts_vals = [str(v.get('updated_at') or '') for v in inner.values() if isinstance(v, dict)]
                    dossier_ts = max(ts_vals) if ts_vals else ''
        except Exception:
            dossiers_obj = None

        dossier_changed = bool(dossier_ts and dossier_ts != str(getattr(self, '_last_open_gap_dossier_ts', '') or ''))
        if not force:
            if last_mono > 0.0:
                elapsed = now_mono - last_mono
                if elapsed < refresh_sec and not (dossier_changed and elapsed >= 120.0):
                    return None
            else:
                try:
                    existing_gaps = self.ledger.get('ci_open_gap_distributions')
                    if isinstance(existing_gaps, dict) and len(existing_gaps) >= max(1, min(len(symbols), 10)):
                        sample_v = next((v for v in existing_gaps.values() if isinstance(v, dict)), None)
                        upd_dt = _parse_iso_utc(sample_v.get('updated_at')) if sample_v else None
                        if upd_dt is not None and not dossier_changed:
                            age_s = (datetime.now(timezone.utc) - upd_dt).total_seconds()
                            if 0.0 <= age_s < refresh_sec:
                                self._last_open_gap_refresh_mono = now_mono - age_s
                                self._last_open_gap_dossier_ts = dossier_ts
                                return None
                except Exception:
                    pass

        dists = gap_fn(
            disc_db_path=disc_db_path,
            symbols=symbols,
            control_db_path=self.root / 'database' / 'control.db',
            dossiers=dossiers_obj,
            daily_bars=daily_bars,
            spots=spots,
            lookback_days=730,
        )
        if isinstance(dists, dict) and dists:
            try:
                self.ledger.set('ci_open_gap_distributions', dists)
            except Exception as exc:
                logging.warning('ci_proto failed to persist ci_open_gap_distributions: %s', exc)
            self._last_open_gap_refresh_mono = time.monotonic()
            self._last_open_gap_dossier_ts = dossier_ts
            return dists
        return None

    def _grade_matured_forecasts_fallback(
        self,
        mem_db_path: Path,
        eng_mod: Any,
        spots: Dict[str, float],
        daily_bars: Dict[str, List[Dict[str, Any]]],
        intraday_bars: Dict[str, List[Dict[str, Any]]],
        *,
        spot_timestamps: Optional[Dict[str, Any]] = None,
        now_utc: Optional[datetime] = None,
    ) -> int:
        """Fallback online conformal / pinball grader for matured `ci_forecasts` rows.

        Finding #13 strict mark invariants:
          - Requires an explicit timestamp (`spot_timestamps[sym]`) on ANY spot mark used for grading;
            an untimestamped spot supplied at 16:01 MUST NOT grade a 16:00 intraday target.
          - Intraday marks MUST satisfy `0 <= due_dt - spot_ts <= 90s` (never future after maturity!).
          - Daily marks MUST be official regular-session close bars OR timestamped quotes strictly
            within `<= 2m` (120s) of NYSE regular close — rejecting after-hours spots (e.g., 23:29 UTC).
        """
        if not mem_db_path.is_file():
            return 0
        now_dt = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        compute_eff_w = getattr(eng_mod, 'compute_effective_weight', None)
        contract_ver = str(getattr(eng_mod, 'CI_HORIZON_CONTRACT_VERSION', 'v2_nyse_sessions_causal_mark'))
        quant_levels = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
        resolved_count = 0

        from .calendar import get_nyse_early_close_time
        from datetime import time as dt_time

        def _reg_close_utc(sess_d):
            ct = get_nyse_early_close_time(sess_d) or dt_time(16, 0)
            return datetime.combine(sess_d, ct, tzinfo=_NY_TZ).astimezone(timezone.utc)

        def _in_daily_close_win(dt_val: Optional[datetime], sess_d) -> bool:
            if dt_val is None:
                return False
            dt_u = dt_val.astimezone(timezone.utc) if dt_val.tzinfo is not None else dt_val.replace(tzinfo=timezone.utc)
            if dt_u.astimezone(_NY_TZ).date() != sess_d:
                return False
            return abs((dt_u - _reg_close_utc(sess_d)).total_seconds()) <= 120.0

        spot_ts_u: Dict[str, Optional[datetime]] = {}
        raw_st_map = spot_timestamps if isinstance(spot_timestamps, dict) else dict(getattr(self, '_last_spot_timestamps', None) or {})
        for k_ts, v_ts in raw_st_map.items():
            raw_v = v_ts.get('source_ts') or v_ts.get('observed_at') if isinstance(v_ts, dict) else v_ts
            spot_ts_u[str(k_ts).upper()] = _parse_iso_utc(raw_v)

        with closing(sqlite3.connect(str(mem_db_path), timeout=30.0)) as conn:
            conn.execute('PRAGMA busy_timeout=30000;')
            fc_cols = {r[1] for r in conn.execute('PRAGMA table_info(ci_forecasts)').fetchall()}
            for col_n, col_d in (
                ('outcome_status', 'TEXT'),
                ('matched_mark_ts', 'TEXT'),
                ('matched_mark_source', 'TEXT'),
                ('matched_mark_receipt_ts', 'TEXT'),
                ('horizon_contract_version', 'TEXT'),
            ):
                if col_n not in fc_cols:
                    conn.execute(f'ALTER TABLE ci_forecasts ADD COLUMN {col_n} {col_d}')
            due_rows = conn.execute(
                """
                SELECT forecast_id, symbol, horizon_key, horizon_steps, origin_ts, target_due_ts,
                       origin_spot, cal_quantiles_json, raw_quantiles_json
                FROM ci_forecasts
                WHERE resolved_at IS NULL AND target_due_ts IS NOT NULL
                  AND COALESCE(outcome_status, 'pending') = 'pending'
                  AND REPLACE(REPLACE(target_due_ts, ' ', 'T'), 'Z', '+00:00') <= ?
                ORDER BY target_due_ts ASC LIMIT 200
                """,
                (now_iso,),
            ).fetchall()
            if not due_rows:
                return 0

            touched_horizons = set()
            match_bar_fn = getattr(eng_mod, '_match_realized_bar_price', None)
            is_legacy_daily_fn = getattr(eng_mod, '_is_daily_calendar_day_legacy_row', None)
            for fid, sym, h_key, h_steps, orig_ts, due_ts, orig_spot, cal_q_str, raw_q_str in due_rows:
                sym_u = str(sym).upper()
                is_intra = 'intra' in str(h_key)
                due_dt = _parse_iso_utc(due_ts)
                orig_dt = _parse_iso_utc(orig_ts)
                if due_dt is None or now_dt < due_dt:
                    continue
                due_sess_d = due_dt.astimezone(_NY_TZ).date()
                bars_src = intraday_bars.get(sym) or intraday_bars.get(sym_u) if is_intra else (daily_bars.get(sym) or daily_bars.get(sym_u))
                realized = None
                matched_mark_ts = None
                matched_mark_src = None
                if callable(match_bar_fn) and bars_src:
                    m_res = match_bar_fn(
                        bars_src,
                        due_dt=due_dt,
                        orig_dt=orig_dt,
                        is_intraday=is_intra,
                        max_intraday_tolerance_s=90.0,
                        max_daily_trading_days=0,
                        return_meta=True,
                    )
                    if isinstance(m_res, tuple) and len(m_res) >= 3:
                        realized, matched_mark_ts, matched_mark_src = m_res[0], m_res[1], m_res[2]
                    else:
                        realized = m_res
                elif bars_src:
                    max_tol = 90.0 if is_intra else 120.0
                    best_diff = None
                    for b in bars_src:
                        b_dt = _parse_iso_utc(b.get('bar_end_ts') or b.get('as_of'))
                        px_b = finite(b.get('close'))
                        if b_dt is None or px_b is None or px_b <= 0.0:
                            continue
                        if is_intra:
                            if b_dt > due_dt:
                                continue
                            d_s = (due_dt - b_dt).total_seconds()
                            if 0.0 <= d_s <= max_tol and (best_diff is None or d_s < best_diff):
                                best_diff = d_s
                                realized = float(px_b)
                                matched_mark_ts = b_dt.isoformat()
                                matched_mark_src = str(b.get('source') or 'intraday_bar')
                        else:
                            is_date_only = (b_dt.hour == 0 and b_dt.minute == 0 and b_dt.second == 0)
                            b_d = b_dt.date() if is_date_only else b_dt.astimezone(_NY_TZ).date()
                            if b_d == due_sess_d and (is_date_only or _in_daily_close_win(b_dt, due_sess_d)):
                                realized = float(px_b)
                                matched_mark_ts = _reg_close_utc(b_d).isoformat() if is_date_only else b_dt.isoformat()
                                matched_mark_src = str(b.get('source') or 'daily_bar')
                                break
                due_age_s = (now_dt - due_dt).total_seconds()
                if (realized is None or realized <= 0.0) and due_age_s >= 0.0:
                    cand_sp = finite(spots.get(sym) if sym in spots else spots.get(sym_u))
                    sp_dt = spot_ts_u.get(sym_u)
                    # Finding #13: explicit timestamp REQUIRED; NEVER accept untimestamped spot or post-maturity/after-hours mark!
                    if cand_sp is not None and cand_sp > 0.0 and sp_dt is not None:
                        if is_intra:
                            sp_diff_s = (due_dt - sp_dt).total_seconds()
                            if 0.0 <= sp_diff_s <= 90.0:
                                realized = float(cand_sp)
                                matched_mark_ts = sp_dt.isoformat()
                                matched_mark_src = 'live_spot_quote'
                        else:
                            if _in_daily_close_win(sp_dt, due_sess_d):
                                realized = float(cand_sp)
                                matched_mark_ts = sp_dt.isoformat()
                                matched_mark_src = 'daily_spot_regular_close_window'
                if realized is None or realized <= 0.0:
                    max_exp = (86400.0 * 2.0) if is_intra else (86400.0 * 14.0)
                    if due_age_s > max_exp:
                        conn.execute(
                            "UPDATE ci_forecasts SET resolved_at=?, outcome_status='expired' WHERE forecast_id=?",
                            (now_iso, fid),
                        )
                    continue
                orig_px = finite(orig_spot, realized) or realized
                try:
                    q_obj = json.loads(cal_q_str or raw_q_str or '{}')
                except Exception:
                    q_obj = {}
                if isinstance(q_obj, dict):
                    q_vals = [
                        finite(q_obj.get(f'q{int(tau * 100)}') or q_obj.get(str(tau)), orig_px) or orig_px
                        for tau in quant_levels
                    ]
                elif isinstance(q_obj, list) and len(q_obj) == 9:
                    q_vals = [finite(v, orig_px) or orig_px for v in q_obj]
                else:
                    q_vals = [orig_px] * 9

                losses = []
                for tau, q_hat in zip(quant_levels, q_vals):
                    diff = realized - q_hat
                    losses.append(tau * diff if diff >= 0.0 else (tau - 1.0) * diff)
                pinball = float(sum(losses) / len(losses)) / max(orig_px, 1e-6)
                rw_diff = realized - orig_px
                rw_losses = [tau * rw_diff if rw_diff >= 0.0 else (tau - 1.0) * rw_diff for tau in quant_levels]
                rw_pinball = float(sum(rw_losses) / len(rw_losses)) / max(orig_px, 1e-6)
                covered = 1 if (q_vals[0] <= realized <= q_vals[-1]) else 0

                is_leg_daily = bool(callable(is_legacy_daily_fn) and is_legacy_daily_fn(orig_ts, due_ts, h_key, h_steps))
                row_status = 'legacy_scored' if is_leg_daily else 'scored'
                row_cv = 'legacy_calendar_5d' if is_leg_daily else contract_ver

                conn.execute(
                    """
                    UPDATE ci_forecasts
                    SET realized_spot=?, resolved_at=?, pinball_loss=?, rw_pinball_loss=?, covered_80=?,
                        outcome_status=?, matched_mark_ts=?, matched_mark_source=?,
                        matched_mark_receipt_ts=?, horizon_contract_version=?
                    WHERE forecast_id=?
                    """,
                    (
                        float(realized), now_iso, pinball, rw_pinball, covered,
                        row_status, matched_mark_ts, matched_mark_src,
                        now_iso, row_cv, fid,
                    ),
                )
                if row_status == 'scored':
                    touched_horizons.add(str(h_key))
                resolved_count += 1

            for h_key in touched_horizons:
                stats_rows = conn.execute(
                    """
                    SELECT pinball_loss, rw_pinball_loss, covered_80, origin_spot, realized_spot, cal_quantiles_json
                    FROM ci_forecasts
                    WHERE horizon_key=? AND resolved_at IS NOT NULL
                      AND outcome_status = 'scored'
                      AND target_due_ts IS NOT NULL AND TRIM(target_due_ts) != ''
                      AND matched_mark_ts IS NOT NULL AND TRIM(matched_mark_ts) != ''
                      AND horizon_contract_version = ?
                      AND pinball_loss IS NOT NULL AND rw_pinball_loss IS NOT NULL
                      AND realized_spot IS NOT NULL AND realized_spot > 0 AND covered_80 IS NOT NULL
                      AND REPLACE(REPLACE(resolved_at, ' ', 'T'), 'Z', '+00:00')
                          >= REPLACE(REPLACE(target_due_ts, ' ', 'T'), 'Z', '+00:00')
                    ORDER BY origin_ts DESC, resolved_at DESC LIMIT 250
                    """,
                    (h_key, contract_ver),
                ).fetchall()
                n_res = len(stats_rows)
                if n_res == 0:
                    continue
                mean_pb = sum(float(r[0] or 0.0) for r in stats_rows) / n_res
                mean_rw = sum(float(r[1] or 0.0) for r in stats_rows) / n_res
                crps_skill = (mean_rw - mean_pb) / max(mean_rw, 1e-8) if mean_rw > 0 else 0.0
                cov_80 = sum(int(r[2] or 0) for r in stats_rows) / n_res

                brier_mod = 0.0
                brier_clim = 0.25
                for _, _, _, o_s, r_s, cq_s in stats_rows:
                    up = 1.0 if float(r_s or 0.0) > float(o_s or 0.0) else 0.0
                    try:
                        cq = json.loads(cq_s or '{}')
                        q50_v = float(cq.get('q50') if isinstance(cq, dict) else (cq[4] if isinstance(cq, list) and len(cq) >= 5 else o_s))
                    except Exception:
                        q50_v = float(o_s or 0.0)
                    p_up = 0.60 if q50_v > float(o_s or 0.0) else (0.40 if q50_v < float(o_s or 0.0) else 0.50)
                    brier_mod += (p_up - up) ** 2
                brier_mod /= n_res
                brier_skill = (brier_clim - brier_mod) / brier_clim

                prev = conn.execute(
                    "SELECT conformal_offset_log FROM ci_calibration_state WHERE scope_key='GLOBAL' AND horizon_key=?",
                    (h_key,),
                ).fetchone()
                prev_off = float(prev[0] or 0.0) if prev else 0.0
                # ACI step (target 0.80, gamma=0.03): miss (err=1.0) widens offset (+0.80*gamma), hit tightens (-0.20*gamma)
                last_cov = float(stats_rows[0][2] or 0)
                new_off = max(-0.60, min(1.40, prev_off + 0.03 * ((1.0 - last_cov) - 0.20)))

                if callable(compute_eff_w):
                    eff_w = float(compute_eff_w(crps_skill, brier_skill, cov_80, n_res))
                else:
                    if crps_skill > 0.005 and abs(cov_80 - 0.80) <= 0.10 and n_res >= 30:
                        eff_w = min(1.0, max(0.05, crps_skill / 0.08)) * min(1.0, n_res / 60.0)
                    else:
                        eff_w = 0.0
                promo = 'CALIBRATED_LIVE' if eff_w > 0.0 else 'SHADOW'
                conn.execute(
                    """
                    INSERT OR REPLACE INTO ci_calibration_state (
                        scope_key, horizon_key, updated_at, conformal_offset_log, resolved_n,
                        crps_skill, brier_skill, empirical_coverage_80, rank_ic, effective_weight, promotion_mode
                    ) VALUES ('GLOBAL', ?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT rank_ic FROM ci_calibration_state WHERE scope_key='GLOBAL' AND horizon_key=?), 0.0), ?, ?)
                    """,
                    (h_key, now_iso, new_off, n_res, crps_skill, brier_skill, cov_80, h_key, eff_w, promo),
                )
            conn.commit()
        return resolved_count

    def _persist_signal_dict(self, mem_db_path: Path, sym: str, horizon_key: str, payload: Dict[str, Any]) -> None:
        """Persists a per-(symbol, horizon_key) signal dict into `ci_tactical_signals` & `ci_forecasts`."""
        if not isinstance(payload, dict):
            return
        now_iso = str(payload.get('as_of') or utcnow())
        spot = float(finite(payload.get('spot'), 0.0) or 0.0)
        if spot <= 0.0:
            return
        qs = [float(finite(payload.get(f'q{k}'), spot) or spot) for k in (10, 20, 30, 40, 50, 60, 70, 80, 90)]
        up_span = max(qs[8] - qs[4], 1e-6)
        dn_span = max(qs[4] - qs[0], 1e-6)
        skew = float(finite(payload.get('quantile_skew_ratio'), up_span / dn_span) or (up_span / dn_span))
        analog_matches = payload.get('analog_top_matches_json')
        if analog_matches is None and 'analog_top_matches' in payload:
            analog_matches = json.dumps(payload.get('analog_top_matches') or [])
        elif not isinstance(analog_matches, str):
            analog_matches = json.dumps(analog_matches or [])

        with closing(sqlite3.connect(str(mem_db_path), timeout=30.0)) as conn:
            conn.execute('PRAGMA busy_timeout=30000;')
            conn.execute(
                """
                INSERT OR REPLACE INTO ci_tactical_signals (
                    symbol, horizon_key, as_of, template_id, spot,
                    q10, q20, q30, q40, q50, q60, q70, q80, q90,
                    vol_current, vol_q10, vol_q50, vol_q90,
                    quantile_skew_ratio, continuation_prob, short_dip_prob, q30_short, q50_short,
                    analog_n, analog_win_rate, analog_median_ret, analog_mfe_p75, analog_mae_p25,
                    analog_top_matches_json, crps_skill, brier_skill, empirical_coverage_80,
                    resolved_n, effective_weight, promotion_mode, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sym,
                    horizon_key,
                    now_iso,
                    str(payload.get('template_id') or 'T4'),
                    spot,
                    *qs,
                    finite(payload.get('vol_current'), 0.30),
                    finite(payload.get('vol_q10'), 0.20),
                    finite(payload.get('vol_q50'), 0.30),
                    finite(payload.get('vol_q90'), 0.45),
                    skew,
                    finite(payload.get('continuation_prob'), 0.50),
                    finite(payload.get('short_dip_prob'), 0.50),
                    finite(payload.get('q30_short'), qs[2]),
                    finite(payload.get('q50_short'), qs[4]),
                    int(payload.get('analog_n') or 0),
                    finite(payload.get('analog_win_rate'), 0.50),
                    finite(payload.get('analog_median_ret'), 0.0),
                    finite(payload.get('analog_mfe_p75'), 0.0),
                    finite(payload.get('analog_mae_p25'), 0.0),
                    analog_matches,
                    finite(payload.get('crps_skill'), 0.0),
                    finite(payload.get('brier_skill'), 0.0),
                    finite(payload.get('empirical_coverage_80'), 0.80),
                    int(payload.get('resolved_n') or 0),
                    float(finite(payload.get('effective_weight'), 0.0) or 0.0),
                    str(payload.get('promotion_mode') or 'SHADOW'),
                    finite(payload.get('latency_ms'), 0.0),
                ),
            )
            hz_step_map = {
                'intraday_30m': (6, 300),
                'intraday_1h': (12, 300),
                'intraday_2h': (24, 300),
            }
            h_steps, b_secs = hz_step_map.get(horizon_key, (5, 86400))
            now_dt = _parse_iso_utc(now_iso) or datetime.now(timezone.utc)
            bucket_tag = now_dt.strftime('%Y%m%dT%H%M') if horizon_key.startswith('intraday') else now_dt.strftime('%Y%m%d')
            fid = f"{sym}:{horizon_key}:{bucket_tag}"
            if horizon_key.startswith('intraday'):
                due_dt = now_dt + timedelta(seconds=h_steps * b_secs)
                target_sess_str = due_dt.astimezone(_NY_TZ).date().isoformat()
            else:
                # R5 fix: advance daily horizons strictly by NYSE trading sessions via calendar, NEVER calendar days!
                due_dt, target_sess_str = _advance_nyse_sessions_utc(now_dt, h_steps)
            due_iso = due_dt.isoformat()
            q_map = {f'q{k}': v for k, v in zip((10, 20, 30, 40, 50, 60, 70, 80, 90), qs)}
            t0_q_val = payload.get('t0_quantiles')
            t0_q_json = json.dumps(t0_q_val) if isinstance(t0_q_val, list) and len(t0_q_val) == 9 else None
            fc_cols = {r[1] for r in conn.execute('PRAGMA table_info(ci_forecasts)').fetchall()}
            if 'outcome_status' in fc_cols and 'target_session_date' in fc_cols:
                has_hcv = 'horizon_contract_version' in fc_cols
                hcv_col = ', horizon_contract_version' if has_hcv else ''
                hcv_ph = ', ?' if has_hcv else ''
                ins_params = [
                    fid,
                    sym,
                    horizon_key,
                    h_steps,
                    b_secs,
                    now_iso,
                    due_iso,
                    str(payload.get('template_id') or 'T4'),
                    spot,
                    json.dumps(payload.get('raw_quantiles') or q_map),
                    json.dumps(q_map),
                    json.dumps(
                        {
                            'analog_n': int(payload.get('analog_n') or 0),
                            'analog_win_rate': finite(payload.get('analog_win_rate'), 0.50),
                            'analog_median_ret': finite(payload.get('analog_median_ret'), 0.0),
                            't0_quantiles': t0_q_val if isinstance(t0_q_val, list) else None,
                        }
                    ),
                    target_sess_str,
                    payload.get('checkpoint_sha256'),
                    payload.get('artifact_revision'),
                    payload.get('backend_used'),
                    t0_q_json,
                ]
                if has_hcv:
                    ins_params.append('v2_nyse_sessions_causal_mark')
                conn.execute(
                    f"""
                    INSERT OR IGNORE INTO ci_forecasts (
                        forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                        origin_ts, target_due_ts, template_id, origin_spot,
                        raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                        realized_spot, resolved_at, pinball_loss, rw_pinball_loss, covered_80,
                        outcome_status, target_session_date,
                        checkpoint_sha256, artifact_revision, backend_used, t0_quantiles_json{hcv_col}
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, 'pending', ?, ?, ?, ?, ?{hcv_ph})
                    """,
                    tuple(ins_params),
                )
            else:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO ci_forecasts (
                        forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                        origin_ts, target_due_ts, template_id, origin_spot,
                        raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                        realized_spot, resolved_at, pinball_loss, rw_pinball_loss, covered_80
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL)
                    """,
                    (
                        fid,
                        sym,
                        horizon_key,
                        h_steps,
                        b_secs,
                        now_iso,
                        due_iso,
                        str(payload.get('template_id') or 'T4'),
                        spot,
                        json.dumps(payload.get('raw_quantiles') or q_map),
                        json.dumps(q_map),
                        json.dumps(
                            {
                                'analog_n': int(payload.get('analog_n') or 0),
                                'analog_win_rate': finite(payload.get('analog_win_rate'), 0.50),
                                'analog_median_ret': finite(payload.get('analog_median_ret'), 0.0),
                            }
                        ),
                    ),
                )
            conn.commit()

    def cycle(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        device, torch_mod = self._apply_cuda_memory_cap()
        mem_db_path = self.root / 'database' / 'trading_memory.db'
        disc_db_path = self.root / 'database' / 'discovery.db'
        analog_bank_path = self.root / 'database' / 'ci_analog_bank.npz'

        engine, eng_mod = self._get_or_create_engine(device=device)
        self._ensure_fallback_schema(mem_db_path, eng_mod)
        if engine is not None and hasattr(engine, 'residual_adapter_enabled'):
            try:
                engine.residual_adapter_enabled = bool(self._get_flag('mamba3_residual_adapter_enabled', True))
            except Exception:
                pass

        is_session_open = True
        try:
            from .calendar import market_session

            is_session_open = bool(market_session().get('open', False))
        except Exception:
            is_session_open = True

        symbols = self.collect_priority_symbols()
        daily_bars, intraday_bars, spots = self._collect_market_inputs(symbols)
        spot_timestamps = dict(getattr(self, '_last_spot_timestamps', None) or {})
        analog_refreshed = False
        try:
            analog_refreshed = self._maybe_refresh_analog_bank(
                engine,
                eng_mod,
                daily_bars,
                intraday_bars,
                device=device,
                is_session_open=is_session_open,
            )
        except TypeError:
            try:
                analog_refreshed = self._maybe_refresh_analog_bank(engine, eng_mod, daily_bars, intraday_bars, device=device)
            except TypeError:
                try:
                    analog_refreshed = self._maybe_refresh_analog_bank(engine, eng_mod, daily_bars, intraday_bars)
                except Exception as exc:
                    logging.warning('ci_proto analog bank refresh warning: %s', exc)
            except Exception as exc:
                logging.warning('ci_proto analog bank refresh warning: %s', exc)
        except Exception as exc:
            logging.warning('ci_proto analog bank refresh warning: %s', exc)

        # 1. Grade matured ci_forecasts rows & update online conformal / CRPS calibration state
        graded_by_engine = False
        for target in (engine, eng_mod):
            if target is None:
                continue
            for grade_name in (
                'grade_matured_forecasts',
                'resolve_matured_forecasts',
                'update_calibration_from_matured',
                'reconcile_forecasts',
            ):
                gfn = getattr(target, grade_name, None)
                if callable(gfn):
                    try:
                        _call_compatible(
                            gfn,
                            _aliases={
                                'spots': ('spot_map',),
                                'disc_db_path': ('discovery_db_path',),
                            },
                            mem_db_path=mem_db_path,
                            disc_db_path=disc_db_path,
                            spots=spots,
                            spot_timestamps=spot_timestamps,
                            daily_bars=daily_bars,
                            intraday_bars=intraday_bars,
                            now_utc=datetime.now(timezone.utc),
                            enforce_rth_intraday=True,
                        )
                        graded_by_engine = True
                    except Exception as exc:
                        logging.warning('ci_proto forecast grading warning (%s): %s', grade_name, exc)
                    break
            if graded_by_engine:
                break
        if not graded_by_engine:
            try:
                self._grade_matured_forecasts_fallback(
                    mem_db_path,
                    eng_mod,
                    spots,
                    daily_bars,
                    intraday_bars,
                    spot_timestamps=spot_timestamps,
                    now_utc=datetime.now(timezone.utc),
                )
            except Exception as exc:
                logging.warning('ci_proto fallback forecast grading warning: %s', exc)

        # 1b. Off-hours DS-3 training & analytics: Purged Walk-Forward Residual Quantile Adapter + Open-Gap Dists
        adapter_status: Optional[Dict[str, Any]] = None
        open_gap_dists: Optional[Dict[str, Dict[str, Any]]] = None
        if not is_session_open:
            self._emit_progress_heartbeat('offhours_adapter_train')
            try:
                adapter_status = self._maybe_train_mamba3_residual_adapter(
                    eng_mod,
                    mem_db_path,
                    device=device,
                    is_session_open=is_session_open,
                )
            except Exception as exc:
                logging.warning('ci_proto residual adapter training warning: %s', exc)
            self._emit_progress_heartbeat('offhours_open_gap_dists')
            try:
                open_gap_dists = self._maybe_compute_open_gap_distributions(
                    eng_mod,
                    disc_db_path,
                    symbols,
                    spots,
                    daily_bars=daily_bars,
                    is_session_open=is_session_open,
                )
            except Exception as exc:
                logging.warning('ci_proto open-gap distribution warning: %s', exc)
            self._emit_progress_heartbeat('tactical_scoring')

        # 2. Execute horizon forecasts (`intraday_1h` H=12 + short 1..3 dip, and `daily_5d` H=5)
        cycle_summary: Dict[str, Any] = {}
        delegated = False
        symbols_scored = 0
        engine_on_cuda = str(getattr(engine, 'device', '') or device or '').lower().startswith('cuda')

        # Prefer fine-grained GPU burst locking inside `run_tactical_cycle` (only across GPU inference steps,
        # never holding `cuda_gpu.lock` across DB/HTTP setup & final SQLite commit so `options_worker` isn't stalled).
        chosen_batch_fn = None
        chosen_supports_scoped_lock = False
        for target in (engine, eng_mod):
            if target is None:
                continue
            for batch_fn_name in (
                'run_tactical_cycle',
                'score_symbols_batch',
                'forecast_and_persist_batch',
                'evaluate_symbols',
            ):
                bfn = getattr(target, batch_fn_name, None)
                if callable(bfn):
                    chosen_batch_fn = bfn
                    try:
                        sig_b = inspect.signature(bfn)
                        chosen_supports_scoped_lock = 'gpu_lock_root' in sig_b.parameters
                    except (TypeError, ValueError):
                        chosen_supports_scoped_lock = False
                    break
            if chosen_batch_fn is not None:
                break

        if chosen_batch_fn is not None and chosen_supports_scoped_lock:
            res = _call_compatible(
                chosen_batch_fn,
                _aliases={
                    'spots': ('spot_map',),
                    'disc_db_path': ('discovery_db_path',),
                    'analog_bank_path': ('bank_path',),
                },
                symbols=symbols,
                daily_bars=daily_bars,
                intraday_bars=intraday_bars,
                spots=spots,
                spot_timestamps=spot_timestamps,
                mem_db_path=mem_db_path,
                disc_db_path=disc_db_path,
                analog_bank_path=analog_bank_path,
                gpu_lock_root=self.root,
            )
            if isinstance(res, dict):
                cycle_summary.update(res)
            delegated = True
            symbols_scored = int(cycle_summary.get('symbols_scored') or 0)
        elif chosen_batch_fn is not None:
            with cuda_gpu_burst_lock(self.root, timeout=90.0, caller='ci_proto') as gpu_lock_acq:
                if not gpu_lock_acq and engine_on_cuda:
                    logging.warning('ci_proto deferred GPU scoring burst because cuda_gpu_burst_lock timed out')
                    cycle_summary['gpu_lock_deferred'] = True
                else:
                    res = _call_compatible(
                        chosen_batch_fn,
                        _aliases={
                            'spots': ('spot_map',),
                            'disc_db_path': ('discovery_db_path',),
                            'analog_bank_path': ('bank_path',),
                        },
                        symbols=symbols,
                        daily_bars=daily_bars,
                        intraday_bars=intraday_bars,
                        spots=spots,
                        spot_timestamps=spot_timestamps,
                        mem_db_path=mem_db_path,
                        disc_db_path=disc_db_path,
                        analog_bank_path=analog_bank_path,
                    )
                    if isinstance(res, dict):
                        cycle_summary.update(res)
                    delegated = True
                    symbols_scored = int(cycle_summary.get('symbols_scored') or 0)
        elif engine is not None:
            for sym in symbols:
                d_hist = daily_bars.get(sym) or []
                i_hist = intraday_bars.get(sym) or []
                spot_px = spots.get(sym)
                if not spot_px or (len(d_hist) < 20 and len(i_hist) < 24):
                    continue
                scored_any = False
                for sym_fn_name in ('forecast_and_persist_symbol', 'score_symbol', 'forecast_symbol'):
                    sfn = getattr(engine, sym_fn_name, None)
                    if callable(sfn):
                        sym_out = None
                        with cuda_gpu_burst_lock(self.root, timeout=90.0, caller='ci_proto') as gpu_lock_acq:
                            if not gpu_lock_acq and engine_on_cuda:
                                logging.warning('ci_proto deferred GPU scoring burst for %s because cuda_gpu_burst_lock timed out', sym)
                                cycle_summary['gpu_lock_deferred'] = True
                                break
                            sym_out = _call_compatible(
                                sfn,
                                symbol=sym,
                                spot=spot_px,
                                daily_bars=d_hist,
                                intraday_bars=i_hist,
                                mem_db_path=mem_db_path,
                                horizons=('intraday_1h', 'daily_5d'),
                            )
                        if isinstance(sym_out, dict):
                            for hk in ('intraday_1h', 'daily_5d'):
                                if isinstance(sym_out.get(hk), dict):
                                    self._persist_signal_dict(mem_db_path, sym, hk, sym_out[hk])
                            if 'q50' in sym_out and 'horizon_key' in sym_out:
                                self._persist_signal_dict(mem_db_path, sym, str(sym_out['horizon_key']), sym_out)
                        scored_any = True
                        break
                if scored_any:
                    symbols_scored += 1

        try:
            cutoff_sig_48h = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat()
            with closing(sqlite3.connect(str(mem_db_path), timeout=30.0)) as pconn, pconn:
                pconn.execute('PRAGMA busy_timeout=30000;')
                pconn.execute('DELETE FROM ci_tactical_signals WHERE as_of < ?', (cutoff_sig_48h,))
        except Exception:
            pass

        # 3. Collect live calibration / horizon promotion & runtime metrics from DB + engine
        calibrated_live_horizons: List[str] = []
        shadow_horizons: List[str] = []
        active_template = str(cycle_summary.get('active_template') or '')
        try:
            with closing(sqlite3.connect(f"file:{mem_db_path.as_posix()}?mode=ro", uri=True, timeout=5.0)) as conn:
                if symbols_scored == 0:
                    row_cnt = conn.execute(
                        'SELECT COUNT(DISTINCT symbol) FROM ci_tactical_signals WHERE as_of >= ?',
                        ((datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat(),),
                    ).fetchone()
                    if row_cnt and row_cnt[0]:
                        symbols_scored = int(row_cnt[0])
                if not active_template:
                    t_row = conn.execute(
                        'SELECT template_id FROM ci_tactical_signals WHERE template_id IS NOT NULL ORDER BY as_of DESC LIMIT 1'
                    ).fetchone()
                    if t_row and t_row[0]:
                        active_template = str(t_row[0])
                cal_rows = conn.execute(
                    'SELECT scope_key, horizon_key, promotion_mode, effective_weight FROM ci_calibration_state'
                ).fetchall()
                tpl_horizons = {
                    str(h_k)
                    for sc_k, h_k, _, _ in cal_rows
                    if h_k and str(sc_k or '').strip().upper() != 'GLOBAL'
                }
                for sc_key, h_key, p_mode, eff_w in cal_rows:
                    if not h_key:
                        continue
                    h_str = str(h_key)
                    if str(sc_key or '').strip().upper() == 'GLOBAL' and h_str in tpl_horizons:
                        continue
                    mode_u = str(p_mode or '').upper()
                    eff_w_val = finite(eff_w, 0.0) or 0.0
                    if mode_u == 'CALIBRATED_LIVE' or eff_w_val > 0.0:
                        if h_str not in calibrated_live_horizons:
                            calibrated_live_horizons.append(h_str)
                    else:
                        if h_str not in shadow_horizons and h_str not in calibrated_live_horizons:
                            shadow_horizons.append(h_str)
                shadow_horizons = [h for h in shadow_horizons if h not in calibrated_live_horizons]
        except Exception:
            pass

        if not calibrated_live_horizons and not shadow_horizons:
            shadow_horizons = ['intraday_1h', 'daily_5d']
        if not active_template:
            active_template = str(getattr(engine, 'default_template', None) or 'T4')

        backend_name = str(
            cycle_summary.get('backend')
            or getattr(engine, 'backend', None)
            or getattr(getattr(engine, 'forecaster', None), 'backend', None)
            or ('torch' if torch_mod is not None else 'numpy_fallback')
        )
        vram_mb = 0.0
        if torch_mod is not None and device.startswith('cuda'):
            try:
                vram_mb = round(float(torch_mod.cuda.memory_allocated() / (1024.0 * 1024.0)), 2)
            except Exception:
                vram_mb = 0.0

        promoted_adapter_hz: List[str] = []
        if isinstance(adapter_status, dict) and isinstance(adapter_status.get('promoted_horizons'), list):
            promoted_adapter_hz = [str(h) for h in adapter_status['promoted_horizons']]
        else:
            try:
                saved_ad = self.ledger.get('mamba3_adapter_status')
                if isinstance(saved_ad, dict) and isinstance(saved_ad.get('promoted_horizons'), list):
                    promoted_adapter_hz = [str(h) for h in saved_ad['promoted_horizons']]
            except Exception:
                promoted_adapter_hz = []

        open_gap_n = len(open_gap_dists) if isinstance(open_gap_dists, dict) else 0
        if open_gap_n == 0:
            try:
                saved_og = self.ledger.get('ci_open_gap_distributions')
                if isinstance(saved_og, dict):
                    open_gap_n = len(saved_og)
            except Exception:
                open_gap_n = 0

        cycle_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self.health(
            status='healthy',
            device=str(getattr(engine, 'device', None) or device),
            backend=backend_name,
            vram_allocated_mb=vram_mb,
            symbols_scored=int(symbols_scored),
            priority_symbols=len(symbols),
            analog_bank_refreshed=bool(analog_refreshed),
            offhours_mode=bool(not is_session_open),
            mamba3_adapter_promoted_horizons=promoted_adapter_hz,
            open_gap_symbols_count=int(open_gap_n),
            active_template=active_template,
            hedge_weights_by_horizon=cycle_summary.get('hedge_weights_by_horizon') or {},
            calibrated_live_horizons=calibrated_live_horizons,
            shadow_horizons=shadow_horizons,
            cycle_ms=cycle_ms,
            pid=os.getpid(),
        )

    def _spawn_standalone_replacement(self) -> None:
        ci_py = self.root / '.venv-ci' / 'Scripts' / 'python.exe'
        if not ci_py.is_file():
            return
        logs_dir = self.root / 'logs'
        logs_dir.mkdir(parents=True, exist_ok=True)
        out_f = open(logs_dir / 'ci_proto_worker.out.log', 'ab')
        err_f = open(logs_dir / 'ci_proto_worker.err.log', 'ab')
        env = dict(os.environ)
        env['CI_PROTO_STANDALONE'] = '1'
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        creationflags = 0
        if os.name == 'nt':
            creationflags = (
                getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000)
                | getattr(subprocess, 'DETACHED_PROCESS', 0x00000008)
            )
        try:
            subprocess.Popen(
                [str(ci_py), '-u', '-m', 'trading_control.discovery_cli', 'ci_proto', '--root', str(self.root)],
                cwd=str(self.root),
                stdin=subprocess.DEVNULL,
                stdout=out_f,
                stderr=err_f,
                env=env,
                creationflags=creationflags,
            )
        finally:
            out_f.close()
            err_f.close()

    def run(self) -> None:
        pkg_dir = Path(__file__).resolve().parent
        watched_files = {
            pkg_dir / 'ci_foundation_worker.py',
            pkg_dir / 'ci_foundation_engine.py',
            pkg_dir / 'discovery_common.py',
        }
        startup_mtime = max((p.stat().st_mtime for p in watched_files if p.exists()), default=0.0)
        standalone = os.environ.get('CI_PROTO_STANDALONE', '').strip().lower() in {'1', 'true', 'yes'}
        startup_ppid = os.getppid()
        track_ppid = (not standalone) and bool(startup_ppid and _pid_exists(startup_ppid))
        raw_handoff_ppid = os.environ.get('TRADING_HANDOFF_PARENT_PID', '').strip()
        handoff_ppid = int(raw_handoff_ppid) if raw_handoff_ppid.isdigit() else 0
        track_handoff = (not standalone) and bool(handoff_ppid > 0 and _pid_exists(handoff_ppid))
        stop_flag = self.root / 'logs' / 'graceful_stop.flag'
        reload_triggered = False

        with exclusive(self.root / 'logs' / 'ci_proto_worker.lock'):
            while True:
                if stop_flag.exists():
                    logging.info('Graceful stop requested; %s exiting cleanly', self.role)
                    return
                if (track_ppid and not _pid_exists(startup_ppid)) or (track_handoff and not _pid_exists(handoff_ppid)):
                    logging.info('Parent supervisor %s (handoff=%s) exited; %s exiting cleanly', startup_ppid, handoff_ppid, self.role)
                    return
                try:
                    curr_mtime = max((p.stat().st_mtime for p in watched_files if p.exists()), default=startup_mtime)
                    if startup_mtime > 0.0 and curr_mtime > startup_mtime + 0.5:
                        logging.info('Detected update to %s code; exiting for reload', self.role)
                        reload_triggered = True
                        break
                except Exception:
                    pass

                started = time.monotonic()
                try:
                    self.reload()
                    result = self.cycle()
                    logging.info('%s', json.dumps(result, allow_nan=False))
                except Exception as exc:
                    logging.exception('%s failed', self.role)
                    self.health(
                        status='degraded',
                        error=type(exc).__name__ + ': ' + str(exc)[:250],
                        pid=os.getpid(),
                    )
                    self._broker = None

                if stop_flag.exists():
                    logging.info('Graceful stop requested after %s cycle; exiting cleanly', self.role)
                    return

                is_open_sess = True
                try:
                    from .calendar import market_session
                    is_open_sess = bool(market_session().get('open', False))
                except Exception:
                    is_open_sess = True
                iv_map = (self.cfg.get('intervals') if is_open_sess else (self.cfg.get('intervals_offhours') or self.cfg.get('intervals'))) or {}
                delay = float(iv_map.get(self.role, (self.cfg.get('intervals') or {}).get(self.role, 45)) or 45)
                rem = max(5.0, delay - (time.monotonic() - started))
                sleep_end = time.monotonic() + rem
                while time.monotonic() < sleep_end:
                    if stop_flag.exists():
                        logging.info('Graceful stop requested during %s sleep; exiting cleanly', self.role)
                        return
                    if (track_ppid and not _pid_exists(startup_ppid)) or (track_handoff and not _pid_exists(handoff_ppid)):
                        logging.info('Parent supervisor %s (handoff=%s) exited; %s exiting cleanly', startup_ppid, handoff_ppid, self.role)
                        return
                    try:
                        curr_mtime = max(
                            (p.stat().st_mtime for p in watched_files if p.exists()),
                            default=startup_mtime,
                        )
                        if startup_mtime > 0.0 and curr_mtime > startup_mtime + 0.5:
                            logging.info('Detected update to %s code; exiting for reload', self.role)
                            reload_triggered = True
                            break
                    except Exception:
                        pass
                    time.sleep(min(2.0, max(0.2, sleep_end - time.monotonic())))
                if reload_triggered:
                    break

        if standalone and reload_triggered and not stop_flag.exists():
            try:
                self._spawn_standalone_replacement()
            except Exception as exc:
                logging.warning('Standalone respawn skipped: %s', exc)
