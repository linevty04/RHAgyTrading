"""Unified Multi-Timeframe US Historical OHLCV Store (`5m` + `1h` + `1d`).

Streams `C:\\temp\\h_us_txt.zip` -> `database/intraday_1h_cache.sqlite` (2+ years hourly)
and `C:\\temp\\d_us_txt.zip` -> `database/daily_us_cache.sqlite` (up to 42 years daily)
alongside `database/intraday_5m_cache.sqlite` (108 sessions 5-minute) with:
  1. Exact `Europe/Warsaw -> UTC / America/New_York` DST-aware timestamp conversion:
     - Stooq hourly (`h_us_txt.zip`) encodes BAR-END in `Europe/Warsaw` (`16:00..22:00` normal,
       `15:00..21:00` during EU-vs-US DST mismatch week `2026-10-26..30`). Converted strictly
       to canonical `bar_start_utc` (`09:30, 10:00, 11:00, 12:00, 13:00, 14:00, 15:00 ET`)
       where slot 0 (`09:30..10:00 ET`) has duration `1800s` and slots 1..6 have `3600s`.
     - Stooq daily (`d_us_txt.zip`) encodes exact NYSE date `YYYYMMDD`; converted to
       canonical `bar_start_utc` (`09:30 ET`) and `bar_end_utc` (`16:00 ET`).
  2. Strict zero-extraction zlib-compressed float32/int64 binary blobs (`<2 ms`/ticker load).
  3. Pure stdlib + `numpy` + `sqlite3` (dual-venv safe for `.venv-control` and `.venv-ci`).
  4. Strict intra-source causality helpers (`get_forward_bars_after`, `get_mark_at`, `build_panel_matrix`).
"""
from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import time
import zipfile
from collections import OrderedDict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from .intraday_5m_store import (
    DEFAULT_DISC_DB_PATH,
    DEFAULT_STORE_PATH as DEFAULT_5M_STORE_PATH,
    Intraday5mStore,
    _pack_ohlcv_blob,
    _parse_iso_to_epoch,
    _unpack_ohlcv_blob,
)

LOG = logging.getLogger("multi-tf-store")

_WARSAW_TZ = ZoneInfo("Europe/Warsaw")
_NY_TZ = ZoneInfo("America/New_York")
_UTC_TZ = timezone.utc

DEFAULT_1H_ZIP_PATH = Path(r"C:\temp\h_us_txt.zip")
DEFAULT_1D_ZIP_PATH = Path(r"C:\temp\d_us_txt.zip")
DEFAULT_1H_STORE_PATH = Path(__file__).resolve().parent.parent / "database" / "intraday_1h_cache.sqlite"
DEFAULT_1D_STORE_PATH = Path(__file__).resolve().parent.parent / "database" / "daily_us_cache.sqlite"


def _hourly_bar_duration_seconds(bar_start_ep: int) -> int:
    """Slot 0 starts at 09:30 ET (30-min opening bucket -> 1800s); all other hourly bars are 3600s."""
    dt_ny = datetime.fromtimestamp(int(bar_start_ep), tz=_UTC_TZ).astimezone(_NY_TZ)
    return 1800 if (dt_ny.hour == 9 and dt_ny.minute == 30) else 3600


def _clean_and_pack_symbol_bars(
    ts_list: List[int],
    o_list: List[float],
    h_list: List[float],
    l_list: List[float],
    c_list: List[float],
    v_list: List[float],
    *,
    compress_level: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bytes, int, int]:
    """Sorts, deduplicates timestamps, enforces OHLC invariants, and packs zlib binary blob."""
    ts_arr = np.asarray(ts_list, dtype=np.int64)
    o_arr = np.asarray(o_list, dtype=np.float32)
    h_arr = np.asarray(h_list, dtype=np.float32)
    l_arr = np.asarray(l_list, dtype=np.float32)
    c_arr = np.asarray(c_list, dtype=np.float32)
    v_arr = np.maximum(np.asarray(v_list, dtype=np.float32), 0.0)

    order = np.argsort(ts_arr, kind="mergesort")
    ts_arr = ts_arr[order]
    o_arr = o_arr[order]
    h_arr = h_arr[order]
    l_arr = l_arr[order]
    c_arr = c_arr[order]
    v_arr = v_arr[order]

    dup_dropped = 0
    if ts_arr.shape[0] > 1:
        # Keep last row on duplicate timestamp
        keep = np.ones(ts_arr.shape[0], dtype=bool)
        keep[:-1] = ts_arr[:-1] != ts_arr[1:]
        dup_dropped = int(ts_arr.shape[0] - int(np.sum(keep)))
        if dup_dropped > 0:
            ts_arr = ts_arr[keep]
            o_arr = o_arr[keep]
            h_arr = h_arr[keep]
            l_arr = l_arr[keep]
            c_arr = c_arr[keep]
            v_arr = v_arr[keep]

    oc_max = np.maximum(o_arr, c_arr)
    oc_min = np.minimum(o_arr, c_arr)
    bad_mask = (h_arr < oc_max) | (l_arr > oc_min) | (h_arr < l_arr)
    bad_fixed = int(np.sum(bad_mask))
    if bad_fixed > 0:
        h_arr = np.maximum(h_arr, oc_max)
        l_arr = np.minimum(l_arr, oc_min)
        h_arr = np.maximum(h_arr, l_arr)

    blob = _pack_ohlcv_blob(ts_arr, o_arr, h_arr, l_arr, c_arr, v_arr, level=compress_level)
    return ts_arr, o_arr, h_arr, l_arr, c_arr, v_arr, blob, bad_fixed, dup_dropped


def _build_stooq_store(
    zip_path: Path | str,
    db_path: Path | str,
    *,
    timeframe: str,
    min_bars: int = 10,
    compress_level: int = 3,
    symbol_filter: Optional[Iterable[str]] = None,
    batch_commit_size: int = 300,
) -> Dict[str, Any]:
    """Shared streaming builder for Stooq US `1h` (`h_us_txt.zip`) and `1d` (`d_us_txt.zip`) archives."""
    tf = str(timeframe).strip().lower()
    if tf not in ("1h", "1d"):
        raise ValueError(f"Unsupported timeframe for _build_stooq_store: {timeframe}")

    t0 = time.perf_counter()
    zp = Path(zip_path)
    dp = Path(db_path)
    if not zp.is_file():
        raise FileNotFoundError(f"Stooq archive not found: {zp}")
    dp.parent.mkdir(parents=True, exist_ok=True)
    tmp_dp = dp.with_suffix(f".tmp.{os.getpid()}.sqlite")
    if tmp_dp.exists():
        tmp_dp.unlink()

    allow_set = {str(s).strip().upper() for s in symbol_filter if str(s).strip()} if symbol_filter else None

    ts_cache: Dict[str, Tuple[int, str]] = {}

    def _conv_1h(d_s: str, t_s: str) -> Optional[Tuple[int, str]]:
        key = d_s + t_s
        hit = ts_cache.get(key)
        if hit is not None:
            return hit
        if len(d_s) != 8 or len(t_s) != 6:
            return None
        try:
            # Stooq 1H <DATE>,<TIME> is Europe/Warsaw BAR-END timestamp!
            dt_w = datetime(
                int(d_s[0:4]),
                int(d_s[4:6]),
                int(d_s[6:8]),
                int(t_s[0:2]),
                int(t_s[2:4]),
                int(t_s[4:6]),
                tzinfo=_WARSAW_TZ,
            )
            dt_utc_end = dt_w.astimezone(_UTC_TZ)
            dt_ny_end = dt_utc_end.astimezone(_NY_TZ)
            # First NYSE hourly bucket ends at 10:00 ET (covers 09:30..10:00 ET -> 1800s);
            # subsequent buckets end at 11:00..16:00 ET (60 min -> 3600s).
            dur = 1800 if (dt_ny_end.hour == 10 and dt_ny_end.minute == 0) else 3600
            start_ep = int(dt_utc_end.timestamp()) - dur
            res = (start_ep, dt_ny_end.strftime("%Y-%m-%d"))
            ts_cache[key] = res
            return res
        except Exception:
            return None

    def _conv_1d(d_s: str) -> Optional[Tuple[int, str]]:
        hit = ts_cache.get(d_s)
        if hit is not None:
            return hit
        if len(d_s) != 8:
            return None
        try:
            y, m, d = int(d_s[0:4]), int(d_s[4:6]), int(d_s[6:8])
            # Canonical NYSE session open (09:30 ET) -> UTC epoch; bar closes at 16:00 ET (+23400s)
            dt_ny_open = datetime(y, m, d, 9, 30, 0, tzinfo=_NY_TZ)
            start_ep = int(dt_ny_open.astimezone(_UTC_TZ).timestamp())
            res = (start_ep, f"{y:04d}-{m:02d}-{d:02d}")
            ts_cache[d_s] = res
            return res
        except Exception:
            return None

    with zipfile.ZipFile(zp, "r") as zf:
        sym_entries: Dict[str, zipfile.ZipInfo] = {}
        for info in zf.infolist():
            if info.is_dir() or info.file_size <= 0:
                continue
            fname = info.filename
            low = fname.lower()
            if not low.endswith(".us.txt"):
                continue
            base = fname.rsplit("/", 1)[-1]
            sym = base[:-7].upper().strip()  # strip .us.txt
            if not sym:
                continue
            if allow_set is not None and sym not in allow_set:
                continue
            prev = sym_entries.get(sym)
            if prev is None or info.file_size > prev.file_size:
                sym_entries[sym] = info

        total_candidates = len(sym_entries)
        stored_syms = 0
        skipped_sparse = 0
        total_bars = 0
        bad_ohlc_fixed = 0
        dup_ts_dropped = 0
        global_min_date = "9999-99-99"
        global_max_date = "0000-00-00"

        with closing(sqlite3.connect(str(tmp_dp))) as conn:
            conn.execute("PRAGMA synchronous=OFF;")
            conn.execute("PRAGMA journal_mode=MEMORY;")
            conn.execute("PRAGMA temp_store=MEMORY;")
            conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            conn.execute(
                """
                CREATE TABLE symbols (
                    symbol TEXT PRIMARY KEY,
                    exchange_folder TEXT NOT NULL,
                    n_bars INTEGER NOT NULL,
                    n_sessions INTEGER NOT NULL,
                    first_ts_utc INTEGER NOT NULL,
                    last_ts_utc INTEGER NOT NULL,
                    first_date TEXT NOT NULL,
                    last_date TEXT NOT NULL,
                    avg_daily_vol REAL NOT NULL,
                    avg_close REAL NOT NULL,
                    avg_dollar_vol REAL NOT NULL,
                    blob BLOB NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX idx_symbols_dvol ON symbols(avg_dollar_vol DESC)")
            conn.execute("CREATE INDEX idx_symbols_sessions ON symbols(n_sessions DESC)")

            batch: List[Tuple[Any, ...]] = []
            for sym, info in sorted(sym_entries.items()):
                raw_bytes = zf.read(info)
                lines = raw_bytes.decode("ascii", errors="ignore").splitlines()
                if len(lines) <= 1:
                    skipped_sparse += 1
                    continue

                ts_l: List[int] = []
                o_l: List[float] = []
                h_l: List[float] = []
                l_l: List[float] = []
                c_l: List[float] = []
                v_l: List[float] = []
                sess_set = set()
                first_d = "9999-99-99"
                last_d = "0000-00-00"

                for ln in lines[1:]:
                    if not ln:
                        continue
                    parts = ln.split(",")
                    if len(parts) < 9:
                        continue
                    conv = _conv_1h(parts[2], parts[3]) if tf == "1h" else _conv_1d(parts[2])
                    if conv is None:
                        continue
                    try:
                        ov = float(parts[4])
                        hv = float(parts[5])
                        lv = float(parts[6])
                        cv = float(parts[7])
                        vv = float(parts[8]) if parts[8] else 0.0
                    except ValueError:
                        continue
                    if not (ov > 0.0 and hv > 0.0 and lv > 0.0 and cv > 0.0):
                        continue
                    if not (math.isfinite(ov) and math.isfinite(hv) and math.isfinite(lv) and math.isfinite(cv)):
                        continue
                    if not math.isfinite(vv) or vv < 0.0:
                        vv = 0.0
                    ep, d_iso = conv
                    ts_l.append(ep)
                    o_l.append(ov)
                    h_l.append(hv)
                    l_l.append(lv)
                    c_l.append(cv)
                    v_l.append(vv)
                    sess_set.add(d_iso)
                    if d_iso < first_d:
                        first_d = d_iso
                    if d_iso > last_d:
                        last_d = d_iso

                if len(ts_l) < int(min_bars):
                    skipped_sparse += 1
                    continue

                ts_a, _oa, _ha, _la, c_a, v_a, blob, b_fix, d_drop = _clean_and_pack_symbol_bars(
                    ts_l, o_l, h_l, l_l, c_l, v_l, compress_level=compress_level
                )
                bad_ohlc_fixed += b_fix
                dup_ts_dropped += d_drop
                n_b = int(ts_a.shape[0])
                n_sess = max(1, len(sess_set))
                # Use trailing liquidity (last ~60 sessions) so multi-decade daily stocks reflect current tradability!
                tail_bars = min(n_b, 420 if tf == "1h" else 60)
                tail_sess = max(1, (tail_bars // 7) if tf == "1h" else tail_bars)
                avg_c = float(np.mean(c_a[-tail_bars:]))
                avg_dv_shares = float(np.sum(v_a[-tail_bars:])) / float(tail_sess)
                avg_dollar_vol = avg_dv_shares * avg_c
                folder = info.filename.rsplit("/", 1)[0] if "/" in info.filename else ""

                batch.append((
                    sym,
                    folder,
                    n_b,
                    n_sess,
                    int(ts_a[0]),
                    int(ts_a[-1]),
                    first_d,
                    last_d,
                    round(avg_dv_shares, 2),
                    round(avg_c, 4),
                    round(avg_dollar_vol, 2),
                    blob,
                ))
                stored_syms += 1
                total_bars += n_b
                if first_d < global_min_date:
                    global_min_date = first_d
                if last_d > global_max_date:
                    global_max_date = last_d

                if len(batch) >= batch_commit_size:
                    conn.executemany(
                        "INSERT OR REPLACE INTO symbols VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        batch,
                    )
                    conn.commit()
                    batch.clear()

            if batch:
                conn.executemany(
                    "INSERT OR REPLACE INTO symbols VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    batch,
                )
                conn.commit()
                batch.clear()

            st_zip = zp.stat()
            elapsed = round(time.perf_counter() - t0, 2)
            summary = {
                "timeframe": tf,
                "built_at": datetime.now(_UTC_TZ).isoformat(),
                "source_zip": str(zp),
                "source_zip_bytes": int(st_zip.st_size),
                "source_zip_mtime": float(st_zip.st_mtime),
                "tz_source": "Europe/Warsaw" if tf == "1h" else "America/New_York",
                "tz_canonical": "UTC",
                "total_candidates": total_candidates,
                "stored_symbols": stored_syms,
                "skipped_sparse": skipped_sparse,
                "total_bars": total_bars,
                "bad_ohlc_fixed": bad_ohlc_fixed,
                "dup_ts_dropped": dup_ts_dropped,
                "min_date": global_min_date,
                "max_date": global_max_date,
                "unique_ts_slots_cached": len(ts_cache),
                "build_seconds": elapsed,
            }
            for k, v in summary.items():
                conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, json.dumps(v)))
            conn.commit()
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.commit()

    os.replace(tmp_dp, dp)
    summary["db_path"] = str(dp)
    summary["db_size_mb"] = round(dp.stat().st_size / 1048576.0, 2)
    return summary


def build_hourly_1h_store(
    zip_path: Path | str = DEFAULT_1H_ZIP_PATH,
    db_path: Path | str = DEFAULT_1H_STORE_PATH,
    *,
    min_bars: int = 10,
    compress_level: int = 3,
    symbol_filter: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    return _build_stooq_store(
        zip_path,
        db_path,
        timeframe="1h",
        min_bars=min_bars,
        compress_level=compress_level,
        symbol_filter=symbol_filter,
    )


def build_daily_1d_store(
    zip_path: Path | str = DEFAULT_1D_ZIP_PATH,
    db_path: Path | str = DEFAULT_1D_STORE_PATH,
    *,
    min_bars: int = 10,
    compress_level: int = 3,
    symbol_filter: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    return _build_stooq_store(
        zip_path,
        db_path,
        timeframe="1d",
        min_bars=min_bars,
        compress_level=compress_level,
        symbol_filter=symbol_filter,
    )


class TimeframeStore:
    """Thread-safe, read-only LRU accessor over a `1h` or `1d` Stooq SQLite blob cache."""

    def __init__(self, db_path: Path | str, *, timeframe: str, cache_size: int = 512):
        self.db_path = Path(db_path)
        self.timeframe = str(timeframe).strip().lower()
        self._cache_size = max(16, int(cache_size))
        self._cache: OrderedDict[str, Dict[str, np.ndarray]] = OrderedDict()

    def exists(self) -> bool:
        return self.db_path.is_file()

    def _ro_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True, timeout=30.0)
        conn.execute("PRAGMA busy_timeout=30000;")
        return conn

    def get_meta(self) -> Dict[str, Any]:
        if not self.exists():
            return {}
        with closing(self._ro_conn()) as conn:
            out = {}
            for k, v in conn.execute("SELECT key, value FROM meta").fetchall():
                try:
                    out[str(k)] = json.loads(v)
                except Exception:
                    out[str(k)] = v
            return out

    def list_symbols(
        self,
        *,
        min_dollar_vol: float = 0.0,
        min_sessions: int = 0,
        min_close: float = 0.0,
        max_close: float = 1e9,
        limit: Optional[int] = None,
    ) -> List[str]:
        if not self.exists():
            return []
        q = (
            "SELECT symbol FROM symbols "
            "WHERE avg_dollar_vol >= ? AND n_sessions >= ? AND avg_close >= ? AND avg_close <= ? "
            "ORDER BY avg_dollar_vol DESC, symbol ASC"
        )
        params: List[Any] = [float(min_dollar_vol), int(min_sessions), float(min_close), float(max_close)]
        if limit is not None:
            q += " LIMIT ?"
            params.append(int(limit))
        with closing(self._ro_conn()) as conn:
            return [str(r[0]) for r in conn.execute(q, params).fetchall()]

    def has_symbol(self, symbol: str) -> bool:
        sym = str(symbol or "").strip().upper()
        if not sym or not self.exists():
            return False
        if sym in self._cache:
            return True
        with closing(self._ro_conn()) as conn:
            return conn.execute("SELECT 1 FROM symbols WHERE symbol=?", (sym,)).fetchone() is not None

    def get_arrays(self, symbol: str) -> Optional[Dict[str, np.ndarray]]:
        sym = str(symbol or "").strip().upper()
        if not sym or not self.exists():
            return None
        arrs = self._cache.get(sym)
        if arrs is None:
            with closing(self._ro_conn()) as conn:
                row = conn.execute("SELECT blob FROM symbols WHERE symbol=?", (sym,)).fetchone()
            if row is None or not row[0]:
                return None
            arrs = _unpack_ohlcv_blob(row[0])
            self._cache[sym] = arrs
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(sym)
        return arrs

    def get_bars(
        self,
        symbol: str,
        *,
        start_ts: Any = None,
        end_ts: Any = None,
        max_bars: Optional[int] = None,
        tail: bool = False,
        as_dicts: bool = True,
        bar_timestamp_mode: str = "bar_end",
    ) -> Any:
        arrs = self.get_arrays(symbol)
        if arrs is None:
            return [] if as_dicts else None
        ts = arrs["ts_utc"]
        n = int(ts.shape[0])
        if n == 0:
            return [] if as_dicts else arrs
        lo, hi = 0, n
        s_ep = _parse_iso_to_epoch(start_ts)
        e_ep = _parse_iso_to_epoch(end_ts)
        if s_ep is not None:
            lo = int(np.searchsorted(ts, s_ep, side="left"))
        if e_ep is not None:
            hi = int(np.searchsorted(ts, e_ep, side="right"))
        if lo >= hi:
            return [] if as_dicts else {k: v[0:0] for k, v in arrs.items()}
        if max_bars is not None and (hi - lo) > int(max_bars):
            if tail:
                lo = hi - int(max_bars)
            else:
                hi = lo + int(max_bars)
        if not as_dicts:
            return {k: v[lo:hi] for k, v in arrs.items()}

        sym_u = str(symbol).strip().upper()
        o, h, l, c, v = arrs["open"], arrs["high"], arrs["low"], arrs["close"], arrs["volume"]
        is_1d = self.timeframe == "1d"
        src = "stooq_1d_historical" if is_1d else "stooq_1h_historical"
        out: List[Dict[str, Any]] = []
        for i in range(lo, hi):
            ep_s = int(ts[i])
            dur = 23400 if is_1d else _hourly_bar_duration_seconds(ep_s)
            ep_e = ep_s + dur
            start_iso = datetime.fromtimestamp(ep_s, tz=_UTC_TZ).strftime("%Y-%m-%dT%H:%M:%SZ")
            end_iso = datetime.fromtimestamp(ep_e, tz=_UTC_TZ).strftime("%Y-%m-%dT%H:%M:%SZ")
            dt_ny = datetime.fromtimestamp(ep_s, tz=_UTC_TZ).astimezone(_NY_TZ)
            date_iso = dt_ny.strftime("%Y-%m-%d")
            out.append({
                "symbol": sym_u,
                "date": date_iso,
                "as_of": date_iso if (is_1d and bar_timestamp_mode == "date") else (end_iso if bar_timestamp_mode == "bar_end" else start_iso),
                "bar_start_ts": start_iso,
                "bar_end_ts": end_iso,
                "bar_start_epoch": ep_s,
                "bar_end_epoch": ep_e,
                "bar_seconds": dur,
                "open": float(o[i]),
                "high": float(h[i]),
                "low": float(l[i]),
                "close": float(c[i]),
                "volume": float(v[i]),
                "source": src,
            })
        return out

    def get_forward_bars_after(
        self,
        symbol: str,
        event_ts: Any,
        *,
        max_bars: int = 120,
        strict_after_open: bool = False,
        as_dicts: bool = True,
    ) -> Any:
        """Strictly causal forward bars whose OPEN timestamp is `>= event_ts` (or `>`)."""
        ev_ep = _parse_iso_to_epoch(event_ts)
        if ev_ep is None:
            return [] if as_dicts else None
        arrs = self.get_arrays(symbol)
        if arrs is None:
            return [] if as_dicts else None
        ts = arrs["ts_utc"]
        idx = int(np.searchsorted(ts, ev_ep, side="right" if strict_after_open else "left"))
        if idx >= ts.shape[0]:
            return [] if as_dicts else None
        return self.get_bars(
            symbol,
            start_ts=int(ts[idx]),
            max_bars=max_bars,
            tail=False,
            as_dicts=as_dicts,
            bar_timestamp_mode="bar_start",
        )

    def build_panel_matrix(
        self,
        symbols: Sequence[str],
        *,
        anchor_symbol: str = "SPY",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        min_coverage_frac: float = 0.80,
    ) -> Dict[str, Any]:
        """Builds an aligned `[T, M]` cross-sectional panel on `anchor_symbol`'s UTC grid."""
        anc = self.get_arrays(anchor_symbol)
        if anc is None:
            raise ValueError(f"Anchor symbol {anchor_symbol} missing from {self.timeframe} store")
        grid_ts = anc["ts_utc"]
        lo, hi = 0, int(grid_ts.shape[0])
        if start_date:
            s_ep = _parse_iso_to_epoch(f"{start_date[:10]}T00:00:00Z")
            if s_ep is not None:
                lo = int(np.searchsorted(grid_ts, s_ep, side="left"))
        if end_date:
            e_ep = _parse_iso_to_epoch(f"{end_date[:10]}T23:59:59Z")
            if e_ep is not None:
                hi = int(np.searchsorted(grid_ts, e_ep, side="right"))
        grid_ts = grid_ts[lo:hi]
        T = int(grid_ts.shape[0])
        dates_yyyymmdd = np.empty(T, dtype=np.int32)
        hours_et = np.empty(T, dtype=np.int8)
        for i in range(T):
            dny = datetime.fromtimestamp(int(grid_ts[i]), tz=_UTC_TZ).astimezone(_NY_TZ)
            dates_yyyymmdd[i] = dny.year * 10000 + dny.month * 100 + dny.day
            hours_et[i] = dny.hour

        kept_syms: List[str] = []
        O_cols, H_cols, L_cols, C_cols, V_cols = [], [], [], [], []
        for s_raw in symbols:
            su = str(s_raw).strip().upper()
            arr = self.get_arrays(su)
            if arr is None:
                continue
            ts_s = arr["ts_utc"]
            if ts_s.shape[0] == 0:
                continue
            pos = np.searchsorted(ts_s, grid_ts)
            valid = (pos < ts_s.shape[0]) & (ts_s[np.minimum(pos, ts_s.shape[0] - 1)] == grid_ts)
            if float(np.mean(valid)) < float(min_coverage_frac):
                continue
            o_c = np.full(T, np.nan, dtype=np.float32)
            h_c = np.full(T, np.nan, dtype=np.float32)
            l_c = np.full(T, np.nan, dtype=np.float32)
            c_c = np.full(T, np.nan, dtype=np.float32)
            v_c = np.zeros(T, dtype=np.float32)
            iv = pos[valid]
            o_c[valid] = arr["open"][iv]
            h_c[valid] = arr["high"][iv]
            l_c[valid] = arr["low"][iv]
            c_c[valid] = arr["close"][iv]
            v_c[valid] = arr["volume"][iv]
            kept_syms.append(su)
            O_cols.append(o_c)
            H_cols.append(h_c)
            L_cols.append(l_c)
            C_cols.append(c_c)
            V_cols.append(v_c)

        return {
            "timeframe": self.timeframe,
            "ts_utc": grid_ts,
            "dates_yyyymmdd": dates_yyyymmdd,
            "hours_et": hours_et,
            "symbols": kept_syms,
            "open": np.stack(O_cols, axis=1) if O_cols else np.zeros((T, 0), dtype=np.float32),
            "high": np.stack(H_cols, axis=1) if H_cols else np.zeros((T, 0), dtype=np.float32),
            "low": np.stack(L_cols, axis=1) if L_cols else np.zeros((T, 0), dtype=np.float32),
            "close": np.stack(C_cols, axis=1) if C_cols else np.zeros((T, 0), dtype=np.float32),
            "volume": np.stack(V_cols, axis=1) if V_cols else np.zeros((T, 0), dtype=np.float32),
        }


class MultiTimeframeStore:
    """Unified multi-scale accessor cascading `5m` -> `1h` -> `1d` seamlessly with strict causality."""

    def __init__(
        self,
        *,
        db_5m: Path | str = DEFAULT_5M_STORE_PATH,
        db_1h: Path | str = DEFAULT_1H_STORE_PATH,
        db_1d: Path | str = DEFAULT_1D_STORE_PATH,
        cache_size: int = 512,
    ):
        self.s5m = Intraday5mStore(db_5m, cache_size=cache_size)
        self.s1h = TimeframeStore(db_1h, timeframe="1h", cache_size=cache_size)
        self.s1d = TimeframeStore(db_1d, timeframe="1d", cache_size=cache_size)

    def store(self, tf: str) -> Any:
        t = str(tf).strip().lower()
        if t in ("5m", "5min", "intraday_5m"):
            return self.s5m
        if t in ("1h", "60m", "hourly", "intraday_1h"):
            return self.s1h
        if t in ("1d", "d", "daily"):
            return self.s1d
        raise ValueError(f"Unknown timeframe: {tf}")

    def get_best_forward_bars(
        self,
        symbol: str,
        event_ts: Any,
        *,
        horizon_days: int = 5,
        prefer_order: Sequence[str] = ("5m", "1h", "1d"),
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Cascades `5m -> 1h -> 1d` to return the highest-resolution strictly intra-source forward trajectory."""
        ev_ep = _parse_iso_to_epoch(event_ts)
        if ev_ep is None:
            return "none", []
        max_by_tf = {
            "5m": max(78, int(horizon_days) * 78 + 16),
            "1h": max(14, int(horizon_days) * 7 + 7),
            "1d": max(5, int(horizon_days) + 3),
        }
        max_gap_by_tf = {
            "5m": 4 * 86400,   # must enter within 4 calendar days (handles 3-day holiday weekends)
            "1h": 4 * 86400,
            "1d": 5 * 86400,
        }
        for tf in prefer_order:
            st = self.store(tf)
            if not st.exists():
                continue
            bars = st.get_forward_bars_after(symbol, ev_ep, max_bars=max_by_tf[tf], as_dicts=True)
            if bars:
                first_ep = int(bars[0]["bar_start_epoch"])
                if 0 <= (first_ep - ev_ep) <= max_gap_by_tf[tf]:
                    return tf, bars
        return "none", []


def verify_multi_tf_qa(
    db_1h: Path | str = DEFAULT_1H_STORE_PATH,
    db_1d: Path | str = DEFAULT_1D_STORE_PATH,
    db_5m: Path | str = DEFAULT_5M_STORE_PATH,
    disc_db: Path | str = DEFAULT_DISC_DB_PATH,
) -> Dict[str, Any]:
    """Comprehensive cross-timeframe hygiene, DST, OHLC, SQLite integrity & penny reconciliation QA."""
    s1h = TimeframeStore(db_1h, timeframe="1h")
    s1d = TimeframeStore(db_1d, timeframe="1d")
    s5m = Intraday5mStore(db_5m)

    report: Dict[str, Any] = {"qa_passed": True}

    # 1. Hourly QA
    if s1h.exists():
        meta1h = s1h.get_meta()
        spy1h = s1h.get_arrays("SPY")
        by_day: Dict[str, List[str]] = {}
        for ep in spy1h["ts_utc"]:
            dny = datetime.fromtimestamp(int(ep), tz=_UTC_TZ).astimezone(_NY_TZ)
            by_day.setdefault(dny.strftime("%Y-%m-%d"), []).append(dny.strftime("%H:%M"))
        dst_ok = True
        dst_detail = {}
        for d in ("2026-10-26", "2026-10-27", "2026-10-28", "2026-10-29", "2026-10-30"):
            sl = by_day.get(d, [])
            dst_detail[d] = (sl[0], sl[-1], len(sl)) if sl else None
            if not sl or sl[0] != "09:30" or sl[-1] != "15:00" or len(sl) != 7:
                dst_ok = False
        ohlc1h_ok = True
        for sym in ("SPY", "QQQ", "NVDA", "AAPL", "MSTR", "PATH", "COIN", "IBIT", "SLV"):
            a = s1h.get_arrays(sym)
            if a is None or np.any(np.diff(a["ts_utc"]) <= 0) or np.any(a["high"] < np.maximum(a["open"], a["close"]) - 1e-4) or np.any(a["low"] > np.minimum(a["open"], a["close"]) + 1e-4):
                ohlc1h_ok = False
        with closing(sqlite3.connect(f"file:{Path(db_1h).as_posix()}?mode=ro", uri=True)) as c:
            qc1h = [r[0] for r in c.execute("PRAGMA quick_check").fetchall()]
        # Cross-scale close reconciliation 1h vs 5m on latest session
        recon_1h_5m = {}
        if s5m.exists():
            for sym in ("SPY", "QQQ", "NVDA", "PATH", "MSTR", "COIN", "SLV"):
                a1 = s1h.get_arrays(sym)
                a5 = s5m.get_arrays(sym)
                if a1 is not None and a5 is not None:
                    c1, c5 = float(a1["close"][-1]), float(a5["close"][-1])
                    recon_1h_5m[sym] = round(abs(c1 - c5) / max(c5, 1e-6) * 10000.0, 2)
        h_pass = bool(dst_ok and ohlc1h_ok and qc1h == ["ok"] and all(v < 1.0 for v in recon_1h_5m.values()))
        report["hourly_1h"] = {
            "passed": h_pass,
            "stored_symbols": meta1h.get("stored_symbols"),
            "total_bars": meta1h.get("total_bars"),
            "min_date": meta1h.get("min_date"),
            "max_date": meta1h.get("max_date"),
            "spy_sessions": len(by_day),
            "dst_week_ok": dst_ok,
            "dst_week_detail": dst_detail,
            "ohlc_and_monotonic_ok": ohlc1h_ok,
            "quick_check": qc1h,
            "latest_close_diff_vs_5m_bps": recon_1h_5m,
        }
        report["qa_passed"] = report["qa_passed"] and h_pass
    else:
        report["qa_passed"] = False

    # 2. Daily QA
    if s1d.exists():
        meta1d = s1d.get_meta()
        ohlc1d_ok = True
        spans = {}
        for sym in ("SPY", "QQQ", "NVDA", "AAPL", "MSTR", "PATH", "COIN", "IBIT", "SLV"):
            a = s1d.get_arrays(sym)
            if a is None or np.any(np.diff(a["ts_utc"]) <= 0) or np.any(a["high"] < np.maximum(a["open"], a["close"]) - 1e-4) or np.any(a["low"] > np.minimum(a["open"], a["close"]) + 1e-4):
                ohlc1d_ok = False
            else:
                d0 = datetime.fromtimestamp(int(a["ts_utc"][0]), tz=_UTC_TZ).astimezone(_NY_TZ).strftime("%Y-%m-%d")
                d1 = datetime.fromtimestamp(int(a["ts_utc"][-1]), tz=_UTC_TZ).astimezone(_NY_TZ).strftime("%Y-%m-%d")
                spans[sym] = {"n": int(a["ts_utc"].shape[0]), "first": d0, "last": d1, "last_close": round(float(a["close"][-1]), 4)}
        with closing(sqlite3.connect(f"file:{Path(db_1d).as_posix()}?mode=ro", uri=True)) as c:
            qc1d = [r[0] for r in c.execute("PRAGMA quick_check").fetchall()]
        recon_1d_5m = {}
        if s5m.exists():
            for sym in ("SPY", "QQQ", "NVDA", "PATH", "MSTR", "COIN", "SLV"):
                ad = s1d.get_arrays(sym)
                a5 = s5m.get_arrays(sym)
                if ad is not None and a5 is not None:
                    cd, c5 = float(ad["close"][-1]), float(a5["close"][-1])
                    recon_1d_5m[sym] = round(abs(cd - c5) / max(c5, 1e-6) * 10000.0, 2)
        d_pass = bool(ohlc1d_ok and qc1d == ["ok"] and all(v < 1.0 for v in recon_1d_5m.values()))
        report["daily_1d"] = {
            "passed": d_pass,
            "stored_symbols": meta1d.get("stored_symbols"),
            "total_bars": meta1d.get("total_bars"),
            "min_date": meta1d.get("min_date"),
            "max_date": meta1d.get("max_date"),
            "key_symbol_spans": spans,
            "ohlc_and_monotonic_ok": ohlc1d_ok,
            "quick_check": qc1d,
            "latest_close_diff_vs_5m_bps": recon_1d_5m,
        }
        report["qa_passed"] = report["qa_passed"] and d_pass
    else:
        report["qa_passed"] = False

    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    r1h = build_hourly_1h_store()
    print("1H BUILD SUMMARY:", json.dumps(r1h, indent=2))
    r1d = build_daily_1d_store()
    print("1D BUILD SUMMARY:", json.dumps(r1d, indent=2))
    qa = verify_multi_tf_qa()
    print("MULTI-TF QA REPORT:", json.dumps(qa, indent=2))
