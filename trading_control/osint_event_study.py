"""Dual-Clock OSINT Publication & Thereafter 5-Minute Trend Correlation Engine.

Strictly separates two clocks and two precision cohorts so ZERO look-ahead bias ever leaks into results:
  1. Clock A — Market Publication Clock (`t_pub`):
       Exact `published_at` / `filing_accepted_at` / `disclosed_at`. Measures intrinsic price discovery,
       pre-event leakage (`t-60m -> t-5m`), instantaneous impact (`+5m..+60m`), and multi-day drift (`+1D..+5D`).
  2. Clock B — Actionable Bot Receipt Clock (`t_act = max(t_pub, first_received_at)`):
       Measures ACTUAL tradable post-receipt edge on the next executable 5m bar open (`bar_open >= t_act`),
       and quantifies exact Latency Decay (`CAR(t_pub) - CAR(t_act)`).
  3. Strict Cohort Separation:
       - Cohort A (Sub-Day Intraday Timestamped): aligned to exact 5m bar open (`bar_open >= t_clock`),
         recording overnight gap separately when published outside NYSE RTH.
       - Cohort B (Date-Only OSINT: SEC 8-K/10-Q/6-K/424B5/S-3/Form4, Federal Awards, Politician Trades,
         CISA Cyber): anchored strictly causally to `D+1 09:30 ET` open (unless `first_received_at` is
         explicitly intraday-verified earlier on day D), eliminating same-day look-ahead completely.
  4. Cross-Correlation Layers:
       - OSINT x Source Domain (`sediment_ledger.db:source_trust_registry` 5m audit)
       - OSINT x 5m Price/VWAP Regime (oversold spring vs chasing extended breakout)
       - OSINT x `ci-proto` (`ci_forecasts` directional agreement & analog conviction)
"""
from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from .intraday_5m_store import DEFAULT_DISC_DB_PATH, DEFAULT_STORE_PATH, Intraday5mStore
from .intraday_pattern_research import compute_bh_fdr_qvalues, compute_dsr

_NY_TZ = ZoneInfo("America/New_York")
_UTC_TZ = timezone.utc

DEFAULT_MEM_DB = Path(__file__).resolve().parent.parent / "database" / "trading_memory.db"
DEFAULT_SED_DB = Path(__file__).resolve().parent.parent / "database" / "sediment_ledger.db"


def _parse_ts(ts_val: Any) -> Optional[datetime]:
    if not ts_val:
        return None
    s = str(ts_val).strip()
    if not s:
        return None
    try:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            return datetime.fromisoformat(s + "T00:00:00+00:00")
        norm = s.replace(" ", "T")
        if norm.endswith(("Z", "z")):
            norm = norm[:-1] + "+00:00"
        dt = datetime.fromisoformat(norm)
        return dt.replace(tzinfo=_UTC_TZ) if dt.tzinfo is None else dt.astimezone(_UTC_TZ)
    except Exception:
        return None


def _is_date_only_str(ts_val: Any) -> bool:
    s = str(ts_val or "").strip()
    if not s:
        return True
    if len(s) <= 10:
        return True
    return s[11:19] == "00:00:00"


def _next_nyse_open_utc_after_date(d_iso: str) -> int:
    """Strictly causal D+1 09:30 ET open UTC epoch for date-only OSINT records."""
    d = datetime.fromisoformat(d_iso[:10]).date() + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return int(datetime.combine(d, dt_time(9, 30), tzinfo=_NY_TZ).astimezone(_UTC_TZ).timestamp())


def _session_bucket_et(dt_utc: datetime) -> str:
    ny = dt_utc.astimezone(_NY_TZ)
    if ny.weekday() >= 5:
        return "weekend"
    m = ny.hour * 60 + ny.minute
    if m < 9 * 60 + 30:
        return "premarket"
    if m < 10 * 60 + 30:
        return "rth_open_hr"
    if m < 14 * 60 + 30:
        return "rth_midday"
    if m < 16 * 60:
        return "rth_power_hr"
    return "afterhours"


def _measure_event_trajectory(
    sym_arr: Dict[str, np.ndarray],
    spy_arr: Dict[str, np.ndarray],
    clock_ep: int,
    *,
    is_date_only: bool = False,
) -> Optional[Dict[str, float]]:
    """Computes SPY-adjusted abnormal returns (CAR) & RVOL around `clock_ep` using strictly
    causal intra-source 5m bars (`entry_px = open[k]` where `ts_utc[k] >= clock_ep`)."""
    ts = sym_arr["ts_utc"]
    if ts.shape[0] < 30:
        return None
    k = int(np.searchsorted(ts, int(clock_ep), side="left"))
    if k >= ts.shape[0] - 1:
        return None
    # Guard against stale mapping (> 5 calendar days gap to next trading bar)
    if int(ts[k]) - int(clock_ep) > 5 * 86400:
        return None

    epx = float(sym_arr["open"][k])
    if not (math.isfinite(epx) and epx > 1.0):
        return None

    # SPY benchmark at exact same entry bar timestamp
    spy_ts = spy_arr["ts_utc"]
    sk = int(np.searchsorted(spy_ts, int(ts[k]), side="left"))
    if sk >= spy_ts.shape[0] or abs(int(spy_ts[sk]) - int(ts[k])) > 600:
        return None
    spy_epx = float(spy_arr["open"][sk])
    if spy_epx <= 0.0:
        return None

    entry_dt_ny = datetime.fromtimestamp(int(ts[k]), tz=_UTC_TZ).astimezone(_NY_TZ)
    entry_date_int = entry_dt_ny.year * 10000 + entry_dt_ny.month * 100 + entry_dt_ny.day
    out: Dict[str, float] = {
        "entry_date_int": float(entry_date_int),
        "entry_px": epx,
        "entry_bar_ep": float(ts[k]),
    }

    # Pre-event drift (t-60m -> t0 open) & prior-close overnight gap (for leakage detection!)
    if k >= 12 and not is_date_only:
        pre_px = float(sym_arr["open"][k - 12])
        spy_pre = float(spy_arr["open"][max(0, sk - 12)])
        if pre_px > 0 and spy_pre > 0:
            out["pre_60m_car"] = (epx / pre_px - 1.0) - (spy_epx / spy_pre - 1.0)
    if k >= 1:
        prev_c = float(sym_arr["close"][k - 1])
        spy_pc = float(spy_arr["close"][max(0, sk - 1)])
        if prev_c > 0 and spy_pc > 0:
            out["gap_car"] = (epx / prev_c - 1.0) - (spy_epx / spy_pc - 1.0)

    # Same-session end index
    # Find session end (next >3h gap)
    eod_k = k
    while eod_k + 1 < ts.shape[0] and (int(ts[eod_k + 1]) - int(ts[eod_k])) <= 10800:
        eod_k += 1

    # Intraday CAR horizons (+5m, +15m, +30m, +60m, +120m, EOD)
    for h_name, off in (
        ("car_5m", 0),   # close of entry bar itself (5m after open[k])
        ("car_15m", 2),
        ("car_30m", 5),
        ("car_60m", 11),
        ("car_120m", 23),
    ):
        tk = k + off
        if tk <= eod_k and tk < ts.shape[0]:
            stk = int(np.searchsorted(spy_ts, int(ts[tk]), side="left"))
            if stk < spy_ts.shape[0] and abs(int(spy_ts[stk]) - int(ts[tk])) <= 600:
                r_s = float(sym_arr["close"][tk]) / epx - 1.0
                r_m = float(spy_arr["close"][stk]) / spy_epx - 1.0
                out[h_name] = r_s - r_m
                out[h_name.replace("car_", "raw_")] = r_s

    # Session EOD CAR
    s_eod = int(np.searchsorted(spy_ts, int(ts[eod_k]), side="left"))
    if s_eod < spy_ts.shape[0] and abs(int(spy_ts[s_eod]) - int(ts[eod_k])) <= 600:
        r_eod = float(sym_arr["close"][eod_k]) / epx - 1.0
        m_eod = float(spy_arr["close"][s_eod]) / spy_epx - 1.0
        out["car_eod"] = r_eod - m_eod
        out["raw_eod"] = r_eod

    # Multi-session horizons (+1D, +3D, +5D closes) + MFE/MAE over +3D!
    cur_k = eod_k
    sess_end_ks: List[int] = [eod_k]
    for _ in range(5):
        nxt = cur_k + 1
        if nxt >= ts.shape[0]:
            break
        while nxt + 1 < ts.shape[0] and (int(ts[nxt + 1]) - int(ts[nxt])) <= 10800:
            nxt += 1
        sess_end_ks.append(nxt)
        cur_k = nxt

    for d_off in (1, 3, 5):
        if d_off < len(sess_end_ks):
            dk = sess_end_ks[d_off]
            sdk = int(np.searchsorted(spy_ts, int(ts[dk]), side="left"))
            if sdk < spy_ts.shape[0] and abs(int(spy_ts[sdk]) - int(ts[dk])) <= 600:
                r_d = float(sym_arr["close"][dk]) / epx - 1.0
                m_d = float(spy_arr["close"][sdk]) / spy_epx - 1.0
                out[f"car_{d_off}d"] = r_d - m_d
                out[f"raw_{d_off}d"] = r_d

    # MFE & MAE over next 3 sessions (using intrabar 5m High/Low!)
    k3_end = sess_end_ks[min(3, len(sess_end_ks) - 1)]
    if k3_end > k:
        hi_max = float(np.max(sym_arr["high"][k : k3_end + 1]))
        lo_min = float(np.min(sym_arr["low"][k : k3_end + 1]))
        out["mfe_3d"] = hi_max / epx - 1.0
        out["mae_3d"] = lo_min / epx - 1.0

    # Post-event 15m volume ratio vs trailing 5-day average volume per bar
    if k >= 30:
        post_v = float(np.mean(sym_arr["volume"][k : min(k + 3, eod_k + 1)]))
        pre_v = float(np.median(sym_arr["volume"][max(0, k - 390) : k]))
        if pre_v > 0:
            out["rvol_15m"] = min(50.0, post_v / pre_v)

    return out


def _summarize_cohort_cell(
    rows: Sequence[Dict[str, Any]],
    *,
    horizons: Sequence[str] = ("pre_60m_car", "car_15m", "car_60m", "car_eod", "car_1d", "car_3d", "car_5d"),
    n_trials: int = 30,
    rt_cost: float = 0.0020,
) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    res: Dict[str, Any] = {"n": n}
    lats = [r["latency_min"] for r in rows if r.get("latency_min") is not None and math.isfinite(r["latency_min"])]
    res["med_latency_min"] = round(float(np.median(lats)), 1) if lats else None
    rvols = [r["rvol_15m"] for r in rows if r.get("rvol_15m") is not None]
    res["med_rvol_15m"] = round(float(np.median(rvols)), 2) if rvols else None

    for hk in horizons:
        vals = [(int(r["entry_date_int"]), float(r[hk]) * float(r["sign"])) for r in rows if hk in r and math.isfinite(r[hk])]
        if not vals:
            continue
        arr = np.array([v for _, v in vals], dtype=np.float64)
        by_d: Dict[int, List[float]] = defaultdict(list)
        for di, v in vals:
            by_d[di].append(v)
        d_means = np.array([float(np.mean(v)) for _, v in sorted(by_d.items())], dtype=np.float64)
        n_d = int(d_means.size)
        t_c = float(np.mean(d_means) / (np.std(d_means, ddof=1) / math.sqrt(n_d))) if n_d >= 3 and np.std(d_means, ddof=1) > 1e-12 else 0.0
        p_val = max(1e-12, min(1.0, 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t_c) / math.sqrt(2.0))))))
        net = arr - (0.0 if hk.startswith("pre_") else rt_cost)
        pos_s = float(np.sum(net[net > 0]))
        neg_s = float(-np.sum(net[net < 0]))
        pf = pos_s / neg_s if neg_s > 1e-12 else (99.0 if pos_s > 0 else 0.0)
        res[hk] = {
            "n": int(arr.size),
            "n_dates": n_d,
            "mean_pct": round(float(np.mean(arr) * 100.0), 3),
            "med_pct": round(float(np.median(arr) * 100.0), 3),
            "win_rate": round(float(np.mean(arr > 0)), 4),
            "pf_net": round(min(99.0, pf), 3),
            "t_clust": round(t_c, 3),
            "p_val": round(p_val, 6),
            "dsr": round(compute_dsr(d_means, n_trials=n_trials), 4) if n_d >= 5 else 0.0,
        }
    return res


def run_dual_clock_osint_event_study(
    *,
    store_path: Path | str = DEFAULT_STORE_PATH,
    disc_db_path: Path | str = DEFAULT_DISC_DB_PATH,
    mem_db_path: Path | str = DEFAULT_MEM_DB,
    sed_db_path: Path | str = DEFAULT_SED_DB,
    min_dollar_vol: float = 10_000_000.0,
    max_events_per_kind: int = 4000,
) -> Dict[str, Any]:
    """Runs the comprehensive Dual-Clock (Publication vs Actionable-Receipt) OSINT & Catalyst
    5-Minute Event Study across all 34 catalyst kinds, `sediment_ledger` source domains,
    `osint_radar_signals`, and cross-correlations with `ci_forecasts` & price/VWAP regimes."""
    store = Intraday5mStore(store_path, cache_size=2500)
    spy_arr = store.get_arrays("SPY", with_derived=False)
    if spy_arr is None:
        raise RuntimeError("SPY missing in 5m store")

    # Eligible liquid symbols in 5m store
    liq_set = set(store.list_symbols(min_dollar_vol=min_dollar_vol, min_sessions=40, min_close=3.0))
    meta = store.get_meta()
    d_min = str(meta.get("min_date") or "2026-07-06")
    d_max = str(meta.get("max_date") or "2026-12-04")

    # Preload ci_forecasts lookup index by (symbol, date) for OSINT x ci-proto alignment analysis!
    ci_by_sym_day: Dict[Tuple[str, str], List[Tuple[int, float, float]]] = defaultdict(list)
    if Path(mem_db_path).is_file():
        with closing(sqlite3.connect(f"file:{Path(mem_db_path).as_posix()}?mode=ro", uri=True, timeout=30.0)) as mc:
            rows_ci = mc.execute(
                """
                SELECT symbol, origin_ts, origin_spot, cal_quantiles_json, analog_summary_json
                FROM ci_forecasts
                WHERE horizon_key = 'daily_5d' AND template_id = 'T2'
                  AND origin_spot > 0 AND cal_quantiles_json IS NOT NULL
                """
            ).fetchall()
            for s_c, ots, osp, cqj, asj in rows_ci:
                dt_c = _parse_ts(ots)
                if dt_c is None:
                    continue
                try:
                    qo = json.loads(cqj)
                    q50 = float(qo.get("q50") or qo.get("0.5") or osp) if isinstance(qo, dict) else float(qo[4])
                    med_ret = q50 / float(osp) - 1.0
                except Exception:
                    continue
                awr = 0.5
                if asj:
                    try:
                        ao = json.loads(asj)
                        awr = float(ao.get("analog_win_rate") or 0.5)
                    except Exception:
                        pass
                ci_by_sym_day[(str(s_c).upper(), dt_c.strftime("%Y-%m-%d"))].append((int(dt_c.timestamp()), med_ret, awr))

    # --- 1. Load & evaluate discovery.db:catalysts (all 34 kinds, deduplicated by symbol+kind+day!) ---
    pub_records_by_cell: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    act_records_by_cell: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    session_records_by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    osint_x_price_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    osint_x_ci_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    osint_focus_kinds = {
        "sec_8-K", "sec_6-K", "sec_10-Q", "sec_10-K", "sec_8-K/A", "sec_424B5", "sec_S-3", "sec_S-1",
        "sec_form4_cluster", "sec_xbrl_facts", "federal_award_match", "politician_trade",
        "cyber_vendor_match", "earnings_pead", "llm_earnings", "llm_merger", "llm_contract",
        "llm_approval", "llm_risk", "llm_capital", "llm_news", "news", "analyst", "momentum_hype",
        "growth_catalyst", "hype_catalyst", "contract", "approval", "merger", "risk",
    }

    with closing(sqlite3.connect(f"file:{Path(disc_db_path).as_posix()}?mode=ro", uri=True, timeout=30.0)) as dc:
        # Map article_id -> (published_at, received_at, source)
        art_map: Dict[str, Tuple[str, str, str]] = {}
        for aid, pa, ra, src in dc.execute(
            "SELECT id, published_at, received_at, source FROM articles WHERE substr(published_at,1,10) BETWEEN ? AND ?",
            (d_min, d_max),
        ):
            if aid:
                art_map[str(aid)] = (str(pa or ""), str(ra or ""), str(src or ""))

        for kind in sorted(osint_focus_kinds):
            rows_k = dc.execute(
                """
                SELECT symbol, direction, score, observed_at, payload
                FROM catalysts
                WHERE kind = ? AND substr(observed_at, 1, 10) BETWEEN ? AND ?
                ORDER BY observed_at ASC
                """,
                (kind, d_min, d_max),
            ).fetchall()
            if not rows_k:
                continue

            # Deduplicate repeated alerts for same (symbol, kind, calendar_day) keeping highest score
            dedup: Dict[Tuple[str, str], Tuple[str, float, float, str, str]] = {}
            for sym_r, dir_r, sc_r, obs_r, pl_r in rows_k:
                su = str(sym_r or "").strip().upper()
                if su not in liq_set:
                    continue
                dk = (su, str(obs_r)[:10])
                sc_f = float(sc_r or 0.0)
                if dk not in dedup or sc_f > dedup[dk][2]:
                    dedup[dk] = (su, float(dir_r or 0.0), sc_f, str(obs_r or ""), str(pl_r or ""))

            # Evenly subsample if > max_events_per_kind
            items = list(dedup.values())
            if len(items) > max_events_per_kind:
                step = len(items) / float(max_events_per_kind)
                items = [items[int(i * step)] for i in range(max_events_per_kind)]

            for su, dir_f, sc_f, obs_s, pl_s in items:
                sym_arr = store.get_arrays(su, with_derived=False)
                if sym_arr is None:
                    continue
                try:
                    pl = json.loads(pl_s) if pl_s else {}
                except Exception:
                    pl = {}
                aid = str(pl.get("article_id") or "")
                art_pub, art_rec, _ = art_map.get(aid, ("", "", ""))

                # Determine Clock A (t_pub) and Clock B (t_act)
                raw_pub = (
                    pl.get("filing_accepted_at")
                    or pl.get("published_at")
                    or art_pub
                    or pl.get("disclosed_at")
                    or pl.get("award_date")
                    or obs_s
                )
                raw_rec = pl.get("first_received_at") or pl.get("received_at") or art_rec or pl.get("extracted_at") or obs_s

                is_do = _is_date_only_str(raw_pub)
                dt_pub = _parse_ts(raw_pub)
                dt_rec = _parse_ts(raw_rec)
                if dt_pub is None:
                    continue

                if is_do:
                    pub_ep = _next_nyse_open_utc_after_date(str(raw_pub)[:10])
                    cohort = "B_date_only"
                    # For date-only OSINT, actionable clock is max(D+1 open, first_received_at)
                    rec_ep = int(dt_rec.timestamp()) if (dt_rec is not None and not _is_date_only_str(raw_rec)) else pub_ep
                    act_ep = max(pub_ep, rec_ep)
                    lat_min = max(0.0, (act_ep - pub_ep) / 60.0)
                    sess_bkt = "date_only_next_open"
                else:
                    pub_ep = int(dt_pub.timestamp())
                    cohort = "A_intraday"
                    rec_ep = int(dt_rec.timestamp()) if (dt_rec is not None and not _is_date_only_str(raw_rec)) else pub_ep
                    act_ep = max(pub_ep, rec_ep)
                    lat_min = max(0.0, (act_ep - pub_ep) / 60.0)
                    sess_bkt = _session_bucket_et(dt_pub)

                # Directional sign: +1 for positive catalysts, -1 for negative/risk/dilution/cyber, +1 neutral (raw CAR)
                if dir_f > 0.05:
                    dir_lbl, sign = "POS", 1.0
                elif dir_f < -0.05:
                    dir_lbl, sign = "NEG", -1.0
                else:
                    dir_lbl, sign = "NEU", 1.0

                cell_key = f"{kind}|{dir_lbl}|{cohort}"
                tr_pub = _measure_event_trajectory(sym_arr, spy_arr, pub_ep, is_date_only=is_do)
                if tr_pub is not None:
                    tr_pub["sign"] = sign
                    tr_pub["latency_min"] = lat_min
                    tr_pub["symbol"] = su
                    tr_pub["kind"] = kind
                    tr_pub["dir_lbl"] = dir_lbl
                    pub_records_by_cell[cell_key].append(tr_pub)
                    if dir_lbl != "NEU" and not is_do:
                        session_records_by_bucket[f"{dir_lbl}|{sess_bkt}"].append(tr_pub)

                tr_act = tr_pub if act_ep == pub_ep else _measure_event_trajectory(sym_arr, spy_arr, act_ep, is_date_only=is_do)
                if tr_act is not None:
                    tr_act["sign"] = sign
                    tr_act["latency_min"] = lat_min
                    tr_act["symbol"] = su
                    tr_act["kind"] = kind
                    tr_act["dir_lbl"] = dir_lbl
                    act_records_by_cell[cell_key].append(tr_act)

                    # Cross-correlation 1: OSINT x Pre-event price state (oversold vs extended gap)
                    gap_c = tr_act.get("gap_car", 0.0)
                    if dir_lbl in ("POS", "NEG"):
                        if (dir_lbl == "POS" and gap_c <= -0.015) or (dir_lbl == "NEG" and gap_c >= 0.015):
                            osint_x_price_records[f"{dir_lbl}|CONTRARIAN_PULLBACK"].append(tr_act)
                        elif (dir_lbl == "POS" and gap_c >= 0.025) or (dir_lbl == "NEG" and gap_c <= -0.025):
                            osint_x_price_records[f"{dir_lbl}|CHASE_ALREADY_MOVED"].append(tr_act)
                        else:
                            osint_x_price_records[f"{dir_lbl}|FRESH_UNMOVED"].append(tr_act)

                    # Cross-correlation 2: OSINT x ci-proto alignment (strictly causal prior/same-day T2 forecast)
                    ed_iso = f"{int(tr_act['entry_date_int']) // 10000:04d}-{(int(tr_act['entry_date_int']) // 100) % 100:02d}-{int(tr_act['entry_date_int']) % 100:02d}"
                    ci_hits = [x for x in ci_by_sym_day.get((su, ed_iso), []) if x[0] <= act_ep]
                    if ci_hits and dir_lbl in ("POS", "NEG"):
                        _, ci_med, ci_awr = ci_hits[-1]
                        aligned = (dir_lbl == "POS" and ci_med > 0.002) or (dir_lbl == "NEG" and ci_med < -0.002)
                        opposed = (dir_lbl == "POS" and ci_med < -0.002) or (dir_lbl == "NEG" and ci_med > 0.002)
                        if aligned:
                            osint_x_ci_records[f"OSINT_{dir_lbl}_AND_CI_ALIGNED"].append(tr_act)
                        elif opposed:
                            osint_x_ci_records[f"OSINT_{dir_lbl}_VS_CI_OPPOSED"].append(tr_act)

    # --- 2. Audit sediment_ledger.db:feed_sediment source domains at 5m resolution ---
    domain_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if Path(sed_db_path).is_file():
        with closing(sqlite3.connect(f"file:{Path(sed_db_path).as_posix()}?mode=ro", uri=True, timeout=30.0)) as sc:
            sed_rows = sc.execute(
                """
                SELECT ticker, source_domain, published_at, ingested_at, sentiment_score, predicted_direction
                FROM feed_sediment
                WHERE substr(published_at, 1, 10) BETWEEN ? AND ?
                  AND abs(sentiment_score) >= 0.25
                ORDER BY published_at ASC
                """,
                (d_min, d_max),
            ).fetchall()
            seen_sed = set()
            for tk, dom, pa, ia, sent, pdir in sed_rows:
                su = str(tk or "").strip().upper()
                if su not in liq_set:
                    continue
                dk = (su, str(dom), str(pa)[:10])
                if dk in seen_sed:
                    continue
                seen_sed.add(dk)
                dt_p = _parse_ts(pa)
                dt_i = _parse_ts(ia)
                if dt_p is None:
                    continue
                sym_arr = store.get_arrays(su, with_derived=False)
                if sym_arr is None:
                    continue
                act_ep = max(int(dt_p.timestamp()), int(dt_i.timestamp()) if dt_i else int(dt_p.timestamp()))
                tr = _measure_event_trajectory(sym_arr, spy_arr, act_ep, is_date_only=False)
                if tr is None:
                    continue
                tr["sign"] = 1.0 if float(sent or 0.0) > 0 else -1.0
                tr["latency_min"] = max(0.0, (act_ep - int(dt_p.timestamp())) / 60.0)
                domain_records[str(dom or "unknown").lower()].append(tr)

    # --- 3. Summarize all OSINT cells (Pub vs Act + Latency Decay + BH-FDR) ---
    n_cells = max(1, len(pub_records_by_cell))
    cell_summaries = []
    for ck in sorted(pub_records_by_cell.keys()):
        if len(pub_records_by_cell[ck]) < 15:
            continue
        spub = _summarize_cohort_cell(pub_records_by_cell[ck], n_trials=n_cells)
        sact = _summarize_cohort_cell(act_records_by_cell.get(ck, []), n_trials=n_cells)
        pub_1d = (spub.get("car_1d") or {}).get("mean_pct", 0.0)
        act_1d = (sact.get("car_1d") or {}).get("mean_pct", 0.0)
        pub_60 = (spub.get("car_60m") or {}).get("mean_pct", 0.0)
        act_60 = (sact.get("car_60m") or {}).get("mean_pct", 0.0)
        cell_summaries.append({
            "cell": ck,
            "n_pub": spub.get("n", 0),
            "n_act": sact.get("n", 0),
            "med_latency_min": spub.get("med_latency_min"),
            "med_rvol_15m": spub.get("med_rvol_15m"),
            "pub": spub,
            "act": sact,
            "latency_decay_60m_pct": round(pub_60 - act_60, 3),
            "latency_decay_1d_pct": round(pub_1d - act_1d, 3),
            "p_val_act_1d": (sact.get("car_1d") or {}).get("p_val", 1.0),
            "p_val_act_3d": (sact.get("car_3d") or {}).get("p_val", 1.0),
        })

    q_1d = compute_bh_fdr_qvalues([c["p_val_act_1d"] for c in cell_summaries])
    q_3d = compute_bh_fdr_qvalues([c["p_val_act_3d"] for c in cell_summaries])
    for c, q1, q3 in zip(cell_summaries, q_1d, q_3d):
        c["fdr_q_act_1d"] = q1
        c["fdr_q_act_3d"] = q3

    # Top source domains (>= 30 events)
    domain_summaries = []
    for dom, drows in sorted(domain_records.items(), key=lambda kv: -len(kv[1])):
        if len(drows) < 30:
            continue
        sd = _summarize_cohort_cell(drows, horizons=("pre_60m_car", "car_15m", "car_60m", "car_eod", "car_1d", "car_3d"), n_trials=40)
        domain_summaries.append({"domain": dom, **sd})

    return {
        "generated_at": datetime.now(_UTC_TZ).isoformat(),
        "window": f"{d_min} .. {d_max}",
        "liquid_symbols_eligible": len(liq_set),
        "catalyst_cells": cell_summaries,
        "by_session_bucket": {k: _summarize_cohort_cell(v, n_trials=12) for k, v in sorted(session_records_by_bucket.items())},
        "osint_x_price_state": {k: _summarize_cohort_cell(v, n_trials=6) for k, v in sorted(osint_x_price_records.items())},
        "osint_x_ci_proto": {k: _summarize_cohort_cell(v, n_trials=6) for k, v in sorted(osint_x_ci_records.items())},
        "top_source_domains": domain_summaries[:30],
    }
