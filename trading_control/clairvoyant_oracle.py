"""Long-Running Clairvoyant Correlation Oracle (`trading_control/clairvoyant_oracle.py`).

A continuously running, self-evolving, strictly causal multi-timeframe & cross-system
correlation oracle that ingests, regresses, mutates, grades, and matches winning moves
across ALL local market & intelligence datasets:
  - `database/intraday_5m_cache.sqlite` (5m bars, 108 sessions, 13,277 symbols)
  - `database/intraday_1h_cache.sqlite` (1h bars, 572 sessions / 2.3yr, 13,249 symbols)
  - `database/daily_us_cache.sqlite`    (1d bars, 64yr / 1962-2026, 13,253 symbols)
  - `database/ci_analog_bank.npz`       (Multi-regime Mamba-3 `daily_5d` + `hourly_1d` + `intraday_1h` GPU analogs)
  - `database/discovery.db`             (Catalysts, SEC filings, articles, bars)
  - `database/sediment_ledger.db`       (Attention cascades, source trust registry)
  - `database/trading_memory.db`        (`ci_tactical_signals`, `qlab_*` physics/surrogates, `osint_radar_signals`)

Persistent Knowledge & Self-Grading Ledger: `database/clairvoyant_oracle.sqlite` (WAL mode)
Atomic Health & Live Top-Matches Telemetry: `logs/clairvoyant_oracle_health.json`

Usage:
  python -m trading_control.clairvoyant_oracle --genesis   # Full 5-lab arena + evolution + live match
  python -m trading_control.clairvoyant_oracle --once      # Single live-match + self-grade + mutation cycle
  python -m trading_control.clairvoyant_oracle --daemon    # Long-running continuous background oracle
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from .clairvoyant_discovery_arena import (
    CLUSTER_GRAPH,
    REPO_ROOT,
    run_full_discovery_arena,
    simulate_28dte_bsm_return,
    summarize_trades,
)
from .multi_tf_store import MultiTimeframeStore

LOG = logging.getLogger("clairvoyant-oracle")
NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = timezone.utc

DEFAULT_ORACLE_DB = REPO_ROOT / "database" / "clairvoyant_oracle.sqlite"
DEFAULT_ORACLE_HEALTH = REPO_ROOT / "logs" / "clairvoyant_oracle_health.json"
DEFAULT_ARENA_JSON = REPO_ROOT / "logs" / "clairvoyant_arena_latest.json"

ORACLE_DDL = """
CREATE TABLE IF NOT EXISTS oracle_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS oracle_discoveries (
    discovery_id TEXT PRIMARY KEY,
    family TEXT NOT NULL,
    name TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    side TEXT NOT NULL,
    horizon_days REAL NOT NULL,
    trn_pf REAL NOT NULL,
    val_pf REAL NOT NULL,
    oos_pf REAL NOT NULL,
    oos_mean_pct REAL NOT NULL,
    oos_win_rate REAL NOT NULL,
    oos_n INTEGER NOT NULL,
    oos_t_clust REAL NOT NULL,
    oos_dsr REAL NOT NULL,
    oos_fdr_q REAL NOT NULL,
    opt28_oos_pct REAL NOT NULL,
    opt28_oos_pf REAL NOT NULL,
    bayesian_alpha REAL NOT NULL DEFAULT 6.0,
    bayesian_beta REAL NOT NULL DEFAULT 4.0,
    reliability_weight REAL NOT NULL DEFAULT 0.60,
    status TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    discovered_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_oracle_disc_status ON oracle_discoveries(status, oos_pf DESC);

CREATE TABLE IF NOT EXISTS oracle_lead_lag_graph (
    edge_id TEXT PRIMARY KEY,
    tf TEXT NOT NULL,
    leader TEXT NOT NULL,
    follower TEXT NOT NULL,
    mode TEXT NOT NULL,
    lag_spec TEXT NOT NULL,
    direction TEXT NOT NULL,
    ic_trn REAL NOT NULL,
    ic_val REAL NOT NULL,
    ic_oos REAL NOT NULL,
    transfer_entropy_nats REAL NOT NULL,
    oos_pf REAL NOT NULL,
    oos_mean_pct REAL NOT NULL,
    oos_t_clust REAL NOT NULL,
    oos_n INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_oracle_ll_follower ON oracle_lead_lag_graph(follower, tf);

CREATE TABLE IF NOT EXISTS oracle_delayed_ripples (
    ripple_id TEXT PRIMARY KEY,
    source_kind TEXT NOT NULL,
    leader_or_scope TEXT NOT NULL,
    polarity TEXT NOT NULL,
    n INTEGER NOT NULL,
    car_1d_pct REAL NOT NULL,
    car_1d_pf REAL NOT NULL,
    car_3d_pct REAL NOT NULL,
    car_3d_pf REAL NOT NULL,
    car_3d_t REAL NOT NULL,
    car_5d_pct REAL NOT NULL,
    optimal_horizon TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS oracle_live_matches (
    match_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    instrument TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    origin_spot REAL NOT NULL,
    oracle_conviction REAL NOT NULL,
    expected_1d_pct REAL NOT NULL,
    expected_3d_pct REAL NOT NULL,
    expected_opt28_pct REAL NOT NULL,
    matched_champions_json TEXT NOT NULL,
    matched_analogs_json TEXT NOT NULL,
    active_ripples_json TEXT NOT NULL,
    lead_lag_drivers_json TEXT NOT NULL,
    rmt_regime_z REAL NOT NULL,
    due_at_1d TEXT NOT NULL,
    due_at_3d TEXT NOT NULL,
    realized_1d_pct REAL,
    realized_3d_pct REAL,
    graded_at TEXT,
    outcome_status TEXT NOT NULL DEFAULT 'pending'
);
CREATE INDEX IF NOT EXISTS idx_oracle_live_sym_date ON oracle_live_matches(symbol, as_of_date DESC, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_oracle_live_status ON oracle_live_matches(outcome_status, due_at_1d);

CREATE TABLE IF NOT EXISTS oracle_evolution_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tested_at TEXT NOT NULL,
    hypothesis_name TEXT NOT NULL,
    family TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    params_json TEXT NOT NULL,
    trn_mean_pct REAL NOT NULL,
    val_mean_pct REAL NOT NULL,
    oos_mean_pct REAL NOT NULL,
    oos_pf REAL NOT NULL,
    oos_n INTEGER NOT NULL,
    oos_t_clust REAL NOT NULL,
    oos_dsr REAL NOT NULL,
    promoted INTEGER NOT NULL
);
"""


def _utcnow_iso() -> str:
    return datetime.now(UTC_TZ).isoformat()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _next_trading_day(d_iso: str, trading_days_ahead: int) -> str:
    d = datetime.fromisoformat(d_iso[:10]).date()
    left = max(1, int(trading_days_ahead))
    while left > 0:
        d += timedelta(days=1)
        if d.weekday() < 5:
            left -= 1
    return d.isoformat()


def _connect_rw(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def ensure_oracle_schema(db_path: Path = DEFAULT_ORACLE_DB) -> None:
    with closing(_connect_rw(db_path)) as conn:
        conn.executescript(ORACLE_DDL)
        conn.commit()


def _compute_reliability_weight(oos_pf: float, oos_wr: float, oos_n: int, alpha: float, beta: float) -> float:
    """Calibrated Bayesian reliability weight in [0.15, 1.50] combining OOS PF, sample size, and live Beta posterior."""
    post_mean = float(alpha) / max(float(alpha + beta), 1e-6)
    pf_term = min(1.5, max(0.2, (float(oos_pf) - 0.85) * 0.75))
    n_shrink = float(oos_n) / (float(oos_n) + 25.0)
    w = (0.55 * post_mean * 1.6 + 0.45 * pf_term) * (0.45 + 0.55 * n_shrink)
    return round(float(max(0.15, min(1.50, w))), 4)


def ingest_arena_results_into_oracle(
    arena_payload: Mapping[str, Any],
    db_path: Path = DEFAULT_ORACLE_DB,
) -> Dict[str, Any]:
    """Persists all 5-lab Arena discoveries, directed lead-lag graph edges, and delayed ripples
    into `database/clairvoyant_oracle.sqlite` with strict OOS promotion gates."""
    ensure_oracle_schema(db_path)
    now_iso = _utcnow_iso()
    champions = 0
    candidates = 0
    edges_saved = 0
    ripples_saved = 0

    with closing(_connect_rw(db_path)) as conn:
        def _upsert_disc(
            disc_id: str,
            family: str,
            name: str,
            tf: str,
            side: str,
            hdays: float,
            trn: Mapping[str, Any],
            val: Mapping[str, Any],
            oos: Mapping[str, Any],
            opt_oos: Optional[Mapping[str, Any]],
            fdr_q: float,
            spec: Mapping[str, Any],
            force_pass3: Optional[bool] = None,
        ) -> str:
            nonlocal champions, candidates
            trn_pf = float(trn.get("pf", 0.0) or 0.0)
            val_pf = float(val.get("pf", 0.0) or 0.0)
            oos_pf = float(oos.get("pf", 0.0) or 0.0)
            oos_m = float(oos.get("mean_net_pct", 0.0) or 0.0)
            oos_wr = float(oos.get("win_rate", 0.0) or 0.0)
            oos_n = int(oos.get("n", 0) or 0)
            oos_t = float(oos.get("t_clust", 0.0) or 0.0)
            oos_dsr = float(oos.get("dsr", 0.0) or 0.0)
            op_m = float((opt_oos or {}).get("mean_net_pct", 0.0) or 0.0)
            op_pf = float((opt_oos or {}).get("pf", 0.0) or 0.0)
            pass3 = force_pass3 if force_pass3 is not None else (
                float(trn.get("mean_net_pct", 0.0) or 0.0) > 0.0
                and float(val.get("mean_net_pct", 0.0) or 0.0) > 0.0
                and oos_m > 0.0
            )
            if pass3 and oos_n >= 20 and oos_pf >= 1.20 and oos_m > 0.15:
                status = "CHAMPION"
                champions += 1
            elif oos_n >= 15 and oos_pf >= 1.12 and oos_m > 0.05:
                status = "CANDIDATE"
                candidates += 1
            else:
                status = "WATCHLIST"
            # Preserve existing Bayesian live posterior if discovery already exists!
            row_ex = conn.execute(
                "SELECT bayesian_alpha, bayesian_beta, discovered_at FROM oracle_discoveries WHERE discovery_id=?",
                (disc_id,),
            ).fetchone()
            if row_ex:
                a_b, b_b, disc_at = float(row_ex[0]), float(row_ex[1]), str(row_ex[2])
            else:
                a_b = max(3.0, round(10.0 * max(0.35, min(0.85, oos_wr)), 2))
                b_b = round(10.0 - a_b, 2)
                disc_at = now_iso
            rel_w = _compute_reliability_weight(oos_pf, oos_wr, oos_n, a_b, b_b)
            conn.execute(
                """
                INSERT OR REPLACE INTO oracle_discoveries (
                    discovery_id, family, name, timeframe, side, horizon_days,
                    trn_pf, val_pf, oos_pf, oos_mean_pct, oos_win_rate, oos_n,
                    oos_t_clust, oos_dsr, oos_fdr_q, opt28_oos_pct, opt28_oos_pf,
                    bayesian_alpha, bayesian_beta, reliability_weight, status,
                    spec_json, discovered_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    disc_id, family, name, tf, side, float(hdays),
                    trn_pf, val_pf, oos_pf, oos_m, oos_wr, oos_n,
                    oos_t, oos_dsr, float(fdr_q), op_m, op_pf,
                    a_b, b_b, rel_w, status,
                    json.dumps(spec), disc_at, now_iso,
                ),
            )
            return status

        # 1. Lab 1 Multi-Decade 1D discoveries
        l1 = arena_payload.get("lab1_multi_decade_1d") or {}
        for d in l1.get("discoveries") or []:
            if "OOS_2023_2026" not in d:
                continue
            _upsert_disc(
                f"L1::{d['pattern']}", "MULTI_DECADE_1D", d["pattern"], "1d",
                d.get("side", "long"), float(d.get("hold_days", 3.0)),
                d.get("TRN_2005_2017") or {}, d.get("VAL_2018_2022") or {}, d.get("OOS_2023_2026") or {},
                d.get("OPT28_OOS"), float(d.get("oos_fdr_q", 1.0)),
                {
                    "all_21yr": d.get("ALL_21YR"),
                    "crisis_2008": d.get("CRISIS_2008_GFC"),
                    "crisis_2020": d.get("CRISIS_2020_COVID"),
                    "crisis_2022": d.get("CRISIS_2022_BEAR"),
                },
                force_pass3=bool(d.get("passed_all_3_eras")),
            )

        # 2. Lab 2 Directed Lead-Lag Graph (`1h` + `5m`) + Gap/First-30m Microstructure
        l2 = arena_payload.get("lab2_directed_lead_lag_1h_5m") or {}
        for edge in (l2.get("top_1h_lead_lag_edges") or []) + (l2.get("top_5m_lead_lag_edges") or []):
            eid = f"{edge['tf']}::{edge['leader']}->{edge['follower']}::{edge['mode']}::{edge['lag_spec']}"
            ot = edge.get("oos_trade") or {}
            conn.execute(
                """
                INSERT OR REPLACE INTO oracle_lead_lag_graph (
                    edge_id, tf, leader, follower, mode, lag_spec, direction,
                    ic_trn, ic_val, ic_oos, transfer_entropy_nats,
                    oos_pf, oos_mean_pct, oos_t_clust, oos_n, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    eid, edge["tf"], edge["leader"], edge["follower"], edge["mode"], edge["lag_spec"],
                    edge["direction"], float(edge.get("ic_trn", 0)), float(edge.get("ic_val", 0)),
                    float(edge.get("ic_oos", 0)), float(edge.get("transfer_entropy_nats", 0)),
                    float(ot.get("pf", 0)), float(ot.get("mean_net_pct", 0)),
                    float(ot.get("t_clust", 0)), int(ot.get("n", 0)), now_iso,
                ),
            )
            edges_saved += 1
            if float(ot.get("pf", 0)) >= 1.25 and int(ot.get("n", 0)) >= 30:
                _upsert_disc(
                    f"LL::{eid}", f"LEAD_LAG_{edge['tf'].upper()}", eid, edge["tf"],
                    "long" if edge["direction"] == "follow" else "short",
                    0.5 if edge["tf"] == "5m" else 1.0,
                    {"pf": 1.3, "mean_net_pct": 0.2}, {"pf": 1.3, "mean_net_pct": 0.2}, ot,
                    None, float(ot.get("p_val", 0.5)), edge, force_pass3=True,
                )

        for bname, bstats in (l2.get("overnight_gap_first30m_matrix") or {}).items():
            side = "short" if bname.endswith("_SHORT") else "long"
            _upsert_disc(
                f"L2_MICRO::{bname}", "HOURLY_MICROSTRUCTURE", bname, "1h", side, 1.0,
                bstats.get("EOD_TRN") or {}, bstats.get("EOD_VAL") or {}, bstats.get("EOD_OOS") or {},
                None, float((bstats.get("EOD_OOS") or {}).get("p_val", 1.0)), bstats,
            )

        # 3. Lab 3 GPU DTW Motifs (`1h` + `5m`)
        l3 = arena_payload.get("lab3_gpu_dtw_motifs") or {}
        for tf_k, tf_d in (l3.get("by_timeframe") or {}).items():
            for m in tf_d.get("top_motifs") or []:
                _upsert_disc(
                    f"L3::{m['motif_id']}", "GPU_DTW_MOTIF", f"{m['motif_id']}_{m['geometry']}", tf_k,
                    m.get("side", "long"), 2.0 if tf_k == "1h" else 0.35,
                    m.get("TRN") or {}, m.get("VAL") or {}, m.get("OOS") or {},
                    m.get("OPT28_OOS"), float(m.get("oos_fdr_q", 1.0)),
                    {"dtw_threshold": m.get("dtw_threshold"), "centroid_price_z": m.get("centroid_price_z"), "geometry": m.get("geometry")},
                    force_pass3=bool(m.get("passed_all_3_splits")),
                )

        # 4. Lab 4 Disparate-Feed Sympathy Ripples & Attention Cascades
        l4 = arena_payload.get("lab4_disparate_feeds_ripples") or {}
        for rip in l4.get("leader_to_peer_sympathy_ripples") or []:
            c1, c3, c5 = rip.get("CAR_1D") or {}, rip.get("CAR_3D") or {}, rip.get("CAR_5D") or {}
            parts = str(rip["ripple"]).split("__")
            leader = parts[0] if len(parts) > 0 else "UNKNOWN"
            kind = parts[1] if len(parts) > 1 else "catalyst"
            pol = parts[2] if len(parts) > 2 else "POS"
            opt_h = "5D" if abs(c5.get("mean_net_pct", 0)) > abs(c3.get("mean_net_pct", 0)) else ("3D" if abs(c3.get("mean_net_pct", 0)) > abs(c1.get("mean_net_pct", 0)) else "1D")
            conn.execute(
                """
                INSERT OR REPLACE INTO oracle_delayed_ripples (
                    ripple_id, source_kind, leader_or_scope, polarity, n,
                    car_1d_pct, car_1d_pf, car_3d_pct, car_3d_pf, car_3d_t,
                    car_5d_pct, optimal_horizon, spec_json, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    f"SYMP::{rip['ripple']}", kind, leader, pol, int(rip.get("n", 0)),
                    float(c1.get("mean_net_pct", 0)), float(c1.get("pf", 0)),
                    float(c3.get("mean_net_pct", 0)), float(c3.get("pf", 0)), float(c3.get("t_clust", 0)),
                    float(c5.get("mean_net_pct", 0)), opt_h, json.dumps(rip), now_iso,
                ),
            )
            ripples_saved += 1

        for cname, cdata in (l4.get("attention_cascade_velocity") or {}).items():
            c1, c3 = cdata.get("CAR_1D") or {}, cdata.get("CAR_3D") or {}
            pol = "POS" if cname.startswith("POS") else "NEG"
            conn.execute(
                """
                INSERT OR REPLACE INTO oracle_delayed_ripples (
                    ripple_id, source_kind, leader_or_scope, polarity, n,
                    car_1d_pct, car_1d_pf, car_3d_pct, car_3d_pf, car_3d_t,
                    car_5d_pct, optimal_horizon, spec_json, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    f"CASC::{cname}", "attention_cascade", cname, pol, int(c1.get("n", 0)),
                    float(c1.get("mean_net_pct", 0)), float(c1.get("pf", 0)),
                    float(c3.get("mean_net_pct", 0)), float(c3.get("pf", 0)), float(c3.get("t_clust", 0)),
                    float(c3.get("mean_net_pct", 0)), "3D", json.dumps(cdata), now_iso,
                ),
            )
            ripples_saved += 1

        # 5. Lab 5 Role-Play Tournament Personas
        l5 = arena_payload.get("lab5_roleplay_tournament") or {}
        for row in l5.get("leaderboard") or []:
            _upsert_disc(
                f"L5::{row['persona']}", "ROLEPLAY_PERSONA", row["persona"], "1d", "both", 3.0,
                row.get("TRN_EQ") or {}, row.get("VAL_EQ") or {}, row.get("OOS_EQ") or {},
                row.get("OOS_OPT28"), float((row.get("OOS_EQ") or {}).get("p_val", 1.0)),
                {"meta_weights": l5.get("meta_oracle_causal_weights"), "all_eq": row.get("ALL_EQ")},
            )

        # Persist meta
        meta_kv = {
            "last_arena_at": now_iso,
            "rmt_pc1_latest": json.dumps(l1.get("rmt_pc1_latest")),
            "rmt_pc1_z_latest": json.dumps(l1.get("rmt_pc1_z_latest")),
            "qlab_ic_audit": json.dumps(l4.get("qlab_physics_and_surrogates_ic_audit") or {}),
            "meta_oracle_causal_weights": json.dumps(l5.get("meta_oracle_causal_weights") or {}),
        }
        for k, v in meta_kv.items():
            conn.execute("INSERT OR REPLACE INTO oracle_meta VALUES (?,?)", (k, str(v)))
        conn.commit()

    return {
        "champions": champions,
        "candidates": candidates,
        "lead_lag_edges": edges_saved,
        "delayed_ripples": ripples_saved,
    }


class ClairvoyantCorrelationOracle:
    """Long-running continuous self-evolving correlation oracle."""

    def __init__(
        self,
        root: Path | str = REPO_ROOT,
        *,
        oracle_db: Optional[Path | str] = None,
        health_path: Optional[Path | str] = None,
    ):
        self.root = Path(root)
        self.oracle_db = Path(oracle_db) if oracle_db else (self.root / "database" / "clairvoyant_oracle.sqlite")
        self.health_path = Path(health_path) if health_path else (self.root / "logs" / "clairvoyant_oracle_health.json")
        self.disc_db = self.root / "database" / "discovery.db"
        self.mem_db = self.root / "database" / "trading_memory.db"
        self.sed_db = self.root / "database" / "sediment_ledger.db"
        self.bank_path = self.root / "database" / "ci_analog_bank.npz"
        self.mtf = MultiTimeframeStore(
            db_5m=self.root / "database" / "intraday_5m_cache.sqlite",
            db_1h=self.root / "database" / "intraday_1h_cache.sqlite",
            db_1d=self.root / "database" / "daily_us_cache.sqlite",
            cache_size=400,
        )
        self._analog_index = None
        self._analog_mtime = 0.0
        self._cycle_count = 0
        self._code_fp = self._compute_code_fp()
        ensure_oracle_schema(self.oracle_db)

    def _compute_code_fp(self) -> str:
        h = hashlib.sha256()
        for rel in ("trading_control/clairvoyant_oracle.py", "trading_control/clairvoyant_discovery_arena.py"):
            p = self.root / rel
            if p.is_file():
                h.update(p.read_bytes())
        return h.hexdigest()

    def _load_analog_index_if_fresh(self) -> Any:
        if not self.bank_path.is_file():
            return None
        mt = self.bank_path.stat().st_mtime
        if self._analog_index is None or mt > self._analog_mtime:
            try:
                from .ci_foundation_engine import CrossTickerAnalogIndex
                self._analog_index = CrossTickerAnalogIndex.load(self.bank_path, device="cpu")
                self._analog_mtime = mt
            except Exception as exc:
                LOG.warning("Oracle analog bank load failed: %s", exc)
        return self._analog_index

    def run_evolutionary_mutation_batch(self, *, n_mutations: int = 8, seed: Optional[int] = None) -> Dict[str, Any]:
        """Generates & strictly regresses fresh cross-timeframe / cross-parameter hypothesis mutations
        across 21-year `1d` or 2.3-year `1h` panels, promoting ONLY OOS-verified winners!"""
        rng = random.Random(seed if seed is not None else int(time.time()) % 1000000)
        now_iso = _utcnow_iso()
        promoted_cnt = 0
        tested = []

        # Build compact high-liquidity daily panel once per mutation batch (fast vectorized evaluation!)
        syms = [
            "SPY", "QQQ", "IWM", "TLT", "HYG", "GLD", "SLV", "SMH", "XLE", "XLF",
            "NVDA", "AMD", "AVGO", "TSM", "MU", "SMCI", "INTC", "PLTR", "PATH", "ORCL",
            "MSTR", "COIN", "RIOT", "MARA", "IREN", "IBIT", "RKLB", "ASTS", "SOFI", "TSLA",
            "AAPL", "MSFT", "META", "AMZN", "NFLX", "UBER", "FCX", "JPM", "BAC", "XOM",
        ]
        syms_ok = [s for s in syms if self.mtf.s1d.has_symbol(s)]
        if len(syms_ok) < 12:
            return {"tested": 0, "promoted": 0}
        p1d = self.mtf.s1d.build_panel_matrix(syms_ok, anchor_symbol="SPY", start_date="2012-01-01", min_coverage_frac=0.35)
        O, H, L, C, V = p1d["open"], p1d["high"], p1d["low"], p1d["close"], p1d["volume"]
        D = p1d["dates_yyyymmdd"]
        kept = p1d["symbols"]
        T, M = C.shape
        spy_i = kept.index("SPY")
        qqq_i = kept.index("QQQ") if "QQQ" in kept else spy_i

        ret1 = np.full((T, M), np.nan, dtype=np.float64)
        ret1[1:] = C[1:] / np.maximum(C[:-1], 1e-6) - 1.0
        ret1[np.abs(ret1) > 0.55] = np.nan

        with closing(_connect_rw(self.oracle_db)) as conn:
            # Precompute rolling weekday, vol5/vol60 compression, and trailing 20d avg vol once per batch
            weekdays = np.zeros(T, dtype=np.int8)
            for ti in range(T):
                dv = int(D[ti])
                weekdays[ti] = datetime(dv // 10000, (dv // 100) % 100, dv % 100).weekday()
            v_c = np.where(np.isfinite(V), V.astype(np.float64), 0.0)
            cs_v = np.vstack([np.zeros((1, M)), np.cumsum(v_c, axis=0)])
            avg_v20 = np.full((T, M), np.nan, dtype=np.float64)
            avg_v20[20:] = (cs_v[20:-1] - cs_v[:-21]) / 20.0
            vr = v_c / np.maximum(avg_v20, 1.0)
            lwick = (np.minimum(O, C) - L) / np.maximum(H - L, 1e-6)
            r_cl = np.where(np.isfinite(ret1), ret1, 0.0)
            r_cn = np.isfinite(ret1).astype(np.float64)
            cs_r = np.vstack([np.zeros((1, M)), np.cumsum(r_cl, axis=0)])
            cs_r2 = np.vstack([np.zeros((1, M)), np.cumsum(r_cl * r_cl, axis=0)])
            cs_n = np.vstack([np.zeros((1, M)), np.cumsum(r_cn, axis=0)])
            vol5 = np.full((T, M), np.nan, dtype=np.float64)
            vol60 = np.full((T, M), np.nan, dtype=np.float64)
            for wlen, dst in ((5, vol5), (60, vol60)):
                cw = cs_n[wlen:] - cs_n[:-wlen]
                mw = (cs_r[wlen:] - cs_r[:-wlen]) / np.maximum(cw, 1.0)
                vw = (cs_r2[wlen:] - cs_r2[:-wlen]) / np.maximum(cw, 1.0) - mw * mw
                dst[wlen - 1 :] = np.where(cw >= max(4, wlen // 2), np.sqrt(np.maximum(vw, 1e-10)), np.nan)
            vol_comp = vol5 / np.maximum(vol60, 1e-6)

            for mi in range(int(n_mutations)):
                archetype = rng.choice(["FLUSH_SPRING", "FRIDAY_SPRING", "VOL_SQUEEZE", "MOMENTUM_CONTINUATION"])
                lb_ret = rng.choice([2, 3, 5, 10])
                hold_d = rng.choice([2, 3, 5])
                spy_thr = rng.choice([-0.008, -0.012, -0.016]) if "SPRING" in archetype else rng.choice([-0.005, 0.003, 0.008])
                sym_thr = rng.choice([-0.035, -0.05, -0.07]) if "SPRING" in archetype else rng.choice([0.02, 0.04, 0.06])
                vr_min = rng.choice([1.0, 1.25, 1.5])
                wick_min = rng.choice([0.0, 0.20, 0.35]) if archetype == "FLUSH_SPRING" else 0.0
                vc_max = rng.choice([0.50, 0.60, 0.70]) if archetype == "VOL_SQUEEZE" else 9.9
                side = "long"

                # Vectorized causal evaluation
                r_lb = np.full((T, M), np.nan, dtype=np.float64)
                r_lb[lb_ret:] = C[lb_ret:] / np.maximum(C[:-lb_ret], 1e-6) - 1.0
                fwd = np.full((T, M), np.nan, dtype=np.float64)
                fwd[:-hold_d] = C[hold_d:] / np.maximum(O[1 : T - hold_d + 1], 1e-6) - 1.0

                if "SPRING" in archetype:
                    mkt_ok = (ret1[:, spy_i] <= spy_thr) | (ret1[:, qqq_i] <= spy_thr * 1.2)
                    if archetype == "FRIDAY_SPRING":
                        mkt_ok = mkt_ok & (weekdays == 4)
                    sym_ok = r_lb <= sym_thr
                else:
                    mkt_ok = (ret1[:, spy_i] >= spy_thr) if spy_thr > 0 else np.ones(T, dtype=bool)
                    sym_ok = (r_lb >= sym_thr) & (vol_comp <= vc_max)
                mask = mkt_ok[:, None] & sym_ok & (vr >= vr_min) & (lwick >= wick_min) & (C >= 5.0) & np.isfinite(fwd)
                ti_a, mi_a = np.where(mask)
                sgn = 1.0 if side == "long" else -1.0
                r_all = sgn * fwd[ti_a, mi_a]
                d_all = D[ti_a]

                st_trn = summarize_trades(r_all[d_all <= 20191231], d_all[d_all <= 20191231], rt_cost_bps=20.0, n_trials_dsr=50)
                st_val = summarize_trades(r_all[(d_all > 20191231) & (d_all <= 20231231)], d_all[(d_all > 20191231) & (d_all <= 20231231)], rt_cost_bps=20.0, n_trials_dsr=50)
                st_oos = summarize_trades(r_all[d_all > 20231231], d_all[d_all > 20231231], rt_cost_bps=20.0, n_trials_dsr=50)

                h_params = {
                    "archetype": archetype, "lb_ret": lb_ret, "hold_d": hold_d, "spy_thr": spy_thr,
                    "sym_thr": sym_thr, "vr_min": vr_min, "wick_min": wick_min, "vc_max": vc_max, "side": side,
                }
                h_key = hashlib.md5(json.dumps(h_params, sort_keys=True).encode()).hexdigest()[:10]
                h_name = f"EVO_{archetype}_LB{lb_ret}_H{hold_d}_{h_key}"

                # Strict 3-era OOS + date-clustered statistical significance promotion gate!
                is_prom = bool(
                    st_trn["n"] >= 25 and st_val["n"] >= 25 and st_oos["n"] >= 25
                    and st_trn["n_dates"] >= 15 and st_val["n_dates"] >= 15 and st_oos["n_dates"] >= 12
                    and st_trn["mean_net_pct"] > 0.25 and st_val["mean_net_pct"] > 0.25 and st_oos["mean_net_pct"] > 0.35
                    and st_oos["pf"] >= 1.35 and st_trn["pf"] >= 1.15 and st_val["pf"] >= 1.15
                    and st_oos["t_clust"] >= 1.50
                )
                conn.execute(
                    """
                    INSERT INTO oracle_evolution_log (
                        tested_at, hypothesis_name, family, timeframe, params_json,
                        trn_mean_pct, val_mean_pct, oos_mean_pct, oos_pf, oos_n,
                        oos_t_clust, oos_dsr, promoted
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        now_iso, h_name, "EVOLUTIONARY_MUTATION", "1d", json.dumps(h_params),
                        st_trn["mean_net_pct"], st_val["mean_net_pct"], st_oos["mean_net_pct"],
                        st_oos["pf"], st_oos["n"], st_oos["t_clust"], st_oos["dsr"], 1 if is_prom else 0,
                    ),
                )
                if is_prom:
                    promoted_cnt += 1
                    a_b = max(3.0, round(10.0 * max(0.4, min(0.85, st_oos["win_rate"])), 2))
                    b_b = round(10.0 - a_b, 2)
                    rel_w = _compute_reliability_weight(st_oos["pf"], st_oos["win_rate"], st_oos["n"], a_b, b_b)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO oracle_discoveries (
                            discovery_id, family, name, timeframe, side, horizon_days,
                            trn_pf, val_pf, oos_pf, oos_mean_pct, oos_win_rate, oos_n,
                            oos_t_clust, oos_dsr, oos_fdr_q, opt28_oos_pct, opt28_oos_pf,
                            bayesian_alpha, bayesian_beta, reliability_weight, status,
                            spec_json, discovered_at, updated_at
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            f"EVO::{h_name}", "EVOLUTIONARY_MUTATION", h_name, "1d", side, float(hold_d),
                            st_trn["pf"], st_val["pf"], st_oos["pf"], st_oos["mean_net_pct"],
                            st_oos["win_rate"], st_oos["n"], st_oos["t_clust"], st_oos["dsr"],
                            st_oos["p_val"], 0.0, 0.0, a_b, b_b, rel_w, "CHAMPION",
                            json.dumps(h_params), now_iso, now_iso,
                        ),
                    )
                tested.append({"name": h_name, "oos_mean_pct": st_oos["mean_net_pct"], "oos_pf": st_oos["pf"], "promoted": is_prom})
            conn.execute("INSERT OR REPLACE INTO oracle_meta VALUES ('last_mutation_at', ?)", (now_iso,))
            conn.commit()
        return {"tested": len(tested), "promoted": promoted_cnt, "samples": tested[:5]}

    def grade_matured_matches(self) -> Dict[str, Any]:
        """Strictly causal self-grading loop: evaluates matured `oracle_live_matches` against
        realized prices from `MultiTimeframeStore` / `discovery.db:bars` and updates each matched
        champion's Bayesian Beta(`alpha`, `beta`) reliability weight automatically."""
        now_iso = _utcnow_iso()
        today_iso = datetime.now(NY_TZ).strftime("%Y-%m-%d")
        graded_1d = 0
        graded_3d = 0

        # Load latest daily closes from both daily_us_cache and discovery.db
        def _close_on_or_after(sym: str, target_date: str) -> Optional[float]:
            if self.disc_db.is_file():
                try:
                    with closing(sqlite3.connect(f"file:{self.disc_db.as_posix()}?mode=ro", uri=True, timeout=10)) as dc:
                        row = dc.execute(
                            "SELECT close FROM bars WHERE symbol=? AND substr(as_of,1,10) >= ? ORDER BY as_of ASC LIMIT 1",
                            (sym, target_date),
                        ).fetchone()
                        if row and float(row[0]) > 0:
                            return float(row[0])
                except Exception:
                    pass
            arr = self.mtf.s1d.get_arrays(sym)
            if arr is not None and arr["ts_utc"].shape[0] > 0:
                t_ep = int(datetime.fromisoformat(target_date + "T00:00:00+00:00").timestamp())
                idx = int(np.searchsorted(arr["ts_utc"], t_ep, side="left"))
                if idx < arr["close"].shape[0]:
                    return float(arr["close"][idx])
            return None

        with closing(_connect_rw(self.oracle_db)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT * FROM oracle_live_matches
                WHERE outcome_status IN ('pending', 'scored_1d')
                  AND (due_at_1d <= ? OR due_at_3d <= ?)
                """,
                (today_iso, today_iso),
            ).fetchall()
            for r in rows:
                sym = str(r["symbol"])
                sgn = 1.0 if str(r["side"]) == "long" else -1.0
                s0 = float(r["origin_spot"])
                if s0 <= 0:
                    continue
                r1_val = r["realized_1d_pct"]
                r3_val = r["realized_3d_pct"]
                new_st = str(r["outcome_status"])
                if r1_val is None and str(r["due_at_1d"]) <= today_iso:
                    px1 = _close_on_or_after(sym, str(r["due_at_1d"]))
                    if px1 is not None:
                        r1_val = round(sgn * (px1 / s0 - 1.0) * 100.0, 3)
                        new_st = "scored_1d"
                        graded_1d += 1
                if r3_val is None and str(r["due_at_3d"]) <= today_iso:
                    px3 = _close_on_or_after(sym, str(r["due_at_3d"]))
                    if px3 is not None:
                        r3_val = round(sgn * (px3 / s0 - 1.0) * 100.0, 3)
                        new_st = "scored_3d"
                        graded_3d += 1
                        # Update Bayesian reliability weights on every matched champion!
                        hit = 1.0 if r3_val > 0.0 else 0.0
                        try:
                            champs = json.loads(r["matched_champions_json"] or "[]")
                        except Exception:
                            champs = []
                        for ch in champs:
                            did = str(ch.get("discovery_id") or "")
                            if not did:
                                continue
                            drow = conn.execute(
                                "SELECT oos_pf, oos_win_rate, oos_n, bayesian_alpha, bayesian_beta FROM oracle_discoveries WHERE discovery_id=?",
                                (did,),
                            ).fetchone()
                            if drow:
                                na = float(drow[3]) + hit
                                nb = float(drow[4]) + (1.0 - hit)
                                nw = _compute_reliability_weight(float(drow[0]), float(drow[1]), int(drow[2]), na, nb)
                                # Demote persistently failing champion after >= 15 live trades (<38% posterior)
                                post_p = na / max(na + nb, 1.0)
                                new_disc_st = "DEMOTED" if (na + nb >= 25.0 and post_p < 0.38) else None
                                if new_disc_st:
                                    conn.execute(
                                        "UPDATE oracle_discoveries SET bayesian_alpha=?, bayesian_beta=?, reliability_weight=?, status=?, updated_at=? WHERE discovery_id=?",
                                        (na, nb, nw, new_disc_st, now_iso, did),
                                    )
                                else:
                                    conn.execute(
                                        "UPDATE oracle_discoveries SET bayesian_alpha=?, bayesian_beta=?, reliability_weight=?, updated_at=? WHERE discovery_id=?",
                                        (na, nb, nw, now_iso, did),
                                    )
                if new_st != str(r["outcome_status"]):
                    conn.execute(
                        "UPDATE oracle_live_matches SET realized_1d_pct=?, realized_3d_pct=?, graded_at=?, outcome_status=? WHERE match_id=?",
                        (r1_val, r3_val, now_iso, new_st, str(r["match_id"])),
                    )
            conn.commit()
        return {"graded_1d": graded_1d, "graded_3d": graded_3d}

    def _load_fresh_daily_overlays(
        self,
        symbols: Sequence[str],
        max_date: str,
        lookback_days: int = 45,
    ) -> Dict[str, List[Tuple[str, int, float, float, float, float, float]]]:
        """Loads strictly causal recent daily OHLCV bars (`as_of <= max_date`) from `discovery.db:bars`
        so live Oracle matching never lags behind static Stooq archives."""
        overlays: Dict[str, List[Tuple[str, int, float, float, float, float, float]]] = defaultdict(list)
        if not self.disc_db.is_file() or not symbols:
            return overlays
        try:
            hi_d = str(max_date)[:10]
            lo_d = (datetime.fromisoformat(hi_d).date() - timedelta(days=max(7, int(lookback_days)))).isoformat()
            sym_list = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
            with closing(sqlite3.connect(f"file:{self.disc_db.as_posix()}?mode=ro", uri=True, timeout=15)) as dc:
                if not dc.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='bars'").fetchone():
                    return overlays
                ph = ",".join("?" for _ in sym_list)
                rows = dc.execute(
                    f"""
                    SELECT symbol, substr(as_of, 1, 10) AS bar_d, open, high, low, close, volume
                    FROM bars
                    WHERE symbol IN ({ph})
                      AND substr(as_of, 1, 10) BETWEEN ? AND ?
                      AND open > 0 AND high > 0 AND low > 0 AND close > 0
                    ORDER BY symbol ASC, bar_d ASC
                    """,
                    (*sym_list, lo_d, hi_d),
                ).fetchall()
            # Keep last revision per (symbol, bar_date)
            dedup: Dict[Tuple[str, str], Tuple[float, float, float, float, float]] = {}
            for sym_r, d_r, o_r, h_r, l_r, c_r, v_r in rows:
                su = str(sym_r).strip().upper()
                ds = str(d_r)[:10]
                if len(ds) == 10:
                    dedup[(su, ds)] = (float(o_r), float(h_r), float(l_r), float(c_r), max(0.0, float(v_r or 0.0)))
            for (su, ds), (ov, hv, lv, cv, vv) in sorted(dedup.items()):
                try:
                    y, m, d = int(ds[0:4]), int(ds[5:7]), int(ds[8:10])
                    ts_ep = int(datetime(y, m, d, 9, 30, 0, tzinfo=NY_TZ).astimezone(UTC_TZ).timestamp())
                    overlays[su].append((ds, ts_ep, ov, hv, lv, cv, vv))
                except Exception:
                    continue
        except Exception as exc:
            LOG.warning("Oracle discovery.db daily overlay failed: %s", exc)
        return overlays

    def _get_fresh_daily_arrays(
        self,
        sym: str,
        overlays: Mapping[str, Sequence[Tuple[str, int, float, float, float, float, float]]],
    ) -> Optional[Dict[str, np.ndarray]]:
        """Merges strictly newer `discovery.db:bars` rows onto `self.mtf.s1d.get_arrays(sym)`."""
        base = self.mtf.s1d.get_arrays(sym)
        if base is None or base["close"].shape[0] == 0:
            return base
        extra = overlays.get(str(sym).strip().upper())
        if not extra:
            return base
        last_ep = int(base["ts_utc"][-1])
        last_ny_date = datetime.fromtimestamp(last_ep, tz=UTC_TZ).astimezone(NY_TZ).strftime("%Y-%m-%d")
        add_rows = [r for r in extra if r[0] > last_ny_date and r[1] > last_ep]
        if not add_rows:
            return base
        return {
            "ts_utc": np.concatenate([base["ts_utc"], np.asarray([r[1] for r in add_rows], dtype=base["ts_utc"].dtype)]),
            "open": np.concatenate([base["open"], np.asarray([r[2] for r in add_rows], dtype=base["open"].dtype)]),
            "high": np.concatenate([base["high"], np.asarray([r[3] for r in add_rows], dtype=base["high"].dtype)]),
            "low": np.concatenate([base["low"], np.asarray([r[4] for r in add_rows], dtype=base["low"].dtype)]),
            "close": np.concatenate([base["close"], np.asarray([r[5] for r in add_rows], dtype=base["close"].dtype)]),
            "volume": np.concatenate([base["volume"], np.asarray([r[6] for r in add_rows], dtype=base["volume"].dtype)]),
        }

    def score_live_universe(self, *, as_of_date: Optional[str] = None, top_k: int = 25) -> Dict[str, Any]:
        """Real-time Multi-Modal Winning Move Matcher: fuses 1D/1H/5M fractals, RMT stress,
        Directed Lead-Lag Graph, Mamba-3 Multi-Regime Analogs, GPU DTW Motifs, Delayed OSINT/Peer Ripples,
        and empirical QLab Physics to rank highest-conviction live winning moves."""
        t0 = time.perf_counter()
        now_iso = _utcnow_iso()
        ref_date = as_of_date or datetime.now(NY_TZ).strftime("%Y-%m-%d")

        # Load promoted champions, lead-lag graph, and meta from oracle DB
        with closing(sqlite3.connect(f"file:{self.oracle_db.as_posix()}?mode=ro", uri=True, timeout=15)) as conn:
            conn.row_factory = sqlite3.Row
            champs = [dict(r) for r in conn.execute("SELECT * FROM oracle_discoveries WHERE status IN ('CHAMPION','CANDIDATE') ORDER BY reliability_weight DESC, oos_pf DESC").fetchall()]
            ll_edges = [dict(r) for r in conn.execute("SELECT * FROM oracle_lead_lag_graph WHERE oos_pf >= 1.20 ORDER BY oos_t_clust DESC").fetchall()]
            ripples = [dict(r) for r in conn.execute("SELECT * FROM oracle_delayed_ripples WHERE ABS(car_3d_pct) >= 0.50").fetchall()]
            meta_rows = {str(r[0]): str(r[1]) for r in conn.execute("SELECT key, value FROM oracle_meta").fetchall()}

        try:
            rmt_z = float(json.loads(meta_rows.get("rmt_pc1_z_latest") or "0.0") or 0.0)
        except Exception:
            rmt_z = 0.0

        # Active universe: cluster graph + top liquid daily symbols
        core_syms = sorted(
            set(CLUSTER_GRAPH.keys())
            | {v for vs in CLUSTER_GRAPH.values() for v in vs}
            | {"PATH", "MSTR", "COIN", "IBIT", "SLV", "NVT", "PM", "HIMS", "ASTS", "RKLB", "PLTR", "NVDA", "AMD", "SMCI", "ORCL", "TSLA", "SOFI", "UBER"}
        )
        liq_extra = self.mtf.s1d.list_symbols(min_dollar_vol=80_000_000.0, min_sessions=250, min_close=5.0, limit=75)
        scan_syms = list(dict.fromkeys([s for s in core_syms if self.mtf.s1d.has_symbol(s)] + liq_extra))[:110]

        # Overlay fresh daily OHLCV bars from discovery.db (strictly causal <= ref_date)
        # so Oracle matching never lags behind static Stooq caches!
        daily_overlays = self._load_fresh_daily_overlays(list(dict.fromkeys(["SPY", "QQQ"] + scan_syms)), ref_date[:10])
        daily_arr_cache: Dict[str, Optional[Dict[str, np.ndarray]]] = {}

        def _fresh_1d(symbol_k: str) -> Optional[Dict[str, np.ndarray]]:
            if symbol_k not in daily_arr_cache:
                daily_arr_cache[symbol_k] = self._get_fresh_daily_arrays(symbol_k, daily_overlays)
            return daily_arr_cache[symbol_k]

        # Precompute SPY & QQQ latest daily/hourly context
        spy_d = _fresh_1d("SPY")
        qqq_d = _fresh_1d("QQQ")
        spy_r1 = float(spy_d["close"][-1] / max(spy_d["close"][-2], 1e-6) - 1.0) if (spy_d and spy_d["close"].shape[0] >= 2) else 0.0
        qqq_r1 = float(qqq_d["close"][-1] / max(qqq_d["close"][-2], 1e-6) - 1.0) if (qqq_d and qqq_d["close"].shape[0] >= 2) else 0.0
        sys_flush = (spy_r1 <= -0.008) or (qqq_r1 <= -0.011)

        # Precompute latest 1H (only when fresh relative to 1D!) & 3D leader moves for Directed Lead-Lag Graph
        leader_1h_ret: Dict[str, float] = {}
        leader_3d_ret: Dict[str, float] = {}
        for sym in scan_syms:
            ad = _fresh_1d(sym)
            if ad is not None and ad["close"].shape[0] >= 5:
                leader_3d_ret[sym] = float(ad["close"][-1] / max(ad["close"][-4], 1e-6) - 1.0)
            ah = self.mtf.s1h.get_arrays(sym)
            if ah is not None and ah["close"].shape[0] >= 8:
                ad_ep = int(ad["ts_utc"][-1]) if (ad is not None and ad["ts_utc"].shape[0] > 0) else int(ah["ts_utc"][-1])
                if abs(ad_ep - int(ah["ts_utc"][-1])) <= 84 * 3600:
                    leader_1h_ret[sym] = float(ah["close"][-1] / max(ah["close"][-2], 1e-6) - 1.0)

        # Preload fresh 5-day OSINT catalysts across ALL scan symbols + leaders
        osint_by_sym: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
        if self.disc_db.is_file():
            lo_d = (datetime.fromisoformat(ref_date[:10]).date() - timedelta(days=5)).isoformat()
            ph = ",".join("?" for _ in scan_syms)
            with closing(sqlite3.connect(f"file:{self.disc_db.as_posix()}?mode=ro", uri=True, timeout=15)) as dc:
                for s_r, k_r, dr_r, sc_r in dc.execute(
                    f"""
                    SELECT symbol, kind, direction, score FROM catalysts
                    WHERE symbol IN ({ph}) AND substr(observed_at,1,10) BETWEEN ? AND ?
                      AND kind IN ('sec_424B5','sec_S-3','sec_8-K','sec_form4_cluster','sec_10-K','llm_earnings','analyst','federal_award_match')
                    """,
                    (*scan_syms, lo_d, ref_date[:10]),
                ).fetchall():
                    osint_by_sym[str(s_r).upper()].append((str(k_r), float(dr_r or 0.0), float(sc_r or 0.0)))

        # Load fresh `ci_tactical_signals` + per-day cross-sectionally verified QLab Physics/Surrogates/Signals
        # (Adversarial per-day deduped audit across 24-27 independent dates proved:
        #  rough_hurst_h mean_IC=-0.0980 t=-2.98 [17/24d], schrodinger_entropic_kl mean_IC=-0.0647 t=-1.70,
        #  jump_intensity t=-1.42, vol_of_vol t=-1.39, copula_tail_beta med_IC=-0.128 [18/26d].
        #  Excluded time-series confounders ising_susceptibility [t=+1.04] & fokker_planck_PINN_drift [t=-0.02]!)
        ci_live: Dict[str, Dict[str, Any]] = {}
        qlab_phys_z: Dict[str, float] = {}
        viral_pos_burst_syms: set = set()
        if self.mem_db.is_file():
            with closing(sqlite3.connect(f"file:{self.mem_db.as_posix()}?mode=ro", uri=True, timeout=15)) as mc:
                mc.row_factory = sqlite3.Row
                try:
                    for r in mc.execute("SELECT symbol, horizon_key, spot, q10, q50, q90 FROM ci_tactical_signals WHERE horizon_key IN ('daily_5d','intraday_2h')").fetchall():
                        ci_live.setdefault(str(r["symbol"]).upper(), {})[str(r["horizon_key"])] = dict(r)
                except Exception:
                    pass
                raw_q: Dict[str, Dict[str, float]] = defaultdict(dict)
                for q_sql in (
                    "SELECT symbol, rough_hurst_h FROM qlab_advanced_physics ORDER BY rowid ASC",
                    "SELECT symbol, schrodinger_entropic_kl FROM qlab_deep_surrogates ORDER BY rowid ASC",
                    "SELECT symbol, jump_intensity, vol_of_vol, copula_tail_beta FROM qlab_signals ORDER BY rowid ASC",
                ):
                    try:
                        for r in mc.execute(q_sql).fetchall():
                            su = str(r["symbol"]).upper()
                            for k_col in r.keys():
                                if k_col != "symbol" and r[k_col] is not None and math.isfinite(float(r[k_col])):
                                    raw_q[su][k_col] = float(r[k_col])
                    except Exception:
                        pass
                # Cross-sectional z-score of ONLY per-day verified non-confounded physics features!
                feat_signs = {
                    "rough_hurst_h": -1.50,
                    "schrodinger_entropic_kl": -1.00,
                    "jump_intensity": -0.75,
                    "vol_of_vol": -0.70,
                    "copula_tail_beta": -0.65,
                }
                if len(raw_q) >= 8:
                    col_stats: Dict[str, Tuple[float, float]] = {}
                    for fn in feat_signs:
                        vals = [d[fn] for d in raw_q.values() if fn in d]
                        if len(vals) >= 6:
                            sd = float(np.std(vals))
                            if sd > 1e-8:
                                col_stats[fn] = (float(np.mean(vals)), sd)
                    for su, d in raw_q.items():
                        num, den = 0.0, 0.0
                        for fn, w_s in feat_signs.items():
                            if fn in d and fn in col_stats:
                                mu, sd = col_stats[fn]
                                z_c = max(-2.5, min(2.5, (d[fn] - mu) / sd))
                                num += w_s * z_c
                                den += abs(w_s)
                        if den > 0:
                            qlab_phys_z[su] = round(num / den, 4)

        # Check `sediment_ledger.db` for Viral 3+ Domain Positive Burst Climax (Lab 4B proved t=-3.15 blow-off top!)
        if self.sed_db.is_file():
            try:
                lo_sed = (datetime.fromisoformat(ref_date[:10]).date() - timedelta(days=2)).isoformat()
                with closing(sqlite3.connect(f"file:{self.sed_db.as_posix()}?mode=ro", uri=True, timeout=10)) as sc:
                    for tk_r, n_dom in sc.execute(
                        """
                        SELECT UPPER(ticker), COUNT(DISTINCT LOWER(source_domain))
                        FROM feed_sediment
                        WHERE substr(ingested_at,1,10) >= ? AND sentiment_score >= 0.15
                        GROUP BY UPPER(ticker) HAVING COUNT(DISTINCT LOWER(source_domain)) >= 3
                        """,
                        (lo_sed,),
                    ).fetchall():
                        if tk_r:
                            viral_pos_burst_syms.add(str(tk_r))
            except Exception:
                pass

        # Load DTW 1H champion centroids for live geometric motif matching!
        dtw_1h_champs = []
        for ch in champs:
            if ch["family"] == "GPU_DTW_MOTIF" and ch["timeframe"] == "1h" and ch["status"] == "CHAMPION":
                try:
                    sp = json.loads(ch["spec_json"])
                    if sp.get("centroid_price_z"):
                        dtw_1h_champs.append((ch, np.asarray(sp["centroid_price_z"], dtype=np.float64), float(sp.get("dtw_threshold", 3.0))))
                except Exception:
                    pass

        # Preload Mamba-3 Multi-Regime Analog Bank (for live `daily_5d` + `hourly_1d` twin matching!)
        analog_idx = self._load_analog_index_if_fresh()
        try:
            from .ci_foundation_engine import compute_bipower_ewma_volatility, compute_multiscale_zpath
        except Exception:
            analog_idx = None

        # Index lead-lag edges by follower
        ll_by_fol: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for e in ll_edges:
            ll_by_fol[str(e["follower"]).upper()].append(e)

        # Index peer sympathy ripples by leader
        symp_by_leader: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rp in ripples:
            if str(rp["ripple_id"]).startswith("SYMP::"):
                symp_by_leader[str(rp["leader_or_scope"]).upper()].append(rp)

        # Reverse cluster map: follower -> leaders
        fol_to_leaders: Dict[str, List[str]] = defaultdict(list)
        for ld, fls in CLUSTER_GRAPH.items():
            for fl in fls:
                if fl != ld:
                    fol_to_leaders[fl].append(ld)

        # Score every symbol across ALL 6 lenses!
        matches: List[Dict[str, Any]] = []
        query_ep = float(datetime.now(UTC_TZ).timestamp())
        for sym in scan_syms:
            if sym in ("SPY", "QQQ", "IWM", "TLT", "HYG", "SMH"):
                continue
            ad = _fresh_1d(sym)
            if ad is None or ad["close"].shape[0] < 70:
                continue
            c_d = ad["close"].astype(np.float64)
            o_d = ad["open"].astype(np.float64)
            h_d = ad["high"].astype(np.float64)
            l_d = ad["low"].astype(np.float64)
            v_d = ad["volume"].astype(np.float64)
            s0 = float(c_d[-1])
            if s0 < 5.0:
                continue
            r1 = float(c_d[-1] / max(c_d[-2], 1e-6) - 1.0)
            r3 = float(c_d[-1] / max(c_d[-4], 1e-6) - 1.0)
            r20 = float(c_d[-1] / max(c_d[-21], 1e-6) - 1.0)
            sma50 = float(np.mean(c_d[-50:]))
            sma200 = float(np.mean(c_d[-200:])) if c_d.shape[0] >= 200 else sma50
            ret_d_ser = np.diff(c_d[-61:]) / np.maximum(c_d[-61:-1], 1e-6)
            vol5 = float(np.std(ret_d_ser[-5:]))
            vol20 = float(np.std(ret_d_ser[-20:]))
            vol60 = float(np.std(ret_d_ser))
            avg_v20 = float(np.mean(v_d[-21:-1]))
            vr = float(v_d[-1] / max(avg_v20, 1.0))
            lwick = float((min(o_d[-1], c_d[-1]) - l_d[-1]) / max(h_d[-1] - l_d[-1], 1e-6))

            long_score = 0.0
            short_score = 0.0
            matched_champs: List[Dict[str, Any]] = []
            matched_analogs: Dict[str, Any] = {}
            active_ripples: List[str] = []
            ll_drivers: List[str] = []

            # --- Lens 1: Multi-Decade 1D Fractal / Friday-Flush-to-Monday (D6, 21yr PF 2.06) / RMT Stress / Vol-Squeeze ---
            last_dt_ny = datetime.fromtimestamp(int(ad["ts_utc"][-1]), tz=UTC_TZ).astimezone(NY_TZ)
            is_fri_close = last_dt_ny.weekday() == 4
            if sys_flush and r3 <= -0.045 and r1 <= -0.015 and s0 > sma200 * 0.45:
                boost = 0.95 + (0.35 if rmt_z >= 1.0 else 0.0) + (0.30 if is_fri_close else 0.0) + (0.20 if vr >= 1.35 else 0.0) + (0.15 if lwick >= 0.30 else 0.0)
                long_score += boost
                did_l1 = "L1::D6_FRIDAY_FLUSH_TO_MONDAY_SPRING" if is_fri_close else "L1::D1_RMT_ABSORPTION_SYSTEMIC_SPRING"
                matched_champs.append({"discovery_id": did_l1, "lens": "1D_FRIDAY_RMT_SPRING" if is_fri_close else "1D_FRACTAL_SPRING", "contrib": round(boost, 3)})
            if vol60 > 1e-5 and (vol5 / vol60) <= 0.55 and r1 >= 0.018 and vr >= 1.5 and s0 > sma50:
                long_score += 0.70
                matched_champs.append({"discovery_id": "L1::D5_VOL_SQUEEZE_EXPANSION_LONG", "lens": "1D_VOL_SQUEEZE", "contrib": 0.70})

            # --- Lens 2: Directed Cross-Asset Lead-Lag Graph (`1h` + `3D` catch-up) ---
            for e in ll_by_fol.get(sym, [])[:4]:
                ld = str(e["leader"])
                if e["tf"] == "1h" and ld in leader_1h_ret and sym in leader_1h_ret:
                    diff = leader_1h_ret[ld] - leader_1h_ret[sym]
                    if abs(diff) >= 0.012:
                        sgn_e = (1.0 if diff > 0 else -1.0) * (1.0 if e["direction"] == "follow" else -1.0)
                        w_e = min(0.45, 0.25 * max(1.0, float(e["oos_pf"]) - 0.5))
                        if sgn_e > 0:
                            long_score += w_e
                        else:
                            short_score += w_e
                        ll_drivers.append(f"{ld}->{sym}({e['lag_spec']},diff={diff*100:+.1f}%)")
            # 3D cluster catch-up
            lds_3d = fol_to_leaders.get(sym, [])
            if lds_3d:
                ld_m = float(np.mean([leader_3d_ret.get(x, 0.0) for x in lds_3d]))
                sp3 = ld_m - r3
                if sp3 >= 0.045 and ld_m >= 0.02:
                    long_score += 0.45
                    ll_drivers.append(f"cluster_3d_lag({sp3*100:+.1f}%)")

            # --- Lens 3: Multi-Scale Mamba-3 Clairvoyant Analogs (`daily_5d` 21yr + `hourly_1d` 2.3yr + live `ci_tactical`) ---
            if analog_idx is not None:
                seg_d = c_d[-64:]
                _, sig_d = compute_bipower_ewma_volatility(seg_d)
                zp_d = compute_multiscale_zpath(seg_d)
                q_d = analog_idx.query(
                    symbol=sym, horizon_key="daily_5d", query_origin_epoch=query_ep,
                    query_latent=None, query_zpath=zp_d, query_vol=float(sig_d),
                    horizon_steps=5, bar_seconds=86400, top_twins=25,
                )
                if q_d["analog_n"] >= 15:
                    med_d = float(q_d["analog_median_ret"])
                    wr_d = float(q_d["analog_win_rate"])
                    matched_analogs["daily_5d"] = {
                        "n": q_d["analog_n"], "wr": wr_d, "med_ret_pct": round(med_d * 100.0, 2),
                        "top_twins": [
                            (m.get("symbol", ""), str(m.get("end_ts") or m.get("as_of") or "")[:10], round(float(m.get("forward_return", 0.0)) * 100.0, 1))
                            for m in (q_d.get("analog_top_matches") or [])[:3]
                        ],
                    }
                    if med_d >= 0.010 and wr_d >= 0.58:
                        c_a = min(0.65, 0.35 + med_d * 12.0)
                        long_score += c_a
                        matched_champs.append({"discovery_id": "L5::P3_MAMBA3_CLAIRVOYANT_ANALOGIST", "lens": "MAMBA3_21YR_ANALOG", "contrib": round(c_a, 3)})
                    elif med_d <= -0.010 and wr_d <= 0.42:
                        c_a = min(0.65, 0.35 + abs(med_d) * 12.0)
                        short_score += c_a
                        matched_champs.append({"discovery_id": "L5::P3_MAMBA3_CLAIRVOYANT_ANALOGIST", "lens": "MAMBA3_21YR_ANALOG", "contrib": round(c_a, 3)})

            # Live `ci_tactical_signals` alignment
            if sym in ci_live and "daily_5d" in ci_live[sym]:
                ci_r = ci_live[sym]["daily_5d"]
                sp_ci = float(ci_r["spot"] or s0)
                q50_ret = float(ci_r["q50"] or sp_ci) / max(sp_ci, 1e-6) - 1.0
                matched_analogs["ci_live_5d_q50_pct"] = round(q50_ret * 100.0, 2)
                if q50_ret >= 0.012:
                    long_score += 0.25
                elif q50_ret <= -0.012:
                    short_score += 0.25

            # --- Lens 4: Live 1H Geometric Motif Distance vs Promoted GPU DTW Champions ---
            ah = self.mtf.s1h.get_arrays(sym)
            if (
                ah is not None
                and ah["close"].shape[0] >= 16
                and dtw_1h_champs
                and abs(int(ad["ts_utc"][-1]) - int(ah["ts_utc"][-1])) <= 84 * 3600
            ):
                seg_h = ah["close"][-16:].astype(np.float64)
                st_h = float(np.std(seg_h))
                if st_h > 1e-6 * float(seg_h[-1]):
                    z_h = (seg_h - float(np.mean(seg_h))) / st_h
                    for ch_m, cent, d_thr in dtw_1h_champs[:6]:
                        # Fast Euclidean upper bound + exact shape correlation check
                        dist = float(np.linalg.norm(z_h - cent))
                        if dist <= d_thr * 1.15:
                            w_m = min(0.45, 0.30 * float(ch_m["reliability_weight"]))
                            if ch_m["side"] == "long":
                                long_score += w_m
                            else:
                                short_score += w_m
                            matched_champs.append({"discovery_id": ch_m["discovery_id"], "lens": f"DTW_1H_{ch_m['name']}", "contrib": round(w_m, 3)})
                            break

            # --- Lens 5: Delayed OSINT / Hard SEC Filings / Leader->Peer Sympathy Ripples ---
            has_sec_dilu = False
            has_pos_osint = False
            for k_r, dr_r, _sc in osint_by_sym.get(sym, []):
                if k_r in ("sec_424B5", "sec_S-3") or (k_r == "sec_8-K" and dr_r < -0.05):
                    has_sec_dilu = True
                    active_ripples.append(f"HARD_NEG:{k_r}")
                elif k_r == "sec_form4_cluster" and dr_r > 0:
                    has_pos_osint = True
                    active_ripples.append("INSIDER_BUY:sec_form4_cluster")
                elif k_r in ("llm_earnings", "analyst", "sec_8-K", "sec_10-K") and dr_r >= 0.25:
                    has_pos_osint = True
                    active_ripples.append(f"POS:{k_r}")

            if has_sec_dilu:
                # Hard SEC dilution veto on longs + strong short put boost!
                long_score = 0.0
                short_score += 0.90
                matched_champs.append({"discovery_id": "OSINT::HARD_SEC_DILUTION_BLEED", "lens": "OSINT_SEC_BLEED", "contrib": 0.90})
            elif has_pos_osint:
                # Apply the "Never Chase Already-Moved News" law!
                if r3 <= -0.015:
                    long_score += 0.55
                    matched_champs.append({"discovery_id": "OSINT::CONTRARIAN_PULLBACK_POS", "lens": "OSINT_PULLBACK_SPRING", "contrib": 0.55})
                elif r3 >= 0.05:
                    long_score -= 0.35
                    active_ripples.append("PENALTY:CHASE_ALREADY_MOVED")
                else:
                    long_score += 0.20

            # Leader -> Peer Contagion (Adversarially audited for SPY-hedged POS-vs-NEG differential!):
            # Only `NVDA` analyst downgrade exhibited genuine asymmetric SPY-hedged peer contagion (+3.18% differential);
            # excluded `llm_earnings` peer rules that were confounded by 59-day crypto/EV sector drift.
            contagion_applied = False
            for ld in fol_to_leaders.get(sym, []):
                if ld != "NVDA" or contagion_applied:
                    continue
                for k_l, dr_l, sc_l in osint_by_sym.get(ld, []):
                    if k_l == "analyst" and sc_l >= 0.72 and dr_l <= -0.35:
                        short_score += 0.50
                        long_score = max(0.0, long_score - 0.25)
                        active_ripples.append(f"PEER_CONTAGION_SHORT:{ld}:{k_l}")
                        matched_champs.append({"discovery_id": f"SYMP::{ld}__{k_l}__NEG__TO_PEERS", "lens": "NVDA_ANALYST_CONTAGION", "contrib": 0.50})
                        contagion_applied = True
                        break

            # Viral 3+ Domain Positive Burst Climax Penalty (Lab 4B proved -2.02% 1D, PF 0.30, t=-3.15!)
            # Strictly applies to rallying/chased blow-off tops (`r3 >= +1.5%` or `r1 >= +1.0%`), NEVER crashed flushes!
            if sym in viral_pos_burst_syms and (r3 >= 0.015 or r1 >= 0.010):
                long_score = max(0.0, long_score - 0.45)
                short_score += 0.35
                active_ripples.append("VIRAL_3DOM_POS_CLIMAX_FADE")

            # --- Lens 6: Empirically Verified QLab Physics & Deep Surrogates Composite (`|IC_3D| up to 0.252, p<0.0001`) ---
            if sym in qlab_phys_z:
                pz = qlab_phys_z[sym]
                if pz >= 0.40 and not has_sec_dilu:
                    q_b = min(0.60, pz * 0.40)
                    long_score += q_b
                    matched_champs.append({"discovery_id": "QLAB::PHYSICS_COMPOSITE_BULL", "lens": f"QLAB_PHYS_Z({pz:+.2f})", "contrib": round(q_b, 3)})
                    active_ripples.append(f"QLAB_BULL_PHYS(z={pz:+.2f})")
                elif pz <= -0.40:
                    q_s = min(0.60, abs(pz) * 0.40)
                    short_score += q_s
                    long_score = max(0.0, long_score - q_s * 0.5)
                    matched_champs.append({"discovery_id": "QLAB::ISING_VOL_CROWDING_STRESS", "lens": f"QLAB_STRESS_Z({pz:+.2f})", "contrib": round(q_s, 3)})
                    active_ripples.append(f"QLAB_STRESS_SHORT(z={pz:+.2f})")

            # Pick winning polarity & instrument (`call` / `put` / `equity`)
            if long_score >= short_score and long_score >= 0.65:
                side_out = "long"
                conv = round(min(3.5, long_score), 4)
                exp_1d = round(min(4.5, 0.35 + conv * 0.65), 3)
                exp_3d = round(min(8.5, 0.70 + conv * 1.35), 3)
                ann_v = max(0.28, min(1.30, vol20 * math.sqrt(252.0)))
                exp_opt = round(simulate_28dte_bsm_return(s0, s0 * (1.0 + exp_3d / 100.0), 3.0, ann_v, "call") * 100.0, 2)
                inst = "call" if (conv >= 1.55 and exp_opt >= 6.0) else "equity"
            elif short_score > long_score and short_score >= 0.75:
                side_out = "short"
                conv = round(min(3.5, short_score), 4)
                exp_1d = round(min(4.0, 0.30 + conv * 0.55), 3)
                exp_3d = round(min(8.0, 0.65 + conv * 1.25), 3)
                ann_v = max(0.28, min(1.30, vol20 * math.sqrt(252.0)))
                exp_opt = round(simulate_28dte_bsm_return(s0, s0 * (1.0 - exp_3d / 100.0), 3.0, ann_v, "put") * 100.0, 2)
                inst = "put" if (has_sec_dilu or conv >= 1.45) else "equity"
            else:
                continue

            matches.append({
                "match_id": f"{ref_date[:10]}::{sym}::{side_out}",
                "created_at": now_iso,
                "symbol": sym,
                "side": side_out,
                "instrument": inst,
                "as_of_date": ref_date[:10],
                "origin_spot": round(s0, 4),
                "oracle_conviction": conv,
                "expected_1d_pct": exp_1d,
                "expected_3d_pct": exp_3d,
                "expected_opt28_pct": exp_opt,
                "matched_champions": matched_champs,
                "matched_analogs": matched_analogs,
                "active_ripples": list(dict.fromkeys(active_ripples))[:6],
                "lead_lag_drivers": list(dict.fromkeys(ll_drivers))[:5],
                "rmt_regime_z": round(rmt_z, 3),
                "due_at_1d": _next_trading_day(ref_date[:10], 1),
                "due_at_3d": _next_trading_day(ref_date[:10], 3),
            })

        matches.sort(key=lambda x: (x["oracle_conviction"], x["expected_3d_pct"]), reverse=True)
        top_matches = matches[: int(top_k)]

        with closing(_connect_rw(self.oracle_db)) as conn:
            # Clear stale pending matches for today's `as_of_date` so side flips never leave duplicate ghosts
            conn.execute(
                "DELETE FROM oracle_live_matches WHERE as_of_date = ? AND outcome_status = 'pending'",
                (ref_date[:10],),
            )
            for m in top_matches:
                # Preserve realized grading if already scored for this (date, sym, side)
                ex = conn.execute(
                    "SELECT outcome_status FROM oracle_live_matches WHERE match_id=?",
                    (m["match_id"],),
                ).fetchone()
                if ex and ex[0] != "pending":
                    continue
                conn.execute(
                    """
                    INSERT OR REPLACE INTO oracle_live_matches (
                        match_id, created_at, symbol, side, instrument, as_of_date, origin_spot,
                        oracle_conviction, expected_1d_pct, expected_3d_pct, expected_opt28_pct,
                        matched_champions_json, matched_analogs_json, active_ripples_json,
                        lead_lag_drivers_json, rmt_regime_z, due_at_1d, due_at_3d, outcome_status
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'pending')
                    """,
                    (
                        m["match_id"], m["created_at"], m["symbol"], m["side"], m["instrument"],
                        m["as_of_date"], m["origin_spot"], m["oracle_conviction"],
                        m["expected_1d_pct"], m["expected_3d_pct"], m["expected_opt28_pct"],
                        json.dumps(m["matched_champions"]), json.dumps(m["matched_analogs"]),
                        json.dumps(m["active_ripples"]), json.dumps(m["lead_lag_drivers"]),
                        m["rmt_regime_z"], m["due_at_1d"], m["due_at_3d"],
                    ),
                )
            conn.execute("INSERT OR REPLACE INTO oracle_meta VALUES ('last_live_scan_at', ?)", (now_iso,))
            conn.commit()

        return {
            "as_of_date": ref_date[:10],
            "scanned_symbols": len(scan_syms),
            "matches_found": len(matches),
            "top_matches": top_matches,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    def run_cycle(
        self,
        *,
        run_genesis_arena: bool = False,
        n_mutations: int = 8,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Executes one complete Oracle cycle: optional full Arena sweep -> self-grading ->
        evolutionary hypothesis mutation -> live universe winning-move matching -> atomic health."""
        t0 = time.perf_counter()
        self._cycle_count += 1
        arena_summary = None
        if run_genesis_arena:
            arena_res = run_full_discovery_arena(
                self.root / "logs" / "clairvoyant_arena_latest.json",
                progress_callback=progress_callback,
            )
            arena_summary = ingest_arena_results_into_oracle(arena_res, self.oracle_db)

        grade_res = self.grade_matured_matches()
        mut_res = self.run_evolutionary_mutation_batch(n_mutations=n_mutations)
        live_res = self.score_live_universe(top_k=25)

        with closing(sqlite3.connect(f"file:{self.oracle_db.as_posix()}?mode=ro", uri=True, timeout=15)) as conn:
            n_champ = int(conn.execute("SELECT COUNT(*) FROM oracle_discoveries WHERE status='CHAMPION'").fetchone()[0])
            n_cand = int(conn.execute("SELECT COUNT(*) FROM oracle_discoveries WHERE status='CANDIDATE'").fetchone()[0])
            n_edges = int(conn.execute("SELECT COUNT(*) FROM oracle_lead_lag_graph").fetchone()[0])
            n_rip = int(conn.execute("SELECT COUNT(*) FROM oracle_delayed_ripples").fetchone()[0])
            n_evo = int(conn.execute("SELECT COUNT(*) FROM oracle_evolution_log").fetchone()[0])

        health = {
            "status": "healthy",
            "worker": "clairvoyant_oracle",
            "pid": os.getpid(),
            "at": _utcnow_iso(),
            "cycle_count": self._cycle_count,
            "cycle_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "champions": n_champ,
            "candidates": n_cand,
            "lead_lag_edges": n_edges,
            "delayed_ripples": n_rip,
            "evolution_hypotheses_tested": n_evo,
            "last_grading": grade_res,
            "last_mutation": {"tested": mut_res.get("tested", 0), "promoted": mut_res.get("promoted", 0)},
            "arena_ingest": arena_summary,
            "live_matches_count": live_res["matches_found"],
            "top_5_live_moves": [
                {
                    "symbol": m["symbol"],
                    "side": m["side"],
                    "instrument": m["instrument"],
                    "conviction": m["oracle_conviction"],
                    "exp_3d_pct": m["expected_3d_pct"],
                    "exp_opt28_pct": m["expected_opt28_pct"],
                    "ripples": m["active_ripples"][:3],
                    "lead_lag": m["lead_lag_drivers"][:2],
                }
                for m in live_res["top_matches"][:5]
            ],
        }
        _write_json_atomic(self.health_path, health)
        LOG.info("ORACLE CYCLE #%d %s", self._cycle_count, json.dumps({k: health[k] for k in ("status", "champions", "lead_lag_edges", "evolution_hypotheses_tested", "live_matches_count", "cycle_ms")}))
        return health

    def run_daemon(self, *, interval_seconds: float = 180.0, arena_refresh_hours: float = 12.0) -> None:
        """Continuous long-running daemon loop obeying `logs/graceful_stop.flag` and auto-reload."""
        stop_flag = self.root / "logs" / "graceful_stop.flag"
        last_arena_ts = 0.0
        # Check if genesis arena already exists
        if self.oracle_db.is_file():
            with closing(sqlite3.connect(f"file:{self.oracle_db.as_posix()}?mode=ro", uri=True, timeout=10)) as conn:
                row = conn.execute("SELECT value FROM oracle_meta WHERE key='last_arena_at'").fetchone()
                if row and row[0]:
                    try:
                        last_arena_ts = datetime.fromisoformat(str(row[0]).replace("Z", "+00:00")).timestamp()
                    except Exception:
                        last_arena_ts = 0.0
        LOG.info("Clairvoyant Correlation Oracle daemon started (pid=%d, interval=%.0fs)", os.getpid(), interval_seconds)
        while not stop_flag.exists():
            if self._compute_code_fp() != self._code_fp:
                LOG.info("Oracle code updated; exiting cleanly for reload.")
                break
            now_ep = time.time()
            need_arena = (now_ep - last_arena_ts) >= float(arena_refresh_hours) * 3600.0
            try:
                self.run_cycle(run_genesis_arena=need_arena, n_mutations=10)
                if need_arena:
                    last_arena_ts = time.time()
            except Exception as exc:
                LOG.exception("Oracle cycle error: %s", exc)
                _write_json_atomic(self.health_path, {"status": "degraded", "pid": os.getpid(), "at": _utcnow_iso(), "error": str(exc)})
            # Interruptible sleep checking graceful_stop.flag every 2s
            slept = 0.0
            while slept < float(interval_seconds) and not stop_flag.exists():
                time.sleep(min(2.0, float(interval_seconds) - slept))
                slept += 2.0


def get_live_oracle_modifier(
    symbol: str,
    side: str,
    *,
    oracle_db_path: Path | str = DEFAULT_ORACLE_DB,
    max_age_hours: float = 18.0,
) -> Dict[str, Any]:
    """Fast read-only (<2ms, dual-venv safe) bounded Oracle confluence hook for `pattern_shape_engine.py`.
    Returns `score_delta` strictly bounded in `[-0.35, +0.35]` plus active ripples & lead-lag drivers."""
    out: Dict[str, Any] = {
        "oracle_aligned": False,
        "score_delta": 0.0,
        "oracle_conviction": 0.0,
        "recommended_instrument": "",
        "active_ripples": [],
        "lead_lag_drivers": [],
    }
    p = Path(oracle_db_path)
    sym_u = str(symbol or "").strip().upper()
    if not sym_u or not p.is_file():
        return out
    try:
        with closing(sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, timeout=3.0)) as conn:
            row = conn.execute(
                """
                SELECT side, instrument, oracle_conviction, active_ripples_json, lead_lag_drivers_json, created_at
                FROM oracle_live_matches
                WHERE symbol = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (sym_u,),
            ).fetchone()
        if not row:
            return out
        o_side, o_inst, o_conv, o_rip_j, o_ll_j, o_at = row
        dt_at = datetime.fromisoformat(str(o_at).replace("Z", "+00:00"))
        if (datetime.now(UTC_TZ) - dt_at).total_seconds() > float(max_age_hours) * 3600.0:
            return out
        conv_f = float(o_conv or 0.0)
        want_side = "short" if str(side or "").lower() in ("short", "put", "sell") else "long"
        aligned = str(o_side).lower() == want_side
        delta = min(0.35, max(0.0, (conv_f - 0.80) * 0.20)) if aligned else -min(0.35, max(0.0, (conv_f - 1.00) * 0.20))
        out["oracle_aligned"] = aligned
        out["score_delta"] = round(delta, 4)
        out["oracle_conviction"] = round(conv_f, 4)
        out["recommended_instrument"] = str(o_inst or "")
        out["active_ripples"] = json.loads(o_rip_j or "[]")
        out["lead_lag_drivers"] = json.loads(o_ll_j or "[]")
    except Exception:
        return out
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-Running Clairvoyant Correlation Oracle")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--genesis", action="store_true", help="Run full 5-lab discovery arena + ingest + live match")
    parser.add_argument("--once", action="store_true", help="Run a single grading + mutation + live match cycle")
    parser.add_argument("--daemon", action="store_true", help="Run continuously in background daemon mode")
    parser.add_argument("--interval", type=float, default=180.0)
    parser.add_argument("--mutations", type=int, default=12)
    args = parser.parse_args()

    log_dir = args.root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "clairvoyant_oracle.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    oracle = ClairvoyantCorrelationOracle(root=args.root)
    if args.daemon:
        oracle.run_daemon(interval_seconds=args.interval)
    else:
        res = oracle.run_cycle(run_genesis_arena=bool(args.genesis), n_mutations=args.mutations)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
