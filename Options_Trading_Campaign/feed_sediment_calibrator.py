#!/usr/bin/env python3
"""
feed_sediment_calibrator.py - 24/7 Automated Information Feed Sediment Tracking & Self-Training Calibration Engine.
Part of the Autonomous GPU-accelerated Quantitative Options Trading Campaign.

Architecture & Functional Pipeline:
1. Feed Sediment Ledger (SQLite):
   - Continually stores stratigraphic chronological layers ("sediment") of ingested intelligence
     from all sources (SEC EDGAR 8-K, USASpending contracts, CISA KEV zero-days, Dark Reading, Google News RSS).
   - Logs publication timestamp, source domain/agency, ticker, raw sentiment, baseline spot price,
     and model confidence.
2. Retroactive Market Truth Evaluator:
   - For sediment items that have matured past evaluation horizons (1h, 4h, 24h, 72h), assesses actual
     equity price movement and volatility outcomes against the initial prediction.
   - Computes directional hit/miss classification, magnitude accuracy, and Brier calibration score.
3. Adaptive Bayesian Source Trust Scoring & Self-Training:
   - Continually recalibrates source trust weights W_source in [0.10, 2.50] based on historical accuracy,
     information coefficient (IC), and false alarm rates.
   - High-conviction, authoritative sources (e.g. SEC 8-K restatements, federal procurement awards) earn
     elevated weights; noisy, low-precision outlets are automatically dampened.
4. Pre-Planning Probability Statistics Conditioning:
   - Provides calibrated source trust multipliers to osint_radar.py and live_radar_scanner.py to scale
     stochastic drift mu, jump intensity lambda, and candidate Expected Value / POP calculations.
5. 24/7 Automated Background Daemon:
   - Autonomous worker loop that periodically logs new feed items, executes retroactive truth evaluations,
     and writes updated trust calibrations to disk.
"""

from __future__ import annotations

import os
import re
import sys
import json
import time
import math
import uuid
import hashlib
import sqlite3
import logging
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

CAMPAIGN_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SEDIMENT_DIR = os.path.join(CAMPAIGN_ROOT, "data_cache", "sediment")
DEFAULT_DB_PATH = os.path.join(DEFAULT_SEDIMENT_DIR, "sediment_ledger.db")
DEFAULT_REPORTS_DIR = os.path.join(CAMPAIGN_ROOT, "reports")

WRITER_VERSION = "sediment_v2_causal"
PRICE_RETURN_TOLERANCE = 0.000051
DIRECTIONAL_DEADBAND = 0.0025
DEFAULT_QUOTE_TOLERANCE_SECONDS: Dict[int, float] = {
    0: 900.0,      # 15 minutes
    1: 1800.0,     # 30 minutes
    4: 3600.0,     # 60 minutes
    24: 7200.0,    # 2 hours for 24h quote match
    72: 14400.0,   # 4 hours
}
DAILY_BAR_FALLBACK_MAX_LAG_SECONDS = 120.0 * 3600.0  # Covers early-close + 3-day holiday weekend next-session close for >=24h horizons

os.makedirs(DEFAULT_SEDIMENT_DIR, exist_ok=True)
os.makedirs(DEFAULT_REPORTS_DIR, exist_ok=True)

logger = logging.getLogger("feed_sediment_calibrator")


def _parse_utc_dt(ts_str: Optional[str]) -> Optional[datetime]:
    s = str(ts_str or "").strip()
    if not s:
        return None
    try:
        norm = re.sub(r"\.(\d+)", lambda m: "." + (m.group(1)[:6]).ljust(6, "0"), s).replace("Z", "+00:00")
        dt = datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        try:
            from email.utils import parsedate_to_datetime
            dt = parsedate_to_datetime(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            return None


def expected_directional_label(
    predicted_direction: str,
    ret_fraction: float,
    deadband: float = DIRECTIONAL_DEADBAND,
) -> str:
    pred = str(predicted_direction or "").upper().strip()
    if pred == "BULLISH":
        if ret_fraction > deadband:
            return "HIT"
        if ret_fraction < -deadband:
            return "MISS"
        return "NOISE"
    if pred == "BEARISH":
        if ret_fraction < -deadband:
            return "HIT"
        if ret_fraction > deadband:
            return "MISS"
        return "NOISE"
    return "NEUTRAL"


def has_verified_endpoint_provenance(
    *,
    baseline_quote_ts: Optional[str],
    outcome_quote_ts: Optional[str],
    price_source: Optional[str],
) -> bool:
    """Returns True only when BOTH baseline and outcome quote timestamps parse cleanly
    and a concrete non-placeholder price_source is recorded."""
    if _parse_utc_dt(baseline_quote_ts) is None:
        return False
    if _parse_utc_dt(outcome_quote_ts) is None:
        return False
    src = str(price_source or "").strip().lower()
    if not src or src in ("unspecified", "unavailable", "unknown", "none", "null"):
        return False
    return True


def validate_outcome_invariants(
    *,
    ingested_at: Optional[str],
    horizon_hours: Union[int, float],
    evaluated_at: Optional[str],
    baseline_spot: Optional[float],
    realized_spot: Optional[float],
    price_return_pct: Optional[float],
    predicted_direction: Optional[str],
    directional_result: Optional[str],
    baseline_quote_ts: Optional[str] = None,
    baseline_receipt_ts: Optional[str] = None,
    outcome_quote_ts: Optional[str] = None,
    outcome_receipt_ts: Optional[str] = None,
    price_source: Optional[str] = None,
    outcome_status: Optional[str] = None,
    return_tol: float = PRICE_RETURN_TOLERANCE,
    deadband: float = DIRECTIONAL_DEADBAND,
    require_verified_endpoint: bool = False,
) -> Tuple[bool, Optional[str]]:
    """
    Enforces the causal and arithmetic invariants required before an outcome may contribute to trust:
      1. Temporal order: evaluated_at >= ingested_at + horizon_hours (never evaluated before ingestion or maturity).
      2. Observation & receipt causality: outcome_quote_ts <= evaluated_at AND outcome_receipt_ts <= evaluated_at
         (rejecting post-grading quotes like WULF +76.18s / BAC +75.44s as 'outcome_quote_after_grading'),
         and never before ingestion or maturity.
      3. Reproducible 4-decimal arithmetic: baseline_spot > 0, realized_spot > 0,
         abs(price_return_pct - (realized_spot / baseline_spot - 1.0)) <= return_tol (default 0.000051),
         and consistent HIT/MISS/NOISE label against the ±0.25% deadband.
      4. Optional verified endpoint provenance enforcement (baseline_quote_ts, outcome_quote_ts, price_source).
    """
    status_u = str(outcome_status or "VALID").upper().strip()
    dir_res = str(directional_result or "").upper().strip()
    if status_u.startswith("UNGRADABLE") or dir_res == "UNGRADABLE":
        return False, "ungradable_missing_or_overdue_quote"

    ing_dt = _parse_utc_dt(ingested_at)
    eval_dt = _parse_utc_dt(evaluated_at)
    if ing_dt is None or eval_dt is None:
        return False, "temporal_missing_timestamp"

    try:
        h_val = float(horizon_hours)
    except (TypeError, ValueError):
        return False, "temporal_invalid_horizon"
    if not math.isfinite(h_val) or h_val < 0.0:
        return False, "temporal_negative_horizon"

    if eval_dt < ing_dt:
        return False, "temporal_evaluated_before_ingested"
    due_dt = ing_dt + timedelta(hours=h_val)
    if eval_dt < due_dt:
        return False, "temporal_premature_maturity"

    if baseline_quote_ts:
        bq_dt = _parse_utc_dt(baseline_quote_ts)
        if bq_dt is None:
            return False, "temporal_invalid_baseline_quote_ts"
        if bq_dt > eval_dt:
            return False, "temporal_baseline_after_grading"

    if baseline_receipt_ts:
        br_dt = _parse_utc_dt(baseline_receipt_ts)
        if br_dt is None:
            return False, "temporal_invalid_baseline_receipt_ts"
        if br_dt > eval_dt:
            return False, "temporal_baseline_after_grading"

    if outcome_quote_ts:
        oq_dt = _parse_utc_dt(outcome_quote_ts)
        if oq_dt is None:
            return False, "temporal_invalid_outcome_quote_ts"
        if oq_dt > eval_dt:
            return False, "outcome_quote_after_grading"
        if oq_dt < ing_dt:
            return False, "temporal_quote_before_ingested"
        if h_val > 0.0 and oq_dt < due_dt - timedelta(seconds=60):
            return False, "temporal_quote_before_maturity"

    if outcome_receipt_ts:
        or_dt = _parse_utc_dt(outcome_receipt_ts)
        if or_dt is None:
            return False, "temporal_invalid_outcome_receipt_ts"
        if or_dt > eval_dt:
            return False, "outcome_quote_after_grading"
        if or_dt < ing_dt:
            return False, "temporal_receipt_before_ingested"

    try:
        b_px = float(baseline_spot)
        r_px = float(realized_spot)
        stored_ret = float(price_return_pct)
    except (TypeError, ValueError):
        return False, "arithmetic_non_numeric_values"

    if not (math.isfinite(b_px) and math.isfinite(r_px) and math.isfinite(stored_ret)):
        return False, "arithmetic_non_finite_values"
    if b_px <= 0.0 or r_px <= 0.0:
        return False, "arithmetic_nonpositive_spot"

    recomputed_ret = (r_px / b_px) - 1.0
    if abs(stored_ret - recomputed_ret) > float(return_tol):
        return False, "arithmetic_return_mismatch"

    pred = str(predicted_direction or "").upper().strip()
    if pred not in ("BULLISH", "BEARISH"):
        return False, "non_directional_prediction"
    if dir_res not in ("HIT", "MISS", "NOISE"):
        return False, "arithmetic_invalid_directional_label"

    exp_from_recomp = expected_directional_label(pred, recomputed_ret, deadband=deadband)
    exp_from_stored = expected_directional_label(pred, stored_ret, deadband=deadband)
    if dir_res != exp_from_recomp:
        # Allow 4-decimal rounding boundary right at ±deadband only when recomputed & stored agree within return_tol
        near_boundary = abs(abs(recomputed_ret) - deadband) <= max(0.000051, float(return_tol))
        if not (near_boundary and dir_res == exp_from_stored):
            return False, "arithmetic_label_mismatch"

    if require_verified_endpoint and not has_verified_endpoint_provenance(
        baseline_quote_ts=baseline_quote_ts,
        outcome_quote_ts=outcome_quote_ts,
        price_source=price_source,
    ):
        return False, "legacy_unverified_endpoint"

    return True, None

# Canonical Authoritative & News Source Domains
DEFAULT_SOURCE_PRIORS: Dict[str, float] = {
    "sec.gov": 2.00,             # Official SEC regulatory filings
    "usaspending.gov": 1.90,     # Verified federal procurement contract awards
    "cisa.gov": 1.85,            # Official DHS CISA cyber vulnerabilities
    "darkreading.com": 1.20,     # Specialized cybersecurity threat intelligence
    "reuters.com": 1.30,         # Tier-1 financial wire
    "bloomberg.com": 1.30,       # Tier-1 financial terminal
    "wsj.com": 1.25,             # Financial journalism
    "apnews.com": 1.15,          # Associated Press general wire
    "prnewswire.com": 1.00,      # Corporate press releases (high volume, mixed intent)
    "globenewswire.com": 1.00,   # Corporate press releases
    "businesswire.com": 1.00,    # Corporate press releases
    "seekingalpha.com": 0.85,    # Retail contributor sentiment (frequent noise)
    "motleyfool.com": 0.70,      # Retail clickbait / promotional content
    "benzinga.com": 0.85,        # Fast headlines, variable quality
    "marketwatch.com": 1.05,     # Market news
    "yahoo.com": 0.95,           # Aggregated wire feeds
    "google.com": 1.00,          # Generic search aggregator
    "investing.com": 1.10,       # Financial markets portal
    "techcrunch.com": 1.15,      # Technology & startup news
    "cnbc.com": 1.15,            # Business & market news
    "ft.com": 1.25,              # Financial Times wire
    "forbes.com": 1.05,          # Financial media
    "fool.com": 0.75,            # Retail commentary
    "pymnts.com": 1.00,          # Payments & fintech intelligence
    "cryptoslate.com": 0.90,     # Crypto & digital assets news
    "biztoc.com": 0.95,          # Business news aggregator
    "aljazeera.com": 1.05,       # Global news reporting
    "livemint.com": 1.00,        # Business & economy news
    "thedrive.com": 1.00,        # Automotive & industrial news
    "techdirt.com": 0.95,        # Tech & regulatory commentary
    "unknown": 1.00              # Default unclassified prior
}


@dataclass
class FeedSedimentItem:
    """Represents a discrete intelligence deposit recorded in the sediment ledger."""
    item_id: str
    ticker: str
    source_domain: str
    headline: str
    published_at: str
    ingested_at: str
    sentiment_score: float       # -1.0 (bearish) to +1.0 (bullish)
    predicted_direction: str     # BULLISH, BEARISH, NEUTRAL
    initial_confidence: float    # 0.0 to 1.0
    baseline_spot: float         # Spot stock price at time of ingestion
    applied_trust_weight: float  # Weight applied at ingestion time
    metadata: Dict[str, Any] = field(default_factory=dict)
    baseline_quote_ts: Optional[str] = None
    baseline_receipt_ts: Optional[str] = None
    price_source: Optional[str] = None
    writer_version: str = WRITER_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetroactiveOutcome:
    """Represents the post-horizon evaluation of market truth vs sediment prediction."""
    item_id: str
    horizon_hours: int           # Evaluation horizon (e.g. 1, 4, 24, 72)
    evaluated_at: str
    realized_spot: float         # Actual spot price at t + horizon
    price_return_pct: float      # Realized return (P_t - P_0) / P_0
    directional_result: str      # HIT, MISS, NOISE, UNGRADABLE
    magnitude_error: float       # Difference between expected move and realized move
    brier_score: float           # Probability calibration error (0.0 = perfect, 1.0 = total miss)
    is_statistically_significant: bool = False
    baseline_quote_ts: Optional[str] = None
    baseline_receipt_ts: Optional[str] = None
    outcome_quote_ts: Optional[str] = None
    outcome_receipt_ts: Optional[str] = None
    price_source: Optional[str] = None
    writer_version: str = WRITER_VERSION
    quarantine_reason: Optional[str] = None
    outcome_status: str = "VALID"
    verified_endpoint: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SourceTrustProfile:
    """Calibrated trust profile and self-training performance metrics for an information source."""
    source_domain: str
    sample_count: int
    hits: int
    misses: int
    neutral_count: int
    hit_rate: float              # hits / (hits + misses)
    information_coefficient: float # Correlation between predicted sentiment and realized return
    false_discovery_rate: float
    calibrated_weight: float     # Clamped between [0.10, 2.50]
    confidence_tier: str         # HIGH_TRUST, MODERATE, NOISY, PENALIZED
    last_calibrated_at: str
    verified_samples: int = 0
    legacy_unverified_samples: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_LEGACY_SEDIMENT_INSERT_RE = re.compile(
    r"^(\s*INSERT\s+(?:OR\s+(?:IGNORE|REPLACE)\s+)?INTO\s+feed_sediment)\s+(VALUES\s*\()",
    re.I,
)


def _rewrite_legacy_sediment_sql(sql: Any) -> Any:
    if isinstance(sql, str) and "feed_sediment" in sql.lower() and "values" in sql.lower():
        return _LEGACY_SEDIMENT_INSERT_RE.sub(
            r"\1 (item_id, ticker, source_domain, headline, published_at, ingested_at, "
            r"sentiment_score, predicted_direction, initial_confidence, baseline_spot, "
            r"applied_trust_weight, metadata_json) \2",
            sql,
            count=1,
        )
    return sql


class _ClosingCursor(sqlite3.Cursor):
    def execute(self, sql: str, parameters: Any = (), /) -> Any:
        return super().execute(_rewrite_legacy_sediment_sql(sql), parameters)

    def executemany(self, sql: str, seq_of_parameters: Any, /) -> Any:
        return super().executemany(_rewrite_legacy_sediment_sql(sql), seq_of_parameters)


class _ClosingConnection(sqlite3.Connection):
    def cursor(self, factory: Any = _ClosingCursor) -> Any:
        return super().cursor(factory)

    def execute(self, sql: str, parameters: Any = (), /) -> Any:
        return super().execute(_rewrite_legacy_sediment_sql(sql), parameters)

    def executemany(self, sql: str, seq_of_parameters: Any, /) -> Any:
        return super().executemany(_rewrite_legacy_sediment_sql(sql), seq_of_parameters)

    def __exit__(self, *args: Any) -> Any:
        try:
            return super().__exit__(*args)
        finally:
            self.close()


class FeedSedimentDatabase:
    """
    SQLite Embedded Ledger for Persistent Sediment History, Market Outcomes,
    and Dynamic Source Trust Calibration Profiles.
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or DEFAULT_DB_PATH
        parent_dir = os.path.dirname(os.path.abspath(self.db_path))
        os.makedirs(parent_dir, exist_ok=True)
        self._init_schema()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, factory=_ClosingConnection)
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Initializes tables, additive migrations, indexes, and metadata store."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # 1. Feed Sediment Layer Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS feed_sediment (
                    item_id TEXT PRIMARY KEY,
                    ticker TEXT NOT NULL,
                    source_domain TEXT NOT NULL,
                    headline TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    ingested_at TEXT NOT NULL,
                    sentiment_score REAL NOT NULL,
                    predicted_direction TEXT NOT NULL,
                    initial_confidence REAL NOT NULL,
                    baseline_spot REAL NOT NULL,
                    applied_trust_weight REAL NOT NULL,
                    metadata_json TEXT,
                    baseline_quote_ts TEXT,
                    baseline_receipt_ts TEXT,
                    price_source TEXT,
                    writer_version TEXT
                )
            """)

            # 2. Retroactive Market Outcomes Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS retroactive_outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_id TEXT NOT NULL,
                    horizon_hours INTEGER NOT NULL,
                    evaluated_at TEXT NOT NULL,
                    realized_spot REAL NOT NULL,
                    price_return_pct REAL NOT NULL,
                    directional_result TEXT NOT NULL,
                    magnitude_error REAL NOT NULL,
                    brier_score REAL NOT NULL,
                    is_statistically_significant INTEGER DEFAULT 0,
                    baseline_quote_ts TEXT,
                    baseline_receipt_ts TEXT,
                    outcome_quote_ts TEXT,
                    outcome_receipt_ts TEXT,
                    price_source TEXT,
                    writer_version TEXT,
                    quarantine_reason TEXT,
                    outcome_status TEXT DEFAULT 'VALID',
                    verified_endpoint INTEGER DEFAULT 0,
                    UNIQUE(item_id, horizon_hours),
                    FOREIGN KEY(item_id) REFERENCES feed_sediment(item_id) ON DELETE CASCADE
                )
            """)

            # 3. Source Trust Registry Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS source_trust_registry (
                    source_domain TEXT PRIMARY KEY,
                    sample_count INTEGER NOT NULL,
                    hits INTEGER NOT NULL,
                    misses INTEGER NOT NULL,
                    neutral_count INTEGER NOT NULL,
                    hit_rate REAL NOT NULL,
                    information_coefficient REAL NOT NULL,
                    false_discovery_rate REAL NOT NULL,
                    calibrated_weight REAL NOT NULL,
                    confidence_tier TEXT NOT NULL,
                    last_calibrated_at TEXT NOT NULL,
                    verified_samples INTEGER DEFAULT 0,
                    legacy_unverified_samples INTEGER DEFAULT 0
                )
            """)

            # 4. Monotonic Mirror Generation & Quarantine Audit Metadata Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sediment_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)

            # Additive schema migration for pre-existing production DBs
            sed_cols = {row[1] for row in cursor.execute("PRAGMA table_info(feed_sediment)").fetchall()}
            for col_name, col_def in (
                ("baseline_quote_ts", "TEXT"),
                ("baseline_receipt_ts", "TEXT"),
                ("price_source", "TEXT"),
                ("writer_version", "TEXT"),
            ):
                if col_name not in sed_cols:
                    cursor.execute(f"ALTER TABLE feed_sediment ADD COLUMN {col_name} {col_def}")

            out_cols = {row[1] for row in cursor.execute("PRAGMA table_info(retroactive_outcomes)").fetchall()}
            for col_name, col_def in (
                ("baseline_quote_ts", "TEXT"),
                ("baseline_receipt_ts", "TEXT"),
                ("outcome_quote_ts", "TEXT"),
                ("outcome_receipt_ts", "TEXT"),
                ("price_source", "TEXT"),
                ("writer_version", "TEXT"),
                ("quarantine_reason", "TEXT"),
                ("outcome_status", "TEXT DEFAULT 'VALID'"),
                ("verified_endpoint", "INTEGER DEFAULT 0"),
            ):
                if col_name not in out_cols:
                    cursor.execute(f"ALTER TABLE retroactive_outcomes ADD COLUMN {col_name} {col_def}")

            reg_cols = {row[1] for row in cursor.execute("PRAGMA table_info(source_trust_registry)").fetchall()}
            for col_name, col_def in (
                ("verified_samples", "INTEGER DEFAULT 0"),
                ("legacy_unverified_samples", "INTEGER DEFAULT 0"),
            ):
                if col_name not in reg_cols:
                    cursor.execute(f"ALTER TABLE source_trust_registry ADD COLUMN {col_name} {col_def}")

            # Fast search indexes
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sediment_ticker ON feed_sediment(ticker)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sediment_source ON feed_sediment(source_domain)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sediment_ingested ON feed_sediment(ingested_at)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_outcomes_item ON retroactive_outcomes(item_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_outcomes_horizon ON retroactive_outcomes(horizon_hours)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_outcomes_quarantine ON retroactive_outcomes(quarantine_reason)")
            conn.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        with self._get_connection() as conn:
            row = conn.execute("SELECT value FROM sediment_meta WHERE key = ?", (key,)).fetchone()
            if row is None:
                return default
            try:
                return json.loads(row["value"])
            except Exception:
                return row["value"]

    def set_meta(self, key: str, value: Any) -> None:
        with self._get_connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO sediment_meta (key, value) VALUES (?, ?)",
                (key, json.dumps(value)),
            )
            conn.commit()

    def next_mirror_generation_id(self) -> int:
        with self._get_connection() as conn:
            row = conn.execute("SELECT value FROM sediment_meta WHERE key = 'mirror_generation_id'").fetchone()
            cur = 0
            if row is not None:
                try:
                    cur = int(json.loads(row["value"]))
                except Exception:
                    try:
                        cur = int(row["value"])
                    except Exception:
                        cur = 0
            nxt = cur + 1
            now_iso = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT OR REPLACE INTO sediment_meta (key, value) VALUES ('mirror_generation_id', ?)",
                (json.dumps(nxt),),
            )
            conn.execute(
                "INSERT OR REPLACE INTO sediment_meta (key, value) VALUES ('mirror_synced_at', ?)",
                (json.dumps(now_iso),),
            )
            conn.commit()
            return nxt

    @staticmethod
    def _normalize_iso_utc(ts_str: str) -> str:
        s = str(ts_str or "").strip()
        if not s:
            return datetime.now(timezone.utc).isoformat()
        try:
            norm = re.sub(r"\.(\d+)", lambda m: "." + (m.group(1)[:6]).ljust(6, "0"), s).replace("Z", "+00:00")
            dt = datetime.fromisoformat(norm)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
        except Exception:
            try:
                from email.utils import parsedate_to_datetime
                dt = parsedate_to_datetime(s)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(timezone.utc).isoformat()
            except Exception:
                return datetime.now(timezone.utc).isoformat()

    def insert_sediment_item(self, item: FeedSedimentItem) -> bool:
        """Inserts a new feed item into the sediment ledger. Ignores duplicates."""
        pub_iso = self._normalize_iso_utc(item.published_at)
        ing_iso = self._normalize_iso_utc(item.ingested_at)
        b_qts = self._normalize_iso_utc(item.baseline_quote_ts) if item.baseline_quote_ts else ing_iso
        b_rts = self._normalize_iso_utc(item.baseline_receipt_ts) if item.baseline_receipt_ts else ing_iso
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("""
                    INSERT OR IGNORE INTO feed_sediment (
                        item_id, ticker, source_domain, headline, published_at,
                        ingested_at, sentiment_score, predicted_direction,
                        initial_confidence, baseline_spot, applied_trust_weight,
                        metadata_json, baseline_quote_ts, baseline_receipt_ts,
                        price_source, writer_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    item.item_id,
                    item.ticker.upper(),
                    item.source_domain.lower(),
                    item.headline,
                    pub_iso,
                    ing_iso,
                    item.sentiment_score,
                    item.predicted_direction.upper(),
                    item.initial_confidence,
                    item.baseline_spot,
                    item.applied_trust_weight,
                    json.dumps(item.metadata),
                    b_qts,
                    b_rts,
                    item.price_source or "unspecified",
                    item.writer_version or WRITER_VERSION,
                ))
                conn.commit()
                return cursor.rowcount > 0
            except Exception as e:
                logger.error(f"Error inserting sediment item {item.item_id}: {e}")
                return False

    def insert_retroactive_outcome(self, outcome: RetroactiveOutcome) -> bool:
        """Inserts or replaces an evaluated retroactive market outcome."""
        eval_iso = self._normalize_iso_utc(outcome.evaluated_at)
        b_qts = self._normalize_iso_utc(outcome.baseline_quote_ts) if outcome.baseline_quote_ts else None
        b_rts = self._normalize_iso_utc(outcome.baseline_receipt_ts) if outcome.baseline_receipt_ts else None
        o_qts = self._normalize_iso_utc(outcome.outcome_quote_ts) if outcome.outcome_quote_ts else None
        o_rts = self._normalize_iso_utc(outcome.outcome_receipt_ts) if outcome.outcome_receipt_ts else None
        status_eff = outcome.outcome_status or ("QUARANTINED" if outcome.quarantine_reason else "VALID")
        ver_ep = 1 if (
            int(outcome.verified_endpoint or 0) == 1
            or (
                not outcome.quarantine_reason
                and str(status_eff).upper() == "VALID"
                and has_verified_endpoint_provenance(
                    baseline_quote_ts=b_qts,
                    outcome_quote_ts=o_qts,
                    price_source=outcome.price_source,
                )
            )
        ) else 0
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("""
                    INSERT OR REPLACE INTO retroactive_outcomes (
                        item_id, horizon_hours, evaluated_at, realized_spot,
                        price_return_pct, directional_result, magnitude_error,
                        brier_score, is_statistically_significant,
                        baseline_quote_ts, baseline_receipt_ts,
                        outcome_quote_ts, outcome_receipt_ts, price_source,
                        writer_version, quarantine_reason, outcome_status, verified_endpoint
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    outcome.item_id,
                    outcome.horizon_hours,
                    eval_iso,
                    outcome.realized_spot,
                    outcome.price_return_pct,
                    outcome.directional_result,
                    outcome.magnitude_error,
                    outcome.brier_score,
                    1 if outcome.is_statistically_significant else 0,
                    b_qts,
                    b_rts,
                    o_qts,
                    o_rts,
                    outcome.price_source,
                    outcome.writer_version or WRITER_VERSION,
                    outcome.quarantine_reason,
                    status_eff,
                    ver_ep,
                ))
                conn.commit()
                return True
            except Exception as e:
                logger.error(f"Error inserting retroactive outcome for {outcome.item_id}: {e}")
                return False

    def get_unevaluated_items(self, horizon_hours: int = 24, now_utc_dt: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Returns directional sediment items older than horizon_hours that lack an outcome record."""
        ref_now = (now_utc_dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
        cutoff_dt = ref_now - timedelta(hours=horizon_hours)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT s.* FROM feed_sediment s
                LEFT JOIN retroactive_outcomes o
                    ON s.item_id = o.item_id AND o.horizon_hours = ?
                WHERE o.id IS NULL
                  AND s.predicted_direction IN ('BULLISH', 'BEARISH')
            """, (horizon_hours,))
            rows = []
            for row in cursor.fetchall():
                d = dict(row)
                ing_dt = _parse_utc_dt(d.get("ingested_at"))
                if ing_dt is not None and ing_dt <= cutoff_dt:
                    rows.append(d)
            return rows

    def upsert_source_trust(self, profile: SourceTrustProfile) -> None:
        """Saves calibrated source trust profile."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO source_trust_registry (
                    source_domain, sample_count, hits, misses, neutral_count,
                    hit_rate, information_coefficient, false_discovery_rate,
                    calibrated_weight, confidence_tier, last_calibrated_at,
                    verified_samples, legacy_unverified_samples
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                profile.source_domain.lower(),
                profile.sample_count,
                profile.hits,
                profile.misses,
                profile.neutral_count,
                profile.hit_rate,
                profile.information_coefficient,
                profile.false_discovery_rate,
                profile.calibrated_weight,
                profile.confidence_tier,
                profile.last_calibrated_at,
                int(getattr(profile, "verified_samples", profile.sample_count) or 0),
                int(getattr(profile, "legacy_unverified_samples", 0) or 0),
            ))
            conn.commit()

    def get_source_trust(self, source_domain: str) -> Optional[SourceTrustProfile]:
        """Fetches calibrated trust profile for a source domain."""
        dom = source_domain.lower().strip()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM source_trust_registry WHERE source_domain = ?", (dom,))
            row = cursor.fetchone()
            if row:
                keys = row.keys()
                return SourceTrustProfile(
                    source_domain=row["source_domain"],
                    sample_count=row["sample_count"],
                    hits=row["hits"],
                    misses=row["misses"],
                    neutral_count=row["neutral_count"],
                    hit_rate=row["hit_rate"],
                    information_coefficient=row["information_coefficient"],
                    false_discovery_rate=row["false_discovery_rate"],
                    calibrated_weight=row["calibrated_weight"],
                    confidence_tier=row["confidence_tier"],
                    last_calibrated_at=row["last_calibrated_at"],
                    verified_samples=int(row["verified_samples"] or 0) if "verified_samples" in keys else int(row["sample_count"] or 0),
                    legacy_unverified_samples=int(row["legacy_unverified_samples"] or 0) if "legacy_unverified_samples" in keys else 0,
                )
        return None

    def get_all_source_trusts(self) -> List[SourceTrustProfile]:
        """Returns all registered source trust profiles sorted by calibrated weight descending."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM source_trust_registry ORDER BY calibrated_weight DESC, sample_count DESC")
            profiles = []
            for row in cursor.fetchall():
                keys = row.keys()
                profiles.append(SourceTrustProfile(
                    source_domain=row["source_domain"],
                    sample_count=row["sample_count"],
                    hits=row["hits"],
                    misses=row["misses"],
                    neutral_count=row["neutral_count"],
                    hit_rate=row["hit_rate"],
                    information_coefficient=row["information_coefficient"],
                    false_discovery_rate=row["false_discovery_rate"],
                    calibrated_weight=row["calibrated_weight"],
                    confidence_tier=row["confidence_tier"],
                    last_calibrated_at=row["last_calibrated_at"],
                    verified_samples=int(row["verified_samples"] or 0) if "verified_samples" in keys else int(row["sample_count"] or 0),
                    legacy_unverified_samples=int(row["legacy_unverified_samples"] or 0) if "legacy_unverified_samples" in keys else 0,
                ))
            return profiles

    def get_sediment_stats(self) -> Dict[str, Any]:
        """Computes aggregate repository statistics."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM feed_sediment")
            total_sediment = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM retroactive_outcomes")
            total_outcomes = cursor.fetchone()[0]

            cursor.execute(
                "SELECT COUNT(*) FROM retroactive_outcomes "
                "WHERE (quarantine_reason IS NULL OR quarantine_reason = '') "
                "AND COALESCE(outcome_status, 'VALID') = 'VALID'"
            )
            valid_outcomes = cursor.fetchone()[0]

            cursor.execute(
                "SELECT COUNT(*) FROM retroactive_outcomes "
                "WHERE (quarantine_reason IS NOT NULL AND quarantine_reason != '') "
                "OR COALESCE(outcome_status, 'VALID') != 'VALID'"
            )
            quarantined_outcomes = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM source_trust_registry")
            total_sources = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(DISTINCT ticker) FROM feed_sediment")
            tracked_tickers = cursor.fetchone()[0]

            gen_row = cursor.execute(
                "SELECT value FROM sediment_meta WHERE key = 'mirror_generation_id'"
            ).fetchone()
            try:
                gen_id = int(json.loads(gen_row[0])) if gen_row else 0
            except Exception:
                gen_id = 0

            return {
                "total_sediment_items": total_sediment,
                "total_outcomes_evaluated": total_outcomes,
                "valid_outcomes_count": valid_outcomes,
                "quarantined_outcomes_count": quarantined_outcomes,
                "tracked_sources_count": total_sources,
                "tracked_tickers_count": tracked_tickers,
                "mirror_generation_id": gen_id,
                "database_path": self.db_path
            }


class FeedSedimentCalibrator:
    """
    24/7 Automated Feed Sediment Tracking, Retroactive Truth Assessment,
    and Dynamic Bayesian Source Trust Calibration Engine.
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        source_priors: Optional[Dict[str, float]] = None,
        bridge: Optional[Any] = None,
        auto_sync_mirror: bool = False,
        mirror_path: Optional[str] = None,
        writer_version: str = WRITER_VERSION,
    ) -> None:
        self.db = FeedSedimentDatabase(db_path=db_path)
        self.source_priors = source_priors or dict(DEFAULT_SOURCE_PRIORS)
        self.bridge = bridge
        self.auto_sync_mirror = bool(auto_sync_mirror)
        self.mirror_path = mirror_path
        self.writer_version = str(writer_version or WRITER_VERSION)
        self._dirty_for_mirror = False
        self._mirror_sync_count = 0

    @contextmanager
    def batch_mode(self):
        """Suppresses per-item mirror backups during a batch and flushes at most once on exit."""
        prev = self.auto_sync_mirror
        self.auto_sync_mirror = False
        try:
            yield self
        finally:
            self.auto_sync_mirror = prev
            if self._dirty_for_mirror:
                self.sync_mirror()

    def _resolve_mirror_target(self) -> Optional[str]:
        if self.mirror_path:
            return os.path.abspath(str(self.mirror_path))
        if os.path.normcase(os.path.abspath(self.db.db_path)) == os.path.normcase(os.path.abspath(DEFAULT_DB_PATH)):
            return os.path.abspath(os.path.join(os.path.dirname(CAMPAIGN_ROOT), "database", "sediment_ledger.db"))
        return None

    def get_mirror_generation_id(self) -> int:
        val = self.db.get_meta("mirror_generation_id", 0)
        try:
            return int(val or 0)
        except (TypeError, ValueError):
            return 0

    def sync_mirror(self, force: bool = False) -> Dict[str, Any]:
        """Publishes a single batch mirror snapshot with a monotonic generation_id."""
        target = self._resolve_mirror_target()
        if not target:
            self._dirty_for_mirror = False
            return {"synced": False, "reason": "no_mirror_configured", "generation_id": self.get_mirror_generation_id()}
        if not force and not self._dirty_for_mirror:
            return {"synced": False, "reason": "clean", "generation_id": self.get_mirror_generation_id(), "mirror_path": target}
        try:
            if os.path.normcase(target) == os.path.normcase(os.path.abspath(self.db.db_path)):
                self._dirty_for_mirror = False
                return {"synced": False, "reason": "same_path", "generation_id": self.get_mirror_generation_id()}
            parent_dir = os.path.dirname(target)
            if not os.path.exists(parent_dir):
                return {"synced": False, "reason": "missing_parent_dir", "generation_id": self.get_mirror_generation_id()}
            gen_id = self.db.next_mirror_generation_id()
            with self.db._get_connection() as src_conn:
                with closing(sqlite3.connect(target, timeout=30.0)) as dst_conn:
                    dst_conn.execute("PRAGMA busy_timeout=30000;")
                    src_conn.backup(dst_conn)
            self._dirty_for_mirror = False
            self._mirror_sync_count += 1
            return {
                "synced": True,
                "generation_id": gen_id,
                "mirror_path": target,
                "sync_count": self._mirror_sync_count,
            }
        except Exception as e_sync:
            logger.debug(f"[SEDIMENT] Shared DB mirror skipped: {e_sync}")
            return {"synced": False, "reason": f"error:{type(e_sync).__name__}", "generation_id": self.get_mirror_generation_id()}

    def _maybe_sync_mirror(self) -> None:
        if self.auto_sync_mirror and self._dirty_for_mirror:
            self.sync_mirror()

    @staticmethod
    def extract_source_domain(url_or_name: str) -> str:
        """Extracts cleaned base domain or canonical identifier from URL or text."""
        raw = str(url_or_name or "").lower().strip()
        if not raw:
            return "unknown"
        # Extract domain if full URL provided
        if "://" in raw:
            parts = raw.split("://", 1)[1].split("/", 1)[0].split("?", 1)[0]
            raw = parts
        # Strip common subdomains
        if raw.startswith("www."):
            raw = raw[4:]
        if raw.startswith("news."):
            raw = raw[5:]
        if raw.startswith("feeds."):
            raw = raw[6:]
        # Common canonical tags
        if "sec.gov" in raw or "edgar" in raw:
            return "sec.gov"
        if "usaspending" in raw or "usa spending" in raw or "sam.gov" in raw:
            return "usaspending.gov"
        if "cisa.gov" in raw:
            return "cisa.gov"
        if "darkreading" in raw or "dark reading" in raw:
            return "darkreading.com"
        if "reuters" in raw:
            return "reuters.com"
        if "bloomberg" in raw:
            return "bloomberg.com"
        if "seekingalpha" in raw:
            return "seekingalpha.com"
        if "motley" in raw or "fool.com" in raw:
            return "motleyfool.com"
        if "prnewswire" in raw:
            return "prnewswire.com"
        if "benzinga" in raw:
            return "benzinga.com"
        if "marketwatch" in raw:
            return "marketwatch.com"
        if "yahoo" in raw:
            return "yahoo.com"
        return raw or "unknown"

    def record_feed_item(
        self,
        ticker: str,
        source: str,
        headline: str,
        sentiment_score: float,
        spot_price: float,
        published_at: Optional[str] = None,
        initial_confidence: float = 0.60,
        metadata: Optional[Dict[str, Any]] = None,
        *,
        ingested_at: Optional[str] = None,
        baseline_quote_ts: Optional[str] = None,
        baseline_receipt_ts: Optional[str] = None,
        price_source: Optional[str] = None,
        writer_version: Optional[str] = None,
    ) -> FeedSedimentItem:
        """
        Deposits a new intelligence item into the sediment ledger.
        Retrieves current calibrated trust weight for the source.
        """
        now_utc = self.db._normalize_iso_utc(ingested_at) if ingested_at else datetime.now(timezone.utc).isoformat()
        pub_time = self.db._normalize_iso_utc(published_at) if published_at else now_utc
        b_qts = self.db._normalize_iso_utc(baseline_quote_ts) if baseline_quote_ts else now_utc
        b_rts = self.db._normalize_iso_utc(baseline_receipt_ts) if baseline_receipt_ts else now_utc
        p_src = str(price_source or (metadata or {}).get("price_source") or "spot_quote")
        w_ver = str(writer_version or self.writer_version or WRITER_VERSION)
        domain = self.extract_source_domain(source)

        # Direction classification
        if sentiment_score > 0.15:
            direction = "BULLISH"
        elif sentiment_score < -0.15:
            direction = "BEARISH"
        else:
            direction = "NEUTRAL"

        # Lookup current calibrated trust weight
        current_weight = self.get_calibrated_source_weight(domain)

        # Generate deterministic or UUID item_id
        seed_str = f"{ticker.upper()}:{domain}:{headline.strip().lower()}:{pub_time[:10]}"
        item_id = str(uuid.uuid5(uuid.NAMESPACE_URL, seed_str))

        meta_out = dict(metadata or {})
        meta_out.setdefault("baseline_quote_ts", b_qts)
        meta_out.setdefault("baseline_receipt_ts", b_rts)
        meta_out.setdefault("price_source", p_src)
        meta_out.setdefault("writer_version", w_ver)

        item = FeedSedimentItem(
            item_id=item_id,
            ticker=ticker.upper(),
            source_domain=domain,
            headline=headline.strip(),
            published_at=pub_time,
            ingested_at=now_utc,
            sentiment_score=round(float(sentiment_score), 4),
            predicted_direction=direction,
            initial_confidence=round(max(0.0, min(1.0, float(initial_confidence))), 3),
            baseline_spot=round(max(0.01, float(spot_price)), 4),
            applied_trust_weight=round(float(current_weight), 3),
            metadata=meta_out,
            baseline_quote_ts=b_qts,
            baseline_receipt_ts=b_rts,
            price_source=p_src,
            writer_version=w_ver,
        )

        if self.db.insert_sediment_item(item):
            self._dirty_for_mirror = True
            self._maybe_sync_mirror()
        return item

    def get_calibrated_source_weight(self, source_domain: str) -> float:
        """
        Returns the dynamically calibrated trust weight for a source.
        Falls back to Bayesian prior if sample count is insufficient (< 3).
        """
        domain = self.extract_source_domain(source_domain)
        profile = self.db.get_source_trust(domain)
        if profile is not None and profile.sample_count >= 3:
            return profile.calibrated_weight

        # Fallback to configured or default domain prior
        prior = self.source_priors.get(domain, self.source_priors.get("unknown", 1.00))
        return prior

    def retroactively_assess_outcomes(
        self,
        horizon_hours: int = 24,
        quote_lookup_func: Optional[Any] = None,
        *,
        max_quote_lag_seconds: Optional[float] = None,
        mark_ungradable: bool = True,
        now_utc_dt: Optional[datetime] = None,
    ) -> List[RetroactiveOutcome]:
        """
        Evaluates historical sediment items against realized market price action.
        Enforces temporal maturity, quote-timestamp matching tolerance, and
        reproducible arithmetic. Never reuses one overdue current quote across
        1h/4h/24h horizons; unobservable horizons are marked explicitly ungradable.
        """
        ref_now = (now_utc_dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
        now_utc = ref_now.isoformat()
        unevaluated = self.db.get_unevaluated_items(horizon_hours=horizon_hours, now_utc_dt=ref_now)
        evaluated_outcomes: List[RetroactiveOutcome] = []
        any_db_write = False

        if not unevaluated:
            return evaluated_outcomes

        default_tol = DEFAULT_QUOTE_TOLERANCE_SECONDS.get(
            int(horizon_hours),
            max(1800.0, float(horizon_hours) * 300.0),
        )
        tol_sec = float(max_quote_lag_seconds) if max_quote_lag_seconds is not None else float(default_tol)

        for row in unevaluated:
            ticker = row["ticker"]
            baseline = float(row["baseline_spot"])
            if not math.isfinite(baseline) or baseline <= 0.0:
                continue
            pred_dir = str(row["predicted_direction"]).upper()
            if pred_dir not in ("BULLISH", "BEARISH"):
                continue
            conf = float(row["initial_confidence"])
            sentiment = float(row["sentiment_score"])
            ing_dt = _parse_utc_dt(row["ingested_at"])
            if ing_dt is None:
                continue
            due_dt = ing_dt + timedelta(hours=horizon_hours)
            if ref_now < due_dt:
                continue

            b_qts = row.get("baseline_quote_ts") or row["ingested_at"]
            b_rts = row.get("baseline_receipt_ts") or row["ingested_at"]
            eval_dt_row = max(ref_now, due_dt)
            eval_iso_row = eval_dt_row.isoformat()
            realized_spot: Optional[float] = None
            outcome_quote_ts: Optional[str] = None
            outcome_receipt_ts: Optional[str] = None
            price_source: Optional[str] = None
            ungradable_reason: Optional[str] = None
            post_grading_rejected = False

            # 1. Obtain point-in-time realized spot price + quote observation & receipt timestamps
            if quote_lookup_func is not None:
                try:
                    lookup_res = quote_lookup_func(ticker, row["ingested_at"], horizon_hours)
                except Exception as e:
                    logger.debug(f"Quote lookup func failed for {ticker}: {e}")
                    lookup_res = None

                if isinstance(lookup_res, dict):
                    raw_spot = lookup_res.get("spot", lookup_res.get("price", lookup_res.get("realized_spot")))
                    realized_spot = float(raw_spot) if raw_spot is not None else None
                    outcome_quote_ts = lookup_res.get("quote_ts") or lookup_res.get("observed_at")
                    outcome_receipt_ts = (
                        lookup_res.get("outcome_receipt_ts")
                        or lookup_res.get("receipt_ts")
                        or lookup_res.get("received_at")
                    )
                    price_source = str(lookup_res.get("price_source") or lookup_res.get("source") or "quote_lookup_func")
                    if lookup_res.get("synthetic"):
                        realized_spot = None
                        ungradable_reason = "synthetic_quote_rejected"
                    elif lookup_res.get("ungradable_reason"):
                        realized_spot = None
                        ungradable_reason = str(lookup_res["ungradable_reason"])
                elif isinstance(lookup_res, (tuple, list)) and len(lookup_res) >= 2:
                    realized_spot = float(lookup_res[0]) if lookup_res[0] is not None else None
                    outcome_quote_ts = str(lookup_res[1]) if lookup_res[1] else None
                    price_source = str(lookup_res[2]) if len(lookup_res) >= 3 and lookup_res[2] else "quote_lookup_func"
                    outcome_receipt_ts = str(lookup_res[3]) if len(lookup_res) >= 4 and lookup_res[3] else None
                elif lookup_res is not None:
                    realized_spot = float(lookup_res)
                    outcome_quote_ts = eval_iso_row if horizon_hours == 0 else due_dt.isoformat()
                    outcome_receipt_ts = eval_iso_row
                    price_source = "quote_lookup_func"

                if realized_spot is not None and outcome_quote_ts:
                    oq_dt = _parse_utc_dt(outcome_quote_ts)
                    or_dt = _parse_utc_dt(outcome_receipt_ts) if outcome_receipt_ts else None
                    if oq_dt is None:
                        realized_spot = None
                        ungradable_reason = "invalid_outcome_quote_ts"
                    elif oq_dt > eval_dt_row or (or_dt is not None and or_dt > eval_dt_row):
                        # Finding #12: NEVER accept a quote observed or received AFTER grading cutoff!
                        post_grading_rejected = True
                        ungradable_reason = "outcome_quote_after_grading"
                    else:
                        effective_tol = (
                            DAILY_BAR_FALLBACK_MAX_LAG_SECONDS
                            if (price_source == "daily_bar_close" and horizon_hours >= 24)
                            else tol_sec
                        )
                        lag_from_due = (oq_dt - due_dt).total_seconds()
                        if oq_dt < ing_dt or (horizon_hours > 0 and lag_from_due < -60.0):
                            realized_spot = None
                            ungradable_reason = "quote_before_maturity"
                        elif lag_from_due > effective_tol:
                            realized_spot = None
                            ungradable_reason = f"quote_outside_tolerance_{int(lag_from_due)}s"
                        elif outcome_receipt_ts is None:
                            outcome_receipt_ts = eval_iso_row
                elif realized_spot is None and ungradable_reason is None:
                    overdue_s = (eval_dt_row - due_dt).total_seconds()
                    if overdue_s > tol_sec:
                        ungradable_reason = f"missing_quote_overdue_{int(overdue_s)}s"

            elif self.bridge is not None:
                # Bridge provides only a LIVE current quote: NEVER stamp it onto an overdue horizon!
                overdue_s = (eval_dt_row - due_dt).total_seconds()
                if overdue_s > tol_sec:
                    ungradable_reason = f"overdue_no_historical_quote_{int(overdue_s)}s"
                else:
                    try:
                        quote = self.bridge.get_equity_quote(ticker) or {}
                        if quote.get("synthetic"):
                            ungradable_reason = "synthetic_bridge_quote_rejected"
                        else:
                            q_ts_raw = quote.get("observed_at") or quote.get("updated_at") or quote.get("timestamp") or eval_iso_row
                            q_rec_raw = quote.get("received_at") or eval_iso_row
                            oq_dt = _parse_utc_dt(q_ts_raw)
                            or_dt = _parse_utc_dt(q_rec_raw)
                            if oq_dt is None or abs((oq_dt - due_dt).total_seconds()) > tol_sec or oq_dt < ing_dt:
                                ungradable_reason = "bridge_quote_timestamp_outside_tolerance"
                            elif oq_dt > eval_dt_row or (or_dt is not None and or_dt > eval_dt_row):
                                post_grading_rejected = True
                                ungradable_reason = "outcome_quote_after_grading"
                            else:
                                raw_px = quote.get("last_trade_price", quote.get("spot"))
                                if raw_px is not None:
                                    realized_spot = float(raw_px)
                                    outcome_quote_ts = oq_dt.isoformat()
                                    outcome_receipt_ts = or_dt.isoformat() if or_dt is not None else eval_iso_row
                                    price_source = str(quote.get("source") or "bridge_live_quote")
                    except Exception as e:
                        logger.debug(f"Bridge equity quote query failed for {ticker}: {e}")

            if post_grading_rejected:
                # Quarantine post-grading quote explicitly so audit trail preserves the violation
                r_px_q = round(float(realized_spot), 4) if (realized_spot is not None and math.isfinite(realized_spot) and realized_spot > 0.0) else 0.0
                ret_q = round((r_px_q / baseline) - 1.0, 4) if r_px_q > 0.0 else 0.0
                dir_q = expected_directional_label(pred_dir, ret_q, deadband=DIRECTIONAL_DEADBAND) if r_px_q > 0.0 else "UNGRADABLE"
                quarantined_post = RetroactiveOutcome(
                    item_id=row["item_id"],
                    horizon_hours=horizon_hours,
                    evaluated_at=eval_iso_row,
                    realized_spot=r_px_q,
                    price_return_pct=ret_q,
                    directional_result=dir_q,
                    magnitude_error=0.0,
                    brier_score=0.25,
                    is_statistically_significant=False,
                    baseline_quote_ts=b_qts,
                    baseline_receipt_ts=b_rts,
                    outcome_quote_ts=outcome_quote_ts,
                    outcome_receipt_ts=outcome_receipt_ts,
                    price_source=price_source or "quote_lookup_func",
                    writer_version=self.writer_version,
                    quarantine_reason="outcome_quote_after_grading",
                    outcome_status="QUARANTINED",
                    verified_endpoint=0,
                )
                if self.db.insert_retroactive_outcome(quarantined_post):
                    any_db_write = True
                continue

            if realized_spot is None or not math.isfinite(realized_spot) or realized_spot <= 0.0:
                if mark_ungradable and ungradable_reason:
                    ungradable_outcome = RetroactiveOutcome(
                        item_id=row["item_id"],
                        horizon_hours=horizon_hours,
                        evaluated_at=eval_iso_row,
                        realized_spot=0.0,
                        price_return_pct=0.0,
                        directional_result="UNGRADABLE",
                        magnitude_error=0.0,
                        brier_score=0.25,
                        is_statistically_significant=False,
                        baseline_quote_ts=b_qts,
                        baseline_receipt_ts=b_rts,
                        outcome_quote_ts=outcome_quote_ts,
                        outcome_receipt_ts=outcome_receipt_ts,
                        price_source=price_source or "unavailable",
                        writer_version=self.writer_version,
                        quarantine_reason=ungradable_reason,
                        outcome_status="UNGRADABLE_OVERDUE" if "overdue" in ungradable_reason else "UNGRADABLE_MISSING_QUOTE",
                        verified_endpoint=0,
                    )
                    if self.db.insert_retroactive_outcome(ungradable_outcome):
                        any_db_write = True
                continue

            # 2. Compute realized price return from stored 4-decimal spot to stay within 0.000051 precision
            realized_stored = round(realized_spot, 4)
            ret_pct = (realized_stored / baseline) - 1.0
            ret_stored = round(ret_pct, 4)
            stat_sig = abs(ret_pct) >= 0.0075  # >= 0.75% move considered significant

            # 3. Directional Verification
            dir_result = expected_directional_label(pred_dir, ret_pct, deadband=DIRECTIONAL_DEADBAND)
            if pred_dir == "BULLISH":
                prob_up = 0.50 + 0.40 * conf
                actual_binary = 1.0 if dir_result == "HIT" else (0.0 if dir_result == "MISS" else 0.5)
            else:
                prob_up = 0.50 - 0.40 * conf
                actual_binary = 0.0 if dir_result == "HIT" else (1.0 if dir_result == "MISS" else 0.5)

            # 4. Brier Calibration Score: (Forecasted Probability - Binary Outcome)^2
            brier = round((prob_up - actual_binary) ** 2, 4)
            expected_move = sentiment * 0.03  # Expected ~3% move for full conviction
            mag_error = round(abs(expected_move - ret_pct), 4)

            eff_oq_ts = outcome_quote_ts or eval_iso_row
            eff_or_ts = outcome_receipt_ts or eval_iso_row
            eff_psrc = price_source or "quote_lookup_func"
            ok_inv, inv_reason = validate_outcome_invariants(
                ingested_at=row["ingested_at"],
                horizon_hours=horizon_hours,
                evaluated_at=eval_iso_row,
                baseline_spot=baseline,
                realized_spot=realized_stored,
                price_return_pct=ret_stored,
                predicted_direction=pred_dir,
                directional_result=dir_result,
                baseline_quote_ts=b_qts,
                baseline_receipt_ts=b_rts,
                outcome_quote_ts=eff_oq_ts,
                outcome_receipt_ts=eff_or_ts,
                price_source=eff_psrc,
                outcome_status="VALID",
            )
            is_verified = bool(
                ok_inv
                and has_verified_endpoint_provenance(
                    baseline_quote_ts=b_qts,
                    outcome_quote_ts=eff_oq_ts,
                    price_source=eff_psrc,
                )
            )
            out_status = (
                ("VALID" if is_verified else "legacy_unverified_endpoint")
                if ok_inv
                else "QUARANTINED"
            )

            outcome = RetroactiveOutcome(
                item_id=row["item_id"],
                horizon_hours=horizon_hours,
                evaluated_at=eval_iso_row,
                realized_spot=realized_stored,
                price_return_pct=ret_stored,
                directional_result=dir_result,
                magnitude_error=mag_error,
                brier_score=brier,
                is_statistically_significant=stat_sig,
                baseline_quote_ts=b_qts,
                baseline_receipt_ts=b_rts,
                outcome_quote_ts=eff_oq_ts,
                outcome_receipt_ts=eff_or_ts,
                price_source=eff_psrc,
                writer_version=self.writer_version,
                quarantine_reason=None if ok_inv else inv_reason,
                outcome_status=out_status,
                verified_endpoint=1 if is_verified else 0,
            )

            if self.db.insert_retroactive_outcome(outcome):
                any_db_write = True
            if ok_inv:
                evaluated_outcomes.append(outcome)

        if any_db_write:
            self._dirty_for_mirror = True
            self._maybe_sync_mirror()
        logger.info(f"[SEDIMENT] Evaluated {len(evaluated_outcomes)} sediment items at {horizon_hours}h horizon.")
        return evaluated_outcomes

    def quarantine_invalid_outcomes(
        self,
        *,
        return_tol: float = PRICE_RETURN_TOLERANCE,
        deadband: float = DIRECTIONAL_DEADBAND,
    ) -> Dict[str, Any]:
        """
        Idempotently scans retroactive_outcomes joined with feed_sediment and:
          1. Quarantines temporally impossible rows (evaluated_at < ingested_at, premature maturity,
             post-grading outcome_quote_ts/outcome_receipt_ts > evaluated_at) and arithmetically
             inconsistent rows (|stored - recomputed| > return_tol, default 0.000051).
          2. Separates untraceable legacy outcomes lacking verified endpoint provenance
             (outcome_quote_ts / baseline_quote_ts / price_source) into
             `outcome_status = 'legacy_unverified_endpoint'` with `verified_endpoint = 0`,
             preserving them for audit while excluding them from verified trust calibration.
          3. True 0-write no-op on subsequent clean passes when zero rows change!
        """
        now_utc = datetime.now(timezone.utc).isoformat()
        updates: List[Tuple[Optional[str], str, int, int]] = []
        by_reason: Dict[str, int] = {}
        by_writer: Dict[str, Dict[str, Any]] = {}
        total_scanned = 0
        valid_count = 0
        verified_valid_count = 0
        legacy_unverified_count = 0
        newly_legacy_marked_count = 0
        quarantined_count = 0
        newly_quarantined_count = 0

        with self.db._get_connection() as conn:
            rows = conn.execute("""
                SELECT
                    o.id, o.item_id, o.horizon_hours, o.evaluated_at,
                    o.realized_spot, o.price_return_pct, o.directional_result,
                    o.baseline_quote_ts, o.baseline_receipt_ts,
                    o.outcome_quote_ts, o.outcome_receipt_ts,
                    o.price_source, o.writer_version, o.quarantine_reason,
                    o.outcome_status, o.verified_endpoint,
                    s.ingested_at, s.baseline_spot, s.predicted_direction,
                    s.baseline_quote_ts AS sediment_baseline_quote_ts,
                    s.baseline_receipt_ts AS sediment_baseline_receipt_ts,
                    s.price_source AS sediment_price_source,
                    s.writer_version AS sediment_writer_version
                FROM retroactive_outcomes o
                LEFT JOIN feed_sediment s ON s.item_id = o.item_id
            """).fetchall()

            for r in rows:
                total_scanned += 1
                w_ver = str(r["writer_version"] or r["sediment_writer_version"] or "legacy_unknown").strip() or "legacy_unknown"
                w_stat = by_writer.setdefault(
                    w_ver,
                    {"total": 0, "valid": 0, "legacy_unverified": 0, "excluded": 0, "reasons": {}},
                )
                w_stat["total"] += 1

                existing_q = str(r["quarantine_reason"] or "").strip()
                existing_status_raw = str(r["outcome_status"] or "VALID").strip()
                existing_status_u = existing_status_raw.upper()
                cur_verified = int(r["verified_endpoint"] or 0) if r["verified_endpoint"] is not None else 0

                eff_b_qts = r["baseline_quote_ts"] or r["sediment_baseline_quote_ts"]
                eff_b_rts = r["baseline_receipt_ts"] or r["sediment_baseline_receipt_ts"]
                eff_o_qts = r["outcome_quote_ts"]
                eff_o_rts = r["outcome_receipt_ts"]
                eff_psrc = r["price_source"] or r["sediment_price_source"]

                if r["ingested_at"] is None:
                    ok, reason = False, "orphaned_outcome_missing_sediment"
                else:
                    ok, reason = validate_outcome_invariants(
                        ingested_at=r["ingested_at"],
                        horizon_hours=r["horizon_hours"],
                        evaluated_at=r["evaluated_at"],
                        baseline_spot=r["baseline_spot"],
                        realized_spot=r["realized_spot"],
                        price_return_pct=r["price_return_pct"],
                        predicted_direction=r["predicted_direction"],
                        directional_result=r["directional_result"],
                        baseline_quote_ts=eff_b_qts,
                        baseline_receipt_ts=eff_b_rts,
                        outcome_quote_ts=eff_o_qts,
                        outcome_receipt_ts=eff_o_rts,
                        price_source=eff_psrc,
                        outcome_status=existing_status_u,
                        return_tol=return_tol,
                        deadband=deadband,
                    )

                if not ok or existing_q:
                    final_reason = existing_q or reason or "invalid_outcome"
                    new_status = existing_status_u if existing_status_u.startswith("UNGRADABLE") else "QUARANTINED"
                    quarantined_count += 1
                    w_stat["excluded"] += 1
                    by_reason[final_reason] = by_reason.get(final_reason, 0) + 1
                    w_stat["reasons"][final_reason] = w_stat["reasons"].get(final_reason, 0) + 1
                    if not existing_q or existing_status_u == "VALID" or existing_status_raw == "legacy_unverified_endpoint" or cur_verified != 0:
                        if not existing_q or existing_status_u == "VALID" or existing_status_raw == "legacy_unverified_endpoint":
                            newly_quarantined_count += 1
                        updates.append((final_reason, new_status, 0, int(r["id"])))
                else:
                    ep_verified = has_verified_endpoint_provenance(
                        baseline_quote_ts=eff_b_qts,
                        outcome_quote_ts=eff_o_qts,
                        price_source=eff_psrc,
                    )
                    if ep_verified:
                        valid_count += 1
                        verified_valid_count += 1
                        w_stat["valid"] += 1
                        if existing_status_u != "VALID" or cur_verified != 1:
                            updates.append((None, "VALID", 1, int(r["id"])))
                    else:
                        legacy_unverified_count += 1
                        w_stat["legacy_unverified"] += 1
                        if existing_status_raw != "legacy_unverified_endpoint" or cur_verified != 0:
                            if existing_status_raw != "legacy_unverified_endpoint":
                                newly_legacy_marked_count += 1
                            updates.append((None, "legacy_unverified_endpoint", 0, int(r["id"])))

            if updates:
                conn.executemany(
                    "UPDATE retroactive_outcomes SET quarantine_reason = ?, outcome_status = ?, verified_endpoint = ? WHERE id = ?",
                    updates,
                )
                conn.commit()
                self._dirty_for_mirror = True

        report = {
            "checked_at": now_utc,
            "total_scanned": total_scanned,
            "valid_count": valid_count,
            "verified_valid_count": verified_valid_count,
            "legacy_unverified_count": legacy_unverified_count,
            "newly_legacy_marked_count": newly_legacy_marked_count,
            "quarantined_count": quarantined_count,
            "newly_quarantined_count": newly_quarantined_count,
            "rows_updated": len(updates),
            "by_reason": by_reason,
            "by_writer_version": by_writer,
        }

        # True 0-write no-op on Pass 2: skip rewriting sediment_meta if 0 rows changed and summary is identical
        prev_rep = self.db.get_meta("last_quarantine_report")
        def _rep_sig(d: Any) -> Any:
            if not isinstance(d, dict):
                return None
            return {
                "total_scanned": d.get("total_scanned"),
                "valid_count": d.get("valid_count"),
                "verified_valid_count": d.get("verified_valid_count"),
                "legacy_unverified_count": d.get("legacy_unverified_count"),
                "quarantined_count": d.get("quarantined_count"),
                "by_reason": d.get("by_reason"),
                "by_writer_version": d.get("by_writer_version"),
            }
        if updates or _rep_sig(prev_rep) != _rep_sig(report):
            self.db.set_meta("last_quarantine_report", report)
        if updates:
            self._maybe_sync_mirror()
        return report

    def _mirror_to_shared_db(self) -> None:
        """Backward-compatible wrapper that respects auto_sync_mirror batching."""
        self._dirty_for_mirror = True
        self._maybe_sync_mirror()

    def calibrate_source_weights(self, *, auto_quarantine: bool = True) -> List[SourceTrustProfile]:
        """
        Executes Bayesian Self-Training on all information sources using strictly
        causal, arithmetically verified (0.000051 precision), endpoint-provenance-verified
        (`verified_endpoint = 1`), non-quarantined outcomes.
        Legacy unverified outcomes are counted separately (`legacy_unverified_samples`)
        without entering verified trust weights.
        True 0-write no-op when the canonical valid-outcome digest is unchanged!
        """
        q_updates = 0
        if auto_quarantine:
            q_rep = self.quarantine_invalid_outcomes()
            q_updates = int(q_rep.get("rows_updated") or 0)

        with self.db._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                WITH canonical_outcomes AS (
                    SELECT
                        o.*,
                        ROW_NUMBER() OVER (
                            PARTITION BY o.item_id
                            ORDER BY CASE WHEN o.horizon_hours = 24 THEN 0 ELSE 1 END,
                                     o.horizon_hours DESC
                        ) AS rn
                    FROM retroactive_outcomes o
                    WHERE o.horizon_hours >= 0
                      AND (o.quarantine_reason IS NULL OR o.quarantine_reason = '')
                      AND COALESCE(o.outcome_status, 'VALID') = 'VALID'
                      AND COALESCE(o.verified_endpoint, 0) = 1
                      AND o.directional_result IN ('HIT', 'MISS', 'NOISE')
                )
                SELECT
                    s.item_id,
                    s.source_domain,
                    s.ticker,
                    s.published_at,
                    s.ingested_at,
                    s.baseline_spot,
                    s.predicted_direction,
                    s.sentiment_score,
                    s.baseline_quote_ts AS sediment_baseline_quote_ts,
                    s.baseline_receipt_ts AS sediment_baseline_receipt_ts,
                    s.price_source AS sediment_price_source,
                    o.horizon_hours,
                    o.evaluated_at,
                    o.realized_spot,
                    o.price_return_pct,
                    o.directional_result,
                    o.baseline_quote_ts,
                    o.baseline_receipt_ts,
                    o.outcome_quote_ts,
                    o.outcome_receipt_ts,
                    o.price_source,
                    o.outcome_status,
                    o.brier_score
                FROM feed_sediment s
                JOIN canonical_outcomes o ON s.item_id = o.item_id AND o.rn = 1
                WHERE s.predicted_direction IN ('BULLISH', 'BEARISH')
            """)
            raw_joined = cursor.fetchall()

            # Count untraceable legacy outcomes separately per source_domain (preserved for audit, excluded from verified trust)
            legacy_counts_by_domain: Dict[str, int] = {}
            for lr in conn.execute("""
                SELECT LOWER(TRIM(s.source_domain)) AS dom, COUNT(DISTINCT o.item_id) AS cnt
                FROM retroactive_outcomes o
                JOIN feed_sediment s ON s.item_id = o.item_id
                WHERE (o.quarantine_reason IS NULL OR o.quarantine_reason = '')
                  AND (LOWER(COALESCE(o.outcome_status, '')) = 'legacy_unverified_endpoint'
                       OR COALESCE(o.verified_endpoint, 0) = 0)
                  AND s.predicted_direction IN ('BULLISH', 'BEARISH')
                GROUP BY LOWER(TRIM(s.source_domain))
            """).fetchall():
                if lr["dom"]:
                    legacy_counts_by_domain[str(lr["dom"])] = int(lr["cnt"] or 0)

            known_sediment_domains = {
                str(r[0]).lower().strip()
                for r in conn.execute("SELECT DISTINCT source_domain FROM feed_sediment WHERE source_domain IS NOT NULL").fetchall()
                if r[0]
            }

        # Defense-in-depth invariant + endpoint provenance verification before aggregation
        agg_by_domain: Dict[str, Dict[str, Any]] = {}
        digest_rows: List[Tuple[Any, ...]] = []
        for r in raw_joined:
            eff_b_qts = r["baseline_quote_ts"] or r["sediment_baseline_quote_ts"]
            eff_b_rts = r["baseline_receipt_ts"] or r["sediment_baseline_receipt_ts"]
            eff_psrc = r["price_source"] or r["sediment_price_source"]
            ok_inv, _ = validate_outcome_invariants(
                ingested_at=r["ingested_at"],
                horizon_hours=r["horizon_hours"],
                evaluated_at=r["evaluated_at"],
                baseline_spot=r["baseline_spot"],
                realized_spot=r["realized_spot"],
                price_return_pct=r["price_return_pct"],
                predicted_direction=r["predicted_direction"],
                directional_result=r["directional_result"],
                baseline_quote_ts=eff_b_qts,
                baseline_receipt_ts=eff_b_rts,
                outcome_quote_ts=r["outcome_quote_ts"],
                outcome_receipt_ts=r["outcome_receipt_ts"],
                price_source=eff_psrc,
                outcome_status=r["outcome_status"],
                require_verified_endpoint=True,
            )
            if not ok_inv:
                continue
            dom = str(r["source_domain"] or "").lower().strip()
            if not dom:
                continue
            d_res = str(r["directional_result"]).upper()
            digest_rows.append((
                dom,
                str(r["item_id"]),
                int(r["horizon_hours"]),
                d_res,
                round(float(r["price_return_pct"]), 6),
                str(r["evaluated_at"] or ""),
                str(r["outcome_quote_ts"] or ""),
                str(r["outcome_receipt_ts"] or ""),
                str(eff_b_qts or ""),
                str(eff_psrc or ""),
            ))
            bucket = agg_by_domain.setdefault(
                dom,
                {"sample_count": 0, "episodes": set(), "hits": 0, "misses": 0, "neutrals": 0},
            )
            bucket["sample_count"] += 1
            ep_key = f"{str(r['ticker']).upper()}:{str(r['published_at'])[:10]}"
            bucket["episodes"].add(ep_key)
            if d_res == "HIT":
                bucket["hits"] += 1
            elif d_res == "MISS":
                bucket["misses"] += 1
            else:
                bucket["neutrals"] += 1

        digest_rows.sort()
        prior_only_domains = {
            dom.lower().strip(): prior_val
            for dom, prior_val in self.source_priors.items()
            if dom.lower().strip() != "unknown"
        }
        for dom_sed in known_sediment_domains:
            if dom_sed and dom_sed != "unknown" and dom_sed not in prior_only_domains:
                prior_only_domains[dom_sed] = self.source_priors.get(dom_sed, self.source_priors.get("unknown", 1.00))

        digest_payload = {
            "version": "sediment_cal_v2_verified_only",
            "verified_outcomes": digest_rows,
            "legacy_counts": sorted(legacy_counts_by_domain.items()),
            "domains": sorted((k, float(v)) for k, v in prior_only_domains.items()),
        }
        calibration_input_digest = hashlib.sha256(
            json.dumps(digest_payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).hexdigest()

        # True 0-write no-op idempotency on Pass 2: skip rewriting source_trust_registry if digest unchanged!
        prev_digest = self.db.get_meta("last_calibration_input_digest")
        existing_profiles = self.db.get_all_source_trusts() if prev_digest == calibration_input_digest else []
        if q_updates == 0 and prev_digest == calibration_input_digest and existing_profiles:
            self._last_calibration_noop = True
            self._last_calibration_input_digest = calibration_input_digest
            existing_profiles.sort(key=lambda p: (p.calibrated_weight, p.sample_count), reverse=True)
            return existing_profiles

        self._last_calibration_noop = False
        self._last_calibration_input_digest = calibration_input_digest
        now_utc = datetime.now(timezone.utc).isoformat()
        profiles: List[SourceTrustProfile] = []

        seen_domains = set()
        for domain, bkt in agg_by_domain.items():
            seen_domains.add(domain)
            n = int(bkt["sample_count"])
            distinct_episodes = max(1, len(bkt["episodes"]))
            hits = int(bkt["hits"])
            misses = int(bkt["misses"])
            neutrals = int(bkt["neutrals"])
            leg_n = int(legacy_counts_by_domain.get(domain, 0))

            decisive_total = hits + misses
            hit_rate = round(hits / decisive_total, 4) if decisive_total > 0 else 0.50
            hit_rate_shrunk = ((hits + 3.0) / (decisive_total + 6.0)) if decisive_total > 0 else 0.50
            fdr = round(misses / max(1, hits + misses), 4)

            # Prior weight from domain authority
            prior = self.source_priors.get(domain, self.source_priors.get("unknown", 1.00))

            # Effective sample size deduplicates syndicated repeats on the same (ticker, date) episode
            eff_samples = min(decisive_total, distinct_episodes * 2)
            credibility_factor = min(1.0, eff_samples / 18.0)
            empirical_weight = 2.0 * hit_rate_shrunk  # Hit rate 0.50 -> 1.00 (neutral), Beta(3,3)-shrunk

            # Penalty for frequent noise / neutral rate
            noise_ratio = neutrals / max(1, n)
            noise_penalty = max(0.0, (noise_ratio - 0.40) * 0.5)

            calibrated = (1.0 - credibility_factor) * prior + credibility_factor * (empirical_weight - noise_penalty)

            # Only authoritative (.gov/.mil or configured Tier-1 financial priors >= 1.10) can scale into HIGH_TRUST;
            # unverified consumer/gaming/syndicated domains cap at <= 1.25 while remaining fully penalizable down to 0.10.
            is_authoritative = domain.endswith((".gov", ".mil")) or (
                domain in self.source_priors and domain != "unknown" and prior >= 1.10
            )
            max_weight = 2.50 if (is_authoritative and distinct_episodes >= 8) else (
                max(1.60, prior) if is_authoritative else 1.25
            )
            final_weight = max(0.10, min(max_weight, round(calibrated, 3)))

            # Determine Confidence Tier
            if final_weight >= 1.60:
                tier = "HIGH_TRUST"
            elif final_weight >= 1.00:
                tier = "MODERATE"
            elif final_weight >= 0.60:
                tier = "NOISY"
            else:
                tier = "PENALIZED"

            # Approximation of Information Coefficient (IC)
            ic = round((hit_rate_shrunk - 0.50) * 2.0, 3)

            profile = SourceTrustProfile(
                source_domain=domain,
                sample_count=n,
                hits=hits,
                misses=misses,
                neutral_count=neutrals,
                hit_rate=hit_rate,
                information_coefficient=ic,
                false_discovery_rate=fdr,
                calibrated_weight=final_weight,
                confidence_tier=tier,
                last_calibrated_at=now_utc,
                verified_samples=n,
                legacy_unverified_samples=leg_n,
            )
            profiles.append(profile)

        for dom_norm, prior_val in prior_only_domains.items():
            if dom_norm not in seen_domains:
                tier = "HIGH_TRUST" if prior_val >= 1.60 else ("MODERATE" if prior_val >= 1.0 else "NOISY")
                leg_n = int(legacy_counts_by_domain.get(dom_norm, 0))
                default_prof = SourceTrustProfile(
                    source_domain=dom_norm,
                    sample_count=0,
                    hits=0,
                    misses=0,
                    neutral_count=0,
                    hit_rate=0.50,
                    information_coefficient=0.0,
                    false_discovery_rate=0.0,
                    calibrated_weight=prior_val,
                    confidence_tier=tier,
                    last_calibrated_at=now_utc,
                    verified_samples=0,
                    legacy_unverified_samples=leg_n,
                )
                profiles.append(default_prof)

        if profiles:
            with self.db._get_connection() as conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO source_trust_registry (
                        source_domain, sample_count, hits, misses, neutral_count,
                        hit_rate, information_coefficient, false_discovery_rate,
                        calibrated_weight, confidence_tier, last_calibrated_at,
                        verified_samples, legacy_unverified_samples
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            p.source_domain.lower(),
                            p.sample_count,
                            p.hits,
                            p.misses,
                            p.neutral_count,
                            p.hit_rate,
                            p.information_coefficient,
                            p.false_discovery_rate,
                            p.calibrated_weight,
                            p.confidence_tier,
                            p.last_calibrated_at,
                            p.verified_samples,
                            p.legacy_unverified_samples,
                        )
                        for p in profiles
                    ],
                )
                conn.execute(
                    "INSERT OR REPLACE INTO sediment_meta (key, value) VALUES ('last_calibration_input_digest', ?)",
                    (json.dumps(calibration_input_digest),),
                )
                conn.commit()
                self._dirty_for_mirror = True

        self._maybe_sync_mirror()

        profiles.sort(key=lambda p: (p.calibrated_weight, p.sample_count), reverse=True)
        logger.info(f"[SEDIMENT] Self-training calibrated {len(profiles)} source trust profiles.")
        return profiles

    def recalibrate_source_trust(self, *, auto_quarantine: bool = True) -> List[SourceTrustProfile]:
        """Canonical alias for calibrate_source_weights()."""
        return self.calibrate_source_weights(auto_quarantine=auto_quarantine)

    def compute_calibrated_bias(
        self,
        ticker: str,
        raw_items: List[Dict[str, Any]]
    ) -> Tuple[float, float, List[Dict[str, Any]]]:
        """
        Computes composite stochastic drift bias conditioned on calibrated source trust weights.
        Returns: (calibrated_drift_bias, aggregate_confidence, enriched_items)
        """
        if not raw_items:
            return 0.0, 0.50, []

        total_weighted_bias = 0.0
        total_weight = 0.0
        enriched: List[Dict[str, Any]] = []

        for item in raw_items:
            source = str(item.get("source", item.get("source_domain", "unknown")))
            domain = self.extract_source_domain(source)
            weight = self.get_calibrated_source_weight(domain)

            raw_bias = float(item.get("bias", item.get("sentiment_score", 0.0)))
            conf = float(item.get("confidence", 0.60))

            weighted_contrib = raw_bias * weight
            total_weighted_bias += weighted_contrib
            total_weight += weight

            enriched.append({
                "headline": item.get("headline", item.get("title", "")),
                "source_domain": domain,
                "trust_weight": round(weight, 3),
                "raw_bias": round(raw_bias, 3),
                "weighted_contribution": round(weighted_contrib, 3)
            })

        avg_bias = total_weighted_bias / max(1e-4, total_weight)
        # Clamped scale between -3.0 and +3.0
        final_bias = max(-3.0, min(3.0, round(avg_bias, 3)))
        overall_conf = min(0.95, round(0.40 + 0.10 * min(5, len(raw_items)), 3))

        return final_bias, overall_conf, enriched

    def format_trust_leaderboard(self, profiles: Optional[List[SourceTrustProfile]] = None) -> str:
        """Renders an ASCII terminal table of source trust weights and accuracy rankings."""
        profs = profiles if profiles is not None else self.db.get_all_source_trusts()
        if not profs:
            profs = self.calibrate_source_weights()

        headers = ["#", "Source Domain", "Trust Weight", "Tier", "Samples", "Hit Rate", "IC", "FDR", "Status"]
        rows = []
        for i, p in enumerate(profs[:15], 1):
            tier_str = p.confidence_tier
            hr_str = f"{p.hit_rate:.1%}" if p.sample_count > 0 else "N/A"
            ic_str = f"{p.information_coefficient:+.2f}" if p.sample_count > 0 else "0.00"
            fdr_str = f"{p.false_discovery_rate:.1%}" if p.sample_count > 0 else "N/A"
            status = "CALIBRATED" if p.sample_count >= 3 else "PRIOR_ONLY"

            rows.append([
                str(i),
                p.source_domain,
                f"{p.calibrated_weight:.2f}x",
                tier_str,
                str(p.sample_count),
                hr_str,
                ic_str,
                fdr_str,
                status
            ])

        col_widths = [len(h) for h in headers]
        for row in rows:
            for j, val in enumerate(row):
                col_widths[j] = max(col_widths[j], len(val))

        def make_row(cells, pad_left=False):
            parts = []
            for j, val in enumerate(cells):
                w = col_widths[j]
                parts.append(val.rjust(w) if pad_left and j not in (1, 3, 8) else val.ljust(w))
            return "| " + " | ".join(parts) + " |"

        sep = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
        title_bar = "+-" + "-" * (sum(col_widths) + 3 * (len(col_widths) - 1)) + "-+"
        title = f"| {'24/7 INFORMATION FEED SEDIMENT CALIBRATION LEADERBOARD':^{len(title_bar)-4}} |"

        lines = [
            title_bar,
            title,
            sep,
            make_row(headers),
            sep
        ]
        for r in rows:
            lines.append(make_row(r))
        lines.append(sep)

        # Summary telemetry
        stats = self.db.get_sediment_stats()
        lines.append(f"  Sediment Items Logged: {stats['total_sediment_items']} | Outcomes Evaluated: {stats['total_outcomes_evaluated']} | Tracked Sources: {stats['tracked_sources_count']}")
        return "\n".join(lines)

    def export_calibration_report(
        self,
        profiles: Optional[List[SourceTrustProfile]] = None,
        output_dir: Optional[str] = None
    ) -> str:
        """Exports JSON tear sheet of calibrated source trust profiles and database stats."""
        target_dir = output_dir or DEFAULT_REPORTS_DIR
        os.makedirs(target_dir, exist_ok=True)
        timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        target_path = os.path.join(target_dir, f"sediment_calibration_{timestamp_str}.json")

        profs = profiles if profiles is not None else self.calibrate_source_weights()
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "repository_stats": self.db.get_sediment_stats(),
            "total_sources_calibrated": len(profs),
            "sources": [p.to_dict() for p in profs]
        }

        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return target_path

    def poll_headlinefeed_sediment(
        self,
        tickers: Optional[List[str]] = None,
        max_tickers: int = 3,
        caller: str = "sediment_daemon"
    ) -> int:
        """
        Opportunistically polls HeadlineFeed API for target watchlist tickers,
        logging new sediment records into the ledger for calibration.
        Adheres strictly to the 1,000 queries/day quota budget.
        """
        try:
            from headlinefeed_client import HeadlineFeedClient
            client = HeadlineFeedClient()
            if not client.quota_mgr.can_query(count=1):
                logger.info("[SEDIMENT-HEADLINEFEED] Daily quota budget reached. Skipping live poll.")
                return 0

            target_list = tickers or ["SOFI", "HOOD", "PLTR", "F", "WBD"]
            logged_count = 0
            for sym in target_list[:max_tickers]:
                if not client.quota_mgr.can_query(count=1):
                    break
                items = client.search_ticker(sym, caller=caller)
                spot = 0.0
                if self.bridge is not None:
                    try:
                        q = self.bridge.get_quote(sym)
                        if q and q.get("last_price"):
                            spot = float(q["last_price"])
                    except Exception:
                        pass
                if spot <= 0.0:
                    try:
                        disc_db = os.path.join(os.path.dirname(CAMPAIGN_ROOT), "database", "discovery.db")
                        if os.path.exists(disc_db):
                            with closing(sqlite3.connect(f"file:{disc_db.replace(os.sep, '/')}?mode=ro", uri=True, timeout=30.0)) as dconn:
                                dconn.execute("PRAGMA busy_timeout=30000;")
                                b_row = dconn.execute(
                                    "SELECT close FROM bars WHERE symbol=? AND close > 0 ORDER BY as_of DESC LIMIT 1",
                                    (sym.upper(),),
                                ).fetchone()
                                if b_row and b_row[0] and float(b_row[0]) > 0:
                                    spot = float(b_row[0])
                    except Exception as e_bar:
                        logger.debug("[SEDIMENT] Fallback bar lookup failed for %s: %s", sym, e_bar)
                if spot <= 0.0 and getattr(client, "offline_mode", False):
                    spot = 10.0
                if spot <= 0.0:
                    continue

                for it in items:
                    self.record_feed_item(
                        ticker=sym,
                        source=it.source_domain,
                        headline=it.title,
                        sentiment_score=it.sentiment_score,
                        spot_price=spot,
                        published_at=it.published_at,
                        initial_confidence=min(1.0, 0.60 * (1.0 + it.timing_weight)),
                        metadata={
                            "url": it.url,
                            "timing_tier": it.timing_tier,
                            "timing_weight": it.timing_weight,
                            "source_slug": it.source_slug,
                            "matched_term": it.matched_term
                        }
                    )
                    logged_count += 1
            logger.info(f"[SEDIMENT-HEADLINEFEED] Logged {logged_count} timely intelligence records across {len(target_list[:max_tickers])} tickers.")
            return logged_count
        except Exception as e:
            logger.info("[SEDIMENT-HEADLINEFEED] Polling deferred: %s", e)
            return 0

    def run_worker_cycle(self, single_pass: bool = True, poll_headlinefeed: bool = True) -> Dict[str, Any]:
        """
        Executes an end-to-end sediment tracking and self-training cycle:
        1. Opportunistic HeadlineFeed ingestion within quota budget.
        2. Retroactive assessment of 1h, 4h, and 24h horizons (never reusing one overdue quote across horizons).
        3. Quarantine audit & recalibration of source trust profiles.
        4. Single batch mirror publish with monotonic generation_id.
        """
        logger.info("[SEDIMENT-WORKER] Launching automated feed sediment evaluation cycle.")
        with self.batch_mode():
            if poll_headlinefeed:
                self.poll_headlinefeed_sediment()

            outcomes_1h = self.retroactively_assess_outcomes(horizon_hours=1)
            outcomes_4h = self.retroactively_assess_outcomes(horizon_hours=4)
            outcomes_24h = self.retroactively_assess_outcomes(horizon_hours=24)

            total_evaluated = len(outcomes_1h) + len(outcomes_4h) + len(outcomes_24h)
            profiles = self.calibrate_source_weights()
        stats = self.db.get_sediment_stats()

        summary = {
            "cycle_timestamp": datetime.now(timezone.utc).isoformat(),
            "outcomes_evaluated_count": total_evaluated,
            "calibrated_sources_count": len(profiles),
            "mirror_generation_id": self.get_mirror_generation_id(),
            "stats": stats
        }
        logger.info(f"[SEDIMENT-WORKER] Completed cycle. Evaluated {total_evaluated} outcomes; calibrated {len(profiles)} sources.")
        return summary


def main() -> None:
    """CLI test and execution entrypoint for feed_sediment_calibrator."""
    import argparse
    parser = argparse.ArgumentParser(description="Feed Sediment Calibrator & Self-Training Engine")
    parser.add_argument("--sediment-calibrate", action="store_true", help="Execute full end-to-end retroactive truth evaluation and Bayesian recalibration cycle")
    args = parser.parse_args()

    calibrator = FeedSedimentCalibrator()

    if args.sediment_calibrate:
        summary = calibrator.run_worker_cycle(single_pass=True, poll_headlinefeed=True)
        print(f"[*] Completed Sediment Calibration Cycle: {summary['outcomes_evaluated_count']} outcomes evaluated across 1h/4h/24h horizons.")
        profiles = calibrator.calibrate_source_weights()
        print(calibrator.format_trust_leaderboard(profiles))
    else:
        profiles = calibrator.calibrate_source_weights()
        print(calibrator.format_trust_leaderboard(profiles))


if __name__ == "__main__":
    main()
