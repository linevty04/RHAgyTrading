#!/usr/bin/env python3
"""
Idempotent QC Review Database Reconciliation & Audit Script.

Performs and verifies all 5 Wave 2 database reconciliations across any workspace root
(`--root <path>`, supporting both disposable `tmp_path` test fixtures and `C:\\Projects\\Trading`):

1. Sediment Quarantine, Recalibration & Mirror Sync (X01 / H2 / H3)
2. Canonical Execution-Level Options FIFO & Explicit Unresolved Equity Basis (C06)
3. Options Calibration Audit (R8) & CI Forecasts Outcome Status Backfill (R5)
4. Model Registry Policy Manifest & Clean Halt/Accounting State (C01 / C02 / C08 / R1)
5. Discovery Additive Schema Verify & Full 6-DB Integrity + WAL Checkpoint Verification

Supports `--dry-run` (strictly read-only audit with zero mutations) and `--json`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Options_Trading_Campaign.feed_sediment_calibrator import (
    DIRECTIONAL_DEADBAND,
    FeedSedimentCalibrator,
    PRICE_RETURN_TOLERANCE,
    has_verified_endpoint_provenance,
    validate_outcome_invariants,
)
from trading_control.accounting import load_halt_reasons, summarize_halt_reasons
from trading_control.ci_foundation_engine import (
    CI_HORIZON_CONTRACT_VERSION,
    classify_legacy_ci_forecasts,
    ensure_ci_tables,
    get_ci_calibration_eligibility_summary,
    get_forecast_outcome_counts,
)
from trading_control.discovery_store import (
    DiscoveryStore,
    OHLC_CONSISTENCY_TOL,
    backfill_bar_ohlc_quality,
    validate_bar_ohlc,
)
from trading_control.ledger import Ledger
from trading_control.option_sim_tracker import (
    audit_anchor_clock_provenance,
    compute_abtp_profit_capture_calibration,
    ensure_option_sim_tables,
    fit_option_sim_calibrator,
    refresh_and_persist_sim_calibration,
)
from trading_control.service import reconcile_equity_fifo_pnl
from trading_control.types import compute_policy_manifest, parse_timestamp, utcnow


EMPTY_HOLDOUT_AUDIT_NOTE = "empty_holdout_audited_20261201"
DEFAULT_OPTION_STRATEGY_ID = "options_momentum_breakout"
DEFAULT_OPTION_MODEL_VERSION = "options_breakout_v1"

REQUIRED_DISCOVERY_BAR_COLS = frozenset({
    "first_seen_at",
    "revision",
    "bar_quality_ok",
    "quality_flags",
    "session_available_at",
})
REQUIRED_DISCOVERY_SOURCE_OUTCOME_COLS = frozenset({
    "direction",
    "direction_label",
    "raw_return",
    "signed_raw_return",
    "signed_return",
    "benchmark_return",
    "benchmark_available",
    "outcome_vintage",
    "entry_as_of",
    "exit_as_of",
    "entry_close",
    "exit_close",
    "entry_received_at",
    "exit_received_at",
    "payload",
})


def _connect_ro(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True, timeout=30.0)
    conn.execute("PRAGMA busy_timeout=30000")
    conn.row_factory = sqlite3.Row
    return conn


def _connect_rw(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.execute("PRAGMA busy_timeout=30000")
    conn.row_factory = sqlite3.Row
    return conn


def _to_decimal(val: Any, default: Decimal = Decimal("0")) -> Decimal:
    if val is None or val == "":
        return default
    try:
        d = Decimal(str(val).strip())
        return d if d.is_finite() else default
    except (InvalidOperation, ValueError, TypeError):
        return default


def _parse_utc_safe(ts_raw: Any) -> Optional[datetime]:
    if ts_raw is None:
        return None
    s = str(ts_raw).strip()
    if not s:
        return None
    try:
        return parse_timestamp(s).astimezone(timezone.utc)
    except Exception:
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            return None


def _load_config(root: Path) -> Dict[str, Any]:
    cfg_path = Path(root) / "trading_control" / "config.json"
    if not cfg_path.is_file():
        return {}
    return json.loads(cfg_path.read_text(encoding="utf-8-sig"))


def _get_table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}


# ---------------------------------------------------------------------------
# 1. Sediment Quarantine, Recalibration & Mirror Sync (X01 / H2 / H3)
# ---------------------------------------------------------------------------

def _audit_sediment_db_sql(db_path: Path, return_tol: float = PRICE_RETURN_TOLERANCE) -> Dict[str, Any]:
    """Runs independent read-only SQL & invariant checks against a sediment SQLite database."""
    with closing(_connect_ro(db_path)) as conn:
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        out_cols = _get_table_columns(conn, "retroactive_outcomes") if "retroactive_outcomes" in tables else set()
        sed_cols = _get_table_columns(conn, "feed_sediment") if "feed_sediment" in tables else set()
        has_q = "quarantine_reason" in out_cols
        has_st = "outcome_status" in out_cols
        has_ver = "verified_endpoint" in out_cols

        total_sediment = int(conn.execute("SELECT COUNT(*) FROM feed_sediment").fetchone()[0])
        total_outcomes = int(conn.execute("SELECT COUNT(*) FROM retroactive_outcomes").fetchone()[0])
        trust_count = int(conn.execute("SELECT COUNT(*) FROM source_trust_registry").fetchone()[0])

        # Non-quarantined active/legacy outcomes (excludes QUARANTINED and UNGRADABLE_OVERDUE)
        non_q_clause = "1=1"
        valid_only_clause = "1=1"
        if has_q and has_st:
            non_q_clause = (
                "(o.quarantine_reason IS NULL OR o.quarantine_reason = '') "
                "AND COALESCE(o.outcome_status, 'VALID') IN ('VALID', 'legacy_unverified_endpoint')"
            )
            valid_only_clause = (
                "(o.quarantine_reason IS NULL OR o.quarantine_reason = '') "
                "AND COALESCE(o.outcome_status, 'VALID') = 'VALID'"
            )
        elif has_q:
            non_q_clause = "(o.quarantine_reason IS NULL OR o.quarantine_reason = '')"
            valid_only_clause = non_q_clause

        valid_outcomes = int(
            conn.execute(
                f"SELECT COUNT(*) FROM retroactive_outcomes o WHERE {valid_only_clause}"
            ).fetchone()[0]
        )
        verified_valid_outcomes = (
            int(
                conn.execute(
                    f"SELECT COUNT(*) FROM retroactive_outcomes o WHERE {valid_only_clause} AND COALESCE(o.verified_endpoint, 0) = 1"
                ).fetchone()[0]
            )
            if has_ver
            else 0
        )
        legacy_unverified_outcomes = (
            int(
                conn.execute(
                    "SELECT COUNT(*) FROM retroactive_outcomes o "
                    "WHERE (o.quarantine_reason IS NULL OR o.quarantine_reason = '') "
                    "AND o.outcome_status = 'legacy_unverified_endpoint'"
                ).fetchone()[0]
            )
            if (has_q and has_st)
            else 0
        )
        overdue_outcomes = (
            int(
                conn.execute(
                    "SELECT COUNT(*) FROM retroactive_outcomes o WHERE o.outcome_status = 'UNGRADABLE_OVERDUE'"
                ).fetchone()[0]
            )
            if has_st
            else 0
        )
        quarantined_outcomes = (
            int(
                conn.execute(
                    "SELECT COUNT(*) FROM retroactive_outcomes o "
                    "WHERE (o.quarantine_reason IS NOT NULL AND o.quarantine_reason != '') "
                    "OR COALESCE(o.outcome_status, '') = 'QUARANTINED'"
                ).fetchone()[0]
            )
            if (has_q and has_st)
            else (total_outcomes - valid_outcomes)
        )

        # SQL-level checks across ALL non-quarantined outcomes (both VALID and legacy_unverified_endpoint)
        sql_temporal_before_ingested = int(
            conn.execute(
                f"""
                SELECT COUNT(*)
                FROM retroactive_outcomes o
                JOIN feed_sediment s ON s.item_id = o.item_id
                WHERE {non_q_clause}
                  AND julianday(o.evaluated_at) < julianday(s.ingested_at)
                """
            ).fetchone()[0]
        )
        sql_temporal_premature = int(
            conn.execute(
                f"""
                SELECT COUNT(*)
                FROM retroactive_outcomes o
                JOIN feed_sediment s ON s.item_id = o.item_id
                WHERE {non_q_clause}
                  AND julianday(o.evaluated_at) < (
                      julianday(s.ingested_at) + (CAST(o.horizon_hours AS REAL) / 24.0) - (0.5 / 86400.0)
                  )
                """
            ).fetchone()[0]
        )
        sql_arith_mismatch = int(
            conn.execute(
                f"""
                SELECT COUNT(*)
                FROM retroactive_outcomes o
                JOIN feed_sediment s ON s.item_id = o.item_id
                WHERE {non_q_clause}
                  AND (
                      s.baseline_spot IS NULL OR s.baseline_spot <= 0.0
                      OR o.realized_spot IS NULL OR o.realized_spot <= 0.0
                      OR ABS(o.price_return_pct - ((o.realized_spot / s.baseline_spot) - 1.0)) > ?
                  )
                """,
                (float(return_tol),),
            ).fetchone()[0]
        )

        has_oqts = "outcome_quote_ts" in out_cols
        has_orts = "outcome_receipt_ts" in out_cols
        post_grading_clauses = []
        if has_oqts:
            post_grading_clauses.append(
                "(o.outcome_quote_ts IS NOT NULL AND o.outcome_quote_ts != '' AND julianday(o.outcome_quote_ts) > julianday(o.evaluated_at))"
            )
        if has_orts:
            post_grading_clauses.append(
                "(o.outcome_receipt_ts IS NOT NULL AND o.outcome_receipt_ts != '' AND julianday(o.outcome_receipt_ts) > julianday(o.evaluated_at))"
            )
        sql_post_grading_quote = (
            int(
                conn.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM retroactive_outcomes o
                    WHERE {non_q_clause}
                      AND ({' OR '.join(post_grading_clauses)})
                    """
                ).fetchone()[0]
            )
            if post_grading_clauses
            else 0
        )

        # Canonical one-outcome-per-item CTE (verified endpoint outcomes used by FeedSedimentCalibrator)
        ver_filter = "AND COALESCE(o.verified_endpoint, 0) = 1" if has_ver else ""
        canon_row = conn.execute(
            f"""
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
                  AND {valid_only_clause}
                  {ver_filter}
                  AND o.directional_result IN ('HIT', 'MISS', 'NOISE')
            )
            SELECT
                COUNT(*) AS canonical_total,
                COALESCE(SUM(CASE WHEN julianday(o.evaluated_at) < julianday(s.ingested_at) THEN 1 ELSE 0 END), 0) AS canon_before_ingested,
                COALESCE(SUM(CASE WHEN julianday(o.evaluated_at) < (julianday(s.ingested_at) + (CAST(o.horizon_hours AS REAL) / 24.0) - (0.5 / 86400.0)) THEN 1 ELSE 0 END), 0) AS canon_premature,
                COALESCE(SUM(CASE WHEN s.baseline_spot IS NULL OR s.baseline_spot <= 0.0 OR o.realized_spot IS NULL OR o.realized_spot <= 0.0 OR ABS(o.price_return_pct - ((o.realized_spot / s.baseline_spot) - 1.0)) > ? THEN 1 ELSE 0 END), 0) AS canon_arith_mismatch
            FROM feed_sediment s
            JOIN canonical_outcomes o ON s.item_id = o.item_id AND o.rn = 1
            WHERE s.predicted_direction IN ('BULLISH', 'BEARISH')
            """,
            (float(return_tol),),
        ).fetchone()

        # Defense-in-depth Python invariant verification on ALL non-quarantined outcomes
        bq_col = "o.baseline_quote_ts" if "baseline_quote_ts" in out_cols else "NULL AS baseline_quote_ts"
        br_col = "o.baseline_receipt_ts" if "baseline_receipt_ts" in out_cols else "NULL AS baseline_receipt_ts"
        oq_col = "o.outcome_quote_ts" if has_oqts else "NULL AS outcome_quote_ts"
        or_col = "o.outcome_receipt_ts" if has_orts else "NULL AS outcome_receipt_ts"
        ps_col = "o.price_source" if "price_source" in out_cols else "NULL AS price_source"
        sbq_col = "s.baseline_quote_ts AS sed_baseline_quote_ts" if "baseline_quote_ts" in sed_cols else "NULL AS sed_baseline_quote_ts"
        sbr_col = "s.baseline_receipt_ts AS sed_baseline_receipt_ts" if "baseline_receipt_ts" in sed_cols else "NULL AS sed_baseline_receipt_ts"
        sps_col = "s.price_source AS sed_price_source" if "price_source" in sed_cols else "NULL AS sed_price_source"
        st_col = "o.outcome_status" if has_st else "'VALID' AS outcome_status"
        py_invalid = 0
        py_reasons: Dict[str, int] = {}
        untagged_legacy_valid = 0
        for r in conn.execute(
            f"""
            SELECT o.horizon_hours, o.evaluated_at, o.realized_spot, o.price_return_pct,
                   o.directional_result, {bq_col}, {br_col}, {oq_col}, {or_col}, {ps_col}, {st_col},
                   s.ingested_at, s.baseline_spot, s.predicted_direction,
                   {sbq_col}, {sbr_col}, {sps_col}
            FROM retroactive_outcomes o
            LEFT JOIN feed_sediment s ON s.item_id = o.item_id
            WHERE {non_q_clause}
            """
        ).fetchall():
            eff_b_qts = r["baseline_quote_ts"] or r["sed_baseline_quote_ts"]
            eff_b_rts = r["baseline_receipt_ts"] or r["sed_baseline_receipt_ts"]
            eff_psrc = r["price_source"] or r["sed_price_source"]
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
                    outcome_quote_ts=r["outcome_quote_ts"],
                    outcome_receipt_ts=r["outcome_receipt_ts"],
                    price_source=eff_psrc,
                    outcome_status=r["outcome_status"],
                    return_tol=return_tol,
                    deadband=DIRECTIONAL_DEADBAND,
                )
            if not ok:
                py_invalid += 1
                k = str(reason or "invalid")
                py_reasons[k] = py_reasons.get(k, 0) + 1
            elif str(r["outcome_status"] or "VALID").strip().upper() == "VALID":
                if not has_verified_endpoint_provenance(
                    baseline_quote_ts=eff_b_qts,
                    outcome_quote_ts=r["outcome_quote_ts"],
                    price_source=eff_psrc,
                ):
                    untagged_legacy_valid += 1

        mirror_gen_id = 0
        if "sediment_meta" in tables:
            mrow = conn.execute(
                "SELECT value FROM sediment_meta WHERE key = 'mirror_generation_id'"
            ).fetchone()
            if mrow is not None:
                try:
                    mirror_gen_id = int(json.loads(mrow["value"]))
                except Exception:
                    try:
                        mirror_gen_id = int(mrow["value"])
                    except Exception:
                        mirror_gen_id = 0

        last_calibrated_at: Optional[str] = None
        if "source_trust_registry" in tables:
            str_cols = _get_table_columns(conn, "source_trust_registry")
            if "last_calibrated_at" in str_cols:
                lrow = conn.execute("SELECT MAX(last_calibrated_at) FROM source_trust_registry").fetchone()
                if lrow and lrow[0]:
                    last_calibrated_at = str(lrow[0])

        return {
            "path": str(db_path),
            "total_sediment_items": total_sediment,
            "total_outcomes": total_outcomes,
            "valid_outcomes": valid_outcomes,
            "verified_valid_outcomes": verified_valid_outcomes,
            "legacy_unverified_outcomes": legacy_unverified_outcomes,
            "overdue_outcomes": overdue_outcomes,
            "quarantined_outcomes": quarantined_outcomes,
            "source_trust_count": trust_count,
            "mirror_generation_id": mirror_gen_id,
            "last_calibrated_at": last_calibrated_at,
            "non_quarantined_temporal_before_ingested": sql_temporal_before_ingested,
            "non_quarantined_temporal_premature": sql_temporal_premature,
            "non_quarantined_arithmetic_mismatch": sql_arith_mismatch,
            "non_quarantined_post_grading_quote": sql_post_grading_quote,
            "untagged_legacy_valid_outcomes": untagged_legacy_valid,
            "canonical_non_quarantined_total": int(canon_row["canonical_total"] or 0),
            "canonical_temporal_before_ingested": int(canon_row["canon_before_ingested"] or 0),
            "canonical_temporal_premature": int(canon_row["canon_premature"] or 0),
            "canonical_arithmetic_mismatch": int(canon_row["canon_arith_mismatch"] or 0),
            "python_invariant_violations": py_invalid,
            "python_violation_reasons": py_reasons,
        }


def reconcile_sediment(root: Path, *, dry_run: bool = False) -> Dict[str, Any]:
    """Step 1: Quarantine invalid outcomes (0.000051 tol + post-grading quote check), separate legacy unverified,
    recalibrate verified source trust, sync mirror with force=False for true 0-write Pass-2 no-op, verify both DBs."""
    root_p = Path(root)
    primary = root_p / "Options_Trading_Campaign" / "data_cache" / "sediment" / "sediment_ledger.db"
    mirror = root_p / "database" / "sediment_ledger.db"

    if not primary.is_file():
        return {"skipped": True, "reason": "primary_sediment_db_missing", "primary_path": str(primary)}

    before_primary = _audit_sediment_db_sql(primary)
    before_mirror = _audit_sediment_db_sql(mirror) if mirror.is_file() else None

    if dry_run:
        return {
            "dry_run": True,
            "before_primary": before_primary,
            "before_mirror": before_mirror,
            "would_quarantine_count": before_primary["python_invariant_violations"],
            "would_mark_legacy_unverified_count": before_primary["untagged_legacy_valid_outcomes"],
            "mirror_generation_id": before_primary["mirror_generation_id"],
            "last_calibrated_at": before_primary["last_calibrated_at"],
        }

    mirror.parent.mkdir(parents=True, exist_ok=True)
    cal = FeedSedimentCalibrator(
        db_path=str(primary),
        auto_sync_mirror=False,
        mirror_path=str(mirror),
    )
    quarantine_report = cal.quarantine_invalid_outcomes()
    profiles = cal.recalibrate_source_trust(auto_quarantine=False)
    registry_rewritten = not bool(getattr(cal, "_last_calibration_noop", False))

    # Sync mirror ONLY when primary was dirtied OR mirror is missing/out-of-parity (TRUE 0-write Pass-2 no-op!)
    mirror_out_of_parity = (
        not mirror.is_file()
        or before_mirror is None
        or before_mirror["mirror_generation_id"] != cal.get_mirror_generation_id()
        or before_mirror["total_outcomes"] != before_primary["total_outcomes"]
        or before_mirror["valid_outcomes"] != before_primary["valid_outcomes"]
        or before_mirror["verified_valid_outcomes"] != before_primary["verified_valid_outcomes"]
        or before_mirror["legacy_unverified_outcomes"] != before_primary["legacy_unverified_outcomes"]
        or before_mirror["quarantined_outcomes"] != before_primary["quarantined_outcomes"]
        or before_mirror["source_trust_count"] != before_primary["source_trust_count"]
    )
    if mirror_out_of_parity:
        cal._dirty_for_mirror = True

    sync_result = cal.sync_mirror(force=False)
    if not sync_result.get("synced") and sync_result.get("reason") != "clean":
        raise RuntimeError(f"Sediment mirror sync failed: {sync_result}")

    after_primary = _audit_sediment_db_sql(primary)
    after_mirror = _audit_sediment_db_sql(mirror)

    # Strict post-reconciliation assertions on BOTH primary and mirror
    for label, stats in (("primary", after_primary), ("mirror", after_mirror)):
        if stats["total_outcomes"] != before_primary["total_outcomes"]:
            raise RuntimeError(
                f"Sediment {label} outcome row count changed ({before_primary['total_outcomes']} -> {stats['total_outcomes']})"
            )
        if stats["non_quarantined_temporal_before_ingested"] != 0:
            raise RuntimeError(
                f"Sediment {label} still has {stats['non_quarantined_temporal_before_ingested']} non-quarantined evaluated_at < ingested_at rows"
            )
        if stats["non_quarantined_temporal_premature"] != 0:
            raise RuntimeError(
                f"Sediment {label} still has {stats['non_quarantined_temporal_premature']} non-quarantined premature-maturity rows"
            )
        if stats["non_quarantined_arithmetic_mismatch"] != 0:
            raise RuntimeError(
                f"Sediment {label} still has {stats['non_quarantined_arithmetic_mismatch']} non-quarantined arithmetic mismatch rows (tol={PRICE_RETURN_TOLERANCE})"
            )
        if stats["non_quarantined_post_grading_quote"] != 0:
            raise RuntimeError(
                f"Sediment {label} still has {stats['non_quarantined_post_grading_quote']} post-grading quote timestamp violations"
            )
        if stats["untagged_legacy_valid_outcomes"] != 0:
            raise RuntimeError(
                f"Sediment {label} still has {stats['untagged_legacy_valid_outcomes']} untraceable legacy outcomes marked VALID"
            )
        if stats["canonical_temporal_before_ingested"] != 0:
            raise RuntimeError(
                f"Sediment {label} still has {stats['canonical_temporal_before_ingested']} canonical evaluated_at < ingested_at rows"
            )
        if stats["canonical_arithmetic_mismatch"] != 0:
            raise RuntimeError(
                f"Sediment {label} still has {stats['canonical_arithmetic_mismatch']} canonical arithmetic mismatch rows"
            )
        if stats["python_invariant_violations"] != 0:
            raise RuntimeError(
                f"Sediment {label} still has {stats['python_invariant_violations']} invariant violations: {stats['python_violation_reasons']}"
            )

    if after_primary["mirror_generation_id"] != after_mirror["mirror_generation_id"]:
        raise RuntimeError(
            f"Sediment mirror_generation_id mismatch: primary={after_primary['mirror_generation_id']} vs mirror={after_mirror['mirror_generation_id']}"
        )
    for key in (
        "total_sediment_items",
        "total_outcomes",
        "valid_outcomes",
        "verified_valid_outcomes",
        "legacy_unverified_outcomes",
        "quarantined_outcomes",
        "source_trust_count",
    ):
        if after_primary[key] != after_mirror[key]:
            raise RuntimeError(
                f"Sediment mirror parity mismatch on {key}: primary={after_primary[key]} vs mirror={after_mirror[key]}"
            )

    return {
        "dry_run": False,
        "before_primary": before_primary,
        "before_mirror": before_mirror,
        "quarantine_report": quarantine_report,
        "newly_quarantined_count": int(quarantine_report.get("newly_quarantined_count", 0)),
        "legacy_unverified_marked_count": int(quarantine_report.get("newly_legacy_marked_count", 0)),
        "registry_rewritten": bool(registry_rewritten),
        "mirror_synced": bool(sync_result.get("synced", False)),
        "mirror_generation_id": int(after_primary["mirror_generation_id"]),
        "last_calibrated_at": after_primary["last_calibrated_at"],
        "calibrated_sources_count": len(profiles),
        "sync_result": sync_result,
        "after_primary": after_primary,
        "after_mirror": after_mirror,
    }


# ---------------------------------------------------------------------------
# 2. Canonical Execution-Level Options & Equity FIFO Reconciliation (C06)
# ---------------------------------------------------------------------------

def compute_canonical_options_fifo(broker_order_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes exact Decimal execution-level FIFO P&L across all option broker_orders."""
    execs_by_id: Dict[str, Dict[str, Any]] = {}
    order_inline_fees = Decimal("0")

    for row in broker_order_rows:
        oid = str(row.get("broker_id") or "")
        payload_raw = row.get("payload")
        p = json.loads(payload_raw) if isinstance(payload_raw, str) else dict(payload_raw or {})
        mult = _to_decimal(p.get("trade_value_multiplier"), Decimal("100"))
        if mult <= 0:
            mult = Decimal("100")
        state = str(p.get("state") or "").strip().lower()
        symbol = str(p.get("chain_symbol") or p.get("symbol") or "").strip().upper()

        for fk in ("fees", "regulatory_fees", "clearing_fees"):
            fv = _to_decimal(p.get(fk), Decimal("0"))
            if fv > 0:
                order_inline_fees += fv

        for leg_idx, leg in enumerate(p.get("legs") or []):
            if not isinstance(leg, dict):
                continue
            opt_id = str(leg.get("option_id") or "").strip()
            if not opt_id:
                exp_d = str(leg.get("expiration_date") or "").strip()[:10]
                strike_s = str(_to_decimal(leg.get("strike_price"), Decimal("0")))
                opt_t = str(leg.get("option_type") or "").strip().lower()
                opt_id = f"composite:{symbol}:{exp_d}:{strike_s}:{opt_t}"
            side = str(leg.get("side") or "").strip().lower()
            effect = str(leg.get("position_effect") or "").strip().lower()
            if side not in ("buy", "sell") or effect not in ("open", "close"):
                continue

            for ex_idx, ex in enumerate(leg.get("executions") or []):
                if not isinstance(ex, dict):
                    continue
                qty = _to_decimal(ex.get("quantity"), Decimal("0"))
                if qty <= 0:
                    continue
                px = _to_decimal(ex.get("price"), Decimal("0"))
                ts_raw = ex.get("timestamp") or p.get("updated_at") or p.get("created_at")
                dt_utc = _parse_utc_safe(ts_raw)
                if dt_utc is None:
                    raise ValueError(f"Option execution missing parseable timestamp on order {oid}")
                eid = str(ex.get("id") or "").strip()
                if not eid:
                    eid = f"anon:{oid}:{leg_idx}:{ex_idx}:{dt_utc.isoformat()}:{qty}:{px}"
                if eid not in execs_by_id:
                    execs_by_id[eid] = {
                        "exec_id": eid,
                        "order_id": oid,
                        "order_state": state,
                        "symbol": symbol,
                        "option_id": opt_id,
                        "side": side,
                        "effect": effect,
                        "qty": qty,
                        "price": px,
                        "mult": mult,
                        "ts_utc": dt_utc,
                        "ts_raw": str(ts_raw),
                    }

    sorted_execs = sorted(execs_by_id.values(), key=lambda e: (e["ts_utc"], e["exec_id"]))

    lots: Dict[Tuple[str, str], deque[Dict[str, Any]]] = defaultdict(deque)
    close_order_pnl: Dict[str, Decimal] = defaultdict(Decimal)
    close_order_symbols: Dict[str, str] = {}
    unmatched_close_qty = Decimal("0")
    unmatched_closes: List[Dict[str, Any]] = []

    for ex in sorted_execs:
        oid_opt = ex["option_id"]
        if ex["effect"] == "open":
            lots[(oid_opt, ex["side"])].append({
                "qty": ex["qty"],
                "price": ex["price"],
                "mult": ex["mult"],
                "order_id": ex["order_id"],
                "exec_id": ex["exec_id"],
                "ts_utc": ex["ts_utc"],
            })
        elif ex["effect"] == "close":
            close_order_symbols[ex["order_id"]] = ex["symbol"]
            opp_side = "buy" if ex["side"] == "sell" else "sell"
            q = lots[(oid_opt, opp_side)]
            rem = ex["qty"]
            while rem > 0 and q:
                lot = q[0]
                if lot["ts_utc"] > ex["ts_utc"]:
                    break
                take = min(rem, lot["qty"])
                if opp_side == "buy":
                    pnl = (ex["price"] - lot["price"]) * take * ex["mult"]
                else:
                    pnl = (lot["price"] - ex["price"]) * take * ex["mult"]
                close_order_pnl[ex["order_id"]] += pnl
                lot["qty"] -= take
                rem -= take
                if lot["qty"] == 0:
                    q.popleft()
            if rem > 0:
                unmatched_close_qty += rem
                unmatched_closes.append({
                    "order_id": ex["order_id"],
                    "exec_id": ex["exec_id"],
                    "symbol": ex["symbol"],
                    "option_id": oid_opt,
                    "side": ex["side"],
                    "unmatched_qty": float(rem),
                    "ts": ex["ts_raw"],
                })

    total_pnl = sum(close_order_pnl.values(), Decimal("0"))
    open_rem_qty = sum((lot["qty"] for dq in lots.values() for lot in dq), Decimal("0"))

    return {
        "total_option_orders": len(broker_order_rows),
        "distinct_executions": len(sorted_execs),
        "close_order_count": len(close_order_pnl),
        "options_realized_pnl_decimal": total_pnl,
        "options_realized_pnl": float(total_pnl.quantize(Decimal("0.0001"))),
        "unresolved_option_contracts": (
            int(unmatched_close_qty)
            if unmatched_close_qty == unmatched_close_qty.to_integral_value()
            else float(unmatched_close_qty)
        ),
        "unmatched_closes": unmatched_closes,
        "open_remaining_option_contracts": (
            int(open_rem_qty)
            if open_rem_qty == open_rem_qty.to_integral_value()
            else float(open_rem_qty)
        ),
        "per_close_order_pnl": dict(close_order_pnl),
        "close_order_symbols": close_order_symbols,
        "order_inline_fees_usd": float(order_inline_fees.quantize(Decimal("0.0001"))),
    }


def compute_canonical_equity_fifo(
    broker_order_rows: Sequence[Dict[str, Any]],
    transferred_baselines: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Delegates to the SINGLE canonical `reconcile_equity_fifo_pnl` in `trading_control.service` (C06)."""
    res = reconcile_equity_fifo_pnl(broker_order_rows, transferred_baselines=transferred_baselines)
    return {k: v for k, v in res.items() if k not in ("by_sell_order", "open_lots_by_symbol")}


def _strip_volatile_ts(doc: Any, ignore_keys: Tuple[str, ...]) -> Any:
    if not isinstance(doc, dict):
        return doc
    return {k: v for k, v in doc.items() if k not in ignore_keys}


def reconcile_fifo_pnl(root: Path, *, dry_run: bool = False) -> Dict[str, Any]:
    """Step 2: Canonical execution-level options FIFO repair + unified canonical equity FIFO & explicit unresolved basis."""
    root_p = Path(root)
    control_db = root_p / "database" / "control.db"
    mem_db = root_p / "database" / "trading_memory.db"
    if not control_db.is_file():
        return {"skipped": True, "reason": "control_db_missing", "control_db": str(control_db)}

    with closing(_connect_ro(control_db)) as cconn:
        opt_rows = [
            dict(r)
            for r in cconn.execute(
                "SELECT broker_id, ref_id, payload, updated_at FROM broker_orders WHERE asset = 'option'"
            ).fetchall()
        ]
        eq_rows = [
            dict(r)
            for r in cconn.execute(
                "SELECT broker_id, ref_id, payload, updated_at FROM broker_orders WHERE asset = 'equity'"
            ).fetchall()
        ]
        # Recorded option regulatory / execution fees from control.db:costs
        costs_tbl = cconn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='costs'"
        ).fetchone()
        recorded_opt_fees = 0.0
        if costs_tbl:
            r_fee = cconn.execute(
                "SELECT COALESCE(SUM(usd), 0.0) FROM costs "
                "WHERE category = 'option_regulatory_fee' OR category LIKE 'option%fee%' OR category LIKE 'option%comm%'"
            ).fetchone()
            recorded_opt_fees = round(float((r_fee or [0.0])[0] or 0.0), 4)

        existing_pnl_rec_row = cconn.execute(
            "SELECT value FROM state WHERE key = 'pnl_reconciliation'"
        ).fetchone()
        existing_pnl_rec = json.loads(existing_pnl_rec_row["value"]) if existing_pnl_rec_row else {}
        if not isinstance(existing_pnl_rec, dict):
            existing_pnl_rec = {}

        existing_audit_row = cconn.execute(
            "SELECT value FROM state WHERE key = 'fifo_reconciliation_audit'"
        ).fetchone()
        existing_audit = json.loads(existing_audit_row["value"]) if existing_audit_row else None

    has_options_trades = False
    db_trades: Dict[str, Dict[str, Any]] = {}
    transferred_baselines: Dict[str, float] = {}
    legacy_order_level_equity_pnl: Optional[float] = None
    if mem_db.is_file():
        with closing(_connect_ro(mem_db)) as mconn:
            mtables = {
                str(r[0])
                for r in mconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "options_trades" in mtables:
                has_options_trades = True
                db_trades = {
                    str(r["order_id"]): dict(r)
                    for r in mconn.execute("SELECT * FROM options_trades").fetchall()
                }
            if "transferred_cost_baselines" in mtables:
                tcb_cols = _get_table_columns(mconn, "transferred_cost_baselines")
                if "symbol" in tcb_cols and "avg_cost" in tcb_cols:
                    for tcb_sym, tcb_ac in mconn.execute("SELECT symbol, avg_cost FROM transferred_cost_baselines").fetchall():
                        if tcb_sym and tcb_ac is not None and float(tcb_ac) > 0:
                            transferred_baselines[str(tcb_sym)] = float(tcb_ac)
            if "trades" in mtables:
                tr_cols = _get_table_columns(mconn, "trades")
                if "realized_pnl" in tr_cols:
                    lrow = mconn.execute(
                        "SELECT COALESCE(SUM(realized_pnl), 0.0), COUNT(*) FROM trades WHERE realized_pnl IS NOT NULL"
                    ).fetchone()
                    if lrow and int(lrow[1] or 0) > 0:
                        legacy_order_level_equity_pnl = round(float(lrow[0] or 0.0), 2)

    opt_fifo = compute_canonical_options_fifo(opt_rows)
    eq_fifo = compute_canonical_equity_fifo(eq_rows, transferred_baselines=transferred_baselines)
    if recorded_opt_fees <= 0.0 and opt_fifo["order_inline_fees_usd"] > 0.0:
        recorded_opt_fees = round(float(opt_fifo["order_inline_fees_usd"]), 4)

    prior_db_sum_dec = sum(
        (_to_decimal(r.get("realized_pnl"), Decimal("0")) for r in db_trades.values() if r.get("realized_pnl") is not None),
        Decimal("0"),
    )
    prior_db_sum = float(prior_db_sum_dec.quantize(Decimal("0.0001")))

    discrepancies: List[Dict[str, Any]] = []
    missing_in_options_trades: List[str] = []
    for oid, fifo_val in sorted(opt_fifo["per_close_order_pnl"].items()):
        tr = db_trades.get(oid)
        if tr is None:
            if has_options_trades:
                missing_in_options_trades.append(oid)
            continue
        db_val = _to_decimal(tr.get("realized_pnl"), Decimal("0")) if tr.get("realized_pnl") is not None else None
        if db_val is None or abs(fifo_val - db_val) > Decimal("0.0001"):
            delta = fifo_val - (db_val if db_val is not None else Decimal("0"))
            discrepancies.append({
                "order_id": oid,
                "symbol": str(tr.get("symbol") or opt_fifo["close_order_symbols"].get(oid) or ""),
                "status": str(tr.get("status") or ""),
                "prior_realized_pnl": float(db_val) if db_val is not None else None,
                "canonical_fifo_realized_pnl": float(fifo_val.quantize(Decimal("0.0001"))),
                "delta": float(delta.quantize(Decimal("0.0001"))),
            })

    now_iso = utcnow()
    canonical_opt_pnl = round(float(opt_fifo["options_realized_pnl"]), 4)
    # C06: Always publish canonical execution-level equity FIFO under fifo_equity_realized_pnl (NEVER stale order-level!)
    eff_eq_pnl = float(eq_fifo["equity_execution_fifo_matched_pnl"])
    combined_db_rpnl = round(eff_eq_pnl + canonical_opt_pnl, 2)
    net_after_fees = round(combined_db_rpnl - recorded_opt_fees, 2)

    updated_pnl_rec = {
        **existing_pnl_rec,
        "updated_at": now_iso,
        "reconciled_at": now_iso,
        "fifo_method": "execution_level_option_id_fifo",
        "equity_accounting_method": eq_fifo["equity_accounting_method"],
        "options_realized_pnl": round(canonical_opt_pnl, 2),
        "fifo_option_gross_realized_pnl": round(canonical_opt_pnl, 2),
        "recorded_option_fees_usd": round(recorded_opt_fees, 4),
        "options_net_after_fees_pnl": round(canonical_opt_pnl - recorded_opt_fees, 2),
        "option_orders_audited": opt_fifo["total_option_orders"],
        "option_executions_audited": opt_fifo["distinct_executions"],
        "distinct_option_executions": opt_fifo["distinct_executions"],
        "option_close_orders_matched": opt_fifo["close_order_count"],
        "unresolved_option_contracts": opt_fifo["unresolved_option_contracts"],
        "open_remaining_option_contracts": opt_fifo["open_remaining_option_contracts"],
        "fifo_equity_realized_pnl": round(eff_eq_pnl, 2),
        "equity_execution_fifo_matched_pnl": eq_fifo["equity_execution_fifo_matched_pnl"],
        "equity_matched_fifo_realized_pnl": eq_fifo["equity_execution_fifo_matched_pnl"],
        "equity_unresolved_opening_shares": eq_fifo["equity_unresolved_opening_shares"],
        "equity_unresolved_sells": eq_fifo["equity_unresolved_sells"],
        "equity_unresolved_sell_executions": eq_fifo["equity_unresolved_sell_executions"],
        "equity_unresolved_sell_orders": eq_fifo["equity_unresolved_sell_orders"],
        "equity_unresolved_instruments": eq_fifo["equity_unresolved_instruments"],
        "equity_basis_complete": eq_fifo["equity_basis_complete"],
        "equity_transferred_baseline_count": eq_fifo["equity_transferred_baseline_count"],
        "total_equity_orders": eq_fifo["total_equity_orders"],
        "distinct_equity_executions": eq_fifo["distinct_equity_executions"],
        "combined_db_realized_pnl": combined_db_rpnl,
        "net_after_fees_db_realized_pnl": net_after_fees,
        "healed_rows_last_pass": len(discrepancies),
    }
    if legacy_order_level_equity_pnl is not None:
        updated_pnl_rec["legacy_order_level_equity_pnl"] = legacy_order_level_equity_pnl
        updated_pnl_rec["equity_method_bridge_usd"] = round(eff_eq_pnl - legacy_order_level_equity_pnl, 2)

    if discrepancies:
        audit_payload = {
            "reconciled_at": now_iso,
            "last_verified_at": now_iso,
            "fifo_method": "execution_level_option_id_fifo",
            "total_option_orders": opt_fifo["total_option_orders"],
            "distinct_option_executions": opt_fifo["distinct_executions"],
            "close_orders_matched": opt_fifo["close_order_count"],
            "unresolved_option_contracts": opt_fifo["unresolved_option_contracts"],
            "prior_options_realized_pnl_total": prior_db_sum,
            "canonical_options_realized_pnl_total": canonical_opt_pnl,
            "total_adjustment_usd": round(canonical_opt_pnl - prior_db_sum, 4),
            "adjustments_count": len(discrepancies),
            "last_run_adjustments_count": len(discrepancies),
            "adjustments": discrepancies,
        }
    elif isinstance(existing_audit, dict) and existing_audit.get("adjustments"):
        audit_payload = dict(existing_audit)
        audit_payload["last_verified_at"] = now_iso
        audit_payload["last_run_adjustments_count"] = 0
        audit_payload["canonical_options_realized_pnl_total"] = canonical_opt_pnl
        audit_payload["unresolved_option_contracts"] = opt_fifo["unresolved_option_contracts"]
    else:
        audit_payload = {
            "reconciled_at": now_iso,
            "last_verified_at": now_iso,
            "fifo_method": "execution_level_option_id_fifo",
            "total_option_orders": opt_fifo["total_option_orders"],
            "distinct_option_executions": opt_fifo["distinct_executions"],
            "close_orders_matched": opt_fifo["close_order_count"],
            "unresolved_option_contracts": opt_fifo["unresolved_option_contracts"],
            "prior_options_realized_pnl_total": prior_db_sum,
            "canonical_options_realized_pnl_total": canonical_opt_pnl,
            "total_adjustment_usd": 0.0,
            "adjustments_count": 0,
            "last_run_adjustments_count": 0,
            "adjustments": [],
        }

    if dry_run:
        return {
            "dry_run": True,
            "options_fifo": {k: v for k, v in opt_fifo.items() if k not in ("per_close_order_pnl", "options_realized_pnl_decimal", "close_order_symbols")},
            "equity_fifo": eq_fifo,
            "recorded_option_fees_usd": recorded_opt_fees,
            "prior_options_trades_sum": prior_db_sum,
            "discrepancies_found": discrepancies,
            "missing_in_options_trades": missing_in_options_trades,
        }

    # Apply repairs transactionally (TRUE 0-write Pass-2 no-op when substantive state is unchanged)
    rows_updated = 0
    if has_options_trades and discrepancies:
        with closing(_connect_rw(mem_db)) as mconn:
            with mconn:
                for d in discrepancies:
                    cur = mconn.execute(
                        "UPDATE options_trades SET realized_pnl = ? WHERE order_id = ?",
                        (float(d["canonical_fifo_realized_pnl"]), d["order_id"]),
                    )
                    rows_updated += int(cur.rowcount or 0)

    pnl_needs_write = (
        not existing_pnl_rec
        or _strip_volatile_ts(existing_pnl_rec, ("updated_at", "reconciled_at"))
        != _strip_volatile_ts(updated_pnl_rec, ("updated_at", "reconciled_at"))
    )
    audit_needs_write = (
        not isinstance(existing_audit, dict)
        or _strip_volatile_ts(existing_audit, ("reconciled_at", "last_verified_at"))
        != _strip_volatile_ts(audit_payload, ("reconciled_at", "last_verified_at"))
    )
    if pnl_needs_write or audit_needs_write:
        ledger = Ledger(control_db)
        if audit_needs_write:
            ledger.set("fifo_reconciliation_audit", audit_payload)
        if pnl_needs_write:
            ledger.set("pnl_reconciliation", updated_pnl_rec)

    # Post-update verification on trading_memory.db:options_trades
    after_db_sum = prior_db_sum
    if has_options_trades:
        with closing(_connect_ro(mem_db)) as mconn:
            s_row = mconn.execute("SELECT COALESCE(SUM(realized_pnl), 0.0) FROM options_trades").fetchone()
            after_db_sum = round(float(s_row[0] or 0.0), 4)
            if not missing_in_options_trades:
                # Re-verify every close order matches canonical FIFO within 1e-4
                post_trades = {
                    str(r["order_id"]): r["realized_pnl"]
                    for r in mconn.execute("SELECT order_id, realized_pnl FROM options_trades").fetchall()
                }
                for oid, fifo_val in opt_fifo["per_close_order_pnl"].items():
                    pv = post_trades.get(oid)
                    if pv is None or abs(_to_decimal(pv) - fifo_val) > Decimal("0.0001"):
                        raise RuntimeError(
                            f"Post-repair options_trades mismatch for {oid}: db={pv} vs fifo={fifo_val}"
                        )

    return {
        "dry_run": False,
        "options_fifo": {k: v for k, v in opt_fifo.items() if k not in ("per_close_order_pnl", "options_realized_pnl_decimal", "close_order_symbols")},
        "equity_fifo": eq_fifo,
        "recorded_option_fees_usd": recorded_opt_fees,
        "prior_options_trades_sum": prior_db_sum,
        "after_options_trades_sum": after_db_sum,
        "rows_updated": rows_updated,
        "pnl_reconciliation_updated": bool(pnl_needs_write),
        "fifo_audit_updated": bool(audit_needs_write),
        "discrepancies_repaired": discrepancies,
        "missing_in_options_trades": missing_in_options_trades,
        "pnl_reconciliation": updated_pnl_rec if pnl_needs_write else existing_pnl_rec,
        "fifo_reconciliation_audit": audit_payload if audit_needs_write else existing_audit,
    }


# ---------------------------------------------------------------------------
# 3. Options Calibration Audit (R8) & CI Forecasts Outcome Status Backfill (R5)
# ---------------------------------------------------------------------------

def _snapshot_ci_forecasts_ro(mem_db: Path) -> Dict[str, Any]:
    with closing(_connect_ro(mem_db)) as conn:
        t_ex = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ci_forecasts'"
        ).fetchone()
        if not t_ex:
            return {"table_exists": False}
        cols = _get_table_columns(conn, "ci_forecasts")
        has_status = "outcome_status" in cols
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN resolved_at IS NULL THEN 1 ELSE 0 END), 0) AS unresolved,
                COALESCE(SUM(CASE WHEN resolved_at IS NOT NULL AND (realized_spot IS NULL OR realized_spot <= 0.0) THEN 1 ELSE 0 END), 0) AS resolved_null_or_nonpos_spot,
                COALESCE(SUM(CASE WHEN resolved_at IS NOT NULL AND target_due_ts IS NOT NULL AND julianday(resolved_at) < julianday(target_due_ts) THEN 1 ELSE 0 END), 0) AS resolved_premature,
                COALESCE(SUM(CASE WHEN resolved_at IS NOT NULL AND realized_spot IS NOT NULL AND realized_spot > 0.0 AND pinball_loss IS NULL AND (target_due_ts IS NULL OR julianday(resolved_at) >= julianday(target_due_ts)) THEN 1 ELSE 0 END), 0) AS resolved_null_pinball,
                COALESCE(SUM(CASE WHEN resolved_at IS NOT NULL AND realized_spot IS NOT NULL AND realized_spot > 0.0 AND pinball_loss IS NOT NULL AND (target_due_ts IS NULL OR julianday(resolved_at) >= julianday(target_due_ts)) THEN 1 ELSE 0 END), 0) AS valid_scored
            FROM ci_forecasts
            """
        ).fetchone()
        by_status: Dict[str, int] = {}
        if has_status:
            for r in conn.execute(
                "SELECT COALESCE(NULLIF(outcome_status, ''), '<NULL>') AS st, COUNT(*) AS cnt FROM ci_forecasts GROUP BY st"
            ).fetchall():
                by_status[str(r["st"])] = int(r["cnt"])
        return {
            "table_exists": True,
            "has_outcome_status_column": has_status,
            "total": int(row["total"] or 0),
            "unresolved": int(row["unresolved"] or 0),
            "resolved_null_or_nonpos_spot": int(row["resolved_null_or_nonpos_spot"] or 0),
            "resolved_premature": int(row["resolved_premature"] or 0),
            "resolved_null_pinball": int(row["resolved_null_pinball"] or 0),
            "valid_scored": int(row["valid_scored"] or 0),
            "by_outcome_status": by_status,
        }


def _repair_option_anchor_post_fill_acks(mem_db: Path, *, dry_run: bool = False) -> Dict[str, Any]:
    """Finding #9 (C06): Clears post-fill acked_ts proxies (acked_ts > first_fill_ts) on option_sim_anchors,
    tags `'cleared_post_fill_proxy'` in `clock_provenance_json`, and verifies post_fill_ack_count == 0."""
    before_audit = audit_anchor_clock_provenance(mem_db)
    post_fill_targets: List[Tuple[str, str, str, Optional[str]]] = []
    has_anchors_tbl = False
    has_prov_col = False

    with closing(_connect_ro(mem_db)) as conn:
        t_ex = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='option_sim_anchors'"
        ).fetchone()
        if t_ex:
            has_anchors_tbl = True
            cols = _get_table_columns(conn, "option_sim_anchors")
            has_prov_col = "clock_provenance_json" in cols
            if {"anchor_id", "acked_ts", "first_fill_ts"}.issubset(cols):
                prov_expr = "clock_provenance_json" if has_prov_col else "NULL AS clock_provenance_json"
                for r in conn.execute(
                    f"SELECT anchor_id, acked_ts, first_fill_ts, {prov_expr} "
                    "FROM option_sim_anchors WHERE acked_ts IS NOT NULL AND first_fill_ts IS NOT NULL"
                ).fetchall():
                    ack_dt = _parse_utc_safe(r["acked_ts"])
                    ff_dt = _parse_utc_safe(r["first_fill_ts"])
                    if ack_dt is not None and ff_dt is not None and ack_dt > ff_dt:
                        post_fill_targets.append((
                            str(r["anchor_id"]),
                            str(r["acked_ts"]),
                            str(r["first_fill_ts"]),
                            r["clock_provenance_json"],
                        ))

    if dry_run:
        return {
            "dry_run": True,
            "has_table": has_anchors_tbl,
            "would_clear_post_fill_acks": len(post_fill_targets),
            "before_audit": before_audit,
        }

    cleared_count = 0
    if has_anchors_tbl and (post_fill_targets or not has_prov_col):
        now_iso = utcnow()
        with closing(_connect_rw(mem_db)) as conn:
            with conn:
                if not has_prov_col:
                    ensure_option_sim_tables(conn)
                for aid, old_ack, ff_ts, raw_prov in post_fill_targets:
                    prov: Dict[str, Any] = {}
                    if raw_prov:
                        try:
                            parsed = json.loads(raw_prov)
                            if isinstance(parsed, dict):
                                prov = dict(parsed)
                        except Exception:
                            prov = {}
                    prov["acked_ts"] = {
                        "source": "cleared_post_fill_proxy",
                        "derived": True,
                        "cleared_post_fill_proxy_ts": old_ack,
                        "first_fill_ts": ff_ts,
                        "cleared_at": now_iso,
                    }
                    cur = conn.execute(
                        "UPDATE option_sim_anchors SET acked_ts = NULL, clock_provenance_json = ? WHERE anchor_id = ?",
                        (json.dumps(prov, separators=(",", ":")), aid),
                    )
                    cleared_count += int(cur.rowcount or 0)

    after_audit = audit_anchor_clock_provenance(mem_db)
    if int(after_audit.get("post_fill_ack_count", 0)) != 0:
        raise RuntimeError(
            f"option_sim_anchors still has {after_audit['post_fill_ack_count']} post-fill acked_ts rows after cleanup"
        )

    return {
        "dry_run": False,
        "has_table": has_anchors_tbl,
        "post_fill_acks_cleared": cleared_count,
        "before_audit": before_audit,
        "after_audit": after_audit,
    }


def _compute_candidate_opt_calibration_ro(
    mem_db: Path,
    *,
    sniper_mode: bool,
    sniper_start_ts: Optional[str],
) -> Dict[str, Any]:
    """Read-only calculation of option_sim_calibration to allow true 0-write Pass-2 no-op checks."""
    closed_rows: List[Dict[str, Any]] = []
    abtp_cal: Dict[str, Any] = {
        "abtp_tightness_factor": 1.0,
        "mfe_profit_capture_ratio": 1.0,
        "mfe_giveback_events": 0,
        "mfe_evaluated_trades": 0,
    }
    with closing(_connect_ro(mem_db)) as conn:
        db_tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "option_sim_anchors" in db_tables:
            closed_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM option_sim_anchors WHERE status = 'closed' AND realized_pnl IS NOT NULL ORDER BY exit_ts DESC LIMIT 500"
                ).fetchall()
            ]
            has_traj_tbl = "option_sim_trajectories" in db_tables
            has_pos_tbl = "options_positions" in db_tables
            pos_cols = _get_table_columns(conn, "options_positions") if has_pos_tbl else set()
            mfe_anchor_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM option_sim_anchors "
                    "WHERE LOWER(COALESCE(status, '')) IN ('closed', 'open') "
                    "AND COALESCE(mfe_pct, 0) >= 8.0 "
                    "ORDER BY COALESCE(exit_ts, entry_ts) DESC LIMIT 60"
                ).fetchall()
            ]
            for mr in mfe_anchor_rows:
                if str(mr.get("status") or "").strip().lower() == "open":
                    latest_u = None
                    if has_traj_tbl:
                        t_r = None
                        aid_m = mr.get("anchor_id")
                        cid_m = mr.get("contract_id")
                        if aid_m:
                            t_r = conn.execute(
                                "SELECT unrealized_pnl_pct FROM option_sim_trajectories "
                                "WHERE anchor_id = ? AND unrealized_pnl_pct IS NOT NULL "
                                "ORDER BY id DESC LIMIT 1",
                                (str(aid_m),),
                            ).fetchone()
                        if not t_r and cid_m:
                            t_r = conn.execute(
                                "SELECT unrealized_pnl_pct FROM option_sim_trajectories "
                                "WHERE contract_id = ? AND observed_at >= COALESCE(?, '') "
                                "AND unrealized_pnl_pct IS NOT NULL ORDER BY id DESC LIMIT 1",
                                (str(cid_m), str(mr.get("entry_ts") or "")),
                            ).fetchone()
                        if t_r and t_r[0] is not None:
                            try:
                                fv = float(t_r[0])
                                if math.isfinite(fv):
                                    latest_u = fv
                            except (TypeError, ValueError):
                                pass
                    if (
                        latest_u is None
                        and has_pos_tbl
                        and mr.get("contract_id")
                        and "instrument_id" in pos_cols
                        and "unrealized_pnl_pct" in pos_cols
                    ):
                        p_r = conn.execute(
                            "SELECT unrealized_pnl_pct FROM options_positions WHERE instrument_id = ? LIMIT 1",
                            (str(mr.get("contract_id")),),
                        ).fetchone()
                        if p_r and p_r[0] is not None:
                            try:
                                fv = float(p_r[0])
                                if math.isfinite(fv):
                                    latest_u = fv
                            except (TypeError, ValueError):
                                pass
                    if latest_u is not None:
                        mr["latest_upnl_pct"] = latest_u
            abtp_cal = compute_abtp_profit_capture_calibration(mfe_anchor_rows, min_mfe_pct=8.0, window=15)
    cal = fit_option_sim_calibrator(
        closed_rows,
        sniper_mode=sniper_mode,
        min_samples=15,
        sniper_start_ts=sniper_start_ts,
    )
    cal.update(abtp_cal)
    return cal


def reconcile_trading_memory_calibration_and_ci(root: Path, *, dry_run: bool = False) -> Dict[str, Any]:
    """Step 3: C06 anchor post-fill ack cleanup + R8 option_sim_calibration audit + R5/R6 ci_forecasts legacy separation."""
    root_p = Path(root)
    mem_db = root_p / "database" / "trading_memory.db"
    control_db = root_p / "database" / "control.db"
    if not mem_db.is_file():
        return {"skipped": True, "reason": "trading_memory_db_missing", "mem_db": str(mem_db)}

    cfg = _load_config(root_p)
    eff_sniper = bool(cfg.get("sniper_options_calibration", False))
    eff_start = None
    if eff_sniper:
        eff_start = (
            str(cfg.get("sniper_calibration_epoch_date") or "").strip()
            or str(cfg.get("limited_margin_activation_date") or "").strip()
            or None
        )

    # Snapshot before state (read-only)
    before_opt_cal: Optional[Dict[str, Any]] = None
    existing_cal_payload: Optional[Dict[str, Any]] = None
    existing_cal_sample_count: Optional[int] = None
    with closing(_connect_ro(mem_db)) as conn:
        t_cal = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='option_sim_calibration'"
        ).fetchone()
        if t_cal:
            r_cal = conn.execute(
                "SELECT id, updated_at, sample_count, payload FROM option_sim_calibration WHERE id = 1"
            ).fetchone()
            if r_cal:
                p_obj = json.loads(r_cal["payload"]) if r_cal["payload"] else {}
                existing_cal_payload = p_obj if isinstance(p_obj, dict) else None
                existing_cal_sample_count = int(r_cal["sample_count"])
                before_opt_cal = {
                    "row_sample_count": int(r_cal["sample_count"]),
                    "fit_sample_count": p_obj.get("fit_sample_count"),
                    "total_closed_count": p_obj.get("total_closed_count"),
                    "calibration_mode": p_obj.get("calibration_mode"),
                    "empirical_ready": p_obj.get("empirical_ready"),
                    "prior_fallback": p_obj.get("prior_fallback"),
                }

    existing_ctrl_cal_payload: Optional[Dict[str, Any]] = None
    if control_db.is_file():
        with closing(_connect_ro(control_db)) as cconn:
            st_r = cconn.execute("SELECT value FROM state WHERE key = 'option_sim_calibration'").fetchone()
            if st_r and st_r["value"]:
                try:
                    parsed_c = json.loads(st_r["value"])
                    if isinstance(parsed_c, dict):
                        existing_ctrl_cal_payload = parsed_c
                except Exception:
                    existing_ctrl_cal_payload = None

    before_ci = _snapshot_ci_forecasts_ro(mem_db)
    anchor_clock_repair = _repair_option_anchor_post_fill_acks(mem_db, dry_run=dry_run)

    if dry_run:
        legacy_ci_preview = classify_legacy_ci_forecasts(mem_db, dry_run=True) if before_ci.get("table_exists") else {}
        return {
            "dry_run": True,
            "sniper_mode": eff_sniper,
            "sniper_start_ts": eff_start,
            "option_anchor_clock_repair": anchor_clock_repair,
            "before_option_sim_calibration": before_opt_cal,
            "before_ci_forecasts": before_ci,
            "ci_legacy_classification": legacy_ci_preview,
        }

    # 3a. R8 Options Calibration Audit (TRUE 0-write no-op on Pass 2 when payload matches!)
    cand_cal = _compute_candidate_opt_calibration_ro(mem_db, sniper_mode=eff_sniper, sniper_start_ts=eff_start)
    cand_norm = _strip_volatile_ts(cand_cal, ("updated_at",))
    mem_cal_matches = (
        existing_cal_payload is not None
        and existing_cal_sample_count == int(cand_cal["fit_sample_count"])
        and _strip_volatile_ts(existing_cal_payload, ("updated_at",)) == cand_norm
    )
    ctrl_cal_matches = (
        (not control_db.is_file())
        or (
            existing_ctrl_cal_payload is not None
            and _strip_volatile_ts(existing_ctrl_cal_payload, ("updated_at",)) == cand_norm
        )
    )
    opt_cal_updated = False
    if not (mem_cal_matches and ctrl_cal_matches):
        ledger = Ledger(control_db) if control_db.is_file() else None
        refresh_and_persist_sim_calibration(
            mem_db,
            ledger=ledger,
            sniper_mode=eff_sniper,
            sniper_start_ts=eff_start,
        )
        opt_cal_updated = True

    with closing(_connect_ro(mem_db)) as conn:
        r_after = conn.execute(
            "SELECT sample_count, payload FROM option_sim_calibration WHERE id = 1"
        ).fetchone()
        if not r_after:
            raise RuntimeError("option_sim_calibration row id=1 missing after refresh")
        persisted_cal = json.loads(r_after["payload"])
        if int(r_after["sample_count"]) != int(persisted_cal["fit_sample_count"]):
            raise RuntimeError(
                f"option_sim_calibration sample_count ({r_after['sample_count']}) != fit_sample_count ({persisted_cal['fit_sample_count']})"
            )
        if int(persisted_cal["fit_sample_count"]) == 0:
            if persisted_cal.get("calibration_mode") != "prior_fallback":
                raise RuntimeError(
                    f"Expected calibration_mode='prior_fallback' when fit_sample_count=0, got {persisted_cal.get('calibration_mode')}"
                )
            if persisted_cal.get("empirical_ready") is not False:
                raise RuntimeError(
                    f"Expected empirical_ready=False when fit_sample_count=0, got {persisted_cal.get('empirical_ready')}"
                )

    after_opt_cal = {
        "row_sample_count": int(r_after["sample_count"]),
        "fit_sample_count": int(persisted_cal["fit_sample_count"]),
        "total_closed_count": int(persisted_cal["total_closed_count"]),
        "calibration_mode": str(persisted_cal["calibration_mode"]),
        "empirical_ready": bool(persisted_cal["empirical_ready"]),
        "prior_fallback": bool(persisted_cal["prior_fallback"]),
        "excluded_missing_gpu": int(persisted_cal.get("excluded_missing_gpu", 0)),
        "excluded_pre_sniper": int(persisted_cal.get("excluded_pre_sniper", 0)),
    }

    # 3b. R5/R6 CI Forecasts Additive Schema Migration, Status Backfill & Legacy Score Separation
    required_ci_cols = {
        "outcome_status",
        "matched_mark_ts",
        "checkpoint_sha256",
        "horizon_contract_version",
        "matched_mark_receipt_ts",
    }
    ci_needs_ddl = False
    with closing(_connect_ro(mem_db)) as rconn:
        ci_tbl = rconn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ci_forecasts'").fetchone()
        if not ci_tbl:
            ci_needs_ddl = True
        else:
            ci_cols = _get_table_columns(rconn, "ci_forecasts")
            if not required_ci_cols.issubset(ci_cols):
                ci_needs_ddl = True
    if ci_needs_ddl:
        ensure_ci_tables(mem_db)

    ci_updates = {"pending": 0, "ungradable": 0, "scored": 0}
    with closing(_connect_ro(mem_db)) as rconn:
        need_pending = int(
            rconn.execute(
                "SELECT COUNT(*) FROM ci_forecasts WHERE resolved_at IS NULL AND COALESCE(outcome_status, '') NOT IN ('pending', 'expired')"
            ).fetchone()[0]
        )
        need_ungradable = int(
            rconn.execute(
                """
                SELECT COUNT(*) FROM ci_forecasts
                WHERE resolved_at IS NOT NULL
                  AND (
                      realized_spot IS NULL
                      OR realized_spot <= 0.0
                      OR pinball_loss IS NULL
                      OR (target_due_ts IS NOT NULL AND julianday(resolved_at) < julianday(target_due_ts))
                  )
                  AND COALESCE(outcome_status, '') NOT IN ('ungradable', 'expired')
                """
            ).fetchone()[0]
        )
        need_scored_null = int(
            rconn.execute(
                """
                SELECT COUNT(*) FROM ci_forecasts
                WHERE resolved_at IS NOT NULL
                  AND realized_spot IS NOT NULL
                  AND realized_spot > 0.0
                  AND pinball_loss IS NOT NULL
                  AND (target_due_ts IS NULL OR julianday(resolved_at) >= julianday(target_due_ts))
                  AND COALESCE(outcome_status, '') = ''
                """
            ).fetchone()[0]
        )

    if need_pending or need_ungradable or need_scored_null:
        with closing(_connect_rw(mem_db)) as conn:
            with conn:
                if need_pending:
                    cur_p = conn.execute(
                        """
                        UPDATE ci_forecasts
                        SET outcome_status = 'pending'
                        WHERE resolved_at IS NULL
                          AND COALESCE(outcome_status, '') NOT IN ('pending', 'expired')
                        """
                    )
                    ci_updates["pending"] = int(cur_p.rowcount or 0)

                if need_ungradable:
                    cur_u = conn.execute(
                        """
                        UPDATE ci_forecasts
                        SET outcome_status = 'ungradable'
                        WHERE resolved_at IS NOT NULL
                          AND (
                              realized_spot IS NULL
                              OR realized_spot <= 0.0
                              OR pinball_loss IS NULL
                              OR (target_due_ts IS NOT NULL AND julianday(resolved_at) < julianday(target_due_ts))
                          )
                          AND COALESCE(outcome_status, '') NOT IN ('ungradable', 'expired')
                        """
                    )
                    ci_updates["ungradable"] = int(cur_u.rowcount or 0)

                if need_scored_null:
                    cur_s = conn.execute(
                        """
                        UPDATE ci_forecasts
                        SET outcome_status = 'scored'
                        WHERE resolved_at IS NOT NULL
                          AND realized_spot IS NOT NULL
                          AND realized_spot > 0.0
                          AND pinball_loss IS NOT NULL
                          AND (target_due_ts IS NULL OR julianday(resolved_at) >= julianday(target_due_ts))
                          AND COALESCE(outcome_status, '') = ''
                        """
                    )
                    ci_updates["scored"] = int(cur_s.rowcount or 0)

    # R5/R6: Separate legacy historical rows (missing matched_mark_ts / checkpoint_sha256 / target_due_ts /
    # contract version, or 5-calendar-day daily_5d) into outcome_status = 'legacy_scored'!
    legacy_ci_classification = classify_legacy_ci_forecasts(mem_db, dry_run=False)
    ci_eligibility_summary = get_ci_calibration_eligibility_summary(mem_db)
    after_ci = _snapshot_ci_forecasts_ro(mem_db)
    engine_counts = get_forecast_outcome_counts(mem_db, include_legacy_split=True)

    # Strict SQL verification on ci_forecasts
    with closing(_connect_ro(mem_db)) as conn:
        null_status = int(
            conn.execute(
                "SELECT COUNT(*) FROM ci_forecasts WHERE outcome_status IS NULL OR outcome_status = ''"
            ).fetchone()[0]
        )
        bad_scored = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM ci_forecasts
                WHERE outcome_status = 'scored'
                  AND (
                      resolved_at IS NULL
                      OR realized_spot IS NULL
                      OR realized_spot <= 0.0
                      OR pinball_loss IS NULL
                      OR target_due_ts IS NULL
                      OR matched_mark_ts IS NULL
                      OR checkpoint_sha256 IS NULL
                      OR COALESCE(horizon_contract_version, '') != ?
                      OR julianday(resolved_at) < julianday(target_due_ts)
                  )
                """,
                (CI_HORIZON_CONTRACT_VERSION,),
            ).fetchone()[0]
        )
        unmarked_premature = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM ci_forecasts
                WHERE resolved_at IS NOT NULL
                  AND target_due_ts IS NOT NULL
                  AND julianday(resolved_at) < julianday(target_due_ts)
                  AND outcome_status NOT IN ('ungradable', 'expired')
                """
            ).fetchone()[0]
        )
    if null_status != 0:
        raise RuntimeError(f"ci_forecasts still has {null_status} NULL/empty outcome_status rows")
    if bad_scored != 0:
        raise RuntimeError(f"ci_forecasts still has {bad_scored} invalid/legacy rows marked outcome_status='scored'")
    if unmarked_premature != 0:
        raise RuntimeError(f"ci_forecasts still has {unmarked_premature} premature rows not marked ungradable/expired")

    return {
        "dry_run": False,
        "sniper_mode": eff_sniper,
        "sniper_start_ts": eff_start,
        "option_anchor_clock_repair": anchor_clock_repair,
        "option_sim_calibration_updated": bool(opt_cal_updated),
        "before_option_sim_calibration": before_opt_cal,
        "after_option_sim_calibration": after_opt_cal,
        "before_ci_forecasts": before_ci,
        "after_ci_forecasts": after_ci,
        "ci_outcome_status_updates": ci_updates,
        "ci_legacy_classification": legacy_ci_classification,
        "ci_calibration_eligibility": ci_eligibility_summary,
        "ci_engine_outcome_counts": engine_counts,
        "ci_verification": {
            "null_status": null_status,
            "bad_scored": bad_scored,
            "unmarked_premature": unmarked_premature,
        },
    }


# ---------------------------------------------------------------------------
# 4. Model Registry Policy Manifest & Clean Halt/Accounting State (C01/C02/C08/R1)
# ---------------------------------------------------------------------------

def _collect_empty_holdout_versions_from_research(root: Path, control_conn: sqlite3.Connection) -> Dict[str, str]:
    """Identifies equity pilot versions linked to saved evaluations with 0 holdout signals."""
    empty_versions: Dict[str, str] = {}
    research_dir = Path(root) / "database" / "research"

    def _eval_has_empty_holdout(doc: Any) -> bool:
        if not isinstance(doc, dict):
            return False
        if doc.get("holdout_signals") == 0:
            return True
        hnr = doc.get("holdout_net_returns")
        if isinstance(hnr, list) and len(hnr) == 0 and (
            doc.get("holdout_samples") is not None or doc.get("holdout_start") is not None
        ):
            return True
        ev = doc.get("evaluation")
        if isinstance(ev, dict):
            if ev.get("holdout_signals") == 0:
                return True
            ev_hnr = ev.get("holdout_net_returns")
            if isinstance(ev_hnr, list) and len(ev_hnr) == 0:
                return True
        return False

    if research_dir.is_dir():
        for eval_path in sorted(research_dir.glob("*_evaluation.json")):
            try:
                eval_doc = json.loads(eval_path.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            if not _eval_has_empty_holdout(eval_doc):
                continue
            prefix = eval_path.name[: -len("_evaluation.json")]
            model_obj = eval_doc.get("model")
            if isinstance(model_obj, dict) and model_obj.get("version"):
                empty_versions[str(model_obj["version"])] = f"{eval_path.name}:model.version"
            cand_path = research_dir / f"{prefix}_candidate.json"
            if cand_path.is_file():
                try:
                    cand_doc = json.loads(cand_path.read_text(encoding="utf-8-sig"))
                    if isinstance(cand_doc, dict) and cand_doc.get("version"):
                        empty_versions[str(cand_doc["version"])] = f"{eval_path.name}->{cand_path.name}"
                except Exception:
                    pass
            # Cross-check control.db state references for matching family
            if prefix == "multifactor_10d":
                st_r = control_conn.execute("SELECT value FROM state WHERE key = 'multifactor_10d_model'").fetchone()
                if st_r:
                    try:
                        st_d = json.loads(st_r["value"])
                        if isinstance(st_d, dict) and st_d.get("version"):
                            empty_versions[str(st_d["version"])] = f"{eval_path.name}->state[multifactor_10d_model]"
                    except Exception:
                        pass
            elif prefix == "baseline":
                st_r = control_conn.execute("SELECT value FROM state WHERE key = 'research_candidate'").fetchone()
                if st_r:
                    try:
                        st_d = json.loads(st_r["value"])
                        if isinstance(st_d, dict):
                            for k in ("active_version", "version"):
                                if st_d.get(k):
                                    empty_versions[str(st_d[k])] = f"{eval_path.name}->state[research_candidate.{k}]"
                    except Exception:
                        pass
    return empty_versions


def _prune_source_calibration_state(raw_sc: Any) -> Tuple[Optional[Dict[str, Any]], int, int, int, bool]:
    """Finding #10: Prunes pre-v2 / non-directional entries from `state['source_calibration']`,
    retaining ONLY entries with vintage == 'signed_benchmark_v2' AND directional_samples >= 3.
    Guaranteed TRUE 0-write Pass-2 no-op once clean!
    """
    if not isinstance(raw_sc, dict):
        return (None, 0, 0, 0, False)
    payload_vintage = str(raw_sc.get("vintage") or "").strip()
    orig_sources = raw_sc.get("sources") if isinstance(raw_sc.get("sources"), list) else []
    kept: List[Dict[str, Any]] = []
    for item in orig_sources:
        if not isinstance(item, dict):
            continue
        entry_vintage = str(item.get("vintage") or "").strip()
        eff_vintage = entry_vintage or payload_vintage
        if eff_vintage != "signed_benchmark_v2":
            continue
        dir_raw = item.get("directional_samples")
        if dir_raw is None:
            dir_raw = item.get("eligible_directional_samples")
        try:
            dir_n = int(dir_raw or 0)
        except (TypeError, ValueError):
            dir_n = 0
        if dir_n < 3:
            continue
        norm_item = dict(item)
        norm_item["vintage"] = "signed_benchmark_v2"
        kept.append(norm_item)

    before_cnt = len(orig_sources)
    after_cnt = len(kept)
    pruned_cnt = before_cnt - after_cnt
    cleaned = dict(raw_sc)
    cleaned["sources"] = kept
    cleaned["vintage"] = "signed_benchmark_v2"
    cleaned["vintage_separation"] = "signed_benchmark_v2_vs_legacy_unsigned"
    needs_update = (
        pruned_cnt > 0
        or raw_sc.get("vintage") != "signed_benchmark_v2"
        or raw_sc.get("vintage_separation") != "signed_benchmark_v2_vs_legacy_unsigned"
        or orig_sources != kept
    )
    return (cleaned, before_cnt, after_cnt, pruned_cnt, needs_update)


def reconcile_control_registry_and_state(root: Path, *, dry_run: bool = False) -> Dict[str, Any]:
    """Step 4: Read-only audit of options_breakout_v1 admission status & manifest v2 hash (NEVER promotes or mints
    operator_authorized=True!), plus idempotent halt_reasons, external_flows, and empty-holdout pilot annotation."""
    root_p = Path(root)
    control_db = root_p / "database" / "control.db"
    if not control_db.is_file():
        return {"skipped": True, "reason": "control_db_missing", "control_db": str(control_db)}

    cfg = _load_config(root_p)
    manifest = compute_policy_manifest(
        cfg,
        asset="option",
        strategy_id=DEFAULT_OPTION_STRATEGY_ID,
        version=DEFAULT_OPTION_MODEL_VERSION,
    )

    with closing(_connect_ro(control_db)) as conn:
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        has_external_flows_before = "external_flows" in tables

        ob_row = conn.execute(
            "SELECT version, status, report FROM model_registry WHERE version = ?",
            (DEFAULT_OPTION_MODEL_VERSION,),
        ).fetchone()
        before_ob = (
            {"status": str(ob_row["status"]), "report": json.loads(ob_row["report"])}
            if ob_row
            else None
        )

        raw_halt_row = conn.execute("SELECT value FROM state WHERE key = 'halt'").fetchone()
        raw_hr_row = conn.execute("SELECT value FROM state WHERE key = 'halt_reasons'").fetchone()
        raw_rm_row = conn.execute("SELECT value FROM state WHERE key = 'risk_marks'").fetchone()
        raw_sc_row = conn.execute("SELECT value FROM state WHERE key = 'source_calibration'").fetchone()
        raw_halt = json.loads(raw_halt_row["value"]) if raw_halt_row else None
        raw_hr = json.loads(raw_hr_row["value"]) if raw_hr_row else None
        raw_rm = json.loads(raw_rm_row["value"]) if raw_rm_row else None
        raw_sc = json.loads(raw_sc_row["value"]) if raw_sc_row else None

        reconciled_hr = load_halt_reasons(raw_hr, raw_halt)
        reconciled_halt = summarize_halt_reasons(reconciled_hr)

        empty_holdout_sources = _collect_empty_holdout_versions_from_research(root_p, conn)
        pilot_rows = [
            {"version": str(r["version"]), "status": str(r["status"]), "report": json.loads(r["report"])}
            for r in conn.execute("SELECT version, status, report FROM model_registry WHERE status = 'pilot'").fetchall()
        ]

    # C08 STRICT RULE: Data repair MUST preserve existing admission status unconditionally and NEVER
    # promote shadow/revoked/retired/pilot/missing models or mint operator_authorized=True!
    prior_report = dict(before_ob["report"]) if before_ob and isinstance(before_ob.get("report"), dict) else {}
    prior_manifest = prior_report.get("policy_manifest") or prior_report.get("manifest")
    prior_manifest = prior_manifest if isinstance(prior_manifest, dict) else {}
    rec_policy_hash = prior_report.get("policy_hash") or prior_manifest.get("policy_hash")
    rec_dec_hash = prior_report.get("decision_policy_hash") or prior_manifest.get("decision_policy_hash")
    rec_risk_hash = prior_report.get("risk_policy_hash") or prior_manifest.get("risk_policy_hash")
    manifest_matches_current_config = bool(
        before_ob is not None
        and rec_policy_hash == manifest["policy_hash"]
        and rec_dec_hash == manifest["decision_policy_hash"]
        and rec_risk_hash == manifest["risk_policy_hash"]
        and (not prior_manifest or prior_manifest.get("policy_hash") == manifest["policy_hash"])
    )
    existing_status = before_ob["status"] if before_ob is not None else None
    existing_op_auth = bool(prior_report.get("operator_authorized") is True)
    existing_auth_src = prior_report.get("authorization_source")
    existing_auth_digest_present = bool(prior_report.get("authorization_digest"))
    recorded_tenor = (
        [prior_manifest.get("tenor_min_dte"), prior_manifest.get("tenor_max_dte")]
        if (prior_manifest.get("tenor_min_dte") is not None and prior_manifest.get("tenor_max_dte") is not None)
        else [manifest["tenor_min_dte"], manifest["tenor_max_dte"]]
    )
    reauthorization_required = bool(
        before_ob is None
        or not manifest_matches_current_config
        or str(existing_auth_src or "").strip().lower() in ("reconcile", "data_repair", "auto_repair")
        or (existing_status in ("pilot", "production") and existing_op_auth and not existing_auth_digest_present)
    )

    # Identify equity pilots needing empty-holdout annotation (read-only audit note; never promotes!)
    pilots_to_annotate: List[Tuple[str, Dict[str, Any], str]] = []
    pilots_already_annotated: List[str] = []
    for pr in pilot_rows:
        ver = pr["version"]
        rep = dict(pr["report"])
        if ver == DEFAULT_OPTION_MODEL_VERSION or str(rep.get("asset") or "").lower() == "option":
            continue
        reason_src: Optional[str] = None
        if rep.get("holdout_signals") == 0:
            reason_src = "report.holdout_signals==0"
        elif isinstance(rep.get("holdout_net_returns"), list) and len(rep["holdout_net_returns"]) == 0:
            reason_src = "report.holdout_net_returns==[]"
        elif ver in empty_holdout_sources:
            reason_src = empty_holdout_sources[ver]
        if reason_src is not None:
            if rep.get("audit_note") == EMPTY_HOLDOUT_AUDIT_NOTE and rep.get("empty_holdout_audit_source") == reason_src:
                pilots_already_annotated.append(ver)
            else:
                rep["audit_note"] = EMPTY_HOLDOUT_AUDIT_NOTE
                rep["empty_holdout_signals_observed"] = 0
                rep["empty_holdout_audit_source"] = reason_src
                pilots_to_annotate.append((ver, rep, reason_src))

    # Validate risk_marks cleanliness (read-only audit; never clobber valid marks)
    risk_marks_audit: Dict[str, Any] = {"present": isinstance(raw_rm, dict)}
    if isinstance(raw_rm, dict):
        finite_ok = True
        for k in ("day_start", "week_start", "peak", "last_equity", "day_pnl", "week_pnl", "drawdown"):
            v = raw_rm.get(k)
            if v is None or not math.isfinite(float(v)):
                finite_ok = False
        risk_marks_audit.update({
            "finite_ok": finite_ok,
            "day": raw_rm.get("day"),
            "week": raw_rm.get("week"),
            "last_equity": raw_rm.get("last_equity"),
            "day_start": raw_rm.get("day_start"),
            "week_start": raw_rm.get("week_start"),
            "peak": raw_rm.get("peak"),
            "drawdown": raw_rm.get("drawdown"),
            "rth_options_value": raw_rm.get("rth_options_value"),
        })

    halt_needs_update = (raw_hr != reconciled_hr) or (raw_halt != reconciled_halt)
    cleaned_sc, sc_before_cnt, sc_after_cnt, sc_pruned_cnt, sc_needs_update = _prune_source_calibration_state(raw_sc)

    if dry_run:
        return {
            "dry_run": True,
            "external_flows_table_exists": has_external_flows_before,
            "options_breakout_v1_present": before_ob is not None,
            "options_breakout_v1_updated": False,
            "options_breakout_v1_status": existing_status,
            "options_breakout_v1_policy_hash": rec_policy_hash,
            "target_policy_hash": manifest["policy_hash"],
            "current_config_policy_hash": manifest["policy_hash"],
            "current_config_decision_policy_hash": manifest["decision_policy_hash"],
            "current_config_risk_policy_hash": manifest["risk_policy_hash"],
            "manifest_matches_current_config": manifest_matches_current_config,
            "operator_authorized": existing_op_auth,
            "authorization_source": existing_auth_src,
            "authorization_digest_present": existing_auth_digest_present,
            "reauthorization_required": reauthorization_required,
            "before_options_breakout_v1": before_ob,
            "halt_before": raw_halt,
            "halt_reasons_before": raw_hr,
            "halt_needs_update": halt_needs_update,
            "source_calibration_before_count": sc_before_cnt,
            "source_calibration_after_count": sc_after_cnt,
            "legacy_source_cal_pruned": sc_pruned_cnt,
            "source_calibration_needs_update": sc_needs_update,
            "risk_marks_audit": risk_marks_audit,
            "pilots_to_annotate": [v for v, _, _ in pilots_to_annotate],
            "pilots_already_annotated": pilots_already_annotated,
        }

    # Only touch control.db when additive external_flows table, halt normalization, pilot audit notes,
    # or legacy unsigned source_calibration pruning are needed (TRUE 0-write Pass-2 no-op!).
    if (not has_external_flows_before) or halt_needs_update or pilots_to_annotate or sc_needs_update:
        ledger = Ledger(control_db)
        if halt_needs_update or pilots_to_annotate or sc_needs_update:
            with ledger.transaction() as c:
                if halt_needs_update:
                    c.execute(
                        "INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)",
                        ("halt_reasons", json.dumps(reconciled_hr)),
                    )
                    c.execute(
                        "INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)",
                        ("halt", json.dumps(reconciled_halt)),
                    )
                if sc_needs_update and cleaned_sc is not None:
                    c.execute(
                        "INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)",
                        ("source_calibration", json.dumps(cleaned_sc)),
                    )
                for ver, rep, _src in pilots_to_annotate:
                    c.execute(
                        "UPDATE model_registry SET report = ? WHERE version = ?",
                        (json.dumps(rep), ver),
                    )

    # Verify persisted state & prove options_breakout_v1 admission status was NOT mutated
    with closing(_connect_ro(control_db)) as conn:
        ef_exists = bool(
            conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='external_flows'").fetchone()
        )
        ob_after_row = conn.execute(
            "SELECT status, report FROM model_registry WHERE version = ?",
            (DEFAULT_OPTION_MODEL_VERSION,),
        ).fetchone()
        after_ob = (
            {"status": str(ob_after_row["status"]), "report": json.loads(ob_after_row["report"])}
            if ob_after_row
            else None
        )
        hr_row_after = conn.execute("SELECT value FROM state WHERE key = 'halt_reasons'").fetchone()
        h_row_after = conn.execute("SELECT value FROM state WHERE key = 'halt'").fetchone()
        hr_after = json.loads(hr_row_after["value"]) if hr_row_after else {}
        h_after = json.loads(h_row_after["value"]) if h_row_after else None

    if not ef_exists:
        raise RuntimeError("control.db external_flows table missing after Ledger init")
    if after_ob != before_ob:
        raise RuntimeError("reconcile_control_registry_and_state unexpectedly mutated options_breakout_v1")
    if h_after is None and hr_after != {}:
        raise RuntimeError(f"halt is None but halt_reasons is non-empty: {hr_after}")

    return {
        "dry_run": False,
        "external_flows_table_exists": ef_exists,
        "options_breakout_v1_present": after_ob is not None,
        "options_breakout_v1_updated": False,
        "options_breakout_v1_status": existing_status,
        "options_breakout_v1_policy_hash": rec_policy_hash,
        "target_policy_hash": manifest["policy_hash"],
        "current_config_policy_hash": manifest["policy_hash"],
        "current_config_decision_policy_hash": manifest["decision_policy_hash"],
        "current_config_risk_policy_hash": manifest["risk_policy_hash"],
        "manifest_matches_current_config": manifest_matches_current_config,
        "operator_authorized": existing_op_auth,
        "authorization_source": existing_auth_src,
        "authorization_digest_present": existing_auth_digest_present,
        "reauthorization_required": reauthorization_required,
        "options_breakout_v1_tenor_dte": recorded_tenor,
        "current_config_tenor_dte": [manifest["tenor_min_dte"], manifest["tenor_max_dte"]],
        "halt_updated": halt_needs_update,
        "halt_after": h_after,
        "halt_reasons_after": hr_after,
        "source_calibration_before_count": sc_before_cnt,
        "source_calibration_after_count": sc_after_cnt,
        "legacy_source_cal_pruned": sc_pruned_cnt,
        "source_calibration_updated": bool(sc_needs_update),
        "risk_marks_audit": risk_marks_audit,
        "pilots_annotated_this_run": [v for v, _, _ in pilots_to_annotate],
        "pilots_already_annotated": pilots_already_annotated,
    }


# ---------------------------------------------------------------------------
# 5. Discovery Additive Schema Verify & Full 6-DB Integrity + WAL Checkpoint
# ---------------------------------------------------------------------------

def verify_discovery_additive_schema(root: Path, *, dry_run: bool = False) -> Dict[str, Any]:
    """Step 5: O(1) additive schema verify/upgrade + OHLC bar quality backfill on discovery.db (H1/R4)."""
    disc_db = Path(root) / "database" / "discovery.db"
    if not disc_db.is_file():
        return {"skipped": True, "reason": "discovery_db_missing", "path": str(disc_db)}

    with closing(_connect_ro(disc_db)) as conn:
        dtables = {
            str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        bar_cols_before = _get_table_columns(conn, "bars") if "bars" in dtables else set()
        so_cols_before = _get_table_columns(conn, "source_outcomes") if "source_outcomes" in dtables else set()
        has_bar_revisions_before = "bar_revisions" in dtables
        triggers_before = sorted(
            str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()
        )
        bars_count_before = int(conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0]) if bar_cols_before else 0
        raw_disc_sc = None
        if "state" in dtables:
            rsc_r = conn.execute("SELECT value FROM state WHERE key = 'source_calibration'").fetchone()
            if rsc_r and rsc_r[0]:
                try:
                    raw_disc_sc = json.loads(rsc_r[0])
                except Exception:
                    raw_disc_sc = None

    cleaned_disc_sc, disc_sc_before, disc_sc_after, disc_sc_pruned, disc_sc_needs_update = _prune_source_calibration_state(raw_disc_sc)
    missing_bar_cols = sorted(REQUIRED_DISCOVERY_BAR_COLS - bar_cols_before) if bar_cols_before else []
    missing_so_cols = sorted(REQUIRED_DISCOVERY_SOURCE_OUTCOME_COLS - so_cols_before) if so_cols_before else []
    has_legacy_trigger = "catalysts_autofix_observed_at" in triggers_before

    def _scan_unflagged_anomalous_bars_ro() -> Tuple[int, int]:
        if not bar_cols_before:
            return (0, 0)
        with closing(_connect_ro(disc_db)) as rconn:
            bcols = _get_table_columns(rconn, "bars")
            if not {"open", "high", "low", "close"}.issubset(bcols):
                return (0, 0)
            q_expr = "bar_quality_ok" if "bar_quality_ok" in bcols else "NULL AS bar_quality_ok"
            f_expr = "quality_flags" if "quality_flags" in bcols else "'' AS quality_flags"
            total_anom = 0
            unflagged_anom = 0
            for r in rconn.execute(f"SELECT open, high, low, close, {q_expr}, {f_expr} FROM bars").fetchall():
                q_ok, q_flags = validate_bar_ohlc(r[0], r[1], r[2], r[3], tol=OHLC_CONSISTENCY_TOL)
                if q_ok == 0:
                    total_anom += 1
                    cur_q = r[4]
                    cur_f = str(r[5] or "").strip()
                    if cur_q != 0 or cur_f != q_flags:
                        unflagged_anom += 1
            return (total_anom, unflagged_anom)

    if dry_run:
        tot_anom, unflag_anom = _scan_unflagged_anomalous_bars_ro()
        return {
            "dry_run": True,
            "path": str(disc_db),
            "bars_row_count": bars_count_before,
            "missing_bar_cols": missing_bar_cols,
            "missing_source_outcome_cols": missing_so_cols,
            "has_bar_revisions_table": has_bar_revisions_before,
            "has_legacy_backdating_trigger": has_legacy_trigger,
            "anomalous_bars_total": tot_anom,
            "anomalous_bars_unflagged": unflag_anom,
            "discovery_legacy_source_cal_pruned": disc_sc_pruned,
            "discovery_source_calibration_needs_update": disc_sc_needs_update,
        }

    # Only run DiscoveryStore O(1) DDL if additive columns / bar_revisions are missing or legacy trigger exists
    schema_upgraded = False
    if missing_bar_cols or missing_so_cols or (bar_cols_before and not has_bar_revisions_before) or has_legacy_trigger:
        DiscoveryStore(disc_db, readonly=False)
        schema_upgraded = True

    if disc_sc_needs_update and cleaned_disc_sc is not None:
        with closing(_connect_rw(disc_db)) as wconn:
            with wconn:
                wconn.execute(
                    "INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)",
                    ("source_calibration", json.dumps(cleaned_disc_sc)),
                )

    # Finding #11 (H1/R4): Backfill OHLC quality flags idempotently (0 writes on Pass 2 when already flagged!)
    ohlc_backfill: Dict[str, Any] = {
        "scanned": 0,
        "anomalous_count": 0,
        "updated_count": 0,
        "already_flagged_count": 0,
        "unknown_vintage_count": 0,
        "verified_good_count": 0,
        "remaining_unflagged_anomalous_bars": 0,
        "anomalous_samples": [],
    }
    if bar_cols_before:
        tot_anom_pre, unflag_anom_pre = _scan_unflagged_anomalous_bars_ro()
        with closing(_connect_ro(disc_db)) as rconn:
            bcols_now = _get_table_columns(rconn, "bars")
            null_q_cnt = int(rconn.execute("SELECT COUNT(*) FROM bars WHERE bar_quality_ok IS NULL").fetchone()[0]) if "bar_quality_ok" in bcols_now else 0
            unk_v_cnt = int(rconn.execute("SELECT COUNT(*) FROM bars WHERE bar_quality_ok = 1 AND (first_seen_at IS NULL OR TRIM(first_seen_at) = '')").fetchone()[0]) if {"bar_quality_ok", "first_seen_at"}.issubset(bcols_now) else 0
            ver_g_cnt = int(rconn.execute("SELECT COUNT(*) FROM bars WHERE bar_quality_ok = 1 AND first_seen_at IS NOT NULL AND TRIM(first_seen_at) != ''").fetchone()[0]) if {"bar_quality_ok", "first_seen_at"}.issubset(bcols_now) else 0
        if unflag_anom_pre > 0 or null_q_cnt > 0:
            with closing(_connect_rw(disc_db)) as wconn:
                ohlc_backfill = backfill_bar_ohlc_quality(wconn, tol=OHLC_CONSISTENCY_TOL)
        else:
            # TRUE 0-write Pass-2 no-op: do not even open RW connection when 0 anomalous/NULL bars need updates!
            ohlc_backfill = {
                "scanned": bars_count_before,
                "anomalous_count": tot_anom_pre,
                "updated_count": 0,
                "already_flagged_count": tot_anom_pre,
                "unknown_vintage_count": unk_v_cnt,
                "verified_good_count": ver_g_cnt,
                "anomalous_samples": [],
            }
        tot_anom_post, unflag_anom_post = _scan_unflagged_anomalous_bars_ro()
        ohlc_backfill["remaining_unflagged_anomalous_bars"] = unflag_anom_post
        if unflag_anom_post != 0:
            raise RuntimeError(
                f"discovery.db bars still has {unflag_anom_post} unflagged anomalous OHLC rows after backfill!"
            )

    with closing(_connect_ro(disc_db)) as conn:
        dtables_after = {
            str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        bar_cols_after = _get_table_columns(conn, "bars") if bar_cols_before else set()
        so_cols_after = _get_table_columns(conn, "source_outcomes") if so_cols_before else set()
        triggers_after = sorted(
            str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()
        )
        bars_count_after = int(conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0]) if bar_cols_after else 0

    if bars_count_after != bars_count_before:
        raise RuntimeError(
            f"discovery.db bars row count unexpectedly changed ({bars_count_before} -> {bars_count_after})"
        )
    if bar_cols_before and not REQUIRED_DISCOVERY_BAR_COLS.issubset(bar_cols_after):
        raise RuntimeError(f"discovery.db bars missing additive cols: {REQUIRED_DISCOVERY_BAR_COLS - bar_cols_after}")
    if so_cols_before and not REQUIRED_DISCOVERY_SOURCE_OUTCOME_COLS.issubset(so_cols_after):
        raise RuntimeError(
            f"discovery.db source_outcomes missing additive cols: {REQUIRED_DISCOVERY_SOURCE_OUTCOME_COLS - so_cols_after}"
        )
    if "catalysts_autofix_observed_at" in triggers_after:
        raise RuntimeError("discovery.db legacy trigger catalysts_autofix_observed_at still present")

    return {
        "dry_run": False,
        "path": str(disc_db),
        "schema_upgraded": schema_upgraded,
        "has_bar_revisions_table": "bar_revisions" in dtables_after,
        "bars_row_count": bars_count_after,
        "added_bar_cols": missing_bar_cols if schema_upgraded else [],
        "added_source_outcome_cols": missing_so_cols if schema_upgraded else [],
        "legacy_trigger_dropped": has_legacy_trigger and ("catalysts_autofix_observed_at" not in triggers_after),
        "triggers_after": triggers_after,
        "ohlc_quality_backfill": ohlc_backfill,
        "discovery_source_calibration_before_count": disc_sc_before,
        "discovery_source_calibration_after_count": disc_sc_after,
        "discovery_legacy_source_cal_pruned": disc_sc_pruned,
        "discovery_source_calibration_updated": bool(disc_sc_needs_update),
    }


def verify_all_databases_integrity(
    root: Path,
    *,
    dry_run: bool = False,
    require_all_dbs: bool = False,
) -> Dict[str, Any]:
    """Step 5: Runs PRAGMA quick_check, foreign_key_check, and wal_checkpoint(TRUNCATE) across all 6 DBs."""
    root_p = Path(root)
    targets = [
        ("control.db", root_p / "database" / "control.db"),
        ("discovery.db", root_p / "database" / "discovery.db"),
        ("trading_memory.db", root_p / "database" / "trading_memory.db"),
        ("sediment_ledger.db", root_p / "database" / "sediment_ledger.db"),
        ("broker_requests.db", root_p / "database" / "broker_requests.db"),
        (
            "Options_Trading_Campaign/data_cache/sediment/sediment_ledger.db",
            root_p / "Options_Trading_Campaign" / "data_cache" / "sediment" / "sediment_ledger.db",
        ),
    ]

    results: Dict[str, Any] = {}
    for label, db_path in targets:
        if not db_path.is_file():
            if require_all_dbs:
                raise FileNotFoundError(f"Required SQLite database missing: {db_path}")
            results[label] = {"exists": False, "path": str(db_path)}
            continue

        t0 = time.perf_counter()
        if dry_run:
            with closing(_connect_ro(db_path)) as conn:
                qc = [str(r[0]) for r in conn.execute("PRAGMA quick_check").fetchall()]
                fk = [tuple(r) for r in conn.execute("PRAGMA foreign_key_check").fetchall()]
            wal_ckpt = None
        else:
            with closing(_connect_rw(db_path)) as conn:
                qc = [str(r[0]) for r in conn.execute("PRAGMA quick_check").fetchall()]
                fk = [tuple(r) for r in conn.execute("PRAGMA foreign_key_check").fetchall()]
                ckpt_row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                wal_ckpt = {
                    "busy": int(ckpt_row[0]),
                    "log": int(ckpt_row[1]),
                    "checkpointed": int(ckpt_row[2]),
                } if ckpt_row is not None else None

        elapsed = round(time.perf_counter() - t0, 3)
        if qc != ["ok"]:
            raise RuntimeError(f"PRAGMA quick_check failed for {label}: {qc}")
        if fk:
            raise RuntimeError(f"PRAGMA foreign_key_check failed for {label}: {len(fk)} violation(s)")
        if (not dry_run) and (wal_ckpt is None or wal_ckpt["busy"] != 0):
            raise RuntimeError(f"PRAGMA wal_checkpoint(TRUNCATE) busy!=0 for {label}: {wal_ckpt}")

        results[label] = {
            "exists": True,
            "path": str(db_path),
            "size_bytes": int(db_path.stat().st_size),
            "quick_check": qc[0],
            "foreign_key_errors": len(fk),
            "wal_checkpoint": wal_ckpt,
            "elapsed_seconds": elapsed,
        }

    return results


# ---------------------------------------------------------------------------
# End-to-End Orchestrator & CLI
# ---------------------------------------------------------------------------

def run_reconciliation(
    root: Path | str,
    *,
    dry_run: bool = False,
    require_all_dbs: bool = False,
) -> Dict[str, Any]:
    root_p = Path(root).resolve()
    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "root": str(root_p),
        "dry_run": bool(dry_run),
        "started_at": utcnow(),
    }
    report["sediment"] = reconcile_sediment(root_p, dry_run=dry_run)
    report["fifo_pnl"] = reconcile_fifo_pnl(root_p, dry_run=dry_run)
    report["trading_memory_calibration_and_ci"] = reconcile_trading_memory_calibration_and_ci(
        root_p, dry_run=dry_run
    )
    report["control_registry_and_state"] = reconcile_control_registry_and_state(
        root_p, dry_run=dry_run
    )
    report["discovery_schema"] = verify_discovery_additive_schema(root_p, dry_run=dry_run)
    report["integrity_and_wal"] = verify_all_databases_integrity(
        root_p, dry_run=dry_run, require_all_dbs=require_all_dbs
    )
    report["finished_at"] = utcnow()
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Idempotent QC Review database reconciliation, audit, and integrity verification."
    )
    parser.add_argument(
        "--root",
        type=str,
        default=str(REPO_ROOT),
        help="Workspace root containing database/, trading_control/, and Options_Trading_Campaign/.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit read-only without mutating any SQLite database.",
    )
    parser.add_argument(
        "--require-all-dbs",
        action="store_true",
        help="Fail if any of the 6 expected SQLite databases is missing.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full machine-readable JSON report to stdout.",
    )
    args = parser.parse_args(argv)

    report = run_reconciliation(
        Path(args.root),
        dry_run=bool(args.dry_run),
        require_all_dbs=bool(args.require_all_dbs),
    )

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        mode = "DRY-RUN" if report["dry_run"] else "LIVE-RECONCILE"
        print(f"=== QC DB Reconcile & Audit [{mode}] root={report['root']} ({report['elapsed_seconds']}s) ===")
        sed = report["sediment"]
        if not sed.get("skipped"):
            bp = sed["before_primary"]
            ap = sed.get("after_primary") or bp
            print(
                f"[1] Sediment: total={ap['total_outcomes']} valid={ap['valid_outcomes']} "
                f"verified={ap.get('verified_valid_outcomes', 0)} legacy_unverified={ap.get('legacy_unverified_outcomes', 0)} "
                f"quarantined={ap['quarantined_outcomes']} newly_q={sed.get('newly_quarantined_count', 0)} "
                f"newly_leg={sed.get('legacy_unverified_marked_count', 0)} reg_rewritten={sed.get('registry_rewritten')} "
                f"mirror_synced={sed.get('mirror_synced')} mirror_gen={ap['mirror_generation_id']} "
                f"last_cal={ap.get('last_calibrated_at')} before_invalid={bp['python_invariant_violations']} after_invalid={ap['python_invariant_violations']}"
            )
        fifo = report["fifo_pnl"]
        if not fifo.get("skipped"):
            of = fifo["options_fifo"]
            ef = fifo["equity_fifo"]
            print(
                f"[2] FIFO P&L: opt_orders={of['total_option_orders']} opt_execs={of['distinct_executions']} "
                f"opt_pnl={of['options_realized_pnl']} unresolved_opt={of['unresolved_option_contracts']} "
                f"opt_fees={fifo['recorded_option_fees_usd']} rows_updated={fifo.get('rows_updated', 0)} | "
                f"eq_pnl={ef['equity_execution_fifo_matched_pnl']} eq_unresolved_shares={ef['equity_unresolved_opening_shares']} "
                f"eq_unresolved_orders={ef['equity_unresolved_sell_orders']} eq_unresolved_execs={ef['equity_unresolved_sell_executions']} "
                f"eq_unresolved_insts={ef['equity_unresolved_instruments']} eq_complete={ef['equity_basis_complete']}"
            )
        tm = report["trading_memory_calibration_and_ci"]
        if not tm.get("skipped"):
            cal = tm.get("after_option_sim_calibration") or tm.get("before_option_sim_calibration") or {}
            ci = tm.get("after_ci_forecasts") or tm.get("before_ci_forecasts") or {}
            acr = tm.get("option_anchor_clock_repair") or {}
            cileg = tm.get("ci_legacy_classification") or {}
            print(
                f"[3] Trading Memory: post_fill_acks_cleared={acr.get('post_fill_acks_cleared', acr.get('would_clear_post_fill_acks', 0))} "
                f"opt_cal_updated={tm.get('option_sim_calibration_updated', False)} "
                f"fit={cal.get('fit_sample_count')}/{cal.get('total_closed_count')} mode={cal.get('calibration_mode')} | "
                f"ci total={ci.get('total')} by_status={ci.get('by_outcome_status')} "
                f"newly_legacy={cileg.get('newly_marked_legacy_scored', 0)} updates={tm.get('ci_outcome_status_updates')}"
            )
        ctrl = report["control_registry_and_state"]
        if not ctrl.get("skipped"):
            print(
                f"[4] Control Registry/State: options_breakout_v1_status={ctrl.get('options_breakout_v1_status')} "
                f"updated={ctrl.get('options_breakout_v1_updated')} manifest_matches={ctrl.get('manifest_matches_current_config')} "
                f"reauth_req={ctrl.get('reauthorization_required')} "
                f"legacy_sc_pruned={ctrl.get('legacy_source_cal_pruned', 0)} sc_updated={ctrl.get('source_calibration_updated', False)} "
                f"halt={ctrl.get('halt_after', ctrl.get('halt_before'))} "
                f"halt_reasons={ctrl.get('halt_reasons_after', ctrl.get('halt_reasons_before'))} "
                f"pilots_annotated={ctrl.get('pilots_annotated_this_run', ctrl.get('pilots_to_annotate'))}"
            )
        disc = report["discovery_schema"]
        if not disc.get("skipped"):
            bf = disc.get("ohlc_quality_backfill") or {}
            print(
                f"[5] Discovery Schema: bars_rows={disc.get('bars_row_count')} "
                f"upgraded={disc.get('schema_upgraded', False)} legacy_trigger_dropped={disc.get('legacy_trigger_dropped', False)} "
                f"ohlc_anomalous={bf.get('anomalous_count', disc.get('anomalous_bars_total', 0))} "
                f"ohlc_updated={bf.get('updated_count', 0)} remaining_unflagged={bf.get('remaining_unflagged_anomalous_bars', disc.get('anomalous_bars_unflagged', 0))}"
            )
        integ = report["integrity_and_wal"]
        ok_summary = [
            f"{k}:{v['quick_check']}/fk={v['foreign_key_errors']}/busy={(v['wal_checkpoint'] or {}).get('busy', 'ro')}"
            for k, v in integ.items()
            if v.get("exists")
        ]
        print(f"[6] Integrity & WAL: {', '.join(ok_summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
