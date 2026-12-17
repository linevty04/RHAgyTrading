"""Adversarial regression suite for 3rd-Party Review Cycle 1 Wave A (`r2-data-trust-ci`).

Covers Findings #9, #10, #11, #12, #13, #14, #15, #16, and Environment Parity (`osint_worker.py:471`)
strictly using hermetic `tmp_path` fixtures (ZERO touches to live `database/*.db`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OTC_DIR = ROOT / "Options_Trading_Campaign"
if str(OTC_DIR) not in sys.path:
    sys.path.insert(0, str(OTC_DIR))


# =============================================================================
# 1. Finding #9 (Medium - C06): Option lifecycle clocks & provenance audit
# =============================================================================


def test_f09_post_fill_ack_proxy_rejected_out_of_order_and_provenance_audit(tmp_path: Path):
    """Finding #9:
    - Never persist a post-fill `acked_ts > first_fill_ts` (e.g., broker `updated_at` +0.169s after fill).
    - Clear any previously persisted post-fill `acked_ts` when an earlier `first_fill_ts` arrives out of order.
    - Preserve true chronological timestamps when `first_fill_ts` arrives before `decision_ts`/`submitted_ts`/pre-fill `acked_ts`.
    - Leave derived/proxy acks NULL while tagging `clock_provenance_json` as `'derived_proxy'`.
    - `audit_anchor_clock_provenance` reports exact actual vs derived vs unknown proportions.
    """
    from trading_control.option_sim_tracker import (
        audit_anchor_clock_provenance,
        record_pretrade_option_anchor,
        update_option_anchor_clocks,
    )

    mem_db = tmp_path / "trading_memory.db"

    # Anchor 1: first_fill_ts arrives FIRST; out-of-order decision/submitted + post-fill updated_at ack arrive later
    a1 = record_pretrade_option_anchor(
        mem_db,
        contract_id="OPT_A1",
        symbol="SOFI",
        option_type="call",
        strike=15.0,
        expiration_date="2026-12-18",
        quantity=1,
        limit_price=1.20,
        order_id="ord-a1",
        entry_ts="2026-12-01T15:00:00.000+00:00",
        first_fill_ts="2026-12-01T15:00:01.000+00:00",
    )
    assert a1 is not None
    assert update_option_anchor_clocks(
        mem_db,
        order_id="ord-a1",
        decision_ts="2026-12-01T14:59:59.000+00:00",
        submitted_ts="2026-12-01T15:00:00.000+00:00",
        acked_ts="2026-12-01T15:00:01.169+00:00",  # +0.169s post-fill proxy -> MUST be rejected!
    ) is True

    # Anchor 2: post-fill updated_at ack arrives BEFORE first_fill_ts; later first_fill_ts MUST purge it!
    a2 = record_pretrade_option_anchor(
        mem_db,
        contract_id="OPT_A2",
        symbol="HOOD",
        option_type="call",
        strike=30.0,
        expiration_date="2026-12-18",
        quantity=1,
        limit_price=2.00,
        order_id="ord-a2",
        entry_ts="2026-12-01T15:05:00.000+00:00",
        decision_ts="2026-12-01T15:04:59.000+00:00",
        submitted_ts="2026-12-01T15:05:00.000+00:00",
        acked_ts="2026-12-01T15:05:02.500+00:00",
    )
    assert a2 is not None
    assert update_option_anchor_clocks(
        mem_db,
        order_id="ord-a2",
        first_fill_ts="2026-12-01T15:05:01.500+00:00",  # earlier than stored acked_ts!
        last_fill_ts="2026-12-01T15:05:03.000+00:00",
    ) is True

    # Anchor 3: genuine pre-fill acked_ts arrives and MUST NOT be clobbered by a later post-fill updated_at
    a3 = record_pretrade_option_anchor(
        mem_db,
        contract_id="OPT_A3",
        symbol="AAPL",
        option_type="call",
        strike=230.0,
        expiration_date="2026-12-18",
        quantity=1,
        limit_price=3.00,
        order_id="ord-a3",
        entry_ts="2026-12-01T15:10:00.000+00:00",
        decision_ts="2026-12-01T15:09:59.000+00:00",
        submitted_ts="2026-12-01T15:10:00.000+00:00",
        acked_ts="2026-12-01T15:10:00.250+00:00",
    )
    assert a3 is not None
    assert update_option_anchor_clocks(
        mem_db,
        order_id="ord-a3",
        acked_ts="2026-12-01T15:10:02.900+00:00",  # post-fill reconciliation updated_at
        first_fill_ts="2026-12-01T15:10:01.000+00:00",
    ) is True

    # Anchor 4: derived proxy ack explicitly flagged derived=True -> acked_ts stays NULL, tagged derived_proxy
    a4 = record_pretrade_option_anchor(
        mem_db,
        contract_id="OPT_A4",
        symbol="MSFT",
        option_type="put",
        strike=410.0,
        expiration_date="2026-12-18",
        quantity=1,
        limit_price=2.50,
        order_id="ord-a4",
        entry_ts="2026-12-01T15:15:00.000+00:00",
    )
    assert a4 is not None
    assert update_option_anchor_clocks(
        mem_db,
        order_id="ord-a4",
        acked_ts="2026-12-01T15:15:00.500+00:00",
        acked_derived=True,
    ) is True

    with closing(sqlite3.connect(str(mem_db))) as conn:
        conn.row_factory = sqlite3.Row
        rows = {r["order_id"]: dict(r) for r in conn.execute("SELECT * FROM option_sim_anchors").fetchall()}

    # Anchor 1 checks
    assert rows["ord-a1"]["decision_ts"] == "2026-12-01T14:59:59.000+00:00"
    assert rows["ord-a1"]["submitted_ts"] == "2026-12-01T15:00:00.000+00:00"
    assert rows["ord-a1"]["first_fill_ts"] == "2026-12-01T15:00:01.000+00:00"
    assert rows["ord-a1"]["acked_ts"] is None
    p1 = json.loads(rows["ord-a1"]["clock_provenance_json"])
    assert p1["acked_ts"]["derived"] is True
    assert p1["acked_ts"]["status"] == "rejected_post_fill"

    # Anchor 2 checks: previously stored post-fill ack was cleared to NULL
    assert rows["ord-a2"]["acked_ts"] is None
    assert rows["ord-a2"]["first_fill_ts"] == "2026-12-01T15:05:01.500+00:00"
    assert rows["ord-a2"]["last_fill_ts"] == "2026-12-01T15:05:03.000+00:00"

    # Anchor 3 checks: genuine pre-fill ack preserved intact
    assert rows["ord-a3"]["acked_ts"] == "2026-12-01T15:10:00.250+00:00"
    assert rows["ord-a3"]["first_fill_ts"] == "2026-12-01T15:10:01.000+00:00"

    # Anchor 4 checks: derived proxy ack left NULL, decision_ts left NULL (not fabricated from entry_ts!)
    assert rows["ord-a4"]["acked_ts"] is None
    assert rows["ord-a4"]["decision_ts"] is None
    p4 = json.loads(rows["ord-a4"]["clock_provenance_json"])
    assert p4["acked_ts"]["source"] == "derived_proxy"
    assert p4["submitted_ts"]["source"] == "derived_proxy"

    # Provenance ratio audit
    audit = audit_anchor_clock_provenance(mem_db)
    assert audit["total_anchors"] == 4
    assert audit["post_fill_ack_count"] == 0
    assert audit["clocks"]["decision_ts"]["actual_count"] == 3
    assert audit["clocks"]["decision_ts"]["unknown_count"] == 1
    assert audit["decision_ts_actual_ratio"] == pytest.approx(0.75)
    assert audit["clocks"]["submitted_ts"]["actual_count"] == 3
    assert audit["clocks"]["submitted_ts"]["derived_count"] == 1
    assert audit["submitted_ts_actual_ratio"] == pytest.approx(0.75)
    assert audit["clocks"]["acked_ts"]["actual_count"] == 1
    assert audit["clocks"]["acked_ts"]["derived_count"] == 3
    assert audit["acked_ts_actual_ratio"] == pytest.approx(0.25)
    assert audit["clocks"]["first_fill_ts"]["actual_count"] == 3
    assert audit["clocks"]["first_fill_ts"]["unknown_count"] == 1
    assert audit["first_fill_ts_actual_ratio"] == pytest.approx(0.75)


# =============================================================================
# 2. Finding #10 (High - H1/X04/R11): Source-trust vintage & neutral exclusion
# =============================================================================


def test_f10_neutral_plus_10pct_excluded_and_legacy_unsigned_separated(tmp_path: Path):
    """Finding #10:
    - A NEUTRAL story followed by a +10% stock rise MUST have signed_return=None and contribute ZERO
      to directional trust.
    - A directional story missing SPY benchmark MUST NOT enter benchmark-adjusted signed_return.
    - Legacy unsigned rows MUST NEVER mix into signed_benchmark_v2 via COALESCE(signed_return, net_return).
    """
    from trading_control.discovery_store import DiscoveryStore
    from trading_control.intelligence_worker import IntelligenceWorker

    store = DiscoveryStore(tmp_path / "discovery.db")
    pub = datetime(2026, 11, 10, 15, 0, 0, tzinfo=timezone.utc)
    d1, d2 = "2026-11-11T00:00:00Z", "2026-11-12T00:00:00Z"
    r1, r2 = "2026-11-11T21:05:00+00:00", "2026-11-12T21:05:00+00:00"
    d3, d4 = "2026-11-16T00:00:00Z", "2026-11-17T00:00:00Z"
    r3, r4 = "2026-11-16T21:05:00+00:00", "2026-11-17T21:05:00+00:00"

    store.upsert_bars([
        {"symbol": "SPY", "as_of": d1, "open": 500.0, "high": 502.0, "low": 498.0, "close": 500.0, "volume": 50_000_000, "received_at": r1},
        {"symbol": "SPY", "as_of": d2, "open": 500.0, "high": 502.0, "low": 498.0, "close": 500.0, "volume": 50_000_000, "received_at": r2},
        # NEUTSYM jumps +10% after a NEUTRAL story!
        {"symbol": "NEUTSYM", "as_of": d1, "open": 99.0, "high": 101.0, "low": 98.0, "close": 100.0, "volume": 1_000_000, "received_at": r1},
        {"symbol": "NEUTSYM", "as_of": d2, "open": 108.0, "high": 111.0, "low": 107.0, "close": 110.0, "volume": 1_000_000, "received_at": r2},
        # MIXSYM falls -3% after a BULLISH story -> signed benchmark return = -3.2%
        {"symbol": "MIXSYM", "as_of": d1, "open": 99.0, "high": 101.0, "low": 98.0, "close": 100.0, "volume": 1_000_000, "received_at": r1},
        {"symbol": "MIXSYM", "as_of": d2, "open": 96.0, "high": 98.0, "low": 95.0, "close": 97.0, "volume": 1_000_000, "received_at": r2},
        # UNBENCHSYM has bars on d3..d4 where SPY has NO bars (benchmark gap!)
        {"symbol": "UNBENCHSYM", "as_of": d3, "open": 50.0, "high": 51.0, "low": 49.0, "close": 50.0, "volume": 500_000, "received_at": r3},
        {"symbol": "UNBENCHSYM", "as_of": d4, "open": 54.0, "high": 56.0, "low": 53.0, "close": 55.0, "volume": 500_000, "received_at": r4},
    ])

    neut_id, _ = store.add_article({
        "title": "NEUTSYM announces routine board meeting schedule",
        "body": "Routine corporate notice with no directional catalyst.",
        "source": "neutral-only.com",
        "published_at": pub.isoformat(),
        "received_at": pub.isoformat(),
        "symbols": ["NEUTSYM"],
    })
    mix_id, _ = store.add_article({
        "title": "MIXSYM beats estimates and raises guidance",
        "body": "Bullish call that actually drops -3%.",
        "source": "mixed-source.com",
        "published_at": pub.isoformat(),
        "received_at": pub.isoformat(),
        "symbols": ["MIXSYM"],
    })
    unb_id, _ = store.add_article({
        "title": "UNBENCHSYM raises full year revenue outlook",
        "body": "Bullish call on dates without SPY benchmark.",
        "source": "unbench-source.com",
        "published_at": datetime(2026, 11, 15, 15, 0, 0, tzinfo=timezone.utc).isoformat(),
        "received_at": datetime(2026, 11, 15, 15, 0, 0, tzinfo=timezone.utc).isoformat(),
        "symbols": ["UNBENCHSYM"],
    })

    with store.transaction() as c:
        c.execute("UPDATE articles SET analysis=? WHERE id=?", (json.dumps({"direction": "unclear", "event_type": "news"}), neut_id))
        c.execute("UPDATE articles SET analysis=? WHERE id=?", (json.dumps({"direction": "positive", "event_type": "earnings"}), mix_id))
        c.execute("UPDATE articles SET analysis=? WHERE id=?", (json.dumps({"direction": "positive", "event_type": "earnings"}), unb_id))
        # Seed 50 legacy unsigned rows (+12% raw net_return) on both legacy-only.com and mixed-source.com
        for i in range(50):
            c.execute(
                "INSERT INTO source_outcomes (event_id, source, symbol, net_return, observed_at) VALUES (?, ?, ?, ?, ?)",
                (f"leg-only-{i}:AAPL", "legacy-only.com", "AAPL", 0.12, "2026-10-01T12:00:00+00:00"),
            )
            c.execute(
                "INSERT INTO source_outcomes (event_id, source, symbol, net_return, observed_at) VALUES (?, ?, ?, ?, ?)",
                (f"leg-mix-{i}:AAPL", "mixed-source.com", "AAPL", 0.12, "2026-10-01T12:00:00+00:00"),
            )

    worker = object.__new__(IntelligenceWorker)
    worker.store = store
    worker.ledger = store
    added = worker.outcomes(now_utc=datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc))
    assert added == 3

    with store.connect() as c:
        neut_row = dict(c.execute("SELECT * FROM source_outcomes WHERE event_id=?", (f"{neut_id}:NEUTSYM",)).fetchone())
        unb_row = dict(c.execute("SELECT * FROM source_outcomes WHERE event_id=?", (f"{unb_id}:UNBENCHSYM",)).fetchone())
        mix_row = dict(c.execute("SELECT * FROM source_outcomes WHERE event_id=?", (f"{mix_id}:MIXSYM",)).fetchone())

    # NEUTRAL +10% MUST have signed_return=None and direction=0
    assert neut_row["direction"] == 0.0
    assert neut_row["direction_label"] == "NEUTRAL"
    assert neut_row["signed_return"] is None
    assert neut_row["outcome_vintage"] == "neutral_excluded"

    # Unbenchmarked bullish row keeps signed_raw_return distinct and leaves benchmark-adjusted signed_return=None
    assert unb_row["direction"] == 1.0
    assert unb_row["benchmark_available"] == 0
    assert unb_row["signed_return"] is None
    assert unb_row["signed_raw_return"] == pytest.approx(0.098, abs=1e-6)
    assert unb_row["outcome_vintage"] == "signed_unbenchmarked_v2"

    # Verified bullish benchmark-adjusted row
    assert mix_row["signed_return"] == pytest.approx(-0.032, abs=1e-6)
    assert mix_row["outcome_vintage"] == "signed_benchmark_v2"

    cal = store.get("source_calibration")
    cal_map = {r["source"]: r for r in cal["sources"]}

    # Neutral +10% contributes ZERO to directional trust!
    assert cal_map["neutral-only.com"]["samples"] == 0
    assert cal_map["neutral-only.com"]["eligible_directional_samples"] == 0
    assert cal_map["neutral-only.com"]["neutral_excluded_samples"] == 1
    assert cal_map["neutral-only.com"]["mean_signed_return"] is None
    assert cal_map["neutral-only.com"]["mean_return"] is None

    # Unbenchmarked directional row contributes ZERO to benchmark-adjusted signed trust!
    assert cal_map["unbench-source.com"]["samples"] == 0
    assert cal_map["unbench-source.com"]["directional_unbenchmarked_samples"] == 1
    assert cal_map["unbench-source.com"]["mean_signed_return"] is None
    assert cal_map["unbench-source.com"]["mean_signed_raw_return"] == pytest.approx(0.098, abs=1e-6)

    # Legacy-only source NEVER enters signed benchmark-adjusted trust!
    assert cal_map["legacy-only.com"]["samples"] == 0
    assert cal_map["legacy-only.com"]["mean_signed_return"] is None
    assert cal_map["legacy-only.com"]["legacy_unsigned_samples"] == 50
    assert cal_map["legacy-only.com"]["legacy_unsigned_mean_return"] == pytest.approx(0.12, abs=1e-6)

    # Mixed source reflects ONLY its 1 verified signed_benchmark_v2 row (-0.032), NEVER polluted by 50 legacy +0.12 rows!
    assert cal_map["mixed-source.com"]["samples"] == 1
    assert cal_map["mixed-source.com"]["eligible_directional_samples"] == 1
    assert cal_map["mixed-source.com"]["legacy_unsigned_samples"] == 50
    assert cal_map["mixed-source.com"]["mean_signed_return"] == pytest.approx(-0.032, abs=1e-6)
    assert cal_map["mixed-source.com"]["mean_return"] == pytest.approx(-0.032, abs=1e-6)


# =============================================================================
# 3. Finding #11 (High - H1/R4): Bar receipt-time availability & KLAR OHLC quality
# =============================================================================


def test_f11_nov30_late_receipt_rejected_and_revision_selection_and_klar_ohlc(tmp_path: Path):
    """Finding #11:
    - Nov 30 bar whose first_seen_at is Dec 1 (revised Dec 2) MUST return False for a Nov 30 21:01 UTC decision.
    - Selecting history_as_of picks the last permissible revision by receipt time (no hindsight from Dec 2).
    - KLAR Sep 10, 2025 anomaly (open $40 < low $45.21, stored bar_quality_ok=1, first_seen_at=NULL)
      is detected dynamically on consumption AND flagged by `backfill_bar_ohlc_quality`, and NEVER
      consumed by `IntelligenceWorker.outcomes()`.
    """
    from trading_control.discovery_store import (
        DiscoveryStore,
        backfill_bar_ohlc_quality,
        bar_available_for_decision,
    )
    from trading_control.intelligence_worker import IntelligenceWorker

    store = DiscoveryStore(tmp_path / "discovery.db")

    # 1. Late-arriving Nov 30 bar first received Dec 1, revised Dec 2
    store.upsert_bars([{
        "symbol": "LATE",
        "as_of": "2026-11-30T00:00:00Z",
        "open": 100.0, "high": 105.0, "low": 99.0, "close": 104.0,
        "volume": 1_000_000,
        "first_seen_at": "2026-12-01T02:00:00+00:00",
        "received_at": "2026-12-01T02:00:00+00:00",
    }])
    store.upsert_bars([{
        "symbol": "LATE",
        "as_of": "2026-11-30T00:00:00Z",
        "open": 100.0, "high": 106.0, "low": 99.0, "close": 105.5,
        "volume": 1_050_000,
        "received_at": "2026-12-02T02:00:00+00:00",
    }])

    late_latest = store.history("LATE")[0]
    assert late_latest["first_seen_at"] == "2026-12-01T02:00:00+00:00"
    assert late_latest["received_at"] == "2026-12-02T02:00:00+00:00"
    # Exact 3rd-party counterexample: Nov 30 21:01 UTC decision MUST reject Dec 1-received Nov 30 bar!
    assert bar_available_for_decision(late_latest, "2026-11-30T21:01:00+00:00") is False
    assert store.history_as_of("LATE", "2026-11-30T21:01:00+00:00") == []

    # At Dec 1 15:00 UTC -> MUST see rev 1 (close=104.0), NOT hindsight-leaked Dec 2 rev 2 (105.5)!
    as_of_dec1 = store.history_as_of("LATE", "2026-12-01T15:00:00+00:00")
    assert len(as_of_dec1) == 1
    assert as_of_dec1[0]["revision"] == 1
    assert as_of_dec1[0]["close"] == pytest.approx(104.0)

    # At Dec 2 15:00 UTC -> sees rev 2 (close=105.5)
    as_of_dec2 = store.history_as_of("LATE", "2026-12-02T15:00:00+00:00")
    assert len(as_of_dec2) == 1
    assert as_of_dec2[0]["revision"] == 2
    assert as_of_dec2[0]["close"] == pytest.approx(105.5)

    # Timely Nov 30 bar received at 21:00:30 UTC IS available at 21:01 UTC
    store.upsert_bars([{
        "symbol": "TIMELY",
        "as_of": "2026-11-30T00:00:00Z",
        "open": 50.0, "high": 52.0, "low": 49.5, "close": 51.0,
        "volume": 500_000,
        "first_seen_at": "2026-11-30T21:00:30+00:00",
        "received_at": "2026-11-30T21:00:30+00:00",
    }])
    timely_as_of = store.history_as_of("TIMELY", "2026-11-30T21:01:00+00:00")
    assert len(timely_as_of) == 1
    assert timely_as_of[0]["is_vintage_known"] is True
    assert timely_as_of[0]["vintage_verified"] is True

    # 2. Seed exact KLAR Sep 10, 2025 anomaly via raw SQL with migrated bar_quality_ok=1 and NULL first_seen_at
    with store.transaction() as c:
        c.execute(
            """
            INSERT INTO bars (symbol, as_of, close, volume, received_at, open, high, low,
                              first_seen_at, revision, bar_quality_ok, quality_flags, session_available_at)
            VALUES ('KLAR', '2025-09-10T00:00:00Z', 48.0, 2000000, '2025-09-10T21:05:00+00:00',
                    40.0, 52.0, 45.21, NULL, 1, 1, '', '2025-09-10T20:00:00+00:00')
            """
        )
        # Valid next-day KLAR bar so only 1 valid bar follows an article on Sep 9
        c.execute(
            """
            INSERT INTO bars (symbol, as_of, close, volume, received_at, open, high, low,
                              first_seen_at, revision, bar_quality_ok, quality_flags, session_available_at)
            VALUES ('KLAR', '2025-09-11T00:00:00Z', 50.0, 2000000, '2025-09-11T21:05:00+00:00',
                    48.5, 51.0, 48.0, '2025-09-11T21:05:00+00:00', 1, 1, '', '2025-09-11T20:00:00+00:00')
            """
        )
        # Valid unknown-vintage bar (OHLC valid, first_seen_at IS NULL) -> kept distinct from verified-good!
        c.execute(
            """
            INSERT INTO bars (symbol, as_of, close, volume, received_at, open, high, low,
                              first_seen_at, revision, bar_quality_ok, quality_flags, session_available_at)
            VALUES ('UNKV', '2025-09-10T00:00:00Z', 20.0, 100000, '2025-09-10T21:05:00+00:00',
                    19.5, 20.5, 19.0, NULL, 1, 1, '', '2025-09-10T20:00:00+00:00')
            """
        )

    # Unknown vintage MUST stay distinct from verified-good
    unk_row = store.history("UNKV")[0]
    assert unk_row["is_vintage_known"] is False
    assert unk_row["vintage_verified"] is False
    assert unk_row["vintage_status"] == "unknown_vintage"

    # Even BEFORE backfill, dynamic consumption checks catch KLAR open $40 < low $45.21!
    klar_raw = store.history("KLAR", require_quality_ok=False)
    assert klar_raw[0]["bar_quality_ok"] == 0
    assert "open_below_low" in klar_raw[0]["quality_flags"]
    klar_clean = store.history("KLAR", require_quality_ok=True)
    assert [r["as_of"] for r in klar_clean] == ["2025-09-11T00:00:00Z"]
    klar_as_of = store.history_as_of("KLAR", "2025-09-12T00:00:00+00:00")
    assert [r["as_of"] for r in klar_as_of] == ["2025-09-11T00:00:00Z"]

    # IntelligenceWorker.outcomes() MUST skip KLAR's anomalous bar (so < 2 valid bars -> 0 outcomes graded!)
    klar_art_id, _ = store.add_article({
        "title": "KLAR beats expectations on IPO debut",
        "body": "Strong revenue growth",
        "source": "reuters.com",
        "published_at": "2025-09-09T14:00:00+00:00",
        "received_at": "2025-09-09T14:00:00+00:00",
        "symbols": ["KLAR"],
    })
    with store.transaction() as c:
        c.execute("UPDATE articles SET analysis=? WHERE id=?", (json.dumps({"direction": "positive"}), klar_art_id))
    iw = object.__new__(IntelligenceWorker)
    iw.store = store
    iw.ledger = store
    assert iw.outcomes(now_utc=datetime(2025, 9, 15, 0, 0, 0, tzinfo=timezone.utc)) == 0

    # Backfill SQL helper flags KLAR in DB and is idempotent on 2nd run
    bf1 = backfill_bar_ohlc_quality(store)
    assert bf1["anomalous_count"] == 1
    assert bf1["updated_count"] == 1
    assert bf1["unknown_vintage_count"] >= 1
    assert bf1["verified_good_count"] >= 2
    bf2 = backfill_bar_ohlc_quality(store)
    assert bf2["anomalous_count"] == 1
    assert bf2["updated_count"] == 0


# =============================================================================
# 4. Finding #12 (High - X01/H2/H3): Sediment provenance, 0.000051 precision & 0-write Pass-2
# =============================================================================


def test_f12_wulf_bac_post_grading_000051_precision_legacy_exclusion_and_news_worker(tmp_path: Path):
    """Finding #12:
    - WULF (+76.18s) and BAC (+75.44s) post-grading quotes (and post-grading outcome_receipt_ts)
      are rejected/quarantined as `'outcome_quote_after_grading'`.
    - Tightened `PRICE_RETURN_TOLERANCE == 0.000051` catches >0.51 bp discrepancies (e.g. 0.0002)
      that previously slipped past 0.0005, while admitting honest 4-decimal rounding.
    - Legacy untraceable outcomes missing `outcome_quote_ts` / `baseline_quote_ts` / `price_source`
      are separated as `'legacy_unverified_endpoint'` (`verified_endpoint=0`), preserved for audit,
      and excluded from verified source trust calibration.
    - `NewsWorker._point_in_time_spot_detail` NEVER returns quotes observed or received after `now_dt`.
    """
    from feed_sediment_calibrator import (
        PRICE_RETURN_TOLERANCE,
        FeedSedimentCalibrator,
        RetroactiveOutcome,
        WRITER_VERSION,
        validate_outcome_invariants,
    )
    from trading_control.discovery_store import DiscoveryStore
    from trading_control.news_worker import NewsWorker

    assert PRICE_RETURN_TOLERANCE == pytest.approx(0.000051, abs=1e-9)

    db_path = tmp_path / "sediment.db"
    cal = FeedSedimentCalibrator(db_path=str(db_path), auto_sync_mirror=False)

    # 1. Exact WULF (+76.18s) and BAC (+75.44s) post-grading counterexamples
    ing_t = "2026-11-30T14:00:00+00:00"
    eval_t = "2026-12-01T14:05:00+00:00"
    wulf_qts = (datetime.fromisoformat(eval_t) + timedelta(seconds=76.18)).isoformat()
    bac_qts = (datetime.fromisoformat(eval_t) + timedelta(seconds=75.44)).isoformat()

    ok_w, r_w = validate_outcome_invariants(
        ingested_at=ing_t, horizon_hours=24, evaluated_at=eval_t,
        baseline_spot=5.00, realized_spot=5.20, price_return_pct=0.04,
        predicted_direction="BULLISH", directional_result="HIT",
        baseline_quote_ts=ing_t, outcome_quote_ts=wulf_qts, price_source="observed_quote_jsonl",
    )
    assert ok_w is False and r_w == "outcome_quote_after_grading"

    ok_b, r_b = validate_outcome_invariants(
        ingested_at=ing_t, horizon_hours=24, evaluated_at=eval_t,
        baseline_spot=40.00, realized_spot=41.20, price_return_pct=0.03,
        predicted_direction="BULLISH", directional_result="HIT",
        baseline_quote_ts=ing_t, outcome_quote_ts=bac_qts, price_source="observed_quote_jsonl",
    )
    assert ok_b is False and r_b == "outcome_quote_after_grading"

    # Also catch outcome_receipt_ts > evaluated_at even when outcome_quote_ts <= evaluated_at!
    ok_rec, r_rec = validate_outcome_invariants(
        ingested_at=ing_t, horizon_hours=24, evaluated_at=eval_t,
        baseline_spot=40.00, realized_spot=41.20, price_return_pct=0.03,
        predicted_direction="BULLISH", directional_result="HIT",
        baseline_quote_ts=ing_t,
        outcome_quote_ts="2026-12-01T14:04:00+00:00",
        outcome_receipt_ts="2026-12-01T14:05:12+00:00",
        price_source="observed_quote_jsonl",
    )
    assert ok_rec is False and r_rec == "outcome_quote_after_grading"

    # 2. Seed DB with: WULF post-grading, 0.0002 arithmetic discrepancy (>0.000051!), 5 legacy untraceable rows, and 4 verified rows
    it_wulf = cal.record_feed_item("WULF", "postgrade.com", "WULF post-grading quote", 0.8, 5.0, published_at=ing_t, ingested_at=ing_t, baseline_quote_ts=ing_t, baseline_receipt_ts=ing_t, price_source="observed_quote_jsonl")
    it_prec = cal.record_feed_item("NVDA", "sloppymath.com", "NVDA 2bp discrepancy", 0.8, 100.0, published_at=ing_t, ingested_at=ing_t, baseline_quote_ts=ing_t, baseline_receipt_ts=ing_t, price_source="observed_quote_jsonl")
    cal.db.insert_retroactive_outcome(RetroactiveOutcome(
        item_id=it_wulf.item_id, horizon_hours=24, evaluated_at=eval_t,
        realized_spot=5.20, price_return_pct=0.04, directional_result="HIT",
        magnitude_error=0.01, brier_score=0.04,
        baseline_quote_ts=ing_t, baseline_receipt_ts=ing_t,
        outcome_quote_ts=wulf_qts, outcome_receipt_ts=wulf_qts,
        price_source="observed_quote_jsonl", writer_version=WRITER_VERSION,
    ))
    # True return = (103.00 / 100.00) - 1 = 0.0300; stored = 0.0302 (diff = 0.0002 > 0.000051, would have passed old 0.0005!)
    cal.db.insert_retroactive_outcome(RetroactiveOutcome(
        item_id=it_prec.item_id, horizon_hours=24, evaluated_at=eval_t,
        realized_spot=103.00, price_return_pct=0.0302, directional_result="HIT",
        magnitude_error=0.01, brier_score=0.04,
        baseline_quote_ts=ing_t, baseline_receipt_ts=ing_t,
        outcome_quote_ts="2026-12-01T14:04:00+00:00", outcome_receipt_ts="2026-12-01T14:04:01+00:00",
        price_source="observed_quote_jsonl", writer_version=WRITER_VERSION,
    ))

    # 5 untraceable legacy rows lacking outcome_quote_ts / baseline_quote_ts / price_source
    with sqlite3.connect(str(db_path)) as conn:
        for i in range(5):
            iid = f"legacy-unver-{i}"
            i_ts = f"2026-10-0{i + 1}T14:00:00+00:00"
            e_ts = f"2026-10-0{i + 2}T14:05:00+00:00"
            conn.execute(
                "INSERT INTO feed_sediment (item_id, ticker, source_domain, headline, published_at, ingested_at, "
                "sentiment_score, predicted_direction, initial_confidence, baseline_spot, applied_trust_weight, metadata_json) "
                "VALUES (?, 'AMD', 'legacywire.com', ?, ?, ?, 0.8, 'BULLISH', 0.7, 100.0, 1.0, '{}')",
                (iid, f"Legacy headline {i}", i_ts, i_ts),
            )
            conn.execute(
                "INSERT INTO retroactive_outcomes (item_id, horizon_hours, evaluated_at, realized_spot, price_return_pct, "
                "directional_result, magnitude_error, brier_score, is_statistically_significant, outcome_status) "
                "VALUES (?, 24, ?, 105.0, 0.05, 'HIT', 0.01, 0.04, 1, 'VALID')",
                (iid, e_ts),
            )
        conn.commit()

    # 4 genuinely verified on-time outcomes (testing honest 4-decimal rounding: 103.1234/100.0123 - 1 = 0.03110717 -> 0.0311, diff=7.17e-6 <= 0.000051!)
    for i in range(4):
        i_ts = f"2026-11-0{i + 1}T14:00:00+00:00"
        q_ts = f"2026-11-0{i + 2}T14:01:00+00:00"
        e_ts = f"2026-11-0{i + 2}T14:05:00+00:00"
        it = cal.record_feed_item(
            "MSFT", "verifiedwire.com", f"Verified story {i}", 0.8, 100.0123,
            published_at=i_ts, ingested_at=i_ts, baseline_quote_ts=i_ts, baseline_receipt_ts=i_ts,
            price_source="observed_quote_jsonl",
        )
        cal.db.insert_retroactive_outcome(RetroactiveOutcome(
            item_id=it.item_id, horizon_hours=24, evaluated_at=e_ts,
            realized_spot=103.1234, price_return_pct=0.0311, directional_result="HIT",
            magnitude_error=0.01, brier_score=0.04,
            baseline_quote_ts=i_ts, baseline_receipt_ts=i_ts,
            outcome_quote_ts=q_ts, outcome_receipt_ts=q_ts,
            price_source="observed_quote_jsonl", writer_version=WRITER_VERSION,
        ))

    q_rep = cal.quarantine_invalid_outcomes()
    assert q_rep["by_reason"]["outcome_quote_after_grading"] == 1
    assert q_rep["by_reason"]["arithmetic_return_mismatch"] == 1
    assert q_rep["quarantined_count"] == 2
    assert q_rep["legacy_unverified_count"] == 5
    assert q_rep["verified_valid_count"] == 4

    # Verify untraceable legacy rows were preserved (NOT deleted) with separate status & verified_endpoint=0
    with sqlite3.connect(str(db_path)) as conn:
        leg_rows = conn.execute(
            "SELECT outcome_status, verified_endpoint FROM retroactive_outcomes WHERE item_id LIKE 'legacy-unver-%'"
        ).fetchall()
    assert len(leg_rows) == 5
    assert all(st == "legacy_unverified_endpoint" and ve == 0 for st, ve in leg_rows)

    profs = {p.source_domain: p for p in cal.calibrate_source_weights(auto_quarantine=True)}
    assert profs["postgrade.com"].sample_count == 0
    assert profs["sloppymath.com"].sample_count == 0
    assert profs["legacywire.com"].sample_count == 0
    assert profs["legacywire.com"].verified_samples == 0
    assert profs["legacywire.com"].legacy_unverified_samples == 5
    assert profs["verifiedwire.com"].sample_count == 4
    assert profs["verifiedwire.com"].verified_samples == 4
    assert profs["verifiedwire.com"].legacy_unverified_samples == 0

    # 3. Live assessment via retroactively_assess_outcomes rejects a post-grading quote from quote_lookup_func
    it_bac = cal.record_feed_item("BAC", "bacwire.com", "BAC live post-grading check", 0.8, 40.0, published_at=ing_t, ingested_at=ing_t, baseline_quote_ts=ing_t, baseline_receipt_ts=ing_t, price_source="observed_quote_jsonl")
    out_bac = cal.retroactively_assess_outcomes(
        horizon_hours=24,
        quote_lookup_func=lambda s, ts, h: {"spot": 41.20, "quote_ts": bac_qts, "receipt_ts": bac_qts, "price_source": "observed_quote_jsonl"},
        now_utc_dt=datetime.fromisoformat(eval_t),
    )
    assert out_bac == []
    with sqlite3.connect(str(db_path)) as conn:
        q_bac = conn.execute("SELECT outcome_status, quarantine_reason FROM retroactive_outcomes WHERE item_id=?", (it_bac.item_id,)).fetchone()
    assert q_bac == ("QUARANTINED", "outcome_quote_after_grading")

    # 4. NewsWorker._point_in_time_spot_detail NEVER returns a quote observed or received after now_dt!
    nw_root = tmp_path / "nw_root"
    q_dir = nw_root / "database" / "observed" / "quotes" / "2026-12"
    q_dir.mkdir(parents=True, exist_ok=True)
    (q_dir / "2026-12-01.jsonl").write_text(
        "\n".join([
            json.dumps({
                "symbol": "WULF", "source": "robinhood", "synthetic": False,
                "observed_at": "2026-12-01T14:06:16+00:00",  # +76s AFTER eval_t!
                "received_at": "2026-12-01T14:06:17+00:00",
                "bid": 5.19, "ask": 5.21, "last": 5.20,
            }),
            json.dumps({
                "symbol": "ONTIME", "source": "robinhood", "synthetic": False,
                "observed_at": "2026-12-01T14:02:00+00:00",
                "received_at": "2026-12-01T14:02:01+00:00",
                "bid": 19.99, "ask": 20.01, "last": 20.00,
            }),
        ]) + "\n",
        encoding="utf-8",
    )
    nw = object.__new__(NewsWorker)
    nw.root = nw_root
    nw.store = DiscoveryStore(nw_root / "database" / "discovery.db")

    assert nw._point_in_time_spot_detail("WULF", ing_t, 24.0, now_dt=datetime.fromisoformat(eval_t)) is None
    ontime_det = nw._point_in_time_spot_detail("ONTIME", ing_t, 24.0, now_dt=datetime.fromisoformat(eval_t))
    assert ontime_det is not None
    assert ontime_det["spot"] == pytest.approx(20.0)
    assert ontime_det["quote_ts"] == "2026-12-01T14:02:00+00:00"
    assert ontime_det["receipt_ts"] == "2026-12-01T14:02:01+00:00"


def test_f12_true_zero_write_noop_idempotency_on_pass_2(tmp_path: Path):
    """Finding #12 Idempotency: Pass 2 on an unchanged DB performs 0 writes (primary & mirror
    byte-for-byte identical, mirror_generation_id unchanged, last_calibrated_at unchanged)."""
    from feed_sediment_calibrator import FeedSedimentCalibrator, RetroactiveOutcome, WRITER_VERSION

    primary = tmp_path / "primary_sediment.db"
    mirror = tmp_path / "mirror_sediment.db"

    cal1 = FeedSedimentCalibrator(db_path=str(primary), mirror_path=str(mirror), auto_sync_mirror=False)
    for i in range(4):
        i_ts = f"2026-11-0{i + 1}T14:00:00+00:00"
        q_ts = f"2026-11-0{i + 2}T14:01:00+00:00"
        e_ts = f"2026-11-0{i + 2}T14:05:00+00:00"
        it = cal1.record_feed_item(
            "AAPL", "reuters.com", f"Idem headline {i}", 0.8, 200.0,
            published_at=i_ts, ingested_at=i_ts, baseline_quote_ts=i_ts, baseline_receipt_ts=i_ts,
            price_source="observed_quote_jsonl",
        )
        cal1.db.insert_retroactive_outcome(RetroactiveOutcome(
            item_id=it.item_id, horizon_hours=24, evaluated_at=e_ts,
            realized_spot=206.0, price_return_pct=0.03, directional_result="HIT",
            magnitude_error=0.0, brier_score=0.04,
            baseline_quote_ts=i_ts, baseline_receipt_ts=i_ts,
            outcome_quote_ts=q_ts, outcome_receipt_ts=q_ts,
            price_source="observed_quote_jsonl", writer_version=WRITER_VERSION,
        ))

    # Pass 1
    rep1 = cal1.quarantine_invalid_outcomes()
    profs1 = cal1.calibrate_source_weights(auto_quarantine=True)
    sync1 = cal1.sync_mirror(force=False)
    assert sync1["synced"] is True
    assert sync1["generation_id"] == 1
    ts_map_1 = {p.source_domain: p.last_calibrated_at for p in profs1}
    prim_hash_1 = hashlib.sha256(primary.read_bytes()).hexdigest()
    mir_hash_1 = hashlib.sha256(mirror.read_bytes()).hexdigest()

    time.sleep(0.05)  # Ensure wall clock ticks forward so any accidental write would change timestamp

    # Pass 2 with a brand-new instance!
    cal2 = FeedSedimentCalibrator(db_path=str(primary), mirror_path=str(mirror), auto_sync_mirror=False)
    rep2 = cal2.quarantine_invalid_outcomes()
    assert rep2["newly_quarantined_count"] == 0
    assert rep2["rows_updated"] == 0
    profs2 = cal2.calibrate_source_weights(auto_quarantine=True)
    assert getattr(cal2, "_last_calibration_noop", False) is True
    sync2 = cal2.sync_mirror(force=False)
    assert sync2["synced"] is False
    assert sync2["reason"] == "clean"
    assert sync2["generation_id"] == 1
    assert cal2.get_mirror_generation_id() == 1

    ts_map_2 = {p.source_domain: p.last_calibrated_at for p in profs2}
    assert ts_map_2 == ts_map_1
    assert hashlib.sha256(primary.read_bytes()).hexdigest() == prim_hash_1
    assert hashlib.sha256(mirror.read_bytes()).hexdigest() == mir_hash_1


# =============================================================================
# 5. Finding #13 (High - R5/R6): CI grading marks & horizon contract separation
# =============================================================================


def test_f13_untimestamped_1601_and_afterhours_2329_spots_rejected_both_graders(tmp_path: Path):
    """Finding #13:
    - An untimestamped spot supplied at 16:01 UTC MUST NOT grade a 16:00 UTC intraday target.
    - A spot explicitly timestamped 16:01 UTC (future mark) MUST NOT grade a 16:00 UTC intraday target.
    - An after-hours 23:29 UTC spot (149m late) MUST NOT grade a 21:00 UTC regular-close daily target.
    - Verified in BOTH `ci_foundation_engine.grade_matured_forecasts` AND `CIFoundationWorker._grade_matured_forecasts_fallback`.
    """
    from trading_control import ci_foundation_engine as cfe
    from trading_control.ci_foundation_worker import CIFoundationWorker

    q9 = json.dumps([98.0, 98.5, 99.0, 99.5, 100.0, 100.5, 101.0, 101.5, 102.0])

    def _seed_db(db_p: Path):
        cfe.ensure_ci_tables(db_p)
        with closing(sqlite3.connect(str(db_p))) as conn:
            conn.executemany(
                """
                INSERT INTO ci_forecasts(
                    forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                    origin_ts, target_due_ts, target_session_date, template_id, origin_spot,
                    raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                    outcome_status, checkpoint_sha256, horizon_contract_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'T4', 100.0, ?, ?, '{}', 'pending', 'ckpt_v2', ?)
                """,
                [
                    # 16:00 UTC intraday targets
                    ("f_unt", "UNT", "intraday_30m", 6, 300, "2026-12-01T15:30:00+00:00", "2026-12-01T16:00:00+00:00", "2026-12-01", q9, q9, cfe.CI_HORIZON_CONTRACT_VERSION),
                    ("f_fut", "FUT", "intraday_30m", 6, 300, "2026-12-01T15:30:00+00:00", "2026-12-01T16:00:00+00:00", "2026-12-01", q9, q9, cfe.CI_HORIZON_CONTRACT_VERSION),
                    ("f_ok_i", "OKI", "intraday_30m", 6, 300, "2026-12-01T15:30:00+00:00", "2026-12-01T16:00:00+00:00", "2026-12-01", q9, q9, cfe.CI_HORIZON_CONTRACT_VERSION),
                    # 21:00 UTC (16:00 EST) daily_5d targets (origin Nov 23 -> 5 NYSE sessions skipping Thanksgiving = Dec 1!)
                    ("f_ah_d", "AHD", "daily_5d", 5, 86400, "2026-11-23T21:00:00+00:00", "2026-12-01T21:00:00+00:00", "2026-12-01", q9, q9, cfe.CI_HORIZON_CONTRACT_VERSION),
                    ("f_ok_d", "OKD", "daily_5d", 5, 86400, "2026-11-23T21:00:00+00:00", "2026-12-01T21:00:00+00:00", "2026-12-01", q9, q9, cfe.CI_HORIZON_CONTRACT_VERSION),
                ],
            )
            conn.commit()

    # Path A: Engine grader (`grade_matured_forecasts`)
    db_eng = tmp_path / "eng_mem.db"
    _seed_db(db_eng)
    # Intraday check at 16:01 UTC
    cfe.grade_matured_forecasts(
        mem_db_path=db_eng,
        spots={"UNT": 101.0, "FUT": 101.0, "OKI": 101.0},
        spot_timestamps={
            # UNT intentionally omitted (untimestamped!)
            "FUT": "2026-12-01T16:01:00+00:00",  # 60s AFTER maturity!
            "OKI": "2026-12-01T15:59:30+00:00",  # causal <= maturity, within 90s!
        },
        now_utc=datetime(2026, 12, 1, 16, 1, 0, tzinfo=timezone.utc),
    )
    # Daily check at 23:29 UTC (149 minutes after 21:00 UTC regular close!)
    cfe.grade_matured_forecasts(
        mem_db_path=db_eng,
        spots={"AHD": 105.0, "OKD": 102.0},
        spot_timestamps={
            "AHD": "2026-12-01T23:29:00+00:00",  # After-hours 149m late -> MUST BE REJECTED!
            "OKD": "2026-12-01T20:59:30+00:00",  # Within 2m of regular close -> ACCEPTED!
        },
        daily_bars={
            # Even if an after-hours 23:29 timestamped mark is passed in daily_bars, MUST reject!
            "AHD": [{"as_of": "2026-12-01T23:29:00+00:00", "close": 105.0}],
        },
        now_utc=datetime(2026, 12, 1, 23, 29, 0, tzinfo=timezone.utc),
    )

    with closing(sqlite3.connect(str(db_eng))) as conn:
        conn.row_factory = sqlite3.Row
        eng_rows = {r["symbol"]: dict(r) for r in conn.execute("SELECT * FROM ci_forecasts").fetchall()}

    assert eng_rows["UNT"]["outcome_status"] == "pending" and eng_rows["UNT"]["realized_spot"] is None
    assert eng_rows["FUT"]["outcome_status"] == "pending" and eng_rows["FUT"]["realized_spot"] is None
    assert eng_rows["OKI"]["outcome_status"] == "scored" and eng_rows["OKI"]["matched_mark_ts"] == "2026-12-01T15:59:30+00:00"
    assert eng_rows["AHD"]["outcome_status"] == "pending" and eng_rows["AHD"]["realized_spot"] is None
    assert eng_rows["OKD"]["outcome_status"] == "scored" and eng_rows["OKD"]["matched_mark_ts"] == "2026-12-01T20:59:30+00:00"

    # Path B: Worker fallback grader (`CIFoundationWorker._grade_matured_forecasts_fallback`)
    db_wrk = tmp_path / "wrk_mem.db"
    _seed_db(db_wrk)
    wrk = object.__new__(CIFoundationWorker)
    wrk._last_spot_timestamps = {}
    wrk._grade_matured_forecasts_fallback(
        db_wrk, cfe,
        spots={"UNT": 101.0, "FUT": 101.0, "OKI": 101.0},
        daily_bars={}, intraday_bars={},
        spot_timestamps={"FUT": "2026-12-01T16:01:00+00:00", "OKI": "2026-12-01T15:59:30+00:00"},
        now_utc=datetime(2026, 12, 1, 16, 1, 0, tzinfo=timezone.utc),
    )
    wrk._grade_matured_forecasts_fallback(
        db_wrk, cfe,
        spots={"AHD": 105.0, "OKD": 102.0},
        daily_bars={"AHD": [{"as_of": "2026-12-01T23:29:00+00:00", "close": 105.0}]},
        intraday_bars={},
        spot_timestamps={"AHD": "2026-12-01T23:29:00+00:00", "OKD": "2026-12-01T20:59:30+00:00"},
        now_utc=datetime(2026, 12, 1, 23, 29, 0, tzinfo=timezone.utc),
    )

    with closing(sqlite3.connect(str(db_wrk))) as conn:
        conn.row_factory = sqlite3.Row
        wrk_rows = {r["symbol"]: dict(r) for r in conn.execute("SELECT * FROM ci_forecasts").fetchall()}

    assert wrk_rows["UNT"]["outcome_status"] == "pending" and wrk_rows["UNT"]["realized_spot"] is None
    assert wrk_rows["FUT"]["outcome_status"] == "pending" and wrk_rows["FUT"]["realized_spot"] is None
    assert wrk_rows["OKI"]["outcome_status"] == "scored"
    assert wrk_rows["AHD"]["outcome_status"] == "pending" and wrk_rows["AHD"]["realized_spot"] is None
    assert wrk_rows["OKD"]["outcome_status"] == "scored"


def test_f13_legacy_scored_and_calendar_5d_excluded_from_calibration_readers(tmp_path: Path):
    """Finding #13: Historical rows missing `matched_mark_ts` / `checkpoint_sha256` or using
    5-calendar-day `daily_5d` are classified `'legacy_scored'` and excluded from calibration."""
    from trading_control import ci_foundation_engine as cfe

    mem_db = tmp_path / "ci_legacy_sep.db"
    cfe.ensure_ci_tables(mem_db)
    now_utc = datetime(2026, 12, 1, 20, 0, 0, tzinfo=timezone.utc)
    cfe.upsert_ci_calibration_state(mem_db, [
        {"scope_key": "T4", "horizon_key": "daily_5d", "updated_at": now_utc.isoformat(), "resolved_n": 0, "effective_weight": 0.0, "promotion_mode": "SHADOW"},
        {"scope_key": "T4", "horizon_key": "intraday_1h", "updated_at": now_utc.isoformat(), "resolved_n": 0, "effective_weight": 0.0, "promotion_mode": "SHADOW"},
    ])

    q9 = json.dumps([98.0, 98.5, 99.0, 99.5, 100.0, 100.5, 101.0, 101.5, 102.0])
    with closing(sqlite3.connect(str(mem_db))) as conn:
        # 40 legacy daily_5d rows maturing after 5 CALENDAR days (Tue Nov 24 -> Sun Nov 29!)
        for i in range(40):
            conn.execute(
                """
                INSERT INTO ci_forecasts(
                    forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                    origin_ts, target_due_ts, template_id, origin_spot,
                    raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                    realized_spot, resolved_at, pinball_loss, rw_pinball_loss, covered_80, outcome_status
                ) VALUES (?, 'SOFI', 'daily_5d', 5, 86400, '2026-11-24T21:00:00+00:00',
                          '2026-11-29T21:00:00+00:00', 'T4', 100.0, ?, ?, '{}',
                          101.0, '2026-11-30T15:00:00+00:00', 0.005, 0.015, 1, 'scored')
                """,
                (f"leg_d5_{i}", q9, q9),
            )
        # 40 verified current-contract intraday_1h rows across 4 sessions
        for i in range(40):
            day = 23 + (i // 10)
            if day == 26:  # skip Thanksgiving
                day = 27
            orig = f"2026-11-{day:02d}T15:{(i % 10)*5:02d}:00+00:00"
            due = f"2026-11-{day:02d}T16:{(i % 10)*5:02d}:00+00:00"
            conn.execute(
                """
                INSERT INTO ci_forecasts(
                    forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                    origin_ts, target_due_ts, target_session_date, template_id, origin_spot,
                    raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                    realized_spot, resolved_at, pinball_loss, rw_pinball_loss, covered_80,
                    outcome_status, matched_mark_ts, matched_mark_source, checkpoint_sha256,
                    horizon_contract_version
                ) VALUES (?, 'AAPL', 'intraday_1h', 12, 300, ?, ?, ?, 'T4', 100.0, ?, ?, '{}',
                          ?, ?, 0.004, 0.012, 1, 'scored', ?, 'intraday_bar', 'sha256_model_v2', ?)
                """,
                (
                    f"cur_i1h_{i}", orig, due, f"2026-11-{day:02d}", q9, q9,
                    100.5 if i % 2 == 0 else 99.5, due, due, cfe.CI_HORIZON_CONTRACT_VERSION,
                ),
            )
        conn.commit()

    cls_rep = cfe.classify_legacy_ci_forecasts(mem_db)
    assert cls_rep["verified_scored"] == 40
    assert cls_rep["legacy_scored"] == 40
    assert cls_rep["newly_marked_legacy_scored"] == 40

    counts = cfe.get_forecast_outcome_counts(mem_db, include_legacy_split=True)
    assert counts["scored"] == 40
    assert counts["legacy_scored"] == 40

    elig = cfe.get_ci_calibration_eligibility_summary(mem_db)
    by_key = {(g["model_version"], g["horizon_key"], g["contract_version"]): g for g in elig["groups"]}
    assert by_key[("legacy_unversioned", "daily_5d", "legacy_unversioned")]["eligible_scored"] == 0
    assert by_key[("legacy_unversioned", "daily_5d", "legacy_unversioned")]["legacy_scored"] == 40
    assert by_key[("sha256_model_v2", "intraday_1h", cfe.CI_HORIZON_CONTRACT_VERSION)]["eligible_scored"] == 40

    # Calibration reader MUST admit ONLY verified current-contract intraday_1h and NEVER legacy daily_5d!
    recal = cfe.recalibrate_ci_state_from_history(mem_db, now_utc=now_utc)
    updated_horizons = {h["horizon"] for h in recal["horizons"]}
    assert "daily_5d" not in updated_horizons
    assert "intraday_1h" in updated_horizons


# =============================================================================
# 6. Finding #14 (High - R1/R2): GPU nonlinear pilot route requires forward trades
# =============================================================================


def test_f14_gpu_nonlinear_zero_forward_rows_and_zero_policy_trades_preserve_incumbent(tmp_path: Path):
    """Finding #14:
    - Case A: 0 forward rows / 0 forward signals with CPCV Brier 0.24 < 0.25 and positive top-decile
      MUST reject pilot promotion, keep candidate in 'shadow', and preserve incumbent.
    - Case B: 50 forward rows / 0 policy-threshold trades MUST reject pilot promotion and preserve incumbent.
    - Case C: Positive control (>=20 forward rows, >=5 policy trades, positive net return, locked Brier improvement)
      promotes cleanly to 'pilot'.
    """
    from trading_control.ledger import Ledger
    from trading_control.quant_worker import QuantWorker
    from trading_control.research import check_pilot_admission

    res_dir = tmp_path / "database" / "research"
    res_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(tmp_path / "database" / "control.db")

    incumbent = {
        "version": "inc_v1",
        "kind": "orthogonal_ridge_logistic_10d",
        "weights": [0.01] * 10,
        "status": "pilot",
    }
    ledger.set("multifactor_10d_model", incumbent)

    base_d = datetime(2025, 1, 2, tzinfo=timezone.utc)
    fake_rows = [
        {
            "symbol": f"S{i % 5}",
            "as_of": (base_d + timedelta(days=i)).strftime("%Y-%m-%d"),
            "net_return": 0.03 if i % 2 == 0 else -0.02,
            "features": [0.1] * 10,
        }
        for i in range(210)
    ]
    (res_dir / "multifactor_10d_dataset.json").write_text(json.dumps(fake_rows), encoding="utf-8")

    class _MemStore:
        def __init__(self):
            self._d: Dict[str, Any] = {}
        def get(self, k, default=None):
            return self._d.get(k, default)
        def set(self, k, v):
            self._d[k] = v

    w = object.__new__(QuantWorker)
    w.root = tmp_path
    w.ledger = ledger
    w.store = _MemStore()
    w.torch = None
    w.device = "cpu"
    w.cfg = {"quant_worker": {"nonlinear_10d_meta_enabled": True}}

    cand_base = {
        "version": "nl_cand_a",
        "kind": "gpu_resmlp_ensemble_10d",
        "backend": "cpu",
        "scale": [1.0] * 10,
        "fit_samples": 180,
        "calibration_samples": 30,
        "train_end": "2025-07-30",
    }

    # Case A: 0 forward rows / 0 forward signals with CPCV Brier 0.24 < 0.25 & positive top-decile
    rep_zero_rows = {
        "model": dict(cand_base, version="nl_zero_rows"),
        "cpcv_brier": 0.240,
        "cpcv_unique_rows": 210,
        "cpcv_scored_predictions": 840,
        "cpcv_top_decile_net_return": 0.030,
        "linear_cpcv_brier": 0.250,
        "forward_oos_brier": None,
        "forward_oos_signals": 0,
        "forward_oos_unique_rows": 0,
        "forward_oos_mean_net_return": None,
        "forward_oos_top_decile_mean": None,
        "linear_forward_oos_brier": None,
        "incumbent_locked_comparison": {
            "protocol": "cpcv_diagnostic_only",
            "forward_oos": False,
            "locked_row_count": 210,
            "challenger_brier": 0.240,
            "incumbent_brier": 0.250,
        },
        "aborted_by_stop_flag": False,
    }
    adm_a = check_pilot_admission(rep_zero_rows)
    assert adm_a["pilot_eligible"] is False
    assert adm_a["status"] == "shadow"
    with mock.patch("trading_control.research.evaluate_cpcv_nonlinear", autospec=True, return_value=rep_zero_rows):
        out_a = w._maybe_train_gpu_nonlinear_10d_meta(force=True)
    assert out_a["promoted"] is False
    assert out_a["status"]["candidate_status"] == "shadow"
    assert ledger.get("multifactor_10d_model")["version"] == "inc_v1"
    assert ledger.model("nl_zero_rows") is None
    assert not (res_dir / "multifactor_10d_candidate.json").exists()

    # Case B: 50 forward rows / 0 policy-threshold trades!
    rep_zero_trades = {
        "model": dict(cand_base, version="nl_zero_trades"),
        "cpcv_brier": 0.220,
        "cpcv_unique_rows": 210,
        "cpcv_scored_predictions": 840,
        "cpcv_top_decile_net_return": 0.030,
        "linear_cpcv_brier": 0.250,
        "forward_oos_brier": 0.225,
        "forward_oos_signals": 0,
        "forward_oos_unique_rows": 50,
        "forward_oos_mean_net_return": None,
        "forward_oos_top_decile_mean": 0.025,
        "linear_forward_oos_brier": 0.248,
        "incumbent_locked_comparison": {
            "protocol": "locked_identical_oos",
            "forward_oos": True,
            "locked_row_count": 50,
            "challenger_brier": 0.225,
            "incumbent_brier": 0.248,
        },
        "aborted_by_stop_flag": False,
    }
    adm_b = check_pilot_admission(rep_zero_trades)
    assert adm_b["pilot_eligible"] is False
    assert adm_b["rejection_reason"] == "empty_forward_policy_trade_ledger"
    with mock.patch("trading_control.research.evaluate_cpcv_nonlinear", autospec=True, return_value=rep_zero_trades):
        out_b = w._maybe_train_gpu_nonlinear_10d_meta(force=True)
    assert out_b["promoted"] is False
    assert out_b["status"]["candidate_status"] == "shadow"
    assert out_b["status"]["rejection_reason"] == "empty_forward_policy_trade_ledger"
    assert ledger.get("multifactor_10d_model")["version"] == "inc_v1"
    assert ledger.model("nl_zero_trades") is None
    assert not (res_dir / "multifactor_10d_candidate.json").exists()

    # Case C: Positive control with 50 untouched forward rows & 12 executable policy trades at >=0.60
    rep_pos = {
        **rep_zero_trades,
        "model": dict(cand_base, version="nl_pos_valid"),
        "forward_oos_signals": 12,
        "forward_oos_mean_net_return": 0.016,
    }
    adm_c = check_pilot_admission(rep_pos)
    assert adm_c["pilot_eligible"] is True
    with mock.patch("trading_control.research.evaluate_cpcv_nonlinear", autospec=True, return_value=rep_pos):
        out_c = w._maybe_train_gpu_nonlinear_10d_meta(force=True)
    assert out_c["promoted"] is True
    assert ledger.get("multifactor_10d_model")["version"] == "nl_pos_valid"
    assert ledger.model("nl_pos_valid")["status"] == "pilot"


# =============================================================================
# 7. Finding #15 (High - R8): Dated multi-session option conformal & frozen predictor
# =============================================================================


def test_f15_undated_and_single_session_rejected_and_frozen_split_predictor():
    """Finding #15:
    - 16 undated option P&L rows MUST be rejected (fit_sample_count=0, empirical_ready=False, prior_fallback).
    - Single-session or 1-OOS-session dated rows MUST remain in prior_fallback (empirical_ready=False).
    - Multi-session dated rows (>=2 distinct OOS sessions, >=4 OOS residuals) become empirical_calibrated
      with deployed predictor FROZEN to split-fit weights (mathematically invariant to OOS cal labels!)
      and report realized coverage by session.
    """
    from trading_control.option_sim_tracker import fit_option_sim_calibrator

    # Case A: 16 undated rows (exact 3rd-party counterexample!)
    undated_16 = [
        {
            "realized_pnl": 20.0 if i % 2 == 0 else -10.0,
            "pre_gpu_pathwise_ev": 25.0,
            "pre_mc_fair_ev": 15.0,
            "fill_price": 2.00,
            "entry_ask": 2.02,
            "entry_bid": 1.98,
        }
        for i in range(16)
    ]
    cal_und = fit_option_sim_calibrator(undated_16, sniper_mode=True, min_samples=15)
    assert cal_und["fit_sample_count"] == 0
    assert cal_und["excluded_undated"] == 16
    assert cal_und["empirical_ready"] is False
    assert cal_und["calibration_mode"] == "prior_fallback"
    assert cal_und["prior_fallback"] is True

    # Case B: Inverted timestamps (exit_ts < entry_ts) rejected
    inverted = [
        {
            "entry_ts": "2026-11-20T16:00:00+00:00",
            "exit_ts": "2026-11-20T15:00:00+00:00",
            "realized_pnl": 15.0,
            "pre_gpu_pathwise_ev": 20.0,
            "fill_price": 2.0,
        }
        for _ in range(16)
    ]
    cal_inv = fit_option_sim_calibrator(inverted, sniper_mode=True, min_samples=15)
    assert cal_inv["fit_sample_count"] == 0
    assert cal_inv["excluded_undated"] == 16
    assert cal_inv["empirical_ready"] is False

    # Case C: 20 dated rows on 1 session -> MUST stay in prior_fallback
    one_sess = [
        {
            "entry_ts": f"2026-11-18T14:{i:02d}:00+00:00",
            "exit_ts": f"2026-11-18T15:{i:02d}:00+00:00",
            "realized_pnl": 25.0 if i % 2 == 0 else -15.0,
            "pre_gpu_pathwise_ev": 30.0,
            "pre_mc_fair_ev": 15.0,
            "fill_price": 2.00,
        }
        for i in range(20)
    ]
    cal_1s = fit_option_sim_calibrator(one_sess, sniper_mode=True, min_samples=15)
    assert cal_1s["empirical_ready"] is False
    assert cal_1s["calibration_mode"] == "prior_fallback"
    assert cal_1s["distinct_oos_sessions"] < 2

    # Case C2: 20 dated rows across ONLY 2 sessions (at most 1 OOS session < 2!) -> MUST stay in prior_fallback
    two_sess = [
        {
            "entry_ts": f"2026-11-{18 + (i // 10):02d}T14:{(i % 10):02d}:00+00:00",
            "exit_ts": f"2026-11-{18 + (i // 10):02d}T15:{(i % 10):02d}:00+00:00",
            "realized_pnl": 25.0 if i % 2 == 0 else -15.0,
            "pre_gpu_pathwise_ev": 30.0,
            "pre_mc_fair_ev": 15.0,
            "fill_price": 2.00,
        }
        for i in range(20)
    ]
    cal_2s = fit_option_sim_calibrator(two_sess, sniper_mode=True, min_samples=15)
    assert cal_2s["empirical_ready"] is False
    assert cal_2s["calibration_mode"] == "prior_fallback"

    # Case D: 30 dated rows across 5 distinct sessions -> empirical_calibrated with FROZEN split predictor!
    rng = np.random.default_rng(17)
    sessions = ["2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20"]
    multi_rows = []
    for s_idx, sd in enumerate(sessions):
        for j in range(6):
            pw = float(15.0 + 3.0 * j + rng.normal(0.0, 2.0))
            mc = float(10.0 + 2.0 * j)
            rp = float(0.8 * pw + 0.2 * mc + rng.normal(0.0, 12.0))
            multi_rows.append({
                "entry_ts": f"{sd}T14:{j * 5:02d}:00+00:00",
                "exit_ts": f"{sd}T15:{j * 5:02d}:00+00:00",
                "quantity": 1,
                "fill_price": 2.50,
                "entry_ask": 2.54,
                "entry_bid": 2.46,
                "pre_gpu_pathwise_ev": pw,
                "pre_mc_fair_ev": mc,
                "realized_pnl": rp,
            })

    cal_multi = fit_option_sim_calibrator(multi_rows, sniper_mode=True, min_samples=15)
    assert cal_multi["empirical_ready"] is True
    assert cal_multi["calibration_mode"] == "empirical_calibrated"
    assert cal_multi["predictor_frozen_to_calibration_split"] is True
    assert cal_multi["distinct_oos_sessions"] >= 2
    assert cal_multi["oos_residual_count"] >= 4
    assert len(cal_multi["coverage_by_session"]) == cal_multi["distinct_oos_sessions"]
    assert 0.0 <= cal_multi["realized_oos_coverage_80"] <= 1.0

    # Mathematical proof that deployed predictor is FROZEN to train split weights:
    # Massively perturbing OOS calibration-session realized_pnl MUST NOT alter deployed `weights`!
    oos_dates = set(cal_multi["coverage_by_session"].keys())
    perturbed_rows = [
        {**r, "realized_pnl": -250.0} if r["exit_ts"][:10] in oos_dates else dict(r)
        for r in multi_rows
    ]
    cal_pert = fit_option_sim_calibrator(perturbed_rows, sniper_mode=True, min_samples=15)
    assert cal_pert["weights"] == cal_multi["weights"]
    # While the OOS conformal margin DOES widen to reflect the perturbed OOS shortfalls!
    assert cal_pert["conformal_ev_margin_frac"] > cal_multi["conformal_ev_margin_frac"]


# =============================================================================
# 8. Finding #16 (Medium - D3): Remove severe earnings 1-event exception
# =============================================================================


@pytest.mark.parametrize("iv_source", ["point_in_time_archive", "contemporary_chain_proxy"])
@pytest.mark.parametrize("event_count,expected_veto", [(1, False), (2, False), (3, True)])
def test_f16_severe_earnings_veto_uniform_min_3_events(iv_source: str, event_count: int, expected_veto: bool):
    """Finding #16: Exact review counterexample (severe IV crush 0.35, uncertainty 0.2,
    earnings tomorrow, 20 DTE, neutral NLP) tested at 1, 2, 3 events for BOTH
    `point_in_time_archive` AND `contemporary_chain_proxy`."""
    from trading_control.options_worker import evaluate_earnings_iv_crush_veto

    cand: Dict[str, Any] = {}
    veto = evaluate_earnings_iv_crush_veto(
        cand,
        earnings_risk={"binary_earnings_imminent": False, "days_to_earnings": 1.0},
        iv_crush_info={
            "expected_iv_crush_pct": 0.35,
            "crush_severity": "severe",
            "historical_event_count": event_count,
            "sample_uncertainty": 0.20,
            "iv_source": iv_source,
        },
        dte_val=20.0,
        nlp_val=0.0,
    )
    assert veto is expected_veto
    assert cand["earnings_sufficient_sample"] is expected_veto
    assert cand["earnings_severe_veto_min_events"] == 3


def test_f16_severe_earnings_veto_respects_config_threshold():
    from trading_control.options_worker import evaluate_earnings_iv_crush_veto

    c3, c4 = {}, {}
    info_base = {
        "expected_iv_crush_pct": 0.35,
        "crush_severity": "severe",
        "sample_uncertainty": 0.20,
        "iv_source": "point_in_time_archive",
    }
    er = {"binary_earnings_imminent": False, "days_to_earnings": 1.0}
    assert evaluate_earnings_iv_crush_veto(c3, earnings_risk=er, iv_crush_info={**info_base, "historical_event_count": 3}, dte_val=20.0, nlp_val=0.0, cfg={"earnings_severe_veto_min_events": 4}) is False
    assert evaluate_earnings_iv_crush_veto(c4, earnings_risk=er, iv_crush_info={**info_base, "historical_event_count": 4}, dte_val=20.0, nlp_val=0.0, cfg={"earnings_severe_veto_min_events": 4}) is True


# =============================================================================
# 9. Environment Parity (`osint_worker.py:471`): Zero hidden PYTEST_CURRENT_TEST branch
# =============================================================================


def test_env_parity_osint_worker_identical_with_pytest_env_set_vs_unset(tmp_path: Path):
    """Environment Parity: `OSINTWorker.cycle` MUST behave identically in fresh processes
    whether `PYTEST_CURRENT_TEST` is SET or UNSET, governed purely by explicit
    `allow_external_network` / injected `broker_factory`."""
    # Confirm zero remaining hidden PYTEST_CURRENT_TEST references in osint_worker.py
    osint_src = (ROOT / "trading_control" / "osint_worker.py").read_text(encoding="utf-8")
    assert "PYTEST_CURRENT_TEST" not in osint_src

    probe_code = r"""
import json, os, sys
from pathlib import Path
from unittest import mock

root = Path(sys.argv[1])
allow_net = sys.argv[2] == "1"
sys.path.insert(0, str(Path.cwd()))

from trading_control.discovery_store import DiscoveryStore
from trading_control.ledger import Ledger
from trading_control.osint_worker import OSINTWorker

(root / "rh_credentials.json").write_text("{}", encoding="utf-8")
store = DiscoveryStore(root / "database" / "discovery.db")
ledger = Ledger(root / "database" / "control.db")
store.set("sec_directory", {})
store.set("sec_directory_date", "2099-01-01")
store.set("cisa_catalog", {"vulnerabilities": []})
store.set("cisa_date", "2099-01-01")

w = object.__new__(OSINTWorker)
w.root = root
w.store = store
w.ledger = ledger
w.cfg = {"sec_user_agent": "TestAgent/1.0", "osint_batch_symbols": 1, "allow_external_network": allow_net}
w.control = {"options_core_universe": []}

broker_calls = []
class _FakeBroker:
    def initialize(self):
        broker_calls.append("initialized")

def _factory(*args, **kwargs):
    broker_calls.append("created")
    return _FakeBroker()

with mock.patch("trading_control.osint_worker.fetch", return_value="{}"):
    res = w.cycle(broker_factory=_factory)

print(json.dumps({
    "pytest_env_present": "PYTEST_CURRENT_TEST" in os.environ,
    "allow_net": allow_net,
    "broker_calls": broker_calls,
    "has_broker": getattr(w, "_broker", None) is not None,
    "status": res.get("status") if isinstance(res, dict) else None,
}))
"""

    def _run_probe(sub_name: str, *, set_pytest_env: bool, allow_net: bool) -> Dict[str, Any]:
        work = tmp_path / sub_name
        (work / "database").mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        if set_pytest_env:
            env["PYTEST_CURRENT_TEST"] = "test_parity::fake"
        else:
            env.pop("PYTEST_CURRENT_TEST", None)
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, str(work), "1" if allow_net else "0"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    # With allow_external_network=True -> broker initialized identically whether PYTEST_CURRENT_TEST is set or unset!
    r_true_set = _run_probe("t_set", set_pytest_env=True, allow_net=True)
    r_true_unset = _run_probe("t_unset", set_pytest_env=False, allow_net=True)
    assert r_true_set["pytest_env_present"] is True
    assert r_true_unset["pytest_env_present"] is False
    assert r_true_set["broker_calls"] == ["created", "initialized"]
    assert r_true_unset["broker_calls"] == ["created", "initialized"]
    assert r_true_set["has_broker"] is True and r_true_unset["has_broker"] is True

    # With allow_external_network=False -> broker skipped identically whether PYTEST_CURRENT_TEST is set or unset!
    r_false_set = _run_probe("f_set", set_pytest_env=True, allow_net=False)
    r_false_unset = _run_probe("f_unset", set_pytest_env=False, allow_net=False)
    assert r_false_set["broker_calls"] == []
    assert r_false_unset["broker_calls"] == []
    assert r_false_set["has_broker"] is False and r_false_unset["has_broker"] is False


def test_f9_historical_order_id_never_bleeds_into_newer_open_equity_or_option_anchor(tmp_path: Path):
    """Regression: historical Oct/Nov broker orders whose order_id is not in sim_anchors MUST NEVER
    fall back by symbol/contract_id to overwrite a newer open anchor's fill_price or first_fill_ts,
    and an older historical sell MUST NEVER close a newer anchor."""
    from trading_control.equity_sim_tracker import (
        close_equity_anchor,
        ensure_equity_sim_tables,
        update_equity_anchor_clocks,
    )
    from trading_control.option_sim_tracker import (
        ensure_option_sim_tables,
        update_option_anchor_clocks,
    )

    mem_db = tmp_path / "trading_memory.db"
    with sqlite3.connect(mem_db) as conn:
        ensure_equity_sim_tables(conn)
        ensure_option_sim_tables(conn)
        conn.execute(
            """
            INSERT INTO equity_sim_anchors (
                anchor_id, order_id, ref_id, symbol, quantity, entry_ts,
                entry_spot, entry_limit_price, fill_price, status, first_fill_ts, last_fill_ts
            ) VALUES (
                'anc-pltr-dec2', 'ord-pltr-dec2', 'ref-pltr-dec2', 'PLTR', 1.0,
                '2026-12-02T15:56:46+00:00', 181.96, 181.98, 181.98, 'open',
                '2026-12-02T15:56:46.167000+00:00', '2026-12-02T15:56:46.167000+00:00'
            )
            """
        )
        conn.execute(
            """
            INSERT INTO option_sim_anchors (
                anchor_id, order_id, ref_id, contract_id, symbol, option_type, strike,
                expiration_date, quantity, entry_ts, entry_ask, fill_price, status,
                first_fill_ts, last_fill_ts
            ) VALUES (
                'anc-opt-dec2', 'ord-opt-dec2', 'ref-opt-dec2', 'cid-123', 'SOFI', 'call', 15.0,
                '2026-12-18', 1, '2026-12-02T15:56:46+00:00', 1.50, 1.50, 'open',
                '2026-12-02T15:56:46.167000+00:00', '2026-12-02T15:56:46.167000+00:00'
            )
            """
        )
        conn.commit()

    # 1. Historical Oct 15 PLTR order with different order_id MUST be ignored
    updated_eq = update_equity_anchor_clocks(
        mem_db,
        order_id="ord-pltr-oct15",
        symbol="PLTR",
        first_fill_ts="2026-10-15T13:38:47+00:00",
        last_fill_ts="2026-10-15T13:38:47+00:00",
        fill_price=197.46,
    )
    assert updated_eq is False

    # 2. Historical Nov 16 PLTR sell MUST NOT close Dec 2 PLTR anchor
    closed_eq = close_equity_anchor(
        mem_db,
        symbol="PLTR",
        exit_price=170.0,
        realized_pnl=-10.0,
        exit_reason="reconciled_sell",
        exit_ts="2026-11-16T14:32:11+00:00",
    )
    assert closed_eq is False

    # 3. Historical option order on same contract_id with different order_id MUST be ignored
    updated_opt = update_option_anchor_clocks(
        mem_db,
        order_id="ord-opt-nov10",
        contract_id="cid-123",
        first_fill_ts="2026-11-10T15:00:00+00:00",
        last_fill_ts="2026-11-10T15:00:00+00:00",
        fill_price=2.85,
    )
    assert updated_opt is False

    with sqlite3.connect(mem_db) as conn:
        eq_row = conn.execute(
            "SELECT status, fill_price, first_fill_ts, last_fill_ts, exit_ts FROM equity_sim_anchors WHERE anchor_id='anc-pltr-dec2'"
        ).fetchone()
        assert eq_row == (
            "open",
            181.98,
            "2026-12-02T15:56:46.167000+00:00",
            "2026-12-02T15:56:46.167000+00:00",
            None,
        )
        opt_row = conn.execute(
            "SELECT status, fill_price, first_fill_ts, last_fill_ts FROM option_sim_anchors WHERE anchor_id='anc-opt-dec2'"
        ).fetchone()
        assert opt_row == (
            "open",
            1.50,
            "2026-12-02T15:56:46.167000+00:00",
            "2026-12-02T15:56:46.167000+00:00",
        )

