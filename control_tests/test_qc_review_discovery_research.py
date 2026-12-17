"""Comprehensive regression tests for 3rd-Party QC Review findings:
X01, H1, H2, H3, H4, X04, R1, R2, R3, R4, R11, D5, and Sediment DB Copy Storm.

All tests execute hermetically inside pytest tmp_path and NEVER mutate production databases.
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_DIR = REPO_ROOT / "Options_Trading_Campaign"
if str(CAMPAIGN_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPAIGN_DIR))

from feed_sediment_calibrator import (  # noqa: E402
    FeedSedimentCalibrator,
    FeedSedimentItem,
    RetroactiveOutcome,
    WRITER_VERSION,
)
from trading_control.discovery_store import (  # noqa: E402
    DiscoveryStore,
    bar_available_for_decision,
    session_close_availability_utc,
    validate_bar_ohlc,
)
from trading_control.intelligence_worker import IntelligenceWorker  # noqa: E402
from trading_control.ledger import Ledger  # noqa: E402
from trading_control.news_worker import NewsWorker  # noqa: E402
from trading_control.osint_worker import OSINTWorker  # noqa: E402
from trading_control.research import (  # noqa: E402
    EXECUTION_MARK_CONVENTION,
    compare_models_locked_oos,
    compute_dataset_digest,
    evaluate_cpcv_nonlinear,
    evaluate_walk_forward,
    extract_10factor_features,
    promote_model,
    train_baseline,
    verify_bundle_integrity,
)
from trading_control.research_service import ResearchService  # noqa: E402


# ---------------------------------------------------------------------------
# 1. X01 / H2 / H3 & Sediment DB Copy Storm
# ---------------------------------------------------------------------------


def test_x01_h2_sediment_temporal_and_arithmetic_quarantine_djt_counterexample(tmp_path: Path):
    """Quarantines evaluated_at < ingested_at, premature maturity, DJT $5.21->$4.06
    arithmetic mismatch, and label mismatch while preserving audit rows and excluding
    them from recalibrate_source_trust()."""
    db_path = tmp_path / "legacy_sediment.db"

    # Seed a legacy schema WITHOUT the new additive columns to verify safe ALTER TABLE migration
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE feed_sediment (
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
                metadata_json TEXT
            );
            CREATE TABLE retroactive_outcomes (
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
                UNIQUE(item_id, horizon_hours)
            );
            CREATE TABLE source_trust_registry (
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
                last_calibrated_at TEXT NOT NULL
            );
            """
        )
        # 1) Temporal impossible: ingested 11:00, evaluated 10:59 (X01)
        conn.execute(
            "INSERT INTO feed_sediment VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "item-temporal-before",
                "NVDA",
                "badtemporal.com",
                "Future leak test",
                "2026-11-10T10:55:00+00:00",
                "2026-11-10T11:00:00+00:00",
                0.8,
                "BULLISH",
                0.85,
                100.0,
                1.0,
                "{}",
            ),
        )
        conn.execute(
            "INSERT INTO retroactive_outcomes (item_id, horizon_hours, evaluated_at, realized_spot, price_return_pct, directional_result, magnitude_error, brier_score, is_statistically_significant) "
            "VALUES ('item-temporal-before', 24, '2026-11-10T10:59:00+00:00', 105.0, 0.05, 'HIT', 0.02, 0.04, 1)"
        )

        # 2) Premature maturity: 24h horizon evaluated after only 2h
        conn.execute(
            "INSERT INTO feed_sediment VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "item-premature",
                "AMD",
                "badtemporal.com",
                "Premature maturity test",
                "2026-11-10T11:00:00+00:00",
                "2026-11-10T11:00:00+00:00",
                0.8,
                "BULLISH",
                0.85,
                100.0,
                1.0,
                "{}",
            ),
        )
        conn.execute(
            "INSERT INTO retroactive_outcomes (item_id, horizon_hours, evaluated_at, realized_spot, price_return_pct, directional_result, magnitude_error, brier_score, is_statistically_significant) "
            "VALUES ('item-premature', 24, '2026-11-10T13:00:00+00:00', 105.0, 0.05, 'HIT', 0.02, 0.04, 1)"
        )

        # 3) DJT exact H2 counterexample: bearish, baseline $5.21 -> realized $4.06 (-22.07% HIT), stored +1.75% MISS
        conn.execute(
            "INSERT INTO feed_sediment VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "item-djt-mismatch",
                "DJT",
                "djtbadmath.com",
                "Bearish DJT item",
                "2026-11-10T12:00:00+00:00",
                "2026-11-10T12:00:00+00:00",
                -0.75,
                "BEARISH",
                0.80,
                5.21,
                1.0,
                "{}",
            ),
        )
        conn.execute(
            "INSERT INTO retroactive_outcomes (item_id, horizon_hours, evaluated_at, realized_spot, price_return_pct, directional_result, magnitude_error, brier_score, is_statistically_significant) "
            "VALUES ('item-djt-mismatch', 24, '2026-11-11T12:30:00+00:00', 4.06, 0.0175, 'MISS', 0.04, 0.67, 1)"
        )

        # 4) Label mismatch: valid +5% return on BULLISH item wrongly labeled MISS
        conn.execute(
            "INSERT INTO feed_sediment VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "item-label-mismatch",
                "AAPL",
                "djtbadmath.com",
                "Label mismatch item",
                "2026-11-10T12:00:00+00:00",
                "2026-11-10T12:00:00+00:00",
                0.75,
                "BULLISH",
                0.80,
                100.0,
                1.0,
                "{}",
            ),
        )
        conn.execute(
            "INSERT INTO retroactive_outcomes (item_id, horizon_hours, evaluated_at, realized_spot, price_return_pct, directional_result, magnitude_error, brier_score, is_statistically_significant) "
            "VALUES ('item-label-mismatch', 24, '2026-11-11T12:30:00+00:00', 105.0, 0.05, 'MISS', 0.02, 0.67, 1)"
        )
        conn.commit()

    cal = FeedSedimentCalibrator(db_path=str(db_path), auto_sync_mirror=False)

    # Verify additive migration columns exist on retroactive_outcomes
    with sqlite3.connect(db_path) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(retroactive_outcomes)").fetchall()}
    for required_col in ("baseline_quote_ts", "outcome_quote_ts", "price_source", "writer_version", "quarantine_reason"):
        assert required_col in cols

    # Add 4 valid causal outcomes for a clean domain
    for i in range(4):
        ing_ts = f"2026-11-0{i + 1}T14:00:00+00:00"
        item = cal.record_feed_item(
            ticker="MSFT",
            source="cleanwire.com",
            headline=f"Clean causal hit #{i}",
            sentiment_score=0.75,
            spot_price=100.0,
            published_at=ing_ts,
            ingested_at=ing_ts,
            baseline_quote_ts=ing_ts,
            price_source="observed_quote_jsonl",
        )
        eval_ts = f"2026-11-0{i + 2}T14:05:00+00:00"
        cal.db.insert_retroactive_outcome(
            RetroactiveOutcome(
                item_id=item.item_id,
                horizon_hours=24,
                evaluated_at=eval_ts,
                realized_spot=104.0,
                price_return_pct=0.04,
                directional_result="HIT",
                magnitude_error=0.01,
                brier_score=0.04,
                is_statistically_significant=True,
                baseline_quote_ts=ing_ts,
                outcome_quote_ts=eval_ts,
                price_source="observed_quote_jsonl",
                writer_version=WRITER_VERSION,
            )
        )

    rep1 = cal.quarantine_invalid_outcomes()
    assert rep1["total_scanned"] == 8
    assert rep1["valid_count"] == 4
    assert rep1["quarantined_count"] == 4
    assert rep1["newly_quarantined_count"] == 4
    assert rep1["by_reason"]["temporal_evaluated_before_ingested"] == 1
    assert rep1["by_reason"]["temporal_premature_maturity"] == 1
    assert rep1["by_reason"]["arithmetic_return_mismatch"] == 1
    assert rep1["by_reason"]["arithmetic_label_mismatch"] == 1
    assert rep1["by_writer_version"]["legacy_unknown"]["excluded"] == 4
    assert rep1["by_writer_version"][WRITER_VERSION]["valid"] == 4
    assert rep1["by_writer_version"][WRITER_VERSION]["excluded"] == 0

    # Idempotency check: second call marks 0 newly quarantined and preserves identical counts
    rep2 = cal.quarantine_invalid_outcomes()
    assert rep2["newly_quarantined_count"] == 0
    assert rep2["quarantined_count"] == 4
    assert rep2["valid_count"] == 4

    # All 4 invalid rows remain in table for audit, tagged with quarantine_reason
    with sqlite3.connect(db_path) as conn:
        q_rows = dict(
            conn.execute(
                "SELECT item_id, quarantine_reason FROM retroactive_outcomes WHERE quarantine_reason IS NOT NULL"
            ).fetchall()
        )
    assert q_rows["item-temporal-before"] == "temporal_evaluated_before_ingested"
    assert q_rows["item-premature"] == "temporal_premature_maturity"
    assert q_rows["item-djt-mismatch"] == "arithmetic_return_mismatch"
    assert q_rows["item-label-mismatch"] == "arithmetic_label_mismatch"

    # Recalibrate trust: poisoned domains contribute ZERO samples; cleanwire.com gets all 4 valid HITs
    profs = {p.source_domain: p for p in cal.recalibrate_source_trust()}
    assert profs["badtemporal.com"].sample_count == 0
    assert profs["badtemporal.com"].hits == 0
    assert profs["djtbadmath.com"].sample_count == 0
    assert profs["djtbadmath.com"].misses == 0
    assert profs["cleanwire.com"].sample_count == 4
    assert profs["cleanwire.com"].hits == 4


def test_h3_overdue_current_quote_never_reused_across_1h_4h_24h(tmp_path: Path):
    """An overdue item (ingested 48h ago) without point-in-time historical quotes must NEVER
    stamp one live bridge spot onto 1h, 4h, and 24h; horizons must be explicitly ungradable."""
    now_dt = datetime(2026, 11, 20, 18, 0, 0, tzinfo=timezone.utc)
    ing_dt = now_dt - timedelta(hours=48)

    bridge = MagicMock()
    bridge.get_equity_quote.return_value = {
        "spot": 12.50,
        "last_trade_price": 12.50,
        "observed_at": now_dt.isoformat(),
        "source": "robinhood",
        "synthetic": False,
    }
    cal = FeedSedimentCalibrator(
        db_path=str(tmp_path / "overdue_sediment.db"),
        bridge=bridge,
        auto_sync_mirror=False,
    )
    item = cal.record_feed_item(
        ticker="SOFI",
        source="reuters.com",
        headline="Overdue test story",
        sentiment_score=0.70,
        spot_price=10.00,
        published_at=ing_dt.isoformat(),
        ingested_at=ing_dt.isoformat(),
    )

    out_1h = cal.retroactively_assess_outcomes(horizon_hours=1, now_utc_dt=now_dt)
    out_4h = cal.retroactively_assess_outcomes(horizon_hours=4, now_utc_dt=now_dt)
    out_24h = cal.retroactively_assess_outcomes(horizon_hours=24, now_utc_dt=now_dt)

    assert out_1h == []
    assert out_4h == []
    assert out_24h == []
    # Bridge was NOT even queried for overdue horizons
    bridge.get_equity_quote.assert_not_called()

    with sqlite3.connect(cal.db.db_path) as conn:
        rows = conn.execute(
            "SELECT horizon_hours, directional_result, outcome_status, quarantine_reason "
            "FROM retroactive_outcomes WHERE item_id = ? ORDER BY horizon_hours",
            (item.item_id,),
        ).fetchall()
    assert len(rows) == 3
    for h_hrs, d_res, o_stat, q_reason in rows:
        assert d_res == "UNGRADABLE"
        assert o_stat == "UNGRADABLE_OVERDUE"
        assert "overdue" in (q_reason or "")


def test_sediment_100_item_burst_performs_at_most_one_mirror_sync(tmp_path: Path):
    """A 100-item burst in batch mode / auto_sync_mirror=False performs <= 1 mirror sync
    with a monotonic generation_id instead of 100 full-DB backups."""
    src_db = tmp_path / "src_sediment.db"
    mirror_db = tmp_path / "mirror_sediment.db"
    cal = FeedSedimentCalibrator(
        db_path=str(src_db),
        mirror_path=str(mirror_db),
        auto_sync_mirror=False,
    )

    with cal.batch_mode():
        for i in range(100):
            cal.record_feed_item(
                ticker=f"SYM{i % 20}",
                source="reuters.com",
                headline=f"Burst headline #{i}",
                sentiment_score=0.65,
                spot_price=25.0 + (i * 0.1),
                published_at="2026-11-20T15:00:00+00:00",
            )
        # During the burst, zero backups have occurred!
        assert cal._mirror_sync_count == 0
        assert not mirror_db.exists()

    # Exiting batch_mode flushed exactly ONCE with generation_id == 1
    assert cal._mirror_sync_count == 1
    assert cal.get_mirror_generation_id() == 1
    assert mirror_db.exists()

    with sqlite3.connect(mirror_db) as mconn:
        cnt = mconn.execute("SELECT COUNT(*) FROM feed_sediment").fetchone()[0]
        gen = json.loads(
            mconn.execute("SELECT value FROM sediment_meta WHERE key='mirror_generation_id'").fetchone()[0]
        )
    assert cnt == 100
    assert gen == 1

    # Redundant sync when clean is a no-op
    res_clean = cal.sync_mirror()
    assert res_clean["synced"] is False
    assert cal._mirror_sync_count == 1

    # One more insert + explicit sync increments generation_id monotonically to 2
    cal.record_feed_item(
        ticker="NVDA",
        source="reuters.com",
        headline="Post-burst item",
        sentiment_score=0.70,
        spot_price=140.0,
        published_at="2026-11-20T16:00:00+00:00",
    )
    res2 = cal.sync_mirror()
    assert res2["synced"] is True
    assert res2["generation_id"] == 2
    assert cal._mirror_sync_count == 2


def test_news_worker_100_article_burst_single_sediment_mirror_sync(tmp_path: Path):
    """NewsWorker.cycle() processing a 100-article directional burst invokes sync_mirror()
    at most ONCE at end of cycle rather than copying the full sediment DB per article."""
    root = tmp_path / "nw_burst"
    (root / "database").mkdir(parents=True, exist_ok=True)
    (root / "Options_Trading_Campaign").mkdir(parents=True, exist_ok=True)
    store = DiscoveryStore(root / "database/discovery.db")
    store.add_symbol("NVDA", "core", name="NVIDIA Corporation")

    now_utc = datetime.now(timezone.utc)
    pub_str = (now_utc - timedelta(minutes=15)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    items_xml = "".join(
        f"<item><title>NVIDIA beats Q{i} earnings estimates and raises guidance #{i}</title>"
        f"<description>NVIDIA Corporation strong beat #{i}</description>"
        f"<link>https://reuters.com/nvda-{i}</link><pubDate>{pub_str}</pubDate></item>"
        for i in range(100)
    )
    rss_xml = f"<rss><channel>{items_xml}</channel></rss>".encode("utf-8")
    (root / "feeds_config.json").write_text(
        json.dumps({"feeds": [{"name": "BurstFeed", "url": "https://reuters.com/rss", "domain": "reuters.com"}]}),
        encoding="utf-8",
    )

    src_db = tmp_path / "nw_src_sediment.db"
    mirror_db = tmp_path / "nw_mirror_sediment.db"

    # Provide a clean shim at root/Options_Trading_Campaign/feed_sediment_calibrator.py
    # so NewsWorker loads a real FeedSedimentCalibrator pointed at tmp_path (never touching production DBs)
    shim_path = root / "Options_Trading_Campaign/feed_sediment_calibrator.py"
    shim_path.write_text(
        f"import sys\n"
        f"if {str(CAMPAIGN_DIR)!r} not in sys.path:\n"
        f"    sys.path.insert(0, {str(CAMPAIGN_DIR)!r})\n"
        f"from feed_sediment_calibrator import FeedSedimentCalibrator as _BaseCal\n"
        f"INSTANCES = []\n"
        f"class FeedSedimentCalibrator(_BaseCal):\n"
        f"    def __init__(self, *args, **kwargs):\n"
        f"        kwargs.setdefault('db_path', {str(src_db)!r})\n"
        f"        kwargs.setdefault('mirror_path', {str(mirror_db)!r})\n"
        f"        super().__init__(*args, **kwargs)\n"
        f"        INSTANCES.append(self)\n",
        encoding="utf-8",
    )

    nw = object.__new__(NewsWorker)
    nw.root = root
    nw.store = store
    nw.ledger = store
    nw.control = {"symbols": ["NVDA"], "options_core_universe": ["NVDA"]}
    nw.cfg = {"rss_workers": 2, "ticker_rss_symbols_per_cycle": 0, "headlinefeed_symbols_per_cycle": 0}
    nw.rotation = lambda syms, n, key=None: []
    nw.headlinefeed = lambda syms, catalyst_keyword=None: ([], {}, 100)
    nw._preload_spot_cache = lambda: {"NVDA": 140.0}
    nw._resolve_spot_price = lambda sym, sc: 140.0
    nw.health = lambda **kw: kw

    with patch("trading_control.news_worker.fetch", return_value=rss_xml):
        nw.cycle()

    mod_loaded = sys.modules.get("discovery_sediment_calibrator")
    assert mod_loaded is not None and len(mod_loaded.INSTANCES) == 1
    cal_inst = mod_loaded.INSTANCES[0]
    assert cal_inst.auto_sync_mirror is False
    assert cal_inst._mirror_sync_count == 1
    assert cal_inst.get_mirror_generation_id() == 1
    with sqlite3.connect(mirror_db) as mconn:
        assert mconn.execute("SELECT COUNT(*) FROM feed_sediment").fetchone()[0] == 100


# ---------------------------------------------------------------------------
# 2. H1 / X04 / R11 (DiscoveryStore + IntelligenceWorker)
# ---------------------------------------------------------------------------


def test_h1_x04_discovery_store_bar_quality_revisions_and_intraday_close_block(tmp_path: Path):
    """DiscoveryStore flags KLAR open<low and inverted ranges in bar_quality_ok=0,
    preserves first_seen_at + increments revision, never leaves stale inconsistent OHLC
    after a close revision, and blocks within-day fills using that day's final close."""
    db_path = tmp_path / "discovery.db"
    store = DiscoveryStore(db_path)

    # 1) KLAR H1 counterexample: open $40.00 < low $45.21
    store.upsert_bars([
        {
            "symbol": "KLAR",
            "as_of": "2025-09-10T00:00:00Z",
            "open": 40.00,
            "high": 48.00,
            "low": 45.21,
            "close": 46.50,
            "volume": 500_000,
            "received_at": "2025-09-10T21:05:00+00:00",
        },
        # 2) Inverted high < low
        {
            "symbol": "INV",
            "as_of": "2026-11-20T00:00:00Z",
            "open": 10.20,
            "high": 10.00,
            "low": 10.50,
            "close": 10.20,
            "volume": 100_000,
            "received_at": "2026-11-20T21:05:00+00:00",
        },
    ])
    klar = store.history("KLAR")[0]
    assert klar["bar_quality_ok"] == 0
    assert "open_below_low" in klar["quality_flags"]
    assert klar["revision"] == 1
    assert klar["first_seen_at"] == "2025-09-10T21:05:00+00:00"

    inv = store.history("INV")[0]
    assert inv["bar_quality_ok"] == 0
    assert "inverted_range" in inv["quality_flags"]

    # 3) Revision preserves first_seen_at, increments revision, and clears stale high contradicted by new close
    store.upsert_bars([
        {
            "symbol": "AAPL",
            "as_of": "2026-11-30T00:00:00Z",
            "open": 220.0,
            "high": 225.0,
            "low": 219.0,
            "close": 224.0,
            "volume": 1_000_000,
            "received_at": "2026-11-30T21:05:00+00:00",
        }
    ])
    # Partial revision raises close to 230.0 (> prior high 225.0) without supplying new high
    store.upsert_bars([
        {
            "symbol": "AAPL",
            "as_of": "2026-11-30T00:00:00Z",
            "close": 230.0,
            "volume": 1_050_000,
            "received_at": "2026-12-01T02:00:00+00:00",
        }
    ])
    aapl = store.history("AAPL")[0]
    assert aapl["first_seen_at"] == "2026-11-30T21:05:00+00:00"
    assert aapl["revision"] == 2
    assert aapl["high"] is None  # Stale inconsistent high=225.0 was NOT left contradicting close=230.0
    assert aapl["bar_quality_ok"] == 1

    # 4) Within-day decision fill MUST NOT admit that day's final daily close
    assert bar_available_for_decision(aapl, "2026-11-30T15:00:00+00:00") is False  # 10:00 ET RTH
    assert bar_available_for_decision(aapl, "2026-11-30T21:05:00+00:00") is True   # 16:05 ET post-close
    assert store.history_as_of("AAPL", "2026-11-30T15:00:00+00:00") == []
    assert len(store.history_as_of("AAPL", "2026-11-30T21:05:00+00:00")) == 1

    # Early-close day (2026-11-27 closes 13:00 ET = 18:00 UTC)
    assert session_close_availability_utc("2026-11-27T00:00:00Z") == "2026-11-27T18:00:00+00:00"


def test_h1_r11_intelligence_outcomes_paired_bullish_bearish_equal_credit_and_vintages(tmp_path: Path):
    """Paired bullish & bearish articles with equal-and-opposite correct moves vs SPY
    MUST receive identical positive trust credit, with full bar vintages persisted."""
    store = DiscoveryStore(tmp_path / "discovery.db")
    pub = datetime(2026, 11, 10, 15, 0, 0, tzinfo=timezone.utc)
    d1 = "2026-11-11T00:00:00Z"
    d2 = "2026-11-12T00:00:00Z"
    rec_d1 = "2026-11-11T21:05:00+00:00"
    rec_d2 = "2026-11-12T21:05:00+00:00"

    # SPY rises +2% across entry->exit.
    # BULLSYM rises +7% (+5% excess vs SPY). BEARSYM falls -3% (-5% excess vs SPY).
    store.upsert_bars([
        {"symbol": "SPY", "as_of": d1, "close": 500.0, "volume": 50_000_000, "received_at": rec_d1},
        {"symbol": "SPY", "as_of": d2, "close": 510.0, "volume": 50_000_000, "received_at": rec_d2},
        {"symbol": "BULLSYM", "as_of": d1, "close": 100.0, "volume": 1_000_000, "received_at": rec_d1},
        {"symbol": "BULLSYM", "as_of": d2, "close": 107.0, "volume": 1_000_000, "received_at": rec_d2},
        {"symbol": "BEARSYM", "as_of": d1, "close": 100.0, "volume": 1_000_000, "received_at": rec_d1},
        {"symbol": "BEARSYM", "as_of": d2, "close": 97.0, "volume": 1_000_000, "received_at": rec_d2},
    ])

    bull_id, _ = store.add_article({
        "title": "BULLSYM beats estimates and raises guidance",
        "body": "Strong beat",
        "source": "bull-source.com",
        "published_at": pub.isoformat(),
        "received_at": pub.isoformat(),
        "symbols": ["BULLSYM"],
    })
    bear_id, _ = store.add_article({
        "title": "BEARSYM slashes guidance after revenue miss",
        "body": "Guidance cut",
        "source": "bear-source.com",
        "published_at": pub.isoformat(),
        "received_at": pub.isoformat(),
        "symbols": ["BEARSYM"],
    })
    with store.transaction() as c:
        c.execute(
            "UPDATE articles SET analysis=? WHERE id=?",
            (json.dumps({"direction": "positive", "event_type": "earnings"}), bull_id),
        )
        c.execute(
            "UPDATE articles SET analysis=? WHERE id=?",
            (json.dumps({"direction": "negative", "event_type": "earnings"}), bear_id),
        )

    worker = object.__new__(IntelligenceWorker)
    worker.store = store
    worker.ledger = store
    added = worker.outcomes()
    assert added == 2

    cal_map = {r["source"]: r for r in store.get("source_calibration")["sources"]}
    # Both sources got +5% signed benchmark-adjusted excess minus 20 bps = +4.8% (+0.048)!
    assert math.isclose(cal_map["bull-source.com"]["mean_return"], 0.048, abs_tol=1e-6)
    assert math.isclose(cal_map["bear-source.com"]["mean_return"], 0.048, abs_tol=1e-6)
    assert math.isclose(cal_map["bull-source.com"]["mean_return"], cal_map["bear-source.com"]["mean_return"], abs_tol=1e-9)

    # Verify exact input bar vintages persisted for 100% reproducibility
    with store.connect() as c:
        row_bear = dict(c.execute("SELECT * FROM source_outcomes WHERE event_id=?", (f"{bear_id}:BEARSYM",)).fetchone())
    assert row_bear["entry_as_of"] == d1
    assert row_bear["exit_as_of"] == d2
    assert row_bear["entry_close"] == 100.0
    assert row_bear["exit_close"] == 97.0
    assert row_bear["entry_received_at"] == rec_d1
    assert row_bear["exit_received_at"] == rec_d2
    assert row_bear["direction"] == -1.0
    assert math.isclose(row_bear["raw_return"], -0.03, abs_tol=1e-6)
    assert math.isclose(row_bear["benchmark_return"], 0.02, abs_tol=1e-6)
    assert math.isclose(row_bear["signed_return"], 0.048, abs_tol=1e-6)
    pay = json.loads(row_bear["payload"])
    assert pay["entry_close"] == 100.0 and pay["exit_close"] == 97.0 and pay["direction"] == -1.0


# ---------------------------------------------------------------------------
# 3. R3 — Causal Catalyst Timestamps & Deduplication Metadata
# ---------------------------------------------------------------------------


def test_r3_news_and_llm_catalysts_never_backdate_observed_at_and_persist_dedup_meta(tmp_path: Path):
    """Neither NewsWorker nor IntelligenceWorker (nor any SQLite trigger) may backdate
    observed_at to published_at ahead of local receipt/extraction usable_at.
    Both must persist article_id, producer_kind, and trust_weight_vintage."""
    root = tmp_path
    (root / "database").mkdir(parents=True, exist_ok=True)
    (root / "trading_control").mkdir(parents=True, exist_ok=True)
    store = DiscoveryStore(root / "database/discovery.db")
    store.add_symbol("NVDA", "core", name="NVIDIA Corporation")

    # Verify backdating trigger does not exist
    with store.connect() as c:
        trigs = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()}
    assert "catalysts_autofix_observed_at" not in trigs

    now_utc = datetime.now(timezone.utc)
    pub_dt = now_utc - timedelta(hours=5)
    rec_dt = now_utc - timedelta(minutes=2)

    # Simulate NewsWorker ingesting an RSS article published 5 hours ago
    (root / "feeds_config.json").write_text(
        json.dumps({"feeds": [{"name": "ReutersTest", "url": "https://reuters.com/rss", "domain": "reuters.com"}]}),
        encoding="utf-8",
    )
    rss_xml = (
        f"<rss><channel><item>"
        f"<title>NVIDIA beats earnings estimates and raises guidance</title>"
        f"<description>NVIDIA Corporation reported strong quarterly beat.</description>"
        f"<link>https://reuters.com/nvda-beat</link>"
        f"<pubDate>{pub_dt.strftime('%a, %d %b %Y %H:%M:%S GMT')}</pubDate>"
        f"</item></channel></rss>"
    ).encode("utf-8")

    nw = object.__new__(NewsWorker)
    nw.root = root
    nw.store = store
    nw.ledger = store
    nw.control = {"symbols": ["NVDA"], "options_core_universe": ["NVDA"]}
    nw.cfg = {"rss_workers": 2, "ticker_rss_symbols_per_cycle": 0, "headlinefeed_symbols_per_cycle": 0}
    nw.rotation = lambda syms, n, key=None: []
    nw.headlinefeed = lambda syms, catalyst_keyword=None: ([], {}, 100)
    nw._preload_spot_cache = lambda: {"NVDA": 140.0}
    nw._resolve_spot_price = lambda sym, sc: 140.0
    nw.health = lambda **kw: kw

    with patch("trading_control.news_worker.fetch", return_value=rss_xml):
        nw.cycle()

    cats_news = [c for c in store.active_catalysts() if c["id"].startswith("news:")]
    assert len(cats_news) == 1
    cn = cats_news[0]
    pn = cn["payload"]
    assert pn["producer_kind"] == "keyword"
    assert pn["article_id"]
    assert isinstance(pn["trust_weight_vintage"], dict)
    assert "weight" in pn["trust_weight_vintage"] and "as_of" in pn["trust_weight_vintage"]
    assert pn["published_at"] < pn["received_at"]
    assert pn["usable_at"] >= pn["received_at"]
    assert pn["usable_at"] >= pn["extracted_at"]
    # observed_at MUST reflect decision-usable availability, NEVER backdated to published_at 5h earlier!
    assert cn["observed_at"] == pn["usable_at"]
    assert cn["observed_at"] > pn["published_at"]

    # Now run IntelligenceWorker on the same article
    iw = object.__new__(IntelligenceWorker)
    iw.root = root
    iw.store = store
    iw.ledger = store
    iw.control = {"symbols": ["NVDA"], "options_core_universe": ["NVDA"]}
    iw.broker = MagicMock(call=MagicMock(return_value={"results": []}))
    iw.cfg = {"llm_articles_per_cycle": 5, "llm_model": "qwen2.5:7b-instruct"}
    iw.extract = lambda _art: {
        "event_type": "earnings",
        "companies": ["NVIDIA Corporation"],
        "summary": "NVIDIA beat earnings estimates and raised guidance.",
        "supporting_quote": "NVIDIA beats earnings estimates and raises guidance",
        "direction": "positive",
        "uncertainty": "low",
    }
    iw.outcomes = lambda: 0
    iw._run_downtime_intelligence = lambda **kw: {}
    iw.health = lambda **kw: kw
    iw.cycle()

    cats_llm = [c for c in store.active_catalysts() if c["id"].startswith("llm:")]
    assert len(cats_llm) == 1
    cl = cats_llm[0]
    pl = cl["payload"]
    assert pl["producer_kind"] == "llm"
    assert pl["article_id"] == pn["article_id"]
    assert isinstance(pl["trust_weight_vintage"], dict)
    assert pl["usable_at"] >= pl["extracted_at"]
    assert pl["usable_at"] >= pl["received_at"]
    assert pl["usable_at"] > pl["published_at"]
    assert cl["observed_at"] == pl["usable_at"]


# ---------------------------------------------------------------------------
# 4. D5 / H4 — OSINT Partial-Scan Veto Preservation & Politician Timing
# ---------------------------------------------------------------------------


def test_d5_h4_osint_preserves_veto_on_failed_scan_and_conservative_politician_timing(tmp_path: Path):
    """Active SEC veto MUST survive a subsequent failed SEC or sanctions/radar scan
    (never overwritten with CLEAN / veto=0). Politician trades lacking disclosure_date
    MUST use first_received_at, NEVER transaction_date or midnight UTC."""
    root = tmp_path
    (root / "database").mkdir(parents=True, exist_ok=True)
    (root / "trading_control").mkdir(parents=True, exist_ok=True)
    (root / "trading_control/config.json").write_text(
        json.dumps({"account_number": "123", "symbols": ["ACME"], "options_core_universe": ["ACME"]}),
        encoding="utf-8",
    )
    (root / "trading_control/discovery_config.json").write_text(
        json.dumps({"sec_user_agent": "TestAgent/1.0", "osint_batch_symbols": 4}),
        encoding="utf-8",
    )

    store = DiscoveryStore(root / "database/discovery.db")
    store.add_symbol("ACME", "core", name="ACME CORP")
    today_iso = datetime.now(timezone.utc).date().isoformat()
    store.set("sec_directory", {"ACME": {"ticker": "ACME", "title": "ACME CORP", "cik_str": 999999}})
    store.set("sec_directory_date", today_iso)
    store.set("cisa_catalog", {"vulnerabilities": []})
    store.set("cisa_date", today_iso)

    mem_db = root / "database/trading_memory.db"
    with sqlite3.connect(mem_db) as mconn:
        mconn.execute("CREATE TABLE IF NOT EXISTS _init_marker (id INTEGER PRIMARY KEY)")
        mconn.commit()

    # Cycle 1: Active adverse SEC 8-K item 4.02 (non-reliance restatement) + politician trade WITHOUT disclosure_date
    tx_10d_ago = (datetime.now(timezone.utc).date() - timedelta(days=10)).isoformat()
    sec_accept_ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    sec_adverse_payload = json.dumps({
        "filings": {
            "recent": {
                "form": ["8-K"],
                "filingDate": [today_iso],
                "acceptanceDateTime": [sec_accept_ts],
                "accessionNumber": ["0000999999-26-000001"],
                "primaryDocument": ["form8k.htm"],
                "items": [["4.02"]],
            }
        }
    })

    def _fetch_cycle1(url, **kw):
        if "data.sec.gov" in url:
            return sec_adverse_payload
        return json.dumps({"results": []})

    broker_mock = MagicMock()
    broker_mock.schemas = {"get_politician_trades": {}}
    broker_mock.call.return_value = {
        "data": {
            "trades": [{
                "symbol": "ACME",
                "politician_name": "Jane Doe",
                "party": "I",
                "transaction_type": "PURCHASE",
                "transaction_date": tx_10d_ago,
                # disclosure_date / disclosed_at intentionally ABSENT!
                "amount_range": {"min": "$100,001", "max": "$250,000"},
            }]
        }
    }

    worker = OSINTWorker(root, broker=broker_mock)
    with patch("trading_control.osint_worker.fetch", side_effect=_fetch_cycle1):
        worker.cycle()

    # Check Cycle 1: active SEC veto written + filing_accepted_at persisted + politician uses first_received_at
    with sqlite3.connect(mem_db) as mconn:
        mconn.row_factory = sqlite3.Row
        r1 = dict(mconn.execute("SELECT * FROM osint_radar_signals WHERE symbol='ACME'").fetchone())
    assert r1["risk_veto"] == 1
    assert "4.02" in r1["veto_reason"]
    assert r1["source_status"] == "OK"
    assert r1["veto_preserved_from_prior"] == 0

    with store.connect() as c:
        sec_cat = dict(c.execute("SELECT * FROM catalysts WHERE symbol='ACME' AND kind='sec_8-K'").fetchone())
        pol_cat = dict(c.execute("SELECT * FROM catalysts WHERE symbol='ACME' AND kind='politician_trade'").fetchone())
    sec_pay = json.loads(sec_cat["payload"])
    assert sec_pay["filing_accepted_at"] == sec_accept_ts
    assert sec_pay["first_received_at"]
    assert sec_pay["usable_at"] >= sec_pay["first_received_at"]

    pol_pay = json.loads(pol_cat["payload"])
    assert pol_pay["disclosed_at"] is None
    assert pol_pay["first_received_at"]
    assert pol_pay["usable_at"] == pol_pay["first_received_at"]
    # NEVER fell back to transaction_date (10 days ago) or midnight UTC!
    assert pol_cat["observed_at"] == pol_pay["first_received_at"]
    assert not pol_cat["observed_at"].startswith(tx_10d_ago)
    assert not pol_cat["observed_at"].endswith("T00:00:00+00:00")

    # Cycle 2: SEC outage (ConnectionError) AND OSINTRadar unavailable -> MUST preserve prior veto!
    def _fetch_sec_fail(url, **kw):
        if "data.sec.gov" in url:
            raise ConnectionError("SEC EDGAR 503 outage")
        return json.dumps({"results": []})

    with patch("trading_control.osint_worker.fetch", side_effect=_fetch_sec_fail):
        with patch.dict(sys.modules, {"osint_radar": None}):
            worker.cycle()

    with sqlite3.connect(mem_db) as mconn:
        mconn.row_factory = sqlite3.Row
        r2 = dict(mconn.execute("SELECT * FROM osint_radar_signals WHERE symbol='ACME'").fetchone())
    assert r2["risk_veto"] == 1, "Active SEC veto was erased by failed scan!"
    assert "4.02" in r2["veto_reason"]
    assert r2["veto_preserved_from_prior"] == 1
    assert r2["source_status"] in ("UNKNOWN", "DEGRADED")
    assert "OFAC=CLEAN" not in r2["summary"]
    assert "OFAC=UNKNOWN" in r2["summary"]

    # Cycle 3: Positive clearance (both SEC fetch and sanctions check succeed with no adverse items)
    sec_clean_payload = json.dumps({
        "filings": {"recent": {"form": [], "filingDate": [], "acceptanceDateTime": [], "accessionNumber": [], "primaryDocument": [], "items": []}}
    })
    with patch("trading_control.osint_worker.fetch", side_effect=lambda u, **kw: sec_clean_payload if "data.sec.gov" in u else json.dumps({"results": []})):
        worker.cycle()

    with sqlite3.connect(mem_db) as mconn:
        mconn.row_factory = sqlite3.Row
        r3 = dict(mconn.execute("SELECT * FROM osint_radar_signals WHERE symbol='ACME'").fetchone())
    assert r3["risk_veto"] == 0
    assert r3["veto_preserved_from_prior"] == 0
    assert r3["source_status"] == "OK"


# ---------------------------------------------------------------------------
# 5. R1 / R2 / R4 — Equity Research Admission, CPCV vs Forward OOS, & Digest
# ---------------------------------------------------------------------------


def _make_synthetic_daily_rows_zero_holdout_trades(n_dates: int = 210, syms=("AAPL", "NVDA", "MSFT", "AMD")):
    """Constructs a dataset with a profitable development segment (>=20 signals at p>=0.60)
    followed by an untouched chronological holdout segment where features sit near 0 so
    predicted probabilities stay ~0.45-0.55 and ZERO holdout trades fire at p >= 0.60."""
    import random

    rng = random.Random(1234)
    base = datetime(2025, 1, 2, tzinfo=timezone.utc)
    split_idx = int(n_dates * 0.8)
    rows = []
    for d in range(n_dates):
        as_of = (base + timedelta(days=d)).strftime("%Y-%m-%dT00:00:00Z")
        lbl_end = (base + timedelta(days=d + 5)).strftime("%Y-%m-%dT00:00:00Z")
        for s_i, sym in enumerate(syms):
            if d < split_idx:
                # Clear linear signal in dev so model reaches p >= 0.60 frequently with positive net return
                sig = 1.0 if ((d + s_i) % 2 == 0) else -1.0
                f0 = sig * (0.12 + rng.uniform(0.0, 0.04))
                f1 = sig * (0.20 + rng.uniform(0.0, 0.05))
                f2 = 0.015 + rng.uniform(0.0, 0.005)
                gross = 0.045 if sig > 0 else -0.040
            else:
                # Holdout regime: muted / mildly negative features -> predicted p < 0.55 -> ZERO trades at p >= 0.60!
                f0 = -0.04 + rng.uniform(-0.01, 0.01)
                f1 = -0.06 + rng.uniform(-0.01, 0.01)
                f2 = 0.018
                gross = 0.01 if (d + s_i) % 2 == 0 else -0.015
            rows.append({
                "symbol": sym,
                "as_of": as_of,
                "label_end": lbl_end,
                "label_matured": True,
                "features": [round(f0, 6), round(f1, 6), round(f2, 6)],
                "open": 100.0,
                "high": 102.0,
                "low": 98.0,
                "close": 100.0,
                "volume": 1_000_000.0,
                "gross_return": gross,
                "net_return": gross - 0.002,
                "next_open_gross_return": gross * 0.9,
                "next_open_net_return": gross * 0.9 - 0.002,
                "execution_mark_convention": EXECUTION_MARK_CONVENTION,
                "observed": True,
                "synthetic": False,
            })
    return rows


def test_r1_profitable_dev_with_zero_holdout_trades_rejected_from_pilot_and_formal_promote(tmp_path: Path):
    """A dataset with profitable development walk-forward signals but ZERO holdout trades at p >= 0.60
    MUST be rejected from pilot (empty_holdout_trade_ledger), kept in shadow, and production promotion
    MUST require formal promote_model() passing promotion_check()."""
    rows = _make_synthetic_daily_rows_zero_holdout_trades()
    rep = evaluate_walk_forward(rows, cost_bps=20, calibrate_platt=True, entry_threshold=0.60, min_holdout_signals=5)

    # Profitable dev set...
    assert len(rep["walk_forward_net_returns"]) >= 20
    assert sum(rep["walk_forward_net_returns"]) / len(rep["walk_forward_net_returns"]) > 0.0
    assert rep["dev_gate_passed"] is True
    # ...but EMPTY holdout trade ledger -> MUST reject pilot!
    assert rep["holdout_signals"] == 0
    assert rep["holdout_gate_passed"] is False
    assert rep["pilot_eligible"] is False
    assert rep["rejection_reason"] == "empty_holdout_trade_ledger"

    # Immutable bundle binding verifiable across dataset + evaluation report + model
    assert rep["cohort_id"] == rep["model"]["cohort_id"]
    assert rep["dataset_sha256"] == rep["model"]["dataset_sha256"]
    chk = verify_bundle_integrity(rows, rep, rep["model"])
    assert chk["valid"] is True

    # Formal promote_model() rejects pilot promotion on empty holdout AND rejects production without 100+ trades / 20 sessions
    ledger = Ledger(tmp_path / "control.db")
    rej = promote_model(ledger, rep["model"]["version"], rep, target_status="pilot", raise_on_reject=False)
    assert rej["promoted"] is False
    assert rej["status"] == "shadow"
    assert rej["live_eligible"] is False
    assert rej["rejection_reason"] == "empty_holdout_trade_ledger"
    assert ledger.model(rep["model"]["version"]) is None

    with pytest.raises(ValueError):
        promote_model(ledger, rep["model"]["version"], rep, target_status="production", raise_on_reject=True)

    # Full valid evidence passes formal promote_model -> production
    today_d = datetime.now(timezone.utc).date()
    valid_evidence = {
        "model_version": rep["model"]["version"],
        "cohort_id": rep["cohort_id"],
        "dataset_sha256": rep["dataset_sha256"],
        "real_observed_data": True,
        "untouched_holdout": True,
        "costs_included": True,
        "execution_tests_passed": True,
        "accounting_reconciled": True,
        "baseline_comparison_passed": True,
        "leakage_checks_passed": True,
        "out_of_sample_net_pnl": [0.02] * 110,
        "shadow_session_dates": [(today_d - timedelta(days=i + 1)).isoformat() for i in range(25)],
        "max_drawdown_fraction": 0.05,
        "holdout_signals": 12,
    }
    ok_prod = promote_model(
        ledger,
        rep["model"]["version"],
        valid_evidence,
        target_status="production",
        cohort_id=rep["cohort_id"],
        dataset_sha256=rep["dataset_sha256"],
    )
    assert ok_prod["promoted"] is True
    assert ok_prod["status"] == "production"
    assert ledger.model(rep["model"]["version"])["status"] == "production"


def test_r2_cpcv_vs_strict_forward_oos_and_locked_incumbent_comparator():
    """CPCV diagnostics aggregate each unique (as_of, symbol) once, separate cpcv_* from
    strictly forward walk-forward OOS metrics, and compare challenger vs incumbent on
    the exact same locked OOS rows (ignoring stale stored Briers from other periods)."""
    import random

    rng = random.Random(2026)
    base = datetime(2025, 3, 1, tzinfo=timezone.utc)
    rows = []
    for d in range(35):
        as_of = (base + timedelta(days=d)).strftime("%Y-%m-%dT00:00:00Z")
        lbl_end = (base + timedelta(days=d + 3)).strftime("%Y-%m-%dT00:00:00Z")
        for s_i in range(16):
            x0 = rng.gauss(0.0, 1.2)
            x1 = rng.gauss(0.0, 1.2)
            # Strong nonlinear XOR/product signal
            score = 1.6 * (x0 * x1)
            gross = 0.03 if score > 0 else -0.025
            feats = [round(x0, 5), round(x1, 5)] + [round(rng.gauss(0.0, 0.5), 5) for _ in range(8)]
            rows.append({
                "symbol": f"S{s_i:02d}",
                "as_of": as_of,
                "label_end": lbl_end,
                "label_matured": True,
                "features": feats,
                "open": 50.0,
                "high": 51.0,
                "low": 49.0,
                "close": 50.0,
                "volume": 500_000.0,
                "gross_return": gross,
                "net_return": gross - 0.002,
                "observed": True,
                "synthetic": False,
            })

    # Construct a weak incumbent carrying a misleading stale stored cpcv_brier=0.01 from another period
    weak_incumbent = {
        "kind": "orthogonal_ridge_logistic_10d",
        "version": "stale_incumbent_v0",
        "weights": [0.0] * 10,
        "intercept": 0.0,
        "mean": [0.0] * 10,
        "scale": [1.0] * 10,
        "cpcv_brier": 0.01,  # Bogus stale stored metric from a different period!
    }

    rep = evaluate_cpcv_nonlinear(
        rows,
        n_splits=5,
        embargo_sessions=2,
        cost_bps=20,
        n_members=3,
        hidden_dims=(16, 8),
        epochs=15,
        seed=42,
        device="numpy",
        incumbent_model=weak_incumbent,
    )

    # R2 assertions: unique rows counted once, strictly < 4x raw scored predictions
    assert rep["cpcv_unique_rows"] == len(rows)
    assert rep["cpcv_scored_predictions"] > rep["cpcv_unique_rows"]
    assert rep["oos_samples"] == rep["cpcv_unique_rows"]
    assert rep["cpcv_folds"] == 10
    assert rep["trial_count"] >= 30
    assert rep["forward_oos_unique_rows"] > 0
    assert rep["forward_oos_brier"] is not None
    # walk_forward_signals on model comes strictly from forward OOS, NOT 4x-inflated CPCV
    assert rep["model"]["walk_forward_signals"] == rep["forward_oos_signals"]
    assert rep["model"]["walk_forward_brier"] == rep["forward_oos_brier"]
    assert rep["model"]["cpcv_unique_rows"] == rep["cpcv_unique_rows"]
    assert rep["model"]["cpcv_scored_predictions"] == rep["cpcv_scored_predictions"]

    # Locked challenger-vs-incumbent comparison ignores stale incumbent cpcv_brier=0.01!
    cmp = compare_models_locked_oos(rep["model"], weak_incumbent, rows[-160:], min_brier_improvement=0.001)
    assert cmp["protocol"] == "locked_identical_oos"
    assert cmp["locked_row_count"] == 160
    assert cmp["incumbent_brier"] >= 0.24  # Actual constant-0.50 Brier on locked rows, NOT 0.01!
    assert cmp["challenger_brier"] < cmp["incumbent_brier"]
    assert cmp["challenger_beats_incumbent"] is True


def test_r4_dataset_digest_sensitive_to_high_volume_and_archives_pre_watermark_revisions(tmp_path: Path):
    """Changing a single historical high or volume with UNCHANGED close MUST change
    dataset_sha256 / cohort_id, and ResearchService MUST archive pre-watermark bar
    revisions and keep empty-holdout candidates in shadow."""
    # Part A: Direct digest sensitivity check (identical closes, single high/volume edit)
    base_rows = _make_synthetic_daily_rows_zero_holdout_trades(n_dates=190, syms=("AAPL", "NVDA"))
    dig_orig = compute_dataset_digest(base_rows)

    edited_high = [dict(r) for r in base_rows]
    edited_high[10]["high"] = float(edited_high[10]["high"]) + 1.25  # Close completely unchanged!
    dig_high = compute_dataset_digest(edited_high)
    assert dig_high["dataset_sha256"] != dig_orig["dataset_sha256"]
    assert dig_high["cohort_id"] != dig_orig["cohort_id"]

    edited_vol = [dict(r) for r in base_rows]
    edited_vol[25]["volume"] = float(edited_vol[25]["volume"]) + 500_000.0  # Close completely unchanged!
    dig_vol = compute_dataset_digest(edited_vol)
    assert dig_vol["dataset_sha256"] != dig_orig["dataset_sha256"]
    assert dig_vol["dataset_sha256"] != dig_high["dataset_sha256"]

    # Part B: End-to-end ResearchService cycle verifying pre-watermark revision archiving,
    # immutable bundle pairing, execution_mark_convention + next_open diagnostic, and shadow rejection
    root = tmp_path / "rs_root"
    (root / "trading_control").mkdir(parents=True, exist_ok=True)
    (root / "database").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    syms = ["AAPL", "NVDA", "MSFT", "AMD"]
    (root / "trading_control/config.json").write_text(
        json.dumps({"account_number": "123", "symbols": syms, "options_core_universe": syms, "min_holdout_signals": 5}),
        encoding="utf-8",
    )
    DiscoveryStore(root / "database/discovery.db")

    # Build 220 flat/choppy bars where dev may vary slightly and holdout stays muted (0 trades at p>=0.60)
    base_day = datetime(2025, 1, 2, tzinfo=timezone.utc)
    bars_by_sym = {}
    for s_i, sym in enumerate(syms):
        px = 100.0 + s_i * 5.0
        b_list = []
        for d in range(220):
            dt_s = (base_day + timedelta(days=d)).strftime("%Y-%m-%dT00:00:00Z")
            # Alternating small noise so predicted probabilities stay near 0.50 (0 holdout signals at p>=0.60)
            step = 1.003 if ((d + s_i) % 2 == 0) else 0.9975
            px = round(px * step, 4)
            b_list.append({
                "begins_at": dt_s,
                "open_price": str(round(px * 0.998, 4)),
                "high_price": str(round(px * 1.01, 4)),
                "low_price": str(round(px * 0.99, 4)),
                "close_price": str(px),
                "volume": 1_000_000 + d * 100 + s_i * 10_000,
            })
        bars_by_sym[sym] = b_list

    fake_broker = MagicMock()
    fake_broker.schemas = {}
    fake_broker.call.side_effect = lambda m, p: (
        {"results": [{"symbol": s, "bars": bars_by_sym[s]} for s in p["symbols"] if s in bars_by_sym]}
        if m == "get_equity_historicals"
        else {}
    )

    rs = ResearchService(root, broker=fake_broker)
    now_after_close = datetime(2025, 9, 1, 22, 0, 0, tzinfo=timezone.utc)
    st1 = rs.cycle(now=now_after_close)
    assert st1["execution_mark_convention"] == EXECUTION_MARK_CONVENTION
    sha1 = st1["dataset_sha256"]

    # Check bundle integrity on disk
    ds_disk = json.loads((root / "database/research/baseline_dataset.json").read_text(encoding="utf-8"))
    eval_disk = json.loads((root / "database/research/baseline_evaluation.json").read_text(encoding="utf-8"))
    cand_disk = json.loads((root / "database/research/baseline_candidate.json").read_text(encoding="utf-8"))
    assert ds_disk[0]["execution_mark_convention"] == EXECUTION_MARK_CONVENTION
    assert ds_disk[0]["next_open_net_return"] is not None
    assert eval_disk["cohort_id"] == cand_disk["cohort_id"]
    assert eval_disk["dataset_sha256"] == cand_disk["dataset_sha256"]
    assert verify_bundle_integrity(ds_disk, eval_disk, cand_disk, universe_symbols=syms)["valid"] is True

    # With 0 holdout trades on flat/choppy data, candidate MUST stay shadow (not pilot)
    if eval_disk["holdout_signals"] < 5:
        assert cand_disk["status"] == "shadow"
        assert cand_disk["live_eligible"] is False
        assert cand_disk["rejection_reason"] is not None

    # Now mutate ONLY a pre-watermark bar's high and volume (leaving close & watermark completely unchanged!)
    bars_by_sym["AAPL"][50]["high_price"] = str(round(float(bars_by_sym["AAPL"][50]["high_price"]) + 2.50, 4))
    bars_by_sym["AAPL"][50]["volume"] = int(bars_by_sym["AAPL"][50]["volume"]) + 777_777

    # Advance clock to next trading session after close so cycle runs historical pull
    st2 = rs.cycle(now=datetime(2025, 9, 2, 22, 0, 0, tzinfo=timezone.utc))
    assert st2["revisions_archived"] >= 1
    assert st2["dataset_sha256"] != sha1

    # Verify the pre-watermark revision was archived into observed/bars JSONL with is_revision=True
    archived_lines = []
    for p_jsonl in (root / "database/observed/bars").rglob("*.jsonl"):
        for line in p_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                archived_lines.append(json.loads(line))
    rev_rows = [r for r in archived_lines if r.get("is_revision") is True and r.get("symbol") == "AAPL"]
    assert len(rev_rows) >= 1
    assert rev_rows[0]["as_of"] == bars_by_sym["AAPL"][50]["begins_at"]
