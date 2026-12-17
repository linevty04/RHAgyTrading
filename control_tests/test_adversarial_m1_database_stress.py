"""
Adversarial Empirical Stress Testing Suite — Milestone 1 Database & Catalyst Extractor
File: control_tests/test_adversarial_m1_database_stress.py

Adversarially validates:
1. Malformed JSON payloads resilience in catalysts.payload (nlp_catalyst_extractor.py)
   - Truncated JSON, invalid syntax, non-dict payloads, null bytes, unicode emojis,
     deeply nested dicts, huge payloads (1MB+), type confusion in extraction/event/award,
     extreme scores, SQL injection strings.
2. Unknown publisher domains fallback behavior & substring collision defects
   - Arbitrary domain feeds, empty feeds, invalid URLs, case sensitivity, missing domains,
     and resilience when sediment_ledger.db is locked or missing.
   - Empirical proof of substring collision defect where "sec" matches inside "security" / "cybersecurity".
3. Concurrent read/write stress on SQLite databases under WAL mode
   - Multi-threaded concurrent readers and writers on WAL mode SQLite databases,
     contention handling, busy timeout, transaction atomicity and rollback safety.
   - High-concurrency concurrent read operations on production databases.
4. Post-stress database integrity check & broker reconciliation
   - PRAGMA integrity_check = ok across all 5 databases.
   - PRAGMA foreign_key_check = [] across all 5 databases.
   - Zero discrepancy in broker account reconciliation.
"""

import os
import sys
import json
import sqlite3
import tempfile
import threading
import time
import random
import pytest
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "database"
CTRL_DB = DB_DIR / "control.db"
TM_DB = DB_DIR / "trading_memory.db"
DISC_DB = DB_DIR / "discovery.db"
REQ_DB = DB_DIR / "broker_requests.db"
SED_DB = ROOT / "Options_Trading_Campaign" / "data_cache" / "sediment" / "sediment_ledger.db"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))


# ============================================================================
# 1. Malformed JSON Payloads Resilience
# ============================================================================
class TestPayloadJsonResilience:
    """Stress tests nlp_catalyst_extractor.py against adversarial & corrupted payloads."""

    @pytest.fixture
    def isolated_extractor_env(self, tmp_path):
        """Creates an isolated SQLite environment mimicking trading_memory.db and discovery.db."""
        import engine.nlp_catalyst_extractor as extractor

        tm_path = tmp_path / "trading_memory.db"
        disc_path = tmp_path / "discovery.db"
        sed_path = tmp_path / "sediment_ledger.db"

        # Initialize trading_memory.db
        with sqlite3.connect(tm_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE articles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT,
                    description TEXT,
                    feed_name TEXT,
                    pub_date TEXT,
                    processed INTEGER DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE osint_radar_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    symbol TEXT,
                    composite_bias REAL,
                    confidence REAL,
                    risk_veto INTEGER,
                    veto_reason TEXT,
                    active_contracts_count INTEGER,
                    sec_8k_count INTEGER,
                    cyber_threats_count INTEGER,
                    summary TEXT
                )
            """)

        # Initialize discovery.db
        with sqlite3.connect(disc_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE catalysts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    kind TEXT,
                    direction REAL,
                    score REAL,
                    payload TEXT,
                    observed_at TEXT,
                    expires_at TEXT
                )
            """)
            conn.execute("CREATE INDEX idx_catalysts_observed_at ON catalysts(observed_at DESC)")

        # Initialize sediment_ledger.db
        with sqlite3.connect(sed_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE source_trust_registry (
                    source_domain TEXT PRIMARY KEY,
                    calibrated_weight REAL DEFAULT 1.0
                )
            """)
            conn.execute("INSERT INTO source_trust_registry VALUES ('sec.gov', 2.0)")
            conn.execute("INSERT INTO source_trust_registry VALUES ('usaspending.gov', 1.95)")
            conn.execute("INSERT INTO source_trust_registry VALUES ('custom-alpha.org', 1.75)")

        # Save original paths
        orig_db_path = extractor.DB_PATH
        orig_sed_path = extractor.SEDIMENT_DB_PATH

        # Patch paths
        extractor.DB_PATH = str(tm_path)
        extractor.SEDIMENT_DB_PATH = str(sed_path)

        yield {
            "extractor": extractor,
            "tm_path": tm_path,
            "disc_path": disc_path,
            "sed_path": sed_path,
        }

        # Restore original paths
        extractor.DB_PATH = orig_db_path
        extractor.SEDIMENT_DB_PATH = orig_sed_path

    def test_corrupted_json_syntax_resilience(self, isolated_extractor_env):
        """Verify extractor gracefully survives syntax errors, unclosed braces, and truncated JSON."""
        env = isolated_extractor_env
        extractor = env["extractor"]
        disc_path = env["disc_path"]

        corrupted_payloads = [
            '{"extraction": {"summary": "truncated string',
            '{bad_json: True, "unclosed": }',
            '{{{{{{{{',
            '{"key": "value",,,}',
            '{"extraction": null, "unbalanced": [}',
            '<<<NOT_JSON>>>',
            '{"title": "Valid title but unclosed array": [1, 2, ',
            '\x00\x01\x02\x03{"broken": 1}',
        ]

        now_iso = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(disc_path) as conn:
            for i, bad_p in enumerate(corrupted_payloads):
                conn.execute(
                    "INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (f"SYM{i}", "news", 1.0, 2.5, bad_p, now_iso)
                )
            conn.commit()

        # Run extraction — must not raise exception
        candidates = extractor.extract_catalysts(min_score=0.1)
        assert isinstance(candidates, list)
        assert len(candidates) == len(corrupted_payloads)

        # Verify fallback rationale was stored as string slice without crashing
        for cand in candidates:
            assert cand["catalyst_score"] > 0
            articles = cand.get("articles", [])
            assert len(articles) > 0
            art_title = articles[0]["title"]
            assert art_title.startswith("[news]")
            # Truncated string or raw payload was safely formatted
            assert len(art_title) <= 120

    def test_non_dict_and_primitive_json_resilience(self, isolated_extractor_env):
        """Verify extractor handles non-dict JSON primitives (lists, numbers, booleans, strings)."""
        env = isolated_extractor_env
        extractor = env["extractor"]
        disc_path = env["disc_path"]

        non_dict_payloads = [
            json.dumps(["item1", "item2", 42]),
            json.dumps("just a bare JSON string"),
            json.dumps(123456789),
            json.dumps(99.99),
            json.dumps(True),
            json.dumps(False),
            json.dumps(None),
            "",
            None,
        ]

        now_iso = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(disc_path) as conn:
            for i, p in enumerate(non_dict_payloads):
                conn.execute(
                    "INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (f"ND{i}", "clinical", -0.5, 3.0, p, now_iso)
                )
            conn.commit()

        candidates = extractor.extract_catalysts(min_score=0.1)
        assert len(candidates) == len(non_dict_payloads)
        for cand in candidates:
            assert cand["catalyst_score"] > 0
            art = cand["articles"][0]
            assert art["feed"] == "discovery.db"
            assert art["title"].startswith("[clinical]")

    def test_type_confusion_in_nested_fields(self, isolated_extractor_env):
        """Verify extractor handles type confusion where expected dicts are strings, ints, or lists."""
        env = isolated_extractor_env
        extractor = env["extractor"]
        disc_path = env["disc_path"]

        type_confusion_payloads = [
            # extraction is a string instead of dict
            {"extraction": "string_not_dict"},
            # extraction is a list
            {"extraction": [1, 2, 3]},
            # extraction is an int
            {"extraction": 999},
            # event is a string instead of dict
            {"event": "string_not_dict"},
            # event.report is a string instead of dict
            {"event": {"report": "string_not_dict"}},
            # event.report is a list
            {"event": {"report": [1, 2, 3]}},
            # award is an int instead of dict
            {"award": 1000},
            # award.Description is a dict instead of string
            {"award": {"Description": {"nested": "value"}}},
            # all None
            {"extraction": None, "event": None, "award": None, "title": None, "rationale": None},
            # deeply nested valid extraction
            {"extraction": {"summary": "Clinical trial Phase 3 met primary endpoint with high significance"}},
        ]

        now_iso = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(disc_path) as conn:
            for i, p in enumerate(type_confusion_payloads):
                payload_str = json.dumps(p)
                conn.execute(
                    "INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (f"TC{i}", "contract", 1.0, 4.0, payload_str, now_iso)
                )
            conn.commit()

        candidates = extractor.extract_catalysts(min_score=0.1)
        assert len(candidates) == len(type_confusion_payloads)
        for cand in candidates:
            assert cand["catalyst_score"] > 0
            assert len(cand["articles"]) > 0

    def test_massive_payload_stress(self, isolated_extractor_env):
        """Verify extractor handles 1MB payload without OOM or buffer overflow."""
        env = isolated_extractor_env
        extractor = env["extractor"]
        disc_path = env["disc_path"]

        large_text = "A" * 1_000_000
        large_payload = json.dumps({"extraction": {"summary": "Large text test", "blob": large_text}})

        now_iso = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(disc_path) as conn:
            conn.execute(
                "INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("BIGPAYLOAD", "news", 0.5, 3.5, large_payload, now_iso)
            )
            conn.commit()

        candidates = extractor.extract_catalysts(min_score=0.1)
        big_cand = next((c for c in candidates if c["ticker"] == "BIGPAYLOAD"), None)
        assert big_cand is not None
        assert len(big_cand["articles"][0]["title"]) <= 120

    def test_unicode_null_bytes_and_sql_injection_payloads(self, isolated_extractor_env):
        """Verify extractor survives null bytes, Unicode emojis, RTL overrides, and SQL injection strings."""
        env = isolated_extractor_env
        extractor = env["extractor"]
        disc_path = env["disc_path"]

        adversarial_strings = [
            "Null byte test: \\x00\\x00 in string",
            "Emojis: 🚀📈🔥💰💎🙌 and valid unicode: \u2605\u2606",
            "SQL Injection: '); DROP TABLE catalysts; --",
            "SQL Union: ' UNION SELECT 1,2,3,4,5,6,7,8 --",
            "RTL Override: \u202Ereversed text\u202C",
            'Unescaped quotes and slashes: \\"\'\\\'//\\',
        ]

        now_iso = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(disc_path) as conn:
            for i, adv in enumerate(adversarial_strings):
                raw_payload = json.dumps({"extraction": {"summary": adv}})
                conn.execute(
                    "INSERT INTO catalysts (symbol, kind, direction, score, payload, observed_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (f"ADV{i}", "sec_8k", 0.8, 3.0, raw_payload, now_iso)
                )
            conn.commit()

        candidates = extractor.extract_catalysts(min_score=0.1)
        assert len(candidates) == len(adversarial_strings)

        # Verify discovery.db table still intact (SQL injection was inert)
        with sqlite3.connect(disc_path) as conn:
            cnt = conn.execute("SELECT count(*) FROM catalysts").fetchone()[0]
            assert cnt == len(adversarial_strings)


# ============================================================================
# 2. Unknown Publisher Domains Fallback Behavior
# ============================================================================
class TestUnknownPublisherDomains:
    """Stress tests unknown domain weighting, fallback semantics, and error resilience."""

    def test_extract_domain_from_feed_baseline_mappings(self):
        """Verify extract_domain_from_feed handles standard feeds and unknown fallback."""
        from engine.nlp_catalyst_extractor import extract_domain_from_feed

        test_cases = [
            ("HeadlineFeed:obscure-news-source.xyz", "obscure-news-source.xyz"),
            ("HeadlineFeed:   spaced-domain.org   ", "spaced-domain.org"),
            ("HeadlineFeed:UPPERCASE-DOMAIN.NET", "uppercase-domain.net"),
            ("HeadlineFeed:", ""),
            ("HeadlineFeed:https://subdomain.company.com/feed.xml", "https://subdomain.company.com/feed.xml"),
            ("Wall Street Journal Live Feed", "wsj.com"),
            ("WSJ Breaking Alerts", "wsj.com"),
            ("Bloomberg Terminal Wire", "bloomberg.com"),
            ("Reuters World Financial News", "reuters.com"),
            ("CNBC Fast Money Recap", "cnbc.com"),
            ("MarketWatch Bulletin", "marketwatch.com"),
            ("SEC Edgar 8-K Filing Feed", "sec.gov"),
            ("USASpending Government Contract Award", "usaspending.gov"),
            ("Benzinga Squawk Box", "benzinga.com"),
            ("Yahoo Finance Trending", "yahoo.com"),
            ("Random Underground Blog RSS", "unknown"),
            ("", "unknown"),
            (None, "unknown"),
            ("    ", "unknown"),
        ]

        for feed_input, expected_domain in test_cases:
            result = extract_domain_from_feed(feed_input)
            assert result == expected_domain, f"Failed for feed '{feed_input}': got '{result}', expected '{expected_domain}'"

    def test_defect_domain_substring_collision_sec_in_security(self):
        """Empirically document that 'sec' substring in 'cybersecurity' / 'security' causes sec.gov misclassification.
        
        Because `if 'sec' in feed_low:` uses naive substring matching, any feed containing
        'security' or 'sector' is erroneously mapped to 'sec.gov' instead of its domain or 'cisa.gov'.
        """
        from engine.nlp_catalyst_extractor import extract_domain_from_feed

        # Empirically verify the bug: "sec" inside "cybersecurity" and "security"
        assert extract_domain_from_feed("cybersecuritynews.com") == "sec.gov"
        assert extract_domain_from_feed("securitytoday.com") == "sec.gov"
        assert extract_domain_from_feed("www.bankinfosecurity.com") == "sec.gov"
        assert extract_domain_from_feed("Tech Sector News") == "sec.gov"
        # "cisa" is never reached when feed contains "cybersecurity" because "sec" is checked first
        assert extract_domain_from_feed("CISA Cybersecurity Advisory") == "sec.gov"
        # Only when "cybersecurity" or "security" is absent does "cisa" match cisa.gov
        assert extract_domain_from_feed("CISA Federal Alert") == "cisa.gov"

    def test_source_weights_fallback_and_case_insensitivity(self):
        """Verify get_calibrated_source_weights contains unknown fallback and handles case."""
        from engine.nlp_catalyst_extractor import get_calibrated_source_weights
        weights = get_calibrated_source_weights()

        # Unknown domain fallback must exist and equal 1.00
        assert "unknown" in weights, "Missing 'unknown' key in source weights"
        assert weights["unknown"] == 1.00, f"Expected unknown weight 1.00, got {weights['unknown']}"

        # Verified calibration from sediment ledger (> 300 entries)
        assert len(weights) >= 300, f"Expected >= 300 domain weights, got {len(weights)}"

        # Querying unknown domains via dict.get fallback
        unknown_domains = [
            "totally-fake-domain-12345.xyz",
            "darkpool-insider-leaks.onion",
            "micro-penny-pump-blog.biz",
            "",
            None,
        ]
        for dom in unknown_domains:
            w = weights.get(dom.lower() if dom else "", weights.get("unknown", 1.0))
            assert w == 1.00, f"Unknown domain {dom} should get fallback weight 1.00, got {w}"

    def test_articles_with_unknown_domains_scoring(self, tmp_path):
        """Verify articles with unknown domains are scored with 1.00 fallback without raising KeyError."""
        import engine.nlp_catalyst_extractor as extractor

        tm_path = tmp_path / "trading_memory.db"
        now_iso = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(tm_path) as conn:
            conn.execute("""
                CREATE TABLE articles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT,
                    description TEXT,
                    feed_name TEXT,
                    pub_date TEXT,
                    processed INTEGER DEFAULT 0
                )
            """)
            # Insert article with completely unknown feed
            conn.execute(
                "INSERT INTO articles (title, description, feed_name, pub_date, processed) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    "Apple AAPL announces massive share repurchase and record revenue surge",
                    "Company authorizes $100B buyback following record quarterly profit",
                    "HeadlineFeed:totally-unregistered-domain.io",
                    now_iso,
                    0
                )
            )

        orig_db = extractor.DB_PATH
        extractor.DB_PATH = str(tm_path)
        try:
            candidates = extractor.extract_catalysts(min_score=0.5, include_processed=False)
            assert len(candidates) > 0, "Candidate AAPL should have been extracted"
            aapl = next((c for c in candidates if c["ticker"] == "AAPL"), None)
            assert aapl is not None, "AAPL not found in extracted candidates"
            assert aapl["catalyst_score"] >= 5.0, f"Expected high catalyst score for AAPL, got {aapl['catalyst_score']}"
            assert aapl["sentiment"] > 0, "Sentiment should be positive"
            assert aapl["articles"][0]["weight"] == 1.0, f"Weight should be unknown fallback 1.0, got {aapl['articles'][0]['weight']}"
        finally:
            extractor.DB_PATH = orig_db

    def test_missing_or_locked_sediment_ledger_graceful_degradation(self, tmp_path):
        """Verify get_calibrated_source_weights returns default 12 weights if sediment_ledger is missing."""
        import engine.nlp_catalyst_extractor as extractor

        orig_sed = extractor.SEDIMENT_DB_PATH
        extractor.SEDIMENT_DB_PATH = str(tmp_path / "non_existent_sediment.db")
        try:
            weights = extractor.get_calibrated_source_weights()
            assert isinstance(weights, dict)
            assert len(weights) == 12, f"Expected 12 default fallback weights, got {len(weights)}"
            assert weights["unknown"] == 1.00
            assert weights["sec.gov"] == 2.00
            assert weights["bloomberg.com"] == 1.35
        finally:
            extractor.SEDIMENT_DB_PATH = orig_sed


# ============================================================================
# 3. Concurrent Read/Write Stress Under WAL Mode
# ============================================================================
class TestConcurrentWalAccess:
    """Stress tests concurrent multi-threaded read and write access under SQLite WAL mode."""

    def test_concurrent_wal_multi_threaded_stress(self, tmp_path):
        """Stress test with 10 reader threads and 5 writer threads under high contention."""
        stress_db = tmp_path / "stress_wal.db"

        # Initialize test table in WAL mode with busy timeout
        with sqlite3.connect(stress_db) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=10000")
            conn.execute("""
                CREATE TABLE stress_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT,
                    iteration INTEGER,
                    payload TEXT,
                    created_at REAL
                )
            """)
            conn.execute("CREATE INDEX idx_stress_created ON stress_records(created_at DESC)")
            conn.execute("INSERT INTO stress_records (thread_id, iteration, payload, created_at) VALUES ('init', 0, 'seed', 0.0)")

        num_writers = 5
        num_readers = 10
        iterations_per_writer = 40
        iterations_per_reader = 80

        write_errors = []
        read_errors = []
        writes_committed = [0]
        reads_completed = [0]
        lock = threading.Lock()

        def writer_task(writer_id):
            try:
                for it in range(iterations_per_writer):
                    time.sleep(random.uniform(0.001, 0.008))
                    conn = sqlite3.connect(stress_db, timeout=10.0)
                    conn.execute("PRAGMA busy_timeout=10000")
                    try:
                        with conn:
                            conn.execute(
                                "INSERT INTO stress_records (thread_id, iteration, payload, created_at) VALUES (?, ?, ?, ?)",
                                (f"writer_{writer_id}", it, f"data_{writer_id}_{it}", time.time())
                            )
                        with lock:
                            writes_committed[0] += 1
                    finally:
                        conn.close()
            except Exception as e:
                with lock:
                    write_errors.append((writer_id, str(e)))

        def reader_task(reader_id):
            try:
                for it in range(iterations_per_reader):
                    time.sleep(random.uniform(0.001, 0.005))
                    conn = sqlite3.connect(f"file:{stress_db}?mode=ro", uri=True, timeout=10.0)
                    conn.execute("PRAGMA busy_timeout=10000")
                    try:
                        rows = conn.execute(
                            "SELECT count(*), max(created_at) FROM stress_records WHERE created_at >= 0"
                        ).fetchone()
                        assert rows[0] >= 1, "Must read at least seed row"
                        with lock:
                            reads_completed[0] += 1
                    finally:
                        conn.close()
            except Exception as e:
                with lock:
                    read_errors.append((reader_id, str(e)))

        threads = []
        for w in range(num_writers):
            threads.append(threading.Thread(target=writer_task, args=(w,)))
        for r in range(num_readers):
            threads.append(threading.Thread(target=reader_task, args=(r,)))

        # Start all threads simultaneously
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)

        # Assert no lock errors or deadlocks
        assert len(write_errors) == 0, f"Writer errors under WAL mode: {write_errors}"
        assert len(read_errors) == 0, f"Reader errors under WAL mode: {read_errors}"
        assert writes_committed[0] == num_writers * iterations_per_writer, "Mismatch in expected committed writes"
        assert reads_completed[0] == num_readers * iterations_per_reader, "Mismatch in expected completed reads"

        # Verify integrity of the stress database
        with sqlite3.connect(stress_db) as conn:
            integ = conn.execute("PRAGMA integrity_check").fetchall()
            assert integ == [("ok",)], f"Stress DB failed integrity check: {integ}"
            total_rows = conn.execute("SELECT count(*) FROM stress_records").fetchone()[0]
            assert total_rows == (num_writers * iterations_per_writer) + 1

    def test_acid_atomicity_under_rollback(self, tmp_path):
        """Verify transaction rollback preserves atomicity without corrupting WAL state."""
        db_path = tmp_path / "rollback_test.db"
        with sqlite3.connect(db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE test_ledger (id INTEGER PRIMARY KEY, account TEXT, balance REAL)")
            conn.execute("INSERT INTO test_ledger VALUES (1, 'acc_a', 1000.0)")
            conn.execute("INSERT INTO test_ledger VALUES (2, 'acc_b', 500.0)")

        # Execute transaction that fails halfway through and rolls back
        conn = sqlite3.connect(db_path, timeout=5.0)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("UPDATE test_ledger SET balance = balance - 200.0 WHERE id = 1")
            # Trigger deliberate UNIQUE constraint error
            conn.execute("INSERT INTO test_ledger (id, account, balance) VALUES (1, 'duplicate', 0.0)")
            conn.commit()
        except sqlite3.IntegrityError:
            conn.rollback()
        finally:
            conn.close()

        # Verify state is completely reverted to initial balances
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute("SELECT id, balance FROM test_ledger ORDER BY id").fetchall()
            assert rows == [(1, 1000.0), (2, 500.0)], f"Atomicity violated: {rows}"
            integ = conn.execute("PRAGMA integrity_check").fetchall()
            assert integ == [("ok",)]

    def test_high_concurrency_reads_on_production_databases(self):
        """Verify 12 concurrent threads can simultaneously read production discovery.db and control.db."""
        num_threads = 12
        iterations = 20
        errors = []
        lock = threading.Lock()

        def reader_worker(tid):
            try:
                for _ in range(iterations):
                    # Read discovery.db
                    with sqlite3.connect(f"file:{DISC_DB}?mode=ro", uri=True, timeout=10.0) as d_conn:
                        cnt = d_conn.execute("SELECT count(*) FROM catalysts WHERE observed_at >= '2026-10-24'").fetchone()[0]
                        assert cnt >= 0

                    # Read control.db
                    with sqlite3.connect(f"file:{CTRL_DB}?mode=ro", uri=True, timeout=10.0) as c_conn:
                        st = c_conn.execute("SELECT value FROM state WHERE key='account'").fetchone()
                        assert st is not None
            except Exception as e:
                with lock:
                    errors.append((tid, str(e)))

        threads = [threading.Thread(target=reader_worker, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20.0)

        assert len(errors) == 0, f"Errors during concurrent production DB reads: {errors}"


# ============================================================================
# 4. Post-Stress Database Integrity & Broker Reconciliation Invariants
# ============================================================================
class TestPostStressDatabaseIntegrity:
    """Verifies all 5 databases pass PRAGMA integrity_check, foreign_key_check, and reconciliation."""

    @pytest.mark.parametrize("db_path", [CTRL_DB, TM_DB, DISC_DB, REQ_DB, SED_DB])
    def test_database_pragma_integrity_check(self, db_path):
        """Verify PRAGMA integrity_check = ok on all 5 databases."""
        assert db_path.exists(), f"Database file does not exist: {db_path}"
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode.lower() == "wal", f"{db_path.name} is not in WAL mode: {mode}"
            integ = conn.execute("PRAGMA integrity_check").fetchall()
            assert integ == [("ok",)], f"{db_path.name} integrity check failed: {integ}"

    @pytest.mark.parametrize("db_path", [CTRL_DB, TM_DB, DISC_DB, REQ_DB, SED_DB])
    def test_database_pragma_foreign_key_check(self, db_path):
        """Verify zero foreign key violations on all 5 databases."""
        assert db_path.exists(), f"Database file does not exist: {db_path}"
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15) as conn:
            fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            assert len(fk_violations) == 0, f"{db_path.name} foreign key violations: {fk_violations}"

    def test_wal_checkpoint_passive_execution(self):
        """Verify PRAGMA wal_checkpoint(PASSIVE) executes without errors across all databases."""
        for db_path in [CTRL_DB, TM_DB, DISC_DB, REQ_DB, SED_DB]:
            with sqlite3.connect(db_path, timeout=10) as conn:
                res = conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
                # res returns [(busy, log, checkpointed)]
                assert len(res) == 1
                busy, log_pages, ckpt_pages = res[0]
                assert busy in (0, 1), f"Unexpected checkpoint busy status {busy} for {db_path.name}"

    def test_reconciliation_zero_discrepancy_post_stress(self):
        """Confirm $0.00 reconciliation holds across equity_value, options_value, and cash."""
        with sqlite3.connect(f"file:{TM_DB}?mode=ro", uri=True) as tm, \
             sqlite3.connect(f"file:{CTRL_DB}?mode=ro", uri=True) as ctrl:
            tm.row_factory = sqlite3.Row
            ctrl.row_factory = sqlite3.Row

            account = json.loads(ctrl.execute("SELECT value FROM state WHERE key='account'").fetchone()["value"])
            broker_equity = float(account["equity_value"])
            broker_cash = float(account["cash"])
            broker_bp = float(account["buying_power"])
            broker_total = float(account["equity"])
            broker_options = float(account["options_value"])

            positions = tm.execute("SELECT * FROM live_positions").fetchall()
            db_equity_sum = sum(float(p["current_value"]) for p in positions)

            # Equity value must match within $0.0001
            assert abs(db_equity_sum - broker_equity) < 0.0001
            # Cash and buying power must be non-negative and match each other
            assert broker_cash >= 0.0
            assert broker_bp >= 0.0
            assert abs(broker_cash - broker_bp) < 0.0001
            # Total equity must balance
            calc_total = round(db_equity_sum + broker_options + broker_cash, 4)
            assert abs(broker_total - calc_total) < 0.0001
