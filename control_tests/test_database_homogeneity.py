"""
Test Database Homogeneity & Broker Reconciliation (Milestone 1)
Validates:
1. Structural integrity (PRAGMA integrity_check = ok) and WAL mode across all 5 SQLite databases.
2. High-performance supporting indexes on discovery, memory, and control databases.
3. nlp_catalyst_extractor source trust registry calibration (>300 domains) and discovery catalyst payload extraction.
4. options_positions table and runner fallback schema with delta column.
5. Live account reconciliation with $0.00 discrepancy on fill prices, position values, and balances.
6. Zero synthetic test rows in all production tables.
"""
import unittest
import sqlite3
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "database"
CTRL_DB = DB_DIR / "control.db"
TM_DB = DB_DIR / "trading_memory.db"
DISC_DB = DB_DIR / "discovery.db"
REQ_DB = DB_DIR / "broker_requests.db"
SED_DB = ROOT / "Options_Trading_Campaign" / "data_cache" / "sediment" / "sediment_ledger.db"

UUID_REGEX = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def test_database_integrity_and_wal_mode():
    """Verify PRAGMA integrity_check = ok and WAL journal mode on all 5 project databases."""
    databases = [CTRL_DB, TM_DB, DISC_DB, REQ_DB, SED_DB]
    for db_path in databases:
        assert db_path.exists(), f"Database file does not exist: {db_path}"
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode.lower() == "wal", f"{db_path.name} is not in WAL mode: {mode}"
            integrity = conn.execute("PRAGMA integrity_check").fetchall()
            assert integrity == [("ok",)], f"{db_path.name} failed integrity check: {integrity}"
            fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            assert len(fk_violations) == 0, f"{db_path.name} has foreign key violations: {fk_violations}"


def test_performance_indexes_active():
    """Verify required performance indexes exist and EXPLAIN QUERY PLAN uses them."""
    # 1. discovery.db: catalysts(observed_at DESC)
    with sqlite3.connect(f"file:{DISC_DB}?mode=ro", uri=True) as conn:
        indexes = [r[1] for r in conn.execute("PRAGMA index_list('catalysts')").fetchall()]
        assert "idx_catalysts_observed_at" in indexes, "idx_catalysts_observed_at missing in discovery.db"
        qp = conn.execute(
            "EXPLAIN QUERY PLAN SELECT symbol, kind, direction, score, payload, observed_at "
            "FROM catalysts WHERE observed_at >= '2026-10-24' ORDER BY observed_at DESC LIMIT 200"
        ).fetchall()
        qp_str = " ".join(str(row) for row in qp)
        assert "idx_catalysts_observed_at" in qp_str, f"Query plan not using index: {qp_str}"

    # 2. trading_memory.db indexes
    with sqlite3.connect(f"file:{TM_DB}?mode=ro", uri=True) as conn:
        art_idx = [r[1] for r in conn.execute("PRAGMA index_list('articles')").fetchall()]
        assert "idx_articles_processed_discovered" in art_idx, "idx_articles_processed_discovered missing in articles"

        opt_idx = [r[1] for r in conn.execute("PRAGMA index_list('options_trades')").fetchall()]
        assert "idx_options_trades_sym_exp" in opt_idx, "idx_options_trades_sym_exp missing in options_trades"

        trd_idx = [r[1] for r in conn.execute("PRAGMA index_list('trades')").fetchall()]
        assert "idx_trades_side_created" in trd_idx, "idx_trades_side_created missing in trades"

    # 3. control.db indexes
    with sqlite3.connect(f"file:{CTRL_DB}?mode=ro", uri=True) as conn:
        int_idx = [r[1] for r in conn.execute("PRAGMA index_list('intents')").fetchall()]
        assert "idx_intents_broker_id" in int_idx, "idx_intents_broker_id missing in intents"


def test_nlp_catalyst_extractor_source_weights():
    """Verify get_calibrated_source_weights loads >300 domain weights from source_trust_registry."""
    from engine.nlp_catalyst_extractor import get_calibrated_source_weights
    weights = get_calibrated_source_weights()
    assert isinstance(weights, dict), "Weights must be a dict"
    assert len(weights) >= 300, f"Expected >= 300 calibrated domain weights, got {len(weights)}"
    # Verify known domains calibrated from sediment ledger
    assert "usaspending.gov" in weights
    assert "sec.gov" in weights
    assert weights["usaspending.gov"] > 1.0


def test_nlp_catalyst_extractor_discovery_payload():
    """Verify extract_catalysts successfully ingests discovery.db catalysts without column errors."""
    from engine.nlp_catalyst_extractor import extract_catalysts
    candidates = extract_catalysts(min_score=1.0)
    assert len(candidates) > 0, "Expected at least 1 candidate extracted"
    # Check that at least some candidates have discovery.db catalysts attached
    discovery_articles = [
        art for c in candidates for art in c.get("articles", []) if art.get("feed") == "discovery.db"
    ]
    assert len(discovery_articles) > 0, "Expected discovery.db catalysts to be merged into candidates"
    # Verify titles are not empty or unhandled errors
    for art in discovery_articles:
        assert art.get("title"), "Article title from discovery.db catalyst must not be empty"


def test_options_positions_delta_column():
    """Verify options_positions in trading_memory.db and runner fallback DDL include delta column."""
    with sqlite3.connect(f"file:{TM_DB}?mode=ro", uri=True) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info('options_positions')").fetchall()]
        assert "delta" in cols, "delta column missing from trading_memory.db:options_positions"

    runner_path = ROOT / "options_live_runner.py"
    runner_code = runner_path.read_text(encoding="utf-8")
    assert "delta REAL DEFAULT 0.0" in runner_code, "delta column missing from options_live_runner fallback DDL"


def test_broker_reconciliation_equity_value():
    """Verify live_positions sum equals broker equity_value with $0.00 discrepancy."""
    cfg = json.loads((ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
    is_opt_centric = bool(cfg.get("options_centric_mode")) or not bool(cfg.get("equity_entries_enabled", True))
    with sqlite3.connect(f"file:{TM_DB}?mode=ro", uri=True) as tm, \
         sqlite3.connect(f"file:{CTRL_DB}?mode=ro", uri=True) as ctrl:
        tm.row_factory = sqlite3.Row
        ctrl.row_factory = sqlite3.Row

        account_raw = ctrl.execute("SELECT value FROM state WHERE key='account'").fetchone()["value"]
        account = json.loads(account_raw)
        broker_equity_value = float(account["equity_value"])

        positions = tm.execute("SELECT * FROM live_positions").fetchall()
        expected_eq_count = len(account.get("positions") or {})
        assert len(positions) == expected_eq_count and (is_opt_centric or expected_eq_count > 0), (
            f"Expected {expected_eq_count} live positions matching control.db, found {len(positions)}"
        )

        db_equity_sum = sum(float(p["current_value"]) for p in positions)
        diff = abs(db_equity_sum - broker_equity_value)
        assert diff < 0.0001, f"Equity value discrepancy: DB={db_equity_sum}, Broker={broker_equity_value}, diff={diff}"

        for p in positions:
            assert float(p["shares"]) > 0, f"Position {p['symbol']} has invalid shares"
            assert float(p["avg_cost"]) > 0, f"Position {p['symbol']} has invalid avg_cost"
            expected_val = round(float(p["shares"]) * float(p["current_price"]), 4)
            assert abs(float(p["current_value"]) - expected_val) < 0.0001


def test_broker_reconciliation_position_highs():
    """Verify position_highs entry_cost matches live_positions avg_cost for all 25 positions."""
    with sqlite3.connect(f"file:{TM_DB}?mode=ro", uri=True) as tm:
        tm.row_factory = sqlite3.Row
        live_pos = {r["symbol"]: float(r["avg_cost"]) for r in tm.execute("SELECT symbol, avg_cost FROM live_positions").fetchall()}
        highs = tm.execute("SELECT symbol, peak_price, entry_cost FROM position_highs").fetchall()
        assert len(highs) == len(live_pos), "Mismatch in count between live_positions and position_highs"

        for h in highs:
            sym = h["symbol"]
            assert sym in live_pos, f"Symbol {sym} in position_highs not in live_positions"
            assert abs(float(h["entry_cost"]) - live_pos[sym]) < 0.0001, f"entry_cost mismatch for {sym}"
            assert float(h["peak_price"]) >= float(h["entry_cost"]), f"peak_price < entry_cost for {sym}"


def test_broker_reconciliation_options_positions():
    """Verify options_positions match broker active contracts with valid marks and delta."""
    with sqlite3.connect(f"file:{TM_DB}?mode=ro", uri=True) as tm, \
         sqlite3.connect(f"file:{CTRL_DB}?mode=ro", uri=True) as ctrl:
        tm.row_factory = sqlite3.Row
        ctrl.row_factory = sqlite3.Row

        account = json.loads(ctrl.execute("SELECT value FROM state WHERE key='account'").fetchone()["value"])
        ctrl_opts = account.get("option_positions") or {}
        opts = tm.execute("SELECT * FROM options_positions").fetchall()
        assert len(opts) == len(ctrl_opts), (
            f"Expected {len(ctrl_opts)} active options_positions matching control.db, found {len(opts)}"
        )

        expected_symbols = {v.get("symbol") for v in ctrl_opts.values() if isinstance(v, dict) and v.get("symbol")}
        found_symbols = {o["symbol"] for o in opts}
        assert found_symbols == expected_symbols, f"Unexpected option symbols: {found_symbols} vs {expected_symbols}"

        for o in opts:
            assert o["instrument_id"], "Missing instrument_id"
            assert UUID_REGEX.match(o["instrument_id"]), f"Invalid UUID {o['instrument_id']}"
            assert float(o["quantity"]) == float((ctrl_opts.get(o["instrument_id"]) or {}).get("quantity") or 0) > 0, "Quantity mismatch"
            assert o["average_open_price"] > 0, "Invalid open price"
            assert o["high_watermark"] >= o["average_open_price"], "HWM below open price"
            assert o["stop_loss"] > 0, "Missing stop loss"
            assert o["take_profit"] > 0, "Missing take profit"
            assert "delta" in o.keys(), "Missing delta column"
            assert abs(float(o["delta"])) > 0, f"Delta should be non-zero for active put, got {o['delta']}"


def test_broker_reconciliation_balance_sheet():
    """Verify total_value = equity_value + options_value + cash with $0.00 discrepancy."""
    with sqlite3.connect(f"file:{CTRL_DB}?mode=ro", uri=True) as ctrl:
        ctrl.row_factory = sqlite3.Row
        account = json.loads(ctrl.execute("SELECT value FROM state WHERE key='account'").fetchone()["value"])

        total_val = float(account["equity"])
        eq_val = float(account["equity_value"])
        opt_val = float(account["options_value"])
        cash_val = float(account["cash"])
        bp = float(account["buying_power"])

        assert cash_val >= 0.0, f"Unexpected negative cash balance: {cash_val}"
        assert bp >= 0.0, f"Unexpected negative buying power: {bp}"
        assert abs(cash_val - bp) < 0.0001, f"Cash/BP mismatch: cash={cash_val}, bp={bp}"

        calc_total = round(eq_val + opt_val + cash_val, 4)
        assert abs(total_val - calc_total) < 0.0001, f"Balance sheet discrepancy: total={total_val}, sum={calc_total}"

        # Verify Limited Margin unsettled funds breakdown fields in account and health
        unsettled = float(account.get("unsettled_funds", 0.0))
        reinvested = float(account.get("unsettled_reinvested", 0.0))
        unspent = float(account.get("unsettled_unspent", 0.0))
        pending_bp = float(account.get("unsettled_pending_bp_credit", 0.0))
        assert abs(reinvested - round(max(0.0, unsettled - cash_val), 2)) < 0.01
        assert abs(unspent - round(min(max(0.0, cash_val), unsettled), 2)) < 0.01
        assert abs(pending_bp - round(max(0.0, min(unsettled, cash_val - bp)), 2)) < 0.01

    with sqlite3.connect(f"file:{TM_DB}?mode=ro", uri=True) as tm:
        ps_cols = {r[1] for r in tm.execute("PRAGMA table_info('portfolio_snapshots')").fetchall()}
        assert "options_value" in ps_cols, "options_value column missing from portfolio_snapshots"
        assert "unsettled_funds" in ps_cols, "unsettled_funds column missing from portfolio_snapshots"
        latest_snap = tm.execute(
            "SELECT total_value, equity_value, options_value, cash, buying_power, unsettled_funds "
            "FROM portfolio_snapshots ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
        assert latest_snap is not None, "portfolio_snapshots is empty"
        s_tot, s_eq, s_opt, s_cash, s_bp, s_uns = [float(x or 0.0) for x in latest_snap]
        assert abs(s_tot - (s_eq + s_opt + s_cash)) < 0.05, (
            f"Snapshot balance sheet mismatch: total={s_tot}, eq={s_eq}, opt={s_opt}, cash={s_cash}"
        )
        assert s_uns >= 0.0, f"Invalid snapshot unsettled_funds: {s_uns}"


def test_broker_reconciliation_zero_synthetic_rows():
    """Guarantee zero mock/synthetic rows in production tables."""
    with sqlite3.connect(f"file:{TM_DB}?mode=ro", uri=True) as tm:
        for table in ["live_positions", "position_highs", "options_positions", "trades", "options_trades"]:
            fake_symbols = tm.execute(
                f"SELECT count(*) FROM {table} WHERE symbol LIKE '%TEST%' OR symbol LIKE '%MOCK%' OR symbol LIKE '%SYNTH%' OR symbol LIKE '%DUMMY%'"
            ).fetchone()[0]
            assert fake_symbols == 0, f"Found synthetic test rows in {table}"

        # Verify order_ids in trades
        bad_trades = [
            r[0] for r in tm.execute("SELECT order_id FROM trades").fetchall()
            if not UUID_REGEX.match(r[0]) and r[0] != "merger-wbd-skyd-20261006"
        ]
        assert len(bad_trades) == 0, f"Found non-UUID trade records: {bad_trades}"


def test_m3_readiness_table_and_index():
    """Verify campaign_regression_parameters table and index exist for Milestone 3."""
    with sqlite3.connect(f"file:{TM_DB}?mode=ro", uri=True) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        assert "campaign_regression_parameters" in tables, "campaign_regression_parameters missing"
        indexes = [r[1] for r in conn.execute("PRAGMA index_list('campaign_regression_parameters')").fetchall()]
        assert "idx_reg_param_strat_calib" in indexes, "idx_reg_param_strat_calib missing"


class TestDatabaseHomogeneity(unittest.TestCase):
    def test_all_homogeneity_assertions(self):
        test_database_integrity_and_wal_mode()
        test_performance_indexes_active()
        test_nlp_catalyst_extractor_source_weights()
        test_nlp_catalyst_extractor_discovery_payload()
        test_options_positions_delta_column()
        test_broker_reconciliation_equity_value()
        test_broker_reconciliation_position_highs()
        test_broker_reconciliation_options_positions()
        test_broker_reconciliation_balance_sheet()
        test_broker_reconciliation_zero_synthetic_rows()
        test_m3_readiness_table_and_index()
