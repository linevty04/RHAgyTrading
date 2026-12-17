"""Comprehensive regression & idempotency tests for scripts/qc_db_reconcile_and_audit.py.

Tests all 5 QC Review Wave 2 database reconciliations on:
  1. Hermetic synthetic `tmp_path` fixtures covering every edge case and failure mode.
  2. A disposable `tmp_path` copy of the paused production SQLite databases (zero writes to live DBs!).
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.qc_db_reconcile_and_audit import (
    EMPTY_HOLDOUT_AUDIT_NOTE,
    compute_canonical_equity_fifo,
    compute_canonical_options_fifo,
    main as cli_main,
    reconcile_control_registry_and_state,
    reconcile_fifo_pnl,
    reconcile_sediment,
    reconcile_trading_memory_calibration_and_ci,
    run_reconciliation,
    verify_all_databases_integrity,
    verify_discovery_additive_schema,
)
from trading_control.ci_foundation_engine import get_forecast_outcome_counts
from trading_control.cli import authorize_policy
from trading_control.discovery_store import DiscoveryStore
from trading_control.ledger import Ledger
from trading_control.risk import RiskManager
from trading_control.types import OrderIntent, compute_policy_manifest, utcnow


def _write_minimal_config(root: Path, overrides: dict | None = None) -> dict:
    cfg = {
        "account_number": "YOUR_RH_ACCOUNT_ID",
        "mode": "live",
        "options_trading_enabled": True,
        "equity_entries_enabled": False,
        "options_centric_mode": True,
        "sniper_options_calibration": True,
        "sniper_calibration_epoch_date": "2026-12-02",
        "limited_margin_activation_date": "2026-11-16",
        "tenor_min_dte": 7,
        "tenor_max_dte": 35,
        "tenor_prohibited_dte": 4,
        "production_risk_fraction": 0.01,
        "pilot_risk_fraction": 0.005,
        "absolute_risk_fraction": 0.02,
        "option_risk_fraction": 0.08,
        "aggregate_risk_fraction": 0.12,
        "issuer_fraction": 0.20,
        "theme_fraction": 0.40,
        "options_loss_fraction": 0.15,
        "cash_reserve_fraction": 0.05,
        "quote_max_age_seconds": 30,
        "option_quote_max_age_seconds": 300,
        "account_max_age_seconds": 60,
        "max_positions": 35,
        "abtp_enabled": True,
        "snell_stopping_enabled": True,
        "t0_harvest_min_bid_pnl_frac": 0.10,
        "cvar_kelly_fraction": 0.25,
        "cvar_kelly_max_f": 0.12,
        "cvar_kelly_max_contracts": 3,
        "options_core_universe": ["SOFI", "HOOD", "NVDA"],
        "hard_options_loss_ceiling": 0.70,
        "hard_aggregate_risk_ceiling": 0.75,
        "hard_theme_ceiling": 0.75,
        "themes": {"SOFI": "fintech"},
    }
    if overrides:
        cfg.update(overrides)
    cfg_path = root / "trading_control" / "config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def _seed_legacy_sediment_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(db_path))) as conn:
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
                UNIQUE(item_id, horizon_hours),
                FOREIGN KEY(item_id) REFERENCES feed_sediment(item_id) ON DELETE CASCADE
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
        # 1. Valid causal bullish HIT on reuters.com
        conn.execute(
            "INSERT INTO feed_sediment VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "item_valid_1", "SOFI", "reuters.com", "SOFI beats estimates",
                "2026-11-20T14:00:00+00:00", "2026-11-20T14:05:00+00:00",
                0.8, "BULLISH", 0.8, 10.0, 1.3, "{}",
            ),
        )
        conn.execute(
            "INSERT INTO retroactive_outcomes (item_id, horizon_hours, evaluated_at, realized_spot, price_return_pct, directional_result, magnitude_error, brier_score, is_statistically_significant) VALUES (?,?,?,?,?,?,?,?,?)",
            ("item_valid_1", 24, "2026-11-21T15:00:00+00:00", 10.5, 0.05, "HIT", 0.01, 0.03, 1),
        )
        # 2. Temporal impossible: evaluated_at < ingested_at on poisoned.example
        conn.execute(
            "INSERT INTO feed_sediment VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "item_bad_ts", "HOOD", "poisoned.example", "Backdated claim",
                "2026-11-20T14:00:00+00:00", "2026-11-25T14:00:00+00:00",
                0.9, "BULLISH", 0.9, 20.0, 1.0, "{}",
            ),
        )
        conn.execute(
            "INSERT INTO retroactive_outcomes (item_id, horizon_hours, evaluated_at, realized_spot, price_return_pct, directional_result, magnitude_error, brier_score, is_statistically_significant) VALUES (?,?,?,?,?,?,?,?,?)",
            ("item_bad_ts", 24, "2026-11-21T15:00:00+00:00", 22.0, 0.10, "HIT", 0.01, 0.02, 1),
        )
        # 3. Premature maturity: evaluated 1h after ingest for 24h horizon
        conn.execute(
            "INSERT INTO feed_sediment VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "item_premature", "NVDA", "poisoned.example", "Premature eval",
                "2026-11-20T14:00:00+00:00", "2026-11-20T14:00:00+00:00",
                0.8, "BULLISH", 0.8, 100.0, 1.0, "{}",
            ),
        )
        conn.execute(
            "INSERT INTO retroactive_outcomes (item_id, horizon_hours, evaluated_at, realized_spot, price_return_pct, directional_result, magnitude_error, brier_score, is_statistically_significant) VALUES (?,?,?,?,?,?,?,?,?)",
            ("item_premature", 24, "2026-11-20T15:00:00+00:00", 105.0, 0.05, "HIT", 0.01, 0.03, 1),
        )
        # 4. Arithmetic return mismatch: realized/baseline - 1 = +0.02, stored = +0.15
        conn.execute(
            "INSERT INTO feed_sediment VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "item_bad_arith", "NVDA", "arithbad.example", "Wrong math",
                "2026-11-20T14:00:00+00:00", "2026-11-20T14:00:00+00:00",
                0.7, "BULLISH", 0.7, 100.0, 1.0, "{}",
            ),
        )
        conn.execute(
            "INSERT INTO retroactive_outcomes (item_id, horizon_hours, evaluated_at, realized_spot, price_return_pct, directional_result, magnitude_error, brier_score, is_statistically_significant) VALUES (?,?,?,?,?,?,?,?,?)",
            ("item_bad_arith", 24, "2026-11-22T15:00:00+00:00", 102.0, 0.15, "HIT", 0.01, 0.04, 1),
        )
        # Seed artificially inflated trust for poisoned.example before recalibration
        conn.execute(
            "INSERT INTO source_trust_registry VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("poisoned.example", 50, 48, 2, 0, 0.96, 0.92, 0.04, 2.40, "HIGH_TRUST", "2026-11-26T00:00:00+00:00"),
        )
        conn.commit()


def test_01_sediment_quarantine_recalibration_mirror_sync_and_idempotency(tmp_path: Path):
    primary = tmp_path / "Options_Trading_Campaign" / "data_cache" / "sediment" / "sediment_ledger.db"
    mirror = tmp_path / "database" / "sediment_ledger.db"
    _seed_legacy_sediment_db(primary)
    mirror.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(primary, mirror)

    # Dry-run MUST report invalid outcomes without mutating either DB
    dry = reconcile_sediment(tmp_path, dry_run=True)
    assert dry["dry_run"] is True
    assert dry["would_quarantine_count"] == 3
    with closing(sqlite3.connect(str(primary))) as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(retroactive_outcomes)").fetchall()}
        assert "quarantine_reason" not in cols

    # Live run 1: quarantines 3 invalid rows, marks legacy untraceable valid row as legacy_unverified_endpoint,
    # preserves all 4 audit rows, recalibrates, syncs mirror
    res1 = reconcile_sediment(tmp_path, dry_run=False)
    assert res1["quarantine_report"]["newly_quarantined_count"] == 3
    assert res1["after_primary"]["total_outcomes"] == 4
    assert res1["after_primary"]["valid_outcomes"] == 0
    assert res1["after_primary"]["legacy_unverified_outcomes"] == 1
    assert res1["after_primary"]["quarantined_outcomes"] == 3
    assert res1["after_primary"]["non_quarantined_temporal_before_ingested"] == 0
    assert res1["after_primary"]["non_quarantined_temporal_premature"] == 0
    assert res1["after_primary"]["non_quarantined_arithmetic_mismatch"] == 0
    assert res1["after_mirror"]["mirror_generation_id"] == res1["after_primary"]["mirror_generation_id"] >= 1
    assert res1["after_mirror"]["quarantined_outcomes"] == 3

    # Verify poisoned.example was reset from inflated 2.40 / 50 samples down to prior-only (0 samples)
    with closing(sqlite3.connect(str(mirror))) as c:
        c.row_factory = sqlite3.Row
        p_row = c.execute(
            "SELECT sample_count, calibrated_weight FROM source_trust_registry WHERE source_domain = 'poisoned.example'"
        ).fetchone()
        assert p_row is not None
        assert p_row["sample_count"] == 0
        assert p_row["calibrated_weight"] == pytest.approx(1.0, abs=1e-6)

    # Live run 2: true 0-write no-op (0 newly quarantined, identical counts & mirror generation unchanged)
    res2 = reconcile_sediment(tmp_path, dry_run=False)
    assert res2["quarantine_report"]["newly_quarantined_count"] == 0
    assert res2["after_primary"]["valid_outcomes"] == 0
    assert res2["after_primary"]["legacy_unverified_outcomes"] == 1
    assert res2["after_primary"]["quarantined_outcomes"] == 3
    assert res2["after_mirror"]["valid_outcomes"] == 0
    assert res2["after_mirror"]["legacy_unverified_outcomes"] == 1
    assert res2["after_mirror"]["quarantined_outcomes"] == 3
    assert res2["after_mirror"]["mirror_generation_id"] == res1["after_mirror"]["mirror_generation_id"]


def test_02_options_fifo_reconciliation_multilot_partial_cancel_and_equity_unresolved(tmp_path: Path):
    _write_minimal_config(tmp_path)
    control_db = tmp_path / "database" / "control.db"
    mem_db = tmp_path / "database" / "trading_memory.db"
    ledger = Ledger(control_db)

    def _opt_order(oid, sym, opt_id, opt_type, side, effect, state, execs):
        return {
            "id": oid,
            "chain_symbol": sym,
            "state": state,
            "trade_value_multiplier": "100.0000",
            "legs": [
                {
                    "option_id": opt_id,
                    "option_type": opt_type,
                    "side": side,
                    "position_effect": effect,
                    "executions": execs,
                }
            ],
        }

    # Multi-lot CALL open ($1.00 then $1.20) + partial-fill CANCELLED close ($1.15) + remaining close ($1.30)
    # Also same strike/expiry PUT with distinct option_id to verify call/put never cross-contaminate!
    orders_opt = [
        _opt_order("ord_open_1", "SOFI", "opt_call_1", "call", "buy", "open", "filled", [
            {"id": "ex_1", "price": "1.00", "quantity": "1", "timestamp": "2026-11-20T14:30:00Z"},
            # Duplicate exec ID on same order must deduplicate cleanly
            {"id": "ex_1", "price": "1.00", "quantity": "1", "timestamp": "2026-11-20T14:30:00Z"},
        ]),
        _opt_order("ord_open_2", "SOFI", "opt_call_1", "call", "buy", "open", "filled", [
            {"id": "ex_2", "price": "1.20", "quantity": "1", "timestamp": "2026-11-20T14:35:00Z"},
        ]),
        _opt_order("ord_put_open", "SOFI", "opt_put_1", "put", "buy", "open", "filled", [
            {"id": "ex_p1", "price": "2.00", "quantity": "1", "timestamp": "2026-11-20T14:31:00Z"},
        ]),
        # Partially executed CANCELLED close order: closes lot 1 ($1.00 -> $0.88 = -$12.00)
        _opt_order("ord_close_1", "SOFI", "opt_call_1", "call", "sell", "close", "cancelled", [
            {"id": "ex_3", "price": "0.88", "quantity": "1", "timestamp": "2026-11-20T15:00:00Z"},
        ]),
        # Closes lot 2 ($1.20 -> $1.00 = -$20.00)
        _opt_order("ord_close_2", "SOFI", "opt_call_1", "call", "sell", "close", "filled", [
            {"id": "ex_4", "price": "1.00", "quantity": "1", "timestamp": "2026-11-20T15:05:00Z"},
        ]),
        # Closes put lot ($2.00 -> $2.50 = +$50.00)
        _opt_order("ord_put_close", "SOFI", "opt_put_1", "put", "sell", "close", "filled", [
            {"id": "ex_p2", "price": "2.50", "quantity": "1", "timestamp": "2026-11-20T15:10:00Z"},
        ]),
    ]
    # Equity orders: 1 buy of 5 shares + 2 sells totaling 12.5 shares -> 7.5 unresolved opening shares across 2 sells / 1 instrument
    orders_eq = [
        {
            "id": "eq_buy_1",
            "instrument_id": "inst_xyz",
            "side": "buy",
            "state": "filled",
            "executions": [{"id": "eq_ex_1", "price": "10.00", "quantity": "5.0", "timestamp": "2026-11-20T14:30:00Z"}],
        },
        {
            "id": "eq_sell_1",
            "instrument_id": "inst_xyz",
            "side": "sell",
            "state": "filled",
            "executions": [{"id": "eq_ex_2", "price": "12.00", "quantity": "8.0", "timestamp": "2026-11-20T15:00:00Z"}],
        },
        {
            "id": "eq_sell_2",
            "instrument_id": "inst_xyz",
            "side": "sell",
            "state": "filled",
            "executions": [{"id": "eq_ex_3", "price": "11.00", "quantity": "4.5", "timestamp": "2026-11-20T15:30:00Z"}],
        },
    ]

    with ledger.transaction() as c:
        for o in orders_opt:
            c.execute(
                "INSERT INTO broker_orders (broker_id, ref_id, asset, payload, updated_at) VALUES (?,?,?,?,?)",
                (o["id"], None, "option", json.dumps(o), utcnow()),
            )
        for o in orders_eq:
            c.execute(
                "INSERT INTO broker_orders (broker_id, ref_id, asset, payload, updated_at) VALUES (?,?,?,?,?)",
                (o["id"], None, "equity", json.dumps(o), utcnow()),
            )
        c.execute(
            "INSERT INTO costs (event_id, occurred_at, usd, category) VALUES (?,?,?,?)",
            ("fee_1", utcnow(), 1.30, "option_regulatory_fee"),
        )

    # Seed trading_memory.db:options_trades with stale buggy P&L on ord_close_1 (-7 instead of -12) and ord_close_2 (-23 instead of -20)
    with closing(sqlite3.connect(str(mem_db))) as mc:
        mc.execute(
            "CREATE TABLE options_trades (order_id TEXT PRIMARY KEY, symbol TEXT, position_effect TEXT, status TEXT, realized_pnl REAL)"
        )
        mc.executemany(
            "INSERT INTO options_trades VALUES (?,?,?,?,?)",
            [
                ("ord_open_1", "SOFI", "open", "filled", 0.0),
                ("ord_open_2", "SOFI", "open", "filled", 0.0),
                ("ord_put_open", "SOFI", "open", "filled", 0.0),
                ("ord_close_1", "SOFI", "close", "cancelled", -7.0),
                ("ord_close_2", "SOFI", "close", "filled", -23.0),
                ("ord_put_close", "SOFI", "close", "filled", 50.0),
            ],
        )
        mc.commit()

    # Dry-run leaves options_trades untouched
    dry = reconcile_fifo_pnl(tmp_path, dry_run=True)
    assert len(dry["discrepancies_found"]) == 2
    assert dry["options_fifo"]["distinct_executions"] == 6
    assert dry["options_fifo"]["options_realized_pnl"] == pytest.approx(18.0)  # -12 - 20 + 50
    assert dry["options_fifo"]["unresolved_option_contracts"] == 0
    assert dry["equity_fifo"]["equity_unresolved_opening_shares"] == pytest.approx(7.5)
    assert dry["equity_fifo"]["equity_unresolved_sells"] == 2
    assert dry["equity_fifo"]["equity_unresolved_instruments"] == 1

    # Live run 1 repairs the 2 discrepant close orders and writes audit + pnl_reconciliation
    res1 = reconcile_fifo_pnl(tmp_path, dry_run=False)
    assert res1["rows_updated"] == 2
    assert res1["after_options_trades_sum"] == pytest.approx(18.0)
    pnl_state = ledger.get("pnl_reconciliation")
    assert pnl_state["options_realized_pnl"] == pytest.approx(18.0)
    assert pnl_state["recorded_option_fees_usd"] == pytest.approx(1.30)
    assert pnl_state["fifo_method"] == "execution_level_option_id_fifo"
    assert pnl_state["unresolved_option_contracts"] == 0
    assert pnl_state["equity_unresolved_opening_shares"] == pytest.approx(7.5)
    assert pnl_state["equity_unresolved_sells"] == 2
    assert pnl_state["equity_basis_complete"] is False

    audit1 = ledger.get("fifo_reconciliation_audit")
    assert audit1["adjustments_count"] == 2
    adj_map = {a["order_id"]: a for a in audit1["adjustments"]}
    assert adj_map["ord_close_1"]["prior_realized_pnl"] == pytest.approx(-7.0)
    assert adj_map["ord_close_1"]["canonical_fifo_realized_pnl"] == pytest.approx(-12.0)
    assert adj_map["ord_close_2"]["prior_realized_pnl"] == pytest.approx(-23.0)
    assert adj_map["ord_close_2"]["canonical_fifo_realized_pnl"] == pytest.approx(-20.0)

    # Live run 2: 0 rows updated, AND original 2 adjustments preserved in audit trail!
    res2 = reconcile_fifo_pnl(tmp_path, dry_run=False)
    assert res2["rows_updated"] == 0
    audit2 = ledger.get("fifo_reconciliation_audit")
    assert audit2["adjustments_count"] == 2
    assert audit2["last_run_adjustments_count"] == 0
    assert len(audit2["adjustments"]) == 2


def test_03_option_sim_calibration_r8_and_ci_forecasts_backfill_r5(tmp_path: Path):
    _write_minimal_config(tmp_path)
    control_db = tmp_path / "database" / "control.db"
    mem_db = tmp_path / "database" / "trading_memory.db"
    Ledger(control_db)

    with closing(sqlite3.connect(str(mem_db))) as conn:
        # Legacy option_sim_anchors (without new clock cols) + buggy option_sim_calibration claiming sample_count=82
        conn.executescript(
            """
            CREATE TABLE option_sim_anchors (
                anchor_id TEXT PRIMARY KEY,
                order_id TEXT,
                ref_id TEXT,
                contract_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                option_type TEXT NOT NULL,
                strike REAL NOT NULL,
                expiration_date TEXT NOT NULL,
                quantity INTEGER NOT NULL DEFAULT 1,
                entry_ts TEXT NOT NULL,
                fill_price REAL,
                pre_gpu_pathwise_ev REAL,
                status TEXT NOT NULL DEFAULT 'closed',
                mfe_pct REAL DEFAULT 0.0,
                exit_ts TEXT,
                realized_pnl REAL
            );
            CREATE TABLE option_sim_calibration (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                updated_at TEXT NOT NULL,
                sample_count INTEGER NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE TABLE ci_forecasts (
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
                covered_80 INTEGER
            );
            """
        )
        # 37 closed anchors missing GPU EV + 45 closed anchors pre-sniper epoch (2026-11-25 < 2026-12-02) = 82 closes, 0 fit rows
        for i in range(37):
            conn.execute(
                "INSERT INTO option_sim_anchors VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f"a_nogpu_{i}", f"o_{i}", None, f"cid_{i}", "SOFI", "call", 15.0, "2026-12-18", 1, "2026-11-20T15:00:00+00:00", 1.20, None, "closed", 0.0, "2026-11-20T17:00:00+00:00", -10.0),
            )
        for i in range(45):
            conn.execute(
                "INSERT INTO option_sim_anchors VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f"a_pre_{i}", f"op_{i}", None, f"cidp_{i}", "HOOD", "call", 25.0, "2026-12-18", 1, "2026-11-25T15:00:00+00:00", 1.50, 5.0, "closed", 0.0, "2026-11-25T17:00:00+00:00", -12.0),
            )
        conn.execute(
            "INSERT INTO option_sim_calibration VALUES (1, ?, 82, ?)",
            ("2026-12-01T00:00:00+00:00", json.dumps({"sample_count": 82, "fit_sample_count": 0, "prior_fallback": True})),
        )

        # Seed ci_forecasts covering all lifecycle classes
        conn.executemany(
            "INSERT INTO ci_forecasts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                # 1. Valid scored
                ("fc_scored", "SOFI", "intraday_1h", 12, 300, "2026-11-20T14:00:00+00:00", "2026-11-20T15:00:00+00:00", "T1", 10.0, "[]", "[]", "{}", 10.2, "2026-11-20T15:01:00+00:00", 0.05, 0.06, 1),
                # 2. Premature resolution with null spot
                ("fc_prem_null", "SOFI", "intraday_1h", 12, 300, "2026-11-20T14:00:00+00:00", "2026-11-20T15:00:00+00:00", "T1", 10.0, "[]", "[]", "{}", None, "2026-11-20T14:30:00+00:00", None, None, None),
                # 3. Premature resolution WITH non-null spot (still ungradable!)
                ("fc_prem_spot", "SOFI", "intraday_1h", 12, 300, "2026-11-20T14:00:00+00:00", "2026-11-20T15:00:00+00:00", "T1", 10.0, "[]", "[]", "{}", 10.1, "2026-11-20T14:45:00+00:00", 0.04, 0.05, 1),
                # 4. Mature resolution with null realized_spot
                ("fc_null_spot", "SOFI", "intraday_1h", 12, 300, "2026-11-20T14:00:00+00:00", "2026-11-20T15:00:00+00:00", "T1", 10.0, "[]", "[]", "{}", None, "2026-11-20T16:00:00+00:00", None, None, None),
                # 5. Mature resolution with non-null spot but null pinball_loss
                ("fc_null_pb", "SOFI", "intraday_1h", 12, 300, "2026-11-20T14:00:00+00:00", "2026-11-20T15:00:00+00:00", "T1", 10.0, "[]", "[]", "{}", 10.3, "2026-11-20T15:05:00+00:00", None, None, None),
                # 6. Pending (resolved_at IS NULL)
                ("fc_pending", "SOFI", "daily_5d", 5, 86400, "2026-12-01T21:00:00+00:00", "2026-12-08T21:00:00+00:00", "T1", 10.0, "[]", "[]", "{}", None, None, None, None, None),
            ],
        )
        conn.commit()

    # Live run 1
    res1 = reconcile_trading_memory_calibration_and_ci(tmp_path, dry_run=False)
    cal = res1["after_option_sim_calibration"]
    assert cal["row_sample_count"] == 0
    assert cal["fit_sample_count"] == 0
    assert cal["total_closed_count"] == 82
    assert cal["calibration_mode"] == "prior_fallback"
    assert cal["empirical_ready"] is False
    assert cal["excluded_missing_gpu"] == 37
    assert cal["excluded_pre_sniper"] == 45

    # Verify control.db mirror matches
    ctrl_cal = Ledger(control_db).get("option_sim_calibration")
    assert ctrl_cal["fit_sample_count"] == 0
    assert ctrl_cal["total_closed_count"] == 82
    assert ctrl_cal["calibration_mode"] == "prior_fallback"
    assert ctrl_cal["empirical_ready"] is False

    # Verify ci_forecasts backfill exact statuses (Finding #13: legacy row without matched_mark_ts/contract -> 'legacy_scored')
    assert res1["ci_outcome_status_updates"] == {"pending": 1, "ungradable": 4, "scored": 1}
    assert res1["ci_engine_outcome_counts"] == {"scored": 0, "legacy_scored": 1, "expired": 0, "ungradable": 4, "pending": 1}
    assert get_forecast_outcome_counts(mem_db, include_legacy_split=True) == {
        "scored": 0, "legacy_scored": 1, "expired": 0, "ungradable": 4, "pending": 1
    }
    with closing(sqlite3.connect(str(mem_db))) as conn:
        statuses = dict(conn.execute("SELECT forecast_id, outcome_status FROM ci_forecasts").fetchall())
    assert statuses == {
        "fc_scored": "legacy_scored",
        "fc_prem_null": "ungradable",
        "fc_prem_spot": "ungradable",
        "fc_null_spot": "ungradable",
        "fc_null_pb": "ungradable",
        "fc_pending": "pending",
    }

    # Verify explicit 'expired' status is preserved on re-run and 2nd run updates 0 rows
    with closing(sqlite3.connect(str(mem_db))) as conn:
        conn.execute("UPDATE ci_forecasts SET outcome_status = 'expired' WHERE forecast_id = 'fc_null_spot'")
        conn.commit()
    res2 = reconcile_trading_memory_calibration_and_ci(tmp_path, dry_run=False)
    assert res2["ci_outcome_status_updates"] == {"pending": 0, "ungradable": 0, "scored": 0}
    with closing(sqlite3.connect(str(mem_db))) as conn:
        st_exp = conn.execute("SELECT outcome_status FROM ci_forecasts WHERE forecast_id = 'fc_null_spot'").fetchone()[0]
    assert st_exp == "expired"


def test_04_model_registry_policy_manifest_c08_halt_c01_and_empty_holdout_pilots_r1(tmp_path: Path):
    cfg = _write_minimal_config(tmp_path)
    control_db = tmp_path / "database" / "control.db"
    control_db.parent.mkdir(parents=True, exist_ok=True)

    # Seed pre-Wave-1 control.db WITHOUT external_flows table, with legacy options_breakout_v1 (0-2 DTE, wf=0.25)
    with closing(sqlite3.connect(str(control_db))) as conn:
        conn.executescript(
            """
            CREATE TABLE intents (ref_id TEXT PRIMARY KEY, payload TEXT NOT NULL, state TEXT NOT NULL, broker_id TEXT, cash REAL NOT NULL, risk REAL NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE events (event_id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL, observed_at TEXT NOT NULL);
            CREATE TABLE broker_orders (broker_id TEXT PRIMARY KEY, ref_id TEXT, asset TEXT NOT NULL, payload TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE model_registry (version TEXT PRIMARY KEY, status TEXT NOT NULL, report TEXT NOT NULL);
            CREATE TABLE costs (event_id TEXT PRIMARY KEY, occurred_at TEXT NOT NULL, usd REAL NOT NULL, category TEXT NOT NULL);
            """
        )
        conn.execute(
            "INSERT INTO model_registry VALUES (?,?,?)",
            (
                "options_breakout_v1",
                "production",
                json.dumps({
                    "model_version": "options_breakout_v1",
                    "status": "production",
                    "strategy": "short_lived_options_momentum",
                    "verified_at": "2026-10-09T17:00:00Z",
                    "walk_forward_mean": 0.25,
                    "description": "GPU Monte Carlo simulated 0-2 DTE short-lived cash-backed options momentum model",
                }),
            ),
        )
        conn.execute(
            "INSERT INTO model_registry VALUES (?,?,?)",
            ("pilot_empty_report", "pilot", json.dumps({"kind": "logistic_baseline", "holdout_signals": 0})),
        )
        conn.execute(
            "INSERT INTO model_registry VALUES (?,?,?)",
            ("pilot_empty_eval", "pilot", json.dumps({"kind": "orthogonal_ridge_logistic_10d", "walk_forward_signals": 768})),
        )
        conn.execute(
            "INSERT INTO model_registry VALUES (?,?,?)",
            ("pilot_nonempty", "pilot", json.dumps({"kind": "logistic_baseline", "holdout_signals": 25})),
        )
        conn.execute("INSERT INTO state VALUES ('halt', 'null')")
        conn.execute(
            "INSERT INTO state VALUES ('risk_marks', ?)",
            (json.dumps({
                "day": "2026-12-01", "week": "2026-49",
                "day_start": 3096.37, "week_start": 3096.37,
                "peak": 3485.88, "last_equity": 3096.37,
                "day_pnl": 0.0, "week_pnl": 0.0, "drawdown": 389.51,
            }),),
        )
        conn.commit()

    # Create saved research evaluation with 0 holdout returns paired to pilot_empty_eval
    rdir = tmp_path / "database" / "research"
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "multifactor_10d_evaluation.json").write_text(
        json.dumps({"model": {"version": "eval_only_ver"}, "holdout_net_returns": [], "holdout_samples": 6965}),
        encoding="utf-8",
    )
    (rdir / "multifactor_10d_candidate.json").write_text(
        json.dumps({"version": "pilot_empty_eval"}),
        encoding="utf-8",
    )

    res1 = reconcile_control_registry_and_state(tmp_path, dry_run=False)
    expected_manifest = compute_policy_manifest(
        cfg, asset="option", strategy_id="options_momentum_breakout", version="options_breakout_v1"
    )
    assert res1["external_flows_table_exists"] is True
    # Finding #2: data repair MUST NOT rewrite or auto-authorize options_breakout_v1!
    assert res1["options_breakout_v1_updated"] is False
    assert res1["options_breakout_v1_status"] == "production"
    assert res1["reauthorization_required"] is True
    assert res1["halt_after"] is None
    assert res1["halt_reasons_after"] == {}
    assert set(res1["pilots_annotated_this_run"]) == {"pilot_empty_report", "pilot_empty_eval"}

    # Explicit operator authorization via authorize_policy (Finding #2 manifest v2 + tamper-evident digest)
    ledger = Ledger(control_db)
    DiscoveryStore(tmp_path / "database" / "discovery.db").set(
        "news_health", {"status": "healthy", "observed_at": utcnow()}
    )
    auth_rec = authorize_policy(
        ledger,
        cfg,
        version="options_breakout_v1",
        asset="option",
        strategy_id="options_momentum_breakout",
        status="production",
        reference="test_04 explicit operator authorization",
    )
    assert auth_rec["policy_hash"] == expected_manifest["policy_hash"]
    ob_model = ledger.model("options_breakout_v1")
    assert ob_model["report"]["operator_authorized"] is True
    assert ob_model["report"]["policy_manifest"]["tenor_min_dte"] == 7
    assert ob_model["report"]["policy_manifest"]["tenor_max_dte"] == 35

    now = datetime.now(timezone.utc)
    rm = RiskManager(cfg, ledger)
    intent = OrderIntent(
        ref_id="test-opt-c08-pass",
        account_number="YOUR_RH_ACCOUNT_ID",
        asset="option",
        symbol="SOFI",
        side="buy",
        quantity=1,
        limit_price=1.50,
        effect="open",
        strategy_id="options_momentum_breakout",
        model_version="options_breakout_v1",
        theme="fintech",
        planned_loss=150.0,
        maximum_loss=150.0,
        expected_net_profit=25.0,
        generated_at=now.isoformat(),
        expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote={
            "symbol": "SOFI",
            "instrument_id": "opt_sofi_c15",
            "bid": 1.45,
            "ask": 1.50,
            "observed_at": now.isoformat(),
            "received_at": now.isoformat(),
            "source": "robinhood",
            "synthetic": False,
            "option_type": "call",
        },
        legs=(
            {
                "option_id": "opt_sofi_c15",
                "side": "buy",
                "position_effect": "open",
                "ratio_quantity": 1,
                "option_type": "call",
            },
        ),
        direction="debit",
    )
    account = {
        "account_number": "YOUR_RH_ACCOUNT_ID",
        "complete": True,
        "observed_at": now.isoformat(),
        "equity": 3096.37,
        "cash": 3096.37,
        "buying_power": 3096.37,
        "positions": {},
        "option_positions": {},
        "orders": [],
        "exposure_complete": True,
        "options_maximum_loss": 0.0,
        "planned_risk": 0.0,
        "theme_exposure": {},
    }
    decision = rm.evaluate(intent, account, now=now)
    assert decision.allowed is True, f"Expected C08 manifest check to pass, rejected with: {decision.reason}"

    # Verify C08 rejects if active config tenor diverges from the synced manifest!
    drifted_cfg = dict(cfg, tenor_min_dte=14)
    drifted_dec = RiskManager(drifted_cfg, ledger).evaluate(intent, account, now=now)
    assert drifted_dec.allowed is False
    assert drifted_dec.binding_constraint == "policy_manifest_tenor"

    # Verify non-empty pilot was untouched, empty pilots carry exact audit_note
    assert ledger.model("pilot_nonempty")["report"].get("audit_note") is None
    assert ledger.model("pilot_empty_report")["report"]["audit_note"] == EMPTY_HOLDOUT_AUDIT_NOTE
    assert ledger.model("pilot_empty_eval")["report"]["audit_note"] == EMPTY_HOLDOUT_AUDIT_NOTE

    # Run 2 is a literal 0-write no-op
    res2 = reconcile_control_registry_and_state(tmp_path, dry_run=False)
    assert res2["options_breakout_v1_updated"] is False
    assert res2["halt_updated"] is False
    assert res2["pilots_annotated_this_run"] == []


def test_05_discovery_additive_schema_without_row_rewrite_and_full_integrity_wal(tmp_path: Path):
    _write_minimal_config(tmp_path)
    # Seed all 6 DBs cleanly
    _seed_legacy_sediment_db(tmp_path / "Options_Trading_Campaign" / "data_cache" / "sediment" / "sediment_ledger.db")
    Ledger(tmp_path / "database" / "control.db")
    with closing(sqlite3.connect(str(tmp_path / "database" / "broker_requests.db"))) as c:
        c.execute("CREATE TABLE token_bucket (id INTEGER PRIMARY KEY, tokens REAL)")
        c.commit()
    with closing(sqlite3.connect(str(tmp_path / "database" / "trading_memory.db"))) as c:
        c.execute("CREATE TABLE options_trades (order_id TEXT PRIMARY KEY, symbol TEXT, position_effect TEXT, status TEXT, realized_pnl REAL)")
        c.commit()

    # Seed legacy discovery.db with old bars/source_outcomes schema AND legacy backdating trigger
    disc_db = tmp_path / "database" / "discovery.db"
    with closing(sqlite3.connect(str(disc_db))) as c:
        c.executescript(
            """
            CREATE TABLE universe(symbol TEXT PRIMARY KEY, name TEXT, instrument_id TEXT, sources TEXT NOT NULL, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE articles(id TEXT PRIMARY KEY, source TEXT NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL, url TEXT, published_at TEXT NOT NULL, received_at TEXT NOT NULL, symbols TEXT NOT NULL, analysis TEXT);
            CREATE TABLE catalysts(id TEXT PRIMARY KEY, symbol TEXT NOT NULL, kind TEXT NOT NULL, direction REAL NOT NULL, score REAL NOT NULL, payload TEXT NOT NULL, observed_at TEXT NOT NULL, expires_at TEXT NOT NULL);
            CREATE TABLE bars(symbol TEXT NOT NULL, as_of TEXT NOT NULL, close REAL NOT NULL, volume REAL NOT NULL, received_at TEXT NOT NULL, open REAL, high REAL, low REAL, PRIMARY KEY(symbol, as_of));
            CREATE TABLE equity_research(symbol TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE option_research(contract_id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE source_outcomes(event_id TEXT PRIMARY KEY, source TEXT NOT NULL, symbol TEXT NOT NULL, net_return REAL NOT NULL, observed_at TEXT NOT NULL);
            CREATE TRIGGER catalysts_autofix_observed_at AFTER INSERT ON catalysts BEGIN SELECT 1; END;
            """
        )
        c.executemany(
            "INSERT INTO bars VALUES (?,?,?,?,?,?,?,?)",
            [(f"SYM{i // 28}", f"2026-11-{(i % 28) + 1:02d}", 100.0 + i, 1000.0, "2026-11-28T21:00:00Z", 99.0, 101.0, 98.0) for i in range(250)],
        )
        c.commit()

    # End-to-end CLI dry-run + live run + idempotent 2nd run
    assert cli_main(["--root", str(tmp_path), "--dry-run", "--json"]) == 0
    rep1 = run_reconciliation(tmp_path, dry_run=False, require_all_dbs=True)
    assert rep1["discovery_schema"]["schema_upgraded"] is True
    assert rep1["discovery_schema"]["bars_row_count"] == 250
    assert rep1["discovery_schema"]["legacy_trigger_dropped"] is True
    for db_name, info in rep1["integrity_and_wal"].items():
        assert info["exists"] is True, f"{db_name} missing"
        assert info["quick_check"] == "ok"
        assert info["foreign_key_errors"] == 0
        assert info["wal_checkpoint"]["busy"] == 0

    # Second run is a no-op on discovery schema & passes all integrity checks
    rep2 = run_reconciliation(tmp_path, dry_run=False, require_all_dbs=True)
    assert rep2["discovery_schema"]["schema_upgraded"] is False
    assert rep2["discovery_schema"]["bars_row_count"] == 250


def test_06_disposable_copy_of_production_databases_end_to_end_and_idempotency(tmp_path: Path):
    """Copies the paused production DBs (except 1.64GB discovery.db) into `tmp_path` and validates
    ALL exact QC Review reconciliation numbers & 2-pass idempotency without touching live DBs."""
    prod_control = REPO_ROOT / "database" / "control.db"
    prod_mem = REPO_ROOT / "database" / "trading_memory.db"
    prod_sed_primary = REPO_ROOT / "Options_Trading_Campaign" / "data_cache" / "sediment" / "sediment_ledger.db"
    prod_sed_mirror = REPO_ROOT / "database" / "sediment_ledger.db"
    prod_budget = REPO_ROOT / "database" / "broker_requests.db"
    prod_cfg = REPO_ROOT / "trading_control" / "config.json"

    if not all(p.is_file() for p in (prod_control, prod_mem, prod_sed_primary, prod_budget, prod_cfg)):
        pytest.skip("Production SQLite databases not present in workspace")

    # Copy production DBs & config/research JSONs into isolated tmp_path
    (tmp_path / "database" / "research").mkdir(parents=True, exist_ok=True)
    (tmp_path / "Options_Trading_Campaign" / "data_cache" / "sediment").mkdir(parents=True, exist_ok=True)
    (tmp_path / "trading_control").mkdir(parents=True, exist_ok=True)

    def _safe_sqlite_copy(src: Path, dst: Path) -> None:
        with closing(sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=15.0)) as sconn:
            with closing(sqlite3.connect(str(dst), timeout=15.0)) as dconn:
                sconn.backup(dconn)

    shutil.copy2(prod_cfg, tmp_path / "trading_control" / "config.json")
    _safe_sqlite_copy(prod_control, tmp_path / "database" / "control.db")
    _safe_sqlite_copy(prod_mem, tmp_path / "database" / "trading_memory.db")
    _safe_sqlite_copy(prod_sed_primary, tmp_path / "Options_Trading_Campaign" / "data_cache" / "sediment" / "sediment_ledger.db")
    if prod_sed_mirror.is_file():
        _safe_sqlite_copy(prod_sed_mirror, tmp_path / "database" / "sediment_ledger.db")
    _safe_sqlite_copy(prod_budget, tmp_path / "database" / "broker_requests.db")
    for fn in (
        "baseline_evaluation.json",
        "baseline_candidate.json",
        "multifactor_10d_evaluation.json",
        "multifactor_10d_candidate.json",
    ):
        src_f = REPO_ROOT / "database" / "research" / fn
        if src_f.is_file():
            shutil.copy2(src_f, tmp_path / "database" / "research" / fn)

    # 1. Dry-run check first
    dry = run_reconciliation(tmp_path, dry_run=True, require_all_dbs=False)
    assert dry["dry_run"] is True

    # 2. First reconciliation pass on disposable copy
    rep1 = run_reconciliation(tmp_path, dry_run=False, require_all_dbs=False)

    # Verify Sediment (X01 / H2 / H3)
    sed1 = rep1["sediment"]
    assert sed1["after_primary"]["total_outcomes"] == sed1["before_primary"]["total_outcomes"]
    assert sed1["after_primary"]["non_quarantined_temporal_before_ingested"] == 0
    assert sed1["after_primary"]["non_quarantined_temporal_premature"] == 0
    assert sed1["after_primary"]["non_quarantined_arithmetic_mismatch"] == 0
    assert sed1["after_primary"]["canonical_temporal_before_ingested"] == 0
    assert sed1["after_primary"]["canonical_arithmetic_mismatch"] == 0
    assert sed1["after_mirror"]["non_quarantined_temporal_before_ingested"] == 0
    assert sed1["after_mirror"]["non_quarantined_arithmetic_mismatch"] == 0
    assert sed1["after_primary"]["mirror_generation_id"] == sed1["after_mirror"]["mirror_generation_id"] >= 1
    assert sed1["after_primary"]["valid_outcomes"] == sed1["after_mirror"]["valid_outcomes"]
    assert sed1["after_primary"]["quarantined_outcomes"] == sed1["after_mirror"]["quarantined_outcomes"]

    # Verify Canonical Options FIFO & Explicit Equity Unresolved Basis (C06)
    fifo1 = rep1["fifo_pnl"]
    assert fifo1["options_fifo"]["total_option_orders"] >= 214
    assert fifo1["options_fifo"]["distinct_executions"] >= 184
    assert fifo1["options_fifo"]["unresolved_option_contracts"] == 0
    assert fifo1["options_fifo"]["options_realized_pnl"] == pytest.approx(-1225.0)
    assert fifo1["after_options_trades_sum"] == pytest.approx(-1225.0)
    assert fifo1["recorded_option_fees_usd"] == pytest.approx(11.2, abs=1e-4)
    assert fifo1["equity_fifo"]["equity_unresolved_opening_shares"] == pytest.approx(132.344222, abs=1e-6)
    assert fifo1["equity_fifo"]["equity_unresolved_sells"] == 22
    assert fifo1["equity_fifo"]["equity_unresolved_instruments"] == 16
    assert fifo1["equity_fifo"]["equity_basis_complete"] is False

    # Verify R8 Options Calibration & R5 CI Forecasts Backfill
    tm1 = rep1["trading_memory_calibration_and_ci"]
    assert tm1["after_option_sim_calibration"]["fit_sample_count"] == 0
    assert tm1["after_option_sim_calibration"]["row_sample_count"] == 0
    assert tm1["after_option_sim_calibration"]["total_closed_count"] >= 82
    assert tm1["after_option_sim_calibration"]["calibration_mode"] == "prior_fallback"
    assert tm1["after_option_sim_calibration"]["empirical_ready"] is False
    assert tm1["ci_verification"] == {"null_status": 0, "bad_scored": 0, "unmarked_premature": 0}
    assert tm1["after_ci_forecasts"]["resolved_premature"] >= 178
    assert tm1["ci_engine_outcome_counts"]["ungradable"] >= 30709

    # Verify C08 Policy Manifest, C01 Halt State, R1 Pilot Audit
    ctrl1 = rep1["control_registry_and_state"]
    assert ctrl1["external_flows_table_exists"] is True
    assert ctrl1["options_breakout_v1_status"] == "production"
    assert ctrl1["options_breakout_v1_tenor_dte"] == [7, 35]
    assert ctrl1["halt_after"] is None
    assert ctrl1["halt_reasons_after"] == {}
    assert ctrl1["risk_marks_audit"]["finite_ok"] is True
    assert ctrl1["risk_marks_audit"]["last_equity"] == pytest.approx(3096.37)

    # Verify RiskManager passes live option entry against reconciled copy of control.db + config.json
    cfg_live = json.loads((tmp_path / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
    ledger_copy = Ledger(tmp_path / "database" / "control.db")
    DiscoveryStore(tmp_path / "database" / "discovery.db").set(
        "news_health", {"status": "healthy", "observed_at": utcnow()}
    )
    rm_live = RiskManager(cfg_live, ledger_copy)
    now = datetime.now(timezone.utc)
    opt_intent = OrderIntent(
        ref_id="wed-open-manifest-check",
        account_number=str(cfg_live["account_number"]),
        asset="option",
        symbol="SOFI",
        side="buy",
        quantity=1,
        limit_price=1.50,
        effect="open",
        strategy_id="options_momentum_breakout",
        model_version="options_breakout_v1",
        theme="fintech_banking",
        planned_loss=150.0,
        maximum_loss=150.0,
        expected_net_profit=20.0,
        generated_at=now.isoformat(),
        expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote={
            "symbol": "SOFI",
            "instrument_id": "opt_sofi_wed",
            "bid": 1.46,
            "ask": 1.50,
            "observed_at": now.isoformat(),
            "received_at": now.isoformat(),
            "source": "robinhood",
            "synthetic": False,
            "option_type": "call",
        },
        legs=(
            {
                "option_id": "opt_sofi_wed",
                "side": "buy",
                "position_effect": "open",
                "ratio_quantity": 1,
                "option_type": "call",
            },
        ),
        direction="debit",
    )
    acct_live = {
        "account_number": str(cfg_live["account_number"]),
        "complete": True,
        "observed_at": now.isoformat(),
        "equity": 3096.37,
        "cash": 3096.37,
        "buying_power": 3096.37,
        "positions": {},
        "option_positions": {},
        "orders": [],
        "exposure_complete": True,
        "options_maximum_loss": 0.0,
        "planned_risk": 0.0,
        "theme_exposure": {},
    }
    dec = rm_live.evaluate(opt_intent, acct_live, now=now)
    assert dec.allowed is True, f"Live copy failed C08 RiskManager check: {dec.reason} ({dec.binding_constraint})"

    # Verify all copied DBs pass integrity & WAL checkpoint
    for db_name, info in rep1["integrity_and_wal"].items():
        if info.get("exists"):
            assert info["quick_check"] == "ok", db_name
            assert info["foreign_key_errors"] == 0, db_name
            assert info["wal_checkpoint"]["busy"] == 0, db_name

    # 3. Second reconciliation pass MUST be 100% idempotent!
    rep2 = run_reconciliation(tmp_path, dry_run=False, require_all_dbs=False)
    assert rep2["sediment"]["quarantine_report"]["newly_quarantined_count"] == 0
    assert rep2["fifo_pnl"]["rows_updated"] == 0
    assert rep2["fifo_pnl"]["fifo_reconciliation_audit"]["last_run_adjustments_count"] == 0
    assert rep2["trading_memory_calibration_and_ci"]["ci_outcome_status_updates"] == {
        "pending": 0, "ungradable": 0, "scored": 0
    }
    assert rep2["control_registry_and_state"]["options_breakout_v1_updated"] is False
    assert rep2["control_registry_and_state"]["halt_updated"] is False
    assert rep2["control_registry_and_state"]["pilots_annotated_this_run"] == []


def test_07_active_operator_halt_is_preserved_and_migrated_to_halt_reasons(tmp_path: Path):
    _write_minimal_config(tmp_path)
    control_db = tmp_path / "database" / "control.db"
    ledger = Ledger(control_db)
    ledger.set("halt", {"reason": "Manual emergency stop", "at": "2026-12-01T18:00:00+00:00"})

    res = reconcile_control_registry_and_state(tmp_path, dry_run=False)
    assert res["halt_after"] is not None
    assert res["halt_after"].get("reason") == "Manual emergency stop"
    assert "operator" in res["halt_reasons_after"]
    assert res["halt_reasons_after"]["operator"]["authority"] == "operator"
    # Re-run keeps it latched idempotently
    res2 = reconcile_control_registry_and_state(tmp_path, dry_run=False)
    assert res2["halt_updated"] is False
    assert res2["halt_after"]["reason"] == "Manual emergency stop"

