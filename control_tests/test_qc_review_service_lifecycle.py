"""Comprehensive Wave 2 QC Logic Review lifecycle tests for trading_control/service.py & config.json.

All tests are strictly hermetic under pytest's `tmp_path` and NEVER touch live `database/*.db`.
Covers: C01, C02, C03, C04, C06, C07, C08, C10, C11 + Ops Handshake, L01-L08,
PFE Runner Floor, R6, R8, R9, R10, R11, X04, D2, and D4.
"""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import time
from unittest.mock import MagicMock, patch
import uuid

import pytest

from trading_control.accounting import (
    get_halt_reasons,
    record_external_flow,
    set_halt_reason,
)
from trading_control.broker import BrokerError
from trading_control.discovery_store import DiscoveryStore
from trading_control.execution import ExecutionService
from trading_control.options_worker import resolve_cvar_outlay_fraction
from trading_control.service import (
    Controller,
    promote_options_policy,
    reconcile_option_fifo_pnl,
)
from trading_control.types import (
    OrderIntent,
    RiskDecision,
    compute_policy_manifest,
    utcnow,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_controller(tmp_path: Path, cfg_overrides: dict | None = None, *, with_mem_db: bool = True) -> Controller:
    root = tmp_path / "ws"
    (root / "database" / "research").mkdir(parents=True, exist_ok=True)
    (root / "database" / "observed").mkdir(parents=True, exist_ok=True)
    (root / "trading_control").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)

    cfg = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
    cfg["mode"] = "live"
    cfg["concentrated_live_mode"] = True
    cfg["account_number"] = "TEST_ACCT_001"
    cfg["equity_unwind_enabled"] = False
    cfg["require_gpu_priced_at"] = False
    if cfg_overrides:
        cfg.update(cfg_overrides)
    (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    disc_cfg = {"experimental_signals_live_enabled": False}
    (root / "trading_control" / "discovery_config.json").write_text(json.dumps(disc_cfg), encoding="utf-8")

    model_rel = cfg["models"]["momentum_baseline"]["model_path"]
    model_path = root / model_rel
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(
        json.dumps(
            {
                "version": "qc_test_v1",
                "weights": [0.40, 0.30, -0.05],
                "mean": [0.0, 0.0, 0.0],
                "scale": [1.0, 1.0, 1.0],
                "intercept": 0.0,
            }
        ),
        encoding="utf-8",
    )

    if with_mem_db:
        _init_memory_db(root / "database" / "trading_memory.db")

    ctrl = Controller(root)
    ctrl.ledger.register_model("qc_test_v1", "production", {"walk_forward_mean": 0.025})
    return ctrl


def _init_memory_db(mem_db: Path) -> None:
    mem_db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(mem_db))) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS trades (
                order_id TEXT PRIMARY KEY,
                symbol TEXT,
                side TEXT,
                quantity REAL,
                price REAL,
                order_type TEXT,
                status TEXT,
                catalyst_rationale TEXT,
                created_at TEXT,
                average_cost REAL,
                realized_pnl REAL
            );
            CREATE TABLE IF NOT EXISTS options_trades (
                order_id TEXT PRIMARY KEY,
                ref_id TEXT,
                symbol TEXT,
                strategy TEXT,
                option_type TEXT,
                strike REAL,
                expiration_date TEXT,
                side TEXT,
                position_effect TEXT,
                quantity INTEGER,
                limit_price REAL,
                fill_price REAL,
                direction TEXT,
                premium_total REAL,
                collateral_locked REAL,
                pop REAL,
                delta REAL,
                iv REAL,
                status TEXT,
                created_at TEXT,
                closed_at TEXT,
                realized_pnl REAL
            );
            CREATE TABLE IF NOT EXISTS options_positions (
                instrument_id TEXT PRIMARY KEY,
                symbol TEXT,
                strategy TEXT,
                option_type TEXT,
                strike REAL,
                expiration_date TEXT,
                side TEXT,
                quantity INTEGER,
                average_open_price REAL,
                current_mark REAL,
                unrealized_pnl REAL,
                unrealized_pnl_pct REAL,
                collateral_locked REAL,
                high_watermark REAL,
                stop_loss REAL,
                take_profit REAL,
                created_at TEXT,
                updated_at TEXT,
                delta REAL
            );
            CREATE TABLE IF NOT EXISTS live_positions (
                symbol TEXT PRIMARY KEY,
                shares REAL,
                avg_cost REAL,
                current_price REAL,
                current_value REAL,
                unrealized_pnl REAL,
                unrealized_pnl_pct REAL,
                updated_at TEXT
            );
            CREATE TABLE IF NOT EXISTS position_highs (
                symbol TEXT PRIMARY KEY,
                peak_price REAL,
                entry_cost REAL,
                updated_at TEXT
            );
            CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                timestamp TEXT PRIMARY KEY,
                total_value REAL,
                equity_value REAL,
                options_value REAL,
                cash REAL,
                buying_power REAL,
                unsettled_funds REAL
            );
            """
        )


def _rth_session(now_utc: datetime | None = None, *, mins_since_open: float = 120.0) -> dict:
    now = now_utc or datetime.now(timezone.utc)
    return {
        "open": True,
        "session": now.date().isoformat(),
        "open_time": (now - timedelta(minutes=mins_since_open)).isoformat(),
        "close": (now + timedelta(hours=3)).isoformat(),
        "market_hours": "regular_hours",
        "is_extended": False,
        "mins_since_open": mins_since_open,
        "observed_at": now.isoformat(),
    }


def _register_prod_options_policy(ctrl: Controller) -> dict:
    manifest = compute_policy_manifest(
        ctrl.config,
        asset="option",
        strategy_id="options_momentum_breakout",
        version="options_breakout_v1",
    )
    ctrl.ledger.register_model(
        "options_breakout_v1",
        "production",
        {
            "manifest": manifest,
            "policy_hash": manifest["policy_hash"],
            "walk_forward_mean": None,
            "operator_authorized": True,
        },
    )
    return manifest


# ---------------------------------------------------------------------------
# 1. C01 / C02 — Atomic Risk Marks, External Flows, & Independent Halt Reasons
# ---------------------------------------------------------------------------
def test_c01_c02_atomic_external_flow_and_independent_legacy_writer_halt(tmp_path):
    ctrl = _make_controller(tmp_path)
    ctrl.metadata = {"account_number": "TEST_ACCT_001", "option_level": "option_level_2"}
    now_iso = utcnow()

    # Seed baseline risk mark at $3,000 + an operator manual halt that MUST NEVER be clobbered!
    ctrl.ledger.set(
        "risk_marks",
        {
            "day": now_iso[:10],
            "day_start": 3000.0,
            "week": "2026-W49",
            "week_start": 3000.0,
            "peak": 3000.0,
            "last_equity": 3000.0,
            "observed_at": now_iso,
        },
    )
    set_halt_reason(ctrl.ledger, "operator_manual", "Operator manual hold", authority="operator")
    # Queue an external deposit of +$500 atomically
    record_external_flow(ctrl.ledger, 500.0, flow_id="ext_dep_001", source="bank_ach")

    def _fake_reconcile(competing_writers: list[str]):
        if competing_writers:
            set_halt_reason(
                ctrl.ledger,
                "legacy_writer",
                f"Competing legacy writers detected: {competing_writers}",
                authority="system",
            )
        else:
            from trading_control.accounting import clear_halt_reason
            clear_halt_reason(ctrl.ledger, "legacy_writer", authority="system")
        return {
            "complete": True,
            "exposure_complete": True,
            "observed_at": utcnow(),
            "equity": 3500.0,
            "buying_power": 3500.0,
            "cash": 3500.0,
            "options_value": 0.0,
            "positions": {},
            "option_positions": {},
            "orders": [],
            "quotes": {},
            "planned_risk": 0.0,
            "option_level": "option_level_2",
        }

    with patch.object(ctrl, "reconcile", side_effect=lambda: _fake_reconcile(["legacy_bot.py"])), \
         patch.object(ctrl, "cancel_stale_entry_orders", return_value=[]), \
         patch.object(ctrl, "monitor_protection", return_value=[]), \
         patch.object(ctrl, "screen_entries", return_value=[]):
        ctrl.cycle()

    reasons_1 = get_halt_reasons(ctrl.ledger)
    assert "operator_manual" in reasons_1
    assert "legacy_writer" in reasons_1

    # Risk marks must have consumed the $500 external flow atomically -> day_start adjusted to 3500 (no false profit/loss)
    rm = ctrl.ledger.get("risk_marks")
    assert rm["day_start"] == pytest.approx(3500.0, abs=0.01)
    assert rm["peak"] == pytest.approx(3500.0, abs=0.01)

    # Next cycle: legacy writer clears -> ONLY 'legacy_writer' clears; 'operator_manual' MUST stay latched!
    with patch.object(ctrl, "reconcile", side_effect=lambda: _fake_reconcile([])), \
         patch.object(ctrl, "cancel_stale_entry_orders", return_value=[]), \
         patch.object(ctrl, "monitor_protection", return_value=[]), \
         patch.object(ctrl, "screen_entries", return_value=[]):
        ctrl.cycle()

    reasons_2 = get_halt_reasons(ctrl.ledger)
    assert "legacy_writer" not in reasons_2
    assert "operator_manual" in reasons_2
    assert ctrl.ledger.get("halt") is not None


# ---------------------------------------------------------------------------
# 2. C03 — Pagination Completeness, Option Valuation, Ambiguous Match, & No Blind 90s Reject
# ---------------------------------------------------------------------------
def test_c03_partial_pagination_option_valuation_ambiguous_match_and_no_blind_90s_reject(tmp_path):
    ctrl = _make_controller(tmp_path)
    ctrl.metadata = {"account_number": "TEST_ACCT_001", "option_level": "option_level_2", "limited_margin": True}
    now_iso = utcnow()
    cid = "opt-cid-c03"

    class PartialBroker:
        schemas = {
            "get_account_portfolio": {},
            "get_account_balances": {},
            "get_option_positions": {},
            "get_option_quotes": {},
            "get_option_instrument": {},
            "get_equity_positions": {},
            "get_equity_orders": {},
            "get_option_orders": {},
        }

        def call(self, name, args):
            if name == "get_portfolio":
                return {"total_value": "3200.00", "equity_value": "200.00", "options_value": "100.00", "cash": "3000.00", "buying_power": {"buying_power": "3000.00"}}
            if name == "get_account_balances":
                return {"balances": {"buying_power": "3000.00", "cash": "3000.00"}}
            if name == "get_option_quotes":
                raise BrokerError("OPRA timeout")
            if name == "get_option_instrument":
                raise BrokerError("instrument lookup timeout")
            return {"results": []}

        def pages_with_meta(self, tool, args, field, max_pages=100):
            if tool == "get_equity_positions":
                return {
                    "rows": [{"symbol": "AAPL", "quantity": "10", "average_buy_price": "200.00", "shares_available_for_sells": "10", "shares_available_for_exercise": "10"}],
                    "complete": False,
                    "truncated": True,
                    "error": "pagination_truncated",
                    "pages_fetched": 1,
                }
            if tool == "get_option_positions":
                return {
                    "rows": [{"option_id": cid, "chain_symbol": "PFE", "type": "long", "quantity": "1", "average_price": "100.0", "trade_value_multiplier": "100", "expiration_date": "2026-12-18"}],
                    "complete": True,
                    "truncated": False,
                    "error": None,
                    "pages_fetched": 1,
                }
            return {"rows": [], "complete": False, "truncated": True, "error": "orders_truncated", "pages_fetched": 1}

    ctrl.broker = PartialBroker()
    with patch.object(ctrl, "quotes", return_value={"AAPL": {"symbol": "AAPL", "bid": 200.0, "ask": 200.05, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False}}):
        acct = ctrl.reconcile()

    assert acct["exposure_complete"] is False
    assert acct["option_valuation_complete"] is False
    assert cid in acct["valuation_degraded_contracts"]
    assert acct["reconciliation_incomplete_reason"]

    # RiskManager blocks NEW opens when exposure_complete=False, while STILL allowing protective close!
    open_intent = OrderIntent(
        "ref-c03-open", "TEST_ACCT_001", "equity", "MSFT", "buy", 1, 100.0, "open", "momentum_baseline", "qc_test_v1",
        planned_loss=5.0, expected_net_profit=2.0, stop_price=95.0,
        quote={"symbol": "MSFT", "bid": 99.95, "ask": 100.0, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
    )
    close_intent = OrderIntent(
        "ref-c03-close", "TEST_ACCT_001", "equity", "AAPL", "sell", 5, 200.0, "close", "protection",
        quote={"symbol": "AAPL", "bid": 200.0, "ask": 200.05, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
    )
    assert ctrl.risk.evaluate(open_intent, acct).allowed is False
    assert ctrl.risk.evaluate(close_intent, acct).allowed is True

    # Ambiguous match & no blind 90s rejection test
    old_ts = (datetime.now(timezone.utc) - timedelta(seconds=180)).isoformat()
    amb_intent = OrderIntent(
        "ref-amb-opt", "TEST_ACCT_001", "option", "PFE", "buy", 1, 1.05, "open", "options_momentum_breakout", "options_breakout_v1",
        legs=({"option_id": cid, "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
    )
    ctrl.ledger.reserve(amb_intent, RiskDecision(True, "ok", 105.0, 105.0))
    ctrl.ledger.update_intent("ref-amb-opt", "unknown")
    with ctrl.ledger.transaction() as c:
        c.execute("UPDATE intents SET created_at=?, updated_at=? WHERE ref_id=?", (old_ts, old_ts, "ref-amb-opt"))

    # Two identical manual orders match ambiguously -> MUST refuse attribution and preserve reservation!
    dup_orders = [
        {"id": "man-1", "state": "confirmed", "chain_symbol": "PFE", "quantity": "1", "price": "1.05", "created_at": old_ts,
         "legs": [{"option_id": cid, "side": "buy", "position_effect": "open"}]},
        {"id": "man-2", "state": "confirmed", "chain_symbol": "PFE", "quantity": "1", "price": "1.05", "created_at": old_ts,
         "legs": [{"option_id": cid, "side": "buy", "position_effect": "open"}]},
    ]
    ctrl._reconcile_unresolved_intents([], dup_orders, eq_orders_complete=True, opt_orders_complete=True)
    row_amb = ctrl.ledger.intent("ref-amb-opt")
    assert row_amb["state"] == "unknown"
    assert row_amb["cash"] == pytest.approx(105.0)
    with ctrl.ledger.connect() as c:
        amb_ev = c.execute("SELECT COUNT(*) FROM events WHERE kind='ambiguous_intent_attribution'").fetchone()[0]
    assert amb_ev >= 1

    # No matching order + INCOMPLETE pagination -> MUST NOT auto-reject at 90s!
    ctrl._reconcile_unresolved_intents([], [], eq_orders_complete=True, opt_orders_complete=False)
    assert ctrl.ledger.intent("ref-amb-opt")["state"] == "unknown"
    assert ctrl.ledger.intent("ref-amb-opt")["cash"] == pytest.approx(105.0)

    # Finding #1 (C03): Null/unavailable get_order_by_id MUST preserve reservation (never auto-reject!)
    ctrl.ledger.update_intent("ref-amb-opt", "unknown", "missing-broker-id-99")
    ctrl.broker.get_order_by_id = MagicMock(return_value=None)
    ctrl.broker.lookup_order_by_id = MagicMock(
        return_value={"status": "unavailable", "order": None, "reason": "null_order_payload", "raw_present": True}
    )
    ctrl._reconcile_unresolved_intents([], [], eq_orders_complete=True, opt_orders_complete=True)
    assert ctrl.ledger.intent("ref-amb-opt")["state"] == "unknown"
    assert ctrl.ledger.intent("ref-amb-opt")["cash"] == pytest.approx(105.0)

    # Complete pagination + authoritative lookup_order_by_id confirming 'absent' -> transitions cleanly to rejected!
    ctrl.broker.lookup_order_by_id = MagicMock(
        return_value={"status": "absent", "order": None, "reason": "confirmed_absent", "raw_present": True}
    )
    ctrl._reconcile_unresolved_intents([], [], eq_orders_complete=True, opt_orders_complete=True)
    assert ctrl.ledger.intent("ref-amb-opt")["state"] == "rejected"
    assert ctrl.ledger.intent("ref-amb-opt")["cash"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 3. C04 — Isolate Research & Shadow Book from Protective Exits & Stale Cancel
# ---------------------------------------------------------------------------
def test_c04_corrupted_research_artifact_isolates_entries_while_running_protection_and_stale_cancel(tmp_path):
    ctrl = _make_controller(tmp_path)
    ctrl.metadata = {"account_number": "TEST_ACCT_001", "option_level": "option_level_2"}
    # Corrupt candidate artifact JSON
    cand_path = ctrl.root / "database" / "research" / "cand_bad.json"
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    cand_path.write_text("{corrupt json !!!", encoding="utf-8")
    ctrl.ledger.set("research_candidate", {"path": "database/research/cand_bad.json"})

    call_order = []
    acct_stub = {
        "complete": True,
        "exposure_complete": True,
        "observed_at": utcnow(),
        "equity": 3100.0,
        "buying_power": 2500.0,
        "cash": 2500.0,
        "options_value": 100.0,
        "positions": {},
        "option_positions": {},
        "orders": [],
        "quotes": {},
        "planned_risk": 0.0,
        "option_level": "option_level_2",
    }
    screen_mock = MagicMock(return_value=[])
    with patch.object(ctrl, "reconcile", return_value=acct_stub), \
         patch.object(ctrl, "cancel_stale_entry_orders", side_effect=lambda a: call_order.append("stale_cancel") or [{"order_id": "s1"}]), \
         patch.object(ctrl, "monitor_protection", side_effect=lambda a: call_order.append("protection") or [{"symbol": "PFE", "reason": "stop", "result": {"state": "confirmed"}}]), \
         patch.object(ctrl, "screen_entries", screen_mock):
        health = ctrl.cycle()

    assert call_order == ["stale_cancel", "protection"]
    assert health["research_degraded"] is True
    assert health["research_error"]
    assert ctrl.ledger.get("research_status")["degraded"] is True
    screen_mock.assert_not_called()


# ---------------------------------------------------------------------------
# 4. C06 — Canonical Execution-Level Option FIFO, Multi-Leg, Unresolved Equity, Anchor Clocks
# ---------------------------------------------------------------------------
def test_c06_canonical_option_fifo_partial_cancel_multileg_unresolved_equity_and_anchor_clocks(tmp_path):
    ctrl = _make_controller(tmp_path)
    mem_db = ctrl._memory_db_path()
    cid_call = "opt-c06-call"
    cid_put = "opt-c06-put"
    t0 = "2026-11-10T14:30:00+00:00"
    t1 = "2026-11-10T15:00:00+00:00"
    t2 = "2026-11-10T16:00:00+00:00"
    t3 = "2026-11-10T17:00:00+00:00"
    t_future = "2026-11-11T14:30:00+00:00"

    # Seed pre-trade option anchor to verify distinct lifecycle clocks populate
    from trading_control.option_sim_tracker import record_pretrade_option_anchor
    record_pretrade_option_anchor(
        mem_db,
        contract_id=cid_call,
        symbol="SOFI",
        option_type="call",
        strike=15.0,
        expiration_date="2026-12-18",
        quantity=2,
        limit_price=1.00,
        candidate={"spot": 15.0, "iv": 0.45, "greeks": {"delta": 0.50, "iv": 0.45}},
        quote={"bid": 0.98, "ask": 1.02},
        order_id="open-1",
        ref_id="ref-open-1",
    )

    # 2 opens (1 @ 1.00 at t0, 1 @ 1.20 at t1), 1 partially-filled cancelled close (1 @ 1.30 at t2 with duplicate exec id!),
    # 1 filled close (1 @ 1.15 at t3), plus a PUT open at same strike/expiry and a FUTURE open that must NEVER cross-match!
    opt_orders = [
        {
            "id": "open-1", "ref_id": "ref-open-1", "state": "filled", "chain_symbol": "SOFI",
            "direction": "debit", "price": "1.00", "quantity": "1", "processed_quantity": "1",
            "trade_value_multiplier": "100", "created_at": t0, "updated_at": t0,
            "legs": [{"option_id": cid_call, "side": "buy", "position_effect": "open", "strike_price": "15.0", "option_type": "call", "expiration_date": "2026-12-18",
                      "executions": [{"id": "ex-o1", "price": "1.00", "quantity": "1", "timestamp": t0}]}],
        },
        {
            "id": "open-2", "ref_id": "ref-open-2", "state": "filled", "chain_symbol": "SOFI",
            "direction": "debit", "price": "1.20", "quantity": "1", "processed_quantity": "1",
            "trade_value_multiplier": "100", "created_at": t1, "updated_at": t1,
            "legs": [{"option_id": cid_call, "side": "buy", "position_effect": "open", "strike_price": "15.0", "option_type": "call", "expiration_date": "2026-12-18",
                      "executions": [{"id": "ex-o2", "price": "1.20", "quantity": "1", "timestamp": t1}]}],
        },
        {
            "id": "open-put-same-strike", "state": "filled", "chain_symbol": "SOFI",
            "direction": "debit", "price": "0.50", "quantity": "1", "processed_quantity": "1",
            "trade_value_multiplier": "100", "created_at": t0, "updated_at": t0,
            "legs": [{"option_id": cid_put, "side": "buy", "position_effect": "open", "strike_price": "15.0", "option_type": "put", "expiration_date": "2026-12-18",
                      "executions": [{"id": "ex-put", "price": "0.50", "quantity": "1", "timestamp": t0}]}],
        },
        {
            # Partially filled cancelled close (1 filled out of 2) with DUPLICATE execution id to verify dedup!
            "id": "close-partial-cancel", "state": "cancelled", "chain_symbol": "SOFI",
            "direction": "credit", "price": "1.30", "quantity": "2", "processed_quantity": "1",
            "trade_value_multiplier": "100", "created_at": t2, "updated_at": t2,
            "legs": [{"option_id": cid_call, "side": "sell", "position_effect": "close", "strike_price": "15.0", "option_type": "call", "expiration_date": "2026-12-18",
                      "executions": [
                          {"id": "ex-c1", "price": "1.30", "quantity": "1", "timestamp": t2},
                          {"id": "ex-c1", "price": "1.30", "quantity": "1", "timestamp": t2},
                      ]}],
        },
        {
            "id": "close-2", "state": "filled", "chain_symbol": "SOFI",
            "direction": "credit", "price": "1.15", "quantity": "1", "processed_quantity": "1",
            "trade_value_multiplier": "100", "created_at": t3, "updated_at": t3,
            "legs": [{"option_id": cid_call, "side": "sell", "position_effect": "close", "strike_price": "15.0", "option_type": "call", "expiration_date": "2026-12-18",
                      "executions": [{"id": "ex-c2", "price": "1.15", "quantity": "1", "timestamp": t3}]}],
        },
        {
            # Future open after closes: MUST NEVER match earlier closes!
            "id": "open-future", "state": "filled", "chain_symbol": "SOFI",
            "direction": "debit", "price": "0.25", "quantity": "1", "processed_quantity": "1",
            "trade_value_multiplier": "100", "created_at": t_future, "updated_at": t_future,
            "legs": [{"option_id": cid_call, "side": "buy", "position_effect": "open", "strike_price": "15.0", "option_type": "call", "expiration_date": "2026-12-18",
                      "executions": [{"id": "ex-ofut", "price": "0.25", "quantity": "1", "timestamp": t_future}]}],
        },
        {
            # Multi-leg spread order -> BOTH legs must mirror into options_trades!
            "id": "ord-multileg", "state": "filled", "chain_symbol": "AAPL",
            "direction": "debit", "price": "0.80", "quantity": "1", "processed_quantity": "1",
            "trade_value_multiplier": "100", "created_at": t_future, "updated_at": t_future,
            "legs": [
                {"option_id": "aapl-c1", "side": "buy", "position_effect": "open", "strike_price": "220.0", "option_type": "call", "expiration_date": "2026-12-18",
                 "executions": [{"id": "ex-ml0", "price": "2.00", "quantity": "1", "timestamp": t_future}]},
                {"option_id": "aapl-c2", "side": "sell", "position_effect": "open", "strike_price": "225.0", "option_type": "call", "expiration_date": "2026-12-18",
                 "executions": [{"id": "ex-ml1", "price": "1.20", "quantity": "1", "timestamp": t_future}]},
            ],
        },
    ]

    fifo = reconcile_option_fifo_pnl(opt_orders)
    # Close 1 matches Open 1 (1.30 - 1.00)*100 = +30.00; Close 2 matches Open 2 (1.15 - 1.20)*100 = -5.00; Net = +25.00
    assert fifo["by_close_order"]["close-partial-cancel"]["gross_pnl"] == pytest.approx(30.0)
    assert fifo["by_close_order"]["close-2"]["gross_pnl"] == pytest.approx(-5.0)
    assert fifo["gross_realized_pnl"] == pytest.approx(25.0)
    assert fifo["unmatched_close_contracts"] == pytest.approx(0.0)

    # Equity sell WITHOUT an opening buy lot -> MUST track unresolved basis explicitly (never zero-cost!)
    eq_orders = [
        {"id": "eq-sell-unmatched", "symbol": "LEGACY", "side": "sell", "state": "filled", "quantity": "10", "cumulative_quantity": "10", "average_price": "25.0", "created_at": t2, "updated_at": t2}
    ]
    ctrl.reconcile_legacy_records(eq_orders, opt_orders, positions={}, option_positions={})

    with closing(sqlite3.connect(str(mem_db))) as conn:
        ot_rows = dict(conn.execute("SELECT order_id, realized_pnl FROM options_trades").fetchall())
        assert ot_rows["close-partial-cancel"] == pytest.approx(30.0)
        assert ot_rows["close-2"] == pytest.approx(-5.0)
        assert "ord-multileg" in ot_rows
        assert "ord-multileg:leg1" in ot_rows

        anc_cols = {r[1] for r in conn.execute("PRAGMA table_info(option_sim_anchors)").fetchall()}
        if "first_fill_ts" in anc_cols:
            from trading_control.types import parse_timestamp
            clk = conn.execute(
                "SELECT submitted_ts, first_fill_ts, last_fill_ts FROM option_sim_anchors WHERE order_id='open-1'"
            ).fetchone()
            assert clk is not None
            assert clk[0] is not None
            assert parse_timestamp(clk[1]) == parse_timestamp(t0)

    pnl_rec = ctrl.ledger.get("pnl_reconciliation")
    assert pnl_rec["fifo_method"] == "execution_level_option_id_fifo"
    assert pnl_rec["equity_unresolved_opening_shares"] == pytest.approx(10.0)
    assert pnl_rec["equity_unresolved_sells"] >= 1


# ---------------------------------------------------------------------------
# 5. C07 — DTE Outright Close Label, Synthetic Gain-Lock Advisory, & No Fake Close Fills
# ---------------------------------------------------------------------------
def test_c07_dte_outright_close_gain_lock_advisory_and_no_fake_shadow_or_queued_fills(tmp_path):
    ctrl = _make_controller(tmp_path)
    now_utc = datetime.now(timezone.utc)
    sess = _rth_session(now_utc)
    cid = "opt-c07-dte"

    # (A) Level 3 <=4 DTE single-leg close -> MUST be labeled 'dte_outright_close', NEVER 'atomic_roll'!
    account_dte = {
        "option_level": "option_level_3",
        "options_centric_mode": True,
        "equity": 3200.0,
        "cash": 2000.0,
        "buying_power": 2000.0,
        "option_positions": {
            cid: {
                "symbol": "PFE",
                "side": "long",
                "option_type": "call",
                "strike_price": 28.0,
                "average_premium": 1.00,
                "quantity": 1,
                "dte_days": 3.0,
                "expiration_date": (now_utc.date() + timedelta(days=3)).isoformat(),
                "continuation_edge_usd": 15.0,
                "created_at": (now_utc - timedelta(days=2)).isoformat(),
            }
        },
        "orders": [],
        "quotes": {"PFE": {"bid": 28.0, "ask": 28.02, "observed_at": now_utc.isoformat()}},
    }
    ctrl.broker.call = MagicMock(
        return_value={"results": [{"quote": {"instrument_id": cid, "bid_price": "1.02", "ask_price": "1.04", "updated_at": now_utc.isoformat(), "delta": "0.50"}}]}
    )
    # Return 'queued' (unfilled) order with real order_id -> C07: fill_price MUST be None, premium_total=0, realized_pnl=0!
    ctrl.executor.submit = MagicMock(return_value={"state": "queued", "order_id": "brk-c07-q1"})
    props = ctrl.monitor_options(account_dte, sess)
    assert len(props) == 1
    assert props[0]["reason"] == "dte_outright_close"
    assert "atomic_roll" not in props[0]["reason"]

    with closing(sqlite3.connect(str(ctrl._memory_db_path()))) as conn:
        row = conn.execute("SELECT order_id, fill_price, premium_total, realized_pnl, status FROM options_trades WHERE order_id='brk-c07-q1'").fetchone()
        assert row is not None
        assert row[1] is None  # fill_price MUST NOT be stamped before broker fill!
        assert row[2] == pytest.approx(0.0)
        assert row[3] == pytest.approx(0.0)

    # Shadow result MUST NEVER be written into live options_trades (and no random UUID!)
    ctrl.executor.submit = MagicMock(return_value={"state": "shadow"})
    ctrl.monitor_options(account_dte, sess)
    with closing(sqlite3.connect(str(ctrl._memory_db_path()))) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM options_trades").fetchone()[0]
    assert cnt == 1

    # (B) Synthetic gain-lock when PDT-blocked -> 'advisory_recommendation' (NEVER 'routed'!), and does NOT block screen_entries!
    with patch("trading_control.service.PDTGovernor.check_exit_permission", return_value=(False, "pdt_limit")), \
         patch("trading_control.service.PDTGovernor.get_synthetic_gain_lock_recommendation", return_value={"short_strike": 29.0}):
        props_adv = ctrl.monitor_options(account_dte, sess)
    assert len(props_adv) == 1
    assert props_adv[0]["status"] == "advisory_recommendation"
    assert props_adv[0]["result"]["state"] == "advisory_recommendation"
    assert props_adv[0]["order_submitted"] is False

    # Verify cycle() does NOT suppress screen_entries on advisory_recommendation!
    screen_spy = MagicMock(return_value=[])
    ctrl.metadata = {"account_number": "TEST_ACCT_001", "option_level": "option_level_3"}
    with patch.object(ctrl, "reconcile", return_value={**account_dte, "complete": True, "exposure_complete": True, "observed_at": utcnow(), "positions": {}, "planned_risk": 0.0}), \
         patch.object(ctrl, "cancel_stale_entry_orders", return_value=[]), \
         patch.object(ctrl, "monitor_protection", return_value=props_adv), \
         patch.object(ctrl, "screen_entries", screen_spy):
        ctrl.cycle()
    screen_spy.assert_called_once()


# ---------------------------------------------------------------------------
# 6. C08 — Content-Addressed Policy Manifest, Shadow Bootstrap, & Intent Provenance
# ---------------------------------------------------------------------------
def test_c08_content_addressed_policy_manifest_shadow_bootstrap_and_intent_provenance(tmp_path):
    ctrl = _make_controller(tmp_path)

    class MetaBroker:
        schemas = {"get_accounts": {}, "get_account": {}}

        def initialize(self):
            return self.schemas

        def close(self):
            pass

        def call(self, name, args):
            if name == "get_accounts":
                return {"accounts": [{"account_number": "TEST_ACCT_001", "agentic_allowed": True, "option_level": "option_level_2"}]}
            return {"account": {"account_number": "TEST_ACCT_001", "agentic_allowed": True, "option_level": "option_level_2", "buying_power": "3000"}}

    ctrl.broker = MetaBroker()
    ctrl.connect()

    reg = ctrl.ledger.model("options_breakout_v1")
    assert reg is not None
    assert reg["status"] == "shadow"
    assert reg["report"]["walk_forward_mean"] is None
    assert "0-2 DTE" not in str(reg["report"].get("description") or "")
    assert "7-35 DTE" in str(reg["report"].get("description") or "")
    expected_manifest = compute_policy_manifest(
        ctrl.config, asset="option", strategy_id="options_momentum_breakout", version="options_breakout_v1"
    )
    assert reg["report"]["policy_hash"] == expected_manifest["policy_hash"]

    # Unauthorized production promotion MUST raise ValueError
    with pytest.raises(ValueError):
        promote_options_policy(ctrl.ledger, ctrl.config, status="production", operator_authorized=False)

    # Authorized promotion with valid evidence succeeds
    promoted = promote_options_policy(
        ctrl.ledger,
        ctrl.config,
        status="production",
        evidence={"completed_trades": 25, "walk_forward_mean": 0.04},
        operator_authorized=True,
    )
    assert promoted["status"] == "production"
    assert ctrl.ledger.model("options_breakout_v1")["status"] == "production"


# ---------------------------------------------------------------------------
# 7. C10 — Shadow Book Rotation & Test/Prod Policy Parity
# ---------------------------------------------------------------------------
def test_c10_shadow_book_rotates_retired_versions_and_no_pytest_policy_divergence(tmp_path):
    ctrl = _make_controller(tmp_path)
    ctrl.metadata = {"account_number": "TEST_ACCT_001", "option_level": "option_level_2"}
    now_dt = datetime.now(timezone.utc)
    q_live = {"F": {"symbol": "F", "bid": 10.0, "ask": 10.02, "observed_at": now_dt.isoformat(), "received_at": now_dt.isoformat(), "source": "robinhood", "synthetic": False}}
    feats = {"F": {"observed_at": (now_dt - timedelta(hours=1)).isoformat(), "features": [0.05, 0.08, 0.02]}}

    # Open paper position under retired candidate v1
    model_v1 = {"version": "cand_v1", "weights": [0.0, 0.0, 0.0], "intercept": 2.0, "mean": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]}
    ctrl.shadow.cycle(model_v1, feats, q_live, {"open": True, "session": now_dt.date().isoformat()}, 3000.0, now_dt)
    assert "cand_v1" in ctrl.shadow.list_open_book_versions()

    # Rotate candidate artifact to v2 and run cycle() -> BOTH v1 (retired) and v2 MUST advance!
    cand_path = ctrl.root / "database" / "research" / "cand_v2.json"
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    model_v2 = {"version": "cand_v2", "weights": [0.0, 0.0, 0.0], "intercept": 2.0, "mean": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]}
    cand_path.write_text(json.dumps(model_v2), encoding="utf-8")
    ctrl.ledger.set("research_candidate", {"path": "database/research/cand_v2.json"})
    ctrl.ledger.set("momentum_features", feats)

    acct_stub = {
        "complete": True, "exposure_complete": True, "observed_at": now_dt.isoformat(),
        "equity": 3000.0, "buying_power": 3000.0, "cash": 3000.0, "options_value": 0.0,
        "positions": {}, "option_positions": {}, "orders": [], "quotes": q_live,
        "planned_risk": 0.0, "option_level": "option_level_2",
    }
    with patch.object(ctrl, "reconcile", return_value=acct_stub), \
         patch.object(ctrl, "cancel_stale_entry_orders", return_value=[]), \
         patch.object(ctrl, "monitor_protection", return_value=[]), \
         patch.object(ctrl, "screen_entries", return_value=[]), \
         patch("trading_control.service.market_session", return_value=_rth_session(now_dt)):
        health = ctrl.cycle()

    assert health["shadow_books"]["active"]["model_version"] == "cand_v2"
    assert "cand_v1" in health["shadow_books"]["retired_advanced"]
    assert health["shadow_books"]["retired_advanced"]["cand_v1"]["exits_only"] is True

    # Policy parity: PYTEST_CURRENT_TEST set vs unset produces IDENTICAL dynamic risk profile!
    old_env = os.environ.get("PYTEST_CURRENT_TEST")
    try:
        os.environ["PYTEST_CURRENT_TEST"] = "test_parity"
        prof_with = ctrl.compute_dynamic_options_risk_profile(acct_stub)
        os.environ.pop("PYTEST_CURRENT_TEST", None)
        prof_without = ctrl.compute_dynamic_options_risk_profile(acct_stub)
    finally:
        if old_env is not None:
            os.environ["PYTEST_CURRENT_TEST"] = old_env
    assert prof_with["effective_limits"] == prof_without["effective_limits"]
    assert prof_with["continuation_padding_usd"] == prof_without["continuation_padding_usd"]


# ---------------------------------------------------------------------------
# 8. C11 + Ops Handshake — In-Flight State, Rotate Flag, Generation ID, SHA-256 Reload, Fast Reconcile
# ---------------------------------------------------------------------------
def test_c11_and_ops_handshake_in_flight_rotate_generation_sha256_and_fast_reconcile(tmp_path):
    ctrl = _make_controller(tmp_path)
    ctrl.metadata = {"account_number": "TEST_ACCT_001", "option_level": "option_level_2"}
    (ctrl.root / "logs" / "system_generation.json").write_text(
        json.dumps({"generation_id": "gen-20261202-alpha"}), encoding="utf-8"
    )

    # In-flight handshake around _submit_intent
    observed_in_flight = []
    in_flight_file = ctrl.root / "logs" / "control_in_flight.json"

    def _spy_submit(intent, account, refresh_quote=None):
        data = json.loads(in_flight_file.read_text(encoding="utf-8"))
        observed_in_flight.append(bool(data["in_flight_order"]))
        return {"state": "confirmed", "order_id": "ord-if-1"}

    ctrl.executor.submit = _spy_submit
    intent = OrderIntent("ref-if", "TEST_ACCT_001", "equity", "AAPL", "buy", 1, 200.0, "open", "momentum_baseline", "qc_test_v1")
    ctrl._submit_intent(intent, {"equity": 3000.0})
    assert observed_in_flight == [True]
    assert json.loads(in_flight_file.read_text(encoding="utf-8"))["in_flight_order"] is False

    # system_generation_id written to control_health.json
    ctrl.write_health({"observed_at": utcnow(), "equity": 3000.0})
    health_doc = json.loads((ctrl.root / "logs" / "control_health.json").read_text(encoding="utf-8"))
    assert health_doc["system_generation_id"] == "gen-20261202-alpha"

    # fast_reconcile_open_orders updates resting order status quickly and records latency timestamps
    ctrl.broker.pages_with_meta = MagicMock(
        side_effect=lambda tool, args, field, max_pages=100: {
            "rows": [{"id": "rest-1", "state": "filled", "symbol": "AAPL", "updated_at": utcnow()}] if tool == "get_equity_orders" else [],
            "complete": True,
            "truncated": False,
            "error": None,
            "pages_fetched": 1,
        }
    )
    acct_rest = {"orders": [{"id": "rest-1", "state": "confirmed", "symbol": "AAPL"}]}
    updates = ctrl.fast_reconcile_open_orders(acct_rest)
    assert isinstance(updates, dict)
    assert updates["open_orders"] == 0
    assert updates["orders_pagination_complete"] is True
    assert updates["decision_ts"] and updates["receipt_ts"]
    assert acct_rest["orders"][0]["state"] == "filled"

    # Rotate flag at safe boundary exits run() cleanly and checkpoints WAL
    flag_path = ctrl.root / "logs" / "rotate_logs_control_run.flag"
    flag_path.write_text("rotate", encoding="utf-8")
    ctrl.config["poll_seconds"] = 0.05
    wal_spy = MagicMock()
    with patch.object(ctrl, "connect", return_value=ctrl.metadata), \
         patch.object(ctrl, "cycle", return_value={"observed_at": utcnow(), "orders": 0}), \
         patch.object(ctrl, "_checkpoint_sqlite_wal_gracefully", wal_spy):
        ctrl.run()
    wal_spy.assert_called_once()
    rot_state = json.loads(in_flight_file.read_text(encoding="utf-8"))
    assert rot_state["in_flight_order"] is False
    assert rot_state["phase"] == "rotating_logs"

    # SHA-256 rollback detection catches rollback to OLDER mtime!
    from trading_control.service import detect_watched_changes, snapshot_watched_fingerprints
    cfg_p = ctrl.root / "trading_control" / "config.json"
    orig_bytes = cfg_p.read_bytes()
    orig_stat = cfg_p.stat()
    snap = snapshot_watched_fingerprints([cfg_p])
    # Modify content AND set mtime BACKWARDS in time by 100s -> mtime check would miss it, SHA-256 catches it!
    cfg_p.write_text(orig_bytes.decode("utf-8") + "\n", encoding="utf-8")
    os.utime(cfg_p, (orig_stat.st_atime - 100, orig_stat.st_mtime - 100))
    changed = detect_watched_changes(snap, [cfg_p])
    assert len(changed) == 1


# ---------------------------------------------------------------------------
# 9. L01 — Pending Cancel Preserves BP & Held options_maximum_loss + Fences Stage 2
# ---------------------------------------------------------------------------
def test_l01_pending_cancel_preserves_bp_options_max_loss_and_fences_stage2(tmp_path):
    ctrl = _make_controller(tmp_path)
    _register_prod_options_policy(ctrl)
    now_utc = datetime.now(timezone.utc)
    old_ts = (now_utc - timedelta(seconds=60)).isoformat()
    cid = "opt-l01-cid"
    wave_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, "options_breakout_v1" + cid + now_utc.date().isoformat()))
    s1_ref = f"{wave_uuid}:maker_s1"

    intent_s1 = OrderIntent(
        s1_ref, "TEST_ACCT_001", "option", "PFE", "buy", 1, 1.00, "open", "options_momentum_breakout", "options_breakout_v1",
        legs=({"option_id": cid, "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
    )
    ctrl.ledger.reserve(intent_s1, RiskDecision(True, "ok", 100.0, 100.0))
    ctrl.ledger.update_intent(s1_ref, "confirmed", "ord-s1-l01")

    acct = {
        "buying_power": 1500.0,
        "cash": 2000.0,
        "limited_margin": True,
        "options_maximum_loss": 400.0,  # Held option loss MUST NEVER be decremented by open buy cancel!
        "orders": [
            {
                "id": "ord-s1-l01", "ref_id": s1_ref, "state": "confirmed", "chain_symbol": "PFE",
                "price": "1.00", "quantity": "1", "cumulative_quantity": "0", "created_at": old_ts,
                "legs": [{"option_id": cid, "side": "buy", "position_effect": "open"}],
            }
        ],
    }

    # Broker returns NON-TERMINAL 'pending_cancel'
    ctrl.broker.schemas = {"cancel_option_order": {}}
    ctrl.broker.call = MagicMock(return_value={"order": {"id": "ord-s1-l01", "state": "pending_cancel"}})
    res_pend = ctrl.cancel_stale_entry_orders(acct)
    assert len(res_pend) == 1
    assert res_pend[0]["confirmed_cancelled"] is False
    assert acct["buying_power"] == pytest.approx(1500.0)  # BP NOT prematurely credited!
    assert acct["options_maximum_loss"] == pytest.approx(400.0)  # Held loss untouched!
    assert len(acct["orders"]) == 1  # Kept in account['orders'] to fence Stage 2!
    assert acct["orders"][0]["state"] == "pending_cancel"
    assert ctrl.ledger.intent(s1_ref)["cash"] == pytest.approx(100.0)  # Reservation preserved!

    # Now broker confirms terminal 'cancelled'
    acct["orders"][0]["state"] = "confirmed"
    ctrl.broker.call = MagicMock(return_value={"order": {"id": "ord-s1-l01", "state": "cancelled"}})
    res_conf = ctrl.cancel_stale_entry_orders(acct)
    assert len(res_conf) == 1
    assert res_conf[0]["confirmed_cancelled"] is True
    assert acct["buying_power"] == pytest.approx(1600.0)  # Verified unfilled $100 credited!
    assert acct["options_maximum_loss"] == pytest.approx(400.0)  # STILL untouched!
    assert acct["orders"] == []


# ---------------------------------------------------------------------------
# 10. L02 — Reaper Ownership Policy & Partial-Fill Remainder TTL
# ---------------------------------------------------------------------------
def test_l02_reaper_leaves_external_gfd_untouched_adopts_explicit_and_reaps_partial_fill_remainder(tmp_path):
    ctrl = _make_controller(tmp_path, {"adopted_order_ids": ["ord-adopted-1"]})
    now_utc = datetime.now(timezone.utc)
    old_ts = (now_utc - timedelta(seconds=300)).isoformat()
    cid_pf = "opt-l02-pf"

    # Register controller-owned partially filled order (1 of 3 filled, 2 resting!)
    pf_intent = OrderIntent(
        "ref-l02-pf:maker_s1", "TEST_ACCT_001", "option", "AAPL", "buy", 3, 1.50, "open", "options_momentum_breakout", "options_breakout_v1",
        legs=({"option_id": cid_pf, "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
    )
    ctrl.ledger.reserve(pf_intent, RiskDecision(True, "ok", 450.0, 450.0))
    ctrl.ledger.update_intent("ref-l02-pf:maker_s1", "partially_filled", "ord-pf-1")

    acct = {
        "buying_power": 1000.0,
        "cash": 2000.0,
        "limited_margin": True,
        "options_maximum_loss": 200.0,
        "orders": [
            # 1. External manual GFD order -> MUST be left untouched!
            {"id": "ord-manual-gfd", "state": "confirmed", "symbol": "MSFT", "side": "buy", "price": "300.0", "quantity": "2", "cumulative_quantity": "0", "created_at": old_ts},
            # 2. Explicitly adopted order -> MUST be reaped!
            {"id": "ord-adopted-1", "state": "confirmed", "symbol": "NVDA", "side": "buy", "price": "100.0", "quantity": "1", "cumulative_quantity": "0", "created_at": old_ts},
            # 3. Partially filled controller order (1/3 filled) -> MUST reap remaining 2 contracts without purging zero-fill records!
            {
                "id": "ord-pf-1", "ref_id": "ref-l02-pf:maker_s1", "state": "partially_filled", "chain_symbol": "AAPL",
                "price": "1.50", "quantity": "3", "cumulative_quantity": "1", "created_at": old_ts,
                "legs": [{"option_id": cid_pf, "side": "buy", "position_effect": "open"}],
            },
        ],
    }

    ctrl.broker.schemas = {"cancel_equity_order": {}, "cancel_option_order": {}}
    ctrl.broker.call = MagicMock(side_effect=lambda tool, args: {"order": {"id": args["order_id"], "state": "cancelled"}})
    purge_spy = MagicMock()
    with patch.object(ctrl, "_cancel_zero_fill_option_records", purge_spy):
        reaped = ctrl.cancel_stale_entry_orders(acct)

    reaped_ids = {r["order_id"] for r in reaped}
    assert "ord-manual-gfd" not in reaped_ids
    assert "ord-adopted-1" in reaped_ids
    assert "ord-pf-1" in reaped_ids
    assert [o["id"] for o in acct["orders"]] == ["ord-manual-gfd"]
    pf_evt = next(r for r in reaped if r["order_id"] == "ord-pf-1")
    assert pf_evt["completed_filled_qty"] == pytest.approx(1.0)
    assert pf_evt["cancelled_remaining_qty"] == pytest.approx(2.0)
    purge_spy.assert_not_called()  # NEVER purge option records when cumulative_quantity > 0!


# ---------------------------------------------------------------------------
# 11. L03 — Minimum Ticket vs Kelly Cap (No Forced Oversize Clamp)
# ---------------------------------------------------------------------------
def test_l03_min_ticket_exceeds_kelly_cap_declines_without_clamping_up(tmp_path):
    ctrl = _make_controller(
        tmp_path,
        {
            "equity_entries_enabled": False,
            "options_trading_enabled": True,
            "options_centric_mode": True,
            "sniper_options_calibration": True,
            "cvar_kelly_max_contracts": 2,  # Cap = 2 contracts, while $0.40 option needs 3 contracts for $100 min ticket!
            "option_confluence_gate_enabled": False,
            "rmt_stress_cvar_enabled": False,
            "behavioral_tilt_governor_enabled": False,
        },
    )
    _register_prod_options_policy(ctrl)
    DiscoveryStore(ctrl.root / "database" / "discovery.db").set(
        "news_health", {"status": "healthy", "observed_at": utcnow()}
    )
    now_utc = datetime.now(timezone.utc)
    cid = "opt-l03-cheap"
    exp_d = (now_utc.date() + timedelta(days=14)).isoformat()

    ctrl.ledger.set(
        "option_discovery",
        {
            "candidates": [
                {
                    "contract_id": cid, "symbol": "F", "type": "call", "strike": 12.0, "expiration_date": exp_d,
                    "ask": 0.40, "bid": 0.39, "maker_entry_price": 0.40, "spread_fraction": 0.025,
                    "multiplier": 100.0, "dte_days": 14, "spot": 12.0, "iv": 0.45,
                    "greeks": {"delta": 0.50, "gamma": 0.05, "theta": -0.02, "iv": 0.45},
                    "gpu_mc_price": 0.48, "gpu_ref_spot": 12.0, "gpu_priced_at": now_utc.isoformat(),
                    "gpu_mc_pop": 0.60, "gpu_pathwise_ev": 8.0, "gpu_snell_ev": 10.0,
                    "calibrated_position_ev_usd": 10.0, "historical_replay_mean_pnl": 10.0,
                    "historical_replay_profit_fraction": 0.60, "execution_eligible": True, "sniper_qualified": True,
                }
            ]
        },
    )
    ctrl.broker.call = MagicMock(
        return_value={"results": [{"quote": {"instrument_id": cid, "bid_price": "0.39", "ask_price": "0.40", "updated_at": now_utc.isoformat(), "delta": "0.50", "gamma": "0.05", "theta": "-0.02", "implied_volatility": "0.45"}}]}
    )
    submit_spy = MagicMock(return_value={"state": "confirmed", "order_id": "should-not-fire"})
    ctrl.executor.submit = submit_spy
    account = {
        "complete": True, "exposure_complete": True, "observed_at": now_utc.isoformat(),
        "equity": 3200.0, "buying_power": 2000.0, "cash": 2000.0, "options_value": 0.0, "options_maximum_loss": 0.0,
        "positions": {}, "option_positions": {}, "orders": [],
        "quotes": {"F": {"symbol": "F", "bid": 11.99, "ask": 12.01, "observed_at": now_utc.isoformat()}},
        "planned_risk": 0.0, "option_level": "option_level_2", "options_centric_mode": True,
    }
    with patch("trading_control.service.market_session", return_value=_rth_session(now_utc)), \
         patch("trading_control.portfolio_greeks.calculate_cvar_kelly_sizing", return_value=1):
        # Set manifold floor below 0.40 so min_contracts_100=3 is evaluated against kelly_q=1
        with patch.object(ctrl, "catalyst_score", return_value=(0.80, "news")):
            ctrl.config["enforce_sweet_spot_manifold"] = False
            # Override limit_px floor check by passing price=0.70 (min_contracts_100=2, kelly_q=1 < 2!)
            ctrl.ledger.set(
                "option_discovery",
                {
                    "candidates": [
                        {
                            **ctrl.ledger.get("option_discovery")["candidates"][0],
                            "ask": 0.70, "bid": 0.69, "maker_entry_price": 0.70, "gpu_mc_price": 0.85,
                            "spread_fraction": 0.014,
                        }
                    ]
                },
            )
            ctrl.broker.call = MagicMock(
                return_value={"results": [{"quote": {"instrument_id": cid, "bid_price": "0.69", "ask_price": "0.70", "updated_at": now_utc.isoformat(), "delta": "0.50", "gamma": "0.05", "theta": "-0.02", "implied_volatility": "0.45"}}]}
            )
            props = ctrl.screen_entries(account)

    submit_spy.assert_not_called()
    assert props == []
    assert any(s["reason"] == "min_ticket_exceeds_kelly_cap" for s in ctrl._last_option_skips)


# ---------------------------------------------------------------------------
# 12. L04 — Live Config Reload Atomically Updates PortfolioGreekEngine + Malformed JSON Safety
# ---------------------------------------------------------------------------
def test_l04_live_config_reload_propagates_to_greek_engine_and_malformed_json_suspends_only_entries(tmp_path):
    ctrl = _make_controller(tmp_path, {"max_cluster_fraction": 0.50})
    old_hash = ctrl.config_hash
    assert ctrl.risk.greek_engine.cluster_cap_pct == pytest.approx(0.50)

    # Modify config.json -> reload MUST propagate to risk.greek_engine, executor, and shadow!
    cfg_p = ctrl.root / "trading_control" / "config.json"
    cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_data["max_cluster_fraction"] = 0.35
    cfg_p.write_text(json.dumps(cfg_data), encoding="utf-8")

    ok = ctrl._reload_config_atomic()
    assert ok is True
    assert ctrl.config_hash != old_hash
    assert ctrl.risk.greek_engine.cluster_cap_pct == pytest.approx(0.35)
    assert ctrl.shadow.config["max_cluster_fraction"] == pytest.approx(0.35)

    # Corrupt config.json -> cycle() retains last valid config, runs protection & stale cancel, suspends ONLY entries!
    cfg_p.write_text("{invalid json", encoding="utf-8")
    ctrl.metadata = {"account_number": "TEST_ACCT_001", "option_level": "option_level_2"}
    prot_spy = MagicMock(return_value=[])
    reap_spy = MagicMock(return_value=[])
    screen_spy = MagicMock(return_value=[])
    acct_stub = {
        "complete": True, "exposure_complete": True, "observed_at": utcnow(),
        "equity": 3000.0, "buying_power": 3000.0, "cash": 3000.0, "options_value": 0.0,
        "positions": {}, "option_positions": {}, "orders": [], "quotes": {},
        "planned_risk": 0.0, "option_level": "option_level_2",
    }
    with patch.object(ctrl, "reconcile", return_value=acct_stub), \
         patch.object(ctrl, "cancel_stale_entry_orders", reap_spy), \
         patch.object(ctrl, "monitor_protection", prot_spy), \
         patch.object(ctrl, "screen_entries", screen_spy):
        health = ctrl.cycle()

    assert health["config_reload_failed"] is True
    assert ctrl.risk.greek_engine.cluster_cap_pct == pytest.approx(0.35)  # Prior valid config preserved!
    reap_spy.assert_called_once()
    prot_spy.assert_called_once()
    screen_spy.assert_not_called()


# ---------------------------------------------------------------------------
# 13. L05 — Hard Outer Ceilings Enforced Even in Perfect Storm + Transparent Limits
# ---------------------------------------------------------------------------
def test_l05_hard_outer_ceilings_enforced_in_perfect_storm_and_transparent_reporting(tmp_path):
    ctrl = _make_controller(
        tmp_path,
        {
            "options_centric_mode": False,
            "hard_options_loss_ceiling": 0.55,
            "hard_aggregate_risk_ceiling": 0.60,
            "hard_theme_ceiling": 0.50,
            "hard_cash_floor_usd": 1000.0,
            "hard_cash_floor_nav_fraction": 0.30,
            "theme_fraction": 0.70,
        },
    )
    acct = {"equity": 4000.0, "cash": 4000.0, "buying_power": 4000.0, "positions": {}, "options_maximum_loss": 0.0, "planned_risk": 0.0}
    storm_cand = {
        "symbol": "NVDA", "type": "call",
        "gpu_mc_pop": 0.75, "gpu_pathwise_ev": 25.0,
        "historical_replay_profit_fraction": 0.65, "historical_replay_mean_pnl": 35.0,
        "iv_surface_residual": 0.005, "underlying_obi5": 0.30, "earnings_iv_crush_veto": False,
    }
    physics_map = {"NVDA": {"rbergomi_vol_burst_prob": 0.30, "quantum_tunnel_prob": 0.25, "fokker_planck_pinn_drift": 0.05}}
    with patch.object(ctrl, "catalyst_score", return_value=(0.90, "news")):
        prof = ctrl.compute_dynamic_options_risk_profile(acct, candidate=storm_cand, physics_map=physics_map)

    assert prof["is_perfect_storm"] is True
    assert prof["dynamic_options_loss_fraction"] <= 0.55 + 1e-9
    assert prof["dynamic_aggregate_risk_fraction"] <= 0.60 + 1e-9
    assert prof["dynamic_theme_fraction"] <= 0.50 + 1e-9
    assert prof["continuation_padding_usd"] >= max(1000.0, 4000.0 * 0.30) - 1e-6
    assert prof["hard_ceilings"]["hard_options_loss_ceiling"] == pytest.approx(0.55)
    assert "nominal_limits" in prof and "effective_limits" in prof and "binding_constraint" in prof


# ---------------------------------------------------------------------------
# 14. L06 — Bandit Reconciled Fill Only, Atomic Idempotency, Fee Correction Delta & Sequential Positions
# ---------------------------------------------------------------------------
def test_l06_bandit_reconciled_fill_idempotency_fee_correction_and_sequential_positions(tmp_path):
    ctrl = _make_controller(tmp_path)
    cid = "opt-l06-bandit"
    ctx_vec = [0.6, 0.4, 0.2, 0.5, 0.3, 0.1]

    # Register position #1
    ctrl._register_bandit_open_context(
        cid,
        {"regime": "BULL_EXPANSION", "context": ctx_vec, "symbol": "AAPL", "entry_premium": 1.00, "quantity": 1, "order_id": "open-b1"},
    )
    # Placement-time non-reconciled limit update MUST be refused!
    assert ctrl._record_bandit_closed_trade(cid, realized_pnl_usd=0.0, exit_price=1.00, is_reconciled_fill=False) is False
    bandit = ctrl._get_lints_bandit()
    assert bandit._state["BULL_EXPANSION"]["n_obs"] == 0

    # Reconciled actual fill at $1.10 (gross +$10.00, fees $0.10 -> net +$9.90)
    assert ctrl._record_bandit_closed_trade(
        cid, realized_pnl_usd=10.0, entry_cost_usd=100.0, fees_usd=0.10, close_order_id="close-b1", is_reconciled_fill=True
    ) is True
    bandit_after_1 = ctrl._get_lints_bandit()
    assert bandit_after_1._state["BULL_EXPANSION"]["n_obs"] == 1
    b_after_1 = bandit_after_1._state["BULL_EXPANSION"]["b"].copy()
    A_after_1 = bandit_after_1._state["BULL_EXPANSION"]["A"].copy()

    # Exact replay -> strict idempotent no-op!
    assert ctrl._record_bandit_closed_trade(
        cid, realized_pnl_usd=10.0, entry_cost_usd=100.0, fees_usd=0.10, close_order_id="close-b1", is_reconciled_fill=True
    ) is False
    assert ctrl._get_lints_bandit()._state["BULL_EXPANSION"]["n_obs"] == 1
    assert ctrl._get_lints_bandit()._state["BULL_EXPANSION"]["b"].tolist() == pytest.approx(b_after_1.tolist())

    # Fee correction on same close_order_id ($0.10 -> $1.10) -> adjusts b delta WITHOUT changing n_obs or A!
    import numpy as np
    assert ctrl._record_bandit_closed_trade(
        cid, realized_pnl_usd=10.0, entry_cost_usd=100.0, fees_usd=1.10, close_order_id="close-b1", is_reconciled_fill=True
    ) is True
    bandit_after_fee = ctrl._get_lints_bandit()
    assert bandit_after_fee._state["BULL_EXPANSION"]["n_obs"] == 1
    assert np.allclose(bandit_after_fee._state["BULL_EXPANSION"]["A"], A_after_1)
    assert bandit_after_fee._state["BULL_EXPANSION"]["b"].tolist() != pytest.approx(b_after_1.tolist())

    # Position #2 on the SAME contract_id -> cleanly updates n_obs to 2!
    ctrl._register_bandit_open_context(
        cid,
        {"regime": "BULL_EXPANSION", "context": ctx_vec, "symbol": "AAPL", "entry_premium": 1.20, "quantity": 1, "order_id": "open-b2"},
    )
    assert ctrl._record_bandit_closed_trade(
        cid, realized_pnl_usd=15.0, entry_cost_usd=120.0, fees_usd=0.10, close_order_id="close-b2", is_reconciled_fill=True
    ) is True
    assert ctrl._get_lints_bandit()._state["BULL_EXPANSION"]["n_obs"] == 2


# ---------------------------------------------------------------------------
# 15. L07 — Qty Clamp Rescales EV + Rechecks Hurdle + Unfloored EV + :sdN Stage Lookup
# ---------------------------------------------------------------------------
def test_l07_sd_stage_lookup_and_qty_clamp_rescales_ev_and_hurdle(tmp_path):
    ctrl = _make_controller(tmp_path)
    _register_prod_options_policy(ctrl)

    # (A) Stage-1 intent submitted under :sd1 (with parent_intent_ref) MUST be found by _find_stage_intent!
    base_s1 = "wave-uuid-1:maker_s1"
    sd_ref = f"{base_s1}:sd1"
    sd_intent = OrderIntent(
        sd_ref, "TEST_ACCT_001", "option", "PFE", "buy", 1, 1.00, "open", "options_momentum_breakout", "options_breakout_v1",
        quote={"parent_intent_ref": base_s1, "stage": "maker_stage1", "size_down_step": 1},
        legs=({"option_id": "cid-sd", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
    )
    ctrl.ledger.reserve(sd_intent, RiskDecision(True, "ok", 100.0, 100.0))
    ctrl.ledger.update_intent(sd_ref, "cancelled", "brk-sd1")
    found = ctrl._find_stage_intent(base_s1)
    assert found is not None
    assert found["ref_id"] == sd_ref
    assert found["state"] == "cancelled"

    # (B) 3->2->1 contract size-down rescales EV linearly, attaches structured stage metadata + provenance,
    # and declines before submitting qty=1 when 1-contract EV ($1.50) falls below sniper hurdle ($3.00)!
    ctrl2 = _make_controller(
        tmp_path / "c2",
        {
            "equity_entries_enabled": False,
            "options_trading_enabled": True,
            "options_centric_mode": True,
            "sniper_options_calibration": True,
            "sniper_min_calibrated_ev_usd": 3.00,
            "sniper_min_calibrated_ev_outlay_frac": 0.01,
            "option_risk_base_fraction": 0.12,
            "option_risk_max_fraction": 0.12,
            "sniper_confluence_gate_enabled": False,
            "rmt_stress_cvar_enabled": False,
            "behavioral_tilt_governor_enabled": False,
        },
    )
    _register_prod_options_policy(ctrl2)
    DiscoveryStore(ctrl2.root / "database" / "discovery.db").set(
        "news_health", {"status": "healthy", "observed_at": utcnow()}
    )
    now_utc = datetime.now(timezone.utc)
    cid = "opt-l07-clamp"
    exp_d = (now_utc.date() + timedelta(days=14)).isoformat()
    ctrl2.ledger.set(
        "option_discovery",
        {
            "candidates": [
                {
                    "contract_id": cid, "symbol": "PFE", "type": "call", "strike": 28.0, "expiration_date": exp_d,
                    "ask": 1.02, "bid": 1.00, "maker_entry_price": 1.00, "spread_fraction": 0.02,
                    "multiplier": 100.0, "dte_days": 14, "spot": 28.0, "iv": 0.40,
                    "greeks": {"delta": 0.50, "gamma": 0.05, "theta": -0.02, "iv": 0.40},
                    "gpu_mc_price": 1.15, "gpu_ref_spot": 28.0, "gpu_priced_at": now_utc.isoformat(),
                    "gpu_mc_pop": 0.60, "gpu_pathwise_ev": 2.0, "gpu_snell_ev": 4.0,
                    "calibrated_position_ev_usd": 4.0, "historical_replay_mean_pnl": 4.0,
                    "historical_replay_profit_fraction": 0.60, "execution_eligible": True, "sniper_qualified": True,
                }
            ]
        },
    )
    ctrl2.broker.call = MagicMock(
        return_value={"results": [{"quote": {"instrument_id": cid, "bid_price": "1.00", "ask_price": "1.02", "updated_at": now_utc.isoformat(), "delta": "0.50", "gamma": "0.05", "theta": "-0.02", "implied_volatility": "0.40"}}]}
    )
    submitted_intents = []

    def _size_block_submit(intent, account, refresh_quote=None):
        submitted_intents.append(intent)
        return {"state": "blocked", "reason": "Exceeds cluster budget ceiling"}

    ctrl2.executor.submit = _size_block_submit
    account = {
        "complete": True, "exposure_complete": True, "observed_at": now_utc.isoformat(),
        "equity": 3000.0, "buying_power": 2500.0, "cash": 2500.0, "options_value": 0.0, "options_maximum_loss": 0.0,
        "positions": {}, "option_positions": {}, "orders": [],
        "quotes": {"PFE": {"symbol": "PFE", "bid": 27.99, "ask": 28.01, "observed_at": now_utc.isoformat()}},
        "planned_risk": 0.0, "option_level": "option_level_2", "options_centric_mode": True,
    }
    # Per-contract EV = $1.50 -> qty=3 ($4.50) & qty=2 ($3.00) pass hurdle, qty=1 ($1.50 < $3.00) DECLINED before submit!
    with patch("trading_control.service.market_session", return_value=_rth_session(now_utc)), \
         patch("trading_control.portfolio_greeks.calculate_cvar_kelly_sizing", return_value=3), \
         patch("trading_control.option_sim_tracker.predict_calibrated_option_ev", side_effect=lambda *a, **kw: 1.50 * int(kw.get("quantity", 1))):
        props = ctrl2.screen_entries(account)

    assert len(submitted_intents) == 2  # Attempted qty=3 and qty=2, DECLINED qty=1 before submit!
    assert submitted_intents[0].quantity == 3
    assert submitted_intents[0].expected_net_profit == pytest.approx(4.50)
    assert submitted_intents[0].quote["policy_hash"]
    assert submitted_intents[0].quote["config_hash"] == ctrl2.config_hash
    assert submitted_intents[0].quote["stage"] == "maker_stage1"
    assert submitted_intents[0].quote["size_down_step"] == 0
    assert submitted_intents[1].quantity == 2
    assert submitted_intents[1].expected_net_profit == pytest.approx(3.00)
    assert submitted_intents[1].quote["size_down_step"] == 1
    assert submitted_intents[1].quote["parent_intent_ref"] == submitted_intents[0].ref_id
    assert any(s["reason"] == "sniper_ev_hurdle_after_clamp" for s in ctrl2._last_option_skips)
    assert props[0]["result"]["state"] == "blocked"
    assert props[0]["result"]["reason"] == "sniper_ev_hurdle_after_clamp"


# ---------------------------------------------------------------------------
# 16. L08 — Post-Review Quote Refresh Blocks Moved Ask & RTH Fractional Equity Close Policy
# ---------------------------------------------------------------------------
def test_l08_post_review_quote_refresh_blocks_moved_ask_and_rth_fractional_close_policy(tmp_path):
    ctrl = _make_controller(tmp_path)
    _register_prod_options_policy(ctrl)
    now_iso = utcnow()
    cid = "opt-l08-move"

    # (A) Ask jumps after review_option_order -> _make_quote_refresher detects move and blocks BEFORE place_option_order!
    calls = []

    class MovingAskBroker:
        def call(self, name, args):
            calls.append(name)
            if name == "review_option_order":
                return {"order_checks": {}}
            if name == "get_option_quotes":
                # Ask jumped from $1.00 to $1.15 (above fair_ceiling $1.05!)
                return {"results": [{"quote": {"instrument_id": cid, "bid_price": "1.12", "ask_price": "1.15", "updated_at": utcnow()}}]}
            if name == "place_option_order":
                return {"order": {"id": "should-never-place", "state": "confirmed"}}
            return {}

    ctrl.broker = MovingAskBroker()
    ctrl.executor = ExecutionService(ctrl.config, ctrl.ledger, ctrl.broker)
    opt_intent = OrderIntent(
        "ref-l08-opt", "TEST_ACCT_001", "option", "PFE", "buy", 1, 1.00, "open", "options_momentum_breakout", "options_breakout_v1",
        planned_loss=100.0, maximum_loss=100.0, expected_net_profit=12.0,
        quote={"symbol": "PFE", "bid": 0.99, "ask": 1.00, "observed_at": now_iso, "received_at": now_iso, "instrument_id": cid, "source": "robinhood", "synthetic": False, "dte": 14},
        legs=({"option_id": cid, "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
        direction="debit",
    )
    acct = {
        "complete": True, "exposure_complete": True, "observed_at": now_iso,
        "equity": 3500.0, "buying_power": 2500.0, "cash": 2500.0, "options_maximum_loss": 0.0,
        "positions": {}, "option_positions": {}, "orders": [], "planned_risk": 0.0, "option_level": "option_level_2",
    }
    res = ctrl._submit_intent(
        opt_intent,
        acct,
        refresh_quote=ctrl._make_quote_refresher(fair_ceiling=1.05, is_maker_buy=True, orig_ask=1.00),
    )
    assert res["state"] == "blocked"
    assert "place_option_order" not in calls

    # (B) RTH fractional equity close explicitly sets allow_fractional_market_residual=True, order_type='market', max_slippage_pct!
    ctrl_eq = _make_controller(tmp_path / "eq")
    captured_intents = []
    ctrl_eq.executor.submit = lambda intent, account, **kw: captured_intents.append(intent) or {"state": "confirmed", "order_id": "eq-frac-1"}
    now_utc = datetime.now(timezone.utc)
    eq_q = {"symbol": "AAPL", "bid": 180.00, "ask": 180.10, "observed_at": now_utc.isoformat(), "received_at": now_utc.isoformat(), "source": "robinhood", "synthetic": False}
    ctrl_eq.ledger.set(
        "protection",
        {"AAPL": {"position_id": "pos-1", "stop": 190.00, "target": 220.00, "high": 200.00, "trail_fraction": 0.05, "entry_price": 200.00}},
    )
    acct_eq = {
        "positions": {"AAPL": {"quantity": 0.5, "sellable": 0.5, "average_cost": 200.00, "market_value": 90.0}},
        "orders": [],
        "quotes": {"AAPL": eq_q},
    }
    with patch.object(ctrl_eq, "quotes", return_value={"AAPL": eq_q}):
        props_eq = ctrl_eq.monitor_protection(acct_eq, quotes={"AAPL": eq_q}, session=_rth_session(now_utc))
    assert len(props_eq) == 1
    assert len(captured_intents) == 1
    assert captured_intents[0].order_type == "market"
    assert captured_intents[0].allow_fractional_market_residual is True
    assert captured_intents[0].max_slippage_pct is not None and captured_intents[0].max_slippage_pct > 0


# ---------------------------------------------------------------------------
# 17. PFE Runner Extension Floor — Preserved Above AND Below +25% Peak + Audit Fields
# ---------------------------------------------------------------------------
def test_pfe_runner_extension_preserves_armed_floor_above_and_below_25pct_with_audit_fields(tmp_path):
    ctrl = _make_controller(tmp_path)
    now_utc = datetime.now(timezone.utc)
    sess = _rth_session(now_utc)
    cid_low = "opt-pfe-below25"
    cid_high = "opt-pfe-above25"

    # Seed DB prior_stop_floor = 1.15 for cid_high
    with closing(sqlite3.connect(str(ctrl._memory_db_path()))) as conn, conn:
        conn.execute(
            "INSERT INTO options_positions (instrument_id, symbol, option_type, strike, expiration_date, side, quantity, average_open_price, current_mark, high_watermark, stop_loss, take_profit, created_at, updated_at) "
            "VALUES (?, 'PFE', 'call', 29.0, ?, 'buy', 1, 1.00, 1.25, 1.30, 1.15, 1.50, ?, ?)",
            (cid_high, (now_utc.date() + timedelta(days=20)).isoformat(), now_utc.isoformat(), now_utc.isoformat()),
        )

    # (A) Below +25% peak: entry $1.00, peak $1.20 (+20%), sim_runner_extension active, bid $1.04 <= armed floor (~$1.05) -> MUST EXIT!
    ctrl.ledger.set("option_peaks", {cid_low: 1.20, cid_high: 1.30})
    acct = {
        "equity": 3200.0, "cash": 2000.0, "buying_power": 2000.0, "option_level": "option_level_2",
        "option_positions": {
            cid_low: {"symbol": "PFE", "side": "long", "option_type": "call", "strike_price": 29.0, "average_premium": 1.00, "quantity": 1, "expiration_date": (now_utc.date() + timedelta(days=20)).isoformat(), "created_at": (now_utc - timedelta(days=2)).isoformat()},
            cid_high: {"symbol": "PFE", "side": "long", "option_type": "call", "strike_price": 29.0, "average_premium": 1.00, "quantity": 1, "expiration_date": (now_utc.date() + timedelta(days=20)).isoformat(), "created_at": (now_utc - timedelta(days=2)).isoformat()},
        },
        "orders": [],
        "quotes": {"PFE": {"bid": 29.0, "ask": 29.02, "observed_at": now_utc.isoformat()}},
    }

    def _fake_q(tool, args):
        c = args["instrument_ids"][0]
        if c == cid_low:
            return {"results": [{"quote": {"instrument_id": cid_low, "bid_price": "1.04", "ask_price": "1.08", "updated_at": now_utc.isoformat(), "delta": "0.50"}}]}
        return {"results": [{"quote": {"instrument_id": cid_high, "bid_price": "1.20", "ask_price": "1.24", "updated_at": now_utc.isoformat(), "delta": "0.55"}}]}

    ctrl.broker.call = MagicMock(side_effect=_fake_q)
    ctrl.executor.submit = MagicMock(return_value={"state": "submitted", "order_id": "ord-pfe-exit"})

    runner_eval = {"recommended_action": "sim_runner_extension", "continuation_edge_usd": 20.0, "live_pop": 0.65, "runner_target_mult": 1.20}
    with patch("trading_control.option_sim_tracker.evaluate_held_option_sim_vs_reality", return_value=runner_eval):
        props = ctrl.monitor_options(acct, sess)

    # cid_low MUST trigger exit at $1.04 because armed floor (~$1.05) was preserved despite runner extension!
    low_props = [p for p in props if p["contract"] == cid_low]
    assert len(low_props) == 1
    assert low_props[0]["effective_stop_floor"] >= 1.05
    assert low_props[0]["runner_extension_applied"] is True
    for k in ("prior_stop_floor", "proposed_stop_floor", "effective_stop_floor", "bid", "spread", "runner_extension_applied", "profit_stop_armed"):
        assert k in low_props[0]

    # cid_high (above +25% peak with prior DB floor 1.15) MUST NOT loosen below 1.15!
    mon = (ctrl.ledger.get("held_option_sim_monitor") or {}).get("contracts") or {}
    assert mon[cid_high]["effective_stop_floor"] >= 1.15
    assert mon[cid_high]["prior_stop_floor"] == pytest.approx(1.15)


# ---------------------------------------------------------------------------
# 18. R6 / R10 / X04 — Q-Lab Freshness, Synthetic Rejection, QTPO No Fallback, Experimental Flag
# ---------------------------------------------------------------------------
def test_r6_r10_x04_qlab_freshness_synthetic_rejection_qtpo_no_fallback_and_exp_flag(tmp_path):
    ctrl = _make_controller(tmp_path)
    mem_db = ctrl._memory_db_path()
    now_iso = utcnow()
    stale_iso = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()

    with closing(sqlite3.connect(str(mem_db))) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE qlab_advanced_physics (
                symbol TEXT, rough_hurst_h REAL, rbergomi_vol_burst_prob REAL, quantum_tunnel_prob REAL,
                ising_susceptibility REAL, ising_regime TEXT, hawkes_intensity REAL, optimal_stopping_bound REAL,
                updated_at TEXT, observed_as_of TEXT, is_synthetic INTEGER
            );
            CREATE TABLE qlab_deep_surrogates (
                symbol TEXT, fokker_planck_PINN_drift REAL, stationary_mode_price REAL, mfg_crowding_cost REAL,
                schrodinger_entropic_kl REAL, neural_sde_0dte_call_px REAL, neural_sde_5d_call_px REAL,
                updated_at TEXT, observed_as_of TEXT, is_synthetic INTEGER
            );
            CREATE TABLE qlab_portfolio_optimization (
                id INTEGER PRIMARY KEY AUTOINCREMENT, top_holding TEXT, top_weight REAL,
                timestamp TEXT, observed_as_of TEXT, is_synthetic INTEGER
            );
            CREATE TABLE qlab_signals (
                symbol TEXT, hurst_exponent REAL, neural_sde_regime TEXT, copula_tail_beta REAL,
                compound_evidence_score REAL, updated_at TEXT, observed_as_of TEXT, is_synthetic INTEGER
            );
            """
        )
        conn.execute("INSERT INTO qlab_advanced_physics VALUES ('FRESH', 0.25, 0.30, 0.20, 2.0, 'ORDERED', 0.5, 100.0, ?, ?, 0)", (now_iso, now_iso))
        conn.execute("INSERT INTO qlab_advanced_physics VALUES ('STALE', 0.25, 0.30, 0.20, 2.0, 'ORDERED', 0.5, 100.0, ?, ?, 0)", (stale_iso, stale_iso))
        conn.execute("INSERT INTO qlab_advanced_physics VALUES ('SYNTH', 0.25, 0.30, 0.20, 2.0, 'ORDERED', 0.5, 100.0, ?, ?, 1)", (now_iso, now_iso))
        conn.execute("INSERT INTO qlab_advanced_physics VALUES ('NULLTS', 0.25, 0.30, 0.20, 2.0, 'ORDERED', 0.5, 100.0, NULL, NULL, 0)")
        conn.execute("INSERT INTO qlab_portfolio_optimization (top_holding, top_weight, timestamp, observed_as_of, is_synthetic) VALUES ('OLDQTPO', 0.25, ?, ?, 0)", (stale_iso, stale_iso))
        conn.execute("INSERT INTO qlab_signals VALUES ('SYNTHSIG', 0.25, 'SUPER_DIFFUSIVE_BULL', 0.1, 80.0, ?, ?, 1)", (now_iso, now_iso))

    phys = ctrl._load_physics_and_surrogates()
    assert "FRESH" in phys
    assert "STALE" not in phys
    assert "SYNTH" not in phys
    assert "NULLTS" not in phys
    assert "SYNTHSIG" not in phys

    qtpo_w, ev_s, _ = ctrl._load_qtpo_and_prior_outcomes()
    assert "OLDQTPO" not in qtpo_w  # No unbounded fallback to stale QTPO!
    assert "SYNTHSIG" not in ev_s

    # X04: experimental_signals_live_enabled=False gates Q-Lab experimental overlays vs True enables them!
    p_gated = ctrl.compute_bayesian_kelly_posterior(
        "FRESH", 0.52, [0.01, 0.02, 0.02],
        qtpo_weights={"FRESH": 10.0},
        evidence_scores={"FRESH": 80.0},
        physics_map={"FRESH": {"fokker_planck_pinn_drift": 0.05, "quantum_tunnel_prob": 0.20, "prob_burst_1hr": 0.40}},
        experimental_signals_live_enabled=False,
    )
    p_enabled = ctrl.compute_bayesian_kelly_posterior(
        "FRESH", 0.52, [0.01, 0.02, 0.02],
        qtpo_weights={"FRESH": 10.0},
        evidence_scores={"FRESH": 80.0},
        physics_map={"FRESH": {"fokker_planck_pinn_drift": 0.05, "quantum_tunnel_prob": 0.20, "prob_burst_1hr": 0.40}},
        experimental_signals_live_enabled=True,
    )
    assert p_enabled > p_gated + 0.05


# ---------------------------------------------------------------------------
# 19. R8 (prior_fallback skipped) & R9 (monotonic CVaR outlay fraction around 1.50)
# ---------------------------------------------------------------------------
def test_r8_conformal_skipped_on_prior_fallback_and_r9_monotonic_cvar_fraction(tmp_path):
    # R9: Strictly monotonic across $1.49, $1.50, $1.51 on $100 outlay (NO > 1.5 discontinuity!)
    _, f149, _ = resolve_cvar_outlay_fraction({"gpu_stopped_cvar99": -1.49}, 100.0)
    _, f150, _ = resolve_cvar_outlay_fraction({"gpu_stopped_cvar99": -1.50}, 100.0)
    _, f151, _ = resolve_cvar_outlay_fraction({"gpu_stopped_cvar99": -1.51}, 100.0)
    assert f149 == pytest.approx(0.0149, abs=1e-6)
    assert f150 == pytest.approx(0.0150, abs=1e-6)
    assert f151 == pytest.approx(0.0151, abs=1e-6)
    assert f149 < f150 < f151

    # R8: 82 closed / 0 fit rows (prior_fallback=True) MUST NOT overwrite a richer fitted calibration!
    ctrl = _make_controller(tmp_path)
    rich_cal = {"sample_count": 20, "fit_sample_count": 20, "prior_fallback": False, "abtp_tightness_factor": 0.88}
    prior_fb_cal = {"sample_count": 82, "total_closed_count": 82, "fit_sample_count": 0, "prior_fallback": True, "empirical_ready": False}
    with patch("trading_control.option_sim_tracker.refresh_and_persist_sim_calibration", return_value=prior_fb_cal):
        kept = ctrl._refresh_option_sim_calibration_safe(ctrl._memory_db_path(), existing_cal=rich_cal)
    assert kept["fit_sample_count"] == 20
    assert kept["prior_fallback"] is False


# ---------------------------------------------------------------------------
# 20. D2 (Playbook No Self-Anchoring) + D4 (Stale HMM Prior) + R11 (Signed Source Outcomes)
# ---------------------------------------------------------------------------
def test_d2_playbook_refuses_self_anchored_and_d4_stale_hmm_and_r11_signed_source_outcomes(tmp_path):
    ctrl = _make_controller(
        tmp_path,
        {
            "equity_entries_enabled": False,
            "options_trading_enabled": True,
            "options_centric_mode": True,
            "sniper_options_calibration": True,
            "downtime_gap_playbook_enabled": True,
            "rmt_stress_cvar_enabled": False,
            "behavioral_tilt_governor_enabled": False,
        },
    )
    _register_prod_options_policy(ctrl)
    now_utc = datetime.now(timezone.utc)
    sess = _rth_session(now_utc, mins_since_open=3.0)
    cid = "opt-d2-pb"
    pb_gen = (now_utc - timedelta(hours=10)).isoformat()

    # D2: Playbook contract with NO live underlying quote -> MUST refuse self-anchored hydration and submit nothing!
    ctrl.ledger.set(
        "opening_gap_playbook",
        {
            "generated_at": pb_gen,
            "target_session_date": sess["session"],
            "contracts": {
                cid: {
                    "symbol": "PFE", "type": "call", "strike": 28.0,
                    "expiration": (now_utc.date() + timedelta(days=14)).isoformat(),
                    "target_session_date": sess["session"],
                    "anchor_spot": 28.0, "anchor_iv": 0.35, "anchor_delta": 0.50,
                    "expected_open_pop": 0.65, "expected_open_pathwise_ev": 12.0, "expected_open_snell_ev": 15.0,
                    "nodes": [{"gap": 0.0, "bid": 1.00, "ask": 1.02, "entry_price": 1.01, "iv": 0.35, "gpu_mc_price": 1.15, "gpu_mc_pop": 0.65, "gpu_pathwise_ev": 12.0, "gpu_snell_ev": 15.0, "gpu_stopped_cvar99": -40.0}],
                }
            },
        },
    )
    ctrl.ledger.set("option_discovery", {"candidates": []})
    submit_spy = MagicMock()
    ctrl.executor.submit = submit_spy
    acct_no_live_q = {
        "complete": True, "exposure_complete": True, "observed_at": now_utc.isoformat(),
        "equity": 3200.0, "buying_power": 2000.0, "cash": 2000.0, "options_value": 0.0, "options_maximum_loss": 0.0,
        "positions": {}, "option_positions": {}, "orders": [], "quotes": {},  # Missing live spot & IV!
        "planned_risk": 0.0, "option_level": "option_level_2", "options_centric_mode": True,
    }
    with patch("trading_control.service.market_session", return_value=sess):
        props = ctrl.screen_entries(acct_no_live_q)
    assert props == []
    submit_spy.assert_not_called()

    # D4: Stale HMM last_input_session withholds 20% macro prior!
    ctrl.ledger.set(
        "hmm_regime_forecast",
        {
            "updated_at": now_utc.isoformat(),
            "last_input_session": "2026-10-01",  # Way behind current session!
            "converged": True,
            "non_degenerate": True,
            "next_session_probs": {"BULL_EXPANSION": 0.90, "NEUTRAL_ROTATION": 0.05, "BEAR_DEFENSIVE": 0.05},
        },
    )
    reg_out = ctrl.compute_market_regime(account={"observed_at": now_utc.isoformat()}, features={}, physics_map={})
    assert reg_out["hmm_prior_applied"] is False
    assert reg_out["hmm_freshness_reason"] != "ok"

    # R11: discovery.db:source_outcomes signed_return rewards accurate bearish sources!
    disc_db = ctrl.root / "database" / "discovery.db"
    with closing(sqlite3.connect(str(disc_db))) as dconn, dconn:
        dconn.executescript(
            """
            CREATE TABLE catalysts (
                symbol TEXT, direction REAL, score REAL, kind TEXT, observed_at TEXT, expires_at TEXT, payload TEXT
            );
            CREATE TABLE source_outcomes (
                source_domain TEXT,
                signed_return REAL,
                is_directional_hit INTEGER,
                direction_label TEXT,
                benchmark_return REAL,
                benchmark_available INTEGER,
                outcome_vintage TEXT
            );
            """
        )
        # Accurate bearish source: negative calls followed by down moves -> positive signed_return (+0.08)
        for _ in range(4):
            dconn.execute(
                "INSERT INTO source_outcomes VALUES ('bearwise.com', 0.08, 1, 'BEARISH', 0.0, 1, 'signed_benchmark_v2')"
            )
        # Inaccurate bearish source: negative calls followed by up moves -> negative signed_return (-0.08)
        for _ in range(4):
            dconn.execute(
                "INSERT INTO source_outcomes VALUES ('badbear.com', -0.08, 0, 'BEARISH', 0.0, 1, 'signed_benchmark_v2')"
            )
        dconn.execute(
            "INSERT INTO catalysts VALUES ('GOODBEAR', -1.0, 0.80, 'news_article', ?, '', ?)",
            (now_iso_c := utcnow(), json.dumps({"source_domain": "bearwise.com", "title": "Guidance cut"})),
        )
        dconn.execute(
            "INSERT INTO catalysts VALUES ('BADBEAR', -1.0, 0.80, 'news_article', ?, '', ?)",
            (now_iso_c, json.dumps({"source_domain": "badbear.com", "title": "Guidance cut"})),
        )
    ctrl._trust_map_epoch = None
    ctrl._cat_score_epoch = None
    s_good, _ = ctrl.catalyst_score("GOODBEAR")
    s_bad, _ = ctrl.catalyst_score("BADBEAR")
    # Bearwise (higher directional trust) produces a stronger negative bearish score than badbear!
    assert abs(s_good) > abs(s_bad)
    assert s_good < s_bad < 0.0
