"""Comprehensive unit & counterexample tests for Core Control QC Review findings:
C01, C02, C03, C05, C07, C08, C09, C10, C11, L04, L05, L08, and Calendar early closes.

All tests use isolated tmp_path / TemporaryDirectory SQLite stores and NEVER touch production database/*.db.
"""
from dataclasses import replace
from datetime import date, datetime, time as dt_time, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import time

import pytest

from trading_control.accounting import (
    apply_risk_marks_atomic,
    clear_halt_reason,
    get_halt_reasons,
    record_external_flow,
    risk_marks,
    set_halt_reason,
    set_operator_halt,
    summarize_halt_reasons,
)
from trading_control.broker import Broker, BrokerError
from trading_control.broker_budget import BrokerRateLimitTimeout, wait_for_slot
from trading_control.calendar import option_expiration_close_utc, session_close_et
from trading_control.cli import authorize_policy, main as cli_main
from trading_control.discovery_store import DiscoveryStore
from trading_control.execution import ExecutionService
from trading_control.ledger import Ledger
from trading_control.option_strategies import NakedCallViolationError
from trading_control.pdt_and_settlement import PDTGovernor
from trading_control.portfolio_greeks import PortfolioGreekEngine
from trading_control.risk import (
    RiskManager,
    apply_authorized_halt_resume,
    check_discovery_veto,
    set_systemic_veto,
)
from trading_control.shadow import ShadowBook
from trading_control.types import (
    OrderIntent,
    PENDING_CANCEL_STATES,
    RiskDecision,
    TERMINAL,
    compute_config_hash,
    compute_policy_manifest,
)


def _seed_discovery_db(db_dir: Path, now=None) -> Path:
    now = now or datetime.now(timezone.utc)
    ds = DiscoveryStore(db_dir / "discovery.db")
    ds.set("news_health", {"status": "healthy", "observed_at": now.isoformat()})
    return db_dir / "discovery.db"


def _base_cfg(**overrides):
    cfg = {
        "account_number": "YOUR_RH_ACCOUNT_ID",
        "mode": "live",
        "quote_max_age_seconds": 10,
        "option_quote_max_age_seconds": 300,
        "account_max_age_seconds": 60,
        "daily_loss_fraction": 0.03,
        "weekly_loss_fraction": 0.06,
        "drawdown_fraction": 0.15,
        "cash_reserve_fraction": 0.05,
        "pilot_risk_fraction": 0.005,
        "production_risk_fraction": 0.01,
        "absolute_risk_fraction": 0.02,
        "option_risk_fraction": 0.08,
        "aggregate_risk_fraction": 0.12,
        "issuer_fraction": 0.20,
        "theme_fraction": 0.40,
        "options_loss_fraction": 0.15,
        "options_continuation_padding_usd": 1000.0,
        "options_continuation_padding_fraction": 0.30,
        "cash_floor_usd": 1000.0,
        "cash_floor_nav_fraction": 0.30,
        "active_options_pool_nav_fraction": 0.70,
        "max_cluster_fraction": 0.28,
        "tenor_min_dte": 7,
        "tenor_max_dte": 35,
        "tenor_prohibited_dte": 4,
        "max_positions": 10,
        "intraday_margin_min_equity_usd": 2000.0,
    }
    cfg.update(overrides)
    return cfg


def _fresh_quote(symbol="AAPL", bid=10.0, ask=10.02, now=None, **extra):
    now = now or datetime.now(timezone.utc)
    q = {
        "symbol": symbol,
        "bid": bid,
        "ask": ask,
        "observed_at": now.isoformat(),
        "received_at": now.isoformat(),
        "source": "robinhood",
        "synthetic": False,
    }
    q.update(extra)
    return q


def _fresh_account(now=None, **overrides):
    now = now or datetime.now(timezone.utc)
    acct = {
        "account_number": "YOUR_RH_ACCOUNT_ID",
        "complete": True,
        "exposure_complete": True,
        "observed_at": now.isoformat(),
        "equity": 5000.0,
        "cash": 4000.0,
        "buying_power": 4000.0,
        "planned_risk": 0.0,
        "positions": {},
        "option_positions": {},
        "orders": [],
        "option_level": "option_level_3",
        "limited_margin": True,
        "account_type": "limited_margin",
    }
    acct.update(overrides)
    return acct


# ==============================================================================
# C01: Independent Latched Halt Reasons & Persistent HWM
# ==============================================================================

def test_c01_manual_halt_survives_drop_and_rebound_and_independent_releases(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    cfg = _base_cfg()
    now = datetime(2026, 11, 9, 15, 0, tzinfo=timezone.utc)  # Mon 10:00 ET
    _seed_discovery_db(tmp_path, now=now)

    # Establish $1,000 baseline, then operator halts
    risk_marks(ledger, cfg, 1000.0, now.isoformat())
    set_operator_halt(ledger, "manual operator pause", latched_at=(now + timedelta(minutes=1)).isoformat())

    # Drop to $920 (-8%) -> trips daily & weekly loss, must NOT overwrite operator halt
    risk_marks(ledger, cfg, 920.0, (now + timedelta(minutes=5)).isoformat())
    hr_drop = get_halt_reasons(ledger)
    assert "operator" in hr_drop
    assert "risk_daily" in hr_drop
    assert "risk_weekly" in hr_drop
    halt_drop = ledger.get("halt")
    assert halt_drop is not None
    assert halt_drop["reason"] == "manual operator pause"

    # Rebound back to $1,000 in same session -> operator halt MUST remain active!
    risk_marks(ledger, cfg, 1000.0, (now + timedelta(minutes=10)).isoformat())
    hr_reb = get_halt_reasons(ledger)
    assert "operator" in hr_reb
    assert ledger.get("halt") is not None
    assert ledger.get("halt")["reason"] == "manual operator pause"

    # Risk authority CANNOT clear operator halt
    with pytest.raises(PermissionError):
        clear_halt_reason(ledger, "operator", authority="risk_daily")

    # Wrong risk authority CANNOT clear weekly halt
    with pytest.raises(PermissionError):
        clear_halt_reason(ledger, "risk_weekly", authority="risk_daily")

    # Independent release order 1: release risk_daily & risk_weekly first -> operator still blocks!
    clear_halt_reason(ledger, "risk_daily", authority="risk_daily")
    clear_halt_reason(ledger, "risk_weekly", authority="risk_weekly")
    assert "operator" in get_halt_reasons(ledger)
    assert ledger.get("halt") is not None
    assert ledger.get("halt")["reason"] == "manual operator pause"

    # RiskManager still blocks new entry while operator halt active
    authorize_policy(ledger, cfg, version="m1", asset="equity", strategy_id="momentum", status="production", reference="test_c01")
    rm = RiskManager(cfg, ledger)
    intent = OrderIntent(
        "c01-open-1", cfg["account_number"], "equity", "F", "buy", 5, 10.0, "open",
        "momentum", "m1", planned_loss=5.0, expected_net_profit=2.0, stop_price=9.0,
        generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=20)).isoformat(),
        quote=_fresh_quote("F", 9.99, 10.0, now=now),
    )
    assert not rm.evaluate(intent, _fresh_account(now=now), now=now).allowed

    # Release operator -> halt finally clears to None
    res_clear = clear_halt_reason(ledger, "operator", authority="operator")
    assert res_clear["cleared"] is True
    assert res_clear["halt"] is None
    assert ledger.get("halt") is None
    assert rm.evaluate(intent, _fresh_account(now=now), now=now).allowed

    # Independent release order 2: latch both operator + risk_daily, clear operator first -> risk_daily still blocks!
    set_operator_halt(ledger, "second pause")
    set_halt_reason(ledger, "risk_daily", "day_pnl limit exceeded", authority="risk_daily")
    clear_halt_reason(ledger, "operator", authority="operator")
    assert "risk_daily" in get_halt_reasons(ledger)
    assert ledger.get("halt") is not None
    assert "reason" not in ledger.get("halt")
    assert not rm.evaluate(intent, _fresh_account(now=now), now=now).allowed
    clear_halt_reason(ledger, "risk_daily", authority="risk_daily")
    assert ledger.get("halt") is None


def test_c01_mon_to_tue_drawdown_and_weekly_loss_persist_across_rollover(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    cfg = _base_cfg()

    # Monday $1,000 -> $800 (-20%): daily, weekly, and drawdown all trip!
    risk_marks(ledger, cfg, 1000.0, "2026-11-09T15:00:00+00:00")
    m_mon = risk_marks(ledger, cfg, 800.0, "2026-11-09T16:00:00+00:00")
    assert m_mon["day_pnl"] == pytest.approx(-200.0)
    assert m_mon["week_pnl"] == pytest.approx(-200.0)
    assert m_mon["drawdown"] == pytest.approx(200.0)
    hr_mon = get_halt_reasons(ledger)
    assert {"risk_daily", "risk_weekly", "risk_drawdown"}.issubset(hr_mon.keys())

    # Tuesday flat at $800: day_start resets to $800, but week_start ($1,000) & peak ($1,000) MUST NOT reset!
    m_tue = risk_marks(ledger, cfg, 800.0, "2026-11-10T15:00:00+00:00")
    assert m_tue["day_start"] == pytest.approx(800.0)
    assert m_tue["day_pnl"] == pytest.approx(0.0)
    assert m_tue["week_start"] == pytest.approx(1000.0)
    assert m_tue["week_pnl"] == pytest.approx(-200.0)
    assert m_tue["peak"] == pytest.approx(1000.0)
    assert m_tue["historical_hwm"] == pytest.approx(1000.0)
    assert m_tue["drawdown"] == pytest.approx(200.0)
    hr_tue = get_halt_reasons(ledger)
    assert "risk_daily" not in hr_tue
    assert "risk_weekly" in hr_tue
    assert "risk_drawdown" in hr_tue
    assert ledger.get("halt") is not None

    # Next Monday (new ISO week) still flat at $800: week_start resets, but historical peak ($1,000) & drawdown halt persist!
    m_next_wk = risk_marks(ledger, cfg, 800.0, "2026-11-16T15:00:00+00:00")
    assert m_next_wk["week_start"] == pytest.approx(800.0)
    assert m_next_wk["week_pnl"] == pytest.approx(0.0)
    assert m_next_wk["peak"] == pytest.approx(1000.0)
    assert m_next_wk["drawdown"] == pytest.approx(200.0)
    hr_next = get_halt_reasons(ledger)
    assert "risk_weekly" not in hr_next
    assert "risk_drawdown" in hr_next

    # Operator risk restart preserves historical_hwm & peak while clearing risk_drawdown with restart anchor
    clear_halt_reason(ledger, "risk_drawdown", authority="operator", reset_anchor_equity=800.0)
    assert ledger.get("halt") is None
    m_after = risk_marks(ledger, cfg, 800.0, "2026-11-16T15:30:00+00:00")
    assert m_after["peak"] == pytest.approx(1000.0)
    assert m_after["historical_hwm"] == pytest.approx(1000.0)
    assert m_after["risk_restart_peak"] == pytest.approx(800.0)
    assert ledger.get("halt") is None


def _close_tmp_file_handlers(root_dir):
    import logging as _logging
    root_str = str(Path(root_dir).resolve()).lower()
    root_logger = _logging.getLogger()
    for h in list(root_logger.handlers):
        fn = getattr(h, "baseFilename", None)
        if fn and str(Path(fn).resolve()).lower().startswith(root_str):
            root_logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass


def test_c01_cli_halt_and_resume_manage_independent_reasons(tmp_path):
    root = tmp_path
    (root / "database").mkdir(parents=True, exist_ok=True)
    out_halt = root / "halt.json"
    try:
        cli_main(["halt", "--root", str(root), "--reference", "cli maintenance", "--output", str(out_halt)])
        data_h = json.loads(out_halt.read_text(encoding="utf-8"))
        assert data_h["halted"] is True
        assert data_h["halt"]["reason"] == "cli maintenance"

        ledger = Ledger(root / "database/control.db")
        set_halt_reason(ledger, "risk_daily", "day_pnl limit exceeded", authority="risk_daily")

        out_res = root / "resume.json"
        cli_main(["resume", "--root", str(root), "--reason-key", "operator", "--authority", "operator", "--output", str(out_res)])
        data_r = json.loads(out_res.read_text(encoding="utf-8"))
        assert data_r["cleared"] is True
        # risk_daily still active!
        assert "risk_daily" in data_r["remaining_reasons"]
        assert ledger.get("halt") is not None
    finally:
        _close_tmp_file_handlers(root)


# ==============================================================================
# C02: Dated, Idempotent External Cash Flows & Midnight Rollover
# ==============================================================================

def test_c02_midnight_deposit_rollover_no_double_count_and_no_fictitious_loss(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    cfg = _base_cfg()

    # Direct external_flow parameter across midnight rollover: $1,000 Mon -> $1,100 Tue with $100 deposit
    risk_marks(ledger, cfg, 1000.0, "2026-11-09T20:00:00+00:00")
    m_tue = risk_marks(ledger, cfg, 1100.0, "2026-11-10T15:00:00+00:00", external_flow=100.0)
    assert m_tue["day_start"] == pytest.approx(1100.0)
    assert m_tue["day_pnl"] == pytest.approx(0.0)
    assert m_tue["week_start"] == pytest.approx(1100.0)
    assert m_tue["week_pnl"] == pytest.approx(0.0)
    assert m_tue["peak"] == pytest.approx(1100.0)
    assert m_tue["drawdown"] == pytest.approx(0.0)
    assert ledger.get("halt") is None

    # Week rollover with $100 withdrawal: $1,100 Fri -> $1,000 Mon with -$100 withdrawal
    risk_marks(ledger, cfg, 1100.0, "2026-11-13T20:00:00+00:00")
    m_mon = risk_marks(ledger, cfg, 1000.0, "2026-11-16T15:00:00+00:00", external_flow=-100.0)
    assert m_mon["day_start"] == pytest.approx(1000.0)
    assert m_mon["day_pnl"] == pytest.approx(0.0)
    assert m_mon["week_start"] == pytest.approx(1000.0)
    assert m_mon["week_pnl"] == pytest.approx(0.0)
    assert m_mon["peak"] == pytest.approx(1000.0)
    assert m_mon["drawdown"] == pytest.approx(0.0)
    assert ledger.get("halt") is None


def test_c02_idempotent_dated_flows_and_atomic_consumption(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    cfg = _base_cfg()

    risk_marks(ledger, cfg, 1000.0, "2026-11-09T15:00:00+00:00")

    # Record dated flow for Tuesday + duplicate flow_id deduplication
    r1 = record_external_flow(ledger, 100.0, flow_id="ach-tue-1", occurred_at="2026-11-10T04:00:00+00:00")
    r2 = record_external_flow(ledger, 100.0, flow_id="ach-tue-1", occurred_at="2026-11-10T04:00:00+00:00")
    assert r1["recorded"] is True and r1["duplicate"] is False
    assert r2["recorded"] is False and r2["duplicate"] is True

    # Monday 16:00 UTC mark MUST NOT consume Tuesday-dated flow prematurely
    m_mon2 = apply_risk_marks_atomic(ledger, cfg, 1000.0, "2026-11-09T16:00:00+00:00")
    assert m_mon2["flows"] == pytest.approx(0.0)
    assert len(ledger.list_external_flows(unconsumed_only=True)) == 1

    # Also test legacy pending_external_flow atomic consumption alongside external_flows
    ledger.set("pending_external_flow", 50.0)

    # Tuesday 15:00 UTC with $1,150 equity (1000 + 100 ach-tue-1 + 50 legacy) -> zero P&L, cursor advanced, legacy zeroed
    m_tue = apply_risk_marks_atomic(ledger, cfg, 1150.0, "2026-11-10T15:00:00+00:00")
    assert m_tue["day_start"] == pytest.approx(1150.0)
    assert m_tue["day_pnl"] == pytest.approx(0.0)
    assert m_tue["week_pnl"] == pytest.approx(0.0)
    assert m_tue["drawdown"] == pytest.approx(0.0)
    assert m_tue["flows"] == pytest.approx(150.0)
    assert ledger.get("halt") is None
    assert ledger.get("pending_external_flow") == pytest.approx(0.0)
    assert ledger.list_external_flows(unconsumed_only=True) == []
    cursor = ledger.get("external_flow_cursor")
    assert cursor["last_flow_id"] == "ach-tue-1"
    assert cursor["consumed_count"] == 1

    # CLI record-flow appends idempotent external_flows row (not racy pending_external_flow)
    root = tmp_path / "cli_root"
    (root / "database").mkdir(parents=True, exist_ok=True)
    try:
        cli_main(["record-flow", "--root", str(root), "--amount", "250.0", "--reference", "ach-cli-1"])
        cli_ledger = Ledger(root / "database/control.db")
        assert cli_ledger.get("pending_external_flow") is None
        assert len(cli_ledger.list_external_flows(unconsumed_only=True)) == 1
        with pytest.raises(ValueError, match="Flow already recorded"):
            cli_main(["record-flow", "--root", str(root), "--amount", "250.0", "--reference", "ach-cli-1"])
    finally:
        _close_tmp_file_handlers(root)


# ==============================================================================
# C03: Authoritative Broker Pagination Coverage & Metadata
# ==============================================================================

def test_c03_broker_pagination_page2_error_null_payload_and_truncation(tmp_path):
    creds = tmp_path / "creds.json"
    creds.write_text(json.dumps({"accessToken": "t", "serverUrl": "https://agent.robinhood.com/mcp/trading"}))
    b = Broker(creds, allow_writes=False)
    try:
        # 1. Page 2 BrokerError must NOT silently return page 1 as success!
        calls = {"n": 0}
        def _fake_page2_err(name, args):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"positions": [{"symbol": "AAPL"}], "next": "cur2"}
            raise BrokerError("HTTP 503 on page 2")
        b.call = _fake_page2_err

        meta_err = b.pages_with_meta("get_equity_positions", {}, "positions")
        assert meta_err["complete"] is False
        assert meta_err["truncated"] is True
        assert meta_err["pages_fetched"] == 1
        assert meta_err["next_cursor"] == "cur2"
        assert "503" in (meta_err["error"] or "")
        assert meta_err["null_payload"] is False
        assert meta_err["source_time"]

        calls["n"] = 0
        with pytest.raises(BrokerError, match="503"):
            b.pages("get_equity_positions", {}, "positions")

        # 2. Null list payload MUST NOT be silently treated as complete empty list!
        b.call = lambda name, args: {"positions": None}
        meta_null = b.pages_with_meta("get_equity_positions", {}, "positions")
        assert meta_null["complete"] is False
        assert meta_null["null_payload"] is True
        assert meta_null["error"] == "Null paginated broker result"
        with pytest.raises(BrokerError, match="Null paginated broker result"):
            b.pages("get_equity_positions", {}, "positions")

        # 3. Reaching max_pages while cursor remains MUST flag truncated=True & raise in pages()!
        b.call = lambda name, args: {"orders": [{"id": "o1"}], "next_cursor": "cur_more"}
        meta_trunc = b.pages_with_meta("get_equity_orders", {}, "orders", max_pages=1)
        assert meta_trunc["complete"] is False
        assert meta_trunc["truncated"] is True
        assert meta_trunc["next_cursor"] == "cur_more"
        assert meta_trunc["pages_fetched"] == 1
        assert len(meta_trunc["rows"]) == 1
        with pytest.raises(BrokerError, match="Truncated paginated broker result"):
            b.pages("get_equity_orders", {}, "orders", max_pages=1)
        assert len(b.pages("get_equity_orders", {}, "orders", max_pages=1, allow_truncated=True)) == 1

        # 4. Single-order fetch by authoritative broker ID
        b.schemas = {
            "get_option_order": {
                "inputSchema": {
                    "properties": {"account_number": {"type": "string"}, "order_id": {"type": "string"}},
                    "required": ["order_id"],
                }
            }
        }
        b.call = lambda name, args: {"order": {"id": args["order_id"], "state": "filled"}}
        fetched = b.get_order_by_id("option", "ord-999", account_number="YOUR_RH_ACCOUNT_ID")
        assert fetched == {"id": "ord-999", "state": "filled"}
        assert b.get_order_by_id("equity", "eq-1") is None
    finally:
        b.close()


# ==============================================================================
# C05: Execution-Level Ledger Merge Before Terminal Shortcut & Monotonic State
# ==============================================================================

def test_c05_delayed_execution_on_terminal_order_and_monotonic_non_regression(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    intent = OrderIntent("ref-c05", "YOUR_RH_ACCOUNT_ID", "option", "SPY", "buy", 1, 2.50, "open", "opt_strat", "v1")
    ledger.reserve(intent, RiskDecision(True, "ok", 250.0, 250.0))

    # Pending cancel states are NON-TERMINAL and preserve reservations
    for st in ("cancel_requested", "pending_cancel", "pending_cancelled"):
        assert st not in TERMINAL
        assert st in PENDING_CANCEL_STATES
        ledger.update_intent("ref-c05", st, "brk-c05")
        row = ledger.intent("ref-c05")
        assert row["cash"] == pytest.approx(250.0)
        assert row["risk"] == pytest.approx(250.0)

    # First snapshot arrives already 'filled' WITHOUT executions yet
    ledger.broker_order("option", {
        "id": "brk-c05", "ref_id": "ref-c05", "chain_symbol": "SPY",
        "state": "filled", "legs": [{"id": "leg1", "option_id": "opt1", "side": "buy", "position_effect": "open", "executions": []}],
    })
    assert ledger.intent("ref-c05")["state"] == "filled"
    assert ledger.intent("ref-c05")["cash"] == 0.0

    # Second snapshot arrives still 'filled' WITH delayed execution ID -> MUST merge & insert broker_fill!
    ledger.broker_order("option", {
        "id": "brk-c05", "ref_id": "ref-c05", "chain_symbol": "SPY",
        "state": "filled",
        "legs": [{
            "id": "leg1", "option_id": "opt1", "side": "buy", "position_effect": "open",
            "executions": [{"id": "exec-delayed-1", "quantity": "1", "price": "2.48"}],
        }],
    })
    with ledger.connect() as c:
        fills = c.execute("SELECT event_id, payload FROM events WHERE kind='broker_fill'").fetchall()
        stored = json.loads(c.execute("SELECT payload FROM broker_orders WHERE broker_id='brk-c05'").fetchone()[0])
    assert len(fills) == 1
    assert fills[0]["event_id"] == "fill:option:exec-delayed-1"
    assert stored["legs"][0]["executions"][0]["id"] == "exec-delayed-1"

    # Delayed fee update on same execution ID -> broker_fill stays deduplicated (1), broker_fill_update recorded, payload enriched
    ledger.broker_order("option", {
        "id": "brk-c05", "ref_id": "ref-c05", "chain_symbol": "SPY",
        "state": "filled",
        "legs": [{
            "id": "leg1", "option_id": "opt1", "side": "buy", "position_effect": "open",
            "executions": [{"id": "exec-delayed-1", "quantity": "1", "price": "2.48", "fee": "0.04"}],
        }],
    })
    with ledger.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM events WHERE kind='broker_fill'").fetchone()[0] == 1
        assert c.execute("SELECT COUNT(*) FROM events WHERE kind='broker_fill_update'").fetchone()[0] == 1
        stored2 = json.loads(c.execute("SELECT payload FROM broker_orders WHERE broker_id='brk-c05'").fetchone()[0])
    assert stored2["legs"][0]["executions"][0]["fee"] == "0.04"

    # Out-of-order stale non-terminal update MUST NOT regress terminal order or intent,
    # while still recording any new execution ID!
    ledger.broker_order("option", {
        "id": "brk-c05", "ref_id": "ref-c05", "chain_symbol": "SPY",
        "state": "partially_filled",
        "legs": [{
            "id": "leg1", "option_id": "opt1", "side": "buy", "position_effect": "open",
            "executions": [{"id": "exec-delayed-2", "quantity": "1", "price": "2.49"}],
        }],
    })
    assert ledger.intent("ref-c05")["state"] == "filled"
    with ledger.connect() as c:
        stored3 = json.loads(c.execute("SELECT payload FROM broker_orders WHERE broker_id='brk-c05'").fetchone()[0])
        assert stored3["state"] == "filled"
        assert c.execute("SELECT COUNT(*) FROM events WHERE kind='broker_fill'").fetchone()[0] == 2

    # Explicit correction=True permits state override
    ledger.broker_order("option", {"id": "brk-c05", "ref_id": "ref-c05", "state": "confirmed"}, correction=True)
    assert ledger.intent("ref-c05")["state"] == "confirmed"
    assert "expired" in TERMINAL


# ==============================================================================
# C07: Option Close Leg Validation & Uncommitted Covered Call Collateral
# ==============================================================================

def test_c07_option_close_effect_ratio_and_uncommitted_inventory(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    cfg = _base_cfg()
    rm = RiskManager(cfg, ledger)
    now = datetime.now(timezone.utc)
    q = _fresh_quote("SPY", bid=2.00, ask=2.10, now=now, instrument_id="opt-spy-1")
    acct = _fresh_account(
        now=now,
        option_positions={"opt-spy-1": {"quantity": 2, "side": "long", "committed_quantity": 1}},
    )

    # 1. Malformed leg with position_effect='open' inside a close intent -> REJECTED!
    bad_eff = OrderIntent(
        "c07-bad-eff", cfg["account_number"], "option", "SPY", "sell", 1, 2.00, "close",
        "protection", "m1", quote=q, direction="credit",
        legs=({"option_id": "opt-spy-1", "side": "sell", "position_effect": "open", "ratio_quantity": 1},),
    )
    dec_eff = rm.evaluate(bad_eff, acct, now=now)
    assert not dec_eff.allowed
    assert "position_effect=close" in dec_eff.reason

    # 2. ratio_quantity * order_quantity (2 * 1 = 2) exceeds uncommitted inventory (2 - 1 = 1) -> REJECTED!
    bad_ratio = replace(
        bad_eff, ref_id="c07-bad-ratio",
        legs=({"option_id": "opt-spy-1", "side": "sell", "position_effect": "close", "ratio_quantity": 2},),
    )
    dec_ratio = rm.evaluate(bad_ratio, acct, now=now)
    assert not dec_ratio.allowed
    assert "uncommitted" in dec_ratio.reason

    # 3. ratio_quantity * order_quantity (3 * 1 = 3) exceeds total held (2) -> REJECTED!
    bad_over = replace(
        bad_eff, ref_id="c07-over",
        legs=({"option_id": "opt-spy-1", "side": "sell", "position_effect": "close", "ratio_quantity": 3},),
    )
    assert not rm.evaluate(bad_over, acct, now=now).allowed

    # 4. Valid close within uncommitted inventory (1 <= 1) -> ALLOWED!
    good_close = replace(
        bad_eff, ref_id="c07-ok",
        legs=({"option_id": "opt-spy-1", "side": "sell", "position_effect": "close", "ratio_quantity": 1},),
    )
    assert rm.evaluate(good_close, acct, now=now).allowed


def test_c07_covered_call_requires_uncommitted_shares(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    ledger.register_model("cc_v1", "production", {})
    cfg = _base_cfg()
    rm = RiskManager(cfg, ledger)
    now = datetime.now(timezone.utc)
    q = _fresh_quote("AAPL", bid=1.50, ask=1.60, now=now, instrument_id="opt-aapl-c", dte=14, theta=-0.02, delta=0.30, spot=200.0)
    cc_intent = OrderIntent(
        "c07-cc-1", cfg["account_number"], "option", "AAPL", "sell", 1, 1.50, "open",
        "l2_covered_call", "cc_v1", planned_loss=0.0, expected_net_profit=50.0,
        generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=q, direction="credit",
        legs=({"option_id": "opt-aapl-c", "side": "sell", "position_effect": "open", "ratio_quantity": 1},),
    )

    # 100 gross shares, but 100 already covered -> 0 uncommitted -> NakedCallViolationError!
    acct_pledged = _fresh_account(
        now=now,
        positions={"AAPL": {"quantity": 100, "sellable": 100, "market_value": 20000.0}},
        covered_shares={"AAPL": 100},
    )
    with pytest.raises(NakedCallViolationError):
        rm.evaluate(cc_intent, acct_pledged, now=now)

    # 100 gross shares, but 40 in a pending sell order -> 60 free < 100 -> NakedCallViolationError!
    acct_pending_sell = _fresh_account(
        now=now,
        positions={"AAPL": {"quantity": 100, "sellable": 100, "market_value": 20000.0}},
        orders=[{"symbol": "AAPL", "side": "sell", "quantity": 40, "cumulative_quantity": 0, "state": "confirmed"}],
    )
    with pytest.raises(NakedCallViolationError):
        rm.evaluate(cc_intent, acct_pending_sell, now=now)

    # 200 gross shares with 100 covered -> 100 free -> passes covered-call collateral check!
    acct_free = _fresh_account(
        now=now,
        equity=50000.0, cash=10000.0, buying_power=10000.0,
        positions={"AAPL": {"quantity": 200, "sellable": 200, "market_value": 40000.0}},
        covered_shares={"AAPL": 100},
    )
    # Note: issuer exposure cap check on 40k/50k may reject later, so verify collateral does NOT raise NakedCallViolationError
    dec_free = rm.evaluate(cc_intent, acct_free, now=now)
    assert isinstance(dec_free, RiskDecision)


# ==============================================================================
# C08: Policy Manifest Compatibility & Pilot Option Risk Cap
# ==============================================================================

def test_c08_policy_manifest_check_and_pilot_option_risk_cap(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    cfg = _base_cfg(pilot_risk_fraction=0.005, option_risk_fraction=0.08, tenor_min_dte=7, tenor_max_dte=35)
    now = datetime.now(timezone.utc)
    _seed_discovery_db(tmp_path, now=now)
    rm = RiskManager(cfg, ledger)

    # 1. Incompatible tenor manifest (0-2 DTE registered vs 7-35 DTE active config) -> REJECTED!
    authorize_policy(
        ledger,
        {**cfg, "tenor_prohibited_dte": 0, "tenor_min_dte": 0, "tenor_max_dte": 2},
        version="opt_bad",
        asset="option",
        strategy_id="opt_strat",
        status="production",
        reference="test_c08 incompatible tenor",
    )

    q = _fresh_quote("SPY", bid=1.40, ask=1.50, now=now, instrument_id="opt-1", dte=14, theta=-0.02, delta=0.40, spot=500.0, strike_price=500.0, iv=0.25, option_type="call")
    intent_bad = OrderIntent(
        "c08-bad-m", cfg["account_number"], "option", "SPY", "buy", 1, 1.50, "open",
        "opt_strat", "opt_bad", planned_loss=150.0, maximum_loss=150.0, expected_net_profit=20.0,
        generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=q, direction="debit",
        legs=({"option_id": "opt-1", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
    )
    acct = _fresh_account(now=now, equity=5000.0, cash=4000.0, buying_power=4000.0)
    dec_bad = rm.evaluate(intent_bad, acct, now=now)
    assert not dec_bad.allowed
    assert "manifest" in dec_bad.reason.lower()

    # 2. Pilot option model strictly bounded below production option risk (even if dynamic/apex says 12%/14%!)
    authorize_policy(
        ledger,
        cfg,
        version="opt_pilot",
        asset="option",
        strategy_id="opt_strat",
        status="pilot",
        reference="test_c08 pilot option",
    )
    # Default pilot option cap = min(0.005 * 4 = 0.02, 0.08 * 0.5 = 0.04) = 0.02 -> $100 max on $5,000 NAV
    intent_pilot_big = replace(intent_bad, ref_id="c08-pilot-big", model_version="opt_pilot", limit_price=1.50, planned_loss=150.0, maximum_loss=150.0)
    acct_apex = {**acct, "dynamic_option_risk_fraction": 0.12, "is_apex_aligned": True}
    dec_pilot_big = rm.evaluate(intent_pilot_big, acct_apex, now=now)
    assert not dec_pilot_big.allowed
    assert dec_pilot_big.binding_constraint == "pilot_option_risk_cap"

    # Pilot trade at $80 (1.6% <= 2.0%) is admitted!
    q_small = _fresh_quote("SPY", bid=0.75, ask=0.80, now=now, instrument_id="opt-2", dte=14, theta=-0.01, delta=0.35, spot=500.0, strike_price=510.0, iv=0.25, option_type="call")
    intent_pilot_ok = replace(
        intent_bad, ref_id="c08-pilot-ok", model_version="opt_pilot", limit_price=0.80,
        planned_loss=80.0, maximum_loss=80.0, quote=q_small,
        legs=({"option_id": "opt-2", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
    )
    dec_pilot_ok = rm.evaluate(intent_pilot_ok, acct_apex, now=now)
    assert dec_pilot_ok.allowed, dec_pilot_ok.reason


# ==============================================================================
# C09: Discovery Veto Fail-Closed, Systemic Veto Expiry & PDT Fixes
# ==============================================================================

def test_c09_discovery_veto_fail_closed_and_systemic_veto_expiry(tmp_path):
    ledger_path = tmp_path / "control.db"
    ledger = Ledger(ledger_path)
    cfg = _base_cfg()
    authorize_policy(ledger, cfg, version="m1", asset="equity", strategy_id="momentum", status="production", reference="test_c09")
    rm = RiskManager(cfg, ledger)
    now = datetime.now(timezone.utc)

    # Corrupted discovery.db MUST fail closed for new opens, while allowing closes!
    (tmp_path / "discovery.db").write_bytes(b"NOT A VALID SQLITE DATABASE")
    assert "fail-closed" in check_discovery_veto(ledger_path, "AAPL", now=now, effect="open").lower()
    assert check_discovery_veto(ledger_path, "AAPL", now=now, effect="close") == ""

    open_intent = OrderIntent(
        "c09-open", cfg["account_number"], "equity", "AAPL", "buy", 1, 100.0, "open",
        "momentum", "m1", planned_loss=5.0, expected_net_profit=2.0, stop_price=95.0,
        generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=_fresh_quote("AAPL", 99.99, 100.0, now=now),
    )
    acct = _fresh_account(now=now, positions={"AAPL": {"quantity": 5, "sellable": 5, "market_value": 500.0}})
    dec_open = rm.evaluate(open_intent, acct, now=now)
    assert not dec_open.allowed
    assert "fail-closed" in dec_open.reason.lower()

    close_intent = replace(open_intent, ref_id="c09-close", side="sell", effect="close")
    assert rm.evaluate(close_intent, acct, now=now).allowed

    # Replace corrupted DB with a healthy discovery store and test systemic_veto expiry
    (tmp_path / "discovery.db").unlink()
    _seed_discovery_db(tmp_path, now=now)
    set_systemic_veto(ledger, "Ising avalanche", observed_at=now.isoformat(), expires_at=(now + timedelta(minutes=10)).isoformat())
    assert not rm.evaluate(open_intent, acct, now=now).allowed

    # After expiry, systemic_veto no longer blocks
    later = now + timedelta(minutes=15)
    open_later = replace(
        open_intent,
        generated_at=later.isoformat(),
        expires_at=(later + timedelta(minutes=5)).isoformat(),
        quote=_fresh_quote("AAPL", 99.99, 100.0, now=later),
    )
    assert rm.evaluate(open_later, _fresh_account(now=later), now=later).allowed


def test_c09_pdt_missing_equity_fail_closed_capabilities_and_emergency_exit_override():
    cfg = _base_cfg(finra_4210_mode="intraday_margin_2026", pdt_discretionary_tokens=60, pdt_hard_limit_tokens=64)
    gov = PDTGovernor(db_path=None, config=cfg)

    # 1. Missing equity or buying_power MUST FAIL CLOSED (never pass when None!)
    st_none = gov.get_token_status(orders=[], account=None)
    assert st_none["intraday_equity_ok"] is False
    assert st_none["intraday_throttled"] is True
    assert st_none["discretionary_token_limit"] == 2

    st_no_bp = gov.get_token_status(orders=[], account={"equity": 3500.0, "buying_power": None, "account_type": "limited_margin"})
    assert st_no_bp["intraday_equity_ok"] is False
    assert st_no_bp["buying_power_ok"] is False
    assert st_no_bp["intraday_throttled"] is True

    # 2. Separate local budget, broker restrictions, and Robinhood agentic intraday-margin exclusion
    clean_acct = {
        "equity": 3500.0, "buying_power": 2500.0, "limited_margin": True,
        "account_type": "limited_margin", "agentic_allowed": True, "intraday_margin_enabled": True,
    }
    st_clean = gov.get_token_status(orders=[], account=clean_acct)
    assert st_clean["local_discretionary_budget"] == 60
    assert st_clean["account_margin_type"] == "limited_margin"
    assert st_clean["agentic_account"] is True
    assert st_clean["additional_intraday_margin_eligible"] is False
    assert st_clean["broker_pdt_restricted"] is False

    # 3. Emergency / protective risk-reducing same-day exits MUST NOT be blocked at local 64 cap
    close_intent = OrderIntent("pdt-emg-1", "YOUR_RH_ACCOUNT_ID", "option", "SPY", "sell", 1, 1.00, "close", "sniper_options")
    ev_emg = gov.evaluate_exit_permission(
        close_intent, opened_same_session=True, is_emergency_stop=True,
        account=clean_acct, rolling_day_trades=64,
    )
    assert ev_emg["allowed"] is True
    assert ev_emg["emergency_exit_override"] is True
    assert "emergency_exit_override=True" in ev_emg["reason"]

    ok_emg, msg_emg = gov.check_exit_permission(
        close_intent, opened_same_session=True, is_emergency_stop=True,
        account=clean_acct, rolling_day_trades=70,
    )
    assert ok_emg is True
    assert gov.last_exit_decision["emergency_exit_override"] is True

    # Discretionary exit at cap STILL blocked! (Even with generic strategy_id='protection' when not emergency/protective!)
    ev_disc = gov.evaluate_exit_permission(
        close_intent, opened_same_session=True, is_emergency_stop=False,
        account=clean_acct, rolling_day_trades=64,
    )
    assert ev_disc["allowed"] is False
    assert ev_disc["emergency_exit_override"] is False

    generic_prot_profit = replace(close_intent, ref_id="pdt-prof-1", strategy_id="protection")
    ev_generic_disc = gov.evaluate_exit_permission(
        generic_prot_profit, opened_same_session=True, is_emergency_stop=False,
        account=clean_acct, rolling_day_trades=60,
    )
    assert ev_generic_disc["allowed"] is False
    ev_generic_hard = gov.evaluate_exit_permission(
        generic_prot_profit, opened_same_session=True, is_emergency_stop=False,
        account=clean_acct, rolling_day_trades=64,
    )
    assert ev_generic_hard["allowed"] is False
    assert ev_generic_hard["emergency_exit_override"] is False

    # Explicit is_protective_exit=True permits close even in legacy_pdt mode with audit flag
    gov_legacy = PDTGovernor(db_path=None, config={"finra_4210_mode": "legacy_pdt"})
    ev_prot = gov_legacy.evaluate_exit_permission(
        close_intent, opened_same_session=True, is_protective_exit=True,
        account=clean_acct, rolling_day_trades=3,
    )
    assert ev_prot["allowed"] is True
    assert ev_prot["emergency_exit_override"] is True


# ==============================================================================
# C10: Shadow Book Stale-Quote Deferral & Retired Model Progression
# ==============================================================================

def test_c10_shadow_defers_stale_exit_marks_failed_and_advances_retired_models(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    cfg = _base_cfg()
    sb = ShadowBook(ledger, cfg)
    model_v1 = {"version": "model_v1", "weights": [0.0], "intercept": 2.0, "mean": [0.0], "scale": [1.0]}
    model_v2 = {"version": "model_v2", "weights": [0.0], "intercept": -2.0, "mean": [0.0], "scale": [1.0]}

    # Day 1: open paper position in F on model_v1
    d1 = datetime(2026, 10, 1, 15, 0, tzinfo=timezone.utc)
    st1 = sb.cycle(
        model_v1,
        {"F": {"observed_at": (d1 - timedelta(hours=1)).isoformat(), "features": [0.0]}},
        {"F": _fresh_quote("F", 10.0, 10.02, now=d1)},
        {"open": True, "session": "2026-10-01", "market_hours": "regular_hours"},
        1000.0,
        now=d1,
    )
    assert st1["open_paper_positions"] == 1

    # Days 2..6: ONLY AAPL has fresh quotes; F has NO quote -> MUST NOT close F using stale last_bid!
    for day_str in ("2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07", "2026-10-08"):
        dn = datetime.fromisoformat(day_str + "T15:00:00+00:00")
        st_mid = sb.cycle(
            model_v1,
            {},
            {"AAPL": _fresh_quote("AAPL", 200.0, 200.05, now=dn)},
            {"open": True, "session": day_str, "market_hours": "regular_hours"},
            1000.0,
            now=dn,
        )
    assert st_mid["completed_paper_trades"] == 0
    assert st_mid["open_paper_positions"] == 1
    assert "F" in st_mid["stale_mark_symbols"]
    assert "F" in st_mid["deferred_exit_symbols"]
    book_v1 = ledger.get("shadow_book:model_v1")
    assert book_v1["positions"]["F"]["mark_failed"] is True
    assert book_v1["positions"]["F"]["stale_mark"] is True
    assert book_v1["positions"]["F"]["exit_deferred"] is True

    # Now candidate rotates to model_v2! advance_all_books delivers a fresh quote for F ($12.00) ->
    # retired model_v1 closes F at fresh $12.00 (minus slippage), while active model_v2 runs normally!
    d7 = datetime(2026, 10, 9, 15, 0, tzinfo=timezone.utc)
    adv = sb.advance_all_books(
        model_v2,
        {},
        {"F": _fresh_quote("F", 12.0, 12.02, now=d7)},
        {"open": True, "session": "2026-10-09", "market_hours": "regular_hours"},
        1000.0,
        now=d7,
    )
    assert "model_v1" in adv["retired_advanced"]
    assert adv["retired_advanced"]["model_v1"]["completed_paper_trades"] == 1
    assert adv["retired_advanced"]["model_v1"]["open_paper_positions"] == 0
    book_v1_after = ledger.get("shadow_book:model_v1")
    assert book_v1_after["closed"][0]["exit_price"] == pytest.approx(12.0 * 0.999)


# ==============================================================================
# C11: Broker Budget Contention Fairness & Non-Dropping Debt
# ==============================================================================

def test_c11_broker_budget_timeout_no_stampede_and_full_debt_preserved(tmp_path):
    db_p = tmp_path / "broker_requests.db"
    # Seed bucket to 0.0 tokens at current timestamp
    wait_for_slot(db_p, rate=1.0, priority="mutation")
    with sqlite3.connect(db_p) as c:
        c.execute("UPDATE token_bucket SET tokens = 0.0, updated_at = ?", (time.time(),))
        c.commit()

    # Normal caller with short timeout MUST raise BrokerRateLimitTimeout (NOT blindly proceed!)
    with pytest.raises(BrokerRateLimitTimeout):
        wait_for_slot(db_p, rate=1.0, priority="normal", timeout=0.05)

    # High caller with short timeout also raises BrokerRateLimitTimeout when tokens unavailable
    with pytest.raises(BrokerRateLimitTimeout):
        wait_for_slot(db_p, rate=1.0, priority="high", timeout=0.05)

    # Single mutation preemption allowed at tokens >= 0.0, recording FULL debt (negative tokens)
    with sqlite3.connect(db_p) as c:
        c.execute("UPDATE token_bucket SET tokens = 0.1, updated_at = ?", (time.time(),))
        c.commit()
    wait_for_slot(db_p, rate=0.5, priority="mutation", timeout=0.02)
    with sqlite3.connect(db_p) as c:
        tok_after = float(c.execute("SELECT tokens FROM token_bucket WHERE id=1").fetchone()[0])
    assert tok_after < -0.5  # Full debt recorded (~ -0.9), NOT dropped!

    # Second concurrent mutation while tokens < 0.0 MUST NOT stampede/drop debt!
    with pytest.raises(BrokerRateLimitTimeout):
        wait_for_slot(db_p, rate=0.5, priority="mutation", timeout=0.02)


# ==============================================================================
# L04: Config Reload Syncing RiskManager, PortfolioGreekEngine & ExecutionService
# ==============================================================================

def test_l04_config_reload_immediately_updates_greek_engine_and_records_hash(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    _seed_discovery_db(tmp_path)
    cfg1 = _base_cfg(max_cluster_fraction=0.28, options_loss_fraction=0.70, aggregate_risk_fraction=0.70)
    cfg2 = {**cfg1, "max_cluster_fraction": 0.01}
    authorize_policy(ledger, cfg2, version="m1", asset="option", strategy_id="opt_strat", status="production", reference="test_l04 cfg2")

    class _DummyBroker:
        def call(self, name, args):
            if name.startswith("review"):
                return {"order_checks": {}}
            return {"order": {"id": "o-l04", "state": "confirmed"}}

    exec_svc = ExecutionService(cfg1, ledger, _DummyBroker())
    rm = exec_svc.risk
    h1 = rm.config_hash
    assert rm.greek_engine.cluster_cap_pct == pytest.approx(0.28)
    assert rm.greeks is rm.greek_engine

    # Direct property assignment `exec_svc.config = cfg2` MUST sync RiskManager AND PortfolioGreekEngine!
    exec_svc.config = cfg2
    assert rm.greek_engine.cluster_cap_pct == pytest.approx(0.01)
    assert rm.config_hash != h1
    assert rm.config_hash == compute_config_hash(cfg2)
    assert rm.greek_engine.config_hash == rm.config_hash

    now = datetime.now(timezone.utc)
    q = _fresh_quote("SPY", bid=1.95, ask=2.00, now=now, instrument_id="opt-l04", dte=14, theta=-0.01, delta=0.40, delta_usd=600.0, spot=500.0)
    intent = OrderIntent(
        "l04-1", cfg2["account_number"], "option", "SPY", "buy", 1, 2.00, "open",
        "opt_strat", "m1", theme="broad_index_etf", planned_loss=200.0, maximum_loss=200.0,
        expected_net_profit=30.0, generated_at=now.isoformat(),
        expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=q, direction="debit",
        legs=({"option_id": "opt-l04", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
    )
    acct = _fresh_account(now=now, equity=5000.0, cash=4000.0, buying_power=4000.0)
    dec = rm.evaluate(intent, acct, now=now)
    assert not dec.allowed
    assert "Cluster" in dec.reason
    assert dec.config_hash == rm.config_hash

    # Explicit reload_config back to 0.28 immediately permits the trade & records config_hash in decision event
    authorize_policy(ledger, cfg1, version="m1", asset="option", strategy_id="opt_strat", status="production", reference="test_l04 cfg1")
    h_back = exec_svc.reload_config(cfg1)
    assert rm.greek_engine.cluster_cap_pct == pytest.approx(0.28)
    res = exec_svc.submit(intent, acct)
    assert res["state"] == "confirmed", res
    assert res["config_hash"] == h_back
    with ledger.connect() as c:
        ev = json.loads(c.execute("SELECT payload FROM events WHERE event_id='decision:l04-1'").fetchone()[0])
    assert ev["config_hash"] == h_back


# ==============================================================================
# L05: Hard Outer Risk Ceilings & Effective Limits Metadata
# ==============================================================================

def test_l05_hard_outer_risk_ceilings_cap_dynamic_options_centric_budgets(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    now = datetime.now(timezone.utc)
    _seed_discovery_db(tmp_path, now=now)
    cfg = _base_cfg(
        options_centric_mode=True,
        hard_aggregate_risk_ceiling=0.20,
        hard_options_loss_ceiling=0.18,
        hard_theme_ceiling=0.25,
        max_cluster_fraction=0.40,
        option_risk_fraction=0.10,
        options_loss_fraction=0.15,
    )
    authorize_policy(ledger, cfg, version="m1", asset="option", strategy_id="opt_strat", status="production", reference="test_l05")
    rm = RiskManager(cfg, ledger)
    q = _fresh_quote("SPY", bid=2.90, ask=3.00, now=now, instrument_id="opt-l05", dte=14, theta=-0.01, delta=0.35, delta_usd=700.0, spot=500.0)
    intent = OrderIntent(
        "l05-1", cfg["account_number"], "option", "SPY", "buy", 1, 3.00, "open",
        "opt_strat", "m1", theme="broad_index_etf", planned_loss=300.0, maximum_loss=300.0,
        expected_net_profit=40.0, generated_at=now.isoformat(),
        expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=q, direction="debit",
        legs=({"option_id": "opt-l05", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
    )

    # Dynamic account values try to expand option loss & aggregate to 67.7%,
    # existing options_maximum_loss=$700 + new $300 = $1,000 (20% of $5,000) > 18% hard_options_loss_ceiling ($900)!
    acct_high_dyn = _fresh_account(
        now=now,
        equity=5000.0,
        cash=3500.0,
        buying_power=3500.0,
        options_centric_mode=True,
        options_maximum_loss=700.0,
        planned_risk=700.0,
        dynamic_options_loss_fraction=0.677,
        dynamic_aggregate_risk_fraction=0.677,
    )
    dec = rm.evaluate(intent, acct_high_dyn, now=now)
    assert not dec.allowed
    assert dec.binding_constraint == "hard_options_loss_ceiling"
    assert dec.effective_limits["options_loss_fraction"] == pytest.approx(0.18)
    assert dec.effective_limits["aggregate_risk_fraction"] == pytest.approx(0.20)
    assert dec.effective_limits["theme_fraction"] == pytest.approx(0.25)

    # Clean account within ceilings passes and reports effective_limits & binding_constraint
    acct_ok = {**acct_high_dyn, "options_maximum_loss": 200.0, "planned_risk": 200.0}
    dec_ok = rm.evaluate(intent, acct_ok, now=now)
    assert dec_ok.allowed, dec_ok.reason
    assert dec_ok.binding_constraint != ""
    assert dec_ok.effective_limits["hard_options_loss_ceiling"] == pytest.approx(0.18)


# ==============================================================================
# L08: Fractional Limit Preservation & Post-Review Quote/BBO Re-validation
# ==============================================================================

def test_l08_fractional_equity_close_never_silently_strips_limit(tmp_path):
    # Unbounded silent conversion MUST be rejected
    intent_unauth = OrderIntent(
        "l08-frac-1", "YOUR_RH_ACCOUNT_ID", "equity", "F", "sell", 1.5, 9.00, "close",
        "protection", market_hours="regular_hours",
    )
    with pytest.raises(ValueError, match="explicit authorization"):
        ExecutionService.payload(intent_unauth)

    # Explicit allow_fractional_market_residual=True permits market residual cleanly
    intent_auth = replace(intent_unauth, allow_fractional_market_residual=True, max_slippage_pct=0.02)
    p = ExecutionService.payload(intent_auth)
    assert p["type"] == "market"
    assert "limit_price" not in p
    assert p["quantity"] == "1.5"

    # Explicit order_type='market' also works for RTH close
    intent_mkt = replace(intent_unauth, order_type="market")
    assert ExecutionService.payload(intent_mkt)["type"] == "market"


def test_l08_post_review_refresh_quote_blocks_bbo_shift_and_no_grace_on_300s_stale(tmp_path):
    ledger = Ledger(tmp_path / "control.db")
    cfg = _base_cfg(option_quote_max_age_seconds=300)
    authorize_policy(ledger, cfg, version="m1", asset="option", strategy_id="opt_strat", status="production", reference="test_l08")
    now = datetime.now(timezone.utc)
    _seed_discovery_db(tmp_path, now=now)

    class _ReviewBroker:
        def __init__(self):
            self.placed = 0
        def call(self, name, args):
            if name.startswith("review"):
                return {"order_checks": {}}
            self.placed += 1
            return {"order": {"id": "o-l08", "state": "confirmed"}}

    broker = _ReviewBroker()
    # Original quote $1.00/$1.05 with passive buy limit $1.02; during review ask drops to $1.01 (crossing passive limit!)
    orig_q = _fresh_quote("SPY", bid=1.00, ask=1.05, now=now, instrument_id="opt-l08", dte=14, theta=-0.01, delta=0.35, delta_usd=500.0, spot=500.0)
    shifted_q = _fresh_quote("SPY", bid=0.98, ask=1.01, now=now, instrument_id="opt-l08", dte=14, theta=-0.01, delta=0.35, delta_usd=500.0, spot=500.0)
    intent = OrderIntent(
        "l08-bbo", cfg["account_number"], "option", "SPY", "buy", 1, 1.02, "open",
        "opt_strat", "m1", planned_loss=102.0, maximum_loss=102.0, expected_net_profit=20.0,
        generated_at=now.isoformat(), expires_at=(now + timedelta(minutes=5)).isoformat(),
        quote=orig_q, direction="debit",
        legs=({"option_id": "opt-l08", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
    )
    acct = _fresh_account(now=now)
    svc = ExecutionService(cfg, ledger, broker, refresh_quote=lambda _i, _a: shifted_q)
    res_shift = svc.submit(intent, acct)
    assert res_shift["state"] == "blocked"
    assert "BBO shifted" in res_shift["reason"]
    assert broker.placed == 0

    # Clean refreshed quote passes and places!
    clean_q = _fresh_quote("SPY", bid=1.00, ask=1.05, now=datetime.now(timezone.utc), instrument_id="opt-l08", dte=14, theta=-0.01, delta=0.35, delta_usd=500.0, spot=500.0)
    res_ok = svc.submit(replace(intent, ref_id="l08-bbo-ok"), acct, refresh_quote=lambda _i, _a: clean_q)
    assert res_ok["state"] == "confirmed", res_ok
    assert broker.placed == 1

    # Already-stale 302s quote on 300s option budget must NOT get silently extended by 5-15s review grace
    stale_302 = _fresh_quote(
        "SPY", bid=1.00, ask=1.05, now=now - timedelta(seconds=302),
        instrument_id="opt-l08", dte=14, theta=-0.01, delta=0.35, delta_usd=500.0, spot=500.0,
    )
    svc_no_refresh = ExecutionService(cfg, ledger, broker)
    res_stale = svc_no_refresh.submit(replace(intent, ref_id="l08-stale-302", quote=stale_302), acct)
    assert res_stale["state"] == "blocked"


# ==============================================================================
# Calendar Early Close Helpers (13:00 / 13:15 ET)
# ==============================================================================

def test_calendar_option_early_closes_1300_and_1315():
    # Normal trading day (Fri Nov 20, 2026 - EST UTC-5)
    assert session_close_et(date(2026, 11, 20), asset="equity") == dt_time(16, 0)
    assert session_close_et(date(2026, 11, 20), asset="option", symbol="AAPL") == dt_time(16, 0)
    assert session_close_et(date(2026, 11, 20), asset="option", symbol="SPY") == dt_time(16, 15)
    assert option_expiration_close_utc("2026-11-20", symbol="AAPL") == datetime(2026, 11, 20, 21, 0, tzinfo=timezone.utc)
    assert option_expiration_close_utc("2026-11-20", symbol="SPY") == datetime(2026, 11, 20, 21, 15, tzinfo=timezone.utc)

    # Black Friday shortened session (Fri Nov 27, 2026 - EST UTC-5): 13:00 ET cash / 13:15 ET eligible ETF options
    assert session_close_et(date(2026, 11, 27), asset="equity") == dt_time(13, 0)
    assert session_close_et(date(2026, 11, 27), asset="option", symbol="AAPL") == dt_time(13, 0)
    assert session_close_et(date(2026, 11, 27), asset="option", symbol="SPY") == dt_time(13, 15)
    assert option_expiration_close_utc("2026-11-27") == datetime(2026, 11, 27, 18, 0, tzinfo=timezone.utc)
    assert option_expiration_close_utc("2026-11-27", symbol="SPY") == datetime(2026, 11, 27, 18, 15, tzinfo=timezone.utc)

    # Christmas Eve shortened session (Thu Dec 24, 2026 - EST UTC-5): 13:00 ET / 13:15 ET
    assert session_close_et(date(2026, 12, 24), asset="equity") == dt_time(13, 0)
    assert session_close_et(date(2026, 12, 24), asset="option", symbol="QQQ") == dt_time(13, 15)
    assert option_expiration_close_utc(date(2026, 12, 24)) == datetime(2026, 12, 24, 18, 0, tzinfo=timezone.utc)
    assert option_expiration_close_utc(date(2026, 12, 24), eligible_extended_close=True) == datetime(2026, 12, 24, 18, 15, tzinfo=timezone.utc)

    # July 3 early close in EDT (Thu Jul 3, 2025 - EDT UTC-4): 13:00 ET = 17:00 UTC, 13:15 ET = 17:15 UTC
    assert option_expiration_close_utc("2025-07-03", symbol="AAPL") == datetime(2025, 7, 3, 17, 0, tzinfo=timezone.utc)
    assert option_expiration_close_utc("2025-07-03", symbol="SPY") == datetime(2025, 7, 3, 17, 15, tzinfo=timezone.utc)
