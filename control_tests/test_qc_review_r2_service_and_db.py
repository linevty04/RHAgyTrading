"""Adversarial Cycle 1 Wave B verification tests for `trading_control/service.py`
and `scripts/qc_db_reconcile_and_audit.py`.

Covers 3rd-party review Findings #1, #2, #3, #8, #9, #10, #11, #12, #13, #17, and #18,
including a disposable Online-Backup copy of all 6 live databases with a strict 2-pass
TRUE 0-write no-op check, shadow-row preservation, `cash_floor_usd="oops"` cycle survival,
null broker order reservation retention through restart, canonical unified equity FIFO,
post-fill ack cleanup, KLAR OHLC backfill, WULF/BAC/56-row sediment quarantine, CI
`legacy_scored` split, operational readiness planes, and fresh-subprocess `PYTEST_CURRENT_TEST`
set vs unset parity.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.qc_db_reconcile_and_audit import (
    compute_canonical_equity_fifo,
    reconcile_control_registry_and_state,
    reconcile_fifo_pnl,
    reconcile_sediment,
    reconcile_trading_memory_calibration_and_ci,
    run_reconciliation,
    verify_discovery_additive_schema,
)
from trading_control.broker import Broker, BrokerError
from trading_control.cli import authorize_policy, main as cli_main
from trading_control.discovery_store import DiscoveryStore
from trading_control.ledger import Ledger
from trading_control.option_sim_tracker import (
    audit_anchor_clock_provenance,
    record_pretrade_option_anchor,
    update_option_anchor_clocks,
)
from trading_control.portfolio_greeks import PortfolioGreekEngine
from trading_control.risk import RiskManager
from trading_control.service import (
    Controller,
    promote_options_policy,
    reconcile_equity_fifo_pnl,
)
from trading_control.types import (
    OrderIntent,
    RiskDecision,
    compute_config_hash,
    compute_policy_manifest,
    parse_timestamp,
    utcnow,
)


def _base_config(**overrides) -> dict:
    cfg = {
        "account_number": "YOUR_RH_ACCOUNT_ID",
        "mode": "live",
        "poll_seconds": 30,
        "requests_per_second": 3.0,
        "quote_max_age_seconds": 60,
        "account_max_age_seconds": 90,
        "cash_reserve_fraction": 0.15,
        "cash_floor_usd": 1000.0,
        "hard_cash_floor_usd": 1000.0,
        "hard_cash_floor_nav_fraction": 0.25,
        "equity_risk_fraction": 0.02,
        "option_risk_fraction": 0.08,
        "options_loss_fraction": 0.15,
        "aggregate_risk_fraction": 0.12,
        "hard_options_loss_ceiling": 0.45,
        "hard_aggregate_risk_ceiling": 0.75,
        "hard_theme_ceiling": 0.50,
        "theme_fraction": 0.40,
        "issuer_fraction": 0.25,
        "max_positions": 8,
        "max_option_positions": 4,
        "max_cluster_fraction": 0.45,
        "daily_loss_fraction": 0.05,
        "weekly_loss_fraction": 0.10,
        "drawdown_fraction": 0.15,
        "pilot_risk_fraction": 0.005,
        "production_risk_fraction": 0.02,
        "tenor_min_dte": 7,
        "tenor_max_dte": 35,
        "sniper_min_calibrated_ev_usd": 1.50,
        "enable_legacy_writer_process_scan": False,
        "models": {},
        "symbols": ["SOFI", "AAPL"],
        "themes": {"SOFI": "fintech", "AAPL": "tech"},
    }
    cfg.update(overrides)
    return cfg


def _make_controller(tmp_path: Path, cfg: dict | None = None, broker=None) -> Controller:
    (tmp_path / "trading_control").mkdir(parents=True, exist_ok=True)
    (tmp_path / "database" / "observed").mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    eff_cfg = _base_config() if cfg is None else dict(cfg)
    (tmp_path / "trading_control" / "config.json").write_text(
        json.dumps(eff_cfg, indent=2), encoding="utf-8"
    )
    if broker is None:
        broker = Broker(tmp_path / "rh_credentials.json", allow_writes=False, requests_per_second=10.0)
        broker.schemas = {}
    return Controller(tmp_path, broker=broker)


def _fresh_eq_intent(ref_id: str, symbol: str = "SOFI", now: datetime | None = None) -> OrderIntent:
    now_dt = now or datetime.now(timezone.utc)
    return OrderIntent(
        ref_id=ref_id,
        account_number="YOUR_RH_ACCOUNT_ID",
        asset="equity",
        symbol=symbol,
        side="buy",
        quantity=10.0,
        limit_price=12.0,
        effect="open",
        strategy_id="momentum",
        model_version="eq_m1",
        theme="fintech",
        stop_price=10.0,
        planned_loss=20.0,
        maximum_loss=120.0,
        expected_net_profit=15.0,
        generated_at=now_dt.isoformat(),
        expires_at=(now_dt + timedelta(minutes=5)).isoformat(),
        quote={
            "symbol": symbol,
            "bid": 11.98,
            "ask": 12.00,
            "observed_at": now_dt.isoformat(),
            "received_at": now_dt.isoformat(),
            "source": "robinhood",
            "synthetic": False,
        },
    )


def _fresh_opt_intent(ref_id: str, account_number: str = "YOUR_RH_ACCOUNT_ID", now: datetime | None = None) -> OrderIntent:
    now_dt = now or datetime.now(timezone.utc)
    return OrderIntent(
        ref_id=ref_id,
        account_number=account_number,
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
        expected_net_profit=20.0,
        generated_at=now_dt.isoformat(),
        expires_at=(now_dt + timedelta(minutes=5)).isoformat(),
        quote={
            "symbol": "SOFI",
            "instrument_id": "opt_sofi_1",
            "bid": 1.46,
            "ask": 1.50,
            "observed_at": now_dt.isoformat(),
            "received_at": now_dt.isoformat(),
            "source": "robinhood",
            "synthetic": False,
            "option_type": "call",
            "dte": 14,
            "delta": 0.40,
            "theta": -0.02,
            "iv": 0.45,
            "spot": 15.0,
            "strike_price": 15.0,
        },
        legs=(
            {
                "option_id": "opt_sofi_1",
                "side": "buy",
                "position_effect": "open",
                "ratio_quantity": 1,
                "option_type": "call",
            },
        ),
        direction="debit",
    )


# ---------------------------------------------------------------------------
# Finding #1 (Critical — C03): Ambiguous / null broker order lookup MUST preserve
# $120 cash and $20 risk reservations through restart until confirmed fill or
# authoritative absence with complete pagination.
# ---------------------------------------------------------------------------

def test_01_f1_null_ambiguous_broker_lookup_preserves_reservations_through_restart(tmp_path: Path):
    broker = Broker(tmp_path / "rh_credentials.json", allow_writes=False, requests_per_second=10.0)
    broker.schemas = {
        "get_equity_order": {
            "inputSchema": {"properties": {"order_id": {}, "account_number": {}}, "required": ["order_id"]}
        }
    }
    ctrl = _make_controller(tmp_path, broker=broker)
    old_ts = (datetime.now(timezone.utc) - timedelta(seconds=300)).isoformat()
    intent = _fresh_eq_intent("ref-f1-null-preserve")
    ctrl.ledger.reserve(intent, RiskDecision(True, "ok", 120.0, 20.0))
    ctrl.ledger.update_intent("ref-f1-null-preserve", "unknown", "brk-eq-300s")
    with ctrl.ledger.transaction() as c:
        c.execute(
            "UPDATE intents SET created_at=?, updated_at=? WHERE ref_id=?",
            (old_ts, old_ts, "ref-f1-null-preserve"),
        )

    ambiguous_payloads = [
        {"order": None},
        {"orders": None},
        {"results": None},
        {},
        "malformed-non-dict",
        {"order": {"id": "WRONG-ORDER-ID", "state": "cancelled", "account_number": "YOUR_RH_ACCOUNT_ID"}},
        {"order": {"id": "brk-eq-300s", "state": "cancelled", "account_number": "OTHER_ACCT_999"}},
        {"order": {"id": "brk-eq-300s", "state": "cancelled", "account": "https://api.robinhood.com/accounts/OTHER_ACCT_999/"}},
        BrokerError("simulated transport failure"),
    ]

    for payload in ambiguous_payloads:
        if isinstance(payload, Exception):
            broker.call = MagicMock(side_effect=payload)
        else:
            broker.call = MagicMock(return_value=payload)
        ctrl._reconcile_unresolved_intents([], [], eq_orders_complete=True, opt_orders_complete=True)
        row = ctrl.ledger.intent("ref-f1-null-preserve")
        assert row["state"] == "unknown", f"Prematurely transitioned on payload={payload!r}"
        assert row["cash"] == pytest.approx(120.0), f"Cash reservation released on payload={payload!r}"
        assert row["risk"] == pytest.approx(20.0), f"Risk reservation released on payload={payload!r}"

    # Legacy fallback broker implementing ONLY get_order_by_id returning None -> MUST ALSO preserve!
    class _LegacyNullBroker:
        schemas = {}
        allow_writes = False
        rate = 3.0

        def get_order_by_id(self, asset, order_id, account_number=None):
            return None

    ctrl_legacy = Controller(tmp_path, broker=_LegacyNullBroker())
    ctrl_legacy._reconcile_unresolved_intents([], [], eq_orders_complete=True, opt_orders_complete=True)
    row_leg = ctrl_legacy.ledger.intent("ref-f1-null-preserve")
    assert row_leg["state"] == "unknown"
    assert row_leg["cash"] == pytest.approx(120.0)
    assert row_leg["risk"] == pytest.approx(20.0)

    # Simulate restart: new Controller + Broker on the SAME SQLite ledger
    broker2 = Broker(tmp_path / "rh_credentials.json", allow_writes=False, requests_per_second=10.0)
    broker2.schemas = dict(broker.schemas)
    ctrl2 = Controller(tmp_path, broker=broker2)
    # Even authoritative 'absent' MUST NOT reject when eq_orders_complete=False!
    broker2.call = MagicMock(return_value={"orders": []})
    ctrl2._reconcile_unresolved_intents([], [], eq_orders_complete=False, opt_orders_complete=True)
    row_incomp = ctrl2.ledger.intent("ref-f1-null-preserve")
    assert row_incomp["state"] == "unknown"
    assert row_incomp["cash"] == pytest.approx(120.0)
    assert row_incomp["risk"] == pytest.approx(20.0)

    # Confirmed fill arrives after restart -> reconciles to filled cleanly!
    filled_ts = utcnow()
    broker2.call = MagicMock(
        return_value={
            "order": {
                "id": "brk-eq-300s",
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "symbol": "SOFI",
                "side": "buy",
                "state": "filled",
                "quantity": "10",
                "cumulative_quantity": "10",
                "average_price": "12.00",
                "updated_at": filled_ts,
                "executions": [{"id": "ex-f1-1", "quantity": "10", "price": "12.00", "timestamp": filled_ts}],
            }
        }
    )
    ctrl2._reconcile_unresolved_intents([], [], eq_orders_complete=True, opt_orders_complete=True)
    row_filled = ctrl2.ledger.intent("ref-f1-null-preserve")
    assert row_filled["state"] == "filled"
    assert row_filled["cash"] == pytest.approx(0.0)
    assert row_filled["risk"] == pytest.approx(0.0)

    # Second order: complete pagination + authoritative 'absent' -> transitions cleanly to rejected!
    intent2 = _fresh_eq_intent("ref-f1-true-absent")
    ctrl2.ledger.reserve(intent2, RiskDecision(True, "ok", 120.0, 20.0))
    ctrl2.ledger.update_intent("ref-f1-true-absent", "unknown", "brk-eq-absent")
    with ctrl2.ledger.transaction() as c:
        c.execute(
            "UPDATE intents SET created_at=?, updated_at=? WHERE ref_id=?",
            (old_ts, old_ts, "ref-f1-true-absent"),
        )
    broker2.call = MagicMock(return_value={"orders": []})
    ctrl2._reconcile_unresolved_intents([], [], eq_orders_complete=True, opt_orders_complete=True)
    row_abs = ctrl2.ledger.intent("ref-f1-true-absent")
    assert row_abs["state"] == "rejected"
    assert row_abs["cash"] == pytest.approx(0.0)
    assert row_abs["risk"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Finding #2 (Critical — C08): Data repair preserves shadow/revoked/retired/pilot/missing
# status unconditionally, NEVER mints operator_authorized=True; promote_options_policy
# delegates cleanly to authorize_policy with tamper-evident digest + manifest v2.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("initial_status,initial_report", [
    ("shadow", {}),
    ("revoked", {"revoked": True, "operator_authorized": False}),
    ("retired", {"operator_authorized": False}),
    ("pilot", {"operator_authorized": False}),
    (None, None),
])
def test_02a_f2_reconcile_control_registry_preserves_admission_status(
    tmp_path: Path, initial_status, initial_report
):
    (tmp_path / "trading_control").mkdir(parents=True, exist_ok=True)
    (tmp_path / "database").mkdir(parents=True, exist_ok=True)
    cfg = _base_config()
    (tmp_path / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    ledger = Ledger(tmp_path / "database" / "control.db")
    if initial_status is not None:
        ledger.register_model("options_breakout_v1", initial_status, initial_report)

    res = reconcile_control_registry_and_state(tmp_path, dry_run=False)
    assert res["options_breakout_v1_updated"] is False
    assert res["options_breakout_v1_status"] == initial_status
    assert res["operator_authorized"] is False
    assert res["authorization_source"] != "reconcile"
    assert res["manifest_matches_current_config"] is False
    assert res["reauthorization_required"] is True

    after = ledger.model("options_breakout_v1")
    if initial_status is None:
        assert after is None
    else:
        assert after["status"] == initial_status
        assert after["report"].get("operator_authorized") is not True
        assert after["report"].get("authorization_source") != "reconcile"


def test_02b_f2_promote_options_policy_delegates_to_authorize_policy_and_binds_v2_manifest(tmp_path: Path):
    (tmp_path / "database").mkdir(parents=True, exist_ok=True)
    DiscoveryStore(tmp_path / "database" / "discovery.db", readonly=False)
    cfg = _base_config()
    ledger = Ledger(tmp_path / "database" / "control.db")

    rep = promote_options_policy(
        ledger,
        cfg,
        version="options_breakout_v1",
        status="production",
        operator_authorized=True,
        reference="CHG-2026-12-02-OPEN",
    )
    assert rep["manifest"]["manifest_version"] == 2
    assert rep["policy_hash"] == rep["manifest"]["policy_hash"]
    assert rep["decision_policy_hash"] == rep["manifest"]["decision_policy_hash"]
    assert rep["risk_policy_hash"] == rep["manifest"]["risk_policy_hash"]
    assert rep["authorization_digest"]
    assert rep["authorization_source"] == "operator_cli"
    assert rep["operator_authorized"] is True

    now = datetime.now(timezone.utc)
    acct = {
        "account_number": "YOUR_RH_ACCOUNT_ID",
        "complete": True,
        "observed_at": now.isoformat(),
        "equity": 3100.0,
        "cash": 3100.0,
        "buying_power": 3100.0,
        "positions": {},
        "option_positions": {},
        "orders": [],
        "exposure_complete": True,
        "options_maximum_loss": 0.0,
        "planned_risk": 0.0,
        "theme_exposure": {},
    }
    intent = _fresh_opt_intent("opt-auth-ok", now=now)
    rm = RiskManager(cfg, ledger)
    dec_ok = rm.evaluate(intent, acct, now=now)
    assert dec_ok.allowed is True, f"{dec_ok.reason} ({dec_ok.binding_constraint})"

    # Changing material decision/risk settings invalidates the v2 manifest hash!
    for mutated_key, mutated_val in (
        ("sniper_min_calibrated_ev_usd", 500.0),
        ("hard_cash_floor_usd", 0.0),
        ("hard_aggregate_risk_ceiling", 0.01),
    ):
        rm_mut = RiskManager({**cfg, mutated_key: mutated_val}, ledger)
        dec_mut = rm_mut.evaluate(intent, acct, now=now)
        assert dec_mut.allowed is False, f"Changing {mutated_key} must invalidate manifest!"

    # Tampering authorization_digest is caught by RiskManager!
    bad_rep = {**rep, "authorization_digest": "0" * 64}
    ledger.register_model("options_breakout_v1", "production", bad_rep)
    dec_tamper = RiskManager(cfg, ledger).evaluate(intent, acct, now=now)
    assert dec_tamper.allowed is False
    assert dec_tamper.binding_constraint == "model_authorization"


# ---------------------------------------------------------------------------
# Finding #3 (High — C04/L04): Two-phase atomic config reload survives
# cash_floor_usd="oops", NaN, cross-field error, and forced Greek-engine error
# while keeping all 4 views on LKG and continuing protective management.
# ---------------------------------------------------------------------------

def test_03_f3_two_phase_atomic_reload_survives_semantic_and_greek_errors(tmp_path: Path):
    ctrl = _make_controller(tmp_path, cfg=_base_config(cash_floor_usd=1000.0, hard_cash_floor_usd=1000.0))
    ctrl.metadata = {"account_number": "YOUR_RH_ACCOUNT_ID", "option_level": "option_level_2"}
    lkg_hash = ctrl.config_hash
    assert ctrl.executor.config_hash == lkg_hash
    assert ctrl.risk.config_hash == lkg_hash
    assert ctrl.risk.greek_engine.config_hash == lkg_hash
    assert ctrl.risk.greek_engine.hard_cash_floor_usd == pytest.approx(1000.0)

    cfg_path = tmp_path / "trading_control" / "config.json"

    def _run_cycle_and_check_protection():
        call_order = []
        screen_mock = MagicMock(return_value=[])
        acct_stub = {
            "complete": True,
            "exposure_complete": True,
            "orders_pagination_complete": True,
            "positions_pagination_complete": True,
            "option_valuation_complete": True,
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
        with patch.object(ctrl, "reconcile", return_value=acct_stub), \
             patch.object(ctrl, "cancel_stale_entry_orders", side_effect=lambda a: call_order.append("stale_cancel") or []), \
             patch.object(ctrl, "monitor_protection", side_effect=lambda a: call_order.append("protection") or []), \
             patch.object(ctrl, "screen_entries", screen_mock):
            health = ctrl.cycle()
        return health, call_order, screen_mock

    bad_configs = [
        ("cash_floor_oops", _base_config(cash_floor_usd="oops")),
        ("nan_value", _base_config(daily_loss_fraction="NaN")),
        ("cross_field_tenor", _base_config(tenor_min_dte=40, tenor_max_dte=10)),
    ]
    for label, bad_cfg in bad_configs:
        cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
        health, call_order, screen_mock = _run_cycle_and_check_protection()
        assert call_order == ["stale_cancel", "protection"], label
        screen_mock.assert_not_called()
        assert ctrl._config_reload_failed is True, label
        assert ctrl.config_hash == lkg_hash, label
        assert ctrl.executor.config_hash == lkg_hash, label
        assert ctrl.risk.config_hash == lkg_hash, label
        assert ctrl.risk.greek_engine.config_hash == lkg_hash, label
        assert ctrl.risk.greek_engine.hard_cash_floor_usd == pytest.approx(1000.0), label
        assert ctrl.ledger.get("config_reload_status")["ok"] is False, label
        assert health["status"] == "degraded", label
        assert health["data_ready"] is False, label
        assert health["entry_ready"] is False, label
        assert health["protection_ready"] is True, label

    # Forced Greek-engine construction error on an otherwise valid config
    valid_new = _base_config(cash_floor_usd=1250.0, hard_cash_floor_usd=1250.0)
    cfg_path.write_text(json.dumps(valid_new), encoding="utf-8")
    with patch("trading_control.service.PortfolioGreekEngine", side_effect=RuntimeError("forced greek build boom")):
        health_g, call_order_g, screen_g = _run_cycle_and_check_protection()
    assert call_order_g == ["stale_cancel", "protection"]
    screen_g.assert_not_called()
    assert ctrl._config_reload_failed is True
    assert ctrl.config_hash == lkg_hash
    assert ctrl.executor.config_hash == lkg_hash
    assert ctrl.risk.config_hash == lkg_hash
    assert ctrl.risk.greek_engine.config_hash == lkg_hash
    assert ctrl.risk.greek_engine.hard_cash_floor_usd == pytest.approx(1000.0)
    assert health_g["status"] == "degraded"

    # Recover cleanly on next valid reload -> all 4 views swap atomically!
    new_hash = compute_config_hash(valid_new)
    health_ok, call_order_ok, screen_ok = _run_cycle_and_check_protection()
    assert call_order_ok == ["stale_cancel", "protection"]
    screen_ok.assert_called_once()
    assert ctrl._config_reload_failed is False
    assert ctrl.config_hash == new_hash
    assert ctrl.executor.config_hash == new_hash
    assert ctrl.risk.config_hash == new_hash
    assert ctrl.risk.greek_engine.config_hash == new_hash
    assert ctrl.risk.greek_engine.hard_cash_floor_usd == pytest.approx(1250.0)
    assert health_ok["status"] == "healthy"
    assert health_ok["data_ready"] is True
    assert health_ok["entry_ready"] is True
    assert health_ok["protection_ready"] is True


# ---------------------------------------------------------------------------
# Finding #8 (High — C06): Unified canonical equity execution-level FIFO across
# service.py and qc_db_reconcile_and_audit.py.
# ---------------------------------------------------------------------------

def test_04_f8_canonical_unified_equity_fifo_service_and_audit_parity(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    mem_db = ctrl._memory_db_path()
    with closing(sqlite3.connect(str(mem_db))) as conn, conn:
        conn.execute(
            "CREATE TABLE trades (order_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, quantity REAL, "
            "price REAL, order_type TEXT, status TEXT, catalyst_rationale TEXT, created_at TEXT, "
            "average_cost REAL, realized_pnl REAL)"
        )
        conn.execute(
            "CREATE TABLE transferred_cost_baselines (symbol TEXT PRIMARY KEY, avg_cost REAL)"
        )

    eq_orders = [
        {
            "id": "eq-buy-1",
            "instrument_id": "inst-AAA",
            "symbol": "AAA",
            "side": "buy",
            "state": "filled",
            "quantity": "10",
            "cumulative_quantity": "10",
            "average_price": "10.00",
            "created_at": "2026-11-01T14:30:00+00:00",
            "updated_at": "2026-11-01T14:30:01+00:00",
            "executions": [
                {"id": "ex-b1", "quantity": "6", "price": "10.00", "timestamp": "2026-11-01T14:30:01+00:00"},
                {"id": "ex-b2", "quantity": "4", "price": "10.50", "timestamp": "2026-11-01T14:30:02+00:00"},
                # Duplicate execution id must deduplicate cleanly
                {"id": "ex-b2", "quantity": "4", "price": "10.50", "timestamp": "2026-11-01T14:30:02+00:00"},
            ],
        },
        {
            "id": "eq-sell-1",
            "instrument_id": "inst-AAA",
            "symbol": "AAA",
            "side": "sell",
            "state": "filled",
            "quantity": "12",
            "cumulative_quantity": "12",
            "average_price": "12.00",
            "created_at": "2026-11-02T14:30:00+00:00",
            "updated_at": "2026-11-02T14:30:01+00:00",
            "executions": [
                # Matches 6 @ 10.00 (+12.00) + 4 @ 10.50 (+6.00) = +18.00; leaves 2 shares uncovered!
                {"id": "ex-s1a", "quantity": "11", "price": "12.00", "timestamp": "2026-11-02T14:30:01+00:00"},
                {"id": "ex-s1b", "quantity": "1", "price": "12.00", "timestamp": "2026-11-02T14:30:02+00:00"},
            ],
        },
        {
            "id": "eq-sell-2",
            "instrument_id": "inst-BBB",
            "symbol": "BBB",
            "side": "sell",
            "state": "filled",
            "quantity": "5",
            "cumulative_quantity": "5",
            "average_price": "20.00",
            "created_at": "2026-11-03T14:30:00+00:00",
            "updated_at": "2026-11-03T14:30:01+00:00",
            "executions": [
                {"id": "ex-s2", "quantity": "5", "price": "20.00", "timestamp": "2026-11-03T14:30:01+00:00"},
            ],
        },
    ]

    for o in eq_orders:
        ctrl.ledger.broker_order("equity", o)

    # Path 1: service.py normal controller cycle reconciliation
    ctrl.reconcile_legacy_records(eq_orders, [], positions={}, option_positions={})
    svc_rec = ctrl.ledger.get("pnl_reconciliation")

    # Path 2: qc_db_reconcile_and_audit.py reconciliation
    audit_res = reconcile_fifo_pnl(tmp_path, dry_run=False)
    aud_rec = ctrl.ledger.get("pnl_reconciliation")

    for rec in (svc_rec, aud_rec):
        assert rec["equity_accounting_method"] == "execution_level_instrument_id_fifo"
        assert rec["fifo_equity_realized_pnl"] == pytest.approx(18.00)
        assert rec["equity_execution_fifo_matched_pnl"] == pytest.approx(18.00)
        assert rec["equity_unresolved_opening_shares"] == pytest.approx(7.0)
        assert rec["equity_unresolved_sell_orders"] == 2
        assert rec["equity_unresolved_sell_executions"] == 3
        assert rec["equity_unresolved_instruments"] == 2
        assert rec["equity_basis_complete"] is False
        assert rec["equity_transferred_baseline_count"] == 0

    assert audit_res["equity_fifo"]["equity_execution_fifo_matched_pnl"] == pytest.approx(18.00)

    # With explicit transferred cost baselines, basis becomes complete!
    direct_with_tcb = reconcile_equity_fifo_pnl(
        eq_orders, transferred_baselines={"AAA": 11.0, "BBB": 18.0}
    )
    assert direct_with_tcb["equity_basis_complete"] is True
    assert direct_with_tcb["equity_unresolved_opening_shares"] == pytest.approx(0.0)
    assert direct_with_tcb["equity_transferred_baseline_count"] == 2
    # +18.00 FIFO + 2*(12-11)=+2.00 + 5*(20-18)=+10.00 = +30.00
    assert direct_with_tcb["equity_execution_fifo_matched_pnl"] == pytest.approx(30.00)


# ---------------------------------------------------------------------------
# Finding #9 (Medium — C06): Lifecycle clocks & provenance — decision_ts recorded,
# post-fill updated_at NEVER stored as acked_ts, historical post-fill acks cleared.
# ---------------------------------------------------------------------------

def test_05_f9_option_anchor_clocks_provenance_and_post_fill_ack_cleanup(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    mem_db = ctrl._memory_db_path()
    t_dec = "2026-11-15T14:29:55+00:00"
    t_sub = "2026-11-15T14:30:00+00:00"
    t_fill = "2026-11-15T14:30:01.000000+00:00"
    t_post_upd = "2026-11-15T14:30:01.450000+00:00"  # 450ms AFTER first_fill_ts!

    # Seed ledger intent with generated_at == decision_ts
    opt_int = _fresh_opt_intent("ref-f9-open", now=parse_timestamp(t_dec))
    ctrl.ledger.reserve(opt_int, RiskDecision(True, "ok", 150.0, 150.0))
    ctrl.ledger.update_intent("ref-f9-open", "filled", "ord-f9-open")

    # Seed pre-trade anchor (as created pre-reconcile, without decision_ts yet)
    record_pretrade_option_anchor(
        mem_db,
        contract_id="opt_sofi_1",
        symbol="SOFI",
        option_type="call",
        strike=15.0,
        expiration_date="2026-12-18",
        quantity=1,
        limit_price=1.50,
        candidate={"spot": 15.0, "iv": 0.45, "greeks": {"delta": 0.40, "iv": 0.45}},
        quote={"bid": 1.46, "ask": 1.50},
        order_id="ord-f9-open",
        ref_id="ref-f9-open",
    )

    filled_order = {
        "id": "ord-f9-open",
        "ref_id": "ref-f9-open",
        "state": "filled",
        "chain_symbol": "SOFI",
        "direction": "debit",
        "price": "1.50",
        "quantity": "1",
        "processed_quantity": "1",
        "trade_value_multiplier": "100",
        "created_at": t_sub,
        "updated_at": t_post_upd,
        "legs": [
            {
                "option_id": "opt_sofi_1",
                "side": "buy",
                "position_effect": "open",
                "strike_price": "15.0",
                "option_type": "call",
                "expiration_date": "2026-12-18",
                "executions": [{"id": "ex-f9-1", "price": "1.50", "quantity": "1", "timestamp": t_fill}],
            }
        ],
    }
    ctrl.reconcile_legacy_records([], [filled_order], positions={}, option_positions={})

    with closing(sqlite3.connect(str(mem_db))) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT decision_ts, submitted_ts, acked_ts, first_fill_ts, clock_provenance_json "
            "FROM option_sim_anchors WHERE order_id = 'ord-f9-open'"
        ).fetchone()
    assert row is not None
    assert parse_timestamp(row["decision_ts"]) == parse_timestamp(t_dec)
    assert parse_timestamp(row["submitted_ts"]) == parse_timestamp(t_sub)
    assert row["acked_ts"] is None, "Post-fill order['updated_at'] MUST NEVER become acked_ts!"
    assert parse_timestamp(row["first_fill_ts"]) == parse_timestamp(t_fill)
    prov = json.loads(row["clock_provenance_json"])
    assert prov["acked_ts"]["source"] in ("unknown", "derived_proxy")
    assert prov["decision_ts"]["derived"] is False
    assert audit_anchor_clock_provenance(mem_db)["post_fill_ack_count"] == 0
    assert audit_anchor_clock_provenance(mem_db)["decision_ts_actual_ratio"] == pytest.approx(1.0)

    # Inject a corrupted legacy historical row where acked_ts > first_fill_ts, then run audit cleanup
    with closing(sqlite3.connect(str(mem_db))) as conn, conn:
        conn.execute(
            "UPDATE option_sim_anchors SET acked_ts = ? WHERE order_id = 'ord-f9-open'",
            (t_post_upd,),
        )
    assert audit_anchor_clock_provenance(mem_db)["post_fill_ack_count"] == 1

    tm_rep1 = reconcile_trading_memory_calibration_and_ci(tmp_path, dry_run=False)
    assert tm_rep1["option_anchor_clock_repair"]["post_fill_acks_cleared"] == 1
    assert tm_rep1["option_anchor_clock_repair"]["after_audit"]["post_fill_ack_count"] == 0
    with closing(sqlite3.connect(str(mem_db))) as conn:
        r2 = conn.execute(
            "SELECT acked_ts, clock_provenance_json FROM option_sim_anchors WHERE order_id = 'ord-f9-open'"
        ).fetchone()
    assert r2[0] is None
    assert json.loads(r2[1])["acked_ts"]["source"] == "cleared_post_fill_proxy"

    # Pass 2 is 0-write no-op
    tm_rep2 = reconcile_trading_memory_calibration_and_ci(tmp_path, dry_run=False)
    assert tm_rep2["option_anchor_clock_repair"]["post_fill_acks_cleared"] == 0


# ---------------------------------------------------------------------------
# Finding #10 (High — H1/X04/R11): Source-trust vintage separation & neutral
# exclusion in service.py:catalyst_score.
# ---------------------------------------------------------------------------

def test_06_f10_source_trust_excludes_neutral_legacy_unsigned_and_unbenchmarked(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    disc_db = tmp_path / "database" / "discovery.db"
    store = DiscoveryStore(disc_db, readonly=False)

    # Seed state['source_calibration'] with an unsigned mean_return-only entry (MUST NOT enter trust_map)
    ctrl.ledger.set(
        "source_calibration",
        {
            "sources": [
                {"source": "unsigned-cal.com", "samples": 10, "mean_return": 0.25},
            ]
        },
    )

    now_iso = utcnow()
    with closing(sqlite3.connect(str(disc_db))) as conn, conn:
        for i in range(5):
            # 1. NEUTRAL stories followed by +10% return -> MUST NOT enter directional trust!
            conn.execute(
                "INSERT INTO source_outcomes (event_id, source, symbol, net_return, observed_at, "
                "direction, direction_label, raw_return, signed_raw_return, signed_return, "
                "benchmark_return, benchmark_available, outcome_vintage) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (f"neu-{i}", "neutral-only.com", "SOFI", 0.10, now_iso, 0, "NEUTRAL", 0.10, None, 0.10, 0.01, 1, "neutral_excluded"),
            )
            # 2. Legacy unsigned rows (signed_return NULL, net_return +15%) -> MUST NOT enter trust!
            conn.execute(
                "INSERT INTO source_outcomes (event_id, source, symbol, net_return, observed_at, "
                "direction, direction_label, raw_return, signed_raw_return, signed_return, "
                "benchmark_return, benchmark_available, outcome_vintage) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (f"leg-{i}", "legacy-unsigned.com", "SOFI", 0.15, now_iso, None, None, None, None, None, None, 0, "legacy_unsigned"),
            )
            # 3. Unbenchmarked rows (benchmark_available=0) -> MUST NOT enter trust!
            conn.execute(
                "INSERT INTO source_outcomes (event_id, source, symbol, net_return, observed_at, "
                "direction, direction_label, raw_return, signed_raw_return, signed_return, "
                "benchmark_return, benchmark_available, outcome_vintage) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (f"unb-{i}", "unbenchmarked.com", "SOFI", 0.12, now_iso, 1, "BULLISH", 0.12, 0.12, 0.12, None, 0, "signed_unbenchmarked_v2"),
            )
            # 4. Verified benchmark-adjusted directional v2 rows -> MUST enter trust!
            conn.execute(
                "INSERT INTO source_outcomes (event_id, source, symbol, net_return, observed_at, "
                "direction, direction_label, raw_return, signed_raw_return, signed_return, "
                "benchmark_return, benchmark_available, outcome_vintage) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (f"ver-{i}", "verified-alpha.com", "SOFI", 0.06, now_iso, 1, "BULLISH", 0.06, 0.06, 0.05, 0.01, 1, "signed_benchmark_v2"),
            )

    # Trigger trust_map loading via catalyst_score
    ctrl.catalyst_score("SOFI")
    tmap = dict(getattr(ctrl, "_trust_map_cached", {}) or {})
    assert "neutral-only.com" not in tmap
    assert "legacy-unsigned.com" not in tmap
    assert "unbenchmarked.com" not in tmap
    assert "unsigned-cal.com" not in tmap
    assert "verified-alpha.com" in tmap
    assert tmap["verified-alpha.com"] == pytest.approx(1.25)


# ---------------------------------------------------------------------------
# Finding #17 (Operational Readiness): Separate data_ready, entry_ready,
# protection_ready, status ('healthy'|'protection_only'|'degraded') & generation_id.
# ---------------------------------------------------------------------------

def test_07_f17_controller_health_planes_and_generation_id(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    ctrl.metadata = {"account_number": "YOUR_RH_ACCOUNT_ID", "option_level": "option_level_2"}
    (tmp_path / "logs" / "system_generation.json").write_text(
        json.dumps({"generation_id": "gen-20261202-test"}), encoding="utf-8"
    )

    def _run_with_acct(**acct_overrides):
        acct_stub = {
            "complete": True,
            "exposure_complete": True,
            "orders_pagination_complete": True,
            "positions_pagination_complete": True,
            "option_valuation_complete": True,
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
        acct_stub.update(acct_overrides)
        with patch.object(ctrl, "reconcile", return_value=acct_stub), \
             patch.object(ctrl, "cancel_stale_entry_orders", return_value=[]), \
             patch.object(ctrl, "monitor_protection", return_value=[]), \
             patch.object(ctrl, "screen_entries", return_value=[]):
            return ctrl.cycle()

    # 1. Healthy live
    h_ok = _run_with_acct()
    assert h_ok["status"] == "healthy"
    assert h_ok["data_ready"] is True
    assert h_ok["protection_ready"] is True
    assert h_ok["entry_ready"] is True
    assert h_ok["generation_id"] == "gen-20261202-test"
    disk_h = json.loads((tmp_path / "logs" / "control_health.json").read_text(encoding="utf-8"))
    assert disk_h["status"] == "healthy"
    assert disk_h["data_ready"] is True
    assert disk_h["entry_ready"] is True
    assert disk_h["protection_ready"] is True
    assert disk_h["generation_id"] == "gen-20261202-test"

    # 2. Intentional operator halt -> protection_only (data_ready=True, entry_ready=False)
    ctrl.ledger.set("halt", {"reason": "Operator test halt", "at": utcnow()})
    h_halt = _run_with_acct()
    assert h_halt["status"] == "protection_only"
    assert h_halt["data_ready"] is True
    assert h_halt["protection_ready"] is True
    assert h_halt["entry_ready"] is False
    ctrl.ledger.set("halt", None)

    # 3. Research degraded -> protection_only (data_ready=True, entry_ready=False)
    ctrl.ledger.set("research_candidate", {"path": "database/research/nonexistent_bad.json"})
    h_res = _run_with_acct()
    assert h_res["status"] == "protection_only"
    assert h_res["data_ready"] is True
    assert h_res["protection_ready"] is True
    assert h_res["entry_ready"] is False
    ctrl.ledger.set("research_candidate", None)

    # 4. Incomplete pagination -> degraded (data_ready=False, entry_ready=False, protection_ready=True)
    h_inc = _run_with_acct(orders_pagination_complete=False)
    assert h_inc["status"] == "degraded"
    assert h_inc["data_ready"] is False
    assert h_inc["protection_ready"] is True
    assert h_inc["entry_ready"] is False


# ---------------------------------------------------------------------------
# Finding #18 (Environment Parity): legacy_writers() behaves identically with
# PYTEST_CURRENT_TEST set vs unset in fresh subprocesses.
# ---------------------------------------------------------------------------

def test_08_f18_legacy_writers_environment_parity_subprocess(tmp_path: Path):
    (tmp_path / "trading_control").mkdir(parents=True, exist_ok=True)
    (tmp_path / "database" / "observed").mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)

    probe_code = """
import json, os, sys, types
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(sys.argv[1])))
root = Path(sys.argv[2])
scan_enabled = sys.argv[3] == "1"

# Inject fake psutil with a competing legacy writer process
fake_proc = MagicMock()
fake_proc.info = {
    "pid": 999999,
    "name": "python.exe",
    "cmdline": ["python.exe", "options_live_runner.py"],
}
fake_psutil = types.ModuleType("psutil")
fake_psutil.process_iter = lambda attrs=None: [fake_proc]
sys.modules["psutil"] = fake_psutil

from trading_control.service import Controller
from trading_control.broker import Broker

cfg = json.loads((root / "trading_control" / "config.json").read_text(encoding="utf-8"))
cfg["enable_legacy_writer_process_scan"] = scan_enabled
(root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

ctrl = Controller(root, broker=Broker(root / "rh_credentials.json", allow_writes=False))
out = {
    "env_present": "PYTEST_CURRENT_TEST" in os.environ,
    "scan_enabled": scan_enabled,
    "detected": ctrl.legacy_writers(),
    "cmdlines_direct": ctrl.legacy_writers(cmdlines=[["python.exe", "options_live_runner.py"]]),
}
print(json.dumps(out))
"""
    (tmp_path / "trading_control" / "config.json").write_text(
        json.dumps(_base_config()), encoding="utf-8"
    )

    def _run_probe(set_pytest_env: bool, scan_enabled: bool) -> dict:
        env = dict(os.environ)
        if set_pytest_env:
            env["PYTEST_CURRENT_TEST"] = "test_parity_sentinel"
        else:
            env.pop("PYTEST_CURRENT_TEST", None)
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, str(REPO_ROOT), str(tmp_path), "1" if scan_enabled else "0"],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    # Default enabled: BOTH PYTEST_CURRENT_TEST set and unset detect competing writer identically!
    r_set_on = _run_probe(True, True)
    r_unset_on = _run_probe(False, True)
    assert r_set_on["env_present"] is True and r_unset_on["env_present"] is False
    assert r_set_on["detected"] == ["options_live_runner.py(pid=999999)"]
    assert r_unset_on["detected"] == r_set_on["detected"]

    # Explicit config opt-out: BOTH set and unset return [] identically!
    r_set_off = _run_probe(True, False)
    r_unset_off = _run_probe(False, False)
    assert r_set_off["detected"] == []
    assert r_unset_off["detected"] == []
    assert r_set_off["cmdlines_direct"] == ["options_live_runner.py"]
    assert r_unset_off["cmdlines_direct"] == ["options_live_runner.py"]


# ---------------------------------------------------------------------------
# Findings #2, #8, #9, #11, #12, #13 End-to-End on Disposable Copy of ALL 6
# Live Production DBs + TRUE 0-Write Pass-2 No-Op + Explicit authorize-policy!
# ---------------------------------------------------------------------------

def test_09_all_6_production_db_copies_e2e_true_zero_write_pass2_and_authorize_policy(tmp_path: Path):
    prod_control = REPO_ROOT / "database" / "control.db"
    prod_disc = REPO_ROOT / "database" / "discovery.db"
    prod_mem = REPO_ROOT / "database" / "trading_memory.db"
    prod_sed_primary = REPO_ROOT / "Options_Trading_Campaign" / "data_cache" / "sediment" / "sediment_ledger.db"
    prod_sed_mirror = REPO_ROOT / "database" / "sediment_ledger.db"
    prod_budget = REPO_ROOT / "database" / "broker_requests.db"
    prod_cfg = REPO_ROOT / "trading_control" / "config.json"

    required = (prod_control, prod_disc, prod_mem, prod_sed_primary, prod_sed_mirror, prod_budget, prod_cfg)
    if not all(p.is_file() for p in required):
        pytest.skip("Not all 6 production SQLite databases + config.json are present")

    (tmp_path / "database" / "research").mkdir(parents=True, exist_ok=True)
    (tmp_path / "database" / "observed").mkdir(parents=True, exist_ok=True)
    (tmp_path / "Options_Trading_Campaign" / "data_cache" / "sediment").mkdir(parents=True, exist_ok=True)
    (tmp_path / "trading_control").mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)

    def _safe_sqlite_copy(src: Path, dst: Path) -> None:
        with closing(sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True, timeout=30.0)) as sconn:
            with closing(sqlite3.connect(str(dst), timeout=30.0)) as dconn:
                sconn.backup(dconn)

    shutil.copy2(prod_cfg, tmp_path / "trading_control" / "config.json")
    _safe_sqlite_copy(prod_control, tmp_path / "database" / "control.db")
    _safe_sqlite_copy(prod_disc, tmp_path / "database" / "discovery.db")
    _safe_sqlite_copy(prod_mem, tmp_path / "database" / "trading_memory.db")
    _safe_sqlite_copy(prod_sed_primary, tmp_path / "Options_Trading_Campaign" / "data_cache" / "sediment" / "sediment_ledger.db")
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

    # --- Pass 1 on disposable 6-DB copy ---
    rep1 = run_reconciliation(tmp_path, dry_run=False, require_all_dbs=True)

    # Finding #12: Sediment strict 0.000051 tol + post-grading quote quarantine (WULF/BAC) + legacy unverified split
    sed1 = rep1["sediment"]
    assert sed1["after_primary"]["non_quarantined_arithmetic_mismatch"] == 0
    assert sed1["after_primary"]["non_quarantined_post_grading_quote"] == 0
    assert sed1["after_primary"]["untagged_legacy_valid_outcomes"] == 0
    assert sed1["after_primary"]["python_invariant_violations"] == 0
    assert sed1["after_primary"]["legacy_unverified_outcomes"] > 0
    assert sed1["after_primary"]["mirror_generation_id"] == sed1["after_mirror"]["mirror_generation_id"]
    assert sed1["after_primary"]["quarantined_outcomes"] == sed1["after_mirror"]["quarantined_outcomes"]
    assert sed1["after_primary"]["legacy_unverified_outcomes"] == sed1["after_mirror"]["legacy_unverified_outcomes"]

    # Finding #8: Unified canonical equity execution-level FIFO ($-369.75, 132.344222, 20 orders, 22 execs, 16 insts)
    fifo1 = rep1["fifo_pnl"]
    ef1 = fifo1["equity_fifo"]
    assert ef1["equity_accounting_method"] == "execution_level_instrument_id_fifo"
    assert ef1["equity_execution_fifo_matched_pnl"] == pytest.approx(-369.75, abs=0.01)
    assert ef1["fifo_equity_realized_pnl"] == pytest.approx(-369.75, abs=0.01)
    assert ef1["equity_unresolved_opening_shares"] == pytest.approx(132.344222, abs=1e-6)
    assert ef1["equity_unresolved_sell_orders"] == 20
    assert ef1["equity_unresolved_sell_executions"] == 22
    assert ef1["equity_unresolved_instruments"] == 16
    assert ef1["equity_basis_complete"] is False
    assert ef1["equity_transferred_baseline_count"] == 0
    assert fifo1["options_fifo"]["options_realized_pnl"] == pytest.approx(-1225.0)
    assert fifo1["options_fifo"]["unresolved_option_contracts"] == 0
    pnl_state1 = Ledger(tmp_path / "database" / "control.db").get("pnl_reconciliation")
    assert pnl_state1["fifo_equity_realized_pnl"] == pytest.approx(-369.75, abs=0.01)
    assert pnl_state1["equity_execution_fifo_matched_pnl"] == pytest.approx(-369.75, abs=0.01)
    assert pnl_state1["equity_unresolved_sell_orders"] == 20
    assert pnl_state1["equity_unresolved_sell_executions"] == 22
    assert pnl_state1["equity_unresolved_instruments"] == 16
    assert pnl_state1["equity_basis_complete"] is False
    assert pnl_state1["equity_transferred_baseline_count"] == 0

    # Finding #9: Option anchor post-fill ack cleanup (all historical acked_ts > first_fill_ts cleared!)
    tm1 = rep1["trading_memory_calibration_and_ci"]
    assert tm1["option_anchor_clock_repair"]["after_audit"]["post_fill_ack_count"] == 0

    # Finding #13: CI forecasts legacy separation (historical rows -> legacy_scored, 0 legacy rows in scored!)
    assert tm1["ci_verification"] == {"null_status": 0, "bad_scored": 0, "unmarked_premature": 0}
    assert tm1["after_ci_forecasts"]["by_outcome_status"].get("legacy_scored", 0) >= 108000
    assert tm1["after_ci_forecasts"]["by_outcome_status"].get("scored", 0) == 0
    assert "by_bucket" in tm1["ci_calibration_eligibility"] or isinstance(tm1["ci_calibration_eligibility"], dict)

    # Finding #2: Control registry preserved without mutation
    ctrl1 = rep1["control_registry_and_state"]
    assert ctrl1["options_breakout_v1_updated"] is False
    assert ctrl1["options_breakout_v1_status"] == "production"

    # Finding #11: Discovery OHLC backfill catches KLAR 2025-09-10 ($40 < $45.21) & leaves 0 unflagged!
    disc1 = rep1["discovery_schema"]
    assert disc1["ohlc_quality_backfill"]["anomalous_count"] >= 124
    assert disc1["ohlc_quality_backfill"]["remaining_unflagged_anomalous_bars"] == 0
    with closing(sqlite3.connect(f"file:{(tmp_path / 'database' / 'discovery.db').as_posix()}?mode=ro", uri=True)) as dconn:
        klar_row = dconn.execute(
            "SELECT bar_quality_ok, quality_flags FROM bars WHERE symbol='KLAR' AND as_of LIKE '2025-09-10%'"
        ).fetchone()
    assert klar_row is not None
    assert klar_row[0] == 0
    assert klar_row[1]

    # All 6 DBs pass quick_check=ok, fk=0, wal busy=0
    assert len(rep1["integrity_and_wal"]) == 6
    for db_name, info in rep1["integrity_and_wal"].items():
        assert info["exists"] is True, db_name
        assert info["quick_check"] == "ok", db_name
        assert info["foreign_key_errors"] == 0, db_name
        assert info["wal_checkpoint"]["busy"] == 0, db_name

    # --- Pass 2 on the UNCHANGED disposable 6-DB copy: MUST BE A TRUE 0-WRITE NO-OP! ---
    rep2 = run_reconciliation(tmp_path, dry_run=False, require_all_dbs=True)

    sed2 = rep2["sediment"]
    assert sed2["newly_quarantined_count"] == 0
    assert sed2["legacy_unverified_marked_count"] == 0
    assert sed2["registry_rewritten"] is False
    assert sed2["mirror_synced"] is False
    assert sed2["mirror_generation_id"] == sed1["mirror_generation_id"]
    assert sed2["last_calibrated_at"] == sed1["last_calibrated_at"]

    fifo2 = rep2["fifo_pnl"]
    assert fifo2["rows_updated"] == 0
    assert fifo2["pnl_reconciliation_updated"] is False
    assert fifo2["fifo_audit_updated"] is False

    tm2 = rep2["trading_memory_calibration_and_ci"]
    assert tm2["option_anchor_clock_repair"]["post_fill_acks_cleared"] == 0
    assert tm2["option_sim_calibration_updated"] is False
    assert tm2["ci_outcome_status_updates"] == {"pending": 0, "ungradable": 0, "scored": 0}
    assert tm2["ci_legacy_classification"]["newly_marked_legacy_scored"] == 0

    ctrl2 = rep2["control_registry_and_state"]
    assert ctrl2["options_breakout_v1_updated"] is False
    assert ctrl2["halt_updated"] is False
    assert ctrl2["source_calibration_updated"] is False
    assert ctrl2["legacy_source_cal_pruned"] == 0
    assert ctrl2["pilots_annotated_this_run"] == []

    disc2 = rep2["discovery_schema"]
    assert disc2["schema_upgraded"] is False
    assert disc2["discovery_source_calibration_updated"] is False
    assert disc2["discovery_legacy_source_cal_pruned"] == 0
    assert disc2["ohlc_quality_backfill"]["updated_count"] == 0
    assert disc2["ohlc_quality_backfill"]["remaining_unflagged_anomalous_bars"] == 0

    for db_name, info in rep2["integrity_and_wal"].items():
        assert info["quick_check"] == "ok", db_name
        assert info["foreign_key_errors"] == 0, db_name
        assert info["wal_checkpoint"]["busy"] == 0, db_name
        assert info["wal_checkpoint"]["log"] == 0, f"{db_name} had unexpected WAL writes on Pass 2: {info['wal_checkpoint']}"
        assert info["wal_checkpoint"]["checkpointed"] == 0, f"{db_name} checkpointed pages on Pass 2: {info['wal_checkpoint']}"

    # --- Verify Controller.reconcile_legacy_records produces the EXACT SAME equity FIFO fields ---
    ctrl_copy = Controller(tmp_path, broker=Broker(tmp_path / "rh_credentials.json", allow_writes=False))
    ctrl_copy.reconcile_legacy_records([], [], positions={}, option_positions={})
    pnl_after_ctrl = ctrl_copy.ledger.get("pnl_reconciliation")
    assert pnl_after_ctrl["fifo_equity_realized_pnl"] == pytest.approx(-369.75, abs=0.01)
    assert pnl_after_ctrl["equity_execution_fifo_matched_pnl"] == pytest.approx(-369.75, abs=0.01)
    assert pnl_after_ctrl["equity_unresolved_opening_shares"] == pytest.approx(132.344222, abs=1e-6)
    assert pnl_after_ctrl["equity_unresolved_sell_orders"] == 20
    assert pnl_after_ctrl["equity_unresolved_sell_executions"] == 22
    assert pnl_after_ctrl["equity_unresolved_instruments"] == 16
    assert pnl_after_ctrl["equity_basis_complete"] is False
    assert pnl_after_ctrl["equity_transferred_baseline_count"] == 0
    assert pnl_after_ctrl["equity_accounting_method"] == "execution_level_instrument_id_fifo"

    # --- Explicit CLI `authorize-policy` on disposable copy + RiskManager live entry verification ---
    cli_main([
        "authorize-policy",
        "--root", str(tmp_path),
        "--version", "options_breakout_v1",
        "--asset", "option",
        "--strategy", "options_momentum_breakout",
        "--status", "production",
        "--reference", "Operator-authorized live policy manifest v2 for 2026-12-02 open (tmp_path test)",
    ])
    ctrl_post_auth = reconcile_control_registry_and_state(tmp_path, dry_run=True)
    assert ctrl_post_auth["manifest_matches_current_config"] is True
    assert ctrl_post_auth["reauthorization_required"] is False
    assert ctrl_post_auth["authorization_digest_present"] is True

    live_cfg = json.loads((tmp_path / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
    live_ledger = Ledger(tmp_path / "database" / "control.db")
    rm_live = RiskManager(live_cfg, live_ledger)
    now = datetime.now(timezone.utc)
    acct_live = {
        "account_number": str(live_cfg["account_number"]),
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
    dec_live = rm_live.evaluate(_fresh_opt_intent("wed-open-v2-check", account_number=str(live_cfg["account_number"]), now=now), acct_live, now=now)
    assert dec_live.allowed is True, f"Live copy failed v2 RiskManager check: {dec_live.reason} ({dec_live.binding_constraint})"


# ---------------------------------------------------------------------------
# Wave D2 Finding #10 (HIGH): Live control.db/discovery.db state['source_calibration']
# unsigned legacy entries are ignored by Controller.catalyst_score AND pruned
# idempotently by qc_db_reconcile_and_audit.py with TRUE 0-write Pass 2.
# ---------------------------------------------------------------------------

def test_10_d2_f10_legacy_unsigned_source_calibration_ignored_and_pruned_idempotently(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    disc_db = tmp_path / "database" / "discovery.db"
    DiscoveryStore(disc_db, readonly=False)

    # Seed pre-R2 legacy unsigned control.db:state['source_calibration'] mixed with one valid signed_benchmark_v2 entry
    ctrl.ledger.set(
        "source_calibration",
        {
            "at": utcnow(),
            "method": "pre_r2_mixed",
            "live_weight_adjustments_enabled": True,
            "sources": [
                # Legacy unsigned (directional_samples == 0, no vintage) — exact Cycle 2 leak repro!
                {"source": "9to5toys.com", "samples": 10, "directional_samples": 0, "mean_signed_return": 0.0436},
                {"source": "6abc.com", "samples": 12, "directional_samples": 0, "mean_signed_return": 0.0077},
                # Pre-R2 without vintage even if directional_samples >= 3 -> MUST be rejected/pruned!
                {"source": "pre-v2-untagged.com", "samples": 8, "directional_samples": 5, "mean_signed_return": 0.05},
                # Valid v2 vintage but < 3 directional samples -> MUST be rejected/pruned!
                {"source": "too-few-v2.com", "vintage": "signed_benchmark_v2", "samples": 2, "directional_samples": 2, "mean_signed_return": 0.06},
                # Valid signed_benchmark_v2 with >= 3 directional samples -> MUST be accepted & preserved!
                {"source": "verified-v2-cal.com", "vintage": "signed_benchmark_v2", "samples": 5, "directional_samples": 5, "mean_signed_return": 0.04},
            ],
        },
    )

    # Also seed pre-R2 legacy unsigned discovery.db:state['source_calibration']
    with closing(sqlite3.connect(str(disc_db))) as dconn, dconn:
        dconn.execute(
            "INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)",
            (
                "source_calibration",
                json.dumps({
                    "at": utcnow(),
                    "sources": [
                        {"source": "247sports.com", "samples": 9, "mean_return": -0.012},
                        {"source": "disc-v2-ok.com", "vintage": "signed_benchmark_v2", "samples": 4, "directional_samples": 4, "mean_signed_return": 0.03},
                    ],
                }),
            ),
        )

    # 1. BEFORE pruning, Controller.catalyst_score MUST ignore all 4 legacy/pre-v2/sub-threshold domains!
    ctrl.catalyst_score("SOFI")
    tmap = dict(getattr(ctrl, "_trust_map_cached", {}) or {})
    assert "9to5toys.com" not in tmap
    assert "6abc.com" not in tmap
    assert "pre-v2-untagged.com" not in tmap
    assert "too-few-v2.com" not in tmap
    assert "verified-v2-cal.com" in tmap
    assert tmap["verified-v2-cal.com"] == pytest.approx(1.20)

    # 2. Pass 1 of qc_db_reconcile_and_audit.py prunes the 4 legacy entries and preserves verified-v2-cal.com!
    res1 = reconcile_control_registry_and_state(tmp_path, dry_run=False)
    assert res1["source_calibration_before_count"] == 5
    assert res1["source_calibration_after_count"] == 1
    assert res1["legacy_source_cal_pruned"] == 4
    assert res1["source_calibration_updated"] is True
    persisted_sc = ctrl.ledger.get("source_calibration")
    assert persisted_sc["vintage"] == "signed_benchmark_v2"
    assert [s["source"] for s in persisted_sc["sources"]] == ["verified-v2-cal.com"]

    disc1 = verify_discovery_additive_schema(tmp_path, dry_run=False)
    assert disc1["discovery_legacy_source_cal_pruned"] == 1
    assert disc1["discovery_source_calibration_after_count"] == 1
    assert disc1["discovery_source_calibration_updated"] is True

    # 3. Pass 2 MUST be a TRUE 0-write no-op!
    res2 = reconcile_control_registry_and_state(tmp_path, dry_run=False)
    assert res2["legacy_source_cal_pruned"] == 0
    assert res2["source_calibration_after_count"] == 1
    assert res2["source_calibration_updated"] is False

    disc2 = verify_discovery_additive_schema(tmp_path, dry_run=False)
    assert disc2["discovery_legacy_source_cal_pruned"] == 0
    assert disc2["discovery_source_calibration_updated"] is False


# ---------------------------------------------------------------------------
# Wave D2 Finding #6 (MEDIUM): Fractional equity hard stop-loss (`stop` /
# `sim_divergence_stop`) authorizes emergency exit on >1.5% bid drop & logs
# `emergency_slippage_override`, while non-stop fractional exits remain blocked.
# ---------------------------------------------------------------------------

def test_11_d2_f6_fractional_equity_hard_stop_emergency_exit_vs_non_stop_blocked(tmp_path: Path):
    now = datetime.now(timezone.utc)
    (tmp_path / "database").mkdir(parents=True, exist_ok=True)
    DiscoveryStore(tmp_path / "database" / "discovery.db", readonly=False)

    placed_orders = []

    class _FakeEquityBroker:
        allow_writes = True
        rate = 10.0
        schemas = {}

        def call(self, name, args):
            if name == "review_equity_order":
                return {"order_checks": {}, "order_check_id": "chk-frac-1"}
            if name == "place_equity_order":
                placed_orders.append((name, dict(args)))
                return {
                    "order": {
                        "id": f"ord-frac-{len(placed_orders)}",
                        "state": "confirmed",
                        "symbol": args.get("symbol"),
                        "side": args.get("side"),
                        "quantity": str(args.get("quantity")),
                    }
                }
            return {}

    cfg = _base_config(
        mode="live",
        fractional_residual_max_slippage_pct=0.015,
        smart_peg_enabled=False,
    )
    ctrl = _make_controller(tmp_path, cfg=cfg, broker=_FakeEquityBroker())

    init_quote = {
        "symbol": "AAPL",
        "bid": 98.00,
        "ask": 98.04,
        "last": 98.02,
        "observed_at": now.isoformat(),
        "received_at": now.isoformat(),
        "source": "robinhood",
        "synthetic": False,
    }
    # Post-review bid drops -3.06% ($98.00 -> $95.00), exceeding 1.5% max_slippage_pct!
    dropped_quote = {
        "symbol": "AAPL",
        "bid": 95.00,
        "ask": 95.04,
        "last": 95.02,
        "observed_at": now.isoformat(),
        "received_at": now.isoformat(),
        "source": "robinhood",
        "synthetic": False,
    }

    def _run_monitor_case(stop_px: float, target_px: float, pos_id: str, *, sim_stop: bool = False):
        ctrl.ledger.set(
            "protection",
            {
                "AAPL": {
                    "position_id": pos_id,
                    "high": 100.0,
                    "stop": stop_px,
                    "target": target_px,
                    "scaled_out": True,
                }
            },
        )
        acct = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "complete": True,
            "exposure_complete": True,
            "observed_at": now.isoformat(),
            "equity": 3100.0,
            "cash": 3000.0,
            "buying_power": 3000.0,
            "positions": {
                "AAPL": {
                    "symbol": "AAPL",
                    "quantity": 0.5,
                    "sellable": 0.5,
                    "average_cost": 100.0,
                    "market_value": 49.0,
                }
            },
            "option_positions": {},
            "orders": [],
            "quotes": {"AAPL": dict(init_quote)},
            "planned_risk": 0.0,
            "option_level": "option_level_2",
        }
        captured_intents = []
        orig_submit = ctrl._submit_intent

        def _spy_submit(intent, account, refresh_quote=None):
            captured_intents.append(intent)
            return orig_submit(intent, account, refresh_quote=lambda _i: dict(dropped_quote))

        rth_session = {"session": "2026-12-02", "market_hours": "regular_hours", "open": True, "extended": False}
        patches = [
            patch("trading_control.service.market_session", return_value=rth_session),
            patch.object(ctrl, "quotes", return_value={"AAPL": dict(init_quote)}),
            patch.object(ctrl, "_submit_intent", side_effect=_spy_submit),
        ]
        if sim_stop:
            patches.append(
                patch(
                    "trading_control.equity_sim_tracker.evaluate_held_equity_sim_vs_reality",
                    return_value={
                        "recommended_action": "sim_divergence_stop",
                        "reason_detail": "sim_div_test",
                        "gittins_bps_per_hr": -50.0,
                        "protect_from_recirc_trim": False,
                    },
                )
            )
            patches.append(
                patch(
                    "trading_control.equity_sim_tracker.persist_held_equity_evaluation",
                    return_value=None,
                )
            )
        from contextlib import ExitStack
        with ExitStack() as stack:
            for p_ctx in patches:
                stack.enter_context(p_ctx)
            proposals = ctrl.monitor_protection(acct)
        return proposals, captured_intents

    # Case A: Fractional hard stop-loss (`reason='stop'`) -> MUST authorize emergency exit & execute!
    placed_orders.clear()
    props_stop, intents_stop = _run_monitor_case(stop_px=99.0, target_px=120.0, pos_id="pos-stop-1")
    assert len(intents_stop) == 1
    assert intents_stop[0].order_type == "market"
    assert intents_stop[0].allow_fractional_market_residual is True
    assert intents_stop[0].emergency_exit_authorized is True
    assert intents_stop[0].emergency_exit_reason == "protective_equity_stop"
    assert len(placed_orders) == 1, f"Hard stop fractional exit deadlocked: {props_stop}"
    with ctrl.ledger.connect() as conn:
        ov_cnt = conn.execute(
            "SELECT COUNT(*) FROM events WHERE kind = 'emergency_slippage_override'"
        ).fetchone()[0]
    assert ov_cnt == 1
    ctrl.ledger.update_intent(intents_stop[0].ref_id, "filled", "ord-frac-1")

    # Case B: Fractional `sim_divergence_stop` -> MUST also authorize emergency exit & execute!
    placed_orders.clear()
    props_sim, intents_sim = _run_monitor_case(stop_px=90.0, target_px=120.0, pos_id="pos-sim-1", sim_stop=True)
    assert len(intents_sim) == 1
    assert intents_sim[0].emergency_exit_authorized is True
    assert intents_sim[0].emergency_exit_reason == "protective_equity_sim_divergence_stop"
    assert len(placed_orders) == 1, f"sim_divergence_stop fractional exit deadlocked: {props_sim}"
    with ctrl.ledger.connect() as conn:
        ov_cnt2 = conn.execute(
            "SELECT COUNT(*) FROM events WHERE kind = 'emergency_slippage_override'"
        ).fetchone()[0]
    assert ov_cnt2 == 2
    ctrl.ledger.update_intent(intents_sim[0].ref_id, "filled", "ord-frac-1")

    # Case C: Non-stop fractional exit (`reason='target'`) -> MUST remain emergency_exit_authorized=False & BLOCKED!
    placed_orders.clear()
    props_tp, intents_tp = _run_monitor_case(stop_px=90.0, target_px=97.0, pos_id="pos-tp-1")
    assert len(intents_tp) == 1
    assert intents_tp[0].order_type == "market"
    assert intents_tp[0].emergency_exit_authorized is False
    assert intents_tp[0].emergency_exit_reason == ""
    assert len(placed_orders) == 0, f"Non-stop fractional exit should have been blocked on -3.06% drop: {props_tp}"
    assert props_tp[0]["result"]["state"] == "blocked"
    assert "slippage" in props_tp[0]["result"]["reason"].lower() or "bid" in props_tp[0]["result"]["reason"].lower()

